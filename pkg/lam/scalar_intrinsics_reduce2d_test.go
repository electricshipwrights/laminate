package lam

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func assertExactFault4Backends(
	t *testing.T,
	plan *LayKernelPlan,
	expDims map[string]int,
	ins []Value,
	wantFault FaultMask,
) {
	t.Helper()
	var dimsSlice []map[string]int
	if expDims != nil {
		dimsSlice = []map[string]int{expDims}
	}
	assertExactFaultBatch4Backends(t, plan, dimsSlice, [][]Value{ins}, wantFault)
}

func assertExactFaultBatch4Backends(
	t *testing.T,
	plan *LayKernelPlan,
	batchDims []map[string]int,
	batchIns [][]Value,
	wantFault FaultMask,
) {
	t.Helper()
	for i, ins := range batchIns {
		var expDims map[string]int
		if i < len(batchDims) {
			expDims = batchDims[i]
		}
		_, vmErr := EvalLayKernelWithDims(plan, expDims, ins)
		var vmRF *RuntimeFaultError
		if !errors.As(vmErr, &vmRF) || vmRF.Fault != wantFault {
			t.Fatalf("VM case %d expected exact fault %v, got: %v", i, wantFault, vmErr)
		}
	}

	var targets []Target
	if HasCCompiler() {
		targets = append(targets, TargetC, TargetCEmu)
	}
	if HasMetalDevice() {
		targets = append(targets, TargetMetal)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatchWithDims(plan, batchDims, batchIns, tgt)
		if err != nil {
			t.Fatalf("target %v fault batch compile/exec error: %v", tgt, err)
		}
		for i, r := range res {
			var rf *RuntimeFaultError
			if !errors.As(r.Err, &rf) || rf.Fault != wantFault {
				t.Fatalf("target %v case %d expected exact fault %v, got: %v", tgt, i, wantFault, r.Err)
			}
		}
	}
}

// 1. High-accuracy 2-limb df64 sweep (~48-49 mantissa bits) for `ln`, `atan2`, `rsqrt`, `floorI32`, and `toI32`
// across [1e-28, 1e35], near-1 cancellation, all 4 quadrants/8 octants/(0,0)/axes, and lo-limb integer boundaries.
func TestDF64ScalarIntrinsicsAccuracy(t *testing.T) {
	const src = `
package df64Intrinsics

kernel def evalLnRsqrt64[N](xs: Buf[F64, N]): Buf[(F64, F64), N] =
  xs.map { x => (x.ln, x.rsqrt) }

kernel def evalAtan264[N](ys: Buf[F64, N], xs: Buf[F64, N]): Buf[F64, N] =
  ys.zip(xs).map { (y, x) => y.atan2(x) }.toBuf

kernel def evalFloor64[N](xs: Buf[F64, N]): Buf[I32, N] =
  xs.map { x => x.floorI32 }

kernel def evalToI3264[N](xs: Buf[F64, N]): Buf[I32, N] =
  xs.map { x => x.toI32 }
`
	c := parseTestScalaLay(t, src)
	km := c.KernelMap()

	// Sample [1e-28, 1e35], sqrt(1/2) & sqrt(2) fold boundaries, near-1 points, and subnormal-lo values:
	posSamples := []float64{
		1.0e-28, 1.2345678901234567e-27, 9.876543210987654e-25,
		1.0e-20, 3.141592653589793e-15, 1.0e-8, 1.0e-3,
		0.25, 0.5,
		math.Sqrt(0.5) - 1e-12, math.Sqrt(0.5), math.Sqrt(0.5) + 1e-12,
		1.0 - 1e-3, 1.0 - 1e-7, 1.0 - 1e-12,
		1.0,
		1.0 + 1e-12, 1.0 + 1e-7, 1.0 + 1e-3,
		math.Sqrt2 - 1e-12, math.Sqrt2, math.Sqrt2 + 1e-12,
		2.0, math.E, math.Pi, 10.0, 1234.5678901234567,
		1.0e8, 1.0e15, 1.0e25, 3.456789012345678e34, 1.0e35,
	}
	posVals := make([]Value, len(posSamples))
	for i, x := range posSamples {
		posVals[i] = Float64Val(x)
	}
	posBuf, err := ArrayVal(posVals)
	if err != nil {
		t.Fatal(err)
	}

	lnPlan, err := LowerLayKernel(c, km["evalLnRsqrt64"])
	if err != nil {
		t.Fatal(err)
	}
	// Demand <= 2e-13 relative/absolute df64 agreement across vm, c, c-emu, and live Metal!
	lnOuts := runScalaLay4Backends(t, lnPlan, []map[string]int{{"N": len(posSamples)}}, [][]Value{{posBuf}}, 2e-13, 2e-13)
	for i, x := range posSamples {
		gotLn := lnOuts[0].Elems[i].Left.AsF64()
		gotRs := lnOuts[0].Elems[i].Right.AsF64()
		wantLn := math.Log(x)
		wantRs := 1.0 / math.Sqrt(x)
		if math.Abs(gotLn-wantLn) > 1e-13*math.Max(1.0, math.Abs(wantLn)) {
			t.Fatalf("ln(%.17g): got %.17g, want %.17g (err=%g)", x, gotLn, wantLn, math.Abs(gotLn-wantLn))
		}
		if math.Abs(gotRs-wantRs) > 1e-13*math.Max(1.0, math.Abs(wantRs)) {
			t.Fatalf("rsqrt(%.17g): got %.17g, want %.17g (err=%g)", x, gotRs, wantRs, math.Abs(gotRs-wantRs))
		}
	}

	// 4-quadrant atan2 sweep across axes, origin (0, 0), 5-segment boundaries, and extreme scales/ratios:
	type yxPair struct{ y, x float64 }
	var atanCases []yxPair
	atanCases = append(atanCases,
		yxPair{0.0, 0.0},
		yxPair{0.0, 1.0},
		yxPair{0.0, -1.0},
		yxPair{1.0, 0.0},
		yxPair{-1.0, 0.0},
		yxPair{3.0e-28, 4.0e-28},
		yxPair{-3.0e-28, -4.0e-28},
		yxPair{3.0e34, -4.0e34},
		yxPair{-3.0e34, 4.0e34},
		yxPair{1.0e-25, 1.0},
		yxPair{1.0e-25, -1.0},
		yxPair{-1.0e-25, -1.0},
		yxPair{1.0, 1.0e-25},
		yxPair{-1.0, 1.0e-25},
	)
	ratios := []float64{0.05, 0.124, 0.126, 0.249, 0.251, 0.374, 0.376, 0.499, 0.501, 0.624, 0.626, 0.749, 0.751, 0.874, 0.876, 0.999, 1.0}
	for _, r := range ratios {
		for _, sy := range []float64{1.0, -1.0} {
			for _, sx := range []float64{1.0, -1.0} {
				atanCases = append(atanCases, yxPair{sy * r, sx * 1.0}, yxPair{sy * 1.0, sx * r})
			}
		}
	}
	yVals := make([]Value, len(atanCases))
	xVals := make([]Value, len(atanCases))
	for i, tc := range atanCases {
		yVals[i] = Float64Val(tc.y)
		xVals[i] = Float64Val(tc.x)
	}
	yBuf, _ := ArrayVal(yVals)
	xBuf, _ := ArrayVal(xVals)
	atanPlan, err := LowerLayKernel(c, km["evalAtan264"])
	if err != nil {
		t.Fatal(err)
	}
	atanOuts := runScalaLay4Backends(t, atanPlan, []map[string]int{{"N": len(atanCases)}}, [][]Value{{yBuf, xBuf}}, 2e-13, 2e-13)
	for i, tc := range atanCases {
		got := atanOuts[0].Elems[i].AsF64()
		want := 0.0
		if tc.y != 0.0 || tc.x != 0.0 {
			want = math.Atan2(tc.y, tc.x)
		}
		if math.Abs(got-want) > 2e-13 {
			t.Fatalf("atan2(%.17g, %.17g): got %.17g, want %.17g (err=%g)", tc.y, tc.x, got, want, math.Abs(got-want))
		}
	}

	// df64 floorI32 & toI32 exactness across lo-limb sign flips and [-2^31, 2^31 - 1] boundaries:
	floorSamples := []struct {
		x    float64
		want int32
	}{
		{0.0, 0},
		{math.Copysign(0.0, -1.0), 0},
		{3.7, 3},
		{-3.7, -4},
		{-3.0, -3},
		{1.0 - 1e-12, 0},
		{1.0 + 1e-12, 1},
		{-1.0 + 1e-12, -1},
		{-1.0, -1},
		{16777217.0 - 1e-7, 16777216},
		{2147483647.0, 2147483647},
		{2147483647.9, 2147483647},
		{-2147483648.0, -2147483648},
		{-2147483647.1, -2147483648},
	}
	flIn := make([]Value, len(floorSamples))
	for i, s := range floorSamples {
		flIn[i] = Float64Val(s.x)
	}
	flBuf, _ := ArrayVal(flIn)
	flPlan, err := LowerLayKernel(c, km["evalFloor64"])
	if err != nil {
		t.Fatal(err)
	}
	flOuts := runScalaLay4Backends(t, flPlan, []map[string]int{{"N": len(floorSamples)}}, [][]Value{{flBuf}}, 0, 0)
	for i, s := range floorSamples {
		if got := flOuts[0].Elems[i].I32; got != s.want {
			t.Fatalf("floorI32(%.17g): got %d, want %d", s.x, got, s.want)
		}
	}

	toI32Samples := append([]struct {
		x    float64
		want int32
	}{
		{-3.7, -3},
		{-1.0 + 1e-12, 0},
		{-2147483648.9, -2147483648},
	},
		struct {
			x    float64
			want int32
		}{0.0, 0},
		struct {
			x    float64
			want int32
		}{3.7, 3},
		struct {
			x    float64
			want int32
		}{1.0 - 1e-12, 0},
		struct {
			x    float64
			want int32
		}{2147483647.9, 2147483647},
		struct {
			x    float64
			want int32
		}{-2147483648.0, -2147483648},
	)
	tiIn := make([]Value, len(toI32Samples))
	for i, s := range toI32Samples {
		tiIn[i] = Float64Val(s.x)
	}
	tiBuf, _ := ArrayVal(tiIn)
	tiPlan, err := LowerLayKernel(c, km["evalToI3264"])
	if err != nil {
		t.Fatal(err)
	}
	tiOuts := runScalaLay4Backends(t, tiPlan, []map[string]int{{"N": len(toI32Samples)}}, [][]Value{{tiBuf}}, 0, 0)
	for i, s := range toI32Samples {
		if got := tiOuts[0].Elems[i].I32; got != s.want {
			t.Fatalf("toI32(%.17g): got %d, want %d", s.x, got, s.want)
		}
	}
}

// 2. G6 fault parity (`FAULT_DOMAIN` vs `FAULT_NONFINITE`) and `select(...)` taint masking across F32 & F64
// on vm, c, c-emu, and metal (including the F32 `float32(2147483647) == 2147483648.0f` rounding hazard!).
func TestScalarIntrinsicsFaultParityAndSelectMasking(t *testing.T) {
	const src = `
package faultParity

// op: 0 = ln, 1 = rsqrt, 2 = atan2(x, y), 3 = floorI32, 4 = toI32
kernel def dispatch32(op: I32, x: F32, y: F32): (F32, I32) =
  if (op == 0) (x.ln, 0)
  else if (op == 1) (x.rsqrt, 0)
  else if (op == 2) (x.atan2(y), 0)
  else if (op == 3) (0.0f, x.floorI32)
  else (0.0f, x.toI32)

kernel def dispatch64(op: I32, x: F64, y: F64): (F64, I32) =
  if (op == 0) (x.ln, 0)
  else if (op == 1) (x.rsqrt, 0)
  else if (op == 2) (x.atan2(y), 0)
  else if (op == 3) (0.0d, x.floorI32)
  else (0.0d, x.toI32)

kernel def maskedAll32(neg: F32, big: F32, i: I32): (F32, I32) = {
  val a = select(neg > 0.0f, neg.ln + neg.rsqrt, 2.5f)
  val b = select(big > -100.0f && big < 100.0f, big.floorI32 + big.toI32, i.floorI32 + i.toI32)
  val z = (0.0f).atan2(0.0f)
  (a + z, b)
}

kernel def maskedAll64(neg: F64, big: F64, i: I32): (F64, I32) = {
  val a = select(neg > 0.0d, neg.ln + neg.rsqrt, 3.5d)
  val b = select(big > -100.0d && big < 100.0d, big.floorI32 + big.toI32, i.floorI32 + i.toI32)
  val z = (0.0d).atan2(0.0d)
  (a + z, b)
}
`
	c := parseTestScalaLay(t, src)
	km := c.KernelMap()
	plan := func(name string) *LayKernelPlan {
		p, err := LowerLayKernel(c, km[name])
		if err != nil {
			t.Fatalf("LowerLayKernel(%s): %v", name, err)
		}
		return p
	}
	p32 := plan("dispatch32")
	p64 := plan("dispatch64")

	nan := math.NaN()
	posInf := math.Inf(1)
	negInf := math.Inf(-1)
	domXs := []float64{0.0, math.Copysign(0.0, -1.0), -1e-20, -2.5}
	nfXs := []float64{nan, posInf, negInf}

	okMax32 := float64(float32(2147483520.0))
	ovfMax32 := float64(float32(2147483647)) // 2147483648.0
	okMin32 := float64(float32(-2147483648.0))
	ovfMin32 := float64(math.Nextafter32(-2147483648.0, float32(math.Inf(-1)))) // -2147483904.0

	// Valid F32 boundary & origin checks (atan2(0,0), floorI32, toI32):
	okOuts32 := runScalaLay4Backends(t, p32, nil, [][]Value{
		{IntVal(2), FloatVal64(0.0), FloatVal64(0.0)},
		{IntVal(3), FloatVal64(okMax32), FloatVal64(0.0)},
		{IntVal(3), FloatVal64(okMin32), FloatVal64(0.0)},
		{IntVal(3), FloatVal64(-3.25), FloatVal64(0.0)},
		{IntVal(4), FloatVal64(okMax32), FloatVal64(0.0)},
		{IntVal(4), FloatVal64(okMin32), FloatVal64(0.0)},
		{IntVal(4), FloatVal64(-3.75), FloatVal64(0.0)},
	}, 1e-7, 1e-7)
	if okOuts32[0].Left.AsF64() != 0.0 ||
		okOuts32[1].Right.I32 != 2147483520 || okOuts32[2].Right.I32 != -2147483648 || okOuts32[3].Right.I32 != -4 ||
		okOuts32[4].Right.I32 != 2147483520 || okOuts32[5].Right.I32 != -2147483648 || okOuts32[6].Right.I32 != -3 {
		t.Fatalf("unexpected valid F32 dispatch outputs: %v", okOuts32)
	}

	// Valid F64 boundary & origin checks (atan2(0,0) -> 0.0; toI32(-2147483648.5) -> -2147483648):
	okOuts64 := runScalaLay4Backends(t, p64, nil, [][]Value{
		{IntVal(2), Float64Val(0.0), Float64Val(0.0)},
		{IntVal(4), Float64Val(-2147483648.5), Float64Val(0.0)},
	}, 1e-14, 1e-14)
	if okOuts64[0].Left.AsF64() != 0.0 || okOuts64[1].Right.I32 != -2147483648 {
		t.Fatalf("unexpected valid F64 dispatch outputs: %v", okOuts64)
	}

	// Batch all F32 FAULT_DOMAIN cases (ln <= 0, rsqrt <= 0, floorI32/toI32 out of i32 range):
	var dom32 [][]Value
	for _, op := range []int32{0, 1} {
		for _, x := range domXs {
			dom32 = append(dom32, []Value{IntVal(op), FloatVal64(x), FloatVal64(0.0)})
		}
	}
	for _, op := range []int32{3, 4} {
		for _, x := range []float64{ovfMax32, ovfMin32, 1e20, -1e20} {
			dom32 = append(dom32, []Value{IntVal(op), FloatVal64(x), FloatVal64(0.0)})
		}
	}
	assertExactFaultBatch4Backends(t, p32, nil, dom32, FaultDomain)

	// Batch all F64 FAULT_DOMAIN cases (including -2147483648.5 on floorI32):
	var dom64 [][]Value
	for _, op := range []int32{0, 1} {
		for _, x := range domXs {
			dom64 = append(dom64, []Value{IntVal(op), Float64Val(x), Float64Val(0.0)})
		}
	}
	dom64 = append(dom64, []Value{IntVal(3), Float64Val(-2147483648.5), Float64Val(0.0)})
	for _, op := range []int32{3, 4} {
		for _, x := range []float64{2147483648.0, -2147483649.0, 1e30, -1e30} {
			dom64 = append(dom64, []Value{IntVal(op), Float64Val(x), Float64Val(0.0)})
		}
	}
	assertExactFaultBatch4Backends(t, p64, nil, dom64, FaultDomain)

	// Batch all F32 & F64 FAULT_NONFINITE cases (NaN / +Inf / -Inf across all 5 ops):
	var nf32, nf64 [][]Value
	for _, op := range []int32{0, 1, 3, 4} {
		for _, x := range nfXs {
			nf32 = append(nf32, []Value{IntVal(op), FloatVal64(x), FloatVal64(0.0)})
			nf64 = append(nf64, []Value{IntVal(op), Float64Val(x), Float64Val(0.0)})
		}
	}
	for _, yx := range [][2]float64{{nan, 1.0}, {1.0, nan}, {posInf, 1.0}, {1.0, negInf}} {
		nf32 = append(nf32, []Value{IntVal(2), FloatVal64(yx[0]), FloatVal64(yx[1])})
		nf64 = append(nf64, []Value{IntVal(2), Float64Val(yx[0]), Float64Val(yx[1])})
	}
	assertExactFaultBatch4Backends(t, p32, nil, nf32, FaultNonFinite)
	assertExactFaultBatch4Backends(t, p64, nil, nf64, FaultNonFinite)

	// `select(...)` taint masking + I32 identity `.floorI32`/`.toI32`:
	m32 := runScalaLay4Backends(t, plan("maskedAll32"), nil, [][]Value{
		{FloatVal64(-5.0), FloatVal64(1e20), IntVal(21)},
		{FloatVal64(0.0), FloatVal64(-1e20), IntVal(-7)},
	}, 1e-6, 1e-6)
	if m32[0].Left.AsF64() != 2.5 || m32[0].Right.I32 != 42 || m32[1].Left.AsF64() != 2.5 || m32[1].Right.I32 != -14 {
		t.Fatalf("maskedAll32 = %v, want [(2.5, 42), (2.5, -14)]", m32)
	}
	m64 := runScalaLay4Backends(t, plan("maskedAll64"), nil, [][]Value{
		{Float64Val(0.0), Float64Val(-1e25), IntVal(-9)},
		{Float64Val(-2.0), Float64Val(1e25), IntVal(15)},
	}, 1e-13, 1e-13)
	if m64[0].Left.AsF64() != 3.5 || m64[0].Right.I32 != -18 || m64[1].Left.AsF64() != 3.5 || m64[1].Right.I32 != 30 {
		t.Fatalf("maskedAll64 = %v, want [(3.5, -18), (3.5, 30)]", m64)
	}
}

// 3. `selectPrec`, per-arm precision-scoped literal range checking, `Float.eps`, `Vec3./`, `Complex./`,
// `0 W_dyn` branch specialization, and `PartialEvalBody` compile-time constant folding.
func TestSelectPrecStdlibAndPartialEval(t *testing.T) {
	tmpDir := t.TempDir()
	// Note `1.0e-34` in `onF32`! It is OUTSIDE F64's [1e-28, 1e35] literal range, yet valid in F32's [1.18e-38, 3.40e38],
	// proving that `selectPrec` applies literal range guards strictly to the selected arm for the target precision!
	lamSrc := `
package precPkg

import stdlib.math.*
import stdlib.vec3.*
import stdlib.complex.*

def subF64FloorTol(x) =
  x * 0.0 + selectPrec(1.0e-34, 1.0e-24)

def bundleOps(v, z, s) = {
  val vn = v / s
  val zn = z / s
  val angle = zn.im.atan2(zn.re)
  val mag = (vn.normSq + s.eps).rsqrt
  val lg = (vn.normSq + 1.0).ln
  val idx = (lg * 10.0).floorI32 + (angle * 4.0).toI32
  (lg + angle + mag + s.eps, idx)
}
`
	laySrc := `
package precPkg

import stdlib.math.*
import stdlib.vec3.*
import stdlib.complex.*

def genericTol[T: Float](x: T): T =
  x + selectPrec(1.0e-34, 1.0e-24) + x.eps

kernel def checkTol32(x: F32): (F32, F32, F32) =
  (subF64FloorTol(x), genericTol(x), x.eps)

kernel def checkTol64(x: F64): (F64, F64, F64) =
  (subF64FloorTol(x), genericTol(x), x.eps)

kernel def checkBundle32(v: Vec3[F32], z: Complex[F32], s: F32): (F32, I32) =
  bundleOps(v, z, s)

kernel def checkBundle64(v: Vec3[F64], z: Complex[F64], s: F64): (F64, I32) =
  bundleOps(v, z, s)

kernel def foldAllKnown64(x: F64): (F64, I32) = {
  val cLn = (2.0d).ln
  val cAt = (1.0d).atan2(1.0d)
  val cRs = (4.0d).rsqrt
  val cSp = selectPrec(10.0, 20.0)
  val cIdx = (-3.2d).floorI32 * 10 + (-3.8d).toI32
  (x + (cLn + cAt + cRs + cSp), cIdx)
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "prec", lamSrc, laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile failed: %v", err)
	}
	km := c.KernelMap()

	p32, err := LowerLayKernel(c, km["checkTol32"])
	if err != nil {
		t.Fatal(err)
	}
	out32 := runScalaLay4Backends(t, p32, nil, [][]Value{{FloatVal64(0.0)}}, 1e-13, 1e-6)
	if math.Abs(out32[0].Left.AsF64()-1.0e-34) > 1e-40 {
		t.Fatalf("F32 selectPrec got %.9g, want 1.0e-34", out32[0].Left.AsF64())
	}
	if math.Abs(out32[0].Right.Right.AsF64()-1.1920929e-7) > 1e-13 {
		t.Fatalf("F32 Float.eps got %.9g, want 1.1920929e-7", out32[0].Right.Right.AsF64())
	}

	p64, err := LowerLayKernel(c, km["checkTol64"])
	if err != nil {
		t.Fatal(err)
	}
	out64 := runScalaLay4Backends(t, p64, nil, [][]Value{{Float64Val(0.0)}}, 1e-20, 1e-13)
	if math.Abs(out64[0].Left.AsF64()-1.0e-24) > 1e-36 {
		t.Fatalf("F64 selectPrec got %.17g, want 1.0e-24", out64[0].Left.AsF64())
	}
	if math.Abs(out64[0].Right.Right.AsF64()-2.220446049250313e-16) > 1e-28 {
		t.Fatalf("F64 Float.eps got %.17g, want 2.220446049250313e-16", out64[0].Right.Right.AsF64())
	}

	// Verify bundled Vec3./ and Complex./ across all 4 backends + s == 0 -> FAULT_DIV_ZERO:
	b32Plan, err := LowerLayKernel(c, km["checkBundle32"])
	if err != nil {
		t.Fatal(err)
	}
	b64Plan, err := LowerLayKernel(c, km["checkBundle64"])
	if err != nil {
		t.Fatal(err)
	}
	inB32, _, _, _, err := SpecializeKernelFromJSON(c, km["checkBundle32"], []any{
		map[string]any{"x": 2.0, "y": -4.0, "z": 6.0},
		map[string]any{"re": 2.0, "im": 2.0},
		2.0,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	inB64, _, _, _, err := SpecializeKernelFromJSON(c, km["checkBundle64"], []any{
		map[string]any{"x": 2.0, "y": -4.0, "z": 6.0},
		map[string]any{"re": 2.0, "im": 2.0},
		2.0,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	runScalaLay4Backends(t, b32Plan, nil, [][]Value{inB32}, 2e-6, 2e-6)
	outB64 := runScalaLay4Backends(t, b64Plan, nil, [][]Value{inB64}, 1e-13, 1e-13)
	// vn = (1, -2, 3) -> normSq = 14; zn = (1, 1) -> angle = pi/4; mag = 1/sqrt(14 + eps); lg = ln(15)
	wantVal := math.Log(15.0) + math.Pi/4.0 + 1.0/math.Sqrt(14.0+2.220446049250313e-16) + 2.220446049250313e-16
	piVal := math.Pi
	wantIdx := int32(math.Floor(math.Log(15.0)*10.0)) + int32(piVal) // 27 + 3 = 30
	if math.Abs(outB64[0].Left.AsF64()-wantVal) > 1e-13 || outB64[0].Right.I32 != wantIdx {
		t.Fatalf("checkBundle64 = %s, want (%.17g, %d)", outB64[0].String(), wantVal, wantIdx)
	}
	inZero64, _, _, _, err := SpecializeKernelFromJSON(c, km["checkBundle64"], []any{
		map[string]any{"x": 2.0, "y": -4.0, "z": 6.0},
		map[string]any{"re": 2.0, "im": 2.0},
		0.0,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	assertExactFault4Backends(t, b64Plan, nil, inZero64, FaultDivZero)

	// Verify PartialEvalBody folds Known ln, atan2, rsqrt, selectPrec, floorI32, toI32 to a single runtime add (6.0 W_dyn in F64)!
	foldKD := km["foldAllKnown64"]
	vm := NewVM(c)
	foldOut, err := vm.EvalKernel(foldKD, []Value{Float64Val(1.5)})
	if err != nil {
		t.Fatal(err)
	}
	wantFold := 1.5 + math.Log(2.0) + math.Pi/4.0 + 0.5 + 20.0
	if math.Abs(foldOut.Left.AsF64()-wantFold) > 1e-14 || foldOut.Right.I32 != -43 {
		t.Fatalf("foldAllKnown64 = %s, want (%.17g, -43)", foldOut.String(), wantFold)
	}
	if vm.DynamicOpCost() != 6.0 {
		t.Fatalf("expected Known-folded intrinsics + selectPrec to leave only 1 F64 add (6.0 W_dyn), got %v", vm.DynamicOpCost())
	}

	// Verify per-arm literal range rejection when the SELECTED arm is out of range:
	const badF64Arm = `
package badArm64
kernel def k(x: F64): F64 = x + selectPrec(1.0e-34, 1.0e-34)
`
	if _, err := ast.ParseScalaLay(badF64Arm); err == nil {
		t.Fatalf("expected F64 specialization of selectPrec(_, 1.0e-34) to fail F64 [1e-28, 1e35] range check")
	}
	const okF32Arm = `
package okArm32
kernel def k(x: F32): F32 = x + selectPrec(1.0e-34, 1.0e-34)
`
	if _, err := ast.ParseScalaLay(okF32Arm); err != nil {
		t.Fatalf("expected F32 specialization of selectPrec(1.0e-34, 1.0e-34) to ignore unselected F64 arm, got: %v", err)
	}
	const badF32Arm = `
package badArm32
kernel def k(x: F32): F32 = x + selectPrec(1.0e-40, 1.0e-20)
`
	if _, err := ast.ParseScalaLay(badF32Arm); err == nil {
		t.Fatalf("expected F32 specialization of selectPrec(1.0e-40, _) to fail F32 [1.18e-38, 3.40e38] range check")
	}
}

// 4. G4 Central-FD reverse-mode AD verification, extreme `1e20`/`1e-20` and `(0, 0)` `atan2` cotangents,
// `ln`/`rsqrt` VJP domain fault parity, and compact `lam grad` output size.
func TestScalarIntrinsicsGradCentralFDExtremeAtan2AndCompactPrint(t *testing.T) {
	tmpDir := t.TempDir()
	lamSrc := `
package gradIntrinsics

import stdlib.math.*
import stdlib.vec3.*
import stdlib.complex.*

def panelLogAtanPotential(pt, srcPt, z, scale) = {
  val d = (pt - srcPt) / scale
  val r2 = d.normSq + 0.15
  val invR = r2.rsqrt
  val logTerm = (r2 + scale.eps).ln
  val zn = z / scale
  val phase = (zn.im + d.y).atan2(zn.re + d.x)
  val bucket = (d.z * 3.0).floorI32 + (phase * 2.0).toI32
  val weight = select(bucket >= -100, selectPrec(1.25, 1.25), 0.5)
  weight * (invR + 0.4 * logTerm + 0.7 * phase)
}
`
	laySrc := `
package gradIntrinsics

import stdlib.vec3.*
import stdlib.complex.*

@grad
kernel def pot32(pt: Vec3[F32], srcPt: Vec3[F32], z: Complex[F32], scale: F32): F32 =
  panelLogAtanPotential(pt, srcPt, z, scale)

@grad
kernel def pot64(pt: Vec3[F64], srcPt: Vec3[F64], z: Complex[F64], scale: F64): F64 =
  panelLogAtanPotential(pt, srcPt, z, scale)

@grad
kernel def atan2Only32(y: F32, x: F32): F32 = y.atan2(x)

@grad
kernel def atan2Only64(y: F64, x: F64): F64 = y.atan2(x)

@grad
kernel def lnOnly64(x: F64): F64 = x.ln

@grad
kernel def guardedLn64(x: F64): F64 =
  select(x > 0.0d, x.ln + x.rsqrt, x * 2.0d)
`
	layPath := writeScalaPackageFiles(t, tmpDir, "grad_intrinsics", lamSrc, laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile failed: %v", err)
	}
	potDump, err := FormatScalaSynthesizedGrad(c, "pot64")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(pot64) failed: %v", err)
	}
	potLines := strings.Count(potDump, "\n") + 1
	if potLines > 265 {
		t.Fatalf("expected compact analytical @synthesized grad dump for pot64 (<= 265 lines), got %d lines:\n%s", potLines, potDump)
	}
	if !strings.Contains(potDump, ".rsqrt") || !strings.Contains(potDump, ".ln") || !strings.Contains(potDump, ".atan2(") {
		t.Fatalf("expected analytical .rsqrt, .ln, and .atan2 in synthesized grad dump:\n%s", potDump)
	}
	lnDump, err := FormatScalaSynthesizedGrad(c, "lnOnly64")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(lnOnly64) failed: %v", err)
	}
	if lnLines := strings.Count(lnDump, "\n") + 1; lnLines > 35 {
		t.Fatalf("expected tiny @synthesized grad dump for lnOnly64 (<= 35 lines), got %d lines:\n%s", lnLines, lnDump)
	}
	km := c.KernelMap()

	if HasCCompiler() {
		probs := []LamProblem{
			{
				ID: "pot32",
				Tests: []LamTestCase{
					{
						In: []any{
							map[string]any{"x": 0.75, "y": -0.45, "z": 0.55},
							map[string]any{"x": -0.25, "y": 0.35, "z": -0.15},
							map[string]any{"re": 1.1, "im": -0.6},
							1.4,
						},
						Out: 0.0,
					},
				},
			},
			{
				ID: "pot64",
				Tests: []LamTestCase{
					{
						In: []any{
							map[string]any{"x": 0.75, "y": -0.45, "z": 0.55},
							map[string]any{"x": -0.25, "y": 0.35, "z": -0.15},
							map[string]any{"re": 1.1, "im": -0.6},
							1.4,
						},
						Out: 0.0,
					},
				},
			},
		}
		if _, err := VerifyLamCorpusGrad(c, probs, false, activeGradBackend()); err != nil {
			t.Fatalf("VerifyLamCorpusGrad failed: %v", err)
		}
	}

	// Extreme `atan2` VJP tests: (0, 0) -> (0, 0) with 0 faults; 1e20 and 1e-20 without x^2+y^2 overflow/underflow!
	at32VJP, err := LowerLayKernel(c, km["atan2Only32.vjp"])
	if err != nil {
		t.Fatal(err)
	}
	at64VJP, err := LowerLayKernel(c, km["atan2Only64.vjp"])
	if err != nil {
		t.Fatal(err)
	}

	// (0, 0):
	g0_32 := runScalaLay4Backends(t, at32VJP, nil, [][]Value{{FloatVal64(0.0), FloatVal64(0.0), FloatVal64(1.0)}}, 0, 0)
	if g0_32[0].Fields[0].AsF64() != 0.0 || g0_32[0].Fields[1].AsF64() != 0.0 {
		t.Fatalf("atan2Only32.vjp(0, 0) = %s, want (0, 0)", g0_32[0].String())
	}
	g0_64 := runScalaLay4Backends(t, at64VJP, nil, [][]Value{{Float64Val(0.0), Float64Val(0.0), Float64Val(1.0)}}, 0, 0)
	if g0_64[0].Fields[0].AsF64() != 0.0 || g0_64[0].Fields[1].AsF64() != 0.0 {
		t.Fatalf("atan2Only64.vjp(0, 0) = %s, want (0, 0)", g0_64[0].String())
	}

	// Extreme scales (3e20, -4e20) -> r^2 = 25e40 (overflows IEEE float32 max 3.4e38 unless pre-scaled!)
	// and (-3e-20, 4e-20) -> r^2 = 25e-40 (underflows IEEE float32 to subnormal/0 unless pre-scaled!):
	// Note that for y = 3*s, x = -4*s, dOut = s:
	//   dy * dOut = (x / (x^2 + y^2)) * s = (-4*s / (25*s^2)) * s = -4/25 = -0.16!
	//   dx * dOut = (-y / (x^2 + y^2)) * s = (-3*s / (25*s^2)) * s = -3/25 = -0.12!
	for _, s := range []float64{1.0e20, 1.0e-20} {
		y, x, dOut := 3.0*s, -4.0*s, s
		g32 := runScalaLay4Backends(t, at32VJP, nil, [][]Value{{FloatVal64(y), FloatVal64(x), FloatVal64(dOut)}}, 1e-6, 1e-6)
		if math.Abs(g32[0].Fields[0].AsF64()-(-0.16)) > 1e-6 || math.Abs(g32[0].Fields[1].AsF64()-(-0.12)) > 1e-6 {
			t.Fatalf("F32 atan2.vjp at scale %g overflowed/underflowed: got %s, want (-0.16, -0.12)", s, g32[0].String())
		}
		g64 := runScalaLay4Backends(t, at64VJP, nil, [][]Value{{Float64Val(y), Float64Val(x), Float64Val(dOut)}}, 1e-13, 1e-13)
		if math.Abs(g64[0].Fields[0].AsF64()-(-0.16)) > 1e-13 || math.Abs(g64[0].Fields[1].AsF64()-(-0.12)) > 1e-13 {
			t.Fatalf("F64 atan2.vjp at scale %g overflowed/underflowed: got %s, want (-0.16, -0.12)", s, g64[0].String())
		}
	}

	// `lnOnly64.vjp` raises FAULT_DOMAIN on x <= 0 (including x == 0.0, NOT FAULT_DIV_ZERO!),
	// while `guardedLn64.vjp` produces 0 faults and exact derivative 2.0 when x <= 0!
	lnVJP, err := LowerLayKernel(c, km["lnOnly64.vjp"])
	if err != nil {
		t.Fatal(err)
	}
	assertExactFault4Backends(t, lnVJP, nil, []Value{Float64Val(0.0), Float64Val(1.0)}, FaultDomain)
	assertExactFault4Backends(t, lnVJP, nil, []Value{Float64Val(-2.0), Float64Val(1.0)}, FaultDomain)

	gLnVJP, err := LowerLayKernel(c, km["guardedLn64.vjp"])
	if err != nil {
		t.Fatal(err)
	}
	gMasked := runScalaLay4Backends(t, gLnVJP, nil, [][]Value{{Float64Val(-3.0), Float64Val(1.0)}}, 1e-14, 1e-14)
	if gMasked[0].Fields[0].AsF64() != 2.0 {
		t.Fatalf("guardedLn64.vjp(-3.0, 1.0) = %v, want 2.0", gMasked[0].Fields[0].AsF64())
	}
}

// 5. Non-float (`I32`, `Bool`) and mixed (`(F64, I32)`, `case class PanelHit(flux: F64, matchIdx: I32, hit: Bool)`)
// monoid leaves in `.lay` `reduce2d` across multi-tile split-K (`P = 290 > 256` & `P = 0`), G5 determinism,
// all 4 backends, and `@grad` (`PanelHit.Cot` + `ZeroCot` leaves).
func TestReduce2DNonFloatAndMixedAccumulatorsAndGrad(t *testing.T) {
	tmpDir := t.TempDir()
	laySrc := `
package vlmNeighbors

case class PanelHit(flux: F64, matchIdx: I32, count: I32, anyMatch: Bool)

// Pure I32 1-hot neighbor index + count reduction (eliminates float-encoded binary search!):
kernel def matchNeighborsI32[M, P](queries: Buf[I32, M], keys: Buf[I32, P]): Buf[(I32, I32), M] =
  queries.reduce2d(keys, (-1, 0)) { (q, k) =>
    select(q == k, (k + 1, 1), (0, 0))
  }

// Pure Bool disjunction (||) reduction:
kernel def hasNeighborBool[M, P](queries: Buf[I32, M], keys: Buf[I32, P]): Buf[Bool, M] =
  queries.reduce2d(keys, false) { (q, k) => q == k }

// Mixed local tuple (F64, I32) inside a helper + mixed nominal PanelHit kernel with @grad:
def reduceTupleHelper[M, P](rows: Buf[F64, M], cols: Buf[F64, P]): Buf[(F64, I32), M] =
  rows.reduce2d(cols, (0.0d, 0)) { (r, c) =>
    val prod = r * c
    val pos = select(prod > 0.25d, 1, 0)
    (prod, pos)
  }

@grad
kernel def reduceMixedHits[M, P](
  rows: Buf[F64, M],
  rowTag: Buf[I32, M],
  cols: Buf[F64, P],
  colTag: Buf[I32, P],
): Buf[PanelHit, M] = {
  val base = reduceTupleHelper(rows, cols)
  val rZip = rows.zip(rowTag)
  val cZip = cols.zip(colTag)
  val hits = rZip.reduce2d(cZip, PanelHit(1.5d, 0, 0, false)) { (rt, ct) =>
    val (r, rId) = rt
    val (c, cId) = ct
    val matched = rId == cId
    val contrib = (r - c) * (r - c)
    PanelHit(
      select(matched, contrib, 0.25d * contrib),
      select(matched, cId, 0),
      select(matched, 1, 0),
      matched,
    )
  }
  hits.zip(base).map { (h, b) =>
    PanelHit(h.flux + b._1, h.matchIdx, h.count + b._2, h.anyMatch)
  }.toBuf
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "vlm_neighbors", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile failed: %v", err)
	}
	km := c.KernelMap()

	// Multi-tile split-K dimension P = 290 (> 256 tile threshold on Metal!) and M = 5:
	const M = 5
	const P = 290
	qVals := []Value{IntVal(0), IntVal(257), IntVal(289), IntVal(999), IntVal(128)}
	kVals := make([]Value, P)
	for p := 0; p < P; p++ {
		kVals[p] = IntVal(int32(p))
	}
	qBuf, _ := ArrayVal(qVals)
	kBuf, _ := ArrayVal(kVals)

	i32Plan, err := LowerLayKernel(c, km["matchNeighborsI32"])
	if err != nil {
		t.Fatal(err)
	}
	i32Outs := runScalaLay4Backends(t, i32Plan, []map[string]int{{"M": M, "P": P}}, [][]Value{{qBuf, kBuf}}, 0, 0)
	// With zero = (-1, 0) and 1-hot contribution (k + 1, 1), matched key k yields (-1 + k + 1, 1) == (k, 1),
	// and unmatched query 999 yields (-1, 0)!
	wantMatches := [][2]int32{{0, 1}, {257, 1}, {289, 1}, {-1, 0}, {128, 1}}
	for m := 0; m < M; m++ {
		gotIdx := i32Outs[0].Elems[m].Left.I32
		gotCnt := i32Outs[0].Elems[m].Right.I32
		if gotIdx != wantMatches[m][0] || gotCnt != wantMatches[m][1] {
			t.Fatalf("row %d I32 reduce2d = (%d, %d), want (%d, %d)", m, gotIdx, gotCnt, wantMatches[m][0], wantMatches[m][1])
		}
	}

	// Also verify empty P == 0 returns `zero` = (-1, 0) across all 4 backends:
	emptyKeys, _ := TypedArrayVal(nil, ScalarShape(KindInt))
	emptyOut := runScalaLay4Backends(t, i32Plan, []map[string]int{{"M": M, "P": 0}}, [][]Value{{qBuf, emptyKeys}}, 0, 0)
	for m := 0; m < M; m++ {
		if emptyOut[0].Elems[m].Left.I32 != -1 || emptyOut[0].Elems[m].Right.I32 != 0 {
			t.Fatalf("P == 0 row %d = %s, want (-1, 0)", m, emptyOut[0].Elems[m].String())
		}
	}

	boolPlan, err := LowerLayKernel(c, km["hasNeighborBool"])
	if err != nil {
		t.Fatal(err)
	}
	boolOuts := runScalaLay4Backends(t, boolPlan, []map[string]int{{"M": M, "P": P}}, [][]Value{{qBuf, kBuf}}, 0, 0)
	wantBools := []bool{true, true, true, false, true}
	for m := 0; m < M; m++ {
		if boolOuts[0].Elems[m].Bool != wantBools[m] {
			t.Fatalf("row %d Bool reduce2d = %v, want %v", m, boolOuts[0].Elems[m].Bool, wantBools[m])
		}
	}

	// Mixed `PanelHit` split-K primal across all 4 backends + G5 bit-identical determinism check:
	rowF := make([]Value, M)
	rowT := make([]Value, M)
	for m := 0; m < M; m++ {
		rowF[m] = Float64Val(0.3 + 0.25*float64(m))
		rowT[m] = qVals[m]
	}
	colF := make([]Value, P)
	colT := make([]Value, P)
	for p := 0; p < P; p++ {
		colF[p] = Float64Val(0.1 + 0.01*float64(p%17))
		colT[p] = IntVal(int32(p))
	}
	rowFBuf, _ := ArrayVal(rowF)
	rowTBuf, _ := ArrayVal(rowT)
	colFBuf, _ := ArrayVal(colF)
	colTBuf, _ := ArrayVal(colT)

	mixPlan, err := LowerLayKernel(c, km["reduceMixedHits"])
	if err != nil {
		t.Fatal(err)
	}
	dims := []map[string]int{{"M": M, "P": P}}
	ins := [][]Value{{rowFBuf, rowTBuf, colFBuf, colTBuf}}
	mixOut1 := runScalaLay4Backends(t, mixPlan, dims, ins, 1e-11, 1e-11)
	if HasMetalDevice() {
		mtl1, err := EvalCompiledLayBatchWithDims(mixPlan, dims, ins, TargetMetal)
		if err != nil || mtl1[0].Err != nil {
			t.Fatalf("Metal run 1 failed: %v / %v", err, mtl1)
		}
		mtl2, err := EvalCompiledLayBatchWithDims(mixPlan, dims, ins, TargetMetal)
		if err != nil || mtl2[0].Err != nil {
			t.Fatalf("Metal run 2 failed: %v / %v", err, mtl2)
		}
		if mtl1[0].Val.String() != mtl2[0].Val.String() {
			t.Fatalf("G5 Metal determinism failure:\n  run1: %s\n  run2: %s", mtl1[0].Val.String(), mtl2[0].Val.String())
		}
	}
	// Verify integer & bool fields of mixed `PanelHit`:
	if mixOut1[0].Elems[1].Fields[1].I32 != 257 || !mixOut1[0].Elems[1].Fields[3].Bool {
		t.Fatalf("row 1 PanelHit = %s, want matchIdx=257 anyMatch=true", mixOut1[0].Elems[1].String())
	}
	if mixOut1[0].Elems[3].Fields[1].I32 != 0 || mixOut1[0].Elems[3].Fields[3].Bool {
		t.Fatalf("row 3 PanelHit = %s, want matchIdx=0 anyMatch=false", mixOut1[0].Elems[3].String())
	}

	// Verify `@grad` on `reduceMixedHits` (`PanelHit.Cot` stripping I32/Bool leaves, omitting `rowTag`/`colTag`
	// from `reduceMixedHits.Grad`, and passing G4 central-FD across all 4 backends!):
	if HasCCompiler() {
		probs := []LamProblem{
			{
				ID: "reduceMixedHits",
				Tests: []LamTestCase{
					{
						In: []any{
							[]any{0.35, -0.55, 0.85},
							[]any{1, 9, 3},
							[]any{0.2, -0.4, 0.5, 0.7, -0.1},
							[]any{0, 1, 2, 3, 4},
						},
						Out: []any{},
					},
				},
			},
		}
		if _, err := VerifyLamCorpusGrad(c, probs, false, activeGradBackend()); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(reduceMixedHits) failed: %v", err)
		}
	}
}

// 6. PR #59 review regression suite covering all 6 review items:
//    (1) `OpAtan2` reverse-mode AD with `I32` operand (`1.atan2(x)`, `y.atan2(n)`, including `INT32_MIN`),
//    (2) `OpRsqrt` reverse-mode AD `r^3` overflow avoidance (`x = 1e-27` with `dv = 0.0`, `0_adj`, and `dv = 1e-10`),
//    (3) `verifyFloatMetasResolvedAndInRange` respecting explicit precision casts inside `selectPrec` arms,
//    (4) `selectPrec` ambient resolution symmetry across `.lay` (`val tol = selectPrec(...); x.toF64 + tol`) and `.lam` (`def steps(x) = selectPrec(20, 40)`),
//    (5) standalone `.lam` `selectPrec` / `KindFloatLit` (`evalConstPolyFloat64`, `(1e-23 * 1e-23).ln`, `AltF64SelectPrec`, mixed `F32`+`F64` scope),
//    (6) `F32`-oracle `G6` parity on `(-2147483648.0f - 0.5f).floorI32` and `F32`-overflowed `(1e30f * 1e30f).{ln, rsqrt, atan2}`.
func TestReviewRegressionsPR59(t *testing.T) {
	// --- Item 1 & Item 2: OpAtan2 with I32 operand + OpRsqrt small-x r^3 overflow avoidance ---
	t.Run("Atan2IntOperandAndRsqrtSmallXGrad", func(t *testing.T) {
		tmpDir := t.TempDir()
		lamSrc := `
package revAD

def atan2IntLam(x, n) = 1.atan2(x) + x.atan2(2) + x.atan2(n) + n.atan2(x)
`
		laySrc := `
package revAD

@grad
kernel def atan2Int32(x: F32, n: I32): F32 =
  atan2IntLam(x, n)

@grad
kernel def atan2Int64(y: F64, n: I32): F64 =
  atan2IntLam(y, n)

@grad
kernel def rsqrtTiny32(x: F32): F32 = x.rsqrt

@grad
kernel def rsqrtTiny64(x: F64): F64 = x.rsqrt

@grad
kernel def rsqrtGuarded64(active: Bool, x: F64): F64 =
  select(active, x.rsqrt, x * 2.0d)
`
		layPath := writeScalaPackageFiles(t, tmpDir, "rev_ad", lamSrc, laySrc)
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile failed: %v", err)
		}
		km := c.KernelMap()

		if HasCCompiler() {
			probs := []LamProblem{
				{
					ID: "atan2Int32",
					Tests: []LamTestCase{
						{In: []any{0.75, 3}, Out: 0.0},
						{In: []any{-1.25, -2}, Out: 0.0},
					},
				},
				{
					ID: "atan2Int64",
					Tests: []LamTestCase{
						{In: []any{0.75, 3}, Out: 0.0},
						{In: []any{-1.25, -2}, Out: 0.0},
					},
				},
			}
			if _, err := VerifyLamCorpusGrad(c, probs, false, activeGradBackend()); err != nil {
				t.Fatalf("VerifyLamCorpusGrad(atan2Int32/64) failed: %v", err)
			}
		}

		// Also test INT32_MIN as the I32 operand to atan2 VJP across all 4 backends (verifying no INT32_MIN negation wrap):
		atMinPlan, err := LowerLayKernel(c, km["atan2Int64.vjp"])
		if err != nil {
			t.Fatal(err)
		}
		runScalaLay4Backends(t, atMinPlan, nil, [][]Value{{Float64Val(1.5), IntVal(math.MinInt32), Float64Val(1.0)}}, 1e-12, 1e-12)

		// Item 2: x = 1e-27 -> r = 3.16227766e13, r^3 = 3.16227766e40 > FLT_MAX (3.40e38)!
		// Verify dv = 0.0, 0_adj (active = false), and dv = 1e-10 produce 0 faults and exact analytical derivative across all 4 backends:
		rs64VJP, err := LowerLayKernel(c, km["rsqrtTiny64.vjp"])
		if err != nil {
			t.Fatal(err)
		}
		rs32VJP, err := LowerLayKernel(c, km["rsqrtTiny32.vjp"])
		if err != nil {
			t.Fatal(err)
		}
		rsGuardVJP, err := LowerLayKernel(c, km["rsqrtGuarded64.vjp"])
		if err != nil {
			t.Fatal(err)
		}

		xTiny := 1.0e-27
		dvSmall := 1.0e-10
		wantGradTiny := -0.5 * dvSmall * math.Pow(xTiny, -1.5) // -1.5811388300841895e30 (well inside F32 & df64!)

		outs64 := runScalaLay4Backends(t, rs64VJP, nil, [][]Value{
			{Float64Val(xTiny), Float64Val(0.0)},
			{Float64Val(xTiny), Float64Val(dvSmall)},
		}, 1e-13, 1e-13)
		if outs64[0].Fields[0].AsF64() != 0.0 {
			t.Fatalf("rsqrtTiny64.vjp(1e-27, 0.0) = %v, want 0.0", outs64[0].Fields[0].AsF64())
		}
		if got := outs64[1].Fields[0].AsF64(); math.Abs(got-wantGradTiny) > 1e-13*math.Abs(wantGradTiny) {
			t.Fatalf("rsqrtTiny64.vjp(1e-27, 1e-10) = %.17g, want %.17g", got, wantGradTiny)
		}

		outs32 := runScalaLay4Backends(t, rs32VJP, nil, [][]Value{
			{FloatVal64(xTiny), FloatVal64(0.0)},
			{FloatVal64(xTiny), FloatVal64(dvSmall)},
		}, 2e-6, 2e-6)
		if outs32[0].Fields[0].AsF64() != 0.0 {
			t.Fatalf("rsqrtTiny32.vjp(1e-27, 0.0) = %v, want 0.0", outs32[0].Fields[0].AsF64())
		}

		gOut := runScalaLay4Backends(t, rsGuardVJP, nil, [][]Value{
			{BoolVal(false), Float64Val(xTiny), Float64Val(1.0)},
		}, 1e-14, 1e-14)
		if gOut[0].Fields[0].AsF64() != 2.0 {
			t.Fatalf("rsqrtGuarded64.vjp(false, 1e-27, 1.0) = %v, want 2.0", gOut[0].Fields[0].AsF64())
		}
	})

	// --- Item 3 & Item 4: Explicit casts inside selectPrec arms + .lay/.lam ambient resolution symmetry ---
	t.Run("SelectPrecExplicitCastsAndAmbientSymmetry", func(t *testing.T) {
		// Item 3a: `1.0e-34 * x.toF64` inside `onF32` has concrete type F64 -> MUST reject 1.0e-34 (< 1e-28)!
		const badCastInF32ArmLay = `
package badCast32
kernel def k(x: F32): F32 = selectPrec((1.0e-34 * x.toF64).toF32, 1.0e-24 * x)
`
		if _, err := ast.ParseScalaLay(badCastInF32ArmLay); err == nil {
			t.Fatalf("expected F64-typed literal 1.0e-34 inside onF32 arm to fail F64 range check (.lay)")
		}
		const badCastInF32ArmLam = `
package badCastLam
def f(x) = selectPrec((1.0e-34 * x.toF64).toF32, 1.0e-24 * x)
`
		const badCastInF32ArmCaller = `
package badCastLam
kernel def k(x: F32): F32 = f(x)
`
		if _, err := ast.ParseScalaLayWithCompanion(badCastInF32ArmLam, badCastInF32ArmCaller); err == nil {
			t.Fatalf("expected F64-typed literal 1.0e-34 inside onF32 arm to fail F64 range check (.lam)")
		}

		// Item 3b + Item 4:
		// - `selectPrec(1.0e-20, (1.0e-34 * x.toF32).toF64)` at F64 MUST accept `1.0e-34` as F32!
		// - `.lay` `val tol = selectPrec(1.0e-34, 1.0e-24); x.toF64 + tol` with `x: F32` MUST unify `tol` with F64 (`1.0e-24`), not lock to ambient `x: F32`!
		// - `.lay` `selectPrec(20, 40)` with `x: F64` and `.lam` `def steps(x) = selectPrec(20, 40)` (including `steps(x.toF64)` from `x: F32`) MUST resolve via ambient float!
		const goodLam = `
package ambSym
def steps(x) = selectPrec(20, 40)
def outerFromF32(x) = steps(x.toF64)
def castF32InsideF64Arm(x) = selectPrec(1.0e-20 * x, (1.0e-34 * x.toF32).toF64)
`
		const goodLay = `
package ambSym

kernel def layDownstreamUnify(x: F32): F64 = {
  val tol = selectPrec(1.0e-34, 1.0e-24)
  x.toF64 + tol
}

kernel def layCastF32InF64Arm(x: F64): F64 =
  selectPrec(1.0e-20, (1.0e-34 * x.toF32).toF64) + castF32InsideF64Arm(x)

kernel def checkSteps(x32: F32, y64: F64): (I32, I32, I32, I32) = {
  val layInt64 = {
    def helper(z: F64): I32 = selectPrec(20, 40)
    helper(y64)
  }
  (steps(x32), steps(y64), outerFromF32(x32), layInt64)
}
`
		// Note: nested `def` inside block is not in Scala-lite grammar; keep `helper` top-level:
		goodLayClean := strings.ReplaceAll(goodLay, `kernel def checkSteps(x32: F32, y64: F64): (I32, I32, I32, I32) = {
  val layInt64 = {
    def helper(z: F64): I32 = selectPrec(20, 40)
    helper(y64)
  }
  (steps(x32), steps(y64), outerFromF32(x32), layInt64)
}`, `def layHelperInt(z: F64): I32 = selectPrec(20, 40)

kernel def checkSteps(x32: F32, y64: F64): (I32, I32, I32, I32) =
  (steps(x32), steps(y64), outerFromF32(x32), layHelperInt(y64))`)

		c := parseTestScalaCompanion(t, goodLam, goodLayClean)
		km := c.KernelMap()

		pUnify, err := LowerLayKernel(c, km["layDownstreamUnify"])
		if err != nil {
			t.Fatal(err)
		}
		uOut := runScalaLay4Backends(t, pUnify, nil, [][]Value{{FloatVal64(0.0)}}, 1e-30, 1e-13)
		if math.Abs(uOut[0].AsF64()-1.0e-24) > 1e-36 {
			t.Fatalf("layDownstreamUnify(0) = %.17g, want 1.0e-24", uOut[0].AsF64())
		}

		pCast, err := LowerLayKernel(c, km["layCastF32InF64Arm"])
		if err != nil {
			t.Fatal(err)
		}
		cOut := runScalaLay4Backends(t, pCast, nil, [][]Value{{Float64Val(1.0)}}, 1e-30, 1e-6)
		if math.Abs(cOut[0].AsF64()-2.0e-34) > 1e-39 {
			t.Fatalf("layCastF32InF64Arm(1.0) = %.17g, want 2.0e-34", cOut[0].AsF64())
		}

		pSteps, err := LowerLayKernel(c, km["checkSteps"])
		if err != nil {
			t.Fatal(err)
		}
		sOut := runScalaLay4Backends(t, pSteps, nil, [][]Value{{FloatVal64(1.0), Float64Val(1.0)}}, 0, 0)
		// 4-tuple: Left=20, Right.Left=40, Right.Right.Left=40, Right.Right.Right=40
		s0 := sOut[0].Left.I32
		s1 := sOut[0].Right.Left.I32
		s2 := sOut[0].Right.Right.Left.I32
		s3 := sOut[0].Right.Right.Right.I32
		if s0 != 20 || s1 != 40 || s2 != 40 || s3 != 40 {
			t.Fatalf("checkSteps = (%d, %d, %d, %d), want (20, 40, 40, 40)", s0, s1, s2, s3)
		}
	})

	// --- Item 5: Standalone .lam selectPrec / KindFloatLit edge cases ---
	t.Run("StandaloneLamSelectPrecAndUnderflowLn", func(t *testing.T) {
		// 5a. `(1e-23 * 1e-23).ln` in `.lam` (`1e-23` is valid in both F32 and F64, product `1e-46` underflows F32 to 0 -> FAULT_DOMAIN, valid in F64!):
		const underLam = `
package underLn
def prodLn(x) = {
  val tiny = 1.0e-23 * 1.0e-23
  x + tiny.ln
}
`
		const underLay = `
package underLn
kernel def asF64(x: F64): F64 = prodLn(x)
kernel def uncondF32(x: F32): F32 = prodLn(x)
kernel def knownDeadSelectF32(x: F32): F32 = select(false, prodLn(x), 5.0f)
kernel def mapBranchF32[N](xs: Buf[F32, N]): Buf[F32, N] =
  xs.map { x => if (x > 0.0f) prodLn(x) else 7.0f }
`
		cUnder := parseTestScalaCompanion(t, underLam, underLay)
		kmU := cUnder.KernelMap()
		p64, err := LowerLayKernel(cUnder, kmU["asF64"])
		if err != nil {
			t.Fatal(err)
		}
		out64 := runScalaLay4Backends(t, p64, nil, [][]Value{{Float64Val(1.0)}}, 1e-12, 1e-12)
		want64 := 1.0 + math.Log(1.0e-46)
		if math.Abs(out64[0].AsF64()-want64) > 1e-11 {
			t.Fatalf("asF64((1e-23*1e-23).ln) = %.17g, want %.17g", out64[0].AsF64(), want64)
		}
		// Unconditional F32 specialization must fail at compile/PE time with CompileTimeFaultError(FAULT_DOMAIN):
		var ctf *CompileTimeFaultError
		if _, err := LowerLayKernel(cUnder, kmU["uncondF32"]); !errors.As(err, &ctf) || ctf.Fault != FaultDomain {
			t.Fatalf("expected CompileTimeFaultError(FAULT_DOMAIN) on unconditional F32 (1e-23*1e-23).ln, got: %v", err)
		}
		// Known(false) `select` eliminates the F32 KnownFault cleanly:
		pDead32, err := LowerLayKernel(cUnder, kmU["knownDeadSelectF32"])
		if err != nil {
			t.Fatal(err)
		}
		deadOut := runScalaLay4Backends(t, pDead32, nil, [][]Value{{FloatVal64(1.0)}}, 1e-6, 1e-6)
		if deadOut[0].AsF64() != 5.0 {
			t.Fatalf("knownDeadSelectF32 = %v, want 5.0", deadOut[0])
		}
		// Dynamic per-thread `if/else` inside `.map`: faults with FAULT_DOMAIN when x > 0, succeeds with 7.0f when x <= 0!
		pMap32, err := LowerLayKernel(cUnder, kmU["mapBranchF32"])
		if err != nil {
			t.Fatal(err)
		}
		posBuf, _ := ArrayVal([]Value{FloatVal64(1.0)})
		negBuf, _ := ArrayVal([]Value{FloatVal64(-1.0)})
		assertExactFault4Backends(t, pMap32, map[string]int{"N": 1}, []Value{posBuf}, FaultDomain)
		ok32 := runScalaLay4Backends(t, pMap32, []map[string]int{{"N": 1}}, [][]Value{{negBuf}}, 1e-6, 1e-6)
		if ok32[0].Elems[0].AsF64() != 7.0 {
			t.Fatalf("mapBranchF32([-1.0]) = %v, want [7.0]", ok32[0])
		}

		// 5b. Standalone raw AST corpus (unmonomorphized `OpSelectPrec`) across VM, PE, Compiler (`evalConstPolyFloat64`), and GradCorpus:
		InitLamPrimitives()
		// Build a raw standalone `.lam` corpus with `OpSelectPrec(1.0, 2.0) < 1.5` and `(OpSelectPrec(1.0, 2.0) + 3.0)`
		rawSel := ast.MakeSelectPrec(astFloat(1.0), astFloat(2.0))
		cmpExpr := ast.MakePrimSend(ast.DialectScala, ast.OpLt, &rawSel, astFloat(1.5))
		xIdent := astIdent("x")
		addTen := ast.MakePrimSend(ast.DialectScala, ast.OpAdd, &xIdent, astFloat(10.0))
		addTwenty := ast.MakePrimSend(ast.DialectScala, ast.OpAdd, &xIdent, astFloat(20.0))
		selBranch := ast.MakePrimSend(ast.DialectScala, ast.OpSelect, &cmpExpr, addTen, addTwenty)

		sumSel := ast.MakeSelectPrec(astFloat(1.0), astFloat(2.0))
		sumThree := ast.MakePrimSend(ast.DialectScala, ast.OpAdd, &sumSel, astFloat(3.0))
		sumTo64 := ast.MakePrimSend(ast.DialectScala, ast.OpToF64, &sumThree)
		sum3 := sumThree.Clone()
		sumTo32 := ast.MakePrimSend(ast.DialectScala, ast.OpToF32, &sum3)

		rawCorpus := parseTestScalaLay(t, `
package rawStandalone
kernel def kCmp32(x: F32): F32 = x
kernel def kCmp64(x: F64): F64 = x
`)
		rawCorpus.Methods = append(rawCorpus.Methods,
			ast.MethodDecl{Module: rawCorpus.Module, Selector: "polyCmp", Params: []string{"x"}, Body: ast.Body{Result: selBranch}},
			ast.MethodDecl{Module: rawCorpus.Module, Selector: "altTo64", Params: nil, Body: ast.Body{Result: sumTo64}},
			ast.MethodDecl{Module: rawCorpus.Module, Selector: "altTo32", Params: nil, Body: ast.Body{Result: sumTo32}},
			ast.MethodDecl{Module: rawCorpus.Module, Selector: "ambigInt", Params: []string{"x", "y"}, Body: ast.Body{
				Result: ast.MakeSelectPrec(astInt(10), astInt(20)),
			}},
		)
		for ki := range rawCorpus.Kernels {
			rawCorpus.Kernels[ki].Body = ast.Body{Result: ast.Expr{
				Kind: ast.ExprSend, SendKind: ast.SendModuleMethod,
				TargetModule: rawCorpus.Module, Selector: "polyCmp", Args: []ast.Expr{astIdent("x")},
			}}
		}
		if err := rawCorpus.ValidateAndSortDAG(); err != nil {
			t.Fatalf("rawCorpus ValidateAndSortDAG: %v", err)
		}
		rawVM := NewVM(rawCorpus)
		mm := rawCorpus.ModuleMethodMap()
		v64, err := rawVM.EvalMethod(mm[rawCorpus.Module+".altTo64"], nil)
		if err != nil || v64.AsF64() != 5.0 {
			t.Fatalf("VM (selectPrec(1, 2) + 3).toF64 = (%v, %v), want 5.0", v64, err)
		}
		v32, err := rawVM.EvalMethod(mm[rawCorpus.Module+".altTo32"], nil)
		if err != nil || v32.AsF64() != 4.0 {
			t.Fatalf("VM (selectPrec(1, 2) + 3).toF32 = (%v, %v), want 4.0", v32, err)
		}

		// Verify `polySelectPrec` with differing arms (1.0 vs 2.0) in `evalConstPolyFloat64`:
		// At F32: 1.0 < 1.5 is true -> x + 10 = 15; at F64: 2.0 < 1.5 is false -> x + 20 = 25!
		rawKM := rawCorpus.KernelMap()
		k32Out, err := rawVM.EvalKernel(rawKM["kCmp32"], []Value{FloatVal64(5.0)})
		if err != nil || k32Out.AsF64() != 15.0 {
			t.Fatalf("VM kCmp32(5) = (%v, %v), want 15.0", k32Out, err)
		}
		k64Out, err := rawVM.EvalKernel(rawKM["kCmp64"], []Value{Float64Val(5.0)})
		if err != nil || k64Out.AsF64() != 25.0 {
			t.Fatalf("VM kCmp64(5) = (%v, %v), want 25.0", k64Out, err)
		}
		if HasCCompiler() {
			c32Out, err := EvalCompiledCKernel(rawCorpus, rawKM["kCmp32"], []Value{FloatVal64(5.0)}, ScalarShape(KindFloat))
			if err != nil || c32Out.AsF64() != 15.0 {
				t.Fatalf("TargetC kCmp32(5) = (%v, %v), want 15.0", c32Out, err)
			}
			c64Out, err := EvalCompiledCKernel(rawCorpus, rawKM["kCmp64"], []Value{Float64Val(5.0)}, ScalarShape(KindFloat64))
			if err != nil || c64Out.AsF64() != 25.0 {
				t.Fatalf("TargetC kCmp64(5) = (%v, %v), want 25.0", c64Out, err)
			}
		}

		// Verify ambiguous non-float `selectPrec(10, 20)` in mixed (F32, F64) scope errors cleanly in VM, PE, and ANF grad:
		ambMD := mm[rawCorpus.Module+".ambigInt"]
		if _, err := rawVM.EvalMethod(ambMD, []Value{FloatVal64(1.0), Float64Val(2.0)}); err == nil {
			t.Fatalf("expected VM error on ambiguous non-float selectPrec in mixed F32/F64 scope")
		}
		if _, err := PartialEvalBody(rawCorpus, ambMD.Body, false, Shape{}, []string{"x", "y"}, []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat64)}, PEOptions{}); err == nil {
			t.Fatalf("expected PE error on ambiguous non-float selectPrec in mixed F32/F64 scope")
		}
		anfL := newANFLowerer(rawCorpus)
		if _, err := anfL.lowerEntry(ambMD.Body, false, Shape{}, false, []string{"x", "y"}, []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat64)}, []bool{true, true}, nil); err == nil {
			t.Fatalf("expected ANF grad error on ambiguous non-float selectPrec in mixed F32/F64 scope")
		}
		ambFloatBody := ast.Body{Result: ast.MakePrimSend(ast.DialectScala, ast.OpAdd,
			func() *ast.Expr { e := astIdent("y"); return &e }(),
			ast.MakeSelectPrec(astFloat(1.0), astFloat(2.0)),
		)}
		fn64, err := anfL.lowerEntry(ambFloatBody, false, Shape{}, false, []string{"x", "y"}, []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat64)}, []bool{true, true}, nil)
		if err != nil || fn64.OutShape.Kind != KindFloat64 {
			t.Fatalf("expected mixed-scope y64 + selectPrec(1.0, 2.0) to resolve to F64 in ANF grad, got (%v, %v)", fn64, err)
		}

		// Also verify `propagateVMScalaLitRange` on standalone VM `OpLn` / `OpRsqrt` / `OpAtan2`:
		outRangeLit := astFloat(1.0e-32) // valid in F32, out-of-range in F64!
		for _, prim := range []ast.PrimOp{ast.OpLn, ast.OpRsqrt, ast.OpAtan2} {
			var call ast.Expr
			if prim == ast.OpAtan2 {
				litCp := outRangeLit
				call = ast.MakePrimSend(ast.DialectScala, prim, &litCp, astFloat(1.0))
			} else {
				litCp := outRangeLit
				call = ast.MakePrimSend(ast.DialectScala, prim, &litCp)
			}
			to64 := ast.MakePrimSend(ast.DialectScala, ast.OpToF64, &call)
			mdProbe := ast.MethodDecl{Module: "RawStandalone", Selector: "probe", Body: ast.Body{Result: to64}}
			if _, err := NewVM(rawCorpus).EvalMethod(mdProbe, nil); err == nil {
				t.Fatalf("expected VM F64 literal range error on (1e-32).%v.toF64", prim)
			}
		}
	})

	// --- Item 6: F32-oracle G6 parity on (-2147483648.0f - 0.5f).floorI32 and F32-overflowed ln/rsqrt/atan2 ---
	t.Run("F32OracleG6ParityEdgeCases", func(t *testing.T) {
		const src = `
package f32Oracle

kernel def minBoundMinusHalf(base: F32, half: F32): (I32, I32) = {
  val v = base - half
  (v.floorI32, v.toI32)
}

// op: 0 = (big*big).ln, 1 = (-big*big).ln, 2 = (big*big).rsqrt, 3 = (big*big).atan2(1.0f), 4 = (1.0f).atan2(-big*big)
kernel def overflowedF32Ops(op: I32, big: F32): F32 = {
  val sq = big * big
  if (op == 0) sq.ln
  else if (op == 1) (-sq).ln
  else if (op == 2) sq.rsqrt
  else if (op == 3) sq.atan2(1.0f)
  else (1.0f).atan2(-sq)
}
`
		c := parseTestScalaLay(t, src)
		km := c.KernelMap()

		// (-2147483648.0f - 0.5f) rounds to -2147483648.0f in F32 (and is -2147483648.5 in 64-bit double):
		// All 4 backends must succeed with 0 faults and return (-2147483648, -2147483648)!
		pMin, err := LowerLayKernel(c, km["minBoundMinusHalf"])
		if err != nil {
			t.Fatal(err)
		}
		minOuts := runScalaLay4Backends(t, pMin, nil, [][]Value{
			{FloatVal64(-2147483648.0), FloatVal64(0.5)},
		}, 0, 0)
		if minOuts[0].Left.I32 != math.MinInt32 || minOuts[0].Right.I32 != math.MinInt32 {
			t.Fatalf("minBoundMinusHalf = (%d, %d), want (%d, %d)",
				minOuts[0].Left.I32, minOuts[0].Right.I32, math.MinInt32, math.MinInt32)
		}

		// At big = 1e30f, sq = 1e60 is finite in double but +Inf in float32 -> ALL 5 ops must raise exact FAULT_NONFINITE!
		pOvf, err := LowerLayKernel(c, km["overflowedF32Ops"])
		if err != nil {
			t.Fatal(err)
		}
		var ovfBatch [][]Value
		for op := int32(0); op < 5; op++ {
			ovfBatch = append(ovfBatch, []Value{IntVal(op), FloatVal64(1.0e30)})
		}
		assertExactFaultBatch4Backends(t, pOvf, nil, ovfBatch, FaultNonFinite)
	})
}
