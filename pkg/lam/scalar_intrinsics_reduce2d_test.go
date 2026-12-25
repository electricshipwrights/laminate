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
