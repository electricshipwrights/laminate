package lam

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func parseTestScalaLay(t *testing.T, laySrc string) *ast.Corpus {
	t.Helper()
	InitLamPrimitives()
	c, err := ast.ParseScalaLay(laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLay failed: %v\nSource:\n%s", err, laySrc)
	}
	if err := c.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG failed: %v", err)
	}
	return c
}

func parseTestScalaCompanion(t *testing.T, lamSrc, laySrc string) *ast.Corpus {
	t.Helper()
	InitLamPrimitives()
	c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion failed: %v\n.lam:\n%s\n.lay:\n%s", err, lamSrc, laySrc)
	}
	if err := c.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG failed: %v", err)
	}
	return c
}

func singleKernelCorpus(c *ast.Corpus) *ast.Corpus {
	return c.Clone()
}

// TestDF64NonContractionCAndMetal verifies that TwoProd and TwoSum error-free transforms
// are NOT contracted or algebraically collapsed by clang -O3 (TargetCEmu) or Apple Metal MSL
// (TargetMetal under MTLMathModeSafe + MTLMathFloatingPointFunctionsPrecise).
func TestDF64NonContractionCAndMetal(t *testing.T) {
	const src = `
package nonContract

// 1. TwoProd + TwoSum: (1 + u)*(1 + u) - 1 - 2*u == u^2 for u = 2^-20 (0 in f32, exact 2^-40 in df64)
kernel def twoProdResidual(u: F64): F64 = {
  val one = 1.0d
  val a = one + u
  val sq = a * a
  sq - one - (u + u)
}

// 2. TwoSum priest cancellation: ((a + eps) + negA) where a = 1.0, eps = 2^-30, negA = -1.0
kernel def twoSumResidual(a: F64, eps: F64, negA: F64): F64 = {
  val s = a + eps
  s + negA
}
`
	c := parseTestScalaLay(t, src)
	km := c.KernelMap()

	u := math.Ldexp(1.0, -20)      // 2^-20 (exact in f32)
	wantU2 := math.Ldexp(1.0, -40) // 2^-40 = 9.094947017729282e-13 (lost completely in f32!)
	eps := math.Ldexp(1.0, -30)    // 2^-30 = 9.313225746154785e-10 (lost completely if TwoSum contracts!)

	kdProd := km["twoProdResidual"]
	kdSum := km["twoSumResidual"]
	f64Sh := ScalarShape(KindFloat64)

	vm := NewVM(c)
	vmProd, err := vm.EvalKernel(kdProd, []Value{Float64Val(u)})
	if err != nil {
		t.Fatalf("VM twoProdResidual: %v", err)
	}
	if vmProd.AsF64() != wantU2 {
		t.Fatalf("VM twoProdResidual = %.17g, want exact %.17g", vmProd.AsF64(), wantU2)
	}

	if HasCCompiler() {
		cProd, err := EvalCompiledCKernel(c, kdProd, []Value{Float64Val(u)}, f64Sh)
		if err != nil {
			t.Fatalf("TargetC twoProdResidual: %v", err)
		}
		if cProd.AsF64() != wantU2 {
			t.Fatalf("TargetC twoProdResidual = %.17g, want exact %.17g", cProd.AsF64(), wantU2)
		}

		emuProd, err := EvalCompiledCEmuKernel(c, kdProd, []Value{Float64Val(u)}, f64Sh)
		if err != nil {
			t.Fatalf("TargetCEmu twoProdResidual: %v", err)
		}
		if emuProd.AsF64() != wantU2 {
			t.Fatalf("TargetCEmu TwoProd contracted or lost lo limb: got %.17g, want exact %.17g", emuProd.AsF64(), wantU2)
		}

		emuSum, err := EvalCompiledCEmuKernel(c, kdSum, []Value{Float64Val(1.0), Float64Val(eps), Float64Val(-1.0)}, f64Sh)
		if err != nil {
			t.Fatalf("TargetCEmu twoSumResidual: %v", err)
		}
		if emuSum.AsF64() != eps {
			t.Fatalf("TargetCEmu TwoSum contracted or lost lo limb: got %.17g, want exact %.17g", emuSum.AsF64(), eps)
		}
	}

	if HasMetalToolchain() {
		mkProd, err := CompileKernel(c, kdProd, []Shape{f64Sh}, f64Sh, TargetMetal)
		if err != nil {
			t.Fatalf("CompileKernel(TargetMetal) failed: %v", err)
		}
		if !strings.Contains(mkProd.Source, "#pragma METAL fp math_mode(safe)") || !strings.Contains(mkProd.Source, "metal::precise::fma") {
			t.Fatalf("expected safe math pragma and metal::precise::fma in generated MSL")
		}
		if HasMetalDevice() {
			mProd, err := EvalCompiledMetalKernel(c, kdProd, []Value{Float64Val(u)}, f64Sh)
			if err != nil {
				t.Fatalf("TargetMetal twoProdResidual: %v", err)
			}
			if mProd.AsF64() != wantU2 {
				t.Fatalf("Metal GPU TwoProd contracted or lost lo limb: got %.17g, want exact %.17g", mProd.AsF64(), wantU2)
			}

			mSum, err := EvalCompiledMetalKernel(c, kdSum, []Value{Float64Val(1.0), Float64Val(eps), Float64Val(-1.0)}, f64Sh)
			if err != nil {
				t.Fatalf("TargetMetal twoSumResidual: %v", err)
			}
			if mSum.AsF64() != eps {
				t.Fatalf("Metal GPU TwoSum contracted or lost lo limb: got %.17g, want exact %.17g", mSum.AsF64(), eps)
			}
		} else {
			t.Log("Metal GPU device unavailable in current environment; verified MSL safe-math codegen and c-emu non-contraction")
		}
	}
}

// TestDF64IEEE64PackUnpackRoundTrip verifies IEEE-754 binary64 <-> df64 (hi, lo) buffer marshaling
// across signed zero, opposite-sign lo borrow (1 - 2^-25), ~48-bit mantissa values, extremes, and subnormals.
func TestDF64IEEE64PackUnpackRoundTrip(t *testing.T) {
	const src = `
package packCheck

kernel def roundTrip[N](xs: Buf[F64, N]): Buf[F64, N] =
  xs.map { x => x }
`
	c := parseTestScalaLay(t, src)
	kd := c.KernelMap()["roundTrip"]

	negZero := math.Copysign(0.0, -1.0)
	samples := []float64{
		0.0,
		negZero,
		1.0,
		-1.0,
		1.0 - math.Ldexp(1.0, -25), // hi rounds up to 1.0, lo = -2^-25 (opposite-sign borrow in pack!)
		-(1.0 - math.Ldexp(1.0, -25)),
		1.0 + math.Ldexp(1.0, -47), // 48th mantissa bit
		math.Pi,
		-math.E,
		0.1,
		1e-28,
		-1e-28,
		1e35,
		-1e35,
		5e-324, // IEEE binary64 subnormal -> flushes cleanly to 0.0 without NaN
	}
	elems := make([]Value, len(samples))
	for i, s := range samples {
		elems[i] = Float64Val(s)
	}
	inArr, err := ArrayVal(elems)
	if err != nil {
		t.Fatalf("ArrayVal: %v", err)
	}
	outShape := inArr.Shape

	checkOut := func(label string, got Value) {
		t.Helper()
		if len(got.Elems) != len(samples) {
			t.Fatalf("%s length = %d, want %d", label, len(got.Elems), len(samples))
		}
		// Index 1 is -0.0: verify negative zero sign bit is preserved!
		if !math.Signbit(got.Elems[1].AsF64()) || got.Elems[1].AsF64() != 0.0 {
			t.Fatalf("%s did not preserve -0.0 sign bit: got %v (signbit=%v)", label, got.Elems[1].AsF64(), math.Signbit(got.Elems[1].AsF64()))
		}
		// Subnormal flushes cleanly to 0.0:
		if got.Elems[len(samples)-1].AsF64() != 0.0 || math.IsNaN(got.Elems[len(samples)-1].AsF64()) {
			t.Fatalf("%s subnormal handling failed: got %v", label, got.Elems[len(samples)-1].AsF64())
		}
		for i := 0; i < len(samples)-1; i++ {
			want := samples[i]
			g := got.Elems[i].AsF64()
			if want == 0.0 {
				if g != 0.0 {
					t.Fatalf("%s[%d] = %v, want 0.0", label, i, g)
				}
				continue
			}
			rel := math.Abs(g-want) / math.Abs(want)
			if rel > 1e-14 {
				t.Fatalf("%s[%d] (%0.17g) round-trip got %0.17g (rel err %g > 1e-14)", label, i, want, g, rel)
			}
		}
	}

	if HasCCompiler() {
		gotEmu, err := EvalCompiledCEmuKernel(c, kd, []Value{inArr}, outShape)
		if err != nil {
			t.Fatalf("EvalCompiledCEmuKernel: %v", err)
		}
		checkOut("c-emu", gotEmu)
	}
	if HasMetalDevice() {
		gotMtl, err := EvalCompiledMetalKernel(c, kd, []Value{inArr}, outShape)
		if err != nil {
			t.Fatalf("EvalCompiledMetalKernel: %v", err)
		}
		checkOut("metal", gotMtl)
	}
}

// TestSplitPrecisionThinPanelAndLargePhaseCancellation verifies that thin-panel vertex cancellation
// plus large-phase (350 rad) wave evaluation fails G2 (1e-6) in f32 on c-emu/Metal, while widening
// via shape-recursive `.toF64` (and `Panel[Vec3[F64]]` buffer marshaling) passes G2 (< 1e-6) against
// the 64-bit C99 oracle using the SAME unmodified polymorphic `.lam` methods.
func TestSplitPrecisionThinPanelAndLargePhaseCancellation(t *testing.T) {
	const lamSrc = `
package wavePanel

case class Complex(re, im)

case class Vec3(x, y, z) {
  def +(other) = Vec3(x + other.x, y + other.y, z + other.z)
  def -(other) = Vec3(x - other.x, y - other.y, z - other.z)
  def scale(s) = Vec3(x * s, y * s, z * s)
  def cross(other) = Vec3(
    y * other.z - z * other.y,
    z * other.x - x * other.z,
    x * other.y - y * other.x,
  )
  def normSq = x.sq + y.sq + z.sq
}

case class Panel(p0, p1, p2, p3)

case class RibbonSpec(origin, step) {
  def toPanel = {
    val ex = Vec3(step.x, 0.0, 0.0)
    val ey = Vec3(0.0, step.y, 0.0)
    Panel(origin, origin + ex, origin + ex + ey, origin + ey)
  }
  def k = step.z
}

extension (x: Num) {
  def sq = x * x
}

extension (x: Float) {
  def cis = Complex(x.cos, x.sin)
}

def panelWaveEval(p, k) = {
  val center = (p.p0 + p.p1 + p.p2 + p.p3).scale(0.25)
  val d1 = p.p1 - p.p0
  val d2 = p.p3 - p.p0
  val area = (d1.cross(d2).normSq + 1e-24).sqrt
  val phase = k * center.x
  val cs = phase.cis
  val damp = (k * center.z).exp
  Complex(area * damp * cs.re, area * damp * cs.im)
}
`
	const laySrc = `
package wavePanel

kernel def evalRibbonF32(spec: RibbonSpec[Vec3[F32]]): Complex[F32] =
  panelWaveEval(spec.toPanel, spec.k)

kernel def evalRibbonWidenedF64(spec: RibbonSpec[Vec3[F32]]): Complex[F64] = {
  val s64 = spec.toF64
  panelWaveEval(s64.toPanel, s64.k)
}

kernel def evalPanelBufF64(p: Panel[Vec3[F64]], k: F64): Complex[F64] =
  panelWaveEval(p, k)
`
	c := parseTestScalaCompanion(t, lamSrc, laySrc)
	if !HasCCompiler() {
		t.Skip("C compiler required for split-precision oracle comparison")
	}

	// Exact binary32 inputs (`100.0`, `dx = 1e-4f = float64(float32(1e-4))`, `dy = 10000.0`, `z = -0.125`, `k = 3.5`):
	// Adding `100.0 + dx` in f32 loses ~14 mantissa bits of `dx` when `(p1 - p0)` subtracts `100.0`,
	// PLUS `phase = 3.5 * 100.00005 ~ 350 rad` tests large-argument Cody-Waite `df64_sin`/`df64_cos`!
	dxExactF32 := float64(float32(1e-4))
	specJSON := map[string]any{
		"origin": map[string]any{"x": 100.0, "y": 0.0, "z": -0.125},
		"step":   map[string]any{"x": dxExactF32, "y": 10000.0, "z": 3.5},
	}
	panel64JSON := map[string]any{
		"tuple": []any{
			map[string]any{"tuple": []any{100.0, 0.0, -0.125}},
			map[string]any{"tuple": []any{100.0001, 0.0, -0.125}},
			map[string]any{"tuple": []any{100.0001, 10000.0, -0.125}},
			map[string]any{"tuple": []any{100.0, 10000.0, -0.125}},
		},
	}

	km := c.KernelMap()
	kd32 := km["evalRibbonF32"]
	kdWiden64 := km["evalRibbonWidenedF64"]
	kdBuf64 := km["evalPanelBufF64"]

	in32, _, _, outSh32, err := SpecializeKernelFromJSON(c, kd32, []any{specJSON}, nil)
	if err != nil {
		t.Fatalf("Specialize evalRibbonF32: %v", err)
	}
	oracleC32, err := EvalCompiledCKernel(c, kd32, in32, outSh32)
	if err != nil {
		t.Fatalf("EvalCompiledCKernel(evalRibbonF32): %v", err)
	}
	emu32, err := EvalCompiledCEmuKernel(c, kd32, in32, outSh32)
	if err != nil {
		t.Fatalf("EvalCompiledCEmuKernel(evalRibbonF32): %v", err)
	}
	if ValuesApproxEqual(emu32, oracleC32, 1e-6, 1e-6) {
		t.Fatalf("expected f32 thin-panel cancellation to fail 1e-6 G2 tolerance against 64-bit oracle, got oracle=%s emu=%s",
			oracleC32.String(), emu32.String())
	}

	// Both `evalRibbonWidenedF64` (shape-recursive `spec.toF64`) and `evalPanelBufF64` (`Panel[Vec3[F64]]` 8-byte double ABI)
	// must match the 64-bit C99 oracle well within G2 (`1e-6`) on VM, C, c-emu, and Metal GPU!
	inW64, _, _, outW64, err := SpecializeKernelFromJSON(c, kdWiden64, []any{specJSON}, nil)
	if err != nil {
		t.Fatalf("Specialize evalRibbonWidenedF64: %v", err)
	}
	oracleW64, err := EvalCompiledCKernel(c, kdWiden64, inW64, outW64)
	if err != nil {
		t.Fatalf("EvalCompiledCKernel(evalRibbonWidenedF64): %v", err)
	}

	inB64, _, _, outB64, err := SpecializeKernelFromJSON(c, kdBuf64, []any{panel64JSON, 3.5}, nil)
	if err != nil {
		t.Fatalf("Specialize evalPanelBufF64: %v", err)
	}
	oracleB64, err := EvalCompiledCKernel(c, kdBuf64, inB64, outB64)
	if err != nil {
		t.Fatalf("EvalCompiledCKernel(evalPanelBufF64): %v", err)
	}

	probs64 := []LamProblem{
		{
			ID: "evalRibbonWidenedF64",
			Tests: []LamTestCase{
				{
					In:  []any{specJSON},
					Out: map[string]any{"pair": []any{oracleW64.Fields[0].AsF64(), oracleW64.Fields[1].AsF64()}},
				},
			},
		},
		{
			ID: "evalPanelBufF64",
			Tests: []LamTestCase{
				{
					In:  []any{panel64JSON, 3.5},
					Out: map[string]any{"pair": []any{oracleB64.Fields[0].AsF64(), oracleB64.Fields[1].AsF64()}},
				},
			},
		},
	}
	cSingle := singleKernelCorpus(c)
	if _, err := VerifyLamCorpus(cSingle, probs64, false, "both"); err != nil {
		t.Fatalf("VerifyLamCorpus(both) on f64 kernels failed: %v", err)
	}
	if _, err := VerifyLamCorpus(cSingle, probs64, false, "c-emu"); err != nil {
		t.Fatalf("VerifyLamCorpus(c-emu) on f64 kernels failed: %v", err)
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cSingle, probs64, false, "all"); err != nil {
			t.Fatalf("VerifyLamCorpus(all) on f64 kernels failed on live Metal GPU: %v", err)
		}
	}
}

// TestPolymorphicLiteralsUniformShapesAndCastErrors verifies float literal polymorphism across
// local `val`, top-level constants, tuples, and shapes, plus strict rejection of mixed runtime f32+f64.
func TestPolymorphicLiteralsUniformShapesAndCastErrors(t *testing.T) {
	const goodLamSrc = `
package polyCheck

case class PairBox(a, b, tag)

val Tenth = 0.1
val UnitBox = PairBox(0.1, 0.2, 7)

def atTupleRightRight(t) = {
  val (_, rest) = t
  val (i, v) = rest
  v + i.toF64
}

def polyReuseHelper(x, y) = {
  val c32 = 0.1
  val c64 = 0.1
  val ub32 = UnitBox
  val ub64 = UnitBox
  val z32 = x * 0.0
  val z64 = y * 0.0
  val t32 = (z32 + 0.3, (5, z32 + 0.7))
  val t = t32.toF64
  val b32 = PairBox(x * c32 * Tenth + ub32.a, x + ub32.b, 3)
  val b64 = b32.toF64
  (y * c64 * Tenth) + (z64 + ub64.a * 0.0 + ub64.b) + b64.a + atTupleRightRight(t)
}
`
	const goodLaySrc = `
package polyCheck

kernel def polyReuse(x: F32, y: F64): F64 =
  polyReuseHelper(x, y)
`
	c := parseTestScalaCompanion(t, goodLamSrc, goodLaySrc)
	kd := c.KernelMap()["polyReuse"]
	vm := NewVM(c)
	inVals := []Value{FloatVal64(2.0), Float64Val(3.0)}
	vmOut, err := vm.EvalKernel(kd, inVals)
	if err != nil {
		t.Fatalf("VM polyReuse: %v", err)
	}
	// Expected: y*0.01 + 0.2 + (x*0.01 + 0.1) + (0.7 + 5.0) = 0.03 + 0.2 + 0.12 + 5.7 = 6.05
	if math.Abs(vmOut.AsF64()-6.05) > 1e-13 {
		t.Fatalf("VM polyReuse = %.17g, want 6.05", vmOut.AsF64())
	}
	if HasCCompiler() {
		emuOut, err := EvalCompiledCEmuKernel(c, kd, inVals, ScalarShape(KindFloat64))
		if err != nil {
			t.Fatalf("c-emu polyReuse: %v", err)
		}
		if math.Abs(emuOut.AsF64()-6.05) > 1e-7 {
			t.Fatalf("c-emu polyReuse = %.17g, want ~6.05", emuOut.AsF64())
		}
	}

	// 1. Runtime F32 + F64 without explicit cast must fail static Pass-1 typechecking:
	const mixedArithSrc = `
package badMix
kernel def bad(x: F32, y: F64): F64 = x + y
`
	if _, err := ast.ParseScalaLay(mixedArithSrc); err == nil {
		t.Fatalf("expected ParseScalaLay error on implicit runtime F32 + F64")
	}

	// 2. Non-uniform precision across polymorphic fields of an auto-lifted `.lam` `case class` must fail:
	const mixedShapeLam = `
package badShape
case class Complex(re, im)
`
	const mixedShapeLay = `
package badShape
kernel def bad(x: F32, y: F64): Complex[F64] = Complex(y, x)
`
	if _, err := ast.ParseScalaLayWithCompanion(mixedShapeLam, mixedShapeLay); err == nil {
		t.Fatalf("expected ParseScalaLayWithCompanion error on mixed F64/F32 Complex construction")
	}

	// 3. Fixed concrete `F32` slot inside a `.lay` `case class` rejects `.toF64` back into `Fixed32`:
	const fixedSlotSrc = `
package badFixed
case class Fixed32(x: F32)
kernel def bad(v: Fixed32): Fixed32 = v.toF64
`
	if _, err := ast.ParseScalaLay(fixedSlotSrc); err == nil {
		t.Fatalf("expected ParseScalaLay error casting fixed F32 slot shape to F64 as Fixed32")
	}
}

// TestWDynDF64Weights verifies hardware-aligned dynamic op weights:
// f32 ALU = 1.0, f32 SFU = 4.0, f64 ALU = 6.0, f64 SFU = 28.0, and f32/f64 casts = 0.0.
func TestWDynDF64Weights(t *testing.T) {
	const src = `
package costCheck

kernel def op32(x: F32): F32 =
  (x + 1.0f).sin

kernel def op64(x: F32): F32 = {
  val x64 = x.toF64
  val y64 = (x64 + 1.0d).sin
  y64.toF32
}
`
	c := parseTestScalaLay(t, src)
	km := c.KernelMap()

	vm32 := NewVM(c)
	if _, err := vm32.EvalKernel(km["op32"], []Value{FloatVal64(0.5)}); err != nil {
		t.Fatalf("op32 failed: %v", err)
	}
	// 1 f32 add (1.0) + 1 f32 sin (4.0) = 5.0
	if vm32.DynamicOpCost() != 5.0 {
		t.Fatalf("op32 W_dyn = %v, want 5.0", vm32.DynamicOpCost())
	}

	vm64 := NewVM(c)
	if _, err := vm64.EvalKernel(km["op64"], []Value{FloatVal64(0.5)}); err != nil {
		t.Fatalf("op64 failed: %v", err)
	}
	// f64 cast (0.0) + 1 f64 add (6.0) + 1 f64 sin (28.0) + f32 cast (0.0) = 34.0
	if vm64.DynamicOpCost() != 34.0 {
		t.Fatalf("op64 W_dyn = %v, want 34.0", vm64.DynamicOpCost())
	}
}

// TestGradSplitPrecisionAndCasts verifies reverse-mode AD across f64 kernels, polymorphic `.lam`
// methods specialized at f64, and f32 <-> f64 shape-recursive casts against 64-bit central FD.
func TestGradSplitPrecisionAndCasts(t *testing.T) {
	const lamSrc = `
package splitAD

case class Vec2(x, y)

extension (x: Num) {
  def sq = x * x
}

def pointEnergy(p, alpha) = {
  val p64 = p.toF64
  val r = (p64.x.sq + p64.y.sq + 1e-12).sqrt
  (r * alpha).sin + ((p64.x * 0.5).exp / (r + 1.0))
}
`
	const laySrc = `
package splitAD

// Mixed-precision kernel: widens F32 Vec2 inputs to F64 for accumulation/transcendentals, casts result to F32
@grad
kernel def energyCast(pts: Arr[Vec2[F32], 3], alpha: F64): F32 = {
  val terms = pts.map { p => pointEnergy(p, alpha) }
  val sum64 = terms.foldLeft(0.0d) { (acc, t) => acc + t }
  sum64.toF32
}
`
	cAug := parseTestScalaCompanion(t, lamSrc, laySrc)

	km := cAug.KernelMap()
	primalKD := km["energyCast"]
	vjpKD := km["energyCast.vjp"]

	ptsJSON := []any{
		map[string]any{"pair": []any{0.4, -0.7}},
		map[string]any{"pair": []any{-1.1, 0.3}},
		map[string]any{"pair": []any{0.8, 0.9}},
	}
	alpha := 1.7
	dOut := 1.0

	inPrimal, _, _, _, err := SpecializeKernelFromJSON(cAug, primalKD, []any{ptsJSON, alpha}, nil)
	if err != nil {
		t.Fatalf("Specialize primal: %v", err)
	}
	inVJP, _, _, _, err := SpecializeKernelFromJSON(cAug, vjpKD, []any{ptsJSON, alpha, dOut}, nil)
	if err != nil {
		t.Fatalf("Specialize vjp: %v", err)
	}

	vm := NewVM(cAug)
	gradVM, err := vm.EvalKernel(vjpKD, inVJP)
	if err != nil {
		t.Fatalf("VM EvalKernel(vjp): %v", err)
	}

	// Verify against 64-bit central finite differences on VM!
	evalAt := func(coords [6]float64, a float64) float64 {
		elems := make([]Value, 3)
		for i := 0; i < 3; i++ {
			sh := inPrimal[0].Elems[i].Shape
			sv, _ := ShapeVal(sh, []Value{FloatVal64(coords[2*i]), FloatVal64(coords[2*i+1])})
			elems[i] = sv
		}
		arr, _ := ArrayVal(elems)
		out, err := NewVM(cAug).EvalKernel(primalKD, []Value{arr, Float64Val(a)})
		if err != nil {
			t.Fatalf("evalAt: %v", err)
		}
		return out.AsF64()
	}

	baseCoords := [6]float64{0.4, -0.7, -1.1, 0.3, 0.8, 0.9}
	const h = 1e-6
	dPts := gradVM.Fields[0] // Arr[Vec2[F32], 3] (f32 cotangent from `(p.toF64)† = dP64.toF32`!)
	if dPts.Shape.Elem.SlotShapes[0].Kind != KindFloat {
		t.Fatalf("expected Vec2[3] cotangent in f32, got %s", dPts.Shape.String())
	}
	for i := 0; i < 6; i++ {
		cp := baseCoords
		cm := baseCoords
		cp[i] += h
		cm[i] -= h
		fd := (evalAt(cp, alpha) - evalAt(cm, alpha)) / (2 * h)
		got := dPts.Elems[i/2].Fields[i%2].AsF64()
		if math.Abs(got-fd) > 1e-9 {
			t.Fatalf("coord %d VJP = %.12g, central FD = %.12g (diff %g)", i, got, fd, math.Abs(got-fd))
		}
	}
	fdAlpha := (evalAt(baseCoords, alpha+h) - evalAt(baseCoords, alpha-h)) / (2 * h)
	dAlpha := gradVM.Fields[1]
	if dAlpha.Kind != KindFloat64 {
		t.Fatalf("expected f64 cotangent for f64 scale parameter, got %s", dAlpha.Shape.String())
	}
	if math.Abs(dAlpha.AsF64()-fdAlpha) > 1e-9 {
		t.Fatalf("dAlpha VJP = %.12g, central FD = %.12g", dAlpha.AsF64(), fdAlpha)
	}

	// Execute synthesized VJP kernel on 64-bit C, c-emu, and live Metal GPU!
	if HasCCompiler() {
		vjpPlan, err := LowerLayKernel(cAug, vjpKD)
		if err != nil {
			t.Fatalf("LowerLayKernel(energyCast.vjp): %v", err)
		}
		cBatch, err := EvalCompiledLayBatch(vjpPlan, [][]Value{inVJP}, TargetC)
		if err != nil || cBatch[0].Err != nil {
			t.Fatalf("TargetC VJP failed: batchErr=%v caseErr=%v", err, cBatch)
		}
		gradC := cBatch[0].Val
		if !ValuesApproxEqual(gradC, gradVM, 1e-13, 1e-13) {
			t.Fatalf("TargetC vs VM VJP mismatch: c=%s vm=%s", gradC.String(), gradVM.String())
		}

		emuBatch, err := EvalCompiledLayBatch(vjpPlan, [][]Value{inVJP}, TargetCEmu)
		if err != nil || emuBatch[0].Err != nil {
			t.Fatalf("TargetCEmu VJP failed: batchErr=%v caseErr=%v", err, emuBatch)
		}
		gradEmu := emuBatch[0].Val
		if !ValuesApproxEqual(gradEmu, gradC, 1e-6, 1e-6) {
			t.Fatalf("TargetCEmu vs C VJP mismatch > 1e-6: emu=%s c=%s", gradEmu.String(), gradC.String())
		}

		if HasMetalDevice() {
			mtlBatch, err := EvalCompiledLayBatch(vjpPlan, [][]Value{inVJP}, TargetMetal)
			if err != nil || mtlBatch[0].Err != nil {
				t.Fatalf("TargetMetal VJP failed: batchErr=%v caseErr=%v", err, mtlBatch)
			}
			gradMtl := mtlBatch[0].Val
			if !ValuesApproxEqual(gradMtl, gradC, 1e-6, 1e-6) {
				t.Fatalf("TargetMetal vs C VJP mismatch > 1e-6: metal=%s c=%s", gradMtl.String(), gradC.String())
			}
		}
	}
}

// TestG2AndG3ToleranceBudgetEnforcement verifies default G2 (1e-6) tolerance and the G3 budget gate
// requiring a non-empty `g3_budget` string whenever a problem sets `tol > 1e-6`.
func TestG2AndG3ToleranceBudgetEnforcement(t *testing.T) {
	const src = `
package tolCheck
kernel def id32(x: F32): F32 = x
`
	c := singleKernelCorpus(parseTestScalaLay(t, src))

	// 1. Default tol = 1e-6 rejects a 1e-5 perturbation:
	probsDefault := []LamProblem{
		{
			ID:    "id32",
			Tests: []LamTestCase{{In: []any{1.0}, Out: 1.00001}},
		},
	}
	if _, err := VerifyLamCorpus(c, probsDefault, true, "vm"); err == nil {
		t.Fatalf("expected default G2 tol (1e-6) to reject 1e-5 discrepancy")
	}

	// 2. Loosening tol > 1e-6 without g3_budget MUST fail:
	probsMissingBudget := []LamProblem{
		{
			ID:    "id32",
			Tol:   1e-4,
			Tests: []LamTestCase{{In: []any{1.0}, Out: 1.00001}},
		},
	}
	if _, err := VerifyLamCorpus(c, probsMissingBudget, true, "vm"); err == nil || !strings.Contains(err.Error(), "g3_budget") {
		t.Fatalf("expected error requiring g3_budget when tol > 1e-6, got: %v", err)
	}

	// 3. Loosening tol > 1e-6 WITH g3_budget succeeds and flags IsG3:
	probsWithBudget := []LamProblem{
		{
			ID:       "id32",
			Tol:      1e-4,
			G3Budget: "docs/budgets/test.md#g3",
			Tests:    []LamTestCase{{In: []any{1.0}, Out: 1.00001}},
		},
	}
	results, err := VerifyLamCorpus(c, probsWithBudget, true, "vm")
	if err != nil {
		t.Fatalf("expected G3 problem with g3_budget to pass: %v", err)
	}
	if len(results) != 1 || !results[0].IsG3 || results[0].G3Budget != "docs/budgets/test.md#g3" {
		t.Fatalf("expected IsG3 result metadata, got %+v", results)
	}
}

func TestPR3ReviewFixes(t *testing.T) {
	// 1. Large-argument f64 sin/cos (|x| = 1e8, 1e9, 5e9) on c-emu and Metal match 64-bit C/VM well within 1e-10.
	const srcLargeTrig = `
package largeTrig
kernel def trig64(x: F64): (F64, F64) =
  (x.sin, x.cos)
`
	cTrig := singleKernelCorpus(parseTestScalaLay(t, srcLargeTrig))
	var trigTests []LamTestCase
	for _, xv := range []float64{1e8, -1e8, 1e9, 5e9, -5e9} {
		trigTests = append(trigTests, LamTestCase{
			In:  []any{xv},
			Out: map[string]any{"pair": []any{math.Sin(xv), math.Cos(xv)}},
		})
	}
	probsTrig := []LamProblem{{ID: "trig64", Tests: trigTests}}
	backendTrig := "vm"
	if HasCCompiler() {
		backendTrig = "c-emu"
		if _, err := VerifyLamCorpus(cTrig, probsTrig, true, "both"); err != nil {
			t.Fatalf("Finding #1 VerifyLamCorpus(both) large f64 trig failed: %v", err)
		}
	}
	if _, err := VerifyLamCorpus(cTrig, probsTrig, true, backendTrig); err != nil {
		t.Fatalf("Finding #1 VerifyLamCorpus(%s) large f64 trig failed: %v", backendTrig, err)
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cTrig, probsTrig, true, "all"); err != nil {
			t.Fatalf("Finding #1 VerifyLamCorpus(all) large f64 trig on Metal failed: %v", err)
		}
	}

	// 2. Parameterized container shape `case class Mat[N](a: Buf[F32, N], n: I32)` constructs and runs across backends.
	const srcMat = `
package matComposite
case class Mat[N](a: Buf[F32, N], n: I32)
kernel def trace2x2(flat: Buf[F32, 4]): F32 = {
  val m = Mat(a = flat, n = 2)
  (m.a)(0) + (m.a)(3)
}
`
	cMat := parseTestScalaLay(t, srcMat)
	probsMat := []LamProblem{{
		ID:    "trace2x2",
		Tests: []LamTestCase{{In: []any{[]any{1.5, 2.0, 3.0, 4.5}}, Out: 6.0}},
	}}
	backendMat := "vm"
	if HasCCompiler() {
		backendMat = "both"
	}
	if _, err := VerifyLamCorpus(cMat, probsMat, true, backendMat); err != nil {
		t.Fatalf("Finding #2 container Mat[N] construction failed: %v", err)
	}

	// 3. `BuildBenchmarkBinariesFromShapes` writes split binary64 words to `input.bin` matching `input_c.bin` for `f64` inputs.
	if HasCCompiler() && HasMetalToolchain() {
		const srcBench64 = `
package bench64
kernel def scale64[N](xs: Buf[F64, N], k: F64): Buf[F64, N] =
  xs.map { x => x * k }
`
		cB64 := parseTestScalaLay(t, srcBench64)
		kdB64 := cB64.KernelMap()["scale64"]
		inSh, outSh, err := SpecializeKernelDims(cB64, kdB64, "N=4")
		if err != nil {
			t.Fatalf("SpecializeKernelDims: %v", err)
		}
		outDir := t.TempDir()
		if _, _, err := BuildBenchmarkBinariesFromShapes(cB64, kdB64, inSh, outSh, outDir); err != nil {
			t.Fatalf("Finding #3 BuildBenchmarkBinariesFromShapes: %v", err)
		}
		rawM, err := os.ReadFile(filepath.Join(outDir, "input.bin"))
		if err != nil {
			t.Fatalf("read input.bin: %v", err)
		}
		rawC, err := os.ReadFile(filepath.Join(outDir, "input_c.bin"))
		if err != nil {
			t.Fatalf("read input_c.bin: %v", err)
		}
		if len(rawM) != 5*8 || len(rawC) != 5*8 {
			t.Fatalf("Finding #3 expected 40 bytes in both input.bin (%d) and input_c.bin (%d)", len(rawM), len(rawC))
		}
		for i := 0; i < 5; i++ {
			mBits := binary.LittleEndian.Uint64(rawM[i*8:])
			cBits := binary.LittleEndian.Uint64(rawC[i*8:])
			if mBits != cBits || math.Float64frombits(mBits) != float64(i+1)*0.125 {
				t.Fatalf("Finding #3 leaf %d mismatch: input.bin=%g input_c.bin=%g",
					i, math.Float64frombits(mBits), math.Float64frombits(cBits))
			}
		}
	}

	// 4. All-literal `.lam` `foldLeft` and `scan` results default to f32 consistently on VM and compilers,
	//    while `if/else` with literal arms stays polymorphic `KindFloatLit` (like `select`).
	for _, lamBodySrc := range []string{
		"{ val a = (0 until 3).foldLeft(0.0) { (acc, _) => acc + 1.0 }; a * y }",
		"{ val s = (0 until 3).scan(0.0) { (acc, _) => acc + 1.0 }; s(0) * y }",
	} {
		lamMix := "package mixFold\ndef badHelper(y) = " + lamBodySrc + "\n"
		layMix := "package mixFold\nkernel def bad(y: F64): F64 = badHelper(y)\n"
		cMix := parseTestScalaCompanion(t, lamMix, layMix)
		kdMix := cMix.KernelMap()["bad"]
		_, vmErr := NewVM(cMix).EvalKernel(kdMix, []Value{Float64Val(2.0)})
		_, compErr := CompileKernel(cMix, kdMix, []Shape{ScalarShape(KindFloat64)}, ScalarShape(KindFloat64), TargetCEmu)
		if vmErr == nil || compErr == nil {
			t.Fatalf("Finding #4 expected both VM (%v) and compiler (%v) to reject implicit f32 * f64 for %q", vmErr, compErr, lamBodySrc)
		}
	}

	// 5. Sub-f32 `F64` literal comparisons AND unsuffixed `(0.1 + 0.2) == 0.3` preserve 64-bit `df64` precision
	//    identically across VM, C, c-emu, and Metal (never truncating unsuffixed `0.1`, `0.2`, `0.3` through float32).
	const lamLitCmp = `
package litCmp
def untypedTenths(flag) = ((0.1 + 0.2) == 0.3, select(flag, 0.1 + 0.2, 0.3) == 0.3)
`
	cLamCmp, err := ast.ParseScalaLam(lamLitCmp)
	if err != nil {
		t.Fatalf("Finding #5 ParseScalaLam(untypedTenths): %v", err)
	}
	mdTenths := cLamCmp.ModuleMethodMap()["litCmp.untypedTenths"]
	for _, flagVal := range []bool{true, false} {
		vmTenths, err := NewVM(cLamCmp).EvalMethod(mdTenths, []Value{BoolVal(flagVal)})
		if err != nil {
			t.Fatalf("Finding #5 VM untypedTenths(%v): %v", flagVal, err)
		}
		if vmTenths.Left.Bool != false || vmTenths.Right.Bool != !flagVal {
			t.Fatalf("Finding #5 VM untypedTenths(%v) = (%v, %v), want (false, %v)", flagVal, vmTenths.Left.Bool, vmTenths.Right.Bool, !flagVal)
		}
		if HasCCompiler() {
			cTenths, err := EvalCompiledCMethod(cLamCmp, mdTenths, []Value{BoolVal(flagVal)})
			if err != nil {
				t.Fatalf("Finding #5 C untypedTenths(%v): %v", flagVal, err)
			}
			if cTenths.Left.Bool != false || cTenths.Right.Bool != !flagVal {
				t.Fatalf("Finding #5 C untypedTenths(%v) = (%v, %v), want (false, %v)", flagVal, cTenths.Left.Bool, cTenths.Right.Bool, !flagVal)
			}
		}
	}

	const layLitCmp = `
package litCmp
kernel def cmpLit(flag: Bool): (Bool, Bool) =
  ((1.0d + 1e-11d) == 1.0d, select(flag, 1.0d + 1e-11d, 1.0d) == 1.0d)
kernel def cmpUnsuffixedTenths(flag: Bool): (Bool, Bool) = {
  val ref: F64 = 0.1
  ((0.1 + 1e-11) == ref, select(flag, 0.1 + 1e-11, 0.1) == ref)
}
`
	cCmp := singleKernelCorpus(parseTestScalaLay(t, layLitCmp))
	probsCmp := []LamProblem{
		{
			ID: "cmpLit",
			Tests: []LamTestCase{
				{In: []any{true}, Out: map[string]any{"pair": []any{false, false}}},
				{In: []any{false}, Out: map[string]any{"pair": []any{false, true}}},
			},
		},
		{
			ID: "cmpUnsuffixedTenths",
			Tests: []LamTestCase{
				{In: []any{true}, Out: map[string]any{"pair": []any{false, false}}},
				{In: []any{false}, Out: map[string]any{"pair": []any{false, true}}},
			},
		},
	}
	backendCmp := "vm"
	if HasCCompiler() {
		backendCmp = "c-emu"
		if _, err := VerifyLamCorpus(cCmp, probsCmp, true, "both"); err != nil {
			t.Fatalf("Finding #5 VerifyLamCorpus(both) literal cmp failed: %v", err)
		}
	}
	if _, err := VerifyLamCorpus(cCmp, probsCmp, true, backendCmp); err != nil {
		t.Fatalf("Finding #5 VerifyLamCorpus(%s) literal cmp failed: %v", backendCmp, err)
	}

	// 6. Amplified 1-ULP Go `math` vs C `libm` transcendental differences (e.g. `(x.sin * 1000000.0).sin`) pass G2 `lam check -backend both`.
	if HasCCompiler() {
		const srcAmp = `
package ampTrig
kernel def ampSin(x: F64): F64 =
  (x.sin * 1000000.0).sin
`
		cAmp := singleKernelCorpus(parseTestScalaLay(t, srcAmp))
		xv := 0.7
		probsAmp := []LamProblem{{
			ID:    "ampSin",
			Tests: []LamTestCase{{In: []any{xv}, Out: math.Sin(math.Sin(xv) * 1000000.0)}},
		}}
		if _, err := VerifyLamCorpus(cAmp, probsAmp, true, "both"); err != nil {
			t.Fatalf("Finding #6 amplified 1-ULP transcendental kernel failed VerifyLamCorpus(both): %v", err)
		}
	}

	// 7. `BuildPipelineBinariesFromShapes` rejects multi-stage schedules mixing incompatible stage types (Buf[F32, N] vs Buf[F64, N]).
	const srcPipeMix = `
package pipeMix
kernel def step32[N](u: Buf[F32, N], r: F32): Buf[F32, N] = u.map { x => x * r }
kernel def step64[N](u: Buf[F64, N], r: F64): Buf[F64, N] = u.map { x => x * r }
`
	cPipe := parseTestScalaLay(t, srcPipeMix)
	inPipe, _, err := SpecializeKernelDims(cPipe, cPipe.KernelMap()["step32"], "N=4")
	if err != nil {
		t.Fatalf("SpecializeKernelDims(step32): %v", err)
	}
	stagesMix, err := ParsePipelineSchedule("step32=1,step64=1")
	if err != nil {
		t.Fatalf("ParsePipelineSchedule: %v", err)
	}
	_, err = BuildPipelineBinariesFromShapes(cPipe, stagesMix, inPipe, t.TempDir())
	if err == nil || !strings.Contains(err.Error(), "step64") {
		t.Fatalf("Finding #7 expected BuildPipelineBinariesFromShapes to reject mismatched f64 stage, got %v", err)
	}
}

func TestPR3SecondReviewFixes(t *testing.T) {
	// 1. Subnormal `lo` limb in `df64_unpack_ieee64` preserves ~49-bit precision near `1e-31 .. 1e-36`.
	if HasCCompiler() {
		const srcSubLo = `
package subnormalLo
kernel def id64(x: F64): F64 = x * 3.0
`
		cSub := parseTestScalaLay(t, srcSubLo)
		for _, xv := range []float64{3.3333333333333333e-31, -7.777777777777778e-33, 1.123456789012345e-36} {
			want := xv * 3.0
			gotEmu, err := EvalCompiledCEmuKernel(cSub, cSub.KernelMap()["id64"], []Value{Float64Val(xv)}, ScalarShape(KindFloat64))
			if err != nil {
				t.Fatalf("Finding #2 subnormal lo c-emu failed for %g: %v", xv, err)
			}
			absErr := math.Abs(gotEmu.AsF64() - want)
			relErr := absErr / math.Abs(want)
			// At 1e-36, lo is ~2^-143 where IEEE-754 float32 subnormals have LSB 2^-149 (~1.4e-45), so check both 1e-13 and 3*2^-149!
			maxAbs := math.Max(1e-13*math.Abs(want), 4.0*float64(math.SmallestNonzeroFloat32))
			if absErr > maxAbs {
				t.Fatalf("Finding #2 subnormal lo %g: got %.17g, want %.17g (absErr=%g > %g, relErr=%g)",
					xv, gotEmu.AsF64(), want, absErr, maxAbs, relErr)
			}
		}
	}

	// 2. Heterogeneous `.lay` `case class MixedSlot(x: F32, y: F64)` mixes `F32` and `F64` fields cleanly
	//    across VM, C, c-emu, and `@grad`.
	const srcMixedSlot = `
package mixedSlotMod

case class MixedSlot(x: F32, y: F64)

kernel def castMixed(a: F64, b: F64): MixedSlot =
  MixedSlot(x = a.toF32, y = b)

@grad
kernel def scoreMixed(a: F64, b: F64): F64 = {
  val m32 = MixedSlot(x = a.toF32, y = b)
  (m32.x.toF64 * 2.0) + (m32.y * 3.0)
}
`
	cMSAug := parseTestScalaLay(t, srcMixedSlot)
	probsMS := []LamProblem{
		{ID: "castMixed", Tests: []LamTestCase{{
			In:  []any{1.25, 0.1},
			Out: map[string]any{"x": 1.25, "y": 0.1},
		}}},
		{ID: "scoreMixed", Tests: []LamTestCase{{
			In:  []any{1.25, 0.1},
			Out: 2.5 + 0.3,
		}}},
		{ID: "scoreMixed.vjp", Tests: []LamTestCase{{
			In:  []any{1.25, 0.1, 1.0},
			Out: map[string]any{"a": 2.0, "b": 3.0},
		}}},
	}
	modeEmu := "vm"
	if HasCCompiler() {
		modeEmu = "c-emu"
		if _, err := VerifyLamCorpus(cMSAug, probsMS, false, "both"); err != nil {
			t.Fatalf("Finding #3 VerifyLamCorpus(both) MixedSlot failed: %v", err)
		}
	}
	if _, err := VerifyLamCorpus(cMSAug, probsMS, false, modeEmu); err != nil {
		t.Fatalf("Finding #3 VerifyLamCorpus(%s) MixedSlot failed: %v", modeEmu, err)
	}

	// 3. `if/else` with float-literal arms AND `Int` + `FloatLit` arithmetic stay polymorphic `KindFloatLit`
	//    across VM, C, c-emu, and `@grad`.
	const lamPolyIf = `
package polyIfInt

def polyCalcHelper(x, c, k) = {
  val a = if (c) 0.1 else 0.2
  val b = if (x > 0.0) { val t = 2 * 0.1; t + 0.05 } else 0.0
  val d = (k * 0.25) + select(c, 1.0, 0.5)
  (x * a) + b + d
}
`
	const layPolyIf = `
package polyIfInt

@grad
kernel def polyCalc(x: F64, c: Bool, k: I32): F64 =
  polyCalcHelper(x, c, k)
`
	cPIAug := parseTestScalaCompanion(t, lamPolyIf, layPolyIf)
	probsPI := []LamProblem{
		{ID: "polyCalc", Tests: []LamTestCase{
			{In: []any{10.0, true, 3.0}, Out: 10.0*0.1 + 0.25 + (0.75 + 1.0)},
			{In: []any{-10.0, false, 2.0}, Out: -10.0*0.2 + 0.0 + (0.5 + 0.5)},
		}},
		{ID: "polyCalc.vjp", Tests: []LamTestCase{
			{In: []any{10.0, true, 3.0, 1.0}, Out: map[string]any{"x": 0.1}},
			{In: []any{-10.0, false, 2.0, 1.0}, Out: map[string]any{"x": 0.2}},
		}},
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cPIAug, probsPI, false, "both"); err != nil {
			t.Fatalf("Findings #4/#5 VerifyLamCorpus(both) failed: %v", err)
		}
	}
	if _, err := VerifyLamCorpus(cPIAug, probsPI, false, modeEmu); err != nil {
		t.Fatalf("Findings #4/#5 VerifyLamCorpus(%s) failed: %v", modeEmu, err)
	}

	// 4. Reused `KindFloatLit` DAG (`t1 = t0 + t0 ... t25 = t24 + t24`) compiles in O(N) lines without exponential blowup.
	var dagSB strings.Builder
	dagSB.WriteString("package polyDAG\ndef dagHelper(x, c) = {\n  val t0 = select(c, 0.25, 0.5)\n")
	for i := 1; i <= 25; i++ {
		fmt.Fprintf(&dagSB, "  val t%d = t%d + t%d\n", i, i-1, i-1)
	}
	dagSB.WriteString("  x + t25\n}\n")
	const dagLay = "package polyDAG\nkernel def dag64(x: F64, c: Bool): F64 = dagHelper(x, c)\n"
	cDAG := singleKernelCorpus(parseTestScalaCompanion(t, dagSB.String(), dagLay))
	kdDAG := cDAG.KernelMap()["dag64"]
	ckDAG, err := CompileKernel(cDAG, kdDAG, []Shape{ScalarShape(KindFloat64), ScalarShape(KindBool)}, ScalarShape(KindFloat64), TargetCEmu)
	if err != nil {
		t.Fatalf("Finding #6 CompileKernel(dag64) failed: %v", err)
	}
	if nLines := strings.Count(ckDAG.Source, "\n"); nLines > 1200 {
		t.Fatalf("Finding #6 expected O(N) emitted lines for 25-step FloatLit DAG, got %d lines", nLines)
	}
	probsDAG := []LamProblem{{
		ID: "dag64",
		Tests: []LamTestCase{
			{In: []any{1.0, true}, Out: 1.0 + 0.25*float64(int(1)<<25)},
			{In: []any{1.0, false}, Out: 1.0 + 0.5*float64(int(1)<<25)},
		},
	}}
	if _, err := VerifyLamCorpus(cDAG, probsDAG, true, modeEmu); err != nil {
		t.Fatalf("Finding #6 VerifyLamCorpus(dag64) failed: %v", err)
	}

	// 5. Paired `input.bin` & `input_c.bin` regeneration + `fread` short-read rejection in `bench_c`.
	if HasCCompiler() && HasMetalToolchain() {
		const srcBenchCheck = `
package benchPair
kernel def addPair[N](xs: Buf[F64, N]): Buf[F64, N] = xs.map { x => x + 1.0 }
`
		cBP := parseTestScalaLay(t, srcBenchCheck)
		kdBP := cBP.KernelMap()["addPair"]
		inBP, outBP, err := SpecializeKernelDims(cBP, kdBP, "N=4")
		if err != nil {
			t.Fatalf("SpecializeKernelDims: %v", err)
		}
		outDir := t.TempDir()
		// Pre-seed mismatched `input_c.bin` (right size 32 bytes, all 99.0) and wrong-sized `input.bin` (4 bytes):
		var staleC [32]byte
		for i := 0; i < 4; i++ {
			binary.LittleEndian.PutUint64(staleC[i*8:], math.Float64bits(99.0))
		}
		if err := os.WriteFile(filepath.Join(outDir, "input_c.bin"), staleC[:], 0644); err != nil {
			t.Fatalf("WriteFile(stale input_c.bin): %v", err)
		}
		if err := os.WriteFile(filepath.Join(outDir, "input.bin"), []byte{0, 0, 0, 0}, 0644); err != nil {
			t.Fatalf("WriteFile(short input.bin): %v", err)
		}
		// Calling `buildBenchmarkBinariesInternal(..., writeSynthInput=false)` must regenerate BOTH files together!
		if _, _, err := buildBenchmarkBinariesInternal(cBP, kdBP, inBP, outBP, outDir, false); err != nil {
			t.Fatalf("Finding #7 buildBenchmarkBinariesInternal: %v", err)
		}
		rawM, _ := os.ReadFile(filepath.Join(outDir, "input.bin"))
		rawC, _ := os.ReadFile(filepath.Join(outDir, "input_c.bin"))
		if string(rawM) != string(rawC) {
			t.Fatalf("Finding #7 expected input.bin and input_c.bin to be regenerated together to matching bytes")
		}
		// Running `bench_c` on a truncated input file must fail non-zero!
		shortIn := filepath.Join(outDir, "short.bin")
		if err := os.WriteFile(shortIn, []byte{1, 2, 3, 4, 5, 6, 7, 8}, 0644); err != nil {
			t.Fatalf("WriteFile(short.bin): %v", err)
		}
		if err := exec.Command(filepath.Join(outDir, "bench_c"), shortIn, filepath.Join(outDir, "out.bin"), "1").Run(); err == nil {
			t.Fatalf("Finding #7 expected bench_c to exit non-zero on short input file")
		}
	}

	// 6. Large-argument `f64` `sin`/`cos` up to the documented `2^33` (`8.59e9` rad) domain via 288-bit Payne-Hanek,
	//    domain trap beyond `2^33` (`1e22`, `1e30`, `1e100`), AND `1.0 / +Inf == 0.0` in `df64_div_unchecked`.
	if HasCCompiler() {
		const srcExtreme = `
package extremeDF64
kernel def extremeTrig(x: F64): (F64, F64) =
  (x.sin, x.cos)
kernel def divByOverflowExp(x: F64): F64 =
  1.0 / x.exp
`
		cExt := singleKernelCorpus(parseTestScalaLay(t, srcExtreme))
		var extTrigTests []LamTestCase
		for _, xv := range []float64{1e7 + 0.123456789, -5e8 - 0.987654321, 5000000000.125, -8589934592.0} {
			extTrigTests = append(extTrigTests, LamTestCase{
				In:  []any{xv},
				Out: map[string]any{"pair": []any{libmSin(xv), libmCos(xv)}},
			})
		}
		probsExt := []LamProblem{
			{ID: "extremeTrig", Tests: extTrigTests, Tol: 2e-5, G3Budget: "49-bit df64 argument quantization near 2^33 rad"},
			{ID: "divByOverflowExp", Tests: []LamTestCase{{In: []any{100.0}, Out: 0.0}}},
		}
		if _, err := VerifyLamCorpus(cExt, probsExt, true, "c-emu"); err != nil {
			t.Fatalf("Findings #8/#9 large Payne-Hanek trig & 1.0/+Inf div on c-emu failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cExt, probsExt, true, "both"); err != nil {
			t.Fatalf("Findings #8/#9 VerifyLamCorpus(both) with strict oracleTol failed: %v", err)
		}
		kdTrig := cExt.KernelMap()["extremeTrig"]
		outPair := PairShape(ScalarShape(KindFloat64), ScalarShape(KindFloat64))
		for _, badX := range []float64{8589934593.0, 1e22, -1e30, 3e38} {
			if _, err := NewVM(cExt).EvalKernel(kdTrig, []Value{Float64Val(badX)}); err == nil || !strings.Contains(err.Error(), "radian domain") {
				t.Fatalf("expected VM to trap out-of-domain trig arg %g, got %v", badX, err)
			}
			if _, err := EvalCompiledCKernel(cExt, kdTrig, []Value{Float64Val(badX)}, outPair); err == nil || !strings.Contains(err.Error(), "radian domain") {
				t.Fatalf("expected TargetC to trap out-of-domain trig arg %g, got %v", badX, err)
			}
			if _, err := EvalCompiledCEmuKernel(cExt, kdTrig, []Value{Float64Val(badX)}, outPair); err == nil || !strings.Contains(err.Error(), "radian domain") {
				t.Fatalf("expected TargetCEmu to trap out-of-domain trig arg %g, got %v", badX, err)
			}
		}
	}

	// 7. `@grad` keeps `.lam` `idx.map { _ => 0.1 }` polymorphic `KindFloatLit` when subsequently combined with `F64`.
	const lamMapLit = `
package mapLitGrad
def weightedHelper(idx, ws) = {
  val ks = idx.map { _ => 0.1 }
  ks.zip(ws).map { (k, w) => k * w }.foldLeft(ws(0) * 0.0) { (a, b) => a + b }
}
`
	const layMapLit = `
package mapLitGrad
@grad
kernel def weighted64(idx: Arr[I32, 3], ws: Arr[F64, 3]): F64 =
  weightedHelper(idx, ws)
`
	cMLAug := parseTestScalaCompanion(t, lamMapLit, layMapLit)
	probsML := []LamProblem{{
		ID: "weighted64.vjp",
		Tests: []LamTestCase{{
			In:  []any{[]any{0.0, 1.0, 2.0}, []any{2.0, 3.0, 4.0}, 1.0},
			Out: map[string]any{"ws": []any{0.1, 0.1, 0.1}},
		}},
	}}
	if _, err := VerifyLamCorpus(cMLAug, probsML, false, modeEmu); err != nil {
		t.Fatalf("Finding #10 VerifyLamCorpus(weighted64.vjp) failed: %v", err)
	}

	// 8. `metalSafeCompileOptionsObjC` guards `MTLMathModeSafe` behind `__MAC_OS_X_VERSION_MAX_ALLOWED >= 150000`.
	if !strings.Contains(metalSafeCompileOptionsObjC, "__MAC_OS_X_VERSION_MAX_ALLOWED >= 150000") {
		t.Fatalf("Finding #11 expected __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000 guard in metalSafeCompileOptionsObjC")
	}
}

func TestPR3VerificationReviewFixes(t *testing.T) {
	// 1. Regression check: literal-arm `if/else` must evaluate arms lazily (`safeBranchDiv` with untaken `1.0 / 0.0`).
	const lamSafeBranch = `
package safeBranchLit
def safeBranchHelper(cond) =
  if (cond) 42.0 else 1.0 / 0.0
`
	const laySafeBranch = `
package safeBranchLit
kernel def safeBranchDiv(cond: Bool): F32 =
  safeBranchHelper(cond)
`
	cSB := singleKernelCorpus(parseTestScalaCompanion(t, lamSafeBranch, laySafeBranch))
	probsSB := []LamProblem{{
		ID:    "safeBranchDiv",
		Tests: []LamTestCase{{In: []any{true}, Out: 42.0}},
	}}
	if _, err := VerifyLamCorpus(cSB, probsSB, true, "vm"); err != nil {
		t.Fatalf("safeBranchDiv vm failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cSB, probsSB, true, "both"); err != nil {
			t.Fatalf("safeBranchDiv both failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cSB, probsSB, true, "c-emu"); err != nil {
			t.Fatalf("safeBranchDiv c-emu failed: %v", err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cSB, probsSB, true, "all"); err != nil {
			t.Fatalf("safeBranchDiv all (live Metal) failed: %v", err)
		}
	}

	// 2. 400-element amplified transcendental sweeps (`exp * 1000 -> cos` and `sin * 1e6 -> sin`) pass `VerifyLamCorpus(..., "both")`
	//    with 0-ULP `<math.h>` parity under the `1e-13` oracle gate, and `oracleTol` scales when `Tol > 1e-6`.
	if HasCCompiler() {
		const srcAmpSweep = `
package ampSweep
kernel def ampExpCos[N](xs: Buf[F64, N]): Buf[F64, N] =
  xs.map { x => ((x * 0.01).exp * 1000.0).cos }
kernel def ampSinSin[N](xs: Buf[F64, N]): Buf[F64, N] =
  xs.map { x => (x.sin * 1000000.0).sin }
`
		cAS := parseTestScalaLay(t, srcAmpSweep)
		inArr := make([]any, 400)
		outExpCos := make([]any, 400)
		outSinSin := make([]any, 400)
		for i := 0; i < 400; i++ {
			xv := float64(i-200) * 0.37
			inArr[i] = xv
			outExpCos[i] = math.Cos(math.Exp(xv*0.01) * 1000.0)
			outSinSin[i] = math.Sin(math.Sin(xv) * 1000000.0)
		}
		probsAS := []LamProblem{
			{ID: "ampExpCos", Tests: []LamTestCase{{In: []any{inArr}, Out: outExpCos}}},
			{ID: "ampSinSin", Tests: []LamTestCase{{In: []any{inArr}, Out: outSinSin}}},
		}
		if _, err := VerifyLamCorpus(cAS, probsAS, true, "both"); err != nil {
			t.Fatalf("400-element amplified transcendental sweep failed VerifyLamCorpus(both): %v", err)
		}
	}

	// 3. `1e22.sin` and `1e100.sin` trap cleanly across `vm`, `c`, and `c-emu` (outside `[-2^33, 2^33]`), and return `0.0` on Metal.
	const srcOOD = `
package outOfDomainTrig
kernel def badSin(x: F64): F64 = x.sin
`
	cOOD := parseTestScalaLay(t, srcOOD)
	kdOOD := cOOD.KernelMap()["badSin"]
	for _, xv := range []float64{1e22, -1e30, 3e38, 1e100} {
		wantDF64Fault := FaultDomain
		if math.Abs(xv) > math.MaxFloat32 {
			wantDF64Fault = FaultNonFinite
		}
		if _, err := NewVM(cOOD).EvalKernel(kdOOD, []Value{Float64Val(xv)}); err == nil {
			t.Fatalf("expected VM fault on %g sin", xv)
		}
		if HasCCompiler() {
			if _, err := EvalCompiledCKernel(cOOD, kdOOD, []Value{Float64Val(xv)}, ScalarShape(KindFloat64)); err == nil {
				t.Fatalf("expected TargetC fault on %g sin", xv)
			}
			_, ceErr := EvalCompiledCEmuKernel(cOOD, kdOOD, []Value{Float64Val(xv)}, ScalarShape(KindFloat64))
			if fm, ok := ExtractRuntimeFault(ceErr); !ok || fm != wantDF64Fault {
				t.Fatalf("expected TargetCEmu %g sin -> %s, got %v", xv, wantDF64Fault.String(), ceErr)
			}
		}
		if HasMetalDevice() {
			_, err := EvalCompiledMetalKernel(cOOD, kdOOD, []Value{Float64Val(xv)}, ScalarShape(KindFloat64))
			if fm, ok := ExtractRuntimeFault(err); !ok || fm != wantDF64Fault {
				t.Fatalf("expected TargetMetal %g sin -> %s, got err=%v", xv, wantDF64Fault.String(), err)
			}
		}
	}

	// 4. Subnormal `lo` limb preservation across `df64_load_ieee64` -> `df64_store_ieee64` on BOTH `c-emu` and live Apple Metal GPU
	//    (where GPU FP32 hardware has Denormals-Are-Zero FTZ/DAZ).
	const srcId64 = `
package subnormalIdentity
kernel def id(x: F64): F64 = x
`
	cId := parseTestScalaLay(t, srcId64)
	kdId := cId.KernelMap()["id"]
	for _, xv := range []float64{3.3333333333333333e-31, -7.777777777777778e-33, 1.1e-36} {
		maxAbs := math.Max(1e-13*math.Abs(xv), 2.0*float64(math.SmallestNonzeroFloat32))
		if HasCCompiler() {
			gotEmu, err := EvalCompiledCEmuKernel(cId, kdId, []Value{Float64Val(xv)}, ScalarShape(KindFloat64))
			if err != nil {
				t.Fatalf("id(%g) c-emu failed: %v", xv, err)
			}
			if diff := math.Abs(gotEmu.AsF64() - xv); diff > maxAbs {
				t.Fatalf("id(%g) c-emu lost subnormal lo limb: got %.17g, want %.17g (diff=%g > %g)", xv, gotEmu.AsF64(), xv, diff, maxAbs)
			}
		}
		if HasMetalDevice() {
			gotMtl, err := EvalCompiledMetalKernel(cId, kdId, []Value{Float64Val(xv)}, ScalarShape(KindFloat64))
			if err != nil {
				t.Fatalf("id(%g) live Metal failed: %v", xv, err)
			}
			if diff := math.Abs(gotMtl.AsF64() - xv); diff > maxAbs {
				t.Fatalf("id(%g) live Metal lost subnormal lo limb under GPU FTZ/DAZ: got %.17g, want %.17g (diff=%g > %g)",
					xv, gotMtl.AsF64(), xv, diff, maxAbs)
			}
		}
	}
}

func TestPR3ReReviewFixes(t *testing.T) {
	InitLamPrimitives()

	// 1. Out-of-domain `sin`/`cos` inside literal comparisons must NOT fold silently on compiled backends:
	//    unconditional top-level `1e10.sin` raises `CompileTimeFaultError(FAULT_DOMAIN)` in partial evaluation,
	//    and inside a taken runtime branch arm VM, C, and `c-emu` trap while Metal uses its `0.0` fallback (`4.0`).
	const srcCmpLit = `
package cmpLit
kernel def cmpSinTop(x: F64): F64 =
  if (1e10d.sin < 0.0d) x else x + 1.0d
kernel def cmpSinArm(x: F64): F64 =
  if (x > 0.0d) (if (1e10d.sin < 0.0d) x else x + 1.0d) else 0.0d
kernel def cmpCosArm(x: F64): F64 =
  if (x > 0.0d) (if (1e10d.cos > 0.5d) x else x + 1.0d) else 0.0d
`
	cCmp := parseTestScalaLay(t, srcCmpLit)
	if _, err := NewVM(cCmp).EvalKernel(cCmp.KernelMap()["cmpSinTop"], []Value{Float64Val(3.0)}); err == nil {
		t.Fatalf("cmpSinTop: expected compile-time fault on unconditional out-of-domain literal trig comparison")
	}
	for _, sel := range []string{"cmpSinArm", "cmpCosArm"} {
		kd := cCmp.KernelMap()[sel]
		if _, err := NewVM(cCmp).EvalKernel(kd, []Value{Float64Val(3.0)}); err == nil {
			t.Fatalf("%s: expected VM trap on out-of-domain literal trig comparison", sel)
		}
		if HasCCompiler() {
			if _, err := EvalCompiledCKernel(cCmp, kd, []Value{Float64Val(3.0)}, ScalarShape(KindFloat64)); err == nil {
				t.Fatalf("%s: expected TargetC trap on out-of-domain literal trig comparison", sel)
			}
			if _, err := EvalCompiledCEmuKernel(cCmp, kd, []Value{Float64Val(3.0)}, ScalarShape(KindFloat64)); err == nil {
				t.Fatalf("%s: expected TargetCEmu trap on out-of-domain literal trig comparison", sel)
			}
		}
		if HasMetalDevice() {
			_, err := EvalCompiledMetalKernel(cCmp, kd, []Value{Float64Val(3.0)}, ScalarShape(KindFloat64))
			if fm, ok := ExtractRuntimeFault(err); !ok || fm != FaultDomain {
				t.Fatalf("%s: expected TargetMetal FAULT_DOMAIN on out-of-domain literal trig comparison, got err=%v", sel, err)
			}
		}
	}

	// 2. Subnormal `exp` 0-ULP bit-identical parity between Go VM and `TargetC` (`x = -709.94359460922635` + 4096 subnormal sweep).
	if HasCCompiler() {
		const srcSubExp = `
package subExp
kernel def e64(x: F64): F64 = x.exp
kernel def e64Sweep[N](xs: Buf[F64, N]): Buf[F64, N] = xs.map { x => x.exp }
`
		cExp := parseTestScalaLay(t, srcSubExp)
		kdE := cExp.KernelMap()["e64"]
		xProbe := -709.94359460922635
		vmProbe, err := NewVM(cExp).EvalKernel(kdE, []Value{Float64Val(xProbe)})
		if err != nil {
			t.Fatalf("VM e64(%v): %v", xProbe, err)
		}
		cProbe, err := EvalCompiledCKernel(cExp, kdE, []Value{Float64Val(xProbe)}, ScalarShape(KindFloat64))
		if err != nil {
			t.Fatalf("TargetC e64(%v): %v", xProbe, err)
		}
		if math.Float64bits(vmProbe.AsF64()) != math.Float64bits(cProbe.AsF64()) {
			t.Fatalf("subnormal e64(%v) VM vs TargetC bit mismatch: vm=%.17g (0x%016x) vs c=%.17g (0x%016x)",
				xProbe, vmProbe.AsF64(), math.Float64bits(vmProbe.AsF64()), cProbe.AsF64(), math.Float64bits(cProbe.AsF64()))
		}

		const nSweep = 4096
		elems := make([]Value, nSweep)
		for i := 0; i < nSweep; i++ {
			// Sweep across subnormal domain [-745.2, -708.0] where k in [-1075, -1021]:
			elems[i] = Float64Val(-745.2 + (float64(i)/float64(nSweep-1))*37.2)
		}
		inArr, _ := ArrayVal(elems)
		kdSweep := cExp.KernelMap()["e64Sweep"]
		vmSweep, err := NewVM(cExp).EvalKernel(kdSweep, []Value{inArr})
		if err != nil {
			t.Fatalf("VM e64Sweep: %v", err)
		}
		cSweep, err := EvalCompiledCKernel(cExp, kdSweep, []Value{inArr}, ArrayShape(nSweep, ScalarShape(KindFloat64)))
		if err != nil {
			t.Fatalf("TargetC e64Sweep: %v", err)
		}
		for i := 0; i < nSweep; i++ {
			vb := math.Float64bits(vmSweep.Elems[i].AsF64())
			cb := math.Float64bits(cSweep.Elems[i].AsF64())
			if vb != cb {
				t.Fatalf("subnormal e64Sweep[%d] (x=%.17g) VM vs TargetC bit mismatch: vm=%.17g (0x%016x) vs c=%.17g (0x%016x)",
					i, elems[i].AsF64(), vmSweep.Elems[i].AsF64(), vb, cSweep.Elems[i].AsF64(), cb)
			}
		}
	}
}
