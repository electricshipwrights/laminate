package lam

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// asSingleKernelCorpus returns a clone of a value-only Scala `.lay` corpus with `IsLay = false`
// (and `.` in synthesized `@grad` kernel selectors `<fn>.fwd`/`.bwd`/`.vjp` sanitized to `_` for `KernelSymbolName`)
// so `NewVM`, `CompileKernel`, `VerifyLamCorpus`, and `DifferentiateTarget` exercise the single-kernel per-thread
// `peval.go` / `vm.go` / `compile.go` / `grad.go` pipeline directly.
func asSingleKernelCorpus(c *ast.Corpus) *ast.Corpus {
	return c.Clone()
}

func TestPartialEval64BitConstantFoldingAndZeroWDyn(t *testing.T) {
	InitLamPrimitives()

	lamSrc := `
package peval.fold64

case class Pair64(a, b)
`
	laySrc := `
package peval.fold64

val UnitScale = 2.0d.sqrt * 0.5d.cos + (1.0d / 3.0d)
val ConstPair = Pair64(a = 0.25d.cos, b = 0.25d.sin).toF64

kernel def scale64(x: F64): F64 = {
  val localK = UnitScale + ConstPair.a - ConstPair.b
  x * localK
}
`
	c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion: %v", err)
	}
	cSingle := asSingleKernelCorpus(c)
	kd := cSingle.KernelMap()["scale64"]
	wantK := math.Sqrt(2.0)*math.Cos(0.5) + (1.0 / 3.0) + math.Cos(0.25) - math.Sin(0.25)

	vm := NewVM(cSingle)
	gotVM, err := vm.EvalKernel(kd, []Value{Float64Val(2.5)})
	if err != nil {
		t.Fatalf("VM EvalKernel: %v", err)
	}
	if math.Abs(gotVM.AsF64()-2.5*wantK) > 1e-14 {
		t.Fatalf("VM scale64 = %.17g, want %.17g", gotVM.AsF64(), 2.5*wantK)
	}
	// All Known f64 SFU/ALU ops fold at compile time -> 0 W_dyn; only runtime `x * localK` (6.0 W_dyn) executes!
	if vm.DynamicOpCost() != 6.0 {
		t.Fatalf("scale64 W_dyn = %v, want 6.0 (compile-time folded ops must charge 0 W_dyn)", vm.DynamicOpCost())
	}

	// Verify Metal & c-emu emit pre-split `df64_make(hi, lo)` with zero runtime `df64_sqrt`/`df64_cos`/`df64_div` calls.
	mKern, err := CompileKernel(cSingle, kd, []Shape{ScalarShape(KindFloat64)}, ScalarShape(KindFloat64), TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(Metal): %v", err)
	}
	// Strip runtime preamble before checking kernel body calls:
	fnSym := "kernel void " + ast.ScalaKernelSymbolName(cSingle.Package, kd.Selector)
	fnIdx := strings.Index(mKern.Source, fnSym)
	if fnIdx < 0 {
		t.Fatalf("missing %s in Metal source", fnSym)
	}
	fnSrc := mKern.Source[fnIdx:]
	for _, forbidden := range []string{"df64_sqrt(", "df64_cos(", "df64_sin(", "df64_div("} {
		if strings.Contains(fnSrc, forbidden) {
			t.Fatalf("expected compile-time 64-bit folding to eliminate %s in Metal kernel body:\n%s", forbidden, fnSrc)
		}
	}
	if !strings.Contains(fnSrc, "df64_make(") {
		t.Fatalf("expected exact 2-limb df64_make(hi, lo) constant in Metal kernel body:\n%s", fnSrc)
	}
	probs := []LamProblem{
		{
			ID: "scale64",
			Tests: []LamTestCase{
				{In: []any{2.5}, Out: 2.5 * wantK},
				{In: []any{-1.25}, Out: -1.25 * wantK},
			},
		},
	}
	for _, mode := range []string{"c", "c-emu"} {
		if !HasCCompiler() {
			break
		}
		if _, err := VerifyLamCorpus(cSingle, probs, false, mode); err != nil {
			t.Fatalf("VerifyLamCorpus(%s): %v", mode, err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cSingle, probs, false, "metal"); err != nil {
			t.Fatalf("VerifyLamCorpus(metal): %v", err)
		}
	}
}

func TestKnownFaultPropagationAndBranchSpecialization(t *testing.T) {
	InitLamPrimitives()

	// 1. Valid kernels where `KnownFault` arms/temporaries/fields are discarded by `Known(bool)` specialization or liveness.
	cSafe, err := ast.ParseScalaLay(`
package peval.faultsafe

val Tbl3 = (0 until 3).map { i => select(i == 0, 0.0f, 1.0f / i) }

@grad
kernel def discardedFaults(x: F32): F32 = {
  val dead = 1.0f / 0.0f
  val (unusedL, keepR) = ((-4.0f).sqrt, x + 1.0f)
  val a = select(true, keepR, 1.0f / 0.0f)
  val b = select(false, Tbl3(99), Tbl3(2))
  val c = if (true) a + b else 1000.0f.exp
  val d = select(0 == 0, c, (7 % 0).toF32)
  d
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cSafe): %v", err)
	}
	cSafeSingle := asSingleKernelCorpus(cSafe)
	kdSafe := cSafeSingle.KernelMap()["discardedFaults"]
	vm := NewVM(cSafeSingle)
	got, err := vm.EvalKernel(kdSafe, []Value{FloatVal(3.0)})
	if err != nil {
		t.Fatalf("expected discarded KnownFaults to succeed on VM, got: %v", err)
	}
	// keepR = 4.0, b = 0.5 -> 4.5; dynamic ops: ONLY `x + 1.0` (1.0) + `a + b` (1.0) = 2.0 W_dyn!
	if math.Abs(got.AsF64()-4.5) > 1e-6 {
		t.Fatalf("discardedFaults: got %v, want 4.5", got.AsF64())
	}
	if vm.DynamicOpCost() != 2.0 {
		t.Fatalf("discardedFaults W_dyn = %v, want 2.0 (all Known selects/branches/tables fold to 0 W_dyn)", vm.DynamicOpCost())
	}
	if HasCCompiler() {
		probs := []LamProblem{{ID: "discardedFaults", Tests: []LamTestCase{{In: []any{3.0}, Out: 4.5}}}}
		if _, err := VerifyLamCorpus(cSafeSingle, probs, false, "both"); err != nil {
			t.Fatalf("VerifyLamCorpus(both) on discardedFaults: %v", err)
		}
	}
	if _, err := DifferentiateTarget(cSafeSingle, "discardedFaults", GradOptions{}); err != nil {
		t.Fatalf("DifferentiateTarget(discardedFaults) failed: %v", err)
	}

	// Non-constant / stage top-level `val` declarations are rejected at `ParseScalaLay` check time:
	if _, err := ast.ParseScalaLay(`
package peval.badtopval
val NonConstStage = (0 until 4).map { i => i.toF32 }.toBuf
kernel def k(x: F32): F32 = x
`); err == nil {
		t.Fatalf("expected ParseScalaLay to reject top-level val containing .lay GPU stage operations")
	}

	// 2. Live `KnownFault` cases must fail compilation deterministically with the exact `FaultMask` across VM, codegen, and grad.
	faultCases := []struct {
		name     string
		src      string
		gradSrc  string
		inShapes []Shape
		inVals   []Value
		wantBit  FaultMask
	}{
		{
			name:     "unconditional_float_div_zero",
			src:      "package p\nkernel def bad(x: F32): F32 = x + (1.0f / 0.0f)",
			gradSrc:  "package p\n@grad kernel def bad(x: F32): F32 = x + (1.0f / 0.0f)",
			inShapes: []Shape{ScalarShape(KindFloat)},
			inVals:   []Value{FloatVal(1.0)},
			wantBit:  FaultDivZero,
		},
		{
			name:     "selected_false_arm_int_mod_zero",
			src:      "package p\nkernel def bad(x: I32): I32 = select(false, x, 7 % 0)",
			inShapes: []Shape{ScalarShape(KindInt)},
			inVals:   []Value{IntVal(1)},
			wantBit:  FaultDivZero,
		},
		{
			name:     "faulted_select_condition_propagates_taint",
			src:      "package p\nkernel def bad(x: F32): F32 = select((1.0f / 0.0f) > 0.5f, x, 0.0f)",
			gradSrc:  "package p\n@grad kernel def bad(x: F32): F32 = select((1.0f / 0.0f) > 0.5f, x, 0.0f)",
			inShapes: []Shape{ScalarShape(KindFloat)},
			inVals:   []Value{FloatVal(2.0)},
			wantBit:  FaultDivZero,
		},
		{
			name:     "known_array_oob_at",
			src:      "package p\nval Tbl = (0 until 4).map { i => i * 2.0f }\nkernel def bad(x: F32): F32 = x + Tbl(4)",
			gradSrc:  "package p\nval Tbl = (0 until 4).map { i => i * 2.0f }\n@grad kernel def bad(x: F32): F32 = x + Tbl(4)",
			inShapes: []Shape{ScalarShape(KindFloat)},
			inVals:   []Value{FloatVal(1.0)},
			wantBit:  FaultOOB,
		},
		{
			name:     "known_top_val_div_zero",
			src:      "package p\nval BadVal: F32 = 1.0f / 0.0f\nkernel def bad(x: F32): F32 = x + BadVal",
			gradSrc:  "package p\nval BadVal: F32 = 1.0f / 0.0f\n@grad kernel def bad(x: F32): F32 = x + BadVal",
			inShapes: []Shape{ScalarShape(KindFloat)},
			inVals:   []Value{FloatVal(1.0)},
			wantBit:  FaultDivZero,
		},
		{
			name:     "known_exp_overflow_nonfinite",
			src:      "package p\nkernel def bad(x: F64): F64 = x + 1000.0d.exp",
			gradSrc:  "package p\n@grad kernel def bad(x: F64): F64 = x + 1000.0d.exp",
			inShapes: []Shape{ScalarShape(KindFloat64)},
			inVals:   []Value{Float64Val(1.0)},
			wantBit:  FaultNonFinite,
		},
	}

	// A constant fault in one arm of a `select` with a runtime condition is not a compile error: it is discarded when that
	// arm is not chosen and raised at run time when it is (§6.2).
	t.Run("dynamic_select_discards_unchosen_known_fault", func(t *testing.T) {
		cDyn, err := ast.ParseScalaLay("package p\nkernel def pick(cond: Bool, x: F32): F32 = select(cond, x, (-9.0f).sqrt)")
		if err != nil {
			t.Fatal(err)
		}
		probs := []LamProblem{{ID: "pick", Tests: []LamTestCase{
			{In: []any{true, 2.0}, Out: 2.0},
			{In: []any{false, 2.0}, Fault: "FAULT_DOMAIN"},
		}}}
		if _, err := VerifyLamCorpus(cDyn, probs, true, activeGradBackend()); err != nil {
			t.Fatal(err)
		}
	})

	for _, tc := range faultCases {
		t.Run(tc.name, func(t *testing.T) {
			cf, err := ast.ParseScalaLay(tc.src)
			if err != nil {
				t.Fatalf("ParseScalaLay: %v", err)
			}
			cfSingle := asSingleKernelCorpus(cf)
			var kd ast.KernelDecl
			for _, k := range cfSingle.Kernels {
				kd = k
			}
			checkErr := func(where string, gotErr error) {
				t.Helper()
				if gotErr == nil {
					t.Fatalf("%s: expected CompileTimeFaultError(%s), got nil", where, tc.wantBit)
				}
				var fe *CompileTimeFaultError
				if !errors.As(gotErr, &fe) || fe.Fault&tc.wantBit == 0 {
					t.Fatalf("%s: expected CompileTimeFaultError with %s, got %T (%v)", where, tc.wantBit, gotErr, gotErr)
				}
			}
			_, vmErr := NewVM(cfSingle).EvalKernel(kd, tc.inVals)
			checkErr("VM", vmErr)
			_, cErr := CompileKernel(cfSingle, kd, tc.inShapes, ScalarShape(tc.inVals[len(tc.inVals)-1].Shape.Kind), TargetC)
			checkErr("CompileKernel(C)", cErr)
			_, mErr := CompileKernel(cfSingle, kd, tc.inShapes, ScalarShape(tc.inVals[len(tc.inVals)-1].Shape.Kind), TargetMetal)
			checkErr("CompileKernel(Metal)", mErr)
			_, gErr := DifferentiateTarget(cfSingle, kd.Selector, GradOptions{})
			checkErr("DifferentiateTarget", gErr)
			if tc.gradSrc != "" {
				_, sgErr := ast.ParseScalaLay(tc.gradSrc)
				checkErr("ParseScalaLay(@grad)", sgErr)
			}
		})
	}
}

func TestHoistedConstantTablesInMetalAndC99(t *testing.T) {
	InitLamPrimitives()

	// Build a 64-entry F64 square-root LUT at compile time using 8 Newton iterations per entry,
	// plus an I32 bounce-back table (`Opp4`), and index both dynamically at runtime!
	c, err := ast.ParseScalaLay(`
package peval.lut

val Opp4 = (0 until 4).map { i => 3 - i }

val SqrtLUT64 = (0 until 64).map { i =>
  val target = (i + 1).toF64 * 0.25d
  (0 until 8).foldLeft(1.0d) { (g, _) =>
    (g + target / g) * 0.5d
  }
}

kernel def lookupBounce(dists: Arr[F64, 4], q: I32, k: I32): F64 = {
  val opp = Opp4(q)
  dists(opp) * SqrtLUT64(k)
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	kd := c.KernelMap()["lookupBounce"]
	inShapes := []Shape{
		ArrayShape(4, ScalarShape(KindFloat64)),
		ScalarShape(KindInt),
		ScalarShape(KindInt),
	}

	mKern, err := CompileKernel(c, kd, inShapes, ScalarShape(KindFloat64), TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(Metal): %v", err)
	}
	if !strings.Contains(mKern.Source, "constant int lam_ktbl_") || !strings.Contains(mKern.Source, "constant df64 lam_ktbl_") {
		t.Fatalf("expected file-scope Metal `constant int` and `constant df64` hoisted tables, got:\n%s", mKern.Source)
	}
	fnSym := "kernel void " + ast.ScalaKernelSymbolName(c.Package, kd.Selector)
	fnIdx := strings.Index(mKern.Source, fnSym)
	if fnIdx < 0 {
		t.Fatalf("missing %s in Metal source", fnSym)
	}
	if strings.Contains(mKern.Source[fnIdx:], "for (") {
		t.Fatalf("expected zero per-thread table initialization loops inside Metal kernel body:\n%s", mKern.Source[fnIdx:])
	}

	cKern, err := CompileKernel(c, kd, inShapes, ScalarShape(KindFloat64), TargetC)
	if err != nil {
		t.Fatalf("CompileKernel(C): %v", err)
	}
	if !strings.Contains(cKern.Source, "static const int lam_ktbl_") || !strings.Contains(cKern.Source, "static const double lam_ktbl_") {
		t.Fatalf("expected file-scope C99 `static const` hoisted tables, got:\n%s", cKern.Source)
	}

	// Verify VM charges 0 W_dyn for building Opp4 and the 64x8 Newton LUT (only 3 runtime `apply` + 1 `F64` `*` = 4.5 + 6.0 = 10.5 W_dyn)!
	cSingle := asSingleKernelCorpus(c)
	kdSingle := cSingle.KernelMap()["lookupBounce"]
	dists, _ := ArrayVal([]Value{Float64Val(10.0), Float64Val(20.0), Float64Val(30.0), Float64Val(40.0)})
	vm := NewVM(cSingle)
	got, err := vm.EvalKernel(kdSingle, []Value{dists, IntVal(1), IntVal(35)}) // opp = 2 -> 30.0; target = 36 * 0.25 = 9.0 -> sqrt = 3.0 -> 90.0
	if err != nil {
		t.Fatalf("VM EvalKernel: %v", err)
	}
	if math.Abs(got.AsF64()-90.0) > 1e-13 {
		t.Fatalf("VM lookupBounce = %.16g, want 90.0", got.AsF64())
	}
	if vm.DynamicOpCost() != 10.5 {
		t.Fatalf("lookupBounce W_dyn = %v, want 10.5 (3 apply = 4.5 + 1 F64 * = 6.0; table build = 0)", vm.DynamicOpCost())
	}

	probs := []LamProblem{
		{
			ID: "lookupBounce",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{10.0, 20.0, 30.0, 40.0}, map[string]any{"int": 1.0}, map[string]any{"int": 35.0}},
					Out: 90.0,
				},
			},
		},
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cSingle, probs, false, "c"); err != nil {
			t.Fatalf("VerifyLamCorpus(c): %v", err)
		}
		if _, err := VerifyLamCorpus(cSingle, probs, false, "c-emu"); err != nil {
			t.Fatalf("VerifyLamCorpus(c-emu): %v", err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cSingle, probs, false, "metal"); err != nil {
			t.Fatalf("VerifyLamCorpus(metal): %v", err)
		}
	}
}

func TestBudgetedLiteralFoldUnrolling(t *testing.T) {
	InitLamPrimitives()

	c, err := ast.ParseScalaLay(`
package peval.budget

val Offsets3 = (0 until 3).map { i => i - 1 }
val Weights3 = (0 until 3).map { i => select(i == 1, 0.5f, 0.25f) }

// 1. Within budget (trip = 3 <= 32, ops <= 512): unrolls and specializes off == 0!
kernel def stencilUnrolled(u: Arr[F32, 8], k: I32): F32 =
  (0 until 3).foldLeft(0.0f) { (acc, i) =>
    val off = Offsets3(i)
    val w = Weights3(i)
    select(off == 0, acc + w * u(k), acc + w * u((k + off) % 8))
  }

// 2. Exceeds trip product budget (40 > 32): stays a compact for loop!
kernel def overTripBudget(x: F32): F32 =
  (0 until 40).foldLeft(x) { (acc, _) => acc * 0.99f + 0.01f }

// 3. Nested 9 x 9 = 81 > 32: keeps outer 9-loop compact while unrolling inner 9-loop!
kernel def nested9x9(x: F32): F32 =
  (0 until 9).foldLeft(0.0f) { (outerAcc, i) =>
    (0 until 9).foldLeft(outerAcc) { (innerAcc, j) =>
      innerAcc + x * ((i + 1) * (j + 1))
    }
  }
`)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	km := c.KernelMap()

	// 1. `stencilUnrolled` must have ZERO `for` loops in Metal!
	mStencil, err := CompileKernel(c, km["stencilUnrolled"], []Shape{ArrayShape(8, ScalarShape(KindFloat)), ScalarShape(KindInt)}, ScalarShape(KindFloat), TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(stencilUnrolled): %v", err)
	}
	if strings.Contains(mStencil.Source, "for (") {
		t.Fatalf("expected 3-point literal fold to unroll completely without `for` loop:\n%s", mStencil.Source)
	}

	// 2. `overTripBudget` (40 > 32) must keep its `for` loop!
	mOver, err := CompileKernel(c, km["overTripBudget"], []Shape{ScalarShape(KindFloat)}, ScalarShape(KindFloat), TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(overTripBudget): %v", err)
	}
	if strings.Count(mOver.Source, "for (int ") != 1 {
		t.Fatalf("expected 40-trip fold (> 32) to preserve 1 compact `for` loop, got:\n%s", mOver.Source)
	}

	// 3. `nested9x9` (9 * 9 = 81 > 32) must keep outer `for` loop (1 `for` loop, NOT 2 and NOT 0) while unrolling inner 9-loop!
	mNest, err := CompileKernel(c, km["nested9x9"], []Shape{ScalarShape(KindFloat)}, ScalarShape(KindFloat), TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(nested9x9): %v", err)
	}
	if gotLoops := strings.Count(mNest.Source, "for (int "); gotLoops != 1 {
		t.Fatalf("expected nested 9x9 fold to keep 1 outer `for` loop and unroll inner 9-loop, got %d loops:\n%s", gotLoops, mNest.Source)
	}

	// Verify numerical parity across backends (`sum_{i=1..9} sum_{j=1..9} i*j = 45 * 45 = 2025`):
	cSingle := asSingleKernelCorpus(c)
	probs := []LamProblem{
		{
			ID: "stencilUnrolled",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0}, map[string]any{"int": 0.0}},
					Out: 0.25*128.0 + 0.5*1.0 + 0.25*2.0, // 33.0 (Euclidean (-1) % 8 = 7 -> 128.0)
				},
			},
		},
		{
			ID: "nested9x9",
			Tests: []LamTestCase{
				{In: []any{2.0}, Out: 4050.0},
			},
		},
	}
	mode := "vm"
	if HasCCompiler() {
		mode = "both"
	}
	if HasMetalDevice() {
		mode = "all"
	}
	if _, err := VerifyLamCorpus(cSingle, probs, false, mode); err != nil {
		t.Fatalf("VerifyLamCorpus(%s): %v", mode, err)
	}
}

func TestGradStructuralZeroPruningAndGuardedSelectAdjoint(t *testing.T) {
	InitLamPrimitives()

	// 1. Structural `0_adj` pruning on unused composite fields (`Complex(re = x * x, im = y.sin).re`):
	cPrune, err := ast.ParseScalaLayWithCompanion(`
package peval.prune

case class Complex(re, im)
`, `
package peval.prune

@grad
kernel def onlyReal(x: F32, y: F32): F32 = {
  val z = Complex(re = x * x, im = y.sin)
  z.re
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cPrune): %v", err)
	}
	pruneDump, err := FormatScalaSynthesizedGrad(cPrune, "onlyReal")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(onlyReal): %v", err)
	}
	bwdIdx := strings.Index(pruneDump, "kernel def bwd(")
	vjpIdx := strings.Index(pruneDump, "kernel def vjp(")
	if bwdIdx < 0 || vjpIdx <= bwdIdx {
		t.Fatalf("missing synthesized kernel def bwd/vjp in dump:\n%s", pruneDump)
	}
	bwdSrc := pruneDump[bwdIdx:vjpIdx]
	if strings.Contains(bwdSrc, ".cos") || strings.Contains(bwdSrc, "+ 0.0") || strings.Contains(bwdSrc, "0.0 +") {
		t.Fatalf("expected 0_adj pruning to eliminate dead `y.sin` backward `.cos` and `+ 0.0` in bwd:\n%s", bwdSrc)
	}
	tapeSD, ok := cPrune.ShapeMap()["onlyReal__Tape"]
	if !ok || len(tapeSD.Slots) != 1 {
		t.Fatalf("expected backward 0_adj reachability to tape only `x` (1 slot), got %d slots:\n%s",
			len(tapeSD.Slots), pruneDump)
	}

	// 2. Guarded `select` reverse-mode adjoint skipping at `d = 0.0` (`select(d == 0.0d, 0.0d, n.sin / d)`):
	// In split `.bwd` mode AND forward-safe combined `.vjp`, evaluating at `d = 0.0` must NOT divide by zero,
	// must NOT produce NaN on Metal, and must skip the unselected arm's backward SFU/division ops!
	cGuard, err := ast.ParseScalaLay(`
package peval.guard

extension [T: Float](x: T) {
  def nonZero: T = select(x == 0.0, 1.0, x)
}

@grad
kernel def guardedSinc(n: F64, d: F64): F64 =
  select(d == 0.0d, 0.0d, n.sin / d)

@grad
kernel def safeSincVjpTarget(n: F64, d: F64): F64 = {
  val safeD = select(d == 0.0d, 1.0d, d)
  select(d == 0.0d, 0.0d, n.sin / safeD)
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cGuard): %v", err)
	}
	cGuardSingle := asSingleKernelCorpus(cGuard)

	// Run synthesized `guardedSinc.bwd` directly at the exact singularity `d = 0.0` (`cond = true`)!
	bwdKD, ok := cGuardSingle.KernelMap()["guardedSinc.bwd"]
	if !ok {
		t.Fatalf("missing synthesized guardedSinc.bwd kernel")
	}

	tapeType := bwdKD.Params[0].Type
	ac := 0
	tapeSh, err := ResolveTypeExpr(cGuardSingle, tapeType, nil, &ac, false)
	if err != nil {
		t.Fatalf("ResolveTypeExpr(tape): %v", err)
	}
	tapeFields := make([]Value, len(tapeSh.SlotShapes))
	for i, sl := range tapeSh.SlotShapes {
		switch sl.Kind {
		case KindBool:
			tapeFields[i] = BoolVal(true) // `d == 0.0d` was true!
		case KindFloat64:
			// Set ALL saved float slots to `0.0` so ANY unguarded division traps/NaNs!
			tapeFields[i] = Float64Val(0.0)
		default:
			tapeFields[i] = FloatVal(0.0)
		}
	}
	tapeVal, err := ShapeVal(tapeSh, tapeFields)
	if err != nil {
		t.Fatalf("ShapeVal(tape): %v", err)
	}

	vmBwd := NewVM(cGuardSingle)
	gotGrad0, err := vmBwd.EvalKernel(bwdKD, []Value{tapeVal, Float64Val(1.0)})
	if err != nil {
		guardDump, _ := FormatScalaSynthesizedGrad(cGuard, "guardedSinc")
		t.Fatalf("VM guarded BwdKernel trapped at d = 0.0: %v\n%s", err, guardDump)
	}
	if gotGrad0.Fields[0].AsF64() != 0.0 || gotGrad0.Fields[1].AsF64() != 0.0 {
		t.Fatalf("VM guarded BwdKernel at d = 0.0 returned %s, want {0, 0}", gotGrad0.String())
	}
	// Verify the unselected arm's `cos` (28.0 W_dyn) and `/` (28.0 W_dyn) were SKIPPED at runtime!
	if vmBwd.DynamicOpCost() >= 28.0 {
		t.Fatalf("expected unselected arm's F64 SFU/div (>= 28 W_dyn) to be skipped, got W_dyn = %v", vmBwd.DynamicOpCost())
	}

	acOut := 0
	gradOutSh, err := ResolveTypeExpr(cGuardSingle, bwdKD.ReturnType, nil, &acOut, false)
	if err != nil {
		t.Fatalf("ResolveTypeExpr(gradOut): %v", err)
	}
	if HasCCompiler() {
		cGot, err := EvalCompiledCKernel(cGuardSingle, bwdKD, []Value{tapeVal, Float64Val(1.0)}, gradOutSh)
		if err != nil {
			t.Fatalf("C99 guarded BwdKernel trapped at d = 0.0: %v", err)
		}
		if !ValuesApproxEqual(cGot, gotGrad0, 1e-12, 1e-12) {
			t.Fatalf("C99 guarded BwdKernel = %s, want %s", cGot.String(), gotGrad0.String())
		}
		ceGot, err := EvalCompiledCEmuKernel(cGuardSingle, bwdKD, []Value{tapeVal, Float64Val(1.0)}, gradOutSh)
		if err != nil {
			t.Fatalf("c-emu guarded BwdKernel trapped at d = 0.0: %v", err)
		}
		if !ValuesApproxEqual(ceGot, gotGrad0, 1e-12, 1e-12) {
			t.Fatalf("c-emu guarded BwdKernel = %s, want %s", ceGot.String(), gotGrad0.String())
		}
	}
	if HasMetalDevice() {
		mGot, err := EvalCompiledMetalKernel(cGuardSingle, bwdKD, []Value{tapeVal, Float64Val(1.0)}, gradOutSh)
		if err != nil {
			t.Fatalf("Metal guarded BwdKernel failed at d = 0.0: %v", err)
		}
		if !ValuesApproxEqual(mGot, gotGrad0, 1e-12, 1e-12) {
			t.Fatalf("Metal guarded BwdKernel produced NaN or mismatch at d = 0.0: got %s, want %s", mGot.String(), gotGrad0.String())
		}
	}

	// Also verify combined `safeSincVjpTarget.vjp` at BOTH `d = 0.0` (returns {0, 0}) and `d = 2.0, n = 0.7` across all backends!
	wantDN := math.Cos(0.7) / 2.0
	wantDD := -math.Sin(0.7) / 4.0
	vjpProbs := []LamProblem{
		{
			ID: "safeSincVjpTarget.vjp",
			Tests: []LamTestCase{
				{In: []any{1.2, 0.0, 1.0}, Out: map[string]any{"n": 0.0, "d": 0.0}},
				{In: []any{0.7, 2.0, 1.0}, Out: map[string]any{"n": wantDN, "d": wantDD}},
			},
		},
	}
	mode := "vm"
	if HasCCompiler() {
		mode = "both"
	}
	if HasMetalDevice() {
		mode = "all"
	}
	if _, err := VerifyLamCorpus(cGuardSingle, vjpProbs, false, mode); err != nil {
		t.Fatalf("VerifyLamCorpus(%s) on safeSincVjpTarget.vjp: %v", mode, err)
	}
}

func TestPR4ReviewFixes(t *testing.T) {
	InitLamPrimitives()
	mode := "vm"
	if HasCCompiler() {
		mode = "both"
	}

	// 1. PR #4 Finding #1: constants or Known folds containing residual loops (`> 4096`) never leak unbound `pe_*` temps.
	cResidual, err := ast.ParseScalaLayWithCompanion(`
package pr4.residual

val Stats = (0 until 5000).foldLeft((0.0, 0.0)) { (acc, j) =>
  val (a, b) = acc
  (a + j * 0.001, b + 1.0)
}

def dkHelper(x) = {
  val tb = (0 until 4).map { i =>
    val t = (0 until 5000).foldLeft(0.0) { (a, j) => a + j * i * 0.001 }
    t * 0.001
  }
  val (sA, sB) = Stats
  x + tb(2) + sA * 0.001 + sB * 0.001
}
`, `
package pr4.residual

kernel def dk(x: F32): F32 = dkHelper(x)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cResidual): %v", err)
	}
	// sum_{j=0}^{4999} j = 5000*4999/2 = 12,497,500 -> *0.001 = 12497.5; for i=2: t=24995.0 -> *0.001 = 24.995; sA*0.001 = 12.4975; sB*0.001 = 5.0
	wantDK := 1.5 + 24.995 + 12.4975 + 5.0
	probsResidual := []LamProblem{{
		ID:       "dk",
		Tol:      1e-3,
		G3Budget: "5000-step f32 sequential accumulation rounding vs 64-bit C99",
		Tests:    []LamTestCase{{In: []any{1.5}, Out: wantDK}},
	}}
	if _, err := VerifyLamCorpus(asSingleKernelCorpus(cResidual), probsResidual, false, mode); err != nil {
		t.Fatalf("Finding #1 residual loop inside Known fold/const failed: %v", err)
	}

	// 2. PR #4 Finding #2: `@grad` factors out-of-range folded constants into in-range literals without routing `F64` through `F32`.
	cOutRange, err := ast.ParseScalaLay(`
package pr4.outrange

@grad
kernel def tiny(x: F32): F32 =
  x * (1.0e-20f * 1.0e-20f)

@grad
kernel def huge64(x: F64): F64 =
  x * (1.0e30d * 1.0e30d)
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cOutRange): %v", err)
	}
	hugeDecls, err := FormatScalaSynthesizedGrad(cOutRange, "huge64")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(huge64): %v", err)
	}
	if strings.Contains(hugeDecls, ".toF32") || strings.Contains(hugeDecls, ": F32") {
		t.Fatalf("Finding #2 huge64 AD declarations must never route F64 constant through F32:\n%s", hugeDecls)
	}
	cOutSingle := asSingleKernelCorpus(cOutRange)
	vmTiny, err := NewVM(cOutSingle).EvalKernel(cOutSingle.KernelMap()["tiny.vjp"], []Value{FloatVal(2.0), FloatVal(1.0)})
	if err != nil || math.Abs(vmTiny.Fields[0].AsF64()-1.0e-40) > 1e-46 {
		t.Fatalf("Finding #2 tiny.vjp got %v (err=%v), want 1e-40", vmTiny, err)
	}
	vmHuge, err := NewVM(cOutSingle).EvalKernel(cOutSingle.KernelMap()["huge64.vjp"], []Value{Float64Val(2.0), Float64Val(1.0)})
	if err != nil || math.IsInf(vmHuge.Fields[0].AsF64(), 0) || math.Abs(vmHuge.Fields[0].AsF64()-1.0e60)/1.0e60 > 1e-14 {
		t.Fatalf("Finding #2 huge64.vjp got %v (err=%v), want 1e60", vmHuge, err)
	}
	if HasCCompiler() {
		hugeVJP := cOutSingle.KernelMap()["huge64.vjp"]
		ac := 0
		hugeGradSh, rErr := ResolveTypeExpr(cOutSingle, hugeVJP.ReturnType, nil, &ac, false)
		if rErr != nil {
			t.Fatalf("ResolveTypeExpr(huge64__Grad): %v", rErr)
		}
		cHugeVal, err := EvalCompiledCKernel(cOutSingle, hugeVJP, []Value{Float64Val(2.0), Float64Val(1.0)}, hugeGradSh)
		if err != nil || math.Abs(cHugeVal.Fields[0].AsF64()-1.0e60)/1.0e60 > 1e-14 {
			t.Fatalf("Finding #2 C huge64.vjp got %v (err=%v), want 1e60", cHugeVal, err)
		}
	}

	// 3. PR #4 Finding #3: `@grad` preserves compact `.map` / `.rotate` expressions instead of O(N^2) `select` chains.
	cLut, err := ast.ParseScalaLayWithCompanion(`
package pr4.compactlut

val Tbl64 = (0 until 64).map { i => (i * 0.125).sin }

def lut3Helper(x, q) = {
  val w = (0 until 3000).map { i => (i * 0.001).cos }
  x * w(q) + x * Tbl64.rotate(1)(q % 64)
}
`, `
package pr4.compactlut

@grad
kernel def lut3(x: F32, q: I32): F32 = lut3Helper(x, q)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cLut): %v", err)
	}
	lutDecls, err := FormatScalaSynthesizedGrad(cLut, "lut3")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(lut3): %v", err)
	}
	if len(lutDecls) > 2500 || strings.Contains(lutDecls, "select(") {
		t.Fatalf("Finding #3 expected compact lut3 AD dump (< 2500 B, 0 select chain), got %d bytes:\n%s", len(lutDecls), lutDecls)
	}
	wantDLutX := math.Cos(10.0*0.001) + math.Sin(11.0*0.125)
	probsLut := []LamProblem{{
		ID: "lut3.vjp",
		Tests: []LamTestCase{{
			In:  []any{3.0, map[string]any{"int": 10.0}, 1.0},
			Out: map[string]any{"x": wantDLutX},
		}},
	}}
	if _, err := VerifyLamCorpus(asSingleKernelCorpus(cLut), probsLut, false, mode); err != nil {
		t.Fatalf("Finding #3 lut3.vjp parity failed: %v", err)
	}

	// 4. PR #4 Finding #4: huge all-constant nested folds (`4000 x 2000`) fall back to residual loops in milliseconds.
	cHeavy, err := ast.ParseScalaLay(`
package pr4.heavy

kernel def heavy(x: F32): F32 = {
  val t = (0 until 4000).foldLeft(0.0f) { (a, i) =>
    (0 until 2000).foldLeft(a) { (b, j) => b + i * j * 0.000001f }
  }
  x + t
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cHeavy): %v", err)
	}
	kdHeavy := cHeavy.KernelMap()["heavy"]
	for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
		ck, err := CompileKernel(cHeavy, kdHeavy, []Shape{ScalarShape(KindFloat)}, ScalarShape(KindFloat), tgt)
		if err != nil {
			t.Fatalf("Finding #4 CompileKernel(%v) failed on heavy: %v", tgt, err)
		}
		if !strings.Contains(ck.Source, "4000") || !strings.Contains(ck.Source, "2000") {
			t.Fatalf("Finding #4 expected residual 4000x2000 for-loops in compiled output:\n%s", ck.Source)
		}
	}
}

func TestPR4SecondReviewFixes(t *testing.T) {
	InitLamPrimitives()
	mode := "vm"
	if HasCCompiler() {
		mode = "both"
	}

	// 1. Nested Known 2D table & Known `foldLeft` returning an array indexed dynamically differentiate cleanly without unbound `pe_arr_N`.
	cNG, err := ast.ParseScalaLayWithCompanion(`
package pr4.nestedgrad

def matRowIdxHelper(x, q) = {
  val tbl = (0 until 4).map { i => (0 until 3).map { j => ((i * 3) + j) * 0.5 } }
  val row = tbl(2)
  row(q) * x
}

def foldArrIdxHelper(x, q) = {
  val arr = (0 until 3).foldLeft((0 until 5).map { j => j * 0.25 }) { (acc, _) =>
    acc.map { v => v + 1.0 }
  }
  arr(q) * x
}
`, `
package pr4.nestedgrad

@grad
kernel def matRowIdx(x: F32, q: I32): F32 = matRowIdxHelper(x, q)

@grad
kernel def foldArrIdx(x: F32, q: I32): F32 = foldArrIdxHelper(x, q)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cNG): %v", err)
	}
	// row = tbl[2] = [3.0, 3.5, 4.0], at q=1 -> 3.5; foldArr[2] = 2*0.25 + 3 = 3.5
	probsNG := []LamProblem{
		{
			ID: "matRowIdx.vjp",
			Tests: []LamTestCase{{
				In:  []any{2.0, map[string]any{"int": 1.0}, 1.0},
				Out: map[string]any{"x": 3.5},
			}},
		},
		{
			ID: "foldArrIdx.vjp",
			Tests: []LamTestCase{{
				In:  []any{2.0, map[string]any{"int": 2.0}, 1.0},
				Out: map[string]any{"x": 3.5},
			}},
		},
	}
	if _, err := VerifyLamCorpus(asSingleKernelCorpus(cNG), probsNG, false, mode); err != nil {
		t.Fatalf("Finding #1 VerifyLamCorpus failed: %v", err)
	}

	// 2. `0 until N` with `N > 25,000,000` compiles lazily without hitting PE step limit.
	cHugeIota, err := ast.ParseScalaLay(`
package pr4.hugeiota

kernel def hugeIota(x: F32): F32 =
  (0 until 30000000).foldLeft(x) { (a, i) => a + i }
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cHugeIota): %v", err)
	}
	for _, tgt := range []Target{TargetC, TargetMetal} {
		if _, err := CompileKernel(cHugeIota, cHugeIota.KernelMap()["hugeIota"], []Shape{ScalarShape(KindFloat)}, ScalarShape(KindFloat), tgt); err != nil {
			t.Fatalf("Finding #2 CompileKernel(%v) failed on 30,000,000 iota: %v", tgt, err)
		}
	}

	// 3. VM supports runtime integer `0 until n` and `0 until q` in `.lam` via fallback when PE sees dynamic iota/slice bounds,
	//    while typed `.lay` statically rejects runtime `0 until q` inside per-thread closures.
	cDynIota, err := ast.ParseScalaLam(`
package pr4.dyniota

extension (n: Int) {
  def sumTo = (0 until n).foldLeft(0) { (a, i) => a + i }
}

def dynIotaSum(x, q) =
  (0 until q).foldLeft(x) { (a, i) => a + i.toF64 }
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cDynIota): %v", err)
	}
	vmDyn := NewVM(cDynIota)
	mdSumTo, ok := cDynIota.LookupInstanceMethod("Int", "sumTo")
	if !ok {
		t.Fatalf("missing Int >> sumTo")
	}
	gotSumTo, err := vmDyn.EvalMethod(mdSumTo, []Value{IntVal(5)})
	if err != nil || gotSumTo.I32 != 10 {
		t.Fatalf("Finding #3 Int.sumTo(5) = %v, err=%v; want 10", gotSumTo, err)
	}
	mdDynK, ok := cDynIota.ModuleMethodMap()["pr4__dyniota.dynIotaSum"]
	if !ok {
		t.Fatalf("missing pr4__dyniota.dynIotaSum")
	}
	gotDynK, err := vmDyn.EvalMethod(mdDynK, []Value{Float64Val(12.5), IntVal(5)})
	if err != nil || math.Abs(gotDynK.AsF64()-22.5) > 1e-12 {
		t.Fatalf("Finding #3 dynIotaSum(12.5, 5) = %v, err=%v; want 22.5", gotDynK, err)
	}
	if _, err := ast.ParseScalaLay(`
package pr4.dyniota.reject
kernel def badDynIota(x: F64, q: I32): F64 =
  (0 until q).foldLeft(x) { (a, i) => a + i.toF64 }
`); err == nil {
		t.Fatalf("Finding #3 expected ParseScalaLay to reject dynamic '0 until q' on Arr foldLeft")
	}

	// 4. Foldable top-level constant array first touched during a FloatLit accumulator probe still hoists to `lam_ktbl_`.
	cPC, err := ast.ParseScalaLayWithCompanion(`
package pr4.probeconst

val T = (0 until 6).map { i => (i.toF64 * 0.3).sin }

def sumTHelper(x) =
  (0 until 40).foldLeft(0.0) { (a, i) => a + T(i % 6) * x }
`, `
package pr4.probeconst

kernel def sumT(x: F64): F64 = sumTHelper(x)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cPC): %v", err)
	}
	cPCSingle := asSingleKernelCorpus(cPC)
	ckPC, err := CompileKernel(cPCSingle, cPCSingle.KernelMap()["sumT"], []Shape{ScalarShape(KindFloat64)}, ScalarShape(KindFloat64), TargetCEmu)
	if err != nil {
		t.Fatalf("Finding #4 CompileKernel(TargetCEmu) failed: %v", err)
	}
	if !strings.Contains(ckPC.Source, "lam_ktbl_") {
		t.Fatalf("Finding #4 expected hoisted lam_ktbl_ table in c-emu source:\n%s", ckPC.Source)
	}
	if HasCCompiler() {
		vmPC, err := NewVM(cPCSingle).EvalKernel(cPCSingle.KernelMap()["sumT"], []Value{Float64Val(1.5)})
		if err != nil {
			t.Fatalf("Finding #4 VM sumT: %v", err)
		}
		emuPC, err := EvalCompiledCEmuKernel(cPCSingle, cPCSingle.KernelMap()["sumT"], []Value{Float64Val(1.5)}, ScalarShape(KindFloat64))
		if err != nil || math.Abs(emuPC.AsF64()-vmPC.AsF64()) > 1e-11 {
			t.Fatalf("Finding #4 c-emu sumT = %v (err=%v), want %v", emuPC, err, vmPC)
		}
	}

	// 5. Reused VM does not grow `vm.Corpus.Consts`, `vm.Consts`, or `vm.ConstCache` across 50 repeated `EvalKernel` calls.
	cReuse, err := ast.ParseScalaLayWithCompanion(`
package pr4.reuse

def lutOnceHelper(x, q) = {
  val tbl = (0 until 5).map { i => i * 0.5 }
  tbl(q) + x
}
`, `
package pr4.reuse

kernel def lutOnce(x: F32, q: I32): F32 = lutOnceHelper(x, q)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cReuse): %v", err)
	}
	cReuseSingle := asSingleKernelCorpus(cReuse)
	vmReuse := NewVM(cReuseSingle)
	kdReuse := cReuseSingle.KernelMap()["lutOnce"]
	for iter := 0; iter < 50; iter++ {
		out, err := vmReuse.EvalKernel(kdReuse, []Value{FloatVal64(1.0), IntVal(int32(iter % 5))})
		if err != nil {
			t.Fatalf("Finding #5 iter %d failed: %v", iter, err)
		}
		_ = out
	}
	if len(vmReuse.Corpus.Consts) != 0 || len(vmReuse.Consts) != 0 || len(vmReuse.ConstCache) != 0 {
		t.Fatalf("Finding #5 VM leaked const entries: corpus=%d consts=%d cache=%d",
			len(vmReuse.Corpus.Consts), len(vmReuse.Consts), len(vmReuse.ConstCache))
	}

	// 6. Inline Known table read multiple times emits only ONE hoisted `lam_ktbl_` file-scope table.
	cMultiRead, err := ast.ParseScalaLayWithCompanion(`
package pr4.multiread

def multiReadHelper(x, q) = {
  val t = (0 until 6).map { i => (i * 0.37).sin }
  (t(q) * x) + t((q + 1) % 6) + t((q + 2) % 6)
}
`, `
package pr4.multiread

kernel def multiRead(x: F32, q: I32): F32 = multiReadHelper(x, q)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cMultiRead): %v", err)
	}
	mkMulti, err := CompileKernel(cMultiRead, cMultiRead.KernelMap()["multiRead"], []Shape{ScalarShape(KindFloat), ScalarShape(KindInt)}, ScalarShape(KindFloat), TargetMetal)
	if err != nil {
		t.Fatalf("Finding #6 CompileKernel(TargetMetal): %v", err)
	}
	if cnt := strings.Count(mkMulti.Source, "constant float lam_ktbl_"); cnt != 1 {
		t.Fatalf("Finding #6 expected exactly 1 hoisted Metal constant table, got %d:\n%s", cnt, mkMulti.Source)
	}

	// 7. Constant-index OOB `apply` inside a runtime `if/else` arm preserves `apply` OOB error/clamping rather than `1.0 / 0.0`.
	cOOBBranch, err := ast.ParseScalaLayWithCompanion(`
package pr4.oobbranch

def oobBranchHelper(x, q) =
  if (q > 2) (0 until 4).map { i => i * 0.5 }(9) else x
`, `
package pr4.oobbranch

kernel def oobBranch(x: F32, q: I32): F32 = oobBranchHelper(x, q)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cOOBBranch): %v", err)
	}
	cOOBBranchSingle := asSingleKernelCorpus(cOOBBranch)
	_, vmOOBErr := NewVM(cOOBBranchSingle).EvalKernel(cOOBBranchSingle.KernelMap()["oobBranch"], []Value{FloatVal64(7.0), IntVal(3)})
	if vmOOBErr == nil || (!strings.Contains(vmOOBErr.Error(), "out of bounds") && !strings.Contains(vmOOBErr.Error(), "FAULT_OOB")) {
		t.Fatalf("Finding #7 expected VM out-of-bounds / FAULT_OOB error (not div-by-zero), got: %v", vmOOBErr)
	}
	mkOOB, err := CompileKernel(cOOBBranchSingle, cOOBBranchSingle.KernelMap()["oobBranch"], []Shape{ScalarShape(KindFloat), ScalarShape(KindInt)}, ScalarShape(KindFloat), TargetMetal)
	if err != nil {
		t.Fatalf("Finding #7 CompileKernel(TargetMetal): %v", err)
	}
	if !strings.Contains(mkOOB.Source, "lam_clamp_at") || strings.Contains(mkOOB.Source, "/ 0.0") {
		t.Fatalf("Finding #7 expected Metal MSL to clamp (9) rather than divide by zero:\n%s", mkOOB.Source)
	}
}

func TestPR4ThirdReviewFixes(t *testing.T) {
	InitLamPrimitives()

	// C.1: Residual SOACs (`map`, `zip.map`, `foldLeft`, `scan`) with a compile-time fault
	// inside a discarded `Known(bool)` `if/else` arm are discarded without `CompileTimeFaultError`,
	// whereas a live residual SOAC still fails with `*CompileTimeFaultError`.
	cDiscardedSOACs, err := ast.ParseScalaLayWithCompanion(`
package pr4.c1

def deadSOACsHelper(xs, ys) = {
  val a = if (false) xs.map { x => x + (1.0 / 0.0) } else xs
  val b = if (false) a.zip(ys).map { (x, y) => (x + y) / 0.0 } else a
  val s = if (false) (0 until 64).map { i => i.toF32 }.foldLeft(0.0) { (acc, v) => acc + (v / 0.0) } else 1.0
  val sc = if (false) b.scan(0.0) { (acc, v) => acc + (v / 0.0) } else b
  sc.map { v => v * s }
}
`, `
package pr4.c1

kernel def deadSOACs(xs: Arr[F32, 4], ys: Arr[F32, 4]): Arr[F32, 4] = deadSOACsHelper(xs, ys)

kernel def liveSOACFault(xs: Arr[F32, 4]): Arr[F32, 4] =
  xs.map { x => x + (1.0f / 0.0f) }
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cDiscardedSOACs): %v", err)
	}
	cDiscardedSingle := asSingleKernelCorpus(cDiscardedSOACs)
	in4, _ := ArrayVal([]Value{FloatVal64(1), FloatVal64(2), FloatVal64(3), FloatVal64(4)})
	gotDead, err := NewVM(cDiscardedSingle).EvalKernel(cDiscardedSingle.KernelMap()["deadSOACs"], []Value{in4, in4})
	if err != nil {
		t.Fatalf("C.1 deadSOACs VM failed: %v", err)
	}
	if gotDead.Elems[2].AsF64() != 3.0 {
		t.Fatalf("C.1 deadSOACs[2] = %v, want 3.0", gotDead.Elems[2].AsF64())
	}
	if _, err := CompileKernel(cDiscardedSingle, cDiscardedSingle.KernelMap()["deadSOACs"], []Shape{in4.Shape, in4.Shape}, in4.Shape, TargetMetal); err != nil {
		t.Fatalf("C.1 deadSOACs CompileKernel(TargetMetal) failed: %v", err)
	}
	var ctf *CompileTimeFaultError
	if _, err := CompileKernel(cDiscardedSingle, cDiscardedSingle.KernelMap()["liveSOACFault"], []Shape{in4.Shape}, in4.Shape, TargetC); !errors.As(err, &ctf) || ctf.Fault != FaultDivZero {
		t.Fatalf("C.1 liveSOACFault expected CompileTimeFaultError(FaultDivZero), got: %v", err)
	}

	// C.2: `(0 until 4).map { _ => x + (1.0 / 0.0) }` (`pePullView` / `materializePullIfNeeded`) triggers
	// `CompileTimeFaultError` when live, is discarded in `Known(false)` `if/else`, and defers to runtime in dynamic `if/else`.
	cPullFault, err := ast.ParseScalaLayWithCompanion(`
package pr4.c2

def livePullFaultHelper(x) =
  (0 until 4).map { _ => x + (1.0 / 0.0) }

def deadPullFaultHelper(x) =
  if (false) (0 until 4).map { _ => x + (1.0 / 0.0) }
  else (0 until 4).map { i => x + i.toF32 }

def dynPullFaultHelper(x, q) =
  if (q > 0) (0 until 4).map { _ => x + (1.0 / 0.0) }
  else (0 until 4).map { i => x + i.toF32 }
`, `
package pr4.c2

kernel def livePullFault(x: F32): Arr[F32, 4] = livePullFaultHelper(x)
kernel def deadPullFault(x: F32): Arr[F32, 4] = deadPullFaultHelper(x)
kernel def dynPullFault(x: F32, q: I32): Arr[F32, 4] = dynPullFaultHelper(x, q)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cPullFault): %v", err)
	}
	cPullSingle := asSingleKernelCorpus(cPullFault)
	ctf = nil
	if _, err := NewVM(cPullSingle).EvalKernel(cPullSingle.KernelMap()["livePullFault"], []Value{FloatVal64(2.0)}); !errors.As(err, &ctf) || ctf.Fault != FaultDivZero {
		t.Fatalf("C.2 livePullFault VM expected CompileTimeFaultError(FaultDivZero), got: %v", err)
	}
	ctf = nil
	if _, err := CompileKernel(cPullSingle, cPullSingle.KernelMap()["livePullFault"], []Shape{ScalarShape(KindFloat)}, in4.Shape, TargetMetal); !errors.As(err, &ctf) || ctf.Fault != FaultDivZero {
		t.Fatalf("C.2 livePullFault Metal expected CompileTimeFaultError(FaultDivZero), got: %v", err)
	}
	if _, err := NewVM(cPullSingle).EvalKernel(cPullSingle.KernelMap()["deadPullFault"], []Value{FloatVal64(2.0)}); err != nil {
		t.Fatalf("C.2 deadPullFault VM unexpected error: %v", err)
	}
	gotDynSafe, err := NewVM(cPullSingle).EvalKernel(cPullSingle.KernelMap()["dynPullFault"], []Value{FloatVal64(2.0), IntVal(0)})
	if err != nil || gotDynSafe.Elems[3].AsF64() != 5.0 {
		t.Fatalf("C.2 dynPullFault(flag=0) = (%v, %v), want 5.0", gotDynSafe, err)
	}

	// C.3: `runGuardedStmtBwd` must NOT wrap array-valued adjoints in `if (guard) ... else zeros`,
	// avoiding `phiarr` per-thread stack buffers on `TargetMetal` even at `N = 4096`.
	cLG, err := ast.ParseScalaLay(`
package pr4.largeguarded

@grad
kernel def sumIfPos4096(xs: Arr[F32, 4096], f: F32): F32 = {
  val s = xs.foldLeft(0.0f) { (acc, x) => acc + x * x }
  select(f > 0.0f, s, 0.0f)
}

@grad
kernel def sumIfPos(xs: Arr[F32, 4], f: F32): F32 = {
  val s = xs.foldLeft(0.0f) { (acc, x) => acc + x * x }
  select(f > 0.0f, s, 0.0f)
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cLG): %v", err)
	}
	cLGSingle := asSingleKernelCorpus(cLG)
	vjp4096 := cLGSingle.KernelMap()["sumIfPos4096.vjp"]
	arr4096 := ArrayShape(4096, ScalarShape(KindFloat))
	gradSh4096, err := ConstructNominalShape(cLGSingle.ShapeMap(), cLGSingle.ShapeMap()["sumIfPos4096__Grad"], []Shape{
		arr4096,
		ScalarShape(KindFloat),
	})
	if err != nil {
		t.Fatalf("C.3 ConstructNominalShape(4096): %v", err)
	}
	mkLG, err := CompileKernel(cLGSingle, vjp4096, []Shape{arr4096, ScalarShape(KindFloat), ScalarShape(KindFloat)}, gradSh4096, TargetMetal)
	if err != nil {
		t.Fatalf("C.3 CompileKernel(TargetMetal, N=4096) failed: %v", err)
	}
	if strings.Contains(mkLG.Source, "phiarr") {
		t.Fatalf("C.3 expected zero phiarr stack buffers in N=4096 VJP Metal source:\n%s", mkLG.Source)
	}
	probsLG := []LamProblem{
		{
			ID: "sumIfPos",
			Tests: []LamTestCase{
				{In: []any{[]any{1.0, 2.0, 3.0, 4.0}, 1.0}, Out: 30.0},
				{In: []any{[]any{1.0, 2.0, 3.0, 4.0}, -1.0}, Out: 0.0},
			},
		},
		{
			ID: "sumIfPos.vjp",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{1.0, 2.0, 3.0, 4.0}, 1.0, 1.0},
					Out: map[string]any{"xs": []any{2.0, 4.0, 6.0, 8.0}, "f": 0.0},
				},
				{
					In:  []any{[]any{1.0, 2.0, 3.0, 4.0}, -1.0, 1.0},
					Out: map[string]any{"xs": []any{0.0, 0.0, 0.0, 0.0}, "f": 0.0},
				},
			},
		},
	}
	lgMode := "vm"
	if HasCCompiler() {
		lgMode = "c"
	}
	if _, err := VerifyLamCorpus(cLGSingle, probsLG, false, lgMode); err != nil {
		t.Fatalf("C.3 VerifyLamCorpus(sumIfPos.vjp) failed: %v", err)
	}

	// C.4: `canonicalTableDedupKey` distinguishes 64-bit `KindFloat` tables that collide in `float32`.
	cDedup64, err := ast.ParseScalaLayWithCompanion(`
package pr4.dedup64

def twoTables64Helper(i) = {
  val t1 = (0 until 2).map { k => 1.0 + k.toF32 * 0.0 }
  val t2 = (0 until 2).map { k => 1.0000000000000002 + k.toF32 * 0.0 }
  t2(i) - t1(i)
}
`, `
package pr4.dedup64

kernel def twoTables64(i: I32): F32 = twoTables64Helper(i)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cDedup64): %v", err)
	}
	cDedupSingle := asSingleKernelCorpus(cDedup64)
	gotDiff, err := NewVM(cDedupSingle).EvalKernel(cDedupSingle.KernelMap()["twoTables64"], []Value{IntVal(0)})
	if err != nil {
		t.Fatalf("C.4 EvalKernel(twoTables64) failed: %v", err)
	}
	if gotDiff.AsF64() == 0.0 {
		t.Fatalf("C.4 expected non-zero 64-bit difference (~2.22e-16), got 0.0 (distinct 64-bit tables were deduped together!)")
	}

	// C.5: `Tbl64.toF64` on a Known array in `@grad` (`HoistInlineConstArrays: false`) emits `Tbl64.toF64` in O(1) AST size,
	// not an O(N^2) `select` chain.
	cTC, err := ast.ParseScalaLay(`
package pr4.tblcast

val Tbl64 = (0 until 64).map { i => (i + 1).toF32 * 0.25f }

@grad
kernel def dotTbl64(xs: Arr[F64, 64]): F64 =
  Tbl64.toF64.zip(xs).map { (w, x) => w * x }.foldLeft(0.0d) { (a, b) => a + b }
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cTC): %v", err)
	}
	peTC, err := PartialEvalBody(cTC, cTC.KernelMap()["dotTbl64"].Body, false, Shape{}, []string{"xs"}, []Shape{ArrayShape(64, ScalarShape(KindFloat64))}, PEOptions{
		HoistInlineConstArrays: false,
	})
	if err != nil {
		t.Fatalf("C.5 PartialEvalBody(dotTbl64, HoistInlineConstArrays=false) failed: %v", err)
	}
	if len(peTC.Body.Assigns) > 4 {
		t.Fatalf("C.5 expected O(1) residual statements for 'Tbl64.toF64', got %d assigns", len(peTC.Body.Assigns))
	}
	genTCSrc, err := FormatScalaSynthesizedGrad(cTC, "dotTbl64")
	if err != nil {
		t.Fatalf("C.5 FormatScalaSynthesizedGrad(dotTbl64) failed: %v", err)
	}
	if strings.Contains(genTCSrc, "select(") {
		t.Fatalf("C.5 expected O(1) cast without select chain in generated AD, got:\n%s", genTCSrc)
	}
	if !strings.Contains(genTCSrc, ".toF64") {
		t.Fatalf("C.5 expected '.toF64' cast in generated AD, got:\n%s", genTCSrc)
	}

	// C.6: Multi-read `pePullView` passed as lambda argument, package function argument, `case class` `this`,
	// or tuple-destructured binding is materialized once rather than recomputed on every read.
	cPullMulti, err := ast.ParseScalaLayWithCompanion(`
package pr4.pullmulti

case class PullBox(arr) {
  def sumFirstTwo = arr(0) + arr(1)
}

def sumFirstTwoMod(a) = a(0) + a(1)

def blockArgPullHelper(x) =
  ({ a => a.rotate(1)(0) + a.rotate(2)(0) })((0 until 4).map { i => x * (i + 1).toF32 })

def modArgPullHelper(x) =
  sumFirstTwoMod((0 until 4).map { i => x.sin + i.toF32 })

def selfPullHelper(x) =
  PullBox(arr = (0 until 4).map { i => x.sin + i.toF32 }).sumFirstTwo

def tuplePatPullHelper(x) = {
  val (a, b) = ((0 until 4).map { i => x.sin + i.toF32 }, 1.0)
  a.rotate(1)(0) + a.rotate(2)(0) + b
}
`, `
package pr4.pullmulti

kernel def blockArgPull(x: F32): F32 = blockArgPullHelper(x)
kernel def modArgPull(x: F32): F32 = modArgPullHelper(x)
kernel def selfPull(x: F32): F32 = selfPullHelper(x)
kernel def tuplePatPull(x: F32): F32 = tuplePatPullHelper(x)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cPullMulti): %v", err)
	}
	cPullMultiSingle := asSingleKernelCorpus(cPullMulti)
	for _, tc := range []struct {
		sel     string
		maxCost float64
	}{
		{"blockArgPull", 12.0}, // 4*(i+1 + mul) = 8.0 + 2 apply (3.0) + 1 add (1.0) = 12.0 (would be 20.0 if pull recomputed!)
		{"modArgPull", 24.0},   // 4*(sin 4.0 + add 1.0) = 20.0 + 2 apply (3.0) + 1 add (1.0) = 24.0 (would be 44.0 if recomputed!)
		{"selfPull", 24.0},
		{"tuplePatPull", 25.0},
	} {
		vmPM := NewVM(cPullMultiSingle)
		if _, err := vmPM.EvalKernel(cPullMultiSingle.KernelMap()[tc.sel], []Value{FloatVal64(0.5)}); err != nil {
			t.Fatalf("C.6 %s VM failed: %v", tc.sel, err)
		}
		if vmPM.DynamicOpCost() > tc.maxCost {
			t.Fatalf("C.6 %s W_dyn = %v > %v (multi-read pePullView was recomputed!)", tc.sel, vmPM.DynamicOpCost(), tc.maxCost)
		}
	}

	// C.7: `combineCotNodes` propagates `materializeCotNode` errors instead of silently dropping `delta`.
	gTest := newASTGen(nil)
	unboundSymArr := SymbolicArrayShape("UnboundDimN", ScalarShape(KindFloat))
	malformedPrev := &cotNode{
		left: &cotNode{hasExpr: true, expr: astFloat(1.0)},
	}
	deltaNode := &cotNode{hasExpr: true, expr: astIdent("dArr")}
	if _, err := combineCotNodes(gTest, unboundSymArr, malformedPrev, deltaNode, map[string]ast.Expr{}); err == nil {
		t.Fatalf("C.7 expected combineCotNodes to return error on unbound symbolic array dimension, got nil")
	}
}

func TestPR4VerificationReviewFixes(t *testing.T) {
	InitLamPrimitives()
	// 1. Regression check: runtime `if/else` whose arm is an all-faulting Known `.map` (`dyn4`, `dyn40`, `dyn4Sqrt`)
	//    preserves its `Arr[F32, N]` array shape instead of collapsing to a zero-value `I32` expression.
	cDyn, err := ast.ParseScalaLayWithCompanion(`
package pr4.dynfault

def dyn4Helper(x, q) =
  if (q > 0) (0 until 4).map { _ => 1.0 / 0.0 }
  else (0 until 4).map { i => x + i.toF32 }

def dyn40Helper(x, q) =
  if (q > 0) (0 until 40).map { _ => 1.0 / 0.0 }
  else (0 until 40).map { i => x + i.toF32 }

def dyn4SqrtHelper(x, q) =
  if (q > 0) (0 until 4).map { _ => (-4.0).sqrt }
  else (0 until 4).map { i => x + i.toF32 }
`, `
package pr4.dynfault

kernel def dyn4(x: F32, q: I32): Arr[F32, 4] = dyn4Helper(x, q)
kernel def dyn40(x: F32, q: I32): Arr[F32, 40] = dyn40Helper(x, q)
kernel def dyn4Sqrt(x: F32, q: I32): Arr[F32, 4] = dyn4SqrtHelper(x, q)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cDyn): %v", err)
	}
	cDynSingle := asSingleKernelCorpus(cDyn)
	want40 := make([]any, 40)
	for i := 0; i < 40; i++ {
		want40[i] = 10.0 + float64(i)
	}
	probsDynSafe := []LamProblem{
		{ID: "dyn4", Tests: []LamTestCase{{In: []any{10.0, 0.0}, Out: []any{10.0, 11.0, 12.0, 13.0}}}},
		{ID: "dyn40", Tests: []LamTestCase{{In: []any{10.0, 0.0}, Out: want40}}},
		{ID: "dyn4Sqrt", Tests: []LamTestCase{{In: []any{10.0, 0.0}, Out: []any{10.0, 11.0, 12.0, 13.0}}}},
	}
	if _, err := VerifyLamCorpus(cDynSingle, probsDynSafe, true, "vm"); err != nil {
		t.Fatalf("dyn4/dyn40/dyn4Sqrt safe arm VM failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cDynSingle, probsDynSafe, true, "both"); err != nil {
			t.Fatalf("dyn4/dyn40/dyn4Sqrt safe arm both failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cDynSingle, probsDynSafe, true, "c-emu"); err != nil {
			t.Fatalf("dyn4/dyn40/dyn4Sqrt safe arm c-emu failed: %v", err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cDynSingle, probsDynSafe, true, "all"); err != nil {
			t.Fatalf("dyn4/dyn40/dyn4Sqrt safe arm all (live Metal) failed: %v", err)
		}
		// Taken faulting arm on Metal sets FAULT_DIV_ZERO / FAULT_DOMAIN under the unified fault_bits ABI.
		_, err4 := EvalCompiledMetalKernel(cDynSingle, cDynSingle.KernelMap()["dyn4"], []Value{FloatVal64(10.0), IntVal(1)}, ArrayShape(4, ScalarShape(KindFloat)))
		if fm, ok := ExtractRuntimeFault(err4); !ok || fm&FaultDivZero == 0 {
			t.Fatalf("expected Metal dyn4 taken arm -> FAULT_DIV_ZERO, got err=%v", err4)
		}
		_, errSq := EvalCompiledMetalKernel(cDynSingle, cDynSingle.KernelMap()["dyn4Sqrt"], []Value{FloatVal64(10.0), IntVal(1)}, ArrayShape(4, ScalarShape(KindFloat)))
		if fm, ok := ExtractRuntimeFault(errSq); !ok || fm != FaultDomain {
			t.Fatalf("expected Metal dyn4Sqrt taken arm -> FAULT_DOMAIN, got err=%v", errSq)
		}
	}
	for _, sel := range []string{"dyn4", "dyn40", "dyn4Sqrt"} {
		kd := cDynSingle.KernelMap()[sel]
		if _, err := NewVM(cDynSingle).EvalKernel(kd, []Value{FloatVal64(10.0), IntVal(1)}); err == nil {
			t.Fatalf("expected VM fault on taken faulting arm of %s", sel)
		}
	}

	// 2. Constant-index out-of-bounds `G(9)` in a runtime arm feeding another op (`G(9) + x` and `(-G(9)) + x`):
	//    preserves the hoisted `G` table read and surrounding ops in the residual AST and raises unified `FAULT_OOB` when taken.
	cOOB, err := ast.ParseScalaLay(`
package pr4.lazyoob

val G = (0 until 4).map { i => (i + 1) * 0.5f }

kernel def f(x: F32, q: I32): F32 =
  if (q > 2) G(9) + x else x

kernel def fNeg(x: F32, q: I32): F32 =
  if (q > 2) (-G(9)) + x else x
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cOOB): %v", err)
	}
	cOOBSingle := asSingleKernelCorpus(cOOB)
	probsOOBSafe := []LamProblem{
		{ID: "f", Tests: []LamTestCase{
			{In: []any{7.0, 1.0}, Out: 7.0},
			{In: []any{7.0, 3.0}, Fault: "FAULT_OOB"},
		}},
		{ID: "fNeg", Tests: []LamTestCase{
			{In: []any{7.0, 1.0}, Out: 7.0},
			{In: []any{7.0, 3.0}, Fault: "FAULT_OOB"},
		}},
	}
	if _, err := VerifyLamCorpus(cOOBSingle, probsOOBSafe, true, "vm"); err != nil {
		t.Fatalf("LazyOOBOp VM failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cOOBSingle, probsOOBSafe, true, "both"); err != nil {
			t.Fatalf("LazyOOBOp both failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cOOBSingle, probsOOBSafe, true, "c-emu"); err != nil {
			t.Fatalf("LazyOOBOp c-emu failed: %v", err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cOOBSingle, probsOOBSafe, true, "all"); err != nil {
			t.Fatalf("LazyOOBOp all (live Metal) failed: %v", err)
		}
	}
	for _, tc := range []struct {
		sel        string
		wantSubstr string
	}{
		{"f", "lam_clamp_at(9, 4)"},
		{"fNeg", "lam_clamp_at(9, 4)"},
	} {
		mk, err := CompileKernel(cOOB, cOOB.KernelMap()[tc.sel], []Shape{ScalarShape(KindFloat), ScalarShape(KindInt)}, ScalarShape(KindFloat), TargetMetal)
		if err != nil {
			t.Fatalf("CompileKernel(%s, TargetMetal): %v", tc.sel, err)
		}
		if !strings.Contains(mk.Source, tc.wantSubstr) {
			t.Fatalf("%s expected residual clamped G[9] read (%q) in Metal MSL, got:\n%s", tc.sel, tc.wantSubstr, mk.Source)
		}
	}
}

func TestPR4ReReviewFixes(t *testing.T) {
	InitLamPrimitives()
	checkMode := "vm"
	if HasCCompiler() {
		checkMode = "both"
	}
	allMode := checkMode
	if HasMetalDevice() {
		allMode = "all"
	}

	// 1. Tuple- and shape-valued results of faulting-condition branches (`j8`, `select`, and `h6.vjp` under `@grad`)
	//    preserve the original fault (`%: modulo by zero`, OOB index) rather than falling back to float div-by-zero.
	cJ8, err := ast.ParseScalaLay(`
package pr4.j8

case class Pair2(a: F32, b: F32)

kernel def j8(x: F32, q: I32): (F32, F32) =
  if (q > 0) {
    if ((1 % 0) > q) (x, 3.0f) else (x, 4.0f)
  } else (x, 1.0f)

kernel def j8Sel(x: F32, q: I32): Pair2 =
  if (q > 0) select((1 % 0) > q, Pair2(a = x, b = 3.0f), Pair2(a = x, b = 4.0f))
  else Pair2(a = x, b = 1.0f)
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cJ8): %v", err)
	}
	cJ8Single := asSingleKernelCorpus(cJ8)
	if _, err := VerifyLamCorpus(cJ8Single, []LamProblem{
		{ID: "j8", Tests: []LamTestCase{{In: []any{7.0, 0.0}, Out: map[string]any{"pair": []any{7.0, 1.0}}}}},
		{ID: "j8Sel", Tests: []LamTestCase{{In: []any{7.0, 0.0}, Out: map[string]any{"a": 7.0, "b": 1.0}}}},
	}, true, allMode); err != nil {
		t.Fatalf("Inline #1 untaken j8/j8Sel failed: %v", err)
	}
	for _, sel := range []string{"j8", "j8Sel"} {
		kd := cJ8Single.KernelMap()[sel]
		_, vmErr := NewVM(cJ8Single).EvalKernel(kd, []Value{FloatVal64(7.0), IntVal(1)})
		if fm, ok := ExtractRuntimeFault(vmErr); !ok || fm != FaultDivZero {
			t.Fatalf("%s expected VM FAULT_DIV_ZERO, got %v", sel, vmErr)
		}
		if HasCCompiler() {
			_, outSh, _ := SpecializeKernelDims(cJ8Single, kd, "")
			_, cErr := EvalCompiledCKernel(cJ8Single, kd, []Value{FloatVal64(7.0), IntVal(1)}, outSh)
			if fm, ok := ExtractRuntimeFault(cErr); !ok || fm != FaultDivZero {
				t.Fatalf("%s expected TargetC FAULT_DIV_ZERO, got %v", sel, cErr)
			}
		}
	}

	tmpDir := t.TempDir()
	h6LamPath := filepath.Join(tmpDir, "h6.lam")
	h6LayPath := filepath.Join(tmpDir, "h6.lay")
	if err := os.WriteFile(h6LamPath, []byte(`package main

def h6Helper(x, q) =
  if (q > 0) {
    if ((0 until 4)(9) > q) x * 3.0 else x * 4.0
  } else x * 2.0
`), 0644); err != nil {
		t.Fatalf("WriteFile(h6LamPath): %v", err)
	}
	if err := os.WriteFile(h6LayPath, []byte(`package main

@grad
kernel def h6(x: F32, q: I32): F32 = h6Helper(x, q)
`), 0644); err != nil {
		t.Fatalf("WriteFile(h6LayPath): %v", err)
	}
	cH6, err := ast.LoadScalaLayFile(h6LayPath)
	if err != nil {
		t.Fatalf("LoadScalaLayFile(h6): %v", err)
	}
	cH6Single := asSingleKernelCorpus(cH6)
	kdH6Vjp := cH6Single.KernelMap()["h6.vjp"]
	_, vmH6Err := NewVM(cH6Single).EvalKernel(kdH6Vjp, []Value{FloatVal64(7.0), IntVal(1), FloatVal64(1.0)})
	if fm, ok := ExtractRuntimeFault(vmH6Err); !ok || fm != FaultOOB {
		t.Fatalf("h6.vjp expected VM FAULT_OOB (preserved from condition, not generic FAULT_DIV_ZERO), got %v", vmH6Err)
	}
	if HasCCompiler() {
		_, outShH6, _ := SpecializeKernelDims(cH6Single, kdH6Vjp, "")
		_, cH6Err := EvalCompiledCKernel(cH6Single, kdH6Vjp, []Value{FloatVal64(7.0), IntVal(1), FloatVal64(1.0)}, outShH6)
		if fm, ok := ExtractRuntimeFault(cH6Err); !ok || fm != FaultOOB {
			t.Fatalf("h6.vjp expected TargetC FAULT_OOB, got %v", cH6Err)
		}
	}

	// 2. `.size` of a faulting constant array in a taken arm (`k33`, `k33Fold`) traps consistently on VM, C, `c-emu`, and Metal.
	cK33, err := ast.ParseScalaLayWithCompanion(`
package pr4.k33

def k33Helper(x, q) =
  if (q > 0) (0 until 4).map { i => 1.0 / i.toF32 }.size.toF32 else x

def k33FoldHelper(x, q) =
  if (q > 0) {
    val arr = (0 until 4).map { i => 1.0 / i.toF32 }
    arr.rotate(1).size.toF32
  } else x
`, `
package pr4.k33

kernel def k33(x: F32, q: I32): F32 = k33Helper(x, q)
kernel def k33Fold(x: F32, q: I32): F32 = k33FoldHelper(x, q)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cK33): %v", err)
	}
	cK33Single := asSingleKernelCorpus(cK33)
	if _, err := VerifyLamCorpus(cK33Single, []LamProblem{
		{ID: "k33", Tests: []LamTestCase{{In: []any{7.0, 0.0}, Out: 7.0}}},
		{ID: "k33Fold", Tests: []LamTestCase{{In: []any{7.0, 0.0}, Out: 7.0}}},
	}, true, allMode); err != nil {
		t.Fatalf("Inline #2 untaken k33 failed: %v", err)
	}
	for _, sel := range []string{"k33", "k33Fold"} {
		kd := cK33Single.KernelMap()[sel]
		if _, err := NewVM(cK33Single).EvalKernel(kd, []Value{FloatVal64(7.0), IntVal(1)}); err == nil {
			t.Fatalf("%s expected VM FAULT_DIV_ZERO, got nil", sel)
		}
		if HasCCompiler() {
			if _, err := EvalCompiledCKernel(cK33Single, kd, []Value{FloatVal64(7.0), IntVal(1)}, ScalarShape(KindFloat)); err == nil {
				t.Fatalf("%s expected TargetC FAULT_DIV_ZERO, got nil", sel)
			}
			if _, err := EvalCompiledCEmuKernel(cK33Single, kd, []Value{FloatVal64(7.0), IntVal(1)}, ScalarShape(KindFloat)); err == nil {
				t.Fatalf("%s expected TargetCEmu FAULT_DIV_ZERO, got nil", sel)
			}
		}
		if HasMetalDevice() {
			_, mErr := EvalCompiledMetalKernel(cK33Single, kd, []Value{FloatVal64(7.0), IntVal(1)}, ScalarShape(KindFloat))
			if fm, ok := ExtractRuntimeFault(mErr); !ok || fm != FaultDivZero {
				t.Fatalf("%s expected TargetMetal FAULT_DIV_ZERO, got %v", sel, mErr)
			}
		}
	}

	// 3. `.rotate`, `.slice`, or `.lay` `.shift3d` with a runtime offset on a faulting array (`n14`, `n14At`, `n14Slice`, `n14Shift3d`)
	//    compiles cleanly and succeeds when the arm is untaken, trapping at runtime only when taken.
	cN14, err := ast.ParseScalaLayWithCompanion(`
package pr4.n14

def n14Helper(xs, q) =
  if (q > 0) (0 until 4).map { i => 1.0 / i.toF32 }.rotate(q) else xs

def n14AtHelper(x, q) =
  if (q > 0) (0 until 4).map { i => 1.0 / i.toF32 }.rotate(q)(0) else x

def n14SliceHelper(xs, q) =
  if (q > 0) (0 until 6).map { i => 1.0 / i.toF32 }.rotate(q).slice(1, 1) else xs
`, `
package pr4.n14

kernel def n14(xs: Arr[F32, 4], q: I32): Arr[F32, 4] = n14Helper(xs, q)
kernel def n14At(x: F32, q: I32): F32 = n14AtHelper(x, q)
kernel def n14Slice(xs: Arr[F32, 4], q: I32): Arr[F32, 4] = n14SliceHelper(xs, q)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cN14): %v", err)
	}
	cN14Single := asSingleKernelCorpus(cN14)
	if _, err := VerifyLamCorpus(cN14Single, []LamProblem{
		{ID: "n14", Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0, 3.0, 4.0}, 0.0}, Out: []any{1.0, 2.0, 3.0, 4.0}}}},
		{ID: "n14At", Tests: []LamTestCase{{In: []any{9.0, 0.0}, Out: 9.0}}},
		{ID: "n14Slice", Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0, 3.0, 4.0}, 0.0}, Out: []any{1.0, 2.0, 3.0, 4.0}}}},
	}, true, allMode); err != nil {
		t.Fatalf("Inline #3 untaken n14 failed: %v", err)
	}
	arr4, _ := ArrayVal([]Value{FloatVal64(1), FloatVal64(2), FloatVal64(3), FloatVal64(4)})
	kdN14 := cN14Single.KernelMap()["n14"]
	if _, err := NewVM(cN14Single).EvalKernel(kdN14, []Value{arr4, IntVal(1)}); err == nil {
		t.Fatalf("n14 taken arm expected VM FAULT_DIV_ZERO, got nil")
	}
	if HasCCompiler() {
		if _, err := EvalCompiledCKernel(cN14Single, kdN14, []Value{arr4, IntVal(1)}, ArrayShape(4, ScalarShape(KindFloat))); err == nil {
			t.Fatalf("n14 taken arm expected TargetC FAULT_DIV_ZERO, got nil")
		}
	}

	cN14Shift, err := ast.ParseScalaLay(`
package pr4.n14shift

kernel def n14Shift3d[N](xs: Buf[F32, N], q: I32): Buf[F32, N] =
  if (q > 0) (0 until N).map { i => 1.0f / i.toF32 }.shift3d((2, 2, 2), (q, 0, 0), Halo.Periodic).toBuf
  else xs
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cN14Shift): %v", err)
	}
	if _, err := VerifyLamCorpus(cN14Shift, []LamProblem{
		{ID: "n14Shift3d", Tests: []LamTestCase{
			{In: []any{[]any{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}, 0.0}, Out: []any{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}},
			{In: []any{[]any{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}, 1.0}, Fault: "FAULT_DIV_ZERO"},
		}},
	}, true, allMode); err != nil {
		t.Fatalf("Inline #3 n14Shift3d failed: %v", err)
	}

	// 4. Folded float-literal arrays in `F64` kernels remain precision-polymorphic (`e1`, `e2`, `e2Big`, `e4`, `zip.map`, `scan`, and 64-element hoisted `0.1`).
	cE64, err := ast.ParseScalaLayWithCompanion(`
package pr4.e64

def e1Helper(x, q) = (0 until 4).map { _ => 2.0 }
def e2Helper(x) = (0 until 4).map { _ => 2.0 }.foldLeft(x) { (s, e) => s + e }
def e2BigHelper(x) = (0 until 64).map { _ => 0.1 }.foldLeft(x) { (s, e) => s + e }
def e4Helper(x, q) =
  if (q > 0) (0 until 4).map { _ => 2.0 }
  else (0 until 4).map { _ => x }
def eZipFoldHelper(x) =
  (0 until 4).zip(0 until 4).map { (_, _) => 2.0 }.foldLeft(x) { (s, e) => s + e }
def eScanHelper(x) =
  (0 until 4).map { _ => 2.0 }.scan(x) { (s, e) => s + e }
`, `
package pr4.e64

kernel def e1(x: F64, q: I32): Arr[F64, 4] = e1Helper(x, q)
kernel def e2(x: F64): F64 = e2Helper(x)
kernel def e2Big(x: F64): F64 = e2BigHelper(x)
kernel def e4(x: F64, q: I32): Arr[F64, 4] = e4Helper(x, q)
kernel def eZip(xs: Arr[F64, 4]): Arr[F64, 4] = {
  val r4: Arr[I32, 4] = 0 until 4
  r4.zip(r4).map { (_, _) => 2.0 }.zip(xs).map { (a, b) => a + b }
}
kernel def eZipFold(x: F64): F64 = eZipFoldHelper(x)
kernel def eScan(x: F64): Arr[F64, 4] = eScanHelper(x)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cE64): %v", err)
	}
	if _, err := VerifyLamCorpus(asSingleKernelCorpus(cE64), []LamProblem{
		{ID: "e1", Tests: []LamTestCase{{In: []any{3.0, 1.0}, Out: []any{2.0, 2.0, 2.0, 2.0}}}},
		{ID: "e2", Tests: []LamTestCase{{In: []any{1.5}, Out: 9.5}}},
		{ID: "e2Big", Tests: []LamTestCase{{In: []any{1.0}, Out: 7.4}}},
		{ID: "e4", Tests: []LamTestCase{
			{In: []any{5.0, 1.0}, Out: []any{2.0, 2.0, 2.0, 2.0}},
			{In: []any{5.0, 0.0}, Out: []any{5.0, 5.0, 5.0, 5.0}},
		}},
		{ID: "eZip", Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0, 3.0, 4.0}}, Out: []any{3.0, 4.0, 5.0, 6.0}}}},
		{ID: "eZipFold", Tests: []LamTestCase{{In: []any{1.5}, Out: 9.5}}},
		{ID: "eScan", Tests: []LamTestCase{{In: []any{1.0}, Out: []any{3.0, 5.0, 7.0, 9.0}}}},
	}, true, allMode); err != nil {
		t.Fatalf("Inline #4 VerifyLamCorpus(cE64) failed: %v", err)
	}
}
