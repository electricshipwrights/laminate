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

func TestPartialEval64BitConstantFoldingAndZeroWDyn(t *testing.T) {
	InitLamPrimitives()

	c, err := ast.ParseCorpus(`
shape Pair64 {
    Float a.
    Float b
}

UnitScale := ((2.0 f64) sqrt) * ((0.5 f64) cos) + ((1.0 f64) / (3.0 f64)).
ConstPair := (Pair64 a: (0.25 cos) b: (0.25 sin)) f64.

kernel scale64: f64 x -> f64 [
    | localK |
    localK := UnitScale + (ConstPair a) - (ConstPair b).
    x * localK
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	kd := c.KernelMap()["scale64:"]
	wantK := math.Sqrt(2.0)*math.Cos(0.5) + (1.0 / 3.0) + math.Cos(0.25) - math.Sin(0.25)

	vm := NewVM(c)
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
	mKern, err := CompileKernel(c, kd, []Shape{ScalarShape(KindFloat64)}, ScalarShape(KindFloat64), TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(Metal): %v", err)
	}
	// Strip runtime preamble before checking kernel body calls:
	fnIdx := strings.Index(mKern.Source, "kernel void lam_scale64_1")
	if fnIdx < 0 {
		t.Fatalf("missing kernel void lam_scale64_1 in Metal source")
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
			ID: "scale64:",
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
		if _, err := VerifyLamCorpus(c, probs, false, mode); err != nil {
			t.Fatalf("VerifyLamCorpus(%s): %v", mode, err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(c, probs, false, "metal"); err != nil {
			t.Fatalf("VerifyLamCorpus(metal): %v", err)
		}
	}
}

func TestKnownFaultPropagationAndBranchSpecialization(t *testing.T) {
	InitLamPrimitives()

	// 1. Valid kernels where `KnownFault` arms/temporaries/fields are discarded by `Known(bool)` specialization or liveness.
	cSafe, err := ast.ParseCorpus(`
Tbl3 := (3 iota) collect: [ :i | (i = 0) select: 0.0 else: (1.0 / i) ].

kernel discardedFaults: f32 x -> f32 [
    | dead unusedL keepR a b c d |
    dead := 1.0 / 0.0.
    { unusedL. keepR } := { (-4.0) sqrt. x + 1.0 }.
    a := true select: keepR else: (1.0 / 0.0).
    b := false select: (Tbl3 at: 99) else: (Tbl3 at: 2).
    c := true ifTrue: [ a + b ] ifFalse: [ 1000.0 exp ].
    d := (0 = 0) select: c else: ((7 % 0) f32).
    d
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cSafe): %v", err)
	}
	kdSafe := cSafe.KernelMap()["discardedFaults:"]
	vm := NewVM(cSafe)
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
		probs := []LamProblem{{ID: "discardedFaults:", Tests: []LamTestCase{{In: []any{3.0}, Out: 4.5}}}}
		if _, err := VerifyLamCorpus(cSafe, probs, false, "both"); err != nil {
			t.Fatalf("VerifyLamCorpus(both) on discardedFaults: %v", err)
		}
	}
	if _, err := DifferentiateTarget(cSafe, "discardedFaults:", GradOptions{}); err != nil {
		t.Fatalf("DifferentiateTarget(discardedFaults:) failed: %v", err)
	}

	// 2. Live `KnownFault` cases must fail compilation deterministically with the exact `FaultMask` across VM, codegen, and grad.
	faultCases := []struct {
		name     string
		src      string
		inShapes []Shape
		inVals   []Value
		wantBit  FaultMask
	}{
		{
			name:     "unconditional_float_div_zero",
			src:      `kernel bad: f32 x -> f32 [ x + (1.0 / 0.0) ]`,
			inShapes: []Shape{ScalarShape(KindFloat)},
			inVals:   []Value{FloatVal(1.0)},
			wantBit:  FaultDivZero,
		},
		{
			name:     "selected_false_arm_int_mod_zero",
			src:      `kernel bad: i32 x -> i32 [ false select: x else: (7 % 0) ]`,
			inShapes: []Shape{ScalarShape(KindInt)},
			inVals:   []Value{IntVal(1)},
			wantBit:  FaultDivZero,
		},
		{
			name:     "dynamic_select_keeps_known_fault_live",
			src:      `kernel bad: bool cond x: f32 x -> f32 [ cond select: x else: ((-9.0) sqrt) ]`,
			inShapes: []Shape{ScalarShape(KindBool), ScalarShape(KindFloat)},
			inVals:   []Value{BoolVal(true), FloatVal(2.0)},
			wantBit:  FaultDomain,
		},
		{
			name:     "faulted_select_condition_propagates_taint",
			src:      `kernel bad: f32 x -> f32 [ ((1.0 / 0.0) > 0.5) select: x else: 0.0 ]`,
			inShapes: []Shape{ScalarShape(KindFloat)},
			inVals:   []Value{FloatVal(2.0)},
			wantBit:  FaultDivZero,
		},
		{
			name:     "known_array_oob_at",
			src:      `Tbl := (4 iota) collect: [ :i | i * 2.0 ]. kernel bad: f32 x -> f32 [ x + (Tbl at: 4) ]`,
			inShapes: []Shape{ScalarShape(KindFloat)},
			inVals:   []Value{FloatVal(1.0)},
			wantBit:  FaultOOB,
		},
		{
			name:     "known_exp_overflow_nonfinite",
			src:      `kernel bad: f64 x -> f64 [ x + ((1000.0 f64) exp) ]`,
			inShapes: []Shape{ScalarShape(KindFloat64)},
			inVals:   []Value{Float64Val(1.0)},
			wantBit:  FaultNonFinite,
		},
	}

	for _, tc := range faultCases {
		t.Run(tc.name, func(t *testing.T) {
			cf, err := ast.ParseCorpus(tc.src)
			if err != nil {
				t.Fatalf("ParseCorpus: %v", err)
			}
			var kd ast.KernelDecl
			for _, k := range cf.Kernels {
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
			_, vmErr := NewVM(cf).EvalKernel(kd, tc.inVals)
			checkErr("VM", vmErr)
			_, cErr := CompileKernel(cf, kd, tc.inShapes, ScalarShape(tc.inVals[len(tc.inVals)-1].Shape.Kind), TargetC)
			checkErr("CompileKernel(C)", cErr)
			_, mErr := CompileKernel(cf, kd, tc.inShapes, ScalarShape(tc.inVals[len(tc.inVals)-1].Shape.Kind), TargetMetal)
			checkErr("CompileKernel(Metal)", mErr)
			_, gErr := DifferentiateTarget(cf, kd.Selector, GradOptions{})
			checkErr("DifferentiateTarget", gErr)
		})
	}
}

func TestHoistedConstantTablesInMetalAndC99(t *testing.T) {
	InitLamPrimitives()

	// Build a 64-entry f64 square-root LUT at compile time using 8 Newton iterations per entry,
	// plus an i32 bounce-back table (`Opp4`), and index both dynamically at runtime!
	c, err := ast.ParseCorpus(`
Opp4 := (4 iota) collect: [ :i | 3 - i ].

SqrtLUT64 := (64 iota) collect: [ :i |
    | target |
    target := ((i + 1) f64) * (0.25 f64).
    (8 iota) inject: (1.0 f64) into: [ :g :step |
        (g + (target / g)) * (0.5 f64)
    ]
].

kernel lookupBounce: f64[4] dists dir: i32 q lutIdx: i32 k -> f64 [
    | opp |
    opp := Opp4 at: q.
    (dists at: opp) * (SqrtLUT64 at: k)
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	kd := c.KernelMap()["lookupBounce:dir:lutIdx:"]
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
	fnIdx := strings.Index(mKern.Source, "kernel void lam_lookupBounce_dir_lutIdx_3")
	if fnIdx < 0 {
		t.Fatalf("missing kernel function in Metal source")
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

	// Verify VM charges 0 W_dyn for building Opp4 and the 64x8 Newton LUT (only 3 runtime `at:` + 1 `f64` `*` = 4.5 + 6.0 = 10.5 W_dyn)!
	dists, _ := ArrayVal([]Value{Float64Val(10.0), Float64Val(20.0), Float64Val(30.0), Float64Val(40.0)})
	vm := NewVM(c)
	got, err := vm.EvalKernel(kd, []Value{dists, IntVal(1), IntVal(35)}) // opp = 2 -> 30.0; target = 36 * 0.25 = 9.0 -> sqrt = 3.0 -> 90.0
	if err != nil {
		t.Fatalf("VM EvalKernel: %v", err)
	}
	if math.Abs(got.AsF64()-90.0) > 1e-13 {
		t.Fatalf("VM lookupBounce = %.16g, want 90.0", got.AsF64())
	}
	if vm.DynamicOpCost() != 10.5 {
		t.Fatalf("lookupBounce W_dyn = %v, want 10.5 (3 at: = 4.5 + 1 f64 * = 6.0; table build = 0)", vm.DynamicOpCost())
	}

	probs := []LamProblem{
		{
			ID: "lookupBounce:dir:lutIdx:",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{10.0, 20.0, 30.0, 40.0}, map[string]any{"int": 1.0}, map[string]any{"int": 35.0}},
					Out: 90.0,
				},
			},
		},
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(c, probs, false, "c"); err != nil {
			t.Fatalf("VerifyLamCorpus(c): %v", err)
		}
		if _, err := VerifyLamCorpus(c, probs, false, "c-emu"); err != nil {
			t.Fatalf("VerifyLamCorpus(c-emu): %v", err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(c, probs, false, "metal"); err != nil {
			t.Fatalf("VerifyLamCorpus(metal): %v", err)
		}
	}
}

func TestBudgetedLiteralFoldUnrolling(t *testing.T) {
	InitLamPrimitives()

	c, err := ast.ParseCorpus(`
Offsets3 := (3 iota) collect: [ :i | i - 1 ].
Weights3 := (3 iota) collect: [ :i | (i = 1) select: 0.5 else: 0.25 ].

"1. Within budget (trip = 3 <= 32, ops <= 512): unrolls and specializes off = 0!"
kernel stencilUnrolled: f32[8] u idx: i32 k -> f32 [
    (3 iota) inject: 0.0 into: [ :acc :i |
        | off w |
        off := Offsets3 at: i.
        w := Weights3 at: i.
        (off = 0) select: (acc + (w * (u at: k)))
                  else: (acc + (w * (u at: ((k + off) % 8))))
    ]
]

"2. Exceeds trip product budget (40 > 32): stays a compact for loop!"
kernel overTripBudget: f32 x -> f32 [
    (40 iota) inject: x into: [ :acc :i | acc * 0.99 + 0.01 ]
]

"3. Nested 9 x 9 = 81 > 32: keeps outer 9-loop compact while unrolling inner 9-loop!"
kernel nested9x9: f32 x -> f32 [
    (9 iota) inject: 0.0 into: [ :outerAcc :i |
        (9 iota) inject: outerAcc into: [ :innerAcc :j |
            innerAcc + (x * ((i + 1) * (j + 1)))
        ]
    ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	km := c.KernelMap()

	// 1. `stencilUnrolled:idx:` must have ZERO `for` loops in Metal!
	mStencil, err := CompileKernel(c, km["stencilUnrolled:idx:"], []Shape{ArrayShape(8, ScalarShape(KindFloat)), ScalarShape(KindInt)}, ScalarShape(KindFloat), TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(stencilUnrolled): %v", err)
	}
	if strings.Contains(mStencil.Source, "for (") {
		t.Fatalf("expected 3-point literal fold to unroll completely without `for` loop:\n%s", mStencil.Source)
	}

	// 2. `overTripBudget:` (40 > 32) must keep its `for` loop!
	mOver, err := CompileKernel(c, km["overTripBudget:"], []Shape{ScalarShape(KindFloat)}, ScalarShape(KindFloat), TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(overTripBudget): %v", err)
	}
	if strings.Count(mOver.Source, "for (int ") != 1 {
		t.Fatalf("expected 40-trip fold (> 32) to preserve 1 compact `for` loop, got:\n%s", mOver.Source)
	}

	// 3. `nested9x9:` (9 * 9 = 81 > 32) must keep outer `for` loop (1 `for` loop, NOT 2 and NOT 0) while unrolling inner 9-loop!
	mNest, err := CompileKernel(c, km["nested9x9:"], []Shape{ScalarShape(KindFloat)}, ScalarShape(KindFloat), TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(nested9x9): %v", err)
	}
	if gotLoops := strings.Count(mNest.Source, "for (int "); gotLoops != 1 {
		t.Fatalf("expected nested 9x9 fold to keep 1 outer `for` loop and unroll inner 9-loop, got %d loops:\n%s", gotLoops, mNest.Source)
	}

	// Verify numerical parity across backends (`sum_{i=1..9} sum_{j=1..9} i*j = 45 * 45 = 2025`):
	probs := []LamProblem{
		{
			ID: "stencilUnrolled:idx:",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0}, map[string]any{"int": 0.0}},
					Out: 0.25*128.0 + 0.5*1.0 + 0.25*2.0, // 33.0 (Euclidean (-1) % 8 = 7 -> 128.0)
				},
			},
		},
		{
			ID: "nested9x9:",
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
	if _, err := VerifyLamCorpus(c, probs, false, mode); err != nil {
		t.Fatalf("VerifyLamCorpus(%s): %v", mode, err)
	}
}

func TestGradStructuralZeroPruningAndGuardedSelectAdjoint(t *testing.T) {
	InitLamPrimitives()

	// 1. Structural `0_adj` pruning on unused composite fields (`Complex re: (x * x) im: (y sin)` -> `.re`):
	cPrune, err := ast.ParseCorpus(`
shape Complex {
    Float re.
    Float im
}

kernel onlyReal: f32 x unusedY: f32 y -> f32 [
    | z |
    z := Complex re: (x * x) im: (y sin).
    z re
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cPrune): %v", err)
	}
	gPrune, err := DifferentiateTarget(cPrune, "onlyReal:unusedY:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("DifferentiateTarget(onlyReal:unusedY:): %v", err)
	}
	bwdSrc := ast.FormatKernelDecl(*gPrune.BwdKernel)
	if strings.Contains(bwdSrc, "cos") || strings.Contains(bwdSrc, "+ 0.0") || strings.Contains(bwdSrc, "0.0 +") {
		t.Fatalf("expected 0_adj pruning to eliminate dead `y sin` backward `cos` and `+ 0.0` in BwdKernel:\n%s", bwdSrc)
	}
	if len(gPrune.TapeShapeDecl.Slots) != 1 {
		t.Fatalf("expected backward 0_adj reachability to tape only `x` (1 slot), got %d slots:\n%s",
			len(gPrune.TapeShapeDecl.Slots), ast.FormatShapeDecl(*gPrune.TapeShapeDecl))
	}

	// 2. Guarded `select:else:` reverse-mode adjoint skipping at `d = 0.0` (`(d = 0.0) select: 0.0 else: ((n sin) / d)`):
	// In `-split` backward mode AND forward-safe combined `vjp:`, evaluating at `d = 0.0` must NOT divide by zero,
	// must NOT produce NaN on Metal, and must skip the unselected arm's backward SFU/division ops!
	cGuard, err := ast.ParseCorpus(`
Float >> nonZero [
    (self = 0.0) select: 1.0 else: self
]

kernel guardedSinc: f64 n by: f64 d -> f64 [
    (d = (0.0 f64)) select: (0.0 f64) else: ((n sin) / d)
]

kernel safeSincVjpTarget: f64 n by: f64 d -> f64 [
    | safeD |
    safeD := (d = (0.0 f64)) select: (1.0 f64) else: d.
    (d = (0.0 f64)) select: (0.0 f64) else: ((n sin) / safeD)
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cGuard): %v", err)
	}

	// Differentiate `guardedSinc:by:` with `-split` and run `guardedSinc_by_2_bwd:` directly at `d = 0.0` (`cond = true`)!
	gSplit, err := DifferentiateTarget(cGuard, "guardedSinc:by:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("DifferentiateTarget(guardedSinc:by:): %v", err)
	}
	augSplit := cGuard.Clone()
	if gSplit.TapeShapeDecl != nil {
		augSplit.Shapes = append(augSplit.Shapes, *gSplit.TapeShapeDecl)
	}
	augSplit.Shapes = append(augSplit.Shapes, gSplit.GradShapeDecl)
	augSplit.Kernels = append(augSplit.Kernels, *gSplit.BwdKernel)
	if err := augSplit.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG(augSplit): %v\n%s", err, gSplit.FormatDecls(true))
	}
	bwdKD := augSplit.KernelMap()[gSplit.BwdKernel.Selector]

	// Construct Tape value at the exact singularity `d = 0.0`, `n = 1.2`, `cond = true`:
	var tapeType ast.TypeExpr
	tapeType = bwdKD.Params[0].Type
	ac := 0
	tapeSh, err := ResolveTypeExpr(augSplit, tapeType, nil, &ac, false)
	if err != nil {
		t.Fatalf("ResolveTypeExpr(tape): %v", err)
	}
	tapeFields := make([]Value, len(tapeSh.SlotShapes))
	for i, sl := range tapeSh.SlotShapes {
		switch sl.Kind {
		case KindBool:
			tapeFields[i] = BoolVal(true) // `d = 0.0` was true!
		case KindFloat64:
			// Populate `n = 1.2` for the first float slot and `d = 0.0` for any divisor slot!
			// Wait: even better, set ALL saved float slots to `0.0` so ANY unguarded division `/ bVal` traps/NaNs!
			tapeFields[i] = Float64Val(0.0)
		default:
			tapeFields[i] = FloatVal(0.0)
		}
	}
	tapeVal, err := ShapeVal(tapeSh, tapeFields)
	if err != nil {
		t.Fatalf("ShapeVal(tape): %v", err)
	}

	vmBwd := NewVM(augSplit)
	gotGrad0, err := vmBwd.EvalKernel(bwdKD, []Value{tapeVal, Float64Val(1.0)})
	if err != nil {
		t.Fatalf("VM guarded BwdKernel trapped at d = 0.0: %v\n%s", err, ast.FormatKernelDecl(bwdKD))
	}
	if gotGrad0.Fields[0].AsF64() != 0.0 || gotGrad0.Fields[1].AsF64() != 0.0 {
		t.Fatalf("VM guarded BwdKernel at d = 0.0 returned %s, want {0, 0}", gotGrad0.String())
	}
	// Verify the unselected arm's `cos` (28.0 W_dyn) and `/` (28.0 W_dyn) were SKIPPED at runtime!
	if vmBwd.DynamicOpCost() >= 28.0 {
		t.Fatalf("expected unselected arm's f64 SFU/div (>= 28 W_dyn) to be skipped, got W_dyn = %v", vmBwd.DynamicOpCost())
	}

	acOut := 0
	gradOutSh, err := ResolveTypeExpr(augSplit, bwdKD.ReturnType, nil, &acOut, false)
	if err != nil {
		t.Fatalf("ResolveTypeExpr(gradOut): %v", err)
	}
	if HasCCompiler() {
		cGot, err := EvalCompiledCKernel(augSplit, bwdKD, []Value{tapeVal, Float64Val(1.0)}, gradOutSh)
		if err != nil {
			t.Fatalf("C99 guarded BwdKernel trapped at d = 0.0: %v", err)
		}
		if !ValuesApproxEqual(cGot, gotGrad0, 1e-12, 1e-12) {
			t.Fatalf("C99 guarded BwdKernel = %s, want %s", cGot.String(), gotGrad0.String())
		}
		ceGot, err := EvalCompiledCEmuKernel(augSplit, bwdKD, []Value{tapeVal, Float64Val(1.0)}, gradOutSh)
		if err != nil {
			t.Fatalf("c-emu guarded BwdKernel trapped at d = 0.0: %v", err)
		}
		if !ValuesApproxEqual(ceGot, gotGrad0, 1e-12, 1e-12) {
			t.Fatalf("c-emu guarded BwdKernel = %s, want %s", ceGot.String(), gotGrad0.String())
		}
	}
	if HasMetalDevice() {
		mGot, err := EvalCompiledMetalKernel(augSplit, bwdKD, []Value{tapeVal, Float64Val(1.0)}, gradOutSh)
		if err != nil {
			t.Fatalf("Metal guarded BwdKernel failed at d = 0.0: %v", err)
		}
		if !ValuesApproxEqual(mGot, gotGrad0, 1e-12, 1e-12) {
			t.Fatalf("Metal guarded BwdKernel produced NaN or mismatch at d = 0.0: got %s, want %s", mGot.String(), gotGrad0.String())
		}
	}

	// Also verify combined `vjp:` on `safeSincVjpTarget:by:` at BOTH `d = 0.0` (returns {0, 0}) and `d = 2.0, n = 0.7` across all backends!
	gComb, err := DifferentiateTarget(cGuard, "safeSincVjpTarget:by:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget(safeSincVjpTarget:by:): %v", err)
	}
	augComb := cGuard.Clone()
	augComb.Shapes = append(augComb.Shapes, gComb.GradShapeDecl)
	augComb.Kernels = append(augComb.Kernels, *gComb.VJPKernel)
	if err := augComb.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG(augComb): %v", err)
	}
	wantDN := math.Cos(0.7) / 2.0
	wantDD := -math.Sin(0.7) / 4.0
	vjpProbs := []LamProblem{
		{
			ID: gComb.VJPKernel.Selector,
			Tests: []LamTestCase{
				{In: []any{1.2, 0.0, 1.0}, Out: map[string]any{"dN": 0.0, "dD": 0.0}},
				{In: []any{0.7, 2.0, 1.0}, Out: map[string]any{"dN": wantDN, "dD": wantDD}},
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
	if _, err := VerifyLamCorpus(augComb, vjpProbs, false, mode); err != nil {
		t.Fatalf("VerifyLamCorpus(%s) on safeSincVjpTarget:vjp:: %v", mode, err)
	}
}

func TestPR4ReviewFixes(t *testing.T) {
	InitLamPrimitives()
	mode := "vm"
	if HasCCompiler() {
		mode = "both"
	}

	// 1. PR #4 Finding #1: constants or Known folds containing residual loops (`> 4096 iota`) never leak unbound `pe_*` temps.
	cResidual, err := ast.ParseCorpus(`
Stats := (5000 iota) inject: { 0.0. 0.0 } into: [ :acc :j |
    | a b |
    { a. b } := acc.
    { a + (j * 0.001). b + 1.0 }
].

kernel dk: f32 x -> f32 [
    | tb sA sB |
    tb := (4 iota) collect: [ :i |
        | t |
        t := (5000 iota) inject: 0.0 into: [ :a :j | a + (j * i * 0.001) ].
        t * 0.001
    ].
    { sA. sB } := Stats.
    x + (tb at: 2) + (sA * 0.001) + (sB * 0.001)
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cResidual): %v", err)
	}
	// sum_{j=0}^{4999} j = 5000*4999/2 = 12,497,500 -> *0.001 = 12497.5; for i=2: t=24995.0 -> *0.001 = 24.995; sA*0.001 = 12.4975; sB*0.001 = 5.0
	wantDK := 1.5 + 24.995 + 12.4975 + 5.0
	probsResidual := []LamProblem{{
		ID:  "dk:",
		Tol: 1e-3,
		G3Budget: "5000-step f32 sequential accumulation rounding vs 64-bit C99",
		Tests: []LamTestCase{{In: []any{1.5}, Out: wantDK}},
	}}
	if _, err := VerifyLamCorpus(cResidual, probsResidual, false, mode); err != nil {
		t.Fatalf("Finding #1 residual loop inside Known fold/const failed: %v", err)
	}

	// 2. PR #4 Finding #2: `lam grad` factors out-of-range folded constants into in-range literals without routing `f64` through `f32`.
	srcOutRange := `
module OutRangeAD

kernel tiny: f32 x -> f32 [
    x * (1.0e-20 * 1.0e-20)
]

kernel huge64: f64 x -> f64 [
    x * ((1.0e30 f64) * (1.0e30 f64))
]
`
	cOutRange, err := ast.ParseCorpus(srcOutRange)
	if err != nil {
		t.Fatalf("ParseCorpus(cOutRange): %v", err)
	}
	grTiny, err := DifferentiateTarget(cOutRange, "kernel.tiny:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("DifferentiateTarget(tiny:): %v", err)
	}
	grHuge, err := DifferentiateTarget(cOutRange, "kernel.huge64:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("DifferentiateTarget(huge64:): %v", err)
	}
	hugeDecls := grHuge.FormatDecls(true)
	if strings.Contains(hugeDecls, " f32") {
		t.Fatalf("Finding #2 huge64 AD declarations must never route f64 constant through f32:\n%s", hugeDecls)
	}
	cOutAug, err := ast.ParseCorpus(srcOutRange + "\n" + grTiny.FormatDecls(true) + "\n" + hugeDecls)
	if err != nil {
		t.Fatalf("Finding #2 generated AD source failed ParseCorpus: %v\ntiny:\n%s\nhuge:\n%s", err, grTiny.FormatDecls(true), hugeDecls)
	}
	vmTiny, err := NewVM(cOutAug).EvalKernel(cOutAug.KernelMap()["tiny:vjp:"], []Value{FloatVal(2.0), FloatVal(1.0)})
	if err != nil || math.Abs(vmTiny.Fields[0].AsF64()-1.0e-40) > 1e-46 {
		t.Fatalf("Finding #2 tiny:vjp: got %v (err=%v), want 1e-40", vmTiny, err)
	}
	vmHuge, err := NewVM(cOutAug).EvalKernel(cOutAug.KernelMap()["huge64:vjp:"], []Value{Float64Val(2.0), Float64Val(1.0)})
	if err != nil || math.IsInf(vmHuge.Fields[0].AsF64(), 0) || math.Abs(vmHuge.Fields[0].AsF64()-1.0e60)/1.0e60 > 1e-14 {
		t.Fatalf("Finding #2 huge64:vjp: got %v (err=%v), want 1e60", vmHuge, err)
	}
	if HasCCompiler() {
		cHugeVal, err := EvalCompiledCKernel(cOutAug, cOutAug.KernelMap()["huge64:vjp:"], []Value{Float64Val(2.0), Float64Val(1.0)}, grHuge.GradShape)
		if err != nil || math.Abs(cHugeVal.Fields[0].AsF64()-1.0e60)/1.0e60 > 1e-14 {
			t.Fatalf("Finding #2 C huge64:vjp: got %v (err=%v), want 1e60", cHugeVal, err)
		}
	}

	// 3. PR #4 Finding #3: `lam grad` preserves compact `collect:` / `rotate:` expressions instead of O(N^2) select chains.
	srcLut := `
module CompactLutAD

Tbl64 := (64 iota) collect: [ :i | (i * 0.125) sin ].

kernel lut3: f32 x idx: i32 q -> f32 [
    | w |
    w := (3000 iota) collect: [ :i | (i * 0.001) cos ].
    x * (w at: q) + (x * ((Tbl64 rotate: 1) at: (q % 64)))
]
`
	cLut, err := ast.ParseCorpus(srcLut)
	if err != nil {
		t.Fatalf("ParseCorpus(cLut): %v", err)
	}
	grLut, err := DifferentiateTarget(cLut, "kernel.lut3:idx:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget(lut3:idx:): %v", err)
	}
	lutDecls := grLut.FormatDecls(false)
	if len(lutDecls) > 1500 || strings.Contains(lutDecls, "select:") {
		t.Fatalf("Finding #3 expected compact lut3 VJP (< 1500 B, 0 select chain), got %d bytes:\n%s", len(lutDecls), lutDecls)
	}
	cLutAug, err := ast.ParseCorpus(srcLut + "\n" + lutDecls)
	if err != nil {
		t.Fatalf("Finding #3 ParseCorpus(cLutAug): %v", err)
	}
	wantDLutX := math.Cos(10.0*0.001) + math.Sin(11.0*0.125)
	probsLut := []LamProblem{{
		ID: "lut3:idx:vjp:",
		Tests: []LamTestCase{{
			In:  []any{3.0, map[string]any{"int": 10.0}, 1.0},
			Out: map[string]any{"dX": wantDLutX, "dQ": nil},
		}},
	}}
	if _, err := VerifyLamCorpus(cLutAug, probsLut, false, mode); err != nil {
		t.Fatalf("Finding #3 lut3:idx:vjp: parity failed: %v", err)
	}

	// 4. PR #4 Finding #4: huge all-constant nested folds (`4000 x 2000`) fall back to residual loops in milliseconds.
	cHeavy, err := ast.ParseCorpus(`
kernel heavy: f32 x -> f32 [
    | t |
    t := (4000 iota) inject: 0.0 into: [ :a :i |
        (2000 iota) inject: a into: [ :b :j | b + (i * j * 0.000001) ]
    ].
    x + t
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cHeavy): %v", err)
	}
	kdHeavy := cHeavy.KernelMap()["heavy:"]
	for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
		ck, err := CompileKernel(cHeavy, kdHeavy, []Shape{ScalarShape(KindFloat)}, ScalarShape(KindFloat), tgt)
		if err != nil {
			t.Fatalf("Finding #4 CompileKernel(%v) failed on heavy:: %v", tgt, err)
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

	// 1. Nested Known 2D table & Known `inject:into:` returning an array indexed dynamically differentiate cleanly without unbound `pe_arr_N`.
	const srcNestedGrad = `
module NestedGrad

kernel matRowIdx: f32 x idx: i32 q -> f32 [
    | tbl row |
    tbl := (4 iota) collect: [ :i | (3 iota) collect: [ :j | ((i * 3) + j) * 0.5 ] ].
    row := tbl at: 2.
    (row at: q) * x
]

kernel foldArrIdx: f32 x idx: i32 q -> f32 [
    | arr |
    arr := (3 iota) inject: ((5 iota) collect: [ :j | j * 0.25 ]) into: [ :acc :k |
        acc collect: [ :v | v + 1.0 ]
    ].
    (arr at: q) * x
]
`
	cNG, err := ast.ParseCorpus(srcNestedGrad)
	if err != nil {
		t.Fatalf("ParseCorpus(cNG): %v", err)
	}
	gr1, err := DifferentiateTarget(cNG, "kernel.matRowIdx:idx:", GradOptions{})
	if err != nil {
		t.Fatalf("Finding #1 DifferentiateTarget(matRowIdx:idx:) failed: %v", err)
	}
	gr2, err := DifferentiateTarget(cNG, "kernel.foldArrIdx:idx:", GradOptions{})
	if err != nil {
		t.Fatalf("Finding #1 DifferentiateTarget(foldArrIdx:idx:) failed: %v", err)
	}
	cNGAug, err := ast.ParseCorpus(srcNestedGrad + "\n" + gr1.FormatDecls(false) + "\n" + gr2.FormatDecls(false))
	if err != nil {
		t.Fatalf("Finding #1 ParseCorpus(cNGAug) failed: %v", err)
	}
	// row = tbl[2] = [3.0, 3.5, 4.0], at q=1 -> 3.5; foldArr[2] = 2*0.25 + 3 = 3.5
	probsNG := []LamProblem{
		{
			ID: "matRowIdx:idx:vjp:",
			Tests: []LamTestCase{{
				In:  []any{2.0, map[string]any{"int": 1.0}, 1.0},
				Out: map[string]any{"dX": 3.5, "dQ": nil},
			}},
		},
		{
			ID: "foldArrIdx:idx:vjp:",
			Tests: []LamTestCase{{
				In:  []any{2.0, map[string]any{"int": 2.0}, 1.0},
				Out: map[string]any{"dX": 3.5, "dQ": nil},
			}},
		},
	}
	if _, err := VerifyLamCorpus(cNGAug, probsNG, false, mode); err != nil {
		t.Fatalf("Finding #1 VerifyLamCorpus failed: %v", err)
	}

	// 2. `N iota` with `N > 25,000,000` compiles lazily without hitting PE step limit.
	cHugeIota, err := ast.ParseCorpus(`
kernel hugeIota: f32 x -> f32 [
    (30000000 iota) inject: x into: [ :a :i | a + i ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cHugeIota): %v", err)
	}
	for _, tgt := range []Target{TargetC, TargetMetal} {
		if _, err := CompileKernel(cHugeIota, cHugeIota.KernelMap()["hugeIota:"], []Shape{ScalarShape(KindFloat)}, ScalarShape(KindFloat), tgt); err != nil {
			t.Fatalf("Finding #2 CompileKernel(%v) failed on 30,000,000 iota: %v", tgt, err)
		}
	}

	// 3. VM supports runtime integer `self iota` and `q iota` via fallback when PE sees dynamic iota/slice bounds.
	cDynIota, err := ast.ParseCorpus(`
Int >> sumTo [
    (self iota) inject: 0 into: [ :a :i | a + i ]
]

kernel dynIotaSum: f64 x idx: i32 q -> f64 [
    (q iota) inject: x into: [ :a :i | a + (i f64) ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cDynIota): %v", err)
	}
	vmDyn := NewVM(cDynIota)
	mdSumTo, ok := cDynIota.LookupInstanceMethod("Int", "sumTo")
	if !ok {
		t.Fatalf("missing Int >> sumTo")
	}
	gotSumTo, err := vmDyn.EvalMethod(mdSumTo, []Value{IntVal(5)})
	if err != nil || gotSumTo.I32 != 10 {
		t.Fatalf("Finding #3 Int >> sumTo(5) = %v, err=%v; want 10", gotSumTo, err)
	}
	gotDynK, err := vmDyn.EvalKernel(cDynIota.KernelMap()["dynIotaSum:idx:"], []Value{Float64Val(12.5), IntVal(5)})
	if err != nil || math.Abs(gotDynK.AsF64()-22.5) > 1e-12 {
		t.Fatalf("Finding #3 dynIotaSum(12.5, 5) = %v, err=%v; want 22.5", gotDynK, err)
	}

	// 4. Foldable top-level constant array first touched during a FloatLit accumulator probe still hoists to `lam_ktbl_`.
	const srcProbeConst = `
module ProbeConst
T := (6 iota) collect: [ :i | ((i * 0.3) f64) sin ].
kernel sumT: f64 x -> f64 [
    (40 iota) inject: 0.0 into: [ :a :i | a + ((T at: (i % 6)) * x) ]
]
`
	cPC, err := ast.ParseCorpus(srcProbeConst)
	if err != nil {
		t.Fatalf("ParseCorpus(cPC): %v", err)
	}
	ckPC, err := CompileKernel(cPC, cPC.KernelMap()["sumT:"], []Shape{ScalarShape(KindFloat64)}, ScalarShape(KindFloat64), TargetCEmu)
	if err != nil || !strings.Contains(ckPC.Source, "lam_ktbl_") {
		t.Fatalf("Finding #4 expected hoisted lam_ktbl_ table in c-emu source, err=%v\n%s", err, ckPC.Source)
	}
	if HasCCompiler() {
		vmPC, err := NewVM(cPC).EvalKernel(cPC.KernelMap()["sumT:"], []Value{Float64Val(1.5)})
		if err != nil {
			t.Fatalf("Finding #4 VM sumT: %v", err)
		}
		emuPC, err := EvalCompiledCEmuKernel(cPC, cPC.KernelMap()["sumT:"], []Value{Float64Val(1.5)}, ScalarShape(KindFloat64))
		if err != nil || math.Abs(emuPC.AsF64()-vmPC.AsF64()) > 1e-11 {
			t.Fatalf("Finding #4 c-emu sumT = %v (err=%v), want %v", emuPC, err, vmPC)
		}
	}

	// 5. Reused VM does not grow `vm.Corpus.Consts`, `vm.Consts`, or `vm.ConstCache` across 50 repeated `EvalKernel` calls.
	cReuse, err := ast.ParseCorpus(`
kernel lutOnce: f32 x idx: i32 q -> f32 [
    | tbl |
    tbl := (5 iota) collect: [ :i | i * 0.5 ].
    (tbl at: q) + x
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cReuse): %v", err)
	}
	vmReuse := NewVM(cReuse)
	kdReuse := cReuse.KernelMap()["lutOnce:idx:"]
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
	cMultiRead, err := ast.ParseCorpus(`
kernel multiRead: f32 x idx: i32 q -> f32 [
    | t |
    t := (6 iota) collect: [ :i | (i * 0.37) sin ].
    ((t at: q) * x) + (t at: ((q + 1) % 6)) + (t at: ((q + 2) % 6))
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cMultiRead): %v", err)
	}
	mkMulti, err := CompileKernel(cMultiRead, cMultiRead.KernelMap()["multiRead:idx:"], []Shape{ScalarShape(KindFloat), ScalarShape(KindInt)}, ScalarShape(KindFloat), TargetMetal)
	if err != nil {
		t.Fatalf("Finding #6 CompileKernel(TargetMetal): %v", err)
	}
	if cnt := strings.Count(mkMulti.Source, "constant float lam_ktbl_"); cnt != 1 {
		t.Fatalf("Finding #6 expected exactly 1 hoisted Metal constant table, got %d:\n%s", cnt, mkMulti.Source)
	}

	// 7. Constant-index OOB `at:` inside a runtime `ifTrue:ifFalse:` arm preserves `at:` OOB error/clamping rather than `1.0 / 0.0`.
	cOOBBranch, err := ast.ParseCorpus(`
kernel oobBranch: f32 x idx: i32 q -> f32 [
    (q > 2) ifTrue: [ (((4 iota) collect: [ :i | i * 0.5 ]) at: 9) ] ifFalse: [ x ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cOOBBranch): %v", err)
	}
	_, vmOOBErr := NewVM(cOOBBranch).EvalKernel(cOOBBranch.KernelMap()["oobBranch:idx:"], []Value{FloatVal64(7.0), IntVal(3)})
	if vmOOBErr == nil || (!strings.Contains(vmOOBErr.Error(), "out of bounds") && !strings.Contains(vmOOBErr.Error(), "FAULT_OOB")) {
		t.Fatalf("Finding #7 expected VM out-of-bounds / FAULT_OOB error (not div-by-zero), got: %v", vmOOBErr)
	}
	mkOOB, err := CompileKernel(cOOBBranch, cOOBBranch.KernelMap()["oobBranch:idx:"], []Shape{ScalarShape(KindFloat), ScalarShape(KindInt)}, ScalarShape(KindFloat), TargetMetal)
	if err != nil {
		t.Fatalf("Finding #7 CompileKernel(TargetMetal): %v", err)
	}
	if !strings.Contains(mkOOB.Source, "lam_clamp_at") || strings.Contains(mkOOB.Source, "/ 0.0") {
		t.Fatalf("Finding #7 expected Metal MSL to clamp at: 9 rather than divide by zero:\n%s", mkOOB.Source)
	}
}

func TestPR4ThirdReviewFixes(t *testing.T) {
	InitLamPrimitives()

	// C.1: Residual SOACs (`collect:`, `with:collect:`, `inject:into:`, `scan:into:`) with a compile-time fault
	// inside a discarded `Known(bool)` `ifTrue:ifFalse:` arm are discarded without `CompileTimeFaultError`,
	// whereas a live residual SOAC still fails with `*CompileTimeFaultError`.
	cDiscardedSOACs, err := ast.ParseCorpus(`
kernel deadSOACs: f32[4] xs other: f32[4] ys -> f32[4] [
    | a b s sc |
    a := false ifTrue: [ xs collect: [ :x | x + (1.0 / 0.0) ] ] ifFalse: [ xs ].
    b := false ifTrue: [ a with: ys collect: [ :x :y | (x + y) / 0.0 ] ] ifFalse: [ a ].
    s := false
        ifTrue: [ ((64 iota) collect: [ :i | (i f32) ]) inject: 0.0 into: [ :acc :v | acc + (v / 0.0) ] ]
        ifFalse: [ 1.0 ].
    sc := false ifTrue: [ b scan: 0.0 into: [ :acc :v | acc + (v / 0.0) ] ] ifFalse: [ b ].
    sc collect: [ :v | v * s ]
]

kernel liveSOACFault: f32[4] xs -> f32[4] [
    xs collect: [ :x | x + (1.0 / 0.0) ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cDiscardedSOACs): %v", err)
	}
	in4, _ := ArrayVal([]Value{FloatVal64(1), FloatVal64(2), FloatVal64(3), FloatVal64(4)})
	gotDead, err := NewVM(cDiscardedSOACs).EvalKernel(cDiscardedSOACs.KernelMap()["deadSOACs:other:"], []Value{in4, in4})
	if err != nil {
		t.Fatalf("C.1 deadSOACs VM failed: %v", err)
	}
	if gotDead.Elems[2].AsF64() != 3.0 {
		t.Fatalf("C.1 deadSOACs[2] = %v, want 3.0", gotDead.Elems[2].AsF64())
	}
	if _, err := CompileKernel(cDiscardedSOACs, cDiscardedSOACs.KernelMap()["deadSOACs:other:"], []Shape{in4.Shape, in4.Shape}, in4.Shape, TargetMetal); err != nil {
		t.Fatalf("C.1 deadSOACs CompileKernel(TargetMetal) failed: %v", err)
	}
	var ctf *CompileTimeFaultError
	if _, err := CompileKernel(cDiscardedSOACs, cDiscardedSOACs.KernelMap()["liveSOACFault:"], []Shape{in4.Shape}, in4.Shape, TargetC); !errors.As(err, &ctf) || ctf.Fault != FaultDivZero {
		t.Fatalf("C.1 liveSOACFault expected CompileTimeFaultError(FaultDivZero), got: %v", err)
	}

	// C.2: `(4 iota) collect: [:i | x + (1.0 / 0.0)]` (`pePullView` / `materializePullIfNeeded`) triggers
	// `CompileTimeFaultError` when live, is discarded in `Known(false)` `ifTrue:ifFalse:`, and defers to runtime in dynamic `ifTrue:ifFalse:`.
	cPullFault, err := ast.ParseCorpus(`
kernel livePullFault: f32 x -> f32[4] [
    (4 iota) collect: [ :i | x + (1.0 / 0.0) ]
]

kernel deadPullFault: f32 x -> f32[4] [
    false
        ifTrue: [ (4 iota) collect: [ :i | x + (1.0 / 0.0) ] ]
        ifFalse: [ (4 iota) collect: [ :i | x + (i f32) ] ]
]

kernel dynPullFault: f32 x flag: i32 q -> f32[4] [
    (q > 0)
        ifTrue: [ (4 iota) collect: [ :i | x + (1.0 / 0.0) ] ]
        ifFalse: [ (4 iota) collect: [ :i | x + (i f32) ] ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cPullFault): %v", err)
	}
	ctf = nil
	if _, err := NewVM(cPullFault).EvalKernel(cPullFault.KernelMap()["livePullFault:"], []Value{FloatVal64(2.0)}); !errors.As(err, &ctf) || ctf.Fault != FaultDivZero {
		t.Fatalf("C.2 livePullFault VM expected CompileTimeFaultError(FaultDivZero), got: %v", err)
	}
	ctf = nil
	if _, err := CompileKernel(cPullFault, cPullFault.KernelMap()["livePullFault:"], []Shape{ScalarShape(KindFloat)}, in4.Shape, TargetMetal); !errors.As(err, &ctf) || ctf.Fault != FaultDivZero {
		t.Fatalf("C.2 livePullFault Metal expected CompileTimeFaultError(FaultDivZero), got: %v", err)
	}
	if _, err := NewVM(cPullFault).EvalKernel(cPullFault.KernelMap()["deadPullFault:"], []Value{FloatVal64(2.0)}); err != nil {
		t.Fatalf("C.2 deadPullFault VM unexpected error: %v", err)
	}
	gotDynSafe, err := NewVM(cPullFault).EvalKernel(cPullFault.KernelMap()["dynPullFault:flag:"], []Value{FloatVal64(2.0), IntVal(0)})
	if err != nil || gotDynSafe.Elems[3].AsF64() != 5.0 {
		t.Fatalf("C.2 dynPullFault(flag=0) = (%v, %v), want 5.0", gotDynSafe, err)
	}

	// C.3: `runGuardedStmtBwd` must NOT wrap array-valued adjoints in `guard ifTrue: [...] ifFalse: [zeros]`,
	// avoiding `phiarr` per-thread stack buffers on `TargetMetal` even at `N = 4096`.
	const srcLargeGuarded = `
module LargeGuarded
kernel sumIfPos: f32[N] xs flag: f32 f -> f32 [
    | s |
    s := xs inject: 0.0 into: [ :acc :x | acc + (x * x) ].
    (f > 0.0) select: s else: 0.0
]
`
	cLG, err := ast.ParseCorpus(srcLargeGuarded)
	if err != nil {
		t.Fatalf("ParseCorpus(srcLargeGuarded): %v", err)
	}
	grLG, err := DifferentiateTarget(cLG, "kernel.sumIfPos:flag:", GradOptions{})
	if err != nil {
		t.Fatalf("C.3 DifferentiateTarget(sumIfPos:flag:) failed: %v", err)
	}
	cLGAug, err := ast.ParseCorpus(srcLargeGuarded + "\n" + grLG.FormatDecls(false))
	if err != nil {
		t.Fatalf("C.3 ParseCorpus(augmented): %v", err)
	}
	vjpKD := cLGAug.KernelMap()["sumIfPos:flag:vjp:"]
	arr4096 := ArrayShape(4096, ScalarShape(KindFloat))
	gradSh4096, err := ConstructNominalShape(cLGAug.ShapeMap(), cLGAug.ShapeMap()["LargeGuarded_Kernel_sumIfPos_flag_2Grad"], []Shape{
		arr4096,
		ScalarShape(KindFloat),
	})
	if err != nil {
		t.Fatalf("C.3 ConstructNominalShape(4096): %v", err)
	}
	mkLG, err := CompileKernel(cLGAug, vjpKD, []Shape{arr4096, ScalarShape(KindFloat), ScalarShape(KindFloat)}, gradSh4096, TargetMetal)
	if err != nil {
		t.Fatalf("C.3 CompileKernel(TargetMetal, N=4096) failed: %v", err)
	}
	if strings.Contains(mkLG.Source, "phiarr") {
		t.Fatalf("C.3 expected zero phiarr stack buffers in N=4096 VJP Metal source:\n%s", mkLG.Source)
	}
	probsLG := []LamProblem{
		{
			ID: "sumIfPos:flag:",
			Tests: []LamTestCase{
				{In: []any{[]any{1.0, 2.0, 3.0, 4.0}, 1.0}, Out: 30.0},
				{In: []any{[]any{1.0, 2.0, 3.0, 4.0}, -1.0}, Out: 0.0},
			},
		},
		{
			ID: "sumIfPos:flag:vjp:",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{1.0, 2.0, 3.0, 4.0}, 1.0, 1.0},
					Out: map[string]any{"dXs": []any{2.0, 4.0, 6.0, 8.0}, "dF": 0.0},
				},
				{
					In:  []any{[]any{1.0, 2.0, 3.0, 4.0}, -1.0, 1.0},
					Out: map[string]any{"dXs": []any{0.0, 0.0, 0.0, 0.0}, "dF": 0.0},
				},
			},
		},
	}
	if _, err := VerifyLamCorpus(cLGAug, probsLG, true, "c"); err != nil {
		t.Fatalf("C.3 VerifyLamCorpus(sumIfPos:flag:vjp:) failed: %v", err)
	}

	// C.4: `canonicalTableDedupKey` distinguishes 64-bit `KindFloat` tables that collide in `float32`.
	cDedup64, err := ast.ParseCorpus(`
kernel twoTables64: i32 i -> f32 [
    | t1 t2 |
    t1 := (2 iota) collect: [ :k | 1.0 + ((k f32) * 0.0) ].
    t2 := (2 iota) collect: [ :k | 1.0000000000000002 + ((k f32) * 0.0) ].
    (t2 at: i) - (t1 at: i)
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cDedup64): %v", err)
	}
	gotDiff, err := NewVM(cDedup64).EvalKernel(cDedup64.KernelMap()["twoTables64:"], []Value{IntVal(0)})
	if err != nil {
		t.Fatalf("C.4 EvalKernel(twoTables64:) failed: %v", err)
	}
	if gotDiff.AsF64() == 0.0 {
		t.Fatalf("C.4 expected non-zero 64-bit difference (~2.22e-16), got 0.0 (distinct 64-bit tables were deduped together!)")
	}

	// C.5: `Tbl f64` on a Known array in `lam grad` (`HoistInlineConstArrays: false`) emits `(Tbl) f64` in O(1) AST size,
	// not an O(N^2) `select:else:` chain.
	const srcTblCast = `
module TblCastGrad
Tbl64 := (64 iota) collect: [ :i | ((i + 1) f32) * 0.25 ].
kernel dotTbl64: f64[64] xs -> f64 [
    ((Tbl64 f64) with: xs collect: [ :w :x | w * x ]) inject: (0.0 f64) into: [ :a :b | a + b ]
]
`
	cTC, err := ast.ParseCorpus(srcTblCast)
	if err != nil {
		t.Fatalf("ParseCorpus(srcTblCast): %v", err)
	}
	peTC, err := PartialEvalBody(cTC, cTC.KernelMap()["dotTbl64:"].Body, false, Shape{}, []string{"xs"}, []Shape{ArrayShape(64, ScalarShape(KindFloat64))}, PEOptions{
		HoistInlineConstArrays: false,
	})
	if err != nil {
		t.Fatalf("C.5 PartialEvalBody(dotTbl64:, HoistInlineConstArrays=false) failed: %v", err)
	}
	if len(peTC.Body.Assigns) > 4 {
		t.Fatalf("C.5 expected O(1) residual statements for 'Tbl64 f64', got %d assigns", len(peTC.Body.Assigns))
	}
	grTC, err := DifferentiateTarget(cTC, "kernel.dotTbl64:", GradOptions{})
	if err != nil {
		t.Fatalf("C.5 DifferentiateTarget(dotTbl64:) failed: %v", err)
	}
	genTCSrc := grTC.FormatDecls(false)
	if strings.Contains(genTCSrc, "select:") {
		t.Fatalf("C.5 expected O(1) cast without select:else: chain in generated VJP, got:\n%s", genTCSrc)
	}
	if !strings.Contains(genTCSrc, " f64.") {
		t.Fatalf("C.5 expected 'f64' cast in generated VJP, got:\n%s", genTCSrc)
	}

	// C.6: Multi-read `pePullView` passed as block argument, module method argument, instance method `self`,
	// or tuple-destructured binding is materialized once rather than recomputed on every read.
	cPullMulti, err := ast.ParseCorpus(`
module PullMulti

shape PullBox {
    f32[4] arr
}

PullBox >> sumFirstTwo [
    ((self arr) at: 0) + ((self arr) at: 1)
]

sumFirstTwoMod: a [
    (a at: 0) + (a at: 1)
]

kernel blockArgPull: f32 x -> f32 [
    [ :a | ((a rotate: 1) at: 0) + ((a rotate: 2) at: 0) ] value: ((4 iota) collect: [ :i | x * ((i + 1) f32) ])
]

kernel modArgPull: f32 x -> f32 [
    PullMulti sumFirstTwoMod: ((4 iota) collect: [ :i | (x sin) + (i f32) ])
]

kernel selfPull: f32 x -> f32 [
    (PullBox arr: ((4 iota) collect: [ :i | (x sin) + (i f32) ])) sumFirstTwo
]

kernel tuplePatPull: f32 x -> f32 [
    | a b |
    { a. b } := { ((4 iota) collect: [ :i | (x sin) + (i f32) ]). 1.0 }.
    ((a rotate: 1) at: 0) + ((a rotate: 2) at: 0) + b
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cPullMulti): %v", err)
	}
	for _, tc := range []struct {
		sel     string
		maxCost float64
	}{
		{"blockArgPull:", 12.0}, // 4*(i+1 + mul) = 8.0 + 2 at: (3.0) + 1 add (1.0) = 12.0 (would be 20.0 if pull recomputed!)
		{"modArgPull:", 24.0},  // 4*(sin 4.0 + add 1.0) = 20.0 + 2 at: (3.0) + 1 add (1.0) = 24.0 (would be 44.0 if recomputed!)
		{"selfPull:", 24.0},
		{"tuplePatPull:", 25.0},
	} {
		vmPM := NewVM(cPullMulti)
		if _, err := vmPM.EvalKernel(cPullMulti.KernelMap()[tc.sel], []Value{FloatVal64(0.5)}); err != nil {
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
	// 1. Regression check: runtime `ifTrue:ifFalse:` whose arm is an all-faulting Known `collect:` (`dyn4:`, `dyn40:`, `dyn4Sqrt:`)
	//    preserves its `f32[N]` array shape instead of collapsing to a zero-value `i32` expression.
	cDyn, err := ast.ParseCorpus(`
module DynFaultCollect

kernel dyn4: f32 x idx: i32 q -> f32[4] [
    (q > 0)
        ifTrue: [ (4 iota) collect: [ :i | 1.0 / 0.0 ] ]
        ifFalse: [ (4 iota) collect: [ :i | x + (i f32) ] ]
]

kernel dyn40: f32 x idx: i32 q -> f32[40] [
    (q > 0)
        ifTrue: [ (40 iota) collect: [ :i | 1.0 / 0.0 ] ]
        ifFalse: [ (40 iota) collect: [ :i | x + (i f32) ] ]
]

kernel dyn4Sqrt: f32 x idx: i32 q -> f32[4] [
    (q > 0)
        ifTrue: [ (4 iota) collect: [ :i | -4.0 sqrt ] ]
        ifFalse: [ (4 iota) collect: [ :i | x + (i f32) ] ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cDyn): %v", err)
	}
	want40 := make([]any, 40)
	for i := 0; i < 40; i++ {
		want40[i] = 10.0 + float64(i)
	}
	probsDynSafe := []LamProblem{
		{ID: "dyn4:idx:", Tests: []LamTestCase{{In: []any{10.0, 0.0}, Out: []any{10.0, 11.0, 12.0, 13.0}}}},
		{ID: "dyn40:idx:", Tests: []LamTestCase{{In: []any{10.0, 0.0}, Out: want40}}},
		{ID: "dyn4Sqrt:idx:", Tests: []LamTestCase{{In: []any{10.0, 0.0}, Out: []any{10.0, 11.0, 12.0, 13.0}}}},
	}
	if _, err := VerifyLamCorpus(cDyn, probsDynSafe, true, "vm"); err != nil {
		t.Fatalf("dyn4/dyn40/dyn4Sqrt safe arm VM failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cDyn, probsDynSafe, true, "both"); err != nil {
			t.Fatalf("dyn4/dyn40/dyn4Sqrt safe arm both failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cDyn, probsDynSafe, true, "c-emu"); err != nil {
			t.Fatalf("dyn4/dyn40/dyn4Sqrt safe arm c-emu failed: %v", err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cDyn, probsDynSafe, true, "all"); err != nil {
			t.Fatalf("dyn4/dyn40/dyn4Sqrt safe arm all (live Metal) failed: %v", err)
		}
		// Taken faulting arm on Metal: `1.0 / 0.0` -> `+Inf`, `-4.0 sqrt` -> `0.0`.
		mtl4, err := EvalCompiledMetalKernel(cDyn, cDyn.KernelMap()["dyn4:idx:"], []Value{FloatVal64(10.0), IntVal(1)}, ArrayShape(4, ScalarShape(KindFloat)))
		if err != nil || len(mtl4.Elems) != 4 || !math.IsInf(mtl4.Elems[0].AsF64(), 1) {
			t.Fatalf("expected Metal dyn4 taken arm -> [+Inf x 4], got val=%v err=%v", mtl4, err)
		}
		mtlSq, err := EvalCompiledMetalKernel(cDyn, cDyn.KernelMap()["dyn4Sqrt:idx:"], []Value{FloatVal64(10.0), IntVal(1)}, ArrayShape(4, ScalarShape(KindFloat)))
		if err != nil || len(mtlSq.Elems) != 4 || mtlSq.Elems[0].AsF64() != 0.0 {
			t.Fatalf("expected Metal dyn4Sqrt taken arm -> [0.0 x 4], got val=%v err=%v", mtlSq, err)
		}
	}
	for _, sel := range []string{"dyn4:idx:", "dyn40:idx:", "dyn4Sqrt:idx:"} {
		kd := cDyn.KernelMap()[sel]
		if _, err := NewVM(cDyn).EvalKernel(kd, []Value{FloatVal64(10.0), IntVal(1)}); err == nil {
			t.Fatalf("expected VM trap on taken faulting arm of %s", sel)
		}
	}

	// 2. Constant-index out-of-bounds `at:` in a runtime arm feeding another op (`(G at: 9) + x` and `((G at: 9) negated) + x`):
	//    VM reports exact `index 9 out of bounds [0, 4)`, C/c-emu trap, and Metal clamps `G[9]` -> `G[3] = 2.0` (`2.0 + 7.0 = 9.0` and `-2.0 + 7.0 = 5.0`).
	cOOB, err := ast.ParseCorpus(`
module LazyOOBOp

G := (4 iota) collect: [ :i | (i + 1) * 0.5 ].

kernel f: f32 x idx: i32 q -> f32 [
    (q > 2) ifTrue: [ (G at: 9) + x ] ifFalse: [ x ]
]

kernel fNeg: f32 x idx: i32 q -> f32 [
    (q > 2) ifTrue: [ ((G at: 9) negated) + x ] ifFalse: [ x ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cOOB): %v", err)
	}
	probsOOBSafe := []LamProblem{
		{ID: "f:idx:", Tests: []LamTestCase{{In: []any{7.0, 1.0}, Out: 7.0}}},
		{ID: "fNeg:idx:", Tests: []LamTestCase{{In: []any{7.0, 1.0}, Out: 7.0}}},
	}
	if _, err := VerifyLamCorpus(cOOB, probsOOBSafe, true, "vm"); err != nil {
		t.Fatalf("LazyOOBOp untaken arm VM failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cOOB, probsOOBSafe, true, "both"); err != nil {
			t.Fatalf("LazyOOBOp untaken arm both failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cOOB, probsOOBSafe, true, "c-emu"); err != nil {
			t.Fatalf("LazyOOBOp untaken arm c-emu failed: %v", err)
		}
	}
	for _, tc := range []struct {
		sel     string
		wantMtl float64
	}{
		{"f:idx:", 9.0},
		{"fNeg:idx:", 5.0},
	} {
		kd := cOOB.KernelMap()[tc.sel]
		_, vmErr := NewVM(cOOB).EvalKernel(kd, []Value{FloatVal64(7.0), IntVal(3)})
		if vmErr == nil || !strings.Contains(vmErr.Error(), "index 9 out of bounds [0, 4)") {
			t.Fatalf("%s expected VM error 'index 9 out of bounds [0, 4)', got: %v", tc.sel, vmErr)
		}
		if HasCCompiler() {
			if _, cErr := EvalCompiledCKernel(cOOB, kd, []Value{FloatVal64(7.0), IntVal(3)}, ScalarShape(KindFloat)); cErr == nil {
				t.Fatalf("%s expected TargetC trap on taken OOB arm", tc.sel)
			}
			if _, ceErr := EvalCompiledCEmuKernel(cOOB, kd, []Value{FloatVal64(7.0), IntVal(3)}, ScalarShape(KindFloat)); ceErr == nil {
				t.Fatalf("%s expected TargetCEmu trap on taken OOB arm", tc.sel)
			}
		}
		if HasMetalDevice() {
			gotMtl, mErr := EvalCompiledMetalKernel(cOOB, kd, []Value{FloatVal64(7.0), IntVal(3)}, ScalarShape(KindFloat))
			if mErr != nil || math.Abs(gotMtl.AsF64()-tc.wantMtl) > 1e-6 {
				t.Fatalf("%s expected live Metal clamped result %g, got val=%v err=%v", tc.sel, tc.wantMtl, gotMtl, mErr)
			}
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

	// 1. Tuple- and shape-valued results of faulting-condition branches (`j8:`, `select:else:`, and `h6:idx:vjp:` under `lam grad`)
	//    preserve the original fault (`%: modulo by zero`, `/: integer division by zero`) rather than falling back to float div-by-zero.
	cJ8, err := ast.ParseCorpus(`
module J8Mod
shape Pair2 { f32 a. f32 b }
kernel j8: f32 x idx: i32 q -> { f32. f32 } [
    (q > 0) ifTrue: [ ((1 % 0) > q) ifTrue: [ { x. 3.0 } ] ifFalse: [ { x. 4.0 } ] ] ifFalse: [ { x. 1.0 } ]
]
kernel j8Sel: f32 x idx: i32 q -> Pair2 [
    (q > 0) ifTrue: [ ((1 % 0) > q) select: (Pair2 a: x b: 3.0) else: (Pair2 a: x b: 4.0) ] ifFalse: [ Pair2 a: x b: 1.0 ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cJ8): %v", err)
	}
	if _, err := VerifyLamCorpus(cJ8, []LamProblem{
		{ID: "j8:idx:", Tests: []LamTestCase{{In: []any{7.0, 0.0}, Out: map[string]any{"pair": []any{7.0, 1.0}}}}},
		{ID: "j8Sel:idx:", Tests: []LamTestCase{{In: []any{7.0, 0.0}, Out: map[string]any{"a": 7.0, "b": 1.0}}}},
	}, true, allMode); err != nil {
		t.Fatalf("Inline #1 untaken j8/j8Sel failed: %v", err)
	}
	for _, sel := range []string{"j8:idx:", "j8Sel:idx:"} {
		kd := cJ8.KernelMap()[sel]
		_, vmErr := NewVM(cJ8).EvalKernel(kd, []Value{FloatVal64(7.0), IntVal(1)})
		if vmErr == nil || !strings.Contains(vmErr.Error(), "modulo by zero") {
			t.Fatalf("%s expected VM '%%: modulo by zero', got %v", sel, vmErr)
		}
		if HasCCompiler() {
			_, outSh, _ := SpecializeKernelDims(cJ8, kd, "")
			_, cErr := EvalCompiledCKernel(cJ8, kd, []Value{FloatVal64(7.0), IntVal(1)}, outSh)
			if cErr == nil || !strings.Contains(cErr.Error(), "modulo by zero") {
				t.Fatalf("%s expected TargetC '%%: modulo by zero', got %v", sel, cErr)
			}
		}
	}

	h6Path := filepath.Join(t.TempDir(), "h6.lam")
	if err := os.WriteFile(h6Path, []byte(`module Main
kernel h6: f32 x idx: i32 q -> f32 [
    (q > 0) ifTrue: [ ((1 / 0) > q) ifTrue: [ x * 3.0 ] ifFalse: [ x * 4.0 ] ] ifFalse: [ x * 2.0 ]
]
`), 0644); err != nil {
		t.Fatalf("WriteFile(h6Path): %v", err)
	}
	cH6Init, err := ast.LoadCorpusFileForGrad(h6Path, "kernel.h6:idx:", "")
	if err != nil {
		t.Fatalf("LoadCorpusFileForGrad(h6): %v", err)
	}
	resH6, err := DifferentiateTarget(cH6Init, "kernel.h6:idx:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget(h6): %v", err)
	}
	if _, err := WriteGradToFile(h6Path, resH6, false); err != nil {
		t.Fatalf("WriteGradToFile(h6): %v", err)
	}
	cH6, err := ast.LoadCorpusFile(h6Path)
	if err != nil {
		t.Fatalf("LoadCorpusFile(h6): %v", err)
	}
	kdH6Vjp := cH6.KernelMap()["h6:idx:vjp:"]
	_, vmH6Err := NewVM(cH6).EvalKernel(kdH6Vjp, []Value{FloatVal64(7.0), IntVal(1), FloatVal64(1.0)})
	if vmH6Err == nil || !strings.Contains(vmH6Err.Error(), "integer division by zero") {
		t.Fatalf("h6:idx:vjp: expected VM 'integer division by zero', got %v", vmH6Err)
	}
	if HasCCompiler() {
		_, outShH6, _ := SpecializeKernelDims(cH6, kdH6Vjp, "")
		_, cH6Err := EvalCompiledCKernel(cH6, kdH6Vjp, []Value{FloatVal64(7.0), IntVal(1), FloatVal64(1.0)}, outShH6)
		if cH6Err == nil || !strings.Contains(cH6Err.Error(), "integer division by zero") {
			t.Fatalf("h6:idx:vjp: expected TargetC 'integer division by zero', got %v", cH6Err)
		}
	}

	// 2. `length` of a faulting constant array in a taken arm (`k33:`) traps consistently on VM, C, and `c-emu`.
	cK33, err := ast.ParseCorpus(`
module K33Mod
kernel k33: f32 x idx: i32 q -> f32 [
    (q > 0) ifTrue: [ ((4 iota) collect: [ :i | 1.0 / (i f32) ]) length f32 ] ifFalse: [ x ]
]
kernel k33Fold: f32 x idx: i32 q -> f32 [
    (q > 0) ifTrue: [
        | arr |
        arr := (4 iota) collect: [ :i | 1.0 / (i f32) ].
        (arr rotate: 1) length f32
    ] ifFalse: [ x ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cK33): %v", err)
	}
	if _, err := VerifyLamCorpus(cK33, []LamProblem{
		{ID: "k33:idx:", Tests: []LamTestCase{{In: []any{7.0, 0.0}, Out: 7.0}}},
		{ID: "k33Fold:idx:", Tests: []LamTestCase{{In: []any{7.0, 0.0}, Out: 7.0}}},
	}, true, allMode); err != nil {
		t.Fatalf("Inline #2 untaken k33 failed: %v", err)
	}
	for _, sel := range []string{"k33:idx:", "k33Fold:idx:"} {
		kd := cK33.KernelMap()[sel]
		if _, err := NewVM(cK33).EvalKernel(kd, []Value{FloatVal64(7.0), IntVal(1)}); err == nil || !strings.Contains(err.Error(), "float division by zero") {
			t.Fatalf("%s expected VM 'float division by zero', got %v", sel, err)
		}
		if HasCCompiler() {
			if _, err := EvalCompiledCKernel(cK33, kd, []Value{FloatVal64(7.0), IntVal(1)}, ScalarShape(KindFloat)); err == nil || !strings.Contains(err.Error(), "float division by zero") {
				t.Fatalf("%s expected TargetC 'float division by zero', got %v", sel, err)
			}
			if _, err := EvalCompiledCEmuKernel(cK33, kd, []Value{FloatVal64(7.0), IntVal(1)}, ScalarShape(KindFloat)); err == nil || !strings.Contains(err.Error(), "float division by zero") {
				t.Fatalf("%s expected TargetCEmu 'float division by zero', got %v", sel, err)
			}
		}
	}

	// 3. `rotate:` or `shift3d:by:` with a runtime offset on a faulting constant array (`n14:`) compiles cleanly
	//    and succeeds when the arm is untaken, trapping at runtime only when taken.
	cN14, err := ast.ParseCorpus(`
module N14Mod
kernel n14: f32[4] xs idx: i32 q -> f32[4] [
    (q > 0) ifTrue: [ ((4 iota) collect: [ :i | 1.0 / (i f32) ]) rotate: q ] ifFalse: [ xs ]
]
kernel n14At: f32 x idx: i32 q -> f32 [
    (q > 0) ifTrue: [ (((4 iota) collect: [ :i | 1.0 / (i f32) ]) rotate: q) at: 0 ] ifFalse: [ x ]
]
kernel n14Shift3d: f32[8] xs idx: i32 q -> f32[8] [
    (q > 0) ifTrue: [ ((8 iota) collect: [ :i | 1.0 / (i f32) ]) shift3d: { 2. 2. 2 } by: { q. 0. 0 } ] ifFalse: [ xs ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cN14): %v", err)
	}
	if _, err := VerifyLamCorpus(cN14, []LamProblem{
		{ID: "n14:idx:", Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0, 3.0, 4.0}, 0.0}, Out: []any{1.0, 2.0, 3.0, 4.0}}}},
		{ID: "n14At:idx:", Tests: []LamTestCase{{In: []any{9.0, 0.0}, Out: 9.0}}},
		{ID: "n14Shift3d:idx:", Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}, 0.0}, Out: []any{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}}}},
	}, true, allMode); err != nil {
		t.Fatalf("Inline #3 untaken n14 failed: %v", err)
	}
	arr4, _ := ArrayVal([]Value{FloatVal64(1), FloatVal64(2), FloatVal64(3), FloatVal64(4)})
	kdN14 := cN14.KernelMap()["n14:idx:"]
	if _, err := NewVM(cN14).EvalKernel(kdN14, []Value{arr4, IntVal(1)}); err == nil || !strings.Contains(err.Error(), "float division by zero") {
		t.Fatalf("n14: taken arm expected VM 'float division by zero', got %v", err)
	}
	if HasCCompiler() {
		if _, err := EvalCompiledCKernel(cN14, kdN14, []Value{arr4, IntVal(1)}, ArrayShape(4, ScalarShape(KindFloat))); err == nil || !strings.Contains(err.Error(), "float division by zero") {
			t.Fatalf("n14: taken arm expected TargetC 'float division by zero', got %v", err)
		}
	}

	// 4. Folded float-literal arrays in `f64` kernels remain precision-polymorphic (`e1:`, `e2:`, `e4:`, `with:collect:`, `scan:into:`, and 64-element hoisted `0.1`).
	cE64, err := ast.ParseCorpus(`
module E64Mod
kernel e1: f64 x idx: i32 q -> f64[4] [ (4 iota) collect: [ :i | 2.0 ] ]
kernel e2: f64 x -> f64 [ ((4 iota) collect: [ :i | 2.0 ]) inject: x into: [ :s :e | s + e ] ]
kernel e2Big: f64 x -> f64 [ ((64 iota) collect: [ :i | 0.1 ]) inject: x into: [ :s :e | s + e ] ]
kernel e4: f64 x idx: i32 q -> f64[4] [
    (q > 0) ifTrue: [ (4 iota) collect: [ :i | 2.0 ] ] ifFalse: [ (4 iota) collect: [ :i | x ] ]
]
kernel eZip: f64[4] xs -> f64[4] [
    ((4 iota) with: (4 iota) collect: [ :i :j | 2.0 ]) with: xs collect: [ :a :b | a + b ]
]
kernel eScan: f64 x -> f64[4] [
    ((4 iota) collect: [ :i | 2.0 ]) scan: x into: [ :s :e | s + e ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cE64): %v", err)
	}
	if _, err := VerifyLamCorpus(cE64, []LamProblem{
		{ID: "e1:idx:", Tests: []LamTestCase{{In: []any{3.0, 1.0}, Out: []any{2.0, 2.0, 2.0, 2.0}}}},
		{ID: "e2:", Tests: []LamTestCase{{In: []any{1.5}, Out: 9.5}}},
		{ID: "e2Big:", Tests: []LamTestCase{{In: []any{1.0}, Out: 7.4}}},
		{ID: "e4:idx:", Tests: []LamTestCase{
			{In: []any{5.0, 1.0}, Out: []any{2.0, 2.0, 2.0, 2.0}},
			{In: []any{5.0, 0.0}, Out: []any{5.0, 5.0, 5.0, 5.0}},
		}},
		{ID: "eZip:", Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0, 3.0, 4.0}}, Out: []any{3.0, 4.0, 5.0, 6.0}}}},
		{ID: "eScan:", Tests: []LamTestCase{{In: []any{1.0}, Out: []any{3.0, 5.0, 7.0, 9.0}}}},
	}, true, allMode); err != nil {
		t.Fatalf("Inline #4 VerifyLamCorpus(cE64) failed: %v", err)
	}
}
