package lam

import (
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestLamVMAndCompilerParity(t *testing.T) {
	InitLamPrimitives()
	src := `
shape Point2 {
    Float x.
    Float y
}

Point2 >> cross: other [
    self x * other y - (self y * other x)
]

Array >> shoelaceArea [
    | shifted terms |
    shifted := self rotate: 1.
    terms := self with: shifted collect: [ :a :b | a cross: b ].
    (terms inject: 0.0 into: [ :acc :t | acc + t ]) * 0.5
]

kernel polyArea: Point2[N] pts -> f32 [
    pts shoelaceArea
]

kernel trapz: Point2[4] pts -> f32 [
    | left right terms |
    left := pts sliceFrom: 0 dropLast: 1.
    right := pts sliceFrom: 1 dropLast: 0.
    terms := left with: right collect: [ :a :b |
        (b x - a x) * 0.5 * (a y + b y)
    ].
    terms inject: 0.0 into: [ :acc :t | acc + t ]
]

kernel sqrtSolve: f32 target -> f32 [
    | finalBounds lo hi |
    finalBounds := 40 iota inject: { 0.0. target } into: [ :b :step |
        | a c mid |
        { a. c } := b.
        mid := (a + c) * 0.5.
        (mid * mid < target)
            ifTrue: [ { mid. c } ]
            ifFalse: [ { a. mid } ]
    ].
    { lo. hi } := finalBounds.
    (lo + hi) * 0.5
]
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}

	probs := []LamProblem{
		{
			ID: "polyArea:",
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{
							map[string]any{"x": -2.0, "y": 0.0},
							map[string]any{"x": 2.0, "y": 0.0},
							map[string]any{"x": 2.0, "y": 2.0},
							map[string]any{"x": -2.0, "y": 2.0},
						},
					},
					Out: 8.0,
				},
			},
		},
		{
			ID: "trapz:",
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{
							map[string]any{"x": 0.0, "y": 1.0},
							map[string]any{"x": 2.0, "y": 3.0},
							map[string]any{"x": 5.0, "y": 5.0},
							map[string]any{"x": 5.0, "y": 5.0},
						},
					},
					Out: 16.0,
				},
			},
		},
		{
			ID: "sqrtSolve:",
			Tests: []LamTestCase{
				{In: []any{9.0}, Out: 3.0},
				{In: []any{2.0}, Out: 1.4142135},
			},
		},
	}

	if _, err := VerifyLamCorpus(c, probs, true, "vm"); err != nil {
		t.Fatalf("VM verify failed: %v", err)
	}
	if _, err := VerifyLamCorpus(c, probs, true, "invalid_backend"); err == nil {
		t.Fatalf("expected error on invalid backend name")
	}
	if !HasCCompiler() {
		t.Skip("skipping compiled C parity check: no C compiler available")
	}
	if _, err := VerifyLamCorpus(c, probs, true, "both"); err != nil {
		t.Fatalf("Dual-backend (vm vs c) verify failed: %v", err)
	}
}

func TestLoopParallelStateUpdateAndShapes(t *testing.T) {
	InitLamPrimitives()
	src := `
shape PairBox {
    Float first.
    Float second
}

kernel w1: i32 x0 -> { i32. i32 } [
    4 iota inject: { x0. 0 } into: [ :st :i |
        | a b |
        { a. b } := st.
        { a + 1. a }
    ]
]

kernel wRot3: { i32. i32. i32 } init3 -> { i32. i32. i32 } [
    5 iota inject: init3 into: [ :st :i |
        | a b c |
        { a. b. c } := st.
        { b. c + 1. a }
    ]
]

kernel r1: f32[N] xs -> PairBox [
    | res s p |
    res := xs inject: { 0.0. 0.0 } into: [ :st :x |
        | sum prev |
        { sum. prev } := st.
        { sum + x. prev + sum }
    ].
    { s. p } := res.
    PairBox fromTuple: { s. p }
]

kernel rArr: f32[M] steps init: f32[N] arr0 -> f32[N] [
    steps inject: arr0 into: [ :acc :unused |
        acc rotate: -1
    ]
]

kernel g1: i32 start -> i32 [
    200000 iota inject: start into: [ :acc :i | acc + 1 ]
]
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}

	probs := []LamProblem{
		{
			ID: "w1:",
			Tests: []LamTestCase{
				{
					In:  []any{0.0},
					Out: map[string]any{"pair": []any{4.0, 3.0}},
				},
			},
		},
		{
			ID: "wRot3:",
			Tests: []LamTestCase{
				{
					In:  []any{map[string]any{"tuple": []any{1.0, 2.0, 3.0}}},
					Out: map[string]any{"tuple": []any{5.0, 3.0, 3.0}},
				},
			},
		},
		{
			ID: "r1:",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{1.0, 2.0, 3.0, 4.0}},
					Out: map[string]any{"first": 10.0, "second": 10.0},
				},
			},
		},
		{
			ID: "rArr:init:",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{0.0, 0.0, 0.0}, []any{10.0, 20.0, 30.0, 40.0}},
					Out: []any{20.0, 30.0, 40.0, 10.0},
				},
			},
		},
		{
			ID: "g1:",
			Tests: []LamTestCase{
				{
					In:  []any{0.0},
					Out: 200000.0,
				},
			},
		},
	}

	if _, err := VerifyLamCorpus(c, probs, true, "vm"); err != nil {
		t.Fatalf("VM verify failed: %v", err)
	}
	if !HasCCompiler() {
		t.Skip("skipping compiled C loop checks: no C compiler available")
	}
	if _, err := VerifyLamCorpus(c, probs, true, "both"); err != nil {
		t.Fatalf("Dual-backend verify failed: %v", err)
	}
}

func TestVMAndCompiledCErrorParityAndDispatchDiagnostics(t *testing.T) {
	InitLamPrimitives()

	// 1. Single-receiver `0.5 * v` mixed scalar-shape diagnostic (§3.1).
	badScaleSrc := `
shape Vec3 { Float x. Float y. Float z }
kernel bad: Vec3 v -> Vec3 [ 0.5 * v ]
`
	cBad, err := ast.ParseCorpus(badScaleSrc)
	if err != nil {
		t.Fatalf("ParseCorpus(badScaleSrc): %v", err)
	}
	kdBad := cBad.KernelMap()["bad:"]
	inSh, outSh, err := SpecializeKernelDims(cBad, kdBad, "")
	if err != nil {
		t.Fatalf("SpecializeKernelDims: %v", err)
	}
	_, compErr := CompileKernel(cBad, kdBad, inSh, outSh, TargetC)
	if compErr == nil || !strings.Contains(compErr.Error(), "Float >> * expects Float or Int, got Vec3") || !strings.Contains(compErr.Error(), "scale:") {
		t.Fatalf("expected targeted '0.5 * v' diagnostic, got %v", compErr)
	}

	// 2. Destructuring a nominal `shape` with `{ ... } :=` must fail (§2.3).
	badDestruct := `
shape Complex { Float re. Float im }
kernel bad: Complex z -> f32 [
    | a b |
    { a. b } := z.
    a + b
]
`
	cDest, err := ast.ParseCorpus(badDestruct)
	if err != nil {
		t.Fatalf("ParseCorpus(badDestruct): %v", err)
	}
	kdDest := cDest.KernelMap()["bad:"]
	inDest, outDest, _ := SpecializeKernelDims(cDest, kdDest, "")
	if _, err := CompileKernel(cDest, kdDest, inDest, outDest, TargetC); err == nil || !strings.Contains(err.Error(), "cannot destructure nominal shape Complex") {
		t.Fatalf("expected nominal shape destructuring error, got %v", err)
	}

	// 3. Runtime trap parity between VM and compiled C99.
	src := `
kernel fdivZero: f32 a by: f32 b -> f32 [ a / b ]
kernel idivZero: i32 a by: i32 b -> i32 [ a / b ]
kernel imodZero: i32 a by: i32 b -> i32 [ a % b ]
kernel sqrtNeg: f32 x -> f32 [ x sqrt ]
kernel sqrtTinyClamp: f32 x -> f32 [ x sqrt ]
kernel atOob: f32[3] arr idx: i32 idx -> f32 [ arr at: idx ]
kernel safeBranchDiv: bool cond -> f32 [
    cond ifTrue: [ 42.0 ] ifFalse: [ 1.0 / 0.0 ]
]
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	km := c.KernelMap()

	evalVM := func(entry string, ins ...Value) (Value, error) {
		vm := NewVM(c)
		return vm.EvalKernel(km[entry], ins)
	}

	arr3, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(2.0), FloatVal(3.0)})
	errCases := []struct {
		name    string
		entry   string
		outSh   Shape
		ins     []Value
		wantSub string
	}{
		{"float_div_zero", "fdivZero:by:", ScalarShape(KindFloat), []Value{FloatVal(1.0), FloatVal(0.0)}, "division by zero"},
		{"int_div_zero", "idivZero:by:", ScalarShape(KindInt), []Value{IntVal(7), IntVal(0)}, "division by zero"},
		{"int_mod_zero", "imodZero:by:", ScalarShape(KindInt), []Value{IntVal(7), IntVal(0)}, "modulo by zero"},
		{"sqrt_neg_4", "sqrtNeg:", ScalarShape(KindFloat), []Value{FloatVal(-4.0)}, "sqrt: negative"},
		{"at_neg_idx", "atOob:idx:", ScalarShape(KindFloat), []Value{arr3, IntVal(-1)}, "out of bounds"},
		{"at_len_idx", "atOob:idx:", ScalarShape(KindFloat), []Value{arr3, IntVal(3)}, "out of bounds"},
	}

	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			_, vmErr := evalVM(tc.entry, tc.ins...)
			if vmErr == nil || !strings.Contains(vmErr.Error(), tc.wantSub) {
				t.Fatalf("VM %s: expected error containing %q, got %v", tc.name, tc.wantSub, vmErr)
			}
			if !HasCCompiler() {
				return
			}
			_, cErr := EvalCompiledCKernel(c, km[tc.entry], tc.ins, tc.outSh)
			if cErr == nil || !strings.Contains(cErr.Error(), tc.wantSub) {
				t.Fatalf("Compiled C %s: expected error containing %q, got %v", tc.name, tc.wantSub, cErr)
			}
		})
	}

	vmTiny, err := evalVM("sqrtTinyClamp:", FloatVal(-5e-7))
	if err != nil || vmTiny.F32 != 0.0 {
		t.Fatalf("VM sqrt(-5e-7): got (%v, %v), want (0.0, nil)", vmTiny, err)
	}
	vmBr, err := evalVM("safeBranchDiv:", BoolVal(true))
	if err != nil || vmBr.F32 != 42.0 {
		t.Fatalf("VM safeBranchDiv: got (%v, %v), want (42.0, nil)", vmBr, err)
	}

	if HasCCompiler() {
		cTiny, err := EvalCompiledCKernel(c, km["sqrtTinyClamp:"], []Value{FloatVal(-5e-7)}, ScalarShape(KindFloat))
		if err != nil || cTiny.F32 != 0.0 {
			t.Fatalf("Compiled C sqrt(-5e-7): got (%v, %v), want (0.0, nil)", cTiny, err)
		}
		cBr, err := EvalCompiledCKernel(c, km["safeBranchDiv:"], []Value{BoolVal(true)}, ScalarShape(KindFloat))
		if err != nil || cBr.F32 != 42.0 {
			t.Fatalf("Compiled C safeBranchDiv: got (%v, %v), want (42.0, nil)", cBr, err)
		}
	}
}

func TestVMIotaChargesStepBudget(t *testing.T) {
	InitLamPrimitives()
	c, err := ast.ParseCorpus(`
kernel huge -> i32 [ 2147483647 iota at: 0 ]
kernel small -> i32 [ 5 iota at: 4 ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	km := c.KernelMap()
	vm := NewVM(c)
	if _, err := vm.EvalKernel(km["huge"], nil); err == nil || !strings.Contains(err.Error(), "step limit") {
		t.Fatalf("huge iota: expected a step limit error, got %v", err)
	}
	vm = NewVM(c)
	if got, err := vm.EvalKernel(km["small"], nil); err != nil || got.I32 != 4 {
		t.Fatalf("small iota: got %v, err %v", got, err)
	}
}
