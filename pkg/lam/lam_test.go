package lam

import (
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestLamVMAndCompilerParity(t *testing.T) {
	InitLamPrimitives()
	src := `
: ~^ [ ^ ] \ ~ ;
: ._ . _ ;
: .~_ . ~ _ ;
: cross [ . ] \ . ~ [ ~ ] \ * [ * ] \ - ;
: shoelace ^ 1 rotate [ cross ] zip 0.0 [ + ] reduce 0.5 * ;
@poly_area shoelace ;
@trapz ^ 0 1 slice [ 1 0 slice ] \ [ [ . ] \ . [ ~ ] \ + [ - 0.5 * ] \ * ] zip 0.0 [ + ] reduce ;
@sqrt_solve ^ 0.0 ~ , ~ 40 iota ~ [ ~ ] \ [ [ _ ] \ [ ^ . + 0.5 * ^ ^ * ] \ < [ ~ .~_ , ] [ [ ._ ] \ , ] branch ] ' reduce . + 0.5 * ;
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}

	probs := []LamProblem{
		{
			ID: "poly_area",
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{
							map[string]any{"pair": []any{-2.0, 0.0}},
							map[string]any{"pair": []any{2.0, 0.0}},
							map[string]any{"pair": []any{2.0, 2.0}},
							map[string]any{"pair": []any{-2.0, 2.0}},
						},
					},
					Out: 8.0,
				},
			},
		},
		{
			ID: "trapz",
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{
							map[string]any{"pair": []any{0.0, 1.0}},
							map[string]any{"pair": []any{2.0, 3.0}},
							map[string]any{"pair": []any{5.0, 5.0}},
						},
					},
					Out: 16.0,
				},
			},
		},
		{
			ID: "sqrt_solve",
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

func TestLoopParallelStateUpdateAndHighIterWhile(t *testing.T) {
	InitLamPrimitives()
	src := `
@w1 0 , 4 iota ~ [ _ . _ ^ 1 + ~ , ] reduce ;
@w_rot3 5 iota ~ [ _ . . 1 + [ ~ ] \ ~ , , ] reduce ;
@r1 0.0 0.0 , [ ~ . _ ^ [ + ] \ , ] reduce ;
@r_arr [ _ -1 rotate ] reduce ;
@g1 200000 iota ~ [ _ 1 + ] reduce ;
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}

	probs := []LamProblem{
		{
			ID: "w1",
			Tests: []LamTestCase{
				{
					In:  []any{map[string]any{"int": 0.0}},
					Out: map[string]any{"pair": []any{map[string]any{"int": 4.0}, map[string]any{"int": 3.0}}},
				},
			},
		},
		{
			ID: "w_rot3",
			Tests: []LamTestCase{
				{
					// Start (1, (2, 3)):
					// iter 1 -> (2, (4, 1))
					// iter 2 -> (4, (2, 2))
					// iter 3 -> (2, (3, 4))
					// iter 4 -> (3, (5, 2))
					// iter 5 -> (5, (3, 3)) -> stops (fst == 5)
					In:  []any{map[string]any{"tuple": []any{map[string]any{"int": 1.0}, map[string]any{"int": 2.0}, map[string]any{"int": 3.0}}}},
					Out: map[string]any{"tuple": []any{map[string]any{"int": 5.0}, map[string]any{"int": 3.0}, map[string]any{"int": 3.0}}},
				},
			},
		},
		{
			ID: "r1",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{1.0, 2.0, 3.0, 4.0}},
					Out: map[string]any{"pair": []any{10.0, 6.0}},
				},
			},
		},
		{
			ID: "r_arr",
			Tests: []LamTestCase{
				{
					// Right-rotate [10, 20, 30, 40] by 1 step across 3 dummy elements -> [20, 30, 40, 10]
					In:  []any{[]any{0.0, 0.0, 0.0}, []any{10.0, 20.0, 30.0, 40.0}},
					Out: []any{20.0, 30.0, 40.0, 10.0},
				},
			},
		},
		{
			ID: "g1",
			Tests: []LamTestCase{
				{
					In:  []any{map[string]any{"int": 0.0}},
					Out: map[string]any{"int": 200000.0},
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

func TestVMAndCompiledCErrorParity(t *testing.T) {
	InitLamPrimitives()

	src := `
@fdiv_zero / ;
@idiv_zero / ;
@imod_zero % ;
@sqrt_neg sqrt ;
@sqrt_tiny_clamp sqrt ;
@at_oob at ;
@safe_branch_div [ 42.0 ] [ 1.0 0.0 / ] branch ;
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}

	evalVM := func(entry string, ins ...Value) (Value, error) {
		vm := NewVM(c)
		vm.Stack = append(vm.Stack, ins...)
		if err := vm.EvalNodes(c.SolutionMap()[entry].Body); err != nil {
			return Value{}, err
		}
		return vm.Stack[0], nil
	}

	arr3, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(2.0), FloatVal(3.0)})
	errCases := []struct {
		name    string
		entry   string
		ins     []Value
		wantSub string
	}{
		{"float_div_zero", "fdiv_zero", []Value{FloatVal(1.0), FloatVal(0.0)}, "division by zero"},
		{"int_div_zero", "idiv_zero", []Value{IntVal(7), IntVal(0)}, "division by zero"},
		{"int_mod_zero", "imod_zero", []Value{IntVal(7), IntVal(0)}, "modulo by zero"},
		{"sqrt_neg_4", "sqrt_neg", []Value{FloatVal(-4.0)}, "sqrt: negative"},
		{"at_neg_idx", "at_oob", []Value{arr3, IntVal(-1)}, "out of bounds"},
		{"at_len_idx", "at_oob", []Value{arr3, IntVal(3)}, "out of bounds"},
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
			_, cErr := EvalCompiledC(c, c.SolutionMap()[tc.entry].Body, tc.ins)
			if cErr == nil || !strings.Contains(cErr.Error(), tc.wantSub) {
				t.Fatalf("Compiled C %s: expected error containing %q, got %v", tc.name, tc.wantSub, cErr)
			}
		})
	}

	// Tiny negative roundoff in [-1e-6, 0] clamps cleanly to 0.0 on both backends.
	vmTiny, err := evalVM("sqrt_tiny_clamp", FloatVal(-5e-7))
	if err != nil || vmTiny.F32 != 0.0 {
		t.Fatalf("VM sqrt(-5e-7): got (%v, %v), want (0.0, nil)", vmTiny, err)
	}
	// Unexecuted branch arm with 1.0/0.0 must NOT trap on either backend.
	vmBr, err := evalVM("safe_branch_div", BoolVal(true))
	if err != nil || vmBr.F32 != 42.0 {
		t.Fatalf("VM safe_branch_div: got (%v, %v), want (42.0, nil)", vmBr, err)
	}

	if HasCCompiler() {
		cTiny, err := EvalCompiledC(c, c.SolutionMap()["sqrt_tiny_clamp"].Body, []Value{FloatVal(-5e-7)})
		if err != nil || cTiny.F32 != 0.0 {
			t.Fatalf("Compiled C sqrt(-5e-7): got (%v, %v), want (0.0, nil)", cTiny, err)
		}
		cBr, err := EvalCompiledC(c, c.SolutionMap()["safe_branch_div"].Body, []Value{BoolVal(true)})
		if err != nil || cBr.F32 != 42.0 {
			t.Fatalf("Compiled C safe_branch_div: got (%v, %v), want (42.0, nil)", cBr, err)
		}
	}
}

// TestVMIotaChargesStepBudget checks that a huge literal `iota` fails on the step limit instead of allocating.
func TestVMIotaChargesStepBudget(t *testing.T) {
	InitLamPrimitives()
	c, err := ast.ParseCorpus("@huge 2147483647 iota 0 at ;\n@small 5 iota 4 at ;\n")
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	vm := NewVM(c)
	if err := vm.EvalNodes(c.SolutionMap()["huge"].Body); err == nil || !strings.Contains(err.Error(), "step limit") {
		t.Fatalf("huge iota: expected a step limit error, got %v", err)
	}
	vm = NewVM(c)
	if err := vm.EvalNodes(c.SolutionMap()["small"].Body); err != nil || vm.Stack[0].I32 != 4 {
		t.Fatalf("small iota: got %v, err %v", vm.Stack, err)
	}
}
