package lam

import (
	"sort"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// TestVMBlockCapturesOnlyFreeVars checks that a closure captures only the variables its body reads, as the compiler
// does. Copying the whole environment made every lazy `if` cost O(variables in scope) in maps, sorting and garbage,
// which slowed large VJP bodies (the Rankine gradient check) by an order of magnitude.
func TestVMBlockCapturesOnlyFreeVars(t *testing.T) {
	InitLamPrimitives()
	vm := NewVM(&ast.Corpus{})
	env := &vmEnv{vars: map[string]Value{}}
	for _, name := range []string{"a", "b", "c", "unused1", "unused2"} {
		env.vars[name] = Float64Val(1.0)
	}
	// [x | inner := [ c ]. x + a + b ]: params and locals are not captures; a nested block's free vars are.
	inner := ast.Expr{Kind: ast.ExprBlock, BlockBody: &ast.Body{Result: astIdent("c")}}
	aIdent := astIdent("a")
	xIdent := astIdent("x")
	sum := ast.MakePrimSend(ast.DialectScala, ast.OpAdd, &xIdent, aIdent)
	sum = ast.MakePrimSend(ast.DialectScala, ast.OpAdd, &sum, astIdent("b"))
	block := ast.Expr{
		Kind:      ast.ExprBlock,
		BlockPars: []string{"x"},
		BlockBody: &ast.Body{
			Temps:   []string{"inner"},
			Assigns: []ast.AssignStmt{{Var: "inner", Value: inner}},
			Result:  sum,
		},
	}
	q, err := vm.evalExpr(block, env)
	if err != nil {
		t.Fatalf("evalExpr: %v", err)
	}
	var got []string
	for k := range q.QuotCapt {
		got = append(got, k)
	}
	sort.Strings(got)
	want := []string{"a", "b", "c"}
	if len(got) != len(want) {
		t.Fatalf("captures = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("captures = %v, want %v", got, want)
		}
	}
	out, err := vm.evalBlock(q, []Value{Float64Val(2.0)}, "test")
	if err != nil {
		t.Fatalf("evalBlock: %v", err)
	}
	if out.AsF64() != 4.0 {
		t.Fatalf("block result = %v, want 4", out.AsF64())
	}
}
