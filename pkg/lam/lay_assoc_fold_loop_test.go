package lam

import (
	"fmt"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func assocAnalyzeF64Blk(t *testing.T, src string) *LayFoldPlan {
	t.Helper()
	c, err := ast.ParseScalaLam(src)
	if err != nil {
		t.Fatalf("ParseScalaLam: %v", err)
	}
	blk, ok := c.ModuleMethodMap()[c.Module+".blk"]
	if !ok {
		t.Fatalf("blk not found")
	}
	f64 := ScalarShape(KindFloat64)
	plan, err := AnalyzeLayAssociativeFold(c, f64, f64, blk.Params[0], blk.Params[1], blk.Body, nil, nil)
	if err != nil {
		t.Fatalf("AnalyzeLayAssociativeFold: %v", err)
	}
	return plan
}

func assocAddRuleExprs(plan *LayFoldPlan) string {
	var b strings.Builder
	for _, r := range plan.Rules {
		if r.Op == LayFoldAdd {
			b.WriteString(ast.FormatExpr(r.Expr))
		}
	}
	return b.String()
}

// assocNewtonSource: `blk` adds sqrt(b), from `steps` Newton steps with a tuple state, to the accumulator.
func assocNewtonSource(steps int) string {
	return fmt.Sprintf(`
package stdlib.assocloop

def step(b, st) = {
  val (g, c) = st
  val g2 = (g + b / g) * c
  (g2 + 0.0 * (g2 * g2 - b), c)
}
def blk(a, b) = {
  val (r, _) = (0 until %d).foldLeft((b + 1.0, 0.5 + 0.0 * b)) { (st, _) => step(b, st) }
  a + r
}
`, steps)
}

// TestLayAssocFoldKeepsElementOnlyLoops: a fixed-count loop that depends only on the element stays one runtime
// `foldLeft` in the map expression instead of being unrolled, so its size does not grow with the trip count.
func TestLayAssocFoldKeepsElementOnlyLoops(t *testing.T) {
	InitLamPrimitives()
	e4 := assocAddRuleExprs(assocAnalyzeF64Blk(t, assocNewtonSource(4)))
	e12 := assocAddRuleExprs(assocAnalyzeF64Blk(t, assocNewtonSource(12)))
	t.Logf("4 steps: %d chars, 12 steps: %d chars", len(e4), len(e12))
	if !strings.Contains(e12, "foldLeft") {
		t.Fatalf("element-only loop was unrolled: %s", e12)
	}
	// An f64 loop started from a float literal is kept too (its precision comes from the step).
	lit := assocAddRuleExprs(assocAnalyzeF64Blk(t, `
package stdlib.assocloop
def blk(a, b) = a + (0 until 12).foldLeft(0.0) { (s, _) => s + b }
`))
	if !strings.Contains(lit, "foldLeft") {
		t.Fatalf("float-literal-initialised loop was unrolled: %s", lit)
	}
	if len(e12) > len(e4)+16 {
		t.Fatalf("map expression grows with trip count: 4 steps -> %d chars, 12 steps -> %d chars", len(e4), len(e12))
	}
}

// TestLayAssocFoldStillUnrollsAccumulatorLoops: a loop over the accumulator is still unrolled so the fold
// analysis sees through it (here: the accumulator plus three copies of the element, an additive fold).
func TestLayAssocFoldStillUnrollsAccumulatorLoops(t *testing.T) {
	InitLamPrimitives()
	plan := assocAnalyzeF64Blk(t, `
package stdlib.assocloop

def blk(a, b) = (0 until 3).foldLeft(a) { (s, _) => s + b }
`)
	if len(plan.Rules) != 1 || plan.Rules[0].Op != LayFoldAdd {
		t.Fatalf("expected one additive leaf, got %+v", plan.Rules)
	}
	if e := assocAddRuleExprs(plan); strings.Contains(e, "foldLeft") {
		t.Fatalf("accumulator loop kept as a residual fold: %s", e)
	}
}

// assocCheckAddDeltaMatchesDirect analyzes `blk(a, b)` (an additive fold on f64) and checks that its map expression,
// run on the VM, equals `blk(0, b) - 0` run directly, for each b.
func assocCheckAddDeltaMatchesDirect(t *testing.T, src string, bs ...float64) {
	t.Helper()
	c, err := ast.ParseScalaLam(src)
	if err != nil {
		t.Fatalf("ParseScalaLam: %v", err)
	}
	blk := c.ModuleMethodMap()[c.Module+".blk"]
	f64 := ScalarShape(KindFloat64)
	plan, err := AnalyzeLayAssociativeFold(c, f64, f64, blk.Params[0], blk.Params[1], blk.Body, nil, nil)
	if err != nil {
		t.Fatalf("AnalyzeLayAssociativeFold: %v", err)
	}
	if len(plan.Rules) != 1 || plan.Rules[0].Op != LayFoldAdd {
		t.Fatalf("expected one additive leaf, got %+v", plan.Rules)
	}
	vm := NewVM(c)
	for _, b := range bs {
		want, err := vm.EvalBodyWithParams(blk.Body, blk.Params, []Value{Float64Val(0), Float64Val(b)})
		if err != nil {
			t.Fatalf("direct blk(0, %v): %v", b, err)
		}
		got, err := vm.EvalBodyWithParams(ast.Body{Result: plan.Rules[0].Expr}, []string{blk.Params[1]}, []Value{Float64Val(b)})
		if err != nil {
			t.Fatalf("map expression at b = %v: %v\n%s", b, err, ast.FormatExpr(plan.Rules[0].Expr))
		}
		if got.AsF64() != want.AsF64() {
			t.Fatalf("b = %v: map expression gives %v, blk gives %v\n%s", b, got.AsF64(), want.AsF64(), ast.FormatExpr(plan.Rules[0].Expr))
		}
	}
}

// Residual loops must compute what the unrolled analysis did. Cases from the review of laminate#35.
func TestLayAssocResidualFoldMatchesDirect(t *testing.T) {
	InitLamPrimitives()
	cases := map[string]string{
		"newton tuple state": assocNewtonSource(6),
		// The same fold syntax nested in itself: the inner loop must not capture the outer loop's parameters.
		"nested same-syntax folds": `
package stdlib.assocloop
def repeat2(init, f) = (0 until 2).foldLeft(init) { (s, i) => f(s, i) }
def blk(a, b) = {
  val r = repeat2(b, { (outerAcc, i) =>
    repeat2(outerAcc, { (innerAcc, j) => innerAcc + outerAcc + (i * 10 + j).toF64 })
  })
  a + r
}
`,
		// A value hoisted outside the loop and recomputed inside it.
		"outer temp recomputed in the step": `
package stdlib.assocloop
def blk(a, b) = {
  val c = b * 2.0
  val r = (0 until 4).foldLeft(b) { (s, _) =>
    val x = s + c
    val c2 = b * 2.0
    x + c2
  }
  a + r
}
`,
		// A one-element array of tuples is not an iota.
		"one-element tuple array": `
package stdlib.assocloop
def blk(a, b) = {
  val r = (0 until 1).map { _ => (b, b + 1.0) }.foldLeft(b) { (s, p) => val (x, y) = p; s * x + y }
  a + r
}
`,
		// Float-literal initial values on an f64 loop.
		"float literal init, select on index": `
package stdlib.assocloop
def blk(a, b) = a + (0 until 4).foldLeft(0.0) { (s, i) => if (i == 0) b else s }
`,
		"float literal init, sum": `
package stdlib.assocloop
def blk(a, b) = a + (0 until 12).foldLeft(0.0) { (s, _) => s + b }
`,
	}
	for name, src := range cases {
		t.Run(name, func(t *testing.T) { assocCheckAddDeltaMatchesDirect(t, src, 1.0, 2.5) })
	}
}
