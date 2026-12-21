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
