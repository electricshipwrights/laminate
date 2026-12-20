package lam

import (
	"fmt"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// assocNestedChainSource returns a `.lam` package whose `blk(a, b)` adds a depth-`depth` chain of instance methods
// to the accumulator; each level returns a two-leaf `Complex` and reuses the previous level's result three times.
func assocNestedChainSource(depth int) string {
	var b strings.Builder
	b.WriteString(`
package stdlib.assocnest

case class Complex(re, im) {
  def +(o) = Complex(re + o.re, im + o.im)
  def *(o) = Complex(re * o.re - im * o.im, re * o.im + im * o.re)
  def d0 = Complex(re * re - im * im, 2.0 * re * im)
`)
	for k := 1; k <= depth; k++ {
		fmt.Fprintf(&b, "  def d%d = {\n    val y = d%d\n    y * y + y * Complex(re, im) + y\n  }\n", k, k-1)
	}
	b.WriteString("}\n")
	fmt.Fprintf(&b, "def blk(a, b) = a + b.d%d\n", depth)
	return b.String()
}

func assocNestedChainMapSize(t *testing.T, depth int) int {
	t.Helper()
	c, err := ast.ParseScalaLam(assocNestedChainSource(depth))
	if err != nil {
		t.Fatalf("ParseScalaLam: %v", err)
	}
	blk, ok := c.ModuleMethodMap()[c.Module+".blk"]
	if !ok {
		t.Fatalf("blk not found")
	}
	cxSh := NominalShapeWithPrec("Complex", "f64", nil, []string{"re", "im"}, []Shape{ScalarShape(KindFloat64), ScalarShape(KindFloat64)})
	plan, err := AnalyzeLayAssociativeFold(c, cxSh, cxSh, blk.Params[0], blk.Params[1], blk.Body, nil, nil)
	if err != nil {
		t.Fatalf("AnalyzeLayAssociativeFold(depth %d): %v", depth, err)
	}
	size := 0
	for _, r := range plan.Rules {
		if r.Op == LayFoldAdd {
			size += len(ast.FormatExpr(r.Expr))
		}
	}
	return size
}

// TestLayAssocFoldNestedMethodsStayLinear guards against per-leaf copies of nested method bodies: the fold's map
// expressions must grow linearly with call depth, not exponentially (each level of a multi-leaf result used to copy
// its callee's hoisted temps once per leaf).
func TestLayAssocFoldNestedMethodsStayLinear(t *testing.T) {
	InitLamPrimitives()
	s6 := assocNestedChainMapSize(t, 6)
	s12 := assocNestedChainMapSize(t, 12)
	t.Logf("depth 6: %d chars, depth 12: %d chars", s6, s12)
	if s12 > 3*s6 {
		t.Fatalf("fold map size grows superlinearly with method depth: depth 6 -> %d chars, depth 12 -> %d chars", s6, s12)
	}
}
