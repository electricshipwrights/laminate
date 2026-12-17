package lam

import (
	"math"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// Case class fields may share a name with a zero-argument built-in (`size`,
// `cos`, `sum`, `rows`, `view`, `exp`). Reading them from `.lay` must read the
// field, as `.lam` already does (#19).
func TestLayReadsFieldsNamedLikeBuiltins(t *testing.T) {
	InitLamPrimitives()
	lamSrc := `package fields

case class Rot(cos, sin) {
  def turn(x) = x * cos + sin
}
`
	laySrc := `package fields

case class Panel(size: F64, w: F64)
case class Stats(sum: F64, rows: I32, exp: F64)
case class Holder[N](view: Buf[F64, N], size: F64)

@grad
kernel def k(a: F64): F64 = {
  val p = Panel(a, a)
  p.size * p.w
}

@grad
kernel def lamField(a: F64): F64 = {
  val r = Rot(a, 2.0)
  r.cos * r.sin + r.turn(3.0)
}

@grad
kernel def inClosure[N](xs: Buf[F64, N], a: F64): F64 = {
  xs.view.map { x =>
    val s = Stats(x * a, 2, a)
    s.sum * s.rows.toF64 + s.exp
  }.sum
}

@grad
kernel def container[N](xs: Buf[F64, N], a: F64): F64 = {
  val h = Holder(xs, a)
  val s = h.size
  h.view.view.map { x => x * s }.sum + h.view.size.toF64
}
`
	c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	xs := []any{1.0, 2.0, 3.0}
	probs := []LamProblem{
		{ID: "k", Tests: []LamTestCase{{In: []any{3.0}, Out: 9.0}}},
		{ID: "lamField", Tests: []LamTestCase{{In: []any{0.5}, Out: 0.5*2.0 + 3.0*0.5 + 2.0}}},
		{ID: "inClosure", Tests: []LamTestCase{{In: []any{xs, 0.5}, Out: 6.0*0.5*2.0 + 3*0.5}}},
		{ID: "container", Tests: []LamTestCase{{In: []any{xs, 0.5}, Out: 6.0*0.5 + 3.0}}},
	}
	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(%s): %v", backend, err)
	}
	if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpusGrad(%s): %v", backend, err)
	}

	// The built-ins themselves still work on values that have no such field.
	c2, err := ast.ParseScalaLay(`package plain

case class Panel(size: F64, w: F64)

kernel def plain[N](xs: Buf[F64, N], a: F64): F64 = xs.size.toF64 + a.cos + xs.view.sum
`)
	if err != nil {
		t.Fatalf("parse plain: %v", err)
	}
	want := 3.0 + math.Cos(0.5) + 6.0
	if _, err := VerifyLamCorpus(c2, []LamProblem{{ID: "plain", Tests: []LamTestCase{{In: []any{xs, 0.5}, Out: want}}}}, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(plain): %v", err)
	}
}
