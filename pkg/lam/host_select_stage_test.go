package lam

import (
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// A host-level `select` whose arm launches a stage must not report faults from
// the arm it doesn't choose (#17), with or without @grad.
func TestHostSelectWithStageArm(t *testing.T) {
	InitLamPrimitives()
	c, err := ast.ParseScalaLay(`package hostsel

def h[N](xs: Buf[F64, N], r: F64): F64 = xs.view.map { x => x * r }.sum

@grad
kernel def thenArm[N](xs: Buf[F64, N], y: F64): F64 = select(y > 0.0, h(xs, y.sqrt), y)

@grad
kernel def elseArm[N](xs: Buf[F64, N], y: F64): F64 = select(y <= 0.0, y, h(xs, y.sqrt))

@grad
kernel def inlineSum[N](xs: Buf[F64, N], y: F64): F64 = {
  val r = select(y > 0.0, xs.view.map { x => x / y.sqrt }.sum, y * 2.0)
  r + y
}

@grad
kernel def pair[N](xs: Buf[F64, N], y: F64): (F64, F64) =
  select(y > 0.0, (h(xs, y.sqrt), y), (y, y * y))
`)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	xs := []any{1.0, 2.0}
	probs := []LamProblem{
		{ID: "thenArm", Tests: []LamTestCase{{In: []any{xs, -4.0}, Out: -4.0}, {In: []any{xs, 4.0}, Out: 6.0}}},
		{ID: "elseArm", Tests: []LamTestCase{{In: []any{xs, -4.0}, Out: -4.0}, {In: []any{xs, 4.0}, Out: 6.0}}},
		{ID: "inlineSum", Tests: []LamTestCase{{In: []any{xs, -4.0}, Out: -12.0}, {In: []any{xs, -0.5}, Out: -1.5}, {In: []any{xs, 4.0}, Out: 5.5}}},
		{ID: "pair", Tests: []LamTestCase{{In: []any{xs, -4.0}, Out: map[string]any{"pair": []any{-4.0, 16.0}}}, {In: []any{xs, 9.0}, Out: map[string]any{"pair": []any{9.0, 9.0}}}}},
	}
	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(%s): %v", backend, err)
	}
	if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpusGrad(%s): %v", backend, err)
	}
}
