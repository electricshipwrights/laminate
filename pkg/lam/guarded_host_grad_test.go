package lam

import (
	"math"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// A host value that may fault, but is only used behind a guard inside a closure, must not fault the gradient (#16).
func TestGradGuardedHostValueInClosure(t *testing.T) {
	InitLamPrimitives()
	c, err := ast.ParseScalaLay(`package guarded

@grad
kernel def sel[N](xs: Buf[F64, N], y: F64): F64 = {
  val r = y.sqrt
  xs.view.map { x => select(y > 0.0, x * r, x * y) }.sum
}

@grad
kernel def folded[N](xs: Buf[F64, N], y: F64): F64 = {
  val r = y.sqrt
  xs.fold(0.0) { (a, x) => a + (if (y <= 0.0) x * y else x * r) }
}

@grad
kernel def reduced[M, N](xs: Buf[F64, M], ys: Buf[F64, N], y: F64): Buf[F64, M] = {
  val r = y.sqrt
  xs.reduce2d(ys, 0.0) { (a, b) => select(y > 0.0, a * b * r, a * b) }
}

// The guard goes through a local, sits beside a per-element condition, and protects a derived value.
@grad
kernel def mixed[N](xs: Buf[F64, N], y: F64, z: F64): F64 = {
  val r = y.sqrt
  val q = r * 2.0
  xs.view.map { x =>
    val t = y * z
    if (x > 0.0 && t > 0.0) x * q else x * z
  }.sum
}

// r outlives the branches whose closures guard it; s is local to one.
@grad
kernel def branches[N](xs: Buf[F64, N], y: F64, b: Bool): F64 = {
  val r = y.sqrt
  if (b) {
    val s = (y * 2.0).sqrt
    xs.view.map { x => select(y > 0.0, x * s * r, x) }.sum
  } else {
    xs.view.map { x => select(y > 1.0, x * r, x) }.sum
  }
}

// 1.0 / y faults at y = 0, where no element evaluates it: the guard must not be tested on the host.
@grad
kernel def faultyGuard[N](xs: Buf[F64, N], y: F64, z: F64): F64 = {
  val r = (z + 10.0).sqrt
  xs.view.map { x => if (x > 0.0) (if (1.0 / y > 0.0) x * r else x) else x * r }.sum
}

@grad
kernel def live[N](xs: Buf[F64, N], y: F64): F64 = {
  val r = y.sqrt
  xs.view.map { x => select(y > -10.0, x * r, x * y) }.sum
}
`)
	if err != nil {
		t.Fatal(err)
	}
	xs, neg := []any{1.0, 2.0}, []any{-1.0, -2.0}
	probs := []LamProblem{
		{ID: "sel", Tests: []LamTestCase{{In: []any{xs, 4.0}, Out: 6.0}, {In: []any{xs, -4.0}, Out: -12.0}}},
		{ID: "folded", Tests: []LamTestCase{{In: []any{xs, 4.0}, Out: 6.0}, {In: []any{xs, -4.0}, Out: -12.0}}},
		{ID: "reduced", Tests: []LamTestCase{
			{In: []any{xs, xs, 4.0}, Out: []any{6.0, 12.0}},
			{In: []any{xs, xs, -4.0}, Out: []any{3.0, 6.0}},
		}},
		{ID: "mixed", Tests: []LamTestCase{
			{In: []any{xs, 4.0, 3.0}, Out: 12.0},
			{In: []any{xs, -4.0, 3.0}, Out: 9.0},
			{In: []any{neg, 4.0, 3.0}, Out: -9.0},
		}},
		{ID: "branches", Tests: []LamTestCase{
			{In: []any{xs, 4.0, true}, Out: 6.0 * math.Sqrt(8)},
			{In: []any{xs, -4.0, true}, Out: 3.0},
			{In: []any{xs, 4.0, false}, Out: 6.0},
			{In: []any{xs, -4.0, false}, Out: 3.0},
		}},
		{ID: "faultyGuard", Tests: []LamTestCase{{In: []any{neg, 0.0, 6.0}, Out: -12.0}, {In: []any{xs, 1.0, 6.0}, Out: 12.0}}},
		{ID: "live", Tests: []LamTestCase{{In: []any{xs, 4.0}, Out: 6.0}}},
	}
	if _, err := VerifyLamCorpusGrad(c, probs, true, activeLayTestBackend()); err != nil {
		t.Fatalf("VerifyLamCorpusGrad: %v", err)
	}

	// The exported split kernels agree: `.fwd` must not save the unused fault to the tape, and a used one still faults.
	kernels := c.KernelMap()
	eval := func(name string, in ...Value) (Value, error) {
		t.Helper()
		plan, err := LowerLayKernel(c, kernels[name])
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return EvalLayKernel(plan, in)
	}
	xsV, err := ArrayVal([]Value{Float64Val(1), Float64Val(2)})
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"sel.fwd", "folded.fwd"} {
		if _, err := eval(name, xsV, Float64Val(-4)); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	for _, name := range []string{"live.fwd", "live.vjp"} {
		in := []Value{xsV, Float64Val(-4)}
		if name == "live.vjp" {
			in = append(in, Float64Val(1))
		}
		if _, err := eval(name, in...); err == nil || !strings.Contains(err.Error(), "FAULT_DOMAIN") {
			t.Errorf("%s: expected FAULT_DOMAIN, got %v", name, err)
		}
	}
}
