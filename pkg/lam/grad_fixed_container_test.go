package lam

import (
	"path/filepath"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// `@grad` on a kernel whose container parameter has a fixed size, such as
// `Lt[3]`: the synthesized Grad holds a fixed-size container (#18).
func TestGradFixedSizeContainerParam(t *testing.T) {
	InitLamPrimitives()
	c, err := ast.ParseScalaLay(`package fixed

case class Lt[N](u: Buf[F64, N], k: F64)

@grad
kernel def l1(st: Lt[3], y: F64): F64 = {
  val k = st.k
  st.u.view.map { x => x * x * k }.sum * y
}

@grad
kernel def l2(st: Lt[3], y: F64): Buf[F64, 3] = {
  val k = st.k
  st.u.map { x => x * k + y * y }
}
`)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	st := map[string]any{"u": []any{1.0, 2.0, 3.0}, "k": 0.5}
	probs := []LamProblem{
		{ID: "l1", Tests: []LamTestCase{{In: []any{st, 2.0}, Out: 14.0 * 0.5 * 2.0}}},
		{ID: "l2", Tests: []LamTestCase{{In: []any{st, 2.0}, Out: []any{4.5, 5.0, 5.5}}}},
	}
	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(%s): %v", backend, err)
	}
	if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpusGrad(%s): %v", backend, err)
	}

	// The Swift bindings, whose Grad struct holds an `Lt`, type-check.
	if HasSwiftCompiler() {
		dir := t.TempDir()
		mod, err := WriteSwiftModule(c, CompileSwiftOptions{}, dir)
		if err != nil {
			t.Fatalf("WriteSwiftModule: %v", err)
		}
		cmd, err := BuildSwiftCommand("", true, filepath.Join(dir, mod.RuntimeFileName), filepath.Join(dir, mod.SwiftFileName))
		if err != nil {
			t.Fatalf("BuildSwiftCommand: %v", err)
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("swiftc -typecheck: %v\n%s", err, out)
		}
	}
}

// A user-declared value struct still can't hold a container.
func TestValueStructCannotHoldFixedSizeContainer(t *testing.T) {
	_, err := ast.ParseScalaLay(`package fixed

case class Lt[N](u: Buf[F64, N], k: F64)
case class V(l: Lt[3], k: F64)

kernel def f(v: V): F64 = v.k
`)
	if err == nil {
		t.Fatal("expected a value struct holding Lt[3] to be rejected")
	}
}
