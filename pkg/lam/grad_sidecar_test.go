package lam

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func writeFileT(t *testing.T, path, text string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

func readFileT(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func regenT(t *testing.T, path string) string {
	t.Helper()
	sc, _, err := RegenerateGradSidecar(path)
	if err != nil {
		t.Fatalf("RegenerateGradSidecar: %v", err)
	}
	return sc
}

func wantLoadErr(t *testing.T, path, frag string) {
	t.Helper()
	_, err := ast.LoadCorpusFile(path)
	if err == nil || !strings.Contains(err.Error(), frag) {
		t.Fatalf("LoadCorpusFile: got %v, want error containing %q", err, frag)
	}
}

const sidecarDemoSrc = `module Demo

norm: f32 x -> f32 [ <grad> x * x ]

kernel sumSq: f32[N] xs -> f32 [
    <grad split>
    xs inject: 0.0 into: [ :a :x | a + (x * x) ]
]

"hand-written code that calls a generated VJP, and is itself differentiated"
kernel useVjp: f32 x -> f32 [
    <grad>
    | g |
    g := Demo norm: x vjp: 1.0.
    (g dX) * x
]
`

func TestGradSidecar(t *testing.T) {
	InitLamPrimitives()

	t.Run("generate, load, evaluate, regenerate", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "demo.lam")
		writeFileT(t, src, sidecarDemoSrc)

		wantLoadErr(t, src, "has <grad> pragmas but no gradient sidecar")

		sc := regenT(t, src)
		if filepath.Base(sc) != "demo.grad.lam" {
			t.Fatalf("sidecar path = %s", sc)
		}
		if readFileT(t, src) != sidecarDemoSrc {
			t.Fatal("the source file was modified")
		}
		c, err := ast.LoadCorpusFile(src)
		if err != nil {
			t.Fatalf("load with sidecar: %v", err)
		}
		for _, sel := range []string{"sumSq:vjp:", "sumSqFwd:", "sumSq_1_bwd:dOut:", "useVjp:vjp:"} {
			if _, ok := c.KernelMap()[sel]; !ok {
				t.Errorf("kernel %q missing after load", sel)
			}
		}
		// useVjp: x = (2x) * x, so d/dx at 3 with dOut 1 is 4x = 12.
		got, err := NewVM(c).EvalKernel(c.KernelMap()["useVjp:vjp:"], []Value{FloatVal(3), FloatVal(1)})
		if err != nil {
			t.Fatalf("useVjp:vjp: %v", err)
		}
		if g := got.Fields[0].AsF64(); g < 11.999 || g > 12.001 {
			t.Fatalf("useVjp:vjp: gradient = %v, want 12", g)
		}
		vmAndC(t, "sumSq:vjp:", c, "sumSq:vjp:", []Value{floatArrayVal(t, 4, func(i int) float32 { return float32(i + 1) }), FloatVal(1)})

		first := readFileT(t, sc)
		regenT(t, src)
		if readFileT(t, sc) != first {
			t.Fatal("regenerating without a source change altered the sidecar")
		}
	})

	t.Run("stale sidecar is an error until regenerated", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "demo.lam")
		writeFileT(t, src, sidecarDemoSrc)
		regenT(t, src)
		writeFileT(t, src, strings.Replace(sidecarDemoSrc, "<grad> x * x ]", "<grad> x * x * x ]", 1))
		wantLoadErr(t, src, "is out of date")
		regenT(t, src)
		c, err := ast.LoadCorpusFile(src)
		if err != nil {
			t.Fatal(err)
		}
		// useVjp: x = (3x^2) * x, so the derivative at 2 is 9x^2 = 36.
		got, err := NewVM(c).EvalKernel(c.KernelMap()["useVjp:vjp:"], []Value{FloatVal(2), FloatVal(1)})
		if err != nil {
			t.Fatal(err)
		}
		if g := got.Fields[0].AsF64(); g < 35.99 || g > 36.01 {
			t.Fatalf("gradient after regeneration = %v, want 36", g)
		}
	})

	t.Run("a shape change that breaks every generated group still regenerates", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "foo.lam")
		text := `module M
shape Foo { f32 x. f32 y }
Foo >> norm2 -> f32 [ <grad> self x * self x + (self y * self y) ]
Foo >> sum -> f32 [ <grad> self x + self y ]
kernel k: f32 a -> f32 [ (Foo x: a y: a) sum ]
`
		writeFileT(t, src, text)
		regenT(t, src)
		text = strings.Replace(text, "{ f32 x. f32 y }", "{ f32 x. f32 y. f32 z }", 1)
		text = strings.Replace(text, "(Foo x: a y: a)", "(Foo x: a y: a z: a)", 1)
		writeFileT(t, src, text)
		wantLoadErr(t, src, "is out of date")
		sc := regenT(t, src)
		if _, err := ast.LoadCorpusFile(src); err != nil {
			t.Fatalf("load after regeneration: %v", err)
		}
		if !strings.Contains(readFileT(t, sc), "dZ") && !strings.Contains(readFileT(t, sc), "z:") {
			t.Fatal("regenerated sidecar does not mention the new slot")
		}
	})

	t.Run("a hand-written declaration is never overwritten", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "h.lam")
		text := `module H
kernel sq: f32 x -> f32 [ <grad> x * x ]
kernel sq: f32 x vjp: f32 d -> f32 [ d ]
`
		writeFileT(t, src, text)
		if _, _, err := RegenerateGradSidecar(src); err == nil {
			t.Fatal("expected an error for a hand-written kernel with the generated selector")
		}
		if readFileT(t, src) != text {
			t.Fatal("the source file was modified")
		}
		if _, err := os.Stat(ast.GradSidecarPath(src)); !os.IsNotExist(err) {
			t.Fatal("a sidecar was written despite the failure")
		}
	})

	t.Run("wrt, typed plies with symbolic dims, and self types", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "v.lam")
		writeFileT(t, src, `module V
kernel area: f32 w by: f32 h -> f32 [ <grad wrt: w split> w * h ]
total: f32[N] xs scale: f32 k -> f32 [ <grad> (xs inject: 0.0 into: [ :a :x | a + x ]) * k ]
Float >> cube -> f32 [ <grad self: f32> self * self * self ]
kernel dCube: f32 x -> f32 [ (x cubeVjp: 1.0) dSelf ]
kernel dTotal: f32[N] xs -> f32 [ (V total: xs scale: 2.0 vjp: 1.0) dK ]
`)
		sc := regenT(t, src)
		c, err := ast.LoadCorpusFile(src)
		if err != nil {
			t.Fatalf("%v\n%s", err, readFileT(t, sc))
		}
		for _, sel := range []string{"area:by:vjp:", "areaFwd:by:"} {
			if _, ok := c.KernelMap()[sel]; !ok {
				t.Errorf("kernel %q missing", sel)
			}
		}
		got, err := NewVM(c).EvalKernel(c.KernelMap()["dCube:"], []Value{FloatVal(2)})
		if err != nil {
			t.Fatal(err)
		}
		if g := got.AsF64(); g < 11.99 || g > 12.01 {
			t.Fatalf("dCube: = %v, want 12", g)
		}
		got, err = NewVM(c).EvalKernel(c.KernelMap()["dTotal:"], []Value{floatArrayVal(t, 3, func(i int) float32 { return float32(i + 1) })})
		if err != nil {
			t.Fatal(err)
		}
		if g := got.AsF64(); g < 5.99 || g > 6.01 {
			t.Fatalf("dTotal: = %v, want 6", g)
		}
	})

	t.Run("removing the pragmas removes the sidecar", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "r.lam")
		writeFileT(t, src, "module R\nkernel sq: f32 x -> f32 [ <grad> x * x ]\n")
		sc := regenT(t, src)
		writeFileT(t, src, "module R\nkernel sq: f32 x -> f32 [ x * x ]\n")
		wantLoadErr(t, src, "is out of date")
		regenT(t, src)
		if _, err := os.Stat(sc); !os.IsNotExist(err) {
			t.Fatal("sidecar still exists")
		}
		if _, err := ast.LoadCorpusFile(src); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("an imported file brings its sidecar, and an import change makes dependants stale", func(t *testing.T) {
		dir := t.TempDir()
		geom := filepath.Join(dir, "geom.lam")
		main := filepath.Join(dir, "main.lam")
		writeFileT(t, geom, "module Geom\narea: f32 r -> f32 [ <grad> r * r * 3.0 ]\n")
		writeFileT(t, main, `module Main
import 'geom.lam'
kernel twice: f32 r -> f32 [ <grad> (Geom area: r) * 2.0 ]
kernel dArea: f32 r -> f32 [ (Geom area: r vjp: 1.0) dR ]
`)
		wantLoadErr(t, main, "geom.lam has <grad> pragmas but no gradient sidecar")
		regenT(t, geom)
		regenT(t, main)
		c, err := ast.LoadCorpusFile(main)
		if err != nil {
			t.Fatal(err)
		}
		got, err := NewVM(c).EvalKernel(c.KernelMap()["dArea:"], []Value{FloatVal(2)})
		if err != nil {
			t.Fatal(err)
		}
		if g := got.AsF64(); g < 11.99 || g > 12.01 {
			t.Fatalf("dArea: = %v, want 12", g)
		}
		writeFileT(t, geom, "module Geom\narea: f32 r -> f32 [ <grad> r * r * 4.0 ]\n")
		wantLoadErr(t, main, "geom.grad.lam is out of date")
		regenT(t, geom)
		wantLoadErr(t, main, "main.grad.lam is out of date")
		regenT(t, main)
		if _, err := ast.LoadCorpusFile(main); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("pragma errors", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "e.lam")
		for _, tc := range []struct{ text, frag string }{
			{"module E\nsq: x [ <grad> x * x ]\n", "has <grad> but no types"},
			{"module E\nsq: f32 x [ x * x ]\n", "needs '-> ReturnType'"},
			{"module E\nmul: f32 x by: y -> f32 [ x * y ]\n", "every parameter needs a type"},
			{"module E\nkernel sq: f32 x -> f32 [ <grad wrt: y> x * x ]\n", "has no input \"y\""},
			{"module E\nkernel sq: f32 x -> f32 [ <grad fast> x * x ]\n", "unexpected \"fast\""},
			{"module E\nFloat >> cube -> f32 [ <grad> self * self * self ]\n", "add <grad self: Type>"},
		} {
			writeFileT(t, src, tc.text)
			if _, _, err := RegenerateGradSidecar(src); err == nil || !strings.Contains(err.Error(), tc.frag) {
				t.Errorf("%q: got %v, want error containing %q", tc.text, err, tc.frag)
			}
		}
	})
}
