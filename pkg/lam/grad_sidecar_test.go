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

grad 'Demo.norm:' in 'f32'.
grad 'kernel.sumSq:' split.
grad 'kernel.useVjp:'.

norm: x [ x * x ]

kernel sumSq: f32[N] xs -> f32 [ xs inject: 0.0 into: [ :a :x | a + (x * x) ] ]

"hand-written code that calls a generated VJP, itself differentiated by a later directive"
kernel useVjp: f32 x -> f32 [ | g | g := Demo norm: x vjp: 1.0. (g dX) * x ]
`

func TestGradSidecar(t *testing.T) {
	InitLamPrimitives()

	t.Run("generate, load, evaluate, regenerate", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "demo.lam")
		writeFileT(t, src, sidecarDemoSrc)

		wantLoadErr(t, src, "has grad directives but no gradient sidecar")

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
		writeFileT(t, src, strings.Replace(sidecarDemoSrc, "norm: x [ x * x ]", "norm: x [ x * x * x ]", 1))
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
grad 'Foo.norm2' in 'Foo'.
grad 'Foo.sum' in 'Foo'.
shape Foo { f32 x. f32 y }
Foo >> norm2 [ self x * self x + (self y * self y) ]
Foo >> sum [ self x + self y ]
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
grad 'kernel.sq:'.
kernel sq: f32 x -> f32 [ x * x ]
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

	t.Run("two directives with different names for one target coexist", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "v.lam")
		writeFileT(t, src, `module V
grad 'kernel.area:by:'.
grad 'kernel.area:by:' as 'areaA:by:vjp:' active '1,0' split.
kernel area: f32 w by: f32 h -> f32 [ w * h ]
`)
		regenT(t, src)
		c, err := ast.LoadCorpusFile(src)
		if err != nil {
			t.Fatal(err)
		}
		for _, sel := range []string{"area:by:vjp:", "areaA:by:vjp:", "areaAFwd:by:"} {
			if _, ok := c.KernelMap()[sel]; !ok {
				t.Errorf("kernel %q missing", sel)
			}
		}
	})

	t.Run("removing the directives removes the sidecar", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "r.lam")
		writeFileT(t, src, "module R\ngrad 'kernel.sq:'.\nkernel sq: f32 x -> f32 [ x * x ]\n")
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
		writeFileT(t, geom, "module Geom\ngrad 'Geom.area:' in 'f32'.\narea: r [ r * r * 3.0 ]\n")
		writeFileT(t, main, `module Main
import 'geom.lam'
grad 'kernel.twice:'.
kernel twice: f32 r -> f32 [ (Geom area: r) * 2.0 ]
kernel dArea: f32 r -> f32 [ (Geom area: r vjp: 1.0) dR ]
`)
		wantLoadErr(t, main, "geom.lam has grad directives but no gradient sidecar")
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
		writeFileT(t, geom, "module Geom\ngrad 'Geom.area:' in 'f32'.\narea: r [ r * r * 4.0 ]\n")
		wantLoadErr(t, main, "geom.grad.lam is out of date")
		regenT(t, geom)
		wantLoadErr(t, main, "main.grad.lam is out of date")
		regenT(t, main)
		if _, err := ast.LoadCorpusFile(main); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("directive errors", func(t *testing.T) {
		dir := t.TempDir()
		src := filepath.Join(dir, "e.lam")
		writeFileT(t, src, "module E\ngrad 'kernel.sq:' split\nkernel sq: f32 x -> f32 [ x * x ]\n")
		if _, _, err := RegenerateGradSidecar(src); err == nil || !strings.Contains(err.Error(), "must end with '.'") {
			t.Fatalf("missing '.': got %v", err)
		}
		writeFileT(t, src, "module E\ngrad 'kernel.nope:'.\nkernel sq: f32 x -> f32 [ x * x ]\n")
		if _, _, err := RegenerateGradSidecar(src); err == nil || !strings.Contains(err.Error(), "no kernel") {
			t.Fatalf("unknown target: got %v", err)
		}
	})
}
