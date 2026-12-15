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
Float >> cube -> Float [ <grad> self * self * self ]
Int >> twice -> i32 [ <grad> self * 2 ]
shape Mesh[C] { f32[C] vals }
Mesh >> total -> f32 [ <grad> self vals inject: 0.0 into: [ :a :x | a + x ] ]
kernel dCube: f32 x -> f32 [ (x cubeVjp: 1.0) dSelf ]
kernel dMesh: f32[N] xs -> f32[N] [ ((Mesh vals: xs) totalVjp: 1.0) dSelf vals ]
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

	t.Run("a Float ply gets one gradient that is right at f32 and at f64", func(t *testing.T) {
		bodies := []string{
			"(s * s * 0.5) sin + (s sqrt)",
			"(s > 1.0) ifTrue: [ s * s ] ifFalse: [ s * 0.25 ]",
			"(4 iota) inject: 0.0 into: [ :acc :i | acc + (s * (i + 1)) ]",
			"((4 iota) collect: [ :i | s * s + i ]) inject: 0.0 into: [ :acc :e | acc + e ]",
			"(s > 2.0) select: (s exp) else: (1.0 / s)",
			"| t | t := { s * 2.0. s cos }. (V2 fromTuple: t) x * 3.0",
			"((3 iota) scan: 1.0 into: [ :acc :i | acc * s ]) at: 2",
			"(s * 0.1) sin * ((s > 0.0) ifTrue: [ 0.1 ] ifFalse: [ 0.2 ])",
		}
		var sb strings.Builder
		sb.WriteString("module G\nshape V2 { Float x. Float y }\n")
		for i, b := range bodies {
			n := string(rune('a' + i))
			sb.WriteString("p" + n + ": Float s -> Float [ <grad split> " + b + " ]\n")
			for _, prec := range []string{"f32", "f64"} {
				one := "1.0"
				if prec == "f64" {
					one = "1.0 f64"
				}
				sb.WriteString("q" + n + prec + ": " + prec + " s -> " + prec + " [ <grad> " + b + " ]\n")
				sb.WriteString("kernel poly" + n + prec + ": " + prec + " s -> " + prec + " [ (G p" + n + ": s vjp: " + one + ") dS ]\n")
				sb.WriteString("kernel pin" + n + prec + ": " + prec + " s -> " + prec + " [ (G q" + n + prec + ": s vjp: " + one + ") dS ]\n")
				sb.WriteString("kernel split" + n + prec + ": " + prec + " s -> " + prec + " [ | o tp | { o. tp } := G p" + n + "Fwd: s. (tp bwd: " + one + ") dS ]\n")
			}
		}
		dir := t.TempDir()
		src := filepath.Join(dir, "g.lam")
		writeFileT(t, src, sb.String())
		sc := regenT(t, src)
		if strings.Contains(readFileT(t, sc)[:strings.Index(readFileT(t, sc), "qaf32")], "f32") {
			t.Error("the generic gradient of pa still mentions f32")
		}
		c, err := ast.LoadCorpusFile(src)
		if err != nil {
			t.Fatal(err)
		}
		eval := func(sel string, in Value) float64 {
			t.Helper()
			kd, ok := c.KernelMap()[sel]
			if !ok {
				t.Fatalf("kernel %s missing", sel)
			}
			v, err := NewVM(c).EvalKernel(kd, []Value{in})
			if err != nil {
				t.Fatalf("%s: %v", sel, err)
			}
			return v.AsF64()
		}
		for i, b := range bodies {
			n := string(rune('a' + i))
			for _, x := range []float64{0.75, 2.5} {
				for _, prec := range []string{"f32", "f64"} {
					in, tol := FloatVal(float32(x)), 1e-5
					if prec == "f64" {
						in, tol = Float64Val(x), 1e-12
					}
					want := eval("pin"+n+prec+":", in)
					for _, k := range []string{"poly", "split"} {
						got := eval(k+n+prec+":", in)
						if d := got - want; d > tol*(1+absF(want)) || -d > tol*(1+absF(want)) {
							t.Errorf("%s at %s, x=%v: %s gradient %v, pinned gradient %v", b, prec, x, k, got, want)
						}
					}
				}
			}
		}
		// The generic gradient also compiles at f64 on the C backend.
		vmAndC(t, "polyaf64", c, "polyaf64:", []Value{Float64Val(0.75)})
		vmAndC(t, "polygf64", c, "polygf64:", []Value{Float64Val(0.75)})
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
			{"module E\nArray >> total -> f32 [ <grad> self inject: 0.0 into: [ :a :x | a + x ] ]\n", "not supported on Array plies"},
			{"module E\nmix: Float a with: f32 b -> Float [ <grad> a * b ]\n", "mixes Float with f32"},
			{"module E\nFloat >> cube -> Float [ <grad self: f32> self * self * self ]\n", "unexpected \"self:\""},
		} {
			writeFileT(t, src, tc.text)
			if _, _, err := RegenerateGradSidecar(src); err == nil || !strings.Contains(err.Error(), tc.frag) {
				t.Errorf("%q: got %v, want error containing %q", tc.text, err, tc.frag)
			}
		}
	})
}

func absF(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
