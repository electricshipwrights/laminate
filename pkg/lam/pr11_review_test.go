package lam

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestPR11ReviewRegressions(t *testing.T) {
	InitLamPrimitives()

	// 1. PR #11 Comment #1: Elaboration of top-level call arguments (`dbl(dbl(b))`, `h(a, 0.1)`, `h(a.sum)`,
	//    `h(g(a))`, `f(S(b, 1))`, and exact F64 literal precision `w(0.1, b)` across VM, C, c-emu, Metal).
	t.Run("call_argument_elaboration_and_f64_literal_precision", func(t *testing.T) {
		lamSrc := `
package p
def lamAdd(x, y) = x + y
case class Box(v) {
  def scale(k) = v * k
}
`
		laySrc := `
package p
case class S[T: Float](x: T, n: I32)

def dbl[N](x: Buf[F64, N]): Buf[F64, N] = x.map { v => v * 2.0 }
def h(x: F64, y: F64): F64 = x + y
def h1(x: F64): F64 = x * 3.0
def gGen[T: Float](x: T): T = x * 2.0
def hGen[T: Float](x: T): T = x + 1.0
def takeS(s: S[F64]): F64 = s.x + s.n.toF64
def w(s: F64, b: F64): F64 = s.toF64 * b

kernel def runAll[N](xs: Buf[F64, N], a: F64, b: F64): (Buf[F64, N], F64, F64) = {
  val d4 = dbl(dbl(xs))
  val s1 = h(a, 0.1) + h1(xs.sum) + hGen(gGen(a)) + takeS(S(b, 1))
  val s2 = lamAdd(a, 0.1) + Box(a).scale(0.1)
  val exactProd = w(0.1, b)
  (d4, s1 + s2, exactProd)
}
`
		c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
		if err != nil {
			t.Fatalf("ParseScalaLayWithCompanion failed: %v", err)
		}
		plan, err := LowerLayKernel(c, c.KernelMap()["runAll"])
		if err != nil {
			t.Fatalf("LowerLayKernel failed: %v", err)
		}
		inBuf, _ := ArrayVal([]Value{Float64Val(1.0), Float64Val(2.0)})
		bVal := -0.624999999
		outs := runScalaLay4Backends(t, plan, nil, [][]Value{{inBuf, Float64Val(1.5), Float64Val(bVal)}}, 1e-13, 1e-13)
		// `outs[0]` is a 3-tuple `(d4, s1+s2, exactProd)`:
		rPair := *outs[0].Right
		exactGot := rPair.Right.AsF64()
		exactWant := 0.1 * bVal
		if math.Abs(exactGot-exactWant) > 1e-15 {
			t.Fatalf("w(0.1, %.10f) rounded literal to F32: got %.17g, want %.17g", bVal, exactGot, exactWant)
		}
	})

	// 2. PR #11 Comment #2: Root `.lay` `val Scale` must NOT overwrite imported `.lam` `val Scale`
	//    (and imported package declarations must match import paths).
	t.Run("root_lay_val_does_not_overwrite_imported_lam_val", func(t *testing.T) {
		tmp := t.TempDir()
		if err := os.WriteFile(filepath.Join(tmp, "q.lam"), []byte("package q\nval Scale = 2.0\ndef scaled(x) = x * Scale\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		probePath := filepath.Join(tmp, "probe.lay")
		probeSrc := `
package main
import q as qq
val Scale: F64 = 100.0
kernel def k(a: F64): (F64, F64) = (qq.scaled(a), a * Scale)
`
		if err := os.WriteFile(probePath, []byte(probeSrc), 0o644); err != nil {
			t.Fatal(err)
		}
		c, err := ast.LoadScalaLayFile(probePath)
		if err != nil {
			t.Fatalf("LoadScalaLayFile: %v", err)
		}
		plan, err := LowerLayKernel(c, c.KernelMap()["k"])
		if err != nil {
			t.Fatalf("LowerLayKernel: %v", err)
		}
		outs := runScalaLay4Backends(t, plan, nil, [][]Value{{Float64Val(-0.625)}}, 1e-12, 1e-12)
		gotScaled := outs[0].Left.AsF64()
		gotRoot := outs[0].Right.AsF64()
		if math.Abs(gotScaled - -1.25) > 1e-12 || math.Abs(gotRoot - -62.5) > 1e-12 {
			t.Fatalf("k(-0.625) = (%.15g, %.15g), want (-1.25, -62.5)", gotScaled, gotRoot)
		}

		// Also verify `.lay` loader rejects mismatched package declaration on imported files:
		if err := os.WriteFile(filepath.Join(tmp, "badpkg.lam"), []byte("package wrong\ndef f(x) = x\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		badProbe := filepath.Join(tmp, "badprobe.lay")
		if err := os.WriteFile(badProbe, []byte("package main\nimport badpkg.*\nkernel def k(a: F64): F64 = f(a)\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := ast.LoadScalaLayFile(badProbe); err == nil || !strings.Contains(err.Error(), "wrong") {
			t.Fatalf("expected package mismatch error on badpkg.lam declaring package wrong, got: %v", err)
		}
	})

	// 3. PR #11 Comment #3: Polymorphic, direct, and mutual recursion in `.lay` rejected immediately with `file:line:col`.
	t.Run("polymorphic_and_mutual_recursion_rejected", func(t *testing.T) {
		cases := []struct {
			name     string
			src      string
			wantLine string
		}{
			{
				name: "polymorphic_recursion",
				src: `package p
def f[T: Val](x: T, n: I32): I32 = f((x, x), n)
kernel def k(a: F64): I32 = f(a, 1)
`,
				wantLine: ":2:",
			},
			{
				name: "mutual_generic_recursion",
				src: `package p
def f[T: Float](x: T): T = g(x)
def g[T: Float](x: T): T = f(x)
kernel def k(a: F64): F64 = f(a)
`,
				wantLine: ":3:",
			},
		}
		for _, tc := range cases {
			_, err := ast.ParseScalaLay(tc.src)
			if err == nil || !strings.Contains(err.Error(), "recursive") || !strings.Contains(err.Error(), tc.wantLine) {
				t.Fatalf("%s: expected located recursion error (%s), got: %v", tc.name, tc.wantLine, err)
			}
		}
	})

	// 4. PR #11 Comment #4: `.lam` constants (`val Tenth = 0.1`, `val Tab = Arr(...)`) and literal-only `.lam` functions at F64.
	t.Run("lam_constants_and_literal_only_defs_at_f64", func(t *testing.T) {
		lamSrc := `
package p
val Tenth = 0.1
val Tab = Arr(0.1, 0.2, 0.3)
def w(x, i) = x * Tab(i)
def tenthFn(i) = if (i > 0) 0.1 else 0.2
`
		laySrc := `
package p
kernel def k[N](a: Buf[F64, N]): (Buf[F64, N], Buf[F64, N], Buf[F64, N]) = {
  val b1 = a.map { x => Tenth }
  val b2 = a.map { x => w(x, 0) }
  val b3 = a.map { x => tenthFn(1) }
  (b1, b2, b3)
}
`
		c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
		if err != nil {
			t.Fatalf("ParseScalaLayWithCompanion: %v", err)
		}
		plan, err := LowerLayKernel(c, c.KernelMap()["k"])
		if err != nil {
			t.Fatalf("LowerLayKernel: %v", err)
		}
		inBuf, _ := ArrayVal([]Value{Float64Val(-0.624999999), Float64Val(2.0)})
		outs := runScalaLay4Backends(t, plan, nil, [][]Value{{inBuf}}, 1e-13, 1e-13)
		b1 := *outs[0].Left
		rest := *outs[0].Right
		b2 := *rest.Left
		b3 := *rest.Right
		if math.Abs(b1.Elems[0].AsF64()-0.1) > 1e-15 {
			t.Fatalf("b1[0] = %.17g, want 0.1", b1.Elems[0].AsF64())
		}
		if math.Abs(b2.Elems[0].AsF64()-(-0.624999999*0.1)) > 1e-15 {
			t.Fatalf("b2[0] = %.17g, want %.17g", b2.Elems[0].AsF64(), -0.624999999*0.1)
		}
		if math.Abs(b3.Elems[0].AsF64()-0.1) > 1e-15 {
			t.Fatalf("b3[0] = %.17g, want 0.1", b3.Elems[0].AsF64())
		}
	})

	// 5. PR #11 Comment #5 & user `h_lay_F64` non-collision: generic operator extensions at both F32 and F64 + `.sum`.
	t.Run("operator_extension_monomorphization_and_user_name_disambiguation", func(t *testing.T) {
		lamSrc := `
package p
case class V2(x, y)
`
		laySrc := `
package p
extension [T: Float](a: V2[T]) {
  def +(o: V2[T]): V2[T] = V2(a.x + o.x + 0.1, a.y + o.y)
  def unary_- : V2[T] = V2(-a.x, -a.y)
}

def h_lay_F64(x: F64): F64 = x + 100.0
def h[T: Float](x: T): T = x * 2.0

kernel def k[N](vs64: Buf[V2[F64], N], a32: F32, a64: F64): (F32, F64, F64) = {
  val s32 = (V2(a32, 1.0f) + (-V2(0.5f, 0.25f))).x
  val s64 = (V2(a64, 1.0) + V2(0.5, 0.25)).x + vs64.sum.x
  val disamb = h(a64) + h_lay_F64(a64)
  (s32, s64, disamb)
}
`
		c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
		if err != nil {
			t.Fatalf("ParseScalaLayWithCompanion: %v", err)
		}
		plan, err := LowerLayKernel(c, c.KernelMap()["k"])
		if err != nil {
			t.Fatalf("LowerLayKernel: %v", err)
		}
		v2Sh := NominalShapeWithPrec("V2", "f64", nil, []string{"x", "y"}, []Shape{ScalarShape(KindFloat64), ScalarShape(KindFloat64)})
		sv0, _ := ShapeVal(v2Sh, []Value{Float64Val(1.0), Float64Val(2.0)})
		sv1, _ := ShapeVal(v2Sh, []Value{Float64Val(3.0), Float64Val(4.0)})
		vBuf, _ := ArrayVal([]Value{sv0, sv1})
		outs := runScalaLay4Backends(t, plan, nil, [][]Value{{vBuf, FloatVal(2.0), Float64Val(2.0)}}, 1e-6, 1e-6)
		disamb := outs[0].Right.Right.AsF64()
		if math.Abs(disamb-106.0) > 1e-12 {
			t.Fatalf("h(2.0) + h_lay_F64(2.0) = %.15g, want 106.0", disamb)
		}
	})

	// 6. PR #11 Comment #6, #7, #8 & smaller items: clean `%w` diagnostics, `id(i) * 2.0` arg-first inference,
	//    float `%` rejection, stage-in-closure rejection, tuple `.sum`, concrete-struct `.toF64`, and `unzipToBuf` tuple capture.
	t.Run("diagnostics_arg_first_inference_tuple_sum_struct_cast_and_unzip_capture", func(t *testing.T) {
		// Comment #6: no `%!w(...)` in call-argument diagnostic
		_, err := ast.ParseScalaLay("package p\ndef h(n: I32): I32 = n\nkernel def k(x: F64): I32 = h(x)\n")
		if err == nil || strings.Contains(err.Error(), "%!w") {
			t.Fatalf("expected clean type mismatch error without '%%!w', got: %v", err)
		}

		// Comment #8: float `%` rejected in typechecker with location
		_, err = ast.ParseScalaLay("package p\nkernel def k(a: F64): F64 = a % 0.5\n")
		if err == nil || !strings.Contains(err.Error(), "I32") || !strings.Contains(err.Error(), ":2:") {
			t.Fatalf("expected located I32 error for float '%%', got: %v", err)
		}

		// Stage code inside closure rejected in typechecker with location:
		for _, badLay := range []string{
			"package p\ndef tot[N](b: Buf[F64, N]): F64 = b.sum\nkernel def k[N](a: Buf[F64, N]): Buf[F64, N] = a.map { x => x + tot(a) }\n",
			"package p\ndef h(x: F64, y: F64): F64 = x + y\nkernel def k[N](a: Buf[F64, N]): Buf[F64, N] = { val v = a.view; a.map { x => h(x, v.sum + 0.0) } }\n",
		} {
			if _, sErr := ast.ParseScalaLay(badLay); sErr == nil || !strings.Contains(sErr.Error(), ":3:") {
				t.Fatalf("expected located stratification error on %q, got: %v", badLay, sErr)
			}
		}

		// Comment #7 (`id(i) * 2.0`), tuple `.sum`, concrete-layout `.toF64`, pure `.lay` `def` in closure, & `t._1(i)` capture:
		laySrc := `
package p
case class P(x: F32, n: I32)
case class SG[T: Float](x: T, n: I32)

def id[T: Val](x: T): T = x
def ax(d: F64, x: F64, y: F64): F64 = d * x + y

kernel def k[N](xs: Buf[F64, N], p: P, sg: SG[F32], idx: I32): (Buf[F64, N], F64) = {
  val t = xs.view.map { x => (x, x * 2.0) }.unzipToBuf
  val ts = xs.view.map { x => (x, 1) }.sum
  val p64 = p.toF64
  val sg64: SG[F64] = sg.toF64
  val out = (0 until N).map { i => ax(2.0, t._1(i), t._2(i)) }.toBuf
  val sc = id(idx) * 2.0 + ts._1 + ts._2.toF64 + p64.x + p64.n.toF64 + sg64.x + sg64.n.toF64
  (out, sc)
}
`
		c, err := ast.ParseScalaLay(laySrc)
		if err != nil {
			t.Fatalf("ParseScalaLay: %v", err)
		}
		plan, err := LowerLayKernel(c, c.KernelMap()["k"])
		if err != nil {
			t.Fatalf("LowerLayKernel: %v", err)
		}
		xBuf, _ := ArrayVal([]Value{Float64Val(1.5), Float64Val(2.5)})
		pVal, _ := ShapeVal(NominalShape("P", nil, []string{"x", "n"}, []Shape{ScalarShape(KindFloat), ScalarShape(KindInt)}), []Value{FloatVal(0.5), IntVal(3)})
		sgVal, _ := ShapeVal(NominalShape("SG_lay_F32", nil, []string{"x", "n"}, []Shape{ScalarShape(KindFloat), ScalarShape(KindInt)}), []Value{FloatVal(1.25), IntVal(4)})
		outs := runScalaLay4Backends(t, plan, nil, [][]Value{{xBuf, pVal, sgVal, IntVal(5)}}, 1e-6, 1e-6)
		// sc = 5*2.0 + (1.5+2.5) + 2 + 0.5 + 3 + 1.25 + 4 = 10 + 4 + 2 + 3.5 + 5.25 = 24.75
		gotSc := outs[0].Right.AsF64()
		if math.Abs(gotSc-24.75) > 1e-12 {
			t.Fatalf("sc = %.15g, want 24.75", gotSc)
		}
	})
}
