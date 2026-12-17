package lam

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestPR10ReviewRegressions(t *testing.T) {
	InitLamPrimitives()

	// 1. PR #10 Comment #1: imported `.lam` file's declared `package` must match its import path.
	t.Run("package_declaration_matches_import_path", func(t *testing.T) {
		tmp := t.TempDir()
		if err := os.MkdirAll(filepath.Join(tmp, "lib"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(tmp, "lib", "a.lam"), []byte("package shared\ndef h(x) = x * 2.0\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(tmp, "lib", "b.lam"), []byte("package shared\ndef h(x) = x * 3.0\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		rootPath := filepath.Join(tmp, "root.lam")
		rootSrc := "package main\nimport lib.a.{h as ha}\nimport lib.b.{h as hb}\ndef f(a) = ha(a) + hb(a) * 10.0\n"
		if err := os.WriteFile(rootPath, []byte(rootSrc), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := ast.LoadScalaLamFile(rootPath)
		if err == nil || !strings.Contains(err.Error(), "declared 'package shared' does not match expected package") {
			t.Fatalf("expected package mismatch error on lib.a declaring package shared, got: %v", err)
		}
	})

	// 2. PR #10 Comment #2: reverse-mode AD on all-literal `solves` and top-level `val Root` at F64.
	t.Run("all_literal_solves_and_val_root_f64_ad", func(t *testing.T) {
		src := `
val Root = 2.0.sqrt.solves(1e-12) { s => s * s - 2.0 }
def k1(c) = c * Root
def k(c)  = c * (2.0).solves(1e-6) { s => s * s - 4.0 }
`
		c, err := ast.ParseScalaLam(src)
		if err != nil {
			t.Fatalf("ParseScalaLam: %v", err)
		}
		mm := c.ModuleMethodMap()
		f64Sh := ScalarShape(KindFloat64)

		for _, tc := range []struct {
			name     string
			wantVal  float64
			wantGrad float64
		}{
			{"main.k1", 2.0 * math.Sqrt2, math.Sqrt2},
			{"main.k", 4.0, 2.0},
		} {
			md := mm[tc.name]
			got := evalScalaBodyAllBackends(t, c, md.Body, md.Params, []Value{Float64Val(2.0)}, 1e-6)
			if math.Abs(got.AsF64()-tc.wantVal) > 1e-11 {
				t.Fatalf("%s(2.0) = %.15g, want %.15g", tc.name, got.AsF64(), tc.wantVal)
			}
			gr, err := DifferentiateBody(c, md.Body, md.Params, GradOptions{InShapes: []Shape{f64Sh}})
			if err != nil {
				t.Fatalf("DifferentiateBody(%s) at F64 failed: %v", tc.name, err)
			}
			gVal := evalScalaBodyAllBackends(t, c, gr.VJPBody, gr.ParamNames, []Value{Float64Val(2.0), Float64Val(1.0)}, 1e-6)
			if math.Abs(gVal.AsF64()-tc.wantGrad) > 1e-11 {
				t.Fatalf("%s VJP(2.0, 1.0) = %.15g, want %.15g", tc.name, gVal.AsF64(), tc.wantGrad)
			}
		}
	})

	// 3. PR #10 Comment #3: `.lay`-only method names allowed on user case class fields & methods, rejected otherwise.
	t.Run("lay_stage_names_on_user_fields_and_methods", func(t *testing.T) {
		src := `
case class Stats(sum, count)
case class Dim(rows, cols) {
  def fold = rows * cols
}
def f(a) = {
  val s = Stats(a, 2.0)
  val d = Dim(3.0, 4.0)
  (s.sum / s.count) + d.fold
}
`
		c, err := ast.ParseScalaLam(src)
		if err != nil {
			t.Fatalf("ParseScalaLam failed on user Stats(sum, count) / Dim(rows, cols): %v", err)
		}
		md := c.ModuleMethodMap()["main.f"]
		got := evalScalaBodyAllBackends(t, c, md.Body, md.Params, []Value{Float64Val(6.0)}, 1e-6)
		if math.Abs(got.AsF64()-15.0) > 1e-12 {
			t.Fatalf("f(6.0) = %.15g, want 15.0", got.AsF64())
		}

		// Calling `.sum` on an Arr in `.lam` when no shape has `sum` must still explain `.lay` stage restriction:
		badC, err := ast.ParseScalaLam("def bad(x) = Arr(x, x).sum\n")
		if err != nil {
			// Load-time rejection when no shape defines `sum` is also acceptable if it cites `.lay`:
			if !strings.Contains(err.Error(), ".lay") {
				t.Fatalf("expected .lay diagnostic for Arr.sum in .lam, got: %v", err)
			}
		} else {
			badMD := badC.ModuleMethodMap()["main.bad"]
			_, vmErr := NewVM(badC).EvalBodyWithParams(badMD.Body, badMD.Params, []Value{Float64Val(1.0)})
			if vmErr == nil || !strings.Contains(vmErr.Error(), ".lay") {
				t.Fatalf("expected .lay diagnostic for Arr.sum on VM, got: %v", vmErr)
			}
			_, peErr := PartialEvalBody(badC, badMD.Body, false, Shape{}, badMD.Params, []Shape{ScalarShape(KindFloat64)}, PEOptions{})
			if peErr == nil || !strings.Contains(peErr.Error(), ".lay") {
				t.Fatalf("expected .lay diagnostic for Arr.sum in PartialEvalBody, got: %v", peErr)
			}
		}
	})

	// 4. PR #10 Comment #4: strict tuple arity enforcement across destructuring, untupled lambdas, `==`, and `if`/`select`.
	t.Run("strict_tuple_arity", func(t *testing.T) {
		rejectCases := []struct {
			name   string
			src    string
			inVals []Value
		}{
			{
				name:   "destructure_2_from_3_tuple",
				src:    "def f(a, b, c) = { val (x, y) = (a, b, c); x }",
				inVals: []Value{Float64Val(1), Float64Val(2), Float64Val(3)},
			},
			{
				name:   "destructure_3_from_nested_2_tuple",
				src:    "def f(a, b, c) = { val (x, y, z) = (a, (b, c)); z }",
				inVals: []Value{Float64Val(1), Float64Val(2), Float64Val(3)},
			},
			{
				name:   "eq_nested_2_tuple_vs_3_tuple",
				src:    "def f(a, b) = if ((a, (b, a)) == (a, b, a)) 1.0 else 0.0",
				inVals: []Value{Float64Val(1), Float64Val(2)},
			},
			{
				name:   "untupled_lambda_2_from_3_tuple",
				src:    "def f(a, b, c) = Arr((a, b, c)).map { (x, y) => x }(0)",
				inVals: []Value{Float64Val(1), Float64Val(2), Float64Val(3)},
			},
			{
				name:   "if_branch_nested_2_tuple_vs_3_tuple",
				src:    "def f(cond, a, b) = { val t = if (cond) (a, (b, a)) else (a, b, a); t._1 }",
				inVals: []Value{BoolVal(true), Float64Val(1), Float64Val(2)},
			},
		}
		for _, tc := range rejectCases {
			c, err := ast.ParseScalaLam(tc.src)
			if err != nil {
				t.Fatalf("%s: unexpected parse error: %v", tc.name, err)
			}
			md := c.ModuleMethodMap()["main.f"]
			inShapes := make([]Shape, len(tc.inVals))
			for i, iv := range tc.inVals {
				inShapes[i] = iv.Shape
			}
			if _, vmErr := NewVM(c).EvalBodyWithParams(md.Body, md.Params, tc.inVals); vmErr == nil {
				t.Fatalf("%s: expected VM tuple arity error, but succeeded", tc.name)
			}
			if _, peErr := PartialEvalBody(c, md.Body, false, Shape{}, md.Params, inShapes, PEOptions{}); peErr == nil {
				t.Fatalf("%s: expected PartialEvalBody tuple arity error, but succeeded", tc.name)
			}
		}
	})

	// 5. PR #10 Comment #5: all-literal `x` in `solves` with non-float (`I32`) or mixed-precision captures.
	t.Run("solves_literal_x_with_int_or_mixed_captures", func(t *testing.T) {
		src := `
def h2(c, n) = (3.0).solves(1e-4) { s => s - n.toF64 } + c
def hMixed(a32, b64) = (3.0).solves(1e-4) { s => if (a32 > 0.0.toF32) s - b64 else s - 2.0 * b64 }
`
		c, err := ast.ParseScalaLam(src)
		if err != nil {
			t.Fatalf("ParseScalaLam: %v", err)
		}
		mm := c.ModuleMethodMap()
		mdH2 := mm["main.h2"]
		got := evalScalaBodyAllBackends(t, c, mdH2.Body, mdH2.Params, []Value{Float64Val(1.0), IntVal(3)}, 1e-6)
		if math.Abs(got.AsF64()-4.0) > 1e-12 {
			t.Fatalf("h2(1.0, 3) = %.15g, want 4.0", got.AsF64())
		}

		mdMix := mm["main.hMixed"]
		gotMix := evalScalaBodyAllBackends(t, c, mdMix.Body, mdMix.Params, []Value{FloatVal(1.0), Float64Val(3.0)}, 1e-6)
		if math.Abs(gotMix.AsF64()-3.0) > 1e-12 {
			t.Fatalf("hMixed(1.0f, 3.0) = %.15g, want 3.0", gotMix.AsF64())
		}

		// Mixed-precision residual tuple `(F32, F64)` with polymorphic `(3.0, 3.0)` must produce a clear error:
		cBad, err := ast.ParseScalaLam("def bad(a32, b64) = (3.0, 3.0).solves(1e-4) { (x, y) => (x - a32, y - b64) }\n")
		if err != nil {
			t.Fatal(err)
		}
		mdBad := cBad.ModuleMethodMap()["main.bad"]
		_, peErr := PartialEvalBody(cBad, mdBad.Body, false, Shape{}, mdBad.Params,
			[]Shape{ScalarShape(KindFloat), ScalarShape(KindFloat64)}, PEOptions{})
		if peErr == nil || strings.Contains(peErr.Error(), "(f32), got f32") {
			t.Fatalf("expected clear mixed-precision error for (x - a32, y - b64), got: %v", peErr)
		}
	})

	// 6. PR #10 Comment #6: `resTol = +Inf` sets `FAULT_NONFINITE` only (never `NONFINITE | NOCONVERGE`) across all backends.
	t.Run("solves_infinite_tolerance_fault_mask", func(t *testing.T) {
		c, err := ast.ParseScalaLam("def inftol(c, big) = c.solves(big * big) { s => s - c }\n")
		if err != nil {
			t.Fatal(err)
		}
		md := c.ModuleMethodMap()["main.inftol"]
		assertScalaBodyFaultAllBackends(t, c, md.Body, md.Params, []Value{Float64Val(1.0), Float64Val(1e200)}, FaultNonFinite)
	})

	// 7. PR #10 Comment #7: `.lay`-only keywords (`grad`, `kernel`, `type`, `opaque`) are valid identifiers in `.lam`.
	t.Run("lay_keywords_as_lam_identifiers", func(t *testing.T) {
		src := `
case class V(type, x)
def step(kernel, opaque) = {
  val grad = kernel * 2.0 + opaque
  val v = V(grad, kernel)
  v.type + v.x
}
`
		c, err := ast.ParseScalaLam(src)
		if err != nil {
			t.Fatalf("expected grad/kernel/type/opaque to parse as ordinary identifiers in .lam, got: %v", err)
		}
		md := c.ModuleMethodMap()["main.step"]
		got := evalScalaBodyAllBackends(t, c, md.Body, md.Params, []Value{Float64Val(3.0), Float64Val(0.5)}, 1e-6)
		if math.Abs(got.AsF64()-9.5) > 1e-12 {
			t.Fatalf("step(3.0, 0.5) = %.15g, want 9.5", got.AsF64())
		}
	})

	// 8. PR #10 Review extra bug: top-level `val K` and `val Tab` first used inside `Arr(...).map { ... }` at F64 + AD,
	//    and §2.2 F64 literal range guard (`[1e-28, 1e35]`).
	t.Run("top_level_val_in_arr_map_and_f64_lit_range_guard", func(t *testing.T) {
		src := `
val K = 2.0
val Tab = Arr(0.1, 1.5)
def fScalar(x) = Arr(x, x).map { e => e * K }(1)
def fTabConst(x) = Arr(x, x).map { e => e * Tab(1) }(1)
def fTabDyn(x, i) = x + Tab(i)
`
		c, err := ast.ParseScalaLam(src)
		if err != nil {
			t.Fatalf("ParseScalaLam: %v", err)
		}
		mm := c.ModuleMethodMap()
		f64Sh := ScalarShape(KindFloat64)

		for _, tc := range []struct {
			name     string
			wantVal  float64
			wantGrad float64
		}{
			{"main.fScalar", 6.0, 2.0},
			{"main.fTabConst", 4.5, 1.5},
		} {
			md := mm[tc.name]
			got := evalScalaBodyAllBackends(t, c, md.Body, md.Params, []Value{Float64Val(3.0)}, 1e-6)
			if math.Abs(got.AsF64()-tc.wantVal) > 1e-12 {
				t.Fatalf("%s(3.0) = %.15g, want %.15g", tc.name, got.AsF64(), tc.wantVal)
			}
			gr, err := DifferentiateBody(c, md.Body, md.Params, GradOptions{InShapes: []Shape{f64Sh}})
			if err != nil {
				t.Fatalf("DifferentiateBody(%s) failed: %v", tc.name, err)
			}
			gVal := evalScalaBodyAllBackends(t, c, gr.VJPBody, gr.ParamNames, []Value{Float64Val(3.0), Float64Val(1.0)}, 1e-6)
			if math.Abs(gVal.AsF64()-tc.wantGrad) > 1e-12 {
				t.Fatalf("%s VJP = %.15g, want %.15g", tc.name, gVal.AsF64(), tc.wantGrad)
			}
		}

		// Verify dynamic index into `Tab` at F64 preserves true F64 `0.1` (not F32-rounded `0.10000000149011612`):
		mdDyn := mm["main.fTabDyn"]
		gotDyn := evalScalaBodyAllBackends(t, c, mdDyn.Body, mdDyn.Params, []Value{Float64Val(-0.624999999), IntVal(0)}, 1e-12)
		wantDyn := -0.624999999 + 0.1
		if math.Abs(gotDyn.AsF64()-wantDyn) > 1e-14 {
			t.Fatalf("fTabDyn(-0.624999999, 0) lost F64 literal precision: got %.17g, want %.17g", gotDyn.AsF64(), wantDyn)
		}

		// Verify §2.2 literal range guard rejects out-of-[1e-28, 1e35] literals specialized to F64:
		for _, badSrc := range []string{
			"def bad(a) = a * 1e36 * 1e-36\n",
			"def bad(a) = a * 1e-40 * 1e40\n",
			"def bad(a) = (1e36 * 1e-36) * a\n",
		} {
			cBad, err := ast.ParseScalaLam(badSrc)
			if err != nil {
				continue
			}
			mdBad := cBad.ModuleMethodMap()["main.bad"]
			_, peErr := PartialEvalBody(cBad, mdBad.Body, false, Shape{}, mdBad.Params, []Shape{f64Sh}, PEOptions{})
			if peErr == nil || !strings.Contains(peErr.Error(), "1e-28") {
				t.Fatalf("expected §2.2 F64 literal range guard on %q, got: %v", badSrc, peErr)
			}
		}
	})
}

func TestPR10SecondReviewRegressions(t *testing.T) {
	InitLamPrimitives()
	f64Sh := ScalarShape(KindFloat64)
	i32Sh := ScalarShape(KindInt)

	// 1. Natural geometry field names (`cos`, `sin`, `size`, `exp`) and indexing an `Arr` field named `rows`.
	t.Run("field_names_and_rows_field_indexing", func(t *testing.T) {
		src := `
case class Rot(cos, sin)
case class Panel(size, w)
case class Fl(mant, exp)
case class W(rows) {
  def at(i) = rows(i)
}
def check(x, i) = {
  val r = Rot(0.6, 0.8)
  val p = Panel(4.0, 0.5)
  val f = Fl(1.5, 2.0)
  val w = W(Arr(10.0, 20.0, 30.0))
  x * (r.cos + r.sin) + p.size * p.w + f.mant * f.exp + w.at(i)
}
`
		c, err := ast.ParseScalaLam(src)
		if err != nil {
			t.Fatalf("ParseScalaLam failed on Rot/Panel/Fl/W: %v", err)
		}
		md := c.ModuleMethodMap()["main.check"]
		got := evalScalaBodyAllBackends(t, c, md.Body, md.Params, []Value{Float64Val(2.0), IntVal(1)}, 1e-12)
		want := 2.0*(0.6+0.8) + 4.0*0.5 + 1.5*2.0 + 20.0
		if math.Abs(got.AsF64()-want) > 1e-12 {
			t.Fatalf("check(2.0, 1) = %.15g, want %.15g", got.AsF64(), want)
		}
	})

	// 2. Literal `solves` whose residual captures only I32/Bool promoted to F64 across all backends + AD.
	t.Run("literal_solves_with_int_capture_at_f64", func(t *testing.T) {
		src := `
def h3(c, n) = (3.0).solves(1e-4) { s => s - n } * c
`
		c, err := ast.ParseScalaLam(src)
		if err != nil {
			t.Fatalf("ParseScalaLam: %v", err)
		}
		md := c.ModuleMethodMap()["main.h3"]
		got := evalScalaBodyAllBackends(t, c, md.Body, md.Params, []Value{Float64Val(2.5), IntVal(3)}, 1e-12)
		if math.Abs(got.AsF64()-7.5) > 1e-12 {
			t.Fatalf("h3(2.5, 3) = %.15g, want 7.5", got.AsF64())
		}
		gr, err := DifferentiateBody(c, md.Body, md.Params, GradOptions{InShapes: []Shape{f64Sh, i32Sh}})
		if err != nil {
			t.Fatalf("DifferentiateBody(h3) failed: %v", err)
		}
		gVal := evalScalaBodyAllBackends(t, c, gr.VJPBody, gr.ParamNames, []Value{Float64Val(2.5), IntVal(3), Float64Val(1.0)}, 1e-12)
		if math.Abs(gVal.AsF64()-3.0) > 1e-12 {
			t.Fatalf("h3 VJP = %.15g, want 3.0", gVal.AsF64())
		}
	})

	// 3. Runtime-indexed polymorphic tables under unary/binary ops and struct/tuple elements at F64.
	t.Run("runtime_indexed_poly_table_unary_and_struct_f64", func(t *testing.T) {
		src := `
case class G(w, scale)
val Tab = Arr(0.1, 0.25, 0.3)
val Gs  = Arr(G(0.1, 1.0), G(0.3, 0.5))
def fNeg(x, i)  = (-Tab(i) * x + 0.1) * 1000000000.0
def fSqrt(x, i) = Tab(i).sqrt * x
def fGs(x, i)   = (Gs(i).w * x - 0.3) * 1000000000.0
`
		c, err := ast.ParseScalaLam(src)
		if err != nil {
			t.Fatalf("ParseScalaLam: %v", err)
		}
		mm := c.ModuleMethodMap()

		mdNeg := mm["main.fNeg"]
		gotNeg := evalScalaBodyAllBackends(t, c, mdNeg.Body, mdNeg.Params, []Value{Float64Val(1.0), IntVal(0)}, 1e-6)
		if math.Abs(gotNeg.AsF64()) > 1e-4 {
			t.Fatalf("fNeg(1.0, 0) rounded Tab(0) to F32: got %.15g, want 0", gotNeg.AsF64())
		}

		mdSqrt := mm["main.fSqrt"]
		gotSqrt := evalScalaBodyAllBackends(t, c, mdSqrt.Body, mdSqrt.Params, []Value{Float64Val(3.0), IntVal(1)}, 1e-12)
		if math.Abs(gotSqrt.AsF64()-1.5) > 1e-12 {
			t.Fatalf("fSqrt(3.0, 1) = %.15g, want 1.5", gotSqrt.AsF64())
		}

		mdGs := mm["main.fGs"]
		gotGs := evalScalaBodyAllBackends(t, c, mdGs.Body, mdGs.Params, []Value{Float64Val(1.0), IntVal(1)}, 1e-6)
		if math.Abs(gotGs.AsF64()) > 1e-4 {
			t.Fatalf("fGs(1.0, 1) rounded Gs(1).w to F32: got %.15g, want 0", gotGs.AsF64())
		}
	})

	// 4. VM applies the same §2.2 literal range check as compiled backends (`x + 1e-30` at F64).
	t.Run("vm_enforces_scala_literal_range_check", func(t *testing.T) {
		c, err := ast.ParseScalaLam("def bad(x) = x + 1e-30\n")
		if err != nil {
			t.Fatalf("ParseScalaLam: %v", err)
		}
		md := c.ModuleMethodMap()["main.bad"]
		_, vmErr := NewVM(c).EvalMethod(md, []Value{Float64Val(1.0)})
		if vmErr == nil || !strings.Contains(vmErr.Error(), "1e-28") {
			t.Fatalf("expected VM to reject x + 1e-30 at F64 with [1e-28, 1e35] range error, got: %v", vmErr)
		}
	})

	// 5. Unified k-tuple AD: `if` branch saving >= 3 values and 3-tuple input parameters.
	t.Run("unified_ktuple_ad_if_tape_and_triple_param", func(t *testing.T) {
		src := `
def ifSave3(e, k) = if (e > 0.0) e * k * e else e * k
def tripleMul(p, x) = p._1 * p._2 * p._3 * x
`
		c, err := ast.ParseScalaLam(src)
		if err != nil {
			t.Fatalf("ParseScalaLam: %v", err)
		}
		mm := c.ModuleMethodMap()

		mdIf := mm["main.ifSave3"]
		grIf, err := DifferentiateBody(c, mdIf.Body, mdIf.Params, GradOptions{InShapes: []Shape{f64Sh, f64Sh}})
		if err != nil {
			t.Fatalf("DifferentiateBody(ifSave3) failed: %v", err)
		}
		gIf := evalScalaBodyAllBackends(t, c, grIf.VJPBody, grIf.ParamNames, []Value{Float64Val(2.0), Float64Val(3.0), Float64Val(1.0)}, 1e-12)
		if math.Abs(gIf.Left.AsF64()-12.0) > 1e-12 || math.Abs(gIf.Right.AsF64()-4.0) > 1e-12 {
			t.Fatalf("ifSave3 VJP = (%v, %v), want (12, 4)", gIf.Left.AsF64(), gIf.Right.AsF64())
		}

		tripleSh := TupleShape([]Shape{f64Sh, f64Sh, f64Sh})
		mdTr := mm["main.tripleMul"]
		grTr, err := DifferentiateBody(c, mdTr.Body, mdTr.Params, GradOptions{InShapes: []Shape{tripleSh, f64Sh}})
		if err != nil {
			t.Fatalf("DifferentiateBody(tripleMul) failed: %v", err)
		}
		if grTr.GradShapes[0].TupleArity != 3 {
			t.Fatalf("expected 3-tuple cotangent TupleArity=3, got %d (%s)", grTr.GradShapes[0].TupleArity, grTr.GradShapes[0].String())
		}
		pVal, err := TupleVal([]Value{Float64Val(2.0), Float64Val(3.0), Float64Val(5.0)})
		if err != nil {
			t.Fatal(err)
		}
		gTr := evalScalaBodyAllBackends(t, c, grTr.VJPBody, grTr.ParamNames, []Value{pVal, Float64Val(7.0), Float64Val(1.0)}, 1e-12)
		dp := *gTr.Left
		dx := gTr.Right.AsF64()
		if math.Abs(dp.Left.AsF64()-105.0) > 1e-12 ||
			math.Abs(dp.Right.Left.AsF64()-70.0) > 1e-12 ||
			math.Abs(dp.Right.Right.AsF64()-42.0) > 1e-12 ||
			math.Abs(dx-30.0) > 1e-12 {
			t.Fatalf("tripleMul VJP = (%s, %v), want ((105, 70, 42), 30)", dp.String(), dx)
		}
	})
}
