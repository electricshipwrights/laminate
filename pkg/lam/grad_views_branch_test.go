package lam

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func floatLeafMask(s Shape, out *[]bool) {
	switch s.Kind {
	case KindZeroCot:
		// 0 slots
	case KindFloat:
		*out = append(*out, true)
	case KindInt, KindBool:
		*out = append(*out, false)
	case KindPair:
		floatLeafMask(*s.Left, out)
		floatLeafMask(*s.Right, out)
	case KindShape:
		for _, sl := range s.SlotShapes {
			floatLeafMask(sl, out)
		}
	case KindArray:
		for i := 0; i < s.ArrayLen; i++ {
			floatLeafMask(*s.Elem, out)
		}
	}
}

// TestGradSliceAtBranchIotaSelectionAndScan verifies reverse-mode AD across views, conditionals,
// captured arrays, additive/selection/scan-replayed folds, loops over `0 until K`, and `scan`
// against central finite differences on the VM, plus VM vs. compiled C99 parity of the VJP.
func TestGradSliceAtBranchIotaSelectionAndScan(t *testing.T) {
	InitLamPrimitives()
	arr := func(xs ...float32) Value {
		vs := make([]Value, len(xs))
		for i, x := range xs {
			vs[i] = FloatVal(x)
		}
		av, _ := ArrayVal(vs)
		return av
	}
	pairArr := func(xs ...[2]float32) Value {
		vs := make([]Value, len(xs))
		for i, x := range xs {
			vs[i], _ = PairVal(FloatVal(x[0]), FloatVal(x[1]))
		}
		av, _ := ArrayVal(vs)
		return av
	}
	rows := func(rs ...Value) Value {
		av, _ := ArrayVal(rs)
		return av
	}
	pairOf := func(a, b Value) Value {
		pv, _ := PairVal(a, b)
		return pv
	}

	// Parameters are bound to `x0`, `x1`, `x2` according to `len(ins)`.
	cases := []struct {
		name string
		src  string
		ins  []Value
		mask []bool
	}{
		{"at literal index", "val v = x0(2); v * v", []Value{arr(1, 2, 3, 4)}, nil},
		{"at runtime index", "val v = x0(x1); v * v", []Value{arr(1, 2, 3, 4), IntVal(1)}, nil},
		{"at pair element", "val (a, b) = x0(1); a * b", []Value{pairArr([2]float32{1, 2}, [2]float32{3, 4}, [2]float32{5, 6})}, nil},
		{"at used twice", "x0(0) * x0(3)", []Value{arr(1.5, 2, 3, -2)}, nil},
		{"slice interior", "x0.slice(1, 1).map { v => v * v }.foldLeft(0.0) { (s, e) => s + e }", []Value{arr(1, 2, 3, 4, 5)}, nil},
		{"slice head", "x0.slice(0, 3).map { v => v * v }.foldLeft(0.0) { (s, e) => s + e }", []Value{arr(1, 2, 3, 4, 5)}, nil},
		{"slice squared differences", "x0.slice(1, 0).zip(x0.slice(0, 1)).map { (a, b) => val d = a - b; d * d }.foldLeft(0.0) { (s, e) => s + e }", []Value{arr(1, 3, 2, 5, 4)}, nil},
		{"slice of slice", "x0.slice(1, 0).slice(1, 1).map { v => v * v * v }.foldLeft(0.0) { (s, e) => s + e }", []Value{arr(1, 2, 3, 4, 5)}, nil},
		{"slice then at", "val v = x0.slice(1, 1)(1); v * v", []Value{arr(1, 2, 3, 4, 5)}, nil},
		{"branch taken", "if (x0 > 0.0) x0 * x0 else x0 * -1.0", []Value{FloatVal(2)}, nil},
		{"branch not taken", "if (x0 > 0.0) x0 * x0 else x0 * -1.0", []Value{FloatVal(-3)}, nil},
		{"branch two inputs, T", "if (x0 > 0.0) x0 * x1 else x1 / x0", []Value{FloatVal(2), FloatVal(3)}, nil},
		{"branch two inputs, F", "if (x0 > 0.0) x0 * x1 else x1 / x0", []Value{FloatVal(-2), FloatVal(3)}, nil},
		{"branch arms reach different vars, T", "if (x0 > 0.0) x0 * x1 else x0.sin + x1", []Value{FloatVal(2), FloatVal(3)}, nil},
		{"branch arms reach different vars, F", "if (x0 > 0.0) x0 * x1 else x0.sin + x1", []Value{FloatVal(-2), FloatVal(3)}, nil},
		{"branch one arm without tape, T", "if (x0 > 0.0) x0 * 2.0 else x0 * x0", []Value{FloatVal(1.5)}, nil},
		{"branch one arm without tape, F", "if (x0 > 0.0) x0 * 2.0 else x0 * x0", []Value{FloatVal(-1.5)}, nil},
		{"branch no tapes", "if (x0 > 0.0) x0 * 2.0 else x0 * 3.0", []Value{FloatVal(-1.5)}, nil},
		{"branch result reused", "val r = if (x0 > 0.0) x0 * x0 else x0.sin; r * r", []Value{FloatVal(1.25)}, nil},
		{"nested branch", "if (x0 > 0.0) (if (x0 > 1.0) x0 * x0 else x0.sin) else x0 * -1.0", []Value{FloatVal(0.5)}, nil},
		{"branch inside map", "x0.map { v => if (v > 0.0) v * v else v * -1.0 }.foldLeft(0.0) { (s, e) => s + e }", []Value{arr(1, -2, 3, -4)}, nil},
		{"branch after at", "val a = x0(0); val b = x0(1); if (b > 0.0) a * b else a + b", []Value{arr(2, 3, 4)}, nil},
		{"iota weights", "x0.map { v => v * 2.0 }.zip(x0.zip(0 until 4).map { (v, i) => v * i }).map { (a, b) => a * b }.foldLeft(0.0) { (s, e) => s + e }", []Value{arr(1, 2, 3, 4)}, nil},
		// Captured arrays & inactive arrays:
		{"glm, beta active", "val preds = x0.map { row => row.zip(x1).map { (a, b) => a * b }.foldLeft(0.0) { (s, e) => s + e } }; preds.zip(x2).map { (p, y) => val d = p - y; d * d }.foldLeft(0.0) { (s, e) => s + e } * -0.5",
			[]Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3)), arr(0.5, -1), arr(1, 2, 3)}, []bool{false, true, false}},
		{"glm, X and beta active", "val preds = x0.map { row => row.zip(x1).map { (a, b) => a * b }.foldLeft(0.0) { (s, e) => s + e } }; preds.zip(x2).map { (p, y) => val d = p - y; d * d }.foldLeft(0.0) { (s, e) => s + e } * -0.5",
			[]Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3)), arr(0.5, -1), arr(1, 2, 3)}, []bool{true, true, false}},
		{"glm, all active", "val preds = x0.map { row => row.zip(x1).map { (a, b) => a * b }.foldLeft(0.0) { (s, e) => s + e } }; preds.zip(x2).map { (p, y) => val d = p - y; d * d }.foldLeft(0.0) { (s, e) => s + e } * -0.5",
			[]Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3)), arr(0.5, -1), arr(1, 2, 3)}, nil},
		{"captured (intercept, weights) in map", "x0.map { row => val (b0, ws) = x1; b0 + row.zip(ws).map { (a, b) => a * b }.foldLeft(0.0) { (s, e) => s + e } }.foldLeft(0.0) { (s, v) => s + v * v }",
			[]Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3)), pairOf(FloatVal(0.3), arr(0.5, -1))}, nil},
		{"captured array in additive fold, array inactive", "x0.foldLeft(0.0) { (acc, v) => acc + v * x1.foldLeft(0.0) { (s, w) => s + w * w } }",
			[]Value{arr(1, 2, 3), arr(0.5, -1)}, []bool{false, true}},
		{"inactive 2D array mapped, active scalar", "x0.map { row => row.foldLeft(0.0) { (s, e) => s + e } }.map { r => val p = r * x1; p * p }.foldLeft(0.0) { (s, e) => s + e }",
			[]Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3)), FloatVal(1.5)}, []bool{false, true}},
		// Non-additive general folds via `scan` replay:
		{"product", "x0.foldLeft(1.0) { (acc, v) => acc * v }", []Value{arr(1.5, -2, 0.5, 3)}, nil},
		{"product with a zero element", "x0.foldLeft(1.0) { (acc, v) => acc * v }", []Value{arr(1.5, 0, 0.5, 3)}, nil},
		{"decayed sum", "x0.foldLeft(0.0) { (acc, v) => acc * 0.9 + v }", []Value{arr(1, 2, 3, 4)}, nil},
		{"decayed max", "x0.foldLeft(-100.0) { (acc, v) => val d = acc * 0.9; select(d > v, d, v) }", []Value{arr(1, 4, 2, 3)}, nil},
		{"Horner polynomial, captured x", "x0.foldLeft(0.0) { (acc, c) => acc * x1 + c }", []Value{arr(1, -2, 0.5, 3), FloatVal(1.3)}, nil},
		{"fold with active initial value", "x0.foldLeft(x1) { (acc, v) => (acc * v).sin }", []Value{arr(1.5, -2, 0.5), FloatVal(0.7)}, nil},
		{"tuple state fold", "val (m, e) = x0.foldLeft((0.0, 0.0)) { (st, v) => val (s, d) = st; (s + v, d * 0.5 + v * v) }; m * e",
			[]Value{arr(1, 2, -1, 3)}, nil},
		// Fixed-count loops over `0 until K`:
		{"loop: four nested sines", "(0 until 4).foldLeft(x0) { (s, _) => s.sin }", []Value{FloatVal(0.8)}, nil},
		{"loop: Newton square root", "(0 until 6).foldLeft(x0) { (g, _) => (g + x0 / g) * 0.5 }", []Value{FloatVal(7)}, nil},
		{"loop: step index branch", "(0 until 3).foldLeft(x0) { (s, i) => if (i == 1) s.sin else s * s }", []Value{FloatVal(0.4)}, nil},
		{"loop: i32 index added to float", "(0 until 4).foldLeft(x0) { (s, i) => val u = s + i; u * u }", []Value{FloatVal(0.3)}, nil},
		{"loop: i32 index divided by state", "(0 until 4).foldLeft(x0) { (s, i) => (i + 1) / s }", []Value{FloatVal(0.8)}, nil},
		{"loop: select state over index", "(0 until 3).foldLeft(x0) { (s, i) => val m = select(s < 1.0, s, i); m * m }", []Value{FloatVal(0.9)}, nil},
		{"iota with local divisor", "val n = 4; (0 until 4).map { i => i + x0 / n }.foldLeft(0.0) { (s, v) => s + v }", []Value{FloatVal(3)}, nil},
		{"slice bounds routed through tuple destructuring", "val (a, b) = (2, 1); x0.slice(b, a).map { v => v * v }.foldLeft(0.0) { (s, v) => s + v }", []Value{arr(1, 2, 3, 4, 5)}, nil},
		{"map: gather from captured table", "x0.map { idx => val v = x1(idx); v * v }.foldLeft(0.0) { (s, v) => s + v }",
			[]Value{rows(IntVal(2), IntVal(0), IntVal(2)), arr(1.5, 2, -3)}, nil},
		// `scan` itself:
		{"scan: running sum", "x0.scan(0.0) { (s, v) => s + v }.map { v => v * v }.foldLeft(0.0) { (s, v) => s + v }", []Value{arr(1, 2, -1, 3)}, nil},
		{"scan: running product", "x0.scan(1.0) { (p, v) => p * v }.foldLeft(0.0) { (s, v) => s + v }", []Value{arr(1.5, -2, 0.5, 3)}, nil},
		{"scan: captured scale", "x0.scan(0.0) { (s, v) => (s + v * x1).sin }.foldLeft(0.0) { (s, v) => s + v }", []Value{arr(1, 2, -1, 3), FloatVal(0.6)}, nil},
		{"scan: one state read back", "x0.scan(1.0) { (p, v) => p * v }(2)", []Value{arr(1.5, -2, 0.5, 3)}, nil},
		// 2D arrays & array-returning `if/else`:
		{"at on 2D array", "val v = x0(1)(0); v * v", []Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3))}, nil},
		{"slice on 2D array", "val v = x0.slice(0, 1)(1)(0); v * v", []Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3))}, nil},
		{"branch arms returning arrays, T", "(if (x0(0) > 0.0) x0.map { v => v * v } else x0.map { v => v * 2.0 }).foldLeft(0.0) { (s, v) => s + v }", []Value{arr(1, 2, 3, 4)}, nil},
		{"branch arms returning arrays, F", "(if (x0(0) > 0.0) x0.map { v => v * v } else x0.map { v => v * 2.0 }).foldLeft(0.0) { (s, v) => s + v }", []Value{arr(-1, 2, 3, 4)}, nil},
		// Selection (`max`/`min`/argmax/range) folds:
		{"max", "x0.foldLeft(-100.0) { (acc, v) => select(acc > v, acc, v) }", []Value{arr(1, 4, 2, 3)}, nil},
		{"min", "val m = x0.foldLeft(100.0) { (acc, v) => select(acc < v, acc, v) }; m * m", []Value{arr(3, 4, -2, 5)}, nil},
		{"max of squares", "x0.foldLeft(-100.0) { (acc, v) => val q = v * v; select(acc > q, acc, q) }", []Value{arr(1, -4, 2, 3)}, nil},
		{"max, initial value wins", "x0.foldLeft(x1) { (acc, v) => select(acc > v, acc, v) }", []Value{arr(1, 4, 2, 3), FloatVal(7)}, nil},
		{"max, initial value loses", "val m = x0.foldLeft(x1) { (acc, v) => select(acc > v, acc, v) }; m * m", []Value{arr(1, 4, 2, 3), FloatVal(2)}, nil},
		{"max scaled by captured value", "x0.foldLeft(-100.0) { (acc, v) => val s = v * x1; select(acc > s, acc, s) }", []Value{arr(1, 4, 2, 3), FloatVal(1.5)}, nil},
		{"argmax value at largest key", "val (bk, bv) = x0.foldLeft((-100.0, 0.0)) { (acc, p) => val (ak, _) = acc; val (pk, _) = p; select(ak > pk, acc, p) }; bk * bv",
			[]Value{pairArr([2]float32{1, 5}, [2]float32{4, 6}, [2]float32{2, 7})}, nil},
		{"last positive element", "val r = x0.foldLeft(0.0) { (acc, v) => select(v > 0.0, v, acc) }; r * r", []Value{arr(1, 1, -1, 1, -2)}, nil},
		{"range (max and min together)", "val (lo, hi) = x0.foldLeft((100.0, -100.0)) { (b, v) => val (mn, mx) = b; (select(mn < v, mn, v), select(mx > v, mx, v)) }; hi - lo",
			[]Value{arr(3, 4, -2, 5, 1)}, nil},
		{"max inside map (row maxima)", "x0.map { row => row.foldLeft(-100.0) { (acc, v) => select(acc > v, acc, v) } }.foldLeft(0.0) { (s, v) => s + v }",
			[]Value{rows(arr(1, 5, 2), arr(4, 2, 3), arr(2, 6, 7))}, nil},
	}

	emptyCorpus := &ast.Corpus{Module: "probe", Dialect: ast.DialectScala}
	for _, tc := range cases {
		paramNames := make([]string, len(tc.ins))
		inShapes := make([]Shape, len(tc.ins))
		var active []int
		for i, v := range tc.ins {
			paramNames[i] = fmt.Sprintf("x%d", i)
			inShapes[i] = v.Shape
			if (tc.mask == nil && shapeHasFloat(v.Shape)) || (tc.mask != nil && tc.mask[i] && shapeHasFloat(v.Shape)) {
				active = append(active, i)
			}
		}
		body, err := ast.ParseScalaBody(tc.src, paramNames...)
		if err != nil {
			t.Fatalf("%s: parse: %v", tc.name, err)
		}
		g, err := DifferentiateBody(emptyCorpus, body, paramNames, GradOptions{InShapes: inShapes, ActiveMask: tc.mask})
		if err != nil {
			t.Errorf("%s: DifferentiateBody: %v", tc.name, err)
			continue
		}

		vjpIns := append(append([]Value{}, tc.ins...), FloatVal(1.0))
		got := evalVMBodyFloats(t, emptyCorpus, g.VJPBody, g.ParamNames, vjpIns)

		var want []float64
		for _, ai := range active {
			var flat []float32
			FlattenValue(tc.ins[ai], &flat)
			var mask []bool
			floatLeafMask(inShapes[ai], &mask)
			for j := range flat {
				if !mask[j] {
					continue
				}
				eval := func(delta float32) float64 {
					pert := append([]float32{}, flat...)
					pert[j] += delta
					off := 0
					ins := append([]Value{}, tc.ins...)
					ins[ai] = UnflattenValue(inShapes[ai], pert, &off)
					return float64(evalVMBodyFloats(t, emptyCorpus, body, paramNames, ins)[0])
				}
				const eps = 1e-2
				want = append(want, (eval(eps)-eval(-eps))/(2*eps))
			}
		}
		if len(got) != len(want) {
			t.Errorf("%s: VJP produced %d float values, expected %d", tc.name, len(got), len(want))
			continue
		}
		for j := range want {
			if math.Abs(float64(got[j])-want[j]) > 2e-2*(1+math.Abs(want[j])) {
				t.Errorf("%s: gradient[%d] = %v, finite difference = %v", tc.name, j, got[j], want[j])
				break
			}
		}

		if len(active) == 1 && HasCCompiler() {
			cVal, err := EvalCompiledCBody(emptyCorpus, g.VJPBody, g.ParamNames, vjpIns)
			if err != nil {
				t.Errorf("%s: compiled C VJP failed: %v", tc.name, firstLine(err.Error()))
				continue
			}
			var cFlat []float32
			FlattenValue(cVal, &cFlat)
			for j := range got {
				if math.Abs(float64(got[j]-cFlat[j])) > 1e-4*(1+math.Abs(float64(got[j]))) {
					t.Errorf("%s: VM gradient[%d] = %v but compiled C = %v", tc.name, j, got[j], cFlat[j])
					break
				}
			}
		}
	}

	// Selection tie-breaking parity check (`[4, 1, 4, 3]`):
	for _, tie := range []struct {
		src  string
		want []float32
	}{
		{"x0.foldLeft(-100.0) { (acc, v) => select(acc > v, acc, v) }", []float32{0, 0, 1, 0}},
		{"x0.foldLeft(-100.0) { (acc, v) => select(acc < v, v, acc) }", []float32{1, 0, 0, 0}},
	} {
		body, err := ast.ParseScalaBody(tie.src, "x0")
		if err != nil {
			t.Fatalf("parse %q: %v", tie.src, err)
		}
		in := arr(4, 1, 4, 3)
		if v := evalVMBodyFloats(t, emptyCorpus, body, []string{"x0"}, []Value{in}); v[0] != 4 {
			t.Fatalf("`%s` should compute maximum 4, got %v", tie.src, v)
		}
		g, err := DifferentiateBody(emptyCorpus, body, []string{"x0"}, GradOptions{InShapes: []Shape{in.Shape}})
		if err != nil {
			t.Fatalf("`%s`: %v", tie.src, err)
		}
		got := evalVMBodyFloats(t, emptyCorpus, g.VJPBody, g.ParamNames, []Value{in, FloatVal(1)})
		for j := range tie.want {
			if got[j] != tie.want[j] {
				t.Errorf("`%s` on tie: gradient = %v, want %v", tie.src, got, tie.want)
				break
			}
		}
	}
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

// TestGradThroughPegasusRootSolver differentiates `@grad kernel def clipLevelRoot` in
// `examples/geometry/geometry.lay` (which delegates to `geometry.lam` iterating `PegasusBracket` over `0 until 12`).
func TestGradThroughPegasusRootSolver(t *testing.T) {
	InitLamPrimitives()
	c, err := ast.LoadCorpusFile("../../examples/geometry/geometry.lay")
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}
	probs, err := LoadLamProblems("../../examples/geometry/problems.json")
	if err != nil {
		t.Fatalf("LoadLamProblems: %v", err)
	}
	origKD := c.KernelMap()["clipLevelRoot"]
	vjpKD := c.KernelMap()["clipLevelRoot.vjp"]
	bwdKD := c.KernelMap()["clipLevelRoot.bwd"]
	tapeAnon := 0
	tapeShape, err := ResolveTypeExpr(c, bwdKD.Params[0].Type, nil, &tapeAnon, true)
	if err != nil {
		t.Fatalf("ResolveTypeExpr(clipLevelRoot.Tape): %v", err)
	}
	if FlatCount(tapeShape) > 48 {
		t.Fatalf("expected O(1)-register IFT Tape for clipLevelRoot (0 Pegasus iterations taped), got %d scalar slots", FlatCount(tapeShape))
	}
	var poly Value
	var shapes []Shape
	for _, p := range probs {
		if p.ID == "clipLevelRoot" {
			inVals, inShs, _, _, err := SpecializeKernelFromJSON(c, origKD, p.Tests[0].In, p.Tests[0].Out)
			if err != nil {
				t.Fatalf("SpecializeKernelFromJSON: %v", err)
			}
			poly = inVals[0]
			shapes = inShs
		}
	}

	// Upright 4x4 box [-2, 2] x [0, 4]: clip height rises by 1/width = 0.25 per unit target area.
	upright := evalVMKernelFloats(t, c, vjpKD, []Value{poly, FloatVal(0), FloatVal(6), FloatVal(1)})
	if dArea := upright[len(upright)-1]; math.Abs(float64(dArea)-0.25) > 1e-4 {
		t.Errorf("d(clipLevel)/d(targetArea) for upright width-4 box = %v, want 0.25", dArea)
	}

	// Tilted polygon: compare every component against central finite differences of the solver itself.
	ins := []Value{poly, FloatVal(0.2), FloatVal(6)}
	vjpIns := append(append([]Value{}, ins...), FloatVal(1))
	got := evalVMKernelFloats(t, c, vjpKD, vjpIns)

	var want []float64
	for ai := range ins {
		var flat []float32
		FlattenValue(ins[ai], &flat)
		for j := range flat {
			eval := func(delta float32) float64 {
				pert := append([]float32{}, flat...)
				pert[j] += delta
				off := 0
				in2 := append([]Value{}, ins...)
				in2[ai] = UnflattenValue(shapes[ai], pert, &off)
				return float64(evalVMKernelFloats(t, c, origKD, in2)[0])
			}
			const eps = 2e-2
			want = append(want, (eval(eps)-eval(-eps))/(2*eps))
		}
	}
	if len(got) != len(want) {
		t.Fatalf("VJP produced %d values, expected %d", len(got), len(want))
	}
	nonzero := 0
	for j := range want {
		if math.Abs(want[j]) > 1e-3 {
			nonzero++
		}
		if math.Abs(float64(got[j])-want[j]) > 5e-3*(1+math.Abs(want[j])) {
			t.Errorf("gradient[%d] = %v, finite difference = %v", j, got[j], want[j])
		}
	}
	if nonzero < 5 {
		t.Errorf("expected a non-trivial gradient, only %d components are non-zero", nonzero)
	}

	if HasCCompiler() {
		vjpPlan, err := LowerLayKernel(c, vjpKD)
		if err != nil {
			t.Fatalf("LowerLayKernel Pegasus VJP failed: %v", err)
		}
		batchRes, err := EvalCompiledLayBatch(vjpPlan, [][]Value{vjpIns}, TargetC)
		if err != nil || batchRes[0].Err != nil {
			t.Fatalf("compiled C Pegasus VJP failed: %v / %v", err, batchRes)
		}
		var cFlat []float32
		FlattenValue(batchRes[0].Val, &cFlat)
		for j := range got {
			if math.Abs(float64(got[j]-cFlat[j])) > 1e-4*(1+math.Abs(float64(got[j]))) {
				t.Errorf("VM gradient[%d] = %v but compiled C = %v", j, got[j], cFlat[j])
			}
		}

		// PR #14 Review Comment #1:
		// (a) Large ~100-unit skewed quad `(0,0), (150,9), (120,90), (30,75)` (`angle = 0.3`, `targetArea = 3463.2`)
		//     must succeed without false F32-rounding `FAULT_NOCONVERGE` on VM, C, `c-emu`, and Metal (primal & `.vjp`).
		makePoly := func(pts [4][2]float64) Value {
			elSh := shapes[0].Elem
			els := make([]Value, 4)
			for i, pt := range pts {
				v, sErr := ShapeVal(*elSh, []Value{FloatVal64(pt[0]), FloatVal64(pt[1])})
				if sErr != nil {
					t.Fatalf("ShapeVal(Complex): %v", sErr)
				}
				els[i] = v
			}
			av, aErr := ArrayVal(els)
			if aErr != nil {
				t.Fatalf("ArrayVal(poly): %v", aErr)
			}
			return av
		}
		largePoly := makePoly([4][2]float64{{0, 0}, {150, 9}, {120, 90}, {30, 75}})
		largeIns := []Value{largePoly, FloatVal64(0.3), FloatVal64(3463.2)}
		largeVjpIns := []Value{largePoly, FloatVal64(0.3), FloatVal64(3463.2), FloatVal64(1.0)}
		primalPlan, err := LowerLayKernel(c, origKD)
		if err != nil {
			t.Fatalf("LowerLayKernel(clipLevelRoot): %v", err)
		}
		vmLarge, err := EvalLayKernel(primalPlan, largeIns)
		if err != nil {
			t.Fatalf("VM large quad clipLevelRoot failed: %v", err)
		}
		t.Logf("largeQuad VM=%.17g", vmLarge.AsF64())
		vmLargeVjp, err := EvalLayKernel(vjpPlan, largeVjpIns)
		if err != nil {
			t.Fatalf("VM large quad clipLevelRoot.vjp failed: %v", err)
		}
		targets := []Target{TargetC, TargetCEmu}
		if HasMetalDevice() {
			targets = append(targets, TargetMetal)
		}
		for _, tgt := range targets {
			pBatch, bErr := EvalCompiledLayBatch(primalPlan, [][]Value{largeIns}, tgt)
			if bErr != nil || pBatch[0].Err != nil {
				t.Fatalf("large quad clipLevelRoot failed on %v: %v / %v", tgt, bErr, pBatch)
			}
			if !ValuesApproxEqual(pBatch[0].Val, vmLarge, 1e-6, 1e-6) {
				t.Fatalf("large quad clipLevelRoot %v=%v vs VM=%v", tgt, pBatch[0].Val, vmLarge)
			}
			gBatch, gErr := EvalCompiledLayBatch(vjpPlan, [][]Value{largeVjpIns}, tgt)
			if gErr != nil || gBatch[0].Err != nil {
				t.Fatalf("large quad clipLevelRoot.vjp failed on %v: %v / %v", tgt, gErr, gBatch)
			}
			if !ValuesApproxEqual(gBatch[0].Val, vmLargeVjp, 5e-5, 5e-5) {
				t.Fatalf("large quad clipLevelRoot.vjp %v=%v vs VM=%v", tgt, gBatch[0].Val, vmLargeVjp)
			}
		}

		// (b) Tiny `0.004`-unit square with unreachable `targetArea = 2.0e-5` (> `1.6e-5`) must raise `FAULT_NOCONVERGE`.
		tinyPoly := makePoly([4][2]float64{{0, 0}, {0.004, 0}, {0.004, 0.004}, {0, 0.004}})
		tinyUnreachable := []Value{tinyPoly, FloatVal64(0.0), FloatVal64(2.0e-5)}
		_, vmTinyErr := EvalLayKernel(primalPlan, tinyUnreachable)
		if fm, ok := ExtractRuntimeFault(vmTinyErr); !ok || fm&FaultNoConverge == 0 {
			t.Fatalf("tiny unreachable quad expected VM FAULT_NOCONVERGE, got %v", vmTinyErr)
		}
		for _, tgt := range targets {
			tBatch, tErr := EvalCompiledLayBatch(primalPlan, [][]Value{tinyUnreachable}, tgt)
			if tErr != nil {
				t.Fatalf("EvalCompiledLayBatch(tinyUnreachable, %v): %v", tgt, tErr)
			}
			if fm, ok := ExtractRuntimeFault(tBatch[0].Err); !ok || fm&FaultNoConverge == 0 {
				t.Fatalf("tiny unreachable quad expected %v FAULT_NOCONVERGE, got %v", tgt, tBatch[0].Err)
			}
		}
	}
}
