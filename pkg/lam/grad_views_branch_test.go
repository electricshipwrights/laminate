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
// captured arrays, additive/selection/scan-replayed folds, loops over `N iota`, and `scan:into:`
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
		{"at literal index", "| v | v := x0 at: 2. v * v", []Value{arr(1, 2, 3, 4)}, nil},
		{"at runtime index", "| v | v := x0 at: x1. v * v", []Value{arr(1, 2, 3, 4), IntVal(1)}, nil},
		{"at pair element", "| a b | { a. b } := x0 at: 1. a * b", []Value{pairArr([2]float32{1, 2}, [2]float32{3, 4}, [2]float32{5, 6})}, nil},
		{"at used twice", "(x0 at: 0) * (x0 at: 3)", []Value{arr(1.5, 2, 3, -2)}, nil},
		{"slice interior", "((x0 sliceFrom: 1 dropLast: 1) collect: [ :v | v * v ]) inject: 0.0 into: [ :s :e | s + e ]", []Value{arr(1, 2, 3, 4, 5)}, nil},
		{"slice head", "((x0 sliceFrom: 0 dropLast: 3) collect: [ :v | v * v ]) inject: 0.0 into: [ :s :e | s + e ]", []Value{arr(1, 2, 3, 4, 5)}, nil},
		{"slice squared differences", "((x0 sliceFrom: 1 dropLast: 0) with: (x0 sliceFrom: 0 dropLast: 1) collect: [ :a :b | | d | d := a - b. d * d ]) inject: 0.0 into: [ :s :e | s + e ]", []Value{arr(1, 3, 2, 5, 4)}, nil},
		{"slice of slice", "(((x0 sliceFrom: 1 dropLast: 0) sliceFrom: 1 dropLast: 1) collect: [ :v | v * v * v ]) inject: 0.0 into: [ :s :e | s + e ]", []Value{arr(1, 2, 3, 4, 5)}, nil},
		{"slice then at", "| v | v := (x0 sliceFrom: 1 dropLast: 1) at: 1. v * v", []Value{arr(1, 2, 3, 4, 5)}, nil},
		{"branch taken", "(x0 > 0.0) ifTrue: [ x0 * x0 ] ifFalse: [ x0 * -1.0 ]", []Value{FloatVal(2)}, nil},
		{"branch not taken", "(x0 > 0.0) ifTrue: [ x0 * x0 ] ifFalse: [ x0 * -1.0 ]", []Value{FloatVal(-3)}, nil},
		{"branch two inputs, T", "(x0 > 0.0) ifTrue: [ x0 * x1 ] ifFalse: [ x1 / x0 ]", []Value{FloatVal(2), FloatVal(3)}, nil},
		{"branch two inputs, F", "(x0 > 0.0) ifTrue: [ x0 * x1 ] ifFalse: [ x1 / x0 ]", []Value{FloatVal(-2), FloatVal(3)}, nil},
		{"branch arms reach different vars, T", "(x0 > 0.0) ifTrue: [ x0 * x1 ] ifFalse: [ x0 sin + x1 ]", []Value{FloatVal(2), FloatVal(3)}, nil},
		{"branch arms reach different vars, F", "(x0 > 0.0) ifTrue: [ x0 * x1 ] ifFalse: [ x0 sin + x1 ]", []Value{FloatVal(-2), FloatVal(3)}, nil},
		{"branch one arm without tape, T", "(x0 > 0.0) ifTrue: [ x0 * 2.0 ] ifFalse: [ x0 * x0 ]", []Value{FloatVal(1.5)}, nil},
		{"branch one arm without tape, F", "(x0 > 0.0) ifTrue: [ x0 * 2.0 ] ifFalse: [ x0 * x0 ]", []Value{FloatVal(-1.5)}, nil},
		{"branch no tapes", "(x0 > 0.0) ifTrue: [ x0 * 2.0 ] ifFalse: [ x0 * 3.0 ]", []Value{FloatVal(-1.5)}, nil},
		{"branch result reused", "| r | r := (x0 > 0.0) ifTrue: [ x0 * x0 ] ifFalse: [ x0 sin ]. r * r", []Value{FloatVal(1.25)}, nil},
		{"nested branch", "(x0 > 0.0) ifTrue: [ (x0 > 1.0) ifTrue: [ x0 * x0 ] ifFalse: [ x0 sin ] ] ifFalse: [ x0 * -1.0 ]", []Value{FloatVal(0.5)}, nil},
		{"branch inside collect", "(x0 collect: [ :v | (v > 0.0) ifTrue: [ v * v ] ifFalse: [ v * -1.0 ] ]) inject: 0.0 into: [ :s :e | s + e ]", []Value{arr(1, -2, 3, -4)}, nil},
		{"branch after at", "| a b | a := x0 at: 0. b := x0 at: 1. (b > 0.0) ifTrue: [ a * b ] ifFalse: [ a + b ]", []Value{arr(2, 3, 4)}, nil},
		{"iota weights", "((x0 collect: [ :v | v * 2.0 ]) with: (x0 with: 4 iota collect: [ :v :i | v * i ]) collect: [ :a :b | a * b ]) inject: 0.0 into: [ :s :e | s + e ]", []Value{arr(1, 2, 3, 4)}, nil},
		// Captured arrays & inactive arrays:
		{"glm, beta active", "| preds | preds := x0 collect: [ :row | (row with: x1 collect: [ :a :b | a * b ]) inject: 0.0 into: [ :s :e | s + e ] ]. ((preds with: x2 collect: [ :p :y | | d | d := p - y. d * d ]) inject: 0.0 into: [ :s :e | s + e ]) * -0.5",
			[]Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3)), arr(0.5, -1), arr(1, 2, 3)}, []bool{false, true, false}},
		{"glm, X and beta active", "| preds | preds := x0 collect: [ :row | (row with: x1 collect: [ :a :b | a * b ]) inject: 0.0 into: [ :s :e | s + e ] ]. ((preds with: x2 collect: [ :p :y | | d | d := p - y. d * d ]) inject: 0.0 into: [ :s :e | s + e ]) * -0.5",
			[]Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3)), arr(0.5, -1), arr(1, 2, 3)}, []bool{true, true, false}},
		{"glm, all active", "| preds | preds := x0 collect: [ :row | (row with: x1 collect: [ :a :b | a * b ]) inject: 0.0 into: [ :s :e | s + e ] ]. ((preds with: x2 collect: [ :p :y | | d | d := p - y. d * d ]) inject: 0.0 into: [ :s :e | s + e ]) * -0.5",
			[]Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3)), arr(0.5, -1), arr(1, 2, 3)}, nil},
		{"captured (intercept, weights) in collect", "(x0 collect: [ :row | | b0 ws | { b0. ws } := x1. b0 + ((row with: ws collect: [ :a :b | a * b ]) inject: 0.0 into: [ :s :e | s + e ]) ]) inject: 0.0 into: [ :s :v | s + (v * v) ]",
			[]Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3)), pairOf(FloatVal(0.3), arr(0.5, -1))}, nil},
		{"captured array in additive fold, array inactive", "x0 inject: 0.0 into: [ :acc :v | acc + (v * (x1 inject: 0.0 into: [ :s :w | s + (w * w) ])) ]",
			[]Value{arr(1, 2, 3), arr(0.5, -1)}, []bool{false, true}},
		{"inactive 2D array mapped, active scalar", "((x0 collect: [ :row | row inject: 0.0 into: [ :s :e | s + e ] ]) collect: [ :r | | p | p := r * x1. p * p ]) inject: 0.0 into: [ :s :e | s + e ]",
			[]Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3)), FloatVal(1.5)}, []bool{false, true}},
		// Non-additive general folds via `scan:into:` replay:
		{"product", "x0 inject: 1.0 into: [ :acc :v | acc * v ]", []Value{arr(1.5, -2, 0.5, 3)}, nil},
		{"product with a zero element", "x0 inject: 1.0 into: [ :acc :v | acc * v ]", []Value{arr(1.5, 0, 0.5, 3)}, nil},
		{"decayed sum", "x0 inject: 0.0 into: [ :acc :v | acc * 0.9 + v ]", []Value{arr(1, 2, 3, 4)}, nil},
		{"decayed max", "x0 inject: -100.0 into: [ :acc :v | | d | d := acc * 0.9. (d > v) select: d else: v ]", []Value{arr(1, 4, 2, 3)}, nil},
		{"Horner polynomial, captured x", "x0 inject: 0.0 into: [ :acc :c | acc * x1 + c ]", []Value{arr(1, -2, 0.5, 3), FloatVal(1.3)}, nil},
		{"fold with active initial value", "x0 inject: x1 into: [ :acc :v | (acc * v) sin ]", []Value{arr(1.5, -2, 0.5), FloatVal(0.7)}, nil},
		{"tuple state fold", "| res m e | res := x0 inject: { 0.0. 0.0 } into: [ :st :v | | s d | { s. d } := st. { s + v. d * 0.5 + (v * v) } ]. { m. e } := res. m * e",
			[]Value{arr(1, 2, -1, 3)}, nil},
		// Fixed-count loops over `N iota`:
		{"loop: four nested sines", "4 iota inject: x0 into: [ :s :i | s sin ]", []Value{FloatVal(0.8)}, nil},
		{"loop: Newton square root", "6 iota inject: x0 into: [ :g :i | (g + (x0 / g)) * 0.5 ]", []Value{FloatVal(7)}, nil},
		{"loop: step index branch", "3 iota inject: x0 into: [ :s :i | (i = 1) ifTrue: [ s sin ] ifFalse: [ s * s ] ]", []Value{FloatVal(0.4)}, nil},
		{"loop: i32 index added to float", "4 iota inject: x0 into: [ :s :i | | u | u := s + i. u * u ]", []Value{FloatVal(0.3)}, nil},
		{"loop: i32 index divided by state", "4 iota inject: x0 into: [ :s :i | (i + 1) / s ]", []Value{FloatVal(0.8)}, nil},
		{"loop: select state over index", "3 iota inject: x0 into: [ :s :i | | m | m := (s < 1.0) select: s else: i. m * m ]", []Value{FloatVal(0.9)}, nil},
		{"iota length routed through local", "| n | n := 4. ((n iota collect: [ :i | i + (x0 / n) ]) inject: 0.0 into: [ :s :v | s + v ])", []Value{FloatVal(3)}, nil},
		{"slice bounds routed through tuple destructuring", "| a b | { a. b } := { 2. 1 }. (((x0 sliceFrom: b dropLast: a) collect: [ :v | v * v ]) inject: 0.0 into: [ :s :v | s + v ])", []Value{arr(1, 2, 3, 4, 5)}, nil},
		{"map: gather from captured table", "(x0 collect: [ :idx | | v | v := x1 at: idx. v * v ]) inject: 0.0 into: [ :s :v | s + v ]",
			[]Value{rows(IntVal(2), IntVal(0), IntVal(2)), arr(1.5, 2, -3)}, nil},
		// `scan:into:` itself:
		{"scan: running sum", "((x0 scan: 0.0 into: [ :s :v | s + v ]) collect: [ :v | v * v ]) inject: 0.0 into: [ :s :v | s + v ]", []Value{arr(1, 2, -1, 3)}, nil},
		{"scan: running product", "(x0 scan: 1.0 into: [ :p :v | p * v ]) inject: 0.0 into: [ :s :v | s + v ]", []Value{arr(1.5, -2, 0.5, 3)}, nil},
		{"scan: captured scale", "(x0 scan: 0.0 into: [ :s :v | (s + (v * x1)) sin ]) inject: 0.0 into: [ :s :v | s + v ]", []Value{arr(1, 2, -1, 3), FloatVal(0.6)}, nil},
		{"scan: one state read back", "(x0 scan: 1.0 into: [ :p :v | p * v ]) at: 2", []Value{arr(1.5, -2, 0.5, 3)}, nil},
		// 2D arrays & array-returning `ifTrue:ifFalse:`:
		{"at on 2D array", "| v | v := (x0 at: 1) at: 0. v * v", []Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3))}, nil},
		{"slice on 2D array", "| v | v := ((x0 sliceFrom: 0 dropLast: 1) at: 1) at: 0. v * v", []Value{rows(arr(1, 2), arr(-1, 0.5), arr(2, -3))}, nil},
		{"branch arms returning arrays, T", "(((x0 at: 0) > 0.0) ifTrue: [ x0 collect: [ :v | v * v ] ] ifFalse: [ x0 collect: [ :v | v * 2.0 ] ]) inject: 0.0 into: [ :s :v | s + v ]", []Value{arr(1, 2, 3, 4)}, nil},
		{"branch arms returning arrays, F", "(((x0 at: 0) > 0.0) ifTrue: [ x0 collect: [ :v | v * v ] ] ifFalse: [ x0 collect: [ :v | v * 2.0 ] ]) inject: 0.0 into: [ :s :v | s + v ]", []Value{arr(-1, 2, 3, 4)}, nil},
		// Selection (`max`/`min`/argmax/range) folds:
		{"max", "x0 inject: -100.0 into: [ :acc :v | (acc > v) select: acc else: v ]", []Value{arr(1, 4, 2, 3)}, nil},
		{"min", "| m | m := x0 inject: 100.0 into: [ :acc :v | (acc < v) select: acc else: v ]. m * m", []Value{arr(3, 4, -2, 5)}, nil},
		{"max of squares", "x0 inject: -100.0 into: [ :acc :v | | q | q := v * v. (acc > q) select: acc else: q ]", []Value{arr(1, -4, 2, 3)}, nil},
		{"max, initial value wins", "x0 inject: x1 into: [ :acc :v | (acc > v) select: acc else: v ]", []Value{arr(1, 4, 2, 3), FloatVal(7)}, nil},
		{"max, initial value loses", "| m | m := x0 inject: x1 into: [ :acc :v | (acc > v) select: acc else: v ]. m * m", []Value{arr(1, 4, 2, 3), FloatVal(2)}, nil},
		{"max scaled by captured value", "x0 inject: -100.0 into: [ :acc :v | | s | s := v * x1. (acc > s) select: acc else: s ]", []Value{arr(1, 4, 2, 3), FloatVal(1.5)}, nil},
		{"argmax value at largest key", "| best bk bv | best := x0 inject: { -100.0. 0.0 } into: [ :acc :p | | ak av pk pv | { ak. av } := acc. { pk. pv } := p. (ak > pk) select: acc else: p ]. { bk. bv } := best. bk * bv",
			[]Value{pairArr([2]float32{1, 5}, [2]float32{4, 6}, [2]float32{2, 7})}, nil},
		{"last positive element", "| r | r := x0 inject: 0.0 into: [ :acc :v | (v > 0.0) select: v else: acc ]. r * r", []Value{arr(1, 1, -1, 1, -2)}, nil},
		{"range (max and min together)", "| mm lo hi | mm := x0 inject: { 100.0. -100.0 } into: [ :b :v | | mn mx | { mn. mx } := b. { (mn < v) select: mn else: v. (mx > v) select: mx else: v } ]. { lo. hi } := mm. hi - lo",
			[]Value{arr(3, 4, -2, 5, 1)}, nil},
		{"max inside collect (row maxima)", "(x0 collect: [ :row | row inject: -100.0 into: [ :acc :v | (acc > v) select: acc else: v ] ]) inject: 0.0 into: [ :s :v | s + v ]",
			[]Value{rows(arr(1, 5, 2), arr(4, 2, 3), arr(2, 6, 7))}, nil},
	}

	emptyCorpus := &ast.Corpus{Module: "Main"}
	for _, tc := range cases {
		body, err := ast.ParseBody(tc.src)
		if err != nil {
			t.Fatalf("%s: parse: %v", tc.name, err)
		}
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
			t.Errorf("%s: VJP produced %d float values, expected %d\nvjp: %s", tc.name, len(got), len(want), ast.FormatBodyInline(g.VJPBody))
			continue
		}
		for j := range want {
			if math.Abs(float64(got[j])-want[j]) > 2e-2*(1+math.Abs(want[j])) {
				t.Errorf("%s: gradient[%d] = %v, finite difference = %v\nvjp: %s", tc.name, j, got[j], want[j], ast.FormatBodyInline(g.VJPBody))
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
		{"x0 inject: -100.0 into: [ :acc :v | (acc > v) select: acc else: v ]", []float32{0, 0, 1, 0}},
		{"x0 inject: -100.0 into: [ :acc :v | (acc < v) select: v else: acc ]", []float32{1, 0, 0, 0}},
	} {
		body, err := ast.ParseBody(tie.src)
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

// TestGradThroughPegasusRootSolver differentiates `kernel clipLevelRoot:angle:targetArea:` in
// `examples/geometry/geometry.lay` (which delegates to `geometry.lam` iterating `shape PegasusBracket` over `12 iota`).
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
	origKD := c.KernelMap()["clipLevelRoot:angle:targetArea:"]
	var poly Value
	var shapes []Shape
	for _, p := range probs {
		if p.ID == "clipLevelRoot:angle:targetArea:" {
			inVals, inShs, _, _, err := SpecializeKernelFromJSON(c, origKD, p.Tests[0].In, p.Tests[0].Out)
			if err != nil {
				t.Fatalf("SpecializeKernelFromJSON: %v", err)
			}
			poly = inVals[0]
			shapes = inShs
		}
	}

	g, err := DifferentiateTarget(c, "kernel.clipLevelRoot:angle:targetArea:", GradOptions{})
	if err != nil {
		t.Fatalf("lam grad rejected Pegasus root solver: %v", err)
	}
	cVJP := c.Clone()
	cVJP.Shapes = append(cVJP.Shapes, g.GradShapeDecl)
	cVJP.Kernels = append(cVJP.Kernels, *g.VJPKernel)
	if err := cVJP.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG Pegasus VJP: %v\n%s", err, g.FormatDecls(false))
	}
	vjpKD := cVJP.KernelMap()["clipLevelRoot:angle:targetArea:vjp:"]
	_, _, err = SpecializeKernelDims(cVJP, vjpKD, "")
	if err != nil {
		t.Fatalf("SpecializeKernelDims: %v", err)
	}

	// Upright 4x4 box [-2, 2] x [0, 4]: clip height rises by 1/width = 0.25 per unit target area.
	upright := evalVMKernelFloats(t, cVJP, vjpKD, []Value{poly, FloatVal(0), FloatVal(6), FloatVal(1)})
	if dArea := upright[len(upright)-1]; math.Abs(float64(dArea)-0.25) > 1e-4 {
		t.Errorf("d(clipLevel)/d(targetArea) for upright width-4 box = %v, want 0.25", dArea)
	}

	// Tilted polygon: compare every component against central finite differences of the solver itself.
	ins := []Value{poly, FloatVal(0.2), FloatVal(6)}
	vjpIns := append(append([]Value{}, ins...), FloatVal(1))
	got := evalVMKernelFloats(t, cVJP, vjpKD, vjpIns)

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
		vjpPlan, err := LowerLayKernel(cVJP, vjpKD)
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
	}
}
