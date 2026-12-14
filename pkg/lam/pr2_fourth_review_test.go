package lam

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func floatArrayVal(t *testing.T, n int, f func(i int) float32) Value {
	t.Helper()
	elems := make([]Value, n)
	for i := range elems {
		elems[i] = FloatVal(f(i))
	}
	v, err := ArrayVal(elems)
	if err != nil {
		t.Fatalf("ArrayVal: %v", err)
	}
	return v
}

// vmAndC evaluates a kernel on the VM and, when a C compiler is available, on the C backend, and requires
// the two to agree. It returns the generated C source either way.
func vmAndC(t *testing.T, label string, c *ast.Corpus, sel string, inVals []Value) string {
	t.Helper()
	kd, ok := c.KernelMap()[sel]
	if !ok {
		t.Fatalf("%s: kernel %q not found", label, sel)
	}
	want, err := NewVM(c).EvalKernel(kd, inVals)
	if err != nil {
		t.Fatalf("%s: VM: %v", label, err)
	}
	inShapes := make([]Shape, len(inVals))
	for i := range inVals {
		inShapes[i] = inVals[i].Shape
	}
	ck, err := CompileKernel(c, kd, inShapes, want.Shape, TargetC)
	if err != nil {
		t.Fatalf("%s: CompileKernel(C): %v", label, err)
	}
	if HasCCompiler() {
		got, err := EvalCompiledCKernel(c, kd, inVals, want.Shape)
		if err != nil {
			t.Fatalf("%s: C backend: %v", label, err)
		}
		if !ValuesApproxEqual(got, want, 1e-3, 1e-4) {
			t.Fatalf("%s: C result differs from VM", label)
		}
	}
	return ck.Source
}

func TestPR2FourthReviewFixes(t *testing.T) {
	InitLamPrimitives()

	// 1. An `ifTrue:ifFalse:` arm whose array result lives in a heap scratch buffer (> 8192 words) must
	//    not be freed before the phi copy reads it.
	cArm, err := ast.ParseCorpus(`
kernel prefixIf: f32[N] xs flag: f32 f -> f32[N] [
    (f > 0.0) ifTrue: [ xs scan: 0.0 into: [ :a :x | a + x ] ] ifFalse: [ xs ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cArm): %v", err)
	}
	const bigN = 10000
	bigXs := floatArrayVal(t, bigN, func(i int) float32 { return float32(i%7) * 0.25 })
	for _, flag := range []float32{1, -1} {
		src := vmAndC(t, "Finding #1", cArm, "prefixIf:flag:", []Value{bigXs, FloatVal(flag)})
		lastPhiWrite := strings.LastIndex(src, "phiarr_")
		freeScan := strings.Index(src, "free(scanout_")
		if freeScan < 0 {
			t.Fatalf("Finding #1: expected a heap-allocated scan buffer to be freed:\n%s", src)
		}
		elseAt := strings.Index(src, "} else {")
		if elseAt < 0 || freeScan > elseAt {
			t.Fatalf("Finding #1: scan buffer must be freed inside the arm that allocated it")
		}
		// Within the true arm, the copy into the phi buffer comes before the free.
		armCopy := strings.LastIndex(src[:elseAt], "phiarr_")
		if armCopy < 0 || armCopy > freeScan || lastPhiWrite < 0 {
			t.Fatalf("Finding #1: arm buffer freed before the phi copy reads it:\n%s", src[:elseAt])
		}
	}

	// 2. An array whose element computation heap-allocates, written by writeToBuf outside any heap scope
	//    (here: the initial accumulator of inject:into:), frees its buffer inside the element loop.
	cRows, err := ast.ParseCorpus(`
kernel rowPrefix: f32[2][N] rows weights: f32[3] ws -> f32[2][N] [
    | init |
    init := rows collect: [ :r | r scan: 0.0 into: [ :a :x | a + x ] ].
    ws inject: init into: [ :acc :w | acc collect: [ :r | r collect: [ :v | v * w ] ] ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cRows): %v", err)
	}
	const rowN = 9000
	rowsVal, err := ArrayVal([]Value{
		floatArrayVal(t, rowN, func(i int) float32 { return float32(i%5) * 0.001 }),
		floatArrayVal(t, rowN, func(i int) float32 { return float32(i%3) * 0.002 }),
	})
	if err != nil {
		t.Fatalf("ArrayVal(rows): %v", err)
	}
	wsVal := floatArrayVal(t, 3, func(i int) float32 { return 1.0 + float32(i)*0.5 })
	vmAndC(t, "Finding #2", cRows, "rowPrefix:weights:", []Value{rowsVal, wsVal})

	// 3. The VM infers the untaken arm's shape once per block, not once per evaluation.
	cHot, err := ast.ParseCorpus(`
kernel relu2: f32[N] xs -> f32[N] [
    xs collect: [ :x | (x > 0.0) ifTrue: [ x * 2.0 ] ifFalse: [ 0.0 - x ] ]
]
kernel pickIdx: f32[N] xs -> f32[4] [
    (4 iota) collect: [ :i | ((xs at: i) > 0.0) ifTrue: [ i ] ifFalse: [ 0.5 ] ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cHot): %v", err)
	}
	hotXs := floatArrayVal(t, 200000, func(i int) float32 { return float32(i%9) - 4 })
	vmHot := NewVM(cHot)
	outHot, err := vmHot.EvalKernel(cHot.KernelMap()["relu2:"], []Value{hotXs})
	if err != nil {
		t.Fatalf("Finding #3 relu2: %v", err)
	}
	if got := outHot.Elems[0].F32; got != 4 { // x = -4 -> 0 - x
		t.Fatalf("Finding #3 relu2[0] = %v, want 4", got)
	}
	if got := outHot.Elems[8].F32; got != 8 { // x = 4 -> 2x
		t.Fatalf("Finding #3 relu2[8] = %v, want 8", got)
	}
	if n := len(vmHot.branchShapeCache); n == 0 || n > 4 {
		t.Fatalf("Finding #3: expected a handful of cached arm shapes after 200000 branches, got %d", n)
	}
	// A block capturing a varying integer still shares one cache entry, and int/float arms still promote.
	vmIdx := NewVM(cHot)
	outIdx, err := vmIdx.EvalKernel(cHot.KernelMap()["pickIdx:"], []Value{floatArrayVal(t, 4, func(i int) float32 { return float32(i) - 1.5 })})
	if err != nil {
		t.Fatalf("Finding #3 pickIdx: %v", err)
	}
	wantIdx := []float32{0.5, 0.5, 2, 3}
	for i, w := range wantIdx {
		if outIdx.Elems[i].Kind != KindFloat || outIdx.Elems[i].F32 != w {
			t.Fatalf("Finding #3 pickIdx[%d] = %v (%s), want %v", i, outIdx.Elems[i].F32, outIdx.Elems[i].Shape.String(), w)
		}
	}
	if n := len(vmIdx.branchShapeCache); n > 4 {
		t.Fatalf("Finding #3: captured loop index should not multiply cache entries, got %d", n)
	}

	tmpDir := t.TempDir()
	writeFile := func(name, src string) string {
		t.Helper()
		p := filepath.Join(tmpDir, name)
		if err := os.WriteFile(p, []byte(src), 0644); err != nil {
			t.Fatalf("WriteFile(%s): %v", name, err)
		}
		return p
	}
	readFile := func(p string) string {
		t.Helper()
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("ReadFile(%s): %v", p, err)
		}
		return string(b)
	}
	gradWrite := func(path, target, name string, in []string, split bool) error {
		t.Helper()
		c, err := ast.LoadCorpusFileForGrad(path, target, name)
		if err != nil {
			return err
		}
		var inShapes []Shape
		for _, spec := range in {
			sh, err := ParseShapeSpecWithCorpus(c, spec)
			if err != nil {
				t.Fatalf("ParseShapeSpecWithCorpus(%s): %v", spec, err)
			}
			inShapes = append(inShapes, sh)
		}
		res, err := DifferentiateTarget(c, target, GradOptions{InShapes: inShapes, CustomName: name, Split: split})
		if err != nil {
			return err
		}
		_, err = WriteGradToFile(path, res, split)
		return err
	}

	// 4 (review finding 3). `lam grad -word Complex.scale:` targets the instance method; it must not strip
	//    the generated VJP of the unrelated module method with the same selector, nor a hand-written helper
	//    that merely has a generated-looking selector.
	stripFile := writeFile("strip_mod.lam", `module StripMod

shape Complex { f32 re. f32 im }

Complex >> scale: k [ Complex re: self re * k im: self im * k ]

scale: x [ x * 3.0 ]

scaleFwd: x [ x + 1.0 ]
`)
	if err := gradWrite(stripFile, "StripMod.scale:", "", []string{"f32"}, false); err != nil {
		t.Fatalf("Finding #3 setup (module VJP): %v", err)
	}
	cStrip, err := ast.LoadCorpusFileForGrad(stripFile, "Complex.scale:", "")
	if err != nil {
		t.Fatalf("Finding #3 LoadCorpusFileForGrad(Complex.scale:): %v", err)
	}
	mmStrip := cStrip.ModuleMethodMap()
	for _, key := range []string{"StripMod.scale:vjp:", "StripMod.scaleFwd:"} {
		if _, ok := mmStrip[key]; !ok {
			t.Fatalf("Finding #3: loading for Complex.scale: dropped unrelated module method %s", key)
		}
	}
	if _, ok := cStrip.ShapeMap()["StripMod_scale_1Grad"]; !ok {
		t.Fatalf("Finding #3: loading for Complex.scale: dropped the module method's Grad shape")
	}
	// Generating the instance VJP with -split must leave the hand-written `scaleFwd:` module helper alone.
	if err := gradWrite(stripFile, "Complex.scale:", "", []string{"Complex", "f32"}, true); err != nil {
		t.Fatalf("Finding #3 instance VJP write: %v", err)
	}
	if src := readFile(stripFile); !strings.Contains(src, "scaleFwd: x [ x + 1.0 ]") || !strings.Contains(src, "StripMod_scale_1Grad") {
		t.Fatalf("Finding #3: write for Complex.scale: damaged unrelated declarations:\n%s", src)
	}

	// 5 (review finding 10). A hand-written kernel that already has the selector `lam grad` would generate
	//    is never overwritten; -write refuses and leaves the file byte-for-byte unchanged.
	userSrc := `module UserMod

kernel area: f32 x -> f32 [ x * x ]

kernel area: f32 x vjp: f32 d -> f32 [ d * 100.0 ]
`
	userFile := writeFile("user_mod.lam", userSrc)
	err = gradWrite(userFile, "kernel.area:", "", nil, false)
	if err == nil || !strings.Contains(err.Error(), "area:vjp:") {
		t.Fatalf("Finding #10: expected a collision error naming area:vjp:, got %v", err)
	}
	if got := readFile(userFile); got != userSrc {
		t.Fatalf("Finding #10: hand-written kernel was modified:\n%s", got)
	}
	// A -name that cannot be recognized as a VJP (and so could shadow arbitrary user code) is rejected.
	if err := gradWrite(userFile, "kernel.area:", "perimeter:of:", nil, false); err == nil || !strings.Contains(err.Error(), "must end in") {
		t.Fatalf("Finding #10: expected -name perimeter:of: to be rejected, got %v", err)
	}
	// With a distinct, recognizable -name the VJP is generated next to the untouched hand-written kernel.
	if err := gradWrite(userFile, "kernel.area:", "area:myVjp:", nil, false); err != nil {
		t.Fatalf("Finding #10: -name area:myVjp: should succeed: %v", err)
	}
	if got := readFile(userFile); !strings.HasPrefix(got, userSrc) || !strings.Contains(got, "kernel area: f32 x myVjp:") {
		t.Fatalf("Finding #10: expected the custom VJP appended after the untouched source:\n%s", got)
	}
	if err := os.WriteFile(userFile, []byte(userSrc), 0644); err != nil {
		t.Fatalf("WriteFile(userSrc): %v", err)
	}
	if got := readFile(userFile); got != userSrc {
		t.Fatalf("Finding #10: file changed after a rejected -name:\n%s", got)
	}

	// 6 (review finding 9). Two -name variants of one target coexist under -split -write, each with its
	//    own Fwd/Bwd, and regenerating one is idempotent.
	varFile := writeFile("var_mod.lam", `module VarMod

kernel blend: f32 x with: f32 y -> f32 [ x * y + x ]
`)
	if err := gradWrite(varFile, "kernel.blend:with:", "blendA:with:vjp:", nil, true); err != nil {
		t.Fatalf("Finding #9 variant A: %v", err)
	}
	if err := gradWrite(varFile, "kernel.blend:with:", "blendB:with:vjp:", nil, true); err != nil {
		t.Fatalf("Finding #9 variant B: %v", err)
	}
	cVar, err := ast.LoadCorpusFile(varFile)
	if err != nil {
		t.Fatalf("Finding #9: file with two variants does not load: %v\n%s", err, readFile(varFile))
	}
	kmVar := cVar.KernelMap()
	for _, sel := range []string{
		"blendA:with:vjp:", "blendAFwd:with:", "blendA_with_vjp_2_bwd:dOut:",
		"blendB:with:vjp:", "blendBFwd:with:", "blendB_with_vjp_2_bwd:dOut:",
	} {
		if _, ok := kmVar[sel]; !ok {
			t.Fatalf("Finding #9: missing kernel %q after writing two variants:\n%s", sel, readFile(varFile))
		}
	}
	beforeRegen := readFile(varFile)
	if err := gradWrite(varFile, "kernel.blend:with:", "blendA:with:vjp:", nil, true); err != nil {
		t.Fatalf("Finding #9 regenerate A: %v", err)
	}
	if after := readFile(varFile); after != beforeRegen {
		t.Fatalf("Finding #9: regenerating variant A was not idempotent:\n--- before\n%s\n--- after\n%s", beforeRegen, after)
	}
	// A -name with the wrong number of keywords is an error, not silently ignored.
	if err := gradWrite(varFile, "kernel.blend:with:", "blendCVjp:", nil, true); err == nil || !strings.Contains(err.Error(), "keyword") {
		t.Fatalf("Finding #9: expected a keyword-count error for -name blendCVjp:, got %v", err)
	}

	// 7 (review finding 5). Fixtures bind a shape dimension used as a product (`f32[N*N]`), through any
	//    encoding ParseJSONValueAs accepts.
	cGrid, err := ast.ParseCorpus(`
shape Grid[N] { f32[N*N] cells. f32 h }

kernel total: Grid[N] g -> f32 [ (g cells inject: 0.0 into: [ :a :b | a + b ]) * g h ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cGrid): %v", err)
	}
	kdGrid := cGrid.KernelMap()["total:"]
	cells16 := make([]any, 16)
	for i := range cells16 {
		cells16[i] = 1.0
	}
	for label, raw := range map[string]any{
		"named": map[string]any{"cells": cells16, "h": 0.5},
		"tuple": map[string]any{"tuple": []any{cells16, 0.5}},
		"pair":  map[string]any{"pair": []any{cells16, 0.5}},
	} {
		_, inShapes, _, _, err := SpecializeKernelFromJSON(cGrid, kdGrid, []any{raw}, 8.0)
		if err != nil {
			t.Fatalf("Finding #5 (%s encoding): %v", label, err)
		}
		if got := inShapes[0].SlotShapes[0].ArrayLen; got != 16 {
			t.Fatalf("Finding #5 (%s encoding): cells length %d, want 16", label, got)
		}
	}
	if _, err := VerifyLamCorpus(cGrid, []LamProblem{{ID: "total:", Tests: []LamTestCase{{
		In: []any{map[string]any{"cells": cells16, "h": 0.5}}, Out: 8.0,
	}}}}, false, "vm"); err != nil {
		t.Fatalf("Finding #5 VerifyLamCorpus: %v", err)
	}
	if _, _, _, _, err := SpecializeKernelFromJSON(cGrid, kdGrid, []any{map[string]any{"cells": cells16[:15], "h": 0.5}}, 8.0); err == nil ||
		!strings.Contains(err.Error(), "does not fit dimension") {
		t.Fatalf("Finding #5: expected a non-square length to be rejected, got %v", err)
	}

	// 8 (review finding 6). Out-of-range and fractional fixture integers are rejected, not wrapped/truncated.
	i32Shape := ScalarShape(KindInt)
	for _, bad := range []any{3000000000.0, -3000000000.0, 2.5, map[string]any{"int": 2.7}, map[string]any{"int": 3000000000.0}} {
		if v, err := ParseJSONValueAs(bad, i32Shape); err == nil {
			t.Fatalf("Finding #6: ParseJSONValueAs(%v) accepted as %d", bad, v.I32)
		}
	}
	if v, err := ParseJSONValue(map[string]any{"int": 2.7}); err == nil {
		t.Fatalf("Finding #6: ParseJSONValue({int: 2.7}) accepted as %d", v.I32)
	}
	for _, good := range []any{2147483647.0, -2147483648.0, map[string]any{"int": 7.0}} {
		if _, err := ParseJSONValueAs(good, i32Shape); err != nil {
			t.Fatalf("Finding #6: ParseJSONValueAs(%v) rejected: %v", good, err)
		}
	}

	// 9 (review finding 7). A dimension product that does not fit in i32 is a clear error, not an overflow.
	cSq, err := ast.ParseCorpus(`
kernel sumSq: f32[N] ys sq: f32[N*N] xs -> f32 [ (xs inject: 0.0 into: [ :a :b | a + b ]) + (ys at: 0) ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cSq): %v", err)
	}
	kdSq := cSq.KernelMap()["sumSq:sq:"]
	if _, _, err := SpecializeKernelDims(cSq, kdSq, "N=2000000"); err == nil || !strings.Contains(err.Error(), "too large") {
		t.Fatalf("Finding #7: expected an overflow error for N=2000000 on f32[N*N], got %v", err)
	}
	if in, _, err := SpecializeKernelDims(cSq, kdSq, "N=1000"); err != nil || in[1].ArrayLen != 1000000 {
		t.Fatalf("Finding #7: N=1000 should give length 1000000, got %v (%v)", in, err)
	}

	// 10 (review finding 8). Synthetic benchmark input is typed per slot: no fractional or zero integers.
	dimsShape := PairShape(ScalarShape(KindInt), PairShape(ScalarShape(KindInt), ScalarShape(KindInt)))
	synthShapes := []Shape{ArrayShape(5, ScalarShape(KindFloat)), dimsShape, ScalarShape(KindBool), ScalarShape(KindFloat)}
	synth := SynthBenchInput(synthShapes)
	if len(synth) != 10 {
		t.Fatalf("Finding #8: synthetic input has %d slots, want 10", len(synth))
	}
	for i := 0; i < 5; i++ {
		if want := float32(i+1) * 0.125; synth[i] != want {
			t.Fatalf("Finding #8: float slot %d = %v, want %v", i, synth[i], want)
		}
	}
	for i := 5; i < 9; i++ {
		if synth[i] != 1 {
			t.Fatalf("Finding #8: i32/bool slot %d = %v, want 1", i, synth[i])
		}
	}
	if !ShapesHaveNonFloatLeaves(synthShapes) || ShapesHaveNonFloatLeaves(synthShapes[:1]) {
		t.Fatalf("Finding #8: ShapesHaveNonFloatLeaves misclassifies shapes")
	}
}
