package lam

import (
	"math"
	"os"
	"os/exec"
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

func TestPR2FifthReviewFixes(t *testing.T) {
	InitLamPrimitives()

	// 1. Mixed Int/Float `ifTrue:ifFalse:` arms promote cleanly inside generated VJP and Split Fwd/Bwd.
	srcReluInt := `module ReluInt

kernel reluInt: f32 x -> f32 [
    ((x > 0.0) ifTrue: [ x * 3.0 ] ifFalse: [ 0 ]) +
    ((x < 0.0) ifTrue: [ 1 ] ifFalse: [ x * 2.0 ])
]
`
	cRelu, err := ast.ParseCorpus(srcReluInt)
	if err != nil {
		t.Fatalf("ParseCorpus(cRelu): %v", err)
	}
	grRelu, err := DifferentiateTarget(cRelu, "kernel.reluInt:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("Finding #1 DifferentiateTarget(reluInt:): %v", err)
	}
	cReluAug, err := ast.ParseCorpus(srcReluInt + "\n" + grRelu.FormatDecls(true))
	if err != nil {
		t.Fatalf("Finding #1 ParseCorpus(cReluAug): %v\n%s", err, grRelu.FormatDecls(true))
	}
	probsRelu := []LamProblem{
		{ID: "reluInt:", Tests: []LamTestCase{
			{In: []any{2.0}, Out: 10.0},
			{In: []any{-2.0}, Out: 1.0},
		}},
		{ID: "reluInt:vjp:", Tests: []LamTestCase{
			{In: []any{2.0, 1.0}, Out: map[string]any{"dX": 5.0}},
			{In: []any{-2.0, 1.0}, Out: map[string]any{"dX": 0.0}},
		}},
	}
	checkMode := "vm"
	if HasCCompiler() {
		checkMode = "both"
	}
	if _, err := VerifyLamCorpus(cReluAug, probsRelu, false, checkMode); err != nil {
		t.Fatalf("Finding #1 VerifyLamCorpus(reluInt:vjp:): %v", err)
	}

	// 2. `CotShape` on parameterized container shapes with non-float slots (`Mesh[C] { f32[C] vals. i32[C] idx }`)
	//    preserves `Mesh[C]` and synthesizes typed zero arrays in both VJP and Split Fwd/Bwd.
	srcMesh := `module MeshMod

shape Mesh[C] { f32[C] vals. i32[C] idx }
shape MeshScale[C] { f32 scale. f32[C] vals. i32[C] idx }

kernel sumMesh: Mesh[C] m -> f32 [
    (m vals) inject: 0.0 into: [ :a :b | a + (b * 2.0) ]
]

kernel onlyScale: MeshScale[C] m -> f32 [
    m scale * 4.0
]
`
	cMesh, err := ast.ParseCorpus(srcMesh)
	if err != nil {
		t.Fatalf("ParseCorpus(cMesh): %v", err)
	}
	grMesh1, err := DifferentiateTarget(cMesh, "kernel.sumMesh:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("Finding #2 DifferentiateTarget(sumMesh:): %v", err)
	}
	grMesh2, err := DifferentiateTarget(cMesh, "kernel.onlyScale:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("Finding #2 DifferentiateTarget(onlyScale:): %v", err)
	}
	cMeshAug, err := ast.ParseCorpus(srcMesh + "\n" + grMesh1.FormatDecls(true) + "\n" + grMesh2.FormatDecls(true))
	if err != nil {
		t.Fatalf("Finding #2 ParseCorpus(cMeshAug): %v", err)
	}
	probsMesh := []LamProblem{
		{ID: "sumMesh:vjp:", Tests: []LamTestCase{{
			In: []any{map[string]any{"vals": []any{1.5, 2.5, 3.5}, "idx": []any{2.0, 1.0, 0.0}}, 1.0},
			Out: map[string]any{"dM": map[string]any{
				"vals": []any{2.0, 2.0, 2.0},
				"idx":  []any{0.0, 0.0, 0.0},
			}},
		}}},
		{ID: "onlyScale:vjp:", Tests: []LamTestCase{{
			In: []any{map[string]any{"scale": 3.0, "vals": []any{1.0, 2.0}, "idx": []any{0.0, 1.0}}, 1.0},
			Out: map[string]any{"dM": map[string]any{
				"scale": 4.0,
				"vals":  []any{0.0, 0.0},
				"idx":   []any{0.0, 0.0},
			}},
		}}},
	}
	if _, err := VerifyLamCorpus(cMeshAug, probsMesh, false, checkMode); err != nil {
		t.Fatalf("Finding #2 VerifyLamCorpus(Mesh[C]): %v", err)
	}
	// Also test Split Fwd -> Bwd on `onlyScale:`!
	kdOSFwd := cMeshAug.KernelMap()["onlyScaleFwd:"]
	kdOSBwd := cMeshAug.KernelMap()["onlyScale_1_bwd:dOut:"]
	inOS, _, _, _, err := SpecializeKernelFromJSON(cMeshAug, cMeshAug.KernelMap()["onlyScale:"],
		[]any{map[string]any{"scale": 3.0, "vals": []any{1.0, 2.0}, "idx": []any{0.0, 1.0}}}, 12.0)
	if err != nil {
		t.Fatalf("Finding #2 Specialize(onlyScale:): %v", err)
	}
	fwdOutOS, err := NewVM(cMeshAug).EvalKernel(kdOSFwd, inOS)
	if err != nil {
		t.Fatalf("Finding #2 EvalKernel(onlyScaleFwd:): %v", err)
	}
	bwdOutOS, err := NewVM(cMeshAug).EvalKernel(kdOSBwd, []Value{*fwdOutOS.Right, FloatVal(1.0)})
	if err != nil {
		t.Fatalf("Finding #2 EvalKernel(onlyScale_1_bwd:dOut:): %v", err)
	}
	if bwdOutOS.Fields[0].Fields[0].F32 != 4.0 {
		t.Fatalf("Finding #2 onlyScale Bwd dM.scale = %v, want 4.0", bwdOutOS.Fields[0].Fields[0].F32)
	}

	// 3. Generated temps and block params never shadow or capture user parameter names like `v_1`, `p_1`, `el_1`..`el_8`.
	srcShadow := `module ShadowMod

kernel tricky: f32[N] xs v1: f32 v_1 el1: f32 el_1 el2: f32 el_2 el3: f32 el_3 el4: f32 el_4 d1: f32 d_1 -> f32 [
    (xs collect: [ :u | (u * v_1) + (el_1 * el_2) + (el_3 * el_4) + d_1 ])
        inject: 0.0 into: [ :a :b | a + b ]
]
`
	cShadow, err := ast.ParseCorpus(srcShadow)
	if err != nil {
		t.Fatalf("ParseCorpus(cShadow): %v", err)
	}
	grShadow, err := DifferentiateTarget(cShadow, "kernel.tricky:v1:el1:el2:el3:el4:d1:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("Finding #3 DifferentiateTarget(tricky:...): %v", err)
	}
	cShadowAug, err := ast.ParseCorpus(srcShadow + "\n" + grShadow.FormatDecls(true))
	if err != nil {
		t.Fatalf("Finding #3 ParseCorpus(cShadowAug): %v\n%s", err, grShadow.FormatDecls(true))
	}
	probsShadow := []LamProblem{{
		ID: "tricky:v1:el1:el2:el3:el4:d1:vjp:",
		Tests: []LamTestCase{{
			In: []any{[]any{2.0, 5.0}, 3.0, 7.0, 11.0, 13.0, 17.0, 19.0, 1.0},
			Out: map[string]any{
				"dXs":   []any{3.0, 3.0},
				"dV_1":  7.0,
				"dEl_1": 22.0,
				"dEl_2": 14.0,
				"dEl_3": 34.0,
				"dEl_4": 26.0,
				"dD_1":  2.0,
			},
		}},
	}}
	if _, err := VerifyLamCorpus(cShadowAug, probsShadow, false, checkMode); err != nil {
		t.Fatalf("Finding #3 VerifyLamCorpus(shadowing): %v", err)
	}

	// 4. Omitted/nil `"out"` fails `VerifyLamCorpus`, while explicit `"out": []` passes as W_dyn-only placeholder.
	if IsPlaceholderOutJSON(nil) {
		t.Fatalf("Finding #4: IsPlaceholderOutJSON(nil) returned true, want false")
	}
	if !IsPlaceholderOutJSON([]any{}) {
		t.Fatalf("Finding #4: IsPlaceholderOutJSON([]) returned false, want true")
	}
	cNilOut, err := ast.ParseCorpus(`kernel sq: f32 x -> f32 [ x * x ]`)
	if err != nil {
		t.Fatalf("ParseCorpus(cNilOut): %v", err)
	}
	if _, err := VerifyLamCorpus(cNilOut, []LamProblem{{
		ID:    "sq:",
		Tests: []LamTestCase{{In: []any{3.0}, Out: nil}},
	}}, true, "vm"); err == nil || !strings.Contains(err.Error(), "missing expected \"out\"") {
		t.Fatalf("Finding #4: expected missing \"out\" error on Out:nil, got %v", err)
	}
	if _, err := VerifyLamCorpus(cNilOut, []LamProblem{{
		ID:    "sq:",
		Tests: []LamTestCase{{In: []any{3.0}, Out: []any{}}},
	}}, true, "vm"); err != nil {
		t.Fatalf("Finding #4: explicit Out:[] placeholder should pass, got %v", err)
	}

	// 5. `LoadCorpusFileForGrad` retains imported shapes only referenced via slot readers so `-in "Triangle"` works.
	tmpDir := t.TempDir()
	geomImpPath := filepath.Join(tmpDir, "tri_defs.lam")
	if err := os.WriteFile(geomImpPath, []byte(`module TriDefs
shape Triangle { f32 a. f32 b. f32 c }
`), 0644); err != nil {
		t.Fatalf("WriteFile(tri_defs.lam): %v", err)
	}
	rootTriPath := filepath.Join(tmpDir, "use_tri.lam")
	if err := os.WriteFile(rootTriPath, []byte(`module UseTri
import 'tri_defs.lam'

perim: t [ t a + t b + t c ]
`), 0644); err != nil {
		t.Fatalf("WriteFile(use_tri.lam): %v", err)
	}
	cForGrad, err := ast.LoadCorpusFileForGrad(rootTriPath, "UseTri.perim:", "")
	if err != nil {
		t.Fatalf("Finding #5 LoadCorpusFileForGrad: %v", err)
	}
	triSh, err := ParseShapeSpecWithCorpus(cForGrad, "Triangle")
	if err != nil {
		t.Fatalf("Finding #5 ParseShapeSpecWithCorpus(Triangle) failed: %v", err)
	}
	if _, err := DifferentiateTarget(cForGrad, "UseTri.perim:", GradOptions{InShapes: []Shape{triSh}}); err != nil {
		t.Fatalf("Finding #5 DifferentiateTarget(UseTri.perim: -in Triangle) failed: %v", err)
	}

	// 6. Typoed problem IDs / untested non-AD kernels fail `VerifyLamCorpus` and `CheckUntestedCorpusKernels`,
	//    while `lam grad`-generated VJP/Fwd/Bwd kernels are exempted.
	cTypo, err := ast.ParseCorpus(`
kernel rotatePoint: f32 x by: f32 a -> f32 [ x * a ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cTypo): %v", err)
	}
	// Even with `requireAll = false`, 0 matched problems must fail!
	if _, err := VerifyLamCorpus(cTypo, []LamProblem{{
		ID:    "rotatePoints:by:",
		Tests: []LamTestCase{{In: []any{2.0, 3.0}, Out: 6.0}},
	}}, false, "vm"); err == nil {
		t.Fatalf("Finding #6: expected failure when problem ID rotatePoints:by: matches no kernel")
	}
	// With 2 non-AD kernels and only 1 tested problem, `requireAll = true` and `CheckUntestedCorpusKernels` fail!
	cTwoK, err := ast.ParseCorpus(`
kernel tested: f32 x -> f32 [ x * 2.0 ]
kernel forgotten: f32 x -> f32 [ x * 3.0 ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cTwoK): %v", err)
	}
	probsOne := []LamProblem{{ID: "tested:", Tests: []LamTestCase{{In: []any{4.0}, Out: 8.0}}}}
	if _, err := VerifyLamCorpus(cTwoK, probsOne, true, "vm"); err == nil || !strings.Contains(err.Error(), "forgotten:") {
		t.Fatalf("Finding #6: expected VerifyLamCorpus(requireAll=true) to fail on untested kernel forgotten:, got %v", err)
	}
	if uRes, uErr := CheckUntestedCorpusKernels(cTwoK, probsOne); uErr == nil || len(uRes) != 1 || uRes[0].ProblemID != "forgotten:" {
		t.Fatalf("Finding #6: expected CheckUntestedCorpusKernels to flag forgotten:, got %+v (%v)", uRes, uErr)
	}
	// Generated VJP/Fwd/Bwd kernels in `cReluAug` are exempted when `probs` only tests `reluInt:`!
	if _, err := VerifyLamCorpus(cReluAug, probsRelu[:1], true, "vm"); err != nil {
		t.Fatalf("Finding #6: expected generated VJP/Fwd/Bwd kernels to be exempted under requireAll=true, got %v", err)
	}

	// 7. `lam grad -split` on symbolic-dimension kernel zipping/mapping over a slice produces valid `[N]` Tape
	//    and computes exact gradients across Fwd -> Bwd and compiled backends!
	srcAdj := `module SliceSplit

kernel adjDot: f32[N] xs -> f32 [
    ((xs sliceFrom: 1 dropLast: 0) with: (xs sliceFrom: 0 dropLast: 1) collect: [ :p :q | p * q ])
        inject: 0.0 into: [ :s :v | s + v ]
]
`
	cAdj, err := ast.ParseCorpus(srcAdj)
	if err != nil {
		t.Fatalf("ParseCorpus(cAdj): %v", err)
	}
	grAdj, err := DifferentiateTarget(cAdj, "kernel.adjDot:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("Finding #7 DifferentiateTarget(adjDot: -split): %v", err)
	}
	cAdjAug, err := ast.ParseCorpus(srcAdj + "\n" + grAdj.FormatDecls(true))
	if err != nil {
		t.Fatalf("Finding #7 ParseCorpus(cAdjAug -split) failed: %v\n%s", err, grAdj.FormatDecls(true))
	}
	inAdj, inAdjShapes, _, _, err := SpecializeKernelFromJSON(cAdjAug, cAdjAug.KernelMap()["adjDot:"],
		[]any{[]any{2.0, 3.0, 5.0}}, 21.0)
	if err != nil {
		t.Fatalf("Finding #7 Specialize(adjDot:): %v", err)
	}
	kdAdjFwd := cAdjAug.KernelMap()["adjDotFwd:"]
	kdAdjBwd := cAdjAug.KernelMap()["adjDot_1_bwd:dOut:"]
	fwdAdjOut, err := NewVM(cAdjAug).EvalKernel(kdAdjFwd, inAdj)
	if err != nil {
		t.Fatalf("Finding #7 VM adjDotFwd:: %v", err)
	}
	if _, err := CompileKernel(cAdjAug, kdAdjFwd, inAdjShapes, fwdAdjOut.Shape, TargetC); err != nil {
		t.Fatalf("Finding #7 CompileKernel(adjDotFwd:, C): %v", err)
	}
	if _, err := CompileKernel(cAdjAug, kdAdjFwd, inAdjShapes, fwdAdjOut.Shape, TargetMetal); err != nil {
		t.Fatalf("Finding #7 CompileKernel(adjDotFwd:, Metal): %v", err)
	}
	bwdAdjIn := []Value{*fwdAdjOut.Right, FloatVal(1.0)}
	bwdAdjOut, err := NewVM(cAdjAug).EvalKernel(kdAdjBwd, bwdAdjIn)
	if err != nil {
		t.Fatalf("Finding #7 VM adjDot_1_bwd:dOut:: %v", err)
	}
	if _, err := CompileKernel(cAdjAug, kdAdjBwd, []Shape{fwdAdjOut.Right.Shape, ScalarShape(KindFloat)}, bwdAdjOut.Shape, TargetC); err != nil {
		t.Fatalf("Finding #7 CompileKernel(adjDot_1_bwd:dOut:, C): %v", err)
	}
	if HasCCompiler() {
		cFwdOut, err := EvalCompiledCKernel(cAdjAug, kdAdjFwd, inAdj, fwdAdjOut.Shape)
		if err != nil {
			t.Fatalf("Finding #7 C adjDotFwd:: %v", err)
		}
		cBwdOut, err := EvalCompiledCKernel(cAdjAug, kdAdjBwd, []Value{*cFwdOut.Right, FloatVal(1.0)}, bwdAdjOut.Shape)
		if err != nil {
			t.Fatalf("Finding #7 C adjDot_1_bwd:dOut:: %v", err)
		}
		if !ValuesApproxEqual(cBwdOut, bwdAdjOut, 1e-5, 1e-5) {
			t.Fatalf("Finding #7 C vs VM mismatch on adjDot Split Bwd: c=%s vm=%s", cBwdOut.String(), bwdAdjOut.String())
		}
	}
	wantAdjGrad := []float32{3.0, 7.0, 3.0}
	for i, w := range wantAdjGrad {
		if got := bwdAdjOut.Fields[0].Elems[i].F32; got != w {
			t.Fatalf("Finding #7 adjDot Split Bwd dXs[%d] = %v, want %v", i, got, w)
		}
	}

	// 8. `WriteGradToFile` without `-split` preserves previously generated Tape/Fwd/Bwd declarations!
	splitKeepPath := filepath.Join(tmpDir, "split_keep.lam")
	if err := os.WriteFile(splitKeepPath, []byte(`module SplitKeep

kernel heat: f32 x -> f32 [ x * x * 2.0 ]
`), 0644); err != nil {
		t.Fatalf("WriteFile(split_keep.lam): %v", err)
	}
	cSK1, err := ast.LoadCorpusFileForGrad(splitKeepPath, "kernel.heat:", "")
	if err != nil {
		t.Fatalf("Finding #8 LoadCorpusFileForGrad(1): %v", err)
	}
	resSK1, err := DifferentiateTarget(cSK1, "kernel.heat:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("Finding #8 DifferentiateTarget(1): %v", err)
	}
	if _, err := WriteGradToFile(splitKeepPath, resSK1, true); err != nil {
		t.Fatalf("Finding #8 WriteGradToFile(split=true): %v", err)
	}
	// Now re-run WITHOUT `-split`: `heatFwd:`, `heat_1_bwd:dOut:`, and `SplitKeep_Kernel_heat_1Tape` must survive!
	cSK2, err := ast.LoadCorpusFileForGrad(splitKeepPath, "kernel.heat:", "")
	if err != nil {
		t.Fatalf("Finding #8 LoadCorpusFileForGrad(2): %v", err)
	}
	resSK2, err := DifferentiateTarget(cSK2, "kernel.heat:", GradOptions{Split: false})
	if err != nil {
		t.Fatalf("Finding #8 DifferentiateTarget(2): %v", err)
	}
	if _, err := WriteGradToFile(splitKeepPath, resSK2, false); err != nil {
		t.Fatalf("Finding #8 WriteGradToFile(split=false): %v", err)
	}
	cSKLoaded, err := ast.LoadCorpusFile(splitKeepPath)
	if err != nil {
		t.Fatalf("Finding #8 LoadCorpusFile after non-split write: %v", err)
	}
	for _, sel := range []string{"heat:", "heat:vjp:", "heatFwd:", "heat_1_bwd:dOut:"} {
		if _, ok := cSKLoaded.KernelMap()[sel]; !ok {
			t.Fatalf("Finding #8: kernel %q missing after WriteGradToFile(split=false)", sel)
		}
	}
	if _, ok := cSKLoaded.ShapeMap()["SplitKeep_Kernel_heat_1Tape"]; !ok {
		t.Fatalf("Finding #8: Tape shape missing after WriteGradToFile(split=false)")
	}

	// 9. `ResizeKernelFromJSON` resizes ONLY the symbolic dimension `N`, leaving fixed inner `[3]` untouched even when fixture `N == 3`.
	cPts, err := ast.ParseCorpus(`
kernel scalePts: f32[N][3] pts by: f32 s -> f32[N][3] [
    pts collect: [ :p | p collect: [ :c | c * s ] ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cPts): %v", err)
	}
	kdPts := cPts.KernelMap()["scalePts:by:"]
	rawPts3x3 := []any{
		[]any{1.0, 2.0, 3.0},
		[]any{4.0, 5.0, 6.0},
		[]any{7.0, 8.0, 9.0},
	}
	resizedIns, resizedOut, err := ResizeKernelFromJSON(cPts, kdPts, []any{rawPts3x3, 2.0}, 1024)
	if err != nil {
		t.Fatalf("Finding #9 ResizeKernelFromJSON: %v", err)
	}
	if resizedIns[0].ArrayLen != 1024 || resizedIns[0].Elem.ArrayLen != 3 {
		t.Fatalf("Finding #9 resized input shape = %s, want f32[1024][3]", resizedIns[0].String())
	}
	if resizedOut.ArrayLen != 1024 || resizedOut.Elem.ArrayLen != 3 {
		t.Fatalf("Finding #9 resized output shape = %s, want f32[1024][3]", resizedOut.String())
	}
	if _, err := CompileKernel(cPts, kdPts, resizedIns, resizedOut, TargetC); err != nil {
		t.Fatalf("Finding #9 CompileKernel(scalePts:by: 1024x3): %v", err)
	}
}

func TestPR2VerificationReviewFixes(t *testing.T) {
	InitLamPrimitives()
	checkMode := "vm"
	if HasCCompiler() {
		checkMode = "both"
	}

	// 1. Self-recursion through unknown receiver with 2 implementors is rejected statically at load time.
	_, err := ast.ParseCorpus(`
shape A { f32 v }
shape B { f32 v }
A >> down: o [ self v <= 0.0 ifTrue: [ 0.0 ] ifFalse: [ o down: (A v: self v - 1.0) ] ]
B >> down: o [ 1.0 ]
kernel k: f32 x -> f32 [ (A v: x) down: (A v: x) ]
`)
	if err == nil || !strings.Contains(err.Error(), "cyclic method definition") {
		t.Fatalf("Item #1: expected cyclic method definition error on A >> down: o, got %v", err)
	}

	// 2. Two shapes Cx and Du whose `re` slots have different types (`f32` vs `Cx`), both defining `+` written `o re + self re`, load without false cycle.
	cCxDu, err := ast.ParseCorpus(`
shape Cx { f32 re. f32 im }
shape Du { Cx re. Cx eps }
Cx >> + o [ Cx re: (o re + self re) im: (o im + self im) ]
Du >> + o [ Du re: (o re + self re) eps: (o eps + self eps) ]
kernel addDu: f32 x -> f32 [
    | a b s |
    a := Du re: (Cx re: x im: 1.0) eps: (Cx re: 2.0 im: 3.0).
    b := Du re: (Cx re: 4.0 im: 5.0) eps: (Cx re: 6.0 im: 7.0).
    s := a + b.
    (s re re) + (s eps im)
]
`)
	if err != nil {
		t.Fatalf("Item #2: false cycle on Cx/Du 'o re + self re': %v", err)
	}
	if _, err := VerifyLamCorpus(cCxDu, []LamProblem{{
		ID:    "addDu:",
		Tests: []LamTestCase{{In: []any{3.5}, Out: 17.5}},
	}}, true, checkMode); err != nil {
		t.Fatalf("Item #2 VerifyLamCorpus(addDu:): %v", err)
	}

	// 3. Destructuring a mixed `{ f32. i32 }` slot of a nominal value shape never emits `ZeroCot` into the `i32` slot leaf.
	srcCell5 := `module Cell5Mod

shape Cell5 { f32 v. { f32. i32 } mix }

Cell5 >> twice [
    | p q |
    { p. q } := self mix.
    self v * self v + p
]

kernel runCell5: Cell5 c -> f32 [ c twice ]
`
	cCell5, err := ast.ParseCorpus(srcCell5)
	if err != nil {
		t.Fatalf("ParseCorpus(Cell5): %v", err)
	}
	grCell5, err := DifferentiateTarget(cCell5, "kernel.runCell5:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("Item #3 DifferentiateTarget(runCell5:): %v", err)
	}
	cCell5Aug, err := ast.ParseCorpus(srcCell5 + "\n" + grCell5.FormatDecls(true))
	if err != nil {
		t.Fatalf("Item #3 ParseCorpus(Cell5 + VJP): %v\n%s", err, grCell5.FormatDecls(true))
	}
	// runCell5(Cell5(v=3.0, mix={5.0, 9})) = 9 + 5 = 14; d/dv = 6.0, d/dmix = {1.0, 0}.
	if _, err := VerifyLamCorpus(cCell5Aug, []LamProblem{
		{
			ID: "runCell5:",
			Tests: []LamTestCase{{
				In:  []any{map[string]any{"v": 3.0, "mix": map[string]any{"pair": []any{5.0, 9.0}}}},
				Out: 14.0,
			}},
		},
		{
			ID: "runCell5:vjp:",
			Tests: []LamTestCase{{
				In: []any{
					map[string]any{"v": 3.0, "mix": map[string]any{"pair": []any{5.0, 9.0}}},
					2.0,
				},
				Out: map[string]any{
					"dC": map[string]any{
						"v":   12.0,
						"mix": map[string]any{"pair": []any{2.0, 0.0}},
					},
				},
			}},
		},
	}, false, checkMode); err != nil {
		t.Fatalf("Item #3 VerifyLamCorpus(runCell5:vjp:): %v", err)
	}

	// 4. Metal scratch buffer cap: N=12000 scan fits within 12288-word (48 KB) Metal stack budget, while N=16384 and N=32768 scan reject cleanly;
	//    meanwhile lazy pull-array `ifTrue:ifFalse:` streams on Metal at N=16384 and N=32768 with 0 stack words!
	cMetalCap, err := ast.ParseCorpus(`
kernel bigScan: f32[N] xs -> f32[N] [ xs scan: 0.0 into: [ :a :x | a + x ] ]
kernel bigLazyBranch: f32[N] xs flag: i32 q -> f32[N] [
    (q > 0) ifTrue: [ xs collect: [ :x | x * 2.0 ] ] ifFalse: [ xs collect: [ :x | x + 1.0 ] ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cMetalCap): %v", err)
	}
	kdBigScan := cMetalCap.KernelMap()["bigScan:"]
	kdBigBr := cMetalCap.KernelMap()["bigLazyBranch:flag:"]
	if _, err := CompileKernel(cMetalCap, kdBigScan, []Shape{ArrayShape(12000, ScalarShape(KindFloat))}, ArrayShape(12000, ScalarShape(KindFloat)), TargetMetal); err != nil {
		t.Fatalf("Item #4: expected N=12000 scan to compile on Metal, got %v", err)
	}
	if HasMetalDevice() {
		in12k := floatArrayVal(t, 12000, func(i int) float32 { return 1.0 })
		got12k, err := EvalCompiledMetalKernel(cMetalCap, kdBigScan, []Value{in12k}, ArrayShape(12000, ScalarShape(KindFloat)))
		if err != nil {
			t.Fatalf("Item #4: live Metal execution of N=12000 scan failed: %v", err)
		}
		if got12k.Elems[11999].F32 != 12000.0 {
			t.Fatalf("Item #4: live Metal N=12000 scan last elem = %v, want 12000", got12k.Elems[11999].F32)
		}
		in16k := floatArrayVal(t, 16384, func(i int) float32 { return 3.0 })
		gotBr16k, err := EvalCompiledMetalKernel(cMetalCap, kdBigBr, []Value{in16k, IntVal(1)}, ArrayShape(16384, ScalarShape(KindFloat)))
		if err != nil {
			t.Fatalf("Item #4: live Metal execution of N=16384 lazy branch failed: %v", err)
		}
		if gotBr16k.Elems[16383].F32 != 6.0 {
			t.Fatalf("Item #4: live Metal N=16384 lazy branch last elem = %v, want 6", gotBr16k.Elems[16383].F32)
		}
	}
	for _, overN := range []int{16384, 32768} {
		sh := ArrayShape(overN, ScalarShape(KindFloat))
		if _, err := CompileKernel(cMetalCap, kdBigScan, []Shape{sh}, sh, TargetMetal); err == nil || !strings.Contains(err.Error(), "exceeds Metal per-thread memory limit") {
			t.Fatalf("Item #4: expected N=%d scan to fail CompileKernel(TargetMetal) with memory limit, got %v", overN, err)
		}
		mkBr, err := CompileKernel(cMetalCap, kdBigBr, []Shape{sh, ScalarShape(KindInt)}, sh, TargetMetal)
		if err != nil {
			t.Fatalf("Item #4: expected N=%d lazy branch to stream cleanly on Metal, got %v", overN, err)
		}
		if strings.Contains(mkBr.Source, "phiarr") {
			t.Fatalf("Item #4: expected N=%d lazy branch on Metal to use 0 phiarr stack arrays", overN)
		}
	}

	// 5. Linear/polynomial code size on multi-read `self` (`Array >> twiceSelf`) and above-cap Metal shift chains.
	var sbTwice strings.Builder
	sbTwice.WriteString("Array >> twiceSelf [ self with: self collect: [ :a :b | a * 0.5 + b ] ]\n")
	sbTwice.WriteString("kernel chain12: f32[N] xs -> f32[N] [\n    xs")
	for i := 0; i < 12; i++ {
		sbTwice.WriteString(" twiceSelf")
	}
	sbTwice.WriteString("\n]\n")
	sbTwice.WriteString("kernel shift16: f32[N] xs -> f32[N] [\n    | x |\n    x := xs.\n")
	for i := 0; i < 16; i++ {
		sbTwice.WriteString("    x := x with: (x rotate: 1) collect: [ :a :b | (a + b) * 0.5 ].\n")
	}
	sbTwice.WriteString("    x\n]\n")
	cChains, err := ast.ParseCorpus(sbTwice.String())
	if err != nil {
		t.Fatalf("ParseCorpus(cChains): %v", err)
	}
	for _, n := range []int{8, 4096} {
		sh := ArrayShape(n, ScalarShape(KindFloat))
		ck12, err := CompileKernel(cChains, cChains.KernelMap()["chain12:"], []Shape{sh}, sh, TargetC)
		if err != nil {
			t.Fatalf("Item #5 CompileKernel(chain12: C N=%d): %v", n, err)
		}
		mk12, err := CompileKernel(cChains, cChains.KernelMap()["chain12:"], []Shape{sh}, sh, TargetMetal)
		if err != nil {
			t.Fatalf("Item #5 CompileKernel(chain12: Metal N=%d): %v", n, err)
		}
		if lines := strings.Count(mk12.Source, "\n"); lines > 250 {
			t.Fatalf("Item #5: expected linear Metal codegen for 12x twiceSelf at N=%d, got %d lines (<250 expected)", n, lines)
		}
		if lines := strings.Count(ck12.Source, "\n"); lines > 350 {
			t.Fatalf("Item #5: expected linear C codegen for 12x twiceSelf at N=%d, got %d lines (<350 expected)", n, lines)
		}
	}
	sh4096 := ArrayShape(4096, ScalarShape(KindFloat))
	mkShift16, err := CompileKernel(cChains, cChains.KernelMap()["shift16:"], []Shape{sh4096}, sh4096, TargetMetal)
	if err != nil {
		t.Fatalf("Item #5 CompileKernel(shift16: Metal N=4096): %v", err)
	}
	if lines := strings.Count(mkShift16.Source, "\n"); lines > 800 {
		t.Fatalf("Item #5: expected polynomial O(stages^2) Metal codegen for 16x shift chain at N=4096, got %d lines", lines)
	}
	// Verify numerical correctness of 12x twiceSelf (`(1.5)^12 * 2.0 = 259.4926758`).
	want12 := float64(2.0 * math.Pow(1.5, 12))
	if _, err := VerifyLamCorpus(cChains, []LamProblem{{
		ID:    "chain12:",
		Tests: []LamTestCase{{In: []any{[]any{2.0, 2.0, 2.0, 2.0}}, Out: []any{want12, want12, want12, want12}}},
	}}, false, checkMode); err != nil {
		t.Fatalf("Item #5 VerifyLamCorpus(chain12:): %v", err)
	}

	// 6 & Also-Noticed #1. Regenerating stale `lam grad -write` with TWO stale generated groups AND when a caller already invokes the VJP.
	tmpDir := t.TempDir()
	gradWriteHelper := func(path, target, custom string, inSpecs []string) error {
		c, lErr := ast.LoadCorpusFileForGrad(path, target, custom)
		if lErr != nil {
			return lErr
		}
		var inSh []Shape
		for _, sp := range inSpecs {
			s, sErr := ParseShapeSpecWithCorpus(c, sp)
			if sErr != nil {
				return sErr
			}
			inSh = append(inSh, s)
		}
		res, dErr := DifferentiateTarget(c, target, GradOptions{InShapes: inSh, CustomName: custom})
		if dErr != nil {
			return dErr
		}
		_, wErr := WriteGradToFile(path, res, false)
		return wErr
	}

	twoStalePath := filepath.Join(tmpDir, "two_stale.lam")
	if err := os.WriteFile(twoStalePath, []byte(`module TwoStale

shape Foo { f32 x. f32 y }
Foo >> norm2 [ self x * self x + (self y * self y) ]
Foo >> sum [ self x + self y ]
`), 0644); err != nil {
		t.Fatalf("WriteFile(twoStalePath): %v", err)
	}
	if err := gradWriteHelper(twoStalePath, "Foo.norm2", "", []string{"Foo"}); err != nil {
		t.Fatalf("Item #6 initial Foo.norm2 grad: %v", err)
	}
	if err := gradWriteHelper(twoStalePath, "Foo.sum", "", []string{"Foo"}); err != nil {
		t.Fatalf("Item #6 initial Foo.sum grad: %v", err)
	}
	// Add a third slot `f32 z` to `Foo` while keeping both stale VJPs in the file:
	oldBytes, _ := os.ReadFile(twoStalePath)
	staleSrc := strings.Replace(string(oldBytes), "shape Foo { f32 x. f32 y }", "shape Foo { f32 x. f32 y. f32 z }", 1)
	staleSrc = strings.Replace(staleSrc, "Foo >> sum [ self x + self y ]", "Foo >> sum [ self x + self y + self z ]", 1)
	if err := os.WriteFile(twoStalePath, []byte(staleSrc), 0644); err != nil {
		t.Fatalf("WriteFile(staleSrc): %v", err)
	}
	if err := gradWriteHelper(twoStalePath, "Foo.norm2", "", []string{"Foo"}); err != nil {
		t.Fatalf("Item #6 regenerate Foo.norm2 while Foo.sumVjp: is stale: %v", err)
	}
	if err := gradWriteHelper(twoStalePath, "Foo.sum", "", []string{"Foo"}); err != nil {
		t.Fatalf("Item #6 regenerate Foo.sum second: %v", err)
	}
	if _, err := ast.LoadCorpusFile(twoStalePath); err != nil {
		t.Fatalf("Item #6 full LoadCorpusFile after regenerating both stale VJPs: %v", err)
	}

	// Caller already calling `Main norm: x vjp: 1.0`:
	callerPath := filepath.Join(tmpDir, "caller_vjp.lam")
	if err := os.WriteFile(callerPath, []byte(`module Main

norm: x [ x * x ]
`), 0644); err != nil {
		t.Fatalf("WriteFile(callerPath): %v", err)
	}
	if err := gradWriteHelper(callerPath, "Main.norm:", "", []string{"f32"}); err != nil {
		t.Fatalf("Also-Noticed #1 initial Main.norm: grad: %v", err)
	}
	cbBytes, _ := os.ReadFile(callerPath)
	withCaller := string(cbBytes) + "\nkernel k: f32 x -> f32 [ (Main norm: x vjp: 1.0) dX ]\n"
	if err := os.WriteFile(callerPath, []byte(withCaller), 0644); err != nil {
		t.Fatalf("WriteFile(withCaller): %v", err)
	}
	if err := gradWriteHelper(callerPath, "Main.norm:", "", []string{"f32"}); err != nil {
		t.Fatalf("Also-Noticed #1 re-running lam grad -write when kernel k calls Main norm:vjp:: %v", err)
	}
	if _, err := ast.LoadCorpusFile(callerPath); err != nil {
		t.Fatalf("Also-Noticed #1 LoadCorpusFile after re-write: %v", err)
	}

	// 7. Cross-target `-name` collision: `-word kernel.fooFwd: -name s:vjp:` then `-word kernel.sumSq: -name s:vjp:` is refused!
	crossPath := filepath.Join(tmpDir, "cross_name.lam")
	if err := os.WriteFile(crossPath, []byte(`module Main

kernel fooFwd: f32 x -> f32 [ x * 3.0 ]
kernel sumSq: f32 x -> f32 [ x * x ]
`), 0644); err != nil {
		t.Fatalf("WriteFile(crossPath): %v", err)
	}
	if err := gradWriteHelper(crossPath, "kernel.fooFwd:", "s:vjp:", nil); err != nil {
		t.Fatalf("Item #7 first -name s:vjp: write: %v", err)
	}
	savedCross, _ := os.ReadFile(crossPath)
	if err := gradWriteHelper(crossPath, "kernel.sumSq:", "s:vjp:", nil); err == nil || !strings.Contains(err.Error(), "s:vjp:") {
		t.Fatalf("Item #7: expected cross-target -name s:vjp: collision error, got %v", err)
	}
	afterCross, _ := os.ReadFile(crossPath)
	if string(afterCross) != string(savedCross) {
		t.Fatalf("Item #7: crossPath modified after rejected cross-target -name overwrite")
	}

	// 8. Synthetic benchmark input on a `.lam` 3D `shift3d:by:` stencil kernel `laplacian:dims:dtAlpha:` with `N=4096` builds a `bench_c` that runs cleanly!
	if HasCCompiler() {
		cHeat, err := ast.ParseCorpus(`
shape HeatCell { Float u. Float lap }
Array >> addShifted: uField dims: dims delta: delta [
    self with: (uField shift3d: dims by: delta) collect: [ :acc :nb | acc + nb ]
]
kernel laplacian: HeatCell[N] cells dims: { i32. i32. i32 } dims dtAlpha: f32 dtAlpha -> HeatCell[N] [
    | u lap |
    u := cells collect: [ :c | c u ].
    lap := u collect: [ :v | v * -6.0 ].
    lap := lap addShifted: u dims: dims delta: { 1. 0. 0 }.
    lap := lap addShifted: u dims: dims delta: { -1. 0. 0 }.
    lap := lap addShifted: u dims: dims delta: { 0. 1. 0 }.
    lap := lap addShifted: u dims: dims delta: { 0. -1. 0 }.
    lap := lap addShifted: u dims: dims delta: { 0. 0. 1 }.
    lap := lap addShifted: u dims: dims delta: { 0. 0. -1 }.
    u with: lap collect: [ :v :l | HeatCell u: v lap: l ]
]
`)
		if err != nil {
			t.Fatalf("Item #8 ParseCorpus(cHeat): %v", err)
		}
		kdLap := cHeat.KernelMap()["laplacian:dims:dtAlpha:"]
		inSh, outSh, err := SpecializeKernelDims(cHeat, kdLap, "N=4096")
		if err != nil {
			t.Fatalf("Item #8 SpecializeKernelDims: %v", err)
		}
		benchDir := filepath.Join(tmpDir, "heat_bench")
		if _, _, err := BuildBenchmarkBinariesFromShapes(cHeat, kdLap, inSh, outSh, benchDir); err != nil {
			t.Fatalf("Item #8 BuildBenchmarkBinariesFromShapes: %v", err)
		}
		outCmd, err := exec.Command(filepath.Join(benchDir, "bench_c"), filepath.Join(benchDir, "input_c.bin"), filepath.Join(benchDir, "output.bin"), "2").CombinedOutput()
		if err != nil {
			t.Fatalf("Item #8 bench_c failed on synthetic N=4096 dims input: %v (%s)", err, string(outCmd))
		}
		if HasMetalDevice() {
			outMtl, err := exec.Command(filepath.Join(benchDir, "bench_metal"), filepath.Join(benchDir, "input.bin"), filepath.Join(benchDir, "output_mtl.bin"), "2").CombinedOutput()
			if err != nil {
				t.Fatalf("Item #8 bench_metal failed on synthetic N=4096 dims input: %v (%s)", err, string(outMtl))
			}
		}
	}

	// 9. Also-Noticed #2: `ValuesApproxEqual` matches `+Inf == +Inf` / `-Inf == -Inf`, and `makeInf:` raises unified `FAULT_NONFINITE`.
	if !ValuesApproxEqual(FloatVal64(math.Inf(1)), FloatVal64(math.Inf(1)), 1e-13, 1e-13) ||
		!ValuesApproxEqual(FloatVal64(math.Inf(-1)), FloatVal64(math.Inf(-1)), 1e-13, 1e-13) ||
		ValuesApproxEqual(FloatVal64(math.Inf(1)), FloatVal64(math.Inf(-1)), 1e-13, 1e-13) {
		t.Fatalf("Also-Noticed #2: expected ValuesApproxEqual to match identical signed infinities only")
	}
	cInf, err := ast.ParseCorpus(`
kernel makeInf: f32 x -> f32 [ x exp ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cInf): %v", err)
	}
	if _, err := VerifyLamCorpus(cInf, []LamProblem{{
		ID:    "makeInf:",
		Tests: []LamTestCase{{In: []any{1000.0}, Fault: "FAULT_NONFINITE"}},
	}}, true, checkMode); err != nil {
		t.Fatalf("Also-Noticed #2: expected makeInf FAULT_NONFINITE parity across %s, got %v", checkMode, err)
	}

	// 10. Also-Noticed #3: `i32` inputs and results above `2^24` (`2082717209`, `-1`, `INT32_MAX`, `INT32_MIN`) preserve exact 32-bit values!
	cBigI32, err := ast.ParseCorpus(`
kernel bigHash: i32 x -> { i32. { i32. i32 } } [
    | a |
    a := x + 1082717209.
    { a. { -1. 2147483647 } }
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cBigI32): %v", err)
	}
	bigHashMode := checkMode
	if HasMetalDevice() {
		bigHashMode = "all"
	}
	if _, err := VerifyLamCorpus(cBigI32, []LamProblem{{
		ID: "bigHash:",
		Tests: []LamTestCase{{
			In:  []any{1000000000.0},
			Out: map[string]any{"pair": []any{2082717209.0, map[string]any{"pair": []any{-1.0, 2147483647.0}}}},
		}},
	}}, true, bigHashMode); err != nil {
		t.Fatalf("Also-Noticed #3 VerifyLamCorpus(bigHash:): %v", err)
	}

	// 11. Also-Noticed #4: Unmatched problem ID fails even without `-all` when another problem matches, and `"tests": []` fails!
	cTwo, err := ast.ParseCorpus(`
kernel first: f32 x -> f32 [ x + 1.0 ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cTwo): %v", err)
	}
	if _, err := VerifyLamCorpus(cTwo, []LamProblem{
		{ID: "first:", Tests: []LamTestCase{{In: []any{2.0}, Out: 3.0}}},
		{ID: "nonExistent:", Tests: []LamTestCase{{In: []any{2.0}, Out: 3.0}}},
	}, false, "vm"); err == nil || !strings.Contains(err.Error(), "missing kernel nonExistent:") {
		t.Fatalf("Also-Noticed #4: expected missing kernel error even with requireAll=false, got %v", err)
	}
	if _, err := VerifyLamCorpus(cTwo, []LamProblem{
		{ID: "first:", Tests: []LamTestCase{}},
	}, false, "vm"); err == nil || !strings.Contains(err.Error(), "no test fixtures") {
		t.Fatalf("Also-Noticed #4: expected empty tests:[] to fail VerifyLamCorpus, got %v", err)
	}
}

func TestPR2ReReviewFixes(t *testing.T) {
	InitLamPrimitives()
	checkMode := "vm"
	if HasCCompiler() {
		checkMode = "both"
	}

	// 1. Non-recursive methods sending their own selector to a destructured tuple element, helper result,
	//    or disjoint polymorphic parameter (`Duo >> area`, `Duo >> first`, `A >> down: o` passed `B`).
	cDuo, err := ast.ParseCorpus(`
shape Tri { f32 b. f32 h }
shape Duo { { Tri. Tri } pair }
Tri >> area [ self b * self h * 0.5 ]
Duo >> first [ | a b | { a. b } := self pair. a ]
Duo >> area [ | a b | { a. b } := self pair. a area + b area ]
Duo >> firstArea2 [ self first area * 2.0 ]
shape A { f32 v }
shape B { f32 v }
A >> down: o [ o down: self ]
B >> down: o [ o v + self v ]
kernel k1: f32 x -> f32 [ (Duo pair: { Tri b: x h: 2.0. Tri b: 1.0 h: 2.0 }) area ]
kernel k2: f32 x -> f32 [ (Duo pair: { Tri b: x h: 2.0. Tri b: 1.0 h: 2.0 }) firstArea2 ]
kernel k3: f32 x -> f32 [ (A v: x) down: (B v: 1.0) ]
`)
	if err != nil {
		t.Fatalf("Inline #1: unexpected false cycle error: %v", err)
	}
	if _, err := VerifyLamCorpus(cDuo, []LamProblem{
		{ID: "k1:", Tests: []LamTestCase{{In: []any{3.0}, Out: 4.0}}},
		{ID: "k2:", Tests: []LamTestCase{{In: []any{3.0}, Out: 6.0}}},
		{ID: "k3:", Tests: []LamTestCase{{In: []any{3.0}, Out: 4.0}}},
	}, true, checkMode); err != nil {
		t.Fatalf("Inline #1 VerifyLamCorpus: %v", err)
	}

	// 2. Optional pull-array materialization on Metal preserves scratch budget for mandatory `scan:into:`
	//    (`chainScan:` at N=2048), two 7000-word scans fit in 16000-word Metal budget, and cumulative overflow
	//    reports running total while still writing `kernel.c` in `BuildBenchmarkBinariesFromShapes`.
	cChainScan, err := ast.ParseCorpus(`
Array >> twiceSelf [ self with: self collect: [ :a :b | a * 0.5 + b ] ]
kernel chainScan: f32[N] xs -> f32[N] [
    (xs twiceSelf twiceSelf twiceSelf twiceSelf twiceSelf twiceSelf twiceSelf) scan: 0.0 into: [ :a :x | a + x ]
]
kernel twoScans: f32[N] xs -> f32[N] [
    | s1 s2 |
    s1 := xs scan: 0.0 into: [ :a :x | a + x ].
    s2 := xs scan: 0.0 into: [ :a :x | a + (x * 2.0) ].
    s1 with: s2 collect: [ :a :b | a + b ]
]
kernel threeScans: f32[N] xs -> f32[N] [
    | s1 s2 s3 |
    s1 := xs scan: 0.0 into: [ :a :x | a + x ].
    s2 := s1 scan: 0.0 into: [ :a :x | a + x ].
    s3 := s2 scan: 0.0 into: [ :a :x | a + x ].
    s3
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cChainScan): %v", err)
	}
	sh2048 := ArrayShape(2048, ScalarShape(KindFloat))
	if _, err := CompileKernel(cChainScan, cChainScan.KernelMap()["chainScan:"], []Shape{sh2048}, sh2048, TargetMetal); err != nil {
		t.Fatalf("Inline #2: expected chainScan: at N=2048 to compile on Metal, got %v", err)
	}
	sh7000 := ArrayShape(7000, ScalarShape(KindFloat))
	if _, err := CompileKernel(cChainScan, cChainScan.KernelMap()["twoScans:"], []Shape{sh7000}, sh7000, TargetMetal); err != nil {
		t.Fatalf("Inline #2: expected two 7000-word scans to compile on Metal, got %v", err)
	}
	if HasCCompiler() {
		tmpDir := t.TempDir()
		chainDir := filepath.Join(tmpDir, "chain_scan_bench")
		if _, _, err := BuildBenchmarkBinariesFromShapes(cChainScan, cChainScan.KernelMap()["chainScan:"], []Shape{sh2048}, sh2048, chainDir); err != nil {
			t.Fatalf("Inline #2 BuildBenchmarkBinariesFromShapes(chainScan: N=2048): %v", err)
		}
		if HasMetalDevice() {
			outMtl, err := exec.Command(filepath.Join(chainDir, "bench_metal"), filepath.Join(chainDir, "input.bin"), filepath.Join(chainDir, "output_mtl.bin"), "2").CombinedOutput()
			if err != nil {
				t.Fatalf("Inline #2 bench_metal(chainScan: N=2048) failed: %v (%s)", err, string(outMtl))
			}
			in7k := floatArrayVal(t, 7000, func(i int) float32 { return 1.0 })
			got7k, err := EvalCompiledMetalKernel(cChainScan, cChainScan.KernelMap()["twoScans:"], []Value{in7k}, sh7000)
			if err != nil || got7k.Elems[6999].F32 != 21000.0 {
				t.Fatalf("Inline #2 live Metal twoScans: N=7000 got (%v, err=%v), want last=21000", got7k.Elems[6999].F32, err)
			}
		}
		// Metal scratch overflow (N=18000 > 16000) fails Metal while still writing `kernel.c`!
		overDir := filepath.Join(tmpDir, "over_bench")
		sh18k := ArrayShape(18000, ScalarShape(KindFloat))
		_, _, overErr := BuildBenchmarkBinariesFromShapes(cChainScan, cChainScan.KernelMap()["threeScans:"], []Shape{sh18k}, sh18k, overDir)
		if overErr == nil || !strings.Contains(overErr.Error(), "Metal per-thread memory limit") {
			t.Fatalf("Inline #2: expected Metal scratch overflow error, got %v", overErr)
		}
		if _, statErr := os.Stat(filepath.Join(overDir, "kernel.c")); statErr != nil {
			t.Fatalf("Inline #2: expected kernel.c to be written even when Metal scratch limit fails: %v", statErr)
		}
	}

	// 3. `LoadCorpusFileForGrad` rejects a corpus with a broken unrelated hand-written kernel (rather than pruning it).
	brokenPath := filepath.Join(t.TempDir(), "broken_sibling.lam")
	if err := os.WriteFile(brokenPath, []byte(`module Main
kernel good: f32 x -> f32 [ x * x ]
kernel bad: f32 x -> f32 [ x unknownSelectorXYZ ]
`), 0644); err != nil {
		t.Fatalf("WriteFile(brokenPath): %v", err)
	}
	if _, err := ast.LoadCorpusFileForGrad(brokenPath, "kernel.good:", ""); err == nil || !strings.Contains(err.Error(), "unknownSelectorXYZ") {
		t.Fatalf("expected LoadCorpusFileForGrad to report broken unrelated hand-written kernel error, got %v", err)
	}
}
