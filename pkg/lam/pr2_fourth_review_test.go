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

// vmAndC evaluates a single-dispatch kernel on the VM and, when a C compiler is available, on the C backend,
// requiring the two to agree. It returns the generated C source either way.
func vmAndC(t *testing.T, label string, cRaw *ast.Corpus, sel string, inVals []Value) string {
	t.Helper()
	c := asSingleKernelScalaCorpus(cRaw)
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

	// 1. An `if/else` arm whose array result lives in a heap scratch buffer (> 8192 words) must
	//    not be freed before the phi copy reads it.
	cArm, err := ast.ParseScalaLay(`
package armheap

kernel def prefixIf(xs: Arr[F32, 10000], f: F32): Arr[F32, 10000] =
  if (f > 0.0f) xs.scan(0.0f) { (a, x) => a + x } else xs
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cArm): %v", err)
	}
	const bigN = 10000
	bigXs := floatArrayVal(t, bigN, func(i int) float32 { return float32(i%7) * 0.25 })
	for _, flag := range []float32{1, -1} {
		src := vmAndC(t, "Finding #1", cArm, "prefixIf", []Value{bigXs, FloatVal(flag)})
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
	//    (here: the initial accumulator of foldLeft), frees its buffer inside the element loop.
	cRows, err := ast.ParseScalaLay(`
package rowheap

kernel def rowPrefix(rows: Arr[Arr[F32, 9000], 2], ws: Arr[F32, 3]): Arr[Arr[F32, 9000], 2] = {
  val init = rows.map { r => r.scan(0.0f) { (a, x) => a + x } }
  ws.foldLeft(init) { (acc, w) => acc.map { r => r.map { v => v * w } } }
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cRows): %v", err)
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
	vmAndC(t, "Finding #2", cRows, "rowPrefix", []Value{rowsVal, wsVal})

	// 3. The VM infers the untaken arm's shape once per block, not once per evaluation.
	cHotRaw, err := ast.ParseScalaLay(`
package hotbranch

kernel def relu2(xs: Arr[F32, 200000]): Arr[F32, 200000] =
  xs.map { x => if (x > 0.0f) x * 2.0f else 0.0f - x }
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cHot): %v", err)
	}
	cHot := asSingleKernelScalaCorpus(cHotRaw)
	hotXs := floatArrayVal(t, 200000, func(i int) float32 { return float32(i%9) - 4 })
	vmHot := NewVM(cHot)
	outHot, err := vmHot.EvalKernel(cHot.KernelMap()["relu2"], []Value{hotXs})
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

	// A closure capturing a varying integer still shares one cache entry, and int/float arms in `.lam` still promote.
	cHotIdx, err := ast.ParseScalaLam(`
package hotidx

def pickIdx(xs) =
  (0 until 4).map { i => if (xs(i) > 0.0) i else 0.5.toF32 }
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cHotIdx): %v", err)
	}
	vmIdx := NewVM(cHotIdx)
	outIdx, err := vmIdx.EvalMethod(cHotIdx.ModuleMethodMap()["hotidx.pickIdx"], []Value{floatArrayVal(t, 4, func(i int) float32 { return float32(i) - 1.5 })})
	if err != nil {
		t.Fatalf("Finding #3 pickIdx: %v", err)
	}
	wantIdx := []float32{0.5, 0.5, 2, 3}
	for i, w := range wantIdx {
		if outIdx.Elems[i].Kind != KindFloat || float32(outIdx.Elems[i].AsF64()) != w {
			t.Fatalf("Finding #3 pickIdx[%d] = %v (%s), want %v", i, outIdx.Elems[i].AsF64(), outIdx.Elems[i].Shape.String(), w)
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

	// 4 (review finding 3). In Scala `.lay`, instance method `Complex.scale(k)`, top-level `@grad def scale(x: F32)`,
	//    and an unrelated hand-written `def scaleFwd(x: F32)` coexist cleanly in memory without colliding or dropping helpers.
	writeFile("strip_mod.lam", `package stripmod

case class Complex(re, im) {
  def scale(k) = Complex(re * k, im * k)
}
`)
	stripLay := writeFile("strip_mod.lay", `package stripmod

@grad
def scale(x: F32): F32 = x * 3.0f

def scaleFwd(x: F32): F32 = x + 1.0f

@grad
def complexScale(z: Complex[F32], k: F32): Complex[F32] = z.scale(k)

kernel def evalStrip(z: Complex[F32], x: F32): F32 = {
  val g1 = scale.vjp(x)(1.0f)
  val g2 = complexScale.vjp(z, x)(Complex(1.0f, 1.0f))
  g1.x + g2.k + scaleFwd(x)
}
`)
	cStrip, err := ast.LoadCorpusFile(stripLay)
	if err != nil {
		t.Fatalf("Finding #3 LoadCorpusFile(strip_mod.lay): %v", err)
	}
	if _, err := VerifyLamCorpus(cStrip, []LamProblem{{
		ID: "evalStrip",
		Tests: []LamTestCase{{
			In:  []any{map[string]any{"re": 2.0, "im": 5.0}, 4.0},
			Out: 15.0, // 3.0 + (2.0 + 5.0) + 5.0
		}},
	}}, true, "vm"); err != nil {
		t.Fatalf("Finding #3 VerifyLamCorpus(evalStrip): %v", err)
	}
	stripDump, err := FormatScalaSynthesizedGrad(cStrip)
	if err != nil || !strings.Contains(stripDump, "grad scale {") || !strings.Contains(stripDump, "grad complexScale {") {
		t.Fatalf("Finding #3 FormatScalaSynthesizedGrad unexpected output (err=%v):\n%s", err, stripDump)
	}
	if _, err := ast.ParseScalaLay(stripDump); err == nil || !strings.Contains(err.Error(), "@synthesized") {
		t.Fatalf("Finding #3 expected ParseScalaLay to reject @synthesized dump, got %v", err)
	}

	// 5 (review finding 10). Same-file custom `grad area { ... }` override coexists cleanly with `@grad kernel def area`,
	//    while duplicate `kernel def` or duplicate `grad area` blocks are rejected at load time.
	cCustomArea, err := ast.ParseScalaLay(`
package usermod

@grad
kernel def area(x: F32): F32 = x * x

grad area {
  opaque type Tape = F32
  case class Grad(x: F32)

  def fwd(x: F32): (F32, Tape) = (x * x, x)
  def bwd(tape: Tape, dOut: F32): Grad = Grad(x = dOut * 100.0f)
}
`)
	if err != nil {
		t.Fatalf("Finding #10 custom grad area failed: %v", err)
	}
	if _, err := VerifyLamCorpus(cCustomArea, []LamProblem{
		{ID: "area", Tests: []LamTestCase{{In: []any{3.0}, Out: 9.0}}},
		{ID: "area.vjp", Tests: []LamTestCase{{In: []any{3.0, 2.0}, Out: map[string]any{"x": 200.0}}}},
	}, false, "vm"); err != nil {
		t.Fatalf("Finding #10 VerifyLamCorpus(custom grad area): %v", err)
	}
	if _, err := ast.ParseScalaLay(`
package usermod
kernel def area(x: F32): F32 = x * x
kernel def area(x: F32, d: F32): F32 = d * 100.0f
`); err == nil || !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("Finding #10 expected duplicate kernel def collision error, got %v", err)
	}

	// 6 (review finding 9). Multiple `@grad` kernels in one package each synthesize distinct `.fwd`, `.bwd`, `.vjp`
	//    entrypoints and deterministic `@synthesized` inspection dumps.
	cVar, err := ast.ParseScalaLay(`
package varmod

@grad
kernel def blendA(x: F32, y: F32): F32 = x * y + x

@grad
kernel def blendB(x: F32, y: F32): F32 = x * y + y
`)
	if err != nil {
		t.Fatalf("Finding #9 ParseScalaLay(cVar): %v", err)
	}
	kmVar := cVar.KernelMap()
	for _, sel := range []string{
		"blendA", "blendA.fwd", "blendA.bwd", "blendA.vjp",
		"blendB", "blendB.fwd", "blendB.bwd", "blendB.vjp",
	} {
		if _, ok := kmVar[sel]; !ok {
			t.Fatalf("Finding #9: missing synthesized kernel %q", sel)
		}
	}
	dumpVar1, err := FormatScalaSynthesizedGrad(cVar)
	if err != nil {
		t.Fatalf("Finding #9 FormatScalaSynthesizedGrad(1): %v", err)
	}
	dumpVar2, err := FormatScalaSynthesizedGrad(cVar)
	if err != nil || dumpVar1 != dumpVar2 {
		t.Fatalf("Finding #9 FormatScalaSynthesizedGrad is not idempotent/deterministic")
	}

	// 7 (review finding 5). Fixtures bind a shape dimension used as a product (`Buf2D[F32, N, N]` -> `N*N`),
	//    through any encoding ParseJSONValueAs accepts.
	cGrid, err := ast.ParseScalaLay(`
package gridprod

case class Grid[N](cells: Buf2D[F32, N, N], h: F32)

kernel def total[N](g: Grid[N]): F32 = {
  val cells = g.cells
  (0 until N).reduce2d(0 until N, 0.0f) { (r, c) => cells(r, c) }.sum * g.h
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cGrid): %v", err)
	}
	kdGrid := cGrid.KernelMap()["total"]
	cells16 := make([]any, 16)
	for i := range cells16 {
		cells16[i] = 1.0
	}
	var gridInVals []Value
	for label, raw := range map[string]any{
		"named": map[string]any{"cells": cells16, "h": 0.5},
		"tuple": map[string]any{"tuple": []any{cells16, 0.5}},
		"pair":  map[string]any{"pair": []any{cells16, 0.5}},
	} {
		inVals, inShapes, _, _, err := SpecializeKernelFromJSON(cGrid, kdGrid, []any{raw}, 8.0)
		if err != nil {
			t.Fatalf("Finding #5 (%s encoding): %v", label, err)
		}
		if got := inShapes[0].SlotShapes[0].ArrayLen; got != 16 {
			t.Fatalf("Finding #5 (%s encoding): cells length %d, want 16", label, got)
		}
		if label == "named" {
			gridInVals = inVals
		}
	}
	planGrid, err := LowerLayKernel(cGrid, kdGrid)
	if err != nil {
		t.Fatalf("Finding #5 LowerLayKernel(total): %v", err)
	}
	gotGridVal, err := EvalLayKernelWithDims(planGrid, map[string]int{"N": 4}, gridInVals)
	if err != nil || gotGridVal.AsF64() != 8.0 {
		t.Fatalf("Finding #5 EvalLayKernelWithDims(total): got=%v err=%v, want 8.0", gotGridVal, err)
	}
	cGridScale, err := ast.ParseScalaLay(`
package gridprod
case class Grid[N](cells: Buf2D[F32, N, N], h: F32)
kernel def scaleH[N](g: Grid[N]): F32 = g.h * 16.0f
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cGridScale): %v", err)
	}
	if _, err := VerifyLamCorpus(asSingleKernelScalaCorpus(cGridScale), []LamProblem{{ID: "scaleH", Tests: []LamTestCase{{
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

	// 9 (review finding 7). A dimension product (`Buf2D[F32, N, N]`) that does not fit in i32 is a clear error, not an overflow.
	cSq, err := ast.ParseScalaLay(`
package sqoverflow

kernel def sumSq[N](ys: Buf[F32, N], xs: Buf2D[F32, N, N]): F32 =
  ys(0) + xs(0, 0)
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cSq): %v", err)
	}
	kdSq := cSq.KernelMap()["sumSq"]
	if _, _, err := SpecializeKernelDims(cSq, kdSq, "N=2000000"); err == nil || !strings.Contains(err.Error(), "too large") {
		t.Fatalf("Finding #7: expected an overflow error for N=2000000 on Buf2D[F32, N, N], got %v", err)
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
	checkMode := "vm"
	if HasCCompiler() {
		checkMode = "both"
	}

	// 1. Mixed Int/Float `if/else` arms in `.lam` promote cleanly inside `DifferentiateBody`,
	//    and `@grad kernel def reluInt` verifies across VM and C.
	cReluLam, err := ast.ParseScalaLam(`
package reluint

def reluIntLam(x) =
  (if (x > 0.0) x * 3.0 else 0) + (if (x < 0.0) 1 else x * 2.0)
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cReluLam): %v", err)
	}
	mdReluLam := cReluLam.ModuleMethodMap()["reluint.reluIntLam"]
	grReluLam, err := DifferentiateBody(cReluLam, mdReluLam.Body, mdReluLam.Params, GradOptions{
		InShapes: []Shape{ScalarShape(KindFloat)},
	})
	if err != nil {
		t.Fatalf("Finding #1 DifferentiateBody(reluIntLam): %v", err)
	}
	if gPos := evalVMBodyFloats(t, cReluLam, grReluLam.VJPBody, grReluLam.ParamNames, []Value{FloatVal(2.0), FloatVal(1.0)}); gPos[0] != 5.0 {
		t.Fatalf("Finding #1 reluIntLam VJP(2.0) = %v, want 5.0", gPos)
	}
	if gNeg := evalVMBodyFloats(t, cReluLam, grReluLam.VJPBody, grReluLam.ParamNames, []Value{FloatVal(-2.0), FloatVal(1.0)}); gNeg[0] != 0.0 {
		t.Fatalf("Finding #1 reluIntLam VJP(-2.0) = %v, want 0.0", gNeg)
	}

	cRelu, err := ast.ParseScalaLay(`
package reluint

@grad
kernel def reluInt(x: F32): F32 =
  (if (x > 0.0f) x * 3.0f else 0.0f) + (if (x < 0.0f) 1.0f else x * 2.0f)
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cRelu): %v", err)
	}
	probsRelu := []LamProblem{
		{ID: "reluInt", Tests: []LamTestCase{
			{In: []any{2.0}, Out: 10.0},
			{In: []any{-2.0}, Out: 1.0},
		}},
		{ID: "reluInt.vjp", Tests: []LamTestCase{
			{In: []any{2.0, 1.0}, Out: map[string]any{"x": 5.0}},
			{In: []any{-2.0, 1.0}, Out: map[string]any{"x": 0.0}},
		}},
	}
	if _, err := VerifyLamCorpus(cRelu, probsRelu, false, checkMode); err != nil {
		t.Fatalf("Finding #1 VerifyLamCorpus(reluInt.vjp): %v", err)
	}

	// 2. `Struct.Cot` on parameterized container shapes with non-float buffer fields (`Mesh[C]`, `MeshScale[C]`)
	//    omits `idx: Buf[I32, C]` and synthesizes typed zero buffers for unused float fields in both `.vjp` and Split `.fwd`/`.bwd`.
	cMesh, err := ast.ParseScalaLay(`
package meshmod

case class Mesh[C](vals: Buf[F32, C], idx: Buf[I32, C])
case class MeshScale[C](scale: F32, vals: Buf[F32, C], idx: Buf[I32, C])

@grad
kernel def sumMesh[C](m: Mesh[C]): F32 =
  m.vals.map { b => b * 2.0f }.sum

@grad
kernel def onlyScale[C](m: MeshScale[C]): F32 =
  m.scale * 4.0f
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cMesh): %v", err)
	}
	probsMesh := []LamProblem{
		{ID: "sumMesh.vjp", Tests: []LamTestCase{{
			In: []any{map[string]any{"vals": []any{1.5, 2.5, 3.5}, "idx": []any{2.0, 1.0, 0.0}}, 1.0},
			Out: map[string]any{"m": map[string]any{
				"vals": []any{2.0, 2.0, 2.0},
			}},
		}}},
		{ID: "onlyScale.vjp", Tests: []LamTestCase{{
			In: []any{map[string]any{"scale": 3.0, "vals": []any{1.0, 2.0}, "idx": []any{0.0, 1.0}}, 1.0},
			Out: map[string]any{"m": map[string]any{
				"scale": 4.0,
				"vals":  []any{0.0, 0.0},
			}},
		}}},
	}
	if _, err := VerifyLamCorpus(cMesh, probsMesh, false, checkMode); err != nil {
		t.Fatalf("Finding #2 VerifyLamCorpus(Mesh[C]): %v", err)
	}
	// Also test Split `.fwd` -> `.bwd` on `onlyScale`!
	kdOSFwd := cMesh.KernelMap()["onlyScale.fwd"]
	kdOSBwd := cMesh.KernelMap()["onlyScale.bwd"]
	inOS, _, _, _, err := SpecializeKernelFromJSON(cMesh, cMesh.KernelMap()["onlyScale"],
		[]any{map[string]any{"scale": 3.0, "vals": []any{1.0, 2.0}, "idx": []any{0.0, 1.0}}}, 12.0)
	if err != nil {
		t.Fatalf("Finding #2 Specialize(onlyScale): %v", err)
	}
	fwdOutOS, err := NewVM(cMesh).EvalKernel(kdOSFwd, inOS)
	if err != nil {
		t.Fatalf("Finding #2 EvalKernel(onlyScale.fwd): %v", err)
	}
	planOSBwd, err := LowerLayKernel(cMesh, kdOSBwd)
	if err != nil {
		t.Fatalf("Finding #2 LowerLayKernel(onlyScale.bwd): %v", err)
	}
	bwdOutOS, err := EvalLayKernelWithDims(planOSBwd, map[string]int{"C": 2}, []Value{*fwdOutOS.Right, FloatVal(1.0)})
	if err != nil {
		t.Fatalf("Finding #2 EvalLayKernelWithDims(onlyScale.bwd): %v", err)
	}
	if bwdOutOS.Fields[0].Fields[0].AsF64() != 4.0 {
		t.Fatalf("Finding #2 onlyScale.bwd m.scale = %v, want 4.0", bwdOutOS.Fields[0].Fields[0])
	}

	// 3. Generated temps and closure params never shadow or capture user parameter names like `v_1`, `el_1`..`el_4`, `d_1`.
	cShadow, err := ast.ParseScalaLay(`
package shadowmod

@grad
kernel def tricky[N](
  xs: Buf[F32, N],
  v_1: F32,
  el_1: F32,
  el_2: F32,
  el_3: F32,
  el_4: F32,
  d_1: F32,
): F32 = {
  xs.map { u => (u * v_1) + (el_1 * el_2) + (el_3 * el_4) + d_1 }.sum
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cShadow): %v", err)
	}
	probsShadow := []LamProblem{{
		ID: "tricky.vjp",
		Tests: []LamTestCase{{
			In: []any{[]any{2.0, 5.0}, 3.0, 7.0, 11.0, 13.0, 17.0, 19.0, 1.0},
			Out: map[string]any{
				"xs":   []any{3.0, 3.0},
				"v_1":  7.0,
				"el_1": 22.0,
				"el_2": 14.0,
				"el_3": 34.0,
				"el_4": 26.0,
				"d_1":  2.0,
			},
		}},
	}}
	if _, err := VerifyLamCorpus(cShadow, probsShadow, false, checkMode); err != nil {
		t.Fatalf("Finding #3 VerifyLamCorpus(shadowing): %v", err)
	}

	// 4. Omitted/nil `"out"` fails `VerifyLamCorpus`, while explicit `"out": []` passes as W_dyn-only placeholder.
	if IsPlaceholderOutJSON(nil) {
		t.Fatalf("Finding #4: IsPlaceholderOutJSON(nil) returned true, want false")
	}
	if !IsPlaceholderOutJSON([]any{}) {
		t.Fatalf("Finding #4: IsPlaceholderOutJSON([]) returned false, want true")
	}
	cNilOut, err := ast.ParseScalaLay(`
package nilout
kernel def sq(x: F32): F32 = x * x
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cNilOut): %v", err)
	}
	if _, err := VerifyLamCorpus(cNilOut, []LamProblem{{
		ID:    "sq",
		Tests: []LamTestCase{{In: []any{3.0}, Out: nil}},
	}}, true, "vm"); err == nil || !strings.Contains(err.Error(), "missing expected \"out\"") {
		t.Fatalf("Finding #4: expected missing \"out\" error on Out:nil (.lay), got %v", err)
	}
	if _, err := VerifyLamCorpus(asSingleKernelScalaCorpus(cNilOut), []LamProblem{{
		ID:    "sq",
		Tests: []LamTestCase{{In: []any{3.0}, Out: nil}},
	}}, true, "vm"); err == nil || !strings.Contains(err.Error(), "missing expected \"out\"") {
		t.Fatalf("Finding #4: expected missing \"out\" error on Out:nil (single-kernel), got %v", err)
	}
	if _, err := VerifyLamCorpus(cNilOut, []LamProblem{{
		ID:    "sq",
		Tests: []LamTestCase{{In: []any{3.0}, Out: []any{}}},
	}}, true, "vm"); err != nil {
		t.Fatalf("Finding #4: explicit Out:[] placeholder should pass, got %v", err)
	}

	// 5. `LoadCorpusFile` retains imported shapes only referenced via field readers in `@grad` functions.
	tmpDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(tmpDir, "laminate.toml"), []byte("[workspace]\nname = \"tri_test\"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	triDir := filepath.Join(tmpDir, "tridefs")
	useDir := filepath.Join(tmpDir, "usetri")
	if err := os.MkdirAll(triDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(useDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(triDir, "tri_defs.lam"), []byte(`package tridefs

case class Triangle(a, b, c)
`), 0644); err != nil {
		t.Fatalf("WriteFile(tri_defs.lam): %v", err)
	}
	rootTriPath := filepath.Join(useDir, "use_tri.lay")
	if err := os.WriteFile(rootTriPath, []byte(`package usetri

import tridefs.*

@grad
def perim(t: Triangle[F32]): F32 = t.a + t.b + t.c

@grad
kernel def runPerim(t: Triangle[F32]): F32 = perim(t)
`), 0644); err != nil {
		t.Fatalf("WriteFile(use_tri.lay): %v", err)
	}
	cForGrad, err := ast.LoadCorpusFile(rootTriPath)
	if err != nil {
		t.Fatalf("Finding #5 LoadCorpusFile(use_tri.lay): %v", err)
	}
	if _, ok := cForGrad.ShapeMap()["Triangle"]; !ok {
		t.Fatalf("Finding #5 imported shape Triangle missing from cForGrad.ShapeMap()")
	}
	if _, err := ResolveTypeExpr(cForGrad, ast.TypeExpr{
		Kind:        ast.TypeNamed,
		Name:        "Triangle",
		ValTypeArgs: []ast.TypeExpr{{Kind: ast.TypeBuiltin, Name: "f32"}},
	}, nil, new(int), true); err != nil {
		t.Fatalf("Finding #5 ResolveTypeExpr(Triangle[F32]) failed: %v", err)
	}
	if _, err := VerifyLamCorpus(cForGrad, []LamProblem{{
		ID: "runPerim.vjp",
		Tests: []LamTestCase{{
			In:  []any{map[string]any{"a": 3.0, "b": 4.0, "c": 5.0}, 2.0},
			Out: map[string]any{"t": map[string]any{"a": 2.0, "b": 2.0, "c": 2.0}},
		}},
	}}, false, checkMode); err != nil {
		t.Fatalf("Finding #5 VerifyLamCorpus(runPerim.vjp) failed: %v", err)
	}

	// 6. Typoed problem IDs / untested non-AD kernels fail `VerifyLamCorpus` and `CheckUntestedCorpusKernels`,
	//    while `@grad`-synthesized `.vjp`/`.fwd`/`.bwd` kernels are exempted.
	cTypo, err := ast.ParseScalaLay(`
package typomod
kernel def rotatePoint(x: F32, a: F32): F32 = x * a
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cTypo): %v", err)
	}
	// Even with `requireAll = false`, 0 matched problems must fail!
	if _, err := VerifyLamCorpus(cTypo, []LamProblem{{
		ID:    "rotatePoints",
		Tests: []LamTestCase{{In: []any{2.0, 3.0}, Out: 6.0}},
	}}, false, "vm"); err == nil {
		t.Fatalf("Finding #6: expected failure when problem ID rotatePoints matches no kernel")
	}
	// With 2 non-AD kernels and only 1 tested problem, `requireAll = true` and `CheckUntestedCorpusKernels` fail!
	cTwoK, err := ast.ParseScalaLay(`
package twokmod
kernel def tested(x: F32): F32 = x * 2.0f
kernel def forgotten(x: F32): F32 = x * 3.0f
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cTwoK): %v", err)
	}
	probsOne := []LamProblem{{ID: "tested", Tests: []LamTestCase{{In: []any{4.0}, Out: 8.0}}}}
	if _, err := VerifyLamCorpus(cTwoK, probsOne, true, "vm"); err == nil || !strings.Contains(err.Error(), "forgotten") {
		t.Fatalf("Finding #6: expected VerifyLamCorpus(requireAll=true) to fail on untested kernel forgotten, got %v", err)
	}
	if uRes, uErr := CheckUntestedCorpusKernels(cTwoK, probsOne); uErr == nil || len(uRes) != 1 || uRes[0].ProblemID != "forgotten" {
		t.Fatalf("Finding #6: expected CheckUntestedCorpusKernels to flag forgotten, got %+v (%v)", uRes, uErr)
	}
	// Synthesized `.vjp`/`.fwd`/`.bwd` kernels in `cRelu` are exempted when `probs` only tests `reluInt`!
	if _, err := VerifyLamCorpus(cRelu, probsRelu[:1], true, "vm"); err != nil {
		t.Fatalf("Finding #6: expected synthesized .vjp/.fwd/.bwd kernels to be exempted under requireAll=true, got %v", err)
	}

	// 7. Split `.fwd` -> `.bwd` on slice-zipped array produces valid Tape and computes exact gradients across VM, C, and Metal!
	cAdj, err := ast.ParseScalaLay(`
package slicesplit

@grad
kernel def adjDot(xs: Arr[F32, 3]): F32 =
  xs.slice(1, 0).zip(xs.slice(0, 1)).map { (p, q) => p * q }.foldLeft(0.0f) { (s, v) => s + v }
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cAdj): %v", err)
	}
	inAdj, inAdjShapes, _, _, err := SpecializeKernelFromJSON(cAdj, cAdj.KernelMap()["adjDot"],
		[]any{[]any{2.0, 3.0, 5.0}}, 21.0)
	if err != nil {
		t.Fatalf("Finding #7 Specialize(adjDot): %v", err)
	}
	kdAdjFwd := cAdj.KernelMap()["adjDot.fwd"]
	kdAdjBwd := cAdj.KernelMap()["adjDot.bwd"]
	fwdAdjOut, err := NewVM(cAdj).EvalKernel(kdAdjFwd, inAdj)
	if err != nil {
		t.Fatalf("Finding #7 VM adjDot.fwd: %v", err)
	}
	cAdjSingle := asSingleKernelScalaCorpus(cAdj)
	if _, err := CompileKernelNamed(cAdjSingle, kdAdjFwd, inAdjShapes, fwdAdjOut.Shape, TargetC, "lam_adjDot_fwd", true); err != nil {
		t.Fatalf("Finding #7 CompileKernelNamed(adjDot.fwd, C): %v", err)
	}
	if _, err := CompileKernelNamed(cAdjSingle, kdAdjFwd, inAdjShapes, fwdAdjOut.Shape, TargetMetal, "lam_adjDot_fwd", true); err != nil {
		t.Fatalf("Finding #7 CompileKernelNamed(adjDot.fwd, Metal): %v", err)
	}
	bwdAdjIn := []Value{*fwdAdjOut.Right, FloatVal(1.0)}
	bwdAdjOut, err := NewVM(cAdj).EvalKernel(kdAdjBwd, bwdAdjIn)
	if err != nil {
		t.Fatalf("Finding #7 VM adjDot.bwd: %v", err)
	}
	if _, err := CompileKernelNamed(cAdjSingle, kdAdjBwd, []Shape{fwdAdjOut.Right.Shape, ScalarShape(KindFloat)}, bwdAdjOut.Shape, TargetC, "lam_adjDot_bwd", true); err != nil {
		t.Fatalf("Finding #7 CompileKernelNamed(adjDot.bwd, C): %v", err)
	}
	planAdjFwd, err := LowerLayKernel(cAdj, kdAdjFwd)
	if err != nil {
		t.Fatalf("Finding #7 LowerLayKernel(adjDot.fwd): %v", err)
	}
	planAdjBwd, err := LowerLayKernel(cAdj, kdAdjBwd)
	if err != nil {
		t.Fatalf("Finding #7 LowerLayKernel(adjDot.bwd): %v", err)
	}
	if HasCCompiler() {
		cFwdRes, err := EvalCompiledLayBatchWithDims(planAdjFwd, nil, [][]Value{inAdj}, TargetC)
		if err != nil || cFwdRes[0].Err != nil {
			t.Fatalf("Finding #7 C adjDot.fwd: batchErr=%v caseErr=%v", err, cFwdRes)
		}
		cFwdOut := cFwdRes[0].Val
		cBwdRes, err := EvalCompiledLayBatchWithDims(planAdjBwd, nil, [][]Value{{*cFwdOut.Right, FloatVal(1.0)}}, TargetC)
		if err != nil || cBwdRes[0].Err != nil {
			t.Fatalf("Finding #7 C adjDot.bwd: batchErr=%v caseErr=%v", err, cBwdRes)
		}
		cBwdOut := cBwdRes[0].Val
		if !ValuesApproxEqual(cBwdOut, bwdAdjOut, 1e-5, 1e-5) {
			t.Fatalf("Finding #7 C vs VM mismatch on adjDot Split Bwd: c=%s vm=%s", cBwdOut.String(), bwdAdjOut.String())
		}
	}
	wantAdjGrad := []float32{3.0, 7.0, 3.0}
	for i, w := range wantAdjGrad {
		if got := float32(bwdAdjOut.Fields[0].Elems[i].AsF64()); got != w {
			t.Fatalf("Finding #7 adjDot Split Bwd xs[%d] = %v, want %v", i, got, w)
		}
	}

	// 8. In-memory `@grad` on a `.lay` file always synthesizes `.vjp`, `.fwd`, `.bwd`, and `Tape` together on every load.
	splitKeepPath := filepath.Join(tmpDir, "split_keep.lay")
	if err := os.WriteFile(splitKeepPath, []byte(`package splitkeep

@grad
kernel def heat(x: F32): F32 = x * x * 2.0f
`), 0644); err != nil {
		t.Fatalf("WriteFile(split_keep.lay): %v", err)
	}
	cSKLoaded, err := ast.LoadCorpusFile(splitKeepPath)
	if err != nil {
		t.Fatalf("Finding #8 LoadCorpusFile(split_keep.lay): %v", err)
	}
	for _, sel := range []string{"heat", "heat.vjp", "heat.fwd", "heat.bwd"} {
		if _, ok := cSKLoaded.KernelMap()[sel]; !ok {
			t.Fatalf("Finding #8: kernel %q missing after LoadCorpusFile", sel)
		}
	}
	if _, ok := cSKLoaded.ShapeMap()["heat__Tape"]; !ok {
		t.Fatalf("Finding #8: Tape shape heat__Tape missing after LoadCorpusFile")
	}

	// 9. `ResizeKernelFromJSON` resizes ONLY the symbolic dimension `N`, leaving fixed inner `[3]` untouched even when fixture `N == 3`.
	cPtsRaw, err := ast.ParseScalaLay(`
package resizepts

kernel def scalePts[N](pts: Buf[Arr[F32, 3], N], s: F32): Buf[Arr[F32, 3], N] =
  pts.map { p => p.map { c => c * s } }
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cPts): %v", err)
	}
	cPts := asSingleKernelScalaCorpus(cPtsRaw)
	kdPts := cPts.KernelMap()["scalePts"]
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
		t.Fatalf("Finding #9 CompileKernel(scalePts 1024x3): %v", err)
	}
}

func TestPR2VerificationReviewFixes(t *testing.T) {
	InitLamPrimitives()
	checkMode := "vm"
	if HasCCompiler() {
		checkMode = "both"
	}

	// 1. Self-recursion through unknown receiver with 2 implementors is rejected statically at load time.
	_, err := ast.ParseScalaLam(`
package cycrecv

case class A(v) {
  def down(o) = if (v <= 0.0) 0.0 else o.down(A(v - 1.0))
}

case class B(v) {
  def down(o) = 1.0
}

def k(x) = A(x).down(A(x))
`)
	if err == nil || !strings.Contains(err.Error(), "cyclic method definition") {
		t.Fatalf("Item #1: expected cyclic method definition error on A.down, got %v", err)
	}

	// 2. Two shapes Cx and Du whose `re` fields have different types (`F32` vs `Cx`), both defining `+` written `o.re + re`, load without false cycle.
	cCxDu, err := ast.ParseScalaLayWithCompanion(`
package cxdu

case class Cx(re, im) {
  def +(o) = Cx(o.re + re, o.im + im)
}

case class Du(re, eps) {
  def +(o) = Du(o.re + re, o.eps + eps)
}
`, `
package cxdu

case class Cx(re: F32, im: F32)
case class Du(re: Cx, eps: Cx)

kernel def addDu(x: F32): F32 = {
  val a = Du(Cx(x, 1.0f), Cx(2.0f, 3.0f))
  val b = Du(Cx(4.0f, 5.0f), Cx(6.0f, 7.0f))
  val s = a + b
  s.re.re + s.eps.im
}
`)
	if err != nil {
		t.Fatalf("Item #2: false cycle on Cx/Du 'o.re + re': %v", err)
	}
	if _, err := VerifyLamCorpus(cCxDu, []LamProblem{{
		ID:    "addDu",
		Tests: []LamTestCase{{In: []any{3.5}, Out: 17.5}},
	}}, true, checkMode); err != nil {
		t.Fatalf("Item #2 VerifyLamCorpus(addDu): %v", err)
	}

	// 3. Mixed float + non-float nested fields (`MixPair(p: F32, q: I32)` inside `Cell5`) synthesize clean `Cell5.Cot`
	//    AND destructuring a mixed `(F32, I32)` slot in `.lam` `DifferentiateBody` never emits `ZeroCot` into the `I32` leaf.
	cCell5, err := ast.ParseScalaLayWithCompanion(`
package cell5mod

case class MixPair(p, q)

case class Cell5(v, mix) {
  def twice = v * v + mix.p
}
`, `
package cell5mod

case class MixPair(p: F32, q: I32)
case class Cell5(v: F32, mix: MixPair)

@grad
kernel def runCell5(c: Cell5): F32 = c.twice
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(Cell5): %v", err)
	}
	if _, err := VerifyLamCorpus(cCell5, []LamProblem{
		{
			ID: "runCell5",
			Tests: []LamTestCase{{
				In:  []any{map[string]any{"v": 3.0, "mix": map[string]any{"p": 5.0, "q": 9.0}}},
				Out: 14.0,
			}},
		},
		{
			ID: "runCell5.vjp",
			Tests: []LamTestCase{{
				In: []any{
					map[string]any{"v": 3.0, "mix": map[string]any{"p": 5.0, "q": 9.0}},
					2.0,
				},
				Out: map[string]any{
					"c": map[string]any{
						"v":   12.0,
						"mix": map[string]any{"p": 2.0},
					},
				},
			}},
		},
	}, false, checkMode); err != nil {
		t.Fatalf("Item #3 VerifyLamCorpus(runCell5.vjp): %v", err)
	}
	// Also test destructuring `val (p, q) = c.mix` directly on `(F32, I32)` slot via `DifferentiateBody`:
	cCell5Lam, err := ast.ParseScalaLam(`
package cell5tup

case class Cell5Tup(v, mix) {
  def twice = {
    val (p, q) = mix
    v * v + p
  }
}

def runCell5Tup(c) = c.twice
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(Cell5Tup): %v", err)
	}
	cell5TupSh := NominalShape("Cell5Tup", nil, []string{"v", "mix"},
		[]Shape{ScalarShape(KindFloat), PairShape(ScalarShape(KindFloat), ScalarShape(KindInt))})
	mdCell5Tup := cCell5Lam.ModuleMethodMap()["cell5tup.runCell5Tup"]
	grCell5Tup, err := DifferentiateBody(cCell5Lam, mdCell5Tup.Body, mdCell5Tup.Params, GradOptions{
		InShapes: []Shape{cell5TupSh},
	})
	if err != nil {
		t.Fatalf("Item #3 DifferentiateBody(Cell5Tup): %v", err)
	}
	mixVal, _ := PairVal(FloatVal(5.0), IntVal(9))
	c5Val, _ := ShapeVal(cell5TupSh, []Value{FloatVal(3.0), mixVal})
	vjpC5Out, err := NewVM(cCell5Lam).EvalBodyWithParams(grCell5Tup.VJPBody, grCell5Tup.ParamNames, []Value{c5Val, FloatVal(2.0)})
	if err != nil {
		t.Fatalf("Item #3 VM EvalBodyWithParams(Cell5Tup VJP): %v", err)
	}
	if HasCCompiler() {
		if _, err := EvalCompiledCBody(cCell5Lam, grCell5Tup.VJPBody, grCell5Tup.ParamNames, []Value{c5Val, FloatVal(2.0)}); err != nil {
			t.Fatalf("Item #3 EvalCompiledCBody(Cell5Tup VJP): %v", err)
		}
	}
	var c5Floats []float32
	FlattenValue(vjpC5Out, &c5Floats)
	if len(c5Floats) < 2 || c5Floats[0] != 12.0 || c5Floats[1] != 2.0 {
		t.Fatalf("Item #3 Cell5Tup VJP floats = %v, want [12, 2, ...]", c5Floats)
	}

	// 4. Metal scratch buffer cap: N=12000 scan fits within Metal stack budget, while N=16384 and N=32768 scan reject cleanly;
	//    meanwhile lazy pull-array `if/else` streams on Metal at N=16384 and N=32768 with 0 stack words!
	cMetalCapRaw, err := ast.ParseScalaLay(`
package metalcap

kernel def bigScan(xs: Arr[F32, 8]): Arr[F32, 8] = xs.scan(0.0f) { (a, x) => a + x }
kernel def bigLazyBranch(xs: Arr[F32, 8], q: I32): Arr[F32, 8] =
  if (q > 0) xs.map { x => x * 2.0f } else xs.map { x => x + 1.0f }
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cMetalCap): %v", err)
	}
	cMetalCap := asSingleKernelScalaCorpus(cMetalCapRaw)
	kdBigScan := cMetalCap.KernelMap()["bigScan"]
	kdBigBr := cMetalCap.KernelMap()["bigLazyBranch"]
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

	// 5. Linear/polynomial code size on multi-read receiver (`Arr.twiceSelf`) and above-cap Metal shift chains.
	var sbLay strings.Builder
	sbLay.WriteString("package chains\n")
	sbLay.WriteString("kernel def chain12(xs: Arr[F32, 4]): Arr[F32, 4] =\n  xs")
	for i := 0; i < 12; i++ {
		sbLay.WriteString(".twiceSelf")
	}
	sbLay.WriteString("\n\nkernel def shift16(xs: Arr[F32, 4]): Arr[F32, 4] = {\n  val x = xs\n")
	for i := 0; i < 16; i++ {
		sbLay.WriteString("  val x = x.zip(x.rotate(1)).map { (a, b) => (a + b) * 0.5f }\n")
	}
	sbLay.WriteString("  x\n}\n")
	cChainsRaw, err := ast.ParseScalaLayWithCompanion(`
package chains

extension (arr: Arr) {
  def twiceSelf = arr.zip(arr).map { (a, b) => a * 0.5 + b }
}
`, sbLay.String())
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cChains): %v", err)
	}
	cChains := asSingleKernelScalaCorpus(cChainsRaw)
	for _, n := range []int{8, 4096} {
		sh := ArrayShape(n, ScalarShape(KindFloat))
		ck12, err := CompileKernel(cChains, cChains.KernelMap()["chain12"], []Shape{sh}, sh, TargetC)
		if err != nil {
			t.Fatalf("Item #5 CompileKernel(chain12 C N=%d): %v", n, err)
		}
		mk12, err := CompileKernel(cChains, cChains.KernelMap()["chain12"], []Shape{sh}, sh, TargetMetal)
		if err != nil {
			t.Fatalf("Item #5 CompileKernel(chain12 Metal N=%d): %v", n, err)
		}
		if lines := strings.Count(mk12.Source, "\n"); lines > 250 {
			t.Fatalf("Item #5: expected linear Metal codegen for 12x twiceSelf at N=%d, got %d lines (<250 expected)", n, lines)
		}
		if lines := strings.Count(ck12.Source, "\n"); lines > 350 {
			t.Fatalf("Item #5: expected linear C codegen for 12x twiceSelf at N=%d, got %d lines (<350 expected)", n, lines)
		}
	}
	sh4096 := ArrayShape(4096, ScalarShape(KindFloat))
	mkShift16, err := CompileKernel(cChains, cChains.KernelMap()["shift16"], []Shape{sh4096}, sh4096, TargetMetal)
	if err != nil {
		t.Fatalf("Item #5 CompileKernel(shift16 Metal N=4096): %v", err)
	}
	if lines := strings.Count(mkShift16.Source, "\n"); lines > 800 {
		t.Fatalf("Item #5: expected polynomial O(stages^2) Metal codegen for 16x shift chain at N=4096, got %d lines", lines)
	}
	// Verify numerical correctness of 12x twiceSelf (`(1.5)^12 * 2.0 = 259.4926758`).
	want12 := float64(2.0 * math.Pow(1.5, 12))
	if _, err := VerifyLamCorpus(cChains, []LamProblem{{
		ID:    "chain12",
		Tests: []LamTestCase{{In: []any{[]any{2.0, 2.0, 2.0, 2.0}}, Out: []any{want12, want12, want12, want12}}},
	}}, false, checkMode); err != nil {
		t.Fatalf("Item #5 VerifyLamCorpus(chain12): %v", err)
	}

	// 6 & Also-Noticed #1 & 7. In-memory `@grad` cleanly updates TWO `@grad` functions when a companion `case class`
	//    adds a slot, works when a sibling kernel directly invokes `norm.vjp(x)(1.0f).x`, and rejects duplicate/orphan `grad` override blocks.
	tmpDir := t.TempDir()
	twoLamPath := filepath.Join(tmpDir, "two_grad.lam")
	twoLayPath := filepath.Join(tmpDir, "two_grad.lay")
	if err := os.WriteFile(twoLamPath, []byte(`package twograd

case class Foo(x, y) {
  def norm2 = x * x + y * y
  def total = x + y
}
`), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(twoLayPath, []byte(`package twograd

@grad
def norm2(f: Foo[F32]): F32 = f.norm2

@grad
def sumFoo(f: Foo[F32]): F32 = f.total

@grad
def norm(x: F32): F32 = x * x

kernel def k(x: F32): F32 = norm.vjp(x)(1.0f).x
`), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := ast.LoadCorpusFile(twoLayPath); err != nil {
		t.Fatalf("Item #6 initial LoadCorpusFile(two_grad.lay): %v", err)
	}
	// Mutate `Foo` to 3 fields `(x, y, z)` and reload — both `norm2` and `sumFoo` update cleanly with zero stale sidecars:
	if err := os.WriteFile(twoLamPath, []byte(`package twograd

case class Foo(x, y, z) {
  def norm2 = x * x + y * y
  def total = x + y + z
}
`), 0644); err != nil {
		t.Fatal(err)
	}
	cTwoReloaded, err := ast.LoadCorpusFile(twoLayPath)
	if err != nil {
		t.Fatalf("Item #6 LoadCorpusFile after adding 3rd field to Foo: %v", err)
	}
	if _, err := VerifyLamCorpus(cTwoReloaded, []LamProblem{{
		ID:    "k",
		Tests: []LamTestCase{{In: []any{3.5}, Out: 7.0}},
	}}, true, checkMode); err != nil {
		t.Fatalf("Also-Noticed #1 VerifyLamCorpus(k calling norm.vjp): %v", err)
	}
	// Duplicate custom `grad` blocks for the same target are refused!
	if _, err := ast.ParseScalaLay(`
package dupcustom

@grad
def s(x: F32): F32 = x * x

grad s {
  opaque type Tape = F32
  case class Grad(x: F32)
  def fwd(x: F32): (F32, Tape) = (x * x, x)
  def bwd(tape: Tape, dOut: F32): Grad = Grad(x = 2.0f * tape * dOut)
}

grad s {
  opaque type Tape = F32
  case class Grad(x: F32)
  def fwd(x: F32): (F32, Tape) = (x * x, x)
  def bwd(tape: Tape, dOut: F32): Grad = Grad(x = 3.0f * tape * dOut)
}
`); err == nil {
		t.Fatalf("Item #7: expected duplicate custom grad s override error")
	}

	// 8. Synthetic benchmark input with `N=4096` and `(I32, I32, I32)` dims factors `4096` into `(16, 16, 16)`
	//    so `bench_c` and `bench_metal` execute without faulting, AND `.lay` 3D `shift3d` stencil builds & runs cleanly at `N=4096`!
	if HasMetalToolchain() { // builds C and Metal benchmark runners
		cLatticeRaw, err := ast.ParseScalaLay(`
package heatbench

kernel def checkLattice[N](cells: Buf[F32, N], dims: (I32, I32, I32), dtAlpha: F32): Buf[F32, N] = {
  val (nx, ny, nz) = dims
  val last = cells(nx * ny * nz - 1)
  cells.map { u => u + last * dtAlpha }
}
`)
		if err != nil {
			t.Fatalf("Item #8 ParseScalaLay(cLattice): %v", err)
		}
		cLattice := asSingleKernelScalaCorpus(cLatticeRaw)
		kdLat := cLattice.KernelMap()["checkLattice"]
		inSh, outSh, err := SpecializeKernelDims(cLattice, kdLat, "N=4096")
		if err != nil {
			t.Fatalf("Item #8 SpecializeKernelDims: %v", err)
		}
		benchDir := filepath.Join(tmpDir, "heat_bench")
		if _, _, err := BuildBenchmarkBinariesFromShapes(cLattice, kdLat, inSh, outSh, benchDir); err != nil {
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

		// Also build and run `.lay` 3D `shift3d` stencil benchmark binary at N=4096 (`16 x 16 x 16`):
		cLayStencil, err := ast.ParseScalaLay(`
package laystencil

kernel def lap16[N](u: Buf[F32, N]): Buf[F32, N] = {
  val dims = (16, 16, 16)
  val px = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
  val mx = u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
  val py = u.shift3d(dims, (0, 1, 0), Halo.Periodic)
  val my = u.shift3d(dims, (0, -1, 0), Halo.Periodic)
  val pz = u.shift3d(dims, (0, 0, 1), Halo.Periodic)
  val mz = u.shift3d(dims, (0, 0, -1), Halo.Periodic)
  u.view.zip(px.zip(mx)).zip(py.zip(my)).zip(pz.zip(mz)).map { (uxy, zp) =>
    val ((c, (x1, x2)), (y1, y2)) = uxy
    val (z1, z2) = zp
    (x1 + x2 + y1 + y2 + z1 + z2) - 6.0f * c
  }.toBuf
}
`)
		if err != nil {
			t.Fatalf("Item #8 ParseScalaLay(cLayStencil): %v", err)
		}
		layBenchDir := filepath.Join(tmpDir, "lay_stencil_bench")
		if _, _, err := BuildLayBenchmarkBinaries(cLayStencil, cLayStencil.KernelMap()["lap16"], "N=4096", layBenchDir); err != nil {
			t.Fatalf("Item #8 BuildLayBenchmarkBinaries: %v", err)
		}
		if outLayC, err := exec.Command(filepath.Join(layBenchDir, "bench_c"), "2", "4096").CombinedOutput(); err != nil {
			t.Fatalf("Item #8 .lay bench_c failed at N=4096: %v (%s)", err, string(outLayC))
		}
	}

	// 9. Also-Noticed #2: `ValuesApproxEqual` matches `+Inf == +Inf` / `-Inf == -Inf`, and `makeInf` raises unified `FAULT_NONFINITE`.
	if !ValuesApproxEqual(FloatVal64(math.Inf(1)), FloatVal64(math.Inf(1)), 1e-13, 1e-13) ||
		!ValuesApproxEqual(FloatVal64(math.Inf(-1)), FloatVal64(math.Inf(-1)), 1e-13, 1e-13) ||
		ValuesApproxEqual(FloatVal64(math.Inf(1)), FloatVal64(math.Inf(-1)), 1e-13, 1e-13) {
		t.Fatalf("Also-Noticed #2: expected ValuesApproxEqual to match identical signed infinities only")
	}
	cInf, err := ast.ParseScalaLay(`
package infmod
kernel def makeInf(x: F32): F32 = x.exp
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cInf): %v", err)
	}
	infProbs := []LamProblem{{
		ID:    "makeInf",
		Tests: []LamTestCase{{In: []any{1000.0}, Fault: "FAULT_NONFINITE"}},
	}}
	if _, err := VerifyLamCorpus(cInf, infProbs, true, checkMode); err != nil {
		t.Fatalf("Also-Noticed #2: expected makeInf FAULT_NONFINITE parity (.lay) across %s, got %v", checkMode, err)
	}
	if _, err := VerifyLamCorpus(asSingleKernelScalaCorpus(cInf), infProbs, true, checkMode); err != nil {
		t.Fatalf("Also-Noticed #2: expected makeInf FAULT_NONFINITE parity (single-kernel) across %s, got %v", checkMode, err)
	}

	// 10. Also-Noticed #3: `I32` inputs and results above `2^24` (`2082717209`, `-1`, `INT32_MAX`) preserve exact 32-bit values!
	cBigI32, err := ast.ParseScalaLay(`
package bigi32

kernel def bigHash(x: I32): (I32, (I32, I32)) = {
  val a = x + 1082717209
  (a, (-1, 2147483647))
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cBigI32): %v", err)
	}
	bigHashMode := checkMode
	if HasMetalDevice() {
		bigHashMode = "all"
	}
	bigHashProbs := []LamProblem{{
		ID: "bigHash",
		Tests: []LamTestCase{{
			In:  []any{1000000000.0},
			Out: map[string]any{"pair": []any{2082717209.0, map[string]any{"pair": []any{-1.0, 2147483647.0}}}},
		}},
	}}
	if _, err := VerifyLamCorpus(cBigI32, bigHashProbs, true, bigHashMode); err != nil {
		t.Fatalf("Also-Noticed #3 VerifyLamCorpus(bigHash .lay): %v", err)
	}
	if _, err := VerifyLamCorpus(asSingleKernelScalaCorpus(cBigI32), bigHashProbs, true, bigHashMode); err != nil {
		t.Fatalf("Also-Noticed #3 VerifyLamCorpus(bigHash single-kernel): %v", err)
	}

	// 11. Also-Noticed #4: Unmatched problem ID fails even without `-all` when another problem matches, and `"tests": []` fails!
	cTwo, err := ast.ParseScalaLay(`
package twomod
kernel def first(x: F32): F32 = x + 1.0f
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cTwo): %v", err)
	}
	if _, err := VerifyLamCorpus(cTwo, []LamProblem{
		{ID: "first", Tests: []LamTestCase{{In: []any{2.0}, Out: 3.0}}},
		{ID: "nonExistent", Tests: []LamTestCase{{In: []any{2.0}, Out: 3.0}}},
	}, false, "vm"); err == nil || !strings.Contains(err.Error(), "missing kernel nonExistent") {
		t.Fatalf("Also-Noticed #4: expected missing kernel error even with requireAll=false, got %v", err)
	}
	if _, err := VerifyLamCorpus(cTwo, []LamProblem{
		{ID: "first", Tests: []LamTestCase{}},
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

	// 1. Non-recursive methods calling their own selector on a destructured tuple element, helper result,
	//    or disjoint polymorphic parameter (`Duo.area`, `Duo.first`, `Duo.firstArea2`, `A.down` passed `B`).
	cDuo, err := ast.ParseScalaLayWithCompanion(`
package duomod

case class Tri(b, h) {
  def area = b * h * 0.5
}

case class Duo(pair) {
  def first = {
    val (a, b) = pair
    a
  }
  def area = {
    val (a, b) = pair
    a.area + b.area
  }
  def firstArea2 = first.area * 2.0
}

case class A(v) {
  def down(o) = o.down(this)
}

case class B(v) {
  def down(o) = o.v + v
}
`, `
package duomod

case class Duo(pair: (Tri[F32], Tri[F32]))

kernel def k1(x: F32): F32 = Duo((Tri(x, 2.0f), Tri(1.0f, 2.0f))).area
kernel def k2(x: F32): F32 = Duo((Tri(x, 2.0f), Tri(1.0f, 2.0f))).firstArea2
kernel def k3(x: F32): F32 = A(x).down(B(1.0f))
`)
	if err != nil {
		t.Fatalf("Inline #1: unexpected false cycle error: %v", err)
	}
	if _, err := VerifyLamCorpus(cDuo, []LamProblem{
		{ID: "k1", Tests: []LamTestCase{{In: []any{3.0}, Out: 4.0}}},
		{ID: "k2", Tests: []LamTestCase{{In: []any{3.0}, Out: 6.0}}},
		{ID: "k3", Tests: []LamTestCase{{In: []any{3.0}, Out: 4.0}}},
	}, true, checkMode); err != nil {
		t.Fatalf("Inline #1 VerifyLamCorpus: %v", err)
	}

	// 2. Optional pull-array materialization on Metal preserves scratch budget for mandatory `.scan`
	//    (`chainScan` at N=2048), two 7000-word scans fit in 16000-word Metal budget, and cumulative overflow
	//    reports running total while still writing `kernel.c` in `BuildBenchmarkBinariesFromShapes`.
	cChainScanRaw, err := ast.ParseScalaLayWithCompanion(`
package chainscan

extension (arr: Arr) {
  def twiceSelf = arr.zip(arr).map { (a, b) => a * 0.5 + b }
}
`, `
package chainscan

kernel def chainScan(xs: Arr[F32, 8]): Arr[F32, 8] =
  xs.twiceSelf.twiceSelf.twiceSelf.twiceSelf.twiceSelf.twiceSelf.twiceSelf.scan(0.0f) { (a, x) => a + x }

kernel def twoScans(xs: Arr[F32, 8]): Arr[F32, 8] = {
  val s1 = xs.scan(0.0f) { (a, x) => a + x }
  val s2 = xs.scan(0.0f) { (a, x) => a + x * 2.0f }
  s1.zip(s2).map { (a, b) => a + b }
}

kernel def threeScans(xs: Arr[F32, 8]): Arr[F32, 8] = {
  val s1 = xs.scan(0.0f) { (a, x) => a + x }
  val s2 = s1.scan(0.0f) { (a, x) => a + x }
  val s3 = s2.scan(0.0f) { (a, x) => a + x }
  s3
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cChainScan): %v", err)
	}
	cChainScan := asSingleKernelScalaCorpus(cChainScanRaw)
	sh2048 := ArrayShape(2048, ScalarShape(KindFloat))
	if _, err := CompileKernel(cChainScan, cChainScan.KernelMap()["chainScan"], []Shape{sh2048}, sh2048, TargetMetal); err != nil {
		t.Fatalf("Inline #2: expected chainScan at N=2048 to compile on Metal, got %v", err)
	}
	sh7000 := ArrayShape(7000, ScalarShape(KindFloat))
	if _, err := CompileKernel(cChainScan, cChainScan.KernelMap()["twoScans"], []Shape{sh7000}, sh7000, TargetMetal); err != nil {
		t.Fatalf("Inline #2: expected two 7000-word scans to compile on Metal, got %v", err)
	}
	if HasMetalToolchain() { // builds C and Metal benchmark runners
		tmpDir := t.TempDir()
		chainDir := filepath.Join(tmpDir, "chain_scan_bench")
		if _, _, err := BuildBenchmarkBinariesFromShapes(cChainScan, cChainScan.KernelMap()["chainScan"], []Shape{sh2048}, sh2048, chainDir); err != nil {
			t.Fatalf("Inline #2 BuildBenchmarkBinariesFromShapes(chainScan N=2048): %v", err)
		}
		if HasMetalDevice() {
			outMtl, err := exec.Command(filepath.Join(chainDir, "bench_metal"), filepath.Join(chainDir, "input.bin"), filepath.Join(chainDir, "output_mtl.bin"), "2").CombinedOutput()
			if err != nil {
				t.Fatalf("Inline #2 bench_metal(chainScan N=2048) failed: %v (%s)", err, string(outMtl))
			}
			in7k := floatArrayVal(t, 7000, func(i int) float32 { return 1.0 })
			got7k, err := EvalCompiledMetalKernel(cChainScan, cChainScan.KernelMap()["twoScans"], []Value{in7k}, sh7000)
			if err != nil || got7k.Elems[6999].F32 != 21000.0 {
				t.Fatalf("Inline #2 live Metal twoScans N=7000 got (%v, err=%v), want last=21000", got7k.Elems[6999].F32, err)
			}
		}
		// Metal scratch overflow (N=18000 > 16000) fails Metal while still writing `kernel.c`!
		overDir := filepath.Join(tmpDir, "over_bench")
		sh18k := ArrayShape(18000, ScalarShape(KindFloat))
		_, _, overErr := BuildBenchmarkBinariesFromShapes(cChainScan, cChainScan.KernelMap()["threeScans"], []Shape{sh18k}, sh18k, overDir)
		if overErr == nil || !strings.Contains(overErr.Error(), "Metal per-thread memory limit") {
			t.Fatalf("Inline #2: expected Metal scratch overflow error, got %v", overErr)
		}
		if _, statErr := os.Stat(filepath.Join(overDir, "kernel.c")); statErr != nil {
			t.Fatalf("Inline #2: expected kernel.c to be written even when Metal scratch limit fails: %v", statErr)
		}
	}

	// 3. `LoadCorpusFile` and `LoadCorpusFileForGrad` reject a Scala `.lay` corpus with a broken unrelated hand-written kernel.
	brokenPath := filepath.Join(t.TempDir(), "broken_sibling.lay")
	if err := os.WriteFile(brokenPath, []byte(`package main

@grad
kernel def good(x: F32): F32 = x * x

kernel def bad(x: F32): F32 = x.unknownSelectorXYZ
`), 0644); err != nil {
		t.Fatalf("WriteFile(brokenPath): %v", err)
	}
	if _, err := ast.LoadCorpusFile(brokenPath); err == nil || !strings.Contains(err.Error(), "unknownSelectorXYZ") {
		t.Fatalf("expected LoadCorpusFile to report broken unrelated hand-written kernel error, got %v", err)
	}
	if _, err := ast.LoadCorpusFileForGrad(brokenPath, "good", ""); err == nil || !strings.Contains(err.Error(), "unknownSelectorXYZ") {
		t.Fatalf("expected LoadCorpusFileForGrad to report broken unrelated hand-written kernel error, got %v", err)
	}
}
