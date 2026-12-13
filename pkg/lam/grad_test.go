package lam

import (
	"math"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func evalVMFloats(t *testing.T, c *ast.Corpus, body []ast.Node, inVals []Value) []float32 {
	t.Helper()
	vm := NewVM(c)
	vm.Stack = append(vm.Stack, inVals...)
	if err := vm.EvalNodes(body); err != nil {
		t.Fatalf("VM eval failed: %v\ncode: %s", err, ast.FormatSeq(body))
	}
	var out []float32
	for _, v := range vm.Stack {
		FlattenValue(v, &out)
	}
	return out
}

func TestConcatenativeReverseModeAD(t *testing.T) {
	InitLamPrimitives()

	// 1. Test nonlinear scalar + tuple + select AD against central finite differences.
	src := `
: ~^ [ ^ ] \ ~ ;
: ~\~ ~ [ ~ ] \ ;
: sq ^ * ;
: nonlinear_fn
  . [ ^ exp ~ sin * ] \
  ^ sqrt 3.0 * ~ ^ sq 2.0 + ~ 0.5 > ~\~ select
  / ;
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}

	shPair := PairShape(ScalarShape(KindFloat), ScalarShape(KindFloat))
	g1, err := DifferentiateSeq(c, c.DictMap()["nonlinear_fn"].Body, GradOptions{
		InShapes: []Shape{shPair},
	})
	if err != nil {
		t.Fatalf("DifferentiateSeq nonlinear_fn: %v", err)
	}

	for _, pt := range [][2]float32{{0.7, 1.2}, {-0.4, 0.25}} {
		pVal, _ := PairVal(FloatVal(pt[0]), FloatVal(pt[1]))
		gotGrad := evalVMFloats(t, c, g1.VJPBody, []Value{pVal, FloatVal(1.0)})
		if len(gotGrad) != 2 {
			t.Fatalf("expected 2 gradient components, got %d", len(gotGrad))
		}
		eps := float32(1e-3)
		for d := 0; d < 2; d++ {
			pp, pm := pt, pt
			pp[d] += eps
			pm[d] -= eps
			vp, _ := PairVal(FloatVal(pp[0]), FloatVal(pp[1]))
			vmv, _ := PairVal(FloatVal(pm[0]), FloatVal(pm[1]))
			fp := evalVMFloats(t, c, c.DictMap()["nonlinear_fn"].Body, []Value{vp})[0]
			fm := evalVMFloats(t, c, c.DictMap()["nonlinear_fn"].Body, []Value{vmv})[0]
			fd := float64(fp-fm) / (2.0 * float64(eps))
			if math.Abs(float64(gotGrad[d])-fd) > 2e-3 {
				t.Fatalf("pt=%v dim=%d: AD=%v vs FD=%v", pt, d, gotGrad[d], fd)
			}
		}
	}

	// 2. Test differentiating `examples/geometry/geometry.lam` words (`bessel_j1_ratio` and `@g3_quad_gauss9`).
	geomBytes, err := os.ReadFile("../../examples/geometry/geometry.lam")
	if err != nil {
		t.Fatalf("read geometry.lam: %v", err)
	}
	kc, err := ast.ParseCorpus(string(geomBytes))
	if err != nil {
		t.Fatalf("parse geometry.lam: %v", err)
	}

	htGrad, err := DifferentiateSeq(kc, kc.DictMap()["bessel_j1_ratio"].Body, GradOptions{
		InShapes: []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat)},
	})
	if err != nil {
		t.Fatalf("DifferentiateSeq bessel_j1_ratio: %v", err)
	}
	dOutHT, _ := PairVal(FloatVal(1.7), FloatVal(-0.4))
	for _, tc := range [][2]float32{{0.18, 0.4}, {1.6, 0.85}} {
		got := evalVMFloats(t, kc, htGrad.VJPBody, []Value{FloatVal(tc[0]), FloatVal(tc[1]), dOutHT})
		eps := float32(5e-4)
		for d := 0; d < 2; d++ {
			p, m := tc, tc
			p[d] += eps
			m[d] -= eps
			fp := evalVMFloats(t, kc, kc.DictMap()["bessel_j1_ratio"].Body, []Value{FloatVal(p[0]), FloatVal(p[1])})
			fm := evalVMFloats(t, kc, kc.DictMap()["bessel_j1_ratio"].Body, []Value{FloatVal(m[0]), FloatVal(m[1])})
			fd := (1.7*float64(fp[0]-fm[0]) - 0.4*float64(fp[1]-fm[1])) / (2.0 * float64(eps))
			if math.Abs(float64(got[d])-fd) > 2e-3 {
				t.Fatalf("bessel_j1_ratio %v dim=%d: AD=%v vs FD=%v", tc, d, got[d], fd)
			}
		}
	}

	v3Sh, _ := ParseShapeSpec("(f32,f32,f32)")
	quadSh, _ := ParseShapeSpec("((f32,f32,f32),(f32,f32,f32),(f32,f32,f32),(f32,f32,f32))")
	quadsArrSh := ArrayShape(1, quadSh)
	glArrSh := ArrayShape(9, v3Sh)

	k1Sol := kc.SolutionMap()["g3_quad_gauss9"].Body
	k1Grad, err := DifferentiateSeq(kc, k1Sol, GradOptions{
		InShapes:   []Shape{quadsArrSh, glArrSh, ScalarShape(KindFloat)},
		ActiveMask: []bool{true, false, false},
	})
	if err != nil {
		t.Fatalf("DifferentiateSeq @g3_quad_gauss9: %v", err)
	}

	vjpInShapes := []Shape{quadsArrSh, glArrSh, ScalarShape(KindFloat), k1Grad.OutShape}
	if _, err := CompileEntry(kc, k1Grad.VJPBody, vjpInShapes, TargetMetal); err != nil {
		t.Fatalf("Metal compile of @g3_quad_gauss9 VJP failed: %v", err)
	}

	baseCoords := []float32{
		0.0, 0.10, -0.42,
		0.5, 0.12, -0.40,
		0.5, 0.48, -0.22,
		0.0, 0.45, -0.25,
	}
	s35 := float32(math.Sqrt(3.0 / 5.0))
	g1d := []float32{-s35, 0, s35}
	w1d := []float32{5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0}
	var glFlat []float32
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			glFlat = append(glFlat, g1d[i], g1d[j], w1d[i]*w1d[j])
		}
	}
	off := 0
	glVal := UnflattenValue(glArrSh, glFlat, &off)

	seedFlat := make([]float32, 36)
	for i := range seedFlat {
		seedFlat[i] = float32(0.13*float64(i+1)) * float32(math.Cos(float64(i)))
	}
	off = 0
	dOutVal := UnflattenValue(k1Grad.OutShape, seedFlat, &off)

	off = 0
	qVal := UnflattenValue(quadsArrSh, baseCoords, &off)
	var ad12 []float32
	if HasCCompiler() {
		gotVal, err := EvalCompiledC(kc, k1Grad.VJPBody, []Value{qVal, glVal, FloatVal(0.0), dOutVal})
		if err != nil {
			t.Fatalf("EvalCompiledC @k1_quad_gauss9 VJP failed: %v", err)
		}
		FlattenValue(gotVal, &ad12)
	} else {
		ad12 = evalVMFloats(t, kc, k1Grad.VJPBody, []Value{qVal, glVal, FloatVal(0.0), dOutVal})
	}
	if len(ad12) != 12 {
		t.Fatalf("expected 12 quad vertex gradients, got %d", len(ad12))
	}

	eps := float32(5e-4)
	for cIdx := 0; cIdx < 12; cIdx++ {
		cp := append([]float32(nil), baseCoords...)
		cm := append([]float32(nil), baseCoords...)
		cp[cIdx] += eps
		cm[cIdx] -= eps
		o1, o2 := 0, 0
		qp := UnflattenValue(quadsArrSh, cp, &o1)
		qm := UnflattenValue(quadsArrSh, cm, &o2)
		fp := evalVMFloats(t, kc, k1Sol, []Value{qp, glVal, FloatVal(0.0)})
		fm := evalVMFloats(t, kc, k1Sol, []Value{qm, glVal, FloatVal(0.0)})
		var dot float64
		for k := range seedFlat {
			dot += float64(seedFlat[k]) * float64(fp[k]-fm[k]) / (2.0 * float64(eps))
		}
		if math.Abs(float64(ad12[cIdx])-dot) > 3e-3 {
			t.Fatalf("k1_quad_gauss9 vertex coord %d: compiled-C99 AD=%v vs FD=%v", cIdx, ad12[cIdx], dot)
		}
	}
}

func TestShift3DAndAdjoint(t *testing.T) {
	InitLamPrimitives()
	src := `
: ,, , , ;
@step3d
  ^ 2 3 4 ,, 1 0 -1 ,, shift3d
  [ 0.35 * + ] zip ;
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	sol := c.SolutionMap()["step3d"].Body

	n := 24
	arrSh := ArrayShape(n, ScalarShape(KindFloat))
	base := make([]float32, n)
	seed := make([]float32, n)
	for i := 0; i < n; i++ {
		base[i] = float32(i+1) * 0.25
		seed[i] = float32((i*7)%11 - 5)
	}
	o1, o2 := 0, 0
	inVal := UnflattenValue(arrSh, base, &o1)
	dOutVal := UnflattenValue(arrSh, seed, &o2)

	vmOut := evalVMFloats(t, c, sol, []Value{inVal})
	if HasCCompiler() {
		cOutVal, err := EvalCompiledC(c, sol, []Value{inVal})
		if err != nil {
			t.Fatalf("EvalCompiledC shift3d failed: %v", err)
		}
		var cOut []float32
		FlattenValue(cOutVal, &cOut)
		for i := 0; i < n; i++ {
			if math.Abs(float64(vmOut[i]-cOut[i])) > 1e-6 {
				t.Fatalf("shift3d VM vs C mismatch at %d: %v vs %v", i, vmOut[i], cOut[i])
			}
		}
	}
	if _, err := CompileEntry(c, sol, []Shape{arrSh}, TargetMetal); err != nil {
		t.Fatalf("CompileEntry TargetMetal shift3d failed: %v", err)
	}

	gr, err := DifferentiateSeq(c, sol, GradOptions{InShapes: []Shape{arrSh}})
	if err != nil {
		t.Fatalf("DifferentiateSeq shift3d: %v", err)
	}
	var adj []float32
	if HasCCompiler() {
		adjVal, err := EvalCompiledC(c, gr.VJPBody, []Value{inVal, dOutVal})
		if err != nil {
			t.Fatalf("EvalCompiledC shift3d VJP: %v", err)
		}
		FlattenValue(adjVal, &adj)
	} else {
		adj = evalVMFloats(t, c, gr.VJPBody, []Value{inVal, dOutVal})
	}
	eps := float32(1e-3)
	for i := 0; i < n; i++ {
		bp := append([]float32(nil), base...)
		bm := append([]float32(nil), base...)
		bp[i] += eps
		bm[i] -= eps
		op, om := 0, 0
		fp := evalVMFloats(t, c, sol, []Value{UnflattenValue(arrSh, bp, &op)})
		fm := evalVMFloats(t, c, sol, []Value{UnflattenValue(arrSh, bm, &om)})
		var fd float64
		for k := 0; k < n; k++ {
			fd += float64(seed[k]) * float64(fp[k]-fm[k]) / (2.0 * float64(eps))
		}
		if math.Abs(float64(adj[i])-fd) > 2e-3 {
			t.Fatalf("shift3d VJP[%d] = %v vs FD = %v", i, adj[i], fd)
		}
	}
}

func TestGradUnsupportedDiagnosticsAndLengthAD(t *testing.T) {
	InitLamPrimitives()

	src := `
@prod_red 1.0 [ * ] reduce ;
@use_at 0 at ;
@use_slice 0 1 slice 0.0 [ + ] reduce ;
@use_branch true [ 1.0 ] [ 2.0 ] branch ;
@mean_sq ^ [ ^ * ] map 0.0 [ + ] reduce ~ length / ;
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	arr4Sh := ArrayShape(4, ScalarShape(KindFloat))

	rejectCases := []struct {
		entry   string
		shapes  []Shape
		wantSub string
	}{}
	// Every fold, `at`, `slice`, and `branch` are differentiable (see TestGradSliceAtBranchIota for numeric checks).
	for _, ok := range []struct {
		entry  string
		shapes []Shape
	}{
		{"prod_red", []Shape{arr4Sh}},
		{"use_at", []Shape{arr4Sh}},
		{"use_slice", []Shape{arr4Sh}},
		{"use_branch", nil},
	} {
		if _, err := DifferentiateSeq(c, c.SolutionMap()[ok.entry].Body, GradOptions{InShapes: ok.shapes}); err != nil {
			t.Fatalf("@%s: expected lam grad to accept it, got %v", ok.entry, err)
		}
	}
	for _, tc := range rejectCases {
		_, err := DifferentiateSeq(c, c.SolutionMap()[tc.entry].Body, GradOptions{InShapes: tc.shapes})
		if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
			t.Fatalf("@%s: expected error containing %q, got %v", tc.entry, tc.wantSub, err)
		}
		if strings.Contains(err.Error(), "unsupported primitive \"at\"") && tc.entry == "prod_red" {
			t.Fatalf("@prod_red reported misleading \"at\" error: %v", err)
		}
	}

	// Verify `length` inside AD (`mean(x^2) = sum(x^2) / length(x)` -> d/dx_i = 2*x_i / N = 0.5*x_i for N=4).
	gr, err := DifferentiateSeq(c, c.SolutionMap()["mean_sq"].Body, GradOptions{InShapes: []Shape{arr4Sh}})
	if err != nil {
		t.Fatalf("DifferentiateSeq(@mean_sq) failed: %v", err)
	}
	inArr, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(-2.0), FloatVal(3.0), FloatVal(0.5)})
	gotVM := evalVMFloats(t, c, gr.VJPBody, []Value{inArr, FloatVal(1.0)})
	want := []float32{0.5, -1.0, 1.5, 0.25}
	for i := range want {
		if math.Abs(float64(gotVM[i]-want[i])) > 1e-6 {
			t.Fatalf("mean_sq VM grad[%d] = %v, want %v", i, gotVM[i], want[i])
		}
	}
	if HasCCompiler() {
		gotCVal, err := EvalCompiledC(c, gr.VJPBody, []Value{inArr, FloatVal(1.0)})
		if err != nil {
			t.Fatalf("EvalCompiledC(@mean_sq VJP) failed: %v", err)
		}
		var gotC []float32
		FlattenValue(gotCVal, &gotC)
		for i := range want {
			if math.Abs(float64(gotC[i]-want[i])) > 1e-6 {
				t.Fatalf("mean_sq C grad[%d] = %v, want %v", i, gotC[i], want[i])
			}
		}
	}
}

func TestMultiStagePipelineRunner(t *testing.T) {
	if !HasMetalToolchain() {
		t.Skip("skipping multi-stage C+Metal pipeline runner build: macOS Metal toolchain not available")
	}
	InitLamPrimitives()
	src := `
@stage_a
  _ [ 1.0 + ] map
;
@stage_b
  _ [ 0.5 * ] map
;
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	stages, err := ParsePipelineSchedule("stage_a:2,stage_b:1")
	if err != nil {
		t.Fatalf("ParsePipelineSchedule: %v", err)
	}
	el := Shape{Kind: KindFloat}
	inShapes := []Shape{
		{Kind: KindArray, ArrayLen: 8, Elem: &el},
		{Kind: KindFloat},
	}
	tmpDir := t.TempDir()
	cp, err := BuildPipelineBinariesFromShapes(c, stages, inShapes, tmpDir)
	if err != nil {
		t.Fatalf("BuildPipelineBinariesFromShapes: %v", err)
	}
	if cp.UniqueKernels != 2 || cp.DispatchesPerStep != 3 {
		t.Fatalf("unexpected pipeline counts: %+v", cp)
	}
	inBin := tmpDir + "/in.bin"
	outC := tmpDir + "/out_c.bin"
	if err := writeFloat32File(inBin, []float32{4, 4, 4, 4, 4, 4, 4, 4, 99}); err != nil {
		t.Fatalf("writeFloat32File: %v", err)
	}
	if out, err := exec.Command(tmpDir+"/pipe_c", inBin, outC, "2").CombinedOutput(); err != nil {
		t.Fatalf("pipe_c failed: %v (%s)", err, string(out))
	}
	gotC, err := readFloat32File(outC, 8)
	if err != nil {
		t.Fatalf("readFloat32File: %v", err)
	}
	for i, v := range gotC {
		if math.Abs(float64(v)-2.5) > 1e-5 {
			t.Fatalf("pipe_c[%d] = %v, want 2.5", i, v)
		}
	}
	outM := tmpDir + "/out_m.bin"
	if out, err := exec.Command(tmpDir+"/pipe_metal", inBin, outM, "2").CombinedOutput(); err != nil {
		if strings.Contains(string(out), "No Metal GPU device available") {
			t.Skip("Metal GPU device unavailable at runtime; verified compilation + pipe_c execution")
		}
		t.Fatalf("pipe_metal failed: %v (%s)", err, string(out))
	}
	gotM, err := readFloat32File(outM, 8)
	if err != nil {
		t.Fatalf("readFloat32File metal: %v", err)
	}
	for i, v := range gotM {
		if math.Abs(float64(v)-2.5) > 1e-5 {
			t.Fatalf("pipe_metal[%d] = %v, want 2.5", i, v)
		}
	}
}
