package lam

import (
	"math"
	"os/exec"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestValueSmalltalkReverseModeAD(t *testing.T) {
	InitLamPrimitives()

	// 1. Nonlinear scalar + tuple + select:else: AD against central finite differences.
	src := `
module TestAD

Number >> sq [ self * self ]

nonlinearPair: p [
    | x y num den |
    { x. y } := p.
    num := x exp * y sin.
    den := (y > 0.5) select: y sqrt * 3.0 else: y sq + 2.0.
    num / den
]
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	shPair := PairShape(ScalarShape(KindFloat), ScalarShape(KindFloat))
	g1, err := DifferentiateTarget(c, "TestAD.nonlinearPair:", GradOptions{
		InShapes: []Shape{shPair},
		Split:    true,
	})
	if err != nil {
		t.Fatalf("DifferentiateTarget nonlinearPair: %v", err)
	}
	c1 := c.Clone()
	c1.Shapes = append(c1.Shapes, *g1.TapeShapeDecl, g1.GradShapeDecl)
	c1.Methods = append(c1.Methods, *g1.FwdMethod, *g1.BwdMethod, *g1.VJPMethod)
	if err := c1.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG: %v", err)
	}

	origM := c.ModuleMethodMap()["TestAD.nonlinearPair:"]
	vjpM := c1.ModuleMethodMap()["TestAD.nonlinearPair:vjp:"]
	for _, pt := range [][2]float32{{0.7, 1.2}, {-0.4, 0.25}} {
		pVal, _ := PairVal(FloatVal(pt[0]), FloatVal(pt[1]))
		gotGrad := evalVMMethodFloats(t, c1, vjpM, []Value{pVal, FloatVal(1.0)})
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
			fp := evalVMMethodFloats(t, c, origM, []Value{vp})[0]
			fm := evalVMMethodFloats(t, c, origM, []Value{vmv})[0]
			fd := float64(fp-fm) / (2.0 * float64(eps))
			if math.Abs(float64(gotGrad[d])-fd) > 2e-3 {
				t.Fatalf("pt=%v dim=%d: AD=%v vs FD=%v", pt, d, gotGrad[d], fd)
			}
		}
	}

	// 2. Differentiate `examples/geometry/geometry.lay` (`Geometry.besselJ1RatioK:dz:` and `kernel.quadGauss9:gauss:zFree:` with `-active 1,0,0`).
	kc, err := ast.LoadCorpusFileForGrad("../../examples/geometry/geometry.lay", "Geometry.besselJ1RatioK:dz:", "")
	if err != nil {
		t.Fatalf("load geometry.lay: %v", err)
	}

	htGrad, err := DifferentiateTarget(kc, "Geometry.besselJ1RatioK:dz:", GradOptions{
		InShapes: []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat)},
	})
	if err != nil {
		t.Fatalf("DifferentiateTarget besselJ1RatioK:dz:: %v", err)
	}
	kcHT := kc.Clone()
	kcHT.Shapes = append(kcHT.Shapes, htGrad.GradShapeDecl)
	kcHT.Methods = append(kcHT.Methods, *htGrad.VJPMethod)
	if err := kcHT.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG bessel VJP: %v", err)
	}
	origHT := kc.ModuleMethodMap()["Geometry.besselJ1RatioK:dz:"]
	vjpHT := kcHT.ModuleMethodMap()["Geometry.besselJ1RatioK:dz:vjp:"]
	dOutHT, _ := PairVal(FloatVal(1.7), FloatVal(-0.4))
	for _, tc := range [][2]float32{{0.18, 0.4}, {1.6, 0.85}} {
		got := evalVMMethodFloats(t, kcHT, vjpHT, []Value{FloatVal(tc[0]), FloatVal(tc[1]), dOutHT})
		eps := float32(5e-4)
		for d := 0; d < 2; d++ {
			p, m := tc, tc
			p[d] += eps
			m[d] -= eps
			fp := evalVMMethodFloats(t, kc, origHT, []Value{FloatVal(p[0]), FloatVal(p[1])})
			fm := evalVMMethodFloats(t, kc, origHT, []Value{FloatVal(m[0]), FloatVal(m[1])})
			fd := (1.7*float64(fp[0]-fm[0]) - 0.4*float64(fp[1]-fm[1])) / (2.0 * float64(eps))
			if math.Abs(float64(got[d])-fd) > 2e-3 {
				t.Fatalf("besselJ1RatioK:dz: %v dim=%d: AD=%v vs FD=%v", tc, d, got[d], fd)
			}
		}
	}

	// Differentiate `kernel.quadGauss9:gauss:zFree:` polymorphically (no `-in`!), masking inactive params as `ZeroCot`!
	k1Grad, err := DifferentiateTarget(kc, "kernel.quadGauss9:gauss:zFree:", GradOptions{
		ActiveMask: []bool{true, false, false},
	})
	if err != nil {
		t.Fatalf("DifferentiateTarget kernel.quadGauss9:gauss:zFree:: %v", err)
	}
	// Verify inactive slots have `ZeroCot` type (0 flat floats!):
	if k1Grad.GradShapeDecl.Slots[1].Type.Name != "ZeroCot" || k1Grad.GradShapeDecl.Slots[2].Type.Name != "ZeroCot" {
		t.Fatalf("expected ZeroCot for masked-out gauss & zFree slots, got %+v", k1Grad.GradShapeDecl.Slots)
	}

	kcQ := kc.Clone()
	kcQ.Shapes = append(kcQ.Shapes, k1Grad.GradShapeDecl)
	kcQ.Kernels = append(kcQ.Kernels, *k1Grad.VJPKernel)
	if err := kcQ.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG quadGauss9 VJP: %v\n%s", err, k1Grad.FormatDecls(false))
	}

	vjpKD := kcQ.KernelMap()["quadGauss9:gauss:zFree:vjp:"]
	vjpInShapes, vjpOutShape, err := SpecializeKernelDims(kcQ, vjpKD, "N=1")
	if err != nil {
		t.Fatalf("SpecializeKernelDims(quadGauss9 VJP, N=1): %v", err)
	}
	if FlatCount(vjpOutShape) != 12 {
		t.Fatalf("expected 12 flat float slots for Grad[1] (ZeroCot takes 0 slots!), got %d", FlatCount(vjpOutShape))
	}
	if _, err := CompileLayKernel(kcQ, vjpKD, TargetMetal); err != nil {
		t.Fatalf("Metal compile of .lay quadGauss9 VJP failed: %v", err)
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
	glVal := UnflattenValue(vjpInShapes[1], glFlat, &off)

	seedFlat := make([]float32, 36)
	for i := range seedFlat {
		seedFlat[i] = float32(0.13*float64(i+1)) * float32(math.Cos(float64(i)))
	}
	off = 0
	dOutVal := UnflattenValue(vjpInShapes[3], seedFlat, &off)

	off = 0
	qVal := UnflattenValue(vjpInShapes[0], baseCoords, &off)
	var ad12 []float32
	if HasCCompiler() {
		vjpPlan, err := LowerLayKernel(kcQ, vjpKD)
		if err != nil {
			t.Fatalf("LowerLayKernel quadGauss9 VJP failed: %v", err)
		}
		batchRes, err := EvalCompiledLayBatch(vjpPlan, [][]Value{{qVal, glVal, FloatVal(0.0), dOutVal}}, TargetC)
		if err != nil || batchRes[0].Err != nil {
			t.Fatalf("EvalCompiledLayBatch quadGauss9 VJP failed: %v / %v", err, batchRes)
		}
		FlattenValue(batchRes[0].Val, &ad12)
	} else {
		ad12 = evalVMKernelFloats(t, kcQ, vjpKD, []Value{qVal, glVal, FloatVal(0.0), dOutVal})
	}
	if len(ad12) != 12 {
		t.Fatalf("expected 12 quad vertex gradients, got %d", len(ad12))
	}

	origKD := kc.KernelMap()["quadGauss9:gauss:zFree:"]
	eps := float32(5e-4)
	for cIdx := 0; cIdx < 12; cIdx++ {
		cp := append([]float32(nil), baseCoords...)
		cm := append([]float32(nil), baseCoords...)
		cp[cIdx] += eps
		cm[cIdx] -= eps
		o1, o2 := 0, 0
		qp := UnflattenValue(vjpInShapes[0], cp, &o1)
		qm := UnflattenValue(vjpInShapes[0], cm, &o2)
		fp := evalVMKernelFloats(t, kc, origKD, []Value{qp, glVal, FloatVal(0.0)})
		fm := evalVMKernelFloats(t, kc, origKD, []Value{qm, glVal, FloatVal(0.0)})
		var dot float64
		for k := range seedFlat {
			dot += float64(seedFlat[k]) * float64(fp[k]-fm[k]) / (2.0 * float64(eps))
		}
		if math.Abs(float64(ad12[cIdx])-dot) > 3e-3 {
			t.Fatalf("quadGauss9 vertex coord %d: AD=%v vs FD=%v", cIdx, ad12[cIdx], dot)
		}
	}
}

func TestShift3DAndAdjoint(t *testing.T) {
	InitLamPrimitives()
	src := `
kernel step3d: f32[N] field -> f32[N] [
    | shifted |
    shifted := field shift3d: { 2. 3. 4 } by: { 1. 0. -1 }.
    field with: shifted collect: [ :a :b | a + (b * 0.35) ]
]
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	kd := c.KernelMap()["step3d:"]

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

	vmOut := evalVMKernelFloats(t, c, kd, []Value{inVal})
	if HasCCompiler() {
		cOutVal, err := EvalCompiledCKernel(c, kd, []Value{inVal}, arrSh)
		if err != nil {
			t.Fatalf("EvalCompiledCKernel shift3d failed: %v", err)
		}
		var cOut []float32
		FlattenValue(cOutVal, &cOut)
		for i := 0; i < n; i++ {
			if math.Abs(float64(vmOut[i]-cOut[i])) > 1e-6 {
				t.Fatalf("shift3d VM vs C mismatch at %d: %v vs %v", i, vmOut[i], cOut[i])
			}
		}
	}
	if _, err := CompileKernel(c, kd, []Shape{arrSh}, arrSh, TargetMetal); err != nil {
		t.Fatalf("CompileKernel TargetMetal shift3d failed: %v", err)
	}

	gr, err := DifferentiateTarget(c, "kernel.step3d:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget step3d: %v", err)
	}
	cVJP := c.Clone()
	cVJP.Shapes = append(cVJP.Shapes, gr.GradShapeDecl)
	cVJP.Kernels = append(cVJP.Kernels, *gr.VJPKernel)
	if err := cVJP.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG: %v", err)
	}
	vjpKD := cVJP.KernelMap()["step3d:vjp:"]
	_, vjpOutSh, err := SpecializeKernelDims(cVJP, vjpKD, "N=24")
	if err != nil {
		t.Fatalf("SpecializeKernelDims: %v", err)
	}

	var adj []float32
	if HasCCompiler() {
		adjVal, err := EvalCompiledCKernel(cVJP, vjpKD, []Value{inVal, dOutVal}, vjpOutSh)
		if err != nil {
			t.Fatalf("EvalCompiledCKernel shift3d VJP: %v", err)
		}
		FlattenValue(adjVal, &adj)
	} else {
		adj = evalVMKernelFloats(t, cVJP, vjpKD, []Value{inVal, dOutVal})
	}
	eps := float32(1e-3)
	for i := 0; i < n; i++ {
		bp := append([]float32(nil), base...)
		bm := append([]float32(nil), base...)
		bp[i] += eps
		bm[i] -= eps
		op, om := 0, 0
		fp := evalVMKernelFloats(t, c, kd, []Value{UnflattenValue(arrSh, bp, &op)})
		fm := evalVMKernelFloats(t, c, kd, []Value{UnflattenValue(arrSh, bm, &om)})
		var fd float64
		for k := 0; k < n; k++ {
			fd += float64(seed[k]) * float64(fp[k]-fm[k]) / (2.0 * float64(eps))
		}
		if math.Abs(float64(adj[i])-fd) > 2e-3 {
			t.Fatalf("shift3d VJP[%d] = %v vs FD = %v", i, adj[i], fd)
		}
	}
}

func TestGradEdgeCasesLengthHigherOrderAndStemCollisions(t *testing.T) {
	InitLamPrimitives()

	src := `
module Edge

shape Foo_a { Float x }
shape Foo { Float x }

Foo_a >> b [ self x * 2.0 ]
Foo >> a_b [ self x * 3.0 ]

applyTwice: block to: x [
    block value: (block value: x)
]

kernel meanSq: f32[N] xs -> f32 [
    ((xs collect: [ :x | x * x ]) inject: 0.0 into: [ :s :v | s + v ]) / (xs length)
]
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}

	// 1. Higher-order helper ply taking a block parameter cannot be a standalone `-word` target (§5).
	if _, err := DifferentiateTarget(c, "Edge.applyTwice:to:", GradOptions{
		InShapes: []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat)},
	}); err == nil || !strings.Contains(err.Error(), "higher-order combinator") {
		t.Fatalf("expected higher-order combinator rejection, got %v", err)
	}

	// 2. Underscore stem collision (`Foo_a >> b` vs `Foo >> a_b` -> `Foo_a_b_0Grad`), overridable via `-name`.
	gA, err := DifferentiateTarget(c, "Foo_a.b", GradOptions{
		InShapes: []Shape{NominalShape("Foo_a", nil, []string{"x"}, []Shape{ScalarShape(KindFloat)})},
	})
	if err != nil {
		t.Fatalf("DifferentiateTarget(Foo_a.b): %v", err)
	}
	cWithA := c.Clone()
	cWithA.Shapes = append(cWithA.Shapes, gA.GradShapeDecl)
	cWithA.Methods = append(cWithA.Methods, *gA.VJPMethod)
	if err := cWithA.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG: %v", err)
	}
	fooSh := NominalShape("Foo", nil, []string{"x"}, []Shape{ScalarShape(KindFloat)})
	if _, err := DifferentiateTarget(cWithA, "Foo.a_b", GradOptions{InShapes: []Shape{fooSh}}); err == nil || !strings.Contains(err.Error(), "stem collision") {
		t.Fatalf("expected underscore stem collision error, got %v", err)
	}
	if _, err := DifferentiateTarget(cWithA, "Foo.a_b", GradOptions{InShapes: []Shape{fooSh}, CustomName: "abDistinctVjp:"}); err != nil {
		t.Fatalf("expected -name override to resolve stem collision, got %v", err)
	}

	// 3. `length` inside AD (`mean(x^2) = sum(x^2) / length(x)` -> d/dx_i = 2*x_i / 4 = 0.5*x_i).
	gr, err := DifferentiateTarget(c, "kernel.meanSq:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget(meanSq:): %v", err)
	}
	cMean := c.Clone()
	cMean.Shapes = append(cMean.Shapes, gr.GradShapeDecl)
	cMean.Kernels = append(cMean.Kernels, *gr.VJPKernel)
	if err := cMean.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG: %v", err)
	}
	vjpKD := cMean.KernelMap()["meanSq:vjp:"]
	_, vjpOutSh, _ := SpecializeKernelDims(cMean, vjpKD, "N=4")
	inArr, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(-2.0), FloatVal(3.0), FloatVal(0.5)})
	gotVM := evalVMKernelFloats(t, cMean, vjpKD, []Value{inArr, FloatVal(1.0)})
	want := []float32{0.5, -1.0, 1.5, 0.25}
	for i := range want {
		if math.Abs(float64(gotVM[i]-want[i])) > 1e-6 {
			t.Fatalf("meanSq VM grad[%d] = %v, want %v", i, gotVM[i], want[i])
		}
	}
	if HasCCompiler() {
		gotCVal, err := EvalCompiledCKernel(cMean, vjpKD, []Value{inArr, FloatVal(1.0)}, vjpOutSh)
		if err != nil {
			t.Fatalf("EvalCompiledCKernel(meanSq:vjp:) failed: %v", err)
		}
		var gotC []float32
		FlattenValue(gotCVal, &gotC)
		for i := range want {
			if math.Abs(float64(gotC[i]-want[i])) > 1e-6 {
				t.Fatalf("meanSq C grad[%d] = %v, want %v", i, gotC[i], want[i])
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
kernel stageA: f32[N] state ctx: f32 unused -> f32[N] [
    state collect: [ :x | x + 1.0 ]
]
kernel stageB: f32[N] state ctx: f32 unused -> f32[N] [
    state collect: [ :x | x * 0.5 ]
]
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	if _, err := ParsePipelineSchedule("stageA:2"); err == nil {
		t.Fatalf("expected error on v1 schedule syntax without '='")
	}
	stages, err := ParsePipelineSchedule("stageA:ctx:=2,stageB:ctx:=1")
	if err != nil {
		t.Fatalf("ParsePipelineSchedule: %v", err)
	}
	inShapes := []Shape{
		ArrayShape(8, ScalarShape(KindFloat)),
		ScalarShape(KindFloat),
	}
	tmpDir := t.TempDir()
	cp, err := BuildPipelineBinariesFromShapes(c, stages, inShapes, tmpDir)
	if err != nil {
		t.Fatalf("BuildPipelineBinariesFromShapes: %v", err)
	}
	if cp.UniqueKernels != 2 || cp.DispatchesPerStep != 3 {
		t.Fatalf("unexpected pipeline counts: %+v", cp)
	}
	inCBin := tmpDir + "/in_c.bin"
	outC := tmpDir + "/out_c.bin"
	if err := writeFloat64File(inCBin, []float64{4, 4, 4, 4, 4, 4, 4, 4, 99}); err != nil {
		t.Fatalf("writeFloat64File: %v", err)
	}
	if out, err := exec.Command(tmpDir+"/pipe_c", inCBin, outC, "2").CombinedOutput(); err != nil {
		t.Fatalf("pipe_c failed: %v (%s)", err, string(out))
	}
	gotC, err := readFloat64File(outC, 8)
	if err != nil {
		t.Fatalf("readFloat64File: %v", err)
	}
	for i, v := range gotC {
		if math.Abs(v-2.5) > 1e-13 {
			t.Fatalf("pipe_c[%d] = %v, want 2.5", i, v)
		}
	}
	inBin := tmpDir + "/in.bin"
	if err := writeFloat32File(inBin, []float32{4, 4, 4, 4, 4, 4, 4, 4, 99}); err != nil {
		t.Fatalf("writeFloat32File: %v", err)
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
