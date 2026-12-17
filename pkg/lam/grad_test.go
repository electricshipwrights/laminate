package lam

import (
	"math"
	"os/exec"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestScalaReverseModeAD(t *testing.T) {
	InitLamPrimitives()

	// 1. Nonlinear scalar + tuple + select(...) AD against central finite differences.
	lamSrc := `
package testad

extension (x: Num) {
  def sq = x * x
}

def nonlinearPairImpl(p) = {
  val (x, y) = p
  val num = x.exp * y.sin
  val den = select(y > 0.5, y.sqrt * 3.0, y.sq + 2.0)
  num / den
}
`
	laySrc := `
package testad

@grad
kernel def nonlinearPair(p: (F32, F32)): F32 = {
  nonlinearPairImpl(p)
}
`
	c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion: %v", err)
	}

	origK := c.KernelMap()["nonlinearPair"]
	vjpK := c.KernelMap()["nonlinearPair.vjp"]
	for _, pt := range [][2]float32{{0.7, 1.2}, {-0.4, 0.25}} {
		pVal, _ := PairVal(FloatVal(pt[0]), FloatVal(pt[1]))
		gotGrad := evalVMKernelFloats(t, c, vjpK, []Value{pVal, FloatVal(1.0)})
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
			fp := evalVMKernelFloats(t, c, origK, []Value{vp})[0]
			fm := evalVMKernelFloats(t, c, origK, []Value{vmv})[0]
			fd := float64(fp-fm) / (2.0 * float64(eps))
			if math.Abs(float64(gotGrad[d])-fd) > 2e-3 {
				t.Fatalf("pt=%v dim=%d: AD=%v vs FD=%v", pt, d, gotGrad[d], fd)
			}
		}
	}

	// 2. Differentiate `examples/geometry/geometry.lay` (`geometry.besselJ1Ratio` and `kernel.quadGauss9` with `-active 1,0,0`).
	kc, err := ast.LoadCorpusFile("../../examples/geometry/geometry.lay")
	if err != nil {
		t.Fatalf("load geometry.lay: %v", err)
	}

	htGrad, err := DifferentiateTarget(kc, "geometry.besselJ1Ratio", GradOptions{
		InShapes: []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat)},
	})
	if err != nil {
		t.Fatalf("DifferentiateTarget geometry.besselJ1Ratio: %v", err)
	}
	kcHT := kc.Clone()
	kcHT.Shapes = append(kcHT.Shapes, htGrad.GradShapeDecl)
	kcHT.Methods = append(kcHT.Methods, *htGrad.VJPMethod)
	if err := kcHT.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG bessel VJP: %v", err)
	}
	origHT := kc.ModuleMethodMap()["geometry.besselJ1Ratio"]
	vjpHT := kcHT.ModuleMethodMap()[htGrad.VJPMethod.Key()]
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
				t.Fatalf("besselJ1Ratio %v dim=%d: AD=%v vs FD=%v", tc, d, got[d], fd)
			}
		}
	}

	// Differentiate `kernel.quadGauss9` with ActiveMask `{true, false, false}`, masking inactive params as `ZeroCot`!
	k1Grad, err := DifferentiateTarget(kc, "kernel.quadGauss9", GradOptions{
		ActiveMask: []bool{true, false, false},
	})
	if err != nil {
		t.Fatalf("DifferentiateTarget kernel.quadGauss9: %v", err)
	}
	if k1Grad.GradShapeDecl.Slots[1].Type.Name != "ZeroCot" || k1Grad.GradShapeDecl.Slots[2].Type.Name != "ZeroCot" {
		t.Fatalf("expected ZeroCot for masked-out gauss & zFree slots, got %+v", k1Grad.GradShapeDecl.Slots)
	}

	kcQ := kc.Clone()
	kcQ.Shapes = append(kcQ.Shapes, k1Grad.GradShapeDecl)
	kcQ.Kernels = append(kcQ.Kernels, *k1Grad.VJPKernel)
	if err := kcQ.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG quadGauss9 masked VJP: %v", err)
	}

	vjpKD := *k1Grad.VJPKernel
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
	vjpPlan, err := LowerLayKernel(kcQ, vjpKD)
	if err != nil {
		t.Fatalf("LowerLayKernel quadGauss9 VJP failed: %v", err)
	}
	var ad12 []float32
	if HasCCompiler() {
		batchRes, err := EvalCompiledLayBatch(vjpPlan, [][]Value{{qVal, glVal, FloatVal(0.0), dOutVal}}, TargetC)
		if err != nil || batchRes[0].Err != nil {
			t.Fatalf("EvalCompiledLayBatch quadGauss9 VJP failed: %v / %v", err, batchRes)
		}
		FlattenValue(batchRes[0].Val, &ad12)
	} else {
		valVM, err := EvalLayKernel(vjpPlan, []Value{qVal, glVal, FloatVal(0.0), dOutVal})
		if err != nil {
			t.Fatalf("EvalLayKernel quadGauss9 VJP failed: %v", err)
		}
		FlattenValue(valVM, &ad12)
	}
	if len(ad12) != 12 {
		t.Fatalf("expected 12 quad vertex gradients, got %d", len(ad12))
	}

	origKD := kc.KernelMap()["quadGauss9"]
	origPlan, err := LowerLayKernel(kc, origKD)
	if err != nil {
		t.Fatalf("LowerLayKernel quadGauss9 primal failed: %v", err)
	}
	eps := float32(5e-4)
	for cIdx := 0; cIdx < 12; cIdx++ {
		cp := append([]float32(nil), baseCoords...)
		cm := append([]float32(nil), baseCoords...)
		cp[cIdx] += eps
		cm[cIdx] -= eps
		o1, o2 := 0, 0
		qp := UnflattenValue(vjpInShapes[0], cp, &o1)
		qm := UnflattenValue(vjpInShapes[0], cm, &o2)
		vpVal, err := EvalLayKernel(origPlan, []Value{qp, glVal, FloatVal(0.0)})
		if err != nil {
			t.Fatalf("EvalLayKernel(+eps): %v", err)
		}
		vmVal, err := EvalLayKernel(origPlan, []Value{qm, glVal, FloatVal(0.0)})
		if err != nil {
			t.Fatalf("EvalLayKernel(-eps): %v", err)
		}
		var fp, fm []float32
		FlattenValue(vpVal, &fp)
		FlattenValue(vmVal, &fm)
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
package shiftad

@grad
kernel def step3d[N](field: Buf[F32, N]): Buf[F32, N] = {
  val shifted = field.shift3d((2, 3, 4), (1, 0, -1), Halo.Periodic)
  field.zip(shifted).map { (a, b) => a + b * 0.35 }.toBuf
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	kd := c.KernelMap()["step3d"]
	vjpKD := c.KernelMap()["step3d.vjp"]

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

	primalPlan, err := LowerLayKernel(c, kd)
	if err != nil {
		t.Fatalf("LowerLayKernel(step3d): %v", err)
	}
	vmVal, err := EvalLayKernel(primalPlan, []Value{inVal})
	if err != nil {
		t.Fatalf("EvalLayKernel(step3d): %v", err)
	}
	var vmOut []float32
	FlattenValue(vmVal, &vmOut)

	if HasCCompiler() {
		batchRes, err := EvalCompiledLayBatch(primalPlan, [][]Value{{inVal}}, TargetC)
		if err != nil || batchRes[0].Err != nil {
			t.Fatalf("EvalCompiledLayBatch(TargetC) shift3d failed: %v / %v", err, batchRes)
		}
		var cOut []float32
		FlattenValue(batchRes[0].Val, &cOut)
		for i := 0; i < n; i++ {
			if math.Abs(float64(vmOut[i]-cOut[i])) > 1e-6 {
				t.Fatalf("shift3d VM vs C mismatch at %d: %v vs %v", i, vmOut[i], cOut[i])
			}
		}
	}
	if _, err := CompileLayKernel(c, kd, TargetMetal); err != nil {
		t.Fatalf("CompileLayKernel TargetMetal shift3d failed: %v", err)
	}
	if _, err := CompileLayKernel(c, vjpKD, TargetMetal); err != nil {
		t.Fatalf("CompileLayKernel TargetMetal shift3d.vjp failed: %v", err)
	}

	vjpPlan, err := LowerLayKernel(c, vjpKD)
	if err != nil {
		t.Fatalf("LowerLayKernel(step3d.vjp): %v", err)
	}
	var adj []float32
	if HasCCompiler() {
		batchRes, err := EvalCompiledLayBatch(vjpPlan, [][]Value{{inVal, dOutVal}}, TargetC)
		if err != nil || batchRes[0].Err != nil {
			t.Fatalf("EvalCompiledLayBatch(TargetC) shift3d.vjp: %v / %v", err, batchRes)
		}
		FlattenValue(batchRes[0].Val, &adj)
	} else {
		adjVal, err := EvalLayKernel(vjpPlan, []Value{inVal, dOutVal})
		if err != nil {
			t.Fatalf("EvalLayKernel(step3d.vjp): %v", err)
		}
		FlattenValue(adjVal, &adj)
	}
	eps := float32(1e-3)
	for i := 0; i < n; i++ {
		bp := append([]float32(nil), base...)
		bm := append([]float32(nil), base...)
		bp[i] += eps
		bm[i] -= eps
		op, om := 0, 0
		vp, _ := EvalLayKernel(primalPlan, []Value{UnflattenValue(arrSh, bp, &op)})
		vmv, _ := EvalLayKernel(primalPlan, []Value{UnflattenValue(arrSh, bm, &om)})
		var fp, fm []float32
		FlattenValue(vp, &fp)
		FlattenValue(vmv, &fm)
		var fd float64
		for k := 0; k < n; k++ {
			fd += float64(seed[k]) * float64(fp[k]-fm[k]) / (2.0 * float64(eps))
		}
		if math.Abs(float64(adj[i])-fd) > 2e-3 {
			t.Fatalf("shift3d VJP[%d] = %v vs FD = %v", i, adj[i], fd)
		}
	}
}

func TestGradEdgeCasesSizeAndHigherOrder(t *testing.T) {
	InitLamPrimitives()

	src := `
package edgead

@grad
def cube(x: F32): F32 = x * x * x

@grad
kernel def secondDerivCube(x: F32): F32 = {
  cube.vjp(x)(1.0).x
}

@grad
kernel def meanSq[N](xs: Buf[F32, N]): F32 = {
  xs.map { x => x * x }.sum / xs.size.toF32
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}

	// 1. Higher-order AD: d^2/dx^2 (x^3) at x = 2.0 == 6*x == 12.0!
	sdVJP := c.KernelMap()["secondDerivCube.vjp"]
	gotD2 := evalVMKernelFloats(t, c, sdVJP, []Value{FloatVal(2.0), FloatVal(1.0)})
	if len(gotD2) != 1 || math.Abs(float64(gotD2[0])-12.0) > 1e-5 {
		t.Fatalf("secondDerivCube.vjp(2.0) = %v, want [12.0]", gotD2)
	}

	// 2. `.size` inside AD (`mean(x^2) = sum(x^2) / xs.size` -> d/dx_i = 2*x_i / 4 = 0.5*x_i).
	vjpKD := c.KernelMap()["meanSq.vjp"]
	vjpPlan, err := LowerLayKernel(c, vjpKD)
	if err != nil {
		t.Fatalf("LowerLayKernel(meanSq.vjp): %v", err)
	}
	inArr, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(-2.0), FloatVal(3.0), FloatVal(0.5)})
	vmVal, err := EvalLayKernel(vjpPlan, []Value{inArr, FloatVal(1.0)})
	if err != nil {
		t.Fatalf("EvalLayKernel(meanSq.vjp): %v", err)
	}
	var gotVM []float32
	FlattenValue(vmVal, &gotVM)
	want := []float32{0.5, -1.0, 1.5, 0.25}
	for i := range want {
		if math.Abs(float64(gotVM[i]-want[i])) > 1e-6 {
			t.Fatalf("meanSq VM grad[%d] = %v, want %v", i, gotVM[i], want[i])
		}
	}
	if HasCCompiler() {
		batchRes, err := EvalCompiledLayBatch(vjpPlan, [][]Value{{inArr, FloatVal(1.0)}}, TargetC)
		if err != nil || batchRes[0].Err != nil {
			t.Fatalf("EvalCompiledLayBatch(meanSq.vjp) failed: %v / %v", err, batchRes)
		}
		var gotC []float32
		FlattenValue(batchRes[0].Val, &gotC)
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
package piperunner

kernel def stageA[N](state: Buf[F32, N], unused: F32): Buf[F32, N] = {
  state.map { x => x + 1.0 }
}

kernel def stageB[N](state: Buf[F32, N], unused: F32): Buf[F32, N] = {
  state.map { x => x * 0.5 }
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	if _, err := ParsePipelineSchedule("stageA:2"); err == nil {
		t.Fatalf("expected error on v1 schedule syntax without '='")
	}
	stages, err := ParsePipelineSchedule("stageA=2,stageB=1")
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
