package lam

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func runScalaLay4Backends(
	t *testing.T,
	plan *LayKernelPlan,
	batchDims []map[string]int,
	batchInputs [][]Value,
	absTol, relTol float64,
) []Value {
	t.Helper()
	vmOuts := make([]Value, len(batchInputs))
	for i, ins := range batchInputs {
		var expDims map[string]int
		if i < len(batchDims) {
			expDims = batchDims[i]
		}
		v, err := EvalLayKernelWithDims(plan, expDims, ins)
		if err != nil {
			t.Fatalf("VM case %d failed: %v", i, err)
		}
		vmOuts[i] = v
	}

	var targets []Target
	if HasCCompiler() {
		targets = append(targets, TargetC, TargetCEmu)
	}
	if HasMetalDevice() {
		targets = append(targets, TargetMetal)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatchWithDims(plan, batchDims, batchInputs, tgt)
		if err != nil {
			t.Fatalf("target %v batch compile/exec error: %v", tgt, err)
		}
		for i, r := range res {
			if r.Err != nil {
				t.Fatalf("target %v case %d runtime error: %v", tgt, i, r.Err)
			}
			aTol, rTol := absTol, relTol
			if tgt == TargetC {
				aTol, rTol = 1e-12, 1e-12
			}
			if !ValuesApproxEqual(r.Val, vmOuts[i], aTol, rTol) {
				t.Fatalf("target %v case %d mismatch:\n  got:  %s\n  want: %s", tgt, i, r.Val.String(), vmOuts[i].String())
			}
		}
	}
	return vmOuts
}

func assertScalaLayFault4Backends(
	t *testing.T,
	plan *LayKernelPlan,
	expDims map[string]int,
	ins []Value,
	wantFault FaultMask,
) {
	t.Helper()
	_, vmErr := EvalLayKernelWithDims(plan, expDims, ins)
	var vmRF *RuntimeFaultError
	if !errors.As(vmErr, &vmRF) || (vmRF.Fault&wantFault) == 0 {
		t.Fatalf("VM expected fault %v, got: %v", wantFault, vmErr)
	}

	var targets []Target
	if HasCCompiler() {
		targets = append(targets, TargetC, TargetCEmu)
	}
	if HasMetalDevice() {
		targets = append(targets, TargetMetal)
	}
	var dimsSlice []map[string]int
	if expDims != nil {
		dimsSlice = []map[string]int{expDims}
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatchWithDims(plan, dimsSlice, [][]Value{ins}, tgt)
		if err != nil {
			t.Fatalf("target %v fault batch compile/exec error: %v", tgt, err)
		}
		var rf *RuntimeFaultError
		if !errors.As(res[0].Err, &rf) || (rf.Fault&wantFault) == 0 {
			t.Fatalf("target %v expected fault %v, got: %v", tgt, wantFault, res[0].Err)
		}
	}
}

func TestScalaLayCompanionKochinReduce2DAndZeroDRAMView(t *testing.T) {
	tmpDir := t.TempDir()
	lamSrc := `
package kochin

case class Vec3(x, y, z) {
  def dot(o) = x * o.x + y * o.y + z * o.z
}

case class Complex(re, im) {
  def +(o) = Complex(re + o.re, im + o.im)
  def *(o) = Complex(re * o.re - im * o.im, re * o.im + im * o.re)
  def scale(s) = Complex(re * s, im * s)
  def normSq = re * re + im * im
}

def cis(theta) = Complex(theta.cos, theta.sin)

case class Panel(center, strength, area)

case class KochinMode(dir, kWave) {
  def pairWith(p) = {
    val phase = dir.dot(p.center) * kWave
    val decay = (p.center.z * kWave).exp
    cis(phase).scale(p.strength * p.area * decay)
  }
}
`
	laySrc := `
package kochin

case class Panel(center: Vec3[F64], strength: F64, area: F64)
case class KochinMode(dir: Vec3[F64], kWave: F64)

kernel def waveResistance[M, P](
  modes: Buf[KochinMode, M],
  panels: Buf[Panel, P],
  weights: Buf[F64, M]
): F64 = {
  val amps = modes.reduce2d(panels, Complex(0.0, 0.0)) { (m, p) => m.pairWith(p) }
  weights.zip(amps).map { (w, z) => w * z.normSq }.sum
}
`
	lamPath := filepath.Join(tmpDir, "kochin.lam")
	layPath := filepath.Join(tmpDir, "kochin.lay")
	if err := os.WriteFile(lamPath, []byte(lamSrc), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(layPath, []byte(laySrc), 0644); err != nil {
		t.Fatal(err)
	}

	c, err := ast.LoadScalaLayFile(layPath)
	if err != nil {
		t.Fatalf("LoadScalaLayFile(kochin.lay): %v", err)
	}
	plan, err := LowerLayKernel(c, c.Kernels[0])
	if err != nil {
		t.Fatalf("LowerLayKernel(waveResistance): %v", err)
	}

	// Verify `weights.zip(amps).map { ... }.sum` fused `View.map` directly into `sum` with ZERO intermediate map buffer!
	staticStats := ComputeLayStaticKernelStats(plan)
	if len(staticStats.IntermediateBuffers) != 1 {
		t.Fatalf("expected exactly 1 intermediate DRAM buffer (`amps`), got %d: %v",
			len(staticStats.IntermediateBuffers), staticStats.IntermediateBuffers)
	}
	if staticStats.MaxDispatches != 4 {
		t.Fatalf("expected MaxDispatches == 4 (2 reduce2d + 2 sum, 0 View.map), got %d", staticStats.MaxDispatches)
	}

	sm := c.ShapeMap()
	vec3Sh, _ := ConstructNominalShape(sm, sm["Vec3"], []Shape{ScalarShape(KindFloat64), ScalarShape(KindFloat64), ScalarShape(KindFloat64)})
	panelSh, _ := ConstructNominalShape(sm, sm["Panel"], []Shape{vec3Sh, ScalarShape(KindFloat64), ScalarShape(KindFloat64)})
	modeSh, _ := ConstructNominalShape(sm, sm["KochinMode"], []Shape{vec3Sh, ScalarShape(KindFloat64)})

	makeCase := func(M, P int) ([]Value, float64) {
		modes := make([]Value, M)
		weights := make([]Value, M)
		type modeGo struct{ dx, dy, dz, kw, w float64 }
		mGo := make([]modeGo, M)
		for m := 0; m < M; m++ {
			th := 0.25 * float64(m)
			dx, dy := math.Cos(th), math.Sin(th)
			kw := 0.8 + 0.1*float64(m)
			w := 0.5 + 0.15*float64(m)
			mGo[m] = modeGo{dx, dy, 0.0, kw, w}
			dv, _ := ShapeVal(vec3Sh, []Value{Float64Val(dx), Float64Val(dy), Float64Val(0.0)})
			mv, _ := ShapeVal(modeSh, []Value{dv, Float64Val(kw)})
			modes[m] = mv
			weights[m] = Float64Val(w)
		}
		panels := make([]Value, P)
		type panGo struct{ x, y, z, s, a float64 }
		pGo := make([]panGo, P)
		for p := 0; p < P; p++ {
			x := -1.5 + 0.12*float64(p)
			y := 0.3 * math.Sin(float64(p)*0.4)
			z := -0.25 - 0.02*float64(p%7)
			s := 0.4 - 0.03*float64(p%5)
			a := 0.18 + 0.01*float64(p%4)
			pGo[p] = panGo{x, y, z, s, a}
			cv, _ := ShapeVal(vec3Sh, []Value{Float64Val(x), Float64Val(y), Float64Val(z)})
			pv, _ := ShapeVal(panelSh, []Value{cv, Float64Val(s), Float64Val(a)})
			panels[p] = pv
		}
		var want float64
		for m := 0; m < M; m++ {
			var reSum, imSum float64
			for p := 0; p < P; p++ {
				phase := (mGo[m].dx*pGo[p].x + mGo[m].dy*pGo[p].y) * mGo[m].kw
				scale := pGo[p].s * pGo[p].a * math.Exp(pGo[p].z*mGo[m].kw)
				reSum += math.Cos(phase) * scale
				imSum += math.Sin(phase) * scale
			}
			want += mGo[m].w * (reSum*reSum + imSum*imSum)
		}
		mArr, _ := ArrayVal(modes)
		pArr, _ := ArrayVal(panels)
		wArr, _ := ArrayVal(weights)
		return []Value{mArr, pArr, wArr}, want
	}

	in1, want1 := makeCase(5, 11)
	in2, want2 := makeCase(9, 290) // exercises multi-tile split-K (> 256) in reduce2d!
	outs := runScalaLay4Backends(t, plan, nil, [][]Value{in1, in2}, 1e-9, 1e-9)
	if math.Abs(outs[0].AsF64()-want1) > 1e-11 {
		t.Fatalf("case 0 got %.15g, want %.15g", outs[0].AsF64(), want1)
	}
	if math.Abs(outs[1].AsF64()-want2) > 1e-10 {
		t.Fatalf("case 1 got %.15g, want %.15g", outs[1].AsF64(), want2)
	}
}

func TestScalaLayHeterogeneousRefinementTabulate2DAndBuf2D(t *testing.T) {
	lamSrc := `
package froude

case class Vec3(x, y, z) {
  def +(o) = Vec3(x + o.x, y + o.y, z + o.z)
  def *(s) = Vec3(x * s, y * s, z * s)
  def dot(o) = x * o.x + y * o.y + z * o.z
}

case class Dual2(v, d0, d1)

case class PanelGeom(center, normal, area, bcType, active) {
  def influence(probe) = {
    val diff = Vec3(center.x - probe.x, center.y - probe.y, center.z - probe.z)
    val r2 = diff.dot(diff) + 0.25
    val raw = normal.dot(diff) * area / r2
    select(active && bcType == 1, raw, 0.0)
  }
}
`
	laySrc := `
package froude

case class PanelGeom(center: Vec3[F64], normal: Vec3[F64], area: F64, bcType: I32, active: Bool)

// Exercises 3 distinct concrete layouts of unrefined .lam Dual2[...] in one C99/Metal translation unit
// (Dual2[PanelGeom], Dual2[Vec3[F32]], Dual2[F32]) alongside tabulate2d + Buf2D (rows, cols, mat(i, j)).
kernel def buildAndQueryInfluence[M, P](
  probes: Buf[Vec3[F64], M],
  dualPanels: Buf[Dual2[PanelGeom], P],
  probeShift32: Dual2[Vec3[F32]],
  scale32: Dual2[F32],
  qRow: I32,
  qCol: I32
): (Buf2D[F64, M, P], F64, I32, I32) = {
  val mat = probes.tabulate2d(dualPanels) { (pr, dp) =>
    dp.v.influence(pr) + (probeShift32.v.x * scale32.v).toF64 * 0.0
  }
  val picked = mat(qRow, qCol)
  val guardedNext = (0 until M).map { r =>
    select(qCol + 1 < mat.cols && r < mat.rows, mat(r, qCol + 1), 0.5)
  }.sum
  (mat, picked + guardedNext, mat.rows, mat.cols)
}
`
	c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion: %v", err)
	}
	plan, err := LowerLayKernel(c, c.Kernels[0])
	if err != nil {
		t.Fatalf("LowerLayKernel: %v", err)
	}

	sm := c.ShapeMap()
	vec3F64, _ := ConstructNominalShape(sm, sm["Vec3"], []Shape{ScalarShape(KindFloat64), ScalarShape(KindFloat64), ScalarShape(KindFloat64)})
	vec3F32, _ := ConstructNominalShape(sm, sm["Vec3"], []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat), ScalarShape(KindFloat)})
	pgSh, _ := ConstructNominalShape(sm, sm["PanelGeom"], []Shape{vec3F64, vec3F64, ScalarShape(KindFloat64), ScalarShape(KindInt), ScalarShape(KindBool)})
	dualPGSh, _ := ConstructNominalShape(sm, sm["Dual2"], []Shape{pgSh, pgSh, pgSh})
	dualV3Sh, _ := ConstructNominalShape(sm, sm["Dual2"], []Shape{vec3F32, vec3F32, vec3F32})
	dualF32Sh, _ := ConstructNominalShape(sm, sm["Dual2"], []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat), ScalarShape(KindFloat)})

	M, P := 3, 4
	probes := make([]Value, M)
	for i := 0; i < M; i++ {
		pv, _ := ShapeVal(vec3F64, []Value{Float64Val(0.2 * float64(i)), Float64Val(-0.1 * float64(i)), Float64Val(-0.5)})
		probes[i] = pv
	}
	dPanels := make([]Value, P)
	for j := 0; j < P; j++ {
		ctr, _ := ShapeVal(vec3F64, []Value{Float64Val(0.5 + 0.3*float64(j)), Float64Val(0.1 * float64(j)), Float64Val(-0.2)})
		nrm, _ := ShapeVal(vec3F64, []Value{Float64Val(0.0), Float64Val(0.0), Float64Val(1.0)})
		bc := int32(1)
		if j == 2 {
			bc = 2
		}
		act := j != 3
		pg, _ := ShapeVal(pgSh, []Value{ctr, nrm, Float64Val(0.4 + 0.05*float64(j)), IntVal(bc), BoolVal(act)})
		dp, _ := ShapeVal(dualPGSh, []Value{pg, pg, pg})
		dPanels[j] = dp
	}
	v3Zero, _ := ShapeVal(vec3F32, []Value{FloatVal(1.0), FloatVal(0.0), FloatVal(0.0)})
	dv3, _ := ShapeVal(dualV3Sh, []Value{v3Zero, v3Zero, v3Zero})
	df32, _ := ShapeVal(dualF32Sh, []Value{FloatVal(2.0), FloatVal(0.0), FloatVal(0.0)})
	pArr, _ := ArrayVal(probes)
	dpArr, _ := ArrayVal(dPanels)

	// Case 0: qCol = 3 (last column, so `qCol + 1 == 4 == mat.cols` is OOB in `mat(r, qCol + 1)`, MUST be masked by `select`!)
	insValid := []Value{pArr, dpArr, dv3, df32, IntVal(1), IntVal(3)}
	outs := runScalaLay4Backends(t, plan, nil, [][]Value{insValid}, 1e-10, 1e-10)
	// Unpack `(mat, scalar, rows, cols)` right-nested tuple:
	rowsGot := outs[0].Right.Right.Left.I32
	colsGot := outs[0].Right.Right.Right.I32
	if rowsGot != int32(M) || colsGot != int32(P) {
		t.Fatalf("expected rows=%d cols=%d, got rows=%d cols=%d", M, P, rowsGot, colsGot)
	}
	if len(outs[0].Left.Elems) != M*P {
		t.Fatalf("expected Buf2D length %d, got %d", M*P, len(outs[0].Left.Elems))
	}

	// Unguarded 2D column wrap-around (`qRow = 0, qCol = 4 == P`, note `0*4 + 4 = 4 < 12` in flat 1D!) MUST raise FAULT_OOB across all 4 backends!
	insWrapCol := []Value{pArr, dpArr, dv3, df32, IntVal(0), IntVal(4)}
	assertScalaLayFault4Backends(t, plan, nil, insWrapCol, FaultOOB)
}

func TestScalaLayZeroDRAM3DStencilAndGenericMonomorphization(t *testing.T) {
	laySrc := `
package stencil

extension [T: Float, N](u: Buf[T, N]) {
  def step3d(dims: (I32, I32, I32), alpha: T): Buf[T, N] = {
    val xm = u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
    val xp = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
    val ym = u.shift3d(dims, (0, -1, 0), Halo.Zero)
    val yp = u.shift3d(dims, (0, 1, 0), Halo.Zero)
    u.view.zip(xm.zip(xp)).zip(ym.zip(yp)).map { (u_x, yPair) =>
      val (c, (lx, rx)) = u_x
      val (ly, ry) = yPair
      c + alpha * (lx + rx + ly + ry - 4 * c)
    }.toBuf
  }
}

kernel def stepF32[N](u: Buf[F32, N], dims: (I32, I32, I32), alpha: F32): Buf[F32, N] =
  u.step3d(dims, alpha)

kernel def stepF64[N](u: Buf[F64, N], dims: (I32, I32, I32), alpha: F64): Buf[F64, N] =
  u.step3d(dims, alpha)
`
	c, err := ast.ParseScalaLay(laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLay(stencil.lay): %v", err)
	}
	if len(c.Kernels) != 2 {
		t.Fatalf("expected 2 kernels, got %d", len(c.Kernels))
	}

	plan32, err := LowerLayKernel(c, c.Kernels[0])
	if err != nil {
		t.Fatalf("LowerLayKernel(stepF32): %v", err)
	}
	plan64, err := LowerLayKernel(c, c.Kernels[1])
	if err != nil {
		t.Fatalf("LowerLayKernel(stepF64): %v", err)
	}

	// Both monomorphized kernels must fuse all 4 `shift3d` + `zip` + `View.map` + `toBuf` into 1 dispatch and 0 intermediate buffers!
	for _, pl := range []*LayKernelPlan{plan32, plan64} {
		st := ComputeLayStaticKernelStats(pl)
		if st.MaxDispatches != 1 || len(st.IntermediateBuffers) != 0 {
			t.Fatalf("kernel %s expected 1 dispatch and 0 intermediate buffers, got dispatches=%d inter=%v",
				pl.Kernel.Selector, st.MaxDispatches, st.IntermediateBuffers)
		}
	}

	dimsVal, _ := TupleVal([]Value{IntVal(2), IntVal(2), IntVal(2)})
	u32 := make([]Value, 8)
	u64 := make([]Value, 8)
	for i := 0; i < 8; i++ {
		v := 0.25*float64(i) + 0.5
		u32[i] = FloatVal(float32(v))
		u64[i] = Float64Val(v)
	}
	a32, _ := ArrayVal(u32)
	a64, _ := ArrayVal(u64)

	runScalaLay4Backends(t, plan32, nil, [][]Value{{a32, dimsVal, FloatVal(0.125)}}, 1e-6, 1e-6)
	runScalaLay4Backends(t, plan64, nil, [][]Value{{a64, dimsVal, Float64Val(0.125)}}, 1e-11, 1e-11)
}

func TestScalaLayUnzipToBufSingleDispatchSoA(t *testing.T) {
	laySrc := `
package soa

kernel def buildGridSoA[N](offset: F64): (Buf[F64, N], Buf[F32, N], Buf[I32, N]) =
  (0 until N).map { i =>
    val x = (i.toF64 + 0.5) / N.toF64 + offset
    (x * x, (i * 3).toF32 + 0.25f, i * 2 + 1)
  }.unzipToBuf
`
	c, err := ast.ParseScalaLay(laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLay(soa.lay): %v", err)
	}
	plan, err := LowerLayKernel(c, c.Kernels[0])
	if err != nil {
		t.Fatalf("LowerLayKernel(buildGridSoA): %v", err)
	}

	st := ComputeLayStaticKernelStats(plan)
	if st.MaxDispatches != 1 || len(st.IntermediateBuffers) != 0 {
		t.Fatalf("expected unzipToBuf to execute in 1 dispatch with 0 intermediate AoS buffers, got dispatches=%d inter=%v",
			st.MaxDispatches, st.IntermediateBuffers)
	}

	_, dynStats, err := EvalLayKernelWithStatsAndDims(plan, map[string]int{"N": 10}, []Value{Float64Val(0.1)})
	if err != nil {
		t.Fatalf("EvalLayKernelWithStatsAndDims: %v", err)
	}
	if dynStats.Dispatches != 1 {
		t.Fatalf("expected 1 dynamic dispatch, got %d", dynStats.Dispatches)
	}

	outs := runScalaLay4Backends(
		t,
		plan,
		[]map[string]int{{"N": 8}, {"N": 17}},
		[][]Value{{Float64Val(0.125)}, {Float64Val(-0.25)}},
		1e-6,
		1e-6,
	)
	for ci, N := range []int{8, 17} {
		off := 0.125
		if ci == 1 {
			off = -0.25
		}
		b0 := outs[ci].Left.Elems
		b1 := outs[ci].Right.Left.Elems
		b2 := outs[ci].Right.Right.Elems
		if len(b0) != N || len(b1) != N || len(b2) != N {
			t.Fatalf("case %d unexpected lengths %d, %d, %d (want %d)", ci, len(b0), len(b1), len(b2), N)
		}
		for i := 0; i < N; i++ {
			x := (float64(i)+0.5)/float64(N) + off
			if math.Abs(b0[i].AsF64()-x*x) > 1e-12 {
				t.Fatalf("b0[%d] = %.15g, want %.15g", i, b0[i].AsF64(), x*x)
			}
			if math.Abs(b1[i].AsF64()-(float64(i*3)+0.25)) > 1e-6 {
				t.Fatalf("b1[%d] = %.7g, want %.7g", i, b1[i].AsF64(), float64(i*3)+0.25)
			}
			if b2[i].I32 != int32(i*2+1) {
				t.Fatalf("b2[%d] = %d, want %d", i, b2[i].I32, i*2+1)
			}
		}
	}
}

func TestScalaLayContainersEmptyBuffersAndNegativeDimFaults(t *testing.T) {
	laySrc := `
package edge

case class AMRMesh[C, F](cells: Buf[F64, C], faces: Buf[F32, F], dt: F64)

kernel def containerBranch[C, F](mesh: AMRMesh[C, F], takeScaled: Bool): (Buf[F64, C], Buf[F32, F], F64) = {
  val (outC, outF) = if (takeScaled) {
    (mesh.cells.view.map { x => x * 2.0 }.toBuf, mesh.faces.view.map { y => y + 1.0f }.toBuf)
  } else {
    (mesh.cells, mesh.faces)
  }
  val headOrFallback = select(C > 0, outC(0), 42.0)
  (outC, outF, outC.sum + headOrFallback)
}

kernel def emptyAndZeroStages[M, P](
  rows: Buf[F64, M],
  cols: Buf[F64, P],
  dimsM: (I32, I32, I32)
): (Buf[F64, M], Buf[I32, M], Buf[F64, M], F64) = {
  val shifted = rows.shift3d(dimsM, (1, 0, 0), Halo.Periodic)
  val (sq, idx) = (0 until M).zip(shifted).map { (i, x) => (x * x, i) }.unzipToBuf
  val red = rows.reduce2d(cols, 1.5) { (r, c) => r * c }
  (sq, idx, red, shifted.fold(7.0) { (acc, x) => acc + x })
}
`
	c, err := ast.ParseScalaLay(laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLay(edge.lay): %v", err)
	}
	planCont, err := LowerLayKernel(c, c.Kernels[0])
	if err != nil {
		t.Fatalf("LowerLayKernel(containerBranch): %v", err)
	}
	planZero, err := LowerLayKernel(c, c.Kernels[1])
	if err != nil {
		t.Fatalf("LowerLayKernel(emptyAndZeroStages): %v", err)
	}

	// 1. Container + tuple-of-different-dim-buffers `(Buf[F64, C], Buf[F32, F])` across both `C > 0, F > 0` and `C == 0, F == 2`!
	emptyF64, _ := TypedArrayVal(nil, ScalarShape(KindFloat64))
	nonEmptyC, _ := ArrayVal([]Value{Float64Val(3.0), Float64Val(5.0), Float64Val(7.0)})
	faces2, _ := ArrayVal([]Value{FloatVal(1.5), FloatVal(2.5)})
	meshSh := NominalShape("AMRMesh", []string{"C", "F"}, []string{"cells", "faces", "dt"}, []Shape{nonEmptyC.Shape, faces2.Shape, ScalarShape(KindFloat64)})
	meshNonEmpty, _ := ShapeVal(meshSh, []Value{nonEmptyC, faces2, Float64Val(0.1)})
	meshEmptySh := NominalShape("AMRMesh", []string{"C", "F"}, []string{"cells", "faces", "dt"}, []Shape{emptyF64.Shape, faces2.Shape, ScalarShape(KindFloat64)})
	meshEmptyC, _ := ShapeVal(meshEmptySh, []Value{emptyF64, faces2, Float64Val(0.1)})

	contOuts := runScalaLay4Backends(
		t,
		planCont,
		nil,
		[][]Value{
			{meshNonEmpty, BoolVal(true)},
			{meshEmptyC, BoolVal(true)},
		},
		1e-6,
		1e-6,
	)
	// Case 0: C=3 ([6, 10, 14]), sum=30 + outC(0)=6 => 36.0
	if math.Abs(contOuts[0].Right.Right.AsF64()-36.0) > 1e-12 {
		t.Fatalf("container non-empty scalar got %.15g, want 36.0", contOuts[0].Right.Right.AsF64())
	}
	// Case 1: C=0 ([]), sum=0.0 + fallback=42.0 => 42.0 (proving empty-buffer gather inside `select(C > 0, outC(0), 42.0)` never faults or dereferences NULL!)
	if len(contOuts[1].Left.Elems) != 0 || math.Abs(contOuts[1].Right.Right.AsF64()-42.0) > 1e-12 {
		t.Fatalf("container C=0 got len=%d scalar=%.15g, want len=0 scalar=42.0",
			len(contOuts[1].Left.Elems), contOuts[1].Right.Right.AsF64())
	}

	// 2. Uniform `M == 0` and `P == 0` empty-buffer stages across all 4 backends:
	rows3, _ := ArrayVal([]Value{Float64Val(2.0), Float64Val(3.0), Float64Val(4.0)})
	dimsZeroOK, _ := TupleVal([]Value{IntVal(0), IntVal(2), IntVal(2)}) // 0 * 2 * 2 == 0!
	dimsThreeOK, _ := TupleVal([]Value{IntVal(3), IntVal(1), IntVal(1)})

	zeroOuts := runScalaLay4Backends(
		t,
		planZero,
		nil,
		[][]Value{
			{emptyF64, rows3, dimsZeroOK},    // M == 0, P == 3
			{rows3, emptyF64, dimsThreeOK},   // M == 3, P == 0 (reduce2d fills 3 rows with init 1.5!)
			{emptyF64, emptyF64, dimsZeroOK}, // M == 0, P == 0
		},
		1e-12,
		1e-12,
	)
	// Case 0 (M == 0, P == 3): sq=[], idx=[], red=[], fold=7.0
	if len(zeroOuts[0].Left.Elems) != 0 ||
		len(zeroOuts[0].Right.Left.Elems) != 0 ||
		len(zeroOuts[0].Right.Right.Left.Elems) != 0 ||
		zeroOuts[0].Right.Right.Right.AsF64() != 7.0 {
		t.Fatalf("M=0 case unexpected output: %s", zeroOuts[0].String())
	}
	// Case 1 (M == 3, P == 0): red has 3 elements each equal to init=1.5!
	redCase1 := zeroOuts[1].Right.Right.Left.Elems
	if len(redCase1) != 3 || redCase1[0].AsF64() != 1.5 || redCase1[1].AsF64() != 1.5 || redCase1[2].AsF64() != 1.5 {
		t.Fatalf("M=3, P=0 reduce2d expected [1.5, 1.5, 1.5], got %v", redCase1)
	}

	// 3. Invalid `shift3d` dims `(2, 2, 2)` when `M == 0` (`8 != 0`) MUST raise FAULT_OOB across all 4 backends!
	dimsBadAtZero, _ := TupleVal([]Value{IntVal(2), IntVal(2), IntVal(2)})
	assertScalaLayFault4Backends(t, planZero, nil, []Value{emptyF64, rows3, dimsBadAtZero}, FaultOOB)

	// 4. Negative runtime dimension `N < 0` at the compiled C99 / c-emu / Metal ABI boundary MUST raise FAULT_OOB across all 4 backends!
	soaSrc := `
package negabi
kernel def iotaOut[N](scale: F64): Buf[F64, N] =
  (0 until N).map { i => i.toF64 * scale }.toBuf
`
	cNeg, err := ast.ParseScalaLay(soaSrc)
	if err != nil {
		t.Fatal(err)
	}
	planNeg, err := LowerLayKernel(cNeg, cNeg.Kernels[0])
	if err != nil {
		t.Fatal(err)
	}
	assertScalaLayFault4Backends(t, planNeg, map[string]int{"N": -5}, []Value{Float64Val(1.0)}, FaultOOB)
}

func TestScalaLayMultiPackageImportsAndGenericStructMonomorphization(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "laminate.toml"), []byte("[project]\nname = \"test\"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	geomDir := filepath.Join(ws, "geom")
	appDir := filepath.Join(ws, "app")
	if err := os.MkdirAll(geomDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(appDir, 0755); err != nil {
		t.Fatal(err)
	}

	geomLam := `
package geom
val Half = 0.5
def quadWeight(x) = x * x + Half
`
	geomLay := `
package geom

val Offset64: F64 = 1.25

case class Sample[T: Float](pos: T, weight: T) {
  def +(o: Sample[T]): Sample[T] = Sample(pos + o.pos, weight + o.weight)
  def score: T = quadWeight(pos) * weight
}

def integrateSamples[T: Float, N](xs: Buf[T, N]): T =
  xs.view.map { x => Sample(x, 2 * x).score }.sum
`
	appLay := `
package app

import geom.{Sample, Offset64, integrateSamples as integrate}

kernel def evalBoth[N](xs32: Buf[F32, N], xs64: Buf[F64, N]): (F32, F64) = {
  val s32 = integrate(xs32) + Sample(1.0f, 0.5f).score
  val s64 = integrate(xs64) + Offset64
  (s32, s64)
}
`
	if err := os.WriteFile(filepath.Join(geomDir, "geom.lam"), []byte(geomLam), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(geomDir, "geom.lay"), []byte(geomLay), 0644); err != nil {
		t.Fatal(err)
	}
	entryPath := filepath.Join(appDir, "app.lay")
	if err := os.WriteFile(entryPath, []byte(appLay), 0644); err != nil {
		t.Fatal(err)
	}

	c, err := ast.LoadScalaLayFile(entryPath)
	if err != nil {
		t.Fatalf("LoadScalaLayFile(app.lay): %v", err)
	}
	t.Logf("HasMetalDevice=%v compiled package=%s symbol=%s",
		HasMetalDevice(), c.Package, defaultLayKernelSymbol(c, c.Kernels[0]))

	plan, err := LowerLayKernel(c, c.Kernels[0])
	if err != nil {
		t.Fatalf("LowerLayKernel(evalBoth): %v", err)
	}

	v32 := []Value{FloatVal(0.5), FloatVal(1.0), FloatVal(1.5), FloatVal(2.0)}
	v64 := []Value{Float64Val(0.5), Float64Val(1.0), Float64Val(1.5), Float64Val(2.0)}
	a32, _ := ArrayVal(v32)
	a64, _ := ArrayVal(v64)

	outs := runScalaLay4Backends(t, plan, nil, [][]Value{{a32, a64}}, 1e-5, 1e-5)
	// quadWeight(x) * (2*x) for x in [0.5, 1.0, 1.5, 2.0]:
	// 0.5: (0.25+0.5)*1 = 0.75
	// 1.0: (1+0.5)*2 = 3.0
	// 1.5: (2.25+0.5)*3 = 8.25
	// 2.0: (4+0.5)*4 = 18.0 -> sum = 30.0
	// s32 = 30.0 + (1.0+0.5)*0.5 = 30.75; s64 = 30.0 + 1.25 = 31.25
	if math.Abs(outs[0].Left.AsF64()-30.75) > 1e-5 {
		t.Fatalf("s32 got %.7g, want 30.75", outs[0].Left.AsF64())
	}
	if math.Abs(outs[0].Right.AsF64()-31.25) > 1e-12 {
		t.Fatalf("s64 got %.15g, want 31.25", outs[0].Right.AsF64())
	}
}

func TestPR11SecondReviewRegressions(t *testing.T) {
	ws := t.TempDir()
	if err := os.WriteFile(filepath.Join(ws, "laminate.toml"), []byte("[project]\nname = \"pr11rev\"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	pkgDir := filepath.Join(ws, "s1")
	if err := os.MkdirAll(pkgDir, 0755); err != nil {
		t.Fatal(err)
	}

	lamSrc := `
package s1

val Tenth = 0.1
val Tab = Arr(0.1, 0.2, 0.3)
def pt(i) = if (i > 0) Tenth else Tab(i)
def fCast(x) = (x * 0.1).toF64

case class Vec2(x, y) {
  def norm = (x * x + y * y).sqrt
}
def ff(v) = v.norm
`
	laySrc := `
package s1

case class Container[N](pts: Buf[F64, N])
extension [N](m: Container[N]) {
  def norm: F64 = m.pts.view.sum
}

case class Holder(v: Arr[F64, 3], y: I32)

kernel def k1(a: F64): F64 = (a * Tab(2) - 0.3) * 1000000000.0

kernel def k3[N](v: Buf[F64, N], i: I32): Buf[F64, N] =
  v.view.map { x => (x * pt(i) - 0.1) * 1000000000.0 }.toBuf

kernel def kCast(a: F32): F64 = fCast(a)

kernel def kStrat[N](m: Container[N]): F64 =
  m.norm + m.pts.view.map { x => ff(Vec2(x, 0.0)) }.sum

kernel def kUnzipBig[N](xs: Buf[F32, N], t: Arr[F32, 1100]): (Buf[F32, N], Buf[F32, N]) =
  xs.view.map { x => (x + t(1099), x) }.unzipToBuf

kernel def kMappedSize[N](xs: Buf[I32, N]): I32 =
  xs.view.map { x => 10 / x }.size

kernel def kArrFieldIdx(s: Holder): F64 =
  s.v(1) + s.y.toF64
`
	if err := os.WriteFile(filepath.Join(pkgDir, "s1.lam"), []byte(lamSrc), 0644); err != nil {
		t.Fatal(err)
	}
	layPath := filepath.Join(pkgDir, "s1.lay")
	if err := os.WriteFile(layPath, []byte(laySrc), 0644); err != nil {
		t.Fatal(err)
	}

	c, err := ast.LoadScalaLayFile(layPath)
	if err != nil {
		t.Fatalf("LoadScalaLayFile: %v", err)
	}
	km := c.KernelMap()

	// 1. F64 uses of `.lam` constants must NOT round to F32 on c-emu or Metal (`1e9`-amplified error == 0).
	t.Run("lam_constants_true_f64_precision", func(t *testing.T) {
		planK1, err := LowerLayKernel(c, km["k1"])
		if err != nil {
			t.Fatalf("LowerLayKernel(k1): %v", err)
		}
		outsK1 := runScalaLay4Backends(t, planK1, nil, [][]Value{{Float64Val(1.0)}}, 1e-4, 1e-4)
		if math.Abs(outsK1[0].AsF64()) > 1e-4 {
			t.Fatalf("k1(1.0) rounded Tab(2) to F32: got %.15g, want 0", outsK1[0].AsF64())
		}

		planK3, err := LowerLayKernel(c, km["k3"])
		if err != nil {
			t.Fatalf("LowerLayKernel(k3): %v", err)
		}
		v1, _ := ArrayVal([]Value{Float64Val(1.0)})
		outsK3 := runScalaLay4Backends(t, planK3, nil, [][]Value{
			{v1, IntVal(1)},
			{v1, IntVal(0)},
		}, 1e-4, 1e-4)
		if math.Abs(outsK3[0].Elems[0].AsF64()) > 1e-4 {
			t.Fatalf("k3([1.0], 1) rounded Tenth to F32: got %.15g, want 0", outsK3[0].Elems[0].AsF64())
		}
		if math.Abs(outsK3[1].Elems[0].AsF64()) > 1e-4 {
			t.Fatalf("k3([1.0], 0) rounded Tab(0) to F32: got %.15g, want 0", outsK3[1].Elems[0].AsF64())
		}
	})

	// 2. `def f(x) = (x * 0.1).toF64` called with `a: F32`.
	t.Run("lam_f32_to_f64_cast_helper", func(t *testing.T) {
		plan, err := LowerLayKernel(c, km["kCast"])
		if err != nil {
			t.Fatalf("LowerLayKernel(kCast): %v", err)
		}
		outs := runScalaLay4Backends(t, plan, nil, [][]Value{{FloatVal(2.0)}}, 1e-6, 1e-6)
		want := float64(float32(2.0) * float32(0.1))
		if math.Abs(outs[0].AsF64()-want) > 1e-7 {
			t.Fatalf("kCast(2.0f) = %.15g, want %.15g", outs[0].AsF64(), want)
		}
	})

	// 3. Stage extension `Container.norm` must not block per-thread `Vec2.norm`.
	t.Run("stage_extension_receiver_scoped_stratification", func(t *testing.T) {
		plan, err := LowerLayKernel(c, km["kStrat"])
		if err != nil {
			t.Fatalf("LowerLayKernel(kStrat): %v", err)
		}
		pts, _ := ArrayVal([]Value{Float64Val(3.0), Float64Val(4.0)})
		cont, err := ShapeVal(NominalShape("Container", []string{"2"}, []string{"pts"}, []Shape{pts.Shape}), []Value{pts})
		if err != nil {
			t.Fatal(err)
		}
		outs := runScalaLay4Backends(t, plan, nil, [][]Value{{cont}}, 1e-12, 1e-12)
		if math.Abs(outs[0].AsF64()-14.0) > 1e-12 {
			t.Fatalf("kStrat = %.15g, want 14.0", outs[0].AsF64())
		}
	})

	// 4. `unzipToBuf` with >4 KB captured `Arr[F32, 1100]`.
	t.Run("unzip_to_buf_large_capture_over_4kb", func(t *testing.T) {
		plan, err := LowerLayKernel(c, km["kUnzipBig"])
		if err != nil {
			t.Fatalf("LowerLayKernel(kUnzipBig): %v", err)
		}
		xs, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(2.0)})
		tElems := make([]Value, 1100)
		for i := range tElems {
			tElems[i] = FloatVal(float32(i))
		}
		tArr, _ := ArrayVal(tElems)
		outs := runScalaLay4Backends(t, plan, nil, [][]Value{{xs, tArr}}, 1e-5, 1e-5)
		if math.Abs(outs[0].Left.Elems[0].AsF64()-1100.0) > 1e-5 || math.Abs(outs[0].Right.Elems[1].AsF64()-2.0) > 1e-5 {
			t.Fatalf("kUnzipBig unexpected output: %s", outs[0].String())
		}
	})

	// 5. `.size` on `LayViewMap` must not evaluate mapped elements or fault on C / Metal.
	t.Run("mapped_view_size_no_element_eval", func(t *testing.T) {
		plan, err := LowerLayKernel(c, km["kMappedSize"])
		if err != nil {
			t.Fatalf("LowerLayKernel(kMappedSize): %v", err)
		}
		xs, _ := ArrayVal([]Value{IntVal(1), IntVal(0), IntVal(2)})
		outs := runScalaLay4Backends(t, plan, nil, [][]Value{{xs}}, 0, 0)
		if outs[0].I32 != 3 {
			t.Fatalf("kMappedSize([1,0,2]) = %d, want 3", outs[0].I32)
		}
	})

	// 6. Direct `Arr`-field indexing `s.v(1)`.
	t.Run("direct_arr_field_indexing", func(t *testing.T) {
		plan, err := LowerLayKernel(c, km["kArrFieldIdx"])
		if err != nil {
			t.Fatalf("LowerLayKernel(kArrFieldIdx): %v", err)
		}
		arr3, _ := ArrayVal([]Value{Float64Val(10.0), Float64Val(25.5), Float64Val(30.0)})
		hSh := NominalShape("Holder", nil, []string{"v", "y"}, []Shape{arr3.Shape, ScalarShape(KindInt)})
		holder, err := ShapeVal(hSh, []Value{arr3, IntVal(4)})
		if err != nil {
			t.Fatal(err)
		}
		outs := runScalaLay4Backends(t, plan, nil, [][]Value{{holder}}, 1e-12, 1e-12)
		if math.Abs(outs[0].AsF64()-29.5) > 1e-12 {
			t.Fatalf("kArrFieldIdx = %.15g, want 29.5", outs[0].AsF64())
		}
	})

	// 7. Self-applied block `sapp { g => g(g) }` must return a normal error rather than overflowing stack.
	t.Run("self_applied_block_depth_guard", func(t *testing.T) {
		badDir := filepath.Join(ws, "badomega")
		if err := os.MkdirAll(badDir, 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(badDir, "b.lam"), []byte("package badomega\ndef sapp(f) = f(f)\ndef omega(x) = sapp { g => g(g) } + x\n"), 0644); err != nil {
			t.Fatal(err)
		}
		badLay := filepath.Join(badDir, "b.lay")
		if err := os.WriteFile(badLay, []byte("package badomega\nkernel def k(x: F64): F64 = omega(x)\n"), 0644); err != nil {
			t.Fatal(err)
		}
		if _, err := ast.LoadScalaLayFile(badLay); err == nil {
			t.Fatalf("expected error on self-applied closure sapp { g => g(g) }, got nil")
		}
	})
}
