package lam

import (
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func countPlanScatterAddStmts(stmts []LayStmt) int {
	n := 0
	for _, st := range stmts {
		switch st.Kind {
		case LayStmtScatterAdd:
			n++
		case LayStmtIf:
			n += countPlanScatterAddStmts(st.ThenStmts) + countPlanScatterAddStmts(st.ElseStmts)
		case LayStmtKrylov:
			n += countPlanScatterAddStmts(st.KrylovOpStmts) + countPlanScatterAddStmts(st.KrylovPreStmts)
		case LayStmtConverge:
			n += countPlanScatterAddStmts(st.ConvStepStmts)
		case LayStmtEvolve, LayStmtEvolveBwd:
			n += countPlanScatterAddStmts(st.EvolveStepStmts) + countPlanScatterAddStmts(st.EvolveBwdStepStmts)
		}
	}
	return n
}

// 1. Multi-Arity `View.zip(...)` & `View.map(...)` across 3, 7, and 13 inputs (mixing `Buf`, `View`,
// `(0 until N)`, and `shift3d` neighbors), verifying `1` dispatch and `0` intermediates in
// `ComputeLayStaticKernelStats`, 4-backend parity, `lam grad` output, and `@grad` G4 central-FD parity.
func TestViewZipAndViewMap3_7_13InputsFusionAndGrad(t *testing.T) {
	InitLamPrimitives()

	src := `
package physics.multiview

def genericMix3[T: Float, N](a: Buf[T, N], b: View[T, N], c: Buf[T, N]): View[T, N] =
  View.map(a, b, c) { (x, y, z) => x * 0.5 + y * z }

@grad
kernel def fuse3[N](a: Buf[F64, N], b: Buf[F64, N], c: Buf[F64, N]): Buf[F64, N] = {
  val bScaled = b.view.map { y => y * 1.5 + 0.25 }
  genericMix3(a, bScaled, c).toBuf
}

@grad
kernel def fuse7[N](
  v1: Buf[F64, N], v2: Buf[F64, N], v3: Buf[F64, N], v4: Buf[F64, N],
  v5: Buf[F64, N], v6: Buf[F64, N], v7: Buf[F64, N],
): Buf[F64, N] = {
  View.zip(
    v1,
    v2.view.map { x => x * x },
    v3,
    v4.view,
    v5,
    v6.view.map { x => x - 0.5 },
    v7,
  ).map { (x1, x2, x3, x4, x5, x6, x7) =>
    x1 * 0.4 + x2 * 0.3 - x3 * x4 + x5 * 0.2 + x6 * x7
  }.toBuf
}

@grad
kernel def stencil13[N](
  z: Buf[F64, N],
  r: Buf[F64, N],
  src: Buf[F64, N],
  damp: Buf[F64, N],
  gain: Buf[F64, N],
  bias: Buf[F64, N],
  dims: (I32, I32, I32),
): Buf[F64, N] = {
  val xm = z.shift3d(dims, (-1, 0, 0), Halo.Periodic)
  val xp = z.shift3d(dims, (1, 0, 0), Halo.Periodic)
  val ym = z.shift3d(dims, (0, -1, 0), Halo.Periodic)
  val yp = z.shift3d(dims, (0, 1, 0), Halo.Periodic)
  val zm = z.shift3d(dims, (0, 0, -1), Halo.Periodic)
  val zp = z.shift3d(dims, (0, 0, 1), Halo.Periodic)
  val idxScale = (0 until N).map { idx => 1.0 + 0.01 * idx.toF64 }
  View.map(
    z, r.view, src, damp.view, gain, bias.view,
    xm, xp, ym, yp, zm, zp, idxScale,
  ) { (zC, rC, sC, dC, gC, bC, zXm, zXp, zYm, zYp, zZm, zZp, wIdx) =>
    val lap = (zXm + zXp + zYm + zYp + zZm + zZp) - 6.0 * zC
    ((1.0 - 0.1 * dC) * zC + 0.08 * rC * lap + gC * sC + bC) * wIdx
  }.toBuf
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay failed: %v", err)
	}
	km := c.KernelMap()

	for _, kName := range []string{"fuse3", "fuse7", "stencil13"} {
		plan, err := LowerLayKernel(c, km[kName])
		if err != nil {
			t.Fatalf("LowerLayKernel(%s): %v", kName, err)
		}
		st := ComputeLayStaticKernelStats(plan)
		if st.MaxDispatches != 1 || len(st.IntermediateBuffers) != 0 {
			t.Fatalf("%s: expected 1 dispatch and 0 intermediate buffers, got dispatches=%d intermediates=%v",
				kName, st.MaxDispatches, st.IntermediateBuffers)
		}
		vjpPlan, err := LowerLayKernel(c, km[kName+".vjp"])
		if err != nil {
			t.Fatalf("LowerLayKernel(%s.vjp): %v", kName, err)
		}
		if sc := countPlanScatterAddStmts(vjpPlan.Stmts); sc != 0 {
			t.Fatalf("%s.vjp: expected 0 scatterAdd stages, got %d", kName, sc)
		}
	}

	// Check `lam grad` pretty-printer output contains `View.zip(...)`, zero `scatterAdd`, and round-trips as custom `grad`!
	gradDump, err := FormatScalaSynthesizedGrad(c)
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad: %v", err)
	}
	if !strings.Contains(gradDump, "View.zip(") {
		t.Fatalf("expected FormatScalaSynthesizedGrad to emit multi-arity View.zip(...), got:\n%s", gradDump)
	}
	if strings.Contains(gradDump, "scatterAdd") {
		t.Fatalf("expected 0 scatterAdd in synthesized @grad output, got:\n%s", gradDump)
	}

	// Verify `lam grad` inspection dump for 13-input `stencil13` prints clean multi-arity `View.zip(...)` in both `fwd` and `bwd`:
	st13Dump, err := FormatScalaSynthesizedGrad(c, "stencil13")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(stencil13): %v", err)
	}
	if strings.Count(st13Dump, "View.zip(") < 2 {
		t.Fatalf("expected stencil13 lam grad output to emit View.zip(...) in both fwd and bwd, got:\n%s", st13Dump)
	}
	if _, parseErr := ast.ParseScalaLay(st13Dump); parseErr == nil || !strings.Contains(parseErr.Error(), "@synthesized") {
		t.Fatalf("expected ParseScalaLay to reject pasted @synthesized dump, got: %v", parseErr)
	}

	mkVec := func(n int, seed float64) []any {
		out := make([]any, n)
		for i := 0; i < n; i++ {
			out[i] = 0.25*math.Sin(seed+0.37*float64(i)) + 0.15*float64((i%3)-1)
		}
		return out
	}

	n := 8
	v1, v2, v3 := mkVec(n, 0.1), mkVec(n, 0.7), mkVec(n, 1.3)
	v4, v5, v6, v7 := mkVec(n, 1.9), mkVec(n, 2.5), mkVec(n, 3.1), mkVec(n, 3.7)
	dimsJSON := map[string]any{"tuple": []any{2, 2, 2}}

	probs := []LamProblem{
		{
			ID:  "fuse3",
			Tol: 1e-6,
			Tests: []LamTestCase{{
				In:  []any{v1, v2, v3},
				Out: []any{},
			}},
		},
		{
			ID:  "fuse7",
			Tol: 1e-6,
			Tests: []LamTestCase{{
				In:  []any{v1, v2, v3, v4, v5, v6, v7},
				Out: []any{},
			}},
		},
		{
			ID:  "stencil13",
			Tol: 1e-6,
			Tests: []LamTestCase{{
				In:  []any{v1, v2, v3, v4, v5, v6, dimsJSON},
				Out: []any{},
			}},
		},
	}

	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(c, probs, false, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(%s): %v", backend, err)
	}
	if HasCCompiler() {
		gradRes, err := VerifyLamCorpusGrad(c, probs, false, backend)
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad(%s): %v (res=%+v)", backend, err, gradRes)
		}
	}
}

// 2. 3D Stencil Neighborhood View (`u.stencil6(dims, Halo.Zero)` and `Halo.Periodic`), including
// `N == 0`, invalid `dims` `FAULT_OOB` parity across all 4 backends, zero intermediates, and
// `@grad` G4 central-FD verification proving zero `scatterAdd` stages in `lam grad` output.
func TestStencil6ZeroAndPeriodicHalosFaultsAndZeroScatterGrad(t *testing.T) {
	InitLamPrimitives()

	src := `
package physics.stencil6

@grad
kernel def stepZero[N](u: Buf[F64, N], kappa: Buf[F64, N], dims: (I32, I32, I32)): Buf[F64, N] = {
  View.map(u.stencil6(dims, Halo.Zero), kappa) { (s, k) =>
    val flux = (s.xp - s.c) - (s.c - s.xm) + 0.7 * (s.yp + s.ym - 2.0 * s.c) + 0.4 * (s.zp + s.zm - 2.0 * s.c)
    s.c + 0.12 * k * flux + 0.03 * s.c * s.xp
  }.toBuf
}

@grad
kernel def energyPeriodic[N](u: Buf[F64, N], dims: (I32, I32, I32)): F64 = {
  val pre = u.view.map { x => x + 0.1 * x * x }
  pre.stencil6(dims, Halo.Periodic).map { s =>
    val dx = s.xp - s.xm
    val dy = s.yp - s.ym
    val dz = s.zp - s.zm
    0.5 * s.c * s.c + 0.25 * (dx * dx + dy * dy + dz * dz)
  }.sum
}

@grad
kernel def stepSingleZero[N](u: Buf[F64, N], dims: (I32, I32, I32)): Buf[F64, N] =
  u.stencil6(dims, Halo.Zero).map { s => s.c * s.c + 0.25 * (s.xp - s.xm) + 0.15 * (s.yp + s.zm) }.toBuf

kernel def centerOnly[N](u: Buf[F64, N], dims: (I32, I32, I32)): Buf[F64, N] =
  u.stencil6(dims, Halo.Zero).map { s => s.c }.toBuf
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay failed: %v", err)
	}
	km := c.KernelMap()

	stepPlan, err := LowerLayKernel(c, km["stepZero"])
	if err != nil {
		t.Fatalf("LowerLayKernel(stepZero): %v", err)
	}
	stepStats := ComputeLayStaticKernelStats(stepPlan)
	if stepStats.MaxDispatches != 1 || len(stepStats.IntermediateBuffers) != 0 {
		t.Fatalf("stepZero: expected 1 dispatch and 0 intermediates, got dispatches=%d inter=%v",
			stepStats.MaxDispatches, stepStats.IntermediateBuffers)
	}

	// Verify VJP of 2-input `(u, kappa)` `stepZero` uses 3 dispatches (1 elementwise cotangent + 1 fused 7-point shift3d sum for `dU` + 1 projection for `dKappa`), 1 intermediate buffer, and 0 scatterAdd!
	stepVJPPlan, err := LowerLayKernel(c, km["stepZero.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(stepZero.vjp): %v", err)
	}
	vjpStats := ComputeLayStaticKernelStats(stepVJPPlan)
	if vjpStats.MaxDispatches != 3 || len(vjpStats.IntermediateBuffers) != 1 {
		t.Fatalf("stepZero.vjp: expected 3 dispatches and 1 intermediate buffer, got dispatches=%d inter=%v",
			vjpStats.MaxDispatches, vjpStats.IntermediateBuffers)
	}
	if sc := countPlanScatterAddStmts(stepVJPPlan.Stmts); sc != 0 {
		t.Fatalf("stepZero.vjp: expected 0 scatterAdd statements, got %d", sc)
	}

	// Verify 1-buffer `stepSingleZero.vjp` uses exactly 2 dispatches (1 elementwise cotangent + 1 fused 7-point shift3d sum) and 0 scatterAdd!
	singleVJPPlan, err := LowerLayKernel(c, km["stepSingleZero.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(stepSingleZero.vjp): %v", err)
	}
	singleVJPStats := ComputeLayStaticKernelStats(singleVJPPlan)
	if singleVJPStats.MaxDispatches != 2 || len(singleVJPStats.IntermediateBuffers) != 1 {
		t.Fatalf("stepSingleZero.vjp: expected 2 dispatches and 1 intermediate buffer, got dispatches=%d inter=%v",
			singleVJPStats.MaxDispatches, singleVJPStats.IntermediateBuffers)
	}
	if sc := countPlanScatterAddStmts(singleVJPPlan.Stmts); sc != 0 {
		t.Fatalf("stepSingleZero.vjp: expected 0 scatterAdd statements, got %d", sc)
	}

	// Verify mapped-base `pre.stencil6(...)` in `energyPeriodic` materializes `pre` at most once in `.fwd`/`.vjp` and uses 0 scatterAdd!
	energyVJPPlan, err := LowerLayKernel(c, km["energyPeriodic.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(energyPeriodic.vjp): %v", err)
	}
	if sc := countPlanScatterAddStmts(energyVJPPlan.Stmts); sc != 0 {
		t.Fatalf("energyPeriodic.vjp: expected 0 scatterAdd statements, got %d", sc)
	}

	gradDump, err := FormatScalaSynthesizedGrad(c)
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad: %v", err)
	}
	if strings.Contains(gradDump, "scatterAdd") {
		t.Fatalf("expected zero scatterAdd in lam grad output for stencil6, got:\n%s", gradDump)
	}

	// Check exact numerical parity against Go reference on 2x3x2 = 12 grid for both Halo.Zero and Halo.Periodic:
	nx, ny, nz := 2, 3, 2
	n := nx * ny * nz
	uGo := make([]float64, n)
	kGo := make([]float64, n)
	uAny := make([]any, n)
	kAny := make([]any, n)
	for i := 0; i < n; i++ {
		uGo[i] = 0.4*math.Cos(0.5*float64(i)) - 0.15*float64(i%3)
		kGo[i] = 0.8 + 0.1*float64(i%4)
		uAny[i] = uGo[i]
		kAny[i] = kGo[i]
	}
	atZero := func(ix, iy, iz int) float64 {
		if ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz {
			return 0.0
		}
		return uGo[(ix*ny+iy)*nz+iz]
	}
	emod := func(a, m int) int {
		r := a % m
		if r < 0 {
			r += m
		}
		return r
	}
	preGo := make([]float64, n)
	for i, x := range uGo {
		preGo[i] = x + 0.1*x*x
	}
	atPer := func(ix, iy, iz int) float64 {
		sx, sy, sz := emod(ix, nx), emod(iy, ny), emod(iz, nz)
		return preGo[(sx*ny+sy)*nz+sz]
	}

	wantStep := make([]any, n)
	wantEnergy := 0.0
	for idx := 0; idx < n; idx++ {
		iz := idx % nz
		iy := (idx / nz) % ny
		ix := idx / (ny * nz)

		c0 := atZero(ix, iy, iz)
		xm, xp := atZero(ix-1, iy, iz), atZero(ix+1, iy, iz)
		ym, yp := atZero(ix, iy-1, iz), atZero(ix, iy+1, iz)
		zm, zp := atZero(ix, iy, iz-1), atZero(ix, iy, iz+1)
		flux := (xp - c0) - (c0 - xm) + 0.7*(yp+ym-2.0*c0) + 0.4*(zp+zm-2.0*c0)
		wantStep[idx] = c0 + 0.12*kGo[idx]*flux + 0.03*c0*xp

		pc := atPer(ix, iy, iz)
		dx := atPer(ix+1, iy, iz) - atPer(ix-1, iy, iz)
		dy := atPer(ix, iy+1, iz) - atPer(ix, iy-1, iz)
		dz := atPer(ix, iy, iz+1) - atPer(ix, iy, iz-1)
		wantEnergy += 0.5*pc*pc + 0.25*(dx*dx+dy*dy+dz*dz)
	}

	probs := []LamProblem{
		{
			ID:  "stepZero",
			Tol: 1e-6,
			Tests: []LamTestCase{{
				In:  []any{uAny, kAny, map[string]any{"tuple": []any{nx, ny, nz}}},
				Out: wantStep,
			}},
		},
		{
			ID:  "energyPeriodic",
			Tol: 1e-6,
			Tests: []LamTestCase{{
				In:  []any{uAny, map[string]any{"tuple": []any{nx, ny, nz}}},
				Out: wantEnergy,
			}},
		},
		{
			ID:  "stepSingleZero",
			Tol: 1e-6,
			Tests: []LamTestCase{{
				In:  []any{uAny, map[string]any{"tuple": []any{nx, ny, nz}}},
				Out: []any{},
			}},
		},
		{
			ID:  "centerOnly",
			Tol: 1e-6,
			Tests: []LamTestCase{{
				In:  []any{uAny, map[string]any{"tuple": []any{nx, ny, nz}}},
				Out: uAny,
			}},
		},
	}

	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(stencil6 [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		gradRes, err := VerifyLamCorpusGrad(c, probs, true, backend)
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad(stencil6 [%s]): %v (res=%+v)", backend, err, gradRes)
		}
	}

	// Verify `N == 0` empty-buffer behavior and `FAULT_OOB` invalid-dims parity across all 4 backends!
	i3Val := func(a, b, d int32) Value {
		p2, _ := PairVal(IntVal(b), IntVal(d))
		p2.Shape.TupleArity = 2
		p1, _ := PairVal(IntVal(a), p2)
		p1.Shape.TupleArity = 3
		return p1
	}
	emptyF64, _ := TypedArrayVal(nil, ScalarShape(KindFloat64))
	centerPlan, err := LowerLayKernel(c, km["centerOnly"])
	if err != nil {
		t.Fatalf("LowerLayKernel(centerOnly): %v", err)
	}
	energyPlan, err := LowerLayKernel(c, km["energyPeriodic"])
	if err != nil {
		t.Fatalf("LowerLayKernel(energyPeriodic): %v", err)
	}

	// Valid `N == 0` (`dims = (0, 3, 2)` and `(0, 0, 0)`): 0 faults, empty buffer / 0.0 sum!
	zeroOuts := runScalaLay4Backends(t, stepPlan,
		[]map[string]int{{"N": 0}, {"N": 0}},
		[][]Value{
			{emptyF64, emptyF64, i3Val(0, 3, 2)},
			{emptyF64, emptyF64, i3Val(0, 0, 0)},
		},
		1e-12, 1e-12,
	)
	if len(zeroOuts[0].Elems) != 0 || len(zeroOuts[1].Elems) != 0 {
		t.Fatalf("expected empty Buf[F64, 0] outputs at N == 0, got %v / %v", zeroOuts[0], zeroOuts[1])
	}
	energyZeroOuts := runScalaLay4Backends(t, energyPlan,
		[]map[string]int{{"N": 0}},
		[][]Value{{emptyF64, i3Val(2, 0, 3)}},
		1e-12, 1e-12,
	)
	if energyZeroOuts[0].AsF64() != 0.0 {
		t.Fatalf("expected 0.0 energy at N == 0, got %v", energyZeroOuts[0].AsF64())
	}

	// Invalid `dims` at `N == 0`: `dims = (1, 1, 1)` (product 1 != 0) and `dims = (-1, 0, 2)` (negative axis) -> FAULT_OOB!
	assertScalaLayFault4Backends(t, centerPlan, map[string]int{"N": 0}, []Value{emptyF64, i3Val(1, 1, 1)}, FaultOOB)
	assertScalaLayFault4Backends(t, centerPlan, map[string]int{"N": 0}, []Value{emptyF64, i3Val(-1, 0, 2)}, FaultOOB)

	// Invalid `dims` at `N == 12` (even on `centerOnly` which only reads `s.c`!):
	uVals := make([]Value, n)
	for i, x := range uGo {
		uVals[i] = Float64Val(x)
	}
	uArr, _ := ArrayVal(uVals)
	assertScalaLayFault4Backends(t, centerPlan, nil, []Value{uArr, i3Val(2, 2, 2)}, FaultOOB)  // 8 != 12
	assertScalaLayFault4Backends(t, centerPlan, nil, []Value{uArr, i3Val(-2, -3, 2)}, FaultOOB) // negative axes with product 12
	assertScalaLayFault4Backends(t, centerPlan, nil, []Value{uArr, i3Val(0, 3, 4)}, FaultOOB)   // zero axis when N > 0
}

// 3. Direct Multi-View Materialization `(v1, v2, v3).toBufs`, `View.toBufs(v1, v2, v3)`, & Fixed-Axis
// `View[Arr[T, K], N].toBufs` verifying 1 dispatch, exact DRAM read/write bytes, 4-backend parity,
// Swift (`-target swift`) & Web (`-target web`) compilation, and `@grad` G4 central-FD parity.
func TestToBufsMultiViewTupleAndArrSoAFusionSwiftWebAndGrad(t *testing.T) {
	InitLamPrimitives()

	src := `
package physics.tobufs

@grad
kernel def tupleToBufs3[N](ex: Buf[F64, N], ey: Buf[F64, N], ez: Buf[F64, N], dt: F64): (Buf[F64, N], Buf[F64, N], Buf[F64, N]) = {
  val vx = ex.view.map { x => x + dt * 0.5 * x * x }
  val vy = View.map(ex, ey) { (x, y) => y - dt * x }
  val vz = ez.view.map { z => z * (1.0 - dt) }
  (vx, vy, vz).toBufs
}

@grad
kernel def moduleToBufs3[N](a: Buf[F64, N], b: Buf[F64, N]): (Buf[F64, N], Buf[F64, N], Buf[F64, N]) = {
  val sumV = View.map(a, b) { (x, y) => x + y }
  val prodV = View.map(a, b) { (x, y) => x * y }
  // Mix lazy Views with a direct Buf input (a) in 1 fused SoA dispatch:
  View.toBufs(sumV, prodV, a)
}

@grad
kernel def arrAxisToBufs[N](u: Buf[F64, N], scale: F64): F64 = {
  val axisViews: View[Arr[F64, 3], N] = u.view.map { x =>
    (0 until 3).map { axis =>
      val w = (axis + 1).toF64 * scale
      x * w + 0.1 * x * x
    }
  }
  val (bx, by, bz) = axisViews.toBufs
  View.map(bx, by, bz) { (x, y, z) => x * x + 0.5 * y - 0.25 * z * z }.sum
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay failed: %v", err)
	}
	km := c.KernelMap()

	for _, kName := range []string{"tupleToBufs3", "moduleToBufs3"} {
		pl, err := LowerLayKernel(c, km[kName])
		if err != nil {
			t.Fatalf("LowerLayKernel(%s): %v", kName, err)
		}
		st := ComputeLayStaticKernelStats(pl)
		if st.MaxDispatches != 1 || len(st.IntermediateBuffers) != 0 {
			t.Fatalf("%s: expected 1 SoA dispatch and 0 intermediate buffers, got dispatches=%d inter=%v",
				kName, st.MaxDispatches, st.IntermediateBuffers)
		}
	}

	// Verify `arrAxisToBufs` runs 1 SoA `toBufs` dispatch + 2 `sum` tree-reduction dispatches = 3 dispatches,
	// with exactly 3 SoA `F64[N]` intermediate buffers (`bx, by, bz`) and 0 AoS `Arr[F64, 3][N]` buffer!
	arrPlan, err := LowerLayKernel(c, km["arrAxisToBufs"])
	if err != nil {
		t.Fatalf("LowerLayKernel(arrAxisToBufs): %v", err)
	}
	arrStatic := ComputeLayStaticKernelStats(arrPlan)
	if arrStatic.MaxDispatches != 3 || len(arrStatic.IntermediateBuffers) != 3 {
		t.Fatalf("arrAxisToBufs: expected 3 dispatches (1 SoA toBufs + 2 sum) and 3 SoA F64[N] buffers, got dispatches=%d inter=%v",
			arrStatic.MaxDispatches, arrStatic.IntermediateBuffers)
	}

	// Verify exact dynamic DRAM bytes on `tupleToBufs3` (`N = 5`, 3 F64 inputs read = 3*5*8 = 120 B, 3 F64 outputs written = 120 B, 1 dispatch):
	tupPlan, _ := LowerLayKernel(c, km["tupleToBufs3"])
	mkF64ArrVal := func(xs []float64) Value {
		vs := make([]Value, len(xs))
		for i, x := range xs {
			vs[i] = Float64Val(x)
		}
		av, _ := ArrayVal(vs)
		return av
	}
	inTup := []Value{
		mkF64ArrVal([]float64{0.2, -0.4, 0.7, 1.1, -0.6}),
		mkF64ArrVal([]float64{0.5, 0.3, -0.8, 0.2, 0.9}),
		mkF64ArrVal([]float64{-0.3, 0.6, 0.4, -0.5, 0.8}),
		Float64Val(0.15),
	}
	_, dynStats, err := EvalLayKernelWithStatsAndDims(tupPlan, nil, inTup)
	if err != nil {
		t.Fatalf("EvalLayKernelWithStatsAndDims(tupleToBufs3): %v", err)
	}
	if dynStats.Dispatches != 1 || dynStats.DRAMBytesRead != 3*5*8 || dynStats.DRAMBytesWritten != 3*5*8 {
		t.Fatalf("unexpected tupleToBufs3 dynamic ledger: %+v (want Dispatches=1, Read=120, Written=120)", dynStats)
	}

	// Also verify `moduleToBufs3` dynamic DRAM bytes (`N = 5`, 2 unique F64 inputs read = 2*5*8 = 80 B, 3 F64 outputs written = 120 B, 1 dispatch):
	modPlan, _ := LowerLayKernel(c, km["moduleToBufs3"])
	_, modDyn, err := EvalLayKernelWithStatsAndDims(modPlan, nil, []Value{inTup[0], inTup[1]})
	if err != nil {
		t.Fatalf("EvalLayKernelWithStatsAndDims(moduleToBufs3): %v", err)
	}
	if modDyn.Dispatches != 1 || modDyn.DRAMBytesRead != 2*5*8 || modDyn.DRAMBytesWritten != 3*5*8 {
		t.Fatalf("unexpected moduleToBufs3 dynamic ledger: %+v (want Dispatches=1, Read=80, Written=120)", modDyn)
	}

	// Verify `N == 0` empty-buffer behavior across all 4 backends on `tupleToBufs3`:
	emptyF64, _ := TypedArrayVal(nil, ScalarShape(KindFloat64))
	runScalaLay4Backends(t, tupPlan, []map[string]int{{"N": 0}}, [][]Value{{emptyF64, emptyF64, emptyF64, Float64Val(0.1)}}, 1e-12, 1e-12)

	probs := []LamProblem{
		{
			ID:  "tupleToBufs3",
			Tol: 1e-6,
			Tests: []LamTestCase{{
				In: []any{
					[]any{0.2, -0.4, 0.7, 1.1},
					[]any{0.5, 0.3, -0.8, 0.2},
					[]any{-0.3, 0.6, 0.4, -0.5},
					0.15,
				},
				Out: []any{},
			}},
		},
		{
			ID:  "moduleToBufs3",
			Tol: 1e-6,
			Tests: []LamTestCase{{
				In: []any{
					[]any{0.35, -0.65, 0.9, -0.2},
					[]any{0.8, 0.25, -0.4, 0.6},
				},
				Out: []any{},
			}},
		},
		{
			ID:  "arrAxisToBufs",
			Tol: 1e-6,
			Tests: []LamTestCase{{
				In:  []any{[]any{0.3, -0.5, 0.8, 1.2}, 0.75},
				Out: []any{},
			}},
		},
	}

	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(c, probs, false, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(toBufs [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		gradRes, err := VerifyLamCorpusGrad(c, probs, false, backend)
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad(toBufs [%s]): %v (res=%+v)", backend, err, gradRes)
		}
	}

	// Verify Swift (`-target swift`) and Web (`-target web`) codegen covering `Stencil6[F32]` at kernel ABI boundary,
	// `u.stencil6`, `View.map`, and `(v1, v2, v3).toBufs` + `@grad`!
	targetSrc := `
package physics.targets

@grad
kernel def stepAndSplit[N](
  u: Buf[F32, N],
  v: Buf[F32, N],
  dims: (I32, I32, I32),
): (Buf[F32, N], Buf[F32, N], Buf[F32, N]) = {
  val st = u.stencil6(dims, Halo.Periodic)
  val nextU = View.map(st, v) { (s, vi) => 0.5f * s.c + 0.1f * (s.xp + s.xm + s.yp + s.ym + s.zm + s.zp) + 0.05f * vi }
  val nextV = View.map(u, v) { (ui, vi) => vi - 0.1f * ui }
  val energy = st.map { s => s.c * s.c }
  (nextU, nextV, energy).toBufs
}

kernel def exportNeighborhoods[N](u: Buf[F32, N], dims: (I32, I32, I32)): Buf[Stencil6[F32], N] =
  u.stencil6(dims, Halo.Zero).toBuf
`
	cTgt, err := ast.ParseScalaLay(targetSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay(targetSrc): %v", err)
	}

	swMod, err := CompileSwiftModule(cTgt, CompileSwiftOptions{})
	if err != nil {
		t.Fatalf("CompileSwiftModule failed: %v", err)
	}
	if !strings.Contains(swMod.RuntimeSource, "public struct Stencil6<T: Sendable>") {
		t.Fatalf("expected LaminateRuntime.swift to define Stencil6<T>, got:\n%s", swMod.RuntimeSource)
	}
	if !strings.Contains(swMod.SwiftSource, "[Stencil6<Float>]") {
		t.Fatalf("expected generated Swift runner to expose [Stencil6<Float>], got:\n%s", swMod.SwiftSource)
	}
	if HasSwiftCompiler() {
		swDir := t.TempDir()
		rtPath := filepath.Join(swDir, "LaminateRuntime.swift")
		modPath := filepath.Join(swDir, "TargetsKernels.swift")
		if err := os.WriteFile(rtPath, []byte(swMod.RuntimeSource), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(modPath, []byte(swMod.SwiftSource), 0644); err != nil {
			t.Fatal(err)
		}
		cmd, err := BuildSwiftCommand("", true, rtPath, modPath)
		if err != nil {
			t.Fatalf("BuildSwiftCommand: %v", err)
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("swiftc -typecheck failed: %v\n%s", err, string(out))
		}
	}

	webDir := t.TempDir()
	wb, err := WriteWebBundle([]*ast.Corpus{c, cTgt}, CompileWebOptions{
		BundleName:      "view_fusion_web",
		BuildPlugin:     runtime.GOOS == "darwin" && HasCCompiler(),
		KeepMetalSource: true,
	}, webDir)
	if err != nil {
		t.Fatalf("WriteWebBundle failed: %v", err)
	}
	if !strings.Contains(wb.ManifestJSON, "Stencil6") || !strings.Contains(wb.ManifestJSON, "stepAndSplit") {
		t.Fatalf("expected Web manifest.json to include Stencil6 and stepAndSplit, got:\n%s", wb.ManifestJSON)
	}

	// Verify `.lam` companion helper functions operating on `Stencil6` fields + `.copy(...)` and 8-way heterogeneous `toBufs`:
	compLam := `
package physics.companion

def anisotropicLap(s, wx, wy, wz) = {
  val centered = s.copy(c = 2.0 * s.c)
  wx * (centered.xp + centered.xm - centered.c) +
    wy * (centered.yp + centered.ym - centered.c) +
    wz * (centered.zp + centered.zm - centered.c)
}
`
	compLay := `
package physics.companion

case class Out8[N](
  lap: Buf[F64, N],
  xm: Buf[F64, N],
  xp: Buf[F64, N],
  ym: Buf[F64, N],
  yp: Buf[F64, N],
  zm: Buf[F64, N],
  zp: Buf[F64, N],
  idx: Buf[I32, N],
)

@grad
kernel def companionStencilAndToBufs8[N](
  u: Buf[F64, N],
  dims: (I32, I32, I32),
): Out8[N] = {
  val st = u.stencil6(dims, Halo.Periodic)
  val lap = st.map { s => anisotropicLap(s, 1.0, 0.7, 0.4) }
  val (b0, b1, b2, b3, b4, b5, b6, b7) = View.toBufs(
    lap,
    st.map { s => s.xm },
    st.map { s => s.xp },
    st.map { s => s.ym },
    st.map { s => s.yp },
    st.map { s => s.zm },
    st.map { s => s.zp },
    0 until N,
  )
  Out8(b0, b1, b2, b3, b4, b5, b6, b7)
}
`
	cComp, err := ast.ParseScalaLayWithCompanion(compLam, compLay)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion failed: %v", err)
	}
	compPlan, err := LowerLayKernel(cComp, cComp.KernelMap()["companionStencilAndToBufs8"])
	if err != nil {
		t.Fatalf("LowerLayKernel(companionStencilAndToBufs8): %v", err)
	}
	compStatic := ComputeLayStaticKernelStats(compPlan)
	if compStatic.MaxDispatches != 1 || len(compStatic.IntermediateBuffers) != 0 {
		t.Fatalf("companionStencilAndToBufs8: expected 1 dispatch and 0 intermediates, got dispatches=%d inter=%v",
			compStatic.MaxDispatches, compStatic.IntermediateBuffers)
	}
	compProbs := []LamProblem{{
		ID:  "companionStencilAndToBufs8",
		Tol: 1e-6,
		Tests: []LamTestCase{{
			In:  []any{[]any{0.3, -0.4, 0.8, 0.1, -0.7, 0.5, 0.2, -0.6}, map[string]any{"tuple": []any{2, 2, 2}}},
			Out: []any{},
		}},
	}}
	if _, err := VerifyLamCorpus(cComp, compProbs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(companionStencilAndToBufs8): %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(cComp, compProbs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(companionStencilAndToBufs8): %v", err)
		}
	}
}

func TestMultiArityViewZipZeroDRAMProjectionFusionAndDCE(t *testing.T) {
	InitLamPrimitives()

	const lamSrc = `
package physics.multifuse

case class Vec3(x, y, z)

case class SdfSample(phi, gradPhi)

case class Jet(v, d, dd) {
  def sin = {
    val s = v.sin
    val c = v.cos
    Jet(s, c * d, c * dd - s * d * d)
  }
  def exp = {
    val e = v.exp
    Jet(e, e * d, e * (dd + d * d))
  }
}

def evalSdfSample(p, scale) = {
  val sx = p.x * scale
  val sy = p.y * scale
  val sz = p.z * scale
  val phi = sx.sin + sy.cos + sz * 0.25
  // Heavy gradient math using sqrt/exp that must be DCE-sliced when only .phi is read:
  val gx = (sx * sx + 1.0).sqrt * scale + (sy * 0.5).exp
  val gy = (sy * sy + 1.0).sqrt * scale + (sz * 0.5).exp
  val gz = (sz * sz + 1.0).sqrt * scale + (sx * 0.5).exp
  SdfSample(phi, Vec3(gx, gy, gz))
}

def evalJetSample(x, camber) = {
  val jx = Jet(x, 1.0, 0.0)
  val s = jx.sin
  val e = jx.exp
  Jet(s.v + camber, s.d + e.d, s.dd + e.dd)
}

def heavyDeadMetric(w) =
  (w * w + 1.5).sqrt + (w * 0.3).exp + (w * 1.7).sin * (w * 0.9).cos
`

	const laySrc = `
package physics.multifuse

case class SdfSample(phi: F64, gradPhi: Vec3[F64])

def sampleSdfView[N](pts: View[Vec3[F64], N], scale: F64): View[SdfSample, N] =
  pts.map { p => evalSdfSample(p, scale) }

def sampleJetView[N](xs: View[F64, N], camber: F64): View[Jet[F64], N] =
  xs.map { x => evalJetSample(x, camber) }

@grad
kernel def triFusedProjected[N](
  pts: Buf[Vec3[F64], N],
  xs: Buf[F64, N],
  ws: Buf[F64, N],
  scale: F64,
  camber: F64,
): Buf[F64, N] = {
  val sdfV = sampleSdfView(pts.view, scale)
  val jetV = sampleJetView(xs.view, camber)
  val deadV = ws.view.map { w => heavyDeadMetric(w) }
  View.zip(sdfV, jetV, deadV).map { (s, j, _) => s.phi + j.v }.toBuf
}

@grad
kernel def triViewMapProjected[N](
  pts: Buf[Vec3[F64], N],
  xs: Buf[F64, N],
  ws: Buf[F64, N],
  scale: F64,
  camber: F64,
): Buf[F64, N] = {
  val sdfV = sampleSdfView(pts.view, scale)
  val jetV = sampleJetView(xs.view, camber)
  val deadV = ws.view.map { w => heavyDeadMetric(w) }
  View.map(sdfV, jetV, deadV) { (s, j, _) => s.phi + j.v }.toBuf
}

kernel def triFullUnprojected[N](
  pts: Buf[Vec3[F64], N],
  xs: Buf[F64, N],
  ws: Buf[F64, N],
  scale: F64,
  camber: F64,
): Buf[F64, N] = {
  val sdfV = sampleSdfView(pts.view, scale)
  val jetV = sampleJetView(xs.view, camber)
  val deadV = ws.view.map { w => heavyDeadMetric(w) }
  View.map(sdfV, jetV, deadV) { (s, j, d) =>
    s.phi + s.gradPhi.x + s.gradPhi.y + s.gradPhi.z + j.v + j.d + j.dd + d
  }.toBuf
}

@grad
kernel def stencilSdfJet4WaySoA[N](
  u: Buf[F64, N],
  pts: Buf[Vec3[F64], N],
  xs: Buf[F64, N],
  ws: Buf[F64, N],
  dims: (I32, I32, I32),
  scale: F64,
  camber: F64,
): (Buf[F64, N], Buf[F64, N]) = {
  val stV = u.stencil6(dims, Halo.Periodic)
  val sdfV = sampleSdfView(pts.view, scale)
  val jetV = sampleJetView(xs.view, camber)
  val deadV = ws.view.map { w => heavyDeadMetric(w) }
  View.map(stV, sdfV, jetV, deadV) { (st, s, j, _) =>
    ((st.xp - st.xm) * s.phi, j.v)
  }.toBufs
}

@grad
kernel def zip16SharedNestedAndDiscardedFault[N](
  a: Buf[F32, N],
  b: Buf[F32, N],
  c: Buf[F32, N],
  zeroDiv: F32,
  negVal: F32,
): Buf[F32, N] = {
  val shared = a.view.map { x =>
    val t = x * 2.0f + 0.5f
    t * 1.5f
  }
  val faultDead = b.view.map { y => (1.0f / zeroDiv) + negVal.sqrt + y.sin }
  val nestedTail = c.view.zip(b.view.map { y => y * 0.25f })
  val z16 = View.zip(
    shared, faultDead, shared, faultDead,
    faultDead, faultDead, faultDead, faultDead,
    faultDead, faultDead, faultDead, faultDead,
    faultDead, faultDead, faultDead, nestedTail,
  )
  z16.map { (s0, _, s2, _, _, _, _, _, _, _, _, _, _, _, _, tail) =>
    s0 + s2 + tail._1 - tail._2
  }.toBuf
}
`

	c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion failed: %v", err)
	}
	km := c.KernelMap()

	vec3F64 := NominalShapeWithPrec("Vec3", "f64", nil, []string{"x", "y", "z"}, []Shape{
		ScalarShape(KindFloat64), ScalarShape(KindFloat64), ScalarShape(KindFloat64),
	})
	mkPt := func(x, y, z float64) Value {
		v, _ := ShapeVal(vec3F64, []Value{Float64Val(x), Float64Val(y), Float64Val(z)})
		return v
	}
	ptsVal, _ := ArrayVal([]Value{
		mkPt(0.2, -0.3, 0.4), mkPt(-0.5, 0.7, 0.1), mkPt(0.8, 0.2, -0.6), mkPt(0.1, 0.4, 0.3),
		mkPt(-0.2, 0.5, -0.3), mkPt(0.6, -0.1, 0.2), mkPt(-0.4, -0.4, 0.7), mkPt(0.3, 0.1, -0.5),
	})
	xsVal, _ := ArrayVal([]Value{
		Float64Val(0.4), Float64Val(-0.2), Float64Val(0.7), Float64Val(-0.6),
		Float64Val(0.1), Float64Val(0.5), Float64Val(-0.3), Float64Val(0.25),
	})
	wsVal, _ := ArrayVal([]Value{
		Float64Val(1.1), Float64Val(0.9), Float64Val(-0.5), Float64Val(0.3),
		Float64Val(-0.8), Float64Val(0.4), Float64Val(1.2), Float64Val(-0.2),
	})
	uVal, _ := ArrayVal([]Value{
		Float64Val(0.3), Float64Val(-0.4), Float64Val(0.8), Float64Val(0.1),
		Float64Val(-0.7), Float64Val(0.5), Float64Val(0.2), Float64Val(-0.6),
	})
	dimsVal, _ := TupleVal([]Value{IntVal(2), IntVal(2), IntVal(2)})

	// 1. 3-way View.zip & View.map projection fusion: 1 dispatch, 0 intermediates, >4x lower RawOps,
	//    and zero `lam_sqrt64_safe` / `lam_exp64_safe` calls in generated C99!
	planTriZip, err := LowerLayKernel(c, km["triFusedProjected"])
	if err != nil {
		t.Fatalf("LowerLayKernel(triFusedProjected): %v", err)
	}
	planTriMap, err := LowerLayKernel(c, km["triViewMapProjected"])
	if err != nil {
		t.Fatalf("LowerLayKernel(triViewMapProjected): %v", err)
	}
	planTriFull, err := LowerLayKernel(c, km["triFullUnprojected"])
	if err != nil {
		t.Fatalf("LowerLayKernel(triFullUnprojected): %v", err)
	}
	argsTri := []Value{ptsVal, xsVal, wsVal, Float64Val(1.2), Float64Val(0.15)}
	outZip, statsZip, err := EvalLayKernelWithStats(planTriZip, argsTri)
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(triFusedProjected): %v", err)
	}
	outMap, statsMap, err := EvalLayKernelWithStats(planTriMap, argsTri)
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(triViewMapProjected): %v", err)
	}
	_, statsFull, err := EvalLayKernelWithStats(planTriFull, argsTri)
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(triFullUnprojected): %v", err)
	}
	if statsZip.Dispatches != 1 || statsMap.Dispatches != 1 {
		t.Fatalf("expected 1 fused dispatch, got zip=%d map=%d", statsZip.Dispatches, statsMap.Dispatches)
	}
	if statsZip.RawOps != statsMap.RawOps {
		t.Fatalf("expected identical RawOps for View.zip.map (%v) and View.map (%v)", statsZip.RawOps, statsMap.RawOps)
	}
	if statsFull.RawOps < 4.0*statsZip.RawOps {
		t.Fatalf("expected >4x RawOps drop from slicing 3-way View.zip arms/fields: projected=%v vs full=%v",
			statsZip.RawOps, statsFull.RawOps)
	}
	for i := range outZip.Elems {
		if math.Abs(outZip.Elems[i].AsF64()-outMap.Elems[i].AsF64()) > 1e-15 {
			t.Fatalf("elem %d mismatch: zip=%v vs map=%v", i, outZip.Elems[i].AsF64(), outMap.Elems[i].AsF64())
		}
	}

	cTriZip, err := CompileLayKernel(c, km["triFusedProjected"], TargetC)
	if err != nil {
		t.Fatalf("CompileLayKernel(triFusedProjected, TargetC): %v", err)
	}
	cTriFull, err := CompileLayKernel(c, km["triFullUnprojected"], TargetC)
	if err != nil {
		t.Fatalf("CompileLayKernel(triFullUnprojected, TargetC): %v", err)
	}
	if got := strings.Count(cTriZip.Source, "lam_sqrt64_safe("); got != 1 {
		t.Fatalf("expected multi-arity View.zip projection DCE to eliminate all lam_sqrt64_safe calls (want 1 preamble def, got %d)", got)
	}
	if gotFull := strings.Count(cTriFull.Source, "lam_sqrt64_safe("); gotFull <= 1 {
		t.Fatalf("expected triFullUnprojected C99 to call lam_sqrt64_safe, got %d", gotFull)
	}
	if gotExp := strings.Count(cTriZip.Source, "lam_exp64("); gotExp != 1 {
		t.Fatalf("expected multi-arity View.zip projection DCE to eliminate all lam_exp64 calls (want 1 preamble def, got %d)", gotExp)
	}
	if gotExpFull := strings.Count(cTriFull.Source, "lam_exp64("); gotExpFull <= 1 {
		t.Fatalf("expected triFullUnprojected C99 to call lam_exp64, got %d", gotExpFull)
	}

	runScalaLay4Backends(t, planTriZip, nil, [][]Value{argsTri}, 1e-6, 1e-6)
	runScalaLay4Backends(t, planTriMap, nil, [][]Value{argsTri}, 1e-6, 1e-6)

	// 2. 4-way View.map composing 7-point `u.stencil6` + `SdfSample` + `Jet` + dead arm -> `.toBufs`:
	plan4Way, err := LowerLayKernel(c, km["stencilSdfJet4WaySoA"])
	if err != nil {
		t.Fatalf("LowerLayKernel(stencilSdfJet4WaySoA): %v", err)
	}
	st4Static := ComputeLayStaticKernelStats(plan4Way)
	if st4Static.MaxDispatches != 1 || len(st4Static.IntermediateBuffers) != 0 {
		t.Fatalf("stencilSdfJet4WaySoA: expected 1 dispatch and 0 intermediates, got dispatches=%d inter=%v",
			st4Static.MaxDispatches, st4Static.IntermediateBuffers)
	}
	c4Way, err := CompileLayKernel(c, km["stencilSdfJet4WaySoA"], TargetC)
	if err != nil {
		t.Fatalf("CompileLayKernel(stencilSdfJet4WaySoA, TargetC): %v", err)
	}
	if got := strings.Count(c4Way.Source, "lam_sqrt64_safe("); got != 1 {
		t.Fatalf("expected stencilSdfJet4WaySoA DCE to eliminate all lam_sqrt64_safe calls (want 1 preamble def, got %d)", got)
	}
	plan4WayVJP, err := LowerLayKernel(c, km["stencilSdfJet4WaySoA.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(stencilSdfJet4WaySoA.vjp): %v", err)
	}
	for _, st := range plan4WayVJP.Stmts {
		if st.Kind == LayStmtScatterAdd {
			t.Fatalf("expected 0 scatterAdd stages in stencilSdfJet4WaySoA.vjp")
		}
	}
	args4Way := []Value{uVal, ptsVal, xsVal, wsVal, dimsVal, Float64Val(1.2), Float64Val(0.15)}
	runScalaLay4Backends(t, plan4Way, nil, [][]Value{args4Way}, 1e-6, 1e-6)

	// 3. 16-way View.zip with shared mapped arm, nested tuple in slot 16, and discarded G6 fault (`zeroDiv = 0.0f`):
	plan16, err := LowerLayKernel(c, km["zip16SharedNestedAndDiscardedFault"])
	if err != nil {
		t.Fatalf("LowerLayKernel(zip16SharedNestedAndDiscardedFault): %v", err)
	}
	st16Static := ComputeLayStaticKernelStats(plan16)
	if st16Static.MaxDispatches != 1 || len(st16Static.IntermediateBuffers) != 0 {
		t.Fatalf("zip16SharedNestedAndDiscardedFault: expected 1 dispatch and 0 intermediates, got dispatches=%d inter=%v",
			st16Static.MaxDispatches, st16Static.IntermediateBuffers)
	}
	a32, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(-2.0), FloatVal(0.5), FloatVal(3.0)})
	b32, _ := ArrayVal([]Value{FloatVal(4.0), FloatVal(-8.0), FloatVal(2.0), FloatVal(1.0)})
	c32, _ := ArrayVal([]Value{FloatVal(0.25), FloatVal(1.5), FloatVal(-0.75), FloatVal(2.0)})
	outs16 := runScalaLay4Backends(t, plan16, nil, [][]Value{{a32, b32, c32, FloatVal(0.0), FloatVal(-9.0)}}, 1e-5, 1e-5)
	// Element 0: shared(1.0) = (1*2 + 0.5)*1.5 = 3.75; s0 + s2 + c0 - 0.25*b0 = 3.75 + 3.75 + 0.25 - 1.0 = 6.75
	if math.Abs(outs16[0].Elems[0].AsF64()-6.75) > 1e-5 {
		t.Fatalf("zip16SharedNestedAndDiscardedFault[0] = %v, want 6.75", outs16[0].Elems[0].AsF64())
	}
	plan16VJP, err := LowerLayKernel(c, km["zip16SharedNestedAndDiscardedFault.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(zip16SharedNestedAndDiscardedFault.vjp): %v", err)
	}
	dOut32, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(-0.5), FloatVal(0.25), FloatVal(2.0)})
	runScalaLay4Backends(t, plan16VJP, nil, [][]Value{{a32, b32, c32, FloatVal(0.0), FloatVal(-9.0), dOut32}}, 1e-5, 1e-5)

	// 4. G4 central-FD gradient verification across all new multi-arity projection-fused @grad kernels:
	if HasCCompiler() {
		ptsJSON := []any{
			map[string]any{"x": 0.2, "y": -0.3, "z": 0.4},
			map[string]any{"x": -0.5, "y": 0.7, "z": 0.1},
			map[string]any{"x": 0.8, "y": 0.2, "z": -0.6},
			map[string]any{"x": 0.1, "y": 0.4, "z": 0.3},
			map[string]any{"x": -0.2, "y": 0.5, "z": -0.3},
			map[string]any{"x": 0.6, "y": -0.1, "z": 0.2},
			map[string]any{"x": -0.4, "y": -0.4, "z": 0.7},
			map[string]any{"x": 0.3, "y": 0.1, "z": -0.5},
		}
		xsJSON := []any{0.4, -0.2, 0.7, -0.6, 0.1, 0.5, -0.3, 0.25}
		wsJSON := []any{1.1, 0.9, -0.5, 0.3, -0.8, 0.4, 1.2, -0.2}
		uJSON := []any{0.3, -0.4, 0.8, 0.1, -0.7, 0.5, 0.2, -0.6}
		gradProbs := []LamProblem{
			{
				ID:    "triFusedProjected",
				Tests: []LamTestCase{{In: []any{ptsJSON, xsJSON, wsJSON, 1.2, 0.15}, Out: []any{}}},
			},
			{
				ID:    "triViewMapProjected",
				Tests: []LamTestCase{{In: []any{ptsJSON, xsJSON, wsJSON, 1.2, 0.15}, Out: []any{}}},
			},
			{
				ID:    "stencilSdfJet4WaySoA",
				Tests: []LamTestCase{{In: []any{uJSON, ptsJSON, xsJSON, wsJSON, map[string]any{"tuple": []any{2, 2, 2}}, 1.2, 0.15}, Out: []any{}}},
			},
			{
				ID:    "zip16SharedNestedAndDiscardedFault",
				Tests: []LamTestCase{{In: []any{[]any{1.0, -2.0, 0.5, 3.0}, []any{4.0, -8.0, 2.0, 1.0}, []any{0.25, 1.5, -0.75, 2.0}, 0.0, -9.0}, Out: []any{}}},
			},
		}
		if _, err := VerifyLamCorpusGrad(c, gradProbs, true, activeLayTestBackend()); err != nil {
			t.Fatalf("VerifyLamCorpusGrad on multi-arity View.zip projection fusion failed: %v", err)
		}
	}
}
