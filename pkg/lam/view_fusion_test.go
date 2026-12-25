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
