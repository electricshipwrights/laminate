package lam

import (
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// TestSolverSolvesDecoupledAndersonAndIFT verifies `Solver.solves(xStar, resTol, maxIters) { x => residual(x) }`:
//  1. Decoupled multi-vector safeguarded Anderson/secant primal helper carrying `I32` counters and
//     a 4-vector `Buf2D[F64, 4, N]` history ring (`dxStar = 0` -> zero primal solver taping and
//     zero differentiation of the mixed `I32` + history-ring primal solver!).
//  2. Single-site cached forward tape in `.bwd` (e.g. `Solver.luFactor` hoisted once outside
//     `Solver.bicgstab` when `residual` contains `Solver.luSolve`).
//  3. Pure-host `Attitude`, single-buffer `Buf[F64, N]`, multi-buffer container `PairState[N]`,
//     and heterogeneous mixed `(Buf[F64, N], Attitude)` root states.
//  4. G4 central-FD gradient accuracy (`< 1e-7`) across all state shapes.
//  5. G6 `FAULT_NOCONVERGE` parity across `vm`, `c`, `c-emu`, `metal`, and `swift` when
//     `||r||_2 > resTol`, `resTol < 0`, `maxIters <= 0`, singular Jacobian `J_x(x*)`, or
//     exhausted adjoint `maxIters`.
func TestSolverSolvesDecoupledAndersonAndIFT(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()

	laySrc := `
package phase_solves.test

case class Attitude(sinkage: F64, trim: F64)
case class PairState[N](u: Buf[F64, N], v: Buf[F64, N])

// Mixed I32 + multi-vector history ring state for un-differentiated safeguarded Anderson/secant primal solver:
case class AndersonState[N](
  u:        Buf[F64, N],
  uPrev:    Buf[F64, N],
  rPrev:    Buf[F64, N],
  histRing: Buf2D[F64, 4, N],
  iter:     I32,
  restarts: I32,
)

def pdeResidual[N](u: Buf[F64, N], rhs: Buf[F64, N], beta: F64): Buf[F64, N] = {
  val dims = (N, 1, 1)
  val uL = u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
  val uR = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
  u.zip(rhs).zip(uL.zip(uR)).map { (ur, lr) =>
    val (ui, bi) = ur
    val (li, ri) = lr
    ui - beta * (li + ri) + 0.15 * ui * ui * ui - bi
  }.toBuf
}

// Primal-only safeguarded Anderson/secant root-finder with I32 counters, Bool guards, and 4-slot history ring.
// Note: Solver.converge IFT could NEVER differentiate AndersonState directly because it mixes Buf, Buf2D, and I32!
def andersonPrimal[N](rhs: Buf[F64, N], beta: F64): Buf[F64, N] = {
  val u0 = rhs.map { b => b }
  val r0 = pdeResidual(u0, rhs, beta)
  val u1 = u0.zip(r0).map { (u, r) => u - 0.65 * r }.toBuf
  val ring0 = (0 until 4).tabulate2d(0 until N) { (slot, i) =>
    select(slot == 0, u0(i), u1(i))
  }
  val init = AndersonState(u1, u0, r0, ring0, 0, 0)
  val fin = Solver.converge(init, 1e-13, 90) { st =>
    val r = pdeResidual(st.u, rhs, beta)
    val drNormSq = r.zip(st.rPrev).map { (ri, rpi) => (ri - rpi) * (ri - rpi) }.sum
    val num = r.zip(st.rPrev).map { (ri, rpi) => ri * (ri - rpi) }.sum
    val rawTheta = select(drNormSq > 1e-24, num / drNormSq, 0.0)
    val bad = rawTheta < -0.5 || rawTheta > 1.5
    val theta = select(bad, 0.0, rawTheta)
    val slot = st.iter % 4
    val histRing = st.histRing
    val ringAnchor = st.u.zip(0 until N).map { (ui, i) => 0.98 * ui + 0.02 * histRing(slot, i) }
    val uMix = st.u.zip(st.uPrev).zip(ringAnchor).map { (up, ra) =>
      val (cur, prev) = up
      select(bad, 0.5 * cur + 0.5 * ra, (1.0 - theta) * cur + theta * prev)
    }
    val rMix = r.zip(st.rPrev).map { (ri, rpi) => (1.0 - theta) * ri + theta * rpi }
    val uNext = uMix.zip(rMix).map { (um, rm) => um - 0.75 * rm }.toBuf
    val nextSlot = (st.iter + 1) % 4
    val nextRing = (0 until 4).tabulate2d(0 until N) { (s, i) =>
      select(s == nextSlot, uNext(i), histRing(s, i))
    }
    val nextRestarts = select(bad, st.restarts + 1, st.restarts)
    val resNorm = r.map { ri => ri * ri }.sum.sqrt
    (AndersonState(uNext, st.u, r, nextRing, st.iter + 1, nextRestarts), resNorm)
  }
  fin.u
}

@grad
kernel def pdeSolvesLoss[N](rhs: Buf[F64, N], beta: F64, resTol: F64, adjMaxIt: I32): F64 = {
  val uStar = andersonPrimal(rhs, beta)
  val uCert = Solver.solves(xStar = uStar, resTol = resTol, maxIters = adjMaxIt) { u =>
    pdeResidual(u, rhs, beta)
  }
  uCert.map { x => 0.5 * x * x + 0.35 * x }.sum
}

// Coupled 2-DOF Attitude equilibrium with nested tabulate2d + Solver.luSolve inside residual:
// Verifies PR #151's single-site cached-LU IFT adjoint is synthesized automatically!
@grad
kernel def rankineSolvesEq[N](panels: Buf[F64, N], load: Buf[F64, N], stiff: F64): F64 = {
  val (attStar, _) = Solver.loop((Attitude(0.0, 0.0), 0), 45) { (st, k) =>
    val (att, cnt) = st
    val aMat = panels.tabulate2d(panels) { (xi, xj) =>
      val d = xi - xj
      val zShift = 0.4 + 0.15 * att.sinkage + 0.1 * att.trim * xi
      1.0 / (d * d + zShift * zShift + 0.5) + select(d == 0.0, 3.0, 0.0)
    }
    val rhs = load.zip(panels).map { (l, x) => l + 0.2 * att.sinkage - 0.15 * att.trim * x }.toBuf
    val phi = Solver.luSolve(aMat, rhs)
    val lift = phi.sum
    val mom  = phi.zip(panels).map { (p, x) => p * x }.sum
    val sNext = att.sinkage + 0.65 * (lift / stiff - att.sinkage)
    val tNext = att.trim + 0.65 * (mom / (stiff * 1.5) - att.trim)
    (Attitude(sNext, tNext), cnt + k + 1)
  }
  val eq = Solver.solves(attStar, 1e-10, 40) { att =>
    val aMat = panels.tabulate2d(panels) { (xi, xj) =>
      val d = xi - xj
      val zShift = 0.4 + 0.15 * att.sinkage + 0.1 * att.trim * xi
      1.0 / (d * d + zShift * zShift + 0.5) + select(d == 0.0, 3.0, 0.0)
    }
    val rhs = load.zip(panels).map { (l, x) => l + 0.2 * att.sinkage - 0.15 * att.trim * x }.toBuf
    val phi = Solver.luSolve(aMat, rhs)
    val lift = phi.sum
    val mom  = phi.zip(panels).map { (p, x) => p * x }.sum
    Attitude(lift / stiff - att.sinkage, mom / (stiff * 1.5) - att.trim)
  }
  eq.sinkage * eq.sinkage + 2.0 * eq.trim * eq.trim + 0.5 * eq.sinkage * eq.trim
}

// Multi-buffer container PairState[N] root certification (Case 3):
@grad
kernel def containerSolvesEq[N](a: Buf[F64, N], b: Buf[F64, N], coup: F64): F64 = {
  val s0 = PairState(a.map { _ => 0.0 }, b.map { _ => 0.0 })
  val sStar = Solver.loop(s0, 45) { (s, _) =>
    val uNext = s.u.zip(s.v).zip(a).map { (uv, ai) => 0.3 * uv._1 + 0.7 * (ai + coup * uv._2) }.toBuf
    val vNext = s.u.zip(s.v).zip(b).map { (uv, bi) => 0.3 * uv._2 + 0.7 * (bi - coup * uv._1) }.toBuf
    PairState(uNext, vNext)
  }
  val cert = Solver.solves(sStar, 1e-10, 60) { s =>
    val ru = s.u.zip(s.v).zip(a).map { (uv, ai) => uv._1 - (ai + coup * uv._2) }.toBuf
    val rv = s.u.zip(s.v).zip(b).map { (uv, bi) => uv._2 - (bi - coup * uv._1) }.toBuf
    PairState(ru, rv)
  }
  cert.u.zip(cert.v).map { (ui, vi) => ui * ui + 0.75 * vi * vi }.sum
}

// Heterogeneous coupled (Buf[F64, N], Attitude) free-floating equilibrium (Case 4):
@grad
kernel def hetHullwaveSolvesEq[N](load: Buf[F64, N], stiff: F64): F64 = {
  val init = (load.map { _ => 0.0 }, Attitude(0.0, 0.0))
  val star = Solver.loop(init, 50) { (st, _) =>
    val (phi, att) = st
    val phiNext = load.zip(0 until N).map { (l, i) =>
      (l + 0.2 * att.sinkage - 0.05 * att.trim * i) / (2.0 + 0.1 * i)
    }.toBuf
    val lift = phiNext.sum
    val mom  = phiNext.zip(0 until N).map { (p, i) => p * (i - 1.5) }.sum
    (phiNext, Attitude(0.5 * att.sinkage + 0.5 * (lift / stiff), 0.5 * att.trim + 0.5 * (mom / stiff)))
  }
  val (phiCert, attCert) = Solver.solves(star, 1e-10, 60) { (phi, att) =>
    val rPhi = phi.zip(load).zip(0 until N).map { (pl, i) =>
      val (p, l) = pl
      (2.0 + 0.1 * i) * p - (l + 0.2 * att.sinkage - 0.05 * att.trim * i)
    }.toBuf
    val rS = phi.sum / stiff - att.sinkage
    val rT = phi.zip(0 until N).map { (p, i) => p * (i - 1.5) }.sum / stiff - att.trim
    (rPhi, Attitude(rS, rT))
  }
  phiCert.map { p => 0.5 * p * p }.sum + attCert.sinkage * attCert.sinkage + attCert.trim * attCert.trim
}

// G6 singular Jacobian test: at u* = c, r_i(u) = (u_i - c_i)^2 == 0 so primal succeeds,
// while J_u(u*) == 0 so .bwd / .vjp raises FAULT_NOCONVERGE!
@grad
kernel def singularSolves[N](c: Buf[F64, N]): F64 = {
  val uCert = Solver.solves(c, 1e-10, 30) { u =>
    u.zip(c).map { (ui, ci) => (ui - ci) * (ui - ci) }.toBuf
  }
  uCert.sum
}

// G6 primal certification check: bad root ||r||_2 > resTol, negative resTol, or maxIters <= 0:
kernel def checkRootCert[N](uGuess: Buf[F64, N], rhs: Buf[F64, N], resTol: F64, maxIt: I32): Buf[F64, N] = {
  Solver.solves(uGuess, resTol, maxIt) { u =>
    u.zip(rhs).map { (ui, bi) => ui - bi }.toBuf
  }
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "solves_pkg", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	// 1. Verify dead-adjoint & zero-primal-tape invariants on `pdeSolvesLoss` and single-site cached LU on `rankineSolvesEq`:
	pdeDump, err := FormatScalaSynthesizedGrad(c, "pdeSolvesLoss")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(pdeSolvesLoss): %v", err)
	}
	if !strings.Contains(pdeDump, "Solver.bicgstab") {
		t.Fatalf("expected Solver.bicgstab in pdeSolvesLoss grad dump:\n%s", pdeDump)
	}
	bwdIdx := strings.Index(pdeDump, "def bwd(")
	vjpIdx := strings.Index(pdeDump, "kernel def vjp(")
	if bwdIdx < 0 || vjpIdx < bwdIdx {
		t.Fatalf("missing def bwd / kernel def vjp in pdeSolvesLoss grad dump:\n%s", pdeDump)
	}
	bwdSection := pdeDump[bwdIdx:vjpIdx]
	if strings.Contains(bwdSection, "Solver.converge") || strings.Contains(bwdSection, "Buf2D") || strings.Contains(bwdSection, "zbuf_") {
		t.Fatalf("expected zero differentiation and zero dead zbuf dispatches from andersonPrimal inside pdeSolvesLoss.bwd:\n%s", bwdSection)
	}
	fwdIdx := strings.Index(pdeDump, "kernel def fwd(")
	if fwdIdx < 0 {
		t.Fatalf("missing kernel def fwd in pdeSolvesLoss grad dump:\n%s", pdeDump)
	}
	tapeSection := pdeDump[:fwdIdx]
	if !strings.Contains(tapeSection, "opaque type Tape = (Buf[F64, N], F64, F64, I32, Buf[F64, N])") ||
		strings.Contains(tapeSection, "Buf2D") || strings.Contains(tapeSection, "AndersonState") {
		t.Fatalf("expected pdeSolvesLoss.Tape to store only (rhs, beta, resTol, adjMaxIt, uStar) without AndersonState or Buf2D:\n%s", tapeSection)
	}

	rankineDump, err := FormatScalaSynthesizedGrad(c, "rankineSolvesEq")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(rankineSolvesEq): %v", err)
	}
	if !strings.Contains(rankineDump, "Solver.luFactor") || !strings.Contains(rankineDump, "Solver.luSolveFactored") || !strings.Contains(rankineDump, "Solver.bicgstab") {
		t.Fatalf("expected single-site cached Solver.luFactor + Solver.luSolveFactored + Solver.bicgstab in rankineSolvesEq:\n%s", rankineDump)
	}
	if strings.Contains(rankineDump, "Solver.evolveCheckpointed") || strings.Contains(rankineDump, "Solver.evolveBwd") || strings.Contains(rankineDump, "ezb_") {
		t.Fatalf("expected rankineSolvesEq primal Solver.loop to NOT be checkpointed, differentiated, or emit dead ezb_ fills:\n%s", rankineDump)
	}

	// Verify Solver.loop -> Solver.solves with Buf state (`containerSolvesEq` & `hetHullwaveSolvesEq`) emits zero dead
	// `ezb_` / `zbuf_` dispatches, AND verify Case 4 `packHetToFlat` uses lazy `if (...)` single-gather dispatch (no eager `select` over gathers):
	containerDump, err := FormatScalaSynthesizedGrad(c, "containerSolvesEq")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(containerSolvesEq): %v", err)
	}
	if strings.Contains(containerDump, "ezb_") || strings.Contains(containerDump, "zbuf_") || strings.Contains(containerDump, "Solver.evolveBwd") {
		t.Fatalf("expected zero dead ezb_/zbuf_ dispatches and zero evolveBwd on Solver.loop -> Solver.solves in containerSolvesEq:\n%s", containerDump)
	}

	hetDump, err := FormatScalaSynthesizedGrad(c, "hetHullwaveSolvesEq")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(hetHullwaveSolvesEq): %v", err)
	}
	if strings.Contains(hetDump, "ezb_") || strings.Contains(hetDump, "zbuf_") || strings.Contains(hetDump, "Solver.evolveBwd") {
		t.Fatalf("expected zero dead ezb_/zbuf_ dispatches on Solver.loop -> Solver.solves in hetHullwaveSolvesEq:\n%s", hetDump)
	}
	if !strings.Contains(hetDump, "if ((shi_") || strings.Contains(hetDump, "select((shi_") {
		t.Fatalf("expected lazy if/else single-gather slot dispatch (not eager select) in hetHullwaveSolvesEq packHetToFlat:\n%s", hetDump)
	}

	makeF64Arr := func(xs []float64) Value {
		els := make([]Value, len(xs))
		for i, x := range xs {
			els[i] = Float64Val(x)
		}
		v, _ := TypedArrayVal(els, ScalarShape(KindFloat64))
		return v
	}

	targets := []Target{}
	if HasCCompiler() {
		targets = append(targets, TargetC, TargetCEmu)
	}
	if HasMetalDevice() {
		targets = append(targets, TargetMetal)
	}

	// 2. Verify primal & VJP parity across VM, C99, c-emu, and Metal:
	rhsVals := []float64{0.45, -0.30, 0.70, 0.15, -0.50, 0.60}
	pdeIns := []Value{makeF64Arr(rhsVals), Float64Val(0.22), Float64Val(1e-9), IntVal(80)}
	pdePlan, err := LowerLayKernel(c, findKernelBySel(t, c, "pdeSolvesLoss"))
	if err != nil {
		t.Fatalf("LowerLayKernel(pdeSolvesLoss): %v", err)
	}
	pdeVM, err := EvalLayKernel(pdePlan, pdeIns)
	if err != nil {
		t.Fatalf("VM pdeSolvesLoss: %v", err)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(pdePlan, [][]Value{pdeIns}, tgt)
		if err != nil || res[0].Err != nil {
			t.Fatalf("target %v pdeSolvesLoss: err=%v itemErr=%v", tgt, err, res[0].Err)
		}
		if math.Abs(res[0].Val.AsF64()-pdeVM.AsF64()) > 1e-9 {
			t.Fatalf("target %v pdeSolvesLoss mismatch: got %.15g, want %.15g", tgt, res[0].Val.AsF64(), pdeVM.AsF64())
		}
	}

	pdeVJPPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "pdeSolvesLoss.vjp"))
	if err != nil {
		t.Fatalf("LowerLayKernel(pdeSolvesLoss__vjp): %v", err)
	}
	pdeVJPIns := []Value{makeF64Arr(rhsVals), Float64Val(0.22), Float64Val(1e-9), IntVal(80), Float64Val(1.0)}
	vjpVM, err := EvalLayKernel(pdeVJPPlan, pdeVJPIns)
	if err != nil {
		t.Fatalf("VM pdeSolvesLoss.vjp: %v", err)
	}
	vmGradBeta := vjpVM.Fields[1].AsF64()
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(pdeVJPPlan, [][]Value{pdeVJPIns}, tgt)
		if err != nil || res[0].Err != nil {
			t.Fatalf("target %v pdeSolvesLoss.vjp: err=%v itemErr=%v", tgt, err, res[0].Err)
		}
		gotBeta := res[0].Val.Fields[1].AsF64()
		if math.Abs(gotBeta-vmGradBeta) > 1e-8 {
			t.Fatalf("target %v pdeSolvesLoss.vjp grad.beta mismatch: got %.15g, want %.15g", tgt, gotBeta, vmGradBeta)
		}
	}

	// 3. Verify G4 central-FD gradients (< 1e-7) across all 4 state shapes:
	if HasCCompiler() {
		probs := []LamProblem{
			{
				ID: "pdeSolvesLoss",
				Tests: []LamTestCase{{
					In:  []any{toAnySlice(rhsVals), 0.22, 1e-4, 80},
					Out: []any{},
				}},
			},
			{
				ID: "rankineSolvesEq",
				Tests: []LamTestCase{{
					In:  []any{toAnySlice([]float64{-0.75, -0.25, 0.25, 0.75}), toAnySlice([]float64{0.6, 0.9, 1.1, 0.5}), 5.5},
					Out: []any{},
				}},
			},
			{
				ID: "containerSolvesEq",
				Tests: []LamTestCase{{
					In:  []any{toAnySlice([]float64{0.5, -0.4, 0.8, 0.2}), toAnySlice([]float64{-0.3, 0.7, 0.1, -0.6}), 0.25},
					Out: []any{},
				}},
			},
			{
				ID: "hetHullwaveSolvesEq",
				Tests: []LamTestCase{{
					In:  []any{toAnySlice([]float64{0.8, 1.1, 0.9, 0.6}), 4.0},
					Out: []any{},
				}},
			},
		}
		gradRes, err := VerifyLamCorpusGrad(c, probs, false, activeGradBackend())
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad(Solver.solves): %v (results=%+v)", err, gradRes)
		}
		for _, gr := range gradRes {
			if gr.MaxRelErr >= 1e-7 {
				t.Fatalf("expected G4 MaxRelErr < 1e-7 on %s, got %g (%+v)", gr.ProblemID, gr.MaxRelErr, gr)
			}
			t.Logf("G4 PASS %s: MaxRelErr=%g", gr.ProblemID, gr.MaxRelErr)
		}
	}

	// 4. Verify G6 FAULT_NOCONVERGE parity across VM, C99, c-emu, and Metal:
	certPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "checkRootCert"))
	if err != nil {
		t.Fatalf("LowerLayKernel(checkRootCert): %v", err)
	}
	uExact := makeF64Arr([]float64{1.0, -2.0, 3.0, 0.5})
	uBad := makeF64Arr([]float64{1.0, -2.0, 3.01, 0.5}) // ||r||_2 = 0.01 > 1e-4

	// 4a: Exact root passes and returns xStar unchanged:
	okOut, err := EvalLayKernel(certPlan, []Value{uExact, uExact, Float64Val(1e-12), IntVal(10)})
	if err != nil || okOut.Elems[2].AsF64() != 3.0 {
		t.Fatalf("VM checkRootCert exact root failed: out=%v err=%v", okOut, err)
	}
	// 4b: Unconverged root, negative resTol, and maxIters <= 0 all raise FAULT_NOCONVERGE:
	for _, badCase := range []struct {
		name string
		ins  []Value
	}{
		{"residual exceeds resTol", []Value{uBad, uExact, Float64Val(1e-4), IntVal(10)}},
		{"negative resTol", []Value{uExact, uExact, Float64Val(-1e-9), IntVal(10)}},
		{"zero maxIters", []Value{uExact, uExact, Float64Val(1e-9), IntVal(0)}},
		{"negative maxIters", []Value{uExact, uExact, Float64Val(1e-9), IntVal(-5)}},
	} {
		_, errVM := EvalLayKernel(certPlan, badCase.ins)
		if flt, ok := ExtractRuntimeFault(errVM); !ok || (flt&FaultNoConverge) == 0 {
			t.Fatalf("VM checkRootCert(%s): expected FaultNoConverge, got %v", badCase.name, errVM)
		}
		for _, tgt := range targets {
			res, err := EvalCompiledLayBatch(certPlan, [][]Value{badCase.ins}, tgt)
			if flt, ok := ExtractRuntimeFault(res[0].Err); err != nil || !ok || (flt&FaultNoConverge) == 0 {
				t.Fatalf("target %v checkRootCert(%s): expected FaultNoConverge, got err=%v itemErr=%v", tgt, badCase.name, err, res[0].Err)
			}
		}
	}

	// 4c: Singular Jacobian J_u(u*) == 0 passes primal cleanly, raises FAULT_NOCONVERGE in .vjp:
	singPrimalPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "singularSolves"))
	if err != nil {
		t.Fatalf("LowerLayKernel(singularSolves): %v", err)
	}
	singVJPPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "singularSolves.vjp"))
	if err != nil {
		t.Fatalf("LowerLayKernel(singularSolves__vjp): %v", err)
	}
	cVec := makeF64Arr([]float64{1.5, -0.5, 2.0, 0.25})
	if out, err := EvalLayKernel(singPrimalPlan, []Value{cVec}); err != nil || math.Abs(out.AsF64()-3.25) > 1e-12 {
		t.Fatalf("VM singularSolves primal expected 3.25 with 0 faults, got out=%v err=%v", out, err)
	}
	if _, err := EvalLayKernel(singVJPPlan, []Value{cVec, Float64Val(1.0)}); err == nil {
		t.Fatalf("VM singularSolves.vjp expected FaultNoConverge, got nil")
	} else if flt, ok := ExtractRuntimeFault(err); !ok || (flt&FaultNoConverge) == 0 {
		t.Fatalf("VM singularSolves.vjp expected FaultNoConverge, got %v", err)
	}
	for _, tgt := range targets {
		pRes, err := EvalCompiledLayBatch(singPrimalPlan, [][]Value{{cVec}}, tgt)
		if err != nil || pRes[0].Err != nil || math.Abs(pRes[0].Val.AsF64()-3.25) > 1e-12 {
			t.Fatalf("target %v singularSolves primal failed: err=%v item=%+v", tgt, err, pRes[0])
		}
		vRes, err := EvalCompiledLayBatch(singVJPPlan, [][]Value{{cVec, Float64Val(1.0)}}, tgt)
		if flt, ok := ExtractRuntimeFault(vRes[0].Err); err != nil || !ok || (flt&FaultNoConverge) == 0 {
			t.Fatalf("target %v singularSolves.vjp expected FaultNoConverge, got err=%v itemErr=%v", tgt, err, vRes[0].Err)
		}
	}

	// 4d: Exhausted adjoint maxIters (adjMaxIt = 1) passes primal cleanly, raises FAULT_NOCONVERGE in .vjp:
	pdeIns1 := []Value{makeF64Arr(rhsVals), Float64Val(0.22), Float64Val(1e-9), IntVal(1)}
	if _, err := EvalLayKernel(pdePlan, pdeIns1); err != nil {
		t.Fatalf("VM pdeSolvesLoss primal with adjMaxIt=1 should succeed, got: %v", err)
	}
	pdeVJPIns1 := []Value{makeF64Arr(rhsVals), Float64Val(0.22), Float64Val(1e-9), IntVal(1), Float64Val(1.0)}
	if _, err := EvalLayKernel(pdeVJPPlan, pdeVJPIns1); err == nil {
		t.Fatalf("VM pdeSolvesLoss.vjp with adjMaxIt=1 expected FaultNoConverge, got nil")
	} else if flt, ok := ExtractRuntimeFault(err); !ok || (flt&FaultNoConverge) == 0 {
		t.Fatalf("VM pdeSolvesLoss.vjp(adjMaxIt=1) expected FaultNoConverge, got %v", err)
	}
	for _, tgt := range targets {
		vRes, err := EvalCompiledLayBatch(pdeVJPPlan, [][]Value{pdeVJPIns1}, tgt)
		if flt, ok := ExtractRuntimeFault(vRes[0].Err); err != nil || !ok || (flt&FaultNoConverge) == 0 {
			t.Fatalf("target %v pdeSolvesLoss.vjp(adjMaxIt=1) expected FaultNoConverge, got err=%v itemErr=%v", tgt, err, vRes[0].Err)
		}
	}

	// 5. Verify Swift 6 + Metal compilation (and live GPU execution when Metal device is accessible):
	if HasSwiftCompiler() {
		swiftDir := filepath.Join(tmpDir, "swift_solves")
		mod, err := WriteSwiftModule(c, CompileSwiftOptions{ModuleStructName: "SolvesTestKernels"}, swiftDir)
		if err != nil {
			t.Fatalf("WriteSwiftModule(solves): %v", err)
		}
		mainPath := filepath.Join(swiftDir, "Main.swift")
		mainSrc := fmt.Sprintf(`import Foundation
import Metal

@main
struct SolvesMain {
    static func main() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            print("NO_METAL_DEVICE")
            return
        }
        let k = try SolvesTestKernels(device: dev)
        let rhs: [Double] = [0.45, -0.30, 0.70, 0.15, -0.50, 0.60]
        let loss = try k.pdeSolvesLoss(rhs: rhs, beta: 0.22, resTol: 1e-9, adjMaxIt: 80)
        precondition(abs(loss - %.17g) < 1e-8, "Swift pdeSolvesLoss mismatch: \(loss)")
        let grad = try k.pdeSolvesLoss.vjp(rhs: rhs, beta: 0.22, resTol: 1e-9, adjMaxIt: 80, dOut: 1.0)
        precondition(abs(grad.beta - %.17g) < 1e-7, "Swift pdeSolvesLoss.vjp beta mismatch: \(grad.beta)")
        do {
            _ = try k.checkRootCert(uGuess: [1.0, -2.0, 3.01, 0.5], rhs: [1.0, -2.0, 3.0, 0.5], resTol: 1e-4, maxIt: 10)
            exit(1)
        } catch let f as LaminateFault {
            precondition(f.contains(.noConverge))
        }
        let sPrimal = try k.singularSolves(c: [1.5, -0.5, 2.0, 0.25])
        precondition(abs(sPrimal - 3.25) < 1e-12)
        do {
            _ = try k.singularSolves.vjp(c: [1.5, -0.5, 2.0, 0.25], dOut: 1.0)
            exit(2)
        } catch let f as LaminateFault {
            precondition(f.contains(.noConverge))
        }
        print("SOLVES_SWIFT_OK")
    }
}
`, pdeVM.AsF64(), vmGradBeta)
		if err := os.WriteFile(mainPath, []byte(mainSrc), 0644); err != nil {
			t.Fatalf("WriteFile(Main.swift): %v", err)
		}
		binPath := filepath.Join(swiftDir, "solves_swift_bin")
		cmd, err := BuildSwiftCommand(binPath, false, filepath.Join(swiftDir, mod.RuntimeFileName), filepath.Join(swiftDir, mod.SwiftFileName), mainPath)
		if err != nil {
			t.Fatalf("BuildSwiftCommand(solves): %v", err)
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("swiftc(solves) failed: %v\n%s", err, string(out))
		}
		if HasMetalDevice() {
			runOut, err := exec.Command(binPath).CombinedOutput()
			if err != nil || !strings.Contains(string(runOut), "SOLVES_SWIFT_OK") {
				t.Fatalf("Swift solves binary failed: %v\n%s", err, string(runOut))
			}
		}
	}
}

// TestSolverLoopPrimalCodegenAndGrad verifies `Solver.loop(state0, steps) { (st, k) => nextSt }`:
//  1. Both 1-param `{ st => ... }` and 2-param `{ (st, k) => ... }` closures over mixed `(I32, Buf[F64, N])` state.
//  2. `steps == 0` -> returns `state0` (`0` dispatches, `0` faults).
//  3. `steps < 0` -> raises `FAULT_OOB` across `vm`, `c`, `c-emu`, `metal`, and `swift`.
//  4. `1x` non-unrolled runtime `for`-loop codegen across C99, Metal, Swift, and Web (`loop(5)` vs `loop(500)`).
//  5. `@grad` Revolve differentiation with `G4` central-FD accuracy (`< 1e-7`), including multi-segment
//     Revolve forward replay (`steps = 20 > 16` default checkpoints) preserving exact step index `k: I32`,
//     plus multi-call `Tape` reuse.
func TestSolverLoopPrimalCodegenAndGrad(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()

	laySrc := `
package phase_loop.test

case class Loop1Out(cnt: I32, loss: F64)
case class Loop2State[N](cnt: I32, u: Buf[F64, N])

// 1-parameter closure { st => ... } with mixed (I32, Buf[F64, N]) tuple state:
@grad
kernel def loop1ParamMixed[N](u0: Buf[F64, N], decay: F64, steps: I32): F64 = {
  val (cnt, uFin) = Solver.loop((0, u0), steps) { st =>
    val (c, u) = st
    val dims = (N, 1, 1)
    val uR = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
    val uNext = u.zip(uR).map { (x, r) => decay * x + 0.15 * r + 0.1 }.toBuf
    (c + 1, uNext)
  }
  uFin.map { x => 0.5 * x * x + 0.25 * x }.sum + 0.01 * cnt
}

// 2-parameter closure { (st, k) => ... } with mixed (I32, Buf[F64, N]) tuple state,
// non-commutative k-dependent gather + weighting, and steps > 16 default Revolve checkpoints:
@grad
def loop2ParamCore[N](u0: Buf[F64, N], forcing: Buf[F64, N], alpha: F64, steps: I32): Loop2State[N] = {
  val (cnt, uFin) = Solver.loop((0, u0), steps) { (st, k) =>
    val (accK, u) = st
    val uNext = u.zip(0 until N).map { (ui, i) =>
      val fShift = forcing((i + k) % N)
      alpha * ui + (0.05 * (k + 1)) * fShift + 0.01 * accK
    }.toBuf
    (accK + k + 1, uNext)
  }
  Loop2State(cnt, uFin)
}

@grad
kernel def loop2ParamLoss[N](u0: Buf[F64, N], forcing: Buf[F64, N], alpha: F64, steps: I32): F64 = {
  val res = loop2ParamCore(u0, forcing, alpha, steps)
  res.u.zip(forcing).map { (u, f) => 0.5 * u * u + 0.3 * u * f }.sum
}

kernel def loop2ParamPrimal[N](u0: Buf[F64, N], forcing: Buf[F64, N], alpha: F64, steps: I32): (I32, Buf[F64, N]) = {
  val res = loop2ParamCore(u0, forcing, alpha, steps)
  (res.cnt, res.u)
}

kernel def reuseLoopTape[N](u0: Buf[F64, N], forcing: Buf[F64, N], alpha: F64, steps: I32): (I32, F64) = {
  val (res, tape) = loop2ParamCore.fwd(u0, forcing, alpha, steps)
  val d1 = Loop2State.Cot(u0.map { _ => 1.0 })
  val d2 = Loop2State.Cot(u0.map { _ => 2.5 })
  val g1 = loop2ParamCore.bwd(tape, d1)
  val g2 = loop2ParamCore.bwd(tape, d2)
  (res.cnt, g2.alpha - 2.5 * g1.alpha)
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "loop_pkg", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	makeF64Arr := func(xs []float64) Value {
		els := make([]Value, len(xs))
		for i, x := range xs {
			els[i] = Float64Val(x)
		}
		v, _ := TypedArrayVal(els, ScalarShape(KindFloat64))
		return v
	}

	targets := []Target{}
	if HasCCompiler() {
		targets = append(targets, TargetC, TargetCEmu)
	}
	if HasMetalDevice() {
		targets = append(targets, TargetMetal)
	}

	u0Vals := []float64{0.4, -0.2, 0.7, 0.1, -0.5}
	fVals := []float64{0.3, 0.6, -0.4, 0.2, 0.5}

	// 1. steps == 0 -> returns state0 unchanged with 0 dispatches and 0 faults:
	p2Plan, err := LowerLayKernel(c, findKernelBySel(t, c, "loop2ParamPrimal"))
	if err != nil {
		t.Fatalf("LowerLayKernel(loop2ParamPrimal): %v", err)
	}
	zeroIns := []Value{makeF64Arr(u0Vals), makeF64Arr(fVals), Float64Val(0.85), IntVal(0)}
	zeroOut, zeroStats, err := EvalLayKernelWithStats(p2Plan, zeroIns)
	if err != nil {
		t.Fatalf("VM loop2ParamPrimal(steps=0): %v", err)
	}
	if zeroStats.Dispatches != 0 {
		t.Fatalf("expected 0 GPU dispatches for steps=0, got %d", zeroStats.Dispatches)
	}
	if zeroOut.Left.I32 != 0 {
		t.Fatalf("expected count=0 for steps=0, got %d", zeroOut.Left.I32)
	}
	for i, want := range u0Vals {
		if zeroOut.Right.Elems[i].AsF64() != want {
			t.Fatalf("steps=0 element[%d] = %v, want %v", i, zeroOut.Right.Elems[i].AsF64(), want)
		}
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(p2Plan, [][]Value{zeroIns}, tgt)
		if err != nil || res[0].Err != nil || res[0].Val.Left.I32 != 0 {
			t.Fatalf("target %v loop2ParamPrimal(steps=0): err=%v item=%+v", tgt, err, res[0])
		}
	}

	// 2. steps < 0 -> FAULT_OOB across all backends (both primal and .vjp):
	negIns := []Value{makeF64Arr(u0Vals), makeF64Arr(fVals), Float64Val(0.85), IntVal(-3)}
	if _, err := EvalLayKernel(p2Plan, negIns); err == nil {
		t.Fatalf("VM loop2ParamPrimal(steps=-3): expected FaultOOB, got nil")
	} else if flt, ok := ExtractRuntimeFault(err); !ok || (flt&FaultOOB) == 0 {
		t.Fatalf("VM loop2ParamPrimal(steps=-3): expected FaultOOB, got %v", err)
	}
	lossVJPPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "loop2ParamLoss.vjp"))
	if err != nil {
		t.Fatalf("LowerLayKernel(loop2ParamLoss__vjp): %v", err)
	}
	negVJPIns := []Value{makeF64Arr(u0Vals), makeF64Arr(fVals), Float64Val(0.85), IntVal(-2), Float64Val(1.0)}
	if _, err := EvalLayKernel(lossVJPPlan, negVJPIns); err == nil {
		t.Fatalf("VM loop2ParamLoss.vjp(steps=-2): expected FaultOOB, got nil")
	} else if flt, ok := ExtractRuntimeFault(err); !ok || (flt&FaultOOB) == 0 {
		t.Fatalf("VM loop2ParamLoss.vjp(steps=-2): expected FaultOOB, got %v", err)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(p2Plan, [][]Value{negIns}, tgt)
		if flt, ok := ExtractRuntimeFault(res[0].Err); err != nil || !ok || (flt&FaultOOB) == 0 {
			t.Fatalf("target %v loop2ParamPrimal(steps=-3): expected FaultOOB, got err=%v itemErr=%v", tgt, err, res[0].Err)
		}
		vres, err := EvalCompiledLayBatch(lossVJPPlan, [][]Value{negVJPIns}, tgt)
		if flt, ok := ExtractRuntimeFault(vres[0].Err); err != nil || !ok || (flt&FaultOOB) == 0 {
			t.Fatalf("target %v loop2ParamLoss.vjp(steps=-2): expected FaultOOB, got err=%v itemErr=%v", tgt, err, vres[0].Err)
		}
	}

	// 3. Verify step index `k` (`0 .. steps-1`), multi-segment Revolve (`steps = 20 > 16`), and Tape reuse across backends:
	ins20 := []Value{makeF64Arr(u0Vals), makeF64Arr(fVals), Float64Val(0.85), IntVal(20)}
	out20, err := EvalLayKernel(p2Plan, ins20)
	if err != nil {
		t.Fatalf("VM loop2ParamPrimal(steps=20): %v", err)
	}
	// sum_{k=0}^{19} (k + 1) == 20 * 21 / 2 == 210:
	if out20.Left.I32 != 210 {
		t.Fatalf("expected sum_{k=0}^{19}(k+1) = 210, got %d", out20.Left.I32)
	}
	reusePlan, err := LowerLayKernel(c, findKernelBySel(t, c, "reuseLoopTape"))
	if err != nil {
		t.Fatalf("LowerLayKernel(reuseLoopTape): %v", err)
	}
	reuseVM, err := EvalLayKernel(reusePlan, ins20)
	if err != nil || reuseVM.Left.I32 != 210 || math.Abs(reuseVM.Right.AsF64()) > 1e-11 {
		t.Fatalf("VM reuseLoopTape failed: out=%v err=%v", reuseVM, err)
	}
	lossPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "loop2ParamLoss"))
	if err != nil {
		t.Fatalf("LowerLayKernel(loop2ParamLoss): %v", err)
	}
	loss20VM, err := EvalLayKernel(lossPlan, ins20)
	if err != nil {
		t.Fatalf("VM loop2ParamLoss(20): %v", err)
	}
	vjp20Ins := []Value{makeF64Arr(u0Vals), makeF64Arr(fVals), Float64Val(0.85), IntVal(20), Float64Val(1.0)}
	vjp20VM, err := EvalLayKernel(lossVJPPlan, vjp20Ins)
	if err != nil {
		t.Fatalf("VM loop2ParamLoss.vjp(20): %v", err)
	}
	vmGradAlpha := vjp20VM.Fields[2].AsF64()
	for _, tgt := range targets {
		rP, err := EvalCompiledLayBatch(lossPlan, [][]Value{ins20}, tgt)
		if err != nil || rP[0].Err != nil || math.Abs(rP[0].Val.AsF64()-loss20VM.AsF64()) > 1e-10 {
			t.Fatalf("target %v loop2ParamLoss(20) mismatch: err=%v item=%+v want=%v", tgt, err, rP[0], loss20VM.AsF64())
		}
		rV, err := EvalCompiledLayBatch(lossVJPPlan, [][]Value{vjp20Ins}, tgt)
		if err != nil || rV[0].Err != nil || math.Abs(rV[0].Val.Fields[2].AsF64()-vmGradAlpha) > 1e-9 {
			t.Fatalf("target %v loop2ParamLoss.vjp(20) mismatch: err=%v got=%v want=%v", tgt, err, rV[0].Val, vmGradAlpha)
		}
		rT, err := EvalCompiledLayBatch(reusePlan, [][]Value{ins20}, tgt)
		if err != nil || rT[0].Err != nil || rT[0].Val.Left.I32 != 210 || math.Abs(rT[0].Val.Right.AsF64()) > 1e-10 {
			t.Fatalf("target %v reuseLoopTape failed: err=%v item=%+v", tgt, err, rT[0])
		}
	}

	// 4. Verify G4 central-FD gradient parity (< 1e-7) for both 1-param and 2-param Solver.loop (steps = 0, 5, and 20 > 16):
	if HasCCompiler() {
		probs := []LamProblem{
			{
				ID: "loop1ParamMixed",
				Tests: []LamTestCase{
					{In: []any{toAnySlice(u0Vals), 0.78, 0}, Out: []any{}},
					{In: []any{toAnySlice(u0Vals), 0.78, 6}, Out: []any{}},
					{In: []any{toAnySlice(u0Vals), 0.78, 19}, Out: []any{}},
				},
			},
			{
				ID: "loop2ParamLoss",
				Tests: []LamTestCase{
					{In: []any{toAnySlice(u0Vals), toAnySlice(fVals), 0.85, 0}, Out: []any{}},
					{In: []any{toAnySlice(u0Vals), toAnySlice(fVals), 0.85, 5}, Out: []any{}},
					{In: []any{toAnySlice(u0Vals), toAnySlice(fVals), 0.85, 20}, Out: []any{}},
				},
			},
		}
		gradRes, err := VerifyLamCorpusGrad(c, probs, false, activeGradBackend())
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad(Solver.loop): %v (results=%+v)", err, gradRes)
		}
		for _, gr := range gradRes {
			if gr.MaxRelErr >= 1e-7 {
				t.Fatalf("expected G4 MaxRelErr < 1e-7 on %s, got %g (%+v)", gr.ProblemID, gr.MaxRelErr, gr)
			}
			t.Logf("G4 PASS %s: MaxRelErr=%g", gr.ProblemID, gr.MaxRelErr)
		}
	}

	// 5. Verify 1x non-unrolled runtime `for` loop codegen across C99, Metal, Swift, and Web (`5` steps vs `500` steps):
	makeFixedLoopCorpus := func(kSteps int) *ast.Corpus {
		src := fmt.Sprintf(`
package loop.codegen
kernel def runLoop[N](u0: Buf[F64, N], scale: F64): Buf[F64, N] = {
  Solver.loop(u0, %d) { (u, k) =>
    val dims = (N, 1, 1)
    val uL = u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
    u.zip(uL).map { (a, b) => scale * a + 0.1 * b + 0.01 * k }.toBuf
  }
}
`, kSteps)
		cc, err := ast.ParseScalaLay(src)
		if err != nil {
			t.Fatalf("ParseScalaLay(kSteps=%d): %v", kSteps, err)
		}
		return cc
	}
	c5 := makeFixedLoopCorpus(5)
	c500 := makeFixedLoopCorpus(500)
	p5, err := LowerLayKernel(c5, c5.Kernels[0])
	if err != nil {
		t.Fatalf("LowerLayKernel(c5): %v", err)
	}
	p500, err := LowerLayKernel(c500, c500.Kernels[0])
	if err != nil {
		t.Fatalf("LowerLayKernel(c500): %v", err)
	}
	ck5, err := CompileLayPlan(p5, TargetC, "run_loop_5")
	if err != nil {
		t.Fatalf("CompileLayPlan(c5, C): %v", err)
	}
	ck500, err := CompileLayPlan(p500, TargetC, "run_loop_500")
	if err != nil {
		t.Fatalf("CompileLayPlan(c500, C): %v", err)
	}
	if !strings.Contains(ck500.Source, "for (int32_t _ev") {
		t.Fatalf("expected runtime C99 for-loop in Solver.loop codegen:\n%s", ck500.Source)
	}
	if diff := len(ck500.Source) - len(ck5.Source); diff > 32 || diff < -32 {
		t.Fatalf("expected 1x non-unrolled C99 code size for 5 vs 500 steps, got len(5)=%d len(500)=%d", len(ck5.Source), len(ck500.Source))
	}
	mk5, err := CompileLayPlan(p5, TargetMetal, "run_loop_5")
	if err != nil {
		t.Fatalf("CompileLayPlan(c5, Metal): %v", err)
	}
	mk500, err := CompileLayPlan(p500, TargetMetal, "run_loop_500")
	if err != nil {
		t.Fatalf("CompileLayPlan(c500, Metal): %v", err)
	}
	if len(mk500.StageNames) != 1 || len(mk500.StageNames) != len(mk5.StageNames) {
		t.Fatalf("expected 1x Metal shader count for 500-step Solver.loop, got %d (5-step: %d)", len(mk500.StageNames), len(mk5.StageNames))
	}
	sw5, err := CompileSwiftModule(c5, CompileSwiftOptions{ModuleStructName: "LoopCodegen"})
	if err != nil {
		t.Fatalf("CompileSwiftModule(c5): %v", err)
	}
	sw500, err := CompileSwiftModule(c500, CompileSwiftOptions{ModuleStructName: "LoopCodegen"})
	if err != nil {
		t.Fatalf("CompileSwiftModule(c500): %v", err)
	}
	if diff := len(sw500.SwiftSource) - len(sw5.SwiftSource); diff > 32 || diff < -32 {
		t.Fatalf("expected 1x non-unrolled Swift code size for 5 vs 500 steps, got len(5)=%d len(500)=%d", len(sw5.SwiftSource), len(sw500.SwiftSource))
	}

	// 6. Verify Web bundle compilation (including @grad .fwd/.bwd for Solver.loop!) and Swift+Metal execution:
	webDir := filepath.Join(tmpDir, "web_loop")
	wb, err := WriteWebBundle([]*ast.Corpus{c}, CompileWebOptions{
		BundleName:  "loop_bundle",
		BuildPlugin: HasCCompiler() && runtime.GOOS == "darwin",
	}, webDir)
	if err != nil {
		t.Fatalf("WriteWebBundle(Solver.loop): %v", err)
	}
	if !strings.Contains(wb.RegistryObjCSource, "for (int32_t _evIt = 0; _evIt < _evSteps; _evIt++)") {
		t.Fatalf("expected runtime ObjC for-loop for Solver.loop in Web bundle")
	}

	if HasSwiftCompiler() {
		swiftDir := filepath.Join(tmpDir, "swift_loop")
		mod, err := WriteSwiftModule(c, CompileSwiftOptions{ModuleStructName: "LoopTestKernels"}, swiftDir)
		if err != nil {
			t.Fatalf("WriteSwiftModule(loop): %v", err)
		}
		mainPath := filepath.Join(swiftDir, "Main.swift")
		mainSrc := fmt.Sprintf(`import Foundation
import Metal

@main
struct LoopMain {
    static func main() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            print("NO_METAL_DEVICE")
            return
        }
        let k = try LoopTestKernels(device: dev)
        let u0: [Double] = [0.4, -0.2, 0.7, 0.1, -0.5]
        let f: [Double]  = [0.3, 0.6, -0.4, 0.2, 0.5]
        let (c0, z0) = try k.loop2ParamPrimal(u0: u0, forcing: f, alpha: 0.85, steps: 0)
        precondition(c0 == 0 && z0 == u0)
        do {
            _ = try k.loop2ParamPrimal(u0: u0, forcing: f, alpha: 0.85, steps: -3)
            exit(1)
        } catch let flt as LaminateFault {
            precondition(flt.contains(.oob))
        }
        let (c20, _) = try k.loop2ParamPrimal(u0: u0, forcing: f, alpha: 0.85, steps: 20)
        precondition(c20 == 210)
        let loss20 = try k.loop2ParamLoss(u0: u0, forcing: f, alpha: 0.85, steps: 20)
        precondition(abs(loss20 - %.17g) < 1e-9)
        let g20 = try k.loop2ParamLoss.vjp(u0: u0, forcing: f, alpha: 0.85, steps: 20, dOut: 1.0)
        precondition(abs(g20.alpha - %.17g) < 1e-8)
        let (rc, rdiff) = try k.reuseLoopTape(u0: u0, forcing: f, alpha: 0.85, steps: 20)
        precondition(rc == 210 && abs(rdiff) < 1e-10)
        print("LOOP_SWIFT_OK")
    }
}
`, loss20VM.AsF64(), vmGradAlpha)
		if err := os.WriteFile(mainPath, []byte(mainSrc), 0644); err != nil {
			t.Fatalf("WriteFile(Main.swift): %v", err)
		}
		binPath := filepath.Join(swiftDir, "loop_swift_bin")
		cmd, err := BuildSwiftCommand(binPath, false, filepath.Join(swiftDir, mod.RuntimeFileName), filepath.Join(swiftDir, mod.SwiftFileName), mainPath)
		if err != nil {
			t.Fatalf("BuildSwiftCommand(loop): %v", err)
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("swiftc(loop) failed: %v\n%s", err, string(out))
		}
		if HasMetalDevice() {
			runOut, err := exec.Command(binPath).CombinedOutput()
			if err != nil || !strings.Contains(string(runOut), "LOOP_SWIFT_OK") {
				t.Fatalf("Swift loop binary failed: %v\n%s", err, string(runOut))
			}
		}
	}
}
