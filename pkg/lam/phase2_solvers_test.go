package lam

import (
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func toAnySlice(xs []float64) []any {
	out := make([]any, len(xs))
	for i, x := range xs {
		out[i] = x
	}
	return out
}

// TestPhase2LuSolvePrimalGradAndFaults verifies `Solver.luSolve` end-to-end across VM, C99, c-emu, and Metal:
//   - Direct `Buf2D[F64, N, N]` solve with row pivoting + `@grad` (`fwd`/`bwd`/`vjp`) checked by central FD (G4)
//   - Matrix-free fused `tabulate2d` + `Solver.luSolve` BEM solve + `@grad` verifying ZERO N*N dA buffer allocated
//   - Multi-call read-only `Tape` reuse (`fwd` once + two `bwd` calls with distinct seeds)
//   - Empty `N == 0` uniform zero-fault behavior (§4.2)
//   - Singular matrix -> `FAULT_NOCONVERGE` and `NaN` -> `FAULT_NONFINITE` parity across backends (G6)
func TestPhase2LuSolvePrimalGradAndFaults(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package phase2.lu

@grad
kernel def directLu[N](a: Buf2D[F64, N, N], b: Buf[F64, N]): Buf[F64, N] = {
  Solver.luSolve(a, b)
}

@grad
def bemSolveCore[N](pts: Buf[F64, N], rhs: Buf[F64, N], reg: F64): F64 = {
  val aMat = pts.tabulate2d(pts) { (xi, xj) =>
    val d = xi - xj
    1.0 / (d * d + reg) + select(d == 0.0, 2.5, 0.0)
  }
  val phi = Solver.luSolve(aMat, rhs)
  phi.zip(rhs).map { (p, r) => p * r }.sum
}

@grad
kernel def bemSolve[N](pts: Buf[F64, N], rhs: Buf[F64, N], reg: F64): F64 = {
  bemSolveCore(pts, rhs, reg)
}

kernel def reuseLuTape[N](pts: Buf[F64, N], rhs: Buf[F64, N], reg: F64): (F64, F64) = {
  val (out, tape) = bemSolveCore.fwd(pts, rhs, reg)
  val g1 = bemSolveCore.bwd(tape, 1.0)
  val g2 = bemSolveCore.bwd(tape, 2.5)
  (out, g2.reg - 2.5 * g1.reg)
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "lu_test", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	// Verify `lam grad` prints clean `@synthesized` cached-LU AD (`Solver.luFactor` & `Solver.luSolveFactored`)
	// and that `bemSolve.bwd` fuses `-lambda(i)*x(j)` matrix-free without materializing an N*N `dluA` buffer!
	gradDump, err := FormatScalaSynthesizedGrad(c, "bemSolve")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(bemSolve): %v", err)
	}
	if !strings.Contains(gradDump, "Solver.luFactor") || !strings.Contains(gradDump, "Solver.luSolveFactored") {
		t.Fatalf("expected cached-LU ops in bemSolve grad dump:\n%s", gradDump)
	}
	if strings.Contains(gradDump, "dluA") {
		t.Fatalf("expected matrix-free tabulate2d+luSolve fusion (no dluA N*N buffer), got:\n%s", gradDump)
	}
	// Fourth-review Finding 1: verify `Solver.luFactor` and `Solver.luSolveFactored` (as printed by `lam grad`)
	// parse, Pass-1 typecheck, lower, and execute cleanly in `.lay` source!
	{
		pastedSrc := `
package phase2.lu_pasted

kernel def bemSolve[N](pts: Buf[F64, N], rhs: Buf[F64, N], reg: F64): F64 = {
  val aMat = pts.tabulate2d(pts) { (xi, xj) =>
    val d = xi - xj
    1.0 / (d * d + reg) + select(d == 0.0, 2.5, 0.0)
  }
  val phi = Solver.luSolve(aMat, rhs)
  phi.zip(rhs).map { (p, r) => p * r }.sum
}

kernel def factoredRoundTrip[N](pts: Buf[F64, N], rhs: Buf[F64, N], reg: F64): (Buf[F64, N], Buf[F64, N]) = {
  val aMat = pts.tabulate2d(pts) { (xi, xj) =>
    val d = xi - xj
    1.0 / (d * d + reg) + select(d == 0.0, 2.5, 0.0)
  }
  val (lu, piv) = Solver.luFactor(aMat)
  val xPrimal = Solver.luSolveFactored(lu, piv, rhs, false)
  val xAdj = Solver.luSolveFactored(lu, piv, xPrimal, true)
  (xPrimal, xAdj)
}
`
		pastedPath := writeScalaPackageFiles(t, tmpDir, "lu_pasted", "", pastedSrc)
		cPasted, err := ast.LoadCorpusFile(pastedPath)
		if err != nil {
			t.Fatalf("parsing Solver.luFactor/luSolveFactored failed LoadCorpusFile: %v", err)
		}
		rtPlan, err := LowerLayKernel(cPasted, findKernelBySel(t, cPasted, "factoredRoundTrip"))
		if err != nil {
			t.Fatalf("LowerLayKernel(factoredRoundTrip): %v", err)
		}
		mkF64 := func(xs []float64) Value {
			els := make([]Value, len(xs))
			for i, x := range xs {
				els[i] = Float64Val(x)
			}
			v, _ := TypedArrayVal(els, ScalarShape(KindFloat64))
			return v
		}
		testIns := []Value{mkF64([]float64{-1.2, -0.4, 0.3, 1.1}), mkF64([]float64{0.8, -0.5, 1.0, -0.2}), Float64Val(0.4)}
		rtOut, err := EvalLayKernel(rtPlan, testIns)
		if err != nil {
			t.Fatalf("VM factoredRoundTrip: %v", err)
		}
		// Verify `Solver.luSolve` primal matches `Solver.luFactor` + `Solver.luSolveFactored(..., false)`!
		bemPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "bemSolve"))
		if err != nil {
			t.Fatalf("LowerLayKernel(bemSolve): %v", err)
		}
		bemOut, err := EvalLayKernel(bemPlan, testIns)
		if err != nil {
			t.Fatalf("VM bemSolve: %v", err)
		}
		dot := 0.0
		for i, r := range []float64{0.8, -0.5, 1.0, -0.2} {
			dot += rtOut.Left.Elems[i].AsF64() * r
		}
		if math.Abs(dot-bemOut.AsF64()) > 1e-13 {
			t.Fatalf("factoredRoundTrip dot=%.15g, want bemSolve=%.15g", dot, bemOut.AsF64())
		}
	}

	// 1. Direct LU solve (4x4 with zero on diagonal requiring row pivoting):
	aMatVals := []float64{
		0.0, 2.0, 1.0, -1.0,
		3.0, -1.0, 2.0, 1.0,
		1.0, 4.0, -2.0, 3.0,
		2.0, 1.0, 3.0, -2.0,
	}
	bVecVals := []float64{1.5, -2.0, 4.25, 0.75}
	makeF64Arr := func(xs []float64) Value {
		els := make([]Value, len(xs))
		for i, x := range xs {
			els[i] = Float64Val(x)
		}
		v, _ := TypedArrayVal(els, ScalarShape(KindFloat64))
		return v
	}

	directKD := findKernelBySel(t, c, "directLu")
	directPlan, err := LowerLayKernel(c, directKD)
	if err != nil {
		t.Fatalf("LowerLayKernel(directLu): %v", err)
	}
	directIns := []Value{makeF64Arr(aMatVals), makeF64Arr(bVecVals)}
	vmX, err := EvalLayKernel(directPlan, directIns)
	if err != nil {
		t.Fatalf("VM directLu: %v", err)
	}
	for i := 0; i < 4; i++ {
		ax := 0.0
		for j := 0; j < 4; j++ {
			ax += aMatVals[i*4+j] * vmX.Elems[j].AsF64()
		}
		if math.Abs(ax-bVecVals[i]) > 1e-13 {
			t.Fatalf("VM directLu residual row %d: got %.15g, want %.15g", i, ax, bVecVals[i])
		}
	}

	targets := []Target{}
	if HasCCompiler() {
		targets = append(targets, TargetC, TargetCEmu)
	}
	if HasMetalDevice() {
		targets = append(targets, TargetMetal)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(directPlan, [][]Value{directIns, directIns}, tgt)
		if err != nil || res[0].Err != nil || res[1].Err != nil {
			t.Fatalf("target %v directLu: err=%v r0=%v r1=%v", tgt, err, res[0].Err, res[1].Err)
		}
		for i := 0; i < 4; i++ {
			v0 := res[0].Val.Elems[i].AsF64()
			v1 := res[1].Val.Elems[i].AsF64()
			if math.Float64bits(v0) != math.Float64bits(v1) {
				t.Fatalf("target %v directLu failed G5 repeat determinism at [%d]", tgt, i)
			}
			if math.Abs(v0-vmX.Elems[i].AsF64()) > 1e-14 {
				t.Fatalf("target %v directLu[%d]: got %.15g, want %.15g", tgt, i, v0, vmX.Elems[i].AsF64())
			}
		}
	}

	// 2. Exhaustive G4 central-FD gradient checks on BOTH `directLu` (direct Buf2D) and `bemSolve` (matrix-free fused)!
	probs := []LamProblem{
		{
			ID: "directLu",
			Tests: []LamTestCase{{
				In:  []any{toAnySlice(aMatVals), toAnySlice(bVecVals)},
				Out: []any{},
			}},
		},
		{
			ID: "bemSolve",
			Tests: []LamTestCase{{
				In:  []any{toAnySlice([]float64{-1.2, -0.4, 0.1, 0.7, 1.4}), toAnySlice([]float64{1.0, -0.5, 0.8, 0.3, -1.1}), 0.35},
				Out: []any{},
			}},
		},
	}
	if HasCCompiler() {
		gradRes, err := VerifyLamCorpusGrad(c, probs, false, activeGradBackend())
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad: %v (results=%+v)", err, gradRes)
		}
		for _, gr := range gradRes {
			t.Logf("G4 PASS %+v", gr)
		}
	}

	// Verify `bemSolve.bwd` compiled plan has NO intermediate N*N buffer (only lu: N*N from tape, NO dA N*N)!
	bemBwdKD := findKernelBySel(t, c, "bemSolve.bwd")
	bemBwdPlan, err := LowerLayKernel(c, bemBwdKD)
	if err != nil {
		t.Fatalf("LowerLayKernel(bemSolve.bwd): %v", err)
	}
	for _, bid := range bemBwdPlan.BufOrder {
		meta := bemBwdPlan.Bufs[bid]
		if !meta.IsInput && !meta.IsOutput && len(meta.Dim.Atoms) >= 2 {
			t.Fatalf("bemSolve.bwd unexpectedly allocated intermediate 2D buffer %s (%s[%s])!", bid, meta.ElemShape.String(), meta.Dim.Display())
		}
	}

	// 3. Multi-call read-only Tape reuse test (`reuseLuTape`):
	reuseKD := findKernelBySel(t, c, "reuseLuTape")
	reusePlan, err := LowerLayKernel(c, reuseKD)
	if err != nil {
		t.Fatalf("LowerLayKernel(reuseLuTape): %v", err)
	}
	reuseIns := []Value{makeF64Arr([]float64{-1.0, 0.0, 1.0}), makeF64Arr([]float64{1.0, 2.0, -0.5}), Float64Val(0.4)}
	reuseOut, err := EvalLayKernel(reusePlan, reuseIns)
	if err != nil {
		t.Fatalf("VM reuseLuTape: %v", err)
	}
	if math.Abs(reuseOut.Right.AsF64()) > 1e-13 {
		t.Fatalf("reuseLuTape linearity diff=%.3e, want 0", reuseOut.Right.AsF64())
	}

	// 4. Empty N == 0 uniform zero-fault behavior (§4.2):
	emptyIns := []Value{makeF64Arr(nil), makeF64Arr(nil)}
	emptyVM, err := EvalLayKernelWithDims(directPlan, map[string]int{"N": 0}, emptyIns)
	if err != nil {
		t.Fatalf("VM directLu(N=0): %v", err)
	}
	if len(emptyVM.Elems) != 0 {
		t.Fatalf("VM directLu(N=0) len=%d, want 0", len(emptyVM.Elems))
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatchWithDims(directPlan, []map[string]int{{"N": 0}}, [][]Value{emptyIns}, tgt)
		if err != nil || res[0].Err != nil || len(res[0].Val.Elems) != 0 {
			t.Fatalf("target %v directLu(N=0): err=%v itemErr=%v len=%d", tgt, err, res[0].Err, len(res[0].Val.Elems))
		}
	}

	// 5. G6 Fault parity: singular matrix -> FAULT_NOCONVERGE; NaN -> FAULT_NONFINITE across VM, C, c-emu, Metal!
	singIns := []Value{makeF64Arr([]float64{1, 2, 2, 4}), makeF64Arr([]float64{1, 2})}
	_, errVM := EvalLayKernel(directPlan, singIns)
	if flt, ok := ExtractRuntimeFault(errVM); !ok || (flt&FaultNoConverge) == 0 {
		t.Fatalf("VM singular luSolve: expected FaultNoConverge, got %v", errVM)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(directPlan, [][]Value{singIns}, tgt)
		if flt, ok := ExtractRuntimeFault(res[0].Err); err != nil || !ok || (flt&FaultNoConverge) == 0 {
			t.Fatalf("target %v singular luSolve: expected FaultNoConverge, got err=%v itemErr=%v", tgt, err, res[0].Err)
		}
	}

	nanIns := []Value{makeF64Arr([]float64{1, 0, 0, 1}), makeF64Arr([]float64{math.NaN(), 1})}
	_, errVM = EvalLayKernel(directPlan, nanIns)
	if flt, ok := ExtractRuntimeFault(errVM); !ok || (flt&FaultNonFinite) == 0 {
		t.Fatalf("VM NaN luSolve: expected FaultNonFinite, got %v", errVM)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(directPlan, [][]Value{nanIns}, tgt)
		if flt, ok := ExtractRuntimeFault(res[0].Err); err != nil || !ok || (flt&FaultNonFinite) == 0 {
			t.Fatalf("target %v NaN luSolve: expected FaultNonFinite, got err=%v itemErr=%v", tgt, err, res[0].Err)
		}
	}
}

func findKernelBySel(t *testing.T, c *ast.Corpus, sel string) ast.KernelDecl {
	t.Helper()
	for _, kd := range c.Kernels {
		if kd.Selector == sel {
			return kd
		}
	}
	t.Fatalf("kernel %q not found in corpus", sel)
	return ast.KernelDecl{}
}

// TestPhase2KrylovPCGAndBiCGSTAB verifies `Solver.pcg` (SPD) and `Solver.bicgstab` (nonsymmetric)
// end-to-end across VM, C99, c-emu, and Metal:
//   - Matrix-free SPD PCG with Jacobi preconditioning + G4 central-FD `@grad` (0 Krylov steps taped)
//   - Nonsymmetric BiCGSTAB with `reduce2d` matvec AND nonsymmetric preconditioner (exercising synthesized
//     linear vector transposes `operatorT` and `precondT` with GradZero wrt preconditioner params) + G4 `@grad`
//   - Mixed-precision `Buf[F32, N]` PCG solve (`F64` inner products)
//   - Empty `N == 0` (0 faults) and `maxIters` exhaustion (`FAULT_NOCONVERGE` parity across all backends)
func TestPhase2KrylovPCGAndBiCGSTAB(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package phase2.krylov

// SPD periodic stencil matrix-free PCG with Jacobi preconditioner and active operator parameters (diag, coup).
@grad
kernel def pcgSpd[N](
  diag: Buf[F64, N],
  rhs:  Buf[F64, N],
  coup: F64,
  maxIt: I32,
): F64 = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  val x = Solver.pcg(rhs, x0, 1e-11, maxIt)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) =>
        dv._1 * dv._2 - coup * (lr._1 + lr._2)
      }.toBuf
    },
    precond = { r =>
      r.zip(diag).map { (ri, di) => ri / di }.toBuf
    },
  )
  x.zip(rhs).map { (xi, bi) => xi * bi }.sum
}

// Nonsymmetric BiCGSTAB with dense reduce2d matvec and a nonsymmetric 2-tap shift3d preconditioner
// whose parameter preBias must have exact 0 gradient (GradZero) while pts, alpha, and rhs get exact G4 gradients!
@grad
kernel def bicgstabNonsym[N](
  pts:     Buf[F64, N],
  rhs:     Buf[F64, N],
  alpha:   F64,
  preBias: F64,
): F64 = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  val idx = (0 until N).toBuf
  val rowPairs = pts.zip(idx)
  val x = Solver.bicgstab(rhs, x0, 1e-11, 80)(
    operator = { v =>
      val colTriples = pts.zip(idx).zip(v)
      rowPairs.reduce2d(colTriples, 0.0) { (rp, ct) =>
        val (di, i) = rp
        val ((dj, j), vj) = ct
        val aij = select(i == j, 4.0 + di * di, alpha * (di - dj + 0.35) / ((di - dj) * (di - dj) + 1.0))
        aij * vj
      }
    },
    precond = { r =>
      val rNext = r.shift3d(dims, (1, 0, 0), Halo.Periodic)
      r.zip(rNext).zip(pts).map { (rr, di) =>
        val d = 4.0 + di * di
        (rr._1 + preBias * rr._2) / d
      }.toBuf
    },
  )
  x.map { xi => xi * xi }.sum
}

// F32 matrix-free PCG verifying mixed-precision F64 inner products + F32 buffers across all 4 backends:
kernel def pcgF32[N](diag: Buf[F32, N], rhs: Buf[F32, N]): Buf[F32, N] = {
  val x0 = rhs.map { _ => 0.0f }
  Solver.pcg(rhs, x0, 1e-5d, 60)(
    operator = { v =>
      (0 until N).map { i =>
        val iL = select(i == 0, N - 1, i - 1)
        val iR = select(i == N - 1, 0, i + 1)
        diag(i) * v(i) - 0.25f * (v(iL) + v(iR))
      }.toBuf
    },
    precond = { r => r.zip(diag).map { (ri, di) => ri / di }.toBuf },
  )
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "krylov_test", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	// Verify `lam grad` prints clean `@synthesized` adjoints using `Solver.pcg` / `Solver.bicgstab`:
	gradDump, err := FormatScalaSynthesizedGrad(c, "bicgstabNonsym")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(bicgstabNonsym): %v", err)
	}
	if !strings.Contains(gradDump, "Solver.bicgstab") {
		t.Fatalf("expected Solver.bicgstab in bicgstabNonsym grad dump:\n%s", gradDump)
	}

	makeF64Arr := func(xs []float64) Value {
		els := make([]Value, len(xs))
		for i, x := range xs {
			els[i] = Float64Val(x)
		}
		v, _ := TypedArrayVal(els, ScalarShape(KindFloat64))
		return v
	}
	makeF32Arr := func(xs []float32) Value {
		els := make([]Value, len(xs))
		for i, x := range xs {
			els[i] = FloatVal(x)
		}
		v, _ := TypedArrayVal(els, ScalarShape(KindFloat))
		return v
	}

	targets := []Target{}
	if HasCCompiler() {
		targets = append(targets, TargetC, TargetCEmu)
	}
	if HasMetalDevice() {
		targets = append(targets, TargetMetal)
	}

	// 1. Check PCG primal parity + G5 repeat determinism across VM, C99, c-emu, Metal:
	diagVals := []float64{4.2, 5.1, 3.8, 4.9, 6.0, 4.5}
	rhsVals := []float64{1.2, -0.7, 2.3, -1.5, 0.9, 1.8}
	pcgKD := findKernelBySel(t, c, "pcgSpd")
	pcgPlan, err := LowerLayKernel(c, pcgKD)
	if err != nil {
		t.Fatalf("LowerLayKernel(pcgSpd): %v", err)
	}
	pcgIns := []Value{makeF64Arr(diagVals), makeF64Arr(rhsVals), Float64Val(0.45), IntVal(50)}
	vmPcg, err := EvalLayKernel(pcgPlan, pcgIns)
	if err != nil {
		t.Fatalf("VM pcgSpd: %v", err)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(pcgPlan, [][]Value{pcgIns, pcgIns}, tgt)
		if err != nil || res[0].Err != nil || res[1].Err != nil {
			t.Fatalf("target %v pcgSpd: err=%v r0=%v r1=%v", tgt, err, res[0].Err, res[1].Err)
		}
		if math.Float64bits(res[0].Val.AsF64()) != math.Float64bits(res[1].Val.AsF64()) {
			t.Fatalf("target %v pcgSpd failed G5 determinism", tgt)
		}
		if math.Abs(res[0].Val.AsF64()-vmPcg.AsF64()) > 1e-10 {
			t.Fatalf("target %v pcgSpd: got %.15g, want %.15g", tgt, res[0].Val.AsF64(), vmPcg.AsF64())
		}
	}

	// 2. Check F32 PCG across all 4 backends:
	pcgF32KD := findKernelBySel(t, c, "pcgF32")
	pcgF32Plan, err := LowerLayKernel(c, pcgF32KD)
	if err != nil {
		t.Fatalf("LowerLayKernel(pcgF32): %v", err)
	}
	f32Ins := []Value{makeF32Arr([]float32{4, 5, 4, 6}), makeF32Arr([]float32{1, -2, 3, -1})}
	vmF32, err := EvalLayKernel(pcgF32Plan, f32Ins)
	if err != nil {
		t.Fatalf("VM pcgF32: %v", err)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(pcgF32Plan, [][]Value{f32Ins}, tgt)
		if err != nil || res[0].Err != nil {
			t.Fatalf("target %v pcgF32: err=%v itemErr=%v", tgt, err, res[0].Err)
		}
		for i := range vmF32.Elems {
			if math.Abs(res[0].Val.Elems[i].AsF64()-vmF32.Elems[i].AsF64()) > 1e-4 {
				t.Fatalf("target %v pcgF32[%d]: got %g, want %g", tgt, i, res[0].Val.Elems[i].AsF64(), vmF32.Elems[i].AsF64())
			}
		}
	}

	// 3. Exhaustive G4 central-FD `@grad` checks on BOTH `pcgSpd` and `bicgstabNonsym` across all backends!
	probs := []LamProblem{
		{
			ID: "pcgSpd",
			Tests: []LamTestCase{{
				In:  []any{toAnySlice(diagVals), toAnySlice(rhsVals), 0.45, 50},
				Out: []any{},
			}},
		},
		{
			ID: "bicgstabNonsym",
			Tests: []LamTestCase{{
				In:  []any{toAnySlice([]float64{-1.1, -0.3, 0.4, 1.2, 1.9}), toAnySlice([]float64{1.0, -0.8, 1.5, -0.4, 0.7}), 0.4, 0.12},
				Out: []any{},
			}},
		},
	}
	if HasCCompiler() {
		gradRes, err := VerifyLamCorpusGrad(c, probs, false, activeGradBackend())
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad(Krylov): %v (results=%+v)", err, gradRes)
		}
		for _, gr := range gradRes {
			t.Logf("G4 PASS %+v", gr)
		}
	}

	// 4. Empty N == 0 (0 faults) and maxIters == 1 exhaustion -> FAULT_NOCONVERGE parity across all backends:
	emptyIns := []Value{makeF64Arr(nil), makeF64Arr(nil), Float64Val(0.45), IntVal(50)}
	if _, err := EvalLayKernelWithDims(pcgPlan, map[string]int{"N": 0}, emptyIns); err != nil {
		t.Fatalf("VM pcgSpd(N=0): %v", err)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatchWithDims(pcgPlan, []map[string]int{{"N": 0}}, [][]Value{emptyIns}, tgt)
		if err != nil || res[0].Err != nil {
			t.Fatalf("target %v pcgSpd(N=0): err=%v itemErr=%v", tgt, err, res[0].Err)
		}
	}

	noConvIns := []Value{makeF64Arr(diagVals), makeF64Arr(rhsVals), Float64Val(0.45), IntVal(1)}
	_, errVM := EvalLayKernel(pcgPlan, noConvIns)
	if flt, ok := ExtractRuntimeFault(errVM); !ok || (flt&FaultNoConverge) == 0 {
		t.Fatalf("VM pcgSpd(maxIt=1): expected FaultNoConverge, got %v", errVM)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(pcgPlan, [][]Value{noConvIns}, tgt)
		if flt, ok := ExtractRuntimeFault(res[0].Err); err != nil || !ok || (flt&FaultNoConverge) == 0 {
			t.Fatalf("target %v pcgSpd(maxIt=1): expected FaultNoConverge, got err=%v itemErr=%v", tgt, err, res[0].Err)
		}
	}
}

// TestPhase2ConvergeAndRankineEquilibrium verifies `Solver.converge` and its Implicit-Function-Theorem
// `@grad` across VM, C99, c-emu, and Metal on:
//   1. Coupled 2-DOF `Attitude(sinkage, trim)` fixed-point loop containing a nested `tabulate2d` + `Solver.luSolve`
//      (the exact M2 `rankine_fs` equilibrium architecture from `docs/roadmap.md` §7!)
//   2. Nonlinear vector fixed-point `Buf[F64, N]` with `shift3d` coupling
//   3. Multi-buffer container `PairState[N](u, v)` fixed-point solve
//   4. Non-convergence (`maxIters=1`) -> `FAULT_NOCONVERGE` parity across all backends (G6)
func TestPhase2ConvergeAndRankineEquilibrium(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package phase2.conv

case class Attitude(sinkage: F64, trim: F64)
case class PairState[N](u: Buf[F64, N], v: Buf[F64, N])

// M2 Rankine-style coupled 2-DOF Attitude equilibrium with nested tabulate2d + Solver.luSolve inside Solver.converge:
// Note: relaxation factor 0.55 makes J_x != 0 at x* so the IFT linear solve (I - J_x^T) lambda = dX* is non-trivial!
@grad
kernel def rankineEq[N](
  panels: Buf[F64, N],
  load:   Buf[F64, N],
  stiff:  F64,
  maxIt:  I32,
): F64 = {
  val att0 = Attitude(0.0, 0.0)
  val eq = Solver.converge(att0, 1e-11, maxIt) { att =>
    val aMat = panels.tabulate2d(panels) { (xi, xj) =>
      val d = xi - xj
      val zShift = 0.4 + 0.15 * att.sinkage + 0.1 * att.trim * xi
      1.0 / (d * d + zShift * zShift + 0.5) + select(d == 0.0, 3.0, 0.0)
    }
    val rhs = load.zip(panels).map { (l, x) => l + 0.2 * att.sinkage - 0.15 * att.trim * x }.toBuf
    val phi = Solver.luSolve(aMat, rhs)
    val lift = phi.sum
    val mom  = phi.zip(panels).map { (p, x) => p * x }.sum
    val sTarget = lift / stiff
    val tTarget = mom / (stiff * 1.5)
    val sNext = att.sinkage + 0.55 * (sTarget - att.sinkage)
    val tNext = att.trim + 0.55 * (tTarget - att.trim)
    val ds = sNext - att.sinkage
    val dt = tNext - att.trim
    val relRes = (ds * ds + dt * dt).sqrt / (1.0 + (sNext * sNext + tNext * tNext).sqrt)
    (Attitude(sNext, tNext), relRes)
  }
  eq.sinkage * eq.sinkage + 2.0 * eq.trim * eq.trim + 0.5 * eq.sinkage * eq.trim
}

// Nonlinear vector fixed-point on Buf[F64, N]: u* = 0.2 * (uL + uR) + rhs - 0.08 * u*^2
@grad
kernel def nonlinearVecConv[N](rhs: Buf[F64, N], beta: F64): F64 = {
  val u0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  val uStar = Solver.converge(u0, 1e-11, 80) { u =>
    val uL = u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
    val uR = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
    val uNext = u.zip(rhs).zip(uL.zip(uR)).map { (ur, lr) =>
      val (ui, bi) = ur
      val (li, ri) = lr
      0.5 * ui + 0.5 * (beta * (li + ri) + bi - 0.08 * ui * ui)
    }.toBuf
    val diffSq = uNext.zip(u).map { (a, b) => (a - b) * (a - b) }.sum
    val normSq = uNext.map { a => a * a }.sum
    val relRes = diffSq.sqrt / (1.0 + normSq.sqrt)
    (uNext, relRes)
  }
  uStar.map { x => x * x * 0.5 + x }.sum
}

// Multi-buffer container state PairState[N] fixed-point solve:
@grad
kernel def containerConv[N](a: Buf[F64, N], b: Buf[F64, N], coup: F64): F64 = {
  val s0 = PairState(a.map { _ => 0.0 }, b.map { _ => 0.0 })
  val sStar = Solver.converge(s0, 1e-11, 80) { s =>
    val uNext = s.u.zip(s.v).zip(a).map { (uv, ai) =>
      0.4 * uv._1 + 0.6 * (ai + coup * uv._2)
    }.toBuf
    val vNext = s.u.zip(s.v).zip(b).map { (uv, bi) =>
      0.4 * uv._2 + 0.6 * (bi - coup * uv._1)
    }.toBuf
    val dU = uNext.zip(s.u).map { (x, y) => (x - y) * (x - y) }.sum
    val dV = vNext.zip(s.v).map { (x, y) => (x - y) * (x - y) }.sum
    val relRes = (dU + dV).sqrt
    (PairState(uNext, vNext), relRes)
  }
  sStar.u.zip(sStar.v).map { (ui, vi) => ui * ui + vi * vi }.sum
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "conv_test", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	// Verify `lam grad` prints clean `@synthesized` IFT adjoint using `Solver.bicgstab` and `Solver.luFactor`:
	gradDump, err := FormatScalaSynthesizedGrad(c, "rankineEq")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(rankineEq): %v", err)
	}
	if !strings.Contains(gradDump, "Solver.bicgstab") || !strings.Contains(gradDump, "Solver.luFactor") {
		t.Fatalf("expected IFT Solver.bicgstab + cached LU in rankineEq grad dump:\n%s", gradDump)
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

	panels := []float64{-1.2, -0.4, 0.3, 1.1}
	load := []float64{0.6, -0.3, 0.8, -0.2}
	rkKD := findKernelBySel(t, c, "rankineEq")
	rkPlan, err := LowerLayKernel(c, rkKD)
	if err != nil {
		t.Fatalf("LowerLayKernel(rankineEq): %v", err)
	}
	rkIns := []Value{makeF64Arr(panels), makeF64Arr(load), Float64Val(5.0), IntVal(80)}
	vmOut, err := EvalLayKernel(rkPlan, rkIns)
	if err != nil {
		t.Fatalf("VM rankineEq: %v", err)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(rkPlan, [][]Value{rkIns, rkIns}, tgt)
		if err != nil || res[0].Err != nil || res[1].Err != nil {
			t.Fatalf("target %v rankineEq: err=%v r0=%v r1=%v", tgt, err, res[0].Err, res[1].Err)
		}
		if math.Float64bits(res[0].Val.AsF64()) != math.Float64bits(res[1].Val.AsF64()) {
			t.Fatalf("target %v rankineEq failed G5 determinism", tgt)
		}
		if math.Abs(res[0].Val.AsF64()-vmOut.AsF64()) > 1e-10 {
			t.Fatalf("target %v rankineEq: got %.15g, want %.15g", tgt, res[0].Val.AsF64(), vmOut.AsF64())
		}
	}

	// Exhaustive G4 central-FD IFT gradient verification across all 3 converge patterns & all 4 backends!
	probs := []LamProblem{
		{
			ID: "rankineEq",
			Tests: []LamTestCase{{
				In:  []any{toAnySlice(panels), toAnySlice(load), 5.0, 80},
				Out: []any{},
			}},
		},
		{
			ID: "nonlinearVecConv",
			Tests: []LamTestCase{{
				In:  []any{toAnySlice([]float64{0.4, -0.2, 0.7, 0.1, -0.5}), 0.18},
				Out: []any{},
			}},
		},
		{
			ID: "containerConv",
			Tests: []LamTestCase{{
				In:  []any{toAnySlice([]float64{0.5, -0.3, 0.8}), toAnySlice([]float64{-0.2, 0.9, 0.4}), 0.25},
				Out: []any{},
			}},
		},
	}
	if HasCCompiler() {
		gradRes, err := VerifyLamCorpusGrad(c, probs, false, activeGradBackend())
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad(Converge): %v (results=%+v)", err, gradRes)
		}
		for _, gr := range gradRes {
			t.Logf("G4 PASS %+v", gr)
		}
	}

	// G6 Fault parity: maxIt = 1 exhaustion -> FAULT_NOCONVERGE across all backends!
	noConvIns := []Value{makeF64Arr(panels), makeF64Arr(load), Float64Val(5.0), IntVal(1)}
	_, errVM := EvalLayKernel(rkPlan, noConvIns)
	if flt, ok := ExtractRuntimeFault(errVM); !ok || (flt&FaultNoConverge) == 0 {
		t.Fatalf("VM rankineEq(maxIt=1): expected FaultNoConverge, got %v", errVM)
	}
	for _, tgt := range targets {
		res, err := EvalCompiledLayBatch(rkPlan, [][]Value{noConvIns}, tgt)
		if flt, ok := ExtractRuntimeFault(res[0].Err); err != nil || !ok || (flt&FaultNoConverge) == 0 {
			t.Fatalf("target %v rankineEq(maxIt=1): expected FaultNoConverge, got err=%v itemErr=%v", tgt, err, res[0].Err)
		}
	}
}

// TestPhase2SolversSwiftCodegen compiles and executes all four Phase 2 solvers (`Solver.luSolve`, `Solver.pcg`,
// `Solver.bicgstab`, and `Solver.converge` with nested `Solver.luSolve`) plus their `@grad` `.vjp` / `.fwd`+`.bwd`
// entrypoints through `lam compile -target swift` under Swift 6 + live Apple Silicon Metal GPU, asserting exact
// parity with the VM oracle, multi-call Tape reuse, N=0 empty-buffer behavior, and G6 fault parity.
func TestPhase2SolversSwiftCodegen(t *testing.T) {
	if !HasSwiftCompiler() {
		t.Skip("swiftc not available on this host")
	}
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package phase2.swift_solvers

case class Attitude(sinkage: F64, trim: F64)

@grad
kernel def bemSolve[N](pts: Buf[F64, N], rhs: Buf[F64, N], eps: F64): F64 = {
  val a = pts.tabulate2d(pts) { (xi, xj) =>
    val d = xi - xj
    1.0 / (d * d + eps * eps).sqrt + select(d == 0.0, 2.5, 0.0)
  }
  val sigma = Solver.luSolve(a, rhs)
  sigma.map { s => s * s * 0.5 + s * 0.3 }.sum
}

@grad
kernel def pcgSpd[N](diag: Buf[F64, N], rhs: Buf[F64, N], coup: F64, maxIt: I32): F64 = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  val x = Solver.pcg(rhs, x0, 1e-11, maxIt)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) =>
        val (di, vi) = dv
        val (li, ri) = lr
        di * vi - coup * (li + ri)
      }.toBuf
    },
    precond = { r =>
      diag.zip(r).map { (di, ri) => ri / di }.toBuf
    },
  )
  x.map { xi => xi * xi * 0.5 + xi * 0.25 }.sum
}

@grad
kernel def bicgstabNonsym[N](pts: Buf[F64, N], rhs: Buf[F64, N], alpha: F64, preBias: F64): F64 = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  val idx = (0 until N).toBuf
  val rowPairs = pts.zip(idx)
  val x = Solver.bicgstab(rhs, x0, 1e-11, 100)(
    operator = { v =>
      val colTriples = pts.zip(idx).zip(v)
      rowPairs.reduce2d(colTriples, 0.0) { (rp, ct) =>
        val (di, i) = rp
        val ((dj, j), vj) = ct
        val aij = select(i == j, 4.0 + di * di, alpha * (di - dj + 0.35) / ((di - dj) * (di - dj) + 1.0))
        aij * vj
      }
    },
    precond = { r =>
      val rR = r.shift3d(dims, (1, 0, 0), Halo.Periodic)
      r.zip(rR).zip(pts).map { (rr, di) => (rr._1 + preBias * rr._2) / (4.0 + di * di) }.toBuf
    },
  )
  x.map { xi => xi * xi * 0.5 - 0.2 * xi }.sum
}

@grad
kernel def rankineEq[N](panels: Buf[F64, N], load: Buf[F64, N], stiff: F64, maxIt: I32): F64 = {
  val eq = Solver.converge(Attitude(0.0, 0.0), 1e-11, maxIt) { att =>
    val a = panels.tabulate2d(panels) { (xi, xj) =>
      val d = xi - xj
      val zShift = 0.4 + 0.15 * att.sinkage + 0.1 * att.trim * xi
      1.0 / (d * d + zShift * zShift + 0.5) + select(d == 0.0, 3.0, 0.0)
    }
    val rhs = load.zip(panels).map { (l, x) => l + 0.2 * att.sinkage - 0.15 * att.trim * x }.toBuf
    val sig = Solver.luSolve(a, rhs)
    val lift = sig.sum
    val mom = sig.zip(panels).map { (s, p) => s * p }.sum
    val sTarget = lift / stiff
    val tTarget = mom / (stiff * 1.5)
    val sNext = att.sinkage + 0.55 * (sTarget - att.sinkage)
    val tNext = att.trim + 0.55 * (tTarget - att.trim)
    val ds = sNext - att.sinkage
    val dt = tNext - att.trim
    val relRes = (ds * ds + dt * dt).sqrt / (1.0 + (sNext * sNext + tNext * tNext).sqrt)
    (Attitude(sNext, tNext), relRes)
  }
  eq.sinkage * eq.sinkage + 2.0 * eq.trim * eq.trim + 0.5 * eq.sinkage * eq.trim
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "swift_solvers", "", laySrc)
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
	evalVM := func(sel string, ins []Value) Value {
		kd := findKernelBySel(t, c, sel)
		plan, err := LowerLayKernel(c, kd)
		if err != nil {
			t.Fatalf("LowerLayKernel(%s): %v", sel, err)
		}
		out, err := EvalLayKernel(plan, ins)
		if err != nil {
			t.Fatalf("EvalLayKernel(%s): %v", sel, err)
		}
		return out
	}

	// Compute VM oracles for primal + VJP across all 4 kernels:
	bemPts := []float64{-1.2, -0.3, 0.5, 1.4}
	bemRhs := []float64{0.8, -0.4, 1.1, 0.2}
	bemVal := evalVM("bemSolve", []Value{makeF64Arr(bemPts), makeF64Arr(bemRhs), Float64Val(0.6)}).AsF64()
	bemGrad := evalVM("bemSolve.vjp", []Value{makeF64Arr(bemPts), makeF64Arr(bemRhs), Float64Val(0.6), Float64Val(1.0)}).Fields
	bemDPts0 := bemGrad[0].Elems[0].AsF64()
	bemDRhs2 := bemGrad[1].Elems[2].AsF64()
	bemDEps := bemGrad[2].AsF64()

	pcgDiag := []float64{4.2, 5.1, 3.8, 4.7, 5.4, 4.0}
	pcgRhs := []float64{0.9, -0.5, 1.2, 0.3, -0.8, 0.6}
	pcgVal := evalVM("pcgSpd", []Value{makeF64Arr(pcgDiag), makeF64Arr(pcgRhs), Float64Val(0.65), IntVal(200)}).AsF64()
	pcgGrad := evalVM("pcgSpd.vjp", []Value{makeF64Arr(pcgDiag), makeF64Arr(pcgRhs), Float64Val(0.65), IntVal(200), Float64Val(1.0)}).Fields
	pcgDDiag1 := pcgGrad[0].Elems[1].AsF64()
	pcgDRhs3 := pcgGrad[1].Elems[3].AsF64()
	pcgDCoup := pcgGrad[2].AsF64()

	biPts := []float64{-1.3, -0.5, 0.2, 0.9, 1.6}
	biRhs := []float64{0.7, -0.3, 1.1, -0.6, 0.4}
	biVal := evalVM("bicgstabNonsym", []Value{makeF64Arr(biPts), makeF64Arr(biRhs), Float64Val(0.45), Float64Val(0.15)}).AsF64()
	biGrad := evalVM("bicgstabNonsym.vjp", []Value{makeF64Arr(biPts), makeF64Arr(biRhs), Float64Val(0.45), Float64Val(0.15), Float64Val(1.0)}).Fields
	biDPts2 := biGrad[0].Elems[2].AsF64()
	biDAlpha := biGrad[2].AsF64()

	rkPanels := []float64{-1.2, -0.4, 0.3, 1.1}
	rkLoad := []float64{0.6, -0.3, 0.8, -0.2}
	rkVal := evalVM("rankineEq", []Value{makeF64Arr(rkPanels), makeF64Arr(rkLoad), Float64Val(5.0), IntVal(80)}).AsF64()
	rkGrad := evalVM("rankineEq.vjp", []Value{makeF64Arr(rkPanels), makeF64Arr(rkLoad), Float64Val(5.0), IntVal(80), Float64Val(1.0)}).Fields
	rkDPanels0 := rkGrad[0].Elems[0].AsF64()
	rkDLoad2 := rkGrad[1].Elems[2].AsF64()
	rkDStiff := rkGrad[2].AsF64()

	swiftDir := filepath.Join(tmpDir, "swift_out")
	mod, err := WriteSwiftModule(c, CompileSwiftOptions{}, swiftDir)
	if err != nil {
		t.Fatalf("WriteSwiftModule: %v", err)
	}
	runtimePath := filepath.Join(swiftDir, mod.RuntimeFileName)
	modPath := filepath.Join(swiftDir, mod.SwiftFileName)

	mainPath := filepath.Join(swiftDir, "Main.swift")
	mainSrc := fmt.Sprintf(`import Foundation
import Metal

@main
struct Phase2SwiftMain {
    static func approx(_ a: Double, _ b: Double, tol: Double = 1e-8, label: String) {
        let diff = abs(a - b)
        let scale = max(1.0, abs(b))
        if diff > tol * scale {
            fputs("MISMATCH \(label): got \(a), want \(b) (diff=\(diff))\n", stderr)
            exit(1)
        }
    }

    static func main() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            print("NO_METAL_DEVICE")
            return
        }
        let k = try SwiftSolversKernels(device: dev)

        // 1. Solver.luSolve + matrix-free tabulate2d AD + multi-call Tape reuse + N=0 + NaN fault:
        let bemPts = [-1.2, -0.3, 0.5, 1.4]
        let bemRhs = [0.8, -0.4, 1.1, 0.2]
        let bemP = try k.bemSolve(pts: bemPts, rhs: bemRhs, eps: 0.6)
        approx(bemP, %.17g, label: "bemSolve.primal")
        let bemG = try k.bemSolve.vjp(pts: bemPts, rhs: bemRhs, eps: 0.6, dOut: 1.0)
        approx(bemG.pts[0], %.17g, label: "bemSolve.dPts[0]")
        approx(bemG.rhs[2], %.17g, label: "bemSolve.dRhs[2]")
        approx(bemG.eps, %.17g, label: "bemSolve.dEps")

        let (bemFwdVal, bemTape) = try k.bemSolve.fwd(pts: bemPts, rhs: bemRhs, eps: 0.6)
        approx(bemFwdVal, %.17g, label: "bemSolve.fwd.val")
        let bemG1 = try k.bemSolve.bwd(bemTape, dOut: 1.0)
        let bemG2 = try k.bemSolve.bwd(bemTape, dOut: -2.5)
        approx(bemG1.eps, %.17g, label: "bemSolve.bwd1.dEps")
        approx(bemG2.eps, %.17g * -2.5, label: "bemSolve.bwd2.dEps")

        let bemEmpty = try k.bemSolve(pts: [], rhs: [], eps: 0.6)
        approx(bemEmpty, 0.0, label: "bemSolve.empty")

        do {
            _ = try k.bemSolve(pts: bemPts, rhs: [Double.nan, 0.0, 0.0, 0.0], eps: 0.6)
            fputs("expected nonfinite fault on NaN bemSolve\n", stderr)
            exit(2)
        } catch let f as LaminateFault {
            precondition(f.contains(.nonfinite))
        }

        // 2. Solver.pcg + AD + maxIt=1 fault:
        let pcgDiag = [4.2, 5.1, 3.8, 4.7, 5.4, 4.0]
        let pcgRhs = [0.9, -0.5, 1.2, 0.3, -0.8, 0.6]
        let pcgV = try k.pcgSpd(diag: pcgDiag, rhs: pcgRhs, coup: 0.65, maxIt: 200)
        approx(pcgV, %.17g, label: "pcgSpd.val")
        let pcgG = try k.pcgSpd.vjp(diag: pcgDiag, rhs: pcgRhs, coup: 0.65, maxIt: 200, dOut: 1.0)
        approx(pcgG.diag[1], %.17g, label: "pcgSpd.dDiag[1]")
        approx(pcgG.rhs[3], %.17g, label: "pcgSpd.dRhs[3]")
        approx(pcgG.coup, %.17g, label: "pcgSpd.dCoup")

        do {
            _ = try k.pcgSpd(diag: pcgDiag, rhs: pcgRhs, coup: 0.65, maxIt: 1)
            fputs("expected noConverge fault on pcgSpd(maxIt=1)\n", stderr)
            exit(3)
        } catch let f as LaminateFault {
            precondition(f.contains(.noConverge))
        }

        // 3. Solver.bicgstab + linear transpose AD:
        let biPts = [-1.3, -0.5, 0.2, 0.9, 1.6]
        let biRhs = [0.7, -0.3, 1.1, -0.6, 0.4]
        let biV = try k.bicgstabNonsym(pts: biPts, rhs: biRhs, alpha: 0.45, preBias: 0.15)
        approx(biV, %.17g, label: "bicgstab.val")
        let biG = try k.bicgstabNonsym.vjp(pts: biPts, rhs: biRhs, alpha: 0.45, preBias: 0.15, dOut: 1.0)
        approx(biG.pts[2], %.17g, label: "bicgstab.dPts[2]")
        approx(biG.alpha, %.17g, label: "bicgstab.dAlpha")

        // 4. Solver.converge (Rankine equilibrium with nested Solver.luSolve) + IFT AD + maxIt=1 fault:
        let rkPanels = [-1.2, -0.4, 0.3, 1.1]
        let rkLoad = [0.6, -0.3, 0.8, -0.2]
        let rkV = try k.rankineEq(panels: rkPanels, load: rkLoad, stiff: 5.0, maxIt: 80)
        approx(rkV, %.17g, label: "rankineEq.val")
        let rkG = try k.rankineEq.vjp(panels: rkPanels, load: rkLoad, stiff: 5.0, maxIt: 80, dOut: 1.0)
        approx(rkG.panels[0], %.17g, label: "rankineEq.dPanels[0]")
        approx(rkG.load[2], %.17g, label: "rankineEq.dLoad[2]")
        approx(rkG.stiff, %.17g, label: "rankineEq.dStiff")

        do {
            _ = try k.rankineEq(panels: rkPanels, load: rkLoad, stiff: 5.0, maxIt: 1)
            fputs("expected noConverge fault on rankineEq(maxIt=1)\n", stderr)
            exit(4)
        } catch let f as LaminateFault {
            precondition(f.contains(.noConverge))
        }

        print("PHASE2_SWIFT_OK")
    }
}
`,
		bemVal, bemDPts0, bemDRhs2, bemDEps, bemVal, bemDEps, bemDEps,
		pcgVal, pcgDDiag1, pcgDRhs3, pcgDCoup,
		biVal, biDPts2, biDAlpha,
		rkVal, rkDPanels0, rkDLoad2, rkDStiff)
	if err := os.WriteFile(mainPath, []byte(mainSrc), 0644); err != nil {
		t.Fatalf("WriteFile(Main.swift): %v", err)
	}
	binPath := filepath.Join(swiftDir, "phase2_swift_test")
	cmd, err := BuildSwiftCommand(binPath, false, runtimePath, modPath, mainPath)
	if err != nil {
		t.Fatalf("BuildSwiftCommand: %v", err)
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("swiftc compile failed: %v\n%s", err, string(out))
	}
	runOut, err := exec.Command(binPath).CombinedOutput()
	if err != nil {
		t.Fatalf("Swift Phase 2 test binary failed: %v\n%s", err, string(runOut))
	}
	if !strings.Contains(string(runOut), "PHASE2_SWIFT_OK") && !strings.Contains(string(runOut), "NO_METAL_DEVICE") {
		t.Fatalf("unexpected Swift Phase 2 test output:\n%s", string(runOut))
	}
	t.Logf("Swift 6 + Metal Phase 2 output: %s", strings.TrimSpace(string(runOut)))
}

// TestSwiftAccelerateLapackNonsymFaultsAndDeterminism verifies the macOS Accelerate NEWLAPACK
// (`dgetrf$NEWLAPACK` / `dgetrs$NEWLAPACK` under `BLAS_THREADING_SINGLE_THREADED`) Swift runtime path:
//   - Non-symmetric dense `A x = b` primal (`trans='T'`) AND `@grad` transpose solve `A^T lambda = dOut` (`trans='N'`)
//     match the 64-bit VM oracle closely (catching any row/col-major transpose bug immediately).
//   - Zero compiler warnings under Swift 6 (`-warnings-as-errors`).
//   - Exact G6 fault parity on exact-singular, near-singular (`|U_ii| <= 1e-14 * normA`), zero, and NaN matrices,
//     without spurious `nonfinite` or `oob` bits leaking from `dgetrs`.
//   - G5 repeat bit-identity and restoration of the caller's `BLASGetThreading()` mode on macOS 15+.
func TestSwiftAccelerateLapackNonsymFaultsAndDeterminism(t *testing.T) {
	rtSrc := GenerateSwiftRuntimeSource()
	for _, needle := range []string{
		"#if canImport(Darwin)",
		`"dgetrf$NEWLAPACK$ILP64"`,
		`"dgetrs$NEWLAPACK$ILP64"`,
		`"BLASGetThreading"`,
		`"BLASSetThreading"`,
		"@convention(c)",
	} {
		if !strings.Contains(rtSrc, needle) {
			t.Fatalf("GenerateSwiftRuntimeSource() missing expected Accelerate LAPACK marker %q", needle)
		}
	}
	for _, forbidden := range []string{
		"import Accelerate",
		"BLAS_THREADING_SINGLE_THREADED",
	} {
		if strings.Contains(rtSrc, forbidden) {
			t.Fatalf("GenerateSwiftRuntimeSource() must not contain SDK-version-dependent %q", forbidden)
		}
	}
	if !HasSwiftCompiler() {
		t.Skip("swiftc not available on this host")
	}
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package phase2.swift_lapack

@grad
kernel def nonsymSolve[N](a: Buf2D[F64, N, N], rhs: Buf[F64, N]): Buf[F64, N] = {
  Solver.luSolve(a, rhs)
}

kernel def factorOnly[N](a: Buf2D[F64, N, N]): (Buf2D[F64, N, N], Buf[I32, N]) = {
  Solver.luFactor(a)
}

kernel def solveFactoredDirect[N](lu: Buf2D[F64, N, N], piv: Buf[I32, N], rhs: Buf[F64, N]): Buf[F64, N] = {
  Solver.luSolveFactored(lu, piv, rhs, false)
}

@grad
kernel def nonsymLoss[N](pts: Buf[F64, N], rhs: Buf[F64, N], skew: F64): F64 = {
  val a = pts.tabulate2d(pts) { (xi, xj) =>
    val d = xi - xj
    val sym = 1.0 / (d * d + 0.5).sqrt + select(d == 0.0, 3.0, 0.0)
    sym + skew * (0.7 * d + 0.35 * xi - 0.15 * xj)
  }
  val x = Solver.luSolve(a, rhs)
  x.zip(pts).map { (xi, pi) => xi * xi * 0.5 + xi * (0.4 + 0.25 * pi) }.sum
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "swift_lapack", "", laySrc)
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
	evalVM := func(sel string, ins []Value) Value {
		kd := findKernelBySel(t, c, sel)
		plan, err := LowerLayKernel(c, kd)
		if err != nil {
			t.Fatalf("LowerLayKernel(%s): %v", sel, err)
		}
		out, err := EvalLayKernel(plan, ins)
		if err != nil {
			t.Fatalf("EvalLayKernel(%s): %v", sel, err)
		}
		return out
	}

	pts := []float64{-1.4, -0.6, 0.1, 0.8, 1.7}
	rhs := []float64{0.9, -0.5, 1.3, -0.2, 0.7}
	skew := 0.85
	lossVM := evalVM("nonsymLoss", []Value{makeF64Arr(pts), makeF64Arr(rhs), Float64Val(skew)}).AsF64()
	gradVM := evalVM("nonsymLoss.vjp", []Value{makeF64Arr(pts), makeF64Arr(rhs), Float64Val(skew), Float64Val(1.0)}).Fields
	dPts0 := gradVM[0].Elems[0].AsF64()
	dPts4 := gradVM[0].Elems[4].AsF64()
	dRhs1 := gradVM[1].Elems[1].AsF64()
	dRhs3 := gradVM[1].Elems[3].AsF64()
	dSkew := gradVM[2].AsF64()

	// Regression check for PR #32 review Comment 1: `(lu, piv)` layout parity with VM on a matrix requiring row swaps:
	pivAFlat := []float64{
		0.0, 2.0, 1.0,
		4.0, 1.0, -1.0,
		2.0, -3.0, 5.0,
	}
	facVM := evalVM("factorOnly", []Value{makeF64Arr(pivAFlat)})
	facLUVM := facVM.Left.Elems
	facPivVM := facVM.Right.Elems

	// Regression check for PR #32 review Comment 2: row-pivoting vs column-pivoting near-singular G6 parity:
	rowPivFlat := []float64{0.5, 1.0, 0.5, 1.0 + 1.6e-14}
	rowPivSolVM := evalVM("nonsymSolve", []Value{makeF64Arr(rowPivFlat), makeF64Arr([]float64{1.5, 1.5 + 1.6e-14})})
	rowPivX0VM := rowPivSolVM.Elems[0].AsF64()
	rowPivX1VM := rowPivSolVM.Elems[1].AsF64()

	swiftDir := filepath.Join(tmpDir, "swift_out")
	mod, err := WriteSwiftModule(c, CompileSwiftOptions{}, swiftDir)
	if err != nil {
		t.Fatalf("WriteSwiftModule: %v", err)
	}
	runtimePath := filepath.Join(swiftDir, mod.RuntimeFileName)
	modPath := filepath.Join(swiftDir, mod.SwiftFileName)
	mainPath := filepath.Join(swiftDir, "Main.swift")

	mainSrc := fmt.Sprintf(`import Foundation
import Metal
#if canImport(Accelerate)
import Accelerate
#endif

@main
struct SwiftLapackMain {
    static func approx(_ a: Double, _ b: Double, tol: Double = 1e-10, label: String) {
        let diff = abs(a - b)
        let scale = max(1.0, abs(b))
        if diff > tol * scale {
            fputs("MISMATCH \(label): got \(a), want \(b) (diff=\(diff))\n", stderr)
            exit(1)
        }
    }

    static func main() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            print("NO_METAL_DEVICE")
            return
        }
        let k = try SwiftLapackKernels(device: dev)

        // 1. Strongly non-symmetric direct solve A x = b AND transpose adjoint A^T lambda = dOut:
        // A = [[2, 4, -1], [1, 3, 2], [-3, 1, 5]], x_true = [1.5, -2.0, 0.75]
        let aMat = try LaminateBuf2D(rows: 3, cols: 3, elements: [
            2.0, 4.0, -1.0,
            1.0, 3.0, 2.0,
            -3.0, 1.0, 5.0,
        ])
        let bVec = [-5.75, -3.0, -2.75]
        let xGot = try k.nonsymSolve(a: aMat, rhs: bVec)
        approx(xGot[0], 1.5, tol: 1e-12, label: "nonsymSolve.x[0]")
        approx(xGot[1], -2.0, tol: 1e-12, label: "nonsymSolve.x[1]")
        approx(xGot[2], 0.75, tol: 1e-12, label: "nonsymSolve.x[2]")

        // Transpose solve via .vjp: dRhs = A^{-T} dOut; pick dOut = A^T * [2, -1, 3] = [2*2+1*(-1)-3*3, 4*2+3*(-1)+1*3, -1*2+2*(-1)+5*3] = [-6, 8, 11]
        let gDir = try k.nonsymSolve.vjp(a: aMat, rhs: bVec, dOut: [-6.0, 8.0, 11.0])
        approx(gDir.rhs[0], 2.0, tol: 1e-12, label: "nonsymSolve.vjp.rhs[0]")
        approx(gDir.rhs[1], -1.0, tol: 1e-12, label: "nonsymSolve.vjp.rhs[1]")
        approx(gDir.rhs[2], 3.0, tol: 1e-12, label: "nonsymSolve.vjp.rhs[2]")

        // 1b. PR #32 review Comment 1: Solver.luFactor (lu, piv) matches VM row-major + 0-based permutation exactly,
        // and Solver.luSolveFactored accepts user-constructed 0-based identity piv = [0, 1, 2]:
        let pivA = try LaminateBuf2D(rows: 3, cols: 3, elements: [
            0.0, 2.0, 1.0,
            4.0, 1.0, -1.0,
            2.0, -3.0, 5.0,
        ])
        let (facLU, facPiv) = try k.factorOnly(a: pivA)
        precondition(facPiv == [%d, %d, %d], "Solver.luFactor piv layout mismatch: got \(facPiv)")
        let wantLU: [Double] = [%.17g, %.17g, %.17g, %.17g, %.17g, %.17g, %.17g, %.17g, %.17g]
        for idx in 0..<9 {
            approx(facLU.elements[idx], wantLU[idx], tol: 1e-12, label: "factorOnly.lu[\(idx)]")
        }
        // User-constructed canonical row-major L/U (identity L, upper U = [[2, 1], [0, 4]]) with 0-based identity piv [0, 1]:
        let userLU = try LaminateBuf2D(rows: 2, cols: 2, elements: [2.0, 1.0, 0.0, 4.0])
        let userSol = try k.solveFactoredDirect(lu: userLU, piv: [0, 1], rhs: [5.0, 12.0])
        approx(userSol[0], 1.0, tol: 1e-12, label: "solveFactoredDirect.user[0]")
        approx(userSol[1], 3.0, tol: 1e-12, label: "solveFactoredDirect.user[1]")

        // 1c. PR #32 review Comment 2: row-pivoting G6 parity on [[0.5, 1], [0.5, 1 + 1.6e-14]] (VM solves without fault):
        let rowPivA = try LaminateBuf2D(rows: 2, cols: 2, elements: [0.5, 1.0, 0.5, 1.0 + 1.6e-14])
        let rowPivSol = try k.nonsymSolve(a: rowPivA, rhs: [1.5, 1.5 + 1.6e-14])
        approx(rowPivSol[0], %.17g, tol: 1e-6, label: "rowPiv.x[0]")
        approx(rowPivSol[1], %.17g, tol: 1e-6, label: "rowPiv.x[1]")

        // 2. Non-symmetric tabulate2d + Solver.luSolve primal + VJP + multi-call Tape reuse vs VM oracle:
        let pts = [-1.4, -0.6, 0.1, 0.8, 1.7]
        let rhs = [0.9, -0.5, 1.3, -0.2, 0.7]
        let skew = 0.85
        let loss1 = try k.nonsymLoss(pts: pts, rhs: rhs, skew: skew)
        let loss2 = try k.nonsymLoss(pts: pts, rhs: rhs, skew: skew)
        approx(loss1, %.17g, tol: 1e-10, label: "nonsymLoss.primal")
        precondition(loss1.bitPattern == loss2.bitPattern, "G5 repeat bit-identity failed on primal")

        let g1 = try k.nonsymLoss.vjp(pts: pts, rhs: rhs, skew: skew, dOut: 1.0)
        let g2 = try k.nonsymLoss.vjp(pts: pts, rhs: rhs, skew: skew, dOut: 1.0)
        approx(g1.pts[0], %.17g, tol: 1e-9, label: "nonsymLoss.dPts[0]")
        approx(g1.pts[4], %.17g, tol: 1e-9, label: "nonsymLoss.dPts[4]")
        approx(g1.rhs[1], %.17g, tol: 1e-9, label: "nonsymLoss.dRhs[1]")
        approx(g1.rhs[3], %.17g, tol: 1e-9, label: "nonsymLoss.dRhs[3]")
        approx(g1.skew, %.17g, tol: 1e-9, label: "nonsymLoss.dSkew")
        precondition(g1.skew.bitPattern == g2.skew.bitPattern, "G5 repeat bit-identity failed on vjp")

        let (fv, tape) = try k.nonsymLoss.fwd(pts: pts, rhs: rhs, skew: skew)
        approx(fv, %.17g, tol: 1e-10, label: "nonsymLoss.fwd.val")
        let gb1 = try k.nonsymLoss.bwd(tape, dOut: 1.0)
        let gb2 = try k.nonsymLoss.bwd(tape, dOut: -1.5)
        approx(gb1.skew, %.17g, tol: 1e-9, label: "nonsymLoss.bwd1")
        approx(gb2.skew, %.17g * -1.5, tol: 1e-9, label: "nonsymLoss.bwd2")

        // 3. Verify caller BLAS threading mode is preserved on macOS 15+:
#if canImport(Accelerate)
        if #available(macOS 15.0, iOS 18.0, *) {
            BLASSetThreading(BLAS_THREADING_MULTI_THREADED)
            _ = try k.nonsymSolve(a: aMat, rhs: bVec)
            precondition(BLASGetThreading() == BLAS_THREADING_MULTI_THREADED, "BLAS threading mode was not restored")
        }
#endif

        // 4. Exact G6 fault parity: zero, exact-singular, near-singular (<= 1e-14*normA), and NaN:
        do {
            let zeroA = try LaminateBuf2D(rows: 2, cols: 2, elements: [0.0, 0.0, 0.0, 0.0])
            _ = try k.nonsymSolve(a: zeroA, rhs: [1.0, 2.0])
            fputs("expected noConverge on zero matrix\n", stderr)
            exit(2)
        } catch let f as LaminateFault {
            precondition(f == .noConverge, "expected exact .noConverge on zero matrix, got \(f)")
        }

        do {
            let singA = try LaminateBuf2D(rows: 2, cols: 2, elements: [1.0, 2.0, 2.0, 4.0])
            _ = try k.nonsymSolve(a: singA, rhs: [1.0, 2.0])
            fputs("expected noConverge on exact singular matrix\n", stderr)
            exit(3)
        } catch let f as LaminateFault {
            precondition(f == .noConverge, "expected exact .noConverge on singular matrix, got \(f)")
        }

        do {
            let nearSingA = try LaminateBuf2D(rows: 2, cols: 2, elements: [1.0, 1.0, 1.0, 1.0 + 1e-15])
            _ = try k.nonsymSolve(a: nearSingA, rhs: [1.0, 2.0])
            fputs("expected noConverge on near-singular matrix\n", stderr)
            exit(4)
        } catch let f as LaminateFault {
            precondition(f == .noConverge, "expected exact .noConverge on near-singular matrix, got \(f)")
        }

        do {
            let nearSingA = try LaminateBuf2D(rows: 2, cols: 2, elements: [1.0, 1.0, 1.0, 1.0 + 1e-15])
            _ = try k.nonsymSolve.vjp(a: nearSingA, rhs: [1.0, 2.0], dOut: [1.0, 0.0])
            fputs("expected noConverge on near-singular vjp\n", stderr)
            exit(5)
        } catch let f as LaminateFault {
            precondition(f == .noConverge, "expected exact .noConverge on near-singular vjp (no spurious nonfinite/oob), got \(f)")
        }

        do {
            let nanA = try LaminateBuf2D(rows: 2, cols: 2, elements: [1.0, Double.nan, 0.0, 1.0])
            _ = try k.nonsymSolve(a: nanA, rhs: [1.0, 2.0])
            fputs("expected nonfinite on NaN matrix\n", stderr)
            exit(6)
        } catch let f as LaminateFault {
            precondition(f == .nonfinite, "expected exact .nonfinite on NaN matrix, got \(f)")
        }

        // 5. Larger non-symmetric solve (N = 256) residual & bit-identity check:
        let bigN = 256
        var bigA = [Double](repeating: 0.0, count: bigN * bigN)
        var bigXTrue = [Double](repeating: 0.0, count: bigN)
        for i in 0..<bigN {
            bigXTrue[i] = sin(Double(i + 1) * 0.13)
            for j in 0..<bigN {
                bigA[i * bigN + j] = (i == j) ? 12.0 : (0.5 / Double(1 + abs(i - j)) + (i < j ? 0.03 : -0.02))
            }
        }
        var bigB = [Double](repeating: 0.0, count: bigN)
        for i in 0..<bigN {
            var s = 0.0
            for j in 0..<bigN { s += bigA[i * bigN + j] * bigXTrue[j] }
            bigB[i] = s
        }
        let bigMat = try LaminateBuf2D(rows: bigN, cols: bigN, elements: bigA)
        let bigSol1 = try k.nonsymSolve(a: bigMat, rhs: bigB)
        let bigSol2 = try k.nonsymSolve(a: bigMat, rhs: bigB)
        var maxErr = 0.0
        for i in 0..<bigN {
            precondition(bigSol1[i].bitPattern == bigSol2[i].bitPattern, "G5 bit-identity failed at N=256")
            maxErr = max(maxErr, abs(bigSol1[i] - bigXTrue[i]))
        }
        precondition(maxErr < 1e-11, "N=256 solve error too large: \(maxErr)")

        print("SWIFT_LAPACK_OK")
    }
}
`,
		facPivVM[0].I32, facPivVM[1].I32, facPivVM[2].I32,
		facLUVM[0].AsF64(), facLUVM[1].AsF64(), facLUVM[2].AsF64(),
		facLUVM[3].AsF64(), facLUVM[4].AsF64(), facLUVM[5].AsF64(),
		facLUVM[6].AsF64(), facLUVM[7].AsF64(), facLUVM[8].AsF64(),
		rowPivX0VM, rowPivX1VM,
		lossVM, dPts0, dPts4, dRhs1, dRhs3, dSkew, lossVM, dSkew, dSkew)
	if err := os.WriteFile(mainPath, []byte(mainSrc), 0644); err != nil {
		t.Fatalf("WriteFile(Main.swift): %v", err)
	}
	binPath := filepath.Join(swiftDir, "swift_lapack_test")
	cmd, err := BuildSwiftCommand(binPath, false, runtimePath, modPath, mainPath)
	if err != nil {
		t.Fatalf("BuildSwiftCommand: %v", err)
	}
	// Verify zero Swift compiler warnings (no deprecated CLAPACK warnings!):
	cmd.Args = append(cmd.Args, "-warnings-as-errors")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("swiftc compile (-warnings-as-errors) failed: %v\n%s", err, string(out))
	}
	runOut, err := exec.Command(binPath).CombinedOutput()
	if err != nil {
		t.Fatalf("Swift Accelerate LAPACK test binary failed: %v\n%s", err, string(runOut))
	}
	if !strings.Contains(string(runOut), "SWIFT_LAPACK_OK") && !strings.Contains(string(runOut), "NO_METAL_DEVICE") {
		t.Fatalf("unexpected Swift Accelerate LAPACK output:\n%s", string(runOut))
	}
	t.Logf("Swift 6 + Accelerate LAPACK output: %s", strings.TrimSpace(string(runOut)))
}

// TestPhase2PR29ReviewRegressions verifies all 7 findings from the PR #29 code review:
//  1. Legacy `.lam` AD (`emitLayStmtsPrimal` / `emitBackwardStmts`) rejects Phase 2 solver statements explicitly.
//  2. `Solver.converge` with aliased state slots `(x, xPrev) => (g(x, xPrev), x)` for both host tuples and multi-buffer containers.
//  3. Krylov breakdown (`pAp <= 0`) and faulted `tol`/`maxIters` parity across VM, C99, c-emu, Metal, and Swift.
//  4. Direct `@grad` of internal `LayStmtLuFactor` / active-LU `LayStmtLuSolveFactored` returns an explicit error.
//  5. Adjoint BiCGSTAB iteration budget in `Solver.converge` Cases 1 & 3 succeeds with small forward `maxIters`.
//  6. Swift `HasHostSync` `encode`/`encodeBuffers` documents committed-input precondition + executes aliased `converge` on GPU.
//  7. `@grad` of `Solver.luSolve` works on flat `Buf[F64, N*N]` matrices (not just `Buf2D[F64, N, N]`).
func TestPhase2PR29ReviewRegressions(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()

	// 1. Legacy `.lam` AD rejects Phase 2 solver statements instead of silently skipping them:
	{
		g := newASTGen(nil)
		err := emitLayStmtsPrimal(g, []LayStmt{{Kind: LayStmtLuSolve}}, func(s string) string { return s })
		if err == nil {
			t.Fatalf("expected error from legacy emitLayStmtsPrimal on LayStmtLuSolve, got nil")
		}
		sc := &layADScope{}
		if err := sc.emitBackwardStmts(g, []LayStmt{{Kind: LayStmtConverge}}); err == nil {
			t.Fatalf("expected error from legacy emitBackwardStmts on LayStmtConverge, got nil")
		}
	}

	// 4. Direct `@grad` of internal `LayStmtLuFactor` and active-LU `LayStmtLuSolveFactored` returns an explicit error:
	{
		g := newASTGen(nil)
		g.dialect = ast.DialectScala
		sc := &layADScope{
			actBuf: map[string]bool{"mat": true, "lu": true, "x": true},
			cotBuf: map[string][]layBufCotContrib{
				"lu": {{srcBufExpr: astIdent("dlu")}},
				"x":  {{srcBufExpr: astIdent("dx")}},
			},
			fwdBuf: map[string]ast.Expr{
				"lu":  astIdent("lu"),
				"piv": astIdent("piv"),
			},
			plan: &LayKernelPlan{
				Bufs: map[string]LayBufMeta{
					"x": {ElemShape: ScalarShape(KindFloat64)},
				},
			},
		}
		if err := sc.emitScalaBackwardStmts(g, []LayStmt{{Kind: LayStmtLuFactor, LuMatBufID: "mat", OutBufID: "lu"}}); err == nil {
			t.Fatalf("expected error differentiating active LayStmtLuFactor, got nil")
		}
		if err := sc.emitScalaBackwardStmts(g, []LayStmt{{Kind: LayStmtLuSolveFactored, LuMatBufID: "lu", LuPivBufID: "piv", LuRhsBufID: "rhs", OutBufID: "x"}}); err == nil {
			t.Fatalf("expected error differentiating active-LU LayStmtLuSolveFactored, got nil")
		}
	}

	// 7. Flat `Buf[F64, N*N]` and concrete `Buf[F64, 9]` matrix support in `laySquareDimOfMat(..., nil)` (used by `lowerLayLuFactor`):
	{
		symFlat := &LayBufView{Kind: LayViewPhysical, ElemShape: ScalarShape(KindFloat64), Dim: LayDim{Atoms: []string{"N", "N"}}}
		nDim, err := laySquareDimOfMat(symFlat, nil)
		if err != nil || !nDim.Equal(LayDim{Atoms: []string{"N"}}) {
			t.Fatalf("laySquareDimOfMat(N*N, nil): got (%v, %v), want N", nDim, err)
		}
		concFlat := &LayBufView{Kind: LayViewPhysical, ElemShape: ScalarShape(KindFloat64), Dim: LayDim{Concrete: 9, Atoms: []string{"9"}}}
		nDim2, err := laySquareDimOfMat(concFlat, nil)
		if err != nil || nDim2.Concrete != 3 {
			t.Fatalf("laySquareDimOfMat(9, nil): got (%v, %v), want 3", nDim2, err)
		}
		nonSq := &LayBufView{Kind: LayViewPhysical, ElemShape: ScalarShape(KindFloat64), Dim: LayDim{Atoms: []string{"M", "N"}}}
		if _, err := laySquareDimOfMat(nonSq, nil); err == nil {
			t.Fatalf("laySquareDimOfMat(M*N, nil): expected error, got nil")
		}
	}

	// 2, 3, 5, 6: Scala `.lay` corpus covering aliased (cur, prev) converge,
	// small-maxIters vector converge, and Krylov breakdown / faulted tol:
	laySrc := `
package phase2.reg

case class HistState[N](cur: Buf[F64, N], prev: Buf[F64, N])

// Finding 2 (host tuple): aliased state slots (x, xPrev) => (0.3*x + 0.15*xPrev + 0.55*target, x)
// Fixed point satisfies x* = target, xPrev* = target.
@grad
kernel def aliasHostConv(target: F64): (F64, F64) = {
  val init = (0.0, 1.0)
  Solver.converge(init, 1e-12, 120) { st =>
    val (x, xPrev) = st
    val xNext = 0.3 * x + 0.15 * xPrev + 0.55 * target
    val d = xNext - x
    val dp = x - xPrev
    val relRes = (d * d + dp * dp).sqrt
    ((xNext, x), relRes)
  }
}

// Finding 2 (multi-buffer container): aliased buffer slots HistState(cur, prev) => HistState(g(cur, prev), cur)
@grad
kernel def aliasBufConv[N](rhs: Buf[F64, N], alpha: F64): F64 = {
  val z0 = rhs.map { _ => 0.0 }
  val z1 = rhs.map { _ => 1.0 }
  val eq = Solver.converge(HistState(z0, z1), 1e-11, 120) { st =>
    val curNext = st.cur.zip(st.prev).zip(rhs).map { (cp, b) =>
      val (c, p) = cp
      0.3 * c + alpha * p + (0.7 - alpha) * b
    }.toBuf
    val d1 = curNext.zip(st.cur).map { (a, b) => (a - b) * (a - b) }.sum
    val d2 = st.cur.zip(st.prev).map { (a, b) => (a - b) * (a - b) }.sum
    val relRes = (d1 + d2).sqrt
    (HistState(curNext, st.cur), relRes)
  }
  eq.cur.zip(eq.prev).map { (c, p) => c * c + 0.25 * p }.sum
}

// Direct 1-step aliasing check: returns (curNext, cur0); fails immediately if In0 is clobbered before In1 reads it!
kernel def aliasSwapOneStep[N](cur0: Buf[F64, N], prev0: Buf[F64, N]): Buf[F64, N] = {
  val eq = Solver.converge(HistState(cur0, prev0), 1.0, 5) { st =>
    val curNext = st.cur.map { x => x * 100.0 }
    (HistState(curNext, st.cur), 0.0)
  }
  eq.prev
}

// Finding 5: fast-converging vector fixed point with small forward maxIters = 6 on N = 8
// (exercises Case 1 adjoint BiCGSTAB budget >= 2*N + 20):
@grad
kernel def smallMaxItConv[N](rhs: Buf[F64, N], coup: F64): F64 = {
  val dims = (N, 1, 1)
  val x0 = rhs.map { b => b }
  val xStar = Solver.converge(x0, 1e-10, 6) { x =>
    val xR = x.shift3d(dims, (1, 0, 0), Halo.Periodic)
    val xNext = x.zip(xR).zip(rhs).map { (xr, b) =>
      b + coup * (xr._2 - 0.1 * xr._1 * xr._1)
    }.toBuf
    val relRes = xNext.zip(x).map { (a, b) => (a - b) * (a - b) }.sum.sqrt
    (xNext, relRes)
  }
  xStar.map { v => v * v }.sum
}

// Finding 3: PCG on indefinite operator (pAp <= 0 breakdown) and faulted tol:
kernel def pcgIndef[N](rhs: Buf[F64, N], scale: F64, tolDiv: F64): Buf[F64, N] = {
  val x0 = rhs.map { _ => 0.0 }
  val tol = 1e-10 / tolDiv
  Solver.pcg(rhs, x0, tol, 20)(
    operator = { v => v.map { x => scale * x } },
    precond = { r => r },
  )
}

// Re-review Finding 1: PCG with an inner temporary buffer materialized on every iteration (PeakBufferBytes must stay O(1)!):
kernel def pcgTempPeak[N](rhs: Buf[F64, N], coup: F64, maxIt: I32): Buf[F64, N] = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  Solver.pcg(rhs, x0, 1e-13, maxIt)(
    operator = { v =>
      val tmp = v.map { x => x * 2.5 }
      val tL = tmp.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val tR = tmp.shift3d(dims, (1, 0, 0), Halo.Periodic)
      tmp.zip(tL.zip(tR)).map { (ti, lr) => ti - coup * (lr._1 + lr._2) }.toBuf
    },
    precond = { r => r.map { x => x / 2.5 } },
  )
}

// Re-review Finding 2: solver inside an untaken if-arm must NOT execute or raise faults (including on Swift!):
kernel def ifSolverBranch[N](useLu: Bool, a: Buf2D[F64, N, N], b: Buf[F64, N]): Buf[F64, N] = {
  val x0 = b.map { _ => 0.0 }
  if (useLu) {
    Solver.luSolve(a, b)
  } else {
    Solver.pcg(b, x0, 1e-11, 20)(
      operator = { v => v.map { x => -2.0 * x } },
      precond = { r => r },
    )
  }
}

// Re-review Finding 4: pre-existing fault bit before PCG + same fault bit re-raised inside operator
// must stop PCG cleanly with only that fault bit (NO spurious FAULT_NOCONVERGE) across all backends!
kernel def pcgRepeatFault[N](rhs: Buf[F64, N], div: F64): (F64, Buf[F64, N]) = {
  val prior = 1.0 / div
  val x0 = rhs.map { _ => 0.0 }
  val sol = Solver.pcg(rhs, x0, 1e-10, 20)(
    operator = { v => v.map { x => x / div } },
    precond = { r => r },
  )
  (prior, sol)
}

// Third-review Finding 3: relRes aliases a state host slot (err).
// Iter 0: (0, 10) -> ((1, 0), relRes=10 > 1.0) -> must continue!
// Iter 1: (1,  0) -> ((2, 0), relRes=0  <= 1.0) -> must stop with x == 2.0!
// If relRes were read after overwriting state with xNext, it would wrongly stop at x == 1.0.
kernel def resAliasesState(initErr: F64): F64 = {
  val eq = Solver.converge((0.0, initErr), 1.0, 5) { st =>
    val (x, err) = st
    ((x + 1.0, 0.0), err)
  }
  eq._1
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "reg_test", "", laySrc)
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

	// Verify aliased host & buffer converge primal parity across VM, C99, c-emu, Metal:
	{
		ahPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "aliasHostConv"))
		if err != nil {
			t.Fatalf("LowerLayKernel(aliasHostConv): %v", err)
		}
		ins := []Value{Float64Val(2.5)}
		vmOut, err := EvalLayKernel(ahPlan, ins)
		if err != nil {
			t.Fatalf("VM aliasHostConv: %v", err)
		}
		if math.Abs(vmOut.Left.AsF64()-2.5) > 1e-10 || math.Abs(vmOut.Right.AsF64()-2.5) > 1e-10 {
			t.Fatalf("VM aliasHostConv got (%.12g, %.12g), want (2.5, 2.5)", vmOut.Left.AsF64(), vmOut.Right.AsF64())
		}
		for _, tgt := range targets {
			res, err := EvalCompiledLayBatch(ahPlan, [][]Value{ins}, tgt)
			if err != nil || res[0].Err != nil {
				t.Fatalf("target %v aliasHostConv: err=%v itemErr=%v", tgt, err, res[0].Err)
			}
			if math.Abs(res[0].Val.Left.AsF64()-vmOut.Left.AsF64()) > 1e-11 || math.Abs(res[0].Val.Right.AsF64()-vmOut.Right.AsF64()) > 1e-11 {
				t.Fatalf("target %v aliasHostConv mismatch: got (%v, %v), want (%v, %v)",
					tgt, res[0].Val.Left.AsF64(), res[0].Val.Right.AsF64(), vmOut.Left.AsF64(), vmOut.Right.AsF64())
			}
		}

		abPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "aliasBufConv"))
		if err != nil {
			t.Fatalf("LowerLayKernel(aliasBufConv): %v", err)
		}
		rhsVals := []float64{1.2, -0.7, 0.4, 2.1}
		abIns := []Value{makeF64Arr(rhsVals), Float64Val(0.2)}
		abVM, err := EvalLayKernel(abPlan, abIns)
		if err != nil {
			t.Fatalf("VM aliasBufConv: %v", err)
		}
		for _, tgt := range targets {
			res, err := EvalCompiledLayBatch(abPlan, [][]Value{abIns}, tgt)
			if err != nil || res[0].Err != nil {
				t.Fatalf("target %v aliasBufConv: err=%v itemErr=%v", tgt, err, res[0].Err)
			}
			if math.Abs(res[0].Val.AsF64()-abVM.AsF64()) > 1e-10 {
				t.Fatalf("target %v aliasBufConv mismatch: got %.15g, want %.15g", tgt, res[0].Val.AsF64(), abVM.AsF64())
			}
		}

		swPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "aliasSwapOneStep"))
		if err != nil {
			t.Fatalf("LowerLayKernel(aliasSwapOneStep): %v", err)
		}
		swIns := []Value{makeF64Arr([]float64{1.0, 2.0, 3.0}), makeF64Arr([]float64{10.0, 20.0, 30.0})}
		swVM, err := EvalLayKernel(swPlan, swIns)
		if err != nil {
			t.Fatalf("VM aliasSwapOneStep: %v", err)
		}
		for i, want := range []float64{1.0, 2.0, 3.0} {
			if swVM.Elems[i].AsF64() != want {
				t.Fatalf("VM aliasSwapOneStep[%d] = %v, want %v (aliased slot clobbered!)", i, swVM.Elems[i].AsF64(), want)
			}
		}
		for _, tgt := range targets {
			res, err := EvalCompiledLayBatch(swPlan, [][]Value{swIns}, tgt)
			if err != nil || res[0].Err != nil {
				t.Fatalf("target %v aliasSwapOneStep: err=%v itemErr=%v", tgt, err, res[0].Err)
			}
			for i, want := range []float64{1.0, 2.0, 3.0} {
				if res[0].Val.Elems[i].AsF64() != want {
					t.Fatalf("target %v aliasSwapOneStep[%d] = %v, want %v (aliased slot clobbered!)", tgt, i, res[0].Val.Elems[i].AsF64(), want)
				}
			}
		}
	}

	// Verify Finding 3: Krylov indefinite breakdown (pAp <= 0) & faulted tol (divZero) parity across all backends:
	{
		indefPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "pcgIndef"))
		if err != nil {
			t.Fatalf("LowerLayKernel(pcgIndef): %v", err)
		}
		rhs := makeF64Arr([]float64{1.0, 2.0, -1.0})
		// Breakdown: scale = -2.0 => pAp < 0 => FaultNoConverge
		bdIns := []Value{rhs, Float64Val(-2.0), Float64Val(1.0)}
		_, errVM := EvalLayKernel(indefPlan, bdIns)
		if flt, ok := ExtractRuntimeFault(errVM); !ok || (flt&FaultNoConverge) == 0 {
			t.Fatalf("VM pcgIndef breakdown: expected FaultNoConverge, got %v", errVM)
		}
		for _, tgt := range targets {
			res, err := EvalCompiledLayBatch(indefPlan, [][]Value{bdIns}, tgt)
			if flt, ok := ExtractRuntimeFault(res[0].Err); err != nil || !ok || (flt&FaultNoConverge) == 0 {
				t.Fatalf("target %v pcgIndef breakdown: expected FaultNoConverge, got err=%v itemErr=%v", tgt, err, res[0].Err)
			}
		}
		// Faulted tol: tolDiv = 0.0 => FaultDivZero
		ftIns := []Value{rhs, Float64Val(2.0), Float64Val(0.0)}
		_, errVM2 := EvalLayKernel(indefPlan, ftIns)
		if flt, ok := ExtractRuntimeFault(errVM2); !ok || (flt&FaultDivZero) == 0 {
			t.Fatalf("VM pcgIndef faulted tol: expected FaultDivZero, got %v", errVM2)
		}
		for _, tgt := range targets {
			res, err := EvalCompiledLayBatch(indefPlan, [][]Value{ftIns}, tgt)
			if flt, ok := ExtractRuntimeFault(res[0].Err); err != nil || !ok || (flt&FaultDivZero) == 0 {
				t.Fatalf("target %v pcgIndef faulted tol: expected FaultDivZero, got err=%v itemErr=%v", tgt, err, res[0].Err)
			}
		}
	}

	// Verify Re-review Finding 1: VM PeakBufferBytes stays O(1) across 4 vs 40 PCG iterations (does NOT grow with iter count!):
	{
		pkPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "pcgTempPeak"))
		if err != nil {
			t.Fatalf("LowerLayKernel(pcgTempPeak): %v", err)
		}
		rhs32 := make([]float64, 32)
		for i := range rhs32 {
			rhs32[i] = float64(i+1) * 0.1
		}
		_, stShort, _ := EvalLayKernelWithStats(pkPlan, []Value{makeF64Arr(rhs32), Float64Val(0.49), IntVal(2)})
		_, stLong, err := EvalLayKernelWithStats(pkPlan, []Value{makeF64Arr(rhs32), Float64Val(0.49), IntVal(60)})
		if err != nil {
			t.Fatalf("VM pcgTempPeak(60): %v", err)
		}
		if stLong.PeakBufferBytes != stShort.PeakBufferBytes {
			t.Fatalf("VM PeakBufferBytes grew with PCG iterations: 2 iters=%d bytes, 60 iters=%d bytes", stShort.PeakBufferBytes, stLong.PeakBufferBytes)
		}
		t.Logf("VM pcgTempPeak PeakBufferBytes constant at %d bytes across 2 and 60 iters", stLong.PeakBufferBytes)
	}

	// Verify Re-review Finding 2: untaken if-arm solver does NOT run or raise faults on VM, C99, c-emu, Metal:
	{
		ifPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "ifSolverBranch"))
		if err != nil {
			t.Fatalf("LowerLayKernel(ifSolverBranch): %v", err)
		}
		aVals := makeF64Arr([]float64{4.0, 1.0, 1.0, 3.0})
		bVals := makeF64Arr([]float64{1.0, 2.0})
		ifIns := []Value{BoolVal(true), aVals, bVals}
		ifVM, err := EvalLayKernel(ifPlan, ifIns)
		if err != nil {
			t.Fatalf("VM ifSolverBranch(useLu=true): %v", err)
		}
		for _, tgt := range targets {
			res, err := EvalCompiledLayBatch(ifPlan, [][]Value{ifIns}, tgt)
			if err != nil || res[0].Err != nil {
				t.Fatalf("target %v ifSolverBranch(useLu=true): err=%v itemErr=%v", tgt, err, res[0].Err)
			}
			for i := 0; i < 2; i++ {
				if math.Abs(res[0].Val.Elems[i].AsF64()-ifVM.Elems[i].AsF64()) > 1e-12 {
					t.Fatalf("target %v ifSolverBranch[%d] mismatch: got %v, want %v", tgt, i, res[0].Val.Elems[i].AsF64(), ifVM.Elems[i].AsF64())
				}
			}
		}
	}

	// Verify Third-review Finding 3: relRes aliasing state slot `err` stops at x == 2.0 (not 1.0) across all backends:
	{
		raPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "resAliasesState"))
		if err != nil {
			t.Fatalf("LowerLayKernel(resAliasesState): %v", err)
		}
		raIns := []Value{Float64Val(10.0)}
		raVM, err := EvalLayKernel(raPlan, raIns)
		if err != nil {
			t.Fatalf("VM resAliasesState: %v", err)
		}
		if raVM.AsF64() != 2.0 {
			t.Fatalf("VM resAliasesState = %v, want 2.0 (relRes read after state overwrite!)", raVM.AsF64())
		}
		for _, tgt := range targets {
			res, err := EvalCompiledLayBatch(raPlan, [][]Value{raIns}, tgt)
			if err != nil || res[0].Err != nil || res[0].Val.AsF64() != 2.0 {
				t.Fatalf("target %v resAliasesState: err=%v itemErr=%v val=%v, want 2.0", tgt, err, res[0].Err, res[0].Val)
			}
		}
	}

	// Verify Re-review Finding 4: pre-existing FaultDivZero + re-raised FaultDivZero inside operator stops cleanly without FAULT_NOCONVERGE:
	{
		rfPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "pcgRepeatFault"))
		if err != nil {
			t.Fatalf("LowerLayKernel(pcgRepeatFault): %v", err)
		}
		rfIns := []Value{makeF64Arr([]float64{1.0, 2.0, 3.0}), Float64Val(0.0)}
		_, errVM := EvalLayKernel(rfPlan, rfIns)
		if flt, ok := ExtractRuntimeFault(errVM); !ok || (flt&FaultDivZero) == 0 || (flt&FaultNoConverge) != 0 {
			t.Fatalf("VM pcgRepeatFault: expected FaultDivZero without FaultNoConverge, got %v", errVM)
		}
		for _, tgt := range targets {
			res, err := EvalCompiledLayBatch(rfPlan, [][]Value{rfIns}, tgt)
			if flt, ok := ExtractRuntimeFault(res[0].Err); err != nil || !ok || (flt&FaultDivZero) == 0 || (flt&FaultNoConverge) != 0 {
				t.Fatalf("target %v pcgRepeatFault: expected FaultDivZero without FaultNoConverge, got err=%v itemErr=%v", tgt, err, res[0].Err)
			}
		}
	}

	// Verify G4 central-FD gradients for Finding 2 (aliasHostConv, aliasBufConv) and Finding 5 (smallMaxItConv):
	if HasCCompiler() {
		probs := []LamProblem{
			{
				ID: "aliasHostConv",
				Tests: []LamTestCase{{
					In:  []any{2.5},
					Out: []any{},
				}},
			},
			{
				ID: "aliasBufConv",
				Tests: []LamTestCase{{
					In:  []any{toAnySlice([]float64{1.2, -0.7, 0.4, 2.1}), 0.2},
					Out: []any{},
				}},
			},
			{
				ID: "smallMaxItConv",
				Tests: []LamTestCase{{
					In:  []any{toAnySlice([]float64{0.3, -0.2, 0.4, 0.1, -0.3, 0.2, 0.5, -0.1}), 0.015},
					Out: []any{},
				}},
			},
		}
		gradRes, err := VerifyLamCorpusGrad(c, probs, false, activeGradBackend())
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad(PR29Regressions): %v (results=%+v)", err, gradRes)
		}
		for _, gr := range gradRes {
			t.Logf("G4 PASS %+v", gr)
		}
	}

	// Finding 6 & 2 on Swift 6 + Metal: verify doc comment AND live execution of aliased buffer/host converge + flatLu:
	if HasSwiftCompiler() {
		swiftDir := filepath.Join(tmpDir, "swift_reg")
		mod, err := WriteSwiftModule(c, CompileSwiftOptions{}, swiftDir)
		if err != nil {
			t.Fatalf("WriteSwiftModule: %v", err)
		}
		if !strings.Contains(mod.SwiftSource, "Contains host-synchronized solver stages") {
			t.Fatalf("expected HasHostSync doc comment on Swift encode methods")
		}
		abPlan, _ := LowerLayKernel(c, findKernelBySel(t, c, "aliasBufConv"))
		abVM, err := EvalLayKernel(abPlan, []Value{makeF64Arr([]float64{1.2, -0.7, 0.4, 2.1}), Float64Val(0.2)})
		if err != nil {
			t.Fatalf("VM aliasBufConv: %v", err)
		}
		mainPath := filepath.Join(swiftDir, "Main.swift")
		mainSrc := fmt.Sprintf(`import Foundation
import Metal

@main
struct RegMain {
    static func main() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            print("NO_METAL_DEVICE")
            return
        }
        let k = try RegKernels(device: dev)
        let (x, xp) = try k.aliasHostConv(target: 2.5)
        precondition(abs(x - 2.5) < 1e-10 && abs(xp - 2.5) < 1e-10)
        let ab = try k.aliasBufConv(rhs: [1.2, -0.7, 0.4, 2.1], alpha: 0.2)
        precondition(abs(ab - %.17g) < 1e-9)
        let sw = try k.aliasSwapOneStep(cur0: [1.0, 2.0, 3.0], prev0: [10.0, 20.0, 30.0])
        precondition(sw == [1.0, 2.0, 3.0])
        let a2 = try LaminateBuf2D<Double>(rows: 2, cols: 2, elements: [4.0, 1.0, 1.0, 3.0])
        let luArm = try k.ifSolverBranch(useLu: true, a: a2, b: [1.0, 2.0])
        precondition(abs(luArm[0] - (1.0 / 11.0)) < 1e-12 && abs(luArm[1] - (7.0 / 11.0)) < 1e-12)
        let ra = try k.resAliasesState(initErr: 10.0)
        precondition(ra == 2.0)
        do {
            _ = try k.pcgRepeatFault(rhs: [1.0, 2.0, 3.0], div: 0.0)
            exit(3)
        } catch let f as LaminateFault {
            precondition(f.contains(.divZero) && !f.contains(.noConverge))
        }
        let sm = try k.smallMaxItConv.vjp(rhs: [0.3, -0.2, 0.4, 0.1, -0.3, 0.2, 0.5, -0.1], coup: 0.015, dOut: 1.0)
        precondition(sm.coup.isFinite)
        do {
            _ = try k.pcgIndef(rhs: [1.0, 2.0, -1.0], scale: -2.0, tolDiv: 1.0)
            exit(1)
        } catch let f as LaminateFault {
            precondition(f.contains(.noConverge))
        }
        do {
            _ = try k.pcgIndef(rhs: [1.0, 2.0, -1.0], scale: 2.0, tolDiv: 0.0)
            exit(2)
        } catch let f as LaminateFault {
            precondition(f.contains(.divZero))
        }
        print("PR29_REG_SWIFT_OK")
    }
}
`, abVM.AsF64())
		if err := os.WriteFile(mainPath, []byte(mainSrc), 0644); err != nil {
			t.Fatalf("WriteFile: %v", err)
		}
		binPath := filepath.Join(swiftDir, "reg_swift_test")
		cmd, err := BuildSwiftCommand(binPath, false, filepath.Join(swiftDir, mod.RuntimeFileName), filepath.Join(swiftDir, mod.SwiftFileName), mainPath)
		if err != nil {
			t.Fatalf("BuildSwiftCommand: %v", err)
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("swiftc failed: %v\n%s", err, string(out))
		}
		runOut, err := exec.Command(binPath).CombinedOutput()
		if err != nil {
			t.Fatalf("Swift reg binary failed: %v\n%s", err, string(runOut))
		}
		if !strings.Contains(string(runOut), "PR29_REG_SWIFT_OK") && !strings.Contains(string(runOut), "NO_METAL_DEVICE") {
			t.Fatalf("unexpected Swift reg output:\n%s", string(runOut))
		}
		t.Logf("Swift 6 + Metal PR #29 regressions: %s", strings.TrimSpace(string(runOut)))
	}
}
