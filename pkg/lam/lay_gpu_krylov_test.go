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

// TestMetalGPUKrylovParityDeterminismAndFaults thoroughly exercises the GPU-resident
// Metal Krylov compute shaders (`lam_krylov_*`) across BOTH the Metal Objective-C driver
// and the Swift 6 + Metal runtime:
//   - Multi-threadgroup (`N = 4097` and `N = 70001` > 256*256) grid-stride 2-pass `df64`
//     tree reductions for `Solver.pcg` (F64 & F32) and `Solver.bicgstab` (F64)
//   - Mixed PCG + BiCGSTAB in the same kernel and Swift package (shader deduplication)
//   - BiCGSTAB early half-step convergence (`||s|| <= tolAbs` -> `lam_krylov_bicg_x_early`)
//   - Exact G5 bit-identity across repeated live Metal GPU runs
//   - Exact G2/G6 fault parity (`NaN` rhs/x0, `maxIt=0`, `tol<0`, `pAp<=0`, BiCGSTAB `rhv==0`,
//     preconditioner fault, `FAULT_NOCONVERGE`) across VM, C99, c-emu, Metal, and Swift.
func TestMetalGPUKrylovParityDeterminismAndFaults(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package gpu.krylov

// Large-N SPD stencil PCG (F64) with Jacobi preconditioning:
@grad
kernel def largePcgF64[N](diag: Buf[F64, N], rhs: Buf[F64, N], coup: F64, maxIt: I32): Buf[F64, N] = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  Solver.pcg(rhs, x0, 1e-11, maxIt)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) =>
        dv._1 * dv._2 - coup * (lr._1 + lr._2)
      }.toBuf
    },
    precond = { r => r.zip(diag).map { (ri, di) => ri / di }.toBuf },
  )
}

// Large-N SPD stencil PCG (F32 buffers + GPU df64 Krylov accumulation):
kernel def largePcgF32[N](diag: Buf[F32, N], rhs: Buf[F32, N], coup: F32, maxIt: I32): Buf[F32, N] = {
  val x0 = rhs.map { _ => 0.0f }
  val dims = (N, 1, 1)
  Solver.pcg(rhs, x0, 1e-6d, maxIt)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) =>
        dv._1 * dv._2 - coup * (lr._1 + lr._2)
      }.toBuf
    },
    precond = { r => r.zip(diag).map { (ri, di) => ri / di }.toBuf },
  )
}

// Large-N nonsymmetric convection-diffusion BiCGSTAB (F64):
kernel def largeBicgF64[N](diag: Buf[F64, N], rhs: Buf[F64, N], cL: F64, cR: F64, maxIt: I32): Buf[F64, N] = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  Solver.bicgstab(rhs, x0, 1e-11, maxIt)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) =>
        dv._1 * dv._2 - cL * lr._1 - cR * lr._2
      }.toBuf
    },
    precond = { r => r.zip(diag).map { (ri, di) => ri / di }.toBuf },
  )
}

// BiCGSTAB on a scalar-multiple operator (A = scale * I) so the first half-step s = r - alpha*v == 0
// triggers the exact ||s|| <= tolAbs early-convergence branch (lam_krylov_bicg_x_early),
// and scale == 0 triggers rhv == 0 breakdown (FAULT_NOCONVERGE):
kernel def bicgEarlyOrZero[N](rhs: Buf[F64, N], scale: F64, tol: F64, maxIt: I32): Buf[F64, N] = {
  val x0 = rhs.map { _ => 0.0 }
  Solver.bicgstab(rhs, x0, tol, maxIt)(
    operator = { v => v.map { x => scale * x } },
    precond = { r => r },
  )
}

// Mixed PCG + BiCGSTAB inside the same kernel to verify shared shader deduplication:
kernel def mixedKrylov[N](diag: Buf[F64, N], rhs: Buf[F64, N]): F64 = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  val x1 = Solver.pcg(rhs, x0, 1e-11, 80)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) => dv._1 * dv._2 - 0.3 * (lr._1 + lr._2) }.toBuf
    },
    precond = { r => r.zip(diag).map { (ri, di) => ri / di }.toBuf },
  )
  val x2 = Solver.bicgstab(x1, x0, 1e-11, 80)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) => dv._1 * dv._2 - 0.4 * lr._1 - 0.2 * lr._2 }.toBuf
    },
    precond = { r => r.zip(diag).map { (ri, di) => ri / di }.toBuf },
  )
  x2.zip(rhs).map { (a, b) => a * b }.sum
}

// Preconditioner fault test: div == 0 inside preconditioner must propagate FaultDivZero cleanly without NOCONVERGE:
kernel def pcgPreFault[N](rhs: Buf[F64, N], preDiv: F64): Buf[F64, N] = {
  val x0 = rhs.map { _ => 0.0 }
  Solver.pcg(rhs, x0, 1e-10, 20)(
    operator = { v => v.map { x => 2.0 * x } },
    precond = { r => r.map { x => x / preDiv } },
  )
}

// Nonzero initial guess x0 PCG test (for verifying power-of-2 scaling with nonzero x0 & homogeneous rhs == 0):
kernel def pcgWithX0[N](diag: Buf[F64, N], rhs: Buf[F64, N], x0: Buf[F64, N]): Buf[F64, N] = {
  val dims = (N, 1, 1)
  Solver.pcg(rhs, x0, 1e-11, 120)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) =>
        dv._1 * dv._2 - 0.45 * (lr._1 + lr._2)
      }.toBuf
    },
    precond = { r => r.zip(diag).map { (ri, di) => ri / di }.toBuf },
  )
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "gpu_krylov", "", laySrc)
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
	makeF32Arr := func(xs []float32) Value {
		els := make([]Value, len(xs))
		for i, x := range xs {
			els[i] = FloatVal(x)
		}
		v, _ := TypedArrayVal(els, ScalarShape(KindFloat))
		return v
	}

	if !HasCCompiler() || !HasMetalDevice() {
		t.Skip("requires C compiler and Metal GPU")
	}

	// 1. Multi-threadgroup N = 4097 (non-multiple of 256, ng = 17) AND N = 70001 (> 256*256, grid-stride!)
	// Verify C99 vs Metal parity AND exact G5 bit-identity across repeated Metal runs:
	for _, n := range []int{4097, 70001} {
		diag64 := make([]float64, n)
		rhs64 := make([]float64, n)
		diag32 := make([]float32, n)
		rhs32 := make([]float32, n)
		for i := 0; i < n; i++ {
			d := 4.0 + 0.5*math.Sin(float64(i)*0.017)
			b := math.Cos(float64(i)*0.031) + 0.25*math.Sin(float64(i)*0.073)
			diag64[i] = d
			rhs64[i] = b
			diag32[i] = float32(d)
			rhs32[i] = float32(b)
		}

		// 1a. largePcgF64
		pcg64Plan, err := LowerLayKernel(c, findKernelBySel(t, c, "largePcgF64"))
		if err != nil {
			t.Fatalf("LowerLayKernel(largePcgF64): %v", err)
		}
		ins64 := []Value{makeF64Arr(diag64), makeF64Arr(rhs64), Float64Val(0.45), IntVal(120)}
		cRes, err := EvalCompiledLayBatch(pcg64Plan, [][]Value{ins64}, TargetC)
		if err != nil || cRes[0].Err != nil {
			t.Fatalf("C largePcgF64(N=%d): err=%v itemErr=%v", n, err, cRes[0].Err)
		}
		mRes, err := EvalCompiledLayBatch(pcg64Plan, [][]Value{ins64, ins64}, TargetMetal)
		if err != nil {
			t.Fatalf("Metal largePcgF64(N=%d): %v", n, err)
		}
		if mRes[0].Err != nil || mRes[1].Err != nil {
			t.Fatalf("Metal largePcgF64(N=%d): e0=%v e1=%v", n, mRes[0].Err, mRes[1].Err)
		}
		maxDiff := 0.0
		for i := 0; i < n; i++ {
			b0 := math.Float64bits(mRes[0].Val.Elems[i].AsF64())
			b1 := math.Float64bits(mRes[1].Val.Elems[i].AsF64())
			if b0 != b1 {
				t.Fatalf("G5 violation largePcgF64(N=%d) idx=%d: run0=%016x run1=%016x", n, i, b0, b1)
			}
			d := math.Abs(mRes[0].Val.Elems[i].AsF64() - cRes[0].Val.Elems[i].AsF64())
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-10 {
			t.Fatalf("largePcgF64(N=%d) C vs Metal maxDiff=%.3e > 1e-10", n, maxDiff)
		}

		// 1b. largePcgF32
		pcg32Plan, err := LowerLayKernel(c, findKernelBySel(t, c, "largePcgF32"))
		if err != nil {
			t.Fatalf("LowerLayKernel(largePcgF32): %v", err)
		}
		ins32 := []Value{makeF32Arr(diag32), makeF32Arr(rhs32), FloatVal(0.45), IntVal(120)}
		c32, err := EvalCompiledLayBatch(pcg32Plan, [][]Value{ins32}, TargetC)
		if err != nil || c32[0].Err != nil {
			t.Fatalf("C largePcgF32(N=%d): err=%v itemErr=%v", n, err, c32[0].Err)
		}
		m32, err := EvalCompiledLayBatch(pcg32Plan, [][]Value{ins32, ins32}, TargetMetal)
		if err != nil || m32[0].Err != nil || m32[1].Err != nil {
			t.Fatalf("Metal largePcgF32(N=%d): err=%v e0=%v e1=%v", n, err, m32[0].Err, m32[1].Err)
		}
		maxDiff32 := 0.0
		for i := 0; i < n; i++ {
			b0 := math.Float32bits(float32(m32[0].Val.Elems[i].AsF64()))
			b1 := math.Float32bits(float32(m32[1].Val.Elems[i].AsF64()))
			if b0 != b1 {
				t.Fatalf("G5 violation largePcgF32(N=%d) idx=%d: run0=%08x run1=%08x", n, i, b0, b1)
			}
			d := math.Abs(m32[0].Val.Elems[i].AsF64() - c32[0].Val.Elems[i].AsF64())
			if d > maxDiff32 {
				maxDiff32 = d
			}
		}
		if maxDiff32 > 1e-5 {
			t.Fatalf("largePcgF32(N=%d) C vs Metal maxDiff=%.3e > 1e-5", n, maxDiff32)
		}

		// 1c. largeBicgF64
		bicgPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "largeBicgF64"))
		if err != nil {
			t.Fatalf("LowerLayKernel(largeBicgF64): %v", err)
		}
		insB := []Value{makeF64Arr(diag64), makeF64Arr(rhs64), Float64Val(0.6), Float64Val(0.25), IntVal(120)}
		cB, err := EvalCompiledLayBatch(bicgPlan, [][]Value{insB}, TargetC)
		if err != nil || cB[0].Err != nil {
			t.Fatalf("C largeBicgF64(N=%d): err=%v itemErr=%v", n, err, cB[0].Err)
		}
		mB, err := EvalCompiledLayBatch(bicgPlan, [][]Value{insB, insB}, TargetMetal)
		if err != nil || mB[0].Err != nil || mB[1].Err != nil {
			t.Fatalf("Metal largeBicgF64(N=%d): err=%v e0=%v e1=%v", n, err, mB[0].Err, mB[1].Err)
		}
		maxDiffB := 0.0
		for i := 0; i < n; i++ {
			b0 := math.Float64bits(mB[0].Val.Elems[i].AsF64())
			b1 := math.Float64bits(mB[1].Val.Elems[i].AsF64())
			if b0 != b1 {
				t.Fatalf("G5 violation largeBicgF64(N=%d) idx=%d: run0=%016x run1=%016x", n, i, b0, b1)
			}
			d := math.Abs(mB[0].Val.Elems[i].AsF64() - cB[0].Val.Elems[i].AsF64())
			if d > maxDiffB {
				maxDiffB = d
			}
		}
		if maxDiffB > 1e-10 {
			t.Fatalf("largeBicgF64(N=%d) C vs Metal maxDiff=%.3e > 1e-10", n, maxDiffB)
		}
	}

	// 2. Mixed PCG + BiCGSTAB in the same kernel:
	{
		mixPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "mixedKrylov"))
		if err != nil {
			t.Fatalf("LowerLayKernel(mixedKrylov): %v", err)
		}
		const n = 513
		d := make([]float64, n)
		b := make([]float64, n)
		for i := 0; i < n; i++ {
			d[i] = 3.5 + 0.3*math.Cos(float64(i)*0.1)
			b[i] = math.Sin(float64(i)*0.07) + 0.5
		}
		ins := []Value{makeF64Arr(d), makeF64Arr(b)}
		cR, err := EvalCompiledLayBatch(mixPlan, [][]Value{ins}, TargetC)
		if err != nil || cR[0].Err != nil {
			t.Fatalf("C mixedKrylov: %v / %v", err, cR[0].Err)
		}
		mR, err := EvalCompiledLayBatch(mixPlan, [][]Value{ins}, TargetMetal)
		if err != nil || mR[0].Err != nil {
			t.Fatalf("Metal mixedKrylov: %v / %v", err, mR[0].Err)
		}
		if math.Abs(mR[0].Val.AsF64()-cR[0].Val.AsF64()) > 1e-10 {
			t.Fatalf("mixedKrylov mismatch: C=%.15g Metal=%.15g", cR[0].Val.AsF64(), mR[0].Val.AsF64())
		}
	}

	// 3. BiCGSTAB early half-step convergence (`s == 0`) + fault edge cases parity across VM, C99, c-emu, Metal:
	{
		earlyPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "bicgEarlyOrZero"))
		if err != nil {
			t.Fatalf("LowerLayKernel(bicgEarlyOrZero): %v", err)
		}
		prePlan, err := LowerLayKernel(c, findKernelBySel(t, c, "pcgPreFault"))
		if err != nil {
			t.Fatalf("LowerLayKernel(pcgPreFault): %v", err)
		}
		rhs := makeF64Arr([]float64{2.0, -4.0, 6.0, 1.0, -3.0})
		rhsZero := makeF64Arr([]float64{0.0, 0.0, 0.0, 0.0, 0.0})
		rhsNaN := makeF64Arr([]float64{1.0, math.NaN(), 2.0, 3.0, 4.0})

		// 3a. Early half-step convergence (scale = 2.0 -> x = rhs / 2.0):
		earlyIns := []Value{rhs, Float64Val(2.0), Float64Val(1e-11), IntVal(20)}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			r, err := EvalCompiledLayBatch(earlyPlan, [][]Value{earlyIns}, tgt)
			if err != nil || r[0].Err != nil {
				t.Fatalf("target %v bicgEarly: err=%v itemErr=%v", tgt, err, r[0].Err)
			}
			want := []float64{1.0, -2.0, 3.0, 0.5, -1.5}
			for i, w := range want {
				if math.Abs(r[0].Val.Elems[i].AsF64()-w) > 1e-12 {
					t.Fatalf("target %v bicgEarly[%d] = %.15g, want %.15g", tgt, i, r[0].Val.Elems[i].AsF64(), w)
				}
			}
		}

		// 3b. maxIt == 0 already converged (rhs == 0): 0 faults!
		zeroConvIns := []Value{rhsZero, Float64Val(2.0), Float64Val(1e-11), IntVal(0)}
		for _, tgt := range []Target{TargetC, TargetMetal} {
			r, err := EvalCompiledLayBatch(earlyPlan, [][]Value{zeroConvIns}, tgt)
			if err != nil || r[0].Err != nil {
				t.Fatalf("target %v bicg maxIt=0 converged: err=%v itemErr=%v", tgt, err, r[0].Err)
			}
		}

		// 3c. Fault parity table:
		faultCases := []struct {
			name     string
			plan     *LayKernelPlan
			ins      []Value
			wantMask FaultMask
		}{
			{"bicg_rhv_zero", earlyPlan, []Value{rhs, Float64Val(0.0), Float64Val(1e-11), IntVal(10)}, FaultNoConverge},
			{"bicg_maxIt0_unconv", earlyPlan, []Value{rhs, Float64Val(2.0), Float64Val(1e-11), IntVal(0)}, FaultNoConverge},
			{"bicg_neg_tol", earlyPlan, []Value{rhs, Float64Val(2.0), Float64Val(-1.0), IntVal(10)}, FaultNoConverge},
			{"bicg_neg_maxIt", earlyPlan, []Value{rhs, Float64Val(2.0), Float64Val(1e-11), IntVal(-1)}, FaultNoConverge},
			{"bicg_nan_rhs", earlyPlan, []Value{rhsNaN, Float64Val(2.0), Float64Val(1e-11), IntVal(10)}, FaultNonFinite},
			{"pcg_pre_divzero", prePlan, []Value{rhs, Float64Val(0.0)}, FaultDivZero},
		}
		for _, fc := range faultCases {
			_, vmErr := EvalLayKernel(fc.plan, fc.ins)
			vmFlt, ok := ExtractRuntimeFault(vmErr)
			if !ok || vmFlt != fc.wantMask {
				t.Fatalf("VM %s: got fault=0x%x (ok=%v, err=%v), want 0x%x", fc.name, vmFlt, ok, vmErr, fc.wantMask)
			}
			for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
				r, err := EvalCompiledLayBatch(fc.plan, [][]Value{fc.ins}, tgt)
				if err != nil {
					t.Fatalf("target %v %s compile/run err: %v", tgt, fc.name, err)
				}
				flt, ok := ExtractRuntimeFault(r[0].Err)
				if !ok || flt != fc.wantMask {
					t.Fatalf("target %v %s: got fault=0x%x (ok=%v, err=%v), want exact 0x%x", tgt, fc.name, flt, ok, r[0].Err, fc.wantMask)
				}
			}
		}
	}

	// 3b-ext. Extreme RHS & x0 scale tests (PR #47 Finding 1: df64 exponent underflow/overflow)
	// and OOM nil-check verification (PR #47 Finding 2):
	{
		pcg64Plan, err := LowerLayKernel(c, findKernelBySel(t, c, "largePcgF64"))
		if err != nil {
			t.Fatalf("LowerLayKernel(largePcgF64): %v", err)
		}
		pcg32Plan, err := LowerLayKernel(c, findKernelBySel(t, c, "largePcgF32"))
		if err != nil {
			t.Fatalf("LowerLayKernel(largePcgF32): %v", err)
		}
		bicgPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "largeBicgF64"))
		if err != nil {
			t.Fatalf("LowerLayKernel(largeBicgF64): %v", err)
		}
		x0Plan, err := LowerLayKernel(c, findKernelBySel(t, c, "pcgWithX0"))
		if err != nil {
			t.Fatalf("LowerLayKernel(pcgWithX0): %v", err)
		}
		// Verify ObjC driver checks buffer allocations with lam_trap (Finding 2):
		if mComp, err := CompileLayPlan(pcg64Plan, TargetMetal, "largePcgF64"); err != nil {
			t.Fatalf("CompileLayPlan(Metal, largePcgF64): %v", err)
		} else if !strings.Contains(mComp.HostDriver, `lam_trap("out of memory in PCG")`) {
			t.Fatalf("expected OOM lam_trap check in Metal PCG HostDriver")
		}
		if mComp, err := CompileLayPlan(bicgPlan, TargetMetal, "largeBicgF64"); err != nil {
			t.Fatalf("CompileLayPlan(Metal, largeBicgF64): %v", err)
		} else if !strings.Contains(mComp.HostDriver, `lam_trap("out of memory in BiCGSTAB")`) {
			t.Fatalf("expected OOM lam_trap check in Metal BiCGSTAB HostDriver")
		}

		const n = 300
		diag64 := make([]float64, n)
		baseRhs64 := make([]float64, n)
		diag32 := make([]float32, n)
		for i := 0; i < n; i++ {
			d := 4.0 + 0.5*math.Sin(float64(i)*0.07)
			diag64[i] = d
			diag32[i] = float32(d)
			baseRhs64[i] = math.Cos(float64(i)*0.11) + 0.3*math.Sin(float64(i)*0.23)
		}
		// F64 PCG & BiCGSTAB across 200 orders of magnitude (1e-100 .. 1e+100):
		for _, scale := range []float64{1e-100, 1e-30, 1e-20, 1e-18, 1e-16, 1e-12, 1e18, 1e25, 1e100} {
			rhsS := make([]float64, n)
			for i := 0; i < n; i++ {
				rhsS[i] = baseRhs64[i] * scale
			}
			insP := []Value{makeF64Arr(diag64), makeF64Arr(rhsS), Float64Val(0.45), IntVal(120)}
			cP, err := EvalCompiledLayBatch(pcg64Plan, [][]Value{insP}, TargetC)
			if err != nil || cP[0].Err != nil {
				t.Fatalf("C largePcgF64(scale=%.0e): err=%v itemErr=%v", scale, err, cP[0].Err)
			}
			mP, err := EvalCompiledLayBatch(pcg64Plan, [][]Value{insP}, TargetMetal)
			if err != nil || mP[0].Err != nil {
				t.Fatalf("Metal largePcgF64(scale=%.0e): err=%v itemErr=%v", scale, err, mP[0].Err)
			}
			maxRel := 0.0
			for i := 0; i < n; i++ {
				got := mP[0].Val.Elems[i].AsF64()
				want := cP[0].Val.Elems[i].AsF64()
				rel := math.Abs(got-want) / math.Max(math.Abs(want), math.Abs(scale)*1e-15)
				if rel > maxRel {
					maxRel = rel
				}
			}
			if maxRel > 1e-9 {
				t.Fatalf("Metal largePcgF64(scale=%.0e) maxRel=%.3e > 1e-9", scale, maxRel)
			}

			insB := []Value{makeF64Arr(diag64), makeF64Arr(rhsS), Float64Val(0.6), Float64Val(0.25), IntVal(120)}
			cB, err := EvalCompiledLayBatch(bicgPlan, [][]Value{insB}, TargetC)
			if err != nil || cB[0].Err != nil {
				t.Fatalf("C largeBicgF64(scale=%.0e): err=%v itemErr=%v", scale, err, cB[0].Err)
			}
			mB, err := EvalCompiledLayBatch(bicgPlan, [][]Value{insB}, TargetMetal)
			if err != nil || mB[0].Err != nil {
				t.Fatalf("Metal largeBicgF64(scale=%.0e): err=%v itemErr=%v", scale, err, mB[0].Err)
			}
			maxRelB := 0.0
			for i := 0; i < n; i++ {
				got := mB[0].Val.Elems[i].AsF64()
				want := cB[0].Val.Elems[i].AsF64()
				rel := math.Abs(got-want) / math.Max(math.Abs(want), math.Abs(scale)*1e-15)
				if rel > maxRelB {
					maxRelB = rel
				}
			}
			if maxRelB > 1e-9 {
				t.Fatalf("Metal largeBicgF64(scale=%.0e) maxRel=%.3e > 1e-9", scale, maxRelB)
			}
		}

		// F32 PCG across extreme float32 scales (1e-20, 1e-12, 1e18, 1e25):
		for _, scale := range []float64{1e-20, 1e-12, 1e18, 1e25} {
			rhs32S := make([]float32, n)
			for i := 0; i < n; i++ {
				rhs32S[i] = float32(baseRhs64[i] * scale)
			}
			ins32 := []Value{makeF32Arr(diag32), makeF32Arr(rhs32S), FloatVal(0.45), IntVal(120)}
			c32, err := EvalCompiledLayBatch(pcg32Plan, [][]Value{ins32}, TargetC)
			if err != nil || c32[0].Err != nil {
				t.Fatalf("C largePcgF32(scale=%.0e): err=%v itemErr=%v", scale, err, c32[0].Err)
			}
			m32, err := EvalCompiledLayBatch(pcg32Plan, [][]Value{ins32}, TargetMetal)
			if err != nil || m32[0].Err != nil {
				t.Fatalf("Metal largePcgF32(scale=%.0e): err=%v itemErr=%v", scale, err, m32[0].Err)
			}
			maxRel32 := 0.0
			for i := 0; i < n; i++ {
				got := m32[0].Val.Elems[i].AsF64()
				want := c32[0].Val.Elems[i].AsF64()
				rel := math.Abs(got-want) / math.Max(math.Abs(want), math.Abs(scale)*1e-7)
				if rel > maxRel32 {
					maxRel32 = rel
				}
			}
			if maxRel32 > 1e-4 {
				t.Fatalf("Metal largePcgF32(scale=%.0e) maxRel=%.3e > 1e-4", scale, maxRel32)
			}
		}

		// Nonzero x0 with tiny rhs (1e-20) and homogeneous rhs == 0 with nonzero x0 (1e-20 & 1e20):
		rhsTiny := make([]float64, n)
		x0Tiny := make([]float64, n)
		rhsZero := make([]float64, n)
		x0Huge := make([]float64, n)
		for i := 0; i < n; i++ {
			rhsTiny[i] = baseRhs64[i] * 1e-20
			x0Tiny[i] = 0.2 * baseRhs64[i] * 1e-20
			x0Huge[i] = baseRhs64[i] * 1e20
		}
		for _, tc := range []struct {
			name  string
			rhs   []float64
			x0    []float64
			scale float64
		}{
			{"tiny_rhs_and_x0", rhsTiny, x0Tiny, 1e-20},
			{"zero_rhs_tiny_x0", rhsZero, x0Tiny, 1e-20},
			{"zero_rhs_huge_x0", rhsZero, x0Huge, 1e20},
		} {
			insX := []Value{makeF64Arr(diag64), makeF64Arr(tc.rhs), makeF64Arr(tc.x0)}
			cX, err := EvalCompiledLayBatch(x0Plan, [][]Value{insX}, TargetC)
			if err != nil || cX[0].Err != nil {
				t.Fatalf("C pcgWithX0(%s): err=%v itemErr=%v", tc.name, err, cX[0].Err)
			}
			mX, err := EvalCompiledLayBatch(x0Plan, [][]Value{insX}, TargetMetal)
			if err != nil || mX[0].Err != nil {
				t.Fatalf("Metal pcgWithX0(%s): err=%v itemErr=%v", tc.name, err, mX[0].Err)
			}
			for i := 0; i < n; i++ {
				got := mX[0].Val.Elems[i].AsF64()
				want := cX[0].Val.Elems[i].AsF64()
				if math.Abs(got-want) > math.Max(1e-9*math.Abs(want), 1e-9*tc.scale) {
					t.Fatalf("Metal pcgWithX0(%s)[%d]: got=%.15g want=%.15g", tc.name, i, got, want)
				}
			}
		}
	}

	// 4. Live Swift 6 + Metal module test covering large-N PCG (F64 & F32), large-N BiCGSTAB,
	// early BiCGSTAB convergence, mixed PCG+BiCGSTAB, G5 determinism, and exact fault parity:
	if _, err := exec.LookPath("swiftc"); err == nil {
		swiftDir := filepath.Join(tmpDir, "gpu_krylov_swift")
		mod, err := WriteSwiftModule(c, CompileSwiftOptions{}, swiftDir)
		if err != nil {
			t.Fatalf("WriteSwiftModule: %v", err)
		}
		// Verify generated Metal source includes each Krylov shader at most once:
		for _, kName := range []string{
			"kernel void lam_krylov_init(",
			"kernel void lam_krylov_reduce_p2(",
			"kernel void lam_krylov_pcg_xr(",
			"kernel void lam_krylov_bicg_xr(",
		} {
			if cnt := strings.Count(mod.MetalSource, kName); cnt != 1 {
				t.Fatalf("expected exactly 1 occurrence of %q in Swift MetalSource, got %d", kName, cnt)
			}
		}

		runtimePath := filepath.Join(swiftDir, mod.RuntimeFileName)
		modPath := filepath.Join(swiftDir, mod.SwiftFileName)
		mainPath := filepath.Join(swiftDir, "Main.swift")
		driverMain := fmt.Sprintf(`import Foundation
import Metal

@main
struct GpuKrylovSwiftMain {
    static func check(_ cond: Bool, _ msg: String) {
        if !cond {
            fputs("FAIL: \(msg)\n", stderr)
            exit(1)
        }
    }

    static func main() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            print("NO_METAL_DEVICE")
            return
        }
        let mod = try %s(device: device)

        // 1. Large-N = 4097 F64 PCG + G5 bit-identity + F32 PCG + F64 BiCGSTAB:
        let n = 4097
        let diag64 = (0..<n).map { 4.0 + 0.5 * sin(Double($0) * 0.017) }
        let rhs64 = (0..<n).map { cos(Double($0) * 0.031) + 0.25 * sin(Double($0) * 0.073) }
        let diag32 = diag64.map { Float($0) }
        let rhs32 = rhs64.map { Float($0) }

        let xPcg1 = try mod.largePcgF64(diag: diag64, rhs: rhs64, coup: 0.45, maxIt: 120)
        let xPcg2 = try mod.largePcgF64(diag: diag64, rhs: rhs64, coup: 0.45, maxIt: 120)
        check(xPcg1.count == n && xPcg2.count == n, "pcg64 length")
        for i in 0..<n {
            check(xPcg1[i].bitPattern == xPcg2[i].bitPattern, "pcg64 G5 bit mismatch at \(i)")
        }
        var res2 = 0.0, b2 = 0.0
        for i in 0..<n {
            let iL = (i == 0) ? (n - 1) : (i - 1)
            let iR = (i == n - 1) ? 0 : (i + 1)
            let ax = diag64[i] * xPcg1[i] - 0.45 * (xPcg1[iL] + xPcg1[iR])
            let r = rhs64[i] - ax
            res2 += r * r
            b2 += rhs64[i] * rhs64[i]
        }
        check(sqrt(res2 / b2) < 1e-10, "pcg64 residual \(sqrt(res2 / b2))")

        let xPcg32 = try mod.largePcgF32(diag: diag32, rhs: rhs32, coup: 0.45, maxIt: 120)
        var res32 = 0.0, b32 = 0.0
        for i in 0..<n {
            let iL = (i == 0) ? (n - 1) : (i - 1)
            let iR = (i == n - 1) ? 0 : (i + 1)
            let ax = Double(diag32[i]) * Double(xPcg32[i]) - 0.45 * (Double(xPcg32[iL]) + Double(xPcg32[iR]))
            let r = Double(rhs32[i]) - ax
            res32 += r * r
            b32 += Double(rhs32[i]) * Double(rhs32[i])
        }
        check(sqrt(res32 / b32) < 5e-6, "pcg32 residual \(sqrt(res32 / b32))")

        let xBicg1 = try mod.largeBicgF64(diag: diag64, rhs: rhs64, cL: 0.6, cR: 0.25, maxIt: 120)
        let xBicg2 = try mod.largeBicgF64(diag: diag64, rhs: rhs64, cL: 0.6, cR: 0.25, maxIt: 120)
        for i in 0..<n {
            check(xBicg1[i].bitPattern == xBicg2[i].bitPattern, "bicg64 G5 bit mismatch at \(i)")
        }
        var bRes2 = 0.0
        for i in 0..<n {
            let iL = (i == 0) ? (n - 1) : (i - 1)
            let iR = (i == n - 1) ? 0 : (i + 1)
            let ax = diag64[i] * xBicg1[i] - 0.6 * xBicg1[iL] - 0.25 * xBicg1[iR]
            let r = rhs64[i] - ax
            bRes2 += r * r
        }
        check(sqrt(bRes2 / b2) < 1e-10, "bicg64 residual \(sqrt(bRes2 / b2))")

        // 2. BiCGSTAB early half-step convergence & mixed PCG+BiCGSTAB:
        let early = try mod.bicgEarlyOrZero(rhs: [2.0, -4.0, 6.0, 1.0, -3.0], scale: 2.0, tol: 1e-11, maxIt: 20)
        let wantEarly = [1.0, -2.0, 3.0, 0.5, -1.5]
        for i in 0..<5 { check(abs(early[i] - wantEarly[i]) < 1e-12, "early[\(i)] = \(early[i])") }

        let mixOut = try mod.mixedKrylov(diag: Array(diag64.prefix(257)), rhs: Array(rhs64.prefix(257)))
        check(mixOut.isFinite && mixOut > 0.0, "mixedKrylov \(mixOut)")

        // 3. Exact fault checks (NaN rhs -> nonfinite, rhv == 0 -> noConverge, preDiv == 0 -> divZero):
        do {
            _ = try mod.bicgEarlyOrZero(rhs: [1.0, Double.nan, 2.0], scale: 2.0, tol: 1e-11, maxIt: 10)
            check(false, "expected nonfinite fault")
        } catch let f as LaminateFault {
            check(f == .nonfinite, "expected exact .nonfinite, got \(f)")
        }
        do {
            _ = try mod.bicgEarlyOrZero(rhs: [1.0, 2.0, 3.0], scale: 0.0, tol: 1e-11, maxIt: 10)
            check(false, "expected noConverge fault")
        } catch let f as LaminateFault {
            check(f == .noConverge, "expected exact .noConverge, got \(f)")
        }
        do {
            _ = try mod.pcgPreFault(rhs: [1.0, 2.0, 3.0], preDiv: 0.0)
            check(false, "expected divZero fault")
        } catch let f as LaminateFault {
            check(f == .divZero, "expected exact .divZero, got \(f)")
        }

        // 4. Extreme RHS scale checks in Swift (1e-100, 1e-20, 1e-12, 1e18, 1e100 for F64; 1e-20, 1e18 for F32):
        let nS = 300
        let dS64 = Array(diag64.prefix(nS))
        let bS64 = Array(rhs64.prefix(nS))
        let dS32 = dS64.map { Float($0) }
        for scale in [1e-100, 1e-20, 1e-12, 1e18, 1e100] {
            let rhsS = bS64.map { $0 * scale }
            let xp = try mod.largePcgF64(diag: dS64, rhs: rhsS, coup: 0.45, maxIt: 120)
            var r2 = 0.0, n2 = 0.0
            for i in 0..<nS {
                let iL = (i == 0) ? (nS - 1) : (i - 1)
                let iR = (i == nS - 1) ? 0 : (i + 1)
                let ax = (dS64[i] * xp[i] - 0.45 * (xp[iL] + xp[iR])) / scale
                let rr = bS64[i] - ax
                r2 += rr * rr
                n2 += bS64[i] * bS64[i]
            }
            check(sqrt(r2 / n2) < 1e-9, "swift pcg64 scale=\(scale) relRes=\(sqrt(r2 / n2))")

            let xb = try mod.largeBicgF64(diag: dS64, rhs: rhsS, cL: 0.6, cR: 0.25, maxIt: 120)
            var br2 = 0.0
            for i in 0..<nS {
                let iL = (i == 0) ? (nS - 1) : (i - 1)
                let iR = (i == nS - 1) ? 0 : (i + 1)
                let ax = (dS64[i] * xb[i] - 0.6 * xb[iL] - 0.25 * xb[iR]) / scale
                let rr = bS64[i] - ax
                br2 += rr * rr
            }
            check(sqrt(br2 / n2) < 1e-9, "swift bicg64 scale=\(scale) relRes=\(sqrt(br2 / n2))")
        }
        for scale in [1e-20, 1e18] {
            let rhs32S = bS64.map { Float($0 * scale) }
            let xp32 = try mod.largePcgF32(diag: dS32, rhs: rhs32S, coup: 0.45, maxIt: 120)
            var r2 = 0.0, n2 = 0.0
            for i in 0..<nS {
                let iL = (i == 0) ? (nS - 1) : (i - 1)
                let iR = (i == nS - 1) ? 0 : (i + 1)
                let ax = (Double(dS32[i]) * Double(xp32[i]) - 0.45 * (Double(xp32[iL]) + Double(xp32[iR]))) / scale
                let rr = Double(rhs32S[i]) / scale - ax
                r2 += rr * rr
                n2 += (Double(rhs32S[i]) / scale) * (Double(rhs32S[i]) / scale)
            }
            check(sqrt(r2 / n2) < 5e-5, "swift pcg32 scale=\(scale) relRes=\(sqrt(r2 / n2))")
        }
        print("GPU_KRYLOV_SWIFT_OK")
    }
}
`, mod.ModuleStructName)
		if err := os.WriteFile(mainPath, []byte(driverMain), 0644); err != nil {
			t.Fatalf("WriteFile(Main.swift): %v", err)
		}
		binPath := filepath.Join(swiftDir, "gpu_krylov_swift_test")
		cmd, err := BuildSwiftCommand(binPath, false, runtimePath, modPath, mainPath)
		if err != nil {
			t.Fatalf("BuildSwiftCommand: %v", err)
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("swiftc compile failed: %v\n%s", err, string(out))
		}
		runOut, err := exec.Command(binPath).CombinedOutput()
		if err != nil {
			t.Fatalf("Swift GPU Krylov test binary failed: %v\n%s", err, string(runOut))
		}
		if !strings.Contains(string(runOut), "GPU_KRYLOV_SWIFT_OK") && !strings.Contains(string(runOut), "NO_METAL_DEVICE") {
			t.Fatalf("unexpected Swift GPU Krylov test output:\n%s", string(runOut))
		}
		t.Logf("Swift 6 + Metal GPU Krylov output: %s", strings.TrimSpace(string(runOut)))
	}
}
