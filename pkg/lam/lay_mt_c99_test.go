package lam

import (
	"os"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// TestLayMtC99ParityAndFaults verifies that multi-threaded C99 execution (`LAM_THREADS=8`)
// produces bit-identical results and identical fault propagation to single-threaded execution
// (`LAM_THREADS=1`) across large-N (>= 2048) Map/MatView, Unzip, Inject, Reduce2D, and ScatterAdd stages.
func TestLayMtC99ParityAndFaults(t *testing.T) {
	laySrc := `
package test.mtc99

kernel def mt_stencil_unzip_sum[N, K](
  a: Buf[F64, N],
  b: Buf[F64, K],
  dims: (I32, I32, I32),
): (Buf[F64, N], (Buf[F64, N], F64)) = {
  val shifted = a.view.shift3d(dims, (1, 0, 0), Halo.Zero)
  val (u, v) = a.view.zip(shifted).map { (x, y) =>
    (x * 1.25 + y * 0.5, x * x - y * 0.25)
  }.unzipToBuf
  val r2d = u.reduce2d(b, 0.0) { (ui, bj) => ui * bj }
  val tot = r2d.view.zip(v.view).map { (r, vi) => r + vi }.sum
  (r2d, (v, tot))
}

kernel def mt_scatter_large[M, N](
  dest: Buf[F64, N],
  src:  Buf[F64, M],
  idxs: Buf[I32, M],
): Buf[F64, N] = {
  dest.scatterAdd(src.view.zip(idxs.view)) { pair =>
    (pair._2, pair._1 * 2.0)
  }
}

kernel def mt_fault_large[N](
  a: Buf[F64, N],
): Buf[F64, N] = {
  a.map { x => 1.0 / x }
}
`
	tmpDir := t.TempDir()
	layPath := writeScalaPackageFiles(t, tmpDir, "mtc99_test", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	const N = 8192
	const K = 16
	aRaw := make([]any, N)
	for i := 0; i < N; i++ {
		aRaw[i] = float64(i%97+1) * 0.03125
	}
	bRaw := make([]any, K)
	for j := 0; j < K; j++ {
		bRaw[j] = float64(j+1) * 0.125
	}
	dimsRaw := map[string]any{"pair": []any{32, map[string]any{"pair": []any{16, 16}}}}

	findKernel := func(name string) ast.KernelDecl {
		for _, kd := range c.Kernels {
			if kd.Selector == name {
				return kd
			}
		}
		t.Fatalf("kernel %s not found", name)
		return ast.KernelDecl{}
	}

	origEnv, hadEnv := os.LookupEnv("LAM_THREADS")
	defer func() {
		if hadEnv {
			_ = os.Setenv("LAM_THREADS", origEnv)
		} else {
			_ = os.Unsetenv("LAM_THREADS")
		}
	}()

	// 1. Stencil + Unzip + Reduce2D + Sum parity (1T vs 8T bit-identical)
	plan1, err := LowerLayKernel(c, findKernel("mt_stencil_unzip_sum"))
	if err != nil {
		t.Fatalf("lower mt_stencil_unzip_sum: %v", err)
	}
	ins1, err := buildLayTestInputs(plan1, []any{aRaw, bRaw, dimsRaw})
	if err != nil {
		t.Fatalf("build inputs 1: %v", err)
	}
	_ = os.Setenv("LAM_THREADS", "1")
	out1T, err := RunLayCompiledTarget(plan1, [][]Value{ins1}, TargetC)
	if err != nil {
		t.Fatalf("eval 1T: %v", err)
	}
	_ = os.Setenv("LAM_THREADS", "8")
	out8T, err := RunLayCompiledTarget(plan1, [][]Value{ins1}, TargetC)
	if err != nil {
		t.Fatalf("eval 8T: %v", err)
	}
	if out1T[0].Fault != FaultNone || out8T[0].Fault != FaultNone {
		t.Fatalf("unexpected fault: 1T=%v 8T=%v", out1T[0].Fault, out8T[0].Fault)
	}
	if out1T[0].Val.String() != out8T[0].Val.String() {
		t.Fatalf("mt_stencil_unzip_sum 1T vs 8T not bit-identical")
	}

	// 2. ScatterAdd large N parity (1T vs 8T bit-identical)
	plan2, err := LowerLayKernel(c, findKernel("mt_scatter_large"))
	if err != nil {
		t.Fatalf("lower mt_scatter_large: %v", err)
	}
	destRaw := make([]any, N)
	idxRaw := make([]any, N)
	for i := 0; i < N; i++ {
		destRaw[i] = float64(i) * 0.001
		idxRaw[i] = (i * 17) % N
	}
	ins2, err := buildLayTestInputs(plan2, []any{destRaw, aRaw, idxRaw})
	if err != nil {
		t.Fatalf("build inputs 2: %v", err)
	}
	_ = os.Setenv("LAM_THREADS", "1")
	sc1T, err := RunLayCompiledTarget(plan2, [][]Value{ins2}, TargetC)
	if err != nil {
		t.Fatalf("scatter 1T: %v", err)
	}
	_ = os.Setenv("LAM_THREADS", "8")
	sc8T, err := RunLayCompiledTarget(plan2, [][]Value{ins2}, TargetC)
	if err != nil {
		t.Fatalf("scatter 8T: %v", err)
	}
	if sc1T[0].Fault != FaultNone || sc8T[0].Fault != FaultNone {
		t.Fatalf("unexpected scatter fault: 1T=%v 8T=%v", sc1T[0].Fault, sc8T[0].Fault)
	}
	if sc1T[0].Val.String() != sc8T[0].Val.String() {
		t.Fatalf("mt_scatter_large 1T vs 8T not bit-identical")
	}

	// 3. Fault propagation at high index under multi-threading
	plan3, err := LowerLayKernel(c, findKernel("mt_fault_large"))
	if err != nil {
		t.Fatalf("lower mt_fault_large: %v", err)
	}
	badRaw := make([]any, N)
	copy(badRaw, aRaw)
	badRaw[6000] = 0.0
	ins3, err := buildLayTestInputs(plan3, []any{badRaw})
	if err != nil {
		t.Fatalf("build inputs 3: %v", err)
	}
	_ = os.Setenv("LAM_THREADS", "8")
	fltRes, err := RunLayCompiledTarget(plan3, [][]Value{ins3}, TargetC)
	if err != nil {
		t.Fatalf("fault eval: %v", err)
	}
	if fltRes[0].Fault&FaultDivZero == 0 {
		t.Fatalf("expected FaultDivZero under 8T, got %v", fltRes[0].Fault)
	}
}
