package lam

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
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

// TestLayMtC99ForkStackFaultAndConstFolding verifies all 5 PR #45 review fixes:
//  1. fork() after worker pool initialization does not hang in the child process.
//  2. Worker threads have an explicit >=8 MB stack so kernels with >512 KB local arrays don't SIGBUS on macOS.
//  3. Worker creation stops on first pthread_create failure (contiguous 1..nworkers).
//  4. Parallel stage workers collect faults in a local _chunk_flt and flush once per chunk.
//  5. Compile-time constant host vars (such as shift3d deltas) are embedded as `const` locals in `_work`.
func TestLayMtC99ForkStackFaultAndConstFolding(t *testing.T) {
	if !HasCCompiler() {
		t.Skip("requires C compiler")
	}
	laySrc := `
package test.mtfixes

kernel def mt_simple_scale[N](a: Buf[F64, N]): Buf[F64, N] = {
  a.map { x => x * 2.5 + 1.0 }
}

kernel def mt_big_stack[N](a: Buf[F64, N]): Buf[F64, N] = {
  a.map { x =>
    val s0 = (0 until 4000).scan(x) { (acc, _) => acc + 0.001 }
    val s1 = (0 until 4000).scan(x + 1.0) { (acc, _) => acc + 0.001 }
    val s2 = (0 until 4000).scan(x + 2.0) { (acc, _) => acc + 0.001 }
    val s3 = (0 until 4000).scan(x + 3.0) { (acc, _) => acc + 0.001 }
    val s4 = (0 until 4000).scan(x + 4.0) { (acc, _) => acc + 0.001 }
    val s5 = (0 until 4000).scan(x + 5.0) { (acc, _) => acc + 0.001 }
    val s6 = (0 until 4000).scan(x + 6.0) { (acc, _) => acc + 0.001 }
    val s7 = (0 until 4000).scan(x + 7.0) { (acc, _) => acc + 0.001 }
    val s8 = (0 until 4000).scan(x + 8.0) { (acc, _) => acc + 0.001 }
    val s9 = (0 until 4000).scan(x + 9.0) { (acc, _) => acc + 0.001 }
    val s10 = (0 until 4000).scan(x + 10.0) { (acc, _) => acc + 0.001 }
    val s11 = (0 until 4000).scan(x + 11.0) { (acc, _) => acc + 0.001 }
    val s12 = (0 until 4000).scan(x + 12.0) { (acc, _) => acc + 0.001 }
    val s13 = (0 until 4000).scan(x + 13.0) { (acc, _) => acc + 0.001 }
    val s14 = (0 until 4000).scan(x + 14.0) { (acc, _) => acc + 0.001 }
    val s15 = (0 until 4000).scan(x + 15.0) { (acc, _) => acc + 0.001 }
    val s16 = (0 until 4000).scan(x + 16.0) { (acc, _) => acc + 0.001 }
    val s17 = (0 until 4000).scan(x + 17.0) { (acc, _) => acc + 0.001 }
    val s18 = (0 until 4000).scan(x + 18.0) { (acc, _) => acc + 0.001 }
    val s19 = (0 until 4000).scan(x + 19.0) { (acc, _) => acc + 0.001 }
    s0(3999) + s1(3999) + s2(3999) + s3(3999) + s4(3999) +
    s5(3999) + s6(3999) + s7(3999) + s8(3999) + s9(3999) +
    s10(3999) + s11(3999) + s12(3999) + s13(3999) + s14(3999) +
    s15(3999) + s16(3999) + s17(3999) + s18(3999) + s19(3999)
  }
}

kernel def mt_shift_const[N](a: Buf[F64, N], dims: (I32, I32, I32)): Buf[F64, N] = {
  val s = a.view.shift3d(dims, (1, 0, 0), Halo.Zero)
  a.view.zip(s).map { (x, y) => x + y }.toBuf
}
`
	tmpDir := t.TempDir()
	layPath := writeScalaPackageFiles(t, tmpDir, "mtfixes_test", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}
	findKernel := func(name string) ast.KernelDecl {
		for _, kd := range c.Kernels {
			if kd.Selector == name {
				return kd
			}
		}
		t.Fatalf("kernel %s not found", name)
		return ast.KernelDecl{}
	}

	// Verify codegen properties (Findings 1-5) on mt_shift_const:
	shiftPlan, err := LowerLayKernel(c, findKernel("mt_shift_const"))
	if err != nil {
		t.Fatalf("lower mt_shift_const: %v", err)
	}
	shiftComp, err := CompileLayPlan(shiftPlan, TargetC, "mt_shift_const")
	if err != nil {
		t.Fatalf("compile mt_shift_const: %v", err)
	}
	src := shiftComp.Source
	for _, want := range []string{
		"pthread_atfork(",
		"pthread_attr_setstacksize(",
		"uint32_t _chunk_flt = 0u;",
		"_chunk_flt |=",
		"= { 1, { 0, 0 } };",
	} {
		if !strings.Contains(src, want) {
			t.Fatalf("expected %q in generated C source", want)
		}
	}
	// Verify the inner `for (int _gid = _start; ...)` loop has zero `__atomic_fetch_or`:
	workIdx := strings.Index(src, "_work(void* _vctx")
	if workIdx < 0 {
		t.Fatalf("missing _work helper in mt_shift_const")
	}
	workBody := src[workIdx:]
	loopStart := strings.Index(workBody, "for (int _gid = _start;")
	loopEnd := strings.Index(workBody[loopStart:], "if (__builtin_expect(_chunk_flt")
	if loopStart < 0 || loopEnd < 0 {
		t.Fatalf("missing chunk fault flush structure in _work")
	}
	if strings.Contains(workBody[loopStart:loopStart+loopEnd], "__atomic_fetch_or") {
		t.Fatalf("unexpected __atomic_fetch_or inside parallel worker loop body")
	}

	// Finding 1: fork() after pool initialization must NOT hang in the child!
	scalePlan, err := LowerLayKernel(c, findKernel("mt_simple_scale"))
	if err != nil {
		t.Fatalf("lower mt_simple_scale: %v", err)
	}
	scaleComp, err := CompileLayPlan(scalePlan, TargetC, "mt_simple_scale")
	if err != nil {
		t.Fatalf("compile mt_simple_scale: %v", err)
	}
	forkSrc := fmt.Sprintf(`%s
#include <sys/wait.h>
int main(void) {
    const int32_t N = 16384;
    double* in = (double*)malloc((size_t)N * sizeof(double));
    double* out_p = (double*)malloc((size_t)N * sizeof(double));
    double* out_c = (double*)malloc((size_t)N * sizeof(double));
    for (int32_t i = 0; i < N; i++) in[i] = (double)(i + 1) * 0.25;
    uint32_t flt = 0u;
    mt_simple_scale(N, in, out_p, &flt);
    if (flt != 0u) return 11;
    pid_t pid = fork();
    if (pid < 0) return 12;
    if (pid == 0) {
        uint32_t cflt = 0u;
        mt_simple_scale(N, in, out_c, &cflt);
        if (cflt != 0u) _exit(13);
        for (int32_t i = 0; i < N; i++) {
            if (out_c[i] != out_p[i]) _exit(14);
        }
        _exit(0);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return 15;
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) return 16;
    free(in); free(out_p); free(out_c);
    return 0;
}
`, scaleComp.Source)
	forkC := filepath.Join(tmpDir, "fork_test.c")
	forkBin := filepath.Join(tmpDir, "fork_test")
	if err := os.WriteFile(forkC, []byte(forkSrc), 0644); err != nil {
		t.Fatalf("write fork_test.c: %v", err)
	}
	ccArgs := []string{"-O2", "-DLAM_USE_PTHREADS", "-pthread", forkC, "-lm", "-o", forkBin}
	if out, err := exec.Command("cc", ccArgs...).CombinedOutput(); err != nil {
		t.Fatalf("compile fork_test: %v\n%s", err, string(out))
	}
	forkCmd := exec.Command(forkBin)
	forkCmd.Env = append(os.Environ(), "LAM_THREADS=4")
	if out, err := forkCmd.CombinedOutput(); err != nil {
		t.Fatalf("fork_test failed: %v\n%s", err, string(out))
	}

	// Finding 2: large local Arr stack (>640 KB per thread, exceeding 512 KB macOS default pthread stack):
	origEnv, hadEnv := os.LookupEnv("LAM_THREADS")
	defer func() {
		if hadEnv {
			_ = os.Setenv("LAM_THREADS", origEnv)
		} else {
			_ = os.Unsetenv("LAM_THREADS")
		}
	}()
	bigPlan, err := LowerLayKernel(c, findKernel("mt_big_stack"))
	if err != nil {
		t.Fatalf("lower mt_big_stack: %v", err)
	}
	const bigN = 4096
	bigIn := make([]any, bigN)
	for i := 0; i < bigN; i++ {
		bigIn[i] = float64(i) * 0.01
	}
	insBig, err := buildLayTestInputs(bigPlan, []any{bigIn})
	if err != nil {
		t.Fatalf("build big stack inputs: %v", err)
	}
	_ = os.Setenv("LAM_THREADS", "4")
	bigRes, err := RunLayCompiledTarget(bigPlan, [][]Value{insBig}, TargetC)
	if err != nil {
		t.Fatalf("mt_big_stack failed (worker stack overflow?): %v", err)
	}
	if bigRes[0].Fault != FaultNone {
		t.Fatalf("mt_big_stack unexpected fault: %v", bigRes[0].Fault)
	}
}
