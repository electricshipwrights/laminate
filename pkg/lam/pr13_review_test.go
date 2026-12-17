package lam

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestPR13SecondReviewRegressions(t *testing.T) {
	backend := activeGradBackend()
	t.Logf("HasMetalDevice=%v backend=%s", HasMetalDevice(), backend)

	// 1. Host per-leaf fault tracking for kernels WITH buffers (`scanmix`, `mapmix`, and stage-captured `Arr`),
	//    unpicked constant-fault `select` arm (`e3`), and runtime-indexed `.lam` struct table at `F64`.
	t.Run("host_per_leaf_faults_with_buffers_and_unpicked_const_fault_select", func(t *testing.T) {
		tmpDir := t.TempDir()
		lamSrc := `
package p13

case class G(x, w)

val Gs = Arr(G(0.1, 1.0), G(0.2, 0.5), G(0.3, 0.25))

def gWeightScale(i, x) = Gs(i).w * x
`
		laySrc := `
package p13

val Deg: Arr[F32, 3] = Arr(0.0f, 2.0f, 4.0f)

kernel def scanmix[N](b: Buf[F32, N], xs: Arr[F32, 4], q: I32): F32 =
  b.view.sum + xs.scan(0.0f) { (acc, x) => acc + 1.0f / x }(q)

kernel def mapmix[N](b: Buf[F32, N], xs: Arr[F32, 4], q: I32): F32 =
  b.view.sum + xs.map { x => 1.0f / x }(q)

kernel def stagecap[N](b: Buf[F32, N], xs: Arr[F32, 4], q: I32): F32 = {
  val ys = xs.map { x => 1.0f / x }
  b.view.map { u => u + ys(q) }.sum
}

kernel def e3(x: F32): F32 =
  Deg.foldLeft(0.0f) { (a, d) => a + select(x > d, 1.0f / d, 0.0f) }

kernel def tableF64(i: I32, x: F64): F64 =
  gWeightScale(i, x)
`
		layPath := writeScalaPackageFiles(t, tmpDir, "p13", lamSrc, laySrc)
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		probs := parseTestProblemsJSON(t, `[
			{
				"id": "scanmix",
				"tests": [
					{"in": [[1.0, 2.0], [1.0, 2.0, 4.0, 0.0], 2], "out": 4.75},
					{"in": [[1.0, 2.0], [1.0, 2.0, 4.0, 0.0], 3], "fault": "FAULT_DIV_ZERO"}
				]
			},
			{
				"id": "mapmix",
				"tests": [
					{"in": [[1.0, 2.0], [1.0, 2.0, 4.0, 0.0], 2], "out": 3.25},
					{"in": [[1.0, 2.0], [1.0, 2.0, 4.0, 0.0], 3], "fault": "FAULT_DIV_ZERO"}
				]
			},
			{
				"id": "stagecap",
				"tests": [
					{"in": [[1.0, 2.0], [1.0, 2.0, 4.0, 0.0], 2], "out": 3.5},
					{"in": [[1.0, 2.0], [1.0, 2.0, 4.0, 0.0], 3], "fault": "FAULT_DIV_ZERO"}
				]
			},
			{
				"id": "e3",
				"tests": [
					{"in": [-1.0], "out": 0.0},
					{"in": [5.0], "fault": "FAULT_DIV_ZERO"}
				]
			},
			{
				"id": "tableF64",
				"tests": [
					{"in": [0, 3.5], "out": 3.5},
					{"in": [1, 3.5], "out": 1.75},
					{"in": [2, 3.5], "out": 0.875}
				]
			}
		]`)
		if _, err := VerifyLamCorpus(c, probs, false, backend); err != nil {
			t.Fatalf("VerifyLamCorpus(backend=%s) failed: %v", backend, err)
		}
	})

	// 2. Self-applied higher-order block must return a clean error rather than overflowing the Go stack.
	t.Run("self_applied_block_returns_clean_error", func(t *testing.T) {
		tmpDir := t.TempDir()
		lamSrc := `
package selfapp

def sapp(f) = f(f)
def omega(x) = sapp { g => g(g) } + x
`
		laySrc := `
package selfapp

kernel def runOmega(x: F64): F64 = omega(x)
`
		layPath := writeScalaPackageFiles(t, tmpDir, "selfapp", lamSrc, laySrc)
		_, err := ast.LoadCorpusFile(layPath)
		if err == nil {
			t.Fatalf("expected clean error on self-applied higher-order block, got nil")
		}
	})

	// 3. CLI `check` and `stats` reject stray positional arguments, and bundled `stdlib` creates zero temp dirs.
	t.Run("cli_stray_args_and_zero_stdlib_tempdirs", func(t *testing.T) {
		tmpDir := t.TempDir()
		binPath := filepath.Join(tmpDir, "lam_bin")
		buildCmd := exec.Command("go", "build", "-buildvcs=false", "-o", binPath, "../../cmd/lam")
		if out, err := buildCmd.CombinedOutput(); err != nil {
			t.Fatalf("go build cmd/lam failed: %v\n%s", err, string(out))
		}

		// Standalone `.lay` outside the repo with NO local `stdlib/` copy, using bundled `stdlib.complex.*`:
		pkgDir := filepath.Join(tmpDir, "standalone")
		if err := os.MkdirAll(pkgDir, 0755); err != nil {
			t.Fatal(err)
		}
		layPath := filepath.Join(pkgDir, "standalone.lay")
		probsPath := filepath.Join(pkgDir, "problems.json")
		layContent := `package standalone
import stdlib.complex.*

kernel def mag2(re: F64, im: F64): F64 = Complex(re, im).normSq
`
		probsContent := `[{"id": "mag2", "tests": [{"in": [3.0, 4.0], "out": 25.0}]}]`
		if err := os.WriteFile(layPath, []byte(layContent), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(probsPath, []byte(probsContent), 0644); err != nil {
			t.Fatal(err)
		}

		isolatedTmp := filepath.Join(tmpDir, "isolated_tmp")
		if err := os.MkdirAll(isolatedTmp, 0755); err != nil {
			t.Fatal(err)
		}
		statsCmd := exec.Command(binPath, "stats", "-corpus", layPath, "-problems", probsPath)
		statsCmd.Env = append(os.Environ(), "TMPDIR="+isolatedTmp)
		if out, err := statsCmd.CombinedOutput(); err != nil {
			t.Fatalf("lam stats standalone failed: %v\n%s", err, string(out))
		}
		checkCmd := exec.Command(binPath, "check", "-all", "-backend", "vm", "-corpus", layPath, "-problems", probsPath)
		checkCmd.Env = append(os.Environ(), "TMPDIR="+isolatedTmp)
		if out, err := checkCmd.CombinedOutput(); err != nil {
			t.Fatalf("lam check standalone failed: %v\n%s", err, string(out))
		}
		entries, err := os.ReadDir(isolatedTmp)
		if err != nil {
			t.Fatal(err)
		}
		for _, ent := range entries {
			if strings.HasPrefix(ent.Name(), "laminate-stdlib-") {
				t.Fatalf("unexpected temp directory %q left behind in TMPDIR", ent.Name())
			}
		}

		// Stray positional arguments on `check` and `stats` must fail with non-zero exit code:
		badCheckOut, err := exec.Command(binPath, "check", "-corpus", layPath, "-problems", probsPath, "stray", "-grad", "-backend", "all").CombinedOutput()
		if err == nil || !strings.Contains(string(badCheckOut), "unexpected positional argument") {
			t.Fatalf("expected lam check to reject stray positional argument, got err=%v out=%s", err, string(badCheckOut))
		}
		badStatsOut, err := exec.Command(binPath, "stats", "-corpus", layPath, "-problems", probsPath, "stray", "-problems", "nonexistent.json").CombinedOutput()
		if err == nil || !strings.Contains(string(badStatsOut), "unexpected positional argument") {
			t.Fatalf("expected lam stats to reject stray positional argument, got err=%v out=%s", err, string(badStatsOut))
		}
	})
}
