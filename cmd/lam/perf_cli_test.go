package main

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/lam"
)

func captureStdout(t *testing.T, fn func() error) (string, error) {
	t.Helper()
	origStdout := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	var buf bytes.Buffer
	done := make(chan struct{})
	go func() {
		_, _ = io.Copy(&buf, r)
		close(done)
	}()
	runErr := fn()
	_ = w.Close()
	os.Stdout = origStdout
	<-done
	_ = r.Close()
	return buf.String(), runErr
}

func TestCLIPerfHintsStrictPerfAndBudgets(t *testing.T) {
	lam.InitLamPrimitives()
	tmpDir := t.TempDir()

	warnLayPath := filepath.Join(tmpDir, "warn.lay")
	warnLaySrc := `package demo.perf

kernel def unfusedPair[N](u: Buf[F32, N]): (Buf[F32, N], Buf[F32, N]) = {
  val a = u.map { x => x * 2.0f }
  val b = u.map { x => x + 1.0f }
  (a, b)
}
`
	if err := os.WriteFile(warnLayPath, []byte(warnLaySrc), 0644); err != nil {
		t.Fatal(err)
	}

	probsPassPath := filepath.Join(tmpDir, "problems_pass.json")
	probsPassJSON := `[
  {
    "id": "unfusedPair",
    "max_dispatches": 2,
    "max_w_dyn": 2.5,
    "tests": [
      {
        "in": [[1.0, 3.0]],
        "out": {"pair": [[2.0, 6.0], [2.0, 4.0]]}
      }
    ]
  }
]`
	if err := os.WriteFile(probsPassPath, []byte(probsPassJSON), 0644); err != nil {
		t.Fatal(err)
	}

	// 1. Default `lam check` prints `=== Performance Hints ===` AND exits 0 (backwards compatible).
	outCheck, err := captureStdout(t, func() error {
		return cmdCheck([]string{"-corpus", warnLayPath, "-problems", probsPassPath})
	})
	if err != nil {
		t.Fatalf("expected default cmdCheck to exit 0 despite perf warning, got: %v\nOutput:\n%s", err, outCheck)
	}
	if !strings.Contains(outCheck, "=== Performance Hints ===") || !strings.Contains(outCheck, "PERF_UNFUSED_SIBLING_STAGES") {
		t.Fatalf("expected cmdCheck output to include PERF_UNFUSED_SIBLING_STAGES hint, got:\n%s", outCheck)
	}
	if !strings.Contains(outCheck, "[perf: dispatches=2<=2, W_dyn=2.00<=2.5]") {
		t.Fatalf("expected cmdCheck PASS line to display perf budget tag, got:\n%s", outCheck)
	}

	// 2. `lam check -no-perf-hints` suppresses hints and exits 0.
	outQuiet, err := captureStdout(t, func() error {
		return cmdCheck([]string{"-corpus", warnLayPath, "-problems", probsPassPath, "-no-perf-hints"})
	})
	if err != nil {
		t.Fatalf("expected cmdCheck -no-perf-hints to exit 0, got: %v", err)
	}
	if strings.Contains(outQuiet, "=== Performance Hints ===") {
		t.Fatalf("expected -no-perf-hints to suppress Performance Hints section, got:\n%s", outQuiet)
	}

	// 3. `lam check -strict-perf` prints hints AND fails with non-zero error.
	outStrict, err := captureStdout(t, func() error {
		return cmdCheck([]string{"-corpus", warnLayPath, "-problems", probsPassPath, "-strict-perf"})
	})
	if err == nil || !strings.Contains(err.Error(), "strict-perf") {
		t.Fatalf("expected cmdCheck -strict-perf to return strict-perf error, got err=%v\nOutput:\n%s", err, outStrict)
	}
	if !strings.Contains(outStrict, "PERF_UNFUSED_SIBLING_STAGES") {
		t.Fatalf("expected cmdCheck -strict-perf output to show failing hint, got:\n%s", outStrict)
	}

	// 4. `lam stats` prints `=== Performance Hints ===` when warnings exist (exit 0 by default),
	//    and `lam stats -strict-perf` fails with a non-zero strict-perf error!
	outStats, err := captureStdout(t, func() error {
		return cmdStats([]string{"-corpus", warnLayPath, "-problems", probsPassPath})
	})
	if err != nil {
		t.Fatalf("cmdStats failed: %v", err)
	}
	if !strings.Contains(outStats, "=== Performance Hints ===") || !strings.Contains(outStats, "PERF_UNFUSED_SIBLING_STAGES") {
		t.Fatalf("expected cmdStats to print Performance Hints section, got:\n%s", outStats)
	}

	outStatsStrict, err := captureStdout(t, func() error {
		return cmdStats([]string{"-corpus", warnLayPath, "-strict-perf"})
	})
	if err == nil || !strings.Contains(err.Error(), "strict-perf") {
		t.Fatalf("expected cmdStats -strict-perf to fail on corpus with PERF_* warnings, got err=%v\nOutput:\n%s", err, outStatsStrict)
	}
	if !strings.Contains(outStatsStrict, "PERF_UNFUSED_SIBLING_STAGES") {
		t.Fatalf("expected cmdStats -strict-perf output to include failing PERF_* hint, got:\n%s", outStatsStrict)
	}

	// 5. Clean fused version has 0 noise in `lam stats` and passes `lam check -strict-perf`,
	//    and fails `lam check` when `max_dispatches` or `max_w_dyn` budget is tightened below actual cost.
	cleanLayPath := filepath.Join(tmpDir, "clean.lay")
	cleanLaySrc := `package demo.perf_clean

kernel def fusedPair[N](u: Buf[F32, N]): (Buf[F32, N], Buf[F32, N]) = {
  u.view.map { x => (x * 2.0f, x + 1.0f) }.unzipToBuf
}
`
	if err := os.WriteFile(cleanLayPath, []byte(cleanLaySrc), 0644); err != nil {
		t.Fatal(err)
	}
	cleanProbsPath := filepath.Join(tmpDir, "clean_probs.json")
	cleanProbsJSON := `[
  {
    "id": "fusedPair",
    "max_dispatches": 1,
    "max_w_dyn": 2.0,
    "tests": [
      {
        "in": [[1.0, 3.0]],
        "out": {"pair": [[2.0, 6.0], [2.0, 4.0]]}
      }
    ]
  }
]`
	if err := os.WriteFile(cleanProbsPath, []byte(cleanProbsJSON), 0644); err != nil {
		t.Fatal(err)
	}

	outCleanStats, err := captureStdout(t, func() error {
		return cmdStats([]string{"-corpus", cleanLayPath, "-problems", cleanProbsPath})
	})
	if err != nil {
		t.Fatalf("clean cmdStats failed: %v", err)
	}
	if strings.Contains(outCleanStats, "=== Performance Hints ===") {
		t.Fatalf("expected 0 noise (no Performance Hints section) on clean corpus, got:\n%s", outCleanStats)
	}

	if _, err := captureStdout(t, func() error {
		return cmdStats([]string{"-corpus", cleanLayPath, "-strict-perf"})
	}); err != nil {
		t.Fatalf("expected clean corpus to pass cmdStats -strict-perf, got: %v", err)
	}

	if _, err := captureStdout(t, func() error {
		return cmdCheck([]string{"-corpus", cleanLayPath, "-problems", cleanProbsPath, "-strict-perf"})
	}); err != nil {
		t.Fatalf("expected clean corpus to pass cmdCheck -strict-perf, got: %v", err)
	}

	tightProbsPath := filepath.Join(tmpDir, "tight_probs.json")
	tightProbsJSON := `[
  {
    "id": "fusedPair",
    "max_dispatches": 1,
    "max_w_dyn": 1.0,
    "tests": [
      {
        "in": [[1.0, 3.0]],
        "out": {"pair": [[2.0, 6.0], [2.0, 4.0]]}
      }
    ]
  }
]`
	if err := os.WriteFile(tightProbsPath, []byte(tightProbsJSON), 0644); err != nil {
		t.Fatal(err)
	}
	outFailBudget, err := captureStdout(t, func() error {
		return cmdCheck([]string{"-corpus", cleanLayPath, "-problems", tightProbsPath})
	})
	if err == nil || !strings.Contains(outFailBudget, "performance budget exceeded") {
		t.Fatalf("expected tight max_w_dyn budget to fail cmdCheck, got err=%v\nOutput:\n%s", err, outFailBudget)
	}
}
