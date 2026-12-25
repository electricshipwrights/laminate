package main

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
	"github.com/electricshipwrights/laminate/pkg/lam"
)

func TestCLIScalaGradCheckStatsAndCompile(t *testing.T) {
	lam.InitLamPrimitives()
	tmpDir := t.TempDir()

	layPath := filepath.Join(tmpDir, "energy.lay")
	laySrc := `package hydro.demo

case class Mode(freq: F64, amp: F64)

@grad
def modeTerm(m: Mode, scale: F64, active: Bool): F64 = {
  val e = (m.freq * scale).sin * m.amp * m.amp
  select(active, e, 0.0d)
}

@grad
kernel def waveObjective[N](modes: Buf[Mode, N], scale: F64): F64 = {
  modes.view.map { m => modeTerm(m, scale, true) }.sum
}
`
	if err := os.WriteFile(layPath, []byte(laySrc), 0644); err != nil {
		t.Fatal(err)
	}

	probsPath := filepath.Join(tmpDir, "problems.json")
	probsJSON := `[
  {
    "id": "waveObjective",
    "tol": 1e-6,
    "tests": [
      {
        "in": [
          [{"freq": 0.7, "amp": 1.2}, {"freq": 1.3, "amp": -0.8}, {"freq": 0.4, "amp": 0.9}],
          1.15
        ],
        "out": []
      }
    ]
  }
]`
	if err := os.WriteFile(probsPath, []byte(probsJSON), 0644); err != nil {
		t.Fatal(err)
	}

	// 1. `lam grad <path.lay> -out <dump.lay>`
	dumpPath := filepath.Join(tmpDir, "dump.lay")
	if err := cmdGrad([]string{"-out", dumpPath, layPath}); err != nil {
		t.Fatalf("cmdGrad failed: %v", err)
	}
	dumpBytes, err := os.ReadFile(dumpPath)
	if err != nil {
		t.Fatal(err)
	}
	dump := string(dumpBytes)
	for _, want := range []string{"@synthesized", "grad modeTerm", "grad waveObjective[N]", "opaque type Tape"} {
		if !strings.Contains(dump, want) {
			t.Fatalf("expected dump to contain %q, got:\n%s", want, dump)
		}
	}
	// Verify paste-safety rejection:
	if _, pErr := ast.ParseScalaLay(dump); pErr == nil {
		t.Fatalf("expected ParseScalaLay to reject @synthesized dump")
	}
	// Verify `-write` is rejected on Scala `.lay`:
	if wErr := cmdGrad([]string{"-write", layPath}); wErr == nil {
		t.Fatalf("expected cmdGrad -write to fail on Scala .lay")
	}

	// 2. `lam stats -corpus <path.lay> -problems <probs.json>`
	if err := cmdStats([]string{"-corpus", layPath, "-problems", probsPath}); err != nil {
		t.Fatalf("cmdStats failed: %v", err)
	}

	// 3. `lam check -corpus <path.lay> -problems <probs.json> -grad`
	if lam.HasCCompiler() {
		if err := cmdCheck([]string{"-corpus", layPath, "-problems", probsPath, "-backend", "c-emu", "-grad"}); err != nil {
			t.Fatalf("cmdCheck -grad failed: %v", err)
		}

		// 4. `lam compile -corpus <path.lay> -entry waveObjective.vjp -out <buildDir>`
		buildDir := filepath.Join(tmpDir, "build_vjp")
		if err := cmdCompile([]string{"-corpus", layPath, "-entry", "waveObjective.vjp", "-out", buildDir}); err != nil {
			t.Fatalf("cmdCompile waveObjective.vjp failed: %v", err)
		}
		cHeader, err := os.ReadFile(filepath.Join(buildDir, "kernel.h"))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(cHeader), "lam_hydro__demo__waveObjective__vjp") {
			t.Fatalf("expected injective C99 symbol lam_hydro__demo__waveObjective__vjp in kernel.h, got:\n%s", string(cHeader))
		}

		// 5. `lam compile -target web -out <webDir> <layPath>` (source-only C-ABI bundle, no JS/TS)
		webDir := filepath.Join(tmpDir, "build_web")
		if err := cmdCompile([]string{"-target", "web", "-out", webDir, layPath}); err != nil {
			t.Fatalf("cmdCompile -target web failed: %v", err)
		}
		for _, f := range []string{"manifest.json", "kernels.metal", "lam_bundle_abi.h", "lam_bundle_registry.m", "c_k0.c"} {
			if _, err := os.Stat(filepath.Join(webDir, f)); err != nil {
				t.Fatalf("expected %s in -target web output: %v", f, err)
			}
		}
		for _, gone := range []string{"kernels.d.ts", "kernels.js"} {
			if _, err := os.Stat(filepath.Join(webDir, gone)); err == nil {
				t.Fatalf("did not expect %s in -target web output", gone)
			}
		}

		// 6. `lam compile -target lamp -out <lampDir> <layPath>` (clean 3-file .lamp plugin bundle on macOS)
		if runtime.GOOS == "darwin" {
			lampDir := filepath.Join(tmpDir, "demo.lamp")
			if err := cmdCompile([]string{"-target", "lamp", "-out", lampDir, layPath}); err != nil {
				t.Fatalf("cmdCompile -target lamp failed: %v", err)
			}
			for _, f := range []string{"manifest.json", "libkernels.dylib"} {
				if _, err := os.Stat(filepath.Join(lampDir, f)); err != nil {
					t.Fatalf("expected %s in .lamp output: %v", f, err)
				}
			}
			_, errLib := os.Stat(filepath.Join(lampDir, "kernels.metallib"))
			_, errSrc := os.Stat(filepath.Join(lampDir, "kernels.metal"))
			if errLib != nil && errSrc != nil {
				t.Fatalf("expected kernels.metallib or kernels.metal in .lamp output")
			}
			for _, gone := range []string{"kernels.d.ts", "kernels.js", "lam_bundle_abi.h", "lam_bundle_registry.m", "c_k0.c"} {
				if _, err := os.Stat(filepath.Join(lampDir, gone)); err == nil {
					t.Fatalf("did not expect intermediate file %s in .lamp output", gone)
				}
			}
		}
	}
}
