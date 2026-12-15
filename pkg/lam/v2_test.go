package lam

import (
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func evalVMBodyFloats(t *testing.T, c *ast.Corpus, body ast.Body, paramNames []string, inVals []Value) []float32 {
	t.Helper()
	vm := NewVM(c)
	val, err := vm.EvalBodyWithParams(body, paramNames, inVals)
	if err != nil {
		t.Fatalf("VM eval failed: %v\ncode: %s", err, ast.FormatBodyInline(body))
	}
	var out []float32
	FlattenValue(val, &out)
	return out
}

func evalVMMethodFloats(t *testing.T, c *ast.Corpus, md ast.MethodDecl, inVals []Value) []float32 {
	t.Helper()
	vm := NewVM(c)
	val, err := vm.EvalMethod(md, inVals)
	if err != nil {
		t.Fatalf("VM eval %s failed: %v", md.Key(), err)
	}
	var out []float32
	FlattenValue(val, &out)
	return out
}

func evalVMKernelFloats(t *testing.T, c *ast.Corpus, kd ast.KernelDecl, inVals []Value) []float32 {
	t.Helper()
	vm := NewVM(c)
	val, err := vm.EvalKernel(kd, inVals)
	if err != nil {
		t.Fatalf("VM eval kernel %s failed: %v", kd.Selector, err)
	}
	var out []float32
	FlattenValue(val, &out)
	return out
}

func TestZeroSSAShapesTraitsConstantsAndAD(t *testing.T) {
	InitLamPrimitives()

	src := `
module Demo

shape Pair2 {
    Float a.
    Float b
}

Weights2 := 2 iota collect: [ :i | (i + 1) * 0.5 ].

Number >> sq [
    self * self
]

Value >> dupTuple [
    { self. self }
]

Pair2 >> polyTerm [
    | swapped x y num den |
    swapped := Pair2 a: self b b: self a.
    x := swapped a.
    y := swapped b.
    num := x exp * y sin.
    den := (y > 0.4) select: y sqrt * 2.5 else: y sq + 1.5.
    num / den
]

kernel pureRoute: Pair2 p -> Pair2 [
    | t l r |
    t := p asTuple.
    { l. r } := t.
    Pair2 a: r b: l
]

kernel mappedEval: Pair2[2] pts weights: f32[2] ws bias: f32 bias -> f32 [
    | shifted terms prods |
    shifted := ws with: Weights2 collect: [ :w :c | w + bias + (c - c) ].
    terms := pts collect: [ :p | p polyTerm ].
    prods := terms with: shifted collect: [ :t :w | t * w ].
    prods inject: 0.0 into: [ :s :v | s + v ]
]
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus failed: %v", err)
	}

	probs := []LamProblem{
		{
			ID: "pureRoute:",
			Tests: []LamTestCase{
				{
					In:  []any{map[string]any{"a": 3.0, "b": 7.0}},
					Out: map[string]any{"a": 7.0, "b": 3.0},
				},
			},
		},
		{
			ID: "mappedEval:weights:bias:",
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{
							map[string]any{"a": 0.6, "b": 0.8},
							map[string]any{"a": 0.2, "b": -0.3},
						},
						[]any{1.5, 2.0},
						0.5,
					},
					Out: 0.0,
				},
			},
		},
	}

	km := c.KernelMap()
	inVals, _, _, _, err := SpecializeKernelFromJSON(c, km["mappedEval:weights:bias:"], probs[1].Tests[0].In, nil)
	if err != nil {
		t.Fatalf("SpecializeKernelFromJSON: %v", err)
	}
	vm := NewVM(c)
	outV, err := vm.EvalKernel(km["mappedEval:weights:bias:"], inVals)
	if err != nil {
		t.Fatalf("VM mappedEval failed: %v", err)
	}
	probs[1].Tests[0].Out = outV.AsF64()

	if _, err := VerifyLamCorpus(c, probs, true, "vm"); err != nil {
		t.Fatalf("VerifyLamCorpus(vm) failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(c, probs, true, "both"); err != nil {
			t.Fatalf("VerifyLamCorpus(both) failed: %v", err)
		}
	}

	// Verify 0 SSA temporaries for pure routing (`pureRoute:`):
	pureKD := km["pureRoute:"]
	inPure, outPure, err := SpecializeKernelDims(c, pureKD, "")
	if err != nil {
		t.Fatalf("SpecializeKernelDims(pureRoute:): %v", err)
	}
	mkPure, err := CompileKernel(c, pureKD, inPure, outPure, TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(pureRoute:, TargetMetal) failed: %v", err)
	}
	if strings.Contains(mkPure.Source, "const float v_") || strings.Contains(mkPure.Source, "const int v_") {
		t.Fatalf("expected 0 SSA temporaries for pureRoute:, got:\n%s", mkPure.Source)
	}

	// Differentiate `Pair2.polyTerm` via `DifferentiateTarget` and check against central FD!
	pairSh := inPure[0]
	gr, err := DifferentiateTarget(c, "Pair2.polyTerm", GradOptions{
		InShapes: []Shape{pairSh},
		Split:    true,
	})
	if err != nil {
		t.Fatalf("DifferentiateTarget(Pair2.polyTerm) failed: %v", err)
	}
	cWithVJP := c.Clone()
	cWithVJP.Shapes = append(cWithVJP.Shapes, *gr.TapeShapeDecl, gr.GradShapeDecl)
	cWithVJP.Methods = append(cWithVJP.Methods, *gr.FwdMethod, *gr.BwdMethod, *gr.VJPMethod)
	if err := cWithVJP.ValidateAndSortDAG(); err != nil {
		t.Fatalf("generated VJP/Fwd/Bwd failed ValidateAndSortDAG: %v\n%s", err, gr.FormatDecls(true))
	}
	vjpMethod := cWithVJP.InstanceMethodMap()["Pair2>>polyTermVjp:"]
	if _, err := CompileMethod(cWithVJP, vjpMethod, []Shape{pairSh, ScalarShape(KindFloat)}, TargetMetal); err != nil {
		t.Fatalf("Metal compile of Pair2 >> polyTermVjp: failed: %v", err)
	}

	origMethod := c.InstanceMethodMap()["Pair2>>polyTerm"]
	for _, pt := range [][2]float32{{0.65, 0.9}, {0.2, 0.75}} {
		pv, _ := ShapeVal(pairSh, []Value{FloatVal(pt[0]), FloatVal(pt[1])})
		var got []float32
		if HasCCompiler() {
			cGradVal, err := EvalCompiledCMethod(cWithVJP, vjpMethod, []Value{pv, FloatVal(1.0)})
			if err != nil {
				t.Fatalf("EvalCompiledCMethod polyTermVjp: failed: %v", err)
			}
			FlattenValue(cGradVal, &got)
		} else {
			got = evalVMMethodFloats(t, cWithVJP, vjpMethod, []Value{pv, FloatVal(1.0)})
		}
		eps := float32(1e-3)
		for d := 0; d < 2; d++ {
			pp, pm := pt, pt
			pp[d] += eps
			pm[d] -= eps
			vp, _ := ShapeVal(pairSh, []Value{FloatVal(pp[0]), FloatVal(pp[1])})
			vmv, _ := ShapeVal(pairSh, []Value{FloatVal(pm[0]), FloatVal(pm[1])})
			fp := evalVMMethodFloats(t, c, origMethod, []Value{vp})[0]
			fm := evalVMMethodFloats(t, c, origMethod, []Value{vmv})[0]
			fd := float64(fp-fm) / (2.0 * float64(eps))
			if math.Abs(float64(got[d])-fd) > 2e-3 {
				t.Fatalf("polyTermVjp: pt=%v dim=%d: AD=%v vs FD=%v", pt, d, got[d], fd)
			}
		}
	}
}

func TestHoistingDynamicOpCostsAndFullCLI(t *testing.T) {
	InitLamPrimitives()

	// 1. Verify `W_dyn` rewards hoisting loop-invariant SFU ops out of inner `collect:` loops (18.00 vs 8.00).
	unhoisted, err := ast.ParseCorpus(`
kernel rad: f32[M] angles xs: f32[N] xs -> f32[N] [
    xs collect: [ :x |
        (angles collect: [ :a | a sin + x ]) inject: 0.0 into: [ :s :v | s + v ]
    ]
]
`)
	if err != nil {
		t.Fatalf("parse unhoisted: %v", err)
	}
	hoisted, err := ast.ParseCorpus(`
kernel rad: f32[M] angles xs: f32[N] xs -> f32[N] [
    | sines |
    sines := angles collect: [ :a | a sin ].
    xs collect: [ :x |
        (sines collect: [ :s | s + x ]) inject: 0.0 into: [ :acc :v | acc + v ]
    ]
]
`)
	if err != nil {
		t.Fatalf("parse hoisted: %v", err)
	}
	radProb := []LamProblem{
		{
			ID:    "rad:xs:",
			Tests: []LamTestCase{{In: []any{[]any{0.2, 0.5, 0.9}, []any{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}}, Out: []any{}}},
		},
	}
	dUnhoist, err := ComputeDynamicCosts(unhoisted, radProb)
	if err != nil {
		t.Fatalf("ComputeDynamicCosts unhoisted: %v", err)
	}
	dHoist, err := ComputeDynamicCosts(hoisted, radProb)
	if err != nil {
		t.Fatalf("ComputeDynamicCosts hoisted: %v", err)
	}
	if math.Abs(dUnhoist.WDynTotal-18.0) > 1e-9 || math.Abs(dHoist.WDynTotal-8.0) > 1e-9 {
		t.Fatalf("unexpected hoisting W_dyn: unhoisted=%.2f (want 18.00), hoisted=%.2f (want 8.00)",
			dUnhoist.WDynTotal, dHoist.WDynTotal)
	}

	// 2. End-to-end CLI verification (`primitives`, `check`, `stats`, `compile -dims`, `pipeline -schedule`, idempotent `grad -write`, multi-file imports).
	tmpDir := t.TempDir()
	binPath := filepath.Join(tmpDir, "lam_bin")
	buildCmd := exec.Command("go", "build", "-buildvcs=false", "-o", binPath, "../../cmd/lam")
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("go build cmd/lam failed: %v\n%s", err, string(out))
	}
	if out, err := exec.Command(binPath, "primitives").CombinedOutput(); err != nil || !strings.Contains(string(out), "36 total") {
		t.Fatalf("lam primitives failed: %v\n%s", err, string(out))
	}

	tmpLam := filepath.Join(tmpDir, "geometry.lam")
	tmpCorpus := filepath.Join(tmpDir, "geometry.lay")
	geomLamSrc, err := os.ReadFile("../../examples/geometry/geometry.lam")
	if err != nil {
		t.Fatalf("read geometry.lam: %v", err)
	}
	geomLaySrc, err := os.ReadFile("../../examples/geometry/geometry.lay")
	if err != nil {
		t.Fatalf("read geometry.lay: %v", err)
	}
	commentBanner := "\"Custom header comment that MUST survive idempotent lam grad -write\"\n"
	withComment := commentBanner + string(geomLamSrc)
	if err := os.WriteFile(tmpLam, []byte(withComment), 0644); err != nil {
		t.Fatalf("write geometry.lam: %v", err)
	}
	if err := os.WriteFile(tmpCorpus, geomLaySrc, 0644); err != nil {
		t.Fatalf("write geometry.lay: %v", err)
	}
	geomProbs := "../../examples/geometry/problems.json"
	if out, err := exec.Command(binPath, "check", "-all", "-grad", "-corpus", tmpCorpus, "-problems", geomProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check -grad geometry.lay failed: %v\n%s", err, string(out))
	}
	statsOut, err := exec.Command(binPath, "stats", "-corpus", tmpCorpus, "-problems", geomProbs).CombinedOutput()
	if err != nil {
		t.Fatalf("lam stats -problems failed: %v\n%s", err, string(statsOut))
	}
	for _, wantSub := range []string{"L_compute:", "L_plumbing:", "L_static:", "W_dyn_total:", "Combined Score:", ".lay Stage & Memory Ledger", "[inst]", "[mod]"} {
		if !strings.Contains(string(statsOut), wantSub) {
			t.Fatalf("stats output missing %q:\n%s", wantSub, string(statsOut))
		}
	}

	// Standalone runtime-[N] `lam compile` on `.lay` with ZERO `-dims` and ZERO `problems.json`!
	if HasMetalToolchain() {
		compDir := filepath.Join(tmpDir, "comp_out")
		if out, err := exec.Command(binPath, "compile", "-corpus", tmpCorpus, "-entry", "rotatePoints:by:", "-out", compDir).CombinedOutput(); err != nil {
			t.Fatalf("lam compile .lay (without -dims or problems.json) failed: %v\n%s", err, string(out))
		}
		for _, artifact := range []string{"kernel.h", "kernel.c", "kernel.metal", "bench_c"} {
			if _, err := os.Stat(filepath.Join(compDir, artifact)); err != nil {
				t.Fatalf("expected %s artifact: %v", artifact, err)
			}
		}
	}

	// Paired idempotent `lam grad -write`:
	// 1. Differentiating `.lam` ply `Geometry.besselJ1RatioK:dz:` via `-corpus geometry.lay` lands in `geometry.lam`!
	if out, err := exec.Command(binPath, "grad", "-corpus", tmpCorpus, "-word", "Geometry.besselJ1RatioK:dz:", "-in", "f32; f32", "-write").CombinedOutput(); err != nil {
		t.Fatalf("first lam grad -write failed: %v\n%s", err, string(out))
	}
	afterFirstBytes, err := os.ReadFile(tmpLam)
	if err != nil {
		t.Fatal(err)
	}
	afterFirst := string(afterFirstBytes)
	if !strings.HasPrefix(afterFirst, withComment) {
		t.Fatalf("lam grad -write disturbed existing corpus comments or definitions")
	}
	if !strings.Contains(afterFirst, "shape Geometry_besselJ1RatioK_dz_2Grad") || !strings.Contains(afterFirst, "besselJ1RatioK: k dz: dz vjp: dOut") {
		t.Fatalf("lam grad -write missing expected Grad shape or VJP method in geometry.lam:\n%s", afterFirst)
	}
	if out, err := exec.Command(binPath, "grad", "-corpus", tmpCorpus, "-word", "Geometry.besselJ1RatioK:dz:", "-in", "f32; f32", "-write").CombinedOutput(); err != nil {
		t.Fatalf("second (idempotent) lam grad -write failed: %v\n%s", err, string(out))
	}
	afterSecondBytes, err := os.ReadFile(tmpLam)
	if err != nil {
		t.Fatal(err)
	}
	if string(afterSecondBytes) != afterFirst {
		t.Fatalf("lam grad -write on geometry.lam is NOT idempotent!\n--- First ---\n%s\n--- Second ---\n%s", afterFirst, string(afterSecondBytes))
	}

	// 2. Differentiating `.lay` kernel `kernel.rotatePoints:by:` lands idempotently in `geometry.lay`!
	if out, err := exec.Command(binPath, "grad", "-corpus", tmpCorpus, "-word", "kernel.rotatePoints:by:", "-write").CombinedOutput(); err != nil {
		t.Fatalf("first .lay kernel lam grad -write failed: %v\n%s", err, string(out))
	}
	layFirstBytes, err := os.ReadFile(tmpCorpus)
	if err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(binPath, "grad", "-corpus", tmpCorpus, "-word", "kernel.rotatePoints:by:", "-write").CombinedOutput(); err != nil {
		t.Fatalf("second .lay kernel lam grad -write failed: %v\n%s", err, string(out))
	}
	laySecondBytes, err := os.ReadFile(tmpCorpus)
	if err != nil {
		t.Fatal(err)
	}
	if string(laySecondBytes) != string(layFirstBytes) {
		t.Fatalf(".lay lam grad -write is NOT idempotent!")
	}
	if out, err := exec.Command(binPath, "check", "-all", "-corpus", tmpCorpus, "-problems", geomProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check after idempotent grad -write failed: %v\n%s", err, string(out))
	}

	// Check `examples/stencil3d/heat3d.lay` + runtime-[N] `lam compile -entry heatStep:dims:dtAlpha:` + retired `lam pipeline`.
	heatCorpus := "../../examples/stencil3d/heat3d.lay"
	heatProbs := "../../examples/stencil3d/problems.json"
	if out, err := exec.Command(binPath, "check", "-all", "-grad", "-corpus", heatCorpus, "-problems", heatProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check -grad heat3d.lay failed: %v\n%s", err, string(out))
	}
	if HasMetalToolchain() {
		heatOutDir := filepath.Join(tmpDir, "heat_out")
		if out, err := exec.Command(binPath, "compile", "-corpus", heatCorpus, "-entry", "heatStep:dims:dtAlpha:", "-out", heatOutDir).CombinedOutput(); err != nil {
			t.Fatalf("lam compile heat3d.lay heatStep:dims:dtAlpha: failed: %v\n%s", err, string(out))
		}
	}
	if out, err := exec.Command(binPath, "pipeline", "-corpus", heatCorpus, "-schedule", "laplacian:dims:dtAlpha:=1").CombinedOutput(); err == nil || !strings.Contains(string(out), "retired in Phase 1 Step 5") {
		t.Fatalf("expected retired lam pipeline error message, got err=%v out=%s", err, string(out))
	}

	// Multi-file `import '...'` + tree-shaking + `lam grad -write`.
	modStdDir := filepath.Join(tmpDir, "stdlib")
	modAppDir := filepath.Join(tmpDir, "mod_app")
	if err := os.MkdirAll(modStdDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(modAppDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modStdDir, "math_lib.lam"), []byte(`
Number >> sq [ self * self ]
lerpFrom: a to: b at: t [ a + ((b - a) * t) ]
unusedHeavy: x [ x sin * x cos * x exp / 2.0 ]
`), 0644); err != nil {
		t.Fatal(err)
	}
	modAppPath := filepath.Join(modAppDir, "app.lam")
	modAppProbs := filepath.Join(modAppDir, "problems.json")
	if err := os.WriteFile(modAppPath, []byte(`"App using stdlib"
import '../stdlib/math_lib.lam' as Math

quadBlendA: a b: b t: t [
    Math lerpFrom: a sq to: b sq at: t
]

kernel pBlendA: f32 a b: f32 b t: f32 t -> f32 [
    App quadBlendA: a b: b t: t
]
`), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(modAppProbs, []byte(`[{"id":"pBlendA:b:t:","tests":[{"in":[2.0,10.0,0.25],"out":28.0}]}]`), 0644); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(binPath, "check", "-all", "-corpus", modAppPath, "-problems", modAppProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check on imported corpus failed: %v\n%s", err, string(out))
	}
	modStats, err := exec.Command(binPath, "stats", "-corpus", modAppPath, "-problems", modAppProbs).CombinedOutput()
	if err != nil {
		t.Fatalf("lam stats on imported corpus failed: %v\n%s", err, string(modStats))
	}
	if strings.Contains(string(modStats), "unusedHeavy") || !strings.Contains(string(modStats), "Imports:") {
		t.Fatalf("expected unusedHeavy: to be tree-shaken and Imports header shown:\n%s", string(modStats))
	}
	if out, err := exec.Command(binPath, "grad", "-corpus", modAppPath, "-word", "App.quadBlendA:b:t:", "-in", "f32; f32; f32", "-write").CombinedOutput(); err != nil {
		t.Fatalf("lam grad -write on imported corpus failed: %v\n%s", err, string(out))
	}
	if out, err := exec.Command(binPath, "check", "-all", "-corpus", modAppPath, "-problems", modAppProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check after grad -write on imported corpus failed: %v\n%s", err, string(out))
	}
}

func TestMetalBackendExecutionAndSemantics(t *testing.T) {
	if !HasMetalDevice() {
		t.Skip("no runtime Metal GPU device available")
	}
	InitLamPrimitives()

	cValid, err := ast.ParseCorpus(`
Number >> sq [ self * self ]
kernel mVec: f32[N] xs -> f32[N] [
    xs collect: [ :x | (x sq + 1.0) sqrt ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cValid): %v", err)
	}
	probs := []LamProblem{
		{
			ID: "mVec:",
			Tests: []LamTestCase{
				{In: []any{[]any{0.0, 3.0, 4.0}}, Out: []any{1.0, math.Sqrt(10.0), math.Sqrt(17.0)}},
			},
		},
	}
	if _, err := VerifyLamCorpus(cValid, probs, false, "all"); err != nil {
		t.Fatalf("VerifyLamCorpus(-backend all) failed: %v", err)
	}

	cEdge, err := ast.ParseCorpus(`
kernel mClampAt: f32[3] arr -> { f32. f32 } [
    { arr at: -3. arr at: 99 }
]
kernel mGuardedAt: f32[3] arr idx: i32 i -> f32 [
    (i >= 0 & i < 3) select: (arr at: i) else: 99.0
]
kernel mIdivZero: i32 x by: i32 d -> i32 [ x / d ]
kernel mImodZero: i32 x by: i32 d -> i32 [ x % d ]
kernel mSqrtNeg: f32 x -> f32 [ x sqrt ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cEdge): %v", err)
	}
	km := cEdge.KernelMap()
	arr, _ := ArrayVal([]Value{FloatVal(10), FloatVal(20), FloatVal(30)})
	pairOut := PairShape(ScalarShape(KindFloat), ScalarShape(KindFloat))

	// Step 4 (§6.1 G6): Metal no longer silently clamps unguarded faults; it sets `fault_bits`!
	if _, err := EvalCompiledMetalKernel(cEdge, km["mClampAt:"], []Value{arr}, pairOut); err == nil {
		t.Fatalf("expected FAULT_OOB on unguarded Metal OOB at:")
	} else if fm, ok := ExtractRuntimeFault(err); !ok || fm != FaultOOB {
		t.Fatalf("expected FaultOOB, got %v", err)
	}

	// Guarded `select:else:` discards the unselected OOB `at:` taint cleanly on Metal GPU:
	gotGuardedAt, err := EvalCompiledMetalKernel(cEdge, km["mGuardedAt:idx:"], []Value{arr, IntVal(-3)}, ScalarShape(KindFloat))
	if err != nil || !ValuesApproxEqual(gotGuardedAt, FloatVal(99.0), 1e-6, 1e-6) {
		t.Fatalf("Metal guarded at: mismatch: got %v, err %v", gotGuardedAt, err)
	}

	if _, err := EvalCompiledMetalKernel(cEdge, km["mIdivZero:by:"], []Value{IntVal(42), IntVal(0)}, ScalarShape(KindInt)); err == nil {
		t.Fatalf("expected FAULT_DIV_ZERO on Metal int div-by-zero")
	} else if fm, ok := ExtractRuntimeFault(err); !ok || fm != FaultDivZero {
		t.Fatalf("expected FaultDivZero on int /, got %v", err)
	}

	if _, err := EvalCompiledMetalKernel(cEdge, km["mImodZero:by:"], []Value{IntVal(42), IntVal(0)}, ScalarShape(KindInt)); err == nil {
		t.Fatalf("expected FAULT_DIV_ZERO on Metal int mod-by-zero")
	} else if fm, ok := ExtractRuntimeFault(err); !ok || fm != FaultDivZero {
		t.Fatalf("expected FaultDivZero on int %%, got %v", err)
	}

	if _, err := EvalCompiledMetalKernel(cEdge, km["mSqrtNeg:"], []Value{FloatVal(-4.0)}, ScalarShape(KindFloat)); err == nil {
		t.Fatalf("expected FAULT_DOMAIN on Metal sqrt(-4.0)")
	} else if fm, ok := ExtractRuntimeFault(err); !ok || fm != FaultDomain {
		t.Fatalf("expected FaultDomain on sqrt(-4.0), got %v", err)
	}

	// Tiny negative `[-1e-6, 0]` clamps cleanly to 0 without faulting across all backends:
	gotSqrtTiny, err := EvalCompiledMetalKernel(cEdge, km["mSqrtNeg:"], []Value{FloatVal(-5e-7)}, ScalarShape(KindFloat))
	if err != nil || !ValuesApproxEqual(gotSqrtTiny, FloatVal(0.0), 1e-6, 1e-6) {
		t.Fatalf("Metal tiny negative sqrt [-1e-6, 0] clamp mismatch: got %v, err %v", gotSqrtTiny, err)
	}
}

func TestPR2ReviewRegressions(t *testing.T) {
	InitLamPrimitives()
	// 1. PR #2 Comment #1: Computed top-level constants first evaluated inside a collect: probe or ifTrue:ifFalse: arm.
	cConst, err := ast.ParseCorpus(`
TwoPi := 2.0 * 3.25.
Half := TwoPi / 4.0.
BranchC := 1.5 + 2.5.

kernel probeConst: f32[] xs -> f32[N] [
    // Rebind N via explicit signature? Use symbolic N:
    xs collect: [ :x | x * 3.0 + TwoPi + Half ]
]
`)
	if err == nil {
		t.Fatalf("expected unbound N on probeConst: signature without N in input")
	}
	cConst, err = ast.ParseCorpus(`
TwoPi := 2.0 * 3.25.
Half := TwoPi / 4.0.
BranchC := 1.5 + 2.5.

kernel probeConst: f32[N] xs -> f32[N] [
    xs collect: [ :x | x * 3.0 + TwoPi + Half ]
]

kernel branchConst: f32 x -> f32 [
    (x > 0.0) ifTrue: [ x + BranchC ] ifFalse: [ BranchC * 2.0 ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cConst): %v", err)
	}
	probsConst := []LamProblem{
		{
			ID: "probeConst:",
			Tests: []LamTestCase{
				{In: []any{[]any{1.0, 2.0}}, Out: []any{11.125, 14.125}},
			},
		},
		{
			ID: "branchConst:",
			Tests: []LamTestCase{
				{In: []any{3.0}, Out: 7.0},
				{In: []any{-1.0}, Out: 8.0},
			},
		},
	}
	backendMode := "vm"
	if HasCCompiler() {
		backendMode = "both"
	}
	if _, err := VerifyLamCorpus(cConst, probsConst, false, backendMode); err != nil {
		t.Fatalf("Comment #1 computed constants failed across %s: %v", backendMode, err)
	}

	// 2. PR #2 Comment #2: User combinator called inside its own block argument (no false cyclic call in VM, C, or grad).
	cComb, err := ast.ParseCorpus(`
Array >> sumBy: blk [
    (self collect: blk) inject: 0.0 into: [ :a :b | a + b ]
]

kernel outerSum: f32[N] xs with: f32[M] ys -> f32 [
    xs sumBy: [ :x | ys sumBy: [ :y | x * y ] ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cComb): %v", err)
	}
	probsComb := []LamProblem{
		{
			ID: "outerSum:with:",
			Tests: []LamTestCase{
				{In: []any{[]any{1.0, 2.0}, []any{3.0, 4.0, 5.0}}, Out: 36.0},
			},
		},
	}
	if _, err := VerifyLamCorpus(cComb, probsComb, false, backendMode); err != nil {
		t.Fatalf("Comment #2 nested user combinator failed across %s: %v", backendMode, err)
	}
	if _, err := DifferentiateTarget(cComb, "outerSum:with:", GradOptions{Split: true}); err != nil {
		t.Fatalf("Comment #2 DifferentiateTarget failed on nested user combinator: %v", err)
	}

	// 3. PR #2 Comment #3: Nested unindexed arrays `f32[][]` preserve outer (2) then inner (3) dimension order.
	c2D, err := ast.ParseCorpus(`
kernel sumGrid: f32[][] grid -> f32 [
    (grid collect: [ :row |
        (row at: 2) + (row inject: 0.0 into: [ :a :b | a + b ])
    ]) inject: 0.0 into: [ :a :b | a + b ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(c2D): %v", err)
	}
	kd2D := c2D.KernelMap()["sumGrid:"]
	inShapes2D, _, err := SpecializeKernelDims(c2D, kd2D, "2,3")
	if err != nil {
		t.Fatalf("SpecializeKernelDims(2,3): %v", err)
	}
	if inShapes2D[0].ArrayLen != 2 || inShapes2D[0].Elem == nil || inShapes2D[0].Elem.ArrayLen != 3 {
		t.Fatalf("Comment #3 SpecializeKernelDims swapped nested f32[][]: got %s, want f32[2][3]", inShapes2D[0].String())
	}
	probs2D := []LamProblem{
		{
			ID: "sumGrid:",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{[]any{1.0, 2.0, 3.0}, []any{4.0, 5.0, 6.0}}},
					Out: 30.0, // (3 + 6) + (6 + 15)
				},
			},
		},
	}
	if _, err := VerifyLamCorpus(c2D, probs2D, false, backendMode); err != nil {
		t.Fatalf("Comment #3 nested f32[][] execution failed: %v", err)
	}
	grad2D, err := DifferentiateTarget(c2D, "sumGrid:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("Comment #3 DifferentiateTarget(sumGrid:): %v", err)
	}
	gradText := grad2D.FormatDecls(true)
	if !strings.Contains(gradText, "f32[N_0][N_1]") {
		t.Fatalf("Comment #3 expected outer-to-inner f32[N_0][N_1] in grad output, got:\n%s", gradText)
	}

	// 4. PR #2 Comment #5: Right-nested `{"pair": ...}` JSON binding on >= 3-element tuples with symbolic dims.
	cTri, err := ast.ParseCorpus(`
kernel tri: { f32[N]. i32. i32 } t -> f32 [
    | xs a b |
    { xs. a. b } := t.
    (xs inject: 0.0 into: [ :acc :x | acc + x ]) + a + b
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cTri): %v", err)
	}
	probsTri := []LamProblem{
		{
			ID: "tri:",
			Tests: []LamTestCase{
				{
					In: []any{
						map[string]any{
							"pair": []any{
								[]any{1.0, 2.0},
								map[string]any{
									"pair": []any{
										map[string]any{"int": 3.0},
										map[string]any{"int": 4.0},
									},
								},
							},
						},
					},
					Out: 10.0,
				},
			},
		},
	}
	if _, err := VerifyLamCorpus(cTri, probsTri, false, backendMode); err != nil {
		t.Fatalf("Comment #5 >=3-tuple right-nested pair JSON failed: %v", err)
	}

	// 5. PR #2 Comment #6: `ifTrue:ifFalse:` with mixed `i32` and `f32` arms promotes cleanly on VM (matching C99)
	// without executing the unchosen arm (preserving W_dyn and guarded safety), while rejecting incompatible arm shapes.
	cMixBr, err := ast.ParseCorpus(`
kernel mixedBranch: f32[N] xs -> f32[N] [
    xs collect: [ :x | (x > 0.0) ifTrue: [ 1 ] ifFalse: [ x * 2.5 ] ]
]

kernel safeGuardedBranch: f32 x -> f32 [
    (x = 0.0) ifTrue: [ 0 ] ifFalse: [ 1.0 / x ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cMixBr): %v", err)
	}
	probsMixBr := []LamProblem{
		{
			ID: "mixedBranch:",
			Tests: []LamTestCase{
				{In: []any{[]any{1.0, -2.0}}, Out: []any{1.0, -5.0}},
			},
		},
		{
			ID: "safeGuardedBranch:",
			Tests: []LamTestCase{
				{In: []any{0.0}, Out: 0.0},
				{In: []any{2.0}, Out: 0.5},
			},
		},
	}
	if _, err := VerifyLamCorpus(cMixBr, probsMixBr, false, backendMode); err != nil {
		t.Fatalf("Comment #6 mixed i32/f32 ifTrue:ifFalse: failed: %v", err)
	}
	cBadBr, err := ast.ParseCorpus(`
kernel badBranch: bool b -> bool [
    b ifTrue: [ true ] ifFalse: [ 1.0 ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cBadBr): %v", err)
	}
	if _, err := NewVM(cBadBr).EvalKernel(cBadBr.KernelMap()["badBranch:"], []Value{BoolVal(true)}); err == nil {
		t.Fatalf("Comment #6 expected VM to reject mismatched bool vs f32 arms even when true arm is taken")
	}

	// 6. PR #2 Comment #7: `checkSymMatchesSlotType` validates array element types on compiled backends too.
	cBadSlot, err := ast.ParseCorpus(`
shape Mesh[C] { f32[C] vals. f32 w }

kernel badMesh: f32[N] xs -> f32 [
    | m |
    m := Mesh vals: (xs collect: [ :x | 3 ]) w: 2.0.
    m w
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cBadSlot): %v", err)
	}
	_, err = CompileKernel(cBadSlot, cBadSlot.KernelMap()["badMesh:"], []Shape{ArrayShape(4, ScalarShape(KindFloat))}, ScalarShape(KindFloat), TargetC)
	if err == nil || !strings.Contains(err.Error(), `slot "vals" expects`) {
		t.Fatalf("Comment #7 expected CompileKernel to reject i32[N] for f32[C] slot, got %v", err)
	}

	// 7. PR #2 Comment #8: `SpecializeKernelDims` rejects unknown dimension names in `-dims`.
	cGeom, err := ast.LoadCorpusFile("../../examples/geometry/geometry.lay")
	if err != nil {
		t.Fatalf("LoadCorpusFile(geometry.lay): %v", err)
	}
	kdQuad := cGeom.KernelMap()["quadGauss9:gauss:zFree:"]
	if _, _, err := SpecializeKernelDims(cGeom, kdQuad, "P=64"); err == nil || !strings.Contains(err.Error(), `"P"`) {
		t.Fatalf("Comment #8 expected SpecializeKernelDims to reject unknown dimension P=64, got %v", err)
	}
	if _, _, err := SpecializeKernelDims(cGeom, kdQuad, "N=64"); err != nil {
		t.Fatalf("Comment #8 expected SpecializeKernelDims(N=64) to succeed, got %v", err)
	}
}

func TestPR2SecondReviewFixes(t *testing.T) {
	InitLamPrimitives()
	backendMode := "vm"
	if _, err := exec.LookPath("clang"); err == nil {
		backendMode = "both"
	}

	// 1. Nested constant referenced inside another constant's `collect:` / `with:collect:` block.
	cNestedConst, err := ast.ParseCorpus(`
A := 2.0 * 3.0.
B := (4 iota) collect: [ :i | A + 1.0 + i ].

kernel readB: i32 idx -> f32 [
    B at: idx
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cNestedConst): %v", err)
	}
	probsNested := []LamProblem{{
		ID:    "readB:",
		Tests: []LamTestCase{{In: []any{map[string]any{"int": 1.0}}, Out: 8.0}},
	}}
	if _, err := VerifyLamCorpus(cNestedConst, probsNested, false, backendMode); err != nil {
		t.Fatalf("Finding #1 nested constant inside collect: failed: %v", err)
	}

	// 2. `sqrt` VJP at y = 0.0 returns guarded 0.0 without dividing by 0.0.
	srcSqrt := `
module SqrtZero

kernel f7: f32 x -> f32 [
    (x * x) sqrt
]
`
	cSqrt, err := ast.ParseCorpus(srcSqrt)
	if err != nil {
		t.Fatalf("ParseCorpus(cSqrt): %v", err)
	}
	grSqrt, err := DifferentiateTarget(cSqrt, "kernel.f7:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget(f7:): %v", err)
	}
	cSqrtAug, err := ast.ParseCorpus(srcSqrt + "\n" + grSqrt.FormatDecls(false))
	if err != nil {
		t.Fatalf("ParseCorpus(cSqrtAug): %v", err)
	}
	probsSqrt := []LamProblem{{
		ID: "f7:vjp:",
		Tests: []LamTestCase{
			{In: []any{0.0, 1.0}, Out: map[string]any{"dX": 0.0}},
			{In: []any{3.0, 2.0}, Out: map[string]any{"dX": 2.0}},
		},
	}}
	if _, err := VerifyLamCorpus(cSqrtAug, probsSqrt, false, backendMode); err != nil {
		t.Fatalf("Finding #2 sqrt VJP at y=0 failed: %v", err)
	}

	// 3. Float literals outside [1e-28, 1e35] (`1e39`) are rejected at parse time in Step 2+,
	// and `fmtF32Literal` emits `(INFINITY)` rather than `0.0f` for non-finite float32 values.
	if _, err := ast.ParseCorpus(`kernel k2: f32 x -> f32 [ x + 1e39 ]`); err == nil {
		t.Fatalf("Finding #3 expected Step 2+ lexer range guard to reject 1e39")
	}
	if got := fmtF32Literal(float32(math.Inf(1))); got != "(INFINITY)" {
		t.Fatalf("Finding #3 expected fmtF32Literal(+Inf) == (INFINITY), got %q", got)
	}

	// 4. Compile-time i32 arithmetic wraps at int32 just like the VM.
	cI32Wrap, err := ast.ParseCorpus(`
kernel k4: f32 x -> i32 [
    | a |
    a := 65536 * 65536.
    a + 1
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cI32Wrap): %v", err)
	}
	probsI32 := []LamProblem{{
		ID:    "k4:",
		Tests: []LamTestCase{{In: []any{0.0}, Out: map[string]any{"int": 1.0}}},
	}}
	if _, err := VerifyLamCorpus(cI32Wrap, probsI32, false, backendMode); err != nil {
		t.Fatalf("Finding #4 i32 compile-time wrap parity failed: %v", err)
	}

	// 5. Self-recursive method is rejected by ValidateAndSortDAG even when another type implements the same selector.
	_, err = ast.ParseCorpus(`
Float >> fact [
    (self <= 1.0) ifTrue: [ 1.0 ] ifFalse: [ (self - 1.0) fact * self ]
]
Int >> fact [ 1 ]

kernel runFact: f32 x -> f32 [ x fact ]
`)
	if err == nil || !strings.Contains(err.Error(), "cyclic") {
		t.Fatalf("Finding #5 expected DAG cycle error for recursive Float >> fact, got %v", err)
	}

	// 6. `lam grad` zips two equal-length symbolic slices (`sliceFrom: 1 dropLast: 0` & `sliceFrom: 0 dropLast: 1`).
	srcSlices := `
module SliceZip

kernel adjDot: f32[N] xs -> f32 [
    ((xs sliceFrom: 1 dropLast: 0) with: (xs sliceFrom: 0 dropLast: 1) collect: [ :p :q | p * q ])
        inject: 0.0 into: [ :s :v | s + v ]
]
`
	cSlices, err := ast.ParseCorpus(srcSlices)
	if err != nil {
		t.Fatalf("ParseCorpus(cSlices): %v", err)
	}
	grSlices, err := DifferentiateTarget(cSlices, "kernel.adjDot:", GradOptions{})
	if err != nil {
		t.Fatalf("Finding #6 DifferentiateTarget(adjDot:) failed: %v", err)
	}
	cSlicesAug, err := ast.ParseCorpus(srcSlices + "\n" + grSlices.FormatDecls(false))
	if err != nil {
		t.Fatalf("Finding #6 ParseCorpus(cSlicesAug) failed: %v", err)
	}
	probsSlices := []LamProblem{{
		ID: "adjDot:vjp:",
		Tests: []LamTestCase{{
			In:  []any{[]any{2.0, 3.0, 5.0}, 1.0},
			Out: map[string]any{"dXs": []any{3.0, 7.0, 3.0}},
		}},
	}}
	if _, err := VerifyLamCorpus(cSlicesAug, probsSlices, false, backendMode); err != nil {
		t.Fatalf("Finding #6 adjDot:vjp: parity failed: %v", err)
	}

	// 7. One mismatched fixture records failure on that problem without discarding other problems' results.
	cSuite, err := ast.ParseCorpus(`
kernel badOut: f32[N] xs -> f32[N] [
    xs sliceFrom: 0 dropLast: 1
]
kernel goodDouble: f32 x -> f32 [
    x * 2.0
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cSuite): %v", err)
	}
	probsSuite := []LamProblem{
		{ID: "badOut:", Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0, 3.0}}, Out: []any{1.0, 2.0}}}},
		{ID: "goodDouble:", Tests: []LamTestCase{{In: []any{4.5}, Out: 9.0}}},
	}
	suiteRes, suiteErr := VerifyLamCorpus(cSuite, probsSuite, false, backendMode)
	if suiteErr == nil || len(suiteRes) != 2 || suiteRes[0].Error == "" || suiteRes[1].Passed != 1 {
		t.Fatalf("Finding #7 expected per-problem failure + healthy problem PASS, got results=%+v err=%v", suiteRes, suiteErr)
	}
	dynRep, dynErr := ComputeDynamicCosts(cSuite, probsSuite)
	if dynErr == nil || dynRep == nil || len(dynRep.Entries) != 1 || dynRep.Entries[0].ProblemID != "goodDouble:" {
		t.Fatalf("Finding #7 expected partial ComputeDynamicCosts report + error, got rep=%+v err=%v", dynRep, dynErr)
	}

	// 8. `BuildBenchmarkBinariesFromShapes` (`lam compile -dims`) overwrites stale `input.bin` in shared `-out`.
	if backendMode == "both" {
		tmpBuild := t.TempDir()
		cShared, err := ast.ParseCorpus(`
kernel smallA: f32[N] xs -> f32[N] [ xs ]
kernel bigDivB: f32[N] xs -> f32[N] [ xs collect: [ :x | 1.0 / x ] ]
`)
		if err != nil {
			t.Fatalf("ParseCorpus(cShared): %v", err)
		}
		in16, out16, err := SpecializeKernelDims(cShared, cShared.KernelMap()["smallA:"], "N=16")
		if err != nil {
			t.Fatalf("SpecializeKernelDims(N=16): %v", err)
		}
		if _, _, err := BuildBenchmarkBinariesFromShapes(cShared, cShared.KernelMap()["smallA:"], in16, out16, tmpBuild); err != nil {
			t.Fatalf("BuildBenchmarkBinariesFromShapes(smallA:): %v", err)
		}
		in128, out128, err := SpecializeKernelDims(cShared, cShared.KernelMap()["bigDivB:"], "N=128")
		if err != nil {
			t.Fatalf("SpecializeKernelDims(N=128): %v", err)
		}
		if _, _, err := BuildBenchmarkBinariesFromShapes(cShared, cShared.KernelMap()["bigDivB:"], in128, out128, tmpBuild); err != nil {
			t.Fatalf("BuildBenchmarkBinariesFromShapes(bigDivB:): %v", err)
		}
		st, err := os.Stat(filepath.Join(tmpBuild, "input.bin"))
		if err != nil || st.Size() != 128*4 {
			t.Fatalf("Finding #8 expected input.bin rewritten to 512 bytes, got size=%v err=%v", st, err)
		}
		stC, err := os.Stat(filepath.Join(tmpBuild, "input_c.bin"))
		if err != nil || stC.Size() != 128*8 {
			t.Fatalf("Finding #8 expected input_c.bin rewritten to 1024 bytes, got size=%v err=%v", stC, err)
		}
		outCmd, err := exec.Command(filepath.Join(tmpBuild, "bench_c"), filepath.Join(tmpBuild, "input_c.bin"), filepath.Join(tmpBuild, "out.bin"), "1").CombinedOutput()
		if err != nil {
			t.Fatalf("Finding #8 bench_c trapped on stale input_c.bin: %v (%s)", err, string(outCmd))
		}
	}
}

func TestPR2ThirdReviewFixes(t *testing.T) {
	InitLamPrimitives()
	backendMode := "vm"
	if _, err := exec.LookPath("clang"); err == nil {
		backendMode = "both"
	}

	// 1. Valid non-recursive composite delegation (`Segment >> add:` -> `Vec2 >> add:` and two `+` shapes) loads without false DAG cycles.
	cNoCycle, err := ast.ParseCorpus(`
shape Vec2 { f32 x. f32 y }
shape Complex2 { f32 re. f32 im }
shape Segment { Vec2 a. Vec2 b }

Vec2 >> add: o [ Vec2 x: o x + self x y: o y + self y ]
Segment >> add: o [ Segment a: (o a add: self a) b: (o b add: self b) ]

Vec2 >> + o [ Vec2 x: o x + self x y: o y + self y ]
Complex2 >> + o [ Complex2 re: o re + self re im: o im + self im ]

kernel segSum: Segment s1 with: Segment s2 -> f32 [
    | s |
    s := s1 add: s2.
    (s a + s b) x
]
`)
	if err != nil {
		t.Fatalf("Finding #1 unexpected false DAG cycle: %v", err)
	}
	probsSeg := []LamProblem{{
		ID: "segSum:with:",
		Tests: []LamTestCase{{
			In: []any{
				map[string]any{"a": map[string]any{"x": 1.0, "y": 2.0}, "b": map[string]any{"x": 3.0, "y": 4.0}},
				map[string]any{"a": map[string]any{"x": 5.0, "y": 6.0}, "b": map[string]any{"x": 7.0, "y": 8.0}},
			},
			Out: 16.0,
		}},
	}}
	if _, err := VerifyLamCorpus(cNoCycle, probsSeg, false, backendMode); err != nil {
		t.Fatalf("Finding #1 segSum:with: parity failed: %v", err)
	}

	// 2. `lam grad` lifts outer data captured by a block that is itself captured by an inner SOAC block (`Array >> mapWith:`).
	srcNestedBlk := `
module NestedBlkAD

Array >> mapWith: f [
    self collect: [ :x | f value: x ]
]

kernel scaleMap: f32[N] xs by: f32 k -> f32 [
    (xs mapWith: [ :x | x * k ]) inject: 0.0 into: [ :s :v | s + v ]
]
`
	cNestedBlk, err := ast.ParseCorpus(srcNestedBlk)
	if err != nil {
		t.Fatalf("ParseCorpus(cNestedBlk): %v", err)
	}
	grNestedBlk, err := DifferentiateTarget(cNestedBlk, "kernel.scaleMap:by:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget(scaleMap:by:): %v", err)
	}
	cNestedAug, err := ast.ParseCorpus(srcNestedBlk + "\n" + grNestedBlk.FormatDecls(false))
	if err != nil {
		t.Fatalf("ParseCorpus(cNestedAug): %v", err)
	}
	probsNestedBlk := []LamProblem{{
		ID: "scaleMap:by:vjp:",
		Tests: []LamTestCase{{
			In:  []any{[]any{2.0, 3.0, 5.0}, 4.0, 1.0},
			Out: map[string]any{"dXs": []any{4.0, 4.0, 4.0}, "dK": 10.0},
		}},
	}}
	if _, err := VerifyLamCorpus(cNestedAug, probsNestedBlk, false, backendMode); err != nil {
		t.Fatalf("Finding #2 nested captured block VJP failed: %v", err)
	}

	// 3. `buildAddCotExpr` on shapes mixing float slots with composite non-float slots (`{ i32. i32 }`, `i32[2]`).
	srcCell := `
module CellAD

shape Cell {
    f32 v.
    { i32. i32 } idx.
    i32[2] tags
}

kernel useCellTwice: Cell c -> f32 [
    (c v * 2.0) + (c v * 3.0)
]
`
	cCell, err := ast.ParseCorpus(srcCell)
	if err != nil {
		t.Fatalf("ParseCorpus(cCell): %v", err)
	}
	grCell, err := DifferentiateTarget(cCell, "kernel.useCellTwice:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget(useCellTwice:): %v", err)
	}
	cCellAug, err := ast.ParseCorpus(srcCell + "\n" + grCell.FormatDecls(false))
	if err != nil {
		t.Fatalf("ParseCorpus(cCellAug): %v", err)
	}
	probsCell := []LamProblem{{
		ID: "useCellTwice:vjp:",
		Tests: []LamTestCase{{
			In: []any{
				map[string]any{
					"v":    4.0,
					"idx":  map[string]any{"tuple": []any{map[string]any{"int": 1.0}, map[string]any{"int": 2.0}}},
					"tags": []any{map[string]any{"int": 7.0}, map[string]any{"int": 8.0}},
				},
				1.0,
			},
			Out: map[string]any{
				"dC": map[string]any{
					"v":    5.0,
					"idx":  map[string]any{"tuple": []any{map[string]any{"int": 0.0}, map[string]any{"int": 0.0}}},
					"tags": []any{map[string]any{"int": 0.0}, map[string]any{"int": 0.0}},
				},
			},
		}},
	}}
	if _, err := VerifyLamCorpus(cCellAug, probsCell, false, backendMode); err != nil {
		t.Fatalf("Finding #3 mixed float + composite non-float shape cotangent sum failed: %v", err)
	}

	// 4. Runtime `shift3d:by:` `dims` mismatch or 0 dimension fails cleanly on compiled C just like the VM.
	cDynShift, err := ast.ParseCorpus(`
kernel dynShift: f32[N] grid dims: { i32. i32. i32 } dims -> f32[N] [
    grid shift3d: dims by: { 1. 0. 0 }
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cDynShift): %v", err)
	}
	grid8 := make([]Value, 8)
	for i := range grid8 {
		grid8[i] = FloatVal(float32(i + 1))
	}
	gridVal, _ := ArrayVal(grid8)
	badDims1, _ := PairVal(IntVal(8), mustPair(IntVal(8), IntVal(8)))
	badDims0, _ := PairVal(IntVal(0), mustPair(IntVal(2), IntVal(4)))
	for _, bd := range []Value{badDims1, badDims0} {
		if _, err := NewVM(cDynShift).EvalKernel(cDynShift.KernelMap()["dynShift:dims:"], []Value{gridVal, bd}); err == nil {
			t.Fatalf("Finding #4 expected VM error on invalid runtime shift3d dims")
		}
		if backendMode == "both" {
			if _, err := EvalCompiledCKernel(cDynShift, cDynShift.KernelMap()["dynShift:dims:"], []Value{gridVal, bd}, gridVal.Shape); err == nil {
				t.Fatalf("Finding #4 expected compiled C error on invalid runtime shift3d dims")
			}
		}
	}

	// 5. Huge `sliceFrom:dropLast:` bounds (`1073741824 + 1073741824`) return clean error instead of Go panic.
	cHugeSlice, err := ast.ParseCorpus(`
kernel hugeSlice: f32[N] xs s: i32 s d: i32 d -> i32 [
    (xs sliceFrom: s dropLast: d) length
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cHugeSlice): %v", err)
	}
	_, err = NewVM(cHugeSlice).EvalKernel(cHugeSlice.KernelMap()["hugeSlice:s:d:"], []Value{gridVal, IntVal(1073741824), IntVal(1073741824)})
	if err == nil || !strings.Contains(err.Error(), "invalid bounds") {
		t.Fatalf("Finding #5 expected clean invalid bounds error without panic, got %v", err)
	}

	// 6 & 7. Large `scan:into:` uses heap on C / clear cap error on Metal, and 16-stage array chain avoids exponential blowup.
	cBigScan, err := ast.ParseCorpus(`
kernel bigScan: f32[N] xs -> f32[N] [
    xs scan: 0.0 into: [ :a :x | a + x ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cBigScan): %v", err)
	}
	in4M, out4M, err := SpecializeKernelDims(cBigScan, cBigScan.KernelMap()["bigScan:"], "N=4000000")
	if err != nil {
		t.Fatalf("SpecializeKernelDims(4000000): %v", err)
	}
	ckScan, err := CompileKernel(cBigScan, cBigScan.KernelMap()["bigScan:"], in4M, out4M, TargetC)
	if err != nil || !strings.Contains(ckScan.Source, "calloc(") {
		t.Fatalf("Finding #6 expected TargetC to heap-allocate 4M scan buffer via calloc, err=%v", err)
	}
	if _, err := CompileKernel(cBigScan, cBigScan.KernelMap()["bigScan:"], in4M, out4M, TargetMetal); err == nil || !strings.Contains(err.Error(), "exceeds Metal per-thread memory limit") {
		t.Fatalf("Finding #6 expected TargetMetal to reject 4M local scan buffer cleanly, got %v", err)
	}

	var chainLines []string
	chainLines = append(chainLines, "kernel chain16: f32[N] x0 -> f32[N] [")
	chainLines = append(chainLines, "    | x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 x16 |")
	for i := 1; i <= 16; i++ {
		prev := "x" + itoaTest(i-1)
		cur := "x" + itoaTest(i)
		chainLines = append(chainLines, "    "+cur+" := "+prev+" with: ("+prev+" rotate: 1) collect: [ :a :b | a + b ].")
	}
	chainLines = append(chainLines, "    x16")
	chainLines = append(chainLines, "]")
	cChain16, err := ast.ParseCorpus(strings.Join(chainLines, "\n"))
	if err != nil {
		t.Fatalf("ParseCorpus(cChain16): %v", err)
	}
	in1k, out1k, _ := SpecializeKernelDims(cChain16, cChain16.KernelMap()["chain16:"], "N=1024")
	for _, tgt := range []Target{TargetC, TargetMetal} {
		ck, err := CompileKernel(cChain16, cChain16.KernelMap()["chain16:"], in1k, out1k, tgt)
		if err != nil {
			t.Fatalf("Finding #7 CompileKernel(%v, N=1024) failed on 16-stage chain: %v", tgt, err)
		}
		if strings.Count(ck.Source, "\n") > 500 {
			t.Fatalf("Finding #7 expected linear O(16) code size, got %d lines", strings.Count(ck.Source, "\n"))
		}
	}
	in16k, out16k, _ := SpecializeKernelDims(cChain16, cChain16.KernelMap()["chain16:"], "N=16384")
	ck16k, err := CompileKernel(cChain16, cChain16.KernelMap()["chain16:"], in16k, out16k, TargetC)
	if err != nil || strings.Count(ck16k.Source, "\n") > 500 {
		t.Fatalf("Finding #7 TargetC N=16384 16-stage chain failed or blew up: err=%v", err)
	}

	// 8. `lam grad -write` succeeds when regenerating stale AD declarations after changing a shape's slots.
	tmpDir := t.TempDir()
	staleFile := filepath.Join(tmpDir, "foo_mod.lam")
	v1Src := `module FooMod

shape Foo { f32 x. f32 y }

Foo >> normSq [ self x * self x + (self y * self y) ]
`
	if err := os.WriteFile(staleFile, []byte(v1Src), 0644); err != nil {
		t.Fatalf("WriteFile(v1Src): %v", err)
	}
	cV1, err := ast.LoadCorpusFileForGrad(staleFile, "Foo.normSq", "")
	if err != nil {
		t.Fatalf("LoadCorpusFileForGrad(v1): %v", err)
	}
	fooSh1, err := ParseShapeSpecWithCorpus(cV1, "Foo")
	if err != nil {
		t.Fatalf("ParseShapeSpecWithCorpus(Foo v1): %v", err)
	}
	resV1, err := DifferentiateTarget(cV1, "Foo.normSq", GradOptions{InShapes: []Shape{fooSh1}, Split: true})
	if err != nil {
		t.Fatalf("DifferentiateTarget(v1): %v", err)
	}
	if _, err := WriteGradToFile(staleFile, resV1, true); err != nil {
		t.Fatalf("WriteGradToFile(v1): %v", err)
	}
	// Now mutate `shape Foo` to add a 3rd slot `f32 z` while leaving the old 2-slot VJP/Fwd/Bwd declarations in `staleFile`!
	curBytes, _ := os.ReadFile(staleFile)
	mutSrc := strings.Replace(string(curBytes), "shape Foo { f32 x. f32 y }", "shape Foo { f32 x. f32 y. f32 z }", 1)
	if err := os.WriteFile(staleFile, []byte(mutSrc), 0644); err != nil {
		t.Fatalf("WriteFile(mutSrc): %v", err)
	}
	cV2, err := ast.LoadCorpusFileForGrad(staleFile, "Foo.normSq", "")
	if err != nil {
		t.Fatalf("Finding #8 LoadCorpusFileForGrad failed on stale VJP: %v", err)
	}
	fooSh2, err := ParseShapeSpecWithCorpus(cV2, "Foo")
	if err != nil {
		t.Fatalf("ParseShapeSpecWithCorpus(Foo v2): %v", err)
	}
	resV2, err := DifferentiateTarget(cV2, "Foo.normSq", GradOptions{InShapes: []Shape{fooSh2}, Split: true})
	if err != nil {
		t.Fatalf("Finding #8 DifferentiateTarget(v2) failed: %v", err)
	}
	if _, err := WriteGradToFile(staleFile, resV2, true); err != nil {
		t.Fatalf("Finding #8 WriteGradToFile(v2) failed to overwrite stale VJP: %v", err)
	}
	if _, err := ast.LoadCorpusFile(staleFile); err != nil {
		t.Fatalf("Finding #8 regenerated file failed LoadCorpusFile: %v", err)
	}

	// 9. `lam grad -name rot:by:vjp:` mangles multi-keyword custom names into valid shape stems.
	srcRot := `
module RotCustom

kernel rotateX: f32 x by: f32 k -> f32 [ x * k ]
`
	cRot, err := ast.ParseCorpus(srcRot)
	if err != nil {
		t.Fatalf("ParseCorpus(cRot): %v", err)
	}
	grRot, err := DifferentiateTarget(cRot, "kernel.rotateX:by:", GradOptions{CustomName: "rot:by:vjp:", Split: true})
	if err != nil {
		t.Fatalf("Finding #9 DifferentiateTarget(-name rot:by:vjp:): %v", err)
	}
	if strings.Contains(grRot.GradShapeDecl.Name, ":") {
		t.Fatalf("Finding #9 illegal colon in GradShapeDecl name %q", grRot.GradShapeDecl.Name)
	}
	if _, err := ast.ParseCorpus(srcRot + "\n" + grRot.FormatDecls(true)); err != nil {
		t.Fatalf("Finding #9 ParseCorpus with -name rot:by:vjp: failed: %v\n%s", err, grRot.FormatDecls(true))
	}

	// 10. `ifTrue:ifFalse:` rejects mixed Int/Float leaves inside tuples on compiled backends just like the VM.
	cMixTupleBr, err := ast.ParseCorpus(`
kernel badTupleBranch: bool c -> { f32. f32 } [
    c ifTrue: [ { 1. 2.0 } ] ifFalse: [ { 1.0. 2.0 } ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cMixTupleBr): %v", err)
	}
	if _, err := NewVM(cMixTupleBr).EvalKernel(cMixTupleBr.KernelMap()["badTupleBranch:"], []Value{BoolVal(true)}); err == nil {
		t.Fatalf("Finding #10 expected VM to reject { i32. f32 } vs { f32. f32 } branch")
	}
	if _, err := CompileKernel(cMixTupleBr, cMixTupleBr.KernelMap()["badTupleBranch:"], []Shape{ScalarShape(KindBool)}, PairShape(ScalarShape(KindFloat), ScalarShape(KindFloat)), TargetC); err == nil {
		t.Fatalf("Finding #10 expected CompileKernel(TargetC) to reject { i32. f32 } vs { f32. f32 } branch")
	}

	// 11. `"out": []` W_dyn-only placeholder fixtures pass `VerifyLamCorpus` without comparing against dummy 0.0.
	cProbeOut, err := ast.ParseCorpus(`
kernel arrProbe: f32[N] xs -> f32[N] [ xs collect: [ :x | x + 5.0 ] ]
kernel scalProbe: f32 x -> f32 [ x + 5.0 ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cProbeOut): %v", err)
	}
	probsProbeOut := []LamProblem{
		{ID: "arrProbe:", Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0}}, Out: []any{}}}},
		{ID: "scalProbe:", Tests: []LamTestCase{{In: []any{3.0}, Out: []any{}}}},
	}
	if _, err := VerifyLamCorpus(cProbeOut, probsProbeOut, false, backendMode); err != nil {
		t.Fatalf("Finding #11 expected placeholder out:[] fixtures to pass VerifyLamCorpus, got %v", err)
	}
}

func mustPair(a, b Value) Value {
	p, _ := PairVal(a, b)
	return p
}

func itoaTest(n int) string {
	if n == 0 {
		return "0"
	}
	var digits []byte
	for n > 0 {
		digits = append([]byte{byte('0' + n%10)}, digits...)
		n /= 10
	}
	return string(digits)
}
