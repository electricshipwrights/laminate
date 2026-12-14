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
	probs[1].Tests[0].Out = float64(outV.F32)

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
	if out, err := exec.Command(binPath, "primitives").CombinedOutput(); err != nil || !strings.Contains(string(out), "34 total") {
		t.Fatalf("lam primitives failed: %v\n%s", err, string(out))
	}

	tmpCorpus := filepath.Join(tmpDir, "geometry_copy.lam")
	geomSrc, err := os.ReadFile("../../examples/geometry/geometry.lam")
	if err != nil {
		t.Fatalf("read geometry.lam: %v", err)
	}
	commentBanner := "\"Custom header comment that MUST survive idempotent lam grad -write\"\n"
	withComment := commentBanner + string(geomSrc)
	if err := os.WriteFile(tmpCorpus, []byte(withComment), 0644); err != nil {
		t.Fatalf("write geometry_copy.lam: %v", err)
	}
	geomProbs := "../../examples/geometry/problems.json"
	if out, err := exec.Command(binPath, "check", "-all", "-corpus", tmpCorpus, "-problems", geomProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check failed: %v\n%s", err, string(out))
	}
	statsOut, err := exec.Command(binPath, "stats", "-corpus", tmpCorpus, "-problems", geomProbs).CombinedOutput()
	if err != nil {
		t.Fatalf("lam stats -problems failed: %v\n%s", err, string(statsOut))
	}
	for _, wantSub := range []string{"L_compute:", "L_plumbing:", "L_static:", "W_dyn_total:", "Combined Score:", "[inst]", "[mod]"} {
		if !strings.Contains(string(statsOut), wantSub) {
			t.Fatalf("stats output missing %q:\n%s", wantSub, string(statsOut))
		}
	}

	// Standalone `lam compile -dims N=128` with ZERO `problems.json`!
	if HasMetalToolchain() {
		compDir := filepath.Join(tmpDir, "comp_out")
		if out, err := exec.Command(binPath, "compile", "-corpus", tmpCorpus, "-entry", "rotatePoints:by:", "-dims", "N=128", "-out", compDir).CombinedOutput(); err != nil {
			t.Fatalf("lam compile -dims N=128 (without problems.json) failed: %v\n%s", err, string(out))
		}
		if _, err := os.Stat(filepath.Join(compDir, "bench_c")); err != nil {
			t.Fatalf("expected bench_c binary: %v", err)
		}
	}

	// Idempotent `lam grad -write` (run twice; second run must replace in place and yield identical file bytes!).
	if out, err := exec.Command(binPath, "grad", "-corpus", tmpCorpus, "-word", "Geometry.besselJ1RatioK:dz:", "-in", "f32; f32", "-write").CombinedOutput(); err != nil {
		t.Fatalf("first lam grad -write failed: %v\n%s", err, string(out))
	}
	afterFirstBytes, err := os.ReadFile(tmpCorpus)
	if err != nil {
		t.Fatal(err)
	}
	afterFirst := string(afterFirstBytes)
	if !strings.HasPrefix(afterFirst, withComment) {
		t.Fatalf("lam grad -write disturbed existing corpus comments or definitions")
	}
	if !strings.Contains(afterFirst, "shape Geometry_besselJ1RatioK_dz_2Grad") || !strings.Contains(afterFirst, "besselJ1RatioK: k dz: dz vjp: dOut") {
		t.Fatalf("lam grad -write missing expected Grad shape or VJP method:\n%s", afterFirst)
	}
	if out, err := exec.Command(binPath, "grad", "-corpus", tmpCorpus, "-word", "Geometry.besselJ1RatioK:dz:", "-in", "f32; f32", "-write").CombinedOutput(); err != nil {
		t.Fatalf("second (idempotent) lam grad -write failed: %v\n%s", err, string(out))
	}
	afterSecondBytes, err := os.ReadFile(tmpCorpus)
	if err != nil {
		t.Fatal(err)
	}
	if string(afterSecondBytes) != afterFirst {
		t.Fatalf("lam grad -write is NOT idempotent!\n--- First ---\n%s\n--- Second ---\n%s", afterFirst, string(afterSecondBytes))
	}
	if out, err := exec.Command(binPath, "check", "-all", "-corpus", tmpCorpus, "-problems", geomProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check after idempotent grad -write failed: %v\n%s", err, string(out))
	}

	// Check `examples/stencil3d/heat3d.lam` + standalone `lam pipeline -schedule "...=1" -dims N=27`.
	heatCorpus := "../../examples/stencil3d/heat3d.lam"
	heatProbs := "../../examples/stencil3d/problems.json"
	if out, err := exec.Command(binPath, "check", "-all", "-corpus", heatCorpus, "-problems", heatProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check heat3d.lam failed: %v\n%s", err, string(out))
	}
	if HasMetalToolchain() {
		pipeDir := filepath.Join(tmpDir, "pipe_out")
		if out, err := exec.Command(binPath, "pipeline", "-corpus", heatCorpus, "-schedule", "laplacian:dims:dtAlpha:=1,eulerStep:dims:dtAlpha:=1", "-dims", "N=27", "-out", pipeDir).CombinedOutput(); err != nil {
			t.Fatalf("lam pipeline -schedule -dims failed: %v\n%s", err, string(out))
		}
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
kernel mIdivZero: i32 x -> i32 [ x / 0 ]
kernel mImodZero: i32 x -> i32 [ x % 0 ]
kernel mSqrtNeg: f32 x -> f32 [ x sqrt ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cEdge): %v", err)
	}
	km := cEdge.KernelMap()
	arr, _ := ArrayVal([]Value{FloatVal(10), FloatVal(20), FloatVal(30)})
	pairOut := PairShape(ScalarShape(KindFloat), ScalarShape(KindFloat))

	gotAt, err := EvalCompiledMetalKernel(cEdge, km["mClampAt:"], []Value{arr}, pairOut)
	if err != nil {
		t.Fatalf("EvalCompiledMetalKernel(mClampAt:): %v", err)
	}
	wantAt, _ := PairVal(FloatVal(10), FloatVal(30))
	if !ValuesApproxEqual(gotAt, wantAt, 1e-6, 1e-6) {
		t.Fatalf("Metal clamped at: mismatch: got %s, want %s", gotAt.String(), wantAt.String())
	}

	gotDiv0, err := EvalCompiledMetalKernel(cEdge, km["mIdivZero:"], []Value{IntVal(42)}, ScalarShape(KindInt))
	if err != nil || gotDiv0.Kind != KindInt || gotDiv0.I32 != 0 {
		t.Fatalf("Metal int div-by-zero mismatch: got %v, err %v", gotDiv0, err)
	}

	gotMod0, err := EvalCompiledMetalKernel(cEdge, km["mImodZero:"], []Value{IntVal(42)}, ScalarShape(KindInt))
	if err != nil || gotMod0.Kind != KindInt || gotMod0.I32 != 0 {
		t.Fatalf("Metal int mod-by-zero mismatch: got %v, err %v", gotMod0, err)
	}

	gotSqrtNeg, err := EvalCompiledMetalKernel(cEdge, km["mSqrtNeg:"], []Value{FloatVal(-4.0)}, ScalarShape(KindFloat))
	if err != nil || !ValuesApproxEqual(gotSqrtNeg, FloatVal(0.0), 1e-6, 1e-6) {
		t.Fatalf("Metal negative sqrt clamp mismatch: got %v, err %v", gotSqrtNeg, err)
	}
}
