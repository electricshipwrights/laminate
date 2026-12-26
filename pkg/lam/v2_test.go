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

func asSingleKernelScalaCorpus(c *ast.Corpus) *ast.Corpus {
	return c.Clone()
}

func copyStdlibToDir(t *testing.T, dstStdlibDir string) {
	t.Helper()
	if err := os.MkdirAll(dstStdlibDir, 0755); err != nil {
		t.Fatalf("MkdirAll(%s): %v", dstStdlibDir, err)
	}
	entries, err := os.ReadDir("../../stdlib")
	if err != nil {
		t.Fatalf("ReadDir(../../stdlib): %v", err)
	}
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".lam") {
			continue
		}
		data, rErr := os.ReadFile(filepath.Join("../../stdlib", ent.Name()))
		if rErr != nil {
			t.Fatalf("ReadFile(stdlib/%s): %v", ent.Name(), rErr)
		}
		if wErr := os.WriteFile(filepath.Join(dstStdlibDir, ent.Name()), data, 0644); wErr != nil {
			t.Fatalf("WriteFile(%s): %v", ent.Name(), wErr)
		}
	}
}

func TestZeroSSAShapesTraitsConstantsAndAD(t *testing.T) {
	InitLamPrimitives()

	lamSrc := `
package demo

case class Pair2(a, b) {
  def dupTuple = (this, this)
  def polyTerm = {
    val swapped = Pair2(b, a)
    val x = swapped.a
    val y = swapped.b
    val num = x.exp * y.sin
    val den = select(y > 0.4, y.sqrt * 2.5, y.sq + 1.5)
    num / den
  }
}

val Weights2 = (0 until 2).map { i => (i + 1) * 0.5 }

extension (x: Num) {
  def sq = x * x
}
`
	laySrc := `
package demo

def dupValTuple[T: Val](v: T): (T, T) = (v, v)

@grad
def pairPolyTerm(p: Pair2[F32]): F32 = p.polyTerm

kernel def pureRoute(p: Pair2[F32]): Pair2[F32] = {
  val t = (p.a, p.b)
  val (l, r) = t
  Pair2(r, l)
}

kernel def mappedEval(pts: Arr[Pair2[F32], 2], ws: Arr[F32, 2], bias: F32): F32 = {
  val shifted = ws.zip(Weights2).map { (w, c) => w + bias + (c - c) }
  val terms = pts.map { p => p.polyTerm }
  val prods = terms.zip(shifted).map { (t, w) => t * w }
  prods.foldLeft(0.0f) { (s, v) => s + v }
}
`
	c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion failed: %v", err)
	}

	probs := []LamProblem{
		{
			ID: "pureRoute",
			Tests: []LamTestCase{
				{
					In:  []any{map[string]any{"a": 3.0, "b": 7.0}},
					Out: map[string]any{"a": 7.0, "b": 3.0},
				},
			},
		},
		{
			ID: "mappedEval",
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
	inVals, _, _, _, err := SpecializeKernelFromJSON(c, km["mappedEval"], probs[1].Tests[0].In, nil)
	if err != nil {
		t.Fatalf("SpecializeKernelFromJSON: %v", err)
	}
	vm := NewVM(c)
	outV, err := vm.EvalKernel(km["mappedEval"], inVals)
	if err != nil {
		t.Fatalf("VM mappedEval failed: %v", err)
	}
	probs[1].Tests[0].Out = outV.AsF64()

	cSingle := asSingleKernelScalaCorpus(c)
	if _, err := VerifyLamCorpus(cSingle, probs, true, "vm"); err != nil {
		t.Fatalf("VerifyLamCorpus(single vm) failed: %v", err)
	}
	if _, err := VerifyLamCorpus(c, probs, true, "vm"); err != nil {
		t.Fatalf("VerifyLamCorpus(lay vm) failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cSingle, probs, true, "both"); err != nil {
			t.Fatalf("VerifyLamCorpus(single both) failed: %v", err)
		}
		if _, err := VerifyLamCorpus(c, probs, true, "both"); err != nil {
			t.Fatalf("VerifyLamCorpus(lay both) failed: %v", err)
		}
	}

	// Verify 0 SSA temporaries for pure routing (`pureRoute`):
	pureKD := km["pureRoute"]
	inPure, outPure, err := SpecializeKernelDims(cSingle, pureKD, "")
	if err != nil {
		t.Fatalf("SpecializeKernelDims(pureRoute): %v", err)
	}
	mkPure, err := CompileKernel(cSingle, pureKD, inPure, outPure, TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(pureRoute, TargetMetal) failed: %v", err)
	}
	if strings.Contains(mkPure.Source, "const float v_") || strings.Contains(mkPure.Source, "const int v_") {
		t.Fatalf("expected 0 SSA temporaries for pureRoute, got:\n%s", mkPure.Source)
	}

	// Verify in-memory `@grad` synthesis on `pairPolyTerm` (wrapping `Pair2.polyTerm`) compiles to Metal and matches central FD!
	pairSh := inPure[0]
	if err := c.ValidateAndSortDAG(); err != nil {
		t.Fatalf("synthesized @grad declarations failed ValidateAndSortDAG: %v", err)
	}
	var vjpSpec *ast.ScalaGradSpec
	for i := range c.ScalaGradSpecs {
		if c.ScalaGradSpecs[i].OrigName == "pairPolyTerm" {
			vjpSpec = &c.ScalaGradSpecs[i]
			break
		}
	}
	if vjpSpec == nil {
		t.Fatalf("missing ScalaGradSpec for pairPolyTerm")
	}
	vjpMethod := c.ModuleMethodMap()[vjpSpec.Module+"."+vjpSpec.VJPMethodSel]
	if _, err := CompileMethod(cSingle, vjpMethod, []Shape{pairSh, ScalarShape(KindFloat)}, TargetMetal); err != nil {
		t.Fatalf("Metal compile of pairPolyTerm.vjp failed: %v", err)
	}

	origMethod := c.InstanceMethodMap()["Pair2>>polyTerm"]
	for _, pt := range [][2]float32{{0.65, 0.9}, {0.2, 0.75}} {
		pv, _ := ShapeVal(pairSh, []Value{FloatVal(pt[0]), FloatVal(pt[1])})
		var got []float32
		if HasCCompiler() {
			cGradVal, err := EvalCompiledCMethod(cSingle, vjpMethod, []Value{pv, FloatVal(1.0)})
			if err != nil {
				t.Fatalf("EvalCompiledCMethod pairPolyTerm.vjp failed: %v", err)
			}
			FlattenValue(cGradVal, &got)
		} else {
			got = evalVMMethodFloats(t, cSingle, vjpMethod, []Value{pv, FloatVal(1.0)})
		}
		eps := float32(1e-3)
		for d := 0; d < 2; d++ {
			pp, pm := pt, pt
			pp[d] += eps
			pm[d] -= eps
			vp, _ := ShapeVal(pairSh, []Value{FloatVal(pp[0]), FloatVal(pp[1])})
			vmv, _ := ShapeVal(pairSh, []Value{FloatVal(pm[0]), FloatVal(pm[1])})
			fp := evalVMMethodFloats(t, cSingle, origMethod, []Value{vp})[0]
			fm := evalVMMethodFloats(t, cSingle, origMethod, []Value{vmv})[0]
			fd := float64(fp-fm) / (2.0 * float64(eps))
			if math.Abs(float64(got[d])-fd) > 2e-3 {
				t.Fatalf("pairPolyTerm.vjp pt=%v dim=%d: AD=%v vs FD=%v", pt, d, got[d], fd)
			}
		}
	}
}

func TestHoistingDynamicOpCostsAndFullCLI(t *testing.T) {
	InitLamPrimitives()

	// 1. Verify automatic LICM hoists loop-invariant SFU ops out of inner `.map` closures (8.00 matching hand-hoisted 8.00),
	// while per-element non-invariant SFU ops (`(a + x).sin`) remain 18.00 W_dyn.
	unhoisted, err := ast.ParseScalaLay(`
package hoist

kernel def rad[N](angles: Arr[F32, 3], xs: Buf[F32, N]): Buf[F32, N] = {
  xs.map { x =>
    angles.map { a => a.sin + x }.foldLeft(0.0f) { (s, v) => s + v }
  }
}
`)
	if err != nil {
		t.Fatalf("parse unhoisted: %v", err)
	}
	hoisted, err := ast.ParseScalaLay(`
package hoist

kernel def rad[N](angles: Arr[F32, 3], xs: Buf[F32, N]): Buf[F32, N] = {
  val sines = angles.map { a => a.sin }
  xs.map { x =>
    sines.map { s => s + x }.foldLeft(0.0f) { (acc, v) => acc + v }
  }
}
`)
	if err != nil {
		t.Fatalf("parse hoisted: %v", err)
	}
	nonInvariant, err := ast.ParseScalaLay(`
package hoist

kernel def rad[N](angles: Arr[F32, 3], xs: Buf[F32, N]): Buf[F32, N] = {
  xs.map { x =>
    angles.map { a => (a + x).sin }.foldLeft(0.0f) { (s, v) => s + v }
  }
}
`)
	if err != nil {
		t.Fatalf("parse nonInvariant: %v", err)
	}
	radProb := []LamProblem{
		{
			ID:    "rad",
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
	dNonInv, err := ComputeDynamicCosts(nonInvariant, radProb)
	if err != nil {
		t.Fatalf("ComputeDynamicCosts nonInvariant: %v", err)
	}
	if math.Abs(dUnhoist.WDynTotal-8.0) > 1e-9 || math.Abs(dHoist.WDynTotal-8.0) > 1e-9 || math.Abs(dNonInv.WDynTotal-18.0) > 1e-9 {
		t.Fatalf("unexpected hoisting W_dyn: auto-LICM unhoisted=%.2f (want 8.00), hoisted=%.2f (want 8.00), nonInvariant=%.2f (want 18.00)",
			dUnhoist.WDynTotal, dHoist.WDynTotal, dNonInv.WDynTotal)
	}

	// 2. End-to-end CLI verification (`primitives`, `check`, `stats`, `compile`, `pipeline`, in-memory `@grad` + `@synthesized` paste-safety, multi-file imports).
	tmpDir := t.TempDir()
	binPath := filepath.Join(tmpDir, "lam_bin")
	buildCmd := exec.Command("go", "build", "-buildvcs=false", "-o", binPath, "../../cmd/lam")
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("go build cmd/lam failed: %v\n%s", err, string(out))
	}
	primOutBytes, err := exec.Command(binPath, "primitives").CombinedOutput()
	primOut := string(primOutBytes)
	if err != nil || !strings.Contains(primOut, "(41 total)") || !strings.Contains(primOut, "(27 total)") {
		t.Fatalf("lam primitives failed or missing literal primitive counts (41 total) / (27 total): %v\n%s", err, primOut)
	}
	for _, mustName := range []string{
		"unary_-", "sin", "cos", "exp", "ln", "atan2", "sqrt", "rsqrt", "toF32", "toF64", "floorI32", "toI32", "selectPrec",
		"&&", "||", "select", "if", "Arr", "until", "apply", "size", "rotate", "slice", "updated",
		"map", "zip", "foldLeft", "scan", "solves",
		"rows", "cols", "view", "View.zip", "View.map", "shift3d", "stencil6", "toBuf", "toBufs", "unzipToBuf",
		"tabulate2d", "fold", "sum", "reduce2d",
		"Solver.luSolve", "Solver.pcg", "Solver.bicgstab", "Solver.converge", "Solver.solves", "Solver.loop",
	} {
		if !strings.Contains(primOut, mustName) {
			t.Fatalf("lam primitives missing expected primitive %q:\n%s", mustName, primOut)
		}
	}

	if err := os.WriteFile(filepath.Join(tmpDir, "laminate.toml"), []byte("[workspace]\nname = \"cli_test\"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	copyStdlibToDir(t, filepath.Join(tmpDir, "stdlib"))

	geomPkgDir := filepath.Join(tmpDir, "geometry")
	if err := os.MkdirAll(geomPkgDir, 0755); err != nil {
		t.Fatal(err)
	}
	tmpLam := filepath.Join(geomPkgDir, "geometry.lam")
	tmpCorpus := filepath.Join(geomPkgDir, "geometry.lay")
	geomLamSrc, err := os.ReadFile("../../examples/geometry/geometry.lam")
	if err != nil {
		t.Fatalf("read geometry.lam: %v", err)
	}
	geomLaySrc, err := os.ReadFile("../../examples/geometry/geometry.lay")
	if err != nil {
		t.Fatalf("read geometry.lay: %v", err)
	}
	commentBanner := "// Custom header comment preserved across in-memory Scala @grad inspection\n"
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
	// Method and kernel bodies print in .lam/.lay syntax, not the old Smalltalk-style syntax.
	for _, wantSub := range []string{
		"Complex.+", "Complex((re + other.re), (im + other.im))",
		"Num.sq", "(this * this)",
		"clippedPolyArea", "{ val cs = angle.cis; val rotPoly = poly.map { p => p.rotateCwBy(cs) }; clippedAreaOf(rotPoly, h) }",
		"-> Buf[Complex[F32], N] = { val rot = phi.cis; pts.map { p => (rot * p) } }",
	} {
		if !strings.Contains(string(statsOut), wantSub) {
			t.Fatalf("stats output missing %q:\n%s", wantSub, string(statsOut))
		}
	}
	for _, oldSyntax := range []string{" >> ", ":=", "[ :", "self ", "#periodic", "{ 1. ", "[f32]", "geometry."} {
		if strings.Contains(string(statsOut), oldSyntax) {
			t.Fatalf("stats output still contains old syntax %q:\n%s", oldSyntax, string(statsOut))
		}
	}

	// Standalone runtime-[N] `lam compile` on `.lay` with ZERO `-dims` and ZERO `problems.json`!
	if HasMetalToolchain() {
		compDir := filepath.Join(tmpDir, "comp_out")
		if out, err := exec.Command(binPath, "compile", "-corpus", tmpCorpus, "-entry", "rotatePoints", "-out", compDir).CombinedOutput(); err != nil {
			t.Fatalf("lam compile .lay (without -dims or problems.json) failed: %v\n%s", err, string(out))
		}
		for _, artifact := range []string{"kernel.h", "kernel.c", "kernel.metal", "bench_c"} {
			if _, err := os.Stat(filepath.Join(compDir, artifact)); err != nil {
				t.Fatalf("expected %s artifact: %v", artifact, err)
			}
		}
	}

	// Scala `lam grad` inspection dump + paste-safety + retired `-write` check:
	// 1. `-write` is retired for Scala `.lay` packages and must leave both `geometry.lam` and `geometry.lay` untouched!
	if out, err := exec.Command(binPath, "grad", "-corpus", tmpCorpus, "-write").CombinedOutput(); err == nil || !strings.Contains(string(out), "-write is retired") {
		t.Fatalf("expected lam grad -write to be rejected on Scala .lay, got err=%v out=%s", err, string(out))
	}
	afterLamBytes, err := os.ReadFile(tmpLam)
	if err != nil {
		t.Fatal(err)
	}
	if string(afterLamBytes) != withComment {
		t.Fatalf("geometry.lam was unexpectedly modified after rejected lam grad -write")
	}

	// 2. `lam grad <file.lay>` emits deterministic `@synthesized` blocks (both unfiltered and filtered via `-word rotatePoints`),
	//    and re-parsing `@synthesized` output as source is rejected for paste-safety!
	gradDump1, err := exec.Command(binPath, "grad", tmpCorpus).CombinedOutput()
	if err != nil {
		t.Fatalf("first lam grad geometry.lay failed: %v\n%s", err, string(gradDump1))
	}
	for _, want := range []string{
		"@synthesized",
		"grad polyArea[N] {",
		"grad rotatePoints[N] {",
		"grad quadGauss9[N] {",
		"grad clipLevelRoot {",
		"grad waveSpectrumWeights[M, P] {",
		"opaque type Tape =",
		"case class Grad(",
	} {
		if !strings.Contains(string(gradDump1), want) {
			t.Fatalf("lam grad geometry.lay missing %q:\n%s", want, string(gradDump1))
		}
	}
	dumpPath := filepath.Join(tmpDir, "rotate_dump.lay")
	if out, err := exec.Command(binPath, "grad", "-corpus", tmpCorpus, "-word", "rotatePoints", "-out", dumpPath).CombinedOutput(); err != nil {
		t.Fatalf("lam grad -word rotatePoints -out failed: %v\n%s", err, string(out))
	}
	rotDumpBytes, err := os.ReadFile(dumpPath)
	if err != nil {
		t.Fatal(err)
	}
	gradDump2, err := exec.Command(binPath, "grad", tmpCorpus).CombinedOutput()
	if err != nil {
		t.Fatalf("second lam grad geometry.lay failed: %v\n%s", err, string(gradDump2))
	}
	if string(gradDump2) != string(gradDump1) {
		t.Fatalf("lam grad geometry.lay output is not deterministic!")
	}
	if _, err := ast.ParseScalaLayWithDir(string(rotDumpBytes), geomPkgDir); err == nil || !strings.Contains(err.Error(), "@synthesized") {
		t.Fatalf("expected ParseScalaLayWithDir to reject @synthesized dump, got: %v", err)
	}

	// Check `examples/stencil3d/heat3d.lay` + runtime-[N] `lam compile -entry heatStep` + retired `lam pipeline`.
	heatCorpus := "../../examples/stencil3d/heat3d.lay"
	heatProbs := "../../examples/stencil3d/problems.json"
	if out, err := exec.Command(binPath, "check", "-all", "-grad", "-corpus", heatCorpus, "-problems", heatProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check -grad heat3d.lay failed: %v\n%s", err, string(out))
	}
	if HasMetalToolchain() {
		heatOutDir := filepath.Join(tmpDir, "heat_out")
		if out, err := exec.Command(binPath, "compile", "-corpus", heatCorpus, "-entry", "heatStep", "-out", heatOutDir).CombinedOutput(); err != nil {
			t.Fatalf("lam compile heat3d.lay heatStep failed: %v\n%s", err, string(out))
		}
	}
	if out, err := exec.Command(binPath, "pipeline", "-corpus", heatCorpus, "-schedule", "laplacian=1").CombinedOutput(); err == nil || !strings.Contains(string(out), "retired in Phase 1 Step 5") {
		t.Fatalf("expected retired lam pipeline error message, got err=%v out=%s", err, string(out))
	}

	// Multi-file `import` + tree-shaking + `lam grad` inspection & paste-safety.
	modMathDir := filepath.Join(tmpDir, "mathlib")
	modAppDir := filepath.Join(tmpDir, "app")
	if err := os.MkdirAll(modMathDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(modAppDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modMathDir, "mathlib.lam"), []byte(`package mathlib

extension (x: Num) {
  def sq = x * x
}

def lerp(a, b, t) = a + (b - a) * t
def unusedHeavy(x) = x.sin * x.cos * x.exp / 2.0
`), 0644); err != nil {
		t.Fatal(err)
	}
	modAppPath := filepath.Join(modAppDir, "app.lay")
	modAppProbs := filepath.Join(modAppDir, "problems.json")
	if err := os.WriteFile(modAppPath, []byte(`// App using mathlib
package app

import mathlib.*
import mathlib as math

@grad
def quadBlend(a: F32, b: F32, t: F32): F32 =
  math.lerp(a.sq, b.sq, t)

@grad
kernel def pBlend(a: F32, b: F32, t: F32): F32 =
  quadBlend(a, b, t)
`), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(modAppProbs, []byte(`[{"id":"pBlend","tests":[{"in":[2.0,10.0,0.25],"out":28.0}]}]`), 0644); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(binPath, "check", "-all", "-grad", "-corpus", modAppPath, "-problems", modAppProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check -grad on imported corpus failed: %v\n%s", err, string(out))
	}
	modStats, err := exec.Command(binPath, "stats", "-corpus", modAppPath, "-problems", modAppProbs).CombinedOutput()
	if err != nil {
		t.Fatalf("lam stats on imported corpus failed: %v\n%s", err, string(modStats))
	}
	if strings.Contains(string(modStats), "unusedHeavy") || !strings.Contains(string(modStats), "Imports:") {
		t.Fatalf("expected unusedHeavy to be tree-shaken and Imports header shown:\n%s", string(modStats))
	}
	appGradOut, err := exec.Command(binPath, "grad", modAppPath).CombinedOutput()
	if err != nil {
		t.Fatalf("lam grad on imported corpus failed: %v\n%s", err, string(appGradOut))
	}
	if !strings.Contains(string(appGradOut), "grad quadBlend {") || !strings.Contains(string(appGradOut), "grad pBlend {") {
		t.Fatalf("expected synthesized quadBlend and pBlend in lam grad output:\n%s", string(appGradOut))
	}
	if _, err := ast.ParseScalaLayWithDir(string(appGradOut), modAppDir); err == nil || !strings.Contains(err.Error(), "@synthesized") {
		t.Fatalf("expected pasting @synthesized imported dump to be rejected, got: %v", err)
	}
}

func TestMetalBackendExecutionAndSemantics(t *testing.T) {
	InitLamPrimitives()

	cValid, err := ast.ParseScalaLayWithCompanion(`
package mvec

extension (x: Num) {
  def sq = x * x
}
`, `
package mvec

kernel def mVec[N](xs: Buf[F32, N]): Buf[F32, N] =
  xs.map { x => (x.sq + 1.0f).sqrt }
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cValid): %v", err)
	}
	probs := []LamProblem{
		{
			ID: "mVec",
			Tests: []LamTestCase{
				{In: []any{[]any{0.0, 3.0, 4.0}}, Out: []any{1.0, math.Sqrt(10.0), math.Sqrt(17.0)}},
			},
		},
	}

	cEdgeRaw, err := ast.ParseScalaLay(`
package medge

kernel def mClampAt(arr: Arr[F32, 3]): (F32, F32) = (arr(-3), arr(99))
kernel def mGuardedAt(arr: Arr[F32, 3], i: I32): F32 = select(i >= 0 && i < 3, arr(i), 99.0f)
kernel def mIdivZero(x: I32, d: I32): I32 = x / d
kernel def mImodZero(x: I32, d: I32): I32 = x % d
kernel def mSqrtNeg(x: F32): F32 = x.sqrt
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cEdge): %v", err)
	}
	cEdge := asSingleKernelScalaCorpus(cEdgeRaw)
	km := cEdge.KernelMap()
	arr, _ := ArrayVal([]Value{FloatVal(10), FloatVal(20), FloatVal(30)})
	pairOut := PairShape(ScalarShape(KindFloat), ScalarShape(KindFloat))

	// Always verify Metal MSL code generation for every edge-case kernel even when no runtime GPU device is accessible:
	for _, spec := range []struct {
		name string
		ins  []Shape
		out  Shape
	}{
		{"mClampAt", []Shape{arr.Shape}, pairOut},
		{"mGuardedAt", []Shape{arr.Shape, ScalarShape(KindInt)}, ScalarShape(KindFloat)},
		{"mIdivZero", []Shape{ScalarShape(KindInt), ScalarShape(KindInt)}, ScalarShape(KindInt)},
		{"mImodZero", []Shape{ScalarShape(KindInt), ScalarShape(KindInt)}, ScalarShape(KindInt)},
		{"mSqrtNeg", []Shape{ScalarShape(KindFloat)}, ScalarShape(KindFloat)},
	} {
		if _, err := CompileKernel(cEdge, km[spec.name], spec.ins, spec.out, TargetMetal); err != nil {
			t.Fatalf("CompileKernel(%s, TargetMetal) failed: %v", spec.name, err)
		}
	}

	if !HasMetalDevice() {
		t.Skip("no runtime Metal GPU device available")
	}

	if _, err := VerifyLamCorpus(cValid, probs, false, "all"); err != nil {
		t.Fatalf("VerifyLamCorpus(-backend all) failed: %v", err)
	}
	if _, err := VerifyLamCorpus(asSingleKernelScalaCorpus(cValid), probs, false, "all"); err != nil {
		t.Fatalf("VerifyLamCorpus(single -backend all) failed: %v", err)
	}

	// Step 4 (§6.1 G6): Metal no longer silently clamps unguarded faults; it sets `fault_bits`!
	if _, err := EvalCompiledMetalKernel(cEdge, km["mClampAt"], []Value{arr}, pairOut); err == nil {
		t.Fatalf("expected FAULT_OOB on unguarded Metal OOB arr(i)")
	} else if fm, ok := ExtractRuntimeFault(err); !ok || fm != FaultOOB {
		t.Fatalf("expected FaultOOB, got %v", err)
	}

	// Guarded `select` discards the unselected OOB `arr(i)` taint cleanly on Metal GPU:
	gotGuardedAt, err := EvalCompiledMetalKernel(cEdge, km["mGuardedAt"], []Value{arr, IntVal(-3)}, ScalarShape(KindFloat))
	if err != nil || !ValuesApproxEqual(gotGuardedAt, FloatVal(99.0), 1e-6, 1e-6) {
		t.Fatalf("Metal guarded index mismatch: got %v, err %v", gotGuardedAt, err)
	}

	if _, err := EvalCompiledMetalKernel(cEdge, km["mIdivZero"], []Value{IntVal(42), IntVal(0)}, ScalarShape(KindInt)); err == nil {
		t.Fatalf("expected FAULT_DIV_ZERO on Metal int div-by-zero")
	} else if fm, ok := ExtractRuntimeFault(err); !ok || fm != FaultDivZero {
		t.Fatalf("expected FaultDivZero on int /, got %v", err)
	}

	if _, err := EvalCompiledMetalKernel(cEdge, km["mImodZero"], []Value{IntVal(42), IntVal(0)}, ScalarShape(KindInt)); err == nil {
		t.Fatalf("expected FAULT_DIV_ZERO on Metal int mod-by-zero")
	} else if fm, ok := ExtractRuntimeFault(err); !ok || fm != FaultDivZero {
		t.Fatalf("expected FaultDivZero on int %%, got %v", err)
	}

	if _, err := EvalCompiledMetalKernel(cEdge, km["mSqrtNeg"], []Value{FloatVal(-4.0)}, ScalarShape(KindFloat)); err == nil {
		t.Fatalf("expected FAULT_DOMAIN on Metal sqrt(-4.0)")
	} else if fm, ok := ExtractRuntimeFault(err); !ok || fm != FaultDomain {
		t.Fatalf("expected FaultDomain on sqrt(-4.0), got %v", err)
	}

	// Tiny negative `[-1e-6, 0]` clamps cleanly to 0 without faulting across all backends:
	gotSqrtTiny, err := EvalCompiledMetalKernel(cEdge, km["mSqrtNeg"], []Value{FloatVal(-5e-7)}, ScalarShape(KindFloat))
	if err != nil || !ValuesApproxEqual(gotSqrtTiny, FloatVal(0.0), 1e-6, 1e-6) {
		t.Fatalf("Metal tiny negative sqrt [-1e-6, 0] clamp mismatch: got %v, err %v", gotSqrtTiny, err)
	}
}

func TestPR2ReviewRegressions(t *testing.T) {
	InitLamPrimitives()

	// 1. PR #2 Comment #1: Unbound N in return type rejected; computed top-level constants first evaluated
	//    inside a `.map` probe or `if/else` arm evaluate identically across VM and compiled C.
	_, err := ast.ParseScalaLay(`
package consts

val TwoPi: F32 = 2.0f * 3.25f
val Half: F32 = TwoPi / 4.0f

kernel def probeConst(xs: Arr[F32, 2]): Buf[F32, N] =
  xs.map { x => x * 3.0f + TwoPi + Half }
`)
	if err == nil {
		t.Fatalf("expected unbound N on probeConst signature without [N] in input")
	}
	cConst, err := ast.ParseScalaLayWithCompanion(`
package consts

val TwoPi = 2.0 * 3.25
val Half = TwoPi / 4.0
val BranchC = 1.5 + 2.5
`, `
package consts

kernel def probeConst[N](xs: Buf[F32, N]): Buf[F32, N] =
  xs.map { x => x * 3.0f + TwoPi + Half }

kernel def branchConst(x: F32): F32 =
  if (x > 0.0f) x + BranchC else BranchC * 2.0f
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cConst): %v", err)
	}
	probsConst := []LamProblem{
		{
			ID: "probeConst",
			Tests: []LamTestCase{
				{In: []any{[]any{1.0, 2.0}}, Out: []any{11.125, 14.125}},
			},
		},
		{
			ID: "branchConst",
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
		t.Fatalf("Comment #1 computed constants (.lay) failed across %s: %v", backendMode, err)
	}
	if _, err := VerifyLamCorpus(asSingleKernelScalaCorpus(cConst), probsConst, false, backendMode); err != nil {
		t.Fatalf("Comment #1 computed constants (single-kernel) failed across %s: %v", backendMode, err)
	}

	// 2. PR #2 Comment #2: User combinator in `.lam` called inside its own closure argument (no false cyclic call in VM, C, or AD).
	cComb, err := ast.ParseScalaLam(`
package comb

extension (arr: Arr) {
  def sumBy(blk) = arr.map(blk).foldLeft(0.0) { (a, b) => a + b }
}

def outerSum(xs, ys) =
  xs.sumBy { x => ys.sumBy { y => x * y } }
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cComb): %v", err)
	}
	mdOuter := cComb.ModuleMethodMap()["comb.outerSum"]
	xsComb, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(2.0)})
	ysComb, _ := ArrayVal([]Value{FloatVal(3.0), FloatVal(4.0), FloatVal(5.0)})
	if gotComb := evalVMMethodFloats(t, cComb, mdOuter, []Value{xsComb, ysComb}); gotComb[0] != 36.0 {
		t.Fatalf("Comment #2 VM outerSum = %v, want 36.0", gotComb)
	}
	if HasCCompiler() {
		cOutComb, err := EvalCompiledCMethod(cComb, mdOuter, []Value{xsComb, ysComb})
		if err != nil || cOutComb.AsF64() != 36.0 {
			t.Fatalf("Comment #2 C outerSum failed: val=%v err=%v", cOutComb, err)
		}
	}
	if _, err := DifferentiateBody(cComb, mdOuter.Body, mdOuter.Params, GradOptions{
		InShapes: []Shape{ArrayShape(2, ScalarShape(KindFloat)), ArrayShape(3, ScalarShape(KindFloat))},
	}); err != nil {
		t.Fatalf("Comment #2 DifferentiateBody failed on nested user combinator: %v", err)
	}
	cCombLay, err := ast.ParseScalaLayWithCompanion(`
package comb
extension (arr: Arr) {
  def sumBy(blk) = arr.map(blk).foldLeft(0.0) { (a, b) => a + b }
}
def outerSum(xs, ys) = xs.sumBy { x => ys.sumBy { y => x * y } }
`, `
package comb
kernel def kOuterSum(xs: Arr[F32, 2], ys: Arr[F32, 3]): F32 = outerSum(xs, ys)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cCombLay): %v", err)
	}
	if _, err := VerifyLamCorpus(cCombLay, []LamProblem{{
		ID:    "kOuterSum",
		Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0}, []any{3.0, 4.0, 5.0}}, Out: 36.0}},
	}}, true, activeGradBackend()); err != nil {
		t.Fatalf("Comment #2 all-backend kOuterSum failed: %v", err)
	}

	// 3. PR #2 Comment #3: Nested 2D arrays `Buf[Arr[F32, 3], N]` preserve outer (2) then inner (3) dimension order.
	c2D, err := ast.ParseScalaLay(`
package grid2d

@grad
kernel def sumGrid[N](grid: Buf[Arr[F32, 3], N]): F32 = {
  grid.map { row =>
    row(2) + row.foldLeft(0.0f) { (a, b) => a + b }
  }.sum
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(c2D): %v", err)
	}
	kd2D := c2D.KernelMap()["sumGrid"]
	inShapes2D, _, err := SpecializeKernelDims(c2D, kd2D, "2")
	if err != nil {
		t.Fatalf("SpecializeKernelDims(2): %v", err)
	}
	if inShapes2D[0].ArrayLen != 2 || inShapes2D[0].Elem == nil || inShapes2D[0].Elem.ArrayLen != 3 {
		t.Fatalf("Comment #3 SpecializeKernelDims swapped nested 2D array: got %s, want f32[2][3]", inShapes2D[0].String())
	}
	probs2D := []LamProblem{
		{
			ID: "sumGrid",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{[]any{1.0, 2.0, 3.0}, []any{4.0, 5.0, 6.0}}},
					Out: 30.0, // (3 + 6) + (6 + 15)
				},
			},
		},
	}
	if _, err := VerifyLamCorpus(c2D, probs2D, false, backendMode); err != nil {
		t.Fatalf("Comment #3 nested Buf[Arr[F32, 3], N] execution failed: %v", err)
	}
	gradText2D, err := FormatScalaSynthesizedGrad(c2D)
	if err != nil {
		t.Fatalf("Comment #3 FormatScalaSynthesizedGrad(sumGrid): %v", err)
	}
	if !strings.Contains(gradText2D, "Buf[Arr[F32, 3], N]") {
		t.Fatalf("Comment #3 expected outer-to-inner Buf[Arr[F32, 3], N] in @synthesized grad output, got:\n%s", gradText2D)
	}

	// 4. PR #2 Comment #5: Right-nested `{"pair": ...}` JSON binding on >= 3-element tuples with symbolic dims.
	cTri, err := ast.ParseScalaLay(`
package trimod

kernel def tri[N](t: (Buf[F32, N], I32, I32)): F32 = {
  val (xs, a, b) = t
  xs.sum + a + b
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cTri): %v", err)
	}
	probsTri := []LamProblem{
		{
			ID: "tri",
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

	// 5. PR #2 Comment #6: `if/else` in untyped `.lam` with mixed `I32` and `F32` arms promotes cleanly on VM and C
	//    without executing the unchosen arm (preserving W_dyn and guarded safety), while rejecting incompatible arm shapes
	//    both at `.lay` Pass-1 typecheck time and on the `.lam` VM.
	cMixLam, err := ast.ParseScalaLam(`
package mixbr

def mixedBranch(xs) = xs.map { x => if (x > 0.0) 1 else x * 2.5 }
def safeGuardedBranch(x) = if (x == 0.0) 0 else 1.0 / x
def badBranch(b) = if (b) true else 1.0
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cMixLam): %v", err)
	}
	mmMix := cMixLam.ModuleMethodMap()
	inMixArr, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(-2.0)})
	gotMix := evalVMMethodFloats(t, cMixLam, mmMix["mixbr.mixedBranch"], []Value{inMixArr})
	if len(gotMix) != 2 || gotMix[0] != 1.0 || gotMix[1] != -5.0 {
		t.Fatalf("Comment #6 VM mixedBranch got %v, want [1, -5]", gotMix)
	}
	if g0 := evalVMMethodFloats(t, cMixLam, mmMix["mixbr.safeGuardedBranch"], []Value{FloatVal(0.0)}); g0[0] != 0.0 {
		t.Fatalf("Comment #6 VM safeGuardedBranch(0.0) = %v, want 0", g0)
	}
	if g2 := evalVMMethodFloats(t, cMixLam, mmMix["mixbr.safeGuardedBranch"], []Value{FloatVal(2.0)}); g2[0] != 0.5 {
		t.Fatalf("Comment #6 VM safeGuardedBranch(2.0) = %v, want 0.5", g2)
	}
	if HasCCompiler() {
		cOutMix, err := EvalCompiledCMethod(cMixLam, mmMix["mixbr.mixedBranch"], []Value{inMixArr})
		if err != nil || cOutMix.Elems[0].AsF64() != 1.0 || cOutMix.Elems[1].AsF64() != -5.0 {
			t.Fatalf("Comment #6 C mixedBranch failed: val=%v err=%v", cOutMix, err)
		}
		cOutGuard, err := EvalCompiledCMethod(cMixLam, mmMix["mixbr.safeGuardedBranch"], []Value{FloatVal(0.0)})
		if err != nil || cOutGuard.AsF64() != 0.0 {
			t.Fatalf("Comment #6 C safeGuardedBranch(0.0) failed: val=%v err=%v", cOutGuard, err)
		}
	}
	cMixLay, err := ast.ParseScalaLayWithCompanion(`
package mixbr
def mixedBranch(xs) = xs.map { x => if (x > 0.0) 1 else x * 2.5 }
def safeGuardedBranch(x) = if (x == 0.0) 0 else 1.0 / x
`, `
package mixbr
kernel def kMixedBranch(xs: Arr[F32, 2]): Arr[F32, 2] = mixedBranch(xs)
kernel def kSafeGuarded(x: F32): F32 = safeGuardedBranch(x)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cMixLay): %v", err)
	}
	if _, err := VerifyLamCorpus(cMixLay, []LamProblem{
		{ID: "kMixedBranch", Tests: []LamTestCase{{In: []any{[]any{1.0, -2.0}}, Out: []any{1.0, -5.0}}}},
		{ID: "kSafeGuarded", Tests: []LamTestCase{{In: []any{0.0}, Out: 0.0}, {In: []any{2.0}, Out: 0.5}}},
	}, true, activeGradBackend()); err != nil {
		t.Fatalf("Comment #6 all-backend kMixedBranch/kSafeGuarded failed: %v", err)
	}
	if _, err := NewVM(cMixLam).EvalMethod(mmMix["mixbr.badBranch"], []Value{BoolVal(true)}); err == nil {
		t.Fatalf("Comment #6 expected VM to reject mismatched Bool vs Float arms even when true arm is taken")
	}
	if _, err := ast.ParseScalaLay(`
package badbr
kernel def badBranch(b: Bool): Bool = if (b) true else 1.0f
`); err == nil {
		t.Fatalf("Comment #6 expected ParseScalaLay Pass-1 to reject Bool vs F32 branch arms")
	}

	// 6. PR #2 Comment #7: Field element types (`Buf[I32, N]` vs `Buf[F32, C]` and `Arr[I32, 4]` vs `Arr[F32, 4]`)
	//    are validated statically in `.lay` AND in `CompileMethod` (`checkSymMatchesSlotType`).
	if _, err := ast.ParseScalaLay(`
package badslot
case class Mesh[C](vals: Buf[F32, C], w: F32)
kernel def badMesh[N](xs: Buf[F32, N]): F32 = {
  val m = Mesh(xs.map { x => 3 }, 2.0f)
  m.w
}
`); err == nil {
		t.Fatalf("Comment #7 expected ParseScalaLay to reject Buf[I32, N] for Buf[F32, C] field")
	}
	cBadSlotHelper, err := ast.ParseScalaLay(`
package slotchk
case class FixedMesh(vals: Arr[F32, 4], w: F32)
kernel def okMesh(m: FixedMesh): F32 = m.w
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cBadSlotHelper): %v", err)
	}
	// Resolve `FixedMesh(...)` constructor send via a `.lam` corpus merged with typed `FixedMesh` `ShapeDecl`:
	cLamSlot, err := ast.ParseScalaLam(`
package slotchk
case class FixedMesh(vals, w)
def badMesh(xs) = {
  val m = FixedMesh(xs.map { x => 3 }, 2.0)
  m.w
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cLamSlot): %v", err)
	}
	cLamSlot.Shapes = cBadSlotHelper.Shapes
	_, err = CompileMethod(cLamSlot, cLamSlot.ModuleMethodMap()["slotchk.badMesh"], []Shape{ArrayShape(4, ScalarShape(KindFloat))}, TargetC)
	if err == nil || !strings.Contains(err.Error(), `slot "vals" expects`) {
		t.Fatalf("Comment #7 expected CompileMethod to reject i32[4] for f32[4] slot, got %v", err)
	}

	// 7. PR #2 Comment #8: `SpecializeKernelDims` rejects unknown dimension names in `-dims`.
	cGeom, err := ast.LoadCorpusFile("../../examples/geometry/geometry.lay")
	if err != nil {
		t.Fatalf("LoadCorpusFile(geometry.lay): %v", err)
	}
	kdQuad := cGeom.KernelMap()["quadGauss9"]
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
	if HasCCompiler() {
		backendMode = "both"
	}

	// 1. Nested constant referenced inside another constant's `.map` block.
	cNestedConst, err := ast.ParseScalaLayWithCompanion(`
package nestedconst

val A = 2.0 * 3.0
val B = (0 until 4).map { i => A + 1.0 + i }
`, `
package nestedconst

kernel def readB(idx: I32): F32 = B(idx)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(cNestedConst): %v", err)
	}
	probsNested := []LamProblem{{
		ID:    "readB",
		Tests: []LamTestCase{{In: []any{map[string]any{"int": 1.0}}, Out: 8.0}},
	}}
	if _, err := VerifyLamCorpus(cNestedConst, probsNested, false, backendMode); err != nil {
		t.Fatalf("Finding #1 nested constant inside .map failed: %v", err)
	}
	if _, err := VerifyLamCorpus(asSingleKernelScalaCorpus(cNestedConst), probsNested, false, backendMode); err != nil {
		t.Fatalf("Finding #1 nested constant (single-kernel) failed: %v", err)
	}

	// 2. `sqrt` VJP at y = 0.0 returns guarded 0.0 without dividing by 0.0.
	cSqrt, err := ast.ParseScalaLay(`
package sqrtzero

@grad
kernel def f7(x: F32): F32 = (x * x).sqrt
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cSqrt): %v", err)
	}
	probsSqrt := []LamProblem{{
		ID: "f7.vjp",
		Tests: []LamTestCase{
			{In: []any{0.0, 1.0}, Out: map[string]any{"x": 0.0}},
			{In: []any{3.0, 2.0}, Out: map[string]any{"x": 2.0}},
		},
	}}
	if _, err := VerifyLamCorpus(cSqrt, probsSqrt, false, backendMode); err != nil {
		t.Fatalf("Finding #2 sqrt VJP at y=0 failed: %v", err)
	}

	// 3. Float literals outside IEEE f32/df64 range (`1e39`) are rejected at parse/typecheck time,
	// and `fmtF32Literal` emits `(INFINITY)` rather than `0.0f` for non-finite float32 values.
	if _, err := ast.ParseScalaLay("package rng\nkernel def k2(x: F32): F32 = x + 1e39f\n"); err == nil {
		t.Fatalf("Finding #3 expected Scala float literal range guard to reject 1e39f")
	}
	if _, err := ast.ParseScalaLayWithCompanion(
		"package rng\ndef k2Lam(x) = x + 1e39\n",
		"package rng\nkernel def k2(x: F32): F32 = k2Lam(x)\n",
	); err == nil {
		t.Fatalf("Finding #3 expected Scala .lam+.lay float literal range guard to reject 1e39")
	}
	if got := fmtF32Literal(float32(math.Inf(1))); got != "(INFINITY)" {
		t.Fatalf("Finding #3 expected fmtF32Literal(+Inf) == (INFINITY), got %q", got)
	}

	// 4. Compile-time i32 arithmetic wraps at int32 just like the VM.
	cI32Wrap, err := ast.ParseScalaLay(`
package i32wrap

kernel def k4(x: F32): I32 = {
  val a = 65536 * 65536
  a + 1
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cI32Wrap): %v", err)
	}
	probsI32 := []LamProblem{{
		ID:    "k4",
		Tests: []LamTestCase{{In: []any{0.0}, Out: map[string]any{"int": 1.0}}},
	}}
	if _, err := VerifyLamCorpus(cI32Wrap, probsI32, false, backendMode); err != nil {
		t.Fatalf("Finding #4 i32 compile-time wrap parity (.lay) failed: %v", err)
	}
	if _, err := VerifyLamCorpus(asSingleKernelScalaCorpus(cI32Wrap), probsI32, false, backendMode); err != nil {
		t.Fatalf("Finding #4 i32 compile-time wrap parity (single-kernel) failed: %v", err)
	}

	// 5. Self-recursive extension method is rejected by ValidateAndSortDAG even when another type implements the same selector.
	_, err = ast.ParseScalaLam(`
package cycfact

extension (x: Float) {
  def fact = if (x <= 1.0) 1.0 else (x - 1.0).fact * x
}

extension (n: Int) {
  def fact = 1
}

def runFact(x) = x.fact
`)
	if err == nil || !strings.Contains(err.Error(), "cyclic") {
		t.Fatalf("Finding #5 expected DAG cycle error for recursive Float.fact, got %v", err)
	}

	// 6. `@grad` zips two equal-length slices (`xs.slice(1, 0).zip(xs.slice(0, 1))`) — both fixed-size `.lay` `@grad`
	//    and symbolic `[N]` `.lam` `DifferentiateBody`.
	cSlices, err := ast.ParseScalaLay(`
package slicezip

@grad
kernel def adjDot(xs: Arr[F32, 3]): F32 =
  xs.slice(1, 0).zip(xs.slice(0, 1)).map { (p, q) => p * q }.foldLeft(0.0f) { (s, v) => s + v }
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cSlices): %v", err)
	}
	probsSlices := []LamProblem{{
		ID: "adjDot.vjp",
		Tests: []LamTestCase{{
			In:  []any{[]any{2.0, 3.0, 5.0}, 1.0},
			Out: map[string]any{"xs": []any{3.0, 7.0, 3.0}},
		}},
	}}
	if _, err := VerifyLamCorpus(cSlices, probsSlices, false, backendMode); err != nil {
		t.Fatalf("Finding #6 adjDot.vjp parity failed: %v", err)
	}
	cSymSlice, err := ast.ParseScalaLam(`
package slicezipsym

def adjDotSym(xs) =
  xs.slice(1, 0).zip(xs.slice(0, 1)).map { (p, q) => p * q }.foldLeft(0.0) { (s, v) => s + v }
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cSymSlice): %v", err)
	}
	mdSym := cSymSlice.ModuleMethodMap()["slicezipsym.adjDotSym"]
	grSym, err := DifferentiateBody(cSymSlice, mdSym.Body, mdSym.Params, GradOptions{
		InShapes: []Shape{SymbolicArrayShape("N", ScalarShape(KindFloat))},
	})
	if err != nil {
		t.Fatalf("Finding #6 DifferentiateBody symbolic [N] slice zip failed: %v", err)
	}
	in3, _ := ArrayVal([]Value{FloatVal(2.0), FloatVal(3.0), FloatVal(5.0)})
	gotSym := evalVMBodyFloats(t, cSymSlice, grSym.VJPBody, grSym.ParamNames, []Value{in3, FloatVal(1.0)})
	if len(gotSym) != 3 || gotSym[0] != 3.0 || gotSym[1] != 7.0 || gotSym[2] != 3.0 {
		t.Fatalf("Finding #6 symbolic [N] slice zip VJP got %v, want [3, 7, 3]", gotSym)
	}

	// 7. One mismatched fixture records failure on that problem without discarding other problems' results.
	cSuite, err := ast.ParseScalaLay(`
package suitemod

kernel def badOut[N](xs: Buf[F32, N]): Buf[F32, N] = xs
kernel def goodDouble(x: F32): F32 = x * 2.0f
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cSuite): %v", err)
	}
	probsSuite := []LamProblem{
		{ID: "badOut", Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0, 3.0}}, Out: []any{1.0, 2.0}}}},
		{ID: "goodDouble", Tests: []LamTestCase{{In: []any{4.5}, Out: 9.0}}},
	}
	suiteRes, suiteErr := VerifyLamCorpus(cSuite, probsSuite, false, backendMode)
	if suiteErr == nil || len(suiteRes) != 2 || suiteRes[0].Error == "" || suiteRes[1].Passed != 1 {
		t.Fatalf("Finding #7 expected per-problem failure + healthy problem PASS, got results=%+v err=%v", suiteRes, suiteErr)
	}
	dynRep, dynErr := ComputeDynamicCosts(cSuite, probsSuite)
	if dynErr == nil || dynRep == nil || len(dynRep.Entries) != 1 || dynRep.Entries[0].ProblemID != "goodDouble" {
		t.Fatalf("Finding #7 expected partial ComputeDynamicCosts report + error, got rep=%+v err=%v", dynRep, dynErr)
	}

	// 8. `BuildBenchmarkBinariesFromShapes` (`lam compile -dims`) overwrites stale `input.bin` in shared `-out`.
	if backendMode == "both" && HasMetalToolchain() { // builds C and Metal benchmark runners
		tmpBuild := t.TempDir()
		cSharedRaw, err := ast.ParseScalaLay(`
package sharedout

kernel def smallA[N](xs: Buf[F32, N]): Buf[F32, N] = xs
kernel def bigDivB[N](xs: Buf[F32, N]): Buf[F32, N] = xs.map { x => 1.0f / x }
`)
		if err != nil {
			t.Fatalf("ParseScalaLay(cShared): %v", err)
		}
		cShared := asSingleKernelScalaCorpus(cSharedRaw)
		in16, out16, err := SpecializeKernelDims(cShared, cShared.KernelMap()["smallA"], "N=16")
		if err != nil {
			t.Fatalf("SpecializeKernelDims(N=16): %v", err)
		}
		if _, _, err := BuildBenchmarkBinariesFromShapes(cShared, cShared.KernelMap()["smallA"], in16, out16, tmpBuild); err != nil {
			t.Fatalf("BuildBenchmarkBinariesFromShapes(smallA): %v", err)
		}
		in128, out128, err := SpecializeKernelDims(cShared, cShared.KernelMap()["bigDivB"], "N=128")
		if err != nil {
			t.Fatalf("SpecializeKernelDims(N=128): %v", err)
		}
		if _, _, err := BuildBenchmarkBinariesFromShapes(cShared, cShared.KernelMap()["bigDivB"], in128, out128, tmpBuild); err != nil {
			t.Fatalf("BuildBenchmarkBinariesFromShapes(bigDivB): %v", err)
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
	if HasCCompiler() {
		backendMode = "both"
	}

	// 1. Valid non-recursive composite delegation (`Segment.add` -> `Vec2.add` and two `+` shapes) loads without false DAG cycles.
	cNoCycle, err := ast.ParseScalaLayWithCompanion(`
package compdel

case class Vec2(x, y) {
  def add(o) = Vec2(o.x + x, o.y + y)
  def +(o) = Vec2(o.x + x, o.y + y)
}

case class Complex2(re, im) {
  def +(o) = Complex2(o.re + re, o.im + im)
}

case class Segment(a, b) {
  def add(o) = Segment(o.a.add(a), o.b.add(b))
}
`, `
package compdel

case class Segment(a: Vec2[F32], b: Vec2[F32])

kernel def segSum(s1: Segment, s2: Segment): F32 = {
  val s = s1.add(s2)
  (s.a + s.b).x
}
`)
	if err != nil {
		t.Fatalf("Finding #1 unexpected false DAG cycle: %v", err)
	}
	probsSeg := []LamProblem{{
		ID: "segSum",
		Tests: []LamTestCase{{
			In: []any{
				map[string]any{"a": map[string]any{"x": 1.0, "y": 2.0}, "b": map[string]any{"x": 3.0, "y": 4.0}},
				map[string]any{"a": map[string]any{"x": 5.0, "y": 6.0}, "b": map[string]any{"x": 7.0, "y": 8.0}},
			},
			Out: 16.0,
		}},
	}}
	if _, err := VerifyLamCorpus(cNoCycle, probsSeg, false, backendMode); err != nil {
		t.Fatalf("Finding #1 segSum parity failed: %v", err)
	}

	// 2. AD lifts outer data captured by a closure that is itself passed to an inner higher-order `.lam` method (`Arr.mapWith`).
	cNestedBlk, err := ast.ParseScalaLam(`
package nestedblkad

extension (arr: Arr) {
  def mapWith(f) = arr.map { x => f(x) }
}

def scaleMap(xs, k) =
  xs.mapWith { x => x * k }.foldLeft(0.0) { (s, v) => s + v }
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cNestedBlk): %v", err)
	}
	mdScaleMap := cNestedBlk.ModuleMethodMap()["nestedblkad.scaleMap"]
	grScaleMap, err := DifferentiateBody(cNestedBlk, mdScaleMap.Body, mdScaleMap.Params, GradOptions{
		InShapes: []Shape{SymbolicArrayShape("N", ScalarShape(KindFloat)), ScalarShape(KindFloat)},
	})
	if err != nil {
		t.Fatalf("Finding #2 DifferentiateBody(scaleMap): %v", err)
	}
	xsScale, _ := ArrayVal([]Value{FloatVal(2.0), FloatVal(3.0), FloatVal(5.0)})
	scaleVJPIn := []Value{xsScale, FloatVal(4.0), FloatVal(1.0)}
	gotScaleVJP := evalVMBodyFloats(t, cNestedBlk, grScaleMap.VJPBody, grScaleMap.ParamNames, scaleVJPIn)
	if len(gotScaleVJP) != 4 || gotScaleVJP[0] != 4.0 || gotScaleVJP[1] != 4.0 || gotScaleVJP[2] != 4.0 || gotScaleVJP[3] != 10.0 {
		t.Fatalf("Finding #2 VM nested captured closure VJP = %v, want [4, 4, 4, 10]", gotScaleVJP)
	}
	if backendMode == "both" {
		cScaleVJP, err := EvalCompiledCBody(cNestedBlk, grScaleMap.VJPBody, grScaleMap.ParamNames, scaleVJPIn)
		if err != nil {
			t.Fatalf("Finding #2 C nested captured closure VJP failed: %v", err)
		}
		var cFloats []float32
		FlattenValue(cScaleVJP, &cFloats)
		if len(cFloats) != 4 || cFloats[0] != 4.0 || cFloats[3] != 10.0 {
			t.Fatalf("Finding #2 C nested captured closure VJP = %v, want [4, 4, 4, 10]", cFloats)
		}
	}

	// 3. Cotangent accumulation on shapes mixing float fields with composite non-float fields (`(I32, I32)`, `Arr[I32, 2]`).
	cCell, err := ast.ParseScalaLay(`
package cellad

case class Cell(v: F32, idx: (I32, I32), tags: Arr[I32, 2])

@grad
kernel def useCellTwice(c: Cell): F32 =
  c.v * 2.0f + c.v * 3.0f
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cCell): %v", err)
	}
	probsCell := []LamProblem{{
		ID: "useCellTwice.vjp",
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
				"c": map[string]any{"v": 5.0},
			},
		}},
	}}
	if _, err := VerifyLamCorpus(cCell, probsCell, false, backendMode); err != nil {
		t.Fatalf("Finding #3 mixed float + composite non-float Cell.Cot sum failed: %v", err)
	}
	// Also exercise internal `DifferentiateBody` (`buildAddCotExpr`) directly on the full 3-slot `Cell` shape:
	cellSh := NominalShape("Cell", nil,
		[]string{"v", "idx", "tags"},
		[]Shape{
			ScalarShape(KindFloat),
			PairShape(ScalarShape(KindInt), ScalarShape(KindInt)),
			ArrayShape(2, ScalarShape(KindInt)),
		},
	)
	cCellLam, err := ast.ParseScalaLam(`
package celllam
case class Cell(v, idx, tags)
def useCellTwice(c) = c.v * 2.0 + c.v * 3.0
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cCellLam): %v", err)
	}
	mdCellLam := cCellLam.ModuleMethodMap()["celllam.useCellTwice"]
	grCellBody, err := DifferentiateBody(cCellLam, mdCellLam.Body, mdCellLam.Params, GradOptions{InShapes: []Shape{cellSh}})
	if err != nil {
		t.Fatalf("Finding #3 DifferentiateBody(Cell): %v", err)
	}
	idxPair, _ := PairVal(IntVal(1), IntVal(2))
	tagsArr, _ := ArrayVal([]Value{IntVal(7), IntVal(8)})
	cellVal, _ := ShapeVal(cellSh, []Value{FloatVal(4.0), idxPair, tagsArr})
	gotCellFloats := evalVMBodyFloats(t, cCellLam, grCellBody.VJPBody, grCellBody.ParamNames, []Value{cellVal, FloatVal(1.0)})
	if len(gotCellFloats) < 1 || gotCellFloats[0] != 5.0 {
		t.Fatalf("Finding #3 DifferentiateBody Cell v cotangent = %v, want 5.0", gotCellFloats)
	}

	// 4. Runtime `shift3d` `dims` mismatch or 0 dimension fails cleanly on compiled C just like the VM.
	cDynShift, err := ast.ParseScalaLay(`
package dynshift

kernel def dynShift[N](grid: Buf[F32, N], dims: (I32, I32, I32)): Buf[F32, N] =
  grid.shift3d(dims, (1, 0, 0), Halo.Periodic).toBuf
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cDynShift): %v", err)
	}
	planDynShift, err := LowerLayKernel(cDynShift, cDynShift.KernelMap()["dynShift"])
	if err != nil {
		t.Fatalf("LowerLayKernel(dynShift): %v", err)
	}
	grid8 := make([]Value, 8)
	for i := range grid8 {
		grid8[i] = FloatVal(float32(i + 1))
	}
	gridVal, _ := ArrayVal(grid8)
	badDims1, _ := PairVal(IntVal(8), mustPair(IntVal(8), IntVal(8)))
	badDims0, _ := PairVal(IntVal(0), mustPair(IntVal(2), IntVal(4)))
	for _, bd := range []Value{badDims1, badDims0} {
		if _, err := NewVM(cDynShift).EvalKernel(cDynShift.KernelMap()["dynShift"], []Value{gridVal, bd}); err == nil {
			t.Fatalf("Finding #4 expected VM error on invalid runtime shift3d dims")
		}
		if backendMode == "both" {
			cBatch, cBatchErr := EvalCompiledLayBatchWithDims(planDynShift, nil, [][]Value{{gridVal, bd}}, TargetC)
			if cBatchErr != nil {
				t.Fatalf("Finding #4 EvalCompiledLayBatchWithDims compile error: %v", cBatchErr)
			}
			if len(cBatch) != 1 || cBatch[0].Err == nil {
				t.Fatalf("Finding #4 expected compiled C error on invalid runtime shift3d dims, got %+v", cBatch)
			}
		}
	}

	// 5. Huge `.slice(s, d)` bounds (`1073741824 + 1073741824`) return clean error instead of Go panic.
	cHugeSlice, err := ast.ParseScalaLam(`
package hugeslice

def hugeSlice(xs, s, d) = xs.slice(s, d).size
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cHugeSlice): %v", err)
	}
	_, err = NewVM(cHugeSlice).EvalMethod(cHugeSlice.ModuleMethodMap()["hugeslice.hugeSlice"], []Value{gridVal, IntVal(1073741824), IntVal(1073741824)})
	if err == nil || !strings.Contains(err.Error(), "invalid bounds") {
		t.Fatalf("Finding #5 expected clean invalid bounds error without panic, got %v", err)
	}

	// 6 & 7. Large `.scan` uses heap on C / clear cap error on Metal, and 16-stage array chain avoids exponential blowup.
	cBigScanRaw, err := ast.ParseScalaLay(`
package bigscanmod

kernel def bigScan(xs: Arr[F32, 8]): Arr[F32, 8] =
  xs.scan(0.0f) { (a, x) => a + x }
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cBigScan): %v", err)
	}
	cBigScan := asSingleKernelScalaCorpus(cBigScanRaw)
	sh4M := ArrayShape(4000000, ScalarShape(KindFloat))
	ckScan, err := CompileKernel(cBigScan, cBigScan.KernelMap()["bigScan"], []Shape{sh4M}, sh4M, TargetC)
	if err != nil || !strings.Contains(ckScan.Source, "calloc(") {
		t.Fatalf("Finding #6 expected TargetC to heap-allocate 4M scan buffer via calloc, err=%v", err)
	}
	if _, err := CompileKernel(cBigScan, cBigScan.KernelMap()["bigScan"], []Shape{sh4M}, sh4M, TargetMetal); err == nil || !strings.Contains(err.Error(), "exceeds Metal per-thread memory limit") {
		t.Fatalf("Finding #6 expected TargetMetal to reject 4M local scan buffer cleanly, got %v", err)
	}

	var chainLines []string
	chainLines = append(chainLines, "package chainmod")
	chainLines = append(chainLines, "kernel def chain16(x0: Arr[F32, 8]): Arr[F32, 8] = {")
	for i := 1; i <= 16; i++ {
		prev := "x" + itoaTest(i-1)
		cur := "x" + itoaTest(i)
		chainLines = append(chainLines, "  val "+cur+" = "+prev+".zip("+prev+".rotate(1)).map { (a, b) => a + b }")
	}
	chainLines = append(chainLines, "  x16")
	chainLines = append(chainLines, "}")
	cChain16Raw, err := ast.ParseScalaLay(strings.Join(chainLines, "\n"))
	if err != nil {
		t.Fatalf("ParseScalaLay(cChain16): %v", err)
	}
	cChain16 := asSingleKernelScalaCorpus(cChain16Raw)
	sh1k := ArrayShape(1024, ScalarShape(KindFloat))
	for _, tgt := range []Target{TargetC, TargetMetal} {
		ck, err := CompileKernel(cChain16, cChain16.KernelMap()["chain16"], []Shape{sh1k}, sh1k, tgt)
		if err != nil {
			t.Fatalf("Finding #7 CompileKernel(%v, N=1024) failed on 16-stage chain: %v", tgt, err)
		}
		if strings.Count(ck.Source, "\n") > 500 {
			t.Fatalf("Finding #7 expected linear O(16) code size, got %d lines", strings.Count(ck.Source, "\n"))
		}
	}
	sh16k := ArrayShape(16384, ScalarShape(KindFloat))
	ck16k, err := CompileKernel(cChain16, cChain16.KernelMap()["chain16"], []Shape{sh16k}, sh16k, TargetC)
	if err != nil || strings.Count(ck16k.Source, "\n") > 500 {
		t.Fatalf("Finding #7 TargetC N=16384 16-stage chain failed or blew up: err=%v", err)
	}

	// 8. In-memory `@grad` automatically re-synthesizes `Grad`/`Tape`/`fwd`/`bwd`/`vjp` with zero stale sidecars
	//    when a companion `case class` adds a 3rd field (`x, y` -> `x, y, z`), and `@synthesized` dumps are paste-safe.
	tmpDir := t.TempDir()
	fooLamPath := filepath.Join(tmpDir, "foo_mod.lam")
	fooLayPath := filepath.Join(tmpDir, "foo_mod.lay")
	if err := os.WriteFile(fooLamPath, []byte(`package foomod

case class Foo(x, y) {
  def normSq = x * x + y * y
}
`), 0644); err != nil {
		t.Fatalf("WriteFile(foo_mod.lam v1): %v", err)
	}
	if err := os.WriteFile(fooLayPath, []byte(`package foomod

@grad
kernel def evalNorm(f: Foo[F32]): F32 = f.normSq
`), 0644); err != nil {
		t.Fatalf("WriteFile(foo_mod.lay): %v", err)
	}
	cFooV1, err := ast.LoadCorpusFile(fooLayPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile(foo v1): %v", err)
	}
	if len(cFooV1.ShapeMap()["Foo"].Slots) != 2 {
		t.Fatalf("expected 2 Foo slots in v1, got %+v", cFooV1.ShapeMap()["Foo"].Slots)
	}
	// Mutate `Foo` to 3 fields `(x, y, z)` and reload — in-memory `@grad` updates `Foo` and `evalNorm.vjp` automatically:
	if err := os.WriteFile(fooLamPath, []byte(`package foomod

case class Foo(x, y, z) {
  def normSq = x * x + y * y + z * z
}
`), 0644); err != nil {
		t.Fatalf("WriteFile(foo_mod.lam v2): %v", err)
	}
	cFooV2, err := ast.LoadCorpusFile(fooLayPath)
	if err != nil {
		t.Fatalf("Finding #8 LoadCorpusFile(foo v2) failed: %v", err)
	}
	if len(cFooV2.ShapeMap()["Foo"].Slots) != 3 {
		t.Fatalf("Finding #8 expected 3 Foo slots in v2, got %+v", cFooV2.ShapeMap()["Foo"].Slots)
	}
	if _, err := VerifyLamCorpus(cFooV2, []LamProblem{{
		ID: "evalNorm.vjp",
		Tests: []LamTestCase{{
			In:  []any{map[string]any{"x": 2.0, "y": 3.0, "z": 5.0}, 1.0},
			Out: map[string]any{"f": map[string]any{"x": 4.0, "y": 6.0, "z": 10.0}},
		}},
	}}, false, backendMode); err != nil {
		t.Fatalf("Finding #8 VerifyLamCorpus(evalNorm.vjp 3-field Foo): %v", err)
	}
	fooDump, err := FormatScalaSynthesizedGrad(cFooV2)
	if err != nil {
		t.Fatalf("Finding #8 FormatScalaSynthesizedGrad: %v", err)
	}
	if _, err := ast.ParseScalaLay(fooDump); err == nil || !strings.Contains(err.Error(), "@synthesized") {
		t.Fatalf("Finding #8 expected ParseScalaLay to reject @synthesized dump, got %v", err)
	}

	// 10. `if/else` rejects mixed Int/Float leaves inside tuples on `.lay` Pass 1, VM, and compiled C.
	if _, err := ast.ParseScalaLay(`
package mixtup
kernel def badTupleBranch(c: Bool): (F32, F32) =
  if (c) (1, 2.0f) else (1.0f, 2.0f)
`); err == nil {
		t.Fatalf("Finding #10 expected ParseScalaLay to reject (I32, F32) vs (F32, F32) branch")
	}
	cMixTupleLam, err := ast.ParseScalaLam(`
package mixtup
def badTupleBranch(c) = if (c) (1, 2.0) else (1.0, 2.0)
`)
	if err != nil {
		t.Fatalf("ParseScalaLam(cMixTupleLam): %v", err)
	}
	mdMixTuple := cMixTupleLam.ModuleMethodMap()["mixtup.badTupleBranch"]
	if _, err := NewVM(cMixTupleLam).EvalMethod(mdMixTuple, []Value{BoolVal(true)}); err == nil {
		t.Fatalf("Finding #10 expected VM to reject (I32, Float) vs (Float, Float) branch")
	}
	if _, err := CompileMethod(cMixTupleLam, mdMixTuple, []Shape{ScalarShape(KindBool)}, TargetC); err == nil {
		t.Fatalf("Finding #10 expected CompileMethod(TargetC) to reject (I32, Float) vs (Float, Float) branch")
	}

	// 11. `"out": []` W_dyn-only placeholder fixtures pass `VerifyLamCorpus` without comparing against dummy 0.0.
	cProbeOut, err := ast.ParseScalaLay(`
package probeout

kernel def arrProbe[N](xs: Buf[F32, N]): Buf[F32, N] = xs.map { x => x + 5.0f }
kernel def scalProbe(x: F32): F32 = x + 5.0f
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(cProbeOut): %v", err)
	}
	probsProbeOut := []LamProblem{
		{ID: "arrProbe", Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0}}, Out: []any{}}}},
		{ID: "scalProbe", Tests: []LamTestCase{{In: []any{3.0}, Out: []any{}}}},
	}
	if _, err := VerifyLamCorpus(cProbeOut, probsProbeOut, false, backendMode); err != nil {
		t.Fatalf("Finding #11 expected placeholder out:[] fixtures (.lay) to pass VerifyLamCorpus, got %v", err)
	}
	if _, err := VerifyLamCorpus(asSingleKernelScalaCorpus(cProbeOut), probsProbeOut, false, backendMode); err != nil {
		t.Fatalf("Finding #11 expected placeholder out:[] fixtures (single-kernel) to pass VerifyLamCorpus, got %v", err)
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
