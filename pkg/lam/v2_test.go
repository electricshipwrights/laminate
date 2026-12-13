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

func TestAllSevenSigilsVMCompilerMetalAndAD(t *testing.T) {
	InitLamPrimitives()

	src := `
: ~^ [ ^ ] \ ~ ;
: ~_ ~ _ ;
: ._ . _ ;
: .~_ . ~ _ ;
: .. . . ;
: 1_2.3 . ~ , ;

: poly_term
  1_2.3 . [ ^ exp ~ sin * ] \
  ^ 0.4 > ~ ^ sqrt 2.5 * ~ ^ * 1.5 + select
  / ;

@pure_route
  1_2.3 ^ [ ._ ] \ .~_ , ;

@mapped_eval
  [ + ] ' map
  [ [ poly_term ] map ] \
  [ * ] zip
  0.0 [ + ] reduce ;
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus failed: %v", err)
	}

	probs := []LamProblem{
		{
			ID: "pure_route",
			Tests: []LamTestCase{
				{
					In:  []any{map[string]any{"pair": []any{3.0, 7.0}}},
					Out: map[string]any{"pair": []any{7.0, 3.0}},
				},
			},
		},
		{
			ID: "mapped_eval",
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{
							map[string]any{"pair": []any{0.6, 0.8}},
							map[string]any{"pair": []any{0.2, -0.3}},
						},
						[]any{1.5, 2.0},
						0.5,
					},
					Out: 0.0,
				},
			},
		},
	}

	in0, _ := ParseJSONValue(probs[1].Tests[0].In[0])
	in1, _ := ParseJSONValue(probs[1].Tests[0].In[1])
	in2, _ := ParseJSONValue(probs[1].Tests[0].In[2])
	vm := NewVM(c)
	vm.Stack = []Value{in0, in1, in2}
	if err := vm.EvalNodes(c.SolutionMap()["mapped_eval"].Body); err != nil {
		t.Fatalf("VM @mapped_eval failed: %v", err)
	}
	probs[1].Tests[0].Out = float64(vm.Stack[0].F32)

	if _, err := VerifyLamCorpus(c, probs, true, "vm"); err != nil {
		t.Fatalf("VerifyLamCorpus(vm) failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(c, probs, true, "both"); err != nil {
			t.Fatalf("VerifyLamCorpus(both) failed: %v", err)
		}
	}

	pairSh := PairShape(ScalarShape(KindFloat), ScalarShape(KindFloat))
	mkPure, err := CompileEntry(c, c.SolutionMap()["pure_route"].Body, []Shape{pairSh}, TargetMetal)
	if err != nil {
		t.Fatalf("CompileEntry(@pure_route, TargetMetal) failed: %v", err)
	}
	if strings.Contains(mkPure.Source, "const float v_") || strings.Contains(mkPure.Source, "const int v_") {
		t.Fatalf("expected 0 SSA temporaries for @pure_route, got:\n%s", mkPure.Source)
	}

	gr, err := DifferentiateSeq(c, c.DictMap()["poly_term"].Body, GradOptions{
		InShapes: []Shape{pairSh},
	})
	if err != nil {
		t.Fatalf("DifferentiateSeq(poly_term) failed: %v", err)
	}
	cWithVJP := c.Clone()
	cWithVJP.Dict = append(cWithVJP.Dict, ast.WordDef{Name: "poly_term_vjp", Body: gr.VJPBody})
	if err := cWithVJP.ValidateAndSortDAG(); err != nil {
		t.Fatalf("generated VJP failed ValidateAndSortDAG: %v\nVJP: %s", err, ast.FormatSeq(gr.VJPBody))
	}
	if _, err := CompileEntry(cWithVJP, gr.VJPBody, []Shape{pairSh, ScalarShape(KindFloat)}, TargetMetal); err != nil {
		t.Fatalf("Metal compile of poly_term_vjp failed: %v", err)
	}

	for _, pt := range [][2]float32{{0.65, 0.9}, {0.2, 0.75}} {
		pv, _ := PairVal(FloatVal(pt[0]), FloatVal(pt[1]))
		var got []float32
		if HasCCompiler() {
			cGradVal, err := EvalCompiledC(cWithVJP, gr.VJPBody, []Value{pv, FloatVal(1.0)})
			if err != nil {
				t.Fatalf("EvalCompiledC poly_term_vjp failed: %v", err)
			}
			FlattenValue(cGradVal, &got)
		} else {
			got = evalVMFloats(t, cWithVJP, gr.VJPBody, []Value{pv, FloatVal(1.0)})
		}
		eps := float32(1e-3)
		for d := 0; d < 2; d++ {
			pp, pm := pt, pt
			pp[d] += eps
			pm[d] -= eps
			vp, _ := PairVal(FloatVal(pp[0]), FloatVal(pp[1]))
			vmv, _ := PairVal(FloatVal(pm[0]), FloatVal(pm[1]))
			fp := evalVMFloats(t, c, c.DictMap()["poly_term"].Body, []Value{vp})[0]
			fm := evalVMFloats(t, c, c.DictMap()["poly_term"].Body, []Value{vmv})[0]
			fd := float64(fp-fm) / (2.0 * float64(eps))
			if math.Abs(float64(got[d])-fd) > 2e-3 {
				t.Fatalf("poly_term_vjp pt=%v dim=%d: AD=%v vs FD=%v", pt, d, got[d], fd)
			}
		}
	}
}

func TestBidirectionalNamingAndLexerGuards(t *testing.T) {
	InitLamPrimitives()

	// 1. Ambiguous leading-dot tokens (.3, .25) rejected at parse time in bodies and word names.
	for _, badSrc := range []string{
		`@e1 .3 1.0 + ;`,
		`@e1 2.0 .25 * ;`,
		`: .3 . . ; @e1 1.0 ;`,
	} {
		_, err := ast.ParseCorpus(badSrc)
		if err == nil || !strings.Contains(err.Error(), "ambiguous leading-dot token") {
			t.Fatalf("expected ambiguous leading-dot token error for %q, got: %v", badSrc, err)
		}
	}

	// 2. Sigil+digit word name CANNOT contain compute ops, literals, or `i` (compute word must contain >=1 ASCII letter).
	for _, badSigilCompute := range []string{
		`: ^2 ^ * ; @e1 3.0 ^2 ;`,
		`: ~1 0.0 ~ ; @e1 1.0 ~1 _ ;`,
		`: '1 [ ^ ] i ; @e1 1.0 '1 _ ;`,
		`: ++ 1 + ; @e1 2 ++ ;`,
	} {
		_, err := ast.ParseCorpus(badSigilCompute)
		if err == nil || !strings.Contains(err.Error(), "must contain at least one ASCII letter") {
			t.Fatalf("expected letter-in-compute-word rejection for %q, got: %v", badSigilCompute, err)
		}
	}

	// 3. Letter-named pure-plumbing word (`: over [ ^ ] \ ~ ;`) rejected automatically by ParseCorpus.
	if _, err := ast.ParseCorpus(`: over [ ^ ] \ ~ ; @e1 1.0 2.0 over + + ;`); err == nil || !strings.Contains(err.Error(), "pure-plumbing word \"over\"") {
		t.Fatalf("expected rejection for letter-named plumbing word, got: %v", err)
	}

	// 4. Removed legacy v1 routing words (`dup`, `drop`, `swap`, `dip`, `pair`, `unpair`, `curry`) rejected with clear sigil hint.
	for _, leg := range []string{"dup", "drop", "swap", "dip", "pair", "unpair", "curry"} {
		_, err := ast.ParseCorpus("@e1 1.0 2.0 " + leg + " ;")
		if err == nil || !strings.Contains(err.Error(), "legacy routing word") {
			t.Fatalf("expected legacy-word rejection for %q, got: %v", leg, err)
		}
	}
}

func TestTwoTierStaticLedgerDynamicOpCostsAndCLI(t *testing.T) {
	InitLamPrimitives()

	src := `
: ~^ [ ^ ] \ ~ ;
: fma * + ;
@e1 ~^ / 2.0 fma ;
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	led := c.ComputeLedger()
	if led.ComputeUnits != 200 || led.PlumbingUnits != 9 || led.StaticUnits != 209 {
		t.Fatalf("unexpected ledger units: comp=%d (want 200), plumb=%d (want 9), static=%d (want 209)",
			led.ComputeUnits, led.PlumbingUnits, led.StaticUnits)
	}

	cClone, err := ast.ParseCorpus(`@e1 [ 2.0 * ] ^ [ i ] \ i ;`)
	if err != nil {
		t.Fatalf("ParseCorpus clone: %v", err)
	}
	ledClone := cClone.ComputeLedger()
	if ledClone.ComputeUnits != 100 || ledClone.PlumbingUnits != 6 {
		t.Fatalf("unexpected i-cloning ledger: comp=%d (want 100), plumb=%d (want 6)",
			ledClone.ComputeUnits, ledClone.PlumbingUnits)
	}

	unhoisted, err := ast.ParseCorpus(`@rad ~ [ ~ [ [ sin ] \ + ] ' map 0.0 [ + ] reduce ] ' map ;`)
	if err != nil {
		t.Fatalf("parse unhoisted: %v", err)
	}
	hoisted, err := ast.ParseCorpus(`@rad [ [ sin ] map ] \ ~ [ ~ [ + ] ' map 0.0 [ + ] reduce ] ' map ;`)
	if err != nil {
		t.Fatalf("parse hoisted: %v", err)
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
	if math.Abs(dUnhoist.WDynTotal-18.0) > 1e-9 || math.Abs(dHoist.WDynTotal-8.0) > 1e-9 {
		t.Fatalf("unexpected hoisting W_dyn: unhoisted=%.2f (want 18.00), hoisted=%.2f (want 8.00)",
			dUnhoist.WDynTotal, dHoist.WDynTotal)
	}

	// Verify CLI subcommands (`primitives`, `check`, `stats -problems`, `grad -write`, `pipeline`) on `examples/`.
	tmpDir := t.TempDir()
	binPath := filepath.Join(tmpDir, "lam_bin")
	buildCmd := exec.Command("go", "build", "-buildvcs=false", "-o", binPath, "../../cmd/lam")
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("go build cmd/lam failed: %v\n%s", err, string(out))
	}
	if out, err := exec.Command(binPath, "primitives").CombinedOutput(); err != nil || !strings.Contains(string(out), "35 total") {
		t.Fatalf("lam primitives failed: %v\n%s", err, string(out))
	}
	tmpCorpus := filepath.Join(tmpDir, "geometry_copy.lam")
	geomSrc, err := os.ReadFile("../../examples/geometry/geometry.lam")
	if err != nil {
		t.Fatalf("read geometry.lam: %v", err)
	}
	commentBanner := "# Custom header comment that MUST survive lam grad -write\n"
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
	for _, wantSub := range []string{"L_compute:", "L_plumbing:", "L_static:", "W_dyn_total:", "Combined Score:", "[plumb]", "[comp]"} {
		if !strings.Contains(string(statsOut), wantSub) {
			t.Fatalf("stats output missing %q:\n%s", wantSub, string(statsOut))
		}
	}
	if out, err := exec.Command(binPath, "grad", "-corpus", tmpCorpus, "-word", "bessel_j1_ratio", "-in", "f32; f32", "-write").CombinedOutput(); err != nil {
		t.Fatalf("lam grad -write failed: %v\n%s", err, string(out))
	}
	afterWriteBytes, err := os.ReadFile(tmpCorpus)
	if err != nil {
		t.Fatalf("read geometry_copy.lam after grad -write: %v", err)
	}
	afterWrite := string(afterWriteBytes)
	if !strings.HasPrefix(afterWrite, withComment) {
		t.Fatalf("lam grad -write overwrote existing corpus comments or reordered existing definitions")
	}
	if !strings.Contains(afterWrite, ": bessel_j1_ratio_vjp ") {
		t.Fatalf("lam grad -write did not append : bessel_j1_ratio_vjp")
	}
	// Duplicate grad -write on the same target word name should error cleanly rather than clobbering.
	if out, err := exec.Command(binPath, "grad", "-corpus", tmpCorpus, "-word", "bessel_j1_ratio", "-in", "f32; f32", "-write").CombinedOutput(); err == nil || !strings.Contains(string(out), "already exists") {
		t.Fatalf("expected duplicate word error on repeated lam grad -write, got err=%v out=%s", err, string(out))
	}
	if out, err := exec.Command(binPath, "check", "-all", "-corpus", tmpCorpus, "-problems", geomProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check after grad -write failed: %v\n%s", err, string(out))
	}
	heatCorpus := "../../examples/stencil3d/heat3d.lam"
	heatProbs := "../../examples/stencil3d/problems.json"
	if out, err := exec.Command(binPath, "check", "-all", "-corpus", heatCorpus, "-problems", heatProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check heat3d.lam failed: %v\n%s", err, string(out))
	}

	// Verify CLI `import "..." ;` resolution, dead-word tree-shaking, and `lam grad -write` preservation.
	modStdDir := filepath.Join(tmpDir, "stdlib")
	modAppDir := filepath.Join(tmpDir, "mod_app")
	if err := os.MkdirAll(modStdDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(modAppDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modStdDir, "math.lam"), []byte(`
: ~^ [ ^ ] \ ~ ;
: sq ^ * ;
: lerp [ ~^ - ] \ * + ;
: unused_heavy sin cos exp / ;
`), 0644); err != nil {
		t.Fatal(err)
	}
	modAppPath := filepath.Join(modAppDir, "app.lam")
	modAppProbs := filepath.Join(modAppDir, "problems.json")
	if err := os.WriteFile(modAppPath, []byte(`# App using stdlib
import "../stdlib/math.lam" ;
: quad_blend [ sq ] \ lerp ;
@p_blend quad_blend ;
`), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(modAppProbs, []byte(`[{"id":"p_blend","tests":[{"in":[2.0,10.0,0.25],"out":26.5}]}]`), 0644); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(binPath, "check", "-all", "-corpus", modAppPath, "-problems", modAppProbs).CombinedOutput(); err != nil {
		t.Fatalf("lam check on imported corpus failed: %v\n%s", err, string(out))
	}
	modStats, err := exec.Command(binPath, "stats", "-corpus", modAppPath, "-problems", modAppProbs).CombinedOutput()
	if err != nil {
		t.Fatalf("lam stats on imported corpus failed: %v\n%s", err, string(modStats))
	}
	if strings.Contains(string(modStats), "unused_heavy") || !strings.Contains(string(modStats), "Imports:") {
		t.Fatalf("expected unused_heavy to be tree-shaken and Imports header shown in stats:\n%s", string(modStats))
	}
	if out, err := exec.Command(binPath, "grad", "-corpus", modAppPath, "-word", "quad_blend", "-in", "f32; f32; f32", "-write").CombinedOutput(); err != nil {
		t.Fatalf("lam grad -write on imported corpus failed: %v\n%s", err, string(out))
	}
	modAppAfter, err := os.ReadFile(modAppPath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(modAppAfter), `import "../stdlib/math.lam" ;`) || !strings.Contains(string(modAppAfter), ": quad_blend_vjp ") {
		t.Fatalf("unexpected app.lam after grad -write:\n%s", string(modAppAfter))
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
: sq ^ * ;
@m_vec [ sq 1.0 + sqrt ] map ;
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cValid): %v", err)
	}
	probs := []LamProblem{
		{
			ID: "m_vec",
			Tests: []LamTestCase{
				{In: []any{[]any{0.0, 3.0, 4.0}}, Out: []any{1.0, math.Sqrt(10.0), math.Sqrt(17.0)}},
			},
		},
	}
	if _, err := VerifyLamCorpus(cValid, probs, false, "all"); err != nil {
		t.Fatalf("VerifyLamCorpus(-backend all) failed: %v", err)
	}

	// Verify documented non-trapping Metal GPU semantics:
	// out-of-bounds `at` clamps to [0, len-1], integer `/` and `%` by zero return 0, and `sqrt(x < 0)` clamps to 0.
	cEdge, err := ast.ParseCorpus(`
@m_clamp_at ^ -3 at ~ 99 at , ;
@m_idiv_zero 0 / ;
@m_imod_zero 0 % ;
@m_sqrt_neg sqrt ;
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cEdge): %v", err)
	}
	solMap := cEdge.SolutionMap()
	arr, _ := ArrayVal([]Value{FloatVal(10), FloatVal(20), FloatVal(30)})
	gotAt, err := EvalCompiledMetal(cEdge, solMap["m_clamp_at"].Body, []Value{arr})
	if err != nil {
		t.Fatalf("EvalCompiledMetal(@m_clamp_at): %v", err)
	}
	wantAt, _ := PairVal(FloatVal(10), FloatVal(30))
	if !ValuesApproxEqual(gotAt, wantAt, 1e-6, 1e-6) {
		t.Fatalf("Metal clamped at mismatch: got %s, want %s", gotAt.String(), wantAt.String())
	}

	gotDiv0, err := EvalCompiledMetal(cEdge, solMap["m_idiv_zero"].Body, []Value{IntVal(42)})
	if err != nil {
		t.Fatalf("EvalCompiledMetal(@m_idiv_zero): %v", err)
	}
	if gotDiv0.Kind != KindInt || gotDiv0.I32 != 0 {
		t.Fatalf("Metal int div-by-zero mismatch: got %s, want 0", gotDiv0.String())
	}

	gotMod0, err := EvalCompiledMetal(cEdge, solMap["m_imod_zero"].Body, []Value{IntVal(42)})
	if err != nil {
		t.Fatalf("EvalCompiledMetal(@m_imod_zero): %v", err)
	}
	if gotMod0.Kind != KindInt || gotMod0.I32 != 0 {
		t.Fatalf("Metal int mod-by-zero mismatch: got %s, want 0", gotMod0.String())
	}

	gotSqrtNeg, err := EvalCompiledMetal(cEdge, solMap["m_sqrt_neg"].Body, []Value{FloatVal(-4.0)})
	if err != nil {
		t.Fatalf("EvalCompiledMetal(@m_sqrt_neg): %v", err)
	}
	if !ValuesApproxEqual(gotSqrtNeg, FloatVal(0.0), 1e-6, 1e-6) {
		t.Fatalf("Metal negative sqrt clamp mismatch: got %s, want 0", gotSqrtNeg.String())
	}
}
