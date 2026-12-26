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

func totalFwdTapeWords8x8(plan *LayKernelPlan, primalOutCount int) int {
	if len(plan.Outputs) <= primalOutCount {
		return 0
	}
	words := 0
	for _, out := range plan.Outputs[primalOutCount:] {
		if !out.IsBuf {
			words += FlatCount(out.HostShape)
			continue
		}
		elWords := FlatCount(out.ElemShape)
		mult := 1
		if out.Dim.Concrete > 0 {
			mult = out.Dim.Concrete
		} else {
			for _, a := range out.Dim.Atoms {
				if a != "" {
					mult *= 8 // evaluate on M=8, N=8 grid
				}
			}
		}
		words += mult * elWords
	}
	return words
}

// 1. `@grad(remat)`: parser/typechecker diagnostics, k=0/1/>=2 Tape layouts, `@synthesized` `lam grad` output,
// asymmetric `if (far) dipole else heavyNear` transitive DRAM Tape shrinkage (`tabulate2d`, `View.map`, `reduce2d`),
// G4 central-FD in F32 & F64 across vm/c/c-emu/metal, and Swift 6 live GPU execution.
func TestGradRematDiagnosticsTapeShrinkageBackendsAndSwift(t *testing.T) {
	InitLamPrimitives()

	// 1a. Parser & Typechecker negative diagnostics:
	badCases := []struct {
		name    string
		laySrc  string
		wantSub string
	}{
		{
			name:    "empty parens",
			laySrc:  "package p\n@grad()\ndef f(x: F32): F32 = x\n",
			wantSub: "'@grad(...)' requires a mode argument",
		},
		{
			name:    "unknown mode",
			laySrc:  "package p\n@grad(checkpoint)\ndef f(x: F32): F32 = x\n",
			wantSub: "unknown '@grad' mode \"checkpoint\"",
		},
		{
			name:    "extra argument",
			laySrc:  "package p\n@grad(remat, fast)\ndef f(x: F32): F32 = x\n",
			wantSub: "'@grad(remat)' takes no additional arguments",
		},
		{
			name:    "duplicate grad annot",
			laySrc:  "package p\n@grad\n@grad(remat)\ndef f(x: F32): F32 = x\n",
			wantSub: "duplicate '@grad' annotation",
		},
		{
			name: "combined with custom grad block",
			laySrc: `package p
@grad(remat)
def f(x: F32): F32 = x * x
grad f {
  opaque type Tape = F32
  def fwd(x: F32): (F32, Tape) = (x * x, x)
  def bwd(tape: Tape, dOut: F32): Grad = Grad(2.0f * tape * dOut)
}
`,
			wantSub: "cannot combine '@grad(remat)' on 'f' with a manual 'grad f' override block",
		},
		{
			name:    "symbolic dim stage function",
			laySrc:  "package p\n@grad(remat)\nkernel def f[N](xs: Buf[F32, N]): F32 = xs.sum\n",
			wantSub: "'@grad(remat)' on 'f' is only supported on value-type functions",
		},
		{
			name:    "fixed-size Buf parameter",
			laySrc:  "package p\n@grad(remat)\ndef f(xs: Buf[F32, 4]): F32 = xs.sum\n",
			wantSub: "requires value-type parameters",
		},
		{
			name:    "value signature launching hidden stage",
			laySrc:  "package p\n@grad(remat)\ndef f(x: F32): F32 = (0 until 4).map { _ => x }.toBuf.sum\n",
			wantSub: "only supported on per-thread value functions",
		},
	}
	for _, tc := range badCases {
		_, err := ast.ParseScalaLayWithCompanion("", tc.laySrc)
		if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
			t.Fatalf("case %q: expected error containing %q, got: %v", tc.name, tc.wantSub, err)
		}
	}

	// 1b. Arities k=0, k=1, k>=2 + `@synthesized` `lam grad` inspection dump:
	arityLay := `package remat.arity

@grad(remat)
def constVal(): F64 = {
  val a = 1.5
  (a * a).sin + a.exp
}

@grad(remat)
def unaryHeavy(x: F64): F64 = {
  val s = (x * 1.3 + 0.2).sin
  val c = (x * 0.7 - 0.1).cos
  (s * c).exp / (x * x + 1.0).sqrt
}

@grad(remat)
kernel def unaryKernel(x: F64): F64 = unaryHeavy(x)
`
	cArity, err := ast.ParseScalaLayWithCompanion("", arityLay)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(arityLay): %v", err)
	}
	dump, err := FormatScalaSynthesizedGrad(cArity)
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(arityLay): %v", err)
	}
	for _, want := range []string{
		"@synthesized\ngrad constVal {\n  opaque type Tape = Unit",
		"@synthesized\ngrad unaryHeavy {\n  opaque type Tape = F64",
		"@synthesized\ngrad unaryKernel {\n  opaque type Tape = F64",
	} {
		if !strings.Contains(dump, want) {
			t.Fatalf("lam grad dump missing %q:\n%s", want, dump)
		}
	}
	if _, err := ast.ParseScalaLayWithCompanion("", dump); err == nil {
		t.Fatalf("expected @synthesized dump to be rejected when pasted into source")
	}

	// 1c. Asymmetric `if (far) dipole else heavyNear` kernel: Tape shrinkage + F32 & F64 G4 Central-FD + Swift!
	panelLam := `package hydro.rankine

import stdlib.math.*
import stdlib.vec3.*

def panelInfluenceCore(pt, center, normal, area, diag, active) = {
  if (!active) {
    (0.0, 0.0)
  } else {
    val diff = pt - center
    val r2 = diff.normSq + 0.04
    val far = r2 > 2.25 * diag.sq
    if (far) {
      val invR = 1.0 / r2.sqrt
      val invR3 = invR * invR * invR
      (area * invR, area * diff.dot(normal) * invR3)
    } else {
      // Heavy near-field 9-point quadrature with transcendentals & divisions:
      (0 until 9).foldLeft((0.0, 0.0)) { (acc, q) =>
        val (sAcc, dAcc) = acc
        val u = (q / 3 - 1) * 0.25 * diag
        val v = (q % 3 - 1) * 0.25 * diag
        val shift = Vec3(u, v, 0.1 * u * v)
        val dq = pt - (center + shift)
        val rq2 = dq.normSq + 0.05
        val invRq = 1.0 / rq2.sqrt
        val damp = (-0.15 * rq2).exp * (0.3 * dq.x).cos + 0.05 * (0.2 * dq.y).sin
        val w = (area / 9.0) * damp
        val sTerm = w * invRq
        val dTerm = w * dq.dot(normal) * invRq * invRq * invRq
        (sAcc + sTerm, dAcc + dTerm)
      }
    }
  }
}
`
	panelLay := `package hydro.rankine

import stdlib.vec3.*

case class PanelGeom[T: Float](center: Vec3[T], normal: Vec3[T], area: T, diag: T)

@grad
def influenceStd[T: Float](pt: Vec3[T], pan: PanelGeom[T], active: Bool): (T, T) =
  panelInfluenceCore(pt, pan.center, pan.normal, pan.area, pan.diag, active)

@grad(remat)
def influenceRemat[T: Float](pt: Vec3[T], pan: PanelGeom[T], active: Bool): (T, T) =
  panelInfluenceCore(pt, pan.center, pan.normal, pan.area, pan.diag, active)

@grad
kernel def assembleStdF32[M, N](pts: Buf[Vec3[F32], M], panels: Buf[PanelGeom[F32], N]): Buf2D[(F32, F32), M, N] = {
  pts.tabulate2d(panels) { (pt, p) => influenceStd(pt, p, true) }
}

@grad
kernel def batchArrStdF32(pts: Arr[Vec3[F32], 8], pan: PanelGeom[F32]): Arr[(F32, F32), 8] = {
  pts.map { pt => influenceStd(pt, pan, true) }
}

@grad
kernel def batchArrRematF32(pts: Arr[Vec3[F32], 8], pan: PanelGeom[F32]): Arr[(F32, F32), 8] = {
  pts.map { pt => influenceRemat(pt, pan, true) }
}

kernel def cacheTapesStdF32[M, N](pts: Buf[Vec3[F32], M], panels: Buf[PanelGeom[F32], N]): Buf2D[((F32, F32), influenceStd.Tape[F32]), M, N] = {
  pts.tabulate2d(panels) { (pt, p) => influenceStd.fwd(pt, p, true) }
}

kernel def cacheTapesRematF32[M, N](pts: Buf[Vec3[F32], M], panels: Buf[PanelGeom[F32], N]): Buf2D[((F32, F32), influenceRemat.Tape[F32]), M, N] = {
  pts.tabulate2d(panels) { (pt, p) => influenceRemat.fwd(pt, p, true) }
}

@grad
kernel def assembleRematF32[M, N](pts: Buf[Vec3[F32], M], panels: Buf[PanelGeom[F32], N]): Buf2D[(F32, F32), M, N] = {
  pts.tabulate2d(panels) { (pt, p) => influenceRemat(pt, p, true) }
}

@grad
kernel def assembleRematF64[M, N](pts: Buf[Vec3[F64], M], panels: Buf[PanelGeom[F64], N]): Buf2D[(F64, F64), M, N] = {
  pts.tabulate2d(panels) { (pt, p) => influenceRemat(pt, p, true) }
}

@grad
kernel def reduceRematF64[M, N](pts: Buf[Vec3[F64], M], panels: Buf[PanelGeom[F64], N], weights: Buf[F64, M]): F64 = {
  pts.reduce2d(panels, 0.0) { (pt, p) =>
    val (s, d) = influenceRemat(pt, p, true)
    s + 0.5 * d
  }.view.zip(weights.view).map { pw =>
    val (v, w) = pw
    v * w
  }.sum
}

@grad(remat)
kernel def singlePairRematF64(pt: Vec3[F64], pan: PanelGeom[F64], active: Bool): (F64, F64) =
  panelInfluenceCore(pt, pan.center, pan.normal, pan.area, pan.diag, active)
`
	tmpDir := t.TempDir()
	layPath := writeScalaPackageFiles(t, tmpDir, "rankine", panelLam, panelLay)
	cRankine, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile(rankine): %v", err)
	}

	// Verify `lam grad` output for `influenceRemat` shows compact input Tape `(Vec3[F32], PanelGeom[F32], Bool)`:
	rankineDump, err := FormatScalaSynthesizedGrad(cRankine, "influenceRemat")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(influenceRemat): %v", err)
	}
	if !strings.Contains(rankineDump, "opaque type Tape = (Vec3[F32], PanelGeom[F32], Bool)") {
		t.Fatalf("expected compact input Tape in lam grad dump, got:\n%s", rankineDump)
	}

	// Verify `influenceRemat` scalar Tape word size == exact sizeof(inputs) == 3 + 8 + 1 = 12 F32 words,
	// AND verify `assembleRematF32.fwd` DRAM Tape shrinks dramatically vs `assembleStdF32.fwd`!
	shapeMap := cRankine.ShapeMap()
	anon := 0
	rematTapeSh, err := resolveTypeExprRec(shapeMap, ast.TypeExpr{Kind: ast.TypeNamed, Name: "influenceRemat__Tape_lay_F32"}, nil, nil, KindFloat, &anon, true)
	if err != nil {
		t.Fatalf("resolve remat Tape shape: %v", err)
	}
	stdTapeSh, err := resolveTypeExprRec(shapeMap, ast.TypeExpr{Kind: ast.TypeNamed, Name: "influenceStd__Tape_lay_F32"}, nil, nil, KindFloat, &anon, true)
	if err != nil {
		t.Fatalf("resolve std Tape shape: %v", err)
	}
	rematWords := FlatCount(DefaultConcreteShape(rematTapeSh))
	stdWords := FlatCount(DefaultConcreteShape(stdTapeSh))
	if rematWords != 12 {
		t.Fatalf("influenceRemat[F32].Tape words = %d, want exact sizeof(inputs) = 12 (Vec3=3 + PanelGeom=8 + Bool=1)", rematWords)
	}
	if stdWords < rematWords*4 {
		t.Fatalf("expected influenceStd[F32].Tape (%d words) to be >>4x larger than influenceRemat[F32].Tape (%d words)", stdWords, rematWords)
	}

	km := cRankine.KernelMap()
	anonArr := 0
	stdArrTapeSh, err := resolveTypeExprRec(shapeMap, ast.TypeExpr{Kind: ast.TypeNamed, Name: "batchArrStdF32__Tape"}, nil, nil, KindFloat, &anonArr, true)
	if err != nil {
		t.Fatalf("resolve batchArrStdF32__Tape: %v", err)
	}
	rematArrTapeSh, err := resolveTypeExprRec(shapeMap, ast.TypeExpr{Kind: ast.TypeNamed, Name: "batchArrRematF32__Tape"}, nil, nil, KindFloat, &anonArr, true)
	if err != nil {
		t.Fatalf("resolve batchArrRematF32__Tape: %v", err)
	}
	stdArrTapeWords := FlatCount(DefaultConcreteShape(stdArrTapeSh))
	rematArrTapeWords := FlatCount(DefaultConcreteShape(rematArrTapeSh))
	t.Logf("Transitive Arr.map Tape words: batchArrStdF32.Tape=%d vs batchArrRematF32.Tape=%d (%.2fx smaller)",
		stdArrTapeWords, rematArrTapeWords, float64(stdArrTapeWords)/float64(maxInt(1, rematArrTapeWords)))
	if rematArrTapeWords != 8*12 {
		t.Fatalf("expected batchArrRematF32.Tape to equal exact 8 * sizeof(inputs) = 96 words, got %d (shape=%s)",
			rematArrTapeWords, rematArrTapeSh.String())
	}
	if rematArrTapeWords*4 >= stdArrTapeWords {
		t.Fatalf("expected batchArrRematF32.Tape (%d words) to shrink >4x vs batchArrStdF32.Tape (%d words)",
			rematArrTapeWords, stdArrTapeWords)
	}

	cacheStdPlan, err := LowerLayKernel(cRankine, km["cacheTapesStdF32"])
	if err != nil {
		t.Fatalf("LowerLayKernel(cacheTapesStdF32): %v", err)
	}
	cacheRematPlan, err := LowerLayKernel(cRankine, km["cacheTapesRematF32"])
	if err != nil {
		t.Fatalf("LowerLayKernel(cacheTapesRematF32): %v", err)
	}
	stdDRAMWords := totalFwdTapeWords8x8(cacheStdPlan, 0)
	rematDRAMWords := totalFwdTapeWords8x8(cacheRematPlan, 0)
	t.Logf("8x8 tabulate2d cached DRAM words: cacheTapesStdF32=%d vs cacheTapesRematF32=%d (%.2fx smaller)",
		stdDRAMWords, rematDRAMWords, float64(stdDRAMWords)/float64(maxInt(1, rematDRAMWords)))
	if rematDRAMWords*4 >= stdDRAMWords {
		t.Fatalf("expected cacheTapesRematF32 DRAM (%d words) to shrink >4x vs cacheTapesStdF32 (%d words)",
			rematDRAMWords, stdDRAMWords)
	}

	// Verify G4 Central-FD across both near-field and far-field pairs in F32 & F64 across all available backends (`vm`, `c`, `c-emu`, `metal`)!
	ptsJSON := []any{
		map[string]any{"x": 0.15, "y": -0.10, "z": 0.35}, // near panel 0, far from panel 1
		map[string]any{"x": 2.40, "y": 0.30, "z": 1.10},  // far from panel 0, near panel 1
	}
	panelsJSON := []any{
		map[string]any{
			"center": map[string]any{"x": 0.0, "y": 0.0, "z": 0.0},
			"normal": map[string]any{"x": 0.0, "y": 0.0, "z": 1.0},
			"area":   0.85,
			"diag":   0.60,
		},
		map[string]any{
			"center": map[string]any{"x": 2.30, "y": 0.25, "z": 0.85},
			"normal": map[string]any{"x": 0.1, "y": -0.2, "z": 0.9746794344808963},
			"area":   0.70,
			"diag":   0.55,
		},
	}
	probs := []LamProblem{
		{
			ID:  "assembleRematF32",
			Tol: 2e-5,
			Tests: []LamTestCase{
				{In: []any{ptsJSON, panelsJSON}, Out: []any{}},
			},
		},
		{
			ID:  "assembleRematF64",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{In: []any{ptsJSON, panelsJSON}, Out: []any{}},
			},
		},
		{
			ID:  "reduceRematF64",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{In: []any{ptsJSON, panelsJSON, []any{0.65, -0.35}}, Out: []any{}},
			},
		},
		{
			ID:  "singlePairRematF64",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{In: []any{ptsJSON[0], panelsJSON[0], true}, Out: []any{}},
				{In: []any{ptsJSON[1], panelsJSON[0], true}, Out: []any{}},
			},
		},
	}
	if HasCCompiler() {
		res, err := VerifyLamCorpusGrad(cRankine, probs, true, activeGradBackend())
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad(rankine @grad(remat)) failed: %v (res=%+v)", err, res)
		}
	}

	// 1d. Swift 6 codegen & live Metal GPU execution for `@grad(remat)` (`assembleRematF32`):
	if HasSwiftCompiler() {
		swiftDir := filepath.Join(t.TempDir(), "swift_remat")
		mod, err := WriteSwiftModule(cRankine, CompileSwiftOptions{EntryFilter: "assembleRematF32"}, swiftDir)
		if err != nil {
			t.Fatalf("WriteSwiftModule(rankine): %v", err)
		}
		rtPath := filepath.Join(swiftDir, mod.RuntimeFileName)
		swPath := filepath.Join(swiftDir, mod.SwiftFileName)
		mainPath := filepath.Join(swiftDir, "RematMain.swift")
		const rematMainSwift = `import Foundation
import Metal

typealias Vec3 = RankineKernels.Vec3

@main
struct RematTestMain {
    static func main() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            return
        }
        let kernels = try RankineKernels(device: dev)
        let pts: [Vec3<Float>] = [
            Vec3(x: 0.15, y: -0.10, z: 0.35),
            Vec3(x: 2.40, y:  0.30, z: 1.10),
        ]
        let pans: [PanelGeom_F32] = [
            PanelGeom_F32(center: Vec3(x: 0.0, y: 0.0, z: 0.0), normal: Vec3(x: 0.0, y: 0.0, z: 1.0), area: 0.85, diag: 0.60),
            PanelGeom_F32(center: Vec3(x: 2.30, y: 0.25, z: 0.85), normal: Vec3(x: 0.1, y: -0.2, z: 0.97467943), area: 0.70, diag: 0.55),
        ]
        let primal = try kernels.assembleRematF32(pts: pts, panels: pans)
        let (fwdOut, tape) = try kernels.assembleRematF32.fwd(pts: pts, panels: pans)
        precondition(
            primal.rows == fwdOut.rows && primal.cols == fwdOut.cols &&
            zip(primal.elements, fwdOut.elements).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 },
            "assembleRematF32 primal must equal fwd output"
        )

        let seed = try LaminateBuf2D<(Float, Float)>(rows: 2, cols: 2, elements: [
            (1.0, 0.5), (-0.3, 0.8),
            (0.4, -0.7), (0.9, 0.2),
        ])
        let gBwd1 = try kernels.assembleRematF32.bwd(tape, dOut: seed)
        let gBwd2 = try kernels.assembleRematF32.bwd(tape, dOut: seed)
        let gVjp = try kernels.assembleRematF32.vjp(pts: pts, panels: pans, dOut: seed)
        precondition(gBwd1 == gBwd2, "Tape must be reusable across multiple bwd calls")
        precondition(gBwd1 == gVjp, "assembleRematF32 bwd must match vjp bit-for-bit")
    }
}
`
		if err := os.WriteFile(mainPath, []byte(rematMainSwift), 0644); err != nil {
			t.Fatal(err)
		}
		binPath := filepath.Join(swiftDir, "remat_runner")
		cmd, err := BuildSwiftCommand(binPath, false, rtPath, swPath, mainPath)
		if err != nil {
			t.Fatalf("BuildSwiftCommand(remat): %v", err)
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("swiftc build failed for @grad(remat): %v\n%s", err, string(out))
		}
		if out, err := exec.Command(binPath).CombinedOutput(); err != nil {
			t.Fatalf("remat_runner failed: %v\n%s", err, string(out))
		}
	}
}

// 2. `arr.updated(idx, newVal)`: zero-overhead Known(i) partial evaluation (0 residual OpUpdated, 0 select sweeps,
// 0 local scratch copies), dynamic index + nested 2D Arr updates, G6 FAULT_OOB parity (idx = -1, idx = K, and
// select-masked OOB) across all 4 backends, L_static = 1.00, and G4 central-FD reverse-mode AD.
func TestArrUpdatedPevalFaultParityAndGrad(t *testing.T) {
	InitLamPrimitives()

	// 2a. L_static check (`arr.updated(i, v)` pays 1.00 compute units = 20 twentieth-units):
	lamCostSrc := `package upd.cost
def setSlot(a, i, v) = a.updated(i, v)
`
	cCost, err := ast.ParseScalaLam(lamCostSrc)
	if err != nil {
		t.Fatalf("ParseScalaLam: %v", err)
	}
	led := cCost.ComputeLedger()
	// `def` framing = 40 compute units (2.00) + `updated` = 20 compute units (1.00) -> 60 compute units;
	// 3 variable reads (a, i, v) = 3 plumbing units (0.15).
	if led.DictCompUnits != 60 || led.DictPlumbUnits != 3 {
		t.Fatalf("unexpected L_static units for a.updated(i, v): comp=%d (want 60), plumb=%d (want 3)",
			led.DictCompUnits, led.DictPlumbUnits)
	}

	// 2b. Zero-overhead Known(i) partial evaluation inside unrolled `(0 until 6).foldLeft`:
	peLam := `package upd.pe
def unrolledUpdate(arr, scale) = {
  (0 until 6).foldLeft(arr) { (acc, i) =>
    acc.updated(i, acc(i) * scale + i)
  }
}
`
	peLay := `package upd.pe
kernel def runUnrolled[N](arrs: Buf[Arr[F64, 6], N], scale: F64): Buf[Arr[F64, 6], N] =
  arrs.map { arr => unrolledUpdate(arr, scale) }
`
	cPE, err := ast.ParseScalaLayWithCompanion(peLam, peLay)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(pe): %v", err)
	}
	kdPE := cPE.KernelMap()["runUnrolled"]
	arr6Sh := ArrayShape(6, ScalarShape(KindFloat64))
	unrollMD := cPE.ModuleMethodMap()[cPE.Module+".unrolledUpdate_lay_f64"]
	if unrollMD.Selector == "" {
		unrollMD = cPE.ModuleMethodMap()[cPE.Module+".unrolledUpdate"]
	}
	peRes, err := PartialEvalBody(cPE, unrollMD.Body, false, Shape{},
		[]string{"arr", "scale"}, []Shape{arr6Sh, ScalarShape(KindFloat64)},
		PEOptions{ReturnShape: &arr6Sh})
	if err != nil {
		t.Fatalf("PartialEvalBody(runUnrolled): %v", err)
	}
	// Verify residual AST has ZERO `OpUpdated` and ZERO `OpFoldLeft` nodes (completely unrolled to Arr(...)):
	var countOp func(e ast.Expr, target ast.PrimOp) int
	countBodyOp := func(b ast.Body, target ast.PrimOp) int {
		s := 0
		for _, a := range b.Assigns {
			s += countOp(a.Value, target)
		}
		return s + countOp(b.Result, target)
	}
	countOp = func(e ast.Expr, target ast.PrimOp) int {
		s := 0
		if e.Kind == ast.ExprSend {
			if e.EffectiveOp() == target {
				s++
			}
			if e.Receiver != nil {
				s += countOp(*e.Receiver, target)
			}
			for _, arg := range e.Args {
				s += countOp(arg, target)
			}
		} else if e.Kind == ast.ExprBlock && e.BlockBody != nil {
			s += countBodyOp(*e.BlockBody, target)
		} else if e.Kind == ast.ExprTuple {
			for _, el := range e.Tuple {
				s += countOp(el, target)
			}
		}
		return s
	}
	if nUpd := countBodyOp(peRes.Body, ast.OpUpdated); nUpd != 0 {
		t.Fatalf("expected 0 residual OpUpdated nodes after Known(i) unroll, got %d:\n%s",
			nUpd, ast.FormatBodyIndented(peRes.Body, "  "))
	}
	if nFold := countBodyOp(peRes.Body, ast.OpFoldLeft); nFold != 0 {
		t.Fatalf("expected 0 residual OpFoldLeft nodes after Known(i) unroll, got %d", nFold)
	}
	// Also inspect generated C99 & Metal GPU stage body to verify 0 local scratch arrays and 0 element-index ternary sweeps:
	for _, tgt := range []Target{TargetC, TargetMetal} {
		ck, cErr := CompileLayKernel(cPE, kdPE, tgt)
		if cErr != nil {
			t.Fatalf("CompileLayKernel(runUnrolled, target=%v): %v", tgt, cErr)
		}
		marker := "static void lam_upd__pe__runUnrolled_col_2_work("
		endMarker := "LAM_ALWAYS_INLINE void lam_upd__pe__runUnrolled_col_2("
		if tgt == TargetMetal {
			marker = "kernel void "
			endMarker = ""
		}
		fnIdx := strings.Index(ck.Source, marker)
		if fnIdx < 0 {
			t.Fatalf("target %v missing kernel marker %q", tgt, marker)
		}
		fnBody := ck.Source[fnIdx:]
		if endMarker != "" {
			if endIdx := strings.Index(fnBody, endMarker); endIdx > 0 {
				fnBody = fnBody[:endIdx]
			}
		}
		for _, forbidden := range []string{"arrlit", "accbuf", " == 0)", " == 1)", " == 2)"} {
			if strings.Contains(fnBody, forbidden) {
				t.Fatalf("target %v emitted unexpected runtime sweep/scratch %q in Known(i) updated kernel:\n%s",
					tgt, forbidden, fnBody)
			}
		}
	}

	// 2c. Dynamic index, nested 2D Arr.updated, fault masking, overwriting faulted element, FAULT_OOB parity (idx=-1, idx=4), & @grad G4!
	updLam := `package upd.suite

def dynUpdates(arr, i, j, v1, v2) = {
  val a1 = arr.updated(indexCheck(i), v1)
  a1.updated(j, v2)
}

def indexCheck(i) = i

def nested2dUpdate(mat, r, c, v) = {
  val oldRow = mat(r)
  mat.updated(r, oldRow.updated(c, v))
}

def maskedOobAndOverwrite(arr, badIdx, zeroDenom, safeVal) = {
  // 1) Overwrite slot 0's division-by-zero taint with safeVal -> FAULT_NONE!
  val dirty0 = Arr(1.0 / zeroDenom, arr(1), arr(2), arr(3))
  val cleaned = dirty0.updated(0, safeVal)
  // 2) Mask OOB update behind if (badIdx >= 0 && badIdx < 4) -> FAULT_NONE!
  if (badIdx >= 0 && badIdx < 4) cleaned.updated(badIdx, safeVal * 2.0) else cleaned
}
`
	// Fix named arg / call in `dynUpdates`: `arr.updated(idx = i, newVal = v1)` to test named args too!
	updLam = strings.ReplaceAll(updLam, "arr.updated(indexCheck(i), v1)", "arr.updated(newVal = v1, idx = i)")

	updLay := `package upd.suite

@grad
kernel def dynUpdateLoss(arr: Arr[F64, 4], i: I32, j: I32, v1: F64, v2: F64): F64 = {
  val u = dynUpdates(arr, i, j, v1, v2)
  u(0) * 1.1 + u(1) * 1.7 - u(2) * 0.9 + u(3) * 2.3
}

@grad
kernel def unrolledKnownGrad(arr: Arr[F64, 4], alpha: F64): Arr[F64, 4] = {
  (0 until 4).foldLeft(arr) { (acc, k) =>
    val prev = select(k > 0, acc(k - 1), alpha)
    acc.updated(k, acc(k) * alpha + prev * 0.5)
  }
}

@grad
kernel def nestedMatUpdateGrad(mat: Arr[Arr[F64, 3], 3], r: I32, c: I32, v: F64): Arr[Arr[F64, 3], 3] =
  nested2dUpdate(mat, r, c, v)

@grad
kernel def guardedOobGrad(arr: Arr[F64, 4], idx: I32, v: F64): Arr[F64, 4] = {
  val clean = maskedOobAndOverwrite(arr, idx, 0.0, v)
  clean
}

kernel def rawUpdateProbe(arr: Arr[F32, 4], idx: I32, v: F32): Arr[F32, 4] =
  arr.updated(idx, v)

kernel def dynElemFaultRead(arr: Arr[F32, 4], dynIdx: I32, z: F32, readIdx: I32): F32 = {
  val b = arr.updated(dynIdx, 1.0f / z)
  b(readIdx)
}

kernel def litElemFaultRead(arr: Arr[F32, 4], dynIdx: I32, readIdx: I32): F32 = {
  val b = arr.updated(dynIdx, 1.0f / 0.0f)
  b(readIdx)
}

kernel def overwriteKnownElemFault(dynIdx: I32, readIdx: I32): F32 = {
  val a = Arr(10.0f, 1.0f / 0.0f, 30.0f, 40.0f)
  val b = a.updated(dynIdx, 99.0f)
  b(readIdx)
}
`
	cUpd, err := ast.ParseScalaLayWithCompanion(updLam, updLay)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(upd): %v", err)
	}

	probs := []LamProblem{
		{
			ID: "rawUpdateProbe",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{10.0, 20.0, 30.0, 40.0}, 2, 99.5},
					Out: []any{10.0, 20.0, 99.5, 40.0},
				},
				{
					In:    []any{[]any{10.0, 20.0, 30.0, 40.0}, -1, 99.5},
					Fault: "FAULT_OOB",
				},
				{
					In:    []any{[]any{10.0, 20.0, 30.0, 40.0}, 4, 99.5},
					Fault: "FAULT_OOB",
				},
			},
		},
		{
			ID: "dynElemFaultRead",
			Tests: []LamTestCase{
				// Reading untouched slot 0 when slot 1 was updated with `1.0f / 0.0f` must yield 0 faults (G6 per-element fault parity):
				{
					In:  []any{[]any{10.0, 20.0, 30.0, 40.0}, 1, 0.0, 0},
					Out: 10.0,
				},
				// Reading tainted slot 1 must yield FAULT_DIV_ZERO:
				{
					In:    []any{[]any{10.0, 20.0, 30.0, 40.0}, 1, 0.0, 1},
					Fault: "FAULT_DIV_ZERO",
				},
			},
		},
		{
			ID: "litElemFaultRead",
			Tests: []LamTestCase{
				// Even when `1.0f / 0.0f` is a compile-time literal in `peval`, dynamic `updated` must keep the fault scoped to `dynIdx`:
				{
					In:  []any{[]any{10.0, 20.0, 30.0, 40.0}, 1, 0},
					Out: 10.0,
				},
				{
					In:    []any{[]any{10.0, 20.0, 30.0, 40.0}, 1, 1},
					Fault: "FAULT_DIV_ZERO",
				},
			},
		},
		{
			ID: "overwriteKnownElemFault",
			Tests: []LamTestCase{
				{
					In:  []any{2, 0},
					Out: 10.0,
				},
				// Overwriting faulted slot 1 at dynamic index `dynIdx = 1` clears slot 1's fault:
				{
					In:  []any{1, 1},
					Out: 99.0,
				},
				{
					In:    []any{2, 1},
					Fault: "FAULT_DIV_ZERO",
				},
			},
		},
		{
			ID: "guardedOobGrad",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{1.0, 2.0, 3.0, 4.0}, -1, 7.5},
					Out: []any{7.5, 2.0, 3.0, 4.0},
				},
				{
					In:  []any{[]any{1.0, 2.0, 3.0, 4.0}, 4, 7.5},
					Out: []any{7.5, 2.0, 3.0, 4.0},
				},
				{
					In:  []any{[]any{1.0, 2.0, 3.0, 4.0}, 2, 7.5},
					Out: []any{7.5, 2.0, 15.0, 4.0},
				},
			},
		},
		{
			ID: "dynUpdateLoss",
			Tests: []LamTestCase{
				// Distinct indices (i = 1, j = 3):
				{
					In:  []any{[]any{1.5, -2.0, 0.5, 3.0}, 1, 3, 4.25, -1.75},
					Out: 1.5*1.1 + 4.25*1.7 - 0.5*0.9 + (-1.75)*2.3,
				},
				// Overlapping indices (i = 2, j = 2 -> v2 overwrites v1, so d(loss)/d(v1) == 0 and d(loss)/d(arr[2]) == 0!):
				{
					In:  []any{[]any{1.5, -2.0, 0.5, 3.0}, 2, 2, 4.25, -1.75},
					Out: 1.5*1.1 + (-2.0)*1.7 - (-1.75)*0.9 + 3.0*2.3,
				},
			},
		},
		{
			ID: "unrolledKnownGrad",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{0.8, -0.4, 1.2, 0.3}, 1.4},
					Out: []any{1.82, 0.35, 1.855, 1.3475},
				},
			},
		},
		{
			ID: "nestedMatUpdateGrad",
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{
							[]any{1.0, 2.0, 3.0},
							[]any{4.0, 5.0, 6.0},
							[]any{7.0, 8.0, 9.0},
						},
						1, 2, -11.5,
					},
					Out: []any{
						[]any{1.0, 2.0, 3.0},
						[]any{4.0, 5.0, -11.5},
						[]any{7.0, 8.0, 9.0},
					},
				},
			},
		},
	}

	// Verify primal & G6 FAULT_OOB parity across all 4 backends (`vm`, `c`, `c-emu`, `metal`):
	primalRes, err := VerifyLamCorpus(cUpd, probs, false, activeGradBackend())
	if err != nil {
		t.Fatalf("VerifyLamCorpus(arr.updated) failed: %v (res=%+v)", err, primalRes)
	}

	// Verify G4 Central-FD across all `@grad` kernels (`guardedOobGrad`, `dynUpdateLoss`, `unrolledKnownGrad`, `nestedMatUpdateGrad`):
	if HasCCompiler() {
		gradProbs := probs[4:] // first 4 problems are non-@grad fault-scoping fixtures
		gradRes, err := VerifyLamCorpusGrad(cUpd, gradProbs, true, activeGradBackend())
		if err != nil {
			t.Fatalf("VerifyLamCorpusGrad(arr.updated) failed: %v (res=%+v)", err, gradRes)
		}
	}
}

// solveDenseRef64 solves A x = b in 64-bit Go float64 via Gaussian elimination with partial pivoting (oracle for test setup).
func solveDenseRef64(a [][]float64, b []float64) []float64 {
	n := len(b)
	m := make([][]float64, n)
	y := make([]float64, n)
	for i := 0; i < n; i++ {
		m[i] = append([]float64(nil), a[i]...)
		y[i] = b[i]
	}
	for k := 0; k < n; k++ {
		piv := k
		for i := k + 1; i < n; i++ {
			if math.Abs(m[i][k]) > math.Abs(m[piv][k]) {
				piv = i
			}
		}
		m[k], m[piv] = m[piv], m[k]
		y[k], y[piv] = y[piv], y[k]
		if math.Abs(m[k][k]) < 1e-12 {
			if m[k][k] < 0 {
				m[k][k] = -1e-12
			} else {
				m[k][k] = 1e-12
			}
		}
		for i := k + 1; i < n; i++ {
			f := m[i][k] / m[k][k]
			for j := k + 1; j < n; j++ {
				m[i][j] -= f * m[k][j]
			}
			y[i] -= f * y[k]
		}
	}
	x := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		s := y[i]
		for j := i + 1; j < n; j++ {
			s -= m[i][j] * x[j]
		}
		x[i] = s / m[i][i]
	}
	return x
}

func matToJSON(m [][]float64) []any {
	rows := make([]any, len(m))
	for i := range m {
		r := make([]any, len(m[i]))
		for j := range m[i] {
			r[j] = m[i][j]
		}
		rows[i] = r
	}
	return rows
}

func matToFlatJSON(m [][]float64) []any {
	var flat []any
	for i := range m {
		for j := range m[i] {
			flat = append(flat, m[i][j])
		}
	}
	return flat
}

func vecToJSON(v []float64) []any {
	out := make([]any, len(v))
	for i := range v {
		out[i] = v[i]
	}
	return out
}

// 3. `stdlib.linalg` (`ldltSolve`, `luSolve`, `ldltSolveFlat`, `luSolveFlat`) tested at BOTH `4x4` and `15x15`
// batched in a single 1D `.map` GPU dispatch across `vm`, `c`, `c-emu`, `metal`, in F32 & F64, including
// singular/inactive zero systems (`FAULT_NONE`), zero-diagonal pivot-swap systems, and `@grad` G4 central-FD!
func TestStdlibLinalg4x4And15x15BatchedBackendsAndGrad(t *testing.T) {
	InitLamPrimitives()

	linalgLay := `package linalg.suite

import stdlib.linalg.*

@grad
kernel def batchLdlt4F64[N](mats: Buf[Arr[Arr[F64, 4], 4], N], rhs: Buf[Arr[F64, 4], N]): Buf[Arr[F64, 4], N] = {
  mats.view.zip(rhs.view).map { mr =>
    val (a, b) = mr
    ldltSolve(a, b, 1e-12)
  }.toBuf
}

@grad
kernel def batchLu4F64[N](mats: Buf[Arr[Arr[F64, 4], 4], N], rhs: Buf[Arr[F64, 4], N]): Buf[Arr[F64, 4], N] = {
  mats.view.zip(rhs.view).map { mr =>
    val (a, b) = mr
    luSolve(a, b, 1e-12)
  }.toBuf
}

kernel def batchFlat4F32[N](mats: Buf[Arr[F32, 16], N], rhs: Buf[Arr[F32, 4], N]): Buf[(Arr[F32, 4], Arr[F32, 4]), N] = {
  mats.view.zip(rhs.view).map { mr =>
    val (aFlat, b) = mr
    (ldltSolveFlat(aFlat, b, 1e-6f), luSolveFlat(aFlat, b, 1e-6f))
  }.toBuf
}

kernel def batchInactive15F64[N](mats: Buf[Arr[Arr[F64, 15], 15], N], rhs: Buf[Arr[F64, 15], N]): Buf[(Arr[F64, 15], Arr[F64, 15]), N] = {
  mats.view.zip(rhs.view).map { mr =>
    val (a, b) = mr
    (ldltSolve(a, b, 1e-12), luSolve(a, b, 1e-12))
  }.toBuf
}

// Hullwave-style batched 15x15 WLS normal-equation assembly + per-thread LDL^T & LU solve in a single 1D .map GPU dispatch!
@grad
kernel def batchWlsLdlt15F64[N](seeds: Buf[Arr[F64, 4], N], targets: Buf[Arr[F64, 15], N]): Buf[Arr[F64, 15], N] = {
  seeds.view.zip(targets.view).map { st =>
    val (sd, b) = st
    val idx = 0 until 15
    val a = idx.map { i =>
      idx.map { j =>
        val base = (1.0 / (1.0 + (i - j) * (i - j))) * (0.6 + 0.2 * sd(0))
        val rank1 = 0.05 * ((i + 1) * sd(1) + 0.3 * sd(2)) * ((j + 1) * sd(1) + 0.3 * sd(2))
        val diag = select(i == j, 2.5 + 0.4 * sd(3) + 0.1 * i, 0.0)
        base + rank1 + diag
      }
    }
    ldltSolve(a, b, 1e-12)
  }.toBuf
}

@grad
kernel def batchNonsymLu15F64[N](seeds: Buf[Arr[F64, 4], N], targets: Buf[Arr[F64, 15], N]): Buf[Arr[F64, 15], N] = {
  seeds.view.zip(targets.view).map { st =>
    val (sd, b) = st
    val idx = 0 until 15
    val a = idx.map { i =>
      idx.map { j =>
        val asym = 0.18 * ((i - j) * sd(0)) + 0.07 * ((i + 2 * j + 1) % 5) * sd(1)
        val coup = (0.4 / (1.0 + (i - j) * (i - j))) * (0.8 + 0.15 * sd(2))
        val diag = select(i == j, 3.0 + 0.35 * sd(3) + 0.08 * i, 0.0)
        asym + coup + diag
      }
    }
    luSolve(a, b, 1e-12)
  }.toBuf
}

kernel def batchLdlt15F32[N](mats: Buf[Arr[Arr[F32, 15], 15], N], rhs: Buf[Arr[F32, 15], N]): Buf[Arr[F32, 15], N] = {
  mats.view.zip(rhs.view).map { mr =>
    val (a, b) = mr
    ldltSolve(a, b, 1e-6f)
  }.toBuf
}
`
	cLinalg, err := ast.ParseScalaLayWithCompanionAndDir("", linalgLay, t.TempDir())
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(linalgLay): %v", err)
	}

	// Verify batched 15x15 kernels launch strictly 1 GPU dispatch!
	for _, kName := range []string{"batchWlsLdlt15F64", "batchNonsymLu15F64", "batchLdlt15F32"} {
		plan, pErr := LowerLayKernel(cLinalg, cLinalg.KernelMap()[kName])
		if pErr != nil {
			t.Fatalf("LowerLayKernel(%s): %v", kName, pErr)
		}
		dispatches := 0
		for _, st := range plan.Stmts {
			if st.Kind == LayStmtCollect || st.Kind == LayStmtMatView {
				dispatches++
			}
		}
		if dispatches != 1 {
			t.Fatalf("kernel %s expected strictly 1 fused 1D GPU dispatch, got %d", kName, dispatches)
		}
	}

	// Construct 4x4 SPD, symmetric indefinite, nonsymmetric zero-diagonal (requires row pivot swap!), and all-zero inactive systems:
	spd4A := [][]float64{
		{4.5, 1.2, -0.4, 0.3},
		{1.2, 3.8, 0.7, -0.5},
		{-0.4, 0.7, 5.1, 0.9},
		{0.3, -0.5, 0.9, 3.2},
	}
	spd4B := []float64{2.1, -1.4, 3.3, 0.8}
	spd4X := solveDenseRef64(spd4A, spd4B)

	indef4A := [][]float64{
		{2.5, 0.6, -0.3, 0.2},
		{0.6, -3.4, 0.5, -0.4},
		{-0.3, 0.5, 4.2, 0.7},
		{0.2, -0.4, 0.7, -2.8},
	}
	indef4B := []float64{1.0, 2.2, -1.7, 0.9}
	indef4X := solveDenseRef64(indef4A, indef4B)

	// Zero on (0,0) and (2,2) before pivoting — unpivoted LU would fail completely, partial-pivoted `luSolve` solves to machine precision!
	pivSwap4A := [][]float64{
		{0.0, 2.5, -0.4, 0.7},
		{3.1, 0.8, 1.1, -0.3},
		{0.5, -0.6, 0.0, 2.9},
		{-0.7, 0.4, 2.4, 0.5},
	}
	pivSwap4B := []float64{4.2, -1.9, 3.5, 2.7}
	pivSwap4X := solveDenseRef64(pivSwap4A, pivSwap4B)

	zero4A := [][]float64{
		{0, 0, 0, 0},
		{0, 0, 0, 0},
		{0, 0, 0, 0},
		{0, 0, 0, 0},
	}
	zero4B := []float64{0, 0, 0, 0}

	// Construct 15x15 active SPD, active nonsymmetric, and all-zero inactive systems:
	makeWls15 := func(sd [4]float64) [][]float64 {
		a := make([][]float64, 15)
		for i := 0; i < 15; i++ {
			a[i] = make([]float64, 15)
			for j := 0; j < 15; j++ {
				d := float64((i - j) * (i - j))
				base := (1.0 / (1.0 + d)) * (0.6 + 0.2*sd[0])
				fi := float64(i+1)*sd[1] + 0.3*sd[2]
				fj := float64(j+1)*sd[1] + 0.3*sd[2]
				rank1 := 0.05 * fi * fj
				diag := 0.0
				if i == j {
					diag = 2.5 + 0.4*sd[3] + 0.1*float64(i)
				}
				a[i][j] = base + rank1 + diag
			}
		}
		return a
	}
	makeNonsym15 := func(sd [4]float64) [][]float64 {
		a := make([][]float64, 15)
		for i := 0; i < 15; i++ {
			a[i] = make([]float64, 15)
			for j := 0; j < 15; j++ {
				asym := 0.18*float64(i-j)*sd[0] + 0.07*float64((i+2*j+1)%5)*sd[1]
				coup := (0.4 / (1.0 + float64((i-j)*(i-j)))) * (0.8 + 0.15*sd[2])
				diag := 0.0
				if i == j {
					diag = 3.0 + 0.35*sd[3] + 0.08*float64(i)
				}
				a[i][j] = asym + coup + diag
			}
		}
		return a
	}

	sd0 := [4]float64{0.7, 0.25, -0.4, 0.5}
	sd1 := [4]float64{-0.3, 0.18, 0.6, 0.9}
	rhs15_0 := make([]float64, 15)
	rhs15_1 := make([]float64, 15)
	zero15A := make([][]float64, 15)
	zero15B := make([]float64, 15)
	for i := 0; i < 15; i++ {
		rhs15_0[i] = math.Sin(float64(i+1)*0.7) * 1.5
		rhs15_1[i] = math.Cos(float64(i+2)*0.5) * 1.2
		zero15A[i] = make([]float64, 15)
	}
	wls15A0 := makeWls15(sd0)
	wls15A1 := makeWls15(sd1)
	wls15X0 := solveDenseRef64(wls15A0, rhs15_0)
	wls15X1 := solveDenseRef64(wls15A1, rhs15_1)

	ns15A0 := makeNonsym15(sd0)
	ns15A1 := makeNonsym15(sd1)
	ns15X0 := solveDenseRef64(ns15A0, rhs15_0)
	ns15X1 := solveDenseRef64(ns15A1, rhs15_1)

	primalProbs := []LamProblem{
		{
			ID:  "batchLdlt4F64",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In:  []any{[]any{matToJSON(spd4A), matToJSON(indef4A), matToJSON(zero4A)}, []any{vecToJSON(spd4B), vecToJSON(indef4B), vecToJSON(zero4B)}},
					Out: []any{vecToJSON(spd4X), vecToJSON(indef4X), vecToJSON(zero4B)},
				},
			},
		},
		{
			ID:  "batchLu4F64",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In:  []any{[]any{matToJSON(spd4A), matToJSON(pivSwap4A), matToJSON(zero4A)}, []any{vecToJSON(spd4B), vecToJSON(pivSwap4B), vecToJSON(zero4B)}},
					Out: []any{vecToJSON(spd4X), vecToJSON(pivSwap4X), vecToJSON(zero4B)},
				},
			},
		},
		{
			ID:       "batchFlat4F32",
			Tol:      2e-5,
			G3Budget: "F32 4x4 LDL^T and pivoted LU accumulation rounding",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{matToFlatJSON(spd4A)}, []any{vecToJSON(spd4B)}},
					Out: []any{map[string]any{"tuple": []any{vecToJSON(spd4X), vecToJSON(spd4X)}}},
				},
			},
		},
		{
			ID:  "batchInactive15F64",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{matToJSON(wls15A0), matToJSON(zero15A)},
						[]any{vecToJSON(rhs15_0), vecToJSON(zero15B)},
					},
					Out: []any{
						map[string]any{"tuple": []any{vecToJSON(wls15X0), vecToJSON(wls15X0)}},
						map[string]any{"tuple": []any{vecToJSON(zero15B), vecToJSON(zero15B)}},
					},
				},
			},
		},
		{
			ID:  "batchWlsLdlt15F64",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In:  []any{[]any{vecToJSON(sd0[:]), vecToJSON(sd1[:])}, []any{vecToJSON(rhs15_0), vecToJSON(rhs15_1)}},
					Out: []any{vecToJSON(wls15X0), vecToJSON(wls15X1)},
				},
			},
		},
		{
			ID:  "batchNonsymLu15F64",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In:  []any{[]any{vecToJSON(sd0[:]), vecToJSON(sd1[:])}, []any{vecToJSON(rhs15_0), vecToJSON(rhs15_1)}},
					Out: []any{vecToJSON(ns15X0), vecToJSON(ns15X1)},
				},
			},
		},
		{
			ID:       "batchLdlt15F32",
			Tol:      5e-5,
			G3Budget: "F32 15x15 Crout LDL^T elimination rounding over 15^3/6 FMA steps",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{matToJSON(wls15A0), matToJSON(wls15A1)}, []any{vecToJSON(rhs15_0), vecToJSON(rhs15_1)}},
					Out: []any{vecToJSON(wls15X0), vecToJSON(wls15X1)},
				},
			},
		},
	}

	// Verify 4x4 & 15x15 primal accuracy across all 4 backends (`vm`, `c`, `c-emu`, `metal`)!
	pRes, err := VerifyLamCorpus(cLinalg, primalProbs, false, activeGradBackend())
	if err != nil {
		t.Fatalf("VerifyLamCorpus(stdlib.linalg 4x4 & 15x15) failed: %v (res=%+v)", err, pRes)
	}

	// Verify hoisted reciprocal `1.0 / dk` & `1.0 / piv` cut 15x15 `W_dyn` substantially compared to O(n^3) / O(n^2) inner-loop divisions:
	// Compare directly against unhoisted 15x15 LDL^T (`3,840` divisions) and unhoisted 15x15 LU (`465` divisions) baselines!
	unhoistedLam := `package linalg.unhoisted
import stdlib.linalg.*

def ldltUnhoisted(mat, rhs, eps) = {
  val n = rhs.size
  val idx = 0 until n
  val (ltMat, yVec) = idx.foldLeft((mat, rhs)) { (state, k) =>
    val (a, y) = state
    val rowK = a(k)
    val dk = safePivot(rowK(k), eps)
    val yk = y(k)
    val nextA = idx.map { i =>
      val rowI = a(i)
      val lik = select(i > k, rowI(k) / dk, 0.0)
      idx.map { j =>
        select(i == k && j >= k, select(j == k, dk, rowK(j) / dk),
          select(i > k && j > k, rowI(j) - lik * rowK(j), rowI(j)))
      }
    }
    val nextY = idx.map { i =>
      val lik = select(i > k, a(i)(k) / dk, 0.0)
      select(i > k, y(i) - lik * yk, y(i))
    }
    (nextA, nextY)
  }
  val zVec = rhs.map { _ => 0.0 }
  idx.foldLeft(zVec) { (xAcc, step) =>
    val i = (n - 1) - step
    val ltRowI = ltMat(i)
    val s = idx.foldLeft(0.0) { (acc, j) =>
      acc + select(j > i, ltRowI(j) * xAcc(j), 0.0)
    }
    xAcc.updated(i, yVec(i) / ltRowI(i) - s)
  }
}

def luUnhoisted(mat, rhs, eps) = {
  val n = rhs.size
  val idx = 0 until n
  val (uMat, yVec) = idx.foldLeft((mat, rhs)) { (state, k) =>
    val (a, y) = state
    val initVal = a(k)(k)
    val initAbs = select(initVal < 0.0, -initVal, initVal)
    val (pivIdx, _) = idx.foldLeft((k, initAbs)) { (best, i) =>
      val (bestI, bestAbs) = best
      val v = a(i)(k)
      val cAbs = select(v < 0.0, -v, v)
      select(i > k && cAbs > bestAbs, (i, cAbs), best)
    }
    val rowK = a(k)
    val rowP = a(pivIdx)
    val aSwap = a.updated(k, rowP).updated(pivIdx, rowK)
    val yK = y(k)
    val yP = y(pivIdx)
    val ySwap = y.updated(k, yP).updated(pivIdx, yK)
    val piv = safePivot(rowP(k), eps)
    val nextA = idx.map { i =>
      val rowI = aSwap(i)
      val mult = select(i > k, rowI(k) / piv, 0.0)
      idx.map { j =>
        select(i > k && j >= k, select(j == k, 0.0, rowI(j) - mult * rowP(j)), rowI(j))
      }
    }
    val nextY = idx.map { i =>
      val mult = select(i > k, aSwap(i)(k) / piv, 0.0)
      select(i > k, ySwap(i) - mult * yP, ySwap(i))
    }
    (nextA, nextY)
  }
  val zVec = rhs.map { _ => 0.0 }
  idx.foldLeft(zVec) { (xAcc, step) =>
    val i = (n - 1) - step
    val uRowI = uMat(i)
    val s = idx.foldLeft(0.0) { (acc, j) =>
      acc + select(j > i, uRowI(j) * xAcc(j), 0.0)
    }
    val uii = safePivot(uRowI(i), eps)
    xAcc.updated(i, (yVec(i) - s) / uii)
  }
}
`
	unhoistedLay := `package linalg.unhoisted

kernel def benchLdltUnhoisted[N](mats: Buf[Arr[Arr[F64, 15], 15], N], rhs: Buf[Arr[F64, 15], N]): Buf[Arr[F64, 15], N] =
  mats.view.zip(rhs.view).map { mr => val (a, b) = mr; ldltUnhoisted(a, b, 1e-12) }.toBuf

kernel def benchLuUnhoisted[N](mats: Buf[Arr[Arr[F64, 15], 15], N], rhs: Buf[Arr[F64, 15], N]): Buf[Arr[F64, 15], N] =
  mats.view.zip(rhs.view).map { mr => val (a, b) = mr; luUnhoisted(a, b, 1e-12) }.toBuf
`
	hoistedBenchLay := `package linalg.hoisted
import stdlib.linalg.*

kernel def benchLdltHoisted[N](mats: Buf[Arr[Arr[F64, 15], 15], N], rhs: Buf[Arr[F64, 15], N]): Buf[Arr[F64, 15], N] =
  mats.view.zip(rhs.view).map { mr => val (a, b) = mr; ldltSolve(a, b, 1e-12) }.toBuf

kernel def benchLuHoisted[N](mats: Buf[Arr[Arr[F64, 15], 15], N], rhs: Buf[Arr[F64, 15], N]): Buf[Arr[F64, 15], N] =
  mats.view.zip(rhs.view).map { mr => val (a, b) = mr; luSolve(a, b, 1e-12) }.toBuf
`
	cUnhoist, err := ast.ParseScalaLayWithCompanionAndDir(unhoistedLam, unhoistedLay, t.TempDir())
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(unhoistedLay): %v", err)
	}
	cHoist, err := ast.ParseScalaLayWithCompanionAndDir("", hoistedBenchLay, t.TempDir())
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(hoistedBenchLay): %v", err)
	}
	repUnhoist, err := ComputeDynamicCosts(cUnhoist, []LamProblem{
		{ID: "benchLdltUnhoisted", Tests: []LamTestCase{{In: []any{[]any{matToJSON(wls15A0)}, []any{vecToJSON(rhs15_0)}}, Out: []any{}}}},
		{ID: "benchLuUnhoisted", Tests: []LamTestCase{{In: []any{[]any{matToJSON(ns15A0)}, []any{vecToJSON(rhs15_0)}}, Out: []any{}}}},
	})
	if err != nil {
		t.Fatalf("ComputeDynamicCosts(unhoisted): %v", err)
	}
	repHoist, err := ComputeDynamicCosts(cHoist, []LamProblem{
		{ID: "benchLdltHoisted", Tests: []LamTestCase{{In: []any{[]any{matToJSON(wls15A0)}, []any{vecToJSON(rhs15_0)}}, Out: []any{}}}},
		{ID: "benchLuHoisted", Tests: []LamTestCase{{In: []any{[]any{matToJSON(ns15A0)}, []any{vecToJSON(rhs15_0)}}, Out: []any{}}}},
	})
	if err != nil {
		t.Fatalf("ComputeDynamicCosts(hoisted): %v", err)
	}
	wLdltOld := repUnhoist.ByProblem["benchLdltUnhoisted"].WDyn
	wLdltNew := repHoist.ByProblem["benchLdltHoisted"].WDyn
	wLuOld := repUnhoist.ByProblem["benchLuUnhoisted"].WDyn
	wLuNew := repHoist.ByProblem["benchLuHoisted"].WDyn
	t.Logf("15x15 F64 W_dyn: ldltSolve %.1f -> %.1f (%.2fx lower), luSolve %.1f -> %.1f (%.2fx lower)",
		wLdltOld, wLdltNew, wLdltOld/wLdltNew, wLuOld, wLuNew, wLuOld/wLuNew)
	if wLdltNew >= wLdltOld*0.60 {
		t.Fatalf("expected 15x15 F64 ldltSolve W_dyn to drop by >40%% after hoisting O(n^3) divisions, got %.1f -> %.1f", wLdltOld, wLdltNew)
	}
	if wLuNew >= wLuOld*0.85 {
		t.Fatalf("expected 15x15 F64 luSolve W_dyn to drop by >15%% after hoisting O(n^2) divisions, got %.1f -> %.1f", wLuOld, wLuNew)
	}

	// Verify `@grad` G4 Central-FD on batched `4x4` AND batched `15x15` (`ldltSolve` & `luSolve`) across all 4 backends!
	if HasCCompiler() {
		gradProbs := []LamProblem{
			{
				ID:  "batchLdlt4F64",
				Tol: 1e-6,
				Tests: []LamTestCase{
					{
						In:  []any{[]any{matToJSON(spd4A), matToJSON(indef4A)}, []any{vecToJSON(spd4B), vecToJSON(indef4B)}},
						Out: []any{vecToJSON(spd4X), vecToJSON(indef4X)},
					},
				},
			},
			{
				ID:  "batchLu4F64",
				Tol: 1e-6,
				Tests: []LamTestCase{
					{
						In:  []any{[]any{matToJSON(spd4A), matToJSON(pivSwap4A)}, []any{vecToJSON(spd4B), vecToJSON(pivSwap4B)}},
						Out: []any{vecToJSON(spd4X), vecToJSON(pivSwap4X)},
					},
				},
			},
			{
				ID:  "batchWlsLdlt15F64",
				Tol: 1e-6,
				Tests: []LamTestCase{
					{
						In:  []any{[]any{vecToJSON(sd0[:]), vecToJSON(sd1[:])}, []any{vecToJSON(rhs15_0), vecToJSON(rhs15_1)}},
						Out: []any{vecToJSON(wls15X0), vecToJSON(wls15X1)},
					},
				},
			},
			{
				ID:  "batchNonsymLu15F64",
				Tol: 1e-6,
				Tests: []LamTestCase{
					{
						In:  []any{[]any{vecToJSON(sd0[:]), vecToJSON(sd1[:])}, []any{vecToJSON(rhs15_0), vecToJSON(rhs15_1)}},
						Out: []any{vecToJSON(ns15X0), vecToJSON(ns15X1)},
					},
				},
			},
		}
		gRes, gErr := VerifyLamCorpusGrad(cLinalg, gradProbs, true, activeGradBackend())
		if gErr != nil {
			t.Fatalf("VerifyLamCorpusGrad(stdlib.linalg 4x4 & 15x15) failed: %v (res=%+v)", gErr, gRes)
		}
		for _, r := range gRes {
			t.Logf("G4 PASS %-20s activeCoords=%d medianRel=%.2e maxRel=%.2e",
				r.ProblemID, r.ActiveCoords, r.MedianRelErr, r.MaxRelErr)
		}
	}
}
