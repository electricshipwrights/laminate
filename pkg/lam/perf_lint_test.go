package lam

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func hasPerfCode(warnings []PerfWarning, code string) bool {
	for _, w := range warnings {
		if w.Code == code {
			return true
		}
	}
	return false
}

func filterPerfCode(warnings []PerfWarning, code string) []PerfWarning {
	var out []PerfWarning
	for _, w := range warnings {
		if w.Code == code {
			out = append(out, w)
		}
	}
	return out
}

func TestBundledExamplesZeroPerfWarnings(t *testing.T) {
	InitLamPrimitives()
	for _, relPath := range []string{
		"../../examples/geometry/geometry.lay",
		"../../examples/stencil3d/heat3d.lay",
	} {
		c, err := ast.LoadCorpusFile(relPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(%s): %v", relPath, err)
		}
		warnings, err := AnalyzeCorpusPerf(c)
		if err != nil {
			t.Fatalf("AnalyzeCorpusPerf(%s): %v", relPath, err)
		}
		if len(warnings) != 0 {
			var lines []string
			for _, w := range warnings {
				lines = append(lines, FormatPerfWarning(w))
			}
			t.Fatalf("expected 0 spurious performance warnings on %s, got %d:\n%s",
				relPath, len(warnings), strings.Join(lines, "\n"))
		}
	}
}

func TestPerfEagerSelect(t *testing.T) {
	InitLamPrimitives()

	// 1. Positive: Hydrodynamics mirror Green's function with single-use `val yPair = ...` & thread-uniform `ySym` HostCap.
	hydroSrc := `package hydro.green

case class Pt3(x: F32, y: F32, z: F32)

def greenKernel(p: Pt3, q: Pt3): F32 = {
  val dx = p.x - q.x
  val dy = p.y - q.y
  val dz = p.z - q.z
  val r = (dx * dx + dy * dy + dz * dz + 1e-6f).sqrt
  (-r).exp / r
}

kernel def panelInfluence[M, N](
  pts: Buf[Pt3, M],
  src: Buf[Pt3, N],
  ySym: Bool,
): Buf2D[F32, M, N] = {
  pts.tabulate2d(src) { (p, q) =>
    val direct = greenKernel(p, q)
    val qMirror = Pt3(q.x, -q.y, q.z)
    val yPair = greenKernel(p, qMirror)
    select(ySym, direct + yPair, direct)
  }
}
`
	cHydro, err := ast.ParseScalaLay(hydroSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay hydro: %v", err)
	}
	wHydro, err := AnalyzeCorpusPerf(cHydro)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf hydro: %v", err)
	}
	selWarnings := filterPerfCode(wHydro, PerfEagerSelect)
	if len(selWarnings) != 1 {
		t.Fatalf("expected 1 PERF_EAGER_SELECT warning on hydro, got %d: %+v", len(selWarnings), wHydro)
	}
	if !strings.Contains(selWarnings[0].Message, "condition is thread-uniform (zero warp divergence); replace 'select' with 'if (...) ... else ...' to skip untaken work") {
		t.Fatalf("expected thread-uniform guidance in PERF_EAGER_SELECT message, got: %s", selWarnings[0].Message)
	}

	// 2. Positive: Thread-uniform expression `cWale > 0.0f` and random buffer gather `lut(idx)` + multi-division thread-varying select.
	cfdSrc := `package cfd.les

kernel def eddyAndGather[N, M](
  gradMag: Buf[F32, N],
  indices: Buf[I32, N],
  lut:     Buf[F32, M],
  cWale:   F32,
  useLut:  Bool,
): Buf[F32, N] = {
  gradMag.view.zip(indices).map { (g, idx) =>
    val wale = (cWale * g).sqrt * (g / (g + 1.0f))
    val nu = select(cWale > 0.0f, wale, 0.0f)
    val corr = select(useLut, lut(idx), 0.0f)
    val lim = select(g > 1.0f, (1.0f / (g + 0.5f)) / (g + 1.5f), 0.0f)
    nu + corr + lim
  }.toBuf
}
`
	cCFD, err := ast.ParseScalaLay(cfdSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay cfd: %v", err)
	}
	wCFD, err := AnalyzeCorpusPerf(cCFD)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf cfd: %v", err)
	}
	cfdSel := filterPerfCode(wCFD, PerfEagerSelect)
	if len(cfdSel) != 3 {
		t.Fatalf("expected 3 PERF_EAGER_SELECT warnings on cfd, got %d: %+v", len(cfdSel), wCFD)
	}
	uniformCnt := 0
	for _, w := range cfdSel {
		if strings.Contains(w.Message, "condition is thread-uniform") {
			uniformCnt++
		}
	}
	if uniformCnt != 2 {
		t.Fatalf("expected 2 thread-uniform and 1 thread-varying select warning, got uniformCnt=%d: %+v", uniformCnt, cfdSel)
	}

	// 3. Negative: Clean idiomatic `if/else` for heavy arms and `select` for cheap ALU / shared values.
	cleanSrc := `package hydro.clean

case class Pt3(x: F32, y: F32, z: F32)

def greenKernel(p: Pt3, q: Pt3): F32 = {
  val dx = p.x - q.x
  val dy = p.y - q.y
  val dz = p.z - q.z
  val r = (dx * dx + dy * dy + dz * dz + 1e-6f).sqrt
  (-r).exp / r
}

kernel def panelInfluenceClean[M, N](
  pts: Buf[Pt3, M],
  src: Buf[Pt3, N],
  ySym: Bool,
): Buf2D[F32, M, N] = {
  pts.tabulate2d(src) { (p, q) =>
    val direct = greenKernel(p, q)
    val total = if (ySym) {
      direct + greenKernel(p, Pt3(q.x, -q.y, q.z))
    } else {
      direct
    }
    val clamped = select(total > 0.0f, total, 0.0f)
    val safeRecip = select(clamped > 1e-4f, 1.0f / clamped, 0.0f)
    safeRecip
  }
}
`
	cClean, err := ast.ParseScalaLay(cleanSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay clean: %v", err)
	}
	wClean, err := AnalyzeCorpusPerf(cClean)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf clean: %v", err)
	}
	if len(wClean) != 0 {
		t.Fatalf("expected 0 warnings on clean idiomatic select/if code, got: %+v", wClean)
	}
}

func TestPerfAffineGather(t *testing.T) {
	InitLamPrimitives()

	// Positive: manual `u(idx)` and `v(idx + 1)` / `v(idx - stride)` over `(0 until N)` and `zip(0 until N)` in @grad.
	badSrc := `package cfd.stencil

@grad
kernel def manualStencil[N](
  u: Buf[F32, N],
  v: Buf[F32, N],
  stride: I32,
): Buf[F32, N] = {
  val scaled = (0 until N).map { idx => u(idx) * 2.0f }.toBuf
  scaled.view.zip(0 until N).map { (s, idx) =>
    s + 0.5f * (v(idx + 1) - v(idx - stride))
  }.toBuf
}
`
	cBad, err := ast.ParseScalaLay(badSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay badStencil: %v", err)
	}
	wBad, err := AnalyzeCorpusPerf(cBad)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf badStencil: %v", err)
	}
	gathers := filterPerfCode(wBad, PerfAffineGather)
	if len(gathers) != 3 {
		t.Fatalf("expected 3 PERF_AFFINE_GATHER warnings (u(idx), v(idx+1), v(idx-stride)), got %d: %+v", len(gathers), wBad)
	}
	sawViewHint := false
	sawShiftHint := false
	for _, w := range gathers {
		if strings.Contains(w.Message, "u.view") {
			sawViewHint = true
		}
		if strings.Contains(w.Message, "v.view.shift3d") {
			sawShiftHint = true
		}
		if !strings.Contains(w.Message, "scatterAdd") {
			t.Fatalf("expected @grad scatterAdd AD penalty note in warning, got: %s", w.Message)
		}
	}
	if !sawViewHint || !sawShiftHint {
		t.Fatalf("expected both u.view and v.view.shift3d hints, got: %+v", gathers)
	}

	// Negative: clean `shift3d` + genuine unstructured `u(nbr(idx))` + cross-dimension `lut(idx)` + reversal `u(N - 1 - idx)`.
	cleanSrc := `package cfd.clean_gather

kernel def validGathers[N, M](
  u:    Buf[F32, N],
  nbrs: Buf[I32, N],
  lut:  Buf[F32, M],
  dims: (I32, I32, I32),
): Buf[F32, N] = {
  val up = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
  u.view.zip(up).zip(nbrs).zip(0 until N).map { (uun, idx) =>
    val ((u0, uPlus), nbrIdx) = uun
    u0 + uPlus + u(nbrIdx) + lut(idx) + u(N - 1 - idx)
  }.toBuf
}
`
	cClean, err := ast.ParseScalaLay(cleanSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay validGathers: %v", err)
	}
	wClean, err := AnalyzeCorpusPerf(cClean)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf validGathers: %v", err)
	}
	if hasPerfCode(wClean, PerfAffineGather) {
		t.Fatalf("expected 0 PERF_AFFINE_GATHER warnings on unstructured/cross-dim/reversal gathers, got: %+v", wClean)
	}
}

func TestPerfLoopInvariantStage(t *testing.T) {
	InitLamPrimitives()

	// Positive: `tabulate2d` inside `Solver.converge` and `map` inside `Solver.evolve` with zero state dependency.
	badSrc := `package hydro.iter

kernel def unhoistedConverge[N](
  pts:  Buf[F64, N],
  rhs0: Buf[F64, N],
): Buf[F64, N] = {
  Solver.converge(rhs0, 1e-8d, 10) { x =>
    val aMat = pts.tabulate2d(pts) { (p, q) =>
      val d = p - q
      1.0d / (d * d + 1.0d)
    }
    val xNext = x.zip(pts).map { (xi, p) => 0.5d * xi + 0.1d * p }.toBuf
    val diff = xNext.view.zip(x).map { (a, b) => (a - b) * (a - b) }.sum.sqrt
    val _ = aMat(0, 0)
    (xNext, diff)
  }
}

kernel def unhoistedEvolve[N](
  u0:    Buf[F32, N],
  xGrid: Buf[F32, N],
  steps: I32,
): Buf[F32, N] = {
  Solver.evolve(u0, steps, 2) { u =>
    val forcing = xGrid.map { x => x.sin * 0.01f }
    u.view.zip(forcing).map { (ui, f) => ui + f }.toBuf
  }
}
`
	cBad, err := ast.ParseScalaLay(badSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay unhoisted: %v", err)
	}
	wBad, err := AnalyzeCorpusPerf(cBad)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf unhoisted: %v", err)
	}
	inv := filterPerfCode(wBad, PerfLoopInvariantStage)
	if len(inv) != 2 {
		t.Fatalf("expected 2 PERF_LOOP_INVARIANT_STAGE warnings, got %d: %+v", len(inv), wBad)
	}
	sawTab := false
	sawEvolveMap := false
	for _, w := range inv {
		if w.KernelOrMethod == "unhoistedConverge" && strings.Contains(w.Message, "'tabulate2d' (dim N x N)") && strings.Contains(w.Message, "Solver.converge") {
			sawTab = true
		}
		if w.KernelOrMethod == "unhoistedEvolve" && strings.Contains(w.Message, "'map' (dim N)") && strings.Contains(w.Message, "Solver.evolve") {
			sawEvolveMap = true
		}
	}
	if !sawTab || !sawEvolveMap {
		t.Fatalf("missing expected loop-invariant stage details: %+v", inv)
	}

	// Negative: stages hoisted outside `Solver.converge` / `Solver.evolve`.
	cleanSrc := `package hydro.iter_clean

kernel def hoistedEvolve[N](
  u0:    Buf[F32, N],
  xGrid: Buf[F32, N],
  steps: I32,
): Buf[F32, N] = {
  val forcing = xGrid.map { x => x.sin * 0.01f }
  Solver.evolve(u0, steps, 2) { u =>
    u.view.zip(forcing).map { (ui, f) => ui + f }.toBuf
  }
}
`
	cClean, err := ast.ParseScalaLay(cleanSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay hoisted: %v", err)
	}
	wClean, err := AnalyzeCorpusPerf(cClean)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf hoisted: %v", err)
	}
	if len(wClean) != 0 {
		t.Fatalf("expected 0 warnings on hoisted evolve kernel, got: %+v", wClean)
	}
}

func TestPerfUnusedStage(t *testing.T) {
	InitLamPrimitives()

	// Positive: `val (mu, _, sigmaFS) = solveRankineCore(...)` discarding an inner `Solver.luSolve` and `.toBuf`!
	badSrc := `package hydro.rankine

def solveRankineCore[N](
  aMat: Buf2D[F64, N, N],
  rhs1: Buf[F64, N],
  rhs2: Buf[F64, N],
): (Buf[F64, N], Buf[F64, N], F64) = {
  val mu = Solver.luSolve(aMat, rhs1)
  val unusedEta = Solver.luSolve(aMat, rhs2)
  val sigmaFS = mu.view.map { x => x * x }.sum
  (mu, unusedEta, sigmaFS)
}

kernel def waveResistance[N](
  aMat: Buf2D[F64, N, N],
  rhs1: Buf[F64, N],
  rhs2: Buf[F64, N],
): (Buf[F64, N], F64) = {
  val (mu, _, sigmaFS) = solveRankineCore(aMat, rhs1, rhs2)
  val deadBuf = mu.map { x => x * 3.0d }
  val _ = 0
  (mu, sigmaFS)
}
`
	// Wait: `deadBuf` is an unused local val in `waveResistance` AND `unusedEta` is discarded via `_`!
	cBad, err := ast.ParseScalaLay(badSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay rankine: %v", err)
	}
	wBad, err := AnalyzeCorpusPerf(cBad)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf rankine: %v", err)
	}
	unused := filterPerfCode(wBad, PerfUnusedStage)
	if len(unused) != 2 {
		t.Fatalf("expected 2 PERF_UNUSED_STAGE warnings (Solver.luSolve and map), got %d: %+v", len(unused), wBad)
	}
	sawLu := false
	sawMap := false
	for _, w := range unused {
		if strings.Contains(w.Message, "Solver.luSolve") && strings.Contains(w.Message, "solveRankineCore") {
			sawLu = true
		}
		if strings.Contains(w.Message, "'map'") {
			sawMap = true
		}
	}
	if !sawLu || !sawMap {
		t.Fatalf("expected unused Solver.luSolve (in solveRankineCore) and unused map warnings, got: %+v", unused)
	}
}

func TestPerfF32SubULPTol(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()

	// Companion `.lam` with untyped Newton solver `< 1e-12` + safe `.max(1e-12)` + safe `rSq > 1e-24` + safe div guard.
	lamSrc := `package hydro.dispersion

import stdlib.math.*

extension (x: Float) {
  def absVal = select(x < 0.0, -x, x)
}

def solveDispersionNewton(omegaSqOverG, h) = {
  val k0 = omegaSqOverG.max(1e-12)
  (0 until 8).foldLeft(k0) { (k, _) =>
    val kh = (k * h).min(20.0)
    val e2 = (-2.0 * kh).exp
    val tanhKH = (1.0 - e2) / (1.0 + e2)
    val f = k * tanhKH - omegaSqOverG
    val sech2 = 1.0 - tanhKH * tanhKH
    val fp = tanhKH + k * h * sech2
    if (f.absVal < 1e-12) k else k - f / fp.max(1e-12)
  }
}

def safeInvDist(dx, dy) = {
  val rSq = dx * dx + dy * dy
  val dyAbs = dy.absVal
  val slope = select(dyAbs > 1e-12, dx / dy, 0.0)
  if (rSq > 1e-24) 1.0 / rSq.sqrt + 0.0 * slope else 0.0
}
`
	layF32Src := `package hydro.dispersion

kernel def dispersionF32[N](w2g: Buf[F32, N], h: F32): Buf[F32, N] = {
  w2g.map { w =>
    solveDispersionNewton(w, h) + safeInvDist(w, h)
  }
}
`
	lamPath := filepath.Join(tmpDir, "dispersion.lam")
	layPath := filepath.Join(tmpDir, "dispersion.lay")
	if err := os.WriteFile(lamPath, []byte(lamSrc), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(layPath, []byte(layF32Src), 0644); err != nil {
		t.Fatal(err)
	}

	cF32, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile dispersion F32: %v", err)
	}
	wF32, err := AnalyzeCorpusPerf(cF32)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf dispersion F32: %v", err)
	}
	tolWarnings := filterPerfCode(wF32, PerfF32SubULPTol)
	if len(tolWarnings) != 1 {
		t.Fatalf("expected exactly 1 PERF_F32_SUB_ULP_TOL warning (only on f.absVal < 1e-12, 0 on max(1e-12)/rSq>1e-24/dyAbs>1e-12), got %d: %+v",
			len(tolWarnings), wF32)
	}
	msg := tolWarnings[0].Message
	if !strings.Contains(msg, "1e-12") || !strings.Contains(msg, "dispersion.lam") || !strings.Contains(msg, "dispersion.lay") {
		t.Fatalf("expected dual .lam and .lay spans in PERF_F32_SUB_ULP_TOL message, got: %s", msg)
	}

	// Negative: specializing the EXACT same `.lam` solver at `F64` produces 0 warnings!
	layF64Src := `package hydro.dispersion

kernel def dispersionF64[N](w2g: Buf[F64, N], h: F64): Buf[F64, N] = {
  w2g.map { w =>
    solveDispersionNewton(w, h) + safeInvDist(w, h)
  }
}
`
	if err := os.WriteFile(layPath, []byte(layF64Src), 0644); err != nil {
		t.Fatal(err)
	}
	cF64, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile dispersion F64: %v", err)
	}
	wF64, err := AnalyzeCorpusPerf(cF64)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf dispersion F64: %v", err)
	}
	if len(wF64) != 0 {
		t.Fatalf("expected 0 warnings when specialized at F64, got: %+v", wF64)
	}
}

func TestPerfUnfusedSiblingStages(t *testing.T) {
	InitLamPrimitives()

	// Positive: 3 independent 1D `.toBuf` gradient passes reading shared buffer `u` over `[N]`.
	unfusedSrc := `package cfd.grad3d

kernel def unfusedGradients[N](
  u:    Buf[F32, N],
  dims: (I32, I32, I32),
): (Buf[F32, N], Buf[F32, N], Buf[F32, N]) = {
  val gx = u.view.zip(u.shift3d(dims, (1, 0, 0), Halo.Periodic)).map { (a, b) => b - a }.toBuf
  val gy = u.view.zip(u.shift3d(dims, (0, 1, 0), Halo.Periodic)).map { (a, b) => b - a }.toBuf
  val gz = u.view.zip(u.shift3d(dims, (0, 0, 1), Halo.Periodic)).map { (a, b) => b - a }.toBuf
  (gx, gy, gz)
}
`
	cUnfused, err := ast.ParseScalaLay(unfusedSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay unfused: %v", err)
	}
	wUnfused, err := AnalyzeCorpusPerf(cUnfused)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf unfused: %v", err)
	}
	sib := filterPerfCode(wUnfused, PerfUnfusedSiblingStages)
	if len(sib) != 1 {
		t.Fatalf("expected 1 grouped PERF_UNFUSED_SIBLING_STAGES warning, got %d: %+v", len(sib), wUnfused)
	}
	if !strings.Contains(sib[0].Message, "3 independent 1D stages") || !strings.Contains(sib[0].Message, "unzipToBuf") || !strings.Contains(sib[0].Message, "[u]") {
		t.Fatalf("unexpected PERF_UNFUSED_SIBLING_STAGES message: %s", sib[0].Message)
	}

	// Negative 1: Fused `.unzipToBuf` AND Negative 2: Two `.map` stages over `u` separated by `tot = sq.sum` host dependency!
	cleanSrc := `package cfd.grad3d_clean

kernel def fusedGradients[N](
  u:    Buf[F32, N],
  dims: (I32, I32, I32),
): (Buf[F32, N], Buf[F32, N], Buf[F32, N]) = {
  val px = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
  val py = u.shift3d(dims, (0, 1, 0), Halo.Periodic)
  val pz = u.shift3d(dims, (0, 0, 1), Halo.Periodic)
  u.view.zip(px).zip(py).zip(pz).map { (uxy, z) =>
    val ((c, x), y) = uxy
    (x - c, y - c, z - c)
  }.unzipToBuf
}

kernel def dependentNormalize[N](u: Buf[F32, N]): (Buf[F32, N], Buf[F32, N]) = {
  val sq = u.map { x => x * x }
  val energy = sq.sum + 1.0f
  val normed = u.map { x => x / energy }
  (sq, normed)
}
`
	cClean, err := ast.ParseScalaLay(cleanSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay clean: %v", err)
	}
	wClean, err := AnalyzeCorpusPerf(cClean)
	if err != nil {
		t.Fatalf("AnalyzeCorpusPerf clean: %v", err)
	}
	if len(wClean) != 0 {
		t.Fatalf("expected 0 warnings on fused unzipToBuf and reduction-dependent stages, got: %+v", wClean)
	}
}

func TestProblemPerfBudgetsMaxDispatchesAndMaxWDyn(t *testing.T) {
	InitLamPrimitives()

	src := `package bench.gates

kernel def twoStageScale[N](u: Buf[F32, N]): Buf[F32, N] = {
  val a = u.map { x => x * 2.0f + 1.0f }
  a.map { y => y * 0.5f }
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}

	tc := LamTestCase{
		In:  []any{[]any{1.0, 2.0, 3.0, 4.0}},
		Out: []any{1.5, 2.5, 3.5, 4.5},
	}

	// 1. Within both budgets (2 dispatches, W_dyn = 3.0):
	passProbs := []LamProblem{{
		ID:            "twoStageScale",
		MaxDispatches: 2,
		MaxWDyn:       3.5,
		Tests:         []LamTestCase{tc},
	}}
	resPass, err := VerifyLamCorpus(c, passProbs, true, "vm")
	if err != nil {
		t.Fatalf("expected budget check to pass, got error: %v (results=%+v)", err, resPass)
	}
	if len(resPass) != 1 || !resPass[0].HasPerfGate || resPass[0].MeanDispatches != 2.0 || resPass[0].WDyn != 3.0 {
		t.Fatalf("unexpected passing LamResult: %+v", resPass)
	}

	// 2. Exceeds max_dispatches (max=2 > 1):
	failDispProbs := []LamProblem{{
		ID:            "twoStageScale",
		MaxDispatches: 1,
		MaxWDyn:       10.0,
		Tests:         []LamTestCase{tc},
	}}
	resDisp, err := VerifyLamCorpus(c, failDispProbs, true, "vm")
	if err == nil || !strings.Contains(err.Error(), "max dispatches/call = 2 (mean 2.0) exceeds max_dispatches = 1") {
		t.Fatalf("expected max_dispatches failure, got err=%v res=%+v", err, resDisp)
	}

	// 3. Exceeds max_w_dyn (3.00 > 2.5):
	failWDynProbs := []LamProblem{{
		ID:            "twoStageScale",
		MaxDispatches: 2,
		MaxWDyn:       2.5,
		Tests:         []LamTestCase{tc},
	}}
	resWDyn, err := VerifyLamCorpus(c, failWDynProbs, true, "vm")
	if err == nil || !strings.Contains(err.Error(), "W_dyn = 3.00 exceeds max_w_dyn = 2.5") {
		t.Fatalf("expected max_w_dyn failure, got err=%v res=%+v", err, resWDyn)
	}

	// 4. Rejects negative max_dispatches / max_w_dyn:
	if _, err := VerifyLamCorpus(c, []LamProblem{{ID: "twoStageScale", MaxDispatches: -1, Tests: []LamTestCase{tc}}}, false, "vm"); err == nil {
		t.Fatalf("expected negative max_dispatches to fail validation")
	}
	if _, err := VerifyLamCorpus(c, []LamProblem{{ID: "twoStageScale", MaxWDyn: -0.1, Tests: []LamTestCase{tc}}}, false, "vm"); err == nil {
		t.Fatalf("expected negative max_w_dyn to fail validation")
	}
}

func TestPR57ReviewRegressions(t *testing.T) {
	InitLamPrimitives()

	t.Run("finding1_tuple_exclusivity_and_helper_no_double_count", func(t *testing.T) {
		src := `package review.f1

def oneDivTupleHelper(x: F32): F32 = {
  val (a, b) = (1.0f / (x + 1.0f), x)
  a + b
}

kernel def noFalsePositives[N](u: Buf[F32, N], flag: Bool): Buf[F32, N] = {
  u.map { x =>
    // 1a: Helper has only 1 division; must NOT double-count tuple rhs to 2 divisions.
    val h = select(flag, oneDivTupleHelper(x), 0.0f)
    // 1b: Shared tuple where sibling 'b' is consumed outside the select arm via 'r + b'.
    val (a, b) = (x.sin, x.cos)
    val c = a + 1.0f
    val r = select(flag, c, 0.0f)
    h + r + b
  }
}

kernel def exclusiveTupleConeDetected[N](u: Buf[F32, N], flag: Bool): Buf[F32, N] = {
  u.map { x =>
    val (a, _) = (x.sin, x.cos)
    val c = a + 1.0f
    select(flag, c, 0.0f)
  }
}
`
		c, err := ast.ParseScalaLay(src)
		if err != nil {
			t.Fatalf("ParseScalaLay: %v", err)
		}
		ws, err := AnalyzeCorpusPerf(c)
		if err != nil {
			t.Fatalf("AnalyzeCorpusPerf: %v", err)
		}
		if len(ws) != 1 || ws[0].Code != PerfEagerSelect || ws[0].KernelOrMethod != "exclusiveTupleConeDetected" {
			t.Fatalf("expected exactly 1 PERF_EAGER_SELECT on exclusiveTupleConeDetected (0 on noFalsePositives), got: %+v", ws)
		}
	})

	t.Run("finding2_affine_gather_nested_blocks_and_shadowing", func(t *testing.T) {
		src := `package review.f2

kernel def dynamicInnerLoopsAndShadowing[N](u: Buf[F32, N], ks: Arr[I32, 4], flag: Bool): Buf[F32, N] = {
  (0 until N).map { idx =>
    val s1 = ks.foldLeft(0.0f) { (acc, k) =>
      acc + u((idx + k) % 4)
    }
    val s2 = ks.foldLeft(0.0f) { (acc, k) =>
      acc + u(idx + k)
    }
    val s3 = ks.foldLeft(0.0f) { (acc, idx) =>
      acc + u(idx)
    }
    val s4 = if (flag) {
      val off = (idx * 3) % 4
      u(idx + off)
    } else {
      0.0f
    }
    s1 + s2 + s3 + s4
  }.toBuf
}

kernel def trueAffineInsideIfBranch[N](u: Buf[F32, N]): Buf[F32, N] = {
  (0 until N).map { idx =>
    if (idx > 0) {
      val prev = idx - 1
      u(prev)
    } else {
      0.0f
    }
  }.toBuf
}
`
		c, err := ast.ParseScalaLay(src)
		if err != nil {
			t.Fatalf("ParseScalaLay: %v", err)
		}
		ws, err := AnalyzeCorpusPerf(c)
		if err != nil {
			t.Fatalf("AnalyzeCorpusPerf: %v", err)
		}
		aff := filterPerfCode(ws, PerfAffineGather)
		if len(aff) != 1 || aff[0].KernelOrMethod != "trueAffineInsideIfBranch" {
			t.Fatalf("expected 0 PERF_AFFINE_GATHER on dynamicInnerLoopsAndShadowing and 1 on trueAffineInsideIfBranch, got: %+v", aff)
		}
	})

	t.Run("finding3_case_class_fields_arity_and_receiver_resolution", func(t *testing.T) {
		tmpDir := t.TempDir()
		lamSrc := `package review.f3

case class Panel(x, area)
case class HeavyTri(a, b, c) {
  def area = (a * a + b * b + c * c).sqrt
  def eval(s, t) = (a * s + b * t).sin
}
case class LightBox(w) {
  def eval(s) = w * s
}

def untypedFieldSelect(cond, p) = select(cond, p.area, 0.0)
`
		laySrc := `package review.f3

case class Panel(x: F32, area: F32)
case class HeavyTri(a: F32, b: F32, c: F32)
case class LightBox(w: F32)

kernel def fieldAndOverloadClean[N](u: Buf[F32, N], flag: Bool): Buf[F32, N] = {
  val tri = HeavyTri(1.0f, 2.0f, 3.0f)
  val keepHeavyAlive = tri.area + tri.eval(1.0f, 2.0f)
  u.map { x =>
    val p = Panel(x, x * 2.0f)
    val box = LightBox(x)
    val f1 = select(flag, p.area, 0.0f)
    val f2 = untypedFieldSelect(flag, p)
    val f3 = select(flag, box.eval(2.0f), 0.0f)
    f1 + f2 + f3 + keepHeavyAlive * 0.0f
  }
}
`
		if err := os.WriteFile(filepath.Join(tmpDir, "f3.lam"), []byte(lamSrc), 0644); err != nil {
			t.Fatal(err)
		}
		layPath := filepath.Join(tmpDir, "f3.lay")
		if err := os.WriteFile(layPath, []byte(laySrc), 0644); err != nil {
			t.Fatal(err)
		}
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		ws, err := AnalyzeCorpusPerf(c)
		if err != nil {
			t.Fatalf("AnalyzeCorpusPerf: %v", err)
		}
		if len(ws) != 0 {
			t.Fatalf("expected 0 warnings on struct field reads and distinct-arity/receiver methods, got: %+v", ws)
		}
	})

	t.Run("finding4_and_5_and_nit4_sub_ulp_pruning_span_and_shadowing", func(t *testing.T) {
		tmpDir := t.TempDir()
		lamSrc := `package review.f45

extension (x: Float) {
  def absVal = select(x < 0.0, -x, x)
}

def checkPassedTol(err, tol) = err.absVal < tol
`
		laySrc := `package review.f45

// Unused generic .lay helper with explicit F32 sub-ULP comparison: must be pruned with 0 warnings!
def unusedGenericTol[T: Float](x: T, y: F32): Bool = (y - 1.0f).absVal < 1e-12f

kernel def callerLiteralTol[N](u: Buf[F32, N]): Buf[F32, N] = {
  val rSq = 4.0f
  // Outer binding 'v' looks squared, but lambda parameter 'v' shadows it:
  val v = rSq * rSq
  u.map { v =>
    val conv = checkPassedTol(v - 1.0f, 1e-12)
    val direct = v < 1e-24f && (v - 0.5f).absVal < 1e-12f
    if (conv || direct) 1.0f else (v + 0.0f)
  }
}
`
		if err := os.WriteFile(filepath.Join(tmpDir, "f45.lam"), []byte(lamSrc), 0644); err != nil {
			t.Fatal(err)
		}
		layPath := filepath.Join(tmpDir, "f45.lay")
		if err := os.WriteFile(layPath, []byte(laySrc), 0644); err != nil {
			t.Fatal(err)
		}
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		ws, err := AnalyzeCorpusPerf(c)
		if err != nil {
			t.Fatalf("AnalyzeCorpusPerf: %v", err)
		}
		sub := filterPerfCode(ws, PerfF32SubULPTol)
		// Expect:
		//   - 0 from unusedGenericTol
		//   - 1 from checkPassedTol(v - 1.0f, 1e-12) (with NO "defined in .lam" misattribution!)
		//   - 1 from (v - 0.5f).abs < 1e-12f (and 0 from v < 1e-24f underflow floor, even though outer 'v' was squared!)
		if len(sub) != 2 {
			t.Fatalf("expected exactly 2 PERF_F32_SUB_ULP_TOL warnings, got %d: %+v", len(sub), ws)
		}
		for _, w := range sub {
			if w.KernelOrMethod == "unusedGenericTol" {
				t.Fatalf("unused generic .lay helper should have been pruned, got: %+v", w)
			}
			if strings.Contains(w.Message, "defined in .lam") || strings.Contains(w.Message, "f45.lam") {
				t.Fatalf("literal passed from .lay into .lam must not claim it was defined in .lam: %+v", w)
			}
		}
	})

	t.Run("finding6_fault_only_and_per_test_max_dispatches", func(t *testing.T) {
		src := `package review.f6

kernel def branchedStages[N](u: Buf[F32, N], multiPass: Bool): Buf[F32, N] = {
  if (multiPass) {
    val a = u.map { x => x.sqrt * 2.0f }
    val b = a.map { x => x + 1.0f }
    b.map { x => x * 0.5f }
  } else {
    u.map { x => x.sqrt + 0.5f }
  }
}
`
		c, err := ast.ParseScalaLay(src)
		if err != nil {
			t.Fatalf("ParseScalaLay: %v", err)
		}

		// 6a: Fault-only problem with max_w_dyn or max_dispatches must fail clearly, NOT silently pass!
		faultOnlyProb := []LamProblem{{
			ID:      "branchedStages",
			MaxWDyn: 10.0,
			Tests: []LamTestCase{{
				In:    []any{[]any{-1.0, 4.0}, false},
				Fault: "FAULT_DOMAIN",
			}},
		}}
		if _, err := VerifyLamCorpus(c, faultOnlyProb, true, "vm"); err == nil || !strings.Contains(err.Error(), "requires at least one non-faulting test case") {
			t.Fatalf("expected fault-only max_w_dyn problem to fail clearly, got err=%v", err)
		}

		faultOnlyDispProb := []LamProblem{{
			ID:            "branchedStages",
			MaxDispatches: 5,
			Tests: []LamTestCase{{
				In:    []any{[]any{-1.0, 4.0}, false},
				Fault: "FAULT_DOMAIN",
			}},
		}}
		if _, err := VerifyLamCorpus(c, faultOnlyDispProb, true, "vm"); err == nil || !strings.Contains(err.Error(), "requires at least one non-faulting test case") {
			t.Fatalf("expected fault-only max_dispatches problem to fail clearly, got err=%v", err)
		}

		// 6b: Test #1 runs 1 dispatch, Test #2 runs 3 dispatches -> mean is 2.0, max is 3.
		// Setting max_dispatches = 2 MUST fail against per-test max = 3!
		mixedTests := []LamTestCase{
			{
				In:  []any{[]any{1.0, 4.0}, false},
				Out: []any{1.5, 2.5},
			},
			{
				In:  []any{[]any{1.0, 4.0}, true},
				Out: []any{1.5, 2.5},
			},
		}
		if _, err := VerifyLamCorpus(c, []LamProblem{{
			ID:            "branchedStages",
			MaxDispatches: 2,
			Tests:         mixedTests,
		}}, true, "vm"); err == nil || !strings.Contains(err.Error(), "max dispatches/call = 3 (mean 2.0) exceeds max_dispatches = 2") {
			t.Fatalf("expected per-test max dispatches (3 > 2) to fail despite mean 2.0, got err=%v", err)
		}
		if _, err := VerifyLamCorpus(c, []LamProblem{{
			ID:            "branchedStages",
			MaxDispatches: 3,
			Tests:         mixedTests,
		}}, true, "vm"); err != nil {
			t.Fatalf("expected max_dispatches = 3 to pass, got err=%v", err)
		}
	})

	t.Run("nits2_and_3_const_select_cond_and_mixed_uniform_varying_callsites", func(t *testing.T) {
		tmpDir := t.TempDir()
		lamSrc := `package review.nits

def gatedWave(flag, x) = select(flag, x.sin, 0.0)
`
		laySrc := `package review.nits

kernel def mixedCallSites[N](u: Buf[F32, N], uniformFlag: Bool): Buf[F32, N] = {
  u.map { x =>
    // Nit 2: compile-time constant condition (1 < 2) is folded at compile time -> 0 warning!
    val cFolded = 1 < 2
    val folded = select(cFolded, (x * 3.0f).cos, 0.0f)
    // Nit 3: gatedWave called FIRST with uniformFlag, THEN with thread-varying (x > 0.0f):
    // must NOT claim condition is globally thread-uniform!
    val u1 = gatedWave(uniformFlag, x)
    val v2 = gatedWave(x > 0.0f, x)
    folded + u1 + v2
  }
}
`
		if err := os.WriteFile(filepath.Join(tmpDir, "nits.lam"), []byte(lamSrc), 0644); err != nil {
			t.Fatal(err)
		}
		layPath := filepath.Join(tmpDir, "nits.lay")
		if err := os.WriteFile(layPath, []byte(laySrc), 0644); err != nil {
			t.Fatal(err)
		}
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		ws, err := AnalyzeCorpusPerf(c)
		if err != nil {
			t.Fatalf("AnalyzeCorpusPerf: %v", err)
		}
		if len(ws) != 1 || ws[0].Code != PerfEagerSelect {
			t.Fatalf("expected exactly 1 PERF_EAGER_SELECT (only on gatedWave, 0 on constant condition), got: %+v", ws)
		}
		if strings.Contains(ws[0].Message, "thread-uniform") {
			t.Fatalf("expected mixed uniform+varying helper call sites NOT to claim thread-uniformity, got: %s", ws[0].Message)
		}
	})
}
