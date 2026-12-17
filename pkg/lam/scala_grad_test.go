package lam

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func activeGradBackend() string {
	if HasCCompiler() && HasMetalDevice() {
		return "all"
	}
	if HasCCompiler() {
		return "c-emu"
	}
	return "vm"
}

func writeScalaPackageFiles(t *testing.T, dir, stem, lamSrc, laySrc string) string {
	t.Helper()
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	if lamSrc != "" {
		if err := os.WriteFile(filepath.Join(dir, stem+".lam"), []byte(lamSrc), 0644); err != nil {
			t.Fatal(err)
		}
	}
	layPath := filepath.Join(dir, stem+".lay")
	if err := os.WriteFile(layPath, []byte(laySrc), 0644); err != nil {
		t.Fatal(err)
	}
	return layPath
}

// 1. `froude.lam` + `froude.lay` shared-tape `Dual2` assembly (`quad1Img.fwd` + two `quad1Img.bwd` calls +
// `gb.dot(...)` + `FacePair` / `FacePair.Cot` + omitted `active: Bool` + `F64`-widening `Grad.dot`).
func TestScalaGradFroudeSharedTapeDual2AndMixedStructCot(t *testing.T) {
	tmpDir := t.TempDir()
	lamSrc := `
package hydro.froude

case class Vec3(x, y, z) {
  def +(o) = Vec3(x + o.x, y + o.y, z + o.z)
  def -(o) = Vec3(x - o.x, y - o.y, z - o.z)
  def scale(s) = Vec3(x * s, y * s, z * s)
  def dot(o) = x * o.x + y * o.y + z * o.z
}

case class Dual2(v, d0, d1)
case class FacePair(left, right, area, normal)

def quadInfluence(pt, face, active) = {
  val diff = pt - face.normal.scale(0.25)
  val r2 = diff.dot(diff) + 0.2
  val invR = 1.0 / r2.sqrt
  val src = face.area * invR
  val dip = face.area * diff.dot(face.normal) * invR * invR * invR
  select(active, (src, dip), (0.0, 0.0))
}
`
	laySrc := `
package hydro.froude

case class FacePair(left: I32, right: I32, area: F32, normal: Vec3[F32])

@grad
def quad1Img(pt: Vec3[F32], face: FacePair, active: Bool): (F32, F32) =
  quadInfluence(pt, face, active)

kernel def bodyDual2[M, N](
  pts:   Buf[Dual2[Vec3[F32]], M],
  faces: Buf[Dual2[FacePair], N],
): Buf2D[(Dual2[F32], Dual2[F32]), M, N] = {
  pts.tabulate2d(faces) { (pt, f) =>
    val ((b, c), tape) = quad1Img.fwd(pt.v, f.v, active = true)
    val gb = quad1Img.bwd(tape, (1.0f, 0.0f))
    val gc = quad1Img.bwd(tape, (0.0f, 1.0f))
    (
      Dual2(b, gb.dot(pt.d0, f.d0), gb.dot(pt.d1, f.d1)),
      Dual2(c, gc.dot(pt.d0, f.d0), gc.dot(pt.d1, f.d1)),
    )
  }
}

@grad
def mixedPrecEnergy(pt: Vec3[F32], face: FacePair, kWave: F64, tag: I32): F64 = {
  val (b, c) = quadInfluence(pt, face, tag > 0)
  b.toF64 * kWave + c.toF64 * (kWave * kWave)
}

@grad
kernel def mixedPrecKernel(pt: Vec3[F32], face: FacePair, kWave: F64, tag: I32): F64 =
  mixedPrecEnergy(pt, face, kWave, tag)

kernel def mixedPrecDirectional(
  pt: Vec3[F32], dPt: Vec3[F32],
  face: FacePair, dFace: FacePair,
  kWave: F64, dKWave: F64,
): F64 = {
  val g = mixedPrecEnergy.vjp(pt, face, kWave, 1)(1.0d)
  g.dot(dPt, dFace, dKWave)
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "froude", lamSrc, laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile failed: %v", err)
	}

	// Verify `bodyDual2` across all 4 backends (`VM`, `TargetC`, `TargetCEmu`, `TargetMetal`)
	// AND verify that `Dual2.{d0, d1}` match directional central finite differences of `quad1Img`!
	km := c.KernelMap()
	dualPlan, err := LowerLayKernel(c, km["bodyDual2"])
	if err != nil {
		t.Fatalf("LowerLayKernel(bodyDual2): %v", err)
	}

	vecSh := c.ShapeMap()["Vec3"]
	_ = vecSh
	// Use JSON specialization via `VerifyLamCorpus` + `VerifyLamCorpusGrad`!
	probs := []LamProblem{
		{
			ID:  "bodyDual2",
			Tol: 2e-5,
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{
							map[string]any{
								"v":  map[string]any{"x": 0.6, "y": -0.3, "z": 0.8},
								"d0": map[string]any{"x": 1.0, "y": 0.2, "z": -0.5},
								"d1": map[string]any{"x": -0.4, "y": 0.9, "z": 0.3},
							},
							map[string]any{
								"v":  map[string]any{"x": -0.5, "y": 0.7, "z": 0.4},
								"d0": map[string]any{"x": 0.3, "y": -0.8, "z": 0.6},
								"d1": map[string]any{"x": 0.7, "y": 0.1, "z": -0.2},
							},
						},
						[]any{
							map[string]any{
								"v":  map[string]any{"left": 1.0, "right": 2.0, "area": 1.4, "normal": map[string]any{"x": 0.0, "y": 0.0, "z": 1.0}},
								"d0": map[string]any{"left": 9.0, "right": 7.0, "area": 0.25, "normal": map[string]any{"x": 0.1, "y": -0.2, "z": 0.05}},
								"d1": map[string]any{"left": 3.0, "right": 4.0, "area": -0.15, "normal": map[string]any{"x": -0.3, "y": 0.1, "z": 0.2}},
							},
						},
					},
					Out: []any{},
				},
			},
		},
		{
			ID:  "mixedPrecKernel",
			Tol: 2e-5,
			Tests: []LamTestCase{
				{
					In: []any{
						map[string]any{"x": 0.45, "y": -0.35, "z": 0.9},
						map[string]any{"left": 2.0, "right": 5.0, "area": 1.25, "normal": map[string]any{"x": 0.1, "y": -0.2, "z": 0.95}},
						1.35,
						2.0,
					},
					Out: []any{},
				},
			},
		},
	}

	backend := activeGradBackend()
	t.Logf("HasMetalDevice=%v, activeGradBackend=%s", HasMetalDevice(), backend)
	inVals, _, _, _, err := SpecializeKernelFromJSON(c, km["bodyDual2"], probs[0].Tests[0].In, probs[0].Tests[0].Out)
	if err != nil {
		t.Fatalf("SpecializeKernelFromJSON(bodyDual2): %v", err)
	}
	outs := runScalaLay4Backends(t, dualPlan, nil, [][]Value{inVals}, 2e-5, 2e-5)
	if len(outs[0].Elems) != 2 {
		t.Fatalf("expected 2x1 Buf2D output, got %d elems", len(outs[0].Elems))
	}

	// Verify `mixedPrecKernel` (which exercises `FacePair` -> `FacePair.Cot` and `I32` omission) via G4 Central FD + 4 backends:
	if HasCCompiler() {
		gradRes, gradErr := VerifyLamCorpusGrad(c, probs, false, backend)
		if gradErr != nil {
			t.Fatalf("VerifyLamCorpusGrad failed: %v (results=%+v)", gradErr, gradRes)
		}
	}

	// Verify `F64`-widening `mixedPrecEnergy.Grad.dot(...)` against 64-bit central directional FD:
	dirPlan, err := LowerLayKernel(c, km["mixedPrecDirectional"])
	if err != nil {
		t.Fatalf("LowerLayKernel(mixedPrecDirectional): %v", err)
	}
	mkPlan, err := LowerLayKernel(c, km["mixedPrecKernel"])
	if err != nil {
		t.Fatalf("LowerLayKernel(mixedPrecKernel): %v", err)
	}
	pt := [3]float64{0.5, -0.25, 0.75}
	dPt := [3]float64{0.3, -0.4, 0.2}
	area, dArea := 1.5, -0.25
	norm := [3]float64{0.0, 0.25, 0.9682458365518543}
	dNorm := [3]float64{0.125, -0.0625, 0.03125}
	kw, dKw := 1.25, 0.4
	dirIn, _, _, _, err := SpecializeKernelFromJSON(c, km["mixedPrecDirectional"], []any{
		map[string]any{"x": pt[0], "y": pt[1], "z": pt[2]},
		map[string]any{"x": dPt[0], "y": dPt[1], "z": dPt[2]},
		map[string]any{"left": 1.0, "right": 3.0, "area": area, "normal": map[string]any{"x": norm[0], "y": norm[1], "z": norm[2]}},
		map[string]any{"left": 8.0, "right": 9.0, "area": dArea, "normal": map[string]any{"x": dNorm[0], "y": dNorm[1], "z": dNorm[2]}},
		kw, dKw,
	}, []any{})
	if err != nil {
		t.Fatal(err)
	}
	dirOuts := runScalaLay4Backends(t, dirPlan, nil, [][]Value{dirIn}, 2e-5, 2e-5)
	gotDot := dirOuts[0].AsF64()

	evalPrimalAt := func(eps float64) float64 {
		pIn, _, _, _, sErr := SpecializeKernelFromJSON(c, km["mixedPrecKernel"], []any{
			map[string]any{"x": pt[0] + eps*dPt[0], "y": pt[1] + eps*dPt[1], "z": pt[2] + eps*dPt[2]},
			map[string]any{"left": 1.0, "right": 3.0, "area": area + eps*dArea, "normal": map[string]any{"x": norm[0] + eps*dNorm[0], "y": norm[1] + eps*dNorm[1], "z": norm[2] + eps*dNorm[2]}},
			kw + eps*dKw,
			1.0,
		}, []any{})
		if sErr != nil {
			t.Fatal(sErr)
		}
		v, eErr := EvalLayKernelWithDims(mkPlan, nil, pIn)
		if eErr != nil {
			t.Fatal(eErr)
		}
		return v.AsF64()
	}
	h := 1e-6
	fdDot := (evalPrimalAt(h) - evalPrimalAt(-h)) / (2 * h)
	if math.Abs(gotDot-fdDot) > 1e-5 {
		t.Fatalf("F64-widening Grad.dot mismatch: got %.10g, central FD %.10g", gotDot, fdDot)
	}
}

// 2. `.lam` `x.solves(resTol)` O(1)-register IFT adjoints inside `@grad kernel def` (K=1 scalar + K=2 system).
func TestScalaGradLamSolvesIFTInsideLayGrad(t *testing.T) {
	if !HasCCompiler() {
		t.Skip("requires clang for G4 central-FD verification")
	}
	tmpDir := t.TempDir()
	lamSrc := `
package solvers

// Solve x^3 + a*x - b = 0 via 8 Newton steps + x.solves(1e-9)
def cubicRoot(a, b) = {
  val xStar = (0 until 8).foldLeft(0.8) { (x, _) =>
    val f = x * x * x + a * x - b
    val df = 3.0 * x * x + a
    x - f / df
  }
  xStar.solves(1e-9) { s => s * s * s + a * s - b }
}

// Solve coupled K=2 nonlinear system:
//   r1(u, v) = u*u + 0.5*v + u - p = 0
//   r2(u, v) = 0.3*u + v*v + v - q = 0
def coupledRoot2(p, q) = {
  val uvStar = (0 until 10).foldLeft((0.7, 0.7)) { (uv, _) =>
    val (u, v) = uv
    val r1 = u * u + 0.5 * v + u - p
    val r2 = 0.3 * u + v * v + v - q
    val j11 = 2.0 * u + 1.0
    val j12 = 0.5
    val j21 = 0.3
    val j22 = 2.0 * v + 1.0
    val det = j11 * j22 - j12 * j21
    val du = (j22 * r1 - j12 * r2) / det
    val dv = (j11 * r2 - j21 * r1) / det
    (u - du, v - dv)
  }
  uvStar.solves(1e-9) { uv =>
    val (u, v) = uv
    (u * u + 0.5 * v + u - p, 0.3 * u + v * v + v - q)
  }
}
`
	laySrc := `
package solvers

@grad
kernel def implicitStageLoss[N](aBuf: Buf[F64, N], bBuf: Buf[F64, N], scale: F64): F64 = {
  aBuf.view.zip(bBuf.view).map { ab =>
    val r1 = cubicRoot(ab._1, ab._2)
    val (u, v) = coupledRoot2(ab._1, ab._2)
    (r1 * r1 + u * v) * scale
  }.sum
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "solvers", lamSrc, laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile failed: %v", err)
	}
	probs := []LamProblem{
		{
			ID:  "implicitStageLoss",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{1.2, 1.8, 2.3},
						[]any{0.9, 1.4, 2.1},
						1.35,
					},
					Out: []any{},
				},
			},
		},
	}
	res, err := VerifyLamCorpusGrad(c, probs, true, activeGradBackend())
	if err != nil {
		t.Fatalf("VerifyLamCorpusGrad(implicitStageLoss) failed: %v (res=%+v)", err, res)
	}
	if len(res) != 1 || res[0].Passed != 1 || res[0].ActiveCoords != 7 {
		t.Fatalf("unexpected grad result: %+v", res)
	}
}

// 3. Stage `.lay` `@grad kernel def`s: `kochinRw` (`reduce2d` + zero-DRAM `View.map` + `.sum`),
// `unzipToBuf`, `tabulate2d` (`Buf2D`), and `shift3d` stencil + host `if/else` + mixed container `Struct.Cot`.
func TestScalaGradStageKochinReduce2DUnzipTabulate2DStencilAndBranch(t *testing.T) {
	if !HasCCompiler() {
		t.Skip("requires clang for G4 central-FD verification")
	}
	tmpDir := t.TempDir()
	lamSrc := `
package hydro.stages

case class Vec3(x, y, z) {
  def dot(o) = x * o.x + y * o.y + z * o.z
}

case class Complex(re, im) {
  def +(o) = Complex(re + o.re, im + o.im)
  def scale(s) = Complex(re * s, im * s)
  def normSq = re * re + im * im
}

def cis(theta) = Complex(theta.cos, theta.sin)

case class Panel(center, strength, area)

case class KochinMode(dir, kWave) {
  def pairWith(p) = {
    val phase = dir.dot(p.center) * kWave
    val decay = (p.center.z * kWave).exp
    cis(phase).scale(p.strength * p.area * decay)
  }
}
`
	laySrc := `
package hydro.stages

case class Panel(center: Vec3[F64], strength: F64, area: F64)
case class KochinMode(dir: Vec3[F64], kWave: F64)
case class VOFMixed[N](alpha: Buf[F64, N], cellTag: Buf[I32, N], dt: F64, step: I32)

@grad
kernel def kochinRw[M, P](
  weights: Buf[F64, M],
  modes:   Buf[KochinMode, M],
  panels:  Buf[Panel, P],
): F64 = {
  val zero = Complex(0.0, 0.0)
  modes
    .reduce2d(panels, zero) { (m, p) => m.pairWith(p) }
    .view
    .zip(weights.view)
    .map { w => w._1.normSq * w._2 }
    .sum
}

@grad
kernel def soaUnzipLoss[N](xs: Buf[F64, N], gain: F64): F64 = {
  val (aBuf, tagBuf, bBuf) = xs.view.map { x =>
    (x * gain + 0.25, 1, (x * 0.5).sin)
  }.unzipToBuf
  val _ = tagBuf.size
  aBuf.view.zip(bBuf.view).map { ab => ab._1 * ab._1 + 0.7 * ab._2 }.sum
}

@grad
kernel def tabulateMat[M, N](rows: Buf[F64, M], cols: Buf[F64, N], bias: F64): Buf2D[(F64, F64), M, N] = {
  rows.tabulate2d(cols) { (r, c) =>
    val prod = r * c + bias
    (prod.sin, prod * prod)
  }
}

@grad
kernel def stencilBranchStep[N](state: VOFMixed[N], usePeriodic: Bool): Buf[F64, N] = {
  val dims = (2, 2, 1)
  val dt = state.dt
  if (usePeriodic) {
    val east = state.alpha.view.shift3d(dims, (1, 0, 0), Halo.Periodic)
    val west = state.alpha.view.shift3d(dims, (-1, 0, 0), Halo.Periodic)
    state.alpha.view.zip(east.zip(west)).map { t =>
      val (c, (e, w)) = t
      c + dt * (e - 2.0 * c + w)
    }.toBuf
  } else {
    val north = state.alpha.view.shift3d(dims, (0, 1, 0), Halo.Zero)
    state.alpha.view.zip(north).map { cn =>
      cn._1 * (1.0 - dt) + dt * cn._2
    }.toBuf
  }
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "stages", lamSrc, laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile failed: %v", err)
	}

	// Verify `VOFMixed__Cot` stripped `cellTag: Buf[I32, N]` and `step: I32`:
	vofCot, ok := c.ShapeMap()["VOFMixed__Cot"]
	if !ok {
		t.Fatalf("expected synthesized VOFMixed__Cot in Corpus.Shapes")
	}
	if len(vofCot.Slots) != 2 || vofCot.Slots[0].Name != "alpha" || vofCot.Slots[1].Name != "dt" {
		t.Fatalf("expected VOFMixed.Cot(alpha, dt), got %+v", vofCot.Slots)
	}

	probs := []LamProblem{
		{
			ID:  "kochinRw",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{0.6, 0.4},
						[]any{
							map[string]any{"dir": map[string]any{"x": 1.0, "y": 0.0, "z": 0.0}, "kWave": 0.8},
							map[string]any{"dir": map[string]any{"x": 0.6, "y": 0.8, "z": 0.0}, "kWave": 1.1},
						},
						[]any{
							map[string]any{"center": map[string]any{"x": 0.2, "y": -0.1, "z": -0.3}, "strength": 0.7, "area": 1.2},
							map[string]any{"center": map[string]any{"x": -0.4, "y": 0.3, "z": -0.5}, "strength": -0.5, "area": 0.9},
							map[string]any{"center": map[string]any{"x": 0.1, "y": 0.5, "z": -0.2}, "strength": 0.4, "area": 1.1},
						},
					},
					Out: []any{},
				},
			},
		},
		{
			ID:  "soaUnzipLoss",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In:  []any{[]any{0.3, -0.7, 1.1, 0.5}, 1.4},
					Out: []any{},
				},
			},
		},
		{
			ID:  "tabulateMat",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In:  []any{[]any{0.4, -0.6}, []any{0.8, 0.3, -0.5}, 0.15},
					Out: []any{},
				},
			},
		},
		{
			ID:  "stencilBranchStep",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In: []any{
						map[string]any{
							"alpha":   []any{0.5, 0.8, 0.2, 0.9},
							"cellTag": []any{1.0, 2.0, 3.0, 4.0},
							"dt":      0.15,
							"step":    3.0,
						},
						true,
					},
					Out: []any{},
				},
				{
					In: []any{
						map[string]any{
							"alpha":   []any{0.4, 0.7, 0.3, 0.6},
							"cellTag": []any{1.0, 0.0, 2.0, 1.0},
							"dt":      0.2,
							"step":    5.0,
						},
						false,
					},
					Out: []any{},
				},
			},
		},
	}

	res, err := VerifyLamCorpusGrad(c, probs, true, activeGradBackend())
	if err != nil {
		t.Fatalf("VerifyLamCorpusGrad failed: %v (res=%+v)", err, res)
	}
	for _, r := range res {
		if r.Error != "" || r.Passed != r.Total {
			t.Fatalf("problem %s failed: %+v", r.ProblemID, r)
		}
	}
}

// 4. Same-file custom `grad f` overrides: generic `grad sinc[T: Float]` (verified at BOTH `F32` and `F64`
// directly AND transitively inside an outer `@grad kernel def`) + custom stage `grad stepEnergy[T: Float, N]`.
func TestScalaGradCustomOverridesScalarGenericAndStage(t *testing.T) {
	if !HasCCompiler() {
		t.Skip("requires clang for G4 central-FD verification")
	}
	tmpDir := t.TempDir()
	laySrc := `
package custom.ad

@grad
def sinc[T: Float](x: T): T = {
  val small = (x * x) < 1e-8
  val safeX = select(small, 1.0 + 0.0 * x, x)
  select(small, 1.0 - (x * x) / 6.0, safeX.sin / safeX)
}

grad sinc[T: Float] {
  opaque type Tape = (T, T)
  case class Grad(x: T)

  def fwd(x: T): (T, Tape) = {
    val x2 = x * x
    val small = x2 < 1e-8
    val safeX = select(small, 1.0 + 0.0 * x, x)
    val y = select(small, 1.0 - x2 / 6.0, safeX.sin / safeX)
    val dy = select(small, -x / 3.0 + (x * x2) / 30.0, (safeX.cos - y) / safeX)
    (y, (y, dy))
  }

  def bwd(tape: Tape, dOut: T): Grad = Grad(x = tape._2 * dOut)
}

@grad
def stepEnergy[T: Float, N](u: Buf[T, N], scale: T): T = {
  u.view.map { x => scale * x * x }.sum
}

grad stepEnergy[T: Float, N] {
  opaque type Tape = (Buf[T, N], T)
  case class Grad(u: Buf[T, N], scale: T)

  def fwd(u: Buf[T, N], scale: T): (T, Tape) = {
    val out = u.view.map { x => scale * x * x }.sum
    (out, (u, scale))
  }

  def bwd(tape: Tape, dOut: T): Grad = {
    val (u, scale) = tape
    val du = u.view.map { x => 2.0 * scale * x * dOut }.toBuf
    val dScale = u.view.map { x => x * x * dOut }.sum
    Grad(u = du, scale = dScale)
  }
}

@grad
kernel def outerCustomPipeline[N](xs: Buf[F64, N], gain: F64): F64 = {
  val mapped = xs.view.map { x => sinc(x * gain) }.toBuf
  stepEnergy(mapped, gain) + sinc(0.0d)
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "custom", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile failed: %v", err)
	}

	probs := []LamProblem{
		{
			ID:  "outerCustomPipeline",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In:  []any{[]any{0.0, 0.4, -0.9, 1.3}, 1.25},
					Out: []any{},
				},
			},
		},
	}

	res, err := VerifyLamCorpusGrad(c, probs, false, activeGradBackend())
	if err != nil {
		t.Fatalf("VerifyLamCorpusGrad(custom overrides) failed: %v (res=%+v)", err, res)
	}

	// Confirm `outerCustomPipeline` AND direct `sinc[F32]`, `sinc[F64]`, `stepEnergy[F32]`, `stepEnergy[F64]` were all FD-verified!
	seen := map[string]bool{}
	for _, r := range res {
		if r.Error != "" {
			t.Fatalf("grad check %s failed: %+v", r.ProblemID, r)
		}
		seen[r.ProblemID] = true
	}
	for _, wantID := range []string{"outerCustomPipeline", "sinc[F32]", "sinc[F64]", "stepEnergy[F32]", "stepEnergy[F64]"} {
		if !seen[wantID] {
			t.Fatalf("expected direct G4 FD verification of %q, seen=%v", wantID, seen)
		}
	}
}

// 5. Higher-order AD (`@grad kernel def` differentiating through `g.vjp(...)` and `Grad.dot(...)`)
// and `0.00` `L_static` invariant for synthesized `@grad` declarations (§8.2).
func TestScalaGradHigherOrderVJPAndZeroLStaticCost(t *testing.T) {
	if !HasCCompiler() {
		t.Skip("requires clang for G4 central-FD verification")
	}
	tmpDir := t.TempDir()
	noGradSrc := `
package higher

def potential(x: F64, y: F64): F64 = (x * y).sin + x * x * y
kernel def primalOnly(x: F64, y: F64): F64 = potential(x, y)
`
	withGradSrc := `
package higher

@grad
def potential(x: F64, y: F64): F64 = (x * y).sin + x * x * y
@grad
kernel def primalOnly(x: F64, y: F64): F64 = potential(x, y)
`
	cNoGrad, err := ast.ParseScalaLay(noGradSrc)
	if err != nil {
		t.Fatal(err)
	}
	cWithGrad, err := ast.ParseScalaLay(withGradSrc)
	if err != nil {
		t.Fatal(err)
	}
	if err := SynthesizeScalaCorpusGrads(cWithGrad); err != nil {
		t.Fatal(err)
	}
	lNo := cNoGrad.ComputeLedger().LStatic()
	lWith := cWithGrad.ComputeLedger().LStatic()
	if math.Abs(lNo-lWith) > 1e-9 {
		t.Fatalf("@grad synthesis must add 0.00 L_static (§8.2): without @grad=%.4f, with @grad=%.4f", lNo, lWith)
	}

	// Higher-order AD: differentiate `potential.vjp(x, y)(1.0d).dot(vx, vy)` w.r.t. `(x, y, vx, vy)`!
	hoSrc := `
package higher.ho

@grad
def potential(x: F64, y: F64): F64 = (x * y).sin + 0.5 * x * x * y * y

@grad
kernel def hvpObjective(x: F64, y: F64, vx: F64, vy: F64): F64 = {
  val g = potential.vjp(x, y)(1.0d)
  g.dot(vx, vy)
}
`
	hoPath := writeScalaPackageFiles(t, tmpDir, "ho", "", hoSrc)
	cHO, err := ast.LoadCorpusFile(hoPath)
	if err != nil {
		t.Fatal(err)
	}
	probs := []LamProblem{
		{
			ID:  "hvpObjective",
			Tol: 1e-6,
			Tests: []LamTestCase{
				{
					In:  []any{0.65, -0.45, 0.8, -0.3},
					Out: []any{},
				},
			},
		},
	}
	res, err := VerifyLamCorpusGrad(cHO, probs, true, activeGradBackend())
	if err != nil {
		t.Fatalf("higher-order VerifyLamCorpusGrad failed: %v (res=%+v)", err, res)
	}
	if len(res) != 1 || res[0].ActiveCoords != 4 {
		t.Fatalf("unexpected higher-order grad result: %+v", res)
	}
}

// 6. Paste-safe `@synthesized` `FormatScalaSynthesizedGrad` inspection dump + parser rejection test (§7.2).
func TestScalaGradSynthesizedPrinterPasteSafety(t *testing.T) {
	tmpDir := t.TempDir()
	laySrc := `
package demo.inspect

case class Vec2(x: F32, y: F32)
case class MixedItem(id: I32, pos: Vec2, mass: F32)

@grad
def itemScore(item: MixedItem, scale: F32, enabled: Bool): F32 = {
  val s = (item.pos.x * item.pos.x + item.pos.y * item.mass) * scale
  select(enabled, s, 0.0f)
}

@grad
kernel def totalScore[N](items: Buf[MixedItem, N], scale: F32): F32 = {
  items.view.map { it => itemScore(it, scale, true) }.sum
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "inspect", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile failed: %v", err)
	}

	dump, err := FormatScalaSynthesizedGrad(c)
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad failed: %v", err)
	}
	for _, mustHave := range []string{
		"package demo.inspect",
		"MixedItem.Cot",
		"@synthesized",
		"grad itemScore {",
		"opaque type Tape =",
		"case class Grad(item: MixedItem.Cot, scale: F32)",
		"def +(o: Grad): Grad =",
		"def *(s: F32): Grad =",
		"def dot(dItem: MixedItem, dScale: F32): F32 =",
		"def fwd(item: MixedItem, scale: F32, enabled: Bool):",
		"def bwd(tape: Tape, dOut: F32): Grad =",
		"def vjp(item: MixedItem, scale: F32, enabled: Bool)(dOut: F32): Grad =",
		"grad totalScore[N] {",
		"kernel def fwd(items: Buf[MixedItem, N], scale: F32):",
	} {
		if !strings.Contains(dump, mustHave) {
			t.Fatalf("expected @synthesized dump to contain %q;\ngot:\n%s", mustHave, dump)
		}
	}

	// Verify paste-safety: parsing the `@synthesized` dump as `.lay` source MUST be rejected by the parser!
	_, parseErr := ast.ParseScalaLay(dump)
	if parseErr == nil || !strings.Contains(parseErr.Error(), "@synthesized") {
		t.Fatalf("expected ParseScalaLay to reject pasted @synthesized dump, got: %v", parseErr)
	}
}
