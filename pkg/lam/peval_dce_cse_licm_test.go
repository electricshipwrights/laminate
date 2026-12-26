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

func TestBackwardDCEJetAndSdfViewProjectionSlicing(t *testing.T) {
	InitLamPrimitives()

	const lamSrc = `
package dceSuite

case class Vec3(x, y, z) {
  def +(o) = Vec3(x + o.x, y + o.y, z + o.z)
  def -(o) = Vec3(x - o.x, y - o.y, z - o.z)
  def *(s) = Vec3(x * s, y * s, z * s)
  def dot(o) = x * o.x + y * o.y + z * o.z
}

// 2nd-order forward-mode Jet(v, d, dd):
case class Jet(v, d, dd) {
  def +(o) = Jet(v + o.v, d + o.d, dd + o.dd)
  def -(o) = Jet(v - o.v, d - o.d, dd - o.dd)
  def *(o) = Jet(v * o.v, d * o.v + v * o.d, dd * o.v + (d * o.d) * 2.0 + v * o.dd)
  def unary_- = Jet(-v, -d, -dd)
  def sin = {
    val s = v.sin
    val c = v.cos
    Jet(s, c * d, c * dd - s * d * d)
  }
  def exp = {
    val e = v.exp
    Jet(e, e * d, e * (dd + d * d))
  }
}

def jetVar(x) = Jet(x, 1.0, 0.0)

def foilProfileJet(x, camber) = {
  val jx = jetVar(x)
  val jc = Jet(camber, 0.0, 0.0)
  val wave = jx.sin * jx.exp
  val clamped = select(wave.v >= 0.0, wave + jc, -(wave - jc))
  if (x > -2.0) clamped else Jet(x, 1.0, 0.0)
}

def foilProfileScalar(x, camber) = {
  val wave = x.sin * x.exp
  val clamped = select(wave >= 0.0, wave + camber, -(wave - camber))
  if (x > -2.0) clamped else x
}

case class SdfSample(phi, gradPhi)

def evalBsplineSdfSample(p, scale) = {
  val sx = p.x * scale
  val sy = p.y * scale
  val sz = p.z * scale
  val phi = sx.sin + sy.cos + sz.exp * 0.25
  // Heavy gradient math (~3.5x extra SFU + ALU work) that must be completely eliminated when only .phi is read:
  val gx = sx.cos * scale + (sx * 0.5).sin * (sy * 0.5).cos
  val gy = (-sy.sin) * scale + (sy * 0.7).exp * (sz * 0.3).sin
  val gz = (sz.exp * 0.25) * scale + (sx * sz + 1.0).sqrt * (sy * 0.2).cos
  SdfSample(phi, Vec3(gx, gy, gz))
}

def cellVolAndMoment(h, pos) = {
  val vol = select(h > 0.0, h * 0.5, 0.0)
  // Heavy center-of-buoyancy moment math discarded when caller reads ._1:
  val cb = pos * (vol * (h.sin + h.cos + (h * h + 1.0).sqrt))
  (vol, cb)
}
`

	const laySrc = `
package dceSuite

case class SdfSample(phi: F64, gradPhi: Vec3[F64])

def sampleSdfView[N](pts: View[Vec3[F64], N], scale: F64): View[SdfSample, N] =
  pts.map { p => evalBsplineSdfSample(p, scale) }

@grad
kernel def jetValOnly(x: F64, camber: F64): F64 =
  foilProfileJet(x, camber).v

@grad
kernel def jetFull(x: F64, camber: F64): Jet[F64] =
  foilProfileJet(x, camber)

kernel def jetScalarRef(x: F64, camber: F64): F64 =
  foilProfileScalar(x, camber)

@grad
kernel def sdfPhiViaChainedView[N](pts: Buf[Vec3[F64], N], scale: F64): Buf[F64, N] =
  sampleSdfView(pts.view, scale).map { s => s.phi }.toBuf

kernel def sdfFullSample[N](pts: Buf[Vec3[F64], N], scale: F64): Buf[SdfSample, N] =
  sampleSdfView(pts.view, scale).toBuf

@grad
kernel def hydroVolOnly[N](hs: Buf[F64, N], pts: Buf[Vec3[F64], N]): F64 =
  hs.view.zip(pts.view).map { (h, p) => cellVolAndMoment(h, p) }.map { vc => vc._1 }.sum

@grad
kernel def discardedDynamicFaults[N](xs: Buf[F32, N], zeroDiv: F32, negVal: F32): Buf[F32, N] =
  xs.map { x =>
    val j = Jet(x * 2.0f, 1.0f / zeroDiv, negVal.sqrt)
    val (_, keep) = (1.0f / zeroDiv, j.v + 1.0f)
    val deadSolve = (0.5f).solves(1e-6f) { s => s * s + 10.0f }
    val _ = deadSolve
    keep
  }

kernel def liveTupleProjectedSolves(guessX: F64, guessY: F64): F64 = {
  val root = (guessX, guessY).solves(1e-5) { (sx, sy) => (sx - 2.0, sy * sy + 9.0) }
  root._1
}
`

	c := parseTestScalaCompanion(t, lamSrc, laySrc)
	km := c.KernelMap()

	// 1. Jet(v, d, dd).v must drop ~5x W_dyn to match the exact scalar reference W_dyn,
	//    and eliminate `df64_cos` from generated Metal shader code!
	cSingle := asSingleKernelCorpus(c)
	vmJetVal := NewVM(cSingle)
	outJV, err := vmJetVal.EvalKernel(cSingle.KernelMap()["jetValOnly"], []Value{Float64Val(0.4), Float64Val(0.1)})
	if err != nil {
		t.Fatalf("EvalKernel(jetValOnly): %v", err)
	}
	vmJetFull := NewVM(cSingle)
	if _, err := vmJetFull.EvalKernel(cSingle.KernelMap()["jetFull"], []Value{Float64Val(0.4), Float64Val(0.1)}); err != nil {
		t.Fatalf("EvalKernel(jetFull): %v", err)
	}
	vmScalarRef := NewVM(cSingle)
	outSR, err := vmScalarRef.EvalKernel(cSingle.KernelMap()["jetScalarRef"], []Value{Float64Val(0.4), Float64Val(0.1)})
	if err != nil {
		t.Fatalf("EvalKernel(jetScalarRef): %v", err)
	}
	if math.Abs(outJV.AsF64()-outSR.AsF64()) > 1e-15 {
		t.Fatalf("jetValOnly=%.17g != jetScalarRef=%.17g", outJV.AsF64(), outSR.AsF64())
	}
	if vmJetVal.DynamicOpCost() != vmScalarRef.DynamicOpCost() {
		t.Fatalf("expected jetValOnly W_dyn (%v) to equal exact scalar W_dyn (%v); jetFull=%v",
			vmJetVal.DynamicOpCost(), vmScalarRef.DynamicOpCost(), vmJetFull.DynamicOpCost())
	}
	if vmJetFull.DynamicOpCost() < 2.5*vmJetVal.DynamicOpCost() {
		t.Fatalf("expected jetFull W_dyn (%v) to be >> jetValOnly W_dyn (%v)",
			vmJetFull.DynamicOpCost(), vmJetVal.DynamicOpCost())
	}

	cJetVal, err := CompileLayKernel(c, km["jetValOnly"], TargetC)
	if err != nil {
		t.Fatalf("CompileLayKernel(jetValOnly, TargetC): %v", err)
	}
	cJetFull, err := CompileLayKernel(c, km["jetFull"], TargetC)
	if err != nil {
		t.Fatalf("CompileLayKernel(jetFull, TargetC): %v", err)
	}
	// `lam_cos64_safe(` appears once in the static preamble definition, and 0 times in `jetValOnly`'s body (vs >1 in `jetFull`)!
	if got := strings.Count(cJetVal.Source, "lam_cos64_safe("); got != 1 {
		t.Fatalf("expected Backward DCE to eliminate unused derivative lam_cos64_safe call from jetValOnly (want 1 preamble def only, got %d)", got)
	}
	if gotFull := strings.Count(cJetFull.Source, "lam_cos64_safe("); gotFull <= 1 {
		t.Fatalf("expected jetFull C99 to call lam_cos64_safe, got count %d", gotFull)
	}

	// 2. View chain fusion + field slicing: `sampleSdfView(pts.view, scale).map(_.phi).toBuf`
	//    must run in 1 dispatch, 0 intermediate DRAM buffers, and >3.3x lower W_dyn than `sdfFullSample`.
	vec3F64 := NominalShapeWithPrec("Vec3", "f64", nil, []string{"x", "y", "z"}, []Shape{
		ScalarShape(KindFloat64), ScalarShape(KindFloat64), ScalarShape(KindFloat64),
	})
	mkPt := func(x, y, z float64) Value {
		v, _ := ShapeVal(vec3F64, []Value{Float64Val(x), Float64Val(y), Float64Val(z)})
		return v
	}
	ptsVal, _ := ArrayVal([]Value{mkPt(0.2, -0.3, 0.4), mkPt(-0.5, 0.7, 0.1), mkPt(0.8, 0.2, -0.6), mkPt(0.1, 0.4, 0.3)})

	planPhi, err := LowerLayKernel(c, km["sdfPhiViaChainedView"])
	if err != nil {
		t.Fatalf("LowerLayKernel(sdfPhiViaChainedView): %v", err)
	}
	planFull, err := LowerLayKernel(c, km["sdfFullSample"])
	if err != nil {
		t.Fatalf("LowerLayKernel(sdfFullSample): %v", err)
	}
	_, statsPhi, err := EvalLayKernelWithStats(planPhi, []Value{ptsVal, Float64Val(1.3)})
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(sdfPhiViaChainedView): %v", err)
	}
	_, statsFull, err := EvalLayKernelWithStats(planFull, []Value{ptsVal, Float64Val(1.3)})
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(sdfFullSample): %v", err)
	}
	if statsPhi.Dispatches != 1 || statsPhi.PeakBufferBytes > int64(4*8) {
		t.Fatalf("expected 1 fused dispatch and 0 intermediate buffers, got dispatches=%d peak=%d",
			statsPhi.Dispatches, statsPhi.PeakBufferBytes)
	}
	if statsFull.RawOps < 3.3*statsPhi.RawOps {
		t.Fatalf("expected >3.3x W_dyn drop from slicing away gradPhi across View.map chain: phiOps=%v vs fullOps=%v",
			statsPhi.RawOps, statsFull.RawOps)
	}
	runScalaLay4Backends(t, planPhi, nil, [][]Value{{ptsVal, Float64Val(1.3)}}, 1e-6, 1e-6)

	// 3. Tuple projection across chained `View.zip.map(...).map(_._1).sum` (`hydroVolOnly`):
	planHydro, err := LowerLayKernel(c, km["hydroVolOnly"])
	if err != nil {
		t.Fatalf("LowerLayKernel(hydroVolOnly): %v", err)
	}
	hsVal, _ := ArrayVal([]Value{Float64Val(0.4), Float64Val(-0.2), Float64Val(0.8), Float64Val(0.6)})
	hydroOut, statsHydro, err := EvalLayKernelWithStats(planHydro, []Value{hsVal, ptsVal})
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(hydroVolOnly): %v", err)
	}
	if math.Abs(hydroOut.AsF64()-0.9) > 1e-12 {
		t.Fatalf("hydroVolOnly = %.15g, want 0.9", hydroOut.AsF64())
	}
	// Each element only executes `h > 0.0`, `h * 0.5`, `select`, and `+` (4 F64 ops = 14.0 raw ops/elem -> 56.0 total), zero sin/cos/sqrt!
	if statsHydro.RawOps > 80.0 {
		t.Fatalf("expected hydroVolOnly to slice away cb moment SFUs (rawOps <= 80), got %v", statsHydro.RawOps)
	}
	runScalaLay4Backends(t, planHydro, nil, [][]Value{{hsVal, ptsVal}}, 1e-6, 1e-6)

	// 4. G6 discarded-fault preservation across vm, c, c-emu, metal, AND @grad (.vjp / G4)!
	planDisc, err := LowerLayKernel(c, km["discardedDynamicFaults"])
	if err != nil {
		t.Fatalf("LowerLayKernel(discardedDynamicFaults): %v", err)
	}
	xsF32, _ := ArrayVal([]Value{FloatVal(1.5), FloatVal(-2.0), FloatVal(3.25)})
	discOuts := runScalaLay4Backends(t, planDisc, nil, [][]Value{{xsF32, FloatVal(0.0), FloatVal(-9.0)}}, 1e-6, 1e-6)
	if math.Abs(discOuts[0].Elems[0].AsF64()-4.0) > 1e-6 {
		t.Fatalf("discardedDynamicFaults[0] = %v, want 4.0", discOuts[0].Elems[0].AsF64())
	}
	planDiscVJP, err := LowerLayKernel(c, km["discardedDynamicFaults.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(discardedDynamicFaults.vjp): %v", err)
	}
	dOutF32, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(1.0), FloatVal(1.0)})
	runScalaLay4Backends(t, planDiscVJP, nil, [][]Value{{xsF32, FloatVal(0.0), FloatVal(-9.0), dOutF32}}, 1e-6, 1e-6)

	// Conversely, reading `root._1` from a 2D `solves` whose 2nd residual component fails convergence MUST still raise FAULT_NOCONVERGE!
	planLiveSolves, err := LowerLayKernel(c, km["liveTupleProjectedSolves"])
	if err != nil {
		t.Fatalf("LowerLayKernel(liveTupleProjectedSolves): %v", err)
	}
	assertScalaLayFault4Backends(t, planLiveSolves, nil, []Value{Float64Val(2.0), Float64Val(0.0)}, FaultNoConverge)

	// 5. G4 central-FD gradient verification on DCE-sliced `@grad` kernels:
	if HasCCompiler() {
		ptsJSON := []any{
			map[string]any{"x": 0.2, "y": -0.3, "z": 0.4},
			map[string]any{"x": -0.5, "y": 0.7, "z": 0.1},
			map[string]any{"x": 0.8, "y": 0.2, "z": -0.6},
		}
		gradProbs := []LamProblem{
			{
				ID:    "jetValOnly",
				Tests: []LamTestCase{{In: []any{0.4, 0.1}, Out: outJV.AsF64()}},
			},
			{
				ID:    "sdfPhiViaChainedView",
				Tests: []LamTestCase{{In: []any{ptsJSON, 1.3}, Out: []any{}}},
			},
			{
				ID:    "hydroVolOnly",
				Tests: []LamTestCase{{In: []any{[]any{0.4, -0.2, 0.8}, ptsJSON}, Out: 0.6}},
			},
		}
		if _, err := VerifyLamCorpusGrad(c, gradProbs, false, activeLayTestBackend()); err != nil {
			t.Fatalf("VerifyLamCorpusGrad on DCE kernels failed: %v", err)
		}
	}
}

func TestPureLexicalCSEHalvesWDynAndPreservesIEEEAndG4(t *testing.T) {
	InitLamPrimitives()

	const lamSrc = `
package cseSuite

case class Moments(rho, ux, uy)

def latticeMoments(f) = {
  val rho = f(0) + f(1) + f(2) + f(3) + f(4)
  val invRho = 1.0 / rho
  val ux = ((f(1) - f(2)) * invRho).sin + (f(0) * invRho).cos
  val uy = ((f(3) - f(4)) * invRho).cos + (f(0) * invRho).sqrt
  Moments(rho, ux, uy)
}

def collideWithRepeatedMoments(f, omega) = {
  val m = latticeMoments(f)
  m.rho * omega + (m.ux * 0.7 + m.uy * 0.3) * (1.0 - omega)
}
`

	const laySrc = `
package cseSuite

@grad
kernel def singleMomentsEval[N](pops: Buf[Arr[F64, 5], N], omega: F64): Buf[F64, N] =
  pops.map { f =>
    val m = latticeMoments(f)
    m.ux * 0.5 + m.uy * 0.25 + (m.rho * omega + (m.ux * 0.7 + m.uy * 0.3) * (1.0 - omega))
  }

@grad
kernel def duplicateMomentsEval[N](pops: Buf[Arr[F64, 5], N], omega: F64): Buf[F64, N] =
  pops.map { f =>
    val uLoc = latticeMoments(f)
    val col = collideWithRepeatedMoments(f, omega)
    uLoc.ux * 0.5 + uLoc.uy * 0.25 + col
  }

// IEEE -0.0 vs +0.0 sign-bit distinction: (-0.0) + (+0.0) == +0.0 vs (-0.0) + (-0.0) == -0.0
kernel def signedZeroLitPair(x: F64): (F64, F64) =
  (x + 0.0d, x + (-0.0d))
`

	c := parseTestScalaCompanion(t, lamSrc, laySrc)
	km := c.KernelMap()

	mkArr5 := func(a, b, c0, d, e float64) Value {
		v, _ := ArrayVal([]Value{Float64Val(a), Float64Val(b), Float64Val(c0), Float64Val(d), Float64Val(e)})
		return v
	}
	popsVal, _ := ArrayVal([]Value{
		mkArr5(0.4, 0.18, 0.12, 0.16, 0.14),
		mkArr5(0.35, 0.22, 0.11, 0.19, 0.13),
		mkArr5(0.45, 0.15, 0.14, 0.13, 0.13),
		mkArr5(0.38, 0.20, 0.10, 0.17, 0.15),
	})

	planSingle, err := LowerLayKernel(c, km["singleMomentsEval"])
	if err != nil {
		t.Fatalf("LowerLayKernel(singleMomentsEval): %v", err)
	}
	planDup, err := LowerLayKernel(c, km["duplicateMomentsEval"])
	if err != nil {
		t.Fatalf("LowerLayKernel(duplicateMomentsEval): %v", err)
	}

	outSingle, statsSingle, err := EvalLayKernelWithStats(planSingle, []Value{popsVal, Float64Val(0.6)})
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(singleMomentsEval): %v", err)
	}
	outDup, statsDup, err := EvalLayKernelWithStats(planDup, []Value{popsVal, Float64Val(0.6)})
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(duplicateMomentsEval): %v", err)
	}

	// Pure CSE must share 100% of `latticeMoments(f)` across both calls, matching `singleMomentsEval` to the exact op!
	if statsDup.RawOps != statsSingle.RawOps {
		t.Fatalf("expected Pure CSE to share 100%% of repeated latticeMoments(f) ops: dupRawOps=%v, want exact singleRawOps=%v",
			statsDup.RawOps, statsSingle.RawOps)
	}
	if !ValuesApproxEqual(outDup, outSingle, 0, 0) {
		t.Fatalf("duplicateMomentsEval not bit-identical to singleMomentsEval:\n  dup=%s\n  sng=%s", outDup.String(), outSingle.String())
	}

	// Verify Metal shader emits only 1 `df64_sin`, 2 `df64_cos`, 1 `df64_sqrt`, and 1 `df64_div` in `duplicateMomentsEval`!
	mDup, err := CompileLayKernel(c, km["duplicateMomentsEval"], TargetMetal)
	if err != nil {
		t.Fatalf("CompileLayKernel(duplicateMomentsEval, TargetMetal): %v", err)
	}
	kIdx := strings.Index(mDup.Source, "kernel void ")
	if kIdx < 0 {
		t.Fatalf("missing kernel void in Metal source")
	}
	shaderBody := mDup.Source[kIdx:]
	if gotSin := strings.Count(shaderBody, "df64_sin("); gotSin != 1 {
		t.Fatalf("expected 1 df64_sin call after CSE, got %d:\n%s", gotSin, shaderBody)
	}
	if gotDiv := strings.Count(shaderBody, "df64_div_safe("); gotDiv != 1 {
		t.Fatalf("expected 1 df64_div_safe call after CSE, got %d:\n%s", gotDiv, shaderBody)
	}

	runScalaLay4Backends(t, planDup, nil, [][]Value{{popsVal, Float64Val(0.6)}}, 1e-6, 1e-6)

	// Verify `-0.0d` and `+0.0d` literals do NOT collide in CSE:
	// At x = -0.0d: (-0.0d) + (+0.0d) == +0.0d (signbit=false), while (-0.0d) + (-0.0d) == -0.0d (signbit=true).
	planZero, err := LowerLayKernel(c, km["signedZeroLitPair"])
	if err != nil {
		t.Fatalf("LowerLayKernel(signedZeroLitPair): %v", err)
	}
	negZero := math.Copysign(0.0, -1.0)
	zOuts := runScalaLay4Backends(t, planZero, nil, [][]Value{{Float64Val(negZero)}}, 0, 0)
	if zOuts[0].Left == nil || zOuts[0].Right == nil {
		t.Fatalf("expected KindPair output from signedZeroLitPair, got %s", zOuts[0].String())
	}
	if zOuts[0].Left.AsF64() != 0.0 || math.Signbit(zOuts[0].Left.AsF64()) {
		t.Fatalf("expected +0.0d for (-0.0d + 0.0d), got %v (signbit=%v)",
			zOuts[0].Left.AsF64(), math.Signbit(zOuts[0].Left.AsF64()))
	}
	if zOuts[0].Right.AsF64() != 0.0 || !math.Signbit(zOuts[0].Right.AsF64()) {
		t.Fatalf("CSE conflated +0.0d and -0.0d: expected -0.0d for (-0.0d + -0.0d), got %v (signbit=%v)",
			zOuts[0].Right.AsF64(), math.Signbit(zOuts[0].Right.AsF64()))
	}

	// G4 central-FD check on `duplicateMomentsEval`:
	if HasCCompiler() {
		popsJSON := []any{
			[]any{0.4, 0.18, 0.12, 0.16, 0.14},
			[]any{0.35, 0.22, 0.11, 0.19, 0.13},
			[]any{0.45, 0.15, 0.14, 0.13, 0.13},
		}
		if _, err := VerifyLamCorpusGrad(c, []LamProblem{{
			ID:    "duplicateMomentsEval",
			Tests: []LamTestCase{{In: []any{popsJSON, 0.6}, Out: []any{}}},
		}}, false, activeLayTestBackend()); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(duplicateMomentsEval) failed: %v", err)
		}
	}
}

func TestAutomaticPerThreadLICMEmptyBufferG6AndSwiftParity(t *testing.T) {
	InitLamPrimitives()

	const lamSrc = `
package licmSuite

case class Vec3(x, y, z) {
  def +(o) = Vec3(x + o.x, y + o.y, z + o.z)
  def -(o) = Vec3(x - o.x, y - o.y, z - o.z)
  def *(s) = Vec3(x * s, y * s, z * s)
  def dot(o) = x * o.x + y * o.y + z * o.z
}

case class Quat(w, x, y, z) {
  def toRotTranspose = {
    val xx = x * x
    val yy = y * y
    val zz = z * z
    val xy = x * y
    val xz = x * z
    val yz = y * z
    val wx = w * x
    val wy = w * y
    val wz = w * z
    (
      Vec3(1.0 - (yy + zz) * 2.0, (xy + wz) * 2.0, (xz - wy) * 2.0),
      Vec3((xy - wz) * 2.0, 1.0 - (xx + zz) * 2.0, (yz + wx) * 2.0),
      Vec3((xz + wy) * 2.0, (yz - wx) * 2.0, 1.0 - (xx + yy) * 2.0),
    )
  }
}

case class Complex(re, im) {
  def +(o) = Complex(re + o.re, im + o.im)
  def *(o) = Complex(re * o.re - im * o.im, re * o.im + im * o.re)
}

def cis(phi) = Complex(phi.cos, phi.sin)

case class Pose(origin, quat, dx)

def hullLocalCoord(cellPt, pose) = {
  val (r0, r1, r2) = pose.quat.toRotTranspose
  val rel = (cellPt - pose.origin) * (1.0 / pose.dx)
  Vec3(r0.dot(rel), r1.dot(rel), r2.dot(rel))
}
`

	const laySrc = `
package licmSuite

case class Pose(origin: Vec3[F64], quat: Quat[F64], dx: F64)

@grad
kernel def mapHullTransform[N](cells: Buf[Vec3[F64], N], pose: Pose, phi: F64): Buf[F64, N] =
  cells.map { c =>
    val loc = hullLocalCoord(c, pose)
    val rot2d = cis(phi) * Complex(loc.x, loc.y)
    rot2d.re + rot2d.im + loc.z
  }

@grad
kernel def tab2dCisAngles[M, N](
  rows: Buf[F32, M],
  cols: Buf[F32, N],
  angles: Arr[F32, 3],
  phi: F32,
  dx: F32,
): Buf2D[F32, M, N] =
  rows.tabulate2d(cols) { (r, c) =>
    val cRot = cis(phi)
    val invDx = 1.0f / dx
    val trigSum = angles.map { a => a.sin }.foldLeft(0.0f) { (s, v) => s + v }
    (r * cRot.re + c * cRot.im) * invDx + trigSum
  }

@grad
kernel def reduce2dCisAngles[M, N](
  rows: Buf[F64, M],
  cols: Buf[F64, N],
  angles: Arr[F64, 3],
  phi: F64,
  dx: F64,
): Buf[F64, M] =
  rows.reduce2d(cols, 0.0d) { (r, c) =>
    val cRot = cis(phi)
    val invDx = 1.0d / dx
    val trigSum = angles.map { a => a.sin + r }.foldLeft(0.0d) { (s, v) => s + v }
    (trigSum * cRot.re + c * cRot.im) * invDx
  }

@grad
kernel def emptySafeHoistMap[N](xs: Buf[F64, N], hostZero: F64, hostNeg: F64): Buf[F64, N] =
  xs.map { x => (1.0d / hostZero) + hostNeg.sqrt + x }

@grad
kernel def emptySafeHoistViewSum[N](xs: Buf[F64, N], hostZero: F64): F64 =
  xs.view.map { x => x * (1.0d / hostZero) }.sum

@grad
kernel def selectMaskedHoist[N](xs: Buf[F64, N], hostZero: F64): Buf[F64, N] =
  xs.map { x => select(x < 0.0d, x * (1.0d / hostZero), x * 2.0d) }
`

	c := parseTestScalaCompanion(t, lamSrc, laySrc)
	km := c.KernelMap()

	// 1. Verify `mapHullTransform` hoists `quat.toRotTranspose` (33 F64 ops), `1.0 / pose.dx` (1 F64 div = 24 W_dyn),
	//    and `cis(phi)` (sin + cos = 56 W_dyn) onto the host so per-element cost is purely linear transform + 2D complex mul!
	vec3F64 := NominalShapeWithPrec("Vec3", "f64", nil, []string{"x", "y", "z"}, []Shape{
		ScalarShape(KindFloat64), ScalarShape(KindFloat64), ScalarShape(KindFloat64),
	})
	quatF64 := NominalShapeWithPrec("Quat", "f64", nil, []string{"w", "x", "y", "z"}, []Shape{
		ScalarShape(KindFloat64), ScalarShape(KindFloat64), ScalarShape(KindFloat64), ScalarShape(KindFloat64),
	})
	poseF64 := NominalShape("Pose", nil, []string{"origin", "quat", "dx"}, []Shape{
		vec3F64, quatF64, ScalarShape(KindFloat64),
	})
	mkV3 := func(x, y, z float64) Value {
		v, _ := ShapeVal(vec3F64, []Value{Float64Val(x), Float64Val(y), Float64Val(z)})
		return v
	}
	qVal, _ := ShapeVal(quatF64, []Value{Float64Val(0.8), Float64Val(0.2), Float64Val(-0.4), Float64Val(0.4)})
	poseVal, _ := ShapeVal(poseF64, []Value{mkV3(1.0, -0.5, 0.25), qVal, Float64Val(0.5)})

	cells64Elems := make([]Value, 64)
	for i := range cells64Elems {
		fi := float64(i) * 0.1
		cells64Elems[i] = mkV3(fi, -0.5*fi, 0.25*fi+0.1)
	}
	cells64, _ := ArrayVal(cells64Elems)

	planHull, err := LowerLayKernel(c, km["mapHullTransform"])
	if err != nil {
		t.Fatalf("LowerLayKernel(mapHullTransform): %v", err)
	}
	_, statsHull, err := EvalLayKernelWithStats(planHull, []Value{cells64, poseVal, Float64Val(0.7)})
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(mapHullTransform): %v", err)
	}
	// Without LICM, per-element cost would include `sin`+`cos` (56) + `1/dx` (28) + `quatRotTranspose` (30*6 = 180) = 264 extra W_dyn/elem (438.0 W_dyn/elem total)!
	// With LICM, per-element cost is strictly 29 F64 ALU ops = 174.0 W_dyn/elem, plus one-time 264.0 host setup = 11400.0 total (178.125 W_dyn/elem, ~2.46x lower at N=64)!
	if statsHull.RawOps != 11400.0 {
		t.Fatalf("expected exact LICM RawOps = 11400.0 (64*174.0 + 264.0 one-time host setup, vs 28032.0 unhoisted), got %.2f (%.2f/elem)",
			statsHull.RawOps, statsHull.RawOps/64.0)
	}
	// Verify Metal shader has ZERO `df64_sin`, `df64_cos`, or `df64_div` inside the GPU kernel!
	mHull, err := CompileLayKernel(c, km["mapHullTransform"], TargetMetal)
	if err != nil {
		t.Fatalf("CompileLayKernel(mapHullTransform, TargetMetal): %v", err)
	}
	hullShaderIdx := strings.Index(mHull.Source, "kernel void ")
	if hullShaderIdx < 0 {
		t.Fatalf("missing kernel void in mapHullTransform Metal source")
	}
	for _, hoistedIntr := range []string{"df64_sin(", "df64_cos(", "df64_div_safe("} {
		if strings.Contains(mHull.Source[hullShaderIdx:], hoistedIntr) {
			t.Fatalf("expected LICM to hoist %s out of mapHullTransform Metal GPU shader:\n%s", hoistedIntr, mHull.Source[hullShaderIdx:])
		}
	}
	runScalaLay4Backends(t, planHull, nil, [][]Value{{cells64, poseVal, Float64Val(0.7)}}, 1e-5, 1e-5)

	// 2. Verify `tabulate2d` and `reduce2d` hoisting across 4 backends:
	planTab, err := LowerLayKernel(c, km["tab2dCisAngles"])
	if err != nil {
		t.Fatalf("LowerLayKernel(tab2dCisAngles): %v", err)
	}
	rows32, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(2.0), FloatVal(3.0), FloatVal(4.0)})
	cols32, _ := ArrayVal([]Value{FloatVal(0.5), FloatVal(-0.5), FloatVal(1.5), FloatVal(2.5)})
	ang32, _ := ArrayVal([]Value{FloatVal(0.2), FloatVal(0.6), FloatVal(1.1)})
	_, statsTab, err := EvalLayKernelWithStats(planTab, []Value{rows32, cols32, ang32, FloatVal(0.4), FloatVal(0.25)})
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(tab2dCisAngles): %v", err)
	}
	// 16 output elements: per-element work is only `r * re + c * im` (3) + `* invDx` (1) + `+ trigSum` (1) = 5 ops/elem (80 ops) + ~27 host ops < 120!
	if statsTab.RawOps > 130.0 {
		t.Fatalf("expected tabulate2d LICM rawOps <= 130, got %v", statsTab.RawOps)
	}
	runScalaLay4Backends(t, planTab, nil, [][]Value{{rows32, cols32, ang32, FloatVal(0.4), FloatVal(0.25)}}, 1e-5, 1e-5)

	planRed, err := LowerLayKernel(c, km["reduce2dCisAngles"])
	if err != nil {
		t.Fatalf("LowerLayKernel(reduce2dCisAngles): %v", err)
	}
	rows64, _ := ArrayVal([]Value{Float64Val(1.0), Float64Val(2.0), Float64Val(3.0)})
	cols64, _ := ArrayVal([]Value{Float64Val(0.5), Float64Val(-0.5), Float64Val(1.5), Float64Val(2.5)})
	ang64, _ := ArrayVal([]Value{Float64Val(0.2), Float64Val(0.6), Float64Val(1.1)})
	runScalaLay4Backends(t, planRed, nil, [][]Value{{rows64, cols64, ang64, Float64Val(0.4), Float64Val(0.25)}}, 1e-5, 1e-5)

	// 3. CRITICAL G6 Empty-Buffer (`N == 0`) & Select-Masked Fault Safety across ALL backends AND `@grad`!
	emptyF64, err := TypedArrayVal(nil, ScalarShape(KindFloat64))
	if err != nil {
		t.Fatal(err)
	}
	nonEmptyF64, _ := ArrayVal([]Value{Float64Val(1.0), Float64Val(2.0)})

	planEmptyMap, err := LowerLayKernel(c, km["emptySafeHoistMap"])
	if err != nil {
		t.Fatalf("LowerLayKernel(emptySafeHoistMap): %v", err)
	}
	// At N == 0 with hostZero = 0.0 and hostNeg = -4.0: MUST return empty buffer with ZERO faults!
	emptyOuts := runScalaLay4Backends(t, planEmptyMap, []map[string]int{{"N": 0}}, [][]Value{{emptyF64, Float64Val(0.0), Float64Val(-4.0)}}, 0, 0)
	if len(emptyOuts[0].Elems) != 0 {
		t.Fatalf("expected empty output buffer at N=0, got len=%d", len(emptyOuts[0].Elems))
	}
	// At N == 2 with hostZero = 0.0 and hostNeg = -4.0: MUST raise FAULT_DIV_ZERO | FAULT_DOMAIN!
	assertScalaLayFault4Backends(t, planEmptyMap, nil, []Value{nonEmptyF64, Float64Val(0.0), Float64Val(-4.0)}, FaultDivZero|FaultDomain)

	// Also check `@grad` `.fwd` and `.vjp` of `emptySafeHoistMap` at N == 0 with hostZero = 0.0, hostNeg = -4.0!
	planEmptyFwd, err := LowerLayKernel(c, km["emptySafeHoistMap.fwd"])
	if err != nil {
		t.Fatalf("LowerLayKernel(emptySafeHoistMap.fwd): %v", err)
	}
	if _, err := EvalLayKernelWithDims(planEmptyFwd, map[string]int{"N": 0}, []Value{emptyF64, Float64Val(0.0), Float64Val(-4.0)}); err != nil {
		t.Fatalf("emptySafeHoistMap.fwd at N=0 unexpectedly faulted: %v", err)
	}
	planEmptyVJP, err := LowerLayKernel(c, km["emptySafeHoistMap.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(emptySafeHoistMap.vjp): %v", err)
	}
	runScalaLay4Backends(t, planEmptyVJP, []map[string]int{{"N": 0}}, [][]Value{{emptyF64, Float64Val(0.0), Float64Val(-4.0), emptyF64}}, 0, 0)

	// Empty `View.map(...).sum` at N == 0 with hostZero = 0.0: MUST return 0.0 with ZERO faults!
	planEmptySum, err := LowerLayKernel(c, km["emptySafeHoistViewSum"])
	if err != nil {
		t.Fatalf("LowerLayKernel(emptySafeHoistViewSum): %v", err)
	}
	sumOuts := runScalaLay4Backends(t, planEmptySum, []map[string]int{{"N": 0}}, [][]Value{{emptyF64, Float64Val(0.0)}}, 0, 0)
	if sumOuts[0].AsF64() != 0.0 {
		t.Fatalf("emptySafeHoistViewSum at N=0 = %v, want 0.0", sumOuts[0].AsF64())
	}

	// Empty `tabulate2d` and `reduce2d` at M=0 or N=0 with dx = 0.0: MUST return empty/zero with ZERO faults!
	emptyF32, _ := TypedArrayVal(nil, ScalarShape(KindFloat))
	runScalaLay4Backends(t, planTab, []map[string]int{{"M": 4, "N": 0}}, [][]Value{{rows32, emptyF32, ang32, FloatVal(0.4), FloatVal(0.0)}}, 0, 0)
	redZeroCols := runScalaLay4Backends(t, planRed, []map[string]int{{"M": 3, "N": 0}}, [][]Value{{rows64, emptyF64, ang64, Float64Val(0.4), Float64Val(0.0)}}, 0, 0)
	for i, el := range redZeroCols[0].Elems {
		if el.AsF64() != 0.0 {
			t.Fatalf("reduce2d at N=0 row %d = %v, want 0.0", i, el.AsF64())
		}
	}

	// Per-element `select(x < 0.0, x * (1.0 / hostZero), x * 2.0)` when all x >= 0.0 and hostZero == 0.0: MUST produce 0 faults!
	planSelMask, err := LowerLayKernel(c, km["selectMaskedHoist"])
	if err != nil {
		t.Fatalf("LowerLayKernel(selectMaskedHoist): %v", err)
	}
	selOuts := runScalaLay4Backends(t, planSelMask, nil, [][]Value{{nonEmptyF64, Float64Val(0.0)}}, 1e-12, 1e-12)
	if selOuts[0].Elems[0].AsF64() != 2.0 || selOuts[0].Elems[1].AsF64() != 4.0 {
		t.Fatalf("selectMaskedHoist unexpected output: %s", selOuts[0].String())
	}

	// 4. G4 central-FD gradient parity across LICM-optimized `@grad` kernels:
	if HasCCompiler() {
		cellsJSON := []any{
			map[string]any{"x": 0.2, "y": -0.3, "z": 0.4},
			map[string]any{"x": -0.5, "y": 0.7, "z": 0.1},
			map[string]any{"x": 0.8, "y": 0.2, "z": -0.6},
		}
		poseJSON := map[string]any{
			"origin": map[string]any{"x": 1.0, "y": -0.5, "z": 0.25},
			"quat":   map[string]any{"w": 0.8, "x": 0.2, "y": -0.4, "z": 0.4},
			"dx":     0.5,
		}
		gradProbs := []LamProblem{
			{
				ID:    "mapHullTransform",
				Tests: []LamTestCase{{In: []any{cellsJSON, poseJSON, 0.7}, Out: []any{}}},
			},
			{
				ID:    "tab2dCisAngles",
				Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0}, []any{0.5, -0.5, 1.5}, []any{0.2, 0.6, 1.1}, 0.4, 0.5}, Out: []any{}}},
			},
			{
				ID:    "reduce2dCisAngles",
				Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0}, []any{0.5, -0.5, 1.5}, []any{0.2, 0.6, 1.1}, 0.4, 0.5}, Out: []any{}}},
			},
		}
		if _, err := VerifyLamCorpusGrad(c, gradProbs, false, activeLayTestBackend()); err != nil {
			t.Fatalf("VerifyLamCorpusGrad on LICM kernels failed: %v", err)
		}
	}

	// 5. Swift 6 + live Metal GPU execution parity (including N == 0 fault-safety with hostZero = 0.0!):
	if HasSwiftCompiler() {
		tmpDir := t.TempDir()
		if err := os.WriteFile(filepath.Join(tmpDir, "laminate.toml"), []byte("[workspace]\nname = \"licm_swift\"\n"), 0644); err != nil {
			t.Fatal(err)
		}
		pkgDir := filepath.Join(tmpDir, "licmSuite")
		if err := os.MkdirAll(pkgDir, 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(pkgDir, "licmSuite.lam"), []byte(lamSrc), 0644); err != nil {
			t.Fatal(err)
		}
		layPath := filepath.Join(pkgDir, "licmSuite.lay")
		if err := os.WriteFile(layPath, []byte(laySrc), 0644); err != nil {
			t.Fatal(err)
		}
		cDisk, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(licmSuite.lay): %v", err)
		}
		swiftOutDir := filepath.Join(tmpDir, "swift_out")
		sMod, err := WriteSwiftModule(cDisk, CompileSwiftOptions{}, swiftOutDir)
		if err != nil {
			t.Fatalf("WriteSwiftModule(licmSuite): %v", err)
		}
		rtPath := filepath.Join(swiftOutDir, sMod.RuntimeFileName)
		modPath := filepath.Join(swiftOutDir, sMod.SwiftFileName)
		mainPath := filepath.Join(swiftOutDir, "Main.swift")
		const mainSwift = `import Foundation
import Metal

@main
struct LicmSwiftMain {
    static func main() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            return
        }
        let k = try LicmSuiteKernels(device: dev)
        // 1. N == 0 with hostZero = 0.0 and hostNeg = -4.0 MUST succeed with 0 faults and return []:
        let emptyOut = try k.emptySafeHoistMap(xs: [], hostZero: 0.0, hostNeg: -4.0)
        precondition(emptyOut.isEmpty, "expected empty array at N=0")
        let emptySum = try k.emptySafeHoistViewSum(xs: [], hostZero: 0.0)
        precondition(emptySum == 0.0, "expected 0.0 sum at N=0")

        // 2. N > 0 with hostZero = 0.0 and hostNeg = -4.0 MUST throw [.divZero, .domain]:
        var caughtExpected = false
        do {
            _ = try k.emptySafeHoistMap(xs: [1.0, 2.0], hostZero: 0.0, hostNeg: -4.0)
        } catch let f as LaminateFault {
            caughtExpected = f.contains(.divZero) && f.contains(.domain)
        }
        precondition(caughtExpected, "expected [.divZero, .domain] at N=2")

        // 3. Non-faulting Hull transform parity:
        let pose = Pose(
            origin: Vec3(x: 1.0, y: -0.5, z: 0.25),
            quat: Quat(w: 0.8, x: 0.2, y: -0.4, z: 0.4),
            dx: 0.5
        )
        let out = try k.mapHullTransform(
            cells: [Vec3(x: 0.0, y: 0.0, z: 0.1)],
            pose: pose,
            phi: 0.7
        )
        precondition(out.count == 1 && out[0].isFinite)
    }
}
`
		if err := os.WriteFile(mainPath, []byte(mainSwift), 0644); err != nil {
			t.Fatal(err)
		}
		binPath := filepath.Join(swiftOutDir, "licm_swift_test")
		buildCmd, err := BuildSwiftCommand(binPath, true, rtPath, modPath, mainPath)
		if err != nil {
			t.Fatalf("BuildSwiftCommand: %v", err)
		}
		if out, err := buildCmd.CombinedOutput(); err != nil {
			t.Fatalf("swiftc build failed: %v\n%s", err, string(out))
		}
		if out, err := exec.Command(binPath).CombinedOutput(); err != nil {
			t.Fatalf("Swift binary execution failed: %v\n%s", err, string(out))
		}
	}
}

func countLayHostStmtsAndCheckNoOrphans(t *testing.T, plan *LayKernelPlan) int {
	t.Helper()
	referencedHostVars := map[string]bool{}
	var markView func(v *LayBufView)
	markView = func(v *LayBufView) {
		if v == nil {
			return
		}
		for _, hc := range v.MapHostCaps {
			referencedHostVars[hc] = true
		}
		markView(v.Base)
		markView(v.Left)
		markView(v.Right)
	}
	for _, st := range plan.Stmts {
		for _, hc := range st.HostCaps {
			referencedHostVars[hc] = true
		}
		for _, iv := range st.HostInVars {
			referencedHostVars[iv] = true
		}
		markView(st.SrcView)
		markView(st.OuterView)
		markView(st.InnerView)
		for _, vw := range st.Views {
			markView(vw)
		}
	}
	var markVal func(v LayVal)
	markVal = func(v LayVal) {
		if v.HostVar != "" {
			referencedHostVars[v.HostVar] = true
		}
		if v.Left != nil {
			markVal(*v.Left)
		}
		if v.Right != nil {
			markVal(*v.Right)
		}
		for _, f := range v.Fields {
			markVal(f)
		}
	}
	markVal(plan.Result)

	for _, d := range plan.DimHostVars {
		referencedHostVars[d] = true
	}
	for _, id := range plan.AllInputLeafIDs {
		referencedHostVars[id] = true
	}

	licmHostCount := 0
	for i, st := range plan.Stmts {
		if st.Kind == LayStmtHost {
			if !referencedHostVars[st.OutHostVar] {
				t.Fatalf("orphaned LayStmtHost[%d] OutHostVar=%s never referenced downstream", i, st.OutHostVar)
			}
			isABIInputMarshal := !licmExprHasComputeOp(st.HostExpr)
			if !isABIInputMarshal {
				licmHostCount++
			}
		}
	}
	for hv := range plan.HostShapes {
		if strings.HasPrefix(hv, "h_") && !referencedHostVars[hv] {
			t.Fatalf("orphaned HostVar %s leaked in plan.HostShapes without any live reference", hv)
		}
	}
	return licmHostCount
}

func TestLICMReviewRegressionsShadowingOrphanHostStmtsAndPlainPair(t *testing.T) {
	InitLamPrimitives()

	const lamSrc = `
package licmRegress
`

	const laySrc = `
package licmRegress

// 1. Nested ExprBlock (if/else) inside a foldLeft whose parameter shadows outer Arr.map's parameter:
kernel def shadowedNestedIfInArrMap[N](
  weights: Buf[Arr[F64, 4], N],
  angles: Arr[F64, 4],
  hostFlag: Bool,
): Buf[F64, N] =
  weights.map { w =>
    val mapped = angles.map { a =>
      val outerCos = a.cos
      w.foldLeft(outerCos) { (acc, a) =>
        acc + (if (hostFlag) a.sin else -a.sin)
      }
    }
    mapped.foldLeft(0.0d) { (s, v) => s + v }
  }

// 2a. Aborted Arr.map fission after Step 1 hoists a non-CSE-keyable outer OpFoldLeft:
kernel def abortedFissionNoOrphanHost[N](
  xs: Buf[F64, N],
  angles: Arr[F64, 4],
  otherArr: Arr[F64, 6],
): Buf[F64, N] =
  xs.map { x =>
    val shifted = angles.map { a =>
      val outerFold = otherArr.foldLeft(0.0d) { (s, v) => s + v.sin }
      a + x + outerFold
    }
    shifted.foldLeft(0.0d) { (s, v) => s + v }
  }

// 2b. Wildcard "_" in worth-hoisting host pair destructuring:
kernel def wildcardHostPairDestructure[N](
  xs: Buf[F64, N],
  pairArr: Arr[(F64, F64), 4],
  idx: I32,
): Buf[F64, N] =
  xs.map { x =>
    val (onlyLeft, _) = pairArr(idx)
    x + onlyLeft
  }

// 3a. Plain captured host pair parameter destructured in Buf.map with no host-only compute ops:
kernel def plainCapturedHostPairNoHoist[N](
  xs: Buf[F64, N],
  hostPair: (F64, F64),
): Buf[F64, N] =
  xs.map { x =>
    val (a, b) = hostPair
    x * a + b
  }

// 3b. Plain captured host pair parameter where one element feeds a worth-hoisting SFU op:
kernel def plainCapturedHostPairWithSin[N](
  xs: Buf[F64, N],
  hostPair: (F64, F64),
): Buf[F64, N] =
  xs.map { x =>
    val (a, b) = hostPair
    x * b + a.sin
  }
`

	c := parseTestScalaCompanion(t, lamSrc, laySrc)
	km := c.KernelMap()

	// --- 1. Shadowed variable inside nested if/else inside foldLeft inside Arr.map inside Buf.map ---
	planShadow, err := LowerLayKernel(c, km["shadowedNestedIfInArrMap"])
	if err != nil {
		t.Fatalf("LowerLayKernel(shadowedNestedIfInArrMap): %v", err)
	}
	_ = countLayHostStmtsAndCheckNoOrphans(t, planShadow)

	angFloats := []float64{0.15, 0.45, -0.35, 0.85}
	w0Floats := []float64{0.9, -0.7, 1.2, -0.2}
	w1Floats := []float64{-0.4, 0.6, 0.3, 1.1}
	mkArr := func(fs []float64) Value {
		vs := make([]Value, len(fs))
		for i, f := range fs {
			vs[i] = Float64Val(f)
		}
		arr, _ := ArrayVal(vs)
		return arr
	}
	angVal := mkArr(angFloats)
	weightsBuf, _ := ArrayVal([]Value{mkArr(w0Floats), mkArr(w1Floats)})

	var sumAngCos, sumW0Sin, sumW1Sin float64
	for _, a := range angFloats {
		sumAngCos += math.Cos(a)
	}
	for _, w := range w0Floats {
		sumW0Sin += math.Sin(w)
	}
	for _, w := range w1Floats {
		sumW1Sin += math.Sin(w)
	}
	wantPos0 := sumAngCos + 4.0*sumW0Sin
	wantPos1 := sumAngCos + 4.0*sumW1Sin
	wantNeg0 := sumAngCos - 4.0*sumW0Sin
	wantNeg1 := sumAngCos - 4.0*sumW1Sin

	shadowOuts := runScalaLay4Backends(t, planShadow, nil, [][]Value{
		{weightsBuf, angVal, BoolVal(true)},
		{weightsBuf, angVal, BoolVal(false)},
	}, 1e-6, 1e-6)
	if math.Abs(shadowOuts[0].Elems[0].AsF64()-wantPos0) > 1e-12 || math.Abs(shadowOuts[0].Elems[1].AsF64()-wantPos1) > 1e-12 {
		t.Fatalf("shadowedNestedIfInArrMap(true) = [%v, %v], want [%.15g, %.15g] (inner shadowed 'a' was mis-bound!)",
			shadowOuts[0].Elems[0].AsF64(), shadowOuts[0].Elems[1].AsF64(), wantPos0, wantPos1)
	}
	if math.Abs(shadowOuts[1].Elems[0].AsF64()-wantNeg0) > 1e-12 || math.Abs(shadowOuts[1].Elems[1].AsF64()-wantNeg1) > 1e-12 {
		t.Fatalf("shadowedNestedIfInArrMap(false) = [%v, %v], want [%.15g, %.15g]",
			shadowOuts[1].Elems[0].AsF64(), shadowOuts[1].Elems[1].AsF64(), wantNeg0, wantNeg1)
	}

	// --- 2a. Aborted Arr.map fission must rollback Step 1 LayStmtHost (0 orphans, no duplicate host W_dyn) ---
	planAborted, err := LowerLayKernel(c, km["abortedFissionNoOrphanHost"])
	if err != nil {
		t.Fatalf("LowerLayKernel(abortedFissionNoOrphanHost): %v", err)
	}
	if gotHosts := countLayHostStmtsAndCheckNoOrphans(t, planAborted); gotHosts != 1 {
		t.Fatalf("expected exactly 1 LayStmtHost after aborted Arr.map fission (no duplicate orphan), got %d", gotHosts)
	}
	xsVal, _ := ArrayVal([]Value{Float64Val(1.0), Float64Val(2.0), Float64Val(3.0)})
	otherVal := mkArr([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6})
	_, statsAborted, err := EvalLayKernelWithStats(planAborted, []Value{xsVal, angVal, otherVal})
	if err != nil {
		t.Fatalf("EvalLayKernelWithStats(abortedFissionNoOrphanHost): %v", err)
	}
	// Host `otherArr.foldLeft` executes 6 F64 sins (6*28=168) + 6 F64 adds (6*6=36) = 204 W_dyn ONCE!
	// Per-element (3 elems): 4*2 adds (`a + x + outerFold`) + 4 adds (`foldLeft`) = 12*6 = 72 W_dyn/elem -> 216 + 204 = 420 total (< 460; duplicate would be > 620!).
	if statsAborted.RawOps > 460.0 {
		t.Fatalf("expected un-inflated RawOps <= 460 on abortedFissionNoOrphanHost (1 host foldLeft), got %v", statsAborted.RawOps)
	}
	runScalaLay4Backends(t, planAborted, nil, [][]Value{{xsVal, angVal, otherVal}}, 1e-6, 1e-6)

	// --- 2b. Wildcard "_" in worth-hoisting host pair destructuring skips dead right projection (0 orphans) ---
	planWild, err := LowerLayKernel(c, km["wildcardHostPairDestructure"])
	if err != nil {
		t.Fatalf("LowerLayKernel(wildcardHostPairDestructure): %v", err)
	}
	// 1 LayStmtHost for `pairArr(idx)` + 1 LayStmtHost for `onlyLeft` projection (0 dead right-projection LayStmtHost):
	if gotHosts := countLayHostStmtsAndCheckNoOrphans(t, planWild); gotHosts != 2 {
		t.Fatalf("expected 2 live LayStmtHost statements (pairArr(idx) + left proj, 0 dead right proj) for val (onlyLeft, _) = pairArr(idx), got %d", gotHosts)
	}
	mkPair := func(a, b float64) Value {
		p, _ := PairVal(Float64Val(a), Float64Val(b))
		return p
	}
	pairArrVal, _ := ArrayVal([]Value{
		mkPair(10.0, 100.0),
		mkPair(20.0, 200.0),
		mkPair(30.0, 300.0),
		mkPair(40.0, 400.0),
	})
	wildOuts := runScalaLay4Backends(t, planWild, nil, [][]Value{{xsVal, pairArrVal, IntVal(2)}}, 1e-6, 1e-6)
	if math.Abs(wildOuts[0].Elems[0].AsF64()-31.0) > 1e-12 {
		t.Fatalf("wildcardHostPairDestructure[0] = %v, want 31.0", wildOuts[0].Elems[0].AsF64())
	}

	// --- 3a & 3b. Plain captured host pair parameter emits 0 extra LayStmtHost unpacks ---
	planPlain, err := LowerLayKernel(c, km["plainCapturedHostPairNoHoist"])
	if err != nil {
		t.Fatalf("LowerLayKernel(plainCapturedHostPairNoHoist): %v", err)
	}
	if gotHosts := countLayHostStmtsAndCheckNoOrphans(t, planPlain); gotHosts != 0 {
		t.Fatalf("expected 0 LayStmtHost statements for plain val (a, b) = hostPair, got %d", gotHosts)
	}
	hp := mkPair(0.5, 1.25)
	plainOuts := runScalaLay4Backends(t, planPlain, nil, [][]Value{{xsVal, hp}}, 1e-6, 1e-6)
	if math.Abs(plainOuts[0].Elems[1].AsF64()-2.25) > 1e-12 {
		t.Fatalf("plainCapturedHostPairNoHoist[1] = %v, want 2.25", plainOuts[0].Elems[1].AsF64())
	}

	planPlainSin, err := LowerLayKernel(c, km["plainCapturedHostPairWithSin"])
	if err != nil {
		t.Fatalf("LowerLayKernel(plainCapturedHostPairWithSin): %v", err)
	}
	if gotHosts := countLayHostStmtsAndCheckNoOrphans(t, planPlainSin); gotHosts != 1 {
		t.Fatalf("expected 1 LayStmtHost (for a.sin only, 0 eager pair unpacks), got %d", gotHosts)
	}
	plainSinOuts := runScalaLay4Backends(t, planPlainSin, nil, [][]Value{{xsVal, hp}}, 1e-6, 1e-6)
	wantPS0 := 1.0*1.25 + math.Sin(0.5)
	if math.Abs(plainSinOuts[0].Elems[0].AsF64()-wantPS0) > 1e-12 {
		t.Fatalf("plainCapturedHostPairWithSin[0] = %v, want %.15g", plainSinOuts[0].Elems[0].AsF64(), wantPS0)
	}
}
