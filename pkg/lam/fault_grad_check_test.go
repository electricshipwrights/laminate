package lam

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func activeCheckBackend() string {
	if HasMetalDevice() {
		return "all"
	}
	if HasCCompiler() {
		return "c-emu"
	}
	return "vm"
}

func TestFaultBitsValueCarriedSelectElseAndZeroWDyn(t *testing.T) {
	InitLamPrimitives()
	ptsJSON := []any{
		map[string]any{"x": 1.0, "y": 2.0},
		map[string]any{"x": 3.0, "y": 4.0},
		map[string]any{"x": 5.0, "y": 6.0},
	}

	// At negX = -9.0 (< -1e-6), d = 0.0, id = 0, i = -5 (OOB), bigX = 1000.0 (exp -> +Inf):
	// Every single faulted subexpression is discarded by `select(...)` or unused tuple destructuring!
	const lamSrc = `
package faultGuard

case class Vec2(x, y)

def invHelper(d) = 1.0 / d
`
	const laySrc = `
package faultGuard

kernel def guardedOps(
  negX: F32,
  d: F32,
  n: I32,
  id: I32,
  pts: Arr[Vec2[F32], 3],
  i: I32,
  bigX: F32,
): F32 = {
  val fDiv = select(d == 0.0f, 42.0f, invHelper(d))
  val iDiv = select(id == 0, 10, n / id)
  val iMod = select(id == 0, 5, n % id)
  val sq = select(negX >= 0.0f, negX.sqrt, 3.0f)
  val v = select(i >= 0 && i < 3, pts(i), Vec2(7.0f, 8.0f))
  val ovf = select(bigX < 10.0f, bigX.exp, 2.0f)
  val deadPair = (1.0f / d, 1.5f)
  val (_, liveSlot) = deadPair
  fDiv + iDiv + iMod + sq + v.x + ovf + liveSlot
}

kernel def condTaintSelect(n: F32, d: F32): F32 =
  select((n / d) > 0.5f, 1.0f, 2.0f)

kernel def condTaintBranch(n: F32, d: F32): F32 =
  if ((n / d) > 0.5f) 1.0f else 2.0f

kernel def idxTaintAt(arr: Arr[F32, 3], d: I32): F32 =
  arr(0 / d)

kernel def nanCompareSelect(x: F32): F32 =
  select(x > 0.0f, 1.0f, 2.0f)

kernel def foldSelectDiscard(ds: Arr[F32, 4]): F32 =
  ds.foldLeft(0.0f) { (acc, d) =>
    select(d == 0.0f, acc, acc + (1.0f / d))
  }
`
	cClean := singleKernelCorpus(parseTestScalaCompanion(t, lamSrc, laySrc))

	probs := []LamProblem{
		{
			ID: "guardedOps",
			Tests: []LamTestCase{
				{
					In:  []any{-9.0, 0.0, 17, 0, ptsJSON, -5, 1000.0},
					Out: 70.5, // 42 + 10 + 5 + 3 + 7 + 2 + 1.5
				},
			},
		},
		{
			ID: "condTaintSelect",
			Tests: []LamTestCase{
				{In: []any{2.0, 2.0}, Out: 1.0},
				{In: []any{1.0, 0.0}, Fault: "FAULT_DIV_ZERO"},
			},
		},
		{
			ID: "condTaintBranch",
			Tests: []LamTestCase{
				{In: []any{2.0, 2.0}, Out: 1.0},
				{In: []any{1.0, 0.0}, Fault: "FAULT_DIV_ZERO"},
			},
		},
		{
			ID: "idxTaintAt",
			Tests: []LamTestCase{
				{In: []any{[]any{10.0, 20.0, 30.0}, 2}, Out: 10.0},
				{In: []any{[]any{10.0, 20.0, 30.0}, 0}, Fault: "FAULT_DIV_ZERO"},
			},
		},
		{
			ID: "nanCompareSelect",
			Tests: []LamTestCase{
				{In: []any{3.0}, Out: 1.0},
				{In: []any{"NaN"}, Fault: "FAULT_NONFINITE"},
				{In: []any{"+Inf"}, Fault: "FAULT_NONFINITE"},
			},
		},
		{
			ID: "foldSelectDiscard",
			Tests: []LamTestCase{
				{In: []any{[]any{2.0, 0.0, 4.0, 0.0}}, Out: 0.75},
			},
		},
	}

	backend := "vm"
	if HasMetalDevice() {
		backend = "all"
	} else if HasCCompiler() {
		backend = "both"
	}
	results, err := VerifyLamCorpus(cClean, probs, true, backend)
	if err != nil {
		t.Fatalf("VerifyLamCorpus(%s) failed: %v\nresults=%+v", backend, err, results)
	}
	if HasCCompiler() && backend != "all" {
		if _, err := VerifyLamCorpus(cClean, probs, true, "c-emu"); err != nil {
			t.Fatalf("VerifyLamCorpus(c-emu) failed: %v", err)
		}
	}

	// Verify 0 W_dyn overhead from fault taint tracking:
	// `condTaintSelect` executes `/` (4.0), `>` (1.0), and `select` (1.0) = 6.0 W_dyn exactly.
	vm := NewVM(cClean)
	kdSel := cClean.KernelMap()["condTaintSelect"]
	if _, err := vm.EvalKernel(kdSel, []Value{FloatVal(2.0), FloatVal(2.0)}); err != nil {
		t.Fatalf("VM EvalKernel(condTaintSelect): %v", err)
	}
	if vm.DynamicOpCost() != 6.0 {
		t.Fatalf("expected exact 6.0 W_dyn (0 fault taint overhead), got %v", vm.DynamicOpCost())
	}
}

func TestG6FixtureFaultParityAndMissingF64WideningDiagnostic(t *testing.T) {
	InitLamPrimitives()
	const src = `
package g6Suite

kernel def f64Div(a: F64, b: F64): F64 = a / b
kernel def f64Sqrt(x: F64): F64 = x.sqrt
kernel def expOverflowF32(x: F32): F32 = x.exp
kernel def multiFault(arr: Arr[F32, 3], d: F32, i: I32): F32 =
  (1.0f / d) + arr(i)

kernel def thinPanelBadF32(base: F32, delta: F32): F32 =
  1.0f / ((base + delta) - base)

kernel def thinPanelGoodF64(base: F32, delta: F32): F64 =
  1.0d / ((base.toF64 + delta.toF64) - base.toF64)
`
	c := singleKernelCorpus(parseTestScalaLay(t, src))

	// Use an exact binary power-of-two `delta = 2^-24` (~5.96e-8): bit-exact in both binary32 and binary64,
	// while `(10.0f + 2^-24f) - 10.0f == 0.0f` in f32 (ulp(10.0f) = 2^-20)!
	exactDelta := math.Ldexp(1.0, -24)

	faultProbs := []LamProblem{
		{
			ID: "f64Div",
			Tests: []LamTestCase{
				{In: []any{6.0, 2.0}, Out: 3.0},
				{In: []any{6.0, 0.0}, Fault: "FAULT_DIV_ZERO"},
			},
		},
		{
			ID: "f64Sqrt",
			Tests: []LamTestCase{
				{In: []any{9.0}, Out: 3.0},
				{In: []any{-5e-7}, Out: 0.0},
				{In: []any{-2.0}, Fault: "FAULT_DOMAIN"},
			},
		},
		{
			ID: "expOverflowF32",
			Tests: []LamTestCase{
				{In: []any{0.0}, Out: 1.0},
				{In: []any{1000.0}, Fault: "FAULT_NONFINITE"},
			},
		},
		{
			ID: "multiFault",
			Tests: []LamTestCase{
				{In: []any{[]any{1.0, 2.0, 3.0}, 0.0, 99}, Fault: "FAULT_DIV_ZERO|FAULT_OOB"},
			},
		},
		{
			ID: "thinPanelGoodF64",
			Tests: []LamTestCase{
				{In: []any{10.0, exactDelta}, Out: 1.0 / exactDelta},
			},
		},
	}

	backend := "vm"
	if HasMetalDevice() {
		backend = "all"
	} else if HasCCompiler() {
		backend = "both"
	}
	if _, err := VerifyLamCorpus(c, faultProbs, false, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(%s) on G6 fault suite failed: %v", backend, err)
	}

	if HasCCompiler() {
		// Missing `f64` widening on valid thin-panel geometry: 64-bit C succeeds (`2^24`), while `c-emu` / `metal`
		// cancels `(10.0f + 2^-24f) - 10.0f` to `0.0f` and raises `FAULT_DIV_ZERO` with the §6.1 widening hint!
		badProbs := []LamProblem{
			{
				ID: "thinPanelBadF32",
				Tests: []LamTestCase{
					{In: []any{10.0, exactDelta}, Out: 1.0 / exactDelta},
				},
			},
		}
		splitBackend := "all"
		if !HasMetalDevice() {
			if _, cErr := VerifyLamCorpus(c, badProbs, false, "c"); cErr != nil {
				t.Fatalf("expected 64-bit C oracle to succeed on thinPanelBadF32, got %v", cErr)
			}
			_, ceErr := VerifyLamCorpus(c, badProbs, false, "c-emu")
			if ceErr == nil || !strings.Contains(ceErr.Error(), "FAULT_DIV_ZERO") {
				t.Fatalf("expected FAULT_DIV_ZERO on c-emu thinPanelBadF32, got %v", ceErr)
			}
		} else {
			_, allErr := VerifyLamCorpus(c, badProbs, false, splitBackend)
			if allErr == nil || !strings.Contains(allErr.Error(), "missing 'f64' widening") {
				t.Fatalf("expected missing 'f64' widening diagnostic on thinPanelBadF32, got %v", allErr)
			}
		}
	}
}

func TestExhaustive3072CoordinateG4GradCheckAndFirstClassMetalVJPParity(t *testing.T) {
	if !HasCCompiler() {
		t.Skip("lam check -grad requires a working C99 compiler")
	}
	InitLamPrimitives()

	// 1. 256-panel (`256 * 12 = 3,072` active vertex coordinates!) hydrodynamic wave-weighted panel surface kernel in `F64` (`df64` on Metal),
	// PLUS a guarded `select` kernel differentiated at the exact guard boundary `d = 0.0` for first-class `.vjp` fault parity!
	const lamSrc = `
package hydroG4

case class Vec3(x, y, z) {
  def +(other) = Vec3(x + other.x, y + other.y, z + other.z)
  def -(other) = Vec3(x - other.x, y - other.y, z - other.z)
  def scale(s) = Vec3(x * s, y * s, z * s)
  def cross(other) = Vec3(
    y * other.z - z * other.y,
    z * other.x - x * other.z,
    x * other.y - y * other.x,
  )
  def normSq = x.sq + y.sq + z.sq
}

case class Panel(p0, p1, p2, p3)

extension (x: Num) {
  def sq = x * x
}

def panelFluxTerm(p, k) = {
  val e1 = p.p1 - p.p0 + (p.p2 - p.p3)
  val e2 = p.p3 - p.p0 + (p.p2 - p.p1)
  val nrm = e1.cross(e2)
  val area = (nrm.normSq + 1e-18).sqrt * 0.25
  val cen = (p.p0 + p.p1 + p.p2 + p.p3).scale(0.25)
  val atten = (k * cen.z).exp
  val phase = (k * (cen.x * 0.8 + cen.y * 0.6)).cos
  area * atten * phase
}
`
	const laySrc = `
package hydroG4

@grad
kernel def panelWaveFlux[N](panels: Buf[Panel[Vec3[F64]], N], modeTag: I32): F64 = {
  val k = select(modeTag > 0, 1.25d, 0.75d)
  panels.view.map { p => panelFluxTerm(p, k) }.sum
}

@grad
kernel def guardedSinc(n: F32, d: F32): F32 =
  select(d == 0.0f, 0.0f, n.sin / d)

@grad
kernel def unguardedDiv(n: F32, d: F32): F32 =
  n / d
`
	c := parseTestScalaCompanion(t, lamSrc, laySrc)

	// Build 256 submerged hull panels (`256 * 12 = 3,072` active coordinates + `modeTag: I32` omitted from `Grad`!).
	const numPanels = 256
	panelsJSON := make([]any, numPanels)
	for p := 0; p < numPanels; p++ {
		ix := p % 16
		iz := p / 16
		x0 := -4.0 + 0.5*float64(ix)
		x1 := x0 + 0.45
		z0 := -2.5 + 0.12*float64(iz)
		z1 := z0 + 0.11
		y00 := 0.6 * (1.0 - (x0/5.0)*(x0/5.0)) * (1.0 + 0.2*z0)
		y10 := 0.6 * (1.0 - (x1/5.0)*(x1/5.0)) * (1.0 + 0.2*z0)
		y11 := 0.6 * (1.0 - (x1/5.0)*(x1/5.0)) * (1.0 + 0.2*z1)
		y01 := 0.6 * (1.0 - (x0/5.0)*(x0/5.0)) * (1.0 + 0.2*z1)
		mkV := func(x, y, z float64) map[string]any {
			return map[string]any{"x": x, "y": y, "z": z}
		}
		panelsJSON[p] = map[string]any{
			"p0": mkV(x0, y00, z0),
			"p1": mkV(x1, y10, z0),
			"p2": mkV(x1, y11, z1),
			"p3": mkV(x0, y01, z1),
		}
	}

	backend := "both"
	if HasMetalDevice() {
		backend = "all"
	}

	probs3072 := []LamProblem{
		{
			ID:         "panelWaveFlux",
			GradActive: []bool{true, false}, // 3,072 panel vertex coordinates active, non-float modeTag inactive
			Tests: []LamTestCase{
				{
					In:  []any{panelsJSON, 1.0},
					Out: []any{}, // placeholder allowed when running VerifyLamCorpusGrad directly
				},
			},
		},
	}

	gradRes, err := VerifyLamCorpusGrad(c, probs3072, false, backend)
	if err != nil {
		t.Fatalf("VerifyLamCorpusGrad(3,072-coord Panel[256], backend=%s) failed: %v\n%+v", backend, err, gradRes)
	}
	if len(gradRes) != 1 || gradRes[0].ActiveCoords != 3072 {
		t.Fatalf("expected 3,072 active coordinates, got %+v", gradRes)
	}
	if gradRes[0].MedianRelErr > G4MaxMedianRelErr || gradRes[0].MaxRelErr > G4MaxWorstRelErr {
		t.Fatalf("G4 threshold breach: med=%e, max=%e", gradRes[0].MedianRelErr, gradRes[0].MaxRelErr)
	}

	// 2. Check synthesized first-class `.vjp` kernels directly via `VerifyLamCorpus` (-backend all):
	vjpProbs := []LamProblem{
		{
			// At d = 0.0, guardedSinc's unselected else arm `n.sin / d` must NOT execute or set FAULT_DIV_ZERO in reverse mode!
			ID: "guardedSinc.vjp",
			Tests: []LamTestCase{
				{
					In:  []any{0.7, 0.0, 1.0},
					Out: map[string]any{"n": 0.0, "d": 0.0},
				},
				{
					In:  []any{0.5, 2.0, 1.0},
					Out: map[string]any{"n": math.Cos(0.5) / 2.0, "d": -math.Sin(0.5) / 4.0},
				},
			},
		},
		{
			// Unguarded `n / d` VJP at d = 0.0 MUST raise FAULT_DIV_ZERO identically across VM, C99, c-emu, and Metal!
			ID: "unguardedDiv.vjp",
			Tests: []LamTestCase{
				{
					In:    []any{3.0, 0.0, 1.0},
					Fault: "FAULT_DIV_ZERO",
				},
			},
		},
	}
	if _, err := VerifyLamCorpus(c, vjpProbs, false, backend); err != nil {
		t.Fatalf("First-class VJP VerifyLamCorpus(%s) failed: %v", backend, err)
	}
	if _, err := VerifyLamCorpusGrad(c, []LamProblem{
		{
			ID: "guardedSinc",
			Tests: []LamTestCase{
				{In: []any{0.5, 2.0}, Out: math.Sin(0.5) / 2.0},
			},
		},
	}, false, backend); err != nil {
		t.Fatalf("VerifyLamCorpusGrad using existing corpus VJP failed: %v", err)
	}

	// 3. Verify `VerifyLamCorpusGrad` catches a corrupted custom `grad` override (`1.95 * x * dOut`) (G4 enforcement)
	//    and rejects unjustified `grad_skip`:
	cBadVJP := parseTestScalaLay(t, `
package badAD

@grad
kernel def sqVal(x: F32): F32 = x * x

grad sqVal {
  opaque type Tape = F32
  case class Grad(x: F32)
  def fwd(x: F32): (F32, Tape) = (x * x, x)
  def bwd(tape: Tape, dOut: F32): Grad = Grad(1.95f * tape * dOut)
}
`)
	badProb := []LamProblem{
		{
			ID:    "sqVal",
			Tests: []LamTestCase{{In: []any{3.0}, Out: 9.0}},
		},
	}
	if _, err := VerifyLamCorpusGrad(cBadVJP, badProb, true, "c"); err == nil || !strings.Contains(err.Error(), "G4 FD mismatch") {
		t.Fatalf("expected G4 FD mismatch on corrupted 1.95*x VJP, got %v", err)
	}
	unjustifiedSkip := []LamProblem{
		{
			ID:       "sqVal",
			GradSkip: true,
			Tests:    []LamTestCase{{In: []any{3.0}, Out: 9.0}},
		},
	}
	if _, err := VerifyLamCorpusGrad(cBadVJP, unjustifiedSkip, true, "c"); err == nil || !strings.Contains(err.Error(), "grad_skip_reason") {
		t.Fatalf("expected missing grad_skip_reason error, got %v", err)
	}
}

func TestPR5ReviewFixes(t *testing.T) {
	InitLamPrimitives()

	// 1. Exact `-1e-6` boundary for `F64` `sqrt` returns `0.0` cleanly on VM, C, c-emu, and Metal, while `< -1e-6` raises FAULT_DOMAIN.
	const srcSqrt64 = `
package sqrt64Edge
@grad
kernel def sqrt64(x: F64): F64 = x.sqrt
`
	cSq64 := parseTestScalaLay(t, srcSqrt64)
	cSq64Single := singleKernelCorpus(cSq64)
	probsSq64 := []LamProblem{{
		ID: "sqrt64",
		Tests: []LamTestCase{
			{In: []any{-1e-6}, Out: 0.0},
			{In: []any{-1.01e-6}, Fault: "FAULT_DOMAIN"},
		},
	}}
	backendSq := "vm"
	if HasCCompiler() {
		backendSq = "c-emu"
		if _, err := VerifyLamCorpus(cSq64Single, probsSq64, true, "both"); err != nil {
			t.Fatalf("Finding #1 VerifyLamCorpus(both) f64 sqrt -1e-6 failed: %v", err)
		}
	}
	if _, err := VerifyLamCorpus(cSq64Single, probsSq64, true, backendSq); err != nil {
		t.Fatalf("Finding #1 VerifyLamCorpus(%s) f64 sqrt -1e-6 failed: %v", backendSq, err)
	}

	// 2. `grad_active` works cleanly when resident `.vjp` and `Grad` shape exist in the corpus.
	if HasCCompiler() {
		const srcResMask = `
package resMask
@grad
kernel def prod(x: F32, tag: I32): F32 =
  x * x * select(tag > 0, 2.5f, 1.0f)
`
		cWithResidentVJP := parseTestScalaLay(t, srcResMask)
		probsMasked := []LamProblem{{
			ID:         "prod",
			GradActive: []bool{true, false},
			Tests:      []LamTestCase{{In: []any{3.0, 1.0}, Out: 22.5}},
		}}
		grRes, err := VerifyLamCorpusGrad(cWithResidentVJP, probsMasked, false, "c-emu")
		if err != nil {
			t.Fatalf("Finding #2 VerifyLamCorpusGrad with grad_active + resident VJP failed: %v", err)
		}
		if len(grRes) != 1 || grRes[0].ActiveCoords != 1 {
			t.Fatalf("Finding #2 expected 1 active coordinate, got %+v", grRes)
		}

		// 3. Per-test `grad_skip` requires `grad_skip_reason`, all-skipped/all-fault problems report `Skipped: true` (never `PASS 0/0`),
		// and malformed custom `grad` blocks (`Grad(x: I32)` or omitted active `x` in `Grad()`) fail loudly in Pass 0!
		probsNoReason := []LamProblem{{
			ID:    "prod",
			Tests: []LamTestCase{{In: []any{3.0, 1.0}, Out: 22.5, GradSkip: true}},
		}}
		if _, err := VerifyLamCorpusGrad(cWithResidentVJP, probsNoReason, true, "c"); err == nil || !strings.Contains(err.Error(), "grad_skip_reason") {
			t.Fatalf("Finding #3a expected per-test grad_skip without reason to fail, got %v", err)
		}
		probsAllFault := []LamProblem{{
			ID:    "sqrt64",
			Tests: []LamTestCase{{In: []any{-2.0}, Fault: "FAULT_DOMAIN"}},
		}}
		resAllFault, err := VerifyLamCorpusGrad(cSq64, probsAllFault, true, "c")
		if err != nil || len(resAllFault) != 1 || !resAllFault[0].Skipped {
			t.Fatalf("Finding #3b expected all-fault problem to be marked Skipped=true, got res=%+v err=%v", resAllFault, err)
		}
		if _, err := ast.ParseScalaLay(`
package badResShape
@grad
kernel def sqBad(x: F32): F32 = x * x
grad sqBad {
  opaque type Tape = F32
  case class Grad(x: I32)
  def fwd(x: F32): (F32, Tape) = (x * x, x)
  def bwd(tape: Tape, dOut: F32): Grad = Grad(0)
}
`); err == nil {
			t.Fatalf("Finding #3c expected ParseScalaLay to reject malformed custom Grad(x: I32) in Pass 0")
		}
		if _, err := ast.ParseScalaLay(`
package bogusZC
@grad
kernel def sqZC(x: F32): F32 = x * x
grad sqZC {
  opaque type Tape = F32
  case class Grad()
  def fwd(x: F32): (F32, Tape) = (x * x, x)
  def bwd(tape: Tape, dOut: F32): Grad = Grad()
}
`); err == nil {
			t.Fatalf("Finding #3d expected ParseScalaLay to reject custom Grad() omitting active F32 parameter x in Pass 0")
		}
	}

	// 4. 2-pass fault re-emit rollback inside `foldLeft` / `materializeArray` preserves top-level constant initialization and scratch budgets.
	const srcRollbackConst = `
package rollbackConst
val BigC: F32 = (0 until 5000).foldLeft(0.0f) { (a, i) => a + (i.toF32 * 0.001f) }
kernel def foldFaultConst(xs: Arr[F32, 2]): F32 =
  xs.foldLeft(0.0f) { (acc, x) => acc + (BigC / x) }
`
	cRBC := singleKernelCorpus(parseTestScalaLay(t, srcRollbackConst))
	probsRBC := []LamProblem{{
		ID: "foldFaultConst",
		Tests: []LamTestCase{
			{In: []any{[]any{2.0, 4.0}}, Out: []any{}},
			{In: []any{[]any{2.0, 0.0}}, Fault: "FAULT_DIV_ZERO"},
		},
	}}
	if _, err := VerifyLamCorpus(cRBC, probsRBC, true, backendSq); err != nil {
		t.Fatalf("Finding #4 2-pass fault rollback with runtime BigC constant failed: %v", err)
	}

	// 5. `ComputeDynamicCosts` (`lam stats -problems`) skips expected `"fault"` fixtures and averages over non-fault tests cleanly.
	rep, err := ComputeDynamicCosts(cSq64Single, []LamProblem{{
		ID: "sqrt64",
		Tests: []LamTestCase{
			{In: []any{4.0}, Out: 2.0},
			{In: []any{-1.0}, Fault: "FAULT_DOMAIN"},
		},
	}})
	if err != nil {
		t.Fatalf("Finding #5 ComputeDynamicCosts failed on suite containing fault fixture: %v", err)
	}
	st, ok := rep.ByProblem["sqrt64"]
	if !ok || st.TestsEvaluated != 1 || st.WDyn != 28.0 {
		t.Fatalf("Finding #5 unexpected EntryDynamicStat: %+v", st)
	}
}

func TestPR5SecondReviewFixes(t *testing.T) {
	InitLamPrimitives()
	hasClang := HasCCompiler()

	// D.1 & D.5: `> 8192`-word (`N = 9000`) `scan` local scratch emits `lam_trap` (defined in `cCommonSafeHelpers`),
	// AND a `> 8192`-word runtime array constant first evaluated inside a rolled-back `map` probe (`heapScopes[0]`)
	// emits `free(...)` once rather than double-freeing!
	const srcHeap9000 = `
package heap9000
val BigScan: Arr[F32, 9000] = (0 until 9000).scan(0.0f) { (acc, i) => acc + (i % 7).toF32 }
kernel def useBigScan(xs: Arr[F32, 4]): Arr[F32, 4] =
  xs.map { x => x + BigScan(8999) }
`
	cH9 := singleKernelCorpus(parseTestScalaLay(t, srcHeap9000))
	in4Sh := ArrayShape(4, ScalarShape(KindFloat))
	ckC, err := CompileKernel(cH9, cH9.KernelMap()["useBigScan"], []Shape{in4Sh}, in4Sh, TargetC)
	if err != nil {
		t.Fatalf("D.1 CompileKernel(TargetC, N=9000) failed: %v", err)
	}
	if !strings.Contains(ckC.Source, "static inline void lam_trap(") {
		t.Fatalf("D.1 expected lam_trap definition in TargetC source")
	}
	// Verify every calloc pointer in function scope is freed at most once (D.5 no duplicate free in heapScopes[0]):
	fnPos := strings.Index(ckC.Source, "void "+ckC.FnName)
	if fnPos < 0 {
		t.Fatalf("missing void %s", ckC.FnName)
	}
	fnBody := ckC.Source[fnPos:]
	callocCnt := strings.Count(fnBody, "calloc(")
	freeCnt := strings.Count(fnBody, "free(")
	if callocCnt == 0 || freeCnt != callocCnt || strings.Count(fnBody, "free(cst_scanout_1);") != 1 {
		t.Fatalf("D.5 expected 1-to-1 calloc/free (%d vs %d) and single free(cst_scanout_1) after checkpoint restore:\n%s",
			callocCnt, freeCnt, fnBody)
	}
	if hasClang {
		probsH9 := []LamProblem{{
			ID: "useBigScan",
			Tests: []LamTestCase{{
				In:  []any{[]any{1.0, 2.0, 3.0, 4.0}},
				Out: []any{},
			}},
		}}
		if _, err := VerifyLamCorpus(cH9, probsH9, true, "both"); err != nil {
			t.Fatalf("D.1/D.5 VerifyLamCorpus(both) on N=9000 scan failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cH9, probsH9, true, "c-emu"); err != nil {
			t.Fatalf("D.1/D.5 VerifyLamCorpus(c-emu) on N=9000 scan failed: %v", err)
		}
	}

	// D.2: `shift3d` with invalid runtime `dims` returns `RuntimeFaultError{Fault: FaultOOB}` on VM
	// matching C / `c-emu`, and is cleanly suppressed in an untaken branch.
	const srcShiftFault = `
package shiftFault
kernel def dynShiftFault[N](grid: Buf[F32, N], dims: (I32, I32, I32), q: I32): Buf[F32, N] =
  if (q > 0) grid.shift3d(dims, (1, 0, 0), Halo.Periodic).toBuf else grid
`
	cSF := parseTestScalaLay(t, srcShiftFault)
	probsSF := []LamProblem{{
		ID: "dynShiftFault",
		Tests: []LamTestCase{
			{
				In:    []any{[]any{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}, map[string]any{"tuple": []any{3.0, 3.0, 3.0}}, 1.0},
				Fault: "FAULT_OOB",
			},
			{
				In:  []any{[]any{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0}, map[string]any{"tuple": []any{3.0, 3.0, 3.0}}, 0.0},
				Out: []any{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0},
			},
		},
	}}
	if _, err := VerifyLamCorpus(cSF, probsSF, true, "vm"); err != nil {
		t.Fatalf("D.2 VerifyLamCorpus(vm) on runtime shift3d FAULT_OOB failed: %v", err)
	}
	if hasClang {
		if _, err := VerifyLamCorpus(cSF, probsSF, true, "both"); err != nil {
			t.Fatalf("D.2 VerifyLamCorpus(both) on runtime shift3d FAULT_OOB failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cSF, probsSF, true, "c-emu"); err != nil {
			t.Fatalf("D.2 VerifyLamCorpus(c-emu) on runtime shift3d FAULT_OOB failed: %v", err)
		}
	}

	// D.3: Expected-`"fault"` fixture whose body raises `*CompileTimeFaultError` (with omitted `"out"`)
	// passes `VerifyLamCorpus` under `-backend vm` (and `c` / `c-emu`) without `checkCompileOnly` rejecting it.
	const srcCTFaultFixture = `
package ctFaultFixture
kernel def alwaysDivZero(x: F32): F32 =
  x + (1.0f / 0.0f)
`
	cCTF := singleKernelCorpus(parseTestScalaLay(t, srcCTFaultFixture))
	probsCTF := []LamProblem{{
		ID: "alwaysDivZero",
		Tests: []LamTestCase{{
			In:    []any{2.0},
			Fault: "FAULT_DIV_ZERO",
		}},
	}}
	if _, err := VerifyLamCorpus(cCTF, probsCTF, true, "vm"); err != nil {
		t.Fatalf("D.3 VerifyLamCorpus(vm) rejected expected compile-time fault fixture: %v", err)
	}
	if hasClang {
		if _, err := VerifyLamCorpus(cCTF, probsCTF, true, "c"); err != nil {
			t.Fatalf("D.3 VerifyLamCorpus(c) rejected expected compile-time fault fixture: %v", err)
		}
	}

	// D.4: `materializeArray` on `TargetMetal` accounts for `n * fStride` fault buffer words when checking
	// `maxMetalMatArrayWords` (2048) and `maxMetalTotalScratchWords` (32768), falling back to lazy evaluation.
	const srcMetalFaultBudget = `
package metalFaultBudget
kernel def multiReadFaultArr(xs: Arr[F32, 1500]): Arr[F32, 1500] = {
  val y = xs.map { x => 1.0f / x }
  y.rotate(1).zip(y).map { (a, b) => a + b }
}

kernel def nearLimitScratchAndFaultMat(big: Arr[F32, 15750], small: Arr[F32, 1000]): F32 = {
  val sc = big.scan(0.0f) { (acc, v) => acc + v }
  val y = small.map { x => 1.0f / x }
  sc(15749) + y(0) + y(999)
}
`
	cMFB := parseTestScalaLay(t, srcMetalFaultBudget)
	sh1500 := ArrayShape(1500, ScalarShape(KindFloat))
	if _, err := CompileKernel(cMFB, cMFB.KernelMap()["multiReadFaultArr"], []Shape{sh1500}, sh1500, TargetMetal); err != nil {
		t.Fatalf("D.4 CompileKernel(TargetMetal, multiReadFaultArr 1500+1500 words) failed: %v", err)
	}
	sh15750 := ArrayShape(15750, ScalarShape(KindFloat))
	sh1000 := ArrayShape(1000, ScalarShape(KindFloat))
	if _, err := CompileKernel(cMFB, cMFB.KernelMap()["nearLimitScratchAndFaultMat"], []Shape{sh15750, sh1000}, ScalarShape(KindFloat), TargetMetal); err != nil {
		t.Fatalf("D.4 CompileKernel(TargetMetal, 31500 + 1000 + 1000 > 32768 fallback) failed: %v", err)
	}
}

func TestPR5VerificationReviewFixes(t *testing.T) {
	InitLamPrimitives()

	// 1. Metal scratch budget & live Apple Silicon GPU stack usage for `scanFault`, `branchFault`,
	//    non-monotone `scanFaultReset`, and a 9000-element runtime constant `scan`.
	const srcScanBranch = `
package metalScanBranchFault

val BigConstScan: Arr[F32, 9000] = (0 until 9000).scan(0.0f) { (acc, i) => acc + (1.0f / (i + 1).toF32) }

kernel def scanFault9000(xs: Arr[F32, 9000]): Arr[F32, 9000] =
  xs.scan(0.0f) { (acc, x) => acc + (1.0f / x) }

kernel def scanFault12000(xs: Arr[F32, 12000]): Arr[F32, 12000] =
  xs.scan(0.0f) { (acc, x) => acc + (1.0f / x) }

kernel def scanFault16000(xs: Arr[F32, 16000]): Arr[F32, 16000] =
  xs.scan(0.0f) { (acc, x) => acc + (1.0f / x) }

kernel def scanFaultAt(xs: Arr[F32, 4], q: I32): F32 =
  xs.scan(0.0f) { (acc, x) => acc + (1.0f / x) }(q)

kernel def scanFaultReset9000(xs: Arr[F32, 9000]): Arr[F32, 9000] =
  xs.scan(0.0f) { (acc, x) => select(x < 0.0f, 0.0f, acc + (1.0f / x)) }

kernel def scanFaultReset12000(xs: Arr[F32, 12000]): Arr[F32, 12000] =
  xs.scan(0.0f) { (acc, x) => select(x < 0.0f, 0.0f, acc + (1.0f / x)) }

kernel def scanFaultReset16000(xs: Arr[F32, 16000]): Arr[F32, 16000] =
  xs.scan(0.0f) { (acc, x) => select(x < 0.0f, 0.0f, acc + (1.0f / x)) }

kernel def branchFault[N](xs: Buf[F32, N], q: I32): Buf[F32, N] =
  if (q > 0) xs.map { x => 1.0f / x } else xs

kernel def useBigConstScan(xs: Arr[F32, 4]): Arr[F32, 4] =
  xs.map { x => x + BigConstScan(8999) }
`
	cSB := singleKernelCorpus(parseTestScalaLay(t, srcScanBranch))
	km := cSB.KernelMap()

	// Causal per-index fault propagation on monotone 5-scalar `sff` scan (`0.0` at index 3: q=2 clean, q=3 FAULT_DIV_ZERO):
	probsCausal := []LamProblem{{
		ID: "scanFaultAt",
		Tests: []LamTestCase{
			{In: []any{[]any{1.0, 2.0, 4.0, 0.0}, 2.0}, Out: 1.75},
			{In: []any{[]any{1.0, 2.0, 4.0, 0.0}, 3.0}, Fault: "FAULT_DIV_ZERO"},
		},
	}}
	if _, err := VerifyLamCorpus(cSB, probsCausal, false, "vm"); err != nil {
		t.Fatalf("scanFaultAt causal VM failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cSB, probsCausal, false, "both"); err != nil {
			t.Fatalf("scanFaultAt causal both failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cSB, probsCausal, false, "c-emu"); err != nil {
			t.Fatalf("scanFaultAt causal c-emu failed: %v", err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cSB, probsCausal, false, "all"); err != nil {
			t.Fatalf("scanFaultAt causal all (live Metal) failed: %v", err)
		}
	}

	// `scanFault` at N=9000, 12000, 16000 allocates 0 `scanoutf` buffers and runs cleanly on live Apple Metal GPU:
	for _, n := range []int{9000, 12000, 16000} {
		shN := ArrayShape(n, ScalarShape(KindFloat))
		scanName := fmt.Sprintf("scanFault%d", n)
		resetName := fmt.Sprintf("scanFaultReset%d", n)
		mkScan, err := CompileKernel(cSB, km[scanName], []Shape{shN}, shN, TargetMetal)
		if err != nil {
			t.Fatalf("CompileKernel(%s, TargetMetal) failed: %v", scanName, err)
		}
		if strings.Contains(mkScan.Source, "scanoutf") {
			t.Fatalf("expected monotone %s to emit 0 scanoutf buffers", scanName)
		}
		mkReset, err := CompileKernel(cSB, km[resetName], []Shape{shN}, shN, TargetMetal)
		if err != nil {
			t.Fatalf("CompileKernel(%s, TargetMetal) failed: %v", resetName, err)
		}
		_ = mkReset
		if HasMetalDevice() {
			ones := make([]Value, n)
			for i := 0; i < n; i++ {
				ones[i] = FloatVal(1.0)
			}
			inArr, _ := ArrayVal(ones)
			got, err := EvalCompiledMetalKernel(cSB, km[scanName], []Value{inArr}, shN)
			if err != nil || math.Abs(got.Elems[n-1].AsF64()-float64(n)) > 1e-3 {
				t.Fatalf("live Metal %s clean input failed: last=%v err=%v", scanName, got, err)
			}
			gotReset, err := EvalCompiledMetalKernel(cSB, km[resetName], []Value{inArr}, shN)
			if err != nil || math.Abs(gotReset.Elems[n-1].AsF64()-float64(n)) > 1e-3 {
				t.Fatalf("live Metal %s clean input failed: last=%v err=%v", resetName, gotReset, err)
			}
			withZero := append([]Value(nil), ones...)
			withZero[n-1] = FloatVal(0.0)
			inZero, _ := ArrayVal(withZero)
			_, zErr := EvalCompiledMetalKernel(cSB, km[scanName], []Value{inZero}, shN)
			if fm, ok := ExtractRuntimeFault(zErr); !ok || fm != FaultDivZero {
				t.Fatalf("live Metal %s zero input expected FAULT_DIV_ZERO, got %v", scanName, zErr)
			}
		}
	}

	// `branchFault` streams lazily on Metal at N=9000, 12000, 16000, 18000, 31500 with 0 `phiarr`/`phiarrf` words:
	for _, n := range []int{9000, 12000, 16000, 18000, 31500} {
		shN := ArrayShape(n, ScalarShape(KindFloat))
		mkBr, err := CompileKernel(cSB, km["branchFault"], []Shape{shN, ScalarShape(KindInt)}, shN, TargetMetal)
		if err != nil {
			t.Fatalf("CompileKernel(branchFault, N=%d, TargetMetal) failed: %v", n, err)
		}
		if strings.Contains(mkBr.Source, "phiarr") {
			t.Fatalf("expected branchFault at N=%d to emit 0 phiarr/phiarrf buffers", n)
		}
		if HasMetalDevice() {
			elems := make([]Value, n)
			for i := 0; i < n; i++ {
				elems[i] = FloatVal(2.0)
			}
			elems[n/2] = FloatVal(0.0)
			inArr, _ := ArrayVal(elems)
			// Untaken faulting arm (`q = 0`) succeeds with fault_bits == 0:
			if _, err := EvalCompiledMetalKernel(cSB, km["branchFault"], []Value{inArr, IntVal(0)}, shN); err != nil {
				t.Fatalf("live Metal branchFault(N=%d, q=0) failed: %v", n, err)
			}
			// Taken faulting arm (`q = 1`) reports FAULT_DIV_ZERO:
			_, tErr := EvalCompiledMetalKernel(cSB, km["branchFault"], []Value{inArr, IntVal(1)}, shN)
			if fm, ok := ExtractRuntimeFault(tErr); !ok || fm != FaultDivZero {
				t.Fatalf("live Metal branchFault(N=%d, q=1) expected FAULT_DIV_ZERO, got %v", n, tErr)
			}
		}
	}

	// 9000-element runtime constant `scan` (`BigConstScan`) emits 0 `cst_scanoutf` buffers and runs on live Metal:
	sh4 := ArrayShape(4, ScalarShape(KindFloat))
	mkConst, err := CompileKernel(cSB, km["useBigConstScan"], []Shape{sh4}, sh4, TargetMetal)
	if err != nil {
		t.Fatalf("CompileKernel(useBigConstScan, TargetMetal) failed: %v", err)
	}
	if strings.Contains(mkConst.Source, "cst_scanoutf") {
		t.Fatalf("expected 9000-element runtime constant scan to emit 0 cst_scanoutf buffers")
	}
	if HasMetalDevice() {
		in4, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(2.0), FloatVal(3.0), FloatVal(4.0)})
		if _, err := EvalCompiledMetalKernel(cSB, km["useBigConstScan"], []Value{in4}, sh4); err != nil {
			t.Fatalf("live Metal useBigConstScan(9000) failed: %v", err)
		}
	}

	// 2. `f32` `sqrt` fed `-1.00000001e-6` (which rounds to `-1e-6f` in IEEE binary32) clamps cleanly to `0.0` across VM, C, c-emu, and Metal.
	const srcSqrt32 = `
package sqrt32Threshold
kernel def sq32(x: F32): F32 = x.sqrt
kernel def sq64(x: F64): F64 = x.sqrt
`
	cSq := singleKernelCorpus(parseTestScalaLay(t, srcSqrt32))
	probsSq := []LamProblem{
		{
			ID: "sq32",
			Tests: []LamTestCase{
				{In: []any{-1.00000001e-6}, Out: 0.0, GradSkip: true, GradSkipReason: "non-smooth clamp boundary"},
				{In: []any{-1.1e-6}, Fault: "FAULT_DOMAIN"},
			},
		},
		{
			ID: "sq64",
			Tests: []LamTestCase{
				{In: []any{-1e-6}, Out: 0.0, GradSkip: true, GradSkipReason: "non-smooth clamp boundary"},
				{In: []any{-1.01e-6}, Fault: "FAULT_DOMAIN"},
			},
		},
	}
	if _, err := VerifyLamCorpus(cSq, probsSq, true, "vm"); err != nil {
		t.Fatalf("f32/f64 sqrt threshold VM failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cSq, probsSq, true, "both"); err != nil {
			t.Fatalf("f32/f64 sqrt threshold both failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cSq, probsSq, true, "c-emu"); err != nil {
			t.Fatalf("f32/f64 sqrt threshold c-emu failed: %v", err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cSq, probsSq, true, "all"); err != nil {
			t.Fatalf("f32/f64 sqrt threshold all (live Metal) failed: %v", err)
		}
	}

	// 3. `shift3d` with `dims` bound to a local tuple `(2, 2, 2)` mismatching buffer length `4` yields `FAULT_OOB`
	//    across VM, C, c-emu, and Metal (and is suppressed in an untaken `if/else` arm) instead of failing compilation.
	const srcLocalShiftDims = `
package localShiftDims
kernel def badLocalShift(xs: Buf[F32, 4]): Buf[F32, 4] = {
  val d = (2, 2, 2)
  xs.shift3d(d, (1, 0, 0), Halo.Periodic).toBuf
}
kernel def guardedLocalShift(xs: Buf[F32, 4], q: I32): Buf[F32, 4] = {
  val d = (2, 2, 2)
  if (q > 0) xs.shift3d(d, (1, 0, 0), Halo.Periodic).toBuf else xs
}
`
	cLS := parseTestScalaLay(t, srcLocalShiftDims)
	probsLS := []LamProblem{
		{
			ID:    "badLocalShift",
			Tests: []LamTestCase{{In: []any{[]any{1.0, 2.0, 3.0, 4.0}}, Fault: "FAULT_OOB"}},
		},
		{
			ID: "guardedLocalShift",
			Tests: []LamTestCase{
				{In: []any{[]any{1.0, 2.0, 3.0, 4.0}, 0.0}, Out: []any{1.0, 2.0, 3.0, 4.0}},
				{In: []any{[]any{1.0, 2.0, 3.0, 4.0}, 1.0}, Fault: "FAULT_OOB"},
			},
		},
	}
	if _, err := VerifyLamCorpus(cLS, probsLS, true, "vm"); err != nil {
		t.Fatalf("local shift3d dims FAULT_OOB VM failed: %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cLS, probsLS, true, "both"); err != nil {
			t.Fatalf("local shift3d dims FAULT_OOB both failed: %v", err)
		}
		if _, err := VerifyLamCorpus(cLS, probsLS, true, "c-emu"); err != nil {
			t.Fatalf("local shift3d dims FAULT_OOB c-emu failed: %v", err)
		}
	}
	if HasMetalDevice() {
		if _, err := VerifyLamCorpus(cLS, probsLS, true, "all"); err != nil {
			t.Fatalf("local shift3d dims FAULT_OOB all (live Metal) failed: %v", err)
		}
	}
}

func TestPR5ReReviewFixes(t *testing.T) {
	InitLamPrimitives()
	allMode := "vm"
	if HasCCompiler() {
		allMode = "both"
	}
	if HasMetalDevice() {
		allMode = "all"
	}

	// 1. A polymorphic float literal in `[float32(-1e-6), -1e-6)` under `sqrt` (`(-1.00000001e-6).sqrt`)
	//    clamps to `0.0` with NO fault in an `f32` context across VM, C, `c-emu`, and Metal, while raising
	//    `FAULT_DOMAIN` consistently across all four backends in an `f64` context.
	const lamTiny = `
package tinySqrt
def tinyDirect(x) = x + (-1.00000001e-6).sqrt
def tinyShared(x) = {
  val s = (-1.00000001e-6).sqrt
  x + (s * 2.0)
}
`
	const layTiny = `
package tinySqrt
kernel def tinyNeg32(x: F32): F32 = tinyDirect(x)
kernel def tinyNeg64(x: F64): F64 = tinyDirect(x)
kernel def tinyNegShared32(x: F32): F32 = tinyShared(x)
kernel def tinyNegShared64(x: F64): F64 = tinyShared(x)
`
	cTiny := singleKernelCorpus(parseTestScalaCompanion(t, lamTiny, layTiny))
	probsTiny := []LamProblem{
		{ID: "tinyNeg32", Tests: []LamTestCase{{In: []any{1.0}, Out: 1.0}}},
		{ID: "tinyNeg64", Tests: []LamTestCase{{In: []any{1.0}, Fault: "FAULT_DOMAIN"}}},
		{ID: "tinyNegShared32", Tests: []LamTestCase{{In: []any{1.0}, Out: 1.0}}},
		{ID: "tinyNegShared64", Tests: []LamTestCase{{In: []any{1.0}, Fault: "FAULT_DOMAIN"}}},
	}
	if _, err := VerifyLamCorpus(cTiny, probsTiny, true, allMode); err != nil {
		t.Fatalf("VerifyLamCorpus(cTiny %s) failed: %v", allMode, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cTiny, probsTiny, true, "c-emu"); err != nil {
			t.Fatalf("VerifyLamCorpus(cTiny c-emu) failed: %v", err)
		}
	}

	// 2. `shift3d` and `rotate` with INT32_MAX delta (`2147483647`) on non-power-of-two axes (`(2, 3, 4)`)
	//    avoid 32-bit signed `c + d` overflow so VM, C, `c-emu`, and Metal match identically.
	cMaxShift := parseTestScalaLay(t, `
package maxDelta
kernel def shiftMaxY(xs: Buf[F32, 24], d: I32): Buf[F32, 24] =
  xs.shift3d((2, 3, 4), (0, d, 0), Halo.Periodic).toBuf
kernel def rotMax(xs: Arr[F32, 7], d: I32): Arr[F32, 7] =
  xs.rotate(d)
`)
	in24 := make([]any, 24)
	out24 := make([]any, 24)
	for i := 0; i < 24; i++ {
		in24[i] = float64(i + 1)
	}
	// 2147483647 % 3 == 1: iy' = (iy + 1) % 3
	for ix := 0; ix < 2; ix++ {
		for iy := 0; iy < 3; iy++ {
			sy := (iy + 1) % 3
			for iz := 0; iz < 4; iz++ {
				out24[(ix*3+iy)*4+iz] = float64((ix*3+sy)*4 + iz + 1)
			}
		}
	}
	// 2147483647 % 7 == 1: i' = (i + 1) % 7
	probsShift := []LamProblem{
		{ID: "shiftMaxY", Tests: []LamTestCase{{In: []any{in24, 2147483647.0}, Out: out24}}},
		{ID: "rotMax", Tests: []LamTestCase{{In: []any{[]any{10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0}, 2147483647.0}, Out: []any{20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 10.0}}}},
	}
	if _, err := VerifyLamCorpus(cMaxShift, probsShift, true, allMode); err != nil {
		t.Fatalf("VerifyLamCorpus(cMaxShift %s) failed: %v", allMode, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(cMaxShift, probsShift, true, "c-emu"); err != nil {
			t.Fatalf("VerifyLamCorpus(cMaxShift c-emu) failed: %v", err)
		}
	}
}
