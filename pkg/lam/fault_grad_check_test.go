package lam

import (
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
	// Every single faulted subexpression is discarded by `select:else:` or unused tuple destructuring!
	cClean, err := ast.ParseCorpus(`
module FaultGuard

shape Vec2 {
    Float x.
    Float y
}

invHelper: d [
    1.0 / d
]

kernel guardedOps: f32 negX divBy: f32 d intN: i32 n intD: i32 id arr: Vec2[3] pts idx: i32 i bigX: f32 bigX -> f32 [
    | fDiv iDiv iMod sq v ovf deadPair deadSlot liveSlot |
    fDiv := (d = 0.0) select: 42.0 else: (FaultGuard invHelper: d).
    iDiv := (id = 0) select: 10 else: (n / id).
    iMod := (id = 0) select: 5 else: (n % id).
    sq := (negX >= 0.0) select: (negX sqrt) else: 3.0.
    v := (i >= 0 & i < 3) select: (pts at: i) else: (Vec2 x: 7.0 y: 8.0).
    ovf := (bigX < 10.0) select: (bigX exp) else: 2.0.
    deadPair := { 1.0 / d. 1.5 }.
    { deadSlot. liveSlot } := deadPair.
    fDiv + iDiv + iMod + sq + v x + ovf + liveSlot
]

kernel condTaintSelect: f32 n divBy: f32 d -> f32 [
    ((n / d) > 0.5) select: 1.0 else: 2.0
]

kernel condTaintBranch: f32 n divBy: f32 d -> f32 [
    ((n / d) > 0.5) ifTrue: [ 1.0 ] ifFalse: [ 2.0 ]
]

kernel idxTaintAt: f32[3] arr divBy: i32 d -> f32 [
    arr at: (0 / d)
]

kernel nanCompareSelect: f32 x -> f32 [
    (x > 0.0) select: 1.0 else: 2.0
]

kernel foldSelectDiscard: f32[4] ds -> f32 [
    ds inject: 0.0 into: [ :acc :d |
        (d = 0.0) select: acc else: acc + (1.0 / d)
    ]
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cClean): %v", err)
	}

	probs := []LamProblem{
		{
			ID: "guardedOps:divBy:intN:intD:arr:idx:bigX:",
			Tests: []LamTestCase{
				{
					In:  []any{-9.0, 0.0, 17, 0, ptsJSON, -5, 1000.0},
					Out: 70.5, // 42 + 10 + 5 + 3 + 7 + 2 + 1.5
				},
			},
		},
		{
			ID: "condTaintSelect:divBy:",
			Tests: []LamTestCase{
				{In: []any{2.0, 2.0}, Out: 1.0},
				{In: []any{1.0, 0.0}, Fault: "FAULT_DIV_ZERO"},
			},
		},
		{
			ID: "condTaintBranch:divBy:",
			Tests: []LamTestCase{
				{In: []any{2.0, 2.0}, Out: 1.0},
				{In: []any{1.0, 0.0}, Fault: "FAULT_DIV_ZERO"},
			},
		},
		{
			ID: "idxTaintAt:divBy:",
			Tests: []LamTestCase{
				{In: []any{[]any{10.0, 20.0, 30.0}, 2}, Out: 10.0},
				{In: []any{[]any{10.0, 20.0, 30.0}, 0}, Fault: "FAULT_DIV_ZERO"},
			},
		},
		{
			ID: "nanCompareSelect:",
			Tests: []LamTestCase{
				{In: []any{3.0}, Out: 1.0},
				{In: []any{"NaN"}, Fault: "FAULT_NONFINITE"},
				{In: []any{"+Inf"}, Fault: "FAULT_NONFINITE"},
			},
		},
		{
			ID: "foldSelectDiscard:",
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
	// `condTaintSelect:divBy:` executes `/` (4.0), `>` (1.0), and `select:else:` (1.0) = 6.0 W_dyn exactly.
	vm := NewVM(cClean)
	kdSel := cClean.KernelMap()["condTaintSelect:divBy:"]
	if _, err := vm.EvalKernel(kdSel, []Value{FloatVal(2.0), FloatVal(2.0)}); err != nil {
		t.Fatalf("VM EvalKernel(condTaintSelect:divBy:): %v", err)
	}
	if vm.DynamicOpCost() != 6.0 {
		t.Fatalf("expected exact 6.0 W_dyn (0 fault taint overhead), got %v", vm.DynamicOpCost())
	}
}

func TestG6FixtureFaultParityAndMissingF64WideningDiagnostic(t *testing.T) {
	InitLamPrimitives()
	src := `
module G6Suite

kernel f64Div: f64 a by: f64 b -> f64 [ a / b ]
kernel f64Sqrt: f64 x -> f64 [ x sqrt ]
kernel expOverflowF32: f32 x -> f32 [ x exp ]
kernel multiFault: f32[3] arr divBy: f32 d idx: i32 i -> f32 [
    (1.0 / d) + (arr at: i)
]

kernel thinPanelBadF32: f32 base delta: f32 delta -> f32 [
    1.0 / ((base + delta) - base)
]

kernel thinPanelGoodF64: f32 base delta: f32 delta -> f64 [
    1.0 f64 / ((base f64 + delta f64) - base f64)
]
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}

	// Use an exact binary power-of-two `delta = 2^-24` (~5.96e-8): bit-exact in both binary32 and binary64,
	// while `(10.0f + 2^-24f) - 10.0f == 0.0f` in f32 (ulp(10.0f) = 2^-20)!
	exactDelta := math.Ldexp(1.0, -24)

	faultProbs := []LamProblem{
		{
			ID: "f64Div:by:",
			Tests: []LamTestCase{
				{In: []any{6.0, 2.0}, Out: 3.0},
				{In: []any{6.0, 0.0}, Fault: "FAULT_DIV_ZERO"},
			},
		},
		{
			ID: "f64Sqrt:",
			Tests: []LamTestCase{
				{In: []any{9.0}, Out: 3.0},
				{In: []any{-5e-7}, Out: 0.0},
				{In: []any{-2.0}, Fault: "FAULT_DOMAIN"},
			},
		},
		{
			ID: "expOverflowF32:",
			Tests: []LamTestCase{
				{In: []any{0.0}, Out: 1.0},
				{In: []any{1000.0}, Fault: "FAULT_NONFINITE"},
			},
		},
		{
			ID: "multiFault:divBy:idx:",
			Tests: []LamTestCase{
				{In: []any{[]any{1.0, 2.0, 3.0}, 0.0, 99}, Fault: "FAULT_DIV_ZERO|FAULT_OOB"},
			},
		},
		{
			ID: "thinPanelGoodF64:delta:",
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
				ID: "thinPanelBadF32:delta:",
				Tests: []LamTestCase{
					{In: []any{10.0, exactDelta}, Out: 1.0 / exactDelta},
				},
			},
		}
		splitBackend := "all"
		if !HasMetalDevice() {
			// Test via `c-emu` directly or verify `c` passes and `c-emu` raises FAULT_DIV_ZERO:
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

	// 1. 256-panel (`256 * 12 = 3,072` active vertex coordinates!) hydrodynamic wave-weighted panel surface kernel in `f64` (`df64` on Metal),
	// PLUS a guarded `select:else:` kernel differentiated at the exact guard boundary `d = 0.0` for first-class `vjp:` fault parity!
	src := `
module HydroG4

shape Vec3 {
    Float x.
    Float y.
    Float z
}

shape Panel {
    Vec3 p0.
    Vec3 p1.
    Vec3 p2.
    Vec3 p3
}

Number >> sq [ self * self ]

Vec3 >> + other [
    Vec3 x: self x + other x y: self y + other y z: self z + other z
]

Vec3 >> - other [
    Vec3 x: self x - other x y: self y - other y z: self z - other z
]

Vec3 >> scale: s [
    Vec3 x: self x * s y: self y * s z: self z * s
]

Vec3 >> cross: other [
    Vec3
        x: self y * other z - (self z * other y)
        y: self z * other x - (self x * other z)
        z: self x * other y - (self y * other x)
]

Vec3 >> normSq [
    self x sq + self y sq + self z sq
]

kernel panelWaveFlux: (Panel f64)[N] panels kWave: f64 k -> f64 [
    (panels collect: [ :p |
        | e1 e2 nrm area cen phase atten |
        e1 := p p1 - p p0 + (p p2 - p p3).
        e2 := p p3 - p p0 + (p p2 - p p1).
        nrm := e1 cross: e2.
        area := (nrm normSq + 1e-18 f64) sqrt * 0.25 f64.
        cen := (p p0 + p p1 + p p2 + p p3) scale: 0.25 f64.
        atten := (k * cen z) exp.
        phase := (k * (cen x * 0.8 f64 + (cen y * 0.6 f64))) cos.
        area * atten * phase
    ]) inject: 0.0 f64 into: [ :s :v | s + v ]
]

kernel guardedSinc: f32 n divBy: f32 d -> f32 [
    (d = 0.0) select: 0.0 else: ((n sin) / d)
]

kernel unguardedDiv: f32 n divBy: f32 d -> f32 [
    n / d
]
`
	c, err := ast.ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}

	// Build 256 submerged hull panels (`256 * 12 = 3,072` coordinates + `1` kWave = `3,073` active coordinates;
	// masking `-active 1,0` tests exact `3,072` vertex coordinates + `ZeroCot` `dK`!).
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
			ID:         "panelWaveFlux:kWave:",
			GradActive: []bool{true, false}, // 3,072 panel vertex coordinates active, kWave masked as ZeroCot
			Tests: []LamTestCase{
				{
					In:  []any{panelsJSON, 1.25},
					Out: []any{}, // placeholder allowed when running VerifyLamCorpusGrad directly
				},
			},
		},
	}

	gradRes, err := VerifyLamCorpusGrad(c, probs3072, true, backend)
	if err != nil {
		t.Fatalf("VerifyLamCorpusGrad(3,072-coord Panel[256], backend=%s) failed: %v\n%+v", backend, err, gradRes)
	}
	if len(gradRes) != 1 || gradRes[0].ActiveCoords != 3072 {
		t.Fatalf("expected 3,072 active coordinates, got %+v", gradRes)
	}
	if gradRes[0].MedianRelErr > G4MaxMedianRelErr || gradRes[0].MaxRelErr > G4MaxWorstRelErr {
		t.Fatalf("G4 threshold breach: med=%e, max=%e", gradRes[0].MedianRelErr, gradRes[0].MaxRelErr)
	}

	// 2. Materialize first-class `vjp:` kernels into the corpus (as `lam grad -write` does) and check them via `VerifyLamCorpus` (-backend all):
	gSinc, err := DifferentiateTarget(c, "kernel.guardedSinc:divBy:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget(guardedSinc:divBy:): %v", err)
	}
	gDiv, err := DifferentiateTarget(c, "kernel.unguardedDiv:divBy:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget(unguardedDiv:divBy:): %v", err)
	}
	cWithVJPs := c.Clone()
	cWithVJPs.Shapes = append(cWithVJPs.Shapes, gSinc.GradShapeDecl, gDiv.GradShapeDecl)
	cWithVJPs.Kernels = append(cWithVJPs.Kernels, *gSinc.VJPKernel, *gDiv.VJPKernel)
	if err := cWithVJPs.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG(cWithVJPs): %v", err)
	}

	vjpProbs := []LamProblem{
		{
			// At d = 0.0, guardedSinc's unselected else: arm `((n sin) / d)` must NOT execute or set FAULT_DIV_ZERO in reverse mode!
			ID: "guardedSinc:divBy:vjp:",
			Tests: []LamTestCase{
				{
					In:  []any{0.7, 0.0, 1.0},
					Out: map[string]any{"dN": 0.0, "dD": 0.0},
				},
				{
					In:  []any{0.5, 2.0, 1.0},
					Out: map[string]any{"dN": math.Cos(0.5) / 2.0, "dD": -math.Sin(0.5) / 4.0},
				},
			},
		},
		{
			// Unguarded `n / d` VJP at d = 0.0 MUST raise FAULT_DIV_ZERO identically across VM, C99, c-emu, and Metal!
			ID: "unguardedDiv:divBy:vjp:",
			Tests: []LamTestCase{
				{
					In:    []any{3.0, 0.0, 1.0},
					Fault: "FAULT_DIV_ZERO",
				},
			},
		},
	}
	if _, err := VerifyLamCorpus(cWithVJPs, vjpProbs, false, backend); err != nil {
		t.Fatalf("First-class VJP VerifyLamCorpus(%s) failed: %v", backend, err)
	}
	if _, err := VerifyLamCorpusGrad(cWithVJPs, []LamProblem{
		{
			ID: "guardedSinc:divBy:",
			Tests: []LamTestCase{
				{In: []any{0.5, 2.0}, Out: math.Sin(0.5) / 2.0},
			},
		},
	}, false, backend); err != nil {
		t.Fatalf("VerifyLamCorpusGrad using existing corpus VJP failed: %v", err)
	}

	// 3. Verify `VerifyLamCorpusGrad` catches a corrupted hand-edited `vjp:` kernel (G4 enforcement) and rejects unjustified `grad_skip`:
	cBadVJP, err := ast.ParseCorpus(`
module BadAD

shape BadAD_Kernel_sqVal_1Grad {
    f32 dX
}

kernel sqVal: f32 x -> f32 [ x * x ]

kernel sqVal: f32 x vjp: f32 dOut -> BadAD_Kernel_sqVal_1Grad [
    BadAD_Kernel_sqVal_1Grad dX: (1.95 * x * dOut)
]
`)
	if err != nil {
		t.Fatalf("ParseCorpus(cBadVJP): %v", err)
	}
	badProb := []LamProblem{
		{
			ID:    "sqVal:",
			Tests: []LamTestCase{{In: []any{3.0}, Out: 9.0}},
		},
	}
	if _, err := VerifyLamCorpusGrad(cBadVJP, badProb, true, "c"); err == nil || !strings.Contains(err.Error(), "G4 FD mismatch") {
		t.Fatalf("expected G4 FD mismatch on corrupted 1.95*x VJP, got %v", err)
	}
	unjustifiedSkip := []LamProblem{
		{
			ID:       "sqVal:",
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

	// 1. Exact `-1e-6` boundary for `f64` `sqrt` returns `0.0` cleanly on VM, C, c-emu, and Metal, while `< -1e-6` raises FAULT_DOMAIN.
	const srcSqrt64 = `
module Sqrt64Edge
kernel sqrt64: f64 x -> f64 [ x sqrt ]
`
	cSq64, err := ast.ParseCorpus(srcSqrt64)
	if err != nil {
		t.Fatalf("ParseCorpus(cSq64): %v", err)
	}
	probsSq64 := []LamProblem{{
		ID: "sqrt64:",
		Tests: []LamTestCase{
			{In: []any{-1e-6}, Out: 0.0},
			{In: []any{-1.01e-6}, Fault: "FAULT_DOMAIN"},
		},
	}}
	backendSq := "vm"
	if HasCCompiler() {
		backendSq = "c-emu"
		if _, err := VerifyLamCorpus(cSq64, probsSq64, true, "both"); err != nil {
			t.Fatalf("Finding #1 VerifyLamCorpus(both) f64 sqrt -1e-6 failed: %v", err)
		}
	}
	if _, err := VerifyLamCorpus(cSq64, probsSq64, true, backendSq); err != nil {
		t.Fatalf("Finding #1 VerifyLamCorpus(%s) f64 sqrt -1e-6 failed: %v", backendSq, err)
	}

	// 2. `grad_active` works cleanly even when resident `vjp:` and `Grad` shape already exist in the corpus.
	if HasCCompiler() {
		const srcResMask = `
module ResMask
kernel prod: f32 x scale: f32 k -> f32 [ x * x * k ]
`
		cBase, err := ast.ParseCorpus(srcResMask)
		if err != nil {
			t.Fatalf("ParseCorpus(cBase): %v", err)
		}
		grFull, err := DifferentiateTarget(cBase, "kernel.prod:scale:", GradOptions{})
		if err != nil {
			t.Fatalf("DifferentiateTarget(prod:scale:): %v", err)
		}
		cWithResidentVJP, err := ast.ParseCorpus(srcResMask + "\n" + grFull.FormatDecls(false))
		if err != nil {
			t.Fatalf("ParseCorpus(cWithResidentVJP): %v", err)
		}
		probsMasked := []LamProblem{{
			ID:         "prod:scale:",
			GradActive: []bool{true, false},
			Tests:      []LamTestCase{{In: []any{3.0, 2.5}, Out: 22.5}},
		}}
		grRes, err := VerifyLamCorpusGrad(cWithResidentVJP, probsMasked, false, "c-emu")
		if err != nil {
			t.Fatalf("Finding #2 VerifyLamCorpusGrad with grad_active + resident VJP failed: %v", err)
		}
		if len(grRes) != 1 || grRes[0].ActiveCoords != 1 {
			t.Fatalf("Finding #2 expected 1 active coordinate, got %+v", grRes)
		}

		// 3. Per-test `grad_skip` requires `grad_skip_reason`, all-skipped/all-fault problems report `Skipped: true` (never `PASS 0/0`),
		// and malformed resident `vjp:` return shapes or bogus `ZeroCot` claims fail loudly.
		probsNoReason := []LamProblem{{
			ID:    "prod:scale:",
			Tests: []LamTestCase{{In: []any{3.0, 2.5}, Out: 22.5, GradSkip: true}},
		}}
		if _, err := VerifyLamCorpusGrad(cBase, probsNoReason, true, "c"); err == nil || !strings.Contains(err.Error(), "grad_skip_reason") {
			t.Fatalf("Finding #3a expected per-test grad_skip without reason to fail, got %v", err)
		}
		probsAllFault := []LamProblem{{
			ID:    "sqrt64:",
			Tests: []LamTestCase{{In: []any{-2.0}, Fault: "FAULT_DOMAIN"}},
		}}
		resAllFault, err := VerifyLamCorpusGrad(cSq64, probsAllFault, true, "c")
		if err != nil || len(resAllFault) != 1 || !resAllFault[0].Skipped {
			t.Fatalf("Finding #3b expected all-fault problem to be marked Skipped=true, got res=%+v err=%v", resAllFault, err)
		}
		cBadResidentShape, err := ast.ParseCorpus(`
module BadResShape
shape WrongGrad { i32 dX }
kernel sqBad: f32 x -> f32 [ x * x ]
kernel sqBad: f32 x vjp: f32 dOut -> WrongGrad [ WrongGrad dX: 0 ]
`)
		if err != nil {
			t.Fatalf("ParseCorpus(cBadResidentShape): %v", err)
		}
		if _, err := VerifyLamCorpusGrad(cBadResidentShape, []LamProblem{{ID: "sqBad:", Tests: []LamTestCase{{In: []any{2.0}, Out: 4.0}}}}, false, "c"); err == nil {
			t.Fatalf("Finding #3c expected malformed resident VJP return shape to fail G4")
		}
		cBogusZeroCot, err := ast.ParseCorpus(`
module BogusZC
shape ZCGrad { ZeroCot dX }
kernel sqZC: f32 x -> f32 [ x * x ]
kernel sqZC: f32 x vjp: f32 dOut -> ZCGrad [ ZCGrad dX: ZeroCot ]
`)
		if err != nil {
			t.Fatalf("ParseCorpus(cBogusZeroCot): %v", err)
		}
		if _, err := VerifyLamCorpusGrad(cBogusZeroCot, []LamProblem{{ID: "sqZC:", Tests: []LamTestCase{{In: []any{2.0}, Out: 4.0}}}}, false, "c"); err == nil {
			t.Fatalf("Finding #3d expected bogus ZeroCot resident VJP on active x*x to fail G4 FD check")
		}
	}

	// 4. 2-pass fault re-emit rollback inside `inject:into:` / `materializeArray` preserves top-level constant initialization and scratch budgets.
	const srcRollbackConst = `
module RollbackConst
BigC := (5000 iota) inject: 0.0 into: [ :a :i | a + (i * 0.001) ].
kernel foldFaultConst: f32[N] xs -> f32 [
    xs inject: 0.0 into: [ :acc :x | acc + (BigC / x) ]
]
`
	cRBC, err := ast.ParseCorpus(srcRollbackConst)
	if err != nil {
		t.Fatalf("ParseCorpus(cRBC): %v", err)
	}
	probsRBC := []LamProblem{{
		ID: "foldFaultConst:",
		Tests: []LamTestCase{
			{In: []any{[]any{2.0, 4.0}}, Out: []any{}},
			{In: []any{[]any{2.0, 0.0}}, Fault: "FAULT_DIV_ZERO"},
		},
	}}
	if _, err := VerifyLamCorpus(cRBC, probsRBC, true, backendSq); err != nil {
		t.Fatalf("Finding #4 2-pass fault rollback with runtime BigC constant failed: %v", err)
	}

	// 5. `ComputeDynamicCosts` (`lam stats -problems`) skips expected `"fault"` fixtures and averages over non-fault tests cleanly.
	rep, err := ComputeDynamicCosts(cSq64, []LamProblem{{
		ID: "sqrt64:",
		Tests: []LamTestCase{
			{In: []any{4.0}, Out: 2.0},
			{In: []any{-1.0}, Fault: "FAULT_DOMAIN"},
		},
	}})
	if err != nil {
		t.Fatalf("Finding #5 ComputeDynamicCosts failed on suite containing fault fixture: %v", err)
	}
	st, ok := rep.ByProblem["sqrt64:"]
	if !ok || st.TestsEvaluated != 1 || st.WDyn != 28.0 {
		t.Fatalf("Finding #5 unexpected EntryDynamicStat: %+v", st)
	}
}

func TestPR5SecondReviewFixes(t *testing.T) {
	InitLamPrimitives()
	hasClang := HasCCompiler()

	// D.1 & D.5: `> 8192`-word (`N = 9000`) `scan:into:` local scratch emits `lam_trap` (defined in `cCommonSafeHelpers`),
	// AND a `> 8192`-word runtime array constant first evaluated inside a rolled-back `collect:` probe (`heapScopes[0]`)
	// emits `free(...)` once rather than double-freeing!
	const srcHeap9000 = `
module Heap9000
BigScan := (9000 iota) scan: 0.0 into: [ :acc :i | acc + ((i % 7) f32) ].
kernel useBigScan: f32[4] xs -> f32[4] [
    xs collect: [ :x | x + (BigScan at: 8999) ]
]
`
	cH9, err := ast.ParseCorpus(srcHeap9000)
	if err != nil {
		t.Fatalf("ParseCorpus(cH9): %v", err)
	}
	in4Sh := ArrayShape(4, ScalarShape(KindFloat))
	ckC, err := CompileKernel(cH9, cH9.KernelMap()["useBigScan:"], []Shape{in4Sh}, in4Sh, TargetC)
	if err != nil {
		t.Fatalf("D.1 CompileKernel(TargetC, N=9000) failed: %v", err)
	}
	if !strings.Contains(ckC.Source, "static inline void lam_trap(") {
		t.Fatalf("D.1 expected lam_trap definition in TargetC source")
	}
	// Verify every calloc pointer in function scope is freed at most once (D.5 no duplicate free in heapScopes[0]):
	fnPos := strings.Index(ckC.Source, "void lam_useBigScan_1")
	if fnPos < 0 {
		t.Fatalf("missing void lam_useBigScan_1")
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
			ID: "useBigScan:",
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

	// D.2: `shift3d:by:` with invalid runtime `dims` returns `RuntimeFaultError{Fault: FaultOOB}` on VM
	// matching C / `c-emu`, and is cleanly suppressed in an untaken branch.
	const srcShiftFault = `
module ShiftFault
kernel dynShiftFault: f32[8] grid dims: { i32. i32. i32 } dims flag: i32 q -> f32[8] [
    (q > 0)
        ifTrue: [ grid shift3d: dims by: { 1. 0. 0 } ]
        ifFalse: [ grid ]
]
`
	cSF, err := ast.ParseCorpus(srcShiftFault)
	if err != nil {
		t.Fatalf("ParseCorpus(cSF): %v", err)
	}
	probsSF := []LamProblem{{
		ID: "dynShiftFault:dims:flag:",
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
module CTFaultFixture
kernel alwaysDivZero: f32 x -> f32 [
    x + (1.0 / 0.0)
]
`
	cCTF, err := ast.ParseCorpus(srcCTFaultFixture)
	if err != nil {
		t.Fatalf("ParseCorpus(cCTF): %v", err)
	}
	probsCTF := []LamProblem{{
		ID: "alwaysDivZero:",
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
module MetalFaultBudget
kernel multiReadFaultArr: f32[1500] xs -> f32[1500] [
    | y |
    y := xs collect: [ :x | 1.0 / x ].
    (y rotate: 1) with: y collect: [ :a :b | a + b ]
]

kernel nearLimitScratchAndFaultMat: f32[15750] big other: f32[1000] small -> f32 [
    | sc y |
    sc := big scan: 0.0 into: [ :acc :v | acc + v ].
    y := small collect: [ :x | 1.0 / x ].
    (sc at: 15749) + (y at: 0) + (y at: 999)
]
`
	cMFB, err := ast.ParseCorpus(srcMetalFaultBudget)
	if err != nil {
		t.Fatalf("ParseCorpus(cMFB): %v", err)
	}
	sh1500 := ArrayShape(1500, ScalarShape(KindFloat))
	if _, err := CompileKernel(cMFB, cMFB.KernelMap()["multiReadFaultArr:"], []Shape{sh1500}, sh1500, TargetMetal); err != nil {
		t.Fatalf("D.4 CompileKernel(TargetMetal, multiReadFaultArr 1500+1500 words) failed: %v", err)
	}
	sh15750 := ArrayShape(15750, ScalarShape(KindFloat))
	sh1000 := ArrayShape(1000, ScalarShape(KindFloat))
	if _, err := CompileKernel(cMFB, cMFB.KernelMap()["nearLimitScratchAndFaultMat:other:"], []Shape{sh15750, sh1000}, ScalarShape(KindFloat), TargetMetal); err != nil {
		t.Fatalf("D.4 CompileKernel(TargetMetal, 31500 + 1000 + 1000 > 32768 fallback) failed: %v", err)
	}
}
