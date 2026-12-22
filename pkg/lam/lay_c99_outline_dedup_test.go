package lam

import (
	"math"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func layValuesClose(a, b Value, tol float64) bool {
	if a.Kind != b.Kind {
		return false
	}
	switch a.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		av, bv := a.AsF64(), b.AsF64()
		return math.Abs(av-bv) <= tol*(1.0+math.Max(math.Abs(av), math.Abs(bv)))
	case KindInt, KindBool:
		return a.String() == b.String()
	case KindZeroCot:
		return true
	case KindPair:
		return layValuesClose(*a.Left, *b.Left, tol) && layValuesClose(*a.Right, *b.Right, tol)
	case KindShape:
		if len(a.Fields) != len(b.Fields) {
			return false
		}
		for i := range a.Fields {
			if !layValuesClose(a.Fields[i], b.Fields[i], tol) {
				return false
			}
		}
		return true
	case KindArray:
		if len(a.Elems) != len(b.Elems) {
			return false
		}
		for i := range a.Elems {
			if !layValuesClose(a.Elems[i], b.Elems[i], tol) {
				return false
			}
		}
		return true
	}
	return a.String() == b.String()
}

func TestLayC99OutlineDedupAndDeterminism(t *testing.T) {
	tmpDir := t.TempDir()
	laySrc := `package c99_outline_test

case class FoilCfg(a: F64, b: F64, c: F64, d: F64, active: Bool)

def applyStage[N](acc: Buf[F64, N], pts: Buf[F64, N], cfg: FoilCfg, bias: F64): Buf[F64, N] = {
  val k1 = cfg.a * 1.1 + cfg.b * 0.3
  val k2 = cfg.c * 0.7 - cfg.d * 0.2
  val k3 = k1 * k1 + k2
  val k4 = k3 + bias * 0.5
  val k5 = k4 * 0.25 + k1
  pts.view.zip(acc.view).map { (p, y) =>
    if (!cfg.active) {
      y
    } else {
      val s = p * cfg.a + k5
      if (s > 10.0) {
        y
      } else {
        y + (s * cfg.b + cfg.c) / (1.0 + s * s) + cfg.d * 0.1
      }
    }
  }.toBuf
}

@grad
kernel def evolveRepeatedStages[N](
  pts: Buf[F64, N],
  y0: Buf[F64, N],
  f0: FoilCfg,
  f1: FoilCfg,
  f2: FoilCfg,
  f3: FoilCfg,
  steps: I32,
): F64 = {
  val yEnd = Solver.evolve(y0, steps, 2) { y =>
    val y1 = applyStage(y, pts, f0, 0.1)
    val y2 = applyStage(y1, pts, f1, 0.2)
    val y3 = applyStage(y2, pts, f2, 0.3)
    applyStage(y3, pts, f3, 0.4)
  }
  yEnd.map { v => v * v * 0.5 }.sum
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "c99_outline_test", "", laySrc)

	// Compile the VJP 4 times and verify:
	// 1. Byte-for-byte determinism across runs (catches Go map iteration nondeterminism in peval/AD).
	// 2. All 4 repeated forward & reverse stages deduplicate via LAM_NOINLINE static helpers.
	// 3. Consecutive LayStmtHost runs are outlined into `*_hrun_*` helpers.
	// 4. Revolve backward replay emits only ONE advance loop (no duplicated `emitAdvanceSteps`).
	var firstSrc string
	for run := 0; run < 4; run++ {
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile run %d: %v", run, err)
		}
		vjpKD := findKernelBySel(t, c, "evolveRepeatedStages.vjp")
		ck, err := CompileLayKernel(c, vjpKD, TargetC)
		if err != nil {
			t.Fatalf("CompileLayKernel run %d: %v", run, err)
		}
		if run == 0 {
			firstSrc = ck.Source
		} else if ck.Source != firstSrc {
			t.Fatalf("non-deterministic C99 VJP output on run %d", run)
		}
	}

	// Count distinct outlined `mv`/`col` helpers: the 4 forward stages across forward+Revolve+replay
	// and the 4 reverse stages must collapse instead of emitting 12+ copies.
	nMV := strings.Count(firstSrc, "LAM_NOINLINE static void ")
	if nMV == 0 {
		t.Fatalf("expected LAM_NOINLINE static stage helpers in generated C99")
	}
	if !strings.Contains(firstSrc, "_hrun_") {
		t.Fatalf("expected outlined consecutive host-op helper (`_hrun_`) in generated C99")
	}
	if strings.Contains(firstSrc, "_af = 0;") {
		t.Fatalf("expected single merged Revolve advance loop, found legacy duplicate `_af` loop")
	}
	// Verify all 4 forward `applyStage` invocations (across forward + Revolve + replay = 12 sites)
	// and all 4 reverse `applyStage` invocations deduplicated into shared `_mv_` helpers:
	var mvNames []string
	for _, ln := range strings.Split(firstSrc, "\n") {
		if strings.HasPrefix(ln, "LAM_NOINLINE static void ") && strings.Contains(ln, "_mv_") {
			rest := strings.TrimPrefix(ln, "LAM_NOINLINE static void ")
			if idx := strings.IndexByte(rest, '('); idx > 0 {
				mvNames = append(mvNames, rest[:idx])
			}
		}
	}
	if len(mvNames) == 0 || len(mvNames) > 6 {
		t.Fatalf("expected repeated 4-stage forward/reverse loops to deduplicate (1..6 `_mv_` defs), got %d (%v)", len(mvNames), mvNames)
	}
	mvCalls := 0
	for _, name := range mvNames {
		mvCalls += strings.Count(firstSrc, name+"(") - 1 // subtract definition
	}
	if mvCalls < 12 {
		t.Fatalf("expected >=12 deduplicated calls across %d `_mv_` helpers, got %d", len(mvNames), mvCalls)
	}

	// Also verify TargetMetal determinism, shader/PSO deduplication, and host-run outlining:
	var firstMSL, firstMetalDrv string
	var metalStageCount int
	for run := 0; run < 4; run++ {
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(metal) run %d: %v", run, err)
		}
		vjpKD := findKernelBySel(t, c, "evolveRepeatedStages.vjp")
		ck, err := CompileLayKernel(c, vjpKD, TargetMetal)
		if err != nil {
			t.Fatalf("CompileLayKernel(metal) run %d: %v", run, err)
		}
		if run == 0 {
			firstMSL = ck.Source
			firstMetalDrv = ck.HostDriver
			metalStageCount = len(ck.StageNames)
		} else {
			if ck.Source != firstMSL {
				t.Fatalf("non-deterministic Metal MSL VJP output on run %d", run)
			}
			if ck.HostDriver != firstMetalDrv {
				t.Fatalf("non-deterministic Metal HostDriver VJP output on run %d", run)
			}
		}
	}
	if !strings.Contains(firstMetalDrv, "LAM_NOINLINE static void ") || !strings.Contains(firstMetalDrv, "_hrun_") {
		t.Fatalf("expected LAM_NOINLINE `_hrun_` helpers in generated Metal HostDriver")
	}
	if strings.Contains(firstMetalDrv, "_af = 0;") {
		t.Fatalf("expected single merged Revolve advance loop in Metal HostDriver, found legacy duplicate `_af` loop")
	}
	nMetalDispatches := strings.Count(firstMetalDrv, "setComputePipelineState:psos[")
	if metalStageCount == 0 || nMetalDispatches <= metalStageCount {
		t.Fatalf("expected Metal shader/PSO deduplication (dispatches=%d > unique PSOs=%d)", nMetalDispatches, metalStageCount)
	}
	// The 4 repeated forward+reverse stages (plus sum/reduce pairs) must collapse well below total dispatches.
	if nMetalDispatches-metalStageCount < 10 {
		t.Fatalf("expected >=10 deduplicated Metal shader dispatches, got dispatches=%d, unique PSOs=%d", nMetalDispatches, metalStageCount)
	}

	// Verify C99 + c-emu + Metal + VM parity on the compiled kernel!
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}
	pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "evolveRepeatedStages"))
	if err != nil {
		t.Fatalf("LowerLayKernel(primal): %v", err)
	}
	vjpPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "evolveRepeatedStages.vjp"))
	if err != nil {
		t.Fatalf("LowerLayKernel(vjp): %v", err)
	}
	pts := []any{-0.5, 0.2, 1.1, 15.0}
	y0 := []any{0.1, -0.2, 0.3, 0.4}
	mkCfg := func(a, b, cv, d float64, act bool) map[string]any {
		return map[string]any{"a": a, "b": b, "c": cv, "d": d, "active": act}
	}
	f0 := mkCfg(0.6, 0.4, -0.2, 0.5, true)
	f1 := mkCfg(0.8, -0.3, 0.5, 0.2, true)
	f2 := mkCfg(0.5, 0.2, 0.1, -0.4, false)
	f3 := mkCfg(0.7, 0.3, -0.1, 0.6, true)
	pIns, err := buildLayTestInputs(pPlan, []any{pts, y0, f0, f1, f2, f3, 4})
	if err != nil {
		t.Fatalf("buildLayTestInputs(primal): %v", err)
	}
	vIns, err := buildLayTestInputs(vjpPlan, []any{pts, y0, f0, f1, f2, f3, 4, 1.0})
	if err != nil {
		t.Fatalf("buildLayTestInputs(vjp): %v", err)
	}
	vmRes, err := EvalLayKernel(vjpPlan, vIns)
	if err != nil {
		t.Fatalf("EvalLayKernel(vjp): %v", err)
	}
	pVM, err := EvalLayKernel(pPlan, pIns)
	if err != nil {
		t.Fatalf("EvalLayKernel(primal): %v", err)
	}
	targets := []Target{TargetC, TargetCEmu}
	if HasMetalGPU() {
		targets = append(targets, TargetMetal)
	}
	for _, tgt := range targets {
		pOut, err := RunLayCompiledTarget(pPlan, [][]Value{pIns}, tgt)
		if err != nil {
			t.Fatalf("%v primal: %v", tgt, err)
		}
		if pOut[0].Fault != FaultNone {
			t.Fatalf("%v primal unexpected fault %v", tgt, pOut[0].Fault)
		}
		if !layValuesClose(pVM, pOut[0].Val, 1e-11) {
			t.Fatalf("%v primal mismatch vs VM:\n  vm=%s\n  c =%s", tgt, pVM.String(), pOut[0].Val.String())
		}
		vOut, err := RunLayCompiledTarget(vjpPlan, [][]Value{vIns}, tgt)
		if err != nil {
			t.Fatalf("%v vjp: %v", tgt, err)
		}
		if vOut[0].Fault != FaultNone {
			t.Fatalf("%v vjp unexpected fault %v", tgt, vOut[0].Fault)
		}
		if !layValuesClose(vmRes, vOut[0].Val, 1e-11) {
			t.Fatalf("%v VJP mismatch vs VM:\n  vm=%s\n  c =%s", tgt, vmRes.String(), vOut[0].Val.String())
		}
	}
}
