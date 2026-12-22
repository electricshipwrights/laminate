package lam

import (
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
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
	// Because this synthetic kernel is well under the large-kernel threshold, its helpers should
	// use `LAM_ALWAYS_INLINE` so clang can constant-propagate loop-invariant params.
	nHelper := strings.Count(firstSrc, "LAM_ALWAYS_INLINE void ") + strings.Count(firstSrc, "LAM_NOINLINE static void ")
	if nHelper == 0 {
		t.Fatalf("expected outlined stage helpers in generated C99")
	}
	if strings.Count(firstSrc, "LAM_ALWAYS_INLINE void ") == 0 {
		t.Fatalf("expected small/normal kernel helpers to use LAM_ALWAYS_INLINE for full runtime speed")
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
		var rest string
		switch {
		case strings.HasPrefix(ln, "LAM_ALWAYS_INLINE void "):
			rest = strings.TrimPrefix(ln, "LAM_ALWAYS_INLINE void ")
		case strings.HasPrefix(ln, "LAM_NOINLINE static void "):
			rest = strings.TrimPrefix(ln, "LAM_NOINLINE static void ")
		default:
			continue
		}
		if strings.Contains(rest, "_mv_") {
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
	// Verify the large-kernel policy keeps helpers `LAM_NOINLINE static` once total lines exceed 80k,
	// and keeps large multi-call helpers `LAM_NOINLINE static` while inlining small ones in mid-sized kernels.
	bigHelper := "LAM_NOINLINE static void big_mv_1(int x) {\n" + strings.Repeat("    x += 1;\n", 10000) + "}"
	smallHelper := "LAM_NOINLINE static void small_mv_2(int x) {\n" + strings.Repeat("    x += 1;\n", 50) + "}"
	midBody := []string{"    big_mv_1(0);", "    big_mv_1(1);", "    big_mv_1(2);", "    big_mv_1(3);", "    small_mv_2(0);"}
	midOut := applyC99HelperInlinePolicy([]string{bigHelper, smallHelper}, midBody)
	if !strings.HasPrefix(midOut[0], "LAM_NOINLINE static void ") {
		t.Fatalf("expected large 10k-line multi-call helper to stay LAM_NOINLINE in mid-sized kernel")
	}
	if !strings.HasPrefix(midOut[1], "LAM_ALWAYS_INLINE void ") {
		t.Fatalf("expected small 50-line helper to use LAM_ALWAYS_INLINE in mid-sized kernel")
	}
	hugeBody := make([]string, 85000)
	hugeBody[0] = "    small_mv_2(0);"
	hugeOut := applyC99HelperInlinePolicy([]string{smallHelper}, hugeBody)
	if !strings.HasPrefix(hugeOut[0], "LAM_NOINLINE static void ") {
		t.Fatalf("expected huge >80k-line kernel to keep helpers LAM_NOINLINE")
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

	// Verify Swift 6 Metal codegen determinism, cross-stage/cross-kernel shader+PSO dedup,
	// single merged Revolve advance loop, and live Swift 6 + Metal GPU parity vs VM!
	var firstSwSwift, firstSwMSL string
	var swStageCount int
	for run := 0; run < 4; run++ {
		cs, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(swift) run %d: %v", run, err)
		}
		mod, err := CompileSwiftModule(cs, CompileSwiftOptions{ModuleStructName: "DedupSwiftKernels"})
		if err != nil {
			t.Fatalf("CompileSwiftModule run %d: %v", run, err)
		}
		if run == 0 {
			firstSwSwift = mod.SwiftSource
			firstSwMSL = mod.MetalSource
			swStageCount = len(mod.StageNames)
		} else {
			if mod.SwiftSource != firstSwSwift {
				t.Fatalf("non-deterministic SwiftSource on run %d", run)
			}
			if mod.MetalSource != firstSwMSL {
				t.Fatalf("non-deterministic Swift MetalSource on run %d", run)
			}
		}
	}
	if strings.Contains(firstSwSwift, "_ebafSF") {
		t.Fatalf("expected single merged Revolve advance loop in Swift codegen, found duplicate `_ebafSF`")
	}
	nSwDispatches := strings.Count(firstSwSwift, ".setComputePipelineState(self.pipelines[")
	if swStageCount == 0 || nSwDispatches <= swStageCount {
		t.Fatalf("expected Swift Metal shader/PSO deduplication (dispatches=%d > unique PSOs=%d)", nSwDispatches, swStageCount)
	}
	if nSwDispatches-swStageCount < 20 {
		t.Fatalf("expected >=20 deduplicated Swift Metal dispatches across primal+fwd+bwd, got dispatches=%d, unique PSOs=%d", nSwDispatches, swStageCount)
	}
	if HasMetalGPU() {
		swDir := filepath.Join(tmpDir, "swift_dedup_live")
		if err := os.MkdirAll(swDir, 0o755); err != nil {
			t.Fatalf("mkdir swift_dedup_live: %v", err)
		}
		cs, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(swift live): %v", err)
		}
		swMod, err := WriteSwiftModule(cs, CompileSwiftOptions{ModuleStructName: "DedupSwiftKernels"}, swDir)
		if err != nil {
			t.Fatalf("WriteSwiftModule: %v", err)
		}
		// Extract VM reference scalar output + dPts[0], dY0[0], dF0.a, dF2.a (inactive foil -> 0), dF3.b:
		var vmParts []Value
		if vmRes.Kind == KindShape {
			vmParts = vmRes.Fields
		} else {
			cur := vmRes
			for cur.Kind == KindPair {
				vmParts = append(vmParts, *cur.Left)
				cur = *cur.Right
			}
			vmParts = append(vmParts, cur)
		}
		if len(vmParts) < 6 {
			t.Fatalf("unexpected VJP result shape %v (parts=%d)", vmRes.Kind, len(vmParts))
		}
		dPts0 := vmParts[0].Elems[0].AsF64()
		dY0_0 := vmParts[1].Elems[0].AsF64()
		dF0a := vmParts[2].Fields[0].AsF64()
		dF2a := vmParts[4].Fields[0].AsF64()
		dF3b := vmParts[5].Fields[1].AsF64()

		driverSrc := fmt.Sprintf(`import Foundation
import Metal

func checkClose(_ name: String, _ got: Double, _ want: Double, _ tol: Double) {
    if !got.isFinite || abs(got - want) > tol * (1.0 + abs(want)) {
        fputs("MISMATCH \(name): got=\(got) want=\(want) tol=\(tol)\n", stderr)
        exit(1)
    }
}

@main
struct DedupMain {
    static func main() {
        guard let device = MTLCreateSystemDefaultDevice() else {
            print("NO_METAL_DEVICE")
            exit(0)
        }
        do {
            let k = try DedupSwiftKernels(device: device)
            let pts: [Double] = [-0.5, 0.2, 1.1, 15.0]
            let y0: [Double] = [0.1, -0.2, 0.3, 0.4]
            let f0 = FoilCfg(a: 0.6, b: 0.4, c: -0.2, d: 0.5, active: true)
            let f1 = FoilCfg(a: 0.8, b: -0.3, c: 0.5, d: 0.2, active: true)
            let f2 = FoilCfg(a: 0.5, b: 0.2, c: 0.1, d: -0.4, active: false)
            let f3 = FoilCfg(a: 0.7, b: 0.3, c: -0.1, d: 0.6, active: true)
            let pOut = try k.evolveRepeatedStages(pts: pts, y0: y0, f0: f0, f1: f1, f2: f2, f3: f3, steps: 4)
            checkClose("primal", pOut, %.17g, 1e-11)
            let g = try k.evolveRepeatedStages.vjp(pts: pts, y0: y0, f0: f0, f1: f1, f2: f2, f3: f3, steps: 4, dOut: 1.0)
            checkClose("dPts[0]", g.pts[0], %.17g, 1e-11)
            checkClose("dY0[0]", g.y0[0], %.17g, 1e-11)
            checkClose("dF0.a", g.f0.a, %.17g, 1e-11)
            checkClose("dF2.a", g.f2.a, %.17g, 1e-11)
            checkClose("dF3.b", g.f3.b, %.17g, 1e-11)
            print("SWIFT_DEDUP_OK")
        } catch {
            fputs("ERROR: \(error)\n", stderr)
            exit(1)
        }
    }
}
`, pVM.AsF64(), dPts0, dY0_0, dF0a, dF2a, dF3b)
		driverPath := filepath.Join(swDir, "Main.swift")
		if err := os.WriteFile(driverPath, []byte(driverSrc), 0o644); err != nil {
			t.Fatalf("write Main.swift: %v", err)
		}
		binPath := filepath.Join(swDir, "swift_dedup_test")
		cmd, err := BuildSwiftCommand(binPath, false, filepath.Join(swDir, swMod.RuntimeFileName), filepath.Join(swDir, swMod.SwiftFileName), driverPath)
		if err != nil {
			t.Fatalf("BuildSwiftCommand: %v", err)
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("swiftc failed: %v\n%s", err, string(out))
		}
		runOut, err := exec.Command(binPath).CombinedOutput()
		if err != nil {
			t.Fatalf("Swift dedup binary failed: %v\n%s", err, string(runOut))
		}
		if !strings.Contains(string(runOut), "SWIFT_DEDUP_OK") && !strings.Contains(string(runOut), "NO_METAL_DEVICE") {
			t.Fatalf("unexpected Swift dedup output: %s", string(runOut))
		}
	}
}

func TestLaySwiftMetalPR44ReviewRegressions(t *testing.T) {
	// 1. Reserved kernel name `offTableBuf` must fail with a clear compile error instead of invalid Swift.
	{
		tmpDir := t.TempDir()
		laySrc := `package reserved_off_test

kernel def offTableBuf[N](b: Buf[F32, N]): F32 = b.sum
`
		layPath := writeScalaPackageFiles(t, tmpDir, "reserved_off_test", "", laySrc)
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(offTableBuf): %v", err)
		}
		_, err = CompileSwiftModule(c, CompileSwiftOptions{})
		if err == nil || !strings.Contains(err.Error(), "offTableBuf") {
			t.Fatalf("expected CompileSwiftModule to reject kernel named `offTableBuf`, got err=%v", err)
		}
	}

	// 2. `emitMetalFaultCommit` must treat read-only Swift `_sh*` / `_sd*` tokens as pure and CSE duplicates.
	{
		comp := newCompiler(nil, TargetMetal)
		comp.indent = 1
		comp.lines = []string{
			"    const uint flt_1 = (_sh0_flt) | ((_sd0 < 0) ? LAM_FAULT_OOB : 0u);",
			"    const uint flt_2 = (_sh0_flt) | ((_sd0 < 0) ? LAM_FAULT_OOB : 0u);",
		}
		comp.emitMetalFaultCommit([]string{"flt_1", "flt_2"}, []string{"_ib0"})
		joined := strings.Join(comp.lines, "\n")
		if strings.Contains(joined, "const uint flt_2 =") {
			t.Fatalf("expected repeated pure `_sh0_flt`/`_sd0` fault check to be deduplicated, got:\n%s", joined)
		}
	}

	// 3. Large non-escaping host temporaries (`Arr[F32, 12000]`) must stay in `_hostBuf` rather than
	// overflowing the Metal compute thread stack during module initialization.
	// Keep the 12,000-element kernel for the codegen check (so even huge arrays never become `_hl*`
	// stack locals), and run a 512-element over-budget kernel (> 1 KB per-var cap, ~4 KB total with
	// `_eflt`) live on the GPU so macOS CI's virtual GPU isn't hit by 94 KB `.scan` stack arrays.
	{
		tmpDir := t.TempDir()
		bigSrc := `package big_host_stack_test

kernel def big_host[N](b: Buf[F32, N], s: F32): F32 = {
  val a: Arr[F32, 12000] = (0 until 12000).scan(s) { (acc, i) => acc * 0.999f + 1.0f }
  val c: Arr[F32, 12000] = a.scan(s) { (acc, x) => acc * 0.5f + x }
  val t = c.foldLeft(0.0f) { (acc, x) => acc + x } + a(3)
  b.map { x => x * t }.sum
}
`
		bigPath := writeScalaPackageFiles(t, tmpDir, "big_host_stack_test", "", bigSrc)
		cBig, err := ast.LoadCorpusFile(bigPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(big_host): %v", err)
		}
		bigMod, err := CompileSwiftModule(cBig, CompileSwiftOptions{ModuleStructName: "BigHostKernels"})
		if err != nil {
			t.Fatalf("CompileSwiftModule(big_host): %v", err)
		}
		for _, ln := range strings.Split(bigMod.MetalSource, "\n") {
			if strings.Contains(ln, "_hl") && strings.Contains(ln, "lam_arr_") {
				t.Fatalf("large 12000-element array temporary unexpectedly placed on Metal thread stack: %s", ln)
			}
		}

		liveTmpDir := t.TempDir()
		liveSrc := `package over_budget_host_test

kernel def over_budget_host[N](b: Buf[F32, N], s: F32): F32 = {
  val a: Arr[F32, 512] = (0 until 512).scan(s) { (acc, i) => acc * 0.999f + 1.0f }
  val c: Arr[F32, 512] = a.scan(s) { (acc, x) => acc * 0.5f + x }
  val t = c.foldLeft(0.0f) { (acc, x) => acc + x } + a(3)
  b.map { x => x * t }.sum
}
`
		livePath := writeScalaPackageFiles(t, liveTmpDir, "over_budget_host_test", "", liveSrc)
		c, err := ast.LoadCorpusFile(livePath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(over_budget_host): %v", err)
		}
		plan, err := LowerLayKernel(c, findKernelBySel(t, c, "over_budget_host"))
		if err != nil {
			t.Fatalf("LowerLayKernel(over_budget_host): %v", err)
		}
		inVals, err := buildLayTestInputs(plan, []any{[]any{1.0, -0.5, 0.25, 2.0}, 0.5})
		if err != nil {
			t.Fatalf("buildLayTestInputs(over_budget_host): %v", err)
		}
		vmVal, err := EvalLayKernel(plan, inVals)
		if err != nil {
			t.Fatalf("EvalLayKernel(over_budget_host): %v", err)
		}

		swDir := filepath.Join(liveTmpDir, "swift_over_budget_host")
		if err := os.MkdirAll(swDir, 0o755); err != nil {
			t.Fatalf("mkdir swift_over_budget_host: %v", err)
		}
		swMod, err := WriteSwiftModule(c, CompileSwiftOptions{ModuleStructName: "OverBudgetHostKernels"}, swDir)
		if err != nil {
			t.Fatalf("WriteSwiftModule(over_budget_host): %v", err)
		}
		for _, ln := range strings.Split(swMod.MetalSource, "\n") {
			if strings.Contains(ln, "_hl") && strings.Contains(ln, "lam_arr_") {
				t.Fatalf("over-budget 512-element array temporary unexpectedly placed on Metal thread stack: %s", ln)
			}
		}

		if HasMetalGPU() {
			driverSrc := fmt.Sprintf(`import Foundation
import Metal

@main
struct OverBudgetHostMain {
    static func main() {
        guard let device = MTLCreateSystemDefaultDevice() else {
            print("NO_METAL_DEVICE")
            exit(0)
        }
        do {
            let k = try OverBudgetHostKernels(device: device)
            let got = try k.over_budget_host(b: [1.0, -0.5, 0.25, 2.0], s: 0.5)
            let want: Float = %.9g
            if !got.isFinite || abs(got - want) > 1e-4 * (1.0 + abs(want)) {
                fputs("MISMATCH over_budget_host: got=\(got) want=\(want)\n", stderr)
                exit(1)
            }
            print("OVER_BUDGET_HOST_SWIFT_OK")
        } catch {
            fputs("ERROR: \(error)\n", stderr)
            exit(1)
        }
    }
}
`, vmVal.AsF64())
			driverPath := filepath.Join(swDir, "Main.swift")
			if err := os.WriteFile(driverPath, []byte(driverSrc), 0o644); err != nil {
				t.Fatalf("write Main.swift: %v", err)
			}
			binPath := filepath.Join(swDir, "over_budget_host_test")
			cmd, err := BuildSwiftCommand(binPath, false, filepath.Join(swDir, swMod.RuntimeFileName), filepath.Join(swDir, swMod.SwiftFileName), driverPath)
			if err != nil {
				t.Fatalf("BuildSwiftCommand: %v", err)
			}
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("swiftc(over_budget_host) failed: %v\n%s", err, string(out))
			}
			runOut, err := exec.Command(binPath).CombinedOutput()
			if err != nil {
				t.Fatalf("Swift over_budget_host binary failed: %v\n%s", err, string(runOut))
			}
			if !strings.Contains(string(runOut), "OVER_BUDGET_HOST_SWIFT_OK") && !strings.Contains(string(runOut), "NO_METAL_DEVICE") {
				t.Fatalf("unexpected over_budget_host output: %s", string(runOut))
			}
		}
	}
}
