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

func decodePhase3Value(raw any, target Shape) (Value, error) {
	if target.Kind == KindArray {
		arr, ok := raw.([]any)
		if !ok {
			return Value{}, fmt.Errorf("expected slice for %s, got %T", target.String(), raw)
		}
		elems := make([]Value, len(arr))
		for i, item := range arr {
			ev, err := decodePhase3Value(item, *target.Elem)
			if err != nil {
				return Value{}, fmt.Errorf("[%d]: %w", i, err)
			}
			elems[i] = ev
		}
		return TypedArrayVal(elems, DefaultConcreteShape(*target.Elem))
	}
	if target.Kind == KindShape {
		obj, ok := raw.(map[string]any)
		if !ok {
			return Value{}, fmt.Errorf("expected map for shape %s, got %T", target.ShapeName, raw)
		}
		flds := make([]Value, len(target.SlotNames))
		for i, sn := range target.SlotNames {
			v, exists := obj[sn]
			if !exists {
				return Value{}, fmt.Errorf("missing slot %q on %s", sn, target.ShapeName)
			}
			fv, err := decodePhase3Value(v, target.SlotShapes[i])
			if err != nil {
				return Value{}, fmt.Errorf("%s.%s: %w", target.ShapeName, sn, err)
			}
			flds[i] = fv
		}
		return Value{Kind: KindShape, Fields: flds, Shape: target}, nil
	}
	if target.Kind == KindPair {
		obj, ok := raw.(map[string]any)
		if !ok {
			return Value{}, fmt.Errorf("expected pair/tuple map for %s, got %T", target.String(), raw)
		}
		if pv, ok := obj["pair"].([]any); ok && len(pv) == 2 {
			l, err := decodePhase3Value(pv[0], *target.Left)
			if err != nil {
				return Value{}, err
			}
			r, err := decodePhase3Value(pv[1], *target.Right)
			if err != nil {
				return Value{}, err
			}
			return PairVal(l, r)
		}
		return ParseJSONValueAs(raw, DefaultConcreteShape(target))
	}
	return ParseJSONValueAs(raw, DefaultConcreteShape(target))
}

func buildLayTestInputs(plan *LayKernelPlan, rawIns []any) ([]Value, error) {
	if len(rawIns) != len(plan.Kernel.Params) {
		return nil, fmt.Errorf("kernel %s expects %d inputs, got %d", plan.Kernel.Selector, len(plan.Kernel.Params), len(rawIns))
	}
	anon := 0
	out := make([]Value, len(plan.Kernel.Params))
	for i, p := range plan.Kernel.Params {
		sh, err := ResolveTypeExpr(plan.Corpus, p.Type, nil, &anon, true)
		if err != nil {
			return nil, fmt.Errorf("param %d (%s): %w", i, p.Name, err)
		}
		v, err := decodePhase3Value(rawIns[i], sh)
		if err != nil {
			return nil, fmt.Errorf("input %d (%s): %w", i, p.Name, err)
		}
		out[i] = v
	}
	return out, nil
}

func HasMetalGPU() bool {
	return HasMetalDevice()
}

type phase3CompiledResult struct {
	Val   Value
	Fault FaultMask
}

func RunLayCompiledTarget(plan *LayKernelPlan, batch [][]Value, tgt Target) ([]phase3CompiledResult, error) {
	if (tgt == TargetC || tgt == TargetCEmu) && !HasCCompiler() {
		return nil, fmt.Errorf("C compiler unavailable")
	}
	res, err := EvalCompiledLayBatch(plan, batch, tgt)
	if err != nil {
		return nil, err
	}
	out := make([]phase3CompiledResult, len(res))
	for i, r := range res {
		var flt FaultMask
		if r.Err != nil {
			if f, ok := ExtractRuntimeFault(r.Err); ok {
				flt = f
			} else {
				return nil, r.Err
			}
		}
		out[i] = phase3CompiledResult{Val: r.Val, Fault: flt}
	}
	return out, nil
}

func evalLayVMWithFault(plan *LayKernelPlan, ins []Value) (Value, LayDynamicExecStats, FaultMask, error) {
	v, st, err := EvalLayKernelWithStats(plan, ins)
	if err != nil {
		if flt, ok := ExtractRuntimeFault(err); ok {
			return v, st, flt, nil
		}
		return v, st, FaultNone, err
	}
	return v, st, FaultNone, nil
}

// TestPhase3ScatterAddPrimalGradAndFaults verifies deterministic `dest.scatterAdd(src) { x => ... }`
// across VM, C99, c-emu, and Metal:
//   - Single-target `(I32, C)` and multi-target `Arr[(I32, C), 2]` unstructured flux conservation
//   - Scalar `F64`, scalar `F32`, and composite struct `Vec2[F64]` destinations
//   - Fused `View` source (`faces.view.map { ... }`)
//   - `@grad` (`fwd`/`bwd`/`vjp`) checked against central finite differences (G4)
//   - Repeat bit-identity (G5) and `M == 0` / `N == 0` / OOB / non-finite fault parity (G6)
func TestPhase3ScatterAddPrimalGradAndFaults(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package phase3.scatter

case class Edge(left: I32, right: I32, weight: F64)
case class Vec2(x: F64, y: F64)

@grad
kernel def scatterSingle[N, M](
  dest: Buf[F64, N],
  idx: Buf[I32, M],
  vals: Buf[F64, M],
  scale: F64,
): F64 = {
  val out = dest.scatterAdd(idx.zip(vals)) { iv =>
    val (i, v) = iv
    (i, v * v * scale)
  }
  out.map { x => x * x * 0.5 + x * 0.25 }.sum
}

@grad
kernel def scatterMultiEdge[N, M](
  dest: Buf[F64, N],
  edges: Buf[Edge, M],
  fluxScale: F64,
): F64 = {
  val viewEdges = edges.view.map { e => Edge(e.left, e.right, e.weight * fluxScale) }
  val out = dest.scatterAdd(viewEdges) { e =>
    val fl = e.weight * (1.0 + 0.2 * e.weight)
    Arr((e.left, -fl), (e.right, fl))
  }
  out.map { x => x * x * 0.5 + 0.1 * x }.sum
}

@grad
kernel def scatterStruct[N, M](
  dest: Buf[Vec2, N],
  idx: Buf[I32, M],
  dx: Buf[F64, M],
  dy: Buf[F64, M],
): F64 = {
  val out = dest.scatterAdd(idx.zip(dx.zip(dy))) { item =>
    val (i, xy) = item
    (i, Vec2(xy._1 * 1.5, xy._2 * -0.75))
  }
  out.map { v => v.x * v.x + 0.5 * v.y * v.y + 0.3 * v.x * v.y }.sum
}

@grad
kernel def scatterF32[N, M](
  dest: Buf[F32, N],
  idx: Buf[I32, M],
  vals: Buf[F32, M],
): F32 = {
  val out = dest.scatterAdd(idx.zip(vals)) { iv =>
    val (i, v) = iv
    (i, v * 2.0)
  }
  out.map { x => x * x * 0.5 }.sum
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "scatter_test", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	// Verify `lam grad` prints clean `@synthesized` output with `scatterAdd`!
	gradDump, err := FormatScalaSynthesizedGrad(c, "scatterMultiEdge")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(scatterMultiEdge): %v", err)
	}
	if !strings.Contains(gradDump, "scatterAdd") {
		t.Fatalf("expected scatterAdd in grad dump:\n%s", gradDump)
	}

	// 1. Single-target scatterAdd primal + VJP across VM, C99, c-emu, Metal + central FD (G4):
	{
		destVals := []float64{0.5, -0.3, 1.2, 0.4}
		idxVals := []any{0, 2, 0, 3, 2, 0}
		valVals := []float64{0.4, -0.7, 0.9, 0.3, 0.5, -0.2}
		scaleVal := 1.35

		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "scatterSingle"))
		if err != nil {
			t.Fatalf("LowerLayKernel(scatterSingle): %v", err)
		}
		vjpPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "scatterSingle.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(scatterSingle.vjp): %v", err)
		}
		pInputs, err := buildLayTestInputs(pPlan, []any{toAnySlice(destVals), idxVals, toAnySlice(valVals), scaleVal})
		if err != nil {
			t.Fatalf("buildLayTestInputs(primal): %v", err)
		}
		vjpInputs, err := buildLayTestInputs(vjpPlan, []any{toAnySlice(destVals), idxVals, toAnySlice(valVals), scaleVal, 1.0})
		if err != nil {
			t.Fatalf("buildLayTestInputs(vjp): %v", err)
		}

		vmOut, err := EvalLayKernel(pPlan, pInputs)
		if err != nil {
			t.Fatalf("VM scatterSingle: %v", err)
		}
		vmGrad, err := EvalLayKernel(vjpPlan, vjpInputs)
		if err != nil {
			t.Fatalf("VM scatterSingle.vjp: %v", err)
		}

		// Central FD check (G4) on dest, vals, and scale:
		eps := 1e-6
		evalPrimal := func(dv, vv []float64, sc float64) float64 {
			ins, err := buildLayTestInputs(pPlan, []any{toAnySlice(dv), idxVals, toAnySlice(vv), sc})
			if err != nil {
				t.Fatalf("buildLayTestInputs: %v", err)
			}
			out, err := EvalLayKernel(pPlan, ins)
			if err != nil {
				t.Fatalf("EvalLayKernel: %v", err)
			}
			return out.AsF64()
		}
		dDest := vmGrad.Fields[0].Elems
		for i := range destVals {
			p, m := append([]float64(nil), destVals...), append([]float64(nil), destVals...)
			p[i] += eps
			m[i] -= eps
			fd := (evalPrimal(p, valVals, scaleVal) - evalPrimal(m, valVals, scaleVal)) / (2 * eps)
			got := dDest[i].AsF64()
			if math.Abs(got-fd) > 1e-6*(1+math.Abs(fd)) {
				t.Fatalf("scatterSingle dDest[%d]=%.10g, FD=%.10g", i, got, fd)
			}
		}
		dVals := vmGrad.Fields[1].Elems
		for i := range valVals {
			p, m := append([]float64(nil), valVals...), append([]float64(nil), valVals...)
			p[i] += eps
			m[i] -= eps
			fd := (evalPrimal(destVals, p, scaleVal) - evalPrimal(destVals, m, scaleVal)) / (2 * eps)
			got := dVals[i].AsF64()
			if math.Abs(got-fd) > 1e-6*(1+math.Abs(fd)) {
				t.Fatalf("scatterSingle dVals[%d]=%.10g, FD=%.10g", i, got, fd)
			}
		}
		fdScale := (evalPrimal(destVals, valVals, scaleVal+eps) - evalPrimal(destVals, valVals, scaleVal-eps)) / (2 * eps)
		gotScale := vmGrad.Fields[2].AsF64()
		if math.Abs(gotScale-fdScale) > 1e-6*(1+math.Abs(fdScale)) {
			t.Fatalf("scatterSingle dScale=%.10g, FD=%.10g", gotScale, fdScale)
		}

		// Cross-backend parity (C99, c-emu, Metal) + determinism (G5):
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			out1, err := RunLayCompiledTarget(pPlan, [][]Value{pInputs}, tgt)
			if err != nil {
				t.Fatalf("%v scatterSingle: %v", tgt, err)
			}
			if out1[0].Fault != FaultNone {
				t.Fatalf("%v scatterSingle unexpected fault %v", tgt, out1[0].Fault)
			}
			if math.Abs(out1[0].Val.AsF64()-vmOut.AsF64()) > 1e-11 {
				t.Fatalf("%v scatterSingle=%.15g, VM=%.15g", tgt, out1[0].Val.AsF64(), vmOut.AsF64())
			}
			g1, err := RunLayCompiledTarget(vjpPlan, [][]Value{vjpInputs, vjpInputs}, tgt)
			if err != nil {
				t.Fatalf("%v scatterSingle.vjp: %v", tgt, err)
			}
			if g1[0].Fault != FaultNone || g1[1].Fault != FaultNone {
				t.Fatalf("%v scatterSingle.vjp fault %v / %v", tgt, g1[0].Fault, g1[1].Fault)
			}
			if g1[0].Val.String() != g1[1].Val.String() {
				t.Fatalf("%v scatterSingle.vjp non-deterministic (G5): %s vs %s", tgt, g1[0].Val.String(), g1[1].Val.String())
			}
			if math.Abs(g1[0].Val.Fields[2].AsF64()-gotScale) > 1e-11 {
				t.Fatalf("%v scatterSingle.vjp dScale=%.15g, VM=%.15g", tgt, g1[0].Val.Fields[2].AsF64(), gotScale)
			}
		}

		// Empty M == 0 (dest unchanged, 0 faults), N == 0 & M > 0 (FAULT_OOB), OOB idx (FAULT_OOB), NaN delta (FAULT_NONFINITE):
		emptyMIns, _ := buildLayTestInputs(pPlan, []any{toAnySlice(destVals), []any{}, []any{}, scaleVal})
		emptyNBadIns, _ := buildLayTestInputs(pPlan, []any{[]any{}, []any{0}, []any{1.0}, scaleVal})
		oobIdxIns, _ := buildLayTestInputs(pPlan, []any{toAnySlice(destVals), []any{0, 4, -1}, []any{1.0, 2.0, 3.0}, scaleVal})
		nanIns, _ := buildLayTestInputs(pPlan, []any{toAnySlice(destVals), []any{0, 1}, []any{math.NaN(), 1.0}, scaleVal})

		checkFault := func(name string, ins []Value, wantMask FaultMask) {
			_, _, vmFlt, err := evalLayVMWithFault(pPlan, ins)
			if err != nil {
				t.Fatalf("VM %s err: %v", name, err)
			}
			if (wantMask == FaultNone && vmFlt != FaultNone) || (wantMask != FaultNone && vmFlt&wantMask == 0) {
				t.Fatalf("VM %s fault=%v, want %v", name, vmFlt, wantMask)
			}
			for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
				if tgt == TargetMetal && !HasMetalGPU() {
					continue
				}
				res, err := RunLayCompiledTarget(pPlan, [][]Value{ins}, tgt)
				if err != nil {
					t.Fatalf("%v %s err: %v", tgt, name, err)
				}
				if (wantMask == FaultNone && res[0].Fault != FaultNone) || (wantMask != FaultNone && res[0].Fault&wantMask == 0) {
					t.Fatalf("%v %s fault=%v, want %v", tgt, name, res[0].Fault, wantMask)
				}
			}
		}
		checkFault("empty_M", emptyMIns, FaultNone)
		checkFault("empty_N_nonempty_M", emptyNBadIns, FaultOOB)
		checkFault("oob_idx", oobIdxIns, FaultOOB)
		checkFault("nan_delta", nanIns, FaultNonFinite)
	}

	// 2. Multi-target `Arr[(I32, F64), 2]` with fused View source + `@grad` FD check across all backends:
	{
		destVals := []float64{1.0, 2.0, -0.5, 0.25}
		edgeInputs := []any{
			map[string]any{"left": 0, "right": 1, "weight": 0.6},
			map[string]any{"left": 1, "right": 2, "weight": -0.4},
			map[string]any{"left": 2, "right": 3, "weight": 0.8},
			map[string]any{"left": 3, "right": 0, "weight": 0.3},
			map[string]any{"left": 0, "right": 2, "weight": -0.25},
		}
		fluxScale := 1.2

		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "scatterMultiEdge"))
		if err != nil {
			t.Fatalf("LowerLayKernel(scatterMultiEdge): %v", err)
		}
		vjpPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "scatterMultiEdge.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(scatterMultiEdge.vjp): %v", err)
		}
		vIns, err := buildLayTestInputs(vjpPlan, []any{toAnySlice(destVals), edgeInputs, fluxScale, 1.0})
		if err != nil {
			t.Fatalf("buildLayTestInputs(multiEdge.vjp): %v", err)
		}
		vmG, err := EvalLayKernel(vjpPlan, vIns)
		if err != nil {
			t.Fatalf("VM scatterMultiEdge.vjp: %v", err)
		}
		eps := 1e-6
		pPlus, _ := buildLayTestInputs(pPlan, []any{toAnySlice(destVals), edgeInputs, fluxScale + eps})
		pMinus, _ := buildLayTestInputs(pPlan, []any{toAnySlice(destVals), edgeInputs, fluxScale - eps})
		oP, _ := EvalLayKernel(pPlan, pPlus)
		oM, _ := EvalLayKernel(pPlan, pMinus)
		fdFS := (oP.AsF64() - oM.AsF64()) / (2 * eps)
		gotFS := vmG.Fields[2].AsF64()
		if math.Abs(gotFS-fdFS) > 1e-6*(1+math.Abs(fdFS)) {
			t.Fatalf("scatterMultiEdge dFluxScale=%.10g, FD=%.10g", gotFS, fdFS)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vjpPlan, [][]Value{vIns}, tgt)
			if err != nil {
				t.Fatalf("%v scatterMultiEdge.vjp: %v", tgt, err)
			}
			if res[0].Fault != FaultNone {
				t.Fatalf("%v scatterMultiEdge.vjp fault %v", tgt, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[2].AsF64()-gotFS) > 1e-10 {
				t.Fatalf("%v scatterMultiEdge dFluxScale=%.15g, VM=%.15g", tgt, res[0].Val.Fields[2].AsF64(), gotFS)
			}
		}
	}

	// 3. Struct `Vec2[F64]` and `F32` scatterAdd across VM, C99, c-emu, Metal:
	{
		destV := []any{
			map[string]any{"x": 0.2, "y": -0.3},
			map[string]any{"x": 0.5, "y": 0.1},
			map[string]any{"x": -0.4, "y": 0.6},
		}
		idxV := []any{1, 0, 1, 2}
		dxV := []float64{0.3, -0.5, 0.7, 0.2}
		dyV := []float64{-0.2, 0.4, 0.1, -0.6}

		vjpPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "scatterStruct.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(scatterStruct.vjp): %v", err)
		}
		vIns, err := buildLayTestInputs(vjpPlan, []any{destV, idxV, toAnySlice(dxV), toAnySlice(dyV), 1.0})
		if err != nil {
			t.Fatalf("buildLayTestInputs(scatterStruct.vjp): %v", err)
		}
		vmG, err := EvalLayKernel(vjpPlan, vIns)
		if err != nil {
			t.Fatalf("VM scatterStruct.vjp: %v", err)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vjpPlan, [][]Value{vIns}, tgt)
			if err != nil {
				t.Fatalf("%v scatterStruct.vjp: %v", tgt, err)
			}
			if res[0].Fault != FaultNone {
				t.Fatalf("%v scatterStruct.vjp fault %v", tgt, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[1].Elems[0].AsF64()-vmG.Fields[1].Elems[0].AsF64()) > 1e-10 {
				t.Fatalf("%v scatterStruct dDx[0]=%.15g, VM=%.15g", tgt, res[0].Val.Fields[1].Elems[0].AsF64(), vmG.Fields[1].Elems[0].AsF64())
			}
		}

		f32Plan, err := LowerLayKernel(c, findKernelBySel(t, c, "scatterF32.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(scatterF32.vjp): %v", err)
		}
		f32Ins, err := buildLayTestInputs(f32Plan, []any{toAnySlice([]float64{0.5, -0.2, 0.8}), []any{0, 2, 0, 1}, toAnySlice([]float64{0.3, -0.4, 0.5, 0.2}), 1.0})
		if err != nil {
			t.Fatalf("buildLayTestInputs(scatterF32.vjp): %v", err)
		}
		vmF32, err := EvalLayKernel(f32Plan, f32Ins)
		if err != nil {
			t.Fatalf("VM scatterF32.vjp: %v", err)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(f32Plan, [][]Value{f32Ins}, tgt)
			if err != nil {
				t.Fatalf("%v scatterF32.vjp: %v", tgt, err)
			}
			if res[0].Fault != FaultNone {
				t.Fatalf("%v scatterF32.vjp fault %v", tgt, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[1].Elems[0].AsF64()-vmF32.Fields[1].Elems[0].AsF64()) > 1e-5 {
				t.Fatalf("%v scatterF32 dVals[0]=%.10g, VM=%.10g", tgt, res[0].Val.Fields[1].Elems[0].AsF64(), vmF32.Fields[1].Elems[0].AsF64())
			}
		}
	}
}

// TestPhase3ActiveGatherADAndAMRMesh verifies:
//   - Active captured `buf(i)` gather AD (`O(N + M)` via `scatterAdd`) inside `map`, `sum`, `scatterAdd`, `reduce2d`, `tabulate2d`
//   - Guarded gather `select(i >= 0 && i < N, buf(i), 0.0)` with OOB indices & `N == 0` (zero spurious `FAULT_OOB`)
//   - Branch gather (`if/else`) AD
//   - Unstructured `AMRMesh[C, F]` cut-cell flux + nonlinear 3D `shift3d` (`Halo.Periodic` + `Halo.Zero`) + mixed-precision `Solver.pcg` (`F64` outer + `F32` precond)
func TestPhase3ActiveGatherADAndAMRMesh(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package phase3.gather_amr

case class FacePair(left: I32, right: I32, area: F64)
case class AMRMesh[C, F](vol: Buf[F64, C], faces: Buf[FacePair, F])

@grad
kernel def amrFluxDiv[C, F](mesh: AMRMesh[C, F], phi: Buf[F64, C], diff: F64): F64 = {
  val zeros = phi.map { _ => 0.0 }
  val div = zeros.scatterAdd(mesh.faces) { f =>
    val pL = phi(f.left)
    val pR = phi(f.right)
    val fl = diff * f.area * (pR - pL)
    Arr((f.left, fl), (f.right, -fl))
  }
  div.zip(mesh.vol).map { (d, v) => (d / v) * (d / v) * 0.5 }.sum
}

@grad
kernel def guardedGather[N, M](xs: Buf[F64, N], idxs: Buf[I32, M]): F64 = {
  idxs.map { i =>
    val ok = i >= 0 && i < N
    val v = select(ok, xs(i), 0.0)
    v * v + 0.5 * v
  }.sum
}

@grad
kernel def branchGather[N, M](xs: Buf[F64, N], idxA: Buf[I32, M], idxB: Buf[I32, M], useA: Bool): F64 = {
  idxA.zip(idxB).map { (ia, ib) =>
    val v = if (useA) { xs(ia) * 2.0 } else { xs(ib) * -1.5 }
    v * v * 0.5
  }.sum
}

@grad
kernel def nonlinearStencil3D[N](u: Buf[F64, N], nx: I32, ny: I32, nz: I32, alpha: F64): F64 = {
  val dims = (nx, ny, nz)
  val px = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
  val mx = u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
  val py = u.shift3d(dims, (0, 1, 0), Halo.Zero)
  val my = u.shift3d(dims, (0, -1, 0), Halo.Zero)
  val pz = u.shift3d(dims, (0, 0, 1), Halo.Zero)
  val mz = u.shift3d(dims, (0, 0, -1), Halo.Zero)
  u.zip(px.zip(mx)).zip(py.zip(my).zip(pz.zip(mz))).map { (ux, yz) =>
    val (c, xlr) = ux
    val (ylr, zlr) = yz
    val lap = (xlr._1 + xlr._2 + ylr._1 + ylr._2 + zlr._1 + zlr._2) - 6.0 * c
    val nl = c * c + alpha * lap * (1.0 + 0.1 * c)
    nl * nl * 0.5
  }.sum
}

@grad
kernel def mixedPrecDefectPCG[N](diag: Buf[F64, N], rhs: Buf[F64, N], coup: F64): F64 = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  val diagF32 = diag.map { d => d.toF32 }
  val coupF32 = coup.toF32
  val x = Solver.pcg(rhs, x0, 1e-11, 80)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) =>
        dv._1 * dv._2 - coup * (lr._1 + lr._2)
      }.toBuf
    },
    precond = { r =>
      // F32 1-step damped Jacobi preconditioner inside F64 outer PCG (C5 mixed-precision defect correction):
      val rF = r.map { ri => ri.toF32 }
      val z0 = diagF32.zip(rF).map { (d, ri) => ri / d }.toBuf
      val zL = z0.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val zR = z0.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diagF32.zip(rF).zip(zL.zip(zR)).map { (dr, lr) =>
        ((dr._2 + coupF32 * (lr._1 + lr._2)) / dr._1).toF64
      }.toBuf
    },
  )
  x.map { xi => xi * xi * 0.5 + 0.2 * xi }.sum
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "gather_amr", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	// 1. AMRMesh cut-cell flux divergence: gathers `phi(f.left)`, `phi(f.right)` inside `scatterAdd` + `@grad` FD (G4):
	{
		vols := []float64{1.2, 0.8, 1.5, 1.0}
		faces := []any{
			map[string]any{"left": 0, "right": 1, "area": 0.5},
			map[string]any{"left": 1, "right": 2, "area": 0.7},
			map[string]any{"left": 2, "right": 3, "area": 0.6},
			map[string]any{"left": 3, "right": 0, "area": 0.4},
			map[string]any{"left": 0, "right": 2, "area": 0.3},
		}
		phi := []float64{1.1, -0.4, 0.7, 0.2}
		diff := 0.85

		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "amrFluxDiv"))
		if err != nil {
			t.Fatalf("LowerLayKernel(amrFluxDiv): %v", err)
		}
		vjpPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "amrFluxDiv.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(amrFluxDiv.vjp): %v", err)
		}
		meshArg := map[string]any{"vol": toAnySlice(vols), "faces": faces}
		vIns, err := buildLayTestInputs(vjpPlan, []any{meshArg, toAnySlice(phi), diff, 1.0})
		if err != nil {
			t.Fatalf("buildLayTestInputs(amrFluxDiv.vjp): %v", err)
		}
		vmG, err := EvalLayKernel(vjpPlan, vIns)
		if err != nil {
			t.Fatalf("VM amrFluxDiv.vjp: %v", err)
		}

		// Central FD check on every phi[i] (proving active gather AD via scatterAdd!) and diff:
		eps := 1e-6
		dPhi := vmG.Fields[1].Elems
		for i := range phi {
			p, m := append([]float64(nil), phi...), append([]float64(nil), phi...)
			p[i] += eps
			m[i] -= eps
			iP, _ := buildLayTestInputs(pPlan, []any{meshArg, toAnySlice(p), diff})
			iM, _ := buildLayTestInputs(pPlan, []any{meshArg, toAnySlice(m), diff})
			oP, _ := EvalLayKernel(pPlan, iP)
			oM, _ := EvalLayKernel(pPlan, iM)
			fd := (oP.AsF64() - oM.AsF64()) / (2 * eps)
			got := dPhi[i].AsF64()
			if math.Abs(got-fd) > 1e-6*(1+math.Abs(fd)) {
				t.Fatalf("amrFluxDiv dPhi[%d]=%.10g, FD=%.10g", i, got, fd)
			}
		}
		// Cross-backend parity (C99, c-emu, Metal):
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vjpPlan, [][]Value{vIns}, tgt)
			if err != nil {
				t.Fatalf("%v amrFluxDiv.vjp: %v", tgt, err)
			}
			if res[0].Fault != FaultNone {
				t.Fatalf("%v amrFluxDiv.vjp fault %v", tgt, res[0].Fault)
			}
			for i := range phi {
				got := res[0].Val.Fields[1].Elems[i].AsF64()
				want := dPhi[i].AsF64()
				if math.Abs(got-want) > 1e-10*(1+math.Abs(want)) {
					t.Fatalf("%v amrFluxDiv dPhi[%d]=%.15g, VM=%.15g", tgt, i, got, want)
				}
			}
		}
	}

	// 2. Guarded gather with OOB indices (-1, N) and N == 0: MUST raise 0 faults in primal AND VJP!
	{
		vjpPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "guardedGather.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(guardedGather.vjp): %v", err)
		}
		xs := []float64{1.2, -0.5, 0.8}
		idxs := []any{-1, 0, 3, 2, 0, -5}
		vIns, err := buildLayTestInputs(vjpPlan, []any{toAnySlice(xs), idxs, 1.0})
		if err != nil {
			t.Fatalf("buildLayTestInputs(guardedGather): %v", err)
		}
		vmVal, _, vmFlt, err := evalLayVMWithFault(vjpPlan, vIns)
		if err != nil {
			t.Fatalf("VM guardedGather.vjp: %v", err)
		}
		if vmFlt != FaultNone {
			t.Fatalf("VM guardedGather.vjp raised spurious fault %v", vmFlt)
		}
		// Exact analytic: d/dx0 = 2*(2*1.2 + 0.5) = 5.8, d/dx1 = 0, d/dx2 = 2*0.8 + 0.5 = 2.1
		want := []float64{5.8, 0.0, 2.1}
		for i, w := range want {
			if math.Abs(vmVal.Fields[0].Elems[i].AsF64()-w) > 1e-12 {
				t.Fatalf("guardedGather dXs[%d]=%.12g, want %.12g", i, vmVal.Fields[0].Elems[i].AsF64(), w)
			}
		}
		emptyIns, _ := buildLayTestInputs(vjpPlan, []any{[]any{}, []any{-1, 0, 2}, 1.0})
		_, _, emptyFlt, err := evalLayVMWithFault(vjpPlan, emptyIns)
		if err != nil || emptyFlt != FaultNone {
			t.Fatalf("VM guardedGather empty N=0 failed: err=%v flt=%v", err, emptyFlt)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vjpPlan, [][]Value{vIns, emptyIns}, tgt)
			if err != nil {
				t.Fatalf("%v guardedGather.vjp: %v", tgt, err)
			}
			if res[0].Fault != FaultNone || res[1].Fault != FaultNone {
				t.Fatalf("%v guardedGather.vjp spurious fault %v / %v", tgt, res[0].Fault, res[1].Fault)
			}
		}
	}

	// 3. Branch gather (`if/else`) + Nonlinear 3D `shift3d` (`Halo.Periodic` + `Halo.Zero`) + Mixed-precision `Solver.pcg`:
	{
		// Branch gather:
		brPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "branchGather.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(branchGather.vjp): %v", err)
		}
		brIns, _ := buildLayTestInputs(brPlan, []any{toAnySlice([]float64{0.5, -0.3, 0.9}), []any{0, 2}, []any{1, 1}, true, 1.0})
		vmBr, err := EvalLayKernel(brPlan, brIns)
		if err != nil {
			t.Fatalf("VM branchGather.vjp: %v", err)
		}
		// useA=true: 0.5*(2*x)^2 = 2*x^2 -> d/dx = 4*x => [2.0, 0.0, 3.6]
		if math.Abs(vmBr.Fields[0].Elems[0].AsF64()-2.0) > 1e-12 || math.Abs(vmBr.Fields[0].Elems[2].AsF64()-3.6) > 1e-12 {
			t.Fatalf("branchGather unexpected grad: %s", vmBr.String())
		}

		// Nonlinear 3D shift3d (2x2x2 = 8 cells):
		stP, err := LowerLayKernel(c, findKernelBySel(t, c, "nonlinearStencil3D"))
		if err != nil {
			t.Fatalf("LowerLayKernel(nonlinearStencil3D): %v", err)
		}
		stV, err := LowerLayKernel(c, findKernelBySel(t, c, "nonlinearStencil3D.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(nonlinearStencil3D.vjp): %v", err)
		}
		uVals := []float64{0.2, -0.4, 0.7, 0.1, -0.3, 0.5, -0.6, 0.8}
		alpha := 0.25
		vIns, _ := buildLayTestInputs(stV, []any{toAnySlice(uVals), 2, 2, 2, alpha, 1.0})
		vmG, err := EvalLayKernel(stV, vIns)
		if err != nil {
			t.Fatalf("VM nonlinearStencil3D.vjp: %v", err)
		}
		eps := 1e-6
		for i := range uVals {
			p, m := append([]float64(nil), uVals...), append([]float64(nil), uVals...)
			p[i] += eps
			m[i] -= eps
			iP, _ := buildLayTestInputs(stP, []any{toAnySlice(p), 2, 2, 2, alpha})
			iM, _ := buildLayTestInputs(stP, []any{toAnySlice(m), 2, 2, 2, alpha})
			oP, _ := EvalLayKernel(stP, iP)
			oM, _ := EvalLayKernel(stP, iM)
			fd := (oP.AsF64() - oM.AsF64()) / (2 * eps)
			got := vmG.Fields[0].Elems[i].AsF64()
			if math.Abs(got-fd) > 1e-6*(1+math.Abs(fd)) {
				t.Fatalf("nonlinearStencil3D dU[%d]=%.10g, FD=%.10g", i, got, fd)
			}
		}

		// Mixed-precision defect-correction PCG (F64 outer + F32 preconditioner):
		mpP, err := LowerLayKernel(c, findKernelBySel(t, c, "mixedPrecDefectPCG"))
		if err != nil {
			t.Fatalf("LowerLayKernel(mixedPrecDefectPCG): %v", err)
		}
		mpV, err := LowerLayKernel(c, findKernelBySel(t, c, "mixedPrecDefectPCG.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(mixedPrecDefectPCG.vjp): %v", err)
		}
		diag := []float64{4.2, 3.8, 4.5, 4.1, 3.9, 4.4}
		rhs := []float64{0.6, -0.4, 0.9, -0.2, 0.5, -0.7}
		coup := 0.35
		mpIns, _ := buildLayTestInputs(mpV, []any{toAnySlice(diag), toAnySlice(rhs), coup, 1.0})
		vmMP, err := EvalLayKernel(mpV, mpIns)
		if err != nil {
			t.Fatalf("VM mixedPrecDefectPCG.vjp: %v", err)
		}
		iP, _ := buildLayTestInputs(mpP, []any{toAnySlice(diag), toAnySlice(rhs), coup + eps})
		iM, _ := buildLayTestInputs(mpP, []any{toAnySlice(diag), toAnySlice(rhs), coup - eps})
		oP, _ := EvalLayKernel(mpP, iP)
		oM, _ := EvalLayKernel(mpP, iM)
		fdCoup := (oP.AsF64() - oM.AsF64()) / (2 * eps)
		gotCoup := vmMP.Fields[2].AsF64()
		if math.Abs(gotCoup-fdCoup) > 1e-6*(1+math.Abs(fdCoup)) {
			t.Fatalf("mixedPrecDefectPCG dCoup=%.10g, FD=%.10g", gotCoup, fdCoup)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(mpV, [][]Value{mpIns}, tgt)
			if err != nil {
				t.Fatalf("%v mixedPrecDefectPCG.vjp: %v", tgt, err)
			}
			if res[0].Fault != FaultNone {
				t.Fatalf("%v mixedPrecDefectPCG.vjp fault %v", tgt, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[2].AsF64()-gotCoup) > 1e-8 {
				t.Fatalf("%v mixedPrecDefectPCG dCoup=%.15g, VM=%.15g", tgt, res[0].Val.Fields[2].AsF64(), gotCoup)
			}
		}
	}
}

// TestPhase3EvolveRevolveAndMemory verifies `Solver.evolve` primal and offline Revolve `@grad`:
//   - Scalar/struct state, single `Buf[F64, N]` state with active outer host & buffer params,
//     and multi-buffer container `VOFState[N](u: Buf[F32, N], p: Buf[F64, N])`
//   - Aliased state-slot swap `{ s => (s._2, s._1) }`
//   - `steps == 0`, `steps == 1`, `steps < checkpoints`, `steps == checkpoints`, `steps >> checkpoints`
//   - Central FD gradient parity (G4) across VM, C99, c-emu, and Metal
//   - Immutable multi-call `Tape` reuse (`fwd` once + two `bwd` calls with distinct seeds)
//   - Constant O(checkpoints) `PeakBufferBytes` independent of `steps` (8 vs 40 steps)
//   - Paste-safe `lam grad` round-trip (`Solver.evolveCheckpointed` + `Solver.evolveBwd`)
//   - Negative `steps < 0` -> `FAULT_OOB` parity across all backends (G6)
func TestPhase3EvolveRevolveAndMemory(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package phase3.evolve

case class VOFState[N](u: Buf[F32, N], p: Buf[F64, N])

@grad
def diffuseEvolveCore[N](u0: Buf[F64, N], forcing: Buf[F64, N], dt: F64, steps: I32): F64 = {
  val dims = (N, 1, 1)
  val uFinal = Solver.evolve(u0, steps, 4) { u =>
    val uL = u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
    val uR = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
    u.zip(forcing).zip(uL.zip(uR)).map { (uf, lr) =>
      val (c, f) = uf
      val lap = lr._1 + lr._2 - 2.0 * c
      c + dt * (0.25 * lap + f - 0.1 * c * c)
    }.toBuf
  }
  uFinal.map { x => x * x * 0.5 + 0.3 * x }.sum
}

@grad
kernel def diffuseEvolve[N](u0: Buf[F64, N], forcing: Buf[F64, N], dt: F64, steps: I32): F64 = {
  diffuseEvolveCore(u0, forcing, dt, steps)
}

kernel def reuseEvolveTape[N](u0: Buf[F64, N], forcing: Buf[F64, N], dt: F64, steps: I32): (F64, F64) = {
  val (out, tape) = diffuseEvolveCore.fwd(u0, forcing, dt, steps)
  val g1 = diffuseEvolveCore.bwd(tape, 1.0)
  val g2 = diffuseEvolveCore.bwd(tape, 2.5)
  (out, g2.dt - 2.5 * g1.dt)
}

@grad
kernel def vofContainerEvolve[N](s0: VOFState[N], dt: F64, steps: I32): F64 = {
  val dims = (N, 1, 1)
  val sf = Solver.evolve(s0, steps, 3) { st =>
    val uL = st.u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
    val pR = st.p.shift3d(dims, (1, 0, 0), Halo.Periodic)
    val uNext = st.u.zip(uL).zip(st.p).map { (ul, pi) =>
      ul._1 + dt.toF32 * (0.15 * (ul._2 - ul._1) - 0.05 * pi.toF32)
    }.toBuf
    val pNext = st.p.zip(pR).zip(st.u).map { (pr, ui) =>
      pr._1 + dt * (0.1 * (pr._2 - pr._1) + 0.2 * ui.toF64)
    }.toBuf
    VOFState(uNext, pNext)
  }
  sf.p.zip(sf.u).map { (pi, ui) => pi * pi * 0.5 + ui.toF64 * pi }.sum
}

@grad
kernel def swapEvolve[N](a0: Buf[F64, N], b0: Buf[F64, N], k: F64, steps: I32): F64 = {
  val (af, bf) = Solver.evolve((a0, b0), steps, 2) { st =>
    val (a, b) = st
    val bNew = a.map { x => x * k }
    (b, bNew)
  }
  af.zip(bf).map { (a, b) => a * 0.7 + b * b * 0.5 }.sum
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "evolve_test", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	// Verify `lam grad` prints clean `@synthesized` Revolve AD (`Solver.evolveCheckpointed` + `Solver.evolveBwd`):
	gradDump, err := FormatScalaSynthesizedGrad(c, "diffuseEvolve")
	if err != nil {
		t.Fatalf("FormatScalaSynthesizedGrad(diffuseEvolve): %v", err)
	}
	if !strings.Contains(gradDump, "Solver.evolveCheckpointed") || !strings.Contains(gradDump, "Solver.evolveBwd") {
		t.Fatalf("expected Revolve ops in diffuseEvolve grad dump:\n%s", gradDump)
	}

	// Verify paste-safe parsing & Pass-1 typechecking of `Solver.evolveCheckpointed` + `Solver.evolveBwd`:
	{
		rtSrc := `
package phase3.evolve_pasted

kernel def evolveRoundTrip[N](u0: Buf[F64, N], dt: F64, steps: I32): (Buf[F64, N], Buf[F64, N]) = {
  val (uF, anc) = Solver.evolveCheckpointed(u0, steps, 3) { u =>
    u.map { x => x + dt * x }
  }
  val dOut = uF.map { _ => 1.0 }
  val (dU0, dDt) = Solver.evolveBwd(anc, dOut, steps, 3)(
    stepFwd = { u => u.map { x => x + dt * x } },
    stepBwd = { (u, dNext) =>
      val dU = dNext.map { dn => dn * (1.0 + dt) }
      val dD = u.zip(dNext).map { (ui, dn) => ui * dn }.sum
      (dU, dD)
    },
  )
  (uF, dU0.map { g => g + dDt * 0.0 })
}
`
		rtPath := writeScalaPackageFiles(t, tmpDir, "evolve_pasted", "", rtSrc)
		cRT, err := ast.LoadCorpusFile(rtPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(evolveRoundTrip): %v", err)
		}
		rtPlan, err := LowerLayKernel(cRT, findKernelBySel(t, cRT, "evolveRoundTrip"))
		if err != nil {
			t.Fatalf("LowerLayKernel(evolveRoundTrip): %v", err)
		}
		rtIns, _ := buildLayTestInputs(rtPlan, []any{toAnySlice([]float64{1.0, 2.0, 3.0}), 0.1, 5})
		rtOut, err := EvalLayKernel(rtPlan, rtIns)
		if err != nil {
			t.Fatalf("VM evolveRoundTrip: %v", err)
		}
		wantGrad := math.Pow(1.1, 5)
		if math.Abs(rtOut.Right.Elems[0].AsF64()-wantGrad) > 1e-12 {
			t.Fatalf("evolveRoundTrip dU0[0]=%.12g, want %.12g", rtOut.Right.Elems[0].AsF64(), wantGrad)
		}
	}

	// 1. `diffuseEvolve` across steps = 0, 1, 3 (< C), 4 (== C), 15 (>> C) + central FD (G4) + all backends:
	{
		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "diffuseEvolve"))
		if err != nil {
			t.Fatalf("LowerLayKernel(diffuseEvolve): %v", err)
		}
		vjpPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "diffuseEvolve.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(diffuseEvolve.vjp): %v", err)
		}
		u0 := []float64{0.4, -0.2, 0.7, 0.1, -0.5, 0.3}
		forcing := []float64{0.1, -0.15, 0.05, 0.2, -0.1, 0.08}
		dt := 0.08
		eps := 1e-6

		for _, steps := range []int{0, 1, 3, 4, 15} {
			vIns, _ := buildLayTestInputs(vjpPlan, []any{toAnySlice(u0), toAnySlice(forcing), dt, steps, 1.0})
			vmG, _, vmFlt, err := evalLayVMWithFault(vjpPlan, vIns)
			if err != nil || vmFlt != FaultNone {
				t.Fatalf("VM diffuseEvolve.vjp(steps=%d): err=%v flt=%v", steps, err, vmFlt)
			}
			// Check dU0[0], dForcing[1], and dDt against central FD:
			evalP := func(u, f []float64, d float64) float64 {
				ins, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u), toAnySlice(f), d, steps})
				out, err := EvalLayKernel(pPlan, ins)
				if err != nil {
					t.Fatalf("evalP: %v", err)
				}
				return out.AsF64()
			}
			uP, uM := append([]float64(nil), u0...), append([]float64(nil), u0...)
			uP[0] += eps
			uM[0] -= eps
			fdU0 := (evalP(uP, forcing, dt) - evalP(uM, forcing, dt)) / (2 * eps)
			if math.Abs(vmG.Fields[0].Elems[0].AsF64()-fdU0) > 1e-6*(1+math.Abs(fdU0)) {
				t.Fatalf("steps=%d dU0[0]=%.10g, FD=%.10g", steps, vmG.Fields[0].Elems[0].AsF64(), fdU0)
			}
			fP, fM := append([]float64(nil), forcing...), append([]float64(nil), forcing...)
			fP[1] += eps
			fM[1] -= eps
			fdF1 := (evalP(u0, fP, dt) - evalP(u0, fM, dt)) / (2 * eps)
			if math.Abs(vmG.Fields[1].Elems[1].AsF64()-fdF1) > 1e-6*(1+math.Abs(fdF1)) {
				t.Fatalf("steps=%d dForcing[1]=%.10g, FD=%.10g", steps, vmG.Fields[1].Elems[1].AsF64(), fdF1)
			}
			fdDt := (evalP(u0, forcing, dt+eps) - evalP(u0, forcing, dt-eps)) / (2 * eps)
			if math.Abs(vmG.Fields[2].AsF64()-fdDt) > 1e-6*(1+math.Abs(fdDt)) {
				t.Fatalf("steps=%d dDt=%.10g, FD=%.10g", steps, vmG.Fields[2].AsF64(), fdDt)
			}

			if steps == 0 || steps == 15 {
				for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
					if tgt == TargetMetal && !HasMetalGPU() {
						continue
					}
					res, err := RunLayCompiledTarget(vjpPlan, [][]Value{vIns}, tgt)
					if err != nil {
						t.Fatalf("%v diffuseEvolve.vjp(steps=%d): %v", tgt, steps, err)
					}
					if res[0].Fault != FaultNone {
						t.Fatalf("%v diffuseEvolve.vjp(steps=%d) fault %v", tgt, steps, res[0].Fault)
					}
					if math.Abs(res[0].Val.Fields[2].AsF64()-vmG.Fields[2].AsF64()) > 1e-9 {
						t.Fatalf("%v steps=%d dDt=%.15g, VM=%.15g", tgt, steps, res[0].Val.Fields[2].AsF64(), vmG.Fields[2].AsF64())
					}
				}
			}
		}

		// Constant O(checkpoints) PeakBufferBytes between 8 steps and 40 steps (both primal and VJP):
		p8, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u0), toAnySlice(forcing), dt, 8})
		p40, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u0), toAnySlice(forcing), dt, 40})
		_, stP8, _, _ := evalLayVMWithFault(pPlan, p8)
		_, stP40, _, _ := evalLayVMWithFault(pPlan, p40)
		if stP40.PeakBufferBytes != stP8.PeakBufferBytes {
			t.Fatalf("primal evolve PeakBufferBytes grew with steps: 8->%d, 40->%d", stP8.PeakBufferBytes, stP40.PeakBufferBytes)
		}
		v8, _ := buildLayTestInputs(vjpPlan, []any{toAnySlice(u0), toAnySlice(forcing), dt, 8, 1.0})
		v40, _ := buildLayTestInputs(vjpPlan, []any{toAnySlice(u0), toAnySlice(forcing), dt, 40, 1.0})
		_, stV8, _, _ := evalLayVMWithFault(vjpPlan, v8)
		_, stV40, _, _ := evalLayVMWithFault(vjpPlan, v40)
		if stV40.PeakBufferBytes != stV8.PeakBufferBytes {
			t.Fatalf("Revolve VJP PeakBufferBytes grew with steps: 8->%d, 40->%d", stV8.PeakBufferBytes, stV40.PeakBufferBytes)
		}

		// Immutable multi-call Tape reuse (`fwd` once + two `bwd` calls):
		reusePlan, err := LowerLayKernel(c, findKernelBySel(t, c, "reuseEvolveTape"))
		if err != nil {
			t.Fatalf("LowerLayKernel(reuseEvolveTape): %v", err)
		}
		reuseIns, _ := buildLayTestInputs(reusePlan, []any{toAnySlice(u0), toAnySlice(forcing), dt, 13})
		vmReuse, err := EvalLayKernel(reusePlan, reuseIns)
		if err != nil {
			t.Fatalf("VM reuseEvolveTape: %v", err)
		}
		if math.Abs(vmReuse.Right.AsF64()) > 1e-12 {
			t.Fatalf("reuseEvolveTape Tape mutated across bwd calls: diff=%.15g", vmReuse.Right.AsF64())
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(reusePlan, [][]Value{reuseIns}, tgt)
			if err != nil {
				t.Fatalf("%v reuseEvolveTape: %v", tgt, err)
			}
			if res[0].Fault != FaultNone || math.Abs(res[0].Val.Right.AsF64()) > 1e-11 {
				t.Fatalf("%v reuseEvolveTape failed: flt=%v diff=%.15g", tgt, res[0].Fault, res[0].Val.Right.AsF64())
			}
		}

		// Negative steps -> FAULT_OOB parity (G6):
		negIns, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u0), toAnySlice(forcing), dt, -3})
		_, _, vmNegFlt, _ := evalLayVMWithFault(pPlan, negIns)
		if vmNegFlt&FaultOOB == 0 {
			t.Fatalf("VM negative steps expected FaultOOB, got %v", vmNegFlt)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(pPlan, [][]Value{negIns}, tgt)
			if err != nil || res[0].Fault&FaultOOB == 0 {
				t.Fatalf("%v negative steps expected FaultOOB, got err=%v flt=%v", tgt, err, res[0].Fault)
			}
		}
	}

	// 2. Multi-buffer container `VOFState[N]` (mixed F32 + F64 buffers) Revolve AD + FD check:
	{
		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "vofContainerEvolve"))
		if err != nil {
			t.Fatalf("LowerLayKernel(vofContainerEvolve): %v", err)
		}
		vjpPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "vofContainerEvolve.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(vofContainerEvolve.vjp): %v", err)
		}
		u0 := []float64{0.3, -0.5, 0.2, 0.6}
		p0 := []float64{1.0, 0.4, -0.3, 0.8}
		dt := 0.05
		steps := 11
		s0Arg := map[string]any{"u": toAnySlice(u0), "p": toAnySlice(p0)}
		vIns, _ := buildLayTestInputs(vjpPlan, []any{s0Arg, dt, steps, 1.0})
		vmG, err := EvalLayKernel(vjpPlan, vIns)
		if err != nil {
			t.Fatalf("VM vofContainerEvolve.vjp: %v", err)
		}
		eps := 1e-6
		iP, _ := buildLayTestInputs(pPlan, []any{s0Arg, dt + eps, steps})
		iM, _ := buildLayTestInputs(pPlan, []any{s0Arg, dt - eps, steps})
		oP, _ := EvalLayKernel(pPlan, iP)
		oM, _ := EvalLayKernel(pPlan, iM)
		fdDt := (oP.AsF64() - oM.AsF64()) / (2 * eps)
		gotDt := vmG.Fields[1].AsF64()
		if math.Abs(gotDt-fdDt) > 1e-6*(1+math.Abs(fdDt)) {
			t.Fatalf("vofContainerEvolve dDt=%.10g, FD=%.10g", gotDt, fdDt)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vjpPlan, [][]Value{vIns}, tgt)
			if err != nil {
				t.Fatalf("%v vofContainerEvolve.vjp: %v", tgt, err)
			}
			if res[0].Fault != FaultNone {
				t.Fatalf("%v vofContainerEvolve.vjp fault %v", tgt, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[1].AsF64()-gotDt) > 1e-4 {
				t.Fatalf("%v vofContainerEvolve dDt=%.10g, VM=%.10g", tgt, res[0].Val.Fields[1].AsF64(), gotDt)
			}
		}
	}

	// 3. Aliased state-slot swap `{ (a, b) => (b, a * k) }` primal + Revolve AD across all backends:
	{
		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "swapEvolve"))
		if err != nil {
			t.Fatalf("LowerLayKernel(swapEvolve): %v", err)
		}
		vjpPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "swapEvolve.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(swapEvolve.vjp): %v", err)
		}
		a0 := []float64{1.0, -0.5, 0.8}
		b0 := []float64{0.4, 1.2, -0.3}
		k := 1.15
		steps := 7
		vIns, _ := buildLayTestInputs(vjpPlan, []any{toAnySlice(a0), toAnySlice(b0), k, steps, 1.0})
		vmG, err := EvalLayKernel(vjpPlan, vIns)
		if err != nil {
			t.Fatalf("VM swapEvolve.vjp: %v", err)
		}
		eps := 1e-6
		iP, _ := buildLayTestInputs(pPlan, []any{toAnySlice(a0), toAnySlice(b0), k + eps, steps})
		iM, _ := buildLayTestInputs(pPlan, []any{toAnySlice(a0), toAnySlice(b0), k - eps, steps})
		oP, _ := EvalLayKernel(pPlan, iP)
		oM, _ := EvalLayKernel(pPlan, iM)
		fdK := (oP.AsF64() - oM.AsF64()) / (2 * eps)
		gotK := vmG.Fields[2].AsF64()
		if math.Abs(gotK-fdK) > 1e-6*(1+math.Abs(fdK)) {
			t.Fatalf("swapEvolve dK=%.10g, FD=%.10g", gotK, fdK)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vjpPlan, [][]Value{vIns}, tgt)
			if err != nil || res[0].Fault != FaultNone {
				t.Fatalf("%v swapEvolve.vjp err=%v flt=%v", tgt, err, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[2].AsF64()-gotK) > 1e-10 {
				t.Fatalf("%v swapEvolve dK=%.15g, VM=%.15g", tgt, res[0].Val.Fields[2].AsF64(), gotK)
			}
		}
	}
}

// TestPhase3SwiftCodegenLiveGPU compiles and runs live Swift 6 + Apple Silicon Metal GPU binaries
// for `scatterAdd`, active `buf(i)` gather AD, `if`-arm predicate-guarded `scatterAdd`/`evolve`,
// and Revolve checkpointed `Solver.evolve` (including multi-call `Tape` reuse and `VOFState[N]`).
func TestPhase3SwiftCodegenLiveGPU(t *testing.T) {
	if !HasSwiftCompiler() {
		t.Skip("swiftc not available on this host")
	}
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package phase3.swift_live

case class FacePair(left: I32, right: I32, area: F64)
case class AMRMesh[C, F](vol: Buf[F64, C], faces: Buf[FacePair, F])
case class VOFState[N](u: Buf[F32, N], p: Buf[F64, N])

@grad
kernel def amrFluxDiv[C, F](mesh: AMRMesh[C, F], phi: Buf[F64, C], diff: F64): F64 = {
  val zeros = phi.map { _ => 0.0 }
  val div = zeros.scatterAdd(mesh.faces) { f =>
    val fl = diff * f.area * (phi(f.right) - phi(f.left))
    Arr((f.left, fl), (f.right, -fl))
  }
  div.zip(mesh.vol).map { (d, v) => (d / v) * (d / v) * 0.5 }.sum
}

kernel def guardedIfScatter[N, M](dest: Buf[F64, N], idx: Buf[I32, M], vals: Buf[F64, M], runIt: Bool): Buf[F64, N] = {
  if (runIt) {
    dest.scatterAdd(idx.zip(vals)) { iv => (iv._1, iv._2) }
  } else {
    dest
  }
}

@grad
kernel def diffuseEvolve[N](u0: Buf[F64, N], forcing: Buf[F64, N], dt: F64, steps: I32): F64 = {
  val dims = (N, 1, 1)
  val uFinal = Solver.evolve(u0, steps, 4) { u =>
    val uL = u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
    val uR = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
    u.zip(forcing).zip(uL.zip(uR)).map { (uf, lr) =>
      val (c, f) = uf
      val lap = lr._1 + lr._2 - 2.0 * c
      c + dt * (0.25 * lap + f - 0.1 * c * c)
    }.toBuf
  }
  uFinal.map { x => x * x * 0.5 + 0.3 * x }.sum
}

@grad
kernel def vofEvolve[N](s0: VOFState[N], dt: F64, steps: I32): F64 = {
  val dims = (N, 1, 1)
  val sf = Solver.evolve(s0, steps, 3) { st =>
    val uL = st.u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
    val pR = st.p.shift3d(dims, (1, 0, 0), Halo.Periodic)
    val uNext = st.u.zip(uL).zip(st.p).map { (ul, pi) =>
      ul._1 + dt.toF32 * (0.15 * (ul._2 - ul._1) - 0.05 * pi.toF32)
    }.toBuf
    val pNext = st.p.zip(pR).zip(st.u).map { (pr, ui) =>
      pr._1 + dt * (0.1 * (pr._2 - pr._1) + 0.2 * ui.toF64)
    }.toBuf
    VOFState(uNext, pNext)
  }
  sf.p.zip(sf.u).map { (pi, ui) => pi * pi * 0.5 + ui.toF64 * pi }.sum
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "swift_p3", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	// Compute VM ground-truth references:
	amrVJP, _ := LowerLayKernel(c, findKernelBySel(t, c, "amrFluxDiv.vjp"))
	amrMesh := map[string]any{
		"vol": toAnySlice([]float64{1.2, 0.8, 1.5, 1.0}),
		"faces": []any{
			map[string]any{"left": 0, "right": 1, "area": 0.5},
			map[string]any{"left": 1, "right": 2, "area": 0.7},
			map[string]any{"left": 2, "right": 3, "area": 0.6},
			map[string]any{"left": 3, "right": 0, "area": 0.4},
		},
	}
	amrIns, _ := buildLayTestInputs(amrVJP, []any{amrMesh, toAnySlice([]float64{1.1, -0.4, 0.7, 0.2}), 0.85, 1.0})
	amrRef, err := EvalLayKernel(amrVJP, amrIns)
	if err != nil {
		t.Fatalf("VM amrFluxDiv.vjp: %v", err)
	}

	evVJP, _ := LowerLayKernel(c, findKernelBySel(t, c, "diffuseEvolve.vjp"))
	u0 := []float64{0.4, -0.2, 0.7, 0.1, -0.5, 0.3}
	forcing := []float64{0.1, -0.15, 0.05, 0.2, -0.1, 0.08}
	evIns, _ := buildLayTestInputs(evVJP, []any{toAnySlice(u0), toAnySlice(forcing), 0.08, 15, 1.0})
	evRef, err := EvalLayKernel(evVJP, evIns)
	if err != nil {
		t.Fatalf("VM diffuseEvolve.vjp: %v", err)
	}

	vofVJP, _ := LowerLayKernel(c, findKernelBySel(t, c, "vofEvolve.vjp"))
	vofS0 := map[string]any{"u": toAnySlice([]float64{0.3, -0.5, 0.2, 0.6}), "p": toAnySlice([]float64{1.0, 0.4, -0.3, 0.8})}
	vofIns, _ := buildLayTestInputs(vofVJP, []any{vofS0, 0.05, 11, 1.0})
	vofRef, err := EvalLayKernel(vofVJP, vofIns)
	if err != nil {
		t.Fatalf("VM vofEvolve.vjp: %v", err)
	}

	if !HasSwiftCompiler() {
		t.Skip("swiftc not available")
	}
	outDir := filepath.Join(tmpDir, "swift_out")
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	swMod, err := WriteSwiftModule(c, CompileSwiftOptions{
		ModuleStructName: "Phase3LiveKernels",
	}, outDir)
	if err != nil {
		t.Fatalf("WriteSwiftModule: %v", err)
	}

	driverSrc := fmt.Sprintf(`import Foundation
import Metal

func checkClose(_ name: String, _ got: Double, _ want: Double, _ tol: Double) {
    if !got.isFinite || abs(got - want) > tol * (1.0 + abs(want)) {
        fputs("MISMATCH \(name): got=\(got) want=\(want) tol=\(tol)\n", stderr)
        exit(1)
    }
}

@main
struct Phase3Main {
    static func main() {
        guard let device = MTLCreateSystemDefaultDevice() else {
            print("NO_METAL_DEVICE")
            exit(0)
        }

        do {
            let k = try Phase3LiveKernels(device: device)

            // 1. AMRMesh scatterAdd + active gather AD:
            let mesh = AMRMesh(
                vol: [1.2, 0.8, 1.5, 1.0],
                faces: [
                    FacePair(left: 0, right: 1, area: 0.5),
                    FacePair(left: 1, right: 2, area: 0.7),
                    FacePair(left: 2, right: 3, area: 0.6),
                    FacePair(left: 3, right: 0, area: 0.4),
                ]
            )
            let amrG = try k.amrFluxDiv.vjp(mesh: mesh, phi: [1.1, -0.4, 0.7, 0.2], diff: 0.85, dOut: 1.0)
            checkClose("amr.dPhi[0]", amrG.phi[0], %.15g, 1e-9)
            checkClose("amr.dPhi[2]", amrG.phi[2], %.15g, 1e-9)
            checkClose("amr.dDiff", amrG.diff, %.15g, 1e-9)

            // 2. Untaken if-arm scatterAdd with OOB index must NOT raise a fault:
            let safeOut = try k.guardedIfScatter(dest: [1.0, 2.0], idx: [-99], vals: [5.0], runIt: false)
            checkClose("guardedIf.out[0]", safeOut[0], 1.0, 1e-12)
            var caughtOOB = false
            do {
                _ = try k.guardedIfScatter(dest: [1.0, 2.0], idx: [-99], vals: [5.0], runIt: true)
            } catch let f as LaminateFault where f.contains(.oob) {
                caughtOOB = true
            }
            if !caughtOOB {
                fputs("Expected LaminateFault.oob on taken OOB scatterAdd\n", stderr)
                exit(1)
            }

            // 3. Revolve Solver.evolve fwd + TWO bwd calls on same immutable Tape + vjp:
            let u0: [Double] = [0.4, -0.2, 0.7, 0.1, -0.5, 0.3]
            let forcing: [Double] = [0.1, -0.15, 0.05, 0.2, -0.1, 0.08]
            let (_, tape) = try k.diffuseEvolve.fwd(u0: u0, forcing: forcing, dt: 0.08, steps: 15)
            let g1 = try k.diffuseEvolve.bwd(tape, dOut: 1.0)
            let g2 = try k.diffuseEvolve.bwd(tape, dOut: 2.5)
            checkClose("ev.dU0[0]", g1.u0[0], %.15g, 1e-9)
            checkClose("ev.dForcing[1]", g1.forcing[1], %.15g, 1e-9)
            checkClose("ev.dDt", g1.dt, %.15g, 1e-9)
            checkClose("ev.tapeReuse", g2.dt, 2.5 * g1.dt, 1e-11)

            // 4. Negative steps -> LaminateFault.oob:
            var caughtNeg = false
            do {
                _ = try k.diffuseEvolve(u0: u0, forcing: forcing, dt: 0.08, steps: -1)
            } catch let f as LaminateFault where f.contains(.oob) {
                caughtNeg = true
            }
            if !caughtNeg {
                fputs("Expected LaminateFault.oob on negative evolve steps\n", stderr)
                exit(1)
            }

            // 5. Multi-buffer container VOFState[N] Revolve AD:
            let vofS0 = VOFState(u: [0.3, -0.5, 0.2, 0.6], p: [1.0, 0.4, -0.3, 0.8])
            let vofG = try k.vofEvolve.vjp(s0: vofS0, dt: 0.05, steps: 11, dOut: 1.0)
            checkClose("vof.dDt", vofG.dt, %.15g, 1e-4)

            print("PHASE3_SWIFT_OK")
        } catch {
            fputs("SWIFT_ERROR: \(error)\n", stderr)
            exit(1)
        }
    }
}
`,
		amrRef.Fields[1].Elems[0].AsF64(),
		amrRef.Fields[1].Elems[2].AsF64(),
		amrRef.Fields[2].AsF64(),
		evRef.Fields[0].Elems[0].AsF64(),
		evRef.Fields[1].Elems[1].AsF64(),
		evRef.Fields[2].AsF64(),
		vofRef.Fields[1].AsF64(),
	)

	driverPath := filepath.Join(outDir, "Main.swift")
	if err := os.WriteFile(driverPath, []byte(driverSrc), 0o644); err != nil {
		t.Fatalf("write Main.swift: %v", err)
	}
	binPath := filepath.Join(outDir, "p3_swift_test")
	cmd, err := BuildSwiftCommand(binPath, false, filepath.Join(outDir, swMod.RuntimeFileName), filepath.Join(outDir, swMod.SwiftFileName), driverPath)
	if err != nil {
		t.Fatalf("BuildSwiftCommand: %v", err)
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("swiftc failed: %v\n%s", err, string(out))
	}
	runOut, err := exec.Command(binPath).CombinedOutput()
	if err != nil {
		t.Fatalf("Swift Phase 3 binary failed: %v\n%s", err, string(runOut))
	}
	if !strings.Contains(string(runOut), "PHASE3_SWIFT_OK") && !strings.Contains(string(runOut), "NO_METAL_DEVICE") {
		t.Fatalf("unexpected Swift output: %s", string(runOut))
	}
	t.Logf("Swift 6 + Metal live output: %s", strings.TrimSpace(string(runOut)))
}

// TestPhase3EdgeCasesAndPasteSafety exercises tricky Phase 3 corner cases:
//   - 3-slot mixed (Buf, Buf, Host) Solver.evolve state + paste-safe `lam grad` round-trip
//   - checkpoints == 1 (freeSlots == 0 full-segment replay) checked against central FD
//   - F32 buffer + F32 outer param Solver.evolve across VM, C99, c-emu, Metal
//   - scatterAdd + active gather composed INSIDE a Solver.evolve step + central FD
//   - Untaken if-arm Solver.evolve with negative steps must NOT raise FAULT_OOB
//   - Selection reduction (`.max`) over active gathered buffer via scatterAdd AD
func TestPhase3EdgeCasesAndPasteSafety(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()
	laySrc := `
package phase3.edges

case class Edge2(l: I32, r: I32, w: F64)

@grad
kernel def evolveThreeSlot[N](u0: Buf[F64, N], v0: Buf[F64, N], energy0: F64, dt: F64, steps: I32): F64 = {
  val (uN, vN, eN) = Solver.evolve((u0, v0, energy0), steps, 3) { st =>
    val (u, v, e) = st
    val uNext = u.zip(v).map { (ui, vi) => ui + dt * vi }.toBuf
    val vNext = v.zip(u).map { (vi, ui) => vi - dt * (0.5 * ui + 0.1 * vi) }.toBuf
    val eNext = e + dt * uNext.map { x => x * x }.sum
    (uNext, vNext, eNext)
  }
  eN + 0.25 * uN.zip(vN).map { (a, b) => a * a + b * b }.sum
}

@grad
kernel def evolveOneCheckpoint[N](u0: Buf[F64, N], alpha: F64, steps: I32): F64 = {
  val uN = Solver.evolve(u0, steps, 1) { u =>
    u.map { x => x - alpha * (x + 0.2 * x * x) }
  }
  uN.map { x => 0.5 * x * x + 0.1 * x }.sum
}

@grad
kernel def evolveF32[N](u0: Buf[F32, N], alpha: F32, steps: I32): F32 = {
  val uN = Solver.evolve(u0, steps, 2) { u =>
    u.map { x => x * (1.0 - alpha) + 0.05 * x * x }
  }
  uN.map { x => 0.5 * x * x }.sum
}

@grad
kernel def evolveWithScatter[N, M](u0: Buf[F64, N], edges: Buf[Edge2, M], dt: F64, steps: I32): F64 = {
  val uN = Solver.evolve(u0, steps, 2) { u =>
    u.scatterAdd(edges) { e =>
      val fl = dt * e.w * (u(e.r) - u(e.l))
      Arr((e.l, fl), (e.r, -fl))
    }
  }
  uN.map { x => 0.5 * x * x + 0.2 * x }.sum
}

kernel def guardedIfEvolve[N](u0: Buf[F64, N], steps: I32, runIt: Bool): Buf[F64, N] = {
  if (runIt) {
    Solver.evolve(u0, steps, 2) { u => u.map { x => x + 1.0 } }
  } else {
    u0
  }
}

@grad
kernel def gatherMax[N, M](xs: Buf[F64, N], idxs: Buf[I32, M]): F64 = {
  idxs.fold(-1000.0) { (acc, i) =>
    val v = xs(i) * 2.0 + 0.1
    select(v > acc, v, acc)
  }
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "edges_test", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile: %v", err)
	}

	// 1. 3-slot mixed (Buf, Buf, Host) evolve + central FD + paste-safe `lam grad` round-trip:
	{
		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "evolveThreeSlot"))
		if err != nil {
			t.Fatalf("LowerLayKernel(evolveThreeSlot): %v", err)
		}
		vPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "evolveThreeSlot.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(evolveThreeSlot.vjp): %v", err)
		}
		u0 := []float64{0.4, -0.3, 0.7, 0.1}
		v0 := []float64{-0.2, 0.5, -0.1, 0.3}
		e0, dt, steps := 0.25, 0.1, 9
		vIns, err := buildLayTestInputs(vPlan, []any{toAnySlice(u0), toAnySlice(v0), e0, dt, steps, 1.0})
		if err != nil {
			t.Fatalf("buildLayTestInputs(evolveThreeSlot.vjp): %v", err)
		}
		vmG, err := EvalLayKernel(vPlan, vIns)
		if err != nil {
			t.Fatalf("VM evolveThreeSlot.vjp: %v", err)
		}
		eps := 1e-6
		evalP := func(d float64) float64 {
			ins, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u0), toAnySlice(v0), e0, d, steps})
			o, err := EvalLayKernel(pPlan, ins)
			if err != nil {
				t.Fatalf("evalP: %v", err)
			}
			return o.AsF64()
		}
		fdDt := (evalP(dt+eps) - evalP(dt-eps)) / (2 * eps)
		if math.Abs(vmG.Fields[3].AsF64()-fdDt) > 1e-6*(1+math.Abs(fdDt)) {
			d, _ := FormatScalaSynthesizedGrad(c, "evolveThreeSlot")
			t.Fatalf("evolveThreeSlot dDt=%.10g, FD=%.10g\n---GRAD---\n%s", vmG.Fields[3].AsF64(), fdDt, d)
		}
		if math.Abs(vmG.Fields[2].AsF64()-1.0) > 1e-12 {
			t.Fatalf("evolveThreeSlot dEnergy0=%.12g, want 1.0", vmG.Fields[2].AsF64())
		}

		// Verify `@synthesized` dump prints Solver.evolveCheckpointed + Solver.evolveBwd (and is rejected by ParseScalaLay),
		// AND verify a hand-written 3-slot (Buf, Buf, Host) Solver.evolveCheckpointed + Solver.evolveBwd kernel parses,
		// Pass-1 typechecks, lowers, and matches `evolveThreeSlot.vjp`!
		dump, err := FormatScalaSynthesizedGrad(c, "evolveThreeSlot")
		if err != nil {
			t.Fatalf("FormatScalaSynthesizedGrad(evolveThreeSlot): %v", err)
		}
		if !strings.Contains(dump, "Solver.evolveCheckpointed") || !strings.Contains(dump, "Solver.evolveBwd") {
			t.Fatalf("expected Solver.evolveCheckpointed/evolveBwd in dump:\n%s", dump)
		}
		if _, err := ast.ParseScalaLay(dump); err == nil || !strings.Contains(err.Error(), "@synthesized") {
			t.Fatalf("expected ParseScalaLay to reject @synthesized dump, got %v", err)
		}
		pastedSrc := `
package phase3.edges_pasted

kernel def evolveThreeRoundTrip[N](u0: Buf[F64, N], v0: Buf[F64, N], energy0: F64, dt: F64, steps: I32): (F64, F64) = {
  val (outS, anc) = Solver.evolveCheckpointed((u0, v0, energy0), steps, 3) { st =>
    val (u, v, e) = st
    val uNext = u.zip(v).map { (ui, vi) => ui + dt * vi }.toBuf
    val vNext = v.zip(u).map { (vi, ui) => vi - dt * (0.5 * ui + 0.1 * vi) }.toBuf
    val eNext = e + dt * uNext.map { x => x * x }.sum
    (uNext, vNext, eNext)
  }
  val (uN, vN, eN) = outS
  val dU = uN.map { x => 0.5 * x }
  val dV = vN.map { x => 0.5 * x }
  val (dS0, dDt) = Solver.evolveBwd(anc, (dU, (dV, 1.0)), steps, 3)(
    { fs =>
      val (u, ve) = fs
      val (v, e) = ve
      val uNext = u.zip(v).map { (ui, vi) => ui + dt * vi }.toBuf
      val vNext = v.zip(u).map { (vi, ui) => vi - dt * (0.5 * ui + 0.1 * vi) }.toBuf
      val eNext = e + dt * uNext.map { x => x * x }.sum
      (uNext, (vNext, eNext))
    },
    { (fs, dNext) =>
      val (u, ve) = fs
      val (v, e) = ve
      val (dUN, dVEN) = dNext
      val (dVN, dEN) = dVEN
      val uNext = u.zip(v).map { (ui, vi) => ui + dt * vi }.toBuf
      val dDtE = dEN * uNext.map { x => x * x }.sum
      val dUNEff = dUN.zip(uNext).map { (du, un) => du + 2.0 * dt * dEN * un }.toBuf
      val dU1 = dUNEff.zip(dVN).map { (du, dv) => du - 0.5 * dt * dv }.toBuf
      val dV1 = dVN.zip(dUNEff).map { (dv, du) => dv * (1.0 - 0.1 * dt) + dt * du }.toBuf
      val dDtU = dUNEff.zip(v).map { (du, vi) => du * vi }.sum
      val dDtV = dVN.zip(u.zip(v)).map { (dv, uv) => -dv * (0.5 * uv._1 + 0.1 * uv._2) }.sum
      ((dU1, (dV1, dEN)), dDtE + dDtU + dDtV)
    }
  )
  (dS0._2._2, dDt)
}
`
		pastedPath := writeScalaPackageFiles(t, tmpDir, "edges_pasted", "", pastedSrc)
		cPasted, err := ast.LoadCorpusFile(pastedPath)
		if err != nil {
			t.Fatalf("3-slot Solver.evolveCheckpointed/evolveBwd round-trip failed LoadCorpusFile: %v", err)
		}
		pastedPlan, err := LowerLayKernel(cPasted, findKernelBySel(t, cPasted, "evolveThreeRoundTrip"))
		if err != nil {
			t.Fatalf("LowerLayKernel(evolveThreeRoundTrip): %v", err)
		}
		pIns, err := buildLayTestInputs(pastedPlan, []any{toAnySlice(u0), toAnySlice(v0), e0, dt, steps})
		if err != nil {
			t.Fatalf("buildLayTestInputs(evolveThreeRoundTrip): %v", err)
		}
		pastedG, err := EvalLayKernel(pastedPlan, pIns)
		if err != nil {
			t.Fatalf("EvalLayKernel(evolveThreeRoundTrip): %v", err)
		}
		if math.Abs(pastedG.Left.AsF64()-1.0) > 1e-12 || math.Abs(pastedG.Right.AsF64()-vmG.Fields[3].AsF64()) > 1e-12 {
			t.Fatalf("pasted 3-slot (dE0=%.15g, dDt=%.15g), orig=(1.0, %.15g)", pastedG.Left.AsF64(), pastedG.Right.AsF64(), vmG.Fields[3].AsF64())
		}
	}

	// 2. checkpoints == 1 (`freeSlots == 0`) central FD check across VM, C99, c-emu, Metal:
	{
		pPlan, _ := LowerLayKernel(c, findKernelBySel(t, c, "evolveOneCheckpoint"))
		vPlan, _ := LowerLayKernel(c, findKernelBySel(t, c, "evolveOneCheckpoint.vjp"))
		u0 := []float64{0.3, -0.4, 0.6}
		alpha := 0.12
		vIns, _ := buildLayTestInputs(vPlan, []any{toAnySlice(u0), alpha, 7, 1.0})
		vmG, err := EvalLayKernel(vPlan, vIns)
		if err != nil {
			t.Fatalf("VM evolveOneCheckpoint.vjp: %v", err)
		}
		eps := 1e-6
		pP, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u0), alpha + eps, 7})
		pM, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u0), alpha - eps, 7})
		oP, _ := EvalLayKernel(pPlan, pP)
		oM, _ := EvalLayKernel(pPlan, pM)
		fd := (oP.AsF64() - oM.AsF64()) / (2 * eps)
		if math.Abs(vmG.Fields[1].AsF64()-fd) > 1e-6*(1+math.Abs(fd)) {
			t.Fatalf("evolveOneCheckpoint dAlpha=%.10g, FD=%.10g", vmG.Fields[1].AsF64(), fd)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vPlan, [][]Value{vIns}, tgt)
			if err != nil || res[0].Fault != FaultNone {
				t.Fatalf("%v evolveOneCheckpoint.vjp: err=%v flt=%v", tgt, err, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[1].AsF64()-vmG.Fields[1].AsF64()) > 1e-9 {
				t.Fatalf("%v evolveOneCheckpoint dAlpha=%.15g, VM=%.15g", tgt, res[0].Val.Fields[1].AsF64(), vmG.Fields[1].AsF64())
			}
		}
	}

	// 3. F32 outer param + F32 state Solver.evolve across VM, C99, c-emu, Metal:
	{
		vPlan, _ := LowerLayKernel(c, findKernelBySel(t, c, "evolveF32.vjp"))
		vIns, err := buildLayTestInputs(vPlan, []any{toAnySlice([]float64{0.5, -0.3, 0.8, 0.2}), 0.08, 6, 1.0})
		if err != nil {
			t.Fatalf("buildLayTestInputs(evolveF32.vjp): %v", err)
		}
		vmG, err := EvalLayKernel(vPlan, vIns)
		if err != nil {
			t.Fatalf("VM evolveF32.vjp: %v", err)
		}
		if vmG.Fields[1].AsF32() == 0 {
			t.Fatalf("VM evolveF32.vjp dAlpha F32 is unexpectedly zero")
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vPlan, [][]Value{vIns}, tgt)
			if err != nil || res[0].Fault != FaultNone {
				t.Fatalf("%v evolveF32.vjp: err=%v flt=%v", tgt, err, res[0].Fault)
			}
			if math.Abs(float64(res[0].Val.Fields[1].AsF32()-vmG.Fields[1].AsF32())) > 1e-4 {
				t.Fatalf("%v evolveF32 dAlpha=%.8g, VM=%.8g", tgt, res[0].Val.Fields[1].AsF32(), vmG.Fields[1].AsF32())
			}
		}
	}

	// 4. scatterAdd + active gather composed inside Solver.evolve step + central FD:
	{
		pPlan, _ := LowerLayKernel(c, findKernelBySel(t, c, "evolveWithScatter"))
		vPlan, _ := LowerLayKernel(c, findKernelBySel(t, c, "evolveWithScatter.vjp"))
		u0 := []float64{1.0, -0.4, 0.6, 0.2}
		edges := []any{
			map[string]any{"l": 0, "r": 1, "w": 0.5},
			map[string]any{"l": 1, "r": 2, "w": 0.7},
			map[string]any{"l": 2, "r": 3, "w": 0.4},
			map[string]any{"l": 3, "r": 0, "w": 0.6},
		}
		dt := 0.1
		vIns, err := buildLayTestInputs(vPlan, []any{toAnySlice(u0), edges, dt, 6, 1.0})
		if err != nil {
			t.Fatalf("buildLayTestInputs(evolveWithScatter.vjp): %v", err)
		}
		vmG, err := EvalLayKernel(vPlan, vIns)
		if err != nil {
			t.Fatalf("VM evolveWithScatter.vjp: %v", err)
		}
		eps := 1e-6
		pP, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u0), edges, dt + eps, 6})
		pM, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u0), edges, dt - eps, 6})
		oP, _ := EvalLayKernel(pPlan, pP)
		oM, _ := EvalLayKernel(pPlan, pM)
		fdDt := (oP.AsF64() - oM.AsF64()) / (2 * eps)
		if math.Abs(vmG.Fields[2].AsF64()-fdDt) > 1e-6*(1+math.Abs(fdDt)) {
			t.Fatalf("evolveWithScatter dDt=%.10g, FD=%.10g", vmG.Fields[2].AsF64(), fdDt)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vPlan, [][]Value{vIns}, tgt)
			if err != nil || res[0].Fault != FaultNone {
				t.Fatalf("%v evolveWithScatter.vjp: err=%v flt=%v", tgt, err, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[2].AsF64()-vmG.Fields[2].AsF64()) > 1e-9 {
				t.Fatalf("%v evolveWithScatter dDt=%.15g, VM=%.15g", tgt, res[0].Val.Fields[2].AsF64(), vmG.Fields[2].AsF64())
			}
		}
	}

	// 5. Untaken if-arm Solver.evolve with negative steps must NOT raise FAULT_OOB:
	{
		gPlan, _ := LowerLayKernel(c, findKernelBySel(t, c, "guardedIfEvolve"))
		safeIns, _ := buildLayTestInputs(gPlan, []any{toAnySlice([]float64{1.0, 2.0}), -5, false})
		badIns, _ := buildLayTestInputs(gPlan, []any{toAnySlice([]float64{1.0, 2.0}), -5, true})
		_, _, sFlt, err := evalLayVMWithFault(gPlan, safeIns)
		if err != nil || sFlt != FaultNone {
			t.Fatalf("VM guardedIfEvolve(false) unexpected fault: err=%v flt=%v", err, sFlt)
		}
		_, _, bFlt, err := evalLayVMWithFault(gPlan, badIns)
		if err != nil || bFlt&FaultOOB == 0 {
			t.Fatalf("VM guardedIfEvolve(true) expected FaultOOB: err=%v flt=%v", err, bFlt)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(gPlan, [][]Value{safeIns, badIns}, tgt)
			if err != nil {
				t.Fatalf("%v guardedIfEvolve: %v", tgt, err)
			}
			if res[0].Fault != FaultNone {
				t.Fatalf("%v guardedIfEvolve(false) spurious fault %v", tgt, res[0].Fault)
			}
			if res[1].Fault&FaultOOB == 0 {
				t.Fatalf("%v guardedIfEvolve(true) expected FaultOOB, got %v", tgt, res[1].Fault)
			}
		}
	}

	// 6. Selection reduction (`.max`) over active gathered buffer via scatterAdd AD:
	{
		vPlan, _ := LowerLayKernel(c, findKernelBySel(t, c, "gatherMax.vjp"))
		xs := []float64{0.3, 1.8, -0.5, 1.2}
		idxs := []any{0, 3, 1, 2, 1}
		vIns, _ := buildLayTestInputs(vPlan, []any{toAnySlice(xs), idxs, 1.0})
		vmG, err := EvalLayKernel(vPlan, vIns)
		if err != nil {
			t.Fatalf("VM gatherMax.vjp: %v", err)
		}
		// Lowest winning index is i=2 (xs[1] = 1.8), so d/dxs[1] = 2.0 and all other d/dxs = 0.0!
		want := []float64{0.0, 2.0, 0.0, 0.0}
		for i, w := range want {
			if math.Abs(vmG.Fields[0].Elems[i].AsF64()-w) > 1e-12 {
				t.Fatalf("gatherMax dXs[%d]=%.12g, want %.12g", i, vmG.Fields[0].Elems[i].AsF64(), w)
			}
		}
	}
}

// TestPhase3PR30ReviewRegressions covers all 8 findings from the PR #30 automated high-effort review:
//   - Finding 1: guarded `if` branch with scatter-captured buffer (both alone and with an active scalar capture)
//   - Finding 2: non-`apply` active use of captured runtime buffer (e.g. `slice`) fails explicitly instead of zero grad
//   - Finding 3: direct `Solver.evolveCheckpointed` / `Solver.evolveBwd` inside `@grad`
//   - Finding 4: nested `Solver.evolve` inside another `Solver.evolve` step and inside `Solver.converge` under `@grad`
//   - Finding 5: `Buf2D[F64, R, C]` state slot inside `Solver.evolve` under `@grad` (with `g(i, j)` + `tabulate2d`)
//   - Finding 6: plain `Solver.evolve` preserves `expected` type hint (`val s: F32 = Solver.evolve(0.0, ...)`)
//   - Finding 7: zero-field state container in `Solver.evolveCheckpointed` errors cleanly without panicking
//   - Finding 8: generated C `evolveBwd` heap-allocates `snapStep` and `scrH` (no stack VLAs/arrays sized by `C`)
func TestPhase3PR30ReviewRegressions(t *testing.T) {
	InitLamPrimitives()
	tmpDir := t.TempDir()

	// Findings 1, 4, 5, 6, 8 in one positive corpus:
	laySrc := `
package phase3.pr30_reg

@grad
kernel def guardedIfGatherOnly[N, M](xs: Buf[F64, N], idxs: Buf[I32, M], conds: Buf[Bool, M], masks: Buf[Bool, M]): F64 = {
  idxs.zip(conds.zip(masks)).map { item =>
    val (i, cm) = item
    val (c, m) = cm
    val y = if (c) { xs(i) * xs(i) } else { 0.0 }
    select(m, y, 0.0)
  }.sum
}

@grad
kernel def guardedIfGatherWithScalar[N, M](xs: Buf[F64, N], idxs: Buf[I32, M], conds: Buf[Bool, M], masks: Buf[Bool, M], scale: F64): F64 = {
  idxs.zip(conds.zip(masks)).map { item =>
    val (i, cm) = item
    val (c, m) = cm
    val y = if (c) { xs(i) * scale } else { 0.0 }
    select(m, y, 0.0)
  }.sum
}

@grad
kernel def nestedEvolveInEvolve[N](u0: Buf[F64, N], alpha: F64): F64 = {
  val uOut = Solver.evolve(u0, 3, 2) { u =>
    Solver.evolve(u, 2, 2) { s =>
      s.map { x => x * (1.0 - alpha) + 0.05 * x * x }
    }
  }
  uOut.map { x => 0.5 * x * x + 0.1 * x }.sum
}

@grad
kernel def nestedEvolveInConverge[N](rhs: Buf[F64, N], alpha: F64): F64 = {
  val xStar = Solver.converge(rhs, 1.0e-9, 40) { x =>
    val xNext = Solver.evolve(x, 2, 2) { s =>
      s.zip(rhs).map { (si, ri) => 0.4 * si + alpha * ri }.toBuf
    }
    val err = xNext.zip(x).map { (a, b) => (a - b) * (a - b) }.sum.sqrt
    (xNext, err)
  }
  xStar.map { x => 0.5 * x * x + 0.2 * x }.sum
}

@grad
kernel def evolveBuf2DState[R, C](grid0: Buf2D[F64, R, C], t0: F64, alpha: F64, steps: I32): F64 = {
  val (gN, tN) = Solver.evolve((grid0, t0), steps, 2) { st =>
    val (g, t) = st
    val nr = g.rows
    val nc = g.cols
    val gNext = (0 until nr).tabulate2d(0 until nc) { (i, j) =>
      val jNext = select(j + 1 < nc, j + 1, 0)
      g(i, j) * (1.0 - alpha) + alpha * g(i, jNext) + 0.01 * t
    }
    (gNext, t + 0.1)
  }
  tN + (0 until gN.rows).reduce2d(0 until gN.cols, 0.0) { (i, j) => gN(i, j) * gN(i, j) }.sum
}

kernel def evolveExpectedF32(n: I32): F32 = {
  val s: F32 = Solver.evolve(0.0, n, 4) { x => x * 0.5 + 1.0 }
  s
}

@grad
kernel def evolveCheckpointedIgnoredAnc[N](u0: Buf[F64, N], alpha: F64, steps: I32): F64 = {
  val (uN, anc) = Solver.evolveCheckpointed(u0, steps, 2) { u =>
    u.map { x => x * (1.0 - alpha) }
  }
  uN.map { x => 0.5 * x * x }.sum
}
`
	layPath := writeScalaPackageFiles(t, tmpDir, "pr30_reg", "", laySrc)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile(pr30_reg): %v", err)
	}

	// Finding 1a: guarded `if` branch with ONLY a scatter-captured buffer active:
	{
		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "guardedIfGatherOnly"))
		if err != nil {
			t.Fatalf("LowerLayKernel(guardedIfGatherOnly): %v", err)
		}
		vPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "guardedIfGatherOnly.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(guardedIfGatherOnly.vjp): %v", err)
		}
		xs := []float64{1.5, -0.8, 2.0}
		idxs := []any{0, 1, 0, 2}
		conds := []any{true, true, true, false}
		masks := []any{true, false, true, true}
		vIns, err := buildLayTestInputs(vPlan, []any{toAnySlice(xs), idxs, conds, masks, 1.0})
		if err != nil {
			t.Fatalf("buildLayTestInputs: %v", err)
		}
		vmG, err := EvalLayKernel(vPlan, vIns)
		if err != nil {
			t.Fatalf("VM guardedIfGatherOnly.vjp: %v", err)
		}
		// Only elements 0 and 2 have cond&&mask == true (both gather xs[0]), so d/dx0 = 4*1.5 = 6.0, d/dx1 = 0, d/dx2 = 0!
		want := []float64{6.0, 0.0, 0.0}
		for i, w := range want {
			if math.Abs(vmG.Fields[0].Elems[i].AsF64()-w) > 1e-12 {
				t.Fatalf("guardedIfGatherOnly dXs[%d]=%.12g, want %.12g", i, vmG.Fields[0].Elems[i].AsF64(), w)
			}
		}
		_ = pPlan
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vPlan, [][]Value{vIns}, tgt)
			if err != nil || res[0].Fault != FaultNone {
				t.Fatalf("%v guardedIfGatherOnly.vjp: err=%v flt=%v", tgt, err, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[0].Elems[0].AsF64()-6.0) > 1e-11 {
				t.Fatalf("%v guardedIfGatherOnly dXs[0]=%.12g, want 6.0", tgt, res[0].Val.Fields[0].Elems[0].AsF64())
			}
		}
	}

	// Finding 1b: guarded `if` branch with scatter-captured buffer AND active scalar capture:
	{
		vPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "guardedIfGatherWithScalar.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(guardedIfGatherWithScalar.vjp): %v", err)
		}
		xs := []float64{1.5, -0.8, 2.0}
		idxs := []any{0, 1, 2, 0}
		conds := []any{true, true, false, true}
		masks := []any{true, false, true, true}
		scale := 2.5
		vIns, _ := buildLayTestInputs(vPlan, []any{toAnySlice(xs), idxs, conds, masks, scale, 1.0})
		vmG, err := EvalLayKernel(vPlan, vIns)
		if err != nil {
			t.Fatalf("VM guardedIfGatherWithScalar.vjp: %v", err)
		}
		// Elements 0 and 3 active -> y = 2 * xs[0] * scale -> dXs[0] = 5.0, dScale = 3.0
		if math.Abs(vmG.Fields[0].Elems[0].AsF64()-5.0) > 1e-12 || math.Abs(vmG.Fields[1].AsF64()-3.0) > 1e-12 {
			t.Fatalf("guardedIfGatherWithScalar got (dXs0=%.12g, dScale=%.12g), want (5.0, 3.0)",
				vmG.Fields[0].Elems[0].AsF64(), vmG.Fields[1].AsF64())
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vPlan, [][]Value{vIns}, tgt)
			if err != nil || res[0].Fault != FaultNone {
				t.Fatalf("%v guardedIfGatherWithScalar.vjp: err=%v flt=%v", tgt, err, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[1].AsF64()-3.0) > 1e-11 {
				t.Fatalf("%v guardedIfGatherWithScalar dScale=%.12g, want 3.0", tgt, res[0].Val.Fields[1].AsF64())
			}
		}
	}

	// Finding 4a: nested Solver.evolve inside Solver.evolve under @grad + central FD:
	{
		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "nestedEvolveInEvolve"))
		if err != nil {
			t.Fatalf("LowerLayKernel(nestedEvolveInEvolve): %v", err)
		}
		vPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "nestedEvolveInEvolve.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(nestedEvolveInEvolve.vjp): %v", err)
		}
		u0 := []float64{0.4, -0.3, 0.7}
		alpha := 0.1
		vIns, _ := buildLayTestInputs(vPlan, []any{toAnySlice(u0), alpha, 1.0})
		vmG, err := EvalLayKernel(vPlan, vIns)
		if err != nil {
			t.Fatalf("VM nestedEvolveInEvolve.vjp: %v", err)
		}
		eps := 1e-6
		pP, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u0), alpha + eps})
		pM, _ := buildLayTestInputs(pPlan, []any{toAnySlice(u0), alpha - eps})
		oP, _ := EvalLayKernel(pPlan, pP)
		oM, _ := EvalLayKernel(pPlan, pM)
		fd := (oP.AsF64() - oM.AsF64()) / (2 * eps)
		if math.Abs(vmG.Fields[1].AsF64()-fd) > 1e-6*(1+math.Abs(fd)) {
			t.Fatalf("nestedEvolveInEvolve dAlpha=%.10g, FD=%.10g", vmG.Fields[1].AsF64(), fd)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := RunLayCompiledTarget(vPlan, [][]Value{vIns}, tgt)
			if err != nil || res[0].Fault != FaultNone {
				t.Fatalf("%v nestedEvolveInEvolve.vjp: err=%v flt=%v", tgt, err, res[0].Fault)
			}
			if math.Abs(res[0].Val.Fields[1].AsF64()-vmG.Fields[1].AsF64()) > 1e-9 {
				t.Fatalf("%v nestedEvolveInEvolve dAlpha=%.15g, VM=%.15g", tgt, res[0].Val.Fields[1].AsF64(), vmG.Fields[1].AsF64())
			}
		}
	}

	// Finding 4b: nested Solver.evolve inside Solver.converge under @grad + central FD:
	{
		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "nestedEvolveInConverge"))
		if err != nil {
			t.Fatalf("LowerLayKernel(nestedEvolveInConverge): %v", err)
		}
		vPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "nestedEvolveInConverge.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(nestedEvolveInConverge.vjp): %v", err)
		}
		rhs := []float64{0.5, -0.4, 0.8}
		alpha := 0.25
		vIns, _ := buildLayTestInputs(vPlan, []any{toAnySlice(rhs), alpha, 1.0})
		vmG, err := EvalLayKernel(vPlan, vIns)
		if err != nil {
			t.Fatalf("VM nestedEvolveInConverge.vjp: %v", err)
		}
		eps := 1e-6
		pP, _ := buildLayTestInputs(pPlan, []any{toAnySlice(rhs), alpha + eps})
		pM, _ := buildLayTestInputs(pPlan, []any{toAnySlice(rhs), alpha - eps})
		oP, _ := EvalLayKernel(pPlan, pP)
		oM, _ := EvalLayKernel(pPlan, pM)
		fd := (oP.AsF64() - oM.AsF64()) / (2 * eps)
		if math.Abs(vmG.Fields[1].AsF64()-fd) > 1e-5*(1+math.Abs(fd)) {
			t.Fatalf("nestedEvolveInConverge dAlpha=%.10g, FD=%.10g", vmG.Fields[1].AsF64(), fd)
		}
	}

	// Finding 5: Buf2D[F64, R, C] state inside Solver.evolve under @grad + central FD across all backends:
	{
		pPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "evolveBuf2DState"))
		if err != nil {
			t.Fatalf("LowerLayKernel(evolveBuf2DState): %v", err)
		}
		vPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "evolveBuf2DState.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(evolveBuf2DState.vjp): %v", err)
		}
		// 2x3 Buf2D flattened row-major:
		grid0 := []float64{0.5, -0.2, 0.8, -0.4, 0.6, 0.1}
		t0, alpha, steps := 0.3, 0.2, 5
		dims := map[string]int{"R": 2, "C": 3}
		mkF64 := func(xs []float64) Value {
			els := make([]Value, len(xs))
			for i, x := range xs {
				els[i] = Float64Val(x)
			}
			v, _ := TypedArrayVal(els, ScalarShape(KindFloat64))
			return v
		}
		vIns := []Value{mkF64(grid0), Float64Val(t0), Float64Val(alpha), IntVal(int32(steps)), Float64Val(1.0)}
		vmG, err := EvalLayKernelWithDims(vPlan, dims, vIns)
		if err != nil {
			t.Fatalf("VM evolveBuf2DState.vjp: %v", err)
		}
		eps := 1e-6
		evalP := func(g []float64, tVal, aVal float64) float64 {
			o, err := EvalLayKernelWithDims(pPlan, dims, []Value{mkF64(g), Float64Val(tVal), Float64Val(aVal), IntVal(int32(steps))})
			if err != nil {
				t.Fatalf("evalP: %v", err)
			}
			return o.AsF64()
		}
		fdAlpha := (evalP(grid0, t0, alpha+eps) - evalP(grid0, t0, alpha-eps)) / (2 * eps)
		if math.Abs(vmG.Fields[2].AsF64()-fdAlpha) > 1e-6*(1+math.Abs(fdAlpha)) {
			t.Fatalf("evolveBuf2DState dAlpha=%.10g, FD=%.10g", vmG.Fields[2].AsF64(), fdAlpha)
		}
		gP, gM := append([]float64(nil), grid0...), append([]float64(nil), grid0...)
		gP[1] += eps
		gM[1] -= eps
		fdG1 := (evalP(gP, t0, alpha) - evalP(gM, t0, alpha)) / (2 * eps)
		if math.Abs(vmG.Fields[0].Elems[1].AsF64()-fdG1) > 1e-6*(1+math.Abs(fdG1)) {
			t.Fatalf("evolveBuf2DState dGrid[1]=%.10g, FD=%.10g", vmG.Fields[0].Elems[1].AsF64(), fdG1)
		}
		for _, tgt := range []Target{TargetC, TargetCEmu, TargetMetal} {
			if tgt == TargetMetal && !HasMetalGPU() {
				continue
			}
			res, err := EvalCompiledLayBatchWithDims(vPlan, []map[string]int{dims}, [][]Value{vIns}, tgt)
			if err != nil || res[0].Err != nil {
				t.Fatalf("%v evolveBuf2DState.vjp: err=%v itemErr=%v", tgt, err, res[0].Err)
			}
			if math.Abs(res[0].Val.Fields[2].AsF64()-vmG.Fields[2].AsF64()) > 1e-9 {
				t.Fatalf("%v evolveBuf2DState dAlpha=%.15g, VM=%.15g", tgt, res[0].Val.Fields[2].AsF64(), vmG.Fields[2].AsF64())
			}
		}

		// Finding 8: verify generated C code heap-allocates `snapStep` and `scrH` (zero stack arrays sized by `C`)!
		compiledC, err := CompileLayPlan(vPlan, TargetC, "evolveBuf2D_vjp")
		if err != nil {
			t.Fatalf("CompileLayPlan(evolveBuf2DState.vjp): %v", err)
		}
		cSrc := compiledC.Source
		if strings.Contains(cSrc, "snapStep[2]") || strings.Contains(cSrc, "scrH_1[2]") {
			t.Fatalf("expected heap-allocated snapStep and scrH in C evolveBwd, found stack array")
		}
		if !strings.Contains(cSrc, "free(_eb") || !strings.Contains(cSrc, "snapStep = (int32_t*)malloc(") {
			t.Fatalf("expected malloc/free for snapStep in C evolveBwd")
		}
	}

	// Finding 6: plain Solver.evolve preserves F32 expected type hint:
	{
		f32Plan, err := LowerLayKernel(c, findKernelBySel(t, c, "evolveExpectedF32"))
		if err != nil {
			t.Fatalf("LowerLayKernel(evolveExpectedF32): %v", err)
		}
		out, err := EvalLayKernel(f32Plan, []Value{IntVal(4)})
		if err != nil {
			t.Fatalf("VM evolveExpectedF32: %v", err)
		}
		// 0 -> 1 -> 1.5 -> 1.75 -> 1.875
		if out.Kind != KindFloat || math.Abs(float64(out.AsF32()-1.875)) > 1e-6 {
			t.Fatalf("evolveExpectedF32 = %v (%v), want F32 1.875", out, out.Kind)
		}
	}

	// Finding 3a: user Solver.evolveCheckpointed inside @grad ignoring anchors succeeds:
	{
		vPlan, err := LowerLayKernel(c, findKernelBySel(t, c, "evolveCheckpointedIgnoredAnc.vjp"))
		if err != nil {
			t.Fatalf("LowerLayKernel(evolveCheckpointedIgnoredAnc.vjp): %v", err)
		}
		vIns, _ := buildLayTestInputs(vPlan, []any{toAnySlice([]float64{1.0, 2.0}), 0.1, 3, 1.0})
		vmG, err := EvalLayKernel(vPlan, vIns)
		if err != nil {
			t.Fatalf("VM evolveCheckpointedIgnoredAnc.vjp: %v", err)
		}
		// out = sum 0.5*(u_i * 0.9^3)^2 -> d/dalpha = -3 * 0.9^5 * (1+4) = -15 * 0.59049 = -8.85735
		want := -15.0 * math.Pow(0.9, 5)
		if math.Abs(vmG.Fields[1].AsF64()-want) > 1e-11 {
			t.Fatalf("evolveCheckpointedIgnoredAnc dAlpha=%.12g, want %.12g", vmG.Fields[1].AsF64(), want)
		}
	}

	// Finding 2: non-`opViewAt` active use (`opViewSlice`, `opViewRotate`, `opViewShift3D`) of a
	// `ScatterCap` runtime buffer in `diffANFFunc` must fail explicitly, never silently return 0:
	{
		arrSh := SymbolicArrayShape("N_cap", ScalarShape(KindFloat64))
		i3Sh := PairShape(ScalarShape(KindInt), PairShape(ScalarShape(KindInt), ScalarShape(KindInt)))
		for _, tc := range []struct {
			name string
			fn   *anfFunc
		}{
			{
				name: "opViewSlice",
				fn: &anfFunc{
					Params:    []anfParam{{Name: "buf", Shape: arrSh, Active: true, ScatterCap: true}, {Name: "i", Shape: ScalarShape(KindInt)}},
					VarShapes: map[string]Shape{"buf": arrSh, "i": ScalarShape(KindInt), "sl": ArrayShape(2, ScalarShape(KindFloat64)), "out": ScalarShape(KindFloat64)},
					ConstInts: map[string]int{},
					Stmts: []anfStmt{
						{Dst: "sl", DstShape: ArrayShape(2, ScalarShape(KindFloat64)), Op: opViewSlice, Args: []string{"buf"}, Start: 0, DropLast: 0},
						{Dst: "out", DstShape: ScalarShape(KindFloat64), Op: opViewAt, Args: []string{"sl", "i"}},
					},
					Result:   "out",
					OutShape: ScalarShape(KindFloat64),
				},
			},
			{
				name: "opViewRotate",
				fn: &anfFunc{
					Params:    []anfParam{{Name: "buf", Shape: arrSh, Active: true, ScatterCap: true}, {Name: "k", Shape: ScalarShape(KindInt)}},
					VarShapes: map[string]Shape{"buf": arrSh, "k": ScalarShape(KindInt), "rt": arrSh, "out": ScalarShape(KindFloat64)},
					ConstInts: map[string]int{},
					Stmts: []anfStmt{
						{Dst: "rt", DstShape: arrSh, Op: opViewRotate, Args: []string{"buf", "k"}},
						{Dst: "out", DstShape: ScalarShape(KindFloat64), Op: opViewAt, Args: []string{"rt", "k"}},
					},
					Result:   "out",
					OutShape: ScalarShape(KindFloat64),
				},
			},
			{
				name: "opViewShift3D",
				fn: &anfFunc{
					Params:    []anfParam{{Name: "buf", Shape: arrSh, Active: true, ScatterCap: true}, {Name: "dims", Shape: i3Sh}, {Name: "delta", Shape: i3Sh}, {Name: "i", Shape: ScalarShape(KindInt)}},
					VarShapes: map[string]Shape{"buf": arrSh, "dims": i3Sh, "delta": i3Sh, "i": ScalarShape(KindInt), "sh": arrSh, "out": ScalarShape(KindFloat64)},
					ConstInts: map[string]int{},
					Stmts: []anfStmt{
						{Dst: "sh", DstShape: arrSh, Op: opViewShift3D, Args: []string{"buf", "dims", "delta"}},
						{Dst: "out", DstShape: ScalarShape(KindFloat64), Op: opViewAt, Args: []string{"sh", "i"}},
					},
					Result:   "out",
					OutShape: ScalarShape(KindFloat64),
				},
			},
		} {
			if _, err := diffANFFunc(tc.fn); err == nil || !strings.Contains(err.Error(), "scatterAdd") {
				t.Fatalf("Finding 2 (%s): expected explicit scatterAdd rejection on ScatterCap buffer, got: %v", tc.name, err)
			}
		}
	}

	// Finding 3b: direct differentiation through Solver.evolveCheckpointed anchors fails explicitly:
	{
		badAnc := `
package phase3.bad_anc

@grad
kernel def diffAnc[N](u0: Buf[F64, N], alpha: F64): F64 = {
  val (uN, anc) = Solver.evolveCheckpointed(u0, 4, 2) { u => u.map { x => x * alpha } }
  uN.sum + (0 until anc.rows).reduce2d(0 until anc.cols, 0.0) { (i, j) => anc(i, j) }.sum
}
`
		badPath := writeScalaPackageFiles(t, tmpDir, "bad_anc", "", badAnc)
		if _, err := ast.LoadCorpusFile(badPath); err == nil || !strings.Contains(err.Error(), "Solver.evolveCheckpointed") {
			t.Fatalf("expected explicit Solver.evolveCheckpointed @grad error, got: %v", err)
		}
	}

	// Finding 3c: direct Solver.evolveBwd inside @grad fails explicitly:
	{
		badBwd := `
package phase3.bad_bwd

@grad
kernel def diffEvolveBwd[N](u0: Buf[F64, N], alpha: F64): F64 = {
  val (uN, anc) = Solver.evolveCheckpointed(u0, 4, 2) { u => u.map { x => x * alpha } }
  val (dU0, dA) = Solver.evolveBwd(anc, uN, 4, 2)(
    { u => u.map { x => x * alpha } },
    { (u, dNext) => (dNext.map { x => x * alpha }, u.zip(dNext).map { (a, b) => a * b }.sum) }
  )
  dA + dU0.sum
}
`
		badPath := writeScalaPackageFiles(t, tmpDir, "bad_bwd", "", badBwd)
		if _, err := ast.LoadCorpusFile(badPath); err == nil || !strings.Contains(err.Error(), "Solver.evolveBwd") {
			t.Fatalf("expected explicit Solver.evolveBwd @grad error, got: %v", err)
		}
	}

	// Finding 7: zero-field state container in Solver.evolveCheckpointed returns a clean error (no panic):
	{
		emptyState := `
package phase3.empty_state

case class EmptyState()

kernel def badEmpty(): I32 = {
  val (s, anc) = Solver.evolveCheckpointed(EmptyState(), 2, 2) { x => x }
  0
}
`
		badPath := writeScalaPackageFiles(t, tmpDir, "empty_state", "", emptyState)
		if _, err := ast.LoadCorpusFile(badPath); err == nil || !strings.Contains(err.Error(), "at least one") {
			t.Fatalf("expected explicit empty-state error on Solver.evolveCheckpointed, got: %v", err)
		}
	}
}
