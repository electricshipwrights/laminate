package lam

import (
	"math"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func activeLayTestBackend() string {
	if HasMetalDevice() {
		return "all"
	}
	if HasCCompiler() {
		return "c-emu"
	}
	return "vm"
}

func TestLayRuntimeDimsAndNativeI32MultiBufferABI(t *testing.T) {
	InitLamPrimitives()

	src := `
package runtimeabi

kernel def weightedI32Check[N](ids: Buf[I32, N], ws: Buf[F32, N], base: I32): (Buf[I32, N], F32) = {
  val shifted = ids.map { id => id + base }
  val weighted = ids.zip(ws).map { (id, w) => (id % 1000).toF32 * w }.sum
  (shifted, weighted)
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	kd := c.KernelMap()["weightedI32Check"]
	plan, err := LowerLayKernel(c, kd)
	if err != nil {
		t.Fatalf("LowerLayKernel: %v", err)
	}
	if len(plan.DimParams) != 1 || plan.DimParams[0] != "N" {
		t.Fatalf("expected 1 runtime dimension param [N], got %v", plan.DimParams)
	}

	makeCase := func(rawIDs []int32, base int32) ([]Value, []int32, float64) {
		idVals := make([]Value, len(rawIDs))
		wVals := make([]Value, len(rawIDs))
		wantShifted := make([]int32, len(rawIDs))
		var wantSum float64
		for i, id := range rawIDs {
			idVals[i] = IntVal(id)
			w := float32(0.25 + float64(i%7)*0.125)
			wVals[i] = FloatVal(w)
			wantShifted[i] = id + base
			_, rem := euclidDivMod32(id, 1000)
			wantSum += float64(float32(rem)) * float64(w)
		}
		idArr, _ := ArrayVal(idVals)
		wArr, _ := ArrayVal(wVals)
		return []Value{idArr, wArr, IntVal(base)}, wantShifted, wantSum
	}

	in4, wantIDs4, wantSum4 := makeCase([]int32{16777217, 2147483646, -2147483647, -16777219}, 1)
	ids17 := make([]int32, 17)
	for i := range ids17 {
		ids17[i] = int32(50000000 + i*137)
	}
	in17, wantIDs17, wantSum17 := makeCase(ids17, -10)

	ids600 := make([]int32, 600)
	for i := range ids600 {
		ids600[i] = int32(100000000 + i*31 - (i%2)*200000000)
	}
	in600, wantIDs600, wantSum600 := makeCase(ids600, 7)

	batchIns := [][]Value{in4, in17, in600}
	wantIDsList := [][]int32{wantIDs4, wantIDs17, wantIDs600}
	wantSums := []float64{wantSum4, wantSum17, wantSum600}

	checkResult := func(bName string, ci int, got Value) {
		if got.Kind != KindPair || got.Left.Kind != KindArray {
			t.Fatalf("%s case %d: unexpected result shape %s", bName, ci, got.Shape.String())
		}
		gotElems := got.Left.Elems
		if len(gotElems) != len(wantIDsList[ci]) {
			t.Fatalf("%s case %d: got len %d, want %d", bName, ci, len(gotElems), len(wantIDsList[ci]))
		}
		for i, w := range wantIDsList[ci] {
			if gotElems[i].I32 != w {
				t.Fatalf("%s case %d elem[%d]: got i32 %d, want exact 32-bit %d", bName, ci, i, gotElems[i].I32, w)
			}
		}
		gotSum := got.Right.AsF64()
		tol := 1e-4 * math.Max(1.0, math.Abs(wantSums[ci]))
		if math.Abs(gotSum-wantSums[ci]) > tol {
			t.Fatalf("%s case %d sum: got %.8f, want %.8f", bName, ci, gotSum, wantSums[ci])
		}
	}

	for ci, ins := range batchIns {
		v, err := EvalLayKernel(plan, ins)
		if err != nil {
			t.Fatalf("VM case %d: %v", ci, err)
		}
		checkResult("vm", ci, v)
	}

	if HasCCompiler() {
		for _, tgt := range []Target{TargetC, TargetCEmu} {
			res, err := EvalCompiledLayBatch(plan, batchIns, tgt)
			if err != nil {
				t.Fatalf("EvalCompiledLayBatch(target=%v): %v", tgt, err)
			}
			for ci := range batchIns {
				if res[ci].Err != nil {
					t.Fatalf("target %v case %d error: %v", tgt, ci, res[ci].Err)
				}
				checkResult("compiled-c", ci, res[ci].Val)
			}
		}
	}
	if HasMetalDevice() {
		res, err := EvalCompiledLayBatch(plan, batchIns, TargetMetal)
		if err != nil {
			t.Fatalf("EvalCompiledLayBatch(TargetMetal): %v", err)
		}
		for ci := range batchIns {
			if res[ci].Err != nil {
				t.Fatalf("Metal case %d error: %v", ci, res[ci].Err)
			}
			checkResult("metal", ci, res[ci].Val)
		}
	}

	shortW, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(2.0)})
	if _, _, _, _, _, err := BindLayRuntimeDimsAndLeaves(plan, []Value{in4[0], shortW, IntVal(0)}); err == nil || !strings.Contains(err.Error(), "dimension N mismatch") {
		t.Fatalf("expected runtime dimension N mismatch error, got %v", err)
	}
}

func TestLayParameterizedContainersAndCotShapeSynthesis(t *testing.T) {
	InitLamPrimitives()

	src := `
package containerdemo

case class AMRMesh[C, F](level: Buf[I32, C], faceOwner: Buf[I32, F])
case class VOFState[C](u: Buf[F32, C], alpha: Buf[F32, C])
case class CutMesh[C, F](vol: Buf[F32, C], owners: Buf[I32, F], wet: Buf[Bool, C])

@grad
kernel def fluxOnAMR[C, F](mesh: AMRMesh[C, F], st: VOFState[C], cut: CutMesh[C, F]): F32 = {
  st.u.zip(st.alpha).zip(cut.vol).zip(cut.wet).zip(mesh.level).map { (quad, lvl) =>
    val (((u, a), v), wet) = quad
    select(wet, u * a * v * (lvl + 1).toF32, 0.0)
  }.sum
}

@grad
kernel def scaleCutVol[C, F](cut: CutMesh[C, F], factor: F32): Buf[F32, C] = {
  cut.vol.zip(cut.wet).map { (v, w) => select(w, v * factor, 0.0) }.toBuf
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}

	// Verify Pass-0 uniform float-only `Cot(T)` synthesis (§7.1):
	// 1. `AMRMesh[C, F]` has 0 float leaves -> omitted completely from `fluxOnAMR__Grad`!
	// 2. `VOFState[C]` has ONLY float leaves -> `VOFState[C]` itself!
	// 3. `CutMesh[C, F]` mixes `Buf[F32, C]` with `Buf[I32, F]` & `Buf[Bool, C]` -> canonical `CutMesh__Cot[C]` (shared across both `@grad` kernels)!
	gradSD, ok := c.ShapeMap()["fluxOnAMR__Grad"]
	if !ok {
		t.Fatalf("missing synthesized fluxOnAMR__Grad shape")
	}
	if len(gradSD.Slots) != 2 {
		t.Fatalf("expected 2 float-only Grad slots (st, cut), got %+v", gradSD.Slots)
	}
	if gradSD.Slots[0].Name != "st" || ast.FormatTypeExpr(gradSD.Slots[0].Type) != "VOFState[C]" {
		t.Fatalf("expected st: VOFState[C], got %+v", gradSD.Slots[0])
	}
	if gradSD.Slots[1].Name != "cut" || ast.FormatTypeExpr(gradSD.Slots[1].Type) != "CutMesh__Cot[C]" {
		t.Fatalf("expected cut: CutMesh__Cot[C], got %+v", gradSD.Slots[1])
	}
	cotCount := 0
	for _, s := range c.Shapes {
		if s.Name == "CutMesh__Cot" {
			cotCount++
		}
	}
	if cotCount != 1 {
		t.Fatalf("expected canonical CutMesh__Cot synthesized exactly once across 2 @grad kernels, got %d", cotCount)
	}

	probs := []LamProblem{
		{
			ID: "fluxOnAMR",
			Tests: []LamTestCase{
				{
					In: []any{
						map[string]any{
							"pair": []any{
								[]any{map[string]any{"int": 1.0}, map[string]any{"int": 2.0}, map[string]any{"int": 0.0}},
								[]any{map[string]any{"int": 0.0}, map[string]any{"int": 1.0}, map[string]any{"int": 2.0}, map[string]any{"int": 1.0}, map[string]any{"int": 0.0}},
							},
						},
						map[string]any{
							"pair": []any{
								[]any{1.5, -0.8, 2.0},
								[]any{0.4, 0.75, 0.9},
							},
						},
						map[string]any{
							"pair": []any{
								[]any{0.5, 1.2, 0.8},
								map[string]any{
									"pair": []any{
										[]any{map[string]any{"int": 2.0}, map[string]any{"int": 0.0}, map[string]any{"int": 1.0}, map[string]any{"int": 2.0}, map[string]any{"int": 0.0}},
										[]any{true, false, true},
									},
								},
							},
						},
					},
					Out: 1.5*0.4*0.5*2.0 + 2.0*0.9*0.8*1.0,
				},
			},
		},
	}
	backend := "both"
	if !HasCCompiler() {
		backend = "vm"
	}
	if HasMetalDevice() {
		backend = "all"
	}
	if _, err := VerifyLamCorpus(c, probs, false, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(containerdemo [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(c, probs, false, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(containerdemo [%s]): %v", backend, err)
		}
	}
}

func TestLayAssociativityRejectionsAndTreeReductions(t *testing.T) {
	InitLamPrimitives()

	// Note: in Scala `.lay`, `xs.fold(zero) { (a, b) => ... }` requires both combiner arguments `(a, b)`
	// to have type `Acc` (and `xs: View[Acc, N] | Buf[Acc, N]`), so element pre-maps run in `.view.map` ahead of `.fold`!
	badCases := []struct {
		name string
		src  string
	}{
		{
			name: "EMA decay acc * 0.9 + x",
			src: `
package bad1
kernel def badEma[N](xs: Buf[F32, N]): F32 = {
  xs.fold(0.0) { (acc, x) => acc * 0.9 + x }
}`,
		},
		{
			name: "non-associative x - acc",
			src: `
package bad2
kernel def badSub[N](xs: Buf[F32, N]): F32 = {
  xs.fold(0.0) { (acc, x) => x - acc }
}`,
		},
		{
			name: "mismatched selection comparator vs update",
			src: `
package bad3
case class PairF(re: F32, im: F32)
kernel def badSel[N](xs: Buf[PairF, N]): PairF = {
  xs.fold(PairF(0.0, 0.0)) { (acc, a) =>
    PairF(select(a.im > acc.re, a.re, acc.re), acc.im + a.im)
  }
}`,
		},
		{
			name: "accumulator overwrite ignoring acc",
			src: `
package bad4
kernel def badOverwrite[N](xs: Buf[F32, N]): F32 = {
  xs.fold(0.0) { (acc, x) => x * 2.0 }
}`,
		},
		{
			name: "cross-leaf tuple permutation",
			src: `
package bad5
kernel def badPerm[N](xs: Buf[(F32, F32), N]): (F32, F32) = {
  xs.fold((0.0, 0.0)) { (acc, x) =>
    val (a, b) = acc
    val (u, v) = x
    (b + u, a + v)
  }
}`,
		},
	}

	for _, tc := range badCases {
		c, err := ast.ParseScalaLay(tc.src)
		if err != nil {
			t.Fatalf("%s: unexpected parse error: %v", tc.name, err)
		}
		if _, err := LowerLayKernel(c, c.Kernels[0]); err == nil || !strings.Contains(err.Error(), "non-associative") {
			t.Fatalf("%s: expected compile-time non-associative rejection, got %v", tc.name, err)
		}
	}

	// Valid associative reductions: `+`, `bool` `&&`/`||`, lower-index tie-broken argmax, and differentiable min/max!
	goodSrc := `
package assocgood

kernel def boolAndOr[N](flags: Buf[Bool, N]): (Bool, Bool) = {
  val allTrue = flags.fold(true) { (acc, b) => acc && b }
  val anyTrue = flags.fold(false) { (acc, b) => acc || b }
  (allTrue, anyTrue)
}

kernel def tieArgmax[N](keys: Buf[F32, N], vals: Buf[I32, N]): (F32, I32) = {
  keys.zip(vals).fold((-1000.0, -1)) { (best, kv) =>
    val (bk, bi) = best
    val (k, v) = kv
    select(k > bk, (k, v), (bk, bi))
  }
}

@grad
kernel def smoothMinMaxSpan[N](xs: Buf[F32, N], s: F32): F32 = {
  val (lo, hi) = xs.view.map { x =>
    val v = x * s + 0.1 * x * x
    (v, v)
  }.fold((100.0, -100.0)) { (acc, elem) =>
    val (mn, mx) = acc
    val (vLo, vHi) = elem
    (select(vLo < mn, vLo, mn), select(vHi > mx, vHi, mx))
  }
  hi - lo
}
`
	cGood, err := ast.ParseScalaLay(goodSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay(goodSrc): %v", err)
	}
	probs := []LamProblem{
		{
			ID:             "boolAndOr",
			GradSkip:       true,
			GradSkipReason: "boolean-only kernel has 0 float leaves",
			Tests: []LamTestCase{
				{In: []any{[]any{true, true, false, true}}, Out: map[string]any{"pair": []any{false, true}}},
				{In: []any{[]any{true, true, true}}, Out: map[string]any{"pair": []any{true, true}}},
			},
		},
		{
			ID:             "tieArgmax",
			GradSkip:       true,
			GradSkipReason: "exact equal-key tie fixture tests discrete G5 lower-index tie-breaking",
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{1.0, 5.0, 3.0, 5.0, 2.0},
						[]any{map[string]any{"int": 10.0}, map[string]any{"int": 20.0}, map[string]any{"int": 30.0}, map[string]any{"int": 40.0}, map[string]any{"int": 50.0}},
					},
					Out: map[string]any{"pair": []any{5.0, map[string]any{"int": 20.0}}},
				},
			},
		},
		{
			ID: "smoothMinMaxSpan",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{-1.5, 0.4, 2.2, -0.3, 1.1}, 1.3},
					Out: (2.2*1.3 + 0.1*2.2*2.2) - (-1.5*1.3 + 0.1*1.5*1.5),
				},
			},
		},
	}

	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(cGood, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(assocgood [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(cGood, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(assocgood [%s]): %v", backend, err)
		}
	}
}

func TestLayReduce2DF64TransposedAdjointAndSplitTape(t *testing.T) {
	InitLamPrimitives()

	src := `
package kochinmini

case class Mode(k: F64, dir: F64)
case class Src(x: F64, amp: F64)

@grad
kernel def eval2d[M, P](modes: Buf[Mode, M], srcs: Buf[Src, P], bias: F64): Buf[F64, M] = {
  modes.reduce2d(srcs, bias) { (m, s) =>
    (m.k * s.x * m.dir).cos * s.amp
  }
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}

	// Verify synthesized `eval2d__Tape` uses O(M + P) storage (no `M*P` product buffer!):
	tapeSD, ok := c.ShapeMap()["eval2d__Tape"]
	if !ok {
		t.Fatalf("missing synthesized eval2d__Tape shape")
	}
	for _, sl := range tapeSD.Slots {
		tyStr := ast.FormatTypeExpr(sl.Type)
		if strings.Contains(tyStr, "M*P") || strings.Contains(tyStr, "P*M") {
			t.Fatalf("expected O(M + P) Tape without M*P product buffer, got slot %s %s", sl.Name, tyStr)
		}
	}

	buildModes := func(m int) []any {
		out := make([]any, m)
		for i := 0; i < m; i++ {
			out[i] = map[string]any{"pair": []any{0.8 + 0.35*float64(i), 0.7 - 0.15*float64(i)}}
		}
		return out
	}
	buildSrcs := func(p int) []any {
		out := make([]any, p)
		for j := 0; j < p; j++ {
			out[j] = map[string]any{"pair": []any{-1.2 + 0.01*float64(j), 0.25 * math.Sin(0.37*float64(j)+0.4)}}
		}
		return out
	}
	computeExact := func(modes, srcs []any, bias float64) []any {
		out := make([]any, len(modes))
		for i, mr := range modes {
			mp := mr.(map[string]any)["pair"].([]any)
			k, dir := mp[0].(float64), mp[1].(float64)
			sum := bias
			for _, sr := range srcs {
				sp := sr.(map[string]any)["pair"].([]any)
				x, amp := sp[0].(float64), sp[1].(float64)
				sum += math.Cos(k*x*dir) * amp
			}
			out[i] = sum
		}
		return out
	}

	m3 := buildModes(3)
	s6 := buildSrcs(6)
	s300 := buildSrcs(300)

	probs := []LamProblem{
		{
			ID: "eval2d",
			Tests: []LamTestCase{
				{In: []any{m3, s6, 0.15}, Out: computeExact(m3, s6, 0.15)},
				{
					In:             []any{m3, s300, -0.05},
					Out:            computeExact(m3, s300, -0.05),
					GradSkip:       true,
					GradSkipReason: "600-coord P=300 split-K fixture tested for forward df64 parity; M=3,P=6 fixture covers exhaustive FD",
				},
			},
		},
	}

	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(kochinmini [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(kochinmini [%s]): %v", backend, err)
		}
	}

	// Verify split `eval2d.fwd` -> `eval2d.bwd` matches combined `eval2d.vjp` on `M = 3, P = 6`:
	km := c.KernelMap()
	inVals, _, _, outSh, err := SpecializeKernelFromJSON(c, km["eval2d"], probs[0].Tests[0].In, probs[0].Tests[0].Out)
	if err != nil {
		t.Fatal(err)
	}
	dOutVal, _, _ := buildDeterministicCotangentSeed(outSh)
	fwdPlan, err := LowerLayKernel(c, km["eval2d.fwd"])
	if err != nil {
		t.Fatalf("LowerLayKernel(eval2d.fwd): %v", err)
	}
	bwdPlan, err := LowerLayKernel(c, km["eval2d.bwd"])
	if err != nil {
		t.Fatalf("LowerLayKernel(eval2d.bwd): %v", err)
	}
	vjpPlan, err := LowerLayKernel(c, km["eval2d.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(eval2d.vjp): %v", err)
	}
	fwdPair, err := EvalLayKernel(fwdPlan, inVals)
	if err != nil {
		t.Fatalf("eval2d.fwd eval: %v", err)
	}
	bwdGrad, err := EvalLayKernel(bwdPlan, []Value{*fwdPair.Right, dOutVal})
	if err != nil {
		t.Fatalf("eval2d.bwd eval: %v", err)
	}
	vjpGrad, err := EvalLayKernel(vjpPlan, append(append([]Value(nil), inVals...), dOutVal))
	if err != nil {
		t.Fatalf("eval2d.vjp eval: %v", err)
	}
	if !ValuesApproxEqual(bwdGrad, vjpGrad, 1e-12, 1e-12) {
		t.Fatalf("split fwd+bwd != combined vjp:\nbwd=%s\nvjp=%s", bwdGrad.String(), vjpGrad.String())
	}
}

func TestLayShift3DPeriodicAndZeroHaloAnd2DispatchAdjoint(t *testing.T) {
	InitLamPrimitives()

	src := `
package stencilhalo

@grad
kernel def nonlinearZeroHalo[N](u: Buf[F32, N], dims: (I32, I32, I32)): Buf[F32, N] = {
  val px = u.shift3d(dims, (1, 0, 0), Halo.Zero)
  val mx = u.shift3d(dims, (-1, 0, 0), Halo.Zero)
  val py = u.shift3d(dims, (0, 1, 0), Halo.Zero)
  u.zip(px).zip(mx).zip(py).map { (cab, d) =>
    val ((c, a), b) = cab
    c * c + 0.3 * c * a - 0.2 * b * d
  }.toBuf
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}

	// Verify VJP of nonlinear K-view 3D stencil uses exactly 2 stage dispatches and 1 intermediate buffer!
	vjpPlan, err := LowerLayKernel(c, c.KernelMap()["nonlinearZeroHalo.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(nonlinearZeroHalo.vjp): %v", err)
	}
	stStats := ComputeLayStaticKernelStats(vjpPlan)
	if stStats.MaxDispatches != 2 || len(stStats.IntermediateBuffers) != 1 {
		t.Fatalf("expected 2 dispatches and 1 intermediate buffer for nonlinear stencil VJP, got dispatches=%d intermediates=%v",
			stStats.MaxDispatches, stStats.IntermediateBuffers)
	}

	uIn := []float64{0.5, -0.4, 1.1, 0.3, -0.7, 0.8, 0.2, -0.9}
	atZero := func(ix, iy, iz int) float64 {
		if ix < 0 || ix >= 2 || iy < 0 || iy >= 2 || iz < 0 || iz >= 2 {
			return 0.0
		}
		return uIn[(ix*2+iy)*2+iz]
	}
	wantOut := make([]any, 8)
	uAny := make([]any, 8)
	for idx := 0; idx < 8; idx++ {
		uAny[idx] = uIn[idx]
		iz := idx % 2
		iy := (idx / 2) % 2
		ix := idx / 4
		c0 := atZero(ix, iy, iz)
		a := atZero(ix+1, iy, iz)
		b := atZero(ix-1, iy, iz)
		d := atZero(ix, iy+1, iz)
		wantOut[idx] = c0*c0 + 0.3*c0*a - 0.2*b*d
	}

	probs := []LamProblem{
		{
			ID: "nonlinearZeroHalo",
			Tests: []LamTestCase{
				{
					In: []any{
						uAny,
						map[string]any{"pair": []any{map[string]any{"int": 2.0}, map[string]any{"pair": []any{map[string]any{"int": 2.0}, map[string]any{"int": 2.0}}}}},
					},
					Out: wantOut,
				},
			},
		},
	}

	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(Halo.Zero stencil [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(Halo.Zero stencil [%s]): %v", backend, err)
		}
	}
}

func TestLayHostIfElseAndStratification(t *testing.T) {
	InitLamPrimitives()

	ifSrc := `
package hostbranch

@grad
kernel def guardedBranch[N](xs: Buf[F32, N], useQuad: Bool, denom: F32): Buf[F32, N] = {
  if (useQuad) {
    val tmp = xs.map { x => x * x }
    tmp.map { v => v + denom }
  } else {
    xs.map { x => x / denom }
  }
}
`
	cIf, err := ast.ParseScalaLay(ifSrc)
	if err != nil {
		t.Fatalf("ParseScalaLay(ifSrc): %v", err)
	}
	planIf, err := LowerLayKernel(cIf, cIf.KernelMap()["guardedBranch"])
	if err != nil {
		t.Fatalf("LowerLayKernel(guardedBranch): %v", err)
	}
	arr3, _ := ArrayVal([]Value{FloatVal(2.0), FloatVal(-3.0), FloatVal(1.5)})
	gotTrue, stTrue, err := EvalLayKernelWithStats(planIf, []Value{arr3, BoolVal(true), FloatVal(0.0)})
	if err != nil {
		t.Fatalf("expected untaken div-by-zero arm to NOT fault when useQuad=true, got %v", err)
	}
	if stTrue.Dispatches != 2 || math.Abs(gotTrue.Elems[0].AsF64()-4.0) > 1e-6 {
		t.Fatalf("expected 2 dispatches on true arm and gotTrue[0]=4.0, got dispatches=%d val=%s", stTrue.Dispatches, gotTrue.String())
	}
	_, stFalse, err := EvalLayKernelWithStats(planIf, []Value{arr3, BoolVal(false), FloatVal(2.0)})
	if err != nil || stFalse.Dispatches != 1 {
		t.Fatalf("expected 1 dispatch on false arm, got dispatches=%d err=%v", stFalse.Dispatches, err)
	}

	probsIf := []LamProblem{
		{
			ID: "guardedBranch",
			Tests: []LamTestCase{
				{In: []any{[]any{2.0, -3.0, 1.5}, true, 0.5}, Out: []any{4.5, 9.5, 2.75}},
				{In: []any{[]any{2.0, -3.0, 1.5}, false, 2.0}, Out: []any{1.0, -1.5, 0.75}},
			},
		},
	}
	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(cIf, probsIf, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(hostbranch [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(cIf, probsIf, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(hostbranch [%s]): %v", backend, err)
		}
	}

	// Stratification & `.lay` type-system rejections:
	if _, err := ast.ParseScalaLam(`
package p
extension (b: Buf) { def foo = b }
`); err == nil {
		t.Fatalf("expected .lam to reject 'extension (b: Buf)'")
	}
	if _, err := ast.ParseScalaLam(`
package p
def badLamStage(a, b) = a.reduce2d(b, 0.0) { (x, y) => x * y }
`); err == nil {
		t.Fatalf("expected .lam to reject .lay-only reduce2d")
	}
	if _, err := ast.ParseScalaLay(`
package p
kernel def badAdd[N](a: Buf[F32, N], b: Buf[F32, N]): Buf[F32, N] = a + b
`); err == nil || !strings.Contains(err.Error(), "+") {
		t.Fatalf("expected .lay to reject direct buffer arithmetic 'a + b', got %v", err)
	}
	if _, err := ast.ParseScalaLay(`
package p
kernel def badMux[N](c: Bool, a: Buf[F32, N], b: Buf[F32, N]): Buf[F32, N] = select(c, a, b)
`); err == nil || !strings.Contains(err.Error(), "select") {
		t.Fatalf("expected .lay to reject eager 'select' on runtime Buffers, got %v", err)
	}
	if _, err := ast.ParseScalaLay(`
package p
kernel def badNested[M, N](mat: Buf[Buf[F32, N], M]): F32 = 0.0
`); err == nil || !strings.Contains(err.Error(), "Buf") {
		t.Fatalf("expected .lay to reject nested runtime buffer Buf[Buf[F32, N], M], got %v", err)
	}
	if _, err := ast.ParseScalaLay(`
package p
kernel def badInnerLoop[N, M](xs: Buf[F32, N], tbl: Buf[F32, M]): Buf[F32, N] = {
  xs.map { x => tbl.map { t => t + x }.foldLeft(0.0f) { (a, b) => a + b } }
}
`); err == nil || (!strings.Contains(err.Error(), "captured") && !strings.Contains(err.Error(), "closure")) {
		t.Fatalf("expected .lay to reject inner .map over captured runtime buffer inside per-thread closure, got %v", err)
	}
}
