package lam

import (
	"math"
	"os"
	"path/filepath"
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
module RuntimeABI

kernel weightedI32Check: i32[N] ids scaleBy: f32[N] ws offset: i32 base -> { i32[N]. f32 } [
    | shifted weighted |
    shifted := ids collect: [ :id | id + base ].
    weighted := { ids. ws } inject: 0.0 into: [ :acc :iw |
        | id w |
        { id. w } := iw.
        acc + (((id % 1000) f32) * w)
    ].
    { shifted. weighted }
]
`
	c, err := ast.ParseCorpusLay(src)
	if err != nil {
		t.Fatalf("ParseCorpusLay: %v", err)
	}
	kd := c.KernelMap()["weightedI32Check:scaleBy:offset:"]
	plan, err := LowerLayKernel(c, kd)
	if err != nil {
		t.Fatalf("LowerLayKernel: %v", err)
	}
	if len(plan.DimParams) != 1 || plan.DimParams[0] != "N" {
		t.Fatalf("expected 1 runtime dimension param [N], got %v", plan.DimParams)
	}

	// Build 3 fixtures of DIFFERENT runtime sizes (`N = 4`, `N = 17`, and `N = 600` > 256 multi-group tree reduction),
	// including 32-bit integers > 2^24 (`16777217`, `2147483646`, `-2147483647`) that v1's float32 ABI could not represent!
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
		// ONE compiled C99 binary & ONE compiled c-emu binary run all 3 sizes (4, 17, 600)!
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

	// Verify runtime dimension mismatch is rejected cleanly:
	shortW, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(2.0)})
	if _, _, _, _, _, err := BindLayRuntimeDimsAndLeaves(plan, []Value{in4[0], shortW, IntVal(0)}); err == nil || !strings.Contains(err.Error(), "dimension N mismatch") {
		t.Fatalf("expected runtime dimension N mismatch error, got %v", err)
	}
}

func TestLayParameterizedContainersAndCotShapeSynthesis(t *testing.T) {
	InitLamPrimitives()

	src := `
module ContainerDemo

shape AMRMesh[C, F] {
    i32[C] level.
    i32[F] faceOwner
}

shape VOFState[C] {
    f32[C] u.
    f32[C] alpha
}

shape CutMesh[C, F] {
    f32[C] vol.
    i32[F] owners.
    bool[C] wet
}

kernel fluxOnAMR: AMRMesh[C, F] mesh state: VOFState[C] st cut: CutMesh[C, F] cut -> f32 [
    { st u. st alpha. cut vol. cut wet. mesh level } inject: 0.0 into: [ :sum :row |
        | u a v wet lvl |
        { u. a. v. wet. lvl } := row.
        sum + (wet select: (u * a * v * ((lvl + 1) f32)) else: 0.0)
    ]
]

kernel scaleCutVol: CutMesh[C, F] cut by: f32 factor -> f32[C] [
    { cut vol. cut wet } collect: [ :vw |
        | v w |
        { v. w } := vw.
        w select: (v * factor) else: 0.0
    ]
]
`
	c, err := ast.ParseCorpusLay(src)
	if err != nil {
		t.Fatalf("ParseCorpusLay: %v", err)
	}

	// Differentiate `fluxOnAMR:state:cut:` and inspect container cotangent types (§5):
	gr, err := DifferentiateTarget(c, "kernel.fluxOnAMR:state:cut:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("DifferentiateTarget(fluxOnAMR:state:cut:): %v", err)
	}
	slots := gr.GradShapeDecl.Slots
	if len(slots) != 3 {
		t.Fatalf("expected 3 Grad slots, got %d", len(slots))
	}
	// 1. `AMRMesh[C, F]` has 0 float leaves -> `ZeroCot`!
	if ast.FormatTypeExpr(slots[0].Type) != "ZeroCot" {
		t.Fatalf("expected dMesh to be ZeroCot, got %s", ast.FormatTypeExpr(slots[0].Type))
	}
	// 2. `VOFState[C]` has ONLY float leaves -> `VOFState[C]` itself!
	if ast.FormatTypeExpr(slots[1].Type) != "VOFState[C]" {
		t.Fatalf("expected dSt to be VOFState[C], got %s", ast.FormatTypeExpr(slots[1].Type))
	}
	// 3. `CutMesh[C, F]` mixes `f32[C]` with `i32[F]` & `bool[C]` -> synthesized `CutMeshCot[C]` (omitting unused `F`)!
	if ast.FormatTypeExpr(slots[2].Type) != "CutMeshCot[C]" {
		t.Fatalf("expected dCut to be CutMeshCot[C], got %s", ast.FormatTypeExpr(slots[2].Type))
	}
	if len(gr.AuxShapeDecls) != 1 || gr.AuxShapeDecls[0].Name != "CutMeshCot" {
		t.Fatalf("expected AuxShapeDecls=[CutMeshCot], got %+v", gr.AuxShapeDecls)
	}

	// Verify idempotent `WriteGradToFile` across TWO kernels sharing `CutMeshCot[C]` produces zero duplicate shape decls!
	tmpDir := t.TempDir()
	layPath := filepath.Join(tmpDir, "container_demo.lay")
	if err := os.WriteFile(layPath, []byte(src), 0644); err != nil {
		t.Fatal(err)
	}
	for pass := 0; pass < 2; pass++ {
		for _, target := range []string{"kernel.fluxOnAMR:state:cut:", "kernel.scaleCutVol:by:"} {
			cForGrad, err := ast.LoadCorpusFileForGrad(layPath, target, "")
			if err != nil {
				t.Fatalf("LoadCorpusFileForGrad(%s): %v", target, err)
			}
			res, err := DifferentiateTarget(cForGrad, target, GradOptions{Split: true})
			if err != nil {
				t.Fatalf("DifferentiateTarget(%s): %v", target, err)
			}
			if _, err := WriteGradToFile(layPath, res, true); err != nil {
				t.Fatalf("WriteGradToFile(%s pass %d): %v", target, pass, err)
			}
		}
	}
	writtenSrcBytes, err := os.ReadFile(layPath)
	if err != nil {
		t.Fatal(err)
	}
	if cnt := strings.Count(string(writtenSrcBytes), "shape CutMeshCot[C]"); cnt != 1 {
		t.Fatalf("expected exactly 1 'shape CutMeshCot[C]' declaration after multi-kernel -write, got %d:\n%s", cnt, string(writtenSrcBytes))
	}

	// Run primal + exhaustive central-FD gradient check on `fluxOnAMR:state:cut:` across multi-size `(C=3, F=5)` and `(C=4, F=2)`:
	probs := []LamProblem{
		{
			ID: "fluxOnAMR:state:cut:",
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
		t.Fatalf("VerifyLamCorpus(ContainerDemo [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(c, probs, false, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(ContainerDemo [%s]): %v", backend, err)
		}
	}
}

func TestLayAssociativityRejectionsAndTreeReductions(t *testing.T) {
	InitLamPrimitives()

	badCases := []struct {
		name string
		src  string
	}{
		{
			name: "EMA decay acc * 0.9 + x",
			src: `
kernel badEma: f32[N] xs -> f32 [
    xs inject: 0.0 into: [ :acc :x | (acc * 0.9) + x ]
]`,
		},
		{
			name: "non-associative x - acc",
			src: `
kernel badSub: f32[N] xs -> f32 [
    xs inject: 0.0 into: [ :acc :x | x - acc ]
]`,
		},
		{
			name: "mismatched selection comparator vs update",
			src: `
shape PairF { Float re. Float im }
kernel badSel: PairF[N] xs -> f32 [
    xs inject: 0.0 into: [ :acc :a | (a im > acc) select: a re else: acc ]
]`,
		},
		{
			name: "accumulator overwrite ignoring acc",
			src: `
kernel badOverwrite: f32[N] xs -> f32 [
    xs inject: 0.0 into: [ :acc :x | x * 2.0 ]
]`,
		},
		{
			name: "cross-leaf tuple permutation",
			src: `
kernel badPerm: f32[N] xs -> { f32. f32 } [
    xs inject: { 0.0. 0.0 } into: [ :acc :x |
        | a b |
        { a. b } := acc.
        { b + x. a + x }
    ]
]`,
		},
	}

	for _, tc := range badCases {
		c, err := ast.ParseCorpusLay(tc.src)
		if err != nil {
			t.Fatalf("%s: unexpected parse error: %v", tc.name, err)
		}
		if _, err := LowerLayKernel(c, c.Kernels[0]); err == nil || !strings.Contains(err.Error(), "non-associative") {
			t.Fatalf("%s: expected compile-time non-associative rejection, got %v", tc.name, err)
		}
	}

	// Valid associative reductions: `+`, `acc - x`, `bool` `&`/`|`, lower-index tie-broken argmax, and differentiable min/max!
	goodSrc := `
module AssocGood

kernel boolAndOr: bool[N] flags -> { bool. bool } [
    | allTrue anyTrue |
    allTrue := flags inject: true into: [ :acc :b | acc & b ].
    anyTrue := flags inject: false into: [ :acc :b | acc | b ].
    { allTrue. anyTrue }
]

kernel tieArgmax: f32[N] keys payloads: i32[N] vals -> { f32. i32 } [
    { keys. vals } inject: { -1000.0. -1 } into: [ :best :kv |
        | bk bi k v |
        { bk. bi } := best.
        { k. v } := kv.
        (k > bk) select: { k. v } else: { bk. bi }
    ]
]

kernel smoothMinMaxSpan: f32[N] xs scale: f32 s -> f32 [
    | loHi lo hi |
    loHi := xs inject: { 100.0. -100.0 } into: [ :acc :x |
        | mn mx v |
        { mn. mx } := acc.
        v := (x * s) + (0.1 * x * x).
        { (v < mn) select: v else: mn. (v > mx) select: v else: mx }
    ].
    { lo. hi } := loHi.
    hi - lo
]
`
	cGood, err := ast.ParseCorpusLay(goodSrc)
	if err != nil {
		t.Fatalf("ParseCorpusLay(goodSrc): %v", err)
	}
	probs := []LamProblem{
		{
			ID:        "boolAndOr:",
			GradSkip:  true,
			GradSkipReason: "boolean-only kernel has 0 float leaves",
			Tests: []LamTestCase{
				{In: []any{[]any{true, true, false, true}}, Out: map[string]any{"pair": []any{false, true}}},
				{In: []any{[]any{true, true, true}}, Out: map[string]any{"pair": []any{true, true}}},
			},
		},
		{
			ID:        "tieArgmax:payloads:",
			GradSkip:  true,
			GradSkipReason: "exact equal-key tie fixture tests discrete G5 lower-index tie-breaking",
			Tests: []LamTestCase{
				// Keys 5.0 tie at indices 1 (payload 20) and 3 (payload 40) -> lower index 1 (payload 20) MUST win!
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
			ID: "smoothMinMaxSpan:scale:",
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
		t.Fatalf("VerifyLamCorpus(AssocGood [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(cGood, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(AssocGood [%s]): %v", backend, err)
		}
	}
}

func TestLayReduce2DF64TransposedAdjointAndSplitTape(t *testing.T) {
	InitLamPrimitives()

	// Test `reduce2dWith:init:into:` with `P = 300 > 256` (multi-tile split-K tree reduction in `df64`!)
	// plus `-split` `Fwd` / `Bwd` verification (`O(M + P)` tape, zero `M*P` buffer!).
	src := `
module KochinMini

shape Mode { f64 k. f64 dir }
shape Src  { f64 x. f64 amp }

kernel eval2d: Mode[M] modes srcs: Src[P] srcs bias: f64 bias -> f64[M] [
    modes reduce2dWith: srcs init: bias into: [ :m :s |
        ((m k * s x * m dir) cos) * s amp
    ]
]
`
	c, err := ast.ParseCorpusLay(src)
	if err != nil {
		t.Fatalf("ParseCorpusLay: %v", err)
	}

	// Verify `-split` synthesizes an `O(M + P)` Tape (no `M*P` slot!) and `Fwd` + `Bwd` matches combined `VJP`!
	gr, err := DifferentiateTarget(c, "kernel.eval2d:srcs:bias:", GradOptions{Split: true})
	if err != nil {
		t.Fatalf("DifferentiateTarget(-split): %v", err)
	}
	for _, sl := range gr.TapeShapeDecl.Slots {
		tyStr := ast.FormatTypeExpr(sl.Type)
		if strings.Contains(tyStr, "M*P") || strings.Contains(tyStr, "P*M") {
			t.Fatalf("expected O(M + P) Tape without M*P product buffer, got slot %s %s", sl.Name, tyStr)
		}
	}

	cSplit := c.Clone()
	cSplit.Shapes = append(cSplit.Shapes, *gr.TapeShapeDecl, gr.GradShapeDecl)
	cSplit.Kernels = append(cSplit.Kernels, *gr.FwdKernel, *gr.BwdKernel, *gr.VJPKernel)
	if err := cSplit.ValidateAndSortDAG(); err != nil {
		t.Fatalf("cSplit ValidateAndSortDAG: %v\n%s", err, gr.FormatDecls(true))
	}

	// Build `M = 3, P = 300` (> 256 threads/group!) fixture for primal parity, and `M = 3, P = 6` for fast exhaustive FD:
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
			ID: "eval2d:srcs:bias:",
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
		t.Fatalf("VerifyLamCorpus(KochinMini [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(KochinMini [%s]): %v", backend, err)
		}
	}

	// Verify split `Fwd` -> `Bwd` matches combined `VJP` on `M = 3, P = 6`:
	km := cSplit.KernelMap()
	inVals, _, _, outSh, err := SpecializeKernelFromJSON(cSplit, km["eval2d:srcs:bias:"], probs[0].Tests[0].In, probs[0].Tests[0].Out)
	if err != nil {
		t.Fatal(err)
	}
	dOutVal, _, _ := buildDeterministicCotangentSeed(outSh)
	vm := NewVM(cSplit)
	fwdPair, err := vm.EvalKernel(km[gr.FwdKernel.Selector], inVals)
	if err != nil {
		t.Fatalf("FwdKernel eval: %v", err)
	}
	bwdGrad, err := vm.EvalKernel(km[gr.BwdKernel.Selector], []Value{*fwdPair.Right, dOutVal})
	if err != nil {
		t.Fatalf("BwdKernel eval: %v", err)
	}
	vjpGrad, err := vm.EvalKernel(km[gr.VJPKernel.Selector], append(append([]Value(nil), inVals...), dOutVal))
	if err != nil {
		t.Fatalf("VJPKernel eval: %v", err)
	}
	if !ValuesApproxEqual(bwdGrad, vjpGrad, 1e-12, 1e-12) {
		t.Fatalf("split Fwd+Bwd != combined VJP:\nbwd=%s\nvjp=%s", bwdGrad.String(), vjpGrad.String())
	}
}

func TestLayShift3DPeriodicAndZeroHaloAnd2DispatchAdjoint(t *testing.T) {
	InitLamPrimitives()

	src := `
module StencilHalo

kernel nonlinearZeroHalo: f32[N] u dims: { i32. i32. i32 } dims -> f32[N] [
    | px mx py |
    px := u shift3d: dims by: { 1. 0. 0 } halo: #zero.
    mx := u shift3d: dims by: { -1. 0. 0 } halo: #zero.
    py := u shift3d: dims by: { 0. 1. 0 } halo: #zero.
    { u. px. mx. py } collect: [ :q |
        | c a b d |
        { c. a. b. d } := q.
        (c * c) + (0.3 * c * a) - (0.2 * b * d)
    ]
]
`
	c, err := ast.ParseCorpusLay(src)
	if err != nil {
		t.Fatalf("ParseCorpusLay: %v", err)
	}

	// Verify VJP of nonlinear K-view 3D stencil uses exactly 2 stage dispatches and 1 `(T^K)[N]` intermediate buffer!
	gr, err := DifferentiateTarget(c, "kernel.nonlinearZeroHalo:dims:", GradOptions{})
	if err != nil {
		t.Fatalf("DifferentiateTarget: %v", err)
	}
	cVJP := c.Clone()
	cVJP.Shapes = append(cVJP.Shapes, gr.GradShapeDecl)
	cVJP.Kernels = append(cVJP.Kernels, *gr.VJPKernel)
	vjpPlan, err := LowerLayKernel(cVJP, *gr.VJPKernel)
	if err != nil {
		t.Fatalf("LowerLayKernel(VJP): %v", err)
	}
	stStats := ComputeLayStaticKernelStats(vjpPlan)
	if stStats.MaxDispatches != 2 || len(stStats.IntermediateBuffers) != 1 {
		t.Fatalf("expected 2 dispatches and 1 (T^K)[N] intermediate buffer for nonlinear stencil VJP, got dispatches=%d intermediates=%v",
			stStats.MaxDispatches, stStats.IntermediateBuffers)
	}

	// Compute expected output for `2 x 2 x 2` grid (`N = 8`) with `#zero` halo:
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
			ID: "nonlinearZeroHalo:dims:",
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
		t.Fatalf("VerifyLamCorpus(#zero stencil [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(#zero stencil [%s]): %v", backend, err)
		}
	}
}

func TestLayHostIfTrueIfFalseAndStratification(t *testing.T) {
	InitLamPrimitives()

	// 1. Host-dispatched `.lay` `ifTrue:ifFalse:`: untaken arm with div-by-zero does NOT fault or dispatch,
	// and VJP differentiates both `true` and `false` branches cleanly!
	ifSrc := `
module HostBranch

kernel guardedBranch: f32[N] xs useQuad: bool useQuad denom: f32 denom -> f32[N] [
    useQuad
        ifTrue: [
            | tmp |
            tmp := xs collect: [ :x | x * x ].
            tmp collect: [ :v | v + denom ]
        ]
        ifFalse: [
            xs collect: [ :x | x / denom ]
        ]
]
`
	cIf, err := ast.ParseCorpusLay(ifSrc)
	if err != nil {
		t.Fatalf("ParseCorpusLay(ifSrc): %v", err)
	}
	planIf, err := LowerLayKernel(cIf, cIf.Kernels[0])
	if err != nil {
		t.Fatalf("LowerLayKernel(guardedBranch): %v", err)
	}
	// When `useQuad = true` and `denom = 0.0`, the `ifFalse:` arm (`x / 0.0`) is NEVER dispatched -> 2 dispatches, 0 fault!
	arr3, _ := ArrayVal([]Value{FloatVal(2.0), FloatVal(-3.0), FloatVal(1.5)})
	gotTrue, stTrue, err := EvalLayKernelWithStats(planIf, []Value{arr3, BoolVal(true), FloatVal(0.0)})
	if err != nil {
		t.Fatalf("expected untaken div-by-zero arm to NOT fault when useQuad=true, got %v", err)
	}
	if stTrue.Dispatches != 2 || math.Abs(gotTrue.Elems[0].AsF64()-4.0) > 1e-6 {
		t.Fatalf("expected 2 dispatches on true arm and gotTrue[0]=4.0, got dispatches=%d val=%s", stTrue.Dispatches, gotTrue.String())
	}
	// When `useQuad = false` and `denom = 2.0` -> 1 dispatch!
	_, stFalse, err := EvalLayKernelWithStats(planIf, []Value{arr3, BoolVal(false), FloatVal(2.0)})
	if err != nil || stFalse.Dispatches != 1 {
		t.Fatalf("expected 1 dispatch on false arm, got dispatches=%d err=%v", stFalse.Dispatches, err)
	}

	probsIf := []LamProblem{
		{
			ID: "guardedBranch:useQuad:denom:",
			Tests: []LamTestCase{
				{In: []any{[]any{2.0, -3.0, 1.5}, true, 0.5}, Out: []any{4.5, 9.5, 2.75}},
				{In: []any{[]any{2.0, -3.0, 1.5}, false, 2.0}, Out: []any{1.0, -1.5, 0.75}},
			},
		},
	}
	backend := activeLayTestBackend()
	if _, err := VerifyLamCorpus(cIf, probsIf, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(HostBranch [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(cIf, probsIf, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(HostBranch [%s]): %v", backend, err)
		}
	}

	// 2. Stratification & `.lay` type-system rejections:
	if _, err := ast.ParseCorpus(`Buffer >> foo [ self ]`); err == nil {
		t.Fatalf("expected .lam to reject 'Buffer >>' declaration")
	}
	if _, err := ast.ParseCorpus(`
kernel badLamStage: f32[N] a with: f32[M] b -> f32[N] [
    a reduce2dWith: b init: 0.0 into: [ :x :y | x * y ]
]`); err == nil {
		t.Fatalf("expected .lam to reject .lay-only reduce2dWith:init:into:")
	}

	cDirectAdd, err := ast.ParseCorpusLay(`
kernel badAdd: f32[N] a with: f32[N] b -> f32[N] [ a + b ]
`)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LowerLayKernel(cDirectAdd, cDirectAdd.Kernels[0]); err == nil || !strings.Contains(err.Error(), "Buffer") {
		t.Fatalf("expected .lay to reject direct buffer arithmetic 'a + b', got %v", err)
	}

	cEagerMux, err := ast.ParseCorpusLay(`
kernel badMux: bool c a: f32[N] a b: f32[N] b -> f32[N] [ c select: a else: b ]
`)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LowerLayKernel(cEagerMux, cEagerMux.Kernels[0]); err == nil || !strings.Contains(err.Error(), "ifTrue:ifFalse:") {
		t.Fatalf("expected .lay to reject eager 'select:else:' on runtime Buffers, got %v", err)
	}

	cNestedBuf, err := ast.ParseCorpusLay(`
kernel badNested: f32[N][M] mat -> f32 [ 0.0 ]
`)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LowerLayKernel(cNestedBuf, cNestedBuf.Kernels[0]); err == nil || !strings.Contains(err.Error(), "nested runtime-sized buffer") {
		t.Fatalf("expected .lay to reject nested runtime buffer f32[N][M], got %v", err)
	}

	cInnerLoopOnCapBuf, err := ast.ParseCorpusLay(`
kernel badInnerLoop: f32[N] xs table: f32[M] tbl -> f32[N] [
    xs collect: [ :x |
        (tbl collect: [ :t | t + x ]) inject: 0.0 into: [ :s :v | s + v ]
    ]
]
`)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := LowerLayKernel(cInnerLoopOnCapBuf, cInnerLoopOnCapBuf.Kernels[0]); err == nil || !strings.Contains(err.Error(), "at:") {
		t.Fatalf("expected .lay to reject inner collect: over captured runtime buffer inside per-thread ply, got %v", err)
	}
}
