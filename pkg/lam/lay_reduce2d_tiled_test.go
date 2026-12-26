package lam

import (
	"math"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestMetalReduce2DTiledRegimesAndParity(t *testing.T) {
	InitLamPrimitives()

	src := `
package tiled_r2d_test

case class ObsPt(x: F64, y: F64, w: F64)
case class SrcElem(sx: F64, sy: F64, q: F64, active: Bool)

kernel def bemF64[M, P](obs: Buf[ObsPt, M], srcs: Buf[SrcElem, P], bias: F64): Buf[F64, M] = {
  obs.reduce2d(srcs, bias) { (o, s) =>
    val dx = o.x - s.sx
    val dy = o.y - s.sy
    val r2 = dx * dx + dy * dy + 0.25d
    select(s.active, o.w * s.q / r2, 0.0d)
  }
}

kernel def bemF32Zip[M, P](ox: Buf[F32, M], sx: Buf[F32, P], sq: Buf[F32, P], bias: F32): Buf[F32, M] = {
  ox.view.map { x => x * 1.25f }.reduce2d(View.zip(sx, sq), bias) { (x, sp) =>
    val d = x - sp._1
    sp._2 / (d * d + 0.5f)
  }
}

kernel def iotaCaptureF64[M, P](rows: Buf[F64, M], weights: Buf[F64, P]): Buf[F64, M] = {
  rows.reduce2d(0 until P, 0.0d) { (r, j) =>
    r * weights(j) + (j * 0.001d)
  }
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	km := c.KernelMap()

	// 1. Verify Metal MSL emits `_tiled`, `_eval_pair`, `threadgroup`, and `threadgroup_barrier`
	// for struct+View.zip reductions, and omits `_tg_inner` for pure `LayViewIota`.
	planF64, err := LowerLayKernel(c, km["bemF64"])
	if err != nil {
		t.Fatalf("LowerLayKernel(bemF64): %v", err)
	}
	ckF64, err := CompileLayPlan(planF64, TargetMetal, "bemF64")
	if err != nil {
		t.Fatalf("CompileLayPlan(bemF64, TargetMetal): %v", err)
	}
	for _, want := range []string{"_tiled(", "_eval_pair(", "threadgroup ", "threadgroup_barrier(mem_flags::mem_threadgroup);"} {
		if !strings.Contains(ckF64.Source, want) {
			t.Fatalf("bemF64 Metal source missing %q", want)
		}
	}

	planIota, err := LowerLayKernel(c, km["iotaCaptureF64"])
	if err != nil {
		t.Fatalf("LowerLayKernel(iotaCaptureF64): %v", err)
	}
	ckIota, err := CompileLayPlan(planIota, TargetMetal, "iotaCaptureF64")
	if err != nil {
		t.Fatalf("CompileLayPlan(iotaCaptureF64, TargetMetal): %v", err)
	}
	if !strings.Contains(ckIota.Source, "_tiled(") {
		t.Fatalf("iotaCaptureF64 Metal source missing _tiled kernel")
	}
	if strings.Contains(ckIota.Source, "_tg_inner[") {
		t.Fatalf("iotaCaptureF64 should not allocate _tg_inner SRAM for pure LayViewIota")
	}

	// 2. Exercise ALL (M, P) regimes across VM, C99, c-emu, and Metal GPU:
	//    - zero-len: (0, 0), (0, 9), (7, 0)
	//    - single-pass tiled (`P <= TileP`): (1, 1), (7, 17), (16, 63), (63, 64)
	//    - multi-pass tiled Split-K (`nGroupsM < 512`, `P > TileP`): (64, 65), (65, 255), (129, 130), (16, 257), (33, 513), (65, 600)
	//    - tiny-M fallback Split-K (`M < 16`, `P > 256`): (5, 300), (15, 513)
	sm := c.ShapeMap()
	obsSh, _ := ConstructNominalShape(sm, sm["ObsPt"], []Shape{ScalarShape(KindFloat64), ScalarShape(KindFloat64), ScalarShape(KindFloat64)})
	srcSh, _ := ConstructNominalShape(sm, sm["SrcElem"], []Shape{ScalarShape(KindFloat64), ScalarShape(KindFloat64), ScalarShape(KindFloat64), ScalarShape(KindBool)})

	makeBemF64Case := func(M, P int) (map[string]int, []Value) {
		obs := make([]Value, M)
		for i := 0; i < M; i++ {
			v, _ := ShapeVal(obsSh, []Value{
				Float64Val(-1.5 + 0.03*float64(i)),
				Float64Val(0.4 * math.Sin(0.17*float64(i))),
				Float64Val(0.8 + 0.01*float64(i%11)),
			})
			obs[i] = v
		}
		srcs := make([]Value, P)
		for j := 0; j < P; j++ {
			v, _ := ShapeVal(srcSh, []Value{
				Float64Val(-1.2 + 0.02*float64(j)),
				Float64Val(-0.3 * math.Cos(0.13*float64(j))),
				Float64Val(0.25 * math.Sin(0.29*float64(j)+0.2)),
				BoolVal(j%5 != 0),
			})
			srcs[j] = v
		}
		obsArr, _ := TypedArrayVal(obs, obsSh)
		srcArr, _ := TypedArrayVal(srcs, srcSh)
		return map[string]int{"M": M, "P": P}, []Value{obsArr, srcArr, Float64Val(0.125)}
	}

	regimes := [][2]int{
		{0, 0}, {0, 9}, {7, 0},
		{1, 1}, {7, 17}, {16, 63}, {63, 64}, {64, 65}, {65, 255}, {129, 130},
		{16, 257}, {33, 513}, {65, 600},
		{5, 300}, {15, 513},
	}
	var batchDims []map[string]int
	var batchIns [][]Value
	for _, mp := range regimes {
		dm, ins := makeBemF64Case(mp[0], mp[1])
		batchDims = append(batchDims, dm)
		batchIns = append(batchIns, ins)
	}
	runScalaLay4Backends(t, planF64, batchDims, batchIns, 1e-10, 1e-10)

	// 3. Test F32 View.map + View.zip across zero-len, multi-pass tiled Split-K, tiny-M,
	//    AND large-M single-pass tiled (`M = 32769` -> `nGroupsM = 513 >= 512`, `P = 129 > TileP`, `_tSplitK == 1`):
	planF32, err := LowerLayKernel(c, km["bemF32Zip"])
	if err != nil {
		t.Fatalf("LowerLayKernel(bemF32Zip): %v", err)
	}
	f32Regimes := [][2]int{{0, 0}, {5, 0}, {17, 70}, {65, 130}, {33, 300}, {7, 300}}
	var f32Dims []map[string]int
	var f32Ins [][]Value
	for _, mp := range f32Regimes {
		ox := make([]Value, mp[0])
		for i := range ox {
			ox[i] = FloatVal(float32(-1.0 + 0.04*float64(i)))
		}
		sx := make([]Value, mp[1])
		sq := make([]Value, mp[1])
		for j := range sx {
			sx[j] = FloatVal(float32(-0.8 + 0.03*float64(j)))
			sq[j] = FloatVal(float32(0.15 * math.Sin(0.2*float64(j)+0.3)))
		}
		oxA, _ := TypedArrayVal(ox, ScalarShape(KindFloat))
		sxA, _ := TypedArrayVal(sx, ScalarShape(KindFloat))
		sqA, _ := TypedArrayVal(sq, ScalarShape(KindFloat))
		f32Dims = append(f32Dims, map[string]int{"M": mp[0], "P": mp[1]})
		f32Ins = append(f32Ins, []Value{oxA, sxA, sqA, FloatVal(0.5)})
	}
	runScalaLay4Backends(t, planF32, f32Dims, f32Ins, 2e-5, 2e-5)

	// Large-M single-pass tiled (`nGroupsM = 513 >= 512`, `P = 129 > 64` -> `_tSplitK == 1`, zero-scratch):
	{
		const largeM = 32769
		const largeP = 129
		ox := make([]Value, largeM)
		for i := range ox {
			ox[i] = FloatVal(float32(-1.0 + 0.0001*float64(i)))
		}
		sx := make([]Value, largeP)
		sq := make([]Value, largeP)
		for j := range sx {
			sx[j] = FloatVal(float32(-0.8 + 0.02*float64(j)))
			sq[j] = FloatVal(float32(0.15 * math.Sin(0.2*float64(j)+0.3)))
		}
		oxA, _ := TypedArrayVal(ox, ScalarShape(KindFloat))
		sxA, _ := TypedArrayVal(sx, ScalarShape(KindFloat))
		sqA, _ := TypedArrayVal(sq, ScalarShape(KindFloat))
		// Compare C99 vs live Metal GPU directly (fast at 4.2M pairs):
		if HasCCompiler() && HasMetalDevice() {
			lDims := []map[string]int{{"M": largeM, "P": largeP}}
			lIns := [][]Value{{oxA, sxA, sqA, FloatVal(0.5)}}
			c99Res, err := EvalCompiledLayBatchWithDims(planF32, lDims, lIns, TargetC)
			if err != nil {
				t.Fatalf("EvalCompiledLayBatchWithDims(largeM, C99): %v", err)
			}
			if c99Res[0].Err != nil {
				t.Fatalf("C99(largeM) runtime error: %v", c99Res[0].Err)
			}
			mtlRes, err := EvalCompiledLayBatchWithDims(planF32, lDims, lIns, TargetMetal)
			if err != nil {
				t.Fatalf("EvalCompiledLayBatchWithDims(largeM, Metal): %v", err)
			}
			if mtlRes[0].Err != nil {
				t.Fatalf("Metal(largeM) runtime error: %v", mtlRes[0].Err)
			}
			if !ValuesApproxEqual(mtlRes[0].Val, c99Res[0].Val, 2e-5, 2e-5) {
				t.Fatalf("large-M single-pass tiled Metal vs C99 mismatch")
			}
		}
	}

	// 4. Test LayViewIota + BufCaps gather across single-pass tiled, tiled Split-K, and tiny-M:
	iotaRegimes := [][2]int{{0, 0}, {4, 0}, {65, 90}, {32, 300}, {6, 300}}
	var iotaDims []map[string]int
	var iotaIns [][]Value
	for _, mp := range iotaRegimes {
		rs := make([]Value, mp[0])
		for i := range rs {
			rs[i] = Float64Val(0.2 + 0.05*float64(i))
		}
		ws := make([]Value, mp[1])
		for j := range ws {
			ws[j] = Float64Val(0.1 * math.Cos(0.11*float64(j)))
		}
		rA, _ := TypedArrayVal(rs, ScalarShape(KindFloat64))
		wA, _ := TypedArrayVal(ws, ScalarShape(KindFloat64))
		iotaDims = append(iotaDims, map[string]int{"M": mp[0], "P": mp[1]})
		iotaIns = append(iotaIns, []Value{rA, wA})
	}
	runScalaLay4Backends(t, planIota, iotaDims, iotaIns, 1e-10, 1e-10)
}

func TestMetalReduce2DTiledWideStructScalingAndFallback(t *testing.T) {
	InitLamPrimitives()

	// 1. Medium-wide struct: 40 F64 fields = 320 bytes -> 64*320 > 16384 -> scales TILE_P to 32!
	// 2. Wide struct: 80 F64 fields = 640 bytes -> 32*640 > 16384, 16*640 = 10240 <= 16384 -> scales TILE_P to 16!
	// 3. Huge inner struct: 140 F64 fields = 1120 bytes > 1024 -> falls back cleanly without `_tiled`!
	// 4. Huge outer struct: 140 F64 fields = 1120 bytes > 1024 -> falls back cleanly without `_tiled`!
	// 5. Arr[F64, 4] inside inner element -> shapeContainsArray == true -> clean fallback to Split-K!
	makeFields := func(n int) ([]string, []string) {
		var fields, refs []string
		for i := 0; i < n; i++ {
			name := "f" + string(rune('a'+i/26)) + string(rune('a'+i%26))
			fields = append(fields, name+": F64")
			refs = append(refs, name)
		}
		return fields, refs
	}
	medFields, medRefs := makeFields(40)
	wideFields, wideRefs := makeFields(80)
	hugeFields, hugeRefs := makeFields(140)
	src := "package tiled_wide_test\n\n" +
		"case class MedElem(" + strings.Join(medFields, ", ") + ")\n" +
		"case class WideElem(" + strings.Join(wideFields, ", ") + ")\n" +
		"case class HugeElem(" + strings.Join(hugeFields, ", ") + ")\n\n" +
		"kernel def medReduce[M, P](xs: Buf[F64, M], ys: Buf[MedElem, P]): Buf[F64, M] = {\n" +
		"  xs.reduce2d(ys, 0.0d) { (x, s) => x * (s." + medRefs[0] + " + s." + medRefs[39] + ") }\n" +
		"}\n\n" +
		"kernel def wide16Reduce[M, P](xs: Buf[F64, M], ys: Buf[WideElem, P]): Buf[F64, M] = {\n" +
		"  xs.reduce2d(ys, 0.0d) { (x, s) => x * (s." + wideRefs[0] + " + s." + wideRefs[79] + ") }\n" +
		"}\n\n" +
		"kernel def hugeInnerFallback[M, P](xs: Buf[F64, M], ys: Buf[HugeElem, P]): Buf[F64, M] = {\n" +
		"  xs.reduce2d(ys, 0.0d) { (x, s) => x * (s." + hugeRefs[0] + " + s." + hugeRefs[139] + ") }\n" +
		"}\n\n" +
		"kernel def hugeOuterFallback[M, P](xs: Buf[HugeElem, M], ys: Buf[F64, P]): Buf[F64, M] = {\n" +
		"  xs.reduce2d(ys, 0.0d) { (s, y) => (s." + hugeRefs[0] + " + s." + hugeRefs[139] + ") * y }\n" +
		"}\n\n" +
		"kernel def arrFallback[M, P](xs: Buf[F64, M], ys: Buf[Arr[F64, 4], P]): Buf[F64, M] = {\n" +
		"  xs.reduce2d(ys, 0.0d) { (x, a) => x * (a(0) + a(3)) }\n" +
		"}\n"

	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	km := c.KernelMap()
	sm := c.ShapeMap()

	makeStructBuf := func(name string, nFields, nElems int) Value {
		fShapes := make([]Shape, nFields)
		for i := range fShapes {
			fShapes[i] = ScalarShape(KindFloat64)
		}
		sh, _ := ConstructNominalShape(sm, sm[name], fShapes)
		elems := make([]Value, nElems)
		for j := 0; j < nElems; j++ {
			vals := make([]Value, nFields)
			for i := 0; i < nFields; i++ {
				if i == 0 {
					vals[i] = Float64Val(0.2 + 0.03*float64(j))
				} else if i == nFields-1 {
					vals[i] = Float64Val(0.1 * math.Cos(0.17*float64(j)))
				} else {
					vals[i] = Float64Val(0.0)
				}
			}
			sv, _ := ShapeVal(sh, vals)
			elems[j] = sv
		}
		arr, _ := TypedArrayVal(elems, sh)
		return arr
	}
	makeF64Buf := func(n int) Value {
		xs := make([]Value, n)
		for i := range xs {
			xs[i] = Float64Val(0.5 + 0.05*float64(i))
		}
		arr, _ := TypedArrayVal(xs, ScalarShape(KindFloat64))
		return arr
	}

	// 1. TileP = 32 (`_tg_inner[32];`) — inspect MSL AND execute on live Metal GPU across M=65, P=70!
	planMed, err := LowerLayKernel(c, km["medReduce"])
	if err != nil {
		t.Fatalf("LowerLayKernel(medReduce): %v", err)
	}
	ckMed, err := CompileLayPlan(planMed, TargetMetal, "medReduce")
	if err != nil {
		t.Fatalf("CompileLayPlan(medReduce): %v", err)
	}
	if !strings.Contains(ckMed.Source, "_tg_inner[32];") {
		t.Fatalf("expected 320-byte inner element to scale TILE_P to 32 (_tg_inner[32]); got:\n%s", ckMed.Source[:min(len(ckMed.Source), 2000)])
	}
	runScalaLay4Backends(t, planMed,
		[]map[string]int{{"M": 65, "P": 70}, {"M": 17, "P": 35}},
		[][]Value{{makeF64Buf(65), makeStructBuf("MedElem", 40, 70)}, {makeF64Buf(17), makeStructBuf("MedElem", 40, 35)}},
		1e-10, 1e-10)

	// 2. TileP = 16 (`_tg_inner[16];`) — inspect MSL AND execute on live Metal GPU across M=65, P=40!
	planWide, err := LowerLayKernel(c, km["wide16Reduce"])
	if err != nil {
		t.Fatalf("LowerLayKernel(wide16Reduce): %v", err)
	}
	ckWide, err := CompileLayPlan(planWide, TargetMetal, "wide16Reduce")
	if err != nil {
		t.Fatalf("CompileLayPlan(wide16Reduce): %v", err)
	}
	if !strings.Contains(ckWide.Source, "_tg_inner[16];") {
		t.Fatalf("expected 640-byte inner element to scale TILE_P to 16 (_tg_inner[16])")
	}
	runScalaLay4Backends(t, planWide,
		[]map[string]int{{"M": 65, "P": 40}},
		[][]Value{{makeF64Buf(65), makeStructBuf("WideElem", 80, 40)}},
		1e-10, 1e-10)

	// 3. InnerBytes > 1024 fallback:
	planHugeIn, err := LowerLayKernel(c, km["hugeInnerFallback"])
	if err != nil {
		t.Fatalf("LowerLayKernel(hugeInnerFallback): %v", err)
	}
	ckHugeIn, err := CompileLayPlan(planHugeIn, TargetMetal, "hugeInnerFallback")
	if err != nil {
		t.Fatalf("CompileLayPlan(hugeInnerFallback): %v", err)
	}
	if strings.Contains(ckHugeIn.Source, "_tiled(") {
		t.Fatalf("expected >1024-byte inner element to fall back without emitting _tiled")
	}
	runScalaLay4Backends(t, planHugeIn,
		[]map[string]int{{"M": 20, "P": 25}},
		[][]Value{{makeF64Buf(20), makeStructBuf("HugeElem", 140, 25)}},
		1e-10, 1e-10)

	// 4. OuterBytes > 1024 fallback:
	planHugeOut, err := LowerLayKernel(c, km["hugeOuterFallback"])
	if err != nil {
		t.Fatalf("LowerLayKernel(hugeOuterFallback): %v", err)
	}
	ckHugeOut, err := CompileLayPlan(planHugeOut, TargetMetal, "hugeOuterFallback")
	if err != nil {
		t.Fatalf("CompileLayPlan(hugeOuterFallback): %v", err)
	}
	if strings.Contains(ckHugeOut.Source, "_tiled(") {
		t.Fatalf("expected >1024-byte outer element to fall back without emitting _tiled")
	}
	runScalaLay4Backends(t, planHugeOut,
		[]map[string]int{{"M": 20, "P": 25}},
		[][]Value{{makeStructBuf("HugeElem", 140, 20), makeF64Buf(25)}},
		1e-10, 1e-10)

	// 5. Arr inner element fallback:
	planArr, err := LowerLayKernel(c, km["arrFallback"])
	if err != nil {
		t.Fatalf("LowerLayKernel(arrFallback): %v", err)
	}
	ckArr, err := CompileLayPlan(planArr, TargetMetal, "arrFallback")
	if err != nil {
		t.Fatalf("CompileLayPlan(arrFallback): %v", err)
	}
	if strings.Contains(ckArr.Source, "_tiled(") {
		t.Fatalf("expected Arr inner element to gracefully fall back without emitting _tiled")
	}
	arrSh := ArrayShape(4, ScalarShape(KindFloat64))
	ys := make([]Value, 30)
	for j := range ys {
		els := []Value{Float64Val(float64(j)), Float64Val(0), Float64Val(0), Float64Val(0.25 * float64(j))}
		av, _ := TypedArrayVal(els, ScalarShape(KindFloat64))
		ys[j] = av
	}
	ysA, _ := TypedArrayVal(ys, arrSh)
	runScalaLay4Backends(t, planArr, []map[string]int{{"M": 20, "P": 30}}, [][]Value{{makeF64Buf(20), ysA}}, 1e-10, 1e-10)
}

func TestMetalReduce2DTiledFaultParityG6(t *testing.T) {
	InitLamPrimitives()

	src := `
package tiled_fault_test

kernel def divReduce[M, P](xs: Buf[F64, M], ys: Buf[F64, P], bias: F64): Buf[F64, M] = {
  xs.reduce2d(ys, bias) { (x, y) => x / y }
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	plan, err := LowerLayKernel(c, c.KernelMap()["divReduce"])
	if err != nil {
		t.Fatalf("LowerLayKernel: %v", err)
	}

	// M = 65 (partial tail threadgroup with only tid=0 active for m=64, tid=1..63 inactive for m),
	// fault at y[63] (loaded cooperatively by tid=63!) -> MUST report FaultDivZero across all 4 backends!
	const M = 65
	const P = 70
	xs := make([]Value, M)
	for i := range xs {
		xs[i] = Float64Val(1.0 + 0.01*float64(i))
	}
	ys := make([]Value, P)
	for j := range ys {
		ys[j] = Float64Val(2.0 + 0.01*float64(j))
	}
	ys[63] = Float64Val(0.0)
	xsA, _ := TypedArrayVal(xs, ScalarShape(KindFloat64))
	ysA, _ := TypedArrayVal(ys, ScalarShape(KindFloat64))
	assertScalaLayFault4Backends(t, plan, map[string]int{"M": M, "P": P}, []Value{xsA, ysA, Float64Val(0.0)}, FaultDivZero)

	// Non-finite init bias at single-pass tiled (M=65, P=10):
	ysClean := make([]Value, 10)
	for j := range ysClean {
		ysClean[j] = Float64Val(2.0)
	}
	ysCleanA, _ := TypedArrayVal(ysClean, ScalarShape(KindFloat64))
	assertScalaLayFault4Backends(t, plan, map[string]int{"M": M, "P": 10}, []Value{xsA, ysCleanA, Float64Val(math.NaN())}, FaultNonFinite)
}

func TestMetalReduce2DTiledGradVJPAndSwiftWebCodegen(t *testing.T) {
	InitLamPrimitives()

	src := `
package tiled_grad_test

case class Mode(k: F64, w: F64)
case class Panel(x: F64, s: F64)

@grad
kernel def spectrumEnergy[M, P](modes: Buf[Mode, M], panels: Buf[Panel, P], bias: F64): F64 = {
  val amps = modes.reduce2d(panels, bias) { (m, p) =>
    (m.k * p.x).cos * p.s * m.w
  }
  amps.view.map { a => a * a }.sum
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	km := c.KernelMap()

	// 1. Verify forward AND transposed VJP reduce2d both hit tiled Metal path and match across all 4 backends
	//    at M = 70, P = 130 (non-multiples of TILE_M=64 & TILE_P=64 in BOTH directions!):
	const M = 70
	const P = 130
	sm := c.ShapeMap()
	modeSh, _ := ConstructNominalShape(sm, sm["Mode"], []Shape{ScalarShape(KindFloat64), ScalarShape(KindFloat64)})
	panelSh, _ := ConstructNominalShape(sm, sm["Panel"], []Shape{ScalarShape(KindFloat64), ScalarShape(KindFloat64)})
	modes := make([]Value, M)
	for i := 0; i < M; i++ {
		v, _ := ShapeVal(modeSh, []Value{Float64Val(0.5 + 0.03*float64(i)), Float64Val(0.4 + 0.01*float64(i%7))})
		modes[i] = v
	}
	panels := make([]Value, P)
	for j := 0; j < P; j++ {
		v, _ := ShapeVal(panelSh, []Value{Float64Val(-1.0 + 0.02*float64(j)), Float64Val(0.2 * math.Sin(0.19*float64(j)+0.3))})
		panels[j] = v
	}
	modesA, _ := TypedArrayVal(modes, modeSh)
	panelsA, _ := TypedArrayVal(panels, panelSh)

	fwdPlan, err := LowerLayKernel(c, km["spectrumEnergy"])
	if err != nil {
		t.Fatalf("LowerLayKernel(spectrumEnergy): %v", err)
	}
	runScalaLay4Backends(t, fwdPlan, []map[string]int{{"M": M, "P": P}}, [][]Value{{modesA, panelsA, Float64Val(0.1)}}, 1e-9, 1e-9)

	vjpPlan, err := LowerLayKernel(c, km["spectrumEnergy.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(spectrumEnergy.vjp): %v", err)
	}
	ckVJP, err := CompileLayPlan(vjpPlan, TargetMetal, "spectrumEnergy_vjp")
	if err != nil {
		t.Fatalf("CompileLayPlan(vjp, TargetMetal): %v", err)
	}
	if !strings.Contains(ckVJP.Source, "_tiled(") {
		t.Fatalf("expected transposed VJP reduce2d to emit _tiled Metal kernel")
	}
	runScalaLay4Backends(t, vjpPlan, []map[string]int{{"M": M, "P": P}}, [][]Value{{modesA, panelsA, Float64Val(0.1), Float64Val(1.0)}}, 1e-8, 1e-8)

	// 2. Verify Swift 6 & Web/ObjC Metal bindings emit `_tiled` kernels cleanly:
	swPkg, err := CompileSwiftModule(c, CompileSwiftOptions{ModuleStructName: "TiledGradTest"})
	if err != nil {
		t.Fatalf("CompileSwiftModule: %v", err)
	}
	if !strings.Contains(swPkg.MetalSource, "_tiled(") || !strings.Contains(swPkg.SwiftSource, "_nGroupsM") {
		t.Fatalf("CompileSwiftModule missing tiled reduce2d Metal/Swift emission")
	}
	webPkg, err := CompileWebBundle([]*ast.Corpus{c}, CompileWebOptions{BundleName: "TiledGradTest"})
	if err != nil {
		t.Fatalf("CompileWebBundle: %v", err)
	}
	if !strings.Contains(webPkg.MetalSource, "_tiled(") || !strings.Contains(webPkg.RegistryObjCSource, "_nGroupsM") {
		t.Fatalf("CompileWebBundle missing tiled reduce2d Metal/ObjC emission")
	}
}

func TestMetalReduce2DTiledReviewRegressions(t *testing.T) {
	InitLamPrimitives()

	src := `
package tiled_regressions

case class ScaleCfg(a: F64, b: F64)
case class MaskedSrc(active: Bool, invD: F64)
case class NonDiffTag(flag: Bool, idx: I32)

val CFG: ScaleCfg = ScaleCfg(1.25d + 0.05d, 0.5d * 1.5d)

// Regression #1: both OuterView and InnerView reference a non-array module const.
kernel def sharedConstViews[M, P](xs: Buf[F64, M], ys: Buf[F64, P]): Buf[F64, M] = {
  val ox = xs.view.map { x => x * CFG.a + CFG.b }
  val iy = ys.view.map { y => y * CFG.a - CFG.b }
  ox.reduce2d(iy, 0.0d) { (x, y) => x * y }
}

// Regression #2a: mapped inner struct with masked faulting field (select).
kernel def maskedInnerFault[M, P](xs: Buf[F64, M], flags: Buf[Bool, P], denoms: Buf[F64, P]): Buf[F64, M] = {
  val mapped = View.zip(flags, denoms).map { p => MaskedSrc(p._1, 1.0d / p._2) }
  xs.reduce2d(mapped, 0.0d) { (x, s) => select(s.active, x * s.invD, 0.0d) }
}

// Regression #2b: mapped outer struct with masked faulting field (select).
kernel def maskedOuterFault[M, P](flags: Buf[Bool, M], denoms: Buf[F64, M], ys: Buf[F64, P]): Buf[F64, M] = {
  val mapped = View.zip(flags, denoms).map { p => MaskedSrc(p._1, 1.0d / p._2) }
  mapped.reduce2d(ys, 0.0d) { (s, y) => select(s.active, s.invD * y, 0.0d) }
}

// Regression #2c: mapped inner struct with unused faulting field.
kernel def unusedInnerFault[M, P](xs: Buf[F64, M], flags: Buf[Bool, P], denoms: Buf[F64, P]): Buf[F64, M] = {
  val mapped = View.zip(flags, denoms).map { p => MaskedSrc(p._1, 1.0d / p._2) }
  xs.reduce2d(mapped, 0.0d) { (x, s) => select(s.active, x, 0.0d) }
}

// Regression #3: @grad kernel with non-differentiable composite struct (ZeroCot cotangent leaves).
@grad
kernel def nonDiffTagGrad[M, P](tags: Buf[NonDiffTag, M], ys: Buf[F64, P]): F64 = {
  val rows = tags.reduce2d(ys, 0.0d) { (t, y) =>
    select(t.flag, y * y, y)
  }
  rows.view.sum
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	km := c.KernelMap()

	// 1. Shared module const across OuterView + InnerView: compile + execute on all 4 backends + Swift/Web.
	planConst, err := LowerLayKernel(c, km["sharedConstViews"])
	if err != nil {
		t.Fatalf("LowerLayKernel(sharedConstViews): %v", err)
	}
	mkF64 := func(n int, base float64) Value {
		vs := make([]Value, n)
		for i := range vs {
			vs[i] = Float64Val(base + 0.03*float64(i))
		}
		a, _ := TypedArrayVal(vs, ScalarShape(KindFloat64))
		return a
	}
	runScalaLay4Backends(t, planConst,
		[]map[string]int{{"M": 65, "P": 70}, {"M": 7, "P": 300}},
		[][]Value{{mkF64(65, 0.2), mkF64(70, -0.4)}, {mkF64(7, 0.2), mkF64(300, -0.4)}},
		1e-9, 1e-9)

	// 2a. Masked faulting inner field: `(false, 0.0)` must NOT fault across single-pass, Split-K, and tiny-M `_p1`!
	planMaskIn, err := LowerLayKernel(c, km["maskedInnerFault"])
	if err != nil {
		t.Fatalf("LowerLayKernel(maskedInnerFault): %v", err)
	}
	mkMaskCase := func(M, P int, faultActive bool) (map[string]int, []Value) {
		fl := make([]Value, P)
		dn := make([]Value, P)
		for j := 0; j < P; j++ {
			if j == P-1 {
				fl[j] = BoolVal(faultActive)
				dn[j] = Float64Val(0.0)
			} else {
				fl[j] = BoolVal(j%2 == 0)
				dn[j] = Float64Val(1.0 + 0.1*float64(j))
			}
		}
		flA, _ := TypedArrayVal(fl, ScalarShape(KindBool))
		dnA, _ := TypedArrayVal(dn, ScalarShape(KindFloat64))
		return map[string]int{"M": M, "P": P}, []Value{mkF64(M, 0.5), flA, dnA}
	}
	// Masked `(false, 0.0)` -> FaultNone + exact value parity across single-pass, multi-pass Split-K, and tiny-M `_p1`:
	var maskDims []map[string]int
	var maskIns [][]Value
	for _, mp := range [][2]int{{17, 30}, {65, 70}, {5, 280}} {
		dm, ins := mkMaskCase(mp[0], mp[1], false)
		maskDims = append(maskDims, dm)
		maskIns = append(maskIns, ins)
	}
	runScalaLay4Backends(t, planMaskIn, maskDims, maskIns, 1e-9, 1e-9)
	// Unmasked `(true, 0.0)` -> MUST report FaultDivZero across all 4 backends:
	dmFault, insFault := mkMaskCase(65, 70, true)
	assertScalaLayFault4Backends(t, planMaskIn, dmFault, insFault, FaultDivZero)

	// 2b. Masked faulting outer field: `(false, 0.0)` must NOT fault; `(true, 0.0)` MUST report FaultDivZero:
	planMaskOut, err := LowerLayKernel(c, km["maskedOuterFault"])
	if err != nil {
		t.Fatalf("LowerLayKernel(maskedOuterFault): %v", err)
	}
	mkOuterMaskCase := func(M, P int, faultActive bool) (map[string]int, []Value) {
		fl := make([]Value, M)
		dn := make([]Value, M)
		for i := 0; i < M; i++ {
			if i == M-1 {
				fl[i] = BoolVal(faultActive)
				dn[i] = Float64Val(0.0)
			} else {
				fl[i] = BoolVal(i%2 == 0)
				dn[i] = Float64Val(1.0 + 0.1*float64(i))
			}
		}
		flA, _ := TypedArrayVal(fl, ScalarShape(KindBool))
		dnA, _ := TypedArrayVal(dn, ScalarShape(KindFloat64))
		return map[string]int{"M": M, "P": P}, []Value{flA, dnA, mkF64(P, 0.5)}
	}
	dmOM, insOM := mkOuterMaskCase(65, 70, false)
	runScalaLay4Backends(t, planMaskOut, []map[string]int{dmOM}, [][]Value{insOM}, 1e-9, 1e-9)
	dmOMF, insOMF := mkOuterMaskCase(65, 70, true)
	assertScalaLayFault4Backends(t, planMaskOut, dmOMF, insOMF, FaultDivZero)

	// 2c. Unused faulting inner field (`(true, 0.0)` with `invD` never referenced in body) -> FaultNone!
	planUnusedIn, err := LowerLayKernel(c, km["unusedInnerFault"])
	if err != nil {
		t.Fatalf("LowerLayKernel(unusedInnerFault): %v", err)
	}
	dmUI, insUI := mkMaskCase(65, 70, true)
	runScalaLay4Backends(t, planUnusedIn, []map[string]int{dmUI}, [][]Value{insUI}, 1e-9, 1e-9)

	// 3a. @grad with non-differentiable composite struct (ZeroCot cotangent leaves):
	planNDVJP, err := LowerLayKernel(c, km["nonDiffTagGrad.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(nonDiffTagGrad.vjp): %v", err)
	}
	sm := c.ShapeMap()
	tagSh, _ := ConstructNominalShape(sm, sm["NonDiffTag"], []Shape{ScalarShape(KindBool), ScalarShape(KindInt)})
	tags := make([]Value, 65)
	for i := range tags {
		sv, _ := ShapeVal(tagSh, []Value{BoolVal(i%3 != 0), IntVal(int32(i))})
		tags[i] = sv
	}
	tagsA, _ := TypedArrayVal(tags, tagSh)
	runScalaLay4Backends(t, planNDVJP,
		[]map[string]int{{"M": 65, "P": 70}},
		[][]Value{{tagsA, mkF64(70, 0.2), Float64Val(1.0)}},
		1e-9, 1e-9)

	// 3b. Direct unit check that composite zero-byte shapes (`(ZeroCot, ZeroCot)` and all-`ZeroCot` struct)
	//     preserve their `KindPair`/`KindShape` wrapper AND per-leaf `FaultExpr` through `unpackWorkStructToSym`:
	zc := ScalarShape(KindZeroCot)
	zcPair := PairShape(zc, zc)
	pairKinds, _ := FlattenLayValueLeaves(zcPair, "w")
	unpPair := unpackWorkStructToSym("", zcPair, pairKinds, nil)
	if unpPair.Kind != KindPair || unpPair.Left == nil || unpPair.Right == nil ||
		unpPair.Left.Kind != KindZeroCot || unpPair.Right.Kind != KindZeroCot {
		t.Fatalf("unpackWorkStructToSym lost KindPair wrapper on (ZeroCot, ZeroCot): %+v", unpPair)
	}
	unpPairFlt := unpackWorkStructToSym("_m_val", zcPair, pairKinds, []bool{true, false})
	if unpPairFlt.Left.FaultExpr != "_m_val.f0" || unpPairFlt.Right.FaultExpr != "" {
		t.Fatalf("unpackWorkStructToSym lost ZeroCot leaf FaultExpr: left=%q right=%q",
			unpPairFlt.Left.FaultExpr, unpPairFlt.Right.FaultExpr)
	}
	_, fltDecl, _, fltBytes, _ := emitPackedMetalWorkStructWithFaults(zcPair, "zc_pair", []bool{true, false})
	if fltBytes != 4 || !strings.Contains(fltDecl, "uint f0;") {
		t.Fatalf("expected 4-byte fault-carrying work struct for faulting (ZeroCot, ZeroCot), got bytes=%d decl=%s", fltBytes, fltDecl)
	}

	// 4. Verify Swift 6 & Web/ObjC codegen compile cleanly on ALL regression kernels (including shared const):
	if _, err := CompileSwiftModule(c, CompileSwiftOptions{ModuleStructName: "TiledRegressions"}); err != nil {
		t.Fatalf("CompileSwiftModule(regressions): %v", err)
	}
	if _, err := CompileWebBundle([]*ast.Corpus{c}, CompileWebOptions{BundleName: "TiledRegressions"}); err != nil {
		t.Fatalf("CompileWebBundle(regressions): %v", err)
	}
}
