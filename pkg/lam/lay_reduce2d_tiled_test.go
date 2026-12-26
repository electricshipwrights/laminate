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
	//    - single-pass tiled: (1, 1), (7, 17), (16, 63), (63, 64), (64, 65), (65, 255), (129, 130)
	//    - multi-pass tiled Split-K: (16, 257), (33, 513), (65, 600)
	//    - tiny-M fallback Split-K: (5, 300), (15, 513)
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

	// 3. Test F32 View.map + View.zip tiled + Split-K + tiny-M regimes:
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

	// 1. Medium-wide struct: 40 F64 fields = 320 bytes -> 64*320 = 20480 > 16384 -> scales TILE_P to 32!
	// 2. Arr[F64, 4] inside inner element -> shapeContainsArray == true -> clean fallback to Split-K!
	var medFields, medSum []string
	for i := 0; i < 40; i++ {
		medFields = append(medFields, "f"+string(rune('a'+i/26))+string(rune('a'+i%26))+": F64")
		medSum = append(medSum, "s.f"+string(rune('a'+i/26))+string(rune('a'+i%26)))
	}
	src := "package tiled_wide_test\n\n" +
		"case class MedElem(" + strings.Join(medFields, ", ") + ")\n\n" +
		"kernel def medReduce[M, P](xs: Buf[F64, M], ys: Buf[MedElem, P]): Buf[F64, M] = {\n" +
		"  xs.reduce2d(ys, 0.0d) { (x, s) => x * (" + medSum[0] + " + " + medSum[39] + ") }\n" +
		"}\n\n" +
		"kernel def arrFallback[M, P](xs: Buf[F64, M], ys: Buf[Arr[F64, 4], P]): Buf[F64, M] = {\n" +
		"  xs.reduce2d(ys, 0.0d) { (x, a) => x * (a(0) + a(3)) }\n" +
		"}\n"

	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	km := c.KernelMap()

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

	// Execute arrFallback across all 4 backends to verify fallback parity:
	xs := make([]Value, 20)
	for i := range xs {
		xs[i] = Float64Val(0.5 + 0.1*float64(i))
	}
	arrSh := ArrayShape(4, ScalarShape(KindFloat64))
	ys := make([]Value, 30)
	for j := range ys {
		els := []Value{Float64Val(float64(j)), Float64Val(0), Float64Val(0), Float64Val(0.25 * float64(j))}
		av, _ := TypedArrayVal(els, ScalarShape(KindFloat64))
		ys[j] = av
	}
	xsA, _ := TypedArrayVal(xs, ScalarShape(KindFloat64))
	ysA, _ := TypedArrayVal(ys, arrSh)
	runScalaLay4Backends(t, planArr, []map[string]int{{"M": 20, "P": 30}}, [][]Value{{xsA, ysA}}, 1e-10, 1e-10)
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
