package lam

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestPR7ReviewRegressions(t *testing.T) {
	InitLamPrimitives()

	backend := "vm"
	if HasCCompiler() {
		backend = "c-emu"
	}
	if HasCCompiler() && HasMetalDevice() {
		backend = "all"
	}

	// 1. Duplicate host scalar returned in multiple output slots + keyword struct fields + parameter name collision + view .length:
	src1 := `
module PR7Misc

shape Kw {
    f32 half.
    f32 short.
    f32 device.
    f32 thread
}

shape Mesh [N] {
    f32[N] cells.
    f32 w
}

kernel dupScalar: f32[N] xs -> { f32[N]. f32. f32 } [
    | s |
    s := xs inject: 0.0 into: [ :a :b | a + b ].
    { xs collect: [ :x | x / s ]. s. s }
]

kernel kwFields: Kw[N] ks -> f32 [
    ks inject: 0.0 into: [ :acc :k | acc + k half + k short + k device + k thread ]
]

kernel paramCollide: Mesh[N] mesh mesh_w: f32 mesh_w -> f32 [
    ((mesh cells) inject: 0.0 into: [ :a :b | a + b ]) * (mesh w) + mesh_w
]

kernel lazyViewLen: i32[N] xs -> i32 [
    (xs shift3d: { 99. 99. 99 } by: { 1. 0. 0 } halo: #periodic) length
]
`
	c1, err := ast.ParseCorpusLay(src1)
	if err != nil {
		t.Fatalf("ParseCorpusLay(PR7Misc): %v", err)
	}
	var probs1 []LamProblem
	if err := json.Unmarshal([]byte(`[
		{"id":"dupScalar:","tests":[{"in":[[1.0,3.0]],"out":{"tuple":[[0.25,0.75],4.0,4.0]}}]},
		{"id":"kwFields:","tests":[{"in":[[{"half":1.0,"short":2.0,"device":3.0,"thread":4.0}]],"out":10.0}]},
		{"id":"paramCollide:mesh_w:","tests":[{"in":[{"cells":[1.0,2.0],"w":3.0},5.0],"out":14.0}]},
		{"id":"lazyViewLen:","tests":[{"in":[[10,0,20]],"out":3}]}
	]`), &probs1); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyLamCorpus(c1, probs1, true, "vm"); err != nil {
		t.Fatalf("VerifyLamCorpus(PR7Misc vm): %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(c1, probs1, true, "both"); err != nil {
			t.Fatalf("VerifyLamCorpus(PR7Misc both): %v", err)
		}
		if _, err := VerifyLamCorpus(c1, probs1, true, "c-emu"); err != nil {
			t.Fatalf("VerifyLamCorpus(PR7Misc c-emu): %v", err)
		}
	}
	// Ensure Metal codegen compiles Kw struct (`f_half`, `f_device`, `f_thread`) and >4096B `lam_bind_args`:
	for _, kd := range c1.Kernels {
		if _, err := CompileLayKernel(c1, kd, TargetMetal); err != nil {
			t.Fatalf("CompileLayKernel(%s, TargetMetal): %v", kd.Selector, err)
		}
	}

	cBigHost, err := ast.ParseCorpusLay(`
module PR7BigHost
kernel bigHost: f32[N] xs table: f32[1100] t -> f32[N] [
    xs collect: [ :x | x + (t at: 1099) ]
]
`)
	if err != nil {
		t.Fatal(err)
	}
	mkBig, err := CompileLayKernel(cBigHost, cBigHost.Kernels[0], TargetMetal)
	if err != nil {
		t.Fatalf("CompileLayKernel(bigHost, TargetMetal): %v", err)
	}
	if !strings.Contains(mkBig.HostDriver, "lam_bind_args(") {
		t.Fatalf("expected Metal HostDriver to use lam_bind_args for >4KB host struct fallback")
	}

	// 2. Selection `<=` tie-breaking + losing payload fault isolation + dynamic Arr OOB inside fold:
	src2 := `
module PR7Folds

kernel tieHighMax: f32[N] keys initKey: f32 ik -> { f32. i32 } [
    { keys. (keys length) iota } inject: { ik. -1 } into: [ :a :b |
        | ak ai bk bi |
        { ak. ai } := a.
        { bk. bi } := b.
        (ak <= bk) select: b else: a
    ]
]

kernel selPayloadFault: f32[N] ks den: f32[N] ds -> { f32. f32 } [
    { ks. ds } inject: { 0.0. 0.0 } into: [ :a :b |
        | ak ap bk bd |
        { ak. ap } := a.
        { bk. bd } := b.
        (bk > ak) select: { bk. 1.0 / bd } else: a
    ]
]

kernel dynArrFoldOOB: i32[N] xs a: f32 a b: f32 b -> f32 [
    | arr |
    arr := 2 iota collect: [ :k | (k = 0) select: a else: b ].
    xs inject: 0.0 into: [ :acc :i | acc + (arr at: i) ]
]
`
	c2, err := ast.ParseCorpusLay(src2)
	if err != nil {
		t.Fatalf("ParseCorpusLay(PR7Folds): %v", err)
	}
	var probs2 []LamProblem
	if err := json.Unmarshal([]byte(`[
		{"id":"tieHighMax:initKey:","tests":[
			{"in":[[1.0,3.0,3.0,2.0],-1.0],"out":{"tuple":[3.0,2]}},
			{"in":[[1.0,3.0,3.0,2.0],3.0],"out":{"tuple":[3.0,2]}}
		]},
		{"id":"selPayloadFault:den:","tests":[
			{"in":[[3.0,2.0],[2.0,0.0]],"out":{"tuple":[3.0,0.5]}},
			{"in":[[2.0,3.0],[2.0,0.0]],"fault":"FAULT_DIV_ZERO"}
		]},
		{"id":"dynArrFoldOOB:a:b:","tests":[
			{"in":[[0,1],1.0,2.0],"out":3.0},
			{"in":[[0,5],1.0,2.0],"fault":"FAULT_OOB"}
		]}
	]`), &probs2); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyLamCorpus(c2, probs2, true, "vm"); err != nil {
		t.Fatalf("VerifyLamCorpus(PR7Folds vm): %v", err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpus(c2, probs2, true, "both"); err != nil {
			t.Fatalf("VerifyLamCorpus(PR7Folds both): %v", err)
		}
		if _, err := VerifyLamCorpus(c2, probs2, true, "c-emu"); err != nil {
			t.Fatalf("VerifyLamCorpus(PR7Folds c-emu): %v", err)
		}
	}

	// 3. Hand-written VJP ignoring `dOut` (or hardcoding 0.734375) MUST fail `VerifyLamCorpusGrad`:
	if HasCCompiler() {
		cBadDOut, err := ast.ParseCorpusLay(`
module PR7BadDOut
shape SqGrad [N] { f64[N] x }
kernel sqSum: f64[N] x -> f64 [
    (x collect: [ :a | a * a ]) inject: 0.0 f64 into: [ :s :v | s + v ]
]
kernel sqSum: f64[N] x vjp: f64 dOut -> SqGrad[N] [
    SqGrad x: (x collect: [ :a | a * (2.0 f64) ])
]
`)
		if err != nil {
			t.Fatal(err)
		}
		var probsBad []LamProblem
		if err := json.Unmarshal([]byte(`[{"id":"sqSum:","tests":[{"in":[[1.0,2.0,3.0]],"out":14.0}]}]`), &probsBad); err != nil {
			t.Fatal(err)
		}
		if _, err := VerifyLamCorpusGrad(cBadDOut, probsBad, true, "c"); err == nil {
			t.Fatalf("expected VerifyLamCorpusGrad to reject VJP that ignores dOut")
		}

		cConstSeed, err := ast.ParseCorpusLay(`
module PR7ConstSeed
shape SqGrad [N] { f64[N] x }
kernel sqSum: f64[N] x -> f64 [
    (x collect: [ :a | a * a ]) inject: 0.0 f64 into: [ :s :v | s + v ]
]
kernel sqSum: f64[N] x vjp: f64 dOut -> SqGrad[N] [
    SqGrad x: (x collect: [ :a | a * (2.0 f64) * (0.734375 f64) ])
]
`)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := VerifyLamCorpusGrad(cConstSeed, probsBad, true, "both"); err == nil || !strings.Contains(err.Error(), "non-linear in dOut") {
			t.Fatalf("expected VerifyLamCorpusGrad linearity probe to reject hardcoded seed VJP, got: %v", err)
		}
	}

	// 4. Filtered max fold AD, host `iota` fold reading `x at: i` AD, and host read from active `Buf[Arr[F64,2], N]` AD:
	srcAD := `
module PR7AD

Idx := 3 iota.
Weights := 3 iota collect: [ :k | (k f64) + (1.0 f64) ].

kernel filtMax: f64[N] x -> f64 [
    x inject: 0.0 f64 into: [ :a :b |
        (b > (0.0 f64)) ifTrue: [
            ((b sqrt) > a) select: (b sqrt) else: a
        ] ifFalse: [ a ]
    ]
]

kernel hostFoldConstAt: f64[N] x -> f64 [
    Weights inject: 0.0 f64 into: [ :a :y |
        | z |
        z := x at: 0.
        a + (y * z)
    ]
]

kernel hostFoldDynAt: f64[N] x -> f64 [
    Idx inject: 0.0 f64 into: [ :a :i |
        a + ((x at: i) * (x at: i))
    ]
]

kernel hostAtArr: f64[N][2] x idx: i32 i -> f64 [
    | p p0 |
    p := x at: i.
    p0 := x at: 0.
    (p at: 1) * (p0 at: 1)
]
`
	cAD, err := ast.ParseCorpusLay(srcAD)
	if err != nil {
		t.Fatalf("ParseCorpusLay(PR7AD): %v", err)
	}
	for _, kd := range append([]ast.KernelDecl(nil), cAD.Kernels...) {
		gr, err := DifferentiateTarget(cAD, "kernel."+kd.Selector, GradOptions{})
		if err != nil {
			t.Fatalf("DifferentiateTarget(%s): %v", kd.Selector, err)
		}
		cAD.Shapes = append(cAD.Shapes, gr.GradShapeDecl)
		cAD.Kernels = append(cAD.Kernels, *gr.VJPKernel)
	}
	var probsAD []LamProblem
	if err := json.Unmarshal([]byte(`[
		{"id":"filtMax:","tests":[{"in":[[0.5,-1.25,2.0,0.75]],"out":1.4142135623730951}]},
		{"id":"hostFoldConstAt:","tests":[{"in":[[2.5,1.0,4.0]],"out":15.0}]},
		{"id":"hostFoldDynAt:","tests":[{"in":[[1.5,-2.0,0.5,9.0]],"out":6.5}]},
		{"id":"hostAtArr:idx:","tests":[{"in":[[[1.0,2.0],[3.0,4.0],[5.0,6.0]],2],"out":12.0}]}
	]`), &probsAD); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyLamCorpus(cAD, probsAD, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(PR7AD [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(cAD, probsAD, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(PR7AD [%s]): %v", backend, err)
		}
	}
}

func TestPR7SecondReviewRegressions(t *testing.T) {
	InitLamPrimitives()

	backend := "vm"
	if HasCCompiler() {
		backend = "c-emu"
	}
	if HasCCompiler() && HasMetalDevice() {
		backend = "all"
	}

	// 1. Negated comparison tie-breaking, wide Arr[F32, 39] selection fold on Metal, zipped shift3d dim fault, and short-circuit `acc && pred(x)`:
	srcPrimal := `
module PR7SecondPrimal

kernel negLeMax: f32[N] keys -> { f32. i32 } [
    { keys. (keys length) iota } inject: { -1.0. -1 } into: [ :a :b |
        | ak ai bk bi |
        { ak. ai } := a.
        { bk. bi } := b.
        ((bk <= ak) not) select: b else: a
    ]
]

kernel negLtMax: f32[N] keys -> { f32. i32 } [
    { keys. (keys length) iota } inject: { -1.0. -1 } into: [ :a :b |
        | ak ai bk bi |
        { ak. ai } := a.
        { bk. bi } := b.
        ((bk < ak) not) select: b else: a
    ]
]

kernel wideSel39: f32[N] keys -> { f32. f32[39] } [
    | z39 |
    z39 := 39 iota collect: [ :k | 0.0 ].
    keys inject: { -1000.0. z39 } into: [ :a :x |
        | ak ap cand |
        { ak. ap } := a.
        cand := 39 iota collect: [ :k | x + (k f32) ].
        (x > ak) ifTrue: [ { x. cand } ] ifFalse: [ a ]
    ]
]

kernel zipShiftDimFault: f32[N] xs dimX: i32 d -> f32[N] [
    { xs shift3d: { d. 1. 1 } by: { 1. 0. 0 } halo: #zero. xs } collect: [ :p |
        | a b |
        { a. b } := p.
        b
    ]
]

kernel shortCircuitAnd: i32[N] xs initB: bool ib -> bool [
    xs inject: ib into: [ :a :b | a & ((10 / b) > 1) ]
]

kernel shortCircuitIfAnd: i32[N] xs -> bool [
    xs inject: true into: [ :a :b | a ifTrue: [ (10 / b) > 1 ] ifFalse: [ false ] ]
]
`
	cPrimal, err := ast.ParseCorpusLay(srcPrimal)
	if err != nil {
		t.Fatalf("ParseCorpusLay(PR7SecondPrimal): %v", err)
	}
	want39 := make([]float64, 39)
	for k := 0; k < 39; k++ {
		want39[k] = 7.0 + float64(k)
	}
	want39JSON, _ := json.Marshal(want39)
	var probsPrimal []LamProblem
	if err := json.Unmarshal([]byte(`[
		{"id":"negLeMax:","tests":[{"in":[[1.0,3.0,3.0,2.0]],"out":{"tuple":[3.0,1]}}]},
		{"id":"negLtMax:","tests":[{"in":[[1.0,3.0,3.0,2.0]],"out":{"tuple":[3.0,2]}}]},
		{"id":"wideSel39:","tests":[{"in":[[2.0,7.0,4.0]],"out":{"tuple":[7.0,`+string(want39JSON)+`]}}]},
		{"id":"zipShiftDimFault:dimX:","tests":[
			{"in":[[1.0,2.0,3.0],3],"out":[1.0,2.0,3.0]},
			{"in":[[1.0,2.0,3.0],5],"fault":"FAULT_OOB"}
		]},
		{"id":"shortCircuitAnd:initB:","tests":[
			{"in":[[100,0,2],true],"out":false},
			{"in":[[0,2],false],"out":false},
			{"in":[[2,0,100],true],"fault":"FAULT_DIV_ZERO"}
		]},
		{"id":"shortCircuitIfAnd:","tests":[
			{"in":[[100,0,2]],"out":false},
			{"in":[[2,0,100]],"fault":"FAULT_DIV_ZERO"}
		]}
	]`), &probsPrimal); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyLamCorpus(cPrimal, probsPrimal, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(PR7SecondPrimal [%s]): %v", backend, err)
	}

	// 2. Linearity probe must also run on `-backend c-emu` without VM:
	if HasCCompiler() {
		cConstSeed, err := ast.ParseCorpusLay(`
module PR7ConstSeedCEmu
shape SqGrad [N] { f64[N] x }
kernel sqSum: f64[N] x -> f64 [
    (x collect: [ :a | a * a ]) inject: 0.0 f64 into: [ :s :v | s + v ]
]
kernel sqSum: f64[N] x vjp: f64 dOut -> SqGrad[N] [
    SqGrad x: (x collect: [ :a | a * (2.0 f64) * (0.734375 f64) ])
]
`)
		if err != nil {
			t.Fatal(err)
		}
		var probsBad []LamProblem
		if err := json.Unmarshal([]byte(`[{"id":"sqSum:","tests":[{"in":[[1.0,2.0,3.0]],"out":14.0}]}]`), &probsBad); err != nil {
			t.Fatal(err)
		}
		if _, err := VerifyLamCorpusGrad(cConstSeed, probsBad, true, "c-emu"); err == nil || !strings.Contains(err.Error(), "non-linear in dOut") {
			t.Fatalf("expected VerifyLamCorpusGrad(c-emu) linearity probe to reject hardcoded seed VJP, got: %v", err)
		}
	}

	// 3. Selection VJP with losing fault, parameter name-collision AD, host fold with active-buffer condition, Arr.map, and 33-element Arr.foldLeft:
	srcAD := `
module PR7SecondAD

shape Mesh [N] {
    f64[N] cells.
    f64 w
}

Idx3 := 3 iota.
Idx2 := 2 iota.
Idx33 := 33 iota.

kernel selLoseGrad: f64[N] x y: f64[N] y -> { f64. f64 } [
    { x. y } inject: { 0.0 f64. 0.0 f64 } into: [ :a :b |
        | ak ap bx by |
        { ak. ap } := a.
        { bx. by } := b.
        (bx > ak) select: { bx. (1.0 f64) / by } else: a
    ]
]

kernel paramCollideGrad: Mesh[N] mesh mesh_w: f64 mesh_w -> f64 [
    (((mesh cells) inject: 0.0 f64 into: [ :a :b | a + (b * b) ]) * (mesh w)) + (mesh_w * mesh_w)
]

kernel hostCondBufAt: f64[N] x -> f64 [
    Idx3 inject: 0.0 f64 into: [ :a :i |
        a + (((x at: i) > (1.0 f64)) ifTrue: [ (x at: i) * (x at: i) ] ifFalse: [ 0.0 f64 ])
    ]
]

kernel hostMapBufAt: f64[N] x -> f64[2] [
    Idx2 collect: [ :i | (x at: i) * (x at: i) ]
]

kernel hostFold33BufAt: f64[N] x -> f64 [
    Idx33 inject: 0.0 f64 into: [ :a :i |
        a + ((x at: (i % 3)) * (x at: (i % 3)))
    ]
]
`
	cAD, err := ast.ParseCorpusLay(srcAD)
	if err != nil {
		t.Fatalf("ParseCorpusLay(PR7SecondAD): %v", err)
	}
	for _, kd := range append([]ast.KernelDecl(nil), cAD.Kernels...) {
		gr, err := DifferentiateTarget(cAD, "kernel."+kd.Selector, GradOptions{Split: true})
		if err != nil {
			t.Fatalf("DifferentiateTarget(%s): %v", kd.Selector, err)
		}
		cAD.Shapes = append(cAD.Shapes, gr.GradShapeDecl)
		if gr.TapeShapeDecl != nil {
			cAD.Shapes = append(cAD.Shapes, *gr.TapeShapeDecl)
		}
		cAD.Kernels = append(cAD.Kernels, *gr.VJPKernel)
		if gr.FwdKernel != nil && gr.BwdKernel != nil {
			cAD.Kernels = append(cAD.Kernels, *gr.FwdKernel, *gr.BwdKernel)
		}
	}
	if _, err := ast.ParseCorpusLay(ast.FormatCorpus(cAD)); err != nil {
		t.Fatalf("re-parse synthesized PR7SecondAD corpus failed: %v", err)
	}
	var probsAD []LamProblem
	if err := json.Unmarshal([]byte(`[
		{"id":"selLoseGrad:y:","tests":[{"in":[[3.0,2.0],[2.0,0.0]],"out":{"tuple":[3.0,0.5]}}]},
		{"id":"paramCollideGrad:mesh_w:","tests":[{"in":[{"cells":[1.5,2.0],"w":3.0},2.5],"out":25.0}]},
		{"id":"hostCondBufAt:","tests":[{"in":[[0.5,2.0,3.0]],"out":13.0}]},
		{"id":"hostMapBufAt:","tests":[{"in":[[1.5,-2.0,4.0]],"out":[2.25,4.0]}]},
		{"id":"hostFold33BufAt:","tests":[{"in":[[1.0,2.0,3.0]],"out":154.0}]}
	]`), &probsAD); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyLamCorpus(cAD, probsAD, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(PR7SecondAD [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(cAD, probsAD, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(PR7SecondAD [%s]): %v", backend, err)
		}
	}
}
