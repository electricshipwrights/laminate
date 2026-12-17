package lam

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestPR7ReviewRegressions(t *testing.T) {
	InitLamPrimitives()

	backend := activeGradBackend()

	// 1. Duplicate host scalar returned in multiple output slots + keyword struct fields + parameter name collision + view .size:
	src1 := `
package pr7misc

case class Kw(half: F32, short: F32, device: F32, thread: F32)

case class Mesh[N](cells: Buf[F32, N], w: F32)

kernel def dupScalar[N](xs: Buf[F32, N]): (Buf[F32, N], F32, F32) = {
  val s = xs.view.fold(0.0f) { (a, b) => a + b }
  (xs.view.map { x => x / s }.toBuf, s, s)
}

kernel def kwFields[N](ks: Buf[Kw, N]): F32 =
  ks.view.fold(0.0f) { (acc, k) => acc + k.half + k.short + k.device + k.thread }

kernel def paramCollide[N](mesh: Mesh[N], mesh_w: F32): F32 =
  mesh.cells.view.fold(0.0f) { (a, b) => a + b } * mesh.w + mesh_w

kernel def lazyViewLen[N](xs: Buf[I32, N]): I32 =
  xs.view.shift3d((99, 99, 99), (1, 0, 0), Halo.Periodic).size
`
	c1, err := ast.ParseScalaLay(src1)
	if err != nil {
		t.Fatalf("ParseScalaLay(pr7misc): %v", err)
	}
	var probs1 []LamProblem
	if err := json.Unmarshal([]byte(`[
		{"id":"dupScalar","tests":[{"in":[[1.0,3.0]],"out":{"tuple":[[0.25,0.75],4.0,4.0]}}]},
		{"id":"kwFields","tests":[{"in":[[{"half":1.0,"short":2.0,"device":3.0,"thread":4.0}]],"out":10.0}]},
		{"id":"paramCollide","tests":[{"in":[{"cells":[1.0,2.0],"w":3.0},5.0],"out":14.0}]},
		{"id":"lazyViewLen","tests":[{"in":[[10,0,20]],"out":3}]}
	]`), &probs1); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyLamCorpus(c1, probs1, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(pr7misc [%s]): %v", backend, err)
	}
	// Ensure Metal codegen compiles Kw struct (`f_half`, `f_device`, `f_thread`) and >4096B `lam_bind_args`:
	for _, kd := range c1.Kernels {
		if _, err := CompileLayKernel(c1, kd, TargetMetal); err != nil {
			t.Fatalf("CompileLayKernel(%s, TargetMetal): %v", kd.Selector, err)
		}
	}

	cBigHost, err := ast.ParseScalaLay(`
package pr7bighost

kernel def bigHost[N](xs: Buf[F32, N], t: Arr[F32, 1100]): Buf[F32, N] =
  xs.view.map { x => x + t(1099) }.toBuf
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
package pr7folds

kernel def tieHighMax[N](keys: Buf[F32, N], ik: F32): (F32, I32) =
  keys.view.zip(0 until N).fold((ik, -1)) { (a, b) =>
    val (ak, ai) = a
    val (bk, bi) = b
    select(ak <= bk, b, a)
  }

kernel def selPayloadFault[N](ks: Buf[F32, N], ds: Buf[F32, N]): (F32, F32) =
  ks.view.zip(ds.view).fold((0.0f, 0.0f)) { (a, b) =>
    val (ak, ap) = a
    val (bk, bd) = b
    select(bk > ak, (bk, 1.0f / bd), a)
  }

kernel def dynArrFoldOOB[N](xs: Buf[I32, N], a: F32, b: F32): F32 = {
  val arr = Arr(a, b)
  xs.view.fold(0.0f) { (acc, i) => acc + arr(i) }
}
`
	c2, err := ast.ParseScalaLay(src2)
	if err != nil {
		t.Fatalf("ParseScalaLay(pr7folds): %v", err)
	}
	var probs2 []LamProblem
	if err := json.Unmarshal([]byte(`[
		{"id":"tieHighMax","tests":[
			{"in":[[1.0,3.0,3.0,2.0],-1.0],"out":{"tuple":[3.0,2]}},
			{"in":[[1.0,3.0,3.0,2.0],3.0],"out":{"tuple":[3.0,2]}}
		]},
		{"id":"selPayloadFault","tests":[
			{"in":[[3.0,2.0],[2.0,0.0]],"out":{"tuple":[3.0,0.5]}},
			{"in":[[2.0,3.0],[2.0,0.0]],"fault":"FAULT_DIV_ZERO"}
		]},
		{"id":"dynArrFoldOOB","tests":[
			{"in":[[0,1],1.0,2.0],"out":3.0},
			{"in":[[0,5],1.0,2.0],"fault":"FAULT_OOB"}
		]}
	]`), &probs2); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyLamCorpus(c2, probs2, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(pr7folds [%s]): %v", backend, err)
	}

	// 3. Hand-written custom `grad` override ignoring `dOut` (or hardcoding 0.734375) MUST fail `VerifyLamCorpusGrad`:
	if HasCCompiler() {
		cBadDOut, err := ast.ParseScalaLay(`
package pr7baddout

@grad
kernel def sqSum[N](x: Buf[F64, N]): F64 =
  x.view.map { a => a * a }.sum

grad sqSum[N] {
  opaque type Tape = Buf[F64, N]
  case class Grad(x: Buf[F64, N])
  def fwd(x: Buf[F64, N]): (F64, Tape) = (x.view.map { a => a * a }.sum, x)
  def bwd(tape: Tape, dOut: F64): Grad = Grad(x = tape.view.map { a => a * 2.0 }.toBuf)
}
`)
		if err != nil {
			t.Fatal(err)
		}
		var probsBad []LamProblem
		if err := json.Unmarshal([]byte(`[{"id":"sqSum","tests":[{"in":[[1.0,2.0,3.0]],"out":14.0}]}]`), &probsBad); err != nil {
			t.Fatal(err)
		}
		if _, err := VerifyLamCorpusGrad(cBadDOut, probsBad, true, "c"); err == nil {
			t.Fatalf("expected VerifyLamCorpusGrad to reject VJP that ignores dOut")
		}

		cConstSeed, err := ast.ParseScalaLay(`
package pr7constseed

@grad
kernel def sqSum[N](x: Buf[F64, N]): F64 =
  x.view.map { a => a * a }.sum

grad sqSum[N] {
  opaque type Tape = Buf[F64, N]
  case class Grad(x: Buf[F64, N])
  def fwd(x: Buf[F64, N]): (F64, Tape) = (x.view.map { a => a * a }.sum, x)
  def bwd(tape: Tape, dOut: F64): Grad = Grad(x = tape.view.map { a => a * 2.0 * 0.734375 }.toBuf)
}
`)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := VerifyLamCorpusGrad(cConstSeed, probsBad, true, "both"); err == nil || !strings.Contains(err.Error(), "non-linear in dOut") {
			t.Fatalf("expected VerifyLamCorpusGrad linearity probe to reject hardcoded seed VJP, got: %v", err)
		}
	}

	// 4. Filtered max fold AD, host `Arr` fold reading `x(i)` AD, and host read from active `Buf[Arr[F64, 2], N]` AD:
	srcAD := `
package pr7ad

val Idx: Arr[I32, 3] = Arr(0, 1, 2)
val Weights: Arr[F64, 3] = Arr(1.0d, 2.0d, 3.0d)

@grad
kernel def filtMax[N](x: Buf[F64, N]): F64 =
  x.view.fold(0.0d) { (a, b) =>
    if (b > 0.0d) select(b.sqrt > a, b.sqrt, a) else a
  }

@grad
kernel def hostFoldConstAt[N](x: Buf[F64, N]): F64 =
  Weights.foldLeft(0.0d) { (a, y) =>
    val z = x(0)
    a + y * z
  }

@grad
kernel def hostFoldDynAt[N](x: Buf[F64, N]): F64 =
  Idx.foldLeft(0.0d) { (a, i) =>
    a + x(i) * x(i)
  }

@grad
kernel def hostAtArr[N](x: Buf[Arr[F64, 2], N], i: I32): F64 = {
  val p = x(i)
  val p0 = x(0)
  p(1) * p0(1)
}
`
	cAD, err := ast.ParseScalaLay(srcAD)
	if err != nil {
		t.Fatalf("ParseScalaLay(pr7ad): %v", err)
	}
	var probsAD []LamProblem
	if err := json.Unmarshal([]byte(`[
		{"id":"filtMax","tests":[{"in":[[0.5,-1.25,2.0,0.75]],"out":1.4142135623730951}]},
		{"id":"hostFoldConstAt","tests":[{"in":[[2.5,1.0,4.0]],"out":15.0}]},
		{"id":"hostFoldDynAt","tests":[{"in":[[1.5,-2.0,0.5,9.0]],"out":6.5}]},
		{"id":"hostAtArr","tests":[{"in":[[[1.0,2.0],[3.0,4.0],[5.0,6.0]],2],"out":12.0}]}
	]`), &probsAD); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyLamCorpus(cAD.Clone(), probsAD, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(pr7ad [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(cAD, probsAD, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(pr7ad [%s]): %v", backend, err)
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
package pr7secondprimal

val Idx39: Arr[I32, 39] = Arr(
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
  13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
  26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38
)

kernel def negLeMax[N](keys: Buf[F32, N]): (F32, I32) =
  keys.view.zip(0 until N).fold((-1.0f, -1)) { (a, b) =>
    val (ak, ai) = a
    val (bk, bi) = b
    select(!(bk <= ak), (bk, bi), (ak, ai))
  }

kernel def negLtMax[N](keys: Buf[F32, N]): (F32, I32) =
  keys.view.zip(0 until N).fold((-1.0f, -1)) { (a, b) =>
    val (ak, ai) = a
    val (bk, bi) = b
    select(!(bk < ak), (bk, bi), (ak, ai))
  }

kernel def wideSel39[N](keys: Buf[F32, N]): (F32, Arr[F32, 39]) = {
  val z39 = Idx39.map { k => 0.0f }
  keys.view.fold((-1000.0f, z39)) { (a, x) =>
    val (ak, _) = a
    val cand = Idx39.map { k => x + k.toF32 }
    if (x > ak) (x, cand) else a
  }
}

kernel def zipShiftDimFault[N](xs: Buf[F32, N], d: I32): Buf[F32, N] =
  xs.view.shift3d((d, 1, 1), (1, 0, 0), Halo.Zero).zip(xs.view).map { p =>
    val (_, b) = p
    b
  }.toBuf

kernel def shortCircuitAnd[N](xs: Buf[I32, N], ib: Bool): Bool =
  xs.view.fold(ib) { (a, b) => a && ((10 / b) > 1) }

kernel def shortCircuitIfAnd[N](xs: Buf[I32, N]): Bool =
  xs.view.fold(true) { (a, b) => if (a) (10 / b) > 1 else false }
`
	cPrimal, err := ast.ParseScalaLay(srcPrimal)
	if err != nil {
		t.Fatalf("ParseScalaLay(pr7secondprimal): %v", err)
	}
	want39 := make([]float64, 39)
	for k := 0; k < 39; k++ {
		want39[k] = 7.0 + float64(k)
	}
	want39JSON, _ := json.Marshal(want39)
	var probsPrimal []LamProblem
	if err := json.Unmarshal([]byte(`[
		{"id":"negLeMax","tests":[{"in":[[1.0,3.0,3.0,2.0]],"out":{"tuple":[3.0,1]}}]},
		{"id":"negLtMax","tests":[{"in":[[1.0,3.0,3.0,2.0]],"out":{"tuple":[3.0,2]}}]},
		{"id":"wideSel39","tests":[{"in":[[2.0,7.0,4.0]],"out":{"tuple":[7.0,`+string(want39JSON)+`]}}]},
		{"id":"zipShiftDimFault","tests":[
			{"in":[[1.0,2.0,3.0],3],"out":[1.0,2.0,3.0]},
			{"in":[[1.0,2.0,3.0],5],"fault":"FAULT_OOB"}
		]},
		{"id":"shortCircuitAnd","tests":[
			{"in":[[100,0,2],true],"out":false},
			{"in":[[0,2],false],"out":false},
			{"in":[[2,0,100],true],"fault":"FAULT_DIV_ZERO"}
		]},
		{"id":"shortCircuitIfAnd","tests":[
			{"in":[[100,0,2]],"out":false},
			{"in":[[2,0,100]],"fault":"FAULT_DIV_ZERO"}
		]}
	]`), &probsPrimal); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyLamCorpus(cPrimal, probsPrimal, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(pr7secondprimal [%s]): %v", backend, err)
	}

	// 2. Linearity probe must also run on `-backend c-emu` without VM:
	if HasCCompiler() {
		cConstSeed, err := ast.ParseScalaLay(`
package pr7constseed

@grad
kernel def sqSum[N](x: Buf[F64, N]): F64 =
  x.view.map { a => a * a }.fold(0.0) { (s, v) => s + v }

grad sqSum[N] {
  opaque type Tape = Buf[F64, N]
  case class Grad(x: Buf[F64, N])
  def fwd(x: Buf[F64, N]): (F64, Tape) =
    (x.view.map { a => a * a }.fold(0.0) { (s, v) => s + v }, x)
  def bwd(tape: Tape, dOut: F64): Grad =
    Grad(x = tape.view.map { a => a * 2.0 * 0.734375 }.toBuf)
  def vjp(x: Buf[F64, N])(dOut: F64): Grad =
    Grad(x = x.view.map { a => a * 2.0 * 0.734375 }.toBuf)
}
`)
		if err != nil {
			t.Fatal(err)
		}
		var probsBad []LamProblem
		if err := json.Unmarshal([]byte(`[{"id":"sqSum","tests":[{"in":[[1.0,2.0,3.0]],"out":14.0}]}]`), &probsBad); err != nil {
			t.Fatal(err)
		}
		if _, err := VerifyLamCorpusGrad(cConstSeed, probsBad, true, "c-emu"); err == nil || !strings.Contains(err.Error(), "non-linear in dOut") {
			t.Fatalf("expected VerifyLamCorpusGrad(c-emu) linearity probe to reject hardcoded seed VJP, got: %v", err)
		}
	}

	// 3. Selection VJP with losing fault, parameter name-collision AD, host fold with active-buffer condition, Arr.map, and 33-element Arr.foldLeft:
	srcAD := `
package pr7secondad

case class Mesh[N](cells: Buf[F64, N], w: F64)

val Idx3: Arr[I32, 3] = Arr(0, 1, 2)
val Idx2: Arr[I32, 2] = Arr(0, 1)
val Idx33: Arr[I32, 33] = Arr(
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
  11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
  22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32
)

@grad
kernel def selLoseGrad[N](x: Buf[F64, N], y: Buf[F64, N]): (F64, F64) =
  x.view.zip(y.view).fold((0.0, 0.0)) { (a, b) =>
    val (ak, _) = a
    val (bx, by) = b
    select(bx > ak, (bx, 1.0 / by), a)
  }

@grad
kernel def paramCollideGrad[N](mesh: Mesh[N], mesh_w: F64): F64 =
  mesh.cells.view.fold(0.0) { (a, b) => a + b * b } * mesh.w + mesh_w * mesh_w

@grad
kernel def hostCondBufAt[N](x: Buf[F64, N]): F64 =
  Idx3.foldLeft(0.0) { (a, i) =>
    a + (if (x(i) > 1.0) x(i) * x(i) else 0.0)
  }

@grad
kernel def hostMapBufAt[N](x: Buf[F64, N]): Arr[F64, 2] =
  Idx2.map { i => x(i) * x(i) }

@grad
kernel def hostFold33BufAt[N](x: Buf[F64, N]): F64 =
  Idx33.foldLeft(0.0) { (a, i) =>
    a + x(i % 3) * x(i % 3)
  }
`
	cAD, err := ast.ParseScalaLay(srcAD)
	if err != nil {
		t.Fatalf("ParseScalaLay(pr7secondad): %v", err)
	}
	if err := SynthesizeScalaCorpusGrads(cAD); err != nil {
		t.Fatalf("SynthesizeScalaCorpusGrads(pr7secondad): %v", err)
	}
	var probsAD []LamProblem
	if err := json.Unmarshal([]byte(`[
		{"id":"selLoseGrad","tests":[{"in":[[3.0,2.0],[2.0,0.0]],"out":{"tuple":[3.0,0.5]}}]},
		{"id":"paramCollideGrad","tests":[{"in":[{"cells":[1.5,2.0],"w":3.0},2.5],"out":25.0}]},
		{"id":"hostCondBufAt","tests":[{"in":[[0.5,2.0,3.0]],"out":13.0}]},
		{"id":"hostMapBufAt","tests":[{"in":[[1.5,-2.0,4.0]],"out":[2.25,4.0]}]},
		{"id":"hostFold33BufAt","tests":[{"in":[[1.0,2.0,3.0]],"out":154.0}]}
	]`), &probsAD); err != nil {
		t.Fatal(err)
	}
	if _, err := VerifyLamCorpus(cAD, probsAD, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus(pr7secondad [%s]): %v", backend, err)
	}
	if HasCCompiler() {
		if _, err := VerifyLamCorpusGrad(cAD, probsAD, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(pr7secondad [%s]): %v", backend, err)
		}
	}
}
