package lam

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func parseTestProblemsJSON(t *testing.T, raw string) []LamProblem {
	t.Helper()
	var probs []LamProblem
	if err := json.Unmarshal([]byte(raw), &probs); err != nil {
		t.Fatalf("unmarshal problems json: %v", err)
	}
	return probs
}

func TestPR12ReviewRegressions(t *testing.T) {
	backend := activeGradBackend()

	// 1. Comment #1: Scalar & generic `[T: Float]` custom `grad` overrides must fire at every transitive call site
	// (direct call, through another `@grad def`, inside `view.map { ... }.sum`, and monomorphized `[T: Float]`).
	t.Run("scalar_custom_override_transitive", func(t *testing.T) {
		tmpDir := t.TempDir()
		laySrc := `
package po

@grad
def sq(x: F64, y: F64): F64 = x * x * y

grad sq {
  opaque type Tape = (F64, F64)
  case class Grad(x: F64, y: F64)
  def fwd(x: F64, y: F64): (F64, Tape) = (x * x * y, (x, y))
  def bwd(tape: Tape, dOut: F64): Grad =
    Grad(x = 3.0 * (2.0 * tape._1 * tape._2 * dOut), y = tape._1 * tape._1 * dOut)
}

@grad
def mid(x: F64, y: F64): F64 = sq(x, y)

@grad
def gsq[T: Float](x: T, y: T): T = x * x * y

grad gsq[T: Float] {
  opaque type Tape = (T, T)
  case class Grad(x: T, y: T)
  def fwd(x: T, y: T): (T, Tape) = (x * x * y, (x, y))
  def bwd(tape: Tape, dOut: T): Grad =
    Grad(x = (3.0 * 2.0) * tape._1 * tape._2 * dOut, y = tape._1 * tape._1 * dOut)
}

@grad
kernel def direct(x: F64, y: F64): F64 = sq(x, y)

@grad
kernel def throughMid(x: F64, y: F64): F64 = mid(x, y)

@grad
kernel def inViewMapSum[N](xs: Buf[F64, N], y: F64): F64 =
  xs.view.map { x => sq(x, y) }.sum

@grad
kernel def genF64(x: F64, y: F64): F64 = gsq(x, y)

@grad
kernel def genF32(x: F32, y: F32): F32 = gsq(x, y)
`
		layPath := writeScalaPackageFiles(t, tmpDir, "po", "", laySrc)
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		if err := SynthesizeScalaCorpusGrads(c); err != nil {
			t.Fatalf("SynthesizeScalaCorpusGrads: %v", err)
		}
		probs := parseTestProblemsJSON(t, `[
			{"id": "direct.vjp", "tests": [{"in": [0.7, -0.4, 1.0], "out": {"x": -1.68, "y": 0.49}}]},
			{"id": "throughMid.vjp", "tests": [{"in": [0.7, -0.4, 1.0], "out": {"x": -1.68, "y": 0.49}}]},
			{"id": "inViewMapSum.vjp", "tests": [{"in": [[0.7, -0.5], -0.4, 1.0], "out": {"xs": [-1.68, 1.2], "y": 0.74}}]},
			{"id": "genF64.vjp", "tests": [{"in": [0.7, -0.4, 1.0], "out": {"x": -1.68, "y": 0.49}}]},
			{"id": "genF32.vjp", "tests": [{"in": [0.75, -0.5, 1.0], "out": {"x": -2.25, "y": 0.5625}}]}
		]`)
		if _, err := VerifyLamCorpus(c, probs, false, backend); err != nil {
			t.Fatalf("VerifyLamCorpus failed (override was not invoked transitively): %v", err)
		}

		// And `VerifyLamCorpusGrad` on `direct` must now FAIL because `direct` invokes the deliberately 3x wrong override!
		cReload, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatal(err)
		}
		gradProbs := parseTestProblemsJSON(t, `[
			{"id": "direct", "tests": [{"in": [0.7, -0.4], "out": -0.196}]}
		]`)
		if _, gErr := VerifyLamCorpusGrad(cReload, gradProbs, false, "c"); gErr == nil {
			t.Fatalf("expected VerifyLamCorpusGrad(direct) to catch 3x wrong custom override, but it passed")
		}
	})

	// 2. Comment #2: Guarded `select` must not fault in scalar `.fwd`/`.bwd` or stage `.fwd`/`.bwd`/`.vjp`.
	t.Run("guarded_select_scalar_and_stage", func(t *testing.T) {
		tmpDir := t.TempDir()
		laySrc := `
package gsel

@grad
def pot(x: F64, y: F64): F64 = select(x > 0.0, x.sqrt * y, y * y * x)

@grad
kernel def kpot(x: F64, y: F64): F64 = pot(x, y)

case class PotSplitOut(v: F64, gx: F64, gy: F64)

kernel def callPotSplit(x: F64, y: F64): PotSplitOut = {
  val (v, tape) = pot.fwd(x, y)
  val g = pot.bwd(tape, 1.0)
  PotSplitOut(v, g.x, g.y)
}

@grad
kernel def stageSel[N](xs: Buf[F64, N], y: F64): F64 = {
  val s = xs.view.sum
  select(s > 0.0, s.sqrt * y, y * y * s)
}
`
		layPath := writeScalaPackageFiles(t, tmpDir, "gsel", "", laySrc)
		cCheck, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		if err := SynthesizeScalaCorpusGrads(cCheck); err != nil {
			t.Fatalf("SynthesizeScalaCorpusGrads: %v", err)
		}
		primalProbs := parseTestProblemsJSON(t, `[
			{"id": "kpot", "tests": [
				{"in": [-0.7, 0.4], "out": -0.112},
				{"in": [0.64, 0.5], "out": 0.4}
			]},
			{"id": "callPotSplit", "tests": [
				{"in": [-0.7, 0.4], "out": {"v": -0.112, "gx": 0.16, "gy": -0.56}},
				{"in": [0.64, 0.5], "out": {"v": 0.4, "gx": 0.3125, "gy": 0.8}}
			]},
			{"id": "stageSel", "tests": [
				{"in": [[-1.0, -3.0], 0.4], "out": -0.64},
				{"in": [[1.0, 3.0], 0.5], "out": 1.0}
			]}
		]`)
		if _, err := VerifyLamCorpus(cCheck, primalProbs, false, backend); err != nil {
			t.Fatalf("VerifyLamCorpus(guarded select): %v", err)
		}

		cGrad, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := VerifyLamCorpusGrad(cGrad, primalProbs, false, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(guarded select): %v", err)
		}
	})

	// 3. Comment #3: `@grad` stage `if` whose branch uses dimension `N` (including `N.toF64` and `0 until N`).
	t.Run("stage_if_using_dim_N", func(t *testing.T) {
		tmpDir := t.TempDir()
		laySrc := `
package po

@grad
kernel def dimIf[N](u: Buf[F64, N], s: F64, b: Bool): F64 =
  if (b) u.view.map { x => x * x * s / N.toF64 }.sum else s * s

@grad
kernel def rangeIf[N](u: Buf[F64, N], s: F64, b: Bool): Buf[F64, N] =
  if (b) (0 until N).zip(u.view).map { t => t._2 * s + t._1.toF64 }.toBuf else u.view.map { x => x * s * s }.toBuf
`
		layPath := writeScalaPackageFiles(t, tmpDir, "po", "", laySrc)
		cCheck, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		probs := parseTestProblemsJSON(t, `[
			{"id": "dimIf", "tests": [
				{"in": [[2.0, 4.0], 0.5, true], "out": 5.0},
				{"in": [[2.0, 4.0], 0.5, false], "out": 0.25}
			]},
			{"id": "rangeIf", "tests": [
				{"in": [[2.0, 4.0], 0.5, true], "out": [1.0, 3.0]},
				{"in": [[2.0, 4.0], 0.5, false], "out": [0.5, 1.0]}
			]}
		]`)
		if _, err := VerifyLamCorpus(cCheck, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpus(dimIf): %v", err)
		}
		cGrad, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := VerifyLamCorpusGrad(cGrad, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(dimIf): %v", err)
		}
	})

	// 4. Comment #4 + top-level VM literal-dim `.bwd`: `Tape` holding `Buf[Dual2[P2], N]` and `Buf[F64, 4]`.
	t.Run("buf_dual2_concrete_struct_and_literal_dim_bwd", func(t *testing.T) {
		tmpDir := t.TempDir()
		lamSrc := `
package du

case class Dual2(v, d0, d1)
`
		laySrc := `
package du

case class P2(a: F64, b: F32)

@grad
kernel def kc[N](ds: Buf[Dual2[P2], N], s: F64): F64 =
  ds.view.map { d => d.v.a * d.d0.b.toF64 * s + d.d1.a * d.d1.a * d.v.a }.sum

@grad
kernel def lit(xs: Buf[F64, 4], g: F64): F64 =
  xs.view.map { t => t * t * g }.sum
`
		layPath := writeScalaPackageFiles(t, tmpDir, "du", lamSrc, laySrc)
		probs := parseTestProblemsJSON(t, `[
			{"id": "kc", "tests": [
				{
					"in": [[
						{"v": {"a": 1.5, "b": 0.5}, "d0": {"a": -0.3, "b": 0.25}, "d1": {"a": 0.4, "b": -0.2}},
						{"v": {"a": -0.8, "b": 0.75}, "d0": {"a": 0.6, "b": -0.5}, "d1": {"a": -0.5, "b": 0.1}}
					], 2.0],
					"out": 1.59
				}
			]},
			{"id": "lit", "tests": [
				{"in": [[1.0, -2.0, 0.5, 1.5], 0.8], "out": 6.0}
			]}
		]`)
		cCheck, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		if _, err := VerifyLamCorpus(cCheck, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpus(kc/lit): %v", err)
		}
		cGrad, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := VerifyLamCorpusGrad(cGrad, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(kc/lit): %v", err)
		}
	})

	// 5. Comment #5: Zip of zips must preserve tuple arity 2 in primal and AD (`t._1 * t._2._2` == `a * r`).
	t.Run("zip_of_zips_tuple_arity", func(t *testing.T) {
		tmpDir := t.TempDir()
		laySrc := `
package zz

@grad
kernel def zipZips[N](a: Buf[F64, N], p: Buf[F64, N], q: Buf[F64, N], r: Buf[F64, N]): Buf[F64, N] =
  a.view.zip(p.view.zip(q.view).zip(r.view)).map { t => t._1 * t._2._2 }.toBuf
`
		layPath := writeScalaPackageFiles(t, tmpDir, "zz", "", laySrc)
		probs := parseTestProblemsJSON(t, `[
			{"id": "zipZips", "tests": [
				{"in": [[2.0, 3.0], [5.0, 7.0], [11.0, 13.0], [17.0, 19.0]], "out": [34.0, 57.0]}
			]}
		]`)
		cCheck, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		if _, err := VerifyLamCorpus(cCheck, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpus(zipZips): %v", err)
		}
		cGrad, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := VerifyLamCorpusGrad(cGrad, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(zipZips): %v", err)
		}
	})

	// 6. Comment #6: Compiled backends (`c`, `c-emu`, `metal`) must execute `fwd` and `bwd`, catching broken `fwd`/`bwd` even when explicit `vjp` is right.
	t.Run("compiled_backends_check_fwd_bwd", func(t *testing.T) {
		if !HasCCompiler() {
			t.Skip("no C compiler")
		}
		tmpDir := t.TempDir()
		laySrc := `
package badsplit

@grad
kernel def f(x: F64, k: I32): F64 = x * x

grad f {
  opaque type Tape = F64
  case class Grad(x: F64)
  def fwd(x: F64, k: I32): (F64, Tape) = (x * x, x)
  def bwd(tape: Tape, dOut: F64): Grad = Grad(x = 5.0 * tape * dOut)
  def vjp(x: F64, k: I32)(dOut: F64): Grad = Grad(x = 2.0 * x * dOut)
}
`
		layPath := writeScalaPackageFiles(t, tmpDir, "badsplit", "", laySrc)
		probs := parseTestProblemsJSON(t, `[
			{"id": "f", "tests": [{"in": [0.75, 1], "out": 0.5625}]}
		]`)
		targets := []string{"c", "c-emu"}
		if HasMetalDevice() {
			targets = append(targets, "metal")
		}
		for _, bk := range targets {
			cGrad, err := ast.LoadCorpusFile(layPath)
			if err != nil {
				t.Fatal(err)
			}
			_, gErr := VerifyLamCorpusGrad(cGrad, probs, true, bk)
			if gErr == nil || !strings.Contains(gErr.Error(), "Bwd") {
				t.Fatalf("backend %q: expected VerifyLamCorpusGrad to reject wrong Bwd override, got: %v", bk, gErr)
			}
		}
	})

	// 7. Comment #7: Untested custom `grad` override (`tests: []` or `grad_skip: true`) must report `Skipped` (or missing-reason error), never `Passed`.
	t.Run("zero_test_and_grad_skip_override", func(t *testing.T) {
		if !HasCCompiler() {
			t.Skip("no C compiler")
		}
		tmpDir := t.TempDir()
		laySrc := `
package untest

@grad
def sq(x: F64): F64 = x * x

grad sq {
  opaque type Tape = F64
  case class Grad(x: F64)
  def fwd(x: F64): (F64, Tape) = (x * x, x)
  def bwd(tape: Tape, dOut: F64): Grad = Grad(x = 99.0 * tape * dOut)
}

kernel def k(x: F64): F64 = sq(x)
`
		layPath := writeScalaPackageFiles(t, tmpDir, "untest", "", laySrc)

		// Empty fixture list -> Skipped: true, Passed: 0
		cEmpty, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatal(err)
		}
		resEmpty, errEmpty := VerifyLamCorpusGrad(cEmpty, parseTestProblemsJSON(t, `[{"id": "sq", "tests": []}]`), false, "c")
		if errEmpty != nil {
			t.Fatalf("unexpected error on empty tests: %v", errEmpty)
		}
		foundSq := false
		for _, r := range resEmpty {
			if r.ProblemID == "sq" {
				foundSq = true
				if !r.Skipped || r.Passed != 0 {
					t.Fatalf("expected sq with 0 tests to be Skipped (Passed=0), got Skipped=%v Passed=%d", r.Skipped, r.Passed)
				}
			}
		}
		if !foundSq {
			t.Fatalf("missing sq result")
		}

		// `grad_skip: true` without `grad_skip_reason` -> error!
		cNoReason, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatal(err)
		}
		_, errNoReason := VerifyLamCorpusGrad(cNoReason, parseTestProblemsJSON(t, `[
			{"id": "sq", "tests": [{"in": [1.0], "out": 1.0, "grad_skip": true}]}
		]`), false, "c")
		if errNoReason == nil || !strings.Contains(errNoReason.Error(), "grad_skip_reason") {
			t.Fatalf("expected missing grad_skip_reason error, got: %v", errNoReason)
		}

		// `grad_skip: true` with `grad_skip_reason` -> Skipped: true!
		cWithReason, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatal(err)
		}
		resSkip, errSkip := VerifyLamCorpusGrad(cWithReason, parseTestProblemsJSON(t, `[
			{"id": "sq", "tests": [{"in": [1.0], "out": 1.0, "grad_skip": true, "grad_skip_reason": "non-smooth boundary"}]}
		]`), false, "c")
		if errSkip != nil {
			t.Fatalf("unexpected error on justified grad_skip: %v", errSkip)
		}
		for _, r := range resSkip {
			if r.ProblemID == "sq" && (!r.Skipped || r.SkipReason != "non-smooth boundary") {
				t.Fatalf("expected Skipped with reason, got %+v", r)
			}
		}
	})
}

func TestPR12SecondReviewRegressions(t *testing.T) {
	backend := activeGradBackend()
	t.Logf("HasMetalDevice=%v backend=%s", HasMetalDevice(), backend)

	// 1. Ordinary `if` gradient saving >= 3 tape slots + 3-tuple `@grad` parameters (scalar & stage) + parameter collision.
	t.Run("if_tape_3tuple_params_and_param_collision", func(t *testing.T) {
		tmpDir := t.TempDir()
		laySrc := `
package tupif

case class Mesh[M](cells: Buf[I32, M], w: Buf[F64, M])

@grad
kernel def h[N](x: Buf[F64, N], k: F64): F64 =
  x.view.map { e => if (e > 0.0) e * k * e else e * k }.sum

@grad
kernel def a2(p: (F64, F64, F64), x: F64): F64 =
  p._1 * p._2 * p._3 * x

@grad
kernel def a3[N](p: (Buf[F64, N], Buf[F64, N], Buf[F64, N]), x: F64): F64 =
  p._1.view.zip(p._2.view).zip(p._3.view).map { (ab, c) => (ab._1 * ab._2 + c) * x }.sum

@grad
kernel def collide[M](mesh: Mesh[M], mesh_w: Buf[F64, M]): F64 =
  mesh.w.view.zip(mesh_w.view).map { (a, b) => a * a + 3.0 * b }.sum
`
		layPath := writeScalaPackageFiles(t, tmpDir, "tupif", "", laySrc)
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		probs := parseTestProblemsJSON(t, `[
			{"id": "h", "tests": [
				{"in": [[-1.5, 2.0, -0.5, 3.0], 1.25], "out": 13.75}
			]},
			{"id": "a2", "tests": [
				{"in": [{"tuple": [2.0, 3.0, 4.0]}, 0.5], "out": 12.0}
			]},
			{"id": "a3", "tests": [
				{"in": [{"tuple": [[1.0, 2.0], [3.0, 4.0], [0.5, 1.5]]}, 2.0], "out": 26.0}
			]},
			{"id": "collide", "tests": [
				{"in": [{"cells": [0, 1], "w": [2.0, 3.0]}, [4.0, 5.0]], "out": 40.0}
			]}
		]`)
		if _, err := VerifyLamCorpus(c, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpus failed: %v", err)
		}
		if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad failed: %v", err)
		}
	})

	// 2. Host read of `Buf[Arr[F64, 2], N]` must produce non-zero exact gradient on all backends including Metal GPU.
	t.Run("host_read_buf_of_arr_metal_nonzero_grad", func(t *testing.T) {
		tmpDir := t.TempDir()
		laySrc := `
package bufarr

@grad
kernel def rd[N](xs: Buf[Arr[F64, 2], N], s: F64): F64 = {
  val a = xs(0)
  a(0) * s + a(1) * 2.0
}
`
		layPath := writeScalaPackageFiles(t, tmpDir, "bufarr", "", laySrc)
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile: %v", err)
		}
		probs := parseTestProblemsJSON(t, `[
			{"id": "rd", "tests": [
				{"in": [[[1.5, 0.25], [3.0, 4.0]], 2.1], "out": 3.65}
			]}
		]`)
		if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(rd) failed: %v", err)
		}
		if HasMetalDevice() {
			vjpPlan, err := LowerLayKernel(c, c.KernelMap()["rd.vjp"])
			if err != nil {
				t.Fatalf("LowerLayKernel(rd.vjp): %v", err)
			}
			a0, _ := ArrayVal([]Value{Float64Val(1.5), Float64Val(0.25)})
			a1, _ := ArrayVal([]Value{Float64Val(3.0), Float64Val(4.0)})
			xsVal, _ := ArrayVal([]Value{a0, a1})
			res, err := EvalCompiledLayBatchWithDims(vjpPlan, nil, [][]Value{{xsVal, Float64Val(2.1), Float64Val(1.0)}}, TargetMetal)
			if err != nil || res[0].Err != nil {
				t.Fatalf("EvalCompiledLayBatchWithDims(rd.vjp, TargetMetal): err=%v resErr=%v", err, res)
			}
			dxsArr := res[0].Val.Fields[0].Elems
			if len(dxsArr) != 2 ||
				math.Abs(dxsArr[0].Elems[0].AsF64()-2.1) > 1e-12 ||
				math.Abs(dxsArr[0].Elems[1].AsF64()-2.0) > 1e-12 ||
				math.Abs(dxsArr[1].Elems[0].AsF64()) > 1e-12 ||
				math.Abs(dxsArr[1].Elems[1].AsF64()) > 1e-12 {
				t.Fatalf("expected Metal rd.vjp d_xs = [[2.1, 2.0], [0, 0]], got %s", res[0].Val.String())
			}
		}
	})

	// 3. 7-link chained `select` compile time must stay linear (< 2.5s, typically < 0.2s) via guard expression memoization.
	t.Run("chained_select_compile_time", func(t *testing.T) {
		tmpDir := t.TempDir()
		laySrc := `
package chsel

@grad
kernel def chain7[N](xs: Buf[F64, N], y: F64, c: Bool, d: Bool): F64 = {
  val s0 = xs.view.sum
  val s1 = select(c, s0.sqrt, select(d, s0 * 2.0, y))
  val s2 = select(c, s1.sqrt, select(d, s1 * 2.0, y))
  val s3 = select(c, s2.sqrt, select(d, s2 * 2.0, y))
  val s4 = select(c, s3.sqrt, select(d, s3 * 2.0, y))
  val s5 = select(c, s4.sqrt, select(d, s4 * 2.0, y))
  val s6 = select(c, s5.sqrt, select(d, s5 * 2.0, y))
  select(c, s6.sqrt, select(d, s6 * 2.0, y))
}
`
		layPath := writeScalaPackageFiles(t, tmpDir, "chsel", "", laySrc)
		t0 := time.Now()
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(chain7): %v", err)
		}
		for _, sel := range []string{"chain7", "chain7.fwd", "chain7.bwd", "chain7.vjp"} {
			if _, err := LowerLayKernel(c, c.KernelMap()[sel]); err != nil {
				t.Fatalf("LowerLayKernel(%s): %v", sel, err)
			}
		}
		elapsed := time.Since(t0)
		if elapsed > 2500*time.Millisecond {
			t.Fatalf("7-link chained select took %v (expected < 2.5s)", elapsed)
		}
	})

	// 4. Guarded value also used in `&&` condition (`cnd`) + guarded value captured inside a closure or branch (`cap`, `br`, `sdiv`).
	t.Run("guarded_value_in_and_condition_and_closure_capture", func(t *testing.T) {
		tmpDir := t.TempDir()
		laySrc := `
package grdcnd

@grad
kernel def cnd[N](xs: Buf[F64, N], y: F64): F64 = {
  val s = xs.view.sum
  val r = s.sqrt
  select(s > 0.0 && r > 0.1, r * y, y)
}

@grad
kernel def cap[N](xs: Buf[F64, N], s: F64): F64 = {
  val r = s.sqrt
  val c = s > 0.0
  xs.view.map { x => select(c && x > -10.0, x * r, x) }.sum
}

@grad
kernel def br[N](xs: Buf[F64, N], y: F64): F64 = {
  val s = xs.view.sum
  val r = s.sqrt
  if (s > 0.0) xs.view.map { x => x * r + y }.sum else y * 2.0
}

@grad
kernel def sdiv(s: F64, y: F64): F64 = {
  val r = 1.0 / s
  if (s > 0.5) r * y else y * 3.0
}
`
		layPath := writeScalaPackageFiles(t, tmpDir, "grdcnd", "", laySrc)
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(grdcnd): %v", err)
		}
		probs := parseTestProblemsJSON(t, `[
			{"id": "cnd", "tests": [
				{"in": [[-0.5, -0.2], 0.4], "out": 0.4},
				{"in": [[0.5, 0.4], 0.4], "out": 0.3794733192202055}
			]},
			{"id": "cap", "tests": [
				{"in": [[1.5, 2.5], -0.8], "out": 4.0},
				{"in": [[1.5, 2.5], 0.64], "out": 3.2}
			]},
			{"id": "br", "tests": [
				{"in": [[-0.5, -0.2], 0.4], "out": 0.8},
				{"in": [[0.5, 0.4], 0.4], "out": 1.6538149682454624}
			]},
			{"id": "sdiv", "tests": [
				{"in": [0.0, 0.4], "out": 1.2},
				{"in": [2.0, 0.4], "out": 0.2}
			]}
		]`)
		if _, err := VerifyLamCorpus(c, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpus(grdcnd) failed: %v", err)
		}
		if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(grdcnd) failed: %v", err)
		}
	})

	// 5. `@grad def` with an `Arr[F64, K]` parameter (`Grad.dot` uses `Arr.zip` rather than `0 until K` View).
	t.Run("grad_def_with_arr_param_and_dot", func(t *testing.T) {
		tmpDir := t.TempDir()
		laySrc := `
package arrgrad

@grad
def arrs(a: Arr[F64, 3], s: F64): F64 = a(0) * s + a(1) * 2.0 + a(2) * 0.5

@grad
kernel def useArrs(a: Arr[F64, 3], s: F64): F64 = arrs(a, s)

kernel def checkDot(a: Arr[F64, 3], s: F64, da: Arr[F64, 3], ds: F64): F64 = {
  val g = arrs.vjp(a, s)(1.0)
  g.dot(da, ds)
}
`
		layPath := writeScalaPackageFiles(t, tmpDir, "arrgrad", "", laySrc)
		c, err := ast.LoadCorpusFile(layPath)
		if err != nil {
			t.Fatalf("LoadCorpusFile(arrgrad): %v", err)
		}
		probs := parseTestProblemsJSON(t, `[
			{"id": "useArrs", "tests": [
				{"in": [[1.5, 2.0, 4.0], 3.0], "out": 10.5}
			]},
			{"id": "checkDot", "tests": [
				{"in": [[1.5, 2.0, 4.0], 3.0, [0.1, 0.2, 0.4], 0.5], "out": 1.65}
			]}
		]`)
		if _, err := VerifyLamCorpus(c, probs, true, backend); err != nil {
			t.Fatalf("VerifyLamCorpus(arrgrad) failed: %v", err)
		}
		if _, err := VerifyLamCorpusGrad(c, probs[:1], true, backend); err != nil {
			t.Fatalf("VerifyLamCorpusGrad(arrgrad) failed: %v", err)
		}
	})
}

// A `select` (or nested `if`) inside one arm of a host `if` must not leak its arm-local condition into the guards of
// values defined outside the `if` (previously `unbound variable "ssa_h_*"` in the synthesized `fwd`).
func TestPR12SelectInsideHostIfArmGrad(t *testing.T) {
	layPath := writeScalaPackageFiles(t, t.TempDir(), "armguard", "", `
package armguard

@grad
kernel def selInElse[N](u: Buf[F64, N], s: F64, b: Bool): F64 =
  if (b) u.view.sum * s else {
    val c = s * 2.0
    select(c > 0.1, c.sqrt, s * u.view.sum)
  }

@grad
kernel def ifInThen[N](u: Buf[F64, N], s: F64, b: Bool): F64 = {
  val q = s * 2.0
  if (b) (if (q > 0.0) u.view.sum * q else u.view.map { x => x * x }.sum * q) else q
}
`)
	probs := parseTestProblemsJSON(t, `[
		{"id": "selInElse", "tests": [
			{"in": [[1.0, 2.5], 2.0, true], "out": 7.0},
			{"in": [[1.0, 2.5], 2.0, false], "out": 2.0},
			{"in": [[1.0, 2.5], -2.0, false], "out": -7.0}
		]},
		{"id": "ifInThen", "tests": [
			{"in": [[1.0, 2.5], 2.0, true], "out": 14.0},
			{"in": [[1.0, 2.5], -2.0, true], "out": -29.0},
			{"in": [[1.0, 2.5], 2.0, false], "out": 4.0}
		]}
	]`)
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatal(err)
	}
	backend := activeGradBackend()
	if _, err := VerifyLamCorpus(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpus: %v", err)
	}
	if _, err := VerifyLamCorpusGrad(c, probs, true, backend); err != nil {
		t.Fatalf("VerifyLamCorpusGrad: %v", err)
	}
}
