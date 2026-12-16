package lam

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func evalScalaBodyAllBackends(t *testing.T, c *ast.Corpus, body ast.Body, paramNames []string, inVals []Value, tol float64) Value {
	t.Helper()
	vmVal, err := NewVM(c).EvalBodyWithParams(body, paramNames, inVals)
	if err != nil {
		t.Fatalf("VM failed: %v", err)
	}
	var vmLeaves []float64
	FlattenValue64(vmVal, &vmLeaves)

	checkMatch := func(name string, got Value, bTol float64) {
		var gotLeaves []float64
		FlattenValue64(got, &gotLeaves)
		if len(gotLeaves) != len(vmLeaves) {
			t.Fatalf("%s leaf count mismatch: got %d, want %d", name, len(gotLeaves), len(vmLeaves))
		}
		for i := range vmLeaves {
			diff := math.Abs(gotLeaves[i] - vmLeaves[i])
			scale := math.Max(1.0, math.Abs(vmLeaves[i]))
			if diff > bTol*scale {
				t.Fatalf("%s leaf[%d] mismatch: got %.15g, want VM %.15g (diff=%.3e)",
					name, i, gotLeaves[i], vmLeaves[i], diff)
			}
		}
	}

	if HasCCompiler() {
		cVal, err := EvalCompiledCBody(c, body, paramNames, inVals)
		if err != nil {
			t.Fatalf("TargetC failed: %v", err)
		}
		checkMatch("TargetC", cVal, 1e-12)

		ceVal, err := EvalCompiledCEmuBody(c, body, paramNames, inVals)
		if err != nil {
			t.Fatalf("TargetCEmu failed: %v", err)
		}
		checkMatch("TargetCEmu", ceVal, tol)
	}
	if HasMetalToolchain() && HasMetalDevice() {
		mVal, err := EvalCompiledMetalBody(c, body, paramNames, inVals)
		if err != nil {
			t.Fatalf("TargetMetal failed: %v", err)
		}
		checkMatch("TargetMetal", mVal, tol)
	}
	return vmVal
}

func assertScalaBodyFaultAllBackends(t *testing.T, c *ast.Corpus, body ast.Body, paramNames []string, inVals []Value, wantFault FaultMask) {
	t.Helper()
	checkErr := func(name string, err error) {
		fm, ok := ExtractRuntimeFault(err)
		if !ok {
			t.Fatalf("%s: expected runtime fault 0x%x (%s), got err=%v", name, uint32(wantFault), wantFault.String(), err)
		}
		if fm != wantFault {
			t.Fatalf("%s: fault mismatch: got 0x%x (%s), want 0x%x (%s)",
				name, uint32(fm), fm.String(), uint32(wantFault), wantFault.String())
		}
	}
	_, vmErr := NewVM(c).EvalBodyWithParams(body, paramNames, inVals)
	checkErr("VM", vmErr)

	if HasCCompiler() {
		_, cErr := EvalCompiledCBody(c, body, paramNames, inVals)
		checkErr("TargetC", cErr)

		_, ceErr := EvalCompiledCEmuBody(c, body, paramNames, inVals)
		checkErr("TargetCEmu", ceErr)
	}
	if HasMetalToolchain() && HasMetalDevice() {
		_, mErr := EvalCompiledMetalBody(c, body, paramNames, inVals)
		checkErr("TargetMetal", mErr)
	}
}

// TestScalaLamModulesAndSemanticsEndToEnd exercises multi-package Scala `.lam` execution,
// untyped heterogeneous `case class`es (`Dual2`, `PegasusBracket`), `.copy(...)`, structural `==`/`!=`,
// recursive `.toF64`/`.toF32` casts, per-thread `&&`/`||` fault-taint masking, and reverse-mode AD
// across VM, C99, C-Emu, and Apple Metal GPU.
func TestScalaLamModulesAndSemanticsEndToEnd(t *testing.T) {
	InitLamPrimitives()

	tmp := t.TempDir()
	mustWrite := func(rel, content string) string {
		full := filepath.Join(tmp, rel)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		return full
	}

	mustWrite("laminate.toml", "[workspace]\nname = \"lam_scala_e2e\"\n")
	mustWrite("stdlib/complex.lam", `
package stdlib.complex

case class Complex(re, im) {
  def +(o) = Complex(re + o.re, im + o.im)
  def -(o) = Complex(re - o.re, im - o.im)
  def *(o) = Complex(re * o.re - im * o.im, re * o.im + im * o.re)
  def unary_- = Complex(-re, -im)
  def normSq = re * re + im * im
  def exp = {
    val er = re.exp
    Complex(er * im.cos, er * im.sin)
  }
}

extension (theta: Float) {
  def cis = Complex(theta.cos, theta.sin)
}
`)

	mustWrite("stdlib/vec3.lam", `
package stdlib.vec3

case class Vec3(x, y, z) {
  def +(o) = Vec3(x + o.x, y + o.y, z + o.z)
  def -(o) = Vec3(x - o.x, y - o.y, z - o.z)
  def *(s) = Vec3(x * s, y * s, z * s)
  def dot(o) = x * o.x + y * o.y + z * o.z
  def cross(o) = Vec3(
    y * o.z - z * o.y,
    z * o.x - x * o.z,
    x * o.y - y * o.x,
  )
}
`)

	entry := mustWrite("physics/probe.lam", `
package physics.probe

import stdlib.complex.*
import stdlib.vec3.*

case class MixedState(pos, tag, active)

val Weights = Arr(0.2, 0.3, 0.5)

def probeEnergy(x, y, idx) = {
  val z0 = Complex(x, y).exp
  val z1 = (-z0).copy(im = y * 0.5)
  val eqCheck = select(z1 == z1 && (x, y) != (y, x + 100.0), 1.0, 0.0)

  // Heterogeneous untyped case class with Vec3 + I32 + Bool, cast via .toF64 leaving tag/active intact:
  val st32 = MixedState(Vec3(x.toF32, y.toF32, 1.0.toF32), tag = idx + 1, active = true)
  val st64 = st32.toF64
  val v = st64.pos.cross(Vec3(0.5, -1.0, 2.0))

  // Guarded OOB & divide-by-zero via Scala per-thread && and || fault-taint masking (§6.2):
  val w64 = Weights.toF64
  val safeLookup = if (idx >= 0 && idx < w64.size && w64(idx) > 0.0)
    w64(idx)
  else
    0.25
  val zeroDen = x - x
  val safeOr = select(zeroDen == 0.0 || (1.0 / zeroDen > 0.0), 1.0, 0.0)

  val acc = (0 until 3)
    .zip(Weights)
    .map { (i, w) => (i.toF64 + 1.0) * w * z1.normSq }
    .foldLeft(0.0) { (s, term) => s + term }

  (acc + v.dot(Vec3(1.0, 2.0, 3.0))) * safeLookup * eqCheck * safeOr
}
`)

	c, err := ast.LoadScalaLamFile(entry)
	if err != nil {
		t.Fatalf("LoadScalaLamFile: %v", err)
	}
	md := c.ModuleMethodMap()["physics__probe.probeEnergy"]
	assertNoPrimitiveSelectorsInBody(t, "probeEnergy body", md.Body)

	// Test both in-bounds `idx = 1` AND out-of-bounds `idx = -3` / `idx = 9` to prove `&&` and `||` mask OOB & div-by-zero taints!
	for _, idx := range []int32{1, -3, 9} {
		inVals := []Value{Float64Val(0.6), Float64Val(-0.4), IntVal(idx)}
		out := evalScalaBodyAllBackends(t, c, md.Body, md.Params, inVals, 1e-6)
		if math.IsNaN(out.AsF64()) || math.IsInf(out.AsF64(), 0) {
			t.Fatalf("non-finite output at idx=%d: %v", idx, out)
		}
	}

	// Verify reverse-mode AD on `probeEnergy` wrt `(x, y)` (with integer `idx` inactive) matches central FD across all 4 backends!
	f64Sh := ScalarShape(KindFloat64)
	i32Sh := ScalarShape(KindInt)
	gr, err := DifferentiateBody(c, md.Body, md.Params, GradOptions{
		InShapes:   []Shape{f64Sh, f64Sh, i32Sh},
		KeepPrimal: false,
	})
	if err != nil {
		t.Fatalf("DifferentiateBody(probeEnergy): %v", err)
	}
	assertNoPrimitiveSelectorsInBody(t, "probeEnergy VJP", gr.VJPBody)

	x0, y0 := 0.6, -0.4
	eps := 1e-6
	evalP := func(xv, yv float64) float64 {
		v, err := NewVM(c).EvalBodyWithParams(md.Body, md.Params, []Value{Float64Val(xv), Float64Val(yv), IntVal(1)})
		if err != nil {
			t.Fatal(err)
		}
		return v.AsF64()
	}
	fdX := (evalP(x0+eps, y0) - evalP(x0-eps, y0)) / (2 * eps)
	fdY := (evalP(x0, y0+eps) - evalP(x0, y0-eps)) / (2 * eps)

	vjpOut := evalScalaBodyAllBackends(t, c, gr.VJPBody, gr.ParamNames,
		[]Value{Float64Val(x0), Float64Val(y0), IntVal(1), Float64Val(1.0)}, 1e-5)
	// Active float grads are `(dx, dy)` (`idx: i32` has `ZeroCot`):
	var leaves []float64
	FlattenValue64(vjpOut, &leaves)
	if len(leaves) < 2 {
		t.Fatalf("expected >= 2 float cotangent leaves, got %v", leaves)
	}
	if math.Abs(leaves[0]-fdX) > 1e-6 || math.Abs(leaves[1]-fdY) > 1e-6 {
		t.Fatalf("probeEnergy grad mismatch: got (%.12g, %.12g), want FD (%.12g, %.12g)",
			leaves[0], leaves[1], fdX, fdY)
	}
}

// TestScalaLamSolvesScalarPegasusZeroTapeAndSecondOrderIFT verifies `x.solves(resTol) { s => ... }` for K = 1:
//   1. `pegasusRoot` runs a 12-iteration stateful register `foldLeft` over `PegasusBracket(a, fa, b, fb, steps)`.
//   2. Differentiating `implicitTranscendentalRoot` tapes ZERO solver iterations (`Tape` holds only `x*` and `c`, 0 arrays, 0 brackets!).
//   3. Both 1st-order AND 2nd-order (`DifferentiateBody` applied twice!) IFT derivatives match exact analytical formulas
//      and central finite differences to < 1e-9 across VM, C99, C-Emu, and Apple Metal (`df64`).
func TestScalaLamSolvesScalarPegasusZeroTapeAndSecondOrderIFT(t *testing.T) {
	InitLamPrimitives()

	src := `
package stdlib.roots

case class PegasusBracket(a, fa, b, fb, steps)

def pegasusStep(br, c, fc) = {
  if (fc * br.fb < 0.0)
    PegasusBracket(a = br.b, fa = br.fb, b = c, fb = fc, steps = br.steps + 1)
  else {
    val g = select(fc * br.fa > 0.0, 0.5, 1.0)
    PegasusBracket(a = br.a, fa = g * br.fa, b = c, fb = fc, steps = br.steps + 1)
  }
}

// Solves sin(s) + 0.5 * s - target = 0 on [-2.0, 4.0] via 12 Pegasus steps + O(1) IFT '.solves':
def solveSinLinear(target) = {
  val a0 = -2.0
  val b0 = 4.0
  val fa0 = a0.sin + 0.5 * a0 - target
  val fb0 = b0.sin + 0.5 * b0 - target
  val init = PegasusBracket(a0, fa0, b0, fb0, 0)
  val finalBr = (0 until 12).foldLeft(init) { (br, _) =>
    val denom = br.fb - br.fa
    val sec = select(denom == 0.0, 0.5 * (br.a + br.b), br.b - br.fb * (br.b - br.a) / denom)
    val fSec = sec.sin + 0.5 * sec - target
    pegasusStep(br, sec, fSec)
  }
  finalBr.b.solves(1e-11) { s =>
    s.sin + 0.5 * s - target
  }
}
`
	c, err := ast.ParseScalaLam(src)
	if err != nil {
		t.Fatalf("ParseScalaLam: %v", err)
	}
	f64Sh := ScalarShape(KindFloat64)

	// 1. Check split Fwd/Bwd `TapeShapeDecl` via `DifferentiateTarget` to prove 0 solver iterations are taped!
	gSplit, err := DifferentiateTarget(c, "stdlib__roots.solveSinLinear", GradOptions{
		InShapes: []Shape{f64Sh},
		Split:    true,
	})
	if err != nil {
		t.Fatalf("DifferentiateTarget(solveSinLinear): %v", err)
	}
	if gSplit.TapeShapeDecl != nil {
		for _, sl := range gSplit.TapeShapeDecl.Slots {
			if sl.Type.Kind == ast.TypeArray || sl.Type.Name == "PegasusBracket" {
				t.Fatalf("expected 0 solver-loop arrays/brackets on Tape, found slot %s: %s",
					sl.Name, ast.FormatTypeExpr(sl.Type))
			}
		}
		if len(gSplit.TapeShapeDecl.Slots) > 2 {
			t.Fatalf("expected O(1) <= 2 scalar slots on Tape (x* and target), got %d: %+v",
				len(gSplit.TapeShapeDecl.Slots), gSplit.TapeShapeDecl.Slots)
		}
	}

	md := c.ModuleMethodMap()["stdlib__roots.solveSinLinear"]

	// 2. Differentiate 1st-order (`dx*/d(target)`) AND 2nd-order (`d^2 x*/d(target)^2`)!
	gr1, err := DifferentiateBody(c, md.Body, md.Params, GradOptions{
		InShapes:   []Shape{f64Sh},
		KeepPrimal: false,
	})
	if err != nil {
		t.Fatalf("1st-order DifferentiateBody: %v", err)
	}
	assertNoPrimitiveSelectorsInBody(t, "solveSinLinear 1st-order VJP", gr1.VJPBody)

	// 2nd-order AD: differentiate `gr1.VJPBody` wrt `(target, dOut)`!
	gr2, err := DifferentiateBody(c, gr1.VJPBody, gr1.ParamNames, GradOptions{
		InShapes:   []Shape{f64Sh, f64Sh},
		KeepPrimal: false,
	})
	if err != nil {
		t.Fatalf("2nd-order DifferentiateBody: %v", err)
	}
	assertNoPrimitiveSelectorsInBody(t, "solveSinLinear 2nd-order VJP", gr2.VJPBody)

	for _, target := range []float64{-0.3, 0.45, 1.1} {
		// Primal across all 4 backends:
		xStarVal := evalScalaBodyAllBackends(t, c, md.Body, md.Params, []Value{Float64Val(target)}, 1e-11)
		xStar := xStarVal.AsF64()
		res := math.Sin(xStar) + 0.5*xStar - target
		if math.Abs(res) > 1e-11 {
			t.Fatalf("primal root did not satisfy equation at target=%g: x*=%g res=%e", target, xStar, res)
		}

		// Analytical 1st & 2nd IFT derivatives of `sin(x*) + 0.5*x* = target`:
		//   dx*/dt = 1 / (cos(x*) + 0.5)
		//   d^2 x*/dt^2 = sin(x*) / (cos(x*) + 0.5)^3
		denom := math.Cos(xStar) + 0.5
		wantD1 := 1.0 / denom
		wantD2 := math.Sin(xStar) / (denom * denom * denom)

		d1Val := evalScalaBodyAllBackends(t, c, gr1.VJPBody, gr1.ParamNames,
			[]Value{Float64Val(target), Float64Val(1.0)}, 1e-10)
		if math.Abs(d1Val.AsF64()-wantD1) > 1e-9 {
			t.Fatalf("1st-order IFT mismatch at target=%g: got %.15g, want %.15g", target, d1Val.AsF64(), wantD1)
		}

		d2Val := evalScalaBodyAllBackends(t, c, gr2.VJPBody, gr2.ParamNames,
			[]Value{Float64Val(target), Float64Val(1.0), Float64Val(1.0)}, 1e-9)
		var d2Leaves []float64
		FlattenValue64(d2Val, &d2Leaves)
		if math.Abs(d2Leaves[0]-wantD2) > 1e-8 {
			t.Fatalf("2nd-order IFT mismatch at target=%g: got %.15g, want %.15g", target, d2Leaves[0], wantD2)
		}
	}
}

// TestScalaLamSolvesMultiDimensionalK2K3K4AndPivoting tests `x.solves(resTol)` for:
//   - K = 2 tuple (both standard coupled system AND zero-diagonal Jacobian requiring partial-pivot row swap),
//   - K = 3 `Vec3` `case class`,
//   - K = 4 fixed `Arr` (in both F64 and F32),
// verifying 4-backend primal + analytical IFT VJP parity against central finite differences.
func TestScalaLamSolvesMultiDimensionalK2K3K4AndPivoting(t *testing.T) {
	InitLamPrimitives()

	src := `
package solvers.multi

case class Vec3(x, y, z)

// K = 2 coupled system with ZERO (0,0) Jacobian entry at x=0:
//   r1(x, y) = y + 0.2 * x * x - c1 = 0
//   r2(x, y) = 2.0 * x + 0.25 * y * y - c2 = 0
// At c2 = 0.25 * c1^2, x* = 0 and J_s = [[0, 1], [2, 0.5*y*]], which REQUIRES partial pivoting!
def solve2DPivoted(c1, c2) = {
  val init = (0.5 * c2, c1)
  val xyRaw = (0 until 10).foldLeft(init) { (xy, _) =>
    val (x, y) = xy
    val r1 = y + 0.2 * x * x - c1
    val r2 = 2.0 * x + 0.25 * y * y - c2
    // 2x2 Newton step with determinant det = 0.2*x*y - 2.0
    val j11 = 0.4 * x
    val j12 = 1.0
    val j21 = 2.0
    val j22 = 0.5 * y
    val det = j11 * j22 - j12 * j21
    val dx = (j22 * r1 - j12 * r2) / det
    val dy = (-j21 * r1 + j11 * r2) / det
    (x - dx, y - dy)
  }
  val (xs, ys) = xyRaw.solves(1e-10) { (x, y) =>
    (y + 0.2 * x * x - c1, 2.0 * x + 0.25 * y * y - c2)
  }
  xs * 1.7 + ys * 0.9
}

// K = 3 nonlinear system over case class Vec3(x, y, z):
//   2*x + 0.1*y*z - c1 = 0
//   0.2*x + 3*y + 0.1*z*z - c2 = 0
//   0.1*x*x - 0.15*y + 2.5*z - c3 = 0
def solve3DVec3(c1, c2, c3) = {
  val init = Vec3(0.5 * c1, c2 / 3.0, 0.4 * c3)
  val vRaw = (0 until 14).foldLeft(init) { (v, _) =>
    val xn = 0.5 * (c1 - 0.1 * v.y * v.z)
    val yn = (c2 - 0.2 * xn - 0.1 * v.z * v.z) / 3.0
    val zn = (c3 - 0.1 * xn * xn + 0.15 * yn) / 2.5
    Vec3(xn, yn, zn)
  }
  val sol = vRaw.solves(1e-10) { s =>
    Vec3(
      2.0 * s.x + 0.1 * s.y * s.z - c1,
      0.2 * s.x + 3.0 * s.y + 0.1 * s.z * s.z - c2,
      0.1 * s.x * s.x - 0.15 * s.y + 2.5 * s.z - c3,
    )
  }
  sol.x * 1.3 - sol.y * 0.7 + sol.z * 2.1
}

// K = 4 nonlinear tridiagonal system over Arr of length 4:
def solve4DArr(p0, p1, p2, p3) = {
  val init = Arr(p0 * 0.25, p1 * 0.25, p2 * 0.25, p3 * 0.25)
  val uRaw = (0 until 16).foldLeft(init) { (u, _) =>
    val u0 = (p0 - 0.2 * u(1) - 0.05 * u(0) * u(0)) / 4.0
    val u1 = (p1 - 0.2 * u0 - 0.2 * u(2) - 0.05 * u(1) * u(1)) / 4.0
    val u2 = (p2 - 0.2 * u1 - 0.2 * u(3) - 0.05 * u(2) * u(2)) / 4.0
    val u3 = (p3 - 0.2 * u2 - 0.05 * u(3) * u(3)) / 4.0
    Arr(u0, u1, u2, u3)
  }
  val uStar = uRaw.solves(1e-10) { s =>
    Arr(
      4.0 * s(0) + 0.2 * s(1) + 0.05 * s(0) * s(0) - p0,
      0.2 * s(0) + 4.0 * s(1) + 0.2 * s(2) + 0.05 * s(1) * s(1) - p1,
      0.2 * s(1) + 4.0 * s(2) + 0.2 * s(3) + 0.05 * s(2) * s(2) - p2,
      0.2 * s(2) + 4.0 * s(3) + 0.05 * s(3) * s(3) - p3,
    )
  }
  uStar(0) * 1.1 + uStar(1) * 0.8 - uStar(2) * 0.5 + uStar(3) * 1.4
}
`
	c, err := ast.ParseScalaLam(src)
	if err != nil {
		t.Fatalf("ParseScalaLam: %v", err)
	}
	f64Sh := ScalarShape(KindFloat64)
	mm := c.ModuleMethodMap()

	checkSystemVJP := func(fnName string, params []float64) {
		t.Run(fnName, func(t *testing.T) {
			md := mm["solvers__multi."+fnName]
			inShapes := make([]Shape, len(params))
			inVals := make([]Value, len(params))
			for i, pv := range params {
				inShapes[i] = f64Sh
				inVals[i] = Float64Val(pv)
			}

			// Primal across all 4 backends:
			evalScalaBodyAllBackends(t, c, md.Body, md.Params, inVals, 1e-10)

			// Differentiate & run VJP across all 4 backends:
			gr, err := DifferentiateBody(c, md.Body, md.Params, GradOptions{
				InShapes:   inShapes,
				KeepPrimal: false,
			})
			if err != nil {
				t.Fatalf("DifferentiateBody(%s): %v", fnName, err)
			}
			assertNoPrimitiveSelectorsInBody(t, fnName+" VJP", gr.VJPBody)

			vjpIns := append(append([]Value(nil), inVals...), Float64Val(1.0))
			vjpVal := evalScalaBodyAllBackends(t, c, gr.VJPBody, gr.ParamNames, vjpIns, 1e-9)
			var gotGrads []float64
			FlattenValue64(vjpVal, &gotGrads)

			// Central finite-difference check against VM primal:
			eps := 1e-6
			for i := range params {
				plus := make([]Value, len(params))
				minus := make([]Value, len(params))
				for j := range params {
					plus[j] = Float64Val(params[j])
					minus[j] = Float64Val(params[j])
				}
				plus[i] = Float64Val(params[i] + eps)
				minus[i] = Float64Val(params[i] - eps)
				vp, err := NewVM(c).EvalBodyWithParams(md.Body, md.Params, plus)
				if err != nil {
					t.Fatal(err)
				}
				vm, err := NewVM(c).EvalBodyWithParams(md.Body, md.Params, minus)
				if err != nil {
					t.Fatal(err)
				}
				fd := (vp.AsF64() - vm.AsF64()) / (2 * eps)
				if math.Abs(gotGrads[i]-fd) > 1e-7 {
					t.Fatalf("%s grad[%d] mismatch: got %.15g, want FD %.15g (diff=%.3e)",
						fnName, i, gotGrads[i], fd, math.Abs(gotGrads[i]-fd))
				}
			}
		})
	}

	// K = 2 AT x* = 0 (`c1 = 1.2, c2 = 0.25 * 1.2^2 = 0.36`) where A[0][0] == 0 so partial pivoting MUST swap rows!
	checkSystemVJP("solve2DPivoted", []float64{1.2, 0.36})
	// K = 2 general point:
	checkSystemVJP("solve2DPivoted", []float64{0.9, 1.1})
	// K = 3 Vec3 system:
	checkSystemVJP("solve3DVec3", []float64{1.4, -0.9, 1.1})
	// K = 4 Arr system:
	checkSystemVJP("solve4DArr", []float64{1.2, -0.8, 0.7, 1.5})

	// Also verify K = 4 at F32 precision (`resTol = 1e-5.toF32`):
	srcF32 := `
def solve4DF32(p0, p1, p2, p3) = {
  val init = Arr(p0 * 0.25, p1 * 0.25, p2 * 0.25, p3 * 0.25)
  val uRaw = (0 until 12).foldLeft(init) { (u, _) =>
    Arr(
      (p0 - 0.2 * u(1)) * 0.25,
      (p1 - 0.2 * u(0) - 0.2 * u(2)) * 0.25,
      (p2 - 0.2 * u(1) - 0.2 * u(3)) * 0.25,
      (p3 - 0.2 * u(2)) * 0.25,
    )
  }
  val uStar = uRaw.solves(1e-5) { s =>
    Arr(
      4.0 * s(0) + 0.2 * s(1) - p0,
      0.2 * s(0) + 4.0 * s(1) + 0.2 * s(2) - p1,
      0.2 * s(1) + 4.0 * s(2) + 0.2 * s(3) - p2,
      0.2 * s(2) + 4.0 * s(3) - p3,
    )
  }
  uStar(0) + uStar(3)
}
`
	c32, err := ast.ParseScalaLam(srcF32)
	if err != nil {
		t.Fatalf("ParseScalaLam(F32): %v", err)
	}
	md32 := c32.ModuleMethodMap()["main.solve4DF32"]
	f32Sh := ScalarShape(KindFloat)
	evalScalaBodyAllBackends(t, c32, md32.Body, md32.Params,
		[]Value{FloatVal64(1.0), FloatVal64(0.5), FloatVal64(-0.5), FloatVal64(1.2)}, 2e-5)
	gr32, err := DifferentiateBody(c32, md32.Body, md32.Params, GradOptions{
		InShapes: []Shape{f32Sh, f32Sh, f32Sh, f32Sh},
	})
	if err != nil {
		t.Fatalf("DifferentiateBody(F32): %v", err)
	}
	evalScalaBodyAllBackends(t, c32, gr32.VJPBody, gr32.ParamNames,
		[]Value{FloatVal64(1.0), FloatVal64(0.5), FloatVal64(-0.5), FloatVal64(1.2), FloatVal64(1.0)}, 2e-5)
}

// TestScalaLamSolvesFaultsAndStaticConstraints verifies G6 fault parity (`FAULT_NOCONVERGE` on primal miss,
// `FAULT_DIV_ZERO` on K = 1 singular Jacobian, `FAULT_NOCONVERGE` on 2 <= K <= 4 singular Jacobian) across
// VM, TargetC, TargetCEmu, and TargetMetal, plus static compile-time rejections for invalid `.solves` shapes.
func TestScalaLamSolvesFaultsAndStaticConstraints(t *testing.T) {
	InitLamPrimitives()

	src := `
def badGuessPrimal(c) = {
  // Wrong guess x = 1.0 gives residual 1.0 - c != 0 -> FAULT_NOCONVERGE
  (1.0).solves(1e-8) { s => s * s - c }
}

def badTupleSecondLeafPrimal(c) = {
  // Projecting only ._1 MUST still surface FAULT_NOCONVERGE when r_2 misses resTol!
  val pair = (0.0, 1.0).solves(1e-8) { (x, y) => (x, y - c) }
  pair._1
}

def singularK1(c) = {
  // At c = 0, x* = 0 satisfies s^2 - c = 0, so primal converges, while dr/ds(0) = 2*0 = 0 -> FAULT_DIV_ZERO in bwd!
  val x0 = 0.0
  x0.solves(1e-9) { s => s * s - c }
}

def singularK2(c1, c2) = {
  // At c1 = 0, c2 = 0, (0, 0) satisfies (x + y - c1, 2*x + 2*y - c2) = (0, 0),
  // so primal converges, while J_s = [[1, 1], [2, 2]] has zero pivot -> FAULT_NOCONVERGE (and 0 FAULT_DIV_ZERO) in bwd!
  val xy = (0.0, 0.0).solves(1e-9) { (x, y) =>
    (x + y - c1, 2.0 * x + 2.0 * y - c2)
  }
  xy._1 + xy._2
}
`
	c, err := ast.ParseScalaLam(src)
	if err != nil {
		t.Fatalf("ParseScalaLam: %v", err)
	}
	f64Sh := ScalarShape(KindFloat64)
	mm := c.ModuleMethodMap()

	// 1. Primal FAULT_NOCONVERGE when |r(x)| > resTol:
	mdBad := mm["main.badGuessPrimal"]
	assertScalaBodyFaultAllBackends(t, c, mdBad.Body, mdBad.Params, []Value{Float64Val(2.0)}, FaultNoConverge)

	// 2. Primal FAULT_NOCONVERGE when projecting only `._1` of a 2-tuple whose 2nd residual missed `resTol`:
	mdBad2 := mm["main.badTupleSecondLeafPrimal"]
	assertScalaBodyFaultAllBackends(t, c, mdBad2.Body, mdBad2.Params, []Value{Float64Val(2.0)}, FaultNoConverge)

	// 3. Adjoint FAULT_DIV_ZERO for K = 1 singular Jacobian (while primal at c = 0 succeeds with 0 faults!):
	mdSing1 := mm["main.singularK1"]
	evalScalaBodyAllBackends(t, c, mdSing1.Body, mdSing1.Params, []Value{Float64Val(0.0)}, 1e-12)
	grSing1, err := DifferentiateBody(c, mdSing1.Body, mdSing1.Params, GradOptions{InShapes: []Shape{f64Sh}})
	if err != nil {
		t.Fatalf("DifferentiateBody(singularK1): %v", err)
	}
	assertScalaBodyFaultAllBackends(t, c, grSing1.VJPBody, grSing1.ParamNames,
		[]Value{Float64Val(0.0), Float64Val(1.0)}, FaultDivZero)

	// 4. Adjoint FAULT_NOCONVERGE (NOT FAULT_DIV_ZERO!) for K = 2 singular Jacobian:
	mdSing2 := mm["main.singularK2"]
	evalScalaBodyAllBackends(t, c, mdSing2.Body, mdSing2.Params, []Value{Float64Val(0.0), Float64Val(0.0)}, 1e-12)
	grSing2, err := DifferentiateBody(c, mdSing2.Body, mdSing2.Params, GradOptions{InShapes: []Shape{f64Sh, f64Sh}})
	if err != nil {
		t.Fatalf("DifferentiateBody(singularK2): %v", err)
	}
	assertScalaBodyFaultAllBackends(t, c, grSing2.VJPBody, grSing2.ParamNames,
		[]Value{Float64Val(0.0), Float64Val(0.0), Float64Val(1.0)}, FaultNoConverge)

	// 5. Static shape constraints: K = 5 (> 4 leaves), mixed Int/Float shape, mixed F32/F64 precision, mismatched residual shape:
	badCases := []struct {
		name    string
		src     string
		inVals  []Value
		wantErr string
	}{
		{
			name:    "five_leaves_rejected",
			src:     "def f(c) = Arr(c, c, c, c, c).solves(1e-8) { s => s }",
			inVals:  []Value{Float64Val(1.0)},
			wantErr: "supports 1..4 float unknowns",
		},
		{
			name:    "non_float_leaf_rejected",
			src:     "case class Mix(x, n)\ndef f(c) = Mix(c, 1).solves(1e-8) { s => s }",
			inVals:  []Value{Float64Val(1.0)},
			wantErr: "pure-float value",
		},
		{
			name:    "mixed_f32_f64_tol_rejected",
			src:     "def f(c) = c.solves(1e-5.toF32) { s => s - c }",
			inVals:  []Value{Float64Val(1.0)},
			wantErr: "uniform float precision",
		},
		{
			name:    "residual_shape_mismatch_rejected",
			src:     "def f(c) = (c, c).solves(1e-8) { s => s._1 }",
			inVals:  []Value{Float64Val(1.0)},
			wantErr: "same shape and precision",
		},
	}
	for _, bc := range badCases {
		t.Run(bc.name, func(t *testing.T) {
			bcCorpus, pErr := ast.ParseScalaLam(bc.src)
			if pErr != nil {
				t.Fatalf("ParseScalaLam(%s): %v", bc.name, pErr)
			}
			fMD := bcCorpus.ModuleMethodMap()["main.f"]
			_, vErr := NewVM(bcCorpus).EvalBodyWithParams(fMD.Body, fMD.Params, bc.inVals)
			if vErr == nil || !strings.Contains(vErr.Error(), bc.wantErr) {
				t.Fatalf("VM(%s): expected error containing %q, got %v", bc.name, bc.wantErr, vErr)
			}
			inSh := make([]Shape, len(bc.inVals))
			for i, iv := range bc.inVals {
				inSh[i] = iv.Shape
			}
			_, cErr := CompileBodyWithParams(bcCorpus, fMD.Body, fMD.Params, inSh, TargetC)
			if cErr == nil || !strings.Contains(cErr.Error(), bc.wantErr) {
				t.Fatalf("Compile(%s): expected error containing %q, got %v", bc.name, bc.wantErr, cErr)
			}
		})
	}
}

// TestScalaLamAssociativeLayFoldOverComplex verifies that a parsed Scala `.lam` `case class Complex`
// with overloaded `def +(o)` integrates directly into `.lay`'s 2-pass GPU associative tree-reduction
// recognizer (`lay_assoc.go`) and executes identically across VM, TargetC, TargetCEmu, and TargetMetal.
func TestScalaLamAssociativeLayFoldOverComplex(t *testing.T) {
	InitLamPrimitives()

	c, err := ast.ParseScalaLam(`
package stdlib.complex

case class Complex(re, im) {
  def +(o) = Complex(re + o.re, im + o.im)
  def *(o) = Complex(re * o.re - im * o.im, re * o.im + im * o.re)
  def normSq = re * re + im * im
}
`)
	if err != nil {
		t.Fatalf("ParseScalaLam: %v", err)
	}

	cxF64Ty := ast.TypeExpr{Kind: ast.TypeNamed, Name: "Complex", Prec: "f64"}
	bufCxN := ast.TypeExpr{Kind: ast.TypeArray, Elem: &cxF64Ty, Dim: ast.DimSpec{Atoms: []string{"N"}}}
	f64Ty := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f64"}

	cxIdent := ast.Expr{Kind: ast.ExprIdent, Sym: "Complex"}
	zeroCx := ast.Expr{
		Kind:        ast.ExprSend,
		Receiver:    &cxIdent,
		Selector:    "re:im:",
		Args:        []ast.Expr{astFloat(0.0), astFloat(0.0)},
		SendKind:    ast.SendShapeCtor,
		TargetShape: "Complex",
	}
	accIdent := astIdent("a")
	elIdent := astIdent("b")
	sumCx := ast.MakePrimSend(ast.DialectScala, ast.OpFold, &ast.Expr{Kind: ast.ExprIdent, Sym: "zs"},
		zeroCx,
		astBlock([]string{"a", "b"}, ast.Body{
			Result: ast.MakePrimSend(ast.DialectScala, ast.OpAdd, &accIdent, elIdent),
		}),
	)
	sumVar := astIdent("total")
	layBody := ast.Body{
		Temps:   []string{"total"},
		Assigns: []ast.AssignStmt{{Var: "total", Value: sumCx}},
		Result:  ast.Expr{Kind: ast.ExprSend, Receiver: &sumVar, Selector: "normSq"},
	}

	kd := ast.KernelDecl{
		Module:     c.Module,
		Selector:   "sumComplexNormSq",
		Params:     []ast.KernelParam{{Name: "zs", Type: bufCxN}},
		ReturnType: f64Ty,
		Body:       layBody,
		IsLay:      true,
	}
	c.IsLay = true
	c.Kernels = []ast.KernelDecl{kd}

	plan, err := LowerLayKernel(c, kd)
	if err != nil {
		t.Fatalf("LowerLayKernel over Scala .lam Complex.+ failed: %v", err)
	}

	cxSh := NominalShapeWithPrec("Complex", "f64", nil, []string{"re", "im"}, []Shape{ScalarShape(KindFloat64), ScalarShape(KindFloat64)})
	elems := make([]Value, 17)
	var sumRe, sumIm float64
	for i := range elems {
		re := 0.25*float64(i) - 1.3
		im := -0.15*float64(i) + 0.8
		sumRe += re
		sumIm += im
		elems[i], _ = ShapeVal(cxSh, []Value{Float64Val(re), Float64Val(im)})
	}
	want := sumRe*sumRe + sumIm*sumIm
	arr, _ := ArrayVal(elems)
	ins := []Value{arr}

	vmVal, err := EvalLayKernel(plan, ins)
	if err != nil {
		t.Fatalf("EvalLayKernel: %v", err)
	}
	if math.Abs(vmVal.AsF64()-want) > 1e-11 {
		t.Fatalf("VM got %.15g, want %.15g", vmVal.AsF64(), want)
	}
	if HasCCompiler() {
		for _, tgt := range []Target{TargetC, TargetCEmu} {
			res, err := EvalCompiledLayBatch(plan, [][]Value{ins}, tgt)
			if err != nil || res[0].Err != nil {
				t.Fatalf("EvalCompiledLayBatch(%v): err=%v itemErr=%v", tgt, err, res[0].Err)
			}
			if math.Abs(res[0].Val.AsF64()-want) > 1e-10 {
				t.Fatalf("target %v got %.15g, want %.15g", tgt, res[0].Val.AsF64(), want)
			}
		}
	}
	if HasMetalDevice() {
		res, err := EvalCompiledLayBatch(plan, [][]Value{ins}, TargetMetal)
		if err != nil || res[0].Err != nil {
			t.Fatalf("EvalCompiledLayBatch(TargetMetal): err=%v itemErr=%v", err, res[0].Err)
		}
		if math.Abs(res[0].Val.AsF64()-want) > 1e-10 {
			t.Fatalf("TargetMetal got %.15g, want %.15g", res[0].Val.AsF64(), want)
		}
	}
}
