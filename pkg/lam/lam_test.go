package lam

import (
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestLamVMAndCompilerParity(t *testing.T) {
	InitLamPrimitives()
	lamSrc := `
package lamparity

case class Point2(x, y) {
  def cross(other) = x * other.y - y * other.x
}

extension (pts: Arr) {
  def shoelaceArea = {
    val shifted = pts.rotate(1)
    val terms = pts.zip(shifted).map { (a, b) => a.cross(b) }
    terms.foldLeft(0.0) { (acc, t) => acc + t } * 0.5
  }
}
`
	laySrc := `
package lamparity

kernel def polyArea(pts: Arr[Point2[F32], 4]): F32 = {
  pts.shoelaceArea
}

kernel def trapz(pts: Arr[Point2[F32], 4]): F32 = {
  val left = pts.slice(0, 1)
  val right = pts.slice(1, 0)
  val terms = left.zip(right).map { (a, b) =>
    (b.x - a.x) * 0.5 * (a.y + b.y)
  }
  terms.foldLeft(0.0) { (acc, t) => acc + t }
}

kernel def sqrtSolve(target: F32): F32 = {
  val (lo, hi) = (0 until 40).foldLeft((0.0, target)) { (b, _) =>
    val (a, c) = b
    val mid = (a + c) * 0.5
    if (mid * mid < target) (mid, c) else (a, mid)
  }
  (lo + hi) * 0.5
}
`
	c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion: %v", err)
	}
	cSingle := c.Clone()
	cSingle.IsLay = false
	for i := range cSingle.Kernels {
		cSingle.Kernels[i].IsLay = false
	}

	probs := []LamProblem{
		{
			ID: "polyArea",
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{
							map[string]any{"x": -2.0, "y": 0.0},
							map[string]any{"x": 2.0, "y": 0.0},
							map[string]any{"x": 2.0, "y": 2.0},
							map[string]any{"x": -2.0, "y": 2.0},
						},
					},
					Out: 8.0,
				},
			},
		},
		{
			ID: "trapz",
			Tests: []LamTestCase{
				{
					In: []any{
						[]any{
							map[string]any{"x": 0.0, "y": 1.0},
							map[string]any{"x": 2.0, "y": 3.0},
							map[string]any{"x": 5.0, "y": 5.0},
							map[string]any{"x": 5.0, "y": 5.0},
						},
					},
					Out: 16.0,
				},
			},
		},
		{
			ID: "sqrtSolve",
			Tests: []LamTestCase{
				{In: []any{9.0}, Out: 3.0},
				{In: []any{2.0}, Out: 1.4142135},
			},
		},
	}

	if _, err := VerifyLamCorpus(cSingle, probs, true, "vm"); err != nil {
		t.Fatalf("VM verify failed: %v", err)
	}
	if _, err := VerifyLamCorpus(cSingle, probs, true, "invalid_backend"); err == nil {
		t.Fatalf("expected error on invalid backend name")
	}
	if !HasCCompiler() {
		t.Skip("skipping compiled C parity check: no C compiler available")
	}
	if _, err := VerifyLamCorpus(cSingle, probs, true, "both"); err != nil {
		t.Fatalf("Dual-backend (vm vs c) single-kernel verify failed: %v", err)
	}
	if _, err := VerifyLamCorpus(c, probs, true, "both"); err != nil {
		t.Fatalf("Dual-backend (vm vs c) .lay verify failed: %v", err)
	}
}

func TestLoopParallelStateUpdateAndShapes(t *testing.T) {
	InitLamPrimitives()
	lamSrc := `
package loopstates

case class PairBox(first, second)
`
	laySrc := `
package loopstates

kernel def w1(x0: I32): (I32, I32) = {
  (0 until 4).foldLeft((x0, 0)) { (st, _) =>
    val (a, _) = st
    (a + 1, a)
  }
}

kernel def wRot3(init3: (I32, I32, I32)): (I32, I32, I32) = {
  (0 until 5).foldLeft(init3) { (st, _) =>
    val (a, b, c) = st
    (b, c + 1, a)
  }
}

kernel def r1(xs: Arr[F32, 4]): PairBox[F32] = {
  val (s, p) = xs.foldLeft((0.0, 0.0)) { (st, x) =>
    val (sum, prev) = st
    (sum + x, prev + sum)
  }
  PairBox(s, p)
}

kernel def rArr(steps: Arr[F32, 3], arr0: Arr[F32, 4]): Arr[F32, 4] = {
  steps.foldLeft(arr0) { (acc, _) =>
    acc.rotate(-1)
  }
}

kernel def g1(start: I32): I32 = {
  (0 until 200000).foldLeft(start) { (acc, _) => acc + 1 }
}
`
	c, err := ast.ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion: %v", err)
	}
	cSingle := c.Clone()
	cSingle.IsLay = false
	for i := range cSingle.Kernels {
		cSingle.Kernels[i].IsLay = false
	}

	probs := []LamProblem{
		{
			ID: "w1",
			Tests: []LamTestCase{
				{
					In:  []any{0.0},
					Out: map[string]any{"pair": []any{4.0, 3.0}},
				},
			},
		},
		{
			ID: "wRot3",
			Tests: []LamTestCase{
				{
					In:  []any{map[string]any{"tuple": []any{1.0, 2.0, 3.0}}},
					Out: map[string]any{"tuple": []any{5.0, 3.0, 3.0}},
				},
			},
		},
		{
			ID: "r1",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{1.0, 2.0, 3.0, 4.0}},
					Out: map[string]any{"first": 10.0, "second": 10.0},
				},
			},
		},
		{
			ID: "rArr",
			Tests: []LamTestCase{
				{
					In:  []any{[]any{0.0, 0.0, 0.0}, []any{10.0, 20.0, 30.0, 40.0}},
					Out: []any{20.0, 30.0, 40.0, 10.0},
				},
			},
		},
		{
			ID: "g1",
			Tests: []LamTestCase{
				{
					In:  []any{0.0},
					Out: 200000.0,
				},
			},
		},
	}

	if _, err := VerifyLamCorpus(cSingle, probs, true, "vm"); err != nil {
		t.Fatalf("VM verify failed: %v", err)
	}
	if !HasCCompiler() {
		t.Skip("skipping compiled C loop checks: no C compiler available")
	}
	if _, err := VerifyLamCorpus(cSingle, probs, true, "both"); err != nil {
		t.Fatalf("Dual-backend verify failed: %v", err)
	}
}

func TestVMAndCompiledCErrorParityAndDispatchDiagnostics(t *testing.T) {
	InitLamPrimitives()

	// 1. Single-receiver `0.5 * v` mixed scalar-shape diagnostic (§4.3).
	if _, err := ast.ParseScalaLayWithCompanion(
		`package p; case class Vec3(x, y, z) { def *(s) = Vec3(x * s, y * s, z * s) }`,
		`package p; kernel def bad(v: Vec3[F32]): Vec3[F32] = 0.5 * v`,
	); err == nil || !strings.Contains(err.Error(), "write scalar scaling") {
		t.Fatalf("expected targeted '0.5 * v' diagnostic, got %v", err)
	}

	// 2. Destructuring a nominal `case class` with `val (a, b) = z` must fail (§3.2).
	if _, err := ast.ParseScalaLayWithCompanion(
		`package p; case class Complex(re, im)`,
		`package p; kernel def bad(z: Complex[F32]): F32 = { val (a, b) = z; a + b }`,
	); err == nil || !strings.Contains(err.Error(), "cannot destructure nominal case class") {
		t.Fatalf("expected nominal case class destructuring error, got %v", err)
	}

	// 3. Runtime fault parity between VM and compiled C99.
	src := `
package rtparity

kernel def fdivZero(a: F32, b: F32): F32 = a / b
kernel def idivZero(a: I32, b: I32): I32 = a / b
kernel def imodZero(a: I32, b: I32): I32 = a % b
kernel def sqrtNeg(x: F32): F32 = x.sqrt
kernel def sqrtTinyClamp(x: F32): F32 = x.sqrt
kernel def atOob(arr: Arr[F32, 3], idx: I32): F32 = arr(idx)
kernel def safeBranchDiv(cond: Bool): F32 = if (cond) 42.0 else 1.0 / 0.0
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	km := c.KernelMap()

	evalVM := func(entry string, ins ...Value) (Value, error) {
		vm := NewVM(c)
		return vm.EvalKernel(km[entry], ins)
	}

	arr3, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(2.0), FloatVal(3.0)})
	errCases := []struct {
		name    string
		entry   string
		outSh   Shape
		ins     []Value
		wantSub string
	}{
		{"float_div_zero", "fdivZero", ScalarShape(KindFloat), []Value{FloatVal(1.0), FloatVal(0.0)}, "division by zero"},
		{"int_div_zero", "idivZero", ScalarShape(KindInt), []Value{IntVal(7), IntVal(0)}, "division by zero"},
		{"int_mod_zero", "imodZero", ScalarShape(KindInt), []Value{IntVal(7), IntVal(0)}, "modulo by zero"},
		{"sqrt_neg_4", "sqrtNeg", ScalarShape(KindFloat), []Value{FloatVal(-4.0)}, "sqrt: negative"},
		{"at_neg_idx", "atOob", ScalarShape(KindFloat), []Value{arr3, IntVal(-1)}, "out of bounds"},
		{"at_len_idx", "atOob", ScalarShape(KindFloat), []Value{arr3, IntVal(3)}, "out of bounds"},
	}

	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			_, vmErr := evalVM(tc.entry, tc.ins...)
			if vmErr == nil || !strings.Contains(vmErr.Error(), tc.wantSub) {
				t.Fatalf("VM %s: expected error containing %q, got %v", tc.name, tc.wantSub, vmErr)
			}
			if !HasCCompiler() {
				return
			}
			_, cErr := EvalCompiledCKernel(c, km[tc.entry], tc.ins, tc.outSh)
			if cErr == nil || !strings.Contains(cErr.Error(), tc.wantSub) {
				t.Fatalf("Compiled C %s: expected error containing %q, got %v", tc.name, tc.wantSub, cErr)
			}
		})
	}

	vmTiny, err := evalVM("sqrtTinyClamp", FloatVal(-5e-7))
	if err != nil || vmTiny.F32 != 0.0 {
		t.Fatalf("VM sqrt(-5e-7): got (%v, %v), want (0.0, nil)", vmTiny, err)
	}
	vmBr, err := evalVM("safeBranchDiv", BoolVal(true))
	if err != nil || vmBr.F32 != 42.0 {
		t.Fatalf("VM safeBranchDiv: got (%v, %v), want (42.0, nil)", vmBr, err)
	}

	if HasCCompiler() {
		cTiny, err := EvalCompiledCKernel(c, km["sqrtTinyClamp"], []Value{FloatVal(-5e-7)}, ScalarShape(KindFloat))
		if err != nil || cTiny.F32 != 0.0 {
			t.Fatalf("Compiled C sqrt(-5e-7): got (%v, %v), want (0.0, nil)", cTiny, err)
		}
		cBr, err := EvalCompiledCKernel(c, km["safeBranchDiv"], []Value{BoolVal(true)}, ScalarShape(KindFloat))
		if err != nil || cBr.F32 != 42.0 {
			t.Fatalf("Compiled C safeBranchDiv: got (%v, %v), want (42.0, nil)", cBr, err)
		}
	}
}

func TestVMIotaChargesStepBudget(t *testing.T) {
	InitLamPrimitives()
	c, err := ast.ParseScalaLayWithCompanion(`
package iotabudget
def hugeImpl(idx) = (0 until 2147483647)(idx)
def smallImpl(idx) = (0 until 5)(idx)
`, `
package iotabudget
kernel def huge(idx: I32): I32 = hugeImpl(idx)
kernel def small(idx: I32): I32 = smallImpl(idx)
`)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion: %v", err)
	}
	km := c.KernelMap()
	vm := NewVM(c)
	if _, err := vm.EvalKernel(km["huge"], []Value{IntVal(0)}); err == nil || !strings.Contains(err.Error(), "step limit") {
		t.Fatalf("huge iota: expected a step limit error, got %v", err)
	}
	vm = NewVM(c)
	if got, err := vm.EvalKernel(km["small"], []Value{IntVal(4)}); err != nil || got.I32 != 4 {
		t.Fatalf("small iota: got %v, err %v", got, err)
	}
}
