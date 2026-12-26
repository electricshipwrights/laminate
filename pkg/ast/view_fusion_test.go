package ast

import (
	"math"
	"strings"
	"testing"
)

func TestViewModuleZipMapStencil6AndToBufsTypecheckAndLedger(t *testing.T) {
	src := `
package physics.views

type VecView[T: Float, N] = View[T, N]

case class MixedCell(tag: I32, rho: F64)

def polyBlend3[T: Float, N](a: Buf[T, N], b: VecView[T, N], c: Buf[T, N]): View[T, N] =
  View.map(a, b, c) { (x, y, z) => x * 0.5 + y * 0.25 + z * 0.25 }

kernel def multiZipMap16[N](
  b1: Buf[F32, N], b2: Buf[F32, N], b3: Buf[F32, N], b4: Buf[F32, N],
  b5: Buf[F32, N], b6: Buf[F32, N], b7: Buf[F32, N], b8: Buf[F32, N],
  b9: Buf[F32, N], b10: Buf[F32, N], b11: Buf[F32, N], b12: Buf[F32, N],
  b13: Buf[F32, N], b14: Buf[F32, N], b15: Buf[F32, N], b16: Buf[F32, N],
): Buf[F32, N] = {
  val z3: View[(F32, F32, I32), N] = View.zip(b1, b2.view, 0 until N)
  val m3 = z3.map { (x, y, idx) => x + y + idx.toF32 }
  View.map(
    m3, b2, b3, b4, b5, b6, b7, b8,
    b9, b10, b11, b12, b13, b14, b15, b16,
  ) { (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15, x16) =>
    x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15 + x16
  }.toBuf
}

@grad
kernel def stencilAndToBufs[N](
  u: Buf[F64, N],
  cells: Buf[MixedCell, N],
  dims: (I32, I32, I32),
): (Buf[F64, N], Buf[F64, N], Buf[F64, N]) = {
  val st: View[Stencil6[F64], N] = u.stencil6(halo = Halo.Periodic, dims = dims)
  val lap = st.map { s =>
    val shifted = s.copy(c = s.c * 2.0)
    (shifted.xm + shifted.xp + shifted.ym + shifted.yp + shifted.zm + shifted.zp) - 3.0 * shifted.c
  }
  val cellLap = cells.stencil6(dims, Halo.Zero).map { sc => sc.xp.rho - sc.xm.rho }
  val blended = polyBlend3(u, lap, u)
  val (o1, o2, o3) = (lap, cellLap, blended).toBufs
  View.toBufs(o1, o2.view, o3)
}

@grad
kernel def stencilBoundaryCot[N](sBuf: Buf[Stencil6[MixedCell], N]): F64 = {
  sBuf.view.map { s => s.c.rho + s.xp.rho - s.xm.rho }.sum
}

kernel def arrViewToBufs[N](u: Buf[F64, N]): (Buf[F64, N], Buf[F64, N], Buf[F64, N]) = {
  val perAxis: View[Arr[F64, 3], N] = u.view.map { x =>
    (0 until 3).map { axis => x * (axis + 1).toF64 }
  }
  perAxis.toBufs
}
`
	c, err := ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay failed: %v", err)
	}

	sm := c.ShapeMap()
	if stSD, ok := sm["Stencil6"]; !ok || !stSD.IsSynthesized || !stSD.Untyped || len(stSD.Slots) != 7 {
		t.Fatalf("expected synthesized untyped 7-slot Stencil6 in ShapeMap, got ok=%v sd=%+v", ok, stSD)
	}
	// Built-in Stencil6 must NOT inflate user ShapeCount in ComputeLedger (`0` L_static framing).
	led := c.ComputeLedger()
	if led.ShapeCount != 1 {
		t.Fatalf("expected ShapeCount == 1 (only MixedCell, 0 for built-in Stencil6), got %d", led.ShapeCount)
	}

	// Verify `Cot(Buf[Stencil6[MixedCell], N]) == Buf[Stencil6[MixedCell.Cot], N]`:
	foundCotSpec := false
	for _, sp := range c.ScalaGradSpecs {
		if sp.OrigName == "stencilBoundaryCot" {
			foundCotSpec = true
			if len(sp.ParamCotTypes) != 1 {
				t.Fatalf("expected 1 ParamCotType on stencilBoundaryCot, got %+v", sp.ParamCotTypes)
			}
			gotCot := FormatTypeExpr(sp.ParamCotTypes[0])
			if !strings.Contains(gotCot, "Stencil6") || !strings.Contains(gotCot, "MixedCell__Cot") {
				t.Fatalf("expected Buf[Stencil6[MixedCell.Cot], N] cotangent, got %q (%+v)", gotCot, sp.ParamCotTypes[0])
			}
		}
	}
	if !foundCotSpec {
		t.Fatalf("missing ScalaGradSpec for stencilBoundaryCot")
	}

	// Verify `L_static` primitive costs:
	// `View.zip`: 1.00, `stencil6`: 1.00, `toBufs`: 1.00, `View.map`: 1.50
	cCostOnly, err := ParseScalaLay(`
package costcheck
kernel def k[N](a: Buf[F32, N], b: Buf[F32, N], dims: (I32, I32, I32)): (Buf[F32, N], Buf[F32, N]) =
  (a.stencil6(dims, Halo.Zero).map { s => s.c }, View.map(a, b) { (x, y) => x + y }).toBufs
`)
	if err != nil {
		t.Fatalf("ParseScalaLay(costcheck): %v", err)
	}
	costLed := cCostOnly.ComputeLedger()
	if costLed.ShapeCount != 0 || math.Abs(float64(costLed.ShapePlumbUnits)) > 1e-9 {
		t.Fatalf("expected 0 shape cost on kernel using built-in Stencil6, got ShapeCount=%d ShapePlumbUnits=%d",
			costLed.ShapeCount, costLed.ShapePlumbUnits)
	}
}

func TestViewModuleStencil6AndToBufsNegativeDiagnostics(t *testing.T) {
	cases := []struct {
		name string
		src  string
		want string
	}{
		{
			name: "View.zip arity 1 rejected",
			src: `package p
kernel def f[N](a: Buf[F32, N]): Buf[F32, N] = View.zip(a).map { x => x }.toBuf`,
			want: "between 2 and 16",
		},
		{
			name: "View.zip arity 17 rejected",
			src: `package p
kernel def f[N](a: Buf[F32, N]): Buf[F32, N] =
  View.zip(a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a).map { t => t._1 }.toBuf`,
			want: "between 2 and 16",
		},
		{
			name: "View.map lambda parameter count mismatch",
			src: `package p
kernel def f[N](a: Buf[F32, N], b: Buf[F32, N], c: Buf[F32, N]): Buf[F32, N] =
  View.map(a, b, c) { (x, y) => x + y }.toBuf`,
			want: "3 lambda parameters",
		},
		{
			name: "View.zip dimension mismatch",
			src: `package p
kernel def f[M, N](a: Buf[F32, M], b: Buf[F32, N], c: Buf[F32, M]): Buf[F32, M] =
  View.zip(a, b, c).map { (x, y, z) => x + y + z }.toBuf`,
			want: "dimension mismatch",
		},
		{
			name: "View.map non-View/Buf argument rejected",
			src: `package p
kernel def f[N](a: Buf[F32, N]): Buf[F32, N] =
  View.map(a, 1.0f) { (x, y) => x + y }.toBuf`,
			want: "View.map",
		},
		{
			name: "View.toBufs arity 9 rejected",
			src: `package p
kernel def f[N](a: Buf[F32, N]): Buf[F32, N] = {
  val t = View.toBufs(a, a, a, a, a, a, a, a, a)
  t._1
}`,
			want: "2..8",
		},
		{
			name: "Tuple .toBufs dimension mismatch",
			src: `package p
kernel def f[M, N](a: Buf[F32, M], b: Buf[F32, N]): (Buf[F32, M], Buf[F32, N]) =
  (a.view, b.view).toBufs`,
			want: "dimension mismatch",
		},
		{
			name: "Calling .toBufs on already-materialized single Buf rejected",
			src: `package p
kernel def f[N](a: Buf[Arr[F32, 3], N]): (Buf[F32, N], Buf[F32, N], Buf[F32, N]) = a.toBufs`,
			want: "toBufs",
		},
		{
			name: "Calling .toBufs on View[Arr[T, 1], N] rejected",
			src: `package p
kernel def f[N](a: Buf[Arr[F32, 1], N]): Buf[F32, N] = a.view.toBufs`,
			want: "Arr length 2..8",
		},
		{
			name: "Calling .toBufs() with parens rejected as zero-arg property",
			src: `package p
kernel def f[N](a: Buf[F32, N], b: Buf[F32, N]): (Buf[F32, N], Buf[F32, N]) = (a.view, b.view).toBufs()`,
			want: "zero-argument property",
		},
		{
			name: "Arr[View[T, N], K] still rejected by IsValueType",
			src: `package p
kernel def f[N](a: Buf[F32, N]): Buf[F32, N] = {
  val bad: Arr[View[F32, N], 2] = Arr(a.view, a.view)
  a
}`,
			want: "value type",
		},
		{
			name: "Arr[Buf[T, N], K] still rejected by IsValueType",
			src: `package p
def helper[N](xs: Arr[Buf[F32, N], 2]): Buf[F32, N] = xs(0)
kernel def f[N](a: Buf[F32, N]): Buf[F32, N] = a`,
			want: "value type",
		},
		{
			name: "stencil6 missing halo argument",
			src: `package p
kernel def f[N](a: Buf[F32, N], dims: (I32, I32, I32)): Buf[F32, N] =
  a.stencil6(dims).map { s => s.c }.toBuf`,
			want: "halo",
		},
		{
			name: "stencil6 invalid dims type",
			src: `package p
kernel def f[N](a: Buf[F32, N]): Buf[F32, N] =
  a.stencil6((2, 2), Halo.Zero).map { s => s.c }.toBuf`,
			want: "(I32, I32, I32)",
		},
		{
			name: "stencil6 on Buf2D rejected",
			src: `package p
kernel def f[M, N](a: Buf2D[F32, M, N], dims: (I32, I32, I32)): Buf[F32, M] =
  a.stencil6(dims, Halo.Zero).map { s => s.c }.toBuf`,
			want: "stencil6",
		},
		{
			name: "User case class Stencil6 rejected",
			src: `package p
case class Stencil6(x: F32)
kernel def f(x: F32): F32 = x`,
			want: "Stencil6",
		},
		{
			name: "Per-thread closure calling View.map rejected",
			src: `package p
kernel def f[N](a: Buf[F32, N], b: Buf[F32, N]): Buf[F32, N] =
  a.map { x => x + View.map(a, b) { (u, v) => u + v }.sum }`,
			want: "closure",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseScalaLay(tc.src)
			if err == nil {
				t.Fatalf("expected compile error containing %q, but succeeded", tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("expected error containing %q, got: %v", tc.want, err)
			}
		})
	}

	// Stratification check in `.lam`: `View.zip(...)` and `case class Stencil6` must be rejected in `.lam`.
	if _, err := ParseScalaLam(`package p
def bad(a, b) = View.zip(a, b)
`); err == nil || !strings.Contains(err.Error(), "View.zip") {
		t.Fatalf("expected .lam to reject View.zip, got: %v", err)
	}
	if _, err := ParseScalaLam(`package p
case class Stencil6(a, b)
`); err == nil || !strings.Contains(err.Error(), "Stencil6") {
		t.Fatalf("expected .lam to reject case class Stencil6, got: %v", err)
	}
}
