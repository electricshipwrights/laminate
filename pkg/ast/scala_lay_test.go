package ast

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestScalaLayPass0AndKindingDiagnostics(t *testing.T) {
	// Valid Pass-0 corpus with parameterized type aliases, container case class, and custom `grad` block header.
	validSrc := `
package hydro

type Field[T: Float, N] = Buf[T, N]

case class AMRMesh[C, F](cells: Field[F64, C], faces: Field[F64, F], dt: F64)

@grad def stepEnergy[T: Float, N](u: Buf[T, N], scale: T): T =
  u.view.map { x => x * x * scale }.sum

grad stepEnergy[T: Float, N] {
  opaque type Tape = Buf[T, N]
  case class Grad(u: Buf[T, N], scale: T)
  def fwd(u: Buf[T, N], scale: T): (T, stepEnergy.Tape[T, N]) =
    (u.view.map { x => x * x * scale }.sum, u)
  def bwd(tape: stepEnergy.Tape[T, N], dOut: T): stepEnergy.Grad[T, N] =
    stepEnergy.Grad(tape, dOut)
  def vjp(u: Buf[T, N], scale: T)(dOut: T): stepEnergy.Grad[T, N] =
    stepEnergy.Grad(u, dOut)
}

kernel def advanceMesh[C, F](mesh: AMRMesh[C, F]): (AMRMesh[C, F], F64) = {
  val dt = mesh.dt
  val nextCells = mesh.cells.view.map { c => c + dt }.toBuf
  val e = stepEnergy(nextCells, 0.5)
  (mesh.copy(cells = nextCells), e)
}
`
	c, err := ParseScalaLay(validSrc)
	if err != nil {
		t.Fatalf("expected valid Scala .lay corpus to compile, got: %v", err)
	}
	if c.Dialect != DialectScala || c.Package != "hydro" || len(c.Kernels) != 1 {
		t.Fatalf("unexpected corpus metadata: dialect=%v pkg=%q kernels=%d", c.Dialect, c.Package, len(c.Kernels))
	}

	errCases := []struct {
		name string
		src  string
		want string
	}{
		{
			name: "Arr zero length",
			src: `package p
kernel def f(x: Arr[F32, 0]): F32 = 0.0f`,
			want: ">= 1",
		},
		{
			name: "Arr symbolic length",
			src: `package p
kernel def f[N](x: Arr[F32, N]): F32 = 0.0f`,
			want: "compile-time integer literal",
		},
		{
			name: "Buf value type in dim slot",
			src: `package p
kernel def f(x: Buf[F32, F64]): F32 = 0.0f`,
			want: "dimension",
		},
		{
			name: "Buf dim param in elem slot",
			src: `package p
kernel def f[N](x: Buf[N, 16]): F32 = 0.0f`,
			want: "symbolic runtime dimension",
		},
		{
			name: "Buf literal zero length",
			src: `package p
kernel def f(x: Buf[F32, 0]): F32 = 0.0f`,
			want: ">= 1",
		},
		{
			name: "Nested Buf inside Buf",
			src: `package p
kernel def f[M, N](x: Buf[Buf[F32, N], M]): F32 = 0.0f`,
			want: "value type",
		},
		{
			name: "Nested Buf inside Arr",
			src: `package p
kernel def f[N](x: Arr[Buf[F32, N], 4]): F32 = 0.0f`,
			want: "value type",
		},
		{
			name: "View stored in case class field",
			src: `package p
case class Bad[N](v: View[F32, N])
kernel def f[N](x: Buf[F32, N]): F32 = 0.0f`,
			want: "View",
		},
		{
			name: "Container unused dim param",
			src: `package p
case class BadMesh[C, F](cells: Buf[F32, C])
kernel def f[C, F](m: BadMesh[C, F]): F32 = 0.0f`,
			want: "F",
		},
		{
			name: "Container inside Buf element",
			src: `package p
case class Mesh[C](cells: Buf[F32, C])
kernel def f[C, N](xs: Buf[Mesh[C], N]): F32 = 0.0f`,
			want: "value type",
		},
		{
			name: "Cyclic type alias",
			src: `package p
type A = B
type B = A
kernel def f(x: F32): F32 = x`,
			want: "cyclic",
		},
		{
			name: "Kernel def with Float type param",
			src: `package p
kernel def f[T: Float, N](xs: Buf[T, N]): T = xs.sum`,
			want: "concrete",
		},
		{
			name: "Kernel def accepting View",
			src: `package p
kernel def f[N](v: View[F32, N]): F32 = v.sum`,
			want: "View",
		},
		{
			name: "Kernel def returning View",
			src: `package p
kernel def f[N](xs: Buf[F32, N]): View[F32, N] = xs.view`,
			want: "View",
		},
		{
			name: "Grad kernel def with reserved dOut param",
			src: `package p
@grad kernel def f[N](xs: Buf[F32, N], dOut: F32): F32 = xs.sum + dOut`,
			want: "dOut",
		},
		{
			name: "Grad def with two Float type params",
			src: `package p
@grad def f[A: Float, B: Float](a: A, b: B): A = a`,
			want: "at most one",
		},
		{
			name: "Grad def with Val type param",
			src: `package p
@grad def f[T: Val](x: T, y: F32): F32 = y`,
			want: "Val",
		},
		{
			name: "Grad def returning non-float I32",
			src: `package p
@grad def f(x: F32): I32 = 1`,
			want: "float",
		},
		{
			name: "Grad def mixed float/int boundary tuple",
			src: `package p
@grad def f(pair: (F64, I32)): F64 = pair._1`,
			want: "case class",
		},
		{
			name: "Pasted @synthesized rejected",
			src: `package p
@grad def f(x: F32): F32 = x * x
@synthesized
grad f {
  opaque type Tape = F32
  case class Grad(x: F32)
  def fwd(x: F32): (F32, f.Tape) = (x * x, x)
  def bwd(tape: f.Tape, dOut: F32): f.Grad = f.Grad(2.0f * tape * dOut)
  def vjp(x: F32, dOut: F32): f.Grad = f.Grad(2.0f * x * dOut)
}`,
			want: "@synthesized",
		},
		{
			name: "Custom grad without same-file @grad def",
			src: `package p
grad missing {
  opaque type Tape = F32
  case class Grad(x: F32)
  def fwd(x: F32): (F32, missing.Tape) = (x, x)
  def bwd(tape: missing.Tape, dOut: F32): missing.Grad = missing.Grad(dOut)
  def vjp(x: F32, dOut: F32): missing.Grad = missing.Grad(dOut)
}`,
			want: "missing",
		},
	}

	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseScalaLay(tc.src)
			if err == nil {
				t.Fatalf("expected error containing %q, but compilation succeeded", tc.want)
			}
			if !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.want)) {
				t.Fatalf("expected error containing %q, got: %v", tc.want, err)
			}
		})
	}
}

func TestScalaLayCompanionRefinementAndStratification(t *testing.T) {
	tmpDir := t.TempDir()
	lamPath := filepath.Join(tmpDir, "froude.lam")
	layPath := filepath.Join(tmpDir, "froude.lay")

	lamSrc := `
package froude

case class Vec3(x, y, z) {
  def dot(o) = x * o.x + y * o.y + z * o.z
}

case class PanelGeom(center, normal, area, bcType, active) {
  def flux(dir) = select(active && bcType == 1, normal.dot(dir) * area, 0.0)
}
`
	laySrc := `
package froude

case class PanelGeom(center: Vec3[F64], normal: Vec3[F64], area: F64, bcType: I32, active: Bool)

kernel def totalFlux[P](panels: Buf[PanelGeom, P], dir: Vec3[F64]): F64 =
  panels.view.map { p => p.flux(dir) }.sum
`
	if err := os.WriteFile(lamPath, []byte(lamSrc), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(layPath, []byte(laySrc), 0644); err != nil {
		t.Fatal(err)
	}

	c, err := LoadScalaLayFile(layPath)
	if err != nil {
		t.Fatalf("LoadScalaLayFile companion refinement failed: %v", err)
	}
	sm := c.ShapeMap()
	pg, ok := sm["PanelGeom"]
	if !ok || pg.Untyped || len(pg.Slots) != 5 {
		t.Fatalf("expected concrete 5-slot PanelGeom ShapeDecl, got ok=%v decl=%+v", ok, pg)
	}
	if pg.Slots[3].Type.Name != "i32" || pg.Slots[4].Type.Name != "bool" {
		t.Fatalf("expected heterogeneous bcType:i32 and active:bool slots, got %+v", pg.Slots)
	}

	// Field order / name mismatch on companion refinement must fail:
	badOrderLay := `
package froude
case class PanelGeom(normal: Vec3[F64], center: Vec3[F64], area: F64, bcType: I32, active: Bool)
kernel def k[P](panels: Buf[PanelGeom, P]): F64 = 0.0
`
	if _, err := ParseScalaLayWithCompanion(lamSrc, badOrderLay); err == nil || !strings.Contains(err.Error(), "PanelGeom") {
		t.Fatalf("expected companion field-order mismatch error, got: %v", err)
	}

	// Companion refinement attempting to embed a `Buf` field must fail:
	badBufLay := `
package froude
case class PanelGeom[N](center: Vec3[F64], normal: Vec3[F64], area: Buf[F64, N], bcType: I32, active: Bool)
kernel def k[N](p: PanelGeom[N]): F64 = 0.0
`
	if _, err := ParseScalaLayWithCompanion(lamSrc, badBufLay); err == nil {
		t.Fatalf("expected companion refinement with Buf field to fail")
	}

	// One-way stratification: `.lam` companion cannot call a `.lay` function!
	badStratLam := `
package froude
def badCall(x) = layOnlyHelper(x)
`
	badStratLay := `
package froude
def layOnlyHelper(x: F64): F64 = x + 1.0
kernel def k(x: F64): F64 = badCall(x)
`
	if _, err := ParseScalaLayWithCompanion(badStratLam, badStratLay); err == nil {
		t.Fatalf("expected stratification violation when .lam references .lay symbol")
	}

	// Extension coherence across `.lam` and `.lay`: duplicate `(Vec3, dot)` rejected!
	dupExtLay := `
package froude
extension [T: Float](v: Vec3[T]) {
  def dot(o: Vec3[T]): T = v.x * o.x
}
kernel def k(v: Vec3[F64]): F64 = v.dot(v)
`
	if _, err := ParseScalaLayWithCompanion(lamSrc, dupExtLay); err == nil || !strings.Contains(err.Error(), "dot") {
		t.Fatalf("expected duplicate extension coherence error on (Vec3, dot), got: %v", err)
	}
}

func TestScalaLayPass1ViewsLiteralsAndSolvers(t *testing.T) {
	// Valid Pass-1 solver & scatterAdd typechecking corpus:
	solverSrc := `
package solvers

def linSolve[N](a: Buf2D[F64, N, N], b: Buf[F64, N]): Buf[F64, N] =
  Solver.luSolve(a, b)

def iterPcg[N](rhs: Buf[F64, N], x0: Buf[F64, N]): Buf[F64, N] =
  Solver.pcg(rhs, x0, 1e-8, 50)(operator = { x => x }, precond = { r => r })

def iterBiCG[N](rhs: Buf[F64, N], x0: Buf[F64, N]): Buf[F64, N] =
  Solver.bicgstab(rhs, x0, 1e-8, 50)(operator = { x => x }, precond = { r => r })

def fixedPt[N](x0: Buf[F64, N]): Buf[F64, N] =
  Solver.converge(x0, 1e-6, 20) { x => (x, 0.0) }

def certSolves[N](xStar: Buf[F64, N]): Buf[F64, N] =
  Solver.solves(xStar = xStar, resTol = 1e-8, maxIters = 40) { x => x }

def hostLoop1[N](s0: (I32, Buf[F64, N]), steps: I32): (I32, Buf[F64, N]) =
  Solver.loop(s0, steps) { st => (st._1 + 1, st._2) }

def hostLoop2[N](s0: (I32, Buf[F64, N]), steps: I32): (I32, Buf[F64, N]) =
  Solver.loop(steps = steps, state0 = s0) { (st, k) => (st._1 + k, st._2) }

def timeMarch[N](s0: Buf[F64, N]): Buf[F64, N] =
  Solver.evolve(s0, 100, 10) { s => s }

def deposit[M, E](dst: Buf[F64, M], edges: Buf[I32, E]): Buf[F64, M] =
  dst.scatterAdd(edges) { idx => (idx, 1.0) }

kernel def dummy[N](xs: Buf[F64, N]): F64 = {
  val scaled: F64 = 0.5
  xs.sum * scaled + 0.25d + (0.5f).toF64
}
`
	if _, err := ParseScalaLay(solverSrc); err != nil {
		t.Fatalf("expected valid Solver.* / scatterAdd Pass-1 corpus to typecheck, got: %v", err)
	}

	// Dual-span `.lam` + `.lay` float literal range guard:
	// `1e-30` is valid in F32 (`>= 1.18e-38`) so `.lam` parses cleanly,
	// but specializing `tinyShift` at `F64` in `.lay` violates F64's `[1e-28, 1e35]` range
	// and must cite BOTH `<companion.lam>` AND `<companion.lay>`!
	dualLam := `
package numerics
def tinyShift(x) = x + 1e-30
`
	dualLayF32OK := `
package numerics
kernel def ok32(x: F32): F32 = tinyShift(x)
`
	if _, err := ParseScalaLayWithCompanion(dualLam, dualLayF32OK); err != nil {
		t.Fatalf("expected tinyShift(1e-30) at F32 to succeed, got: %v", err)
	}
	dualLayF64Fail := `
package numerics
kernel def bad64(x: F64): F64 = tinyShift(x)
`
	_, dualErr := ParseScalaLayWithCompanion(dualLam, dualLayF64Fail)
	if dualErr == nil {
		t.Fatalf("expected dual-span F64 literal range error when calling tinyShift(1e-30) at F64")
	}
	if !strings.Contains(dualErr.Error(), "<companion.lam>") || !strings.Contains(dualErr.Error(), "<companion.lay>") {
		t.Fatalf("expected dual-span diagnostic citing both <companion.lam> and <companion.lay>, got: %v", dualErr)
	}

	pass1Errs := []struct {
		name string
		src  string
		want string
	}{
		{
			name: "Bracket indexing buf[i] hint",
			src: `package p
kernel def f[N](xs: Buf[F32, N]): F32 = xs[0]`,
			want: "buf(i)",
		},
		{
			name: "Random indexing on View forbidden",
			src: `package p
kernel def f[N](xs: Buf[F32, N]): F32 = {
  val v = xs.view
  v(0)
}`,
			want: "View",
		},
		{
			name: "1-arg indexing on Buf2D forbidden",
			src: `package p
kernel def f[M, N](mat: Buf2D[F32, M, N]): F32 = mat(0)`,
			want: "2 indices",
		},
		{
			name: "2-arg indexing on 1D Buf forbidden",
			src: `package p
kernel def f[N](xs: Buf[F32, N]): F32 = xs(0, 0)`,
			want: "1 i32 index",
		},
		{
			name: "Buf2D .size forbidden",
			src: `package p
kernel def f[M, N](mat: Buf2D[F32, M, N]): I32 = mat.size`,
			want: "rows",
		},
		{
			name: "If/else returning View forbidden",
			src: `package p
kernel def f[N](c: Bool, a: Buf[F32, N], b: Buf[F32, N]): Buf[F32, N] = {
  val v = if (c) a.view else b.view
  v.toBuf
}`,
			want: "View",
		},
		{
			name: "Capturing buffer-bundle container inside closure forbidden",
			src: `package p
case class Mesh[C](cells: Buf[F64, C], dt: F64)
kernel def f[C](m: Mesh[C]): Buf[F64, C] =
  m.cells.map { c => c + m.dt }`,
			want: "container",
		},
		{
			name: "Capturing View inside closure forbidden",
			src: `package p
kernel def f[N](a: Buf[F32, N], b: Buf[F32, N]): Buf[F32, N] = {
  val v = a.view
  b.map { x => x + v.sum }
}`,
			want: "closure",
		},
		{
			name: "Calling .map on captured Buf inside closure forbidden",
			src: `package p
kernel def f[N](a: Buf[F32, N], b: Buf[F32, N]): Buf[F32, N] =
  b.map { x => a.map { y => y + x }(0) }`,
			want: "closure",
		},
		{
			name: "Calling .toBuf on already-materialized Buf forbidden",
			src: `package p
kernel def f[N](a: Buf[F32, N]): Buf[F32, N] = a.toBuf`,
			want: "View",
		},
		{
			name: "Calling .unzipToBuf on Buf forbidden",
			src: `package p
kernel def f[N](a: Buf[(F32, F32), N]): (Buf[F32, N], Buf[F32, N]) = a.unzipToBuf`,
			want: "unzipToBuf",
		},
		{
			name: "0 until runtime non-witness I32 forbidden",
			src: `package p
kernel def f(k: I32): F32 = (0 until k).map { i => i.toF32 }.sum`,
			want: "until",
		},
		{
			name: "Ambiguous unconstrained float literal",
			src: `package p
kernel def f(k: I32): Bool = {
  val a = 0.5
  a > 0.25
}`,
			want: "ambiguous",
		},
		{
			name: "Direct F64 sub-range literal < 1e-28",
			src: `package p
kernel def f(x: F64): F64 = x + 1e-32d`,
			want: "1e-28",
		},
		{
			name: "Direct F64 super-range literal > 1e35",
			src: `package p
kernel def f(x: F64): F64 = x + 1e36d`,
			want: "1e35",
		},
		{
			name: "Solver.luSolve non-square Buf2D rejected",
			src: `package p
def bad[M, N](a: Buf2D[F64, M, N], b: Buf[F64, M]): Buf[F64, M] = Solver.luSolve(a, b)
kernel def f(x: F64): F64 = x`,
			want: "luSolve",
		},
		{
			name: "scatterAdd non-float destination rejected",
			src: `package p
def bad[M, E](dst: Buf[I32, M], e: Buf[I32, E]): Buf[I32, M] =
  dst.scatterAdd(e) { i => (i, 1) }
kernel def f(x: F32): F32 = x`,
			want: "scatterAdd",
		},
	}

	for _, tc := range pass1Errs {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseScalaLay(tc.src)
			if err == nil {
				t.Fatalf("expected error containing %q, but typechecking succeeded", tc.want)
			}
			if !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.want)) {
				t.Fatalf("expected error containing %q, got: %v", tc.want, err)
			}
		})
	}
}

func TestScalaLayGradPass0AndPass1Diagnostics(t *testing.T) {
	// 1. Valid Pass-0/Pass-1 typechecking of `FacePair.Cot`, `f.Tape` opacity, `f.Grad.{+, *, dot}` (`F64`-widening `dot`):
	validSrc := `package hydro.gradcheck

case class Vec3[T: Float](x: T, y: T, z: T)
case class CellBox(i: I32, j: I32)
case class FacePair(left: I32, right: I32, area: F32, normal: Vec3[F32])
case class MixedPrec(fast: F32, exact: F64)

@grad
def flux(fp: FacePair, box: CellBox, mp: MixedPrec, active: Bool): F64 = {
  val base = (fp.area * fp.normal.x).toF64 + mp.exact + mp.fast.toF64
  select(active, base, 0.0d)
}

def holdTape(fp: FacePair, box: CellBox, mp: MixedPrec): flux.Tape = {
  val (_, t) = flux.fwd(fp, box, mp, active = true)
  t
}

kernel def probeDot(fp: FacePair, dFp: FacePair, box: CellBox, mp: MixedPrec, dMp: MixedPrec): F64 = {
  val t = holdTape(fp, box, mp)
  val g1: flux.Grad = flux.bwd(t, 1.0d)
  val g2: flux.Grad = flux.vjp(fp, box, mp, true)(0.5d)
  val gManual = flux.Grad(fp = FacePair.Cot(area = 0.0f, normal = Vec3(0.0f, 0.0f, 0.0f)), mp = MixedPrec(0.0f, 0.0d))
  val gSum = (g1 + g2) * 2.0d + gManual
  gSum.dot(dFp, dMp)
}
`
	c, err := ParseScalaLay(validSrc)
	if err != nil {
		t.Fatalf("unexpected error on valid Pass-0/Pass-1 @grad program: %v", err)
	}
	if len(c.ScalaGradSpecs) != 1 {
		t.Fatalf("expected 1 ScalaGradSpec, got %d", len(c.ScalaGradSpecs))
	}
	sp := c.ScalaGradSpecs[0]
	if sp.ScalarFloat != "f64" {
		t.Fatalf("expected F64-widening ScalarFloat='f64', got %q", sp.ScalarFloat)
	}
	// Verify zero-float parameters (`box: CellBox` and `active: Bool`) were omitted from `flux.Grad`:
	gradSD, ok := c.ShapeMap()[sp.GradShapeName]
	if !ok {
		t.Fatalf("missing Grad shape %q", sp.GradShapeName)
	}
	if len(gradSD.Slots) != 2 || gradSD.Slots[0].Name != "fp" || gradSD.Slots[1].Name != "mp" {
		t.Fatalf("expected flux.Grad fields (fp, mp), got %+v", gradSD.Slots)
	}

	// 2. Targeted Pass-0/Pass-1 `@grad` rejection diagnostics:
	errCases := []struct {
		name string
		src  string
		want string
	}{
		{
			name: "Calling .fwd on unannotated def",
			src: `package p
def plain(x: F32): F32 = x * 2.0f
kernel def k(x: F32): F32 = plain.fwd(x)._1`,
			want: "requires '@grad'",
		},
		{
			name: "Calling .vjp on exported kernel def from .lay",
			src: `package p
@grad
kernel def entry(x: F32): F32 = x * x
kernel def caller(x: F32): F32 = entry.vjp(x)(1.0f).x`,
			want: "exported host entrypoint",
		},
		{
			name: "Constructing opaque f.Tape directly outside grad block",
			src: `package p
@grad
def f(x: F32): F32 = x * x
kernel def k(x: F32): F32 = {
  val t = f.Tape(x)
  x
}`,
			want: "opaque",
		},
		{
			name: "Inspecting opaque f.Tape field outside grad block",
			src: `package p
@grad
def f(x: F32): F32 = x * x
grad f {
  opaque type Tape = F32
  case class Grad(x: F32)
  def fwd(x: F32): (F32, Tape) = (x * x, 2.0f * x)
  def bwd(tape: Tape, dOut: F32): Grad = Grad(tape * dOut)
}
kernel def leak(x: F32): F32 = {
  val (_, t) = f.fwd(x)
  t + 1.0f
}`,
			want: "f.Tape",
		},
		{
			name: "Boundary tuple mixing I32 and F32 on @grad parameter",
			src: `package p
@grad
def f(pair: (I32, F32)): F32 = pair._2
kernel def k(x: F32): F32 = x`,
			want: "boundary tuple",
		},
		{
			name: "Zero-float @grad return type rejected",
			src: `package p
@grad
def f(x: F32): I32 = 1
kernel def k(x: F32): F32 = x`,
			want: "zero float leaves",
		},
		{
			name: "Generic [T: Float] mixing concrete F32 omits Grad.dot",
			src: `package p
@grad
def mixed[T: Float](x: T, w: F32): T = x
kernel def k(x: F64, w: F32): F64 = {
  val g = mixed.vjp(x, w)(1.0d)
  g.dot(1.0d, 1.0f)
}`,
			want: "dot",
		},
		{
			name: "Custom grad Grad field mismatch",
			src: `package p
@grad
def f(x: F32, flag: Bool): F32 = select(flag, x, 0.0f)
grad f {
  opaque type Tape = Bool
  case class Grad(x: F32, flag: Bool)
  def fwd(x: F32, flag: Bool): (F32, Tape) = (select(flag, x, 0.0f), flag)
  def bwd(tape: Tape, dOut: F32): Grad = Grad(select(tape, dOut, 0.0f), false)
}
kernel def k(x: F32): F32 = f(x, true)`,
			want: "Grad",
		},
		{
			name: "Custom grad bwd signature mismatch",
			src: `package p
@grad
def f(x: F32): F32 = x * x
grad f {
  opaque type Tape = F32
  case class Grad(x: F32)
  def fwd(x: F32): (F32, Tape) = (x * x, 2.0f * x)
  def bwd(tape: Tape, dOut: F64): Grad = Grad(tape)
}
kernel def k(x: F32): F32 = f(x)`,
			want: "bwd",
		},
		{
			name: "Solver.solves rejects non-float I32 state leaf",
			src: `package p
kernel def bad[N](u: Buf[F64, N]): (I32, Buf[F64, N]) =
  Solver.solves((0, u), 1e-8, 30) { st => st }`,
			want: "pure-float",
		},
		{
			name: "Solver.solves rejects unmaterialized View state",
			src: `package p
kernel def bad[N](u: Buf[F64, N]): Buf[F64, N] = {
  val v = Solver.solves(u.view, 1e-8, 30) { x => x }
  v.toBuf
}`,
			want: "unmaterialized 'View'",
		},
		{
			name: "Solver.loop rejects 3-parameter closure",
			src: `package p
kernel def bad[N](u: Buf[F64, N]): Buf[F64, N] =
  Solver.loop(u, 4) { (a, b, c) => a }`,
			want: "1 parameter",
		},
		{
			name: "Solver.loop rejects unmaterialized View state",
			src: `package p
kernel def bad[N](u: Buf[F64, N]): Buf[F64, N] = {
  val v = Solver.loop(u.view, 4) { (x, k) => x }
  v.toBuf
}`,
			want: "unmaterialized 'View'",
		},
	}

	for _, tc := range errCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseScalaLay(tc.src)
			if err == nil {
				t.Fatalf("expected error containing %q, but succeeded", tc.want)
			}
			if !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.want)) {
				t.Fatalf("expected error containing %q, got: %v", tc.want, err)
			}
		})
	}
}
