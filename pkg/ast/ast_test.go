package ast

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestScalaPrecedenceLiteralsAndBoundaryRanges(t *testing.T) {
	// 1. Comments, scientific literals, unary/postfix precedence, and binary precedence:
	// `a + b * c == d && e < f` -> `((a + (b * c)) == d) && (e < f)`.
	b, err := ParseScalaBody(`a + b * c == d && e < f`, "a", "b", "c", "d", "e", "f")
	if err != nil {
		t.Fatalf("ParseScalaBody precedence failed: %v", err)
	}
	if b.Result.Op != OpAnd ||
		b.Result.Receiver.Op != OpEq ||
		b.Result.Receiver.Receiver.Op != OpAdd ||
		b.Result.Receiver.Receiver.Args[0].Op != OpMul ||
		b.Result.Args[0].Op != OpLt {
		t.Fatalf("unexpected precedence AST: %+v", b.Result)
	}

	// 2. Boundary float literals `0.0`, `-0.0`, `1e-28`, `1e35` accepted at `F64` (`Buf[Complex[F64], N]`).
	lamSrc := `
package geomtest

case class Complex(re, im) {
  def +(other) = Complex(re + other.re, im + other.im)
}
`
	laySrc := `
package geomtest

/* Multi-line block
   comment */
kernel def widen[N](pts: Buf[Complex[F64], N]): Complex[F64] = {
  val z = pts(0) + Complex(0.0 + -0.0 + 1e-28, 1e35)
  z
}
`
	if _, err := ParseScalaLayWithCompanion(lamSrc, laySrc); err != nil {
		t.Fatalf("boundary float literals and Buf[Complex[F64], N] should typecheck: %v", err)
	}

	// 3. ManglePackageName injective `__` mangling (§8.1).
	if got := ManglePackageName("hydro.kochin"); got != "hydro__kochin" {
		t.Fatalf("ManglePackageName(hydro.kochin) = %q, want hydro__kochin", got)
	}
	if ManglePackageName("a.b") == ManglePackageName("a_b") {
		t.Fatalf("ManglePackageName(a.b) collided with ManglePackageName(a_b)")
	}
}

func TestScalaGrammarAndTypeRejections(t *testing.T) {
	layCases := []struct {
		name    string
		src     string
		wantSub string
	}{
		{"var_rejected", `package p; kernel def f(x: F32): F32 = { var y = x; y }`, "'var'"},
		{"while_rejected", `package p; kernel def f(x: F32): F32 = { while (x > 0.0) x }`, "'while'"},
		{"return_rejected", `package p; kernel def f(x: F32): F32 = { return x }`, "'return'"},
		{"match_rejected", `package p; kernel def f(x: F32): F32 = { x match { } }`, "'match'"},
		{"double_underscore", `package p; kernel def f__bad(x: F32): F32 = x`, "'__'"},
		{"lit_underflow_df64", `package p; kernel def f(): F64 = 1e-30`, "1e-28"},
		{"lit_neg_underflow_df64", `package p; kernel def f(): F64 = -1e-29`, "1e-28"},
		{"lit_overflow_df64", `package p; kernel def f(): F64 = 1e36`, "1e35"},
		{"lit_neg_overflow_df64", `package p; kernel def f(): F64 = -3.4e38`, "1e35"},
		{"non_assoc_cmp", `package p; kernel def f(x: F32): Bool = 0.0 < x < 1.0`, "chained"},
		{"dead_nonfinal_expr", `package p; kernel def f(x: F32): F32 = { x + 1.0; x }`, "'val'"},
		{"trailing_val", `package p; kernel def f(x: F32): F32 = { val y = x }`, "final"},
		{"unbound_ident", `package p; kernel def f(x: F32): F32 = y + x`, "unbound"},
		{"direct_cycle", `package p; def a(x: F32): F32 = a(x); kernel def k(x: F32): F32 = a(x)`, "cycl"},
		{"mutual_cycle", `package p; def a(x: F32): F32 = b(x); def b(x: F32): F32 = a(x); kernel def k(x: F32): F32 = a(x)`, "cycl"},
		{"unknown_method", `package p; kernel def f(x: F32): F32 = x.bogusSelector`, "bogusSelector"},
		{"leading_dot_float", `package p; kernel def f(): F32 = .5`, `"."`},
		{"unbound_return_dim", `package p; kernel def f(x: F32): Buf[F32, N] = (0 until 4).map { _ => x }.toBuf`, "N"},
		{"product_dim_buf", `package p; kernel def f[N](xs: Buf[F32, N*N]): F32 = 0.0f`, "']'"},
		{"arr_product_dim_slot", `package p; case class Bad[N](a: Arr[F32, N*N]); kernel def f(): F32 = 0.0f`, "']'"},
		{"int_param_type_in_lay", `package p; kernel def f(n: Int): I32 = n`, "Int"},
		{"float_param_type_in_lay", `package p; kernel def f(x: Float): F32 = x`, "Float"},
		{"this_inside_kernel", `package p; kernel def f(x: F32): F32 = this`, "this"},
		{"package_name_as_value", `package p; kernel def f(x: F32): F32 = p`, "unbound"},
		{"reserved_grad_shape", `package p; case class Foo__Grad(x: F32); kernel def f(x: F32): F32 = x`, "'__'"},
		{"self_read_in_initializer", `package p; kernel def f(x: F32): F32 = { val y = y + 1.0f; y }`, "unbound"},
		{"outer_mutation_in_lambda", `package p; kernel def f(x: F32): F32 = { val y = x; Arr(1.0f).map { e => y = e }(0) }`, "mutable assignment"},
		{"reserved_cast_slot_name", `package p; case class B(toF64: F32); kernel def f(): F32 = 0.0f`, "reserved"},
		{"reserved_solves_slot_name", `package p; case class B(solves: F32); kernel def f(): F32 = 0.0f`, "reserved"},
		{"ctor_def_overlap", `package p; case class Complex(re: F32, im: F32); def Complex(re: F32, im: F32): F32 = re; kernel def f(): F32 = 0.0f`, "lowercamelcase"},
	}

	for _, tc := range layCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseScalaLay(tc.src)
			if err == nil || !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.wantSub)) {
				t.Fatalf("ParseScalaLay(%s): got err=%v, want substring %q", tc.name, err, tc.wantSub)
			}
		})
	}

	// Companion `.lam` + `.lay` field-mismatch rejection:
	if _, err := ParseScalaLayWithCompanion(
		`package p; case class Pair(a, b)`,
		`package p; case class Pair(a: F32, c: F32); kernel def k(p: Pair): F32 = p.a`,
	); err == nil || !strings.Contains(err.Error(), "Pair") {
		t.Fatalf("expected companion field-name mismatch rejection, got %v", err)
	}

	// Multi-file import cycle (both wildcard and module-qualified) + duplicate case class across packages + bundled `stdlib` resolution outside repo:
	tmpDir := t.TempDir()
	aPath := filepath.Join(tmpDir, "a.lam")
	bPath := filepath.Join(tmpDir, "b.lam")
	if err := os.WriteFile(aPath, []byte("package a\nimport b as B\ndef fa(x) = B.fb(x)\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bPath, []byte("package b\nimport a as A\ndef fb(x) = A.fa(x)\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadScalaLamFile(aPath); err == nil || !strings.Contains(strings.ToLower(err.Error()), "cycl") {
		t.Fatalf("expected multi-file qualified import cycle rejection, got %v", err)
	}

	dupDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dupDir, "laminate.toml"), []byte("[workspace]\nname = \"dup\"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dupDir, "p1.lam"), []byte("package p1\ncase class Shared(x)\ndef f1(s) = s.x\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dupDir, "p2.lam"), []byte("package p2\ncase class Shared(y)\ndef f2(s) = s.y\n"), 0644); err != nil {
		t.Fatal(err)
	}
	appDup := filepath.Join(dupDir, "app.lay")
	if err := os.WriteFile(appDup, []byte("package app\nimport p1 as P1\nimport p2 as P2\nkernel def k(x: F32): F32 = x\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadCorpusFile(appDup); err == nil || !strings.Contains(err.Error(), "duplicate case class") {
		t.Fatalf("expected duplicate case class across packages rejection, got %v", err)
	}

	extDir := t.TempDir()
	extLay := filepath.Join(extDir, "standalone.lay")
	if err := os.WriteFile(extLay, []byte(`
package standalone
import stdlib.math.*
import stdlib.complex.*
kernel def unitCis(theta: F32): Complex[F32] = theta.cis
`), 0644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadCorpusFile(extLay); err != nil {
		t.Fatalf("expected bundled stdlib to resolve outside repo without -stdlib flag, got: %v", err)
	}

	// Built-in primitive redefinition rejected in `.lam`:
	if _, err := ParseScalaLam(`
package p
extension (x: Float) {
  def +(other) = other
}
`); err == nil || !strings.Contains(err.Error(), "built-in") {
		t.Fatalf("expected primitive redefinition rejection, got %v", err)
	}
}

func TestDAGSortAndIdentifierLengthInvariantLedger(t *testing.T) {
	lamSrc := `
package geometry

case class Complex(re, im) {
  def normSq = re.sq + im.sq
}

extension (theta: Float) {
  def cis = Complex(theta.cos, theta.sin)
}

extension (x: Num) {
  def sq = x * x
}
`
	laySrc := `
package geometry

kernel def rotatePoints[N](pts: Buf[Complex[F32], N], phi: F32): Buf[Complex[F32], N] = {
  val rot = phi.cis
  pts.map { p => Complex(rot.re * p.re - rot.im * p.im, rot.re * p.im + rot.im * p.re) }
}
`
	c, err := ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion: %v", err)
	}
	// `Number>>sq` must be sorted before `Complex>>normSq` in the call DAG.
	sqIdx, normIdx := -1, -1
	for i, m := range c.Methods {
		if m.Key() == "Number>>sq" {
			sqIdx = i
		}
		if m.Key() == "Complex>>normSq" {
			normIdx = i
		}
	}
	if sqIdx < 0 || normIdx < 0 || sqIdx > normIdx {
		t.Fatalf("expected Number>>sq (%d) before Complex>>normSq (%d)", sqIdx, normIdx)
	}

	// Identifier-length invariance of `L_static` (`ComputeUnits` and `PlumbingUnits`):
	shortLam := `
package s
case class C(r, i) {
  def m(b) = C(r * b.r - i * b.i, r * b.i + i * b.r)
}
`
	shortLay := `
package s
kernel def k[N](a: Buf[C[F32], N], p: F32): Buf[C[F32], N] = {
  val q = C(p.cos, p.sin)
  a.map { z => q.m(z) }
}
`
	longLam := `
package longPackageName
case class ComplexPhasor2D(realComponent, imaginaryComponent) {
  def multiplyByPhasor(secondOperand) = ComplexPhasor2D(
    realComponent * secondOperand.realComponent - imaginaryComponent * secondOperand.imaginaryComponent,
    realComponent * secondOperand.imaginaryComponent + imaginaryComponent * secondOperand.realComponent,
  )
}
`
	longLay := `
package longPackageName
kernel def rotateComplexArray[NumberOfPoints](
  inputPointArray: Buf[ComplexPhasor2D[F32], NumberOfPoints],
  rotationAngleRadians: F32,
): Buf[ComplexPhasor2D[F32], NumberOfPoints] = {
  val unitRotationPhasor = ComplexPhasor2D(rotationAngleRadians.cos, rotationAngleRadians.sin)
  inputPointArray.map { currentPoint => unitRotationPhasor.multiplyByPhasor(currentPoint) }
}
`
	cShort, err := ParseScalaLayWithCompanion(shortLam, shortLay)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(short): %v", err)
	}
	cLong, err := ParseScalaLayWithCompanion(longLam, longLay)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion(long): %v", err)
	}
	lShort := cShort.ComputeLedger()
	lLong := cLong.ComputeLedger()
	if lShort.ComputeUnits != lLong.ComputeUnits || lShort.PlumbingUnits != lLong.PlumbingUnits {
		t.Fatalf("L_static is NOT identifier-length-invariant: short=(%d, %d) vs long=(%d, %d)",
			lShort.ComputeUnits, lShort.PlumbingUnits, lLong.ComputeUnits, lLong.PlumbingUnits)
	}
}

func TestPackagesDiamondTreeShakingCompanionAndStratification(t *testing.T) {
	dir := t.TempDir()
	stdDir := filepath.Join(dir, "stdlib")
	appDir := filepath.Join(dir, "app")
	for _, d := range []string{stdDir, appDir} {
		if err := os.MkdirAll(d, 0755); err != nil {
			t.Fatal(err)
		}
	}
	write := func(p, s string) {
		t.Helper()
		if err := os.WriteFile(p, []byte(s), 0644); err != nil {
			t.Fatal(err)
		}
	}
	write(filepath.Join(dir, "laminate.toml"), "[workspace]\nname = \"ast_pkg_test\"\n")

	// 1. Diamond package import, alias, & dead-definition tree-shaking.
	write(filepath.Join(stdDir, "math_core.lam"), `
package stdlib.math_core

extension (x: Num) {
  def sq = x * x
  def unusedCube = x * x * x
}
`)
	write(filepath.Join(stdDir, "complex.lam"), `
package stdlib.complex

import stdlib.math_core.*

case class Complex(re, im) {
  def normSq = re.sq + im.sq
}

def complexZero() = Complex(0.0, 0.0)
def unusedFactory(r) = Complex(r, 0.0)
`)
	write(filepath.Join(stdDir, "geom_util.lam"), `
package stdlib.geom_util

import stdlib.math_core.*
import stdlib.complex.*

def unitCircleAt(theta) = Complex(theta.cos, theta.sin)
`)

	appPath := filepath.Join(appDir, "main.lay")
	write(appPath, `
package app

import stdlib.math_core.*
import stdlib.complex.*
import stdlib.geom_util as geom

kernel def distSqFromUnit(theta: F32, target: Complex[F32]): F32 = {
  val p = geom.unitCircleAt(theta)
  val z = complexZero()
  Complex(p.re - target.re + z.re, p.im - target.im + z.im).normSq
}
`)

	c, err := LoadCorpusFile(appPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile(diamond): %v", err)
	}
	im := c.InstanceMethodMap()
	mm := c.ModuleMethodMap()
	if _, ok := im["Number>>sq"]; !ok {
		t.Fatalf("expected reachable Number>>sq")
	}
	if _, ok := mm["stdlib__complex.complexZero"]; !ok {
		t.Fatalf("expected reachable stdlib__complex.complexZero, got %v", mm)
	}
	if _, ok := mm["stdlib__geom_util.unitCircleAt"]; !ok {
		t.Fatalf("expected reachable stdlib__geom_util.unitCircleAt, got %v", mm)
	}
	if _, ok := im["Number>>unusedCube"]; ok {
		t.Fatalf("expected Number>>unusedCube to be tree-shaken")
	}
	if _, ok := mm["stdlib__complex.unusedFactory"]; ok {
		t.Fatalf("expected stdlib__complex.unusedFactory to be tree-shaken")
	}

	// ExtraRoots retains an otherwise-unused imported function.
	cExtra, err := LoadCorpusFileWithRoots(appPath, "stdlib__complex.unusedFactory")
	if err != nil {
		t.Fatalf("LoadCorpusFileWithRoots: %v", err)
	}
	if _, ok := cExtra.ModuleMethodMap()["stdlib__complex.unusedFactory"]; !ok {
		t.Fatalf("expected stdlib__complex.unusedFactory retained via extraRoots")
	}

	// 2. Same-directory `rankine.lam` + `rankine.lay` = two halves of one module `app.rankine`!
	write(filepath.Join(appDir, "rankine.lam"), `
package app.rankine

case class Panel(area)

def panelWeight(p) = p.area * 0.5
`)
	layPath := filepath.Join(appDir, "rankine.lay")
	write(layPath, `
package app.rankine

def stageTotal[N](panels: Buf[Panel[F32], N]): Buf[F32, N] = {
  panels.map { p => panelWeight(p) }
}

kernel def solvePanels[N](panels: Buf[Panel[F32], N]): Buf[F32, N] = {
  stageTotal(panels)
}
`)
	cLay, err := LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile(paired rankine.lay + rankine.lam): %v", err)
	}
	if cLay.Package != "app.rankine" || cLay.Module != "app__rankine" {
		t.Fatalf("expected package app.rankine (module app__rankine), got pkg=%s mod=%s", cLay.Package, cLay.Module)
	}

	// 3. `.lam` importing `.lay`-only package must fail stratification (§2.3).
	write(filepath.Join(appDir, "only_lay.lay"), `
package app.only_lay
kernel def k(x: F32): F32 = x
`)
	badStrat := filepath.Join(appDir, "bad_strat.lam")
	write(badStrat, `
package app.bad_strat
import app.only_lay.*
def f(x) = x
`)
	if _, err := LoadCorpusFile(badStrat); err == nil || !strings.Contains(err.Error(), "stratification") {
		t.Fatalf("expected stratification error, got %v", err)
	}
}

func TestLocalValShadowingClearsPreviousShapeType(t *testing.T) {
	lamSrc := `
package shadow

case class A(p, q)
case class B(r)

val UnitA = A(1.0, 0.0)

def foo(b) = {
  val x = A(1.0, 2.0)
  val x = b
  val y = A(3.0, 4.0)
  val (y, _) = (b, 1.0)
  val inner = {
    val x = b
    x.r
  }
  x.r + y.r + inner
}
`
	laySrc := `
package shadow

kernel def entry(b: B[F32]): F32 = {
  val ua: A[F32] = UnitA
  foo(b) + ua.p
}
`
	c, err := ParseScalaLayWithCompanion(lamSrc, laySrc)
	if err != nil {
		t.Fatalf("ParseScalaLayWithCompanion failed on local val shadowing: %v", err)
	}
	if len(c.Consts) == 0 || c.Consts[0].Value.SendKind != SendShapeCtor {
		t.Fatalf("expected post-DAG Consts[0] to retain SendShapeCtor, got %+v", c.Consts)
	}
}
