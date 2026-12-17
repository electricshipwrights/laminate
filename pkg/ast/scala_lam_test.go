package ast

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestScalaLamParserDeclarationsAndExpressions(t *testing.T) {
	src := `
// Standalone Scala-lite .lam value math module
package stdlib.complex

/* Multi-line block comment:
   verifies case class, extension, val, def, newline elision, shadowing, and destructuring */

case class Complex(re, im) {
  def +(o) = Complex(re + o.re, im + o.im)
  def -(o) = Complex(re - o.re, im - o.im)
  def *(o) = Complex(
    re * o.re - im * o.im,
    re * o.im + im * o.re,
  )
  def unary_- = Complex(-re, -im)
  def normSq = re * re + im * im
  def norm = normSq.sqrt
}

extension (x: Float) {
  def cis = Complex(x.cos, x.sin)
}

extension (x: Num) {
  def sq = x * x
}

extension (arr: Arr) {
  def headPlusTail = arr(0) + arr(arr.size - 1)
}

val Weights3 = Arr(0.25, 0.5, 0.25)

def twoPi = 6.283185307179586

def lerp(a, b)(t) = a + (b - a) * t

def makePairArr(x) = Arr((x, 1.0), (x + 1.0, 2.0))

def demoAll(x, flag) = {
  // Local val shadowing lowers cleanly to fresh SSA names
  val x = x + 1.0
  val x = x * 2.0
  val (a, (b, _)) = (x, (3.0, 99))
  val z0 = Complex(im = b, re = a)
  val z1 = -z0.copy(im = 1.5)
  val chained = (0 until 3)
    .zip(Weights3)
    .map { (i, w) =>
      (i.toF64 + 1.0) * w.toF64
    }
    .foldLeft(0.0) { (acc, v) =>
      acc + v
    }
  val picked = makePairArr(chained)(1)._1
  val mix = lerp(b = picked, a = twoPi)(t = 0.5)
  val root = mix.solves(resTol = 1e-9) { s => s - mix }
  if (flag && z1 != z0)
    select(onFalse = 0.0, cond = true, onTrue = root + z1.norm.toF64)
  else {
    val fallback = 0.0
    fallback
  }
}
`
	c, err := ParseScalaLam(src)
	if err != nil {
		t.Fatalf("ParseScalaLam failed: %v", err)
	}
	if c.Dialect != DialectScala {
		t.Fatalf("expected DialectScala, got %v", c.Dialect)
	}
	if c.Package != "stdlib.complex" || c.Module != "stdlib__complex" {
		t.Fatalf("unexpected package/module: pkg=%q mod=%q", c.Package, c.Module)
	}
	if len(c.Shapes) != 1 || c.Shapes[0].Name != "Complex" || !c.Shapes[0].Untyped {
		t.Fatalf("expected 1 untyped Complex shape, got %+v", c.Shapes)
	}
	if len(c.Consts) != 1 || c.Consts[0].Name != "Weights3" {
		t.Fatalf("expected constant Weights3, got %+v", c.Consts)
	}
	im := c.InstanceMethodMap()
	for _, wantKey := range []string{
		"Complex>>+",
		"Complex>>-",
		"Complex>>*",
		"Complex>>unary_-",
		"Complex>>normSq",
		"Complex>>norm",
		"Float>>cis",
		"Number>>sq",
		"Array>>headPlusTail",
	} {
		if _, ok := im[wantKey]; !ok {
			t.Fatalf("missing expected instance/extension method %q in %v", wantKey, im)
		}
	}
	mm := c.ModuleMethodMap()
	for _, wantFn := range []string{"twoPi", "lerp", "makePairArr", "demoAll"} {
		if _, ok := mm["stdlib__complex."+wantFn]; !ok {
			t.Fatalf("missing expected top-level function %q", wantFn)
		}
	}

	led := c.ComputeLedger()
	if led.StaticUnits <= 0 || led.ShapePlumbUnits != 3 {
		t.Fatalf("unexpected L_static ledger: %+v", led)
	}
}

func TestScalaLamNewlineElisionLeadingUnaryMinus(t *testing.T) {
	// `val y = x\n-y` MUST parse as `val y = x; -y`, NOT `val y = x - y` with missing final expr!
	src := `
def negViaVal(x) = {
  val y = x
  -y
}

def trailingMinusContinues(a, b) = {
  val d = a -
    b
  d
}

def leadingPlusContinues(a, b) = {
  val s = a
    + b
  s
}
`
	c, err := ParseScalaLam(src)
	if err != nil {
		t.Fatalf("ParseScalaLam failed: %v", err)
	}
	mm := c.ModuleMethodMap()
	negMD := mm["main.negViaVal"]
	if len(negMD.Body.Assigns) != 1 || negMD.Body.Result.Op != OpNeg {
		t.Fatalf("expected `val y = x` followed by `-y` (OpNeg), got assigns=%+v result=%+v", negMD.Body.Assigns, negMD.Body.Result)
	}
	subMD := mm["main.trailingMinusContinues"]
	if len(subMD.Body.Assigns) != 1 || subMD.Body.Assigns[0].Value.Op != OpSub {
		t.Fatalf("expected trailing `-` to continue expression across newline, got %+v", subMD.Body)
	}
	addMD := mm["main.leadingPlusContinues"]
	if len(addMD.Body.Assigns) != 1 || addMD.Body.Assigns[0].Value.Op != OpAdd {
		t.Fatalf("expected leading `+` to continue expression across newline, got %+v", addMD.Body)
	}
}

func TestScalaLamMultiPackageLoaderAndStratification(t *testing.T) {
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

	mustWrite("laminate.toml", "[workspace]\nname = \"test\"\n")
	mustWrite("stdlib/complex.lam", `
package stdlib.complex

case class Complex(re, im) {
  def +(o) = Complex(re + o.re, im + o.im)
  def *(o) = Complex(re * o.re - im * o.im, re * o.im + im * o.re)
  def normSq = re * re + im * im
}

val Tol = 1e-6

def fromPolar(r, theta) = Complex(r * theta.cos, r * theta.sin)
def unusedHelper(x) = x + 42.0
`)

	mustWrite("stdlib/vec3/vec3.lam", `
package stdlib.vec3

case class Vec3(x, y, z) {
  def +(o) = Vec3(x + o.x, y + o.y, z + o.z)
  def *(s) = Vec3(x * s, y * s, z * s)
}

val Tol = 1e-9

def dot3(a, b) = a.x * b.x + a.y * b.y + a.z * b.z
`)

	// Companion package `hydro.panel` with BOTH `panel.lam` and `panel.lay`:
	// `.lam` importers must load ONLY `panel.lam` and ignore `panel.lay` (§2.3)!
	mustWrite("hydro/panel.lam", `
package hydro.panel

import stdlib.vec3.*

case class Panel(p0, p1, p2, p3)

extension (p: Panel) {
  def center = (p.p0 + p.p1 + p.p2 + p.p3) * 0.25
}
`)
	mustWrite("hydro/panel.lay", `
package hydro.panel
// Contains .lay-only kernel syntax that .lam must never load
kernel def panelAreas[P](panels: Buf[Panel[Vec3[F64]], P]): Buf[F64, P] = panels.map { p => 1.0 }
`)

	// Pure `.lay`-only package with NO `.lam` half: importing from `.lam` must fail stratification!
	mustWrite("hydro/onlylay.lay", `
package hydro.onlylay
kernel def dummy[N](x: Buf[F32, N]): Buf[F32, N] = x
`)

	entryPath := mustWrite("hydro/kochin.lam", `
package hydro.kochin

import stdlib.complex.{Complex, fromPolar as polar}
import stdlib.complex as cx
import stdlib.vec3 as v3
import hydro.panel.*

extension (v: v3.Vec3) {
  def xyPhase(kx, ky) = polar(theta = v.x * kx + v.y * ky, r = 1.0)
}

def evalPanelMode(panel, kx, ky) = {
  val c = panel.center
  val ph = c.xyPhase(kx, ky)
  val tolSum = cx.Tol + v3.Tol
  ph + Complex(tolSum, 0.0)
}
`)

	c, err := LoadScalaLamFile(entryPath)
	if err != nil {
		t.Fatalf("LoadScalaLamFile failed: %v", err)
	}
	if c.Package != "hydro.kochin" || c.Module != "hydro__kochin" {
		t.Fatalf("unexpected package/module: %q / %q", c.Package, c.Module)
	}
	// Verify tree-shaking removed `unusedHelper` while keeping `fromPolar`, `Complex`, `Vec3`, `Panel`, and both colliding `Tol` constants!
	if _, kept := c.ModuleMethodMap()["stdlib__complex.unusedHelper"]; kept {
		t.Fatalf("expected unused imported def 'unusedHelper' to be tree-shaken")
	}
	if _, ok := c.ModuleMethodMap()["stdlib__complex.fromPolar"]; !ok {
		t.Fatalf("expected aliased selective import 'fromPolar' to be retained")
	}
	if len(c.Consts) != 2 {
		t.Fatalf("expected both disambiguated Tol constants to be retained, got %+v", c.Consts)
	}

	// 1. Stratification check: importing `.lay`-only package from `.lam` MUST fail!
	_, err = ParseScalaLamWithDir(`
package hydro.bad
import hydro.onlylay.*
def f(x) = x
`, filepath.Join(tmp, "hydro"))
	if err == nil || !strings.Contains(err.Error(), "stratification violation") {
		t.Fatalf("expected stratification error importing .lay-only package, got: %v", err)
	}

	// 2. Transitive extension coherence check: duplicate `(Complex, normSq)` across packages MUST fail!
	_, err = ParseScalaLamWithDir(`
package hydro.dupext
import stdlib.complex.*
extension (z: Complex) {
  def normSq = z.re
}
`, filepath.Join(tmp, "hydro"))
	if err == nil || !strings.Contains(err.Error(), "Complex.normSq") {
		t.Fatalf("expected extension coherence conflict on Complex.normSq, got: %v", err)
	}

	// 3. Ambiguous wildcard import check (`Tol` exported by both `stdlib.complex.*` and `stdlib.vec3.*`):
	_, err = ParseScalaLamWithDir(`
package hydro.ambig
import stdlib.complex.*
import stdlib.vec3.*
def f(x) = x + Tol
`, filepath.Join(tmp, "hydro"))
	if err == nil || !strings.Contains(err.Error(), "ambiguous") {
		t.Fatalf("expected ambiguous wildcard import error on Tol, got: %v", err)
	}

	// 4. Cyclic package import check:
	mustWrite("cyc/a.lam", "package cyc.a\nimport cyc.b.*\ndef fa(x) = fb(x)\n")
	mustWrite("cyc/b.lam", "package cyc.b\nimport cyc.a.*\ndef fb(x) = fa(x)\n")
	_, err = LoadScalaLamFile(filepath.Join(tmp, "cyc/a.lam"))
	if err == nil || !strings.Contains(err.Error(), "cyclic package import") {
		t.Fatalf("expected cyclic package import error, got: %v", err)
	}
}

func TestScalaLamTargetedSubsetAndStratificationDiagnostics(t *testing.T) {
	cases := []struct {
		name    string
		src     string
		wantSub string
	}{
		{
			name:    "double_underscore",
			src:     "def bad__name(x) = x",
			wantSub: "double underscore '__'",
		},
		{
			name:    "var_keyword",
			src:     "def f(x) = { var y = x; y }",
			wantSub: "'var' mutable variables are not supported",
		},
		{
			name:    "while_keyword",
			src:     "def f(x) = { while (x > 0) x }",
			wantSub: "'while' loops are not supported",
		},
		{
			name:    "for_keyword",
			src:     "def f(x) = { for (i <- 0 until 4) x }",
			wantSub: "'for' loops/comprehensions are not supported",
		},
		{
			name:    "return_keyword",
			src:     "def f(x) = { return x }",
			wantSub: "'return' statements are not supported",
		},
		{
			name:    "match_keyword",
			src:     "def f(x) = x match { }",
			wantSub: "'match' pattern matching is not supported",
		},
		{
			name:    "case_pattern_in_lambda",
			src:     "def f(a) = a.map { case (x, y) => x + y }",
			wantSub: "pattern 'case' is not supported",
		},
		{
			name:    "placeholder_underscore_lambda",
			src:     "def f(a) = a.map(_ + 1)",
			wantSub: "placeholder '_' lambda syntax",
		},
		{
			name:    "scanLeft_rejected",
			src:     "def f(a) = a.scanLeft(0) { (acc, x) => acc + x }",
			wantSub: "'.scanLeft' is not supported",
		},
		{
			name:    "lowercase_top_val",
			src:     "val gauss9 = Arr(1.0, 2.0)",
			wantSub: "must use UpperCamelCase",
		},
		{
			name:    "type_annot_case_class",
			src:     "case class Complex(re: F64, im: F64)",
			wantSub: "type annotations (': Type') are forbidden",
		},
		{
			name:    "type_annot_def_param",
			src:     "def f(x: F64) = x",
			wantSub: "type annotations (': Type') are forbidden",
		},
		{
			name:    "type_annot_def_return",
			src:     "def f(x): F64 = x",
			wantSub: "return type annotations (': Type') are forbidden",
		},
		{
			name:    "type_annot_local_val",
			src:     "def f(x) = { val y: F64 = x; y }",
			wantSub: "type annotations (': Type') are forbidden",
		},
		{
			name:    "type_params_in_lam",
			src:     "def f[T](x) = x",
			wantSub: "type/dimension parameter clauses '[...]' are forbidden",
		},
		{
			name:    "kernel_def_in_lam",
			src:     "kernel def k(x) = x",
			wantSub: "'kernel def' entrypoints are only allowed in typed .lay",
		},
		{
			name:    "at_grad_in_lam",
			src:     "@grad def f(x) = x",
			wantSub: "'@grad' annotations are only allowed",
		},
		{
			name:    "at_synthesized_rejected",
			src:     "@synthesized grad f { }",
			wantSub: "'@synthesized' blocks are inspection-only",
		},
		{
			name:    "grad_block_in_lam",
			src:     "grad f { }",
			wantSub: "'grad' override blocks are only allowed in typed .lay",
		},
		{
			name:    "type_alias_in_lam",
			src:     "type Real = F64",
			wantSub: "'type' / 'opaque type' declarations are only allowed in typed .lay",
		},
		{
			name:    "float_suffix_in_lam",
			src:     "def f(x) = x + 0.5f",
			wantSub: "float literal suffix 'f' is only valid in typed .lay",
		},
		{
			name:    "malformed_trailing_dot_float",
			src:     "def f(x) = x + 1.",
			wantSub: "malformed float literal",
		},
		{
			name:    "untethered_extension",
			src:     "extension (x) { def twice = x + x }",
			wantSub: "requires a nominal receiver tag",
		},
		{
			name:    "lay_type_extension_in_lam",
			src:     "extension (x: F32) { def twice = x + x }",
			wantSub: "concrete .lay type \"F32\" cannot be used as a .lam extension receiver tag",
		},
		{
			name:    "non_zero_until_lower_bound",
			src:     "def f() = 1 until 5",
			wantSub: "'until' range lower bound must be integer literal 0",
		},
		{
			name:    "chained_relational_cmp",
			src:     "def f(a, b, c) = a < b < c",
			wantSub: "relational comparisons ('<', '<=', '>', '>=') cannot be chained",
		},
		{
			name:    "chained_equality_cmp",
			src:     "def f(a, b, c) = a == b == c",
			wantSub: "equality operators ('==', '!=') are non-associative",
		},
		{
			name:    "if_without_else",
			src:     "def f(c, x) = if (c) x",
			wantSub: "always requires an 'else' branch",
		},
		{
			name:    "bare_non_final_expr_in_block",
			src:     "def f(x) = { x + 1; x + 2 }",
			wantSub: "bare non-final expression",
		},
		{
			name:    "trailing_val_in_block",
			src:     "def f(x) = { val y = x + 1 }",
			wantSub: "cannot end with a 'val' binding",
		},
		{
			name:    "destructure_case_class_as_tuple",
			src:     "case class Complex(re, im)\ndef f(x) = { val (r, i) = Complex(x, 0.0); r }",
			wantSub: "cannot destructure case class Complex",
		},
		{
			name:    "redefine_builtin_float_plus",
			src:     "extension (x: Float) { def +(y) = x }",
			wantSub: "cannot redefine built-in primitive 'Float.+'",
		},
		{
			name:    "redefine_case_class_solves",
			src:     "case class Foo(a) { def solves(t) = a }",
			wantSub: "cannot redefine built-in primitive 'Foo.solves'",
		},
		{
			name:    "solver_in_lam",
			src:     "def f(a, b) = Solver.luSolve(a, b)",
			wantSub: "'Solver.luSolve' is a .lay stage solver",
		},
		{
			name:    "lay_toBuf_in_lam",
			src:     "def f(a) = a.toBuf",
			wantSub: "'.toBuf' is a .lay buffer/view stage operation",
		},
		{
			name:    "direct_recursion_rejected",
			src:     "def loop(x) = loop(x - 1.0)",
			wantSub: "cyclic method definition",
		},
		{
			name:    "operator_recursion_rejected",
			src:     "case class Bad(x) { def +(o) = this + o }",
			wantSub: "cyclic method definition",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseScalaLam(tc.src)
			if err == nil {
				t.Fatalf("expected error containing %q, but ParseScalaLam succeeded", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("expected error containing %q, got: %v", tc.wantSub, err)
			}
		})
	}
}
