package ast

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func initTestPrimitives() {
	SetActivePrimitives([]PrimitiveInfo{
		{Name: "+", Category: "arith", Effect: "a + b", Desc: "add"},
		{Name: "-", Category: "arith", Effect: "a - b", Desc: "sub"},
		{Name: "*", Category: "arith", Effect: "a * b", Desc: "mul"},
		{Name: "/", Category: "arith", Effect: "a / b", Desc: "div"},
		{Name: "%", Category: "arith", Effect: "a % b", Desc: "mod"},
		{Name: "negated", Category: "arith", Effect: "x negated", Desc: "negate"},
		{Name: "sin", Category: "math", Effect: "x sin", Desc: "sin"},
		{Name: "cos", Category: "math", Effect: "x cos", Desc: "cos"},
		{Name: "exp", Category: "math", Effect: "x exp", Desc: "exp"},
		{Name: "sqrt", Category: "math", Effect: "x sqrt", Desc: "sqrt"},
		{Name: "f32", Category: "prec", Effect: "x f32", Desc: "cast to f32"},
		{Name: "f64", Category: "prec", Effect: "x f64", Desc: "cast to f64"},
		{Name: "=", Category: "cmp", Effect: "a = b", Desc: "eq"},
		{Name: "~=", Category: "cmp", Effect: "a ~= b", Desc: "ne"},
		{Name: "<", Category: "cmp", Effect: "a < b", Desc: "lt"},
		{Name: ">", Category: "cmp", Effect: "a > b", Desc: "gt"},
		{Name: "<=", Category: "cmp", Effect: "a <= b", Desc: "le"},
		{Name: ">=", Category: "cmp", Effect: "a >= b", Desc: "ge"},
		{Name: "not", Category: "logic", Effect: "b not", Desc: "not"},
		{Name: "&", Category: "logic", Effect: "a & b", Desc: "and"},
		{Name: "|", Category: "logic", Effect: "a | b", Desc: "or"},
		{Name: "select:else:", Category: "mux", Effect: "b select: t else: f", Desc: "mux"},
		{Name: "ifTrue:ifFalse:", Category: "ctrl", Effect: "b ifTrue: [T] ifFalse: [F]", Desc: "branch"},
		{Name: "value", Category: "comb", Effect: "q value", Desc: "unquote 0"},
		{Name: "value:", Category: "comb", Effect: "q value: x", Desc: "unquote 1"},
		{Name: "value:value:", Category: "comb", Effect: "q value: x value: y", Desc: "unquote 2"},
		{Name: "iota", Category: "view", Effect: "n iota", Desc: "iota"},
		{Name: "length", Category: "view", Effect: "arr length", Desc: "length"},
		{Name: "at:", Category: "view", Effect: "arr at: i", Desc: "at"},
		{Name: "rotate:", Category: "view", Effect: "arr rotate: k", Desc: "rotate"},
		{Name: "sliceFrom:dropLast:", Category: "view", Effect: "arr sliceFrom: s dropLast: d", Desc: "slice"},
		{Name: "shift3d:by:", Category: "view", Effect: "arr shift3d: dims by: delta", Desc: "shift3d"},
		{Name: "collect:", Category: "soac", Effect: "arr collect: [:x|...]", Desc: "map"},
		{Name: "with:collect:", Category: "soac", Effect: "a with: b collect: [:x :y|...]", Desc: "zip"},
		{Name: "inject:into:", Category: "soac", Effect: "arr inject: init into: [:acc :x|...]", Desc: "reduce"},
		{Name: "scan:into:", Category: "soac", Effect: "arr scan: init into: [:acc :x|...]", Desc: "scan"},
	})
}

func TestLexerLiteralsPrecedenceAndTrailingDot(t *testing.T) {
	initTestPrimitives()

	// 1. Trailing dot on integer `x := 1.` and `{ 1. 2 }`, scientific `1e8`, `1e-8`, signed `-2 sq`, and `i -1`.
	src := `
"Multi-line Smalltalk
 comment"
Number >> sq [
    self * self
]

kernel testLex: i32 i x: f32 x -> { i32. f32 } [
    | a b c |
    a := 1.
    b := { 1. -2 sq + (i -1) }.
    c := 1e8 + 1e-8 + (x -0.1).
    { a + (b at: 0). c }
]
`
	// Wait: `b` is a tuple, let's destructure `b` instead of `at:`!
	src = strings.ReplaceAll(src, "a + (b at: 0)", "a")
	c, err := ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus failed: %v", err)
	}
	// Verify `-2 sq` parsed as `(-2) sq`, NOT `-(2 sq)`, and `i -1` parsed as `i - 1`!
	kd := c.KernelMap()["testLex:x:"]
	tupleExpr := kd.Body.Assigns[1].Value
	if tupleExpr.Kind != ExprTuple || len(tupleExpr.Tuple) != 2 {
		t.Fatalf("expected 2-tuple, got %+v", tupleExpr)
	}
	addSend := tupleExpr.Tuple[1]
	if addSend.Kind != ExprSend || addSend.Selector != "+" {
		t.Fatalf("expected '+' send, got %+v", addSend)
	}
	if addSend.Receiver.Kind != ExprSend || addSend.Receiver.Selector != "sq" ||
		addSend.Receiver.Receiver.Kind != ExprInt || addSend.Receiver.Receiver.IntVal != -2 {
		t.Fatalf("expected (-2) sq on LHS of '+', got %s", FormatExpr(*addSend.Receiver))
	}
	if addSend.Args[0].Kind != ExprSend || addSend.Args[0].Selector != "-" {
		t.Fatalf("expected 'i - 1' on RHS of '+', got %s", FormatExpr(addSend.Args[0]))
	}

	// 2. Math-safe binary precedence: `a + b * c = d & e < f` -> `((a + (b * c)) = d) & (e < f)`.
	b, err := ParseBody(`a + b * c = d & e < f`)
	if err != nil {
		t.Fatalf("ParseBody precedence failed: %v", err)
	}
	if b.Result.Selector != "&" || b.Result.Receiver.Selector != "=" || b.Result.Receiver.Receiver.Selector != "+" ||
		b.Result.Receiver.Receiver.Args[0].Selector != "*" {
		t.Fatalf("unexpected precedence AST: %s", FormatExpr(b.Result))
	}

	// 3. Disambiguation of `kernel answer -> i32 [ 9 ]` vs `kernel vec -> i32[9] [ 9 iota ]`.
	cArr, err := ParseCorpus(`
kernel answer -> i32 [ 9 ]
kernel vec -> i32[9] [ 9 iota ]
`)
	if err != nil {
		t.Fatalf("ParseCorpus array vs body disambiguation failed: %v", err)
	}
	if cArr.KernelMap()["answer"].ReturnType.Kind != TypeBuiltin ||
		cArr.KernelMap()["vec"].ReturnType.Kind != TypeArray {
		t.Fatalf("unexpected return types: answer=%+v vec=%+v",
			cArr.KernelMap()["answer"].ReturnType, cArr.KernelMap()["vec"].ReturnType)
	}

	// 4. Contextual keywords (`shape`, `kernel`, `module`, `as`) allowed as local/param/slot names inside bodies.
	if _, err := ParseCorpus(`
shape Box {
    Float shape.
    Float kernel
}
kernel run: Box module as: f32 as -> f32 [
    | shape kernel |
    shape := module shape.
    kernel := module kernel + as.
    shape + kernel
]
`); err != nil {
		t.Fatalf("contextual keywords inside shapes/bodies should be legal: %v", err)
	}

	// 5. KernelSymbolName mangling check (§1.2).
	if got := KernelSymbolName("run"); got != "lam_run_0" {
		t.Fatalf("KernelSymbolName(run) = %q, want lam_run_0", got)
	}
	if got := KernelSymbolName("run:"); got != "lam_run_1" {
		t.Fatalf("KernelSymbolName(run:) = %q, want lam_run_1", got)
	}
	if got := KernelSymbolName("rotate_pts:by_angle:"); got != "lam_rotate__pts_by__angle_2" {
		t.Fatalf("KernelSymbolName(rotate_pts:by_angle:) = %q", got)
	}

	// 6. Step 2: `0.0`, `-0.0`, `1e-28`, `1e35` accepted, and `(Complex f64)[N]` type round-trips cleanly.
	if _, err := ParseCorpus(`
shape Complex { Float re. Float im }
kernel widen: (Complex f64)[N] pts -> Complex f64 [
    | z |
    z := (pts at: 0) + (Complex re: 0.0 + -0.0 + 1e-28 im: 1e35).
    z
]
Complex >> + other [ Complex re: self re + other re im: self im + other im ]
`); err != nil {
		t.Fatalf("boundary float literals and (Complex f64)[N] should parse: %v", err)
	}
	tyF64, err := ParseTypeExprString("(Complex f64)[N]", false)
	if err != nil || FormatTypeExpr(tyF64) != "(Complex f64)[N]" {
		t.Fatalf("FormatTypeExpr((Complex f64)[N]) = (%q, %v)", FormatTypeExpr(tyF64), err)
	}
}

func TestV1SyntaxAndGrammarRejections(t *testing.T) {
	initTestPrimitives()

	cases := []struct {
		name    string
		src     string
		wantSub string
	}{
		{"v1_word", `: sq ^ * ;`, "v1 concatenative syntax detected"},
		{"v1_entry", `@g1_poly_area 1.0 ;`, "v1 concatenative syntax detected"},
		{"v1_hash_comment", `# old comment`, "v1 concatenative syntax detected"},
		{"v1_import_semi", `import "foo.lam" ;`, "v1 concatenative syntax detected"},
		{"cascade_semi", `kernel f -> i32 [ 1 ; 2 ]`, "';' cascades are disallowed"},
		{"caret_return", `kernel f -> i32 [ ^ 1 ]`, "'^' return is disallowed"},
		{"leading_dot", `kernel f -> f32 [ .5 ]`, "leading-dot float literal"},
		{"lit_underflow_df64", `kernel f -> f64 [ 1e-30 ]`, "outside [1e-28, 1e35] range"},
		{"lit_neg_underflow_df64", `kernel f -> f64 [ -1e-29 ]`, "outside [1e-28, 1e35] range"},
		{"lit_overflow_df64", `kernel f -> f64 [ 1e36 ]`, "outside [1e-28, 1e35] range"},
		{"lit_neg_overflow_df64", `kernel f -> f64 [ -3.4e38 ]`, "outside [1e-28, 1e35] range"},
		{"non_assoc_cmp", `kernel f: f32 x -> bool [ 0.0 < x < 1.0 ]`, "non-associative"},
		{"dead_nonfinal_expr", `kernel f: f32 x -> f32 [ x + 1.0. x ]`, "non-final statement must be a ':=' assignment"},
		{"trailing_assign", `kernel f: f32 x -> f32 [ | y | y := x. ]`, "must end with an expression"},
		{"undeclared_temp", `kernel f: f32 x -> f32 [ y := x. y ]`, "must be declared in the enclosing '| ... |'"},
		{"unassigned_temp_read", `kernel f: f32 x -> f32 [ | y | y + x ]`, "before definite assignment"},
		{"self_Read_before_assign", `kernel f -> f32 [ | y | y := y + 1.0. y ]`, "before definite assignment"},
		{"outer_block_mutation", `kernel f: i32[4] a -> i32 [ | s | s := 0. (a collect: [ :x | s := s + x. x ]) at: 0 ]`, "cannot assign to outer variable"},
		{"self_in_kernel", `kernel f -> f32 [ self ]`, "'self' is only allowed inside 'Type >>'"},
		{"self_in_module_ply", `helper [ self ]`, "'self' is only allowed inside 'Type >>'"},
		{"redefine_prim", `Float >> + other [ other ]`, "cannot redefine built-in primitive"},
		{"receiver_class_Int_type", `kernel f: Int n -> i32 [ n ]`, "write 'i32'"},
		{"receiver_class_Bool_type", `kernel f: Bool b -> bool [ b ]`, "write 'bool'"},
		{"receiver_class_Array_type", `kernel f: Array a -> i32 [ 0 ]`, "write postfix 'T[N]'"},
		{"poly_Float_in_kernel", `kernel f: Float x -> f32 [ x ]`, "only valid inside 'shape' slot"},
		{"unbound_return_dim", `kernel f: f32 x -> f32[N] [ 4 iota ]`, "must appear linearly"},
		{"unbound_prod_dim", `kernel f: f32[N*N] m -> f32 [ m at: 0 ]`, "must appear linearly"},
		{"reserved_grad_shape", `shape Foo_1Grad { Float x } kernel f: Foo_1Grad g -> f32 [ g x ]`, "reserved for 'lam grad'"},
		{"forbidden_slot_sin", `shape Bad { Float sin }`, "cannot shadow built-in unary selector"},
		{"standalone_module_val", `helper [ Main ]`, "cannot be used as a standalone runtime value"},
		{"direct_cycle", `Float >> a [ self a ]`, "cyclic method definition"},
		{"mutual_cycle", `Float >> a [ self b ] Float >> b [ self a ]`, "cyclic method definition"},
		{"module_cycle", `a [ Main b ] b [ Main a ]`, "cyclic method definition"},
		{"unknown_selector", `kernel f: f32 x -> f32 [ x bogusSelector ]`, "unknown selector"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseCorpus(tc.src)
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParseCorpus(%s): got err=%v, want substring %q", tc.name, err, tc.wantSub)
			}
		})
	}
}

func TestFormatRoundTripAndDAGSort(t *testing.T) {
	initTestPrimitives()

	src := `
module Geometry

shape Complex {
    Float re.
    Float im
}

Complex >> normSq [
    self re sq + self im sq
]

Float >> cis [
    Complex re: self cos im: self sin
]

Number >> sq [
    self * self
]

origin [
    Complex re: 0.0 im: 0.0
]

kernel rotatePoints: Complex[N] pts by: f32 phi -> Complex[N] [
    | rot |
    rot := phi cis.
    pts collect: [ :p | Complex re: rot re * p re - (rot im * p im) im: rot re * p im + (rot im * p re) ]
]
`
	c, err := ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	// `Number >> sq` must be sorted before `Complex >> normSq`.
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

	formatted := FormatCorpus(c)
	c2, err := ParseCorpus(formatted)
	if err != nil {
		t.Fatalf("round-trip ParseCorpus(FormatCorpus) failed: %v\n%s", err, formatted)
	}
	if c.ComputeLedger().StaticUnits != c2.ComputeLedger().StaticUnits {
		t.Fatalf("round-trip ledger mismatch: %+v vs %+v", c.ComputeLedger(), c2.ComputeLedger())
	}
}

func TestIdentifierLengthInvariantLedger(t *testing.T) {
	initTestPrimitives()

	shortSrc := `
shape C { Float r. Float i }
C >> m: b [ C r: self r * b r - (self i * b i) i: self r * b i + (self i * b r) ]
kernel k: C[N] a s: f32 p -> C[N] [
    | q |
    q := C r: p cos i: p sin.
    a collect: [ :z | q m: z ]
]
`
	longSrc := `
shape ComplexPhasor2D { Float realComponent. Float imaginaryComponent }
ComplexPhasor2D >> multiplyByPhasor: secondOperand [
    ComplexPhasor2D
        realComponent: self realComponent * secondOperand realComponent - (self imaginaryComponent * secondOperand imaginaryComponent)
        imaginaryComponent: self realComponent * secondOperand imaginaryComponent + (self imaginaryComponent * secondOperand realComponent)
]
kernel rotateComplexArray: ComplexPhasor2D[NumberOfPoints] inputPointArray byAngleRadians: f32 rotationAngleRadians -> ComplexPhasor2D[NumberOfPoints] [
    | unitRotationPhasor |
    unitRotationPhasor := ComplexPhasor2D realComponent: rotationAngleRadians cos imaginaryComponent: rotationAngleRadians sin.
    inputPointArray collect: [ :currentPoint | unitRotationPhasor multiplyByPhasor: currentPoint ]
]
`
	cShort, err := ParseCorpus(shortSrc)
	if err != nil {
		t.Fatalf("ParseCorpus(shortSrc): %v", err)
	}
	cLong, err := ParseCorpus(longSrc)
	if err != nil {
		t.Fatalf("ParseCorpus(longSrc): %v", err)
	}
	lShort := cShort.ComputeLedger()
	lLong := cLong.ComputeLedger()
	if lShort.ComputeUnits != lLong.ComputeUnits || lShort.PlumbingUnits != lLong.PlumbingUnits {
		t.Fatalf("L_static is NOT identifier-length-invariant: short=(%d, %d) vs long=(%d, %d)",
			lShort.ComputeUnits, lShort.PlumbingUnits, lLong.ComputeUnits, lLong.PlumbingUnits)
	}
}

func TestModulesDiamondCompanionStemCollisionAndPairedLay(t *testing.T) {
	initTestPrimitives()
	dir := t.TempDir()
	stdDir := filepath.Join(dir, "stdlib")
	otherDir := filepath.Join(dir, "other")
	appDir := filepath.Join(dir, "app")
	for _, d := range []string{stdDir, otherDir, appDir} {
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

	// 1. Companion `shape Complex` + `module Complex` (defaulted from `complex.lam`), diamond import, alias, & tree-shaking.
	write(filepath.Join(stdDir, "math_core.lam"), `
Number >> sq [ self * self ]
Number >> unusedCube [ self * self * self ]
`)
	write(filepath.Join(stdDir, "complex.lam"), `
import 'math_core.lam'

shape Complex {
    Float re.
    Float im
}

zero [
    Complex re: 0.0 im: 0.0
]

unusedFactory: r [
    Complex re: r im: 0.0
]

Complex >> normSq [
    self re sq + self im sq
]
`)
	write(filepath.Join(stdDir, "geom_util.lam"), `
import './math_core.lam'
import './complex.lam'

unitCircleAt: theta [
    Complex re: theta cos im: theta sin
]
`)
	appPath := filepath.Join(appDir, "main.lam")
	write(appPath, `
import '../stdlib/complex.lam'
import '../stdlib/geom_util.lam' as Geom

kernel distSqFromUnit: f32 theta to: Complex target -> f32 [
    | p z |
    p := Geom unitCircleAt: theta.
    z := Complex zero.
    (Complex re: p re - target re + z re im: p im - target im + z im) normSq
]
`)

	c, err := LoadCorpusFile(appPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile(diamond+companion): %v", err)
	}
	im := c.InstanceMethodMap()
	mm := c.ModuleMethodMap()
	if _, ok := im["Number>>sq"]; !ok {
		t.Fatalf("expected reachable Number>>sq")
	}
	if _, ok := mm["Complex.zero"]; !ok {
		t.Fatalf("expected reachable Complex.zero")
	}
	if _, ok := mm["GeomUtil.unitCircleAt:"]; !ok {
		t.Fatalf("expected reachable GeomUtil.unitCircleAt:")
	}
	if _, ok := im["Number>>unusedCube"]; ok {
		t.Fatalf("expected Number>>unusedCube to be tree-shaken")
	}
	if _, ok := mm["Complex.unusedFactory:"]; ok {
		t.Fatalf("expected Complex.unusedFactory: to be tree-shaken")
	}

	// ExtraRoots retains an otherwise-unused imported module method.
	cExtra, err := LoadCorpusFileWithRoots(appPath, "Complex.unusedFactory:")
	if err != nil {
		t.Fatalf("LoadCorpusFileWithRoots: %v", err)
	}
	if _, ok := cExtra.ModuleMethodMap()["Complex.unusedFactory:"]; !ok {
		t.Fatalf("expected Complex.unusedFactory: retained via extraRoots")
	}

	// 2. Unrelated stem collision (`stdlib/util.lam` vs `other/util.lam`) rejected with `module DistinctName` instruction.
	write(filepath.Join(stdDir, "util.lam"), `one [ 1.0 ]`)
	write(filepath.Join(otherDir, "util.lam"), `two [ 2.0 ]`)
	colPath := filepath.Join(appDir, "collide.lam")
	write(colPath, `
import '../stdlib/util.lam' as U1
import '../other/util.lam' as U2
kernel run -> f32 [ (U1 one) + (U2 two) ]
`)
	if _, err := LoadCorpusFile(colPath); err == nil || !strings.Contains(err.Error(), "module DistinctName") {
		t.Fatalf("expected stem collision diagnostic mentioning 'module DistinctName', got %v", err)
	}

	// 3. Same-directory `rankine.lam` + `rankine.lay` = two halves of one module `Rankine`!
	write(filepath.Join(appDir, "rankine.lam"), `
shape Panel { Float area }
panelWeight: p [ p area * 0.5 ]
`)
	layPath := filepath.Join(appDir, "rankine.lay")
	write(layPath, `
import 'rankine.lam'

stageTotal: panels [
    panels collect: [ :p | Rankine panelWeight: p ]
]

kernel solvePanels: Panel[N] panels -> f32[N] [
    Rankine stageTotal: panels
]
`)
	cLay, err := LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile(paired rankine.lay + rankine.lam): %v", err)
	}
	if cLay.Module != "Rankine" {
		t.Fatalf("expected module Rankine, got %s", cLay.Module)
	}

	// `.lam` importing `.lay` must fail stratification.
	badStrat := filepath.Join(appDir, "bad_strat.lam")
	write(badStrat, `import 'rankine.lay' kernel f -> f32 [ 0.0 ]`)
	if _, err := LoadCorpusFile(badStrat); err == nil || !strings.Contains(err.Error(), "cannot import .lay") {
		t.Fatalf("expected stratification error, got %v", err)
	}

	// Companion module overlapping shape constructor (`Complex.re:im:`) must fail.
	badComp := filepath.Join(appDir, "bad_comp.lam")
	write(badComp, `
module Foo
shape Foo { Float x. Float y }
x: a y: b [ Foo x: a y: b ]
`)
	if _, err := LoadCorpusFile(badComp); err == nil || !strings.Contains(err.Error(), "overlaps synthesized constructor") {
		t.Fatalf("expected companion constructor overlap error, got %v", err)
	}
}

func TestInferBodyEdgesClearsStaleLocalTypesOnReassignmentAndShadowing(t *testing.T) {
	initTestPrimitives()
	// PR #2 Comment #4: reassigning a local variable from shape A to an untyped parameter/tuple/shadowed block temp
	// must clear the stale `localTypes` entry rather than rejecting `x r` as `shape A does not understand "r"`.
	src := `
shape A { Float p. Float q }
shape B { Float r }

foo: b [
    | x y z blk |
    x := A p: 1.0 q: 2.0.
    x := b.
    y := A p: 3.0 q: 4.0.
    { y. z } := { b. 1.0 }.
    blk := [ | x | x := b. x r ].
    (x r) + (y r) + (blk value)
]

UnitA := A p: 1.0 q: 0.0.

kernel entry: B b -> f32 [
    (Main foo: b) + UnitA p
]
`
	c, err := ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus failed on local reassignment / block temp shadowing: %v", err)
	}
	if c.Consts[0].Value.SendKind != SendShapeCtor {
		t.Fatalf("expected post-DAG Consts[0] to retain SendShapeCtor, got %v", c.Consts[0].Value.SendKind)
	}
}
