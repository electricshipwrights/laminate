package lam

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"unsafe"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// Value is a runtime value in the Laminate Value Smalltalk reference VM.
type Value struct {
	Kind   Kind
	F32    float32
	I32    int32
	Bool   bool
	Left   *Value  // KindPair
	Right  *Value  // KindPair
	Fields []Value // KindShape slot values in declaration order
	Elems  []Value // KindArray
	Shape  Shape

	// KindQuot (compile-time lexical block closure):
	QuotParams  []string
	QuotBody    ast.Body
	QuotCapt    map[string]Value
	QuotHasSelf bool
	QuotSelf    *Value
}

func FloatVal(f float32) Value { return Value{Kind: KindFloat, F32: f, Shape: ScalarShape(KindFloat)} }
func IntVal(i int32) Value     { return Value{Kind: KindInt, I32: i, Shape: ScalarShape(KindInt)} }
func BoolVal(b bool) Value     { return Value{Kind: KindBool, Bool: b, Shape: ScalarShape(KindBool)} }
func ZeroCotVal() Value        { return Value{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)} }

func PairVal(a, b Value) (Value, error) {
	if a.Kind == KindQuot || b.Kind == KindQuot {
		return Value{}, fmt.Errorf("cannot pack a block closure into a tuple")
	}
	la, rb := a, b
	return Value{
		Kind:  KindPair,
		Left:  &la,
		Right: &rb,
		Shape: PairShape(a.Shape, b.Shape),
	}, nil
}

func TupleVal(elems []Value) (Value, error) {
	if len(elems) < 2 {
		return Value{}, fmt.Errorf("tuple requires at least 2 elements")
	}
	cur := elems[len(elems)-1]
	if cur.Kind == KindQuot {
		return Value{}, fmt.Errorf("cannot pack a block closure into a tuple")
	}
	for i := len(elems) - 2; i >= 0; i-- {
		var err error
		cur, err = PairVal(elems[i], cur)
		if err != nil {
			return Value{}, err
		}
	}
	return cur, nil
}

func ShapeVal(sh Shape, fields []Value) (Value, error) {
	if sh.Kind != KindShape || len(fields) != len(sh.SlotShapes) {
		return Value{}, fmt.Errorf("invalid ShapeVal construction for %s", sh.String())
	}
	cp := make([]Value, len(fields))
	for i, fv := range fields {
		if fv.Kind == KindQuot {
			return Value{}, fmt.Errorf("cannot store a block closure in shape %s slot %q", sh.ShapeName, sh.SlotNames[i])
		}
		cp[i] = fv
	}
	return Value{
		Kind:   KindShape,
		Fields: cp,
		Shape:  sh,
	}, nil
}

func ArrayVal(elems []Value) (Value, error) {
	if len(elems) == 0 {
		return Value{}, fmt.Errorf("empty arrays are disallowed in Laminate (shapes must be concrete)")
	}
	sh := elems[0].Shape
	if elems[0].Kind == KindQuot {
		return Value{}, fmt.Errorf("arrays cannot contain block closures")
	}
	for i := 1; i < len(elems); i++ {
		if !elems[i].Shape.Equal(sh) {
			return Value{}, fmt.Errorf("heterogeneous array element at %d: expected %s, got %s",
				i, sh.String(), elems[i].Shape.String())
		}
	}
	cp := make([]Value, len(elems))
	copy(cp, elems)
	return Value{
		Kind:  KindArray,
		Elems: cp,
		Shape: ArrayShape(len(cp), sh),
	}, nil
}

func BlockVal(params []string, body ast.Body, capt map[string]Value, hasSelf bool, selfVal Value) Value {
	cp := make(map[string]Value, len(capt))
	for k, v := range capt {
		cp[k] = v
	}
	out := Value{
		Kind:        KindQuot,
		Shape:       Shape{Kind: KindQuot},
		QuotParams:  append([]string(nil), params...),
		QuotBody:    body,
		QuotCapt:    cp,
		QuotHasSelf: hasSelf,
	}
	if hasSelf {
		sv := selfVal
		out.QuotSelf = &sv
	}
	return out
}

func (v Value) IsNumeric() bool {
	return v.Kind == KindFloat || v.Kind == KindInt
}

func (v Value) AsF32() float32 {
	if v.Kind == KindFloat {
		return v.F32
	}
	return float32(v.I32)
}

func (v Value) String() string {
	switch v.Kind {
	case KindFloat:
		s := strconv.FormatFloat(float64(v.F32), 'g', 7, 32)
		if !strings.ContainsAny(s, ".eE") && !math.IsNaN(float64(v.F32)) && !math.IsInf(float64(v.F32), 0) {
			s += ".0"
		}
		return s
	case KindInt:
		return strconv.FormatInt(int64(v.I32), 10)
	case KindBool:
		if v.Bool {
			return "true"
		}
		return "false"
	case KindZeroCot:
		return "ZeroCot"
	case KindPair:
		return fmt.Sprintf("{ %s. %s }", v.Left.String(), v.Right.String())
	case KindShape:
		var parts []string
		for i, sn := range v.Shape.SlotNames {
			parts = append(parts, sn+": "+v.Fields[i].String())
		}
		return "(" + v.Shape.ShapeName + " " + strings.Join(parts, " ") + ")"
	case KindArray:
		parts := make([]string, len(v.Elems))
		for i, e := range v.Elems {
			parts[i] = e.String()
		}
		return "#( " + strings.Join(parts, " ") + " )"
	case KindQuot:
		return "[ ... ]"
	}
	return "?"
}

func ValuesApproxEqual(got, want Value, absTol, relTol float64) bool {
	if got.IsNumeric() && want.IsNumeric() {
		if got.Kind == KindInt && want.Kind == KindInt {
			return got.I32 == want.I32
		}
		gf := float64(got.AsF32())
		wf := float64(want.AsF32())
		if math.IsNaN(gf) || math.IsNaN(wf) {
			return false
		}
		if math.IsInf(gf, 0) || math.IsInf(wf, 0) {
			return (math.IsInf(gf, 1) && math.IsInf(wf, 1)) || (math.IsInf(gf, -1) && math.IsInf(wf, -1))
		}
		return math.Abs(gf-wf) <= absTol+relTol*math.Abs(wf)
	}
	if got.Kind != want.Kind {
		return false
	}
	switch got.Kind {
	case KindZeroCot:
		return true
	case KindBool:
		return got.Bool == want.Bool
	case KindPair:
		return ValuesApproxEqual(*got.Left, *want.Left, absTol, relTol) &&
			ValuesApproxEqual(*got.Right, *want.Right, absTol, relTol)
	case KindShape:
		if got.Shape.ShapeName != want.Shape.ShapeName || len(got.Fields) != len(want.Fields) {
			return false
		}
		for i := range got.Fields {
			if !ValuesApproxEqual(got.Fields[i], want.Fields[i], absTol, relTol) {
				return false
			}
		}
		return true
	case KindArray:
		if len(got.Elems) != len(want.Elems) {
			return false
		}
		for i := range got.Elems {
			if !ValuesApproxEqual(got.Elems[i], want.Elems[i], absTol, relTol) {
				return false
			}
		}
		return true
	}
	return false
}

// DefaultMaxSteps is the default execution step / loop-iteration budget shared by the VM and compiled backends.
const DefaultMaxSteps = 25_000_000

// LamPrimitives defines the 34 base `.lam` primitives of Value Smalltalk (§4.1).
var LamPrimitives = []ast.PrimitiveInfo{
	// Scalar Arithmetic (6)
	{Name: "+", Category: "arith", Effect: "a + b -> Number", Desc: "Addition (i32 + i32 -> i32, else promotes to f32)"},
	{Name: "-", Category: "arith", Effect: "a - b -> Number", Desc: "Subtraction (i32 - i32 -> i32, else promotes to f32)"},
	{Name: "*", Category: "arith", Effect: "a * b -> Number", Desc: "Multiplication (i32 * i32 -> i32, else promotes to f32)"},
	{Name: "/", Category: "arith", Effect: "a / b -> Number", Desc: "Division (Euclidean i32 / i32, or f32 division if either is float)"},
	{Name: "%", Category: "arith", Effect: "a % b -> i32", Desc: "Euclidean integer remainder (i32 % i32)"},
	{Name: "negated", Category: "arith", Effect: "x negated -> Number", Desc: "Unary arithmetic negation (-x)"},

	// Transcendentals (4)
	{Name: "sin", Category: "math", Effect: "x sin -> f32", Desc: "Sine in radians (SFU, 4.0 W_dyn)"},
	{Name: "cos", Category: "math", Effect: "x cos -> f32", Desc: "Cosine in radians (SFU, 4.0 W_dyn)"},
	{Name: "exp", Category: "math", Effect: "x exp -> f32", Desc: "Natural exponential e^x (SFU, 4.0 W_dyn)"},
	{Name: "sqrt", Category: "math", Effect: "x sqrt -> f32", Desc: "Square root (SFU, clamps tiny [-1e-6, 0] to 0)"},

	// Comparisons & Logic (9)
	{Name: "=", Category: "cmp", Effect: "a = b -> bool", Desc: "Scalar equality (numbers or booleans)"},
	{Name: "~=", Category: "cmp", Effect: "a ~= b -> bool", Desc: "Scalar inequality (numbers or booleans)"},
	{Name: "<", Category: "cmp", Effect: "a < b -> bool", Desc: "Scalar less-than"},
	{Name: ">", Category: "cmp", Effect: "a > b -> bool", Desc: "Scalar greater-than"},
	{Name: "<=", Category: "cmp", Effect: "a <= b -> bool", Desc: "Scalar less-than-or-equal"},
	{Name: ">=", Category: "cmp", Effect: "a >= b -> bool", Desc: "Scalar greater-than-or-equal"},
	{Name: "not", Category: "logic", Effect: "b not -> bool", Desc: "Boolean negation"},
	{Name: "&", Category: "logic", Effect: "a & b -> bool", Desc: "Eager boolean AND"},
	{Name: "|", Category: "logic", Effect: "a | b -> bool", Desc: "Eager boolean OR"},

	// Conditionals (2)
	{Name: "select:else:", Category: "mux", Effect: "b select: t else: f -> Val", Desc: "Eager branchless MUX on scalars, tuples, or value shapes"},
	{Name: "ifTrue:ifFalse:", Category: "ctrl", Effect: "b ifTrue: [T] ifFalse: [F] -> Val", Desc: "Structured conditional evaluating only the chosen arm"},

	// Block Unquoting (3)
	{Name: "value", Category: "comb", Effect: "q value -> Val", Desc: "Inline 0-parameter compile-time block"},
	{Name: "value:", Category: "comb", Effect: "q value: x -> Val", Desc: "Inline 1-parameter compile-time block"},
	{Name: "value:value:", Category: "comb", Effect: "q value: x value: y -> Val", Desc: "Inline 2-parameter compile-time block"},

	// Views & Indexing (6)
	{Name: "iota", Category: "view", Effect: "n iota -> i32[n]", Desc: "0-based index array [0 .. n-1] (n positive integer literal)"},
	{Name: "length", Category: "view", Effect: "arr length -> i32", Desc: "Array length as i32"},
	{Name: "at:", Category: "view", Effect: "arr at: idx -> Elem", Desc: "0-based indexed element read arr[idx] (1.5 W_dyn)"},
	{Name: "rotate:", Category: "view", Effect: "arr rotate: k -> T[N]", Desc: "Zero-copy cyclic 1D shift out[i] = arr[(i + k) mod N]"},
	{Name: "sliceFrom:dropLast:", Category: "view", Effect: "arr sliceFrom: s dropLast: d -> T[M]", Desc: "Zero-copy subview arr[s : N - d] (s, d integer literals)"},
	{Name: "shift3d:by:", Category: "view", Effect: "arr shift3d: dims by: delta -> T[N]", Desc: "Zero-copy cyclic 3D lattice shift over {nx. ny. nz}"},

	// Second-Order Array Combinators (4)
	{Name: "collect:", Category: "soac", Effect: "arr collect: [:x | ...] -> B[N]", Desc: "Parallel map across array elements"},
	{Name: "with:collect:", Category: "soac", Effect: "a with: b collect: [:x :y | ...] -> C[N]", Desc: "Parallel zip across two equal-length arrays"},
	{Name: "inject:into:", Category: "soac", Effect: "arr inject: init into: [:acc :x | ...] -> Acc", Desc: "Fold preserving init's static shape"},
	{Name: "scan:into:", Category: "soac", Effect: "arr scan: init into: [:acc :x | ...] -> Acc[N]", Desc: "Running prefix fold returning accumulator after each step"},
}

// InitLamPrimitives activates LamPrimitives in pkg/ast so ParseCorpus and DAG validation use Laminate's vocabulary.
func InitLamPrimitives() {
	ast.SetActivePrimitives(LamPrimitives)
}

type vmEnv struct {
	vars    map[string]Value
	hasSelf bool
	self    Value
}

// VM executes Value Smalltalk AST programs while recording exact hardware-aligned `W_dyn` op counts.
type VM struct {
	Corpus      *ast.Corpus
	Shapes      map[string]ast.ShapeDecl
	Consts      map[string]ast.ConstDecl
	ConstCache  map[string]Value
	ModMethods  map[string]ast.MethodDecl
	Steps       int
	OpHalfUnits int64 // exact dynamic weighted op accumulator in half-units (2 = 1.0, 3 = 1.5, 8 = 4.0)
	MaxSteps    int
	depth       int

	// Untaken-arm shape inference for `ifTrue:ifFalse:` is a symbolic compile of
	// the arm; it is cached per block and capture signature so a branch inside a
	// hot loop pays for it once, not once per evaluation.
	branchSC         *compiler
	branchShapeCache map[branchShapeKey]branchShapeEntry
}

// branchShapeKey identifies a block closure by its AST body and the shapes of
// everything it captures (`sig`).
type branchShapeKey struct {
	body unsafe.Pointer
	leaf string
	sig  string
}

type branchShapeEntry struct {
	shape Shape
	// needsConcrete is set on the int-abstract entry when the arm could not be
	// compiled without knowing the captured integer values.
	needsConcrete bool
}

const maxBranchShapeCacheEntries = 8192

func (vm *VM) DynamicOpCost() float64 {
	return float64(vm.OpHalfUnits) * 0.5
}

func NewVM(c *ast.Corpus) *VM {
	if c == nil {
		c = &ast.Corpus{Module: "Main"}
	}
	return &VM{
		Corpus:      c,
		Shapes:      c.ShapeMap(),
		Consts:      c.ConstMap(),
		ConstCache:  map[string]Value{},
		ModMethods: c.ModuleMethodMap(),
		MaxSteps:   DefaultMaxSteps,
	}
}

func euclidDivMod32(a, b int32) (int32, int32) {
	q := a / b
	r := a % b
	if r < 0 {
		if b > 0 {
			r += b
			q--
		} else {
			r -= b
			q++
		}
	}
	return q, r
}

func selectVal(cond bool, tVal, fVal Value) (Value, error) {
	if tVal.Kind == KindQuot || fVal.Kind == KindQuot {
		return Value{}, fmt.Errorf("select:else: cannot select over block closures (use ifTrue:ifFalse:)")
	}
	if tVal.IsNumeric() && fVal.IsNumeric() {
		if tVal.Kind == KindInt && fVal.Kind == KindInt {
			if cond {
				return tVal, nil
			}
			return fVal, nil
		}
		if cond {
			return FloatVal(tVal.AsF32()), nil
		}
		return FloatVal(fVal.AsF32()), nil
	}
	if !tVal.Shape.Equal(fVal.Shape) || tVal.Kind == KindArray || shapeHasArray(tVal.Shape) {
		return Value{}, fmt.Errorf("select:else: mismatched or non-register types %s vs %s",
			tVal.Shape.String(), fVal.Shape.String())
	}
	if cond {
		return tVal, nil
	}
	return fVal, nil
}

// EvalKernel executes a typed `kernel` entrypoint on `args` and verifies the result shape.
func (vm *VM) EvalKernel(kd ast.KernelDecl, args []Value) (Value, error) {
	if len(args) != len(kd.Params) {
		return Value{}, fmt.Errorf("kernel %s expects %d arguments, got %d", kd.Selector, len(kd.Params), len(args))
	}
	env := &vmEnv{vars: make(map[string]Value, len(args))}
	for i, p := range kd.Params {
		env.vars[p.Name] = args[i]
	}
	return vm.EvalBody(kd.Body, env)
}

// EvalMethod executes a standalone `MethodDecl` (`Type >>` instance ply or module ply) on `inputs`
// (for `Type >>`, `inputs[0]` is `self` followed by `Params`; for module plies, `inputs` matches `Params`).
func (vm *VM) EvalMethod(md ast.MethodDecl, inputs []Value) (Value, error) {
	env := &vmEnv{vars: map[string]Value{}}
	idx := 0
	if md.IsInstance {
		if len(inputs) != 1+len(md.Params) {
			return Value{}, fmt.Errorf("%s expects self + %d args, got %d values", md.Key(), len(md.Params), len(inputs))
		}
		env.hasSelf = true
		env.self = inputs[0]
		idx = 1
	} else if len(inputs) != len(md.Params) {
		return Value{}, fmt.Errorf("%s expects %d args, got %d", md.Key(), len(md.Params), len(inputs))
	}
	for i, p := range md.Params {
		env.vars[p] = inputs[idx+i]
	}
	return vm.EvalBody(md.Body, env)
}

// EvalBodyWithParams evaluates a standalone `ast.Body` binding `paramNames[i] = inputs[i]`.
func (vm *VM) EvalBodyWithParams(body ast.Body, paramNames []string, inputs []Value) (Value, error) {
	if len(paramNames) != len(inputs) {
		return Value{}, fmt.Errorf("expected %d inputs, got %d", len(paramNames), len(inputs))
	}
	env := &vmEnv{vars: make(map[string]Value, len(inputs))}
	for i, p := range paramNames {
		env.vars[p] = inputs[i]
	}
	return vm.EvalBody(body, env)
}

func (vm *VM) EvalBody(body ast.Body, env *vmEnv) (Value, error) {
	if vm.depth >= 512 {
		return Value{}, fmt.Errorf("call depth exceeded")
	}
	vm.depth++
	defer func() { vm.depth-- }()

	localVars := make(map[string]Value, len(env.vars)+len(body.Temps))
	for k, v := range env.vars {
		localVars[k] = v
	}
	localEnv := &vmEnv{
		vars:    localVars,
		hasSelf: env.hasSelf,
		self:    env.self,
	}

	for _, asgn := range body.Assigns {
		val, err := vm.evalExpr(asgn.Value, localEnv)
		if err != nil {
			return Value{}, err
		}
		if len(asgn.TuplePat) > 0 {
			if val.Kind == KindShape {
				return Value{}, fmt.Errorf("cannot destructure nominal shape %s with '{ ... } :='; use named slot readers or 'asTuple'",
					val.Shape.ShapeName)
			}
			cur := val
			for i := 0; i < len(asgn.TuplePat)-1; i++ {
				if cur.Kind != KindPair {
					return Value{}, fmt.Errorf("tuple destructuring '{ %s } :=' expected Tuple, got %s",
						strings.Join(asgn.TuplePat, ". "), val.Shape.String())
				}
				localEnv.vars[asgn.TuplePat[i]] = *cur.Left
				cur = *cur.Right
			}
			localEnv.vars[asgn.TuplePat[len(asgn.TuplePat)-1]] = cur
		} else {
			localEnv.vars[asgn.Var] = val
		}
	}
	return vm.evalExpr(body.Result, localEnv)
}

func (vm *VM) evalConst(name string) (Value, error) {
	if v, ok := vm.ConstCache[name]; ok {
		return v, nil
	}
	cd, ok := vm.Consts[name]
	if !ok {
		return Value{}, fmt.Errorf("unknown constant %q", name)
	}
	savedOps := vm.OpHalfUnits
	val, err := vm.evalExpr(cd.Value, &vmEnv{vars: map[string]Value{}})
	vm.OpHalfUnits = savedOps // top-level compile-time constants carry 0 runtime W_dyn
	if err != nil {
		return Value{}, err
	}
	vm.ConstCache[name] = val
	return val, nil
}

func (vm *VM) evalExpr(e ast.Expr, env *vmEnv) (Value, error) {
	vm.Steps++
	if vm.Steps > vm.MaxSteps {
		return Value{}, fmt.Errorf("step limit (%d) exceeded", vm.MaxSteps)
	}

	switch e.Kind {
	case ast.ExprInt:
		return IntVal(int32(e.IntVal)), nil
	case ast.ExprFloat:
		return FloatVal(float32(e.FloatVal)), nil
	case ast.ExprBool:
		return BoolVal(e.BoolVal), nil
	case ast.ExprZeroCot:
		return ZeroCotVal(), nil
	case ast.ExprSelf:
		if !env.hasSelf {
			return Value{}, fmt.Errorf("'self' used outside instance method")
		}
		return env.self, nil
	case ast.ExprIdent:
		if e.IsConst {
			return vm.evalConst(e.Sym)
		}
		v, ok := env.vars[e.Sym]
		if !ok {
			return Value{}, fmt.Errorf("unbound variable %q", e.Sym)
		}
		return v, nil
	case ast.ExprTuple:
		vals := make([]Value, len(e.Tuple))
		for i, el := range e.Tuple {
			ev, err := vm.evalExpr(el, env)
			if err != nil {
				return Value{}, err
			}
			vals[i] = ev
		}
		return TupleVal(vals)
	case ast.ExprBlock:
		return BlockVal(e.BlockPars, *e.BlockBody, env.vars, env.hasSelf, env.self), nil
	case ast.ExprSend:
		return vm.evalSend(e, env)
	}
	return Value{}, fmt.Errorf("unsupported expression in VM")
}

func (vm *VM) constructShapeValue(shapeName string, args []Value) (Value, error) {
	sd, ok := vm.Shapes[shapeName]
	if !ok {
		return Value{}, fmt.Errorf("unknown shape %q", shapeName)
	}
	if len(args) != len(sd.Slots) {
		return Value{}, fmt.Errorf("shape %s expects %d slots, got %d", shapeName, len(sd.Slots), len(args))
	}
	slotNames := make([]string, len(sd.Slots))
	slotShapes := make([]Shape, len(sd.Slots))
	dimBindings := map[string]int{}

	for i, sl := range sd.Slots {
		av := args[i]
		if err := checkValueMatchesSlotType(vm.Shapes, shapeName, sl.Name, sl.Type, av, dimBindings); err != nil {
			return Value{}, err
		}
		slotNames[i] = sl.Name
		slotShapes[i] = av.Shape
	}
	var typeArgs []string
	for _, dp := range sd.DimParams {
		if n, ok := dimBindings[dp]; ok {
			typeArgs = append(typeArgs, strconv.Itoa(n))
		}
	}
	sh := NominalShape(shapeName, typeArgs, slotNames, slotShapes)
	return ShapeVal(sh, args)
}

func checkValueMatchesSlotType(shapes map[string]ast.ShapeDecl, shapeName, slotName string, ty ast.TypeExpr, v Value, dimBindings map[string]int) error {
	if v.Kind == KindQuot {
		return fmt.Errorf("shape %s slot %q cannot hold a block closure", shapeName, slotName)
	}
	switch ty.Kind {
	case ast.TypeBuiltin:
		switch ty.Name {
		case "Float", "f32":
			if v.Kind != KindFloat {
				return fmt.Errorf("shape %s slot %q expects Float (f32), got %s", shapeName, slotName, v.Shape.String())
			}
		case "f64":
			return fmt.Errorf("f64 precision lands in Phase 1 Step 2")
		case "i32":
			if v.Kind != KindInt {
				return fmt.Errorf("shape %s slot %q expects i32, got %s", shapeName, slotName, v.Shape.String())
			}
		case "bool":
			if v.Kind != KindBool {
				return fmt.Errorf("shape %s slot %q expects bool, got %s", shapeName, slotName, v.Shape.String())
			}
		case "ZeroCot":
			if v.Kind != KindZeroCot {
				return fmt.Errorf("shape %s slot %q expects ZeroCot, got %s", shapeName, slotName, v.Shape.String())
			}
		}
	case ast.TypeNamed:
		if v.Kind != KindShape || v.Shape.ShapeName != ty.Name {
			return fmt.Errorf("shape %s slot %q expects %s, got %s", shapeName, slotName, ty.Name, v.Shape.String())
		}
	case ast.TypeTuple:
		cur := v
		for i := 0; i < len(ty.Tuple)-1; i++ {
			if cur.Kind != KindPair {
				return fmt.Errorf("shape %s slot %q expects %s, got %s", shapeName, slotName, ast.FormatTypeExpr(ty), v.Shape.String())
			}
			if err := checkValueMatchesSlotType(shapes, shapeName, slotName, ty.Tuple[i], *cur.Left, dimBindings); err != nil {
				return err
			}
			cur = *cur.Right
		}
		return checkValueMatchesSlotType(shapes, shapeName, slotName, ty.Tuple[len(ty.Tuple)-1], cur, dimBindings)
	case ast.TypeArray:
		if v.Kind != KindArray {
			return fmt.Errorf("shape %s slot %q expects %s, got %s", shapeName, slotName, ast.FormatTypeExpr(ty), v.Shape.String())
		}
		if len(ty.Dim.Atoms) == 1 {
			atom := ty.Dim.Atoms[0]
			if litN, err := strconv.Atoi(atom); err == nil {
				if v.Shape.ArrayLen != litN {
					return fmt.Errorf("shape %s slot %q expects length %d, got %d", shapeName, slotName, litN, v.Shape.ArrayLen)
				}
			} else if dimBindings != nil {
				if prev, exists := dimBindings[atom]; exists && prev != v.Shape.ArrayLen {
					return fmt.Errorf("shape %s dimension %s mismatch: %d vs %d", shapeName, atom, prev, v.Shape.ArrayLen)
				}
				dimBindings[atom] = v.Shape.ArrayLen
			}
		}
		if ty.Elem != nil && len(v.Elems) > 0 {
			return checkValueMatchesSlotType(shapes, shapeName, slotName, *ty.Elem, v.Elems[0], dimBindings)
		}
	}
	return nil
}

func (vm *VM) evalBlock(q Value, args []Value, caller string) (Value, error) {
	if q.Kind != KindQuot {
		return Value{}, fmt.Errorf("%s: expected block `[ ... ]`, got %s", caller, q.Shape.String())
	}
	if len(args) != len(q.QuotParams) {
		return Value{}, fmt.Errorf("%s: block expects %d parameters (%v), got %d",
			caller, len(q.QuotParams), q.QuotParams, len(args))
	}
	bVars := make(map[string]Value, len(q.QuotCapt)+len(args))
	for k, v := range q.QuotCapt {
		bVars[k] = v
	}
	for i, p := range q.QuotParams {
		bVars[p] = args[i]
	}
	bEnv := &vmEnv{
		vars:    bVars,
		hasSelf: q.QuotHasSelf,
	}
	if q.QuotHasSelf && q.QuotSelf != nil {
		bEnv.self = *q.QuotSelf
	}
	return vm.EvalBody(q.QuotBody, bEnv)
}

func (vm *VM) evalSend(e ast.Expr, env *vmEnv) (Value, error) {
	// Evaluate arguments eagerly left-to-right (note: blocks `[ ... ]` evaluate to lightweight `KindQuot` closures without running their bodies!).
	args := make([]Value, len(e.Args))
	for i, argExpr := range e.Args {
		av, err := vm.evalExpr(argExpr, env)
		if err != nil {
			return Value{}, err
		}
		args[i] = av
	}

	switch e.SendKind {
	case ast.SendShapeCtor:
		return vm.constructShapeValue(e.TargetShape, args)

	case ast.SendShapeFromTuple:
		sd, ok := vm.Shapes[e.TargetShape]
		if !ok {
			return Value{}, fmt.Errorf("unknown shape %q", e.TargetShape)
		}
		k := len(sd.Slots)
		fields := make([]Value, k)
		cur := args[0]
		for i := 0; i < k-1; i++ {
			if cur.Kind != KindPair {
				return Value{}, fmt.Errorf("%s fromTuple: expected %d-element Tuple, got %s",
					sd.Name, k, args[0].Shape.String())
			}
			fields[i] = *cur.Left
			cur = *cur.Right
		}
		fields[k-1] = cur
		return vm.constructShapeValue(e.TargetShape, fields)

	case ast.SendModuleMethod:
		mk := e.TargetModule + "." + e.Selector
		md, ok := vm.ModMethods[mk]
		if !ok {
			return Value{}, fmt.Errorf("unknown module method %q", mk)
		}
		mEnv := &vmEnv{vars: make(map[string]Value, len(md.Params))}
		for i, p := range md.Params {
			mEnv.vars[p] = args[i]
		}
		return vm.EvalBody(md.Body, mEnv)
	}

	recv, err := vm.evalExpr(*e.Receiver, env)
	if err != nil {
		return Value{}, err
	}

	// 1. Synthesized shape slot readers & `asTuple`
	if recv.Kind == KindShape {
		if idx := recv.Shape.SlotIndex(e.Selector); idx >= 0 && len(args) == 0 {
			return recv.Fields[idx], nil
		}
		if e.Selector == "asTuple" && len(args) == 0 && len(recv.Fields) >= 2 {
			return TupleVal(recv.Fields)
		}
	}

	// 2. Built-in primitives on their static receiver types (§3.1 & §4.1)
	if handled, res, primErr := vm.tryEvalPrimitive(recv, e.Receiver, e.Selector, e.Args, args); handled {
		return res, primErr
	}

	// 3. User `Type >> selector` instance methods via §3.1 trait lookup chain
	recvType := recv.Shape.ReceiverTypeName()
	if md, ok := vm.Corpus.LookupInstanceMethod(recvType, e.Selector); ok {
		mEnv := &vmEnv{
			vars:    make(map[string]Value, len(md.Params)),
			hasSelf: true,
			self:    recv,
		}
		for i, p := range md.Params {
			mEnv.vars[p] = args[i]
		}
		return vm.EvalBody(md.Body, mEnv)
	}

	return Value{}, fmt.Errorf("receiver %s (%s) does not understand %q", recvType, recv.Shape.String(), e.Selector)
}

func isIntLiteralExpr(e ast.Expr) bool {
	if e.Kind == ast.ExprInt {
		return true
	}
	if e.Kind == ast.ExprSend && e.Selector == "negated" && len(e.Args) == 0 && e.Receiver != nil && e.Receiver.Kind == ast.ExprInt {
		return true
	}
	return false
}

func (vm *VM) tryEvalPrimitive(recv Value, recvAST *ast.Expr, sel string, argASTs []ast.Expr, args []Value) (bool, Value, error) {
	if sel == "f32" || sel == "f64" {
		if len(args) == 0 {
			return true, Value{}, fmt.Errorf("precision cast %q is not yet supported in Phase 1 Step 1 (lands in Step 2)", sel)
		}
	}

	// Block unquoting (`value`, `value:`, `value:value:`)
	if recv.Kind == KindQuot {
		switch sel {
		case "value", "value:", "value:value:":
			res, err := vm.evalBlock(recv, args, sel)
			return true, res, err
		}
	}

	// Numeric receivers (`Float`, `Int`)
	if recv.IsNumeric() {
		switch sel {
		case "+", "-", "*":
			b := args[0]
			if !b.IsNumeric() {
				return true, Value{}, fmt.Errorf("%s >> %s expects Float or Int, got %s; write scalar-shape operations on the shape (e.g. 'v scale: s')",
					recv.Shape.ReceiverTypeName(), sel, b.Shape.String())
			}
			vm.OpHalfUnits += 2 // 1.0
			if recv.Kind == KindInt && b.Kind == KindInt {
				switch sel {
				case "+":
					return true, IntVal(recv.I32 + b.I32), nil
				case "-":
					return true, IntVal(recv.I32 - b.I32), nil
				case "*":
					return true, IntVal(recv.I32 * b.I32), nil
				}
			}
			af, bf := recv.AsF32(), b.AsF32()
			switch sel {
			case "+":
				return true, FloatVal(af + bf), nil
			case "-":
				return true, FloatVal(af - bf), nil
			case "*":
				return true, FloatVal(af * bf), nil
			}

		case "/":
			b := args[0]
			if !b.IsNumeric() {
				return true, Value{}, fmt.Errorf("%s >> / expects Float or Int, got %s", recv.Shape.ReceiverTypeName(), b.Shape.String())
			}
			vm.OpHalfUnits += 8 // 4.0
			if recv.Kind == KindInt && b.Kind == KindInt {
				if b.I32 == 0 {
					return true, Value{}, fmt.Errorf("/: integer division by zero")
				}
				q, _ := euclidDivMod32(recv.I32, b.I32)
				return true, IntVal(q), nil
			}
			bf := b.AsF32()
			if bf == 0.0 {
				return true, Value{}, fmt.Errorf("/: float division by zero")
			}
			return true, FloatVal(recv.AsF32() / bf), nil

		case "%":
			b := args[0]
			if recv.Kind != KindInt || b.Kind != KindInt {
				return true, Value{}, fmt.Errorf("%%: expected i32 operands, got %s and %s", recv.Shape.String(), b.Shape.String())
			}
			if b.I32 == 0 {
				return true, Value{}, fmt.Errorf("%%: modulo by zero")
			}
			vm.OpHalfUnits += 8 // 4.0
			_, r := euclidDivMod32(recv.I32, b.I32)
			return true, IntVal(r), nil

		case "negated":
			vm.OpHalfUnits += 2 // 1.0
			if recv.Kind == KindInt {
				return true, IntVal(-recv.I32), nil
			}
			return true, FloatVal(-recv.F32), nil

		case "sin":
			vm.OpHalfUnits += 8 // 4.0
			return true, FloatVal(float32(math.Sin(float64(recv.AsF32())))), nil
		case "cos":
			vm.OpHalfUnits += 8 // 4.0
			return true, FloatVal(float32(math.Cos(float64(recv.AsF32())))), nil
		case "exp":
			vm.OpHalfUnits += 8 // 4.0
			return true, FloatVal(float32(math.Exp(float64(recv.AsF32())))), nil
		case "sqrt":
			xf := recv.AsF32()
			if xf < 0 {
				if xf >= -1e-6 {
					xf = 0
				} else {
					return true, Value{}, fmt.Errorf("sqrt: negative argument %v", xf)
				}
			}
			vm.OpHalfUnits += 8 // 4.0
			return true, FloatVal(float32(math.Sqrt(float64(xf)))), nil

		case "=", "~=":
			b := args[0]
			if !b.IsNumeric() {
				return true, Value{}, fmt.Errorf("%s: expected numeric right-hand operand, got %s", sel, b.Shape.String())
			}
			vm.OpHalfUnits += 2 // 1.0
			var eq bool
			if recv.Kind == KindInt && b.Kind == KindInt {
				eq = recv.I32 == b.I32
			} else {
				eq = recv.AsF32() == b.AsF32()
			}
			if sel == "~=" {
				eq = !eq
			}
			return true, BoolVal(eq), nil

		case "<", ">", "<=", ">=":
			b := args[0]
			if !b.IsNumeric() {
				return true, Value{}, fmt.Errorf("%s: expected numeric right-hand operand, got %s", sel, b.Shape.String())
			}
			vm.OpHalfUnits += 2 // 1.0
			var ans bool
			if recv.Kind == KindInt && b.Kind == KindInt {
				switch sel {
				case "<":
					ans = recv.I32 < b.I32
				case ">":
					ans = recv.I32 > b.I32
				case "<=":
					ans = recv.I32 <= b.I32
				case ">=":
					ans = recv.I32 >= b.I32
				}
			} else {
				af, bf := recv.AsF32(), b.AsF32()
				switch sel {
				case "<":
					ans = af < bf
				case ">":
					ans = af > bf
				case "<=":
					ans = af <= bf
				case ">=":
					ans = af >= bf
				}
			}
			return true, BoolVal(ans), nil

		case "iota":
			if recv.Kind != KindInt {
				return true, Value{}, fmt.Errorf("iota: receiver must be i32, got %s", recv.Shape.String())
			}
			if recv.I32 < 1 {
				return true, Value{}, fmt.Errorf("iota: length must be a positive integer, got %d", recv.I32)
			}
			if int64(vm.Steps)+int64(recv.I32) > int64(vm.MaxSteps) {
				return true, Value{}, fmt.Errorf("step limit (%d) exceeded", vm.MaxSteps)
			}
			vm.Steps += int(recv.I32)
			out := make([]Value, recv.I32)
			for i := range out {
				out[i] = IntVal(int32(i))
			}
			av, err := ArrayVal(out)
			return true, av, err
		}
	}

	// Boolean receivers (`Bool`)
	if recv.Kind == KindBool {
		switch sel {
		case "=", "~=":
			b := args[0]
			if b.Kind != KindBool {
				return true, Value{}, fmt.Errorf("%s on Bool expects Bool, got %s", sel, b.Shape.String())
			}
			vm.OpHalfUnits += 2 // 1.0
			eq := recv.Bool == b.Bool
			if sel == "~=" {
				eq = !eq
			}
			return true, BoolVal(eq), nil
		case "not":
			vm.OpHalfUnits += 2 // 1.0
			return true, BoolVal(!recv.Bool), nil
		case "&":
			if args[0].Kind != KindBool {
				return true, Value{}, fmt.Errorf("& expects Bool, got %s", args[0].Shape.String())
			}
			vm.OpHalfUnits += 2 // 1.0
			return true, BoolVal(recv.Bool && args[0].Bool), nil
		case "|":
			if args[0].Kind != KindBool {
				return true, Value{}, fmt.Errorf("| expects Bool, got %s", args[0].Shape.String())
			}
			vm.OpHalfUnits += 2 // 1.0
			return true, BoolVal(recv.Bool || args[0].Bool), nil
		case "select:else:":
			out, err := selectVal(recv.Bool, args[0], args[1])
			if err != nil {
				return true, Value{}, err
			}
			vm.OpHalfUnits += 2 // 1.0
			return true, out, nil
		case "ifTrue:ifFalse:":
			tQ, fQ := args[0], args[1]
			if tQ.Kind != KindQuot || fQ.Kind != KindQuot || len(tQ.QuotParams) != 0 || len(fQ.QuotParams) != 0 {
				return true, Value{}, fmt.Errorf("ifTrue:ifFalse: expects two 0-parameter blocks")
			}
			vm.OpHalfUnits += 2 // +1.0 structured branch overhead
			chosen, unchosen := fQ, tQ
			if recv.Bool {
				chosen, unchosen = tQ, fQ
			}
			res, err := vm.evalBlock(chosen, nil, "ifTrue:ifFalse:")
			if err != nil {
				return true, Value{}, err
			}
			if res.Kind == KindQuot {
				return true, Value{}, fmt.Errorf("ifTrue:ifFalse: cannot return a block closure")
			}
			otherShape, err := vm.inferUnchosenBranchShape(unchosen)
			if err != nil {
				return true, Value{}, err
			}
			if (res.Kind == KindFloat || res.Kind == KindInt) &&
				(otherShape.Kind == KindFloat || otherShape.Kind == KindInt) &&
				res.Kind != otherShape.Kind {
				if res.Kind == KindInt {
					res = FloatVal(float32(res.I32))
				}
				return true, res, nil
			}
			if !res.Shape.Equal(otherShape) {
				return true, Value{}, fmt.Errorf("ifTrue:ifFalse: arm return type mismatch %s vs %s",
					res.Shape.String(), otherShape.String())
			}
			return true, res, nil
		}
	}

	// Array receivers (`Array`)
	if recv.Kind == KindArray {
		switch sel {
		case "length":
			return true, IntVal(int32(len(recv.Elems))), nil

		case "at:":
			idx := args[0]
			if idx.Kind != KindInt {
				return true, Value{}, fmt.Errorf("at: expected i32 index, got %s", idx.Shape.String())
			}
			if idx.I32 < 0 || int(idx.I32) >= len(recv.Elems) {
				return true, Value{}, fmt.Errorf("at: index %d out of bounds [0, %d)", idx.I32, len(recv.Elems))
			}
			vm.OpHalfUnits += 3 // 1.5
			return true, recv.Elems[idx.I32], nil

		case "rotate:":
			k := args[0]
			if k.Kind != KindInt {
				return true, Value{}, fmt.Errorf("rotate: expected i32 offset, got %s", k.Shape.String())
			}
			n := len(recv.Elems)
			out := make([]Value, n)
			for i := 0; i < n; i++ {
				idx := (i + int(k.I32)) % n
				if idx < 0 {
					idx += n
				}
				out[i] = recv.Elems[idx]
			}
			av, err := ArrayVal(out)
			return true, av, err

		case "sliceFrom:dropLast:":
			s, d := args[0], args[1]
			if s.Kind != KindInt || d.Kind != KindInt {
				return true, Value{}, fmt.Errorf("sliceFrom:dropLast: bounds must be i32")
			}
			n64 := int64(len(recv.Elems))
			s64, d64 := int64(s.I32), int64(d.I32)
			if s64 < 0 || d64 < 0 || s64+d64 >= n64 {
				return true, Value{}, fmt.Errorf("sliceFrom:dropLast: invalid bounds start=%d drop=%d for length %d", s.I32, d.I32, n64)
			}
			av, err := ArrayVal(recv.Elems[int(s64):int(n64-d64)])
			return true, av, err

		case "shift3d:by:":
			unpackI3 := func(v Value, label string) (int, int, int, error) {
				if v.Kind == KindPair && v.Left.Kind == KindInt && v.Right.Kind == KindPair &&
					v.Right.Left.Kind == KindInt && v.Right.Right.Kind == KindInt {
					return int(v.Left.I32), int(v.Right.Left.I32), int(v.Right.Right.I32), nil
				}
				return 0, 0, 0, fmt.Errorf("shift3d:by: %s must be { i32. i32. i32 }, got %s", label, v.Shape.String())
			}
			nx, ny, nz, err := unpackI3(args[0], "dims")
			if err != nil {
				return true, Value{}, err
			}
			dx, dy, dz, err := unpackI3(args[1], "delta")
			if err != nil {
				return true, Value{}, err
			}
			n := len(recv.Elems)
			if nx <= 0 || ny <= 0 || nz <= 0 || nx > n || ny > n/nx || nx*ny*nz != n {
				return true, Value{}, fmt.Errorf("shift3d:by: dims (%d, %d, %d) != array length %d", nx, ny, nz, n)
			}
			emod := func(a, m int) int {
				r := a % m
				if r < 0 {
					r += m
				}
				return r
			}
			out := make([]Value, n)
			for ix := 0; ix < nx; ix++ {
				sx := emod(ix+dx, nx)
				for iy := 0; iy < ny; iy++ {
					sy := emod(iy+dy, ny)
					for iz := 0; iz < nz; iz++ {
						sz := emod(iz+dz, nz)
						out[(ix*ny+iy)*nz+iz] = recv.Elems[(sx*ny+sy)*nz+sz]
					}
				}
			}
			av, err := ArrayVal(out)
			return true, av, err

		case "collect:":
			q := args[0]
			out := make([]Value, len(recv.Elems))
			for i, el := range recv.Elems {
				ev, err := vm.evalBlock(q, []Value{el}, "collect:")
				if err != nil {
					return true, Value{}, err
				}
				out[i] = ev
			}
			av, err := ArrayVal(out)
			return true, av, err

		case "with:collect:":
			other, q := args[0], args[1]
			if other.Kind != KindArray {
				return true, Value{}, fmt.Errorf("with:collect: expected array first argument, got %s", other.Shape.String())
			}
			if len(recv.Elems) != len(other.Elems) {
				return true, Value{}, fmt.Errorf("with:collect: length mismatch %d vs %d", len(recv.Elems), len(other.Elems))
			}
			out := make([]Value, len(recv.Elems))
			for i := range recv.Elems {
				ev, err := vm.evalBlock(q, []Value{recv.Elems[i], other.Elems[i]}, "with:collect:")
				if err != nil {
					return true, Value{}, err
				}
				out[i] = ev
			}
			av, err := ArrayVal(out)
			return true, av, err

		case "inject:into:":
			acc, op := args[0], args[1]
			if acc.Kind == KindQuot {
				return true, Value{}, fmt.Errorf("inject:into: accumulator cannot be a block")
			}
			accShape := acc.Shape
			for _, el := range recv.Elems {
				next, err := vm.evalBlock(op, []Value{acc, el}, "inject:into:")
				if err != nil {
					return true, Value{}, err
				}
				if !next.Shape.Equal(accShape) {
					return true, Value{}, fmt.Errorf("inject:into: step must preserve accumulator type %s, got %s",
						accShape.String(), next.Shape.String())
				}
				acc = next
			}
			return true, acc, nil

		case "scan:into:":
			acc, op := args[0], args[1]
			if acc.Kind == KindQuot {
				return true, Value{}, fmt.Errorf("scan:into: accumulator cannot be a block")
			}
			accShape := acc.Shape
			out := make([]Value, 0, len(recv.Elems))
			for _, el := range recv.Elems {
				next, err := vm.evalBlock(op, []Value{acc, el}, "scan:into:")
				if err != nil {
					return true, Value{}, err
				}
				if !next.Shape.Equal(accShape) {
					return true, Value{}, fmt.Errorf("scan:into: step must preserve accumulator type %s, got %s",
						accShape.String(), next.Shape.String())
				}
				acc = next
				out = append(out, acc)
			}
			av, err := ArrayVal(out)
			return true, av, err
		}
	}

	_ = recvAST
	_ = argASTs
	return false, Value{}, nil
}

func (vm *VM) inferUnchosenBranchShape(q Value) (Shape, error) {
	if vm.branchSC == nil || vm.branchSC.corpus != vm.Corpus {
		vm.branchSC = newCompiler(vm.Corpus, TargetC)
		vm.branchShapeCache = map[branchShapeKey]branchShapeEntry{}
	}
	if len(vm.branchShapeCache) > maxBranchShapeCacheEntries {
		vm.branchShapeCache = map[branchShapeKey]branchShapeEntry{}
	}
	bodyPtr, leaf := quotBodyIdentity(q.QuotBody)

	// First try with captured integers left abstract: when that compiles, the
	// arm's shape does not depend on their values, so one entry serves every
	// evaluation (e.g. a block capturing a loop index).
	var sb strings.Builder
	writeBranchCaptureSig(&sb, q, false)
	absKey := branchShapeKey{body: bodyPtr, leaf: leaf, sig: sb.String()}
	ent, ok := vm.branchShapeCache[absKey]
	if !ok {
		shape, err := vm.compileBranchArmShape(q, false)
		ent = branchShapeEntry{shape: shape, needsConcrete: err != nil}
		vm.branchShapeCache[absKey] = ent
	}
	if !ent.needsConcrete {
		return ent.shape, nil
	}

	// The arm needs compile-time integer values (array lengths, slice bounds),
	// or is genuinely ill-typed: compile it against the actual values.
	sb.Reset()
	writeBranchCaptureSig(&sb, q, true)
	concKey := branchShapeKey{body: bodyPtr, leaf: leaf, sig: sb.String()}
	if ent, ok := vm.branchShapeCache[concKey]; ok {
		return ent.shape, nil
	}
	shape, err := vm.compileBranchArmShape(q, true)
	if err != nil {
		return Shape{}, err
	}
	vm.branchShapeCache[concKey] = branchShapeEntry{shape: shape}
	return shape, nil
}

func (vm *VM) compileBranchArmShape(q Value, concreteInts bool) (Shape, error) {
	sc := vm.branchSC
	// The scratch compiler is reused only for its corpus maps; its emitted code
	// is never read, so drop it (and the SSA budget it consumed) every time.
	sc.lines, sc.constLines = nil, nil
	sc.constCache = map[string]SymVal{}
	sc.indent, sc.nextID, sc.nextConstID, sc.depth = 1, 0, 0, 0
	sc.inConst = false
	sc.metalScratchWords = 0
	sc.heapScopes = [][]string{nil}
	symQ := valToScratchSymInts(sc, q, concreteInts)
	out, err := sc.execBlock(symQ, nil, "ifTrue:ifFalse:")
	if err != nil {
		return Shape{}, err
	}
	if out.Kind == KindQuot {
		return Shape{}, fmt.Errorf("ifTrue:ifFalse: cannot return a block closure")
	}
	return out.Shape, nil
}

// quotBodyIdentity returns a cheap identity for a block body. Copies of an
// ast.Body share their slices and child pointers, so the address of the first
// child identifies the source block; a body that is a single leaf expression
// has no children and is identified by the leaf's contents instead.
func quotBodyIdentity(b ast.Body) (unsafe.Pointer, string) {
	if len(b.Assigns) > 0 {
		return unsafe.Pointer(&b.Assigns[0]), ""
	}
	r := b.Result
	switch {
	case r.Receiver != nil:
		return unsafe.Pointer(r.Receiver), ""
	case r.BlockBody != nil:
		return unsafe.Pointer(r.BlockBody), ""
	case len(r.Args) > 0:
		return unsafe.Pointer(&r.Args[0]), ""
	case len(r.Tuple) > 0:
		return unsafe.Pointer(&r.Tuple[0]), ""
	}
	return nil, fmt.Sprintf("%d|%d|%g|%t|%s|%t|%s|%s|%s", r.Kind, r.IntVal, r.FloatVal, r.BoolVal,
		r.Sym, r.IsConst, r.Selector, r.TargetShape, r.TargetModule)
}

// writeBranchCaptureSig writes everything about a block's captures that can
// affect the shape its body compiles to: capture names and shapes, nested
// block identities, and (when withInts is set) captured integer values.
func writeBranchCaptureSig(sb *strings.Builder, q Value, withInts bool) {
	names := make([]string, 0, len(q.QuotCapt))
	for k := range q.QuotCapt {
		names = append(names, k)
	}
	sort.Strings(names)
	for _, k := range names {
		sb.WriteString(k)
		sb.WriteByte('=')
		writeBranchValueSig(sb, q.QuotCapt[k], withInts)
		sb.WriteByte(';')
	}
	if q.QuotHasSelf && q.QuotSelf != nil {
		sb.WriteString("self=")
		writeBranchValueSig(sb, *q.QuotSelf, withInts)
	}
}

func writeBranchValueSig(sb *strings.Builder, v Value, withInts bool) {
	switch v.Kind {
	case KindInt:
		sb.WriteString("i32")
		if withInts {
			sb.WriteByte('#')
			sb.WriteString(strconv.FormatInt(int64(v.I32), 10))
		}
	case KindPair:
		sb.WriteByte('{')
		writeBranchValueSig(sb, *v.Left, withInts)
		sb.WriteByte('.')
		writeBranchValueSig(sb, *v.Right, withInts)
		sb.WriteByte('}')
	case KindShape:
		sb.WriteString(v.Shape.String())
		sb.WriteByte('(')
		for i := range v.Fields {
			writeBranchValueSig(sb, v.Fields[i], withInts)
			sb.WriteByte(',')
		}
		sb.WriteByte(')')
	case KindQuot:
		ptr, leaf := quotBodyIdentity(v.QuotBody)
		fmt.Fprintf(sb, "[%p|%s|%s|", ptr, leaf, strings.Join(v.QuotParams, ","))
		writeBranchCaptureSig(sb, v, withInts)
		sb.WriteByte(']')
	default:
		// Floats, bools and arrays compile to opaque reads: only the shape matters.
		sb.WriteString(v.Shape.String())
	}
}

func valToScratchSymInts(sc *compiler, v Value, concreteInts bool) SymVal {
	switch v.Kind {
	case KindZeroCot:
		return SymVal{Kind: KindZeroCot, Shape: v.Shape}
	case KindFloat:
		return SymVal{Kind: KindFloat, Shape: v.Shape, Expr: "in_f32"}
	case KindInt:
		if !concreteInts {
			return SymVal{Kind: KindInt, Shape: v.Shape, Expr: "in_i32"}
		}
		return SymVal{Kind: KindInt, Shape: v.Shape, Expr: fmtI32Literal(v.I32)}
	case KindBool:
		return SymVal{Kind: KindBool, Shape: v.Shape, Expr: "in_bool"}
	case KindPair:
		l := valToScratchSymInts(sc, *v.Left, concreteInts)
		r := valToScratchSymInts(sc, *v.Right, concreteInts)
		return SymVal{Kind: KindPair, Shape: v.Shape, Left: &l, Right: &r}
	case KindShape:
		fields := make([]SymVal, len(v.Fields))
		for i := range v.Fields {
			fields[i] = valToScratchSymInts(sc, v.Fields[i], concreteInts)
		}
		return SymVal{Kind: KindShape, Shape: v.Shape, Fields: fields}
	case KindArray:
		return sc.readFromImmutableBuf("in_buf", "0", v.Shape)
	case KindQuot:
		capt := make(map[string]SymVal, len(v.QuotCapt))
		for k, cv := range v.QuotCapt {
			capt[k] = valToScratchSymInts(sc, cv, concreteInts)
		}
		sq := SymVal{
			Kind:        KindQuot,
			Shape:       Shape{Kind: KindQuot},
			QuotParams:  append([]string(nil), v.QuotParams...),
			QuotBody:    v.QuotBody,
			QuotCapt:    capt,
			QuotHasSelf: v.QuotHasSelf,
		}
		if v.QuotHasSelf && v.QuotSelf != nil {
			sv := valToScratchSymInts(sc, *v.QuotSelf, concreteInts)
			sq.QuotSelf = &sv
		}
		return sq
	}
	return SymVal{}
}
