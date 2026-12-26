package ast

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// PrimitiveInfo documents a base Laminate `.lam` or `.lay` primitive for CLI inspection and validation.
type PrimitiveInfo struct {
	Name     string
	Category string
	Effect   string
	Desc     string
}

var primitiveSet = func() map[string]bool {
	m := make(map[string]bool, len(DefaultScalaLamPrimitives))
	for _, p := range DefaultScalaLamPrimitives {
		m[p.Name] = true
	}
	return m
}()

func IsPrimitive(selector string) bool {
	return primitiveSet[selector]
}

func isASCIIAlpha(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

func isASCIILower(b byte) bool {
	return b >= 'a' && b <= 'z'
}

func isASCIIUpper(b byte) bool {
	return b >= 'A' && b <= 'Z'
}

func isASCIIDigit(b byte) bool {
	return b >= '0' && b <= '9'
}

// BuiltinCapitalizedNames are the 9 built-in receiver/type names in the global capitalized table (§1.2).
var BuiltinCapitalizedNames = map[string]bool{
	"Value":   true,
	"Number":  true,
	"Float":   true,
	"Int":     true,
	"Bool":    true,
	"ZeroCot": true,
	"Tuple":   true,
	"Array":   true,
	"Buffer":  true,
}

// IsReservedVarName reports whether `name` cannot be bound as a local, parameter, or shape slot (§1.1).
func IsReservedVarName(name string) bool {
	switch name {
	case "self", "true", "false", "ZeroCot", "f32", "f64", "i32", "bool":
		return true
	}
	return false
}

// ForbiddenSlotSelectors are built-in unary selectors that shape slot names cannot shadow (§1.2).
var ForbiddenSlotSelectors = map[string]bool{
	"asTuple": true,
	"length":  true,
	"value":   true,
	"not":     true,
	"negated": true,
	"sin":     true,
	"cos":     true,
	"exp":     true,
	"sqrt":    true,
	"iota":    true,
}

var reservedGradShapeRE = regexp.MustCompile(`_[0-9]+(Grad|Tape)$`)

// IsReservedGradShapeName reports whether a shape name ends in `_[0-9]+(Grad|Tape)` (§1.1, §5).
func IsReservedGradShapeName(name string) bool {
	return reservedGradShapeRE.MatchString(name)
}

// Fixed13BinaryOps is the complete set of legal binary operator selectors (§2.2).
var Fixed13BinaryOps = map[string]int{
	"*":  3,
	"/":  3,
	"%":  3,
	"+":  4,
	"-":  4,
	"=":  5,
	"~=": 5,
	"<":  5,
	">":  5,
	"<=": 5,
	">=": 5,
	"&":  6,
	"|":  6,
}

var binaryOpToAlias = map[string]string{
	"+":  "add:",
	"-":  "sub:",
	"*":  "mul:",
	"/":  "div:",
	"%":  "mod:",
	"=":  "eq:",
	"~=": "ne:",
	"<":  "lt:",
	">":  "gt:",
	"<=": "le:",
	">=": "ge:",
	"&":  "and:",
	"|":  "or:",
}

var aliasToBinaryOp = map[string]string{
	"add:": "+",
	"sub:": "-",
	"mul:": "*",
	"div:": "/",
	"mod:": "%",
	"eq:":  "=",
	"ne:":  "~=",
	"lt:":  "<",
	"gt:":  ">",
	"le:":  "<=",
	"ge:":  ">=",
	"and:": "&",
	"or:":  "|",
}

// BinaryOpAlias returns the alphanumeric keyword alias for a binary operator (e.g. "*" -> "mul:").
func BinaryOpAlias(op string) (string, bool) {
	a, ok := binaryOpToAlias[op]
	return a, ok
}

// AliasToBinaryOp maps an alphanumeric operator alias back to its binary symbol (e.g. "mul:" -> "*").
func AliasToBinaryOp(alias string) (string, bool) {
	op, ok := aliasToBinaryOp[alias]
	return op, ok
}

// IsBuiltinMethodOnReceiver reports whether defining `recv >> sel` would shadow a built-in primitive (§3).
func IsBuiltinMethodOnReceiver(recv, sel string) bool {
	switch recv {
	case "Float":
		switch sel {
		case "+", "-", "*", "/", "negated", "sin", "cos", "exp", "sqrt", "ln", "atan2:", "rsqrt",
			"=", "~=", "<", ">", "<=", ">=", "f32", "f64", "toI32", "floorI32":
			return true
		}
	case "Int":
		switch sel {
		case "+", "-", "*", "/", "%", "negated", "sin", "cos", "exp", "sqrt", "ln", "atan2:", "rsqrt",
			"=", "~=", "<", ">", "<=", ">=", "iota", "f32", "f64", "toI32", "floorI32":
			return true
		}
	case "Number":
		switch sel {
		case "+", "-", "*", "/", "%", "negated", "sin", "cos", "exp", "sqrt", "ln", "atan2:", "rsqrt",
			"=", "~=", "<", ">", "<=", ">=", "f32", "f64", "toI32", "floorI32":
			return true
		}
	case "Bool":
		switch sel {
		case "=", "~=", "not", "&", "|", "select:else:", "ifTrue:ifFalse:":
			return true
		}
	case "Array":
		switch sel {
		case "length", "at:", "rotate:", "sliceFrom:dropLast:", "at:put:", "shift3d:by:", "shift3d:by:halo:",
			"collect:", "with:collect:", "inject:into:", "scan:into:":
			return true
		}
	case "Buffer":
		switch sel {
		case "length", "at:", "shift3d:by:halo:",
			"collect:", "with:collect:", "with:collect2d:",
			"inject:into:", "reduce2dWith:init:into:", "scatterAddFrom:using:",
			"luSolve:",
			"pcgFrom:tol:maxIters:operator:precond:",
			"bicgstabFrom:tol:maxIters:operator:precond:",
			"convergeTol:maxIters:step:",
			"evolveSteps:checkpoints:step:":
			return true
		}
	case "Tuple":
		switch sel {
		case "f32", "f64":
			return true
		}
	case "Value":
		switch sel {
		case "=", "~=", "f32", "f64", "value", "value:", "value:value:":
			return true
		}
	}
	return false
}

// IsLayOnlySelector reports whether `sel` is one of `.lay`'s runtime `Buffer` / solver stage messages
// that cannot appear inside `.lam` per-thread register plies (§4.1, §4.2).
func IsLayOnlySelector(sel string) bool {
	switch sel {
	case "shift3d:by:halo:",
		"with:collect2d:",
		"reduce2dWith:init:into:",
		"scatterAddFrom:using:",
		"luSolve:",
		"pcgFrom:tol:maxIters:operator:precond:",
		"bicgstabFrom:tol:maxIters:operator:precond:",
		"convergeTol:maxIters:step:",
		"evolveSteps:checkpoints:step:":
		return true
	}
	return false
}

// PascalCaseStem converts a file path stem into its default `<ModuleName>` (§1.2):
// e.g. `complex.lam` -> `Complex`, `heat_3d.lam` -> `Heat3d`, `""` -> `Main`.
func PascalCaseStem(path string) string {
	if strings.TrimSpace(path) == "" {
		return "Main"
	}
	base := filepath.Base(path)
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)
	if stem == "" {
		return "Main"
	}
	var sb strings.Builder
	capNext := true
	for i := 0; i < len(stem); i++ {
		c := stem[i]
		if isASCIIAlpha(c) {
			if capNext && isASCIILower(c) {
				sb.WriteByte(c - 'a' + 'A')
			} else {
				sb.WriteByte(c)
			}
			capNext = false
		} else if isASCIIDigit(c) {
			if sb.Len() == 0 {
				sb.WriteByte('M')
			}
			sb.WriteByte(c)
			capNext = false
		} else {
			capNext = true
		}
	}
	if sb.Len() == 0 {
		return "Main"
	}
	res := sb.String()
	if !isASCIIUpper(res[0]) {
		res = "M" + res
	}
	return res
}

// SelectorWordsAndArity decomposes a Smalltalk selector into its constituent words and parameter arity:
//   - "run" -> (["run"], 0)
//   - "run:" -> (["run"], 1)
//   - "rotatePoints:by:" -> (["rotatePoints", "by"], 2)
//   - "*" -> (["mul"], 1)
func SelectorWordsAndArity(selector string) ([]string, int) {
	if alias, isBin := BinaryOpAlias(selector); isBin {
		w := strings.TrimSuffix(alias, ":")
		return []string{w}, 1
	}
	if !strings.Contains(selector, ":") {
		return []string{selector}, 0
	}
	parts := strings.Split(strings.TrimSuffix(selector, ":"), ":")
	return parts, len(parts)
}

// ScalaKernelSymbolName computes the injective v2 C99 & Metal function symbol `lam_<mangled_pkg>__<fn>` (§8.1),
// mapping `@grad` kernel projections `<fn>.fwd` / `<fn>.bwd` / `<fn>.vjp` to `lam_<mangled_pkg>__<fn>__fwd` etc.
func ScalaKernelSymbolName(pkgName, fnName string) string {
	mPkg := ManglePackageName(pkgName)
	if mPkg == "" {
		mPkg = "main"
	}
	if alias, isBin := BinaryOpAlias(fnName); isBin {
		fnName = strings.TrimSuffix(alias, ":")
	} else if strings.Contains(fnName, ":") {
		words, arity := SelectorWordsAndArity(fnName)
		fnName = fmt.Sprintf("%s_%d", strings.Join(words, "_"), arity)
	}
	return fmt.Sprintf("lam_%s__%s", mPkg, strings.ReplaceAll(fnName, ".", "__"))
}

// DimSpec represents an array dimension specification (`/* empty */` for `T[]`, or `DimAtom ('*' DimAtom)*`).
type DimSpec struct {
	IsEmpty bool     // true for unindexed `T[]`
	Atoms   []string // e.g. ["9"], ["N"], ["N", "N"] for `N*N`
}

func (d DimSpec) Clone() DimSpec {
	return DimSpec{
		IsEmpty: d.IsEmpty,
		Atoms:   append([]string(nil), d.Atoms...),
	}
}

func FormatDimSpec(d DimSpec) string {
	if d.IsEmpty || len(d.Atoms) == 0 {
		return ""
	}
	return strings.Join(d.Atoms, "*")
}

// TypeKind classifies static `TypeExpr` and `SlotTypeExpr` AST nodes.
type TypeKind int

const (
	TypeBuiltin TypeKind = iota // f32, f64, i32, bool, ZeroCot, Float (slot-only)
	TypeNamed                   // UpperIdent ('[' DimSpec (',' DimSpec)* ']')? ('f32' | 'f64')?
	TypeTuple                   // '{' TypeExpr ('.' TypeExpr)+ '}'
	TypeArray                   // Elem '[' DimSpec ']'
)

// TypeExpr represents a Value Smalltalk type annotation (§1.3).
type TypeExpr struct {
	Kind        TypeKind
	Name        string     // TypeBuiltin or TypeNamed
	TypeArgs    []DimSpec  // TypeNamed optional dimension arguments `[C, F]`
	ValTypeArgs []TypeExpr // TypeNamed optional value type arguments (e.g. `Panel[Vec3[F64]]` in Scala `.lay`)
	Prec        string     // TypeNamed optional precision override ("", "f32", "f64")
	Tuple       []TypeExpr // TypeTuple (>= 2 elements)
	Elem        *TypeExpr  // TypeArray element type
	Dim         DimSpec    // TypeArray dimension (for Buf2D, product `M*N`)
	IsLayBuf    bool       // true when TypeArray represents a runtime `.lay` `Buf` / `Buf2D` rather than register `Arr`
	IsBuf2D     bool       // true when TypeArray represents `Buf2D[Elem, RowsDim, ColsDim]`
	RowsDim     DimSpec    // `Buf2D` row dimension `M`
	ColsDim     DimSpec    // `Buf2D` column dimension `N`
}

func (t TypeExpr) Clone() TypeExpr {
	out := TypeExpr{
		Kind:     t.Kind,
		Name:     t.Name,
		Prec:     t.Prec,
		Dim:      t.Dim.Clone(),
		IsLayBuf: t.IsLayBuf,
		IsBuf2D:  t.IsBuf2D,
		RowsDim:  t.RowsDim.Clone(),
		ColsDim:  t.ColsDim.Clone(),
	}
	if len(t.TypeArgs) > 0 {
		out.TypeArgs = make([]DimSpec, len(t.TypeArgs))
		for i := range t.TypeArgs {
			out.TypeArgs[i] = t.TypeArgs[i].Clone()
		}
	}
	if len(t.ValTypeArgs) > 0 {
		out.ValTypeArgs = make([]TypeExpr, len(t.ValTypeArgs))
		for i := range t.ValTypeArgs {
			out.ValTypeArgs[i] = t.ValTypeArgs[i].Clone()
		}
	}
	if len(t.Tuple) > 0 {
		out.Tuple = make([]TypeExpr, len(t.Tuple))
		for i := range t.Tuple {
			out.Tuple[i] = t.Tuple[i].Clone()
		}
	}
	if t.Elem != nil {
		el := t.Elem.Clone()
		out.Elem = &el
	}
	return out
}

// FormatTypeExpr formats a TypeExpr back into canonical Value Smalltalk postfix syntax.
func FormatTypeExpr(t TypeExpr) string {
	switch t.Kind {
	case TypeBuiltin:
		return t.Name
	case TypeNamed:
		s := t.Name
		if len(t.ValTypeArgs) > 0 {
			parts := make([]string, len(t.ValTypeArgs))
			for i, a := range t.ValTypeArgs {
				parts[i] = FormatTypeExpr(a)
			}
			s += "[" + strings.Join(parts, ", ") + "]"
		} else if len(t.TypeArgs) > 0 {
			parts := make([]string, len(t.TypeArgs))
			for i, a := range t.TypeArgs {
				parts[i] = FormatDimSpec(a)
			}
			s += "[" + strings.Join(parts, ", ") + "]"
		}
		if t.Prec != "" {
			s += " " + t.Prec
		}
		return s
	case TypeTuple:
		parts := make([]string, len(t.Tuple))
		for i, el := range t.Tuple {
			parts[i] = FormatTypeExpr(el)
		}
		return "{ " + strings.Join(parts, ". ") + " }"
	case TypeArray:
		// Unroll nested array chain `Array(D1, Array(D2, Base))` -> `Base[D1][D2]`.
		var dims []DimSpec
		curr := &t
		for curr.Kind == TypeArray {
			dims = append(dims, curr.Dim)
			curr = curr.Elem
		}
		baseStr := FormatTypeExpr(*curr)
		if curr.Kind == TypeNamed && curr.Prec != "" {
			baseStr = "(" + baseStr + ")"
		}
		var sb strings.Builder
		sb.WriteString(baseStr)
		for _, d := range dims {
			sb.WriteByte('[')
			sb.WriteString(FormatDimSpec(d))
			sb.WriteByte(']')
		}
		return sb.String()
	}
	return "?"
}

// ImportDecl represents `import 'path' [as Alias]`.
type ImportDecl struct {
	Path  string
	Alias string
}

// SlotDecl represents `<SlotTypeExpr> <slotName>` inside a `shape` block.
type SlotDecl struct {
	Type TypeExpr
	Name string
}

func (s SlotDecl) Clone() SlotDecl {
	return SlotDecl{Type: s.Type.Clone(), Name: s.Name}
}

// ShapeDecl represents `shape Name[Dims?] { Type slot. ... }` or Scala `case class Name(f1, ...)`.
type ShapeDecl struct {
	Name             string
	Module           string
	IsLay            bool
	Untyped          bool // true for Scala `.lam` `case class`es without a companion `.lay` layout refinement
	ScalaValueStruct bool // true for Scala `.lay` concrete-layout value `case class`es (supporting recursive `.toF64`/`.toF32` in registers per §5.1)
	IsSynthesized    bool // true for compiler-synthesized in-memory `@grad` (`Grad`, `Tape`, `Struct.Cot`) shapes (`0` `L_static`)
	DimParams        []string
	Slots            []SlotDecl
	ImportedFrom     string
	StartByte        int
	EndByte          int
}

func (s ShapeDecl) Clone() ShapeDecl {
	slots := make([]SlotDecl, len(s.Slots))
	for i := range s.Slots {
		slots[i] = s.Slots[i].Clone()
	}
	return ShapeDecl{
		Name:             s.Name,
		Module:           s.Module,
		IsLay:            s.IsLay,
		Untyped:          s.Untyped,
		ScalaValueStruct: s.ScalaValueStruct,
		IsSynthesized:    s.IsSynthesized,
		DimParams:        append([]string(nil), s.DimParams...),
		Slots:            slots,
		ImportedFrom:     s.ImportedFrom,
		StartByte:        s.StartByte,
		EndByte:          s.EndByte,
	}
}

// ConstructorSelector returns the synthesized keyword constructor selector (e.g. "re:im:").
func (s ShapeDecl) ConstructorSelector() string {
	var sb strings.Builder
	for _, sl := range s.Slots {
		sb.WriteString(sl.Name)
		sb.WriteByte(':')
	}
	return sb.String()
}

// ConstDecl represents a top-level compile-time constant `Name := expr.`.
type ConstDecl struct {
	Name         string
	Module       string
	IsLay        bool
	Value        Expr
	ImportedFrom string
	StartByte    int
	EndByte      int
}

func (c ConstDecl) Clone() ConstDecl {
	return ConstDecl{
		Name:         c.Name,
		Module:       c.Module,
		IsLay:        c.IsLay,
		Value:        c.Value.Clone(),
		ImportedFrom: c.ImportedFrom,
		StartByte:    c.StartByte,
		EndByte:      c.EndByte,
	}
}

// MethodDecl represents either a `Receiver >> selector [ body ]` instance ply (`IsInstance == true`)
// or a receiverless module-level helper ply `selector [ body ]` (`IsInstance == false`).
type MethodDecl struct {
	IsInstance    bool
	IsLay         bool
	IsSynthesized bool // true for compiler-synthesized in-memory `@grad` methods (`0` `L_static`)
	Module        string
	Receiver      string // non-empty iff IsInstance
	Selector      string // e.g. "cis", "*", "fromPolarR:theta:"
	IsBinary      bool
	Keywords      []string
	Params        []string
	ParamClauses  [][]string // Scala parameter clauses (e.g. `def f(a, b)(c)` -> `[["a","b"], ["c"]]`)
	Body          Body
	ImportedFrom  string
	StartByte     int
	EndByte       int
}

// Key returns a unique canonical dictionary key for this method across the import closure:
// `Receiver>>Selector` for instance plies, `Module.Selector` for module plies.
func (m MethodDecl) Key() string {
	if m.IsInstance {
		return m.Receiver + ">>" + m.Selector
	}
	return m.Module + "." + m.Selector
}

func (m MethodDecl) Clone() MethodDecl {
	var clauses [][]string
	if len(m.ParamClauses) > 0 {
		clauses = make([][]string, len(m.ParamClauses))
		for i := range m.ParamClauses {
			clauses[i] = append([]string(nil), m.ParamClauses[i]...)
		}
	}
	return MethodDecl{
		IsInstance:    m.IsInstance,
		IsLay:         m.IsLay,
		IsSynthesized: m.IsSynthesized,
		Module:        m.Module,
		Receiver:      m.Receiver,
		Selector:      m.Selector,
		IsBinary:      m.IsBinary,
		Keywords:      append([]string(nil), m.Keywords...),
		Params:        append([]string(nil), m.Params...),
		ParamClauses:  clauses,
		Body:          m.Body.Clone(),
		ImportedFrom:  m.ImportedFrom,
		StartByte:     m.StartByte,
		EndByte:       m.EndByte,
	}
}

// KernelParam is a typed parameter `TypeExpr LowerIdent` in a `kernel` header.
type KernelParam struct {
	Type TypeExpr
	Name string
}

func (p KernelParam) Clone() KernelParam {
	return KernelParam{Type: p.Type.Clone(), Name: p.Name}
}

// RenderToneMap describes optional host-side tone mapping declared in `@render(..., toneMap = ...)`.
type RenderToneMap struct {
	Curve    string  // "none" | "aces-narkowicz"
	Exposure float64 // > 0 when Curve == "aces-narkowicz"
}

func (t *RenderToneMap) Clone() *RenderToneMap {
	if t == nil {
		return nil
	}
	cp := *t
	return &cp
}

// RenderSpec stores validated `@render(...)` metadata attached to a `kernel def`.
type RenderSpec struct {
	Format           string         // "rgb32f" | "rgba32f"
	WidthPath        string         // dotted path from kernel parameter to I32 field/param
	HeightPath       string         // dotted path from kernel parameter to I32 field/param
	PixelDim         string         // symbolic dim parameter of returned Buf[Vec3/Vec4[F32], N]
	JitterXPath      string         // optional dotted path to F32
	JitterYPath      string         // optional dotted path to F32
	OutputLinearPath string         // optional dotted path to Bool
	ToneMap          *RenderToneMap // optional host tone map
	Line             int
	Col              int
}

func (r *RenderSpec) Clone() *RenderSpec {
	if r == nil {
		return nil
	}
	cp := *r
	cp.ToneMap = r.ToneMap.Clone()
	return &cp
}

// KernelDecl represents `kernel selector -> ReturnType [ body ]`.
type KernelDecl struct {
	Module        string
	IsLay         bool
	IsSynthesized bool // true for compiler-synthesized `@grad kernel def` `.fwd`/`.bwd`/`.vjp` projections (`0` `L_static`)
	Selector      string
	DimParams     []string
	Keywords      []string
	Params        []KernelParam
	ReturnType    TypeExpr
	Render        *RenderSpec
	Body          Body
	StartByte     int
	EndByte       int
}

func (k KernelDecl) Clone() KernelDecl {
	params := make([]KernelParam, len(k.Params))
	for i := range k.Params {
		params[i] = k.Params[i].Clone()
	}
	return KernelDecl{
		Module:        k.Module,
		IsLay:         k.IsLay,
		IsSynthesized: k.IsSynthesized,
		Selector:      k.Selector,
		DimParams:     append([]string(nil), k.DimParams...),
		Keywords:      append([]string(nil), k.Keywords...),
		Params:        params,
		ReturnType:    k.ReturnType.Clone(),
		Render:        k.Render.Clone(),
		Body:          k.Body.Clone(),
		StartByte:     k.StartByte,
		EndByte:       k.EndByte,
	}
}

// AssignStmt represents `(LowerIdent | TuplePat) := Expr`.
type AssignStmt struct {
	Var              string        // single variable binding
	TuplePat         []string      // tuple destructuring `{ a. b. ... } :=` or `val (a, b, ...) =` (len >= 2)
	StrictTupleArity bool          // true for user-written Scala tuple patterns requiring exact TupleArity match
	Value            Expr
	LayTypeAnn       *ScalaTypeAst // optional `: TypeExpr` annotation on Scala `.lay` local `val` binding
}

func (a AssignStmt) Clone() AssignStmt {
	var ann *ScalaTypeAst
	if a.LayTypeAnn != nil {
		cp := a.LayTypeAnn.Clone()
		ann = &cp
	}
	return AssignStmt{
		Var:              a.Var,
		TuplePat:         append([]string(nil), a.TuplePat...),
		StrictTupleArity: a.StrictTupleArity,
		Value:            a.Value.Clone(),
		LayTypeAnn:       ann,
	}
}

// Body represents `Temps? (Assign '.')* Expr '.'?`.
type Body struct {
	Temps   []string
	Assigns []AssignStmt
	Result  Expr
}

func (b Body) Clone() Body {
	asgns := make([]AssignStmt, len(b.Assigns))
	for i := range b.Assigns {
		asgns[i] = b.Assigns[i].Clone()
	}
	return Body{
		Temps:   append([]string(nil), b.Temps...),
		Assigns: asgns,
		Result:  b.Result.Clone(),
	}
}

// ExprKind classifies Value Smalltalk expression nodes.
type ExprKind int

const (
	ExprInt ExprKind = iota
	ExprFloat
	ExprBool
	ExprZeroCot
	ExprSymbol // #periodic, #zero
	ExprSelf
	ExprIdent // local/param, top-level Const, or static qualifier receiver
	ExprTuple // { e1. e2. ... }
	ExprBlock // [ :x :y | body ]
	ExprSend  // receiver selector args...
)

// StaticSendKind tags compile-time-qualified sends resolved during module loading.
type StaticSendKind int

const (
	SendValue          StaticSendKind = iota // runtime value receiver (instance method, primitive, or slot read)
	SendShapeCtor                            // `ShapeName kw1: ...` keyword constructor
	SendShapeFromTuple                       // `ShapeName fromTuple: t`
	SendModuleMethod                         // `ModuleOrAlias selector ...`
)

// Expr represents an expression in Value Smalltalk.
type Expr struct {
	Kind        ExprKind
	IntVal      int64
	FloatVal    float64
	FloatSuffix byte // 0, 'f' (F32), or 'd' (F64) on Scala `.lay` float literals
	FloatFolded bool // compiler-folded constant of known precision: exempt from the source literal range guard
	BoolVal     bool
	Sym         string // ExprSymbol or ExprIdent name
	IsConst     bool   // true when ExprIdent resolves to a top-level ConstDecl
	Tuple       []Expr // ExprTuple (len >= 2)
	BlockPars      []string
	BlockParamAnns []*ScalaTypeAst // optional `: TypeExpr` annotations on Scala `.lay` lambda parameters
	BlockBody      *Body

	// Optional source span for typechecker & dual-span `.lam`+`.lay` diagnostics:
	File string
	Line int
	Col  int

	// ExprSend fields:
	Op            PrimOp // typed built-in primitive opcode (OpNone for user sends / slot reads / constructors)
	TupleIdx      int    // 1-based tuple projection index when Op == OpTupleProj
	Receiver      *Expr
	Selector      string
	IsBinary      bool
	Keywords      []string
	Args          []Expr
	ArgNames      []string       // optional per-arg `paramName` (`""` for positional) when named args await method dispatch
	NamedArgCount int            // count of `name = expr` slots at this call site for `L_static` (§8.2)
	CallTypeArgs  []ScalaTypeArg // optional explicit `[TypeArg, ...]` at Scala `.lay` call site
	SendKind      StaticSendKind
	TargetShape   string // non-empty for SendShapeCtor / SendShapeFromTuple
	TargetModule  string // canonical `<ModuleName>` for SendModuleMethod
}

func (e Expr) Clone() Expr {
	out := e
	if len(e.Tuple) > 0 {
		out.Tuple = make([]Expr, len(e.Tuple))
		for i := range e.Tuple {
			out.Tuple[i] = e.Tuple[i].Clone()
		}
	}
	if len(e.BlockPars) > 0 {
		out.BlockPars = append([]string(nil), e.BlockPars...)
	}
	if len(e.BlockParamAnns) > 0 {
		out.BlockParamAnns = make([]*ScalaTypeAst, len(e.BlockParamAnns))
		for i, a := range e.BlockParamAnns {
			if a != nil {
				cp := a.Clone()
				out.BlockParamAnns[i] = &cp
			}
		}
	}
	if e.BlockBody != nil {
		b := e.BlockBody.Clone()
		out.BlockBody = &b
	}
	if e.Receiver != nil {
		r := e.Receiver.Clone()
		out.Receiver = &r
	}
	if len(e.Keywords) > 0 {
		out.Keywords = append([]string(nil), e.Keywords...)
	}
	if len(e.ArgNames) > 0 {
		out.ArgNames = append([]string(nil), e.ArgNames...)
	}
	if len(e.CallTypeArgs) > 0 {
		out.CallTypeArgs = make([]ScalaTypeArg, len(e.CallTypeArgs))
		for i := range e.CallTypeArgs {
			out.CallTypeArgs[i] = e.CallTypeArgs[i].Clone()
		}
	}
	if len(e.Args) > 0 {
		out.Args = make([]Expr, len(e.Args))
		for i := range e.Args {
			out.Args[i] = e.Args[i].Clone()
		}
	}
	return out
}

// ReorderNamedArgs validates and reorders positional-then-named arguments (`argNames[i] == ""` for positional)
// into `paramNames` declaration order (§3.2).
func ReorderNamedArgs[T any](paramNames []string, args []T, argNames []string, calleeLabel string) ([]T, error) {
	if len(args) != len(paramNames) {
		return nil, fmt.Errorf("%s expects %d arguments (%s), got %d",
			calleeLabel, len(paramNames), strings.Join(paramNames, ", "), len(args))
	}
	if len(argNames) == 0 {
		return args, nil
	}
	hasNamed := false
	for _, n := range argNames {
		if n != "" {
			hasNamed = true
			break
		}
	}
	if !hasNamed {
		return args, nil
	}
	paramIdx := make(map[string]int, len(paramNames))
	for i, p := range paramNames {
		paramIdx[p] = i
	}
	out := make([]T, len(paramNames))
	filled := make([]bool, len(paramNames))
	seenNamed := false
	for i, arg := range args {
		name := ""
		if i < len(argNames) {
			name = argNames[i]
		}
		if name == "" {
			if seenNamed {
				return nil, fmt.Errorf("%s: positional argument cannot follow named arguments", calleeLabel)
			}
			out[i] = arg
			filled[i] = true
			continue
		}
		seenNamed = true
		idx, ok := paramIdx[name]
		if !ok {
			return nil, fmt.Errorf("%s has no parameter named %q (expected %s)",
				calleeLabel, name, strings.Join(paramNames, ", "))
		}
		if filled[idx] {
			return nil, fmt.Errorf("%s: parameter %q specified more than once", calleeLabel, name)
		}
		out[idx] = arg
		filled[idx] = true
	}
	return out, nil
}

// ManglePackageName converts a dotted Scala package name (`hydro.kochin`) into its injective
// dot-free module identifier (`hydro__kochin`) per §8.1.
func ManglePackageName(pkg string) string {
	return strings.ReplaceAll(pkg, ".", "__")
}

// ScalaGradSpec describes one concrete monomorphized `@grad` `.lay` `def` or `kernel def`
// (either compiler-synthesized in memory or backed by a same-file custom `grad f { ... }` block).
type ScalaGradSpec struct {
	Package        string        // dotted Scala package name (e.g. "hydro.froude")
	Module         string        // `Corpus` module name (e.g. "HydroFroude")
	File           string        // defining `.lay` file label
	IsRootPkg      bool          // true when declared in the root package
	OrigName       string        // source `.lay` function name (e.g. "quad1Img", "sinc", "kochinRw")
	MonoPrimalSel  string        // concrete monomorphized primal selector (`"quad1Img"`, `"sinc_lay_F64"`)
	FloatParamName string        // optional `[T: Float]` formal name ("" when concrete)
	FloatArgName   string        // concrete `"F32"` or `"F64"` bound to `FloatParamName`
	DimParams      []string      // symbolic runtime dimensions `[M, N]` in declaration order
	IsKernel       bool          // `@grad kernel def` vs `@grad def`
	IsStage        bool          // true when parameters/return/body use runtime `Buf`/`Buf2D`/containers
	IsCustom       bool          // true when overridden by a hand-written same-file `grad f { ... }` block
	IsRemat        bool          // true when annotated with `@grad(remat)` (input-checkpointed Tape = (p1, ..., pk))
	Params         []KernelParam // concrete primal parameters `(p1: T1, ..., pk: Tk)`
	ParamClauses   [][]string    // source parameter clauses
	ParamActive    []bool        // `true` iff parameter `i` has >= 1 float leaf (and appears in `Grad`)
	ParamCotTypes  []TypeExpr    // concrete `Cot(Ti)` (`ZeroCot` when `!ParamActive[i]`)
	ReturnType     TypeExpr      // concrete primal return type `Out`
	OutCotType     TypeExpr      // concrete `Cot(Out)`
	GradShapeName  string        // concrete `ShapeDecl.Name` for `f.Grad[...]` in `Corpus.Shapes`
	TapeShapeName  string        // concrete `ShapeDecl.Name` for `f.Tape[...]` in `Corpus.Shapes`
	CustomTapeType *TypeExpr     // underlying `TypeExpr` when `IsCustom == true`
	ScalarFloat    string        // `""` on stage `Grad`, `"f32"` / `"f64"` when `+`/`*`/`dot` synthesized, `"+"` if `+` only
	FwdMethodSel   string        // `MethodDecl.Selector` in `Module` (`""` if kernel-only without method)
	BwdMethodSel   string        // `MethodDecl.Selector` in `Module`
	VJPMethodSel   string        // `MethodDecl.Selector` in `Module`
	FwdKernelSel   string        // `KernelDecl.Selector` (`"<fn>.fwd"` when `IsKernel && IsRootPkg`)
	BwdKernelSel   string        // `KernelDecl.Selector` (`"<fn>.bwd"` when `IsKernel && IsRootPkg`)
	VJPKernelSel   string        // `KernelDecl.Selector` (`"<fn>.vjp"` when `IsKernel && IsRootPkg`)
	Synthesized    bool          // set to `true` after `pkg/lam` in-memory synthesis completes
}

func (s ScalaGradSpec) Clone() ScalaGradSpec {
	out := s
	out.DimParams = append([]string(nil), s.DimParams...)
	if len(s.Params) > 0 {
		out.Params = make([]KernelParam, len(s.Params))
		for i := range s.Params {
			out.Params[i] = s.Params[i].Clone()
		}
	}
	if len(s.ParamClauses) > 0 {
		out.ParamClauses = make([][]string, len(s.ParamClauses))
		for i := range s.ParamClauses {
			out.ParamClauses[i] = append([]string(nil), s.ParamClauses[i]...)
		}
	}
	out.ParamActive = append([]bool(nil), s.ParamActive...)
	if len(s.ParamCotTypes) > 0 {
		out.ParamCotTypes = make([]TypeExpr, len(s.ParamCotTypes))
		for i := range s.ParamCotTypes {
			out.ParamCotTypes[i] = s.ParamCotTypes[i].Clone()
		}
	}
	out.ReturnType = s.ReturnType.Clone()
	out.OutCotType = s.OutCotType.Clone()
	if s.CustomTapeType != nil {
		ct := s.CustomTapeType.Clone()
		out.CustomTapeType = &ct
	}
	return out
}

// SourceFileEntry records one file in a `Corpus`'s transitive `.lam`/`.lay` source closure for G1 provenance headers (§8.1).
// `Key` uses the machine-independent canonical form `"<package>/<basename>"` so generated SHA-256 provenance headers
// are byte-for-byte identical across machines and CI checkouts.
type SourceFileEntry struct {
	Key    string
	SHA256 string
}

// ComputeSourceSHA256Hex returns the lowercase 64-character hex SHA-256 digest of `src`.
func ComputeSourceSHA256Hex(src string) string {
	sum := sha256.Sum256([]byte(src))
	return hex.EncodeToString(sum[:])
}

// BuildSourceFileKey computes the canonical machine-independent provenance key `"<pkgName>/<basename>"`.
func BuildSourceFileKey(pkgName, label, defaultExt string) string {
	pkg := strings.TrimSpace(pkgName)
	if pkg == "" {
		pkg = "main"
	}
	base := filepath.Base(strings.TrimSpace(label))
	if base == "" || base == "." || base == "/" || strings.HasPrefix(base, "<") {
		base = pkg + defaultExt
	}
	return pkg + "/" + base
}

// NormalizeSourceFiles deduplicates identical `(Key, SHA256)` pairs and lexicographically sorts `entries`
// by `(Key, SHA256)` so distinct files can never overwrite each other in the G1 provenance closure.
func NormalizeSourceFiles(entries []SourceFileEntry) []SourceFileEntry {
	if len(entries) == 0 {
		return nil
	}
	type pairKey struct {
		key string
		sha string
	}
	seen := make(map[pairKey]bool, len(entries))
	out := make([]SourceFileEntry, 0, len(entries))
	for _, e := range entries {
		pk := pairKey{key: e.Key, sha: e.SHA256}
		if !seen[pk] {
			seen[pk] = true
			out = append(out, e)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Key != out[j].Key {
			return out[i].Key < out[j].Key
		}
		return out[i].SHA256 < out[j].SHA256
	})
	return out
}

// Corpus holds a parsed, import-resolved, and DAG-sorted Scala `.lam`/`.lay` program.
type Corpus struct {
	Dialect     SyntaxDialect
	Package     string // dotted Scala package name (e.g. "stdlib.complex", "hydro.kochin")
	Module      string
	IsLay       bool
	Imports     []ImportDecl
	Shapes      []ShapeDecl
	Consts      []ConstDecl
	Methods     []MethodDecl
	Kernels     []KernelDecl
	AliasMap    map[string]string // root file's qualifier -> canonical `<ModuleName>`
	SourceFiles []SourceFileEntry // sorted transitive `.lam`/`.lay` source closure for G1 provenance (§8.1)

	// Concrete Scala `@grad` specifications (ordered bottom-up along the call DAG).
	ScalaGradSpecs      []ScalaGradSpec
	ScalaSynthesizedAux []MethodDecl // internal `__`-prefixed helper adjoints recorded for `@synthesized` dumps

	// Static performance lint sites recorded during `.lam`->`.lay` float literal specialization.
	SubULPF32TolSites []SubULPTolSite

	// Full unpruned declaration snapshots populated by LoadCorpusFileForGrad so collision checks see all sibling declarations.
	AllRawShapes  []ShapeDecl
	AllRawMethods []MethodDecl
	AllRawKernels []KernelDecl
}

func (c *Corpus) Clone() *Corpus {
	out := &Corpus{
		Dialect:             c.Dialect,
		Package:             c.Package,
		Module:              c.Module,
		IsLay:               c.IsLay,
		Imports:             append([]ImportDecl(nil), c.Imports...),
		SourceFiles:         append([]SourceFileEntry(nil), c.SourceFiles...),
		SubULPF32TolSites:   append([]SubULPTolSite(nil), c.SubULPF32TolSites...),
		Shapes:              make([]ShapeDecl, len(c.Shapes)),
		Consts:              make([]ConstDecl, len(c.Consts)),
		Methods:             make([]MethodDecl, len(c.Methods)),
		Kernels:             make([]KernelDecl, len(c.Kernels)),
		AliasMap:            make(map[string]string, len(c.AliasMap)),
		ScalaGradSpecs:      make([]ScalaGradSpec, len(c.ScalaGradSpecs)),
		ScalaSynthesizedAux: make([]MethodDecl, len(c.ScalaSynthesizedAux)),
		AllRawShapes:        make([]ShapeDecl, len(c.AllRawShapes)),
		AllRawMethods:       make([]MethodDecl, len(c.AllRawMethods)),
		AllRawKernels:       make([]KernelDecl, len(c.AllRawKernels)),
	}
	for k, v := range c.AliasMap {
		out.AliasMap[k] = v
	}
	for i := range c.ScalaGradSpecs {
		out.ScalaGradSpecs[i] = c.ScalaGradSpecs[i].Clone()
	}
	for i := range c.ScalaSynthesizedAux {
		out.ScalaSynthesizedAux[i] = c.ScalaSynthesizedAux[i].Clone()
	}
	for i := range c.Shapes {
		out.Shapes[i] = c.Shapes[i].Clone()
	}
	for i := range c.Consts {
		out.Consts[i] = c.Consts[i].Clone()
	}
	for i := range c.Methods {
		out.Methods[i] = c.Methods[i].Clone()
	}
	for i := range c.Kernels {
		out.Kernels[i] = c.Kernels[i].Clone()
	}
	for i := range c.AllRawShapes {
		out.AllRawShapes[i] = c.AllRawShapes[i].Clone()
	}
	for i := range c.AllRawMethods {
		out.AllRawMethods[i] = c.AllRawMethods[i].Clone()
	}
	for i := range c.AllRawKernels {
		out.AllRawKernels[i] = c.AllRawKernels[i].Clone()
	}
	return out
}

// TransitiveSourceSHA256 computes the deterministic SHA-256 digest over the entire transitive `.lam`/`.lay`
// source closure of `c` (`docs/language.md` §8.1, gate G1).
func (c *Corpus) TransitiveSourceSHA256() string {
	if c == nil {
		return ComputeSourceSHA256Hex("")
	}
	norm := NormalizeSourceFiles(c.SourceFiles)
	if len(norm) > 0 {
		h := sha256.New()
		for _, e := range norm {
			h.Write([]byte(e.Key))
			h.Write([]byte{0})
			h.Write([]byte(e.SHA256))
			h.Write([]byte{'\n'})
		}
		return hex.EncodeToString(h.Sum(nil))
	}
	// Fallback for synthetic AST-constructed unit-test corpora without raw source text:
	var sb strings.Builder
	sb.WriteString("pkg:" + c.Package + "\n")
	for _, s := range c.Shapes {
		sb.WriteString(FormatShapeDecl(s) + "\n")
	}
	for _, cd := range c.Consts {
		sb.WriteString(FormatConstDecl(cd) + "\n")
	}
	for _, m := range c.Methods {
		sb.WriteString(FormatMethodDecl(m) + "\n")
	}
	for _, k := range c.Kernels {
		sb.WriteString(FormatKernelDecl(k) + "\n")
	}
	return ComputeSourceSHA256Hex(sb.String())
}

func (c *Corpus) ShapeMap() map[string]ShapeDecl {
	m := make(map[string]ShapeDecl, len(c.Shapes))
	for _, s := range c.Shapes {
		m[s.Name] = s
	}
	return m
}

func (c *Corpus) ConstMap() map[string]ConstDecl {
	m := make(map[string]ConstDecl, len(c.Consts))
	for _, k := range c.Consts {
		m[k.Name] = k
	}
	return m
}

func (c *Corpus) KernelMap() map[string]KernelDecl {
	m := make(map[string]KernelDecl, len(c.Kernels))
	for _, k := range c.Kernels {
		m[k.Selector] = k
	}
	return m
}

func (c *Corpus) InstanceMethodMap() map[string]MethodDecl {
	m := make(map[string]MethodDecl)
	for _, md := range c.Methods {
		if md.IsInstance {
			m[md.Receiver+">>"+md.Selector] = md
		}
	}
	return m
}

func (c *Corpus) ModuleMethodMap() map[string]MethodDecl {
	m := make(map[string]MethodDecl)
	for _, md := range c.Methods {
		if !md.IsInstance {
			m[md.Module+"."+md.Selector] = md
		}
	}
	return m
}

// LookupInstanceMethodInMap searches the §3.1 trait chain for `(concreteType, selector)`
// using a prebuilt InstanceMethodMap (O(1), zero allocations):
//   - Float -> Number -> Value
//   - Int -> Number -> Value
//   - Bool / ZeroCot / Tuple / Array / Buffer / <Shape> -> Value
func LookupInstanceMethodInMap(im map[string]MethodDecl, concreteType, selector string) (MethodDecl, bool) {
	if md, ok := im[concreteType+">>"+selector]; ok {
		return md, true
	}
	if concreteType == "Float" || concreteType == "Int" {
		if md, ok := im["Number>>"+selector]; ok {
			return md, true
		}
	}
	if concreteType != "Value" {
		if md, ok := im["Value>>"+selector]; ok {
			return md, true
		}
	}
	return MethodDecl{}, false
}

// LookupInstanceMethod searches the §3.1 trait chain for `(concreteType, selector)`:
//   - Float -> Number -> Value
//   - Int -> Number -> Value
//   - Bool / ZeroCot / Tuple / Array / Buffer / <Shape> -> Value
func (c *Corpus) LookupInstanceMethod(concreteType, selector string) (MethodDecl, bool) {
	var exactMD, numMD, valMD MethodDecl
	hasExact, hasNum, hasVal := false, false, false
	checkNum := concreteType == "Float" || concreteType == "Int"
	checkVal := concreteType != "Value"
	for _, md := range c.Methods {
		if !md.IsInstance || md.Selector != selector {
			continue
		}
		if md.Receiver == concreteType {
			exactMD, hasExact = md, true
		} else if checkNum && md.Receiver == "Number" {
			numMD, hasNum = md, true
		} else if checkVal && md.Receiver == "Value" {
			valMD, hasVal = md, true
		}
	}
	if hasExact {
		return exactMD, true
	}
	if hasNum {
		return numMD, true
	}
	if hasVal {
		return valMD, true
	}
	return MethodDecl{}, false
}

// exprPrecTier returns the §2.2 precedence tier (1 = primary .. 7 = keyword).
func exprPrecTier(e Expr) int {
	if e.Kind != ExprSend {
		return 1
	}
	if e.IsBinary {
		if t, ok := Fixed13BinaryOps[e.Selector]; ok {
			return t
		}
		return 4
	}
	if len(e.Args) == 0 {
		return 2
	}
	return 7
}

func FormatFloatLit(f float64) string {
	s := strconv.FormatFloat(f, 'g', -1, 64)
	if !strings.ContainsAny(s, ".eE") {
		s += ".0"
	}
	return s
}

// FormatExpr formats an Expr with minimal precedence-preserving parentheses.
func FormatExpr(e Expr) string {
	switch e.Kind {
	case ExprInt:
		return strconv.FormatInt(e.IntVal, 10)
	case ExprFloat:
		return FormatFloatLit(e.FloatVal)
	case ExprBool:
		if e.BoolVal {
			return "true"
		}
		return "false"
	case ExprZeroCot:
		return "ZeroCot"
	case ExprSymbol:
		return "#" + e.Sym
	case ExprSelf:
		return "self"
	case ExprIdent:
		return e.Sym
	case ExprTuple:
		parts := make([]string, len(e.Tuple))
		for i, el := range e.Tuple {
			parts[i] = FormatExpr(el)
		}
		return "{ " + strings.Join(parts, ". ") + " }"
	case ExprBlock:
		var sb strings.Builder
		sb.WriteString("[ ")
		if len(e.BlockPars) > 0 {
			for _, p := range e.BlockPars {
				sb.WriteByte(':')
				sb.WriteString(p)
				sb.WriteByte(' ')
			}
			sb.WriteString("| ")
		}
		if e.BlockBody != nil {
			sb.WriteString(FormatBodyInline(*e.BlockBody))
		}
		sb.WriteString(" ]")
		return sb.String()
	case ExprSend:
		if (e.Selector == "" && e.Op != OpNone) || e.Op == OpCopy || e.Receiver == nil {
			return formatScalaPrimExpr(e)
		}
		tier := exprPrecTier(e)
		recvStr := FormatExpr(*e.Receiver)
		recvTier := exprPrecTier(*e.Receiver)
		if e.IsBinary {
			if tier == 5 {
				// Non-associative comparisons
				if recvTier >= 5 {
					recvStr = "(" + recvStr + ")"
				}
			} else if recvTier > tier {
				recvStr = "(" + recvStr + ")"
			}
			argStr := FormatExpr(e.Args[0])
			argTier := exprPrecTier(e.Args[0])
			if argTier >= tier {
				argStr = "(" + argStr + ")"
			}
			return recvStr + " " + e.Selector + " " + argStr
		}
		if len(e.Args) == 0 {
			if e.SendKind == SendModuleMethod {
				return e.TargetModule + "." + e.Selector + "()"
			}
			if recvTier > 2 {
				recvStr = "(" + recvStr + ")"
			}
			return recvStr + " " + e.Selector
		}
		if len(e.Keywords) == 0 {
			argParts := make([]string, len(e.Args))
			for i, a := range e.Args {
				argParts[i] = FormatExpr(a)
			}
			if e.SendKind == SendShapeCtor && e.TargetShape != "" {
				return e.TargetShape + "(" + strings.Join(argParts, ", ") + ")"
			}
			if e.SendKind == SendModuleMethod && e.TargetModule != "" {
				return e.TargetModule + "." + e.Selector + "(" + strings.Join(argParts, ", ") + ")"
			}
			if recvTier > 2 {
				recvStr = "(" + recvStr + ")"
			}
			return recvStr + "." + e.Selector + "(" + strings.Join(argParts, ", ") + ")"
		}
		// Keyword send (tier 7)
		if recvTier >= 7 {
			recvStr = "(" + recvStr + ")"
		}
		var sb strings.Builder
		sb.WriteString(recvStr)
		for i, kw := range e.Keywords {
			sb.WriteByte(' ')
			sb.WriteString(kw)
			sb.WriteByte(' ')
			argStr := FormatExpr(e.Args[i])
			if exprPrecTier(e.Args[i]) >= 7 {
				argStr = "(" + argStr + ")"
			}
			sb.WriteString(argStr)
		}
		return sb.String()
	}
	return "?"
}

func formatScalaPrimExpr(e Expr) string {
	if e.Op == OpArrLit {
		parts := make([]string, len(e.Args))
		for i, a := range e.Args {
			parts[i] = FormatExpr(a)
		}
		return "Arr(" + strings.Join(parts, ", ") + ")"
	}
	if e.Op == OpSelectPrec && len(e.Args) == 2 {
		return fmt.Sprintf("selectPrec(%s, %s)", FormatExpr(e.Args[0]), FormatExpr(e.Args[1]))
	}
	recvStr := ""
	if e.Receiver != nil {
		recvStr = FormatExpr(*e.Receiver)
	}
	if e.Op == OpTupleProj {
		return fmt.Sprintf("(%s)._%d", recvStr, e.TupleIdx)
	}
	if e.Op == OpCopy {
		parts := make([]string, len(e.Args))
		for i, a := range e.Args {
			kw := "?"
			if i < len(e.Keywords) {
				kw = e.Keywords[i]
			}
			parts[i] = kw + " = " + FormatExpr(a)
		}
		return fmt.Sprintf("(%s).copy(%s)", recvStr, strings.Join(parts, ", "))
	}
	switch e.Op {
	case OpNeg:
		return fmt.Sprintf("-(%s)", recvStr)
	case OpNot:
		return fmt.Sprintf("!(%s)", recvStr)
	case OpAdd, OpSub, OpMul, OpDiv, OpMod, OpEq, OpNe, OpLt, OpGt, OpLe, OpGe, OpAnd, OpOr:
		if len(e.Args) == 1 {
			return fmt.Sprintf("(%s %s %s)", recvStr, e.Op.Format(DialectScala), FormatExpr(e.Args[0]))
		}
	case OpIota:
		return fmt.Sprintf("(0 until %s)", recvStr)
	case OpSelect:
		if len(e.Args) == 2 {
			return fmt.Sprintf("select(%s, %s, %s)", recvStr, FormatExpr(e.Args[0]), FormatExpr(e.Args[1]))
		}
	case OpIf:
		if len(e.Args) == 2 {
			return fmt.Sprintf("if (%s) %s else %s", recvStr, FormatExpr(e.Args[0]), FormatExpr(e.Args[1]))
		}
	case OpAt:
		parts := make([]string, len(e.Args))
		for i, a := range e.Args {
			parts[i] = FormatExpr(a)
		}
		return fmt.Sprintf("(%s)(%s)", recvStr, strings.Join(parts, ", "))
	case OpViewZip:
		parts := make([]string, 1+len(e.Args))
		parts[0] = recvStr
		for i, a := range e.Args {
			parts[1+i] = FormatExpr(a)
		}
		return fmt.Sprintf("View.zip(%s)", strings.Join(parts, ", "))
	case OpViewMap:
		if len(e.Args) >= 2 {
			parts := make([]string, len(e.Args))
			parts[0] = recvStr
			for i := 0; i < len(e.Args)-1; i++ {
				parts[1+i] = FormatExpr(e.Args[i])
			}
			return fmt.Sprintf("View.map(%s) %s", strings.Join(parts, ", "), FormatExpr(e.Args[len(e.Args)-1]))
		}
	case OpToBufs:
		if len(e.Args) == 0 {
			return fmt.Sprintf("(%s).toBufs", recvStr)
		}
		parts := make([]string, 1+len(e.Args))
		parts[0] = recvStr
		for i, a := range e.Args {
			parts[1+i] = FormatExpr(a)
		}
		return fmt.Sprintf("View.toBufs(%s)", strings.Join(parts, ", "))
	}
	if len(e.Args) == 0 {
		return fmt.Sprintf("(%s).%s", recvStr, e.Op.FormatWithArity(DialectScala, 0))
	}
	parts := make([]string, len(e.Args))
	for i, a := range e.Args {
		parts[i] = FormatExpr(a)
	}
	return fmt.Sprintf("(%s).%s(%s)", recvStr, e.Op.Format(DialectScala), strings.Join(parts, ", "))
}

// FormatBodyInline formats a Body on a single line (used for compact blocks and stats summaries).
func FormatBodyInline(b Body) string {
	var parts []string
	if len(b.Temps) > 0 {
		parts = append(parts, "| "+strings.Join(b.Temps, " ")+" |")
	}
	for _, a := range b.Assigns {
		parts = append(parts, formatAssign(a)+".")
	}
	parts = append(parts, FormatExpr(b.Result))
	return strings.Join(parts, " ")
}

// FormatBodyIndented formats a multi-statement Body with clean 4-space indentation.
func FormatBodyIndented(b Body, indent string) string {
	if len(b.Temps) == 0 && len(b.Assigns) == 0 {
		return indent + FormatExpr(b.Result)
	}
	var lines []string
	if len(b.Temps) > 0 {
		lines = append(lines, indent+"| "+strings.Join(b.Temps, " ")+" |")
	}
	for _, a := range b.Assigns {
		lines = append(lines, indent+formatAssign(a)+".")
	}
	lines = append(lines, indent+FormatExpr(b.Result))
	return strings.Join(lines, "\n")
}

func formatAssign(a AssignStmt) string {
	if len(a.TuplePat) > 0 {
		return "{ " + strings.Join(a.TuplePat, ". ") + " } := " + FormatExpr(a.Value)
	}
	return a.Var + " := " + FormatExpr(a.Value)
}

func FormatShapeDecl(s ShapeDecl) string {
	var sb strings.Builder
	sb.WriteString("shape ")
	sb.WriteString(s.Name)
	if len(s.DimParams) > 0 {
		sb.WriteByte('[')
		sb.WriteString(strings.Join(s.DimParams, ", "))
		sb.WriteByte(']')
	}
	sb.WriteString(" {\n")
	for i, sl := range s.Slots {
		sb.WriteString("    ")
		sb.WriteString(FormatTypeExpr(sl.Type))
		sb.WriteByte(' ')
		sb.WriteString(sl.Name)
		if i+1 < len(s.Slots) {
			sb.WriteByte('.')
		}
		sb.WriteByte('\n')
	}
	sb.WriteString("}")
	return sb.String()
}

func FormatConstDecl(c ConstDecl) string {
	return fmt.Sprintf("%s := %s.", c.Name, FormatExpr(c.Value))
}

func FormatMethodDecl(m MethodDecl) string {
	var sb strings.Builder
	if m.IsInstance {
		sb.WriteString(m.Receiver)
		sb.WriteString(" >> ")
	}
	if m.IsBinary {
		sb.WriteString(m.Selector)
		sb.WriteByte(' ')
		sb.WriteString(m.Params[0])
	} else if len(m.Keywords) == 0 {
		sb.WriteString(m.Selector)
	} else {
		for i, kw := range m.Keywords {
			if i > 0 {
				sb.WriteByte(' ')
			}
			sb.WriteString(kw)
			sb.WriteByte(' ')
			sb.WriteString(m.Params[i])
		}
	}
	sb.WriteString(" [\n")
	sb.WriteString(FormatBodyIndented(m.Body, "    "))
	sb.WriteString("\n]")
	return sb.String()
}

func FormatKernelDecl(k KernelDecl) string {
	var sb strings.Builder
	sb.WriteString("kernel ")
	if len(k.Keywords) == 0 {
		sb.WriteString(k.Selector)
	} else {
		for i, kw := range k.Keywords {
			if i > 0 {
				sb.WriteByte(' ')
			}
			sb.WriteString(kw)
			sb.WriteByte(' ')
			sb.WriteString(FormatTypeExpr(k.Params[i].Type))
			sb.WriteByte(' ')
			sb.WriteString(k.Params[i].Name)
		}
	}
	sb.WriteString(" -> ")
	sb.WriteString(FormatTypeExpr(k.ReturnType))
	sb.WriteString(" [\n")
	sb.WriteString(FormatBodyIndented(k.Body, "    "))
	sb.WriteString("\n]")
	return sb.String()
}

// FormatCorpus formats a single-module Corpus back into canonical Value Smalltalk source.
func FormatCorpus(c *Corpus) string {
	var blocks []string
	if c.Module != "" && c.Module != "Main" {
		blocks = append(blocks, "module "+c.Module)
	}
	for _, imp := range c.Imports {
		line := fmt.Sprintf("import '%s'", imp.Path)
		if imp.Alias != "" {
			line += " as " + imp.Alias
		}
		blocks = append(blocks, line)
	}
	for _, s := range c.Shapes {
		if s.ImportedFrom == "" {
			blocks = append(blocks, FormatShapeDecl(s))
		}
	}
	for _, cd := range c.Consts {
		if cd.ImportedFrom == "" {
			blocks = append(blocks, FormatConstDecl(cd))
		}
	}
	for _, m := range c.Methods {
		if m.ImportedFrom == "" {
			blocks = append(blocks, FormatMethodDecl(m))
		}
	}
	for _, k := range c.Kernels {
		blocks = append(blocks, FormatKernelDecl(k))
	}
	if len(blocks) == 0 {
		return ""
	}
	return strings.Join(blocks, "\n\n") + "\n"
}
