package ast

import (
	"fmt"
	"strings"
)

// SyntaxDialect selects surface formatting for compiler diagnostics and AST builders.
type SyntaxDialect int

const (
	DialectSmalltalk SyntaxDialect = iota
	DialectScala
)

// PrimOp identifies a built-in `.lam` or `.lay` primitive operation in the shared AST/IR,
// decoupling evaluation, partial evaluation, AD, and codegen from surface syntax strings.
type PrimOp int

const (
	OpNone PrimOp = iota

	// Block / lambda closure application (`value`, `value:`, `value:value:` / `f(...)`)
	OpApplyQuot

	// Precision conversions & structural projections
	OpToF32
	OpToF64
	OpAsTuple
	OpTupleProj // 1-based tuple projection (`._1`, `._2`, ...) stored in Expr.TupleIdx
	OpCopy      // `.copy(f1 = v1, ...)` on a `case class` (`Keywords = fieldNames`, `Args = newVals`)

	// Scalar arithmetic & transcendentals
	OpAdd
	OpSub
	OpMul
	OpDiv
	OpMod
	OpNeg
	OpSin
	OpCos
	OpExp
	OpSqrt

	// Comparisons & boolean logic
	OpEq
	OpNe
	OpLt
	OpGt
	OpLe
	OpGe
	OpNot
	OpAnd
	OpOr

	// Conditionals (`Receiver = cond`, `Args = [onTrue, onFalse]`)
	OpSelect
	OpIf

	// Array / View / Buffer construction, queries, indexing, and views
	OpIota        // `n iota` / `0 until n` (`Receiver = n`)
	OpArrLit      // `Arr(e0, e1, ...)` (`Receiver = nil`, `Args = elems`)
	OpSize        // `length` / `size`
	OpRows        // `mat.rows`
	OpCols        // `mat.cols`
	OpAt          // `a at: i` / `a(i)` / `mat(i, j)`
	OpRotate      // `a rotate: k` / `a.rotate(k)`
	OpSlice       // `a sliceFrom: s dropLast: d` / `a.slice(s, d)`
	OpShift3D     // `.lam` 2-arg periodic `a shift3d: dims by: delta`
	OpShift3DHalo // `.lay` 3-arg `u shift3d: dims by: delta halo: mode` / `u.shift3d(dims, delta, mode)`
	OpView        // `buf.view`
	OpToBuf       // `v.toBuf`
	OpUnzipToBuf  // `v.unzipToBuf`
	OpZip         // `a.zip(b)`

	// Higher-order combinators, implicit equation AD, & `.lay` stage solvers
	OpMap        // `collect:` / `map`
	OpWithMap    // `with:collect:`
	OpTabulate2D // `with:collect2d:` / `tabulate2d`
	OpFoldLeft   // `inject:into:` / `foldLeft`
	OpFold       // `.lay` associative `fold`
	OpSum        // `.lay` `sum`
	OpScan       // `scan:into:` / `scan`
	OpReduce2D   // `reduce2dWith:init:into:` / `reduce2d`
	OpScatterAdd // `scatterAddFrom:using:` / `scatterAdd`
	OpSolves     // `.lam` `x.solves(resTol) { s => ... }`
	OpLuSolve    // `aMat luSolve: rhs` / `Solver.luSolve(aMat, rhs)`
	OpPcg        // `rhs pcgFrom:...` / `Solver.pcg(rhs, ...)`
	OpBicgstab   // `rhs bicgstabFrom:...` / `Solver.bicgstab(rhs, ...)`
	OpConverge   // `x0 convergeTol:...` / `Solver.converge(x0, ...)`
	OpEvolve     // `s0 evolveSteps:...` / `Solver.evolve(s0, ...)`
)

// PrimOpFromSmalltalkSelector maps a built-in Value Smalltalk selector to its canonical PrimOp.
// User-defined library selectors (such as `zip:` in `prelude.lam`) return OpNone.
func PrimOpFromSmalltalkSelector(sel string) PrimOp {
	switch sel {
	case "value", "value:", "value:value:":
		return OpApplyQuot
	case "f32":
		return OpToF32
	case "f64":
		return OpToF64
	case "asTuple":
		return OpAsTuple
	case "+":
		return OpAdd
	case "-":
		return OpSub
	case "*":
		return OpMul
	case "/":
		return OpDiv
	case "%":
		return OpMod
	case "negated":
		return OpNeg
	case "sin":
		return OpSin
	case "cos":
		return OpCos
	case "exp":
		return OpExp
	case "sqrt":
		return OpSqrt
	case "=":
		return OpEq
	case "~=":
		return OpNe
	case "<":
		return OpLt
	case ">":
		return OpGt
	case "<=":
		return OpLe
	case ">=":
		return OpGe
	case "not":
		return OpNot
	case "&":
		return OpAnd
	case "|":
		return OpOr
	case "select:else:":
		return OpSelect
	case "ifTrue:ifFalse:":
		return OpIf
	case "iota":
		return OpIota
	case "length":
		return OpSize
	case "at:":
		return OpAt
	case "rotate:":
		return OpRotate
	case "sliceFrom:dropLast:":
		return OpSlice
	case "shift3d:by:":
		return OpShift3D
	case "shift3d:by:halo:":
		return OpShift3DHalo
	case "collect:":
		return OpMap
	case "with:collect:":
		return OpWithMap
	case "with:collect2d:":
		return OpTabulate2D
	case "inject:into:":
		return OpFoldLeft
	case "scan:into:":
		return OpScan
	case "reduce2dWith:init:into:":
		return OpReduce2D
	case "scatterAddFrom:using:":
		return OpScatterAdd
	case "luSolve:":
		return OpLuSolve
	case "pcgFrom:tol:maxIters:operator:precond:":
		return OpPcg
	case "bicgstabFrom:tol:maxIters:operator:precond:":
		return OpBicgstab
	case "convergeTol:maxIters:step:":
		return OpConverge
	case "evolveSteps:checkpoints:step:":
		return OpEvolve
	}
	return OpNone
}

// IsLayOnly reports whether `op` is a `.lay`-only buffer/view/solver stage primitive.
func (op PrimOp) IsLayOnly() bool {
	switch op {
	case OpShift3DHalo,
		OpRows,
		OpCols,
		OpView,
		OpToBuf,
		OpUnzipToBuf,
		OpTabulate2D,
		OpFold,
		OpSum,
		OpReduce2D,
		OpScatterAdd,
		OpLuSolve,
		OpPcg,
		OpBicgstab,
		OpConverge,
		OpEvolve:
		return true
	}
	return false
}

// CComparisonSymbol returns the C99/Metal operator token (`==`, `!=`, `<`, `>`, `<=`, `>=`) for a comparison PrimOp.
func (op PrimOp) CComparisonSymbol() (string, bool) {
	switch op {
	case OpEq:
		return "==", true
	case OpNe:
		return "!=", true
	case OpLt:
		return "<", true
	case OpGt:
		return ">", true
	case OpLe:
		return "<=", true
	case OpGe:
		return ">=", true
	}
	return "", false
}

// CArithmeticSymbol returns the C99/Metal binary operator token (`+`, `-`, `*`, `/`) for an arithmetic PrimOp.
func (op PrimOp) CArithmeticSymbol() (string, bool) {
	switch op {
	case OpAdd:
		return "+", true
	case OpSub:
		return "-", true
	case OpMul:
		return "*", true
	case OpDiv:
		return "/", true
	}
	return "", false
}

// SmalltalkSelector returns the Value Smalltalk selector metadata `(selector, isBinary, keywords)` for `op`.
func (op PrimOp) SmalltalkSelector(arity int) (string, bool, []string) {
	switch op {
	case OpApplyQuot:
		if arity <= 0 {
			return "value", false, nil
		}
		kws := make([]string, arity)
		for i := range kws {
			kws[i] = "value:"
		}
		return strings.Join(kws, ""), false, kws
	case OpToF32:
		return "f32", false, nil
	case OpToF64:
		return "f64", false, nil
	case OpAsTuple:
		return "asTuple", false, nil
	case OpAdd:
		return "+", true, nil
	case OpSub:
		return "-", true, nil
	case OpMul:
		return "*", true, nil
	case OpDiv:
		return "/", true, nil
	case OpMod:
		return "%", true, nil
	case OpNeg:
		return "negated", false, nil
	case OpSin:
		return "sin", false, nil
	case OpCos:
		return "cos", false, nil
	case OpExp:
		return "exp", false, nil
	case OpSqrt:
		return "sqrt", false, nil
	case OpEq:
		return "=", true, nil
	case OpNe:
		return "~=", true, nil
	case OpLt:
		return "<", true, nil
	case OpGt:
		return ">", true, nil
	case OpLe:
		return "<=", true, nil
	case OpGe:
		return ">=", true, nil
	case OpNot:
		return "not", false, nil
	case OpAnd:
		return "&", true, nil
	case OpOr:
		return "|", true, nil
	case OpSelect:
		return "select:else:", false, []string{"select:", "else:"}
	case OpIf:
		return "ifTrue:ifFalse:", false, []string{"ifTrue:", "ifFalse:"}
	case OpIota:
		return "iota", false, nil
	case OpSize:
		return "length", false, nil
	case OpAt:
		return "at:", false, []string{"at:"}
	case OpRotate:
		return "rotate:", false, []string{"rotate:"}
	case OpSlice:
		return "sliceFrom:dropLast:", false, []string{"sliceFrom:", "dropLast:"}
	case OpShift3D:
		return "shift3d:by:", false, []string{"shift3d:", "by:"}
	case OpShift3DHalo:
		return "shift3d:by:halo:", false, []string{"shift3d:", "by:", "halo:"}
	case OpMap:
		return "collect:", false, []string{"collect:"}
	case OpWithMap:
		return "with:collect:", false, []string{"with:", "collect:"}
	case OpTabulate2D:
		return "with:collect2d:", false, []string{"with:", "collect2d:"}
	case OpFoldLeft, OpFold:
		return "inject:into:", false, []string{"inject:", "into:"}
	case OpScan:
		return "scan:into:", false, []string{"scan:", "into:"}
	case OpReduce2D:
		return "reduce2dWith:init:into:", false, []string{"reduce2dWith:", "init:", "into:"}
	case OpScatterAdd:
		return "scatterAddFrom:using:", false, []string{"scatterAddFrom:", "using:"}
	case OpLuSolve:
		return "luSolve:", false, []string{"luSolve:"}
	case OpPcg:
		return "pcgFrom:tol:maxIters:operator:precond:", false, []string{"pcgFrom:", "tol:", "maxIters:", "operator:", "precond:"}
	case OpBicgstab:
		return "bicgstabFrom:tol:maxIters:operator:precond:", false, []string{"bicgstabFrom:", "tol:", "maxIters:", "operator:", "precond:"}
	case OpConverge:
		return "convergeTol:maxIters:step:", false, []string{"convergeTol:", "maxIters:", "step:"}
	case OpEvolve:
		return "evolveSteps:checkpoints:step:", false, []string{"evolveSteps:", "checkpoints:", "step:"}
	}
	return "", false, nil
}

// Format renders `op` in the requested surface dialect for compiler diagnostics.
func (op PrimOp) Format(dialect SyntaxDialect) string {
	return op.FormatWithArity(dialect, 1)
}

// FormatWithArity renders `op` with call arity context (distinguishing `value` vs `value:` vs `value:value:` in Smalltalk).
func (op PrimOp) FormatWithArity(dialect SyntaxDialect, arity int) string {
	if dialect == DialectSmalltalk {
		if sel, _, _ := op.SmalltalkSelector(arity); sel != "" {
			return sel
		}
	}
	switch op {
	case OpApplyQuot:
		return "apply"
	case OpToF32:
		return "toF32"
	case OpToF64:
		return "toF64"
	case OpAsTuple:
		return "asTuple"
	case OpTupleProj:
		return "._"
	case OpCopy:
		return "copy"
	case OpAdd:
		return "+"
	case OpSub:
		return "-"
	case OpMul:
		return "*"
	case OpDiv:
		return "/"
	case OpMod:
		return "%"
	case OpNeg:
		return "unary_-"
	case OpSin:
		return "sin"
	case OpCos:
		return "cos"
	case OpExp:
		return "exp"
	case OpSqrt:
		return "sqrt"
	case OpEq:
		return "=="
	case OpNe:
		return "!="
	case OpLt:
		return "<"
	case OpGt:
		return ">"
	case OpLe:
		return "<="
	case OpGe:
		return ">="
	case OpNot:
		return "!"
	case OpAnd:
		return "&&"
	case OpOr:
		return "||"
	case OpSelect:
		return "select"
	case OpIf:
		return "if"
	case OpIota:
		return "until"
	case OpArrLit:
		return "Arr"
	case OpSize:
		return "size"
	case OpRows:
		return "rows"
	case OpCols:
		return "cols"
	case OpAt:
		return "apply"
	case OpRotate:
		return "rotate"
	case OpSlice:
		return "slice"
	case OpShift3D, OpShift3DHalo:
		return "shift3d"
	case OpView:
		return "view"
	case OpToBuf:
		return "toBuf"
	case OpUnzipToBuf:
		return "unzipToBuf"
	case OpZip:
		return "zip"
	case OpMap:
		return "map"
	case OpWithMap:
		return "withMap"
	case OpTabulate2D:
		return "tabulate2d"
	case OpFoldLeft:
		return "foldLeft"
	case OpFold:
		return "fold"
	case OpSum:
		return "sum"
	case OpScan:
		return "scan"
	case OpReduce2D:
		return "reduce2d"
	case OpScatterAdd:
		return "scatterAdd"
	case OpSolves:
		return "solves"
	case OpLuSolve:
		return "Solver.luSolve"
	case OpPcg:
		return "Solver.pcg"
	case OpBicgstab:
		return "Solver.bicgstab"
	case OpConverge:
		return "Solver.converge"
	case OpEvolve:
		return "Solver.evolve"
	}
	return "?"
}

// FormatSendLabel formats an ExprSend's operation or selector name for diagnostics.
func FormatSendLabel(dialect SyntaxDialect, e Expr) string {
	if e.Op == OpTupleProj {
		return fmt.Sprintf("._%d", e.TupleIdx)
	}
	if dialect == DialectSmalltalk && e.Selector != "" {
		return e.Selector
	}
	if e.Op != OpNone {
		return e.Op.FormatWithArity(dialect, len(e.Args))
	}
	return e.Selector
}

// FormatReceiverOp formats `<RecvType> >> <sel>` in Smalltalk or `<RecvType>.<op>` in Scala.
func FormatReceiverOp(dialect SyntaxDialect, recvType string, op PrimOp) string {
	if dialect == DialectScala {
		return fmt.Sprintf("%s.%s", recvType, op.Format(dialect))
	}
	return fmt.Sprintf("%s >> %s", recvType, op.Format(dialect))
}

// FormatScalarShapeArithDiag formats the dialect-aware diagnostic when a scalar receiver (`Float`/`Int`)
// is combined with a non-scalar shape (e.g. `0.5 * v`).
func FormatScalarShapeArithDiag(dialect SyntaxDialect, recvType string, op PrimOp, gotShape string) string {
	if dialect == DialectScala {
		return fmt.Sprintf("%s expects Float or Int, got %s; write scalar scaling with the shape on the left (e.g. 'v * s')",
			FormatReceiverOp(dialect, recvType, op), gotShape)
	}
	return fmt.Sprintf("%s expects Float or Int, got %s; write scalar-shape operations on the shape (e.g. 'v scale: s')",
		FormatReceiverOp(dialect, recvType, op), gotShape)
}

// MakePrimSend constructs a typed primitive `ExprSend` node for `dialect`.
// In DialectSmalltalk it also populates `Selector`, `IsBinary`, and `Keywords` so `FormatExpr`
// round-trips generated AD source code (`lam grad -write`); in DialectScala `Selector` is left empty
// so all downstream passes dispatch strictly through `Expr.Op`.
func MakePrimSend(dialect SyntaxDialect, op PrimOp, recv *Expr, args ...Expr) Expr {
	var recvPtr *Expr
	if recv != nil {
		r := recv.Clone()
		recvPtr = &r
	}
	argsCopy := make([]Expr, len(args))
	for i := range args {
		argsCopy[i] = args[i].Clone()
	}
	out := Expr{
		Kind:     ExprSend,
		Op:       op,
		Receiver: recvPtr,
		Args:     argsCopy,
	}
	if dialect == DialectSmalltalk {
		sel, isBin, kws := op.SmalltalkSelector(len(argsCopy))
		out.Selector = sel
		out.IsBinary = isBin
		out.Keywords = kws
	}
	return out
}

// MakeTupleProj constructs a 1-based tuple projection expression (`recv._1`, `recv._2`, ...).
func MakeTupleProj(recv Expr, idx int) Expr {
	r := recv.Clone()
	return Expr{
		Kind:     ExprSend,
		Op:       OpTupleProj,
		TupleIdx: idx,
		Receiver: &r,
	}
}

// MakeCopySend constructs a `case class` `.copy(f1 = v1, ...)` expression.
func MakeCopySend(recv Expr, fields []string, vals []Expr) Expr {
	r := recv.Clone()
	kws := append([]string(nil), fields...)
	args := make([]Expr, len(vals))
	for i := range vals {
		args[i] = vals[i].Clone()
	}
	return Expr{
		Kind:     ExprSend,
		Op:       OpCopy,
		Receiver: &r,
		Keywords: kws,
		Args:     args,
	}
}

// ScalaMethodName returns the Scala method/operator identifier corresponding to `op` when `op`
// can also resolve to a user-defined `case class` / `extension` method or field read.
func (op PrimOp) ScalaMethodName() string {
	switch op {
	case OpAdd:
		return "+"
	case OpSub:
		return "-"
	case OpMul:
		return "*"
	case OpDiv:
		return "/"
	case OpMod:
		return "%"
	case OpNeg:
		return "unary_-"
	case OpEq:
		return "=="
	case OpNe:
		return "!="
	case OpLt:
		return "<"
	case OpGt:
		return ">"
	case OpLe:
		return "<="
	case OpGe:
		return ">="
	case OpSin:
		return "sin"
	case OpCos:
		return "cos"
	case OpExp:
		return "exp"
	case OpSqrt:
		return "sqrt"
	case OpSize:
		return "size"
	case OpRotate:
		return "rotate"
	case OpSlice:
		return "slice"
	case OpMap:
		return "map"
	case OpZip:
		return "zip"
	case OpFoldLeft:
		return "foldLeft"
	case OpScan:
		return "scan"
	}
	return ""
}

// EffectiveSelector returns `e.Selector` when populated, or `e.Op.ScalaMethodName()` in `DialectScala`
// so overloaded operators (`+`, `unary_-`), methods (`Complex.exp`), and field names (`box.size`) resolve cleanly.
func (e Expr) EffectiveSelector(dialect SyntaxDialect) string {
	if e.Selector != "" {
		return e.Selector
	}
	if dialect == DialectScala && e.Op != OpNone {
		return e.Op.ScalaMethodName()
	}
	return ""
}

// IsScalaOverloadableOperator reports whether `sel` is one of the 12 overloadable Scala operators (§4.3).
func IsScalaOverloadableOperator(sel string) bool {
	switch sel {
	case "+", "-", "*", "/", "%", "==", "!=", "<", "<=", ">", ">=", "unary_-":
		return true
	}
	return false
}

// IsLayOnlyStageMethodName reports whether `name` is one of `.lay`'s buffer/view stage methods.
func IsLayOnlyStageMethodName(name string) bool {
	switch name {
	case "rows", "cols", "view", "toBuf", "unzipToBuf", "tabulate2d", "fold", "sum", "reduce2d", "scatterAdd", "shift3d":
		return true
	}
	return false
}

// IsReservedScalaSlotName reports whether a `case class` field name would collide with a built-in
// structural/precision/AD member primitive (`toF32`, `toF64`, `solves`, `copy`).
func IsReservedScalaSlotName(name string) bool {
	switch name {
	case "toF32", "toF64", "solves", "copy":
		return true
	}
	return false
}

// IsScalaBuiltinMethodOnReceiver reports whether defining `(recv, sel)` in Scala `.lam`/`.lay`
// would shadow a non-overloadable built-in primitive (§4.3).
func IsScalaBuiltinMethodOnReceiver(recv, sel string) bool {
	switch sel {
	case "toF32", "toF64", "solves", "copy":
		return true
	}
	switch recv {
	case "Float":
		switch sel {
		case "+", "-", "*", "/", "unary_-", "sin", "cos", "exp", "sqrt",
			"==", "!=", "<", ">", "<=", ">=":
			return true
		}
	case "Int":
		switch sel {
		case "+", "-", "*", "/", "%", "unary_-", "sin", "cos", "exp", "sqrt",
			"==", "!=", "<", ">", "<=", ">=", "until":
			return true
		}
	case "Number":
		switch sel {
		case "+", "-", "*", "/", "%", "unary_-", "sin", "cos", "exp", "sqrt",
			"==", "!=", "<", ">", "<=", ">=":
			return true
		}
	case "Bool":
		switch sel {
		case "==", "!=", "!", "&&", "||":
			return true
		}
	case "Array":
		switch sel {
		case "==", "!=", "size", "apply", "rotate", "slice", "shift3d",
			"map", "zip", "foldLeft", "scan":
			return true
		}
	case "Buffer":
		switch sel {
		case "size", "rows", "cols", "apply", "view", "toBuf", "unzipToBuf",
			"shift3d", "map", "zip", "tabulate2d", "fold", "sum", "reduce2d", "scatterAdd":
			return true
		}
	}
	return false
}

// MakeArrLit constructs a fixed-size per-thread array literal expression `Arr(e0, e1, ...)`.
func MakeArrLit(elems ...Expr) Expr {
	argsCopy := make([]Expr, len(elems))
	for i := range elems {
		argsCopy[i] = elems[i].Clone()
	}
	return Expr{
		Kind: ExprSend,
		Op:   OpArrLit,
		Args: argsCopy,
	}
}

// EffectiveOp returns `e.Op` when populated, falling back to `PrimOpFromSmalltalkSelector(e.Selector)`
// for hand-constructed legacy Value Smalltalk `ExprSend` nodes.
func (e Expr) EffectiveOp() PrimOp {
	if e.Kind != ExprSend {
		return OpNone
	}
	if e.Op != OpNone {
		return e.Op
	}
	if e.SendKind == SendValue && e.Selector != "" {
		return PrimOpFromSmalltalkSelector(e.Selector)
	}
	return OpNone
}

// DefaultScalaLamPrimitives documents the 35 base `.lam` primitives of Laminate Scala-lite (`docs/language.md` §5.1).
var DefaultScalaLamPrimitives = []PrimitiveInfo{
	// Scalar Arithmetic (6)
	{Name: "+", Category: "arith", Effect: "a + b -> Num", Desc: "Addition (I32 + I32 -> I32, else F32/F64; mixed F32+F64 requires .toF64/.toF32)"},
	{Name: "-", Category: "arith", Effect: "a - b -> Num", Desc: "Subtraction (I32 - I32 -> I32, else F32/F64; mixed F32-F64 requires .toF64/.toF32)"},
	{Name: "*", Category: "arith", Effect: "a * b -> Num", Desc: "Multiplication (I32 * I32 -> I32, else F32/F64; mixed F32*F64 requires .toF64/.toF32)"},
	{Name: "/", Category: "arith", Effect: "a / b -> Num", Desc: "Division (Euclidean I32 / I32, or F32/F64 division)"},
	{Name: "%", Category: "arith", Effect: "a % b -> I32", Desc: "Euclidean integer remainder (I32 % I32)"},
	{Name: "unary_-", Category: "arith", Effect: "-x -> Num", Desc: "Unary arithmetic negation (-x)"},

	// Transcendentals (4)
	{Name: "sin", Category: "math", Effect: "x.sin -> Float", Desc: "Sine in radians (SFU: 4.0 W_dyn in F32, 28.0 in F64)"},
	{Name: "cos", Category: "math", Effect: "x.cos -> Float", Desc: "Cosine in radians (SFU: 4.0 W_dyn in F32, 28.0 in F64)"},
	{Name: "exp", Category: "math", Effect: "x.exp -> Float", Desc: "Natural exponential e^x (SFU: 4.0 W_dyn in F32, 28.0 in F64)"},
	{Name: "sqrt", Category: "math", Effect: "x.sqrt -> Float", Desc: "Square root (SFU: 4.0/28.0 W_dyn, clamps tiny [-1e-6, 0] to 0)"},

	// Precision Casts (2)
	{Name: "toF32", Category: "prec", Effect: "x.toF32 -> Val", Desc: "Scalar & recursive composite precision cast to F32 (0 ops on C99)"},
	{Name: "toF64", Category: "prec", Effect: "x.toF64 -> Val", Desc: "Scalar & recursive composite precision cast to F64 (double on C99, df64 on Metal)"},

	// Comparisons & Logic (9)
	{Name: "==", Category: "cmp", Effect: "a == b -> Bool", Desc: "Structural leafwise equality (scalars, tuples, or value case classes)"},
	{Name: "!=", Category: "cmp", Effect: "a != b -> Bool", Desc: "Structural leafwise inequality (scalars, tuples, or value case classes)"},
	{Name: "<", Category: "cmp", Effect: "a < b -> Bool", Desc: "Scalar less-than"},
	{Name: ">", Category: "cmp", Effect: "a > b -> Bool", Desc: "Scalar greater-than"},
	{Name: "<=", Category: "cmp", Effect: "a <= b -> Bool", Desc: "Scalar less-than-or-equal"},
	{Name: ">=", Category: "cmp", Effect: "a >= b -> Bool", Desc: "Scalar greater-than-or-equal"},
	{Name: "!", Category: "logic", Effect: "!b -> Bool", Desc: "Boolean negation"},
	{Name: "&&", Category: "logic", Effect: "a && b -> Bool", Desc: "Fault-masking boolean AND (select(a, b, false) per-thread)"},
	{Name: "||", Category: "logic", Effect: "a || b -> Bool", Desc: "Fault-masking boolean OR (select(a, true, b) per-thread)"},

	// Conditionals (2)
	{Name: "select", Category: "mux", Effect: "select(c, t, f) -> Val", Desc: "Eager branchless MUX discarding unselected fault taints"},
	{Name: "if", Category: "ctrl", Effect: "if (c) t else f -> Val", Desc: "Structured lazy conditional evaluating only the chosen arm"},

	// Arr Construction & Views (7)
	{Name: "Arr", Category: "view", Effect: "Arr(e0, e1, ...) -> Arr[T, K]", Desc: "Compile-time fixed-size register array literal (K >= 1)"},
	{Name: "until", Category: "view", Effect: "0 until K -> Arr[I32, K]", Desc: "0-based register index range [0 .. K-1] (K integer literal)"},
	{Name: "apply", Category: "view", Effect: "arr(idx) -> T", Desc: "0-based bounds-tainted indexed element read (1.5 W_dyn)"},
	{Name: "size", Category: "view", Effect: "arr.size -> I32", Desc: "Array length as I32"},
	{Name: "rotate", Category: "view", Effect: "arr.rotate(k) -> Arr[T, K]", Desc: "Zero-copy cyclic 1D shift out(i) = arr((i + k) mod K)"},
	{Name: "slice", Category: "view", Effect: "arr.slice(from, dropLast) -> Arr[T, M]", Desc: "Zero-copy subview arr[from : K - dropLast]"},
	{Name: "shift3d", Category: "view", Effect: "arr.shift3d(dims, delta) -> Arr[T, K]", Desc: "Zero-copy cyclic 3D lattice shift over (nx, ny, nz)"},

	// Arr Combinators & Implicit Equation AD (5)
	{Name: "map", Category: "soac", Effect: "arr.map { x => ... } -> Arr[B, K]", Desc: "Per-thread pull-array map across elements"},
	{Name: "zip", Category: "soac", Effect: "a.zip(b) -> Arr[(A, B), K]", Desc: "Per-thread zero-copy pull-array zip"},
	{Name: "foldLeft", Category: "soac", Effect: "arr.foldLeft(init) { (acc, x) => ... } -> Acc", Desc: "Bounded register fold (parallel sum/selection AD or scan replay)"},
	{Name: "scan", Category: "soac", Effect: "arr.scan(init) { (acc, x) => ... } -> Arr[Acc, K]", Desc: "K-element post-step prefix scan [s_1, ..., s_K]"},
	{Name: "solves", Category: "solver", Effect: "x.solves(resTol) { s => ... } -> X", Desc: "O(1)-register Implicit-Function-Theorem AD over 1 <= K <= 4 float unknowns"},
}

// DefaultScalaLayPrimitives documents the `.lay` runtime-buffer stage primitives of Laminate (`docs/language.md` §5.2).
var DefaultScalaLayPrimitives = []PrimitiveInfo{
	{Name: "size", Category: "dim", Effect: "buf.size / view.size -> I32", Desc: "Host/register I32 length witnessing dimension N (0 DRAM)"},
	{Name: "rows", Category: "dim", Effect: "mat.rows -> I32", Desc: "Row count of Buf2D[T, M, N] witnessing M (0 DRAM)"},
	{Name: "cols", Category: "dim", Effect: "mat.cols -> I32", Desc: "Column count of Buf2D[T, M, N] witnessing N (0 DRAM)"},
	{Name: "view", Category: "view", Effect: "buf.view -> View[T, N]", Desc: "Zero-DRAM lazy pull view over Buf[T, N]"},
	{Name: "until", Category: "view", Effect: "0 until N -> View[I32, N]", Desc: "Zero-DRAM lazy index range over witnessed dimension N"},
	{Name: "zip", Category: "view", Effect: "a.zip(b) -> View[(A, B), N]", Desc: "Zero-DRAM lazy zip over matching 1D Buf/View"},
	{Name: "shift3d", Category: "view", Effect: "u.shift3d(dims, delta, Halo.*) -> View[T, N]", Desc: "Zero-copy 3D stencil view with Halo.Periodic or Halo.Zero"},
	{Name: "map", Category: "stage", Effect: "v.map {...}: View | buf.map {...}: Buf", Desc: "Zero-DRAM View transform, or 1 fused N-thread GPU dispatch on Buf"},
	{Name: "toBuf", Category: "stage", Effect: "v.toBuf -> Buf[T, N]", Desc: "1 fused N-thread GPU dispatch materializing View[T, N]"},
	{Name: "unzipToBuf", Category: "stage", Effect: "v.unzipToBuf -> (Buf[T1, N], ...)", Desc: "1 fused N-thread SoA GPU dispatch splitting View[(T1..Tk), N]"},
	{Name: "tabulate2d", Category: "stage", Effect: "rows.tabulate2d(cols) { (r, c) => ... } -> Buf2D[Out, M, N]", Desc: "1 fused M*N 2D GPU dispatch materializing Buf2D"},
	{Name: "fold", Category: "stage", Effect: "xs.fold(zero) { (a, b) => ... } -> Acc", Desc: "Deterministic 2-pass GPU tree reduction over recognized associative forms"},
	{Name: "sum", Category: "stage", Effect: "xs.sum -> Acc", Desc: "Deterministic 2-pass additive GPU tree reduction (sugar for fold(0)(+))"},
	{Name: "reduce2d", Category: "stage", Effect: "rows.reduce2d(cols, zero) { (r, c) => ... } -> Buf[Acc, M]", Desc: "2D tiled/split-K GPU additive contraction across M*P threads (0 M*P spill)"},
	{Name: "if", Category: "ctrl", Effect: "if (cond) branchA else branchB -> R", Desc: "Host-dispatched stage conditional over non-View result"},
}

// DefaultSmalltalkLamPrimitives documents the 36 base `.lam` primitives of Value Smalltalk for CLI help and validation.
var DefaultSmalltalkLamPrimitives = []PrimitiveInfo{
	// Scalar Arithmetic (6)
	{Name: "+", Category: "arith", Effect: "a + b -> Number", Desc: "Addition (i32 + i32 -> i32, else f32/f64; mixed f32+f64 requires cast)"},
	{Name: "-", Category: "arith", Effect: "a - b -> Number", Desc: "Subtraction (i32 - i32 -> i32, else f32/f64; mixed f32-f64 requires cast)"},
	{Name: "*", Category: "arith", Effect: "a * b -> Number", Desc: "Multiplication (i32 * i32 -> i32, else f32/f64; mixed f32*f64 requires cast)"},
	{Name: "/", Category: "arith", Effect: "a / b -> Number", Desc: "Division (Euclidean i32 / i32, or f32/f64 division)"},
	{Name: "%", Category: "arith", Effect: "a % b -> i32", Desc: "Euclidean integer remainder (i32 % i32)"},
	{Name: "negated", Category: "arith", Effect: "x negated -> Number", Desc: "Unary arithmetic negation (-x)"},

	// Transcendentals (4)
	{Name: "sin", Category: "math", Effect: "x sin -> Float", Desc: "Sine in radians (SFU: 4.0 W_dyn in f32, 28.0 in f64)"},
	{Name: "cos", Category: "math", Effect: "x cos -> Float", Desc: "Cosine in radians (SFU: 4.0 W_dyn in f32, 28.0 in f64)"},
	{Name: "exp", Category: "math", Effect: "x exp -> Float", Desc: "Natural exponential e^x (SFU: 4.0 W_dyn in f32, 28.0 in f64)"},
	{Name: "sqrt", Category: "math", Effect: "x sqrt -> Float", Desc: "Square root (SFU: 4.0/28.0 W_dyn, clamps tiny [-1e-6, 0] to 0)"},

	// Precision Casts (2)
	{Name: "f32", Category: "prec", Effect: "x f32 -> Val", Desc: "Shape-/tuple-recursive precision cast to f32 (0 ops on C99)"},
	{Name: "f64", Category: "prec", Effect: "x f64 -> Val", Desc: "Shape-/tuple-recursive precision cast to f64 (double on C99, df64 on Metal)"},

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

// DefaultSmalltalkLayPrimitives documents the `.lay` runtime-buffer stage primitives of Value Smalltalk for CLI help.
var DefaultSmalltalkLayPrimitives = []PrimitiveInfo{
	{Name: "length", Category: "stage", Effect: "buf length -> i32", Desc: "Runtime buffer element count as host i32"},
	{Name: "iota", Category: "view", Effect: "n iota -> i32[N]", Desc: "Zero-DRAM lazy runtime index range [0 .. n-1]"},
	{Name: "shift3d:by:halo:", Category: "view", Effect: "buf shift3d: dims by: delta halo: #periodic|#zero -> A[N]", Desc: "Zero-copy 3D stencil view (adjoint: delta negated)"},
	{Name: "collect:", Category: "stage", Effect: "buf collect: [:a | ...] -> B[N]", Desc: "1 fused N-thread GPU/SIMD dispatch (accepts buffer, iota, shift3d:, or {...} zip-tuple)"},
	{Name: "with:collect:", Category: "stage", Effect: "bufA with: bufB collect: [:a :b | ...] -> C[N]", Desc: "1 fused N-thread zip dispatch"},
	{Name: "inject:into:", Category: "stage", Effect: "buf inject: init into: [:acc :a | ...] -> Acc", Desc: "Verified associative 2-pass SIMD/threadgroup GPU tree reduction"},
	{Name: "reduce2dWith:init:into:", Category: "stage", Effect: "modes reduce2dWith: panels init: z into: [:m :p | ...] -> Acc[M]", Desc: "Additive 2D tiled/split-K GPU tree reduction across M*P threads (0 M*P DRAM spill)"},
	{Name: "ifTrue:ifFalse:", Category: "ctrl", Effect: "cond ifTrue: [...] ifFalse: [...] -> R", Desc: "Host-dispatched structured stage conditional (only dispatches chosen arm)"},
}

// PrimOpCostUnits returns `(computeUnits, plumbingUnits, true)` for a built-in PrimOp (20 units = 1.00).
func PrimOpCostUnits(op PrimOp) (int, int, bool) {
	switch op {
	case OpDiv, OpMod, OpSqrt, OpExp, OpSin, OpCos:
		return 60, 0, true // 3.00
	case OpMap, OpWithMap, OpTabulate2D, OpFoldLeft, OpFold, OpSum, OpScan, OpIf,
		OpReduce2D, OpScatterAdd, OpSolves,
		OpLuSolve, OpPcg, OpBicgstab, OpConverge, OpEvolve:
		return 30, 0, true // 1.50
	case OpAdd, OpSub, OpMul, OpNeg, OpToF32, OpToF64,
		OpEq, OpNe, OpLt, OpGt, OpLe, OpGe, OpNot, OpAnd, OpOr,
		OpSelect,
		OpIota, OpArrLit, OpSize, OpRows, OpCols, OpAt, OpRotate, OpSlice, OpShift3D, OpShift3DHalo,
		OpView, OpToBuf, OpUnzipToBuf, OpZip,
		OpApplyQuot:
		return 20, 0, true // 1.00
	case OpAsTuple, OpTupleProj:
		return 0, 1, true // 0.05 plumbing
	}
	return 0, 0, false
}
