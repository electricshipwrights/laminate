package lam

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// GradOptions configures `lam grad` reverse-mode automatic differentiation.
type GradOptions struct {
	InShapes   []Shape // optional for `kernel` targets; required for polymorphic helper plies
	ActiveMask []bool  // optional 1/0 activity mask matching inputs (nil => all float-bearing inputs active)
	CustomName string  // optional `-name` override
	Split      bool    // `-split`: also synthesize Tape shape + Fwd + Bwd methods/kernels
	KeepPrimal bool    // `-keep-primal`: combined VJP returns `{ primalOut. gradShape }`
}

// GradDeclResult holds the Value Smalltalk declarations synthesized by `DifferentiateTarget`.
type GradDeclResult struct {
	TargetFile    string          // canonical path of the file owning the differentiated target ("" if root)
	AuxShapeDecls []ast.ShapeDecl // synthesized `<ContainerShape>Cot[...]` shapes for mixed float+int `.lay` containers
	Stem          string          // `<Tag>_<selectorWords>_<k>` (or custom `-name` stem)
	OutShape      Shape
	GradShape     Shape
	TapeShape     Shape
	HasTape       bool
	GradShapeDecl ast.ShapeDecl
	TapeShapeDecl *ast.ShapeDecl
	VJPMethod     *ast.MethodDecl
	VJPKernel     *ast.KernelDecl
	FwdMethod     *ast.MethodDecl
	FwdKernel     *ast.KernelDecl
	BwdMethod     *ast.MethodDecl
	BwdKernel     *ast.KernelDecl
}

// FormatDecls formats the synthesized `shape` and VJP (plus Fwd/Bwd when `split` is true) declarations.
func (r *GradDeclResult) FormatDecls(split bool) string {
	var blocks []string
	for _, aux := range r.AuxShapeDecls {
		blocks = append(blocks, ast.FormatShapeDecl(aux))
	}
	if split && r.TapeShapeDecl != nil {
		blocks = append(blocks, ast.FormatShapeDecl(*r.TapeShapeDecl))
	}
	blocks = append(blocks, ast.FormatShapeDecl(r.GradShapeDecl))
	if split {
		if r.FwdMethod != nil {
			blocks = append(blocks, ast.FormatMethodDecl(*r.FwdMethod))
		}
		if r.FwdKernel != nil {
			blocks = append(blocks, ast.FormatKernelDecl(*r.FwdKernel))
		}
		if r.BwdMethod != nil {
			blocks = append(blocks, ast.FormatMethodDecl(*r.BwdMethod))
		}
		if r.BwdKernel != nil {
			blocks = append(blocks, ast.FormatKernelDecl(*r.BwdKernel))
		}
	}
	if r.VJPMethod != nil {
		blocks = append(blocks, ast.FormatMethodDecl(*r.VJPMethod))
	}
	if r.VJPKernel != nil {
		blocks = append(blocks, ast.FormatKernelDecl(*r.VJPKernel))
	}
	return strings.Join(blocks, "\n\n") + "\n"
}

// GradBodyResult holds a differentiated standalone `ast.Body` for unit-test expression probes.
type GradBodyResult struct {
	ParamNames []string // input param names + "dOut"
	OutShape   Shape
	GradShapes []Shape // CotShape for each active input
	VJPBody    ast.Body
}

// =============================================================================
// Cotangent Type `Cot(T)` (§5) & Zero / Addition AST Builders
// =============================================================================

// CotShape computes `Cot(T)` per §5:
//   - types with no float leaves (`i32`, `bool`, `ZeroCot`, `i32[N]`, `{ i32. bool }`) -> `ZeroCot`
//   - `f32` -> `f32`, `f64` -> `f64`
//   - `.lam` value `shape S` with >= 1 float leaf (including `Complex f64` and mixed `PegasusBracket`) -> `S` itself
//   - `Tuple { T1. T2 }` with >= 1 float leaf -> `{ Cot(T1). Cot(T2) }`
//   - `T[Dim]` with `Cot(T) != ZeroCot` -> `Cot(T)[Dim]`
func CotShape(s Shape) Shape {
	if !shapeHasFloat(s) {
		return ScalarShape(KindZeroCot)
	}
	switch s.Kind {
	case KindFloat, KindFloat64:
		return s
	case KindFloatLit:
		return ScalarShape(KindFloat)
	case KindPair:
		children := TupleChildShapes(s)
		cots := make([]Shape, len(children))
		for i, ch := range children {
			cots[i] = CotShape(ch)
		}
		return TupleShape(cots)
	case KindShape:
		// Every `.lam` shape (both value shapes and parameterized container shapes like `Mesh[C]`)
		// with >= 1 float leaf uses `S` itself as `Cot(S)`, zeroing non-float slots via typed zero values.
		return DefaultConcreteShape(s)
	case KindArray:
		elCot := CotShape(*s.Elem)
		if elCot.Kind == KindZeroCot {
			return ScalarShape(KindZeroCot)
		}
		if s.ArrayLen > 0 {
			return ArrayShape(s.ArrayLen, elCot)
		}
		return SymbolicArrayShape(s.DimSym, elCot)
	}
	return ScalarShape(KindZeroCot)
}

type astGen struct {
	dialect  ast.SyntaxDialect
	nextID   *int
	reserved map[string]bool
	temps    []string
	stmts    []ast.AssignStmt
}

func newASTGen(reserved map[string]bool) *astGen {
	id := 0
	return &astGen{
		dialect:  ast.DialectSmalltalk,
		nextID:   &id,
		reserved: reserved,
	}
}

func newASTGenForCorpus(c *ast.Corpus, reserved map[string]bool) *astGen {
	id := 0
	return &astGen{
		dialect:  corpusDialect(c),
		nextID:   &id,
		reserved: reserved,
	}
}

func (g *astGen) subGen() *astGen {
	if g.nextID == nil {
		id := 0
		g.nextID = &id
	}
	return &astGen{
		dialect:  g.dialect,
		nextID:   g.nextID,
		reserved: g.reserved,
	}
}

func collectGradReservedIdents(c *ast.Corpus, extra ...string) map[string]bool {
	res := map[string]bool{"self": true}
	for _, s := range extra {
		if s != "" {
			res[s] = true
		}
	}
	if c != nil {
		for _, sd := range c.Shapes {
			res[sd.Name] = true
		}
		for _, cd := range c.Consts {
			res[cd.Name] = true
		}
	}
	return res
}

func (g *astGen) fresh(prefix string) string {
	if g.nextID == nil {
		id := 0
		g.nextID = &id
	}
	for {
		*g.nextID++
		name := fmt.Sprintf("%s_%d", prefix, *g.nextID)
		if !g.reserved[name] {
			g.temps = append(g.temps, name)
			return name
		}
	}
}

func (g *astGen) freshParam(prefix string) string {
	if g.nextID == nil {
		id := 0
		g.nextID = &id
	}
	for {
		*g.nextID++
		name := fmt.Sprintf("%s_%d", prefix, *g.nextID)
		if !g.reserved[name] {
			return name
		}
	}
}

func (g *astGen) bind(prefix string, val ast.Expr) ast.Expr {
	if val.Kind == ast.ExprIdent || val.Kind == ast.ExprInt || val.Kind == ast.ExprFloat ||
		val.Kind == ast.ExprBool || val.Kind == ast.ExprZeroCot || val.Kind == ast.ExprSelf {
		return val
	}
	v := g.fresh(prefix)
	g.stmts = append(g.stmts, ast.AssignStmt{Var: v, Value: val})
	return astIdent(v)
}

func (g *astGen) bindAlways(prefix string, val ast.Expr) string {
	v := g.fresh(prefix)
	g.stmts = append(g.stmts, ast.AssignStmt{Var: v, Value: val})
	return v
}

func (g *astGen) unpackPair(pairExpr ast.Expr) (ast.Expr, ast.Expr) {
	l := g.fresh("pl")
	r := g.fresh("pr")
	g.stmts = append(g.stmts, ast.AssignStmt{TuplePat: []string{l, r}, Value: pairExpr})
	return astIdent(l), astIdent(r)
}

func (g *astGen) unpackTuple(tupleExpr ast.Expr, count int) []ast.Expr {
	if count <= 0 {
		return nil
	}
	if count == 1 {
		return []ast.Expr{tupleExpr}
	}
	if tupleExpr.Kind == ast.ExprTuple && len(tupleExpr.Tuple) == count {
		out := make([]ast.Expr, count)
		for i, el := range tupleExpr.Tuple {
			out[i] = g.bind("te", el)
		}
		return out
	}
	names := make([]string, count)
	out := make([]ast.Expr, count)
	for i := 0; i < count; i++ {
		n := g.fresh("tp")
		names[i] = n
		out[i] = astIdent(n)
	}
	g.stmts = append(g.stmts, ast.AssignStmt{TuplePat: names, Value: tupleExpr})
	return out
}

func (g *astGen) unpackTupleForShape(tupleExpr ast.Expr, s Shape) []ast.Expr {
	return g.unpackTuple(tupleExpr, len(TupleChildShapes(s)))
}

func (g *astGen) finish(res ast.Expr) ast.Body {
	return ast.Body{
		Temps:   g.temps,
		Assigns: g.stmts,
		Result:  res,
	}
}

func astIdent(name string) ast.Expr { return ast.Expr{Kind: ast.ExprIdent, Sym: name} }
func astInt(v int) ast.Expr         { return ast.Expr{Kind: ast.ExprInt, IntVal: int64(v)} }
func astFloat(v float64) ast.Expr   { return ast.Expr{Kind: ast.ExprFloat, FloatVal: v} }
func astBool(v bool) ast.Expr       { return ast.Expr{Kind: ast.ExprBool, BoolVal: v} }
func astZeroCot() ast.Expr          { return ast.Expr{Kind: ast.ExprZeroCot} }

func astPrimD(dialect ast.SyntaxDialect, op ast.PrimOp, recv ast.Expr, args ...ast.Expr) ast.Expr {
	return ast.MakePrimSend(dialect, op, &recv, args...)
}

func astPrim(op ast.PrimOp, recv ast.Expr, args ...ast.Expr) ast.Expr {
	return ast.MakePrimSend(ast.DialectSmalltalk, op, &recv, args...)
}

func astSlotRead(recv ast.Expr, slot string) ast.Expr {
	r := recv
	return ast.Expr{Kind: ast.ExprSend, Receiver: &r, Selector: slot}
}

func astUserUnary(recv ast.Expr, sel string) ast.Expr {
	r := recv
	return ast.Expr{Kind: ast.ExprSend, Receiver: &r, Selector: sel}
}

func astUserKw(recv ast.Expr, kws []string, args []ast.Expr) ast.Expr {
	r := recv
	return ast.Expr{
		Kind:     ast.ExprSend,
		Receiver: &r,
		Selector: strings.Join(kws, ""),
		Keywords: kws,
		Args:     args,
	}
}

func astShapeCtor(sh Shape, args []ast.Expr) ast.Expr {
	kws := make([]string, len(sh.SlotNames))
	var sb strings.Builder
	for i, sn := range sh.SlotNames {
		kws[i] = sn + ":"
		sb.WriteString(kws[i])
	}
	r := astIdent(sh.ShapeName)
	return ast.Expr{
		Kind:        ast.ExprSend,
		Receiver:    &r,
		Selector:    sb.String(),
		Keywords:    kws,
		Args:        args,
		SendKind:    ast.SendShapeCtor,
		TargetShape: sh.ShapeName,
	}
}

func astTuple2(a, b ast.Expr) ast.Expr {
	return ast.Expr{Kind: ast.ExprTuple, Tuple: []ast.Expr{a, b}}
}

func astMakeTuple(elems []ast.Expr) ast.Expr {
	if len(elems) == 0 {
		return astZeroCot()
	}
	if len(elems) == 1 {
		return elems[0]
	}
	cp := make([]ast.Expr, len(elems))
	copy(cp, elems)
	return ast.Expr{Kind: ast.ExprTuple, Tuple: cp}
}

func astPrependTupleElem(g *astGen, head, tail ast.Expr, arity int) ast.Expr {
	if arity >= 3 {
		if tail.Kind == ast.ExprTuple && len(tail.Tuple) == arity-1 {
			elems := make([]ast.Expr, 0, arity)
			elems = append(elems, head)
			elems = append(elems, tail.Tuple...)
			return ast.Expr{Kind: ast.ExprTuple, Tuple: elems}
		}
		tailParts := g.unpackTuple(tail, arity-1)
		elems := make([]ast.Expr, 0, arity)
		elems = append(elems, head)
		elems = append(elems, tailParts...)
		return ast.Expr{Kind: ast.ExprTuple, Tuple: elems}
	}
	return astTuple2(head, tail)
}

func astPairLeftForShape(g *astGen, expr ast.Expr, srcShape Shape) ast.Expr {
	if srcShape.TupleArity >= 3 {
		parts := g.unpackTuple(expr, srcShape.TupleArity)
		return parts[0]
	}
	l, _ := g.unpackPair(expr)
	return l
}

func astPairRightForShape(g *astGen, expr ast.Expr, srcShape Shape) ast.Expr {
	if srcShape.TupleArity >= 3 {
		parts := g.unpackTuple(expr, srcShape.TupleArity)
		return astMakeTuple(parts[1:])
	}
	_, r := g.unpackPair(expr)
	return r
}

func astBlock(params []string, body ast.Body) ast.Expr {
	b := body
	return ast.Expr{Kind: ast.ExprBlock, BlockPars: params, BlockBody: &b}
}

func (g *astGen) prim(op ast.PrimOp, recv ast.Expr, args ...ast.Expr) ast.Expr {
	return astPrimD(g.dialect, op, recv, args...)
}

func (g *astGen) condMux(cond, tExpr, fExpr ast.Expr, sh Shape) ast.Expr {
	if shapeHasArray(sh) {
		return g.prim(ast.OpIf, cond,
			astBlock(nil, ast.Body{Result: tExpr}),
			astBlock(nil, ast.Body{Result: fExpr}),
		)
	}
	return g.prim(ast.OpSelect, cond, tExpr, fExpr)
}

func (g *astGen) zipMap(a, b ast.Expr, pa, pb string, body ast.Body) ast.Expr {
	if g.dialect == ast.DialectScala {
		pt := g.freshParam("zp")
		assigns := make([]ast.AssignStmt, 0, 1+len(body.Assigns))
		assigns = append(assigns, ast.AssignStmt{TuplePat: []string{pa, pb}, Value: astIdent(pt)})
		assigns = append(assigns, body.Assigns...)
		temps := make([]string, 0, 2+len(body.Temps))
		temps = append(temps, pa, pb)
		temps = append(temps, body.Temps...)
		wrapped := ast.Body{Temps: temps, Assigns: assigns, Result: body.Result}
		return g.prim(ast.OpMap, g.prim(ast.OpZip, a, b), astBlock([]string{pt}, wrapped))
	}
	return g.prim(ast.OpWithMap, a, b, astBlock([]string{pa, pb}, body))
}

func (g *astGen) floatLit(fk Kind, val float64) ast.Expr {
	return buildInRangeFloatExpr(g.dialect, fk, val, false)
}

// buildIndicesExpr returns an `i32[N]` `[0 .. N-1]` array expression matching `arrShape`
// (using `OpIota` when `arrShape.ArrayLen > 0`, or `OpScan` on `witness` when symbolic!).
func buildIndicesExpr(g *astGen, arrShape Shape, dimWitness map[string]ast.Expr) (ast.Expr, error) {
	if arrShape.ArrayLen > 0 {
		if g.dialect == ast.DialectScala {
			elems := make([]ast.Expr, arrShape.ArrayLen)
			for i := 0; i < arrShape.ArrayLen; i++ {
				elems[i] = astInt(i)
			}
			return ast.MakeArrLit(elems...), nil
		}
		return g.prim(ast.OpIota, astInt(arrShape.ArrayLen)), nil
	}
	w, ok := dimWitness[arrShape.DimSym]
	if !ok {
		return ast.Expr{}, fmt.Errorf("missing runtime dimension witness for symbolic array %s", arrShape.String())
	}
	ki := g.freshParam("ki")
	ke := g.freshParam("ke")
	return g.prim(ast.OpScan, w,
		astInt(-1),
		astBlock([]string{ki, ke}, ast.Body{Result: g.prim(ast.OpAdd, astIdent(ki), astInt(1))}),
	), nil
}

// buildZeroExpr synthesizes a zero value expression for any primal or cotangent `Shape`.
func buildZeroExpr(g *astGen, s Shape, dimWitness map[string]ast.Expr) (ast.Expr, error) {
	switch s.Kind {
	case KindZeroCot:
		return astZeroCot(), nil
	case KindFloat, KindFloatLit:
		return astFloat(0.0), nil
	case KindFloat64:
		return g.prim(ast.OpToF64, astFloat(0.0)), nil
	case KindInt:
		return astInt(0), nil
	case KindBool:
		return astBool(false), nil
	case KindPair:
		children := TupleChildShapes(s)
		elems := make([]ast.Expr, len(children))
		for i, ch := range children {
			ez, err := buildZeroExpr(g, ch, dimWitness)
			if err != nil {
				return ast.Expr{}, err
			}
			elems[i] = ez
		}
		return astMakeTuple(elems), nil
	case KindShape:
		fields := make([]ast.Expr, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fz, err := buildZeroExpr(g, sl, dimWitness)
			if err != nil {
				return ast.Expr{}, err
			}
			fields[i] = fz
		}
		return astShapeCtor(s, fields), nil
	case KindArray:
		if g.dialect == ast.DialectScala && s.ArrayLen > 0 {
			elZero, err := buildZeroExpr(g, *s.Elem, dimWitness)
			if err != nil {
				return ast.Expr{}, err
			}
			if s.ArrayLen > 1 {
				elZero = g.bind("zel", elZero)
			}
			elems := make([]ast.Expr, s.ArrayLen)
			for i := 0; i < s.ArrayLen; i++ {
				elems[i] = elZero
			}
			return ast.MakeArrLit(elems...), nil
		}
		subG := g.subGen()
		elZero, err := buildZeroExpr(subG, *s.Elem, dimWitness)
		if err != nil {
			return ast.Expr{}, err
		}
		pName := g.freshParam("zi")
		var srcArr ast.Expr
		if s.ArrayLen > 0 {
			srcArr = g.prim(ast.OpIota, astInt(s.ArrayLen))
		} else if w, ok := dimWitness[s.DimSym]; ok {
			srcArr = w
		} else {
			return ast.Expr{}, fmt.Errorf("cannot synthesize zero array for unbound symbolic dimension %s", s.String())
		}
		return g.prim(ast.OpMap, srcArr, astBlock([]string{pName}, subG.finish(elZero))), nil
	}
	return astZeroCot(), nil
}

func buildNonFloatCotZeroExpr(g *astGen, s Shape, witness ast.Expr) ast.Expr {
	switch s.Kind {
	case KindInt:
		return astInt(0)
	case KindBool:
		return astBool(false)
	case KindZeroCot:
		return astZeroCot()
	case KindPair:
		children := TupleChildShapes(s)
		parts := g.unpackTupleForShape(g.bind("zpa", witness), s)
		elems := make([]ast.Expr, len(children))
		for i, ch := range children {
			elems[i] = buildNonFloatCotZeroExpr(g, ch, parts[i])
		}
		return astMakeTuple(elems)
	case KindShape:
		va := g.bind("zsa", witness)
		fields := make([]ast.Expr, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fields[i] = buildNonFloatCotZeroExpr(g, sl, astSlotRead(va, s.SlotNames[i]))
		}
		return astShapeCtor(s, fields)
	case KindArray:
		px := g.freshParam("zx")
		subG := g.subGen()
		elZero := buildNonFloatCotZeroExpr(subG, *s.Elem, astIdent(px))
		return g.prim(ast.OpMap, witness, astBlock([]string{px}, subG.finish(elZero)))
	}
	return astZeroCot()
}

// coerceCotToSlotShape converts an expression of `CotShape(slotSh)` into an expression matching a nominal shape's
// declared `slotSh` (replacing `ZeroCot` leaves inside mixed tuples/arrays with typed zeros like `0` or `false`,
// since `.lam` shapes use `Cot(S) == S`).
func coerceCotToSlotShape(g *astGen, expr ast.Expr, cotSh, slotSh Shape, dimWitness map[string]ast.Expr) (ast.Expr, error) {
	if cotSh.Equal(slotSh) {
		return expr, nil
	}
	if !shapeHasFloat(slotSh) || cotSh.Kind == KindZeroCot {
		return buildZeroExpr(g, slotSh, dimWitness)
	}
	switch slotSh.Kind {
	case KindPair:
		slotChildren := TupleChildShapes(slotSh)
		cotChildren := TupleChildShapes(cotSh)
		parts := g.unpackTuple(g.bind("csl", expr), len(slotChildren))
		elems := make([]ast.Expr, len(slotChildren))
		for i := range slotChildren {
			var chCot Shape
			if i < len(cotChildren) {
				chCot = cotChildren[i]
			} else {
				chCot = ScalarShape(KindZeroCot)
			}
			ce, err := coerceCotToSlotShape(g, parts[i], chCot, slotChildren[i], dimWitness)
			if err != nil {
				return ast.Expr{}, err
			}
			elems[i] = ce
		}
		return astMakeTuple(elems), nil
	case KindArray:
		pe := g.freshParam("cse")
		sg := g.subGen()
		ce, err := coerceCotToSlotShape(sg, astIdent(pe), *cotSh.Elem, *slotSh.Elem, dimWitness)
		if err != nil {
			return ast.Expr{}, err
		}
		return g.prim(ast.OpMap, expr, astBlock([]string{pe}, sg.finish(ce))), nil
	}
	return expr, nil
}

// coerceSlotToCotShape converts an expression extracted from a nominal shape's declared `slotSh` into `CotShape(slotSh)`
// (replacing non-float leaves inside mixed tuples/arrays with `ZeroCot`).
func coerceSlotToCotShape(g *astGen, expr ast.Expr, slotSh, cotSh Shape) ast.Expr {
	if slotSh.Equal(cotSh) {
		return expr
	}
	if cotSh.Kind == KindZeroCot || !shapeHasFloat(slotSh) {
		return astZeroCot()
	}
	switch slotSh.Kind {
	case KindPair:
		slotChildren := TupleChildShapes(slotSh)
		cotChildren := TupleChildShapes(cotSh)
		parts := g.unpackTuple(g.bind("scl", expr), len(slotChildren))
		elems := make([]ast.Expr, len(slotChildren))
		for i := range slotChildren {
			var chCot Shape
			if i < len(cotChildren) {
				chCot = cotChildren[i]
			} else {
				chCot = ScalarShape(KindZeroCot)
			}
			elems[i] = coerceSlotToCotShape(g, parts[i], slotChildren[i], chCot)
		}
		return astMakeTuple(elems)
	case KindArray:
		pe := g.freshParam("sce")
		sg := g.subGen()
		ce := coerceSlotToCotShape(sg, astIdent(pe), *slotSh.Elem, *cotSh.Elem)
		return g.prim(ast.OpMap, expr, astBlock([]string{pe}, sg.finish(ce)))
	}
	return expr
}

func buildNonFloatCotAddExpr(g *astGen, s Shape, a, b ast.Expr) ast.Expr {
	switch s.Kind {
	case KindInt:
		return g.prim(ast.OpAdd, a, b)
	case KindBool:
		return g.prim(ast.OpOr, a, b)
	case KindZeroCot:
		return astZeroCot()
	case KindPair:
		children := TupleChildShapes(s)
		aParts := g.unpackTupleForShape(g.bind("zpa", a), s)
		bParts := g.unpackTupleForShape(g.bind("zpb", b), s)
		elems := make([]ast.Expr, len(children))
		for i, ch := range children {
			elems[i] = buildNonFloatCotAddExpr(g, ch, aParts[i], bParts[i])
		}
		return astMakeTuple(elems)
	case KindShape:
		va := g.bind("zsa", a)
		vb := g.bind("zsb", b)
		fields := make([]ast.Expr, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			sn := s.SlotNames[i]
			fields[i] = buildNonFloatCotAddExpr(g, sl, astSlotRead(va, sn), astSlotRead(vb, sn))
		}
		return astShapeCtor(s, fields)
	case KindArray:
		px := g.freshParam("zax")
		py := g.freshParam("zay")
		subG := g.subGen()
		elAdd := buildNonFloatCotAddExpr(subG, *s.Elem, astIdent(px), astIdent(py))
		return g.zipMap(a, b, px, py, subG.finish(elAdd))
	}
	return astZeroCot()
}

// buildAddCotExpr synthesizes associative leafwise cotangent addition `a + b` for cotangent shape `s`
// (`+` on float/int leaves, `||` on bool leaves so `.lay` tree reductions recognize every leaf as associative with zero identity).
func buildAddCotExpr(g *astGen, s Shape, a, b ast.Expr) ast.Expr {
	if s.Kind == KindZeroCot {
		return astZeroCot()
	}
	if !shapeHasFloat(s) {
		return buildNonFloatCotAddExpr(g, s, a, b)
	}
	switch s.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		return g.prim(ast.OpAdd, a, b)
	case KindPair:
		children := TupleChildShapes(s)
		aParts := g.unpackTupleForShape(g.bind("pa", a), s)
		bParts := g.unpackTupleForShape(g.bind("pb", b), s)
		elems := make([]ast.Expr, len(children))
		for i, ch := range children {
			elems[i] = buildAddCotExpr(g, ch, aParts[i], bParts[i])
		}
		return astMakeTuple(elems)
	case KindShape:
		va := g.bind("sa", a)
		vb := g.bind("sb", b)
		fields := make([]ast.Expr, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			sn := s.SlotNames[i]
			fields[i] = buildAddCotExpr(g, sl, astSlotRead(va, sn), astSlotRead(vb, sn))
		}
		return astShapeCtor(s, fields)
	case KindArray:
		px := g.freshParam("ax")
		py := g.freshParam("ay")
		subG := g.subGen()
		elSum := buildAddCotExpr(subG, *s.Elem, astIdent(px), astIdent(py))
		return g.zipMap(a, b, px, py, subG.finish(elSum))
	}
	return astZeroCot()
}

func shapeAllFloatLeavesHaveKind(s Shape, want Kind) bool {
	found := false
	var check func(cur Shape) bool
	check = func(cur Shape) bool {
		switch cur.Kind {
		case KindFloat, KindFloat64, KindFloatLit:
			found = true
			return cur.Kind == want
		case KindPair:
			return check(*cur.Left) && check(*cur.Right)
		case KindShape:
			for _, sl := range cur.SlotShapes {
				if !check(sl) {
					return false
				}
			}
			return true
		case KindArray:
			return cur.Elem == nil || check(*cur.Elem)
		}
		return true
	}
	return check(s) && found
}

// buildCastCotExpr synthesizes `(f64)† = f32` or `(f32)† = f64` mapping cotangent `dv` (`fromCotSh`) back to `toCotSh`.
func buildCastCotExpr(g *astGen, dv ast.Expr, fromCotSh, toCotSh Shape) ast.Expr {
	if fromCotSh.Equal(toCotSh) || toCotSh.Kind == KindZeroCot {
		return dv
	}
	if shapeAllFloatLeavesHaveKind(toCotSh, KindFloat) {
		return g.prim(ast.OpToF32, dv)
	}
	if shapeAllFloatLeavesHaveKind(toCotSh, KindFloat64) {
		return g.prim(ast.OpToF64, dv)
	}
	if fromCotSh.Kind == KindPair && toCotSh.Kind == KindPair {
		fromChildren := TupleChildShapes(fromCotSh)
		toChildren := TupleChildShapes(toCotSh)
		parts := g.unpackTuple(g.bind("cp", dv), len(fromChildren))
		elems := make([]ast.Expr, len(toChildren))
		for i := range toChildren {
			elems[i] = buildCastCotExpr(g, parts[i], fromChildren[i], toChildren[i])
		}
		return astMakeTuple(elems)
	}
	if fromCotSh.Kind == KindShape && toCotSh.Kind == KindShape && len(fromCotSh.SlotShapes) == len(toCotSh.SlotShapes) {
		v := g.bind("cs", dv)
		flds := make([]ast.Expr, len(toCotSh.SlotShapes))
		for i, sl := range toCotSh.SlotShapes {
			sn := toCotSh.SlotNames[i]
			if !shapeHasFloat(sl) {
				flds[i] = astSlotRead(v, sn)
			} else {
				flds[i] = buildCastCotExpr(g, astSlotRead(v, sn), fromCotSh.SlotShapes[i], sl)
			}
		}
		return astShapeCtor(toCotSh, flds)
	}
	if fromCotSh.Kind == KindArray && toCotSh.Kind == KindArray {
		pe := g.freshParam("ce")
		sg := g.subGen()
		elExpr := buildCastCotExpr(sg, astIdent(pe), *fromCotSh.Elem, *toCotSh.Elem)
		return g.prim(ast.OpMap, dv, astBlock([]string{pe}, sg.finish(elExpr)))
	}
	return dv
}

// =============================================================================
// First-Order ANF Intermediate Representation & Monomorphizing Lowerer
// =============================================================================

type anfOp int

const (
	opLitInt anfOp = iota
	opLitFloat
	opLitBool
	opLitZeroCot
	opPairMake
	opPairLeft
	opPairRight
	opShapeMake
	opShapeGet
	opUnary
	opBinary
	opSelect
	opViewAt
	opViewRotate
	opViewSlice
	opViewUpdated
	opViewShift3D
	opBranch
	opMap
	opZip
	opReduce
	opScan
	opSolves
	opCustomGrad
)

type anfParam struct {
	Name       string
	Shape      Shape
	Active     bool
	ScatterCap bool // true for active captured `.lay` runtime buffers differentiated via `scatterAdd` (Phase 3)
}

type scalaCustomGradCall struct {
	spec           ast.ScalaGradSpec
	tapeShape      Shape
	outScalaCot    Shape
	paramScalaCots []Shape
}

type anfStmt struct {
	Dst        string
	DstShape   Shape
	Op         anfOp
	IntVal     int64
	FloatVal   float64
	BoolVal    bool
	Prim       ast.PrimOp
	SlotIdx    int
	Start      int
	DropLast   int
	Args       []string
	Captures   []string
	SubFn1     *anfFunc
	SubFn2     *anfFunc
	CustomGrad *scalaCustomGradCall
}

type anfFunc struct {
	Params    []anfParam
	VarShapes map[string]Shape
	ConstInts map[string]int
	Stmts     []anfStmt
	Result    string
	OutShape  Shape
}

type anfEnvVal struct {
	isQuot          bool
	varName         string
	shape           Shape
	constInt        *int
	constFloat      *float64
	selectPrecF64Fn func(fn *anfFunc) (anfEnvVal, error)
	quotParams      []string
	quotBody        ast.Body
	quotCapt        map[string]anfEnvVal
	quotCaptOrder   []string
	quotHasSelf     bool
	quotSelf        *anfEnvVal
}

type anfLowerer struct {
	corpus          *ast.Corpus
	shapes          map[string]ast.ShapeDecl
	consts          map[string]ast.ConstDecl
	modMethods      map[string]ast.MethodDecl
	customGradSpecs map[string]ast.ScalaGradSpec
	nextVar         int
	depth           int
}

func newANFLowerer(c *ast.Corpus) *anfLowerer {
	if c == nil {
		c = &ast.Corpus{Module: "Main"}
	}
	cg := map[string]ast.ScalaGradSpec{}
	for _, sp := range c.ScalaGradSpecs {
		if (sp.IsCustom || (sp.IsRemat && sp.Synthesized)) && !sp.IsStage && !sp.IsKernel {
			cg[sp.Module+"."+sp.MonoPrimalSel] = sp
		}
	}
	return &anfLowerer{
		corpus:          c,
		shapes:          c.ShapeMap(),
		consts:          c.ConstMap(),
		modMethods:      c.ModuleMethodMap(),
		customGradSpecs: cg,
	}
}

func (l *anfLowerer) freshVar(fn *anfFunc, prefix string, sh Shape, cInt *int) anfEnvVal {
	l.nextVar++
	name := fmt.Sprintf("%s_%d", prefix, l.nextVar)
	fn.VarShapes[name] = sh
	if cInt != nil {
		fn.ConstInts[name] = *cInt
	}
	return anfEnvVal{varName: name, shape: sh, constInt: cInt}
}

func (l *anfLowerer) emitStmt(fn *anfFunc, prefix string, sh Shape, cInt *int, st anfStmt) anfEnvVal {
	ev := l.freshVar(fn, prefix, sh, cInt)
	st.Dst = ev.varName
	st.DstShape = sh
	fn.Stmts = append(fn.Stmts, st)
	return ev
}

func (l *anfLowerer) coerceANFVal(fn *anfFunc, ev anfEnvVal, target Shape) (anfEnvVal, error) {
	if ev.shape.Equal(target) {
		return ev, nil
	}
	if ev.shape.Kind == KindFloatLit && IsFloatKind(target.Kind) {
		if target.Kind == KindFloatLit {
			return ev, nil
		}
		if target.Kind == KindFloat64 && ev.selectPrecF64Fn != nil {
			v64, err := ev.selectPrecF64Fn(fn)
			if err != nil {
				return anfEnvVal{}, err
			}
			return l.coerceANFVal(fn, v64, target)
		}
		if ev.constFloat != nil {
			return l.emitStmt(fn, "kf", target, nil, anfStmt{Op: opLitFloat, FloatVal: *ev.constFloat}), nil
		}
		castOp := ast.OpToF32
		if target.Kind == KindFloat64 {
			castOp = ast.OpToF64
		}
		return l.emitStmt(fn, "pc", target, nil, anfStmt{Op: opUnary, Prim: castOp, Args: []string{ev.varName}}), nil
	}
	if ev.shape.Kind != target.Kind {
		return anfEnvVal{}, fmt.Errorf("grad: cannot coerce %s to %s", ev.shape.String(), target.String())
	}
	switch ev.shape.Kind {
	case KindPair:
		le := l.emitStmt(fn, "cl", *ev.shape.Left, nil, anfStmt{Op: opPairLeft, Args: []string{ev.varName}})
		re := l.emitStmt(fn, "cr", *ev.shape.Right, nil, anfStmt{Op: opPairRight, Args: []string{ev.varName}})
		lc, err := l.coerceANFVal(fn, le, *target.Left)
		if err != nil {
			return anfEnvVal{}, err
		}
		rc, err := l.coerceANFVal(fn, re, *target.Right)
		if err != nil {
			return anfEnvVal{}, err
		}
		pSh := PairShape(lc.shape, rc.shape)
		pSh.TupleArity = ev.shape.TupleArity
		return l.emitStmt(fn, "cp", pSh, nil, anfStmt{Op: opPairMake, Args: []string{lc.varName, rc.varName}}), nil
	case KindShape:
		if ev.shape.ShapeName != target.ShapeName || len(ev.shape.SlotShapes) != len(target.SlotShapes) {
			return anfEnvVal{}, fmt.Errorf("grad: cannot coerce shape %s to %s", ev.shape.String(), target.String())
		}
		fVars := make([]string, len(target.SlotShapes))
		for i, sl := range target.SlotShapes {
			fe := l.emitStmt(fn, "cg", ev.shape.SlotShapes[i], nil, anfStmt{Op: opShapeGet, SlotIdx: i, Args: []string{ev.varName}})
			fc, err := l.coerceANFVal(fn, fe, sl)
			if err != nil {
				return anfEnvVal{}, err
			}
			fVars[i] = fc.varName
		}
		return l.emitStmt(fn, "cs", target, nil, anfStmt{Op: opShapeMake, Args: fVars}), nil
	case KindArray:
		subFn := &anfFunc{
			VarShapes: map[string]Shape{},
			ConstInts: map[string]int{},
		}
		l.nextVar++
		pName := fmt.Sprintf("ce_%d", l.nextVar)
		elIn := *ev.shape.Elem
		subFn.Params = append(subFn.Params, anfParam{Name: pName, Shape: elIn, Active: shapeHasFloat(elIn)})
		subFn.VarShapes[pName] = elIn
		coercedEl, err := l.coerceANFVal(subFn, anfEnvVal{varName: pName, shape: elIn}, *target.Elem)
		if err != nil {
			return anfEnvVal{}, err
		}
		subFn.Result = coercedEl.varName
		subFn.OutShape = coercedEl.shape
		sanitizeANFShapes(subFn)
		return l.emitStmt(fn, "ca", target, nil, anfStmt{
			Op:     opMap,
			Args:   []string{ev.varName},
			SubFn1: subFn,
		}), nil
	}
	return ev, nil
}

func sanitizeANFShapes(fn *anfFunc) {
	if fn == nil {
		return
	}
	for i := range fn.Params {
		fn.Params[i].Shape = DefaultConcreteShape(fn.Params[i].Shape)
	}
	for k, sh := range fn.VarShapes {
		fn.VarShapes[k] = DefaultConcreteShape(sh)
	}
	for i := range fn.Stmts {
		fn.Stmts[i].DstShape = DefaultConcreteShape(fn.Stmts[i].DstShape)
		if fn.Stmts[i].SubFn1 != nil {
			sanitizeANFShapes(fn.Stmts[i].SubFn1)
		}
		if fn.Stmts[i].SubFn2 != nil {
			sanitizeANFShapes(fn.Stmts[i].SubFn2)
		}
	}
	fn.OutShape = DefaultConcreteShape(fn.OutShape)
}

func coerceSymbolicShapeFloatLits(actual, symExpected Shape) Shape {
	if actual.Kind == KindFloatLit && IsFloatKind(symExpected.Kind) {
		return DefaultConcreteShape(symExpected)
	}
	switch actual.Kind {
	case KindPair:
		if symExpected.Kind == KindPair {
			pSh := PairShape(
				coerceSymbolicShapeFloatLits(*actual.Left, *symExpected.Left),
				coerceSymbolicShapeFloatLits(*actual.Right, *symExpected.Right),
			)
			pSh.TupleArity = actual.TupleArity
			if pSh.TupleArity == 0 {
				pSh.TupleArity = symExpected.TupleArity
			}
			return pSh
		}
	case KindShape:
		if symExpected.Kind == KindShape && actual.ShapeName == symExpected.ShapeName && len(actual.SlotShapes) == len(symExpected.SlotShapes) {
			slots := make([]Shape, len(actual.SlotShapes))
			for i := range actual.SlotShapes {
				slots[i] = coerceSymbolicShapeFloatLits(actual.SlotShapes[i], symExpected.SlotShapes[i])
			}
			prec := symExpected.ShapePrec
			if prec == "poly" {
				prec = ""
			}
			return NominalShapeWithPrec(actual.ShapeName, prec, actual.TypeArgs, actual.SlotNames, slots)
		}
	case KindArray:
		if symExpected.Kind == KindArray && symExpected.Elem != nil {
			el := coerceSymbolicShapeFloatLits(*actual.Elem, *symExpected.Elem)
			if actual.ArrayLen > 0 {
				return ArrayShape(actual.ArrayLen, el)
			}
			return SymbolicArrayShape(actual.DimSym, el)
		}
	}
	return DefaultConcreteShape(actual)
}

func buildADOpaqueMethods(c *ast.Corpus) map[string]PEOpaqueMethodSig {
	if c == nil || len(c.ScalaGradSpecs) == 0 {
		return nil
	}
	shapes := c.ShapeMap()
	var out map[string]PEOpaqueMethodSig
	for _, sp := range c.ScalaGradSpecs {
		if (!sp.IsCustom && !(sp.IsRemat && sp.Synthesized)) || sp.IsStage || sp.IsKernel {
			continue
		}
		anon := 0
		retSh, err := resolveTypeExprRec(shapes, sp.ReturnType, nil, nil, KindFloat, &anon, true)
		if err != nil {
			continue
		}
		pShapes := make([]Shape, 0, len(sp.DimParams)+len(sp.Params))
		for range sp.DimParams {
			pShapes = append(pShapes, ScalarShape(KindInt))
		}
		okParams := true
		for _, p := range sp.Params {
			pSh, pErr := resolveTypeExprRec(shapes, p.Type, nil, nil, KindFloat, &anon, true)
			if pErr != nil {
				okParams = false
				break
			}
			pShapes = append(pShapes, DefaultConcreteShape(pSh))
		}
		if !okParams {
			continue
		}
		if out == nil {
			out = map[string]PEOpaqueMethodSig{}
		}
		out[sp.Module+"."+sp.MonoPrimalSel] = PEOpaqueMethodSig{
			ParamShapes: pShapes,
			OutShape:    DefaultConcreteShape(retSh),
		}
	}
	return out
}

func (l *anfLowerer) lowerEntry(body ast.Body, hasSelf bool, selfShape Shape, selfActive bool, paramNames []string, paramShapes []Shape, paramActive []bool, expectedOut *Shape) (*anfFunc, error) {
	peSelf := selfShape
	if hasSelf {
		peSelf = DefaultConcreteShape(selfShape)
	}
	peParams := make([]Shape, len(paramShapes))
	for i := range paramShapes {
		peParams[i] = DefaultConcreteShape(paramShapes[i])
	}
	peRes, err := PartialEvalBody(l.corpus, body, hasSelf, peSelf, paramNames, peParams, PEOptions{
		HoistInlineConstArrays: false,
		ReturnShape:            expectedOut,
		OpaqueMethods:          buildADOpaqueMethods(l.corpus),
	})
	if err != nil {
		return nil, err
	}
	body = peRes.Body

	fn := &anfFunc{
		VarShapes: map[string]Shape{},
		ConstInts: map[string]int{},
	}
	vars := map[string]anfEnvVal{}
	var selfEv anfEnvVal
	if hasSelf {
		selfShape = DefaultConcreteShape(selfShape)
		l.nextVar++
		sn := fmt.Sprintf("in_self_%d", l.nextVar)
		fn.Params = append(fn.Params, anfParam{Name: sn, Shape: selfShape, Active: selfActive && shapeHasFloat(selfShape)})
		fn.VarShapes[sn] = selfShape
		selfEv = anfEnvVal{varName: sn, shape: selfShape}
	}
	for i, p := range paramNames {
		psh := DefaultConcreteShape(paramShapes[i])
		l.nextVar++
		vn := fmt.Sprintf("in_%s_%d", p, l.nextVar)
		act := true
		if i < len(paramActive) {
			act = paramActive[i]
		}
		fn.Params = append(fn.Params, anfParam{Name: vn, Shape: psh, Active: act && shapeHasFloat(psh)})
		fn.VarShapes[vn] = psh
		vars[p] = anfEnvVal{varName: vn, shape: psh}
	}
	res, err := l.lowerBody(fn, body, vars, hasSelf, selfEv)
	if err != nil {
		return nil, err
	}
	if res.isQuot {
		return nil, fmt.Errorf("grad: differentiated method cannot return a block closure")
	}
	targetOut := DefaultConcreteShape(res.shape)
	if expectedOut != nil {
		targetOut = coerceSymbolicShapeFloatLits(res.shape, *expectedOut)
	}
	res, err = l.coerceANFVal(fn, res, targetOut)
	if err != nil {
		return nil, err
	}
	fn.Result = res.varName
	fn.OutShape = res.shape
	sanitizeANFShapes(fn)
	return fn, nil
}

func (l *anfLowerer) lowerBody(fn *anfFunc, body ast.Body, env map[string]anfEnvVal, hasSelf bool, selfEv anfEnvVal) (anfEnvVal, error) {
	if l.depth > 256 {
		return anfEnvVal{}, fmt.Errorf("grad: call depth exceeded")
	}
	l.depth++
	defer func() { l.depth-- }()

	local := make(map[string]anfEnvVal, len(env)+len(body.Temps))
	for k, v := range env {
		local[k] = v
	}
	for _, asgn := range body.Assigns {
		val, err := l.lowerExpr(fn, asgn.Value, local, hasSelf, selfEv)
		if err != nil {
			return anfEnvVal{}, err
		}
		if len(asgn.TuplePat) > 0 {
			if val.isQuot {
				return anfEnvVal{}, fmt.Errorf("cannot destructure %s", val.shape.String())
			}
			if val.shape.Kind == KindShape {
				return anfEnvVal{}, fmt.Errorf("%s", formatNominalDestructureDiag(corpusDialect(l.corpus), val.shape.String()))
			}
			if asgn.StrictTupleArity {
				if err := checkStrictTuplePatArity(asgn.TuplePat, val.shape); err != nil {
					return anfEnvVal{}, err
				}
			}
			cur := val
			for i := 0; i < len(asgn.TuplePat)-1; i++ {
				if cur.shape.Kind != KindPair {
					return anfEnvVal{}, fmt.Errorf("tuple destructuring expected Tuple, got %s", cur.shape.String())
				}
				left := l.emitStmt(fn, "tl", *cur.shape.Left, nil, anfStmt{Op: opPairLeft, Args: []string{cur.varName}})
				right := l.emitStmt(fn, "tr", *cur.shape.Right, nil, anfStmt{Op: opPairRight, Args: []string{cur.varName}})
				// Propagate compile-time int constants through PairMake -> PairLeft/PairRight!
				left.constInt = l.lookupPairConstInt(fn, cur.varName, true)
				if left.constInt != nil {
					fn.ConstInts[left.varName] = *left.constInt
				}
				right.constInt = l.lookupPairConstInt(fn, cur.varName, false)
				if right.constInt != nil {
					fn.ConstInts[right.varName] = *right.constInt
				}
				local[asgn.TuplePat[i]] = left
				cur = right
			}
			local[asgn.TuplePat[len(asgn.TuplePat)-1]] = cur
		} else {
			local[asgn.Var] = val
		}
	}
	return l.lowerExpr(fn, body.Result, local, hasSelf, selfEv)
}

func (l *anfLowerer) lookupPairConstInt(fn *anfFunc, pairVar string, wantLeft bool) *int {
	for i := len(fn.Stmts) - 1; i >= 0; i-- {
		st := fn.Stmts[i]
		if st.Dst == pairVar && st.Op == opPairMake {
			child := st.Args[1]
			if wantLeft {
				child = st.Args[0]
			}
			if v, ok := fn.ConstInts[child]; ok {
				cv := v
				return &cv
			}
			return nil
		}
	}
	return nil
}

func (l *anfLowerer) resolvePairChild(fn *anfFunc, pairVar string, wantLeft bool) string {
	for i := len(fn.Stmts) - 1; i >= 0; i-- {
		st := fn.Stmts[i]
		if st.Dst == pairVar && st.Op == opPairMake {
			if wantLeft {
				return st.Args[0]
			}
			return st.Args[1]
		}
	}
	return ""
}

func (l *anfLowerer) lowerExpr(fn *anfFunc, e ast.Expr, env map[string]anfEnvVal, hasSelf bool, selfEv anfEnvVal) (anfEnvVal, error) {
	switch e.Kind {
	case ast.ExprInt:
		iv := int(e.IntVal)
		return l.emitStmt(fn, "k", ScalarShape(KindInt), &iv, anfStmt{Op: opLitInt, IntVal: e.IntVal}), nil
	case ast.ExprFloat:
		fv := e.FloatVal
		ev := l.emitStmt(fn, "k", ScalarShape(KindFloatLit), nil, anfStmt{Op: opLitFloat, FloatVal: e.FloatVal})
		ev.constFloat = &fv
		return ev, nil
	case ast.ExprBool:
		return l.emitStmt(fn, "k", ScalarShape(KindBool), nil, anfStmt{Op: opLitBool, BoolVal: e.BoolVal}), nil
	case ast.ExprZeroCot:
		return l.emitStmt(fn, "z", ScalarShape(KindZeroCot), nil, anfStmt{Op: opLitZeroCot}), nil
	case ast.ExprSelf:
		if !hasSelf {
			return anfEnvVal{}, fmt.Errorf("grad: 'self' outside instance method")
		}
		return selfEv, nil
	case ast.ExprIdent:
		if e.IsConst {
			cd, ok := l.consts[e.Sym]
			if !ok {
				return anfEnvVal{}, fmt.Errorf("grad: unknown constant %q", e.Sym)
			}
			return l.lowerExpr(fn, cd.Value, map[string]anfEnvVal{}, false, anfEnvVal{})
		}
		ev, ok := env[e.Sym]
		if !ok {
			return anfEnvVal{}, fmt.Errorf("grad: unbound variable %q", e.Sym)
		}
		return ev, nil
	case ast.ExprTuple:
		elems := make([]anfEnvVal, len(e.Tuple))
		for i, el := range e.Tuple {
			ev, err := l.lowerExpr(fn, el, env, hasSelf, selfEv)
			if err != nil {
				return anfEnvVal{}, err
			}
			if ev.isQuot {
				return anfEnvVal{}, fmt.Errorf("grad: cannot pack block into tuple")
			}
			elems[i] = ev
		}
		cur := elems[len(elems)-1]
		for i := len(elems) - 2; i >= 0; i-- {
			pSh := PairShape(elems[i].shape, cur.shape)
			pSh.TupleArity = len(elems) - i
			cur = l.emitStmt(fn, "pr", pSh, nil, anfStmt{
				Op:   opPairMake,
				Args: []string{elems[i].varName, cur.varName},
			})
		}
		return cur, nil
	case ast.ExprBlock:
		freeKeys := collectFreeVarsOrdered(*e.BlockBody, e.BlockPars)
		capt := make(map[string]anfEnvVal, len(freeKeys))
		var captOrder []string
		for _, k := range freeKeys {
			if v, ok := env[k]; ok {
				capt[k] = v
				captOrder = append(captOrder, k)
			}
		}
		ev := anfEnvVal{
			isQuot:        true,
			shape:         Shape{Kind: KindQuot},
			quotParams:    append([]string(nil), e.BlockPars...),
			quotBody:      *e.BlockBody,
			quotCapt:      capt,
			quotCaptOrder: captOrder,
			quotHasSelf:   hasSelf,
		}
		if hasSelf {
			sv := selfEv
			ev.quotSelf = &sv
		}
		return ev, nil
	case ast.ExprSend:
		return l.lowerSend(fn, e, env, hasSelf, selfEv)
	}
	return anfEnvVal{}, fmt.Errorf("grad: unsupported expression")
}

// lowerClosureToSubFunc lowers a block closure `(extraParams..., dataCaptures...) -> out` into a self-contained `*anfFunc`.
// Any captured compile-time inner block closures (`isQuot == true`) are passed directly in the lexical environment!
func (l *anfLowerer) lowerClosureToSubFunc(parentFn *anfFunc, q anfEnvVal, extraShapes []Shape, extraActive []bool, caller string) (*anfFunc, []string, error) {
	if !q.isQuot {
		return nil, nil, fmt.Errorf("grad %s: expected block `[ ... ]`", caller)
	}
	if len(q.quotParams) != len(extraShapes) {
		return nil, nil, fmt.Errorf("grad %s: block expects %d parameters, got %d", caller, len(q.quotParams), len(extraShapes))
	}

	subFn := &anfFunc{
		VarShapes: map[string]Shape{},
		ConstInts: map[string]int{},
	}
	subEnv := map[string]anfEnvVal{}
	for i, pName := range q.quotParams {
		l.nextVar++
		vn := fmt.Sprintf("bp_%s_%d", pName, l.nextVar)
		sh := extraShapes[i]
		subFn.Params = append(subFn.Params, anfParam{Name: vn, Shape: sh, Active: extraActive[i] && shapeHasFloat(sh)})
		subFn.VarShapes[vn] = sh
		subEnv[pName] = anfEnvVal{varName: vn, shape: sh}
	}

	// Recursively collect all non-closure parent ANF variables referenced directly or via nested captured blocks:
	parentVarShapes := map[string]Shape{}
	var capParentVars []string
	addParentVar := func(vn string, sh Shape) {
		if vn == "" {
			return
		}
		if _, exists := parentVarShapes[vn]; !exists {
			parentVarShapes[vn] = sh
			capParentVars = append(capParentVars, vn)
		}
	}
	collectQuotParentDataVars(q, addParentVar)

	pVarToSub := map[string]anfEnvVal{}
	for idx, pvn := range capParentVars {
		l.nextVar++
		vn := fmt.Sprintf("cap_%d_%d", idx, l.nextVar)
		sh := parentVarShapes[pvn]
		subFn.Params = append(subFn.Params, anfParam{Name: vn, Shape: sh, Active: shapeHasFloat(sh)})
		subFn.VarShapes[vn] = sh
		var cInt *int
		if ci, ok := parentFn.ConstInts[pvn]; ok {
			v := ci
			cInt = &v
			subFn.ConstInts[vn] = v
		}
		pVarToSub[pvn] = anfEnvVal{varName: vn, shape: sh, constInt: cInt}
	}

	remappedQ := remapQuotDataVars(q, pVarToSub)
	for k, cv := range remappedQ.quotCapt {
		subEnv[k] = cv
	}
	var subSelf anfEnvVal
	subHasSelf := false
	if remappedQ.quotHasSelf && remappedQ.quotSelf != nil {
		if remappedQ.quotSelf.isQuot || bodyUsesSelf(remappedQ.quotBody) {
			subHasSelf = true
			subSelf = *remappedQ.quotSelf
		}
	}

	res, err := l.lowerBody(subFn, remappedQ.quotBody, subEnv, subHasSelf, subSelf)
	if err != nil {
		return nil, nil, err
	}
	if res.isQuot {
		return nil, nil, fmt.Errorf("grad %s: block cannot return a block closure", caller)
	}
	subFn.Result = res.varName
	subFn.OutShape = res.shape
	return subFn, capParentVars, nil
}

func collectQuotParentDataVars(q anfEnvVal, addFn func(vn string, sh Shape)) {
	if q.quotHasSelf && q.quotSelf != nil {
		if q.quotSelf.isQuot {
			collectQuotParentDataVars(*q.quotSelf, addFn)
		} else if bodyUsesSelf(q.quotBody) {
			addFn(q.quotSelf.varName, q.quotSelf.shape)
		}
	}
	var keys []string
	if len(q.quotCaptOrder) == len(q.quotCapt) {
		keys = q.quotCaptOrder
	} else {
		for k := range q.quotCapt {
			keys = append(keys, k)
		}
		for i := 0; i < len(keys); i++ {
			for j := i + 1; j < len(keys); j++ {
				if keys[j] < keys[i] {
					keys[i], keys[j] = keys[j], keys[i]
				}
			}
		}
	}
	for _, k := range keys {
		cv := q.quotCapt[k]
		if cv.isQuot {
			collectQuotParentDataVars(cv, addFn)
		} else {
			addFn(cv.varName, cv.shape)
		}
	}
}

func remapQuotDataVars(q anfEnvVal, pVarToSub map[string]anfEnvVal) anfEnvVal {
	if !q.isQuot {
		if ev, ok := pVarToSub[q.varName]; ok {
			return ev
		}
		return q
	}
	out := q
	if q.quotHasSelf && q.quotSelf != nil {
		if q.quotSelf.isQuot {
			rs := remapQuotDataVars(*q.quotSelf, pVarToSub)
			out.quotSelf = &rs
		} else if ev, ok := pVarToSub[q.quotSelf.varName]; ok {
			evCopy := ev
			out.quotSelf = &evCopy
		}
	}
	if len(q.quotCapt) > 0 {
		nc := make(map[string]anfEnvVal, len(q.quotCapt))
		for k, cv := range q.quotCapt {
			nc[k] = remapQuotDataVars(cv, pVarToSub)
		}
		out.quotCapt = nc
	}
	return out
}

func bodyUsesSelf(b ast.Body) bool {
	var check func(e ast.Expr) bool
	check = func(e ast.Expr) bool {
		switch e.Kind {
		case ast.ExprSelf:
			return true
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				if check(el) {
					return true
				}
			}
		case ast.ExprBlock:
			if e.BlockBody != nil && bodyUsesSelf(*e.BlockBody) {
				return true
			}
		case ast.ExprSend:
			if e.Receiver != nil && check(*e.Receiver) {
				return true
			}
			for _, a := range e.Args {
				if check(a) {
					return true
				}
			}
		}
		return false
	}
	for _, a := range b.Assigns {
		if check(a.Value) {
			return true
		}
	}
	return check(b.Result)
}

func (l *anfLowerer) lowerShapeMake(fn *anfFunc, shapeName string, args []anfEnvVal) (anfEnvVal, error) {
	sd, ok := l.shapes[shapeName]
	if !ok {
		return anfEnvVal{}, fmt.Errorf("grad: unknown shape %q", shapeName)
	}
	if len(args) != len(sd.Slots) {
		return anfEnvVal{}, fmt.Errorf("grad: shape %s expects %d slots, got %d", shapeName, len(sd.Slots), len(args))
	}
	argShapes := make([]Shape, len(sd.Slots))
	for i := range sd.Slots {
		if args[i].isQuot {
			return anfEnvVal{}, fmt.Errorf("grad: shape %s cannot hold a block closure", shapeName)
		}
		argShapes[i] = args[i].shape
	}
	sh, err := ConstructNominalShape(l.shapes, sd, argShapes)
	if err != nil {
		return anfEnvVal{}, err
	}
	fieldVars := make([]string, len(sd.Slots))
	for i := range sd.Slots {
		cv, err := l.coerceANFVal(fn, args[i], sh.SlotShapes[i])
		if err != nil {
			return anfEnvVal{}, err
		}
		fieldVars[i] = cv.varName
	}
	return l.emitStmt(fn, "sh", sh, nil, anfStmt{Op: opShapeMake, Args: fieldVars}), nil
}

func (l *anfLowerer) lowerSend(fn *anfFunc, e ast.Expr, env map[string]anfEnvVal, hasSelf bool, selfEv anfEnvVal) (anfEnvVal, error) {
	if e.EffectiveOp() == ast.OpSelectPrec {
		if len(e.Args) != 2 {
			return anfEnvVal{}, fmt.Errorf("grad: selectPrec expects 2 arguments, got %d", len(e.Args))
		}
		var shapes []Shape
		if hasSelf && !selfEv.isQuot {
			shapes = append(shapes, selfEv.shape)
		}
		for _, av := range env {
			if !av.isQuot {
				shapes = append(shapes, av.shape)
			}
		}
		for _, p := range fn.Params {
			shapes = append(shapes, p.Shape)
		}
		fk, ok, conflict := classifyAmbientConcreteFloatKind(shapes...)
		if ok {
			armIdx := 0
			if fk == KindFloat64 {
				armIdx = 1
			}
			v, err := l.lowerExpr(fn, e.Args[armIdx], env, hasSelf, selfEv)
			if err != nil {
				return anfEnvVal{}, err
			}
			if shapeHasFloatLit(v.shape) {
				return l.coerceANFVal(fn, v, specializeShapeFloatLitsToKind(v.shape, fk))
			}
			return v, nil
		}
		v32, err := l.lowerExpr(fn, e.Args[0], env, hasSelf, selfEv)
		if err != nil {
			return anfEnvVal{}, err
		}
		if conflict && !shapeHasFloatLit(v32.shape) {
			return anfEnvVal{}, fmt.Errorf("grad: ambiguous selectPrec in mixed F32/F64 scope")
		}
		if v32.shape.Kind == KindFloatLit {
			envCopy := make(map[string]anfEnvVal, len(env))
			for k, val := range env {
				envCopy[k] = val
			}
			arm64 := e.Args[1].Clone()
			v32.selectPrecF64Fn = func(subFn *anfFunc) (anfEnvVal, error) {
				return l.lowerExpr(subFn, arm64, envCopy, hasSelf, selfEv)
			}
		}
		return v32, nil
	}
	args := make([]anfEnvVal, len(e.Args))
	for i, ae := range e.Args {
		av, err := l.lowerExpr(fn, ae, env, hasSelf, selfEv)
		if err != nil {
			return anfEnvVal{}, err
		}
		args[i] = av
	}

	switch e.SendKind {
	case ast.SendShapeCtor:
		return l.lowerShapeMake(fn, e.TargetShape, args)

	case ast.SendShapeFromTuple:
		sd, ok := l.shapes[e.TargetShape]
		if !ok {
			return anfEnvVal{}, fmt.Errorf("grad: unknown shape %q", e.TargetShape)
		}
		k := len(sd.Slots)
		fields := make([]anfEnvVal, k)
		cur := args[0]
		for i := 0; i < k-1; i++ {
			if cur.shape.Kind != KindPair {
				return anfEnvVal{}, fmt.Errorf("grad: %s fromTuple: expected Tuple, got %s", sd.Name, cur.shape.String())
			}
			fields[i] = l.emitStmt(fn, "ft", *cur.shape.Left, nil, anfStmt{Op: opPairLeft, Args: []string{cur.varName}})
			cur = l.emitStmt(fn, "fr", *cur.shape.Right, nil, anfStmt{Op: opPairRight, Args: []string{cur.varName}})
		}
		fields[k-1] = cur
		return l.lowerShapeMake(fn, e.TargetShape, fields)

	case ast.SendModuleMethod:
		mk := e.TargetModule + "." + e.Selector
		if ovSpec, hasCustom := l.customGradSpecs[mk]; hasCustom {
			return l.lowerScalaCustomGradCall(fn, ovSpec, args)
		}
		md, ok := l.modMethods[mk]
		if !ok {
			return anfEnvVal{}, fmt.Errorf("grad: unknown module method %q", mk)
		}
		mEnv := make(map[string]anfEnvVal, len(md.Params))
		for i, p := range md.Params {
			mEnv[p] = args[i]
		}
		return l.lowerBody(fn, md.Body, mEnv, false, anfEnvVal{})
	}

	dialect := corpusDialect(l.corpus)
	op := e.EffectiveOp()
	if op == ast.OpArrLit {
		return l.lowerArrLit(fn, args)
	}

	recv, err := l.lowerExpr(fn, *e.Receiver, env, hasSelf, selfEv)
	if err != nil {
		return anfEnvVal{}, err
	}

	if op == ast.OpTupleProj {
		return l.lowerTupleProj(fn, recv, e.TupleIdx)
	}

	effSel := e.EffectiveSelector(dialect)

	// 1. Block unquoting — inlined directly at compile time!
	if recv.isQuot {
		if op == ast.OpApplyQuot || op == ast.OpAt {
			if len(args) != len(recv.quotParams) {
				return anfEnvVal{}, fmt.Errorf("grad %s: block expects %d args, got %d",
					ast.FormatSendLabel(dialect, e), len(recv.quotParams), len(args))
			}
			bEnv := make(map[string]anfEnvVal, len(recv.quotCapt)+len(args))
			for k, v := range recv.quotCapt {
				bEnv[k] = v
			}
			for i, p := range recv.quotParams {
				bEnv[p] = args[i]
			}
			var bSelf anfEnvVal
			if recv.quotHasSelf && recv.quotSelf != nil {
				bSelf = *recv.quotSelf
			}
			return l.lowerBody(fn, recv.quotBody, bEnv, recv.quotHasSelf, bSelf)
		}
		return anfEnvVal{}, fmt.Errorf("grad: block does not understand %q", ast.FormatSendLabel(dialect, e))
	}

	// 2. Shape slot readers, `.copy(...)`, & tuple conversion
	if recv.shape.Kind == KindShape {
		if op == ast.OpCopy {
			return l.lowerShapeCopy(fn, recv, e.Keywords, args)
		}
		if effSel != "" && op != ast.OpToF32 && op != ast.OpToF64 && op != ast.OpSolves {
			if idx := recv.shape.SlotIndex(effSel); idx >= 0 && len(args) == 0 {
				outSh := recv.shape.SlotShapes[idx]
				var cInt *int
				// Propagate ConstInt through ShapeMake -> ShapeGet if available:
				for i := len(fn.Stmts) - 1; i >= 0; i-- {
					st := fn.Stmts[i]
					if st.Dst == recv.varName && st.Op == opShapeMake {
						if v, ok := fn.ConstInts[st.Args[idx]]; ok {
							cv := v
							cInt = &cv
						}
						break
					}
				}
				return l.emitStmt(fn, "sg", outSh, cInt, anfStmt{Op: opShapeGet, SlotIdx: idx, Args: []string{recv.varName}}), nil
			}
		}
		if op == ast.OpAsTuple && len(args) == 0 && len(recv.shape.SlotShapes) >= 2 {
			k := len(recv.shape.SlotShapes)
			fields := make([]anfEnvVal, k)
			for i := 0; i < k; i++ {
				fields[i] = l.emitStmt(fn, "sg", recv.shape.SlotShapes[i], nil, anfStmt{Op: opShapeGet, SlotIdx: i, Args: []string{recv.varName}})
			}
			cur := fields[k-1]
			for i := k - 2; i >= 0; i-- {
				pSh := PairShape(fields[i].shape, cur.shape)
				pSh.TupleArity = k - i
				cur = l.emitStmt(fn, "pr", pSh, nil, anfStmt{
					Op:   opPairMake,
					Args: []string{fields[i].varName, cur.varName},
				})
			}
			return cur, nil
		}
		if (op == ast.OpEq || op == ast.OpNe) && effSel != "" {
			recvType := recv.shape.ReceiverTypeName()
			if md, ok := l.corpus.LookupInstanceMethod(recvType, effSel); ok {
				callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
				if rErr != nil {
					return anfEnvVal{}, rErr
				}
				mEnv := make(map[string]anfEnvVal, len(md.Params))
				for i, p := range md.Params {
					mEnv[p] = callArgs[i]
				}
				return l.lowerBody(fn, md.Body, mEnv, true, recv)
			}
		}
	}

	// 3. Built-in `.lam` primitives
	if op != ast.OpNone {
		if handled, res, primErr := l.tryLowerPrimitive(fn, recv, op, args); handled {
			return res, primErr
		}
	}

	// 4. User instance methods — inlined directly!
	recvType := recv.shape.ReceiverTypeName()
	if effSel != "" {
		if md, ok := l.corpus.LookupInstanceMethod(recvType, effSel); ok {
			callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
			if rErr != nil {
				return anfEnvVal{}, rErr
			}
			mEnv := make(map[string]anfEnvVal, len(md.Params))
			for i, p := range md.Params {
				mEnv[p] = callArgs[i]
			}
			return l.lowerBody(fn, md.Body, mEnv, true, recv)
		}
	}

	return anfEnvVal{}, formatUnknownMemberDiag("grad", dialect, l.corpus != nil && l.corpus.IsLay, recvType, recv.shape.String(), e)
}

func (l *anfLowerer) lowerTupleProj(fn *anfFunc, recv anfEnvVal, idx int) (anfEnvVal, error) {
	if _, err := ProjectTupleShape(recv.shape, idx); err != nil {
		return anfEnvVal{}, err
	}
	arity := EffectiveTupleArity(recv.shape)
	cur := recv
	for step := 1; step < idx; step++ {
		r := l.emitStmt(fn, "tr", *cur.shape.Right, nil, anfStmt{Op: opPairRight, Args: []string{cur.varName}})
		r.constInt = l.lookupPairConstInt(fn, cur.varName, false)
		if r.constInt != nil {
			fn.ConstInts[r.varName] = *r.constInt
		}
		cur = r
	}
	if idx < arity {
		le := l.emitStmt(fn, "tl", *cur.shape.Left, nil, anfStmt{Op: opPairLeft, Args: []string{cur.varName}})
		le.constInt = l.lookupPairConstInt(fn, cur.varName, true)
		if le.constInt != nil {
			fn.ConstInts[le.varName] = *le.constInt
		}
		return le, nil
	}
	return cur, nil
}

func (l *anfLowerer) lowerArrLit(fn *anfFunc, args []anfEnvVal) (anfEnvVal, error) {
	dialect := corpusDialect(l.corpus)
	opName := ast.OpArrLit.Format(dialect)
	if len(args) == 0 {
		return anfEnvVal{}, fmt.Errorf("%s: array literal requires at least 1 element", opName)
	}
	if args[0].isQuot {
		return anfEnvVal{}, fmt.Errorf("%s: array literal cannot contain block closures", opName)
	}
	elemShape := args[0].shape
	for i := 1; i < len(args); i++ {
		if args[i].isQuot {
			return anfEnvVal{}, fmt.Errorf("%s: array literal cannot contain block closures", opName)
		}
		u, ok := UnifyShapes(elemShape, args[i].shape)
		if !ok {
			return anfEnvVal{}, fmt.Errorf("%s: heterogeneous element at %d: expected %s, got %s",
				opName, i, elemShape.String(), args[i].shape.String())
		}
		elemShape = u
	}
	elemShape = DefaultConcreteShape(elemShape)
	n := len(args)
	capVars := make([]string, n)
	for i, a := range args {
		ca, err := l.coerceANFVal(fn, a, elemShape)
		if err != nil {
			return anfEnvVal{}, err
		}
		capVars[i] = ca.varName
	}
	kn := l.emitStmt(fn, "k", ScalarShape(KindInt), &n, anfStmt{Op: opLitInt, IntVal: int64(n)})
	io := l.emitStmt(fn, "io", ArrayShape(n, ScalarShape(KindInt)), nil, anfStmt{
		Op:    opUnary,
		Prim:  ast.OpIota,
		Start: n,
		Args:  []string{kn.varName},
	})

	subFn := &anfFunc{
		VarShapes: map[string]Shape{},
		ConstInts: map[string]int{},
	}
	l.nextVar++
	idxName := fmt.Sprintf("ali_%d", l.nextVar)
	subFn.Params = append(subFn.Params, anfParam{Name: idxName, Shape: ScalarShape(KindInt), Active: false})
	subFn.VarShapes[idxName] = ScalarShape(KindInt)

	subCaps := make([]string, n)
	elHasFloat := shapeHasFloat(elemShape)
	for i := 0; i < n; i++ {
		l.nextVar++
		cn := fmt.Sprintf("alc_%d_%d", i, l.nextVar)
		subFn.Params = append(subFn.Params, anfParam{Name: cn, Shape: elemShape, Active: elHasFloat})
		subFn.VarShapes[cn] = elemShape
		subCaps[i] = cn
	}

	cur := subCaps[n-1]
	elHasArr := shapeHasArray(elemShape)
	for i := n - 2; i >= 0; i-- {
		iv := i
		ki := l.emitStmt(subFn, "k", ScalarShape(KindInt), &iv, anfStmt{Op: opLitInt, IntVal: int64(i)})
		cmp := l.emitStmt(subFn, "b", ScalarShape(KindBool), nil, anfStmt{
			Op:   opBinary,
			Prim: ast.OpEq,
			Args: []string{idxName, ki.varName},
		})
		if !elHasArr {
			sel := l.emitStmt(subFn, "als", elemShape, nil, anfStmt{
				Op:   opSelect,
				Args: []string{cmp.varName, subCaps[i], cur},
			})
			cur = sel.varName
		} else {
			mkArm := func(pickFirst bool) *anfFunc {
				arm := &anfFunc{VarShapes: map[string]Shape{}, ConstInts: map[string]int{}, OutShape: elemShape}
				l.nextVar++
				p0 := fmt.Sprintf("brc_0_%d", l.nextVar)
				l.nextVar++
				p1 := fmt.Sprintf("brc_1_%d", l.nextVar)
				arm.Params = []anfParam{
					{Name: p0, Shape: elemShape, Active: elHasFloat},
					{Name: p1, Shape: elemShape, Active: elHasFloat},
				}
				arm.VarShapes[p0] = elemShape
				arm.VarShapes[p1] = elemShape
				if pickFirst {
					arm.Result = p0
				} else {
					arm.Result = p1
				}
				return arm
			}
			br := l.emitStmt(subFn, "alb", elemShape, nil, anfStmt{
				Op:       opBranch,
				Args:     []string{cmp.varName},
				Captures: []string{subCaps[i], cur},
				SubFn1:   mkArm(true),
				SubFn2:   mkArm(false),
			})
			cur = br.varName
		}
	}
	subFn.Result = cur
	subFn.OutShape = elemShape
	sanitizeANFShapes(subFn)
	return l.emitStmt(fn, "arr", ArrayShape(n, elemShape), nil, anfStmt{
		Op:       opMap,
		Args:     []string{io.varName},
		Captures: capVars,
		SubFn1:   subFn,
	}), nil
}

func (l *anfLowerer) tryLowerPrimitive(fn *anfFunc, recv anfEnvVal, op ast.PrimOp, args []anfEnvVal) (bool, anfEnvVal, error) {
	dialect := corpusDialect(l.corpus)
	opName := op.FormatWithArity(dialect, len(args))
	if (op == ast.OpToF32 || op == ast.OpToF64) && len(args) == 0 {
		outSh, err := CastShapeFloatPrecDialect(dialect, l.shapes, recv.shape, op == ast.OpToF64, true)
		if err != nil {
			return true, anfEnvVal{}, err
		}
		return true, l.emitStmt(fn, "pc", outSh, nil, anfStmt{Op: opUnary, Prim: op, Args: []string{recv.varName}}), nil
	}

	if IsFloatKind(recv.shape.Kind) || recv.shape.Kind == KindInt {
		switch op {
		case ast.OpAdd, ast.OpSub, ast.OpMul, ast.OpDiv:
			b := args[0]
			if b.isQuot || (!IsFloatKind(b.shape.Kind) && b.shape.Kind != KindInt) {
				return true, anfEnvVal{}, fmt.Errorf("%s",
					ast.FormatScalarShapeArithDiag(dialect, recv.shape.ReceiverTypeName(), op, b.shape.String()))
			}
			isInt, fk, _, _, err := resolveBinaryNumericKind(dialect, recv.shape.Kind, b.shape.Kind, op)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			if isInt {
				var cInt *int
				if recv.constInt != nil && b.constInt != nil && op != ast.OpDiv {
					var rv int
					switch op {
					case ast.OpAdd:
						rv = *recv.constInt + *b.constInt
					case ast.OpSub:
						rv = *recv.constInt - *b.constInt
					case ast.OpMul:
						rv = *recv.constInt * *b.constInt
					}
					cInt = &rv
				}
				return true, l.emitStmt(fn, "v", ScalarShape(KindInt), cInt, anfStmt{Op: opBinary, Prim: op, Args: []string{recv.varName, b.varName}}), nil
			}
			aEv, bEv := recv, b
			if fk != KindFloatLit {
				if aEv.shape.Kind == KindFloatLit {
					aEv, err = l.coerceANFVal(fn, aEv, ScalarShape(fk))
					if err != nil {
						return true, anfEnvVal{}, err
					}
				}
				if bEv.shape.Kind == KindFloatLit {
					bEv, err = l.coerceANFVal(fn, bEv, ScalarShape(fk))
					if err != nil {
						return true, anfEnvVal{}, err
					}
				}
			}
			return true, l.emitStmt(fn, "v", ScalarShape(fk), nil, anfStmt{Op: opBinary, Prim: op, Args: []string{aEv.varName, bEv.varName}}), nil

		case ast.OpMod:
			b := args[0]
			if recv.shape.Kind != KindInt || b.shape.Kind != KindInt {
				return true, anfEnvVal{}, fmt.Errorf("%% expects i32 operands")
			}
			return true, l.emitStmt(fn, "v", ScalarShape(KindInt), nil, anfStmt{Op: opBinary, Prim: ast.OpMod, Args: []string{recv.varName, b.varName}}), nil

		case ast.OpNeg:
			var cInt *int
			var cFlt *float64
			if recv.shape.Kind == KindInt && recv.constInt != nil {
				rv := -(*recv.constInt)
				cInt = &rv
			} else if recv.shape.Kind == KindFloatLit && recv.constFloat != nil {
				fv := -(*recv.constFloat)
				cFlt = &fv
			}
			ev := l.emitStmt(fn, "v", recv.shape, cInt, anfStmt{Op: opUnary, Prim: ast.OpNeg, Args: []string{recv.varName}})
			ev.constFloat = cFlt
			return true, ev, nil

		case ast.OpSin, ast.OpCos, ast.OpExp, ast.OpSqrt, ast.OpLn, ast.OpRsqrt:
			fk, _, _ := unaryFloatKindAndCost(recv.shape.Kind)
			return true, l.emitStmt(fn, "v", ScalarShape(fk), nil, anfStmt{Op: opUnary, Prim: op, Args: []string{recv.varName}}), nil

		case ast.OpFloorI32, ast.OpToI32:
			if recv.shape.Kind == KindInt {
				return true, recv, nil
			}
			return true, l.emitStmt(fn, "i", ScalarShape(KindInt), nil, anfStmt{Op: opUnary, Prim: op, Args: []string{recv.varName}}), nil

		case ast.OpAtan2:
			b := args[0]
			if b.isQuot || (!IsFloatKind(b.shape.Kind) && b.shape.Kind != KindInt) {
				return true, anfEnvVal{}, fmt.Errorf("atan2 expects numeric right-hand operand")
			}
			fk := KindFloatLit
			if recv.shape.Kind != KindInt || b.shape.Kind != KindInt {
				var err error
				_, fk, _, _, err = resolveBinaryNumericKind(dialect, recv.shape.Kind, b.shape.Kind, ast.OpAtan2)
				if err != nil {
					return true, anfEnvVal{}, err
				}
			}
			coerceAtan2Op := func(ev anfEnvVal) (anfEnvVal, error) {
				if ev.shape.Kind == KindInt {
					if fk == KindFloatLit && ev.constInt != nil {
						fv := float64(*ev.constInt)
						out := l.emitStmt(fn, "kf", ScalarShape(KindFloatLit), nil, anfStmt{Op: opLitFloat, FloatVal: fv})
						out.constFloat = &fv
						return out, nil
					}
					if fk == KindFloat64 {
						return l.emitStmt(fn, "ic", ScalarShape(KindFloat64), nil, anfStmt{Op: opUnary, Prim: ast.OpToF64, Args: []string{ev.varName}}), nil
					}
					return l.emitStmt(fn, "ic", ScalarShape(KindFloat), nil, anfStmt{Op: opUnary, Prim: ast.OpToF32, Args: []string{ev.varName}}), nil
				}
				if fk != KindFloatLit && ev.shape.Kind == KindFloatLit {
					return l.coerceANFVal(fn, ev, ScalarShape(fk))
				}
				return ev, nil
			}
			aEv, err := coerceAtan2Op(recv)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			bEv, err := coerceAtan2Op(b)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			if fk == KindFloatLit && (aEv.shape.Kind == KindFloat || bEv.shape.Kind == KindFloat) {
				fk = KindFloat
				if aEv.shape.Kind == KindFloatLit {
					aEv, err = l.coerceANFVal(fn, aEv, ScalarShape(KindFloat))
					if err != nil {
						return true, anfEnvVal{}, err
					}
				}
				if bEv.shape.Kind == KindFloatLit {
					bEv, err = l.coerceANFVal(fn, bEv, ScalarShape(KindFloat))
					if err != nil {
						return true, anfEnvVal{}, err
					}
				}
			}
			return true, l.emitStmt(fn, "v", ScalarShape(fk), nil, anfStmt{Op: opBinary, Prim: ast.OpAtan2, Args: []string{aEv.varName, bEv.varName}}), nil

		case ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe:
			b := args[0]
			if b.isQuot || (!IsFloatKind(b.shape.Kind) && b.shape.Kind != KindInt) {
				return true, anfEnvVal{}, fmt.Errorf("%s expects numeric right-hand operand", opName)
			}
			isInt, fk, _, _, err := resolveBinaryNumericKind(dialect, recv.shape.Kind, b.shape.Kind, op)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			aEv, bEv := recv, b
			if !isInt && fk != KindFloatLit {
				if aEv.shape.Kind == KindFloatLit {
					aEv, err = l.coerceANFVal(fn, aEv, ScalarShape(fk))
					if err != nil {
						return true, anfEnvVal{}, err
					}
				}
				if bEv.shape.Kind == KindFloatLit {
					bEv, err = l.coerceANFVal(fn, bEv, ScalarShape(fk))
					if err != nil {
						return true, anfEnvVal{}, err
					}
				}
			}
			return true, l.emitStmt(fn, "b", ScalarShape(KindBool), nil, anfStmt{Op: opBinary, Prim: op, Args: []string{aEv.varName, bEv.varName}}), nil

		case ast.OpIota:
			if recv.shape.Kind != KindInt || recv.constInt == nil || *recv.constInt < 1 {
				return true, anfEnvVal{}, fmt.Errorf("%s: length must be a positive compile-time integer constant", opName)
			}
			n := *recv.constInt
			return true, l.emitStmt(fn, "io", ArrayShape(n, ScalarShape(KindInt)), nil, anfStmt{
				Op:    opUnary,
				Prim:  ast.OpIota,
				Start: n,
				Args:  []string{recv.varName},
			}), nil
		}
	}

	if recv.shape.Kind == KindBool {
		switch op {
		case ast.OpEq, ast.OpNe, ast.OpAnd, ast.OpOr:
			b := args[0]
			if b.shape.Kind != KindBool {
				return true, anfEnvVal{}, fmt.Errorf("%s on Bool expects Bool", opName)
			}
			return true, l.emitStmt(fn, "b", ScalarShape(KindBool), nil, anfStmt{Op: opBinary, Prim: op, Args: []string{recv.varName, b.varName}}), nil
		case ast.OpNot:
			return true, l.emitStmt(fn, "b", ScalarShape(KindBool), nil, anfStmt{Op: opUnary, Prim: ast.OpNot, Args: []string{recv.varName}}), nil
		case ast.OpSelect:
			tV, fV := args[0], args[1]
			if tV.isQuot || fV.isQuot {
				return true, anfEnvVal{}, fmt.Errorf("%s cannot select over blocks", opName)
			}
			if shapeHasArray(tV.shape) || shapeHasArray(fV.shape) {
				return true, anfEnvVal{}, fmt.Errorf("%s: non-register types %s vs %s", opName, tV.shape.String(), fV.shape.String())
			}
			outSh, ok := unifySelectShapes(tV.shape, fV.shape)
			if !ok {
				return true, anfEnvVal{}, fmt.Errorf("%s: mismatched types %s vs %s", opName, tV.shape.String(), fV.shape.String())
			}
			var err error
			if tV.shape.Kind != KindInt {
				tV, err = l.coerceANFVal(fn, tV, outSh)
				if err != nil {
					return true, anfEnvVal{}, err
				}
			}
			if fV.shape.Kind != KindInt {
				fV, err = l.coerceANFVal(fn, fV, outSh)
				if err != nil {
					return true, anfEnvVal{}, err
				}
			}
			return true, l.emitStmt(fn, "sel", outSh, nil, anfStmt{Op: opSelect, Args: []string{recv.varName, tV.varName, fV.varName}}), nil

		case ast.OpIf:
			tQ, fQ := args[0], args[1]
			if !tQ.isQuot || !fQ.isQuot || len(tQ.quotParams) != 0 || len(fQ.quotParams) != 0 {
				return true, anfEnvVal{}, fmt.Errorf("%s expects two 0-parameter blocks", opName)
			}
			// Merge union of captured variables across both arms so TrueFn and FalseFn share the exact same parameter list!
			mergedQ1, mergedQ2, capVars, err := l.lowerBranchArms(fn, tQ, fQ)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			var outSh Shape
			if (IsFloatKind(mergedQ1.OutShape.Kind) || mergedQ1.OutShape.Kind == KindInt) &&
				(IsFloatKind(mergedQ2.OutShape.Kind) || mergedQ2.OutShape.Kind == KindInt) &&
				(mergedQ1.OutShape.Kind == KindInt || mergedQ2.OutShape.Kind == KindInt) &&
				mergedQ1.OutShape.Kind != mergedQ2.OutShape.Kind {
				_, fk, _, _, err := resolveBinaryNumericKind(dialect, mergedQ1.OutShape.Kind, mergedQ2.OutShape.Kind, ast.OpIf)
				if err != nil {
					return true, anfEnvVal{}, err
				}
				outSh = ScalarShape(fk)
			} else {
				u, ok := UnifyShapes(mergedQ1.OutShape, mergedQ2.OutShape)
				if !ok {
					return true, anfEnvVal{}, fmt.Errorf("%s: arm type mismatch %s vs %s", opName, mergedQ1.OutShape.String(), mergedQ2.OutShape.String())
				}
				outSh = u
			}
			if !mergedQ1.OutShape.Equal(outSh) && mergedQ1.OutShape.Kind != KindInt {
				rc1, err := l.coerceANFVal(mergedQ1, anfEnvVal{varName: mergedQ1.Result, shape: mergedQ1.OutShape}, outSh)
				if err != nil {
					return true, anfEnvVal{}, err
				}
				mergedQ1.Result = rc1.varName
				mergedQ1.OutShape = outSh
			}
			if !mergedQ2.OutShape.Equal(outSh) && mergedQ2.OutShape.Kind != KindInt {
				rc2, err := l.coerceANFVal(mergedQ2, anfEnvVal{varName: mergedQ2.Result, shape: mergedQ2.OutShape}, outSh)
				if err != nil {
					return true, anfEnvVal{}, err
				}
				mergedQ2.Result = rc2.varName
				mergedQ2.OutShape = outSh
			}
			return true, l.emitStmt(fn, "br", outSh, nil, anfStmt{
				Op:       opBranch,
				Args:     []string{recv.varName},
				Captures: capVars,
				SubFn1:   mergedQ1,
				SubFn2:   mergedQ2,
			}), nil
		}
	}

	if recv.shape.Kind == KindArray {
		switch op {
		case ast.OpSize:
			var cInt *int
			if recv.shape.ArrayLen > 0 {
				n := recv.shape.ArrayLen
				cInt = &n
			}
			return true, l.emitStmt(fn, "len", ScalarShape(KindInt), cInt, anfStmt{Op: opUnary, Prim: ast.OpSize, Args: []string{recv.varName}}), nil

		case ast.OpAt:
			idx := args[0]
			if idx.shape.Kind != KindInt {
				return true, anfEnvVal{}, fmt.Errorf("%s expected i32 index", opName)
			}
			return true, l.emitStmt(fn, "at", *recv.shape.Elem, nil, anfStmt{Op: opViewAt, Args: []string{recv.varName, idx.varName}}), nil

		case ast.OpRotate:
			k := args[0]
			if k.shape.Kind != KindInt {
				return true, anfEnvVal{}, fmt.Errorf("%s expected i32 offset", opName)
			}
			return true, l.emitStmt(fn, "rot", recv.shape, nil, anfStmt{Op: opViewRotate, Args: []string{recv.varName, k.varName}}), nil

		case ast.OpSlice:
			s, d := args[0], args[1]
			if s.shape.Kind != KindInt || d.shape.Kind != KindInt || s.constInt == nil || d.constInt == nil {
				return true, anfEnvVal{}, fmt.Errorf("%s: bounds must be compile-time integer constants", opName)
			}
			sv, dv := *s.constInt, *d.constInt
			if sv < 0 || dv < 0 {
				return true, anfEnvVal{}, fmt.Errorf("%s: negative bounds", opName)
			}
			var outSh Shape
			if recv.shape.ArrayLen > 0 {
				newLen := recv.shape.ArrayLen - sv - dv
				if newLen <= 0 {
					return true, anfEnvVal{}, fmt.Errorf("%s: invalid bounds %d, %d for length %d", opName, sv, dv, recv.shape.ArrayLen)
				}
				outSh = ArrayShape(newLen, *recv.shape.Elem)
			} else {
				outSh = SymbolicArrayShape(canonicalSlicedDimSym(recv.shape.DimSym, sv+dv), *recv.shape.Elem)
			}
			return true, l.emitStmt(fn, "sl", outSh, nil, anfStmt{
				Op:       opViewSlice,
				Start:    sv,
				DropLast: dv,
				Args:     []string{recv.varName},
			}), nil

		case ast.OpUpdated:
			idx, newVal := args[0], args[1]
			if idx.shape.Kind != KindInt {
				return true, anfEnvVal{}, fmt.Errorf("%s expected i32 index", opName)
			}
			uElem, ok := UnifyShapes(*recv.shape.Elem, newVal.shape)
			if !ok {
				return true, anfEnvVal{}, fmt.Errorf("%s: value type %s incompatible with array element %s",
					opName, newVal.shape.String(), recv.shape.Elem.String())
			}
			var outSh Shape
			if recv.shape.ArrayLen > 0 {
				outSh = ArrayShape(recv.shape.ArrayLen, uElem)
			} else {
				outSh = SymbolicArrayShape(recv.shape.DimSym, uElem)
			}
			recvC, err := l.coerceANFVal(fn, recv, outSh)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			valC, err := l.coerceANFVal(fn, newVal, uElem)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			return true, l.emitStmt(fn, "upd", outSh, nil, anfStmt{
				Op:   opViewUpdated,
				Args: []string{recvC.varName, idx.varName, valC.varName},
			}), nil

		case ast.OpShift3D:
			dims, delta := args[0], args[1]
			i3Sh := TupleShape([]Shape{ScalarShape(KindInt), ScalarShape(KindInt), ScalarShape(KindInt)})
			if !dims.shape.Equal(i3Sh) || !delta.shape.Equal(i3Sh) {
				return true, anfEnvVal{}, fmt.Errorf("%s: dims and delta must be { i32. i32. i32 }", opName)
			}
			return true, l.emitStmt(fn, "sh3", recv.shape, nil, anfStmt{
				Op:   opViewShift3D,
				Args: []string{recv.varName, dims.varName, delta.varName},
			}), nil

		case ast.OpZip:
			other := args[0]
			if other.shape.Kind != KindArray || recv.shape.ArrayLen != other.shape.ArrayLen || recv.shape.DimSym != other.shape.DimSym {
				return true, anfEnvVal{}, fmt.Errorf("%s: expected two equal-length arrays, got %s and %s",
					opName, recv.shape.String(), other.shape.String())
			}
			elA, elB := *recv.shape.Elem, *other.shape.Elem
			pSh := TupleShape([]Shape{elA, elB})
			pairFn := &anfFunc{
				VarShapes: map[string]Shape{},
				ConstInts: map[string]int{},
			}
			l.nextVar++
			pa := fmt.Sprintf("zpa_%d", l.nextVar)
			l.nextVar++
			pb := fmt.Sprintf("zpb_%d", l.nextVar)
			pairFn.Params = []anfParam{
				{Name: pa, Shape: elA, Active: shapeHasFloat(elA)},
				{Name: pb, Shape: elB, Active: shapeHasFloat(elB)},
			}
			pairFn.VarShapes[pa] = elA
			pairFn.VarShapes[pb] = elB
			pr := l.emitStmt(pairFn, "pr", pSh, nil, anfStmt{Op: opPairMake, Args: []string{pa, pb}})
			pairFn.Result = pr.varName
			pairFn.OutShape = pSh
			sanitizeANFShapes(pairFn)
			var outSh Shape
			if recv.shape.ArrayLen > 0 {
				outSh = ArrayShape(recv.shape.ArrayLen, pSh)
			} else {
				outSh = SymbolicArrayShape(recv.shape.DimSym, pSh)
			}
			return true, l.emitStmt(fn, "zp", outSh, nil, anfStmt{
				Op:     opZip,
				Args:   []string{recv.varName, other.varName},
				SubFn1: pairFn,
			}), nil

		case ast.OpMap:
			elemFn, capVars, err := l.lowerClosureToSubFunc(fn, args[0], []Shape{*recv.shape.Elem}, []bool{true}, opName)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			var outSh Shape
			if recv.shape.ArrayLen > 0 {
				outSh = ArrayShape(recv.shape.ArrayLen, elemFn.OutShape)
			} else {
				outSh = SymbolicArrayShape(recv.shape.DimSym, elemFn.OutShape)
			}
			return true, l.emitStmt(fn, "mp", outSh, nil, anfStmt{
				Op:       opMap,
				Args:     []string{recv.varName},
				Captures: capVars,
				SubFn1:   elemFn,
			}), nil

		case ast.OpWithMap:
			other := args[0]
			if other.shape.Kind != KindArray || recv.shape.ArrayLen != other.shape.ArrayLen || recv.shape.DimSym != other.shape.DimSym {
				return true, anfEnvVal{}, fmt.Errorf("%s: expected two equal-length arrays, got %s and %s",
					opName, recv.shape.String(), other.shape.String())
			}
			pairFn, capVars, err := l.lowerClosureToSubFunc(fn, args[1], []Shape{*recv.shape.Elem, *other.shape.Elem}, []bool{true, true}, opName)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			var outSh Shape
			if recv.shape.ArrayLen > 0 {
				outSh = ArrayShape(recv.shape.ArrayLen, pairFn.OutShape)
			} else {
				outSh = SymbolicArrayShape(recv.shape.DimSym, pairFn.OutShape)
			}
			return true, l.emitStmt(fn, "zp", outSh, nil, anfStmt{
				Op:       opZip,
				Args:     []string{recv.varName, other.varName},
				Captures: capVars,
				SubFn1:   pairFn,
			}), nil

		case ast.OpFoldLeft:
			initV := args[0]
			if initV.isQuot {
				return true, anfEnvVal{}, fmt.Errorf("%s: accumulator cannot be a block", opName)
			}
			elSh := *recv.shape.Elem
			stepFn, capVars, err := l.lowerClosureToSubFunc(fn, args[1], []Shape{initV.shape, elSh}, []bool{true, true}, opName)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			uAcc, ok := UnifyShapes(initV.shape, stepFn.OutShape)
			if !ok {
				return true, anfEnvVal{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
					opName, initV.shape.String(), stepFn.OutShape.String())
			}
			accShape := DefaultConcreteShape(uAcc)
			initV, err = l.coerceANFVal(fn, initV, accShape)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			if !stepFn.Params[0].Shape.Equal(accShape) {
				stepFn, capVars, err = l.lowerClosureToSubFunc(fn, args[1], []Shape{accShape, elSh}, []bool{true, true}, opName)
				if err != nil {
					return true, anfEnvVal{}, err
				}
			}
			if !stepFn.OutShape.Equal(accShape) {
				u2, ok2 := UnifyShapes(accShape, stepFn.OutShape)
				if !ok2 || !u2.Equal(accShape) {
					return true, anfEnvVal{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
						opName, accShape.String(), stepFn.OutShape.String())
				}
				rc, err := l.coerceANFVal(stepFn, anfEnvVal{varName: stepFn.Result, shape: stepFn.OutShape}, accShape)
				if err != nil {
					return true, anfEnvVal{}, err
				}
				stepFn.Result = rc.varName
				stepFn.OutShape = accShape
			}
			sanitizeANFShapes(stepFn)
			return true, l.emitStmt(fn, "red", accShape, nil, anfStmt{
				Op:       opReduce,
				Args:     []string{recv.varName, initV.varName},
				Captures: capVars,
				SubFn1:   stepFn,
			}), nil

		case ast.OpScan:
			initV := args[0]
			if initV.isQuot {
				return true, anfEnvVal{}, fmt.Errorf("%s: accumulator cannot be a block", opName)
			}
			elSh := *recv.shape.Elem
			stepFn, capVars, err := l.lowerClosureToSubFunc(fn, args[1], []Shape{initV.shape, elSh}, []bool{true, true}, opName)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			uAcc, ok := UnifyShapes(initV.shape, stepFn.OutShape)
			if !ok {
				return true, anfEnvVal{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
					opName, initV.shape.String(), stepFn.OutShape.String())
			}
			accShape := DefaultConcreteShape(uAcc)
			initV, err = l.coerceANFVal(fn, initV, accShape)
			if err != nil {
				return true, anfEnvVal{}, err
			}
			if !stepFn.Params[0].Shape.Equal(accShape) {
				stepFn, capVars, err = l.lowerClosureToSubFunc(fn, args[1], []Shape{accShape, elSh}, []bool{true, true}, opName)
				if err != nil {
					return true, anfEnvVal{}, err
				}
			}
			if !stepFn.OutShape.Equal(accShape) {
				u2, ok2 := UnifyShapes(accShape, stepFn.OutShape)
				if !ok2 || !u2.Equal(accShape) {
					return true, anfEnvVal{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
						opName, accShape.String(), stepFn.OutShape.String())
				}
				rc, err := l.coerceANFVal(stepFn, anfEnvVal{varName: stepFn.Result, shape: stepFn.OutShape}, accShape)
				if err != nil {
					return true, anfEnvVal{}, err
				}
				stepFn.Result = rc.varName
				stepFn.OutShape = accShape
			}
			sanitizeANFShapes(stepFn)
			var outSh Shape
			if recv.shape.ArrayLen > 0 {
				outSh = ArrayShape(recv.shape.ArrayLen, accShape)
			} else {
				outSh = SymbolicArrayShape(recv.shape.DimSym, accShape)
			}
			return true, l.emitStmt(fn, "sc", outSh, nil, anfStmt{
				Op:       opScan,
				Args:     []string{recv.varName, initV.varName},
				Captures: capVars,
				SubFn1:   stepFn,
			}), nil
		}
	}

	if op == ast.OpSolves && len(args) == 2 {
		res, err := l.lowerSolves(fn, recv, args[0], args[1])
		return true, res, err
	}

	if (op == ast.OpEq || op == ast.OpNe) && len(args) == 1 && (recv.shape.Kind == KindPair || recv.shape.Kind == KindShape) {
		res, err := l.lowerStructuralEq(fn, recv, args[0], op == ast.OpNe)
		return true, res, err
	}

	return false, anfEnvVal{}, nil
}

func (l *anfLowerer) lowerShapeCopy(fn *anfFunc, recv anfEnvVal, fields []string, vals []anfEnvVal) (anfEnvVal, error) {
	sd, ok := l.shapes[recv.shape.ShapeName]
	if !ok {
		return anfEnvVal{}, fmt.Errorf("grad: unknown shape %q", recv.shape.ShapeName)
	}
	nextFields := make([]anfEnvVal, len(sd.Slots))
	for i := range sd.Slots {
		nextFields[i] = l.emitStmt(fn, "sg", recv.shape.SlotShapes[i], nil, anfStmt{
			Op:      opShapeGet,
			SlotIdx: i,
			Args:    []string{recv.varName},
		})
	}
	for i, kw := range fields {
		idx := recv.shape.SlotIndex(kw)
		if idx < 0 {
			return anfEnvVal{}, fmt.Errorf("case class %s has no field %q in .copy(...)", sd.Name, kw)
		}
		nextFields[idx] = vals[i]
	}
	return l.lowerShapeMake(fn, sd.Name, nextFields)
}

func (l *anfLowerer) lowerSolves(fn *anfFunc, xVal, tolVal, qVal anfEnvVal) (anfEnvVal, error) {
	dialect := corpusDialect(l.corpus)
	opName := ast.OpSolves.Format(dialect)
	var capShapes []Shape
	for _, cv := range qVal.quotCapt {
		capShapes = append(capShapes, cv.shape)
	}
	if qVal.quotHasSelf && qVal.quotSelf != nil {
		capShapes = append(capShapes, qVal.quotSelf.shape)
	}
	fk, _, unifiedX, err := ValidateSolvesShape(dialect, xVal.shape, tolVal.shape, true, capShapes...)
	if err != nil {
		return anfEnvVal{}, err
	}
	xCoerced, err := l.coerceANFVal(fn, xVal, unifiedX)
	if err != nil {
		return anfEnvVal{}, err
	}
	tolCoerced, err := l.coerceANFVal(fn, tolVal, ScalarShape(fk))
	if err != nil {
		return anfEnvVal{}, err
	}
	resFn, capVars, err := l.lowerClosureToSubFunc(fn, qVal, []Shape{unifiedX}, []bool{true}, opName)
	if err != nil {
		return anfEnvVal{}, err
	}
	if err := CheckSolvesResidualShape(dialect, unifiedX, resFn.OutShape); err != nil {
		return anfEnvVal{}, err
	}
	if !resFn.OutShape.Equal(unifiedX) {
		rc, err := l.coerceANFVal(resFn, anfEnvVal{varName: resFn.Result, shape: resFn.OutShape}, unifiedX)
		if err != nil {
			return anfEnvVal{}, err
		}
		resFn.Result = rc.varName
		resFn.OutShape = unifiedX
	}
	sanitizeANFShapes(resFn)
	return l.emitStmt(fn, "slv", unifiedX, nil, anfStmt{
		Op:       opSolves,
		Args:     []string{xCoerced.varName, tolCoerced.varName},
		Captures: capVars,
		SubFn1:   resFn,
	}), nil
}

func (l *anfLowerer) lowerStructuralEq(fn *anfFunc, lhs, rhs anfEnvVal, isNe bool) (anfEnvVal, error) {
	dialect := corpusDialect(l.corpus)
	op := ast.OpEq
	if isNe {
		op = ast.OpNe
	}
	opName := op.Format(dialect)
	u, ok := UnifyShapes(lhs.shape, rhs.shape)
	if !ok {
		return anfEnvVal{}, fmt.Errorf("%s: incompatible types %s and %s", opName, lhs.shape.String(), rhs.shape.String())
	}
	u = DefaultConcreteShape(u)
	lc, err := l.coerceANFVal(fn, lhs, u)
	if err != nil {
		return anfEnvVal{}, err
	}
	rc, err := l.coerceANFVal(fn, rhs, u)
	if err != nil {
		return anfEnvVal{}, err
	}
	var eqRec func(x, y anfEnvVal) (anfEnvVal, error)
	eqRec = func(x, y anfEnvVal) (anfEnvVal, error) {
		switch x.shape.Kind {
		case KindInt, KindBool, KindFloat, KindFloat64:
			_, res, err := l.tryLowerPrimitive(fn, x, ast.OpEq, []anfEnvVal{y})
			return res, err
		case KindPair:
			xl := l.emitStmt(fn, "pl", *x.shape.Left, nil, anfStmt{Op: opPairLeft, Args: []string{x.varName}})
			xr := l.emitStmt(fn, "pr", *x.shape.Right, nil, anfStmt{Op: opPairRight, Args: []string{x.varName}})
			yl := l.emitStmt(fn, "pl", *y.shape.Left, nil, anfStmt{Op: opPairLeft, Args: []string{y.varName}})
			yr := l.emitStmt(fn, "pr", *y.shape.Right, nil, anfStmt{Op: opPairRight, Args: []string{y.varName}})
			lEq, err := eqRec(xl, yl)
			if err != nil {
				return anfEnvVal{}, err
			}
			rEq, err := eqRec(xr, yr)
			if err != nil {
				return anfEnvVal{}, err
			}
			_, both, err := l.tryLowerPrimitive(fn, lEq, ast.OpAnd, []anfEnvVal{rEq})
			return both, err
		case KindShape:
			var cur anfEnvVal
			for i, slSh := range x.shape.SlotShapes {
				xf := l.emitStmt(fn, "sg", slSh, nil, anfStmt{Op: opShapeGet, SlotIdx: i, Args: []string{x.varName}})
				yf := l.emitStmt(fn, "sg", slSh, nil, anfStmt{Op: opShapeGet, SlotIdx: i, Args: []string{y.varName}})
				fEq, err := eqRec(xf, yf)
				if err != nil {
					return anfEnvVal{}, err
				}
				if i == 0 {
					cur = fEq
				} else {
					_, cur, err = l.tryLowerPrimitive(fn, cur, ast.OpAnd, []anfEnvVal{fEq})
					if err != nil {
						return anfEnvVal{}, err
					}
				}
			}
			return cur, nil
		default:
			return anfEnvVal{}, fmt.Errorf("%s is not supported on %s", opName, x.shape.String())
		}
	}
	eqEv, err := eqRec(lc, rc)
	if err != nil {
		return anfEnvVal{}, err
	}
	if isNe {
		_, neEv, err := l.tryLowerPrimitive(fn, eqEv, ast.OpNot, nil)
		return neEv, err
	}
	return eqEv, nil
}

func (l *anfLowerer) lowerBranchArms(parentFn *anfFunc, tQ, fQ anfEnvVal) (*anfFunc, *anfFunc, []string, error) {
	// Union all data captures (by parent variable name) across tQ and fQ so both arms share identical Params!
	parentVarSet := map[string]Shape{}
	var orderedParentVars []string
	addParent := func(vn string, sh Shape) {
		if vn == "" {
			return
		}
		if _, ok := parentVarSet[vn]; !ok {
			parentVarSet[vn] = sh
			orderedParentVars = append(orderedParentVars, vn)
		}
	}
	collectQuotParentDataVars(tQ, addParent)
	collectQuotParentDataVars(fQ, addParent)

	buildArm := func(q anfEnvVal) (*anfFunc, error) {
		subFn := &anfFunc{
			VarShapes: map[string]Shape{},
			ConstInts: map[string]int{},
		}
		pVarToSub := map[string]anfEnvVal{}
		for i, pvn := range orderedParentVars {
			l.nextVar++
			svn := fmt.Sprintf("brc_%d_%d", i, l.nextVar)
			sh := parentVarSet[pvn]
			subFn.Params = append(subFn.Params, anfParam{Name: svn, Shape: sh, Active: shapeHasFloat(sh)})
			subFn.VarShapes[svn] = sh
			var cInt *int
			if ci, ok := parentFn.ConstInts[pvn]; ok {
				v := ci
				cInt = &v
				subFn.ConstInts[svn] = v
			}
			pVarToSub[pvn] = anfEnvVal{varName: svn, shape: sh, constInt: cInt}
		}
		remappedQ := remapQuotDataVars(q, pVarToSub)
		subEnv := map[string]anfEnvVal{}
		for k, cv := range remappedQ.quotCapt {
			subEnv[k] = cv
		}
		var subSelf anfEnvVal
		subHasSelf := false
		if remappedQ.quotHasSelf && remappedQ.quotSelf != nil {
			if remappedQ.quotSelf.isQuot || bodyUsesSelf(remappedQ.quotBody) {
				subHasSelf = true
				subSelf = *remappedQ.quotSelf
			}
		}
		res, err := l.lowerBody(subFn, remappedQ.quotBody, subEnv, subHasSelf, subSelf)
		if err != nil {
			return nil, err
		}
		if res.isQuot {
			return nil, fmt.Errorf("%s arm cannot return a block", ast.OpIf.Format(corpusDialect(l.corpus)))
		}
		subFn.Result = res.varName
		subFn.OutShape = res.shape
		return subFn, nil
	}

	tFn, err := buildArm(tQ)
	if err != nil {
		return nil, nil, nil, err
	}
	fFn, err := buildArm(fQ)
	if err != nil {
		return nil, nil, nil, err
	}
	return tFn, fFn, orderedParentVars, nil
}

// =============================================================================
// ANF Forward + Backward Reverse-Mode AD Compiler
// =============================================================================

// compiledAD holds the synthesized forward and backward AST builders for an `*anfFunc`.
type compiledAD struct {
	OutShape   Shape
	TapeShapes []Shape
	// For each `fn.Params[i]` with `ScatterCap == true`:
	// `ParamScatterCounts[i]` is the number of `(I32, Cot(Elem))` scatter pairs returned in `grads[i]`
	// (`0` => ZeroCot, `1` => Pair(I32, Cot(Elem)), `K > 1` => Arr[(I32, Cot(Elem)), K]).
	ParamScatterCounts  []int
	ParamScatterGuarded []bool
	// emitFwd emits primal + tape expressions into `g`, binding `paramExprs` to `fn.Params`.
	// Returns `(primalOutExpr, tapeSlotExprs)`.
	emitFwd func(g *astGen, paramExprs []ast.Expr) (ast.Expr, []ast.Expr, error)
	// emitBwd emits reverse cotangent accumulation into `g`, reading `tapeSlotExprs` and `dOutExpr`.
	// Returns `dParamExprs` (one per `fn.Params[i]`, with `CotShape(fn.Params[i].Shape)` when active else `ZeroCot`).
	emitBwd func(g *astGen, tapeSlotExprs []ast.Expr, dOutExpr ast.Expr, outerWitness map[string]ast.Expr) ([]ast.Expr, error)
}

func packTapeTupleShape(shapes []Shape) Shape {
	if len(shapes) == 0 {
		return ScalarShape(KindZeroCot)
	}
	if len(shapes) == 1 {
		return shapes[0]
	}
	cur := shapes[len(shapes)-1]
	for i := len(shapes) - 2; i >= 0; i-- {
		cur = PairShape(shapes[i], cur)
		cur.TupleArity = 2
	}
	return cur
}

func packTapeTupleExpr(exprs []ast.Expr) ast.Expr {
	if len(exprs) == 0 {
		return astZeroCot()
	}
	if len(exprs) == 1 {
		return exprs[0]
	}
	cur := exprs[len(exprs)-1]
	for i := len(exprs) - 2; i >= 0; i-- {
		cur = astTuple2(exprs[i], cur)
	}
	return cur
}

func unpackTapeTupleExpr(g *astGen, packed ast.Expr, shapes []Shape) []ast.Expr {
	if len(shapes) == 0 {
		return nil
	}
	if len(shapes) == 1 {
		return []ast.Expr{packed}
	}
	out := make([]ast.Expr, len(shapes))
	cur := packed
	for i := 0; i < len(shapes)-1; i++ {
		l, r := g.unpackPair(cur)
		out[i] = l
		cur = r
	}
	out[len(shapes)-1] = cur
	return out
}

func formatADFloatLitExpr(fk Kind, val float64) ast.Expr {
	return buildInRangeFloatExpr(ast.DialectSmalltalk, fk, val, false)
}

// emitPrimalOnly emits straight-line AST for an `*anfFunc` without taping.
func emitPrimalOnly(g *astGen, fn *anfFunc, paramExprs []ast.Expr) ast.Expr {
	env := make(map[string]ast.Expr, len(fn.Params)+len(fn.Stmts))
	for i, p := range fn.Params {
		env[p.Name] = g.bind("p", paramExprs[i])
	}
	for _, st := range fn.Stmts {
		var expr ast.Expr
		switch st.Op {
		case opLitInt:
			expr = astInt(int(st.IntVal))
		case opLitFloat:
			expr = g.floatLit(st.DstShape.Kind, st.FloatVal)
		case opLitBool:
			expr = astBool(st.BoolVal)
		case opLitZeroCot:
			expr = astZeroCot()
		case opPairMake:
			expr = astPrependTupleElem(g, env[st.Args[0]], env[st.Args[1]], st.DstShape.TupleArity)
		case opPairLeft:
			expr = astPairLeftForShape(g, env[st.Args[0]], fn.VarShapes[st.Args[0]])
		case opPairRight:
			expr = astPairRightForShape(g, env[st.Args[0]], fn.VarShapes[st.Args[0]])
		case opShapeMake:
			flds := make([]ast.Expr, len(st.Args))
			for i, a := range st.Args {
				flds[i] = env[a]
			}
			expr = astShapeCtor(st.DstShape, flds)
		case opShapeGet:
			expr = astSlotRead(env[st.Args[0]], st.DstShapeSlotName(fn, st))
		case opUnary:
			if st.Prim == ast.OpIota {
				expr = g.prim(ast.OpIota, astInt(st.Start))
			} else {
				expr = g.prim(st.Prim, env[st.Args[0]])
			}
		case opBinary:
			expr = g.prim(st.Prim, env[st.Args[0]], env[st.Args[1]])
		case opSelect:
			expr = g.prim(ast.OpSelect, env[st.Args[0]], env[st.Args[1]], env[st.Args[2]])
		case opViewAt:
			expr = g.prim(ast.OpAt, env[st.Args[0]], env[st.Args[1]])
		case opViewRotate:
			expr = g.prim(ast.OpRotate, env[st.Args[0]], env[st.Args[1]])
		case opViewSlice:
			expr = g.prim(ast.OpSlice, env[st.Args[0]], astInt(st.Start), astInt(st.DropLast))
		case opViewUpdated:
			expr = g.prim(ast.OpUpdated, env[st.Args[0]], env[st.Args[1]], env[st.Args[2]])
		case opViewShift3D:
			expr = g.prim(ast.OpShift3D, env[st.Args[0]], env[st.Args[1]], env[st.Args[2]])
		case opBranch:
			caps := make([]ast.Expr, len(st.Captures))
			for i, c := range st.Captures {
				caps[i] = env[c]
			}
			tg := g.subGen()
			tOut := emitPrimalOnly(tg, st.SubFn1, caps)
			fg := g.subGen()
			fOut := emitPrimalOnly(fg, st.SubFn2, caps)
			expr = g.prim(ast.OpIf, env[st.Args[0]],
				astBlock(nil, tg.finish(tOut)),
				astBlock(nil, fg.finish(fOut)),
			)
		case opMap:
			pe := g.freshParam("el")
			inExprs := []ast.Expr{astIdent(pe)}
			for _, c := range st.Captures {
				inExprs = append(inExprs, env[c])
			}
			sg := g.subGen()
			subOut := emitPrimalOnly(sg, st.SubFn1, inExprs)
			expr = g.prim(ast.OpMap, env[st.Args[0]], astBlock([]string{pe}, sg.finish(subOut)))
		case opZip:
			pa, pb := g.freshParam("ea"), g.freshParam("eb")
			inExprs := []ast.Expr{astIdent(pa), astIdent(pb)}
			for _, c := range st.Captures {
				inExprs = append(inExprs, env[c])
			}
			sg := g.subGen()
			subOut := emitPrimalOnly(sg, st.SubFn1, inExprs)
			expr = g.zipMap(env[st.Args[0]], env[st.Args[1]], pa, pb, sg.finish(subOut))
		case opReduce:
			pacc, pel := g.freshParam("acc"), g.freshParam("el")
			inExprs := []ast.Expr{astIdent(pacc), astIdent(pel)}
			for _, c := range st.Captures {
				inExprs = append(inExprs, env[c])
			}
			sg := g.subGen()
			subOut := emitPrimalOnly(sg, st.SubFn1, inExprs)
			expr = g.prim(ast.OpFoldLeft, env[st.Args[0]], env[st.Args[1]], astBlock([]string{pacc, pel}, sg.finish(subOut)))
		case opScan:
			pacc, pel := g.freshParam("acc"), g.freshParam("el")
			inExprs := []ast.Expr{astIdent(pacc), astIdent(pel)}
			for _, c := range st.Captures {
				inExprs = append(inExprs, env[c])
			}
			sg := g.subGen()
			subOut := emitPrimalOnly(sg, st.SubFn1, inExprs)
			expr = g.prim(ast.OpScan, env[st.Args[0]], env[st.Args[1]], astBlock([]string{pacc, pel}, sg.finish(subOut)))
		case opSolves:
			ps := g.freshParam("s")
			inExprs := []ast.Expr{astIdent(ps)}
			for _, c := range st.Captures {
				inExprs = append(inExprs, env[c])
			}
			sg := g.subGen()
			subOut := emitPrimalOnly(sg, st.SubFn1, inExprs)
			expr = g.prim(ast.OpSolves, env[st.Args[0]], env[st.Args[1]], astBlock([]string{ps}, sg.finish(subOut)))
		case opCustomGrad:
			callArgs := make([]ast.Expr, len(st.Args))
			for j, a := range st.Args {
				callArgs[j] = env[a]
			}
			r := astIdent(st.CustomGrad.spec.Module)
			expr = ast.Expr{
				Kind:         ast.ExprSend,
				Receiver:     &r,
				Selector:     st.CustomGrad.spec.MonoPrimalSel,
				Args:         callArgs,
				SendKind:     ast.SendModuleMethod,
				TargetModule: st.CustomGrad.spec.Module,
			}
		}
		env[st.Dst] = g.bind("v", expr)
	}
	return env[fn.Result]
}

func (st anfStmt) DstShapeSlotName(fn *anfFunc, s anfStmt) string {
	srcSh := fn.VarShapes[s.Args[0]]
	return srcSh.SlotNames[s.SlotIdx]
}

type fwdGuardKind int

const (
	fgFalse fwdGuardKind = iota
	fgTrue
	fgAtom
	fgAnd
	fgOr
)

type fwdGuard struct {
	kind    fwdGuardKind
	varName string
	neg     bool
	left    *fwdGuard
	right   *fwdGuard
	hash    uint64
}

var (
	fwdGuardFalse = &fwdGuard{kind: fgFalse, hash: 1}
	fwdGuardTrue  = &fwdGuard{kind: fgTrue, hash: 2}
)

func hashStringFNV(s string) uint64 {
	var h uint64 = 14695981039346656037
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return h
}

func fgEqual(a, b *fwdGuard) bool {
	if a == b {
		return true
	}
	if a == nil || b == nil || a.kind != b.kind || a.hash != b.hash {
		return false
	}
	type fgPair struct{ x, y *fwdGuard }
	seen := map[fgPair]bool{}
	var rec func(x, y *fwdGuard) bool
	rec = func(x, y *fwdGuard) bool {
		if x == y {
			return true
		}
		if x == nil || y == nil || x.kind != y.kind || x.hash != y.hash {
			return false
		}
		switch x.kind {
		case fgFalse, fgTrue:
			return true
		case fgAtom:
			return x.varName == y.varName && x.neg == y.neg
		case fgAnd, fgOr:
			p := fgPair{x, y}
			if seen[p] {
				return true
			}
			seen[p] = true
			return rec(x.left, y.left) && rec(x.right, y.right)
		}
		return false
	}
	return rec(a, b)
}

func fgIsComplementaryAtom(a, b *fwdGuard) bool {
	return a != nil && b != nil && a.kind == fgAtom && b.kind == fgAtom && a.varName == b.varName && a.neg != b.neg
}

func fgMakeAtom(varName string, neg bool) *fwdGuard {
	h := hashStringFNV(varName)*1099511628211 ^ 0x9e3779b97f4a7c15
	if neg {
		h ^= 0x517cc1b727220a95
	}
	return &fwdGuard{kind: fgAtom, varName: varName, neg: neg, hash: h}
}

func fgMakeAnd(a, b *fwdGuard) *fwdGuard {
	if a == nil || a.kind == fgFalse || b == nil || b.kind == fgFalse {
		return fwdGuardFalse
	}
	if a.kind == fgTrue {
		return b
	}
	if b.kind == fgTrue {
		return a
	}
	if fgEqual(a, b) {
		return a
	}
	if fgIsComplementaryAtom(a, b) {
		return fwdGuardFalse
	}
	h := (a.hash*1099511628211 ^ b.hash) + 0x27d4eb2f165667c5
	return &fwdGuard{kind: fgAnd, left: a, right: b, hash: h}
}

func fgMakeOr(a, b *fwdGuard) *fwdGuard {
	if a == nil || a.kind == fgFalse {
		if b == nil {
			return fwdGuardFalse
		}
		return b
	}
	if b == nil || b.kind == fgFalse {
		return a
	}
	if a.kind == fgTrue || b.kind == fgTrue {
		return fwdGuardTrue
	}
	if fgEqual(a, b) {
		return a
	}
	if fgIsComplementaryAtom(a, b) {
		return fwdGuardTrue
	}
	if a.kind == fgAnd && b.kind == fgAnd {
		if fgEqual(a.left, b.left) && fgIsComplementaryAtom(a.right, b.right) {
			return a.left
		}
		if fgEqual(a.right, b.right) && fgIsComplementaryAtom(a.left, b.left) {
			return a.right
		}
	}
	h := (a.hash*1099511628211 ^ b.hash) + 0x94d049bb133111eb
	return &fwdGuard{kind: fgOr, left: a, right: b, hash: h}
}

func emitFwdGuardExpr(g *astGen, env map[string]ast.Expr, fg *fwdGuard, cache map[*fwdGuard]ast.Expr) ast.Expr {
	if fg == nil || fg.kind == fgFalse {
		return astBool(false)
	}
	if fg.kind == fgTrue {
		return astBool(true)
	}
	if cache != nil {
		if e, ok := cache[fg]; ok {
			return e
		}
	}
	var res ast.Expr
	switch fg.kind {
	case fgAtom:
		v := env[fg.varName]
		if fg.neg {
			res = g.bind("gn", g.prim(ast.OpNot, v))
		} else {
			res = v
		}
	case fgAnd:
		le := emitFwdGuardExpr(g, env, fg.left, cache)
		re := emitFwdGuardExpr(g, env, fg.right, cache)
		// Lower conjunction via `select(le, re, false)` so an outer false guard masks inner fault taint (§6.2).
		res = g.bind("ga", g.prim(ast.OpSelect, le, re, astBool(false)))
	case fgOr:
		le := emitFwdGuardExpr(g, env, fg.left, cache)
		re := emitFwdGuardExpr(g, env, fg.right, cache)
		res = g.bind("go", g.prim(ast.OpSelect, le, astBool(true), re))
	default:
		res = astBool(true)
	}
	if cache != nil {
		cache[fg] = res
	}
	return res
}

func emitGatedSelectOrIfExpr(g *astGen, sh Shape, condExpr, tExpr, zExpr ast.Expr) ast.Expr {
	if shapeHasArray(sh) {
		return g.prim(ast.OpIf, condExpr,
			astBlock(nil, ast.Body{Result: tExpr}),
			astBlock(nil, ast.Body{Result: zExpr}),
		)
	}
	return g.prim(ast.OpSelect, condExpr, tExpr, zExpr)
}

type fwdGuardTree struct {
	guard  *fwdGuard
	left   *fwdGuardTree
	right  *fwdGuardTree
	fields []*fwdGuardTree
}

func makeConstFwdGuardTree(sh Shape, fg *fwdGuard) *fwdGuardTree {
	switch sh.Kind {
	case KindPair:
		return &fwdGuardTree{
			left:  makeConstFwdGuardTree(*sh.Left, fg),
			right: makeConstFwdGuardTree(*sh.Right, fg),
		}
	case KindShape:
		fields := make([]*fwdGuardTree, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			fields[i] = makeConstFwdGuardTree(sl, fg)
		}
		return &fwdGuardTree{fields: fields}
	default:
		return &fwdGuardTree{guard: fg}
	}
}

func mergeOrFwdGuardTree(a, b *fwdGuardTree) *fwdGuardTree {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	if a.left != nil || b.left != nil {
		return &fwdGuardTree{
			left:  mergeOrFwdGuardTree(a.left, b.left),
			right: mergeOrFwdGuardTree(a.right, b.right),
		}
	}
	if len(a.fields) > 0 || len(b.fields) > 0 {
		n := len(a.fields)
		if len(b.fields) > n {
			n = len(b.fields)
		}
		fields := make([]*fwdGuardTree, n)
		for i := 0; i < n; i++ {
			var af, bf *fwdGuardTree
			if i < len(a.fields) {
				af = a.fields[i]
			}
			if i < len(b.fields) {
				bf = b.fields[i]
			}
			fields[i] = mergeOrFwdGuardTree(af, bf)
		}
		return &fwdGuardTree{fields: fields}
	}
	return &fwdGuardTree{guard: fgMakeOr(a.guard, b.guard)}
}

func andFwdGuardTree(t *fwdGuardTree, c *fwdGuard) *fwdGuardTree {
	if t == nil {
		return nil
	}
	if t.left != nil {
		return &fwdGuardTree{
			left:  andFwdGuardTree(t.left, c),
			right: andFwdGuardTree(t.right, c),
		}
	}
	if len(t.fields) > 0 {
		fields := make([]*fwdGuardTree, len(t.fields))
		for i, f := range t.fields {
			fields[i] = andFwdGuardTree(f, c)
		}
		return &fwdGuardTree{fields: fields}
	}
	return &fwdGuardTree{guard: fgMakeAnd(t.guard, c)}
}

func collapseFwdGuardTreeOr(t *fwdGuardTree) *fwdGuard {
	if t == nil {
		return fwdGuardFalse
	}
	if t.left != nil {
		return fgMakeOr(collapseFwdGuardTreeOr(t.left), collapseFwdGuardTreeOr(t.right))
	}
	if len(t.fields) > 0 {
		acc := fwdGuardFalse
		for _, f := range t.fields {
			acc = fgMakeOr(acc, collapseFwdGuardTreeOr(f))
		}
		return acc
	}
	if t.guard == nil {
		return fwdGuardFalse
	}
	return t.guard
}

func anfFuncHasGuardOps(fn *anfFunc, dialect ast.SyntaxDialect) bool {
	if fn == nil {
		return false
	}
	for _, st := range fn.Stmts {
		switch st.Op {
		case opSelect, opBranch:
			return true
		case opBinary:
			if dialect == ast.DialectScala && (st.Prim == ast.OpAnd || st.Prim == ast.OpOr) {
				return true
			}
		}
		if anfFuncHasGuardOps(st.SubFn1, dialect) || anfFuncHasGuardOps(st.SubFn2, dialect) {
			return true
		}
	}
	return false
}

func liftSubFwdGuardToOuter(
	subFG *fwdGuard,
	subFn *anfFunc,
	subStmtByDst map[string]anfStmt,
	paramToOuter map[string]string,
	dialect ast.SyntaxDialect,
) (*fwdGuard, bool) {
	if subFG == nil || subFG.kind == fgFalse {
		return fwdGuardFalse, true
	}
	if subFG.kind == fgTrue {
		return fwdGuardTrue, true
	}
	switch subFG.kind {
	case fgAtom:
		if outerVar, ok := paramToOuter[subFG.varName]; ok {
			return fgMakeAtom(outerVar, subFG.neg), true
		}
		if st, ok := subStmtByDst[subFG.varName]; ok {
			if st.Op == opUnary && st.Prim == ast.OpNot {
				return liftSubFwdGuardToOuter(fgMakeAtom(st.Args[0], !subFG.neg), subFn, subStmtByDst, paramToOuter, dialect)
			}
			if dialect == ast.DialectScala && st.Op == opBinary {
				switch st.Prim {
				case ast.OpAnd:
					if !subFG.neg {
						return liftSubFwdGuardToOuter(
							fgMakeAnd(fgMakeAtom(st.Args[0], false), fgMakeAtom(st.Args[1], false)),
							subFn, subStmtByDst, paramToOuter, dialect,
						)
					}
					return liftSubFwdGuardToOuter(
						fgMakeOr(fgMakeAtom(st.Args[0], true), fgMakeAtom(st.Args[1], true)),
						subFn, subStmtByDst, paramToOuter, dialect,
					)
				case ast.OpOr:
					if !subFG.neg {
						return liftSubFwdGuardToOuter(
							fgMakeOr(fgMakeAtom(st.Args[0], false), fgMakeAtom(st.Args[1], false)),
							subFn, subStmtByDst, paramToOuter, dialect,
						)
					}
					return liftSubFwdGuardToOuter(
						fgMakeAnd(fgMakeAtom(st.Args[0], true), fgMakeAtom(st.Args[1], true)),
						subFn, subStmtByDst, paramToOuter, dialect,
					)
				}
			}
		}
		return fwdGuardTrue, false

	case fgAnd:
		l, lExact := liftSubFwdGuardToOuter(subFG.left, subFn, subStmtByDst, paramToOuter, dialect)
		if !lExact {
			return l, false
		}
		r, rExact := liftSubFwdGuardToOuter(subFG.right, subFn, subStmtByDst, paramToOuter, dialect)
		return fgMakeAnd(l, r), lExact && rExact

	case fgOr:
		l, lExact := liftSubFwdGuardToOuter(subFG.left, subFn, subStmtByDst, paramToOuter, dialect)
		if !lExact {
			return fwdGuardTrue, false
		}
		r, rExact := liftSubFwdGuardToOuter(subFG.right, subFn, subStmtByDst, paramToOuter, dialect)
		return fgMakeOr(l, r), lExact && rExact
	}
	return fwdGuardTrue, false
}

func computeANFFwdAllGuards(fn *anfFunc, dialect ast.SyntaxDialect) (map[string]*fwdGuard, map[string]*fwdGuard) {
	if fn == nil || !anfFuncHasGuardOps(fn, dialect) {
		return nil, nil
	}
	trees := map[string]*fwdGuardTree{}
	addTree := func(v string, gt *fwdGuardTree) {
		if gt == nil {
			return
		}
		trees[v] = mergeOrFwdGuardTree(trees[v], gt)
	}
	addFlat := func(v string, fg *fwdGuard) {
		if fg == nil || fg.kind == fgFalse {
			return
		}
		sh, ok := fn.VarShapes[v]
		if !ok {
			trees[v] = mergeOrFwdGuardTree(trees[v], &fwdGuardTree{guard: fg})
			return
		}
		addTree(v, makeConstFwdGuardTree(sh, fg))
	}

	addTree(fn.Result, makeConstFwdGuardTree(fn.OutShape, fwdGuardTrue))

	propagateSubCaptures := func(subFn *anfFunc, captures []string, outerGuard *fwdGuard) {
		if subFn == nil || len(captures) == 0 {
			return
		}
		firstCap := len(subFn.Params) - len(captures)
		if firstCap < 0 {
			for _, c := range captures {
				addFlat(c, outerGuard)
			}
			return
		}
		_, subParamGuards := computeANFFwdAllGuards(subFn, dialect)
		if subParamGuards == nil {
			used := map[string]bool{subFn.Result: true}
			for _, sst := range subFn.Stmts {
				for _, a := range sst.Args {
					used[a] = true
				}
				for _, capV := range sst.Captures {
					used[capV] = true
				}
			}
			for ci, cVar := range captures {
				if used[subFn.Params[firstCap+ci].Name] {
					addFlat(cVar, outerGuard)
				}
			}
			return
		}
		paramToOuter := make(map[string]string, len(captures))
		for ci, cVar := range captures {
			paramToOuter[subFn.Params[firstCap+ci].Name] = cVar
		}
		subStmtByDst := make(map[string]anfStmt, len(subFn.Stmts))
		for _, sst := range subFn.Stmts {
			subStmtByDst[sst.Dst] = sst
		}
		for ci, cVar := range captures {
			pFG := subParamGuards[subFn.Params[firstCap+ci].Name]
			if pFG == nil || pFG.kind == fgFalse {
				continue
			}
			lifted, _ := liftSubFwdGuardToOuter(pFG, subFn, subStmtByDst, paramToOuter, dialect)
			addFlat(cVar, fgMakeAnd(outerGuard, lifted))
		}
	}

	for i := len(fn.Stmts) - 1; i >= 0; i-- {
		st := fn.Stmts[i]
		gt := trees[st.Dst]
		gFlat := collapseFwdGuardTreeOr(gt)
		if gFlat.kind == fgFalse {
			continue
		}
		switch st.Op {
		case opSelect:
			condVar, tVar, fVar := st.Args[0], st.Args[1], st.Args[2]
			addFlat(condVar, gFlat)
			addTree(tVar, andFwdGuardTree(gt, fgMakeAtom(condVar, false)))
			addTree(fVar, andFwdGuardTree(gt, fgMakeAtom(condVar, true)))
		case opBranch:
			condVar := st.Args[0]
			addFlat(condVar, gFlat)
			propagateSubCaptures(st.SubFn1, st.Captures, fgMakeAnd(gFlat, fgMakeAtom(condVar, false)))
			propagateSubCaptures(st.SubFn2, st.Captures, fgMakeAnd(gFlat, fgMakeAtom(condVar, true)))
		case opBinary:
			if dialect == ast.DialectScala && st.Prim == ast.OpAnd && len(st.Args) == 2 {
				addFlat(st.Args[0], gFlat)
				addFlat(st.Args[1], fgMakeAnd(gFlat, fgMakeAtom(st.Args[0], false)))
				continue
			}
			if dialect == ast.DialectScala && st.Prim == ast.OpOr && len(st.Args) == 2 {
				addFlat(st.Args[0], gFlat)
				addFlat(st.Args[1], fgMakeAnd(gFlat, fgMakeAtom(st.Args[0], true)))
				continue
			}
			for _, a := range st.Args {
				addFlat(a, gFlat)
			}
		case opMap, opZip, opReduce, opScan:
			for _, a := range st.Args {
				addFlat(a, gFlat)
			}
			propagateSubCaptures(st.SubFn1, st.Captures, gFlat)
		case opPairMake:
			if gt != nil && gt.left != nil && gt.right != nil {
				addTree(st.Args[0], gt.left)
				addTree(st.Args[1], gt.right)
			} else {
				addFlat(st.Args[0], gFlat)
				addFlat(st.Args[1], gFlat)
			}
		case opPairLeft:
			srcSh := fn.VarShapes[st.Args[0]]
			if srcSh.Kind == KindPair && gt != nil {
				addTree(st.Args[0], &fwdGuardTree{
					left:  gt,
					right: makeConstFwdGuardTree(*srcSh.Right, fwdGuardFalse),
				})
			} else {
				addFlat(st.Args[0], gFlat)
			}
		case opPairRight:
			srcSh := fn.VarShapes[st.Args[0]]
			if srcSh.Kind == KindPair && gt != nil {
				addTree(st.Args[0], &fwdGuardTree{
					left:  makeConstFwdGuardTree(*srcSh.Left, fwdGuardFalse),
					right: gt,
				})
			} else {
				addFlat(st.Args[0], gFlat)
			}
		case opShapeMake:
			if gt != nil && len(gt.fields) == len(st.Args) {
				for j, a := range st.Args {
					addTree(a, gt.fields[j])
				}
			} else {
				for _, a := range st.Args {
					addFlat(a, gFlat)
				}
			}
		case opShapeGet:
			srcSh := fn.VarShapes[st.Args[0]]
			if srcSh.Kind == KindShape && gt != nil && st.SlotIdx >= 0 && st.SlotIdx < len(srcSh.SlotShapes) {
				flds := make([]*fwdGuardTree, len(srcSh.SlotShapes))
				for j, sl := range srcSh.SlotShapes {
					if j == st.SlotIdx {
						flds[j] = gt
					} else {
						flds[j] = makeConstFwdGuardTree(sl, fwdGuardFalse)
					}
				}
				addTree(st.Args[0], &fwdGuardTree{fields: flds})
			} else {
				addFlat(st.Args[0], gFlat)
			}
		default:
			for _, a := range st.Args {
				addFlat(a, gFlat)
			}
			for _, c := range st.Captures {
				addFlat(c, gFlat)
			}
		}
	}

	stmtOut := make(map[string]*fwdGuard, len(fn.Stmts))
	for _, st := range fn.Stmts {
		stmtOut[st.Dst] = collapseFwdGuardTreeOr(trees[st.Dst])
	}
	paramOut := make(map[string]*fwdGuard, len(fn.Params))
	for _, p := range fn.Params {
		paramOut[p.Name] = collapseFwdGuardTreeOr(trees[p.Name])
	}
	return stmtOut, paramOut
}

func computeANFFwdStmtGuards(fn *anfFunc, dialect ast.SyntaxDialect) map[string]*fwdGuard {
	stmtOut, _ := computeANFFwdAllGuards(fn, dialect)
	return stmtOut
}

// computeActivity determines forward differentiability (`active[v]`) for every variable in `fn`.
func computeActivity(fn *anfFunc) map[string]bool {
	act := map[string]bool{}
	for _, p := range fn.Params {
		if p.Active && shapeHasFloat(p.Shape) {
			act[p.Name] = true
		}
	}
	for _, st := range fn.Stmts {
		if !shapeHasFloat(st.DstShape) {
			continue
		}
		switch st.Op {
		case opPairMake, opShapeMake:
			for _, a := range st.Args {
				if act[a] {
					act[st.Dst] = true
				}
			}
		case opPairLeft, opPairRight, opShapeGet, opViewAt, opViewRotate, opViewSlice, opViewShift3D:
			if act[st.Args[0]] {
				act[st.Dst] = true
			}
		case opViewUpdated:
			if act[st.Args[0]] || act[st.Args[2]] {
				act[st.Dst] = true
			}
		case opUnary:
			if (st.Prim == ast.OpNeg || st.Prim == ast.OpSin || st.Prim == ast.OpCos || st.Prim == ast.OpExp || st.Prim == ast.OpSqrt || st.Prim == ast.OpLn || st.Prim == ast.OpRsqrt || st.Prim == ast.OpToF32 || st.Prim == ast.OpToF64) && act[st.Args[0]] {
				act[st.Dst] = true
			}
		case opBinary:
			if (st.Prim == ast.OpAdd || st.Prim == ast.OpSub || st.Prim == ast.OpMul || st.Prim == ast.OpDiv || st.Prim == ast.OpAtan2) && (act[st.Args[0]] || act[st.Args[1]]) {
				act[st.Dst] = true
			}
		case opSelect:
			if act[st.Args[1]] || act[st.Args[2]] {
				act[st.Dst] = true
			}
		case opBranch:
			for _, c := range st.Captures {
				if act[c] {
					act[st.Dst] = true
				}
			}
			// Even if no capture is active, an arm could contain only constants (inactive).
		case opMap:
			if act[st.Args[0]] {
				act[st.Dst] = true
			}
			for _, c := range st.Captures {
				if act[c] {
					act[st.Dst] = true
				}
			}
		case opZip, opReduce, opScan:
			if act[st.Args[0]] || act[st.Args[1]] {
				act[st.Dst] = true
			}
			for _, c := range st.Captures {
				if act[c] {
					act[st.Dst] = true
				}
			}
		case opSolves:
			// `x*` defined by `r(x*, captures) = 0` depends differentiably only on `captures` (`xRaw` and `resTol` have 0 adjoint, §5.1).
			for _, c := range st.Captures {
				if act[c] {
					act[st.Dst] = true
				}
			}
		case opCustomGrad:
			dimPrefix := len(st.CustomGrad.spec.DimParams)
			for j := range st.CustomGrad.spec.Params {
				if st.CustomGrad.spec.ParamActive[j] && dimPrefix+j < len(st.Args) && act[st.Args[dimPrefix+j]] {
					act[st.Dst] = true
				}
			}
		}
	}
	return act
}

type revLiveTree struct {
	live   bool
	left   *revLiveTree
	right  *revLiveTree
	fields []*revLiveTree
}

func makeFullRevLiveTree(sh Shape) *revLiveTree {
	if !shapeHasFloat(sh) || sh.Kind == KindZeroCot {
		return nil
	}
	switch sh.Kind {
	case KindPair:
		return &revLiveTree{
			left:  makeFullRevLiveTree(*sh.Left),
			right: makeFullRevLiveTree(*sh.Right),
		}
	case KindShape:
		fields := make([]*revLiveTree, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			fields[i] = makeFullRevLiveTree(sl)
		}
		return &revLiveTree{fields: fields}
	default:
		return &revLiveTree{live: true}
	}
}

func revTreeHasLive(t *revLiveTree) bool {
	if t == nil {
		return false
	}
	if t.live {
		return true
	}
	if revTreeHasLive(t.left) || revTreeHasLive(t.right) {
		return true
	}
	for _, f := range t.fields {
		if revTreeHasLive(f) {
			return true
		}
	}
	return false
}

func mergeRevLiveTrees(a, b *revLiveTree) *revLiveTree {
	if !revTreeHasLive(b) {
		return a
	}
	if !revTreeHasLive(a) {
		return b
	}
	if a.live || b.live {
		return &revLiveTree{live: true}
	}
	if a.left != nil || a.right != nil || b.left != nil || b.right != nil {
		return &revLiveTree{
			left:  mergeRevLiveTrees(a.left, b.left),
			right: mergeRevLiveTrees(a.right, b.right),
		}
	}
	if len(a.fields) > 0 || len(b.fields) > 0 {
		n := len(a.fields)
		if len(b.fields) > n {
			n = len(b.fields)
		}
		out := make([]*revLiveTree, n)
		for i := 0; i < n; i++ {
			var af, bf *revLiveTree
			if i < len(a.fields) {
				af = a.fields[i]
			}
			if i < len(b.fields) {
				bf = b.fields[i]
			}
			out[i] = mergeRevLiveTrees(af, bf)
		}
		return &revLiveTree{fields: out}
	}
	return &revLiveTree{live: true}
}

// computeEffectiveActivity intersects forward differentiability with backward `0_adj` cotangent reachability
// so dead tuple/shape fields (`{ a. b }` -> `PairLeft`) and unused active subexpressions save 0 tape slots and emit 0 backward ops.
func computeEffectiveActivity(fn *anfFunc) map[string]bool {
	fwd := computeActivity(fn)
	rev := map[string]*revLiveTree{}
	if fwd[fn.Result] {
		rev[fn.Result] = makeFullRevLiveTree(CotShape(fn.OutShape))
	}
	markFull := func(v string) {
		if fwd[v] {
			rev[v] = mergeRevLiveTrees(rev[v], makeFullRevLiveTree(CotShape(fn.VarShapes[v])))
		}
	}
	for i := len(fn.Stmts) - 1; i >= 0; i-- {
		st := fn.Stmts[i]
		dt := rev[st.Dst]
		if !revTreeHasLive(dt) {
			continue
		}
		switch st.Op {
		case opPairMake:
			a, b := st.Args[0], st.Args[1]
			if dt.live {
				markFull(a)
				markFull(b)
			} else {
				if fwd[a] {
					rev[a] = mergeRevLiveTrees(rev[a], dt.left)
				}
				if fwd[b] {
					rev[b] = mergeRevLiveTrees(rev[b], dt.right)
				}
			}
		case opPairLeft:
			p := st.Args[0]
			if fwd[p] {
				rev[p] = mergeRevLiveTrees(rev[p], &revLiveTree{left: dt})
			}
		case opPairRight:
			p := st.Args[0]
			if fwd[p] {
				rev[p] = mergeRevLiveTrees(rev[p], &revLiveTree{right: dt})
			}
		case opShapeMake:
			if dt.live {
				for _, fVar := range st.Args {
					markFull(fVar)
				}
			} else {
				for idx, fVar := range st.Args {
					if fwd[fVar] && idx < len(dt.fields) {
						rev[fVar] = mergeRevLiveTrees(rev[fVar], dt.fields[idx])
					}
				}
			}
		case opShapeGet:
			sVar := st.Args[0]
			if fwd[sVar] {
				sSh := CotShape(fn.VarShapes[sVar])
				if sSh.Kind == KindShape && st.SlotIdx < len(sSh.SlotShapes) {
					fields := make([]*revLiveTree, len(sSh.SlotShapes))
					fields[st.SlotIdx] = dt
					rev[sVar] = mergeRevLiveTrees(rev[sVar], &revLiveTree{fields: fields})
				} else {
					markFull(sVar)
				}
			}
		case opSolves:
			// Do NOT mark `st.Args[0]` (`xRaw`) or `st.Args[1]` (`resTol`) reverse-live so the primal solver loop
			// saves 0 tape slots and emits 0 backward instructions (§5.1).
			for _, c := range st.Captures {
				markFull(c)
			}
		case opCustomGrad:
			dimPrefix := len(st.CustomGrad.spec.DimParams)
			for j := range st.CustomGrad.spec.Params {
				if st.CustomGrad.spec.ParamActive[j] && dimPrefix+j < len(st.Args) {
					markFull(st.Args[dimPrefix+j])
				}
			}
		default:
			for _, a := range st.Args {
				markFull(a)
			}
			for _, c := range st.Captures {
				markFull(c)
			}
		}
	}
	eff := map[string]bool{}
	for v := range fwd {
		if revTreeHasLive(rev[v]) {
			eff[v] = true
		}
	}
	return eff
}

// diffANFFunc compiles an `*anfFunc` into its exact forward + tape and reverse cotangent AST emitters.
func diffANFFunc(fn *anfFunc) (*compiledAD, error) {
	act := computeEffectiveActivity(fn)
	isScatterCap := map[string]bool{}
	for _, p := range fn.Params {
		if p.ScatterCap && p.Active {
			isScatterCap[p.Name] = true
		}
	}
	// Reject any non-`opViewAt` active use of a `ScatterCap` runtime buffer so dense cotangents
	// (e.g. from `slice`, `rotate`, `shift3d`, or nested `map`/`reduce` captures) are never silently dropped.
	if len(isScatterCap) > 0 {
		if isScatterCap[fn.Result] {
			return nil, fmt.Errorf("differentiating direct return of active captured runtime buffer %q is not supported via scatterAdd; index elements with apply (buf(i)) or mark it inactive", fn.Result)
		}
		for _, st := range fn.Stmts {
			for ai, a := range st.Args {
				if !isScatterCap[a] {
					continue
				}
				if st.Op == opViewAt && ai == 0 {
					continue
				}
				if st.Op == opUnary && st.Prim == ast.OpSize && ai == 0 {
					continue
				}
				return nil, fmt.Errorf("differentiating %v on active captured runtime buffer %q is not supported via scatterAdd; index the buffer directly with apply (buf(i)) or mark it inactive", st.Op, a)
			}
			for _, cv := range st.Captures {
				if !isScatterCap[cv] {
					continue
				}
				if st.Op == opBranch {
					continue
				}
				return nil, fmt.Errorf("differentiating nested %v capturing active runtime buffer %q is not supported via scatterAdd; index the buffer directly with apply (buf(i)) or mark it inactive", st.Op, cv)
			}
		}
	}

	// Pre-plan per-statement AD handlers and collect the exact tape slot shapes!
	type stmtPlan struct {
		tapeStart int
		tapeCount int
		subAD1    *compiledAD
		subAD2    *compiledAD
		redKind   int // 0=scan-general, 1=additive, 2=selection
		addDelta  *anfFunc
		addAD     *compiledAD
		selPlan   *selReducePlan
	}
	plans := make([]stmtPlan, len(fn.Stmts))
	var tapeShapes []Shape

	// Track which symbolic array dimensions `N` appear on active `Params` vs already saved on `tapeShapes` or `OutShape`.
	savedDimSyms := map[string]bool{}
	var recordShapeDims func(s Shape)
	recordShapeDims = func(s Shape) {
		switch s.Kind {
		case KindArray:
			if s.ArrayLen == 0 && s.DimSym != "" {
				savedDimSyms[s.DimSym] = true
			}
			recordShapeDims(*s.Elem)
		case KindPair:
			recordShapeDims(*s.Left)
			recordShapeDims(*s.Right)
		case KindShape:
			for _, sl := range s.SlotShapes {
				recordShapeDims(sl)
			}
		}
	}
	recordShapeDims(CotShape(fn.OutShape))

	allocTape := func(shs ...Shape) (int, int) {
		start := len(tapeShapes)
		for _, s := range shs {
			cs := DefaultConcreteShape(s)
			tapeShapes = append(tapeShapes, cs)
			recordShapeDims(cs)
		}
		return start, len(shs)
	}

	for i, st := range fn.Stmts {
		if !act[st.Dst] {
			continue
		}
		switch st.Op {
		case opUnary:
			if !act[st.Args[0]] {
				continue
			}
			switch st.Prim {
			case ast.OpSin, ast.OpCos, ast.OpLn:
				plans[i].tapeStart, plans[i].tapeCount = allocTape(fn.VarShapes[st.Args[0]]) // save x
			case ast.OpExp, ast.OpSqrt, ast.OpRsqrt:
				plans[i].tapeStart, plans[i].tapeCount = allocTape(st.DstShape) // save y = exp(x), sqrt(x), or rsqrt(x)
			}

		case opBinary:
			a, b := st.Args[0], st.Args[1]
			aAct, bAct := act[a], act[b]
			if (!aAct && !bAct) || !IsFloatKind(st.DstShape.Kind) {
				continue
			}
			switch st.Prim {
			case ast.OpMul:
				if aAct && bAct {
					if a == b {
						plans[i].tapeStart, plans[i].tapeCount = allocTape(fn.VarShapes[a])
					} else {
						plans[i].tapeStart, plans[i].tapeCount = allocTape(fn.VarShapes[a], fn.VarShapes[b])
					}
				} else if aAct {
					plans[i].tapeStart, plans[i].tapeCount = allocTape(fn.VarShapes[b])
				} else {
					plans[i].tapeStart, plans[i].tapeCount = allocTape(fn.VarShapes[a])
				}
			case ast.OpDiv:
				if bAct {
					plans[i].tapeStart, plans[i].tapeCount = allocTape(fn.VarShapes[a], fn.VarShapes[b])
				} else {
					plans[i].tapeStart, plans[i].tapeCount = allocTape(fn.VarShapes[b])
				}
			case ast.OpAtan2:
				if a == b {
					plans[i].tapeStart, plans[i].tapeCount = allocTape(fn.VarShapes[a])
				} else {
					plans[i].tapeStart, plans[i].tapeCount = allocTape(fn.VarShapes[a], fn.VarShapes[b])
				}
			}

		case opSelect:
			if act[st.Args[1]] || act[st.Args[2]] {
				plans[i].tapeStart, plans[i].tapeCount = allocTape(ScalarShape(KindBool)) // save cond
			}

		case opViewAt:
			arrVar, idxVar := st.Args[0], st.Args[1]
			if !act[arrVar] {
				continue
			}
			arrSh := fn.VarShapes[arrVar]
			var ts []Shape
			if _, isConst := fn.ConstInts[idxVar]; !isConst {
				ts = append(ts, ScalarShape(KindInt))
			}
			if !isScatterCap[arrVar] && arrSh.ArrayLen == 0 && arrSh.DimSym != "" {
				ts = append(ts, SymbolicArrayShape(arrSh.DimSym, ScalarShape(KindInt)))
			}
			if len(ts) > 0 {
				plans[i].tapeStart, plans[i].tapeCount = allocTape(ts...)
			}

		case opViewRotate:
			arrVar, kVar := st.Args[0], st.Args[1]
			if act[arrVar] {
				if _, isConst := fn.ConstInts[kVar]; !isConst {
					plans[i].tapeStart, plans[i].tapeCount = allocTape(ScalarShape(KindInt))
				}
			}

		case opViewSlice:
			arrVar := st.Args[0]
			arrSh := fn.VarShapes[arrVar]
			if act[arrVar] && arrSh.ArrayLen == 0 && arrSh.DimSym != "" {
				plans[i].tapeStart, plans[i].tapeCount = allocTape(SymbolicArrayShape(arrSh.DimSym, ScalarShape(KindInt)))
			}

		case opViewUpdated:
			arrVar, idxVar, valVar := st.Args[0], st.Args[1], st.Args[2]
			if act[arrVar] || act[valVar] {
				if _, isConst := fn.ConstInts[idxVar]; !isConst {
					plans[i].tapeStart, plans[i].tapeCount = allocTape(ScalarShape(KindInt))
				}
			}

		case opViewShift3D:
			arrVar, dimsVar, deltaVar := st.Args[0], st.Args[1], st.Args[2]
			if act[arrVar] {
				i3 := fn.VarShapes[dimsVar]
				plans[i].tapeStart, plans[i].tapeCount = allocTape(i3, i3)
				_ = deltaVar
			}

		case opBranch:
			// Propagate outer capture activity (and ScatterCap flags) into both branch sub-functions:
			tSub := cloneANFFuncWithCapActivityAndScatter(st.SubFn1, st.Captures, act, isScatterCap)
			fSub := cloneANFFuncWithCapActivityAndScatter(st.SubFn2, st.Captures, act, isScatterCap)
			tAD, err := diffANFFunc(tSub)
			if err != nil {
				return nil, err
			}
			fAD, err := diffANFFunc(fSub)
			if err != nil {
				return nil, err
			}
			plans[i].subAD1 = tAD
			plans[i].subAD2 = fAD
			tTapeSh := packTapeTupleShape(tAD.TapeShapes)
			fTapeSh := packTapeTupleShape(fAD.TapeShapes)
			plans[i].tapeStart, plans[i].tapeCount = allocTape(ScalarShape(KindBool), PairShape(tTapeSh, fTapeSh))

		case opMap:
			arrVar := st.Args[0]
			arrSh := fn.VarShapes[arrVar]
			sub := cloneANFFuncWithActivity(st.SubFn1, append([]string{arrVar}, st.Captures...), act)
			subAD, err := diffANFFunc(sub)
			if err != nil {
				return nil, err
			}
			plans[i].subAD1 = subAD
			elTape := packTapeTupleShape(subAD.TapeShapes)
			var ts []Shape
			if elTape.Kind != KindZeroCot {
				if arrSh.ArrayLen > 0 {
					ts = append(ts, ArrayShape(arrSh.ArrayLen, elTape))
				} else {
					ts = append(ts, SymbolicArrayShape(arrSh.DimSym, elTape))
				}
			} else if act[arrVar] && arrSh.ArrayLen == 0 && !savedDimSyms[arrSh.DimSym] {
				ts = append(ts, SymbolicArrayShape(arrSh.DimSym, ScalarShape(KindInt)))
			}
			if len(ts) > 0 {
				plans[i].tapeStart, plans[i].tapeCount = allocTape(ts...)
			}

		case opZip:
			aVar, bVar := st.Args[0], st.Args[1]
			arrSh := fn.VarShapes[aVar]
			sub := cloneANFFuncWithActivity(st.SubFn1, append([]string{aVar, bVar}, st.Captures...), act)
			subAD, err := diffANFFunc(sub)
			if err != nil {
				return nil, err
			}
			plans[i].subAD1 = subAD
			elTape := packTapeTupleShape(subAD.TapeShapes)
			var ts []Shape
			if elTape.Kind != KindZeroCot {
				if arrSh.ArrayLen > 0 {
					ts = append(ts, ArrayShape(arrSh.ArrayLen, elTape))
				} else {
					ts = append(ts, SymbolicArrayShape(arrSh.DimSym, elTape))
				}
			} else if (act[aVar] || act[bVar]) && arrSh.ArrayLen == 0 && !savedDimSyms[arrSh.DimSym] {
				ts = append(ts, SymbolicArrayShape(arrSh.DimSym, ScalarShape(KindInt)))
			}
			if len(ts) > 0 {
				plans[i].tapeStart, plans[i].tapeCount = allocTape(ts...)
			}

		case opReduce:
			arrVar, initVar := st.Args[0], st.Args[1]
			arrSh := fn.VarShapes[arrVar]
			accSh := fn.VarShapes[initVar]

			// 1. Try identity-additive parallel reduction (`acc + delta(elem, caps)`):
			if deltaFn, ok := tryExtractAdditiveDelta(st.SubFn1, append([]string{arrVar}, st.Captures...), act); ok {
				deltaAD, err := diffANFFunc(deltaFn)
				if err != nil {
					return nil, err
				}
				plans[i].redKind = 1
				plans[i].addDelta = deltaFn
				plans[i].addAD = deltaAD
				elTape := packTapeTupleShape(deltaAD.TapeShapes)
				var ts []Shape
				if elTape.Kind != KindZeroCot {
					if arrSh.ArrayLen > 0 {
						ts = append(ts, ArrayShape(arrSh.ArrayLen, elTape))
					} else {
						ts = append(ts, SymbolicArrayShape(arrSh.DimSym, elTape))
					}
				} else if arrSh.ArrayLen == 0 {
					ts = append(ts, SymbolicArrayShape(arrSh.DimSym, ScalarShape(KindInt)))
				}
				if len(ts) > 0 {
					plans[i].tapeStart, plans[i].tapeCount = allocTape(ts...)
				}
				continue
			}

			// 2. Try selection (`max`/`min`/argmax) parallel reduction:
			if selP, ok, err := tryPlanSelectionReduce(st.SubFn1, arrSh, accSh, st.Captures, act); err != nil {
				return nil, err
			} else if ok {
				plans[i].redKind = 2
				plans[i].selPlan = selP
				plans[i].tapeStart, plans[i].tapeCount = allocTape(selP.TapeShapes...)
				continue
			}

			// 3. General sequential fold: save `(arr, init, caps..., states)` via `scan:into:` and replay in reverse!
			plans[i].redKind = 0
			stepAllAct := cloneANFFuncAllFloatActive(st.SubFn1)
			stepAD, err := diffANFFunc(stepAllAct)
			if err != nil {
				return nil, err
			}
			plans[i].subAD1 = stepAD
			var statesSh Shape
			if arrSh.ArrayLen > 0 {
				statesSh = ArrayShape(arrSh.ArrayLen, accSh)
			} else {
				statesSh = SymbolicArrayShape(arrSh.DimSym, accSh)
			}
			ts := []Shape{arrSh, accSh, statesSh}
			for _, c := range st.Captures {
				ts = append(ts, fn.VarShapes[c])
			}
			plans[i].tapeStart, plans[i].tapeCount = allocTape(ts...)

		case opScan:
			arrVar, initVar := st.Args[0], st.Args[1]
			arrSh := fn.VarShapes[arrVar]
			accSh := fn.VarShapes[initVar]
			stepAllAct := cloneANFFuncAllFloatActive(st.SubFn1)
			stepAD, err := diffANFFunc(stepAllAct)
			if err != nil {
				return nil, err
			}
			plans[i].subAD1 = stepAD
			ts := []Shape{arrSh, accSh, st.DstShape}
			for _, c := range st.Captures {
				ts = append(ts, fn.VarShapes[c])
			}
			plans[i].tapeStart, plans[i].tapeCount = allocTape(ts...)

		case opSolves:
			// SubAD1 differentiates `r(s, caps...)` wrt `s` ONLY (for the K x K Jacobian J_s);
			// SubAD2 differentiates `r(s, caps...)` wrt active `caps...` ONLY (for parameter pullback J_cap^T * lambda).
			sOnlyFn := cloneANFFuncForSolves(st.SubFn1, st.Captures, act, true)
			sAD, err := diffANFFunc(sOnlyFn)
			if err != nil {
				return nil, err
			}
			capOnlyFn := cloneANFFuncForSolves(st.SubFn1, st.Captures, act, false)
			capAD, err := diffANFFunc(capOnlyFn)
			if err != nil {
				return nil, err
			}
			plans[i].subAD1 = sAD
			plans[i].subAD2 = capAD
			// Tape `x*` (K <= 4 floats) plus captured values needed to evaluate `r` at `x*` in `bwd` (`0` solver steps taped!).
			ts := []Shape{st.DstShape}
			for _, c := range st.Captures {
				ts = append(ts, fn.VarShapes[c])
			}
			plans[i].tapeStart, plans[i].tapeCount = allocTape(ts...)

		case opCustomGrad:
			var ts []Shape
			ts = append(ts, st.CustomGrad.tapeShape)
			for d := 0; d < len(st.CustomGrad.spec.DimParams); d++ {
				ts = append(ts, ScalarShape(KindInt))
			}
			plans[i].tapeStart, plans[i].tapeCount = allocTape(ts...)
		}
	}

	// Ensure any active parameter with an otherwise-unwitnessed symbolic array dimension `N`
	// (either at top-level or nested inside a shape/tuple/array) saves an `i32[N]` witness on tape!
	type witnessStep struct {
		kind int // 0=slot, 1=pairLeft, 2=pairRight, 3=atZero
		slot string
		sh   Shape
	}
	type extraDimWitness struct {
		paramIdx int
		dimSym   string
		steps    []witnessStep
		tapeIdx  int
	}
	var extraWitnesses []extraDimWitness
	var walkParamWitness func(pi int, s Shape, steps []witnessStep)
	walkParamWitness = func(pi int, s Shape, steps []witnessStep) {
		switch s.Kind {
		case KindArray:
			if s.ArrayLen == 0 && s.DimSym != "" && !savedDimSyms[s.DimSym] {
				cpSteps := append([]witnessStep(nil), steps...)
				tIdx, _ := allocTape(SymbolicArrayShape(s.DimSym, ScalarShape(KindInt)))
				extraWitnesses = append(extraWitnesses, extraDimWitness{
					paramIdx: pi,
					dimSym:   s.DimSym,
					steps:    cpSteps,
					tapeIdx:  tIdx,
				})
			}
			walkParamWitness(pi, *s.Elem, append(steps, witnessStep{kind: 3}))
		case KindPair:
			walkParamWitness(pi, *s.Left, append(steps, witnessStep{kind: 1, sh: s}))
			walkParamWitness(pi, *s.Right, append(steps, witnessStep{kind: 2, sh: s}))
		case KindShape:
			for si, sl := range s.SlotShapes {
				walkParamWitness(pi, sl, append(steps, witnessStep{kind: 0, slot: s.SlotNames[si]}))
			}
		}
	}
	for pi, p := range fn.Params {
		if !p.Active || p.ScatterCap {
			continue
		}
		walkParamWitness(pi, p.Shape, nil)
	}

	// Build `emitFwd` and `emitBwd` closures!
	ad := &compiledAD{
		OutShape:            fn.OutShape,
		TapeShapes:          tapeShapes,
		ParamScatterCounts:  make([]int, len(fn.Params)),
		ParamScatterGuarded: make([]bool, len(fn.Params)),
	}

	ad.emitFwd = func(g *astGen, paramExprs []ast.Expr) (ast.Expr, []ast.Expr, error) {
		env := make(map[string]ast.Expr, len(fn.Params)+len(fn.Stmts))
		for i, p := range fn.Params {
			env[p.Name] = g.bind("p", paramExprs[i])
		}
		tapeOut := make([]ast.Expr, len(tapeShapes))

		for _, ew := range extraWitnesses {
			cur := env[fn.Params[ew.paramIdx].Name]
			for _, stp := range ew.steps {
				switch stp.kind {
				case 0:
					cur = g.bind("ws", astSlotRead(cur, stp.slot))
				case 1:
					cur = astPairLeftForShape(g, g.bind("wp", cur), stp.sh)
				case 2:
					cur = astPairRightForShape(g, g.bind("wp", cur), stp.sh)
				case 3:
					cur = g.bind("wa", g.prim(ast.OpAt, cur, astInt(0)))
				}
			}
			ki, ke := g.freshParam("ki"), g.freshParam("ke")
			wExpr := g.bind("dw", g.prim(ast.OpScan, cur,
				astInt(-1),
				astBlock([]string{ki, ke}, ast.Body{Result: g.prim(ast.OpAdd, astIdent(ki), astInt(1))}),
			))
			tapeOut[ew.tapeIdx] = wExpr
		}

		for i, st := range fn.Stmts {
			pl := plans[i]
			var dstExpr ast.Expr

			switch st.Op {
			case opLitInt:
				dstExpr = astInt(int(st.IntVal))
			case opLitFloat:
				dstExpr = g.floatLit(st.DstShape.Kind, st.FloatVal)
			case opLitBool:
				dstExpr = astBool(st.BoolVal)
			case opLitZeroCot:
				dstExpr = astZeroCot()
			case opPairMake:
				dstExpr = astPrependTupleElem(g, env[st.Args[0]], env[st.Args[1]], st.DstShape.TupleArity)
			case opPairLeft:
				dstExpr = astPairLeftForShape(g, env[st.Args[0]], fn.VarShapes[st.Args[0]])
			case opPairRight:
				dstExpr = astPairRightForShape(g, env[st.Args[0]], fn.VarShapes[st.Args[0]])
			case opShapeMake:
				flds := make([]ast.Expr, len(st.Args))
				for j, a := range st.Args {
					flds[j] = env[a]
				}
				dstExpr = astShapeCtor(st.DstShape, flds)
			case opShapeGet:
				dstExpr = astSlotRead(env[st.Args[0]], st.DstShapeSlotName(fn, st))

			case opUnary:
				if st.Prim == ast.OpIota {
					dstExpr = g.prim(ast.OpIota, astInt(st.Start))
				} else {
					dstExpr = g.bind("u", g.prim(st.Prim, env[st.Args[0]]))
				}
				if pl.tapeCount == 1 {
					if st.Prim == ast.OpSin || st.Prim == ast.OpCos || st.Prim == ast.OpLn {
						tapeOut[pl.tapeStart] = env[st.Args[0]]
					} else {
						tapeOut[pl.tapeStart] = dstExpr
					}
				}

			case opBinary:
				a, b := st.Args[0], st.Args[1]
				dstExpr = g.bind("v", g.prim(st.Prim, env[a], env[b]))
				if pl.tapeCount > 0 {
					switch st.Prim {
					case ast.OpMul:
						if act[a] && act[b] {
							if a == b {
								tapeOut[pl.tapeStart] = env[a]
							} else {
								tapeOut[pl.tapeStart] = env[a]
								tapeOut[pl.tapeStart+1] = env[b]
							}
						} else if act[a] {
							tapeOut[pl.tapeStart] = env[b]
						} else {
							tapeOut[pl.tapeStart] = env[a]
						}
					case ast.OpDiv:
						if act[b] {
							tapeOut[pl.tapeStart] = env[a]
							tapeOut[pl.tapeStart+1] = env[b]
						} else {
							tapeOut[pl.tapeStart] = env[b]
						}
					case ast.OpAtan2:
						if a == b {
							tapeOut[pl.tapeStart] = env[a]
						} else {
							tapeOut[pl.tapeStart] = env[a]
							tapeOut[pl.tapeStart+1] = env[b]
						}
					}
				}

			case opSelect:
				dstExpr = g.bind("s", g.prim(ast.OpSelect, env[st.Args[0]], env[st.Args[1]], env[st.Args[2]]))
				if pl.tapeCount == 1 {
					tapeOut[pl.tapeStart] = env[st.Args[0]]
				}

			case opViewAt:
				arrVar, idxVar := st.Args[0], st.Args[1]
				dstExpr = g.bind("at", g.prim(ast.OpAt, env[arrVar], env[idxVar]))
				if pl.tapeCount > 0 {
					off := 0
					if _, isConst := fn.ConstInts[idxVar]; !isConst {
						tapeOut[pl.tapeStart] = env[idxVar]
						off = 1
					}
					if off < pl.tapeCount {
						ki, ke := g.freshParam("ki"), g.freshParam("ke")
						tapeOut[pl.tapeStart+off] = g.bind("ix", g.prim(ast.OpScan, env[arrVar],
							astInt(-1),
							astBlock([]string{ki, ke}, ast.Body{Result: g.prim(ast.OpAdd, astIdent(ki), astInt(1))}),
						))
					}
				}

			case opViewRotate:
				dstExpr = g.bind("rt", g.prim(ast.OpRotate, env[st.Args[0]], env[st.Args[1]]))
				if pl.tapeCount == 1 {
					tapeOut[pl.tapeStart] = env[st.Args[1]]
				}

			case opViewSlice:
				dstExpr = g.bind("sl", g.prim(ast.OpSlice, env[st.Args[0]], astInt(st.Start), astInt(st.DropLast)))
				if pl.tapeCount == 1 {
					ki, ke := g.freshParam("ki"), g.freshParam("ke")
					tapeOut[pl.tapeStart] = g.bind("ix", g.prim(ast.OpScan, env[st.Args[0]],
						astInt(-1),
						astBlock([]string{ki, ke}, ast.Body{Result: g.prim(ast.OpAdd, astIdent(ki), astInt(1))}),
					))
				}

			case opViewUpdated:
				dstExpr = g.bind("up", g.prim(ast.OpUpdated, env[st.Args[0]], env[st.Args[1]], env[st.Args[2]]))
				if pl.tapeCount == 1 {
					tapeOut[pl.tapeStart] = env[st.Args[1]]
				}

			case opViewShift3D:
				dstExpr = g.bind("s3", g.prim(ast.OpShift3D, env[st.Args[0]], env[st.Args[1]], env[st.Args[2]]))
				if pl.tapeCount == 2 {
					tapeOut[pl.tapeStart] = env[st.Args[1]]
					tapeOut[pl.tapeStart+1] = env[st.Args[2]]
				}

			case opBranch:
				if !act[st.Dst] {
					caps := make([]ast.Expr, len(st.Captures))
					for j, c := range st.Captures {
						caps[j] = env[c]
					}
					tg := g.subGen()
					tOut := emitPrimalOnly(tg, st.SubFn1, caps)
					fg := g.subGen()
					fOut := emitPrimalOnly(fg, st.SubFn2, caps)
					dstExpr = g.bind("br", g.prim(ast.OpIf, env[st.Args[0]],
						astBlock(nil, tg.finish(tOut)),
						astBlock(nil, fg.finish(fOut)),
					))
					break
				}
				caps := make([]ast.Expr, len(st.Captures))
				wMap := collectExprDimWitnesses(g.dialect, fn.VarShapes, env)
				for j, c := range st.Captures {
					caps[j] = env[c]
				}
				tTapeSh := packTapeTupleShape(pl.subAD1.TapeShapes)
				fTapeSh := packTapeTupleShape(pl.subAD2.TapeShapes)

				tg := g.subGen()
				tOut, tTapes, err := pl.subAD1.emitFwd(tg, caps)
				if err != nil {
					return ast.Expr{}, nil, err
				}
				if IsFloatKind(st.DstShape.Kind) && pl.subAD1.OutShape.Kind == KindInt {
					switch st.DstShape.Kind {
					case KindFloat:
						tOut = tg.bind("prom", tg.prim(ast.OpToF32, tOut))
					case KindFloat64:
						tOut = tg.bind("prom", tg.prim(ast.OpToF64, tOut))
					default:
						tOut = tg.bind("prom", tg.prim(ast.OpAdd, tOut, astFloat(0.0)))
					}
				}
				zFTape, err := buildZeroExpr(tg, fTapeSh, wMap)
				if err != nil {
					return ast.Expr{}, nil, err
				}
				tPair := astTuple2(tOut, astTuple2(packTapeTupleExpr(tTapes), zFTape))

				fg := g.subGen()
				fOut, fTapes, err := pl.subAD2.emitFwd(fg, caps)
				if err != nil {
					return ast.Expr{}, nil, err
				}
				if IsFloatKind(st.DstShape.Kind) && pl.subAD2.OutShape.Kind == KindInt {
					switch st.DstShape.Kind {
					case KindFloat:
						fOut = fg.bind("prom", fg.prim(ast.OpToF32, fOut))
					case KindFloat64:
						fOut = fg.bind("prom", fg.prim(ast.OpToF64, fOut))
					default:
						fOut = fg.bind("prom", fg.prim(ast.OpAdd, fOut, astFloat(0.0)))
					}
				}
				zTTape, err := buildZeroExpr(fg, tTapeSh, wMap)
				if err != nil {
					return ast.Expr{}, nil, err
				}
				fPair := astTuple2(fOut, astTuple2(zTTape, packTapeTupleExpr(fTapes)))

				brRes := g.bind("br", g.prim(ast.OpIf, env[st.Args[0]],
					astBlock(nil, tg.finish(tPair)),
					astBlock(nil, fg.finish(fPair)),
				))
				valOut, brTape := g.unpackPair(brRes)
				dstExpr = valOut
				tapeOut[pl.tapeStart] = env[st.Args[0]]
				tapeOut[pl.tapeStart+1] = brTape

			case opMap:
				if !act[st.Dst] {
					pe := g.freshParam("el")
					inExprs := []ast.Expr{astIdent(pe)}
					for _, c := range st.Captures {
						inExprs = append(inExprs, env[c])
					}
					sg := g.subGen()
					subOut := emitPrimalOnly(sg, st.SubFn1, inExprs)
					dstExpr = g.bind("mp", g.prim(ast.OpMap, env[st.Args[0]], astBlock([]string{pe}, sg.finish(subOut))))
					break
				}
				arrExpr := env[st.Args[0]]
				elTapeSh := packTapeTupleShape(pl.subAD1.TapeShapes)
				pe := g.freshParam("el")
				inExprs := []ast.Expr{astIdent(pe)}
				for _, c := range st.Captures {
					inExprs = append(inExprs, env[c])
				}
				sg := g.subGen()
				subOut, subTapes, err := pl.subAD1.emitFwd(sg, inExprs)
				if err != nil {
					return ast.Expr{}, nil, err
				}
				if elTapeSh.Kind == KindZeroCot {
					dstExpr = g.bind("mp", g.prim(ast.OpMap, arrExpr, astBlock([]string{pe}, sg.finish(subOut))))
					if pl.tapeCount == 1 {
						ki, ke := g.freshParam("ki"), g.freshParam("ke")
						tapeOut[pl.tapeStart] = g.bind("ix", g.prim(ast.OpScan, arrExpr,
							astInt(-1),
							astBlock([]string{ki, ke}, ast.Body{Result: g.prim(ast.OpAdd, astIdent(ki), astInt(1))}),
						))
					}
				} else {
					both := g.bind("mpb", g.prim(ast.OpMap, arrExpr,
						astBlock([]string{pe}, sg.finish(astTuple2(subOut, packTapeTupleExpr(subTapes)))),
					))
					p1, p2 := g.freshParam("p"), g.freshParam("p")
					g1 := g.subGen()
					l1, _ := g1.unpackPair(astIdent(p1))
					g2 := g.subGen()
					_, r2 := g2.unpackPair(astIdent(p2))
					dstExpr = g.bind("mp", g.prim(ast.OpMap, both, astBlock([]string{p1}, g1.finish(l1))))
					tapeOut[pl.tapeStart] = g.bind("mpt", g.prim(ast.OpMap, both, astBlock([]string{p2}, g2.finish(r2))))
				}

			case opZip:
				if !act[st.Dst] {
					pa, pb := g.freshParam("ea"), g.freshParam("eb")
					inExprs := []ast.Expr{astIdent(pa), astIdent(pb)}
					for _, c := range st.Captures {
						inExprs = append(inExprs, env[c])
					}
					sg := g.subGen()
					subOut := emitPrimalOnly(sg, st.SubFn1, inExprs)
					dstExpr = g.bind("zp", g.zipMap(env[st.Args[0]], env[st.Args[1]], pa, pb, sg.finish(subOut)))
					break
				}
				aExpr, bExpr := env[st.Args[0]], env[st.Args[1]]
				elTapeSh := packTapeTupleShape(pl.subAD1.TapeShapes)
				pa, pb := g.freshParam("ea"), g.freshParam("eb")
				inExprs := []ast.Expr{astIdent(pa), astIdent(pb)}
				for _, c := range st.Captures {
					inExprs = append(inExprs, env[c])
				}
				sg := g.subGen()
				subOut, subTapes, err := pl.subAD1.emitFwd(sg, inExprs)
				if err != nil {
					return ast.Expr{}, nil, err
				}
				if elTapeSh.Kind == KindZeroCot {
					dstExpr = g.bind("zp", g.zipMap(aExpr, bExpr, pa, pb, sg.finish(subOut)))
					if pl.tapeCount == 1 {
						ki, ke := g.freshParam("ki"), g.freshParam("ke")
						tapeOut[pl.tapeStart] = g.bind("ix", g.prim(ast.OpScan, aExpr,
							astInt(-1),
							astBlock([]string{ki, ke}, ast.Body{Result: g.prim(ast.OpAdd, astIdent(ki), astInt(1))}),
						))
					}
				} else {
					both := g.bind("zpb", g.zipMap(aExpr, bExpr, pa, pb, sg.finish(astTuple2(subOut, packTapeTupleExpr(subTapes)))))
					p1, p2 := g.freshParam("p"), g.freshParam("p")
					g1 := g.subGen()
					l1, _ := g1.unpackPair(astIdent(p1))
					g2 := g.subGen()
					_, r2 := g2.unpackPair(astIdent(p2))
					dstExpr = g.bind("zp", g.prim(ast.OpMap, both, astBlock([]string{p1}, g1.finish(l1))))
					tapeOut[pl.tapeStart] = g.bind("zpt", g.prim(ast.OpMap, both, astBlock([]string{p2}, g2.finish(r2))))
				}

			case opReduce:
				if !act[st.Dst] {
					pacc, pel := g.freshParam("acc"), g.freshParam("el")
					inPrimal := []ast.Expr{astIdent(pacc), astIdent(pel)}
					for _, c := range st.Captures {
						inPrimal = append(inPrimal, env[c])
					}
					pg := g.subGen()
					stepOut := emitPrimalOnly(pg, st.SubFn1, inPrimal)
					dstExpr = g.bind("red", g.prim(ast.OpFoldLeft, env[st.Args[0]], env[st.Args[1]],
						astBlock([]string{pacc, pel}, pg.finish(stepOut)),
					))
					break
				}
				arrExpr, initExpr := env[st.Args[0]], env[st.Args[1]]
				switch pl.redKind {
				case 1: // Additive parallel reduction
					pacc, pel := g.freshParam("acc"), g.freshParam("el")
					inPrimal := []ast.Expr{astIdent(pacc), astIdent(pel)}
					for _, c := range st.Captures {
						inPrimal = append(inPrimal, env[c])
					}
					pg := g.subGen()
					stepOut := emitPrimalOnly(pg, st.SubFn1, inPrimal)
					dstExpr = g.bind("red", g.prim(ast.OpFoldLeft, arrExpr, initExpr,
						astBlock([]string{pacc, pel}, pg.finish(stepOut)),
					))
					elTapeSh := packTapeTupleShape(pl.addAD.TapeShapes)
					if elTapeSh.Kind != KindZeroCot {
						pe := g.freshParam("el")
						dIns := []ast.Expr{astIdent(pe)}
						for _, c := range st.Captures {
							dIns = append(dIns, env[c])
						}
						tg := g.subGen()
						_, dTapes, err := pl.addAD.emitFwd(tg, dIns)
						if err != nil {
							return ast.Expr{}, nil, err
						}
						tapeOut[pl.tapeStart] = g.bind("adt", g.prim(ast.OpMap, arrExpr,
							astBlock([]string{pe}, tg.finish(packTapeTupleExpr(dTapes))),
						))
					} else if pl.tapeCount == 1 {
						ki, ke := g.freshParam("ki"), g.freshParam("ke")
						tapeOut[pl.tapeStart] = g.bind("ix", g.prim(ast.OpScan, arrExpr,
							astInt(-1),
							astBlock([]string{ki, ke}, ast.Body{Result: g.prim(ast.OpAdd, astIdent(ki), astInt(1))}),
						))
					}

				case 2: // Selection (`max`/`min`-like) parallel reduction
					caps := make([]ast.Expr, len(st.Captures))
					for j, c := range st.Captures {
						caps[j] = env[c]
					}
					wMap := collectExprDimWitnesses(g.dialect, fn.VarShapes, env)
					var selTapes []ast.Expr
					var err error
					dstExpr, selTapes, err = pl.selPlan.emitFwd(g, arrExpr, initExpr, caps, wMap)
					if err != nil {
						return ast.Expr{}, nil, err
					}
					for j, te := range selTapes {
						tapeOut[pl.tapeStart+j] = te
					}

				default: // General sequential fold via `OpScan`
					pacc, pel := g.freshParam("acc"), g.freshParam("el")
					inPrimal := []ast.Expr{astIdent(pacc), astIdent(pel)}
					for _, c := range st.Captures {
						inPrimal = append(inPrimal, env[c])
					}
					pg := g.subGen()
					stepOut := emitPrimalOnly(pg, st.SubFn1, inPrimal)
					states := g.bind("sts", g.prim(ast.OpScan, arrExpr, initExpr,
						astBlock([]string{pacc, pel}, pg.finish(stepOut)),
					))
					lastIdx := g.prim(ast.OpSub, g.prim(ast.OpSize, arrExpr), astInt(1))
					dstExpr = g.bind("red", g.prim(ast.OpAt, states, lastIdx))
					tapeOut[pl.tapeStart] = arrExpr
					tapeOut[pl.tapeStart+1] = initExpr
					tapeOut[pl.tapeStart+2] = states
					for j, c := range st.Captures {
						tapeOut[pl.tapeStart+3+j] = env[c]
					}
				}

			case opScan:
				arrExpr, initExpr := env[st.Args[0]], env[st.Args[1]]
				pacc, pel := g.freshParam("acc"), g.freshParam("el")
				inPrimal := []ast.Expr{astIdent(pacc), astIdent(pel)}
				for _, c := range st.Captures {
					inPrimal = append(inPrimal, env[c])
				}
				pg := g.subGen()
				stepOut := emitPrimalOnly(pg, st.SubFn1, inPrimal)
				dstExpr = g.bind("sc", g.prim(ast.OpScan, arrExpr, initExpr,
					astBlock([]string{pacc, pel}, pg.finish(stepOut)),
				))
				if act[st.Dst] {
					tapeOut[pl.tapeStart] = arrExpr
					tapeOut[pl.tapeStart+1] = initExpr
					tapeOut[pl.tapeStart+2] = dstExpr
					for j, c := range st.Captures {
						tapeOut[pl.tapeStart+3+j] = env[c]
					}
				}

			case opSolves:
				xRawExpr, tolExpr := env[st.Args[0]], env[st.Args[1]]
				ps := g.freshParam("s")
				inPrimal := []ast.Expr{astIdent(ps)}
				for _, c := range st.Captures {
					inPrimal = append(inPrimal, env[c])
				}
				pg := g.subGen()
				resOut := emitPrimalOnly(pg, st.SubFn1, inPrimal)
				// Retain `.solves` on `x*` in `fwd` so primal `FAULT_NOCONVERGE` checks run AND higher-order AD differentiates via IFT (§5.1)!
				dstExpr = g.bind("xs", g.prim(ast.OpSolves, xRawExpr, tolExpr,
					astBlock([]string{ps}, pg.finish(resOut)),
				))
				if act[st.Dst] {
					tapeOut[pl.tapeStart] = dstExpr
					for j, c := range st.Captures {
						tapeOut[pl.tapeStart+1+j] = env[c]
					}
				}

			case opCustomGrad:
				callArgs := make([]ast.Expr, len(st.Args))
				for j, a := range st.Args {
					callArgs[j] = env[a]
				}
				r := astIdent(st.CustomGrad.spec.Module)
				if act[st.Dst] {
					fwCall := g.bind("cfw", ast.Expr{
						Kind:         ast.ExprSend,
						Receiver:     &r,
						Selector:     st.CustomGrad.spec.FwdMethodSel,
						Args:         callArgs,
						SendKind:     ast.SendModuleMethod,
						TargetModule: st.CustomGrad.spec.Module,
					})
					yVal, tVal := g.unpackPair(fwCall)
					dstExpr = yVal
					tapeOut[pl.tapeStart] = tVal
					for d := 0; d < len(st.CustomGrad.spec.DimParams); d++ {
						tapeOut[pl.tapeStart+1+d] = callArgs[d]
					}
				} else {
					dstExpr = ast.Expr{
						Kind:         ast.ExprSend,
						Receiver:     &r,
						Selector:     st.CustomGrad.spec.MonoPrimalSel,
						Args:         callArgs,
						SendKind:     ast.SendModuleMethod,
						TargetModule: st.CustomGrad.spec.Module,
					}
				}
			}

			env[st.Dst] = g.bind("v", dstExpr)
		}

		stmtFwdGuards := computeANFFwdStmtGuards(fn, g.dialect)
		if len(stmtFwdGuards) > 0 {
			wMap := collectExprDimWitnesses(g.dialect, fn.VarShapes, env)
			guardCache := map[*fwdGuard]ast.Expr{}
			for i, st := range fn.Stmts {
				pl := plans[i]
				if pl.tapeCount == 0 {
					continue
				}
				fg := stmtFwdGuards[st.Dst]
				if fg == nil || fg.kind == fgTrue {
					continue
				}
				var condExpr ast.Expr
				if fg.kind != fgFalse {
					condExpr = emitFwdGuardExpr(g, env, fg, guardCache)
				}
				for k := pl.tapeStart; k < pl.tapeStart+pl.tapeCount; k++ {
					zExpr, zErr := buildZeroExpr(g, tapeShapes[k], wMap)
					if zErr != nil {
						return ast.Expr{}, nil, zErr
					}
					if fg.kind == fgFalse {
						tapeOut[k] = zExpr
					} else {
						tapeOut[k] = g.bind("tg", emitGatedSelectOrIfExpr(g, tapeShapes[k], condExpr, tapeOut[k], zExpr))
					}
				}
			}
		}

		return env[fn.Result], tapeOut, nil
	}

	ad.emitBwd = func(g *astGen, tapeExprs []ast.Expr, dOutExpr ast.Expr, outerWitness map[string]ast.Expr) ([]ast.Expr, error) {
		dimWitness := map[string]ast.Expr{}
		for k, v := range outerWitness {
			dimWitness[k] = v
		}
		registerShapeWitness(g, CotShape(fn.OutShape), dOutExpr, dimWitness)
		for idx, ts := range tapeShapes {
			registerShapeWitness(g, ts, tapeExprs[idx], dimWitness)
		}

		cots := map[string]*cotNode{}
		scatterPairs := map[string][]ast.Expr{}
		scatterGuarded := map[string]bool{}
		addCotNodeVar := func(vName string, delta *cotNode) error {
			if !act[vName] || cotNodeIsZero(delta) {
				return nil
			}
			sh := CotShape(fn.VarShapes[vName])
			if sh.Kind == KindZeroCot {
				return nil
			}
			merged, err := combineCotNodes(g, sh, cots[vName], delta, dimWitness)
			if err != nil {
				return err
			}
			cots[vName] = merged
			return nil
		}
		addCotGuarded := func(vName string, delta ast.Expr, guard *cotGuard) error {
			if !act[vName] || delta.Kind == ast.ExprZeroCot {
				return nil
			}
			sh := CotShape(fn.VarShapes[vName])
			if sh.Kind == KindZeroCot {
				return nil
			}
			dBound := g.bind("d", delta)
			return addCotNodeVar(vName, &cotNode{hasExpr: true, expr: dBound, guard: guard})
		}

		if act[fn.Result] && CotShape(fn.OutShape).Kind != KindZeroCot && dOutExpr.Kind != ast.ExprZeroCot {
			if err := addCotGuarded(fn.Result, dOutExpr, nil); err != nil {
				return nil, err
			}
		}

		// Reverse sweep over statements with structural-zero (`0_adj`) elision & guarded `select:else:` arm skipping (§4.3 item 4, §6.1)!
		for i := len(fn.Stmts) - 1; i >= 0; i-- {
			st := fn.Stmts[i]
			pl := plans[i]

			dn := cots[st.Dst]
			if cotNodeIsZero(dn) {
				continue
			}
			dstCotSh := CotShape(st.DstShape)

			switch st.Op {
			case opPairMake:
				a, b := st.Args[0], st.Args[1]
				dl, dr := splitCotPair(g, dn, dstCotSh)
				if err := addCotNodeVar(a, dl); err != nil {
					return nil, err
				}
				if err := addCotNodeVar(b, dr); err != nil {
					return nil, err
				}

			case opPairLeft:
				p := st.Args[0]
				if act[p] {
					if err := addCotNodeVar(p, &cotNode{left: dn, right: &cotNode{isZero: true}}); err != nil {
						return nil, err
					}
				}

			case opPairRight:
				p := st.Args[0]
				if act[p] {
					if err := addCotNodeVar(p, &cotNode{left: &cotNode{isZero: true}, right: dn}); err != nil {
						return nil, err
					}
				}

			case opShapeMake:
				for idx, fVar := range st.Args {
					fSh := fn.VarShapes[fVar]
					if act[fVar] && shapeHasFloat(fSh) {
						fldNode := extractCotShapeField(g, dn, dstCotSh, idx)
						slotSh := dstCotSh.SlotShapes[idx]
						wantCotSh := CotShape(fSh)
						if !slotSh.Equal(wantCotSh) && !cotNodeIsZero(fldNode) {
							fe, err := materializeCotNode(g, fldNode, slotSh, dimWitness)
							if err != nil {
								return nil, err
							}
							fldNode = &cotNode{
								hasExpr: true,
								expr:    coerceSlotToCotShape(g, fe, slotSh, wantCotSh),
								guard:   fldNode.guard,
							}
						}
						if err := addCotNodeVar(fVar, fldNode); err != nil {
							return nil, err
						}
					}
				}

			case opShapeGet:
				sVar := st.Args[0]
				if act[sVar] {
					sSh := CotShape(fn.VarShapes[sVar])
					fields := make([]*cotNode, len(sSh.SlotShapes))
					for idx := range sSh.SlotShapes {
						if idx == st.SlotIdx {
							sl := sSh.SlotShapes[idx]
							fldNode := dn
							if !sl.Equal(dstCotSh) && !cotNodeIsZero(dn) {
								dv, err := materializeCotNode(g, dn, dstCotSh, dimWitness)
								if err != nil {
									return nil, err
								}
								coerced, err := coerceCotToSlotShape(g, dv, dstCotSh, sl, dimWitness)
								if err != nil {
									return nil, err
								}
								fldNode = &cotNode{hasExpr: true, expr: coerced, guard: dn.guard}
							}
							fields[idx] = fldNode
						} else {
							fields[idx] = &cotNode{isZero: true}
						}
					}
					if err := addCotNodeVar(sVar, &cotNode{fields: fields}); err != nil {
						return nil, err
					}
				}

			case opSelect:
				tVar, fVar := st.Args[1], st.Args[2]
				condVal := g.bind("sc", tapeExprs[pl.tapeStart])
				if act[tVar] {
					tGuard := &cotGuard{expr: condVal, base: condVal.Sym, neg: false}
					tm, err := maskCotNodeBySelect(g, condVal, true, dn, dstCotSh, tGuard, dimWitness)
					if err != nil {
						return nil, err
					}
					if err := addCotNodeVar(tVar, tm); err != nil {
						return nil, err
					}
				}
				if act[fVar] {
					notCond := g.bind("nc", g.prim(ast.OpNot, condVal))
					fGuard := &cotGuard{expr: notCond, base: condVal.Sym, neg: true}
					fm, err := maskCotNodeBySelect(g, condVal, false, dn, dstCotSh, fGuard, dimWitness)
					if err != nil {
						return nil, err
					}
					if err := addCotNodeVar(fVar, fm); err != nil {
						return nil, err
					}
				}

			case opUnary:
				x := st.Args[0]
				if !act[x] {
					continue
				}
				dv, err := materializeCotNode(g, dn, dstCotSh, dimWitness)
				if err != nil {
					return nil, err
				}
				stmtGuard, _ := cotNodeEffectiveGuard(g, dn)
				switch st.Prim {
				case ast.OpToF32, ast.OpToF64:
					if err := addCotGuarded(x, buildCastCotExpr(g, dv, dstCotSh, CotShape(fn.VarShapes[x])), stmtGuard); err != nil {
						return nil, err
					}
				case ast.OpNeg:
					if err := addCotGuarded(x, g.prim(ast.OpNeg, dv), stmtGuard); err != nil {
						return nil, err
					}
				default:
					err := runGuardedStmtBwd(g, stmtGuard, dimWitness, fn, act, addCotGuarded, func(eg *astGen, emitAdd func(string, ast.Expr)) error {
						switch st.Prim {
						case ast.OpSin:
							xVal := tapeExprs[pl.tapeStart]
							emitAdd(x, eg.prim(ast.OpMul, dv, eg.prim(ast.OpCos, xVal)))
						case ast.OpCos:
							xVal := tapeExprs[pl.tapeStart]
							emitAdd(x, eg.prim(ast.OpNeg, eg.prim(ast.OpMul, dv, eg.prim(ast.OpSin, xVal))))
						case ast.OpExp:
							yVal := tapeExprs[pl.tapeStart]
							emitAdd(x, eg.prim(ast.OpMul, dv, yVal))
						case ast.OpSqrt:
							yVal := tapeExprs[pl.tapeStart]
							zLit := eg.floatLit(dstCotSh.Kind, 0.0)
							oneLit := eg.floatLit(dstCotSh.Kind, 1.0)
							twoLit := eg.floatLit(dstCotSh.Kind, 2.0)
							safeDen := eg.prim(ast.OpSelect, eg.prim(ast.OpGt, yVal, zLit),
								eg.prim(ast.OpMul, twoLit, yVal),
								oneLit,
							)
							emitAdd(x, eg.prim(ast.OpSelect, eg.prim(ast.OpGt, yVal, zLit),
								eg.prim(ast.OpDiv, dv, safeDen),
								zLit,
							))
						case ast.OpLn:
							xVal := tapeExprs[pl.tapeStart]
							zLit := eg.floatLit(dstCotSh.Kind, 0.0)
							emitAdd(x, eg.prim(ast.OpIf, eg.prim(ast.OpGt, xVal, zLit),
								astBlock(nil, ast.Body{Result: eg.prim(ast.OpDiv, dv, xVal)}),
								astBlock(nil, ast.Body{Result: eg.prim(ast.OpLn, xVal)}),
							))
						case ast.OpRsqrt:
							rVal := tapeExprs[pl.tapeStart]
							negHalf := eg.floatLit(dstCotSh.Kind, -0.5)
							s1 := eg.bind("rs1", eg.prim(ast.OpMul, eg.prim(ast.OpMul, negHalf, dv), rVal))
							s2 := eg.bind("rs2", eg.prim(ast.OpMul, s1, rVal))
							emitAdd(x, eg.prim(ast.OpMul, s2, rVal))
						}
						return nil
					})
					if err != nil {
						return nil, err
					}
				}

			case opBinary:
				a, b := st.Args[0], st.Args[1]
				if !IsFloatKind(st.DstShape.Kind) {
					continue
				}
				dv, err := materializeCotNode(g, dn, dstCotSh, dimWitness)
				if err != nil {
					return nil, err
				}
				stmtGuard, _ := cotNodeEffectiveGuard(g, dn)
				switch st.Prim {
				case ast.OpAdd:
					if err := addCotGuarded(a, dv, stmtGuard); err != nil {
						return nil, err
					}
					if err := addCotGuarded(b, dv, stmtGuard); err != nil {
						return nil, err
					}
				case ast.OpSub:
					if err := addCotGuarded(a, dv, stmtGuard); err != nil {
						return nil, err
					}
					if err := addCotGuarded(b, g.prim(ast.OpNeg, dv), stmtGuard); err != nil {
						return nil, err
					}
				default:
					err := runGuardedStmtBwd(g, stmtGuard, dimWitness, fn, act, addCotGuarded, func(eg *astGen, emitAdd func(string, ast.Expr)) error {
						switch st.Prim {
						case ast.OpMul:
							if act[a] && act[b] {
								if a == b {
									aVal := tapeExprs[pl.tapeStart]
									prod := eg.bind("sqd", eg.prim(ast.OpMul, dv, aVal))
									emitAdd(a, eg.prim(ast.OpAdd, prod, prod))
								} else {
									aVal := tapeExprs[pl.tapeStart]
									bVal := tapeExprs[pl.tapeStart+1]
									emitAdd(a, eg.prim(ast.OpMul, dv, bVal))
									emitAdd(b, eg.prim(ast.OpMul, dv, aVal))
								}
							} else if act[a] {
								bVal := tapeExprs[pl.tapeStart]
								emitAdd(a, eg.prim(ast.OpMul, dv, bVal))
							} else if act[b] {
								aVal := tapeExprs[pl.tapeStart]
								emitAdd(b, eg.prim(ast.OpMul, dv, aVal))
							}
						case ast.OpDiv:
							if act[b] {
								aVal := tapeExprs[pl.tapeStart]
								bVal := tapeExprs[pl.tapeStart+1]
								if act[a] {
									emitAdd(a, eg.prim(ast.OpDiv, dv, bVal))
								}
								emitAdd(b, eg.prim(ast.OpNeg, eg.prim(ast.OpDiv, eg.prim(ast.OpMul, dv, aVal), eg.prim(ast.OpMul, bVal, bVal))))
							} else if act[a] {
								bVal := tapeExprs[pl.tapeStart]
								emitAdd(a, eg.prim(ast.OpDiv, dv, bVal))
							}
						case ast.OpAtan2:
							yVal := tapeExprs[pl.tapeStart]
							xVal := yVal
							if a != b {
								xVal = tapeExprs[pl.tapeStart+1]
							}
							castOp := ast.OpToF32
							if dstCotSh.Kind == KindFloat64 {
								castOp = ast.OpToF64
							}
							if fn.VarShapes[a].Kind == KindInt {
								yVal = eg.bind("ayf", eg.prim(castOp, yVal))
							}
							if fn.VarShapes[b].Kind == KindInt {
								xVal = eg.bind("axf", eg.prim(castOp, xVal))
							}
							zLit := eg.floatLit(dstCotSh.Kind, 0.0)
							oneLit := eg.floatLit(dstCotSh.Kind, 1.0)
							ay := eg.bind("ay", eg.prim(ast.OpSelect, eg.prim(ast.OpLt, yVal, zLit), eg.prim(ast.OpNeg, yVal), yVal))
							ax := eg.bind("ax", eg.prim(ast.OpSelect, eg.prim(ast.OpLt, xVal, zLit), eg.prim(ast.OpNeg, xVal), xVal))
							mVal := eg.bind("am", eg.prim(ast.OpSelect, eg.prim(ast.OpGt, ax, ay), ax, ay))
							nz := eg.bind("anz", eg.prim(ast.OpGt, mVal, zLit))
							safeM := eg.bind("asm", eg.prim(ast.OpSelect, nz, mVal, oneLit))
							sx := eg.bind("asx", eg.prim(ast.OpDiv, xVal, safeM))
							sy := eg.bind("asy", eg.prim(ast.OpDiv, yVal, safeM))
							sr2 := eg.bind("asr", eg.prim(ast.OpSelect, nz,
								eg.prim(ast.OpAdd, eg.prim(ast.OpMul, sx, sx), eg.prim(ast.OpMul, sy, sy)),
								oneLit,
							))
							if act[a] {
								dy := eg.prim(ast.OpSelect, nz,
									eg.prim(ast.OpDiv, eg.prim(ast.OpMul, eg.prim(ast.OpDiv, sx, sr2), dv), safeM),
									zLit,
								)
								emitAdd(a, dy)
							}
							if act[b] {
								dx := eg.prim(ast.OpSelect, nz,
									eg.prim(ast.OpDiv, eg.prim(ast.OpMul, eg.prim(ast.OpDiv, eg.prim(ast.OpNeg, sy), sr2), dv), safeM),
									zLit,
								)
								emitAdd(b, dx)
							}
						}
						return nil
					})
					if err != nil {
						return nil, err
					}
				}

			case opBranch:
				if len(st.Captures) == 0 {
					continue
				}
				dv, err := materializeCotNode(g, dn, dstCotSh, dimWitness)
				if err != nil {
					return nil, err
				}
				stmtGuard, _ := cotNodeEffectiveGuard(g, dn)
				subAct1 := computeEffectiveActivity(st.SubFn1)
				subAct2 := computeEffectiveActivity(st.SubFn2)
				condBound := g.bind("bcond", tapeExprs[pl.tapeStart])
				tGuard := &cotGuard{expr: condBound, base: condBound.Sym, neg: false}
				var fGuard *cotGuard

				var activeCapIdx []int
				var activeCapCotShapes []Shape
				var activeCapIsScatter []bool
				anyScatterCap := false
				for ci, cVar := range st.Captures {
					if act[cVar] && CotShape(fn.VarShapes[cVar]).Kind != KindZeroCot {
						activeCapIdx = append(activeCapIdx, ci)
						activeCapCotShapes = append(activeCapCotShapes, CotShape(fn.VarShapes[cVar]))
						sc := isScatterCap[cVar]
						activeCapIsScatter = append(activeCapIsScatter, sc)
						if sc {
							anyScatterCap = true
						}
					}
				}
				if len(activeCapIdx) == 0 {
					continue
				}

				capDeltas := make([]ast.Expr, len(activeCapIdx))
				if !anyScatterCap {
					err = runGuardedStmtBwd(g, stmtGuard, dimWitness, fn, act, func(vn string, d ast.Expr, cg *cotGuard) error {
						for k, ci := range activeCapIdx {
							if st.Captures[ci] == vn {
								capDeltas[k] = d
								return nil
							}
						}
						return addCotGuarded(vn, d, cg)
					}, func(eg *astGen, emitAdd func(string, ast.Expr)) error {
						tTapePacked, fTapePacked := eg.unpackPair(tapeExprs[pl.tapeStart+1])

						tg := eg.subGen()
						tTapes := unpackTapeTupleExpr(tg, tTapePacked, pl.subAD1.TapeShapes)
						tGrads, err := pl.subAD1.emitBwd(tg, tTapes, dv, dimWitness)
						if err != nil {
							return err
						}
						tActive := make([]ast.Expr, len(activeCapIdx))
						for k, ci := range activeCapIdx {
							tActive[k] = tGrads[ci]
						}

						fg := eg.subGen()
						fTapes := unpackTapeTupleExpr(fg, fTapePacked, pl.subAD2.TapeShapes)
						fGrads, err := pl.subAD2.emitBwd(fg, fTapes, dv, dimWitness)
						if err != nil {
							return err
						}
						fActive := make([]ast.Expr, len(activeCapIdx))
						for k, ci := range activeCapIdx {
							fActive[k] = fGrads[ci]
						}

						brCot := eg.bind("brc", eg.prim(ast.OpIf, condBound,
							astBlock(nil, tg.finish(packTapeTupleExpr(tActive))),
							astBlock(nil, fg.finish(packTapeTupleExpr(fActive))),
						))
						unpacked := unpackTapeTupleExpr(eg, brCot, activeCapCotShapes)
						for k, ci := range activeCapIdx {
							emitAdd(st.Captures[ci], unpacked[k])
						}
						return nil
					})
					if err != nil {
						return nil, err
					}
				} else {
					// Branch has at least one scatter-captured runtime buffer. Emit the branch cotangent
					// (and any outer `stmtGuard`) directly in `g` so scatter pair expressions stay in scope
					// even when `stmtGuard != nil` and no other capture is active.
					bg := g.subGen()
					tTapePacked, fTapePacked := bg.unpackPair(tapeExprs[pl.tapeStart+1])

					tg := bg.subGen()
					tTapes := unpackTapeTupleExpr(tg, tTapePacked, pl.subAD1.TapeShapes)
					tGrads, err := pl.subAD1.emitBwd(tg, tTapes, dv, dimWitness)
					if err != nil {
						return nil, err
					}

					fg := bg.subGen()
					fTapes := unpackTapeTupleExpr(fg, fTapePacked, pl.subAD2.TapeShapes)
					fGrads, err := pl.subAD2.emitBwd(fg, fTapes, dv, dimWitness)
					if err != nil {
						return nil, err
					}

					unpackScatterList := func(sg *astGen, expr ast.Expr, cnt int) []ast.Expr {
						if cnt <= 0 {
							return nil
						}
						if cnt == 1 {
							return []ast.Expr{expr}
						}
						b := sg.bind("sba", expr)
						ps := make([]ast.Expr, cnt)
						for j := 0; j < cnt; j++ {
							ps[j] = sg.bind("sbp", sg.prim(ast.OpAt, b, astInt(j)))
						}
						return ps
					}
					padScatter := func(sg *astGen, pairs []ast.Expr, want int, elCotSh Shape) (ast.Expr, error) {
						zEl, err := buildZeroExpr(sg, elCotSh, dimWitness)
						if err != nil {
							return ast.Expr{}, err
						}
						for len(pairs) < want {
							pairs = append(pairs, astTuple2(astInt(0), zEl))
						}
						if want == 1 {
							return pairs[0], nil
						}
						return ast.MakePrimSend(sg.dialect, ast.OpArrLit, nil, pairs...), nil
					}

					capScatterCounts := make([]int, len(activeCapIdx))
					capScatterGuarded := make([]bool, len(activeCapIdx))
					var packIdx []int
					var tPacked, fPacked []ast.Expr
					var packShapes []Shape
					for k, ci := range activeCapIdx {
						if !activeCapIsScatter[k] {
							packIdx = append(packIdx, k)
							tPacked = append(tPacked, tGrads[ci])
							fPacked = append(fPacked, fGrads[ci])
							packShapes = append(packShapes, activeCapCotShapes[k])
							continue
						}
						rt := pl.subAD1.ParamScatterCounts[ci]
						re := pl.subAD2.ParamScatterCounts[ci]
						rmax := rt
						if re > rmax {
							rmax = re
						}
						capScatterCounts[k] = rmax
						if rt != re || stmtGuard != nil || pl.subAD1.ParamScatterGuarded[ci] || pl.subAD2.ParamScatterGuarded[ci] {
							capScatterGuarded[k] = true
						}
						if rmax == 0 {
							continue
						}
						elCotSh := CotShape(*fn.VarShapes[st.Captures[ci]].Elem)
						pairSh := PairShape(ScalarShape(KindInt), elCotSh)
						rSh := pairSh
						if rmax > 1 {
							rSh = ArrayShape(rmax, pairSh)
						}
						tp, err := padScatter(tg, unpackScatterList(tg, tGrads[ci], rt), rmax, elCotSh)
						if err != nil {
							return nil, err
						}
						fp, err := padScatter(fg, unpackScatterList(fg, fGrads[ci], re), rmax, elCotSh)
						if err != nil {
							return nil, err
						}
						packIdx = append(packIdx, k)
						tPacked = append(tPacked, tp)
						fPacked = append(fPacked, fp)
						packShapes = append(packShapes, rSh)
					}

					if len(packIdx) > 0 {
						innerIf := bg.prim(ast.OpIf, condBound,
							astBlock(nil, tg.finish(packTapeTupleExpr(tPacked))),
							astBlock(nil, fg.finish(packTapeTupleExpr(fPacked))),
						)
						var brCot ast.Expr
						if stmtGuard == nil {
							g.temps = append(g.temps, bg.temps...)
							g.stmts = append(g.stmts, bg.stmts...)
							brCot = g.bind("brc", innerIf)
						} else {
							zg := g.subGen()
							zPacked := make([]ast.Expr, len(packIdx))
							for pi, k := range packIdx {
								ci := activeCapIdx[k]
								if activeCapIsScatter[k] {
									elCotSh := CotShape(*fn.VarShapes[st.Captures[ci]].Elem)
									zp, err := padScatter(zg, nil, capScatterCounts[k], elCotSh)
									if err != nil {
										return nil, err
									}
									zPacked[pi] = zp
								} else {
									ze, err := buildZeroExpr(zg, packShapes[pi], dimWitness)
									if err != nil {
										return nil, err
									}
									zPacked[pi] = ze
								}
							}
							brCot = g.bind("brc", g.prim(ast.OpIf, stmtGuard.expr,
								astBlock(nil, bg.finish(innerIf)),
								astBlock(nil, zg.finish(packTapeTupleExpr(zPacked))),
							))
						}
						unpacked := unpackTapeTupleExpr(g, brCot, packShapes)
						for pi, k := range packIdx {
							ci := activeCapIdx[k]
							if !activeCapIsScatter[k] {
								capDeltas[k] = unpacked[pi]
								continue
							}
							rmax := capScatterCounts[k]
							cVar := st.Captures[ci]
							if capScatterGuarded[k] || stmtGuard != nil {
								scatterGuarded[cVar] = true
							}
							if rmax == 1 {
								scatterPairs[cVar] = append(scatterPairs[cVar], unpacked[pi])
							} else {
								arrB := g.bind("bsa", unpacked[pi])
								for j := 0; j < rmax; j++ {
									scatterPairs[cVar] = append(scatterPairs[cVar], g.bind("bsel", g.prim(ast.OpAt, arrB, astInt(j))))
								}
							}
						}
					}
				}
				for k, ci := range activeCapIdx {
					if activeCapIsScatter[k] {
						continue
					}
					if capDeltas[k].Kind == ast.ExprZeroCot || (capDeltas[k].Kind == 0 && capDeltas[k].Sym == "") {
						continue
					}
					tLive := ci < len(st.SubFn1.Params) && subAct1[st.SubFn1.Params[ci].Name]
					fLive := ci < len(st.SubFn2.Params) && subAct2[st.SubFn2.Params[ci].Name]
					if !tLive && !fLive {
						continue
					}
					effG := stmtGuard
					ok := true
					if tLive && !fLive {
						effG, ok = andCotGuards(g, stmtGuard, tGuard)
					} else if !tLive && fLive {
						if fGuard == nil {
							nc := g.bind("nbcond", g.prim(ast.OpNot, condBound))
							fGuard = &cotGuard{expr: nc, base: condBound.Sym, neg: true}
						}
						effG, ok = andCotGuards(g, stmtGuard, fGuard)
					}
					if !ok {
						continue
					}
					if err := addCotGuarded(st.Captures[ci], capDeltas[k], effG); err != nil {
						return nil, err
					}
				}

			default:
				dv, err := materializeCotNode(g, dn, dstCotSh, dimWitness)
				if err != nil {
					return nil, err
				}
				stmtGuard, _ := cotNodeEffectiveGuard(g, dn)
				if st.Op == opViewAt && isScatterCap[st.Args[0]] {
					arrVar, idxVar := st.Args[0], st.Args[1]
					if !act[arrVar] {
						continue
					}
					arrSh := fn.VarShapes[arrVar]
					var idxExpr ast.Expr
					if cIdx, isConst := fn.ConstInts[idxVar]; isConst {
						idxExpr = astInt(cIdx)
					} else {
						idxExpr = tapeExprs[pl.tapeStart]
					}
					elCotSh := CotShape(*arrSh.Elem)
					if stmtGuard != nil {
						zEl, zErr := buildZeroExpr(g, elCotSh, dimWitness)
						if zErr != nil {
							return nil, zErr
						}
						safeIdx := g.bind("si", g.prim(ast.OpSelect, stmtGuard.expr, idxExpr, astInt(0)))
						safeDv := g.bind("sd", g.condMux(stmtGuard.expr, dv, zEl, elCotSh))
						scatterPairs[arrVar] = append(scatterPairs[arrVar], g.bind("sp", astTuple2(safeIdx, safeDv)))
						scatterGuarded[arrVar] = true
					} else {
						scatterPairs[arrVar] = append(scatterPairs[arrVar], g.bind("sp", astTuple2(idxExpr, dv)))
					}
					continue
				}
				err = runGuardedStmtBwd(g, stmtGuard, dimWitness, fn, act, addCotGuarded, func(eg *astGen, emitAdd func(string, ast.Expr)) error {
					switch st.Op {
					case opViewAt:
						arrVar, idxVar := st.Args[0], st.Args[1]
						if !act[arrVar] {
							return nil
						}
						arrSh := fn.VarShapes[arrVar]
						var idxExpr ast.Expr
						if cIdx, isConst := fn.ConstInts[idxVar]; isConst {
							idxExpr = astInt(cIdx)
						} else {
							idxExpr = tapeExprs[pl.tapeStart]
						}
						indices, err := buildIndicesExpr(eg, arrSh, dimWitness)
						if err != nil {
							return err
						}
						elCotSh := CotShape(*arrSh.Elem)
						zEl, err := buildZeroExpr(eg, elCotSh, dimWitness)
						if err != nil {
							return err
						}
						zElBound := eg.bind("za", zEl)
						pi := eg.freshParam("i")
						oneHot := eg.prim(ast.OpMap, indices,
							astBlock([]string{pi}, ast.Body{
								Result: eg.condMux(eg.prim(ast.OpEq, astIdent(pi), idxExpr), dv, zElBound, elCotSh),
							}),
						)
						emitAdd(arrVar, oneHot)

					case opViewRotate:
						arrVar, kVar := st.Args[0], st.Args[1]
						if !act[arrVar] {
							return nil
						}
						var negK ast.Expr
						if ck, isConst := fn.ConstInts[kVar]; isConst {
							negK = astInt(-ck)
						} else {
							negK = eg.prim(ast.OpNeg, tapeExprs[pl.tapeStart])
						}
						emitAdd(arrVar, eg.prim(ast.OpRotate, dv, negK))

					case opViewSlice:
						arrVar := st.Args[0]
						if !act[arrVar] {
							return nil
						}
						arrSh := fn.VarShapes[arrVar]
						indices, err := buildIndicesExpr(eg, arrSh, dimWitness)
						if err != nil {
							return err
						}
						var nExpr ast.Expr
						if arrSh.ArrayLen > 0 {
							nExpr = astInt(arrSh.ArrayLen)
						} else {
							nExpr = eg.prim(ast.OpSize, indices)
						}
						elCotSh := CotShape(*arrSh.Elem)
						zEl, err := buildZeroExpr(eg, elCotSh, dimWitness)
						if err != nil {
							return err
						}
						zElBound := eg.bind("zsl", zEl)
						pi := eg.freshParam("i")
						inRange := eg.prim(ast.OpAnd,
							eg.prim(ast.OpGe, astIdent(pi), astInt(st.Start)),
							eg.prim(ast.OpLt, astIdent(pi), eg.prim(ast.OpSub, nExpr, astInt(st.DropLast))),
						)
						padded := eg.prim(ast.OpMap, indices,
							astBlock([]string{pi}, ast.Body{
								Result: eg.prim(ast.OpIf, inRange,
									astBlock(nil, ast.Body{Result: eg.prim(ast.OpAt, dv, eg.prim(ast.OpSub, astIdent(pi), astInt(st.Start)))}),
									astBlock(nil, ast.Body{Result: zElBound}),
								),
							}),
						)
						emitAdd(arrVar, padded)

					case opViewUpdated:
						arrVar, idxVar, valVar := st.Args[0], st.Args[1], st.Args[2]
						arrSh := fn.VarShapes[arrVar]
						elCotSh := CotShape(*arrSh.Elem)
						if elCotSh.Kind == KindZeroCot || (!act[arrVar] && !act[valVar]) {
							return nil
						}
						zEl, err := buildZeroExpr(eg, elCotSh, dimWitness)
						if err != nil {
							return err
						}
						zElBound := eg.bind("zu", zEl)
						if cIdx, isConst := fn.ConstInts[idxVar]; isConst && arrSh.ArrayLen > 0 {
							if cIdx >= 0 && cIdx < arrSh.ArrayLen {
								if act[valVar] {
									emitAdd(valVar, eg.prim(ast.OpAt, dv, astInt(cIdx)))
								}
								if act[arrVar] {
									emitAdd(arrVar, eg.prim(ast.OpUpdated, dv, astInt(cIdx), zElBound))
								}
							} else if act[arrVar] {
								emitAdd(arrVar, dv)
							}
							return nil
						}
						idxExpr := tapeExprs[pl.tapeStart]
						indices, err := buildIndicesExpr(eg, arrSh, dimWitness)
						if err != nil {
							return err
						}
						var nExpr ast.Expr
						if arrSh.ArrayLen > 0 {
							nExpr = astInt(arrSh.ArrayLen)
						} else {
							nExpr = eg.prim(ast.OpSize, indices)
						}
						inBounds := eg.bind("uok", eg.prim(ast.OpAnd,
							eg.prim(ast.OpGe, idxExpr, astInt(0)),
							eg.prim(ast.OpLt, idxExpr, nExpr),
						))
						if act[valVar] {
							safeReadIdx := eg.prim(ast.OpSelect, inBounds, idxExpr, astInt(0))
							dVal := eg.condMux(inBounds, eg.prim(ast.OpAt, dv, safeReadIdx), zElBound, elCotSh)
							emitAdd(valVar, dVal)
						}
						if act[arrVar] {
							if arrSh.ArrayLen > 0 {
								safeUpdIdx := eg.prim(ast.OpSelect, inBounds, idxExpr, astInt(0))
								replEl := eg.condMux(inBounds, zElBound, eg.prim(ast.OpAt, dv, astInt(0)), elCotSh)
								emitAdd(arrVar, eg.prim(ast.OpUpdated, dv, safeUpdIdx, replEl))
							} else {
								pi := eg.freshParam("i")
								dArr := eg.prim(ast.OpMap, indices,
									astBlock([]string{pi}, ast.Body{
										Result: eg.condMux(eg.prim(ast.OpEq, astIdent(pi), idxExpr), zElBound, eg.prim(ast.OpAt, dv, astIdent(pi)), elCotSh),
									}),
								)
								emitAdd(arrVar, dArr)
							}
						}

					case opViewShift3D:
						arrVar := st.Args[0]
						if !act[arrVar] {
							return nil
						}
						dimsExpr := tapeExprs[pl.tapeStart]
						deltaExpr := tapeExprs[pl.tapeStart+1]
						dParts := eg.unpackTuple(deltaExpr, 3)
						negDelta := astMakeTuple([]ast.Expr{
							eg.prim(ast.OpNeg, dParts[0]),
							eg.prim(ast.OpNeg, dParts[1]),
							eg.prim(ast.OpNeg, dParts[2]),
						})
						emitAdd(arrVar, eg.prim(ast.OpShift3D, dv, dimsExpr, negDelta))

					case opMap:
						return emitMapOrZipBwd(eg, fn, st, pl.subAD1, tapeExprs, pl.tapeStart, dv, dimWitness, act, emitAdd, false)

					case opZip:
						return emitMapOrZipBwd(eg, fn, st, pl.subAD1, tapeExprs, pl.tapeStart, dv, dimWitness, act, emitAdd, true)

					case opReduce:
						switch pl.redKind {
						case 1:
							arrVar, initVar := st.Args[0], st.Args[1]
							emitAdd(initVar, dv)
							fakeMapStmt := anfStmt{
								Dst:      st.Dst,
								DstShape: ArrayShape(fn.VarShapes[arrVar].ArrayLen, st.DstShape),
								Op:       opMap,
								Args:     []string{arrVar},
								Captures: st.Captures,
							}
							if fn.VarShapes[arrVar].ArrayLen == 0 {
								fakeMapStmt.DstShape = SymbolicArrayShape(fn.VarShapes[arrVar].DimSym, st.DstShape)
							}
							indices, err := buildIndicesExpr(eg, fn.VarShapes[arrVar], dimWitness)
							if err != nil {
								return err
							}
							pi := eg.freshParam("bi")
							dvArr := eg.bind("dva", eg.prim(ast.OpMap, indices,
								astBlock([]string{pi}, ast.Body{Result: dv}),
							))
							return emitMapOrZipBwd(eg, fn, fakeMapStmt, pl.addAD, tapeExprs, pl.tapeStart, dvArr, dimWitness, act, emitAdd, false)

						case 2:
							tSlice := tapeExprs[pl.tapeStart : pl.tapeStart+pl.tapeCount]
							dArr, dInit, dCaps, err := pl.selPlan.emitBwd(eg, tSlice, dv, dimWitness)
							if err != nil {
								return err
							}
							emitAdd(st.Args[0], dArr)
							emitAdd(st.Args[1], dInit)
							for ci, cVar := range st.Captures {
								emitAdd(cVar, dCaps[ci])
							}
							return nil

						default:
							return emitScanOrGeneralReduceBwd(eg, fn, st, pl.subAD1, tapeExprs, pl.tapeStart, dv, dimWitness, act, emitAdd, true)
						}

					case opScan:
						return emitScanOrGeneralReduceBwd(eg, fn, st, pl.subAD1, tapeExprs, pl.tapeStart, dv, dimWitness, act, emitAdd, false)

					case opSolves:
						return emitSolvesIFTBwd(eg, fn, st, pl.subAD1, pl.subAD2, tapeExprs, pl.tapeStart, dv, dimWitness, act, emitAdd)

					case opCustomGrad:
						return emitScalaCustomGradBwd(eg, fn, st, tapeExprs, pl.tapeStart, dv, dstCotSh, act, emitAdd)
					}
					return nil
				})
				if err != nil {
					return nil, err
				}
			}
		}

		// Assemble parameter cotangents!
		out := make([]ast.Expr, len(fn.Params))
		for pi, p := range fn.Params {
			if p.ScatterCap && p.Active {
				pairs := scatterPairs[p.Name]
				ad.ParamScatterCounts[pi] = len(pairs)
				ad.ParamScatterGuarded[pi] = scatterGuarded[p.Name]
				switch len(pairs) {
				case 0:
					out[pi] = astZeroCot()
				case 1:
					out[pi] = pairs[0]
				default:
					out[pi] = g.bind("sca", ast.MakePrimSend(g.dialect, ast.OpArrLit, nil, pairs...))
				}
				continue
			}
			cotSh := CotShape(p.Shape)
			if !p.Active || cotSh.Kind == KindZeroCot {
				out[pi] = astZeroCot()
				continue
			}
			pn := cots[p.Name]
			if !cotNodeIsZero(pn) {
				pe, err := materializeCotNode(g, pn, cotSh, dimWitness)
				if err != nil {
					return nil, err
				}
				out[pi] = pe
			} else {
				z, err := buildZeroExpr(g, cotSh, dimWitness)
				if err != nil {
					return nil, err
				}
				out[pi] = g.bind("zp", z)
			}
		}
		return out, nil
	}

	return ad, nil
}

type cotGuard struct {
	expr ast.Expr
	base string
	neg  bool
}

type cotNode struct {
	isZero  bool
	left    *cotNode
	right   *cotNode
	fields  []*cotNode
	hasExpr bool
	expr    ast.Expr
	guard   *cotGuard
}

func cotNodeIsZero(n *cotNode) bool {
	if n == nil || n.isZero {
		return true
	}
	if n.left != nil || n.right != nil {
		return cotNodeIsZero(n.left) && cotNodeIsZero(n.right)
	}
	if len(n.fields) > 0 {
		for _, f := range n.fields {
			if !cotNodeIsZero(f) {
				return false
			}
		}
		return true
	}
	return !n.hasExpr
}

func orCotGuards(g *astGen, g1, g2 *cotGuard) *cotGuard {
	if g1 == nil || g2 == nil {
		return nil
	}
	if g1.base != "" && g1.base == g2.base {
		if g1.neg == g2.neg {
			return g1
		}
		// Complementary guards `c | (c not)` cover all execution paths -> unconditional!
		return nil
	}
	if g1.expr.Kind == ast.ExprIdent && g2.expr.Kind == ast.ExprIdent && g1.expr.Sym == g2.expr.Sym {
		return g1
	}
	orVar := g.bind("gd", g.prim(ast.OpOr, g1.expr, g2.expr))
	return &cotGuard{expr: orVar, base: orVar.Sym}
}

func andCotGuards(g *astGen, gOuter, gInner *cotGuard) (*cotGuard, bool) {
	if gOuter == nil {
		return gInner, true
	}
	if gInner == nil {
		return gOuter, true
	}
	if gOuter.base != "" && gOuter.base == gInner.base {
		if gOuter.neg == gInner.neg {
			return gOuter, true
		}
		// Contradictory guards `c & (c not)` -> structurally unreachable (`0_adj`)!
		return nil, false
	}
	if gOuter.expr.Kind == ast.ExprIdent && gInner.expr.Kind == ast.ExprIdent && gOuter.expr.Sym == gInner.expr.Sym {
		return gOuter, true
	}
	andVar := g.bind("gd", g.prim(ast.OpAnd, gOuter.expr, gInner.expr))
	return &cotGuard{expr: andVar, base: andVar.Sym}, true
}

func cotNodeEffectiveGuard(g *astGen, n *cotNode) (*cotGuard, bool) {
	if cotNodeIsZero(n) {
		return nil, true
	}
	if n.left != nil || n.right != nil {
		gl, zl := cotNodeEffectiveGuard(g, n.left)
		gr, zr := cotNodeEffectiveGuard(g, n.right)
		if zl {
			return gr, zr
		}
		if zr {
			return gl, zl
		}
		return orCotGuards(g, gl, gr), false
	}
	if len(n.fields) > 0 {
		var acc *cotGuard
		hasLive := false
		for _, f := range n.fields {
			gf, zf := cotNodeEffectiveGuard(g, f)
			if zf {
				continue
			}
			if !hasLive {
				acc = gf
				hasLive = true
			} else {
				acc = orCotGuards(g, acc, gf)
			}
		}
		return acc, !hasLive
	}
	return n.guard, false
}

func splitCotPair(g *astGen, n *cotNode, sh Shape) (*cotNode, *cotNode) {
	if cotNodeIsZero(n) {
		return &cotNode{isZero: true}, &cotNode{isZero: true}
	}
	if n.left != nil && n.right != nil {
		return n.left, n.right
	}
	b := g.bind("sp", n.expr)
	dl := astPairLeftForShape(g, b, sh)
	dr := astPairRightForShape(g, b, sh)
	return &cotNode{hasExpr: true, expr: dl, guard: n.guard}, &cotNode{hasExpr: true, expr: dr, guard: n.guard}
}

func extractCotShapeField(g *astGen, n *cotNode, sh Shape, idx int) *cotNode {
	if cotNodeIsZero(n) || idx < 0 || idx >= len(sh.SlotShapes) || !shapeHasFloat(sh.SlotShapes[idx]) {
		return &cotNode{isZero: true}
	}
	if len(n.fields) == len(sh.SlotShapes) {
		return n.fields[idx]
	}
	fldExpr := g.bind("ds", astSlotRead(n.expr, sh.SlotNames[idx]))
	return &cotNode{hasExpr: true, expr: fldExpr, guard: n.guard}
}

func materializeCotNode(g *astGen, n *cotNode, sh Shape, dimWitness map[string]ast.Expr) (ast.Expr, error) {
	if !shapeHasFloat(sh) || sh.Kind == KindZeroCot {
		return buildZeroExpr(g, sh, dimWitness)
	}
	if cotNodeIsZero(n) {
		z, err := buildZeroExpr(g, sh, dimWitness)
		if err != nil {
			return ast.Expr{}, err
		}
		return g.bind("zc", z), nil
	}
	if n.hasExpr {
		return n.expr, nil
	}
	switch sh.Kind {
	case KindPair:
		le, err := materializeCotNode(g, n.left, *sh.Left, dimWitness)
		if err != nil {
			return ast.Expr{}, err
		}
		re, err := materializeCotNode(g, n.right, *sh.Right, dimWitness)
		if err != nil {
			return ast.Expr{}, err
		}
		return g.bind("pc", astPrependTupleElem(g, le, re, sh.TupleArity)), nil
	case KindShape:
		fields := make([]ast.Expr, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			if !shapeHasFloat(sl) {
				fz, err := buildZeroExpr(g, sl, dimWitness)
				if err != nil {
					return ast.Expr{}, err
				}
				fields[i] = fz
				continue
			}
			var fn *cotNode
			if i < len(n.fields) {
				fn = n.fields[i]
			}
			fe, err := materializeCotNode(g, fn, sl, dimWitness)
			if err != nil {
				return ast.Expr{}, err
			}
			fields[i] = fe
		}
		return g.bind("sc", astShapeCtor(sh, fields)), nil
	}
	z, err := buildZeroExpr(g, sh, dimWitness)
	if err != nil {
		return ast.Expr{}, err
	}
	return g.bind("zc", z), nil
}

func combineCotNodes(g *astGen, sh Shape, prev, delta *cotNode, dimWitness map[string]ast.Expr) (*cotNode, error) {
	if cotNodeIsZero(delta) {
		return prev, nil
	}
	if cotNodeIsZero(prev) {
		return delta, nil
	}
	if sh.Kind == KindPair && (prev.left != nil || delta.left != nil) {
		pl, pr := splitCotPair(g, prev, sh)
		dl, dr := splitCotPair(g, delta, sh)
		l, err := combineCotNodes(g, *sh.Left, pl, dl, dimWitness)
		if err != nil {
			return nil, err
		}
		r, err := combineCotNodes(g, *sh.Right, pr, dr, dimWitness)
		if err != nil {
			return nil, err
		}
		return &cotNode{
			left:  l,
			right: r,
		}, nil
	}
	if sh.Kind == KindShape && (len(prev.fields) > 0 || len(delta.fields) > 0) {
		fields := make([]*cotNode, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			if !shapeHasFloat(sl) {
				fields[i] = &cotNode{isZero: true}
				continue
			}
			pf := extractCotShapeField(g, prev, sh, i)
			df := extractCotShapeField(g, delta, sh, i)
			cf, err := combineCotNodes(g, sl, pf, df, dimWitness)
			if err != nil {
				return nil, err
			}
			fields[i] = cf
		}
		return &cotNode{fields: fields}, nil
	}
	e1, err := materializeCotNode(g, prev, sh, dimWitness)
	if err != nil {
		return nil, err
	}
	e2, err := materializeCotNode(g, delta, sh, dimWitness)
	if err != nil {
		return nil, err
	}
	sumExpr := g.bind("d", buildAddCotExpr(g, sh, e1, e2))
	g1, _ := cotNodeEffectiveGuard(g, prev)
	g2, _ := cotNodeEffectiveGuard(g, delta)
	return &cotNode{hasExpr: true, expr: sumExpr, guard: orCotGuards(g, g1, g2)}, nil
}

func maskCotNodeBySelect(
	g *astGen,
	condExpr ast.Expr,
	takeTrue bool,
	n *cotNode,
	sh Shape,
	branchGuard *cotGuard,
	dimWitness map[string]ast.Expr,
) (*cotNode, error) {
	if cotNodeIsZero(n) || !shapeHasFloat(sh) || sh.Kind == KindZeroCot {
		return &cotNode{isZero: true}, nil
	}
	if sh.Kind == KindPair && n.left != nil && n.right != nil {
		lm, err := maskCotNodeBySelect(g, condExpr, takeTrue, n.left, *sh.Left, branchGuard, dimWitness)
		if err != nil {
			return nil, err
		}
		rm, err := maskCotNodeBySelect(g, condExpr, takeTrue, n.right, *sh.Right, branchGuard, dimWitness)
		if err != nil {
			return nil, err
		}
		return &cotNode{left: lm, right: rm}, nil
	}
	if sh.Kind == KindShape && len(n.fields) == len(sh.SlotShapes) {
		fields := make([]*cotNode, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			if !shapeHasFloat(sl) || cotNodeIsZero(n.fields[i]) {
				fields[i] = &cotNode{isZero: true}
				continue
			}
			fm, err := maskCotNodeBySelect(g, condExpr, takeTrue, n.fields[i], sl, branchGuard, dimWitness)
			if err != nil {
				return nil, err
			}
			fields[i] = fm
		}
		return &cotNode{fields: fields}, nil
	}
	inGuard, _ := cotNodeEffectiveGuard(g, n)
	mergedGuard, satisfiable := andCotGuards(g, inGuard, branchGuard)
	if !satisfiable {
		return &cotNode{isZero: true}, nil
	}
	valExpr, err := materializeCotNode(g, n, sh, dimWitness)
	if err != nil {
		return nil, err
	}
	zCot, err := buildZeroExpr(g, sh, dimWitness)
	if err != nil {
		return nil, err
	}
	zBound := g.bind("zs", zCot)
	var mux ast.Expr
	if takeTrue {
		mux = g.condMux(condExpr, valExpr, zBound, sh)
	} else {
		mux = g.condMux(condExpr, zBound, valExpr, sh)
	}
	return &cotNode{hasExpr: true, expr: g.bind("ds", mux), guard: mergedGuard}, nil
}

func runGuardedStmtBwd(
	g *astGen,
	stmtGuard *cotGuard,
	dimWitness map[string]ast.Expr,
	fn *anfFunc,
	act map[string]bool,
	addCotGuarded func(string, ast.Expr, *cotGuard) error,
	bodyFn func(eg *astGen, emitAdd func(string, ast.Expr)) error,
) error {
	if stmtGuard == nil {
		var addErr error
		err := bodyFn(g, func(vn string, d ast.Expr) {
			if addErr != nil {
				return
			}
			addErr = addCotGuarded(vn, d, nil)
		})
		if err != nil {
			return err
		}
		return addErr
	}
	tg := g.subGen()
	var targets []string
	var targetShapes []Shape
	var deltas []ast.Expr
	anyHasArray := false
	err := bodyFn(tg, func(vn string, d ast.Expr) {
		if !act[vn] || d.Kind == ast.ExprZeroCot {
			return
		}
		sh := CotShape(fn.VarShapes[vn])
		if sh.Kind == KindZeroCot {
			return
		}
		if shapeHasArray(sh) {
			anyHasArray = true
		}
		targets = append(targets, vn)
		targetShapes = append(targetShapes, sh)
		deltas = append(deltas, tg.bind("gd", d))
	})
	if err != nil {
		return err
	}
	if len(targets) == 0 {
		return nil
	}
	// Never wrap array-valued adjoints in `stmtGuard ifTrue: [...] ifFalse: [zeros]`: on Metal, `ifTrue:ifFalse:`
	// over arrays allocates per-thread `phiarr` stack buffers and breaks pull-array fusion, whereas `dv` is
	// already masked to zero by `opSelect` and every reverse-mode VJP rule is strictly linear in `dv`.
	if anyHasArray {
		g.temps = append(g.temps, tg.temps...)
		g.stmts = append(g.stmts, tg.stmts...)
		for i, vn := range targets {
			if err := addCotGuarded(vn, deltas[i], stmtGuard); err != nil {
				return err
			}
		}
		return nil
	}
	fg := g.subGen()
	zeros := make([]ast.Expr, len(targets))
	for i, sh := range targetShapes {
		z, err := buildZeroExpr(fg, sh, dimWitness)
		if err != nil {
			return err
		}
		zeros[i] = fg.bind("gz", z)
	}
	gated := g.bind("gs", g.prim(ast.OpIf, stmtGuard.expr,
		astBlock(nil, tg.finish(packTapeTupleExpr(deltas))),
		astBlock(nil, fg.finish(packTapeTupleExpr(zeros))),
	))
	unpacked := unpackTapeTupleExpr(g, gated, targetShapes)
	for i, vn := range targets {
		if err := addCotGuarded(vn, unpacked[i], stmtGuard); err != nil {
			return err
		}
	}
	return nil
}

func emitMapOrZipBwd(
	g *astGen,
	fn *anfFunc,
	st anfStmt,
	subAD *compiledAD,
	tapeExprs []ast.Expr,
	tapeStart int,
	dv ast.Expr,
	dimWitness map[string]ast.Expr,
	act map[string]bool,
	addCot func(string, ast.Expr),
	isZip bool,
) error {
	elTapeSh := packTapeTupleShape(subAD.TapeShapes)
	nElemArgs := 1
	if isZip {
		nElemArgs = 2
	}

	var perElemGrads ast.Expr
	var subResultShapes []Shape
	for _, p := range subAD.subParamCotShapes(st, fn, act, isZip) {
		subResultShapes = append(subResultShapes, p)
	}

	if elTapeSh.Kind == KindZeroCot {
		pd := g.freshParam("dy")
		sg := g.subGen()
		dIns, err := subAD.emitBwd(sg, nil, astIdent(pd), dimWitness)
		if err != nil {
			return err
		}
		perElemGrads = g.bind("mg", g.prim(ast.OpMap, dv,
			astBlock([]string{pd}, sg.finish(packTapeTupleExpr(dIns))),
		))
	} else {
		tapesArr := tapeExprs[tapeStart]
		pt, pd := g.freshParam("tp"), g.freshParam("dy")
		sg := g.subGen()
		unpackedTapes := unpackTapeTupleExpr(sg, astIdent(pt), subAD.TapeShapes)
		dIns, err := subAD.emitBwd(sg, unpackedTapes, astIdent(pd), dimWitness)
		if err != nil {
			return err
		}
		perElemGrads = g.bind("mg", g.zipMap(tapesArr, dv, pt, pd, sg.finish(packTapeTupleExpr(dIns))))
	}

	extractCol := func(colIdx int) ast.Expr {
		if len(subResultShapes) == 1 {
			return perElemGrads
		}
		pr := g.freshParam("r")
		eg := g.subGen()
		cols := unpackTapeTupleExpr(eg, astIdent(pr), subResultShapes)
		return g.bind("mc", g.prim(ast.OpMap, perElemGrads,
			astBlock([]string{pr}, eg.finish(cols[colIdx])),
		))
	}

	if act[st.Args[0]] && subResultShapes[0].Kind != KindZeroCot {
		addCot(st.Args[0], extractCol(0))
	}
	if isZip && act[st.Args[1]] && subResultShapes[1].Kind != KindZeroCot {
		addCot(st.Args[1], extractCol(1))
	}
	for ci, cVar := range st.Captures {
		colIdx := nElemArgs + ci
		cCotSh := subResultShapes[colIdx]
		if !act[cVar] || cCotSh.Kind == KindZeroCot {
			continue
		}
		colArr := extractCol(colIdx)
		zCap, err := buildZeroExpr(g, cCotSh, dimWitness)
		if err != nil {
			return err
		}
		pa, pb := g.freshParam("sa"), g.freshParam("sb")
		rg := g.subGen()
		sumExpr := buildAddCotExpr(rg, cCotSh, astIdent(pa), astIdent(pb))
		summed := g.prim(ast.OpFoldLeft, colArr,
			zCap,
			astBlock([]string{pa, pb}, rg.finish(sumExpr)),
		)
		addCot(cVar, summed)
	}
	return nil
}

func (ad *compiledAD) subParamCotShapes(st anfStmt, fn *anfFunc, actMap map[string]bool, isZip bool) []Shape {
	var out []Shape
	arr0Sh := fn.VarShapes[st.Args[0]]
	if actMap[st.Args[0]] {
		out = append(out, CotShape(*arr0Sh.Elem))
	} else {
		out = append(out, ScalarShape(KindZeroCot))
	}
	if isZip {
		arr1Sh := fn.VarShapes[st.Args[1]]
		if actMap[st.Args[1]] {
			out = append(out, CotShape(*arr1Sh.Elem))
		} else {
			out = append(out, ScalarShape(KindZeroCot))
		}
	}
	for _, c := range st.Captures {
		if actMap[c] {
			out = append(out, CotShape(fn.VarShapes[c]))
		} else {
			out = append(out, ScalarShape(KindZeroCot))
		}
	}
	return out
}

func emitScanOrGeneralReduceBwd(
	g *astGen,
	fn *anfFunc,
	st anfStmt,
	stepAD *compiledAD,
	tapeExprs []ast.Expr,
	tapeStart int,
	dv ast.Expr,
	dimWitness map[string]ast.Expr,
	actMap map[string]bool,
	addCot func(string, ast.Expr),
	isReduce bool,
) error {
	arrVar, initVar := st.Args[0], st.Args[1]
	arrSh := fn.VarShapes[arrVar]
	accSh := fn.VarShapes[initVar]
	elemSh := *arrSh.Elem

	arrExpr := tapeExprs[tapeStart]
	initExpr := tapeExprs[tapeStart+1]
	statesExpr := tapeExprs[tapeStart+2]
	capExprs := make([]ast.Expr, len(st.Captures))
	for j := range st.Captures {
		capExprs[j] = tapeExprs[tapeStart+3+j]
	}

	accCotSh := CotShape(accSh)
	elemCotSh := CotShape(elemSh)
	capCotShapes := make([]Shape, len(st.Captures))
	for j, c := range st.Captures {
		capCotShapes[j] = CotShape(fn.VarShapes[c])
	}

	indices, err := buildIndicesExpr(g, arrSh, dimWitness)
	if err != nil {
		return err
	}
	var nExpr ast.Expr
	if arrSh.ArrayLen > 0 {
		nExpr = astInt(arrSh.ArrayLen)
	} else {
		nExpr = g.bind("n", g.prim(ast.OpSize, arrExpr))
	}

	// Reverse-scan accumulator shape: `{ dAcc. dElem. dCaps... }`
	revSlotShapes := append([]Shape{accCotSh, elemCotSh}, capCotShapes...)
	initRevExprs := make([]ast.Expr, len(revSlotShapes))
	if isReduce {
		// Seed `dAcc` directly with `dv` at reverse step 0 (`i = N - 1`)!
		initRevExprs[0] = dv
	} else {
		zAcc, err := buildZeroExpr(g, accCotSh, dimWitness)
		if err != nil {
			return err
		}
		initRevExprs[0] = zAcc
	}
	zElem, err := buildZeroExpr(g, elemCotSh, dimWitness)
	if err != nil {
		return err
	}
	initRevExprs[1] = zElem
	for j, csh := range capCotShapes {
		zc, err := buildZeroExpr(g, csh, dimWitness)
		if err != nil {
			return err
		}
		initRevExprs[2+j] = zc
	}

	pst, pj := g.freshParam("rst"), g.freshParam("rj")
	sg := g.subGen()
	prevSlots := unpackTapeTupleExpr(sg, astIdent(pst), revSlotShapes)
	dAccRun := prevSlots[0]
	origIdx := sg.bind("oi", sg.prim(ast.OpSub, sg.prim(ast.OpSub, nExpr, astInt(1)), astIdent(pj)))

	var dAccTotal ast.Expr
	if isReduce {
		dAccTotal = dAccRun
	} else {
		dvAtI := sg.bind("dvi", sg.prim(ast.OpAt, dv, origIdx))
		dAccTotal = sg.bind("dat", buildAddCotExpr(sg, accCotSh, dAccRun, dvAtI))
	}

	beforeI := sg.bind("bf", sg.prim(ast.OpIf, sg.prim(ast.OpEq, origIdx, astInt(0)),
		astBlock(nil, ast.Body{Result: initExpr}),
		astBlock(nil, ast.Body{Result: sg.prim(ast.OpAt, statesExpr, sg.prim(ast.OpSub, origIdx, astInt(1)))}),
	))
	elemI := sg.bind("eli", sg.prim(ast.OpAt, arrExpr, origIdx))

	stepIns := append([]ast.Expr{beforeI, elemI}, capExprs...)
	_, stepTapes, err := stepAD.emitFwd(sg, stepIns)
	if err != nil {
		return err
	}
	stepGrads, err := stepAD.emitBwd(sg, stepTapes, dAccTotal, dimWitness)
	if err != nil {
		return err
	}
	nextSlots := make([]ast.Expr, len(revSlotShapes))
	nextSlots[0] = stepGrads[0] // dAccPrev
	nextSlots[1] = stepGrads[1] // dElem_i
	for j, csh := range capCotShapes {
		nextSlots[2+j] = sg.bind("dc", buildAddCotExpr(sg, csh, prevSlots[2+j], stepGrads[2+j]))
	}

	var lastState ast.Expr
	if isReduce && (!actMap[arrVar] || elemCotSh.Kind == KindZeroCot) {
		lastState = g.bind("rvl", g.prim(ast.OpFoldLeft, indices,
			packTapeTupleExpr(initRevExprs),
			astBlock([]string{pst, pj}, sg.finish(packTapeTupleExpr(nextSlots))),
		))
	} else {
		revStates := g.bind("rvs", g.prim(ast.OpScan, indices,
			packTapeTupleExpr(initRevExprs),
			astBlock([]string{pst, pj}, sg.finish(packTapeTupleExpr(nextSlots))),
		))
		if actMap[arrVar] && elemCotSh.Kind != KindZeroCot {
			pi := g.freshParam("i")
			eg := g.subGen()
			revAt := eg.prim(ast.OpAt, revStates, eg.prim(ast.OpSub, eg.prim(ast.OpSub, nExpr, astInt(1)), astIdent(pi)))
			slots := unpackTapeTupleExpr(eg, revAt, revSlotShapes)
			dArr := g.prim(ast.OpMap, indices,
				astBlock([]string{pi}, eg.finish(slots[1])),
			)
			addCot(arrVar, dArr)
		}
		lastState = g.bind("rvl", g.prim(ast.OpAt, revStates, g.prim(ast.OpSub, nExpr, astInt(1))))
	}
	finalSlots := unpackTapeTupleExpr(g, lastState, revSlotShapes)
	if actMap[initVar] && accCotSh.Kind != KindZeroCot {
		addCot(initVar, finalSlots[0])
	}
	for j, cVar := range st.Captures {
		if actMap[cVar] && capCotShapes[j].Kind != KindZeroCot {
			addCot(cVar, finalSlots[2+j])
		}
	}
	return nil
}

// tryExtractAdditiveDelta checks whether `StepFn(acc, elem, caps...) -> nextAcc` is an identity-additive fold:
// every float leaf `k` of `Result` is `acc_k`, `acc_k + delta_k(elem, caps)`, or `cond(elem, caps) select: (acc_k + delta_k) else: acc_k`,
// with zero dependence of `delta_k` or `cond` on `acc` (and `AccShape` has no non-float mutable state affecting float leaves).
func tryExtractAdditiveDelta(stepFn *anfFunc, elemAndCaps []string, parentAct map[string]bool) (*anfFunc, bool) {
	accParam := stepFn.Params[0]
	if shapeHasArray(accParam.Shape) || !shapeHasFloat(accParam.Shape) {
		return nil, false
	}
	// Reject mixed float+int accumulators (like PegasusBracket where int `steps` changes per iteration)
	// unless all leaves are pure float:
	if !isPureFloatTree(accParam.Shape) {
		return nil, false
	}

	// Track which variables depend on `accParam.Name`!
	depAcc := map[string]bool{accParam.Name: true}
	stmtByDst := map[string]anfStmt{}
	for _, st := range stepFn.Stmts {
		stmtByDst[st.Dst] = st
		for _, a := range st.Args {
			if depAcc[a] {
				depAcc[st.Dst] = true
			}
		}
		for _, c := range st.Captures {
			if depAcc[c] {
				depAcc[st.Dst] = true
			}
		}
	}

	// Verify that along every path from `Result` to `accParam`, `accParam` only appears linearly through `+` or `select:else:` / tuple/shape pack-unpack!
	var checkAdditive func(v string, accExprMatch func(string) bool) bool
	checkAdditive = func(v string, isExpectedAccLeaf func(string) bool) bool {
		if isExpectedAccLeaf(v) {
			return true
		}
		st, ok := stmtByDst[v]
		if !ok {
			return false
		}
		switch st.Op {
		case opBinary:
			if st.Prim == ast.OpAdd && IsFloatKind(st.DstShape.Kind) {
				a, b := st.Args[0], st.Args[1]
				if !depAcc[b] && checkAdditive(a, isExpectedAccLeaf) {
					return true
				}
				if !depAcc[a] && checkAdditive(b, isExpectedAccLeaf) {
					return true
				}
			}
		case opSelect:
			if !depAcc[st.Args[0]] && checkAdditive(st.Args[1], isExpectedAccLeaf) && checkAdditive(st.Args[2], isExpectedAccLeaf) {
				return true
			}
		case opPairMake:
			lMatch := func(x string) bool {
				s, ok := stmtByDst[x]
				return ok && s.Op == opPairLeft && isExpectedAccLeaf(s.Args[0])
			}
			rMatch := func(x string) bool {
				s, ok := stmtByDst[x]
				return ok && s.Op == opPairRight && isExpectedAccLeaf(s.Args[0])
			}
			return checkAdditive(st.Args[0], lMatch) && checkAdditive(st.Args[1], rMatch)
		case opShapeMake:
			for idx, fVar := range st.Args {
				slotIdx := idx
				fMatch := func(x string) bool {
					s, ok := stmtByDst[x]
					return ok && s.Op == opShapeGet && s.SlotIdx == slotIdx && isExpectedAccLeaf(s.Args[0])
				}
				if !checkAdditive(fVar, fMatch) {
					return false
				}
			}
			return true
		}
		return false
	}

	if !checkAdditive(stepFn.Result, func(x string) bool { return x == accParam.Name }) {
		return nil, false
	}

	// Build `deltaFn(elem, caps...) -> deltaAcc` by substituting `accParam = zero(accShape)`!
	deltaFn := &anfFunc{
		VarShapes: map[string]Shape{},
		ConstInts: map[string]int{},
		OutShape:  stepFn.OutShape,
		Result:    stepFn.Result,
	}
	for k, v := range stepFn.VarShapes {
		deltaFn.VarShapes[k] = v
	}
	for k, v := range stepFn.ConstInts {
		deltaFn.ConstInts[k] = v
	}
	for i := 1; i < len(stepFn.Params); i++ {
		p := stepFn.Params[i]
		p.Active = parentAct[elemAndCaps[i-1]] && shapeHasFloat(p.Shape)
		deltaFn.Params = append(deltaFn.Params, p)
	}
	var zeroCounter int
	var emitZeroANF func(dst string, sh Shape)
	emitZeroANF = func(dst string, sh Shape) {
		deltaFn.VarShapes[dst] = sh
		switch sh.Kind {
		case KindFloat, KindFloat64, KindFloatLit:
			deltaFn.Stmts = append(deltaFn.Stmts, anfStmt{Dst: dst, DstShape: DefaultConcreteShape(sh), Op: opLitFloat, FloatVal: 0.0})
		case KindPair:
			zeroCounter++
			lName := fmt.Sprintf("zl_%d", zeroCounter)
			rName := fmt.Sprintf("zr_%d", zeroCounter)
			emitZeroANF(lName, *sh.Left)
			emitZeroANF(rName, *sh.Right)
			deltaFn.Stmts = append(deltaFn.Stmts, anfStmt{Dst: dst, DstShape: sh, Op: opPairMake, Args: []string{lName, rName}})
		case KindShape:
			fNames := make([]string, len(sh.SlotShapes))
			for i, sl := range sh.SlotShapes {
				zeroCounter++
				fnm := fmt.Sprintf("zs_%d", zeroCounter)
				emitZeroANF(fnm, sl)
				fNames[i] = fnm
			}
			deltaFn.Stmts = append(deltaFn.Stmts, anfStmt{Dst: dst, DstShape: sh, Op: opShapeMake, Args: fNames})
		}
	}
	emitZeroANF(accParam.Name, accParam.Shape)
	deltaFn.Stmts = append(deltaFn.Stmts, stepFn.Stmts...)
	return deltaFn, true
}

func isPureFloatTree(s Shape) bool {
	switch s.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		return true
	case KindPair:
		return isPureFloatTree(*s.Left) && isPureFloatTree(*s.Right)
	case KindShape:
		for _, sl := range s.SlotShapes {
			if !isPureFloatTree(sl) {
				return false
			}
		}
		return true
	}
	return false
}

func cloneANFFuncWithActivity(fn *anfFunc, parentVars []string, parentAct map[string]bool) *anfFunc {
	cp := *fn
	cp.Params = make([]anfParam, len(fn.Params))
	for i, p := range fn.Params {
		p.Active = parentAct[parentVars[i]] && shapeHasFloat(p.Shape)
		cp.Params[i] = p
	}
	return &cp
}

func cloneANFFuncWithCapActivity(fn *anfFunc, capVars []string, parentAct map[string]bool) *anfFunc {
	return cloneANFFuncWithActivity(fn, capVars, parentAct)
}

func cloneANFFuncWithCapActivityAndScatter(fn *anfFunc, capVars []string, parentAct map[string]bool, parentScatter map[string]bool) *anfFunc {
	cp := cloneANFFuncWithActivity(fn, capVars, parentAct)
	for i, cv := range capVars {
		if i < len(cp.Params) && parentScatter[cv] {
			cp.Params[i].ScatterCap = true
		}
	}
	return cp
}

func cloneANFFuncAllFloatActive(fn *anfFunc) *anfFunc {
	cp := *fn
	cp.Params = make([]anfParam, len(fn.Params))
	for i, p := range fn.Params {
		p.Active = shapeHasFloat(p.Shape)
		cp.Params[i] = p
	}
	return &cp
}

func collectExprDimWitnesses(dialect ast.SyntaxDialect, varShapes map[string]Shape, env map[string]ast.Expr) map[string]ast.Expr {
	w := map[string]ast.Expr{}
	var walk func(sh Shape, e ast.Expr)
	walk = func(sh Shape, e ast.Expr) {
		switch sh.Kind {
		case KindArray:
			if sh.ArrayLen == 0 && sh.DimSym != "" {
				if _, exists := w[sh.DimSym]; !exists {
					w[sh.DimSym] = e
				}
			}
			walk(*sh.Elem, astPrimD(dialect, ast.OpAt, e, astInt(0)))
		case KindShape:
			for i, sl := range sh.SlotShapes {
				walk(sl, astSlotRead(e, sh.SlotNames[i]))
			}
		}
	}
	for vn, e := range env {
		if sh, ok := varShapes[vn]; ok {
			walk(sh, e)
		}
	}
	return w
}

func registerShapeWitness(g *astGen, s Shape, expr ast.Expr, out map[string]ast.Expr) {
	switch s.Kind {
	case KindArray:
		wExpr := expr
		if s.ArrayLen == 0 && s.DimSym != "" {
			if _, exists := out[s.DimSym]; !exists {
				wExpr = g.bind("w", expr)
				out[s.DimSym] = wExpr
			}
		}
		if hasUnwitnessedSymDim(*s.Elem, out) {
			wArr := g.bind("wa", wExpr)
			registerShapeWitness(g, *s.Elem, g.prim(ast.OpAt, wArr, astInt(0)), out)
		}
	case KindPair:
		if hasUnwitnessedSymDim(*s.Left, out) || hasUnwitnessedSymDim(*s.Right, out) {
			children := TupleChildShapes(s)
			parts := g.unpackTuple(g.bind("wp", expr), len(children))
			for i, ch := range children {
				if hasUnwitnessedSymDim(ch, out) {
					registerShapeWitness(g, ch, parts[i], out)
				}
			}
		}
	case KindShape:
		for i, sl := range s.SlotShapes {
			if hasUnwitnessedSymDim(sl, out) {
				registerShapeWitness(g, sl, astSlotRead(g.bind("ws", expr), s.SlotNames[i]), out)
			}
		}
	}
}

func hasUnwitnessedSymDim(s Shape, out map[string]ast.Expr) bool {
	switch s.Kind {
	case KindArray:
		if _, exists := out[s.DimSym]; s.ArrayLen == 0 && s.DimSym != "" && !exists {
			return true
		}
		return hasUnwitnessedSymDim(*s.Elem, out)
	case KindPair:
		return hasUnwitnessedSymDim(*s.Left, out) || hasUnwitnessedSymDim(*s.Right, out)
	case KindShape:
		for _, sl := range s.SlotShapes {
			if hasUnwitnessedSymDim(sl, out) {
				return true
			}
		}
	}
	return false
}

// =============================================================================
// Public AD Entrypoints (§5 Declaration Synthesis & Idempotent `-write`)
// =============================================================================

// DifferentiateBody differentiates a standalone `ast.Body` for unit-test expression probes.
func DifferentiateBody(c *ast.Corpus, body ast.Body, paramNames []string, opts GradOptions) (*GradBodyResult, error) {
	InitLamPrimitives()
	if len(paramNames) != len(opts.InShapes) {
		return nil, fmt.Errorf("DifferentiateBody: %d param names vs %d input shapes", len(paramNames), len(opts.InShapes))
	}
	actMask := make([]bool, len(opts.InShapes))
	for i := range opts.InShapes {
		if len(opts.ActiveMask) > 0 {
			actMask[i] = opts.ActiveMask[i]
		} else {
			actMask[i] = shapeHasFloat(opts.InShapes[i])
		}
	}
	lowerer := newANFLowerer(c)
	fn, err := lowerer.lowerEntry(body, false, Shape{}, false, paramNames, opts.InShapes, actMask, nil)
	if err != nil {
		return nil, err
	}
	ad, err := diffANFFunc(fn)
	if err != nil {
		return nil, err
	}

	dOutName := uniqueParamName("dOut", paramNames)
	g := newASTGenForCorpus(c, collectGradReservedIdents(c, append(append([]string(nil), paramNames...), dOutName)...))
	inExprs := make([]ast.Expr, len(paramNames))
	witness := map[string]ast.Expr{}
	for i, p := range paramNames {
		inExprs[i] = astIdent(p)
		registerShapeWitness(g, opts.InShapes[i], astIdent(p), witness)
	}
	primalOut, tapes, err := ad.emitFwd(g, inExprs)
	if err != nil {
		return nil, err
	}
	grads, err := ad.emitBwd(g, tapes, astIdent(dOutName), witness)
	if err != nil {
		return nil, err
	}

	var activeGrads []ast.Expr
	var activeShapes []Shape
	for i, a := range actMask {
		if a && CotShape(opts.InShapes[i]).Kind != KindZeroCot {
			activeGrads = append(activeGrads, grads[i])
			activeShapes = append(activeShapes, CotShape(opts.InShapes[i]))
		}
	}
	resExpr := packTapeTupleExpr(activeGrads)
	if opts.KeepPrimal {
		resExpr = astTuple2(primalOut, resExpr)
	}
	return &GradBodyResult{
		ParamNames: append(append([]string(nil), paramNames...), dOutName),
		OutShape:   ad.OutShape,
		GradShapes: activeShapes,
		VJPBody:    g.finish(resExpr),
	}, nil
}

// DifferentiateTarget differentiates a `kernel`, `Type >>` instance ply, or module ply (`docs/language.md` §7).
func DifferentiateTarget(c *ast.Corpus, target string, opts GradOptions) (*GradDeclResult, error) {
	InitLamPrimitives()
	if c == nil {
		return nil, fmt.Errorf("nil corpus")
	}

	// Resolve `target` (`kernel.<sel>` / bare `<sel>` / `<Receiver>.<sel>` / `<ModuleOrAlias>.<sel>`):
	isKernel, key := c.ResolveMethodTargetKey(target)
	km := c.KernelMap()
	im := c.InstanceMethodMap()
	mm := c.ModuleMethodMap()

	if isKernel {
		if _, exists := km[key]; !exists {
			// Check if bare selector matches a root module method when `-in` was supplied!
			if _, isMod := mm[c.Module+"."+key]; isMod {
				isKernel = false
				key = c.Module + "." + key
			} else {
				return nil, fmt.Errorf("kernel %q not found in corpus", key)
			}
		}
	}

	if isKernel {
		kd := km[key]
		if c.IsLay || kd.IsLay {
			return differentiateLayKernelDecl(c, kd, opts)
		}
		return differentiateKernelDecl(c, kd, opts)
	}

	var md ast.MethodDecl
	var found bool
	if strings.Contains(key, ">>") {
		md, found = im[key]
	} else {
		md, found = mm[key]
	}
	if !found {
		return nil, fmt.Errorf("method %q (resolved to %q) not found in corpus", target, key)
	}
	if methodTakesBlockParam(md) {
		return nil, fmt.Errorf("higher-order combinator %q takes a block parameter and cannot be differentiated standalone (differentiate its first-order callers instead)", md.Key())
	}
	if md.IsLay {
		return nil, fmt.Errorf(".lay function %q must use '@grad def' in Scala .lay rather than DifferentiateTarget", md.Key())
	}
	return differentiateMethodDecl(c, md, opts)
}

func methodTakesBlockParam(md ast.MethodDecl) bool {
	paramSet := map[string]bool{}
	for _, p := range md.Params {
		paramSet[p] = true
	}
	if len(paramSet) == 0 {
		return false
	}
	var walkExpr func(e ast.Expr) bool
	var walkBody func(b ast.Body) bool
	walkBody = func(b ast.Body) bool {
		for _, a := range b.Assigns {
			if walkExpr(a.Value) {
				return true
			}
		}
		return walkExpr(b.Result)
	}
	walkExpr = func(e ast.Expr) bool {
		switch e.Kind {
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				if walkExpr(el) {
					return true
				}
			}
		case ast.ExprBlock:
			if e.BlockBody != nil && walkBody(*e.BlockBody) {
				return true
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.Receiver != nil {
				eOp := e.EffectiveOp()
				if e.Receiver.Kind == ast.ExprIdent && paramSet[e.Receiver.Sym] {
					if eOp == ast.OpApplyQuot {
						return true
					}
				}
				if walkExpr(*e.Receiver) {
					return true
				}
				// Passing a param as block argument to a SOAC or conditional!
				switch eOp {
				case ast.OpMap:
					if len(e.Args) >= 1 && e.Args[0].Kind == ast.ExprIdent && paramSet[e.Args[0].Sym] {
						return true
					}
				case ast.OpWithMap, ast.OpFoldLeft, ast.OpFold, ast.OpScan:
					if len(e.Args) >= 2 && e.Args[1].Kind == ast.ExprIdent && paramSet[e.Args[1].Sym] {
						return true
					}
				case ast.OpIf:
					if len(e.Args) >= 2 && ((e.Args[0].Kind == ast.ExprIdent && paramSet[e.Args[0].Sym]) ||
						(e.Args[1].Kind == ast.ExprIdent && paramSet[e.Args[1].Sym])) {
						return true
					}
				}
			}
			for _, a := range e.Args {
				if walkExpr(a) {
					return true
				}
			}
		}
		return false
	}
	return walkBody(md.Body)
}

func differentiateKernelDecl(c *ast.Corpus, kd ast.KernelDecl, opts GradOptions) (*GradDeclResult, error) {
	// Normalize unindexed `T[]` parameters to fresh symbolic dimensions `T[N_i]` per §5!
	anonIdx := 0
	normParams := make([]ast.KernelParam, len(kd.Params))
	var bindAnon func(t ast.TypeExpr) ast.TypeExpr
	bindAnon = func(t ast.TypeExpr) ast.TypeExpr {
		switch t.Kind {
		case ast.TypeArray:
			dim := t.Dim.Clone()
			if dim.IsEmpty {
				dim = ast.DimSpec{Atoms: []string{fmt.Sprintf("N_%d", anonIdx)}}
				anonIdx++
			}
			el := bindAnon(*t.Elem)
			return ast.TypeExpr{Kind: ast.TypeArray, Elem: &el, Dim: dim}
		case ast.TypeTuple:
			elems := make([]ast.TypeExpr, len(t.Tuple))
			for i := range t.Tuple {
				elems[i] = bindAnon(t.Tuple[i])
			}
			return ast.TypeExpr{Kind: ast.TypeTuple, Tuple: elems}
		}
		return t.Clone()
	}

	inShapes := make([]Shape, len(kd.Params))
	paramNames := make([]string, len(kd.Params))
	for i, p := range kd.Params {
		normParams[i] = ast.KernelParam{Name: p.Name, Type: bindAnon(p.Type)}
		paramNames[i] = p.Name
		var err error
		if len(opts.InShapes) > 0 {
			if len(opts.InShapes) != len(kd.Params) {
				return nil, fmt.Errorf("kernel %s has %d parameters, -in provided %d", kd.Selector, len(kd.Params), len(opts.InShapes))
			}
			inShapes[i] = opts.InShapes[i]
		} else {
			ac := 0
			inShapes[i], err = ResolveTypeExpr(c, normParams[i].Type, nil, &ac, true)
			if err != nil {
				return nil, err
			}
		}
	}

	if len(opts.ActiveMask) > 0 && len(opts.ActiveMask) != len(inShapes) {
		return nil, fmt.Errorf("-active count %d != kernel parameter count %d", len(opts.ActiveMask), len(inShapes))
	}
	actMask := make([]bool, len(inShapes))
	for i := range inShapes {
		if len(opts.ActiveMask) > 0 {
			actMask[i] = opts.ActiveMask[i]
		} else {
			actMask[i] = shapeHasFloat(inShapes[i])
		}
	}

	var expectedRetPtr *Shape
	retAnon := 0
	if retSym, rErr := ResolveTypeExpr(c, kd.ReturnType, nil, &retAnon, true); rErr == nil {
		expectedRetPtr = &retSym
	}

	lowerer := newANFLowerer(c)
	fn, err := lowerer.lowerEntry(kd.Body, false, Shape{}, false, paramNames, inShapes, actMask, expectedRetPtr)
	if err != nil {
		return nil, err
	}
	ad, err := diffANFFunc(fn)
	if err != nil {
		return nil, err
	}

	names, err := ast.GradNamesForKernel(kd.Module, kd.Selector, kd.Keywords, opts.CustomName)
	if err != nil {
		return nil, err
	}
	stem := names.Stem
	if err := checkGradStemCollision(c, stem, kd.Selector, true); err != nil {
		return nil, err
	}
	if err := checkGradSelectorCollision(c, kd.Module, "", names, opts.Split); err != nil {
		return nil, err
	}

	inputDimSet := map[string]bool{}
	for _, ds := range collectShapeSymbolicDims(inShapes) {
		inputDimSet[ds] = true
	}
	normTapeShapes := make([]Shape, len(ad.TapeShapes))
	for i, ts := range ad.TapeShapes {
		normTapeShapes[i] = normalizeTapeSlotShape(ts, inputDimSet)
	}

	gradShapeDecl, gradShape := buildGradShapeDecl(kd.Module, stem+"Grad", false, Shape{}, false, paramNames, inShapes, actMask)
	tapeShapeDecl, tapeShape := buildTapeShapeDecl(kd.Module, stem+"Tape", normTapeShapes)

	dOutName := uniqueParamName("dOut", paramNames)
	dOutType := ShapeToTypeExpr(ad.OutShape)
	vjpReserved := collectGradReservedIdents(c, append(append([]string(nil), paramNames...), dOutName)...)

	// 1. Combined VJP `kernel`
	gVJP := newASTGenForCorpus(c, vjpReserved)
	inExprs := make([]ast.Expr, len(paramNames))
	witness := map[string]ast.Expr{}
	for i, pn := range paramNames {
		inExprs[i] = astIdent(pn)
		registerShapeWitness(gVJP, inShapes[i], astIdent(pn), witness)
	}
	primalOut, tapes, err := ad.emitFwd(gVJP, inExprs)
	if err != nil {
		return nil, err
	}
	grads, err := ad.emitBwd(gVJP, tapes, astIdent(dOutName), witness)
	if err != nil {
		return nil, err
	}
	gradVal := constructGradShapeExpr(gradShape, grads)
	vjpResExpr := gradVal
	vjpRetType := ShapeToTypeExpr(gradShape)
	if opts.KeepPrimal {
		vjpResExpr = astTuple2(primalOut, gradVal)
		vjpRetType = ast.TypeExpr{Kind: ast.TypeTuple, Tuple: []ast.TypeExpr{dOutType, vjpRetType}}
	}

	vjpKws := names.VJPKws
	var vjpParams []ast.KernelParam
	if len(normParams) == 0 {
		vjpParams = []ast.KernelParam{{Name: dOutName, Type: dOutType}}
	} else {
		vjpParams = append(append([]ast.KernelParam(nil), normParams...), ast.KernelParam{Name: dOutName, Type: dOutType})
	}
	vjpKernel := &ast.KernelDecl{
		Module:     kd.Module,
		Selector:   strings.Join(vjpKws, ""),
		Keywords:   vjpKws,
		Params:     vjpParams,
		ReturnType: vjpRetType,
		Body:       gVJP.finish(vjpResExpr),
	}

	// 2. Split Forward & Backward `kernel`s
	gFwd := newASTGenForCorpus(c, vjpReserved)
	fwdWitness := map[string]ast.Expr{}
	for i, pn := range paramNames {
		registerShapeWitness(gFwd, inShapes[i], astIdent(pn), fwdWitness)
	}
	fwdPrimal, fwdTapes, err := ad.emitFwd(gFwd, inExprs)
	if err != nil {
		return nil, err
	}
	paddedFwdTapes := make([]ast.Expr, len(fwdTapes))
	for i, te := range fwdTapes {
		pt, err := padTapeExprForSplit(gFwd, te, ad.TapeShapes[i], inputDimSet, fwdWitness)
		if err != nil {
			return nil, err
		}
		paddedFwdTapes[i] = pt
	}
	tapeVal := constructTapeShapeExpr(tapeShape, paddedFwdTapes)
	fwdSel, fwdKws := names.FwdSel, names.FwdKws
	fwdKernel := &ast.KernelDecl{
		Module:     kd.Module,
		Selector:   fwdSel,
		Keywords:   fwdKws,
		Params:     normParams,
		ReturnType: ast.TypeExpr{Kind: ast.TypeTuple, Tuple: []ast.TypeExpr{dOutType, ShapeToTypeExpr(tapeShape)}},
		Body:       gFwd.finish(astTuple2(fwdPrimal, tapeVal)),
	}

	tapeParamName := "tape"
	bwdDOutName := "dOut"
	gBwd := newASTGenForCorpus(c, collectGradReservedIdents(c, tapeParamName, bwdDOutName))
	rawBwdTapeSlots := readTapeShapeSlots(astIdent(tapeParamName), tapeShape, len(ad.TapeShapes))
	bwdOuterWitness := map[string]ast.Expr{}
	for i, rts := range rawBwdTapeSlots {
		registerShapeWitness(gBwd, normTapeShapes[i], rts, bwdOuterWitness)
	}
	bwdTapeSlots := make([]ast.Expr, len(rawBwdTapeSlots))
	for i, rts := range rawBwdTapeSlots {
		bwdTapeSlots[i] = unpadTapeExprForSplit(gBwd, rts, ad.TapeShapes[i], inputDimSet)
	}
	bwdGrads, err := ad.emitBwd(gBwd, bwdTapeSlots, astIdent(bwdDOutName), bwdOuterWitness)
	if err != nil {
		return nil, err
	}
	bwdKws := names.BwdKws
	bwdKernel := &ast.KernelDecl{
		Module:   kd.Module,
		Selector: strings.Join(bwdKws, ""),
		Keywords: bwdKws,
		Params: []ast.KernelParam{
			{Name: tapeParamName, Type: ShapeToTypeExpr(tapeShape)},
			{Name: bwdDOutName, Type: dOutType},
		},
		ReturnType: ShapeToTypeExpr(gradShape),
		Body:       gBwd.finish(constructGradShapeExpr(gradShape, bwdGrads)),
	}

	return &GradDeclResult{
		Stem:          stem,
		OutShape:      ad.OutShape,
		GradShape:     gradShape,
		TapeShape:     tapeShape,
		HasTape:       len(ad.TapeShapes) > 0,
		GradShapeDecl: gradShapeDecl,
		TapeShapeDecl: &tapeShapeDecl,
		VJPKernel:     vjpKernel,
		FwdKernel:     fwdKernel,
		BwdKernel:     bwdKernel,
	}, nil
}

func differentiateMethodDecl(c *ast.Corpus, md ast.MethodDecl, opts GradOptions) (*GradDeclResult, error) {
	wantIn := len(md.Params)
	if md.IsInstance {
		wantIn = 1 + len(md.Params)
	}
	if len(opts.InShapes) != wantIn {
		if md.IsInstance {
			return nil, fmt.Errorf("instance method '%s >> %s' requires -in with %d type(s) (self + %d param(s)), got %d",
				md.Receiver, md.Selector, wantIn, len(md.Params), len(opts.InShapes))
		}
		return nil, fmt.Errorf("module method '%s.%s' requires -in with %d type(s), got %d",
			md.Module, md.Selector, wantIn, len(opts.InShapes))
	}
	if len(opts.ActiveMask) > 0 && len(opts.ActiveMask) != wantIn {
		return nil, fmt.Errorf("-active count %d != -in count %d", len(opts.ActiveMask), wantIn)
	}

	if md.IsInstance && !receiverMatchesShape(md.Receiver, opts.InShapes[0]) {
		return nil, fmt.Errorf("-in self type %s is incompatible with receiver %q of '%s >> %s'",
			opts.InShapes[0].String(), md.Receiver, md.Receiver, md.Selector)
	}

	actMask := make([]bool, wantIn)
	for i := range opts.InShapes {
		if len(opts.ActiveMask) > 0 {
			actMask[i] = opts.ActiveMask[i]
		} else {
			actMask[i] = shapeHasFloat(opts.InShapes[i])
		}
	}

	var selfShape Shape
	var selfActive bool
	var paramShapes []Shape
	var paramAct []bool
	if md.IsInstance {
		selfShape = opts.InShapes[0]
		selfActive = actMask[0]
		paramShapes = opts.InShapes[1:]
		paramAct = actMask[1:]
	} else {
		paramShapes = opts.InShapes
		paramAct = actMask
	}

	lowerer := newANFLowerer(c)
	fn, err := lowerer.lowerEntry(md.Body, md.IsInstance, selfShape, selfActive, md.Params, paramShapes, paramAct, nil)
	if err != nil {
		return nil, err
	}
	ad, err := diffANFFunc(fn)
	if err != nil {
		return nil, err
	}

	names, err := ast.GradNamesForMethod(md, opts.CustomName)
	if err != nil {
		return nil, err
	}
	stem := names.Stem
	if err := checkGradStemCollision(c, stem, md.Key(), false); err != nil {
		return nil, err
	}
	methodRecv := ""
	if md.IsInstance {
		methodRecv = md.Receiver
	}
	if err := checkGradSelectorCollision(c, md.Module, methodRecv, names, opts.Split); err != nil {
		return nil, err
	}

	inputDimSet := map[string]bool{}
	for _, ds := range collectShapeSymbolicDims(opts.InShapes) {
		inputDimSet[ds] = true
	}
	normTapeShapes := make([]Shape, len(ad.TapeShapes))
	for i, ts := range ad.TapeShapes {
		normTapeShapes[i] = normalizeTapeSlotShape(ts, inputDimSet)
	}

	gradShapeDecl, gradShape := buildGradShapeDecl(md.Module, stem+"Grad", md.IsInstance, selfShape, selfActive, md.Params, paramShapes, paramAct)
	tapeShapeDecl, tapeShape := buildTapeShapeDecl(md.Module, stem+"Tape", normTapeShapes)

	dOutName := uniqueParamName("dOut", md.Params)
	methodReserved := collectGradReservedIdents(c, append(append([]string{"self"}, md.Params...), dOutName)...)

	// Build input expressions (`self` if instance, followed by `md.Params`):
	buildMethodInExprs := func(g *astGen) ([]ast.Expr, map[string]ast.Expr) {
		var ins []ast.Expr
		w := map[string]ast.Expr{}
		if md.IsInstance {
			selfExpr := ast.Expr{Kind: ast.ExprSelf}
			ins = append(ins, selfExpr)
			registerShapeWitness(g, selfShape, selfExpr, w)
		}
		for i, pn := range md.Params {
			ins = append(ins, astIdent(pn))
			registerShapeWitness(g, paramShapes[i], astIdent(pn), w)
		}
		return ins, w
	}

	// 1. Combined VJP `MethodDecl`
	gVJP := newASTGenForCorpus(c, methodReserved)
	vjpIns, vjpW := buildMethodInExprs(gVJP)
	primalOut, tapes, err := ad.emitFwd(gVJP, vjpIns)
	if err != nil {
		return nil, err
	}
	grads, err := ad.emitBwd(gVJP, tapes, astIdent(dOutName), vjpW)
	if err != nil {
		return nil, err
	}
	gradVal := constructGradShapeExpr(gradShape, grads)
	vjpRes := gradVal
	if opts.KeepPrimal {
		vjpRes = astTuple2(primalOut, gradVal)
	}

	vjpKws := names.VJPKws
	var vjpParams []string
	if md.IsBinary {
		vjpParams = []string{md.Params[0], dOutName}
	} else if len(md.Params) == 0 {
		vjpParams = []string{dOutName}
	} else {
		vjpParams = append(append([]string(nil), md.Params...), dOutName)
	}

	vjpMethod := &ast.MethodDecl{
		IsInstance: md.IsInstance,
		Module:     md.Module,
		Receiver:   md.Receiver,
		Selector:   strings.Join(vjpKws, ""),
		Keywords:   vjpKws,
		Params:     vjpParams,
		Body:       gVJP.finish(vjpRes),
	}

	// 2. Split Forward (`...Fwd...`) & Backward (`<Stem>Tape >> bwd: dOut`)
	gFwd := newASTGenForCorpus(c, methodReserved)
	fwdIns, fwdW := buildMethodInExprs(gFwd)
	fwdPrimal, fwdTapes, err := ad.emitFwd(gFwd, fwdIns)
	if err != nil {
		return nil, err
	}
	paddedFwdTapes := make([]ast.Expr, len(fwdTapes))
	for i, te := range fwdTapes {
		pt, err := padTapeExprForSplit(gFwd, te, ad.TapeShapes[i], inputDimSet, fwdW)
		if err != nil {
			return nil, err
		}
		paddedFwdTapes[i] = pt
	}
	tapeVal := constructTapeShapeExpr(tapeShape, paddedFwdTapes)
	fwdSel, fwdKws := names.FwdSel, names.FwdKws
	fwdMethod := &ast.MethodDecl{
		IsInstance: md.IsInstance,
		Module:     md.Module,
		Receiver:   md.Receiver,
		Selector:   fwdSel,
		Keywords:   fwdKws,
		Params:     append([]string(nil), md.Params...),
		Body:       gFwd.finish(astTuple2(fwdPrimal, tapeVal)),
	}

	gBwd := newASTGenForCorpus(c, collectGradReservedIdents(c, "self", "dOut"))
	rawBwdTapeSlots := readTapeShapeSlots(ast.Expr{Kind: ast.ExprSelf}, tapeShape, len(ad.TapeShapes))
	bwdOuterWitness := map[string]ast.Expr{}
	for i, rts := range rawBwdTapeSlots {
		registerShapeWitness(gBwd, normTapeShapes[i], rts, bwdOuterWitness)
	}
	bwdTapeSlots := make([]ast.Expr, len(rawBwdTapeSlots))
	for i, rts := range rawBwdTapeSlots {
		bwdTapeSlots[i] = unpadTapeExprForSplit(gBwd, rts, ad.TapeShapes[i], inputDimSet)
	}
	bwdGrads, err := ad.emitBwd(gBwd, bwdTapeSlots, astIdent("dOut"), bwdOuterWitness)
	if err != nil {
		return nil, err
	}
	bwdMethod := &ast.MethodDecl{
		IsInstance: true,
		Module:     md.Module,
		Receiver:   tapeShape.ShapeName,
		Selector:   "bwd:",
		Keywords:   []string{"bwd:"},
		Params:     []string{"dOut"},
		Body:       gBwd.finish(constructGradShapeExpr(gradShape, bwdGrads)),
	}

	return &GradDeclResult{
		TargetFile:    md.ImportedFrom,
		Stem:          stem,
		OutShape:      ad.OutShape,
		GradShape:     gradShape,
		TapeShape:     tapeShape,
		HasTape:       len(ad.TapeShapes) > 0,
		GradShapeDecl: gradShapeDecl,
		TapeShapeDecl: &tapeShapeDecl,
		VJPMethod:     vjpMethod,
		FwdMethod:     fwdMethod,
		BwdMethod:     bwdMethod,
	}, nil
}

func receiverMatchesShape(recv string, sh Shape) bool {
	switch recv {
	case "Value":
		return true
	case "Number":
		return IsFloatKind(sh.Kind) || sh.Kind == KindInt
	case "Float":
		return IsFloatKind(sh.Kind)
	case "Int":
		return sh.Kind == KindInt
	case "Bool":
		return sh.Kind == KindBool
	case "ZeroCot":
		return sh.Kind == KindZeroCot
	case "Tuple":
		return sh.Kind == KindPair
	case "Array":
		return sh.Kind == KindArray
	default:
		return sh.Kind == KindShape && sh.ShapeName == recv
	}
}

func canonicalSlicedDimSym(dimSym string, removed int) string {
	if removed <= 0 {
		return dimSym
	}
	if idx := strings.LastIndex(dimSym, "_minus_"); idx > 0 {
		if prev, err := strconv.Atoi(dimSym[idx+len("_minus_"):]); err == nil && prev >= 0 {
			return fmt.Sprintf("%s_minus_%d", dimSym[:idx], prev+removed)
		}
	}
	return fmt.Sprintf("%s_minus_%d", dimSym, removed)
}

func parseDerivedSliceDim(dimSym string, inputDims map[string]bool) (baseDim string, drop int, ok bool) {
	if dimSym == "" || inputDims[dimSym] {
		return "", 0, false
	}
	idx := strings.LastIndex(dimSym, "_minus_")
	if idx <= 0 {
		return "", 0, false
	}
	base := dimSym[:idx]
	if !inputDims[base] {
		return "", 0, false
	}
	k, err := strconv.Atoi(dimSym[idx+len("_minus_"):])
	if err != nil || k <= 0 {
		return "", 0, false
	}
	return base, k, true
}

func shapeHasDerivedSliceDim(s Shape, inputDims map[string]bool) bool {
	switch s.Kind {
	case KindArray:
		if s.ArrayLen == 0 {
			if _, _, ok := parseDerivedSliceDim(s.DimSym, inputDims); ok {
				return true
			}
		}
		return shapeHasDerivedSliceDim(*s.Elem, inputDims)
	case KindPair:
		return shapeHasDerivedSliceDim(*s.Left, inputDims) || shapeHasDerivedSliceDim(*s.Right, inputDims)
	case KindShape:
		for _, sl := range s.SlotShapes {
			if shapeHasDerivedSliceDim(sl, inputDims) {
				return true
			}
		}
	}
	return false
}

func normalizeTapeSlotShape(s Shape, inputDims map[string]bool) Shape {
	if !shapeHasDerivedSliceDim(s, inputDims) {
		return s
	}
	switch s.Kind {
	case KindArray:
		el := normalizeTapeSlotShape(*s.Elem, inputDims)
		if s.ArrayLen > 0 {
			return ArrayShape(s.ArrayLen, el)
		}
		if base, _, ok := parseDerivedSliceDim(s.DimSym, inputDims); ok {
			return SymbolicArrayShape(base, el)
		}
		return SymbolicArrayShape(s.DimSym, el)
	case KindPair:
		out := PairShape(normalizeTapeSlotShape(*s.Left, inputDims), normalizeTapeSlotShape(*s.Right, inputDims))
		out.TupleArity = s.TupleArity
		return out
	case KindShape:
		slots := make([]Shape, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			slots[i] = normalizeTapeSlotShape(sl, inputDims)
		}
		var targs []string
		for _, ta := range s.TypeArgs {
			if base, _, ok := parseDerivedSliceDim(ta, inputDims); ok {
				targs = append(targs, base)
			} else {
				targs = append(targs, ta)
			}
		}
		return NominalShapeWithPrec(s.ShapeName, s.ShapePrec, targs, s.SlotNames, slots)
	default:
		return s
	}
}

func padTapeExprForSplit(g *astGen, expr ast.Expr, origShape Shape, inputDims map[string]bool, witness map[string]ast.Expr) (ast.Expr, error) {
	if !shapeHasDerivedSliceDim(origShape, inputDims) {
		return expr, nil
	}
	switch origShape.Kind {
	case KindArray:
		cur := expr
		if shapeHasDerivedSliceDim(*origShape.Elem, inputDims) {
			pe := g.freshParam("pe")
			sg := g.subGen()
			pel, err := padTapeExprForSplit(sg, astIdent(pe), *origShape.Elem, inputDims, witness)
			if err != nil {
				return ast.Expr{}, err
			}
			cur = g.bind("pme", g.prim(ast.OpMap, cur, astBlock([]string{pe}, sg.finish(pel))))
		}
		if origShape.ArrayLen == 0 {
			if baseDim, _, ok := parseDerivedSliceDim(origShape.DimSym, inputDims); ok {
				indices, err := buildIndicesExpr(g, SymbolicArrayShape(baseDim, ScalarShape(KindInt)), witness)
				if err != nil {
					return ast.Expr{}, err
				}
				src := g.bind("tsl", cur)
				srcLen := g.bind("tsn", g.prim(ast.OpSize, src))
				pi := g.freshParam("pi")
				clamped := g.prim(ast.OpSelect, g.prim(ast.OpLt, astIdent(pi), srcLen), astIdent(pi), astInt(0))
				cur = g.bind("tpad", g.prim(ast.OpMap, indices,
					astBlock([]string{pi}, ast.Body{Result: g.prim(ast.OpAt, src, clamped)}),
				))
			}
		}
		return cur, nil
	case KindPair:
		children := TupleChildShapes(origShape)
		parts := g.unpackTuple(g.bind("tpp", expr), len(children))
		padded := make([]ast.Expr, len(children))
		for i, ch := range children {
			pe, err := padTapeExprForSplit(g, parts[i], ch, inputDims, witness)
			if err != nil {
				return ast.Expr{}, err
			}
			padded[i] = pe
		}
		return astMakeTuple(padded), nil
	case KindShape:
		sv := g.bind("tps", expr)
		fields := make([]ast.Expr, len(origShape.SlotShapes))
		for i, sl := range origShape.SlotShapes {
			pf, err := padTapeExprForSplit(g, astSlotRead(sv, origShape.SlotNames[i]), sl, inputDims, witness)
			if err != nil {
				return ast.Expr{}, err
			}
			fields[i] = pf
		}
		return astShapeCtor(normalizeTapeSlotShape(origShape, inputDims), fields), nil
	default:
		return expr, nil
	}
}

func unpadTapeExprForSplit(g *astGen, expr ast.Expr, origShape Shape, inputDims map[string]bool) ast.Expr {
	if !shapeHasDerivedSliceDim(origShape, inputDims) {
		return expr
	}
	switch origShape.Kind {
	case KindArray:
		cur := expr
		if origShape.ArrayLen == 0 {
			if _, dropK, ok := parseDerivedSliceDim(origShape.DimSym, inputDims); ok {
				cur = g.bind("tunp", g.prim(ast.OpSlice, cur, astInt(0), astInt(dropK)))
			}
		}
		if shapeHasDerivedSliceDim(*origShape.Elem, inputDims) {
			pe := g.freshParam("ue")
			sg := g.subGen()
			uel := unpadTapeExprForSplit(sg, astIdent(pe), *origShape.Elem, inputDims)
			cur = g.bind("ume", g.prim(ast.OpMap, cur, astBlock([]string{pe}, sg.finish(uel))))
		}
		return cur
	case KindPair:
		children := TupleChildShapes(origShape)
		parts := g.unpackTuple(g.bind("tup", expr), len(children))
		unpadded := make([]ast.Expr, len(children))
		for i, ch := range children {
			unpadded[i] = unpadTapeExprForSplit(g, parts[i], ch, inputDims)
		}
		return astMakeTuple(unpadded)
	case KindShape:
		sv := g.bind("tus", expr)
		fields := make([]ast.Expr, len(origShape.SlotShapes))
		for i, sl := range origShape.SlotShapes {
			fields[i] = unpadTapeExprForSplit(g, astSlotRead(sv, origShape.SlotNames[i]), sl, inputDims)
		}
		return astShapeCtor(origShape, fields)
	default:
		return expr
	}
}

func collectShapeSymbolicDims(shapes []Shape) []string {
	seen := map[string]bool{}
	var dims []string
	var walk func(s Shape)
	walk = func(s Shape) {
		switch s.Kind {
		case KindArray:
			if s.ArrayLen == 0 && s.DimSym != "" {
				for _, atom := range strings.Split(s.DimSym, "*") {
					if _, err := strconv.Atoi(atom); err != nil && !seen[atom] {
						seen[atom] = true
						dims = append(dims, atom)
					}
				}
			}
			walk(*s.Elem)
		case KindPair:
			walk(*s.Left)
			walk(*s.Right)
		case KindShape:
			for _, ta := range s.TypeArgs {
				for _, atom := range strings.Split(ta, "*") {
					if _, err := strconv.Atoi(atom); err != nil && !seen[atom] {
						seen[atom] = true
						dims = append(dims, atom)
					}
				}
			}
			for _, sl := range s.SlotShapes {
				walk(sl)
			}
		}
	}
	for _, s := range shapes {
		walk(s)
	}
	return dims
}

func buildGradShapeDecl(module, name string, hasSelf bool, selfShape Shape, selfAct bool, paramNames []string, paramShapes []Shape, paramAct []bool) (ast.ShapeDecl, Shape) {
	var slotNames []string
	var slotShapes []Shape

	if hasSelf {
		cs := ScalarShape(KindZeroCot)
		if selfAct {
			cs = CotShape(selfShape)
		}
		slotNames = append(slotNames, "dSelf")
		slotShapes = append(slotShapes, cs)
	}
	for i, pn := range paramNames {
		cs := ScalarShape(KindZeroCot)
		if paramAct[i] {
			cs = CotShape(paramShapes[i])
		}
		dName := "d" + strings.ToUpper(pn[:1]) + pn[1:]
		slotNames = append(slotNames, dName)
		slotShapes = append(slotShapes, cs)
	}
	if len(slotNames) == 0 {
		slotNames = []string{"empty"}
		slotShapes = []Shape{ScalarShape(KindZeroCot)}
	}

	dimParams := collectShapeSymbolicDims(slotShapes)
	slots := make([]ast.SlotDecl, len(slotNames))
	for i := range slotNames {
		slots[i] = ast.SlotDecl{
			Name: slotNames[i],
			Type: ShapeToTypeExpr(slotShapes[i]),
		}
	}
	sd := ast.ShapeDecl{
		Name:      name,
		Module:    module,
		DimParams: dimParams,
		Slots:     slots,
	}
	return sd, NominalShape(name, dimParams, slotNames, slotShapes)
}

func buildTapeShapeDecl(module, name string, tapeShapes []Shape) (ast.ShapeDecl, Shape) {
	var slotNames []string
	var slotShapes []Shape
	if len(tapeShapes) == 0 {
		slotNames = []string{"empty"}
		slotShapes = []Shape{ScalarShape(KindZeroCot)}
	} else {
		for i, ts := range tapeShapes {
			slotNames = append(slotNames, fmt.Sprintf("s%d", i+1))
			slotShapes = append(slotShapes, ts)
		}
	}
	dimParams := collectShapeSymbolicDims(slotShapes)
	slots := make([]ast.SlotDecl, len(slotNames))
	for i := range slotNames {
		slots[i] = ast.SlotDecl{
			Name: slotNames[i],
			Type: ShapeToTypeExpr(slotShapes[i]),
		}
	}
	sd := ast.ShapeDecl{
		Name:      name,
		Module:    module,
		DimParams: dimParams,
		Slots:     slots,
	}
	return sd, NominalShape(name, dimParams, slotNames, slotShapes)
}

func constructGradShapeExpr(gradShape Shape, grads []ast.Expr) ast.Expr {
	if len(grads) == 0 {
		return astShapeCtor(gradShape, []ast.Expr{astZeroCot()})
	}
	return astShapeCtor(gradShape, grads)
}

func constructTapeShapeExpr(tapeShape Shape, tapes []ast.Expr) ast.Expr {
	if len(tapes) == 0 {
		return astShapeCtor(tapeShape, []ast.Expr{astZeroCot()})
	}
	return astShapeCtor(tapeShape, tapes)
}

func readTapeShapeSlots(tapeReceiver ast.Expr, tapeShape Shape, count int) []ast.Expr {
	if count == 0 {
		return nil
	}
	out := make([]ast.Expr, count)
	for i := 0; i < count; i++ {
		out[i] = astSlotRead(tapeReceiver, tapeShape.SlotNames[i])
	}
	return out
}

func uniqueParamName(base string, existing []string) string {
	used := map[string]bool{}
	for _, e := range existing {
		used[e] = true
	}
	if !used[base] {
		return base
	}
	for i := 0; ; i++ {
		cand := fmt.Sprintf("%s_%d", base, i)
		if !used[cand] {
			return cand
		}
	}
}

func allCorpusShapesForCollision(c *ast.Corpus) []ast.ShapeDecl {
	if len(c.AllRawShapes) > 0 {
		return c.AllRawShapes
	}
	return c.Shapes
}

func allCorpusMethodsForCollision(c *ast.Corpus) []ast.MethodDecl {
	if len(c.AllRawMethods) > 0 {
		return c.AllRawMethods
	}
	return c.Methods
}

func allCorpusKernelsForCollision(c *ast.Corpus) []ast.KernelDecl {
	if len(c.AllRawKernels) > 0 {
		return c.AllRawKernels
	}
	return c.Kernels
}

// checkGradStemCollision rejects underscore stem collisions between two distinct methods in the same import closure
// (e.g. `Foo_a >> b` vs `Foo >> a_b`, both producing `Foo_a_b_0Grad`), overridable via `-name`.
func checkGradStemCollision(c *ast.Corpus, stem string, targetIdentity string, isKernel bool) error {
	exists := false
	for _, s := range allCorpusShapesForCollision(c) {
		if s.Name == stem+"Grad" {
			exists = true
			break
		}
	}
	if !exists {
		return nil
	}
	methods := allCorpusMethodsForCollision(c)
	kernels := allCorpusKernelsForCollision(c)
	// If `<stem>Grad` already exists, verify whether it belongs to THIS target (idempotent regeneration)
	// or to a different colliding method/kernel!
	if isKernel {
		for _, md := range methods {
			if methodDefaultStem(md) == stem {
				return fmt.Errorf("cotangent shape stem collision %q with %s (pass -name to disambiguate)", stem+"Grad", md.Key())
			}
		}
		for _, kd := range kernels {
			if kd.Selector != targetIdentity && kernelDefaultStem(kd) == stem {
				return fmt.Errorf("cotangent shape stem collision %q with kernel %s (pass -name to disambiguate)", stem+"Grad", kd.Selector)
			}
		}
		return nil
	}
	for _, md := range methods {
		if md.Key() != targetIdentity && methodDefaultStem(md) == stem {
			return fmt.Errorf("cotangent shape stem collision %q between %s and %s (pass -name to disambiguate)",
				stem+"Grad", targetIdentity, md.Key())
		}
	}
	return nil
}

func methodDefaultStem(md ast.MethodDecl) string {
	words, arity := ast.SelectorWordsAndArity(md.Selector)
	tag := md.Module
	if md.IsInstance {
		tag = md.Receiver
	}
	return fmt.Sprintf("%s_%s_%d", tag, strings.Join(words, "_"), arity)
}

func kernelDefaultStem(kd ast.KernelDecl) string {
	words, arity := ast.SelectorWordsAndArity(kd.Selector)
	return fmt.Sprintf("%s_Kernel_%s_%d", kd.Module, strings.Join(words, "_"), arity)
}

// checkGradSelectorCollision refuses to generate a declaration whose selector is already taken by a
// declaration `lam grad` did not generate for this variant. Generated declarations always refer to the
// variant's reserved Grad/Tape shape; anything else with the same selector is the user's (or another
// variant's) code, and regenerating must never shadow or replace it.
func checkGradSelectorCollision(c *ast.Corpus, module, receiver string, names ast.GradNames, split bool) error {
	owned := names.OwnedShapes()
	sels := map[string]string{names.VJPSel(): "VJP"}
	if split {
		sels[names.FwdSel] = "Fwd"
	}
	methods := allCorpusMethodsForCollision(c)
	kernels := allCorpusKernelsForCollision(c)
	hint := "pass a different -name"
	if receiver != "" {
		for _, md := range methods {
			if md.IsInstance && md.Receiver == receiver {
				if what, ok := sels[md.Selector]; ok && !ast.MethodReferencesShapes(md, owned) {
					return fmt.Errorf("generated %s selector %q collides with existing method '%s >> %s' that 'lam grad' did not generate for this target (%s)",
						what, md.Selector, md.Receiver, md.Selector, hint)
				}
			}
		}
		return nil
	}
	// Module methods and kernels of one module share a selector namespace.
	if split && len(names.BwdKws) > 1 {
		sels[names.BwdSel()] = "Bwd"
	}
	for _, md := range methods {
		if !md.IsInstance && md.Module == module {
			if what, ok := sels[md.Selector]; ok && !ast.MethodReferencesShapes(md, owned) {
				return fmt.Errorf("generated %s selector %q collides with existing module method '%s.%s' that 'lam grad' did not generate for this target (%s)",
					what, md.Selector, md.Module, md.Selector, hint)
			}
		}
	}
	for _, kd := range kernels {
		if kd.Module == module {
			if what, ok := sels[kd.Selector]; ok && !ast.KernelReferencesShapes(kd, owned) {
				return fmt.Errorf("generated %s selector %q collides with existing kernel %q that 'lam grad' did not generate for this target (%s)",
					what, kd.Selector, kd.Selector, hint)
			}
		}
	}
	return nil
}
