package lam

import (
	"fmt"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// =============================================================================
// 1. Higher-Order Quotation Defunctionalizer (`.lam` -> First-Order `.lam`)
// =============================================================================
//
// DefunctionalizeSeq eliminates stack-resident quotations (`curry`, `i`, `dip`,
// dictionary macro calls, and combinators like `pair_map`, `pair_with`, `pair_zip`,
// `sum_cp`) into a flat first-order `.lam` AST where quotations appear ONLY as the
// static block arguments to `map`, `zip`, `reduce`, and `dip` (`\`).
//
// Representation invariant:
//   - Every data item occupies 1 runtime stack slot.
//   - An uncurried quotation (`CurryDepth == 0`) occupies 0 runtime stack slots.
//   - A curried quotation (`CurryDepth >= 1`) stores its bound values packed as a
//     single right-nested tuple in 1 runtime stack slot at the quotation's stack position.

type dfItem struct {
	IsQuot     bool
	Shape      Shape // data shape (or packed payload shape when IsQuot && CurryDepth > 0)
	CurryDepth int   // number of curried data values packed in runtime slot
	QuotBody   []ast.Node
	Const      *int64 // value of an integer literal, carried through routing
}

func (it dfItem) hasSlot() bool {
	return !it.IsQuot || it.CurryDepth > 0
}

type dfState struct {
	dict  map[string][]ast.Node
	stack []dfItem
	out   []ast.Node
	depth int
}

func (s *dfState) push(it dfItem) { s.stack = append(s.stack, it) }
func (s *dfState) pop(op string) (dfItem, error) {
	if len(s.stack) == 0 {
		return dfItem{}, fmt.Errorf("defunc %s: stack underflow", op)
	}
	it := s.stack[len(s.stack)-1]
	s.stack = s.stack[:len(s.stack)-1]
	return it, nil
}

func (s *dfState) emit(ns ...ast.Node) {
	s.out = append(s.out, ns...)
}

func unpackCurryShapes(packed Shape, depth int) []Shape {
	if depth <= 0 {
		return nil
	}
	res := make([]Shape, 0, depth)
	cur := packed
	for i := 0; i < depth-1; i++ {
		res = append(res, *cur.Left)
		cur = *cur.Right
	}
	res = append(res, cur)
	return res
}

func unpackCurryNodes(depth int) []ast.Node {
	if depth <= 1 {
		return nil
	}
	ns := make([]ast.Node, depth-1)
	for i := range ns {
		ns[i] = ast.SymNode(".")
	}
	return ns
}

// DefunctionalizeSeq lowers any Laminate AST sequence (given input `inShapes`) into a first-order Laminate AST.
func DefunctionalizeSeq(dict map[string][]ast.Node, seq []ast.Node, inShapes []Shape) ([]ast.Node, []Shape, error) {
	st := &dfState{dict: dict}
	for _, sh := range inShapes {
		st.push(dfItem{Shape: sh})
	}
	if err := st.evalSeq(seq); err != nil {
		return nil, nil, err
	}
	outShapes := make([]Shape, 0, len(st.stack))
	for _, it := range st.stack {
		if it.IsQuot {
			return nil, nil, fmt.Errorf("defunc: sequence cannot leave unapplied quotation on final stack")
		}
		outShapes = append(outShapes, it.Shape)
	}
	return st.out, outShapes, nil
}

func (s *dfState) evalSubIsolated(initShapes []Shape, q dfItem) ([]ast.Node, []Shape, error) {
	sub := &dfState{dict: s.dict, depth: s.depth + 1}
	for _, sh := range initShapes {
		sub.push(dfItem{Shape: sh})
	}
	var prefix []ast.Node
	if q.CurryDepth > 0 {
		// Runtime isolated sub-stack receives packed payload on top; unpack it into individual bound values.
		prefix = unpackCurryNodes(q.CurryDepth)
		for _, bsh := range unpackCurryShapes(q.Shape, q.CurryDepth) {
			sub.push(dfItem{Shape: bsh})
		}
	}
	if err := sub.evalSeq(q.QuotBody); err != nil {
		return nil, nil, err
	}
	outShapes := make([]Shape, 0, len(sub.stack))
	for _, it := range sub.stack {
		if it.IsQuot {
			return nil, nil, fmt.Errorf("defunc: isolated block left quotation on stack")
		}
		outShapes = append(outShapes, it.Shape)
	}
	return append(prefix, sub.out...), outShapes, nil
}

func (s *dfState) evalSeq(nodes []ast.Node) error {
	if s.depth > 256 {
		return fmt.Errorf("defunc depth exceeded")
	}
	s.depth++
	defer func() { s.depth-- }()

	for _, n := range nodes {
		if n.IsQuot {
			s.push(dfItem{IsQuot: true, QuotBody: ast.CloneNodes(n.Items)})
			continue
		}
		switch n.Atom {
		case ast.AtomInt:
			s.emit(n)
			lit := n.Int
			s.push(dfItem{Shape: ScalarShape(KindInt), Const: &lit})
		case ast.AtomFloat:
			s.emit(n)
			s.push(dfItem{Shape: ScalarShape(KindFloat)})
		case ast.AtomBool:
			s.emit(n)
			s.push(dfItem{Shape: ScalarShape(KindBool)})
		case ast.AtomSym:
			if err := s.evalWord(n.Sym); err != nil {
				return err
			}
		default:
			return fmt.Errorf("defunc: unsupported literal")
		}
	}
	return nil
}

func (s *dfState) evalWord(name string) error {
	if body, ok := s.dict[name]; ok {
		return s.evalSeq(body)
	}
	switch name {
	case "^":
		v, err := s.pop(name)
		if err != nil {
			return err
		}
		if v.hasSlot() {
			s.emit(ast.SymNode("^"))
		}
		s.push(v)
		s.push(v)
		return nil

	case "_":
		v, err := s.pop(name)
		if err != nil {
			return err
		}
		if v.hasSlot() {
			s.emit(ast.SymNode("_"))
		}
		return nil

	case "~":
		b, err := s.pop(name)
		if err != nil {
			return err
		}
		a, err := s.pop(name)
		if err != nil {
			return err
		}
		if a.hasSlot() && b.hasSlot() {
			s.emit(ast.SymNode("~"))
		}
		s.push(b)
		s.push(a)
		return nil

	case `\`:
		q, err := s.pop(name)
		if err != nil {
			return err
		}
		if !q.IsQuot {
			return fmt.Errorf("defunc %s: expected quotation", name)
		}
		x, err := s.pop(name)
		if err != nil {
			return err
		}
		// If q has a runtime curried payload AND x has a runtime slot, runtime stack is [..., x, q_payload].
		// Swap them so q_payload sits below x before dipping!
		if q.hasSlot() && x.hasSlot() {
			s.emit(ast.SymNode("~"))
		}
		savedOut := s.out
		s.out = nil
		if err := s.execQuotInline(q); err != nil {
			return err
		}
		innerNodes := s.out
		s.out = savedOut
		if x.hasSlot() {
			if len(innerNodes) > 0 {
				s.emit(ast.QuotNode(innerNodes), ast.SymNode(`\`))
			}
		} else {
			s.emit(innerNodes...)
		}
		s.push(x)
		return nil

	case "i":
		q, err := s.pop("i")
		if err != nil {
			return err
		}
		if !q.IsQuot {
			return fmt.Errorf("defunc i: expected quotation")
		}
		return s.execQuotInline(q)

	case "'":
		q, err := s.pop(name)
		if err != nil {
			return err
		}
		if !q.IsQuot {
			return fmt.Errorf("defunc %s: expected quotation", name)
		}
		x, err := s.pop(name)
		if err != nil {
			return err
		}
		if x.IsQuot {
			return fmt.Errorf("defunc %s: cannot capture quotation", name)
		}
		if q.CurryDepth == 0 {
			// x is already sitting in 1 runtime slot at this stack position!
			s.push(dfItem{
				IsQuot:     true,
				Shape:      x.Shape,
				CurryDepth: 1,
				QuotBody:   q.QuotBody,
			})
			return nil
		}
		// Runtime stack has [..., x, q_payload]; pack into single runtime pair slot (x, q_payload).
		s.emit(ast.SymNode(","))
		s.push(dfItem{
			IsQuot:     true,
			Shape:      PairShape(x.Shape, q.Shape),
			CurryDepth: q.CurryDepth + 1,
			QuotBody:   q.QuotBody,
		})
		return nil

	case ",":
		b, err := s.pop(name)
		if err != nil {
			return err
		}
		a, err := s.pop(name)
		if err != nil {
			return err
		}
		if a.IsQuot || b.IsQuot {
			return fmt.Errorf("defunc %s: cannot pair quotation", name)
		}
		s.emit(ast.SymNode(","))
		s.push(dfItem{Shape: PairShape(a.Shape, b.Shape)})
		return nil

	case ".":
		p, err := s.pop(name)
		if err != nil {
			return err
		}
		if p.IsQuot || p.Shape.Kind != KindPair {
			return fmt.Errorf("defunc %s: expected pair, got %s", name, p.Shape.String())
		}
		s.emit(ast.SymNode("."))
		s.push(dfItem{Shape: *p.Shape.Left})
		s.push(dfItem{Shape: *p.Shape.Right})
		return nil

	case "+", "-", "*":
		b, err := s.pop(name)
		if err != nil {
			return err
		}
		a, err := s.pop(name)
		if err != nil {
			return err
		}
		s.emit(ast.SymNode(name))
		outK := KindFloat
		if a.Shape.Kind == KindInt && b.Shape.Kind == KindInt {
			outK = KindInt
		}
		s.push(dfItem{Shape: ScalarShape(outK)})
		return nil

	case "/":
		b, err := s.pop("/")
		if err != nil {
			return err
		}
		a, err := s.pop("/")
		if err != nil {
			return err
		}
		s.emit(ast.SymNode("/"))
		outK := KindFloat
		if a.Shape.Kind == KindInt && b.Shape.Kind == KindInt {
			outK = KindInt
		}
		s.push(dfItem{Shape: ScalarShape(outK)})
		return nil

	case "%":
		_, err := s.pop("%")
		if err != nil {
			return err
		}
		_, err = s.pop("%")
		if err != nil {
			return err
		}
		s.emit(ast.SymNode("%"))
		s.push(dfItem{Shape: ScalarShape(KindInt)})
		return nil

	case "sin", "cos", "exp", "sqrt":
		_, err := s.pop(name)
		if err != nil {
			return err
		}
		s.emit(ast.SymNode(name))
		s.push(dfItem{Shape: ScalarShape(KindFloat)})
		return nil

	case "=", "<", ">", "and", "or":
		_, err := s.pop(name)
		if err != nil {
			return err
		}
		_, err = s.pop(name)
		if err != nil {
			return err
		}
		s.emit(ast.SymNode(name))
		s.push(dfItem{Shape: ScalarShape(KindBool)})
		return nil

	case "not":
		_, err := s.pop("not")
		if err != nil {
			return err
		}
		s.emit(ast.SymNode("not"))
		s.push(dfItem{Shape: ScalarShape(KindBool)})
		return nil

	case "select":
		fV, err := s.pop("select")
		if err != nil {
			return err
		}
		tV, err := s.pop("select")
		if err != nil {
			return err
		}
		_, err = s.pop("select")
		if err != nil {
			return err
		}
		s.emit(ast.SymNode("select"))
		outSh := tV.Shape
		if (tV.Shape.Kind == KindFloat || tV.Shape.Kind == KindInt) &&
			(fV.Shape.Kind == KindFloat || fV.Shape.Kind == KindInt) &&
			tV.Shape.Kind != fV.Shape.Kind {
			outSh = ScalarShape(KindFloat)
		}
		s.push(dfItem{Shape: outSh})
		return nil

	case "map":
		q, err := s.pop("map")
		if err != nil {
			return err
		}
		arr, err := s.pop("map")
		if err != nil {
			return err
		}
		if !q.IsQuot || arr.Shape.Kind != KindArray {
			return fmt.Errorf("defunc map: invalid arguments")
		}
		bodyNodes, outSh, err := s.evalSubIsolated([]Shape{*arr.Shape.Elem}, q)
		if err != nil {
			return err
		}
		if len(outSh) != 1 {
			return fmt.Errorf("defunc map: block must produce 1 item, got %d", len(outSh))
		}
		if q.hasSlot() {
			s.emit(ast.QuotNode(bodyNodes), ast.SymNode("'"), ast.SymNode("map"))
		} else {
			s.emit(ast.QuotNode(bodyNodes), ast.SymNode("map"))
		}
		s.push(dfItem{Shape: ArrayShape(arr.Shape.ArrayLen, outSh[0])})
		return nil

	case "zip":
		q, err := s.pop("zip")
		if err != nil {
			return err
		}
		arrB, err := s.pop("zip")
		if err != nil {
			return err
		}
		arrA, err := s.pop("zip")
		if err != nil {
			return err
		}
		if !q.IsQuot || arrA.Shape.Kind != KindArray || arrB.Shape.Kind != KindArray {
			return fmt.Errorf("defunc zip: invalid arguments")
		}
		// Normalize curried or uncurried zip into `[ pair ] zip` followed by `map` so AD has a single canonical map!
		bodyNodes, outSh, err := s.evalSubIsolated([]Shape{*arrA.Shape.Elem, *arrB.Shape.Elem}, q)
		if err != nil {
			return err
		}
		if len(outSh) != 1 {
			return fmt.Errorf("defunc zip: block must produce 1 item")
		}
		pairZip := []ast.Node{ast.QuotNode([]ast.Node{ast.SymNode(",")}), ast.SymNode("zip")}
		if q.hasSlot() {
			// Runtime stack is [..., arrA, arrB, q_payload]; dip `[ pair ] zip` underneath q_payload, then `[ [unpair] dip body ] curry map`!
			s.emit(ast.QuotNode(pairZip), ast.SymNode(`\`))
			unpPrefix := []ast.Node{ast.QuotNode([]ast.Node{ast.SymNode(".")}), ast.SymNode(`\`)}
			s.emit(ast.QuotNode(append(unpPrefix, bodyNodes...)), ast.SymNode("'"), ast.SymNode("map"))
		} else {
			s.emit(ast.QuotNode(bodyNodes), ast.SymNode("zip"))
		}
		s.push(dfItem{Shape: ArrayShape(arrA.Shape.ArrayLen, outSh[0])})
		return nil

	case "reduce":
		q, err := s.pop("reduce")
		if err != nil {
			return err
		}
		initV, err := s.pop("reduce")
		if err != nil {
			return err
		}
		arr, err := s.pop("reduce")
		if err != nil {
			return err
		}
		if !q.IsQuot || arr.Shape.Kind != KindArray {
			return fmt.Errorf("defunc reduce: invalid arguments")
		}
		bodyNodes, outSh, err := s.evalSubIsolated([]Shape{initV.Shape, *arr.Shape.Elem}, q)
		if err != nil {
			return err
		}
		if len(outSh) != 1 || !outSh[0].Equal(initV.Shape) {
			return fmt.Errorf("defunc reduce: step must preserve acc shape %s", initV.Shape.String())
		}
		if q.hasSlot() {
			s.emit(ast.QuotNode(bodyNodes), ast.SymNode("'"), ast.SymNode("reduce"))
		} else {
			s.emit(ast.QuotNode(bodyNodes), ast.SymNode("reduce"))
		}
		s.push(dfItem{Shape: initV.Shape})
		return nil

	case "scan":
		q, err := s.pop("scan")
		if err != nil {
			return err
		}
		initV, err := s.pop("scan")
		if err != nil {
			return err
		}
		arr, err := s.pop("scan")
		if err != nil {
			return err
		}
		if !q.IsQuot || arr.Shape.Kind != KindArray {
			return fmt.Errorf("defunc scan: invalid arguments")
		}
		bodyNodes, outSh, err := s.evalSubIsolated([]Shape{initV.Shape, *arr.Shape.Elem}, q)
		if err != nil {
			return err
		}
		if len(outSh) != 1 || !outSh[0].Equal(initV.Shape) {
			return fmt.Errorf("defunc scan: step must preserve acc shape %s", initV.Shape.String())
		}
		if q.hasSlot() {
			s.emit(ast.QuotNode(bodyNodes), ast.SymNode("'"), ast.SymNode("scan"))
		} else {
			s.emit(ast.QuotNode(bodyNodes), ast.SymNode("scan"))
		}
		s.push(dfItem{Shape: ArrayShape(arr.Shape.ArrayLen, initV.Shape)})
		return nil

	case "at":
		_, err := s.pop("at")
		if err != nil {
			return err
		}
		arr, err := s.pop("at")
		if err != nil {
			return err
		}
		s.emit(ast.SymNode("at"))
		s.push(dfItem{Shape: *arr.Shape.Elem})
		return nil

	case "length":
		_, err := s.pop("length")
		if err != nil {
			return err
		}
		s.emit(ast.SymNode("length"))
		s.push(dfItem{Shape: ScalarShape(KindInt)})
		return nil

	case "rotate":
		_, err := s.pop("rotate")
		if err != nil {
			return err
		}
		arr, err := s.pop("rotate")
		if err != nil {
			return err
		}
		s.emit(ast.SymNode("rotate"))
		s.push(arr)
		return nil

	case "shift3d":
		_, err := s.pop("shift3d")
		if err != nil {
			return err
		}
		_, err = s.pop("shift3d")
		if err != nil {
			return err
		}
		arr, err := s.pop("shift3d")
		if err != nil {
			return err
		}
		s.emit(ast.SymNode("shift3d"))
		s.push(arr)
		return nil

	case "slice":
		dropEnd, err := s.pop("slice")
		if err != nil {
			return err
		}
		startV, err := s.pop("slice")
		if err != nil {
			return err
		}
		arr, err := s.pop("slice")
		if err != nil {
			return err
		}
		if startV.Const == nil || dropEnd.Const == nil {
			return fmt.Errorf("defunc slice: bounds must be integer literals")
		}
		stIdx := int(*startV.Const)
		deIdx := int(*dropEnd.Const)
		s.emit(ast.SymNode("slice"))
		s.push(dfItem{Shape: ArrayShape(arr.Shape.ArrayLen-stIdx-deIdx, *arr.Shape.Elem)})
		return nil

	case "iota":
		nV, err := s.pop("iota")
		if err != nil {
			return err
		}
		if nV.Const == nil || *nV.Const < 1 {
			return fmt.Errorf("defunc iota: length must be a positive integer literal")
		}
		n := int(*nV.Const)
		s.emit(ast.SymNode("iota"))
		s.push(dfItem{Shape: ArrayShape(n, ScalarShape(KindInt))})
		return nil

	case "branch":
		fQ, err := s.pop("branch")
		if err != nil {
			return err
		}
		tQ, err := s.pop("branch")
		if err != nil {
			return err
		}
		cond, err := s.pop("branch")
		if err != nil {
			return err
		}
		if !tQ.IsQuot || !fQ.IsQuot || cond.IsQuot || cond.Shape.Kind != KindBool {
			return fmt.Errorf("defunc branch: expected (bool [T] [F])")
		}
		// An arm that captured values with ' holds them in a runtime slot above `cond`. Move `cond` to the
		// top so both arms see `[... slotT slotF]`; each arm drops the other's slot and unpacks its own.
		tSlot, fSlot := tQ.CurryDepth > 0, fQ.CurryDepth > 0
		nSlots := 0
		if tSlot {
			nSlots++
		}
		if fSlot {
			nSlots++
		}
		s.emit(bubbleUp(nSlots)...)
		runArm := func(q dfItem, prelude []ast.Node) ([]ast.Node, []dfItem, error) {
			sub := &dfState{dict: s.dict, depth: s.depth, stack: append([]dfItem(nil), s.stack...), out: prelude}
			if q.CurryDepth > 0 {
				sub.emit(unpackCurryNodes(q.CurryDepth)...)
				for _, bsh := range unpackCurryShapes(q.Shape, q.CurryDepth) {
					sub.push(dfItem{Shape: bsh})
				}
			}
			if err := sub.evalSeq(q.QuotBody); err != nil {
				return nil, nil, err
			}
			return sub.out, sub.stack, nil
		}
		var tPre, fPre []ast.Node
		if fSlot {
			tPre = sym("_")
		}
		if tSlot && fSlot {
			fPre = sym("~", "_")
		} else if tSlot {
			fPre = sym("_")
		}
		tOut, tStack, err := runArm(tQ, tPre)
		if err != nil {
			return err
		}
		fOut, fStack, err := runArm(fQ, fPre)
		if err != nil {
			return err
		}
		if len(tStack) != len(fStack) {
			return fmt.Errorf("defunc branch: arms leave different stack heights (%d vs %d)", len(tStack), len(fStack))
		}
		for i := range tStack {
			a, b := tStack[i], fStack[i]
			if a.IsQuot != b.IsQuot || a.CurryDepth != b.CurryDepth ||
				(a.IsQuot && ast.FormatSeq(a.QuotBody) != ast.FormatSeq(b.QuotBody)) ||
				(a.hasSlot() && !a.Shape.Equal(b.Shape)) {
				return fmt.Errorf("grad: branch arms must leave identical stack shapes for reverse-mode AD (item %d differs)", i)
			}
		}
		s.emit(ast.QuotNode(tOut), ast.QuotNode(fOut), ast.SymNode("branch"))
		s.stack = tStack
		return nil

	default:
		return fmt.Errorf("defunc: unsupported word %q", name)
	}
}

func (s *dfState) execQuotInline(q dfItem) error {
	if q.CurryDepth > 0 {
		// Top of runtime stack holds q's packed payload; unpack it onto s.stack!
		s.emit(unpackCurryNodes(q.CurryDepth)...)
		for _, bsh := range unpackCurryShapes(q.Shape, q.CurryDepth) {
			s.push(dfItem{Shape: bsh})
		}
	}
	return s.evalSeq(q.QuotBody)
}

// =============================================================================
// 2. Concatenative Source-to-Source Reverse-Mode Automatic Differentiation
// =============================================================================
//
// Exploits concatenative categorical duality:
//   (f g)† = g† f†
//   dup†   = +       |  +†      = dup
//   drop†  = zero    |  lit†    = drop
//   swap†  = swap    |  pair†   = unpair   |  unpair† = pair
//   ([Q] dip)† = [Q†] dip
//
// Only nonlinear operations with active differentiable operands (`*`, `/`, `sin`,
// `cos`, `exp`, `sqrt`, `select`, `map`, `zip`, `reduce`) record minimal primal
// values onto an unboxed nested-`pair` functional tape at the bottom of each scope.

type adVal struct {
	Shape    Shape
	Active   bool
	Left     *adVal
	Right    *adVal
	Elem     *adVal
	ConstLit *ast.Node // set if compile-time scalar literal
	AccTag   int       // used solely by checkIdentityAcc (1 = exact unit acc, -1 = invalid use)
}

func makeADVal(s Shape, active bool) adVal {
	switch s.Kind {
	case KindFloat:
		return adVal{Shape: s, Active: active}
	case KindInt, KindBool:
		return adVal{Shape: s, Active: false}
	case KindPair:
		l := makeADVal(*s.Left, active)
		r := makeADVal(*s.Right, active)
		return adVal{Shape: s, Active: l.AnyActive() || r.AnyActive(), Left: &l, Right: &r}
	case KindArray:
		el := makeADVal(*s.Elem, active)
		return adVal{Shape: s, Active: el.AnyActive(), Elem: &el}
	}
	return adVal{Shape: s}
}

func (v adVal) AnyActive() bool {
	switch v.Shape.Kind {
	case KindFloat:
		return v.Active
	case KindPair:
		return v.Left.AnyActive() || v.Right.AnyActive()
	case KindArray:
		return v.Elem.AnyActive()
	}
	return false
}

func pairADVal(a, b adVal) adVal {
	la, rb := a, b
	return adVal{
		Shape:  PairShape(a.Shape, b.Shape),
		Active: a.AnyActive() || b.AnyActive(),
		Left:   &la,
		Right:  &rb,
	}
}

func shapeHasArray(s Shape) bool {
	if s.Kind == KindArray {
		return true
	}
	if s.Kind == KindPair {
		return shapeHasArray(*s.Left) || shapeHasArray(*s.Right)
	}
	return false
}

// zeroFromTemplateNodes transforms an existing runtime value `[tmpl : s] -> [zero : s]` for arbitrary shapes (including nested arrays).
func zeroFromTemplateNodes(s Shape) []ast.Node {
	switch s.Kind {
	case KindFloat:
		return []ast.Node{ast.SymNode("_"), ast.FloatNode(0.0)}
	case KindInt:
		return []ast.Node{ast.SymNode("_"), ast.IntNode(0)}
	case KindBool:
		return []ast.Node{ast.SymNode("_"), ast.BoolNode(false)}
	case KindPair:
		zL := zeroFromTemplateNodes(*s.Left)
		zR := zeroFromTemplateNodes(*s.Right)
		out := []ast.Node{ast.SymNode("."), ast.QuotNode(zL), ast.SymNode(`\`)}
		out = append(out, zR...)
		out = append(out, ast.SymNode(","))
		return out
	case KindArray:
		return []ast.Node{ast.QuotNode(zeroFromTemplateNodes(*s.Elem)), ast.SymNode("map")}
	}
	return nil
}

// ZeroShapeNodes emits `.lam` nodes constructing a zero cotangent of scalar/pair shape `s`.
func ZeroShapeNodes(s Shape) ([]ast.Node, error) {
	switch s.Kind {
	case KindFloat:
		return []ast.Node{ast.FloatNode(0.0)}, nil
	case KindInt:
		return []ast.Node{ast.IntNode(0)}, nil
	case KindBool:
		return []ast.Node{ast.BoolNode(false)}, nil
	case KindPair:
		ln, err := ZeroShapeNodes(*s.Left)
		if err != nil {
			return nil, err
		}
		rn, err := ZeroShapeNodes(*s.Right)
		if err != nil {
			return nil, err
		}
		out := append([]ast.Node{}, ln...)
		out = append(out, rn...)
		out = append(out, ast.SymNode(","))
		return out, nil
	case KindArray:
		// A constant array needs no template: map a literal-length index array to the element zero.
		ze, err := ZeroShapeNodes(*s.Elem)
		if err != nil {
			return nil, err
		}
		return cat([]ast.Node{ast.IntNode(int64(s.ArrayLen))}, sym("iota"), quot(sym("_"), ze), sym("map")), nil
	}
	return nil, fmt.Errorf("ZeroShapeNodes: unsupported shape %s", s.String())
}

// iotaNodes pushes the index array `[0 1 .. n-1]`.
func iotaNodes(n int) []ast.Node {
	return []ast.Node{ast.IntNode(int64(n)), ast.SymNode("iota")}
}

// SelectShapeNodes emits `cond t f -- val` for any shape. The `select` primitive covers scalars and
// tuples of scalars; arrays are selected element by element.
func SelectShapeNodes(s Shape) []ast.Node {
	if !shapeHasArray(s) {
		return sym("select")
	}
	if s.Kind == KindArray {
		body := cat(dip(sym(".")), bubbleDown(2), SelectShapeNodes(*s.Elem))
		return cat(quot(sym(",")), sym("zip", "~"), quot(body), sym("'", "map"))
	}
	// Pair: `[c, (tl,tr), (fl,fr)] -> [c, tl, fl, c, tr, fr]`
	return cat(dip(sym(".")), sym("."), dip(sym("~")),
		dipN(4, sym("^")), dipN(2, bubbleUp(3)),
		dipN(3, SelectShapeNodes(*s.Left)), SelectShapeNodes(*s.Right), sym(","))
}

// AddShapeNodes emits `.lam` nodes summing two cotangents `[da, db] -> [da + db]` of shape `s`.
func AddShapeNodes(s Shape) []ast.Node {
	switch s.Kind {
	case KindFloat:
		return []ast.Node{ast.SymNode("+")}
	case KindInt, KindBool:
		return []ast.Node{ast.SymNode("_")}
	case KindPair:
		addL := AddShapeNodes(*s.Left)
		addR := AddShapeNodes(*s.Right)
		out := []ast.Node{
			ast.QuotNode([]ast.Node{ast.SymNode(".")}), ast.SymNode(`\`),
			ast.SymNode("."),
			ast.QuotNode([]ast.Node{ast.SymNode("~")}), ast.SymNode(`\`),
		}
		out = append(out, addR...)
		out = append(out, ast.QuotNode(addL), ast.SymNode(`\`), ast.SymNode(","))
		return out
	case KindArray:
		return []ast.Node{ast.QuotNode(AddShapeNodes(*s.Elem)), ast.SymNode("zip")}
	}
	return nil
}

func dipN(depth int, inner []ast.Node) []ast.Node {
	if len(inner) == 0 {
		return nil
	}
	cur := inner
	for i := 0; i < depth; i++ {
		cur = []ast.Node{ast.QuotNode(cur), ast.SymNode(`\`)}
	}
	return cur
}

// bubbleDown moves top-of-stack item underneath `k` items: `[x_1 .. x_k top] -> [top x_1 .. x_k]`.
func bubbleDown(k int) []ast.Node {
	if k <= 0 {
		return nil
	}
	if k == 1 {
		return []ast.Node{ast.SymNode("~")}
	}
	out := []ast.Node{ast.SymNode("~")}
	out = append(out, ast.QuotNode(bubbleDown(k-1)), ast.SymNode(`\`))
	return out
}

// bubbleUp moves bottom item above `k` items: `[bot x_1 .. x_k] -> [x_1 .. x_k bot]`.
func bubbleUp(k int) []ast.Node {
	if k <= 0 {
		return nil
	}
	if k == 1 {
		return []ast.Node{ast.SymNode("~")}
	}
	out := []ast.Node{ast.QuotNode(bubbleUp(k - 1)), ast.SymNode(`\`), ast.SymNode("~")}
	return out
}

type adTracer struct {
	stack      []adVal
	fwd        []ast.Node
	bwdSteps   [][]ast.Node // reversed at end
	tapeShapes []Shape
	baseLen    int // initial stack height (set only by traceBranch probes)
	reach      int // deepest number of initial stack items popped so far (valid when baseLen is set)
}

func (t *adTracer) push(v adVal) { t.stack = append(t.stack, v) }
func (t *adTracer) pop(op string) (adVal, error) {
	if len(t.stack) == 0 {
		return adVal{}, fmt.Errorf("grad %s: stack underflow", op)
	}
	v := t.stack[len(t.stack)-1]
	t.stack = t.stack[:len(t.stack)-1]
	if d := t.baseLen - len(t.stack); d > t.reach {
		t.reach = d
	}
	return v, nil
}

func (t *adTracer) emitFwd(ns ...ast.Node) {
	t.fwd = append(t.fwd, ns...)
}

func (t *adTracer) addBwd(ns ...ast.Node) {
	if len(ns) > 0 {
		t.bwdSteps = append(t.bwdSteps, ns)
	}
}

// pushTapeFwd moves the top runtime item `saved` (of `savedShape`) into the scope's bottom tape slot.
// `dataDepth` is the number of primal data items currently on the stack BELOW `saved`.
func (t *adTracer) pushTapeFwd(dataDepth int, savedShape Shape) {
	t.emitFwd(bubbleDown(dataDepth)...)
	if len(t.tapeShapes) > 0 {
		t.emitFwd(dipN(dataDepth, []ast.Node{ast.SymNode(",")})...)
	}
	t.tapeShapes = append(t.tapeShapes, savedShape)
}

// popTapeBwd returns backward nodes that pop the current op's saved item onto TOP of a `cotDepth`-item cotangent stack,
// given `tapeCountAfterPush` (`len(t.tapeShapes)` right after the corresponding `pushTapeFwd`).
func popTapeBwd(cotDepth int, tapeCountAfterPush int) []ast.Node {
	var out []ast.Node
	if tapeCountAfterPush > 1 {
		out = append(out, dipN(cotDepth, []ast.Node{ast.SymNode(".")})...)
	}
	out = append(out, bubbleUp(cotDepth)...)
	return out
}

func (t *adTracer) currentTapeShape() (Shape, bool) {
	if len(t.tapeShapes) == 0 {
		return Shape{}, false
	}
	cur := t.tapeShapes[0]
	for i := 1; i < len(t.tapeShapes); i++ {
		cur = PairShape(cur, t.tapeShapes[i])
	}
	return cur, true
}

func (t *adTracer) buildBwdSeq() []ast.Node {
	var out []ast.Node
	for i := len(t.bwdSteps) - 1; i >= 0; i-- {
		out = append(out, t.bwdSteps[i]...)
	}
	return out
}

// checkIdentityAdditiveReduce checks if a defunctionalized `reduce` step body `[acc, elem(, ctx)] -> [acc']`
// is strictly identity-additive in `acc` (`acc' = acc + delta(elem, ctx)` or `cond(elem, ctx) ? acc + delta : acc`).
func checkIdentityAdditiveReduce(accShape, elemShape Shape, ctxShape *Shape, body []ast.Node) bool {
	var makeAccTag func(s Shape, tag int) adVal
	makeAccTag = func(s Shape, tag int) adVal {
		if s.Kind == KindPair {
			l := makeAccTag(*s.Left, tag)
			r := makeAccTag(*s.Right, tag)
			return adVal{Shape: s, Left: &l, Right: &r, AccTag: tag}
		}
		return adVal{Shape: s, AccTag: tag}
	}
	var hasAnyAcc func(v adVal) bool
	hasAnyAcc = func(v adVal) bool {
		if v.AccTag != 0 {
			return true
		}
		if v.Shape.Kind == KindPair {
			return hasAnyAcc(*v.Left) || hasAnyAcc(*v.Right)
		}
		return false
	}
	var allUnitAcc func(v adVal) bool
	allUnitAcc = func(v adVal) bool {
		if v.Shape.Kind == KindPair {
			return allUnitAcc(*v.Left) && allUnitAcc(*v.Right)
		}
		if v.Shape.Kind == KindFloat {
			return v.AccTag == 1
		}
		return v.AccTag == 0 || v.AccTag == 1
	}

	stack := []adVal{makeAccTag(accShape, 1), makeADVal(elemShape, false)}
	if ctxShape != nil {
		stack = append(stack, makeADVal(*ctxShape, false))
	}

	var evalChk func(st *[]adVal, ns []ast.Node) bool
	pop := func(st *[]adVal) (adVal, bool) {
		if len(*st) == 0 {
			return adVal{}, false
		}
		v := (*st)[len(*st)-1]
		*st = (*st)[:len(*st)-1]
		return v, true
	}
	push := func(st *[]adVal, v adVal) { *st = append(*st, v) }

	evalChk = func(st *[]adVal, ns []ast.Node) bool {
		for i := 0; i < len(ns); i++ {
			n := ns[i]
			if n.IsQuot {
				// Look ahead for `dip`, `map`, `zip`, `reduce`, `curry`
				if i+1 >= len(ns) || ns[i+1].IsQuot || ns[i+1].Atom != ast.AtomSym {
					return false
				}
				op := ns[i+1].Sym
				if op == `\` {
					x, ok := pop(st)
					if !ok {
						return false
					}
					if !evalChk(st, n.Items) {
						return false
					}
					push(st, x)
					i++
					continue
				}
				if op == "map" || op == "zip" || op == "reduce" {
					// Inner SOACs must NOT touch `acc`!
					if op == "map" {
						arr, ok := pop(st)
						if !ok || hasAnyAcc(arr) {
							return false
						}
						sub := []adVal{makeADVal(*arr.Shape.Elem, false)}
						if !evalChk(&sub, n.Items) || len(sub) != 1 {
							return false
						}
						push(st, makeADVal(ArrayShape(arr.Shape.ArrayLen, sub[0].Shape), false))
						i++
						continue
					}
					if op == "zip" {
						b, ok1 := pop(st)
						a, ok2 := pop(st)
						if !ok1 || !ok2 || hasAnyAcc(a) || hasAnyAcc(b) {
							return false
						}
						sub := []adVal{makeADVal(*a.Shape.Elem, false), makeADVal(*b.Shape.Elem, false)}
						if !evalChk(&sub, n.Items) || len(sub) != 1 {
							return false
						}
						push(st, makeADVal(ArrayShape(a.Shape.ArrayLen, sub[0].Shape), false))
						i++
						continue
					}
					if op == "reduce" {
						initV, ok1 := pop(st)
						arr, ok2 := pop(st)
						if !ok1 || !ok2 || hasAnyAcc(initV) || hasAnyAcc(arr) {
							return false
						}
						push(st, makeADVal(initV.Shape, false))
						i++
						continue
					}
				}
				if op == "'" && i+2 < len(ns) && ns[i+2].Atom == ast.AtomSym {
					soac := ns[i+2].Sym
					ctx, ok1 := pop(st)
					if !ok1 || hasAnyAcc(ctx) {
						return false
					}
					if soac == "map" {
						arr, ok2 := pop(st)
						if !ok2 || hasAnyAcc(arr) {
							return false
						}
						sub := []adVal{makeADVal(*arr.Shape.Elem, false), makeADVal(ctx.Shape, false)}
						if !evalChk(&sub, n.Items) || len(sub) != 1 {
							return false
						}
						push(st, makeADVal(ArrayShape(arr.Shape.ArrayLen, sub[0].Shape), false))
						i += 2
						continue
					}
					if soac == "reduce" {
						initV, ok2 := pop(st)
						arr, ok3 := pop(st)
						if !ok2 || !ok3 || hasAnyAcc(initV) || hasAnyAcc(arr) {
							return false
						}
						push(st, makeADVal(initV.Shape, false))
						i += 2
						continue
					}
				}
				return false
			}
			switch n.Atom {
			case ast.AtomInt:
				push(st, adVal{Shape: ScalarShape(KindInt)})
			case ast.AtomFloat:
				push(st, adVal{Shape: ScalarShape(KindFloat)})
			case ast.AtomBool:
				push(st, adVal{Shape: ScalarShape(KindBool)})
			case ast.AtomSym:
				switch n.Sym {
				case "^":
					v, ok := pop(st)
					if !ok {
						return false
					}
					push(st, v)
					push(st, v)
				case "_":
					_, ok := pop(st)
					if !ok {
						return false
					}
				case "~":
					b, ok1 := pop(st)
					a, ok2 := pop(st)
					if !ok1 || !ok2 {
						return false
					}
					push(st, b)
					push(st, a)
				case ",":
					b, ok1 := pop(st)
					a, ok2 := pop(st)
					if !ok1 || !ok2 {
						return false
					}
					la, rb := a, b
					push(st, adVal{Shape: PairShape(a.Shape, b.Shape), Left: &la, Right: &rb})
				case ".":
					p, ok := pop(st)
					if !ok || p.Shape.Kind != KindPair {
						return false
					}
					push(st, *p.Left)
					push(st, *p.Right)
				case "+":
					b, ok1 := pop(st)
					a, ok2 := pop(st)
					if !ok1 || !ok2 {
						return false
					}
					// If one side is unit acc (1) and the other has 0 acc, result is unit acc (1)!
					// Adding acc + acc (2) is NOT unit acc!
					if a.AccTag == 1 && b.AccTag == 0 {
						push(st, adVal{Shape: ScalarShape(KindFloat), AccTag: 1})
					} else if a.AccTag == 0 && b.AccTag == 1 {
						push(st, adVal{Shape: ScalarShape(KindFloat), AccTag: 1})
					} else if a.AccTag == 0 && b.AccTag == 0 {
						outK := KindFloat
						if a.Shape.Kind == KindInt && b.Shape.Kind == KindInt {
							outK = KindInt
						}
						push(st, adVal{Shape: ScalarShape(outK), AccTag: 0})
					} else {
						return false
					}
				case "-":
					b, ok1 := pop(st)
					a, ok2 := pop(st)
					if !ok1 || !ok2 || hasAnyAcc(b) {
						return false
					}
					if a.AccTag == 1 {
						push(st, adVal{Shape: ScalarShape(KindFloat), AccTag: 1})
					} else if a.AccTag == 0 {
						outK := KindFloat
						if a.Shape.Kind == KindInt && b.Shape.Kind == KindInt {
							outK = KindInt
						}
						push(st, adVal{Shape: ScalarShape(outK)})
					} else {
						return false
					}
				case "*", "/", "%", "=", "<", ">", "and", "or":
					b, ok1 := pop(st)
					a, ok2 := pop(st)
					if !ok1 || !ok2 || hasAnyAcc(a) || hasAnyAcc(b) {
						return false
					}
					outK := KindFloat
					if n.Sym == "=" || n.Sym == "<" || n.Sym == ">" || n.Sym == "and" || n.Sym == "or" {
						outK = KindBool
					} else if n.Sym == "%" || (a.Shape.Kind == KindInt && b.Shape.Kind == KindInt) {
						outK = KindInt
					}
					push(st, adVal{Shape: ScalarShape(outK)})
				case "sin", "cos", "exp", "sqrt", "not":
					x, ok := pop(st)
					if !ok || hasAnyAcc(x) {
						return false
					}
					outK := KindFloat
					if n.Sym == "not" {
						outK = KindBool
					}
					push(st, adVal{Shape: ScalarShape(outK)})
				case "select":
					fV, ok1 := pop(st)
					tV, ok2 := pop(st)
					cV, ok3 := pop(st)
					if !ok1 || !ok2 || !ok3 || hasAnyAcc(cV) {
						return false
					}
					// Valid if BOTH arms have identical unit AccTag structure (e.g. `cond ? (acc + delta) : acc`),
					// OR neither arm touches `acc`!
					var mergeSelect func(tv, fv adVal) (adVal, bool)
					mergeSelect = func(tv, fv adVal) (adVal, bool) {
						if tv.Shape.Kind == KindPair && fv.Shape.Kind == KindPair {
							l, okL := mergeSelect(*tv.Left, *fv.Left)
							r, okR := mergeSelect(*tv.Right, *fv.Right)
							if !okL || !okR {
								return adVal{}, false
							}
							return adVal{Shape: tv.Shape, Left: &l, Right: &r}, true
						}
						if tv.AccTag != fv.AccTag {
							return adVal{}, false
						}
						return adVal{Shape: tv.Shape, AccTag: tv.AccTag}, true
					}
					mv, okM := mergeSelect(tV, fV)
					if !okM {
						return false
					}
					push(st, mv)
				default:
					return false
				}
			}
		}
		return true
	}

	if !evalChk(&stack, body) || len(stack) != 1 {
		return false
	}
	return allUnitAcc(stack[0])
}

func traceFirstOrderAD(seq []ast.Node, initStack []adVal) (*adTracer, error) {
	tr := &adTracer{
		stack: append([]adVal(nil), initStack...),
	}
	if err := tr.evalSeq(seq); err != nil {
		return nil, err
	}
	return tr, nil
}

func (t *adTracer) evalSeq(nodes []ast.Node) error {
	for i := 0; i < len(nodes); i++ {
		n := nodes[i]
		if n.IsQuot {
			if i+2 < len(nodes) && nodes[i+1].IsQuot && !nodes[i+2].IsQuot &&
				nodes[i+2].Atom == ast.AtomSym && nodes[i+2].Sym == "branch" {
				if err := t.traceBranch(n.Items, nodes[i+1].Items); err != nil {
					return err
				}
				i += 2
				continue
			}
			if i+1 >= len(nodes) || nodes[i+1].IsQuot || nodes[i+1].Atom != ast.AtomSym {
				return fmt.Errorf("grad: unexpected standalone quotation")
			}
			op := nodes[i+1].Sym
			if op == `\` {
				x, err := t.pop("dip")
				if err != nil {
					return err
				}
				// Run inner sequence on t.stack below x, sharing the exact same bottom-of-stack tape!
				savedFwd := t.fwd
				savedBwd := t.bwdSteps
				t.fwd = nil
				t.bwdSteps = nil
				if err := t.evalSeq(n.Items); err != nil {
					return err
				}
				innerFwd := t.fwd
				innerBwd := t.buildBwdSeq()
				t.fwd = savedFwd
				t.bwdSteps = savedBwd
				t.push(x)
				if len(innerFwd) > 0 {
					t.emitFwd(ast.QuotNode(innerFwd), ast.SymNode(`\`))
				}
				if len(innerBwd) > 0 {
					t.addBwd(ast.QuotNode(innerBwd), ast.SymNode(`\`))
				}
				i++
				continue
			}

			if op == "map" {
				if err := t.traceMap(n.Items, false); err != nil {
					return err
				}
				i++
				continue
			}
			if op == "zip" {
				// Convert uncurried `arrA arrB [Q] zip` into `arrA arrB [pair] zip [unpair Q] map`
				if err := t.traceZip(n.Items); err != nil {
					return err
				}
				i++
				continue
			}
			if op == "reduce" {
				if err := t.traceReduce(n.Items, false); err != nil {
					return err
				}
				i++
				continue
			}
			if op == "scan" {
				if err := t.traceScan(n.Items, false); err != nil {
					return err
				}
				i++
				continue
			}
			if op == "'" && i+2 < len(nodes) && nodes[i+2].Atom == ast.AtomSym {
				soac := nodes[i+2].Sym
				if soac == "map" {
					if err := t.traceMap(n.Items, true); err != nil {
						return err
					}
					i += 2
					continue
				}
				if soac == "reduce" {
					if err := t.traceReduce(n.Items, true); err != nil {
						return err
					}
					i += 2
					continue
				}
				if soac == "scan" {
					if err := t.traceScan(n.Items, true); err != nil {
						return err
					}
					i += 2
					continue
				}
			}
			return fmt.Errorf("grad: unsupported quotation combinator %q", op)
		}

		switch n.Atom {
		case ast.AtomInt:
			lit := n.Clone()
			t.emitFwd(lit)
			t.push(adVal{Shape: ScalarShape(KindInt), ConstLit: &lit})
			t.addBwd(ast.SymNode("_"))
		case ast.AtomFloat:
			lit := n.Clone()
			t.emitFwd(lit)
			t.push(adVal{Shape: ScalarShape(KindFloat), ConstLit: &lit})
			t.addBwd(ast.SymNode("_"))
		case ast.AtomBool:
			lit := n.Clone()
			t.emitFwd(lit)
			t.push(adVal{Shape: ScalarShape(KindBool), ConstLit: &lit})
			t.addBwd(ast.SymNode("_"))
		case ast.AtomSym:
			if err := t.tracePrim(n.Sym); err != nil {
				return err
			}
		default:
			return fmt.Errorf("grad: unsupported atom")
		}
	}
	return nil
}

func (t *adTracer) tracePrim(name string) error {
	switch name {
	case "^":
		v, err := t.pop(name)
		if err != nil {
			return err
		}
		v1 := v
		v2 := v
		v2.ConstLit = v.ConstLit
		t.emitFwd(ast.SymNode("^"))
		t.push(v1)
		t.push(v2)
		t.addBwd(AddShapeNodes(v.Shape)...)
		return nil

	case "_":
		v, err := t.pop(name)
		if err != nil {
			return err
		}
		if shapeHasArray(v.Shape) {
			// Save view pointer on tape (zero-cost in compiler) so backward can synthesize `zero(v.Shape)`!
			t.pushTapeFwd(len(t.stack), v.Shape)
			tc := len(t.tapeShapes)
			bwd := popTapeBwd(len(t.stack), tc)
			bwd = append(bwd, zeroFromTemplateNodes(v.Shape)...)
			t.addBwd(bwd...)
			return nil
		}
		t.emitFwd(ast.SymNode("_"))
		zn, err := ZeroShapeNodes(v.Shape)
		if err != nil {
			return err
		}
		t.addBwd(zn...)
		return nil

	case "~":
		b, err := t.pop(name)
		if err != nil {
			return err
		}
		a, err := t.pop(name)
		if err != nil {
			return err
		}
		t.emitFwd(ast.SymNode("~"))
		t.push(b)
		t.push(a)
		t.addBwd(ast.SymNode("~"))
		return nil

	case ",":
		b, err := t.pop(name)
		if err != nil {
			return err
		}
		a, err := t.pop(name)
		if err != nil {
			return err
		}
		t.emitFwd(ast.SymNode(","))
		t.push(pairADVal(a, b))
		t.addBwd(ast.SymNode("."))
		return nil

	case ".":
		p, err := t.pop(name)
		if err != nil {
			return err
		}
		if p.Shape.Kind != KindPair {
			return fmt.Errorf("grad %s: expected pair", name)
		}
		t.emitFwd(ast.SymNode("."))
		t.push(*p.Left)
		t.push(*p.Right)
		t.addBwd(ast.SymNode(","))
		return nil

	case "+":
		b, err := t.pop("+")
		if err != nil {
			return err
		}
		a, err := t.pop("+")
		if err != nil {
			return err
		}
		t.emitFwd(ast.SymNode("+"))
		outK := KindFloat
		if a.Shape.Kind == KindInt && b.Shape.Kind == KindInt {
			outK = KindInt
		}
		t.push(adVal{Shape: ScalarShape(outK), Active: a.AnyActive() || b.AnyActive()})
		// An i32 operand of a float sum gets an i32 zero cotangent, never the f32 one.
		switch {
		case outK == KindFloat && a.Shape.Kind == KindInt:
			t.addBwd(ast.IntNode(0), ast.SymNode("~"))
		case outK == KindFloat && b.Shape.Kind == KindInt:
			t.addBwd(ast.IntNode(0))
		default:
			t.addBwd(ast.SymNode("^"))
		}
		return nil

	case "-":
		b, err := t.pop("-")
		if err != nil {
			return err
		}
		a, err := t.pop("-")
		if err != nil {
			return err
		}
		t.emitFwd(ast.SymNode("-"))
		outK := KindFloat
		if a.Shape.Kind == KindInt && b.Shape.Kind == KindInt {
			outK = KindInt
		}
		t.push(adVal{Shape: ScalarShape(outK), Active: a.AnyActive() || b.AnyActive()})
		switch {
		case outK == KindInt:
			t.addBwd(ast.SymNode("_"), ast.IntNode(0), ast.IntNode(0))
		case a.Shape.Kind == KindInt:
			t.addBwd(ast.FloatNode(-1.0), ast.SymNode("*"), ast.IntNode(0), ast.SymNode("~"))
		case b.Shape.Kind == KindInt:
			t.addBwd(ast.IntNode(0))
		default:
			t.addBwd(ast.SymNode("^"), ast.FloatNode(-1.0), ast.SymNode("*"))
		}
		return nil

	case "*":
		b, err := t.pop("*")
		if err != nil {
			return err
		}
		a, err := t.pop("*")
		if err != nil {
			return err
		}
		outK := KindFloat
		if a.Shape.Kind == KindInt && b.Shape.Kind == KindInt {
			outK = KindInt
		}
		aAct, bAct := a.AnyActive(), b.AnyActive()
		if !aAct && !bAct {
			t.emitFwd(ast.SymNode("*"))
			t.push(adVal{Shape: ScalarShape(outK), Active: false})
			zA, _ := ZeroShapeNodes(a.Shape)
			zB, _ := ZeroShapeNodes(b.Shape)
			bwd := append([]ast.Node{ast.SymNode("_")}, zA...)
			bwd = append(bwd, zB...)
			t.addBwd(bwd...)
			return nil
		}
		if aAct && !bAct && b.ConstLit != nil {
			t.emitFwd(ast.SymNode("*"))
			t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
			zB, _ := ZeroShapeNodes(b.Shape)
			bwd := []ast.Node{b.ConstLit.Clone(), ast.SymNode("*")}
			bwd = append(bwd, zB...)
			t.addBwd(bwd...)
			return nil
		}
		if !aAct && bAct && a.ConstLit != nil {
			t.emitFwd(ast.SymNode("*"))
			t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
			zA, _ := ZeroShapeNodes(a.Shape)
			bwd := append([]ast.Node{}, zA...)
			bwd = append(bwd, ast.SymNode("~"), a.ConstLit.Clone(), ast.SymNode("*"))
			t.addBwd(bwd...)
			return nil
		}
		if aAct && !bAct {
			// Stack has [..., a, b]: dup b, multiply a*b -> [..., a*b, b], push b to tape!
			t.emitFwd(ast.SymNode("^"), ast.QuotNode([]ast.Node{ast.SymNode("*")}), ast.SymNode(`\`))
			t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
			t.pushTapeFwd(len(t.stack), b.Shape)
			tc := len(t.tapeShapes)
			zB, _ := ZeroShapeNodes(b.Shape)
			bwd := popTapeBwd(len(t.stack), tc)
			bwd = append(bwd, ast.SymNode("*"))
			bwd = append(bwd, zB...)
			t.addBwd(bwd...)
			return nil
		}
		if !aAct && bAct {
			// Stack has [..., a, b]: `[dup] dip * swap` -> [..., a*b, a], push a to tape!
			t.emitFwd(
				ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`),
				ast.SymNode("*"), ast.SymNode("~"),
			)
			t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
			t.pushTapeFwd(len(t.stack), a.Shape)
			tc := len(t.tapeShapes)
			zA, _ := ZeroShapeNodes(a.Shape)
			bwd := popTapeBwd(len(t.stack), tc)
			bwd = append(bwd, ast.SymNode("*"))
			bwd = append(bwd, zA...)
			bwd = append(bwd, ast.SymNode("~"))
			t.addBwd(bwd...)
			return nil
		}
		// Both a and b active: `[a, b] -> pair dup unpair * swap -> [a*b, (a, b)]`, push (a, b) to tape!
		t.emitFwd(
			ast.SymNode(","), ast.SymNode("^"),
			ast.SymNode("."), ast.SymNode("*"), ast.SymNode("~"),
		)
		t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
		savedSh := PairShape(a.Shape, b.Shape)
		t.pushTapeFwd(len(t.stack), savedSh)
		tc := len(t.tapeShapes)
		bwd := popTapeBwd(len(t.stack), tc)
		// Top of bwd stack is `[..., dc, (a, b)]` -> `[..., dc*b, a*dc]`
		bwd = append(bwd,
			ast.SymNode("."),
			ast.QuotNode([]ast.Node{
				ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`),
				ast.SymNode("~"), ast.SymNode("*"),
			}), ast.SymNode(`\`),
			ast.SymNode("~"),
			ast.QuotNode([]ast.Node{ast.SymNode("*")}), ast.SymNode(`\`),
		)
		t.addBwd(bwd...)
		return nil

	case "/":
		b, err := t.pop("/")
		if err != nil {
			return err
		}
		a, err := t.pop("/")
		if err != nil {
			return err
		}
		outK := KindFloat
		if a.Shape.Kind == KindInt && b.Shape.Kind == KindInt {
			outK = KindInt
		}
		aAct, bAct := a.AnyActive(), b.AnyActive()
		if !aAct && !bAct {
			t.emitFwd(ast.SymNode("/"))
			t.push(adVal{Shape: ScalarShape(outK), Active: false})
			zA, _ := ZeroShapeNodes(a.Shape)
			zB, _ := ZeroShapeNodes(b.Shape)
			bwd := append([]ast.Node{ast.SymNode("_")}, zA...)
			bwd = append(bwd, zB...)
			t.addBwd(bwd...)
			return nil
		}
		if aAct && !bAct && b.ConstLit != nil {
			t.emitFwd(ast.SymNode("/"))
			t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
			zB, _ := ZeroShapeNodes(b.Shape)
			bwd := []ast.Node{b.ConstLit.Clone(), ast.SymNode("/")}
			bwd = append(bwd, zB...)
			t.addBwd(bwd...)
			return nil
		}
		if aAct && !bAct {
			// `[a, b] -> dup [ / ] dip -> [a/b, b]`, push b to tape!
			t.emitFwd(ast.SymNode("^"), ast.QuotNode([]ast.Node{ast.SymNode("/")}), ast.SymNode(`\`))
			t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
			t.pushTapeFwd(len(t.stack), b.Shape)
			tc := len(t.tapeShapes)
			zB, _ := ZeroShapeNodes(b.Shape)
			bwd := popTapeBwd(len(t.stack), tc)
			bwd = append(bwd, ast.SymNode("/"))
			bwd = append(bwd, zB...)
			t.addBwd(bwd...)
			return nil
		}
		// `b` is active: `[a, b] -> dup [/] dip [dup] dip swap pair -> [c, (b, c)]`, push `(b, c)` to tape!
		t.emitFwd(
			ast.SymNode("^"),
			ast.QuotNode([]ast.Node{ast.SymNode("/")}), ast.SymNode(`\`),
			ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`),
			ast.SymNode("~"), ast.SymNode(","),
		)
		t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
		savedSh := PairShape(b.Shape, ScalarShape(KindFloat))
		t.pushTapeFwd(len(t.stack), savedSh)
		tc := len(t.tapeShapes)
		bwd := popTapeBwd(len(t.stack), tc)
		// Top of bwd stack is `[..., dc, (b, c)]` -> `[..., dc/b, -(dc/b)*c]`
		bwd = append(bwd,
			ast.SymNode("."),
			ast.QuotNode([]ast.Node{ast.SymNode("/"), ast.SymNode("^")}), ast.SymNode(`\`),
			ast.SymNode("*"), ast.FloatNode(-1.0), ast.SymNode("*"),
		)
		if a.Shape.Kind == KindInt {
			// An i32 numerator gets an i32 zero cotangent.
			bwd = append(bwd, ast.SymNode("~"), ast.SymNode("_"), ast.IntNode(0), ast.SymNode("~"))
		}
		t.addBwd(bwd...)
		return nil

	case "sin":
		x, err := t.pop("sin")
		if err != nil {
			return err
		}
		if !x.AnyActive() {
			t.emitFwd(ast.SymNode("sin"))
			t.push(adVal{Shape: ScalarShape(KindFloat), Active: false})
			zX, _ := ZeroShapeNodes(x.Shape)
			t.addBwd(append([]ast.Node{ast.SymNode("_")}, zX...)...)
			return nil
		}
		// `[x] -> dup sin swap cos -> [sin(x), cos(x)]`, push `cos(x)` to tape!
		t.emitFwd(ast.SymNode("^"), ast.SymNode("sin"), ast.SymNode("~"), ast.SymNode("cos"))
		t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
		t.pushTapeFwd(len(t.stack), ScalarShape(KindFloat))
		tc := len(t.tapeShapes)
		bwd := popTapeBwd(len(t.stack), tc)
		bwd = append(bwd, ast.SymNode("*"))
		t.addBwd(bwd...)
		return nil

	case "cos":
		x, err := t.pop("cos")
		if err != nil {
			return err
		}
		if !x.AnyActive() {
			t.emitFwd(ast.SymNode("cos"))
			t.push(adVal{Shape: ScalarShape(KindFloat), Active: false})
			zX, _ := ZeroShapeNodes(x.Shape)
			t.addBwd(append([]ast.Node{ast.SymNode("_")}, zX...)...)
			return nil
		}
		// `[x] -> dup cos swap sin -1.0 * -> [cos(x), -sin(x)]`, push `-sin(x)` to tape!
		t.emitFwd(
			ast.SymNode("^"), ast.SymNode("cos"),
			ast.SymNode("~"), ast.SymNode("sin"), ast.FloatNode(-1.0), ast.SymNode("*"),
		)
		t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
		t.pushTapeFwd(len(t.stack), ScalarShape(KindFloat))
		tc := len(t.tapeShapes)
		bwd := popTapeBwd(len(t.stack), tc)
		bwd = append(bwd, ast.SymNode("*"))
		t.addBwd(bwd...)
		return nil

	case "exp":
		x, err := t.pop("exp")
		if err != nil {
			return err
		}
		if !x.AnyActive() {
			t.emitFwd(ast.SymNode("exp"))
			t.push(adVal{Shape: ScalarShape(KindFloat), Active: false})
			zX, _ := ZeroShapeNodes(x.Shape)
			t.addBwd(append([]ast.Node{ast.SymNode("_")}, zX...)...)
			return nil
		}
		t.emitFwd(ast.SymNode("exp"), ast.SymNode("^"))
		t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
		t.pushTapeFwd(len(t.stack), ScalarShape(KindFloat))
		tc := len(t.tapeShapes)
		bwd := popTapeBwd(len(t.stack), tc)
		bwd = append(bwd, ast.SymNode("*"))
		t.addBwd(bwd...)
		return nil

	case "sqrt":
		x, err := t.pop("sqrt")
		if err != nil {
			return err
		}
		if !x.AnyActive() {
			t.emitFwd(ast.SymNode("sqrt"))
			t.push(adVal{Shape: ScalarShape(KindFloat), Active: false})
			zX, _ := ZeroShapeNodes(x.Shape)
			t.addBwd(append([]ast.Node{ast.SymNode("_")}, zX...)...)
			return nil
		}
		// `[x] -> sqrt dup 2.0 * -> [y, 2*y]`, push `2*y` to tape!
		t.emitFwd(ast.SymNode("sqrt"), ast.SymNode("^"), ast.FloatNode(2.0), ast.SymNode("*"))
		t.push(adVal{Shape: ScalarShape(KindFloat), Active: true})
		t.pushTapeFwd(len(t.stack), ScalarShape(KindFloat))
		tc := len(t.tapeShapes)
		bwd := popTapeBwd(len(t.stack), tc)
		// `[dy, two_y] -> (two_y > 1e-18) ? (dy / two_y) : 0.0`
		bwd = append(bwd,
			ast.SymNode("^"), ast.FloatNode(1e-18), ast.SymNode(">"), ast.SymNode("^"),
			ast.QuotNode([]ast.Node{ast.SymNode("~"), ast.FloatNode(1.0), ast.SymNode("select"), ast.SymNode("/")}), ast.SymNode(`\`),
			ast.SymNode("~"), ast.FloatNode(0.0), ast.SymNode("select"),
		)
		t.addBwd(bwd...)
		return nil

	case "=", "<", ">", "and", "or", "%":
		b, err := t.pop(name)
		if err != nil {
			return err
		}
		a, err := t.pop(name)
		if err != nil {
			return err
		}
		t.emitFwd(ast.SymNode(name))
		outK := KindBool
		if name == "%" {
			outK = KindInt
		}
		t.push(adVal{Shape: ScalarShape(outK), Active: false})
		zA, err1 := ZeroShapeNodes(a.Shape)
		zB, err2 := ZeroShapeNodes(b.Shape)
		if err1 != nil || err2 != nil {
			return fmt.Errorf("grad %s: unexpected array operand", name)
		}
		bwd := append([]ast.Node{ast.SymNode("_")}, zA...)
		bwd = append(bwd, zB...)
		t.addBwd(bwd...)
		return nil

	case "not":
		x, err := t.pop("not")
		if err != nil {
			return err
		}
		t.emitFwd(ast.SymNode("not"))
		t.push(adVal{Shape: ScalarShape(KindBool), Active: false})
		zX, _ := ZeroShapeNodes(x.Shape)
		t.addBwd(append([]ast.Node{ast.SymNode("_")}, zX...)...)
		return nil

	case "select":
		fV, err := t.pop("select")
		if err != nil {
			return err
		}
		tV, err := t.pop("select")
		if err != nil {
			return err
		}
		_, err = t.pop("select")
		if err != nil {
			return err
		}
		outSh := tV.Shape
		if (tV.Shape.Kind == KindFloat || tV.Shape.Kind == KindInt) &&
			(fV.Shape.Kind == KindFloat || fV.Shape.Kind == KindInt) &&
			tV.Shape.Kind != fV.Shape.Kind {
			outSh = ScalarShape(KindFloat)
		}
		if !tV.AnyActive() && !fV.AnyActive() {
			t.emitFwd(ast.SymNode("select"))
			t.push(makeADVal(outSh, false))
			zT, _ := ZeroShapeNodes(tV.Shape)
			zF, _ := ZeroShapeNodes(fV.Shape)
			bwd := append([]ast.Node{ast.SymNode("_"), ast.BoolNode(false)}, zT...)
			bwd = append(bwd, zF...)
			t.addBwd(bwd...)
			return nil
		}
		// `[cond, t, f] -> [ [dup] dip ] dip select swap -> [val, cond]`, push `cond` to tape!
		t.emitFwd(
			ast.QuotNode([]ast.Node{ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`)}), ast.SymNode(`\`),
			ast.SymNode("select"), ast.SymNode("~"),
		)
		t.push(makeADVal(outSh, true))
		t.pushTapeFwd(len(t.stack), ScalarShape(KindBool))
		tc := len(t.tapeShapes)
		zOut, err := ZeroShapeNodes(outSh)
		if err != nil {
			return err
		}
		bwd := popTapeBwd(len(t.stack), tc)
		// `[dval, cond] -> swap -> [cond, dval] -> [false, dt, df]`
		bwd = append(bwd,
			ast.SymNode("~"),
			ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`),
			ast.SymNode("^"),
			ast.QuotNode(append(ast.CloneNodes(zOut), ast.SymNode("select"))), ast.SymNode(`\`),
			ast.QuotNode([]ast.Node{ast.SymNode("~")}), ast.SymNode(`\`),
			ast.QuotNode(ast.CloneNodes(zOut)), ast.SymNode(`\`),
			ast.SymNode("select"),
			ast.QuotNode([]ast.Node{ast.QuotNode([]ast.Node{ast.BoolNode(false)}), ast.SymNode(`\`)}), ast.SymNode(`\`),
		)
		// A mixed f32/i32 select yields f32; the i32 arm still gets an i32 zero cotangent.
		if outSh.Kind == KindFloat && tV.Shape.Kind == KindInt {
			bwd = append(bwd, ast.QuotNode([]ast.Node{ast.SymNode("_"), ast.IntNode(0)}), ast.SymNode(`\`))
		}
		if outSh.Kind == KindFloat && fV.Shape.Kind == KindInt {
			bwd = append(bwd, ast.SymNode("_"), ast.IntNode(0))
		}
		t.addBwd(bwd...)
		return nil

	case "rotate":
		kV, err := t.pop("rotate")
		if err != nil {
			return err
		}
		arrV, err := t.pop("rotate")
		if err != nil {
			return err
		}
		_ = kV
		if !arrV.AnyActive() {
			t.emitFwd(ast.SymNode("rotate"))
			t.push(makeADVal(arrV.Shape, false))
			bwd := append(zeroFromTemplateNodes(arrV.Shape), ast.IntNode(0))
			t.addBwd(bwd...)
			return nil
		}
		// `[arr, k] -> dup [ rotate ] dip -> [arr', k]`, push `k` to tape; bwd runs `0 swap - rotate 0`!
		t.emitFwd(
			ast.SymNode("^"),
			ast.QuotNode([]ast.Node{ast.SymNode("rotate")}), ast.SymNode(`\`),
		)
		t.push(arrV)
		t.pushTapeFwd(len(t.stack), ScalarShape(KindInt))
		tc := len(t.tapeShapes)
		bwd := popTapeBwd(len(t.stack), tc)
		bwd = append(bwd, ast.IntNode(0), ast.SymNode("~"), ast.SymNode("-"), ast.SymNode("rotate"), ast.IntNode(0))
		t.addBwd(bwd...)
		return nil

	case "shift3d":
		dV, err := t.pop("shift3d")
		if err != nil {
			return err
		}
		dimV, err := t.pop("shift3d")
		if err != nil {
			return err
		}
		arrV, err := t.pop("shift3d")
		if err != nil {
			return err
		}
		zI3, _ := ZeroShapeNodes(dimV.Shape)
		if !arrV.AnyActive() {
			t.emitFwd(ast.SymNode("shift3d"))
			t.push(makeADVal(arrV.Shape, false))
			bwd := append(zeroFromTemplateNodes(arrV.Shape), zI3...)
			bwd = append(bwd, zI3...)
			t.addBwd(bwd...)
			return nil
		}
		// `[arr, dims, delta] -> pair dup [ unpair shift3d ] dip -> [arr', (dims, delta)]`
		// Adjoint: `(shift3d(dims, (dx,dy,dz)))† = shift3d(dims, (-dx,-dy,-dz))`!
		tapePairSh := PairShape(dimV.Shape, dV.Shape)
		t.emitFwd(
			ast.SymNode(","), ast.SymNode("^"),
			ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("shift3d")}), ast.SymNode(`\`),
		)
		t.push(arrV)
		t.pushTapeFwd(len(t.stack), tapePairSh)
		tc := len(t.tapeShapes)
		bwd := popTapeBwd(len(t.stack), tc)
		negI3 := []ast.Node{
			ast.SymNode("."),
			ast.QuotNode([]ast.Node{ast.IntNode(0), ast.SymNode("~"), ast.SymNode("-")}), ast.SymNode(`\`),
			ast.SymNode("."),
			ast.QuotNode([]ast.Node{ast.IntNode(0), ast.SymNode("~"), ast.SymNode("-")}), ast.SymNode(`\`),
			ast.IntNode(0), ast.SymNode("~"), ast.SymNode("-"),
			ast.SymNode(","), ast.SymNode(","),
		}
		bwd = append(bwd, ast.SymNode("."))
		bwd = append(bwd, negI3...)
		bwd = append(bwd, ast.SymNode("shift3d"))
		bwd = append(bwd, zI3...)
		bwd = append(bwd, zI3...)
		t.addBwd(bwd...)
		return nil

	case "length":
		arrV, err := t.pop("length")
		if err != nil {
			return err
		}
		if arrV.Shape.Kind != KindArray {
			return fmt.Errorf("grad length: expected array, got %s", arrV.Shape.String())
		}
		// Save array view on tape so backward can synthesize a matching-shape zero cotangent array,
		// then push static integer array length.
		t.pushTapeFwd(len(t.stack), arrV.Shape)
		tc := len(t.tapeShapes)
		t.emitFwd(ast.IntNode(int64(arrV.Shape.ArrayLen)))
		t.push(adVal{Shape: ScalarShape(KindInt), Active: false})
		bwd := []ast.Node{ast.SymNode("_")}
		bwd = append(bwd, popTapeBwd(len(t.stack)-1, tc)...)
		bwd = append(bwd, zeroFromTemplateNodes(arrV.Shape)...)
		t.addBwd(bwd...)
		return nil

	case "iota":
		nV, err := t.pop("iota")
		if err != nil {
			return err
		}
		if nV.ConstLit == nil || nV.ConstLit.Atom != ast.AtomInt || nV.ConstLit.Int < 1 {
			return fmt.Errorf("grad iota: length must be a positive integer literal")
		}
		t.emitFwd(ast.SymNode("iota"))
		t.push(makeADVal(ArrayShape(int(nV.ConstLit.Int), ScalarShape(KindInt)), false))
		// Indices carry no gradient: drop the incoming cotangent and hand the length literal a zero.
		t.addBwd(ast.SymNode("_"), ast.IntNode(0))
		return nil

	case "at":
		idxV, err := t.pop("at")
		if err != nil {
			return err
		}
		arrV, err := t.pop("at")
		if err != nil {
			return err
		}
		if arrV.Shape.Kind != KindArray || idxV.Shape.Kind != KindInt {
			return fmt.Errorf("grad at: expected (array i32), got %s and %s", arrV.Shape.String(), idxV.Shape.String())
		}
		zElem, err := ZeroShapeNodes(*arrV.Shape.Elem)
		if err != nil {
			return err
		}
		// Only the index is needed backward: a literal index is re-emitted, a computed one goes on the tape.
		var bwd []ast.Node
		if idxV.ConstLit != nil {
			t.emitFwd(ast.SymNode("at"))
			t.push(*arrV.Elem)
			bwd = []ast.Node{idxV.ConstLit.Clone()}
		} else {
			// `[arr, idx] -> ^ [ at ] \ -> [elem, idx]`, push `idx` to tape.
			t.emitFwd(ast.SymNode("^"), ast.QuotNode([]ast.Node{ast.SymNode("at")}), ast.SymNode(`\`))
			t.push(*arrV.Elem)
			t.pushTapeFwd(len(t.stack), ScalarShape(KindInt))
			bwd = popTapeBwd(len(t.stack), len(t.tapeShapes))
		}
		// Adjoint is a one-hot array: `[d_elem, idx] -> [d_arr, 0]` with `d_arr[i] = (i == idx) ? d_elem : 0`.
		hot := []ast.Node{
			ast.SymNode("."),
			ast.QuotNode([]ast.Node{ast.SymNode("=")}), ast.SymNode(`\`),
		}
		hot = append(hot, zElem...)
		hot = append(hot, SelectShapeNodes(*arrV.Shape.Elem)...)
		bwd = append(bwd, ast.SymNode("~"), ast.SymNode(","))
		bwd = append(bwd, iotaNodes(arrV.Shape.ArrayLen)...)
		bwd = append(bwd,
			ast.SymNode("~"),
			ast.QuotNode(hot), ast.SymNode("'"), ast.SymNode("map"),
			ast.IntNode(0),
		)
		t.addBwd(bwd...)
		return nil

	case "slice":
		dropV, err := t.pop("slice")
		if err != nil {
			return err
		}
		startV, err := t.pop("slice")
		if err != nil {
			return err
		}
		arrV, err := t.pop("slice")
		if err != nil {
			return err
		}
		if arrV.Shape.Kind != KindArray {
			return fmt.Errorf("grad slice: expected array, got %s", arrV.Shape.String())
		}
		if startV.ConstLit == nil || dropV.ConstLit == nil ||
			startV.ConstLit.Atom != ast.AtomInt || dropV.ConstLit.Atom != ast.AtomInt {
			return fmt.Errorf("grad slice: start and drop_end must be integer literals")
		}
		start, drop := startV.ConstLit.Int, dropV.ConstLit.Int
		n := int64(arrV.Shape.ArrayLen)
		newLen := n - start - drop
		if start < 0 || drop < 0 || newLen <= 0 {
			return fmt.Errorf("grad slice: invalid bounds start=%d drop_end=%d for length %d", start, drop, n)
		}
		zElem, err := ZeroShapeNodes(*arrV.Shape.Elem)
		if err != nil {
			return err
		}
		// Nothing is saved: the adjoint depends only on the static bounds.
		t.emitFwd(ast.SymNode("slice"))
		outV := arrV
		outV.Shape = ArrayShape(int(newLen), *arrV.Shape.Elem)
		t.push(outV)
		var bwd []ast.Node
		// Adjoint is zero-padding: `d_arr[i] = (start <= i < N - drop) ? d_arr'[i - start] : 0`.
		// Per-index body runs on `[i, d_arr']`.
		clampLo := []ast.Node{ast.SymNode("^"), ast.IntNode(0), ast.SymNode("<"), ast.SymNode("~"), ast.IntNode(0), ast.SymNode("~"), ast.SymNode("select")}
		clampHi := []ast.Node{ast.SymNode("^"), ast.IntNode(newLen - 1), ast.SymNode(">"), ast.SymNode("~"), ast.IntNode(newLen - 1), ast.SymNode("~"), ast.SymNode("select")}
		pad := []ast.Node{
			ast.SymNode("~"), ast.SymNode("^"), ast.IntNode(start), ast.SymNode("<"), ast.SymNode("not"),
			ast.QuotNode([]ast.Node{ast.SymNode("^"), ast.IntNode(n - drop), ast.SymNode("<")}), ast.SymNode(`\`),
			ast.SymNode("and"), ast.SymNode("~"), ast.IntNode(start), ast.SymNode("-"),
		}
		pad = append(pad, clampLo...)
		pad = append(pad, clampHi...)
		pad = append(pad, ast.QuotNode([]ast.Node{ast.SymNode("~")}), ast.SymNode(`\`), ast.SymNode("at"))
		pad = append(pad, zElem...)
		pad = append(pad, SelectShapeNodes(*arrV.Shape.Elem)...)
		bwd = append(bwd, iotaNodes(arrV.Shape.ArrayLen)...)
		bwd = append(bwd,
			ast.SymNode("~"),
			ast.QuotNode(pad), ast.SymNode("'"), ast.SymNode("map"),
			ast.IntNode(0), ast.IntNode(0),
		)
		t.addBwd(bwd...)
		return nil

	default:
		return fmt.Errorf("grad: unsupported primitive %q", name)
	}
}

// traceBranch differentiates `cond [T] [F] branch`.
//
// Each arm is traced as its own function over the top `k` stack items it can reach (its "window"),
// with an arm-local tape. Because the tape must have one static shape whichever arm runs, the taken
// arm stores its tape and zero-fills the other arm's slot; the saved item is `(cond, (tapeT, tapeF))`.
// Backward branches on the saved `cond` and runs the matching arm's adjoint.
func (t *adTracer) traceBranch(tBody, fBody []ast.Node) error {
	cond, err := t.pop("branch")
	if err != nil {
		return err
	}
	if cond.Shape.Kind != KindBool {
		return fmt.Errorf("grad branch: expected bool condition, got %s", cond.Shape.String())
	}
	base := len(t.stack)

	// Pass 1: find how deep each arm reaches into the current stack, and its final height.
	probe := func(body []ast.Node) (int, int, error) {
		p := &adTracer{stack: append([]adVal(nil), t.stack...), baseLen: base}
		if err := p.evalSeq(body); err != nil {
			return 0, 0, err
		}
		return p.reach, len(p.stack), nil
	}
	rT, lT, err := probe(tBody)
	if err != nil {
		return err
	}
	rF, lF, err := probe(fBody)
	if err != nil {
		return err
	}
	if lT != lF {
		return fmt.Errorf("grad branch: arms leave different stack heights (%d vs %d)", lT, lF)
	}
	k := rT
	if rF > k {
		k = rF
	}
	m := lT - (base - k)

	// Pass 2: trace each arm as a function of its k-item window.
	window := t.stack[base-k:]
	traceArm := func(body []ast.Node) (*adTracer, error) {
		a := &adTracer{stack: append([]adVal(nil), window...)}
		if err := a.evalSeq(body); err != nil {
			return nil, err
		}
		return a, nil
	}
	aT, err := traceArm(tBody)
	if err != nil {
		return err
	}
	aF, err := traceArm(fBody)
	if err != nil {
		return err
	}
	outs := make([]adVal, m)
	for i := 0; i < m; i++ {
		if !aT.stack[i].Shape.Equal(aF.stack[i].Shape) {
			return fmt.Errorf("grad branch: arms produce different shapes (%s vs %s)",
				aT.stack[i].Shape.String(), aF.stack[i].Shape.String())
		}
		outs[i] = makeADVal(aT.stack[i].Shape, aT.stack[i].AnyActive() || aF.stack[i].AnyActive())
	}

	tapeT, hasT := aT.currentTapeShape()
	tapeF, hasF := aF.currentTapeShape()
	var zeroT, zeroF []ast.Node
	if hasT {
		if zeroT, err = ZeroShapeNodes(tapeT); err != nil {
			return err
		}
	}
	if hasF {
		if zeroF, err = ZeroShapeNodes(tapeF); err != nil {
			return err
		}
	}
	hasTape := hasT || hasF
	savedShape := ScalarShape(KindBool)
	switch {
	case hasT && hasF:
		savedShape = PairShape(savedShape, PairShape(tapeT, tapeF))
	case hasT:
		savedShape = PairShape(savedShape, tapeT)
	case hasF:
		savedShape = PairShape(savedShape, tapeF)
	}

	// Forward arms: run on `[cond, window...]`, leave `[cond, outs..., (Tape)]`.
	fwdT := ast.CloneNodes(aT.fwd)
	fwdF := ast.CloneNodes(aF.fwd)
	if hasT {
		fwdT = append(fwdT, bubbleUp(m)...)
		if hasF {
			fwdT = append(fwdT, zeroF...)
			fwdT = append(fwdT, ast.SymNode(","))
		}
	} else if hasF {
		fwdT = append(fwdT, zeroF...)
	}
	if hasF {
		fwdF = append(fwdF, bubbleUp(m)...)
		if hasT {
			fwdF = append(fwdF, zeroT...)
			fwdF = append(fwdF, ast.SymNode("~"), ast.SymNode(","))
		}
	} else if hasT {
		fwdF = append(fwdF, zeroT...)
	}

	// `[window..., cond] -> [cond, window..., cond] -> branch -> [cond, outs..., (Tape)] -> [outs..., saved]`
	t.emitFwd(ast.SymNode("^"))
	t.emitFwd(dipN(1, bubbleDown(k))...)
	t.emitFwd(ast.QuotNode(fwdT), ast.QuotNode(fwdF), ast.SymNode("branch"))
	if hasTape {
		t.emitFwd(bubbleUp(m + 1)...)
		t.emitFwd(ast.SymNode("~"), ast.SymNode(","))
	} else {
		t.emitFwd(bubbleUp(m)...)
	}

	t.stack = t.stack[:base-k]
	// This bypasses pop, so record the reach for an enclosing branch probe.
	if d := t.baseLen - len(t.stack); d > t.reach {
		t.reach = d
	}
	for _, o := range outs {
		t.push(o)
	}
	t.pushTapeFwd(len(t.stack), savedShape)
	tc := len(t.tapeShapes)

	// Backward: `[d_outs..., saved] -> [(Tape), d_outs..., cond] -> branch -> [d_window...] -> [d_window..., false]`
	bwd := popTapeBwd(len(t.stack), tc)
	bwdT := []ast.Node{}
	bwdF := []ast.Node{}
	if hasTape {
		bwd = append(bwd, ast.SymNode("."), ast.SymNode("~"))
		bwd = append(bwd, dipN(1, bubbleDown(m))...)
		switch {
		case hasT && hasF:
			bwdT = append(bwdT, dipN(m, []ast.Node{ast.SymNode("."), ast.SymNode("_")})...)
			bwdF = append(bwdF, dipN(m, []ast.Node{ast.SymNode("."), ast.SymNode("~"), ast.SymNode("_")})...)
		case hasT:
			bwdF = append(bwdF, dipN(m, []ast.Node{ast.SymNode("_")})...)
		case hasF:
			bwdT = append(bwdT, dipN(m, []ast.Node{ast.SymNode("_")})...)
		}
	}
	bwdT = append(bwdT, aT.buildBwdSeq()...)
	bwdF = append(bwdF, aF.buildBwdSeq()...)
	bwd = append(bwd, ast.QuotNode(bwdT), ast.QuotNode(bwdF), ast.SymNode("branch"), ast.BoolNode(false))
	t.addBwd(bwd...)
	return nil
}

func (t *adTracer) traceZip(body []ast.Node) error {
	arrB, err := t.pop("zip")
	if err != nil {
		return err
	}
	arrA, err := t.pop("zip")
	if err != nil {
		return err
	}
	// Lower `arrA arrB [Q] zip` to `arrA arrB [pair] zip [unpair Q] map` and unpack `[d_arrA, d_arrB]`!
	t.emitFwd(ast.QuotNode([]ast.Node{ast.SymNode(",")}), ast.SymNode("zip"))
	pairElem := pairADVal(*arrA.Elem, *arrB.Elem)
	t.push(adVal{
		Shape:  ArrayShape(arrA.Shape.ArrayLen, pairElem.Shape),
		Active: pairElem.AnyActive(),
		Elem:   &pairElem,
	})
	t.addBwd(
		ast.SymNode("^"),
		ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("_")}), ast.SymNode("map"),
		ast.SymNode("~"),
		ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("~"), ast.SymNode("_")}), ast.SymNode("map"),
	)
	return t.traceMap(append([]ast.Node{ast.SymNode(".")}, body...), false)
}

func (t *adTracer) traceMap(body []ast.Node, hasCtx bool) error {
	var ctx adVal
	var err error
	if hasCtx {
		ctx, err = t.pop("curry map ctx")
		if err != nil {
			return err
		}
	}
	arr, err := t.pop("map arr")
	if err != nil {
		return err
	}
	initSub := []adVal{*arr.Elem}
	if hasCtx {
		initSub = append(initSub, ctx)
	}
	subTr, err := traceFirstOrderAD(body, initSub)
	if err != nil {
		return err
	}
	if len(subTr.stack) != 1 {
		return fmt.Errorf("grad map: inner block left %d items", len(subTr.stack))
	}
	outElem := subTr.stack[0]
	outArrShape := ArrayShape(arr.Shape.ArrayLen, outElem.Shape)
	subBwd := subTr.buildBwdSeq()
	tapeQShape, hasSubTape := subTr.currentTapeShape()

	arrAct := arr.AnyActive()
	ctxAct := hasCtx && ctx.AnyActive()
	unzipPairs := cat(sym("^"), quot(sym(".", "_")), sym("map", "~"), quot(sym(".", "~", "_")), sym("map"))

	if !arrAct && !ctxAct && shapeHasArray(*arr.Shape.Elem) {
		// The zero cotangent of an array of arrays needs `arr` itself as the template, so save it.
		if hasCtx {
			// `[arr, ctx] -> [(arr, ctx), (arr, ctx)] -> [out, (arr, ctx)]`
			t.emitFwd(cat(sym(",", "^"), dip(sym("."), quot(body), sym("'", "map")))...)
		} else {
			t.emitFwd(cat(sym("^"), quot(body), sym("map", "~"))...)
		}
		t.push(makeADVal(outArrShape, false))
		savedSh := arr.Shape
		if hasCtx {
			savedSh = PairShape(arr.Shape, ctx.Shape)
		}
		t.pushTapeFwd(len(t.stack), savedSh)
		bwd := cat(popTapeBwd(len(t.stack), len(t.tapeShapes)), sym("~", "_"))
		if hasCtx {
			bwd = cat(bwd, sym("."), dip(zeroFromTemplateNodes(arr.Shape)), zeroFromTemplateNodes(ctx.Shape))
		} else {
			bwd = cat(bwd, zeroFromTemplateNodes(arr.Shape))
		}
		t.addBwd(bwd...)
		return nil
	}

	if !arrAct && !ctxAct {
		needCtxTmpl := hasCtx && shapeHasArray(ctx.Shape)
		if hasCtx {
			if needCtxTmpl {
				// `[arr, ctx] -> dup [ [body] curry map ] dip -> [out, ctx]`
				t.emitFwd(
					ast.SymNode("^"),
					ast.QuotNode([]ast.Node{ast.QuotNode(body), ast.SymNode("'"), ast.SymNode("map")}), ast.SymNode(`\`),
				)
			} else {
				t.emitFwd(ast.QuotNode(body), ast.SymNode("'"), ast.SymNode("map"))
			}
		} else {
			t.emitFwd(ast.QuotNode(body), ast.SymNode("map"))
		}
		t.push(makeADVal(outArrShape, false))
		var bwd []ast.Node
		if needCtxTmpl {
			t.pushTapeFwd(len(t.stack), ctx.Shape)
			tc := len(t.tapeShapes)
			bwd = popTapeBwd(len(t.stack), tc) // `[d_out_arr, ctx]`
		}
		zElem, err := ZeroShapeNodes(*arr.Shape.Elem)
		if err != nil {
			return err
		}
		mapZeroArr := []ast.Node{ast.QuotNode(append([]ast.Node{ast.SymNode("_")}, zElem...)), ast.SymNode("map")}
		if needCtxTmpl {
			bwd = append(bwd, ast.QuotNode(mapZeroArr), ast.SymNode(`\`))
			bwd = append(bwd, zeroFromTemplateNodes(ctx.Shape)...)
		} else {
			bwd = append(bwd, mapZeroArr...)
			if hasCtx {
				zCtx, err := ZeroShapeNodes(ctx.Shape)
				if err != nil {
					return err
				}
				bwd = append(bwd, zCtx...)
			}
		}
		t.addBwd(bwd...)
		return nil
	}

	if !hasSubTape {
		// Pure linear inner map: 0 tape array needed!
		needCtxTmpl := hasCtx && shapeHasArray(ctx.Shape)
		if hasCtx {
			if needCtxTmpl {
				t.emitFwd(
					ast.SymNode("^"),
					ast.QuotNode([]ast.Node{ast.QuotNode(subTr.fwd), ast.SymNode("'"), ast.SymNode("map")}), ast.SymNode(`\`),
				)
			} else {
				t.emitFwd(ast.QuotNode(subTr.fwd), ast.SymNode("'"), ast.SymNode("map"))
			}
		} else {
			t.emitFwd(ast.QuotNode(subTr.fwd), ast.SymNode("map"))
		}
		t.push(adVal{Shape: outArrShape, Active: outElem.AnyActive(), Elem: &outElem})

		if !hasCtx {
			t.addBwd(ast.QuotNode(subBwd), ast.SymNode("map"))
			return nil
		}
		if !ctxAct {
			if needCtxTmpl {
				t.pushTapeFwd(len(t.stack), ctx.Shape)
				tc := len(t.tapeShapes)
				bwd := popTapeBwd(len(t.stack), tc)
				bwd = append(bwd,
					ast.QuotNode([]ast.Node{ast.QuotNode(append(ast.CloneNodes(subBwd), ast.SymNode("_"))), ast.SymNode("map")}), ast.SymNode(`\`),
				)
				bwd = append(bwd, zeroFromTemplateNodes(ctx.Shape)...)
				t.addBwd(bwd...)
				return nil
			}
			zCtx, err := ZeroShapeNodes(ctx.Shape)
			if err != nil {
				return err
			}
			bwd := []ast.Node{
				ast.QuotNode(append(ast.CloneNodes(subBwd), ast.SymNode("_"))), ast.SymNode("map"),
			}
			bwd = append(bwd, zCtx...)
			t.addBwd(bwd...)
			return nil
		}
		if needCtxTmpl {
			// `[d_out_arr, ctx] -> [d_arr, d_ctx_arr, ctx] -> [d_arr, d_ctx]`, summing from a zero made out of `ctx`.
			t.pushTapeFwd(len(t.stack), ctx.Shape)
			bwd := cat(popTapeBwd(len(t.stack), len(t.tapeShapes)),
				dip(quot(subBwd, sym(",")), sym("map"), unzipPairs),
				zeroFromTemplateNodes(ctx.Shape),
				quot(AddShapeNodes(ctx.Shape)), sym("reduce"))
			t.addBwd(bwd...)
			return nil
		}
		zCtx, err := ZeroShapeNodes(ctx.Shape)
		if err != nil {
			return err
		}
		bwd := []ast.Node{
			ast.QuotNode(append(subBwd, ast.SymNode(","))), ast.SymNode("map"),
			ast.SymNode("^"),
			ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("_")}), ast.SymNode("map"),
			ast.SymNode("~"),
			ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("~"), ast.SymNode("_")}), ast.SymNode("map"),
		}
		bwd = append(bwd, zCtx...)
		bwd = append(bwd, ast.QuotNode(AddShapeNodes(ctx.Shape)), ast.SymNode("reduce"))
		t.addBwd(bwd...)
		return nil
	}

	// Nonlinear inner map: `subTr.fwd` produces `[tape_i, out_i]`, pack with `pair`!
	needCtxTmpl := hasCtx && shapeHasArray(ctx.Shape)
	packedFwd := append(ast.CloneNodes(subTr.fwd), ast.SymNode(","))
	extractOutAndTape := []ast.Node{
		ast.SymNode("^"),
		ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("~"), ast.SymNode("_")}), ast.SymNode("map"),
		ast.SymNode("~"),
		ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("_")}), ast.SymNode("map"),
	}
	if hasCtx {
		if needCtxTmpl {
			// `[arr, ctx] -> dup [ [packedFwd] curry map extractOutAndTape ] dip -> [out_arr, tape_arr, ctx] -> pair -> [out_arr, (tape_arr, ctx)]`
			mapAndExtract := append([]ast.Node{ast.QuotNode(packedFwd), ast.SymNode("'"), ast.SymNode("map")}, extractOutAndTape...)
			t.emitFwd(ast.SymNode("^"), ast.QuotNode(mapAndExtract), ast.SymNode(`\`), ast.SymNode(","))
		} else {
			t.emitFwd(ast.QuotNode(packedFwd), ast.SymNode("'"), ast.SymNode("map"))
			t.emitFwd(extractOutAndTape...)
		}
	} else {
		t.emitFwd(ast.QuotNode(packedFwd), ast.SymNode("map"))
		t.emitFwd(extractOutAndTape...)
	}
	t.push(adVal{Shape: outArrShape, Active: outElem.AnyActive(), Elem: &outElem})
	tapeArrShape := ArrayShape(arr.Shape.ArrayLen, tapeQShape)
	savedTapeSh := tapeArrShape
	if needCtxTmpl {
		savedTapeSh = PairShape(tapeArrShape, ctx.Shape)
	}
	t.pushTapeFwd(len(t.stack), savedTapeSh)
	tc := len(t.tapeShapes)

	bwd := popTapeBwd(len(t.stack), tc)
	if !hasCtx {
		bwd = append(bwd, ast.SymNode("~"), ast.QuotNode(subBwd), ast.SymNode("zip"))
		t.addBwd(bwd...)
		return nil
	}
	if !ctxAct {
		if needCtxTmpl {
			// `[d_out_arr, (tape_arr, ctx)] -> unpair [ swap [subBwd drop] zip ] dip zeroFromTemplate(ctx)`!
			bwd = append(bwd,
				ast.SymNode("."),
				ast.QuotNode([]ast.Node{
					ast.SymNode("~"),
					ast.QuotNode(append(ast.CloneNodes(subBwd), ast.SymNode("_"))), ast.SymNode("zip"),
				}), ast.SymNode(`\`),
			)
			bwd = append(bwd, zeroFromTemplateNodes(ctx.Shape)...)
			t.addBwd(bwd...)
			return nil
		}
		zCtx, err := ZeroShapeNodes(ctx.Shape)
		if err != nil {
			return err
		}
		bwd = append(bwd, ast.SymNode("~"), ast.QuotNode(append(ast.CloneNodes(subBwd), ast.SymNode("_"))), ast.SymNode("zip"))
		bwd = append(bwd, zCtx...)
		t.addBwd(bwd...)
		return nil
	}
	if needCtxTmpl {
		// `[d_out_arr, (tape_arr, ctx)] -> [d_arr, d_ctx_arr, ctx] -> [d_arr, d_ctx]`
		bwd = cat(bwd, sym("."),
			dip(sym("~"), quot(subBwd, sym(",")), sym("zip"), unzipPairs),
			zeroFromTemplateNodes(ctx.Shape),
			quot(AddShapeNodes(ctx.Shape)), sym("reduce"))
		t.addBwd(bwd...)
		return nil
	}
	bwd = append(bwd, ast.SymNode("~"))
	zCtx, err := ZeroShapeNodes(ctx.Shape)
	if err != nil {
		return err
	}
	bwd = append(bwd,
		ast.QuotNode(append(subBwd, ast.SymNode(","))), ast.SymNode("zip"),
		ast.SymNode("^"),
		ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("_")}), ast.SymNode("map"),
		ast.SymNode("~"),
		ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("~"), ast.SymNode("_")}), ast.SymNode("map"),
	)
	bwd = append(bwd, zCtx...)
	bwd = append(bwd, ast.QuotNode(AddShapeNodes(ctx.Shape)), ast.SymNode("reduce"))
	t.addBwd(bwd...)
	return nil
}

func (t *adTracer) traceReduce(body []ast.Node, hasCtx bool) error {
	var ctx adVal
	var err error
	if hasCtx {
		ctx, err = t.pop("curry reduce ctx")
		if err != nil {
			return err
		}
	}
	initV, err := t.pop("reduce init")
	if err != nil {
		return err
	}
	arr, err := t.pop("reduce arr")
	if err != nil {
		return err
	}

	var ctxShapePtr *Shape
	if hasCtx {
		cs := ctx.Shape
		ctxShapePtr = &cs
	}

	if checkIdentityAdditiveReduce(initV.Shape, *arr.Shape.Elem, ctxShapePtr, body) {
		// Identity-additive reduction (`acc' = acc + delta(elem, ctx)`):
		// Forward runs the exact original streaming `reduce` with ZERO per-element tape allocation,
		// saving only `(arr, ctx)` (or `arr`) so backward recomputes `delta_vjp(elem_i, ctx, d_out)` in parallel!
		outAct := initV.AnyActive() || arr.AnyActive() || (hasCtx && ctx.AnyActive())
		if !arr.AnyActive() && !(hasCtx && ctx.AnyActive()) {
			needCtxTmpl := hasCtx && shapeHasArray(ctx.Shape)
			if hasCtx {
				if needCtxTmpl {
					t.emitFwd(
						ast.QuotNode([]ast.Node{ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`)}), ast.SymNode(`\`),
						ast.SymNode("^"),
						ast.QuotNode([]ast.Node{ast.QuotNode(body), ast.SymNode("'"), ast.SymNode("reduce")}), ast.SymNode(`\`),
						ast.QuotNode([]ast.Node{ast.SymNode("~")}), ast.SymNode(`\`),
						ast.SymNode(","),
					)
				} else {
					t.emitFwd(
						ast.QuotNode([]ast.Node{ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`)}), ast.SymNode(`\`),
						ast.QuotNode(body), ast.SymNode("'"), ast.SymNode("reduce"),
						ast.SymNode("~"),
					)
				}
			} else {
				t.emitFwd(
					ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`),
					ast.QuotNode(body), ast.SymNode("reduce"),
					ast.SymNode("~"),
				)
			}
			t.push(makeADVal(initV.Shape, outAct))
			savedSh := arr.Shape
			if needCtxTmpl {
				savedSh = PairShape(arr.Shape, ctx.Shape)
			}
			t.pushTapeFwd(len(t.stack), savedSh)
			tc := len(t.tapeShapes)
			bwd := popTapeBwd(len(t.stack), tc)
			if needCtxTmpl {
				bwd = cat(bwd, sym("."), dip(zeroFromTemplateNodes(arr.Shape), sym("~")), zeroFromTemplateNodes(ctx.Shape))
			} else {
				bwd = cat(bwd, zeroFromTemplateNodes(arr.Shape), sym("~"))
				if hasCtx {
					zCtx, err := ZeroShapeNodes(ctx.Shape)
					if err != nil {
						return err
					}
					bwd = append(bwd, zCtx...)
				}
			}
			t.addBwd(bwd...)
			return nil
		}

		// Differentiate single-element contribution `zero_acc elem (ctx) body` with respect to `(elem[, ctx])`!
		zAccNodes, err := ZeroShapeNodes(initV.Shape)
		if err != nil {
			return err
		}
		var elemBody []ast.Node
		var elemInit []adVal
		if hasCtx {
			// Inside `[ ... ] curry map` over `arr` with curried `(ctx, d_out)`:
			// `[elem, ctx]` + `zAcc` -> `[elem, ctx, zAcc]`; move `zAcc` below `elem, ctx` via `bubbleDown(2)` -> `[zAcc, elem, ctx]`, then `body`.
			elemBody = append(ast.CloneNodes(zAccNodes), bubbleDown(2)...)
			elemBody = append(elemBody, body...)
			elemInit = []adVal{*arr.Elem, ctx}
		} else {
			// `[elem]` + `zAcc` -> `[elem, zAcc]`; `swap` -> `[zAcc, elem]`, then `body`!
			elemBody = append(ast.CloneNodes(zAccNodes), ast.SymNode("~"))
			elemBody = append(elemBody, body...)
			elemInit = []adVal{*arr.Elem}
		}

		subTr, err := traceFirstOrderAD(elemBody, elemInit)
		if err != nil {
			return err
		}
		subBwd := subTr.buildBwdSeq()
		_, hasSubTape := subTr.currentTapeShape()

		// Build single-element VJP block `elemVJP`:
		// When mapped across `arr` with curried `d_out` (or `(ctx, d_out)`):
		//   - Without `hasCtx`: isolated sub-stack starts as `[elem, d_out]`.
		//     `[ subTr.fwd ] dip` -> `[ (tape_i,) delta_i, d_out ]`; `swap drop` -> `[ (tape_i,) d_out ]`; `subBwd` -> `[ d_elem ]`!
		//   - With `hasCtx`: isolated sub-stack starts as `[elem, (ctx, d_out)]`.
		//     `unpair [ subTr.fwd ] dip` -> `[ (tape_i,) delta_i, d_out ]`; `swap drop` -> `[ (tape_i,) d_out ]`; `subBwd` -> `[ d_elem, d_ctx ]`!
		var elemVJP []ast.Node
		if hasCtx {
			elemVJP = append(elemVJP, ast.SymNode("."))
		}
		elemVJP = append(elemVJP, ast.QuotNode(subTr.fwd), ast.SymNode(`\`), ast.SymNode("~"), ast.SymNode("_"))
		elemVJP = append(elemVJP, subBwd...)
		_ = hasSubTape

		if !hasCtx {
			// Forward: `[arr, init] -> [dup] dip [body] reduce swap -> [out, arr]`, push `arr` to tape!
			t.emitFwd(
				ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`),
				ast.QuotNode(body), ast.SymNode("reduce"),
				ast.SymNode("~"),
			)
			t.push(makeADVal(initV.Shape, outAct))
			t.pushTapeFwd(len(t.stack), arr.Shape)
			tc := len(t.tapeShapes)

			// Backward: `[d_out, arr]` -> keep `d_init = d_out`, compute `d_arr = arr d_out [elemVJP] curry map` -> `[d_arr, d_init]`!
			bwd := popTapeBwd(len(t.stack), tc)
			bwd = append(bwd,
				ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`),
				ast.SymNode("~"),
				ast.QuotNode(elemVJP), ast.SymNode("'"), ast.SymNode("map"),
				ast.SymNode("~"),
			)
			t.addBwd(bwd...)
			return nil
		}

		// With `hasCtx`:
		// Forward: `[arr, init, ctx]` -> save `(arr, ctx)` on tape and run `[body] curry reduce`!
		// Trace on `[arr, init, ctx]`:
		//   `[ [dup] dip ] dip` -> `[arr, arr, init, ctx]`
		//   `dup [ [body] curry reduce ] dip` -> `[arr, out, ctx]`
		//   `[ swap ] dip pair` -> `[out, (arr, ctx)]`!
		t.emitFwd(
			ast.QuotNode([]ast.Node{ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`)}), ast.SymNode(`\`),
			ast.SymNode("^"),
			ast.QuotNode([]ast.Node{ast.QuotNode(body), ast.SymNode("'"), ast.SymNode("reduce")}), ast.SymNode(`\`),
			ast.QuotNode([]ast.Node{ast.SymNode("~")}), ast.SymNode(`\`),
			ast.SymNode(","),
		)
		t.push(makeADVal(initV.Shape, outAct))
		savedSh := PairShape(arr.Shape, ctx.Shape)
		t.pushTapeFwd(len(t.stack), savedSh)
		tc := len(t.tapeShapes)

		bwd := popTapeBwd(len(t.stack), tc)
		// Top of bwd stack is `[d_out, (arr, ctx)]`!
		// Let's transform `[d_out, (arr, ctx)]`:
		//   `[ dup ] dip` -> `[d_out, d_out, (arr, ctx)]`
		//   `unpair` -> `[d_out, d_out, arr, ctx]`
		//   `[ swap ] dip swap pair` -> `[d_out, arr, (ctx, d_out)]`!
		bwd = append(bwd,
			ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`),
			ast.SymNode("."),
			ast.QuotNode([]ast.Node{ast.SymNode("~")}), ast.SymNode(`\`),
			ast.SymNode("~"), ast.SymNode(","),
		)
		if !ctx.AnyActive() {
			if shapeHasArray(ctx.Shape) {
				// Replace previous `[dup] dip unpair [swap] dip swap pair` with keeping `ctx` as template!
				bwd = popTapeBwd(len(t.stack), tc)
				// `[d_out, (arr, ctx)]` -> `unpair` -> `[d_out, arr, ctx]` -> `dup` `ctx`!
				// `[d_out, arr, ctx]` -> `[ [dup] dip swap ] dip` -> `[d_out, arr, d_out, ctx]` -> `dup` -> `[d_out, arr, d_out, ctx, ctx]`
				// `[ swap pair [elemVJP drop] curry map swap ] dip` -> `[d_arr, d_out, ctx]` -> `zeroFromTemplate(ctx)`!
				bwd = append(bwd,
					ast.SymNode("."),
					ast.QuotNode([]ast.Node{
						ast.QuotNode([]ast.Node{ast.SymNode("^")}), ast.SymNode(`\`),
						ast.SymNode("~"),
					}), ast.SymNode(`\`),
					ast.SymNode("^"),
					ast.QuotNode([]ast.Node{
						ast.SymNode("~"), ast.SymNode(","),
						ast.QuotNode(append(elemVJP, ast.SymNode("_"))), ast.SymNode("'"), ast.SymNode("map"),
						ast.SymNode("~"),
					}), ast.SymNode(`\`),
				)
				bwd = append(bwd, zeroFromTemplateNodes(ctx.Shape)...)
				t.addBwd(bwd...)
				return nil
			}
			zCtx, err := ZeroShapeNodes(ctx.Shape)
			if err != nil {
				return err
			}
			// `[d_out, arr, (ctx, d_out)]` -> `[elemVJP drop] curry map swap <zCtx>` -> `[d_arr, d_init, zero_ctx]`!
			bwd = append(bwd,
				ast.QuotNode(append(elemVJP, ast.SymNode("_"))), ast.SymNode("'"), ast.SymNode("map"),
				ast.SymNode("~"),
			)
			bwd = append(bwd, zCtx...)
			t.addBwd(bwd...)
			return nil
		}
		unzipPairs := cat(sym("^"), quot(sym(".", "_")), sym("map", "~"), quot(sym(".", "~", "_")), sym("map"))
		if shapeHasArray(ctx.Shape) {
			// A zero of an array shape cannot be written as a literal, so keep a spare `ctx` as the template:
			// `[d_out, (arr, ctx)] -> [d_out, d_out, arr, ctx, ctx] -> [d_out, d_arr, d_ctx_arr, ctx] -> [d_arr, d_init, d_ctx]`.
			bwd = cat(popTapeBwd(len(t.stack), tc),
				dip(sym("^")), sym(".", "^"),
				dip(dip(sym("~")), sym("~", ","), quot(elemVJP, sym(",")), sym("'", "map"), unzipPairs),
				zeroFromTemplateNodes(ctx.Shape),
				quot(AddShapeNodes(ctx.Shape)), sym("reduce"),
				dip(sym("~")))
			t.addBwd(bwd...)
			return nil
		}
		zCtx, err := ZeroShapeNodes(ctx.Shape)
		if err != nil {
			return err
		}
		// `ctx` is active: `arr (ctx, d_out) [elemVJP pair] curry map` -> `[d_out, [(d_elem, d_ctx)]]`
		bwd = append(bwd,
			ast.QuotNode(append(elemVJP, ast.SymNode(","))), ast.SymNode("'"), ast.SymNode("map"),
			ast.SymNode("^"),
			ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("_")}), ast.SymNode("map"),
			ast.SymNode("~"),
			ast.QuotNode([]ast.Node{ast.SymNode("."), ast.SymNode("~"), ast.SymNode("_")}), ast.SymNode("map"),
		)
		bwd = append(bwd, zCtx...)
		bwd = append(bwd,
			ast.QuotNode(AddShapeNodes(ctx.Shape)), ast.SymNode("reduce"),
			// Stack is `[d_out, d_arr, d_ctx]` -> `[swap] dip` -> `[d_arr, d_out, d_ctx]` = `[d_arr, d_init, d_ctx]`!
			ast.QuotNode([]ast.Node{ast.SymNode("~")}), ast.SymNode(`\`),
		)
		t.addBwd(bwd...)
		return nil
	}

	if handled, err := t.traceSelectionReduce(body, arr, initV, ctx, hasCtx); handled || err != nil {
		return err
	}

	// Any other fold: its result is the last element of the corresponding scan.
	t.push(arr)
	t.push(initV)
	if hasCtx {
		t.push(ctx)
	}
	if err := t.traceScan(body, hasCtx); err != nil {
		return err
	}
	return t.evalSeq([]ast.Node{ast.IntNode(int64(arr.Shape.ArrayLen - 1)), ast.SymNode("at")})
}

// =============================================================================
// 3. Public API: DifferentiateWord -> Pure `.lam` VJP / Split Fwd+Bwd Words
// =============================================================================

type GradOptions struct {
	InShapes   []Shape
	ActiveMask []bool // nil defaults to all inputs with float leaves
	KeepPrimal bool   // if true, VJP leaves `out` below active gradients: `in... dout -- out din_act...`
}

type GradOutput struct {
	VJPBody   []ast.Node // `in_0 ... in_{k-1} d_out -- (out) d_in_act...`
	FwdBody   []ast.Node // `in_0 ... in_{k-1} -- (tape) out`
	BwdBody   []ast.Node // `(tape) d_out -- d_in_act...`
	HasTape   bool
	TapeShape Shape
	OutShape  Shape
}

// DifferentiateSeq differentiates any Laminate AST sequence (using dictionary `corpus`) into pure `.lam` AST nodes.
func DifferentiateSeq(corpus *ast.Corpus, seq []ast.Node, opts GradOptions) (*GradOutput, error) {
	InitLamPrimitives()
	dict := make(map[string][]ast.Node)
	if corpus != nil {
		for _, w := range corpus.Dict {
			dict[w.Name] = w.Body
		}
	}
	foSeq, outShapes, err := DefunctionalizeSeq(dict, seq, opts.InShapes)
	if err != nil {
		return nil, err
	}
	if len(outShapes) != 1 {
		return nil, fmt.Errorf("grad: target sequence must produce 1 output value, produced %d", len(outShapes))
	}

	activeMask := opts.ActiveMask
	if len(activeMask) == 0 {
		activeMask = make([]bool, len(opts.InShapes))
		for i, sh := range opts.InShapes {
			activeMask[i] = makeADVal(sh, true).AnyActive()
		}
	}
	if len(activeMask) != len(opts.InShapes) {
		return nil, fmt.Errorf("grad: ActiveMask length %d != InShapes length %d", len(activeMask), len(opts.InShapes))
	}

	initStack := make([]adVal, len(opts.InShapes))
	for i, sh := range opts.InShapes {
		initStack[i] = makeADVal(sh, activeMask[i])
	}

	tr, err := traceFirstOrderAD(foSeq, initStack)
	if err != nil {
		return nil, err
	}
	tapeSh, hasTape := tr.currentTapeShape()
	rawBwd := tr.buildBwdSeq()

	// Filter rawBwd output `[din_0, ..., din_{k-1}]` down to only active inputs where `activeMask[i] == true`!
	var filterDrops []ast.Node
	activeRemaining := 0
	for _, act := range activeMask {
		if act {
			activeRemaining++
		}
	}
	// Walk from top (`k-1`) down to `0`, dropping inactive cotangents via `dipN`.
	keptAbove := 0
	for i := len(activeMask) - 1; i >= 0; i-- {
		if activeMask[i] {
			keptAbove++
		} else {
			filterDrops = append(filterDrops, dipN(keptAbove, []ast.Node{ast.SymNode("_")})...)
		}
	}
	bwdFiltered := append(rawBwd, filterDrops...)

	// Assemble standalone VJP: `in_0 ... in_{k-1} d_out -- (out) d_in_act...`
	var vjp []ast.Node
	// `[ fwd ] dip` runs `fwd` on `in_0 ... in_{k-1}` below `d_out`, leaving `[(tape,) out, d_out]`.
	vjp = append(vjp, ast.QuotNode(ast.CloneNodes(tr.fwd)), ast.SymNode(`\`))
	if !opts.KeepPrimal {
		// Drop `out`: `[..., out, d_out] -> swap drop -> [..., d_out]`, then `bwdFiltered`!
		vjp = append(vjp, ast.SymNode("~"), ast.SymNode("_"))
		vjp = append(vjp, bwdFiltered...)
	} else {
		// Move `out` below `(tape,) d_out` so `bwdFiltered` runs on the top `(tape,) d_out` items, leaving `[out, d_in_act...]`.
		if hasTape {
			// `[tape, out, d_out] -> [swap] dip -> [out, tape, d_out]`, then `bwdFiltered` consumes `(tape, d_out)` above `out`.
			vjp = append(vjp, ast.QuotNode([]ast.Node{ast.SymNode("~")}), ast.SymNode(`\`))
			vjp = append(vjp, bwdFiltered...)
		} else {
			// `[out, d_out]` -> `out` is already below `d_out`, and `bwdFiltered` consumes only `d_out`.
			vjp = append(vjp, bwdFiltered...)
		}
	}

	return &GradOutput{
		VJPBody:   vjp,
		FwdBody:   tr.fwd,
		BwdBody:   bwdFiltered,
		HasTape:   hasTape,
		TapeShape: tapeSh,
		OutShape:  outShapes[0],
	}, nil
}

// ParseShapeSpec parses compact CLI shape descriptors such as `f32`, `i32`, `bool`, `(f32,f32)`, `[9](f32,(f32,f32))`.
func ParseShapeSpec(spec string) (Shape, error) {
	s := strings.TrimSpace(spec)
	switch s {
	case "f32", "float":
		return ScalarShape(KindFloat), nil
	case "i32", "int":
		return ScalarShape(KindInt), nil
	case "bool":
		return ScalarShape(KindBool), nil
	}
	if strings.HasPrefix(s, "[") {
		closeIdx := strings.IndexByte(s, ']')
		if closeIdx <= 1 {
			return Shape{}, fmt.Errorf("invalid array shape %q", s)
		}
		var n int
		if _, err := fmt.Sscanf(s[1:closeIdx], "%d", &n); err != nil || n <= 0 {
			return Shape{}, fmt.Errorf("invalid array length in %q", s)
		}
		el, err := ParseShapeSpec(s[closeIdx+1:])
		if err != nil {
			return Shape{}, err
		}
		return ArrayShape(n, el), nil
	}
	if strings.HasPrefix(s, "(") && strings.HasSuffix(s, ")") {
		inner := s[1 : len(s)-1]
		// Split on commas at depth 0; right-associate `(a, b, c)` into `(a, (b, c))`!
		var parts []string
		depth := 0
		start := 0
		for i := 0; i < len(inner); i++ {
			switch inner[i] {
			case '(', '[':
				depth++
			case ')', ']':
				depth--
			case ',':
				if depth == 0 {
					parts = append(parts, inner[start:i])
					start = i + 1
				}
			}
		}
		parts = append(parts, inner[start:])
		if len(parts) < 2 {
			return Shape{}, fmt.Errorf("tuple shape %q requires >= 2 fields", s)
		}
		cur, err := ParseShapeSpec(parts[len(parts)-1])
		if err != nil {
			return Shape{}, err
		}
		for i := len(parts) - 2; i >= 0; i-- {
			lhs, err := ParseShapeSpec(parts[i])
			if err != nil {
				return Shape{}, err
			}
			cur = PairShape(lhs, cur)
		}
		return cur, nil
	}
	return Shape{}, fmt.Errorf("unrecognized shape spec %q", s)
}
