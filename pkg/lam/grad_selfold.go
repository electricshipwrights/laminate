package lam

import (
	"fmt"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// =============================================================================
// Selection folds: reverse-mode AD for `reduce` bodies such as max, min, argmax,
// "last element matching a condition".
//
// A selection fold is one where every float leaf of the accumulator is, after each
// step, either unchanged or replaced by a value that has no differentiable dependence
// on the accumulator (it may depend on it through comparisons). The result is then
// always "the candidate produced at step w", so the gradient goes to element w alone.
//
// Forward runs an augmented fold over `zip(arr, iota)` in which each float leaf v is
// carried as `(v, (w, snap))`: w is the step that last set it (-1 = still the initial
// value) and snap is the plain accumulator just before that step. Backward re-evaluates
// the body's VJP once per leaf at `(snap, arr[w])` and scatters it with a one-hot map.
// =============================================================================

type selTag int

const (
	selN selTag = iota // no differentiable dependence on the accumulator
	selT               // differentiable dependence on the accumulator ("tainted")
	selS               // an accumulator leaf, kept or replaced; carried as (v, (w, snap))
)

type selItem struct {
	Shape       Shape
	Left, Right *selItem
	Tag         selTag // float leaves and arrays
	Leaf        int    // accumulator leaf index when Tag == selS
}

func selPlain(s Shape, tag selTag) selItem {
	switch s.Kind {
	case KindPair:
		l, r := selPlain(*s.Left, tag), selPlain(*s.Right, tag)
		return selItem{Shape: s, Left: &l, Right: &r}
	case KindFloat, KindArray:
		return selItem{Shape: s, Tag: tag}
	}
	return selItem{Shape: s}
}

func selAcc(s Shape, next *int) selItem {
	switch s.Kind {
	case KindPair:
		l := selAcc(*s.Left, next)
		r := selAcc(*s.Right, next)
		return selItem{Shape: s, Left: &l, Right: &r}
	case KindFloat:
		k := *next
		*next++
		return selItem{Shape: s, Tag: selS, Leaf: k}
	}
	return selItem{Shape: s}
}

func (it selItem) tainted() bool {
	if it.Left != nil {
		return it.Left.tainted() || it.Right.tainted()
	}
	return it.Tag != selN
}

func countFloatLeaves(s Shape) int {
	switch s.Kind {
	case KindPair:
		return countFloatLeaves(*s.Left) + countFloatLeaves(*s.Right)
	case KindFloat:
		return 1
	}
	return 0
}

func sym(names ...string) []ast.Node {
	out := make([]ast.Node, len(names))
	for i, n := range names {
		out[i] = ast.SymNode(n)
	}
	return out
}

func cat(parts ...[]ast.Node) []ast.Node {
	var out []ast.Node
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

func quot(parts ...[]ast.Node) []ast.Node {
	return []ast.Node{ast.QuotNode(cat(parts...))}
}

func dip(parts ...[]ast.Node) []ast.Node {
	return dipN(1, cat(parts...))
}

type selRewriter struct {
	stack    []selItem
	out      []ast.Node
	zeroSnap []ast.Node
}

func (r *selRewriter) pop() (selItem, bool) {
	if len(r.stack) == 0 {
		return selItem{}, false
	}
	v := r.stack[len(r.stack)-1]
	r.stack = r.stack[:len(r.stack)-1]
	return v, true
}

// coerce returns code turning the top-of-stack value from representation `from` into `to`.
func (r *selRewriter) coerce(from, to selItem) []ast.Node {
	if from.Left != nil {
		l := r.coerce(*from.Left, *to.Left)
		rr := r.coerce(*from.Right, *to.Right)
		if len(l) == 0 && len(rr) == 0 {
			return nil
		}
		return cat(sym("."), dip(l), rr, sym(","))
	}
	if from.Shape.Kind != KindFloat || from.Tag == to.Tag {
		return nil
	}
	if from.Tag == selS {
		return sym(".", "_") // drop provenance
	}
	if to.Tag == selS {
		// Promote a fresh candidate: w = -2 marks "set in this step"; fixed up at the end of the step.
		return cat([]ast.Node{ast.IntNode(-2)}, r.zeroSnap, sym(",", ","))
	}
	return nil
}

func selToPlain(it selItem) selItem {
	if it.Left != nil {
		l, r := selToPlain(*it.Left), selToPlain(*it.Right)
		return selItem{Shape: it.Shape, Left: &l, Right: &r}
	}
	if it.Tag == selS {
		return selItem{Shape: it.Shape, Tag: selT}
	}
	return it
}

func selMerge(a, b selItem) (selItem, bool) {
	if a.Left != nil {
		l, ok1 := selMerge(*a.Left, *b.Left)
		r, ok2 := selMerge(*a.Right, *b.Right)
		return selItem{Shape: a.Shape, Left: &l, Right: &r}, ok1 && ok2
	}
	switch {
	case a.Tag == selS && b.Tag == selS:
		return a, a.Leaf == b.Leaf
	case a.Tag == selT || b.Tag == selT:
		return selItem{Shape: a.Shape, Tag: selT}, true
	case a.Tag == selS:
		return a, true
	case b.Tag == selS:
		return b, true
	}
	return a, true
}

var selArity = map[string]int{
	"+": 2, "-": 2, "*": 2, "/": 2, "%": 2, "=": 2, "<": 2, ">": 2, "and": 2, "or": 2, "at": 2, "rotate": 2,
	"sin": 1, "cos": 1, "exp": 1, "sqrt": 1, "not": 1, "length": 1, "iota": 1,
	"slice": 3, "shift3d": 3,
}

// opaque handles an operation that consumes `n` plain values and is emitted unchanged.
func (r *selRewriter) opaque(n int, nodes []ast.Node) bool {
	if len(r.stack) < n {
		return false
	}
	ins := r.stack[len(r.stack)-n:]
	taint := false
	sub := &dfState{dict: map[string][]ast.Node{}}
	for i, in := range ins {
		taint = taint || in.tainted()
		r.out = append(r.out, dipN(n-1-i, r.coerce(in, selToPlain(in)))...)
		sub.push(dfItem{Shape: in.Shape})
	}
	if err := sub.evalSeq(nodes); err != nil {
		return false
	}
	r.stack = r.stack[:len(r.stack)-n]
	tag := selN
	if taint {
		tag = selT
	}
	for _, o := range sub.stack {
		if o.IsQuot {
			return false
		}
		r.stack = append(r.stack, selPlain(o.Shape, tag))
	}
	r.out = append(r.out, ast.CloneNodes(nodes)...)
	return true
}

func (r *selRewriter) evalSeq(nodes []ast.Node) bool {
	for i := 0; i < len(nodes); i++ {
		n := nodes[i]
		if n.IsQuot {
			if i+1 >= len(nodes) || nodes[i+1].IsQuot || nodes[i+1].Atom != ast.AtomSym {
				return false
			}
			op := nodes[i+1].Sym
			switch {
			case op == `\`:
				x, ok := r.pop()
				if !ok {
					return false
				}
				saved := r.out
				r.out = nil
				if !r.evalSeq(n.Items) {
					return false
				}
				inner := r.out
				r.out = append(saved, ast.QuotNode(inner), ast.SymNode(`\`))
				r.stack = append(r.stack, x)
				i++
			case op == "map":
				if !r.opaque(1, nodes[i:i+2]) {
					return false
				}
				i++
			case op == "zip" || op == "reduce":
				if !r.opaque(2, nodes[i:i+2]) {
					return false
				}
				i++
			case op == "'" && i+2 < len(nodes) && !nodes[i+2].IsQuot && nodes[i+2].Sym == "map":
				if !r.opaque(2, nodes[i:i+3]) {
					return false
				}
				i += 2
			case op == "'" && i+2 < len(nodes) && !nodes[i+2].IsQuot && nodes[i+2].Sym == "reduce":
				if !r.opaque(3, nodes[i:i+3]) {
					return false
				}
				i += 2
			default:
				return false
			}
			continue
		}
		if n.Atom != ast.AtomSym {
			var sh Shape
			switch n.Atom {
			case ast.AtomInt:
				sh = ScalarShape(KindInt)
			case ast.AtomFloat:
				sh = ScalarShape(KindFloat)
			case ast.AtomBool:
				sh = ScalarShape(KindBool)
			default:
				return false
			}
			r.out = append(r.out, n.Clone())
			r.stack = append(r.stack, selPlain(sh, selN))
			continue
		}
		switch n.Sym {
		case "^":
			v, ok := r.pop()
			if !ok {
				return false
			}
			r.stack = append(r.stack, v, v)
			r.out = append(r.out, n.Clone())
		case "_":
			if _, ok := r.pop(); !ok {
				return false
			}
			r.out = append(r.out, n.Clone())
		case "~":
			b, ok1 := r.pop()
			a, ok2 := r.pop()
			if !ok1 || !ok2 {
				return false
			}
			r.stack = append(r.stack, b, a)
			r.out = append(r.out, n.Clone())
		case ",":
			b, ok1 := r.pop()
			a, ok2 := r.pop()
			if !ok1 || !ok2 {
				return false
			}
			r.stack = append(r.stack, selItem{Shape: PairShape(a.Shape, b.Shape), Left: &a, Right: &b})
			r.out = append(r.out, n.Clone())
		case ".":
			p, ok := r.pop()
			if !ok || p.Left == nil {
				return false
			}
			r.stack = append(r.stack, *p.Left, *p.Right)
			r.out = append(r.out, n.Clone())
		case "select":
			f, ok1 := r.pop()
			t, ok2 := r.pop()
			c, ok3 := r.pop()
			if !ok1 || !ok2 || !ok3 || c.Shape.Kind != KindBool || !t.Shape.Equal(f.Shape) {
				return false
			}
			m, ok := selMerge(t, f)
			if !ok {
				return false
			}
			r.out = append(r.out, dip(r.coerce(t, m))...)
			r.out = append(r.out, r.coerce(f, m)...)
			r.out = append(r.out, n.Clone())
			r.stack = append(r.stack, m)
		default:
			ar, ok := selArity[n.Sym]
			if !ok || !r.opaque(ar, nodes[i:i+1]) {
				return false
			}
		}
	}
	return true
}

// selAugShape is the accumulator shape with every float leaf v replaced by (v, (w, snap)).
func selAugShape(s, acc Shape) Shape {
	switch s.Kind {
	case KindPair:
		return PairShape(selAugShape(*s.Left, acc), selAugShape(*s.Right, acc))
	case KindFloat:
		return PairShape(s, PairShape(ScalarShape(KindInt), acc))
	}
	return s
}

// selAugToPlain: `augmented -- plain`.
func selAugToPlain(s Shape) []ast.Node {
	switch s.Kind {
	case KindPair:
		l, r := selAugToPlain(*s.Left), selAugToPlain(*s.Right)
		if len(l) == 0 && len(r) == 0 {
			return nil
		}
		return cat(sym("."), dip(l), r, sym(","))
	case KindFloat:
		return sym(".", "_")
	}
	return nil
}

// selWithAux: `x aux -- x'`, applying `leaf` (`leaf aux -- leaf'`) at every float leaf of x.
func selWithAux(s Shape, leaf []ast.Node) []ast.Node {
	if countFloatLeaves(s) == 0 {
		return sym("_")
	}
	if s.Kind == KindPair {
		return cat(dip(sym(".")), sym("^"), dip(sym("~")),
			dipN(2, selWithAux(*s.Left, leaf)), selWithAux(*s.Right, leaf), sym(","))
	}
	return leaf
}

// selZip2: `x y -- z`, applying `leaf` (`xleaf yleaf -- zleaf`) at every float leaf; elsewhere x is kept.
func selZip2(s Shape, leaf []ast.Node) []ast.Node {
	if countFloatLeaves(s) == 0 {
		return sym("_")
	}
	if s.Kind == KindPair {
		return cat(dip(sym(".")), sym("."), dip(sym("~")),
			dipN(2, selZip2(*s.Left, leaf)), selZip2(*s.Right, leaf), sym(","))
	}
	return leaf
}

// selMask: `d -- d'`, zeroing every float leaf except leaf k.
func selMask(s Shape, k int, next *int) []ast.Node {
	switch s.Kind {
	case KindPair:
		l := selMask(*s.Left, k, next)
		r := selMask(*s.Right, k, next)
		if len(l) == 0 && len(r) == 0 {
			return nil
		}
		return cat(sym("."), dip(l), r, sym(","))
	case KindFloat:
		i := *next
		*next++
		if i != k {
			return cat(sym("_"), []ast.Node{ast.FloatNode(0)})
		}
	}
	return nil
}

// selGet: `augmented -- (v, (w, snap))` for float leaf k.
func selGet(s Shape, k int) []ast.Node {
	if s.Kind != KindPair {
		return nil
	}
	nl := countFloatLeaves(*s.Left)
	if k < nl {
		return cat(sym(".", "_"), selGet(*s.Left, k))
	}
	return cat(sym(".", "~", "_"), selGet(*s.Right, k-nl))
}

// traceSelectionReduce differentiates a selection fold. It returns handled == false (and no error)
// when the body is not a selection fold.
func (t *adTracer) traceSelectionReduce(body []ast.Node, arr, initV, ctx adVal, hasCtx bool) (bool, error) {
	acc := initV.Shape
	elem := *arr.Shape.Elem
	nLeaves := countFloatLeaves(acc)
	if nLeaves == 0 || shapeHasArray(acc) {
		return false, nil
	}
	zeroSnap, err := ZeroShapeNodes(acc)
	if err != nil {
		return false, nil
	}

	// 1. Recognise the fold and rewrite its body to carry provenance.
	next := 0
	rw := &selRewriter{zeroSnap: zeroSnap}
	rw.stack = []selItem{selAcc(acc, &next), selPlain(elem, selN)}
	if hasCtx {
		rw.stack = append(rw.stack, selPlain(ctx.Shape, selN))
	}
	if !rw.evalSeq(body) || len(rw.stack) != 1 || !rw.stack[0].Shape.Equal(acc) {
		return false, nil
	}
	next = 0
	want := selAcc(acc, &next)
	var compatible func(got, want selItem) bool
	compatible = func(got, want selItem) bool {
		if got.Left != nil {
			return compatible(*got.Left, *want.Left) && compatible(*got.Right, *want.Right)
		}
		if got.Shape.Kind != KindFloat {
			return true
		}
		return got.Tag == selN || (got.Tag == selS && got.Leaf == want.Leaf)
	}
	if !compatible(rw.stack[0], want) {
		return false, nil
	}
	body2 := cat(rw.out, rw.coerce(rw.stack[0], want))

	zElem, err := ZeroShapeNodes(elem)
	if err != nil {
		return false, err
	}

	// 2. The body's own VJP with the accumulator held constant: `acc elem (ctx) d_acc' -- d_acc d_elem (d_ctx)`.
	subStack := []adVal{makeADVal(acc, false), *arr.Elem}
	if hasCtx {
		subStack = append(subStack, ctx)
	}
	sub, err := traceFirstOrderAD(body, subStack)
	if err != nil {
		return false, err
	}
	bodyVJP := cat(dip(ast.CloneNodes(sub.fwd)), sym("~", "_"), sub.buildBwdSeq())

	// 3. Per-step wrapper: `accT (elem, i) (ctx) -- accT'`.
	lit := func(v int64) []ast.Node { return []ast.Node{ast.IntNode(v)} }
	toPlain := selAugToPlain(acc)
	fixLeaf := cat(dip(sym(".")), sym(".", "~", ","),
		dip(sym("^", ".", "_"), lit(-2), sym("=", "~")),
		sym("~", "select", ","))
	var step []ast.Node
	if hasCtx {
		step = cat(dip(dip(sym("^"), toPlain, sym("~")), sym(".")), sym("~"))
	} else {
		step = cat(dip(sym("^"), toPlain, sym("~")), sym("."))
	}
	step = cat(step, dip(body2), dip(sym("~")), sym(","), selWithAux(acc, fixLeaf))

	// 4. Forward: `arr init (ctx) -- out saved`, saved = (arr, accT) or (arr, (accT, ctx)).
	indexed := cat(sym("^"), iotaNodes(arr.Shape.ArrayLen), quot(sym(",")), sym("zip"))
	promote := cat(sym("^"), selWithAux(acc, cat(lit(-1), sym("~", ",", ","))))
	augSh := selAugShape(acc, acc)
	var savedSh Shape
	if hasCtx {
		t.emitFwd(cat(
			dip(dip(indexed), promote),
			sym("^"), dip(quot(step), sym("'", "reduce")),
			dip(sym("^"), toPlain, sym("~")),
			sym(","), dip(sym("~")), sym(","),
		)...)
		savedSh = PairShape(arr.Shape, PairShape(augSh, ctx.Shape))
	} else {
		t.emitFwd(cat(
			dip(indexed), promote,
			quot(step), sym("reduce"),
			sym("^"), toPlain,
			dip(sym(",")), sym("~"),
		)...)
		savedSh = PairShape(arr.Shape, augSh)
	}
	active := initV.AnyActive() || arr.AnyActive() || (hasCtx && ctx.AnyActive())
	t.push(makeADVal(acc, active))
	t.pushTapeFwd(len(t.stack), savedSh)
	tc := len(t.tapeShapes)

	// 5. Backward: `d_out saved -- d_arr d_init (d_ctx)`.
	clamp := cat(sym("^"), lit(0), sym("<", "~"), lit(0), sym("~", "select"))
	gather := cat(sym(",", "^", "."), clamp, sym("at")) // `arr w -- (arr, w) elem`
	oneHot := cat(dip(sym("."), dip(sym("_"), iotaNodes(arr.Shape.ArrayLen))), sym(","),
		quot(sym("."), dip(sym("=")), zElem, SelectShapeNodes(elem)), sym("'", "map")) // `(arr, w) d_elem -- d_arr`
	leafCode := func(k int) []ast.Node {
		n := 0
		code := cat(sym("."), dip(selMask(acc, k, &n)), sym("."))
		unpack := cat(selGet(acc, k), sym(".", "~", "_", ".")) // `accT -- w snap`
		if hasCtx {
			code = cat(code, sym("."), dip(unpack),
				dip(dip(gather), sym("~")), bubbleUp(4),
				bodyVJP, dip(sym("~", "_")), dip(oneHot), sym(","))
		} else {
			code = cat(code, unpack,
				dip(gather), sym("~"), bubbleUp(3),
				bodyVJP, sym("~", "_"), oneHot)
		}
		return code
	}
	contribSh := arr.Shape
	if hasCtx {
		contribSh = PairShape(arr.Shape, ctx.Shape)
	}
	bwd := cat(popTapeBwd(len(t.stack), tc), sym(","), sym("^"), leafCode(0), sym("~"))
	for k := 1; k < nLeaves; k++ {
		bwd = cat(bwd, sym("^"), leafCode(k), sym("~"), dip(AddShapeNodes(contribSh)))
	}
	// d_init: a leaf still holding its initial value (w == -1) passes its cotangent through.
	bwd = cat(bwd, sym(".", ".", "~", "_"))
	if hasCtx {
		bwd = cat(bwd, sym(".", "_"))
	}
	initLeaf := cat(sym(".", "~", "_", ".", "_"), lit(-1), sym("=", "~"), []ast.Node{ast.FloatNode(0)}, sym("select"))
	bwd = cat(bwd, selZip2(acc, initLeaf))
	if hasCtx {
		bwd = cat(bwd, dip(sym(".")), sym("~"))
	}
	t.addBwd(bwd...)
	return true, nil
}

// traceScan differentiates `arr init (ctx) [op] scan`, which returns the accumulator after every step.
//
// Forward saves the inputs and the scan itself. Backward walks the steps in reverse order with a second
// scan: it adds the cotangent of step i's output to the running accumulator cotangent, applies the
// body's VJP at the state before step i, and records that step's element cotangent.
func (t *adTracer) traceScan(body []ast.Node, hasCtx bool) error {
	var ctx adVal
	var err error
	if hasCtx {
		if ctx, err = t.pop("curry scan ctx"); err != nil {
			return err
		}
	}
	initV, err := t.pop("scan init")
	if err != nil {
		return err
	}
	arr, err := t.pop("scan arr")
	if err != nil {
		return err
	}
	if arr.Shape.Kind != KindArray {
		return fmt.Errorf("grad scan: expected array, got %s", arr.Shape.String())
	}
	acc := initV.Shape
	elem := *arr.Shape.Elem
	n := arr.Shape.ArrayLen
	statesSh := ArrayShape(n, acc)
	lit := func(v int) []ast.Node { return []ast.Node{ast.IntNode(int64(v))} }

	// The body's VJP with every input active: `acc elem (ctx) d_acc' -- d_acc d_elem (d_ctx)`.
	subStack := []adVal{makeADVal(acc, true), makeADVal(elem, true)}
	if hasCtx {
		subStack = append(subStack, makeADVal(ctx.Shape, true))
	}
	sub, err := traceFirstOrderAD(body, subStack)
	if err != nil {
		return err
	}
	if len(sub.stack) != 1 || !sub.stack[0].Shape.Equal(acc) {
		return fmt.Errorf("grad scan: step must preserve accumulator shape %s", acc.String())
	}
	bodyVJP := cat(dip(ast.CloneNodes(sub.fwd)), sym("~", "_"), sub.buildBwdSeq())

	zAcc, err := ZeroShapeNodes(acc)
	if err != nil {
		return err
	}
	zElem, err := ZeroShapeNodes(elem)
	if err != nil {
		return err
	}

	// Forward: `arr init (ctx) -- states saved`, saved = (inputs, states).
	var savedSh Shape
	if hasCtx {
		t.emitFwd(cat(sym(",", ",", "^", ".", "."), quot(body), sym("'", "scan"))...)
		savedSh = PairShape(PairShape(arr.Shape, PairShape(acc, ctx.Shape)), statesSh)
	} else {
		t.emitFwd(cat(sym(",", "^", "."), quot(body), sym("scan"))...)
		savedSh = PairShape(PairShape(arr.Shape, acc), statesSh)
	}
	t.emitFwd(cat(sym("^"), dip(sym(",")), sym("~"))...)
	active := initV.AnyActive() || arr.AnyActive() || (hasCtx && ctx.AnyActive())
	t.push(makeADVal(statesSh, active))
	t.pushTapeFwd(len(t.stack), savedSh)
	tc := len(t.tapeShapes)

	// Per reverse step j (original step i = n-1-j), gather `(d_states[i], (before_i, elem_i))`
	// from the captured `(d_states, (arr, (init, states)))`.
	clamp := cat(sym("^"), lit(0), sym("<", "~"), lit(0), sym("~", "select"))
	before := cat(sym("^"), dip(lit(1), sym("-"), clamp, sym("at")), lit(0), sym("="), bubbleDown(2), SelectShapeNodes(acc))
	gather := cat(dip(lit(n-1), sym("~", "-")), sym(".", ".", "."), bubbleUp(4),
		sym("^"), dip(before),
		sym("~"), dip(sym("^"), dip(sym("at"))),
		dip(sym("~")), dip(dip(sym("at"))),
		sym("~", ",", ","))
	steps := cat(sym(",", ",", ","), iotaNodes(n), sym("~"), quot(gather), sym("'", "map"))

	addAcc := AddShapeNodes(acc)
	var bwd []ast.Node
	if hasCtx {
		zCtx, err := ZeroShapeNodes(ctx.Shape)
		if err != nil {
			return err
		}
		step := cat(
			dip(dip(sym(".")), sym("."), dip(sym("~"), dip(addAcc)), dip(sym(".", "~", "_")), sym(".")),
			bubbleUp(4), bodyVJP, bubbleUp(3), AddShapeNodes(ctx.Shape), sym(",", ","))
		start := cat(zAcc, zElem, zCtx, sym(",", ","))
		bwd = cat(popTapeBwd(len(t.stack), tc),
			sym("."), dip(sym(".", ".")), sym("~"),
			dip(steps, start), quot(step), sym("'", "scan"))
	} else {
		step := cat(dip(sym(".", "_")), sym("."), dip(addAcc), sym("."), bubbleUp(2), bodyVJP, sym(","))
		start := cat(zAcc, zElem, sym(","))
		bwd = cat(popTapeBwd(len(t.stack), tc),
			sym("."), dip(sym(".")),
			steps, start, quot(step), sym("scan"))
	}
	// `[R] -> [d_arr, d_init, (d_ctx)]`: d_arr[i] is the element slot of reverse step n-1-i; the last
	// reverse step holds the cotangent of `init` (and the summed cotangent of `ctx`).
	pick := cat(dip(lit(n-1), sym("~", "-")), sym("~", "at", ".", "~", "_"))
	if hasCtx {
		pick = cat(pick, sym(".", "_"))
	}
	bwd = cat(bwd, sym("^"), dip(iotaNodes(n), sym("~"), quot(pick), sym("'", "map")), lit(n-1), sym("at"))
	if hasCtx {
		bwd = cat(bwd, sym(".", ".", "~", "_"))
	} else {
		bwd = cat(bwd, sym(".", "_"))
	}
	t.addBwd(bwd...)
	return nil
}
