package lam

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// Target selects C99 CPU codegen or Apple Metal Shading Language (MSL) GPU compute shader codegen.
type Target int

const (
	TargetC Target = iota
	TargetMetal
)

// FlatCount returns the number of flat float32 ABI slots occupied by a Shape.
func FlatCount(s Shape) int {
	switch s.Kind {
	case KindFloat, KindInt, KindBool:
		return 1
	case KindPair:
		return FlatCount(*s.Left) + FlatCount(*s.Right)
	case KindArray:
		return s.ArrayLen * FlatCount(*s.Elem)
	default:
		return 0
	}
}

// FlattenValue serializes any Laminate data Value into flat float32 ABI slots.
//
// Kernel Buffer ABI Note: All kernel inputs and outputs (including KindInt and KindBool)
// cross the host/kernel buffer boundary (`in_buf` / `out_buf`) as IEEE-754 float32 slots.
// Inside compiled kernels, KindInt executes in 32-bit signed `int` registers, but integer
// values marshaled across the kernel boundary lose precision above 2^24 (16,777,216).
func FlattenValue(v Value, dst *[]float32) {
	switch v.Kind {
	case KindFloat:
		*dst = append(*dst, v.F32)
	case KindInt:
		*dst = append(*dst, float32(v.I32))
	case KindBool:
		if v.Bool {
			*dst = append(*dst, 1.0)
		} else {
			*dst = append(*dst, 0.0)
		}
	case KindPair:
		FlattenValue(*v.Left, dst)
		FlattenValue(*v.Right, dst)
	case KindArray:
		for _, el := range v.Elems {
			FlattenValue(el, dst)
		}
	}
}

// UnflattenValue reconstructs a Laminate data Value of the given Shape from flat float32 ABI slots.
func UnflattenValue(s Shape, src []float32, offset *int) Value {
	switch s.Kind {
	case KindFloat:
		v := src[*offset]
		*offset++
		return FloatVal(v)
	case KindInt:
		v := int32(math.Round(float64(src[*offset])))
		*offset++
		return IntVal(v)
	case KindBool:
		v := src[*offset] != 0.0
		*offset++
		return BoolVal(v)
	case KindPair:
		l := UnflattenValue(*s.Left, src, offset)
		r := UnflattenValue(*s.Right, src, offset)
		pv, _ := PairVal(l, r)
		return pv
	case KindArray:
		elems := make([]Value, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			elems[i] = UnflattenValue(*s.Elem, src, offset)
		}
		av, _ := ArrayVal(elems)
		return av
	}
	return FloatVal(0)
}

// SymVal is a compile-time symbolic value on the compiler's abstract stack.
// Notice that `pair`, `unpair`, `dup`, `swap`, `dip`, `curry`, `rotate`, and `slice` manipulate
// SymVal structures purely at compile time with ZERO runtime overhead.
type SymVal struct {
	Kind  Kind
	Shape Shape
	Expr  string // C/MSL SSA scalar expression for KindFloat, KindInt, KindBool
	Left  *SymVal
	Right *SymVal
	// KindQuot:
	Bound []SymVal
	Nodes []ast.Node
	// KindArray:
	Arr *SymArray
}

type SymArray struct {
	Len        int
	ElemShape  Shape
	IsComputed bool // true if produced by map/zip and not yet materialized
	ElemAt     func(c *compiler, idxExpr string) (SymVal, error)
	matBufName string // set once materialized in scope
}

type compiler struct {
	target Target
	dict   map[string][]ast.Node
	lines  []string
	indent int
	nextID int
	depth  int
}

func (c *compiler) fresh(prefix string) string {
	c.nextID++
	return fmt.Sprintf("%s_%d", prefix, c.nextID)
}

func (c *compiler) emit(format string, args ...any) {
	pad := strings.Repeat("    ", c.indent)
	c.lines = append(c.lines, pad+fmt.Sprintf(format, args...))
}

func (c *compiler) cType(k Kind) string {
	switch k {
	case KindFloat:
		return "float"
	case KindInt:
		return "int"
	case KindBool:
		return "bool"
	}
	return "float"
}

func (c *compiler) letScalar(k Kind, expr string) SymVal {
	v := c.fresh("v")
	c.emit("const %s %s = %s;", c.cType(k), v, expr)
	return SymVal{Kind: k, Shape: ScalarShape(k), Expr: v}
}

func fmtF32Literal(f float32) string {
	if math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) {
		return "0.0f"
	}
	s := strconv.FormatFloat(float64(f), 'g', 9, 32)
	if !strings.ContainsAny(s, ".eE") {
		s += ".0"
	}
	return s + "f"
}

// readFromImmutableBuf creates lazy leaf expressions against a read-only buffer (such as `in_buf`)
// without emitting eager `letScalar` loads for unused tuple components—critical for zero-copy
// multi-component stencil pulls like D3Q19 `shift3d` where each neighbor shift extracts 1 of 20 fields!
func (c *compiler) readFromImmutableBuf(bufExpr string, baseExpr string, s Shape) SymVal {
	switch s.Kind {
	case KindFloat:
		return SymVal{Kind: KindFloat, Shape: s, Expr: fmt.Sprintf("%s[%s]", bufExpr, baseExpr)}
	case KindInt:
		return SymVal{Kind: KindInt, Shape: s, Expr: fmt.Sprintf("((int)(%s[%s]))", bufExpr, baseExpr)}
	case KindBool:
		return SymVal{Kind: KindBool, Shape: s, Expr: fmt.Sprintf("(%s[%s] != 0.0f)", bufExpr, baseExpr)}
	case KindPair:
		l := c.readFromImmutableBuf(bufExpr, baseExpr, *s.Left)
		rOff := fmt.Sprintf("(%s + %d)", baseExpr, FlatCount(*s.Left))
		r := c.readFromImmutableBuf(bufExpr, rOff, *s.Right)
		return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
	case KindArray:
		stride := FlatCount(*s.Elem)
		elemShape := *s.Elem
		n := s.ArrayLen
		arr := &SymArray{
			Len:        n,
			ElemShape:  elemShape,
			IsComputed: false,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				baseVar := cc.letScalar(KindInt, fmt.Sprintf("(%s + (%s) * %d)", baseExpr, idxExpr, stride))
				return cc.readFromImmutableBuf(bufExpr, baseVar.Expr, elemShape), nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, Arr: arr}
	}
	return SymVal{}
}

func (c *compiler) readFromBuf(bufExpr string, baseExpr string, s Shape) SymVal {
	switch s.Kind {
	case KindFloat:
		return c.letScalar(KindFloat, fmt.Sprintf("%s[%s]", bufExpr, baseExpr))
	case KindInt:
		return c.letScalar(KindInt, fmt.Sprintf("((int)(%s[%s]))", bufExpr, baseExpr))
	case KindBool:
		return c.letScalar(KindBool, fmt.Sprintf("(%s[%s] != 0.0f)", bufExpr, baseExpr))
	case KindPair:
		l := c.readFromBuf(bufExpr, baseExpr, *s.Left)
		rOff := fmt.Sprintf("(%s + %d)", baseExpr, FlatCount(*s.Left))
		r := c.readFromBuf(bufExpr, rOff, *s.Right)
		return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
	case KindArray:
		stride := FlatCount(*s.Elem)
		elemShape := *s.Elem
		n := s.ArrayLen
		arr := &SymArray{
			Len:        n,
			ElemShape:  elemShape,
			IsComputed: false,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				off := fmt.Sprintf("(%s + (%s) * %d)", baseExpr, idxExpr, stride)
				return cc.readFromBuf(bufExpr, off, elemShape), nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, Arr: arr}
	}
	return SymVal{}
}

func (c *compiler) writeToBuf(bufExpr string, baseExpr string, v SymVal) error {
	switch v.Kind {
	case KindFloat:
		c.emit("%s[%s] = %s;", bufExpr, baseExpr, v.Expr)
	case KindInt:
		c.emit("%s[%s] = (float)(%s);", bufExpr, baseExpr, v.Expr)
	case KindBool:
		c.emit("%s[%s] = (%s) ? 1.0f : 0.0f;", bufExpr, baseExpr, v.Expr)
	case KindPair:
		if err := c.writeToBuf(bufExpr, baseExpr, *v.Left); err != nil {
			return err
		}
		rOff := fmt.Sprintf("(%s + %d)", baseExpr, FlatCount(v.Left.Shape))
		return c.writeToBuf(bufExpr, rOff, *v.Right)
	case KindArray:
		stride := FlatCount(v.Arr.ElemShape)
		idx := c.fresh("wi")
		c.emit("for (int %s = 0; %s < %d; %s++) {", idx, idx, v.Arr.Len, idx)
		c.indent++
		el, err := v.Arr.ElemAt(c, idx)
		if err != nil {
			return err
		}
		off := fmt.Sprintf("(%s + %s * %d)", baseExpr, idx, stride)
		if err := c.writeToBuf(bufExpr, off, el); err != nil {
			return err
		}
		c.indent--
		c.emit("}")
	}
	return nil
}

// materializeArray ensures a computed (map/zip) array is evaluated once into a local register/stack
// float buffer when consumed inside a kernel, preventing duplicate evaluation on slice/rotate/at/reduce.
func (c *compiler) materializeArray(v SymVal) (SymVal, error) {
	if v.Kind != KindArray || !v.Arr.IsComputed {
		return v, nil
	}
	n := v.Arr.Len
	elemShape := v.Arr.ElemShape
	stride := FlatCount(elemShape)
	if c.target == TargetMetal && n*stride > 64 {
		return v, nil
	}
	if c.target == TargetC && n*stride > 8192 {
		return v, nil
	}
	buf := c.fresh("arr")
	c.emit("float %s[%d];", buf, n*stride)
	idx := c.fresh("mi")
	c.emit("for (int %s = 0; %s < %d; %s++) {", idx, idx, n, idx)
	c.indent++
	el, err := v.Arr.ElemAt(c, idx)
	if err != nil {
		return SymVal{}, err
	}
	if err := c.writeToBuf(buf, fmt.Sprintf("(%s * %d)", idx, stride), el); err != nil {
		return SymVal{}, err
	}
	c.indent--
	c.emit("}")

	matArr := &SymArray{
		Len:        n,
		ElemShape:  elemShape,
		IsComputed: false,
		ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
			off := fmt.Sprintf("((%s) * %d)", idxExpr, stride)
			return cc.readFromBuf(buf, off, elemShape), nil
		},
	}
	return SymVal{Kind: KindArray, Shape: v.Shape, Arr: matArr}, nil
}

// materializeData recursively materializes any computed arrays inside pairs before capturing or branching.
func (c *compiler) materializeData(v SymVal) (SymVal, error) {
	if v.Kind == KindArray {
		return c.materializeArray(v)
	}
	if v.Kind == KindPair {
		l, err := c.materializeData(*v.Left)
		if err != nil {
			return SymVal{}, err
		}
		r, err := c.materializeData(*v.Right)
		if err != nil {
			return SymVal{}, err
		}
		return SymVal{Kind: KindPair, Shape: v.Shape, Left: &l, Right: &r}, nil
	}
	return v, nil
}

func flattenScalars(v SymVal, out *[]SymVal) {
	switch v.Kind {
	case KindFloat, KindInt, KindBool:
		*out = append(*out, v)
	case KindPair:
		flattenScalars(*v.Left, out)
		flattenScalars(*v.Right, out)
	}
}

func unflattenScalars(s Shape, vars []string, kinds []Kind, idx *int) SymVal {
	switch s.Kind {
	case KindFloat, KindInt, KindBool:
		v := SymVal{Kind: kinds[*idx], Shape: s, Expr: vars[*idx]}
		*idx++
		return v
	case KindPair:
		l := unflattenScalars(*s.Left, vars, kinds, idx)
		r := unflattenScalars(*s.Right, vars, kinds, idx)
		return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
	}
	return SymVal{}
}

type symStack struct {
	items []SymVal
}

func (s *symStack) push(v SymVal) { s.items = append(s.items, v) }
func (s *symStack) pop(op string) (SymVal, error) {
	if len(s.items) == 0 {
		return SymVal{}, fmt.Errorf("compile %s: stack underflow", op)
	}
	v := s.items[len(s.items)-1]
	s.items = s.items[:len(s.items)-1]
	return v, nil
}

func (c *compiler) asF32Expr(v SymVal) string {
	if v.Kind == KindFloat {
		return v.Expr
	}
	return fmt.Sprintf("((float)(%s))", v.Expr)
}

func (c *compiler) symSelect(condExpr string, tVal, fVal SymVal) (SymVal, error) {
	if (tVal.Kind == KindFloat || tVal.Kind == KindInt) && (fVal.Kind == KindFloat || fVal.Kind == KindInt) {
		if tVal.Kind == KindInt && fVal.Kind == KindInt {
			return c.letScalar(KindInt, fmt.Sprintf("((%s) ? (%s) : (%s))", condExpr, tVal.Expr, fVal.Expr)), nil
		}
		return c.letScalar(KindFloat, fmt.Sprintf("((%s) ? %s : %s)", condExpr, c.asF32Expr(tVal), c.asF32Expr(fVal))), nil
	}
	if !tVal.Shape.Equal(fVal.Shape) {
		return SymVal{}, fmt.Errorf("compile select: mismatched shapes %s vs %s", tVal.Shape.String(), fVal.Shape.String())
	}
	switch tVal.Kind {
	case KindBool:
		return c.letScalar(KindBool, fmt.Sprintf("((%s) ? (%s) : (%s))", condExpr, tVal.Expr, fVal.Expr)), nil
	case KindPair:
		l, err := c.symSelect(condExpr, *tVal.Left, *fVal.Left)
		if err != nil {
			return SymVal{}, err
		}
		r, err := c.symSelect(condExpr, *tVal.Right, *fVal.Right)
		if err != nil {
			return SymVal{}, err
		}
		return SymVal{Kind: KindPair, Shape: tVal.Shape, Left: &l, Right: &r}, nil
	default:
		return SymVal{}, fmt.Errorf("compile select: unsupported shape %s", tVal.Shape.String())
	}
}

func (c *compiler) execQuot(st *symStack, q SymVal) error {
	for _, b := range q.Bound {
		st.push(b)
	}
	return c.evalSeq(st, q.Nodes)
}

func (c *compiler) evalSeq(st *symStack, nodes []ast.Node) error {
	if c.depth > 256 {
		return fmt.Errorf("compile depth exceeded (possible cycle)")
	}
	c.depth++
	defer func() { c.depth-- }()

	for _, n := range nodes {
		if n.IsQuot {
			st.push(SymVal{Kind: KindQuot, Nodes: n.Items})
			continue
		}
		switch n.Atom {
		case ast.AtomInt:
			st.push(SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: strconv.FormatInt(n.Int, 10)})
		case ast.AtomFloat:
			st.push(SymVal{Kind: KindFloat, Shape: ScalarShape(KindFloat), Expr: fmtF32Literal(float32(n.Float))})
		case ast.AtomBool:
			bStr := "false"
			if n.Bool {
				bStr = "true"
			}
			st.push(SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: bStr})
		case ast.AtomSym:
			if err := c.evalWord(st, n.Sym); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unsupported literal in Laminate compiler")
		}
	}
	return nil
}

func (c *compiler) evalWord(st *symStack, name string) error {
	if body, ok := c.dict[name]; ok {
		return c.evalSeq(st, body)
	}
	switch name {
	case "^":
		v, err := st.pop(name)
		if err != nil {
			return err
		}
		// Materialize computed arrays before duplicating so they are not computed twice.
		if v.Kind != KindQuot {
			v, err = c.materializeData(v)
			if err != nil {
				return err
			}
		}
		st.push(v)
		st.push(v)
		return nil
	case "_":
		_, err := st.pop(name)
		return err
	case "~":
		b, err := st.pop(name)
		if err != nil {
			return err
		}
		a, err := st.pop(name)
		if err != nil {
			return err
		}
		st.push(b)
		st.push(a)
		return nil
	case `\`:
		q, err := st.pop(name)
		if err != nil {
			return err
		}
		if q.Kind != KindQuot {
			return fmt.Errorf("%s: expected quotation", name)
		}
		x, err := st.pop(name)
		if err != nil {
			return err
		}
		if err := c.execQuot(st, q); err != nil {
			return err
		}
		st.push(x)
		return nil

	case ",":
		b, err := st.pop(name)
		if err != nil {
			return err
		}
		a, err := st.pop(name)
		if err != nil {
			return err
		}
		if a.Kind == KindQuot || b.Kind == KindQuot {
			return fmt.Errorf("%s: cannot pack quotation", name)
		}
		la, rb := a, b
		st.push(SymVal{Kind: KindPair, Shape: PairShape(a.Shape, b.Shape), Left: &la, Right: &rb})
		return nil
	case ".":
		p, err := st.pop(name)
		if err != nil {
			return err
		}
		if p.Kind != KindPair {
			return fmt.Errorf("%s: expected pair, got %s", name, p.Shape.String())
		}
		st.push(*p.Left)
		st.push(*p.Right)
		return nil

	case "i":
		q, err := st.pop("i")
		if err != nil {
			return err
		}
		if q.Kind != KindQuot {
			return fmt.Errorf("i: expected quotation")
		}
		return c.execQuot(st, q)
	case "'":
		q, err := st.pop(name)
		if err != nil {
			return err
		}
		if q.Kind != KindQuot {
			return fmt.Errorf("%s: expected quotation", name)
		}
		x, err := st.pop(name)
		if err != nil {
			return err
		}
		if x.Kind == KindQuot {
			return fmt.Errorf("%s: cannot capture quotation", name)
		}
		x, err = c.materializeData(x)
		if err != nil {
			return err
		}
		bound := make([]SymVal, 0, len(q.Bound)+1)
		bound = append(bound, x)
		bound = append(bound, q.Bound...)
		st.push(SymVal{Kind: KindQuot, Bound: bound, Nodes: q.Nodes})
		return nil

	case "+", "-", "*":
		b, err := st.pop(name)
		if err != nil {
			return err
		}
		a, err := st.pop(name)
		if err != nil {
			return err
		}
		if a.Kind == KindInt && b.Kind == KindInt {
			if av, err1 := strconv.Atoi(a.Expr); err1 == nil {
				if bv, err2 := strconv.Atoi(b.Expr); err2 == nil {
					var rv int
					switch name {
					case "+":
						rv = av + bv
					case "-":
						rv = av - bv
					case "*":
						rv = av * bv
					}
					st.push(SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: strconv.Itoa(rv)})
					return nil
				}
			}
			st.push(c.letScalar(KindInt, fmt.Sprintf("((%s) %s (%s))", a.Expr, name, b.Expr)))
			return nil
		}
		st.push(c.letScalar(KindFloat, fmt.Sprintf("(%s %s %s)", c.asF32Expr(a), name, c.asF32Expr(b))))
		return nil
	case "/":
		b, err := st.pop("/")
		if err != nil {
			return err
		}
		a, err := st.pop("/")
		if err != nil {
			return err
		}
		if (a.Kind != KindFloat && a.Kind != KindInt) || (b.Kind != KindFloat && b.Kind != KindInt) {
			return fmt.Errorf("/: expected numeric operands, got %s and %s", a.Shape.String(), b.Shape.String())
		}
		if a.Kind == KindInt && b.Kind == KindInt {
			st.push(c.letScalar(KindInt, fmt.Sprintf("euclid_div(%s, %s)", a.Expr, b.Expr)))
			return nil
		}
		if c.target == TargetC {
			st.push(c.letScalar(KindFloat, fmt.Sprintf("lam_fdiv(%s, %s)", c.asF32Expr(a), c.asF32Expr(b))))
			return nil
		}
		st.push(c.letScalar(KindFloat, fmt.Sprintf("(%s / %s)", c.asF32Expr(a), c.asF32Expr(b))))
		return nil
	case "%":
		b, err := st.pop("%")
		if err != nil {
			return err
		}
		a, err := st.pop("%")
		if err != nil {
			return err
		}
		if a.Kind != KindInt || b.Kind != KindInt {
			return fmt.Errorf("%%: expected i32 operands, got %s and %s", a.Shape.String(), b.Shape.String())
		}
		st.push(c.letScalar(KindInt, fmt.Sprintf("euclid_mod(%s, %s)", a.Expr, b.Expr)))
		return nil

	case "sin", "cos", "exp":
		x, err := st.pop(name)
		if err != nil {
			return err
		}
		if x.Kind != KindFloat && x.Kind != KindInt {
			return fmt.Errorf("%s: expected numeric operand, got %s", name, x.Shape.String())
		}
		fn := name + "f"
		if c.target == TargetMetal {
			fn = name
		}
		st.push(c.letScalar(KindFloat, fmt.Sprintf("%s(%s)", fn, c.asF32Expr(x))))
		return nil
	case "sqrt":
		x, err := st.pop("sqrt")
		if err != nil {
			return err
		}
		if x.Kind != KindFloat && x.Kind != KindInt {
			return fmt.Errorf("sqrt: expected numeric operand, got %s", x.Shape.String())
		}
		if c.target == TargetC {
			st.push(c.letScalar(KindFloat, fmt.Sprintf("lam_sqrt(%s)", c.asF32Expr(x))))
			return nil
		}
		st.push(c.letScalar(KindFloat, fmt.Sprintf("sqrt(max(0.0f, %s))", c.asF32Expr(x))))
		return nil

	case "=", "<", ">":
		b, err := st.pop(name)
		if err != nil {
			return err
		}
		a, err := st.pop(name)
		if err != nil {
			return err
		}
		op := name
		if op == "=" {
			op = "=="
		}
		if a.Kind == KindBool && b.Kind == KindBool {
			st.push(c.letScalar(KindBool, fmt.Sprintf("((%s) %s (%s))", a.Expr, op, b.Expr)))
			return nil
		}
		if a.Kind == KindInt && b.Kind == KindInt {
			st.push(c.letScalar(KindBool, fmt.Sprintf("((%s) %s (%s))", a.Expr, op, b.Expr)))
			return nil
		}
		st.push(c.letScalar(KindBool, fmt.Sprintf("(%s %s %s)", c.asF32Expr(a), op, c.asF32Expr(b))))
		return nil

	case "select":
		fVal, err := st.pop("select")
		if err != nil {
			return err
		}
		tVal, err := st.pop("select")
		if err != nil {
			return err
		}
		cond, err := st.pop("select")
		if err != nil {
			return err
		}
		res, err := c.symSelect(cond.Expr, tVal, fVal)
		if err != nil {
			return err
		}
		st.push(res)
		return nil

	case "not":
		b, err := st.pop("not")
		if err != nil {
			return err
		}
		st.push(c.letScalar(KindBool, fmt.Sprintf("(!(%s))", b.Expr)))
		return nil
	case "and":
		b, err := st.pop("and")
		if err != nil {
			return err
		}
		a, err := st.pop("and")
		if err != nil {
			return err
		}
		st.push(c.letScalar(KindBool, fmt.Sprintf("((%s) && (%s))", a.Expr, b.Expr)))
		return nil
	case "or":
		b, err := st.pop("or")
		if err != nil {
			return err
		}
		a, err := st.pop("or")
		if err != nil {
			return err
		}
		st.push(c.letScalar(KindBool, fmt.Sprintf("((%s) || (%s))", a.Expr, b.Expr)))
		return nil

	case "branch":
		fQ, err := st.pop("branch")
		if err != nil {
			return err
		}
		tQ, err := st.pop("branch")
		if err != nil {
			return err
		}
		cond, err := st.pop("branch")
		if err != nil {
			return err
		}
		// Materialize existing stack items before splitting into two arms.
		for i := range st.items {
			if st.items[i].Kind != KindQuot {
				st.items[i], err = c.materializeData(st.items[i])
				if err != nil {
					return err
				}
			}
		}
		tSt := &symStack{items: append([]SymVal(nil), st.items...)}
		fSt := &symStack{items: append([]SymVal(nil), st.items...)}

		savedLines := c.lines
		c.lines = nil
		c.indent++
		if err := c.execQuot(tSt, tQ); err != nil {
			return err
		}
		tLines := c.lines

		c.lines = nil
		if err := c.execQuot(fSt, fQ); err != nil {
			return err
		}
		fLines := c.lines
		c.indent--
		c.lines = savedLines

		if len(tSt.items) != len(fSt.items) {
			return fmt.Errorf("branch: stack height mismatch %d vs %d", len(tSt.items), len(fSt.items))
		}
		// Merge resulting stack items recursively, creating phi variables only for modified scalars
		// and passing untouched arrays (including arrays nested inside pairs) straight through.
		var outItems []SymVal
		var tAssigns, fAssigns []string
		var mergeSym func(tv, fv SymVal) (SymVal, error)
		mergeSym = func(tv, fv SymVal) (SymVal, error) {
			if tv.Kind == KindQuot || fv.Kind == KindQuot {
				return SymVal{}, fmt.Errorf("branch: quotation cannot cross branch boundary")
			}
			if (tv.Kind == KindFloat || tv.Kind == KindInt) && (fv.Kind == KindFloat || fv.Kind == KindInt) && tv.Kind != fv.Kind {
				pv := c.fresh("phi")
				c.emit("float %s;", pv)
				tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pv, c.asF32Expr(tv)))
				fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pv, c.asF32Expr(fv)))
				return SymVal{Kind: KindFloat, Shape: ScalarShape(KindFloat), Expr: pv}, nil
			}
			if !tv.Shape.Equal(fv.Shape) {
				return SymVal{}, fmt.Errorf("branch: shape mismatch %s vs %s", tv.Shape.String(), fv.Shape.String())
			}
			switch tv.Kind {
			case KindArray:
				if tv.Arr == fv.Arr {
					return tv, nil
				}
				// Each arm fills a shared buffer with its own array; the result reads from that buffer.
				stride := FlatCount(tv.Arr.ElemShape)
				buf := c.fresh("phiarr")
				c.emit("float %s[%d];", buf, tv.Arr.Len*stride)
				fill := func(v SymVal) ([]string, error) {
					saved, savedIndent := c.lines, c.indent
					c.lines, c.indent = nil, 0
					err := c.writeToBuf(buf, "0", v)
					lines := c.lines
					c.lines, c.indent = saved, savedIndent
					return lines, err
				}
				tl, err := fill(tv)
				if err != nil {
					return SymVal{}, err
				}
				fl, err := fill(fv)
				if err != nil {
					return SymVal{}, err
				}
				tAssigns = append(tAssigns, tl...)
				fAssigns = append(fAssigns, fl...)
				return c.readFromBuf(buf, "0", tv.Shape), nil
			case KindPair:
				l, err := mergeSym(*tv.Left, *fv.Left)
				if err != nil {
					return SymVal{}, err
				}
				r, err := mergeSym(*tv.Right, *fv.Right)
				if err != nil {
					return SymVal{}, err
				}
				return SymVal{Kind: KindPair, Shape: PairShape(l.Shape, r.Shape), Left: &l, Right: &r}, nil
			default:
				if tv.Kind == fv.Kind && tv.Expr == fv.Expr {
					return tv, nil
				}
				pv := c.fresh("phi")
				c.emit("%s %s;", c.cType(tv.Kind), pv)
				tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pv, tv.Expr))
				fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pv, fv.Expr))
				return SymVal{Kind: tv.Kind, Shape: tv.Shape, Expr: pv}, nil
			}
		}
		for i := range tSt.items {
			mv, err := mergeSym(tSt.items[i], fSt.items[i])
			if err != nil {
				return err
			}
			outItems = append(outItems, mv)
		}
		c.emit("if (%s) {", cond.Expr)
		c.lines = append(c.lines, tLines...)
		c.indent++
		for _, asgn := range tAssigns {
			c.emit("%s", asgn)
		}
		c.indent--
		c.emit("} else {")
		c.lines = append(c.lines, fLines...)
		c.indent++
		for _, asgn := range fAssigns {
			c.emit("%s", asgn)
		}
		c.indent--
		c.emit("}")
		st.items = outItems
		return nil

	case "map":
		q, err := st.pop("map")
		if err != nil {
			return err
		}
		arrV, err := st.pop("map")
		if err != nil {
			return err
		}
		if arrV.Kind != KindArray {
			return fmt.Errorf("map: expected array")
		}
		srcArr := arrV.Arr
		// Probe element shape on dummy index without committing emitted lines yet, to infer output ElemShape!
		savedLines := c.lines
		savedID := c.nextID
		probeEl, err := srcArr.ElemAt(c, "0")
		if err != nil {
			return err
		}
		pSt := &symStack{items: []SymVal{probeEl}}
		if err := c.execQuot(pSt, q); err != nil {
			return err
		}
		if len(pSt.items) != 1 || pSt.items[0].Kind == KindQuot {
			return fmt.Errorf("map: quotation must map (elem -- elem')")
		}
		outElemShape := pSt.items[0].Shape
		c.lines = savedLines
		c.nextID = savedID

		mapped := &SymArray{
			Len:        srcArr.Len,
			ElemShape:  outElemShape,
			IsComputed: true,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				el, err := srcArr.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				sub := &symStack{items: []SymVal{el}}
				if err := cc.execQuot(sub, q); err != nil {
					return SymVal{}, err
				}
				return sub.items[0], nil
			},
		}
		st.push(SymVal{Kind: KindArray, Shape: ArrayShape(srcArr.Len, outElemShape), Arr: mapped})
		return nil

	case "zip":
		q, err := st.pop("zip")
		if err != nil {
			return err
		}
		bV, err := st.pop("zip")
		if err != nil {
			return err
		}
		aV, err := st.pop("zip")
		if err != nil {
			return err
		}
		if aV.Kind != KindArray || bV.Kind != KindArray || aV.Arr.Len != bV.Arr.Len {
			return fmt.Errorf("zip: expected two equal-length arrays")
		}
		srcA, srcB := aV.Arr, bV.Arr
		savedLines := c.lines
		savedID := c.nextID
		pA, err := srcA.ElemAt(c, "0")
		if err != nil {
			return err
		}
		pB, err := srcB.ElemAt(c, "0")
		if err != nil {
			return err
		}
		pSt := &symStack{items: []SymVal{pA, pB}}
		if err := c.execQuot(pSt, q); err != nil {
			return err
		}
		if len(pSt.items) != 1 || pSt.items[0].Kind == KindQuot {
			return fmt.Errorf("zip: quotation must map (a b -- c)")
		}
		outElemShape := pSt.items[0].Shape
		c.lines = savedLines
		c.nextID = savedID

		zipped := &SymArray{
			Len:        srcA.Len,
			ElemShape:  outElemShape,
			IsComputed: true,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				ea, err := srcA.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				eb, err := srcB.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				sub := &symStack{items: []SymVal{ea, eb}}
				if err := cc.execQuot(sub, q); err != nil {
					return SymVal{}, err
				}
				return sub.items[0], nil
			},
		}
		st.push(SymVal{Kind: KindArray, Shape: ArrayShape(srcA.Len, outElemShape), Arr: zipped})
		return nil

	case "reduce":
		op, err := st.pop("reduce")
		if err != nil {
			return err
		}
		acc, err := st.pop("reduce")
		if err != nil {
			return err
		}
		arrV, err := st.pop("reduce")
		if err != nil {
			return err
		}
		if arrV.Kind != KindArray || acc.Kind == KindQuot {
			return fmt.Errorf("reduce: invalid operands")
		}
		if shapeHasArray(acc.Shape) {
			stride := FlatCount(acc.Shape)
			accBuf := c.fresh("accbuf")
			c.emit("float %s[%d];", accBuf, stride)
			if err := c.writeToBuf(accBuf, "0", acc); err != nil {
				return err
			}
			loopIdx := c.fresh("ri")
			c.emit("for (int %s = 0; %s < %d; %s++) {", loopIdx, loopIdx, arrV.Arr.Len, loopIdx)
			c.indent++
			accSym := c.readFromBuf(accBuf, "0", acc.Shape)
			el, err := arrV.Arr.ElemAt(c, loopIdx)
			if err != nil {
				return err
			}
			sub := &symStack{items: []SymVal{accSym, el}}
			if err := c.execQuot(sub, op); err != nil {
				return err
			}
			if len(sub.items) != 1 || !sub.items[0].Shape.Equal(acc.Shape) {
				return fmt.Errorf("reduce: step must preserve accumulator shape %s", acc.Shape.String())
			}
			nextBuf := c.fresh("accnext")
			c.emit("float %s[%d];", nextBuf, stride)
			if err := c.writeToBuf(nextBuf, "0", sub.items[0]); err != nil {
				return err
			}
			cpIdx := c.fresh("ci")
			c.emit("for (int %s = 0; %s < %d; %s++) { %s[%s] = %s[%s]; }",
				cpIdx, cpIdx, stride, cpIdx, accBuf, cpIdx, nextBuf, cpIdx)
			c.indent--
			c.emit("}")
			st.push(c.readFromBuf(accBuf, "0", acc.Shape))
			return nil
		}
		var initLeaves []SymVal
		flattenScalars(acc, &initLeaves)
		accVars := make([]string, len(initLeaves))
		accKinds := make([]Kind, len(initLeaves))
		for i, lf := range initLeaves {
			av := c.fresh("acc")
			c.emit("%s %s = %s;", c.cType(lf.Kind), av, lf.Expr)
			accVars[i] = av
			accKinds[i] = lf.Kind
		}
		idx0 := 0
		accSym := unflattenScalars(acc.Shape, accVars, accKinds, &idx0)

		loopIdx := c.fresh("ri")
		c.emit("for (int %s = 0; %s < %d; %s++) {", loopIdx, loopIdx, arrV.Arr.Len, loopIdx)
		c.indent++
		el, err := arrV.Arr.ElemAt(c, loopIdx)
		if err != nil {
			return err
		}
		sub := &symStack{items: []SymVal{accSym, el}}
		if err := c.execQuot(sub, op); err != nil {
			return err
		}
		if len(sub.items) != 1 || !sub.items[0].Shape.Equal(acc.Shape) {
			return fmt.Errorf("reduce: step must preserve accumulator shape %s", acc.Shape.String())
		}
		var nextLeaves []SymVal
		flattenScalars(sub.items[0], &nextLeaves)
		nextTemps := make([]string, len(accVars))
		for i := range accVars {
			tmp := c.fresh("next")
			c.emit("const %s %s = %s;", c.cType(accKinds[i]), tmp, nextLeaves[i].Expr)
			nextTemps[i] = tmp
		}
		for i, av := range accVars {
			c.emit("%s = %s;", av, nextTemps[i])
		}
		c.indent--
		c.emit("}")
		st.push(accSym)
		return nil

	case "rotate":
		kV, err := st.pop("rotate")
		if err != nil {
			return err
		}
		arrV, err := st.pop("rotate")
		if err != nil {
			return err
		}
		if arrV.Kind != KindArray || kV.Kind != KindInt {
			return fmt.Errorf("rotate: expected (array int)")
		}
		arrV, err = c.materializeArray(arrV)
		if err != nil {
			return err
		}
		src := arrV.Arr
		n := src.Len
		rot := &SymArray{
			Len:        n,
			ElemShape:  src.ElemShape,
			IsComputed: false,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				rIdx := fmt.Sprintf("euclid_mod((%s) + (%s), %d)", idxExpr, kV.Expr, n)
				return src.ElemAt(cc, rIdx)
			},
		}
		st.push(SymVal{Kind: KindArray, Shape: arrV.Shape, Arr: rot})
		return nil

	case "shift3d":
		dV, err := st.pop("shift3d")
		if err != nil {
			return err
		}
		dimV, err := st.pop("shift3d")
		if err != nil {
			return err
		}
		arrV, err := st.pop("shift3d")
		if err != nil {
			return err
		}
		if arrV.Kind != KindArray {
			return fmt.Errorf("shift3d: expected array")
		}
		unpackSymI3 := func(v SymVal, label string) (string, string, string, error) {
			if v.Kind != KindPair || v.Left.Kind != KindInt || v.Right.Kind != KindPair ||
				v.Right.Left.Kind != KindInt || v.Right.Right.Kind != KindInt {
				return "", "", "", fmt.Errorf("shift3d: %s must be (i32, (i32, i32)), got %s", label, v.Shape.String())
			}
			return v.Left.Expr, v.Right.Left.Expr, v.Right.Right.Expr, nil
		}
		nxE, nyE, nzE, err := unpackSymI3(dimV, "dims")
		if err != nil {
			return err
		}
		dxE, dyE, dzE, err := unpackSymI3(dV, "delta")
		if err != nil {
			return err
		}
		// Validate compile-time dimensions when known
		nxC, errX := strconv.Atoi(nxE)
		nyC, errY := strconv.Atoi(nyE)
		nzC, errZ := strconv.Atoi(nzE)
		if errX == nil && errY == nil && errZ == nil {
			if nxC <= 0 || nyC <= 0 || nzC <= 0 || nxC*nyC*nzC != arrV.Arr.Len {
				return fmt.Errorf("shift3d: dims (%d, %d, %d) != array length %d", nxC, nyC, nzC, arrV.Arr.Len)
			}
		}
		arrV, err = c.materializeArray(arrV)
		if err != nil {
			return err
		}
		src := arrV.Arr
		sh3 := &SymArray{
			Len:        src.Len,
			ElemShape:  src.ElemShape,
			IsComputed: false,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				idxVar := cc.letScalar(KindInt, idxExpr)
				izExpr := fmt.Sprintf("((%s) %% (%s))", idxVar.Expr, nzE)
				iyExpr := fmt.Sprintf("(((%s) / (%s)) %% (%s))", idxVar.Expr, nzE, nyE)
				ixExpr := fmt.Sprintf("((%s) / ((%s) * (%s)))", idxVar.Expr, nyE, nzE)

				szExpr := izExpr
				if dzE != "0" {
					szExpr = fmt.Sprintf("euclid_mod(%s + (%s), %s)", izExpr, dzE, nzE)
				}
				syExpr := iyExpr
				if dyE != "0" {
					syExpr = fmt.Sprintf("euclid_mod(%s + (%s), %s)", iyExpr, dyE, nyE)
				}
				sxExpr := ixExpr
				if dxE != "0" {
					sxExpr = fmt.Sprintf("euclid_mod(%s + (%s), %s)", ixExpr, dxE, nxE)
				}
				sIdx := cc.letScalar(KindInt, fmt.Sprintf("(((%s) * (%s) + (%s)) * (%s) + (%s))", sxExpr, nyE, syExpr, nzE, szExpr))
				return src.ElemAt(cc, sIdx.Expr)
			},
		}
		st.push(SymVal{Kind: KindArray, Shape: arrV.Shape, Arr: sh3})
		return nil

	case "slice":
		dropEndV, err := st.pop("slice")
		if err != nil {
			return err
		}
		startV, err := st.pop("slice")
		if err != nil {
			return err
		}
		arrV, err := st.pop("slice")
		if err != nil {
			return err
		}
		start, err1 := strconv.Atoi(startV.Expr)
		dropEnd, err2 := strconv.Atoi(dropEndV.Expr)
		if err1 != nil || err2 != nil {
			return fmt.Errorf("slice: start and drop_end must be compile-time integer constants for static GPU shapes")
		}
		arrV, err = c.materializeArray(arrV)
		if err != nil {
			return err
		}
		src := arrV.Arr
		newLen := src.Len - start - dropEnd
		if start < 0 || dropEnd < 0 || newLen <= 0 {
			return fmt.Errorf("slice: invalid bounds start=%d drop_end=%d for len=%d", start, dropEnd, src.Len)
		}
		sl := &SymArray{
			Len:        newLen,
			ElemShape:  src.ElemShape,
			IsComputed: false,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				sIdx := fmt.Sprintf("((%s) + %d)", idxExpr, start)
				return src.ElemAt(cc, sIdx)
			},
		}
		st.push(SymVal{Kind: KindArray, Shape: ArrayShape(newLen, src.ElemShape), Arr: sl})
		return nil

	case "at":
		idxV, err := st.pop("at")
		if err != nil {
			return err
		}
		arrV, err := st.pop("at")
		if err != nil {
			return err
		}
		if arrV.Kind != KindArray || idxV.Kind != KindInt {
			return fmt.Errorf("at: expected (array int)")
		}
		var checkedIdx SymVal
		if c.target == TargetC {
			checkedIdx = c.letScalar(KindInt, fmt.Sprintf("lam_check_at(%s, %d)", idxV.Expr, arrV.Arr.Len))
		} else {
			checkedIdx = c.letScalar(KindInt, fmt.Sprintf("lam_clamp_at(%s, %d)", idxV.Expr, arrV.Arr.Len))
		}
		el, err := arrV.Arr.ElemAt(c, checkedIdx.Expr)
		if err != nil {
			return err
		}
		st.push(el)
		return nil

	case "iota":
		nV, err := st.pop("iota")
		if err != nil {
			return err
		}
		n, err := strconv.Atoi(nV.Expr)
		if nV.Kind != KindInt || err != nil || n < 1 {
			return fmt.Errorf("iota: length must be a positive compile-time integer constant")
		}
		idxArr := &SymArray{
			Len:        n,
			ElemShape:  ScalarShape(KindInt),
			IsComputed: false,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				return SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: fmt.Sprintf("(%s)", idxExpr)}, nil
			},
		}
		st.push(SymVal{Kind: KindArray, Shape: ArrayShape(n, ScalarShape(KindInt)), Arr: idxArr})
		return nil

	case "scan":
		op, err := st.pop("scan")
		if err != nil {
			return err
		}
		acc, err := st.pop("scan")
		if err != nil {
			return err
		}
		arrV, err := st.pop("scan")
		if err != nil {
			return err
		}
		if arrV.Kind != KindArray || acc.Kind == KindQuot {
			return fmt.Errorf("scan: invalid operands")
		}
		// Every step's result is stored in outBuf. A scalar/tuple accumulator runs in typed
		// locals (as in reduce), so an i32 accumulator stays exact; one holding arrays runs in accBuf.
		n := arrV.Arr.Len
		accShape := acc.Shape
		stride := FlatCount(accShape)
		outBuf := c.fresh("scanout")
		c.emit("float %s[%d];", outBuf, n*stride)
		viaBuf := shapeHasArray(accShape)
		var accBuf string
		var accVars []string
		var accKinds []Kind
		var accSym SymVal
		if viaBuf {
			accBuf = c.fresh("scanacc")
			c.emit("float %s[%d];", accBuf, stride)
			if err := c.writeToBuf(accBuf, "0", acc); err != nil {
				return err
			}
		} else {
			var initLeaves []SymVal
			flattenScalars(acc, &initLeaves)
			accVars = make([]string, len(initLeaves))
			accKinds = make([]Kind, len(initLeaves))
			for i, lf := range initLeaves {
				av := c.fresh("sacc")
				c.emit("%s %s = %s;", c.cType(lf.Kind), av, lf.Expr)
				accVars[i] = av
				accKinds[i] = lf.Kind
			}
			idx0 := 0
			accSym = unflattenScalars(accShape, accVars, accKinds, &idx0)
		}
		loopIdx := c.fresh("si")
		c.emit("for (int %s = 0; %s < %d; %s++) {", loopIdx, loopIdx, n, loopIdx)
		c.indent++
		if viaBuf {
			accSym = c.readFromBuf(accBuf, "0", accShape)
		}
		el, err := arrV.Arr.ElemAt(c, loopIdx)
		if err != nil {
			return err
		}
		sub := &symStack{items: []SymVal{accSym, el}}
		if err := c.execQuot(sub, op); err != nil {
			return err
		}
		if len(sub.items) != 1 || !sub.items[0].Shape.Equal(accShape) {
			return fmt.Errorf("scan: step must preserve accumulator shape %s", accShape.String())
		}
		if viaBuf {
			if err := c.writeToBuf(outBuf, fmt.Sprintf("(%s * %d)", loopIdx, stride), sub.items[0]); err != nil {
				return err
			}
			cpIdx := c.fresh("ci")
			c.emit("for (int %s = 0; %s < %d; %s++) { %s[%s] = %s[%s * %d + %s]; }",
				cpIdx, cpIdx, stride, cpIdx, accBuf, cpIdx, outBuf, loopIdx, stride, cpIdx)
		} else {
			var nextLeaves []SymVal
			flattenScalars(sub.items[0], &nextLeaves)
			nextTemps := make([]string, len(accVars))
			for i := range accVars {
				tmp := c.fresh("snext")
				c.emit("const %s %s = %s;", c.cType(accKinds[i]), tmp, nextLeaves[i].Expr)
				nextTemps[i] = tmp
			}
			for i, av := range accVars {
				c.emit("%s = %s;", av, nextTemps[i])
			}
			if err := c.writeToBuf(outBuf, fmt.Sprintf("(%s * %d)", loopIdx, stride), accSym); err != nil {
				return err
			}
		}
		c.indent--
		c.emit("}")
		scanArr := &SymArray{
			Len:       n,
			ElemShape: accShape,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				return cc.readFromBuf(outBuf, fmt.Sprintf("((%s) * %d)", idxExpr, stride), accShape), nil
			},
		}
		st.push(SymVal{Kind: KindArray, Shape: ArrayShape(n, accShape), Arr: scanArr})
		return nil

	case "length":
		arrV, err := st.pop("length")
		if err != nil {
			return err
		}
		if arrV.Kind != KindArray {
			return fmt.Errorf("length: expected array")
		}
		st.push(SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: strconv.Itoa(arrV.Arr.Len)})
		return nil

	default:
		return fmt.Errorf("compile: unknown word %q", name)
	}
}

// CompiledKernel holds generated C99 or Metal MSL source and ABI metadata for an entrypoint.
type CompiledKernel struct {
	Target      Target
	Source      string
	InShapes    []Shape
	OutShape    Shape
	InFloats    int
	OutFloats   int
	GridThreads int // N if parallel top-level array output, else 1
}

const cRuntimeHelpers = `
static inline void lam_trap(const char* msg) {
    fprintf(stderr, "lam runtime error: %s\n", msg);
    fflush(stderr);
    _Exit(3);
}
static inline int euclid_div(int a, int b) {
    if (__builtin_expect(b == 0, 0)) lam_trap("/: integer division by zero");
    if (__builtin_expect(a == INT32_MIN && b == -1, 0)) return INT32_MIN;
    int q = a / b;
    int r = a % b;
    if (r < 0) { if (b > 0) q--; else q++; }
    return q;
}
static inline int euclid_mod(int a, int b) {
    if (__builtin_expect(b == 0, 0)) lam_trap("%: modulo by zero");
    if (__builtin_expect(a == INT32_MIN && b == -1, 0)) return 0;
    int r = a % b;
    if (r < 0) { if (b > 0) r += b; else r -= b; }
    return r;
}
static inline float lam_fdiv(float a, float b) {
    if (__builtin_expect(b == 0.0f, 0)) lam_trap("/: float division by zero");
    return a / b;
}
static inline float lam_sqrt(float x) {
    if (__builtin_expect(x < -1e-6f, 0)) lam_trap("sqrt: negative argument");
    return sqrtf(x < 0.0f ? 0.0f : x);
}
static inline int lam_check_at(int idx, int len) {
    if (__builtin_expect(idx < 0 || idx >= len, 0)) lam_trap("at: index out of bounds");
    return idx;
}
`

const metalRuntimeHelpers = `
inline int euclid_div(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return -2147483647 - 1;
    int q = a / b;
    int r = a % b;
    if (r < 0) { if (b > 0) q--; else q++; }
    return q;
}
inline int euclid_mod(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return 0;
    int r = a % b;
    if (r < 0) { if (b > 0) r += b; else r -= b; }
    return r;
}
inline int lam_clamp_at(int idx, int len) {
    return idx < 0 ? 0 : (idx >= len ? len - 1 : idx);
}
`

// CompileEntry compiles a Laminate sequence (or milestone solution) specialized for `inShapes`
// into zero-allocation C99 or Apple Metal Shading Language (MSL).
func CompileEntry(corpus *ast.Corpus, body []ast.Node, inShapes []Shape, target Target) (*CompiledKernel, error) {
	return CompileEntryNamed(corpus, body, inShapes, target, "lam_kernel", true)
}

// CompileEntryNamed compiles a Laminate sequence into C99 or Metal MSL under a custom function name
// `fnName`, optionally omitting header/helper preambles so multiple stages can be linked into one library.
func CompileEntryNamed(corpus *ast.Corpus, body []ast.Node, inShapes []Shape, target Target, fnName string, includePreamble bool) (*CompiledKernel, error) {
	if fnName == "" {
		fnName = "lam_kernel"
	}
	dict := make(map[string][]ast.Node)
	if corpus != nil {
		for _, w := range corpus.Dict {
			dict[w.Name] = w.Body
		}
	}
	comp := &compiler{
		target: target,
		dict:   dict,
		indent: 1,
	}

	st := &symStack{}
	inOffset := 0
	for _, sh := range inShapes {
		sym := comp.readFromImmutableBuf("in_buf", strconv.Itoa(inOffset), sh)
		st.push(sym)
		inOffset += FlatCount(sh)
	}

	if err := comp.evalSeq(st, body); err != nil {
		return nil, err
	}
	if len(st.items) != 1 || st.items[0].Kind == KindQuot {
		return nil, fmt.Errorf("compiled entrypoint must leave exactly 1 data value on stack (left %d)", len(st.items))
	}
	res := st.items[0]
	outShape := res.Shape
	outFloats := FlatCount(outShape)
	gridThreads := 1

	var sb strings.Builder
	if target == TargetMetal {
		if includePreamble {
			sb.WriteString("#include <metal_stdlib>\nusing namespace metal;\n")
			sb.WriteString(metalRuntimeHelpers)
		}
		fmt.Fprintf(&sb, "\nkernel void %s(\n", fnName)
		sb.WriteString("    device const float* in_buf [[buffer(0)]],\n")
		sb.WriteString("    device float* out_buf [[buffer(1)]],\n")
		sb.WriteString("    uint gid [[thread_position_in_grid]]\n")
		sb.WriteString(") {\n")
		if res.Kind == KindArray {
			gridThreads = res.Arr.Len
			elemStride := FlatCount(res.Arr.ElemShape)
			fmt.Fprintf(&sb, "    if (gid >= %du) return;\n", gridThreads)
			// Emit input setup + parallel element evaluation for thread `gid`!
			el, err := res.Arr.ElemAt(comp, "((int)gid)")
			if err != nil {
				return nil, err
			}
			if err := comp.writeToBuf("out_buf", fmt.Sprintf("(((int)gid) * %d)", elemStride), el); err != nil {
				return nil, err
			}
		} else {
			sb.WriteString("    if (gid >= 1u) return;\n")
			if err := comp.writeToBuf("out_buf", "0", res); err != nil {
				return nil, err
			}
		}
		for _, line := range comp.lines {
			sb.WriteString(line + "\n")
		}
		sb.WriteString("}\n")
	} else {
		if includePreamble {
			sb.WriteString("#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n")
			sb.WriteString(cRuntimeHelpers)
		}
		fmt.Fprintf(&sb, "\nvoid %s(const float* restrict in_buf, float* restrict out_buf) {\n", fnName)
		if res.Kind == KindArray {
			gridThreads = res.Arr.Len
			elemStride := FlatCount(res.Arr.ElemShape)
			comp.emit("for (int gid = 0; gid < %d; gid++) {", gridThreads)
			comp.indent++
			el, err := res.Arr.ElemAt(comp, "gid")
			if err != nil {
				return nil, err
			}
			if err := comp.writeToBuf("out_buf", fmt.Sprintf("(gid * %d)", elemStride), el); err != nil {
				return nil, err
			}
			comp.indent--
			comp.emit("}")
		} else {
			if err := comp.writeToBuf("out_buf", "0", res); err != nil {
				return nil, err
			}
		}
		for _, line := range comp.lines {
			sb.WriteString(line + "\n")
		}
		sb.WriteString("}\n")
	}

	return &CompiledKernel{
		Target:      target,
		Source:      sb.String(),
		InShapes:    inShapes,
		OutShape:    outShape,
		InFloats:    inOffset,
		OutFloats:   outFloats,
		GridThreads: gridThreads,
	}, nil
}
