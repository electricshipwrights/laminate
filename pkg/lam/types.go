package lam

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// Kind classifies unboxed value layouts in Laminate.
type Kind int

const (
	KindFloat    Kind = iota // 32-bit float tag (`f32`; evaluated in 64-bit double on VM/TargetC, 32-bit float on Metal/c-emu)
	KindFloat64              // 64-bit float tag (`f64`; native double on VM/TargetC, 2-limb df64 on Metal/c-emu)
	KindFloatLit             // compile-time polymorphic 64-bit float constant (specializes to f32 or f64 at use site)
	KindInt                  // 32-bit signed integer (`i32`)
	KindBool                 // boolean (`bool`)
	KindZeroCot              // 0-byte inactive cotangent unit (`ZeroCot`)
	KindPair                 // compile-time right-nested anonymous Tuple `{ a. b }`
	KindShape                // nominal `shape Name { ... }` struct
	KindArray                // dense homogeneous array `Elem[N]`
	KindQuot                 // compile-time block closure `[ :x | ... ]`
)

// IsFloatKind reports whether k is f32, f64, or a polymorphic float literal.
func IsFloatKind(k Kind) bool {
	return k == KindFloat || k == KindFloat64 || k == KindFloatLit
}

// Shape describes the static unboxed layout of any data value (excluding KindQuot).
type Shape struct {
	Kind       Kind
	TupleArity int      // KindPair explicit tuple arity (>= 2 when constructed via TupleShape; 0 for raw PairShape spine)
	Left       *Shape   // KindPair
	Right      *Shape   // KindPair
	Elem       *Shape   // KindArray
	ArrayLen   int      // KindArray concrete length (> 0), or 0 when symbolic
	DimSym     string   // KindArray symbolic dimension expression when ArrayLen == 0 (e.g. "N", "N*N")
	ShapeName  string   // KindShape nominal shape name
	ShapePrec  string   // KindShape precision specialization ("", "f64", or "poly") for polymorphic `Float`-slot shapes
	TypeArgs   []string // KindShape symbolic/concrete dimension args for parameterized shapes
	SlotNames  []string // KindShape slot names
	SlotShapes []Shape  // KindShape slot shapes
}

func ScalarShape(k Kind) Shape { return Shape{Kind: k} }

func PairShape(a, b Shape) Shape {
	la, rb := a, b
	return Shape{Kind: KindPair, Left: &la, Right: &rb}
}

func TupleShape(elems []Shape) Shape {
	cur := elems[len(elems)-1]
	for i := len(elems) - 2; i >= 0; i-- {
		cur = PairShape(elems[i], cur)
		cur.TupleArity = len(elems) - i
	}
	return cur
}

// EffectiveTupleArity returns the arity (>= 2) of a KindPair tuple shape, preserving nested 2-tuples
// like `(a, (b, c))` when TupleArity is explicitly recorded while counting raw PairShape spines otherwise.
func EffectiveTupleArity(s Shape) int {
	if s.Kind != KindPair {
		return 0
	}
	if s.TupleArity >= 2 {
		return s.TupleArity
	}
	n := 1
	cur := &s
	for cur.Kind == KindPair && cur.TupleArity == 0 {
		n++
		cur = cur.Right
	}
	if cur.Kind == KindPair && cur.TupleArity >= 2 {
		n += cur.TupleArity - 1
	}
	return n
}

// TupleChildShapes returns the direct element shapes of a `KindPair` tuple:
// for an explicit k-tuple (`s.TupleArity >= 3`), all `k` flat elements;
// for a 2-tuple or raw pair (`s.TupleArity <= 2`), the two elements `[*s.Left, *s.Right]`.
func TupleChildShapes(s Shape) []Shape {
	if s.Kind != KindPair {
		return nil
	}
	if s.TupleArity >= 3 {
		out := make([]Shape, 0, s.TupleArity)
		cur := s
		for i := 0; i < s.TupleArity-1 && cur.Kind == KindPair; i++ {
			out = append(out, *cur.Left)
			cur = *cur.Right
		}
		out = append(out, cur)
		return out
	}
	return []Shape{*s.Left, *s.Right}
}

func formatNominalDestructureDiag(dialect ast.SyntaxDialect, shapeName string) string {
	if dialect == ast.DialectScala {
		return fmt.Sprintf("cannot destructure nominal case class %s with 'val (...) ='; use named field readers", shapeName)
	}
	return fmt.Sprintf("cannot destructure nominal shape %s with '{ ... } :='; use named slot readers or %q",
		shapeName, ast.OpAsTuple.Format(dialect))
}

func checkStrictTuplePatArity(pat []string, valSh Shape) error {
	if valSh.Kind != KindPair {
		return fmt.Errorf("tuple pattern 'val (%s) =' expected tuple, got %s",
			strings.Join(pat, ", "), valSh.String())
	}
	arity := EffectiveTupleArity(valSh)
	if arity != len(pat) {
		return fmt.Errorf("tuple pattern 'val (%s) =' has arity %d, cannot destructure %d-tuple %s",
			strings.Join(pat, ", "), len(pat), arity, valSh.String())
	}
	return nil
}

func formatUnknownMemberDiag(prefix string, dialect ast.SyntaxDialect, isLay bool, recvType, recvShapeStr string, e ast.Expr) error {
	label := ast.FormatSendLabel(dialect, e)
	base := fmt.Sprintf("receiver %s (%s) does not understand %q", recvType, recvShapeStr, label)
	if prefix != "" {
		base = prefix + ": " + base
	}
	if dialect == ast.DialectScala && !isLay && e.Selector != "" && ast.IsLayOnlyStageMethodName(e.Selector) {
		return fmt.Errorf("%s ('.%s' is a .lay buffer/view stage operation and cannot be used inside an untyped .lam file)", base, e.Selector)
	}
	return fmt.Errorf("%s", base)
}

func corpusDialect(c *ast.Corpus) ast.SyntaxDialect {
	if c != nil {
		return c.Dialect
	}
	return ast.DialectSmalltalk
}

// ProjectTupleShape projects 1-based element `idx` (`._1`, `._2`, ...) from a KindPair tuple shape.
func ProjectTupleShape(s Shape, idx int) (Shape, error) {
	if s.Kind != KindPair {
		return Shape{}, fmt.Errorf("cannot project ._%d on non-tuple %s", idx, s.String())
	}
	arity := EffectiveTupleArity(s)
	if idx < 1 || idx > arity {
		return Shape{}, fmt.Errorf("tuple of arity %d has no element ._%d", arity, idx)
	}
	cur := s
	for step := 1; step < idx; step++ {
		cur = *cur.Right
	}
	if idx < arity {
		return *cur.Left, nil
	}
	return cur, nil
}

func NominalShape(name string, typeArgs []string, slotNames []string, slotShapes []Shape) Shape {
	return NominalShapeWithPrec(name, "", typeArgs, slotNames, slotShapes)
}

func NominalShapeWithPrec(name, prec string, typeArgs []string, slotNames []string, slotShapes []Shape) Shape {
	if prec == "f32" {
		prec = ""
	}
	return Shape{
		Kind:       KindShape,
		ShapeName:  name,
		ShapePrec:  prec,
		TypeArgs:   append([]string(nil), typeArgs...),
		SlotNames:  append([]string(nil), slotNames...),
		SlotShapes: append([]Shape(nil), slotShapes...),
	}
}

func ArrayShape(n int, elem Shape) Shape {
	el := elem
	return Shape{Kind: KindArray, ArrayLen: n, Elem: &el}
}

func SymbolicArrayShape(dimSym string, elem Shape) Shape {
	el := elem
	return Shape{Kind: KindArray, ArrayLen: 0, DimSym: dimSym, Elem: &el}
}

func (s Shape) Equal(o Shape) bool {
	if s.Kind != o.Kind {
		return false
	}
	switch s.Kind {
	case KindFloat, KindFloat64, KindFloatLit, KindInt, KindBool, KindZeroCot:
		return true
	case KindPair:
		if s.TupleArity > 0 && o.TupleArity > 0 && s.TupleArity != o.TupleArity {
			return false
		}
		return s.Left.Equal(*o.Left) && s.Right.Equal(*o.Right)
	case KindShape:
		if s.ShapeName != o.ShapeName || len(s.SlotShapes) != len(o.SlotShapes) {
			return false
		}
		for i := range s.SlotShapes {
			if !s.SlotShapes[i].Equal(o.SlotShapes[i]) {
				return false
			}
		}
		return true
	case KindArray:
		return s.ArrayLen == o.ArrayLen && s.DimSym == o.DimSym && s.Elem.Equal(*o.Elem)
	}
	return false
}

// DefaultConcreteShape specializes any unconstrained `KindFloatLit` leaves (and `"poly"` shapes) to `f32` (`KindFloat`).
func DefaultConcreteShape(s Shape) Shape {
	switch s.Kind {
	case KindFloatLit:
		return ScalarShape(KindFloat)
	case KindPair:
		out := PairShape(DefaultConcreteShape(*s.Left), DefaultConcreteShape(*s.Right))
		out.TupleArity = s.TupleArity
		return out
	case KindShape:
		slots := make([]Shape, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			slots[i] = DefaultConcreteShape(sl)
		}
		prec := s.ShapePrec
		if prec == "poly" {
			prec = ""
		}
		return NominalShapeWithPrec(s.ShapeName, prec, s.TypeArgs, s.SlotNames, slots)
	case KindArray:
		el := DefaultConcreteShape(*s.Elem)
		if s.ArrayLen > 0 {
			return ArrayShape(s.ArrayLen, el)
		}
		return SymbolicArrayShape(s.DimSym, el)
	default:
		return s
	}
}

// UnifyShapes unifies two Shapes, specializing polymorphic `KindFloatLit` leaves to a peer's concrete `f32` or `f64`
// while strictly rejecting implicit mixing of concrete `f32` (`KindFloat`) and `f64` (`KindFloat64`).
func UnifyShapes(a, b Shape) (Shape, bool) {
	if a.Kind == KindFloatLit {
		if IsFloatKind(b.Kind) {
			return b, true
		}
		return Shape{}, false
	}
	if b.Kind == KindFloatLit {
		if IsFloatKind(a.Kind) {
			return a, true
		}
		return Shape{}, false
	}
	if a.Kind != b.Kind {
		return Shape{}, false
	}
	switch a.Kind {
	case KindFloat, KindFloat64, KindInt, KindBool, KindZeroCot:
		return a, true
	case KindPair:
		if a.TupleArity > 0 && b.TupleArity > 0 && a.TupleArity != b.TupleArity {
			return Shape{}, false
		}
		l, okL := UnifyShapes(*a.Left, *b.Left)
		r, okR := UnifyShapes(*a.Right, *b.Right)
		if !okL || !okR {
			return Shape{}, false
		}
		out := PairShape(l, r)
		out.TupleArity = a.TupleArity
		if out.TupleArity == 0 {
			out.TupleArity = b.TupleArity
		}
		return out, true
	case KindShape:
		if a.ShapeName != b.ShapeName || len(a.SlotShapes) != len(b.SlotShapes) {
			return Shape{}, false
		}
		slots := make([]Shape, len(a.SlotShapes))
		for i := range a.SlotShapes {
			u, ok := UnifyShapes(a.SlotShapes[i], b.SlotShapes[i])
			if !ok {
				return Shape{}, false
			}
			slots[i] = u
		}
		prec := a.ShapePrec
		if prec == "poly" {
			prec = b.ShapePrec
		} else if b.ShapePrec != "poly" && prec != b.ShapePrec {
			return Shape{}, false
		}
		return NominalShapeWithPrec(a.ShapeName, prec, a.TypeArgs, a.SlotNames, slots), true
	case KindArray:
		if a.ArrayLen != b.ArrayLen || a.DimSym != b.DimSym {
			return Shape{}, false
		}
		el, ok := UnifyShapes(*a.Elem, *b.Elem)
		if !ok {
			return Shape{}, false
		}
		if a.ArrayLen > 0 {
			return ArrayShape(a.ArrayLen, el), true
		}
		return SymbolicArrayShape(a.DimSym, el), true
	}
	return Shape{}, false
}

// TypeExprHasPolyFloat reports whether `t` (or any nested shape inside `t` without an explicit precision override)
// contains at least one polymorphic `Float` leaf.
func TypeExprHasPolyFloat(shapeMap map[string]ast.ShapeDecl, t ast.TypeExpr) bool {
	switch t.Kind {
	case ast.TypeBuiltin:
		return t.Name == "Float"
	case ast.TypeTuple:
		for _, el := range t.Tuple {
			if TypeExprHasPolyFloat(shapeMap, el) {
				return true
			}
		}
	case ast.TypeArray:
		if t.Elem != nil {
			return TypeExprHasPolyFloat(shapeMap, *t.Elem)
		}
	case ast.TypeNamed:
		if t.Prec != "" {
			return false
		}
		if sub, ok := shapeMap[t.Name]; ok {
			return ShapeDeclHasPolyFloat(shapeMap, sub)
		}
	}
	return false
}

// ShapeDeclHasPolyFloat reports whether `sd` (or any nested shape inside `sd` without an explicit precision override)
// declares at least one polymorphic `Float` slot.
func ShapeDeclHasPolyFloat(shapeMap map[string]ast.ShapeDecl, sd ast.ShapeDecl) bool {
	for _, sl := range sd.Slots {
		if TypeExprHasPolyFloat(shapeMap, sl.Type) {
			return true
		}
	}
	return false
}

func intPowPositive(base, exp int) int {
	if base <= 0 || exp <= 0 {
		return 0
	}
	res := 1
	for i := 0; i < exp; i++ {
		if base > math.MaxInt/res {
			return 0
		}
		res *= base
	}
	return res
}

func solveSingleUnknownConcreteDim(atoms []string, arrLen int, known map[string]int, allowedUnknown func(string) bool) (sym string, val int, solved bool, err error) {
	if arrLen <= 0 || len(atoms) == 0 {
		return "", 0, false, nil
	}
	knownProd := 1
	unk := ""
	unkExp := 0
	for _, atom := range atoms {
		if n, convErr := strconv.Atoi(atom); convErr == nil {
			if n <= 0 {
				return "", 0, false, nil
			}
			knownProd *= n
			continue
		}
		if v, bound := known[atom]; bound {
			knownProd *= v
			continue
		}
		if allowedUnknown != nil && !allowedUnknown(atom) {
			return "", 0, false, nil
		}
		if unk == "" || unk == atom {
			unk = atom
			unkExp++
		} else {
			return "", 0, false, nil
		}
	}
	if unk == "" || unkExp == 0 {
		return "", 0, false, nil
	}
	if arrLen%knownProd != 0 {
		return "", 0, false, fmt.Errorf("array length %d is not divisible by factor %d in dimension %s",
			arrLen, knownProd, strings.Join(atoms, "*"))
	}
	target := arrLen / knownProd
	root := target
	if unkExp > 1 {
		root = int(math.Round(math.Pow(float64(target), 1.0/float64(unkExp))))
	}
	if intPowPositive(root, unkExp) != target {
		return "", 0, false, fmt.Errorf("array length %d does not satisfy dimension %s",
			arrLen, strings.Join(atoms, "*"))
	}
	return unk, root, true, nil
}

func inferShapeDimBindings(sd ast.ShapeDecl, argShapes []Shape) (map[string]string, error) {
	dimValues := map[string]string{}
	formalSet := make(map[string]bool, len(sd.DimParams))
	for _, dp := range sd.DimParams {
		formalSet[dp] = true
	}

	type dimPair struct {
		atoms []string
		arg   Shape
	}
	var pairs []dimPair
	var collectPairs func(t ast.TypeExpr, arg Shape)
	collectPairs = func(t ast.TypeExpr, arg Shape) {
		switch t.Kind {
		case ast.TypeArray:
			if arg.Kind == KindArray {
				if !t.Dim.IsEmpty && len(t.Dim.Atoms) > 0 {
					pairs = append(pairs, dimPair{atoms: t.Dim.Atoms, arg: arg})
				}
				if t.Elem != nil && arg.Elem != nil {
					collectPairs(*t.Elem, *arg.Elem)
				}
			}
		case ast.TypeTuple:
			cur := arg
			for i := 0; i < len(t.Tuple); i++ {
				if i < len(t.Tuple)-1 {
					if cur.Kind != KindPair {
						return
					}
					collectPairs(t.Tuple[i], *cur.Left)
					cur = *cur.Right
				} else {
					collectPairs(t.Tuple[i], cur)
				}
			}
		case ast.TypeNamed:
			if arg.Kind == KindShape && arg.ShapeName == t.Name && len(t.TypeArgs) == len(arg.TypeArgs) {
				for k, ta := range t.TypeArgs {
					if !ta.IsEmpty && len(ta.Atoms) > 0 {
						if n, convErr := strconv.Atoi(arg.TypeArgs[k]); convErr == nil && n > 0 {
							pairs = append(pairs, dimPair{atoms: ta.Atoms, arg: Shape{Kind: KindArray, ArrayLen: n}})
						} else if arg.TypeArgs[k] != "" {
							pairs = append(pairs, dimPair{atoms: ta.Atoms, arg: Shape{Kind: KindArray, DimSym: arg.TypeArgs[k]}})
						}
					}
				}
			}
		}
	}
	for i, sl := range sd.Slots {
		if i < len(argShapes) {
			collectPairs(sl.Type, argShapes[i])
		}
	}

	bindDim := func(dp, val string) error {
		if prev, exists := dimValues[dp]; exists && prev != val {
			return fmt.Errorf("shape %s dimension %s mismatch: %s vs %s", sd.Name, dp, prev, val)
		}
		dimValues[dp] = val
		return nil
	}

	// Pass 1: single-atom formal bindings (`f32[N]`).
	for _, p := range pairs {
		if len(p.atoms) == 1 && formalSet[p.atoms[0]] {
			val := p.arg.DimSym
			if p.arg.ArrayLen > 0 {
				val = strconv.Itoa(p.arg.ArrayLen)
			}
			if val != "" {
				if err := bindDim(p.atoms[0], val); err != nil {
					return nil, err
				}
			}
		}
	}

	// Pass 2: iterative single-unknown composite product bindings (`f32[N*N]`, `f32[2*N*N]`, `f32[M*N]` once M bound).
	for progress := true; progress; {
		progress = false
		knownConcrete := map[string]int{}
		for k, vStr := range dimValues {
			if n, err := strconv.Atoi(vStr); err == nil && n > 0 {
				knownConcrete[k] = n
			}
		}
		for _, p := range pairs {
			if p.arg.ArrayLen > 0 {
				sym, val, solved, err := solveSingleUnknownConcreteDim(p.atoms, p.arg.ArrayLen, knownConcrete, func(a string) bool {
					return formalSet[a]
				})
				if err != nil {
					return nil, fmt.Errorf("shape %s: %w", sd.Name, err)
				}
				if solved {
					if err := bindDim(sym, strconv.Itoa(val)); err != nil {
						return nil, err
					}
					progress = true
				}
			} else if p.arg.DimSym != "" {
				// Symbolic matching (e.g. `N*N` against `M*M` during symbolic AD / verification):
				remArg := strings.Split(p.arg.DimSym, "*")
				unk := ""
				unkExp := 0
				okSym := true
				for _, atom := range p.atoms {
					sub, bound := dimValues[atom]
					if !bound && !formalSet[atom] {
						sub = atom
						bound = true
					}
					if bound {
						removed := false
						for j, ra := range remArg {
							if ra == sub {
								remArg = append(remArg[:j], remArg[j+1:]...)
								removed = true
								break
							}
						}
						if !removed {
							okSym = false
							break
						}
					} else if unk == "" || unk == atom {
						unk = atom
						unkExp++
					} else {
						okSym = false
						break
					}
				}
				if okSym && unk != "" && unkExp > 0 && len(remArg) == unkExp {
					cand := remArg[0]
					allSame := cand != ""
					for _, ra := range remArg[1:] {
						if ra != cand {
							allSame = false
							break
						}
					}
					if allSame {
						if err := bindDim(unk, cand); err != nil {
							return nil, err
						}
						progress = true
					}
				}
			}
		}
	}
	return dimValues, nil
}

// ConstructNominalShape validates and resolves the concrete/polymorphic Shape for `ShapeName kw1: a1 ...` construction,
// enforcing §1.2 uniform precision across all polymorphic `Float` slots of `sd`.
func ConstructNominalShape(shapeMap map[string]ast.ShapeDecl, sd ast.ShapeDecl, argShapes []Shape) (Shape, error) {
	var dimValues map[string]string
	var typeArgs []string
	if len(sd.DimParams) > 0 {
		var err error
		dimValues, err = inferShapeDimBindings(sd, argShapes)
		if err != nil {
			return Shape{}, err
		}
		for _, dp := range sd.DimParams {
			if v, ok := dimValues[dp]; ok {
				typeArgs = append(typeArgs, v)
			} else {
				typeArgs = append(typeArgs, dp)
			}
		}
	}

	if sd.Untyped {
		if len(argShapes) != len(sd.Slots) {
			return Shape{}, fmt.Errorf("case class %s expects %d arguments, got %d", sd.Name, len(sd.Slots), len(argShapes))
		}
		hasF32, hasF64, hasPoly := false, false, false
		var scanPrec func(sh Shape) error
		scanPrec = func(sh Shape) error {
			switch sh.Kind {
			case KindFloat:
				hasF32 = true
			case KindFloat64:
				hasF64 = true
			case KindFloatLit:
				hasPoly = true
			case KindQuot:
				return fmt.Errorf("case class %s cannot hold a closure/lambda value", sd.Name)
			case KindPair:
				if err := scanPrec(*sh.Left); err != nil {
					return err
				}
				return scanPrec(*sh.Right)
			case KindShape:
				for _, sl := range sh.SlotShapes {
					if err := scanPrec(sl); err != nil {
						return err
					}
				}
			case KindArray:
				if sh.Elem != nil {
					return scanPrec(*sh.Elem)
				}
			}
			return nil
		}
		for _, a := range argShapes {
			if err := scanPrec(a); err != nil {
				return Shape{}, err
			}
		}
		var specializePoly func(sh Shape, target Kind) Shape
		specializePoly = func(sh Shape, target Kind) Shape {
			switch sh.Kind {
			case KindFloatLit:
				return ScalarShape(target)
			case KindPair:
				out := PairShape(specializePoly(*sh.Left, target), specializePoly(*sh.Right, target))
				out.TupleArity = sh.TupleArity
				return out
			case KindShape:
				slots := make([]Shape, len(sh.SlotShapes))
				for i, sl := range sh.SlotShapes {
					slots[i] = specializePoly(sl, target)
				}
				pt := ""
				if target == KindFloat64 {
					pt = "f64"
				}
				return NominalShapeWithPrec(sh.ShapeName, pt, sh.TypeArgs, sh.SlotNames, slots)
			case KindArray:
				el := specializePoly(*sh.Elem, target)
				if sh.ArrayLen > 0 {
					return ArrayShape(sh.ArrayLen, el)
				}
				return SymbolicArrayShape(sh.DimSym, el)
			}
			return sh
		}
		slotNames := make([]string, len(sd.Slots))
		slotShapes := make([]Shape, len(sd.Slots))
		precTag := ""
		for i, sl := range sd.Slots {
			slotNames[i] = sl.Name
			sh := argShapes[i]
			if hasPoly && hasF32 && !hasF64 {
				sh = specializePoly(sh, KindFloat)
			} else if hasPoly && hasF64 && !hasF32 {
				sh = specializePoly(sh, KindFloat64)
			}
			slotShapes[i] = sh
		}
		if !hasF32 && !hasF64 && hasPoly {
			precTag = "poly"
		} else if !hasF32 && hasF64 {
			precTag = "f64"
		}
		return NominalShapeWithPrec(sd.Name, precTag, nil, slotNames, slotShapes), nil
	}

	hasPoly := ShapeDeclHasPolyFloat(shapeMap, sd)
	if !hasPoly {
		slotNames := make([]string, len(sd.Slots))
		slotShapes := make([]Shape, len(sd.Slots))
		expectedShapes := make([]Shape, len(sd.Slots))
		directMatch := true
		for i, sl := range sd.Slots {
			anon := 0
			expected, err := resolveTypeExprRec(shapeMap, sl.Type, nil, dimValues, KindFloat, &anon, true)
			if err != nil {
				return Shape{}, err
			}
			expectedShapes[i] = expected
			u, ok := UnifyShapes(argShapes[i], expected)
			if !ok {
				if sd.ScalaValueStruct && !sd.IsLay && len(sd.DimParams) == 0 {
					directMatch = false
				} else {
					return Shape{}, fmt.Errorf("shape %s slot %q expects %s, got %s",
						sd.Name, sl.Name, expected.String(), argShapes[i].String())
				}
			} else {
				slotShapes[i] = u
			}
			slotNames[i] = sl.Name
		}
		if directMatch {
			return NominalShapeWithPrec(sd.Name, "", typeArgs, slotNames, slotShapes), nil
		}
		for _, toF64 := range []bool{true, false} {
			okCast := true
			castSlots := make([]Shape, len(sd.Slots))
			for i := range sd.Slots {
				castExp, err := CastShapeFloatPrecDialect(ast.DialectScala, shapeMap, expectedShapes[i], toF64, false)
				if err != nil {
					okCast = false
					break
				}
				u, ok := UnifyShapes(argShapes[i], castExp)
				if !ok {
					okCast = false
					break
				}
				castSlots[i] = u
			}
			if okCast {
				pt := ""
				if toF64 {
					pt = "f64"
				}
				return NominalShapeWithPrec(sd.Name, pt, typeArgs, slotNames, castSlots), nil
			}
		}
		for i, sl := range sd.Slots {
			if _, ok := UnifyShapes(argShapes[i], expectedShapes[i]); !ok {
				return Shape{}, fmt.Errorf("shape %s slot %q expects %s, got %s",
					sd.Name, sl.Name, expectedShapes[i].String(), argShapes[i].String())
			}
		}
	}

	// `sd` has polymorphic `Float` leaves: try matching against `KindFloatLit` (all poly), `KindFloat` (f32), and `KindFloat64` (f64)!
	tryPrec := func(polyKind Kind, precTag string) (Shape, bool) {
		slotNames := make([]string, len(sd.Slots))
		slotShapes := make([]Shape, len(sd.Slots))
		for i, sl := range sd.Slots {
			anon := 0
			expected, err := resolveTypeExprRec(shapeMap, sl.Type, nil, dimValues, polyKind, &anon, true)
			if err != nil {
				return Shape{}, false
			}
			if polyKind == KindFloatLit {
				if !argShapes[i].Equal(expected) {
					return Shape{}, false
				}
				slotNames[i] = sl.Name
				slotShapes[i] = expected
				continue
			}
			u, ok := UnifyShapes(argShapes[i], expected)
			if !ok {
				return Shape{}, false
			}
			slotNames[i] = sl.Name
			slotShapes[i] = u
		}
		return NominalShapeWithPrec(sd.Name, precTag, typeArgs, slotNames, slotShapes), true
	}

	if shPoly, ok := tryPrec(KindFloatLit, "poly"); ok {
		return shPoly, nil
	}
	if sh32, ok := tryPrec(KindFloat, ""); ok {
		return sh32, nil
	}
	if sh64, ok := tryPrec(KindFloat64, "f64"); ok {
		return sh64, nil
	}
	// Diagnose whether it was a mixed-precision `Float` error vs a completely wrong slot type!
	var gotStrs []string
	for i, sl := range sd.Slots {
		gotStrs = append(gotStrs, fmt.Sprintf("%s: %s", sl.Name, argShapes[i].String()))
	}
	return Shape{}, fmt.Errorf("shape %s requires uniform float precision across 'Float' slots (all f32 or all f64), got (%s)",
		sd.Name, strings.Join(gotStrs, ", "))
}

// CastShapeFloatPrec computes the result Shape of `x f64` (`toF64=true`) or `x f32` (`toF64=false`).
// On a direct scalar receiver (`topLevel=true`), `i32` casts to `f64`/`f32`; inside `Tuple`s and `Shape`s,
// `i32`, `bool`, and `ZeroCot` leaves remain unchanged (§3.3).
func CastShapeFloatPrec(shapeMap map[string]ast.ShapeDecl, s Shape, toF64 bool, topLevel bool) (Shape, error) {
	return CastShapeFloatPrecDialect(ast.DialectSmalltalk, shapeMap, s, toF64, topLevel)
}

func CastShapeFloatPrecDialect(dialect ast.SyntaxDialect, shapeMap map[string]ast.ShapeDecl, s Shape, toF64 bool, topLevel bool) (Shape, error) {
	targetKind := KindFloat
	precName := ast.OpToF32.Format(dialect)
	shapePrec := ""
	if toF64 {
		targetKind = KindFloat64
		precName = ast.OpToF64.Format(dialect)
		shapePrec = "f64"
	}
	switch s.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		return ScalarShape(targetKind), nil
	case KindInt:
		if topLevel {
			return ScalarShape(targetKind), nil
		}
		return s, nil
	case KindBool:
		if topLevel {
			return Shape{}, fmt.Errorf("cannot apply precision cast %q to bool", precName)
		}
		return s, nil
	case KindZeroCot:
		return s, nil
	case KindPair:
		l, err := CastShapeFloatPrecDialect(dialect, shapeMap, *s.Left, toF64, false)
		if err != nil {
			return Shape{}, err
		}
		r, err := CastShapeFloatPrecDialect(dialect, shapeMap, *s.Right, toF64, false)
		if err != nil {
			return Shape{}, err
		}
		out := PairShape(l, r)
		out.TupleArity = s.TupleArity
		return out, nil
	case KindShape:
		if sd, ok := shapeMap[s.ShapeName]; ok && !sd.Untyped {
			if len(sd.DimParams) > 0 || sd.IsLay {
				return Shape{}, fmt.Errorf("cannot apply precision cast %q to parameterized container shape %s", precName, s.ShapeName)
			}
			if dialect == ast.DialectScala && sd.ScalaValueStruct {
				slots := make([]Shape, len(s.SlotShapes))
				for i, sl := range s.SlotShapes {
					cs, err := CastShapeFloatPrecDialect(dialect, shapeMap, sl, toF64, false)
					if err != nil {
						return Shape{}, err
					}
					slots[i] = cs
				}
				targetName := s.ShapeName
				targetPrec := shapePrec
				if idx := strings.Index(s.ShapeName, "_lay_"); idx >= 0 {
					prefix := s.ShapeName[:idx+5]
					toks := strings.Split(s.ShapeName[idx+5:], "_")
					for i := range toks {
						if toF64 && toks[i] == "F32" {
							toks[i] = "F64"
						} else if !toF64 && toks[i] == "F64" {
							toks[i] = "F32"
						}
					}
					candName := prefix + strings.Join(toks, "_")
					if _, hasCand := shapeMap[candName]; hasCand {
						targetName = candName
						if candName != s.ShapeName {
							targetPrec = ""
						}
					}
				}
				return NominalShapeWithPrec(targetName, targetPrec, s.TypeArgs, s.SlotNames, slots), nil
			}
			if !ShapeDeclHasPolyFloat(shapeMap, sd) {
				// If the shape has no float leaves at all (pure i32/bool/ZeroCot), return unchanged; if it has fixed concrete f32/f64 slots that differ, reject!
				if !shapeHasFloat(s) {
					return s, nil
				}
				slots := make([]Shape, len(s.SlotShapes))
				for i, sl := range s.SlotShapes {
					cs, err := CastShapeFloatPrecDialect(dialect, shapeMap, sl, toF64, false)
					if err != nil {
						return Shape{}, err
					}
					if !cs.Equal(sl) {
						return Shape{}, fmt.Errorf("cannot apply precision cast %q to shape %s with fixed concrete float slot %q",
							precName, s.ShapeName, s.SlotNames[i])
					}
					slots[i] = cs
				}
				return s, nil
			}
			// `sd` has polymorphic `Float` slots: cast ONLY polymorphic `Float` leaves inside `sd.Slots`,
			// leaving any fixed concrete `f32`/`f64` slots untouched!
			var castSlotByType func(t ast.TypeExpr, sl Shape) (Shape, error)
			castSlotByType = func(t ast.TypeExpr, sl Shape) (Shape, error) {
				if !TypeExprHasPolyFloat(shapeMap, t) {
					return sl, nil
				}
				switch t.Kind {
				case ast.TypeTuple:
					if len(t.Tuple) >= 2 && sl.Kind == KindPair {
						curSh := sl
						elems := make([]Shape, len(t.Tuple))
						for k := 0; k < len(t.Tuple)-1; k++ {
							if curSh.Kind != KindPair {
								return CastShapeFloatPrecDialect(dialect, shapeMap, sl, toF64, false)
							}
							ce, err := castSlotByType(t.Tuple[k], *curSh.Left)
							if err != nil {
								return Shape{}, err
							}
							elems[k] = ce
							curSh = *curSh.Right
						}
						ceLast, err := castSlotByType(t.Tuple[len(t.Tuple)-1], curSh)
						if err != nil {
							return Shape{}, err
						}
						elems[len(t.Tuple)-1] = ceLast
						return TupleShape(elems), nil
					}
				case ast.TypeArray:
					if t.Elem != nil && sl.Kind == KindArray && sl.Elem != nil {
						el, err := castSlotByType(*t.Elem, *sl.Elem)
						if err != nil {
							return Shape{}, err
						}
						if sl.ArrayLen > 0 {
							return ArrayShape(sl.ArrayLen, el), nil
						}
						return SymbolicArrayShape(sl.DimSym, el), nil
					}
				}
				return CastShapeFloatPrecDialect(dialect, shapeMap, sl, toF64, false)
			}
			slots := make([]Shape, len(s.SlotShapes))
			for i, sl := range s.SlotShapes {
				cs, err := castSlotByType(sd.Slots[i].Type, sl)
				if err != nil {
					return Shape{}, err
				}
				slots[i] = cs
			}
			return NominalShapeWithPrec(s.ShapeName, shapePrec, s.TypeArgs, s.SlotNames, slots), nil
		}
		slots := make([]Shape, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			cs, err := CastShapeFloatPrecDialect(dialect, shapeMap, sl, toF64, false)
			if err != nil {
				return Shape{}, err
			}
			slots[i] = cs
		}
		return NominalShapeWithPrec(s.ShapeName, shapePrec, s.TypeArgs, s.SlotNames, slots), nil
	case KindArray:
		el, err := CastShapeFloatPrecDialect(dialect, shapeMap, *s.Elem, toF64, false)
		if err != nil {
			return Shape{}, err
		}
		if s.ArrayLen > 0 {
			return ArrayShape(s.ArrayLen, el), nil
		}
		return SymbolicArrayShape(s.DimSym, el), nil
	}
	return Shape{}, fmt.Errorf("cannot apply precision cast %q to %s", precName, s.String())
}

// ValidateSolvesShape validates `x.solves(resTol) { s => ... }` (§5.1):
// `x` must be a pure-float value with `1 <= K <= 4` float leaves of uniform precision `T`,
// and `resTol` must be a scalar float of precision `T`.
// If `x` and `resTol` consist solely of polymorphic `FloatLit` leaves, `captureShapes` (from the
// residual closure) are consulted so `(0.0).solves(1e-9) { s => s*s - c }` adopts `c`'s precision `F64`/`F32`.
func ValidateSolvesShape(dialect ast.SyntaxDialect, xShape, tolShape Shape, concretizePoly bool, captureShapes ...Shape) (floatKind Kind, numLeaves int, unifiedX Shape, err error) {
	opName := ast.OpSolves.Format(dialect)
	if !IsFloatKind(tolShape.Kind) {
		return 0, 0, Shape{}, fmt.Errorf("%s: resTol must be a scalar float matching x's precision, got %s", opName, tolShape.String())
	}
	hasF32, hasF64, hasPoly := false, false, false
	recordKind := func(k Kind) {
		switch k {
		case KindFloat:
			hasF32 = true
		case KindFloat64:
			hasF64 = true
		case KindFloatLit:
			hasPoly = true
		}
	}
	recordKind(tolShape.Kind)

	leaves := 0
	var walk func(sh Shape) error
	walk = func(sh Shape) error {
		switch sh.Kind {
		case KindFloat, KindFloat64, KindFloatLit:
			recordKind(sh.Kind)
			leaves++
			return nil
		case KindPair:
			if err := walk(*sh.Left); err != nil {
				return err
			}
			return walk(*sh.Right)
		case KindShape:
			if len(sh.TypeArgs) > 0 {
				return fmt.Errorf("%s: container shape %s is not a per-thread pure-float value", opName, sh.String())
			}
			for _, sl := range sh.SlotShapes {
				if err := walk(sl); err != nil {
					return err
				}
			}
			return nil
		case KindArray:
			if sh.ArrayLen <= 0 || sh.Elem == nil {
				return fmt.Errorf("%s: runtime-sized buffer %s is not supported in per-thread solves (use .lay Solver.converge)", opName, sh.String())
			}
			subBefore := leaves
			if err := walk(*sh.Elem); err != nil {
				return err
			}
			elLeaves := leaves - subBefore
			leaves = subBefore + sh.ArrayLen*elLeaves
			return nil
		default:
			return fmt.Errorf("%s: unknown x must be a pure-float value (1..4 float leaves), got non-float leaf %s in %s",
				opName, sh.String(), xShape.String())
		}
	}
	if err := walk(xShape); err != nil {
		return 0, 0, Shape{}, err
	}
	if leaves < 1 || leaves > 4 {
		return 0, 0, Shape{}, fmt.Errorf("%s: supports 1..4 float unknowns in registers (got %d float leaves in %s); use .lay Solver.converge for larger systems",
			opName, leaves, xShape.String())
	}
	if hasF32 && hasF64 {
		return 0, 0, Shape{}, fmt.Errorf("%s: requires uniform float precision across x (%s) and resTol (%s)",
			opName, xShape.String(), tolShape.String())
	}
	if !hasF32 && !hasF64 && len(captureShapes) > 0 {
		capF32, capF64 := false, false
		var scanCap func(sh Shape)
		scanCap = func(sh Shape) {
			switch sh.Kind {
			case KindFloat:
				capF32 = true
			case KindFloat64:
				capF64 = true
			case KindPair:
				scanCap(*sh.Left)
				scanCap(*sh.Right)
			case KindShape:
				for _, sl := range sh.SlotShapes {
					scanCap(sl)
				}
			case KindArray:
				if sh.Elem != nil {
					scanCap(*sh.Elem)
				}
			}
		}
		for _, cs := range captureShapes {
			scanCap(cs)
		}
		if capF64 && !capF32 {
			hasF64 = true
		} else if capF32 && !capF64 {
			hasF32 = true
		}
	}
	targetKind := KindFloat
	switch {
	case hasF64:
		targetKind = KindFloat64
	case hasF32:
		targetKind = KindFloat
	case hasPoly && !concretizePoly:
		targetKind = KindFloatLit
	}

	var specialize func(sh Shape) Shape
	specialize = func(sh Shape) Shape {
		switch sh.Kind {
		case KindFloat, KindFloat64, KindFloatLit:
			return ScalarShape(targetKind)
		case KindPair:
			out := PairShape(specialize(*sh.Left), specialize(*sh.Right))
			out.TupleArity = sh.TupleArity
			return out
		case KindShape:
			slots := make([]Shape, len(sh.SlotShapes))
			for i, sl := range sh.SlotShapes {
				slots[i] = specialize(sl)
			}
			pt := ""
			if targetKind == KindFloat64 {
				pt = "f64"
			} else if targetKind == KindFloatLit {
				pt = "poly"
			}
			return NominalShapeWithPrec(sh.ShapeName, pt, sh.TypeArgs, sh.SlotNames, slots)
		case KindArray:
			return ArrayShape(sh.ArrayLen, specialize(*sh.Elem))
		}
		return sh
	}
	return targetKind, leaves, specialize(xShape), nil
}

func formatSolvesShapeLabel(sh Shape) string {
	if shapeHasFloatLit(sh) {
		return sh.String() + " (polymorphic literal)"
	}
	return sh.String()
}

// UnifySolvesResidualShape unifies a potentially polymorphic `unifiedX` with the residual closure's
// output `resShape` and enforces uniform float precision across all leaves of the unified shape.
func UnifySolvesResidualShape(dialect ast.SyntaxDialect, unifiedX, resShape Shape) (Shape, Kind, error) {
	opName := ast.OpSolves.Format(dialect)
	u, ok := UnifyShapes(unifiedX, resShape)
	if !ok {
		return Shape{}, 0, fmt.Errorf("%s: residual closure must return the same shape and precision as x (%s), got %s",
			opName, formatSolvesShapeLabel(unifiedX), formatSolvesShapeLabel(resShape))
	}
	hasF32, hasF64, hasPoly := false, false, false
	var scan func(sh Shape)
	scan = func(sh Shape) {
		switch sh.Kind {
		case KindFloat:
			hasF32 = true
		case KindFloat64:
			hasF64 = true
		case KindFloatLit:
			hasPoly = true
		case KindPair:
			scan(*sh.Left)
			scan(*sh.Right)
		case KindShape:
			for _, sl := range sh.SlotShapes {
				scan(sl)
			}
		case KindArray:
			if sh.Elem != nil {
				scan(*sh.Elem)
			}
		}
	}
	scan(u)
	if hasF32 && hasF64 {
		return Shape{}, 0, fmt.Errorf("%s: residual closure returned mixed float precisions (%s) for x (%s)",
			opName, u.String(), formatSolvesShapeLabel(unifiedX))
	}
	fk := KindFloat
	switch {
	case hasF64:
		fk = KindFloat64
	case hasF32:
		fk = KindFloat
	case hasPoly:
		fk = KindFloatLit
	}
	return u, fk, nil
}

// CheckSolvesResidualShape verifies that the residual closure output `resShape` matches `unifiedX`
// (allowing `FloatLit` leaves in `resShape` to unify to `unifiedX`'s precision).
func CheckSolvesResidualShape(dialect ast.SyntaxDialect, unifiedX, resShape Shape) error {
	opName := ast.OpSolves.Format(dialect)
	u, _, err := UnifySolvesResidualShape(dialect, unifiedX, resShape)
	if err != nil {
		return err
	}
	if !u.Equal(unifiedX) {
		return fmt.Errorf("%s: residual closure must return the same shape and precision as x (%s), got %s",
			opName, formatSolvesShapeLabel(unifiedX), formatSolvesShapeLabel(resShape))
	}
	return nil
}

// ReceiverTypeName returns the concrete receiver class/shape name used for §3.1 static dispatch.
func (s Shape) ReceiverTypeName() string {
	switch s.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		return "Float"
	case KindInt:
		return "Int"
	case KindBool:
		return "Bool"
	case KindZeroCot:
		return "ZeroCot"
	case KindPair:
		return "Tuple"
	case KindShape:
		return s.ShapeName
	case KindArray:
		return "Array"
	default:
		return "Value"
	}
}

// SlotIndex finds a slot index by name on a KindShape, or -1 if absent.
func (s Shape) SlotIndex(name string) int {
	if s.Kind != KindShape {
		return -1
	}
	for i, sn := range s.SlotNames {
		if sn == name {
			return i
		}
	}
	return -1
}

// ShapeToTypeExpr converts a concrete or symbolic Shape back into an AST TypeExpr.
func ShapeToTypeExpr(s Shape) ast.TypeExpr {
	return ShapeToTypeExprWithMap(nil, s)
}

// ShapeToTypeExprWithShapes converts a Shape back into an AST TypeExpr using `shapeMap`.
func ShapeToTypeExprWithShapes(shapeMap map[string]ast.ShapeDecl, s Shape) ast.TypeExpr {
	return ShapeToTypeExprWithMap(shapeMap, s)
}

func ShapeToTypeExprWithMap(shapeMap map[string]ast.ShapeDecl, s Shape) ast.TypeExpr {
	switch s.Kind {
	case KindFloat, KindFloatLit:
		return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f32"}
	case KindFloat64:
		return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f64"}
	case KindInt:
		return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "i32"}
	case KindBool:
		return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "bool"}
	case KindZeroCot:
		return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
	case KindPair:
		if s.TupleArity >= 2 {
			elems := make([]ast.TypeExpr, s.TupleArity)
			cur := &s
			for i := 0; i < s.TupleArity-1; i++ {
				elems[i] = ShapeToTypeExprWithMap(shapeMap, *cur.Left)
				cur = cur.Right
			}
			elems[s.TupleArity-1] = ShapeToTypeExprWithMap(shapeMap, *cur)
			return ast.TypeExpr{Kind: ast.TypeTuple, Tuple: elems}
		}
		// Flatten right-nested raw PairShape spine `{ a. { b. c } }` -> `{ a. b. c }` for clean formatting.
		var elems []ast.TypeExpr
		cur := &s
		for cur.Kind == KindPair && cur.TupleArity == 0 {
			elems = append(elems, ShapeToTypeExprWithMap(shapeMap, *cur.Left))
			cur = cur.Right
		}
		if cur.Kind == KindPair && cur.TupleArity >= 2 {
			sub := ShapeToTypeExprWithMap(shapeMap, *cur)
			elems = append(elems, sub.Tuple...)
		} else {
			elems = append(elems, ShapeToTypeExprWithMap(shapeMap, *cur))
		}
		return ast.TypeExpr{Kind: ast.TypeTuple, Tuple: elems}
	case KindShape:
		var targs []ast.DimSpec
		for _, a := range s.TypeArgs {
			targs = append(targs, parseDimStringToSpec(a))
		}
		if shapeMap != nil {
			if sd, ok := shapeMap[s.ShapeName]; ok && sd.Untyped && len(s.SlotShapes) > 0 {
				allEqual := true
				for i := 1; i < len(s.SlotShapes); i++ {
					if !s.SlotShapes[0].Equal(s.SlotShapes[i]) {
						allEqual = false
						break
					}
				}
				if allEqual {
					va := ShapeToTypeExprWithMap(shapeMap, s.SlotShapes[0])
					return ast.TypeExpr{Kind: ast.TypeNamed, Name: s.ShapeName, TypeArgs: targs, ValTypeArgs: []ast.TypeExpr{va}}
				}
				vas := make([]ast.TypeExpr, len(s.SlotShapes))
				for i, sl := range s.SlotShapes {
					vas[i] = ShapeToTypeExprWithMap(shapeMap, sl)
				}
				return ast.TypeExpr{Kind: ast.TypeNamed, Name: s.ShapeName, TypeArgs: targs, ValTypeArgs: vas}
			}
		}
		prec := ""
		if s.ShapePrec == "f64" {
			prec = "f64"
		}
		return ast.TypeExpr{Kind: ast.TypeNamed, Name: s.ShapeName, TypeArgs: targs, Prec: prec}
	case KindArray:
		el := ShapeToTypeExprWithMap(shapeMap, *s.Elem)
		var dim ast.DimSpec
		if s.ArrayLen > 0 {
			dim = ast.DimSpec{Atoms: []string{strconv.Itoa(s.ArrayLen)}}
		} else if s.DimSym != "" {
			dim = parseDimStringToSpec(s.DimSym)
		} else {
			dim = ast.DimSpec{IsEmpty: true}
		}
		return ast.TypeExpr{Kind: ast.TypeArray, Elem: &el, Dim: dim}
	}
	return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "?"}
}

func parseDimStringToSpec(dim string) ast.DimSpec {
	if dim == "" {
		return ast.DimSpec{IsEmpty: true}
	}
	return ast.DimSpec{Atoms: strings.Split(dim, "*")}
}

func (s Shape) String() string {
	if s.Kind == KindQuot {
		return "Block"
	}
	return ast.FormatTypeExpr(ShapeToTypeExpr(s))
}

func shapeHasArray(s Shape) bool {
	switch s.Kind {
	case KindArray:
		return true
	case KindPair:
		return shapeHasArray(*s.Left) || shapeHasArray(*s.Right)
	case KindShape:
		for _, sl := range s.SlotShapes {
			if shapeHasArray(sl) {
				return true
			}
		}
	}
	return false
}

func shapeHasFloat(s Shape) bool {
	switch s.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		return true
	case KindPair:
		return shapeHasFloat(*s.Left) || shapeHasFloat(*s.Right)
	case KindShape:
		for _, sl := range s.SlotShapes {
			if shapeHasFloat(sl) {
				return true
			}
		}
	case KindArray:
		return shapeHasFloat(*s.Elem)
	}
	return false
}

// ResolveTypeExpr lowers an AST TypeExpr into a Shape under optional `dims` specialization.
// When `allowSymbolic` is true, unbound symbolic dimensions (`N`, `N*N`) become `SymbolicArrayShape`.
func ResolveTypeExpr(c *ast.Corpus, ty ast.TypeExpr, dims map[string]int, anonCounter *int, allowSymbolic bool) (Shape, error) {
	var shapeMap map[string]ast.ShapeDecl
	if c != nil {
		shapeMap = c.ShapeMap()
	}
	return resolveTypeExprRec(shapeMap, ty, dims, nil, KindFloat, anonCounter, allowSymbolic)
}

func evalDimSpec(d ast.DimSpec, dims map[string]int, symSubst map[string]string, anonCounter *int, allowSymbolic bool) (concrete int, sym string, err error) {
	if d.IsEmpty {
		idx := 0
		if anonCounter != nil {
			idx = *anonCounter
			*anonCounter++
		}
		anonKey := fmt.Sprintf("_anon_%d", idx)
		if v, ok := dims[anonKey]; ok {
			if v <= 0 {
				return 0, "", fmt.Errorf("array dimension must be positive, got %d", v)
			}
			return v, "", nil
		}
		if allowSymbolic {
			return 0, fmt.Sprintf("N_%d", idx), nil
		}
		return 0, "", fmt.Errorf("unindexed array dimension '[]' requires compile-time specialization via '-dims'")
	}

	prod := 1
	allConcrete := true
	var symAtoms []string
	// Array lengths become `int` loop bounds, offsets and buffer sizes in generated C and Metal, so a
	// dimension product must stay within i32; multiply with an overflow check instead of wrapping.
	mul := func(n int) error {
		if n <= 0 {
			return fmt.Errorf("array dimension must be positive, got %d", n)
		}
		if prod > MaxArrayLen/n {
			return fmt.Errorf("array dimension %s is too large: the product exceeds the maximum array length %d",
				strings.Join(d.Atoms, "*"), MaxArrayLen)
		}
		prod *= n
		return nil
	}
	for _, atom := range d.Atoms {
		sub := atom
		if s, ok := symSubst[atom]; ok {
			sub = s
		}
		if n, parseErr := strconv.Atoi(sub); parseErr == nil {
			if err := mul(n); err != nil {
				return 0, "", err
			}
			symAtoms = append(symAtoms, strconv.Itoa(n))
			continue
		}
		// Check if `sub` itself is a product like "N*N" or bound in `dims`:
		subParts := strings.Split(sub, "*")
		for _, sp := range subParts {
			if n, parseErr := strconv.Atoi(sp); parseErr == nil {
				if err := mul(n); err != nil {
					return 0, "", err
				}
				symAtoms = append(symAtoms, strconv.Itoa(n))
			} else if v, bound := dims[sp]; bound {
				if v <= 0 {
					return 0, "", fmt.Errorf("dimension %s must be positive, got %d", sp, v)
				}
				if err := mul(v); err != nil {
					return 0, "", err
				}
				symAtoms = append(symAtoms, strconv.Itoa(v))
			} else {
				if !allowSymbolic {
					return 0, "", fmt.Errorf("unbound symbolic dimension %q (pass '-dims %s=<length>')", sp, sp)
				}
				allConcrete = false
				symAtoms = append(symAtoms, sp)
			}
		}
	}
	if allConcrete {
		return prod, "", nil
	}
	return 0, strings.Join(symAtoms, "*"), nil
}

func resolveTypeExprRec(shapeMap map[string]ast.ShapeDecl, ty ast.TypeExpr, dims map[string]int, symSubst map[string]string, polyFloatKind Kind, anonCounter *int, allowSymbolic bool) (Shape, error) {
	switch ty.Kind {
	case ast.TypeBuiltin:
		switch ty.Name {
		case "f32":
			return ScalarShape(KindFloat), nil
		case "Float":
			return ScalarShape(polyFloatKind), nil
		case "f64":
			return ScalarShape(KindFloat64), nil
		case "i32":
			return ScalarShape(KindInt), nil
		case "bool":
			return ScalarShape(KindBool), nil
		case "ZeroCot":
			return ScalarShape(KindZeroCot), nil
		default:
			return Shape{}, fmt.Errorf("unknown built-in type %q", ty.Name)
		}

	case ast.TypeTuple:
		elems := make([]Shape, len(ty.Tuple))
		for i, el := range ty.Tuple {
			sh, err := resolveTypeExprRec(shapeMap, el, dims, symSubst, polyFloatKind, anonCounter, allowSymbolic)
			if err != nil {
				return Shape{}, err
			}
			elems[i] = sh
		}
		return TupleShape(elems), nil

	case ast.TypeNamed:
		sd, ok := shapeMap[ty.Name]
		if !ok {
			return Shape{}, fmt.Errorf("unknown shape %q", ty.Name)
		}
		if sd.Untyped && len(ty.ValTypeArgs) == 1 {
			elemSh, err := resolveTypeExprRec(shapeMap, ty.ValTypeArgs[0], dims, symSubst, polyFloatKind, anonCounter, allowSymbolic)
			if err != nil {
				return Shape{}, err
			}
			argShapes := make([]Shape, len(sd.Slots))
			for i := range argShapes {
				argShapes[i] = elemSh
			}
			return ConstructNominalShape(shapeMap, sd, argShapes)
		}
		if sd.Untyped && len(ty.ValTypeArgs) == len(sd.Slots) && len(sd.Slots) > 1 {
			argShapes := make([]Shape, len(sd.Slots))
			for i, va := range ty.ValTypeArgs {
				sh, err := resolveTypeExprRec(shapeMap, va, dims, symSubst, polyFloatKind, anonCounter, allowSymbolic)
				if err != nil {
					return Shape{}, err
				}
				argShapes[i] = sh
			}
			return ConstructNominalShape(shapeMap, sd, argShapes)
		}
		if len(sd.DimParams) != len(ty.TypeArgs) {
			return Shape{}, fmt.Errorf("shape %s expects %d dimension arguments, got %d",
				sd.Name, len(sd.DimParams), len(ty.TypeArgs))
		}
		hasPoly := ShapeDeclHasPolyFloat(shapeMap, sd)
		if ty.Prec != "" && !hasPoly {
			return Shape{}, fmt.Errorf("shape %s has no polymorphic 'Float' slots and cannot take precision modifier %q", sd.Name, ty.Prec)
		}
		childPolyKind := polyFloatKind
		if ty.Prec == "f64" {
			childPolyKind = KindFloat64
		} else if ty.Prec == "f32" {
			childPolyKind = KindFloat
		}
		shapePrec := ""
		if hasPoly {
			switch childPolyKind {
			case KindFloat64:
				shapePrec = "f64"
			case KindFloatLit:
				shapePrec = "poly"
			}
		}
		childSubst := map[string]string{}
		var resolvedArgs []string
		for i, dp := range sd.DimParams {
			conc, sym, err := evalDimSpec(ty.TypeArgs[i], dims, symSubst, anonCounter, allowSymbolic)
			if err != nil {
				return Shape{}, err
			}
			if conc > 0 {
				s := strconv.Itoa(conc)
				childSubst[dp] = s
				resolvedArgs = append(resolvedArgs, s)
			} else {
				childSubst[dp] = sym
				resolvedArgs = append(resolvedArgs, sym)
			}
		}
		slotNames := make([]string, len(sd.Slots))
		slotShapes := make([]Shape, len(sd.Slots))
		for i, sl := range sd.Slots {
			sh, err := resolveTypeExprRec(shapeMap, sl.Type, dims, childSubst, childPolyKind, anonCounter, allowSymbolic)
			if err != nil {
				return Shape{}, err
			}
			slotNames[i] = sl.Name
			slotShapes[i] = sh
		}
		return NominalShapeWithPrec(sd.Name, shapePrec, resolvedArgs, slotNames, slotShapes), nil

	case ast.TypeArray:
		// Also handle 1-param parameterized shape if unnormalized (e.g. from `-in` CLI string):
		if ty.Elem != nil && ty.Elem.Kind == ast.TypeNamed && len(ty.Elem.TypeArgs) == 0 {
			if sd, ok := shapeMap[ty.Elem.Name]; ok && len(sd.DimParams) == 1 {
				norm := ast.TypeExpr{
					Kind:     ast.TypeNamed,
					Name:     ty.Elem.Name,
					TypeArgs: []ast.DimSpec{ty.Dim},
					Prec:     ty.Elem.Prec,
				}
				return resolveTypeExprRec(shapeMap, norm, dims, symSubst, polyFloatKind, anonCounter, allowSymbolic)
			}
		}
		conc, sym, err := evalDimSpec(ty.Dim, dims, symSubst, anonCounter, allowSymbolic)
		if err != nil {
			return Shape{}, err
		}
		elSh, err := resolveTypeExprRec(shapeMap, *ty.Elem, dims, symSubst, polyFloatKind, anonCounter, allowSymbolic)
		if err != nil {
			return Shape{}, err
		}
		if conc > 0 {
			return ArrayShape(conc, elSh), nil
		}
		return SymbolicArrayShape(sym, elSh), nil
	}
	return Shape{}, fmt.Errorf("unsupported TypeExpr %+v", ty)
}

// ParseShapeSpecWithCorpus parses a Value Smalltalk type annotation string (e.g. `Complex[4]`, `{ f32. f32 }`, `f32`)
// against `c`'s declared shapes.
func ParseShapeSpecWithCorpus(c *ast.Corpus, spec string) (Shape, error) {
	ty, err := ast.ParseTypeExprString(strings.TrimSpace(spec), true)
	if err != nil {
		return Shape{}, err
	}
	anon := 0
	return ResolveTypeExpr(c, ty, nil, &anon, false)
}

// ParseShapeSpec parses a standalone Value Smalltalk type string without custom shapes.
func ParseShapeSpec(spec string) (Shape, error) {
	return ParseShapeSpecWithCorpus(nil, spec)
}

// ParseDimsFlag parses `-dims` specifications like `"N=1024,M=64"` or `"1024"`.
func ParseDimsFlag(spec string) (named map[string]int, positional []int, err error) {
	named = map[string]int{}
	if strings.TrimSpace(spec) == "" {
		return named, nil, nil
	}
	for _, part := range strings.Split(spec, ",") {
		p := strings.TrimSpace(part)
		if p == "" {
			continue
		}
		if eq := strings.IndexByte(p, '='); eq >= 0 {
			k := strings.TrimSpace(p[:eq])
			vStr := strings.TrimSpace(p[eq+1:])
			n, convErr := strconv.Atoi(vStr)
			if k == "" || convErr != nil || n <= 0 {
				return nil, nil, fmt.Errorf("invalid dimension binding %q in -dims (expected 'N=1024')", p)
			}
			named[k] = n
		} else {
			n, convErr := strconv.Atoi(p)
			if convErr != nil || n <= 0 {
				return nil, nil, fmt.Errorf("invalid dimension %q in -dims (expected positive integer or 'N=1024')", p)
			}
			positional = append(positional, n)
		}
	}
	return named, positional, nil
}

func collectKernelDimKeys(kd ast.KernelDecl) (orderedKeys []string, seenKey map[string]bool) {
	seenKey = map[string]bool{}
	anonCount := 0
	var scan func(t ast.TypeExpr, allowAnon bool)
	scan = func(t ast.TypeExpr, allowAnon bool) {
		switch t.Kind {
		case ast.TypeArray:
			if t.Dim.IsEmpty {
				if allowAnon {
					k := fmt.Sprintf("_anon_%d", anonCount)
					anonCount++
					orderedKeys = append(orderedKeys, k)
				}
			} else {
				for _, atom := range t.Dim.Atoms {
					if _, err := strconv.Atoi(atom); err != nil && !seenKey[atom] {
						seenKey[atom] = true
						orderedKeys = append(orderedKeys, atom)
					}
				}
			}
			if t.Elem != nil {
				scan(*t.Elem, allowAnon)
			}
		case ast.TypeNamed:
			for _, arg := range t.TypeArgs {
				for _, atom := range arg.Atoms {
					if _, err := strconv.Atoi(atom); err != nil && !seenKey[atom] {
						seenKey[atom] = true
						orderedKeys = append(orderedKeys, atom)
					}
				}
			}
		case ast.TypeTuple:
			for _, el := range t.Tuple {
				scan(el, allowAnon)
			}
		}
	}
	for _, p := range kd.Params {
		scan(p.Type, true)
	}
	scan(kd.ReturnType, false)
	return orderedKeys, seenKey
}

// SpecializeKernelDims binds symbolic and unindexed `[]` dimensions of `kd` from a `-dims` flag string.
func SpecializeKernelDims(c *ast.Corpus, kd ast.KernelDecl, dimsFlag string) (inShapes []Shape, outShape Shape, err error) {
	named, positional, err := ParseDimsFlag(dimsFlag)
	if err != nil {
		return nil, Shape{}, err
	}
	orderedKeys, seenKey := collectKernelDimKeys(kd)

	if len(named) > 0 {
		var unknown []string
		for k := range named {
			if !seenKey[k] {
				unknown = append(unknown, k)
			}
		}
		if len(unknown) > 0 {
			sort.Strings(unknown)
			return nil, Shape{}, fmt.Errorf("kernel %s does not declare symbolic dimension %q in -dims", kd.Selector, unknown[0])
		}
	}

	dims := map[string]int{}
	for k, v := range named {
		dims[k] = v
	}
	posIdx := 0
	for _, k := range orderedKeys {
		if _, already := dims[k]; !already && posIdx < len(positional) {
			dims[k] = positional[posIdx]
			posIdx++
		}
	}
	if posIdx < len(positional) {
		return nil, Shape{}, fmt.Errorf("-dims provided %d positional values, but kernel %s has %d unbound dimensions",
			len(positional), kd.Selector, len(orderedKeys))
	}

	anonResolve := 0
	inShapes = make([]Shape, len(kd.Params))
	for i, p := range kd.Params {
		sh, err := ResolveTypeExpr(c, p.Type, dims, &anonResolve, false)
		if err != nil {
			return nil, Shape{}, fmt.Errorf("kernel %s parameter %q: %w", kd.Selector, p.Name, err)
		}
		inShapes[i] = sh
	}
	outShape, err = ResolveTypeExpr(c, kd.ReturnType, dims, &anonResolve, false)
	if err != nil {
		return nil, Shape{}, fmt.Errorf("kernel %s return type: %w", kd.Selector, err)
	}
	return inShapes, outShape, nil
}

// ValidateKernelConcreteSignature verifies that concrete `inShapes` and `outShape` satisfy `kd`'s declared parameter and return types.
func ValidateKernelConcreteSignature(c *ast.Corpus, kd ast.KernelDecl, inShapes []Shape, outShape Shape) error {
	if len(inShapes) != len(kd.Params) {
		return fmt.Errorf("kernel %s expects %d parameters, got %d", kd.Selector, len(kd.Params), len(inShapes))
	}
	var shapeMap map[string]ast.ShapeDecl
	if c != nil {
		shapeMap = c.ShapeMap()
	}
	dims := map[string]int{}
	anonBind := 0

	var bindFromShape func(t ast.TypeExpr, sh Shape) error
	bindFromShape = func(t ast.TypeExpr, sh Shape) error {
		switch t.Kind {
		case ast.TypeArray:
			// Also normalize `ShapeName[N]` written as `TypeArray` over 1-param `ShapeName`:
			if t.Elem != nil && t.Elem.Kind == ast.TypeNamed && len(t.Elem.TypeArgs) == 0 {
				if sd, ok := shapeMap[t.Elem.Name]; ok && len(sd.DimParams) == 1 {
					return bindFromShape(ast.TypeExpr{
						Kind:     ast.TypeNamed,
						Name:     t.Elem.Name,
						TypeArgs: []ast.DimSpec{t.Dim},
						Prec:     t.Elem.Prec,
					}, sh)
				}
			}
			if sh.Kind != KindArray {
				return nil
			}
			if t.Dim.IsEmpty {
				k := fmt.Sprintf("_anon_%d", anonBind)
				anonBind++
				dims[k] = sh.ArrayLen
			} else if len(t.Dim.Atoms) == 1 && sh.ArrayLen > 0 {
				atom := t.Dim.Atoms[0]
				if _, convErr := strconv.Atoi(atom); convErr != nil {
					if prev, exists := dims[atom]; exists && prev != sh.ArrayLen {
						return fmt.Errorf("dimension %s mismatch: saw %d and %d", atom, prev, sh.ArrayLen)
					}
					dims[atom] = sh.ArrayLen
				}
			} else if len(t.Dim.Atoms) > 1 && sh.ArrayLen > 0 {
				sym, val, solved, sErr := solveSingleUnknownConcreteDim(t.Dim.Atoms, sh.ArrayLen, dims, nil)
				if sErr != nil {
					return sErr
				}
				if solved {
					if prev, exists := dims[sym]; exists && prev != val {
						return fmt.Errorf("dimension %s mismatch: saw %d and %d", sym, prev, val)
					}
					dims[sym] = val
				}
			}
			if t.Elem != nil && sh.Elem != nil {
				return bindFromShape(*t.Elem, *sh.Elem)
			}
		case ast.TypeNamed:
			if sh.Kind == KindShape && sh.ShapeName == t.Name && len(t.TypeArgs) == len(sh.TypeArgs) {
				for i, ta := range t.TypeArgs {
					if n, convErr := strconv.Atoi(sh.TypeArgs[i]); convErr == nil && n > 0 {
						sym, val, solved, sErr := solveSingleUnknownConcreteDim(ta.Atoms, n, dims, nil)
						if sErr != nil {
							return sErr
						}
						if solved {
							if prev, exists := dims[sym]; exists && prev != val {
								return fmt.Errorf("dimension %s mismatch: saw %d and %d", sym, prev, val)
							}
							dims[sym] = val
						}
					}
				}
			}
		case ast.TypeTuple:
			cur := sh
			for i := 0; i < len(t.Tuple); i++ {
				if i < len(t.Tuple)-1 {
					if cur.Kind != KindPair {
						return nil
					}
					if err := bindFromShape(t.Tuple[i], *cur.Left); err != nil {
						return err
					}
					cur = *cur.Right
				} else {
					if err := bindFromShape(t.Tuple[i], cur); err != nil {
						return err
					}
				}
			}
		}
		return nil
	}

	for i, p := range kd.Params {
		if err := bindFromShape(p.Type, inShapes[i]); err != nil {
			return fmt.Errorf("kernel %s parameter %q: %w", kd.Selector, p.Name, err)
		}
	}

	anonResolve := 0
	for i, p := range kd.Params {
		wantIn, err := ResolveTypeExpr(c, p.Type, dims, &anonResolve, false)
		if err != nil {
			return fmt.Errorf("kernel %s parameter %q: %w", kd.Selector, p.Name, err)
		}
		if !wantIn.Equal(inShapes[i]) {
			return fmt.Errorf("kernel %s parameter %q declared type %s does not match %s",
				kd.Selector, p.Name, wantIn.String(), inShapes[i].String())
		}
	}
	wantOut, err := ResolveTypeExpr(c, kd.ReturnType, dims, &anonResolve, false)
	if err != nil {
		return fmt.Errorf("kernel %s return type: %w", kd.Selector, err)
	}
	if !wantOut.Equal(outShape) {
		return fmt.Errorf("kernel %s declared return type %s does not match %s",
			kd.Selector, wantOut.String(), outShape.String())
	}
	return nil
}

func bindKernelDimsFromJSON(c *ast.Corpus, kd ast.KernelDecl, rawIns []any) (map[string]int, error) {
	if len(rawIns) != len(kd.Params) {
		return nil, fmt.Errorf("kernel %s expects %d inputs, fixture has %d",
			kd.Selector, len(kd.Params), len(rawIns))
	}
	shapeMap := c.ShapeMap()
	dims := map[string]int{}
	anonBind := 0

	// expand rewrites dimension atoms through `subst` (a parameterized shape's dim params -> the atoms of the
	// enclosing type's arguments) and splits products, yielding atoms in the kernel's own dimension names.
	// Inside a shape (`scoped`), an atom that is neither numeric nor a dim param has no kernel-level meaning.
	expand := func(atoms []string, subst map[string][]string, scoped bool) ([]string, bool) {
		var out []string
		for _, atom := range atoms {
			for _, part := range strings.Split(atom, "*") {
				part = strings.TrimSpace(part)
				if rep, ok := subst[part]; ok {
					out = append(out, rep...)
				} else if _, numErr := strconv.Atoi(part); numErr == nil || !scoped {
					out = append(out, part)
				} else {
					return nil, false
				}
			}
		}
		return out, true
	}
	// bindDimFromLen solves an array dimension such as `N`, `3*N` or `N*N` for its one unbound symbol, given
	// the fixture array's length. Dimensions with several unbound symbols are left for another input to bind.
	bindDimFromLen := func(atoms []string, n int) error {
		known := 1
		unknown := ""
		power := 0
		for _, atom := range atoms {
			v, numErr := strconv.Atoi(atom)
			if numErr != nil {
				bound, ok := dims[atom]
				if !ok {
					if unknown != "" && unknown != atom {
						return nil
					}
					unknown = atom
					power++
					continue
				}
				v = bound
			}
			if v <= 0 || known > MaxArrayLen/v {
				return nil // reported with a precise message when the type is resolved
			}
			known *= v
		}
		if unknown == "" {
			return nil // fully bound: a length mismatch is reported when the value is parsed
		}
		dimStr := strings.Join(atoms, "*")
		if n%known != 0 {
			return fmt.Errorf("array length %d does not fit dimension %s", n, dimStr)
		}
		q := n / known
		root := int(math.Round(math.Pow(float64(q), 1/float64(power))))
		check := 1
		for i := 0; i < power; i++ {
			check *= root
		}
		if root <= 0 || check != q {
			return fmt.Errorf("array length %d does not fit dimension %s (no integer %s)", n, dimStr, unknown)
		}
		dims[unknown] = root
		return nil
	}
	// shapeSlotRaws picks a shape's slot values out of any encoding ParseJSONValueAs accepts.
	shapeSlotRaws := func(sd ast.ShapeDecl, raw any) []any {
		obj, isObj := raw.(map[string]any)
		if !isObj {
			return nil
		}
		named := make([]any, len(sd.Slots))
		allNamed := true
		for i, sl := range sd.Slots {
			v, ok := obj[sl.Name]
			if !ok {
				allNamed = false
				break
			}
			named[i] = v
		}
		if allNamed {
			return named
		}
		if tup, ok := obj["tuple"].([]any); ok && len(tup) == len(sd.Slots) {
			return tup
		}
		if _, ok := obj["pair"]; ok && len(sd.Slots) >= 2 {
			if items, err := unpackRightNestedJSONPairs(raw, len(sd.Slots)); err == nil {
				return items
			}
		}
		return nil
	}

	var bindType func(t ast.TypeExpr, raw any, subst map[string][]string, scoped bool) error
	bindType = func(t ast.TypeExpr, raw any, subst map[string][]string, scoped bool) error {
		switch t.Kind {
		case ast.TypeArray:
			arr, ok := raw.([]any)
			if !ok {
				return fmt.Errorf("expected JSON array for %s, got %T", ast.FormatTypeExpr(t), raw)
			}
			if len(arr) == 0 {
				return fmt.Errorf("empty arrays are disallowed in Laminate")
			}
			if t.Dim.IsEmpty {
				if !scoped {
					k := fmt.Sprintf("_anon_%d", anonBind)
					anonBind++
					dims[k] = len(arr)
				}
			} else if atoms, ok := expand(t.Dim.Atoms, subst, scoped); ok {
				if len(atoms) == 1 {
					if _, numErr := strconv.Atoi(atoms[0]); numErr != nil {
						if prev, exists := dims[atoms[0]]; exists && prev != len(arr) {
							return fmt.Errorf("dimension %s mismatch: saw length %d and %d", atoms[0], prev, len(arr))
						}
					}
				}
				if err := bindDimFromLen(atoms, len(arr)); err != nil {
					return err
				}
			} else if len(t.Dim.Atoms) > 1 {
				sym, val, solved, sErr := solveSingleUnknownConcreteDim(t.Dim.Atoms, len(arr), dims, nil)
				if sErr != nil {
					return sErr
				}
				if solved {
					if prev, exists := dims[sym]; exists && prev != val {
						return fmt.Errorf("dimension %s mismatch: saw %d and %d", sym, prev, val)
					}
					dims[sym] = val
				}
			}
			if t.Elem != nil {
				return bindType(*t.Elem, arr[0], subst, scoped)
			}
		case ast.TypeNamed:
			sd, ok := shapeMap[t.Name]
			if !ok {
				return nil
			}
			inner := map[string][]string{}
			if len(sd.DimParams) == len(t.TypeArgs) {
				for i, dp := range sd.DimParams {
					if atoms, ok := expand(t.TypeArgs[i].Atoms, subst, scoped); ok {
						inner[dp] = atoms
					}
				}
			}
			slotRaws := shapeSlotRaws(sd, raw)
			if slotRaws == nil {
				return nil // malformed encodings are reported when the value is parsed
			}
			for i, sl := range sd.Slots {
				if err := bindType(sl.Type, slotRaws[i], inner, true); err != nil {
					return err
				}
			}
		case ast.TypeTuple:
			if obj, isObj := raw.(map[string]any); isObj {
				if tup, hasTup := obj["tuple"].([]any); hasTup && len(tup) == len(t.Tuple) {
					for i := range t.Tuple {
						if err := bindType(t.Tuple[i], tup[i], subst, scoped); err != nil {
							return err
						}
					}
				} else if _, hasPair := obj["pair"]; hasPair && len(t.Tuple) >= 2 {
					rawItems, err := unpackRightNestedJSONPairs(raw, len(t.Tuple))
					if err != nil {
						return err
					}
					for i := range t.Tuple {
						if err := bindType(t.Tuple[i], rawItems[i], subst, scoped); err != nil {
							return err
						}
					}
				}
			}
		}
		return nil
	}
	bindFromRaw := func(t ast.TypeExpr, raw any) error {
		return bindType(t, raw, nil, false)
	}

	// Two passes: a dimension such as `M*N` can only be solved once another input has bound `M`.
	for i, p := range kd.Params {
		if err := bindFromRaw(p.Type, rawIns[i]); err != nil {
			return nil, fmt.Errorf("input %d (%s): %w", i, p.Name, err)
		}
	}
	anonBind = 0
	for i, p := range kd.Params {
		if err := bindFromRaw(p.Type, rawIns[i]); err != nil {
			return nil, fmt.Errorf("input %d (%s): %w", i, p.Name, err)
		}
	}
	return dims, nil
}

// ResizeKernelFromJSON binds secondary dimensions from a JSON fixture's inputs while overriding the kernel's
// primary symbolic (or unindexed `[]`) dimension to `newN`, leaving fixed concrete inner dimensions untouched.
func ResizeKernelFromJSON(c *ast.Corpus, kd ast.KernelDecl, rawIns []any, newN int) (inShapes []Shape, outShape Shape, err error) {
	if newN <= 0 {
		return nil, Shape{}, fmt.Errorf("-resize-arrays requires a positive length, got %d", newN)
	}
	dims, err := bindKernelDimsFromJSON(c, kd, rawIns)
	if err != nil {
		return nil, Shape{}, err
	}
	orderedKeys, _ := collectKernelDimKeys(kd)
	if len(orderedKeys) == 0 {
		return nil, Shape{}, fmt.Errorf("kernel %s has no symbolic or unindexed array dimensions to resize with -resize-arrays", kd.Selector)
	}
	dims[orderedKeys[0]] = newN
	anonResolve := 0
	inShapes = make([]Shape, len(kd.Params))
	for i, p := range kd.Params {
		sh, err := ResolveTypeExpr(c, p.Type, dims, &anonResolve, false)
		if err != nil {
			return nil, Shape{}, fmt.Errorf("input %d (%s): %w", i, p.Name, err)
		}
		inShapes[i] = sh
	}
	outShape, err = ResolveTypeExpr(c, kd.ReturnType, dims, &anonResolve, false)
	if err != nil {
		return nil, Shape{}, fmt.Errorf("return type: %w", err)
	}
	return inShapes, outShape, nil
}

// SpecializeKernelFromJSON binds symbolic dimensions from a JSON test fixture's input values and parses typed inputs + expected output.
func SpecializeKernelFromJSON(c *ast.Corpus, kd ast.KernelDecl, rawIns []any, rawOut any) ([]Value, []Shape, Value, Shape, error) {
	dims, err := bindKernelDimsFromJSON(c, kd, rawIns)
	if err != nil {
		return nil, nil, Value{}, Shape{}, err
	}

	anonResolve := 0
	inShapes := make([]Shape, len(kd.Params))
	inVals := make([]Value, len(kd.Params))
	for i, p := range kd.Params {
		sh, err := ResolveTypeExpr(c, p.Type, dims, &anonResolve, false)
		if err != nil {
			return nil, nil, Value{}, Shape{}, fmt.Errorf("input %d (%s): %w", i, p.Name, err)
		}
		inShapes[i] = sh
		iv, err := ParseJSONValueAs(rawIns[i], sh)
		if err != nil {
			return nil, nil, Value{}, Shape{}, fmt.Errorf("input %d (%s): %w", i, p.Name, err)
		}
		inVals[i] = iv
	}
	outShape, err := ResolveTypeExpr(c, kd.ReturnType, dims, &anonResolve, false)
	if err != nil {
		return nil, nil, Value{}, Shape{}, fmt.Errorf("return type: %w", err)
	}
	var wantOut Value
	if rawOut != nil {
		// Allow empty placeholder `[]` in W_dyn-only probes where output isn't compared.
		if rawSlice, isSlice := rawOut.([]any); isSlice && len(rawSlice) == 0 {
			wantOut = Value{Shape: outShape}
		} else {
			wantOut, err = ParseJSONValueAs(rawOut, outShape)
			if err != nil {
				return nil, nil, Value{}, Shape{}, fmt.Errorf("output: %w", err)
			}
		}
	}
	return inVals, inShapes, wantOut, outShape, nil
}

// IsPlaceholderOutJSON reports whether a problems.json `out` field is the explicit `[]` W_dyn-only placeholder.
// Omitted (`nil`) `out` fields are not valid placeholders in `lam check`.
func IsPlaceholderOutJSON(rawOut any) bool {
	rawSlice, isSlice := rawOut.([]any)
	return isSlice && len(rawSlice) == 0
}

// ParseJSONValueAs decodes `raw` JSON into a Value matching `target` Shape.
func ParseJSONValueAs(raw any, target Shape) (Value, error) {
	switch target.Kind {
	case KindZeroCot:
		return ZeroCotVal(), nil
	case KindFloat:
		f, ok := parseSpecialJSONFloat(raw)
		if !ok {
			return Value{}, fmt.Errorf("expected float number, got %T (%v)", raw, raw)
		}
		return FloatVal64(f), nil
	case KindFloat64:
		f, ok := parseSpecialJSONFloat(raw)
		if !ok {
			return Value{}, fmt.Errorf("expected float number for f64, got %T (%v)", raw, raw)
		}
		return Float64Val(f), nil
	case KindInt:
		switch v := raw.(type) {
		case int:
			return IntVal(int32(v)), nil
		case int32:
			return IntVal(v), nil
		case int64:
			return IntVal(int32(v)), nil
		case float64:
			iv, err := jsonNumberToI32(v)
			if err != nil {
				return Value{}, err
			}
			return IntVal(iv), nil
		case map[string]any:
			if raw, ok := v["int"]; ok {
				f, ok := raw.(float64)
				if !ok {
					return Value{}, fmt.Errorf("expected number in {\"int\": ...}")
				}
				iv, err := jsonNumberToI32(f)
				if err != nil {
					return Value{}, err
				}
				return IntVal(iv), nil
			}
		}
		return Value{}, fmt.Errorf("expected integer or {\"int\": N} for i32, got %v", raw)
	case KindBool:
		b, ok := raw.(bool)
		if !ok {
			return Value{}, fmt.Errorf("expected bool, got %T (%v)", raw, raw)
		}
		return BoolVal(b), nil
	case KindPair:
		obj, ok := raw.(map[string]any)
		if !ok {
			return Value{}, fmt.Errorf("expected pair/tuple object for %s, got %v", target.String(), raw)
		}
		if pv, hasPair := obj["pair"]; hasPair {
			arr, ok := pv.([]any)
			if !ok || len(arr) != 2 {
				return Value{}, fmt.Errorf("expected 2-element list in {\"pair\": [a, b]}")
			}
			l, err := ParseJSONValueAs(arr[0], *target.Left)
			if err != nil {
				return Value{}, err
			}
			r, err := ParseJSONValueAs(arr[1], *target.Right)
			if err != nil {
				return Value{}, err
			}
			return PairVal(l, r)
		}
		if tv, hasTup := obj["tuple"]; hasTup {
			arr, ok := tv.([]any)
			if !ok || len(arr) < 2 {
				return Value{}, fmt.Errorf("expected >=2 elements in {\"tuple\": [...]}")
			}
			return parseTupleSliceAsPair(arr, target)
		}
		return Value{}, fmt.Errorf("expected {\"pair\": ...} or {\"tuple\": ...} for %s, got %v", target.String(), obj)

	case KindShape:
		obj, ok := raw.(map[string]any)
		if !ok {
			return Value{}, fmt.Errorf("expected JSON object for shape %s, got %T", target.ShapeName, raw)
		}
		// 1. Idiomatic named-slot JSON object `{"re": -2.0, "im": 0.0}` (ZeroCot slots may be null or omitted):
		allNamedPresent := true
		anyNamedPresent := false
		for i, sn := range target.SlotNames {
			if _, ok := obj[sn]; ok {
				anyNamedPresent = true
			} else if target.SlotShapes[i].Kind != KindZeroCot {
				allNamedPresent = false
				break
			}
		}
		if allNamedPresent && (anyNamedPresent || len(target.SlotNames) == 1 && target.SlotShapes[0].Kind == KindZeroCot) {
			fields := make([]Value, len(target.SlotNames))
			for i, sn := range target.SlotNames {
				if target.SlotShapes[i].Kind == KindZeroCot {
					fields[i] = ZeroCotVal()
					continue
				}
				fv, err := ParseJSONValueAs(obj[sn], target.SlotShapes[i])
				if err != nil {
					return Value{}, fmt.Errorf("%s.%s: %w", target.ShapeName, sn, err)
				}
				fields[i] = fv
			}
			return ShapeVal(target, fields)
		}
		// 2. Flat `{"tuple": [s0, s1, ...]}`:
		if tv, hasTup := obj["tuple"].([]any); hasTup && len(tv) == len(target.SlotShapes) {
			fields := make([]Value, len(target.SlotShapes))
			for i := range target.SlotShapes {
				fv, err := ParseJSONValueAs(tv[i], target.SlotShapes[i])
				if err != nil {
					return Value{}, err
				}
				fields[i] = fv
			}
			return ShapeVal(target, fields)
		}
		// 3. Right-nested `{"pair": [s0, ...]}` matching `k >= 2` slots:
		if _, hasPair := obj["pair"]; hasPair && len(target.SlotShapes) >= 2 {
			rawItems, err := unpackRightNestedJSONPairs(raw, len(target.SlotShapes))
			if err != nil {
				return Value{}, err
			}
			fields := make([]Value, len(target.SlotShapes))
			for i := range target.SlotShapes {
				fv, err := ParseJSONValueAs(rawItems[i], target.SlotShapes[i])
				if err != nil {
					return Value{}, err
				}
				fields[i] = fv
			}
			return ShapeVal(target, fields)
		}
		return Value{}, fmt.Errorf("JSON object %v does not match shape %s slots %v", obj, target.ShapeName, target.SlotNames)

	case KindArray:
		arr, ok := raw.([]any)
		if !ok {
			return Value{}, fmt.Errorf("expected JSON array for %s, got %T", target.String(), raw)
		}
		if len(arr) != target.ArrayLen {
			return Value{}, fmt.Errorf("array length mismatch for %s: expected %d, got %d",
				target.String(), target.ArrayLen, len(arr))
		}
		elems := make([]Value, len(arr))
		for i, item := range arr {
			ev, err := ParseJSONValueAs(item, *target.Elem)
			if err != nil {
				return Value{}, fmt.Errorf("[%d]: %w", i, err)
			}
			elems[i] = ev
		}
		return ArrayVal(elems)
	}
	return Value{}, fmt.Errorf("unsupported target shape %s", target.String())
}

// jsonNumberToI32 converts a fixture number to i32, rejecting fractional and out-of-range values instead of
// silently truncating or wrapping them (which would run the test on inputs other than the ones written).
func jsonNumberToI32(f float64) (int32, error) {
	if math.IsNaN(f) || f != math.Trunc(f) {
		return 0, fmt.Errorf("expected integer for i32, got %v", f)
	}
	if f < math.MinInt32 || f > math.MaxInt32 {
		return 0, fmt.Errorf("integer %v is out of range for i32 [%d, %d]", f, math.MinInt32, math.MaxInt32)
	}
	return int32(f), nil
}

func parseTupleSliceAsPair(items []any, target Shape) (Value, error) {
	if len(items) == 2 {
		l, err := ParseJSONValueAs(items[0], *target.Left)
		if err != nil {
			return Value{}, err
		}
		r, err := ParseJSONValueAs(items[1], *target.Right)
		if err != nil {
			return Value{}, err
		}
		return PairVal(l, r)
	}
	if target.Right.Kind != KindPair {
		return Value{}, fmt.Errorf("tuple arity mismatch against %s", target.String())
	}
	l, err := ParseJSONValueAs(items[0], *target.Left)
	if err != nil {
		return Value{}, err
	}
	r, err := parseTupleSliceAsPair(items[1:], *target.Right)
	if err != nil {
		return Value{}, err
	}
	return PairVal(l, r)
}

func unpackRightNestedJSONPairs(raw any, k int) ([]any, error) {
	if k == 1 {
		return []any{raw}, nil
	}
	obj, ok := raw.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("expected {\"pair\": ...}, got %v", raw)
	}
	arr, ok := obj["pair"].([]any)
	if !ok || len(arr) != 2 {
		return nil, fmt.Errorf("expected 2-element {\"pair\": [a, b]}")
	}
	tail, err := unpackRightNestedJSONPairs(arr[1], k-1)
	if err != nil {
		return nil, err
	}
	return append([]any{arr[0]}, tail...), nil
}
