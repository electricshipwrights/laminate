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
	KindFloat   Kind = iota // 32-bit float (`f32`)
	KindInt                 // 32-bit signed integer (`i32`)
	KindBool                // boolean (`bool`)
	KindZeroCot             // 0-byte inactive cotangent unit (`ZeroCot`)
	KindPair                // compile-time right-nested anonymous Tuple `{ a. b }`
	KindShape               // nominal `shape Name { ... }` struct
	KindArray               // dense homogeneous array `Elem[N]`
	KindQuot                // compile-time block closure `[ :x | ... ]`
)

// Shape describes the static unboxed layout of any data value (excluding KindQuot).
type Shape struct {
	Kind       Kind
	Left       *Shape   // KindPair
	Right      *Shape   // KindPair
	Elem       *Shape   // KindArray
	ArrayLen   int      // KindArray concrete length (> 0), or 0 when symbolic
	DimSym     string   // KindArray symbolic dimension expression when ArrayLen == 0 (e.g. "N", "N*N")
	ShapeName  string   // KindShape nominal shape name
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
	}
	return cur
}

func NominalShape(name string, typeArgs []string, slotNames []string, slotShapes []Shape) Shape {
	return Shape{
		Kind:       KindShape,
		ShapeName:  name,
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
	case KindFloat, KindInt, KindBool, KindZeroCot:
		return true
	case KindPair:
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

// ReceiverTypeName returns the concrete receiver class/shape name used for §3.1 static dispatch.
func (s Shape) ReceiverTypeName() string {
	switch s.Kind {
	case KindFloat:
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
	switch s.Kind {
	case KindFloat:
		return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f32"}
	case KindInt:
		return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "i32"}
	case KindBool:
		return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "bool"}
	case KindZeroCot:
		return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
	case KindPair:
		// Flatten right-nested spine `{ a. { b. c } }` -> `{ a. b. c }` for clean formatting.
		var elems []ast.TypeExpr
		cur := &s
		for cur.Kind == KindPair {
			elems = append(elems, ShapeToTypeExpr(*cur.Left))
			cur = cur.Right
		}
		elems = append(elems, ShapeToTypeExpr(*cur))
		return ast.TypeExpr{Kind: ast.TypeTuple, Tuple: elems}
	case KindShape:
		var targs []ast.DimSpec
		for _, a := range s.TypeArgs {
			targs = append(targs, parseDimStringToSpec(a))
		}
		return ast.TypeExpr{Kind: ast.TypeNamed, Name: s.ShapeName, TypeArgs: targs}
	case KindArray:
		el := ShapeToTypeExpr(*s.Elem)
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
	case KindFloat:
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
	return resolveTypeExprRec(shapeMap, ty, dims, nil, anonCounter, allowSymbolic)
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

func resolveTypeExprRec(shapeMap map[string]ast.ShapeDecl, ty ast.TypeExpr, dims map[string]int, symSubst map[string]string, anonCounter *int, allowSymbolic bool) (Shape, error) {
	switch ty.Kind {
	case ast.TypeBuiltin:
		switch ty.Name {
		case "f32", "Float":
			return ScalarShape(KindFloat), nil
		case "f64":
			return Shape{}, fmt.Errorf("f64 precision is not yet supported in Phase 1 Step 1 (lands in Step 2)")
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
			sh, err := resolveTypeExprRec(shapeMap, el, dims, symSubst, anonCounter, allowSymbolic)
			if err != nil {
				return Shape{}, err
			}
			elems[i] = sh
		}
		return TupleShape(elems), nil

	case ast.TypeNamed:
		if ty.Prec == "f64" {
			return Shape{}, fmt.Errorf("'%s f64' precision is not yet supported in Phase 1 Step 1 (lands in Step 2)", ty.Name)
		}
		sd, ok := shapeMap[ty.Name]
		if !ok {
			return Shape{}, fmt.Errorf("unknown shape %q", ty.Name)
		}
		if len(sd.DimParams) != len(ty.TypeArgs) {
			return Shape{}, fmt.Errorf("shape %s expects %d dimension arguments, got %d",
				sd.Name, len(sd.DimParams), len(ty.TypeArgs))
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
			sh, err := resolveTypeExprRec(shapeMap, sl.Type, dims, childSubst, anonCounter, allowSymbolic)
			if err != nil {
				return Shape{}, err
			}
			slotNames[i] = sl.Name
			slotShapes[i] = sh
		}
		return NominalShape(sd.Name, resolvedArgs, slotNames, slotShapes), nil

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
				return resolveTypeExprRec(shapeMap, norm, dims, symSubst, anonCounter, allowSymbolic)
			}
		}
		conc, sym, err := evalDimSpec(ty.Dim, dims, symSubst, anonCounter, allowSymbolic)
		if err != nil {
			return Shape{}, err
		}
		elSh, err := resolveTypeExprRec(shapeMap, *ty.Elem, dims, symSubst, anonCounter, allowSymbolic)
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
		f, ok := raw.(float64)
		if !ok {
			return Value{}, fmt.Errorf("expected float number, got %T (%v)", raw, raw)
		}
		return FloatVal(float32(f)), nil
	case KindInt:
		switch v := raw.(type) {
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
		// 1. Idiomatic named-slot JSON object `{"re": -2.0, "im": 0.0}`:
		allNamedPresent := true
		for _, sn := range target.SlotNames {
			if _, ok := obj[sn]; !ok {
				allNamedPresent = false
				break
			}
		}
		if allNamedPresent {
			fields := make([]Value, len(target.SlotNames))
			for i, sn := range target.SlotNames {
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
