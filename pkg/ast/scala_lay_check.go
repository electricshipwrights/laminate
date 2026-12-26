package ast

import (
	"fmt"
	"strconv"
	"strings"
)

// =============================================================================
// Resolved Static `.lay` Types & Symbolic Dimension Witnesses (`Pass 0` / `Pass 1`)
// =============================================================================

type LayTypeKind int

const (
	LayF32 LayTypeKind = iota
	LayF64
	LayFloatLit // bare float literal constrained via `*layFloatMeta`
	LayI32
	LayBool
	LayTypeVar   // `[T: Float]` or `[T: Val]`
	LayTuple     // `(T1, ..., Tk)` (`k >= 2`)
	LayArr       // `Arr[Elem, Len]` (`Len >= 1`)
	LayView      // `View[Elem, Dim]` (`0` DRAM, `0` dispatches)
	LayBuf       // `Buf[Elem, Dim]`
	LayBuf2D     // `Buf2D[Elem, Rows, Cols]`
	LayStruct     // value `case class` (auto-lifted `.lam` `Name[T]` or typed `.lay` value struct)
	LayContainer  // buffer-bundle container `case class Name[C, F](...)`
	LayHalo       // `Halo.Periodic` | `Halo.Zero`
	LayOpaqueTape // `f.Tape[Params...]` Pass-0 opaque `@grad` forward-pass tape
)

// LayDimArg represents a static `.lay` buffer/view dimension (`N` symbolic runtime param or `K >= 1` integer literal).
type LayDimArg struct {
	Sym    string // symbolic dimension name (e.g. "N", "M") when IntVal == 0
	IntVal int    // > 0 for compile-time integer literal dimension
}

func (d LayDimArg) Equal(o LayDimArg) bool {
	return d.Sym == o.Sym && d.IntVal == o.IntVal
}

func (d LayDimArg) String() string {
	if d.IntVal > 0 {
		return strconv.Itoa(d.IntVal)
	}
	return d.Sym
}

func (d LayDimArg) ToDimSpec() DimSpec {
	if d.IntVal > 0 {
		return DimSpec{Atoms: []string{strconv.Itoa(d.IntVal)}}
	}
	return DimSpec{Atoms: []string{d.Sym}}
}

type laySelectPrecGuard struct {
	Meta *layFloatMeta
	Arm  int // 32 for `onF32`, 64 for `onF64`
}

type layLamLitSpan struct {
	Val    float64
	File   string
	Line   int
	Col    int
	Guards []laySelectPrecGuard
}

type layFloatMeta struct {
	id       int
	val      float64
	hasVal   bool // true when backed by a single `.lay` float literal
	file     string
	line     int
	col      int
	parent   *layFloatMeta
	resolved *LayType // `LayF32`, `LayF64`, or `LayTypeVar(ScalaBoundFloat)`
	lamSpans []layLamLitSpan
	guards   []laySelectPrecGuard
	callFile string
	callLine int
	callCol  int
}

func (m *layFloatMeta) find() *layFloatMeta {
	if m == nil {
		return nil
	}
	cur := m
	for cur.parent != nil {
		cur = cur.parent
	}
	return cur
}

type LayStructField struct {
	Name string
	Type LayType
}

type LayType struct {
	Kind        LayTypeKind
	Meta        *layFloatMeta       // `LayFloatLit`
	VarName     string              // `LayTypeVar`
	VarBound    ScalaTypeParamBound // `LayTypeVar` (`ScalaBoundFloat` or `ScalaBoundVal`)
	Elems       []LayType           // `LayTuple`
	Elem        *LayType            // `LayArr`, `LayView`, `LayBuf`, `LayBuf2D`
	ArrLen      int                 // `LayArr` (`>= 1`)
	Dim         LayDimArg           // `LayView`, `LayBuf`
	Rows        LayDimArg           // `LayBuf2D`
	Cols        LayDimArg           // `LayBuf2D`
	StructName  string              // `LayStruct`, `LayContainer`
	DisplayName string              // user-facing qualified name (`FacePair.Cot`, `quad1Img.Grad`, `quad1Img.Tape`)
	StructPkg   string              // owning package name
	IsAutoLam   bool                // true when `LayStruct` is an unrefined 1-param auto-lifted `.lam` `Name[T]`
	TapeTarget  *scalaLayDefSig     // `LayOpaqueTape` owning `@grad` target
	TapeIsStage bool                // `LayOpaqueTape` holds runtime buffers (`!IsValueType()`)
	TypeArgs    []LayType           // value type args on `LayStruct` / `LayContainer` / `LayOpaqueTape`
	DimArgs     []LayDimArg         // symbolic dim args on `LayContainer` / `LayStruct` / `LayOpaqueTape`
	Fields      []LayStructField    // resolved fields of `LayStruct` / `LayContainer`
}

func (t LayType) Deref() LayType {
	switch t.Kind {
	case LayFloatLit:
		if t.Meta != nil {
			root := t.Meta.find()
			if root.resolved != nil {
				return root.resolved.Deref()
			}
			out := t
			out.Meta = root
			return out
		}
	case LayTuple:
		els := make([]LayType, len(t.Elems))
		for i := range t.Elems {
			els[i] = t.Elems[i].Deref()
		}
		out := t
		out.Elems = els
		return out
	case LayArr, LayView, LayBuf, LayBuf2D:
		if t.Elem != nil {
			el := t.Elem.Deref()
			out := t
			out.Elem = &el
			return out
		}
	case LayStruct, LayContainer:
		targs := make([]LayType, len(t.TypeArgs))
		for i := range t.TypeArgs {
			targs[i] = t.TypeArgs[i].Deref()
		}
		flds := make([]LayStructField, len(t.Fields))
		for i := range t.Fields {
			flds[i] = LayStructField{Name: t.Fields[i].Name, Type: t.Fields[i].Type.Deref()}
		}
		out := t
		out.TypeArgs = targs
		out.Fields = flds
		return out
	case LayOpaqueTape:
		targs := make([]LayType, len(t.TypeArgs))
		for i := range t.TypeArgs {
			targs[i] = t.TypeArgs[i].Deref()
		}
		out := t
		out.TypeArgs = targs
		return out
	}
	return t
}

func formatLayTypeHeadAndArgs(head string, tps []ScalaTypeParam, dargs []LayDimArg, vargs []LayType) string {
	if len(dargs) == 0 && len(vargs) == 0 {
		return head
	}
	var parts []string
	if len(tps) == len(dargs)+len(vargs) {
		di, vi := 0, 0
		for _, tp := range tps {
			if tp.Bound == ScalaBoundDim {
				parts = append(parts, dargs[di].String())
				di++
			} else {
				parts = append(parts, vargs[vi].String())
				vi++
			}
		}
	} else {
		for _, d := range dargs {
			parts = append(parts, d.String())
		}
		for _, v := range vargs {
			parts = append(parts, v.String())
		}
	}
	return head + "[" + strings.Join(parts, ", ") + "]"
}

func (t LayType) String() string {
	t = t.Deref()
	switch t.Kind {
	case LayF32:
		return "F32"
	case LayF64:
		return "F64"
	case LayFloatLit:
		return "FloatLit"
	case LayI32:
		return "I32"
	case LayBool:
		return "Bool"
	case LayHalo:
		return "Halo"
	case LayTypeVar:
		return t.VarName
	case LayTuple:
		parts := make([]string, len(t.Elems))
		for i, el := range t.Elems {
			parts[i] = el.String()
		}
		return "(" + strings.Join(parts, ", ") + ")"
	case LayArr:
		return fmt.Sprintf("Arr[%s, %d]", t.Elem.String(), t.ArrLen)
	case LayView:
		return fmt.Sprintf("View[%s, %s]", t.Elem.String(), t.Dim.String())
	case LayBuf:
		return fmt.Sprintf("Buf[%s, %s]", t.Elem.String(), t.Dim.String())
	case LayBuf2D:
		return fmt.Sprintf("Buf2D[%s, %s, %s]", t.Elem.String(), t.Rows.String(), t.Cols.String())
	case LayStruct, LayContainer:
		head := formatScalaDisplayStructName(t.StructName, t.DisplayName)
		return formatLayTypeHeadAndArgs(head, nil, t.DimArgs, t.TypeArgs)
	case LayOpaqueTape:
		head := t.DisplayName
		if head == "" && t.TapeTarget != nil {
			head = t.TapeTarget.decl.Name + ".Tape"
		}
		var tps []ScalaTypeParam
		if t.TapeTarget != nil {
			tps = t.TapeTarget.typeParams
		}
		return formatLayTypeHeadAndArgs(head, tps, t.DimArgs, t.TypeArgs)
	}
	return "?"
}

func (t LayType) IsFloatScalar() bool {
	t = t.Deref()
	return t.Kind == LayF32 || t.Kind == LayF64 || t.Kind == LayFloatLit ||
		(t.Kind == LayTypeVar && t.VarBound == ScalaBoundFloat)
}

func (t LayType) IsValueType() bool {
	t = t.Deref()
	switch t.Kind {
	case LayF32, LayF64, LayFloatLit, LayI32, LayBool, LayTypeVar:
		return true
	case LayTuple:
		for _, el := range t.Elems {
			if !el.IsValueType() {
				return false
			}
		}
		return true
	case LayArr:
		return t.Elem != nil && t.Elem.IsValueType()
	case LayStruct:
		return true
	case LayOpaqueTape:
		return !t.TapeIsStage
	}
	return false
}

func (t LayType) HasView() bool {
	t = t.Deref()
	switch t.Kind {
	case LayView:
		return true
	case LayTuple:
		for _, el := range t.Elems {
			if el.HasView() {
				return true
			}
		}
	case LayStruct, LayContainer:
		for _, f := range t.Fields {
			if f.Type.HasView() {
				return true
			}
		}
	}
	return false
}

func (t LayType) HasRuntimeBuffer() bool {
	t = t.Deref()
	switch t.Kind {
	case LayBuf, LayBuf2D, LayContainer:
		return true
	case LayOpaqueTape:
		return t.TapeIsStage
	case LayTuple:
		for _, el := range t.Elems {
			if el.HasRuntimeBuffer() {
				return true
			}
		}
	}
	return false
}

func (t LayType) HasFloatLeaves() bool {
	t = t.Deref()
	switch t.Kind {
	case LayF32, LayF64, LayFloatLit:
		return true
	case LayTypeVar:
		return t.VarBound == ScalaBoundFloat
	case LayTuple:
		for _, el := range t.Elems {
			if el.HasFloatLeaves() {
				return true
			}
		}
	case LayArr, LayView, LayBuf, LayBuf2D:
		return t.Elem != nil && t.Elem.HasFloatLeaves()
	case LayStruct, LayContainer:
		for _, f := range t.Fields {
			if f.Type.HasFloatLeaves() {
				return true
			}
		}
	}
	return false
}

// IsMonoidValueType reports whether `t` is a per-thread value type whose leaves are all monoid-combinable scalars
// (`F32`, `F64`, `FloatLit`, `I32`, `Bool`, or `[T: Float]` / `[T: Val]`), suitable for `.reduce2d` accumulators.
func (t LayType) IsMonoidValueType() bool {
	t = t.Deref()
	switch t.Kind {
	case LayF32, LayF64, LayFloatLit, LayI32, LayBool, LayTypeVar:
		return true
	case LayTuple:
		for _, el := range t.Elems {
			if !el.IsMonoidValueType() {
				return false
			}
		}
		return len(t.Elems) > 0
	case LayArr:
		return t.Elem != nil && t.Elem.IsMonoidValueType()
	case LayStruct:
		for _, f := range t.Fields {
			if !f.Type.IsMonoidValueType() {
				return false
			}
		}
		return len(t.Fields) > 0
	}
	return false
}

func (t LayType) HasOnlyFloatLeaves() bool {
	t = t.Deref()
	switch t.Kind {
	case LayF32, LayF64, LayFloatLit:
		return true
	case LayTypeVar:
		return t.VarBound == ScalaBoundFloat
	case LayTuple:
		for _, el := range t.Elems {
			if !el.HasOnlyFloatLeaves() {
				return false
			}
		}
		return len(t.Elems) > 0
	case LayArr:
		return t.Elem != nil && t.Elem.HasOnlyFloatLeaves()
	case LayStruct:
		for _, f := range t.Fields {
			if !f.Type.HasOnlyFloatLeaves() {
				return false
			}
		}
		return len(t.Fields) > 0
	}
	return false
}

// layTypeIsPureFloatSolvesState reports whether `t` is a valid `Solver.solves` root/residual state
// (pure-float scalars, Arrs, value case classes, 1D/2D runtime buffers of pure-float value elements,
// pure-float container case classes, or tuples thereof, with zero I32/Bool/opaque leaves).
func layTypeIsPureFloatSolvesState(t LayType) bool {
	t = t.Deref()
	switch t.Kind {
	case LayF32, LayF64, LayFloatLit:
		return true
	case LayTypeVar:
		return t.VarBound == ScalaBoundFloat
	case LayArr:
		return t.Elem != nil && t.Elem.IsValueType() && t.Elem.HasOnlyFloatLeaves()
	case LayBuf, LayBuf2D:
		return t.Elem != nil && t.Elem.IsValueType() && t.Elem.HasOnlyFloatLeaves()
	case LayTuple:
		for _, el := range t.Elems {
			if !layTypeIsPureFloatSolvesState(el) {
				return false
			}
		}
		return len(t.Elems) > 0
	case LayStruct, LayContainer:
		for _, f := range t.Fields {
			if !layTypeIsPureFloatSolvesState(f.Type) {
				return false
			}
		}
		return len(t.Fields) > 0
	}
	return false
}

// ReceiverHead returns the nominal receiver tag used for `(ReceiverType, methodName)` extension coherence & lookup.
func (t LayType) ReceiverHead() string {
	t = t.Deref()
	switch t.Kind {
	case LayF32:
		return "F32"
	case LayF64:
		return "F64"
	case LayFloatLit:
		return "Float"
	case LayI32:
		return "I32"
	case LayBool:
		return "Bool"
	case LayArr:
		return "Arr"
	case LayView:
		return "View"
	case LayBuf:
		return "Buf"
	case LayBuf2D:
		return "Buf2D"
	case LayStruct, LayContainer:
		return t.StructName
	case LayTypeVar:
		if t.VarBound == ScalaBoundFloat {
			return "Float"
		}
	}
	return ""
}

// unifyLayTypes unifies `a` and `b`, resolving any `LayFloatLit` meta-variables in place while strictly
// rejecting implicit `F32` <-> `F64` conversions or `View` <-> `Buf` mismatches.
func unifyLayTypes(a, b LayType) (LayType, error) {
	a = a.Deref()
	b = b.Deref()

	if a.Kind == LayFloatLit && b.Kind == LayFloatLit {
		if a.Meta != nil && b.Meta != nil {
			ra, rb := a.Meta.find(), b.Meta.find()
			if ra != rb {
				rb.lamSpans = append(rb.lamSpans, ra.lamSpans...)
				ra.parent = rb
			}
			return LayType{Kind: LayFloatLit, Meta: rb}, nil
		}
		if a.Meta != nil {
			return a, nil
		}
		return b, nil
	}
	if a.Kind == LayFloatLit {
		if !b.IsFloatScalar() {
			return LayType{}, fmt.Errorf("type mismatch: expected %s, got float literal", b.String())
		}
		if a.Meta != nil {
			ra := a.Meta.find()
			bc := b
			ra.resolved = &bc
		}
		return b, nil
	}
	if b.Kind == LayFloatLit {
		if !a.IsFloatScalar() {
			return LayType{}, fmt.Errorf("type mismatch: expected %s, got float literal", a.String())
		}
		if b.Meta != nil {
			rb := b.Meta.find()
			ac := a
			rb.resolved = &ac
		}
		return a, nil
	}

	if a.Kind != b.Kind {
		if (a.Kind == LayF32 && b.Kind == LayF64) || (a.Kind == LayF64 && b.Kind == LayF32) {
			return LayType{}, fmt.Errorf("mixed float precision (%s vs %s); convert explicitly with '.toF64' or '.toF32'", a.String(), b.String())
		}
		return LayType{}, fmt.Errorf("type mismatch: %s vs %s", a.String(), b.String())
	}

	switch a.Kind {
	case LayF32, LayF64, LayI32, LayBool, LayHalo:
		return a, nil
	case LayTypeVar:
		if a.VarName != b.VarName {
			return LayType{}, fmt.Errorf("type parameter mismatch: %s vs %s", a.VarName, b.VarName)
		}
		return a, nil
	case LayTuple:
		if len(a.Elems) != len(b.Elems) {
			return LayType{}, fmt.Errorf("tuple arity mismatch: %s vs %s", a.String(), b.String())
		}
		els := make([]LayType, len(a.Elems))
		for i := range a.Elems {
			u, err := unifyLayTypes(a.Elems[i], b.Elems[i])
			if err != nil {
				return LayType{}, err
			}
			els[i] = u
		}
		return LayType{Kind: LayTuple, Elems: els}, nil
	case LayArr:
		if a.ArrLen != b.ArrLen {
			return LayType{}, fmt.Errorf("Arr length mismatch: %s vs %s", a.String(), b.String())
		}
		el, err := unifyLayTypes(*a.Elem, *b.Elem)
		if err != nil {
			return LayType{}, err
		}
		return LayType{Kind: LayArr, Elem: &el, ArrLen: a.ArrLen}, nil
	case LayView, LayBuf:
		if !a.Dim.Equal(b.Dim) {
			return LayType{}, fmt.Errorf("dimension mismatch: %s vs %s", a.String(), b.String())
		}
		el, err := unifyLayTypes(*a.Elem, *b.Elem)
		if err != nil {
			return LayType{}, err
		}
		return LayType{Kind: a.Kind, Elem: &el, Dim: a.Dim}, nil
	case LayBuf2D:
		if !a.Rows.Equal(b.Rows) || !a.Cols.Equal(b.Cols) {
			return LayType{}, fmt.Errorf("Buf2D dimension mismatch: %s vs %s", a.String(), b.String())
		}
		el, err := unifyLayTypes(*a.Elem, *b.Elem)
		if err != nil {
			return LayType{}, err
		}
		return LayType{Kind: LayBuf2D, Elem: &el, Rows: a.Rows, Cols: a.Cols}, nil
	case LayStruct:
		if a.StructName != b.StructName || len(a.Fields) != len(b.Fields) || len(a.TypeArgs) != len(b.TypeArgs) || len(a.DimArgs) != len(b.DimArgs) {
			return LayType{}, fmt.Errorf("case class mismatch: %s vs %s", a.String(), b.String())
		}
		for i := range a.DimArgs {
			if !a.DimArgs[i].Equal(b.DimArgs[i]) {
				return LayType{}, fmt.Errorf("case class %s dimension #%d mismatch: %s vs %s",
					a.String(), i+1, a.DimArgs[i].String(), b.DimArgs[i].String())
			}
		}
		targs := make([]LayType, len(a.TypeArgs))
		for i := range a.TypeArgs {
			u, err := unifyLayTypes(a.TypeArgs[i], b.TypeArgs[i])
			if err != nil {
				return LayType{}, err
			}
			targs[i] = u
		}
		flds := make([]LayStructField, len(a.Fields))
		for i := range a.Fields {
			u, err := unifyLayTypes(a.Fields[i].Type, b.Fields[i].Type)
			if err != nil {
				return LayType{}, fmt.Errorf("in %s.%s: %w", a.String(), a.Fields[i].Name, err)
			}
			flds[i] = LayStructField{Name: a.Fields[i].Name, Type: u}
		}
		out := a
		out.TypeArgs = targs
		out.Fields = flds
		return out, nil
	case LayContainer:
		if a.StructName != b.StructName || len(a.DimArgs) != len(b.DimArgs) || len(a.TypeArgs) != len(b.TypeArgs) {
			return LayType{}, fmt.Errorf("container mismatch: %s vs %s", a.String(), b.String())
		}
		for i := range a.DimArgs {
			if !a.DimArgs[i].Equal(b.DimArgs[i]) {
				return LayType{}, fmt.Errorf("container %s dimension #%d mismatch: %s vs %s",
					a.String(), i+1, a.DimArgs[i].String(), b.DimArgs[i].String())
			}
		}
		targs := make([]LayType, len(a.TypeArgs))
		for i := range a.TypeArgs {
			u, err := unifyLayTypes(a.TypeArgs[i], b.TypeArgs[i])
			if err != nil {
				return LayType{}, err
			}
			targs[i] = u
		}
		flds := make([]LayStructField, len(a.Fields))
		for i := range a.Fields {
			u, err := unifyLayTypes(a.Fields[i].Type, b.Fields[i].Type)
			if err != nil {
				return LayType{}, err
			}
			flds[i] = LayStructField{Name: a.Fields[i].Name, Type: u}
		}
		out := a
		out.TypeArgs = targs
		out.Fields = flds
		return out, nil
	case LayOpaqueTape:
		if a.TapeTarget != b.TapeTarget || len(a.DimArgs) != len(b.DimArgs) || len(a.TypeArgs) != len(b.TypeArgs) {
			return LayType{}, fmt.Errorf("opaque Tape mismatch: %s vs %s", a.String(), b.String())
		}
		for i := range a.DimArgs {
			if !a.DimArgs[i].Equal(b.DimArgs[i]) {
				return LayType{}, fmt.Errorf("Tape %s dimension #%d mismatch: %s vs %s",
					a.String(), i+1, a.DimArgs[i].String(), b.DimArgs[i].String())
			}
		}
		targs := make([]LayType, len(a.TypeArgs))
		for i := range a.TypeArgs {
			u, err := unifyLayTypes(a.TypeArgs[i], b.TypeArgs[i])
			if err != nil {
				return LayType{}, err
			}
			targs[i] = u
		}
		out := a
		out.TypeArgs = targs
		return out, nil
	}
	return LayType{}, fmt.Errorf("incompatible types %s and %s", a.String(), b.String())
}

func substituteLayDim(d LayDimArg, dimSubst map[string]LayDimArg) LayDimArg {
	if d.IntVal > 0 {
		return d
	}
	if rep, ok := dimSubst[d.Sym]; ok {
		return rep
	}
	return d
}

func substituteLayType(t LayType, typeSubst map[string]LayType, dimSubst map[string]LayDimArg) LayType {
	t = t.Deref()
	switch t.Kind {
	case LayTypeVar:
		if rep, ok := typeSubst[t.VarName]; ok {
			return rep
		}
		return t
	case LayTuple:
		els := make([]LayType, len(t.Elems))
		for i, el := range t.Elems {
			els[i] = substituteLayType(el, typeSubst, dimSubst)
		}
		return LayType{Kind: LayTuple, Elems: els}
	case LayArr:
		el := substituteLayType(*t.Elem, typeSubst, dimSubst)
		return LayType{Kind: LayArr, Elem: &el, ArrLen: t.ArrLen}
	case LayView, LayBuf:
		el := substituteLayType(*t.Elem, typeSubst, dimSubst)
		return LayType{Kind: t.Kind, Elem: &el, Dim: substituteLayDim(t.Dim, dimSubst)}
	case LayBuf2D:
		el := substituteLayType(*t.Elem, typeSubst, dimSubst)
		return LayType{
			Kind: LayBuf2D,
			Elem: &el,
			Rows: substituteLayDim(t.Rows, dimSubst),
			Cols: substituteLayDim(t.Cols, dimSubst),
		}
	case LayStruct, LayContainer:
		dargs := make([]LayDimArg, len(t.DimArgs))
		for i, da := range t.DimArgs {
			dargs[i] = substituteLayDim(da, dimSubst)
		}
		targs := make([]LayType, len(t.TypeArgs))
		for i, ta := range t.TypeArgs {
			targs[i] = substituteLayType(ta, typeSubst, dimSubst)
		}
		flds := make([]LayStructField, len(t.Fields))
		for i, f := range t.Fields {
			flds[i] = LayStructField{Name: f.Name, Type: substituteLayType(f.Type, typeSubst, dimSubst)}
		}
		out := t
		out.DimArgs = dargs
		out.TypeArgs = targs
		out.Fields = flds
		return out
	case LayOpaqueTape:
		dargs := make([]LayDimArg, len(t.DimArgs))
		for i, da := range t.DimArgs {
			dargs[i] = substituteLayDim(da, dimSubst)
		}
		targs := make([]LayType, len(t.TypeArgs))
		for i, ta := range t.TypeArgs {
			targs[i] = substituteLayType(ta, typeSubst, dimSubst)
		}
		out := t
		out.DimArgs = dargs
		out.TypeArgs = targs
		return out
	}
	return t
}

// =============================================================================
// Pass-0 & Pass-1 Compiler State
// =============================================================================

type scalaLayClassInfo struct {
	pkg           *scalaLayPkg
	name          string
	displayName   string
	isAutoLam     bool // unrefined `.lam` `case class Name(f1, ..., fk)` -> 1-param `Name[T: Val]`
	refinesLam    bool // `.lay` companion refinement of `.lam` `case class`
	isContainer   bool // holds `Buf` / `Buf2D` / container fields
	isSynthesized bool // true for `Struct.Cot` and `f.Grad` (`0` `L_static`)
	parentClass   *scalaLayClassInfo
	gradOwner     *scalaLayDefSig
	cotMode       scalaCotMode
	cotClass      *scalaLayClassInfo
	lamDecl       ShapeDecl
	layDecl       *scalaLayClassDecl
	typeParams    []ScalaTypeParam
	fields        []LayStructField // resolved under `typeParams`
}

type scalaLayDefSig struct {
	pkg           *scalaLayPkg
	decl          *scalaLayDefDecl
	isInstance    bool
	isSynthesized bool
	isGradMember  bool            // true for `f.fwd`, `f.bwd`, `f.vjp`
	gradTarget    *scalaLayDefSig // owning `@grad` target when `isGradMember`
	gradRole      string          // `"fwd"`, `"bwd"`, or `"vjp"`
	sigResolved   bool
	recvType      LayType // valid when `isInstance`
	recvHead      string  // nominal receiver head
	typeParams    []ScalaTypeParam
	params        []LayStructField
	clauses       [][]string
	retType       LayType
	rawBody       Body
	gradInfo      *scalaLayGradInfo
}

type scalaLayConstInfo struct {
	pkg       *scalaLayPkg
	isLam     bool
	lamDecl   *ConstDecl
	layDecl   *scalaLayConstDecl
	valType   LayType
	subULPLit *subULPLitOrigin
	checked   bool
}

type scalaLaySymKind int

const (
	laySymTypeAlias scalaLaySymKind = iota
	laySymClass
	laySymConst
	laySymLamDef
	laySymLayDef
	laySymResolvedType // pre-resolved `LayType` (e.g. transparent `Tape` inside custom `grad f { ... }`)
)

type scalaLaySym struct {
	kind            scalaLaySymKind
	pkg             *scalaLayPkg
	alias           scalaLayTypeAlias
	cls             *scalaLayClassInfo
	cnst            *scalaLayConstInfo
	lamDef          MethodDecl
	layDef          *scalaLayDefSig
	preResolvedType LayType
}

type scalaLayFileScope struct {
	file                  string
	ownPkg                *scalaLayPkg
	transparentTapeTarget *scalaLayDefSig // non-nil only inside custom `grad fn { ... }` block
	pkgAliases            map[string]*scalaLayPkg
	explicitSym           map[string]scalaLaySym
	wildcardSym           map[string]scalaLaySym
	ambigWild             map[string][]string
}

func (sc *scalaLayFileScope) lookup(name string) (scalaLaySym, error) {
	if s, ok := sc.explicitSym[name]; ok {
		return s, nil
	}
	if pkgs, ambig := sc.ambigWild[name]; ambig {
		return scalaLaySym{}, fmt.Errorf("ambiguous reference to %q (imported via wildcard from packages %s)",
			name, strings.Join(pkgs, " and "))
	}
	if s, ok := sc.wildcardSym[name]; ok {
		return s, nil
	}
	return scalaLaySym{}, fmt.Errorf("not found")
}

type scalaLayChecker struct {
	allPkgs           []*scalaLayPkg
	rootPkg           *scalaLayPkg
	resolvedImpTarget map[string]*scalaLayPkg

	fileScopes   map[string]*scalaLayFileScope // fileLabel -> scope
	pkgDefScopes map[*scalaLayPkg]*scalaLayFileScope

	classesByName map[string]*scalaLayClassInfo
	pkgClasses    map[*scalaLayPkg]map[string]*scalaLayClassInfo
	pkgConsts     map[*scalaLayPkg]map[string]*scalaLayConstInfo
	pkgLayDefs    map[*scalaLayPkg]map[string]*scalaLayDefSig

	// Extension / instance methods across transitive closure:
	lamInstMethods map[string]MethodDecl       // `Recv>>Sel` -> `.lam` MethodDecl
	layInstMethods map[string]*scalaLayDefSig  // `RecvHead>>Sel` -> `.lay` method sig
	instArityBySel map[string]int              // `Selector` -> clause count when >1

	// Alias, struct & `@grad` header cycle guards during Pass 0:
	aliasVisiting  map[string]bool
	classVisiting  map[string]bool
	defSigVisiting map[*scalaLayDefSig]bool

	// Monomorphization & `@grad` state:
	nextMetaID           int
	usedStencil6         bool
	builtinStencil6Class *scalaLayClassInfo
	monoLayStructs       map[string]ShapeDecl // key -> concrete `ShapeDecl` for parameterized `.lay`-only value structs & `@grad` shapes
	monoLayMethods    map[string]MethodDecl
	monoCalleeKeys    map[string][]string
	extraLamConsts    map[string]ConstDecl
	extraLamMethods   map[string]MethodDecl
	f64LamConstCache  map[string]string
	f64LamMethodCache map[string]string
	monoVisiting      map[string]bool
	monoQueue         []func() error
	recordedGradSpecs map[string]bool
	gradSpecs         []ScalaGradSpec
	subULPTolSites    []SubULPTolSite
}

func checkAndMonomorphizeScalaLay(
	allPkgs []*scalaLayPkg,
	rootPkg *scalaLayPkg,
	resolvedImpTarget map[string]*scalaLayPkg,
) (*Corpus, error) {
	chk := &scalaLayChecker{
		allPkgs:           allPkgs,
		rootPkg:           rootPkg,
		resolvedImpTarget: resolvedImpTarget,
		fileScopes:        map[string]*scalaLayFileScope{},
		pkgDefScopes:      map[*scalaLayPkg]*scalaLayFileScope{},
		classesByName:     map[string]*scalaLayClassInfo{},
		pkgClasses:        map[*scalaLayPkg]map[string]*scalaLayClassInfo{},
		pkgConsts:         map[*scalaLayPkg]map[string]*scalaLayConstInfo{},
		pkgLayDefs:        map[*scalaLayPkg]map[string]*scalaLayDefSig{},
		lamInstMethods:    map[string]MethodDecl{},
		layInstMethods:    map[string]*scalaLayDefSig{},
		instArityBySel:    map[string]int{},
		aliasVisiting:     map[string]bool{},
		classVisiting:     map[string]bool{},
		defSigVisiting:    map[*scalaLayDefSig]bool{},
		monoLayStructs:    map[string]ShapeDecl{},
		monoLayMethods:    map[string]MethodDecl{},
		monoCalleeKeys:    map[string][]string{},
		extraLamConsts:    map[string]ConstDecl{},
		extraLamMethods:   map[string]MethodDecl{},
		f64LamConstCache:  map[string]string{},
		f64LamMethodCache: map[string]string{},
		monoVisiting:      map[string]bool{},
		recordedGradSpecs: map[string]bool{},
	}

	if err := chk.runPass0(); err != nil {
		return nil, err
	}
	if err := chk.runPass1AndMonomorphize(); err != nil {
		return nil, err
	}
	return chk.assembleCorpus()
}

// =============================================================================
// Pass 0: Symbol Scopes, Type Alias Expansion, Kinding, Structs, & Headers
// =============================================================================

// BuiltinStencil6FieldNames gives the 7 canonical face-neighborhood field names of `Stencil6[T]`.
var BuiltinStencil6FieldNames = []string{"c", "xm", "xp", "ym", "yp", "zm", "zp"}

func builtinStencil6ShapeDecl() ShapeDecl {
	slots := make([]SlotDecl, len(BuiltinStencil6FieldNames))
	for i, fn := range BuiltinStencil6FieldNames {
		slots[i] = SlotDecl{
			Name: fn,
			Type: TypeExpr{Kind: TypeBuiltin, Name: "Float"},
		}
	}
	return ShapeDecl{
		Name:          "Stencil6",
		Module:        "_builtin",
		Untyped:       true,
		IsSynthesized: true,
		Slots:         slots,
	}
}

func makeBuiltinStencil6LayType(elem LayType) LayType {
	elem = elem.Deref()
	flds := make([]LayStructField, len(BuiltinStencil6FieldNames))
	for i, fn := range BuiltinStencil6FieldNames {
		flds[i] = LayStructField{Name: fn, Type: elem}
	}
	return LayType{
		Kind:       LayStruct,
		StructName: "Stencil6",
		IsAutoLam:  true,
		TypeArgs:   []LayType{elem},
		Fields:     flds,
	}
}

func (c *scalaLayChecker) runPass0() error {
	// 0. Register built-in `Stencil6[T]` 7-point 3D neighborhood value shape (`0` L_static).
	c.builtinStencil6Class = &scalaLayClassInfo{
		pkg:           c.rootPkg,
		name:          "Stencil6",
		isAutoLam:     true,
		isSynthesized: true,
		cotMode:       cotAutoLam,
		lamDecl:       builtinStencil6ShapeDecl(),
		typeParams: []ScalaTypeParam{{
			Name:  "T",
			Bound: ScalaBoundVal,
		}},
	}
	c.classesByName["Stencil6"] = c.builtinStencil6Class

	// 1. Register raw class & constant descriptors across all packages and check global `case class` uniqueness.
	classOwnerPkg := map[string]string{}
	for _, lp := range c.allPkgs {
		c.pkgClasses[lp] = map[string]*scalaLayClassInfo{}
		c.pkgConsts[lp] = map[string]*scalaLayConstInfo{}
		c.pkgLayDefs[lp] = map[string]*scalaLayDefSig{}

		for name, sh := range lp.lamShapes {
			if lp.refinedLam[name] {
				continue // registered below via `lp.layClasses[name]`
			}
			if prev, dup := classOwnerPkg[name]; dup {
				return fmt.Errorf("duplicate case class %q across packages (%s and %s)", name, prev, lp.pkgName)
			}
			classOwnerPkg[name] = lp.pkgName
			ci := &scalaLayClassInfo{
				pkg:       lp,
				name:      name,
				isAutoLam: true,
				lamDecl:   sh,
				typeParams: []ScalaTypeParam{{
					Name:  "T",
					Bound: ScalaBoundVal,
				}},
			}
			c.classesByName[name] = ci
			c.pkgClasses[lp][name] = ci
		}

		for name, cls := range lp.layClasses {
			if prev, dup := classOwnerPkg[name]; dup {
				return fmt.Errorf("%s:%d:%d: duplicate case class %q across packages (%s and %s)",
					cls.File, cls.Line, cls.Col, name, prev, lp.pkgName)
			}
			classOwnerPkg[name] = lp.pkgName
			ci := &scalaLayClassInfo{
				pkg:        lp,
				name:       name,
				refinesLam: lp.refinedLam[name],
				lamDecl:    lp.lamShapes[name],
				layDecl:    cls,
				typeParams: cls.TypeParams,
			}
			c.classesByName[name] = ci
			c.pkgClasses[lp][name] = ci
		}

		for origName, cd := range lp.lamConsts {
			c.pkgConsts[lp][origName] = &scalaLayConstInfo{
				pkg:     lp,
				isLam:   true,
				lamDecl: cd,
			}
		}
		for origName, cd := range lp.layConsts {
			c.pkgConsts[lp][origName] = &scalaLayConstInfo{
				pkg:     lp,
				isLam:   false,
				layDecl: cd,
			}
		}
		for name, dd := range lp.layDefs {
			c.pkgLayDefs[lp][name] = &scalaLayDefSig{
				pkg:        lp,
				decl:       dd,
				typeParams: dd.TypeParams,
			}
		}
		for k, md := range lp.lamExts {
			c.lamInstMethods[k] = md
		}
	}

	// 2. Build per-file `.lay` scopes (seeing own package's `.lam` + `.lay` + `.lay` file's imports).
	for _, lp := range c.allPkgs {
		// Default package-level scope (own symbols only, used when a package has no `.lay` files).
		c.pkgDefScopes[lp] = c.makeOwnPkgLayScope(lp, lp.pkgName)
		for _, yf := range lp.layFiles {
			sc, err := c.buildLayFileScope(lp, yf)
			if err != nil {
				return err
			}
			c.fileScopes[yf.Label] = sc
			c.pkgDefScopes[lp] = sc
		}
	}

	// 3. Validate all `type` aliases (detecting cycles and kind mismatches even on unused aliases).
	for _, lp := range c.allPkgs {
		for _, yf := range lp.layFiles {
			sc := c.fileScopes[yf.Label]
			for _, ta := range yf.TypeAliases {
				tEnv := makeTypeParamEnv(ta.TypeParams)
				if _, err := c.resolveTypeAst(sc, ta.Target, tEnv); err != nil {
					return fmt.Errorf("%s:%d:%d: in type alias %s: %w", ta.File, ta.Line, ta.Col, ta.Name, err)
				}
			}
		}
	}

	// 4. Resolve all `case class` field layouts, classify value structs vs containers, and check acyclic containment.
	for _, lp := range c.allPkgs {
		for _, ci := range c.pkgClasses[lp] {
			if err := c.ensureClassResolved(ci); err != nil {
				return err
			}
		}
	}

	// 5. Resolve all `.lay` top-level `def` / `kernel def`, `case class` method, and `extension` method headers,
	// checking `kernel def` ABI invariants, `@grad` header invariants, and transitive `(ReceiverHead, methodName)` coherence.
	extOwner := map[string]string{}
	for k, md := range c.lamInstMethods {
		extOwner[k] = md.Module
	}

	registerLayMethod := func(sig *scalaLayDefSig, file string, line, col int) error {
		if IsScalaBuiltinMethodOnReceiver(sig.recvHead, sig.decl.Name) {
			return fmt.Errorf("%s:%d:%d: cannot redefine built-in primitive '%s.%s'", file, line, col, sig.recvHead, sig.decl.Name)
		}
		key := sig.recvHead + ">>" + sig.decl.Name
		if prevMod, dup := extOwner[key]; dup {
			return fmt.Errorf("%s:%d:%d: conflicting extension/instance method '%s.%s' (already defined in %s); (ReceiverType, methodName) must be unique across transitive imports",
				file, line, col, sig.recvHead, sig.decl.Name, prevMod)
		}
		extOwner[key] = sig.pkg.modName
		c.layInstMethods[key] = sig
		if len(sig.clauses) > 1 {
			c.instArityBySel[sig.decl.Name] = len(sig.clauses)
		}
		return nil
	}

	for _, lp := range c.allPkgs {
		for _, yf := range lp.layFiles {
			sc := c.fileScopes[yf.Label]

			// 5a. Methods inside `.lay` `case class` bodies:
			for i := range yf.Classes {
				cls := &yf.Classes[i]
				ci := c.pkgClasses[lp][cls.Name]
				recvTy := c.makeIdentityClassType(ci)
				for mi := range cls.Methods {
					md := &cls.Methods[mi]
					combinedTP := append(append([]ScalaTypeParam(nil), cls.TypeParams...), md.TypeParams...)
					sig, err := c.resolveDefSignature(lp, sc, md, true, recvTy, cls.Name, combinedTP)
					if err != nil {
						return err
					}
					if err := registerLayMethod(sig, md.File, md.Line, md.Col); err != nil {
						return err
					}
				}
			}

			// 5b. Methods inside `.lay` `extension` blocks:
			for _, ext := range yf.Extensions {
				extEnv := makeTypeParamEnv(ext.TypeParams)
				recvTy, err := c.resolveTypeAst(sc, ext.RecvType, extEnv)
				if err != nil {
					return fmt.Errorf("%s:%d:%d: in extension receiver: %w", ext.File, ext.Line, ext.Col, err)
				}
				recvHead := recvTy.ReceiverHead()
				if recvHead == "" {
					return fmt.Errorf("%s:%d:%d: extension receiver '%s' must have a nominal head type (value scalar, Arr, View, Buf, Buf2D, or case class)",
						ext.File, ext.Line, ext.Col, recvTy.String())
				}
				for mi := range ext.Methods {
					md := &ext.Methods[mi]
					combinedTP := append(append([]ScalaTypeParam(nil), ext.TypeParams...), md.TypeParams...)
					sig, err := c.resolveDefSignature(lp, sc, md, true, recvTy, recvHead, combinedTP)
					if err != nil {
						return err
					}
					if recvHead == "Float" {
						// `extension [T: Float](x: T)` registers on both `F32` and `F64` while checking coherence against `.lam` `Float>>`!
						for _, concreteHead := range []string{"Float", "F32", "F64"} {
							cp := *sig
							cp.recvHead = concreteHead
							if err := registerLayMethod(&cp, md.File, md.Line, md.Col); err != nil {
								return err
							}
						}
					} else {
						// Also check coherence against `.lam` receiver mapping (`F32`/`F64` <-> `Float`/`Number`, `I32` <-> `Int`/`Number`, `Arr` <-> `Array`).
						for _, lamAlias := range lamCoherenceHeadsForLayHead(recvHead) {
							if prevMod, dup := extOwner[lamAlias+">>"+md.Name]; dup {
								return fmt.Errorf("%s:%d:%d: extension method '%s.%s' conflicts with .lam extension '%s.%s' in %s",
									md.File, md.Line, md.Col, recvHead, md.Name, lamAlias, md.Name, prevMod)
							}
						}
						if err := registerLayMethod(sig, md.File, md.Line, md.Col); err != nil {
							return err
						}
					}
				}
			}

			// 5c. Top-level `.lay` `def` and `kernel def` signatures:
			for i := range yf.Defs {
				dd := &yf.Defs[i]
				if err := c.ensureTopLevelDefResolved(lp, dd.Name); err != nil {
					return err
				}
			}

			// 5d. Custom `grad fn { ... }` target validation (§7.2 line 379: must target a same-file `@grad def` or `@grad kernel def`):
			localDefs := map[string]*scalaLayDefDecl{}
			for i := range yf.Defs {
				localDefs[yf.Defs[i].Name] = &yf.Defs[i]
			}
			seenGradOverride := map[string]bool{}
			for _, gb := range yf.GradBlocks {
				if seenGradOverride[gb.TargetName] {
					return fmt.Errorf("%s:%d:%d: duplicate 'grad %s' override block", gb.File, gb.Line, gb.Col, gb.TargetName)
				}
				seenGradOverride[gb.TargetName] = true
				targetDD, ok := localDefs[gb.TargetName]
				if !ok {
					if _, inLam := lp.lamDefs[gb.TargetName]; inLam {
						return fmt.Errorf("%s:%d:%d: custom 'grad %s' cannot target an untyped .lam function directly; declare '@grad def %s' in the same .lay file",
							gb.File, gb.Line, gb.Col, gb.TargetName, gb.TargetName)
					}
					return fmt.Errorf("%s:%d:%d: custom 'grad %s' must target an '@grad def' or '@grad kernel def' declared in the same .lay file",
						gb.File, gb.Line, gb.Col, gb.TargetName)
				}
				if !targetDD.HasGrad {
					return fmt.Errorf("%s:%d:%d: custom 'grad %s' requires '@grad' on 'def %s'",
						gb.File, gb.Line, gb.Col, gb.TargetName, gb.TargetName)
				}
				if targetDD.GradRemat {
					return fmt.Errorf("%s:%d:%d: cannot combine '@grad(remat)' on '%s' with a manual 'grad %s' override block ('@grad(remat)' synthesizes an input-checkpointed Tape automatically; use bare '@grad' with 'grad %s')",
						gb.File, gb.Line, gb.Col, gb.TargetName, gb.TargetName, gb.TargetName)
				}
			}
		}
	}

	// 6. Register Pass-0 `Struct.Cot`, `@grad` (`f.Tape`, `f.Grad`, `f.fwd`, `f.bwd`, `f.vjp`, `Grad.+/∗/dot`),
	// and validate all same-file custom `grad f { ... }` override headers:
	return c.buildPass0GradInfos()
}

func lamCoherenceHeadsForLayHead(layHead string) []string {
	switch layHead {
	case "F32", "F64":
		return []string{"Float", "Number"}
	case "I32":
		return []string{"Int", "Number"}
	case "Arr":
		return []string{"Array"}
	}
	return nil
}

func (c *scalaLayChecker) makeOwnPkgLayScope(lp *scalaLayPkg, label string) *scalaLayFileScope {
	sc := &scalaLayFileScope{
		file:        label,
		ownPkg:      lp,
		pkgAliases:  map[string]*scalaLayPkg{},
		explicitSym: map[string]scalaLaySym{},
		wildcardSym: map[string]scalaLaySym{},
		ambigWild:   map[string][]string{},
	}
	if c.builtinStencil6Class != nil {
		sc.explicitSym["Stencil6"] = scalaLaySym{kind: laySymClass, pkg: lp, cls: c.builtinStencil6Class}
	}
	for name, ta := range lp.typeAliases {
		sc.explicitSym[name] = scalaLaySym{kind: laySymTypeAlias, pkg: lp, alias: ta}
	}
	for name, ci := range c.pkgClasses[lp] {
		sc.explicitSym[name] = scalaLaySym{kind: laySymClass, pkg: lp, cls: ci}
	}
	for name, cn := range c.pkgConsts[lp] {
		sc.explicitSym[name] = scalaLaySym{kind: laySymConst, pkg: lp, cnst: cn}
	}
	for name, md := range lp.lamDefs {
		sc.explicitSym[name] = scalaLaySym{kind: laySymLamDef, pkg: lp, lamDef: md}
	}
	for name, sig := range c.pkgLayDefs[lp] {
		sc.explicitSym[name] = scalaLaySym{kind: laySymLayDef, pkg: lp, layDef: sig}
	}
	return sc
}

func (c *scalaLayChecker) buildLayFileScope(lp *scalaLayPkg, yf *rawScalaLayFile) (*scalaLayFileScope, error) {
	sc := c.makeOwnPkgLayScope(lp, yf.Label)

	addWild := func(name string, sym scalaLaySym) {
		if prev, exists := sc.wildcardSym[name]; exists {
			if prev.pkg.pkgName != sym.pkg.pkgName {
				sc.ambigWild[name] = appendUniqueStr(appendUniqueStr(sc.ambigWild[name], prev.pkg.pkgName), sym.pkg.pkgName)
			}
			return
		}
		sc.wildcardSym[name] = sym
	}

	pkgLookupExport := func(dep *scalaLayPkg, member string) (scalaLaySym, bool) {
		if ta, ok := dep.typeAliases[member]; ok {
			return scalaLaySym{kind: laySymTypeAlias, pkg: dep, alias: ta}, true
		}
		if ci, ok := c.pkgClasses[dep][member]; ok {
			return scalaLaySym{kind: laySymClass, pkg: dep, cls: ci}, true
		}
		if cn, ok := c.pkgConsts[dep][member]; ok {
			return scalaLaySym{kind: laySymConst, pkg: dep, cnst: cn}, true
		}
		if sig, ok := c.pkgLayDefs[dep][member]; ok {
			return scalaLaySym{kind: laySymLayDef, pkg: dep, layDef: sig}, true
		}
		if md, ok := dep.lamDefs[member]; ok {
			return scalaLaySym{kind: laySymLamDef, pkg: dep, lamDef: md}, true
		}
		return scalaLaySym{}, false
	}

	for _, imp := range yf.Imports {
		dep := c.resolvedImpTarget[yf.Label+"\x00"+imp.PackagePath]
		if dep == nil {
			return nil, fmt.Errorf("%s:%d:%d: unresolved package %q", yf.Label, imp.Line, imp.Col, imp.PackagePath)
		}
		switch imp.Kind {
		case scalaImportAlias:
			if prev, dup := sc.pkgAliases[imp.Alias]; dup && prev.pkgName != dep.pkgName {
				return nil, fmt.Errorf("%s:%d:%d: import alias %q collides between packages %s and %s",
					yf.Label, imp.Line, imp.Col, imp.Alias, prev.pkgName, dep.pkgName)
			}
			sc.pkgAliases[imp.Alias] = dep

		case scalaImportWildcard:
			for name, ta := range dep.typeAliases {
				addWild(name, scalaLaySym{kind: laySymTypeAlias, pkg: dep, alias: ta})
			}
			for name, ci := range c.pkgClasses[dep] {
				addWild(name, scalaLaySym{kind: laySymClass, pkg: dep, cls: ci})
			}
			for name, cn := range c.pkgConsts[dep] {
				addWild(name, scalaLaySym{kind: laySymConst, pkg: dep, cnst: cn})
			}
			for name, md := range dep.lamDefs {
				addWild(name, scalaLaySym{kind: laySymLamDef, pkg: dep, lamDef: md})
			}
			for name, sig := range c.pkgLayDefs[dep] {
				addWild(name, scalaLaySym{kind: laySymLayDef, pkg: dep, layDef: sig})
			}

		case scalaImportSelective:
			for _, sel := range imp.Selectors {
				localName := sel.Name
				if sel.Alias != "" {
					localName = sel.Alias
				}
				if sym, ok := pkgLookupExport(dep, sel.Name); ok {
					switch sym.kind {
					case laySymTypeAlias, laySymClass, laySymConst:
						if !isASCIIUpper(localName[0]) {
							return nil, fmt.Errorf("%s:%d:%d: imported type/constant %q alias %q must use UpperCamelCase",
								yf.Label, sel.Line, sel.Col, sel.Name, localName)
						}
					case laySymLamDef, laySymLayDef:
						if !isASCIILower(localName[0]) {
							return nil, fmt.Errorf("%s:%d:%d: imported function %q alias %q must use lowerCamelCase",
								yf.Label, sel.Line, sel.Col, sel.Name, localName)
						}
					}
					if prev, dup := sc.explicitSym[localName]; dup && prev.pkg.pkgName != dep.pkgName {
						return nil, fmt.Errorf("%s:%d:%d: imported symbol %q from %s collides with %q in %s",
							yf.Label, sel.Line, sel.Col, localName, dep.pkgName, localName, prev.pkg.pkgName)
					}
					sc.explicitSym[localName] = sym
					continue
				}
				// Allow naming `.lam` or `.lay` extension methods in selective imports (without `as` rename).
				hasExt := false
				for _, em := range dep.lamExts {
					if em.Selector == sel.Name {
						hasExt = true
						break
					}
				}
				if !hasExt {
					for _, ext := range dep.layExts {
						for _, em := range ext.Methods {
							if em.Name == sel.Name {
								hasExt = true
								break
							}
						}
					}
				}
				if hasExt {
					if sel.Alias != "" && sel.Alias != sel.Name {
						return nil, fmt.Errorf("%s:%d:%d: extension method %q cannot be renamed with 'as %s'",
							yf.Label, sel.Line, sel.Col, sel.Name, sel.Alias)
					}
					continue
				}
				return nil, fmt.Errorf("%s:%d:%d: package %q has no member %q",
					yf.Label, sel.Line, sel.Col, dep.pkgName, sel.Name)
			}
		}
	}
	return sc, nil
}

type layTypeParamEnv struct {
	dims  map[string]bool
	types map[string]ScalaTypeParamBound
}

func makeTypeParamEnv(tps []ScalaTypeParam) layTypeParamEnv {
	env := layTypeParamEnv{
		dims:  map[string]bool{},
		types: map[string]ScalaTypeParamBound{},
	}
	for _, tp := range tps {
		if tp.Bound == ScalaBoundDim {
			env.dims[tp.Name] = true
		} else {
			env.types[tp.Name] = tp.Bound
		}
	}
	return env
}

func (c *scalaLayChecker) resolveDimArg(sc *scalaLayFileScope, arg ScalaTypeArg, env layTypeParamEnv, contextType string) (LayDimArg, error) {
	if arg.IsIntLit {
		if arg.IntVal < 1 {
			return LayDimArg{}, fmt.Errorf("in '%s': compile-time integer dimension must be >= 1, got %d", contextType, arg.IntVal)
		}
		return LayDimArg{IntVal: arg.IntVal}, nil
	}
	if arg.Type.Kind == ScalaTypeQual && len(arg.Type.QualPath) == 1 && len(arg.Type.Args) == 0 {
		id := arg.Type.QualPath[0]
		if env.dims[id] {
			return LayDimArg{Sym: id}, nil
		}
		if bound, isTP := env.types[id]; isTP {
			return LayDimArg{}, fmt.Errorf("kind mismatch in '%s': dimension argument expects a symbolic runtime dimension or positive integer literal, got value type parameter '%s: %s'",
				contextType, id, bound.String())
		}
		switch id {
		case "F32", "F64", "I32", "Bool", "Float", "Val", "Int", "Num", "Arr", "View", "Buf", "Buf2D", "Stencil6":
			return LayDimArg{}, fmt.Errorf("kind mismatch in '%s': dimension argument expects a symbolic runtime dimension (e.g. 'N') or positive integer literal, got type %q",
				contextType, id)
		}
		if sym, err := sc.lookup(id); err == nil {
			switch sym.kind {
			case laySymClass, laySymTypeAlias:
				return LayDimArg{}, fmt.Errorf("kind mismatch in '%s': dimension argument expects a symbolic runtime dimension or positive integer literal, got type %q",
					contextType, id)
			case laySymConst:
				return LayDimArg{}, fmt.Errorf("in '%s': dimension argument %q is a 'val' constant; declare %q in '[...]' as a symbolic runtime dimension or write an integer literal",
					contextType, id, id)
			}
		}
		return LayDimArg{}, fmt.Errorf("in '%s': undeclared symbolic dimension %q (add %q to the enclosing '[...]' header)",
			contextType, id, id)
	}
	return LayDimArg{}, fmt.Errorf("kind mismatch in '%s': dimension argument expects a symbolic runtime dimension or positive integer literal, got type '%s'",
		contextType, arg.Format())
}

func (c *scalaLayChecker) resolveValueTypeArg(sc *scalaLayFileScope, arg ScalaTypeArg, env layTypeParamEnv, contextType string) (LayType, error) {
	if arg.IsIntLit {
		return LayType{}, fmt.Errorf("kind mismatch in '%s': expected a value type, got integer dimension literal %d", contextType, arg.IntVal)
	}
	ty, err := c.resolveTypeAst(sc, arg.Type, env)
	if err != nil {
		return LayType{}, err
	}
	if !ty.IsValueType() {
		return LayType{}, fmt.Errorf("in '%s': element/type argument must be a per-thread value type, got '%s' (cannot nest View, Buf, Buf2D, or container case classes)",
			contextType, ty.String())
	}
	return ty, nil
}

func (c *scalaLayChecker) resolveTypeAst(sc *scalaLayFileScope, astTy ScalaTypeAst, env layTypeParamEnv) (LayType, error) {
	if astTy.Kind == ScalaTypeTuple {
		els := make([]LayType, len(astTy.Tuple))
		for i, el := range astTy.Tuple {
			rt, err := c.resolveTypeAst(sc, el, env)
			if err != nil {
				return LayType{}, err
			}
			els[i] = rt
		}
		return LayType{Kind: LayTuple, Elems: els}, nil
	}

	// Single-segment built-ins & in-scope type/dimension parameters:
	if len(astTy.QualPath) == 1 {
		name := astTy.QualPath[0]
		if env.dims[name] {
			return LayType{}, fmt.Errorf("kind mismatch: %q is a symbolic runtime dimension, not a value type (use 'I32' for scalar integer parameters, or reference %q directly as an I32 value expression)",
				name, name)
		}
		if bound, isTP := env.types[name]; isTP {
			if len(astTy.Args) > 0 {
				return LayType{}, fmt.Errorf("type parameter %q cannot take type arguments '[...]'", name)
			}
			return LayType{Kind: LayTypeVar, VarName: name, VarBound: bound}, nil
		}

		switch name {
		case "F32":
			if len(astTy.Args) > 0 {
				return LayType{}, fmt.Errorf("'F32' takes 0 type arguments, got %d", len(astTy.Args))
			}
			return LayType{Kind: LayF32}, nil
		case "F64":
			if len(astTy.Args) > 0 {
				return LayType{}, fmt.Errorf("'F64' takes 0 type arguments, got %d", len(astTy.Args))
			}
			return LayType{Kind: LayF64}, nil
		case "I32":
			if len(astTy.Args) > 0 {
				return LayType{}, fmt.Errorf("'I32' takes 0 type arguments, got %d", len(astTy.Args))
			}
			return LayType{Kind: LayI32}, nil
		case "Bool":
			if len(astTy.Args) > 0 {
				return LayType{}, fmt.Errorf("'Bool' takes 0 type arguments, got %d", len(astTy.Args))
			}
			return LayType{Kind: LayBool}, nil
		case "Float":
			return LayType{}, fmt.Errorf("'Float' is a type-parameter bound, not a concrete .lay type; write 'F32', 'F64', or declare '[T: Float]' and use 'T'")
		case "Val":
			return LayType{}, fmt.Errorf("'Val' is a type-parameter bound, not a concrete .lay type; declare '[T: Val]' and use 'T'")
		case "Int":
			return LayType{}, fmt.Errorf("'Int' is a .lam extension receiver tag, not a .lay type; write 'I32' in .lay")
		case "Num":
			return LayType{}, fmt.Errorf("'Num' is a .lam extension receiver tag, not a .lay type; write 'F32', 'F64', 'I32', or '[T: Float]' in .lay")
		case "Halo", "Solver":
			return LayType{}, fmt.Errorf("%q is a built-in .lay module, not a type annotation", name)

		case "Arr":
			ctx := astTy.Format()
			if len(astTy.Args) != 2 {
				return LayType{}, fmt.Errorf("'Arr[T, K]' expects 2 arguments (value type T and integer length K >= 1), got %d in '%s'", len(astTy.Args), ctx)
			}
			elemTy, err := c.resolveValueTypeArg(sc, astTy.Args[0], env, ctx)
			if err != nil {
				return LayType{}, err
			}
			kArg := astTy.Args[1]
			if !kArg.IsIntLit {
				if kArg.Type.Kind == ScalaTypeQual && len(kArg.Type.QualPath) == 1 && env.dims[kArg.Type.QualPath[0]] {
					return LayType{}, fmt.Errorf("kind mismatch in '%s': 'Arr[T, K]' requires a compile-time integer literal length K >= 1, not runtime symbolic dimension %q (use 'Buf[%s, %s]' or 'View[%s, %s]' for runtime dimensions)",
						ctx, kArg.Type.QualPath[0], elemTy.String(), kArg.Type.QualPath[0], elemTy.String(), kArg.Type.QualPath[0])
				}
				return LayType{}, fmt.Errorf("kind mismatch in '%s': second argument of 'Arr[T, K]' must be a compile-time integer literal K >= 1, got '%s'",
					ctx, kArg.Format())
			}
			if kArg.IntVal < 1 {
				return LayType{}, fmt.Errorf("in '%s': 'Arr[T, K]' requires integer length K >= 1, got %d", ctx, kArg.IntVal)
			}
			return LayType{Kind: LayArr, Elem: &elemTy, ArrLen: kArg.IntVal}, nil

		case "View", "Buf":
			ctx := astTy.Format()
			if len(astTy.Args) != 2 {
				return LayType{}, fmt.Errorf("'%s[T, N]' expects 2 arguments (value element type T and dimension N), got %d in '%s'", name, len(astTy.Args), ctx)
			}
			elemTy, err := c.resolveValueTypeArg(sc, astTy.Args[0], env, ctx)
			if err != nil {
				return LayType{}, err
			}
			dim, err := c.resolveDimArg(sc, astTy.Args[1], env, ctx)
			if err != nil {
				return LayType{}, err
			}
			k := LayView
			if name == "Buf" {
				k = LayBuf
			}
			return LayType{Kind: k, Elem: &elemTy, Dim: dim}, nil

		case "Buf2D":
			ctx := astTy.Format()
			if len(astTy.Args) != 3 {
				return LayType{}, fmt.Errorf("'Buf2D[T, M, N]' expects 3 arguments (value element type T, rows M, cols N), got %d in '%s'", len(astTy.Args), ctx)
			}
			elemTy, err := c.resolveValueTypeArg(sc, astTy.Args[0], env, ctx)
			if err != nil {
				return LayType{}, err
			}
			rows, err := c.resolveDimArg(sc, astTy.Args[1], env, ctx)
			if err != nil {
				return LayType{}, err
			}
			cols, err := c.resolveDimArg(sc, astTy.Args[2], env, ctx)
			if err != nil {
				return LayType{}, err
			}
			return LayType{Kind: LayBuf2D, Elem: &elemTy, Rows: rows, Cols: cols}, nil
		}

		sym, err := sc.lookup(name)
		if err != nil {
			if strings.Contains(err.Error(), "ambiguous") {
				return LayType{}, err
			}
			return LayType{}, fmt.Errorf("unknown type %q", name)
		}
		return c.instantiateTypeSymbol(sc, sym, astTy.Args, env, astTy.Format())
	}

	// Qualified types: `alias.TypeName[...]`, `Struct.Cot[...]`, `fn.Tape[...]`, `fn.Grad[...]`,
	// `alias.Struct.Cot[...]`, `alias.fn.Tape[...]`, `alias.fn.Grad[...]`:
	if len(astTy.QualPath) == 2 {
		q0, q1 := astTy.QualPath[0], astTy.QualPath[1]
		if dep, isAlias := sc.pkgAliases[q0]; isAlias {
			if ta, ok := dep.typeAliases[q1]; ok {
				return c.instantiateTypeSymbol(sc, scalaLaySym{kind: laySymTypeAlias, pkg: dep, alias: ta}, astTy.Args, env, astTy.Format())
			}
			if ci, ok := c.pkgClasses[dep][q1]; ok {
				return c.instantiateTypeSymbol(sc, scalaLaySym{kind: laySymClass, pkg: dep, cls: ci}, astTy.Args, env, astTy.Format())
			}
			return LayType{}, fmt.Errorf("package %q (alias %q) has no type %q", dep.pkgName, q0, q1)
		}
		if sym, err := sc.lookup(q0); err == nil {
			return c.resolveMemberTypeOnSymbol(sc, sym, q0, q1, astTy.Args, env, astTy.Format())
		} else if strings.Contains(err.Error(), "ambiguous") {
			return LayType{}, err
		}
	}
	if len(astTy.QualPath) == 3 {
		q0, q1, q2 := astTy.QualPath[0], astTy.QualPath[1], astTy.QualPath[2]
		if dep, isAlias := sc.pkgAliases[q0]; isAlias {
			if ci, ok := c.pkgClasses[dep][q1]; ok {
				return c.resolveMemberTypeOnSymbol(sc, scalaLaySym{kind: laySymClass, pkg: dep, cls: ci}, q0+"."+q1, q2, astTy.Args, env, astTy.Format())
			}
			if sig, ok := c.pkgLayDefs[dep][q1]; ok {
				return c.resolveMemberTypeOnSymbol(sc, scalaLaySym{kind: laySymLayDef, pkg: dep, layDef: sig}, q0+"."+q1, q2, astTy.Args, env, astTy.Format())
			}
			if md, ok := dep.lamDefs[q1]; ok {
				return c.resolveMemberTypeOnSymbol(sc, scalaLaySym{kind: laySymLamDef, pkg: dep, lamDef: md}, q0+"."+q1, q2, astTy.Args, env, astTy.Format())
			}
			return LayType{}, fmt.Errorf("package %q (alias %q) has no member %q", dep.pkgName, q0, q1)
		}
	}
	return LayType{}, fmt.Errorf("unknown qualified type %q", astTy.Format())
}

func (c *scalaLayChecker) instantiateTypeSymbol(
	callerScope *scalaLayFileScope,
	sym scalaLaySym,
	args []ScalaTypeArg,
	callerEnv layTypeParamEnv,
	ctx string,
) (LayType, error) {
	switch sym.kind {
	case laySymResolvedType:
		if len(args) > 0 {
			return LayType{}, fmt.Errorf("'%s' does not take type arguments", ctx)
		}
		res := sym.preResolvedType
		if callerScope != nil && len(callerScope.explicitSym) > 0 {
			ts := map[string]LayType{}
			for k, es := range callerScope.explicitSym {
				if es.kind == laySymResolvedType && k != ctx {
					ts[k] = es.preResolvedType
				}
			}
			if len(ts) > 0 {
				res = substituteLayType(res, ts, nil)
			}
		}
		return res, nil

	case laySymTypeAlias:
		ta := sym.alias
		aliasKey := sym.pkg.pkgName + "." + ta.Name
		if c.aliasVisiting[aliasKey] {
			return LayType{}, fmt.Errorf("cyclic type alias involving %q", ta.Name)
		}
		if len(args) != len(ta.TypeParams) {
			return LayType{}, fmt.Errorf("type alias %s expects %d type/dimension argument(s), got %d in '%s'",
				ta.Name, len(ta.TypeParams), len(args), ctx)
		}
		typeSubst, dimSubst, err := c.bindTypeParamArgs(callerScope, ta.TypeParams, args, callerEnv, ctx)
		if err != nil {
			return LayType{}, err
		}
		c.aliasVisiting[aliasKey] = true
		taScope := c.fileScopes[ta.File]
		if taScope == nil {
			taScope = c.pkgDefScopes[sym.pkg]
		}
		expanded, err := c.resolveTypeAst(taScope, ta.Target, makeTypeParamEnv(ta.TypeParams))
		c.aliasVisiting[aliasKey] = false
		if err != nil {
			return LayType{}, err
		}
		return substituteLayType(expanded, typeSubst, dimSubst), nil

	case laySymClass:
		ci := sym.cls
		if ci.name == "Stencil6" {
			c.usedStencil6 = true
		}
		if err := c.ensureClassResolved(ci); err != nil {
			return LayType{}, err
		}
		if ci.isAutoLam {
			if len(args) != 1 {
				return LayType{}, fmt.Errorf("unrefined .lam case class %s requires 1 value type argument in .lay (e.g. '%s[F64]'), got %d in '%s'",
					ci.name, ci.name, len(args), ctx)
			}
			elemTy, err := c.resolveValueTypeArg(callerScope, args[0], callerEnv, ctx)
			if err != nil {
				return LayType{}, err
			}
			flds := make([]LayStructField, len(ci.lamDecl.Slots))
			for i, sl := range ci.lamDecl.Slots {
				flds[i] = LayStructField{Name: sl.Name, Type: elemTy}
			}
			return LayType{
				Kind:       LayStruct,
				StructName: ci.name,
				StructPkg:  ci.pkg.pkgName,
				IsAutoLam:  true,
				TypeArgs:   []LayType{elemTy},
				Fields:     flds,
			}, nil
		}

		if len(args) == 0 && len(ci.typeParams) > 0 && callerScope != nil &&
			callerScope.transparentTapeTarget != nil && callerScope.transparentTapeTarget.gradInfo != nil &&
			ci == callerScope.transparentTapeTarget.gradInfo.gradClass {
			args = makeIdentityCallTypeArgs(ci.typeParams)
		}
		if len(args) != len(ci.typeParams) {
			if ci.refinesLam && len(ci.typeParams) == 0 {
				return LayType{}, fmt.Errorf("case class %s has a concrete companion layout refinement in .lay and takes 0 type arguments, got %d in '%s'",
					ci.name, len(args), ctx)
			}
			return LayType{}, fmt.Errorf("case class %s expects %d type/dimension argument(s), got %d in '%s'",
				ci.name, len(ci.typeParams), len(args), ctx)
		}
		typeSubst, dimSubst, err := c.bindTypeParamArgs(callerScope, ci.typeParams, args, callerEnv, ctx)
		if err != nil {
			return LayType{}, err
		}
		flds := make([]LayStructField, len(ci.fields))
		for i, f := range ci.fields {
			flds[i] = LayStructField{
				Name: f.Name,
				Type: substituteLayType(f.Type, typeSubst, dimSubst),
			}
		}
		var dargs []LayDimArg
		var vargs []LayType
		for _, tp := range ci.typeParams {
			if tp.Bound == ScalaBoundDim {
				dargs = append(dargs, dimSubst[tp.Name])
			} else {
				vargs = append(vargs, typeSubst[tp.Name])
			}
		}
		kind := LayStruct
		if ci.isContainer {
			kind = LayContainer
		}
		return LayType{
			Kind:        kind,
			StructName:  ci.name,
			DisplayName: ci.displayName,
			StructPkg:   ci.pkg.pkgName,
			TypeArgs:    vargs,
			DimArgs:     dargs,
			Fields:      flds,
		}, nil

	default:
		return LayType{}, fmt.Errorf("%q is not a type", ctx)
	}
}

func (c *scalaLayChecker) bindTypeParamArgs(
	callerScope *scalaLayFileScope,
	formals []ScalaTypeParam,
	actuals []ScalaTypeArg,
	callerEnv layTypeParamEnv,
	ctx string,
) (map[string]LayType, map[string]LayDimArg, error) {
	typeSubst := map[string]LayType{}
	dimSubst := map[string]LayDimArg{}
	for i, tp := range formals {
		arg := actuals[i]
		switch tp.Bound {
		case ScalaBoundDim:
			d, err := c.resolveDimArg(callerScope, arg, callerEnv, ctx)
			if err != nil {
				return nil, nil, err
			}
			dimSubst[tp.Name] = d
		case ScalaBoundFloat:
			vt, err := c.resolveValueTypeArg(callerScope, arg, callerEnv, ctx)
			if err != nil {
				return nil, nil, err
			}
			if !vt.IsFloatScalar() {
				return nil, nil, fmt.Errorf("type bound mismatch in '%s': type parameter '%s: Float' requires 'F32' or 'F64', got '%s'",
					ctx, tp.Name, vt.String())
			}
			typeSubst[tp.Name] = vt
		case ScalaBoundVal:
			vt, err := c.resolveValueTypeArg(callerScope, arg, callerEnv, ctx)
			if err != nil {
				return nil, nil, err
			}
			typeSubst[tp.Name] = vt
		}
	}
	return typeSubst, dimSubst, nil
}

func (c *scalaLayChecker) ensureClassResolved(ci *scalaLayClassInfo) error {
	if ci.isSynthesized || ci.isAutoLam || len(ci.fields) > 0 || (ci.layDecl != nil && len(ci.layDecl.Fields) == 0) {
		return nil
	}
	if c.classVisiting[ci.name] {
		return fmt.Errorf("%s:%d:%d: cyclic case class field containment involving %q",
			ci.layDecl.File, ci.layDecl.Line, ci.layDecl.Col, ci.name)
	}
	c.classVisiting[ci.name] = true
	defer func() { c.classVisiting[ci.name] = false }()

	sc := c.fileScopes[ci.layDecl.File]
	if sc == nil {
		sc = c.pkgDefScopes[ci.pkg]
	}
	env := makeTypeParamEnv(ci.typeParams)
	fields := make([]LayStructField, len(ci.layDecl.Fields))
	hasBuf := false
	usedDims := map[string]bool{}
	var collectDims func(t LayType)
	collectDims = func(t LayType) {
		switch t.Kind {
		case LayBuf:
			if t.Dim.Sym != "" {
				usedDims[t.Dim.Sym] = true
			}
		case LayBuf2D:
			if t.Rows.Sym != "" {
				usedDims[t.Rows.Sym] = true
			}
			if t.Cols.Sym != "" {
				usedDims[t.Cols.Sym] = true
			}
		case LayContainer:
			for _, d := range t.DimArgs {
				if d.Sym != "" {
					usedDims[d.Sym] = true
				}
			}
		case LayTuple:
			for _, el := range t.Elems {
				collectDims(el)
			}
		}
	}

	for i, fl := range ci.layDecl.Fields {
		ft, err := c.resolveTypeAst(sc, fl.Type, env)
		if err != nil {
			return fmt.Errorf("%s:%d:%d: in case class %s field %q: %w", fl.Type.FileOr(ci.layDecl.File), fl.Line, fl.Col, ci.name, fl.Name, err)
		}
		if ft.HasView() {
			return fmt.Errorf("%s:%d:%d: case class %s field %q cannot hold an unmaterialized 'View' (%s); use 'Buf[...]' for stored buffers",
				ci.layDecl.File, fl.Line, fl.Col, ci.name, fl.Name, ft.String())
		}
		if ft.HasRuntimeBuffer() {
			hasBuf = true
			collectDims(ft)
		}
		fields[i] = LayStructField{Name: fl.Name, Type: ft}
	}

	if ci.refinesLam {
		if hasBuf {
			return fmt.Errorf("%s:%d:%d: companion .lay case class %s refines .lam value case class %s and cannot contain runtime 'Buf' fields",
				ci.layDecl.File, ci.layDecl.Line, ci.layDecl.Col, ci.name, ci.name)
		}
		if len(ci.typeParams) > 0 {
			return fmt.Errorf("%s:%d:%d: companion .lay layout refinement of .lam case class %s must specify concrete field types (0 type parameters, got %d)",
				ci.layDecl.File, ci.layDecl.Line, ci.layDecl.Col, ci.name, len(ci.typeParams))
		}
	}

	if hasBuf {
		// Buffer-bundle container checks (§4.2 lines 244–252):
		if len(ci.typeParams) == 0 {
			return fmt.Errorf("%s:%d:%d: buffer-bundle container case class %s must declare its symbolic runtime dimensions in '[...]' (e.g. 'case class %s[N](...)')",
				ci.layDecl.File, ci.layDecl.Line, ci.layDecl.Col, ci.name, ci.name)
		}
		for _, tp := range ci.typeParams {
			if tp.Bound != ScalaBoundDim {
				return fmt.Errorf("%s:%d:%d: buffer-bundle container case class %s can only declare bare symbolic runtime dimensions '[C, F]', got '[%s: %s]'",
					ci.layDecl.File, tp.Line, tp.Col, ci.name, tp.Name, tp.Bound.String())
			}
			if !usedDims[tp.Name] {
				return fmt.Errorf("%s:%d:%d: symbolic dimension %q declared on container case class %s is not bound by any buffer field",
					ci.layDecl.File, tp.Line, tp.Col, tp.Name, ci.name)
			}
		}
	} else {
		for _, tp := range ci.typeParams {
			if tp.Bound == ScalaBoundDim {
				return fmt.Errorf("%s:%d:%d: value case class %s has no 'Buf' fields and cannot declare runtime buffer dimension '[%s]' (use '[%s: Float]' or '[%s: Val]' for value type parameters)",
					ci.layDecl.File, tp.Line, tp.Col, ci.name, tp.Name, tp.Name, tp.Name)
			}
		}
	}

	ci.isContainer = hasBuf
	ci.fields = fields
	return nil
}

func (t ScalaTypeAst) FileOr(fallback string) string {
	return fallback
}

func (c *scalaLayChecker) makeIdentityClassType(ci *scalaLayClassInfo) LayType {
	var dargs []LayDimArg
	var vargs []LayType
	for _, tp := range ci.typeParams {
		if tp.Bound == ScalaBoundDim {
			dargs = append(dargs, LayDimArg{Sym: tp.Name})
		} else {
			vargs = append(vargs, LayType{Kind: LayTypeVar, VarName: tp.Name, VarBound: tp.Bound})
		}
	}
	kind := LayStruct
	if ci.isContainer {
		kind = LayContainer
	}
	return LayType{
		Kind:        kind,
		StructName:  ci.name,
		DisplayName: ci.displayName,
		StructPkg:   ci.pkg.pkgName,
		DimArgs:     dargs,
		TypeArgs:    vargs,
		Fields:      append([]LayStructField(nil), ci.fields...),
	}
}

func checkGradBoundaryTuples(t LayType, where string) error {
	t = t.Deref()
	if !t.HasFloatLeaves() {
		return nil
	}
	switch t.Kind {
	case LayTuple:
		for i, el := range t.Elems {
			if !el.HasFloatLeaves() {
				return fmt.Errorf("'@grad' %s tuple '%s' mixes non-float element ._%d ('%s') with float elements; boundary tuples on '@grad' functions must have float-bearing elements in every slot (declare a named 'case class' for mixed float/int records)",
					where, t.String(), i+1, el.String())
			}
			if err := checkGradBoundaryTuples(el, where); err != nil {
				return err
			}
		}
	case LayArr, LayBuf, LayBuf2D:
		if t.Elem != nil {
			return checkGradBoundaryTuples(*t.Elem, where)
		}
	}
	return nil
}

func (c *scalaLayChecker) resolveDefSignature(
	lp *scalaLayPkg,
	sc *scalaLayFileScope,
	dd *scalaLayDefDecl,
	isInstance bool,
	recvTy LayType,
	recvHead string,
	allTypeParams []ScalaTypeParam,
) (*scalaLayDefSig, error) {
	// `kernel def` ABI invariant (§4.2 line 228): only bare `[M, P]` symbolic runtime dimensions!
	if dd.IsKernel {
		for _, tp := range allTypeParams {
			if tp.Bound != ScalaBoundDim {
				return nil, fmt.Errorf("%s:%d:%d: exported 'kernel def %s' cannot declare type parameter '[%s: %s]' (kernel entrypoints may only declare bare symbolic runtime dimensions '[M, P]' so C99/Metal/Swift buffer layouts are concrete)",
					dd.File, tp.Line, tp.Col, dd.Name, tp.Name, tp.Bound.String())
			}
		}
	}

	// `@grad` type-parameter rules (§4.2 line 229): symbolic dimensions `[M, N]` and at most ONE `[T: Float]` (zero `[T: Val]`)!
	if dd.HasGrad {
		floatParamCount := 0
		for _, tp := range allTypeParams {
			switch tp.Bound {
			case ScalaBoundDim:
				if dd.GradRemat {
					return nil, fmt.Errorf("%s:%d:%d: '@grad(remat)' on '%s' is only supported on value-type functions and cannot declare runtime buffer dimension '[%s]' (use 'Solver.evolve' for checkpointed buffer stages, or bare '@grad')",
						dd.File, tp.Line, tp.Col, dd.Name, tp.Name)
				}
			case ScalaBoundVal:
				return nil, fmt.Errorf("%s:%d:%d: '@grad def %s' cannot declare '[%s: Val]' (only symbolic dimensions '[M, N]' and at most one '[T: Float]' precision parameter are allowed on '@grad' declarations so Pass-0 cotangent types are fixed)",
					dd.File, tp.Line, tp.Col, dd.Name, tp.Name)
			case ScalaBoundFloat:
				floatParamCount++
				if floatParamCount > 1 {
					return nil, fmt.Errorf("%s:%d:%d: '@grad def %s' declares multiple ': Float' type parameters (at most one '[T: Float]' parameter is allowed on '@grad' declarations)",
						dd.File, tp.Line, tp.Col, dd.Name)
				}
			}
		}
	}

	env := makeTypeParamEnv(allTypeParams)
	var params []LayStructField
	for _, cl := range dd.Clauses {
		for _, par := range cl {
			pt, err := c.resolveTypeAst(sc, par.Type, env)
			if err != nil {
				return nil, fmt.Errorf("%s:%d:%d: in '%s' parameter %q: %w", dd.File, par.Line, par.Col, dd.Name, par.Name, err)
			}
			if dd.IsKernel && pt.HasView() {
				return nil, fmt.Errorf("%s:%d:%d: 'kernel def %s' parameter %q cannot have unmaterialized 'View' type '%s' (use 'Buf[...]' at the kernel ABI boundary)",
					dd.File, par.Line, par.Col, dd.Name, par.Name, pt.String())
			}
			if dd.HasGrad {
				if dd.GradRemat && !pt.IsValueType() {
					return nil, fmt.Errorf("%s:%d:%d: '@grad(remat)' on '%s' requires value-type parameters, but parameter %q has type '%s' (use bare '@grad' for buffer-stage functions)",
						dd.File, par.Line, par.Col, dd.Name, par.Name, pt.String())
				}
				if err := checkGradBoundaryTuples(pt, fmt.Sprintf("parameter %q", par.Name)); err != nil {
					return nil, fmt.Errorf("%s:%d:%d: in '@grad def %s': %w", dd.File, par.Line, par.Col, dd.Name, err)
				}
			}
			params = append(params, LayStructField{Name: par.Name, Type: pt})
		}
	}

	retTy, err := c.resolveTypeAst(sc, dd.ReturnType, env)
	if err != nil {
		return nil, fmt.Errorf("%s:%d:%d: in '%s' return type: %w", dd.File, dd.ReturnType.Line, dd.ReturnType.Col, dd.Name, err)
	}
	if dd.IsKernel && retTy.HasView() {
		return nil, fmt.Errorf("%s:%d:%d: 'kernel def %s' cannot return an unmaterialized 'View' ('%s'); materialize with '.toBuf' or '.unzipToBuf'",
			dd.File, dd.ReturnType.Line, dd.ReturnType.Col, dd.Name, retTy.String())
	}
	if dd.HasGrad {
		if dd.GradRemat && !retTy.IsValueType() {
			return nil, fmt.Errorf("%s:%d:%d: '@grad(remat)' on '%s' requires a value-type return type, got '%s' (use bare '@grad' for buffer-stage functions)",
				dd.File, dd.ReturnType.Line, dd.ReturnType.Col, dd.Name, retTy.String())
		}
		if !retTy.HasFloatLeaves() {
			return nil, fmt.Errorf("%s:%d:%d: '@grad def %s' return type '%s' has zero float leaves ('@grad' functions must return a float-bearing result)",
				dd.File, dd.ReturnType.Line, dd.ReturnType.Col, dd.Name, retTy.String())
		}
		if err := checkGradBoundaryTuples(retTy, "return"); err != nil {
			return nil, fmt.Errorf("%s:%d:%d: in '@grad def %s': %w", dd.File, dd.ReturnType.Line, dd.ReturnType.Col, dd.Name, err)
		}
	}

	if dd.Render != nil {
		if err := validateRenderSpec(dd, allTypeParams, params, retTy); err != nil {
			return nil, err
		}
	}

	return &scalaLayDefSig{
		pkg:         lp,
		decl:        dd,
		isInstance:  isInstance,
		sigResolved: true,
		recvType:    recvTy,
		recvHead:    recvHead,
		typeParams:  allTypeParams,
		params:      params,
		clauses:     dd.ParamClauseNames(),
		retType:     retTy,
		rawBody:     dd.Body.Clone(),
	}, nil
}

func resolveRenderFieldPathType(params []LayStructField, path string) (LayType, error) {
	segs := strings.Split(path, ".")
	var cur LayType
	found := false
	for _, p := range params {
		if p.Name == segs[0] {
			cur = p.Type.Deref()
			found = true
			break
		}
	}
	if !found {
		return LayType{}, fmt.Errorf("unknown parameter %q in path %q", segs[0], path)
	}
	for i := 1; i < len(segs); i++ {
		if cur.Kind != LayStruct && cur.Kind != LayContainer {
			return LayType{}, fmt.Errorf("cannot access field %q on non-struct type '%s' in path %q", segs[i], cur.String(), path)
		}
		matched := false
		for _, f := range cur.Fields {
			if f.Name == segs[i] {
				cur = f.Type.Deref()
				matched = true
				break
			}
		}
		if !matched {
			return LayType{}, fmt.Errorf("struct '%s' has no field %q in path %q", cur.String(), segs[i], path)
		}
	}
	return cur, nil
}

func countF32LeavesOnly(t LayType) (int, bool) {
	t = t.Deref()
	switch t.Kind {
	case LayF32:
		return 1, true
	case LayStruct:
		total := 0
		for _, f := range t.Fields {
			n, ok := countF32LeavesOnly(f.Type)
			if !ok {
				return 0, false
			}
			total += n
		}
		return total, total > 0
	case LayTuple:
		total := 0
		for _, e := range t.Elems {
			n, ok := countF32LeavesOnly(e)
			if !ok {
				return 0, false
			}
			total += n
		}
		return total, total > 0
	case LayArr:
		if t.Elem == nil || t.ArrLen <= 0 {
			return 0, false
		}
		n, ok := countF32LeavesOnly(*t.Elem)
		return n * t.ArrLen, ok
	default:
		return 0, false
	}
}

func validateRenderSpec(dd *scalaLayDefDecl, typeParams []ScalaTypeParam, params []LayStructField, retTy LayType) error {
	rs := dd.Render
	if !dd.IsKernel {
		return fmt.Errorf("%s:%d:%d: '@render' is only allowed on 'kernel def' declarations", dd.File, rs.Line, rs.Col)
	}
	rt := retTy.Deref()
	if rt.Kind != LayBuf || rt.Elem == nil {
		return fmt.Errorf("%s:%d:%d: '@render kernel def %s' must return 'Buf[Vec3[F32], N]' or 'Buf[Vec4[F32], N]', got '%s'",
			dd.File, rs.Line, rs.Col, dd.Name, rt.String())
	}
	if rt.Dim.IntVal > 0 || rt.Dim.Sym == "" {
		return fmt.Errorf("%s:%d:%d: '@render kernel def %s' return buffer dimension must be a single symbolic dim parameter (e.g. 'N'), got '%s'",
			dd.File, rs.Line, rs.Col, dd.Name, rt.Dim.String())
	}
	pixDim := rt.Dim.Sym
	dimFound := false
	for _, tp := range typeParams {
		if tp.Name == pixDim && tp.Bound == ScalaBoundDim {
			dimFound = true
			break
		}
	}
	if !dimFound {
		return fmt.Errorf("%s:%d:%d: '@render kernel def %s' return buffer dim %q must be a symbolic dimension parameter of the kernel",
			dd.File, rs.Line, rs.Col, dd.Name, pixDim)
	}
	rs.PixelDim = pixDim

	wantChannels := 3
	if rs.Format == "rgba32f" {
		wantChannels = 4
	}
	ch, onlyF32 := countF32LeavesOnly(*rt.Elem)
	if !onlyF32 || ch != wantChannels {
		return fmt.Errorf("%s:%d:%d: '@render(format = %s)' on kernel %s requires return element type with exactly %d F32 leaves, got '%s'",
			dd.File, rs.Line, rs.Col, strings.ToUpper(rs.Format), dd.Name, wantChannels, rt.Elem.String())
	}

	checkPath := func(label, path string, want LayTypeKind, wantName string) error {
		t, err := resolveRenderFieldPathType(params, path)
		if err != nil {
			return fmt.Errorf("%s:%d:%d: '@render' %s: %w", dd.File, rs.Line, rs.Col, label, err)
		}
		if t.Kind != want {
			return fmt.Errorf("%s:%d:%d: '@render' %s path %q has type '%s', expected '%s'",
				dd.File, rs.Line, rs.Col, label, path, t.String(), wantName)
		}
		return nil
	}
	if err := checkPath("width", rs.WidthPath, LayI32, "I32"); err != nil {
		return err
	}
	if err := checkPath("height", rs.HeightPath, LayI32, "I32"); err != nil {
		return err
	}
	if rs.JitterXPath != "" {
		if err := checkPath("jitter.x", rs.JitterXPath, LayF32, "F32"); err != nil {
			return err
		}
		if err := checkPath("jitter.y", rs.JitterYPath, LayF32, "F32"); err != nil {
			return err
		}
	}
	if rs.OutputLinearPath != "" {
		if err := checkPath("outputLinear", rs.OutputLinearPath, LayBool, "Bool"); err != nil {
			return err
		}
	}
	if rs.ToneMap != nil && rs.ToneMap.Curve == "aces-narkowicz" && rs.ToneMap.Exposure <= 0 {
		return fmt.Errorf("%s:%d:%d: '@render' AcesNarkowicz exposure must be > 0", dd.File, rs.Line, rs.Col)
	}
	return nil
}
