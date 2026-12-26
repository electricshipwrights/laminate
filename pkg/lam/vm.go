package lam

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
	"unsafe"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// Value is a runtime value in the Laminate Value Smalltalk 64-bit oracle VM.
type Value struct {
	Kind   Kind
	F32    float32
	F64    float64
	I32    int32
	Bool               bool
	Fault              FaultMask // value-carried runtime fault taint (`0` `W_dyn` cost, §6.1)
	F64OnlyDomainFault bool      // set on `KindFloatLit` `sqrt` in `[float32(-1e-6), -1e-6)`: promotes to `FaultDomain` only at `f64`
	F32OnlyFault       FaultMask // set on `KindFloatLit` when `f64` is valid/finite while `f32` underflows/overflows: promotes only at `f32`
	HasOutOfDF64Lit    bool
	OutOfDF64Lit       float64
	HasOutOfF32Lit     bool
	OutOfF32Lit        float64
	AltF64SelectPrec   *Value    // non-nil on polymorphic `KindFloatLit` produced by `selectPrec(onF32, onF64)`
	Left               *Value    // KindPair
	Right  *Value    // KindPair
	Fields []Value   // KindShape slot values in declaration order
	Elems  []Value   // KindArray
	Shape  Shape

	// KindQuot (compile-time lexical block closure):
	QuotParams  []string
	QuotBody    ast.Body
	QuotCapt    map[string]Value
	QuotHasSelf bool
	QuotSelf    *Value
}

func FloatVal(f float32) Value {
	return Value{Kind: KindFloat, F32: f, F64: float64(f), Shape: ScalarShape(KindFloat)}
}

func FloatVal64(f float64) Value {
	return Value{Kind: KindFloat, F32: float32(f), F64: f, Shape: ScalarShape(KindFloat)}
}

func Float64Val(f float64) Value {
	return Value{Kind: KindFloat64, F32: float32(f), F64: f, Shape: ScalarShape(KindFloat64)}
}

func FloatLitVal(f float64) Value {
	return Value{Kind: KindFloatLit, F32: float32(f), F64: f, Shape: ScalarShape(KindFloatLit)}
}

func makeTypedFloatVal(k Kind, f float64) Value {
	switch k {
	case KindFloat64:
		return Float64Val(f)
	case KindFloatLit:
		return FloatLitVal(f)
	default:
		return FloatVal64(f)
	}
}

func IntVal(i int32) Value { return Value{Kind: KindInt, I32: i, Shape: ScalarShape(KindInt)} }
func BoolVal(b bool) Value { return Value{Kind: KindBool, Bool: b, Shape: ScalarShape(KindBool)} }
func ZeroCotVal() Value    { return Value{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)} }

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
		cur.Shape.TupleArity = len(elems) - i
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

// TypedArrayVal constructs a `KindArray` Value with an explicit `elemShape`, allowing 0-length runtime `.lay` buffers (`Buf[T, 0]`, §4.2).
func TypedArrayVal(elems []Value, elemShape Shape) (Value, error) {
	elemShape = DefaultConcreteShape(elemShape)
	if len(elems) == 0 {
		return Value{
			Kind:  KindArray,
			Elems: nil,
			Shape: ArrayShape(0, elemShape),
		}, nil
	}
	cp := make([]Value, len(elems))
	for i, el := range elems {
		if el.Kind == KindQuot {
			return Value{}, fmt.Errorf("arrays cannot contain block closures")
		}
		cv, err := CoerceValueToShape(el, elemShape)
		if err != nil {
			return Value{}, err
		}
		cp[i] = cv
	}
	return Value{
		Kind:  KindArray,
		Elems: cp,
		Shape: ArrayShape(len(cp), elemShape),
	}, nil
}

func ArrayVal(elems []Value) (Value, error) {
	if len(elems) == 0 {
		return Value{}, fmt.Errorf("empty arrays are disallowed in Laminate (shapes must be concrete)")
	}
	if elems[0].Kind == KindQuot {
		return Value{}, fmt.Errorf("arrays cannot contain block closures")
	}
	common := elems[0].Shape
	for i := 1; i < len(elems); i++ {
		u, ok := UnifyShapes(common, elems[i].Shape)
		if !ok {
			return Value{}, fmt.Errorf("heterogeneous array element at %d: expected %s, got %s",
				i, common.String(), elems[i].Shape.String())
		}
		common = u
	}
	cp := make([]Value, len(elems))
	for i, el := range elems {
		cv, err := CoerceValueToShape(el, common)
		if err != nil {
			return Value{}, err
		}
		cp[i] = cv
	}
	return Value{
		Kind:  KindArray,
		Elems: cp,
		Shape: ArrayShape(len(cp), common),
	}, nil
}

func BlockVal(params []string, body ast.Body, capt map[string]Value, hasSelf bool, selfVal Value) Value {
	cp := make(map[string]Value, len(capt))
	for k, v := range capt {
		cp[k] = v
	}
	return blockValOwned(params, body, cp, hasSelf, selfVal)
}

// blockValOwned is BlockVal for a capture map the caller has just built and hands over.
func blockValOwned(params []string, body ast.Body, cp map[string]Value, hasSelf bool, selfVal Value) Value {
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
	return IsFloatKind(v.Kind) || v.Kind == KindInt
}

func (v Value) AsF32() float32 {
	if IsFloatKind(v.Kind) {
		return float32(v.F64)
	}
	return float32(v.I32)
}

func (v Value) AsF64() float64 {
	if IsFloatKind(v.Kind) {
		return v.F64
	}
	return float64(v.I32)
}

func mergePolyFloatFault(fk Kind, a, b Value) (FaultMask, bool) {
	fm := a.Fault | b.Fault
	f64Only := a.F64OnlyDomainFault || b.F64OnlyDomainFault
	if fk == KindFloat64 && f64Only {
		return fm | FaultDomain, false
	}
	if fk == KindFloat {
		return fm | a.F32OnlyFault | b.F32OnlyFault, false
	}
	if fk == KindFloatLit {
		return fm, f64Only
	}
	return fm, false
}

func mergePolyF32OnlyFault(fk Kind, srcs ...Value) FaultMask {
	if fk != KindFloatLit {
		return FaultNone
	}
	var fm FaultMask
	for _, s := range srcs {
		if s.Kind == KindFloatLit {
			fm |= s.F32OnlyFault
		}
	}
	return fm
}

func propagateVMScalaLitRange(out Value, srcs ...Value) Value {
	if out.Kind != KindFloatLit {
		return out
	}
	for _, s := range srcs {
		if s.Kind == KindFloatLit {
			if s.HasOutOfDF64Lit && !out.HasOutOfDF64Lit {
				out.HasOutOfDF64Lit = true
				out.OutOfDF64Lit = s.OutOfDF64Lit
			}
			if s.HasOutOfF32Lit && !out.HasOutOfF32Lit {
				out.HasOutOfF32Lit = true
				out.OutOfF32Lit = s.OutOfF32Lit
			}
		}
	}
	return out
}

func classifyAmbientConcreteFloatKind(shapes ...Shape) (fk Kind, ok bool, conflict bool) {
	sawF32, sawF64 := false, false
	var walk func(s Shape)
	walk = func(s Shape) {
		if sawF32 && sawF64 {
			return
		}
		switch s.Kind {
		case KindFloat:
			sawF32 = true
		case KindFloat64:
			sawF64 = true
		case KindPair:
			if s.Left != nil {
				walk(*s.Left)
			}
			if s.Right != nil {
				walk(*s.Right)
			}
		case KindShape:
			for _, sl := range s.SlotShapes {
				walk(sl)
			}
		case KindArray:
			if s.Elem != nil {
				walk(*s.Elem)
			}
		}
	}
	for _, sh := range shapes {
		walk(sh)
	}
	if sawF32 && sawF64 {
		return KindFloatLit, false, true
	}
	if sawF64 {
		return KindFloat64, true, false
	}
	if sawF32 {
		return KindFloat, true, false
	}
	return KindFloatLit, false, false
}

func ambientConcreteFloatKind(shapes ...Shape) (Kind, bool) {
	fk, ok, _ := classifyAmbientConcreteFloatKind(shapes...)
	return fk, ok
}

func evalFloatToI32(fk Kind, xf float64, isFloor bool) (int32, FaultMask) {
	if fk == KindFloat || fk == KindFloatLit {
		f32 := float64(float32(xf))
		if math.IsNaN(f32) || math.IsInf(f32, 0) {
			return 0, FaultNonFinite
		}
		if f32 < -2147483648.0 || f32 >= 2147483648.0 {
			if f32 < -2147483648.0 {
				return math.MinInt32, FaultDomain
			}
			return math.MaxInt32, FaultDomain
		}
		iv := math.Trunc(xf)
		if isFloor {
			iv = math.Floor(xf)
		}
		if iv <= -2147483648.0 {
			return math.MinInt32, FaultNone
		}
		if iv >= 2147483647.0 {
			return math.MaxInt32, FaultNone
		}
		return int32(iv), FaultNone
	}
	if math.IsNaN(xf) || math.IsInf(xf, 0) {
		return 0, FaultNonFinite
	}
	iv := math.Trunc(xf)
	if isFloor {
		iv = math.Floor(xf)
	}
	if iv < -2147483648.0 {
		return math.MinInt32, FaultDomain
	}
	if iv > 2147483647.0 {
		return math.MaxInt32, FaultDomain
	}
	return int32(iv), FaultNone
}

func resolveVMSelectPrecVal(v Value, fk Kind) Value {
	if v.Kind == KindFloatLit && v.AltF64SelectPrec != nil && fk == KindFloat64 {
		return *v.AltF64SelectPrec
	}
	return v
}

func coerceVMValueFloatLits(dialect ast.SyntaxDialect, v Value, fk Kind) (Value, error) {
	v = resolveVMSelectPrecVal(v, fk)
	switch v.Kind {
	case KindFloatLit:
		if err := checkVMScalaLitRange(dialect, v, fk); err != nil {
			return Value{}, err
		}
		out := makeTypedFloatVal(fk, v.AsF64())
		out.Fault = v.Fault
		if fk == KindFloat64 && v.F64OnlyDomainFault {
			out.Fault |= FaultDomain
		}
		if fk == KindFloat {
			out.Fault |= v.F32OnlyFault
		}
		return out, nil
	case KindPair:
		l, err := coerceVMValueFloatLits(dialect, *v.Left, fk)
		if err != nil {
			return Value{}, err
		}
		r, err := coerceVMValueFloatLits(dialect, *v.Right, fk)
		if err != nil {
			return Value{}, err
		}
		pv, err := PairVal(l, r)
		pv.Fault = v.Fault | l.Fault | r.Fault
		return pv, err
	case KindShape:
		flds := make([]Value, len(v.Fields))
		sh := v.Shape
		slots := make([]Shape, len(sh.SlotShapes))
		for i, fv := range v.Fields {
			cv, err := coerceVMValueFloatLits(dialect, fv, fk)
			if err != nil {
				return Value{}, err
			}
			flds[i] = cv
			slots[i] = cv.Shape
		}
		sh.SlotShapes = slots
		if sh.ShapePrec == "" {
			if fk == KindFloat64 {
				sh.ShapePrec = "f64"
			} else if fk == KindFloat {
				sh.ShapePrec = "f32"
			}
		}
		sv, err := ShapeVal(sh, flds)
		sv.Fault = v.Fault
		return sv, err
	case KindArray:
		els := make([]Value, len(v.Elems))
		for i, ev := range v.Elems {
			cv, err := coerceVMValueFloatLits(dialect, ev, fk)
			if err != nil {
				return Value{}, err
			}
			els[i] = cv
		}
		av, err := ArrayVal(els)
		av.Fault = v.Fault
		return av, err
	}
	return v, nil
}

func checkVMScalaLitRange(dialect ast.SyntaxDialect, v Value, targetKind Kind) error {
	v = resolveVMSelectPrecVal(v, targetKind)
	if dialect != ast.DialectScala || v.Kind != KindFloatLit {
		return nil
	}
	switch targetKind {
	case KindFloat64:
		if v.HasOutOfDF64Lit {
			return fmt.Errorf("float literal %g specialized to F64 is outside df64 safe literal range [1e-28, 1e35] (§2.2); decompose as a product of in-range literals", v.OutOfDF64Lit)
		}
	case KindFloat:
		if v.HasOutOfF32Lit {
			return fmt.Errorf("float literal %g specialized to F32 is outside IEEE binary32 normal range [1.18e-38, 3.40e38] (§2.2)", v.OutOfF32Lit)
		}
	}
	return nil
}

func checkVMScalaLitRangeTree(dialect ast.SyntaxDialect, v Value, defaultKind Kind) error {
	if dialect != ast.DialectScala {
		return nil
	}
	switch v.Kind {
	case KindFloatLit:
		return checkVMScalaLitRange(dialect, v, defaultKind)
	case KindPair:
		if v.Left != nil {
			if err := checkVMScalaLitRangeTree(dialect, *v.Left, defaultKind); err != nil {
				return err
			}
		}
		if v.Right != nil {
			return checkVMScalaLitRangeTree(dialect, *v.Right, defaultKind)
		}
	case KindShape:
		for _, fv := range v.Fields {
			if err := checkVMScalaLitRangeTree(dialect, fv, defaultKind); err != nil {
				return err
			}
		}
	case KindArray:
		for _, ev := range v.Elems {
			if err := checkVMScalaLitRangeTree(dialect, ev, defaultKind); err != nil {
				return err
			}
		}
	}
	return nil
}

// CoerceValueToShape specializes any polymorphic `KindFloatLit` leaves in `v` to match `target`.
func CoerceValueToShape(v Value, target Shape) (Value, error) {
	return coerceValueToShapeWithDialect(ast.DialectScala, v, target)
}

func coerceValueToShapeWithDialect(dialect ast.SyntaxDialect, v Value, target Shape) (Value, error) {
	if v.Kind == KindFloatLit && IsFloatKind(target.Kind) {
		if target.Kind == KindFloatLit {
			return v, nil
		}
		v = resolveVMSelectPrecVal(v, target.Kind)
		if err := checkVMScalaLitRange(dialect, v, target.Kind); err != nil {
			return Value{}, err
		}
		out := makeTypedFloatVal(target.Kind, v.F64)
		out.Fault = v.Fault
		if target.Kind == KindFloat64 && v.F64OnlyDomainFault {
			out.Fault |= FaultDomain
		}
		if target.Kind == KindFloat {
			out.Fault |= v.F32OnlyFault
		}
		return out, nil
	}
	if v.Kind != target.Kind {
		return Value{}, fmt.Errorf("cannot coerce %s to %s", v.Shape.String(), target.String())
	}
	switch v.Kind {
	case KindFloat, KindFloat64, KindFloatLit, KindInt, KindBool, KindZeroCot:
		return v, nil
	case KindPair:
		l, err := coerceValueToShapeWithDialect(dialect, *v.Left, *target.Left)
		if err != nil {
			return Value{}, err
		}
		r, err := coerceValueToShapeWithDialect(dialect, *v.Right, *target.Right)
		if err != nil {
			return Value{}, err
		}
		pv, err := PairVal(l, r)
		pv.Shape.TupleArity = target.TupleArity
		if pv.Shape.TupleArity == 0 {
			pv.Shape.TupleArity = v.Shape.TupleArity
		}
		pv.Fault = v.Fault
		return pv, err
	case KindShape:
		if v.Shape.ShapeName != target.ShapeName || len(v.Fields) != len(target.SlotShapes) {
			return Value{}, fmt.Errorf("cannot coerce shape %s to %s", v.Shape.String(), target.String())
		}
		fields := make([]Value, len(v.Fields))
		for i := range v.Fields {
			fv, err := coerceValueToShapeWithDialect(dialect, v.Fields[i], target.SlotShapes[i])
			if err != nil {
				return Value{}, err
			}
			fields[i] = fv
		}
		sv, err := ShapeVal(target, fields)
		sv.Fault = v.Fault
		return sv, err
	case KindArray:
		if target.ArrayLen > 0 && len(v.Elems) != target.ArrayLen {
			return Value{}, fmt.Errorf("array length mismatch: %d vs %d", len(v.Elems), target.ArrayLen)
		}
		elems := make([]Value, len(v.Elems))
		for i, el := range v.Elems {
			cv, err := coerceValueToShapeWithDialect(dialect, el, *target.Elem)
			if err != nil {
				return Value{}, err
			}
			elems[i] = cv
		}
		return Value{
			Kind:  KindArray,
			Fault: v.Fault,
			Elems: elems,
			Shape: ArrayShape(len(elems), *target.Elem),
		}, nil
	}
	return v, nil
}

func castValueFloatPrec(dialect ast.SyntaxDialect, shapeMap map[string]ast.ShapeDecl, v Value, toF64 bool, topLevel bool) (Value, error) {
	newShape, err := CastShapeFloatPrecDialect(dialect, shapeMap, v.Shape, toF64, topLevel)
	if err != nil {
		return Value{}, err
	}
	var conv func(cur Value, sh Shape, isTop bool) (Value, error)
	conv = func(cur Value, sh Shape, isTop bool) (Value, error) {
		switch cur.Kind {
		case KindFloat, KindFloat64, KindFloatLit:
			if cur.Kind == KindFloatLit {
				cur = resolveVMSelectPrecVal(cur, sh.Kind)
			}
			if err := checkVMScalaLitRange(dialect, cur, sh.Kind); err != nil {
				return Value{}, err
			}
			var out Value
			if sh.Kind == KindFloat64 {
				out = Float64Val(cur.F64)
			} else {
				out = FloatVal64(cur.F64)
			}
			out.Fault = cur.Fault
			if cur.Kind == KindFloatLit && sh.Kind == KindFloat64 && cur.F64OnlyDomainFault {
				out.Fault |= FaultDomain
			}
			if cur.Kind == KindFloatLit && sh.Kind == KindFloat {
				out.Fault |= cur.F32OnlyFault
			}
			return out, nil
		case KindInt:
			if isTop {
				var out Value
				if sh.Kind == KindFloat64 {
					out = Float64Val(float64(cur.I32))
				} else {
					out = FloatVal64(float64(cur.I32))
				}
				out.Fault = cur.Fault
				return out, nil
			}
			return cur, nil
		case KindPair:
			l, err := conv(*cur.Left, *sh.Left, false)
			if err != nil {
				return Value{}, err
			}
			r, err := conv(*cur.Right, *sh.Right, false)
			if err != nil {
				return Value{}, err
			}
			pv, _ := PairVal(l, r)
			pv.Shape.TupleArity = sh.TupleArity
			pv.Fault = cur.Fault
			return pv, nil
		case KindShape:
			fields := make([]Value, len(cur.Fields))
			for i, fv := range cur.Fields {
				cf, err := conv(fv, sh.SlotShapes[i], false)
				if err != nil {
					return Value{}, err
				}
				fields[i] = cf
			}
			sv, _ := ShapeVal(sh, fields)
			sv.Fault = cur.Fault
			return sv, nil
		case KindArray:
			elems := make([]Value, len(cur.Elems))
			for i, ev := range cur.Elems {
				ce, err := conv(ev, *sh.Elem, false)
				if err != nil {
					return Value{}, err
				}
				elems[i] = ce
			}
			return Value{Kind: KindArray, Fault: cur.Fault, Elems: elems, Shape: ArrayShape(len(elems), *sh.Elem)}, nil
		default:
			return cur, nil
		}
	}
	return conv(v, newShape, topLevel)
}

func (v Value) String() string {
	switch v.Kind {
	case KindFloat, KindFloatLit:
		s := strconv.FormatFloat(v.F64, 'g', 9, 64)
		if !strings.ContainsAny(s, ".eE") && !math.IsNaN(v.F64) && !math.IsInf(v.F64, 0) {
			s += ".0"
		}
		return s
	case KindFloat64:
		s := strconv.FormatFloat(v.F64, 'g', 15, 64)
		if !strings.ContainsAny(s, ".eE") && !math.IsNaN(v.F64) && !math.IsInf(v.F64, 0) {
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
		gf := got.AsF64()
		wf := want.AsF64()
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

// LamPrimitives aliases DefaultScalaLamPrimitives for CLI documentation and validation.
var LamPrimitives = ast.DefaultScalaLamPrimitives

// InitLamPrimitives is retained as a no-op hook; Scala `.lam`/`.lay` primitives are initialized statically in `pkg/ast`.
func InitLamPrimitives() {}

type vmEnv struct {
	vars    map[string]Value
	hasSelf bool
	self    Value
}

// VM executes Value Smalltalk AST programs while recording exact hardware-aligned `W_dyn` op counts.
type VM struct {
	Corpus        *ast.Corpus
	Shapes        map[string]ast.ShapeDecl
	Consts        map[string]ast.ConstDecl
	ConstCache    map[string]Value
	ModMethods    map[string]ast.MethodDecl
	Steps         int
	OpHalfUnits   int64 // exact dynamic weighted op accumulator in half-units (2 = 1.0, 3 = 1.5, 8 = 4.0)
	MaxSteps      int
	depth         int
	peCache       map[string]*PEResult
	peKnownConsts map[string]Value

	// Untaken-arm shape inference for conditional branches is a symbolic compile of
	// the arm; it is cached per block and capture signature so a branch inside a
	// hot loop pays for it once, not once per evaluation.
	branchSC         *compiler
	branchShapeCache map[branchShapeKey]branchShapeEntry
	// blockFreeVars caches each block body's free variables, so a closure captures only what its body reads
	// (as the compiler does) rather than copying the whole environment every time it is created.
	blockFreeVars map[*ast.Body][]string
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
		Corpus:     c,
		Shapes:     c.ShapeMap(),
		Consts:     c.ConstMap(),
		ConstCache: map[string]Value{},
		ModMethods: c.ModuleMethodMap(),
		MaxSteps:   DefaultMaxSteps,
		peCache:    map[string]*PEResult{},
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

func resolveBinaryNumericKind(dialect ast.SyntaxDialect, a, b Kind, op ast.PrimOp) (isInt bool, floatKind Kind, aluHalf int64, sfuHalf int64, err error) {
	if a == KindInt && b == KindInt {
		return true, 0, 2, 8, nil
	}
	if (a == KindFloat && b == KindFloat64) || (a == KindFloat64 && b == KindFloat) {
		castHint := "'f64' or 'f32'"
		if dialect == ast.DialectScala {
			castHint = "'.toF64' or '.toF32'"
		}
		return false, 0, 0, 0, fmt.Errorf("mixed precision in %q: cannot combine f32 and f64 without an explicit %s cast",
			op.Format(dialect), castHint)
	}
	if a == KindFloat64 || b == KindFloat64 {
		return false, KindFloat64, 12, 56, nil // f64 ALU = 6.0 (12 half-units), SFU = 28.0 (56 half-units)
	}
	if (a == KindFloatLit && b == KindFloatLit) ||
		(a == KindFloatLit && b == KindInt) ||
		(a == KindInt && b == KindFloatLit) {
		return false, KindFloatLit, 2, 8, nil
	}
	return false, KindFloat, 2, 8, nil // f32 ALU = 1.0 (2 half-units), SFU = 4.0 (8 half-units)
}

func unaryFloatKindAndCost(k Kind) (floatKind Kind, aluHalf int64, sfuHalf int64) {
	switch k {
	case KindFloat64:
		return KindFloat64, 12, 56
	case KindFloatLit:
		return KindFloatLit, 2, 8
	default:
		return KindFloat, 2, 8
	}
}

func unifySelectShapes(a, b Shape) (Shape, bool) {
	if u, ok := UnifyShapes(a, b); ok {
		return u, true
	}
	if (IsFloatKind(a.Kind) && b.Kind == KindInt) || (a.Kind == KindInt && IsFloatKind(b.Kind)) {
		_, fk, _, _, err := resolveBinaryNumericKind(ast.DialectSmalltalk, a.Kind, b.Kind, ast.OpSelect)
		if err == nil {
			return ScalarShape(fk), true
		}
	}
	if a.Kind == KindPair && b.Kind == KindPair {
		l, okL := unifySelectShapes(*a.Left, *b.Left)
		r, okR := unifySelectShapes(*a.Right, *b.Right)
		if okL && okR {
			out := PairShape(l, r)
			out.TupleArity = a.TupleArity
			if out.TupleArity == 0 {
				out.TupleArity = b.TupleArity
			}
			return out, true
		}
	}
	return Shape{}, false
}

func coerceValueForSelect(v Value, target Shape) (Value, error) {
	if v.Kind == KindInt && IsFloatKind(target.Kind) {
		var out Value
		switch target.Kind {
		case KindFloat64:
			out = Float64Val(float64(v.I32))
		case KindFloatLit:
			out = FloatLitVal(float64(v.I32))
		default:
			out = FloatVal64(float64(v.I32))
		}
		out.Fault = v.Fault
		return out, nil
	}
	if v.Kind == KindPair && target.Kind == KindPair {
		l, err := coerceValueForSelect(*v.Left, *target.Left)
		if err != nil {
			return Value{}, err
		}
		r, err := coerceValueForSelect(*v.Right, *target.Right)
		if err != nil {
			return Value{}, err
		}
		pv, err := PairVal(l, r)
		pv.Shape.TupleArity = target.TupleArity
		if pv.Shape.TupleArity == 0 {
			pv.Shape.TupleArity = v.Shape.TupleArity
		}
		pv.Fault = v.Fault
		return pv, err
	}
	return CoerceValueToShape(v, target)
}

func selectVal(dialect ast.SyntaxDialect, cond Value, tVal, fVal Value) (Value, error) {
	selName := ast.OpSelect.Format(dialect)
	if tVal.Kind == KindQuot || fVal.Kind == KindQuot {
		return Value{}, fmt.Errorf("%s: cannot select over block closures (use %s)", selName, ast.OpIf.Format(dialect))
	}
	if tVal.Kind == KindArray || fVal.Kind == KindArray || shapeHasArray(tVal.Shape) || shapeHasArray(fVal.Shape) {
		return Value{}, fmt.Errorf("%s: non-register array types %s vs %s",
			selName, tVal.Shape.String(), fVal.Shape.String())
	}
	uShape, ok := unifySelectShapes(tVal.Shape, fVal.Shape)
	if !ok {
		return Value{}, fmt.Errorf("%s: mismatched types %s vs %s",
			selName, tVal.Shape.String(), fVal.Shape.String())
	}
	chosen := fVal
	if cond.Bool {
		chosen = tVal
	}
	out, err := coerceValueForSelect(chosen, uShape)
	if err != nil {
		return Value{}, err
	}
	return attachFaultToValue(out, cond.Fault), nil
}

// coerceValueToSymbolicReturn specializes any remaining `KindFloatLit` leaves in a kernel return value
// against `retSym` (resolved from `kd.ReturnType` with `allowSymbolic: true`).
func coerceValueToSymbolicReturn(dialect ast.SyntaxDialect, v Value, retSym Shape) (Value, error) {
	if v.Kind == KindFloatLit && IsFloatKind(retSym.Kind) {
		v = resolveVMSelectPrecVal(v, retSym.Kind)
		if err := checkVMScalaLitRange(dialect, v, retSym.Kind); err != nil {
			return Value{}, err
		}
		var out Value
		if retSym.Kind == KindFloat64 {
			out = Float64Val(v.F64)
		} else {
			out = FloatVal64(v.F64)
		}
		out.Fault = v.Fault
		if retSym.Kind == KindFloat64 && v.F64OnlyDomainFault {
			out.Fault |= FaultDomain
		}
		if retSym.Kind == KindFloat {
			out.Fault |= v.F32OnlyFault
		}
		return out, nil
	}
	switch v.Kind {
	case KindPair:
		if retSym.Kind == KindPair {
			l, err := coerceValueToSymbolicReturn(dialect, *v.Left, *retSym.Left)
			if err != nil {
				return Value{}, err
			}
			r, err := coerceValueToSymbolicReturn(dialect, *v.Right, *retSym.Right)
			if err != nil {
				return Value{}, err
			}
			pv, _ := PairVal(l, r)
			pv.Shape.TupleArity = retSym.TupleArity
			if pv.Shape.TupleArity == 0 {
				pv.Shape.TupleArity = v.Shape.TupleArity
			}
			pv.Fault = v.Fault
			return pv, nil
		}
	case KindShape:
		if retSym.Kind == KindShape && v.Shape.ShapeName == retSym.ShapeName && len(v.Fields) == len(retSym.SlotShapes) {
			fields := make([]Value, len(v.Fields))
			slotShapes := make([]Shape, len(v.Fields))
			for i := range v.Fields {
				fv, err := coerceValueToSymbolicReturn(dialect, v.Fields[i], retSym.SlotShapes[i])
				if err != nil {
					return Value{}, err
				}
				fields[i] = fv
				slotShapes[i] = fields[i].Shape
			}
			sh := NominalShapeWithPrec(retSym.ShapeName, retSym.ShapePrec, v.Shape.TypeArgs, v.Shape.SlotNames, slotShapes)
			sv, _ := ShapeVal(sh, fields)
			sv.Fault = v.Fault
			return sv, nil
		}
	case KindArray:
		if retSym.Kind == KindArray && retSym.Elem != nil {
			elems := make([]Value, len(v.Elems))
			for i, el := range v.Elems {
				ev, err := coerceValueToSymbolicReturn(dialect, el, *retSym.Elem)
				if err != nil {
					return Value{}, err
				}
				elems[i] = ev
			}
			av, err := ArrayVal(elems)
			if err == nil {
				av.Fault = v.Fault
				return av, nil
			}
		}
	}
	// Default any unconstrained KindFloatLit leaves to f32:
	defShape := DefaultConcreteShape(v.Shape)
	cv, err := coerceValueToShapeWithDialect(dialect, v, defShape)
	if err != nil {
		return Value{}, err
	}
	return cv, nil
}

func formatVMShapesCacheKey(prefix string, shapes []Shape) string {
	var sb strings.Builder
	sb.WriteString(prefix)
	sb.WriteByte('(')
	for i, s := range shapes {
		if i > 0 {
			sb.WriteByte(',')
		}
		sb.WriteString(s.String())
	}
	sb.WriteByte(')')
	return sb.String()
}

func (vm *VM) vmPEOptions() PEOptions {
	return PEOptions{
		HoistInlineConstArrays:   true,
		EnforceLazyIotaStepLimit: true,
		MaxSteps:                 vm.MaxSteps,
	}
}

func (vm *VM) evalBodyWithPEOverlay(body ast.Body, env *vmEnv, peRes *PEResult) (Value, error) {
	if peRes == nil {
		return vm.EvalBody(body, env)
	}
	for k, v := range peRes.KnownConsts {
		if _, declared := vm.Consts[k]; declared {
			vm.ConstCache[k] = v
		}
	}
	prevOverlay := vm.peKnownConsts
	vm.peKnownConsts = peRes.KnownConsts
	res, err := vm.EvalBody(peRes.Body, env)
	vm.peKnownConsts = prevOverlay
	return res, err
}

// EvalKernel executes a typed `kernel` entrypoint on `args` and specializes unconstrained literal constants to `kd.ReturnType`.
func (vm *VM) EvalKernel(kd ast.KernelDecl, args []Value) (Value, error) {
	if vm.Corpus != nil && (vm.Corpus.IsLay || kd.IsLay) {
		plan, err := LowerLayKernel(vm.Corpus, kd)
		if err != nil {
			return Value{}, err
		}
		val, stats, err := evalLayKernelWithStatsAndDimsOnVM(vm, plan, nil, args)
		vm.OpHalfUnits += int64(math.Round(stats.RawOps * 2.0))
		return val, err
	}
	if len(args) != len(kd.Params) {
		return Value{}, fmt.Errorf("kernel %s expects %d arguments, got %d", kd.Selector, len(kd.Params), len(args))
	}
	paramNames := make([]string, len(kd.Params))
	paramShapes := make([]Shape, len(kd.Params))
	env := &vmEnv{vars: make(map[string]Value, len(args))}
	for i, p := range kd.Params {
		paramNames[i] = p.Name
		paramShapes[i] = args[i].Shape
		env.vars[p.Name] = args[i]
	}
	if vm.peCache == nil {
		vm.peCache = map[string]*PEResult{}
	}
	cacheKey := formatVMShapesCacheKey("K:"+kd.Selector, paramShapes)
	peRes, cached := vm.peCache[cacheKey]
	anon := 0
	var retSym Shape
	var hasRetSym bool
	if rs, rErr := ResolveTypeExpr(vm.Corpus, kd.ReturnType, nil, &anon, true); rErr == nil {
		retSym = rs
		hasRetSym = true
	}
	if !cached {
		var peErr error
		opts := vm.vmPEOptions()
		if hasRetSym {
			opts.ReturnShape = &retSym
		}
		peRes, peErr = PartialEvalBody(vm.Corpus, kd.Body, false, Shape{}, paramNames, paramShapes, opts)
		if peErr != nil {
			var ctf *CompileTimeFaultError
			if errors.As(peErr, &ctf) {
				return Value{}, peErr
			}
			peRes = nil
		}
		vm.peCache[cacheKey] = peRes
	}

	res, err := vm.evalBodyWithPEOverlay(kd.Body, env, peRes)
	if err != nil {
		return Value{}, err
	}
	if hasRetSym {
		res, err = coerceValueToSymbolicReturn(corpusDialect(vm.Corpus), res, retSym)
		if err != nil {
			return Value{}, err
		}
	} else {
		defShape := DefaultConcreteShape(res.Shape)
		cv, cErr := coerceValueToShapeWithDialect(corpusDialect(vm.Corpus), res, defShape)
		if cErr != nil {
			return Value{}, cErr
		}
		res = cv
	}
	if fm := collectFinalValueFault(res); fm != FaultNone {
		return Value{}, &RuntimeFaultError{Fault: fm, Backend: "vm"}
	}
	return res, nil
}

// EvalMethod executes a standalone `MethodDecl` (`Type >>` instance ply or module ply) on `inputs`
// (for `Type >>`, `inputs[0]` is `self` followed by `Params`; for module plies, `inputs` matches `Params`).
func (vm *VM) EvalMethod(md ast.MethodDecl, inputs []Value) (Value, error) {
	env := &vmEnv{vars: map[string]Value{}}
	idx := 0
	var selfShape Shape
	if md.IsInstance {
		if len(inputs) != 1+len(md.Params) {
			return Value{}, fmt.Errorf("%s expects self + %d args, got %d values", md.Key(), len(md.Params), len(inputs))
		}
		env.hasSelf = true
		env.self = inputs[0]
		selfShape = inputs[0].Shape
		idx = 1
	} else if len(inputs) != len(md.Params) {
		return Value{}, fmt.Errorf("%s expects %d args, got %d", md.Key(), len(md.Params), len(inputs))
	}
	hasQuotInput := md.IsInstance && inputs[0].Kind == KindQuot
	paramShapes := make([]Shape, len(md.Params))
	for i, p := range md.Params {
		v := inputs[idx+i]
		if v.Kind == KindQuot {
			hasQuotInput = true
		}
		paramShapes[i] = v.Shape
		env.vars[p] = v
	}
	var peRes *PEResult
	if !hasQuotInput {
		if vm.peCache == nil {
			vm.peCache = map[string]*PEResult{}
		}
		allSh := paramShapes
		if md.IsInstance {
			allSh = append([]Shape{selfShape}, paramShapes...)
		}
		cacheKey := formatVMShapesCacheKey("M:"+md.Key(), allSh)
		var cached bool
		peRes, cached = vm.peCache[cacheKey]
		if !cached {
			var peErr error
			peRes, peErr = PartialEvalBody(vm.Corpus, md.Body, md.IsInstance, selfShape, md.Params, paramShapes, vm.vmPEOptions())
			if peErr != nil {
				var ctf *CompileTimeFaultError
				if errors.As(peErr, &ctf) {
					return Value{}, peErr
				}
				peRes = nil
			}
			vm.peCache[cacheKey] = peRes
		}
	}
	res, err := vm.evalBodyWithPEOverlay(md.Body, env, peRes)
	if err != nil {
		return Value{}, err
	}
	if err := checkVMScalaLitRangeTree(corpusDialect(vm.Corpus), res, KindFloat); err != nil {
		return Value{}, err
	}
	if fm := collectFinalValueFault(res); fm != FaultNone {
		return Value{}, &RuntimeFaultError{Fault: fm, Backend: "vm"}
	}
	return res, nil
}

// EvalBodyWithParams evaluates a standalone `ast.Body` binding `paramNames[i] = inputs[i]`.
func (vm *VM) EvalBodyWithParams(body ast.Body, paramNames []string, inputs []Value) (Value, error) {
	if len(paramNames) != len(inputs) {
		return Value{}, fmt.Errorf("expected %d inputs, got %d", len(paramNames), len(inputs))
	}
	env := &vmEnv{vars: make(map[string]Value, len(inputs))}
	hasQuotInput := false
	paramShapes := make([]Shape, len(inputs))
	for i, p := range paramNames {
		if inputs[i].Kind == KindQuot {
			hasQuotInput = true
		}
		paramShapes[i] = inputs[i].Shape
		env.vars[p] = inputs[i]
	}
	var peRes *PEResult
	if !hasQuotInput {
		var peErr error
		peRes, peErr = PartialEvalBody(vm.Corpus, body, false, Shape{}, paramNames, paramShapes, vm.vmPEOptions())
		if peErr != nil {
			var ctf *CompileTimeFaultError
			if errors.As(peErr, &ctf) {
				return Value{}, peErr
			}
			peRes = nil
		}
	}
	res, err := vm.evalBodyWithPEOverlay(body, env, peRes)
	if err != nil {
		return Value{}, err
	}
	if err := checkVMScalaLitRangeTree(corpusDialect(vm.Corpus), res, KindFloat); err != nil {
		return Value{}, err
	}
	if fm := collectFinalValueFault(res); fm != FaultNone {
		return Value{}, &RuntimeFaultError{Fault: fm, Backend: "vm"}
	}
	return res, nil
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
				return Value{}, fmt.Errorf("%s", formatNominalDestructureDiag(corpusDialect(vm.Corpus), val.Shape.ShapeName))
			}
			if asgn.StrictTupleArity {
				if err := checkStrictTuplePatArity(asgn.TuplePat, val.Shape); err != nil {
					return Value{}, err
				}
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
	if vm.peKnownConsts != nil {
		if v, ok := vm.peKnownConsts[name]; ok {
			return v, nil
		}
	}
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
		fv := FloatLitVal(e.FloatVal)
		if corpusDialect(vm.Corpus) == ast.DialectScala && e.FloatVal != 0 && !e.FloatFolded {
			absV := math.Abs(e.FloatVal)
			if absV < 1e-28 || absV > 1e35 {
				fv.HasOutOfDF64Lit = true
				fv.OutOfDF64Lit = e.FloatVal
			}
			if absV < 1.1754943508222875e-38 || absV > math.MaxFloat32 {
				fv.HasOutOfF32Lit = true
				fv.OutOfF32Lit = e.FloatVal
			}
		}
		return fv, nil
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
		free := vm.blockFreeVarsOf(e.BlockBody, e.BlockPars)
		capt := make(map[string]Value, len(free))
		for _, k := range free {
			if v, ok := env.vars[k]; ok {
				capt[k] = v
			}
		}
		return blockValOwned(e.BlockPars, *e.BlockBody, capt, env.hasSelf, env.self), nil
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
	argShapes := make([]Shape, len(args))
	for i, av := range args {
		if av.Kind == KindQuot {
			return Value{}, fmt.Errorf("shape %s slot %q cannot hold a block closure", shapeName, sd.Slots[i].Name)
		}
		argShapes[i] = av.Shape
	}
	sh, err := ConstructNominalShape(vm.Shapes, sd, argShapes)
	if err != nil {
		return Value{}, err
	}
	coerced := make([]Value, len(args))
	for i, av := range args {
		cv, err := CoerceValueToShape(av, sh.SlotShapes[i])
		if err != nil {
			return Value{}, err
		}
		coerced[i] = cv
	}
	return ShapeVal(sh, coerced)
}

func (vm *VM) blockFreeVarsOf(body *ast.Body, params []string) []string {
	if vm.blockFreeVars == nil {
		vm.blockFreeVars = map[*ast.Body][]string{}
	}
	if fv, ok := vm.blockFreeVars[body]; ok {
		return fv
	}
	set := map[string]bool{}
	collectFreeVarsInBody(*body, params, set)
	fv := make([]string, 0, len(set))
	for k := range set {
		fv = append(fv, k)
	}
	vm.blockFreeVars[body] = fv
	return fv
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
	if e.EffectiveOp() == ast.OpSelectPrec {
		if len(e.Args) != 2 {
			return Value{}, fmt.Errorf("selectPrec expects 2 arguments, got %d", len(e.Args))
		}
		var shapes []Shape
		if env.hasSelf && env.self.Kind != KindQuot {
			shapes = append(shapes, env.self.Shape)
		}
		for _, vv := range env.vars {
			if vv.Kind != KindQuot {
				shapes = append(shapes, vv.Shape)
			}
		}
		dialect := corpusDialect(vm.Corpus)
		fk, ok, conflict := classifyAmbientConcreteFloatKind(shapes...)
		if ok {
			armIdx := 0
			if fk == KindFloat64 {
				armIdx = 1
			}
			v, err := vm.evalExpr(e.Args[armIdx], env)
			if err != nil {
				return Value{}, err
			}
			return coerceVMValueFloatLits(dialect, v, fk)
		}
		savedCost := vm.OpHalfUnits
		v32, err := vm.evalExpr(e.Args[0], env)
		if err != nil {
			return Value{}, err
		}
		cost32 := vm.OpHalfUnits
		v64, err := vm.evalExpr(e.Args[1], env)
		if err != nil {
			return Value{}, err
		}
		_ = savedCost
		vm.OpHalfUnits = cost32
		if conflict && v32.Kind != KindFloatLit && v64.Kind != KindFloatLit {
			return Value{}, fmt.Errorf("selectPrec: ambiguous precision in mixed F32/F64 scope")
		}
		if v32.Kind == KindFloatLit && v64.Kind == KindFloatLit {
			out := v32
			out.HasOutOfDF64Lit = false
			v64Copy := v64
			v64Copy.HasOutOfF32Lit = false
			out.AltF64SelectPrec = &v64Copy
			return out, nil
		}
		return v32, nil
	}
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

	dialect := corpusDialect(vm.Corpus)
	op := e.EffectiveOp()
	if op == ast.OpArrLit {
		if len(args) == 0 {
			return Value{}, fmt.Errorf("%s: array literal requires at least 1 element", op.Format(dialect))
		}
		return ArrayVal(args)
	}

	recv, err := vm.evalExpr(*e.Receiver, env)
	if err != nil {
		return Value{}, err
	}

	if op == ast.OpTupleProj {
		return projectTupleValue(recv, e.TupleIdx)
	}

	effSel := e.EffectiveSelector(dialect)

	// 1. Synthesized shape slot readers, `.copy(...)`, & tuple conversion
	if recv.Kind == KindShape {
		if op == ast.OpCopy {
			return vm.evalShapeCopy(recv, e.Keywords, args)
		}
		if effSel != "" && op != ast.OpToF32 && op != ast.OpToF64 && op != ast.OpSolves {
			if idx := recv.Shape.SlotIndex(effSel); idx >= 0 && len(args) == 0 {
				return recv.Fields[idx], nil
			}
		}
		if op == ast.OpAsTuple && len(args) == 0 && len(recv.Fields) >= 2 {
			return TupleVal(recv.Fields)
		}
		// Allow user-overloaded `==` / `!=` on a `case class` before synthesized structural equality.
		if (op == ast.OpEq || op == ast.OpNe) && effSel != "" {
			recvType := recv.Shape.ReceiverTypeName()
			if md, ok := vm.Corpus.LookupInstanceMethod(recvType, effSel); ok {
				callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
				if rErr != nil {
					return Value{}, rErr
				}
				mEnv := &vmEnv{vars: make(map[string]Value, len(md.Params)), hasSelf: true, self: recv}
				for i, p := range md.Params {
					mEnv.vars[p] = callArgs[i]
				}
				return vm.EvalBody(md.Body, mEnv)
			}
		}
	}

	// 2. Built-in primitives on their static receiver types
	if op != ast.OpNone {
		if handled, res, primErr := vm.tryEvalPrimitive(recv, op, args); handled {
			return res, primErr
		}
	}

	// 3. User instance methods via trait lookup chain
	recvType := recv.Shape.ReceiverTypeName()
	if effSel != "" {
		if md, ok := vm.Corpus.LookupInstanceMethod(recvType, effSel); ok {
			callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
			if rErr != nil {
				return Value{}, rErr
			}
			mEnv := &vmEnv{
				vars:    make(map[string]Value, len(md.Params)),
				hasSelf: true,
				self:    recv,
			}
			for i, p := range md.Params {
				mEnv.vars[p] = callArgs[i]
			}
			return vm.EvalBody(md.Body, mEnv)
		}
	}

	return Value{}, formatUnknownMemberDiag("", dialect, vm.Corpus != nil && vm.Corpus.IsLay, recvType, recv.Shape.String(), e)
}

func projectTupleValue(recv Value, idx int) (Value, error) {
	if _, err := ProjectTupleShape(recv.Shape, idx); err != nil {
		return Value{}, err
	}
	arity := EffectiveTupleArity(recv.Shape)
	cur := recv
	fm := recv.Fault
	for step := 1; step < idx; step++ {
		cur = *cur.Right
		fm |= cur.Fault
	}
	if idx < arity {
		return attachFaultToValue(*cur.Left, fm), nil
	}
	return attachFaultToValue(cur, fm), nil
}

func isIntLiteralExpr(e ast.Expr) bool {
	if e.Kind == ast.ExprInt {
		return true
	}
	if e.Kind == ast.ExprSend && e.EffectiveOp() == ast.OpNeg && len(e.Args) == 0 && e.Receiver != nil && e.Receiver.Kind == ast.ExprInt {
		return true
	}
	return false
}

func (vm *VM) attachAltF64Unary(out Value, op ast.PrimOp, recv Value) Value {
	if out.Kind != KindFloatLit || recv.AltF64SelectPrec == nil {
		return out
	}
	r64 := *recv.AltF64SelectPrec
	r64.AltF64SelectPrec = nil
	saved := vm.OpHalfUnits
	ok, alt64, err := vm.tryEvalPrimitive(r64, op, nil)
	vm.OpHalfUnits = saved
	if ok && err == nil {
		out.AltF64SelectPrec = &alt64
	}
	return out
}

func (vm *VM) attachAltF64Binary(out Value, op ast.PrimOp, a, b Value) Value {
	if out.Kind != KindFloatLit || (a.AltF64SelectPrec == nil && b.AltF64SelectPrec == nil) {
		return out
	}
	a64 := resolveVMSelectPrecVal(a, KindFloat64)
	a64.AltF64SelectPrec = nil
	b64 := resolveVMSelectPrecVal(b, KindFloat64)
	b64.AltF64SelectPrec = nil
	saved := vm.OpHalfUnits
	ok, alt64, err := vm.tryEvalPrimitive(a64, op, []Value{b64})
	vm.OpHalfUnits = saved
	if ok && err == nil {
		out.AltF64SelectPrec = &alt64
	}
	return out
}

func (vm *VM) tryEvalPrimitive(recv Value, op ast.PrimOp, args []Value) (bool, Value, error) {
	dialect := corpusDialect(vm.Corpus)
	opName := op.FormatWithArity(dialect, len(args))
	if (op == ast.OpToF32 || op == ast.OpToF64) && len(args) == 0 {
		if recv.Kind == KindQuot {
			return true, Value{}, fmt.Errorf("cannot apply precision cast %q to a block closure", opName)
		}
		res, err := castValueFloatPrec(dialect, vm.Shapes, recv, op == ast.OpToF64, true)
		return true, res, err
	}

	// Block / lambda closure application (`f(...)` parses as `OpAt` or `OpApplyQuot`)
	if recv.Kind == KindQuot {
		if op == ast.OpApplyQuot || op == ast.OpAt {
			res, err := vm.evalBlock(recv, args, opName)
			return true, res, err
		}
	}

	// Implicit equation AD & residual verifier: `x.solves(resTol) { s => r(s) }` (§5.1)
	if op == ast.OpSolves && len(args) == 2 {
		res, err := vm.evalSolves(dialect, recv, args[0], args[1], opName)
		return true, res, err
	}

	// Numeric receivers (`Float`, `Int`)
	if recv.IsNumeric() {
		switch op {
		case ast.OpAdd, ast.OpSub, ast.OpMul:
			b := args[0]
			if !b.IsNumeric() {
				return true, Value{}, fmt.Errorf("%s",
					ast.FormatScalarShapeArithDiag(dialect, recv.Shape.ReceiverTypeName(), op, b.Shape.String()))
			}
			isInt, fk, aluHalf, _, err := resolveBinaryNumericKind(dialect, recv.Kind, b.Kind, op)
			if err != nil {
				return true, Value{}, err
			}
			if !isInt && (fk == KindFloat || fk == KindFloat64) {
				recv = resolveVMSelectPrecVal(recv, fk)
				b = resolveVMSelectPrecVal(b, fk)
				if err := checkVMScalaLitRange(dialect, recv, fk); err != nil {
					return true, Value{}, err
				}
				if err := checkVMScalaLitRange(dialect, b, fk); err != nil {
					return true, Value{}, err
				}
			}
			vm.OpHalfUnits += aluHalf
			fMask := recv.Fault | b.Fault
			if isInt {
				var out Value
				switch op {
				case ast.OpAdd:
					out = IntVal(recv.I32 + b.I32)
				case ast.OpSub:
					out = IntVal(recv.I32 - b.I32)
				case ast.OpMul:
					out = IntVal(recv.I32 * b.I32)
				}
				out.Fault = fMask
				return true, out, nil
			}
			af, bf := recv.AsF64(), b.AsF64()
			fMask, f64Only := mergePolyFloatFault(fk, recv, b)
			var out Value
			switch op {
			case ast.OpAdd:
				out = makeTypedFloatVal(fk, af+bf)
			case ast.OpSub:
				out = makeTypedFloatVal(fk, af-bf)
			case ast.OpMul:
				out = makeTypedFloatVal(fk, af*bf)
			}
			out.Fault = fMask
			out.F64OnlyDomainFault = f64Only
			out.F32OnlyFault = mergePolyF32OnlyFault(fk, recv, b)
			return true, vm.attachAltF64Binary(propagateVMScalaLitRange(out, recv, b), op, recv, b), nil

		case ast.OpDiv:
			b := args[0]
			if !b.IsNumeric() {
				return true, Value{}, fmt.Errorf("%s expects Float or Int, got %s",
					ast.FormatReceiverOp(dialect, recv.Shape.ReceiverTypeName(), op), b.Shape.String())
			}
			isInt, fk, _, sfuHalf, err := resolveBinaryNumericKind(dialect, recv.Kind, b.Kind, ast.OpDiv)
			if err != nil {
				return true, Value{}, err
			}
			if !isInt && (fk == KindFloat || fk == KindFloat64) {
				recv = resolveVMSelectPrecVal(recv, fk)
				b = resolveVMSelectPrecVal(b, fk)
				if err := checkVMScalaLitRange(dialect, recv, fk); err != nil {
					return true, Value{}, err
				}
				if err := checkVMScalaLitRange(dialect, b, fk); err != nil {
					return true, Value{}, err
				}
			}
			vm.OpHalfUnits += sfuHalf
			fMask := recv.Fault | b.Fault
			if isInt {
				if b.I32 == 0 {
					out := IntVal(0)
					out.Fault = fMask | FaultDivZero
					return true, out, nil
				}
				q, _ := euclidDivMod32(recv.I32, b.I32)
				out := IntVal(q)
				out.Fault = fMask
				return true, out, nil
			}
			fMask, f64Only := mergePolyFloatFault(fk, recv, b)
			f32Only := mergePolyF32OnlyFault(fk, recv, b)
			bf := b.AsF64()
			if bf == 0.0 {
				out := makeTypedFloatVal(fk, recv.AsF64())
				out.Fault = fMask | FaultDivZero
				out.F64OnlyDomainFault = f64Only
				out.F32OnlyFault = f32Only
				return true, vm.attachAltF64Binary(propagateVMScalaLitRange(out, recv, b), ast.OpDiv, recv, b), nil
			}
			out := makeTypedFloatVal(fk, recv.AsF64()/bf)
			out.Fault = fMask
			out.F64OnlyDomainFault = f64Only
			out.F32OnlyFault = f32Only
			return true, vm.attachAltF64Binary(propagateVMScalaLitRange(out, recv, b), ast.OpDiv, recv, b), nil

		case ast.OpMod:
			b := args[0]
			if recv.Kind != KindInt || b.Kind != KindInt {
				return true, Value{}, fmt.Errorf("%%: expected i32 operands, got %s and %s", recv.Shape.String(), b.Shape.String())
			}
			vm.OpHalfUnits += 8 // 4.0
			fMask := recv.Fault | b.Fault
			if b.I32 == 0 {
				out := IntVal(0)
				out.Fault = fMask | FaultDivZero
				return true, out, nil
			}
			_, r := euclidDivMod32(recv.I32, b.I32)
			out := IntVal(r)
			out.Fault = fMask
			return true, out, nil

		case ast.OpNeg:
			if recv.Kind == KindInt {
				vm.OpHalfUnits += 2 // 1.0
				out := IntVal(-recv.I32)
				out.Fault = recv.Fault
				return true, out, nil
			}
			fk, aluHalf, _ := unaryFloatKindAndCost(recv.Kind)
			vm.OpHalfUnits += aluHalf
			out := makeTypedFloatVal(fk, -recv.F64)
			out.Fault = recv.Fault
			if fk == KindFloat {
				out.Fault |= recv.F32OnlyFault
			}
			out.F64OnlyDomainFault = fk == KindFloatLit && recv.F64OnlyDomainFault
			out.F32OnlyFault = mergePolyF32OnlyFault(fk, recv)
			return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpNeg, recv), nil

		case ast.OpSin:
			fk, _, sfuHalf := unaryFloatKindAndCost(recv.Kind)
			vm.OpHalfUnits += sfuHalf
			xf := recv.AsF64()
			f64Only := fk == KindFloatLit && recv.F64OnlyDomainFault
			if math.IsNaN(xf) || math.IsInf(xf, 0) {
				out := makeTypedFloatVal(fk, math.NaN())
				out.Fault |= recv.Fault | FaultNonFinite
				out.F64OnlyDomainFault = f64Only
				return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpSin, recv), nil
			}
			if xf < -MaxTrigDomainRad || xf > MaxTrigDomainRad {
				out := makeTypedFloatVal(fk, 0.0)
				out.Fault = recv.Fault | FaultDomain
				return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpSin, recv), nil
			}
			out := makeTypedFloatVal(fk, libmSin(xf))
			out.Fault |= recv.Fault
			out.F64OnlyDomainFault = f64Only
			return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpSin, recv), nil
		case ast.OpCos:
			fk, _, sfuHalf := unaryFloatKindAndCost(recv.Kind)
			vm.OpHalfUnits += sfuHalf
			xf := recv.AsF64()
			f64Only := fk == KindFloatLit && recv.F64OnlyDomainFault
			if math.IsNaN(xf) || math.IsInf(xf, 0) {
				out := makeTypedFloatVal(fk, math.NaN())
				out.Fault |= recv.Fault | FaultNonFinite
				out.F64OnlyDomainFault = f64Only
				return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpCos, recv), nil
			}
			if xf < -MaxTrigDomainRad || xf > MaxTrigDomainRad {
				out := makeTypedFloatVal(fk, 0.0)
				out.Fault = recv.Fault | FaultDomain
				return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpCos, recv), nil
			}
			out := makeTypedFloatVal(fk, libmCos(xf))
			out.Fault |= recv.Fault
			out.F64OnlyDomainFault = f64Only
			return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpCos, recv), nil
		case ast.OpExp:
			fk, _, sfuHalf := unaryFloatKindAndCost(recv.Kind)
			vm.OpHalfUnits += sfuHalf
			out := makeTypedFloatVal(fk, libmExp(recv.AsF64()))
			out.Fault = recv.Fault
			out.F64OnlyDomainFault = fk == KindFloatLit && recv.F64OnlyDomainFault
			return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpExp, recv), nil
		case ast.OpSqrt:
			fk, _, sfuHalf := unaryFloatKindAndCost(recv.Kind)
			vm.OpHalfUnits += sfuHalf
			xf := recv.AsF64()
			fMask := recv.Fault
			f64Only := fk == KindFloatLit && recv.F64OnlyDomainFault
			if xf < 0 {
				if fk == KindFloatLit && xf < -1e-6 && float32(xf) >= float32(-1e-6) {
					f64Only = true
				} else {
					isDomainFault := xf < -1e-6
					if fk == KindFloat {
						isDomainFault = float32(xf) < float32(-1e-6)
					}
					if isDomainFault {
						fMask |= FaultDomain
					}
				}
				xf = 0
			}
			out := makeTypedFloatVal(fk, math.Sqrt(xf))
			out.Fault = fMask
			out.F64OnlyDomainFault = f64Only
			return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpSqrt, recv), nil

		case ast.OpLn:
			fk, _, sfuHalf := unaryFloatKindAndCost(recv.Kind)
			vm.OpHalfUnits += sfuHalf
			xf := recv.AsF64()
			fMask := recv.Fault
			if fk == KindFloat {
				fMask |= recv.F32OnlyFault
			}
			f64Only := fk == KindFloatLit && recv.F64OnlyDomainFault
			f32Only := mergePolyF32OnlyFault(fk, recv)
			if math.IsNaN(xf) || math.IsInf(xf, 0) {
				out := makeTypedFloatVal(fk, 0.0)
				out.Fault = fMask | FaultNonFinite
				out.F64OnlyDomainFault = f64Only
				out.F32OnlyFault = f32Only
				return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpLn, recv), nil
			}
			if fk == KindFloat {
				f32 := float64(float32(xf))
				if math.IsNaN(f32) || math.IsInf(f32, 0) {
					out := makeTypedFloatVal(fk, 0.0)
					out.Fault = fMask | FaultNonFinite
					return true, out, nil
				}
				if f32 <= 0.0 {
					out := makeTypedFloatVal(fk, 0.0)
					out.Fault = fMask | FaultDomain
					return true, out, nil
				}
			} else if xf <= 0.0 {
				out := makeTypedFloatVal(fk, 0.0)
				out.Fault = fMask | FaultDomain
				out.F64OnlyDomainFault = f64Only
				out.F32OnlyFault = f32Only
				return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpLn, recv), nil
			} else if fk == KindFloatLit {
				f32 := float64(float32(xf))
				if math.IsNaN(f32) || math.IsInf(f32, 0) {
					f32Only |= FaultNonFinite
				} else if f32 <= 0.0 {
					f32Only |= FaultDomain
				}
			}
			out := makeTypedFloatVal(fk, math.Log(xf))
			out.Fault = fMask
			out.F64OnlyDomainFault = f64Only
			out.F32OnlyFault = f32Only
			return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpLn, recv), nil

		case ast.OpRsqrt:
			fk, _, sfuHalf := unaryFloatKindAndCost(recv.Kind)
			vm.OpHalfUnits += sfuHalf
			xf := recv.AsF64()
			fMask := recv.Fault
			if fk == KindFloat {
				fMask |= recv.F32OnlyFault
			}
			f64Only := fk == KindFloatLit && recv.F64OnlyDomainFault
			f32Only := mergePolyF32OnlyFault(fk, recv)
			if math.IsNaN(xf) || math.IsInf(xf, 0) {
				out := makeTypedFloatVal(fk, 0.0)
				out.Fault = fMask | FaultNonFinite
				out.F64OnlyDomainFault = f64Only
				out.F32OnlyFault = f32Only
				return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpRsqrt, recv), nil
			}
			if fk == KindFloat {
				f32 := float64(float32(xf))
				if math.IsNaN(f32) || math.IsInf(f32, 0) {
					out := makeTypedFloatVal(fk, 0.0)
					out.Fault = fMask | FaultNonFinite
					return true, out, nil
				}
				if f32 <= 0.0 {
					out := makeTypedFloatVal(fk, 0.0)
					out.Fault = fMask | FaultDomain
					return true, out, nil
				}
			} else if xf <= 0.0 {
				out := makeTypedFloatVal(fk, 0.0)
				out.Fault = fMask | FaultDomain
				out.F64OnlyDomainFault = f64Only
				out.F32OnlyFault = f32Only
				return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpRsqrt, recv), nil
			} else if fk == KindFloatLit {
				f32 := float64(float32(xf))
				if math.IsNaN(f32) || math.IsInf(f32, 0) {
					f32Only |= FaultNonFinite
				} else if f32 <= 0.0 {
					f32Only |= FaultDomain
				}
			}
			out := makeTypedFloatVal(fk, 1.0/math.Sqrt(xf))
			out.Fault = fMask
			out.F64OnlyDomainFault = f64Only
			out.F32OnlyFault = f32Only
			return true, vm.attachAltF64Unary(propagateVMScalaLitRange(out, recv), ast.OpRsqrt, recv), nil

		case ast.OpAtan2:
			b := args[0]
			if !b.IsNumeric() {
				return true, Value{}, fmt.Errorf("atan2 expects Float or Int, got %s", b.Shape.String())
			}
			fk := KindFloatLit
			var sfuHalf int64 = 8
			if recv.Kind != KindInt || b.Kind != KindInt {
				var err error
				_, fk, _, sfuHalf, err = resolveBinaryNumericKind(dialect, recv.Kind, b.Kind, ast.OpAtan2)
				if err != nil {
					return true, Value{}, err
				}
			}
			if fk == KindFloat || fk == KindFloat64 {
				recv = resolveVMSelectPrecVal(recv, fk)
				b = resolveVMSelectPrecVal(b, fk)
				if err := checkVMScalaLitRange(dialect, recv, fk); err != nil {
					return true, Value{}, err
				}
				if err := checkVMScalaLitRange(dialect, b, fk); err != nil {
					return true, Value{}, err
				}
			}
			vm.OpHalfUnits += sfuHalf
			fMask, f64Only := mergePolyFloatFault(fk, recv, b)
			f32Only := mergePolyF32OnlyFault(fk, recv, b)
			yf, xf := recv.AsF64(), b.AsF64()
			if math.IsNaN(yf) || math.IsInf(yf, 0) || math.IsNaN(xf) || math.IsInf(xf, 0) {
				out := makeTypedFloatVal(fk, 0.0)
				out.Fault = fMask | FaultNonFinite
				out.F64OnlyDomainFault = f64Only
				out.F32OnlyFault = f32Only
				return true, vm.attachAltF64Binary(propagateVMScalaLitRange(out, recv, b), ast.OpAtan2, recv, b), nil
			}
			if fk == KindFloat {
				yf32, xf32 := float64(float32(yf)), float64(float32(xf))
				if math.IsNaN(yf32) || math.IsInf(yf32, 0) || math.IsNaN(xf32) || math.IsInf(xf32, 0) {
					out := makeTypedFloatVal(fk, 0.0)
					out.Fault = fMask | FaultNonFinite
					return true, out, nil
				}
			} else if fk == KindFloatLit {
				yf32, xf32 := float64(float32(yf)), float64(float32(xf))
				if math.IsNaN(yf32) || math.IsInf(yf32, 0) || math.IsNaN(xf32) || math.IsInf(xf32, 0) {
					f32Only |= FaultNonFinite
				}
			}
			var res float64
			if yf == 0.0 && xf == 0.0 {
				res = 0.0
			} else {
				res = math.Atan2(yf, xf)
			}
			out := makeTypedFloatVal(fk, res)
			out.Fault = fMask
			out.F64OnlyDomainFault = f64Only
			out.F32OnlyFault = f32Only
			return true, vm.attachAltF64Binary(propagateVMScalaLitRange(out, recv, b), ast.OpAtan2, recv, b), nil

		case ast.OpFloorI32, ast.OpToI32:
			if recv.Kind == KindInt {
				vm.OpHalfUnits += 2
				out := IntVal(recv.I32)
				out.Fault = recv.Fault
				return true, out, nil
			}
			fk, aluHalf, _ := unaryFloatKindAndCost(recv.Kind)
			vm.OpHalfUnits += aluHalf
			fMask := recv.Fault
			if fk == KindFloat64 && recv.F64OnlyDomainFault {
				fMask |= FaultDomain
			}
			if (fk == KindFloat || fk == KindFloatLit) && recv.F32OnlyFault != FaultNone {
				fMask |= recv.F32OnlyFault
			}
			iv, df := evalFloatToI32(fk, recv.AsF64(), op == ast.OpFloorI32)
			out := IntVal(iv)
			out.Fault = fMask | df
			return true, out, nil

		case ast.OpEq, ast.OpNe:
			b := args[0]
			if !b.IsNumeric() {
				return true, Value{}, fmt.Errorf("%s: expected numeric right-hand operand, got %s", opName, b.Shape.String())
			}
			isInt, cmpFK, aluHalf, _, err := resolveBinaryNumericKind(dialect, recv.Kind, b.Kind, op)
			if err != nil {
				return true, Value{}, err
			}
			if !isInt && (cmpFK == KindFloat || cmpFK == KindFloat64) {
				recv = resolveVMSelectPrecVal(recv, cmpFK)
				b = resolveVMSelectPrecVal(b, cmpFK)
				if err := checkVMScalaLitRange(dialect, recv, cmpFK); err != nil {
					return true, Value{}, err
				}
				if err := checkVMScalaLitRange(dialect, b, cmpFK); err != nil {
					return true, Value{}, err
				}
			}
			vm.OpHalfUnits += aluHalf
			fMask, _ := mergePolyFloatFault(cmpFK, recv, b)
			var eq bool
			if isInt {
				eq = recv.I32 == b.I32
			} else {
				af, bf := recv.AsF64(), b.AsF64()
				if math.IsNaN(af) || math.IsInf(af, 0) || math.IsNaN(bf) || math.IsInf(bf, 0) {
					fMask |= FaultNonFinite
				}
				eq = af == bf
			}
			if op == ast.OpNe {
				eq = !eq
			}
			out := BoolVal(eq)
			out.Fault = fMask
			return true, out, nil

		case ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe:
			b := args[0]
			if !b.IsNumeric() {
				return true, Value{}, fmt.Errorf("%s: expected numeric right-hand operand, got %s", opName, b.Shape.String())
			}
			isInt, cmpFK, aluHalf, _, err := resolveBinaryNumericKind(dialect, recv.Kind, b.Kind, op)
			if err != nil {
				return true, Value{}, err
			}
			if !isInt && (cmpFK == KindFloat || cmpFK == KindFloat64) {
				recv = resolveVMSelectPrecVal(recv, cmpFK)
				b = resolveVMSelectPrecVal(b, cmpFK)
				if err := checkVMScalaLitRange(dialect, recv, cmpFK); err != nil {
					return true, Value{}, err
				}
				if err := checkVMScalaLitRange(dialect, b, cmpFK); err != nil {
					return true, Value{}, err
				}
			}
			vm.OpHalfUnits += aluHalf
			fMask, _ := mergePolyFloatFault(cmpFK, recv, b)
			var ans bool
			if isInt {
				switch op {
				case ast.OpLt:
					ans = recv.I32 < b.I32
				case ast.OpGt:
					ans = recv.I32 > b.I32
				case ast.OpLe:
					ans = recv.I32 <= b.I32
				case ast.OpGe:
					ans = recv.I32 >= b.I32
				}
			} else {
				af, bf := recv.AsF64(), b.AsF64()
				if math.IsNaN(af) || math.IsInf(af, 0) || math.IsNaN(bf) || math.IsInf(bf, 0) {
					fMask |= FaultNonFinite
				}
				switch op {
				case ast.OpLt:
					ans = af < bf
				case ast.OpGt:
					ans = af > bf
				case ast.OpLe:
					ans = af <= bf
				case ast.OpGe:
					ans = af >= bf
				}
			}
			out := BoolVal(ans)
			out.Fault = fMask
			return true, out, nil

		case ast.OpIota:
			if recv.Kind != KindInt {
				return true, Value{}, fmt.Errorf("%s: receiver must be i32, got %s", opName, recv.Shape.String())
			}
			if recv.I32 < 1 {
				return true, Value{}, fmt.Errorf("%s: length must be a positive integer, got %d", opName, recv.I32)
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
		switch op {
		case ast.OpEq, ast.OpNe:
			b := args[0]
			if b.Kind != KindBool {
				return true, Value{}, fmt.Errorf("%s on Bool expects Bool, got %s", opName, b.Shape.String())
			}
			vm.OpHalfUnits += 2 // 1.0
			eq := recv.Bool == b.Bool
			if op == ast.OpNe {
				eq = !eq
			}
			out := BoolVal(eq)
			out.Fault = recv.Fault | b.Fault
			return true, out, nil
		case ast.OpNot:
			vm.OpHalfUnits += 2 // 1.0
			out := BoolVal(!recv.Bool)
			out.Fault = recv.Fault
			return true, out, nil
		case ast.OpAnd:
			if args[0].Kind != KindBool {
				return true, Value{}, fmt.Errorf("%s expects Bool, got %s", opName, args[0].Shape.String())
			}
			vm.OpHalfUnits += 2 // 1.0
			out := BoolVal(recv.Bool && args[0].Bool)
			if dialect == ast.DialectScala {
				// Per-thread `a && b` lowers to `select(a, b, false)` (§3.3, §6.2), masking `b`'s fault taint when `a` is false.
				out.Fault = recv.Fault
				if recv.Bool {
					out.Fault |= args[0].Fault
				}
			} else {
				out.Fault = recv.Fault | args[0].Fault
			}
			return true, out, nil
		case ast.OpOr:
			if args[0].Kind != KindBool {
				return true, Value{}, fmt.Errorf("%s expects Bool, got %s", opName, args[0].Shape.String())
			}
			vm.OpHalfUnits += 2 // 1.0
			out := BoolVal(recv.Bool || args[0].Bool)
			if dialect == ast.DialectScala {
				// Per-thread `a || b` lowers to `select(a, true, b)` (§3.3, §6.2), masking `b`'s fault taint when `a` is true.
				out.Fault = recv.Fault
				if !recv.Bool {
					out.Fault |= args[0].Fault
				}
			} else {
				out.Fault = recv.Fault | args[0].Fault
			}
			return true, out, nil
		case ast.OpSelect:
			out, err := selectVal(dialect, recv, args[0], args[1])
			if err != nil {
				return true, Value{}, err
			}
			vm.OpHalfUnits += 2 // 1.0
			return true, out, nil
		case ast.OpIf:
			tQ, fQ := args[0], args[1]
			if tQ.Kind != KindQuot || fQ.Kind != KindQuot || len(tQ.QuotParams) != 0 || len(fQ.QuotParams) != 0 {
				return true, Value{}, fmt.Errorf("%s: expects two 0-parameter blocks", opName)
			}
			vm.OpHalfUnits += 2 // +1.0 structured branch overhead
			chosen, unchosen := fQ, tQ
			if recv.Bool {
				chosen, unchosen = tQ, fQ
			}
			res, err := vm.evalBlock(chosen, nil, opName)
			if err != nil {
				return true, Value{}, err
			}
			if res.Kind == KindQuot {
				return true, Value{}, fmt.Errorf("%s: cannot return a block closure", opName)
			}
			otherShape, err := vm.inferUnchosenBranchShape(unchosen)
			if err != nil {
				return true, Value{}, err
			}
			var uShape Shape
			var ok bool
			if (IsFloatKind(res.Kind) && otherShape.Kind == KindInt) || (res.Kind == KindInt && IsFloatKind(otherShape.Kind)) {
				_, fk, _, _, rErr := resolveBinaryNumericKind(dialect, res.Kind, otherShape.Kind, ast.OpIf)
				if rErr == nil {
					uShape = ScalarShape(fk)
					ok = true
				}
			} else {
				uShape, ok = UnifyShapes(res.Shape, otherShape)
			}
			if !ok {
				return true, Value{}, fmt.Errorf("%s: arm return type mismatch %s vs %s",
					opName, res.Shape.String(), otherShape.String())
			}
			var coerced Value
			if res.Kind == KindInt && IsFloatKind(uShape.Kind) {
				switch uShape.Kind {
				case KindFloat64:
					coerced = Float64Val(float64(res.I32))
				case KindFloatLit:
					coerced = FloatLitVal(float64(res.I32))
				default:
					coerced = FloatVal64(float64(res.I32))
				}
				coerced.Fault = res.Fault
			} else {
				coerced, err = CoerceValueToShape(res, uShape)
				if err != nil {
					return true, Value{}, err
				}
			}
			return true, attachFaultToValue(coerced, recv.Fault), nil
		}
	}

	// Array receivers (`Array`)
	if recv.Kind == KindArray {
		switch op {
		case ast.OpSize:
			out := IntVal(int32(len(recv.Elems)))
			out.Fault = recv.Fault
			return true, out, nil

		case ast.OpAt:
			idx := args[0]
			if idx.Kind != KindInt {
				return true, Value{}, fmt.Errorf("%s expected i32 index, got %s", opName, idx.Shape.String())
			}
			vm.OpHalfUnits += 3 // 1.5
			fMask := recv.Fault | idx.Fault
			if len(recv.Elems) == 0 {
				var zeroEl Value
				if recv.Shape.Elem != nil {
					zeroEl = makeTypedZeroValue(*recv.Shape.Elem)
				} else {
					zeroEl = FloatVal64(0)
				}
				return true, attachFaultToValue(zeroEl, fMask|FaultOOB), nil
			}
			clamped := int(idx.I32)
			if clamped < 0 {
				fMask |= FaultOOB
				clamped = 0
			} else if clamped >= len(recv.Elems) {
				fMask |= FaultOOB
				clamped = len(recv.Elems) - 1
			}
			return true, attachFaultToValue(recv.Elems[clamped], fMask), nil

		case ast.OpRotate:
			k := args[0]
			if k.Kind != KindInt {
				return true, Value{}, fmt.Errorf("%s expected i32 offset, got %s", opName, k.Shape.String())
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
			if err != nil {
				return true, Value{}, err
			}
			return true, attachFaultToValue(av, recv.Fault|k.Fault), nil

		case ast.OpSlice:
			s, d := args[0], args[1]
			if s.Kind != KindInt || d.Kind != KindInt {
				return true, Value{}, fmt.Errorf("%s: bounds must be i32", opName)
			}
			n64 := int64(len(recv.Elems))
			s64, d64 := int64(s.I32), int64(d.I32)
			if s64 < 0 || d64 < 0 || s64+d64 >= n64 {
				return true, Value{}, fmt.Errorf("%s: invalid bounds start=%d drop=%d for length %d", opName, s.I32, d.I32, n64)
			}
			av, err := ArrayVal(recv.Elems[int(s64):int(n64-d64)])
			if err != nil {
				return true, Value{}, err
			}
			return true, attachFaultToValue(av, recv.Fault|s.Fault|d.Fault), nil

		case ast.OpUpdated:
			idx, newVal := args[0], args[1]
			if idx.Kind != KindInt {
				return true, Value{}, fmt.Errorf("%s expected i32 index, got %s", opName, idx.Shape.String())
			}
			if newVal.Kind == KindQuot {
				return true, Value{}, fmt.Errorf("%s: value cannot be a block closure", opName)
			}
			uElem, ok := UnifyShapes(*recv.Shape.Elem, newVal.Shape)
			if !ok {
				return true, Value{}, fmt.Errorf("%s: value type %s incompatible with array element %s",
					opName, newVal.Shape.String(), recv.Shape.Elem.String())
			}
			n := len(recv.Elems)
			fMask := recv.Fault | idx.Fault
			i := int(idx.I32)
			out := make([]Value, n)
			for j := 0; j < n; j++ {
				cv, err := CoerceValueToShape(recv.Elems[j], uElem)
				if err != nil {
					return true, Value{}, err
				}
				out[j] = cv
			}
			if i < 0 || i >= n {
				fMask |= FaultOOB
			} else {
				nv, err := CoerceValueToShape(newVal, uElem)
				if err != nil {
					return true, Value{}, err
				}
				out[i] = nv
			}
			av, err := ArrayVal(out)
			if err != nil {
				return true, Value{}, err
			}
			return true, attachFaultToValue(av, fMask), nil

		case ast.OpShift3D:
			unpackI3 := func(v Value, label string) (int, int, int, FaultMask, error) {
				if v.Kind == KindPair && v.Left.Kind == KindInt && v.Right.Kind == KindPair &&
					v.Right.Left.Kind == KindInt && v.Right.Right.Kind == KindInt {
					fm := v.Fault | v.Left.Fault | v.Right.Fault | v.Right.Left.Fault | v.Right.Right.Fault
					return int(v.Left.I32), int(v.Right.Left.I32), int(v.Right.Right.I32), fm, nil
				}
				return 0, 0, 0, FaultNone, fmt.Errorf("%s: %s must be { i32. i32. i32 }, got %s", opName, label, v.Shape.String())
			}
			nx, ny, nz, fmDims, err := unpackI3(args[0], "dims")
			if err != nil {
				return true, Value{}, err
			}
			dx, dy, dz, fmDelta, err := unpackI3(args[1], "delta")
			if err != nil {
				return true, Value{}, err
			}
			n := len(recv.Elems)
			if nx <= 0 || ny <= 0 || nz <= 0 || nx > n || ny > n/nx || nx*ny*nz != n {
				fmDims |= FaultOOB
				nx, ny, nz = n, 1, 1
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
			if err != nil {
				return true, Value{}, err
			}
			return true, attachFaultToValue(av, recv.Fault|fmDims|fmDelta), nil

		case ast.OpZip:
			other := args[0]
			if other.Kind != KindArray {
				return true, Value{}, fmt.Errorf("%s: expected array argument, got %s", opName, other.Shape.String())
			}
			if len(recv.Elems) != len(other.Elems) {
				return true, Value{}, fmt.Errorf("%s: length mismatch %d vs %d", opName, len(recv.Elems), len(other.Elems))
			}
			out := make([]Value, len(recv.Elems))
			for i := range recv.Elems {
				ea := attachFaultToValue(recv.Elems[i], recv.Fault)
				eb := attachFaultToValue(other.Elems[i], other.Fault)
				pv, err := TupleVal([]Value{ea, eb})
				if err != nil {
					return true, Value{}, err
				}
				out[i] = pv
			}
			av, err := ArrayVal(out)
			if err != nil {
				return true, Value{}, err
			}
			return true, attachFaultToValue(av, recv.Fault|other.Fault), nil

		case ast.OpMap:
			q := args[0]
			out := make([]Value, len(recv.Elems))
			for i, el := range recv.Elems {
				ev, err := vm.evalBlock(q, []Value{attachFaultToValue(el, recv.Fault)}, opName)
				if err != nil {
					return true, Value{}, err
				}
				out[i] = ev
			}
			av, err := ArrayVal(out)
			if err != nil {
				return true, Value{}, err
			}
			return true, attachFaultToValue(av, recv.Fault), nil

		case ast.OpWithMap:
			other, q := args[0], args[1]
			if other.Kind != KindArray {
				return true, Value{}, fmt.Errorf("%s: expected array first argument, got %s", opName, other.Shape.String())
			}
			if len(recv.Elems) != len(other.Elems) {
				return true, Value{}, fmt.Errorf("%s: length mismatch %d vs %d", opName, len(recv.Elems), len(other.Elems))
			}
			out := make([]Value, len(recv.Elems))
			for i := range recv.Elems {
				ea := attachFaultToValue(recv.Elems[i], recv.Fault)
				eb := attachFaultToValue(other.Elems[i], other.Fault)
				ev, err := vm.evalBlock(q, []Value{ea, eb}, opName)
				if err != nil {
					return true, Value{}, err
				}
				out[i] = ev
			}
			av, err := ArrayVal(out)
			if err != nil {
				return true, Value{}, err
			}
			return true, attachFaultToValue(av, recv.Fault|other.Fault), nil

		case ast.OpFoldLeft:
			acc, fn := args[0], args[1]
			if acc.Kind == KindQuot {
				return true, Value{}, fmt.Errorf("%s: accumulator cannot be a block", opName)
			}
			accShape := acc.Shape
			for _, el := range recv.Elems {
				next, err := vm.evalBlock(fn, []Value{acc, attachFaultToValue(el, recv.Fault)}, opName)
				if err != nil {
					return true, Value{}, err
				}
				u, ok := UnifyShapes(accShape, next.Shape)
				if !ok {
					return true, Value{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
						opName, accShape.String(), next.Shape.String())
				}
				accShape = u
				acc, err = CoerceValueToShape(next, accShape)
				if err != nil {
					return true, Value{}, err
				}
			}
			acc, err := CoerceValueToShape(acc, DefaultConcreteShape(accShape))
			if err != nil {
				return true, Value{}, err
			}
			return true, attachFaultToValue(acc, recv.Fault), nil

		case ast.OpScan:
			acc, fn := args[0], args[1]
			if acc.Kind == KindQuot {
				return true, Value{}, fmt.Errorf("%s: accumulator cannot be a block", opName)
			}
			accShape := acc.Shape
			out := make([]Value, 0, len(recv.Elems))
			for _, el := range recv.Elems {
				next, err := vm.evalBlock(fn, []Value{acc, attachFaultToValue(el, recv.Fault)}, opName)
				if err != nil {
					return true, Value{}, err
				}
				u, ok := UnifyShapes(accShape, next.Shape)
				if !ok {
					return true, Value{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
						opName, accShape.String(), next.Shape.String())
				}
				accShape = u
				acc, err = CoerceValueToShape(next, accShape)
				if err != nil {
					return true, Value{}, err
				}
				out = append(out, acc)
			}
			finalElemShape := DefaultConcreteShape(accShape)
			for i := range out {
				var cErr error
				out[i], cErr = CoerceValueToShape(out[i], finalElemShape)
				if cErr != nil {
					return true, Value{}, cErr
				}
			}
			av, err := ArrayVal(out)
			if err != nil {
				return true, Value{}, err
			}
			return true, attachFaultToValue(av, recv.Fault), nil
		}
	}

	// Structural leafwise `==` and `!=` on tuples (`KindPair`) and value `case class`es (`KindShape`) (§3.3 Tier 7, §4.1)
	if (op == ast.OpEq || op == ast.OpNe) && len(args) == 1 && (recv.Kind == KindPair || recv.Kind == KindShape) {
		res, err := vm.evalStructuralEq(dialect, recv, args[0], op == ast.OpNe, opName)
		return true, res, err
	}

	return false, Value{}, nil
}

func (vm *VM) evalShapeCopy(recv Value, fields []string, vals []Value) (Value, error) {
	sd, ok := vm.Shapes[recv.Shape.ShapeName]
	if !ok {
		return Value{}, fmt.Errorf("unknown shape %q", recv.Shape.ShapeName)
	}
	nextFields := make([]Value, len(sd.Slots))
	copy(nextFields, recv.Fields)
	for i, kw := range fields {
		idx := recv.Shape.SlotIndex(kw)
		if idx < 0 {
			return Value{}, fmt.Errorf("case class %s has no field %q in .copy(...)", sd.Name, kw)
		}
		nextFields[idx] = vals[i]
	}
	res, err := vm.constructShapeValue(sd.Name, nextFields)
	if err != nil {
		return Value{}, err
	}
	return attachFaultToValue(res, recv.Fault), nil
}

func collectAllValueFaults(v Value) FaultMask {
	fm := v.Fault
	switch v.Kind {
	case KindPair:
		if v.Left != nil {
			fm |= collectAllValueFaults(*v.Left)
		}
		if v.Right != nil {
			fm |= collectAllValueFaults(*v.Right)
		}
	case KindShape:
		for _, f := range v.Fields {
			fm |= collectAllValueFaults(f)
		}
	case KindArray:
		for _, e := range v.Elems {
			fm |= collectAllValueFaults(e)
		}
	}
	return fm
}

func collectPureFloatLeaves(v Value, out *[]float64) {
	switch v.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		*out = append(*out, v.AsF64())
	case KindPair:
		collectPureFloatLeaves(*v.Left, out)
		collectPureFloatLeaves(*v.Right, out)
	case KindShape:
		for _, f := range v.Fields {
			collectPureFloatLeaves(f, out)
		}
	case KindArray:
		for _, e := range v.Elems {
			collectPureFloatLeaves(e, out)
		}
	}
}

func (vm *VM) evalSolves(dialect ast.SyntaxDialect, xVal, tolVal, closureVal Value, opName string) (Value, error) {
	var capShapes []Shape
	for _, cv := range closureVal.QuotCapt {
		capShapes = append(capShapes, cv.Shape)
	}
	if closureVal.QuotHasSelf && closureVal.QuotSelf != nil {
		capShapes = append(capShapes, closureVal.QuotSelf.Shape)
	}
	fk, numLeaves, unifiedX, err := ValidateSolvesShape(dialect, xVal.Shape, tolVal.Shape, false, capShapes...)
	if err != nil {
		return Value{}, err
	}
	xCoerced, err := CoerceValueToShape(xVal, unifiedX)
	if err != nil {
		return Value{}, err
	}
	tolCoerced, err := CoerceValueToShape(tolVal, ScalarShape(fk))
	if err != nil {
		return Value{}, err
	}
	resVal, err := vm.evalBlock(closureVal, []Value{xCoerced}, opName)
	if err != nil {
		return Value{}, err
	}
	if shapeHasFloatLit(unifiedX) {
		u, uFK, uErr := UnifySolvesResidualShape(dialect, unifiedX, resVal.Shape)
		if uErr != nil {
			return Value{}, uErr
		}
		unifiedX = u
		fk = uFK
		xCoerced, err = CoerceValueToShape(xVal, unifiedX)
		if err != nil {
			return Value{}, err
		}
		tolCoerced, err = CoerceValueToShape(tolVal, ScalarShape(fk))
		if err != nil {
			return Value{}, err
		}
	} else {
		if err := CheckSolvesResidualShape(dialect, unifiedX, resVal.Shape); err != nil {
			return Value{}, err
		}
	}
	resCoerced, err := CoerceValueToShape(resVal, unifiedX)
	if err != nil {
		return Value{}, err
	}

	// Charge K threshold comparisons (§8.2): 1.0 W_dyn (2 half-units) per F32 leaf, 6.0 W_dyn (12 half-units) per F64 leaf.
	cmpHalf := int64(2)
	if fk == KindFloat64 {
		cmpHalf = 12
	}
	vm.OpHalfUnits += int64(numLeaves) * cmpHalf

	fm := collectAllValueFaults(xCoerced) | tolCoerced.Fault | collectAllValueFaults(resCoerced)
	tolF := tolCoerced.AsF64()
	if math.IsNaN(tolF) || math.IsInf(tolF, 0) {
		fm |= FaultNonFinite
	}
	var rLeaves []float64
	collectPureFloatLeaves(resCoerced, &rLeaves)
	converged := tolF >= 0.0
	for _, ri := range rLeaves {
		if math.IsNaN(ri) || math.IsInf(ri, 0) {
			fm |= FaultNonFinite
		}
		if !(math.Abs(ri) <= tolF) {
			converged = false
		}
	}
	if !converged {
		fm |= FaultNoConverge
	}
	return attachFaultToValue(xCoerced, fm), nil
}

func (vm *VM) evalStructuralEq(dialect ast.SyntaxDialect, a, b Value, isNe bool, opName string) (Value, error) {
	u, ok := UnifyShapes(a.Shape, b.Shape)
	if !ok {
		return Value{}, fmt.Errorf("%s: incompatible types %s and %s", opName, a.Shape.String(), b.Shape.String())
	}
	u = DefaultConcreteShape(u)
	ac, err := CoerceValueToShape(a, u)
	if err != nil {
		return Value{}, err
	}
	bc, err := CoerceValueToShape(b, u)
	if err != nil {
		return Value{}, err
	}
	var eqRec func(x, y Value) (bool, FaultMask, error)
	eqRec = func(x, y Value) (bool, FaultMask, error) {
		switch x.Kind {
		case KindInt:
			vm.OpHalfUnits += 2
			return x.I32 == y.I32, x.Fault | y.Fault, nil
		case KindBool:
			vm.OpHalfUnits += 2
			return x.Bool == y.Bool, x.Fault | y.Fault, nil
		case KindFloat, KindFloat64, KindFloatLit:
			if x.Kind == KindFloat64 {
				vm.OpHalfUnits += 12
			} else {
				vm.OpHalfUnits += 2
			}
			fm := x.Fault | y.Fault
			xf, yf := x.AsF64(), y.AsF64()
			if math.IsNaN(xf) || math.IsInf(xf, 0) || math.IsNaN(yf) || math.IsInf(yf, 0) {
				fm |= FaultNonFinite
			}
			return xf == yf, fm, nil
		case KindPair:
			lEq, lFm, err := eqRec(*x.Left, *y.Left)
			if err != nil {
				return false, 0, err
			}
			rEq, rFm, err := eqRec(*x.Right, *y.Right)
			if err != nil {
				return false, 0, err
			}
			if lEq != rEq || true {
				// Combine leaf comparisons via `&` (1.0 W_dyn)
				vm.OpHalfUnits += 2
			}
			return lEq && rEq, x.Fault | y.Fault | lFm | rFm, nil
		case KindShape:
			allEq := true
			fm := x.Fault | y.Fault
			for i := range x.Fields {
				fEq, fFm, err := eqRec(x.Fields[i], y.Fields[i])
				if err != nil {
					return false, 0, err
				}
				if i > 0 {
					vm.OpHalfUnits += 2
				}
				allEq = allEq && fEq
				fm |= fFm
			}
			return allEq, fm, nil
		default:
			return false, 0, fmt.Errorf("%s is not supported on %s", opName, x.Shape.String())
		}
	}
	eq, fm, err := eqRec(ac, bc)
	if err != nil {
		return Value{}, err
	}
	if isNe {
		eq = !eq
	}
	out := BoolVal(eq)
	out.Fault = fm
	return out, nil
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
	sc.polyScopes = []map[polySpecKey]SymVal{{}}
	sc.nextPolyID = 0
	if len(vm.ConstCache) > 0 || len(vm.peKnownConsts) > 0 {
		merged := make(map[string]Value, len(vm.ConstCache)+len(vm.peKnownConsts))
		for k, v := range vm.ConstCache {
			merged[k] = v
		}
		for k, v := range vm.peKnownConsts {
			merged[k] = v
		}
		sc.knownConsts = merged
	} else {
		sc.knownConsts = vm.ConstCache
	}
	symQ := valToScratchSymInts(sc, q, concreteInts)
	ifName := ast.OpIf.Format(corpusDialect(vm.Corpus))
	out, err := sc.execBlock(symQ, nil, ifName)
	if err != nil {
		return Shape{}, err
	}
	if out.Kind == KindQuot {
		return Shape{}, fmt.Errorf("%s: cannot return a block closure", ifName)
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
	return nil, fmt.Sprintf("%d|%d|%g|%t|%s|%t|%d|%d|%s|%s|%s", r.Kind, r.IntVal, r.FloatVal, r.BoolVal,
		r.Sym, r.IsConst, r.Op, r.TupleIdx, r.Selector, r.TargetShape, r.TargetModule)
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
	case KindFloat64:
		return SymVal{Kind: KindFloat64, Shape: v.Shape, Expr: "in_f64"}
	case KindFloatLit:
		return SymVal{Kind: KindFloatLit, Shape: v.Shape, ConstF64: v.F64, Expr: fmtF64Literal(v.F64)}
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
