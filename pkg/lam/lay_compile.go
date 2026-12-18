package lam

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// CompiledLayKernel holds the runtime-dimension (`C2`) C99, c-emu, or Apple Metal shader + host driver sources
// for a `.lay` `KernelDecl` (compiled WITHOUT `-dims` specialization).
type CompiledLayKernel struct {
	Target      Target
	FnName      string
	Header      string // C99 struct typedefs + function prototype
	Source      string // standalone C99 implementation (TargetC / TargetCEmu) or Metal `.metal` shader library (TargetMetal)
	HostDriver  string // Objective-C Metal command-buffer driver (TargetMetal)
	StageNames  []string
	DimParams   []string
	Inputs      []LayLeafABI
	Outputs     []LayLeafABI
	UsesDF64    bool
}

type layCTypeReg struct {
	target      Target
	byKey       map[string]string
	decls       []string
	faultByKey  map[string]string
	faultDecls  []string
	nextTupID   int
	nextArrID   int
	nextShID    int
	nextFaultID int
}

func newLayCTypeReg(target Target) *layCTypeReg {
	return &layCTypeReg{
		target:     target,
		byKey:      map[string]string{},
		faultByKey: map[string]string{},
	}
}

func isCompositeHostFaultShape(s Shape) bool {
	s = DefaultConcreteShape(s)
	return s.Kind == KindPair || s.Kind == KindShape || s.Kind == KindArray
}

func (r *layCTypeReg) faultWordType() string {
	if r.target == TargetMetal {
		return "uint"
	}
	return "uint32_t"
}

func (r *layCTypeReg) faultType(s Shape) string {
	s = DefaultConcreteShape(s)
	fw := r.faultWordType()
	if !isCompositeHostFaultShape(s) {
		return fw
	}
	key := layShapeCTypeKey(s)
	if existing, ok := r.faultByKey[key]; ok {
		return existing
	}
	switch s.Kind {
	case KindPair:
		lt := r.faultType(*s.Left)
		rt := r.faultType(*s.Right)
		r.nextFaultID++
		name := fmt.Sprintf("lam_ftup_%d_t", r.nextFaultID)
		decl := fmt.Sprintf("typedef struct {\n    %s top;\n    %s f0;\n    %s f1;\n} %s;", fw, lt, rt, name)
		r.faultByKey[key] = name
		r.faultDecls = append(r.faultDecls, decl)
		return name
	case KindShape:
		fieldTys := make([]string, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fieldTys[i] = r.faultType(sl)
		}
		r.nextFaultID++
		name := fmt.Sprintf("lam_fsh_%s_%d_t", sanitizeABIIdent(s.ShapeName), r.nextFaultID)
		var sb strings.Builder
		fmt.Fprintf(&sb, "typedef struct {\n    %s top;\n", fw)
		for i, sn := range s.SlotNames {
			fmt.Fprintf(&sb, "    %s f_%s;\n", fieldTys[i], sanitizeABIIdent(sn))
		}
		fmt.Fprintf(&sb, "} %s;", name)
		r.faultByKey[key] = name
		r.faultDecls = append(r.faultDecls, sb.String())
		return name
	case KindArray:
		et := r.faultType(*s.Elem)
		r.nextFaultID++
		name := fmt.Sprintf("lam_farr_%d_t", r.nextFaultID)
		decl := fmt.Sprintf("typedef struct {\n    %s top;\n    %s el[%d];\n} %s;", fw, et, s.ArrayLen, name)
		r.faultByKey[key] = name
		r.faultDecls = append(r.faultDecls, decl)
		return name
	}
	return fw
}

func (r *layCTypeReg) scalarType(k Kind) string {
	switch k {
	case KindFloat, KindFloatLit:
		if r.target == TargetC {
			return "double"
		}
		return "float"
	case KindFloat64:
		if r.target == TargetC {
			return "double"
		}
		if r.target == TargetMetal {
			return "ulong"
		}
		return "uint64_t"
	case KindInt:
		if r.target == TargetMetal {
			return "int"
		}
		return "int32_t"
	case KindBool:
		if r.target == TargetMetal {
			return "uchar"
		}
		return "uint8_t"
	default:
		return "uint8_t"
	}
}

func (r *layCTypeReg) staticAssertLine(typeName string, expectedBytes int) string {
	if r.target == TargetMetal {
		return fmt.Sprintf("static_assert(sizeof(%s) == %du, \"ABI layout mismatch for %s\");", typeName, expectedBytes, typeName)
	}
	return fmt.Sprintf("_Static_assert(sizeof(%s) == %d, \"ABI layout mismatch for %s\");", typeName, expectedBytes, typeName)
}

func layShapeCTypeKey(s Shape) string {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindFloat, KindFloatLit:
		return "f32"
	case KindFloat64:
		return "f64"
	case KindInt:
		return "i32"
	case KindBool:
		return "bool"
	case KindZeroCot:
		return "zero"
	case KindPair:
		return "(" + layShapeCTypeKey(*s.Left) + "," + layShapeCTypeKey(*s.Right) + ")"
	case KindArray:
		return fmt.Sprintf("[%d]%s", s.ArrayLen, layShapeCTypeKey(*s.Elem))
	case KindShape:
		parts := make([]string, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			parts[i] = s.SlotNames[i] + ":" + layShapeCTypeKey(sl)
		}
		return s.ShapeName + "{" + strings.Join(parts, ",") + "}"
	}
	return s.String()
}

// cType returns the C99 / Metal MSL ABI type name for any concrete non-empty `.lam` value `Shape`.
func (r *layCTypeReg) cType(s Shape) string {
	s = DefaultConcreteShape(s)
	sz, _ := LayElemLayout(s, r.target)
	if sz == 0 {
		return "uint8_t"
	}
	switch s.Kind {
	case KindFloat, KindFloatLit, KindFloat64, KindInt, KindBool:
		return r.scalarType(s.Kind)
	}

	key := layShapeCTypeKey(s)
	if existing, ok := r.byKey[key]; ok {
		return existing
	}

	switch s.Kind {
	case KindPair:
		lSz, _ := LayElemLayout(*s.Left, r.target)
		rSz, _ := LayElemLayout(*s.Right, r.target)
		var lTy, rTy string
		if lSz > 0 {
			lTy = r.cType(*s.Left)
		}
		if rSz > 0 {
			rTy = r.cType(*s.Right)
		}
		r.nextTupID++
		name := fmt.Sprintf("lam_tup_%d_t", r.nextTupID)
		var sb strings.Builder
		sb.WriteString("typedef struct {\n")
		if lSz > 0 {
			fmt.Fprintf(&sb, "    %s f0;\n", lTy)
		}
		if rSz > 0 {
			fmt.Fprintf(&sb, "    %s f1;\n", rTy)
		}
		fmt.Fprintf(&sb, "} %s;\n%s", name, r.staticAssertLine(name, sz))
		r.byKey[key] = name
		r.decls = append(r.decls, sb.String())
		return name

	case KindShape:
		fieldTys := make([]string, len(s.SlotShapes))
		fieldSzs := make([]int, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fSz, _ := LayElemLayout(sl, r.target)
			fieldSzs[i] = fSz
			if fSz > 0 {
				fieldTys[i] = r.cType(sl)
			}
		}
		r.nextShID++
		suffix := "f32"
		if s.ShapePrec == "f64" {
			suffix = "f64"
		}
		name := fmt.Sprintf("lam_sh_%s_%s_%d_t", sanitizeABIIdent(s.ShapeName), suffix, r.nextShID)
		var sb strings.Builder
		sb.WriteString("typedef struct {\n")
		for i, sn := range s.SlotNames {
			if fieldSzs[i] > 0 {
				fmt.Fprintf(&sb, "    %s f_%s;\n", fieldTys[i], sanitizeABIIdent(sn))
			}
		}
		fmt.Fprintf(&sb, "} %s;\n%s", name, r.staticAssertLine(name, sz))
		r.byKey[key] = name
		r.decls = append(r.decls, sb.String())
		return name

	case KindArray:
		elTy := r.cType(*s.Elem)
		r.nextArrID++
		name := fmt.Sprintf("lam_arr_%d_t", r.nextArrID)
		decl := fmt.Sprintf("typedef struct {\n    %s el[%d];\n} %s;\n%s",
			elTy, s.ArrayLen, name, r.staticAssertLine(name, sz))
		r.byKey[key] = name
		r.decls = append(r.decls, decl)
		return name
	}
	return "uint8_t"
}

func defaultLayKernelSymbol(corpus *ast.Corpus, kd ast.KernelDecl) string {
	pkgName := ""
	if corpus != nil {
		pkgName = corpus.Package
	}
	return ast.ScalaKernelSymbolName(pkgName, kd.Selector)
}

// CompileLayKernel compiles a `.lay` `KernelDecl` with symbolic runtime `int32_t` dimension parameters (`C2`)
// and native typed multi-buffer pointers for `TargetC`, `TargetCEmu`, or `TargetMetal`.
func CompileLayKernel(corpus *ast.Corpus, kd ast.KernelDecl, target Target) (*CompiledLayKernel, error) {
	plan, err := LowerLayKernel(corpus, kd)
	if err != nil {
		return nil, err
	}
	return CompileLayPlan(plan, target, defaultLayKernelSymbol(corpus, kd))
}

// CompileLayPlan compiles an already-lowered `LayKernelPlan` under symbol `fnName`.
func CompileLayPlan(plan *LayKernelPlan, target Target, fnName string) (*CompiledLayKernel, error) {
	if fnName == "" {
		fnName = defaultLayKernelSymbol(plan.Corpus, plan.Kernel)
	}
	if target == TargetMetal {
		return compileLayPlanMetal(plan, fnName)
	}
	return compileLayPlanC(plan, target, fnName)
}

// =============================================================================
// Shared SymVal <-> Native Typed C/MSL Struct Marshaling Helpers
// =============================================================================

func readTypedLValToSym(comp *compiler, lval string, s Shape) SymVal {
	s = DefaultConcreteShape(s)
	sz, _ := LayElemLayout(s, comp.target)
	if sz == 0 || s.Kind == KindZeroCot {
		return SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}
	}
	switch s.Kind {
	case KindFloat, KindFloatLit:
		return comp.letScalar(KindFloat, lval)
	case KindFloat64:
		if comp.target == TargetC {
			return comp.letScalar(KindFloat64, lval)
		}
		comp.usesDF64 = true
		return comp.letScalar(KindFloat64, fmt.Sprintf("df64_unpack_ieee64(%s)", lval))
	case KindInt:
		return comp.letScalar(KindInt, lval)
	case KindBool:
		return comp.letScalar(KindBool, fmt.Sprintf("((%s) != 0)", lval))
	case KindPair:
		var lv, rv SymVal
		lSz, _ := LayElemLayout(*s.Left, comp.target)
		rSz, _ := LayElemLayout(*s.Right, comp.target)
		if lSz > 0 {
			lv = readTypedLValToSym(comp, fmt.Sprintf("(%s).f0", lval), *s.Left)
		} else {
			lv = readTypedLValToSym(comp, "", *s.Left)
		}
		if rSz > 0 {
			rv = readTypedLValToSym(comp, fmt.Sprintf("(%s).f1", lval), *s.Right)
		} else {
			rv = readTypedLValToSym(comp, "", *s.Right)
		}
		return SymVal{Kind: KindPair, Shape: s, Left: &lv, Right: &rv}
	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fSz, _ := LayElemLayout(sl, comp.target)
			if fSz > 0 {
				fields[i] = readTypedLValToSym(comp, fmt.Sprintf("(%s).f_%s", lval, sanitizeABIIdent(s.SlotNames[i])), sl)
			} else {
				fields[i] = readTypedLValToSym(comp, "", sl)
			}
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: fields}
	case KindArray:
		elSh := *s.Elem
		arr := &SymArray{
			Len:       s.ArrayLen,
			ElemShape: elSh,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				return readTypedLValToSym(cc, fmt.Sprintf("(%s).el[%s]", lval, idxExpr), elSh), nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, Arr: arr}
	}
	return SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}
}

func writeSymToTypedLVal(comp *compiler, lval string, v SymVal, s Shape, faults *[]string) error {
	s = DefaultConcreteShape(s)
	v, err := comp.coerceSymToShape(v, s)
	if err != nil {
		return err
	}
	if v.FaultExpr != "" {
		*faults = append(*faults, v.FaultExpr)
	}
	sz, _ := LayElemLayout(s, comp.target)
	if sz == 0 || s.Kind == KindZeroCot {
		return nil
	}
	switch s.Kind {
	case KindFloat, KindFloatLit:
		sv := comp.ensureScalarBound(v)
		if sv.FaultExpr != "" {
			*faults = append(*faults, sv.FaultExpr)
		}
		if comp.target == TargetC {
			*faults = append(*faults, fmt.Sprintf("(lam_isfinite_f64(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
		} else {
			*faults = append(*faults, fmt.Sprintf("(lam_isfinite_f32(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
		}
		comp.emit("%s = %s;", lval, sv.Expr)
		return nil
	case KindFloat64:
		sv := comp.ensureScalarBound(v)
		if sv.FaultExpr != "" {
			*faults = append(*faults, sv.FaultExpr)
		}
		if comp.target == TargetC {
			*faults = append(*faults, fmt.Sprintf("(lam_isfinite_f64(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
			comp.emit("%s = %s;", lval, sv.Expr)
		} else {
			comp.usesDF64 = true
			*faults = append(*faults, fmt.Sprintf("(df64_isfinite(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
			comp.emit("%s = df64_pack_ieee64(%s);", lval, sv.Expr)
		}
		return nil
	case KindInt:
		sv := comp.ensureScalarBound(v)
		if sv.FaultExpr != "" {
			*faults = append(*faults, sv.FaultExpr)
		}
		comp.emit("%s = %s;", lval, sv.Expr)
		return nil
	case KindBool:
		sv := comp.ensureScalarBound(v)
		if sv.FaultExpr != "" {
			*faults = append(*faults, sv.FaultExpr)
		}
		comp.emit("%s = (%s) ? 1u : 0u;", lval, sv.Expr)
		return nil
	case KindPair:
		lSz, _ := LayElemLayout(*s.Left, comp.target)
		rSz, _ := LayElemLayout(*s.Right, comp.target)
		if lSz > 0 {
			if err := writeSymToTypedLVal(comp, fmt.Sprintf("(%s).f0", lval), *v.Left, *s.Left, faults); err != nil {
				return err
			}
		} else if v.Left != nil && v.Left.FaultExpr != "" {
			*faults = append(*faults, v.Left.FaultExpr)
		}
		if rSz > 0 {
			if err := writeSymToTypedLVal(comp, fmt.Sprintf("(%s).f1", lval), *v.Right, *s.Right, faults); err != nil {
				return err
			}
		} else if v.Right != nil && v.Right.FaultExpr != "" {
			*faults = append(*faults, v.Right.FaultExpr)
		}
		return nil
	case KindShape:
		for i, sl := range s.SlotShapes {
			fSz, _ := LayElemLayout(sl, comp.target)
			if fSz > 0 {
				if err := writeSymToTypedLVal(comp, fmt.Sprintf("(%s).f_%s", lval, sanitizeABIIdent(s.SlotNames[i])), v.Fields[i], sl, faults); err != nil {
					return err
				}
			} else if v.Fields[i].FaultExpr != "" {
				*faults = append(*faults, v.Fields[i].FaultExpr)
			}
		}
		return nil
	case KindArray:
		if v.Arr.ArrFault != "" {
			*faults = append(*faults, v.Arr.ArrFault)
		}
		arrFltVar := comp.fresh("laflt")
		comp.emit("uint32_t %s = 0u;", arrFltVar)
		idxVar := comp.fresh("lai")
		comp.emit("for (int %s = 0; %s < %d; %s++) {", idxVar, idxVar, s.ArrayLen, idxVar)
		comp.indent++
		comp.pushHeapScope()
		el, err := v.Arr.ElemAt(comp, idxVar)
		if err != nil {
			return err
		}
		var elemFaults []string
		if err := writeSymToTypedLVal(comp, fmt.Sprintf("(%s).el[%s]", lval, idxVar), el, *s.Elem, &elemFaults); err != nil {
			return err
		}
		if ef := comp.orFaultExprs(elemFaults...); ef != "" {
			comp.emit("%s |= %s;", arrFltVar, ef)
		}
		comp.popAndEmitHeapScope()
		comp.indent--
		comp.emit("}")
		*faults = append(*faults, arrFltVar)
		return nil
	}
	return nil
}

func readTypedLValToSymWithLeafFault(comp *compiler, lval, flval string, s Shape) SymVal {
	s = DefaultConcreteShape(s)
	if !isCompositeHostFaultShape(s) {
		return comp.attachFaultToSym(readTypedLValToSym(comp, lval, s), flval)
	}
	topFlt := fmt.Sprintf("(%s).top", flval)
	switch s.Kind {
	case KindPair:
		lv := readTypedLValToSymWithLeafFault(comp, fmt.Sprintf("(%s).f0", lval), fmt.Sprintf("(%s).f0", flval), *s.Left)
		rv := readTypedLValToSymWithLeafFault(comp, fmt.Sprintf("(%s).f1", lval), fmt.Sprintf("(%s).f1", flval), *s.Right)
		return comp.attachFaultToSym(SymVal{Kind: KindPair, Shape: s, Left: &lv, Right: &rv}, topFlt)
	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fn := sanitizeABIIdent(s.SlotNames[i])
			fields[i] = readTypedLValToSymWithLeafFault(comp, fmt.Sprintf("(%s).f_%s", lval, fn), fmt.Sprintf("(%s).f_%s", flval, fn), sl)
		}
		return comp.attachFaultToSym(SymVal{Kind: KindShape, Shape: s, Fields: fields}, topFlt)
	case KindArray:
		elSh := *s.Elem
		arr := &SymArray{
			Len:       s.ArrayLen,
			ElemShape: elSh,
			ArrFault:  topFlt,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				el := readTypedLValToSymWithLeafFault(cc, fmt.Sprintf("(%s).el[%s]", lval, idxExpr), fmt.Sprintf("(%s).el[%s]", flval, idxExpr), elSh)
				return cc.attachFaultToSym(el, topFlt), nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, FaultExpr: topFlt, Arr: arr}
	}
	return comp.attachFaultToSym(readTypedLValToSym(comp, lval, s), flval)
}

func readHostVarSym(comp *compiler, hvExpr, fltExpr, efltExpr string, s Shape) SymVal {
	s = DefaultConcreteShape(s)
	if !isCompositeHostFaultShape(s) {
		return comp.attachFaultToSym(readTypedLValToSym(comp, hvExpr, s), fltExpr)
	}
	return readTypedLValToSymWithLeafFault(comp, hvExpr, efltExpr, s)
}

func writeSymToTypedLValWithLeafFault(comp *compiler, lval, flval string, v SymVal, s Shape, allFaults *[]string) error {
	s = DefaultConcreteShape(s)
	if !isCompositeHostFaultShape(s) {
		var lf []string
		sz, _ := LayElemLayout(s, comp.target)
		if sz > 0 {
			if err := writeSymToTypedLVal(comp, lval, v, s, &lf); err != nil {
				return err
			}
		} else if v.FaultExpr != "" {
			lf = append(lf, v.FaultExpr)
		}
		lfe := comp.orFaultExprs(lf...)
		if lfe == "" {
			lfe = "0u"
		}
		comp.emit("%s = %s;", flval, lfe)
		if lfe != "0u" {
			*allFaults = append(*allFaults, flval)
		}
		return nil
	}
	var err error
	v, err = comp.coerceSymToShape(v, s)
	if err != nil {
		return err
	}
	switch s.Kind {
	case KindPair:
		tf := v.FaultExpr
		if tf == "" {
			tf = "0u"
		}
		comp.emit("(%s).top = %s;", flval, tf)
		if tf != "0u" {
			*allFaults = append(*allFaults, fmt.Sprintf("(%s).top", flval))
		}
		if err := writeSymToTypedLValWithLeafFault(comp, fmt.Sprintf("(%s).f0", lval), fmt.Sprintf("(%s).f0", flval), *v.Left, *s.Left, allFaults); err != nil {
			return err
		}
		return writeSymToTypedLValWithLeafFault(comp, fmt.Sprintf("(%s).f1", lval), fmt.Sprintf("(%s).f1", flval), *v.Right, *s.Right, allFaults)

	case KindShape:
		tf := v.FaultExpr
		if tf == "" {
			tf = "0u"
		}
		comp.emit("(%s).top = %s;", flval, tf)
		if tf != "0u" {
			*allFaults = append(*allFaults, fmt.Sprintf("(%s).top", flval))
		}
		for i, sl := range s.SlotShapes {
			fn := sanitizeABIIdent(s.SlotNames[i])
			if err := writeSymToTypedLValWithLeafFault(comp, fmt.Sprintf("(%s).f_%s", lval, fn), fmt.Sprintf("(%s).f_%s", flval, fn), v.Fields[i], sl, allFaults); err != nil {
				return err
			}
		}
		return nil

	case KindArray:
		tf := comp.orFaultExprs(v.FaultExpr, v.Arr.ArrFault)
		if tf == "" {
			tf = "0u"
		}
		comp.emit("(%s).top = %s;", flval, tf)
		arrFltVar := comp.fresh("laflt")
		comp.emit("%s %s = (%s).top;", comp.faultUintType(), arrFltVar, flval)
		idxVar := comp.fresh("lai")
		comp.emit("for (int %s = 0; %s < %d; %s++) {", idxVar, idxVar, s.ArrayLen, idxVar)
		comp.indent++
		comp.pushHeapScope()
		el, err := v.Arr.ElemAt(comp, idxVar)
		if err != nil {
			return err
		}
		var elemFaults []string
		if err := writeSymToTypedLValWithLeafFault(comp, fmt.Sprintf("(%s).el[%s]", lval, idxVar), fmt.Sprintf("(%s).el[%s]", flval, idxVar), el, *s.Elem, &elemFaults); err != nil {
			return err
		}
		if ef := comp.orFaultExprs(elemFaults...); ef != "" {
			comp.emit("%s |= %s;", arrFltVar, ef)
		}
		comp.popAndEmitHeapScope()
		comp.indent--
		comp.emit("}")
		*allFaults = append(*allFaults, arrFltVar)
		return nil
	}
	return nil
}

func writeHostVarSym(comp *compiler, hvLVal, fltLVal, efltLVal string, v SymVal, s Shape) error {
	s = DefaultConcreteShape(s)
	if !isCompositeHostFaultShape(s) {
		var faults []string
		outSz, _ := LayElemLayout(s, comp.target)
		if outSz > 0 {
			if err := writeSymToTypedLVal(comp, hvLVal, v, s, &faults); err != nil {
				return err
			}
		} else if v.FaultExpr != "" {
			faults = append(faults, v.FaultExpr)
		}
		fe := comp.orFaultExprs(faults...)
		if fe == "" {
			fe = "0u"
		}
		comp.emit("%s = %s;", fltLVal, fe)
		return nil
	}
	var allFaults []string
	if err := writeSymToTypedLValWithLeafFault(comp, hvLVal, efltLVal, v, s, &allFaults); err != nil {
		return err
	}
	fe := comp.orFaultExprs(allFaults...)
	if fe == "" {
		fe = "0u"
	}
	comp.emit("%s = %s;", fltLVal, fe)
	return nil
}

func makeTypedZeroSym(comp *compiler, s Shape) SymVal {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindZeroCot:
		return SymVal{Kind: KindZeroCot, Shape: s}
	case KindFloat, KindFloatLit:
		if comp.target == TargetC {
			return SymVal{Kind: KindFloat, Shape: s, Expr: "0.0"}
		}
		return SymVal{Kind: KindFloat, Shape: s, Expr: "0.0f"}
	case KindFloat64:
		if comp.target == TargetC {
			return SymVal{Kind: KindFloat64, Shape: s, Expr: "0.0"}
		}
		comp.usesDF64 = true
		return SymVal{Kind: KindFloat64, Shape: s, Expr: "df64_make(0.0f, 0.0f)"}
	case KindInt:
		return SymVal{Kind: KindInt, Shape: s, Expr: "0"}
	case KindBool:
		return SymVal{Kind: KindBool, Shape: s, Expr: "false"}
	case KindPair:
		l := makeTypedZeroSym(comp, *s.Left)
		r := makeTypedZeroSym(comp, *s.Right)
		return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
	case KindShape:
		flds := make([]SymVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = makeTypedZeroSym(comp, sl)
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: flds}
	case KindArray:
		elZ := makeTypedZeroSym(comp, *s.Elem)
		return SymVal{
			Kind:  KindArray,
			Shape: s,
			Arr: &SymArray{
				Len:       s.ArrayLen,
				ElemShape: *s.Elem,
				ElemAt: func(_ *compiler, _ string) (SymVal, error) {
					return elZ, nil
				},
			},
		}
	}
	return SymVal{Kind: KindZeroCot, Shape: s}
}

func readGuardedLayBufElemSym(cc *compiler, reg *layCTypeReg, elemLVal string, lenExpr string, elSh Shape) SymVal {
	elSh = DefaultConcreteShape(elSh)
	sz, _ := LayElemLayout(elSh, cc.target)
	if sz == 0 || elSh.Kind == KindZeroCot {
		return SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}
	}
	tmp := cc.fresh("capel")
	cTy := reg.cType(elSh)
	if cc.target == TargetMetal {
		cc.emit("%s %s = {};", cTy, tmp)
	} else {
		cc.emit("%s %s; memset(&%s, 0, sizeof(%s));", cTy, tmp, tmp, tmp)
	}
	cc.emit("if ((%s) > 0) { %s = %s; }", lenExpr, tmp, elemLVal)
	return readTypedLValToSym(cc, tmp, elSh)
}

func layDimShaderExpr(comp *compiler, d LayDim, hostVarExpr func(hv string) string) string {
	if d.HostVar != "" {
		return hostVarExpr(d.HostVar)
	}
	if d.Concrete > 0 {
		return strconv.Itoa(d.Concrete)
	}
	parts := make([]string, len(d.Atoms))
	for i, a := range d.Atoms {
		if _, err := strconv.Atoi(a); err == nil {
			parts[i] = a
		} else if comp.target == TargetMetal {
			parts[i] = "_args.dim_" + sanitizeABIIdent(a)
		} else {
			parts[i] = "dim_" + sanitizeABIIdent(a)
		}
	}
	if len(parts) == 1 {
		return parts[0]
	}
	return "(" + strings.Join(parts, " * ") + ")"
}

func emitZeroLenShift3DFaultLinesC(views []*LayBufView, faultSink string) []string {
	var lines []string
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewShift3D:
			dh := v.DimsHostVar
			dl := v.DeltaHostVar
			lines = append(lines, fmt.Sprintf("%s |= (%s_flt | %s_flt);", faultSink, dh, dl))
			lines = append(lines, fmt.Sprintf(
				"if ((%s).f0 < 0 || (%s).f1.f0 < 0 || (%s).f1.f1 < 0 || ((%s).f0 != 0 && (%s).f1.f0 != 0 && (%s).f1.f1 != 0)) { %s |= LAM_FAULT_OOB; }",
				dh, dh, dh, dh, dh, dh, faultSink,
			))
			walk(v.Base)
		case LayViewZip:
			walk(v.Left)
			walk(v.Right)
		case LayViewMap, LayViewGrid2DRow, LayViewGrid2DCol:
			walk(v.Base)
		}
	}
	for _, vw := range views {
		walk(vw)
	}
	return lines
}

func emitActiveLenShift3DFaultLinesC(views []*LayBufView, lenExpr string, faultSink string) []string {
	var lines []string
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewShift3D:
			dh := v.DimsHostVar
			dl := v.DeltaHostVar
			lines = append(lines, fmt.Sprintf("%s |= (%s_flt | %s_flt);", faultSink, dh, dl))
			lines = append(lines, fmt.Sprintf(
				"if ((%s).f0 <= 0 || (%s).f1.f0 <= 0 || (%s).f1.f1 <= 0 || (int64_t)(%s).f0 * (int64_t)(%s).f1.f0 > (int64_t)(%s) || (int64_t)(%s).f0 * (int64_t)(%s).f1.f0 * (int64_t)(%s).f1.f1 != (int64_t)(%s)) { %s |= LAM_FAULT_OOB; }",
				dh, dh, dh, dh, dh, lenExpr, dh, dh, dh, lenExpr, faultSink,
			))
			walk(v.Base)
		case LayViewZip:
			walk(v.Left)
			walk(v.Right)
		case LayViewMap, LayViewGrid2DRow, LayViewGrid2DCol:
			walk(v.Base)
		}
	}
	for _, vw := range views {
		walk(vw)
	}
	return lines
}

func readLayViewElemSym(
	comp *compiler,
	reg *layCTypeReg,
	v *LayBufView,
	idxExpr string,
	lenExpr string,
	hostVarExpr func(hv string) string,
) (SymVal, error) {
	switch v.Kind {
	case LayViewPhysical:
		sz, _ := LayElemLayout(v.ElemShape, comp.target)
		if sz == 0 {
			return SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, nil
		}
		return readTypedLValToSym(comp, fmt.Sprintf("%s[%s]", v.BufID, idxExpr), v.ElemShape), nil

	case LayViewIota:
		return comp.letScalar(KindInt, idxExpr), nil

	case LayViewZip:
		lv, err := readLayViewElemSym(comp, reg, v.Left, idxExpr, lenExpr, hostVarExpr)
		if err != nil {
			return SymVal{}, err
		}
		rv, err := readLayViewElemSym(comp, reg, v.Right, idxExpr, lenExpr, hostVarExpr)
		if err != nil {
			return SymVal{}, err
		}
		zSh := PairShape(lv.Shape, rv.Shape)
		zSh.TupleArity = v.ElemShape.TupleArity
		return SymVal{
			Kind:  KindPair,
			Shape: zSh,
			Left:  &lv,
			Right: &rv,
		}, nil

	case LayViewShift3D:
		dimsSym := readTypedLValToSym(comp, hostVarExpr(v.DimsHostVar), TupleShape([]Shape{ScalarShape(KindInt), ScalarShape(KindInt), ScalarShape(KindInt)}))
		deltaSym := readTypedLValToSym(comp, hostVarExpr(v.DeltaHostVar), TupleShape([]Shape{ScalarShape(KindInt), ScalarShape(KindInt), ScalarShape(KindInt)}))
		nxV := comp.letScalar(KindInt, dimsSym.Left.Expr)
		nyV := comp.letScalar(KindInt, dimsSym.Right.Left.Expr)
		nzV := comp.letScalar(KindInt, dimsSym.Right.Right.Expr)
		dxV := comp.letScalar(KindInt, deltaSym.Left.Expr)
		dyV := comp.letScalar(KindInt, deltaSym.Right.Left.Expr)
		dzV := comp.letScalar(KindInt, deltaSym.Right.Right.Expr)

		lenV := comp.letScalar(KindInt, lenExpr)
		validV := comp.letScalar(KindBool, fmt.Sprintf(
			"(%s > 0 && %s > 0 && %s > 0 && %s <= %s && %s <= (%s / %s) && (%s * %s) <= (%s / %s) && (%s * %s * %s) == %s)",
			nxV.Expr, nyV.Expr, nzV.Expr,
			nxV.Expr, lenV.Expr,
			nyV.Expr, lenV.Expr, nxV.Expr,
			nxV.Expr, nyV.Expr, lenV.Expr, nzV.Expr,
			nxV.Expr, nyV.Expr, nzV.Expr, lenV.Expr,
		))
		dimFault := comp.letFault(fmt.Sprintf("(%s ? 0u : LAM_FAULT_OOB)", validV.Expr))
		comp.recordViewFault(dimFault)
		nxSafe := comp.letScalar(KindInt, fmt.Sprintf("(%s ? %s : %s)", validV.Expr, nxV.Expr, lenV.Expr))
		nySafe := comp.letScalar(KindInt, fmt.Sprintf("(%s ? %s : 1)", validV.Expr, nyV.Expr))
		nzSafe := comp.letScalar(KindInt, fmt.Sprintf("(%s ? %s : 1)", validV.Expr, nzV.Expr))

		idxV := comp.letScalar(KindInt, idxExpr)
		izV := comp.letScalar(KindInt, fmt.Sprintf("(%s %% %s)", idxV.Expr, nzSafe.Expr))
		iyV := comp.letScalar(KindInt, fmt.Sprintf("((%s / %s) %% %s)", idxV.Expr, nzSafe.Expr, nySafe.Expr))
		ixV := comp.letScalar(KindInt, fmt.Sprintf("(%s / (%s * %s))", idxV.Expr, nySafe.Expr, nzSafe.Expr))

		if v.HaloMode == "zero" {
			inB := comp.letScalar(KindBool, fmt.Sprintf(
				"(%s >= -%s && %s < (%s - %s) && %s >= -%s && %s < (%s - %s) && %s >= -%s && %s < (%s - %s))",
				dxV.Expr, ixV.Expr, dxV.Expr, nxSafe.Expr, ixV.Expr,
				dyV.Expr, iyV.Expr, dyV.Expr, nySafe.Expr, iyV.Expr,
				dzV.Expr, izV.Expr, dzV.Expr, nzSafe.Expr, izV.Expr,
			))
			rxV := comp.letScalar(KindInt, fmt.Sprintf("(%s ? (%s + %s) : 0)", inB.Expr, ixV.Expr, dxV.Expr))
			ryV := comp.letScalar(KindInt, fmt.Sprintf("(%s ? (%s + %s) : 0)", inB.Expr, iyV.Expr, dyV.Expr))
			rzV := comp.letScalar(KindInt, fmt.Sprintf("(%s ? (%s + %s) : 0)", inB.Expr, izV.Expr, dzV.Expr))
			clampedSrc := comp.letScalar(KindInt, fmt.Sprintf(
				"(((%s * %s) + %s) * %s + %s)",
				rxV.Expr, nySafe.Expr, ryV.Expr, nzSafe.Expr, rzV.Expr,
			))
			baseVal, err := readLayViewElemSym(comp, reg, v.Base, clampedSrc.Expr, lenV.Expr, hostVarExpr)
			if err != nil {
				return SymVal{}, err
			}
			zeroVal := makeTypedZeroSym(comp, v.ElemShape)
			selVal, err := comp.symSelect(inB, baseVal, zeroVal)
			if err != nil {
				return SymVal{}, err
			}
			return comp.attachFaultToSym(selVal, dimFault), nil
		}

		// `#periodic`:
		sxV := comp.letScalar(KindInt, fmt.Sprintf("euclid_mod_add(%s, %s, %s)", ixV.Expr, dxV.Expr, nxSafe.Expr))
		syV := comp.letScalar(KindInt, fmt.Sprintf("euclid_mod_add(%s, %s, %s)", iyV.Expr, dyV.Expr, nySafe.Expr))
		szV := comp.letScalar(KindInt, fmt.Sprintf("euclid_mod_add(%s, %s, %s)", izV.Expr, dzV.Expr, nzSafe.Expr))
		srcIdx := comp.letScalar(KindInt, fmt.Sprintf("(((%s * %s) + %s) * %s + %s)",
			sxV.Expr, nySafe.Expr, syV.Expr, nzSafe.Expr, szV.Expr))
		baseVal, err := readLayViewElemSym(comp, reg, v.Base, srcIdx.Expr, lenV.Expr, hostVarExpr)
		if err != nil {
			return SymVal{}, err
		}
		return comp.attachFaultToSym(baseVal, dimFault), nil

	case LayViewGrid2DRow:
		colsE := layDimShaderExpr(comp, v.ColsDim, hostVarExpr)
		baseLenE := layDimShaderExpr(comp, v.Base.Dim, hostVarExpr)
		rowIdx := comp.letScalar(KindInt, fmt.Sprintf("((%s) / (%s))", idxExpr, colsE))
		return readLayViewElemSym(comp, reg, v.Base, rowIdx.Expr, baseLenE, hostVarExpr)

	case LayViewGrid2DCol:
		colsE := layDimShaderExpr(comp, v.ColsDim, hostVarExpr)
		colIdx := comp.letScalar(KindInt, fmt.Sprintf("((%s) %% (%s))", idxExpr, colsE))
		return readLayViewElemSym(comp, reg, v.Base, colIdx.Expr, colsE, hostVarExpr)

	case LayViewMap:
		baseSym, err := readLayViewElemSym(comp, reg, v.Base, idxExpr, lenExpr, hostVarExpr)
		if err != nil {
			return SymVal{}, err
		}
		inShape := DefaultConcreteShape(v.Base.ElemShape)
		peNames, peShapes := buildPlyParamList([]string{v.MapPar}, []Shape{inShape}, v.MapHostCaps, v.MapCapShapes, v.MapBufCaps)
		retSh := DefaultConcreteShape(v.ElemShape)
		peRes, err := PartialEvalBody(comp.corpus, v.MapBody, false, Shape{}, peNames, peShapes, PEOptions{
			HoistInlineConstArrays:   true,
			ReturnShape:              &retSh,
			ForbidRuntimeBufferLoops: true,
		})
		if err != nil {
			return SymVal{}, err
		}
		if comp.knownConsts == nil && len(peRes.KnownConsts) > 0 {
			comp.knownConsts = map[string]Value{}
		}
		for k, kv := range peRes.KnownConsts {
			comp.knownConsts[k] = kv
		}
		savedCorpus := comp.corpus
		comp.corpus = peRes.Corpus
		savedShapes := comp.shapes
		comp.shapes = peRes.Corpus.ShapeMap()
		savedModMethods := comp.modMethods
		comp.modMethods = peRes.Corpus.ModuleMethodMap()
		savedConsts := comp.consts
		comp.consts = peRes.Corpus.ConstMap()

		env := &symEnv{vars: map[string]SymVal{v.MapPar: baseSym}}
		for i, hc := range v.MapHostCaps {
			env.vars[layHostCapParam(hc)] = readHostVarSym(comp, hostVarExpr(hc), hostVarExpr(hc)+"_flt", hostVarExpr(hc)+"_eflt", v.MapCapShapes[i])
		}
		for _, bc := range v.MapBufCaps {
			bLen := layDimShaderExpr(comp, bc.Dim, hostVarExpr)
			elSh := bc.ElemShape
			bID := bc.BufID
			env.vars[bc.VarName] = SymVal{
				Kind:  KindArray,
				Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
				Arr: &SymArray{
					LenExpr:   bLen,
					ElemShape: elSh,
					ElemAt: func(cc *compiler, idx string) (SymVal, error) {
						return readGuardedLayBufElemSym(cc, reg, fmt.Sprintf("%s[%s]", bID, idx), bLen, elSh), nil
					},
				},
			}
		}
		resSym, err := comp.evalBody(peRes.Body, env)
		comp.corpus = savedCorpus
		comp.shapes = savedShapes
		comp.modMethods = savedModMethods
		comp.consts = savedConsts
		if err != nil {
			return SymVal{}, err
		}
		resSym, err = comp.coerceSymToShape(resSym, retSh)
		if err != nil {
			return SymVal{}, err
		}
		return comp.attachFaultToSym(resSym, baseSym.FaultExpr), nil
	}
	return SymVal{}, fmt.Errorf("unsupported LayBufView kind %v", v.Kind)
}

func layDimCExpr(d LayDim, hostVarExpr func(hv string) string) string {
	if d.HostVar != "" {
		return hostVarExpr(d.HostVar)
	}
	if d.Concrete > 0 {
		return strconv.Itoa(d.Concrete)
	}
	parts := make([]string, len(d.Atoms))
	for i, a := range d.Atoms {
		if _, err := strconv.Atoi(a); err == nil {
			parts[i] = a
		} else {
			parts[i] = "dim_" + sanitizeABIIdent(a)
		}
	}
	if len(parts) == 1 {
		return parts[0]
	}
	return "(" + strings.Join(parts, " * ") + ")"
}

// collectViewPhysBufs gathers all unique physical `BufID`s referenced inside `views` and `bufCaps`.
func collectViewPhysBufs(views []*LayBufView, bufCaps []LayCapturedBuf) []string {
	seen := map[string]bool{}
	var out []string
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewPhysical:
			if !seen[v.BufID] {
				seen[v.BufID] = true
				out = append(out, v.BufID)
			}
		case LayViewShift3D, LayViewGrid2DRow, LayViewGrid2DCol:
			walk(v.Base)
		case LayViewMap:
			walk(v.Base)
			for _, bc := range v.MapBufCaps {
				if !seen[bc.BufID] {
					seen[bc.BufID] = true
					out = append(out, bc.BufID)
				}
			}
		case LayViewZip:
			walk(v.Left)
			walk(v.Right)
		}
	}
	for _, vw := range views {
		walk(vw)
	}
	for _, bc := range bufCaps {
		if !seen[bc.BufID] {
			seen[bc.BufID] = true
			out = append(out, bc.BufID)
		}
	}
	return out
}

func collectViewHostVars(views []*LayBufView, hostCaps []string) []string {
	seen := map[string]bool{}
	var out []string
	add := func(hv string) {
		if hv != "" && !seen[hv] {
			seen[hv] = true
			out = append(out, hv)
		}
	}
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		if v.Dim.HostVar != "" {
			add(v.Dim.HostVar)
		}
		switch v.Kind {
		case LayViewShift3D:
			add(v.DimsHostVar)
			add(v.DeltaHostVar)
			walk(v.Base)
		case LayViewGrid2DRow, LayViewGrid2DCol:
			if v.ColsDim.HostVar != "" {
				add(v.ColsDim.HostVar)
			}
			walk(v.Base)
		case LayViewMap:
			for _, hc := range v.MapHostCaps {
				add(hc)
			}
			for _, bc := range v.MapBufCaps {
				if bc.Dim.HostVar != "" {
					add(bc.Dim.HostVar)
				}
			}
			walk(v.Base)
		case LayViewZip:
			walk(v.Left)
			walk(v.Right)
		}
	}
	for _, vw := range views {
		walk(vw)
	}
	for _, hc := range hostCaps {
		add(hc)
	}
	return out
}

// =============================================================================
// C99 & c-emu Runtime-`[N]` Multi-Buffer Codegen (`TargetC` and `TargetCEmu`)
// =============================================================================

func compileLayPlanC(plan *LayKernelPlan, target Target, fnName string) (*CompiledLayKernel, error) {
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	reg := newLayCTypeReg(target)

	// Pre-register all ABI input/output, physical buffer, and host variable types so `typedef struct` declarations
	// appear in topological order at the top of the file.
	for _, in := range plan.Inputs {
		if in.IsBuf {
			reg.cType(in.ElemShape)
		} else {
			reg.cType(in.HostShape)
		}
	}
	for _, out := range plan.Outputs {
		if out.IsBuf {
			reg.cType(out.ElemShape)
		} else {
			reg.cType(out.HostShape)
		}
	}
	for _, bid := range plan.BufOrder {
		meta := plan.Bufs[bid]
		if sz, _ := LayElemLayout(meta.ElemShape, target); sz > 0 {
			reg.cType(meta.ElemShape)
		}
	}
	var hostVarKeys []string
	for hv := range plan.HostShapes {
		hostVarKeys = append(hostVarKeys, hv)
	}
	sort.Strings(hostVarKeys)
	for _, hv := range hostVarKeys {
		shC := DefaultConcreteShape(plan.HostShapes[hv])
		if sz, _ := LayElemLayout(shC, target); sz > 0 {
			reg.cType(shC)
		}
		if isCompositeHostFaultShape(shC) {
			reg.faultType(shC)
		}
	}

	var fileConstDecls []string
	seenConstDecl := map[string]bool{}
	usesDF64 := false
	usesDD64 := false
	usesLU := false
	stageCounter := 0
	var stageHelpers []string

	addConstDecls := func(comp *compiler) {
		if comp.usesDF64 || comp.hasHoistedDF64 {
			usesDF64 = true
		}
		if comp.usesDD64 {
			usesDD64 = true
		}
		for _, d := range comp.fileConstDecls {
			if !seenConstDecl[d] {
				seenConstDecl[d] = true
				fileConstDecls = append(fileConstDecls, d)
			}
		}
	}

	// Emit C body lines recursively for `stmts`:
	var bodyLines []string
	emitBody := func(indent int, format string, args ...any) {
		bodyLines = append(bodyLines, strings.Repeat("    ", indent)+fmt.Sprintf(format, args...))
	}

	// Track fixed (input/output) vs dynamically allocated intermediate buffers for cleanup on exit:
	var heapBufIDs []string
	fixedBuf := map[string]bool{}
	declaredHeapBuf := map[string]bool{}
	for _, in := range plan.Inputs {
		if in.IsBuf {
			fixedBuf[in.Name] = true
		}
	}
	// Map output physical `BufID`s directly to ABI output pointers (`out_0`, `out_1`, ...):
	outPtrByBufID := map[string]string{}
	outPtrByHostVar := map[string][]string{}
	outIdx := 0
	var mapResultOutputs func(v LayVal)
	mapResultOutputs = func(v LayVal) {
		switch v.Kind {
		case LayValHost:
			if sz, _ := LayElemLayout(v.HostShape, target); sz > 0 {
				outPtrByHostVar[v.HostVar] = append(outPtrByHostVar[v.HostVar], plan.Outputs[outIdx].Name)
				outIdx++
			}
		case LayValBuf:
			if sz, _ := LayElemLayout(v.View.ElemShape, target); sz > 0 {
				outPtrByBufID[v.View.BufID] = plan.Outputs[outIdx].Name
				fixedBuf[v.View.BufID] = true
				outIdx++
			}
		case LayValPair:
			mapResultOutputs(*v.Left)
			mapResultOutputs(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				mapResultOutputs(f)
			}
		}
	}
	mapResultOutputs(plan.Result)

	hostExprC := func(hv string) string { return hv }

	ensureBufAllocatedC := func(indent int, bufID string, elemShape Shape, dim LayDim) {
		if fixedBuf[bufID] {
			return
		}
		sz, _ := LayElemLayout(elemShape, target)
		if sz == 0 {
			return
		}
		if !declaredHeapBuf[bufID] {
			declaredHeapBuf[bufID] = true
			heapBufIDs = append(heapBufIDs, bufID)
		}
		cTy := reg.cType(elemShape)
		nExpr := layDimCExpr(dim, hostExprC)
		emitBody(indent, "if (%s == NULL) {", bufID)
		emitBody(indent+1, "size_t _cnt = (%s) > 0 ? (size_t)(%s) : 1u;", nExpr, nExpr)
		emitBody(indent+1, "%s = (%s*)calloc(_cnt, sizeof(%s));", bufID, cTy, cTy)
		emitBody(indent+1, "if (!%s) { lam_trap(\"out of memory allocating .lay buffer\"); }", bufID)
		emitBody(indent, "}")
	}

	var emitStmtsC func(stmts []LayStmt, indent int) error
	emitStmtsC = func(stmts []LayStmt, indent int) error {
		for _, st := range stmts {
			switch st.Kind {
			case LayStmtHost:
				peNames, peShapes := buildPlyParamList(st.HostInVars, st.HostInShapes, nil, nil, st.HostBufCaps)
				// Note: for `LayStmtHost`, `st.HostInVars` are direct AST identifiers (`h_1`, `in_phi`, etc.), not `_hcap_*`:
				peNames = append([]string(nil), st.HostInVars...)
				peShapes = make([]Shape, len(st.HostInShapes))
				for i, s := range st.HostInShapes {
					peShapes[i] = DefaultConcreteShape(s)
				}
				for _, bc := range st.HostBufCaps {
					peNames = append(peNames, bc.VarName)
					if bc.Dim.Concrete > 0 {
						peShapes = append(peShapes, ArrayShape(bc.Dim.Concrete, bc.ElemShape))
					} else {
						peShapes = append(peShapes, SymbolicArrayShape(bc.Dim.Display(), bc.ElemShape))
					}
				}
				outConcrete := DefaultConcreteShape(st.OutHostShape)
				peRes, err := PartialEvalBody(plan.Corpus, ast.Body{Result: st.HostExpr}, false, Shape{}, peNames, peShapes, PEOptions{
					HoistInlineConstArrays:   true,
					ReturnShape:              &outConcrete,
					ForbidRuntimeBufferLoops: true,
				})
				if err != nil {
					return err
				}
				stageCounter++
				comp := newCompiler(peRes.Corpus, target)
				comp.fnName = fmt.Sprintf("%s_host_%d", fnName, stageCounter)
				comp.knownConsts = peRes.KnownConsts

				env := &symEnv{vars: make(map[string]SymVal, len(st.HostInVars)+len(st.HostBufCaps))}
				for i, hv := range st.HostInVars {
					env.vars[hv] = readHostVarSym(comp, hv, hv+"_flt", hv+"_eflt", peShapes[i])
				}
				for _, bc := range st.HostBufCaps {
					bLen := layDimCExpr(bc.Dim, hostExprC)
					elSh := bc.ElemShape
					bID := bc.BufID
					env.vars[bc.VarName] = SymVal{
						Kind:  KindArray,
						Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
						Arr: &SymArray{
							Len:       bc.Dim.Concrete,
							LenExpr:   bLen,
							ElemShape: elSh,
							ElemAt: func(cc *compiler, idx string) (SymVal, error) {
								return readGuardedLayBufElemSym(cc, reg, fmt.Sprintf("%s[%s]", bID, idx), bLen, elSh), nil
							},
						},
					}
				}
				resSym, err := comp.evalBody(peRes.Body, env)
				if err != nil {
					return err
				}
				if err := writeHostVarSym(comp, st.OutHostVar, st.OutHostVar+"_flt", st.OutHostVar+"_eflt", resSym, outConcrete); err != nil {
					return err
				}
				addConstDecls(comp)

				emitBody(indent, "{")
				for _, cl := range comp.constLines {
					emitBody(indent+1, "%s", strings.TrimSpace(cl))
				}
				for _, ln := range comp.lines {
					emitBody(indent+1, "%s", strings.TrimLeft(ln, " "))
				}
				for i := len(comp.heapScopes[0]) - 1; i >= 0; i-- {
					emitBody(indent+1, "free(%s);", comp.heapScopes[0][i])
				}
				emitBody(indent, "}")

			case LayStmtMatView:
				ensureBufAllocatedC(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				nExpr := layDimCExpr(st.OutDim, hostExprC)
				if allowZero {
					emitBody(indent, "if ((%s) < 0) { *fault_bits |= LAM_FAULT_OOB; } else if ((%s) == 0) {", nExpr, nExpr)
					for _, zl := range emitZeroLenShift3DFaultLinesC([]*LayBufView{st.SrcView}, "*fault_bits") {
						emitBody(indent+1, "%s", zl)
					}
					emitBody(indent, "} else {")
				} else {
					emitBody(indent, "if ((%s) <= 0) { *fault_bits |= LAM_FAULT_OOB; } else {", nExpr)
				}
				stageCounter++
				comp := newCompiler(plan.Corpus, target)
				comp.fnName = fmt.Sprintf("%s_mv_%d", fnName, stageCounter)
				comp.pushHeapScope()
				elSym, err := readLayViewElemSym(comp, reg, st.SrcView, "_gid", nExpr, hostExprC)
				if err != nil {
					return err
				}
				var faults []string
				faults = append(faults, comp.viewFaults...)
				outSz, _ := LayElemLayout(st.OutElemShape, target)
				if outSz > 0 {
					if err := writeSymToTypedLVal(comp, fmt.Sprintf("%s[_gid]", st.OutBufID), elSym, st.OutElemShape, &faults); err != nil {
						return err
					}
				} else if elSym.FaultExpr != "" {
					faults = append(faults, elSym.FaultExpr)
				}
				comp.emitThreadFaultCommit(faults)
				comp.popAndEmitHeapScope()
				addConstDecls(comp)
				emitBody(indent+1, "for (int _gid = 0; _gid < (%s); _gid++) {", nExpr)
				for _, cl := range comp.constLines {
					emitBody(indent+2, "%s", strings.TrimSpace(cl))
				}
				for _, ln := range comp.lines {
					emitBody(indent+2, "%s", strings.TrimLeft(ln, " "))
				}
				emitBody(indent+1, "}")
				emitBody(indent, "}")

			case LayStmtUnzip:
				k := len(st.UnzipBufIDs)
				for j := 0; j < k; j++ {
					ensureBufAllocatedC(indent, st.UnzipBufIDs[j], st.UnzipElemShapes[j], st.OutDim)
				}
				nExpr := layDimCExpr(st.OutDim, hostExprC)
				if allowZero {
					emitBody(indent, "if ((%s) < 0) { *fault_bits |= LAM_FAULT_OOB; } else if ((%s) == 0) {", nExpr, nExpr)
					for _, zl := range emitZeroLenShift3DFaultLinesC([]*LayBufView{st.SrcView}, "*fault_bits") {
						emitBody(indent+1, "%s", zl)
					}
					emitBody(indent, "} else {")
				} else {
					emitBody(indent, "if ((%s) <= 0) { *fault_bits |= LAM_FAULT_OOB; } else {", nExpr)
				}
				stageCounter++
				comp := newCompiler(plan.Corpus, target)
				comp.fnName = fmt.Sprintf("%s_unz_%d", fnName, stageCounter)
				comp.pushHeapScope()
				elSym, err := readLayViewElemSym(comp, reg, st.SrcView, "_gid", nExpr, hostExprC)
				if err != nil {
					return err
				}
				parts := unpackSymTupleSlots(elSym, k)
				var faults []string
				if elSym.FaultExpr != "" {
					faults = append(faults, elSym.FaultExpr)
				}
				for j := 0; j < k; j++ {
					outSz, _ := LayElemLayout(st.UnzipElemShapes[j], target)
					if outSz > 0 {
						if err := writeSymToTypedLVal(comp, fmt.Sprintf("%s[_gid]", st.UnzipBufIDs[j]), parts[j], st.UnzipElemShapes[j], &faults); err != nil {
							return err
						}
					} else if parts[j].FaultExpr != "" {
						faults = append(faults, parts[j].FaultExpr)
					}
				}
				comp.emitThreadFaultCommit(faults)
				comp.popAndEmitHeapScope()
				addConstDecls(comp)
				for _, cl := range comp.constLines {
					emitBody(indent+1, "%s", strings.TrimSpace(cl))
				}
				emitBody(indent+1, "for (int _gid = 0; _gid < (%s); _gid++) {", nExpr)
				for _, ln := range comp.lines {
					emitBody(indent+2, "%s", strings.TrimLeft(ln, " "))
				}
				emitBody(indent+1, "}")
				emitBody(indent, "}")

			case LayStmtCollect:
				ensureBufAllocatedC(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				nExpr := layDimCExpr(st.OutDim, hostExprC)
				parShapes := make([]Shape, len(st.Views))
				for i, vw := range st.Views {
					parShapes[i] = DefaultConcreteShape(vw.ElemShape)
				}
				peNames, peShapes := buildPlyParamList(st.BlockPars, parShapes, st.HostCaps, st.HostCapShapes, st.BufCaps)
				retSh := st.OutElemShape
				peRes, err := PartialEvalBody(plan.Corpus, st.PlyBody, false, Shape{}, peNames, peShapes, PEOptions{
					HoistInlineConstArrays:   true,
					ReturnShape:              &retSh,
					ForbidRuntimeBufferLoops: true,
				})
				if err != nil {
					return err
				}
				stageCounter++
				comp := newCompiler(peRes.Corpus, target)
				comp.fnName = fmt.Sprintf("%s_col_%d", fnName, stageCounter)
				comp.knownConsts = peRes.KnownConsts
				comp.pushHeapScope()

				env := &symEnv{vars: make(map[string]SymVal)}
				for i, bp := range st.BlockPars {
					vs, err := readLayViewElemSym(comp, reg, st.Views[i], "_gid", nExpr, hostExprC)
					if err != nil {
						return err
					}
					env.vars[bp] = vs
				}
				for i, hc := range st.HostCaps {
					env.vars[layHostCapParam(hc)] = readHostVarSym(comp, hc, hc+"_flt", hc+"_eflt", st.HostCapShapes[i])
				}
				for _, bc := range st.BufCaps {
					bLen := layDimCExpr(bc.Dim, hostExprC)
					elSh := bc.ElemShape
					bID := bc.BufID
					env.vars[bc.VarName] = SymVal{
						Kind:  KindArray,
						Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
						Arr: &SymArray{
							Len:       bc.Dim.Concrete,
							LenExpr:   bLen,
							ElemShape: elSh,
							ElemAt: func(cc *compiler, idx string) (SymVal, error) {
								return readGuardedLayBufElemSym(cc, reg, fmt.Sprintf("%s[%s]", bID, idx), bLen, elSh), nil
							},
						},
					}
				}
				resSym, err := comp.evalBody(peRes.Body, env)
				if err != nil {
					return err
				}
				var faults []string
				faults = append(faults, comp.viewFaults...)
				outSz, _ := LayElemLayout(st.OutElemShape, target)
				if outSz > 0 {
					if err := writeSymToTypedLVal(comp, fmt.Sprintf("%s[_gid]", st.OutBufID), resSym, st.OutElemShape, &faults); err != nil {
						return err
					}
				} else if resSym.FaultExpr != "" {
					faults = append(faults, resSym.FaultExpr)
				}
				comp.emitThreadFaultCommit(faults)
				comp.popAndEmitHeapScope()
				addConstDecls(comp)

				if allowZero {
					emitBody(indent, "if ((%s) < 0) { *fault_bits |= LAM_FAULT_OOB; } else if ((%s) == 0) {", nExpr, nExpr)
					for _, zl := range emitZeroLenShift3DFaultLinesC(st.Views, "*fault_bits") {
						emitBody(indent+1, "%s", zl)
					}
					emitBody(indent, "} else {")
				} else {
					emitBody(indent, "if ((%s) <= 0) { *fault_bits |= LAM_FAULT_OOB; } else {", nExpr)
				}
				for _, cl := range comp.constLines {
					emitBody(indent+1, "%s", strings.TrimSpace(cl))
				}
				emitBody(indent+1, "for (int _gid = 0; _gid < (%s); _gid++) {", nExpr)
				for _, ln := range comp.lines {
					emitBody(indent+2, "%s", strings.TrimLeft(ln, " "))
				}
				emitBody(indent+1, "}")
				emitBody(indent, "}")

			case LayStmtInject:
				stageCounter++
				helperCode, callLine, df64Used, cDecls, err := emitLayInjectHelperC(plan, st, target, reg, fmt.Sprintf("%s_inj_%d", fnName, stageCounter), hostExprC)
				if err != nil {
					return err
				}
				if df64Used {
					usesDF64 = true
				}
				for _, d := range cDecls {
					if !seenConstDecl[d] {
						seenConstDecl[d] = true
						fileConstDecls = append(fileConstDecls, d)
					}
				}
				stageHelpers = append(stageHelpers, helperCode)
				emitBody(indent, "%s", callLine)
				if isCompositeHostFaultShape(st.AccShape) {
					emitBody(indent, "memset(&%s_eflt, 0, sizeof(%s_eflt)); %s_eflt.top = %s_flt;", st.OutHostVar, st.OutHostVar, st.OutHostVar, st.OutHostVar)
				}

			case LayStmtReduce2D:
				ensureBufAllocatedC(indent, st.OutBufID, st.AccShape, st.OuterView.Dim)
				stageCounter++
				helperCode, callLine, df64Used, cDecls, err := emitLayReduce2DHelperC(plan, st, target, reg, fmt.Sprintf("%s_r2d_%d", fnName, stageCounter), hostExprC)
				if err != nil {
					return err
				}
				if df64Used {
					usesDF64 = true
				}
				for _, d := range cDecls {
					if !seenConstDecl[d] {
						seenConstDecl[d] = true
						fileConstDecls = append(fileConstDecls, d)
					}
				}
				stageHelpers = append(stageHelpers, helperCode)
				emitBody(indent, "%s", callLine)

			case LayStmtIf:
				emitBody(indent, "*fault_bits |= %s_flt;", st.CondHostVar)
				emitBody(indent, "if (%s != 0) {", st.CondHostVar)
				if err := emitStmtsC(st.ThenStmts, indent+1); err != nil {
					return err
				}
				for _, bs := range st.BranchSlots {
					if bs.IsBuf {
						if sz, _ := LayElemLayout(bs.ElemShape, target); sz > 0 {
							ensureBufAllocatedC(indent+1, bs.OutID, bs.ElemShape, bs.Dim)
							nExpr := layDimCExpr(bs.Dim, hostExprC)
							emitBody(indent+1, "if (%s != %s && (%s) > 0) memcpy(%s, %s, (size_t)(%s) * sizeof(%s));",
								bs.OutID, bs.ThenID, nExpr, bs.OutID, bs.ThenID, nExpr, reg.cType(bs.ElemShape))
						}
					} else {
						if sz, _ := LayElemLayout(bs.HostShape, target); sz > 0 {
							emitBody(indent+1, "%s = %s;", bs.OutID, bs.ThenID)
						}
						emitBody(indent+1, "%s_flt = %s_flt | %s_flt;", bs.OutID, bs.ThenID, st.CondHostVar)
						if isCompositeHostFaultShape(bs.HostShape) {
							emitBody(indent+1, "%s_eflt = %s_eflt; %s_eflt.top |= %s_flt;", bs.OutID, bs.ThenID, bs.OutID, st.CondHostVar)
						}
					}
				}
				emitBody(indent, "} else {")
				if err := emitStmtsC(st.ElseStmts, indent+1); err != nil {
					return err
				}
				for _, bs := range st.BranchSlots {
					if bs.IsBuf {
						if sz, _ := LayElemLayout(bs.ElemShape, target); sz > 0 {
							ensureBufAllocatedC(indent+1, bs.OutID, bs.ElemShape, bs.Dim)
							nExpr := layDimCExpr(bs.Dim, hostExprC)
							emitBody(indent+1, "if (%s != %s && (%s) > 0) memcpy(%s, %s, (size_t)(%s) * sizeof(%s));",
								bs.OutID, bs.ElseID, nExpr, bs.OutID, bs.ElseID, nExpr, reg.cType(bs.ElemShape))
						}
					} else {
						if sz, _ := LayElemLayout(bs.HostShape, target); sz > 0 {
							emitBody(indent+1, "%s = %s;", bs.OutID, bs.ElseID)
						}
						emitBody(indent+1, "%s_flt = %s_flt | %s_flt;", bs.OutID, bs.ElseID, st.CondHostVar)
						if isCompositeHostFaultShape(bs.HostShape) {
							emitBody(indent+1, "%s_eflt = %s_eflt; %s_eflt.top |= %s_flt;", bs.OutID, bs.ElseID, bs.OutID, st.CondHostVar)
						}
					}
				}
				emitBody(indent, "}")

			case LayStmtLuSolve:
				usesLU = true
				ensureBufAllocatedC(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				nExpr := layDimCExpr(st.LuDim, hostExprC)
				emitBody(indent, "lam_lu_solve_f64(%s, %s, %s, (%s), fault_bits);", st.LuMatBufID, st.LuRhsBufID, st.OutBufID, nExpr)

			case LayStmtLuFactor:
				usesLU = true
				ensureBufAllocatedC(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				ensureBufAllocatedC(indent, st.LuOutPivBufID, ScalarShape(KindInt), st.LuDim)
				nExpr := layDimCExpr(st.LuDim, hostExprC)
				emitBody(indent, "lam_lu_factor_f64(%s, %s, %s, (%s), fault_bits);", st.LuMatBufID, st.OutBufID, st.LuOutPivBufID, nExpr)

			case LayStmtLuSolveFactored:
				usesLU = true
				ensureBufAllocatedC(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				nExpr := layDimCExpr(st.LuDim, hostExprC)
				trInt := 0
				if st.LuTranspose {
					trInt = 1
				}
				emitBody(indent, "lam_lu_solve_factored_f64(%s, %s, %s, %s, (%s), %d, fault_bits);",
					st.LuMatBufID, st.LuPivBufID, st.LuRhsBufID, st.OutBufID, nExpr, trInt)

			case LayStmtKrylov:
				usesLU = true // ensures lam_read_f64_raw / lam_write_f64_raw are emitted
				ensureBufAllocatedC(indent, st.KrylovOpInBufID, st.KrylovElemShape, st.KrylovDim)
				ensureBufAllocatedC(indent, st.KrylovPreInBufID, st.KrylovElemShape, st.KrylovDim)
				ensureBufAllocatedC(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				stageCounter++
				err := emitLayKrylovStateMachine(
					st, stageCounter, target, hostExprC, emitBody, indent,
					func(subIndent int) error { return emitStmtsC(st.KrylovOpStmts, subIndent) },
					func(subIndent int) error { return emitStmtsC(st.KrylovPreStmts, subIndent) },
				)
				if err != nil {
					return err
				}

			case LayStmtConverge:
				usesLU = true // ensures lam_read_f64_raw is emitted
				for _, sl := range st.ConvSlots {
					if sl.IsBuf {
						ensureBufAllocatedC(indent, sl.InID, sl.ElemShape, sl.Dim)
						ensureBufAllocatedC(indent, sl.OutID, sl.ElemShape, sl.Dim)
					}
				}
				stageCounter++
				err := emitLayConvergeLoop(
					st, stageCounter, target, reg, hostExprC, emitBody, indent,
					func(subIndent int) error { return emitStmtsC(st.ConvStepStmts, subIndent) },
				)
				if err != nil {
					return err
				}
			}
		}
		return nil
	}

	// Pre-map output buffers that are only produced inside `LayStmtIf` branches too!
	if err := emitStmtsC(plan.Stmts, 1); err != nil {
		return nil, err
	}

	// Write final scalar host outputs & commit their fault masks:
	var outHostKeys []string
	for hv := range outPtrByHostVar {
		outHostKeys = append(outHostKeys, hv)
	}
	sort.Strings(outHostKeys)
	for _, hv := range outHostKeys {
		for _, outPtr := range outPtrByHostVar[hv] {
			emitBody(1, "*%s = %s;", outPtr, hv)
		}
		emitBody(1, "*fault_bits |= %s_flt;", hv)
	}
	// Also commit fault mask if result is a ZeroCot host value (`outSz == 0` so not in `outPtrByHostVar`!):
	var commitZeroSizeResultFaults func(v LayVal)
	commitZeroSizeResultFaults = func(v LayVal) {
		switch v.Kind {
		case LayValHost:
			if sz, _ := LayElemLayout(v.HostShape, target); sz == 0 {
				emitBody(1, "*fault_bits |= %s_flt;", v.HostVar)
			}
		case LayValPair:
			commitZeroSizeResultFaults(*v.Left)
			commitZeroSizeResultFaults(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				commitZeroSizeResultFaults(f)
			}
		}
	}
	commitZeroSizeResultFaults(plan.Result)

	// Build C99 function signature:
	var sigParams []string
	for _, dp := range plan.DimParams {
		sigParams = append(sigParams, fmt.Sprintf("int32_t dim_%s", sanitizeABIIdent(dp)))
	}
	for _, in := range plan.Inputs {
		if in.IsBuf {
			sigParams = append(sigParams, fmt.Sprintf("const %s* restrict %s", reg.cType(in.ElemShape), in.Name))
		} else {
			sigParams = append(sigParams, fmt.Sprintf("%s %s", reg.cType(in.HostShape), in.Name))
		}
	}
	for _, out := range plan.Outputs {
		if out.IsBuf {
			sigParams = append(sigParams, fmt.Sprintf("%s* restrict %s", reg.cType(out.ElemShape), out.Name))
		} else {
			sigParams = append(sigParams, fmt.Sprintf("%s* restrict %s", reg.cType(out.HostShape), out.Name))
		}
	}
	sigParams = append(sigParams, "uint32_t* restrict fault_bits")

	proto := fmt.Sprintf("void %s(%s)", fnName, strings.Join(sigParams, ", "))

	provHdr := FormatProvenanceHeader(plan.Corpus)

	var hdr strings.Builder
	hdr.WriteString(provHdr)
	hdr.WriteString("#include <stdint.h>\n#include <stdbool.h>\n\n")
	for _, td := range reg.decls {
		hdr.WriteString(td + "\n\n")
	}
	hdr.WriteString(proto + ";\n")

	var src strings.Builder
	src.WriteString(provHdr)
	src.WriteString("#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n")
	for _, sh := range stageHelpers {
		if strings.Contains(sh, "lam_sin64_safe") || strings.Contains(sh, "lam_cos64_safe") || strings.Contains(sh, "lam_exp64") || strings.Contains(sh, "lam_trig64_fault") {
			usesDD64 = true
		}
	}
	if target == TargetCEmu {
		src.WriteString(cEmuRuntimeHelpers)
		if usesDF64 {
			src.WriteString(cEmuDF64Runtime)
		}
	} else {
		src.WriteString(cOracleRuntimeHelpers)
		if usesDD64 {
			src.WriteString(cOracleDD64Wrappers)
		}
	}
	src.WriteString("\n")
	for _, td := range reg.decls {
		src.WriteString(td + "\n\n")
	}
	for _, fd := range reg.faultDecls {
		src.WriteString(fd + "\n\n")
	}
	for _, cd := range fileConstDecls {
		src.WriteString(cd + "\n")
	}
	if usesLU {
		src.WriteString("\n" + cLayLUHelpers + "\n")
	}
	for _, sh := range stageHelpers {
		src.WriteString("\n" + sh + "\n")
	}

	src.WriteString("\n" + proto + " {\n")
	// Validate all runtime symbolic dimension parameters (`>= 0` in DialectScala, `> 0` in DialectSmalltalk)
	// and all product buffer dimensions fit in int32_t:
	for _, dp := range plan.DimParams {
		cName := "dim_" + sanitizeABIIdent(dp)
		if allowZero {
			fmt.Fprintf(&src, "    if (%s < 0) { *fault_bits |= LAM_FAULT_OOB; return; }\n", cName)
		} else {
			fmt.Fprintf(&src, "    if (%s <= 0) { *fault_bits |= LAM_FAULT_OOB; return; }\n", cName)
		}
	}
	for _, bid := range plan.BufOrder {
		meta := plan.Bufs[bid]
		if len(meta.Dim.Atoms) > 1 {
			fmt.Fprintf(&src, "    {\n        int64_t _p = 1;\n")
			for _, a := range meta.Dim.Atoms {
				aExpr := a
				if _, err := strconv.Atoi(a); err != nil {
					aExpr = "dim_" + sanitizeABIIdent(a)
				}
				if allowZero {
					fmt.Fprintf(&src, "        _p *= (int64_t)(%s);\n        if (_p < 0 || _p > 2147483647LL) { *fault_bits |= LAM_FAULT_OOB; return; }\n", aExpr)
				} else {
					fmt.Fprintf(&src, "        _p *= (int64_t)(%s);\n        if (_p <= 0 || _p > 2147483647LL) { *fault_bits |= LAM_FAULT_OOB; return; }\n", aExpr)
				}
			}
			fmt.Fprintf(&src, "    }\n")
		}
	}

	// Declare host variables & fault shadow variables in deterministic order:
	for _, hv := range hostVarKeys {
		shC := DefaultConcreteShape(plan.HostShapes[hv])
		isABIIn := false
		for _, in := range plan.Inputs {
			if !in.IsBuf && in.Name == hv {
				isABIIn = true
				break
			}
		}
		if !isABIIn {
			if sz, _ := LayElemLayout(shC, target); sz > 0 {
				fmt.Fprintf(&src, "    %s %s;\n    memset(&%s, 0, sizeof(%s));\n", reg.cType(shC), hv, hv, hv)
			}
		}
		fmt.Fprintf(&src, "    uint32_t %s_flt = 0u;\n", hv)
		if isCompositeHostFaultShape(shC) {
			fmt.Fprintf(&src, "    %s %s_eflt;\n    memset(&%s_eflt, 0, sizeof(%s_eflt));\n", reg.faultType(shC), hv, hv, hv)
		}
	}
	for _, dp := range plan.DimParams {
		if hv, ok := plan.DimHostVars[dp]; ok {
			fmt.Fprintf(&src, "    %s = dim_%s;\n", hv, sanitizeABIIdent(dp))
		}
	}

	// Alias output buffer IDs directly to ABI output pointers:
	var outBufKeys []string
	for bid := range outPtrByBufID {
		outBufKeys = append(outBufKeys, bid)
	}
	sort.Strings(outBufKeys)
	for _, bid := range outBufKeys {
		meta := plan.Bufs[bid]
		fmt.Fprintf(&src, "    %s* %s = %s;\n", reg.cType(meta.ElemShape), bid, outPtrByBufID[bid])
	}

	// Declare heap intermediate buffer pointers initialized to NULL:
	for _, bid := range heapBufIDs {
		meta := plan.Bufs[bid]
		fmt.Fprintf(&src, "    %s* %s = NULL;\n", reg.cType(meta.ElemShape), bid)
	}

	for _, ln := range bodyLines {
		src.WriteString(ln + "\n")
	}

	for i := len(heapBufIDs) - 1; i >= 0; i-- {
		fmt.Fprintf(&src, "    free(%s);\n", heapBufIDs[i])
	}
	src.WriteString("}\n")

	return &CompiledLayKernel{
		Target:    target,
		FnName:    fnName,
		Header:    hdr.String(),
		Source:    src.String(),
		DimParams: plan.DimParams,
		Inputs:    plan.Inputs,
		Outputs:   plan.Outputs,
		UsesDF64:  usesDF64,
	}, nil
}

// cLayLUHelpers implements deterministic partial-pivoted Doolittle LU factorization (`P * A = L * U`)
// and O(N^2) primal/transpose solves in 64-bit IEEE double (shared across TargetC, TargetCEmu, and TargetMetal host).
const cLayLUHelpers = `static inline double lam_read_f64_raw(const void* p, size_t idx) {
    double v;
    memcpy(&v, (const unsigned char*)p + idx * sizeof(double), sizeof(double));
    return v;
}
static inline void lam_write_f64_raw(void* p, size_t idx, double v) {
    memcpy((unsigned char*)p + idx * sizeof(double), &v, sizeof(double));
}
static void lam_lu_factor_f64(const void* a_raw, void* lu_raw, int32_t* perm, int32_t n, uint32_t* fault_bits) {
    if (n < 0) { *fault_bits |= LAM_FAULT_OOB; return; }
    for (int32_t i = 0; i < n; i++) perm[i] = i;
    if (n == 0) return;
    size_t nn = (size_t)n * (size_t)n;
    double* lu = (double*)malloc(nn * sizeof(double));
    if (!lu) { lam_trap("out of memory in lam_lu_factor_f64"); }
    double normA = 0.0;
    for (size_t idx = 0; idx < nn; idx++) {
        double v = lam_read_f64_raw(a_raw, idx);
        if (!isfinite(v)) {
            *fault_bits |= LAM_FAULT_NONFINITE;
            for (size_t z = 0; z < nn; z++) lam_write_f64_raw(lu_raw, z, 0.0);
            free(lu);
            return;
        }
        double av = fabs(v);
        if (av > normA) normA = av;
        lu[idx] = v;
    }
    if (normA == 0.0) {
        *fault_bits |= LAM_FAULT_NOCONVERGE;
        for (size_t z = 0; z < nn; z++) lam_write_f64_raw(lu_raw, z, 0.0);
        free(lu);
        return;
    }
    double pivTol = 1e-14 * normA;
    for (int32_t k = 0; k < n; k++) {
        int32_t p = k;
        double maxAbs = fabs(lu[(size_t)k * (size_t)n + (size_t)k]);
        for (int32_t i = k + 1; i < n; i++) {
            double v = fabs(lu[(size_t)i * (size_t)n + (size_t)k]);
            if (v > maxAbs) { maxAbs = v; p = i; }
        }
        if (!isfinite(maxAbs) || maxAbs <= pivTol) {
            *fault_bits |= LAM_FAULT_NOCONVERGE;
            for (size_t z = 0; z < nn; z++) lam_write_f64_raw(lu_raw, z, 0.0);
            free(lu);
            return;
        }
        if (p != k) {
            int32_t tp = perm[k]; perm[k] = perm[p]; perm[p] = tp;
            size_t rk = (size_t)k * (size_t)n;
            size_t rp = (size_t)p * (size_t)n;
            for (int32_t j = 0; j < n; j++) {
                double t = lu[rk + (size_t)j];
                lu[rk + (size_t)j] = lu[rp + (size_t)j];
                lu[rp + (size_t)j] = t;
            }
        }
        double piv = lu[(size_t)k * (size_t)n + (size_t)k];
        size_t rk = (size_t)k * (size_t)n;
        for (int32_t i = k + 1; i < n; i++) {
            size_t ri = (size_t)i * (size_t)n;
            double lik = lu[ri + (size_t)k] / piv;
            lu[ri + (size_t)k] = lik;
            for (int32_t j = k + 1; j < n; j++) {
                lu[ri + (size_t)j] -= lik * lu[rk + (size_t)j];
            }
        }
    }
    for (size_t idx = 0; idx < nn; idx++) {
        if (!isfinite(lu[idx])) {
            *fault_bits |= LAM_FAULT_NONFINITE;
            for (size_t z = 0; z < nn; z++) lam_write_f64_raw(lu_raw, z, 0.0);
            free(lu);
            return;
        }
        lam_write_f64_raw(lu_raw, idx, lu[idx]);
    }
    free(lu);
}
static void lam_lu_solve_factored_f64(const void* lu_raw, const int32_t* perm, const void* b_raw, void* x_raw, int32_t n, int transpose, uint32_t* fault_bits) {
    if (n < 0) { *fault_bits |= LAM_FAULT_OOB; return; }
    if (n == 0) return;
    size_t nn = (size_t)n * (size_t)n;
    double* lu = (double*)malloc(nn * sizeof(double));
    double* b  = (double*)malloc((size_t)n * sizeof(double));
    double* y  = (double*)malloc((size_t)n * sizeof(double));
    double* x  = (double*)malloc((size_t)n * sizeof(double));
    if (!lu || !b || !y || !x) { lam_trap("out of memory in lam_lu_solve_factored_f64"); }
    for (int32_t i = 0; i < n; i++) {
        if (perm[i] < 0 || perm[i] >= n) {
            *fault_bits |= LAM_FAULT_OOB;
            for (int32_t z = 0; z < n; z++) lam_write_f64_raw(x_raw, (size_t)z, 0.0);
            free(lu); free(b); free(y); free(x);
            return;
        }
        b[i] = lam_read_f64_raw(b_raw, (size_t)i);
        if (!isfinite(b[i])) {
            *fault_bits |= LAM_FAULT_NONFINITE;
            for (int32_t z = 0; z < n; z++) lam_write_f64_raw(x_raw, (size_t)z, 0.0);
            free(lu); free(b); free(y); free(x);
            return;
        }
    }
    for (size_t idx = 0; idx < nn; idx++) {
        lu[idx] = lam_read_f64_raw(lu_raw, idx);
        if (!isfinite(lu[idx])) {
            *fault_bits |= LAM_FAULT_NONFINITE;
            for (int32_t z = 0; z < n; z++) lam_write_f64_raw(x_raw, (size_t)z, 0.0);
            free(lu); free(b); free(y); free(x);
            return;
        }
    }
    if (!transpose) {
        for (int32_t i = 0; i < n; i++) {
            double s = b[perm[i]];
            size_t ri = (size_t)i * (size_t)n;
            for (int32_t j = 0; j < i; j++) s -= lu[ri + (size_t)j] * y[j];
            y[i] = s;
        }
        for (int32_t i = n - 1; i >= 0; i--) {
            double s = y[i];
            size_t ri = (size_t)i * (size_t)n;
            for (int32_t j = i + 1; j < n; j++) s -= lu[ri + (size_t)j] * x[j];
            double d = lu[ri + (size_t)i];
            if (d == 0.0 || !isfinite(d)) {
                *fault_bits |= LAM_FAULT_NOCONVERGE;
                for (int32_t z = 0; z < n; z++) lam_write_f64_raw(x_raw, (size_t)z, 0.0);
                free(lu); free(b); free(y); free(x);
                return;
            }
            x[i] = s / d;
        }
    } else {
        for (int32_t i = 0; i < n; i++) {
            double s = b[i];
            for (int32_t j = 0; j < i; j++) s -= lu[(size_t)j * (size_t)n + (size_t)i] * y[j];
            double d = lu[(size_t)i * (size_t)n + (size_t)i];
            if (d == 0.0 || !isfinite(d)) {
                *fault_bits |= LAM_FAULT_NOCONVERGE;
                for (int32_t z = 0; z < n; z++) lam_write_f64_raw(x_raw, (size_t)z, 0.0);
                free(lu); free(b); free(y); free(x);
                return;
            }
            y[i] = s / d;
        }
        double* z = (double*)malloc((size_t)n * sizeof(double));
        if (!z) { lam_trap("out of memory in lam_lu_solve_factored_f64"); }
        for (int32_t i = n - 1; i >= 0; i--) {
            double s = y[i];
            for (int32_t j = i + 1; j < n; j++) s -= lu[(size_t)j * (size_t)n + (size_t)i] * z[j];
            z[i] = s;
        }
        for (int32_t i = 0; i < n; i++) x[perm[i]] = z[i];
        free(z);
    }
    for (int32_t i = 0; i < n; i++) {
        if (!isfinite(x[i])) {
            *fault_bits |= LAM_FAULT_NONFINITE;
            for (int32_t z = 0; z < n; z++) lam_write_f64_raw(x_raw, (size_t)z, 0.0);
            free(lu); free(b); free(y); free(x);
            return;
        }
        lam_write_f64_raw(x_raw, (size_t)i, x[i]);
    }
    free(lu); free(b); free(y); free(x);
}
static void lam_lu_solve_f64(const void* a_raw, const void* b_raw, void* x_raw, int32_t n, uint32_t* fault_bits) {
    if (n < 0) { *fault_bits |= LAM_FAULT_OOB; return; }
    if (n == 0) return;
    size_t nn = (size_t)n * (size_t)n;
    double* lu = (double*)malloc(nn * sizeof(double));
    int32_t* perm = (int32_t*)malloc((size_t)n * sizeof(int32_t));
    if (!lu || !perm) { lam_trap("out of memory in lam_lu_solve_f64"); }
    uint32_t local_flt = 0u;
    lam_lu_factor_f64(a_raw, lu, perm, n, &local_flt);
    if (local_flt != 0u) {
        *fault_bits |= local_flt;
        for (int32_t z = 0; z < n; z++) lam_write_f64_raw(x_raw, (size_t)z, 0.0);
        free(lu); free(perm);
        return;
    }
    lam_lu_solve_factored_f64(lu, perm, b_raw, x_raw, n, 0, fault_bits);
    free(lu); free(perm);
}
`

// emitLayKrylovStateMachine emits a zero-duplication deterministic PCG or right-preconditioned BiCGSTAB
// loop shared across TargetC, TargetCEmu, and TargetMetal Objective-C host drivers.
func emitLayKrylovStateMachine(
	st LayStmt,
	uid int,
	target Target,
	hostExpr func(string) string,
	emit func(indent int, format string, args ...any),
	indent int,
	emitOp func(subIndent int) error,
	emitPre func(subIndent int) error,
) error {
	isF32 := DefaultConcreteShape(st.KrylovElemShape).Kind == KindFloat
	readElem := func(bufID, idx string) string {
		switch target {
		case TargetC:
			return fmt.Sprintf("%s[%s]", bufID, idx)
		case TargetCEmu:
			if isF32 {
				return fmt.Sprintf("(double)(%s[%s])", bufID, idx)
			}
			return fmt.Sprintf("lam_read_f64_raw(%s, (size_t)(%s))", bufID, idx)
		default: // TargetMetal Objective-C host driver
			if isF32 {
				return fmt.Sprintf("(double)(((const float*)[%s contents])[%s])", bufID, idx)
			}
			return fmt.Sprintf("lam_read_f64_raw([%s contents], (size_t)(%s))", bufID, idx)
		}
	}
	writeElem := func(bufID, idx, val string) string {
		switch target {
		case TargetC:
			return fmt.Sprintf("%s[%s] = (%s);", bufID, idx, val)
		case TargetCEmu:
			if isF32 {
				return fmt.Sprintf("%s[%s] = (float)(%s);", bufID, idx, val)
			}
			return fmt.Sprintf("lam_write_f64_raw(%s, (size_t)(%s), (%s));", bufID, idx, val)
		default: // TargetMetal Objective-C host driver
			if isF32 {
				return fmt.Sprintf("((float*)[%s contents])[%s] = (float)(%s);", bufID, idx, val)
			}
			return fmt.Sprintf("lam_write_f64_raw([%s contents], (size_t)(%s), (%s));", bufID, idx, val)
		}
	}
	readTol := func(hv string) string {
		if target == TargetC {
			return hv
		}
		return fmt.Sprintf("lam_read_f64_raw(&%s, 0u)", hv)
	}
	faultPtr := "fault_bits"
	if target == TargetMetal {
		faultPtr = "((uint32_t*)[fault_buf contents])"
	}
	flushGPU := func(ind int) {
		if target == TargetMetal {
			emit(ind, "lam_flush_gpu(&cb, &enc);")
		}
	}

	p := fmt.Sprintf("_k%d_", uid)
	nExpr := layDimCExpr(st.KrylovDim, hostExpr)
	emit(indent, "{")
	in1 := indent + 1
	flushGPU(in1)
	emit(in1, "int32_t %sn = (%s);", p, nExpr)
	emit(in1, "double %stol = %s;", p, readTol(st.KrylovTolHostVar))
	emit(in1, "int32_t %smaxIt = %s;", p, st.KrylovMaxItersHostVar)
	emit(in1, "uint32_t %sinFlt = (%s_flt | %s_flt);", p, st.KrylovTolHostVar, st.KrylovMaxItersHostVar)
	emit(in1, "*(%s) |= %sinFlt;", faultPtr, p)
	emit(in1, "if (%sn < 0) { *(%s) |= LAM_FAULT_OOB; } else if (%sn > 0) {", p, faultPtr, p)
	in2 := indent + 2
	emit(in2, "double* %sb = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
	emit(in2, "double* %sx = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
	emit(in2, "double* %sr = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
	emit(in2, "double* %sp = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
	if !st.KrylovIsBiCGSTAB {
		emit(in2, "double* %sz = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
		emit(in2, "double* %sap = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
		emit(in2, "if (!%sb || !%sx || !%sr || !%sp || !%sz || !%sap) { lam_trap(\"out of memory in PCG\"); }", p, p, p, p, p, p)
	} else {
		emit(in2, "double* %srHat = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
		emit(in2, "double* %sv = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
		emit(in2, "double* %ss = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
		emit(in2, "double* %spHat = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
		emit(in2, "double* %ssHat = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
		emit(in2, "double* %st = (double*)calloc((size_t)%sn, sizeof(double));", p, p)
		emit(in2, "if (!%sb || !%sx || !%sr || !%sp || !%srHat || !%sv || !%ss || !%spHat || !%ssHat || !%st) { lam_trap(\"out of memory in BiCGSTAB\"); }",
			p, p, p, p, p, p, p, p, p, p)
	}

	emit(in2, "int %sbadIn = (%sinFlt != 0u) ? 1 : 0;", p, p)
	emit(in2, "double %snormB2 = 0.0;", p)
	emit(in2, "for (int32_t _i = 0; _i < %sn; _i++) {", p)
	emit(in2+1, "double _bv = %s; double _xv = %s;", readElem(st.KrylovRhsBufID, "_i"), readElem(st.KrylovX0BufID, "_i"))
	emit(in2+1, "if (!isfinite(_bv) || !isfinite(_xv)) { *(%s) |= LAM_FAULT_NONFINITE; %sbadIn = 1; }", faultPtr, p)
	emit(in2+1, "%sb[_i] = _bv; %sx[_i] = _xv; %snormB2 += _bv * _bv;", p, p, p)
	emit(in2, "}")
	emit(in2, "if (!%sbadIn && (!isfinite(%stol) || %stol < 0.0 || %smaxIt < 0)) { *(%s) |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; }", p, p, p, p, faultPtr, p)
	emit(in2, "if (!%sbadIn) {", p)
	in3 := indent + 3
	emit(in3, "double %snormB = sqrt(%snormB2);", p, p)
	emit(in3, "double %sdenom = (%snormB > 0.0) ? %snormB : 1.0;", p, p, p)
	emit(in3, "double %stolAbs = %stol * %sdenom;", p, p, p)
	emit(in3, "int %sstate = 0, %sneedOp = 1, %sneedPre = 0, %sconv = 0;", p, p, p, p)
	emit(in3, "int32_t %siter = 0;", p)
	if !st.KrylovIsBiCGSTAB {
		emit(in3, "double %srz = 0.0;", p)
	} else {
		emit(in3, "double %srho = 1.0, %srhoNew = 1.0, %salpha = 1.0, %somega = 1.0;", p, p, p, p)
	}
	emit(in3, "for (int32_t _i = 0; _i < %sn; _i++) { %s }", p, writeElem(st.KrylovOpInBufID, "_i", p+"x[_i]"))
	emit(in3, "uint32_t %ssavedFlt = *(%s); *(%s) = 0u;", p, faultPtr, faultPtr)
	emit(in3, "while (1) {")
	in4 := indent + 4
	emit(in4, "if (%sneedPre) {", p)
	if err := emitPre(in4 + 1); err != nil {
		return err
	}
	flushGPU(in4 + 1)
	emit(in4+1, "%sneedPre = 0;", p)
	emit(in4, "}")
	emit(in4, "if (%sneedOp) {", p)
	if err := emitOp(in4 + 1); err != nil {
		return err
	}
	flushGPU(in4 + 1)
	emit(in4+1, "%sneedOp = 0;", p)
	emit(in4, "}")
	emit(in4, "if (*(%s) != 0u) { %sbadIn = 1; %sconv = 1; break; }", faultPtr, p, p)

	if !st.KrylovIsBiCGSTAB {
		// PCG state machine:
		emit(in4, "if (%sstate == 0) {", p)
		emit(in4+1, "double _nr2 = 0.0;")
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { double _ri = %sb[_i] - %s; %sr[_i] = _ri; _nr2 += _ri * _ri; }", p, p, readElem(st.KrylovOpOutBufID, "_i"), p)
		emit(in4+1, "if (!isfinite(_nr2)) { *(%s) |= LAM_FAULT_NONFINITE; %sbadIn = 1; break; }", faultPtr, p)
		emit(in4+1, "if (sqrt(_nr2) <= %stolAbs) { %sconv = 1; break; }", p, p)
		emit(in4+1, "if (%siter >= %smaxIt) { break; }", p, p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { %s }", p, writeElem(st.KrylovPreInBufID, "_i", p+"r[_i]"))
		emit(in4+1, "%sneedPre = 1; %sstate = 1;", p, p)
		emit(in4, "} else if (%sstate == 1) {", p)
		emit(in4+1, "%srz = 0.0;", p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { double _zi = %s; %sz[_i] = _zi; %sp[_i] = _zi; %srz += %sr[_i] * _zi; }", p, readElem(st.KrylovPreOutBufID, "_i"), p, p, p, p)
		emit(in4+1, "if (!isfinite(%srz)) { *(%s) |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", p, faultPtr, p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { %s }", p, writeElem(st.KrylovOpInBufID, "_i", p+"p[_i]"))
		emit(in4+1, "%sneedOp = 1; %sstate = 2;", p, p)
		emit(in4, "} else if (%sstate == 2) {", p)
		emit(in4+1, "double _pAp = 0.0;")
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { double _ai = %s; %sap[_i] = _ai; _pAp += %sp[_i] * _ai; }", p, readElem(st.KrylovOpOutBufID, "_i"), p, p)
		emit(in4+1, "if (!isfinite(_pAp) || _pAp <= 0.0) { *(%s) |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", faultPtr, p)
		emit(in4+1, "double _alpha = %srz / _pAp; double _nr2 = 0.0;", p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { %sx[_i] += _alpha * %sp[_i]; %sr[_i] -= _alpha * %sap[_i]; _nr2 += %sr[_i] * %sr[_i]; }", p, p, p, p, p, p, p)
		emit(in4+1, "if (!isfinite(_nr2)) { *(%s) |= LAM_FAULT_NONFINITE; %sbadIn = 1; break; }", faultPtr, p)
		emit(in4+1, "if (sqrt(_nr2) <= %stolAbs) { %sconv = 1; break; }", p, p)
		emit(in4+1, "%siter++; if (%siter >= %smaxIt) { break; }", p, p, p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { %s }", p, writeElem(st.KrylovPreInBufID, "_i", p+"r[_i]"))
		emit(in4+1, "%sneedPre = 1; %sstate = 3;", p, p)
		emit(in4, "} else {")
		emit(in4+1, "double _rzNew = 0.0;")
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { double _zi = %s; %sz[_i] = _zi; _rzNew += %sr[_i] * _zi; }", p, readElem(st.KrylovPreOutBufID, "_i"), p, p)
		emit(in4+1, "if (!isfinite(_rzNew) || %srz == 0.0) { *(%s) |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", p, faultPtr, p)
		emit(in4+1, "double _beta = _rzNew / %srz;", p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { %sp[_i] = %sz[_i] + _beta * %sp[_i]; %s }", p, p, p, p, writeElem(st.KrylovOpInBufID, "_i", p+"p[_i]"))
		emit(in4+1, "%srz = _rzNew; %sneedOp = 1; %sstate = 2;", p, p, p)
		emit(in4, "}")
	} else {
		// BiCGSTAB state machine:
		emit(in4, "if (%sstate == 0) {", p)
		emit(in4+1, "double _nr2 = 0.0;")
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { double _ri = %sb[_i] - %s; %sr[_i] = _ri; %srHat[_i] = _ri; _nr2 += _ri * _ri; }", p, p, readElem(st.KrylovOpOutBufID, "_i"), p, p)
		emit(in4+1, "if (!isfinite(_nr2)) { *(%s) |= LAM_FAULT_NONFINITE; %sbadIn = 1; break; }", faultPtr, p)
		emit(in4+1, "if (sqrt(_nr2) <= %stolAbs) { %sconv = 1; break; }", p, p)
		emit(in4+1, "if (%siter >= %smaxIt) { break; }", p, p)
		emit(in4+1, "%srhoNew = _nr2;", p)
		emit(in4+1, "if (!isfinite(%srhoNew) || %srhoNew == 0.0) { *(%s) |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", p, p, faultPtr, p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { %sp[_i] = %sr[_i]; %s }", p, p, p, writeElem(st.KrylovPreInBufID, "_i", p+"p[_i]"))
		emit(in4+1, "%sneedPre = 1; %sstate = 1;", p, p)
		emit(in4, "} else if (%sstate == 1) {", p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { double _ph = %s; %spHat[_i] = _ph; %s }", p, readElem(st.KrylovPreOutBufID, "_i"), p, writeElem(st.KrylovOpInBufID, "_i", "_ph"))
		emit(in4+1, "%sneedOp = 1; %sstate = 2;", p, p)
		emit(in4, "} else if (%sstate == 2) {", p)
		emit(in4+1, "double _rhv = 0.0;")
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { double _vi = %s; %sv[_i] = _vi; _rhv += %srHat[_i] * _vi; }", p, readElem(st.KrylovOpOutBufID, "_i"), p, p)
		emit(in4+1, "if (!isfinite(_rhv) || _rhv == 0.0) { *(%s) |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", faultPtr, p)
		emit(in4+1, "%salpha = %srhoNew / _rhv; double _ns2 = 0.0;", p, p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { double _si = %sr[_i] - %salpha * %sv[_i]; %ss[_i] = _si; _ns2 += _si * _si; }", p, p, p, p, p)
		emit(in4+1, "if (!isfinite(_ns2)) { *(%s) |= LAM_FAULT_NONFINITE; %sbadIn = 1; break; }", faultPtr, p)
		emit(in4+1, "if (sqrt(_ns2) <= %stolAbs) { for (int32_t _i = 0; _i < %sn; _i++) %sx[_i] += %salpha * %spHat[_i]; %sconv = 1; break; }", p, p, p, p, p, p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { %s }", p, writeElem(st.KrylovPreInBufID, "_i", p+"s[_i]"))
		emit(in4+1, "%sneedPre = 1; %sstate = 3;", p, p)
		emit(in4, "} else if (%sstate == 3) {", p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { double _sh = %s; %ssHat[_i] = _sh; %s }", p, readElem(st.KrylovPreOutBufID, "_i"), p, writeElem(st.KrylovOpInBufID, "_i", "_sh"))
		emit(in4+1, "%sneedOp = 1; %sstate = 4;", p, p)
		emit(in4, "} else {")
		emit(in4+1, "double _tt = 0.0, _ts = 0.0;")
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { double _ti = %s; %st[_i] = _ti; _tt += _ti * _ti; _ts += _ti * %ss[_i]; }", p, readElem(st.KrylovOpOutBufID, "_i"), p, p)
		emit(in4+1, "if (!isfinite(_tt) || _tt == 0.0) { *(%s) |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", faultPtr, p)
		emit(in4+1, "%somega = _ts / _tt;", p)
		emit(in4+1, "if (!isfinite(%somega)) { *(%s) |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", p, faultPtr, p)
		emit(in4+1, "double _nr2 = 0.0;")
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { %sx[_i] += %salpha * %spHat[_i] + %somega * %ssHat[_i]; %sr[_i] = %ss[_i] - %somega * %st[_i]; _nr2 += %sr[_i] * %sr[_i]; }",
			p, p, p, p, p, p, p, p, p, p, p, p)
		emit(in4+1, "%srho = %srhoNew;", p, p)
		emit(in4+1, "if (!isfinite(_nr2)) { *(%s) |= LAM_FAULT_NONFINITE; %sbadIn = 1; break; }", faultPtr, p)
		emit(in4+1, "if (sqrt(_nr2) <= %stolAbs) { %sconv = 1; break; }", p, p)
		emit(in4+1, "%siter++; if (%siter >= %smaxIt) { break; }", p, p, p)
		emit(in4+1, "%srhoNew = 0.0; for (int32_t _i = 0; _i < %sn; _i++) %srhoNew += %srHat[_i] * %sr[_i];", p, p, p, p, p)
		emit(in4+1, "if (!isfinite(%srhoNew) || %srhoNew == 0.0 || %somega == 0.0 || %srho == 0.0) { *(%s) |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", p, p, p, p, faultPtr, p)
		emit(in4+1, "double _beta = (%srhoNew / %srho) * (%salpha / %somega);", p, p, p, p)
		emit(in4+1, "for (int32_t _i = 0; _i < %sn; _i++) { %sp[_i] = %sr[_i] + _beta * (%sp[_i] - %somega * %sv[_i]); %s }",
			p, p, p, p, p, p, writeElem(st.KrylovPreInBufID, "_i", p+"p[_i]"))
		emit(in4+1, "%sneedPre = 1; %sstate = 1;", p, p)
		emit(in4, "}")
	}

	emit(in3, "}")
	emit(in3, "*(%s) |= %ssavedFlt;", faultPtr, p)
	emit(in3, "if (!%sconv) { *(%s) |= LAM_FAULT_NOCONVERGE; }", p, faultPtr)
	emit(in2, "}")
	emit(in2, "for (int32_t _i = 0; _i < %sn; _i++) {", p)
	emit(in2+1, "double _xv = %sbadIn ? 0.0 : %sx[_i];", p, p)
	emit(in2+1, "if (!isfinite(_xv)) { *(%s) |= LAM_FAULT_NONFINITE; _xv = 0.0; }", faultPtr)
	emit(in2+1, "%s", writeElem(st.OutBufID, "_i", "_xv"))
	emit(in2, "}")
	if !st.KrylovIsBiCGSTAB {
		emit(in2, "free(%sb); free(%sx); free(%sr); free(%sp); free(%sz); free(%sap);", p, p, p, p, p, p)
	} else {
		emit(in2, "free(%sb); free(%sx); free(%sr); free(%sp); free(%srHat); free(%sv); free(%ss); free(%spHat); free(%ssHat); free(%st);",
			p, p, p, p, p, p, p, p, p, p)
	}
	emit(in1, "}")
	emit(indent, "}")
	return nil
}

// emitLayConvergeLoop emits the fixed-point iteration loop for `Solver.converge`,
// shared across TargetC, TargetCEmu, and TargetMetal Objective-C host drivers.
func emitLayConvergeLoop(
	st LayStmt,
	uid int,
	target Target,
	reg *layCTypeReg,
	hostExpr func(string) string,
	emit func(indent int, format string, args ...any),
	indent int,
	emitStep func(subIndent int) error,
) error {
	readF64 := func(hv string) string {
		if target == TargetC {
			return hv
		}
		return fmt.Sprintf("lam_read_f64_raw(&%s, 0u)", hv)
	}
	faultPtr := "fault_bits"
	if target == TargetMetal {
		faultPtr = "((uint32_t*)[fault_buf contents])"
	}
	flushGPU := func(ind int) {
		if target == TargetMetal {
			emit(ind, "lam_flush_gpu(&cb, &enc);")
		}
	}
	copyBuf := func(ind int, dstID, srcID string, elemShape Shape, dim LayDim) {
		sz, _ := LayElemLayout(elemShape, target)
		if sz == 0 {
			return
		}
		nExpr := layDimCExpr(dim, hostExpr)
		if target == TargetMetal {
			emit(ind, "if (%s != %s && (%s) > 0) { memcpy([%s contents], [%s contents], (size_t)(%s) * %du); }",
				dstID, srcID, nExpr, dstID, srcID, nExpr, sz)
		} else {
			emit(ind, "if (%s != %s && (%s) > 0) { memcpy(%s, %s, (size_t)(%s) * sizeof(%s)); }",
				dstID, srcID, nExpr, dstID, srcID, nExpr, reg.cType(elemShape))
		}
	}
	copyHost := func(ind int, dstID, srcID string, sh Shape, extraFlt string) {
		sz, _ := LayElemLayout(sh, target)
		if sz > 0 {
			emit(ind, "%s = %s;", dstID, srcID)
		}
		if extraFlt != "" {
			emit(ind, "%s_flt = %s_flt | %s;", dstID, srcID, extraFlt)
		} else {
			emit(ind, "%s_flt = %s_flt;", dstID, srcID)
		}
		if isCompositeHostFaultShape(sh) {
			if extraFlt != "" {
				emit(ind, "%s_eflt = %s_eflt; %s_eflt.top |= %s;", dstID, srcID, dstID, extraFlt)
			} else {
				emit(ind, "%s_eflt = %s_eflt;", dstID, srcID)
			}
		}
	}

	p := fmt.Sprintf("_cv%d_", uid)
	emit(indent, "{")
	in1 := indent + 1
	flushGPU(in1)
	emit(in1, "double %stol = %s;", p, readF64(st.ConvTolHostVar))
	emit(in1, "int32_t %smaxIt = %s;", p, st.ConvMaxItersHostVar)
	emit(in1, "uint32_t %sflt = (%s_flt | %s_flt);", p, st.ConvTolHostVar, st.ConvMaxItersHostVar)
	for _, sl := range st.ConvSlots {
		if sl.IsBuf {
			copyBuf(in1, sl.InID, sl.InitID, sl.ElemShape, sl.Dim)
		} else {
			copyHost(in1, sl.InID, sl.InitID, sl.HostShape, "")
			emit(in1, "%sflt |= %s_flt;", p, sl.InitID)
		}
	}
	emit(in1, "*(%s) |= %sflt;", faultPtr, p)
	emit(in1, "int %sconv = 0;", p)
	emit(in1, "if (!isfinite(%stol) || %stol < 0.0 || %smaxIt < 0) {", p, p, p)
	emit(in1+1, "%sflt |= LAM_FAULT_NOCONVERGE;", p)
	emit(in1, "} else if ((%sflt & (LAM_FAULT_NONFINITE | LAM_FAULT_NOCONVERGE)) == 0u) {", p)
	in2 := indent + 2
	emit(in2, "for (int32_t %sit = 0; %sit < %smaxIt; %sit++) {", p, p, p, p)
	in3 := indent + 3
	emit(in3, "uint32_t %ssavedFlt = *(%s); *(%s) = 0u;", p, faultPtr, faultPtr)
	if err := emitStep(in3); err != nil {
		return err
	}
	flushGPU(in3)
	emit(in3, "uint32_t %sstepFlt = *(%s); *(%s) |= %ssavedFlt;", p, faultPtr, faultPtr, p)
	emit(in3, "if (%sstepFlt != 0u) { %sflt |= %sstepFlt; break; }", p, p, p)
	emit(in3, "double %sres = %s;", p, readF64(st.ConvResHostVar))
	emit(in3, "uint32_t %sresFlt = %s_flt;", p, st.ConvResHostVar)
	// Stage any slot InID that is read as a later slot's NextID (e.g. (x, xPrev) => (g(x), x))
	// so parallel state updates never clobber aliased slots.
	stagedBuf := map[string]string{}
	stagedHost := map[string]string{}
	var stagedBufFree []string
	for j, slJ := range st.ConvSlots {
		aliased := false
		for i := j + 1; i < len(st.ConvSlots); i++ {
			if st.ConvSlots[i].IsBuf == slJ.IsBuf && st.ConvSlots[i].NextID == slJ.InID {
				aliased = true
				break
			}
		}
		if !aliased {
			continue
		}
		stg := fmt.Sprintf("%sstg%d", p, j)
		if slJ.IsBuf {
			sz, _ := LayElemLayout(slJ.ElemShape, target)
			if sz > 0 {
				nExpr := layDimCExpr(slJ.Dim, hostExpr)
				emit(in3, "size_t %s_bytes = ((%s) > 0) ? (size_t)(%s) * %du : 0u;", stg, nExpr, nExpr, sz)
				emit(in3, "void* %s = (%s_bytes > 0u) ? malloc(%s_bytes) : NULL;", stg, stg, stg)
				if target == TargetMetal {
					emit(in3, "if (%s_bytes > 0u) { if (!%s) lam_trap(\"out of memory in converge stage\"); memcpy(%s, [%s contents], %s_bytes); }",
						stg, stg, stg, slJ.InID, stg)
				} else {
					emit(in3, "if (%s_bytes > 0u) { if (!%s) lam_trap(\"out of memory in converge stage\"); memcpy(%s, %s, %s_bytes); }",
						stg, stg, stg, slJ.InID, stg)
				}
				stagedBuf[slJ.InID] = stg
				stagedBufFree = append(stagedBufFree, stg)
			}
		} else {
			sz, _ := LayElemLayout(slJ.HostShape, target)
			if sz > 0 {
				emit(in3, "%s %s = %s;", reg.cType(slJ.HostShape), stg, slJ.InID)
			}
			emit(in3, "uint32_t %s_flt = %s_flt;", stg, slJ.InID)
			if isCompositeHostFaultShape(slJ.HostShape) {
				emit(in3, "%s %s_eflt = %s_eflt;", reg.faultType(slJ.HostShape), stg, slJ.InID)
			}
			stagedHost[slJ.InID] = stg
		}
	}
	for _, sl := range st.ConvSlots {
		if sl.IsBuf {
			if stg, ok := stagedBuf[sl.NextID]; ok {
				sz, _ := LayElemLayout(sl.ElemShape, target)
				if sz > 0 {
					if target == TargetMetal {
						emit(in3, "if (%s_bytes > 0u) { memcpy([%s contents], %s, %s_bytes); }", stg, sl.InID, stg, stg)
					} else {
						emit(in3, "if (%s_bytes > 0u) { memcpy(%s, %s, %s_bytes); }", stg, sl.InID, stg, stg)
					}
				}
			} else {
				copyBuf(in3, sl.InID, sl.NextID, sl.ElemShape, sl.Dim)
			}
		} else {
			src := sl.NextID
			if stg, ok := stagedHost[sl.NextID]; ok {
				src = stg
			}
			copyHost(in3, sl.InID, src, sl.HostShape, "")
			emit(in3, "%sflt |= %s_flt;", p, src)
		}
	}
	for _, stg := range stagedBufFree {
		emit(in3, "free(%s);", stg)
	}
	emit(in3, "%sflt |= %sresFlt;", p, p)
	emit(in3, "if (!isfinite(%sres)) { %sflt |= (LAM_FAULT_NONFINITE | LAM_FAULT_NOCONVERGE); break; }", p, p)
	emit(in3, "if (%sresFlt == 0u && %sres <= %stol) { %sconv = 1; break; }", p, p, p, p)
	emit(in2, "}")
	emit(in2, "if (!%sconv) { %sflt |= LAM_FAULT_NOCONVERGE; }", p, p)
	emit(in1, "}")
	emit(in1, "*(%s) |= %sflt;", faultPtr, p)
	for _, sl := range st.ConvSlots {
		if sl.IsBuf {
			copyBuf(in1, sl.OutID, sl.InID, sl.ElemShape, sl.Dim)
		} else {
			copyHost(in1, sl.OutID, sl.InID, sl.HostShape, p+"flt")
		}
	}
	emit(indent, "}")
	return nil
}
