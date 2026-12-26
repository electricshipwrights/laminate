package lam

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

var reStageParamTok = regexp.MustCompile(`\b(_d|_ib|_h)(\d+)(_flt|_eflt)?\b`)

// CompiledLayKernel holds the runtime-dimension (`C2`) C99, c-emu, or Apple Metal shader + host driver sources
// for a `.lay` `KernelDecl` (compiled WITHOUT `-dims` specialization).
type CompiledLayKernel struct {
	Target     Target
	FnName     string
	Header     string // C99 struct typedefs + function prototype
	Source     string // standalone C99 implementation (TargetC / TargetCEmu) or Metal `.metal` shader library (TargetMetal)
	HostDriver string // Objective-C Metal command-buffer driver (TargetMetal)
	StageNames []string
	DimParams  []string
	Inputs     []LayLeafABI
	Outputs    []LayLeafABI
	UsesDF64   bool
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
	v = comp.forceSym(v)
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
		if len(v.Arr.StaticElems) == s.ArrayLen && s.ArrayLen <= MaxUnrollTripProduct {
			for i := 0; i < s.ArrayLen; i++ {
				if err := writeSymToTypedLVal(comp, fmt.Sprintf("(%s).el[%d]", lval, i), v.Arr.StaticElems[i], *s.Elem, faults); err != nil {
					return err
				}
			}
			return nil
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

func joinFaultOrExpr(parts []string) string {
	var uniq []string
	seen := map[string]bool{}
	for _, p := range parts {
		if p == "" || p == "0u" || seen[p] {
			continue
		}
		seen[p] = true
		uniq = append(uniq, p)
	}
	if len(uniq) == 0 {
		return ""
	}
	if len(uniq) == 1 {
		return uniq[0]
	}
	wrapped := make([]string, len(uniq))
	for i, u := range uniq {
		wrapped[i] = "(" + u + ")"
	}
	return "(" + strings.Join(wrapped, " | ") + ")"
}

// readHostLValToSymLazy constructs a SymVal backed directly by immutable host lvalue/fault expressions
// without eagerly emitting `letScalar` or `letFault` statements for unused struct/tuple/array fields.
func readHostLValToSymLazy(comp *compiler, lval, flval string, s Shape, parentFaults []string) SymVal {
	s = DefaultConcreteShape(s)
	if !isCompositeHostFaultShape(s) {
		leafFlt := joinFaultOrExpr(append(append([]string(nil), parentFaults...), flval))
		sz, _ := LayElemLayout(s, comp.target)
		if sz == 0 || s.Kind == KindZeroCot {
			return SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot), FaultExpr: leafFlt}
		}
		switch s.Kind {
		case KindFloat, KindFloatLit:
			return SymVal{Kind: KindFloat, Shape: ScalarShape(KindFloat), Expr: fmt.Sprintf("(%s)", lval), FaultExpr: leafFlt}
		case KindFloat64:
			if comp.target == TargetC {
				return SymVal{Kind: KindFloat64, Shape: ScalarShape(KindFloat64), Expr: fmt.Sprintf("(%s)", lval), FaultExpr: leafFlt}
			}
			comp.usesDF64 = true
			return SymVal{Kind: KindFloat64, Shape: ScalarShape(KindFloat64), Expr: fmt.Sprintf("df64_unpack_ieee64(%s)", lval), FaultExpr: leafFlt}
		case KindInt:
			return SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: fmt.Sprintf("(%s)", lval), FaultExpr: leafFlt}
		case KindBool:
			return SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: fmt.Sprintf("((%s) != 0)", lval), FaultExpr: leafFlt}
		}
		return SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot), FaultExpr: leafFlt}
	}

	nextParents := append(append([]string(nil), parentFaults...), fmt.Sprintf("(%s).top", flval))
	topFlt := joinFaultOrExpr(nextParents)
	switch s.Kind {
	case KindPair:
		lSz, _ := LayElemLayout(*s.Left, comp.target)
		rSz, _ := LayElemLayout(*s.Right, comp.target)
		lLVal, rLVal := "", ""
		if lSz > 0 {
			lLVal = fmt.Sprintf("(%s).f0", lval)
		}
		if rSz > 0 {
			rLVal = fmt.Sprintf("(%s).f1", lval)
		}
		lv := readHostLValToSymLazy(comp, lLVal, fmt.Sprintf("(%s).f0", flval), *s.Left, nextParents)
		rv := readHostLValToSymLazy(comp, rLVal, fmt.Sprintf("(%s).f1", flval), *s.Right, nextParents)
		return SymVal{Kind: KindPair, Shape: s, FaultExpr: topFlt, Left: &lv, Right: &rv}
	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fn := sanitizeABIIdent(s.SlotNames[i])
			fSz, _ := LayElemLayout(sl, comp.target)
			fLVal := ""
			if fSz > 0 {
				fLVal = fmt.Sprintf("(%s).f_%s", lval, fn)
			}
			fields[i] = readHostLValToSymLazy(comp, fLVal, fmt.Sprintf("(%s).f_%s", flval, fn), sl, nextParents)
		}
		return SymVal{Kind: KindShape, Shape: s, FaultExpr: topFlt, Fields: fields}
	case KindArray:
		elSh := *s.Elem
		elSz, _ := LayElemLayout(elSh, comp.target)
		arr := &SymArray{
			Len:       s.ArrayLen,
			ElemShape: elSh,
			ArrFault:  topFlt,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				elLVal := ""
				if elSz > 0 {
					elLVal = fmt.Sprintf("(%s).el[%s]", lval, idxExpr)
				}
				return readHostLValToSymLazy(cc, elLVal, fmt.Sprintf("(%s).el[%s]", flval, idxExpr), elSh, nextParents), nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, FaultExpr: topFlt, Arr: arr}
	}
	return readHostLValToSymLazy(comp, lval, flval, s, parentFaults)
}

func readHostVarSym(comp *compiler, hvExpr, fltExpr, efltExpr string, s Shape) SymVal {
	s = DefaultConcreteShape(s)
	if !isCompositeHostFaultShape(s) {
		return readHostLValToSymLazy(comp, hvExpr, fltExpr, s, nil)
	}
	return readHostLValToSymLazy(comp, hvExpr, efltExpr, s, nil)
}

func writeSymToTypedLValWithLeafFault(comp *compiler, lval, flval string, v SymVal, s Shape, allFaults *[]string) error {
	s = DefaultConcreteShape(s)
	v = comp.forceSym(v)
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
		if len(v.Arr.StaticElems) == s.ArrayLen && s.ArrayLen <= MaxUnrollTripProduct {
			if tf != "0u" {
				*allFaults = append(*allFaults, fmt.Sprintf("(%s).top", flval))
			}
			for i := 0; i < s.ArrayLen; i++ {
				if err := writeSymToTypedLValWithLeafFault(comp, fmt.Sprintf("(%s).el[%d]", lval, i), fmt.Sprintf("(%s).el[%d]", flval, i), v.Arr.StaticElems[i], *s.Elem, allFaults); err != nil {
					return err
				}
			}
			return nil
		}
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
	return layDimShaderExprWithMap(comp, d, hostVarExpr, nil)
}

func layDimShaderExprWithMap(
	comp *compiler,
	d LayDim,
	hostVarExpr func(hv string) string,
	dimAtomExpr func(atom string) string,
) string {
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
		} else if dimAtomExpr != nil {
			parts[i] = dimAtomExpr(a)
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

func viewTreeHasMap(v *LayBufView) bool {
	if v == nil {
		return false
	}
	switch v.Kind {
	case LayViewMap:
		return true
	case LayViewShift3D, LayViewGrid2DRow, LayViewGrid2DCol:
		return viewTreeHasMap(v.Base)
	case LayViewZip:
		return viewTreeHasMap(v.Left) || viewTreeHasMap(v.Right)
	}
	return false
}

func (c *compiler) getOrEmitShift3DDims(dimsExpr string, lenExpr string) shift3DDimsInfo {
	key := shift3DDimsKey{dimsExpr: dimsExpr, lenExpr: lenExpr}
	if entries := c.shift3DDimsCache[key]; len(entries) > 0 {
		for i := len(entries) - 1; i >= 0; i-- {
			e := entries[i]
			if c.isScopeAndEpochValid(e.scopeID, e.epochID, e.inConst) {
				c.recordViewFault(e.dimFault)
				return e
			}
		}
	}
	i3Sh := TupleShape([]Shape{ScalarShape(KindInt), ScalarShape(KindInt), ScalarShape(KindInt)})
	dimsSym := readTypedLValToSym(c, dimsExpr, i3Sh)
	nxV := c.letScalar(KindInt, dimsSym.Left.Expr)
	nyV := c.letScalar(KindInt, dimsSym.Right.Left.Expr)
	nzV := c.letScalar(KindInt, dimsSym.Right.Right.Expr)
	lenV := c.letScalar(KindInt, lenExpr)
	validV := c.letScalar(KindBool, fmt.Sprintf(
		"(%s > 0 && %s > 0 && %s > 0 && %s <= %s && %s <= (%s / %s) && (%s * %s) <= (%s / %s) && (%s * %s * %s) == %s)",
		nxV.Expr, nyV.Expr, nzV.Expr,
		nxV.Expr, lenV.Expr,
		nyV.Expr, lenV.Expr, nxV.Expr,
		nxV.Expr, nyV.Expr, lenV.Expr, nzV.Expr,
		nxV.Expr, nyV.Expr, nzV.Expr, lenV.Expr,
	))
	dimFault := c.letFault(fmt.Sprintf("(%s ? 0u : LAM_FAULT_OOB)", validV.Expr))
	c.recordViewFault(dimFault)
	nxSafe := c.letScalar(KindInt, fmt.Sprintf("(%s ? %s : %s)", validV.Expr, nxV.Expr, lenV.Expr))
	nySafe := c.letScalar(KindInt, fmt.Sprintf("(%s ? %s : 1)", validV.Expr, nyV.Expr))
	nzSafe := c.letScalar(KindInt, fmt.Sprintf("(%s ? %s : 1)", validV.Expr, nzV.Expr))
	info := shift3DDimsInfo{
		scopeID:  c.currentScopeID(),
		epochID:  c.currentEpochID(),
		inConst:  c.inConst,
		lenV:     lenV,
		validV:   validV,
		dimFault: dimFault,
		nxSafe:   nxSafe,
		nySafe:   nySafe,
		nzSafe:   nzSafe,
	}
	if c.shift3DDimsCache == nil {
		c.shift3DDimsCache = map[shift3DDimsKey][]shift3DDimsInfo{}
	}
	c.shift3DDimsCache[key] = append(c.shift3DDimsCache[key], info)
	return info
}

func (c *compiler) getOrEmitShift3DCoords(info shift3DDimsInfo, idxExpr string) scopedShift3DCoords {
	key := shift3DCoordKey{
		nxSafe:  info.nxSafe.Expr,
		nySafe:  info.nySafe.Expr,
		nzSafe:  info.nzSafe.Expr,
		idxExpr: idxExpr,
	}
	if entries := c.shift3DCoordCache[key]; len(entries) > 0 {
		for i := len(entries) - 1; i >= 0; i-- {
			e := entries[i]
			if c.isScopeAndEpochValid(e.scopeID, e.epochID, e.inConst) {
				return e
			}
		}
	}
	idxV := c.letScalar(KindInt, idxExpr)
	izV := c.letScalar(KindInt, fmt.Sprintf("(%s %% %s)", idxV.Expr, info.nzSafe.Expr))
	iyV := c.letScalar(KindInt, fmt.Sprintf("((%s / %s) %% %s)", idxV.Expr, info.nzSafe.Expr, info.nySafe.Expr))
	ixV := c.letScalar(KindInt, fmt.Sprintf("(%s / (%s * %s))", idxV.Expr, info.nySafe.Expr, info.nzSafe.Expr))
	coords := scopedShift3DCoords{
		scopeID: c.currentScopeID(),
		epochID: c.currentEpochID(),
		inConst: c.inConst,
		ixV:     ixV,
		iyV:     iyV,
		izV:     izV,
	}
	if c.shift3DCoordCache == nil {
		c.shift3DCoordCache = map[shift3DCoordKey][]scopedShift3DCoords{}
	}
	c.shift3DCoordCache[key] = append(c.shift3DCoordCache[key], coords)
	return coords
}

func memoizedScopedSymFn(compute func(cc *compiler) SymVal) func(cc *compiler) SymVal {
	var cache []scopedSymVal
	return func(cc *compiler) SymVal {
		for i := len(cache) - 1; i >= 0; i-- {
			if cc.isScopedEntryValid(cache[i]) {
				return cache[i].val
			}
		}
		v := compute(cc)
		cache = append(cache, scopedSymVal{
			scopeID: cc.currentScopeID(),
			epochID: cc.currentEpochID(),
			inConst: cc.inConst,
			val:     v,
		})
		return v
	}
}

func readLazyTypedLValToSym(comp *compiler, lvalFn func(cc *compiler) string, s Shape) SymVal {
	s = DefaultConcreteShape(s)
	sz, _ := LayElemLayout(s, comp.target)
	if sz == 0 || s.Kind == KindZeroCot {
		return SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}
	}
	switch s.Kind {
	case KindFloat, KindFloatLit:
		sh := ScalarShape(KindFloat)
		return comp.newLazyScalarSym(sh, false, func(cc *compiler) SymVal {
			return cc.letScalar(KindFloat, lvalFn(cc))
		})
	case KindFloat64:
		sh := ScalarShape(KindFloat64)
		return comp.newLazyScalarSym(sh, false, func(cc *compiler) SymVal {
			if cc.target == TargetC {
				return cc.letScalar(KindFloat64, lvalFn(cc))
			}
			cc.usesDF64 = true
			return cc.letScalar(KindFloat64, fmt.Sprintf("df64_unpack_ieee64(%s)", lvalFn(cc)))
		})
	case KindInt:
		sh := ScalarShape(KindInt)
		return comp.newLazyScalarSym(sh, false, func(cc *compiler) SymVal {
			return cc.letScalar(KindInt, lvalFn(cc))
		})
	case KindBool:
		sh := ScalarShape(KindBool)
		return comp.newLazyScalarSym(sh, false, func(cc *compiler) SymVal {
			return cc.letScalar(KindBool, fmt.Sprintf("((%s) != 0)", lvalFn(cc)))
		})
	case KindPair:
		var lv, rv SymVal
		lSz, _ := LayElemLayout(*s.Left, comp.target)
		rSz, _ := LayElemLayout(*s.Right, comp.target)
		if lSz > 0 {
			lv = readLazyTypedLValToSym(comp, func(cc *compiler) string { return fmt.Sprintf("(%s).f0", lvalFn(cc)) }, *s.Left)
		} else {
			lv = readTypedLValToSym(comp, "", *s.Left)
		}
		if rSz > 0 {
			rv = readLazyTypedLValToSym(comp, func(cc *compiler) string { return fmt.Sprintf("(%s).f1", lvalFn(cc)) }, *s.Right)
		} else {
			rv = readTypedLValToSym(comp, "", *s.Right)
		}
		return SymVal{Kind: KindPair, Shape: s, Left: &lv, Right: &rv}
	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fSz, _ := LayElemLayout(sl, comp.target)
			if fSz > 0 {
				fn := sanitizeABIIdent(s.SlotNames[i])
				fields[i] = readLazyTypedLValToSym(comp, func(cc *compiler) string {
					return fmt.Sprintf("(%s).f_%s", lvalFn(cc), fn)
				}, sl)
			} else {
				fields[i] = readTypedLValToSym(comp, "", sl)
			}
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: fields}
	case KindArray:
		elSh := *s.Elem
		var constElems []SymVal
		if s.ArrayLen > 0 && s.ArrayLen <= MaxUnrollTripProduct {
			constElems = make([]SymVal, s.ArrayLen)
			for k := 0; k < s.ArrayLen; k++ {
				kk := k
				constElems[k] = readLazyTypedLValToSym(comp, func(cc *compiler) string {
					return fmt.Sprintf("(%s).el[%d]", lvalFn(cc), kk)
				}, elSh)
			}
		}
		dynCache := map[string][]scopedSymVal{}
		arr := &SymArray{
			Len:            s.ArrayLen,
			ElemShape:      elSh,
			LazyConstElems: constElems,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				if len(constElems) == s.ArrayLen {
					if iv, err := strconv.Atoi(idxExpr); err == nil && iv >= 0 && iv < s.ArrayLen {
						return constElems[iv], nil
					}
				}
				if entries := dynCache[idxExpr]; len(entries) > 0 {
					for i := len(entries) - 1; i >= 0; i-- {
						if cc.isScopedEntryValid(entries[i]) {
							return entries[i].val, nil
						}
					}
				}
				v := readTypedLValToSym(cc, fmt.Sprintf("(%s).el[%s]", lvalFn(cc), idxExpr), elSh)
				dynCache[idxExpr] = append(dynCache[idxExpr], scopedSymVal{
					scopeID: cc.currentScopeID(),
					epochID: cc.currentEpochID(),
					inConst: cc.inConst,
					val:     v,
				})
				return v, nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, Arr: arr}
	}
	return SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}
}

func collectCompositeNodeFaults(c *compiler, v SymVal) string {
	fe := v.FaultExpr
	switch v.Kind {
	case KindPair:
		if v.Left != nil {
			fe = c.orFaultExprs(fe, collectCompositeNodeFaults(c, *v.Left))
		}
		if v.Right != nil {
			fe = c.orFaultExprs(fe, collectCompositeNodeFaults(c, *v.Right))
		}
	case KindShape:
		for _, f := range v.Fields {
			fe = c.orFaultExprs(fe, collectCompositeNodeFaults(c, f))
		}
	}
	return fe
}

// emitGuardedZeroHaloValue evaluates `evalInside` strictly inside `if (inB)` so `!inB` boundary
// threads perform 0 DRAM loads and produce typed zeros with `dimFault` preserved.
func emitGuardedZeroHaloValue(
	cc *compiler,
	reg *layCTypeReg,
	s Shape,
	inB SymVal,
	dimFault string,
	evalInside func(cc2 *compiler) (SymVal, error),
) (SymVal, error) {
	s = DefaultConcreteShape(s)
	sz, _ := LayElemLayout(s, cc.target)
	if sz == 0 || s.Kind == KindZeroCot {
		return cc.attachFaultToSym(SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, dimFault), nil
	}
	if !shapeHasArray(s) {
		var zeroLeaves []SymVal
		cc.flattenScalars(makeTypedZeroSym(cc, s), &zeroLeaves)
		valVars := make([]string, len(zeroLeaves))
		fltVars := make([]string, len(zeroLeaves))
		kinds := make([]Kind, len(zeroLeaves))
		for i, zl := range zeroLeaves {
			vv := cc.fresh("hz")
			cc.emit("%s %s = %s;", cc.cType(zl.Kind), vv, zl.Expr)
			fv := cc.fresh("hzf")
			cc.emit("%s %s = 0u;", cc.faultUintType(), fv)
			valVars[i] = vv
			fltVars[i] = fv
			kinds[i] = zl.Kind
		}
		topFltVar := cc.fresh("hztopf")
		cc.emit("%s %s = 0u;", cc.faultUintType(), topFltVar)
		cc.emit("if (%s) {", inB.Expr)
		cc.indent++
		cc.pushLexicalScope()
		cc.pushHeapScope()
		innerVal, err := evalInside(cc)
		if err != nil {
			cc.popHeapScope()
			cc.popLexicalScope()
			cc.indent--
			return SymVal{}, err
		}
		innerVal, err = cc.coerceSymToShape(innerVal, s)
		if err != nil {
			cc.popHeapScope()
			cc.popLexicalScope()
			cc.indent--
			return SymVal{}, err
		}
		if compFlt := collectCompositeNodeFaults(cc, innerVal); compFlt != "" {
			cc.emit("%s = %s;", topFltVar, compFlt)
		}
		var inLeaves []SymVal
		cc.flattenScalars(innerVal, &inLeaves)
		for i := range valVars {
			cc.emit("%s = %s;", valVars[i], inLeaves[i].Expr)
			if inLeaves[i].FaultExpr != "" {
				cc.emit("%s = %s;", fltVars[i], inLeaves[i].FaultExpr)
			}
		}
		cc.popAndEmitHeapScope()
		cc.popLexicalScope()
		cc.indent--
		cc.emit("}")
		idx0 := 0
		out := unflattenScalarsWithFaults(s, valVars, fltVars, kinds, &idx0)
		return cc.attachFaultToSym(out, cc.orFaultExprs(topFltVar, dimFault)), nil
	}

	// Composite containing fixed-size `KindArray`: materialize via typed zero-initialized local struct + `if (inB)`.
	tmp := cc.fresh("hzs")
	cTy := reg.cType(s)
	if cc.target == TargetMetal {
		cc.emit("%s %s = {};", cTy, tmp)
	} else {
		cc.emit("%s %s; memset(&%s, 0, sizeof(%s));", cTy, tmp, tmp, tmp)
	}
	fltVar := cc.fresh("hzsf")
	cc.emit("%s %s = 0u;", cc.faultUintType(), fltVar)
	cc.emit("if (%s) {", inB.Expr)
	cc.indent++
	cc.pushLexicalScope()
	cc.pushHeapScope()
	innerVal, err := evalInside(cc)
	if err != nil {
		cc.popHeapScope()
		cc.popLexicalScope()
		cc.indent--
		return SymVal{}, err
	}
	var innerFaults []string
	if err := writeSymToTypedLVal(cc, tmp, innerVal, s, &innerFaults); err != nil {
		cc.popHeapScope()
		cc.popLexicalScope()
		cc.indent--
		return SymVal{}, err
	}
	if fe := cc.orFaultExprs(innerFaults...); fe != "" {
		cc.emit("%s = %s;", fltVar, fe)
	}
	cc.popAndEmitHeapScope()
	cc.popLexicalScope()
	cc.indent--
	cc.emit("}")
	out := readTypedLValToSym(cc, tmp, s)
	return cc.attachFaultToSym(out, cc.orFaultExprs(fltVar, dimFault)), nil
}

func wrapMapFreeSymWithZeroHalo(
	comp *compiler,
	reg *layCTypeReg,
	baseSym SymVal,
	s Shape,
	dimFault string,
	getInB func(cc *compiler) SymVal,
) SymVal {
	s = DefaultConcreteShape(s)
	sz, _ := LayElemLayout(s, comp.target)
	if sz == 0 || s.Kind == KindZeroCot {
		return comp.attachFaultToSym(SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, dimFault)
	}
	combStaticFault := comp.orFaultExprs(baseSym.FaultExpr, dimFault)
	switch s.Kind {
	case KindFloat, KindFloatLit, KindFloat64, KindInt, KindBool:
		sh := ScalarShape(s.Kind)
		if s.Kind == KindFloatLit {
			sh = ScalarShape(KindFloat)
		}
		leafMayFault := combStaticFault != "" || (baseSym.Lazy != nil && baseSym.Lazy.mayFault)
		out := comp.newLazyScalarSym(sh, leafMayFault, func(cc *compiler) SymVal {
			inB := getInB(cc)
			zeroSym := makeTypedZeroSym(cc, sh)
			valVar := cc.fresh("hz")
			cc.emit("%s %s = %s;", cc.cType(sh.Kind), valVar, zeroSym.Expr)
			var dynFltVar string
			if baseSym.Lazy != nil && baseSym.Lazy.mayFault {
				dynFltVar = cc.fresh("hzdf")
				cc.emit("%s %s = 0u;", cc.faultUintType(), dynFltVar)
			}
			cc.emit("if (%s) {", inB.Expr)
			cc.indent++
			cc.pushLexicalScope()
			forced := cc.forceSym(baseSym)
			cc.emit("%s = %s;", valVar, forced.Expr)
			if forced.FaultExpr != "" && forced.FaultExpr != combStaticFault {
				if dynFltVar == "" {
					// Allocate inside outer scope? Allocate before `if` when `mayFault`, or attach here:
					dynFltVar = forced.FaultExpr
				} else {
					cc.emit("%s = %s;", dynFltVar, forced.FaultExpr)
				}
			}
			cc.popLexicalScope()
			cc.indent--
			cc.emit("}")
			return SymVal{
				Kind:      sh.Kind,
				Shape:     sh,
				Expr:      valVar,
				FaultExpr: cc.orFaultExprs(combStaticFault, dynFltVar),
			}
		})
		out.FaultExpr = combStaticFault
		return out

	case KindPair:
		var lv, rv SymVal
		lSz, _ := LayElemLayout(*s.Left, comp.target)
		rSz, _ := LayElemLayout(*s.Right, comp.target)
		if lSz > 0 {
			lv = wrapMapFreeSymWithZeroHalo(comp, reg, *baseSym.Left, *s.Left, dimFault, getInB)
		} else {
			lv = comp.attachFaultToSym(SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, combStaticFault)
		}
		if rSz > 0 {
			rv = wrapMapFreeSymWithZeroHalo(comp, reg, *baseSym.Right, *s.Right, dimFault, getInB)
		} else {
			rv = comp.attachFaultToSym(SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, combStaticFault)
		}
		return SymVal{Kind: KindPair, Shape: s, FaultExpr: combStaticFault, Left: &lv, Right: &rv}

	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fSz, _ := LayElemLayout(sl, comp.target)
			if fSz > 0 {
				fields[i] = wrapMapFreeSymWithZeroHalo(comp, reg, baseSym.Fields[i], sl, dimFault, getInB)
			} else {
				fields[i] = comp.attachFaultToSym(SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, combStaticFault)
			}
		}
		return SymVal{Kind: KindShape, Shape: s, FaultExpr: combStaticFault, Fields: fields}

	case KindArray:
		elSh := *s.Elem
		srcArr := baseSym.Arr
		var wrappedConst []SymVal
		if len(srcArr.LazyConstElems) == s.ArrayLen && s.ArrayLen > 0 {
			wrappedConst = make([]SymVal, s.ArrayLen)
			for k := 0; k < s.ArrayLen; k++ {
				wrappedConst[k] = wrapMapFreeSymWithZeroHalo(comp, reg, srcArr.LazyConstElems[k], elSh, dimFault, getInB)
			}
		}
		dynCache := map[string][]scopedSymVal{}
		arr := &SymArray{
			Len:            s.ArrayLen,
			ElemShape:      elSh,
			ArrFault:       combStaticFault,
			LazyConstElems: wrappedConst,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				if len(wrappedConst) == s.ArrayLen {
					if iv, err := strconv.Atoi(idxExpr); err == nil && iv >= 0 && iv < s.ArrayLen {
						return wrappedConst[iv], nil
					}
				}
				if entries := dynCache[idxExpr]; len(entries) > 0 {
					for i := len(entries) - 1; i >= 0; i-- {
						if cc.isScopedEntryValid(entries[i]) {
							return entries[i].val, nil
						}
					}
				}
				inB := getInB(cc)
				v, err := emitGuardedZeroHaloValue(cc, reg, elSh, inB, combStaticFault, func(cc2 *compiler) (SymVal, error) {
					return srcArr.ElemAt(cc2, idxExpr)
				})
				if err != nil {
					return SymVal{}, err
				}
				dynCache[idxExpr] = append(dynCache[idxExpr], scopedSymVal{
					scopeID: cc.currentScopeID(),
					epochID: cc.currentEpochID(),
					inConst: cc.inConst,
					val:     v,
				})
				return v, nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, FaultExpr: combStaticFault, Arr: arr}
	}
	return comp.attachFaultToSym(SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, combStaticFault)
}

func projectSymAtPath(v SymVal, path []int) SymVal {
	cur := v
	for _, p := range path {
		switch cur.Kind {
		case KindPair:
			if p == 0 {
				cur = *cur.Left
			} else {
				cur = *cur.Right
			}
		case KindShape:
			cur = cur.Fields[p]
		}
	}
	return cur
}

func wrapCompositeTapThunkAsLazySym(
	comp *compiler,
	s Shape,
	dimFault string,
	mayFault bool,
	getTap func(cc *compiler) SymVal,
	path []int,
) SymVal {
	s = DefaultConcreteShape(s)
	sz, _ := LayElemLayout(s, comp.target)
	if sz == 0 || s.Kind == KindZeroCot {
		return comp.attachFaultToSym(SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, dimFault)
	}
	pathCopy := append([]int(nil), path...)
	switch s.Kind {
	case KindFloat, KindFloatLit, KindFloat64, KindInt, KindBool:
		sh := ScalarShape(s.Kind)
		if s.Kind == KindFloatLit {
			sh = ScalarShape(KindFloat)
		}
		out := comp.newLazyScalarSym(sh, mayFault || dimFault != "", func(cc *compiler) SymVal {
			tap := getTap(cc)
			lf := cc.forceSym(projectSymAtPath(tap, pathCopy))
			return cc.attachFaultToSym(lf, dimFault)
		})
		out.FaultExpr = dimFault
		return out
	case KindPair:
		lv := wrapCompositeTapThunkAsLazySym(comp, *s.Left, dimFault, mayFault, getTap, append(pathCopy, 0))
		rv := wrapCompositeTapThunkAsLazySym(comp, *s.Right, dimFault, mayFault, getTap, append(pathCopy, 1))
		return SymVal{Kind: KindPair, Shape: s, FaultExpr: dimFault, Left: &lv, Right: &rv}
	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fields[i] = wrapCompositeTapThunkAsLazySym(comp, sl, dimFault, mayFault, getTap, append(pathCopy, i))
		}
		return SymVal{Kind: KindShape, Shape: s, FaultExpr: dimFault, Fields: fields}
	case KindArray:
		elSh := *s.Elem
		sentinel := comp.newLazyScalarSym(ScalarShape(KindInt), mayFault || dimFault != "", func(cc *compiler) SymVal {
			_ = getTap(cc)
			return SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: "0", FaultExpr: dimFault}
		})
		arr := &SymArray{
			Len:           s.ArrayLen,
			ElemShape:     elSh,
			ArrFault:      dimFault,
			LazyDynLeaves: []*lazySymLeaf{sentinel.Lazy},
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				tap := getTap(cc)
				arrSym := projectSymAtPath(tap, pathCopy)
				el, err := arrSym.Arr.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				return cc.attachFaultToSym(el, dimFault), nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, FaultExpr: dimFault, Arr: arr}
	}
	return comp.attachFaultToSym(SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, dimFault)
}

func readLayViewElemSym(
	comp *compiler,
	reg *layCTypeReg,
	v *LayBufView,
	idxExpr string,
	lenExpr string,
	hostVarExpr func(hv string) string,
) (SymVal, error) {
	return readLayViewElemSymWithMap(comp, reg, v, idxExpr, lenExpr, hostVarExpr, nil, nil)
}

func readLayViewElemSymWithMap(
	comp *compiler,
	reg *layCTypeReg,
	v *LayBufView,
	idxExpr string,
	lenExpr string,
	hostVarExpr func(hv string) string,
	bufExpr func(bufID string) string,
	dimAtomExpr func(atom string) string,
) (SymVal, error) {
	bufName := func(id string) string {
		if bufExpr != nil {
			return bufExpr(id)
		}
		return id
	}

	// Pre-emit all thread-uniform `LayViewShift3D` dimension fault checks unconditionally at stage
	// entry and pre-run `PartialEvalBody` for every `LayViewMap` in `v` so `LAM_FAULT_OOB` on invalid
	// `dims` and any PE diagnostics remain 100% unconditional even when shifted taps are dead or
	// sunk inside untaken `if` branches.
	shiftInfos := map[*LayBufView]shift3DDimsInfo{}
	peCache := map[*LayBufView]*PEResult{}
	var prewalk func(cur *LayBufView, curLen string) (string, error)
	prewalk = func(cur *LayBufView, curLen string) (string, error) {
		if cur == nil {
			return "", nil
		}
		switch cur.Kind {
		case LayViewPhysical, LayViewIota:
			return "", nil
		case LayViewZip:
			lf, err := prewalk(cur.Left, curLen)
			if err != nil {
				return "", err
			}
			rf, err := prewalk(cur.Right, curLen)
			if err != nil {
				return "", err
			}
			return comp.orFaultExprs(lf, rf), nil
		case LayViewShift3D:
			info := comp.getOrEmitShift3DDims(hostVarExpr(cur.DimsHostVar), curLen)
			shiftInfos[cur] = info
			bf, err := prewalk(cur.Base, info.lenV.Expr)
			if err != nil {
				return "", err
			}
			return comp.orFaultExprs(info.dimFault, bf), nil
		case LayViewGrid2DRow:
			baseLenE := layDimShaderExprWithMap(comp, cur.Base.Dim, hostVarExpr, dimAtomExpr)
			return prewalk(cur.Base, baseLenE)
		case LayViewGrid2DCol:
			colsE := layDimShaderExprWithMap(comp, cur.ColsDim, hostVarExpr, dimAtomExpr)
			return prewalk(cur.Base, colsE)
		case LayViewMap:
			bf, err := prewalk(cur.Base, curLen)
			if err != nil {
				return "", err
			}
			inShape := DefaultConcreteShape(cur.Base.ElemShape)
			peNames, peShapes := buildPlyParamList([]string{cur.MapPar}, []Shape{inShape}, cur.MapHostCaps, cur.MapCapShapes, cur.MapBufCaps)
			retSh := DefaultConcreteShape(cur.ElemShape)
			peRes, err := PartialEvalBody(comp.corpus, cur.MapBody, false, Shape{}, peNames, peShapes, PEOptions{
				HoistInlineConstArrays:   true,
				ReturnShape:              &retSh,
				ForbidRuntimeBufferLoops: true,
			})
			if err != nil {
				return "", err
			}
			peCache[cur] = peRes
			if comp.knownConsts == nil && len(peRes.KnownConsts) > 0 {
				comp.knownConsts = map[string]Value{}
			}
			for k, kv := range peRes.KnownConsts {
				comp.knownConsts[k] = kv
			}
			return bf, nil
		default:
			return "", fmt.Errorf("unsupported LayBufView kind %v", cur.Kind)
		}
	}
	rootDimFault, err := prewalk(v, lenExpr)
	if err != nil {
		return SymVal{}, err
	}

	i3TupleSh := TupleShape([]Shape{ScalarShape(KindInt), ScalarShape(KindInt), ScalarShape(KindInt)})

	var buildLazy func(cur *LayBufView, idxFn func(cc *compiler) string, curLen string) (SymVal, error)
	buildLazy = func(cur *LayBufView, idxFn func(cc *compiler) string, curLen string) (SymVal, error) {
		switch cur.Kind {
		case LayViewPhysical:
			sz, _ := LayElemLayout(cur.ElemShape, comp.target)
			if sz == 0 {
				return SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, nil
			}
			bName := bufName(cur.BufID)
			return readLazyTypedLValToSym(comp, func(cc *compiler) string {
				return fmt.Sprintf("%s[%s]", bName, idxFn(cc))
			}, cur.ElemShape), nil

		case LayViewIota:
			return comp.newLazyScalarSym(ScalarShape(KindInt), false, func(cc *compiler) SymVal {
				return cc.letScalar(KindInt, idxFn(cc))
			}), nil

		case LayViewZip:
			lv, err := buildLazy(cur.Left, idxFn, curLen)
			if err != nil {
				return SymVal{}, err
			}
			rv, err := buildLazy(cur.Right, idxFn, curLen)
			if err != nil {
				return SymVal{}, err
			}
			zSh := PairShape(lv.Shape, rv.Shape)
			zSh.TupleArity = cur.ElemShape.TupleArity
			return SymVal{
				Kind:      KindPair,
				Shape:     zSh,
				FaultExpr: comp.orFaultExprs(lv.FaultExpr, rv.FaultExpr),
				Left:      &lv,
				Right:     &rv,
			}, nil

		case LayViewShift3D:
			info := shiftInfos[cur]
			deltaExpr := hostVarExpr(cur.DeltaHostVar)

			if cur.HaloMode == "zero" {
				type zeroHeader struct {
					scopeID int
					epochID int
					inConst bool
					inB     SymVal
					ixV     SymVal
					iyV     SymVal
					izV     SymVal
					dxV     SymVal
					dyV     SymVal
					dzV     SymVal
				}
				var hdrCache []zeroHeader
				getHdr := func(cc *compiler) zeroHeader {
					for i := len(hdrCache) - 1; i >= 0; i-- {
						h := hdrCache[i]
						if cc.isScopeAndEpochValid(h.scopeID, h.epochID, h.inConst) {
							return h
						}
					}
					coords := cc.getOrEmitShift3DCoords(info, idxFn(cc))
					deltaSym := readTypedLValToSym(cc, deltaExpr, i3TupleSh)
					dxV := cc.letScalar(KindInt, deltaSym.Left.Expr)
					dyV := cc.letScalar(KindInt, deltaSym.Right.Left.Expr)
					dzV := cc.letScalar(KindInt, deltaSym.Right.Right.Expr)
					inB := cc.letScalar(KindBool, fmt.Sprintf(
						"(%s >= -%s && %s < (%s - %s) && %s >= -%s && %s < (%s - %s) && %s >= -%s && %s < (%s - %s))",
						dxV.Expr, coords.ixV.Expr, dxV.Expr, info.nxSafe.Expr, coords.ixV.Expr,
						dyV.Expr, coords.iyV.Expr, dyV.Expr, info.nySafe.Expr, coords.iyV.Expr,
						dzV.Expr, coords.izV.Expr, dzV.Expr, info.nzSafe.Expr, coords.izV.Expr,
					))
					h := zeroHeader{
						scopeID: cc.currentScopeID(),
						epochID: cc.currentEpochID(),
						inConst: cc.inConst,
						inB:     inB,
						ixV:     coords.ixV,
						iyV:     coords.iyV,
						izV:     coords.izV,
						dxV:     dxV,
						dyV:     dyV,
						dzV:     dzV,
					}
					hdrCache = append(hdrCache, h)
					return h
				}
				getInB := func(cc *compiler) SymVal {
					return getHdr(cc).inB
				}
				getGuardedSrcIdx := memoizedScopedSymFn(func(cc *compiler) SymVal {
					h := getHdr(cc)
					return cc.letScalar(KindInt, fmt.Sprintf(
						"((((%s + %s) * %s) + (%s + %s)) * %s + (%s + %s))",
						h.ixV.Expr, h.dxV.Expr, info.nySafe.Expr, h.iyV.Expr, h.dyV.Expr, info.nzSafe.Expr, h.izV.Expr, h.dzV.Expr,
					))
				})

				if !viewTreeHasMap(cur.Base) {
					baseLazy, err := buildLazy(cur.Base, func(cc *compiler) string {
						return getGuardedSrcIdx(cc).Expr
					}, info.lenV.Expr)
					if err != nil {
						return SymVal{}, err
					}
					return wrapMapFreeSymWithZeroHalo(comp, reg, baseLazy, cur.ElemShape, info.dimFault, getInB), nil
				}

				// `cur.Base` contains an un-inlined `LayViewMap`: guard the entire `cur.Base` evaluation behind `if (inB)`
				// and expose per-leaf lazy projections so dead/branch-local mapped shifts still sink cleanly.
				// Any deferred error inside `getTap` is recorded on `cc.lazyViewErr` and surfaced by `evalBody`.
				getTap := memoizedScopedSymFn(func(cc *compiler) SymVal {
					inB := getInB(cc)
					val, err := emitGuardedZeroHaloValue(cc, reg, cur.ElemShape, inB, info.dimFault, func(cc2 *compiler) (SymVal, error) {
						return buildLazy(cur.Base, func(cc3 *compiler) string {
							return getGuardedSrcIdx(cc3).Expr
						}, info.lenV.Expr)
					})
					if err != nil {
						if cc.lazyViewErr == nil {
							cc.lazyViewErr = err
						}
						return makeTypedZeroSym(cc, cur.ElemShape)
					}
					return val
				})
				out := wrapCompositeTapThunkAsLazySym(comp, cur.ElemShape, info.dimFault, true, getTap, nil)
				return out, nil
			}

			// `#periodic`:
			getPeriodicSrcIdx := memoizedScopedSymFn(func(cc *compiler) SymVal {
				coords := cc.getOrEmitShift3DCoords(info, idxFn(cc))
				deltaSym := readTypedLValToSym(cc, deltaExpr, i3TupleSh)
				dxV := cc.letScalar(KindInt, deltaSym.Left.Expr)
				dyV := cc.letScalar(KindInt, deltaSym.Right.Left.Expr)
				dzV := cc.letScalar(KindInt, deltaSym.Right.Right.Expr)
				sxV := cc.letScalar(KindInt, fmt.Sprintf("euclid_mod_add(%s, %s, %s)", coords.ixV.Expr, dxV.Expr, info.nxSafe.Expr))
				syV := cc.letScalar(KindInt, fmt.Sprintf("euclid_mod_add(%s, %s, %s)", coords.iyV.Expr, dyV.Expr, info.nySafe.Expr))
				szV := cc.letScalar(KindInt, fmt.Sprintf("euclid_mod_add(%s, %s, %s)", coords.izV.Expr, dzV.Expr, info.nzSafe.Expr))
				return cc.letScalar(KindInt, fmt.Sprintf(
					"(((%s * %s) + %s) * %s + %s)",
					sxV.Expr, info.nySafe.Expr, syV.Expr, info.nzSafe.Expr, szV.Expr,
				))
			})
			baseVal, err := buildLazy(cur.Base, func(cc *compiler) string {
				return getPeriodicSrcIdx(cc).Expr
			}, info.lenV.Expr)
			if err != nil {
				return SymVal{}, err
			}
			return comp.attachFaultToSym(baseVal, info.dimFault), nil

		case LayViewGrid2DRow:
			colsE := layDimShaderExprWithMap(comp, cur.ColsDim, hostVarExpr, dimAtomExpr)
			baseLenE := layDimShaderExprWithMap(comp, cur.Base.Dim, hostVarExpr, dimAtomExpr)
			getRowIdx := memoizedScopedSymFn(func(cc *compiler) SymVal {
				return cc.letScalar(KindInt, fmt.Sprintf("((%s) / (%s))", idxFn(cc), colsE))
			})
			return buildLazy(cur.Base, func(cc *compiler) string { return getRowIdx(cc).Expr }, baseLenE)

		case LayViewGrid2DCol:
			colsE := layDimShaderExprWithMap(comp, cur.ColsDim, hostVarExpr, dimAtomExpr)
			getColIdx := memoizedScopedSymFn(func(cc *compiler) SymVal {
				return cc.letScalar(KindInt, fmt.Sprintf("((%s) %% (%s))", idxFn(cc), colsE))
			})
			return buildLazy(cur.Base, func(cc *compiler) string { return getColIdx(cc).Expr }, colsE)

		case LayViewMap:
			peRes := peCache[cur]
			baseSym, err := buildLazy(cur.Base, idxFn, curLen)
			if err != nil {
				return SymVal{}, err
			}
			retSh := DefaultConcreteShape(cur.ElemShape)

			savedCorpus := comp.corpus
			comp.corpus = peRes.Corpus
			savedShapes := comp.shapes
			comp.shapes = peRes.Corpus.ShapeMap()
			savedModMethods := comp.modMethods
			comp.modMethods = peRes.Corpus.ModuleMethodMap()
			savedConsts := comp.consts
			comp.consts = peRes.Corpus.ConstMap()

			env := &symEnv{vars: map[string]SymVal{cur.MapPar: baseSym}}
			for i, hc := range cur.MapHostCaps {
				env.vars[layHostCapParam(hc)] = readHostVarSym(comp, hostVarExpr(hc), hostVarExpr(hc)+"_flt", hostVarExpr(hc)+"_eflt", cur.MapCapShapes[i])
			}
			for _, bc := range cur.MapBufCaps {
				bLen := layDimShaderExprWithMap(comp, bc.Dim, hostVarExpr, dimAtomExpr)
				elSh := bc.ElemShape
				bName := bufName(bc.BufID)
				env.vars[bc.VarName] = SymVal{
					Kind:  KindArray,
					Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
					Arr: &SymArray{
						Len:       bc.Dim.Concrete,
						LenExpr:   bLen,
						ElemShape: elSh,
						ElemAt: func(cc *compiler, idx string) (SymVal, error) {
							return readGuardedLayBufElemSym(cc, reg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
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
		return SymVal{}, fmt.Errorf("unsupported LayBufView kind %v", cur.Kind)
	}

	res, err := buildLazy(v, func(_ *compiler) string { return idxExpr }, lenExpr)
	if err != nil {
		return SymVal{}, err
	}
	return comp.attachFaultToSym(res, rootDimFault), nil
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

func collectViewDimAtoms(views []*LayBufView, bufCaps []LayCapturedBuf) []string {
	seen := map[string]bool{}
	var out []string
	addDim := func(d LayDim) {
		if d.HostVar != "" || d.Concrete > 0 {
			return
		}
		for _, a := range d.Atoms {
			if _, err := strconv.Atoi(a); err == nil {
				continue
			}
			if !seen[a] {
				seen[a] = true
				out = append(out, a)
			}
		}
	}
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewShift3D:
			walk(v.Base)
		case LayViewGrid2DRow, LayViewGrid2DCol:
			addDim(v.ColsDim)
			if v.Base != nil {
				addDim(v.Base.Dim)
			}
			walk(v.Base)
		case LayViewMap:
			for _, bc := range v.MapBufCaps {
				addDim(bc.Dim)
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
	for _, bc := range bufCaps {
		addDim(bc.Dim)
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
// Shared C99 / Objective-C Host-Run Outlining & Escape Analysis Helpers
// =============================================================================

const layMinOutlinedHostRun = 4

func layCZeroInit(cTy string) string {
	if strings.HasPrefix(cTy, "lam_") {
		return "{0}"
	}
	return "0"
}

// computeLayEscapingHostVars marks every host variable that must live in the top-level kernel
// function frame (ABI inputs/outputs, dims, non-host stage captures/slots, short `<4` host runs,
// or variables read in an outlined host run before being defined in that run).
func computeLayEscapingHostVars(plan *LayKernelPlan) map[string]bool {
	return computeLayEscapingHostVarsWithMinRun(plan, layMinOutlinedHostRun)
}

func computeLayEscapingHostVarsWithMinRun(plan *LayKernelPlan, minRun int) map[string]bool {
	escapingHostVar := map[string]bool{}
	markEsc := func(hv string) {
		if hv != "" {
			escapingHostVar[hv] = true
		}
	}
	for _, in := range plan.Inputs {
		if !in.IsBuf {
			markEsc(in.Name)
		}
	}
	for _, dp := range plan.DimParams {
		if hv, ok := plan.DimHostVars[dp]; ok {
			markEsc(hv)
		}
	}
	var markResultHostVars func(v LayVal)
	markResultHostVars = func(v LayVal) {
		switch v.Kind {
		case LayValHost:
			markEsc(v.HostVar)
		case LayValPair:
			markResultHostVars(*v.Left)
			markResultHostVars(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				markResultHostVars(f)
			}
		}
	}
	markResultHostVars(plan.Result)

	var scan func(stmts []LayStmt)
	scan = func(stmts []LayStmt) {
		for i := 0; i < len(stmts); {
			if stmts[i].Kind == LayStmtHost {
				j := i + 1
				for j < len(stmts) && stmts[j].Kind == LayStmtHost {
					j++
				}
				if j-i >= minRun {
					definedInRun := make(map[string]bool, j-i)
					for k := i; k < j; k++ {
						st := stmts[k]
						for _, hv := range st.HostInVars {
							if !definedInRun[hv] {
								markEsc(hv)
							}
						}
						for _, bc := range st.HostBufCaps {
							if bc.Dim.HostVar != "" && !definedInRun[bc.Dim.HostVar] {
								markEsc(bc.Dim.HostVar)
							}
						}
						definedInRun[st.OutHostVar] = true
					}
				} else {
					for k := i; k < j; k++ {
						st := stmts[k]
						markEsc(st.OutHostVar)
						for _, hv := range st.HostInVars {
							markEsc(hv)
						}
						for _, bc := range st.HostBufCaps {
							markEsc(bc.Dim.HostVar)
						}
					}
				}
				i = j
				continue
			}
			st := stmts[i]
			i++
			markEsc(st.OutHostVar)
			markEsc(st.InitHostVar)
			markEsc(st.CondHostVar)
			markEsc(st.KrylovTolHostVar)
			markEsc(st.KrylovMaxItersHostVar)
			markEsc(st.ConvTolHostVar)
			markEsc(st.ConvMaxItersHostVar)
			markEsc(st.ConvResHostVar)
			markEsc(st.EvolveStepsHostVar)
			markEsc(st.OutDim.HostVar)
			markEsc(st.LuDim.HostVar)
			markEsc(st.KrylovDim.HostVar)
			var views []*LayBufView
			if st.SrcView != nil {
				views = append(views, st.SrcView)
			}
			if st.OuterView != nil {
				views = append(views, st.OuterView)
			}
			if st.InnerView != nil {
				views = append(views, st.InnerView)
			}
			views = append(views, st.Views...)
			for _, hv := range collectViewHostVars(views, st.HostCaps) {
				markEsc(hv)
			}
			for _, bc := range st.BufCaps {
				markEsc(bc.Dim.HostVar)
			}
			for _, bs := range st.BranchSlots {
				if bs.IsBuf {
					markEsc(bs.Dim.HostVar)
				} else {
					markEsc(bs.OutID)
					markEsc(bs.ThenID)
					markEsc(bs.ElseID)
				}
			}
			markConvSlots := func(slots []LayConvergeSlot) {
				for _, sl := range slots {
					if sl.IsBuf {
						markEsc(sl.Dim.HostVar)
					} else {
						markEsc(sl.InitID)
						markEsc(sl.InID)
						markEsc(sl.NextID)
						markEsc(sl.OutID)
					}
				}
			}
			markConvSlots(st.ConvSlots)
			markConvSlots(st.EvolveSlots)
			markConvSlots(st.EvolveBwdCotSlots)
			markConvSlots(st.EvolveBwdOuterSlots)
			scan(st.ThenStmts)
			scan(st.ElseStmts)
			scan(st.KrylovOpStmts)
			scan(st.KrylovPreStmts)
			scan(st.convAllStepStmts())
			scan(st.EvolveStepStmts)
			scan(st.EvolveBwdStepStmts)
		}
	}
	scan(plan.Stmts)
	return escapingHostVar
}

type layHostRunOutliner struct {
	plan            *LayKernelPlan
	target          Target
	reg             *layCTypeReg
	fnName          string
	escapingHostVar map[string]bool
	bufArgExpr      func(bid, cTy string) string
	stageCounter    *int
	stageDedup      map[string]string
	helpers         *[]string
	seenConstDecl   map[string]bool
	fileConstDecls  *[]string
	usesDF64        *bool
	usesDD64        *bool
}

func (o *layHostRunOutliner) emitRun(run []LayStmt, indent int, emitLine func(int, string, ...any)) error {
	const placeholder = "__LAM_HRUN__"
	dimMap := map[string]string{}
	bufMap := map[string]string{}
	hvMap := map[string]string{}
	var params []string
	var callArgs []string
	var localDecls []string
	type outWriteback struct {
		localName string
		paramBase string
		sh        Shape
	}
	var writebacks []outWriteback
	defined := map[string]bool{}
	seenIn := map[string]bool{}
	seenOut := map[string]bool{}
	dimIdx, bufIdx, inIdx, outIdxC, locIdx := 0, 0, 0, 0, 0

	addDimAtom := func(d LayDim) {
		if d.HostVar != "" || d.Concrete > 0 {
			return
		}
		for _, a := range d.Atoms {
			if _, err := strconv.Atoi(a); err == nil {
				continue
			}
			if _, ok := dimMap[a]; !ok {
				cn := fmt.Sprintf("_d%d", dimIdx)
				dimIdx++
				dimMap[a] = cn
				params = append(params, "int32_t "+cn)
				callArgs = append(callArgs, "dim_"+sanitizeABIIdent(a))
			}
		}
	}
	addBuf := func(bid string) {
		if _, ok := bufMap[bid]; ok {
			return
		}
		meta := o.plan.Bufs[bid]
		if sz, _ := LayElemLayout(meta.ElemShape, o.target); sz > 0 {
			cn := fmt.Sprintf("_ib%d", bufIdx)
			bufIdx++
			bufMap[bid] = cn
			cTy := o.reg.cType(meta.ElemShape)
			params = append(params, fmt.Sprintf("const %s* %s", cTy, cn))
			if o.bufArgExpr != nil {
				callArgs = append(callArgs, o.bufArgExpr(bid, cTy))
			} else {
				callArgs = append(callArgs, bid)
			}
		}
	}
	addInHV := func(hv string) {
		if hv == "" || defined[hv] || seenIn[hv] {
			return
		}
		seenIn[hv] = true
		cn := fmt.Sprintf("_hi%d", inIdx)
		inIdx++
		hvMap[hv] = cn
		shC := DefaultConcreteShape(o.plan.HostShapes[hv])
		if sz, _ := LayElemLayout(shC, o.target); sz > 0 {
			params = append(params, fmt.Sprintf("%s %s", o.reg.cType(shC), cn))
			callArgs = append(callArgs, hv)
		}
		params = append(params, fmt.Sprintf("uint32_t %s_flt", cn))
		callArgs = append(callArgs, hv+"_flt")
		if isCompositeHostFaultShape(shC) {
			params = append(params, fmt.Sprintf("%s %s_eflt", o.reg.faultType(shC), cn))
			callArgs = append(callArgs, hv+"_eflt")
		}
	}
	addDefHV := func(hv string) {
		if hv == "" {
			return
		}
		defined[hv] = true
		shC := DefaultConcreteShape(o.plan.HostShapes[hv])
		sz, _ := LayElemLayout(shC, o.target)
		isComp := isCompositeHostFaultShape(shC)
		if o.escapingHostVar[hv] {
			if seenOut[hv] {
				return
			}
			seenOut[hv] = true
			pBase := fmt.Sprintf("_ho%d", outIdxC)
			outIdxC++
			localName, alreadyMapped := hvMap[hv]
			if !alreadyMapped {
				localName = pBase
				hvMap[hv] = localName
				var dl strings.Builder
				if sz > 0 {
					cTy := o.reg.cType(shC)
					fmt.Fprintf(&dl, "%s %s = %s; ", cTy, localName, layCZeroInit(cTy))
				}
				fmt.Fprintf(&dl, "uint32_t %s_flt = 0u;", localName)
				if isComp {
					fmt.Fprintf(&dl, " %s %s_eflt = {0};", o.reg.faultType(shC), localName)
				}
				localDecls = append(localDecls, dl.String())
			}
			if sz > 0 {
				params = append(params, fmt.Sprintf("%s* %s_p", o.reg.cType(shC), pBase))
				callArgs = append(callArgs, "&"+hv)
			}
			params = append(params, fmt.Sprintf("uint32_t* %s_flt_p", pBase))
			callArgs = append(callArgs, "&"+hv+"_flt")
			if isComp {
				params = append(params, fmt.Sprintf("%s* %s_eflt_p", o.reg.faultType(shC), pBase))
				callArgs = append(callArgs, "&"+hv+"_eflt")
			}
			writebacks = append(writebacks, outWriteback{localName: localName, paramBase: pBase, sh: shC})
		} else if _, ok := hvMap[hv]; !ok {
			cn := fmt.Sprintf("_hl%d", locIdx)
			locIdx++
			hvMap[hv] = cn
			var dl strings.Builder
			if sz > 0 {
				cTy := o.reg.cType(shC)
				fmt.Fprintf(&dl, "%s %s = %s; ", cTy, cn, layCZeroInit(cTy))
			}
			fmt.Fprintf(&dl, "uint32_t %s_flt = 0u;", cn)
			if isComp {
				fmt.Fprintf(&dl, " %s %s_eflt = {0};", o.reg.faultType(shC), cn)
			}
			localDecls = append(localDecls, dl.String())
		}
	}

	for _, st := range run {
		for _, hv := range st.HostInVars {
			addInHV(hv)
		}
		for _, bc := range st.HostBufCaps {
			addDimAtom(bc.Dim)
			if bc.Dim.HostVar != "" {
				addInHV(bc.Dim.HostVar)
			}
			addBuf(bc.BufID)
		}
		addDefHV(st.OutHostVar)
	}

	hvExpr := func(hv string) string {
		if cn, ok := hvMap[hv]; ok {
			return cn
		}
		return hv
	}
	bufExpr := func(bid string) string {
		if cn, ok := bufMap[bid]; ok {
			return cn
		}
		return bid
	}
	dimExpr := func(a string) string {
		if cn, ok := dimMap[a]; ok {
			return cn
		}
		return "dim_" + sanitizeABIIdent(a)
	}

	var runFileConstDecls []string
	var runBodyLines []string
	for idx, st := range run {
		peNames := append([]string(nil), st.HostInVars...)
		peShapes := make([]Shape, len(st.HostInShapes))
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
		peRes, err := PartialEvalBody(o.plan.Corpus, ast.Body{Result: st.HostExpr}, false, Shape{}, peNames, peShapes, PEOptions{
			HoistInlineConstArrays:   true,
			ReturnShape:              &outConcrete,
			ForbidRuntimeBufferLoops: true,
		})
		if err != nil {
			return err
		}
		comp := newCompiler(peRes.Corpus, o.target)
		comp.fnName = fmt.Sprintf("%s_s%d", placeholder, idx)
		comp.knownConsts = peRes.KnownConsts
		env := &symEnv{vars: make(map[string]SymVal, len(st.HostInVars)+len(st.HostBufCaps))}
		for i, hv := range st.HostInVars {
			ch := hvExpr(hv)
			env.vars[hv] = readHostVarSym(comp, ch, ch+"_flt", ch+"_eflt", peShapes[i])
		}
		for _, bc := range st.HostBufCaps {
			bLen := layDimShaderExprWithMap(comp, bc.Dim, hvExpr, dimExpr)
			elSh := bc.ElemShape
			bName := bufExpr(bc.BufID)
			env.vars[bc.VarName] = SymVal{
				Kind:  KindArray,
				Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
				Arr: &SymArray{
					Len:       bc.Dim.Concrete,
					LenExpr:   bLen,
					ElemShape: elSh,
					ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
						return readGuardedLayBufElemSym(cc, o.reg, fmt.Sprintf("%s[%s]", bName, idxExpr), bLen, elSh), nil
					},
				},
			}
		}
		resSym, err := comp.evalBody(peRes.Body, env)
		if err != nil {
			return err
		}
		outC := hvExpr(st.OutHostVar)
		if err := writeHostVarSym(comp, outC, outC+"_flt", outC+"_eflt", resSym, outConcrete); err != nil {
			return err
		}
		if comp.usesDF64 || comp.hasHoistedDF64 {
			if o.usesDF64 != nil {
				*o.usesDF64 = true
			}
		}
		if comp.usesDD64 {
			if o.usesDD64 != nil {
				*o.usesDD64 = true
			}
		}
		runFileConstDecls = append(runFileConstDecls, comp.fileConstDecls...)
		runBodyLines = append(runBodyLines, "    {")
		for _, cl := range comp.constLines {
			runBodyLines = append(runBodyLines, "        "+strings.TrimSpace(cl))
		}
		for _, ln := range comp.lines {
			runBodyLines = append(runBodyLines, "        "+strings.TrimLeft(ln, " "))
		}
		for i := len(comp.heapScopes[0]) - 1; i >= 0; i-- {
			runBodyLines = append(runBodyLines, fmt.Sprintf("        free(%s);", comp.heapScopes[0][i]))
		}
		runBodyLines = append(runBodyLines, "    }")
	}
	for _, wb := range writebacks {
		sz, _ := LayElemLayout(wb.sh, o.target)
		if sz > 0 {
			runBodyLines = append(runBodyLines, fmt.Sprintf("    *%s_p = %s;", wb.paramBase, wb.localName))
		}
		runBodyLines = append(runBodyLines, fmt.Sprintf("    *%s_flt_p = %s_flt;", wb.paramBase, wb.localName))
		if isCompositeHostFaultShape(wb.sh) {
			runBodyLines = append(runBodyLines, fmt.Sprintf("    *%s_eflt_p = %s_eflt;", wb.paramBase, wb.localName))
		}
	}

	var keyBuf strings.Builder
	keyBuf.WriteString("HRUN:")
	keyBuf.WriteString(strings.Join(params, ","))
	keyBuf.WriteString("\n--CONSTS--\n")
	for _, d := range runFileConstDecls {
		keyBuf.WriteString(d)
		keyBuf.WriteByte('\n')
	}
	keyBuf.WriteString("--DECLS--\n")
	for _, dl := range localDecls {
		keyBuf.WriteString(dl)
		keyBuf.WriteByte('\n')
	}
	keyBuf.WriteString("--BODY--\n")
	for _, ln := range runBodyLines {
		keyBuf.WriteString(ln)
		keyBuf.WriteByte('\n')
	}
	sum := sha256.Sum256([]byte(keyBuf.String()))
	key := hex.EncodeToString(sum[:])
	helperName, ok := o.stageDedup[key]
	if !ok {
		*o.stageCounter++
		helperName = fmt.Sprintf("%s_hrun_%d", o.fnName, *o.stageCounter)
		for _, d := range runFileConstDecls {
			rd := strings.ReplaceAll(d, placeholder, helperName)
			if !o.seenConstDecl[rd] {
				o.seenConstDecl[rd] = true
				*o.fileConstDecls = append(*o.fileConstDecls, rd)
			}
		}
		var fnBuf strings.Builder
		paramSig := strings.Join(params, ", ")
		if paramSig == "" {
			paramSig = "void"
		}
		fmt.Fprintf(&fnBuf, "LAM_NOINLINE static void %s(%s) {\n", helperName, paramSig)
		for _, dl := range localDecls {
			fnBuf.WriteString("    " + dl + "\n")
		}
		for _, ln := range runBodyLines {
			fnBuf.WriteString(strings.ReplaceAll(ln, placeholder, helperName) + "\n")
		}
		fnBuf.WriteString("}")
		*o.helpers = append(*o.helpers, fnBuf.String())
		o.stageDedup[key] = helperName
	}
	emitLine(indent, "%s(%s);", helperName, strings.Join(callArgs, ", "))
	return nil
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
	usesScatter := false
	usesParFor := false
	stageCounter := 0
	var stageHelpers []string
	stageDedup := map[string]string{}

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

	type stageOutBufSpec struct {
		cType   string
		argExpr string
	}
	type stageSingleSpec struct {
		cType string
		arg   string
	}
	type stageHVSpec struct {
		valType  string
		hasVal   bool
		efltType string
		hasEflt  bool
		hvArg    string
	}
	type stageParamPlan struct {
		nArg    string
		dSpecs  []stageSingleSpec
		ibSpecs []stageSingleSpec
		hSpecs  []stageHVSpec
		obSpecs []stageOutBufSpec
		hvExpr  func(string) string
		bufExpr func(string) string
		dimExpr func(string) string
	}

	buildStageCParams := func(
		views []*LayBufView,
		hostCaps []string,
		bufCaps []LayCapturedBuf,
		outSpecs []stageOutBufSpec,
		nArgExpr string,
	) *stageParamPlan {
		sp := &stageParamPlan{
			nArg:    fmt.Sprintf("(int32_t)(%s)", nArgExpr),
			obSpecs: outSpecs,
		}

		dimAtoms := collectViewDimAtoms(views, bufCaps)
		dimMap := make(map[string]string, len(dimAtoms))
		for i, a := range dimAtoms {
			cn := fmt.Sprintf("_d%d", i)
			dimMap[a] = cn
			sp.dSpecs = append(sp.dSpecs, stageSingleSpec{cType: "int32_t", arg: "dim_" + sanitizeABIIdent(a)})
		}

		physBufs := collectViewPhysBufs(views, bufCaps)
		bufMap := make(map[string]string, len(physBufs))
		for _, bid := range physBufs {
			meta := plan.Bufs[bid]
			if sz, _ := LayElemLayout(meta.ElemShape, target); sz > 0 {
				cn := fmt.Sprintf("_ib%d", len(sp.ibSpecs))
				bufMap[bid] = cn
				sp.ibSpecs = append(sp.ibSpecs, stageSingleSpec{cType: fmt.Sprintf("const %s*", reg.cType(meta.ElemShape)), arg: bid})
			}
		}

		hostVars := collectViewHostVars(views, hostCaps)
		seenHV := make(map[string]bool, len(hostVars))
		for _, hv := range hostVars {
			seenHV[hv] = true
		}
		for _, bc := range bufCaps {
			if bc.Dim.HostVar != "" && !seenHV[bc.Dim.HostVar] {
				seenHV[bc.Dim.HostVar] = true
				hostVars = append(hostVars, bc.Dim.HostVar)
			}
		}
		hvMap := make(map[string]string, len(hostVars))
		for i, hv := range hostVars {
			cn := fmt.Sprintf("_h%d", i)
			hvMap[hv] = cn
			shC := DefaultConcreteShape(plan.HostShapes[hv])
			sz, _ := LayElemLayout(shC, target)
			hsp := stageHVSpec{hvArg: hv}
			if sz > 0 {
				hsp.hasVal = true
				hsp.valType = reg.cType(shC)
			}
			if isCompositeHostFaultShape(shC) {
				hsp.hasEflt = true
				hsp.efltType = reg.faultType(shC)
			}
			sp.hSpecs = append(sp.hSpecs, hsp)
		}

		sp.hvExpr = func(hv string) string {
			if cn, ok := hvMap[hv]; ok {
				return cn
			}
			return hv
		}
		sp.bufExpr = func(bid string) string {
			if cn, ok := bufMap[bid]; ok {
				return cn
			}
			return bid
		}
		sp.dimExpr = func(a string) string {
			if cn, ok := dimMap[a]; ok {
				return cn
			}
			return "dim_" + sanitizeABIIdent(a)
		}
		return sp
	}

	// Track SSA host variables whose values are compile-time constants (e.g. shift3d deltas
	// `(1, 0, 0)`, scalar literals) so outlined parallel stage workers embed them as `const`
	// locals instead of ctx-struct fields, preserving clang constant folding in every thread.
	hostDefCount := map[string]int{}
	mutatedHostVars := map[string]bool{}
	for _, in := range plan.Inputs {
		if !in.IsBuf {
			mutatedHostVars[in.Name] = true
		}
	}
	for _, hv := range plan.DimHostVars {
		mutatedHostVars[hv] = true
	}
	var scanHostDefs func(stmts []LayStmt)
	scanHostDefs = func(stmts []LayStmt) {
		for _, st := range stmts {
			switch st.Kind {
			case LayStmtHost:
				hostDefCount[st.OutHostVar]++
			case LayStmtInject:
				mutatedHostVars[st.OutHostVar] = true
			case LayStmtIf:
				for _, bs := range st.BranchSlots {
					if !bs.IsBuf {
						mutatedHostVars[bs.OutID] = true
					}
				}
				scanHostDefs(st.ThenStmts)
				scanHostDefs(st.ElseStmts)
			case LayStmtKrylov:
				scanHostDefs(st.KrylovOpStmts)
				scanHostDefs(st.KrylovPreStmts)
			case LayStmtConverge:
				for _, sl := range st.ConvSlots {
					if !sl.IsBuf {
						mutatedHostVars[sl.InID] = true
						mutatedHostVars[sl.OutID] = true
					}
				}
				scanHostDefs(st.convAllStepStmts())
			case LayStmtEvolve:
				for _, sl := range st.EvolveSlots {
					if !sl.IsBuf {
						mutatedHostVars[sl.InID] = true
						mutatedHostVars[sl.OutID] = true
					}
				}
				scanHostDefs(st.EvolveStepStmts)
			case LayStmtEvolveBwd:
				for _, sl := range st.EvolveSlots {
					if !sl.IsBuf {
						mutatedHostVars[sl.InID] = true
						mutatedHostVars[sl.OutID] = true
					}
				}
				for _, sl := range st.EvolveBwdCotSlots {
					if !sl.IsBuf {
						mutatedHostVars[sl.InID] = true
						mutatedHostVars[sl.OutID] = true
					}
				}
				for _, sl := range st.EvolveBwdOuterSlots {
					if !sl.IsBuf {
						mutatedHostVars[sl.OutID] = true
					}
				}
				scanHostDefs(st.EvolveStepStmts)
				scanHostDefs(st.EvolveBwdStepStmts)
			}
		}
	}
	scanHostDefs(plan.Stmts)
	constHostVals := map[string]Value{}
	tryRecordConstHost := func(st LayStmt) {
		outConcrete := DefaultConcreteShape(st.OutHostShape)
		if len(st.HostBufCaps) != 0 || hostDefCount[st.OutHostVar] != 1 || mutatedHostVars[st.OutHostVar] || !isFoldableConstHostShape(outConcrete, target) {
			return
		}
		for _, hv := range st.HostInVars {
			if _, ok := constHostVals[hv]; !ok {
				return
			}
		}
		peShapes := make([]Shape, len(st.HostInShapes))
		for i, s := range st.HostInShapes {
			peShapes[i] = DefaultConcreteShape(s)
		}
		peRes, peErr := PartialEvalBody(plan.Corpus, ast.Body{Result: st.HostExpr}, false, Shape{}, append([]string(nil), st.HostInVars...), peShapes, PEOptions{
			HoistInlineConstArrays:   true,
			ReturnShape:              &outConcrete,
			ForbidRuntimeBufferLoops: true,
		})
		if peErr != nil {
			return
		}
		subVM := NewVM(peRes.Corpus)
		subVM.peKnownConsts = peRes.KnownConsts
		for k, kv := range peRes.KnownConsts {
			subVM.ConstCache[k] = kv
		}
		vEnv := &vmEnv{vars: make(map[string]Value, len(st.HostInVars))}
		for _, hv := range st.HostInVars {
			vEnv.vars[hv] = constHostVals[hv]
		}
		if cv, cErr := subVM.EvalBody(peRes.Body, vEnv); cErr == nil {
			if _, okFmt := formatConstHostValC(cv, outConcrete, target); okFmt {
				constHostVals[st.OutHostVar] = cv
			}
		}
	}

	registerOutlinedStage := func(kindTag string, sp *stageParamPlan, comp *compiler) (string, []string) {
		if comp.usesDF64 || comp.hasHoistedDF64 {
			usesDF64 = true
		}
		if comp.usesDD64 {
			usesDD64 = true
		}

		// Canonicalize `_d`, `_ib`, `_h` parameter indices into first-use order inside the generated body
		// so stages with identical logic but permuted host/buffer capture orders deduplicate identically.
		dOldToNew := map[int]int{}
		ibOldToNew := map[int]int{}
		hOldToNew := map[int]int{}
		var dOrder, ibOrder, hOrder []int
		scanLine := func(ln string) {
			matches := reStageParamTok.FindAllStringSubmatch(ln, -1)
			for _, m := range matches {
				idx, _ := strconv.Atoi(m[2])
				switch m[1] {
				case "_d":
					if idx < len(sp.dSpecs) {
						if _, ok := dOldToNew[idx]; !ok {
							dOldToNew[idx] = len(dOrder)
							dOrder = append(dOrder, idx)
						}
					}
				case "_ib":
					if idx < len(sp.ibSpecs) {
						if _, ok := ibOldToNew[idx]; !ok {
							ibOldToNew[idx] = len(ibOrder)
							ibOrder = append(ibOrder, idx)
						}
					}
				case "_h":
					if idx < len(sp.hSpecs) {
						if _, ok := hOldToNew[idx]; !ok {
							hOldToNew[idx] = len(hOrder)
							hOrder = append(hOrder, idx)
						}
					}
				}
			}
		}
		for _, cl := range comp.constLines {
			scanLine(cl)
		}
		for _, ln := range comp.lines {
			scanLine(ln)
		}
		rewriteLine := func(ln string) string {
			return reStageParamTok.ReplaceAllStringFunc(ln, func(tok string) string {
				m := reStageParamTok.FindStringSubmatch(tok)
				if m == nil {
					return tok
				}
				idx, _ := strconv.Atoi(m[2])
				switch m[1] {
				case "_d":
					if nIdx, ok := dOldToNew[idx]; ok {
						return fmt.Sprintf("_d%d%s", nIdx, m[3])
					}
				case "_ib":
					if nIdx, ok := ibOldToNew[idx]; ok {
						return fmt.Sprintf("_ib%d%s", nIdx, m[3])
					}
				case "_h":
					if nIdx, ok := hOldToNew[idx]; ok {
						return fmt.Sprintf("_h%d%s", nIdx, m[3])
					}
				}
				return tok
			})
		}
		for i, cl := range comp.constLines {
			comp.constLines[i] = rewriteLine(cl)
		}
		for i, ln := range comp.lines {
			comp.lines[i] = rewriteLine(ln)
		}

		params := []string{"int32_t _n"}
		callArgs := []string{sp.nArg}
		var constLocalDecls []string
		isConstH := make([]bool, len(hOrder))
		for newIdx, oldIdx := range dOrder {
			ds := sp.dSpecs[oldIdx]
			params = append(params, fmt.Sprintf("%s _d%d", ds.cType, newIdx))
			callArgs = append(callArgs, ds.arg)
		}
		for newIdx, oldIdx := range ibOrder {
			ibs := sp.ibSpecs[oldIdx]
			params = append(params, fmt.Sprintf("%s _ib%d", ibs.cType, newIdx))
			callArgs = append(callArgs, ibs.arg)
		}
		for newIdx, oldIdx := range hOrder {
			hs := sp.hSpecs[oldIdx]
			if cv, hasConst := constHostVals[hs.hvArg]; hasConst {
				if sh, okSh := plan.HostShapes[hs.hvArg]; okSh {
					if cInit, okInit := formatConstHostValC(cv, DefaultConcreteShape(sh), target); okInit {
						isConstH[newIdx] = true
						if hs.hasVal {
							constLocalDecls = append(constLocalDecls, fmt.Sprintf("const %s _h%d = %s; (void)_h%d;", hs.valType, newIdx, cInit, newIdx))
						}
						constLocalDecls = append(constLocalDecls, fmt.Sprintf("const uint32_t _h%d_flt = 0u; (void)_h%d_flt;", newIdx, newIdx))
						if hs.hasEflt {
							constLocalDecls = append(constLocalDecls, fmt.Sprintf("const %s _h%d_eflt = {0}; (void)_h%d_eflt;", hs.efltType, newIdx, newIdx))
						}
						continue
					}
				}
			}
			if hs.hasVal {
				params = append(params, fmt.Sprintf("%s _h%d", hs.valType, newIdx))
				callArgs = append(callArgs, hs.hvArg)
			}
			params = append(params, fmt.Sprintf("uint32_t _h%d_flt", newIdx))
			callArgs = append(callArgs, hs.hvArg+"_flt")
			if hs.hasEflt {
				params = append(params, fmt.Sprintf("%s _h%d_eflt", hs.efltType, newIdx))
				callArgs = append(callArgs, hs.hvArg+"_eflt")
			}
		}
		for j, os := range sp.obSpecs {
			params = append(params, fmt.Sprintf("%s* _ob%d", os.cType, j))
			callArgs = append(callArgs, os.argExpr)
		}
		params = append(params, "uint32_t* fault_bits")
		callArgs = append(callArgs, "fault_bits")

		const placeholder = "__LAM_STAGE__"
		var keyBuf strings.Builder
		keyBuf.WriteString(strings.Join(params, ","))
		keyBuf.WriteString("\n--CONST_LOCALS--\n")
		for _, cd := range constLocalDecls {
			keyBuf.WriteString(cd)
			keyBuf.WriteByte('\n')
		}
		keyBuf.WriteString("--CONSTS--\n")
		for _, d := range comp.fileConstDecls {
			keyBuf.WriteString(d)
			keyBuf.WriteByte('\n')
		}
		keyBuf.WriteString("--CL--\n")
		for _, cl := range comp.constLines {
			keyBuf.WriteString(strings.TrimSpace(cl))
			keyBuf.WriteByte('\n')
		}
		keyBuf.WriteString("--BODY--\n")
		for _, ln := range comp.lines {
			keyBuf.WriteString(strings.TrimLeft(ln, " "))
			keyBuf.WriteByte('\n')
		}
		sum := sha256.Sum256([]byte(keyBuf.String()))
		key := hex.EncodeToString(sum[:])
		if existing, ok := stageDedup[key]; ok {
			return existing, callArgs
		}
		stageCounter++
		helperName := fmt.Sprintf("%s_%s_%d", fnName, kindTag, stageCounter)
		for i, d := range comp.fileConstDecls {
			comp.fileConstDecls[i] = strings.ReplaceAll(d, placeholder, helperName)
		}
		addConstDecls(comp)
		usesParFor = true

		type parCtxParam struct {
			name   string
			decl   string
			unpack string
		}
		var ctxParams []parCtxParam
		for newIdx, oldIdx := range dOrder {
			ds := sp.dSpecs[oldIdx]
			nm := fmt.Sprintf("_d%d", newIdx)
			ctxParams = append(ctxParams, parCtxParam{
				name:   nm,
				decl:   fmt.Sprintf("%s %s;", ds.cType, nm),
				unpack: fmt.Sprintf("const %s %s = _c->%s; (void)%s;", ds.cType, nm, nm, nm),
			})
		}
		for newIdx, oldIdx := range ibOrder {
			ibs := sp.ibSpecs[oldIdx]
			nm := fmt.Sprintf("_ib%d", newIdx)
			ctxParams = append(ctxParams, parCtxParam{
				name:   nm,
				decl:   fmt.Sprintf("%s %s;", ibs.cType, nm),
				unpack: fmt.Sprintf("%s %s = _c->%s; (void)%s;", ibs.cType, nm, nm, nm),
			})
		}
		for newIdx, oldIdx := range hOrder {
			if isConstH[newIdx] {
				continue
			}
			hs := sp.hSpecs[oldIdx]
			if hs.hasVal {
				nm := fmt.Sprintf("_h%d", newIdx)
				ctxParams = append(ctxParams, parCtxParam{
					name:   nm,
					decl:   fmt.Sprintf("%s %s;", hs.valType, nm),
					unpack: fmt.Sprintf("const %s %s = _c->%s; (void)%s;", hs.valType, nm, nm, nm),
				})
			}
			fnm := fmt.Sprintf("_h%d_flt", newIdx)
			ctxParams = append(ctxParams, parCtxParam{
				name:   fnm,
				decl:   fmt.Sprintf("uint32_t %s;", fnm),
				unpack: fmt.Sprintf("const uint32_t %s = _c->%s; (void)%s;", fnm, fnm, fnm),
			})
			if hs.hasEflt {
				enm := fmt.Sprintf("_h%d_eflt", newIdx)
				ctxParams = append(ctxParams, parCtxParam{
					name:   enm,
					decl:   fmt.Sprintf("%s %s;", hs.efltType, enm),
					unpack: fmt.Sprintf("const %s %s = _c->%s; (void)%s;", hs.efltType, enm, enm, enm),
				})
			}
		}
		for j, os := range sp.obSpecs {
			nm := fmt.Sprintf("_ob%d", j)
			ctxParams = append(ctxParams, parCtxParam{
				name:   nm,
				decl:   fmt.Sprintf("%s* %s;", os.cType, nm),
				unpack: fmt.Sprintf("%s* restrict %s = _c->%s; (void)%s;", os.cType, nm, nm, nm),
			})
		}
		ctxParams = append(ctxParams,
			parCtxParam{
				name:   "_n",
				decl:   "int32_t _n;",
				unpack: "const int32_t _n = _c->_n; (void)_n;",
			},
			parCtxParam{
				name:   "fault_bits",
				decl:   "uint32_t* fault_bits;",
				unpack: "uint32_t* fault_bits = _c->fault_bits; (void)fault_bits;",
			},
		)

		ctxType := helperName + "_pctx_t"
		workFn := helperName + "_work"
		var fnBuf strings.Builder
		fmt.Fprintf(&fnBuf, "typedef struct {\n")
		for _, cp := range ctxParams {
			fmt.Fprintf(&fnBuf, "    %s\n", cp.decl)
		}
		fmt.Fprintf(&fnBuf, "} %s;\n\n", ctxType)
		fmt.Fprintf(&fnBuf, "static void %s(void* _vctx, int32_t _start, int32_t _end) {\n", workFn)
		fmt.Fprintf(&fnBuf, "    const %s* _c = (const %s*)_vctx;\n", ctxType, ctxType)
		for _, cp := range ctxParams {
			fmt.Fprintf(&fnBuf, "    %s\n", cp.unpack)
		}
		for _, cd := range constLocalDecls {
			fmt.Fprintf(&fnBuf, "    %s\n", cd)
		}
		for _, cl := range comp.constLines {
			fnBuf.WriteString("    " + strings.ReplaceAll(strings.TrimSpace(cl), placeholder, helperName) + "\n")
		}
		fnBuf.WriteString("    uint32_t _chunk_flt = 0u;\n")
		fnBuf.WriteString("    for (int _gid = _start; _gid < _end; _gid++) {\n")
		for _, ln := range comp.lines {
			fnBuf.WriteString("        " + strings.ReplaceAll(strings.TrimLeft(ln, " "), placeholder, helperName) + "\n")
		}
		fnBuf.WriteString("    }\n")
		fnBuf.WriteString("    if (__builtin_expect(_chunk_flt != 0u, 0) && fault_bits != NULL) {\n")
		fnBuf.WriteString("        __atomic_fetch_or(fault_bits, _chunk_flt, __ATOMIC_RELAXED);\n")
		fnBuf.WriteString("    }\n}\n\n")
		var ctxInits []string
		for _, cp := range ctxParams {
			ctxInits = append(ctxInits, cp.name)
		}
		fmt.Fprintf(&fnBuf, "LAM_NOINLINE static void %s(%s) {\n", helperName, strings.Join(params, ", "))
		fmt.Fprintf(&fnBuf, "    %s _pctx = { %s };\n", ctxType, strings.Join(ctxInits, ", "))
		fmt.Fprintf(&fnBuf, "    lam_par_for(_n, 4096, 2048, %s, &_pctx);\n}", workFn)
		stageHelpers = append(stageHelpers, fnBuf.String())
		stageDedup[key] = helperName
		return helperName, callArgs
	}

	escapingHostVar := computeLayEscapingHostVars(plan)

	// Emit C body lines recursively for `stmts`:
	var bodyLines []string
	emitBody := func(indent int, format string, args ...any) {
		bodyLines = append(bodyLines, strings.Repeat("    ", indent)+fmt.Sprintf(format, args...))
	}

	hostRunOutliner := &layHostRunOutliner{
		plan:            plan,
		target:          target,
		reg:             reg,
		fnName:          fnName,
		escapingHostVar: escapingHostVar,
		stageCounter:    &stageCounter,
		stageDedup:      stageDedup,
		helpers:         &stageHelpers,
		seenConstDecl:   seenConstDecl,
		fileConstDecls:  &fileConstDecls,
		usesDF64:        &usesDF64,
		usesDD64:        &usesDD64,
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
		for stmtIdx := 0; stmtIdx < len(stmts); stmtIdx++ {
			if stmts[stmtIdx].Kind == LayStmtHost {
				runEnd := stmtIdx + 1
				for runEnd < len(stmts) && stmts[runEnd].Kind == LayStmtHost {
					runEnd++
				}
				if runEnd-stmtIdx >= layMinOutlinedHostRun {
					for _, hst := range stmts[stmtIdx:runEnd] {
						tryRecordConstHost(hst)
					}
					if err := hostRunOutliner.emitRun(stmts[stmtIdx:runEnd], indent, emitBody); err != nil {
						return err
					}
					stmtIdx = runEnd - 1
					continue
				}
			}
			st := stmts[stmtIdx]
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
				if len(st.HostBufCaps) == 0 && hostDefCount[st.OutHostVar] == 1 && !mutatedHostVars[st.OutHostVar] && isFoldableConstHostShape(outConcrete, target) {
					allConst := true
					for _, hv := range st.HostInVars {
						if _, ok := constHostVals[hv]; !ok {
							allConst = false
							break
						}
					}
					if allConst {
						subVM := NewVM(peRes.Corpus)
						subVM.peKnownConsts = peRes.KnownConsts
						for k, kv := range peRes.KnownConsts {
							subVM.ConstCache[k] = kv
						}
						vEnv := &vmEnv{vars: make(map[string]Value, len(st.HostInVars))}
						for _, hv := range st.HostInVars {
							vEnv.vars[hv] = constHostVals[hv]
						}
						if cv, cErr := subVM.EvalBody(peRes.Body, vEnv); cErr == nil {
							if _, okFmt := formatConstHostValC(cv, outConcrete, target); okFmt {
								constHostVals[st.OutHostVar] = cv
							}
						}
					}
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
				outSz, _ := LayElemLayout(st.OutElemShape, target)
				var outSpecs []stageOutBufSpec
				if outSz > 0 {
					outSpecs = append(outSpecs, stageOutBufSpec{cType: reg.cType(st.OutElemShape), argExpr: st.OutBufID})
				}
				sp := buildStageCParams([]*LayBufView{st.SrcView}, nil, nil, outSpecs, nExpr)
				comp := newCompiler(plan.Corpus, target)
				comp.fnName = "__LAM_STAGE__"
				comp.pushHeapScope()
				elSym, err := readLayViewElemSymWithMap(comp, reg, st.SrcView, "_gid", "_n", sp.hvExpr, sp.bufExpr, sp.dimExpr)
				if err != nil {
					return err
				}
				var faults []string
				faults = append(faults, comp.viewFaults...)
				if outSz > 0 {
					if err := writeSymToTypedLVal(comp, "_ob0[_gid]", elSym, st.OutElemShape, &faults); err != nil {
						return err
					}
				} else if elSym.FaultExpr != "" {
					faults = append(faults, elSym.FaultExpr)
				}
				comp.emitLocalFaultCommit("_chunk_flt", faults)
				comp.popAndEmitHeapScope()
				helperName, callArgs := registerOutlinedStage("mv", sp, comp)
				emitBody(indent+1, "%s(%s);", helperName, strings.Join(callArgs, ", "))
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
				var outSpecs []stageOutBufSpec
				obNames := make([]string, k)
				for j := 0; j < k; j++ {
					if outSz, _ := LayElemLayout(st.UnzipElemShapes[j], target); outSz > 0 {
						obNames[j] = fmt.Sprintf("_ob%d", len(outSpecs))
						outSpecs = append(outSpecs, stageOutBufSpec{cType: reg.cType(st.UnzipElemShapes[j]), argExpr: st.UnzipBufIDs[j]})
					}
				}
				sp := buildStageCParams([]*LayBufView{st.SrcView}, nil, nil, outSpecs, nExpr)
				comp := newCompiler(plan.Corpus, target)
				comp.fnName = "__LAM_STAGE__"
				comp.pushHeapScope()
				elSym, err := readLayViewElemSymWithMap(comp, reg, st.SrcView, "_gid", "_n", sp.hvExpr, sp.bufExpr, sp.dimExpr)
				if err != nil {
					return err
				}
				parts := unpackSymTupleSlots(elSym, k)
				var faults []string
				faults = append(faults, comp.viewFaults...)
				if elSym.FaultExpr != "" {
					faults = append(faults, elSym.FaultExpr)
				}
				for j := 0; j < k; j++ {
					if obNames[j] != "" {
						if err := writeSymToTypedLVal(comp, obNames[j]+"[_gid]", parts[j], st.UnzipElemShapes[j], &faults); err != nil {
							return err
						}
					} else if parts[j].FaultExpr != "" {
						faults = append(faults, parts[j].FaultExpr)
					}
				}
				comp.emitLocalFaultCommit("_chunk_flt", faults)
				comp.popAndEmitHeapScope()
				helperName, callArgs := registerOutlinedStage("unz", sp, comp)
				emitBody(indent+1, "%s(%s);", helperName, strings.Join(callArgs, ", "))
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
				outSz, _ := LayElemLayout(st.OutElemShape, target)
				var outSpecs []stageOutBufSpec
				if outSz > 0 {
					outSpecs = append(outSpecs, stageOutBufSpec{cType: reg.cType(st.OutElemShape), argExpr: st.OutBufID})
				}
				sp := buildStageCParams(st.Views, st.HostCaps, st.BufCaps, outSpecs, nExpr)
				comp := newCompiler(peRes.Corpus, target)
				comp.fnName = "__LAM_STAGE__"
				comp.knownConsts = peRes.KnownConsts
				comp.pushHeapScope()

				env := &symEnv{vars: make(map[string]SymVal)}
				for i, bp := range st.BlockPars {
					vs, err := readLayViewElemSymWithMap(comp, reg, st.Views[i], "_gid", "_n", sp.hvExpr, sp.bufExpr, sp.dimExpr)
					if err != nil {
						return err
					}
					env.vars[bp] = vs
				}
				for i, hc := range st.HostCaps {
					ch := sp.hvExpr(hc)
					env.vars[layHostCapParam(hc)] = readHostVarSym(comp, ch, ch+"_flt", ch+"_eflt", st.HostCapShapes[i])
				}
				for _, bc := range st.BufCaps {
					bLen := layDimShaderExprWithMap(comp, bc.Dim, sp.hvExpr, sp.dimExpr)
					elSh := bc.ElemShape
					bName := sp.bufExpr(bc.BufID)
					env.vars[bc.VarName] = SymVal{
						Kind:  KindArray,
						Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
						Arr: &SymArray{
							Len:       bc.Dim.Concrete,
							LenExpr:   bLen,
							ElemShape: elSh,
							ElemAt: func(cc *compiler, idx string) (SymVal, error) {
								return readGuardedLayBufElemSym(cc, reg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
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
				if outSz > 0 {
					if err := writeSymToTypedLVal(comp, "_ob0[_gid]", resSym, st.OutElemShape, &faults); err != nil {
						return err
					}
				} else if resSym.FaultExpr != "" {
					faults = append(faults, resSym.FaultExpr)
				}
				comp.emitLocalFaultCommit("_chunk_flt", faults)
				comp.popAndEmitHeapScope()
				helperName, callArgs := registerOutlinedStage("col", sp, comp)

				if allowZero {
					emitBody(indent, "if ((%s) < 0) { *fault_bits |= LAM_FAULT_OOB; } else if ((%s) == 0) {", nExpr, nExpr)
					for _, zl := range emitZeroLenShift3DFaultLinesC(st.Views, "*fault_bits") {
						emitBody(indent+1, "%s", zl)
					}
					emitBody(indent, "} else {")
				} else {
					emitBody(indent, "if ((%s) <= 0) { *fault_bits |= LAM_FAULT_OOB; } else {", nExpr)
				}
				emitBody(indent+1, "%s(%s);", helperName, strings.Join(callArgs, ", "))
				emitBody(indent, "}")

			case LayStmtInject:
				usesParFor = true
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
				usesParFor = true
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
				allConvStmts := st.convAllStepStmts()
				err := emitLayConvergeLoop(
					st, stageCounter, target, reg, hostExprC, emitBody, indent,
					func(subIndent int) error { return emitStmtsC(allConvStmts, subIndent) },
				)
				if err != nil {
					return err
				}

			case LayStmtScatterAdd:
				usesScatter = true
				ensureBufAllocatedC(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				mExpr := layDimCExpr(st.Views[0].Dim, hostExprC)
				nExpr := layDimCExpr(st.OutDim, hostExprC)
				srcSh := DefaultConcreteShape(st.Views[0].ElemShape)
				peNames, peShapes := buildPlyParamList(st.BlockPars, []Shape{srcSh}, st.HostCaps, st.HostCapShapes, st.BufCaps)
				retSh := st.ScatterPairShape
				peRes, err := PartialEvalBody(plan.Corpus, st.PlyBody, false, Shape{}, peNames, peShapes, PEOptions{
					HoistInlineConstArrays:   true,
					ReturnShape:              &retSh,
					ForbidRuntimeBufferLoops: true,
				})
				if err != nil {
					return err
				}
				stageCounter++
				scID := stageCounter
				outSpecs := []stageOutBufSpec{
					{cType: "int32_t", argExpr: fmt.Sprintf("_sc_idx_%d", scID)},
					{cType: reg.cType(st.OutElemShape), argExpr: fmt.Sprintf("_sc_del_%d", scID)},
				}
				sp := buildStageCParams(st.Views, st.HostCaps, st.BufCaps, outSpecs, fmt.Sprintf("_sc_m_%d", scID))
				comp := newCompiler(peRes.Corpus, target)
				comp.fnName = "__LAM_STAGE__"
				comp.knownConsts = peRes.KnownConsts
				comp.pushHeapScope()

				env := &symEnv{vars: make(map[string]SymVal)}
				vs, err := readLayViewElemSymWithMap(comp, reg, st.Views[0], "_gid", "_n", sp.hvExpr, sp.bufExpr, sp.dimExpr)
				if err != nil {
					return err
				}
				env.vars[st.BlockPars[0]] = vs
				for i, hc := range st.HostCaps {
					ch := sp.hvExpr(hc)
					env.vars[layHostCapParam(hc)] = readHostVarSym(comp, ch, ch+"_flt", ch+"_eflt", st.HostCapShapes[i])
				}
				for _, bc := range st.BufCaps {
					bLen := layDimShaderExprWithMap(comp, bc.Dim, sp.hvExpr, sp.dimExpr)
					elSh := bc.ElemShape
					bName := sp.bufExpr(bc.BufID)
					env.vars[bc.VarName] = SymVal{
						Kind:  KindArray,
						Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
						Arr: &SymArray{
							Len:       bc.Dim.Concrete,
							LenExpr:   bLen,
							ElemShape: elSh,
							ElemAt: func(cc *compiler, idx string) (SymVal, error) {
								return readGuardedLayBufElemSym(cc, reg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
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
				if err := emitScatterAddWritePairs(comp, resSym, st, "_ob0", "_ob1", "_gid", &faults); err != nil {
					return err
				}
				comp.emitLocalFaultCommit("_chunk_flt", faults)
				comp.popAndEmitHeapScope()
				helperName, callArgs := registerOutlinedStage("sca", sp, comp)

				leaves := layFloatLeafLayouts(st.OutElemShape, target)
				elemSz, _ := LayElemLayout(st.OutElemShape, target)
				isTargetCInt := 0
				if target == TargetC {
					isTargetCInt = 1
				}
				var leafInits []string
				for _, lf := range leaves {
					f64i := 0
					if lf.IsF64 {
						f64i = 1
					}
					leafInits = append(leafInits, fmt.Sprintf("{%d, %d}", lf.ByteOff, f64i))
				}
				emitBody(indent, "{")
				emitBody(indent+1, "int32_t _sc_m_%d = (int32_t)(%s);", scID, mExpr)
				emitBody(indent+1, "int32_t _sc_n_%d = (int32_t)(%s);", scID, nExpr)
				emitBody(indent+1, "static const lam_float_leaf_t _sc_lf_%d[%d] = { %s };", scID, len(leaves), strings.Join(leafInits, ", "))
				emitBody(indent+1, "if (_sc_m_%d < 0 || _sc_n_%d < 0) {", scID, scID)
				emitBody(indent+2, "*fault_bits |= LAM_FAULT_OOB;")
				emitBody(indent+1, "} else if (_sc_m_%d == 0) {", scID)
				for _, zl := range emitZeroLenShift3DFaultLinesC(st.Views, "*fault_bits") {
					emitBody(indent+2, "%s", zl)
				}
				emitBody(indent+2, "lam_scatter_add_reduce(%s, %s, NULL, NULL, _sc_n_%d, 0, (size_t)%d, _sc_lf_%d, %d, %d, fault_bits);",
					st.ScatterDestBufID, st.OutBufID, scID, elemSz, scID, len(leaves), isTargetCInt)
				emitBody(indent+1, "} else {")
				emitBody(indent+2, "int64_t _sc_e64_%d = (int64_t)_sc_m_%d * (int64_t)%d;", scID, scID, st.ScatterK)
				emitBody(indent+2, "if (_sc_e64_%d > INT32_MAX) { *fault_bits |= LAM_FAULT_OOB; } else {", scID)
				emitBody(indent+3, "int32_t _sc_e_%d = (int32_t)_sc_e64_%d;", scID, scID)
				emitBody(indent+3, "int32_t* _sc_idx_%d = (int32_t*)malloc((size_t)_sc_e_%d * sizeof(int32_t));", scID, scID)
				emitBody(indent+3, "%s* _sc_del_%d = (%s*)malloc((size_t)_sc_e_%d * sizeof(%s));",
					reg.cType(st.OutElemShape), scID, reg.cType(st.OutElemShape), scID, reg.cType(st.OutElemShape))
				emitBody(indent+3, "%s(%s);", helperName, strings.Join(callArgs, ", "))
				emitBody(indent+3, "lam_scatter_add_reduce(%s, %s, _sc_idx_%d, _sc_del_%d, _sc_n_%d, _sc_e_%d, (size_t)%d, _sc_lf_%d, %d, %d, fault_bits);",
					st.ScatterDestBufID, st.OutBufID, scID, scID, scID, scID, elemSz, scID, len(leaves), isTargetCInt)
				emitBody(indent+3, "free(_sc_idx_%d); free(_sc_del_%d);", scID, scID)
				emitBody(indent+2, "}")
				emitBody(indent+1, "}")
				emitBody(indent, "}")

			case LayStmtEvolve:
				for i, sl := range st.EvolveSlots {
					if sl.IsBuf {
						ensureBufAllocatedC(indent, sl.InID, sl.ElemShape, sl.Dim)
						ensureBufAllocatedC(indent, sl.OutID, sl.ElemShape, sl.Dim)
						if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
							ensureBufAllocatedC(indent, st.EvolveAnchorBufIDs[i], sl.ElemShape, plan.Bufs[st.EvolveAnchorBufIDs[i]].Dim)
						}
					} else if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
						ensureBufAllocatedC(indent, st.EvolveAnchorBufIDs[i], sl.HostShape, plan.Bufs[st.EvolveAnchorBufIDs[i]].Dim)
					}
				}
				stageCounter++
				err := emitLayEvolveLoop(
					st, stageCounter, target, reg, hostExprC, emitBody, indent,
					func(subIndent int) error { return emitStmtsC(st.EvolveStepStmts, subIndent) },
				)
				if err != nil {
					return err
				}

			case LayStmtEvolveBwd:
				usesScatter = true
				for _, sl := range st.EvolveSlots {
					if sl.IsBuf {
						ensureBufAllocatedC(indent, sl.InID, sl.ElemShape, sl.Dim)
					}
				}
				for _, sl := range st.EvolveBwdCotSlots {
					if sl.IsBuf {
						ensureBufAllocatedC(indent, sl.InID, sl.ElemShape, sl.Dim)
						ensureBufAllocatedC(indent, sl.OutID, sl.ElemShape, sl.Dim)
					}
				}
				for _, sl := range st.EvolveBwdOuterSlots {
					if sl.IsBuf {
						ensureBufAllocatedC(indent, sl.OutID, sl.ElemShape, sl.Dim)
					}
				}
				stageCounter++
				err := emitLayEvolveBwdLoop(
					st, stageCounter, target, reg, hostExprC, emitBody, indent,
					func(subIndent int) error { return emitStmtsC(st.EvolveStepStmts, subIndent) },
					func(subIndent int) error { return emitStmtsC(st.EvolveBwdStepStmts, subIndent) },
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
	src.WriteString("#if defined(__GNUC__) || defined(__clang__)\n#define LAM_NOINLINE __attribute__((noinline))\n#define LAM_ALWAYS_INLINE static inline __attribute__((always_inline))\n#else\n#define LAM_NOINLINE\n#define LAM_ALWAYS_INLINE static inline\n#endif\n")
	if usesScatter {
		usesParFor = true
	}
	if usesParFor {
		src.WriteString(cLayParHeaders)
	}
	stageHelpers = applyC99HelperInlinePolicy(stageHelpers, bodyLines)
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
	if usesParFor {
		src.WriteString("\n" + cLayParRuntime + "\n")
	}
	if usesLU {
		src.WriteString("\n" + cLayLUHelpers + "\n")
	}
	if usesScatter {
		src.WriteString("\n" + cLayScatterHelpers + "\n")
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

	// Declare escaping host variables & fault shadow variables in deterministic order:
	for _, hv := range hostVarKeys {
		if !escapingHostVar[hv] {
			continue
		}
		shC := DefaultConcreteShape(plan.HostShapes[hv])
		isABIIn := false
		for _, in := range plan.Inputs {
			if !in.IsBuf && in.Name == hv {
				isABIIn = true
				break
			}
		}
		var dl strings.Builder
		dl.WriteString("    ")
		if !isABIIn {
			if sz, _ := LayElemLayout(shC, target); sz > 0 {
				cTy := reg.cType(shC)
				fmt.Fprintf(&dl, "%s %s = %s; ", cTy, hv, layCZeroInit(cTy))
			}
		}
		fmt.Fprintf(&dl, "uint32_t %s_flt = 0u;", hv)
		if isCompositeHostFaultShape(shC) {
			fmt.Fprintf(&dl, " %s %s_eflt = {0};", reg.faultType(shC), hv)
		}
		dl.WriteByte('\n')
		src.WriteString(dl.String())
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

// applyC99HelperInlinePolicy switches C99 outlined stage/host helpers from `LAM_NOINLINE static`
// to `LAM_ALWAYS_INLINE` on normal-sized kernels so clang can constant-propagate loop-invariant
// arguments (such as `shift3d` offsets) without sacrificing compile time on huge VJP kernels.
func applyC99HelperInlinePolicy(stageHelpers []string, bodyLines []string) []string {
	if len(stageHelpers) == 0 {
		return stageHelpers
	}
	const noinlinePrefix = "LAM_NOINLINE static void "
	const inlinePrefix = "LAM_ALWAYS_INLINE void "
	const maxAlwaysInlineKernelLines = 80000
	const maxAlwaysInlineExpandedLines = 40000
	const maxMidKernelSmallHelperLines = 500
	const maxMidKernelSingleHelperLines = 1200
	const maxMidKernelHelperExpandedLines = 3000

	bodyText := strings.Join(bodyLines, "\n")
	helperLines := make([]int, len(stageHelpers))
	helperCalls := make([]int, len(stageHelpers))
	totalLines := len(bodyLines)
	expandedLines := len(bodyLines)

	for i, sh := range stageHelpers {
		n := strings.Count(sh, "\n") + 1
		helperLines[i] = n
		totalLines += n
		calls := 1
		if pos := strings.Index(sh, noinlinePrefix); pos >= 0 {
			rest := sh[pos+len(noinlinePrefix):]
			if lp := strings.IndexByte(rest, '('); lp > 0 {
				name := rest[:lp]
				if c := strings.Count(bodyText, name+"("); c > 0 {
					calls = c
				}
			}
		}
		helperCalls[i] = calls
		expandedLines += n * calls
	}

	if totalLines > maxAlwaysInlineKernelLines {
		return stageHelpers
	}

	out := make([]string, len(stageHelpers))
	for i, sh := range stageHelpers {
		n := helperLines[i]
		calls := helperCalls[i]
		forceInline := expandedLines <= maxAlwaysInlineExpandedLines ||
			n <= maxMidKernelSmallHelperLines ||
			(n <= maxMidKernelSingleHelperLines && n*calls <= maxMidKernelHelperExpandedLines)
		if forceInline {
			out[i] = strings.Replace(sh, noinlinePrefix, inlinePrefix, 1)
		} else {
			out[i] = sh
		}
	}
	return out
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
	emit(in1, "uint32_t %sparamFlt = (%s_flt | %s_flt);", p, st.ConvTolHostVar, st.ConvMaxItersHostVar)
	emit(in1, "uint32_t %sflt = %sparamFlt;", p, p)
	for _, sl := range st.ConvSlots {
		if sl.IsBuf {
			copyBuf(in1, sl.InID, sl.InitID, sl.ElemShape, sl.Dim)
		} else {
			copyHost(in1, sl.InID, sl.InitID, sl.HostShape, "")
			emit(in1, "%sflt |= %s_flt;", p, sl.InitID)
		}
	}
	emit(in1, "*(%s) |= %sflt;", faultPtr, p)
	if st.ConvIsSolves {
		emit(in1, "if (%sparamFlt == 0u) {", p)
		in2 := indent + 2
		emit(in2, "if (!isfinite(%stol) || %stol < 0.0 || %smaxIt <= 0) {", p, p, p)
		emit(in2+1, "%sflt |= LAM_FAULT_NOCONVERGE;", p)
		emit(in2, "} else if ((%sflt & (LAM_FAULT_NONFINITE | LAM_FAULT_NOCONVERGE)) == 0u) {", p)
		in3 := indent + 3
		emit(in3, "uint32_t %ssavedFlt = *(%s); *(%s) = 0u;", p, faultPtr, faultPtr)
		if err := emitStep(in3); err != nil {
			return err
		}
		flushGPU(in3)
		emit(in3, "uint32_t %sstepFlt = *(%s); *(%s) |= %ssavedFlt;", p, faultPtr, faultPtr, p)
		for _, sl := range st.ConvSlots {
			if !sl.IsBuf {
				emit(in3, "%sstepFlt |= %s_flt;", p, sl.NextID)
			}
		}
		emit(in3, "if (%sstepFlt != 0u) {", p)
		emit(in3+1, "%sflt |= %sstepFlt;", p, p)
		emit(in3, "} else {")
		emit(in3+1, "double %sres = %s;", p, readF64(st.ConvResHostVar))
		emit(in3+1, "uint32_t %sresFlt = %s_flt;", p, st.ConvResHostVar)
		emit(in3+1, "%sflt |= %sresFlt;", p, p)
		emit(in3+1, "if (!isfinite(%sres)) { %sflt |= (LAM_FAULT_NONFINITE | LAM_FAULT_NOCONVERGE); }", p, p)
		emit(in3+1, "else if (%sresFlt == 0u && !(%sres <= %stol)) { %sflt |= LAM_FAULT_NOCONVERGE; }", p, p, p, p)
		emit(in3, "}")
		emit(in2, "}")
		emit(in1, "}")
	} else {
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
	}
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

func emitScatterAddWritePairs(
	comp *compiler,
	resSym SymVal,
	st LayStmt,
	idxBuf string,
	deltaBuf string,
	gidExpr string,
	faults *[]string,
) error {
	var err error
	resSym, err = comp.coerceSymToShape(resSym, st.ScatterPairShape)
	if err != nil {
		return err
	}
	if resSym.FaultExpr != "" {
		*faults = append(*faults, resSym.FaultExpr)
	}
	writeOne := func(pair SymVal, slotExpr string) error {
		if pair.FaultExpr != "" {
			*faults = append(*faults, pair.FaultExpr)
		}
		if pair.Kind != KindPair || pair.Left == nil || pair.Right == nil {
			return fmt.Errorf("scatterAdd internal error: expected pair (I32, C), got %v", pair.Kind)
		}
		if err := writeSymToTypedLVal(comp, fmt.Sprintf("%s[%s]", idxBuf, slotExpr), *pair.Left, ScalarShape(KindInt), faults); err != nil {
			return err
		}
		if err := writeSymToTypedLVal(comp, fmt.Sprintf("%s[%s]", deltaBuf, slotExpr), *pair.Right, st.OutElemShape, faults); err != nil {
			return err
		}
		return nil
	}
	if !st.ScatterIsArr {
		return writeOne(resSym, gidExpr)
	}
	if resSym.Kind != KindArray || resSym.Arr == nil {
		return fmt.Errorf("scatterAdd internal error: expected Arr[(I32, C), %d], got %v", st.ScatterK, resSym.Kind)
	}
	for k := 0; k < st.ScatterK; k++ {
		elSym, err := resSym.Arr.ElemAt(comp, strconv.Itoa(k))
		if err != nil {
			return err
		}
		slotExpr := fmt.Sprintf("((%s) * %d + %d)", gidExpr, st.ScatterK, k)
		if err := writeOne(elSym, slotExpr); err != nil {
			return err
		}
	}
	return nil
}

// cLayScatterHelpers implements deterministic O(N + E) counting-sort (CSR) + pairwise binary tree
// segmented reduction for `dest.scatterAdd(src) { x => ... }` with zero float atomics (G5).
const cLayScatterHelpers = `typedef struct { int32_t byte_off; int32_t is_f64; } lam_float_leaf_t;

typedef struct {
    uint8_t* out_b;
    const uint8_t* deltas_b;
    const int32_t* offsets;
    const int32_t* order;
    size_t elem_size;
    const lam_float_leaf_t* leaves;
    int32_t n_leaves;
    int is_target_c;
    int32_t max_deg;
    uint32_t* fault_bits;
} lam_scatter_par_ctx_t;

static void lam_scatter_reduce_chunk(void* vctx, int32_t t_start, int32_t t_end) {
    const lam_scatter_par_ctx_t* c = (const lam_scatter_par_ctx_t*)vctx;
    double stack_d[64];
    float stack_f[64];
    double* tmp_d = (c->max_deg <= 64) ? stack_d : (double*)malloc((size_t)c->max_deg * sizeof(double));
    float* tmp_f = (c->max_deg <= 64) ? stack_f : (float*)malloc((size_t)c->max_deg * sizeof(float));
    uint32_t local_flt = 0u;
    for (int32_t t = t_start; t < t_end; t++) {
        int32_t start = c->offsets[t];
        int32_t deg = c->offsets[t + 1] - start;
        if (deg == 0) continue;
        uint8_t* op = c->out_b + (size_t)t * c->elem_size;
        for (int32_t l = 0; l < c->n_leaves; l++) {
            int32_t boff = c->leaves[l].byte_off;
            if (c->is_target_c || c->leaves[l].is_f64) {
                for (int32_t j = 0; j < deg; j++) {
                    int32_t e = c->order[start + j];
                    memcpy(&tmp_d[j], c->deltas_b + (size_t)e * c->elem_size + boff, sizeof(double));
                }
                int32_t cur = deg;
                while (cur > 1) {
                    int32_t half = cur / 2;
                    for (int32_t k = 0; k < half; k++) {
                        tmp_d[k] = tmp_d[2 * k] + tmp_d[2 * k + 1];
                    }
                    if (cur & 1) {
                        tmp_d[half] = tmp_d[cur - 1];
                    }
                    cur = (cur + 1) / 2;
                }
                double base_v;
                memcpy(&base_v, op + boff, sizeof(double));
                double sum_v = base_v + tmp_d[0];
                if (!isfinite(sum_v)) { local_flt |= LAM_FAULT_NONFINITE; }
                memcpy(op + boff, &sum_v, sizeof(double));
            } else {
                for (int32_t j = 0; j < deg; j++) {
                    int32_t e = c->order[start + j];
                    memcpy(&tmp_f[j], c->deltas_b + (size_t)e * c->elem_size + boff, sizeof(float));
                }
                int32_t cur = deg;
                while (cur > 1) {
                    int32_t half = cur / 2;
                    for (int32_t k = 0; k < half; k++) {
                        tmp_f[k] = tmp_f[2 * k] + tmp_f[2 * k + 1];
                    }
                    if (cur & 1) {
                        tmp_f[half] = tmp_f[cur - 1];
                    }
                    cur = (cur + 1) / 2;
                }
                float base_v;
                memcpy(&base_v, op + boff, sizeof(float));
                float sum_v = base_v + tmp_f[0];
                if (!isfinite(sum_v)) { local_flt |= LAM_FAULT_NONFINITE; }
                memcpy(op + boff, &sum_v, sizeof(float));
            }
        }
    }
    if (local_flt != 0u && c->fault_bits != NULL) {
        __atomic_fetch_or(c->fault_bits, local_flt, __ATOMIC_RELAXED);
    }
    if (c->max_deg > 64) {
        free(tmp_d);
        free(tmp_f);
    }
}

static void lam_scatter_add_reduce(
    const void* dest_raw,
    void* out_raw,
    const int32_t* idxs,
    const void* deltas_raw,
    int32_t n,
    int32_t e_count,
    size_t elem_size,
    const lam_float_leaf_t* leaves,
    int32_t n_leaves,
    int is_target_c,
    uint32_t* fault_bits
) {
    if (n < 0 || e_count < 0) {
        *fault_bits |= LAM_FAULT_OOB;
        return;
    }
    const uint8_t* dest_b = (const uint8_t*)dest_raw;
    uint8_t* out_b = (uint8_t*)out_raw;
    const uint8_t* deltas_b = (const uint8_t*)deltas_raw;
    if (n > 0 && elem_size > 0) {
        memcpy(out_b, dest_b, (size_t)n * elem_size);
        for (int32_t t = 0; t < n; t++) {
            const uint8_t* dp = out_b + (size_t)t * elem_size;
            for (int32_t l = 0; l < n_leaves; l++) {
                if (is_target_c || leaves[l].is_f64) {
                    double v;
                    memcpy(&v, dp + leaves[l].byte_off, sizeof(double));
                    if (!isfinite(v)) { *fault_bits |= LAM_FAULT_NONFINITE; }
                } else {
                    float v;
                    memcpy(&v, dp + leaves[l].byte_off, sizeof(float));
                    if (!isfinite(v)) { *fault_bits |= LAM_FAULT_NONFINITE; }
                }
            }
        }
    }
    if (e_count == 0) {
        return;
    }
    if (n == 0) {
        *fault_bits |= LAM_FAULT_OOB;
        return;
    }
    int32_t* counts = (int32_t*)calloc((size_t)n, sizeof(int32_t));
    int32_t* offsets = (int32_t*)malloc((size_t)(n + 1) * sizeof(int32_t));
    int32_t* cursor = (int32_t*)malloc((size_t)n * sizeof(int32_t));
    int32_t* order = (int32_t*)malloc((size_t)e_count * sizeof(int32_t));
    if (!counts || !offsets || !cursor || !order) {
        free(counts); free(offsets); free(cursor); free(order);
        *fault_bits |= LAM_FAULT_OOB;
        return;
    }
    for (int32_t e = 0; e < e_count; e++) {
        int32_t t = idxs[e];
        if (t < 0 || t >= n) {
            *fault_bits |= LAM_FAULT_OOB;
        } else {
            counts[t]++;
        }
    }
    int32_t max_deg = 0;
    offsets[0] = 0;
    for (int32_t t = 0; t < n; t++) {
        if (counts[t] > max_deg) max_deg = counts[t];
        cursor[t] = offsets[t];
        offsets[t + 1] = offsets[t] + counts[t];
    }
    for (int32_t e = 0; e < e_count; e++) {
        int32_t t = idxs[e];
        if (t >= 0 && t < n) {
            order[cursor[t]++] = e;
        }
    }
    if (max_deg > 0 && elem_size > 0) {
        lam_scatter_par_ctx_t sctx = {
            out_b, deltas_b, offsets, order, elem_size, leaves, n_leaves, is_target_c, max_deg, fault_bits
        };
        lam_par_for(n, 4096, 2048, lam_scatter_reduce_chunk, &sctx);
    }
    free(counts);
    free(offsets);
    free(cursor);
    free(order);
}

static int32_t lam_revolve_opt_advance(int32_t rem, int32_t free_slots) {
    if (free_slots <= 0 || rem <= 1) return rem;
    int32_t r = 1;
    while (1) {
        int64_t b = 1;
        for (int32_t i = 1; i <= r; i++) {
            b = (b * (int64_t)(free_slots + 1 + i)) / (int64_t)i;
            if (b >= (int64_t)rem) break;
        }
        if (b >= (int64_t)rem) break;
        r++;
    }
    int64_t adv = 1;
    for (int32_t i = 1; i <= r; i++) {
        adv = (adv * (int64_t)(free_slots + i)) / (int64_t)i;
        if (adv >= (int64_t)rem) break;
    }
    if (adv < 1) adv = 1;
    if (adv >= (int64_t)rem) adv = (int64_t)rem - 1;
    return (int32_t)adv;
}

static void lam_accum_float_leaves(
    void* dst_raw,
    const void* src_raw,
    int32_t count,
    size_t elem_size,
    const lam_float_leaf_t* leaves,
    int32_t n_leaves,
    int is_target_c,
    uint32_t* fault_bits
) {
    if (count <= 0 || elem_size == 0) return;
    uint8_t* db = (uint8_t*)dst_raw;
    const uint8_t* sb = (const uint8_t*)src_raw;
    for (int32_t i = 0; i < count; i++) {
        uint8_t* dp = db + (size_t)i * elem_size;
        const uint8_t* sp = sb + (size_t)i * elem_size;
        for (int32_t l = 0; l < n_leaves; l++) {
            int32_t boff = leaves[l].byte_off;
            if (is_target_c || leaves[l].is_f64) {
                double a, b;
                memcpy(&a, dp + boff, sizeof(double));
                memcpy(&b, sp + boff, sizeof(double));
                double s = a + b;
                if (!isfinite(s)) *fault_bits |= LAM_FAULT_NONFINITE;
                memcpy(dp + boff, &s, sizeof(double));
            } else {
                float a, b;
                memcpy(&a, dp + boff, sizeof(float));
                memcpy(&b, sp + boff, sizeof(float));
                float s = a + b;
                if (!isfinite(s)) *fault_bits |= LAM_FAULT_NONFINITE;
                memcpy(dp + boff, &s, sizeof(float));
            }
        }
    }
}
`

// emitLayEvolveLoop emits the O(1) ping-pong (plus optional C-anchor checkpoint recording) loop
// for `Solver.evolve`, shared across TargetC, TargetCEmu, and TargetMetal Objective-C host drivers.
func emitLayEvolveLoop(
	st LayStmt,
	uid int,
	target Target,
	reg *layCTypeReg,
	hostExpr func(string) string,
	emit func(indent int, format string, args ...any),
	indent int,
	emitStep func(subIndent int) error,
) error {
	faultPtr := "fault_bits"
	if target == TargetMetal {
		faultPtr = "(uint32_t*)[fault_buf contents]"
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
	copyBufToAnchor := func(ind int, ancID, srcID string, kExpr string, elemShape Shape, dim LayDim) {
		sz, _ := LayElemLayout(elemShape, target)
		if sz == 0 {
			return
		}
		nExpr := layDimCExpr(dim, hostExpr)
		if target == TargetMetal {
			emit(ind, "if ((%s) > 0) { memcpy((uint8_t*)[%s contents] + (size_t)(%s) * (size_t)(%s) * %du, [%s contents], (size_t)(%s) * %du); }",
				nExpr, ancID, kExpr, nExpr, sz, srcID, nExpr, sz)
		} else {
			emit(ind, "if ((%s) > 0) { memcpy(%s + (size_t)(%s) * (size_t)(%s), %s, (size_t)(%s) * sizeof(%s)); }",
				nExpr, ancID, kExpr, nExpr, srcID, nExpr, reg.cType(elemShape))
		}
	}
	copyHostToAnchor := func(ind int, ancID, srcID string, kExpr string, sh Shape) {
		sz, _ := LayElemLayout(sh, target)
		if sz == 0 {
			return
		}
		if target == TargetMetal {
			emit(ind, "memcpy((uint8_t*)[%s contents] + (size_t)(%s) * %du, &%s, %du);", ancID, kExpr, sz, srcID, sz)
		} else {
			emit(ind, "%s[%s] = %s;", ancID, kExpr, srcID)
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

	hasAnchors := len(st.EvolveAnchorBufIDs) == len(st.EvolveSlots) && len(st.EvolveAnchorBufIDs) > 0
	C := st.EvolveCheckpoints
	if C < 1 {
		C = 1
	}

	p := fmt.Sprintf("_ev%d_", uid)
	emit(indent, "{")
	in1 := indent + 1
	flushGPU(in1)
	emit(in1, "int32_t %ssteps = %s;", p, st.EvolveStepsHostVar)
	emit(in1, "uint32_t %sflt = %s_flt;", p, st.EvolveStepsHostVar)
	for _, sl := range st.EvolveSlots {
		if sl.IsBuf {
			copyBuf(in1, sl.InID, sl.InitID, sl.ElemShape, sl.Dim)
		} else {
			copyHost(in1, sl.InID, sl.InitID, sl.HostShape, "")
			emit(in1, "%sflt |= %s_flt;", p, sl.InitID)
		}
	}
	if hasAnchors {
		emit(in1, "for (int32_t %sak = 0; %sak < %d; %sak++) {", p, p, C, p)
		for i, sl := range st.EvolveSlots {
			if sl.IsBuf {
				copyBufToAnchor(in1+1, st.EvolveAnchorBufIDs[i], sl.InID, p+"ak", sl.ElemShape, sl.Dim)
			} else {
				copyHostToAnchor(in1+1, st.EvolveAnchorBufIDs[i], sl.InID, p+"ak", sl.HostShape)
			}
		}
		emit(in1, "}")
	}
	emit(in1, "*(%s) |= %sflt;", faultPtr, p)
	emit(in1, "if (%ssteps < 0) {", p)
	emit(in1+1, "%sflt |= LAM_FAULT_OOB;", p)
	emit(in1, "} else if (%ssteps > 0 && %sflt == 0u) {", p, p)
	in2 := indent + 2
	if hasAnchors {
		emit(in2, "int32_t %snumAnc = (%ssteps < %d) ? %ssteps : %d;", p, p, C, p, C)
		emit(in2, "int32_t %snextAnc = 0;", p)
	}
	emit(in2, "for (int32_t %sit = 0; %sit < %ssteps; %sit++) {", p, p, p, p)
	in3 := indent + 3
	if hasAnchors {
		emit(in3, "if (%snextAnc < %snumAnc && %sit == (int32_t)(((int64_t)%snextAnc * (int64_t)%ssteps) / (int64_t)%snumAnc)) {",
			p, p, p, p, p, p)
		for i, sl := range st.EvolveSlots {
			if sl.IsBuf {
				copyBufToAnchor(in3+1, st.EvolveAnchorBufIDs[i], sl.InID, p+"nextAnc", sl.ElemShape, sl.Dim)
			} else {
				copyHostToAnchor(in3+1, st.EvolveAnchorBufIDs[i], sl.InID, p+"nextAnc", sl.HostShape)
			}
		}
		emit(in3+1, "%snextAnc++;", p)
		emit(in3, "}")
	}
	emit(in3, "uint32_t %ssavedFlt = *(%s); *(%s) = 0u;", p, faultPtr, faultPtr)
	if err := emitStep(in3); err != nil {
		return err
	}
	flushGPU(in3)
	emit(in3, "uint32_t %sstepFlt = *(%s); *(%s) |= %ssavedFlt;", p, faultPtr, faultPtr, p)
	emit(in3, "if (%sstepFlt != 0u) { %sflt |= %sstepFlt; break; }", p, p, p)
	stagedBuf := map[string]string{}
	stagedHost := map[string]string{}
	var stagedBufFree []string
	for j, slJ := range st.EvolveSlots {
		aliased := false
		for i := j + 1; i < len(st.EvolveSlots); i++ {
			if st.EvolveSlots[i].IsBuf == slJ.IsBuf && st.EvolveSlots[i].NextID == slJ.InID {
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
					emit(in3, "if (%s_bytes > 0u) { if (!%s) lam_trap(\"out of memory in evolve stage\"); memcpy(%s, [%s contents], %s_bytes); }",
						stg, stg, stg, slJ.InID, stg)
				} else {
					emit(in3, "if (%s_bytes > 0u) { if (!%s) lam_trap(\"out of memory in evolve stage\"); memcpy(%s, %s, %s_bytes); }",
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
	for _, sl := range st.EvolveSlots {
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
	emit(in2, "}")
	emit(in1, "}")
	emit(in1, "*(%s) |= %sflt;", faultPtr, p)
	for _, sl := range st.EvolveSlots {
		if sl.IsBuf {
			copyBuf(in1, sl.OutID, sl.InID, sl.ElemShape, sl.Dim)
		} else {
			copyHost(in1, sl.OutID, sl.InID, sl.HostShape, p+"flt")
		}
	}
	emit(indent, "}")
	return nil
}

// emitLayEvolveBwdLoop emits the offline Griewank–Walther Revolve reverse-mode checkpoint replay loop
// for `Solver.evolveBwd`, shared across TargetC, TargetCEmu, and TargetMetal Objective-C host drivers.
func emitLayEvolveBwdLoop(
	st LayStmt,
	uid int,
	target Target,
	reg *layCTypeReg,
	hostExpr func(string) string,
	emit func(indent int, format string, args ...any),
	indent int,
	emitStepFwd func(subIndent int) error,
	emitStepBwd func(subIndent int) error,
) error {
	faultPtr := "fault_bits"
	if target == TargetMetal {
		faultPtr = "(uint32_t*)[fault_buf contents]"
	}
	flushGPU := func(ind int) {
		if target == TargetMetal {
			emit(ind, "lam_flush_gpu(&cb, &enc);")
		}
	}
	isTargetCInt := 0
	if target == TargetC {
		isTargetCInt = 1
	}
	bufPtr := func(id string) string {
		if target == TargetMetal {
			return fmt.Sprintf("[%s contents]", id)
		}
		return id
	}
	copyBuf := func(ind int, dstID, srcID string, elemShape Shape, dim LayDim) {
		sz, _ := LayElemLayout(elemShape, target)
		if sz == 0 {
			return
		}
		nExpr := layDimCExpr(dim, hostExpr)
		emit(ind, "if (%s != %s && (%s) > 0) { memcpy(%s, %s, (size_t)(%s) * %du); }",
			dstID, srcID, nExpr, bufPtr(dstID), bufPtr(srcID), nExpr, sz)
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
	emitParallelSlotUpdate := func(ind int, slots []LayConvergeSlot, tag string, addHostFlt string) {
		stagedBuf := map[string]string{}
		stagedHost := map[string]string{}
		var stagedBufFree []string
		for j, slJ := range slots {
			aliased := false
			for i := j + 1; i < len(slots); i++ {
				if slots[i].IsBuf == slJ.IsBuf && slots[i].NextID == slJ.InID {
					aliased = true
					break
				}
			}
			if !aliased {
				continue
			}
			stg := fmt.Sprintf("%s_stg%d", tag, j)
			if slJ.IsBuf {
				sz, _ := LayElemLayout(slJ.ElemShape, target)
				if sz > 0 {
					nExpr := layDimCExpr(slJ.Dim, hostExpr)
					emit(ind, "size_t %s_bytes = ((%s) > 0) ? (size_t)(%s) * %du : 0u;", stg, nExpr, nExpr, sz)
					emit(ind, "void* %s = (%s_bytes > 0u) ? malloc(%s_bytes) : NULL;", stg, stg, stg)
					emit(ind, "if (%s_bytes > 0u) { memcpy(%s, %s, %s_bytes); }", stg, stg, bufPtr(slJ.InID), stg)
					stagedBuf[slJ.InID] = stg
					stagedBufFree = append(stagedBufFree, stg)
				}
			} else {
				sz, _ := LayElemLayout(slJ.HostShape, target)
				if sz > 0 {
					emit(ind, "%s %s = %s;", reg.cType(slJ.HostShape), stg, slJ.InID)
				}
				emit(ind, "uint32_t %s_flt = %s_flt;", stg, slJ.InID)
				if isCompositeHostFaultShape(slJ.HostShape) {
					emit(ind, "%s %s_eflt = %s_eflt;", reg.faultType(slJ.HostShape), stg, slJ.InID)
				}
				stagedHost[slJ.InID] = stg
			}
		}
		for _, sl := range slots {
			if sl.IsBuf {
				if stg, ok := stagedBuf[sl.NextID]; ok {
					sz, _ := LayElemLayout(sl.ElemShape, target)
					if sz > 0 {
						emit(ind, "if (%s_bytes > 0u) { memcpy(%s, %s, %s_bytes); }", stg, bufPtr(sl.InID), stg, stg)
					}
				} else {
					copyBuf(ind, sl.InID, sl.NextID, sl.ElemShape, sl.Dim)
				}
			} else {
				src := sl.NextID
				if stg, ok := stagedHost[sl.NextID]; ok {
					src = stg
				}
				copyHost(ind, sl.InID, src, sl.HostShape, "")
				if addHostFlt != "" {
					emit(ind, "%s |= %s_flt;", addHostFlt, src)
				}
			}
		}
		for _, stg := range stagedBufFree {
			emit(ind, "free(%s);", stg)
		}
	}

	C := st.EvolveCheckpoints
	if C < 1 {
		C = 1
	}
	p := fmt.Sprintf("_eb%d_", uid)
	emit(indent, "{")
	in1 := indent + 1
	flushGPU(in1)
	emit(in1, "int32_t %ssteps = %s;", p, st.EvolveStepsHostVar)
	emit(in1, "uint32_t %sflt = %s_flt;", p, st.EvolveStepsHostVar)
	for _, sl := range st.EvolveBwdCotSlots {
		if sl.IsBuf {
			copyBuf(in1, sl.InID, sl.InitID, sl.ElemShape, sl.Dim)
		} else {
			copyHost(in1, sl.InID, sl.InitID, sl.HostShape, "")
			emit(in1, "%sflt |= %s_flt;", p, sl.InitID)
		}
	}
	// Zero-initialize outer-parameter accumulators:
	for i, sl := range st.EvolveBwdOuterSlots {
		if sl.IsBuf {
			sz, _ := LayElemLayout(sl.ElemShape, target)
			if sz > 0 {
				nExpr := layDimCExpr(sl.Dim, hostExpr)
				emit(in1, "if ((%s) > 0) { memset(%s, 0, (size_t)(%s) * %du); }", nExpr, bufPtr(sl.OutID), nExpr, sz)
			}
		} else {
			sz, _ := LayElemLayout(sl.HostShape, target)
			if sz > 0 {
				emit(in1, "memset(&%s, 0, sizeof(%s));", sl.OutID, sl.OutID)
			}
			emit(in1, "%s_flt = 0u;", sl.OutID)
			if isCompositeHostFaultShape(sl.HostShape) {
				emit(in1, "memset(&%s_eflt, 0, sizeof(%s_eflt));", sl.OutID, sl.OutID)
			}
		}
		_ = i
	}
	// Emit static leaf descriptors for outer accumulators:
	for i, sl := range st.EvolveBwdOuterSlots {
		sh := sl.HostShape
		if sl.IsBuf {
			sh = sl.ElemShape
		}
		leaves := layFloatLeafLayouts(sh, target)
		if len(leaves) > 0 {
			var inits []string
			for _, lf := range leaves {
				f64i := 0
				if lf.IsF64 {
					f64i = 1
				}
				inits = append(inits, fmt.Sprintf("{%d, %d}", lf.ByteOff, f64i))
			}
			emit(in1, "static const lam_float_leaf_t %solf_%d[%d] = { %s };", p, i, len(leaves), strings.Join(inits, ", "))
		}
	}

	emit(in1, "*(%s) |= %sflt;", faultPtr, p)
	emit(in1, "if (%ssteps < 0) {", p)
	emit(in1+1, "%sflt |= LAM_FAULT_OOB;", p)
	emit(in1, "} else if (%ssteps > 0) {", p)
	in2 := indent + 2
	// Allocate transient C-slot replay scratch on the heap (never mutates read-only Tape anchors
	// and avoids unbounded C stack allocation for large `checkpoints` literals):
	emit(in2, "int %sfailed = 0;", p)
	for i, sl := range st.EvolveSlots {
		if sl.IsBuf {
			sz, _ := LayElemLayout(sl.ElemShape, target)
			if sz > 0 {
				nExpr := layDimCExpr(sl.Dim, hostExpr)
				emit(in2, "size_t %sslotB_%d = ((%s) > 0) ? (size_t)(%s) * %du : 0u;", p, i, nExpr, nExpr, sz)
				emit(in2, "uint8_t* %sscrB_%d = (%sslotB_%d > 0u) ? (uint8_t*)malloc((size_t)%d * %sslotB_%d) : NULL;", p, i, p, i, C, p, i)
				emit(in2, "if (%sslotB_%d > 0u && !%sscrB_%d) { %sflt |= LAM_FAULT_OOB; %sfailed = 1; }", p, i, p, i, p, p)
			}
		} else {
			sz, _ := LayElemLayout(sl.HostShape, target)
			if sz > 0 {
				ct := reg.cType(sl.HostShape)
				emit(in2, "%s* %sscrH_%d = (%s*)malloc((size_t)%d * sizeof(%s));", ct, p, i, ct, C, ct)
				emit(in2, "if (!%sscrH_%d) { %sflt |= LAM_FAULT_OOB; %sfailed = 1; }", p, i, p, p)
			}
		}
	}
	emit(in2, "int32_t* %ssnapStep = (int32_t*)malloc((size_t)%d * sizeof(int32_t));", p, C)
	emit(in2, "if (!%ssnapStep) { %sflt |= LAM_FAULT_OOB; %sfailed = 1; }", p, p, p)
	emit(in2, "int32_t %snumAnc = (%ssteps < %d) ? %ssteps : %d;", p, p, C, p, C)

	emitLoadAnchorToScratch0 := func(ind int, segExpr string) {
		for i, sl := range st.EvolveSlots {
			ancID := st.EvolveAnchorBufIDs[i]
			if sl.IsBuf {
				sz, _ := LayElemLayout(sl.ElemShape, target)
				if sz > 0 {
					emit(ind, "if (%sslotB_%d > 0u) { memcpy(%sscrB_%d, (const uint8_t*)%s + (size_t)(%s) * %sslotB_%d, %sslotB_%d); }",
						p, i, p, i, bufPtr(ancID), segExpr, p, i, p, i)
				}
			} else {
				sz, _ := LayElemLayout(sl.HostShape, target)
				if sz > 0 {
					emit(ind, "memcpy(&%sscrH_%d[0], (const uint8_t*)%s + (size_t)(%s) * %du, %du);",
						p, i, bufPtr(ancID), segExpr, sz, sz)
				}
			}
		}
	}
	emitInstallScratch := func(ind int, idxExpr string) {
		for i, sl := range st.EvolveSlots {
			if sl.IsBuf {
				sz, _ := LayElemLayout(sl.ElemShape, target)
				if sz > 0 {
					emit(ind, "if (%sslotB_%d > 0u) { memcpy(%s, %sscrB_%d + (size_t)(%s) * %sslotB_%d, %sslotB_%d); }",
						p, i, bufPtr(sl.InID), p, i, idxExpr, p, i, p, i)
				}
			} else {
				sz, _ := LayElemLayout(sl.HostShape, target)
				if sz > 0 {
					emit(ind, "%s = %sscrH_%d[%s];", sl.InID, p, i, idxExpr)
				}
				emit(ind, "%s_flt = 0u;", sl.InID)
				if isCompositeHostFaultShape(sl.HostShape) {
					emit(ind, "memset(&%s_eflt, 0, sizeof(%s_eflt));", sl.InID, sl.InID)
				}
			}
		}
	}
	emitCaptureScratch := func(ind int, idxExpr string) {
		for i, sl := range st.EvolveSlots {
			if sl.IsBuf {
				sz, _ := LayElemLayout(sl.ElemShape, target)
				if sz > 0 {
					emit(ind, "if (%sslotB_%d > 0u) { memcpy(%sscrB_%d + (size_t)(%s) * %sslotB_%d, %s, %sslotB_%d); }",
						p, i, p, i, idxExpr, p, i, bufPtr(sl.InID), p, i)
				}
			} else {
				sz, _ := LayElemLayout(sl.HostShape, target)
				if sz > 0 {
					emit(ind, "%sscrH_%d[%s] = %s;", p, i, idxExpr, sl.InID)
				}
			}
		}
	}
	emitAdvanceSteps := func(ind int, countExpr string, tag string) error {
		emit(ind, "for (int32_t %s = 0; %s < (%s) && !%sfailed; %s++) {", tag, tag, countExpr, p, tag)
		sub := ind + 1
		emit(sub, "uint32_t %s_sf = *(%s); *(%s) = 0u;", tag, faultPtr, faultPtr)
		if err := emitStepFwd(sub); err != nil {
			return err
		}
		flushGPU(sub)
		emit(sub, "uint32_t %s_ef = *(%s); *(%s) |= %s_sf;", tag, faultPtr, faultPtr, tag)
		emit(sub, "if (%s_ef != 0u) { %sflt |= %s_ef; %sfailed = 1; break; }", tag, p, tag, p)
		emitParallelSlotUpdate(sub, st.EvolveSlots, tag, p+"flt")
		emit(ind, "}")
		return nil
	}

	emit(in2, "for (int32_t %sseg = %snumAnc - 1; %sseg >= 0 && !%sfailed; %sseg--) {", p, p, p, p, p)
	in3 := indent + 3
	emit(in3, "int32_t %ssegStart = (int32_t)(((int64_t)%sseg * (int64_t)%ssteps) / (int64_t)%snumAnc);", p, p, p, p)
	emit(in3, "int32_t %ssegEnd = (%sseg + 1 < %snumAnc) ? (int32_t)(((int64_t)(%sseg + 1) * (int64_t)%ssteps) / (int64_t)%snumAnc) : %ssteps;",
		p, p, p, p, p, p, p)
	emit(in3, "int32_t %stop = 0;", p)
	emitLoadAnchorToScratch0(in3, p+"seg")
	emit(in3, "%ssnapStep[0] = %ssegStart;", p, p)
	emit(in3, "for (int32_t %st = %ssegEnd - 1; %st >= %ssegStart && !%sfailed; %st--) {", p, p, p, p, p, p)
	in4 := indent + 4
	emit(in4, "while (%stop > 0 && %ssnapStep[%stop] > %st) { %stop--; }", p, p, p, p, p)
	emit(in4, "int %sloaded = 0;", p)
	emit(in4, "while (%ssnapStep[%stop] < %st && !%sfailed) {", p, p, p, p)
	in5 := indent + 5
	emit(in5, "int32_t %scur = %ssnapStep[%stop];", p, p, p)
	emit(in5, "int32_t %srem = %st - %scur;", p, p, p)
	emit(in5, "int32_t %sfree = (%d - 1) - %stop;", p, C, p)
	emit(in5, "int %sisFinal = (%sfree <= 0 || %srem <= 1) ? 1 : 0;", p, p, p)
	emit(in5, "int32_t %sadv = %sisFinal ? %srem : lam_revolve_opt_advance(%srem, %sfree);", p, p, p, p, p)
	emitInstallScratch(in5, p+"top")
	if err := emitAdvanceSteps(in5, p+"adv", p+"ac"); err != nil {
		return err
	}
	emit(in5, "if (%sisFinal) { %sloaded = 1; break; }", p, p)
	emit(in5, "if (%sfailed) break;", p)
	emit(in5, "%stop++;", p)
	emitCaptureScratch(in5, p+"top")
	emit(in5, "%ssnapStep[%stop] = %scur + %sadv;", p, p, p, p)
	emit(in4, "}")
	emit(in4, "if (%sfailed) break;", p)
	emit(in4, "if (!%sloaded) {", p)
	emitInstallScratch(in4+1, p+"top")
	emit(in4, "}")
	// Single-step backward VJP at `state[t]`:
	emit(in4, "uint32_t %sbsf = *(%s); *(%s) = 0u;", p, faultPtr, faultPtr)
	if err := emitStepBwd(in4); err != nil {
		return err
	}
	flushGPU(in4)
	emit(in4, "uint32_t %sbef = *(%s); *(%s) |= %sbsf;", p, faultPtr, faultPtr, p)
	emit(in4, "if (%sbef != 0u) { %sflt |= %sbef; %sfailed = 1; break; }", p, p, p, p)
	emitParallelSlotUpdate(in4, st.EvolveBwdCotSlots, p+"cb", p+"flt")
	for i, sl := range st.EvolveBwdOuterSlots {
		sh := sl.HostShape
		if sl.IsBuf {
			sh = sl.ElemShape
		}
		leaves := layFloatLeafLayouts(sh, target)
		sz, _ := LayElemLayout(sh, target)
		if len(leaves) > 0 && sz > 0 {
			if sl.IsBuf {
				nExpr := layDimCExpr(sl.Dim, hostExpr)
				emit(in4, "lam_accum_float_leaves(%s, %s, (int32_t)(%s), (size_t)%d, %solf_%d, %d, %d, &%sflt);",
					bufPtr(sl.OutID), bufPtr(sl.NextID), nExpr, sz, p, i, len(leaves), isTargetCInt, p)
			} else {
				emit(in4, "lam_accum_float_leaves(&%s, &%s, 1, (size_t)%d, %solf_%d, %d, %d, &%sflt);",
					sl.OutID, sl.NextID, sz, p, i, len(leaves), isTargetCInt, p)
				emit(in4, "%sflt |= %s_flt;", p, sl.NextID)
			}
		}
	}
	emit(in3, "}")
	emit(in2, "}")
	for i, sl := range st.EvolveSlots {
		if sl.IsBuf {
			if sz, _ := LayElemLayout(sl.ElemShape, target); sz > 0 {
				emit(in2, "free(%sscrB_%d);", p, i)
			}
		} else {
			if sz, _ := LayElemLayout(sl.HostShape, target); sz > 0 {
				emit(in2, "free(%sscrH_%d);", p, i)
			}
		}
	}
	emit(in2, "free(%ssnapStep);", p)
	emit(in1, "}")
	emit(in1, "*(%s) |= %sflt;", faultPtr, p)
	for _, sl := range st.EvolveBwdCotSlots {
		if sl.IsBuf {
			copyBuf(in1, sl.OutID, sl.InID, sl.ElemShape, sl.Dim)
		} else {
			copyHost(in1, sl.OutID, sl.InID, sl.HostShape, p+"flt")
		}
	}
	for _, sl := range st.EvolveBwdOuterSlots {
		if !sl.IsBuf {
			emit(in1, "%s_flt |= %sflt;", sl.OutID, p)
			if isCompositeHostFaultShape(sl.HostShape) {
				emit(in1, "%s_eflt.top |= %sflt;", sl.OutID, p)
			}
		}
	}
	emit(indent, "}")
	return nil
}
