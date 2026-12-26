package ast

import (
	"fmt"
	"sort"
	"strings"
)

// =============================================================================
// Numeric Unification, `.lam` Call-Site Abstract Inference, & Monomorphization
// =============================================================================

func unifyBinaryNumericOp(op PrimOp, lt, rt LayType) (LayType, error) {
	lt = lt.Deref()
	rt = rt.Deref()

	if lt.Kind == LayI32 && rt.Kind == LayI32 {
		return LayType{Kind: LayI32}, nil
	}
	if op == OpMod {
		return LayType{}, fmt.Errorf("'%%' requires I32 integer operands, got '%s' and '%s'", lt.String(), rt.String())
	}
	if lt.IsFloatScalar() && rt.IsFloatScalar() {
		return unifyLayTypes(lt, rt)
	}
	// §5.1: mixed `I32` / `Float` promotes `I32` to the float's precision!
	if lt.Kind == LayI32 && rt.IsFloatScalar() {
		return rt, nil
	}
	if lt.IsFloatScalar() && rt.Kind == LayI32 {
		return lt, nil
	}
	return LayType{}, fmt.Errorf("operator '%s' requires matching numeric operands, got '%s' and '%s'",
		op.Format(DialectScala), lt.String(), rt.String())
}

func verifyStructuralEqualityTypes(lt, rt LayType) error {
	lt = lt.Deref()
	rt = rt.Deref()
	if lt.Kind == LayOpaqueTape || rt.Kind == LayOpaqueTape {
		return fmt.Errorf("structural equality ('=='/'!=') is not defined on opaque type '%s'", lt.String())
	}
	if !lt.IsValueType() || !rt.IsValueType() {
		return fmt.Errorf("structural equality ('=='/'!=') is only defined on per-thread value types, got '%s' and '%s'", lt.String(), rt.String())
	}
	if (lt.Kind == LayI32 && rt.IsFloatScalar()) || (lt.IsFloatScalar() && rt.Kind == LayI32) {
		return nil
	}
	switch lt.Kind {
	case LayTuple:
		if rt.Kind != LayTuple || len(lt.Elems) != len(rt.Elems) {
			return fmt.Errorf("cannot compare '%s' and '%s'", lt.String(), rt.String())
		}
		for i := range lt.Elems {
			if err := verifyStructuralEqualityTypes(lt.Elems[i], rt.Elems[i]); err != nil {
				return err
			}
		}
		return nil
	case LayStruct:
		if rt.Kind != LayStruct || lt.StructName != rt.StructName || len(lt.Fields) != len(rt.Fields) {
			return fmt.Errorf("cannot compare '%s' and '%s'", lt.String(), rt.String())
		}
		for i := range lt.Fields {
			if err := verifyStructuralEqualityTypes(lt.Fields[i].Type, rt.Fields[i].Type); err != nil {
				return err
			}
		}
		return nil
	case LayArr:
		return fmt.Errorf("structural equality ('=='/'!=') is defined on scalars, tuples, and value case classes, not '%s'", lt.String())
	}
	_, err := unifyLayTypes(lt, rt)
	return err
}

func castLayTypePrecision(t LayType, target LayType) (LayType, error) {
	t = t.Deref()
	switch t.Kind {
	case LayF32, LayF64, LayFloatLit:
		return target, nil
	case LayTypeVar:
		if t.VarBound == ScalaBoundFloat {
			return target, nil
		}
		return LayType{}, fmt.Errorf("cannot apply precision conversion to abstract '[%s: Val]'", t.VarName)
	case LayI32:
		return target, nil
	case LayBool:
		return LayType{}, fmt.Errorf("cannot convert Bool to %s", target.String())
	case LayTuple:
		els := make([]LayType, len(t.Elems))
		for i, el := range t.Elems {
			ce, err := castLayTypePrecisionElem(el, target)
			if err != nil {
				return LayType{}, err
			}
			els[i] = ce
		}
		return LayType{Kind: LayTuple, Elems: els}, nil
	case LayArr:
		ce, err := castLayTypePrecisionElem(*t.Elem, target)
		if err != nil {
			return LayType{}, err
		}
		return LayType{Kind: LayArr, Elem: &ce, ArrLen: t.ArrLen}, nil
	case LayStruct:
		// If `t` is a fixed-layout companion-refined `.lay` struct (like `PanelGeom`), float fields cannot change precision
		// unless already matching `target`!
		ci := (*scalaLayClassInfo)(nil)
		flds := make([]LayStructField, len(t.Fields))
		for i, f := range t.Fields {
			cf, err := castLayTypePrecisionElem(f.Type, target)
			if err != nil {
				return LayType{}, err
			}
			flds[i] = LayStructField{Name: f.Name, Type: cf}
		}
		_ = ci
		var targs []LayType
		for _, ta := range t.TypeArgs {
			cta, err := castLayTypePrecisionElem(ta, target)
			if err != nil {
				return LayType{}, err
			}
			targs = append(targs, cta)
		}
		out := t
		out.TypeArgs = targs
		out.Fields = flds
		return out, nil
	}
	return LayType{}, fmt.Errorf("'.to%s' is only defined on scalars, tuples, Arrs, and value case classes, got '%s'", target.String(), t.String())
}

// castLayTypePrecisionElem converts float leaves recursively while leaving `I32` and `Bool` fields unchanged (§5.1 line 278).
func castLayTypePrecisionElem(t LayType, target LayType) (LayType, error) {
	t = t.Deref()
	switch t.Kind {
	case LayI32, LayBool:
		return t, nil
	default:
		return castLayTypePrecision(t, target)
	}
}

func countPureFloatLeaves(t LayType) (count int, prec LayType, ok bool) {
	t = t.Deref()
	switch t.Kind {
	case LayF32, LayF64, LayFloatLit:
		return 1, t, true
	case LayTypeVar:
		if t.VarBound == ScalaBoundFloat {
			return 1, t, true
		}
		return 0, LayType{}, false
	case LayTuple:
		tot := 0
		var curPrec LayType
		hasPrec := false
		for _, el := range t.Elems {
			c, p, subOK := countPureFloatLeaves(el)
			if !subOK {
				return 0, LayType{}, false
			}
			tot += c
			if !hasPrec {
				curPrec = p
				hasPrec = true
			} else {
				u, err := unifyLayTypes(curPrec, p)
				if err != nil {
					return 0, LayType{}, false
				}
				curPrec = u
			}
		}
		return tot, curPrec, hasPrec
	case LayArr:
		c, p, subOK := countPureFloatLeaves(*t.Elem)
		if !subOK {
			return 0, LayType{}, false
		}
		return c * t.ArrLen, p, true
	case LayStruct:
		tot := 0
		var curPrec LayType
		hasPrec := false
		for _, f := range t.Fields {
			c, p, subOK := countPureFloatLeaves(f.Type)
			if !subOK {
				return 0, LayType{}, false
			}
			tot += c
			if !hasPrec {
				curPrec = p
				hasPrec = true
			} else {
				u, err := unifyLayTypes(curPrec, p)
				if err != nil {
					return 0, LayType{}, false
				}
				curPrec = u
			}
		}
		return tot, curPrec, hasPrec
	}
	return 0, LayType{}, false
}

func (bc *layBodyChecker) verifyAdditiveSumType(t LayType, site Expr) error {
	t = t.Deref()
	switch t.Kind {
	case LayF32, LayF64, LayFloatLit, LayI32:
		return nil
	case LayTypeVar:
		if t.VarBound == ScalaBoundFloat {
			return nil
		}
		return bc.errAtExpr(site, "'.sum' requires numeric scalar, tuple, or additive case class elements, got abstract '[%s: Val]'", t.VarName)
	case LayTuple:
		for _, el := range t.Elems {
			if err := bc.verifyAdditiveSumType(el, site); err != nil {
				return err
			}
		}
		return nil
	case LayStruct:
		// Must define `+` (either in `.lam` or `.lay`) AND all leaves must be numeric (`F32`, `F64`, `I32`, `T: Float`)!
		_, hasLayAdd := bc.chk.layInstMethods[t.StructName+">>+"]
		_, hasLamAdd := bc.chk.lamInstMethods[t.StructName+">>+"]
		if !hasLayAdd && !hasLamAdd {
			return bc.errAtExpr(site, "'.sum' on case class '%s' requires '%s' to define 'def +(o)'", t.String(), t.StructName)
		}
		for _, f := range t.Fields {
			if err := bc.verifyAdditiveSumType(f.Type, site); err != nil {
				return err
			}
		}
		return nil
	}
	return bc.errAtExpr(site, "'.sum' is not supported on element type '%s'", t.String())
}

// =============================================================================
// `.lam` Abstract Type Specializer & Dual-Span Float Literal Range Guard
// =============================================================================

type lamInferVal struct {
	ty                LayType
	constInt          *int
	subULPLit         *subULPLitOrigin
	subULPTracker     *subULPValUseTracker
	isQuot            bool
	quotPars          []string
	quotBody          *Body
	quotEnv           *lamInferEnv
	quotStack         map[string]bool
	quotSpecLits      map[*Expr]*layFloatMeta
	quotSpecSelPrec   map[*Expr]*layFloatMeta
	quotSpecConst     map[*Expr]LayType
	quotSpecCalls     map[*Expr]lamCallSpecRecord
}

type lamInferEnv struct {
	vars    map[string]lamInferVal
	hasSelf bool
	self    lamInferVal
}

func (e *lamInferEnv) clone() *lamInferEnv {
	out := &lamInferEnv{
		vars:    make(map[string]lamInferVal, len(e.vars)),
		hasSelf: e.hasSelf,
		self:    e.self,
	}
	for k, v := range e.vars {
		out.vars[k] = v
	}
	return out
}

func collectAmbientFloatPrec(types ...LayType) (LayType, bool) {
	var found LayType
	has := false
	conflict := false
	var scan func(t LayType)
	scan = func(t LayType) {
		if conflict {
			return
		}
		t = t.Deref()
		switch t.Kind {
		case LayF32, LayF64:
			if !has {
				found = t
				has = true
			} else if found.Kind != t.Kind {
				conflict = true
			}
		case LayTypeVar:
			if t.VarBound == ScalaBoundFloat {
				if !has {
					found = t
					has = true
				} else if found.Kind != LayTypeVar || found.VarName != t.VarName {
					conflict = true
				}
			}
		case LayTuple:
			for _, el := range t.Elems {
				scan(el)
			}
		case LayArr:
			if t.Elem != nil {
				scan(*t.Elem)
			}
		case LayStruct:
			for _, f := range t.Fields {
				scan(f.Type)
			}
		}
	}
	for _, ty := range types {
		scan(ty)
	}
	if conflict || !has {
		return LayType{}, false
	}
	return found, true
}

func specializeUnconstrainedLamFloatLits(t LayType, ambient LayType) LayType {
	t = t.Deref()
	switch t.Kind {
	case LayFloatLit:
		u, err := unifyLayTypes(t, ambient)
		if err == nil {
			return u
		}
		return t
	case LayTuple:
		els := make([]LayType, len(t.Elems))
		for i, el := range t.Elems {
			els[i] = specializeUnconstrainedLamFloatLits(el, ambient)
		}
		return LayType{Kind: LayTuple, Elems: els}
	case LayArr:
		el := specializeUnconstrainedLamFloatLits(*t.Elem, ambient)
		return LayType{Kind: LayArr, Elem: &el, ArrLen: t.ArrLen}
	case LayStruct:
		targs := make([]LayType, len(t.TypeArgs))
		for i, ta := range t.TypeArgs {
			targs[i] = specializeUnconstrainedLamFloatLits(ta, ambient)
		}
		flds := make([]LayStructField, len(t.Fields))
		for i, f := range t.Fields {
			flds[i] = LayStructField{Name: f.Name, Type: specializeUnconstrainedLamFloatLits(f.Type, ambient)}
		}
		out := t
		out.TypeArgs = targs
		out.Fields = flds
		return out
	}
	return t
}

func (bc *layBodyChecker) inferLamConstAtSite(pkg *scalaLayPkg, cd ConstDecl, expected *LayType, site Expr) (LayType, error) {
	metaStart := len(bc.metas)
	valCopy := cd.Value.Clone()
	v, err := bc.evalLamExprAbstract(&valCopy, &lamInferEnv{vars: map[string]lamInferVal{}}, site)
	if err != nil {
		return LayType{}, bc.errAtExpr(site, "in .lam constant %s: %w", cd.Name, err)
	}
	outTy := v.ty.Deref()
	if expected != nil {
		if u, uErr := unifyLayTypes(outTy, *expected); uErr == nil {
			outTy = u
		}
		if amb, ok := collectAmbientFloatPrec(*expected); ok {
			for _, m := range bc.metas[metaStart:] {
				if m.find().resolved == nil {
					_, _ = unifyLayTypes(LayType{Kind: LayFloatLit, Meta: m}, amb)
				}
			}
		}
	}
	return outTy.Deref(), nil
}

func unifyLamBranchTypes(a, b LayType) (LayType, error) {
	a = a.Deref()
	b = b.Deref()
	if a.Kind == LayI32 && b.IsFloatScalar() {
		return b, nil
	}
	if b.Kind == LayI32 && a.IsFloatScalar() {
		return a, nil
	}
	if a.Kind == LayTuple && b.Kind == LayTuple && len(a.Elems) == len(b.Elems) {
		els := make([]LayType, len(a.Elems))
		for i := range a.Elems {
			u, err := unifyLamBranchTypes(a.Elems[i], b.Elems[i])
			if err != nil {
				return LayType{}, err
			}
			els[i] = u
		}
		return LayType{Kind: LayTuple, Elems: els}, nil
	}
	if a.Kind == LayArr && b.Kind == LayArr && a.ArrLen == b.ArrLen {
		el, err := unifyLamBranchTypes(*a.Elem, *b.Elem)
		if err != nil {
			return LayType{}, err
		}
		return LayType{Kind: LayArr, Elem: &el, ArrLen: a.ArrLen}, nil
	}
	return unifyLayTypes(a, b)
}

func (bc *layBodyChecker) cloneLamCallStack() map[string]bool {
	out := make(map[string]bool, len(bc.lamCallStack))
	for k, v := range bc.lamCallStack {
		if v {
			out[k] = true
		}
	}
	return out
}

func (bc *layBodyChecker) evalQuotBodyAbstract(q lamInferVal, qe *lamInferEnv, site Expr) (lamInferVal, error) {
	if q.quotStack != nil {
		prev := bc.lamCallStack
		next := make(map[string]bool, len(q.quotStack))
		for k, v := range q.quotStack {
			if v {
				next[k] = true
			}
		}
		bc.lamCallStack = next
		defer func() { bc.lamCallStack = prev }()
	}
	prevLits, prevSelPrec, prevConsts, prevCalls := bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls
	bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls = q.quotSpecLits, q.quotSpecSelPrec, q.quotSpecConst, q.quotSpecCalls
	defer func() {
		bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls = prevLits, prevSelPrec, prevConsts, prevCalls
	}()
	prevLocals := bc.activeLocalVals
	if len(prevLocals) > 0 && len(q.quotPars) > 0 {
		trimmed := cloneLocalValExprs(prevLocals)
		for _, pn := range q.quotPars {
			delete(trimmed, pn)
		}
		bc.activeLocalVals = trimmed
		defer func() { bc.activeLocalVals = prevLocals }()
	}
	return bc.evalLamBodyAbstract(q.quotBody, qe, site)
}

func (bc *layBodyChecker) inferLamMethodAtSite(
	pkg *scalaLayPkg,
	md MethodDecl,
	hasSelf bool,
	selfTy LayType,
	argTypes []LayType,
	expected *LayType,
	site Expr,
) (LayType, error) {
	argVals := make([]lamInferVal, len(argTypes))
	for i, t := range argTypes {
		argVals[i] = lamInferVal{ty: t}
	}
	return bc.inferLamMethodValsAtSite(pkg, md, hasSelf, selfTy, argVals, expected, site)
}

func (bc *layBodyChecker) inferLamMethodValsAtSite(
	pkg *scalaLayPkg,
	md MethodDecl,
	hasSelf bool,
	selfTy LayType,
	argVals []lamInferVal,
	expected *LayType,
	site Expr,
) (LayType, error) {
	key := md.Key()
	if bc.lamCallStack[key] {
		return LayType{}, bc.errAtExpr(site, "recursive .lam call cycle involving %q", key)
	}
	if len(argVals) != len(md.Params) {
		return LayType{}, bc.errAtExpr(site, ".lam function %q expects %d arguments, got %d", md.Selector, len(md.Params), len(argVals))
	}
	bc.lamCallStack[key] = true
	mLabel := md.Selector
	if md.IsInstance && md.Receiver != "" {
		mLabel = md.Receiver + "." + md.Selector
	}
	bc.lamMethodOrder = append(bc.lamMethodOrder, mLabel)
	defer func() {
		bc.lamCallStack[key] = false
		bc.lamMethodOrder = bc.lamMethodOrder[:len(bc.lamMethodOrder)-1]
	}()

	metaStart := len(bc.metas)
	env := &lamInferEnv{vars: make(map[string]lamInferVal, len(md.Params))}
	if hasSelf {
		env.hasSelf = true
		env.self = lamInferVal{ty: selfTy}
	}
	for i, pn := range md.Params {
		env.vars[pn] = argVals[i]
	}
	prevCallLocals := bc.activeLocalVals
	bc.activeLocalVals = nil
	defer func() { bc.activeLocalVals = prevCallLocals }()

	bodyCopy := md.Body.Clone()
	res, err := bc.evalLamBodyAbstract(&bodyCopy, env, site)
	if err != nil {
		return LayType{}, bc.errAtExpr(site, "specializing .lam '%s': %w", md.Selector, err)
	}
	outTy := res.ty.Deref()
	if expected != nil {
		if u, uErr := unifyLayTypes(outTy, *expected); uErr == nil {
			outTy = u
		}
	}
	// §2.2 line 53: if any `FloatLit` leaves remain unconstrained on the return value or internal .lam bindings, fall back to the call's ambient float precision if all float inputs agree!
	var ambientInputs []LayType
	if hasSelf {
		ambientInputs = append(ambientInputs, selfTy)
	}
	for _, av := range argVals {
		if !av.isQuot {
			ambientInputs = append(ambientInputs, av.ty)
		}
	}
	if expected != nil {
		ambientInputs = append(ambientInputs, *expected)
	}
	if amb, ok := collectAmbientFloatPrec(ambientInputs...); ok {
		outTy = specializeUnconstrainedLamFloatLits(outTy, amb)
		for _, m := range bc.metas[metaStart:] {
			if m.find().resolved == nil {
				_, _ = unifyLayTypes(LayType{Kind: LayFloatLit, Meta: m}, amb)
			}
		}
	}
	return outTy.Deref(), nil
}

func (bc *layBodyChecker) evalLamBodyAbstract(b *Body, env *lamInferEnv, site Expr) (lamInferVal, error) {
	if bc.lamAbstractDepth >= 128 {
		return lamInferVal{}, fmt.Errorf("higher-order .lam closure expansion exceeded maximum depth (self-application or recursive closure is not supported)")
	}
	bc.lamAbstractDepth++
	defer func() { bc.lamAbstractDepth-- }()

	prevLocals, prevSafe := bc.activeLocalVals, bc.safeSubULPCmps
	bc.activeLocalVals = cloneLocalValExprs(prevLocals)
	bc.safeSubULPCmps = markSafeSubULPComparisons(b, prevLocals)
	defer func() {
		bc.activeLocalVals, bc.safeSubULPCmps = prevLocals, prevSafe
	}()

	scope := env.clone()
	for i := range b.Assigns {
		a := &b.Assigns[i]
		prevTr := bc.curValTracker
		tr := &subULPValUseTracker{}
		bc.curValTracker = tr
		val, err := bc.evalLamExprAbstract(&a.Value, scope, site)
		bc.curValTracker = prevTr
		if err != nil {
			return lamInferVal{}, err
		}
		var boundTr *subULPValUseTracker
		if tr.hasCand {
			boundTr = tr
		}
		if a.Var != "" {
			val.subULPTracker = boundTr
			scope.vars[a.Var] = val
			bc.activeLocalVals[a.Var] = a.Value
		} else {
			ut := val.ty.Deref()
			if ut.Kind == LayStruct {
				return lamInferVal{}, fmt.Errorf("cannot destructure nominal case class %s with 'val (...) ='", ut.StructName)
			}
			if ut.Kind != LayTuple || len(ut.Elems) != len(a.TuplePat) {
				return lamInferVal{}, fmt.Errorf("tuple pattern of %d elements cannot destructure '%s'", len(a.TuplePat), ut.String())
			}
			for i, vn := range a.TuplePat {
				scope.vars[vn] = lamInferVal{ty: ut.Elems[i], subULPTracker: boundTr}
				delete(bc.activeLocalVals, vn)
			}
		}
	}
	return bc.evalLamExprAbstract(&b.Result, scope, site)
}

func (bc *layBodyChecker) lookupGlobalLamConst(sym string) (ConstDecl, bool) {
	for _, lp := range bc.chk.allPkgs {
		for _, cd := range lp.lamConsts {
			if cd.Name == sym {
				return *cd, true
			}
		}
	}
	return ConstDecl{}, false
}

func (bc *layBodyChecker) lookupGlobalLamModuleMethod(modName, sel string) (*scalaLayPkg, MethodDecl, bool) {
	for _, lp := range bc.chk.allPkgs {
		if lp.modName == modName {
			if md, ok := lp.lamDefs[sel]; ok {
				return lp, md, true
			}
		}
	}
	return nil, MethodDecl{}, false
}

func (bc *layBodyChecker) lookupGlobalLamShape(name string) (*scalaLayClassInfo, ShapeDecl, bool) {
	if ci, ok := bc.chk.classesByName[name]; ok && (ci.isAutoLam || ci.refinesLam) {
		return ci, ci.lamDecl, true
	}
	for _, lp := range bc.chk.allPkgs {
		if sh, ok := lp.lamShapes[name]; ok {
			return nil, sh, true
		}
	}
	return nil, ShapeDecl{}, false
}

func (bc *layBodyChecker) constructLamShapeAbstract(name string, args []lamInferVal) (LayType, error) {
	ci, lamSh, ok := bc.lookupGlobalLamShape(name)
	if !ok {
		return LayType{}, fmt.Errorf("unknown .lam case class %q", name)
	}
	if len(args) != len(lamSh.Slots) {
		return LayType{}, fmt.Errorf("case class %s expects %d arguments, got %d", name, len(lamSh.Slots), len(args))
	}
	argTypes := make([]LayType, len(args))
	for i := range args {
		if args[i].isQuot {
			return LayType{}, fmt.Errorf("case class %s cannot hold a closure/lambda", name)
		}
		argTypes[i] = args[i].ty.Deref()
	}

	// If `ci != nil && ci.refinesLam`, unify against the companion `.lay` heterogeneous layout when compatible,
	// while still allowing uniform/other `.lam`-internal instantiations (e.g. `Dual2[F32]` vs `PanelGeom`)!
	if ci != nil && ci.refinesLam && len(ci.fields) == len(argTypes) {
		allMatch := true
		flds := make([]LayStructField, len(ci.fields))
		for i, f := range ci.fields {
			u, err := unifyLayTypes(argTypes[i], f.Type)
			if err != nil {
				allMatch = false
				break
			}
			flds[i] = LayStructField{Name: f.Name, Type: u}
		}
		if allMatch {
			return LayType{
				Kind:       LayStruct,
				StructName: name,
				StructPkg:  ci.pkg.pkgName,
				Fields:     flds,
			}, nil
		}
	}

	// Unify any `LayFloatLit` leaves across slots when all concrete float arguments agree on precision (`F32` or `F64`):
	if amb, okAmb := collectAmbientFloatPrec(argTypes...); okAmb {
		for i := range argTypes {
			argTypes[i] = specializeUnconstrainedLamFloatLits(argTypes[i], amb)
		}
	}

	flds := make([]LayStructField, len(lamSh.Slots))
	allEqual := len(argTypes) > 0
	for i, sl := range lamSh.Slots {
		flds[i] = LayStructField{Name: sl.Name, Type: argTypes[i]}
		if i > 0 {
			if u, err := unifyLayTypes(argTypes[0], argTypes[i]); err == nil {
				argTypes[0] = u
				flds[0].Type = u
				flds[i].Type = u
			} else {
				allEqual = false
			}
		}
	}
	var targs []LayType
	isAuto := ci != nil && ci.isAutoLam && allEqual
	if isAuto {
		targs = []LayType{argTypes[0].Deref()}
	}
	return LayType{
		Kind:       LayStruct,
		StructName: name,
		IsAutoLam:  isAuto,
		TypeArgs:   targs,
		Fields:     flds,
	}, nil
}

func (bc *layBodyChecker) evalLamExprAbstract(ep *Expr, env *lamInferEnv, site Expr) (lamInferVal, error) {
	e := *ep
	switch e.Kind {
	case ExprInt:
		iv := int(e.IntVal)
		return lamInferVal{ty: LayType{Kind: LayI32}, constInt: &iv}, nil

	case ExprFloat:
		var litOrig *subULPLitOrigin
		if isSubULPF32LitValue(e.FloatVal) {
			litOrig = &subULPLitOrigin{
				Val:       e.FloatVal,
				File:      e.File,
				Line:      e.Line,
				Col:       e.Col,
				FromLam:   true,
				LamMethod: bc.currentLamMethodLabel(),
			}
		}
		if e.FloatSuffix == 'f' {
			return lamInferVal{ty: LayType{Kind: LayF32}, subULPLit: litOrig}, nil
		}
		if e.FloatSuffix == 'd' {
			return lamInferVal{ty: LayType{Kind: LayF64}, subULPLit: litOrig}, nil
		}
		callF := site.File
		if callF == "" {
			callF = bc.defaultFile
		}
		m := bc.freshFloatMeta(callF, site.Line, site.Col)
		m.callFile = callF
		m.callLine = site.Line
		m.callCol = site.Col
		var gCopy []laySelectPrecGuard
		if len(bc.curPrecGuards) > 0 {
			gCopy = append([]laySelectPrecGuard(nil), bc.curPrecGuards...)
		}
		m.lamSpans = []layLamLitSpan{{
			Val:    e.FloatVal,
			File:   e.File,
			Line:   e.Line,
			Col:    e.Col,
			Guards: gCopy,
		}}
		if bc.lamSpecLits != nil {
			bc.lamSpecLits[ep] = m
		}
		return lamInferVal{ty: LayType{Kind: LayFloatLit, Meta: m}, subULPLit: litOrig}, nil

	case ExprBool:
		return lamInferVal{ty: LayType{Kind: LayBool}}, nil

	case ExprSelf:
		if !env.hasSelf {
			return lamInferVal{}, fmt.Errorf("'this' used outside instance method")
		}
		return env.self, nil

	case ExprIdent:
		if e.IsConst {
			cd, ok := bc.lookupGlobalLamConst(e.Sym)
			if !ok {
				return lamInferVal{}, fmt.Errorf("unknown .lam constant %q", e.Sym)
			}
			valCopy := cd.Value.Clone()
			savedLits, savedSel, savedConsts, savedCalls := bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls
			bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls = nil, nil, nil, nil
			cv, err := bc.evalLamExprAbstract(&valCopy, &lamInferEnv{vars: map[string]lamInferVal{}}, site)
			bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls = savedLits, savedSel, savedConsts, savedCalls
			if err != nil {
				return lamInferVal{}, err
			}
			if bc.lamSpecConsts != nil {
				bc.lamSpecConsts[ep] = cv.ty
			}
			return cv, nil
		}
		v, ok := env.vars[e.Sym]
		if !ok {
			return lamInferVal{}, fmt.Errorf("unbound .lam variable %q", e.Sym)
		}
		if v.subULPTracker != nil {
			if bc.curValTracker != nil {
				bc.curValTracker.hasCand = true
			}
			v.subULPTracker.recordUse(bc.curValTracker, bc.copyActivePrecGuards())
		}
		return v, nil

	case ExprTuple:
		els := make([]LayType, len(ep.Tuple))
		for i := range ep.Tuple {
			v, err := bc.evalLamExprAbstract(&ep.Tuple[i], env, site)
			if err != nil {
				return lamInferVal{}, err
			}
			els[i] = v.ty
		}
		return lamInferVal{ty: LayType{Kind: LayTuple, Elems: els}}, nil

	case ExprBlock:
		var bp *Body
		if ep.BlockBody != nil {
			bp = ep.BlockBody
		} else {
			empty := Body{}
			bp = &empty
		}
		return lamInferVal{
			isQuot:          true,
			quotPars:        ep.BlockPars,
			quotBody:        bp,
			quotEnv:         env.clone(),
			quotStack:       bc.cloneLamCallStack(),
			quotSpecLits:    bc.lamSpecLits,
			quotSpecSelPrec: bc.lamSpecSelectPrec,
			quotSpecConst:   bc.lamSpecConsts,
			quotSpecCalls:   bc.lamSpecCalls,
		}, nil

	case ExprSend:
		switch ep.SendKind {
		case SendShapeCtor:
			args := make([]lamInferVal, len(ep.Args))
			for i := range ep.Args {
				av, err := bc.evalLamExprAbstract(&ep.Args[i], env, site)
				if err != nil {
					return lamInferVal{}, err
				}
				args[i] = av
			}
			shTy, err := bc.constructLamShapeAbstract(ep.TargetShape, args)
			if err != nil {
				return lamInferVal{}, err
			}
			return lamInferVal{ty: shTy}, nil

		case SendModuleMethod:
			pkg, md, ok := bc.lookupGlobalLamModuleMethod(ep.TargetModule, ep.Selector)
			if !ok {
				return lamInferVal{}, fmt.Errorf("unknown .lam function '%s.%s'", ep.TargetModule, ep.Selector)
			}
			argVals := make([]lamInferVal, len(ep.Args))
			for i := range ep.Args {
				av, err := bc.evalLamExprAbstract(&ep.Args[i], env, site)
				if err != nil {
					return lamInferVal{}, err
				}
				argVals[i] = av
			}
			callArgs, err := ReorderNamedArgs(md.Params, argVals, ep.ArgNames, md.Key())
			if err != nil {
				return lamInferVal{}, err
			}
			savedLits, savedSel, savedConsts, savedCalls := bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls
			bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls = nil, nil, nil, nil
			retTy, err := bc.inferLamMethodValsAtSite(pkg, md, false, LayType{}, callArgs, nil, site)
			bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls = savedLits, savedSel, savedConsts, savedCalls
			if err != nil {
				return lamInferVal{}, err
			}
			if bc.lamSpecCalls != nil {
				anyQuot := false
				argTypes := make([]LayType, len(callArgs))
				for i, ca := range callArgs {
					if ca.isQuot {
						anyQuot = true
					}
					argTypes[i] = ca.ty
				}
				if !anyQuot {
					bc.lamSpecCalls[ep] = lamCallSpecRecord{md: md, argTypes: argTypes, retTy: retTy}
				}
			}
			return lamInferVal{ty: retTy}, nil
		}

		op := ep.EffectiveOp()
		if op == OpSelectPrec {
			callF := site.File
			if callF == "" {
				callF = bc.defaultFile
			}
			precMeta := bc.freshFloatMeta(callF, site.Line, site.Col)
			precMeta.callFile = callF
			precMeta.callLine = site.Line
			precMeta.callCol = site.Col
			precTy := LayType{Kind: LayFloatLit, Meta: precMeta}
			if bc.lamSpecSelectPrec != nil {
				bc.lamSpecSelectPrec[ep] = precMeta
			}
			prevGuards := bc.curPrecGuards
			bc.curPrecGuards = append(append([]laySelectPrecGuard(nil), prevGuards...), laySelectPrecGuard{Meta: precMeta, Arm: 32})
			v0, err0 := bc.evalLamExprAbstract(&ep.Args[0], env, site)
			bc.curPrecGuards = append(append([]laySelectPrecGuard(nil), prevGuards...), laySelectPrecGuard{Meta: precMeta, Arm: 64})
			v1, err1 := bc.evalLamExprAbstract(&ep.Args[1], env, site)
			bc.curPrecGuards = prevGuards
			if err0 != nil {
				return lamInferVal{}, err0
			}
			if err1 != nil {
				return lamInferVal{}, err1
			}
			outTy, err := bc.liftSelectPrecArmTypes(v0.ty, v1.ty, precTy)
			if err != nil {
				return lamInferVal{}, err
			}
			if precMeta.find().resolved == nil && !layTypeContainsFloatMeta(outTy, precMeta) {
				var ambientCandidates []LayType
				if env.hasSelf && !env.self.isQuot {
					ambientCandidates = append(ambientCandidates, env.self.ty)
				}
				for _, b := range env.vars {
					if !b.isQuot {
						ambientCandidates = append(ambientCandidates, b.ty)
					}
				}
				if amb, ok := collectAmbientFloatPrec(ambientCandidates...); ok {
					_, _ = unifyLayTypes(precTy, amb)
				}
			}
			return lamInferVal{ty: outTy}, nil
		}
		if op == OpArrLit {
			var common LayType
			for i := range ep.Args {
				av, err := bc.evalLamExprAbstract(&ep.Args[i], env, site)
				if err != nil {
					return lamInferVal{}, err
				}
				if i == 0 {
					common = av.ty
				} else {
					u, err := unifyLayTypes(common, av.ty)
					if err != nil {
						return lamInferVal{}, err
					}
					common = u
				}
			}
			return lamInferVal{ty: LayType{Kind: LayArr, Elem: &common, ArrLen: len(ep.Args)}}, nil
		}

		recv, err := bc.evalLamExprAbstract(ep.Receiver, env, site)
		if err != nil {
			return lamInferVal{}, err
		}
		rt := recv.ty.Deref()

		if op == OpTupleProj {
			if rt.Kind != LayTuple || ep.TupleIdx < 1 || ep.TupleIdx > len(rt.Elems) {
				return lamInferVal{}, fmt.Errorf("invalid tuple projection ._%d on '%s'", ep.TupleIdx, rt.String())
			}
			return lamInferVal{ty: rt.Elems[ep.TupleIdx-1]}, nil
		}

		if op == OpIf && len(ep.Args) == 2 {
			if _, err := unifyLayTypes(rt, LayType{Kind: LayBool}); err != nil {
				return lamInferVal{}, fmt.Errorf("'if' condition must be Bool, got '%s'", rt.String())
			}
			tb, err := bc.evalLamExprAbstract(&ep.Args[0], env, site)
			if err != nil {
				return lamInferVal{}, err
			}
			fb, err := bc.evalLamExprAbstract(&ep.Args[1], env, site)
			if err != nil {
				return lamInferVal{}, err
			}
			tv, err := bc.evalLamBodyAbstract(tb.quotBody, tb.quotEnv, site)
			if err != nil {
				return lamInferVal{}, err
			}
			fv, err := bc.evalLamBodyAbstract(fb.quotBody, fb.quotEnv, site)
			if err != nil {
				return lamInferVal{}, err
			}
			u, err := unifyLamBranchTypes(tv.ty, fv.ty)
			if err != nil {
				return lamInferVal{}, err
			}
			return lamInferVal{ty: u}, nil
		}

		args := make([]lamInferVal, len(ep.Args))
		for i := range ep.Args {
			av, err := bc.evalLamExprAbstract(&ep.Args[i], env, site)
			if err != nil {
				return lamInferVal{}, err
			}
			args[i] = av
		}

		if recv.isQuot && (op == OpApplyQuot || op == OpAt) {
			if len(recv.quotPars) != len(args) {
				return lamInferVal{}, fmt.Errorf("lambda expects %d arguments, got %d", len(recv.quotPars), len(args))
			}
			qe := recv.quotEnv.clone()
			for i, p := range recv.quotPars {
				qe.vars[p] = args[i]
			}
			return bc.evalQuotBodyAbstract(recv, qe, site)
		}

		if op == OpCopy {
			if rt.Kind != LayStruct {
				return lamInferVal{}, fmt.Errorf("'.copy' requires a case class receiver, got '%s'", rt.String())
			}
			next := make([]lamInferVal, len(rt.Fields))
			for i, f := range rt.Fields {
				next[i] = lamInferVal{ty: f.Type}
			}
			for k, kw := range ep.Keywords {
				matched := false
				for i, f := range rt.Fields {
					if f.Name == kw {
						next[i] = args[k]
						matched = true
						break
					}
				}
				if !matched {
					return lamInferVal{}, fmt.Errorf("case class %s has no field %q in '.copy'", rt.StructName, kw)
				}
			}
			shTy, err := bc.constructLamShapeAbstract(rt.StructName, next)
			if err != nil {
				return lamInferVal{}, err
			}
			return lamInferVal{ty: shTy}, nil
		}

		effSel := ep.EffectiveSelector(DialectScala)
		// Field access on `LayStruct`:
		if rt.Kind == LayStruct && len(args) == 0 && op != OpToF32 && op != OpToF64 && op != OpSolves && op != OpCopy {
			for _, f := range rt.Fields {
				if f.Name == effSel {
					return lamInferVal{ty: f.Type}, nil
				}
			}
		}

		// User `.lam` method / operator overload on `rt`:
		if effSel != "" && (op == OpNone || rt.Kind == LayStruct) {
			lookupSel := effSel
			if op == OpNeg {
				lookupSel = "unary_-"
			}
			if md, ok := bc.chk.lookupLamInstanceMethod(rt, lookupSel); ok {
				callArgs, err := ReorderNamedArgs(md.Params, args, ep.ArgNames, md.Key())
				if err != nil {
					return lamInferVal{}, err
				}
				ownerPkg := bc.chk.findPkgByModName(md.Module)
				savedLits, savedSel, savedConsts, savedCalls := bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls
				bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls = nil, nil, nil, nil
				retTy, err := bc.inferLamMethodValsAtSite(ownerPkg, md, true, rt, callArgs, nil, site)
				bc.lamSpecLits, bc.lamSpecSelectPrec, bc.lamSpecConsts, bc.lamSpecCalls = savedLits, savedSel, savedConsts, savedCalls
				if err != nil {
					return lamInferVal{}, err
				}
				if bc.lamSpecCalls != nil {
					anyQuot := false
					argTypes := make([]LayType, len(callArgs))
					for i, ca := range callArgs {
						if ca.isQuot {
							anyQuot = true
						}
						argTypes[i] = ca.ty
					}
					if !anyQuot {
						bc.lamSpecCalls[ep] = lamCallSpecRecord{md: md, hasSelf: true, selfTy: rt, argTypes: argTypes, retTy: retTy}
					}
				}
				return lamInferVal{ty: retTy}, nil
			}
		}

		switch op {
		case OpToF32, OpToF64:
			target := LayType{Kind: LayF32}
			if op == OpToF64 {
				target = LayType{Kind: LayF64}
			}
			ct, err := castLayTypePrecision(rt, target)
			return lamInferVal{ty: ct}, err

		case OpToI32, OpFloorI32:
			if rt.Kind == LayI32 || rt.IsFloatScalar() {
				return lamInferVal{ty: LayType{Kind: LayI32}}, nil
			}
			return lamInferVal{}, fmt.Errorf("'%s' expects float or I32 scalar, got '%s'", op.Format(DialectScala), rt.String())

		case OpSin, OpCos, OpExp, OpSqrt, OpLn, OpRsqrt:
			if rt.Kind == LayI32 {
				m := bc.freshFloatMeta(site.File, site.Line, site.Col)
				return lamInferVal{ty: LayType{Kind: LayFloatLit, Meta: m}}, nil
			}
			if !rt.IsFloatScalar() {
				return lamInferVal{}, fmt.Errorf("'%s' expects float scalar, got '%s'", op.Format(DialectScala), rt.String())
			}
			return lamInferVal{ty: rt}, nil

		case OpAtan2:
			if len(ep.ArgNames) > 0 && ep.ArgNames[0] != "" && ep.ArgNames[0] != "x" {
				return lamInferVal{}, fmt.Errorf("'atan2' unknown named argument %q (expected 'x')", ep.ArgNames[0])
			}
			lhs := rt
			rhs := args[0].ty.Deref()
			if lhs.Kind == LayI32 {
				m := bc.freshFloatMeta(site.File, site.Line, site.Col)
				lhs = LayType{Kind: LayFloatLit, Meta: m}
			}
			if rhs.Kind == LayI32 {
				m := bc.freshFloatMeta(site.File, site.Line, site.Col)
				rhs = LayType{Kind: LayFloatLit, Meta: m}
			}
			if !lhs.IsFloatScalar() || !rhs.IsFloatScalar() {
				return lamInferVal{}, fmt.Errorf("'atan2' expects float scalars, got '%s' and '%s'", rt.String(), args[0].ty.String())
			}
			u, err := unifyLayTypes(lhs, rhs)
			return lamInferVal{ty: u}, err

		case OpNeg:
			if rt.Kind == LayI32 || rt.IsFloatScalar() {
				var ci *int
				if recv.constInt != nil {
					neg := -(*recv.constInt)
					ci = &neg
				}
				return lamInferVal{ty: rt, constInt: ci}, nil
			}
			return lamInferVal{}, fmt.Errorf("unary '-' expects numeric scalar, got '%s'", rt.String())

		case OpNot:
			_, err := unifyLayTypes(rt, LayType{Kind: LayBool})
			return lamInferVal{ty: LayType{Kind: LayBool}}, err

		case OpAnd, OpOr:
			if _, err := unifyLayTypes(rt, LayType{Kind: LayBool}); err != nil {
				return lamInferVal{}, err
			}
			if _, err := unifyLayTypes(args[0].ty, LayType{Kind: LayBool}); err != nil {
				return lamInferVal{}, err
			}
			return lamInferVal{ty: LayType{Kind: LayBool}}, nil

		case OpSelect:
			if _, err := unifyLayTypes(rt, LayType{Kind: LayBool}); err != nil {
				return lamInferVal{}, err
			}
			u, err := unifyLamBranchTypes(args[0].ty, args[1].ty)
			return lamInferVal{ty: u}, err

		case OpAdd, OpSub, OpMul, OpDiv, OpMod:
			if (rt.Kind == LayI32 || rt.IsFloatScalar()) && args[0].ty.Deref().Kind == LayStruct {
				opSym := op.Format(DialectScala)
				return lamInferVal{}, fmt.Errorf("scalar '%s.%s' expects a scalar operand, got '%s'; write scalar scaling with the case class on the left (e.g. 'v %s s')",
					rt.String(), opSym, args[0].ty.String(), opSym)
			}
			u, err := unifyBinaryNumericOp(op, rt, args[0].ty)
			return lamInferVal{ty: u}, err

		case OpLt, OpLe, OpGt, OpGe:
			numTy, err := unifyBinaryNumericOp(OpAdd, rt, args[0].ty)
			if err != nil {
				return lamInferVal{}, err
			}
			bc.maybeRecordSubULPComparison(ep, op, recv.subULPLit, args[0].subULPLit, numTy, true, site)
			return lamInferVal{ty: LayType{Kind: LayBool}}, nil

		case OpEq, OpNe:
			if err := verifyStructuralEqualityTypes(rt, args[0].ty); err != nil {
				return lamInferVal{}, err
			}
			return lamInferVal{ty: LayType{Kind: LayBool}}, nil

		case OpIota:
			if recv.constInt == nil || *recv.constInt < 1 {
				return lamInferVal{}, fmt.Errorf("'0 until K' in .lam requires a positive compile-time integer K >= 1")
			}
			el := LayType{Kind: LayI32}
			return lamInferVal{ty: LayType{Kind: LayArr, Elem: &el, ArrLen: *recv.constInt}}, nil

		case OpSize:
			if rt.Kind != LayArr {
				return lamInferVal{}, fmt.Errorf("'.size' expects Arr, got '%s'", rt.String())
			}
			k := rt.ArrLen
			return lamInferVal{ty: LayType{Kind: LayI32}, constInt: &k}, nil

		case OpAt:
			if rt.Kind != LayArr || len(args) != 1 {
				return lamInferVal{}, fmt.Errorf("array indexing expects Arr(i), got '%s'", rt.String())
			}
			if _, err := unifyLayTypes(args[0].ty, LayType{Kind: LayI32}); err != nil {
				return lamInferVal{}, err
			}
			return lamInferVal{ty: rt.Elem.Deref()}, nil

		case OpRotate:
			if rt.Kind != LayArr {
				return lamInferVal{}, fmt.Errorf("'.rotate' expects Arr, got '%s'", rt.String())
			}
			return lamInferVal{ty: rt}, nil

		case OpSlice:
			if rt.Kind != LayArr || args[0].constInt == nil || args[1].constInt == nil {
				return lamInferVal{}, fmt.Errorf("'.slice(from, dropLast)' requires Arr and compile-time integer bounds")
			}
			nl := rt.ArrLen - *args[0].constInt - *args[1].constInt
			if nl < 1 {
				return lamInferVal{}, fmt.Errorf("'.slice' produced non-positive length %d", nl)
			}
			el := rt.Elem.Deref()
			return lamInferVal{ty: LayType{Kind: LayArr, Elem: &el, ArrLen: nl}}, nil

		case OpUpdated:
			if rt.Kind != LayArr || len(args) != 2 {
				return lamInferVal{}, fmt.Errorf("'.updated(idx, newVal)' requires Arr receiver and (idx, newVal), got '%s'", rt.String())
			}
			if _, err := unifyLayTypes(args[0].ty, LayType{Kind: LayI32}); err != nil {
				return lamInferVal{}, err
			}
			uEl, err := unifyLayTypes(rt.Elem.Deref(), args[1].ty)
			if err != nil {
				return lamInferVal{}, err
			}
			return lamInferVal{ty: LayType{Kind: LayArr, Elem: &uEl, ArrLen: rt.ArrLen}}, nil

		case OpZip:
			at := args[0].ty.Deref()
			if rt.Kind != LayArr || at.Kind != LayArr || rt.ArrLen != at.ArrLen {
				return lamInferVal{}, fmt.Errorf("'.zip' requires two Arrs of equal length, got '%s' and '%s'", rt.String(), at.String())
			}
			tup := LayType{Kind: LayTuple, Elems: []LayType{rt.Elem.Deref(), at.Elem.Deref()}}
			return lamInferVal{ty: LayType{Kind: LayArr, Elem: &tup, ArrLen: rt.ArrLen}}, nil

		case OpMap:
			if rt.Kind != LayArr || !args[0].isQuot || len(args[0].quotPars) != 1 {
				return lamInferVal{}, fmt.Errorf("'.map' requires Arr and 1-parameter lambda")
			}
			qe := args[0].quotEnv.clone()
			qe.vars[args[0].quotPars[0]] = lamInferVal{ty: rt.Elem.Deref()}
			ov, err := bc.evalQuotBodyAbstract(args[0], qe, site)
			if err != nil {
				return lamInferVal{}, err
			}
			return lamInferVal{ty: LayType{Kind: LayArr, Elem: &ov.ty, ArrLen: rt.ArrLen}}, nil

		case OpFoldLeft, OpScan:
			if rt.Kind != LayArr || !args[1].isQuot || len(args[1].quotPars) != 2 {
				return lamInferVal{}, fmt.Errorf("'.foldLeft'/'.scan' requires Arr, init, and 2-parameter lambda")
			}
			accTy := args[0].ty.Deref()
			// Iterate twice if needed so `init = 0.0` (`FloatLit`) specializes to the step body's concrete `F32`/`F64`!
			for pass := 0; pass < 2; pass++ {
				qe := args[1].quotEnv.clone()
				qe.vars[args[1].quotPars[0]] = lamInferVal{ty: accTy}
				qe.vars[args[1].quotPars[1]] = lamInferVal{ty: rt.Elem.Deref()}
				ov, err := bc.evalQuotBodyAbstract(args[1], qe, site)
				if err != nil {
					return lamInferVal{}, err
				}
				u, err := unifyLayTypes(accTy, ov.ty)
				if err != nil {
					return lamInferVal{}, err
				}
				accTy = u
			}
			if op == OpScan {
				return lamInferVal{ty: LayType{Kind: LayArr, Elem: &accTy, ArrLen: rt.ArrLen}}, nil
			}
			return lamInferVal{ty: accTy}, nil

		case OpSolves:
			cnt, prec, ok := countPureFloatLeaves(rt)
			if !ok || cnt < 1 || cnt > 4 {
				return lamInferVal{}, fmt.Errorf("'.solves' requires 1..4 pure-float leaves, got '%s'", rt.String())
			}
			uPrec, err := unifyLayTypes(prec, args[0].ty)
			if err != nil {
				return lamInferVal{}, err
			}
			bc.maybeRecordSubULPSolves(ep, args[0].subULPLit, uPrec, true, site)
			rt = specializeUnconstrainedLamFloatLits(rt, uPrec)
			qe := args[1].quotEnv.clone()
			qe.vars[args[1].quotPars[0]] = lamInferVal{ty: rt}
			ov, err := bc.evalQuotBodyAbstract(args[1], qe, site)
			if err != nil {
				return lamInferVal{}, err
			}
			u, err := unifyLayTypes(rt, ov.ty)
			return lamInferVal{ty: u}, err
		}

		return lamInferVal{}, fmt.Errorf("type '%s' has no .lam method or primitive %q", rt.String(), effSel)
	}
	return lamInferVal{}, fmt.Errorf("unsupported .lam expression")
}

// =============================================================================
// Concrete AST Rewriting, Monomorphization, & `*Corpus` Assembly
// =============================================================================

func layTypeMangleToken(t LayType) string {
	t = t.Deref()
	switch t.Kind {
	case LayF32:
		return "F32"
	case LayF64:
		return "F64"
	case LayI32:
		return "I32"
	case LayBool:
		return "Bool"
	case LayTuple:
		parts := make([]string, len(t.Elems))
		for i, el := range t.Elems {
			parts[i] = layTypeMangleToken(el)
		}
		return "Tup" + fmt.Sprintf("%d", len(t.Elems)) + "_" + strings.Join(parts, "_")
	case LayArr:
		return fmt.Sprintf("Arr%d_%s", t.ArrLen, layTypeMangleToken(*t.Elem))
	case LayView:
		return "View_" + layTypeMangleToken(*t.Elem)
	case LayBuf:
		return "Buf_" + layTypeMangleToken(*t.Elem)
	case LayBuf2D:
		return "Buf2D_" + layTypeMangleToken(*t.Elem)
	case LayStruct:
		if len(t.TypeArgs) == 0 {
			return t.StructName
		}
		parts := make([]string, len(t.TypeArgs))
		for i, ta := range t.TypeArgs {
			parts[i] = layTypeMangleToken(ta)
		}
		return t.StructName + "_" + strings.Join(parts, "_")
	case LayContainer:
		if len(t.TypeArgs) == 0 {
			return t.StructName
		}
		parts := make([]string, len(t.TypeArgs))
		for i, ta := range t.TypeArgs {
			parts[i] = layTypeMangleToken(ta)
		}
		return t.StructName + "_" + strings.Join(parts, "_")
	case LayOpaqueTape:
		stem := "Tape"
		if t.TapeTarget != nil && t.TapeTarget.gradInfo != nil {
			stem = t.TapeTarget.gradInfo.baseShapeStem + "__Tape"
		}
		if len(t.TypeArgs) == 0 {
			return stem
		}
		parts := make([]string, len(t.TypeArgs))
		for i, ta := range t.TypeArgs {
			parts[i] = layTypeMangleToken(ta)
		}
		return stem + "_" + strings.Join(parts, "_")
	}
	return "Val"
}

func hasAnyValueTypeParam(tps []ScalaTypeParam) bool {
	for _, tp := range tps {
		if tp.Bound != ScalaBoundDim {
			return true
		}
	}
	return false
}

func (c *scalaLayChecker) ensureMonoLayStruct(ci *scalaLayClassInfo, typeSubst map[string]LayType) string {
	if ci.isSynthesized || (ci.isContainer && hasAnyValueTypeParam(ci.typeParams)) || (ci.gradOwner != nil) || (ci.parentClass != nil) {
		return c.ensureMonoLayStructOrContainer(ci, typeSubst)
	}
	if ci.isAutoLam || ci.refinesLam || ci.isContainer || len(ci.typeParams) == 0 {
		return ci.name
	}
	parts := make([]string, len(ci.typeParams))
	for i, tp := range ci.typeParams {
		parts[i] = layTypeMangleToken(typeSubst[tp.Name])
	}
	monoName := ci.name + "_lay_" + strings.Join(parts, "_")
	if _, exists := c.monoLayStructs[monoName]; exists {
		return monoName
	}
	slots := make([]SlotDecl, len(ci.fields))
	for i, f := range ci.fields {
		ft := substituteLayType(f.Type, typeSubst, nil)
		c.registerConcreteStructsInType(ft)
		slots[i] = SlotDecl{
			Name: f.Name,
			Type: c.layTypeToASTTypeExpr(ft),
		}
	}
	impFrom := ci.pkg.pkgName
	if ci.pkg.isRoot {
		impFrom = ""
	}
	c.monoLayStructs[monoName] = ShapeDecl{
		Name:             monoName,
		Module:           ci.pkg.modName,
		IsLay:            ci.isContainer,
		Untyped:          false,
		ScalaValueStruct: !ci.isContainer,
		Slots:            slots,
		ImportedFrom:     impFrom,
	}
	return monoName
}

func (c *scalaLayChecker) registerConcreteStructsInType(t LayType) {
	t = t.Deref()
	switch t.Kind {
	case LayTuple:
		for _, el := range t.Elems {
			c.registerConcreteStructsInType(el)
		}
	case LayArr, LayView, LayBuf, LayBuf2D:
		if t.Elem != nil {
			c.registerConcreteStructsInType(*t.Elem)
		}
	case LayStruct, LayContainer:
		if t.StructName == "Stencil6" {
			c.usedStencil6 = true
		}
		for _, ta := range t.TypeArgs {
			c.registerConcreteStructsInType(ta)
		}
		for _, f := range t.Fields {
			c.registerConcreteStructsInType(f.Type)
		}
		if ci, ok := c.classesByName[t.StructName]; ok && !ci.isAutoLam && !ci.refinesLam {
			if ci.isSynthesized || len(ci.typeParams) > 0 {
				ts := bindValueTypeSubstFromArgs(ci.typeParams, t.TypeArgs)
				c.ensureMonoLayStruct(ci, ts)
			}
		}
	case LayOpaqueTape:
		for _, ta := range t.TypeArgs {
			c.registerConcreteStructsInType(ta)
		}
		if t.TapeTarget != nil {
			ts := bindValueTypeSubstFromArgs(t.TapeTarget.typeParams, t.TypeArgs)
			_ = c.recordGradInstantiation(t.TapeTarget, ts, nil)
		}
	}
}

func bindValueTypeSubstFromArgs(tps []ScalaTypeParam, vargs []LayType) map[string]LayType {
	ts := map[string]LayType{}
	vi := 0
	for _, tp := range tps {
		if tp.Bound != ScalaBoundDim && vi < len(vargs) {
			ts[tp.Name] = vargs[vi]
			vi++
		}
	}
	return ts
}

func projectKeptDimSpecs(tps []ScalaTypeParam, dargs []LayDimArg, fields []LayStructField) []DimSpec {
	if len(dargs) == 0 {
		return nil
	}
	usedDims := map[string]bool{}
	for _, f := range fields {
		collectReferencedParamsInLayType(f.Type, map[string]bool{}, usedDims)
	}
	var out []DimSpec
	di := 0
	for _, tp := range tps {
		if tp.Bound == ScalaBoundDim {
			if di < len(dargs) && usedDims[tp.Name] {
				out = append(out, dargs[di].ToDimSpec())
			}
			di++
		}
	}
	return out
}

func (c *scalaLayChecker) layTypeToASTTypeExpr(t LayType) TypeExpr {
	t = t.Deref()
	switch t.Kind {
	case LayF32:
		return TypeExpr{Kind: TypeBuiltin, Name: "f32"}
	case LayF64:
		return TypeExpr{Kind: TypeBuiltin, Name: "f64"}
	case LayI32:
		return TypeExpr{Kind: TypeBuiltin, Name: "i32"}
	case LayBool:
		return TypeExpr{Kind: TypeBuiltin, Name: "bool"}
	case LayTuple:
		els := make([]TypeExpr, len(t.Elems))
		for i, el := range t.Elems {
			els[i] = c.layTypeToASTTypeExpr(el)
		}
		return TypeExpr{Kind: TypeTuple, Tuple: els}
	case LayArr:
		el := c.layTypeToASTTypeExpr(*t.Elem)
		return TypeExpr{
			Kind:     TypeArray,
			Elem:     &el,
			Dim:      DimSpec{Atoms: []string{fmt.Sprintf("%d", t.ArrLen)}},
			IsLayBuf: false,
		}
	case LayBuf:
		el := c.layTypeToASTTypeExpr(*t.Elem)
		return TypeExpr{
			Kind:     TypeArray,
			Elem:     &el,
			Dim:      t.Dim.ToDimSpec(),
			IsLayBuf: true,
		}
	case LayBuf2D:
		el := c.layTypeToASTTypeExpr(*t.Elem)
		rSpec := t.Rows.ToDimSpec()
		cSpec := t.Cols.ToDimSpec()
		prodAtoms := append(append([]string(nil), rSpec.Atoms...), cSpec.Atoms...)
		return TypeExpr{
			Kind:     TypeArray,
			Elem:     &el,
			Dim:      DimSpec{Atoms: prodAtoms},
			IsLayBuf: true,
			IsBuf2D:  true,
			RowsDim:  rSpec,
			ColsDim:  cSpec,
		}
	case LayStruct:
		if t.IsAutoLam && len(t.TypeArgs) == 1 {
			return TypeExpr{
				Kind:        TypeNamed,
				Name:        t.StructName,
				ValTypeArgs: []TypeExpr{c.layTypeToASTTypeExpr(t.TypeArgs[0])},
			}
		}
		if ci, ok := c.classesByName[t.StructName]; ok && !ci.isAutoLam && !ci.refinesLam {
			if ci.isSynthesized || len(ci.typeParams) > 0 {
				ts := bindValueTypeSubstFromArgs(ci.typeParams, t.TypeArgs)
				monoName := c.ensureMonoLayStruct(ci, ts)
				return TypeExpr{Kind: TypeNamed, Name: monoName}
			}
		}
		return TypeExpr{Kind: TypeNamed, Name: t.StructName}
	case LayContainer:
		if ci, ok := c.classesByName[t.StructName]; ok && (ci.isSynthesized || hasAnyValueTypeParam(ci.typeParams)) {
			ts := bindValueTypeSubstFromArgs(ci.typeParams, t.TypeArgs)
			monoName := c.ensureMonoLayStruct(ci, ts)
			keptArgs := projectKeptDimSpecs(ci.typeParams, t.DimArgs, t.Fields)
			return TypeExpr{
				Kind:     TypeNamed,
				Name:     monoName,
				TypeArgs: keptArgs,
			}
		}
		dargs := make([]DimSpec, len(t.DimArgs))
		for i, d := range t.DimArgs {
			dargs[i] = d.ToDimSpec()
		}
		return TypeExpr{
			Kind:     TypeNamed,
			Name:     t.StructName,
			TypeArgs: dargs,
		}
	case LayOpaqueTape:
		if t.TapeTarget != nil && t.TapeTarget.gradInfo != nil {
			gi := t.TapeTarget.gradInfo
			ts := bindValueTypeSubstFromArgs(t.TapeTarget.typeParams, t.TypeArgs)
			tapeName := c.concreteTapeShapeName(gi, ts)
			_ = c.recordGradInstantiation(t.TapeTarget, ts, nil)
			var dargs []DimSpec
			if gi.customBlock != nil && gi.tapeWrapClass != nil {
				dargs = projectKeptDimSpecs(t.TapeTarget.typeParams, t.DimArgs, []LayStructField{{Name: "v", Type: substituteLayType(gi.customTapeUnderlying, ts, nil)}})
			} else {
				for _, d := range t.DimArgs {
					dargs = append(dargs, d.ToDimSpec())
				}
			}
			return TypeExpr{
				Kind:     TypeNamed,
				Name:     tapeName,
				TypeArgs: dargs,
			}
		}
	}
	return TypeExpr{Kind: TypeBuiltin, Name: "f32"}
}

func (c *scalaLayChecker) mapLayReceiverToCorpusReceiver(recvTy LayType) string {
	recvTy = recvTy.Deref()
	switch recvTy.Kind {
	case LayF32, LayF64, LayFloatLit:
		return "Float"
	case LayI32:
		return "Int"
	case LayBool:
		return "Bool"
	case LayArr:
		return "Array"
	case LayView, LayBuf, LayBuf2D:
		return "Buffer"
	case LayStruct, LayContainer:
		if ci, ok := c.classesByName[recvTy.StructName]; ok && !ci.isAutoLam && !ci.refinesLam {
			if ci.isSynthesized || len(ci.typeParams) > 0 {
				ts := bindValueTypeSubstFromArgs(ci.typeParams, recvTy.TypeArgs)
				return c.ensureMonoLayStruct(ci, ts)
			}
		}
		return recvTy.StructName
	}
	return "Value"
}

func (c *scalaLayChecker) monomorphizeLayDef(
	sig *scalaLayDefSig,
	typeSubst map[string]LayType,
	checkedDefs map[*scalaLayDefSig]*layBodyChecker,
) (MethodDecl, error) {
	return c.monomorphizeLayDefBody(sig, &sig.decl.Body, typeSubst, checkedDefs[sig], checkedDefs)
}

func (c *scalaLayChecker) monomorphizeLayDefBody(
	sig *scalaLayDefSig,
	checkedBody *Body,
	typeSubst map[string]LayType,
	origBC *layBodyChecker,
	checkedDefs map[*scalaLayDefSig]*layBodyChecker,
) (MethodDecl, error) {
	selName, isBin := c.computeMonoSelectorForSig(sig, typeSubst)

	corpusRecv := ""
	if sig.isInstance {
		corpusRecv = c.mapLayReceiverToCorpusReceiver(substituteLayType(sig.recvType, typeSubst, nil))
	}

	monoKey := sig.pkg.modName + "." + selName
	if sig.isInstance {
		monoKey = corpusRecv + ">>" + selName
	}
	if existing, ok := c.monoLayMethods[monoKey]; ok {
		return existing, nil
	}
	if c.monoVisiting[monoKey] {
		return MethodDecl{}, fmt.Errorf("%s:%d:%d: recursive .lay call cycle involving %q",
			sig.decl.File, sig.decl.Line, sig.decl.Col, sig.decl.Name)
	}
	c.monoVisiting[monoKey] = true

	if err := origBC.verifyFloatMetasResolvedAndInRange(typeSubst); err != nil {
		c.monoVisiting[monoKey] = false
		return MethodDecl{}, err
	}

	// Build concrete `MethodDecl`, prepending `_dim_<dp>` parameters for any `ScalaBoundDim` parameters!
	var allParams []string
	for _, tp := range sig.typeParams {
		if tp.Bound == ScalaBoundDim {
			allParams = append(allParams, "_dim_"+tp.Name)
		}
	}
	for _, par := range sig.params {
		allParams = append(allParams, par.Name)
		c.registerConcreteStructsInType(substituteLayType(par.Type, typeSubst, nil))
	}
	c.registerConcreteStructsInType(substituteLayType(sig.retType, typeSubst, nil))

	// Clone `checkedBody` while remapping pointer-keyed maps (`litMetaByExpr`, `genericCalls`, `sumElemTypes`)!
	clonedBody, clonedBC := origBC.cloneBodyAndRecords(checkedBody, checkedDefs)
	if err := clonedBC.rewriteConcreteBody(clonedBody, typeSubst); err != nil {
		c.monoVisiting[monoKey] = false
		return MethodDecl{}, err
	}

	c.monoVisiting[monoKey] = false
	impFrom := sig.pkg.pkgName
	if sig.pkg.isRoot {
		impFrom = ""
	}
	isStageMD := bodyUsesLayStageOps(*clonedBody)
	for _, tp := range sig.typeParams {
		if tp.Bound == ScalaBoundDim {
			isStageMD = true
		}
	}
	if sig.isInstance && !substituteLayType(sig.recvType, typeSubst, nil).IsValueType() {
		isStageMD = true
	}
	for _, par := range sig.params {
		if !substituteLayType(par.Type, typeSubst, nil).IsValueType() {
			isStageMD = true
		}
	}
	if !substituteLayType(sig.retType, typeSubst, nil).IsValueType() {
		isStageMD = true
	}
	md := MethodDecl{
		IsInstance:    sig.isInstance,
		IsLay:         isStageMD,
		IsSynthesized: sig.isSynthesized,
		Module:        sig.pkg.modName,
		Receiver:      corpusRecv,
		Selector:      selName,
		IsBinary:      isBin,
		Params:        allParams,
		Body:          *clonedBody,
		ImportedFrom:  impFrom,
		StartByte:     sig.decl.StartByte,
		EndByte:       sig.decl.EndByte,
	}
	c.monoLayMethods[monoKey] = md
	c.monoCalleeKeys[monoKey] = clonedBC.calledMonoKeys
	if sig.decl.HasGrad && !sig.decl.IsKernel {
		if err := c.recordGradInstantiation(sig, typeSubst, checkedDefs); err != nil {
			return MethodDecl{}, err
		}
	}
	return md, nil
}

func (bc *layBodyChecker) cloneBodyAndRecords(orig *Body, checkedDefs map[*scalaLayDefSig]*layBodyChecker) (*Body, *layBodyChecker) {
	nextBC := &layBodyChecker{
		chk:             bc.chk,
		pkg:             bc.pkg,
		scope:           bc.scope,
		tEnv:            bc.tEnv,
		defaultFile:     bc.defaultFile,
		metas:           bc.metas,
		litMetaByExpr:   map[*Expr]*layFloatMeta{},
		selectPrecMetas: map[*Expr]*layFloatMeta{},
		genericCalls:    map[*Expr]*layGenericCallRecord{},
		sumElemTypes:    map[*Expr]LayType{},
		lamConstSites:   map[*Expr]LayType{},
		lamCallSites:    map[*Expr]lamCallSpecRecord{},
		castResultTypes: map[*Expr]LayType{},
		lamCallStack:    map[string]bool{},
	}
	_ = checkedDefs

	var cloneE func(src *Expr, dst *Expr)
	var cloneB func(src *Body, dst *Body)
	cloneB = func(src *Body, dst *Body) {
		dst.Temps = append([]string(nil), src.Temps...)
		dst.Assigns = make([]AssignStmt, len(src.Assigns))
		for i := range src.Assigns {
			dst.Assigns[i].Var = src.Assigns[i].Var
			dst.Assigns[i].TuplePat = append([]string(nil), src.Assigns[i].TuplePat...)
			dst.Assigns[i].StrictTupleArity = src.Assigns[i].StrictTupleArity
			cloneE(&src.Assigns[i].Value, &dst.Assigns[i].Value)
		}
		cloneE(&src.Result, &dst.Result)
	}
	cloneE = func(src *Expr, dst *Expr) {
		*dst = *src
		if m, ok := bc.litMetaByExpr[src]; ok {
			nextBC.litMetaByExpr[dst] = m
		}
		if pm, ok := bc.selectPrecMetas[src]; ok {
			nextBC.selectPrecMetas[dst] = pm
		}
		if rec, ok := bc.genericCalls[src]; ok {
			nextBC.genericCalls[dst] = rec
		}
		if st, ok := bc.sumElemTypes[src]; ok {
			nextBC.sumElemTypes[dst] = st
		}
		if ct, ok := bc.lamConstSites[src]; ok {
			nextBC.lamConstSites[dst] = ct
		}
		if lcs, ok := bc.lamCallSites[src]; ok {
			nextBC.lamCallSites[dst] = lcs
		}
		if crt, ok := bc.castResultTypes[src]; ok {
			nextBC.castResultTypes[dst] = crt
		}
		if len(src.Tuple) > 0 {
			dst.Tuple = make([]Expr, len(src.Tuple))
			for i := range src.Tuple {
				cloneE(&src.Tuple[i], &dst.Tuple[i])
			}
		}
		if len(src.BlockPars) > 0 {
			dst.BlockPars = append([]string(nil), src.BlockPars...)
		}
		if src.BlockBody != nil {
			nb := &Body{}
			cloneB(src.BlockBody, nb)
			dst.BlockBody = nb
		}
		if src.Receiver != nil {
			nr := &Expr{}
			cloneE(src.Receiver, nr)
			dst.Receiver = nr
		}
		if len(src.Keywords) > 0 {
			dst.Keywords = append([]string(nil), src.Keywords...)
		}
		if len(src.ArgNames) > 0 {
			dst.ArgNames = append([]string(nil), src.ArgNames...)
		}
		if len(src.Args) > 0 {
			dst.Args = make([]Expr, len(src.Args))
			for i := range src.Args {
				cloneE(&src.Args[i], &dst.Args[i])
			}
		}
	}

	out := &Body{}
	cloneB(orig, out)
	return out, nextBC
}

func makeConcreteZeroExpr(chk *scalaLayChecker, t LayType) Expr {
	t = t.Deref()
	switch t.Kind {
	case LayF32:
		z := Expr{Kind: ExprFloat, FloatVal: 0.0}
		return MakePrimSend(DialectScala, OpToF32, &z)
	case LayF64:
		z := Expr{Kind: ExprFloat, FloatVal: 0.0}
		return MakePrimSend(DialectScala, OpToF64, &z)
	case LayI32:
		return Expr{Kind: ExprInt, IntVal: 0}
	case LayTuple:
		els := make([]Expr, len(t.Elems))
		for i, el := range t.Elems {
			els[i] = makeConcreteZeroExpr(chk, el)
		}
		return Expr{Kind: ExprTuple, Tuple: els}
	case LayStruct:
		targetName := t.StructName
		if ci, ok := chk.classesByName[t.StructName]; ok && !ci.isAutoLam && !ci.refinesLam && !ci.isContainer && len(ci.typeParams) > 0 {
			ts := map[string]LayType{}
			for i, tp := range ci.typeParams {
				ts[tp.Name] = t.TypeArgs[i]
			}
			targetName = chk.ensureMonoLayStruct(ci, ts)
		}
		args := make([]Expr, len(t.Fields))
		var sel strings.Builder
		for i, f := range t.Fields {
			args[i] = makeConcreteZeroExpr(chk, f.Type)
			sel.WriteString(f.Name)
			sel.WriteByte(':')
		}
		r := Expr{Kind: ExprIdent, Sym: targetName}
		return Expr{
			Kind:        ExprSend,
			Receiver:    &r,
			Selector:    sel.String(),
			Args:        args,
			SendKind:    SendShapeCtor,
			TargetShape: targetName,
		}
	}
	z := Expr{Kind: ExprFloat, FloatVal: 0.0}
	return MakePrimSend(DialectScala, OpToF32, &z)
}

func makeDimWitnessArgExpr(d LayDimArg) Expr {
	if d.IntVal > 0 {
		return Expr{Kind: ExprInt, IntVal: int64(d.IntVal)}
	}
	return Expr{Kind: ExprIdent, Sym: "_dim_" + d.Sym}
}

func (bc *layBodyChecker) rewriteConcreteBody(b *Body, outerTypeSubst map[string]LayType) error {
	for i := range b.Assigns {
		b.Assigns[i].LayTypeAnn = nil
		if err := bc.rewriteConcreteExpr(&b.Assigns[i].Value, outerTypeSubst); err != nil {
			return err
		}
	}
	return bc.rewriteConcreteExpr(&b.Result, outerTypeSubst)
}

func (bc *layBodyChecker) rewriteConcreteExpr(e *Expr, outerTypeSubst map[string]LayType) error {
	switch e.Kind {
	case ExprIdent:
		if !e.IsConst && bc.tEnv.dims[e.Sym] {
			e.Sym = "_dim_" + e.Sym
			return nil
		}
		if e.IsConst {
			if ct, ok := bc.lamConstSites[e]; ok {
				concCT := substituteLayType(ct, outerTypeSubst, nil).Deref()
				if layTypeHasF64(concCT) {
					e.Sym = bc.chk.ensureF64SpecializedLamConst(e.Sym)
				}
			}
		}
		return nil

	case ExprFloat:
		isF64 := false
		switch e.FloatSuffix {
		case 'f':
			isF64 = false
		case 'd':
			isF64 = true
		default:
			if m, ok := bc.litMetaByExpr[e]; ok {
				root := m.find()
				if root.resolved != nil {
					rt := substituteLayType(*root.resolved, outerTypeSubst, nil).Deref()
					isF64 = rt.Kind == LayF64
				}
			}
		}
		rawLit := Expr{Kind: ExprFloat, FloatVal: e.FloatVal, File: e.File, Line: e.Line, Col: e.Col}
		if isF64 {
			*e = MakePrimSend(DialectScala, OpToF64, &rawLit)
		} else {
			*e = MakePrimSend(DialectScala, OpToF32, &rawLit)
		}
		return nil

	case ExprTuple:
		for i := range e.Tuple {
			if err := bc.rewriteConcreteExpr(&e.Tuple[i], outerTypeSubst); err != nil {
				return err
			}
		}
		return nil

	case ExprBlock:
		e.BlockParamAnns = nil
		if e.BlockBody != nil {
			return bc.rewriteConcreteBody(e.BlockBody, outerTypeSubst)
		}
		return nil

	case ExprSend:
		e.CallTypeArgs = nil
		if e.EffectiveOp() == OpSelectPrec && len(e.Args) == 2 {
			isF64 := false
			if pm, ok := bc.selectPrecMetas[e]; ok && pm != nil {
				root := pm.find()
				if root.resolved != nil {
					rt := substituteLayType(*root.resolved, outerTypeSubst, nil).Deref()
					isF64 = rt.Kind == LayF64
				}
			}
			armIdx := 0
			if isF64 {
				armIdx = 1
			}
			if err := bc.rewriteConcreteExpr(&e.Args[armIdx], outerTypeSubst); err != nil {
				return err
			}
			*e = e.Args[armIdx]
			return nil
		}
		if castTy, ok := bc.castResultTypes[e]; ok {
			bc.chk.registerConcreteStructsInType(substituteLayType(castTy, outerTypeSubst, nil))
		}
		// Desugar `.sum` (`OpSum`) -> `.fold(zero) { (_a, _b) => _a + _b }`!
		if st, isSum := bc.sumElemTypes[e]; isSum {
			if err := bc.rewriteConcreteExpr(e.Receiver, outerTypeSubst); err != nil {
				return err
			}
			concElem := substituteLayType(st, outerTypeSubst, nil).Deref()
			bc.chk.registerConcreteStructsInType(concElem)
			zeroExpr := makeConcreteZeroExpr(bc.chk, concElem)
			aIdent := Expr{Kind: ExprIdent, Sym: "_sum_a"}
			bIdent := Expr{Kind: ExprIdent, Sym: "_sum_b"}
			addExpr := bc.makeConcreteAddExpr(concElem, aIdent, bIdent)
			combBody := Body{Result: addExpr}
			combLam := Expr{
				Kind:      ExprBlock,
				BlockPars: []string{"_sum_a", "_sum_b"},
				BlockBody: &combBody,
			}
			recv := e.Receiver.Clone()
			*e = MakePrimSend(DialectScala, OpFold, &recv, zeroExpr, combLam)
			return nil
		}

		// Rewrite generic `.lay` function/method/struct-ctor call if recorded on `e`!
		if rec, hasRec := bc.genericCalls[e]; hasRec {
			if e.Receiver != nil && (rec.isInst || rec.ctorClass == nil && e.SendKind == SendValue) {
				if err := bc.rewriteConcreteExpr(e.Receiver, outerTypeSubst); err != nil {
					return err
				}
			}
			for i := range e.Args {
				if err := bc.rewriteConcreteExpr(&e.Args[i], outerTypeSubst); err != nil {
					return err
				}
			}
			concTypeSubst := make(map[string]LayType, len(rec.typeSubst))
			for k, v := range rec.typeSubst {
				concTypeSubst[k] = substituteLayType(v, outerTypeSubst, nil).Deref()
			}

			if rec.ctorClass != nil {
				monoStruct := bc.chk.ensureMonoLayStruct(rec.ctorClass, concTypeSubst)
				r := Expr{Kind: ExprIdent, Sym: monoStruct}
				e.Receiver = &r
				e.TargetShape = monoStruct
				return nil
			}

			sig := rec.sig
			// Prepend concrete `_dim_<dp>` witness arguments for any `ScalaBoundDim` parameters on `sig`!
			var dimPrefix []Expr
			for _, tp := range sig.typeParams {
				if tp.Bound == ScalaBoundDim {
					d := rec.dimSubst[tp.Name]
					dimPrefix = append(dimPrefix, makeDimWitnessArgExpr(d))
				}
			}
			if len(dimPrefix) > 0 {
				e.Args = append(dimPrefix, e.Args...)
			}

			monoSel, isBin := bc.chk.computeMonoSelectorForSig(sig, concTypeSubst)
			e.Selector = monoSel
			if !isBin {
				e.IsBinary = false
				e.Op = OpNone
			}
			if sig.isGradMember && sig.gradTarget != nil {
				if err := bc.chk.recordGradInstantiation(sig.gradTarget, concTypeSubst, nil); err != nil {
					return err
				}
			} else {
				bc.calledMonoKeys = append(bc.calledMonoKeys, bc.chk.computeMonoKeyForSig(sig, concTypeSubst))
				bc.enqueueMonoJob(sig, concTypeSubst)
				if sig.decl.HasGrad {
					if err := bc.chk.recordGradInstantiation(sig, concTypeSubst, nil); err != nil {
						return err
					}
				}
			}
			return nil
		}

		if lamRec, hasLam := bc.lamCallSites[e]; hasLam {
			if e.Receiver != nil && e.SendKind == SendValue {
				if err := bc.rewriteConcreteExpr(e.Receiver, outerTypeSubst); err != nil {
					return err
				}
			}
			for i := range e.Args {
				if err := bc.rewriteConcreteExpr(&e.Args[i], outerTypeSubst); err != nil {
					return err
				}
			}
			concRet := deepDerefLayType(substituteLayType(lamRec.retTy, outerTypeSubst, nil))
			var concSelf LayType
			if lamRec.hasSelf {
				concSelf = deepDerefLayType(substituteLayType(lamRec.selfTy, outerTypeSubst, nil))
			}
			concArgs := make([]LayType, len(lamRec.argTypes))
			for i, at := range lamRec.argTypes {
				concArgs[i] = deepDerefLayType(substituteLayType(at, outerTypeSubst, nil))
			}
			f64Sel := bc.chk.specializeLamMethodForConcreteCall(lamRec.md, lamRec.hasSelf, concSelf, concArgs, concRet)
			if f64Sel != lamRec.md.Selector {
				e.Selector = f64Sel
				e.IsBinary = false
				e.Op = OpNone
			}
			return nil
		}

		if e.Receiver != nil && e.SendKind == SendValue {
			if err := bc.rewriteConcreteExpr(e.Receiver, outerTypeSubst); err != nil {
				return err
			}
		}
		for i := range e.Args {
			if err := bc.rewriteConcreteExpr(&e.Args[i], outerTypeSubst); err != nil {
				return err
			}
		}
	}
	return nil
}

func mangleOperatorBaseName(sel string) string {
	switch sel {
	case "+":
		return "opAdd"
	case "-":
		return "opSub"
	case "*":
		return "opMul"
	case "/":
		return "opDiv"
	case "%":
		return "opMod"
	case "unary_-":
		return "unaryNeg"
	case "<":
		return "opLt"
	case "<=":
		return "opLe"
	case ">":
		return "opGt"
	case ">=":
		return "opGe"
	case "==":
		return "opEq"
	case "!=":
		return "opNe"
	default:
		return sel
	}
}

func (c *scalaLayChecker) userDeclHasSelector(sig *scalaLayDefSig, cand string) bool {
	if sig.isInstance {
		if other, ok := c.layInstMethods[sig.recvHead+">>"+cand]; ok && other != sig {
			return true
		}
		if _, ok := c.lamInstMethods[sig.recvHead+">>"+cand]; ok {
			return true
		}
		return false
	}
	if other, ok := c.pkgLayDefs[sig.pkg][cand]; ok && other != sig {
		return true
	}
	if _, ok := sig.pkg.lamDefs[cand]; ok {
		return true
	}
	return false
}

func (c *scalaLayChecker) computeMonoSelectorForSig(sig *scalaLayDefSig, concTypeSubst map[string]LayType) (string, bool) {
	var mangleParts []string
	if sig.isInstance {
		subRecv := substituteLayType(sig.recvType, concTypeSubst, nil)
		switch subRecv.Deref().Kind {
		case LayF32, LayF64, LayView, LayBuf, LayBuf2D:
			mangleParts = append(mangleParts, layTypeMangleToken(subRecv))
		}
	}
	for _, tp := range sig.typeParams {
		if tp.Bound != ScalaBoundDim {
			mangleParts = append(mangleParts, layTypeMangleToken(concTypeSubst[tp.Name]))
		}
	}
	selName := sig.decl.Name
	isBin := IsScalaOverloadableOperator(selName) && selName != "unary_-"
	if len(mangleParts) > 0 {
		baseSel := mangleOperatorBaseName(selName)
		suffix := strings.Join(mangleParts, "_")
		cand := baseSel + "_lay_" + suffix
		if c.userDeclHasSelector(sig, cand) {
			cand = baseSel + "_lay_g_" + suffix
			for k := 2; c.userDeclHasSelector(sig, cand); k++ {
				cand = fmt.Sprintf("%s_lay_g%d_%s", baseSel, k, suffix)
			}
		}
		return cand, false
	}
	return selName, isBin
}

func (c *scalaLayChecker) computeMonoKeyForSig(sig *scalaLayDefSig, concTypeSubst map[string]LayType) string {
	selName, _ := c.computeMonoSelectorForSig(sig, concTypeSubst)
	if sig.isInstance {
		corpusRecv := c.mapLayReceiverToCorpusReceiver(substituteLayType(sig.recvType, concTypeSubst, nil))
		return corpusRecv + ">>" + selName
	}
	return sig.pkg.modName + "." + selName
}

func (bc *layBodyChecker) computeMonoSelector(sig *scalaLayDefSig, concTypeSubst map[string]LayType) string {
	s, _ := bc.chk.computeMonoSelectorForSig(sig, concTypeSubst)
	return s
}

func (bc *layBodyChecker) makeConcreteAddExpr(t LayType, aExpr, bExpr Expr) Expr {
	t = t.Deref()
	switch t.Kind {
	case LayTuple:
		els := make([]Expr, len(t.Elems))
		for i, el := range t.Elems {
			ai := MakeTupleProj(aExpr.Clone(), i+1)
			bi := MakeTupleProj(bExpr.Clone(), i+1)
			els[i] = bc.makeConcreteAddExpr(el, ai, bi)
		}
		return Expr{Kind: ExprTuple, Tuple: els}
	case LayStruct:
		monoSel := "+"
		isBin := true
		if sig, hasLay := bc.chk.layInstMethods[t.StructName+">>+"]; hasLay {
			ts := map[string]LayType{}
			for i, tp := range sig.typeParams {
				if i < len(t.TypeArgs) {
					ts[tp.Name] = t.TypeArgs[i]
				}
			}
			monoSel, isBin = bc.chk.computeMonoSelectorForSig(sig, ts)
			bc.calledMonoKeys = append(bc.calledMonoKeys, bc.chk.computeMonoKeyForSig(sig, ts))
			bc.enqueueMonoJob(sig, ts)
		}
		ac := aExpr.Clone()
		return Expr{
			Kind:     ExprSend,
			Receiver: &ac,
			Selector: monoSel,
			IsBinary: isBin,
			Args:     []Expr{bExpr.Clone()},
		}
	default:
		ac := aExpr.Clone()
		return MakePrimSend(DialectScala, OpAdd, &ac, bExpr.Clone())
	}
}

func layTypeHasF64(t LayType) bool {
	t = t.Deref()
	switch t.Kind {
	case LayF64:
		return true
	case LayTuple:
		for _, el := range t.Elems {
			if layTypeHasF64(el) {
				return true
			}
		}
	case LayArr, LayView, LayBuf, LayBuf2D:
		return t.Elem != nil && layTypeHasF64(*t.Elem)
	case LayStruct:
		for _, f := range t.Fields {
			if layTypeHasF64(f.Type) {
				return true
			}
		}
	}
	return false
}

func layTypeHasF32(t LayType) bool {
	t = t.Deref()
	switch t.Kind {
	case LayF32:
		return true
	case LayTuple:
		for _, el := range t.Elems {
			if layTypeHasF32(el) {
				return true
			}
		}
	case LayArr, LayView, LayBuf, LayBuf2D:
		return t.Elem != nil && layTypeHasF32(*t.Elem)
	case LayStruct:
		for _, f := range t.Fields {
			if layTypeHasF32(f.Type) {
				return true
			}
		}
	}
	return false
}

func deepDerefLayType(t LayType) LayType {
	t = t.Deref()
	switch t.Kind {
	case LayTuple:
		els := make([]LayType, len(t.Elems))
		for i, el := range t.Elems {
			els[i] = deepDerefLayType(el)
		}
		t.Elems = els
	case LayArr, LayView, LayBuf, LayBuf2D:
		if t.Elem != nil {
			el := deepDerefLayType(*t.Elem)
			t.Elem = &el
		}
	case LayStruct:
		targs := make([]LayType, len(t.TypeArgs))
		for i, ta := range t.TypeArgs {
			targs[i] = deepDerefLayType(ta)
		}
		flds := make([]LayStructField, len(t.Fields))
		for i, f := range t.Fields {
			flds[i] = LayStructField{Name: f.Name, Type: deepDerefLayType(f.Type)}
		}
		t.TypeArgs = targs
		t.Fields = flds
	}
	return t
}

func (c *scalaLayChecker) hasDeclaredConstName(cand string) bool {
	if _, ok := c.extraLamConsts[cand]; ok {
		return true
	}
	for _, lp := range c.allPkgs {
		for _, cd := range lp.lamConsts {
			if cd.Name == cand {
				return true
			}
		}
		for _, yf := range lp.layFiles {
			for _, cd := range yf.Consts {
				sym := cd.Name
				if !lp.isRoot {
					sym = lp.modName + "_" + cd.Name
				}
				if sym == cand {
					return true
				}
			}
		}
	}
	return false
}

func (c *scalaLayChecker) hasDeclaredLamMethodKey(md MethodDecl, candSel string) bool {
	probe := md
	probe.Selector = candSel
	probe.IsBinary = false
	if _, ok := c.extraLamMethods[probe.Key()]; ok {
		return true
	}
	if md.IsInstance {
		if _, ok := c.lamInstMethods[md.Receiver+">>"+candSel]; ok {
			return true
		}
		if _, ok := c.layInstMethods[md.Receiver+">>"+candSel]; ok {
			return true
		}
		return false
	}
	for _, lp := range c.allPkgs {
		if lp.modName == md.Module {
			if _, ok := lp.lamDefs[candSel]; ok {
				return true
			}
			if _, ok := c.pkgLayDefs[lp][candSel]; ok {
				return true
			}
		}
	}
	return false
}

func (c *scalaLayChecker) rewriteSpecializedLamExpr(ep *Expr, sbc *layBodyChecker) bool {
	changed := false
	var walkE func(e *Expr)
	var walkB func(b *Body)
	walkB = func(b *Body) {
		for i := range b.Assigns {
			walkE(&b.Assigns[i].Value)
		}
		walkE(&b.Result)
	}
	walkE = func(e *Expr) {
		switch e.Kind {
		case ExprFloat:
			if m, ok := sbc.lamSpecLits[e]; ok && e.FloatSuffix == 0 {
				root := m.find()
				if root.resolved != nil && root.resolved.Deref().Kind == LayF64 {
					raw := *e
					*e = MakePrimSend(DialectScala, OpToF64, &raw)
					changed = true
				}
			}
		case ExprIdent:
			if e.IsConst {
				if ct, ok := sbc.lamSpecConsts[e]; ok {
					conc := deepDerefLayType(ct)
					if layTypeHasF64(conc) {
						f64Sym := c.ensureF64SpecializedLamConst(e.Sym)
						if f64Sym != e.Sym {
							e.Sym = f64Sym
							changed = true
						}
					}
				}
			}
		case ExprTuple:
			for i := range e.Tuple {
				walkE(&e.Tuple[i])
			}
		case ExprBlock:
			if e.BlockBody != nil {
				walkB(e.BlockBody)
			}
		case ExprSend:
			op := e.EffectiveOp()
			if op == OpSelectPrec && len(e.Args) == 2 {
				if pm, ok := sbc.lamSpecSelectPrec[e]; ok && pm != nil {
					root := pm.find()
					if root.resolved != nil {
						isF64 := root.resolved.Deref().Kind == LayF64
						armIdx := 0
						if isF64 {
							armIdx = 1
						}
						walkE(&e.Args[armIdx])
						*e = e.Args[armIdx]
						changed = true
						return
					}
				}
			}
			if (op == OpToF32 || op == OpToF64) && len(e.Args) == 0 && e.Receiver != nil && e.Receiver.Kind == ExprFloat {
				return
			}
			if subRec, ok := sbc.lamSpecCalls[e]; ok {
				if e.Receiver != nil && e.SendKind == SendValue {
					walkE(e.Receiver)
				}
				for i := range e.Args {
					walkE(&e.Args[i])
				}
				var subSelf LayType
				if subRec.hasSelf {
					subSelf = deepDerefLayType(subRec.selfTy)
				}
				subArgs := make([]LayType, len(subRec.argTypes))
				for i, at := range subRec.argTypes {
					subArgs[i] = deepDerefLayType(at)
				}
				subRet := deepDerefLayType(subRec.retTy)
				newSel := c.specializeLamMethodForConcreteCall(subRec.md, subRec.hasSelf, subSelf, subArgs, subRet)
				if newSel != subRec.md.Selector {
					e.Selector = newSel
					e.IsBinary = false
					e.Op = OpNone
					changed = true
				}
				return
			}
			if e.Receiver != nil && e.SendKind == SendValue {
				walkE(e.Receiver)
			}
			for i := range e.Args {
				walkE(&e.Args[i])
			}
		}
	}
	walkE(ep)
	return changed
}

func (c *scalaLayChecker) ensureF64SpecializedLamConst(constSym string) string {
	if cached, ok := c.f64LamConstCache[constSym]; ok {
		return cached
	}
	var found ConstDecl
	var foundPkg *scalaLayPkg
	var impFrom string
	okFound := false
	for _, lp := range c.allPkgs {
		for _, cd := range lp.lamConsts {
			if cd.Name == constSym {
				found = *cd
				foundPkg = lp
				if !lp.isRoot {
					impFrom = lp.pkgName
				}
				okFound = true
				break
			}
		}
		if okFound {
			break
		}
	}
	if !okFound {
		return constSym
	}

	cand := constSym + "__f64lit"
	for k := 2; c.hasDeclaredConstName(cand); k++ {
		cand = fmt.Sprintf("%s__f64lit_%d", constSym, k)
	}
	c.f64LamConstCache[constSym] = cand

	sbc := c.newBodyChecker(foundPkg, nil, nil, found.Value.File)
	sbc.lamSpecLits = map[*Expr]*layFloatMeta{}
	sbc.lamSpecSelectPrec = map[*Expr]*layFloatMeta{}
	sbc.lamSpecConsts = map[*Expr]LayType{}
	sbc.lamSpecCalls = map[*Expr]lamCallSpecRecord{}

	valClone := found.Value.Clone()
	v, err := sbc.evalLamExprAbstract(&valClone, &lamInferEnv{vars: map[string]lamInferVal{}}, valClone)
	if err == nil {
		_ = specializeUnconstrainedLamFloatLits(v.ty, LayType{Kind: LayF64})
		for _, m := range sbc.metas {
			if m.find().resolved == nil {
				_, _ = unifyLayTypes(LayType{Kind: LayFloatLit, Meta: m}, LayType{Kind: LayF64})
			}
		}
		_ = c.rewriteSpecializedLamExpr(&valClone, sbc)
	}

	clonedCD := found.Clone()
	clonedCD.Name = cand
	clonedCD.Value = valClone
	clonedCD.ImportedFrom = impFrom
	c.extraLamConsts[cand] = clonedCD
	return cand
}

func (c *scalaLayChecker) lamMethodMayNeedSelectPrecOrF64Spec(md MethodDecl, visited map[string]bool) bool {
	k := md.Key()
	if visited[k] {
		return false
	}
	visited[k] = true
	var checkExpr func(e Expr) bool
	var checkBody func(b Body) bool
	checkBody = func(b Body) bool {
		for _, a := range b.Assigns {
			if checkExpr(a.Value) {
				return true
			}
		}
		return checkExpr(b.Result)
	}
	checkExpr = func(e Expr) bool {
		switch e.Kind {
		case ExprTuple:
			for _, el := range e.Tuple {
				if checkExpr(el) {
					return true
				}
			}
		case ExprBlock:
			if e.BlockBody != nil && checkBody(*e.BlockBody) {
				return true
			}
		case ExprIdent:
			if e.IsConst {
				for _, lp := range c.allPkgs {
					for _, cd := range lp.lamConsts {
						if cd.Name == e.Sym && checkExpr(cd.Value) {
							return true
						}
					}
				}
			}
		case ExprSend:
			op := e.EffectiveOp()
			if op == OpSelectPrec || op == OpToF64 {
				return true
			}
			if e.SendKind == SendModuleMethod {
				if subPkg := c.findPkgByModName(e.TargetModule); subPkg != nil {
					if subMD, ok := subPkg.lamDefs[e.Selector]; ok && c.lamMethodMayNeedSelectPrecOrF64Spec(subMD, visited) {
						return true
					}
				}
			} else if effSel := e.EffectiveSelector(DialectScala); effSel != "" && op == OpNone {
				for _, subMD := range c.lamInstMethods {
					if subMD.Selector == effSel && c.lamMethodMayNeedSelectPrecOrF64Spec(subMD, visited) {
						return true
					}
				}
			}
			if e.Receiver != nil && checkExpr(*e.Receiver) {
				return true
			}
			for _, a := range e.Args {
				if checkExpr(a) {
					return true
				}
			}
		}
		return false
	}
	return checkBody(md.Body)
}

func (c *scalaLayChecker) specializeLamMethodForConcreteCall(
	md MethodDecl,
	hasSelf bool,
	concSelf LayType,
	concArgs []LayType,
	concRet LayType,
) string {
	anyF64 := layTypeHasF64(concRet) || (hasSelf && layTypeHasF64(concSelf))
	if !anyF64 {
		for _, at := range concArgs {
			if layTypeHasF64(at) {
				anyF64 = true
				break
			}
		}
	}
	if !anyF64 && !c.lamMethodMayNeedSelectPrecOrF64Spec(md, map[string]bool{}) {
		return md.Selector
	}

	var keyParts []string
	keyParts = append(keyParts, md.Key())
	if hasSelf {
		keyParts = append(keyParts, "self:"+layTypeMangleToken(concSelf))
	}
	for _, at := range concArgs {
		keyParts = append(keyParts, layTypeMangleToken(at))
	}
	keyParts = append(keyParts, "ret:"+layTypeMangleToken(concRet))
	specKey := strings.Join(keyParts, "|")
	if cached, ok := c.f64LamMethodCache[specKey]; ok {
		return cached
	}
	// Cycle guard:
	c.f64LamMethodCache[specKey] = md.Selector

	ownerPkg := c.findPkgByModName(md.Module)
	sbc := c.newBodyChecker(ownerPkg, nil, nil, "")
	sbc.lamSpecLits = map[*Expr]*layFloatMeta{}
	sbc.lamSpecSelectPrec = map[*Expr]*layFloatMeta{}
	sbc.lamSpecConsts = map[*Expr]LayType{}
	sbc.lamSpecCalls = map[*Expr]lamCallSpecRecord{}

	cloned := md.Clone()
	env := &lamInferEnv{vars: make(map[string]lamInferVal, len(cloned.Params))}
	if hasSelf {
		env.hasSelf = true
		env.self = lamInferVal{ty: concSelf}
	}
	for i, pn := range cloned.Params {
		if i < len(concArgs) {
			env.vars[pn] = lamInferVal{ty: concArgs[i]}
		}
	}
	res, err := sbc.evalLamBodyAbstract(&cloned.Body, env, cloned.Body.Result)
	if err != nil {
		return md.Selector
	}
	outTy := res.ty.Deref()
	if u, uErr := unifyLayTypes(outTy, concRet); uErr == nil {
		outTy = u
	}
	var ambientInputs []LayType
	if hasSelf {
		ambientInputs = append(ambientInputs, concSelf)
	}
	ambientInputs = append(ambientInputs, concArgs...)
	ambientInputs = append(ambientInputs, concRet)
	if amb, ok := collectAmbientFloatPrec(ambientInputs...); ok {
		_ = specializeUnconstrainedLamFloatLits(outTy, amb)
		for _, m := range sbc.metas {
			if m.find().resolved == nil {
				_, _ = unifyLayTypes(LayType{Kind: LayFloatLit, Meta: m}, amb)
			}
		}
	}

	changed := false
	for i := range cloned.Body.Assigns {
		if c.rewriteSpecializedLamExpr(&cloned.Body.Assigns[i].Value, sbc) {
			changed = true
		}
	}
	if c.rewriteSpecializedLamExpr(&cloned.Body.Result, sbc) {
		changed = true
	}
	if !changed {
		c.f64LamMethodCache[specKey] = md.Selector
		return md.Selector
	}

	baseSel := mangleOperatorBaseName(md.Selector)
	cand := baseSel + "__f64lit"
	for k := 2; c.hasDeclaredLamMethodKey(md, cand); k++ {
		cand = fmt.Sprintf("%s__f64lit_%d", baseSel, k)
	}
	cloned.Selector = cand
	cloned.IsBinary = false
	if ownerPkg != nil && !ownerPkg.isRoot {
		cloned.ImportedFrom = ownerPkg.pkgName
	}
	c.extraLamMethods[cloned.Key()] = cloned
	c.f64LamMethodCache[specKey] = cand
	return cand
}

func (bc *layBodyChecker) enqueueMonoJob(sig *scalaLayDefSig, concTypeSubst map[string]LayType) {
	// Capture `bc` / `sig` / `concTypeSubst` for deferred monomorphization if not yet emitted:
	subCopy := make(map[string]LayType, len(concTypeSubst))
	for k, v := range concTypeSubst {
		subCopy[k] = v
	}
	bc.chk.monoQueue = append(bc.chk.monoQueue, func() error {
		sc := bc.chk.fileScopes[sig.decl.File]
		if sc == nil {
			sc = bc.chk.pkgDefScopes[sig.pkg]
		}
		if len(subCopy) > 0 && sc != nil {
			monoScope := bc.chk.cloneFileScope(sc)
			for tpName, concTy := range subCopy {
				monoScope.explicitSym[tpName] = scalaLaySym{
					kind:            laySymResolvedType,
					pkg:             sig.pkg,
					preResolvedType: concTy,
				}
			}
			sc = monoScope
		}
		var dimOnlyTP []ScalaTypeParam
		for _, tp := range sig.typeParams {
			if tp.Bound == ScalaBoundDim {
				dimOnlyTP = append(dimOnlyTP, tp)
			} else if _, bound := subCopy[tp.Name]; !bound {
				dimOnlyTP = append(dimOnlyTP, tp)
			}
		}
		freshBC := bc.chk.newBodyChecker(sig.pkg, sc, dimOnlyTP, sig.decl.File)
		freshBC.initSigPerfContext(sig, subCopy)
		env := &layVarEnv{vars: map[string]layTypedVal{}}
		for _, tp := range sig.typeParams {
			if tp.Bound == ScalaBoundDim {
				d := LayDimArg{Sym: tp.Name}
				env.vars[tp.Name] = layTypedVal{ty: LayType{Kind: LayI32}, dimWitness: &d}
			}
		}
		if sig.isInstance {
			env.hasSelf = true
			env.self = layTypedVal{ty: substituteLayType(sig.recvType, subCopy, nil)}
		}
		for _, par := range sig.params {
			env.vars[par.Name] = layTypedVal{ty: substituteLayType(par.Type, subCopy, nil)}
		}
		subRet := substituteLayType(sig.retType, subCopy, nil)
		bodyCopy := sig.rawBody.Clone()
		got, err := freshBC.checkBody(&bodyCopy, env, &subRet, false)
		if err != nil {
			return err
		}
		if _, err := unifyLayTypes(got.ty, subRet); err != nil {
			return err
		}
		if err := freshBC.verifyFloatMetasResolvedAndInRange(subCopy); err != nil {
			return err
		}
		_, err = bc.chk.monomorphizeLayDefBody(sig, &bodyCopy, subCopy, freshBC, nil)
		return err
	})
}

func (c *scalaLayChecker) assembleCorpus() (*Corpus, error) {
	var allShapes []ShapeDecl
	var allConsts []ConstDecl
	var allMethods []MethodDecl
	var allKernels []KernelDecl

	if c.usedStencil6 {
		allShapes = append(allShapes, builtinStencil6ShapeDecl())
	}

	for _, lp := range c.allPkgs {
		impFrom := lp.pkgName
		if lp.isRoot {
			impFrom = ""
		}

		// 1. `.lam` shapes (skipping companion-refined shapes, which emit their concrete `.lay` `ShapeDecl` below!):
		for _, lf := range lp.lamFiles {
			for _, s := range lf.Shapes {
				if lp.refinedLam[s.Name] {
					continue
				}
				sc := s.Clone()
				sc.ImportedFrom = impFrom
				allShapes = append(allShapes, sc)
			}
			for _, cd := range lf.Consts {
				cc := cd.Clone()
				cc.ImportedFrom = impFrom
				allConsts = append(allConsts, cc)
			}
			for _, md := range lf.Methods {
				mc := md.Clone()
				mc.ImportedFrom = impFrom
				allMethods = append(allMethods, mc)
			}
		}

		// 2. Concrete (non-type-parameterized) `.lay` value structs, companion refinements, & buffer containers:
		for _, yf := range lp.layFiles {
			for _, cls := range yf.Classes {
				ci := c.pkgClasses[lp][cls.Name]
				hasValTP := false
				var dimParams []string
				for _, tp := range ci.typeParams {
					if tp.Bound == ScalaBoundDim {
						dimParams = append(dimParams, tp.Name)
					} else {
						hasValTP = true
					}
				}
				if hasValTP {
					continue // emitted per concrete instantiation from `c.monoLayStructs`!
				}
				slots := make([]SlotDecl, len(ci.fields))
				for i, f := range ci.fields {
					slots[i] = SlotDecl{
						Name: f.Name,
						Type: c.layTypeToASTTypeExpr(f.Type),
					}
				}
				allShapes = append(allShapes, ShapeDecl{
					Name:             ci.name,
					Module:           lp.modName,
					IsLay:            ci.isContainer,
					Untyped:          false,
					ScalaValueStruct: !ci.isContainer,
					DimParams:        dimParams,
					Slots:            slots,
					ImportedFrom:     impFrom,
					StartByte:        cls.StartByte,
					EndByte:          cls.EndByte,
				})
			}

			// 3. `.lay` top-level `val` constants:
			for _, cd := range yf.Consts {
				ci := c.pkgConsts[lp][cd.Name]
				symName := cd.Name
				if !lp.isRoot {
					symName = lp.modName + "_" + cd.Name
				}
				allConsts = append(allConsts, ConstDecl{
					Name:         symName,
					Module:       lp.modName,
					IsLay:        true,
					Value:        ci.layDecl.Value.Clone(),
					ImportedFrom: impFrom,
					StartByte:    cd.StartByte,
					EndByte:      cd.EndByte,
				})
			}

			// 4. Root `kernel def` entrypoints:
			if lp.isRoot {
				for _, dd := range yf.Defs {
					if !dd.IsKernel {
						continue
					}
					sig := c.pkgLayDefs[lp][dd.Name]
					var dimParams []string
					for _, tp := range sig.typeParams {
						dimParams = append(dimParams, tp.Name)
					}
					kParams := make([]KernelParam, len(sig.params))
					for i, p := range sig.params {
						kParams[i] = KernelParam{
							Name: p.Name,
							Type: c.layTypeToASTTypeExpr(p.Type),
						}
					}
					allKernels = append(allKernels, KernelDecl{
						Module:     lp.modName,
						IsLay:      true,
						Selector:   dd.Name,
						DimParams:  dimParams,
						Params:     kParams,
						ReturnType: c.layTypeToASTTypeExpr(sig.retType),
						Render:     dd.Render.Clone(),
						Body:       sig.decl.Body.Clone(),
						StartByte:  dd.StartByte,
						EndByte:    dd.EndByte,
					})
				}
			}
		}
	}

	// 5. Monomorphized parameterized `.lay` value structs & `.lay` methods in deterministic sorted order:
	var monoStructKeys []string
	for k := range c.monoLayStructs {
		monoStructKeys = append(monoStructKeys, k)
	}
	sort.Strings(monoStructKeys)
	for _, k := range monoStructKeys {
		allShapes = append(allShapes, c.monoLayStructs[k])
	}

	var extraConstKeys []string
	for k := range c.extraLamConsts {
		extraConstKeys = append(extraConstKeys, k)
	}
	sort.Strings(extraConstKeys)
	for _, k := range extraConstKeys {
		allConsts = append(allConsts, c.extraLamConsts[k])
	}

	var extraLamKeys []string
	for k := range c.extraLamMethods {
		extraLamKeys = append(extraLamKeys, k)
	}
	sort.Strings(extraLamKeys)
	for _, k := range extraLamKeys {
		allMethods = append(allMethods, c.extraLamMethods[k])
	}

	c.propagateMonoLayStageFlag()
	var monoMethodKeys []string
	for k := range c.monoLayMethods {
		monoMethodKeys = append(monoMethodKeys, k)
	}
	sort.Strings(monoMethodKeys)
	for _, k := range monoMethodKeys {
		allMethods = append(allMethods, c.monoLayMethods[k])
	}
	// Emit `k.fwd`, `k.bwd`, `k.vjp` `KernelDecl`s for any custom `grad k` blocks on root `@grad kernel def`s:
	for _, sp := range c.gradSpecs {
		if sp.IsCustom && sp.IsKernel && sp.IsRootPkg {
			allKernels = append(allKernels, c.buildCustomKernelGradDecls(sp)...)
		}
	}

	aliasMap := map[string]string{c.rootPkg.modName: c.rootPkg.modName}
	for _, lp := range c.allPkgs {
		aliasMap[lp.modName] = lp.modName
	}
	var corpusImports []ImportDecl
	for _, yf := range c.rootPkg.layFiles {
		for _, imp := range yf.Imports {
			dep := c.resolvedImpTarget[yf.Label+"\x00"+imp.PackagePath]
			corpusImports = append(corpusImports, ImportDecl{Path: imp.PackagePath, Alias: imp.Alias})
			if imp.Kind == scalaImportAlias && imp.Alias != "" && dep != nil {
				aliasMap[imp.Alias] = dep.modName
			}
		}
	}

	corpus := &Corpus{
		Dialect:           DialectScala,
		Package:           c.rootPkg.pkgName,
		Module:            c.rootPkg.modName,
		IsLay:             true,
		Imports:           corpusImports,
		Shapes:            allShapes,
		Consts:            allConsts,
		Methods:           allMethods,
		Kernels:           allKernels,
		AliasMap:          aliasMap,
		SubULPF32TolSites: normalizeSubULPTolSites(c.subULPTolSites),
	}
	corpus.ScalaGradSpecs = sortScalaGradSpecsBottomUp(corpus, c.gradSpecs)
	if len(corpus.ScalaGradSpecs) > 0 {
		if scalaGradSynthHook != nil {
			if err := scalaGradSynthHook(corpus); err != nil {
				return nil, err
			}
		} else {
			c.emitAstOnlyGradStubs(corpus)
		}
	}
	return corpus, nil
}

// emitAstOnlyGradStubs populates `IsSynthesized` type-consistent placeholder `Tape` and `fwd`/`bwd`/`vjp`
// declarations when `pkg/ast` runs standalone (without `pkg/lam` registered) so `ValidateAndSortDAG` succeeds.
func (c *scalaLayChecker) emitAstOnlyGradStubs(corpus *Corpus) {
	shapeMap := corpus.ShapeMap()
	for _, sp := range corpus.ScalaGradSpecs {
		if sp.IsCustom || sp.Synthesized {
			continue
		}
		impFrom := ""
		if !sp.IsRootPkg {
			impFrom = sp.Package
		}
		tapeSD := ShapeDecl{
			Name:          sp.TapeShapeName,
			Module:        sp.Module,
			IsLay:         sp.IsStage,
			IsSynthesized: true,
			DimParams:     append([]string(nil), sp.DimParams...),
			Slots:         []SlotDecl{{Name: "empty", Type: TypeExpr{Kind: TypeBuiltin, Name: "ZeroCot"}}},
			ImportedFrom:  impFrom,
		}
		corpus.Shapes = append(corpus.Shapes, tapeSD)
		shapeMap[tapeSD.Name] = tapeSD

		var dimNames, pNames []string
		for _, dp := range sp.DimParams {
			dimNames = append(dimNames, "_dim_"+dp)
		}
		for _, p := range sp.Params {
			pNames = append(pNames, p.Name)
		}
		zc := Expr{Kind: ExprZeroCot}
		tapeCtor := Expr{
			Kind:        ExprSend,
			Receiver:    &Expr{Kind: ExprIdent, Sym: sp.TapeShapeName},
			Selector:    "empty:",
			Keywords:    []string{"empty:"},
			Args:        []Expr{zc},
			SendKind:    SendShapeCtor,
			TargetShape: sp.TapeShapeName,
		}
		gradSD := shapeMap[sp.GradShapeName]
		gradArgs := make([]Expr, len(gradSD.Slots))
		var gKws []string
		var gSel strings.Builder
		for i, sl := range gradSD.Slots {
			gKws = append(gKws, sl.Name+":")
			gSel.WriteString(sl.Name + ":")
			gradArgs[i] = makeAstStubExprForTypeExpr(shapeMap, sl.Type)
		}
		gradCtor := Expr{
			Kind:        ExprSend,
			Receiver:    &Expr{Kind: ExprIdent, Sym: sp.GradShapeName},
			Selector:    gSel.String(),
			Keywords:    gKws,
			Args:        gradArgs,
			SendKind:    SendShapeCtor,
			TargetShape: sp.GradShapeName,
		}
		retStub := makeAstStubExprForTypeExpr(shapeMap, sp.ReturnType)
		corpus.Methods = append(corpus.Methods,
			MethodDecl{
				Module:        sp.Module,
				Selector:      sp.FwdMethodSel,
				Params:        append(append([]string(nil), dimNames...), pNames...),
				Body:          Body{Result: Expr{Kind: ExprTuple, Tuple: []Expr{retStub, tapeCtor}}},
				IsLay:         sp.IsStage,
				IsSynthesized: true,
				ImportedFrom:  impFrom,
			},
			MethodDecl{
				Module:        sp.Module,
				Selector:      sp.BwdMethodSel,
				Params:        append(append([]string(nil), dimNames...), "tape", "dOut"),
				Body:          Body{Result: gradCtor},
				IsLay:         sp.IsStage,
				IsSynthesized: true,
				ImportedFrom:  impFrom,
			},
			MethodDecl{
				Module:        sp.Module,
				Selector:      sp.VJPMethodSel,
				Params:        append(append(append([]string(nil), dimNames...), pNames...), "dOut"),
				Body:          Body{Result: gradCtor.Clone()},
				IsLay:         sp.IsStage,
				IsSynthesized: true,
				ImportedFrom:  impFrom,
			},
		)
	}
}

func makeAstStubExprForTypeExpr(shapeMap map[string]ShapeDecl, t TypeExpr) Expr {
	switch t.Kind {
	case TypeBuiltin:
		switch t.Name {
		case "f64":
			z := Expr{Kind: ExprFloat, FloatVal: 0.0}
			return MakePrimSend(DialectScala, OpToF64, &z)
		case "f32", "Float":
			z := Expr{Kind: ExprFloat, FloatVal: 0.0}
			return MakePrimSend(DialectScala, OpToF32, &z)
		case "i32":
			return Expr{Kind: ExprInt, IntVal: 0}
		case "bool":
			return Expr{Kind: ExprBool, BoolVal: false}
		default:
			return Expr{Kind: ExprZeroCot}
		}
	case TypeTuple:
		els := make([]Expr, len(t.Tuple))
		for i, el := range t.Tuple {
			els[i] = makeAstStubExprForTypeExpr(shapeMap, el)
		}
		return Expr{Kind: ExprTuple, Tuple: els}
	case TypeArray:
		el := makeAstStubExprForTypeExpr(shapeMap, *t.Elem)
		n := Expr{Kind: ExprInt, IntVal: 1}
		rng := MakePrimSend(DialectScala, OpIota, &n)
		b := Body{Result: el}
		lam := Expr{Kind: ExprBlock, BlockPars: []string{"_s"}, BlockBody: &b}
		return MakePrimSend(DialectScala, OpMap, &rng, lam)
	case TypeNamed:
		if sd, ok := shapeMap[t.Name]; ok {
			args := make([]Expr, len(sd.Slots))
			var kws []string
			var sel strings.Builder
			for i, sl := range sd.Slots {
				kws = append(kws, sl.Name+":")
				sel.WriteString(sl.Name + ":")
				args[i] = makeAstStubExprForTypeExpr(shapeMap, sl.Type)
			}
			r := Expr{Kind: ExprIdent, Sym: sd.Name}
			return Expr{
				Kind:        ExprSend,
				Receiver:    &r,
				Selector:    sel.String(),
				Keywords:    kws,
				Args:        args,
				SendKind:    SendShapeCtor,
				TargetShape: sd.Name,
			}
		}
	}
	return Expr{Kind: ExprZeroCot}
}

func bodyUsesLayStageOps(b Body) bool {
	var walkExpr func(e Expr) bool
	var walkBody func(body Body) bool
	walkBody = func(body Body) bool {
		for _, a := range body.Assigns {
			if walkExpr(a.Value) {
				return true
			}
		}
		return walkExpr(body.Result)
	}
	walkExpr = func(e Expr) bool {
		switch e.Kind {
		case ExprTuple:
			for _, el := range e.Tuple {
				if walkExpr(el) {
					return true
				}
			}
		case ExprBlock:
			if e.BlockBody != nil && walkBody(*e.BlockBody) {
				return true
			}
		case ExprSend:
			if e.EffectiveOp().IsLayOnly() {
				return true
			}
			if e.Receiver != nil && walkExpr(*e.Receiver) {
				return true
			}
			for _, a := range e.Args {
				if walkExpr(a) {
					return true
				}
			}
		}
		return false
	}
	return walkBody(b)
}

// liftSelectPrecArmTypes checks structural value compatibility between `onF32` (`t0`) and `onF64` (`t1`)
// and returns the resulting type parameterized by `precTy`.
func layTypeContainsFloatMeta(t LayType, target *layFloatMeta) bool {
	if target == nil {
		return false
	}
	want := target.find()
	var walk func(cur LayType) bool
	walk = func(cur LayType) bool {
		cur = cur.Deref()
		switch cur.Kind {
		case LayFloatLit:
			return cur.Meta != nil && cur.Meta.find() == want
		case LayTuple:
			for _, el := range cur.Elems {
				if walk(el) {
					return true
				}
			}
		case LayArr, LayView, LayBuf, LayBuf2D:
			return cur.Elem != nil && walk(*cur.Elem)
		case LayStruct:
			for _, f := range cur.Fields {
				if walk(f.Type) {
					return true
				}
			}
			for _, ta := range cur.TypeArgs {
				if walk(ta) {
					return true
				}
			}
		}
		return false
	}
	return walk(t)
}

func (bc *layBodyChecker) liftSelectPrecArmTypes(t0, t1, precTy LayType) (LayType, error) {
	t0 = t0.Deref()
	t1 = t1.Deref()
	if !t0.IsValueType() || !t1.IsValueType() || t0.Kind == LayOpaqueTape || t1.Kind == LayOpaqueTape {
		return LayType{}, fmt.Errorf("'selectPrec(onF32, onF64)' requires per-thread value types, got '%s' and '%s'", t0.String(), t1.String())
	}
	if t0.Kind == LayI32 && t1.IsFloatScalar() {
		t0 = LayType{Kind: LayF32}
	}
	if t1.Kind == LayI32 && t0.IsFloatScalar() {
		t1 = LayType{Kind: LayF64}
	}
	if t0.IsFloatScalar() && t1.IsFloatScalar() {
		if t0.Kind == LayTypeVar && t1.Kind == LayTypeVar && t0.VarName == t1.VarName {
			_, _ = unifyLayTypes(precTy, t0)
			return t0, nil
		}
		if t0.Kind == LayFloatLit {
			_, _ = unifyLayTypes(t0, LayType{Kind: LayF32})
			t0 = t0.Deref()
		}
		if t1.Kind == LayFloatLit {
			_, _ = unifyLayTypes(t1, LayType{Kind: LayF64})
			t1 = t1.Deref()
		}
		if t0.Kind == LayF64 && t1.Kind == LayF32 {
			return LayType{}, fmt.Errorf("'selectPrec(onF32, onF64)' first argument has type F64 and second has F32 (expected F32 first, F64 second)")
		}
		if t0.Kind == LayF32 && t1.Kind == LayF32 {
			_, _ = unifyLayTypes(precTy, LayType{Kind: LayF32})
			return LayType{Kind: LayF32}, nil
		}
		if t0.Kind == LayF64 && t1.Kind == LayF64 {
			_, _ = unifyLayTypes(precTy, LayType{Kind: LayF64})
			return LayType{Kind: LayF64}, nil
		}
		if t0.Kind == LayTypeVar {
			_, _ = unifyLayTypes(precTy, t0)
			return t0, nil
		}
		if t1.Kind == LayTypeVar {
			_, _ = unifyLayTypes(precTy, t1)
			return t1, nil
		}
		return precTy.Deref(), nil
	}
	if t0.Kind == LayI32 && t1.Kind == LayI32 {
		return LayType{Kind: LayI32}, nil
	}
	if t0.Kind == LayBool && t1.Kind == LayBool {
		return LayType{Kind: LayBool}, nil
	}
	if t0.Kind == LayTuple && t1.Kind == LayTuple && len(t0.Elems) == len(t1.Elems) {
		els := make([]LayType, len(t0.Elems))
		for i := range t0.Elems {
			el, err := bc.liftSelectPrecArmTypes(t0.Elems[i], t1.Elems[i], precTy)
			if err != nil {
				return LayType{}, err
			}
			els[i] = el
		}
		return LayType{Kind: LayTuple, Elems: els}, nil
	}
	if t0.Kind == LayArr && t1.Kind == LayArr && t0.ArrLen == t1.ArrLen {
		el, err := bc.liftSelectPrecArmTypes(*t0.Elem, *t1.Elem, precTy)
		if err != nil {
			return LayType{}, err
		}
		return LayType{Kind: LayArr, Elem: &el, ArrLen: t0.ArrLen}, nil
	}
	if t0.Kind == LayStruct && t1.Kind == LayStruct && t0.StructName == t1.StructName && len(t0.Fields) == len(t1.Fields) && len(t0.TypeArgs) == len(t1.TypeArgs) {
		targs := make([]LayType, len(t0.TypeArgs))
		for i := range t0.TypeArgs {
			ta, err := bc.liftSelectPrecArmTypes(t0.TypeArgs[i], t1.TypeArgs[i], precTy)
			if err != nil {
				return LayType{}, err
			}
			targs[i] = ta
		}
		flds := make([]LayStructField, len(t0.Fields))
		for i := range t0.Fields {
			ft, err := bc.liftSelectPrecArmTypes(t0.Fields[i].Type, t1.Fields[i].Type, precTy)
			if err != nil {
				return LayType{}, err
			}
			flds[i] = LayStructField{Name: t0.Fields[i].Name, Type: ft}
		}
		out := t0
		out.TypeArgs = targs
		out.Fields = flds
		return out, nil
	}
	u, err := unifyLayTypes(t0, t1)
	if err != nil {
		return LayType{}, fmt.Errorf("'selectPrec(onF32, onF64)' arm types '%s' and '%s' are incompatible: %v", t0.String(), t1.String(), err)
	}
	return u, nil
}

func (c *scalaLayChecker) propagateMonoLayStageFlag() {
	changed := true
	for changed {
		changed = false
		for mk, md := range c.monoLayMethods {
			if md.IsLay {
				continue
			}
			for _, calleeKey := range c.monoCalleeKeys[mk] {
				if calleeMD, ok := c.monoLayMethods[calleeKey]; ok && calleeMD.IsLay {
					md.IsLay = true
					c.monoLayMethods[mk] = md
					changed = true
					break
				}
			}
		}
	}
}
