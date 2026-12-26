package ast

import (
	"fmt"
	"sort"
	"strings"
)

// =============================================================================
// Step 3c: Pass-0 `@grad` Registration (`Struct.Cot`, `f.Tape`, `f.Grad`,
// Scalar Cotangent Algebra `+/∗/dot`, Same-File `grad f` Overrides, & Specs)
// =============================================================================

var scalaGradSynthHook func(c *Corpus) error

// RegisterScalaGradSynthesizer registers `pkg/lam`'s single-pass in-memory `@grad`
// synthesizer so `LoadCorpusFile` / `ParseCorpusWithPath` / `ParseCorpusWithDir`
// populate synthesized `Tape`, `fwd`, `bwd`, and `vjp` declarations automatically.
func RegisterScalaGradSynthesizer(fn func(c *Corpus) error) {
	scalaGradSynthHook = fn
}

type scalaCotMode int

const (
	cotUnresolved scalaCotMode = iota
	cotAutoLam                 // auto-lifted `.lam` `Name[T]` -> `Name[Cot(T)]`
	cotZero                    // 0 float-capable fields (omitted from `Grad`)
	cotSelf                    // pure-float fields where `Cot(Fi) == Fi` -> `S` itself
	cotSynth                   // mixed float + non-float fields -> synthesized `StructName.Cot`
)

type scalaLayGradInfo struct {
	target        *scalaLayDefSig
	baseShapeStem string // `<fn>` in root pkg, `<mangled_pkg>__<fn>` in imported pkg
	paramActive   []bool
	paramCotTypes []LayType
	outCotType    LayType
	gradClass     *scalaLayClassInfo
	scalarFloat   *LayType // non-nil when `*` and `dot` are synthesized on scalar `Grad`
	hasPlusMethod bool
	tapeIsStage   bool
	bodyHasStage  bool
	tapeType      LayType

	fwdSig *scalaLayDefSig
	bwdSig *scalaLayDefSig
	vjpSig *scalaLayDefSig

	// Populated when a same-file `grad f { ... }` custom override block is present:
	customBlock          *scalaLayGradBlock
	customScope          *scalaLayFileScope
	customTapeUnderlying LayType
	tapeWrapClass        *scalaLayClassInfo
	customFwdSig         *scalaLayDefSig
	customBwdSig         *scalaLayDefSig
	customVjpSig         *scalaLayDefSig // nil when `vjp` omitted (synthesized as `bwd ∘ fwd`)
	wrapFwdSig           *scalaLayDefSig
	wrapBwdSig           *scalaLayDefSig
	wrapVjpSig           *scalaLayDefSig
}

func formatScalaDisplayStructName(internalName, displayName string) string {
	if displayName != "" {
		return displayName
	}
	if strings.HasSuffix(internalName, "__Cot") {
		return strings.TrimSuffix(internalName, "__Cot") + ".Cot"
	}
	return internalName
}

func upperFirstASCII(s string) string {
	if s == "" {
		return ""
	}
	if s[0] >= 'a' && s[0] <= 'z' {
		return string(s[0]-'a'+'A') + s[1:]
	}
	return s
}

func collectReferencedParamsInLayType(t LayType, usedTypes map[string]bool, usedDims map[string]bool) {
	t = t.Deref()
	switch t.Kind {
	case LayTypeVar:
		usedTypes[t.VarName] = true
	case LayTuple:
		for _, el := range t.Elems {
			collectReferencedParamsInLayType(el, usedTypes, usedDims)
		}
	case LayArr:
		if t.Elem != nil {
			collectReferencedParamsInLayType(*t.Elem, usedTypes, usedDims)
		}
	case LayView, LayBuf:
		if t.Dim.Sym != "" {
			usedDims[t.Dim.Sym] = true
		}
		if t.Elem != nil {
			collectReferencedParamsInLayType(*t.Elem, usedTypes, usedDims)
		}
	case LayBuf2D:
		if t.Rows.Sym != "" {
			usedDims[t.Rows.Sym] = true
		}
		if t.Cols.Sym != "" {
			usedDims[t.Cols.Sym] = true
		}
		if t.Elem != nil {
			collectReferencedParamsInLayType(*t.Elem, usedTypes, usedDims)
		}
	case LayStruct:
		for _, ta := range t.TypeArgs {
			collectReferencedParamsInLayType(ta, usedTypes, usedDims)
		}
		for _, f := range t.Fields {
			collectReferencedParamsInLayType(f.Type, usedTypes, usedDims)
		}
	case LayContainer:
		for _, da := range t.DimArgs {
			if da.Sym != "" {
				usedDims[da.Sym] = true
			}
		}
		for _, ta := range t.TypeArgs {
			collectReferencedParamsInLayType(ta, usedTypes, usedDims)
		}
		for _, f := range t.Fields {
			collectReferencedParamsInLayType(f.Type, usedTypes, usedDims)
		}
	case LayOpaqueTape:
		for _, da := range t.DimArgs {
			if da.Sym != "" {
				usedDims[da.Sym] = true
			}
		}
		for _, ta := range t.TypeArgs {
			collectReferencedParamsInLayType(ta, usedTypes, usedDims)
		}
	}
}

func layTypesStructurallyIdentical(a, b LayType) bool {
	a = a.Deref()
	b = b.Deref()
	if a.Kind != b.Kind {
		return false
	}
	switch a.Kind {
	case LayF32, LayF64, LayI32, LayBool, LayHalo:
		return true
	case LayTypeVar:
		return a.VarName == b.VarName && a.VarBound == b.VarBound
	case LayTuple:
		if len(a.Elems) != len(b.Elems) {
			return false
		}
		for i := range a.Elems {
			if !layTypesStructurallyIdentical(a.Elems[i], b.Elems[i]) {
				return false
			}
		}
		return true
	case LayArr:
		return a.ArrLen == b.ArrLen && layTypesStructurallyIdentical(*a.Elem, *b.Elem)
	case LayView, LayBuf:
		return a.Dim.Equal(b.Dim) && layTypesStructurallyIdentical(*a.Elem, *b.Elem)
	case LayBuf2D:
		return a.Rows.Equal(b.Rows) && a.Cols.Equal(b.Cols) && layTypesStructurallyIdentical(*a.Elem, *b.Elem)
	case LayStruct, LayContainer:
		if a.StructName != b.StructName || len(a.TypeArgs) != len(b.TypeArgs) || len(a.DimArgs) != len(b.DimArgs) {
			return false
		}
		for i := range a.TypeArgs {
			if !layTypesStructurallyIdentical(a.TypeArgs[i], b.TypeArgs[i]) {
				return false
			}
		}
		for i := range a.DimArgs {
			if !a.DimArgs[i].Equal(b.DimArgs[i]) {
				return false
			}
		}
		return true
	case LayOpaqueTape:
		if a.TapeTarget != b.TapeTarget || len(a.TypeArgs) != len(b.TypeArgs) || len(a.DimArgs) != len(b.DimArgs) {
			return false
		}
		for i := range a.TypeArgs {
			if !layTypesStructurallyIdentical(a.TypeArgs[i], b.TypeArgs[i]) {
				return false
			}
		}
		for i := range a.DimArgs {
			if !a.DimArgs[i].Equal(b.DimArgs[i]) {
				return false
			}
		}
		return true
	}
	return false
}

// ensureClassCotInfo computes Pass-0 `StructName.Cot` metadata for `ci` (§7.1 lines 359–362).
func (c *scalaLayChecker) ensureClassCotInfo(ci *scalaLayClassInfo) error {
	if ci.cotMode != cotUnresolved {
		return nil
	}
	if err := c.ensureClassResolved(ci); err != nil {
		return err
	}
	if ci.isAutoLam {
		ci.cotMode = cotAutoLam
		return nil
	}
	if ci.isSynthesized {
		ci.cotMode = cotSelf
		return nil
	}

	var keptFields []LayStructField
	allFloat := len(ci.fields) > 0
	allIdentical := true
	hasBuf := false

	for _, f := range ci.fields {
		ct, hf, err := c.computeCotTypeAllowValVar(f.Type, true)
		if err != nil {
			return err
		}
		if !hf {
			allFloat = false
			allIdentical = false
			continue
		}
		if !layTypesStructurallyIdentical(ct, f.Type) || typeContainsValTypeVar(f.Type) {
			allIdentical = false
		}
		if ct.HasRuntimeBuffer() {
			hasBuf = true
		}
		keptFields = append(keptFields, LayStructField{Name: f.Name, Type: ct})
	}

	if len(keptFields) == 0 {
		ci.cotMode = cotZero
		return nil
	}
	if allFloat && allIdentical {
		ci.cotMode = cotSelf
		return nil
	}

	usedTypes := map[string]bool{}
	usedDims := map[string]bool{}
	for _, kf := range keptFields {
		collectReferencedParamsInLayType(kf.Type, usedTypes, usedDims)
	}
	var keptTP []ScalaTypeParam
	for _, tp := range ci.typeParams {
		if tp.Bound == ScalaBoundDim {
			if usedDims[tp.Name] {
				keptTP = append(keptTP, tp)
			}
		} else if usedTypes[tp.Name] {
			keptTP = append(keptTP, tp)
		}
	}

	cotName := ci.name + "__Cot"
	cotCI := &scalaLayClassInfo{
		pkg:           ci.pkg,
		name:          cotName,
		displayName:   ci.name + ".Cot",
		isContainer:   hasBuf,
		isSynthesized: true,
		parentClass:   ci,
		typeParams:    keptTP,
		fields:        keptFields,
		cotMode:       cotSelf,
	}
	ci.cotMode = cotSynth
	ci.cotClass = cotCI
	c.classesByName[cotName] = cotCI
	c.pkgClasses[ci.pkg][cotName] = cotCI
	return nil
}

func typeContainsValTypeVar(t LayType) bool {
	t = t.Deref()
	switch t.Kind {
	case LayTypeVar:
		return t.VarBound == ScalaBoundVal
	case LayTuple:
		for _, el := range t.Elems {
			if typeContainsValTypeVar(el) {
				return true
			}
		}
	case LayArr, LayView, LayBuf, LayBuf2D:
		return t.Elem != nil && typeContainsValTypeVar(*t.Elem)
	case LayStruct, LayContainer:
		for _, ta := range t.TypeArgs {
			if typeContainsValTypeVar(ta) {
				return true
			}
		}
	}
	return false
}

// computeCotType computes Pass-0 `Cot(t)` under §7.1's uniform float-only cotangent rule.
// Returns `(cotType, hasFloatLeaves, err)`.
func (c *scalaLayChecker) computeCotType(t LayType) (LayType, bool, error) {
	return c.computeCotTypeAllowValVar(t, false)
}

func (c *scalaLayChecker) computeCotTypeAllowValVar(t LayType, allowValVar bool) (LayType, bool, error) {
	t = t.Deref()
	switch t.Kind {
	case LayF32, LayF64, LayFloatLit:
		return t, true, nil

	case LayI32, LayBool, LayHalo:
		return LayType{}, false, nil

	case LayTypeVar:
		if t.VarBound == ScalaBoundFloat {
			return t, true, nil
		}
		if allowValVar {
			return t, true, nil
		}
		return LayType{}, false, fmt.Errorf("cannot determine Pass-0 cotangent of abstract '[%s: Val]'", t.VarName)

	case LayTuple:
		els := make([]LayType, len(t.Elems))
		anyFloat := false
		firstNonFloatIdx := -1
		for i, el := range t.Elems {
			ct, hf, err := c.computeCotTypeAllowValVar(el, allowValVar)
			if err != nil {
				return LayType{}, false, err
			}
			if hf {
				anyFloat = true
				els[i] = ct
			} else if firstNonFloatIdx < 0 {
				firstNonFloatIdx = i
			}
		}
		if !anyFloat {
			return LayType{}, false, nil
		}
		if firstNonFloatIdx >= 0 {
			return LayType{}, false, fmt.Errorf("boundary tuple '%s' mixes non-float slot ._%d ('%s'); declare a named 'case class' instead",
				t.String(), firstNonFloatIdx+1, t.Elems[firstNonFloatIdx].String())
		}
		return LayType{Kind: LayTuple, Elems: els}, true, nil

	case LayArr:
		elCot, hf, err := c.computeCotTypeAllowValVar(*t.Elem, allowValVar)
		if err != nil || !hf {
			return LayType{}, false, err
		}
		return LayType{Kind: LayArr, Elem: &elCot, ArrLen: t.ArrLen}, true, nil

	case LayBuf:
		elCot, hf, err := c.computeCotTypeAllowValVar(*t.Elem, allowValVar)
		if err != nil || !hf {
			return LayType{}, false, err
		}
		return LayType{Kind: LayBuf, Elem: &elCot, Dim: t.Dim}, true, nil

	case LayBuf2D:
		elCot, hf, err := c.computeCotTypeAllowValVar(*t.Elem, allowValVar)
		if err != nil || !hf {
			return LayType{}, false, err
		}
		return LayType{Kind: LayBuf2D, Elem: &elCot, Rows: t.Rows, Cols: t.Cols}, true, nil

	case LayStruct, LayContainer:
		ci := c.classesByName[t.StructName]
		if ci == nil {
			return LayType{}, false, fmt.Errorf("unknown case class %q", t.StructName)
		}
		if err := c.ensureClassCotInfo(ci); err != nil {
			return LayType{}, false, err
		}
		if ci.isAutoLam {
			elCot, hf, err := c.computeCotTypeAllowValVar(t.TypeArgs[0], allowValVar)
			if err != nil || !hf {
				return LayType{}, false, err
			}
			flds := make([]LayStructField, len(ci.lamDecl.Slots))
			for i, sl := range ci.lamDecl.Slots {
				flds[i] = LayStructField{Name: sl.Name, Type: elCot}
			}
			return LayType{
				Kind:       LayStruct,
				StructName: ci.name,
				StructPkg:  ci.pkg.pkgName,
				IsAutoLam:  true,
				TypeArgs:   []LayType{elCot},
				Fields:     flds,
			}, true, nil
		}

		// Evaluate `Cot` on the instantiated fields of `t`:
		var instKept []LayStructField
		allFloat := len(t.Fields) > 0
		allIdentical := true
		for _, f := range t.Fields {
			ct, hf, err := c.computeCotTypeAllowValVar(f.Type, allowValVar)
			if err != nil {
				return LayType{}, false, err
			}
			if !hf {
				allFloat = false
				allIdentical = false
				continue
			}
			if !layTypesStructurallyIdentical(ct, f.Type) {
				allIdentical = false
			}
			instKept = append(instKept, LayStructField{Name: f.Name, Type: ct})
		}
		if len(instKept) == 0 {
			return LayType{}, false, nil
		}
		if allFloat && allIdentical && ci.cotMode == cotSelf {
			return t, true, nil
		}
		if ci.cotClass == nil {
			return t, true, nil
		}

		// Map `ci.typeParams` bindings (`t.TypeArgs` / `t.DimArgs`) onto `ci.cotClass.typeParams`:
		typeSubst := map[string]LayType{}
		dimSubst := map[string]LayDimArg{}
		vIdx, dIdx := 0, 0
		for _, tp := range ci.typeParams {
			if tp.Bound == ScalaBoundDim {
				if dIdx < len(t.DimArgs) {
					dimSubst[tp.Name] = t.DimArgs[dIdx]
					dIdx++
				}
			} else {
				if vIdx < len(t.TypeArgs) {
					typeSubst[tp.Name] = t.TypeArgs[vIdx]
					vIdx++
				}
			}
		}
		return substituteLayType(c.makeIdentityClassType(ci.cotClass), typeSubst, dimSubst), true, nil
	}

	return LayType{}, false, nil
}

// ensureTopLevelDefResolved lazily resolves a top-level `.lay` `def` / `kernel def` signature
// (and its Pass-0 `@grad` `Tape` / `Grad` types when `HasGrad` is true) so declarations in any
// file or package order can reference `fn.Tape` and `fn.Grad` in headers.
func (c *scalaLayChecker) ensureTopLevelDefResolved(lp *scalaLayPkg, name string) error {
	existing, ok := c.pkgLayDefs[lp][name]
	if !ok {
		return fmt.Errorf("package %q has no function %q", lp.pkgName, name)
	}
	if existing.sigResolved {
		if existing.decl.HasGrad && existing.gradInfo == nil {
			return c.registerOnePass0GradSig(existing)
		}
		return nil
	}
	if c.defSigVisiting[existing] {
		return fmt.Errorf("%s:%d:%d: cyclic '@grad' signature dependency involving %q",
			existing.decl.File, existing.decl.Line, existing.decl.Col, existing.decl.Name)
	}
	c.defSigVisiting[existing] = true
	defer func() { c.defSigVisiting[existing] = false }()

	sc := c.fileScopes[existing.decl.File]
	if sc == nil {
		sc = c.pkgDefScopes[lp]
	}
	resolved, err := c.resolveDefSignature(lp, sc, existing.decl, false, LayType{}, "", existing.decl.TypeParams)
	if err != nil {
		return err
	}
	*existing = *resolved
	if existing.decl.HasGrad {
		return c.registerOnePass0GradSig(existing)
	}
	return nil
}

func (c *scalaLayChecker) resolveMemberTypeOnSymbol(
	callerScope *scalaLayFileScope,
	sym scalaLaySym,
	ownerLabel string,
	member string,
	args []ScalaTypeArg,
	callerEnv layTypeParamEnv,
	ctx string,
) (LayType, error) {
	switch sym.kind {
	case laySymClass:
		ci := sym.cls
		if member != "Cot" {
			return LayType{}, fmt.Errorf("case class %s has no nested type %q", ownerLabel, member)
		}
		if err := c.ensureClassCotInfo(ci); err != nil {
			return LayType{}, err
		}
		switch ci.cotMode {
		case cotZero:
			return LayType{}, fmt.Errorf("case class %s has zero float leaves and has no '.Cot' cotangent type", ownerLabel)
		case cotSelf, cotAutoLam:
			return LayType{}, fmt.Errorf("case class %s has pure-float fields so its cotangent type is '%s' itself ('.Cot' is only synthesized for mixed float/non-float structs)",
				ownerLabel, ci.name)
		case cotSynth:
			return c.instantiateTypeSymbol(callerScope, scalaLaySym{kind: laySymClass, pkg: ci.pkg, cls: ci.cotClass}, args, callerEnv, ctx)
		}

	case laySymLayDef:
		sig := sym.layDef
		if member != "Tape" && member != "Grad" {
			return LayType{}, fmt.Errorf("function %q has no nested type %q (expected '.Tape' or '.Grad')", ownerLabel, member)
		}
		if !sig.decl.HasGrad {
			return LayType{}, fmt.Errorf("'%s.%s' requires '@grad' on 'def %s'", ownerLabel, member, sig.decl.Name)
		}
		if err := c.ensureTopLevelDefResolved(sig.pkg, sig.decl.Name); err != nil {
			return LayType{}, err
		}
		gi := sig.gradInfo
		if member == "Grad" {
			return c.instantiateTypeSymbol(callerScope, scalaLaySym{kind: laySymClass, pkg: sig.pkg, cls: gi.gradClass}, args, callerEnv, ctx)
		}
		// `fn.Tape[Args...]`:
		if len(args) != len(sig.typeParams) {
			return LayType{}, fmt.Errorf("'%s.Tape' expects %d type/dimension argument(s), got %d in '%s'",
				ownerLabel, len(sig.typeParams), len(args), ctx)
		}
		typeSubst, dimSubst, err := c.bindTypeParamArgs(callerScope, sig.typeParams, args, callerEnv, ctx)
		if err != nil {
			return LayType{}, err
		}
		if callerScope != nil && callerScope.transparentTapeTarget == sig && gi.customBlock != nil {
			return substituteLayType(gi.customTapeUnderlying, typeSubst, dimSubst), nil
		}
		return substituteLayType(gi.tapeType, typeSubst, dimSubst), nil

	case laySymLamDef:
		if member == "Tape" || member == "Grad" {
			return LayType{}, fmt.Errorf("'%s.%s' requires '@grad' on a typed .lay 'def %s' (untyped .lam functions do not expose '@grad' companions)",
				ownerLabel, member, sym.lamDef.Selector)
		}
	}
	return LayType{}, fmt.Errorf("unknown qualified type %q", ctx)
}

// buildPass0GradInfos registers Pass-0 `Struct.Cot`, `f.Tape`, `f.Grad` (with `+`, `*`, `dot`),
// `f.fwd`, `f.bwd`, `f.vjp`, and validates all same-file `grad f { ... }` blocks (§7.1–§7.2).
func (c *scalaLayChecker) buildPass0GradInfos() error {
	// 1. Pre-compute `Struct.Cot` on all classes:
	var clsNames []string
	for name := range c.classesByName {
		clsNames = append(clsNames, name)
	}
	sort.Strings(clsNames)
	for _, name := range clsNames {
		if err := c.ensureClassCotInfo(c.classesByName[name]); err != nil {
			return err
		}
	}

	// 2. Register `@grad` companions for every `@grad` top-level `def` and `kernel def`:
	for _, lp := range c.allPkgs {
		for _, yf := range lp.layFiles {
			for i := range yf.Defs {
				dd := &yf.Defs[i]
				if !dd.HasGrad {
					continue
				}
				sig := c.pkgLayDefs[lp][dd.Name]
				if err := c.registerOnePass0GradSig(sig); err != nil {
					return err
				}
			}
		}
	}

	// 3. Validate all same-file custom `grad f { ... }` override blocks against Pass-0 `@grad` signatures:
	for _, lp := range c.allPkgs {
		for _, yf := range lp.layFiles {
			sc := c.fileScopes[yf.Label]
			for i := range yf.GradBlocks {
				gb := &yf.GradBlocks[i]
				targetSig := c.pkgLayDefs[lp][gb.TargetName]
				if err := c.validateCustomGradBlockPass0(lp, sc, gb, targetSig); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func (c *scalaLayChecker) registerOnePass0GradSig(sig *scalaLayDefSig) error {
	if sig.gradInfo != nil {
		return nil
	}
	lp := sig.pkg
	dd := sig.decl
	baseStem := dd.Name
	dispPrefix := dd.Name
	if !lp.isRoot && lp.pkgName != "" {
		baseStem = ManglePackageName(lp.pkgName) + "__" + dd.Name
	}

	paramAct := make([]bool, len(sig.params))
	paramCots := make([]LayType, len(sig.params))
	var gradFields []LayStructField
	var activePrimals []LayStructField
	gradHasBuf := false
	sigHasBuf := sig.retType.HasRuntimeBuffer()

	for _, tp := range sig.typeParams {
		if tp.Bound == ScalaBoundDim {
			sigHasBuf = true
		}
	}

	for i, par := range sig.params {
		if par.Type.HasRuntimeBuffer() {
			sigHasBuf = true
		}
		ct, hf, err := c.computeCotType(par.Type)
		if err != nil {
			return fmt.Errorf("%s:%d:%d: in '@grad def %s' parameter %q: %w", dd.File, dd.Line, dd.Col, dd.Name, par.Name, err)
		}
		paramAct[i] = hf
		paramCots[i] = ct
		if hf {
			if ct.HasRuntimeBuffer() {
				gradHasBuf = true
			}
			gradFields = append(gradFields, LayStructField{Name: par.Name, Type: ct})
			activePrimals = append(activePrimals, par)
		}
	}

	outCot, outHF, err := c.computeCotType(sig.retType)
	if err != nil {
		return fmt.Errorf("%s:%d:%d: in '@grad def %s' return type: %w", dd.File, dd.ReturnType.Line, dd.ReturnType.Col, dd.Name, err)
	}
	if !outHF {
		return fmt.Errorf("%s:%d:%d: '@grad def %s' return type '%s' has zero float leaves", dd.File, dd.ReturnType.Line, dd.ReturnType.Col, dd.Name, sig.retType.String())
	}

	gradName := baseStem + "__Grad"
	gradCI := &scalaLayClassInfo{
		pkg:           lp,
		name:          gradName,
		displayName:   dispPrefix + ".Grad",
		isContainer:   gradHasBuf,
		isSynthesized: true,
		gradOwner:     sig,
		typeParams:    append([]ScalaTypeParam(nil), sig.typeParams...),
		fields:        gradFields,
		cotMode:       cotSelf,
	}
	c.classesByName[gradName] = gradCI
	c.pkgClasses[lp][gradName] = gradCI

	gradTy := c.makeIdentityClassType(gradCI)
	tapeTy := c.makeIdentityOpaqueTapeType(sig, dispPrefix+".Tape", sigHasBuf)

	// Build Pass-0 `fwd`, `bwd`, and `vjp` companion signatures:
	fwdRetTy := LayType{Kind: LayTuple, Elems: []LayType{sig.retType, tapeTy}}
	fwdDecl := &scalaLayDefDecl{
		IsKernel: sig.decl.IsKernel,
		Name:     dd.Name + "__fwd",
		File:     dd.File,
		Line:     dd.Line,
		Col:      dd.Col,
	}
	fwdSig := &scalaLayDefSig{
		pkg:          lp,
		decl:         fwdDecl,
		typeParams:   append([]ScalaTypeParam(nil), sig.typeParams...),
		params:       append([]LayStructField(nil), sig.params...),
		clauses:      cloneClauseNames(sig.clauses),
		retType:      fwdRetTy,
		isGradMember: true,
		gradTarget:   sig,
		gradRole:     "fwd",
	}

	bwdDecl := &scalaLayDefDecl{
		IsKernel: sig.decl.IsKernel,
		Name:     dd.Name + "__bwd",
		File:     dd.File,
		Line:     dd.Line,
		Col:      dd.Col,
	}
	bwdSig := &scalaLayDefSig{
		pkg:        lp,
		decl:       bwdDecl,
		typeParams: append([]ScalaTypeParam(nil), sig.typeParams...),
		params: []LayStructField{
			{Name: "tape", Type: tapeTy},
			{Name: "dOut", Type: outCot},
		},
		clauses:      [][]string{{"tape", "dOut"}},
		retType:      gradTy,
		isGradMember: true,
		gradTarget:   sig,
		gradRole:     "bwd",
	}

	dOutName := "dOut"
	usedPar := map[string]bool{}
	for _, p := range sig.params {
		usedPar[p.Name] = true
	}
	for usedPar[dOutName] {
		dOutName = "_" + dOutName
	}
	vjpParams := append(append([]LayStructField(nil), sig.params...), LayStructField{Name: dOutName, Type: outCot})
	vjpClauses := append(cloneClauseNames(sig.clauses), []string{dOutName})
	vjpDecl := &scalaLayDefDecl{
		IsKernel: sig.decl.IsKernel,
		Name:     dd.Name + "__vjp",
		File:     dd.File,
		Line:     dd.Line,
		Col:      dd.Col,
	}
	vjpSig := &scalaLayDefSig{
		pkg:          lp,
		decl:         vjpDecl,
		typeParams:   append([]ScalaTypeParam(nil), sig.typeParams...),
		params:       vjpParams,
		clauses:      vjpClauses,
		retType:      gradTy,
		isGradMember: true,
		gradTarget:   sig,
		gradRole:     "vjp",
	}

	gi := &scalaLayGradInfo{
		target:        sig,
		baseShapeStem: baseStem,
		paramActive:   paramAct,
		paramCotTypes: paramCots,
		outCotType:    outCot,
		gradClass:     gradCI,
		tapeIsStage:   sigHasBuf,
		tapeType:      tapeTy,
		fwdSig:        fwdSig,
		bwdSig:        bwdSig,
		vjpSig:        vjpSig,
	}
	sig.gradInfo = gi

	// Synthesize scalar cotangent algebra (`+`, `*`, `dot`) when `f` is a scalar `.lay` `def`
	// (no runtime buffers in `f.Grad` or `f`'s parameters/return):
	if !gradHasBuf && !sigHasBuf {
		for _, gf := range gradFields {
			if gf.Name == "dot" {
				return fmt.Errorf("%s:%d:%d: parameter 'dot' on scalar '@grad def %s' collides with synthesized 'Grad.dot' method; rename parameter",
					dd.File, dd.Line, dd.Col, dd.Name)
			}
		}
		c.synthesizeScalarGradAlgebra(gi, activePrimals)
	}
	return nil
}

func (c *scalaLayChecker) makeIdentityOpaqueTapeType(sig *scalaLayDefSig, disp string, isStage bool) LayType {
	var vargs []LayType
	var dargs []LayDimArg
	for _, tp := range sig.typeParams {
		if tp.Bound == ScalaBoundDim {
			dargs = append(dargs, LayDimArg{Sym: tp.Name})
		} else {
			vargs = append(vargs, LayType{Kind: LayTypeVar, VarName: tp.Name, VarBound: tp.Bound})
		}
	}
	return LayType{
		Kind:        LayOpaqueTape,
		DisplayName: disp,
		StructPkg:   sig.pkg.pkgName,
		TapeTarget:  sig,
		TapeIsStage: isStage,
		TypeArgs:    vargs,
		DimArgs:     dargs,
	}
}

func cloneClauseNames(clauses [][]string) [][]string {
	out := make([][]string, len(clauses))
	for i := range clauses {
		out[i] = append([]string(nil), clauses[i]...)
	}
	return out
}

// =============================================================================
// Scalar `f.Grad` Cotangent Algebra Synthesis (`+`, `*`, `dot`, §7.1 lines 364–366)
// =============================================================================

func collectFloatLeafPrecisions(t LayType, hasF32, hasF64 *bool, typeVarName *string) {
	t = t.Deref()
	switch t.Kind {
	case LayF32:
		*hasF32 = true
	case LayF64:
		*hasF64 = true
	case LayTypeVar:
		if t.VarBound == ScalaBoundFloat {
			*typeVarName = t.VarName
		}
	case LayTuple:
		for _, el := range t.Elems {
			collectFloatLeafPrecisions(el, hasF32, hasF64, typeVarName)
		}
	case LayArr, LayView, LayBuf, LayBuf2D:
		if t.Elem != nil {
			collectFloatLeafPrecisions(*t.Elem, hasF32, hasF64, typeVarName)
		}
	case LayStruct, LayContainer:
		for _, f := range t.Fields {
			collectFloatLeafPrecisions(f.Type, hasF32, hasF64, typeVarName)
		}
	}
}

func determineGradScalarFloat(gradFields []LayStructField, retType LayType) (scalarTy LayType, allowScaleAndDot bool) {
	var hasF32, hasF64 bool
	var tvar string
	for _, f := range gradFields {
		collectFloatLeafPrecisions(f.Type, &hasF32, &hasF64, &tvar)
	}
	if len(gradFields) == 0 {
		collectFloatLeafPrecisions(retType, &hasF32, &hasF64, &tvar)
	}
	if tvar != "" {
		if hasF32 || hasF64 {
			// §7.1 line 365: generic `[T: Float]` mixing `T` with concrete `F32`/`F64` synthesizes `+` only!
			return LayType{}, false
		}
		return LayType{Kind: LayTypeVar, VarName: tvar, VarBound: ScalaBoundFloat}, true
	}
	if hasF64 {
		return LayType{Kind: LayF64}, true
	}
	return LayType{Kind: LayF32}, true
}

func makeScalaUnboundIdent(name string) Expr {
	return Expr{Kind: ExprIdent, Sym: "\x00unbound:" + name}
}

func makeScalaMemberRead(recv Expr, field string) Expr {
	r := recv.Clone()
	return Expr{
		Kind:      ExprSend,
		SendKind:  SendValue,
		Receiver:  &r,
		Selector:  field,
		Keywords:  []string{"\x00prop"},
	}
}

func makeScalaClassCtorAst(ci *scalaLayClassInfo, args []Expr) Expr {
	// Emit an explicit `SendValue` constructor call using `ci.name` (registered in `scope.explicitSym`
	// or resolved via `checkClassCtorCall`); even simpler, build `SendValue` on unbound `ci.name`!
	r := makeScalaUnboundIdent(ci.name)
	return Expr{
		Kind:     ExprSend,
		SendKind: SendValue,
		Receiver: &r,
		Args:     args,
	}
}

func (c *scalaLayChecker) buildValueCotAddAst(a, b Expr, ty LayType) Expr {
	ty = ty.Deref()
	switch ty.Kind {
	case LayF32, LayF64, LayTypeVar:
		ac := a.Clone()
		return MakePrimSend(DialectScala, OpAdd, &ac, b.Clone())

	case LayTuple:
		els := make([]Expr, len(ty.Elems))
		for i, el := range ty.Elems {
			els[i] = c.buildValueCotAddAst(MakeTupleProj(a.Clone(), i+1), MakeTupleProj(b.Clone(), i+1), el)
		}
		return Expr{Kind: ExprTuple, Tuple: els}

	case LayArr:
		ac := a.Clone()
		zipExpr := MakePrimSend(DialectScala, OpZip, &ac, b.Clone())
		pName := "_zp"
		pIdent := Expr{Kind: ExprIdent, Sym: pName}
		inner := c.buildValueCotAddAst(MakeTupleProj(pIdent, 1), MakeTupleProj(pIdent, 2), *ty.Elem)
		lamBody := Body{Result: inner}
		lam := Expr{Kind: ExprBlock, BlockPars: []string{pName}, BlockBody: &lamBody}
		return MakePrimSend(DialectScala, OpMap, &zipExpr, lam)

	case LayStruct:
		ci := c.classesByName[ty.StructName]
		args := make([]Expr, len(ty.Fields))
		for i, f := range ty.Fields {
			args[i] = c.buildValueCotAddAst(makeScalaMemberRead(a, f.Name), makeScalaMemberRead(b, f.Name), f.Type)
		}
		return makeScalaClassCtorAst(ci, args)
	}
	return a.Clone()
}

func (c *scalaLayChecker) buildValueCotScaleAst(a, s Expr, ty LayType, scalarTy LayType) Expr {
	ty = ty.Deref()
	scalarTy = scalarTy.Deref()
	switch ty.Kind {
	case LayF32, LayF64, LayTypeVar:
		ac := a.Clone()
		if scalarTy.Kind == LayF64 && ty.Kind == LayF32 {
			widen := MakePrimSend(DialectScala, OpToF64, &ac)
			prod := MakePrimSend(DialectScala, OpMul, &widen, s.Clone())
			return MakePrimSend(DialectScala, OpToF32, &prod)
		}
		return MakePrimSend(DialectScala, OpMul, &ac, s.Clone())

	case LayTuple:
		els := make([]Expr, len(ty.Elems))
		for i, el := range ty.Elems {
			els[i] = c.buildValueCotScaleAst(MakeTupleProj(a.Clone(), i+1), s, el, scalarTy)
		}
		return Expr{Kind: ExprTuple, Tuple: els}

	case LayArr:
		ac := a.Clone()
		pName := "_se"
		pIdent := Expr{Kind: ExprIdent, Sym: pName}
		inner := c.buildValueCotScaleAst(pIdent, s, *ty.Elem, scalarTy)
		lamBody := Body{Result: inner}
		lam := Expr{Kind: ExprBlock, BlockPars: []string{pName}, BlockBody: &lamBody}
		return MakePrimSend(DialectScala, OpMap, &ac, lam)

	case LayStruct:
		ci := c.classesByName[ty.StructName]
		args := make([]Expr, len(ty.Fields))
		for i, f := range ty.Fields {
			args[i] = c.buildValueCotScaleAst(makeScalaMemberRead(a, f.Name), s, f.Type, scalarTy)
		}
		return makeScalaClassCtorAst(ci, args)
	}
	return a.Clone()
}

func (c *scalaLayChecker) buildValueCotDotAst(gExpr, dExpr Expr, cotTy, primalTy, scalarTy LayType, terms *[]Expr) {
	cotTy = cotTy.Deref()
	primalTy = primalTy.Deref()
	scalarTy = scalarTy.Deref()

	switch cotTy.Kind {
	case LayF32, LayF64, LayTypeVar:
		gc := gExpr.Clone()
		prod := MakePrimSend(DialectScala, OpMul, &gc, dExpr.Clone())
		if scalarTy.Kind == LayF64 && cotTy.Kind == LayF32 {
			prod = MakePrimSend(DialectScala, OpToF64, &prod)
		}
		*terms = append(*terms, prod)

	case LayTuple:
		for i := range cotTy.Elems {
			c.buildValueCotDotAst(
				MakeTupleProj(gExpr.Clone(), i+1),
				MakeTupleProj(dExpr.Clone(), i+1),
				cotTy.Elems[i],
				primalTy.Elems[i],
				scalarTy,
				terms,
			)
		}

	case LayArr:
		// `g.zip(d).foldLeft(0.0) { (_dacc, _dp) => _dacc + dot(_dp._1, _dp._2) }`
		gc := gExpr.Clone()
		zipExpr := MakePrimSend(DialectScala, OpZip, &gc, dExpr.Clone())
		accName := "_dacc"
		pairName := "_dp"
		accId := Expr{Kind: ExprIdent, Sym: accName}
		pairId := Expr{Kind: ExprIdent, Sym: pairName}
		var subTerms []Expr
		c.buildValueCotDotAst(MakeTupleProj(pairId, 1), MakeTupleProj(pairId, 2), *cotTy.Elem, *primalTy.Elem, scalarTy, &subTerms)
		elemDot := sumScalarAstTerms(subTerms, scalarTy)
		stepSum := MakePrimSend(DialectScala, OpAdd, &accId, elemDot)
		lamBody := Body{Result: stepSum}
		lam := Expr{Kind: ExprBlock, BlockPars: []string{accName, pairName}, BlockBody: &lamBody}
		initZero := makeTypedZeroFloatLitAst(scalarTy)
		*terms = append(*terms, MakePrimSend(DialectScala, OpFoldLeft, &zipExpr, initZero, lam))

	case LayStruct:
		primalFieldMap := make(map[string]LayType, len(primalTy.Fields))
		for _, pf := range primalTy.Fields {
			primalFieldMap[pf.Name] = pf.Type
		}
		for _, cf := range cotTy.Fields {
			pfTy := primalFieldMap[cf.Name]
			c.buildValueCotDotAst(
				makeScalaMemberRead(gExpr, cf.Name),
				makeScalaMemberRead(dExpr, cf.Name),
				cf.Type,
				pfTy,
				scalarTy,
				terms,
			)
		}
	}
}

func makeTypedZeroFloatLitAst(scalarTy LayType) Expr {
	scalarTy = scalarTy.Deref()
	switch scalarTy.Kind {
	case LayF64:
		return Expr{Kind: ExprFloat, FloatVal: 0.0, FloatSuffix: 'd'}
	case LayF32:
		return Expr{Kind: ExprFloat, FloatVal: 0.0, FloatSuffix: 'f'}
	default:
		return Expr{Kind: ExprFloat, FloatVal: 0.0}
	}
}

func sumScalarAstTerms(terms []Expr, scalarTy LayType) Expr {
	if len(terms) == 0 {
		return makeTypedZeroFloatLitAst(scalarTy)
	}
	acc := terms[0]
	for i := 1; i < len(terms); i++ {
		prev := acc
		acc = MakePrimSend(DialectScala, OpAdd, &prev, terms[i])
	}
	return acc
}

func (c *scalaLayChecker) synthesizeScalarGradAlgebra(gi *scalaLayGradInfo, activePrimals []LayStructField) {
	gradCI := gi.gradClass
	sig := gi.target
	lp := sig.pkg
	dd := sig.decl
	gradTy := c.makeIdentityClassType(gradCI)
	selfExpr := Expr{Kind: ExprSelf}

	// Ensure `gradCI` and any synthesized `Struct__Cot` classes are visible in `dd.File`'s scope for Pass-1 AST checking:
	sc := c.fileScopes[dd.File]
	if sc != nil {
		sc.explicitSym[gradCI.name] = scalaLaySym{kind: laySymClass, pkg: lp, cls: gradCI}
		for name, ci := range c.classesByName {
			if ci.isSynthesized {
				if _, exists := sc.explicitSym[name]; !exists {
					sc.explicitSym[name] = scalaLaySym{kind: laySymClass, pkg: ci.pkg, cls: ci}
				}
			}
		}
	}

	// 1. `def +(o: Grad): Grad`
	oIdent := Expr{Kind: ExprIdent, Sym: "o"}
	addArgs := make([]Expr, len(gradCI.fields))
	for i, f := range gradCI.fields {
		addArgs[i] = c.buildValueCotAddAst(
			makeScalaMemberRead(selfExpr, f.Name),
			makeScalaMemberRead(oIdent, f.Name),
			f.Type,
		)
	}
	plusBody := Body{Result: makeScalaClassCtorAst(gradCI, addArgs)}
	plusDecl := &scalaLayDefDecl{
		IsInstance: true,
		Receiver:   gradCI.name,
		Name:       "+",
		Body:       plusBody.Clone(),
		File:       dd.File,
		Line:       dd.Line,
		Col:        dd.Col,
	}
	c.layInstMethods[gradCI.name+">>+"] = &scalaLayDefSig{
		pkg:           lp,
		decl:          plusDecl,
		isInstance:    true,
		isSynthesized: true,
		recvType:      gradTy,
		recvHead:      gradCI.name,
		typeParams:    append([]ScalaTypeParam(nil), gradCI.typeParams...),
		params:        []LayStructField{{Name: "o", Type: gradTy}},
		clauses:       [][]string{{"o"}},
		retType:       gradTy,
		rawBody:       plusBody.Clone(),
	}
	gi.hasPlusMethod = true

	// 2. Check `ScalarFloat` precision rule for `*` and `dot`:
	scalarTy, okScaleDot := determineGradScalarFloat(gradCI.fields, sig.retType)
	if !okScaleDot {
		return
	}
	gi.scalarFloat = &scalarTy

	// 3. `def *(s: ScalarFloat): Grad`
	sIdent := Expr{Kind: ExprIdent, Sym: "s"}
	scaleArgs := make([]Expr, len(gradCI.fields))
	for i, f := range gradCI.fields {
		scaleArgs[i] = c.buildValueCotScaleAst(
			makeScalaMemberRead(selfExpr, f.Name),
			sIdent,
			f.Type,
			scalarTy,
		)
	}
	mulBody := Body{Result: makeScalaClassCtorAst(gradCI, scaleArgs)}
	mulDecl := &scalaLayDefDecl{
		IsInstance: true,
		Receiver:   gradCI.name,
		Name:       "*",
		Body:       mulBody.Clone(),
		File:       dd.File,
		Line:       dd.Line,
		Col:        dd.Col,
	}
	c.layInstMethods[gradCI.name+">>*"] = &scalaLayDefSig{
		pkg:           lp,
		decl:          mulDecl,
		isInstance:    true,
		isSynthesized: true,
		recvType:      gradTy,
		recvHead:      gradCI.name,
		typeParams:    append([]ScalaTypeParam(nil), gradCI.typeParams...),
		params:        []LayStructField{{Name: "s", Type: scalarTy}},
		clauses:       [][]string{{"s"}},
		retType:       gradTy,
		rawBody:       mulBody.Clone(),
	}

	// 4. `def dot(dP1: T1, ...): ScalarFloat`
	dotParams := make([]LayStructField, len(activePrimals))
	dotParamNames := make([]string, len(activePrimals))
	var dotTerms []Expr
	for i, ap := range activePrimals {
		pName := "d" + upperFirstASCII(ap.Name)
		dotParams[i] = LayStructField{Name: pName, Type: ap.Type}
		dotParamNames[i] = pName
		c.buildValueCotDotAst(
			makeScalaMemberRead(selfExpr, gradCI.fields[i].Name),
			Expr{Kind: ExprIdent, Sym: pName},
			gradCI.fields[i].Type,
			ap.Type,
			scalarTy,
			&dotTerms,
		)
	}
	dotBody := Body{Result: sumScalarAstTerms(dotTerms, scalarTy)}
	dotDecl := &scalaLayDefDecl{
		IsInstance: true,
		Receiver:   gradCI.name,
		Name:       "dot",
		Body:       dotBody.Clone(),
		File:       dd.File,
		Line:       dd.Line,
		Col:        dd.Col,
	}
	c.layInstMethods[gradCI.name+">>dot"] = &scalaLayDefSig{
		pkg:           lp,
		decl:          dotDecl,
		isInstance:    true,
		isSynthesized: true,
		recvType:      gradTy,
		recvHead:      gradCI.name,
		typeParams:    append([]ScalaTypeParam(nil), gradCI.typeParams...),
		params:        dotParams,
		clauses:       [][]string{dotParamNames},
		retType:       scalarTy,
		rawBody:       dotBody.Clone(),
	}
}

// =============================================================================
// Same-File Custom `grad f { ... }` Block Validation & Lowering (§7.2 lines 378–382)
// =============================================================================

func verifyMatchingTypeParamLists(want, got []ScalaTypeParam, ctx string) error {
	if len(got) != len(want) {
		return fmt.Errorf("%s declares %d type/dimension parameter(s), but target '@grad' header declares %d", ctx, len(got), len(want))
	}
	for i := range want {
		if got[i].Name != want[i].Name || got[i].Bound != want[i].Bound {
			return fmt.Errorf("%s type/dimension parameter #%d ('%s: %s') must match '@grad' header ('%s: %s') 1-for-1",
				ctx, i+1, got[i].Name, got[i].Bound.String(), want[i].Name, want[i].Bound.String())
		}
	}
	return nil
}

func (c *scalaLayChecker) cloneFileScope(src *scalaLayFileScope) *scalaLayFileScope {
	out := &scalaLayFileScope{
		file:        src.file,
		ownPkg:      src.ownPkg,
		pkgAliases:  make(map[string]*scalaLayPkg, len(src.pkgAliases)),
		explicitSym: make(map[string]scalaLaySym, len(src.explicitSym)+6),
		wildcardSym: make(map[string]scalaLaySym, len(src.wildcardSym)),
		ambigWild:   make(map[string][]string, len(src.ambigWild)),
	}
	for k, v := range src.pkgAliases {
		out.pkgAliases[k] = v
	}
	for k, v := range src.explicitSym {
		out.explicitSym[k] = v
	}
	for k, v := range src.wildcardSym {
		out.wildcardSym[k] = v
	}
	for k, v := range src.ambigWild {
		out.ambigWild[k] = append([]string(nil), v...)
	}
	return out
}

func (c *scalaLayChecker) validateCustomGradBlockPass0(
	lp *scalaLayPkg,
	fileScope *scalaLayFileScope,
	gb *scalaLayGradBlock,
	targetSig *scalaLayDefSig,
) error {
	gi := targetSig.gradInfo
	if err := verifyMatchingTypeParamLists(targetSig.typeParams, gb.TypeParams, fmt.Sprintf("custom 'grad %s'", gb.TargetName)); err != nil {
		return fmt.Errorf("%s:%d:%d: %w", gb.File, gb.Line, gb.Col, err)
	}
	if gb.TapeAlias == nil {
		return fmt.Errorf("%s:%d:%d: custom 'grad %s' must declare 'opaque type Tape = ...'", gb.File, gb.Line, gb.Col, gb.TargetName)
	}
	if len(gb.TapeAlias.TypeParams) > 0 {
		if err := verifyMatchingTypeParamLists(targetSig.typeParams, gb.TapeAlias.TypeParams, fmt.Sprintf("opaque type Tape in 'grad %s'", gb.TargetName)); err != nil {
			return fmt.Errorf("%s:%d:%d: %w", gb.TapeAlias.File, gb.TapeAlias.Line, gb.TapeAlias.Col, err)
		}
	}

	env := makeTypeParamEnv(targetSig.typeParams)
	tapeUnderlying, err := c.resolveTypeAst(fileScope, gb.TapeAlias.Target, env)
	if err != nil {
		return fmt.Errorf("%s:%d:%d: in 'grad %s' opaque type Tape: %w", gb.TapeAlias.File, gb.TapeAlias.Line, gb.TapeAlias.Col, gb.TargetName, err)
	}
	if tapeUnderlying.HasView() {
		return fmt.Errorf("%s:%d:%d: in 'grad %s': 'opaque type Tape' cannot hold an unmaterialized 'View' ('%s')",
			gb.TapeAlias.File, gb.TapeAlias.Line, gb.TapeAlias.Col, gb.TargetName, tapeUnderlying.String())
	}

	// Build internal 1-slot wrapper class `<baseShapeStem>__Tape(v: <tapeUnderlying>)` so `f.Tape`
	// has a concrete nominal `ShapeDecl` across `f.fwd` and `f.bwd`!
	usedTapeTypes := map[string]bool{}
	usedTapeDims := map[string]bool{}
	collectReferencedParamsInLayType(tapeUnderlying, usedTapeTypes, usedTapeDims)
	var keptTapeTP []ScalaTypeParam
	for _, tp := range targetSig.typeParams {
		if tp.Bound == ScalaBoundDim {
			if usedTapeDims[tp.Name] {
				keptTapeTP = append(keptTapeTP, tp)
			}
		} else if usedTapeTypes[tp.Name] {
			keptTapeTP = append(keptTapeTP, tp)
		}
	}
	tapeWrapName := gi.baseShapeStem + "__Tape"
	tapeWrapCI := &scalaLayClassInfo{
		pkg:           lp,
		name:          tapeWrapName,
		displayName:   targetSig.decl.Name + ".Tape",
		isContainer:   tapeUnderlying.HasRuntimeBuffer(),
		isSynthesized: false, // user-authored custom `grad` block
		typeParams:    keptTapeTP,
		fields:        []LayStructField{{Name: "v", Type: tapeUnderlying}},
		cotMode:       cotSelf,
	}
	c.classesByName[tapeWrapName] = tapeWrapCI
	c.pkgClasses[lp][tapeWrapName] = tapeWrapCI

	if tapeUnderlying.HasRuntimeBuffer() {
		gi.tapeIsStage = true
		gi.tapeType.TapeIsStage = true
	}

	// Validate optional `case class Grad(...)` 1-for-1 against Pass-0 `gi.gradClass`!
	if gb.GradClass != nil {
		if len(gb.GradClass.TypeParams) > 0 {
			if err := verifyMatchingTypeParamLists(targetSig.typeParams, gb.GradClass.TypeParams, fmt.Sprintf("case class Grad in 'grad %s'", gb.TargetName)); err != nil {
				return fmt.Errorf("%s:%d:%d: %w", gb.GradClass.File, gb.GradClass.Line, gb.GradClass.Col, err)
			}
		}
		if len(gb.GradClass.Methods) > 0 {
			return fmt.Errorf("%s:%d:%d: custom 'case class Grad' in 'grad %s' cannot declare custom methods (cotangent algebra '+/*/.dot' is synthesized automatically)",
				gb.GradClass.File, gb.GradClass.Line, gb.GradClass.Col, gb.TargetName)
		}
		if len(gb.GradClass.Fields) != len(gi.gradClass.fields) {
			return fmt.Errorf("%s:%d:%d: 'case class Grad' in 'grad %s' declares %d field(s), expected %d float-bearing parameter cotangent(s)",
				gb.GradClass.File, gb.GradClass.Line, gb.GradClass.Col, gb.TargetName, len(gb.GradClass.Fields), len(gi.gradClass.fields))
		}
		for i, fl := range gb.GradClass.Fields {
			wantF := gi.gradClass.fields[i]
			if fl.Name != wantF.Name {
				return fmt.Errorf("%s:%d:%d: 'case class Grad' field #%d in 'grad %s' must be named %q (matching '@grad def %s' parameter order), got %q",
					gb.GradClass.File, fl.Line, fl.Col, i+1, gb.TargetName, wantF.Name, gb.TargetName, fl.Name)
			}
			gotFT, err := c.resolveTypeAst(fileScope, fl.Type, env)
			if err != nil {
				return fmt.Errorf("%s:%d:%d: in 'grad %s' Grad field %q: %w", gb.GradClass.File, fl.Line, fl.Col, gb.TargetName, fl.Name, err)
			}
			if !layTypesStructurallyIdentical(gotFT, wantF.Type) {
				return fmt.Errorf("%s:%d:%d: in 'grad %s' Grad field %q: expected cotangent type '%s', got '%s'",
					gb.GradClass.File, fl.Line, fl.Col, gb.TargetName, fl.Name, wantF.Type.String(), gotFT.String())
			}
		}
	}

	// Build local scope inside `grad f { ... }` where `Tape` (and `f.Tape[...]`) is transparent (`= tapeUnderlying`)
	// and `Grad` resolves to `gi.gradClass`!
	customScope := c.cloneFileScope(fileScope)
	customScope.transparentTapeTarget = targetSig
	taCopy := *gb.TapeAlias
	taCopy.TypeParams = nil // already in `env` via enclosing `grad f[...]`!
	taCopy.File = gb.File
	customScope.explicitSym["Tape"] = scalaLaySym{
		kind:            laySymResolvedType,
		pkg:             lp,
		preResolvedType: tapeUnderlying,
	}
	customScope.explicitSym["Grad"] = scalaLaySym{
		kind: laySymClass,
		pkg:  lp,
		cls:  gi.gradClass,
	}
	customScope.explicitSym[tapeWrapCI.name] = scalaLaySym{
		kind: laySymClass,
		pkg:  lp,
		cls:  tapeWrapCI,
	}
	if fileScope != nil {
		fileScope.explicitSym[tapeWrapCI.name] = scalaLaySym{
			kind: laySymClass,
			pkg:  lp,
			cls:  tapeWrapCI,
		}
	}

	gi.customBlock = gb
	gi.customScope = customScope
	gi.customTapeUnderlying = tapeUnderlying
	gi.tapeWrapClass = tapeWrapCI

	var fwdDD, bwdDD, vjpDD *scalaLayDefDecl
	for i := range gb.Methods {
		md := &gb.Methods[i]
		switch md.Name {
		case "fwd":
			if fwdDD != nil {
				return fmt.Errorf("%s:%d:%d: duplicate 'def fwd' in 'grad %s'", md.File, md.Line, md.Col, gb.TargetName)
			}
			fwdDD = md
		case "bwd":
			if bwdDD != nil {
				return fmt.Errorf("%s:%d:%d: duplicate 'def bwd' in 'grad %s'", md.File, md.Line, md.Col, gb.TargetName)
			}
			bwdDD = md
		case "vjp":
			if vjpDD != nil {
				return fmt.Errorf("%s:%d:%d: duplicate 'def vjp' in 'grad %s'", md.File, md.Line, md.Col, gb.TargetName)
			}
			vjpDD = md
		default:
			return fmt.Errorf("%s:%d:%d: unexpected method %q in 'grad %s' (only 'fwd', 'bwd', and optional 'vjp' are allowed)",
				md.File, md.Line, md.Col, md.Name, gb.TargetName)
		}
	}
	if fwdDD == nil || bwdDD == nil {
		return fmt.Errorf("%s:%d:%d: custom 'grad %s' must define both 'def fwd' and 'def bwd'", gb.File, gb.Line, gb.Col, gb.TargetName)
	}

	resolveCustomMember := func(md *scalaLayDefDecl) (*scalaLayDefSig, error) {
		if len(md.TypeParams) > 0 {
			if err := verifyMatchingTypeParamLists(targetSig.typeParams, md.TypeParams, fmt.Sprintf("'def %s' in 'grad %s'", md.Name, gb.TargetName)); err != nil {
				return nil, fmt.Errorf("%s:%d:%d: %w", md.File, md.Line, md.Col, err)
			}
		}
		var pars []LayStructField
		for _, cl := range md.Clauses {
			for _, par := range cl {
				pt, err := c.resolveTypeAst(customScope, par.Type, env)
				if err != nil {
					return nil, fmt.Errorf("%s:%d:%d: in 'grad %s' '%s' parameter %q: %w", md.File, par.Line, par.Col, gb.TargetName, md.Name, par.Name, err)
				}
				pars = append(pars, LayStructField{Name: par.Name, Type: pt})
			}
		}
		rt, err := c.resolveTypeAst(customScope, md.ReturnType, env)
		if err != nil {
			return nil, fmt.Errorf("%s:%d:%d: in 'grad %s' '%s' return type: %w", md.File, md.ReturnType.Line, md.ReturnType.Col, gb.TargetName, md.Name, err)
		}
		return &scalaLayDefSig{
			pkg:        lp,
			decl:       md,
			typeParams: append([]ScalaTypeParam(nil), targetSig.typeParams...),
			params:     pars,
			clauses:    md.ParamClauseNames(),
			retType:    rt,
			rawBody:    md.Body.Clone(),
		}, nil
	}

	cFwd, err := resolveCustomMember(fwdDD)
	if err != nil {
		return err
	}
	wantFwdRet := LayType{Kind: LayTuple, Elems: []LayType{targetSig.retType, tapeUnderlying}}
	if err := verifyCustomMemberSig(cFwd, targetSig.clauses, targetSig.params, wantFwdRet, fmt.Sprintf("'def fwd' in 'grad %s'", gb.TargetName)); err != nil {
		return fmt.Errorf("%s:%d:%d: %w", fwdDD.File, fwdDD.Line, fwdDD.Col, err)
	}

	cBwd, err := resolveCustomMember(bwdDD)
	if err != nil {
		return err
	}
	wantBwdParams := []LayStructField{
		{Name: "tape", Type: tapeUnderlying},
		{Name: "dOut", Type: gi.outCotType},
	}
	wantGradTy := c.makeIdentityClassType(gi.gradClass)
	if err := verifyCustomMemberSig(cBwd, [][]string{{"tape", "dOut"}}, wantBwdParams, wantGradTy, fmt.Sprintf("'def bwd' in 'grad %s'", gb.TargetName)); err != nil {
		return fmt.Errorf("%s:%d:%d: %w", bwdDD.File, bwdDD.Line, bwdDD.Col, err)
	}

	// Bind `fwd` and `bwd` inside `customScope` so a hand-written `def vjp` can call `fwd(...)` and `bwd(t, dOut)` directly!
	customScope.explicitSym["fwd"] = scalaLaySym{kind: laySymLayDef, pkg: lp, layDef: cFwd}
	customScope.explicitSym["bwd"] = scalaLaySym{kind: laySymLayDef, pkg: lp, layDef: cBwd}

	var cVjp *scalaLayDefSig
	if vjpDD != nil {
		cVjp, err = resolveCustomMember(vjpDD)
		if err != nil {
			return err
		}
		if err := verifyCustomMemberSig(cVjp, gi.vjpSig.clauses, gi.vjpSig.params, wantGradTy, fmt.Sprintf("'def vjp' in 'grad %s'", gb.TargetName)); err != nil {
			return fmt.Errorf("%s:%d:%d: %w", vjpDD.File, vjpDD.Line, vjpDD.Col, err)
		}
	}

	gi.customFwdSig = cFwd
	gi.customBwdSig = cBwd
	gi.customVjpSig = cVjp
	gi.gradClass.isSynthesized = false
	return nil
}

func verifyCustomMemberSig(
	got *scalaLayDefSig,
	wantClauses [][]string,
	wantParams []LayStructField,
	wantRet LayType,
	ctx string,
) error {
	if len(got.clauses) != len(wantClauses) {
		return fmt.Errorf("%s declares %d parameter clause(s), expected %d", ctx, len(got.clauses), len(wantClauses))
	}
	for ci := range wantClauses {
		if len(got.clauses[ci]) != len(wantClauses[ci]) {
			return fmt.Errorf("%s clause #%d declares %d parameter(s), expected %d", ctx, ci+1, len(got.clauses[ci]), len(wantClauses[ci]))
		}
	}
	for i := range wantParams {
		if !layTypesStructurallyIdentical(got.params[i].Type, wantParams[i].Type) {
			return fmt.Errorf("%s parameter #%d (%q) has type '%s', expected '%s'",
				ctx, i+1, got.params[i].Name, got.params[i].Type.String(), wantParams[i].Type.String())
		}
	}
	if !layTypesStructurallyIdentical(got.retType, wantRet) {
		return fmt.Errorf("%s return type '%s' does not match expected '%s'", ctx, got.retType.String(), wantRet.String())
	}
	return nil
}

// checkCustomGradBlocksPass1 typechecks all hand-written `grad f { ... }` bodies and builds
// concrete wrapper ASTs for `gi.fwdSig`, `gi.bwdSig`, and `gi.vjpSig`.
func (c *scalaLayChecker) checkCustomGradBlocksPass1(checkedDefs map[*scalaLayDefSig]*layBodyChecker) error {
	checkWithScope := func(sig *scalaLayDefSig, sc *scalaLayFileScope) error {
		bc := c.newBodyChecker(sig.pkg, sc, sig.typeParams, sig.decl.File)
		env := &layVarEnv{vars: map[string]layTypedVal{}}
		for _, tp := range sig.typeParams {
			if tp.Bound == ScalaBoundDim {
				d := LayDimArg{Sym: tp.Name}
				env.vars[tp.Name] = layTypedVal{ty: LayType{Kind: LayI32}, dimWitness: &d}
			}
		}
		for _, par := range sig.params {
			env.vars[par.Name] = layTypedVal{ty: par.Type}
		}
		got, err := bc.checkBody(&sig.decl.Body, env, &sig.retType, false)
		if err != nil {
			return err
		}
		if _, err := unifyLayTypes(got.ty, sig.retType); err != nil {
			return bc.errAtExpr(sig.decl.Body.Result, "in '%s': body returns '%s', expected '%s' (%v)",
				sig.decl.Name, got.ty.String(), sig.retType.String(), err)
		}
		if err := bc.verifyFloatMetasResolvedAndInRange(nil); err != nil {
			return err
		}
		checkedDefs[sig] = bc
		return nil
	}

	for _, lp := range c.allPkgs {
		for _, yf := range lp.layFiles {
			for i := range yf.Defs {
				sig := c.pkgLayDefs[lp][yf.Defs[i].Name]
				gi := sig.gradInfo
				if gi == nil || gi.customBlock == nil {
					continue
				}

				// 1. Typecheck user's inner `customFwdSig`, `customBwdSig`, and optional `customVjpSig`:
				customFileKey := sig.decl.File + "\x00custom_" + sig.decl.Name
				c.fileScopes[customFileKey] = gi.customScope
				gi.customFwdSig.decl.File = customFileKey
				gi.customBwdSig.decl.File = customFileKey
				gi.customFwdSig.decl.Name = sig.decl.Name + "__custom_fwd"
				gi.customBwdSig.decl.Name = sig.decl.Name + "__custom_bwd"
				if err := checkWithScope(gi.customFwdSig, gi.customScope); err != nil {
					return err
				}
				if err := checkWithScope(gi.customBwdSig, gi.customScope); err != nil {
					return err
				}
				if gi.customVjpSig != nil {
					gi.customVjpSig.decl.File = customFileKey
					gi.customVjpSig.decl.Name = sig.decl.Name + "__custom_vjp"
					if err := checkWithScope(gi.customVjpSig, gi.customScope); err != nil {
						return err
					}
				}

				// 2. Build wrapper bodies on `gi.wrapFwdSig`, `gi.wrapBwdSig`, and `gi.wrapVjpSig` wrapping/unwrapping `tapeWrapClass(v)`!
				wrapScope := c.cloneFileScope(gi.customScope)
				wrapScope.transparentTapeTarget = nil
				wrapScope.explicitSym["__inner_fwd"] = scalaLaySym{kind: laySymLayDef, pkg: lp, layDef: gi.customFwdSig}
				wrapScope.explicitSym["__inner_bwd"] = scalaLaySym{kind: laySymLayDef, pkg: lp, layDef: gi.customBwdSig}
				if gi.customVjpSig != nil {
					wrapScope.explicitSym["__inner_vjp"] = scalaLaySym{kind: laySymLayDef, pkg: lp, layDef: gi.customVjpSig}
				}

				// Build `gi.fwdSig` body: `{ val _cf = __inner_fwd[TArgs...](p1, ...); (_cf._1, TapeWrap(_cf._2)) }`
				fwdCallArgs := make([][]Expr, len(gi.fwdSig.clauses))
				pIdx := 0
				for ci, cl := range gi.fwdSig.clauses {
					fwdCallArgs[ci] = make([]Expr, len(cl))
					for j := range cl {
						fwdCallArgs[ci][j] = Expr{Kind: ExprIdent, Sym: gi.fwdSig.params[pIdx].Name}
						pIdx++
					}
				}
				tArgs := makeIdentityCallTypeArgs(sig.typeParams)
				innerFwdCall := makeScalaDirectCallChain("__inner_fwd", tArgs, fwdCallArgs)
				cfVar := "_cf_res"
				cfId := Expr{Kind: ExprIdent, Sym: cfVar}
				tapeTArgs := makeIdentityCallTypeArgs(gi.tapeWrapClass.typeParams)
				wrappedTape := makeScalaDirectCallChain(gi.tapeWrapClass.name, tapeTArgs, [][]Expr{{MakeTupleProj(cfId, 2)}})
				fwdWrapBody := Body{
					Temps:   []string{cfVar},
					Assigns: []AssignStmt{{Var: cfVar, Value: innerFwdCall}},
					Result:  Expr{Kind: ExprTuple, Tuple: []Expr{MakeTupleProj(cfId, 1), wrappedTape}},
				}

				tapeParamId := Expr{Kind: ExprIdent, Sym: "tape"}
				dOutParamId := Expr{Kind: ExprIdent, Sym: "dOut"}
				bwdWrapBody := Body{
					Result: makeScalaDirectCallChain("__inner_bwd", tArgs, [][]Expr{{makeScalaMemberRead(tapeParamId, "v"), dOutParamId}}),
				}

				var vjpWrapBody Body
				if gi.customVjpSig != nil {
					vjpCallArgs := make([][]Expr, len(gi.vjpSig.clauses))
					vpIdx := 0
					for ci, cl := range gi.vjpSig.clauses {
						vjpCallArgs[ci] = make([]Expr, len(cl))
						for j := range cl {
							vjpCallArgs[ci][j] = Expr{Kind: ExprIdent, Sym: gi.vjpSig.params[vpIdx].Name}
							vpIdx++
						}
					}
					vjpWrapBody = Body{
						Result: makeScalaDirectCallChain("__inner_vjp", tArgs, vjpCallArgs),
					}
				} else {
					dOutLastName := gi.vjpSig.params[len(gi.vjpSig.params)-1].Name
					vjpWrapBody = Body{
						Temps:   []string{cfVar},
						Assigns: []AssignStmt{{Var: cfVar, Value: innerFwdCall.Clone()}},
						Result:  makeScalaDirectCallChain("__inner_bwd", tArgs, [][]Expr{{MakeTupleProj(cfId, 2), Expr{Kind: ExprIdent, Sym: dOutLastName}}}),
					}
				}

				// Build concrete `wrapFwdSig`, `wrapBwdSig`, `wrapVjpSig` typed permanently with `tapeWrapClass`!
				tapeWrapTy := c.makeIdentityClassType(gi.tapeWrapClass)
				gradWrapTy := c.makeIdentityClassType(gi.gradClass)
				wrapFileKey := sig.decl.File + "\x00wrap_" + sig.decl.Name
				c.fileScopes[wrapFileKey] = wrapScope

				wFwdDecl := *gi.fwdSig.decl
				wFwdDecl.File = wrapFileKey
				wFwdDecl.Body = fwdWrapBody.Clone()
				gi.wrapFwdSig = &scalaLayDefSig{
					pkg:        lp,
					decl:       &wFwdDecl,
					typeParams: append([]ScalaTypeParam(nil), sig.typeParams...),
					params:     append([]LayStructField(nil), gi.fwdSig.params...),
					clauses:    cloneClauseNames(gi.fwdSig.clauses),
					retType:    LayType{Kind: LayTuple, Elems: []LayType{sig.retType, tapeWrapTy}},
					rawBody:    fwdWrapBody.Clone(),
				}

				wBwdDecl := *gi.bwdSig.decl
				wBwdDecl.File = wrapFileKey
				wBwdDecl.Body = bwdWrapBody.Clone()
				gi.wrapBwdSig = &scalaLayDefSig{
					pkg:        lp,
					decl:       &wBwdDecl,
					typeParams: append([]ScalaTypeParam(nil), sig.typeParams...),
					params: []LayStructField{
						{Name: "tape", Type: tapeWrapTy},
						{Name: "dOut", Type: gi.outCotType},
					},
					clauses: [][]string{{"tape", "dOut"}},
					retType: gradWrapTy,
					rawBody: bwdWrapBody.Clone(),
				}

				wVjpDecl := *gi.vjpSig.decl
				wVjpDecl.File = wrapFileKey
				wVjpDecl.Body = vjpWrapBody.Clone()
				gi.wrapVjpSig = &scalaLayDefSig{
					pkg:        lp,
					decl:       &wVjpDecl,
					typeParams: append([]ScalaTypeParam(nil), sig.typeParams...),
					params:     append([]LayStructField(nil), gi.vjpSig.params...),
					clauses:    cloneClauseNames(gi.vjpSig.clauses),
					retType:    gradWrapTy,
					rawBody:    vjpWrapBody.Clone(),
				}

				if err := checkWithScope(gi.wrapFwdSig, wrapScope); err != nil {
					return err
				}
				if err := checkWithScope(gi.wrapBwdSig, wrapScope); err != nil {
					return err
				}
				if err := checkWithScope(gi.wrapVjpSig, wrapScope); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func makeIdentityCallTypeArgs(tps []ScalaTypeParam) []ScalaTypeArg {
	if len(tps) == 0 {
		return nil
	}
	out := make([]ScalaTypeArg, len(tps))
	for i, tp := range tps {
		out[i] = ScalaTypeArg{
			Type: ScalaTypeAst{
				Kind:     ScalaTypeQual,
				QualPath: []string{tp.Name},
			},
		}
	}
	return out
}

func makeScalaDirectCallChain(fnName string, targs []ScalaTypeArg, clauses [][]Expr) Expr {
	cur := makeScalaUnboundIdent(fnName)
	for i, cl := range clauses {
		r := cur
		var cta []ScalaTypeArg
		op := OpNone
		if i == 0 {
			cta = targs
		} else {
			op = OpAt
		}
		cur = Expr{
			Kind:         ExprSend,
			Op:           op,
			SendKind:     SendValue,
			Receiver:     &r,
			CallTypeArgs: cta,
			Args:         cl,
		}
	}
	return cur
}

// =============================================================================
// Monomorphized `ScalaGradSpec` Emission & Concrete `Tape` / `Grad` Shapes
// =============================================================================

func (c *scalaLayChecker) concreteGradShapeName(gi *scalaLayGradInfo, concTypeSubst map[string]LayType) string {
	return c.ensureMonoLayStructOrContainer(gi.gradClass, concTypeSubst)
}

func (c *scalaLayChecker) concreteTapeShapeName(gi *scalaLayGradInfo, concTypeSubst map[string]LayType) string {
	if gi.customBlock != nil && gi.tapeWrapClass != nil {
		return c.ensureMonoLayStructOrContainer(gi.tapeWrapClass, concTypeSubst)
	}
	var parts []string
	for _, tp := range gi.target.typeParams {
		if tp.Bound != ScalaBoundDim {
			parts = append(parts, layTypeMangleToken(concTypeSubst[tp.Name]))
		}
	}
	name := gi.baseShapeStem + "__Tape"
	if len(parts) > 0 {
		name += "_lay_" + strings.Join(parts, "_")
	}
	return name
}

func (c *scalaLayChecker) ensureMonoLayStructOrContainer(ci *scalaLayClassInfo, typeSubst map[string]LayType) string {
	var valParts []string
	var keptDims []string
	usedDims := map[string]bool{}
	slots := make([]SlotDecl, len(ci.fields))
	for i, f := range ci.fields {
		ft := substituteLayType(f.Type, typeSubst, nil)
		c.registerConcreteStructsInType(ft)
		collectReferencedParamsInLayType(ft, map[string]bool{}, usedDims)
		slots[i] = SlotDecl{
			Name: f.Name,
			Type: c.layTypeToASTTypeExpr(ft),
		}
	}
	for _, tp := range ci.typeParams {
		if tp.Bound == ScalaBoundDim {
			if usedDims[tp.Name] {
				keptDims = append(keptDims, tp.Name)
			}
		} else {
			valParts = append(valParts, layTypeMangleToken(typeSubst[tp.Name]))
		}
	}
	if len(slots) == 0 {
		slots = []SlotDecl{{Name: "empty", Type: TypeExpr{Kind: TypeBuiltin, Name: "ZeroCot"}}}
	}
	monoName := ci.name
	if len(valParts) > 0 {
		monoName = ci.name + "_lay_" + strings.Join(valParts, "_")
	}
	if _, exists := c.monoLayStructs[monoName]; exists {
		return monoName
	}
	impFrom := ci.pkg.pkgName
	if ci.pkg.isRoot {
		impFrom = ""
	}
	c.monoLayStructs[monoName] = ShapeDecl{
		Name:          monoName,
		Module:        ci.pkg.modName,
		IsLay:         ci.isContainer || len(keptDims) > 0,
		Untyped:       false,
		IsSynthesized: ci.isSynthesized,
		DimParams:     keptDims,
		Slots:         slots,
		ImportedFrom:  impFrom,
	}

	// If `ci` is a scalar `Grad` class with synthesized `+`, `*`, `dot`, enqueue those methods at `typeSubst` too!
	for _, opSel := range []string{"+", "*", "dot"} {
		if mSig, ok := c.layInstMethods[ci.name+">>"+opSel]; ok {
			bc := c.newBodyChecker(ci.pkg, c.fileScopes[mSig.decl.File], nil, mSig.decl.File)
			bc.enqueueMonoJob(mSig, typeSubst)
		}
	}
	return monoName
}

func (c *scalaLayChecker) recordGradInstantiation(
	sig *scalaLayDefSig,
	concTypeSubst map[string]LayType,
	checkedDefs map[*scalaLayDefSig]*layBodyChecker,
) error {
	gi := sig.gradInfo
	if gi == nil {
		return nil
	}
	var floatParamName, floatArgName string
	for _, tp := range sig.typeParams {
		if tp.Bound == ScalaBoundFloat {
			floatParamName = tp.Name
			floatArgName = layTypeMangleToken(concTypeSubst[tp.Name])
		}
	}
	specKey := sig.pkg.modName + "." + sig.decl.Name + "#" + floatArgName
	if c.recordedGradSpecs[specKey] {
		return nil
	}
	c.recordedGradSpecs[specKey] = true

	var dimParams []string
	for _, tp := range sig.typeParams {
		if tp.Bound == ScalaBoundDim {
			dimParams = append(dimParams, tp.Name)
		}
	}

	// Ensure concrete primal method is monomorphized when `!sig.decl.IsKernel`:
	primalMonoSel := sig.decl.Name
	if !sig.decl.IsKernel {
		bcTmp := c.newBodyChecker(sig.pkg, c.fileScopes[sig.decl.File], nil, sig.decl.File)
		primalMonoSel = bcTmp.computeMonoSelector(sig, concTypeSubst)
		bcTmp.enqueueMonoJob(sig, concTypeSubst)
	}

	gradShapeName := c.concreteGradShapeName(gi, concTypeSubst)
	tapeShapeName := c.concreteTapeShapeName(gi, concTypeSubst)

	kParams := make([]KernelParam, len(sig.params))
	paramCots := make([]TypeExpr, len(sig.params))
	isStage := gi.tapeIsStage || gi.bodyHasStage || len(dimParams) > 0
	for i, par := range sig.params {
		subPar := substituteLayType(par.Type, concTypeSubst, nil)
		c.registerConcreteStructsInType(subPar)
		if subPar.HasRuntimeBuffer() {
			isStage = true
		}
		kParams[i] = KernelParam{
			Name: par.Name,
			Type: c.layTypeToASTTypeExpr(subPar),
		}
		if gi.paramActive[i] {
			subCot := substituteLayType(gi.paramCotTypes[i], concTypeSubst, nil)
			c.registerConcreteStructsInType(subCot)
			paramCots[i] = c.layTypeToASTTypeExpr(subCot)
		} else {
			paramCots[i] = TypeExpr{Kind: TypeBuiltin, Name: "ZeroCot"}
		}
	}
	subRet := substituteLayType(sig.retType, concTypeSubst, nil)
	c.registerConcreteStructsInType(subRet)
	if subRet.HasRuntimeBuffer() {
		isStage = true
	}
	subOutCot := substituteLayType(gi.outCotType, concTypeSubst, nil)
	c.registerConcreteStructsInType(subOutCot)

	bcHelper := c.newBodyChecker(sig.pkg, c.fileScopes[sig.decl.File], nil, sig.decl.File)
	fwdSel := bcHelper.computeMonoSelector(gi.fwdSig, concTypeSubst)
	bwdSel := bcHelper.computeMonoSelector(gi.bwdSig, concTypeSubst)
	vjpSel := bcHelper.computeMonoSelector(gi.vjpSig, concTypeSubst)

	var customTapeAST *TypeExpr
	if gi.customBlock != nil {
		subTape := substituteLayType(gi.customTapeUnderlying, concTypeSubst, nil)
		c.registerConcreteStructsInType(subTape)
		if subTape.HasRuntimeBuffer() {
			isStage = true
		}
		te := c.layTypeToASTTypeExpr(subTape)
		customTapeAST = &te

		// Monomorphize the custom `fwd`, `bwd`, and `vjp` wrapper `MethodDecl`s!
		bcHelper.enqueueMonoJob(gi.wrapFwdSig, concTypeSubst)
		bcHelper.enqueueMonoJob(gi.wrapBwdSig, concTypeSubst)
		bcHelper.enqueueMonoJob(gi.wrapVjpSig, concTypeSubst)
	}

	scalarFloatStr := ""
	if !isStage {
		if gi.scalarFloat != nil {
			subSF := substituteLayType(*gi.scalarFloat, concTypeSubst, nil).Deref()
			if subSF.Kind == LayF64 {
				scalarFloatStr = "f64"
			} else {
				scalarFloatStr = "f32"
			}
		} else if gi.hasPlusMethod {
			scalarFloatStr = "+"
		}
	}

	var fwdKSel, bwdKSel, vjpKSel string
	if sig.decl.IsKernel && sig.pkg.isRoot {
		fwdKSel = sig.decl.Name + ".fwd"
		bwdKSel = sig.decl.Name + ".bwd"
		vjpKSel = sig.decl.Name + ".vjp"
	}

	_ = checkedDefs
	c.gradSpecs = append(c.gradSpecs, ScalaGradSpec{
		Package:        sig.pkg.pkgName,
		Module:         sig.pkg.modName,
		File:           sig.decl.File,
		IsRootPkg:      sig.pkg.isRoot,
		OrigName:       sig.decl.Name,
		MonoPrimalSel:  primalMonoSel,
		FloatParamName: floatParamName,
		FloatArgName:   floatArgName,
		DimParams:      dimParams,
		IsKernel:       sig.decl.IsKernel,
		IsStage:        isStage,
		IsCustom:       gi.customBlock != nil,
		IsRemat:        sig.decl.GradRemat,
		Params:         kParams,
		ParamClauses:   cloneClauseNames(sig.clauses),
		ParamActive:    append([]bool(nil), gi.paramActive...),
		ParamCotTypes:  paramCots,
		ReturnType:     c.layTypeToASTTypeExpr(subRet),
		OutCotType:     c.layTypeToASTTypeExpr(subOutCot),
		GradShapeName:  gradShapeName,
		TapeShapeName:  tapeShapeName,
		CustomTapeType: customTapeAST,
		ScalarFloat:    scalarFloatStr,
		FwdMethodSel:   fwdSel,
		BwdMethodSel:   bwdSel,
		VJPMethodSel:   vjpSel,
		FwdKernelSel:   fwdKSel,
		BwdKernelSel:   bwdKSel,
		VJPKernelSel:   vjpKSel,
		Synthesized:    gi.customBlock != nil,
	})
	return nil
}

// buildCustomKernelGradDecls emits `k.fwd`, `k.bwd`, and `k.vjp` `KernelDecl`s for a custom `grad k` block on `@grad kernel def k`.
func (c *scalaLayChecker) buildCustomKernelGradDecls(spec ScalaGradSpec) []KernelDecl {
	tapeArgs := make([]DimSpec, 0, len(spec.DimParams))
	if tapeSD, ok := c.monoLayStructs[spec.TapeShapeName]; ok {
		for _, dp := range tapeSD.DimParams {
			tapeArgs = append(tapeArgs, DimSpec{Atoms: []string{dp}})
		}
	}
	tapeTy := TypeExpr{Kind: TypeNamed, Name: spec.TapeShapeName, TypeArgs: tapeArgs}

	gradArgs := make([]DimSpec, 0, len(spec.DimParams))
	if gradSD, ok := c.monoLayStructs[spec.GradShapeName]; ok {
		for _, dp := range gradSD.DimParams {
			gradArgs = append(gradArgs, DimSpec{Atoms: []string{dp}})
		}
	}
	gradTy := TypeExpr{Kind: TypeNamed, Name: spec.GradShapeName, TypeArgs: gradArgs}

	// Build direct calls to the monomorphized `MethodDecl`s (`spec.FwdMethodSel`, `spec.BwdMethodSel`, `spec.VJPMethodSel`),
	// passing `_dim_<dp>` witnesses first!
	makeCallBody := func(methodSel string, paramNames []string) Body {
		var args []Expr
		for _, dp := range spec.DimParams {
			args = append(args, Expr{Kind: ExprIdent, Sym: "_dim_" + dp})
		}
		for _, pn := range paramNames {
			args = append(args, Expr{Kind: ExprIdent, Sym: pn})
		}
		r := Expr{Kind: ExprIdent, Sym: spec.Module}
		return Body{
			Result: Expr{
				Kind:         ExprSend,
				Receiver:     &r,
				Selector:     methodSel,
				Args:         args,
				SendKind:     SendModuleMethod,
				TargetModule: spec.Module,
			},
		}
	}

	pNames := make([]string, len(spec.Params))
	for i, p := range spec.Params {
		pNames[i] = p.Name
	}

	fwdKD := KernelDecl{
		Module:     spec.Module,
		IsLay:      true,
		Selector:   spec.FwdKernelSel,
		DimParams:  append([]string(nil), spec.DimParams...),
		Params:     append([]KernelParam(nil), spec.Params...),
		ReturnType: TypeExpr{Kind: TypeTuple, Tuple: []TypeExpr{spec.ReturnType.Clone(), tapeTy.Clone()}},
		Body:       makeCallBody(spec.FwdMethodSel, pNames),
	}
	bwdKD := KernelDecl{
		Module:    spec.Module,
		IsLay:     true,
		Selector:  spec.BwdKernelSel,
		DimParams: append([]string(nil), spec.DimParams...),
		Params: []KernelParam{
			{Name: "tape", Type: tapeTy.Clone()},
			{Name: "dOut", Type: spec.OutCotType.Clone()},
		},
		ReturnType: gradTy.Clone(),
		Body:       makeCallBody(spec.BwdMethodSel, []string{"tape", "dOut"}),
	}
	vjpParams := append(append([]KernelParam(nil), spec.Params...), KernelParam{Name: "dOut", Type: spec.OutCotType.Clone()})
	vjpParamNames := append(append([]string(nil), pNames...), "dOut")
	vjpKD := KernelDecl{
		Module:     spec.Module,
		IsLay:      true,
		Selector:   spec.VJPKernelSel,
		DimParams:  append([]string(nil), spec.DimParams...),
		Params:     vjpParams,
		ReturnType: gradTy.Clone(),
		Body:       makeCallBody(spec.VJPMethodSel, vjpParamNames),
	}
	return []KernelDecl{fwdKD, bwdKD, vjpKD}
}

// sortScalaGradSpecsBottomUp orders `specs` bottom-up so any `@grad` function called inside another
// `@grad` function (either primally `g(...)` or higher-order `g.vjp`/`g.fwd`/`g.bwd`) is synthesized first!
func sortScalaGradSpecsBottomUp(c *Corpus, specs []ScalaGradSpec) []ScalaGradSpec {
	if len(specs) <= 1 {
		return specs
	}
	methodBodyByKey := map[string]Body{}
	for _, md := range c.Methods {
		methodBodyByKey[md.Key()] = md.Body
	}
	kernelBodyBySel := map[string]Body{}
	for _, kd := range c.Kernels {
		kernelBodyBySel[kd.Selector] = kd.Body
	}

	// Map every primal / fwd / bwd / vjp method key to its spec index:
	specIdxByKey := map[string]int{}
	for i, sp := range specs {
		if !sp.IsKernel {
			specIdxByKey[sp.Module+"."+sp.MonoPrimalSel] = i
		}
		if sp.FwdMethodSel != "" {
			specIdxByKey[sp.Module+"."+sp.FwdMethodSel] = i
		}
		if sp.BwdMethodSel != "" {
			specIdxByKey[sp.Module+"."+sp.BwdMethodSel] = i
		}
		if sp.VJPMethodSel != "" {
			specIdxByKey[sp.Module+"."+sp.VJPMethodSel] = i
		}
	}

	deps := make([][]int, len(specs))
	for i, sp := range specs {
		var rootBody Body
		if sp.IsKernel {
			rootBody = kernelBodyBySel[sp.OrigName]
		} else {
			rootBody = methodBodyByKey[sp.Module+"."+sp.MonoPrimalSel]
		}
		visitedMethods := map[string]bool{}
		seenDep := map[int]bool{}
		var walkBody func(b Body)
		var walkExpr func(e Expr)
		walkBody = func(b Body) {
			for _, a := range b.Assigns {
				walkExpr(a.Value)
			}
			walkExpr(b.Result)
		}
		walkExpr = func(e Expr) {
			switch e.Kind {
			case ExprTuple:
				for _, el := range e.Tuple {
					walkExpr(el)
				}
			case ExprBlock:
				if e.BlockBody != nil {
					walkBody(*e.BlockBody)
				}
			case ExprSend:
				if e.Receiver != nil {
					walkExpr(*e.Receiver)
				}
				for _, arg := range e.Args {
					walkExpr(arg)
				}
				if e.SendKind == SendModuleMethod {
					calleeKey := e.TargetModule + "." + e.Selector
					if depIdx, ok := specIdxByKey[calleeKey]; ok && depIdx != i && !seenDep[depIdx] {
						seenDep[depIdx] = true
						deps[i] = append(deps[i], depIdx)
					}
					if !visitedMethods[calleeKey] {
						visitedMethods[calleeKey] = true
						if cb, ok := methodBodyByKey[calleeKey]; ok {
							walkBody(cb)
						}
					}
				}
			}
		}
		walkBody(rootBody)
	}

	var ordered []ScalaGradSpec
	state := make([]int, len(specs)) // 0=unvisited, 1=visiting, 2=done
	var dfs func(u int)
	dfs = func(u int) {
		if state[u] != 0 {
			return
		}
		state[u] = 1
		for _, v := range deps[u] {
			dfs(v)
		}
		state[u] = 2
		ordered = append(ordered, specs[u])
	}
	for i := range specs {
		dfs(i)
	}
	return ordered
}

// =============================================================================
// Pass-1 Expression Resolution for `fn.fwd`, `fn.bwd`, `fn.vjp`, `fn.Grad(...)`,
// `Struct.Cot(...)` (including `pkgAlias.` and `fn[T].fwd(...)` forms)
// =============================================================================

func isScalaGradMemberIdent(m string) bool {
	return m == "fwd" || m == "bwd" || m == "vjp" || m == "Grad" || m == "Tape"
}

func (bc *layBodyChecker) tryCheckQualifiedGradOrCotCall(
	fullExpr *Expr,
	base Expr,
	extra []pendingClause,
	env *layVarEnv,
	expected *LayType,
	inClosure bool,
) (bool, layTypedVal, error) {
	if base.Receiver == nil {
		return false, layTypedVal{}, nil
	}
	recv := *base.Receiver
	var ownerSym scalaLaySym
	var ownerLabel string
	var prefixTypeArgs []ScalaTypeArg
	matched := false

	// Pattern 1: `X.member(...)` where `X` is an unbound top-level identifier (not a package alias).
	if ub, isUnbound := unpackUnboundScalaIdent(recv); isUnbound {
		if _, isAlias := bc.scope.pkgAliases[ub]; !isAlias && (!isForbiddenScalaTypeName(ub) || ub == "Stencil6") {
			if sym, err := bc.scope.lookup(ub); err == nil {
				ownerSym = sym
				ownerLabel = ub
				matched = true
			}
		}
	}

	// Pattern 2: `X[T].member(...)` (explicit type application on `X` before `.fwd`/`.bwd`/`.vjp`).
	if !matched && recv.Kind == ExprSend && recv.SendKind == SendValue && len(recv.Keywords) == 1 && recv.Keywords[0] == "\x00tapp" && recv.Receiver != nil {
		if ub, isUnbound := unpackUnboundScalaIdent(*recv.Receiver); isUnbound {
			if _, isAlias := bc.scope.pkgAliases[ub]; !isAlias && (!isForbiddenScalaTypeName(ub) || ub == "Stencil6") {
				if sym, err := bc.scope.lookup(ub); err == nil {
					ownerSym = sym
					ownerLabel = ub
					prefixTypeArgs = recv.CallTypeArgs
					matched = true
				}
			}
		}
	}

	// Pattern 3: `pkgAlias.X.member(...)` (or `pkgAlias.X[T].member(...)`).
	if !matched && recv.Kind == ExprSend && recv.SendKind == SendValue && recv.Selector != "" && recv.Receiver != nil {
		isPropOrTapp := (len(recv.Keywords) == 1 && recv.Keywords[0] == "\x00prop") ||
			(len(recv.Args) == 0 && len(recv.CallTypeArgs) > 0)
		if isPropOrTapp {
			if pkgUB, isUnbound := unpackUnboundScalaIdent(*recv.Receiver); isUnbound {
				if dep, isAlias := bc.scope.pkgAliases[pkgUB]; isAlias {
					xName := recv.Selector
					ownerLabel = pkgUB + "." + xName
					prefixTypeArgs = recv.CallTypeArgs
					if ci, ok := bc.chk.pkgClasses[dep][xName]; ok {
						ownerSym = scalaLaySym{kind: laySymClass, pkg: dep, cls: ci}
						matched = true
					} else if sig, ok := bc.chk.pkgLayDefs[dep][xName]; ok {
						ownerSym = scalaLaySym{kind: laySymLayDef, pkg: dep, layDef: sig}
						matched = true
					} else if md, ok := dep.lamDefs[xName]; ok {
						ownerSym = scalaLaySym{kind: laySymLamDef, pkg: dep, lamDef: md}
						matched = true
					}
				}
			}
		}
	}

	if !matched {
		return false, layTypedVal{}, nil
	}

	mName := base.Selector
	isZeroProp := len(base.Keywords) == 1 && base.Keywords[0] == "\x00prop"
	var clauses []pendingClause
	if !isZeroProp {
		clauses = append([]pendingClause{{
			args:       base.Args,
			argNames:   base.ArgNames,
			namedCount: base.NamedArgCount,
		}}, extra...)
	}
	mergedBase := base
	if len(prefixTypeArgs) > 0 {
		if len(mergedBase.CallTypeArgs) > 0 {
			return true, layTypedVal{}, bc.errAtExpr(base, "duplicate '[...]' type arguments on '%s.%s'", ownerLabel, mName)
		}
		mergedBase.CallTypeArgs = prefixTypeArgs
	}

	switch ownerSym.kind {
	case laySymClass:
		ci := ownerSym.cls
		if mName != "Cot" {
			return true, layTypedVal{}, bc.errAtExpr(base, "case class %s has no static member %q", ownerLabel, mName)
		}
		if err := bc.chk.ensureClassCotInfo(ci); err != nil {
			return true, layTypedVal{}, err
		}
		switch ci.cotMode {
		case cotZero:
			return true, layTypedVal{}, bc.errAtExpr(base, "case class %s has zero float leaves and has no '.Cot' constructor", ownerLabel)
		case cotSelf, cotAutoLam:
			return true, layTypedVal{}, bc.errAtExpr(base, "case class %s has pure-float fields; construct '%s(...)' directly instead of '%s.Cot(...)'", ownerLabel, ci.name, ownerLabel)
		case cotSynth:
			val, err := bc.checkClassCtorCall(fullExpr, mergedBase, ci.cotClass, clauses, env, expected, inClosure)
			return true, val, err
		}
		return true, layTypedVal{}, bc.errAtExpr(base, "case class %s has no '.Cot' constructor", ownerLabel)

	case laySymLamDef:
		if len(ownerSym.lamDef.ParamClauses) == 0 && !isScalaGradMemberIdent(mName) && len(prefixTypeArgs) == 0 {
			return false, layTypedVal{}, nil // 0-clause `.lam` value function result field/method access
		}
		if isScalaGradMemberIdent(mName) {
			return true, layTypedVal{}, bc.errAtExpr(base, "'%s.%s' requires '@grad' on a typed .lay 'def %s' (untyped .lam functions do not expose '@grad' companions)",
				ownerLabel, mName, ownerSym.lamDef.Selector)
		}
		return true, layTypedVal{}, bc.errAtExpr(base, "function %q has no member %q", ownerLabel, mName)

	case laySymLayDef:
		sig := ownerSym.layDef
		if len(sig.clauses) == 0 && !isScalaGradMemberIdent(mName) && len(prefixTypeArgs) == 0 {
			return false, layTypedVal{}, nil // 0-clause `.lay` function result field/method access
		}
		if !isScalaGradMemberIdent(mName) {
			return true, layTypedVal{}, bc.errAtExpr(base, "function %q has no companion member %q (expected '.fwd', '.bwd', '.vjp', or '.Grad')", ownerLabel, mName)
		}
		if !sig.decl.HasGrad {
			return true, layTypedVal{}, bc.errAtExpr(base, "'%s.%s' requires '@grad' on 'def %s'", ownerLabel, mName, sig.decl.Name)
		}
		gi := sig.gradInfo
		if mName == "Tape" {
			return true, layTypedVal{}, bc.errAtExpr(base, "'%s.Tape' is an opaque type and cannot be constructed directly (obtain a tape from '%s.fwd(...)')", ownerLabel, ownerLabel)
		}
		if mName == "Grad" {
			val, err := bc.checkClassCtorCall(fullExpr, mergedBase, gi.gradClass, clauses, env, expected, inClosure)
			return true, val, err
		}
		if sig.decl.IsKernel {
			return true, layTypedVal{}, bc.errAtExpr(base, "'kernel def %s' is an exported host entrypoint and '%s.%s' cannot be called from inside .lay (extract shared logic into an '@grad def')",
				sig.decl.Name, ownerLabel, mName)
		}
		if inClosure && (gi.tapeIsStage || gi.bodyHasStage || !sig.retType.IsValueType()) {
			return true, layTypedVal{}, bc.errAtExpr(base, "per-thread closure cannot invoke .lay stage '@grad' companion '%s.%s'", ownerLabel, mName)
		}

		var memberSig *scalaLayDefSig
		switch mName {
		case "fwd":
			memberSig = gi.fwdSig
		case "bwd":
			memberSig = gi.bwdSig
		case "vjp":
			memberSig = gi.vjpSig
		}
		needClauses := len(memberSig.clauses)
		if len(clauses) < needClauses {
			return true, layTypedVal{}, bc.errAtExpr(base, "'%s.%s' expects %d argument clause(s), got %d", ownerLabel, mName, needClauses, len(clauses))
		}
		var callExp *LayType
		if len(clauses) == needClauses {
			callExp = expected
		}
		callNode := mergedBase
		callVal, err := bc.checkAndRecordLayCall(&callNode, memberSig, false, layTypedVal{}, clauses[:needClauses], env, callExp, inClosure)
		if err != nil {
			return true, layTypedVal{}, err
		}
		if len(clauses) == needClauses {
			*fullExpr = callNode
			if rec, ok := bc.genericCalls[&callNode]; ok {
				delete(bc.genericCalls, &callNode)
				bc.genericCalls[fullExpr] = rec
			}
			return true, callVal, nil
		}
		resE, resV, err := bc.applyIndexingChainWithPtr(&callNode, callVal, clauses[needClauses:], env, expected, inClosure)
		if err != nil {
			return true, layTypedVal{}, err
		}
		*fullExpr = resE
		return true, resV, nil
	}

	return false, layTypedVal{}, nil
}
