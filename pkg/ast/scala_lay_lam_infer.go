package ast

import (
	"fmt"
	"sort"
	"strings"
)

// =============================================================================
// Pass 1: Bidirectional `.lay` Expression Typechecking, `.lam` Call-Site
// Specialization, Precision-Scoped Literal Range Guards, & Monomorphization
// =============================================================================

type layTypedVal struct {
	ty         LayType
	dimWitness *LayDimArg       // non-nil on `I32` values statically witnessing a dimension (`N`, `.size`, `.rows`, `.cols`, positive `IntLit`)
	constInt   *int             // non-nil on compile-time integer literals
	subULPLit     *subULPLitOrigin     // non-nil when backed by a positive float literal `0 < val < 1e-7`
	subULPTracker *subULPValUseTracker // non-nil when `val` RHS recorded sub-ULP candidate(s) or depended on one
}

type layVarEnv struct {
	vars    map[string]layTypedVal
	hasSelf bool
	self    layTypedVal
}

func (e *layVarEnv) clone() *layVarEnv {
	out := &layVarEnv{
		vars:     make(map[string]layTypedVal, len(e.vars)),
		hasSelf: e.hasSelf,
		self:    e.self,
	}
	for k, v := range e.vars {
		out.vars[k] = v
	}
	return out
}

type layGenericCallRecord struct {
	isInst    bool
	sig       *scalaLayDefSig
	ctorClass *scalaLayClassInfo
	typeSubst map[string]LayType
	dimSubst  map[string]LayDimArg
}

type closureLayCallSite struct {
	site   Expr
	callee *scalaLayDefSig
}

type lamCallSpecRecord struct {
	md       MethodDecl
	hasSelf  bool
	selfTy   LayType
	argTypes []LayType
	retTy    LayType
}

type layBodyChecker struct {
	chk              *scalaLayChecker
	checkedRecv      map[*Expr]layTypedVal // receivers already checked once, see checkSendExpr
	pkg              *scalaLayPkg
	scope            *scalaLayFileScope
	tEnv             layTypeParamEnv
	defaultFile      string
	sawStageOp       bool
	closureLayCalls  []closureLayCallSite
	metas            []*layFloatMeta
	litMetaByExpr     map[*Expr]*layFloatMeta
	selectPrecMetas   map[*Expr]*layFloatMeta
	curPrecGuards     []laySelectPrecGuard
	genericCalls      map[*Expr]*layGenericCallRecord
	sumElemTypes      map[*Expr]LayType
	lamConstSites     map[*Expr]LayType
	lamCallSites      map[*Expr]lamCallSpecRecord
	castResultTypes   map[*Expr]LayType
	lamCallStack      map[string]bool
	lamAbstractDepth  int
	calledMonoKeys    []string
	lamSpecLits       map[*Expr]*layFloatMeta
	lamSpecSelectPrec map[*Expr]*layFloatMeta
	lamSpecConsts     map[*Expr]LayType
	lamSpecCalls      map[*Expr]lamCallSpecRecord

	// Performance lint metadata (`PERF_F32_SUB_ULP_TOL`):
	sig             *scalaLayDefSig
	declLabel       string
	declKey         string
	declIsKernel    bool
	skipPerfHints   bool
	lamMethodOrder  []string
	activeLocalVals map[string]Expr
	safeSubULPCmps  map[*Expr]bool
	subULPCands     []subULPCandidate
	curValTracker   *subULPValUseTracker
}

func (c *scalaLayChecker) newBodyChecker(pkg *scalaLayPkg, sc *scalaLayFileScope, tps []ScalaTypeParam, file string) *layBodyChecker {
	if sc == nil {
		sc = c.pkgDefScopes[pkg]
	}
	return &layBodyChecker{
		chk:             c,
		pkg:             pkg,
		scope:           sc,
		tEnv:            makeTypeParamEnv(tps),
		defaultFile:     file,
		litMetaByExpr:   map[*Expr]*layFloatMeta{},
		selectPrecMetas: map[*Expr]*layFloatMeta{},
		genericCalls:    map[*Expr]*layGenericCallRecord{},
		sumElemTypes:    map[*Expr]LayType{},
		lamConstSites:   map[*Expr]LayType{},
		lamCallSites:    map[*Expr]lamCallSpecRecord{},
		castResultTypes: map[*Expr]LayType{},
		lamCallStack:    map[string]bool{},
	}
}

func (bc *layBodyChecker) freshFloatMeta(file string, line, col int) *layFloatMeta {
	bc.chk.nextMetaID++
	if file == "" {
		file = bc.defaultFile
	}
	var gCopy []laySelectPrecGuard
	if len(bc.curPrecGuards) > 0 {
		gCopy = append([]laySelectPrecGuard(nil), bc.curPrecGuards...)
	}
	m := &layFloatMeta{
		id:     bc.chk.nextMetaID,
		file:   file,
		line:   line,
		col:    col,
		guards: gCopy,
	}
	bc.metas = append(bc.metas, m)
	return m
}

func (bc *layBodyChecker) errAtExpr(e Expr, format string, args ...any) error {
	f := e.File
	if f == "" {
		f = bc.defaultFile
	}
	msg := fmt.Errorf(format, args...).Error()
	if e.Line > 0 {
		return fmt.Errorf("%s:%d:%d: %s", f, e.Line, e.Col, msg)
	}
	return fmt.Errorf("in %s: %s", f, msg)
}

func (c *scalaLayChecker) runPass1AndMonomorphize() error {
	// 1. Typecheck all `.lay` top-level `val` constants first (must contain 0 runtime stage operations).
	checkedConst := map[*scalaLayConstInfo]*layBodyChecker{}
	for _, lp := range c.allPkgs {
		for _, yf := range lp.layFiles {
			sc := c.fileScopes[yf.Label]
			for i := range yf.Consts {
				cd := &yf.Consts[i]
				ci := c.pkgConsts[lp][cd.Name]
				bc, err := c.checkLayConst(lp, sc, ci)
				if err != nil {
					return err
				}
				checkedConst[ci] = bc
			}
		}
	}

	// 2. Typecheck every `.lay` `case class` method, `extension` method, `def`, and `kernel def` body (Pass 1).
	checkedDefs := map[*scalaLayDefSig]*layBodyChecker{}
	checkOneSig := func(sig *scalaLayDefSig) error {
		sc := c.fileScopes[sig.decl.File]
		bc := c.newBodyChecker(sig.pkg, sc, sig.typeParams, sig.decl.File)
		bc.initSigPerfContext(sig, nil)
		env := &layVarEnv{vars: map[string]layTypedVal{}}
		// Bind bare `[M, N]` symbolic runtime dimensions as `I32` witnesses!
		for _, tp := range sig.typeParams {
			if tp.Bound == ScalaBoundDim {
				d := LayDimArg{Sym: tp.Name}
				env.vars[tp.Name] = layTypedVal{
					ty:         LayType{Kind: LayI32},
					dimWitness: &d,
				}
			}
		}
		if sig.isInstance {
			env.hasSelf = true
			env.self = layTypedVal{ty: sig.recvType}
		}
		for _, par := range sig.params {
			env.vars[par.Name] = layTypedVal{ty: par.Type}
		}
		got, err := bc.checkBody(&sig.decl.Body, env, &sig.retType, false)
		if err != nil {
			return err
		}
		if _, err := unifyLayTypes(got.ty, sig.retType); err != nil {
			return bc.errAtExpr(sig.decl.Body.Result, "in '%s': body returns '%s', which does not match declared return type '%s' (%v)",
				sig.decl.Name, got.ty.String(), sig.retType.String(), err)
		}
		if err := bc.verifyFloatMetasResolvedAndInRange(nil); err != nil {
			return err
		}
		if sig.gradInfo != nil && bodyUsesLayStageOps(sig.decl.Body) {
			sig.gradInfo.bodyHasStage = true
			sig.gradInfo.tapeIsStage = true
			sig.gradInfo.tapeType.TapeIsStage = true
		}
		checkedDefs[sig] = bc
		return nil
	}

	for _, lp := range c.allPkgs {
		for _, yf := range lp.layFiles {
			for i := range yf.Defs {
				sig := c.pkgLayDefs[lp][yf.Defs[i].Name]
				if err := checkOneSig(sig); err != nil {
					return err
				}
			}
		}
	}
	var instKeys []string
	for k := range c.layInstMethods {
		instKeys = append(instKeys, k)
	}
	sort.Strings(instKeys)
	seenSigPtr := map[*scalaLayDefSig]bool{}
	for _, k := range instKeys {
		sig := c.layInstMethods[k]
		if seenSigPtr[sig] {
			continue
		}
		seenSigPtr[sig] = true
		if err := checkOneSig(sig); err != nil {
			return err
		}
	}

	if err := c.verifyNoLayRecursionAndStageClosureCalls(checkedDefs); err != nil {
		return err
	}

	// 2b. Typecheck all hand-written same-file custom `grad f { ... }` blocks and their `Tape` wrappers:
	if err := c.checkCustomGradBlocksPass1(checkedDefs); err != nil {
		return err
	}

	// 3. Monomorphize concrete `.lay` `val` constants, non-generic `.lay` `def`s / `extension`s, and `kernel def`s
	// (plus all transitively referenced generic `[T: Float]` / `[T: Val]` `.lay` functions, extensions, and structs!).
	for ci, bc := range checkedConst {
		c.registerConcreteStructsInType(ci.valType)
		if err := bc.rewriteConcreteExpr(&ci.layDecl.Value, nil); err != nil {
			return err
		}
	}

	// Enqueue all non-type-parameterized `.lay` `def`s, `extension` methods, and `kernel def`s for concrete lowering:
	hasValueTypeParams := func(tps []ScalaTypeParam) bool {
		for _, tp := range tps {
			if tp.Bound != ScalaBoundDim {
				return true
			}
		}
		return false
	}

	for _, lp := range c.allPkgs {
		for _, yf := range lp.layFiles {
			for i := range yf.Defs {
				sig := c.pkgLayDefs[lp][yf.Defs[i].Name]
				if sig.decl.IsKernel {
					bc := checkedDefs[sig]
					if err := bc.rewriteConcreteBody(&sig.decl.Body, nil); err != nil {
						return err
					}
					c.registerConcreteStructsInType(sig.retType)
					for _, p := range sig.params {
						c.registerConcreteStructsInType(p.Type)
					}
					if sig.decl.HasGrad {
						if err := c.recordGradInstantiation(sig, nil, checkedDefs); err != nil {
							return err
						}
					}
				} else if !hasValueTypeParams(sig.typeParams) {
					if _, err := c.monomorphizeLayDef(sig, nil, checkedDefs); err != nil {
						return err
					}
					if sig.decl.HasGrad {
						if err := c.recordGradInstantiation(sig, nil, checkedDefs); err != nil {
							return err
						}
					}
				} else if sig.decl.HasGrad && sig.gradInfo != nil && sig.gradInfo.customBlock != nil {
					// §7.2 line 382: custom `grad f[T: Float]` overrides are checked at BOTH `F32` and `F64`!
					var floatTP string
					for _, tp := range sig.typeParams {
						if tp.Bound == ScalaBoundFloat {
							floatTP = tp.Name
						}
					}
					if floatTP != "" {
						for _, concTy := range []LayType{{Kind: LayF32}, {Kind: LayF64}} {
							if err := c.recordGradInstantiation(sig, map[string]LayType{floatTP: concTy}, checkedDefs); err != nil {
								return err
							}
						}
					}
				}
			}
		}
	}
	seenMonoSig := map[*scalaLayDefSig]bool{}
	for _, k := range instKeys {
		sig := c.layInstMethods[k]
		if seenMonoSig[sig] {
			continue
		}
		seenMonoSig[sig] = true
		if !hasValueTypeParams(sig.typeParams) {
			if _, err := c.monomorphizeLayDef(sig, nil, checkedDefs); err != nil {
				return err
			}
		}
	}

	monoJobsRun := 0
	drainMonoQueue := func() error {
		for len(c.monoQueue) > 0 {
			monoJobsRun++
			if monoJobsRun > 4096 {
				return fmt.Errorf("monomorphization instantiation limit (4096) exceeded")
			}
			job := c.monoQueue[0]
			c.monoQueue = c.monoQueue[1:]
			if err := job(); err != nil {
				return err
			}
		}
		return nil
	}
	if err := drainMonoQueue(); err != nil {
		return err
	}

	// Ensure any uncalled root-package `@grad def f[T: Float]` has at least one concrete instantiation
	// (defaulting to `F64`, falling back to `F32` if `F64` literal range prevents `F64`) so `lam grad foo.lay`
	// can always inspect standalone generic `@grad` functions!
	for _, yf := range c.rootPkg.layFiles {
		for i := range yf.Defs {
			sig := c.pkgLayDefs[c.rootPkg][yf.Defs[i].Name]
			if !sig.decl.HasGrad || !hasValueTypeParams(sig.typeParams) {
				continue
			}
			var floatTP string
			for _, tp := range sig.typeParams {
				if tp.Bound == ScalaBoundFloat {
					floatTP = tp.Name
				}
			}
			if floatTP == "" {
				continue
			}
			prefix := sig.pkg.modName + "." + sig.decl.Name + "#"
			if c.recordedGradSpecs[prefix+"F32"] || c.recordedGradSpecs[prefix+"F64"] {
				continue
			}
			if err := c.recordGradInstantiation(sig, map[string]LayType{floatTP: {Kind: LayF64}}, checkedDefs); err != nil {
				return err
			}
			if err := drainMonoQueue(); err != nil {
				// Retry at `F32` if `f[T: Float]` contained an `F32`-only sub-`1e-28` float literal:
				delete(c.recordedGradSpecs, prefix+"F64")
				if len(c.gradSpecs) > 0 && c.gradSpecs[len(c.gradSpecs)-1].OrigName == sig.decl.Name {
					c.gradSpecs = c.gradSpecs[:len(c.gradSpecs)-1]
				}
				c.monoQueue = nil
				if err2 := c.recordGradInstantiation(sig, map[string]LayType{floatTP: {Kind: LayF32}}, checkedDefs); err2 != nil {
					return err
				}
				if err2 := drainMonoQueue(); err2 != nil {
					return err
				}
			}
		}
	}

	return nil
}

func (c *scalaLayChecker) verifyNoLayRecursionAndStageClosureCalls(checkedDefs map[*scalaLayDefSig]*layBodyChecker) error {
	type callEdge struct {
		site   Expr
		callee *scalaLayDefSig
	}
	var allSigs []*scalaLayDefSig
	for _, lp := range c.allPkgs {
		for _, yf := range lp.layFiles {
			for i := range yf.Defs {
				sig := c.pkgLayDefs[lp][yf.Defs[i].Name]
				if _, ok := checkedDefs[sig]; ok {
					allSigs = append(allSigs, sig)
				}
			}
		}
	}
	var instKeys []string
	for k := range c.layInstMethods {
		instKeys = append(instKeys, k)
	}
	sort.Strings(instKeys)
	seenInst := map[*scalaLayDefSig]bool{}
	for _, k := range instKeys {
		sig := c.layInstMethods[k]
		if !seenInst[sig] {
			seenInst[sig] = true
			if _, ok := checkedDefs[sig]; ok {
				allSigs = append(allSigs, sig)
			}
		}
	}

	edgesOf := func(sig *scalaLayDefSig) []callEdge {
		bc := checkedDefs[sig]
		if bc == nil {
			return nil
		}
		var edges []callEdge
		for callPtr, rec := range bc.genericCalls {
			if rec != nil && rec.sig != nil {
				edges = append(edges, callEdge{site: *callPtr, callee: rec.sig})
				if rec.sig.isGradMember && rec.sig.gradTarget != nil {
					edges = append(edges, callEdge{site: *callPtr, callee: rec.sig.gradTarget})
				}
			}
		}
		var scanSumStruct func(t LayType, site Expr)
		scanSumStruct = func(t LayType, site Expr) {
			t = t.Deref()
			switch t.Kind {
			case LayTuple:
				for _, el := range t.Elems {
					scanSumStruct(el, site)
				}
			case LayStruct:
				if addSig, ok := c.layInstMethods[t.StructName+">>+"]; ok {
					edges = append(edges, callEdge{site: site, callee: addSig})
				}
			}
		}
		for sumPtr, st := range bc.sumElemTypes {
			scanSumStruct(st, *sumPtr)
		}
		sort.Slice(edges, func(i, j int) bool {
			if edges[i].site.File != edges[j].site.File {
				return edges[i].site.File < edges[j].site.File
			}
			if edges[i].site.Line != edges[j].site.Line {
				return edges[i].site.Line < edges[j].site.Line
			}
			if edges[i].site.Col != edges[j].site.Col {
				return edges[i].site.Col < edges[j].site.Col
			}
			return edges[i].callee.decl.Name < edges[j].callee.decl.Name
		})
		return edges
	}

	// 1. Reject direct, mutual, and polymorphic recursion across `.lay` definitions before monomorphization:
	color := map[*scalaLayDefSig]int{} // 0 = unvisited, 1 = visiting, 2 = visited
	hasStage := map[*scalaLayDefSig]bool{}
	var dfs func(sig *scalaLayDefSig) error
	dfs = func(sig *scalaLayDefSig) error {
		color[sig] = 1
		bc := checkedDefs[sig]
		stageHere := bc != nil && bc.sawStageOp
		if !sig.retType.IsValueType() || (sig.isInstance && !sig.recvType.IsValueType()) {
			stageHere = true
		}
		for _, p := range sig.params {
			if !p.Type.IsValueType() {
				stageHere = true
			}
		}
		for _, ed := range edgesOf(sig) {
			switch color[ed.callee] {
			case 1:
				return bc.errAtExpr(ed.site, "recursive .lay call cycle involving %q is not supported in Laminate; use bounded '(0 until K).foldLeft' or 'x.solves'", ed.callee.decl.Name)
			case 0:
				if err := dfs(ed.callee); err != nil {
					return err
				}
			}
			if hasStage[ed.callee] {
				stageHere = true
			}
		}
		hasStage[sig] = stageHere
		color[sig] = 2
		return nil
	}
	for _, sig := range allSigs {
		if color[sig] == 0 {
			if err := dfs(sig); err != nil {
				return err
			}
		}
	}

	// 2. Reject per-thread closures invoking any `.lay` function/method that directly or transitively runs stage ops,
	// and reject `@grad(remat)` on functions whose body directly or transitively launches `.lay` buffer stages:
	for _, sig := range allSigs {
		if hasStage[sig] {
			if sig.gradInfo != nil {
				sig.gradInfo.bodyHasStage = true
				sig.gradInfo.tapeIsStage = true
				sig.gradInfo.tapeType.TapeIsStage = true
			}
			if sig.decl != nil && sig.decl.GradRemat {
				return fmt.Errorf("%s:%d:%d: '@grad(remat)' on '%s' is only supported on per-thread value functions, not functions launching .lay buffer stages (use bare '@grad' or 'Solver.evolve')",
					sig.decl.File, sig.decl.Line, sig.decl.Col, sig.decl.Name)
			}
		}
		bc := checkedDefs[sig]
		if bc == nil {
			continue
		}
		for _, cs := range bc.closureLayCalls {
			if hasStage[cs.callee] {
				return bc.errAtExpr(cs.site, "per-thread closure cannot invoke .lay stage function %q (stratification violation)", cs.callee.decl.Name)
			}
		}
	}
	return nil
}

func (c *scalaLayChecker) checkLayConst(lp *scalaLayPkg, sc *scalaLayFileScope, ci *scalaLayConstInfo) (*layBodyChecker, error) {
	if ci.checked && !ci.isLam {
		return c.newBodyChecker(lp, sc, nil, ci.layDecl.File), nil
	}
	cd := ci.layDecl
	bc := c.newBodyChecker(lp, sc, nil, cd.File)
	var expTy *LayType
	if cd.TypeAnn != nil {
		rt, err := c.resolveTypeAst(sc, *cd.TypeAnn, layTypeParamEnv{})
		if err != nil {
			return nil, fmt.Errorf("%s:%d:%d: in val %s: %w", cd.File, cd.Line, cd.Col, cd.Name, err)
		}
		if !rt.IsValueType() {
			return nil, fmt.Errorf("%s:%d:%d: top-level 'val %s' must be a compile-time value type (0 GPU dispatches), got '%s'",
				cd.File, cd.Line, cd.Col, cd.Name, rt.String())
		}
		expTy = &rt
	}
	// Top-level `val` constants must be pure compile-time value expressions (`inClosure = true` forbids any `.lay` GPU stage!).
	got, err := bc.checkExpr(&cd.Value, &layVarEnv{vars: map[string]layTypedVal{}}, expTy, true)
	if err != nil {
		return nil, err
	}
	if !got.ty.IsValueType() {
		return nil, fmt.Errorf("%s:%d:%d: top-level 'val %s' cannot evaluate to runtime stage type '%s'",
			cd.File, cd.Line, cd.Col, cd.Name, got.ty.String())
	}
	if expTy != nil {
		u, err := unifyLayTypes(got.ty, *expTy)
		if err != nil {
			return nil, fmt.Errorf("%s:%d:%d: in val %s: %w", cd.File, cd.Line, cd.Col, cd.Name, err)
		}
		got.ty = u
	}
	if err := bc.verifyFloatMetasResolvedAndInRange(nil); err != nil {
		return nil, err
	}
	ci.valType = got.ty.Deref()
	ci.subULPLit = got.subULPLit
	ci.checked = true
	return bc, nil
}

func selectPrecGuardsStatus(guards []laySelectPrecGuard, typeSubst map[string]LayType) (dead bool, forcedArm int) {
	for _, g := range guards {
		if g.Meta == nil {
			continue
		}
		gr := g.Meta.find()
		if gr.resolved != nil {
			gt := substituteLayType(*gr.resolved, typeSubst, nil).Deref()
			if (gt.Kind == LayF32 && g.Arm == 64) || (gt.Kind == LayF64 && g.Arm == 32) {
				return true, 0
			}
		}
		forcedArm = g.Arm
	}
	return false, forcedArm
}

func (bc *layBodyChecker) verifyFloatMetasResolvedAndInRange(typeSubst map[string]LayType) error {
	for _, m := range bc.metas {
		deadM, armM := selectPrecGuardsStatus(m.guards, typeSubst)
		if deadM {
			continue
		}
		root := m.find()
		if root.resolved == nil {
			if m.hasVal {
				return fmt.Errorf("%s:%d:%d: ambiguous float literal %g (neither F32 nor F64 could be inferred from context); add a ': F32'/': F64' type annotation or '%gf'/'%gd' suffix",
					m.file, m.line, m.col, m.val, m.val, m.val)
			}
			return fmt.Errorf("%s:%d:%d: ambiguous float precision (neither F32 nor F64 could be inferred from context); add an explicit ': F32'/': F64' annotation or '.toF32'/'.toF64'",
				m.file, m.line, m.col)
		}
		resTy := substituteLayType(*root.resolved, typeSubst, nil).Deref()
		if m.hasVal {
			switch resTy.Kind {
			case LayF32, LayF64:
				isF64 := resTy.Kind == LayF64
				if err := CheckScalaFloatLiteralRange(m.val, isF64); err != nil {
					return fmt.Errorf("%s:%d:%d: %w", m.file, m.line, m.col, err)
				}
			case LayTypeVar:
				isF64 := armM == 64
				if err := CheckScalaFloatLiteralRange(m.val, isF64); err != nil {
					return fmt.Errorf("%s:%d:%d: %w", m.file, m.line, m.col, err)
				}
			}
		}
	}

	seenRoot := map[*layFloatMeta]bool{}
	for _, m := range bc.metas {
		root := m.find()
		if seenRoot[root] || root.resolved == nil {
			continue
		}
		seenRoot[root] = true
		resTy := substituteLayType(*root.resolved, typeSubst, nil).Deref()
		switch resTy.Kind {
		case LayF32, LayF64:
			for _, ls := range root.lamSpans {
				deadLS, _ := selectPrecGuardsStatus(ls.Guards, typeSubst)
				if deadLS {
					continue
				}
				isF64 := resTy.Kind == LayF64
				if err := CheckScalaFloatLiteralRange(ls.Val, isF64); err != nil {
					callLoc := fmt.Sprintf("%s:%d:%d", root.callFile, root.callLine, root.callCol)
					if root.callLine == 0 {
						callLoc = fmt.Sprintf("%s:%d:%d", m.file, m.line, m.col)
					}
					lamLoc := ls.File
					if ls.Line > 0 {
						lamLoc = fmt.Sprintf("%s:%d:%d", ls.File, ls.Line, ls.Col)
					}
					return fmt.Errorf("%s: specializing .lam literal at %s (defined at %s): %w",
						callLoc, resTy.String(), lamLoc, err)
				}
			}
		case LayTypeVar:
			for _, ls := range root.lamSpans {
				deadLS, armLS := selectPrecGuardsStatus(ls.Guards, typeSubst)
				if deadLS {
					continue
				}
				if err := CheckScalaFloatLiteralRange(ls.Val, armLS == 64); err != nil {
					lamLoc := fmt.Sprintf("%s:%d:%d", ls.File, ls.Line, ls.Col)
					return fmt.Errorf("%s:%d:%d: specializing .lam literal (defined at %s): %w",
						m.file, m.line, m.col, lamLoc, err)
				}
			}
		}
	}
	bc.promoteResolvedSubULPCandidates(typeSubst)
	return nil
}

func (bc *layBodyChecker) initSigPerfContext(sig *scalaLayDefSig, typeSubst map[string]LayType) {
	if sig == nil {
		return
	}
	bc.sig = sig
	if sig.isSynthesized || sig.isGradMember {
		bc.skipPerfHints = true
		return
	}
	if sig.decl.IsKernel {
		bc.declLabel = sig.decl.Name
		bc.declKey = sig.decl.Name
		bc.declIsKernel = true
		return
	}
	if sig.isInstance {
		bc.declLabel = sig.recvHead + "." + sig.decl.Name
	} else {
		bc.declLabel = sig.decl.Name
	}
	hasUnboundTP := false
	for _, tp := range sig.typeParams {
		if tp.Bound != ScalaBoundDim {
			if _, ok := typeSubst[tp.Name]; !ok {
				hasUnboundTP = true
				break
			}
		}
	}
	if hasUnboundTP {
		// Uninstantiated generic `.lay` helper in Pass 1: skip sub-ULP candidate promotion so unused/imported
		// generic helpers cannot bypass dead-definition pruning with an empty DeclKey; all live instantiations
		// are checked in `enqueueMonoJob` with a concrete `typeSubst` and populated `bc.declKey`.
		bc.skipPerfHints = true
		return
	}
	selName, _ := bc.chk.computeMonoSelectorForSig(sig, typeSubst)
	if sig.isInstance {
		recv := bc.chk.mapLayReceiverToCorpusReceiver(substituteLayType(sig.recvType, typeSubst, nil))
		bc.declKey = recv + ">>" + selName
	} else {
		bc.declKey = sig.pkg.modName + "." + selName
	}
}

func (bc *layBodyChecker) checkBody(b *Body, env *layVarEnv, expected *LayType, inClosure bool) (layTypedVal, error) {
	prevLocals, prevSafe := bc.activeLocalVals, bc.safeSubULPCmps
	bc.activeLocalVals = cloneLocalValExprs(prevLocals)
	bc.safeSubULPCmps = markSafeSubULPComparisons(b, prevLocals)
	defer func() {
		bc.activeLocalVals, bc.safeSubULPCmps = prevLocals, prevSafe
	}()

	scope := env.clone()
	for i := range b.Assigns {
		a := &b.Assigns[i]
		var annTy *LayType
		if a.LayTypeAnn != nil {
			rt, err := bc.chk.resolveTypeAst(bc.scope, *a.LayTypeAnn, bc.tEnv)
			if err != nil {
				return layTypedVal{}, bc.errAtExpr(a.Value, "in 'val' type annotation: %w", err)
			}
			if inClosure && !rt.IsValueType() {
				return layTypedVal{}, bc.errAtExpr(a.Value, "per-thread closure cannot bind stage type '%s'", rt.String())
			}
			annTy = &rt
		}
		prevTr := bc.curValTracker
		tr := &subULPValUseTracker{}
		bc.curValTracker = tr
		val, err := bc.checkExpr(&a.Value, scope, annTy, inClosure)
		bc.curValTracker = prevTr
		if err != nil {
			return layTypedVal{}, err
		}
		if annTy != nil {
			u, err := unifyLayTypes(val.ty, *annTy)
			if err != nil {
				return layTypedVal{}, bc.errAtExpr(a.Value, "'val' annotation expects '%s', got '%s' (%v)",
					annTy.String(), val.ty.String(), err)
			}
			val.ty = u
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
			if ut.Kind == LayStruct || ut.Kind == LayContainer {
				return layTypedVal{}, bc.errAtExpr(a.Value, "cannot destructure nominal case class %s with 'val (...) ='; use named field readers", ut.StructName)
			}
			if ut.Kind != LayTuple || len(ut.Elems) != len(a.TuplePat) {
				return layTypedVal{}, bc.errAtExpr(a.Value, "tuple pattern of %d elements cannot destructure '%s'",
					len(a.TuplePat), ut.String())
			}
			for j, vName := range a.TuplePat {
				scope.vars[vName] = layTypedVal{ty: ut.Elems[j], subULPTracker: boundTr}
				delete(bc.activeLocalVals, vName)
			}
		}
	}
	return bc.checkExpr(&b.Result, scope, expected, inClosure)
}

func (bc *layBodyChecker) checkExpr(e *Expr, env *layVarEnv, expected *LayType, inClosure bool) (layTypedVal, error) {
	if v, ok := bc.checkedRecv[e]; ok {
		// Checked already, and checking rewrites e in place: don't check it twice.
		delete(bc.checkedRecv, e)
		return v, nil
	}
	switch e.Kind {
	case ExprInt:
		iv := int(e.IntVal)
		var dw *LayDimArg
		if iv >= 1 {
			d := LayDimArg{IntVal: iv}
			dw = &d
		}
		return layTypedVal{ty: LayType{Kind: LayI32}, dimWitness: dw, constInt: &iv}, nil

	case ExprFloat:
		var litOrig *subULPLitOrigin
		if isSubULPF32LitValue(e.FloatVal) {
			f := e.File
			if f == "" {
				f = bc.defaultFile
			}
			litOrig = &subULPLitOrigin{Val: e.FloatVal, File: f, Line: e.Line, Col: e.Col}
		}
		switch e.FloatSuffix {
		case 'f':
			if err := CheckScalaFloatLiteralRange(e.FloatVal, false); err != nil {
				return layTypedVal{}, bc.errAtExpr(*e, "%w", err)
			}
			ty := LayType{Kind: LayF32}
			if expected != nil {
				if _, err := unifyLayTypes(ty, *expected); err != nil {
					return layTypedVal{}, bc.errAtExpr(*e, "float literal %gf has type F32, expected %s", e.FloatVal, expected.String())
				}
			}
			return layTypedVal{ty: ty, subULPLit: litOrig}, nil

		case 'd':
			if err := CheckScalaFloatLiteralRange(e.FloatVal, true); err != nil {
				return layTypedVal{}, bc.errAtExpr(*e, "%w", err)
			}
			ty := LayType{Kind: LayF64}
			if expected != nil {
				if _, err := unifyLayTypes(ty, *expected); err != nil {
					return layTypedVal{}, bc.errAtExpr(*e, "float literal %gd has type F64, expected %s", e.FloatVal, expected.String())
				}
			}
			return layTypedVal{ty: ty, subULPLit: litOrig}, nil

		default:
			m := bc.freshFloatMeta(e.File, e.Line, e.Col)
			m.val = e.FloatVal
			m.hasVal = true
			bc.litMetaByExpr[e] = m
			ty := LayType{Kind: LayFloatLit, Meta: m}
			if expected != nil && expected.IsFloatScalar() {
				u, err := unifyLayTypes(ty, *expected)
				if err != nil {
					return layTypedVal{}, bc.errAtExpr(*e, "%w", err)
				}
				return layTypedVal{ty: u, subULPLit: litOrig}, nil
			}
			return layTypedVal{ty: ty, subULPLit: litOrig}, nil
		}

	case ExprBool:
		return layTypedVal{ty: LayType{Kind: LayBool}}, nil

	case ExprSymbol:
		return layTypedVal{ty: LayType{Kind: LayHalo}}, nil

	case ExprSelf:
		if !env.hasSelf {
			return layTypedVal{}, bc.errAtExpr(*e, "'this' / receiver used outside instance or extension method")
		}
		if inClosure {
			st := env.self.ty.Deref()
			if st.Kind == LayView {
				return layTypedVal{}, bc.errAtExpr(*e, "cannot capture lazy 'View' receiver ('%s') inside a per-thread closure", st.String())
			}
			if st.Kind == LayContainer {
				return layTypedVal{}, bc.errAtExpr(*e, "cannot capture container receiver ('%s') inside a per-thread closure; project the specific 'Buf' field outside the closure", st.String())
			}
		}
		return env.self, nil

	case ExprIdent:
		if ub, isUnbound := unpackUnboundScalaIdent(*e); isUnbound {
			return bc.resolveUnboundIdentExpr(e, ub, expected, inClosure)
		}
		v, ok := env.vars[e.Sym]
		if !ok {
			return layTypedVal{}, bc.errAtExpr(*e, "unbound variable %q", e.Sym)
		}
		if v.subULPTracker != nil {
			if bc.curValTracker != nil {
				bc.curValTracker.hasCand = true
			}
			v.subULPTracker.recordUse(bc.curValTracker, bc.copyActivePrecGuards())
		}
		if inClosure {
			vt := v.ty.Deref()
			if vt.Kind == LayView || vt.HasView() {
				return layTypedVal{}, bc.errAtExpr(*e, "cannot capture lazy 'View' %q ('%s') inside a per-thread closure; materialize to 'Buf' with '.toBuf' first, or fuse via '.zip'", e.Sym, vt.String())
			}
			if vt.Kind == LayContainer {
				return layTypedVal{}, bc.errAtExpr(*e, "cannot capture buffer-bundle container %q ('%s') inside a per-thread closure; bind its 'Buf' field before the closure", e.Sym, vt.String())
			}
		}
		return v, nil

	case ExprTuple:
		els := make([]LayType, len(e.Tuple))
		var expElems []LayType
		if expected != nil {
			ed := expected.Deref()
			if ed.Kind == LayTuple && len(ed.Elems) == len(e.Tuple) {
				expElems = ed.Elems
			}
		}
		for i := range e.Tuple {
			var subExp *LayType
			if expElems != nil {
				subExp = &expElems[i]
			}
			tv, err := bc.checkExpr(&e.Tuple[i], env, subExp, inClosure)
			if err != nil {
				return layTypedVal{}, err
			}
			els[i] = tv.ty
		}
		return layTypedVal{ty: LayType{Kind: LayTuple, Elems: els}}, nil

	case ExprBlock:
		return layTypedVal{}, bc.errAtExpr(*e, "lambda closure '{ ... => ... }' can only appear as an argument to a combinator or solver (cannot be stored as a standalone value)")

	case ExprSend:
		return bc.checkSendExpr(e, env, expected, inClosure)
	}
	return layTypedVal{}, bc.errAtExpr(*e, "unsupported expression kind")
}

func (bc *layBodyChecker) resolveUnboundIdentExpr(e *Expr, ub string, expected *LayType, inClosure bool) (layTypedVal, error) {
	if _, isAlias := bc.scope.pkgAliases[ub]; isAlias {
		return layTypedVal{}, bc.errAtExpr(*e, "package alias %q cannot be used as a standalone value", ub)
	}
	if isForbiddenScalaTypeName(ub) {
		return layTypedVal{}, bc.errAtExpr(*e, "type/module name %q cannot be used as a standalone runtime value", ub)
	}
	sym, err := bc.scope.lookup(ub)
	if err != nil {
		if strings.Contains(err.Error(), "ambiguous") {
			return layTypedVal{}, bc.errAtExpr(*e, "%s", err.Error())
		}
		return layTypedVal{}, bc.errAtExpr(*e, "unbound identifier %q", ub)
	}
	switch sym.kind {
	case laySymConst:
		if sym.cnst.isLam {
			*e = Expr{Kind: ExprIdent, Sym: sym.cnst.lamDecl.Name, IsConst: true, File: e.File, Line: e.Line, Col: e.Col}
			ty, err := bc.inferLamConstAtSite(sym.pkg, *sym.cnst.lamDecl, expected, *e)
			if err != nil {
				return layTypedVal{}, err
			}
			bc.lamConstSites[e] = ty
			return layTypedVal{ty: ty}, nil
		}
		if !sym.cnst.checked {
			if _, err := bc.chk.checkLayConst(sym.pkg, bc.chk.fileScopes[sym.cnst.layDecl.File], sym.cnst); err != nil {
				return layTypedVal{}, err
			}
		}
		*e = Expr{Kind: ExprIdent, Sym: bc.layConstSymbolName(sym.cnst), IsConst: true, File: e.File, Line: e.Line, Col: e.Col}
		return layTypedVal{ty: sym.cnst.valType, subULPLit: sym.cnst.subULPLit}, nil

	case laySymLamDef:
		if len(sym.lamDef.ParamClauses) > 0 {
			return layTypedVal{}, bc.errAtExpr(*e, "function %q requires %d argument clause(s)", sym.lamDef.Selector, len(sym.lamDef.ParamClauses))
		}
		r := Expr{Kind: ExprIdent, Sym: sym.lamDef.Module}
		*e = Expr{
			Kind:         ExprSend,
			Receiver:     &r,
			Selector:     sym.lamDef.Selector,
			SendKind:     SendModuleMethod,
			TargetModule: sym.lamDef.Module,
			File:         e.File,
			Line:         e.Line,
			Col:          e.Col,
		}
		ty, err := bc.inferLamMethodAtSite(sym.pkg, sym.lamDef, false, LayType{}, nil, expected, *e)
		if err != nil {
			return layTypedVal{}, err
		}
		bc.lamCallSites[e] = lamCallSpecRecord{md: sym.lamDef, retTy: ty}
		return layTypedVal{ty: ty}, nil

	case laySymLayDef:
		if inClosure {
			if !sym.layDef.retType.IsValueType() {
				return layTypedVal{}, bc.errAtExpr(*e, "per-thread closure cannot invoke .lay stage function %q", sym.layDef.decl.Name)
			}
		}
		if len(sym.layDef.clauses) > 0 {
			return layTypedVal{}, bc.errAtExpr(*e, "function %q requires %d argument clause(s)", sym.layDef.decl.Name, len(sym.layDef.clauses))
		}
		return bc.checkAndRecordLayCall(e, sym.layDef, false, layTypedVal{}, nil, nil, expected, inClosure)

	case laySymClass, laySymTypeAlias:
		return layTypedVal{}, bc.errAtExpr(*e, "type %q cannot be used as a standalone value (construct with '%s(...)')", ub, ub)
	}
	return layTypedVal{}, bc.errAtExpr(*e, "unbound identifier %q", ub)
}

func (bc *layBodyChecker) layConstSymbolName(ci *scalaLayConstInfo) string {
	if ci.pkg.isRoot {
		return ci.layDecl.Name
	}
	return ci.pkg.modName + "_" + ci.layDecl.Name
}

func (bc *layBodyChecker) checkLambdaExpr(lam *Expr, paramTypes []LayType, env *layVarEnv, expected *LayType, inClosure bool) (LayType, error) {
	if lam.Kind != ExprBlock || lam.BlockBody == nil {
		return LayType{}, bc.errAtExpr(*lam, "expected lambda block '{ params => ... }'")
	}
	if len(lam.BlockPars) != len(paramTypes) {
		return LayType{}, bc.errAtExpr(*lam, "lambda expects %d parameter(s), got %d", len(paramTypes), len(lam.BlockPars))
	}
	childEnv := env.clone()
	for i, pn := range lam.BlockPars {
		pt := paramTypes[i]
		if i < len(lam.BlockParamAnns) && lam.BlockParamAnns[i] != nil {
			annTy, err := bc.chk.resolveTypeAst(bc.scope, *lam.BlockParamAnns[i], bc.tEnv)
			if err != nil {
				return LayType{}, bc.errAtExpr(*lam, "in lambda parameter %q annotation: %w", pn, err)
			}
			u, err := unifyLayTypes(pt, annTy)
			if err != nil {
				return LayType{}, bc.errAtExpr(*lam, "lambda parameter %q annotated '%s' does not match '%s'", pn, annTy.String(), pt.String())
			}
			pt = u
		}
		childEnv.vars[pn] = layTypedVal{ty: pt}
	}
	prevLocals := bc.activeLocalVals
	if len(prevLocals) > 0 && len(lam.BlockPars) > 0 {
		trimmed := cloneLocalValExprs(prevLocals)
		for _, pn := range lam.BlockPars {
			delete(trimmed, pn)
		}
		bc.activeLocalVals = trimmed
		defer func() { bc.activeLocalVals = prevLocals }()
	}
	res, err := bc.checkBody(lam.BlockBody, childEnv, expected, inClosure)
	if err != nil {
		return LayType{}, err
	}
	return res.ty, nil
}

func (bc *layBodyChecker) checkSendExpr(e *Expr, env *layVarEnv, expected *LayType, inClosure bool) (layTypedVal, error) {
	op := e.EffectiveOp()

	// Unwind postfix curried/indexing clauses ONLY for user calls (`op == OpNone || op == OpAt || op == OpApplyQuot`):
	if e.SendKind == SendValue && (op == OpNone || op == OpAt || op == OpApplyQuot) {
		base, extra := unwindPostfixClauses(*e)
		isZeroTApp := len(base.Keywords) == 1 && base.Keywords[0] == "\x00tapp"

		// Case A: Unqualified static call `ident(...)` or `ident[T](...)` or `Const(i)`
		if base.SendKind == SendValue && base.Op == OpNone && base.Selector == "" && base.Receiver != nil {
			if ub, isUnbound := unpackUnboundScalaIdent(*base.Receiver); isUnbound {
				var clauses []pendingClause
				if !isZeroTApp {
					clauses = append([]pendingClause{{
						args:       base.Args,
						argNames:   base.ArgNames,
						namedCount: base.NamedArgCount,
					}}, extra...)
				}
				return bc.checkStaticSymbolCall(e, base, ub, nil, clauses, env, expected, inClosure)
			}
		}

		// Case B: Package-alias qualified access/call `alias.member` or `alias.member[T](...)`
		if base.SendKind == SendValue && base.Op == OpNone && base.Selector != "" && base.Receiver != nil {
			if ub, isUnbound := unpackUnboundScalaIdent(*base.Receiver); isUnbound {
				if depPkg, isAlias := bc.scope.pkgAliases[ub]; isAlias {
					isZeroProp := len(base.Keywords) == 1 && base.Keywords[0] == "\x00prop"
					var clauses []pendingClause
					if !isZeroProp {
						clauses = append([]pendingClause{{
							args:       base.Args,
							argNames:   base.ArgNames,
							namedCount: base.NamedArgCount,
						}}, extra...)
					}
					return bc.checkStaticSymbolCall(e, base, base.Selector, depPkg, clauses, env, expected, inClosure)
				}
			}
		}

		// Case B2: `@grad` companion member (`fn.fwd`, `fn.bwd`, `fn.vjp`, `fn.Grad(...)`) or `Struct.Cot(...)`
		// (both unqualified and `pkgAlias.`-qualified, plus `fn[T].fwd(...)`!):
		if base.SendKind == SendValue && base.Op == OpNone && base.Selector != "" && base.Receiver != nil {
			if handled, val, err := bc.tryCheckQualifiedGradOrCotCall(e, base, extra, env, expected, inClosure); handled {
				return val, err
			}
		}

		// Case C: User instance/extension method or field read `recv.member(...)` (possibly curried + trailing indexing!)
		if base.SendKind == SendValue && base.Op == OpNone && base.Selector != "" && base.Receiver != nil {
			return bc.checkMemberMethodOrField(e, base, extra, env, expected, inClosure)
		}
	}

	// A case class field may share its name with a zero-argument built-in
	// (`p.size`, `r.cos`, `s.sum`). The field wins, as it does in `.lam` and in
	// every backend. Only check the receiver here when some case class declares a
	// field with that name, so ordinary built-in calls are checked once.
	if e.Receiver != nil && len(e.Args) == 0 {
		if name := scalaFieldLikePropertyName(op); name != "" && bc.chk.anyCaseClassHasField(name) {
			// Same expected type as checkPrimSend gives this receiver.
			var recvExpected *LayType
			if op == OpSin || op == OpCos || op == OpExp || op == OpSqrt || op == OpLn || op == OpRsqrt {
				recvExpected = expected
			}
			recvVal, err := bc.checkExpr(e.Receiver, env, recvExpected, inClosure)
			if err != nil {
				return layTypedVal{}, err
			}
			if rt := recvVal.ty.Deref(); rt.Kind == LayStruct || rt.Kind == LayContainer {
				for _, f := range rt.Fields {
					if f.Name == name {
						base := Expr{Kind: ExprSend, Receiver: e.Receiver, Selector: name, File: e.File, Line: e.Line, Col: e.Col}
						return bc.checkMemberMethodOrFieldWithRecv(e, base, recvVal, nil, env, expected, inClosure)
					}
				}
			}
			// Not a field: hand the checked receiver to the built-in.
			if bc.checkedRecv == nil {
				bc.checkedRecv = map[*Expr]layTypedVal{}
			}
			bc.checkedRecv[e.Receiver] = recvVal
		}
	}

	// Built-in primitive opcodes (`op != OpNone`):
	return bc.checkPrimSend(e, op, env, expected, inClosure)
}

// scalaFieldLikePropertyName returns the source name of a zero-argument
// built-in property that a case class field may also use, or "".
// `toF32`, `toF64`, `copy` and `solves` are reserved and can't be field names.
func scalaFieldLikePropertyName(op PrimOp) string {
	switch op {
	case OpToBufs:
		return "toBufs"
	case OpSin, OpCos, OpExp, OpSqrt, OpLn, OpRsqrt, OpFloorI32, OpToI32, OpSize, OpRows, OpCols, OpView, OpToBuf, OpUnzipToBuf, OpSum:
		return op.Format(DialectScala)
	}
	return ""
}

// anyCaseClassHasField reports whether any case class known to the checker
// declares a field called name.
func (c *scalaLayChecker) anyCaseClassHasField(name string) bool {
	for _, ci := range c.classesByName {
		for _, f := range ci.fields {
			if f.Name == name {
				return true
			}
		}
		for _, sl := range ci.lamDecl.Slots {
			if sl.Name == name {
				return true
			}
		}
	}
	return false
}

func (bc *layBodyChecker) applyIndexingChain(
	baseExpr Expr,
	baseVal layTypedVal,
	rem []pendingClause,
	env *layVarEnv,
	expected *LayType,
	inClosure bool,
) (Expr, layTypedVal, error) {
	curE := baseExpr
	curV := baseVal
	for ci, cl := range rem {
		for _, n := range cl.argNames {
			if n != "" {
				return Expr{}, layTypedVal{}, bc.errAtExpr(baseExpr, "indexing does not accept named argument %q", n)
			}
		}
		var subExp *LayType
		if ci == len(rem)-1 {
			subExp = expected
		}
		prevPtr := new(Expr)
		*prevPtr = curE
		idxSend := Expr{
			Kind:     ExprSend,
			Op:       OpAt,
			Receiver: prevPtr,
			Args:     cl.args,
			File:     baseExpr.File,
			Line:     baseExpr.Line,
			Col:      baseExpr.Col,
		}
		nextV, err := bc.checkIndexOp(&idxSend, curV, env, subExp, inClosure)
		if err != nil {
			return Expr{}, layTypedVal{}, err
		}
		curE = idxSend
		curV = nextV
	}
	return curE, curV, nil
}

func (bc *layBodyChecker) checkIndexOp(
	send *Expr,
	recvVal layTypedVal,
	env *layVarEnv,
	expected *LayType,
	inClosure bool,
) (layTypedVal, error) {
	rt := recvVal.ty.Deref()
	switch rt.Kind {
	case LayView:
		return layTypedVal{}, bc.errAtExpr(*send, "cannot random-index lazy 'View' ('%s') with '(i)'; materialize to 'Buf' with '.toBuf' first, or fuse elementwise with '.map'", rt.String())

	case LayArr, LayBuf:
		if len(send.Args) != 1 {
			return layTypedVal{}, bc.errAtExpr(*send, "'%s' indexing expects 1 I32 index argument, got %d", rt.String(), len(send.Args))
		}
		idxTy := LayType{Kind: LayI32}
		iv, err := bc.checkExpr(&send.Args[0], env, &idxTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(iv.ty, idxTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(send.Args[0], "index must have type I32, got '%s'", iv.ty.String())
		}
		el := rt.Elem.Deref()
		if expected != nil {
			if u, err := unifyLayTypes(el, *expected); err == nil {
				el = u
			}
		}
		return layTypedVal{ty: el}, nil

	case LayBuf2D:
		if len(send.Args) != 2 {
			return layTypedVal{}, bc.errAtExpr(*send, "'Buf2D' ('%s') requires 2 indices 'mat(row, col)', got %d", rt.String(), len(send.Args))
		}
		idxTy := LayType{Kind: LayI32}
		for i := 0; i < 2; i++ {
			iv, err := bc.checkExpr(&send.Args[i], env, &idxTy, inClosure)
			if err != nil {
				return layTypedVal{}, err
			}
			if _, err := unifyLayTypes(iv.ty, idxTy); err != nil {
				return layTypedVal{}, bc.errAtExpr(send.Args[i], "Buf2D index #%d must have type I32, got '%s'", i+1, iv.ty.String())
			}
		}
		el := rt.Elem.Deref()
		if expected != nil {
			if u, err := unifyLayTypes(el, *expected); err == nil {
				el = u
			}
		}
		return layTypedVal{ty: el}, nil

	default:
		return layTypedVal{}, bc.errAtExpr(*send, "type '%s' cannot be called or indexed with '(...)'", rt.String())
	}
}

func (bc *layBodyChecker) checkStaticSymbolCall(
	fullExpr *Expr,
	base Expr,
	name string,
	qualPkg *scalaLayPkg,
	clauses []pendingClause,
	env *layVarEnv,
	expected *LayType,
	inClosure bool,
) (layTypedVal, error) {
	var sym scalaLaySym
	if qualPkg != nil {
		found := false
		if ci, ok := bc.chk.pkgClasses[qualPkg][name]; ok {
			sym = scalaLaySym{kind: laySymClass, pkg: qualPkg, cls: ci}
			found = true
		} else if sig, ok := bc.chk.pkgLayDefs[qualPkg][name]; ok {
			sym = scalaLaySym{kind: laySymLayDef, pkg: qualPkg, layDef: sig}
			found = true
		} else if md, ok := qualPkg.lamDefs[name]; ok {
			sym = scalaLaySym{kind: laySymLamDef, pkg: qualPkg, lamDef: md}
			found = true
		} else if cn, ok := bc.chk.pkgConsts[qualPkg][name]; ok {
			sym = scalaLaySym{kind: laySymConst, pkg: qualPkg, cnst: cn}
			found = true
		}
		if !found {
			return layTypedVal{}, bc.errAtExpr(base, "package %q has no member %q", qualPkg.pkgName, name)
		}
	} else {
		if isForbiddenScalaTypeName(name) && name != "Stencil6" {
			return layTypedVal{}, bc.errAtExpr(base, "built-in type/module %q cannot be called as a constructor", name)
		}
		var err error
		sym, err = bc.scope.lookup(name)
		if err != nil {
			if strings.Contains(err.Error(), "ambiguous") {
				return layTypedVal{}, bc.errAtExpr(base, "%s", err.Error())
			}
			return layTypedVal{}, bc.errAtExpr(base, "unknown function or case class %q", name)
		}
	}

	switch sym.kind {
	case laySymTypeAlias:
		return layTypedVal{}, bc.errAtExpr(base, "type alias %q cannot be called as a constructor; construct its underlying case class or tuple directly", sym.alias.Name)

	case laySymConst:
		if len(base.CallTypeArgs) > 0 {
			return layTypedVal{}, bc.errAtExpr(base, "val constant %q does not take '[...]' type arguments", name)
		}
		constPtr := new(Expr)
		var constTy LayType
		if sym.cnst.isLam {
			*constPtr = Expr{Kind: ExprIdent, Sym: sym.cnst.lamDecl.Name, IsConst: true, File: base.File, Line: base.Line, Col: base.Col}
			var err error
			var expForConst *LayType
			if len(clauses) == 0 {
				expForConst = expected
			}
			constTy, err = bc.inferLamConstAtSite(sym.pkg, *sym.cnst.lamDecl, expForConst, base)
			if err != nil {
				return layTypedVal{}, err
			}
			bc.lamConstSites[constPtr] = constTy
		} else {
			if !sym.cnst.checked {
				if _, err := bc.chk.checkLayConst(sym.pkg, bc.chk.fileScopes[sym.cnst.layDecl.File], sym.cnst); err != nil {
					return layTypedVal{}, err
				}
			}
			*constPtr = Expr{Kind: ExprIdent, Sym: bc.layConstSymbolName(sym.cnst), IsConst: true, File: base.File, Line: base.Line, Col: base.Col}
			constTy = sym.cnst.valType
		}
		if len(clauses) == 0 {
			*fullExpr = *constPtr
			if ct, ok := bc.lamConstSites[constPtr]; ok {
				delete(bc.lamConstSites, constPtr)
				bc.lamConstSites[fullExpr] = ct
			}
			return layTypedVal{ty: constTy}, nil
		}
		resE, resV, err := bc.applyIndexingChainWithPtr(constPtr, layTypedVal{ty: constTy}, clauses, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		*fullExpr = resE
		return resV, nil

	case laySymClass:
		return bc.checkClassCtorCall(fullExpr, base, sym.cls, clauses, env, expected, inClosure)

	case laySymLamDef:
		if len(base.CallTypeArgs) > 0 {
			return layTypedVal{}, bc.errAtExpr(base, "untyped .lam function %q does not take explicit '[...]' type arguments", sym.lamDef.Selector)
		}
		md := sym.lamDef
		needClauses := len(md.ParamClauses)
		if len(clauses) < needClauses {
			return layTypedVal{}, bc.errAtExpr(base, "function %q expects %d argument clause(s), got %d", md.Selector, needClauses, len(clauses))
		}
		totalArgs := 0
		for ci := 0; ci < needClauses; ci++ {
			totalArgs += len(md.ParamClauses[ci])
		}
		allArgs := make([]Expr, 0, totalArgs)
		totalNamed := 0
		for ci := 0; ci < needClauses; ci++ {
			cl := clauses[ci]
			reordered, err := ReorderNamedArgs(md.ParamClauses[ci], cl.args, cl.argNames, md.Selector)
			if err != nil {
				return layTypedVal{}, bc.errAtExpr(base, "%s", err.Error())
			}
			allArgs = append(allArgs, reordered...)
			totalNamed += cl.namedCount
		}
		argTypes := make([]LayType, len(allArgs))
		argVals := make([]lamInferVal, len(allArgs))
		for i := range allArgs {
			av, err := bc.checkExpr(&allArgs[i], env, nil, inClosure)
			if err != nil {
				return layTypedVal{}, err
			}
			if !av.ty.IsValueType() {
				return layTypedVal{}, bc.errAtExpr(allArgs[i], "argument #%d to .lam function %q must be a per-thread value type, got '%s'",
					i+1, md.Selector, av.ty.String())
			}
			argTypes[i] = av.ty
			argVals[i] = lamInferVal{ty: av.ty, constInt: av.constInt, subULPLit: av.subULPLit}
		}
		var callExp *LayType
		if len(clauses) == needClauses {
			callExp = expected
		}
		r := Expr{Kind: ExprIdent, Sym: md.Module}
		callPtr := new(Expr)
		*callPtr = Expr{
			Kind:          ExprSend,
			Receiver:      &r,
			Selector:      md.Selector,
			Args:          allArgs,
			NamedArgCount: totalNamed,
			SendKind:      SendModuleMethod,
			TargetModule:  md.Module,
			File:          base.File,
			Line:          base.Line,
			Col:           base.Col,
		}
		retTy, err := bc.inferLamMethodValsAtSite(sym.pkg, md, false, LayType{}, argVals, callExp, *callPtr)
		if err != nil {
			return layTypedVal{}, err
		}
		rec := lamCallSpecRecord{md: md, argTypes: argTypes, retTy: retTy}
		if len(clauses) == needClauses {
			*fullExpr = *callPtr
			bc.lamCallSites[fullExpr] = rec
			return layTypedVal{ty: retTy}, nil
		}
		bc.lamCallSites[callPtr] = rec
		resE, resV, err := bc.applyIndexingChainWithPtr(callPtr, layTypedVal{ty: retTy}, clauses[needClauses:], env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		*fullExpr = resE
		return resV, nil

	case laySymLayDef:
		sig := sym.layDef
		if sig.decl.IsKernel {
			return layTypedVal{}, bc.errAtExpr(base, "'kernel def %s' is an exported host entrypoint and cannot be called from inside .lay (extract shared logic into a helper 'def')", sig.decl.Name)
		}
		if inClosure && !sig.retType.IsValueType() {
			return layTypedVal{}, bc.errAtExpr(base, "per-thread closure cannot invoke .lay stage function %q (stratification violation)", sig.decl.Name)
		}
		needClauses := len(sig.clauses)
		if len(clauses) < needClauses {
			return layTypedVal{}, bc.errAtExpr(base, "function %q expects %d argument clause(s), got %d", sig.decl.Name, needClauses, len(clauses))
		}
		var callExp *LayType
		if len(clauses) == needClauses {
			callExp = expected
		}
		callNode := base
		callVal, err := bc.checkAndRecordLayCall(&callNode, sig, false, layTypedVal{}, clauses[:needClauses], env, callExp, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if len(clauses) == needClauses {
			*fullExpr = callNode
			if rec, ok := bc.genericCalls[&callNode]; ok {
				delete(bc.genericCalls, &callNode)
				bc.genericCalls[fullExpr] = rec
			}
			return callVal, nil
		}
		// Keep pointer identity of `callNode` inside `resE`'s receiver chain!
		resE, resV, err := bc.applyIndexingChainWithPtr(&callNode, callVal, clauses[needClauses:], env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		*fullExpr = resE
		return resV, nil
	}
	return layTypedVal{}, bc.errAtExpr(base, "unsupported call target %q", name)
}

func (bc *layBodyChecker) applyIndexingChainWithPtr(
	basePtr *Expr,
	baseVal layTypedVal,
	rem []pendingClause,
	env *layVarEnv,
	expected *LayType,
	inClosure bool,
) (Expr, layTypedVal, error) {
	if len(rem) == 0 {
		return *basePtr, baseVal, nil
	}
	cl0 := rem[0]
	for _, n := range cl0.argNames {
		if n != "" {
			return Expr{}, layTypedVal{}, bc.errAtExpr(*basePtr, "indexing does not accept named argument %q", n)
		}
	}
	var exp0 *LayType
	if len(rem) == 1 {
		exp0 = expected
	}
	first := Expr{
		Kind:     ExprSend,
		Op:       OpAt,
		Receiver: basePtr,
		Selector: "apply",
		Args:     cl0.args,
		File:     basePtr.File,
		Line:     basePtr.Line,
		Col:      basePtr.Col,
	}
	v0, err := bc.checkIndexOp(&first, baseVal, env, exp0, inClosure)
	if err != nil {
		return Expr{}, layTypedVal{}, err
	}
	return bc.applyIndexingChain(first, v0, rem[1:], env, expected, inClosure)
}

func (bc *layBodyChecker) checkClassCtorCall(
	fullExpr *Expr,
	base Expr,
	ci *scalaLayClassInfo,
	clauses []pendingClause,
	env *layVarEnv,
	expected *LayType,
	inClosure bool,
) (layTypedVal, error) {
	if len(clauses) == 0 {
		return layTypedVal{}, bc.errAtExpr(base, "case class %s cannot be used as a standalone value (construct with '%s(...)')", ci.name, ci.name)
	}
	if ci.name == "Stencil6" {
		bc.chk.usedStencil6 = true
	}
	if err := bc.chk.ensureClassResolved(ci); err != nil {
		return layTypedVal{}, err
	}
	if inClosure && ci.isContainer {
		return layTypedVal{}, bc.errAtExpr(base, "per-thread closure cannot construct buffer-bundle container %s", ci.name)
	}

	var fieldNames []string
	var fieldPatterns []LayType
	if ci.isAutoLam {
		tVar := LayType{Kind: LayTypeVar, VarName: "T", VarBound: ScalaBoundVal}
		for _, sl := range ci.lamDecl.Slots {
			fieldNames = append(fieldNames, sl.Name)
			fieldPatterns = append(fieldPatterns, tVar)
		}
	} else {
		for _, f := range ci.fields {
			fieldNames = append(fieldNames, f.Name)
			fieldPatterns = append(fieldPatterns, f.Type)
		}
	}

	cl0 := clauses[0]
	reordered, err := ReorderNamedArgs(fieldNames, cl0.args, cl0.argNames, ci.name)
	if err != nil {
		return layTypedVal{}, bc.errAtExpr(base, "%s", err.Error())
	}

	typeSubst := map[string]LayType{}
	dimSubst := map[string]LayDimArg{}
	if len(base.CallTypeArgs) > 0 {
		if len(base.CallTypeArgs) != len(ci.typeParams) {
			return layTypedVal{}, bc.errAtExpr(base, "case class %s expects %d type/dimension argument(s), got %d",
				ci.name, len(ci.typeParams), len(base.CallTypeArgs))
		}
		typeSubst, dimSubst, err = bc.chk.bindTypeParamArgs(bc.scope, ci.typeParams, base.CallTypeArgs, bc.tEnv, ci.name)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(base, "%w", err)
		}
	}

	for i := range reordered {
		var argExp *LayType
		if patternFullyBound(fieldPatterns[i], typeSubst, dimSubst) {
			st := substituteLayType(fieldPatterns[i], typeSubst, dimSubst)
			argExp = &st
		}
		av, err := bc.checkExpr(&reordered[i], env, argExp, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if err := matchPatternAgainstActual(fieldPatterns[i], av.ty, ci.typeParams, typeSubst, dimSubst); err != nil {
			return layTypedVal{}, bc.errAtExpr(reordered[i], "in %s(%s = ...): %w", ci.name, fieldNames[i], err)
		}
	}

	if expected != nil && len(clauses) == 1 {
		ed := expected.Deref()
		if (ed.Kind == LayStruct || ed.Kind == LayContainer) && ed.StructName == ci.name {
			_ = matchPatternAgainstActual(bc.makePatternClassType(ci), ed, ci.typeParams, typeSubst, dimSubst)
		}
	}

	for _, tp := range ci.typeParams {
		if tp.Bound == ScalaBoundDim {
			if _, ok := dimSubst[tp.Name]; !ok {
				return layTypedVal{}, bc.errAtExpr(base, "could not infer symbolic dimension %q for %s(...)", tp.Name, ci.name)
			}
		} else {
			if _, ok := typeSubst[tp.Name]; !ok {
				return layTypedVal{}, bc.errAtExpr(base, "could not infer type parameter %q for %s(...)", tp.Name, ci.name)
			}
		}
	}

	instTy := substituteLayType(bc.makePatternClassType(ci), typeSubst, dimSubst)
	if expected != nil && len(clauses) == 1 {
		if u, err := unifyLayTypes(instTy, *expected); err == nil {
			instTy = u
		}
	}

	var ctorSel strings.Builder
	ctorArgs := reordered
	if ci.isSynthesized && len(fieldNames) == 0 {
		ctorSel.WriteString("empty:")
		ctorArgs = []Expr{{Kind: ExprZeroCot}}
	} else {
		for _, fn := range fieldNames {
			ctorSel.WriteString(fn)
			ctorSel.WriteByte(':')
		}
	}
	r := Expr{Kind: ExprIdent, Sym: ci.name}
	ctorNode := Expr{
		Kind:          ExprSend,
		Receiver:      &r,
		Selector:      ctorSel.String(),
		Args:          ctorArgs,
		NamedArgCount: cl0.namedCount,
		SendKind:      SendShapeCtor,
		TargetShape:   ci.name,
		File:          base.File,
		Line:          base.Line,
		Col:           base.Col,
	}

	needMonoStruct := (!ci.isAutoLam && !ci.refinesLam && !ci.isContainer && len(ci.typeParams) > 0) || ci.isSynthesized || (ci.isContainer && hasAnyValueTypeParam(ci.typeParams))
	if len(clauses) == 1 {
		*fullExpr = ctorNode
		if needMonoStruct {
			bc.genericCalls[fullExpr] = &layGenericCallRecord{
				ctorClass: ci,
				typeSubst: typeSubst,
				dimSubst:  dimSubst,
			}
		}
		return layTypedVal{ty: instTy}, nil
	}
	if needMonoStruct {
		bc.genericCalls[&ctorNode] = &layGenericCallRecord{
			ctorClass: ci,
			typeSubst: typeSubst,
			dimSubst:  dimSubst,
		}
	}
	resE, resV, err := bc.applyIndexingChainWithPtr(&ctorNode, layTypedVal{ty: instTy}, clauses[1:], env, expected, inClosure)
	if err != nil {
		return layTypedVal{}, err
	}
	*fullExpr = resE
	return resV, nil
}

func (bc *layBodyChecker) makePatternClassType(ci *scalaLayClassInfo) LayType {
	if ci.isAutoLam {
		tv := LayType{Kind: LayTypeVar, VarName: "T", VarBound: ScalaBoundVal}
		flds := make([]LayStructField, len(ci.lamDecl.Slots))
		for i, sl := range ci.lamDecl.Slots {
			flds[i] = LayStructField{Name: sl.Name, Type: tv}
		}
		return LayType{
			Kind:       LayStruct,
			StructName: ci.name,
			StructPkg:  ci.pkg.pkgName,
			IsAutoLam:  true,
			TypeArgs:   []LayType{tv},
			Fields:     flds,
		}
	}
	return bc.chk.makeIdentityClassType(ci)
}

func (bc *layBodyChecker) checkAndRecordLayCall(
	callExpr *Expr,
	sig *scalaLayDefSig,
	isInst bool,
	recvVal layTypedVal,
	clauses []pendingClause,
	env *layVarEnv,
	expected *LayType,
	inClosure bool,
) (layTypedVal, error) {
	if inClosure {
		if !sig.retType.IsValueType() || (isInst && !recvVal.ty.IsValueType()) {
			return layTypedVal{}, bc.errAtExpr(*callExpr, "per-thread closure cannot invoke .lay stage function %q (stratification violation)", sig.decl.Name)
		}
	}
	typeSubst := map[string]LayType{}
	dimSubst := map[string]LayDimArg{}

	if len(callExpr.CallTypeArgs) > 0 {
		if isInst && len(callExpr.CallTypeArgs) != len(sig.decl.TypeParams) && len(callExpr.CallTypeArgs) != len(sig.typeParams) {
			return layTypedVal{}, bc.errAtExpr(*callExpr, "method %q expects %d type/dimension argument(s), got %d",
				sig.decl.Name, len(sig.decl.TypeParams), len(callExpr.CallTypeArgs))
		}
		if !isInst && len(callExpr.CallTypeArgs) != len(sig.typeParams) {
			return layTypedVal{}, bc.errAtExpr(*callExpr, "function %q expects %d type/dimension argument(s), got %d",
				sig.decl.Name, len(sig.typeParams), len(callExpr.CallTypeArgs))
		}
		formals := sig.typeParams
		if isInst && len(callExpr.CallTypeArgs) == len(sig.decl.TypeParams) {
			formals = sig.decl.TypeParams
		}
		var err error
		typeSubst, dimSubst, err = bc.chk.bindTypeParamArgs(bc.scope, formals, callExpr.CallTypeArgs, bc.tEnv, sig.decl.Name)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(*callExpr, "%w", err)
		}
	}

	if isInst {
		if err := matchPatternAgainstActual(sig.recvType, recvVal.ty, sig.typeParams, typeSubst, dimSubst); err != nil {
			return layTypedVal{}, bc.errAtExpr(*callExpr, "receiver '%s' does not match '%s.%s' receiver '%s' (%v)",
				recvVal.ty.String(), sig.recvHead, sig.decl.Name, sig.recvType.String(), err)
		}
	}

	allArgs := make([]Expr, 0, len(sig.params))
	totalNamed := 0
	for ci, clauseNames := range sig.clauses {
		cl := clauses[ci]
		reordered, err := ReorderNamedArgs(clauseNames, cl.args, cl.argNames, sig.decl.Name)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(*callExpr, "%s", err.Error())
		}
		allArgs = append(allArgs, reordered...)
		totalNamed += cl.namedCount
	}
	for paramIdx := range allArgs {
		formalPar := sig.params[paramIdx]
		var argExp *LayType
		if patternFullyBound(formalPar.Type, typeSubst, dimSubst) {
			st := substituteLayType(formalPar.Type, typeSubst, dimSubst)
			argExp = &st
		}
		av, err := bc.checkExpr(&allArgs[paramIdx], env, argExp, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if inClosure && !av.ty.IsValueType() {
			return layTypedVal{}, bc.errAtExpr(allArgs[paramIdx], "per-thread closure cannot pass non-value '%s' to .lay function %q (stratification violation)",
				av.ty.String(), sig.decl.Name)
		}
		if err := matchPatternAgainstActual(formalPar.Type, av.ty, sig.typeParams, typeSubst, dimSubst); err != nil {
			return layTypedVal{}, bc.errAtExpr(allArgs[paramIdx], "in call to %q parameter %q: %w", sig.decl.Name, formalPar.Name, err)
		}
	}

	if expected != nil {
		hasUnbound := false
		for _, tp := range sig.typeParams {
			if tp.Bound == ScalaBoundDim {
				if _, ok := dimSubst[tp.Name]; !ok {
					hasUnbound = true
					break
				}
			} else {
				if _, ok := typeSubst[tp.Name]; !ok {
					hasUnbound = true
					break
				}
			}
		}
		if hasUnbound {
			_ = matchPatternAgainstActual(sig.retType, *expected, sig.typeParams, typeSubst, dimSubst)
		}
	}

	for _, tp := range sig.typeParams {
		if tp.Bound == ScalaBoundDim {
			if _, ok := dimSubst[tp.Name]; !ok {
				return layTypedVal{}, bc.errAtExpr(*callExpr, "could not infer symbolic dimension %q in call to %q (pass explicit '[...]' arguments)", tp.Name, sig.decl.Name)
			}
		} else {
			if _, ok := typeSubst[tp.Name]; !ok {
				return layTypedVal{}, bc.errAtExpr(*callExpr, "could not infer type parameter %q in call to %q (pass explicit '[...]' arguments)", tp.Name, sig.decl.Name)
			}
		}
	}

	retTy := substituteLayType(sig.retType, typeSubst, dimSubst)
	if expected != nil {
		if u, err := unifyLayTypes(retTy, *expected); err == nil {
			retTy = u
		}
	}
	if inClosure {
		bc.closureLayCalls = append(bc.closureLayCalls, closureLayCallSite{site: *callExpr, callee: sig})
	}

	if isInst {
		*callExpr = Expr{
			Kind:          ExprSend,
			Receiver:      callExpr.Receiver,
			Selector:      sig.decl.Name,
			IsBinary:      IsScalaOverloadableOperator(sig.decl.Name) && sig.decl.Name != "unary_-",
			Args:          allArgs,
			NamedArgCount: totalNamed,
			File:          callExpr.File,
			Line:          callExpr.Line,
			Col:           callExpr.Col,
		}
	} else {
		r := Expr{Kind: ExprIdent, Sym: sig.pkg.modName}
		*callExpr = Expr{
			Kind:          ExprSend,
			Receiver:      &r,
			Selector:      sig.decl.Name,
			Args:          allArgs,
			NamedArgCount: totalNamed,
			SendKind:      SendModuleMethod,
			TargetModule:  sig.pkg.modName,
			File:          callExpr.File,
			Line:          callExpr.Line,
			Col:           callExpr.Col,
		}
	}

	bc.genericCalls[callExpr] = &layGenericCallRecord{
		isInst:    isInst,
		sig:       sig,
		typeSubst: typeSubst,
		dimSubst:  dimSubst,
	}
	return layTypedVal{ty: retTy}, nil
}

func patternFullyBound(pat LayType, typeSubst map[string]LayType, dimSubst map[string]LayDimArg) bool {
	pat = pat.Deref()
	switch pat.Kind {
	case LayF32, LayF64, LayI32, LayBool, LayHalo:
		return true
	case LayTypeVar:
		_, ok := typeSubst[pat.VarName]
		return ok
	case LayTuple:
		for _, el := range pat.Elems {
			if !patternFullyBound(el, typeSubst, dimSubst) {
				return false
			}
		}
		return true
	case LayArr:
		return patternFullyBound(*pat.Elem, typeSubst, dimSubst)
	case LayView, LayBuf:
		if pat.Dim.Sym != "" {
			if _, ok := dimSubst[pat.Dim.Sym]; !ok {
				return false
			}
		}
		return patternFullyBound(*pat.Elem, typeSubst, dimSubst)
	case LayBuf2D:
		if pat.Rows.Sym != "" {
			if _, ok := dimSubst[pat.Rows.Sym]; !ok {
				return false
			}
		}
		if pat.Cols.Sym != "" {
			if _, ok := dimSubst[pat.Cols.Sym]; !ok {
				return false
			}
		}
		return patternFullyBound(*pat.Elem, typeSubst, dimSubst)
	case LayStruct, LayContainer, LayOpaqueTape:
		for _, da := range pat.DimArgs {
			if da.Sym != "" {
				if _, ok := dimSubst[da.Sym]; !ok {
					return false
				}
			}
		}
		for _, ta := range pat.TypeArgs {
			if !patternFullyBound(ta, typeSubst, dimSubst) {
				return false
			}
		}
		return true
	}
	return false
}

func matchPatternAgainstActual(
	pat LayType,
	actual LayType,
	formals []ScalaTypeParam,
	typeSubst map[string]LayType,
	dimSubst map[string]LayDimArg,
) error {
	pat = pat.Deref()
	actual = actual.Deref()

	formalBound := map[string]ScalaTypeParamBound{}
	for _, f := range formals {
		formalBound[f.Name] = f.Bound
	}

	bindDim := func(pDim, aDim LayDimArg) error {
		if pDim.IntVal > 0 {
			if !pDim.Equal(aDim) {
				return fmt.Errorf("dimension mismatch: expected %s, got %s", pDim.String(), aDim.String())
			}
			return nil
		}
		if b, isFormal := formalBound[pDim.Sym]; isFormal && b == ScalaBoundDim {
			if prev, exists := dimSubst[pDim.Sym]; exists {
				if !prev.Equal(aDim) {
					return fmt.Errorf("dimension %s mismatch: saw %s and %s", pDim.Sym, prev.String(), aDim.String())
				}
				return nil
			}
			dimSubst[pDim.Sym] = aDim
			return nil
		}
		if !pDim.Equal(aDim) {
			return fmt.Errorf("dimension mismatch: expected %s, got %s", pDim.String(), aDim.String())
		}
		return nil
	}

	if pat.Kind == LayTypeVar {
		if b, isFormal := formalBound[pat.VarName]; isFormal && b != ScalaBoundDim {
			if !actual.IsValueType() {
				return fmt.Errorf("type parameter '%s: %s' requires a value type, got '%s'", pat.VarName, b.String(), actual.String())
			}
			if b == ScalaBoundFloat && !actual.IsFloatScalar() {
				return fmt.Errorf("type parameter '%s: Float' requires 'F32' or 'F64', got '%s'", pat.VarName, actual.String())
			}
			if prev, exists := typeSubst[pat.VarName]; exists {
				u, err := unifyLayTypes(prev, actual)
				if err != nil {
					return fmt.Errorf("type parameter %s mismatch: %w", pat.VarName, err)
				}
				typeSubst[pat.VarName] = u
				return nil
			}
			typeSubst[pat.VarName] = actual
			return nil
		}
	}

	if actual.Kind == LayFloatLit {
		if pat.IsFloatScalar() {
			_, err := unifyLayTypes(pat, actual)
			return err
		}
		return fmt.Errorf("expected '%s', got float literal", pat.String())
	}

	if pat.Kind != actual.Kind {
		if (pat.Kind == LayF32 && actual.Kind == LayF64) || (pat.Kind == LayF64 && actual.Kind == LayF32) {
			return fmt.Errorf("mixed float precision (expected %s, got %s); convert explicitly with '.toF64' or '.toF32'", pat.String(), actual.String())
		}
		return fmt.Errorf("expected '%s', got '%s'", pat.String(), actual.String())
	}

	switch pat.Kind {
	case LayF32, LayF64, LayI32, LayBool, LayHalo:
		return nil
	case LayTypeVar:
		if pat.VarName != actual.VarName {
			return fmt.Errorf("expected '%s', got '%s'", pat.VarName, actual.VarName)
		}
		return nil
	case LayTuple:
		if len(pat.Elems) != len(actual.Elems) {
			return fmt.Errorf("tuple arity mismatch: expected '%s', got '%s'", pat.String(), actual.String())
		}
		for i := range pat.Elems {
			if err := matchPatternAgainstActual(pat.Elems[i], actual.Elems[i], formals, typeSubst, dimSubst); err != nil {
				return err
			}
		}
		return nil
	case LayArr:
		if pat.ArrLen != actual.ArrLen {
			return fmt.Errorf("Arr length mismatch: expected %d, got %d", pat.ArrLen, actual.ArrLen)
		}
		return matchPatternAgainstActual(*pat.Elem, *actual.Elem, formals, typeSubst, dimSubst)
	case LayView, LayBuf:
		if err := bindDim(pat.Dim, actual.Dim); err != nil {
			return err
		}
		return matchPatternAgainstActual(*pat.Elem, *actual.Elem, formals, typeSubst, dimSubst)
	case LayBuf2D:
		if err := bindDim(pat.Rows, actual.Rows); err != nil {
			return err
		}
		if err := bindDim(pat.Cols, actual.Cols); err != nil {
			return err
		}
		return matchPatternAgainstActual(*pat.Elem, *actual.Elem, formals, typeSubst, dimSubst)
	case LayStruct, LayContainer:
		if pat.StructName != actual.StructName || len(pat.TypeArgs) != len(actual.TypeArgs) || len(pat.DimArgs) != len(actual.DimArgs) {
			return fmt.Errorf("expected '%s', got '%s'", pat.String(), actual.String())
		}
		for i := range pat.DimArgs {
			if err := bindDim(pat.DimArgs[i], actual.DimArgs[i]); err != nil {
				return err
			}
		}
		for i := range pat.TypeArgs {
			if err := matchPatternAgainstActual(pat.TypeArgs[i], actual.TypeArgs[i], formals, typeSubst, dimSubst); err != nil {
				return err
			}
		}
		for i := range pat.Fields {
			if err := matchPatternAgainstActual(pat.Fields[i].Type, actual.Fields[i].Type, formals, typeSubst, dimSubst); err != nil {
				return err
			}
		}
		return nil
	case LayOpaqueTape:
		if pat.TapeTarget != actual.TapeTarget || len(pat.TypeArgs) != len(actual.TypeArgs) || len(pat.DimArgs) != len(actual.DimArgs) {
			return fmt.Errorf("expected '%s', got '%s'", pat.String(), actual.String())
		}
		for i := range pat.DimArgs {
			if err := bindDim(pat.DimArgs[i], actual.DimArgs[i]); err != nil {
				return err
			}
		}
		for i := range pat.TypeArgs {
			if err := matchPatternAgainstActual(pat.TypeArgs[i], actual.TypeArgs[i], formals, typeSubst, dimSubst); err != nil {
				return err
			}
		}
		return nil
	}
	return nil
}

func (bc *layBodyChecker) checkMemberMethodOrField(
	fullExpr *Expr,
	base Expr,
	extra []pendingClause,
	env *layVarEnv,
	expected *LayType,
	inClosure bool,
) (layTypedVal, error) {
	recvVal, err := bc.checkExpr(base.Receiver, env, nil, inClosure)
	if err != nil {
		return layTypedVal{}, err
	}
	return bc.checkMemberMethodOrFieldWithRecv(fullExpr, base, recvVal, extra, env, expected, inClosure)
}

func (bc *layBodyChecker) checkMemberMethodOrFieldWithRecv(
	fullExpr *Expr,
	base Expr,
	recvVal layTypedVal,
	extra []pendingClause,
	env *layVarEnv,
	expected *LayType,
	inClosure bool,
) (layTypedVal, error) {
	rt := recvVal.ty.Deref()
	mName := base.Selector
	if rt.Kind == LayOpaqueTape {
		return layTypedVal{}, bc.errAtExpr(base, "cannot access member %q on opaque type '%s'", mName, rt.String())
	}

	// 1. `case class` field access (`z.re`, `mesh.cells`, `arrHolder.arr(i)`):
	if (rt.Kind == LayStruct || rt.Kind == LayContainer) && len(base.CallTypeArgs) == 0 {
		for _, f := range rt.Fields {
			if f.Name == mName {
				ftk := f.Type.Deref().Kind
				isIndexableField := ftk == LayArr || ftk == LayBuf || ftk == LayBuf2D || ftk == LayView
				if len(base.Args) > 0 && !isIndexableField {
					break
				}
				fldSend := Expr{
					Kind:     ExprSend,
					Receiver: base.Receiver,
					Selector: mName,
					File:     base.File,
					Line:     base.Line,
					Col:      base.Col,
				}
				clauses := extra
				if len(base.Args) > 0 {
					clauses = append([]pendingClause{{
						args:       base.Args,
						argNames:   base.ArgNames,
						namedCount: base.NamedArgCount,
					}}, extra...)
				}
				resE, resV, err := bc.applyIndexingChain(fldSend, layTypedVal{ty: f.Type}, clauses, env, expected, inClosure)
				if err != nil {
					return layTypedVal{}, err
				}
				*fullExpr = resE
				return resV, nil
			}
		}
	}

	// 2. Lookup `.lay` method/extension on `rt.ReceiverHead()` first:
	rHead := rt.ReceiverHead()
	if sig, ok := bc.chk.layInstMethods[rHead+">>"+mName]; ok {
		if inClosure && !sig.retType.IsValueType() {
			return layTypedVal{}, bc.errAtExpr(base, "per-thread closure cannot invoke .lay stage method '%s.%s'", rHead, mName)
		}
		var allClauses []pendingClause
		if len(sig.clauses) > 0 {
			allClauses = append([]pendingClause{{
				args:       base.Args,
				argNames:   base.ArgNames,
				namedCount: base.NamedArgCount,
			}}, extra...)
		} else {
			allClauses = extra
		}
		if len(allClauses) < len(sig.clauses) {
			return layTypedVal{}, bc.errAtExpr(base, "method '%s.%s' expects %d argument clause(s), got %d",
				rHead, mName, len(sig.clauses), len(allClauses))
		}
		var callExp *LayType
		if len(allClauses) == len(sig.clauses) {
			callExp = expected
		}
		callNode := base
		callVal, err := bc.checkAndRecordLayCall(&callNode, sig, true, recvVal, allClauses[:len(sig.clauses)], env, callExp, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rem := allClauses[len(sig.clauses):]
		if len(rem) == 0 {
			*fullExpr = callNode
			if rec, ok := bc.genericCalls[&callNode]; ok {
				delete(bc.genericCalls, &callNode)
				bc.genericCalls[fullExpr] = rec
			}
			return callVal, nil
		}
		resE, resV, err := bc.applyIndexingChainWithPtr(&callNode, callVal, rem, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		*fullExpr = resE
		return resV, nil
	}

	// 3. Lookup `.lam` method/extension on `rt` (single-receiver nominal chain: `F32`/`F64` -> `Float` -> `Number`, `I32` -> `Int` -> `Number`, `Arr` -> `Array`, `StructName` -> `StructName`):
	if md, ok := bc.chk.lookupLamInstanceMethod(rt, mName); ok {
		if len(base.CallTypeArgs) > 0 {
			return layTypedVal{}, bc.errAtExpr(base, "untyped .lam method '%s.%s' does not take explicit '[...]' type arguments", rt.String(), mName)
		}
		if !rt.IsValueType() {
			return layTypedVal{}, bc.errAtExpr(base, ".lam method %q requires a value receiver, got '%s'", mName, rt.String())
		}
		var allClauses []pendingClause
		if len(md.ParamClauses) > 0 {
			allClauses = append([]pendingClause{{
				args:       base.Args,
				argNames:   base.ArgNames,
				namedCount: base.NamedArgCount,
			}}, extra...)
		} else {
			allClauses = extra
		}
		if len(allClauses) < len(md.ParamClauses) {
			return layTypedVal{}, bc.errAtExpr(base, "method '%s.%s' expects %d argument clause(s), got %d",
				rt.String(), mName, len(md.ParamClauses), len(allClauses))
		}
		totalArgs := 0
		for ci := 0; ci < len(md.ParamClauses); ci++ {
			totalArgs += len(md.ParamClauses[ci])
		}
		allArgs := make([]Expr, 0, totalArgs)
		totalNamed := 0
		for ci := 0; ci < len(md.ParamClauses); ci++ {
			cl := allClauses[ci]
			reordered, err := ReorderNamedArgs(md.ParamClauses[ci], cl.args, cl.argNames, mName)
			if err != nil {
				return layTypedVal{}, bc.errAtExpr(base, "%s", err.Error())
			}
			allArgs = append(allArgs, reordered...)
			totalNamed += cl.namedCount
		}
		argTypes := make([]LayType, len(allArgs))
		argVals := make([]lamInferVal, len(allArgs))
		for i := range allArgs {
			av, err := bc.checkExpr(&allArgs[i], env, nil, inClosure)
			if err != nil {
				return layTypedVal{}, err
			}
			if !av.ty.IsValueType() {
				return layTypedVal{}, bc.errAtExpr(allArgs[i], "argument #%d to .lam method '%s.%s' must be a value type, got '%s'",
					i+1, rt.String(), mName, av.ty.String())
			}
			argTypes[i] = av.ty
			argVals[i] = lamInferVal{ty: av.ty, constInt: av.constInt, subULPLit: av.subULPLit}
		}
		var callExp *LayType
		if len(allClauses) == len(md.ParamClauses) {
			callExp = expected
		}
		callPtr := new(Expr)
		*callPtr = Expr{
			Kind:          ExprSend,
			Receiver:      base.Receiver,
			Selector:      mName,
			IsBinary:      md.IsBinary,
			Args:          allArgs,
			NamedArgCount: totalNamed,
			File:          base.File,
			Line:          base.Line,
			Col:           base.Col,
		}
		ownerPkg := bc.chk.findPkgByModName(md.Module)
		retTy, err := bc.inferLamMethodValsAtSite(ownerPkg, md, true, rt, argVals, callExp, *callPtr)
		if err != nil {
			return layTypedVal{}, err
		}
		rec := lamCallSpecRecord{md: md, hasSelf: true, selfTy: rt, argTypes: argTypes, retTy: retTy}
		if len(allClauses) == len(md.ParamClauses) {
			*fullExpr = *callPtr
			bc.lamCallSites[fullExpr] = rec
			return layTypedVal{ty: retTy}, nil
		}
		bc.lamCallSites[callPtr] = rec
		resE, resV, err := bc.applyIndexingChainWithPtr(callPtr, layTypedVal{ty: retTy}, allClauses[len(md.ParamClauses):], env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		*fullExpr = resE
		return resV, nil
	}

	return layTypedVal{}, bc.errAtExpr(base, "type '%s' has no field or method %q", rt.String(), mName)
}

func (c *scalaLayChecker) lookupLamInstanceMethod(rt LayType, sel string) (MethodDecl, bool) {
	rt = rt.Deref()
	var chain []string
	switch rt.Kind {
	case LayF32, LayF64, LayFloatLit:
		chain = []string{"Float", "Number"}
	case LayTypeVar:
		if rt.VarBound == ScalaBoundFloat {
			chain = []string{"Float", "Number"}
		}
	case LayI32:
		chain = []string{"Int", "Number"}
	case LayBool:
		chain = []string{"Bool"}
	case LayArr:
		chain = []string{"Array"}
	case LayStruct:
		chain = []string{rt.StructName}
	}
	for _, tag := range chain {
		if md, ok := c.lamInstMethods[tag+">>"+sel]; ok {
			return md, true
		}
	}
	return MethodDecl{}, false
}

func (c *scalaLayChecker) findPkgByModName(modName string) *scalaLayPkg {
	for _, lp := range c.allPkgs {
		if lp.modName == modName {
			return lp
		}
	}
	return c.rootPkg
}

func (bc *layBodyChecker) checkPrimSend(
	e *Expr,
	op PrimOp,
	env *layVarEnv,
	expected *LayType,
	inClosure bool,
) (layTypedVal, error) {
	if op.IsLayOnly() && op != OpRows && op != OpCols {
		if inClosure {
			return layTypedVal{}, bc.errAtExpr(*e, "per-thread closure cannot invoke .lay stage primitive %q (stratification violation)", op.Format(DialectScala))
		}
		bc.sawStageOp = true
	}

	switch op {
	case OpArrLit:
		var expElem *LayType
		if expected != nil {
			ed := expected.Deref()
			if ed.Kind == LayArr && ed.ArrLen == len(e.Args) {
				expElem = ed.Elem
			}
		}
		var common LayType
		for i := range e.Args {
			ev, err := bc.checkExpr(&e.Args[i], env, expElem, inClosure)
			if err != nil {
				return layTypedVal{}, err
			}
			if !ev.ty.IsValueType() {
				return layTypedVal{}, bc.errAtExpr(e.Args[i], "Arr(...) elements must be per-thread value types, got '%s'", ev.ty.String())
			}
			if i == 0 {
				common = ev.ty
			} else {
				u, err := unifyLayTypes(common, ev.ty)
				if err != nil {
					return layTypedVal{}, bc.errAtExpr(e.Args[i], "Arr(...) element #%d type '%s' does not match '%s' (%v)", i+1, ev.ty.String(), common.String(), err)
				}
				common = u
			}
		}
		return layTypedVal{ty: LayType{Kind: LayArr, Elem: &common, ArrLen: len(e.Args)}}, nil

	case OpTupleProj:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayTuple {
			return layTypedVal{}, bc.errAtExpr(*e, "tuple projection ._%d requires a tuple receiver, got '%s'", e.TupleIdx, rt.String())
		}
		if e.TupleIdx < 1 || e.TupleIdx > len(rt.Elems) {
			return layTypedVal{}, bc.errAtExpr(*e, "tuple '%s' of arity %d has no element ._%d", rt.String(), len(rt.Elems), e.TupleIdx)
		}
		el := rt.Elems[e.TupleIdx-1]
		if expected != nil {
			if u, err := unifyLayTypes(el, *expected); err == nil {
				el = u
			}
		}
		return layTypedVal{ty: el}, nil

	case OpCopy:
		rv, err := bc.checkExpr(e.Receiver, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayStruct && rt.Kind != LayContainer {
			return layTypedVal{}, bc.errAtExpr(*e, "'.copy(...)' requires a case class receiver, got '%s'", rt.String())
		}
		fieldByName := map[string]LayType{}
		for _, f := range rt.Fields {
			fieldByName[f.Name] = f.Type
		}
		for i, kw := range e.Keywords {
			ft, ok := fieldByName[kw]
			if !ok {
				return layTypedVal{}, bc.errAtExpr(*e, "case class %s has no field %q in '.copy(...)'", rt.StructName, kw)
			}
			av, err := bc.checkExpr(&e.Args[i], env, &ft, inClosure)
			if err != nil {
				return layTypedVal{}, err
			}
			if _, err := unifyLayTypes(av.ty, ft); err != nil {
				return layTypedVal{}, bc.errAtExpr(e.Args[i], "in '%s.copy(%s = ...)': expected '%s', got '%s'", rt.StructName, kw, ft.String(), av.ty.String())
			}
		}
		return layTypedVal{ty: rt.Deref()}, nil

	case OpSelectPrec:
		precMeta := bc.freshFloatMeta(e.File, e.Line, e.Col)
		precTy := LayType{Kind: LayFloatLit, Meta: precMeta}
		bc.selectPrecMetas[e] = precMeta
		if expected != nil {
			if amb, ok := collectAmbientFloatPrec(*expected); ok {
				_, _ = unifyLayTypes(precTy, amb)
			}
		}
		prevGuards := bc.curPrecGuards
		bc.curPrecGuards = append(append([]laySelectPrecGuard(nil), prevGuards...), laySelectPrecGuard{Meta: precMeta, Arm: 32})
		v0, err0 := bc.checkExpr(&e.Args[0], env, nil, inClosure)
		bc.curPrecGuards = append(append([]laySelectPrecGuard(nil), prevGuards...), laySelectPrecGuard{Meta: precMeta, Arm: 64})
		v1, err1 := bc.checkExpr(&e.Args[1], env, nil, inClosure)
		bc.curPrecGuards = prevGuards
		if err0 != nil {
			return layTypedVal{}, err0
		}
		if err1 != nil {
			return layTypedVal{}, err1
		}
		outTy, err := bc.liftSelectPrecArmTypes(v0.ty, v1.ty, precTy)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(*e, "%s", err.Error())
		}
		if expected != nil {
			u, err := unifyLayTypes(outTy, *expected)
			if err != nil {
				return layTypedVal{}, bc.errAtExpr(*e, "'selectPrec' result '%s' does not match expected '%s': %v", outTy.String(), expected.String(), err)
			}
			outTy = u
		}
		if precMeta.find().resolved == nil && !layTypeContainsFloatMeta(outTy, precMeta) {
			var ambientCandidates []LayType
			if env.hasSelf {
				ambientCandidates = append(ambientCandidates, env.self.ty)
			}
			for _, b := range env.vars {
				ambientCandidates = append(ambientCandidates, b.ty)
			}
			if amb, ok := collectAmbientFloatPrec(ambientCandidates...); ok {
				_, _ = unifyLayTypes(precTy, amb)
			}
		}
		return layTypedVal{ty: outTy.Deref()}, nil

	case OpSelect:
		boolTy := LayType{Kind: LayBool}
		cv, err := bc.checkExpr(e.Receiver, env, &boolTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(cv.ty, boolTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'select' condition must have type Bool, got '%s'", cv.ty.String())
		}
		tv, err := bc.checkExpr(&e.Args[0], env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		expElse := tv.ty
		if expected != nil {
			expElse = *expected
		}
		fv, err := bc.checkExpr(&e.Args[1], env, &expElse, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if !tv.ty.IsValueType() || !fv.ty.IsValueType() {
			return layTypedVal{}, bc.errAtExpr(*e, "'select(cond, onTrue, onFalse)' is an eager register MUX on value types and cannot select between '%s' and '%s'; use 'if (cond) a else b' for stage conditionals",
				tv.ty.String(), fv.ty.String())
		}
		u, err := unifyLayTypes(tv.ty, fv.ty)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(*e, "'select' branch types do not match ('%s' vs '%s'): %v", tv.ty.String(), fv.ty.String(), err)
		}
		return layTypedVal{ty: u}, nil

	case OpIf:
		boolTy := LayType{Kind: LayBool}
		cv, err := bc.checkExpr(e.Receiver, env, &boolTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(cv.ty, boolTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'if' condition must have type Bool, got '%s'", cv.ty.String())
		}
		tTy, err := bc.checkLambdaExpr(&e.Args[0], nil, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		expElse := tTy
		if expected != nil {
			expElse = *expected
		}
		fTy, err := bc.checkLambdaExpr(&e.Args[1], nil, env, &expElse, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		u, err := unifyLayTypes(tTy, fTy)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(*e, "'if/else' branch types do not match ('%s' vs '%s'): %v", tTy.String(), fTy.String(), err)
		}
		// §3.3 line 192: `View` result type forbidden on `if/else`!
		if u.HasView() {
			return layTypedVal{}, bc.errAtExpr(*e, "'if/else' cannot return an unmaterialized 'View' ('%s'); use 'select(cond, a, b)' inside '.map' for zero-dispatch elementwise MUXing, or materialize '.toBuf' in each branch",
				u.String())
		}
		return layTypedVal{ty: u}, nil

	case OpIota:
		intTy := LayType{Kind: LayI32}
		nv, err := bc.checkExpr(e.Receiver, env, &intTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(nv.ty, intTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'0 until n' upper bound must have type I32, got '%s'", nv.ty.String())
		}
		wantArr := inClosure || (expected != nil && expected.Deref().Kind == LayArr)
		if wantArr {
			if nv.constInt == nil || *nv.constInt < 1 {
				if inClosure {
					return layTypedVal{}, bc.errAtExpr(*e, "inside a per-thread closure, '0 until K' requires a positive compile-time integer literal K >= 1")
				}
			} else {
				el := LayType{Kind: LayI32}
				return layTypedVal{ty: LayType{Kind: LayArr, Elem: &el, ArrLen: *nv.constInt}}, nil
			}
		}
		if nv.constInt != nil && *nv.constInt < 1 {
			return layTypedVal{}, bc.errAtExpr(*e, "'0 until n' literal length must be >= 1, got %d", *nv.constInt)
		}
		if nv.dimWitness == nil {
			return layTypedVal{}, bc.errAtExpr(*e, "'0 until n' in .lay requires 'n' to be a symbolic dimension parameter (e.g. 'N'), a positive integer literal, or '.size'/'.rows'/'.cols' so 'View[I32, N]' has a statically known dimension")
		}
		el := LayType{Kind: LayI32}
		return layTypedVal{ty: LayType{Kind: LayView, Elem: &el, Dim: *nv.dimWitness}}, nil

	case OpAt:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		return bc.checkIndexOp(e, rv, env, expected, inClosure)

	case OpSize:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		switch rt.Kind {
		case LayArr:
			k := rt.ArrLen
			d := LayDimArg{IntVal: k}
			return layTypedVal{ty: LayType{Kind: LayI32}, dimWitness: &d, constInt: &k}, nil
		case LayView, LayBuf:
			d := rt.Dim
			return layTypedVal{ty: LayType{Kind: LayI32}, dimWitness: &d}, nil
		case LayBuf2D:
			return layTypedVal{}, bc.errAtExpr(*e, "'.size' is not defined on 2D 'Buf2D' ('%s'); use '.rows' or '.cols'", rt.String())
		default:
			return layTypedVal{}, bc.errAtExpr(*e, "'.size' expects Arr, View, or Buf, got '%s'", rt.String())
		}

	case OpRows, OpCols:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayBuf2D {
			mName := "rows"
			if op == OpCols {
				mName = "cols"
			}
			return layTypedVal{}, bc.errAtExpr(*e, "'.%s' requires a 'Buf2D[T, M, N]' receiver, got '%s'", mName, rt.String())
		}
		d := rt.Rows
		if op == OpCols {
			d = rt.Cols
		}
		return layTypedVal{ty: LayType{Kind: LayI32}, dimWitness: &d}, nil

	case OpView:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		switch rt.Kind {
		case LayBuf, LayView:
			el := rt.Elem.Deref()
			return layTypedVal{ty: LayType{Kind: LayView, Elem: &el, Dim: rt.Dim}}, nil
		default:
			return layTypedVal{}, bc.errAtExpr(*e, "'.view' requires a 1D 'Buf[T, N]' (or 'View[T, N]') receiver, got '%s'", rt.String())
		}

	case OpToBuf:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayView {
			return layTypedVal{}, bc.errAtExpr(*e, "'.toBuf' expects a lazy 'View[T, N]' receiver, got '%s'", rt.String())
		}
		var elExp *LayType
		if expected != nil {
			ed := expected.Deref()
			if ed.Kind == LayBuf && ed.Dim.Equal(rt.Dim) {
				elExp = ed.Elem
			}
		}
		el := rt.Elem.Deref()
		if elExp != nil {
			if u, err := unifyLayTypes(el, *elExp); err == nil {
				el = u
			}
		}
		return layTypedVal{ty: LayType{Kind: LayBuf, Elem: &el, Dim: rt.Dim}}, nil

	case OpUnzipToBuf:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayView {
			return layTypedVal{}, bc.errAtExpr(*e, "'.unzipToBuf' expects a 'View[(T1, ..., Tk), N]' receiver, got '%s' (call '.view.map { ... }.unzipToBuf' to materialize SoA buffers without an intermediate AoS buffer)", rt.String())
		}
		el := rt.Elem.Deref()
		if el.Kind != LayTuple || len(el.Elems) < 2 || len(el.Elems) > 8 {
			return layTypedVal{}, bc.errAtExpr(*e, "'.unzipToBuf' requires a 'View' over a 2..8-element tuple, got element type '%s'", el.String())
		}
		outBufs := make([]LayType, len(el.Elems))
		for i, te := range el.Elems {
			tc := te
			outBufs[i] = LayType{Kind: LayBuf, Elem: &tc, Dim: rt.Dim}
		}
		resTy := LayType{Kind: LayTuple, Elems: outBufs}
		if expected != nil {
			if u, err := unifyLayTypes(resTy, *expected); err == nil {
				resTy = u
			}
		}
		return layTypedVal{ty: resTy}, nil

	case OpToBufs:
		if len(e.Args) >= 1 {
			k := 1 + len(e.Args)
			if k < 2 || k > 8 {
				return layTypedVal{}, bc.errAtExpr(*e, "'View.toBufs' requires between 2 and 8 1D View/Buf arguments, got %d", k)
			}
			outBufs := make([]LayType, k)
			var commonDim LayDimArg
			for i := 0; i < k; i++ {
				var ptr *Expr
				if i == 0 {
					ptr = e.Receiver
				} else {
					ptr = &e.Args[i-1]
				}
				av, err := bc.checkExpr(ptr, env, nil, inClosure)
				if err != nil {
					return layTypedVal{}, err
				}
				at := av.ty.Deref()
				if at.Kind != LayView && at.Kind != LayBuf {
					return layTypedVal{}, bc.errAtExpr(*ptr, "'View.toBufs' argument #%d must be a 1D 'View[T, N]' or 'Buf[T, N]', got '%s'", i+1, at.String())
				}
				if i == 0 {
					commonDim = at.Dim
				} else if !at.Dim.Equal(commonDim) {
					return layTypedVal{}, bc.errAtExpr(*ptr, "'View.toBufs' dimension mismatch: argument #1 has dimension %s, argument #%d ('%s') has dimension %s",
						commonDim.String(), i+1, at.String(), at.Dim.String())
				}
				el := at.Elem.Deref()
				outBufs[i] = LayType{Kind: LayBuf, Elem: &el, Dim: commonDim}
			}
			resTy := LayType{Kind: LayTuple, Elems: outBufs}
			if expected != nil {
				if u, err := unifyLayTypes(resTy, *expected); err == nil {
					resTy = u
				}
			}
			return layTypedVal{ty: resTy}, nil
		}

		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		var resTy LayType
		switch rt.Kind {
		case LayTuple:
			if len(rt.Elems) < 2 || len(rt.Elems) > 8 {
				return layTypedVal{}, bc.errAtExpr(*e, "'.toBufs' on a tuple requires 2..8 1D View/Buf elements, got %d in '%s'", len(rt.Elems), rt.String())
			}
			outBufs := make([]LayType, len(rt.Elems))
			var commonDim LayDimArg
			for i, elTy := range rt.Elems {
				et := elTy.Deref()
				if et.Kind != LayView && et.Kind != LayBuf {
					return layTypedVal{}, bc.errAtExpr(*e, "'.toBufs' tuple element #%d must be a 1D 'View[T, N]' or 'Buf[T, N]', got '%s'", i+1, et.String())
				}
				if i == 0 {
					commonDim = et.Dim
				} else if !et.Dim.Equal(commonDim) {
					return layTypedVal{}, bc.errAtExpr(*e, "'.toBufs' dimension mismatch in '%s': element #1 has dimension %s, element #%d has dimension %s",
						rt.String(), commonDim.String(), i+1, et.Dim.String())
				}
				el := et.Elem.Deref()
				outBufs[i] = LayType{Kind: LayBuf, Elem: &el, Dim: commonDim}
			}
			resTy = LayType{Kind: LayTuple, Elems: outBufs}

		case LayView:
			el := rt.Elem.Deref()
			switch el.Kind {
			case LayArr:
				if el.ArrLen < 2 || el.ArrLen > 8 {
					return layTypedVal{}, bc.errAtExpr(*e, "'.toBufs' on '%s' requires Arr length 2..8 (for length 1, use '.map { a => a(0) }.toBuf'), got %d",
						rt.String(), el.ArrLen)
				}
				outBufs := make([]LayType, el.ArrLen)
				for i := 0; i < el.ArrLen; i++ {
					arrEl := el.Elem.Deref()
					outBufs[i] = LayType{Kind: LayBuf, Elem: &arrEl, Dim: rt.Dim}
				}
				resTy = LayType{Kind: LayTuple, Elems: outBufs}

			case LayTuple:
				if len(el.Elems) < 2 || len(el.Elems) > 8 {
					return layTypedVal{}, bc.errAtExpr(*e, "'.toBufs' on '%s' requires a 2..8-element tuple, got arity %d",
						rt.String(), len(el.Elems))
				}
				outBufs := make([]LayType, len(el.Elems))
				for i, te := range el.Elems {
					tc := te
					outBufs[i] = LayType{Kind: LayBuf, Elem: &tc, Dim: rt.Dim}
				}
				resTy = LayType{Kind: LayTuple, Elems: outBufs}

			default:
				return layTypedVal{}, bc.errAtExpr(*e, "'.toBufs' on a View requires 'View[Arr[T, K], N]' (2 <= K <= 8) or 'View[(T1, ..., Tk), N]' (2 <= k <= 8), got '%s'",
					rt.String())
			}

		default:
			return layTypedVal{}, bc.errAtExpr(*e, "'.toBufs' expects a 2..8-tuple of 1D Views/Bufs, 'View[Arr[T, K], N]' (2 <= K <= 8), or 'View[(T1, ..., Tk), N]' (2 <= k <= 8), got '%s'",
				rt.String())
		}
		if expected != nil {
			if u, err := unifyLayTypes(resTy, *expected); err == nil {
				resTy = u
			}
		}
		return layTypedVal{ty: resTy}, nil

	case OpViewZip:
		k := 1 + len(e.Args)
		if k < 2 || k > 16 {
			return layTypedVal{}, bc.errAtExpr(*e, "'View.zip' requires between 2 and 16 1D View/Buf arguments, got %d", k)
		}
		elems := make([]LayType, k)
		var commonDim LayDimArg
		for i := 0; i < k; i++ {
			var ptr *Expr
			if i == 0 {
				ptr = e.Receiver
			} else {
				ptr = &e.Args[i-1]
			}
			av, err := bc.checkExpr(ptr, env, nil, inClosure)
			if err != nil {
				return layTypedVal{}, err
			}
			at := av.ty.Deref()
			if at.Kind != LayView && at.Kind != LayBuf {
				return layTypedVal{}, bc.errAtExpr(*ptr, "'View.zip' argument #%d must be a 1D 'View[T, N]' or 'Buf[T, N]', got '%s'", i+1, at.String())
			}
			if i == 0 {
				commonDim = at.Dim
			} else if !at.Dim.Equal(commonDim) {
				return layTypedVal{}, bc.errAtExpr(*ptr, "'View.zip' dimension mismatch: argument #1 has dimension %s, argument #%d ('%s') has dimension %s",
					commonDim.String(), i+1, at.String(), at.Dim.String())
			}
			elems[i] = at.Elem.Deref()
		}
		tup := LayType{Kind: LayTuple, Elems: elems}
		resTy := LayType{Kind: LayView, Elem: &tup, Dim: commonDim}
		if expected != nil {
			if u, err := unifyLayTypes(resTy, *expected); err == nil {
				resTy = u
			}
		}
		return layTypedVal{ty: resTy}, nil

	case OpViewMap:
		k := len(e.Args)
		if k < 2 || k > 16 {
			return layTypedVal{}, bc.errAtExpr(*e, "'View.map' requires between 2 and 16 1D View/Buf arguments, got %d", k)
		}
		elems := make([]LayType, k)
		var commonDim LayDimArg
		for i := 0; i < k; i++ {
			var ptr *Expr
			if i == 0 {
				ptr = e.Receiver
			} else {
				ptr = &e.Args[i-1]
			}
			av, err := bc.checkExpr(ptr, env, nil, inClosure)
			if err != nil {
				return layTypedVal{}, err
			}
			at := av.ty.Deref()
			if at.Kind != LayView && at.Kind != LayBuf {
				return layTypedVal{}, bc.errAtExpr(*ptr, "'View.map' argument #%d must be a 1D 'View[T, N]' or 'Buf[T, N]', got '%s'", i+1, at.String())
			}
			if i == 0 {
				commonDim = at.Dim
			} else if !at.Dim.Equal(commonDim) {
				return layTypedVal{}, bc.errAtExpr(*ptr, "'View.map' dimension mismatch: argument #1 has dimension %s, argument #%d ('%s') has dimension %s",
					commonDim.String(), i+1, at.String(), at.Dim.String())
			}
			elems[i] = at.Elem.Deref()
		}
		var expOutElem *LayType
		if expected != nil {
			ed := expected.Deref()
			if ed.Kind == LayView && ed.Dim.Equal(commonDim) {
				expOutElem = ed.Elem
			}
		}
		inTup := LayType{Kind: LayTuple, Elems: elems}
		outEl, err := bc.checkLambdaExpr(&e.Args[k-1], []LayType{inTup}, env, expOutElem, true)
		if err != nil {
			return layTypedVal{}, err
		}
		if !outEl.IsValueType() {
			return layTypedVal{}, bc.errAtExpr(e.Args[k-1], "'View.map' closure must return a per-thread value type, got '%s'", outEl.String())
		}
		return layTypedVal{ty: LayType{Kind: LayView, Elem: &outEl, Dim: commonDim}}, nil

	case OpStencil6:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayBuf && rt.Kind != LayView {
			return layTypedVal{}, bc.errAtExpr(*e, "'.stencil6' expects a 1D 'Buf[T, N]' or 'View[T, N]' receiver, got '%s'", rt.String())
		}
		i3Ty := LayType{Kind: LayTuple, Elems: []LayType{{Kind: LayI32}, {Kind: LayI32}, {Kind: LayI32}}}
		dimsV, err := bc.checkExpr(&e.Args[0], env, &i3Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(dimsV.ty, i3Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'.stencil6' dims must have type '(I32, I32, I32)', got '%s'", dimsV.ty.String())
		}
		haloV, err := bc.checkExpr(&e.Args[1], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if haloV.ty.Deref().Kind != LayHalo {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'.stencil6' halo argument must be 'Halo.Periodic' or 'Halo.Zero', got '%s'", haloV.ty.String())
		}
		bc.chk.usedStencil6 = true
		stTy := makeBuiltinStencil6LayType(rt.Elem.Deref())
		return layTypedVal{ty: LayType{Kind: LayView, Elem: &stTy, Dim: rt.Dim}}, nil

	case OpZip:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		av, err := bc.checkExpr(&e.Args[0], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt, at := rv.ty.Deref(), av.ty.Deref()
		if rt.Kind == LayArr && at.Kind == LayArr {
			if rt.ArrLen != at.ArrLen {
				return layTypedVal{}, bc.errAtExpr(*e, "'.zip' Arr length mismatch (%d vs %d)", rt.ArrLen, at.ArrLen)
			}
			tup := LayType{Kind: LayTuple, Elems: []LayType{rt.Elem.Deref(), at.Elem.Deref()}}
			return layTypedVal{ty: LayType{Kind: LayArr, Elem: &tup, ArrLen: rt.ArrLen}}, nil
		}
		if (rt.Kind == LayView || rt.Kind == LayBuf) && (at.Kind == LayView || at.Kind == LayBuf) && !inClosure {
			bc.sawStageOp = true
			if !rt.Dim.Equal(at.Dim) {
				return layTypedVal{}, bc.errAtExpr(*e, "'.zip' dimension mismatch ('%s' vs '%s')", rt.String(), at.String())
			}
			tup := LayType{Kind: LayTuple, Elems: []LayType{rt.Elem.Deref(), at.Elem.Deref()}}
			return layTypedVal{ty: LayType{Kind: LayView, Elem: &tup, Dim: rt.Dim}}, nil
		}
		return layTypedVal{}, bc.errAtExpr(*e, "'.zip' expects two 1D Views/Bufs (or two Arrs) of matching dimension, got '%s' and '%s'", rt.String(), at.String())

	case OpShift3DHalo:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayBuf && rt.Kind != LayView {
			return layTypedVal{}, bc.errAtExpr(*e, "'.shift3d' expects a 1D 'Buf[T, N]' or 'View[T, N]' receiver, got '%s'", rt.String())
		}
		i3Ty := LayType{Kind: LayTuple, Elems: []LayType{{Kind: LayI32}, {Kind: LayI32}, {Kind: LayI32}}}
		dimsV, err := bc.checkExpr(&e.Args[0], env, &i3Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(dimsV.ty, i3Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'.shift3d' dims must have type '(I32, I32, I32)', got '%s'", dimsV.ty.String())
		}
		deltaV, err := bc.checkExpr(&e.Args[1], env, &i3Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(deltaV.ty, i3Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'.shift3d' delta must have type '(I32, I32, I32)', got '%s'", deltaV.ty.String())
		}
		haloV, err := bc.checkExpr(&e.Args[2], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if haloV.ty.Deref().Kind != LayHalo {
			return layTypedVal{}, bc.errAtExpr(e.Args[2], "'.shift3d' halo argument must be 'Halo.Periodic' or 'Halo.Zero', got '%s'", haloV.ty.String())
		}
		el := rt.Elem.Deref()
		return layTypedVal{ty: LayType{Kind: LayView, Elem: &el, Dim: rt.Dim}}, nil

	case OpMap:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		var expOutElem *LayType
		if expected != nil {
			ed := expected.Deref()
			switch {
			case rt.Kind == LayArr && ed.Kind == LayArr && ed.ArrLen == rt.ArrLen:
				expOutElem = ed.Elem
			case rt.Kind == LayView && ed.Kind == LayView && ed.Dim.Equal(rt.Dim):
				expOutElem = ed.Elem
			case rt.Kind == LayBuf && ed.Kind == LayBuf && ed.Dim.Equal(rt.Dim):
				expOutElem = ed.Elem
			}
		}
		switch rt.Kind {
		case LayArr:
			outEl, err := bc.checkLambdaExpr(&e.Args[0], []LayType{rt.Elem.Deref()}, env, expOutElem, true)
			if err != nil {
				return layTypedVal{}, err
			}
			if !outEl.IsValueType() {
				return layTypedVal{}, bc.errAtExpr(e.Args[0], "'.map' closure must return a per-thread value type, got '%s'", outEl.String())
			}
			return layTypedVal{ty: LayType{Kind: LayArr, Elem: &outEl, ArrLen: rt.ArrLen}}, nil

		case LayView:
			if inClosure {
				return layTypedVal{}, bc.errAtExpr(*e, "per-thread closure cannot invoke '.map' on lazy 'View' ('%s')", rt.String())
			}
			bc.sawStageOp = true
			outEl, err := bc.checkLambdaExpr(&e.Args[0], []LayType{rt.Elem.Deref()}, env, expOutElem, true)
			if err != nil {
				return layTypedVal{}, err
			}
			if !outEl.IsValueType() {
				return layTypedVal{}, bc.errAtExpr(e.Args[0], "'.map' closure must return a per-thread value type, got '%s'", outEl.String())
			}
			return layTypedVal{ty: LayType{Kind: LayView, Elem: &outEl, Dim: rt.Dim}}, nil

		case LayBuf:
			if inClosure {
				return layTypedVal{}, bc.errAtExpr(*e, "captured 'Buf' inside a per-thread closure only supports '.size' and random gather 'buf(i)', not '.map'")
			}
			bc.sawStageOp = true
			outEl, err := bc.checkLambdaExpr(&e.Args[0], []LayType{rt.Elem.Deref()}, env, expOutElem, true)
			if err != nil {
				return layTypedVal{}, err
			}
			if !outEl.IsValueType() {
				return layTypedVal{}, bc.errAtExpr(e.Args[0], "'.map' closure must return a per-thread value type, got '%s'", outEl.String())
			}
			return layTypedVal{ty: LayType{Kind: LayBuf, Elem: &outEl, Dim: rt.Dim}}, nil

		default:
			return layTypedVal{}, bc.errAtExpr(*e, "'.map' requires Arr, View, or Buf receiver, got '%s'", rt.String())
		}

	case OpRotate:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayArr {
			return layTypedVal{}, bc.errAtExpr(*e, "'.rotate(k)' is only defined on fixed-size register 'Arr[T, K]', got '%s'", rt.String())
		}
		intTy := LayType{Kind: LayI32}
		kv, err := bc.checkExpr(&e.Args[0], env, &intTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(kv.ty, intTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'.rotate(k)' shift must have type I32, got '%s'", kv.ty.String())
		}
		return layTypedVal{ty: rt}, nil

	case OpSlice:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayArr {
			return layTypedVal{}, bc.errAtExpr(*e, "'.slice(from, dropLast)' is only defined on fixed-size register 'Arr[T, K]', got '%s'", rt.String())
		}
		intTy := LayType{Kind: LayI32}
		fv, err := bc.checkExpr(&e.Args[0], env, &intTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		dv, err := bc.checkExpr(&e.Args[1], env, &intTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if fv.constInt == nil || dv.constInt == nil {
			return layTypedVal{}, bc.errAtExpr(*e, "'.slice(from, dropLast)' bounds must be compile-time integer literals")
		}
		newLen := rt.ArrLen - *fv.constInt - *dv.constInt
		if *fv.constInt < 0 || *dv.constInt < 0 || newLen < 1 {
			return layTypedVal{}, bc.errAtExpr(*e, "'.slice(%d, %d)' on Arr of length %d produces invalid length %d (must be >= 1)",
				*fv.constInt, *dv.constInt, rt.ArrLen, newLen)
		}
		el := rt.Elem.Deref()
		return layTypedVal{ty: LayType{Kind: LayArr, Elem: &el, ArrLen: newLen}}, nil

	case OpUpdated:
		rv, err := bc.checkExpr(e.Receiver, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayArr {
			if rt.Kind == LayBuf || rt.Kind == LayView {
				return layTypedVal{}, bc.errAtExpr(*e, "'.updated(idx, newVal)' is only defined on fixed-size register 'Arr[T, K]', not runtime '%s' (use '.map' or '.scatterAdd' for stage buffers)", rt.String())
			}
			return layTypedVal{}, bc.errAtExpr(*e, "'.updated(idx, newVal)' is only defined on fixed-size register 'Arr[T, K]', got '%s'", rt.String())
		}
		intTy := LayType{Kind: LayI32}
		iv, err := bc.checkExpr(&e.Args[0], env, &intTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(iv.ty, intTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'.updated(idx, newVal)' index must have type I32, got '%s'", iv.ty.String())
		}
		elemExp := rt.Elem.Deref()
		vv, err := bc.checkExpr(&e.Args[1], env, &elemExp, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		uElem, err := unifyLayTypes(elemExp, vv.ty)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'.updated(idx, newVal)' value type mismatch: array element is '%s', got '%s' (%v)",
				elemExp.String(), vv.ty.String(), err)
		}
		return layTypedVal{ty: LayType{Kind: LayArr, Elem: &uElem, ArrLen: rt.ArrLen}}, nil

	case OpFoldLeft, OpScan:
		var recvExp *LayType
		if e.Receiver != nil && e.Receiver.Kind == ExprSend && e.Receiver.Op == OpIota {
			arrHint := LayType{Kind: LayArr}
			recvExp = &arrHint
		}
		rv, err := bc.checkExpr(e.Receiver, env, recvExp, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind == LayBuf || rt.Kind == LayView {
			mName := "foldLeft"
			if op == OpScan {
				mName = "scan"
			}
			return layTypedVal{}, bc.errAtExpr(*e, "sequential '.%s' is only valid on fixed-size register 'Arr[T, K]', got '%s'; use associative '.fold(zero) { (a, b) => ... }' or '.sum' on Buf/View",
				mName, rt.String())
		}
		if rt.Kind != LayArr {
			return layTypedVal{}, bc.errAtExpr(*e, "expected 'Arr[T, K]' receiver, got '%s'", rt.String())
		}
		var initExp *LayType
		if op == OpFoldLeft && expected != nil {
			initExp = expected
		} else if op == OpScan && expected != nil {
			ed := expected.Deref()
			if ed.Kind == LayArr && ed.ArrLen == rt.ArrLen {
				initExp = ed.Elem
			}
		}
		iv, err := bc.checkExpr(&e.Args[0], env, initExp, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if !iv.ty.IsValueType() {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "initial accumulator must be a value type, got '%s'", iv.ty.String())
		}
		accTy := iv.ty
		outAcc, err := bc.checkLambdaExpr(&e.Args[1], []LayType{accTy, rt.Elem.Deref()}, env, &accTy, true)
		if err != nil {
			return layTypedVal{}, err
		}
		u, err := unifyLayTypes(accTy, outAcc)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "accumulator type '%s' does not match step return type '%s' (%v)", accTy.String(), outAcc.String(), err)
		}
		if op == OpScan {
			return layTypedVal{ty: LayType{Kind: LayArr, Elem: &u, ArrLen: rt.ArrLen}}, nil
		}
		return layTypedVal{ty: u}, nil

	case OpFold:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayView && rt.Kind != LayBuf {
			return layTypedVal{}, bc.errAtExpr(*e, "'.fold' requires a 1D 'View[T, N]' or 'Buf[T, N]' receiver, got '%s' (use '.foldLeft' on fixed-size 'Arr')", rt.String())
		}
		elemTy := rt.Elem.Deref()
		initExp := expected
		if initExp == nil {
			initExp = &elemTy
		}
		iv, err := bc.checkExpr(&e.Args[0], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if !iv.ty.IsValueType() {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'.fold' zero accumulator must be a value type, got '%s'", iv.ty.String())
		}
		accTy := iv.ty
		if expected != nil {
			if u, uErr := unifyLayTypes(accTy, *expected); uErr == nil {
				accTy = u
			}
		}
		outAcc, err := bc.checkLambdaExpr(&e.Args[1], []LayType{accTy, elemTy}, env, &accTy, true)
		if err != nil {
			return layTypedVal{}, err
		}
		u, err := unifyLayTypes(accTy, outAcc)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'.fold' accumulator type '%s' does not match combiner return type '%s' (%v)", accTy.String(), outAcc.String(), err)
		}
		_ = initExp
		return layTypedVal{ty: u}, nil

	case OpSum:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind != LayView && rt.Kind != LayBuf {
			return layTypedVal{}, bc.errAtExpr(*e, "'.sum' requires a 1D 'View[T, N]' or 'Buf[T, N]' receiver, got '%s'", rt.String())
		}
		el := rt.Elem.Deref()
		if expected != nil {
			if u, uErr := unifyLayTypes(el, *expected); uErr == nil {
				el = u
			}
		}
		if err := bc.verifyAdditiveSumType(el, *e); err != nil {
			return layTypedVal{}, err
		}
		bc.sumElemTypes[e] = el
		return layTypedVal{ty: el}, nil

	case OpReduce2D:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		cv, err := bc.checkExpr(&e.Args[0], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt, ct := rv.ty.Deref(), cv.ty.Deref()
		if (rt.Kind != LayBuf && rt.Kind != LayView) || (ct.Kind != LayBuf && ct.Kind != LayView) {
			return layTypedVal{}, bc.errAtExpr(*e, "'.reduce2d(cols, zero) { ... }' requires 1D Buf/View outer and inner collections, got '%s' and '%s'",
				rt.String(), ct.String())
		}
		var expAcc *LayType
		if expected != nil {
			ed := expected.Deref()
			if ed.Kind == LayBuf && ed.Dim.Equal(rt.Dim) {
				expAcc = ed.Elem
			}
		}
		// Check pair closure FIRST so `zero` (e.g. `Complex(0.0, 0.0)`) inherits `accTy` (`Complex[F64]`) via expected-type inference!
		accTy, err := bc.checkLambdaExpr(&e.Args[2], []LayType{rt.Elem.Deref(), ct.Elem.Deref()}, env, expAcc, true)
		if err != nil {
			return layTypedVal{}, err
		}
		if !accTy.IsMonoidValueType() {
			return layTypedVal{}, bc.errAtExpr(e.Args[2], "'.reduce2d' accumulator must be a scalar or value struct/tuple/Arr over monoid scalar leaves (F32, F64, I32, Bool), got '%s'", accTy.String())
		}
		zv, err := bc.checkExpr(&e.Args[1], env, &accTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		uAcc, err := unifyLayTypes(accTy, zv.ty)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'.reduce2d' zero value '%s' does not match closure return type '%s' (%v)",
				zv.ty.String(), accTy.String(), err)
		}
		return layTypedVal{ty: LayType{Kind: LayBuf, Elem: &uAcc, Dim: rt.Dim}}, nil

	case OpTabulate2D:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		cv, err := bc.checkExpr(&e.Args[0], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt, ct := rv.ty.Deref(), cv.ty.Deref()
		if (rt.Kind != LayBuf && rt.Kind != LayView) || (ct.Kind != LayBuf && ct.Kind != LayView) {
			return layTypedVal{}, bc.errAtExpr(*e, "'.tabulate2d(cols) { ... }' requires 1D Buf/View row and column collections, got '%s' and '%s'",
				rt.String(), ct.String())
		}
		var expElem *LayType
		if expected != nil {
			ed := expected.Deref()
			if ed.Kind == LayBuf2D && ed.Rows.Equal(rt.Dim) && ed.Cols.Equal(ct.Dim) {
				expElem = ed.Elem
			}
		}
		outEl, err := bc.checkLambdaExpr(&e.Args[1], []LayType{rt.Elem.Deref(), ct.Elem.Deref()}, env, expElem, true)
		if err != nil {
			return layTypedVal{}, err
		}
		if !outEl.IsValueType() {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'.tabulate2d' closure must return a per-thread value type, got '%s'", outEl.String())
		}
		return layTypedVal{ty: LayType{Kind: LayBuf2D, Elem: &outEl, Rows: rt.Dim, Cols: ct.Dim}}, nil

	case OpScatterAdd:
		dv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		sv, err := bc.checkExpr(&e.Args[0], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		dt, st := dv.ty.Deref(), sv.ty.Deref()
		if dt.Kind != LayBuf {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'.scatterAdd' destination must be a 'Buf[C, N]', got '%s'", dt.String())
		}
		cTy := dt.Elem.Deref()
		if !cTy.HasOnlyFloatLeaves() {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'.scatterAdd' destination element '%s' must have float-only leaves", cTy.String())
		}
		if st.Kind != LayBuf && st.Kind != LayView {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'.scatterAdd' source must be a 1D 'Buf[A, M]' or 'View[A, M]', got '%s'", st.String())
		}
		outFn, err := bc.checkLambdaExpr(&e.Args[1], []LayType{st.Elem.Deref()}, env, nil, true)
		if err != nil {
			return layTypedVal{}, err
		}
		outFn = outFn.Deref()
		wantPair := LayType{Kind: LayTuple, Elems: []LayType{{Kind: LayI32}, cTy}}
		if outFn.Kind == LayArr {
			if _, err := unifyLayTypes(*outFn.Elem, wantPair); err != nil {
				return layTypedVal{}, bc.errAtExpr(e.Args[1], "'.scatterAdd' closure must return '(I32, %s)' or 'Arr[(I32, %s), K]', got '%s'",
					cTy.String(), cTy.String(), outFn.String())
			}
		} else {
			if _, err := unifyLayTypes(outFn, wantPair); err != nil {
				return layTypedVal{}, bc.errAtExpr(e.Args[1], "'.scatterAdd' closure must return '(I32, %s)' or 'Arr[(I32, %s), K]', got '%s'",
					cTy.String(), cTy.String(), outFn.String())
			}
		}
		return layTypedVal{ty: dt}, nil

	case OpSolves:
		xv, err := bc.checkExpr(e.Receiver, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		xt := xv.ty.Deref()
		leafCnt, leafPrec, ok := countPureFloatLeaves(xt)
		if !ok || leafCnt < 1 || leafCnt > 4 {
			return layTypedVal{}, bc.errAtExpr(*e, "'.solves(resTol) { s => ... }' requires receiver with 1..4 pure-float leaves of uniform precision, got '%s'", xt.String())
		}
		tv, err := bc.checkExpr(&e.Args[0], env, &leafPrec, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(tv.ty, leafPrec); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'.solves' resTol must match receiver float precision '%s', got '%s'", leafPrec.String(), tv.ty.String())
		}
		bc.maybeRecordSubULPSolves(e, tv.subULPLit, leafPrec, false, *e)
		rTy, err := bc.checkLambdaExpr(&e.Args[1], []LayType{xt}, env, &xt, true)
		if err != nil {
			return layTypedVal{}, err
		}
		u, err := unifyLayTypes(xt, rTy)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'.solves' residual closure return type '%s' must match state type '%s'", rTy.String(), xt.String())
		}
		return layTypedVal{ty: u}, nil

	case OpLuSolve:
		av, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		bv, err := bc.checkExpr(&e.Args[0], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		at, bt := av.ty.Deref(), bv.ty.Deref()
		if at.Kind != LayBuf2D || at.Elem.Deref().Kind != LayF64 || !at.Rows.Equal(at.Cols) {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'Solver.luSolve(aMat, rhs)' requires square 'Buf2D[F64, N, N]', got '%s'", at.String())
		}
		f64Ty := LayType{Kind: LayF64}
		wantRhs := LayType{Kind: LayBuf, Elem: &f64Ty, Dim: at.Rows}
		if _, err := unifyLayTypes(bt, wantRhs); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'Solver.luSolve(aMat, rhs)' requires rhs '%s', got '%s'", wantRhs.String(), bt.String())
		}
		return layTypedVal{ty: wantRhs}, nil

	case OpLuFactor:
		av, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		at := av.ty.Deref()
		if at.Kind != LayBuf2D || at.Elem.Deref().Kind != LayF64 || !at.Rows.Equal(at.Cols) {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'Solver.luFactor(aMat)' requires square 'Buf2D[F64, N, N]', got '%s'", at.String())
		}
		i32Ty := LayType{Kind: LayI32}
		pivTy := LayType{Kind: LayBuf, Elem: &i32Ty, Dim: at.Rows}
		return layTypedVal{ty: LayType{Kind: LayTuple, Elems: []LayType{at, pivTy}}}, nil

	case OpLuSolveFactored:
		luv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		pivv, err := bc.checkExpr(&e.Args[0], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		bv, err := bc.checkExpr(&e.Args[1], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		trv, err := bc.checkExpr(&e.Args[2], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		lut, pivt, bt, trt := luv.ty.Deref(), pivv.ty.Deref(), bv.ty.Deref(), trv.ty.Deref()
		if lut.Kind != LayBuf2D || lut.Elem.Deref().Kind != LayF64 || !lut.Rows.Equal(lut.Cols) {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'Solver.luSolveFactored' requires square 'Buf2D[F64, N, N]', got '%s'", lut.String())
		}
		i32Ty := LayType{Kind: LayI32}
		wantPiv := LayType{Kind: LayBuf, Elem: &i32Ty, Dim: lut.Rows}
		if _, err := unifyLayTypes(pivt, wantPiv); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'Solver.luSolveFactored' requires piv '%s', got '%s'", wantPiv.String(), pivt.String())
		}
		f64Ty := LayType{Kind: LayF64}
		wantRhs := LayType{Kind: LayBuf, Elem: &f64Ty, Dim: lut.Rows}
		if _, err := unifyLayTypes(bt, wantRhs); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'Solver.luSolveFactored' requires rhs '%s', got '%s'", wantRhs.String(), bt.String())
		}
		if trt.Kind != LayBool {
			return layTypedVal{}, bc.errAtExpr(e.Args[2], "'Solver.luSolveFactored' requires Bool transpose flag, got '%s'", trt.String())
		}
		return layTypedVal{ty: wantRhs}, nil

	case OpPcg, OpBicgstab:
		sName := "Solver.pcg"
		if op == OpBicgstab {
			sName = "Solver.bicgstab"
		}
		rhsv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rhsv.ty.Deref()
		if rt.Kind != LayBuf || !rt.Elem.IsFloatScalar() {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'%s' rhs must be 'Buf[F32, N]' or 'Buf[F64, N]', got '%s'", sName, rt.String())
		}
		x0v, err := bc.checkExpr(&e.Args[0], env, &rt, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		bufTy, err := unifyLayTypes(rt, x0v.ty)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'%s' x0 '%s' must match rhs '%s'", sName, x0v.ty.String(), rt.String())
		}
		f64Ty := LayType{Kind: LayF64}
		i32Ty := LayType{Kind: LayI32}
		tolV, err := bc.checkExpr(&e.Args[1], env, &f64Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(tolV.ty, f64Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'%s' tol must have type F64, got '%s'", sName, tolV.ty.String())
		}
		maxV, err := bc.checkExpr(&e.Args[2], env, &i32Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(maxV.ty, i32Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[2], "'%s' maxIters must have type I32, got '%s'", sName, maxV.ty.String())
		}
		for idx, label := range []string{"operator", "precond"} {
			fnOut, err := bc.checkLambdaExpr(&e.Args[3+idx], []LayType{bufTy}, env, &bufTy, false)
			if err != nil {
				return layTypedVal{}, err
			}
			if _, err := unifyLayTypes(fnOut, bufTy); err != nil {
				return layTypedVal{}, bc.errAtExpr(e.Args[3+idx], "'%s' %s must have signature '%s => %s', got return '%s'",
					sName, label, bufTy.String(), bufTy.String(), fnOut.String())
			}
		}
		return layTypedVal{ty: bufTy}, nil

	case OpConverge:
		x0v, err := bc.checkExpr(e.Receiver, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		xt := x0v.ty.Deref()
		if xt.HasView() {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'Solver.converge' state cannot be an unmaterialized 'View' ('%s')", xt.String())
		}
		f64Ty := LayType{Kind: LayF64}
		i32Ty := LayType{Kind: LayI32}
		tolV, err := bc.checkExpr(&e.Args[0], env, &f64Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(tolV.ty, f64Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'Solver.converge' tol must have type F64, got '%s'", tolV.ty.String())
		}
		maxV, err := bc.checkExpr(&e.Args[1], env, &i32Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(maxV.ty, i32Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'Solver.converge' maxIters must have type I32, got '%s'", maxV.ty.String())
		}
		wantStep := LayType{Kind: LayTuple, Elems: []LayType{xt, f64Ty}}
		stepOut, err := bc.checkLambdaExpr(&e.Args[2], []LayType{xt}, env, &wantStep, false)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(stepOut, wantStep); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[2], "'Solver.converge' step closure must return '(%s, F64)', got '%s'", xt.String(), stepOut.String())
		}
		return layTypedVal{ty: xt}, nil

	case OpLaySolves:
		xv, err := bc.checkExpr(e.Receiver, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		xt := xv.ty.Deref()
		if xt.HasView() {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'Solver.solves' state cannot be an unmaterialized 'View' ('%s')", xt.String())
		}
		if !layTypeIsPureFloatSolvesState(xt) {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'Solver.solves' state must have pure-float leaves (buffers, tuples, scalars, or containers without I32/Bool fields), got '%s'", xt.String())
		}
		f64Ty := LayType{Kind: LayF64}
		i32Ty := LayType{Kind: LayI32}
		tolV, err := bc.checkExpr(&e.Args[0], env, &f64Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(tolV.ty, f64Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'Solver.solves' resTol must have type F64, got '%s'", tolV.ty.String())
		}
		maxV, err := bc.checkExpr(&e.Args[1], env, &i32Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(maxV.ty, i32Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'Solver.solves' maxIters must have type I32, got '%s'", maxV.ty.String())
		}
		resOut, err := bc.checkLambdaExpr(&e.Args[2], []LayType{xt}, env, &xt, false)
		if err != nil {
			return layTypedVal{}, err
		}
		u, err := unifyLayTypes(resOut, xt)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[2], "'Solver.solves' residual closure must return '%s', got '%s'", xt.String(), resOut.String())
		}
		return layTypedVal{ty: u}, nil

	case OpLayLoop:
		s0v, err := bc.checkExpr(e.Receiver, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		st := s0v.ty.Deref()
		if st.HasView() {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'Solver.loop' state cannot be an unmaterialized 'View' ('%s')", st.String())
		}
		i32Ty := LayType{Kind: LayI32}
		stepsV, err := bc.checkExpr(&e.Args[0], env, &i32Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(stepsV.ty, i32Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'Solver.loop' steps must have type I32, got '%s'", stepsV.ty.String())
		}
		cpV, err := bc.checkExpr(&e.Args[1], env, &i32Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if cpV.constInt == nil || *cpV.constInt < 1 {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'Solver.loop' checkpoints must be a compile-time integer literal >= 1")
		}
		lam := &e.Args[2]
		if lam.Kind != ExprBlock || lam.BlockBody == nil {
			return layTypedVal{}, bc.errAtExpr(*lam, "expected lambda block '{ st => ... }' or '{ (st, k) => ... }'")
		}
		var paramTys []LayType
		switch len(lam.BlockPars) {
		case 1:
			paramTys = []LayType{st}
		case 2:
			paramTys = []LayType{st, i32Ty}
		default:
			return layTypedVal{}, bc.errAtExpr(*lam, "'Solver.loop' step closure expects 1 parameter '{ st => ... }' or 2 parameters '{ (st, k) => ... }', got %d", len(lam.BlockPars))
		}
		stepOut, err := bc.checkLambdaExpr(lam, paramTys, env, &st, false)
		if err != nil {
			return layTypedVal{}, err
		}
		u, err := unifyLayTypes(stepOut, st)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(*lam, "'Solver.loop' step closure must return '%s', got '%s'", st.String(), stepOut.String())
		}
		return layTypedVal{ty: u}, nil

	case OpEvolve, OpEvolveCheckpointed:
		var s0Exp *LayType
		if op == OpEvolve {
			s0Exp = expected
		}
		s0v, err := bc.checkExpr(e.Receiver, env, s0Exp, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		st := s0v.ty.Deref()
		if st.HasView() {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'%s' state cannot be an unmaterialized 'View' ('%s')", op.Format(DialectScala), st.String())
		}
		i32Ty := LayType{Kind: LayI32}
		stepsV, err := bc.checkExpr(&e.Args[0], env, &i32Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(stepsV.ty, i32Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'%s' steps must have type I32, got '%s'", op.Format(DialectScala), stepsV.ty.String())
		}
		cpV, err := bc.checkExpr(&e.Args[1], env, &i32Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if cpV.constInt == nil || *cpV.constInt < 1 {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'%s' checkpoints must be a compile-time integer literal >= 1", op.Format(DialectScala))
		}
		stepOut, err := bc.checkLambdaExpr(&e.Args[2], []LayType{st}, env, &st, false)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(stepOut, st); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[2], "'%s' step closure must return '%s', got '%s'", op.Format(DialectScala), st.String(), stepOut.String())
		}
		if op == OpEvolve {
			return layTypedVal{ty: st}, nil
		}
		cDim := LayDimArg{IntVal: int(*cpV.constInt)}
		var ancTys []LayType
		var collectAnc func(t LayType)
		collectAnc = func(t LayType) {
			t = t.Deref()
			if t.Kind == LayTuple && !t.IsValueType() {
				for _, el := range t.Elems {
					collectAnc(el)
				}
				return
			}
			if t.Kind == LayContainer {
				for _, f := range t.Fields {
					collectAnc(f.Type)
				}
				return
			}
			if t.Kind == LayBuf {
				el := t.Elem.Deref()
				ancTys = append(ancTys, LayType{Kind: LayBuf2D, Elem: &el, Rows: cDim, Cols: t.Dim})
				return
			}
			if t.Kind == LayBuf2D {
				el := t.Elem.Deref()
				// Flat 1D length for a 2D state slot uses a symbolic product dim string when non-concrete.
				var flatDim LayDimArg
				if t.Rows.IntVal > 0 && t.Cols.IntVal > 0 {
					flatDim = LayDimArg{IntVal: t.Rows.IntVal * t.Cols.IntVal}
				} else {
					flatDim = LayDimArg{Sym: t.Rows.String() + "*" + t.Cols.String()}
				}
				ancTys = append(ancTys, LayType{Kind: LayBuf2D, Elem: &el, Rows: cDim, Cols: flatDim})
				return
			}
			ancTys = append(ancTys, LayType{Kind: LayBuf, Elem: &t, Dim: cDim})
		}
		collectAnc(st)
		if len(ancTys) == 0 {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'Solver.evolveCheckpointed' state '%s' must contain at least one leaf", st.String())
		}
		var ancRet LayType
		if len(ancTys) == 1 {
			ancRet = ancTys[0]
		} else {
			cur := ancTys[len(ancTys)-1]
			for i := len(ancTys) - 2; i >= 0; i-- {
				cur = LayType{Kind: LayTuple, Elems: []LayType{ancTys[i], cur}}
			}
			ancRet = cur
		}
		return layTypedVal{ty: LayType{Kind: LayTuple, Elems: []LayType{st, ancRet}}}, nil

	case OpEvolveBwd:
		ancV, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		dOutV, err := bc.checkExpr(&e.Args[0], env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		i32Ty := LayType{Kind: LayI32}
		stepsV, err := bc.checkExpr(&e.Args[1], env, &i32Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(stepsV.ty, i32Ty); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[1], "'Solver.evolveBwd' steps must have type I32, got '%s'", stepsV.ty.String())
		}
		cpV, err := bc.checkExpr(&e.Args[2], env, &i32Ty, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if cpV.constInt == nil || *cpV.constInt < 1 {
			return layTypedVal{}, bc.errAtExpr(e.Args[2], "'Solver.evolveBwd' checkpoints must be a compile-time integer literal >= 1")
		}
		cDim := LayDimArg{IntVal: int(*cpV.constInt)}
		ancIdx := 0
		var mapAncType func(a LayType) (LayType, error)
		mapAncType = func(a LayType) (LayType, error) {
			a = a.Deref()
			switch a.Kind {
			case LayTuple:
				els := make([]LayType, len(a.Elems))
				for i, el := range a.Elems {
					mapped, err := mapAncType(el)
					if err != nil {
						return LayType{}, err
					}
					els[i] = mapped
				}
				return LayType{Kind: LayTuple, Elems: els}, nil
			case LayBuf2D:
				idx := ancIdx
				ancIdx++
				if !a.Rows.Equal(cDim) {
					return LayType{}, bc.errAtExpr(*e.Receiver, "'Solver.evolveBwd' anchor %d rows must match checkpoints %d, got '%s'", idx, *cpV.constInt, a.String())
				}
				el := a.Elem.Deref()
				return LayType{Kind: LayBuf, Elem: &el, Dim: a.Cols}, nil
			case LayBuf:
				idx := ancIdx
				ancIdx++
				if !a.Dim.Equal(cDim) {
					return LayType{}, bc.errAtExpr(*e.Receiver, "'Solver.evolveBwd' host anchor %d length must match checkpoints %d, got '%s'", idx, *cpV.constInt, a.String())
				}
				return a.Elem.Deref(), nil
			default:
				return LayType{}, bc.errAtExpr(*e.Receiver, "'Solver.evolveBwd' anchor %d must be Buf2D[T, C, N] or Buf[T, C], got '%s'", ancIdx, a.String())
			}
		}
		flatSTy, err := mapAncType(ancV.ty)
		if err != nil {
			return layTypedVal{}, err
		}
		fwdOut, err := bc.checkLambdaExpr(&e.Args[3], []LayType{flatSTy}, env, &flatSTy, false)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(fwdOut, flatSTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[3], "'Solver.evolveBwd' stepFwd must return '%s', got '%s'", flatSTy.String(), fwdOut.String())
		}
		dOutTy := dOutV.ty.Deref()
		bwdOut, err := bc.checkLambdaExpr(&e.Args[4], []LayType{flatSTy, dOutTy}, env, nil, false)
		if err != nil {
			return layTypedVal{}, err
		}
		bwdOut = bwdOut.Deref()
		if bwdOut.Kind != LayTuple || len(bwdOut.Elems) != 2 {
			return layTypedVal{}, bc.errAtExpr(e.Args[4], "'Solver.evolveBwd' stepBwd must return '(dS, dOuter)', got '%s'", bwdOut.String())
		}
		if _, err := unifyLayTypes(bwdOut.Elems[0], dOutTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[4], "'Solver.evolveBwd' stepBwd dS '%s' must match dOut '%s'", bwdOut.Elems[0].String(), dOutTy.String())
		}
		return layTypedVal{ty: LayType{Kind: LayTuple, Elems: []LayType{dOutTy, bwdOut.Elems[1].Deref()}}}, nil

	case OpToF32, OpToF64:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		target := LayType{Kind: LayF32}
		if op == OpToF64 {
			target = LayType{Kind: LayF64}
		}
		outTy, err := castLayTypePrecision(rv.ty, target)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(*e, "%s", err.Error())
		}
		bc.castResultTypes[e] = outTy
		return layTypedVal{ty: outTy}, nil

	case OpToI32, OpFloorI32:
		rv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		mName := strings.TrimPrefix(op.Format(DialectScala), ".")
		if rt.Kind == LayStruct || rt.Kind == LayContainer {
			base := Expr{Kind: ExprSend, Receiver: e.Receiver, Selector: mName, File: e.File, Line: e.Line, Col: e.Col}
			return bc.checkMemberMethodOrFieldWithRecv(e, base, rv, nil, env, expected, inClosure)
		}
		if !rt.IsFloatScalar() && rt.Kind != LayI32 {
			return layTypedVal{}, bc.errAtExpr(*e, "'%s' expects a float or I32 scalar, got '%s'", op.Format(DialectScala), rt.String())
		}
		return layTypedVal{ty: LayType{Kind: LayI32}}, nil

	case OpSin, OpCos, OpExp, OpSqrt, OpLn, OpRsqrt:
		rv, err := bc.checkExpr(e.Receiver, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		// Check if `rt` is a `case class` or type defining an overloaded `.exp` / `.sin` / `.cos` / `.sqrt` / `.ln` / `.rsqrt` (e.g. `Complex.exp`!):
		mName := strings.TrimPrefix(op.Format(DialectScala), ".")
		if rt.Kind == LayStruct || rt.Kind == LayContainer {
			base := Expr{Kind: ExprSend, Receiver: e.Receiver, Selector: mName, File: e.File, Line: e.Line, Col: e.Col}
			return bc.checkMemberMethodOrFieldWithRecv(e, base, rv, nil, env, expected, inClosure)
		}
		if !rt.IsFloatScalar() {
			return layTypedVal{}, bc.errAtExpr(*e, "'%s' expects a float scalar (F32, F64, or T: Float), got '%s'", op.Format(DialectScala), rt.String())
		}
		return layTypedVal{ty: rt}, nil

	case OpAtan2:
		rv, err := bc.checkExpr(e.Receiver, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind == LayStruct || rt.Kind == LayContainer {
			base := Expr{
				Kind:          ExprSend,
				Receiver:      e.Receiver,
				Selector:      "atan2",
				Args:          e.Args,
				ArgNames:      e.ArgNames,
				NamedArgCount: e.NamedArgCount,
				File:          e.File,
				Line:          e.Line,
				Col:           e.Col,
			}
			return bc.checkMemberMethodOrFieldWithRecv(e, base, rv, nil, env, expected, inClosure)
		}
		if len(e.ArgNames) > 0 && e.ArgNames[0] != "" && e.ArgNames[0] != "x" {
			return layTypedVal{}, bc.errAtExpr(*e, "'atan2' unknown named argument %q (expected 'x')", e.ArgNames[0])
		}
		if !rt.IsFloatScalar() {
			return layTypedVal{}, bc.errAtExpr(*e, "'atan2' expects float scalars (F32, F64, or T: Float), got receiver '%s'", rt.String())
		}
		expArg := rt
		av, err := bc.checkExpr(&e.Args[0], env, &expArg, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		at := av.ty.Deref()
		if !at.IsFloatScalar() {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'atan2' expects float scalars (F32, F64, or T: Float), got argument '%s'", at.String())
		}
		u, err := unifyLayTypes(rt, at)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(*e, "in 'atan2': %v", err)
		}
		return layTypedVal{ty: u}, nil

	case OpNeg:
		rv, err := bc.checkExpr(e.Receiver, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if rt.Kind == LayStruct || rt.Kind == LayContainer {
			base := Expr{Kind: ExprSend, Receiver: e.Receiver, Selector: "unary_-", File: e.File, Line: e.Line, Col: e.Col}
			return bc.checkMemberMethodOrFieldWithRecv(e, base, rv, nil, env, expected, inClosure)
		}
		if rt.Kind == LayI32 || rt.IsFloatScalar() {
			return layTypedVal{ty: rt}, nil
		}
		return layTypedVal{}, bc.errAtExpr(*e, "unary '-' expects numeric scalar or case class defining 'def unary_-', got '%s'", rt.String())

	case OpNot:
		boolTy := LayType{Kind: LayBool}
		rv, err := bc.checkExpr(e.Receiver, env, &boolTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(rv.ty, boolTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(*e, "unary '!' expects Bool, got '%s'", rv.ty.String())
		}
		return layTypedVal{ty: boolTy}, nil

	case OpAnd, OpOr:
		boolTy := LayType{Kind: LayBool}
		lv, err := bc.checkExpr(e.Receiver, env, &boolTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rv, err := bc.checkExpr(&e.Args[0], env, &boolTy, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if _, err := unifyLayTypes(lv.ty, boolTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(*e.Receiver, "'%s' left operand must have type Bool, got '%s'", op.Format(DialectScala), lv.ty.String())
		}
		if _, err := unifyLayTypes(rv.ty, boolTy); err != nil {
			return layTypedVal{}, bc.errAtExpr(e.Args[0], "'%s' right operand must have type Bool, got '%s'", op.Format(DialectScala), rv.ty.String())
		}
		return layTypedVal{ty: boolTy}, nil

	case OpAdd, OpSub, OpMul, OpDiv, OpMod:
		lv, err := bc.checkExpr(e.Receiver, env, expected, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		lt := lv.ty.Deref()
		// Nominal operator overload on `case class` (`Complex + Complex`, `Vec3 * 0.5`):
		if lt.Kind == LayStruct || lt.Kind == LayContainer {
			opSym := op.Format(DialectScala)
			base := Expr{Kind: ExprSend, Receiver: e.Receiver, Selector: opSym, IsBinary: true, Args: e.Args, File: e.File, Line: e.Line, Col: e.Col}
			return bc.checkMemberMethodOrFieldWithRecv(e, base, lv, nil, env, expected, inClosure)
		}
		var rhsExp *LayType
		if lt.IsFloatScalar() {
			rhsExp = &lt
		} else if expected != nil && expected.IsFloatScalar() {
			rhsExp = expected
		}
		rv, err := bc.checkExpr(&e.Args[0], env, rhsExp, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		if (lt.Kind == LayI32 || lt.IsFloatScalar()) && rt.Kind == LayStruct {
			opSym := op.Format(DialectScala)
			return layTypedVal{}, bc.errAtExpr(*e, "scalar '%s.%s' expects a scalar operand, got '%s'; write scalar scaling with the case class on the left (e.g. 'v %s s')",
				lt.String(), opSym, rt.String(), opSym)
		}
		if lt.Kind == LayView || lt.Kind == LayBuf || lt.Kind == LayBuf2D ||
			rt.Kind == LayView || rt.Kind == LayBuf || rt.Kind == LayBuf2D {
			return layTypedVal{}, bc.errAtExpr(*e, "direct elementwise '%s' on '%s' and '%s' is disallowed so temporary buffers are never hidden; fuse math inside '.map { ... }'",
				op.Format(DialectScala), lt.String(), rt.String())
		}
		resTy, err := unifyBinaryNumericOp(op, lt, rt)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(*e, "%s", err.Error())
		}
		return layTypedVal{ty: resTy}, nil

	case OpLt, OpLe, OpGt, OpGe:
		lv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		lt := lv.ty.Deref()
		if lt.Kind == LayStruct || lt.Kind == LayContainer {
			opSym := op.Format(DialectScala)
			base := Expr{Kind: ExprSend, Receiver: e.Receiver, Selector: opSym, IsBinary: true, Args: e.Args, File: e.File, Line: e.Line, Col: e.Col}
			return bc.checkMemberMethodOrFieldWithRecv(e, base, lv, nil, env, expected, inClosure)
		}
		var rhsExp *LayType
		if lt.IsFloatScalar() {
			rhsExp = &lt
		}
		rv, err := bc.checkExpr(&e.Args[0], env, rhsExp, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		rt := rv.ty.Deref()
		numTy, err := unifyBinaryNumericOp(OpAdd, lt, rt)
		if err != nil {
			return layTypedVal{}, bc.errAtExpr(*e, "in '%s': %s", op.Format(DialectScala), err.Error())
		}
		bc.maybeRecordSubULPComparison(e, op, lv.subULPLit, rv.subULPLit, numTy, false, *e)
		return layTypedVal{ty: LayType{Kind: LayBool}}, nil

	case OpEq, OpNe:
		lv, err := bc.checkExpr(e.Receiver, env, nil, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		lt := lv.ty.Deref()
		opSym := op.Format(DialectScala)
		if lt.Kind == LayStruct {
			// Check custom `def ==` / `def !=` first; otherwise structural leafwise equality (§3.3 line 182)!
			if _, hasLay := bc.chk.layInstMethods[lt.StructName+">>"+opSym]; hasLay {
				base := Expr{Kind: ExprSend, Receiver: e.Receiver, Selector: opSym, IsBinary: true, Args: e.Args, File: e.File, Line: e.Line, Col: e.Col}
				return bc.checkMemberMethodOrFieldWithRecv(e, base, lv, nil, env, expected, inClosure)
			}
			if _, hasLam := bc.chk.lamInstMethods[lt.StructName+">>"+opSym]; hasLam {
				base := Expr{Kind: ExprSend, Receiver: e.Receiver, Selector: opSym, IsBinary: true, Args: e.Args, File: e.File, Line: e.Line, Col: e.Col}
				return bc.checkMemberMethodOrFieldWithRecv(e, base, lv, nil, env, expected, inClosure)
			}
		}
		rv, err := bc.checkExpr(&e.Args[0], env, &lt, inClosure)
		if err != nil {
			return layTypedVal{}, err
		}
		if err := verifyStructuralEqualityTypes(lt, rv.ty.Deref()); err != nil {
			return layTypedVal{}, bc.errAtExpr(*e, "in '%s': %s", opSym, err.Error())
		}
		return layTypedVal{ty: LayType{Kind: LayBool}}, nil
	}

	return layTypedVal{}, bc.errAtExpr(*e, "unsupported .lay operation %q", op.Format(DialectScala))
}

