package lam

import (
	"fmt"
	"sort"
	"strconv"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func init() {
	ast.RegisterScalaGradSynthesizer(SynthesizeScalaCorpusGrads)
}

// =============================================================================
// Step 3c: In-Memory `@grad` Synthesis for Scala `.lam` / `.lay` (`docs/language.md` §7)
// =============================================================================

// SynthesizeScalaCorpusGrads synthesizes `Tape`, `fwd`, `bwd`, and `vjp` declarations in memory
// in bottom-up call-DAG order for every `@grad` specification in a Scala `.lay` `Corpus`.
func SynthesizeScalaCorpusGrads(c *ast.Corpus) error {
	if c == nil || c.Dialect != ast.DialectScala || len(c.ScalaGradSpecs) == 0 {
		return nil
	}
	InitLamPrimitives()

	anyWork := false
	for i := range c.ScalaGradSpecs {
		spec := &c.ScalaGradSpecs[i]
		if spec.Synthesized {
			continue
		}
		anyWork = true
		if spec.IsCustom {
			spec.Synthesized = true
			continue
		}
		stripAstOnlyGradStubs(c, spec)
		if !spec.IsStage {
			if err := synthesizeOneScalaScalarGrad(c, spec); err != nil {
				return err
			}
		} else {
			if err := synthesizeOneScalaStageGrad(c, spec); err != nil {
				return err
			}
		}
		spec.Synthesized = true
	}
	if anyWork {
		if err := c.ValidateAndSortDAG(); err != nil {
			return err
		}
	}
	return nil
}

func stripAstOnlyGradStubs(c *ast.Corpus, spec *ast.ScalaGradSpec) {
	keptShapes := c.Shapes[:0]
	for _, sd := range c.Shapes {
		if sd.Name == spec.TapeShapeName && sd.IsSynthesized {
			continue
		}
		keptShapes = append(keptShapes, sd)
	}
	c.Shapes = keptShapes

	keptMethods := c.Methods[:0]
	for _, md := range c.Methods {
		if !md.IsInstance && md.Module == spec.Module && md.IsSynthesized &&
			(md.Selector == spec.FwdMethodSel || md.Selector == spec.BwdMethodSel || md.Selector == spec.VJPMethodSel) {
			continue
		}
		keptMethods = append(keptMethods, md)
	}
	c.Methods = keptMethods
}

// =============================================================================
// Internal `.lam` `CotShape(T)` <-> Scala `.lay` `Cot(T)` (`Struct.Cot`) Projection & Embedding
// =============================================================================

func projectInternalCotToScalaCotExpr(g *astGen, expr ast.Expr, internalCotSh, scalaCotSh Shape) ast.Expr {
	internalCotSh = DefaultConcreteShape(internalCotSh)
	scalaCotSh = DefaultConcreteShape(scalaCotSh)
	if internalCotSh.Equal(scalaCotSh) {
		return expr
	}
	if scalaCotSh.Kind == KindZeroCot || internalCotSh.Kind == KindZeroCot {
		return astZeroCot()
	}
	switch scalaCotSh.Kind {
	case KindPair:
		if internalCotSh.Kind == KindPair {
			inChildren := TupleChildShapes(internalCotSh)
			scChildren := TupleChildShapes(scalaCotSh)
			if len(inChildren) == len(scChildren) {
				parts := g.unpackTuple(g.bind("pc", expr), len(inChildren))
				out := make([]ast.Expr, len(inChildren))
				for i := range inChildren {
					out[i] = projectInternalCotToScalaCotExpr(g, parts[i], inChildren[i], scChildren[i])
				}
				return astMakeTuple(out)
			}
		}
	case KindArray:
		if internalCotSh.Kind == KindArray {
			pe := g.freshParam("pce")
			sg := g.subGen()
			el := projectInternalCotToScalaCotExpr(sg, astIdent(pe), *internalCotSh.Elem, *scalaCotSh.Elem)
			return g.prim(ast.OpMap, expr, astBlock([]string{pe}, sg.finish(el)))
		}
	case KindShape:
		if internalCotSh.Kind == KindShape {
			v := g.bind("pcs", expr)
			fields := make([]ast.Expr, len(scalaCotSh.SlotShapes))
			for i, sl := range scalaCotSh.SlotShapes {
				sn := scalaCotSh.SlotNames[i]
				pIdx := internalCotSh.SlotIndex(sn)
				if pIdx < 0 {
					fields[i] = astZeroCot()
					continue
				}
				fields[i] = projectInternalCotToScalaCotExpr(g, astSlotRead(v, sn), internalCotSh.SlotShapes[pIdx], sl)
			}
			return astShapeCtor(scalaCotSh, fields)
		}
	}
	return expr
}

func embedScalaCotToInternalCotExpr(
	g *astGen,
	expr ast.Expr,
	scalaCotSh, internalCotSh Shape,
	dimWitness map[string]ast.Expr,
) (ast.Expr, error) {
	scalaCotSh = DefaultConcreteShape(scalaCotSh)
	internalCotSh = DefaultConcreteShape(internalCotSh)
	if scalaCotSh.Equal(internalCotSh) {
		return expr, nil
	}
	if internalCotSh.Kind == KindZeroCot {
		return astZeroCot(), nil
	}
	switch internalCotSh.Kind {
	case KindPair:
		if scalaCotSh.Kind == KindPair {
			scChildren := TupleChildShapes(scalaCotSh)
			inChildren := TupleChildShapes(internalCotSh)
			if len(scChildren) == len(inChildren) {
				parts := g.unpackTuple(g.bind("ec", expr), len(inChildren))
				out := make([]ast.Expr, len(inChildren))
				for i := range inChildren {
					el, err := embedScalaCotToInternalCotExpr(g, parts[i], scChildren[i], inChildren[i], dimWitness)
					if err != nil {
						return ast.Expr{}, err
					}
					out[i] = el
				}
				return astMakeTuple(out), nil
			}
		}
	case KindArray:
		if scalaCotSh.Kind == KindArray {
			pe := g.freshParam("ece")
			sg := g.subGen()
			el, err := embedScalaCotToInternalCotExpr(sg, astIdent(pe), *scalaCotSh.Elem, *internalCotSh.Elem, dimWitness)
			if err != nil {
				return ast.Expr{}, err
			}
			return g.prim(ast.OpMap, expr, astBlock([]string{pe}, sg.finish(el))), nil
		}
	case KindShape:
		if scalaCotSh.Kind == KindShape {
			v := g.bind("ecs", expr)
			fields := make([]ast.Expr, len(internalCotSh.SlotShapes))
			for i, sl := range internalCotSh.SlotShapes {
				sn := internalCotSh.SlotNames[i]
				cIdx := scalaCotSh.SlotIndex(sn)
				if cIdx >= 0 {
					fe, err := embedScalaCotToInternalCotExpr(g, astSlotRead(v, sn), scalaCotSh.SlotShapes[cIdx], sl, dimWitness)
					if err != nil {
						return ast.Expr{}, err
					}
					fields[i] = fe
				} else {
					ze, err := buildZeroExpr(g, sl, dimWitness)
					if err != nil {
						return ast.Expr{}, err
					}
					fields[i] = ze
				}
			}
			return astShapeCtor(internalCotSh, fields), nil
		}
	}
	return expr, nil
}

// =============================================================================
// Custom Scalar `grad f` ANF Lowering & Reverse-Sweep Hooks (`grad.go`)
// =============================================================================

func (l *anfLowerer) lowerScalaCustomGradCall(fn *anfFunc, spec ast.ScalaGradSpec, args []anfEnvVal) (anfEnvVal, error) {
	dimPrefix := len(spec.DimParams)
	if len(args) != dimPrefix+len(spec.Params) {
		return anfEnvVal{}, fmt.Errorf("custom grad %s.%s expects %d args, got %d",
			spec.Module, spec.MonoPrimalSel, dimPrefix+len(spec.Params), len(args))
	}
	anon := 0
	outSh, err := resolveTypeExprRec(l.shapes, spec.ReturnType, nil, nil, KindFloat, &anon, true)
	if err != nil {
		return anfEnvVal{}, err
	}
	outSh = DefaultConcreteShape(outSh)

	tapeTy := ast.TypeExpr{Kind: ast.TypeNamed, Name: spec.TapeShapeName}
	tapeSh, err := resolveTypeExprRec(l.shapes, tapeTy, nil, nil, KindFloat, &anon, true)
	if err != nil {
		return anfEnvVal{}, err
	}
	tapeSh = DefaultConcreteShape(tapeSh)

	outScalaCot, err := resolveTypeExprRec(l.shapes, spec.OutCotType, nil, nil, KindFloat, &anon, true)
	if err != nil {
		return anfEnvVal{}, err
	}
	outScalaCot = DefaultConcreteShape(outScalaCot)

	argVars := make([]string, len(args))
	for d := 0; d < dimPrefix; d++ {
		argVars[d] = args[d].varName
	}
	paramScalaCots := make([]Shape, len(spec.Params))
	for i, p := range spec.Params {
		pSh, err := resolveTypeExprRec(l.shapes, p.Type, nil, nil, KindFloat, &anon, true)
		if err != nil {
			return anfEnvVal{}, err
		}
		pSh = DefaultConcreteShape(pSh)
		coerced, err := l.coerceANFVal(fn, args[dimPrefix+i], pSh)
		if err != nil {
			return anfEnvVal{}, err
		}
		argVars[dimPrefix+i] = coerced.varName
		if spec.ParamActive[i] {
			cSh, err := resolveTypeExprRec(l.shapes, spec.ParamCotTypes[i], nil, nil, KindFloat, &anon, true)
			if err != nil {
				return anfEnvVal{}, err
			}
			paramScalaCots[i] = DefaultConcreteShape(cSh)
		} else {
			paramScalaCots[i] = ScalarShape(KindZeroCot)
		}
	}

	cg := &scalaCustomGradCall{
		spec:           spec,
		tapeShape:      tapeSh,
		outScalaCot:    outScalaCot,
		paramScalaCots: paramScalaCots,
	}
	return l.emitStmt(fn, "cg", outSh, nil, anfStmt{
		Op:         opCustomGrad,
		Args:       argVars,
		CustomGrad: cg,
	}), nil
}

func emitScalaCustomGradBwd(
	g *astGen,
	fn *anfFunc,
	st anfStmt,
	tapeExprs []ast.Expr,
	tapeStart int,
	dv ast.Expr,
	dstInternalCotSh Shape,
	act map[string]bool,
	emitAdd func(string, ast.Expr),
) error {
	cg := st.CustomGrad
	spec := cg.spec
	dimPrefix := len(spec.DimParams)

	dOutScala := projectInternalCotToScalaCotExpr(g, dv, dstInternalCotSh, cg.outScalaCot)

	bwdArgs := make([]ast.Expr, 0, dimPrefix+2)
	for d := 0; d < dimPrefix; d++ {
		bwdArgs = append(bwdArgs, tapeExprs[tapeStart+1+d])
	}
	bwdArgs = append(bwdArgs, tapeExprs[tapeStart], dOutScala)

	r := astIdent(spec.Module)
	gradVal := g.bind("cgr", ast.Expr{
		Kind:         ast.ExprSend,
		Receiver:     &r,
		Selector:     spec.BwdMethodSel,
		Args:         bwdArgs,
		SendKind:     ast.SendModuleMethod,
		TargetModule: spec.Module,
	})

	for j, p := range spec.Params {
		if !spec.ParamActive[j] {
			continue
		}
		argVar := st.Args[dimPrefix+j]
		if !act[argVar] {
			continue
		}
		internalArgCot := CotShape(fn.VarShapes[argVar])
		if internalArgCot.Kind == KindZeroCot {
			continue
		}
		slotVal := astSlotRead(gradVal, p.Name)
		embedded, err := embedScalaCotToInternalCotExpr(g, slotVal, cg.paramScalaCots[j], internalArgCot, nil)
		if err != nil {
			return err
		}
		emitAdd(argVar, embedded)
	}
	return nil
}

// =============================================================================
// Scalar `@grad` In-Memory Synthesis (`!spec.IsStage && !spec.IsCustom`)
// =============================================================================

func makeScalaModuleDelegateBody(module, methodSel string, dimParams, paramNames []string) ast.Body {
	args := make([]ast.Expr, 0, len(dimParams)+len(paramNames))
	for _, dp := range dimParams {
		args = append(args, astIdent("_dim_"+dp))
	}
	for _, pn := range paramNames {
		args = append(args, astIdent(pn))
	}
	r := astIdent(module)
	return ast.Body{
		Result: ast.Expr{
			Kind:         ast.ExprSend,
			Receiver:     &r,
			Selector:     methodSel,
			Args:         args,
			SendKind:     ast.SendModuleMethod,
			TargetModule: module,
		},
	}
}

func synthesizeOneScalaScalarGrad(c *ast.Corpus, spec *ast.ScalaGradSpec) error {
	shapeMap := c.ShapeMap()
	var primalBody ast.Body
	var importedFrom string
	if !spec.IsRootPkg {
		importedFrom = spec.Package
	}

	if spec.IsKernel {
		found := false
		for _, kd := range c.Kernels {
			if kd.Selector == spec.OrigName {
				primalBody = kd.Body
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("internal error: missing primal kernel %q for @grad synthesis", spec.OrigName)
		}
	} else {
		found := false
		for _, md := range c.Methods {
			if !md.IsInstance && md.Module == spec.Module && md.Selector == spec.MonoPrimalSel {
				primalBody = md.Body
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("internal error: missing primal method '%s.%s' for @grad synthesis", spec.Module, spec.MonoPrimalSel)
		}
	}

	anon := 0
	paramNames := make([]string, len(spec.Params))
	inShapes := make([]Shape, len(spec.Params))
	paramScalaCots := make([]Shape, len(spec.Params))
	for i, p := range spec.Params {
		paramNames[i] = p.Name
		sh, err := resolveTypeExprRec(shapeMap, p.Type, nil, nil, KindFloat, &anon, true)
		if err != nil {
			return err
		}
		inShapes[i] = DefaultConcreteShape(sh)
		if spec.ParamActive[i] {
			cs, err := resolveTypeExprRec(shapeMap, spec.ParamCotTypes[i], nil, nil, KindFloat, &anon, true)
			if err != nil {
				return err
			}
			paramScalaCots[i] = DefaultConcreteShape(cs)
		} else {
			paramScalaCots[i] = ScalarShape(KindZeroCot)
		}
	}

	outSh, err := resolveTypeExprRec(shapeMap, spec.ReturnType, nil, nil, KindFloat, &anon, true)
	if err != nil {
		return err
	}
	outSh = DefaultConcreteShape(outSh)

	outScalaCotSh, err := resolveTypeExprRec(shapeMap, spec.OutCotType, nil, nil, KindFloat, &anon, true)
	if err != nil {
		return err
	}
	outScalaCotSh = DefaultConcreteShape(outScalaCotSh)

	gradSD, okGrad := shapeMap[spec.GradShapeName]
	if !okGrad {
		return fmt.Errorf("internal error: missing Grad shape %q", spec.GradShapeName)
	}
	gradSh, err := resolveTypeExprRec(shapeMap, ast.TypeExpr{Kind: ast.TypeNamed, Name: spec.GradShapeName}, nil, nil, KindFloat, &anon, true)
	if err != nil {
		return err
	}
	gradSh = DefaultConcreteShape(gradSh)

	lowerer := newANFLowerer(c)
	fn, err := lowerer.lowerEntry(primalBody, false, Shape{}, false, paramNames, inShapes, spec.ParamActive, &outSh)
	if err != nil {
		return fmt.Errorf("in '@grad def %s': %w", spec.OrigName, err)
	}
	ad, err := diffANFFunc(fn)
	if err != nil {
		return fmt.Errorf("in '@grad def %s': %w", spec.OrigName, err)
	}

	// 1. Emit concrete `Tape` `ShapeDecl` (`spec.TapeShapeName`):
	var tapeSlots []ast.SlotDecl
	var tapeSlotNames []string
	var tapeSlotShapes []Shape
	var hasTape bool
	if spec.IsRemat {
		// `@grad(remat)`: Tape stores only the primal inputs `(p1, ..., pk)` (`Unit` / `ZeroCot` when `k == 0`).
		hasTape = len(spec.Params) > 0
		if !hasTape {
			tapeSlots = []ast.SlotDecl{{Name: "empty", Type: ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}}}
			tapeSlotNames = []string{"empty"}
			tapeSlotShapes = []Shape{ScalarShape(KindZeroCot)}
		} else {
			for i, p := range spec.Params {
				sn := fmt.Sprintf("s%d", i+1)
				tapeSlots = append(tapeSlots, ast.SlotDecl{Name: sn, Type: p.Type.Clone()})
				tapeSlotNames = append(tapeSlotNames, sn)
				tapeSlotShapes = append(tapeSlotShapes, inShapes[i])
			}
		}
	} else {
		hasTape = len(ad.TapeShapes) > 0
		if !hasTape {
			tapeSlots = []ast.SlotDecl{{Name: "empty", Type: ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}}}
			tapeSlotNames = []string{"empty"}
			tapeSlotShapes = []Shape{ScalarShape(KindZeroCot)}
		} else {
			for i, ts := range ad.TapeShapes {
				cts := DefaultConcreteShape(ts)
				sn := fmt.Sprintf("s%d", i+1)
				tapeSlots = append(tapeSlots, ast.SlotDecl{Name: sn, Type: ShapeToTypeExprWithMap(shapeMap, cts)})
				tapeSlotNames = append(tapeSlotNames, sn)
				tapeSlotShapes = append(tapeSlotShapes, cts)
			}
		}
	}
	tapeSD := ast.ShapeDecl{
		Name:          spec.TapeShapeName,
		Module:        spec.Module,
		IsLay:         false,
		IsSynthesized: true,
		Slots:         tapeSlots,
		ImportedFrom:  importedFrom,
	}
	c.Shapes = append(c.Shapes, tapeSD)
	tapeNominalSh := NominalShape(spec.TapeShapeName, nil, tapeSlotNames, tapeSlotShapes)

	dOutName := uniqueParamName("dOut", paramNames)
	dimParamNames := make([]string, len(spec.DimParams))
	for i, dp := range spec.DimParams {
		dimParamNames[i] = "_dim_" + dp
	}
	baseRes := collectGradReservedIdents(c, append(append(append([]string{"tape", "dOut"}, dimParamNames...), paramNames...), dOutName)...)
	bwdRes := collectGradReservedIdents(c, append([]string{"tape", "dOut"}, dimParamNames...)...)

	// 2. Build `fwd` body:
	gFwd := newASTGenForCorpus(c, baseRes)
	inExprs := make([]ast.Expr, len(paramNames))
	for i, pn := range paramNames {
		inExprs[i] = astIdent(pn)
	}
	var fwdBody ast.Body
	if spec.IsRemat {
		var primalOut ast.Expr
		if !spec.IsKernel {
			callArgs := make([]ast.Expr, 0, len(dimParamNames)+len(paramNames))
			for _, dn := range dimParamNames {
				callArgs = append(callArgs, astIdent(dn))
			}
			callArgs = append(callArgs, inExprs...)
			r := astIdent(spec.Module)
			primalOut = gFwd.bind("out", ast.Expr{
				Kind:         ast.ExprSend,
				Receiver:     &r,
				Selector:     spec.MonoPrimalSel,
				Args:         callArgs,
				SendKind:     ast.SendModuleMethod,
				TargetModule: spec.Module,
			})
		} else {
			primalOut = emitPrimalOnly(gFwd, fn, inExprs)
		}
		var tapeArgs []ast.Expr
		if !hasTape {
			tapeArgs = []ast.Expr{astZeroCot()}
		} else {
			tapeArgs = inExprs
		}
		fwdBody = gFwd.finish(astTuple2(primalOut, astShapeCtor(tapeNominalSh, tapeArgs)))
	} else {
		primalOut, tapes, err := ad.emitFwd(gFwd, inExprs)
		if err != nil {
			return err
		}
		var tapeArgs []ast.Expr
		if !hasTape {
			tapeArgs = []ast.Expr{astZeroCot()}
		} else {
			tapeArgs = tapes
		}
		fwdBody = gFwd.finish(astTuple2(primalOut, astShapeCtor(tapeNominalSh, tapeArgs)))
	}

	// 3. Build `bwd` body:
	packGradFromInternal := func(g *astGen, grads []ast.Expr) ast.Expr {
		var gArgs []ast.Expr
		for i := range spec.Params {
			if !spec.ParamActive[i] {
				continue
			}
			gArgs = append(gArgs, projectInternalCotToScalaCotExpr(g, grads[i], CotShape(inShapes[i]), paramScalaCots[i]))
		}
		if len(gArgs) == 0 && len(gradSD.Slots) == 1 {
			gArgs = []ast.Expr{astZeroCot()}
		}
		return astShapeCtor(gradSh, gArgs)
	}

	var bwdBody ast.Body
	if spec.IsRemat {
		gBwd := newASTGenForCorpus(c, bwdRes)
		rematInputs := make([]ast.Expr, len(paramNames))
		for i, pn := range paramNames {
			rematInputs[i] = gBwd.bind(pn, astSlotRead(astIdent("tape"), tapeSlotNames[i]))
		}
		_, localTapes, err := ad.emitFwd(gBwd, rematInputs)
		if err != nil {
			return err
		}
		dOutInternalBwd, err := embedScalaCotToInternalCotExpr(gBwd, astIdent("dOut"), outScalaCotSh, CotShape(outSh), nil)
		if err != nil {
			return err
		}
		gradsBwd, err := ad.emitBwd(gBwd, localTapes, dOutInternalBwd, nil)
		if err != nil {
			return err
		}
		bwdBody = gBwd.finish(packGradFromInternal(gBwd, gradsBwd))
	} else {
		gBwd := newASTGenForCorpus(c, baseRes)
		var unpackedTapes []ast.Expr
		if hasTape {
			unpackedTapes = make([]ast.Expr, len(ad.TapeShapes))
			for i := range ad.TapeShapes {
				unpackedTapes[i] = gBwd.bind("ts", astSlotRead(astIdent("tape"), tapeSlotNames[i]))
			}
		}
		dOutInternalBwd, err := embedScalaCotToInternalCotExpr(gBwd, astIdent("dOut"), outScalaCotSh, CotShape(outSh), nil)
		if err != nil {
			return err
		}
		gradsBwd, err := ad.emitBwd(gBwd, unpackedTapes, dOutInternalBwd, nil)
		if err != nil {
			return err
		}
		bwdBody = gBwd.finish(packGradFromInternal(gBwd, gradsBwd))
	}

	// 4. Build `vjp` body:
	gVJP := newASTGenForCorpus(c, baseRes)
	_, vjpTapes, err := ad.emitFwd(gVJP, inExprs)
	if err != nil {
		return err
	}
	dOutInternalVJP, err := embedScalaCotToInternalCotExpr(gVJP, astIdent(dOutName), outScalaCotSh, CotShape(outSh), nil)
	if err != nil {
		return err
	}
	gradsVJP, err := ad.emitBwd(gVJP, vjpTapes, dOutInternalVJP, nil)
	if err != nil {
		return err
	}
	vjpBody := gVJP.finish(packGradFromInternal(gVJP, gradsVJP))

	// 5. Append synthesized `MethodDecl`s (and root `KernelDecl`s when `spec.IsKernel`):
	fwdParams := append(append([]string(nil), dimParamNames...), paramNames...)
	bwdParams := append(append([]string(nil), dimParamNames...), "tape", "dOut")
	vjpParams := append(append(append([]string(nil), dimParamNames...), paramNames...), dOutName)

	c.Methods = append(c.Methods,
		ast.MethodDecl{
			Module:        spec.Module,
			Selector:      spec.FwdMethodSel,
			Params:        fwdParams,
			Body:          fwdBody,
			IsLay:         false,
			IsSynthesized: true,
			ImportedFrom:  importedFrom,
		},
		ast.MethodDecl{
			Module:        spec.Module,
			Selector:      spec.BwdMethodSel,
			Params:        bwdParams,
			Body:          bwdBody,
			IsLay:         false,
			IsSynthesized: true,
			ImportedFrom:  importedFrom,
		},
		ast.MethodDecl{
			Module:        spec.Module,
			Selector:      spec.VJPMethodSel,
			Params:        vjpParams,
			Body:          vjpBody,
			IsLay:         false,
			IsSynthesized: true,
			ImportedFrom:  importedFrom,
		},
	)

	if spec.IsKernel && spec.IsRootPkg {
		tapeTyExpr := ShapeToTypeExprForLay(tapeSD)
		gradTyExpr := ShapeToTypeExprForLay(gradSD)
		c.Kernels = append(c.Kernels,
			ast.KernelDecl{
				Module:        spec.Module,
				IsLay:         true,
				IsSynthesized: true,
				Selector:      spec.FwdKernelSel,
				DimParams:     append([]string(nil), spec.DimParams...),
				Params:        append([]ast.KernelParam(nil), spec.Params...),
				ReturnType:    ast.TypeExpr{Kind: ast.TypeTuple, Tuple: []ast.TypeExpr{spec.ReturnType.Clone(), tapeTyExpr}},
				Body:          makeScalaModuleDelegateBody(spec.Module, spec.FwdMethodSel, spec.DimParams, paramNames),
			},
			ast.KernelDecl{
				Module:        spec.Module,
				IsLay:         true,
				IsSynthesized: true,
				Selector:      spec.BwdKernelSel,
				DimParams:     append([]string(nil), spec.DimParams...),
				Params: []ast.KernelParam{
					{Name: "tape", Type: tapeTyExpr},
					{Name: "dOut", Type: spec.OutCotType.Clone()},
				},
				ReturnType: gradTyExpr,
				Body:       makeScalaModuleDelegateBody(spec.Module, spec.BwdMethodSel, spec.DimParams, []string{"tape", "dOut"}),
			},
			ast.KernelDecl{
				Module:        spec.Module,
				IsLay:         true,
				IsSynthesized: true,
				Selector:      spec.VJPKernelSel,
				DimParams:     append([]string(nil), spec.DimParams...),
				Params:        append(append([]ast.KernelParam(nil), spec.Params...), ast.KernelParam{Name: dOutName, Type: spec.OutCotType.Clone()}),
				ReturnType:    gradTyExpr,
				Body:          makeScalaModuleDelegateBody(spec.Module, spec.VJPMethodSel, spec.DimParams, append(append([]string(nil), paramNames...), dOutName)),
			},
		)
	}
	return nil
}

// =============================================================================
// Custom Stage `grad f` Lowering Hook (`lay.go`) & `LowerLayKernelForAD`
// =============================================================================

func LowerLayKernelForAD(c *ast.Corpus, kd ast.KernelDecl) (*LayKernelPlan, error) {
	l := newLayLowerer(c)
	l.forAD = true

	inferredDims, _ := collectKernelDimKeys(kd)
	var dimParams []string
	seenDP := map[string]bool{}
	for _, dp := range kd.DimParams {
		if !seenDP[dp] {
			seenDP[dp] = true
			dimParams = append(dimParams, dp)
		}
	}
	for _, dp := range inferredDims {
		if !seenDP[dp] {
			seenDP[dp] = true
			dimParams = append(dimParams, dp)
		}
	}

	env := &layEnv{vars: make(map[string]LayVal, len(kd.Params)+len(dimParams))}
	for _, dp := range dimParams {
		hv := l.freshHostVar(ScalarShape(KindInt))
		l.dimHostVars[dp] = hv
		d := LayDim{Atoms: []string{dp}}
		env.vars["_dim_"+dp] = LayVal{
			Kind:       LayValHost,
			HostVar:    hv,
			HostShape:  ScalarShape(KindInt),
			DimWitness: &d,
		}
	}

	var inputs []LayLeafABI
	anonIn := 0
	for _, p := range kd.Params {
		pv, err := l.bindParamType(p.Type, p.Name, p.Name, nil, &anonIn, &inputs)
		if err != nil {
			return nil, fmt.Errorf("in '@grad' %s parameter %q: %w", kd.Selector, p.Name, err)
		}
		env.vars[p.Name] = pv
	}

	res, err := l.evalBody(kd.Body, env)
	if err != nil {
		return nil, fmt.Errorf("in '@grad' %s: %w", kd.Selector, err)
	}
	if res.Kind == LayValQuot || res.Kind == LayValSymbol {
		return nil, fmt.Errorf("'@grad' %s cannot return %s", kd.Selector, res.TypeString())
	}

	var outputs []LayLeafABI
	outIdx := 0
	resCoerced, err := l.verifyAndMaterializeReturn(kd.ReturnType, res, nil, "out", &outIdx, &outputs)
	if err != nil {
		return nil, fmt.Errorf("'@grad' %s return type (%s): %w", kd.Selector, ast.FormatTypeExpr(kd.ReturnType), err)
	}

	return &LayKernelPlan{
		Corpus:          c,
		Kernel:          kd,
		DimParams:       dimParams,
		DimHostVars:     l.dimHostVars,
		Inputs:          inputs,
		AllInputLeafIDs: l.allInputLeafIDs,
		Outputs:         outputs,
		Bufs:            l.bufs,
		BufOrder:        l.bufOrder,
		HostShapes:      l.hostShapes,
		Stmts:           l.stmts,
		Result:          resCoerced,
	}, nil
}

func (l *layLowerer) materializeAllViewsInLayVal(v LayVal) (LayVal, error) {
	switch v.Kind {
	case LayValHost:
		cs := DefaultConcreteShape(v.HostShape)
		return l.coerceHostToConcrete(v, cs)
	case LayValBuf:
		bv, err := v.AsBufView()
		if err != nil {
			return LayVal{}, err
		}
		physID := l.materializeViewToPhysical(bv)
		cp := *bv
		cp.Kind = LayViewPhysical
		cp.BufID = physID
		return LayVal{Kind: LayValBuf, View: &cp}, nil
	case LayValPair:
		lv, err := l.materializeAllViewsInLayVal(*v.Left)
		if err != nil {
			return LayVal{}, err
		}
		rv, err := l.materializeAllViewsInLayVal(*v.Right)
		if err != nil {
			return LayVal{}, err
		}
		return LayVal{Kind: LayValPair, Left: &lv, Right: &rv, TupleArity: v.TupleArity}, nil
	case LayValContainer:
		flds := make([]LayVal, len(v.Fields))
		for i, f := range v.Fields {
			mf, err := l.materializeAllViewsInLayVal(f)
			if err != nil {
				return LayVal{}, err
			}
			flds[i] = mf
		}
		cp := v
		cp.Fields = flds
		return cp, nil
	}
	return v, nil
}

func (l *layLowerer) allocFreshLayValForType(ty ast.TypeExpr, subst map[string]LayDim) (LayVal, error) {
	if isCont, sd := l.isContainerTypeExpr(ty); isCont {
		childSubst := make(map[string]LayDim, len(sd.DimParams))
		tArgs := make([]LayDim, len(sd.DimParams))
		for i, dp := range sd.DimParams {
			d, err := makeLayDimFromSpec(ty.TypeArgs[i], subst, nil)
			if err != nil {
				return LayVal{}, err
			}
			childSubst[dp] = d
			tArgs[i] = d
		}
		flds := make([]LayVal, len(sd.Slots))
		sNames := make([]string, len(sd.Slots))
		for i, sl := range sd.Slots {
			sNames[i] = sl.Name
			fv, err := l.allocFreshLayValForType(sl.Type, childSubst)
			if err != nil {
				return LayVal{}, err
			}
			flds[i] = fv
		}
		return LayVal{
			Kind:      LayValContainer,
			ShapeName: sd.Name,
			TypeArgs:  tArgs,
			SlotNames: sNames,
			Fields:    flds,
		}, nil
	}

	hasBuf, err := l.typeExprHasRuntimeBuffer(ty, subst)
	if err != nil {
		return LayVal{}, err
	}
	if !hasBuf {
		anon := 0
		sh, err := resolveTypeExprRec(l.shapeMap, ty, nil, nil, KindFloat, &anon, true)
		if err != nil {
			return LayVal{}, err
		}
		sh = DefaultConcreteShape(sh)
		hv := l.freshHostVar(sh)
		return LayVal{Kind: LayValHost, HostVar: hv, HostShape: sh}, nil
	}

	switch ty.Kind {
	case ast.TypeTuple:
		cur, err := l.allocFreshLayValForType(ty.Tuple[len(ty.Tuple)-1], subst)
		if err != nil {
			return LayVal{}, err
		}
		for i := len(ty.Tuple) - 2; i >= 0; i-- {
			lhs, err := l.allocFreshLayValForType(ty.Tuple[i], subst)
			if err != nil {
				return LayVal{}, err
			}
			lv, rv := lhs, cur
			cur = LayVal{Kind: LayValPair, Left: &lv, Right: &rv, TupleArity: len(ty.Tuple) - i}
		}
		return cur, nil

	case ast.TypeArray:
		dim, err := makeLayDimFromSpec(ty.Dim, subst, nil)
		if err != nil {
			return LayVal{}, err
		}
		anon := 0
		elSh, err := resolveTypeExprRec(l.shapeMap, *ty.Elem, nil, nil, KindFloat, &anon, true)
		if err != nil {
			return LayVal{}, err
		}
		elSh = DefaultConcreteShape(elSh)
		bid := l.freshBuf(elSh, dim, false, false)
		vw := &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: elSh,
			Dim:       dim,
			BufID:     bid,
		}
		if ty.IsBuf2D {
			rDim, _ := makeLayDimFromSpec(ty.RowsDim, subst, nil)
			cDim, _ := makeLayDimFromSpec(ty.ColsDim, subst, nil)
			vw.Is2D = true
			vw.RowsDim = rDim
			vw.ColsDim = cDim
			m := l.bufs[bid]
			m.Is2D = true
			m.RowsDim = rDim
			m.ColsDim = cDim
			l.bufs[bid] = m
		}
		return LayVal{Kind: LayValBuf, View: vw}, nil
	}
	return LayVal{}, fmt.Errorf("unsupported custom stage return type %s", ast.FormatTypeExpr(ty))
}

func (l *layLowerer) emitCustomGradStageCall(spec ast.ScalaGradSpec, args []LayVal) (LayVal, error) {
	dimCount := len(spec.DimParams)
	if len(args) != dimCount+len(spec.Params) {
		return LayVal{}, fmt.Errorf("custom stage grad %s.%s expects %d args, got %d",
			spec.Module, spec.MonoPrimalSel, dimCount+len(spec.Params), len(args))
	}
	dimArgs := make([]LayDim, dimCount)
	dimSubst := make(map[string]LayDim, dimCount)
	for i, dp := range spec.DimParams {
		dv := args[i]
		var d LayDim
		if dv.DimWitness != nil {
			d = *dv.DimWitness
		} else if dv.ConstExpr != nil && dv.ConstExpr.Kind == ast.ExprInt {
			n := int(dv.ConstExpr.IntVal)
			d = LayDim{Concrete: n, Atoms: []string{strconv.Itoa(n)}}
		} else {
			d = LayDim{HostVar: dv.HostVar}
		}
		dimArgs[i] = d
		dimSubst[dp] = d
	}

	cleanArgs := make([]LayVal, len(args))
	for i := 0; i < dimCount; i++ {
		mv, err := l.materializeAllViewsInLayVal(args[i])
		if err != nil {
			return LayVal{}, err
		}
		cleanArgs[i] = mv
	}
	for i := dimCount; i < len(args); i++ {
		mv, err := l.materializeAllViewsInLayVal(args[i])
		if err != nil {
			return LayVal{}, err
		}
		cleanArgs[i] = mv
	}

	outVal, err := l.allocFreshLayValForType(spec.ReturnType, dimSubst)
	if err != nil {
		return LayVal{}, err
	}
	l.nextHostID++
	tapeID := fmt.Sprintf("ctape_%d", l.nextHostID)
	specCopy := spec.Clone()
	l.stmts = append(l.stmts, LayStmt{
		Kind:           LayStmtCustomGrad,
		CustomGradSpec: &specCopy,
		CustomDimArgs:  dimArgs,
		CustomArgVals:  cleanArgs,
		CustomOutVal:   outVal,
		CustomTapeID:   tapeID,
	})
	return outVal, nil
}

// =============================================================================
// Zero-DRAM `LayViewMap` Normalization for Stage `.lay` AD
// =============================================================================

type extractedViewPipeline struct {
	baseView      *LayBufView
	hasMap        bool
	parName       string
	body          ast.Body
	hostCaps      []string
	hostCapShapes []Shape
	bufCaps       []LayCapturedBuf
}

func mergeViewCaptures(
	hc1 []string, hs1 []Shape, bc1 []LayCapturedBuf,
	hc2 []string, hs2 []Shape, bc2 []LayCapturedBuf,
) ([]string, []Shape, []LayCapturedBuf) {
	var outHC []string
	var outHS []Shape
	seenH := map[string]bool{}
	for i, h := range hc1 {
		if !seenH[h] {
			seenH[h] = true
			outHC = append(outHC, h)
			outHS = append(outHS, hs1[i])
		}
	}
	for i, h := range hc2 {
		if !seenH[h] {
			seenH[h] = true
			outHC = append(outHC, h)
			outHS = append(outHS, hs2[i])
		}
	}
	var outBC []LayCapturedBuf
	seenB := map[string]bool{}
	for _, b := range bc1 {
		if !seenB[b.VarName] {
			seenB[b.VarName] = true
			outBC = append(outBC, b)
		}
	}
	for _, b := range bc2 {
		if !seenB[b.VarName] {
			seenB[b.VarName] = true
			outBC = append(outBC, b)
		}
	}
	return outHC, outHS, outBC
}

func alphaRenameBodyLocals(b ast.Body, prefix string) ast.Body {
	subst := map[string]ast.Expr{}
	newTemps := make([]string, len(b.Temps))
	for i, t := range b.Temps {
		trimmed := t
		for len(trimmed) > 0 && trimmed[0] == '_' {
			trimmed = trimmed[1:]
		}
		nt := prefix + trimmed
		newTemps[i] = nt
		subst[t] = astIdent(nt)
	}
	asgns := make([]ast.AssignStmt, len(b.Assigns))
	for i, a := range b.Assigns {
		na := ast.AssignStmt{
			Value: substIdentsInExpr(a.Value, subst),
		}
		if a.Var != "" {
			if rep, ok := subst[a.Var]; ok {
				na.Var = rep.Sym
			} else {
				na.Var = a.Var
			}
		}
		if len(a.TuplePat) > 0 {
			na.TuplePat = make([]string, len(a.TuplePat))
			for j, tp := range a.TuplePat {
				if rep, ok := subst[tp]; ok {
					na.TuplePat[j] = rep.Sym
				} else {
					na.TuplePat[j] = tp
				}
			}
		}
		asgns[i] = na
	}
	return ast.Body{
		Temps:   newTemps,
		Assigns: asgns,
		Result:  substIdentsInExpr(b.Result, subst),
	}
}

func prependPipelineToBody(parToReplace string, newPar string, pipeBody ast.Body, consumer ast.Body, seq *int) ast.Body {
	*seq++
	p1 := alphaRenameBodyLocals(pipeBody, fmt.Sprintf("_vp%d_", *seq))
	*seq++
	c1 := alphaRenameBodyLocals(consumer, fmt.Sprintf("_vc%d_", *seq))
	midVar := fmt.Sprintf("_vmid_%d", *seq)

	var temps []string
	temps = append(temps, p1.Temps...)
	temps = append(temps, midVar)
	temps = append(temps, c1.Temps...)

	var asgns []ast.AssignStmt
	asgns = append(asgns, p1.Assigns...)
	asgns = append(asgns, ast.AssignStmt{Var: midVar, Value: p1.Result})
	cSubst := substIdentsInBody(c1, map[string]ast.Expr{parToReplace: astIdent(midVar)}, nil)
	asgns = append(asgns, cSubst.Assigns...)
	_ = newPar
	return ast.Body{
		Temps:   temps,
		Assigns: asgns,
		Result:  cSubst.Result,
	}
}

func normalizeScalaLayPlanViews(c *ast.Corpus, plan *LayKernelPlan) error {
	seq := 0
	var preStmts []LayStmt
	var matShiftBase map[*LayBufView]*LayBufView

	allocTempBuf := func(elem Shape, dim LayDim) string {
		elem = DefaultConcreteShape(elem)
		id := fmt.Sprintf("buf_vnorm_%d", len(plan.BufOrder)+1)
		plan.Bufs[id] = LayBufMeta{
			BufID:     id,
			ElemShape: elem,
			Dim:       dim,
		}
		plan.BufOrder = append(plan.BufOrder, id)
		return id
	}

	var extractView func(vw *LayBufView) extractedViewPipeline
	extractView = func(vw *LayBufView) extractedViewPipeline {
		if vw == nil {
			return extractedViewPipeline{}
		}
		switch vw.Kind {
		case LayViewPhysical, LayViewIota:
			return extractedViewPipeline{baseView: vw}

		case LayViewShift3D:
			if matShiftBase != nil {
				if cachedPhys, ok := matShiftBase[vw.Base]; ok {
					cp := *vw
					cp.Base = cachedPhys
					return extractedViewPipeline{baseView: &cp}
				}
			}
			inner := extractView(vw.Base)
			if !inner.hasMap {
				cp := *vw
				cp.Base = inner.baseView
				return extractedViewPipeline{baseView: &cp}
			}
			// Materialize mapped view prior to 3D stencil shift so `shift3d` reads a physical buffer:
			outID := allocTempBuf(vw.Base.ElemShape, vw.Base.Dim)
			preStmts = append(preStmts, LayStmt{
				Kind:          LayStmtCollect,
				Views:         []*LayBufView{inner.baseView},
				BlockPars:     []string{inner.parName},
				PlyBody:       inner.body,
				HostCaps:      inner.hostCaps,
				HostCapShapes: inner.hostCapShapes,
				BufCaps:       inner.bufCaps,
				OutBufID:      outID,
				OutElemShape:  DefaultConcreteShape(vw.Base.ElemShape),
				OutDim:        vw.Base.Dim,
			})
			physBase := &LayBufView{
				Kind:      LayViewPhysical,
				ElemShape: DefaultConcreteShape(vw.Base.ElemShape),
				Dim:       vw.Base.Dim,
				BufID:     outID,
			}
			if matShiftBase != nil {
				matShiftBase[vw.Base] = physBase
			}
			cp := *vw
			cp.Base = physBase
			return extractedViewPipeline{baseView: &cp}

		case LayViewMap:
			inner := extractView(vw.Base)
			hc, hs, bc := mergeViewCaptures(
				inner.hostCaps, inner.hostCapShapes, inner.bufCaps,
				vw.MapHostCaps, vw.MapCapShapes, vw.MapBufCaps,
			)
			if !inner.hasMap {
				seq++
				freshPar := fmt.Sprintf("_vmp_%d", seq)
				bRenamed := substIdentsInBody(alphaRenameBodyLocals(vw.MapBody, fmt.Sprintf("_vmb%d_", seq)), map[string]ast.Expr{vw.MapPar: astIdent(freshPar)}, nil)
				return extractedViewPipeline{
					baseView:      inner.baseView,
					hasMap:        true,
					parName:       freshPar,
					body:          bRenamed,
					hostCaps:      hc,
					hostCapShapes: hs,
					bufCaps:       bc,
				}
			}
			fusedBody := prependPipelineToBody(vw.MapPar, inner.parName, inner.body, vw.MapBody, &seq)
			return extractedViewPipeline{
				baseView:      inner.baseView,
				hasMap:        true,
				parName:       inner.parName,
				body:          fusedBody,
				hostCaps:      hc,
				hostCapShapes: hs,
				bufCaps:       bc,
			}

		case LayViewZip:
			arity := vw.ElemShape.TupleArity
			if arity < 2 {
				arity = 2
			}
			children := make([]*LayBufView, 0, arity)
			cur := vw
			for i := 0; i < arity-1 && cur != nil && cur.Kind == LayViewZip; i++ {
				children = append(children, cur.Left)
				cur = cur.Right
			}
			children = append(children, cur)

			pipes := make([]extractedViewPipeline, len(children))
			baseViews := make([]*LayBufView, len(children))
			anyMap := false
			var hc []string
			var hs []Shape
			var bc []LayCapturedBuf
			for i, ch := range children {
				pipes[i] = extractView(ch)
				baseViews[i] = pipes[i].baseView
				if pipes[i].hasMap {
					anyMap = true
					hc, hs, bc = mergeViewCaptures(hc, hs, bc, pipes[i].hostCaps, pipes[i].hostCapShapes, pipes[i].bufCaps)
				}
			}
			cleanZip, _ := zipLayBufViews(baseViews)
			if !anyMap {
				return extractedViewPipeline{baseView: cleanZip}
			}
			seq++
			zPar := fmt.Sprintf("_vzp_%d", seq)
			slotVars := make([]string, len(children))
			for i := range children {
				slotVars[i] = fmt.Sprintf("_vzs_%d_%d", seq, i)
			}
			temps := append([]string(nil), slotVars...)
			asgns := []ast.AssignStmt{{TuplePat: slotVars, StrictTupleArity: true, Value: astIdent(zPar)}}
			resElems := make([]ast.Expr, len(children))
			for i, p := range pipes {
				if p.hasMap {
					pb := substIdentsInBody(p.body, map[string]ast.Expr{p.parName: astIdent(slotVars[i])}, nil)
					temps = append(temps, pb.Temps...)
					asgns = append(asgns, pb.Assigns...)
					resElems[i] = pb.Result
				} else {
					resElems[i] = astIdent(slotVars[i])
				}
			}
			return extractedViewPipeline{
				baseView: cleanZip,
				hasMap:   true,
				parName:  zPar,
				body: ast.Body{
					Temps:   temps,
					Assigns: asgns,
					Result:  ast.Expr{Kind: ast.ExprTuple, Tuple: resElems},
				},
				hostCaps:      hc,
				hostCapShapes: hs,
				bufCaps:       bc,
			}
		}
		return extractedViewPipeline{baseView: vw}
	}

	var normList func(stmts []LayStmt) ([]LayStmt, error)
	normList = func(stmts []LayStmt) ([]LayStmt, error) {
		savedMatShift := matShiftBase
		matShiftBase = map[*LayBufView]*LayBufView{}
		defer func() { matShiftBase = savedMatShift }()
		var out []LayStmt
		for _, st := range stmts {
			preStmts = nil
			switch st.Kind {
			case LayStmtMatView:
				p := extractView(st.SrcView)
				out = append(out, preStmts...)
				if p.hasMap {
					out = append(out, LayStmt{
						Kind:          LayStmtCollect,
						Views:         []*LayBufView{p.baseView},
						BlockPars:     []string{p.parName},
						PlyBody:       p.body,
						HostCaps:      p.hostCaps,
						HostCapShapes: p.hostCapShapes,
						BufCaps:       p.bufCaps,
						OutBufID:      st.OutBufID,
						OutElemShape:  st.OutElemShape,
						OutDim:        st.OutDim,
					})
				} else {
					st.SrcView = p.baseView
					out = append(out, st)
				}

			case LayStmtUnzip:
				p := extractView(st.SrcView)
				out = append(out, preStmts...)
				st.SrcView = p.baseView
				st.Views = []*LayBufView{p.baseView}
				if p.hasMap {
					st.BlockPars = []string{p.parName}
					st.PlyBody = p.body
					st.HostCaps = p.hostCaps
					st.HostCapShapes = p.hostCapShapes
					st.BufCaps = p.bufCaps
				} else {
					seq++
					up := fmt.Sprintf("_uzp_%d", seq)
					st.BlockPars = []string{up}
					st.PlyBody = ast.Body{Result: astIdent(up)}
				}
				out = append(out, st)

			case LayStmtCollect:
				if isTabulate2DStmt(st) {
					pRow := extractView(st.Views[0].Base)
					pCol := extractView(st.Views[1].Base)
					out = append(out, preStmts...)
					gr := *st.Views[0]
					gr.Base = pRow.baseView
					gc := *st.Views[1]
					gc.Base = pCol.baseView
					st.Views = []*LayBufView{&gr, &gc}
					body := st.PlyBody
					pars := append([]string(nil), st.BlockPars...)
					hc, hs, bc := st.HostCaps, st.HostCapShapes, st.BufCaps
					if pRow.hasMap {
						body = prependPipelineToBody(pars[0], pRow.parName, pRow.body, body, &seq)
						pars[0] = pRow.parName
						hc, hs, bc = mergeViewCaptures(hc, hs, bc, pRow.hostCaps, pRow.hostCapShapes, pRow.bufCaps)
					}
					if pCol.hasMap {
						body = prependPipelineToBody(pars[1], pCol.parName, pCol.body, body, &seq)
						pars[1] = pCol.parName
						hc, hs, bc = mergeViewCaptures(hc, hs, bc, pCol.hostCaps, pCol.hostCapShapes, pCol.bufCaps)
					}
					st.BlockPars = pars
					st.PlyBody = body
					st.HostCaps = hc
					st.HostCapShapes = hs
					st.BufCaps = bc
					out = append(out, st)
				} else {
					newViews := make([]*LayBufView, len(st.Views))
					body := st.PlyBody
					pars := append([]string(nil), st.BlockPars...)
					hc, hs, bc := st.HostCaps, st.HostCapShapes, st.BufCaps
					for j, vw := range st.Views {
						p := extractView(vw)
						newViews[j] = p.baseView
						if p.hasMap {
							body = prependPipelineToBody(pars[j], p.parName, p.body, body, &seq)
							pars[j] = p.parName
							hc, hs, bc = mergeViewCaptures(hc, hs, bc, p.hostCaps, p.hostCapShapes, p.bufCaps)
						}
					}
					out = append(out, preStmts...)
					st.Views = newViews
					st.BlockPars = pars
					st.PlyBody = body
					st.HostCaps = hc
					st.HostCapShapes = hs
					st.BufCaps = bc
					out = append(out, st)
				}

			case LayStmtReduce2D:
				pOuter := extractView(st.OuterView)
				pInner := extractView(st.InnerView)
				out = append(out, preStmts...)
				st.OuterView = pOuter.baseView
				st.InnerView = pInner.baseView
				body := st.PlyBody
				pars := append([]string(nil), st.BlockPars...)
				hc, hs, bc := st.HostCaps, st.HostCapShapes, st.BufCaps
				if pOuter.hasMap {
					body = prependPipelineToBody(pars[0], pOuter.parName, pOuter.body, body, &seq)
					pars[0] = pOuter.parName
					hc, hs, bc = mergeViewCaptures(hc, hs, bc, pOuter.hostCaps, pOuter.hostCapShapes, pOuter.bufCaps)
				}
				if pInner.hasMap {
					body = prependPipelineToBody(pars[1], pInner.parName, pInner.body, body, &seq)
					pars[1] = pInner.parName
					hc, hs, bc = mergeViewCaptures(hc, hs, bc, pInner.hostCaps, pInner.hostCapShapes, pInner.bufCaps)
				}
				st.BlockPars = pars
				st.PlyBody = body
				st.HostCaps = hc
				st.HostCapShapes = hs
				st.BufCaps = bc
				out = append(out, st)

			case LayStmtInject:
				p := extractView(st.Views[0])
				out = append(out, preStmts...)
				st.Views = []*LayBufView{p.baseView}
				if p.hasMap {
					pars := append([]string(nil), st.BlockPars...)
					origElemPar := st.FoldPlan.ElemParam
					body := prependPipelineToBody(pars[1], p.parName, p.body, st.PlyBody, &seq)
					pars[1] = p.parName
					hc, hs, bc := mergeViewCaptures(st.HostCaps, st.HostCapShapes, st.BufCaps, p.hostCaps, p.hostCapShapes, p.bufCaps)

					// Preserve SSA sharing from `p.body` directly inside `st.FoldPlan` without re-unrolling into exponential AST trees!
					wrapWithMapBody := func(leafExpr ast.Expr) ast.Expr {
						b := prependPipelineToBody(origElemPar, p.parName, p.body, ast.Body{Result: leafExpr}, &seq)
						blk := astBlock(nil, b)
						return astPrimD(ast.DialectScala, ast.OpApplyQuot, blk)
					}
					fpCopy := *st.FoldPlan
					fpCopy.ElemParam = p.parName
					newRules := make([]LayFoldLeafRule, len(st.FoldPlan.Rules))
					for ri, r := range st.FoldPlan.Rules {
						nr := r
						if nr.Op == LayFoldAdd || nr.Op == LayFoldSelectMax || nr.Op == LayFoldSelectMin {
							nr.Expr = wrapWithMapBody(nr.Expr)
						}
						if nr.HasFilter {
							nr.FilterExpr = wrapWithMapBody(nr.FilterExpr)
						}
						newRules[ri] = nr
					}
					fpCopy.Rules = newRules

					st.BlockPars = pars
					st.PlyBody = body
					st.HostCaps = hc
					st.HostCapShapes = hs
					st.BufCaps = bc
					st.FoldPlan = &fpCopy
				}
				out = append(out, st)

			case LayStmtIf:
				ts, err := normList(st.ThenStmts)
				if err != nil {
					return nil, err
				}
				es, err := normList(st.ElseStmts)
				if err != nil {
					return nil, err
				}
				st.ThenStmts = ts
				st.ElseStmts = es
				out = append(out, st)

			case LayStmtKrylov:
				ops, err := normList(st.KrylovOpStmts)
				if err != nil {
					return nil, err
				}
				pres, err := normList(st.KrylovPreStmts)
				if err != nil {
					return nil, err
				}
				st.KrylovOpStmts = ops
				st.KrylovPreStmts = pres
				out = append(out, st)

			case LayStmtConverge:
				steps, err := normList(st.ConvStepStmts)
				if err != nil {
					return nil, err
				}
				st.ConvStepStmts = steps
				out = append(out, st)

			case LayStmtEvolve:
				steps, err := normList(st.EvolveStepStmts)
				if err != nil {
					return nil, err
				}
				st.EvolveStepStmts = steps
				out = append(out, st)

			case LayStmtScatterAdd:
				p := extractView(st.Views[0])
				out = append(out, preStmts...)
				st.Views = []*LayBufView{p.baseView}
				if p.hasMap {
					hc, hs, bc := mergeViewCaptures(st.HostCaps, st.HostCapShapes, st.BufCaps, p.hostCaps, p.hostCapShapes, p.bufCaps)
					st.PlyBody = prependPipelineToBody(st.BlockPars[0], p.parName, p.body, st.PlyBody, &seq)
					st.BlockPars = []string{p.parName}
					st.HostCaps = hc
					st.HostCapShapes = hs
					st.BufCaps = bc
				}
				out = append(out, st)

			default:
				out = append(out, st)
			}
		}
		return out, nil
	}

	normed, err := normList(plan.Stmts)
	if err != nil {
		return err
	}
	plan.Stmts = normed
	return nil
}

func isTabulate2DStmt(st LayStmt) bool {
	return st.Kind == LayStmtCollect &&
		len(st.Views) == 2 &&
		st.Views[0] != nil && st.Views[0].Kind == LayViewGrid2DRow &&
		st.Views[1] != nil && st.Views[1].Kind == LayViewGrid2DCol
}

// =============================================================================
// Stage `.lay` `@grad` In-Memory Synthesis (`spec.IsStage && !spec.IsCustom`)
// =============================================================================

func synthesizeOneScalaStageGrad(c *ast.Corpus, spec *ast.ScalaGradSpec) error {
	var importedFrom string
	if !spec.IsRootPkg {
		importedFrom = spec.Package
	}

	// Build temporary `KernelDecl` representing the stage primal (`kernel def` or stage `def`):
	var synthKD ast.KernelDecl
	if spec.IsKernel {
		found := false
		for _, kd := range c.Kernels {
			if kd.Selector == spec.OrigName {
				synthKD = kd.Clone()
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("internal error: missing primal kernel %q for @grad synthesis", spec.OrigName)
		}
	} else {
		var primalMD ast.MethodDecl
		found := false
		for _, md := range c.Methods {
			if !md.IsInstance && md.Module == spec.Module && md.Selector == spec.MonoPrimalSel {
				primalMD = md
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("internal error: missing primal stage method '%s.%s' for @grad synthesis", spec.Module, spec.MonoPrimalSel)
		}
		synthKD = ast.KernelDecl{
			Module:     spec.Module,
			IsLay:      true,
			Selector:   spec.MonoPrimalSel,
			DimParams:  append([]string(nil), spec.DimParams...),
			Params:     append([]ast.KernelParam(nil), spec.Params...),
			ReturnType: spec.ReturnType.Clone(),
			Body:       primalMD.Body.Clone(),
		}
	}

	plan, err := LowerLayKernelForAD(c, synthKD)
	if err != nil {
		return err
	}
	if err := normalizeScalaLayPlanViews(c, plan); err != nil {
		return fmt.Errorf("in '@grad' %s: %w", spec.OrigName, err)
	}
	liftClosureHostConds(plan)

	shapeMap := c.ShapeMap()
	gradSD, okGrad := shapeMap[spec.GradShapeName]
	if !okGrad {
		return fmt.Errorf("internal error: missing stage Grad shape %q", spec.GradShapeName)
	}

	paramNames := make([]string, len(spec.Params))
	for i, p := range spec.Params {
		paramNames[i] = p.Name
	}
	dOutName := uniqueParamName("dOut", paramNames)

	compiledAD, err := compileScalaStagePlanAD(c, shapeMap, plan, spec, gradSD, dOutName)
	if err != nil {
		return fmt.Errorf("in '@grad' %s: %w", spec.OrigName, err)
	}
	tapeSD := compiledAD.tapeShapeDecl
	tapeSD.IsSynthesized = true
	tapeSD.ImportedFrom = importedFrom
	c.Shapes = append(c.Shapes, tapeSD)

	dimParamNames := make([]string, len(spec.DimParams))
	for i, dp := range spec.DimParams {
		dimParamNames[i] = "_dim_" + dp
	}
	fwdParams := append(append([]string(nil), dimParamNames...), paramNames...)
	bwdParams := append(append([]string(nil), dimParamNames...), "tape", "dOut")
	vjpParams := append(append(append([]string(nil), dimParamNames...), paramNames...), dOutName)

	c.Methods = append(c.Methods,
		ast.MethodDecl{
			Module:        spec.Module,
			Selector:      spec.FwdMethodSel,
			Params:        fwdParams,
			Body:          compiledAD.fwdBody,
			IsLay:         true,
			IsSynthesized: true,
			ImportedFrom:  importedFrom,
		},
		ast.MethodDecl{
			Module:        spec.Module,
			Selector:      spec.BwdMethodSel,
			Params:        bwdParams,
			Body:          compiledAD.bwdBody,
			IsLay:         true,
			IsSynthesized: true,
			ImportedFrom:  importedFrom,
		},
		ast.MethodDecl{
			Module:        spec.Module,
			Selector:      spec.VJPMethodSel,
			Params:        vjpParams,
			Body:          compiledAD.vjpBody,
			IsLay:         true,
			IsSynthesized: true,
			ImportedFrom:  importedFrom,
		},
	)

	if spec.IsKernel && spec.IsRootPkg {
		tapeTyExpr := ShapeToTypeExprForLay(tapeSD)
		gradTyExpr := ShapeToTypeExprForLay(gradSD)
		c.Kernels = append(c.Kernels,
			ast.KernelDecl{
				Module:        spec.Module,
				IsLay:         true,
				IsSynthesized: true,
				Selector:      spec.FwdKernelSel,
				DimParams:     append([]string(nil), spec.DimParams...),
				Params:        append([]ast.KernelParam(nil), spec.Params...),
				ReturnType:    ast.TypeExpr{Kind: ast.TypeTuple, Tuple: []ast.TypeExpr{spec.ReturnType.Clone(), tapeTyExpr}},
				Body:          makeScalaModuleDelegateBody(spec.Module, spec.FwdMethodSel, spec.DimParams, paramNames),
			},
			ast.KernelDecl{
				Module:        spec.Module,
				IsLay:         true,
				IsSynthesized: true,
				Selector:      spec.BwdKernelSel,
				DimParams:     append([]string(nil), spec.DimParams...),
				Params: []ast.KernelParam{
					{Name: "tape", Type: tapeTyExpr},
					{Name: "dOut", Type: spec.OutCotType.Clone()},
				},
				ReturnType: gradTyExpr,
				Body:       makeScalaModuleDelegateBody(spec.Module, spec.BwdMethodSel, spec.DimParams, []string{"tape", "dOut"}),
			},
			ast.KernelDecl{
				Module:        spec.Module,
				IsLay:         true,
				IsSynthesized: true,
				Selector:      spec.VJPKernelSel,
				DimParams:     append([]string(nil), spec.DimParams...),
				Params:        append(append([]ast.KernelParam(nil), spec.Params...), ast.KernelParam{Name: dOutName, Type: spec.OutCotType.Clone()}),
				ReturnType:    gradTyExpr,
				Body:          makeScalaModuleDelegateBody(spec.Module, spec.VJPMethodSel, spec.DimParams, append(append([]string(nil), paramNames...), dOutName)),
			},
		)
	}
	return nil
}

func compileScalaStagePlanAD(
	c *ast.Corpus,
	fullShapeMap map[string]ast.ShapeDecl,
	plan *LayKernelPlan,
	spec *ast.ScalaGradSpec,
	gradSD ast.ShapeDecl,
	dOutName string,
) (*layCompiledAD, error) {
	actHost := map[string]bool{}
	actBuf := map[string]bool{}

	// 1. Seed parameter leaf activity (`plan.AllInputLeafIDs`) and propagate forward across `plan.Stmts`:
	anonSeed := 0
	seedLeafIdx := 0
	var seedParamAct func(ty ast.TypeExpr, cPrefix string, subst map[string]LayDim, isActive bool) error
	seedParamAct = func(ty ast.TypeExpr, cPrefix string, subst map[string]LayDim, isActive bool) error {
		if ty.Kind == ast.TypeNamed {
			if sd, ok := fullShapeMap[ty.Name]; ok && shapeDeclIsLayContainer(sd) {
				childSubst := make(map[string]LayDim, len(sd.DimParams))
				for i, dp := range sd.DimParams {
					d, err := makeLayDimFromSpec(ty.TypeArgs[i], subst, &anonSeed)
					if err != nil {
						return err
					}
					childSubst[dp] = d
				}
				for _, sl := range sd.Slots {
					if err := seedParamAct(sl.Type, cPrefix+"_"+sl.Name, childSubst, isActive); err != nil {
						return err
					}
				}
				return nil
			}
		}
		tmpLower := &layLowerer{shapeMap: fullShapeMap}
		hasBuf, err := tmpLower.typeExprHasRuntimeBuffer(ty, subst)
		if err != nil {
			return err
		}
		if !hasBuf {
			id := plan.AllInputLeafIDs[seedLeafIdx]
			seedLeafIdx++
			if isActive && shapeHasFloat(plan.HostShapes[id]) {
				actHost[id] = true
			}
			return nil
		}
		switch ty.Kind {
		case ast.TypeTuple:
			for i, el := range ty.Tuple {
				if err := seedParamAct(el, fmt.Sprintf("%s_%d", cPrefix, i), subst, isActive); err != nil {
					return err
				}
			}
		case ast.TypeArray:
			_, _ = makeLayDimFromSpec(ty.Dim, subst, &anonSeed)
			id := plan.AllInputLeafIDs[seedLeafIdx]
			seedLeafIdx++
			if isActive && shapeHasFloat(plan.Bufs[id].ElemShape) {
				actBuf[id] = true
			}
		}
		return nil
	}
	for i, p := range spec.Params {
		if err := seedParamAct(p.Type, p.Name, nil, spec.ParamActive[i]); err != nil {
			return nil, err
		}
	}

	var viewIsActive func(vw *LayBufView) bool
	viewIsActive = func(vw *LayBufView) bool {
		if vw == nil {
			return false
		}
		switch vw.Kind {
		case LayViewPhysical:
			return actBuf[vw.BufID]
		case LayViewShift3D, LayViewGrid2DRow, LayViewGrid2DCol:
			return viewIsActive(vw.Base)
		case LayViewZip:
			return viewIsActive(vw.Left) || viewIsActive(vw.Right)
		}
		return false
	}

	var layValHasActive func(v LayVal) bool
	layValHasActive = func(v LayVal) bool {
		switch v.Kind {
		case LayValHost:
			return actHost[v.HostVar]
		case LayValBuf:
			return viewIsActive(v.View)
		case LayValPair:
			return layValHasActive(*v.Left) || layValHasActive(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				if layValHasActive(f) {
					return true
				}
			}
		}
		return false
	}
	var markLayValActive func(v LayVal)
	markLayValActive = func(v LayVal) {
		switch v.Kind {
		case LayValHost:
			if shapeHasFloat(v.HostShape) {
				actHost[v.HostVar] = true
			}
		case LayValBuf:
			if v.View != nil && v.View.Kind == LayViewPhysical && shapeHasFloat(v.View.ElemShape) {
				actBuf[v.View.BufID] = true
			}
		case LayValPair:
			markLayValActive(*v.Left)
			markLayValActive(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				markLayValActive(f)
			}
		}
	}

	var propagateStmtsAct func(stmts []LayStmt)
	propagateStmtsAct = func(stmts []LayStmt) {
		for _, st := range stmts {
			switch st.Kind {
			case LayStmtHost:
				if !shapeHasFloat(st.OutHostShape) {
					continue
				}
				active := false
				for _, hv := range st.HostInVars {
					if actHost[hv] {
						active = true
					}
				}
				for _, bc := range st.HostBufCaps {
					if actBuf[bc.BufID] {
						active = true
					}
				}
				if active {
					actHost[st.OutHostVar] = true
				}
			case LayStmtMatView:
				if shapeHasFloat(st.OutElemShape) && viewIsActive(st.SrcView) {
					actBuf[st.OutBufID] = true
				}
			case LayStmtUnzip:
				active := viewIsActive(st.Views[0])
				for _, hc := range st.HostCaps {
					if actHost[hc] {
						active = true
					}
				}
				for _, bc := range st.BufCaps {
					if actBuf[bc.BufID] {
						active = true
					}
				}
				if active {
					for j, bid := range st.UnzipBufIDs {
						if shapeHasFloat(st.UnzipElemShapes[j]) {
							actBuf[bid] = true
						}
					}
				}
			case LayStmtCollect:
				if !shapeHasFloat(st.OutElemShape) {
					continue
				}
				active := false
				for _, vw := range st.Views {
					if viewIsActive(vw) {
						active = true
					}
				}
				for _, hc := range st.HostCaps {
					if actHost[hc] {
						active = true
					}
				}
				for _, bc := range st.BufCaps {
					if actBuf[bc.BufID] {
						active = true
					}
				}
				if active {
					actBuf[st.OutBufID] = true
				}
			case LayStmtInject:
				if !shapeHasFloat(st.AccShape) {
					continue
				}
				active := actHost[st.InitHostVar] || viewIsActive(st.Views[0])
				for _, hc := range st.HostCaps {
					if actHost[hc] {
						active = true
					}
				}
				for _, bc := range st.BufCaps {
					if actBuf[bc.BufID] {
						active = true
					}
				}
				if active {
					actHost[st.OutHostVar] = true
				}
			case LayStmtReduce2D:
				if !shapeHasFloat(st.AccShape) {
					continue
				}
				active := actHost[st.InitHostVar] || viewIsActive(st.OuterView) || viewIsActive(st.InnerView)
				for _, hc := range st.HostCaps {
					if actHost[hc] {
						active = true
					}
				}
				for _, bc := range st.BufCaps {
					if actBuf[bc.BufID] {
						active = true
					}
				}
				if active {
					actBuf[st.OutBufID] = true
				}
			case LayStmtIf:
				propagateStmtsAct(st.ThenStmts)
				propagateStmtsAct(st.ElseStmts)
				for _, bs := range st.BranchSlots {
					if bs.IsBuf {
						if shapeHasFloat(bs.ElemShape) && (actBuf[bs.ThenID] || actBuf[bs.ElseID]) {
							actBuf[bs.OutID] = true
						}
					} else {
						if shapeHasFloat(bs.HostShape) && (actHost[bs.ThenID] || actHost[bs.ElseID]) {
							actHost[bs.OutID] = true
						}
					}
				}
			case LayStmtCustomGrad:
				ov := st.CustomGradSpec
				dimOff := len(ov.DimParams)
				active := false
				for j := range ov.Params {
					if ov.ParamActive[j] && layValHasActive(st.CustomArgVals[dimOff+j]) {
						active = true
					}
				}
				if active {
					markLayValActive(st.CustomOutVal)
				}
			case LayStmtLuSolve:
				if actBuf[st.LuMatBufID] || actBuf[st.LuRhsBufID] {
					actBuf[st.OutBufID] = true
				}
			case LayStmtLuFactor:
				if actBuf[st.LuMatBufID] {
					actBuf[st.OutBufID] = true
				}
			case LayStmtLuSolveFactored:
				if actBuf[st.LuMatBufID] || actBuf[st.LuRhsBufID] {
					actBuf[st.OutBufID] = true
				}
			case LayStmtKrylov:
				if actBuf[st.KrylovRhsBufID] || krylovOpHasActiveOuterParam(st, actHost, actBuf) {
					actBuf[st.OutBufID] = true
				}
			case LayStmtConverge:
				if convergeStepHasActiveOuterParam(st, actHost, actBuf) {
					for _, sl := range st.ConvSlots {
						if sl.IsBuf {
							if shapeHasFloat(sl.ElemShape) {
								actBuf[sl.OutID] = true
							}
						} else if shapeHasFloat(sl.HostShape) {
							actHost[sl.OutID] = true
						}
					}
				}
			case LayStmtScatterAdd:
				active := actBuf[st.ScatterDestBufID] || viewIsActive(st.Views[0])
				for _, hc := range st.HostCaps {
					if actHost[hc] {
						active = true
					}
				}
				for _, bc := range st.BufCaps {
					if actBuf[bc.BufID] {
						active = true
					}
				}
				if active && shapeHasFloat(st.OutElemShape) {
					actBuf[st.OutBufID] = true
				}
			case LayStmtEvolve:
				active := evolveStepHasActiveOuterParam(st, actHost, actBuf)
				for _, sl := range st.EvolveSlots {
					if sl.IsBuf {
						if actBuf[sl.InitID] {
							active = true
						}
					} else if actHost[sl.InitID] {
						active = true
					}
				}
				if active {
					for i, sl := range st.EvolveSlots {
						if sl.IsBuf {
							if shapeHasFloat(sl.ElemShape) {
								actBuf[sl.OutID] = true
								if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
									actBuf[st.EvolveAnchorBufIDs[i]] = true
								}
							}
						} else if shapeHasFloat(sl.HostShape) {
							actHost[sl.OutID] = true
							if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
								actBuf[st.EvolveAnchorBufIDs[i]] = true
							}
						}
					}
				}
			}
		}
	}
	propagateStmtsAct(plan.Stmts)

	// 2. Build reverse sweep `bwdCoreBody` using `_dim_<dp>` for runtime dimensions and `ssa_<id>` for primal SSA values:
	var resList []string
	resList = append(resList, "tape", "dOut", "self", dOutName)
	for _, dp := range spec.DimParams {
		resList = append(resList, "_dim_"+dp)
	}
	for _, p := range spec.Params {
		resList = append(resList, p.Name)
	}
	baseReserved := collectGradReservedIdents(c, resList...)
	ssaName := func(id string) string { return "ssa_" + id }

	gBwdCore := newASTGenForCorpus(c, baseReserved)
	topHostGuards := computeLayHostStmtGuards(plan, plan.Stmts, collectLayValHostVarsSet(plan.Result))
	bwdScope := &layADScope{
		c:              c,
		shapeMap:       fullShapeMap,
		plan:           plan,
		actHost:        actHost,
		actBuf:         actBuf,
		fwdHost:        map[string]ast.Expr{},
		fwdBuf:         map[string]ast.Expr{},
		dimWit:         map[string]ast.Expr{},
		dimLenExp:      map[string]ast.Expr{},
		cotHost:        map[string][]ast.Expr{},
		cotBuf:         map[string][]layBufCotContrib{},
		hostStmtGuards: topHostGuards,
	}

	dimHostSet := map[string]string{}
	for dp, hv := range plan.DimHostVars {
		dimHostSet[hv] = dp
		bwdScope.fwdHost[hv] = astIdent("_dim_" + dp)
		bwdScope.dimLenExp[dp] = astIdent("_dim_" + dp)
		bwdScope.dimWit[dp] = astPrimD(ast.DialectScala, ast.OpIota, astIdent("_dim_"+dp))
	}
	for hv := range plan.HostShapes {
		if _, isDim := dimHostSet[hv]; !isDim {
			bwdScope.fwdHost[hv] = astIdent(ssaName(hv))
		}
	}
	for _, bid := range plan.BufOrder {
		meta := plan.Bufs[bid]
		bwdScope.fwdBuf[bid] = astIdent(ssaName(bid))
		dStr := meta.Dim.Display()
		if _, exists := bwdScope.dimWit[dStr]; !exists && meta.IsInput {
			bwdScope.dimWit[dStr] = astIdent(ssaName(bid))
			if len(meta.Dim.Atoms) == 1 {
				if _, okL := bwdScope.dimLenExp[meta.Dim.Atoms[0]]; !okL {
					bwdScope.dimLenExp[meta.Dim.Atoms[0]] = gBwdCore.prim(ast.OpSize, astIdent(ssaName(bid)))
				}
			}
		}
	}

	// Seed output cotangent `dOut` (embedding any `Struct.Cot` leaves back into internal `CotShape` leaves):
	if err := bwdScope.seedScalaResultCotangent(gBwdCore, plan.Result, spec.OutCotType, astIdent("__dOut_arg__")); err != nil {
		return nil, err
	}

	// Reverse sweep across `plan.Stmts`:
	if err := bwdScope.emitScalaBackwardStmts(gBwdCore, plan.Stmts); err != nil {
		return nil, err
	}

	// Pack active parameter cotangents (projecting internal `CotShape` leaves to Scala `Cot(Ti)` / `Struct.Cot`):
	var activeGradArgs []ast.Expr
	packLeafIdx := 0
	zeroCotTy := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
	for i, p := range spec.Params {
		anonPack := 0
		if !spec.ParamActive[i] {
			if _, err := bwdScope.packScalaParamCotangent(gBwdCore, p.Type, zeroCotTy, p.Name, nil, &anonPack, &packLeafIdx); err != nil {
				return nil, err
			}
			continue
		}
		ga, err := bwdScope.packScalaParamCotangent(gBwdCore, p.Type, spec.ParamCotTypes[i], p.Name, nil, &anonPack, &packLeafIdx)
		if err != nil {
			return nil, err
		}
		activeGradArgs = append(activeGradArgs, ga)
	}
	if len(activeGradArgs) == 0 && len(gradSD.Slots) == 1 {
		activeGradArgs = []ast.Expr{astZeroCot()}
	}
	gradCtorExpr := astLayShapeCtor(gradSD, activeGradArgs)
	bwdCoreBody := gBwdCore.finish(gradCtorExpr)

	// 3. Collect free `ssa_<id>` primal variables referenced in `bwdCoreBody` to build `Tape`:
	usedSSA := collectFreeSSAIdentsInBody(bwdCoreBody)

	type scalaTapeItem struct {
		ssaVar      string
		origHostVar string
		typeExpr    ast.TypeExpr
	}
	var tapeItems []scalaTapeItem
	seenTapeSSA := map[string]bool{}

	addTapeHostOrBuf := func(origID string, isBuf bool) {
		sv := ssaName(origID)
		if !usedSSA[sv] || seenTapeSSA[sv] {
			return
		}
		if isBuf {
			meta, ok := plan.Bufs[origID]
			if !ok || meta.Dim.HostVar != "" {
				return
			}
			elTy := ShapeToTypeExprWithMap(fullShapeMap, DefaultConcreteShape(meta.ElemShape))
			dimSpec := parseDimStringToSpec(meta.Dim.Display())
			te := ast.TypeExpr{
				Kind:     ast.TypeArray,
				Elem:     &elTy,
				Dim:      dimSpec,
				IsLayBuf: true,
			}
			if meta.Is2D {
				te.IsBuf2D = true
				te.RowsDim = parseDimStringToSpec(meta.RowsDim.Display())
				te.ColsDim = parseDimStringToSpec(meta.ColsDim.Display())
			}
			seenTapeSSA[sv] = true
			tapeItems = append(tapeItems, scalaTapeItem{ssaVar: sv, typeExpr: te})
		} else {
			if _, isDim := dimHostSet[origID]; isDim {
				return
			}
			sh, ok := plan.HostShapes[origID]
			if !ok || sh.Kind == KindZeroCot {
				return
			}
			seenTapeSSA[sv] = true
			tapeItems = append(tapeItems, scalaTapeItem{
				ssaVar:      sv,
				origHostVar: origID,
				typeExpr:    ShapeToTypeExprWithMap(fullShapeMap, DefaultConcreteShape(sh)),
			})
		}
	}

	for _, inABI := range plan.Inputs {
		addTapeHostOrBuf(inABI.Name, inABI.IsBuf)
	}
	var walkStmtOutputsForTape func(stmts []LayStmt)
	walkStmtOutputsForTape = func(stmts []LayStmt) {
		for _, st := range stmts {
			switch st.Kind {
			case LayStmtHost:
				addTapeHostOrBuf(st.OutHostVar, false)
			case LayStmtMatView, LayStmtCollect, LayStmtReduce2D, LayStmtScatterAdd:
				addTapeHostOrBuf(st.OutBufID, true)
			case LayStmtUnzip:
				for _, bid := range st.UnzipBufIDs {
					addTapeHostOrBuf(bid, true)
				}
			case LayStmtInject:
				addTapeHostOrBuf(st.OutHostVar, false)
			case LayStmtIf:
				for _, bs := range st.BranchSlots {
					addTapeHostOrBuf(bs.OutID, bs.IsBuf)
				}
			case LayStmtCustomGrad:
				var walkVal func(v LayVal)
				walkVal = func(v LayVal) {
					switch v.Kind {
					case LayValHost:
						addTapeHostOrBuf(v.HostVar, false)
					case LayValBuf:
						if v.View != nil && v.View.Kind == LayViewPhysical {
							addTapeHostOrBuf(v.View.BufID, true)
						}
					case LayValPair:
						walkVal(*v.Left)
						walkVal(*v.Right)
					case LayValContainer:
						for _, f := range v.Fields {
							walkVal(f)
						}
					}
				}
				walkVal(st.CustomOutVal)
				svTape := ssaName(st.CustomTapeID)
				if usedSSA[svTape] && !seenTapeSSA[svTape] {
					seenTapeSSA[svTape] = true
					ov := st.CustomGradSpec
					ovTapeSD := fullShapeMap[ov.TapeShapeName]
					dimMap := map[string]LayDim{}
					for i, dp := range ov.DimParams {
						dimMap[dp] = st.CustomDimArgs[i]
					}
					tArgs := make([]ast.DimSpec, len(ovTapeSD.DimParams))
					for i, dp := range ovTapeSD.DimParams {
						tArgs[i] = parseDimStringToSpec(dimMap[dp].Display())
					}
					tapeItems = append(tapeItems, scalaTapeItem{
						ssaVar:   svTape,
						typeExpr: ast.TypeExpr{Kind: ast.TypeNamed, Name: ov.TapeShapeName, TypeArgs: tArgs},
					})
				}
			case LayStmtLuSolve:
				addTapeHostOrBuf(st.OutBufID, true)
				aMeta := plan.Bufs[st.LuMatBufID]
				if st.LuDim.HostVar == "" && aMeta.Dim.HostVar == "" {
					luID := st.OutBufID + "_lu"
					pivID := st.OutBufID + "_piv"
					svLU := ssaName(luID)
					if usedSSA[svLU] && !seenTapeSSA[svLU] {
						seenTapeSSA[svLU] = true
						f64Ty := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f64"}
						nSpec := parseDimStringToSpec(st.LuDim.Display())
						tapeItems = append(tapeItems, scalaTapeItem{
							ssaVar: svLU,
							typeExpr: ast.TypeExpr{
								Kind:     ast.TypeArray,
								Elem:     &f64Ty,
								Dim:      parseDimStringToSpec(aMeta.Dim.Display()),
								IsLayBuf: true,
								IsBuf2D:  true,
								RowsDim:  nSpec,
								ColsDim:  nSpec,
							},
						})
					}
					svPiv := ssaName(pivID)
					if usedSSA[svPiv] && !seenTapeSSA[svPiv] {
						seenTapeSSA[svPiv] = true
						i32Ty := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "i32"}
						tapeItems = append(tapeItems, scalaTapeItem{
							ssaVar: svPiv,
							typeExpr: ast.TypeExpr{
								Kind:     ast.TypeArray,
								Elem:     &i32Ty,
								Dim:      parseDimStringToSpec(st.LuDim.Display()),
								IsLayBuf: true,
							},
						})
					}
				}
			case LayStmtLuFactor:
				addTapeHostOrBuf(st.OutBufID, true)
				addTapeHostOrBuf(st.LuOutPivBufID, true)
			case LayStmtLuSolveFactored:
				addTapeHostOrBuf(st.OutBufID, true)
			case LayStmtKrylov:
				addTapeHostOrBuf(st.OutBufID, true)
			case LayStmtConverge:
				for _, sl := range st.ConvSlots {
					addTapeHostOrBuf(sl.OutID, sl.IsBuf)
				}
			case LayStmtEvolve:
				for _, sl := range st.EvolveSlots {
					addTapeHostOrBuf(sl.OutID, sl.IsBuf)
				}
				for _, aid := range st.EvolveAnchorBufIDs {
					if aid != "" {
						addTapeHostOrBuf(aid, true)
					}
				}
				C := st.EvolveCheckpoints
				if C < 1 {
					C = 1
				}
				cSpec := parseDimStringToSpec(strconv.Itoa(C))
				for i, sl := range st.EvolveSlots {
					aid := evolveAnchorSSAID(st, i)
					svAnc := ssaName(aid)
					if !usedSSA[svAnc] || seenTapeSSA[svAnc] {
						continue
					}
					if sl.IsBuf {
						if sl.Dim.HostVar != "" {
							continue
						}
						elTy := ShapeToTypeExprWithMap(fullShapeMap, DefaultConcreteShape(sl.ElemShape))
						colsSpec := parseDimStringToSpec(sl.Dim.Display())
						prodAtoms := make([]string, 0, 1+len(colsSpec.Atoms))
						prodAtoms = append(prodAtoms, strconv.Itoa(C))
						prodAtoms = append(prodAtoms, colsSpec.Atoms...)
						seenTapeSSA[svAnc] = true
						tapeItems = append(tapeItems, scalaTapeItem{
							ssaVar: svAnc,
							typeExpr: ast.TypeExpr{
								Kind:     ast.TypeArray,
								Elem:     &elTy,
								Dim:      ast.DimSpec{Atoms: prodAtoms},
								IsLayBuf: true,
								IsBuf2D:  true,
								RowsDim:  cSpec,
								ColsDim:  colsSpec,
							},
						})
					} else {
						elTy := ShapeToTypeExprWithMap(fullShapeMap, DefaultConcreteShape(sl.HostShape))
						seenTapeSSA[svAnc] = true
						tapeItems = append(tapeItems, scalaTapeItem{
							ssaVar: svAnc,
							typeExpr: ast.TypeExpr{
								Kind:     ast.TypeArray,
								Elem:     &elTy,
								Dim:      cSpec,
								IsLayBuf: true,
							},
						})
					}
				}
			}
		}
	}
	walkStmtOutputsForTape(plan.Stmts)

	// Build `Tape` `ShapeDecl` keeping `spec.DimParams` in declaration order (because `scala_lay_mono` passes all
	// `spec.DimParams` as `TypeArgs` to synthesized `LayOpaqueTape`!):
	hasTape := len(tapeItems) > 0
	var tapeSlots []ast.SlotDecl
	var tapeSlotNames []string
	if !hasTape {
		zc := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
		tapeSlots = []ast.SlotDecl{{Name: "empty", Type: zc}}
		tapeSlotNames = []string{"empty"}
	} else {
		for i, ti := range tapeItems {
			sn := fmt.Sprintf("s%d", i+1)
			tapeSlots = append(tapeSlots, ast.SlotDecl{Name: sn, Type: ti.typeExpr})
			tapeSlotNames = append(tapeSlotNames, sn)
		}
	}
	tapeIsLay := len(spec.DimParams) > 0
	for _, sl := range tapeSlots {
		if shapeDeclHasLayBufSlot(ast.ShapeDecl{Slots: []ast.SlotDecl{sl}}) {
			tapeIsLay = true
		}
		if sl.Type.Kind == ast.TypeNamed {
			if subSD, ok := fullShapeMap[sl.Type.Name]; ok && shapeDeclIsLayContainer(subSD) {
				tapeIsLay = true
			}
		}
	}
	tapeShapeDecl := ast.ShapeDecl{
		Name:          spec.TapeShapeName,
		Module:        spec.Module,
		IsLay:         tapeIsLay,
		IsSynthesized: true,
		DimParams:     append([]string(nil), spec.DimParams...),
		Slots:         tapeSlots,
	}

	// 4. Assemble Combined `vjpBody` (pruning dead primal stages unused by `bwdCoreBody`):
	gPrimalVJP := newASTGenForCorpus(c, baseReserved)
	if err := emitScalaLayPrimalIntoGen(gPrimalVJP, fullShapeMap, plan, spec, ssaName, usedSSA); err != nil {
		return nil, err
	}
	vjpBwdSubst := map[string]ast.Expr{"__dOut_arg__": astIdent(dOutName)}
	gVJP := newASTGenForCorpus(c, baseReserved)
	keptTemps, keptStmts := pruneDeadPrimalStmts(gPrimalVJP.temps, gPrimalVJP.stmts, usedSSA)
	gVJP.temps = append(gVJP.temps, keptTemps...)
	gVJP.stmts = append(gVJP.stmts, keptStmts...)
	appendSubstitutedBody(gVJP, bwdCoreBody, vjpBwdSubst)
	vjpBody := gVJP.finish(substIdentsInExpr(bwdCoreBody.Result, vjpBwdSubst))

	// 5. Assemble Split `fwdBody`:
	gFwd := newASTGenForCorpus(c, baseReserved)
	if err := emitScalaLayPrimalIntoGen(gFwd, fullShapeMap, plan, spec, ssaName, usedSSA); err != nil {
		return nil, err
	}
	primalResFwd := reconstructLayValExpr(gFwd.dialect, plan.Result, ssaName)
	var tapeSlotExprs []ast.Expr
	if !hasTape {
		tapeSlotExprs = []ast.Expr{astZeroCot()}
	} else {
		ssaEnvFwd := make(map[string]ast.Expr, len(plan.HostShapes)+len(plan.DimHostVars))
		for hv := range plan.HostShapes {
			ssaEnvFwd[hv] = astIdent(ssaName(hv))
		}
		fwdDimWit := make(map[string]ast.Expr, len(plan.DimHostVars))
		for dp, hv := range plan.DimHostVars {
			ssaEnvFwd[hv] = astIdent(ssaName(hv))
			fwdDimWit[dp] = gFwd.prim(ast.OpIota, astIdent("_dim_"+dp))
		}
		fwdGuardCache := map[*fwdGuard]ast.Expr{}
		for _, ti := range tapeItems {
			slotExpr := astIdent(ti.ssaVar)
			if ti.origHostVar != "" && topHostGuards != nil {
				if fg := topHostGuards[ti.origHostVar]; fg != nil && fg.kind != fgTrue {
					hSh := DefaultConcreteShape(plan.HostShapes[ti.origHostVar])
					zExpr, zErr := buildZeroExpr(gFwd, hSh, fwdDimWit)
					if zErr != nil {
						return nil, zErr
					}
					if fg.kind == fgFalse {
						slotExpr = zExpr
					} else {
						condExpr := emitFwdGuardExpr(gFwd, ssaEnvFwd, fg, fwdGuardCache)
						slotExpr = gFwd.bind("ttg", emitGatedSelectOrIfExpr(gFwd, hSh, condExpr, slotExpr, zExpr))
					}
				}
			}
			tapeSlotExprs = append(tapeSlotExprs, slotExpr)
		}
	}
	fwdBody := gFwd.finish(astTuple2(primalResFwd, astLayShapeCtor(tapeShapeDecl, tapeSlotExprs)))

	// 6. Assemble Split `bwdBody`:
	gBwd := newASTGenForCorpus(c, baseReserved)
	bwdSubst := map[string]ast.Expr{"__dOut_arg__": astIdent("dOut")}
	for dp, hv := range plan.DimHostVars {
		bwdSubst[ssaName(hv)] = astIdent("_dim_" + dp)
	}
	for i, ti := range tapeItems {
		v := gBwd.bind("ts", astSlotRead(astIdent("tape"), tapeSlotNames[i]))
		bwdSubst[ti.ssaVar] = v
	}
	appendSubstitutedBody(gBwd, bwdCoreBody, bwdSubst)
	bwdBody := gBwd.finish(substIdentsInExpr(bwdCoreBody.Result, bwdSubst))

	return &layCompiledAD{
		vjpBody:       vjpBody,
		fwdBody:       fwdBody,
		bwdBody:       bwdBody,
		tapeShapeDecl: tapeShapeDecl,
		hasTape:       hasTape,
	}, nil
}

// =============================================================================
// Scala Stage Primal Re-Emission & Extended Backward Rules (`Unzip`, `Tabulate2D`, `CustomGrad`)
// =============================================================================

func emitScalaLayPrimalIntoGen(
	g *astGen,
	shapeMap map[string]ast.ShapeDecl,
	plan *LayKernelPlan,
	spec *ast.ScalaGradSpec,
	ssaName func(string) string,
	usedSSA map[string]bool,
) error {
	bindSSA := func(id string, expr ast.Expr) {
		v := ssaName(id)
		g.temps = append(g.temps, v)
		g.stmts = append(g.stmts, ast.AssignStmt{Var: v, Value: expr})
	}

	for _, dp := range spec.DimParams {
		if hv, ok := plan.DimHostVars[dp]; ok {
			bindSSA(hv, astIdent("_dim_"+dp))
		}
	}

	anonIn := 0
	unpackLeafIdx := 0
	var unpackParam func(ty ast.TypeExpr, expr ast.Expr, cPrefix string, subst map[string]LayDim) error
	unpackParam = func(ty ast.TypeExpr, expr ast.Expr, cPrefix string, subst map[string]LayDim) error {
		if ty.Kind == ast.TypeNamed {
			if sd, ok := shapeMap[ty.Name]; ok && shapeDeclIsLayContainer(sd) {
				childSubst := make(map[string]LayDim, len(sd.DimParams))
				for i, dp := range sd.DimParams {
					d, err := makeLayDimFromSpec(ty.TypeArgs[i], subst, &anonIn)
					if err != nil {
						return err
					}
					childSubst[dp] = d
				}
				bound := g.bind("pc", expr)
				for _, sl := range sd.Slots {
					if err := unpackParam(sl.Type, astSlotRead(bound, sl.Name), cPrefix+"_"+sl.Name, childSubst); err != nil {
						return err
					}
				}
				return nil
			}
		}
		tmpLower := &layLowerer{shapeMap: shapeMap}
		hasBuf, err := tmpLower.typeExprHasRuntimeBuffer(ty, subst)
		if err != nil {
			return err
		}
		if !hasBuf {
			bindSSA(plan.AllInputLeafIDs[unpackLeafIdx], expr)
			unpackLeafIdx++
			return nil
		}
		switch ty.Kind {
		case ast.TypeTuple:
			parts := g.unpackTuple(g.bind("pt", expr), len(ty.Tuple))
			for i := 0; i < len(ty.Tuple); i++ {
				if err := unpackParam(ty.Tuple[i], parts[i], fmt.Sprintf("%s_%d", cPrefix, i), subst); err != nil {
					return err
				}
			}
		case ast.TypeArray:
			_, _ = makeLayDimFromSpec(ty.Dim, subst, &anonIn)
			bindSSA(plan.AllInputLeafIDs[unpackLeafIdx], expr)
			unpackLeafIdx++
		}
		return nil
	}

	for _, p := range spec.Params {
		if err := unpackParam(p.Type, astIdent(p.Name), p.Name, nil); err != nil {
			return err
		}
	}

	return emitScalaLayStmtsPrimal(g, shapeMap, plan.Stmts, ssaName, usedSSA)
}

func bindLayValIntoSSAGen(g *astGen, v LayVal, expr ast.Expr, ssaName func(string) string) {
	bindSSA := func(id string, e ast.Expr) {
		sv := ssaName(id)
		g.temps = append(g.temps, sv)
		g.stmts = append(g.stmts, ast.AssignStmt{Var: sv, Value: e})
	}
	switch v.Kind {
	case LayValHost:
		bindSSA(v.HostVar, expr)
	case LayValBuf:
		if v.View != nil && v.View.Kind == LayViewPhysical {
			bindSSA(v.View.BufID, expr)
		}
	case LayValPair:
		children := layTupleValChildren(v)
		parts := g.unpackTuple(g.bind("cup", expr), len(children))
		for i, ch := range children {
			bindLayValIntoSSAGen(g, ch, parts[i], ssaName)
		}
	case LayValContainer:
		b := g.bind("cuc", expr)
		for i, sn := range v.SlotNames {
			bindLayValIntoSSAGen(g, v.Fields[i], astSlotRead(b, sn), ssaName)
		}
	}
}

func emitScalaLayStmtsPrimal(
	g *astGen,
	shapeMap map[string]ast.ShapeDecl,
	stmts []LayStmt,
	ssaName func(string) string,
	usedSSA map[string]bool,
) error {
	bindSSA := func(id string, expr ast.Expr) {
		v := ssaName(id)
		g.temps = append(g.temps, v)
		g.stmts = append(g.stmts, ast.AssignStmt{Var: v, Value: expr})
	}

	for _, st := range stmts {
		switch st.Kind {
		case LayStmtHost:
			subst := map[string]ast.Expr{}
			for _, hv := range st.HostInVars {
				subst[hv] = astIdent(ssaName(hv))
			}
			for _, bc := range st.HostBufCaps {
				subst[bc.VarName] = astIdent(ssaName(bc.BufID))
			}
			bindSSA(st.OutHostVar, substIdentsInExpr(st.HostExpr, subst))

		case LayStmtMatView:
			vwExpr := layBufViewToExpr(g.dialect, st.SrcView, ssaName)
			px := g.freshParam("mv")
			bindSSA(st.OutBufID, g.matMap(vwExpr,
				astBlock([]string{px}, ast.Body{Result: astIdent(px)}),
			))

		case LayStmtUnzip:
			subst := buildPlyCaptureSubst(st.HostCaps, st.BufCaps, ssaName)
			body := substIdentsInBody(st.PlyBody, subst, st.BlockPars)
			v0 := layBufViewToExpr(g.dialect, st.Views[0], ssaName)
			vw := v0
			if st.Views[0].Kind == LayViewPhysical {
				vw = g.prim(ast.OpView, v0)
			}
			var unzipExpr ast.Expr
			if len(st.BlockPars) == 1 && len(body.Assigns) == 0 && body.Result.Kind == ast.ExprIdent && body.Result.Sym == st.BlockPars[0] {
				unzipExpr = g.prim(ast.OpUnzipToBuf, vw)
			} else {
				mapped := g.prim(ast.OpMap, vw, astBlock(st.BlockPars, body))
				unzipExpr = g.prim(ast.OpUnzipToBuf, mapped)
			}
			pat := make([]string, len(st.UnzipBufIDs))
			for i, bid := range st.UnzipBufIDs {
				pat[i] = ssaName(bid)
				g.temps = append(g.temps, pat[i])
			}
			g.stmts = append(g.stmts, ast.AssignStmt{TuplePat: pat, Value: unzipExpr})

		case LayStmtCollect:
			subst := buildPlyCaptureSubst(st.HostCaps, st.BufCaps, ssaName)
			body := substIdentsInBody(st.PlyBody, subst, st.BlockPars)
			if isTabulate2DStmt(st) {
				r0 := layBufViewToExpr(g.dialect, st.Views[0].Base, ssaName)
				c0 := layBufViewToExpr(g.dialect, st.Views[1].Base, ssaName)
				bindSSA(st.OutBufID, g.prim(ast.OpTabulate2D, r0, c0, astBlock(st.BlockPars, body)))
			} else if len(st.Views) == 1 {
				v0 := layBufViewToExpr(g.dialect, st.Views[0], ssaName)
				bindSSA(st.OutBufID, g.matMap(v0, astBlock(st.BlockPars, body)))
			} else {
				v0 := layBufViewToExpr(g.dialect, st.Views[0], ssaName)
				v1 := layBufViewToExpr(g.dialect, st.Views[1], ssaName)
				bindSSA(st.OutBufID, g.zipMap(v0, v1, st.BlockPars[0], st.BlockPars[1], body))
			}

		case LayStmtInject:
			subst := buildPlyCaptureSubst(st.HostCaps, st.BufCaps, ssaName)
			body := substIdentsInBody(st.PlyBody, subst, st.BlockPars)
			v0 := layBufViewToExpr(g.dialect, st.Views[0], ssaName)
			bindSSA(st.OutHostVar, g.layFold(v0,
				astIdent(ssaName(st.InitHostVar)),
				astBlock(st.BlockPars, body),
			))

		case LayStmtReduce2D:
			subst := buildPlyCaptureSubst(st.HostCaps, st.BufCaps, ssaName)
			body := substIdentsInBody(st.PlyBody, subst, st.BlockPars)
			ov := layBufViewToExpr(g.dialect, st.OuterView, ssaName)
			iv := layBufViewToExpr(g.dialect, st.InnerView, ssaName)
			bindSSA(st.OutBufID, g.prim(ast.OpReduce2D, ov,
				iv,
				astIdent(ssaName(st.InitHostVar)),
				astBlock(st.BlockPars, body),
			))

		case LayStmtIf:
			gThen := g.subGen()
			if err := emitScalaLayStmtsPrimal(gThen, shapeMap, st.ThenStmts, ssaName, usedSSA); err != nil {
				return err
			}
			gElse := g.subGen()
			if err := emitScalaLayStmtsPrimal(gElse, shapeMap, st.ElseStmts, ssaName, usedSSA); err != nil {
				return err
			}
			if len(st.BranchSlots) == 0 {
				continue
			}
			thenExprs := make([]ast.Expr, len(st.BranchSlots))
			elseExprs := make([]ast.Expr, len(st.BranchSlots))
			for i, bs := range st.BranchSlots {
				thenExprs[i] = astIdent(ssaName(bs.ThenID))
				elseExprs[i] = astIdent(ssaName(bs.ElseID))
			}
			ifExpr := g.prim(ast.OpIf, astIdent(ssaName(st.CondHostVar)),
				astBlock(nil, gThen.finish(packExprTupleRight(thenExprs))),
				astBlock(nil, gElse.finish(packExprTupleRight(elseExprs))),
			)
			unpacked := unpackExprTupleRight(g, ifExpr, len(st.BranchSlots))
			for i, bs := range st.BranchSlots {
				bindSSA(bs.OutID, unpacked[i])
			}

		case LayStmtCustomGrad:
			ov := st.CustomGradSpec
			callArgs := make([]ast.Expr, len(st.CustomArgVals))
			for i, av := range st.CustomArgVals {
				callArgs[i] = reconstructLayValExpr(g.dialect, av, ssaName)
			}
			r := astIdent(ov.Module)
			if usedSSA != nil && !usedSSA[ssaName(st.CustomTapeID)] {
				callExpr := ast.Expr{
					Kind:         ast.ExprSend,
					Receiver:     &r,
					Selector:     ov.MonoPrimalSel,
					Args:         callArgs,
					SendKind:     ast.SendModuleMethod,
					TargetModule: ov.Module,
				}
				bindLayValIntoSSAGen(g, st.CustomOutVal, callExpr, ssaName)
			} else {
				fwdCall := ast.Expr{
					Kind:         ast.ExprSend,
					Receiver:     &r,
					Selector:     ov.FwdMethodSel,
					Args:         callArgs,
					SendKind:     ast.SendModuleMethod,
					TargetModule: ov.Module,
				}
				outE, tapeE := g.unpackPair(g.bind("cfwd", fwdCall))
				bindLayValIntoSSAGen(g, st.CustomOutVal, outE, ssaName)
				bindSSA(st.CustomTapeID, tapeE)
			}

		case LayStmtLuSolve:
			luID := st.OutBufID + "_lu"
			pivID := st.OutBufID + "_piv"
			if usedSSA == nil || usedSSA[ssaName(luID)] || usedSSA[ssaName(pivID)] {
				luPair := g.bind("luf", g.prim(ast.OpLuFactor, astIdent(ssaName(st.LuMatBufID))))
				luE, pivE := g.unpackPair(luPair)
				bindSSA(luID, luE)
				bindSSA(pivID, pivE)
				xE := g.prim(ast.OpLuSolveFactored, astIdent(ssaName(luID)), astIdent(ssaName(pivID)), astIdent(ssaName(st.LuRhsBufID)), astBool(false))
				bindSSA(st.OutBufID, xE)
			} else {
				bindSSA(st.OutBufID, g.prim(ast.OpLuSolve, astIdent(ssaName(st.LuMatBufID)), astIdent(ssaName(st.LuRhsBufID))))
			}

		case LayStmtLuFactor:
			luPair := g.bind("luf", g.prim(ast.OpLuFactor, astIdent(ssaName(st.LuMatBufID))))
			luE, pivE := g.unpackPair(luPair)
			bindSSA(st.OutBufID, luE)
			bindSSA(st.LuOutPivBufID, pivE)

		case LayStmtLuSolveFactored:
			xE := g.prim(ast.OpLuSolveFactored, astIdent(ssaName(st.LuMatBufID)), astIdent(ssaName(st.LuPivBufID)), astIdent(ssaName(st.LuRhsBufID)), astBool(st.LuTranspose))
			bindSSA(st.OutBufID, xE)

		case LayStmtKrylov:
			opClos, err := emitKrylovSubClosurePrimal(g, shapeMap, st.KrylovOpInBufID, st.KrylovOpOutBufID, st.KrylovOpStmts, ssaName, "kop")
			if err != nil {
				return err
			}
			preClos, err := emitKrylovSubClosurePrimal(g, shapeMap, st.KrylovPreInBufID, st.KrylovPreOutBufID, st.KrylovPreStmts, ssaName, "kpr")
			if err != nil {
				return err
			}
			kOp := ast.OpPcg
			if st.KrylovIsBiCGSTAB {
				kOp = ast.OpBicgstab
			}
			bindSSA(st.OutBufID, g.prim(kOp,
				astIdent(ssaName(st.KrylovRhsBufID)),
				astIdent(ssaName(st.KrylovX0BufID)),
				astIdent(ssaName(st.KrylovTolHostVar)),
				astIdent(ssaName(st.KrylovMaxItersHostVar)),
				opClos,
				preClos,
			))

		case LayStmtConverge:
			initExpr := reconstructLayValExpr(g.dialect, st.ConvInitVal, ssaName)
			pX := g.freshParam("cvx")
			localH, localB := collectScalaDefinedIDsInStmts(st.ConvStepStmts)
			for _, sl := range st.ConvSlots {
				if sl.IsBuf {
					localB[sl.InID] = true
				} else {
					localH[sl.InID] = true
				}
			}
			pref := g.freshParam("cvp") + "_"
			stepSSA := func(id string) string {
				if localH[id] || localB[id] {
					return pref + id
				}
				return ssaName(id)
			}
			sg := g.subGen()
			bindLayValIntoSSAGen(sg, st.ConvInVal, astIdent(pX), stepSSA)
			if err := emitScalaLayStmtsPrimal(sg, shapeMap, st.ConvStepStmts, stepSSA, nil); err != nil {
				return err
			}
			nextExpr := reconstructLayValExpr(g.dialect, st.ConvNextVal, stepSSA)
			var convExpr ast.Expr
			if st.ConvIsSolves {
				stepClos := astBlock([]string{pX}, sg.finish(nextExpr))
				convExpr = g.prim(ast.OpLaySolves,
					initExpr,
					astIdent(ssaName(st.ConvTolHostVar)),
					astIdent(ssaName(st.ConvMaxItersHostVar)),
					stepClos,
				)
			} else {
				resExpr := astIdent(stepSSA(st.ConvResHostVar))
				stepClos := astBlock([]string{pX}, sg.finish(astTuple2(nextExpr, resExpr)))
				convExpr = g.prim(ast.OpConverge,
					initExpr,
					astIdent(ssaName(st.ConvTolHostVar)),
					astIdent(ssaName(st.ConvMaxItersHostVar)),
					stepClos,
				)
			}
			bindLayValIntoSSAGen(g, st.ConvOutVal, convExpr, ssaName)

		case LayStmtScatterAdd:
			subst := buildPlyCaptureSubst(st.HostCaps, st.BufCaps, ssaName)
			body := substIdentsInBody(st.PlyBody, subst, st.BlockPars)
			srcExpr := layBufViewToExpr(g.dialect, st.Views[0], ssaName)
			bindSSA(st.OutBufID, g.prim(ast.OpScatterAdd,
				astIdent(ssaName(st.ScatterDestBufID)),
				srcExpr,
				astBlock(st.BlockPars, body),
			))

		case LayStmtEvolve:
			initExpr := reconstructLayValExpr(g.dialect, st.EvolveInitVal, ssaName)
			pS := g.freshParam("evs")
			localH, localB := collectScalaDefinedIDsInStmts(st.EvolveStepStmts)
			for _, sl := range st.EvolveSlots {
				if sl.IsBuf {
					localB[sl.InID] = true
				} else {
					localH[sl.InID] = true
				}
			}
			pref := g.freshParam("evp") + "_"
			stepSSA := func(id string) string {
				if localH[id] || localB[id] {
					return pref + id
				}
				return ssaName(id)
			}
			sg := g.subGen()
			bindLayValIntoSSAGen(sg, st.EvolveInVal, astIdent(pS), stepSSA)
			if err := emitScalaLayStmtsPrimal(sg, shapeMap, st.EvolveStepStmts, stepSSA, map[string]bool{}); err != nil {
				return err
			}
			nextExpr := reconstructLayValExpr(g.dialect, st.EvolveNextVal, stepSSA)
			stepClos := astBlock([]string{pS}, sg.finish(nextExpr))
			hasUserAnchors := len(st.EvolveAnchorBufIDs) == len(st.EvolveSlots) && len(st.EvolveAnchorBufIDs) > 0
			needInternalAnchors := usedSSA == nil
			if !needInternalAnchors {
				for i := range st.EvolveSlots {
					if usedSSA[ssaName(evolveAnchorSSAID(st, i))] {
						needInternalAnchors = true
						break
					}
				}
			}
			if hasUserAnchors || needInternalAnchors {
				evPair := g.bind("evcp", g.prim(ast.OpEvolveCheckpointed,
					initExpr,
					astIdent(ssaName(st.EvolveStepsHostVar)),
					astInt(st.EvolveCheckpoints),
					stepClos,
				))
				outExpr, ancPack := g.unpackPair(evPair)
				bindLayValIntoSSAGen(g, st.EvolveOutVal, outExpr, ssaName)
				ancParts := unpackExprTupleRight(g, ancPack, len(st.EvolveSlots))
				for i := range st.EvolveSlots {
					if hasUserAnchors {
						bindSSA(st.EvolveAnchorBufIDs[i], ancParts[i])
						if needInternalAnchors {
							bindSSA(evolveAnchorSSAID(st, i), astIdent(ssaName(st.EvolveAnchorBufIDs[i])))
						}
					} else {
						bindSSA(evolveAnchorSSAID(st, i), ancParts[i])
					}
				}
			} else {
				evExpr := g.prim(ast.OpEvolve,
					initExpr,
					astIdent(ssaName(st.EvolveStepsHostVar)),
					astInt(st.EvolveCheckpoints),
					stepClos,
				)
				bindLayValIntoSSAGen(g, st.EvolveOutVal, evExpr, ssaName)
			}

		case LayStmtEvolveBwd:
			return fmt.Errorf("@grad does not support differentiating internal op Solver.evolveBwd; differentiate Solver.evolve instead")
		}
	}
	return nil
}

func (s *layADScope) seedScalaResultCotangent(g *astGen, res LayVal, scalaCotTy ast.TypeExpr, dOutExpr ast.Expr) error {
	switch res.Kind {
	case LayValHost:
		if !s.actHost[res.HostVar] || !shapeHasFloat(res.HostShape) {
			return nil
		}
		anon := 0
		scalaSh, err := resolveTypeExprRec(s.shapeMap, scalaCotTy, nil, nil, KindFloat, &anon, true)
		if err != nil {
			return err
		}
		internalSh := CotShape(DefaultConcreteShape(res.HostShape))
		embedded, err := embedScalaCotToInternalCotExpr(g, g.bind("dh", dOutExpr), DefaultConcreteShape(scalaSh), internalSh, nil)
		if err != nil {
			return err
		}
		s.addHostCot(res.HostVar, embedded)
		return nil

	case LayValBuf:
		if !shapeHasFloat(res.View.ElemShape) {
			return nil
		}
		bound := g.bind("db", dOutExpr)
		internalElem := CotShape(DefaultConcreteShape(res.View.ElemShape))
		if scalaCotTy.Kind == ast.TypeArray && scalaCotTy.Elem != nil {
			anon := 0
			scalaElem, err := resolveTypeExprRec(s.shapeMap, *scalaCotTy.Elem, nil, nil, KindFloat, &anon, true)
			if err == nil && !DefaultConcreteShape(scalaElem).Equal(internalElem) {
				pe := g.freshParam("emb")
				sg := g.subGen()
				embEl, err := embedScalaCotToInternalCotExpr(sg, astIdent(pe), DefaultConcreteShape(scalaElem), internalElem, nil)
				if err != nil {
					return err
				}
				bound = g.bind("dbemb", g.matMap(bound, astBlock([]string{pe}, sg.finish(embEl))))
			}
		}
		s.propagateViewCot(g, res.View, bound, nil, nil)
		return nil

	case LayValPair:
		children := layTupleValChildren(res)
		parts := g.unpackTuple(g.bind("dp", dOutExpr), len(children))
		for i, ch := range children {
			var elTy ast.TypeExpr
			if scalaCotTy.Kind == ast.TypeTuple && i < len(scalaCotTy.Tuple) {
				elTy = scalaCotTy.Tuple[i]
			}
			if err := s.seedScalaResultCotangent(g, ch, elTy, parts[i]); err != nil {
				return err
			}
		}
		return nil

	case LayValContainer:
		bound := g.bind("dc", dOutExpr)
		cotSD, okCot := s.shapeMap[scalaCotTy.Name]
		if !okCot {
			return fmt.Errorf("internal error: missing cotangent container shape %q", scalaCotTy.Name)
		}
		cotFieldByName := map[string]ast.TypeExpr{}
		for _, csl := range cotSD.Slots {
			cotFieldByName[csl.Name] = csl.Type
		}
		for i, sn := range res.SlotNames {
			cTy, kept := cotFieldByName[sn]
			if !kept {
				continue
			}
			if err := s.seedScalaResultCotangent(g, res.Fields[i], cTy, astSlotRead(bound, sn)); err != nil {
				return err
			}
		}
		return nil
	}
	return nil
}

func (s *layADScope) packScalaParamCotangent(
	g *astGen,
	primalTy ast.TypeExpr,
	cotTy ast.TypeExpr,
	cPrefix string,
	subst map[string]LayDim,
	anonCounter *int,
	leafIdx *int,
) (ast.Expr, error) {
	isZeroCot := cotTy.Kind == ast.TypeBuiltin && cotTy.Name == "ZeroCot"
	zTy := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
	if primalTy.Kind == ast.TypeNamed {
		if sd, ok := s.shapeMap[primalTy.Name]; ok && shapeDeclIsLayContainer(sd) {
			childSubst := make(map[string]LayDim, len(sd.DimParams))
			for i, dp := range sd.DimParams {
				d, err := makeLayDimFromSpec(primalTy.TypeArgs[i], subst, anonCounter)
				if err != nil {
					return ast.Expr{}, err
				}
				childSubst[dp] = d
			}
			if isZeroCot {
				for _, psl := range sd.Slots {
					if _, err := s.packScalaParamCotangent(g, psl.Type, zTy, cPrefix+"_"+psl.Name, childSubst, anonCounter, leafIdx); err != nil {
						return ast.Expr{}, err
					}
				}
				return astZeroCot(), nil
			}
			cotSD, okCot := s.shapeMap[cotTy.Name]
			if !okCot {
				return ast.Expr{}, fmt.Errorf("internal error: missing cotangent container shape %q", cotTy.Name)
			}
			cotSlotByName := make(map[string]ast.TypeExpr, len(cotSD.Slots))
			for _, csl := range cotSD.Slots {
				cotSlotByName[csl.Name] = csl.Type
			}
			packedByName := make(map[string]ast.Expr, len(cotSD.Slots))
			for _, psl := range sd.Slots {
				cSlTy, hasCotSlot := cotSlotByName[psl.Name]
				if !hasCotSlot {
					cSlTy = zTy
				}
				fa, err := s.packScalaParamCotangent(g, psl.Type, cSlTy, cPrefix+"_"+psl.Name, childSubst, anonCounter, leafIdx)
				if err != nil {
					return ast.Expr{}, err
				}
				if hasCotSlot {
					packedByName[psl.Name] = fa
				}
			}
			args := make([]ast.Expr, len(cotSD.Slots))
			for i, csl := range cotSD.Slots {
				if fa, ok := packedByName[csl.Name]; ok {
					args[i] = fa
				} else {
					args[i] = astZeroCot()
				}
			}
			return astLayShapeCtor(cotSD, args), nil
		}
	}

	tmpLower := &layLowerer{shapeMap: s.shapeMap}
	hasBuf, err := tmpLower.typeExprHasRuntimeBuffer(primalTy, subst)
	if err != nil {
		return ast.Expr{}, err
	}
	if !hasBuf {
		id := s.plan.AllInputLeafIDs[*leafIdx]
		*leafIdx++
		if isZeroCot {
			return astZeroCot(), nil
		}
		expr, _, err := s.materializeHostCot(g, id)
		if err != nil {
			return ast.Expr{}, err
		}
		anon := 0
		scalaSh, err := resolveTypeExprRec(s.shapeMap, cotTy, nil, nil, KindFloat, &anon, true)
		if err != nil {
			return ast.Expr{}, err
		}
		internalSh := CotShape(DefaultConcreteShape(s.plan.HostShapes[id]))
		return projectInternalCotToScalaCotExpr(g, expr, internalSh, DefaultConcreteShape(scalaSh)), nil
	}

	switch primalTy.Kind {
	case ast.TypeTuple:
		parts := make([]ast.Expr, len(primalTy.Tuple))
		for i, el := range primalTy.Tuple {
			var elCot ast.TypeExpr
			if !isZeroCot && cotTy.Kind == ast.TypeTuple && i < len(cotTy.Tuple) {
				elCot = cotTy.Tuple[i]
			} else {
				elCot = zTy
			}
			pe, err := s.packScalaParamCotangent(g, el, elCot, fmt.Sprintf("%s_%d", cPrefix, i), subst, anonCounter, leafIdx)
			if err != nil {
				return ast.Expr{}, err
			}
			parts[i] = pe
		}
		if isZeroCot {
			return astZeroCot(), nil
		}
		return astMakeTuple(parts), nil

	case ast.TypeArray:
		_, _ = makeLayDimFromSpec(primalTy.Dim, subst, anonCounter)
		id := s.plan.AllInputLeafIDs[*leafIdx]
		*leafIdx++
		if isZeroCot {
			return astZeroCot(), nil
		}
		bufExpr, _, err := s.materializeBufCot(g, id)
		if err != nil {
			return ast.Expr{}, err
		}
		meta := s.plan.Bufs[id]
		internalElem := CotShape(DefaultConcreteShape(meta.ElemShape))
		if cotTy.Kind == ast.TypeArray && cotTy.Elem != nil {
			anon := 0
			scalaElem, err := resolveTypeExprRec(s.shapeMap, *cotTy.Elem, nil, nil, KindFloat, &anon, true)
			if err == nil && !DefaultConcreteShape(scalaElem).Equal(internalElem) {
				pe := g.freshParam("prj")
				sg := g.subGen()
				prjEl := projectInternalCotToScalaCotExpr(sg, astIdent(pe), internalElem, DefaultConcreteShape(scalaElem))
				bufExpr = g.bind("dbprj", g.matMap(bufExpr, astBlock([]string{pe}, sg.finish(prjEl))))
			}
		}
		if cotTy.IsBuf2D {
			// If parameter was `Buf2D[T, M, N]`, reshape `bufExpr` via `tabulate2d` over `(0 until M, 0 until N)`!
			rDim, _ := makeLayDimFromSpec(cotTy.RowsDim, subst, nil)
			cDim, _ := makeLayDimFromSpec(cotTy.ColsDim, subst, nil)
			rLen, err := s.dimLenScalarExpr(g, rDim)
			if err != nil {
				return ast.Expr{}, err
			}
			cLen, err := s.dimLenScalarExpr(g, cDim)
			if err != nil {
				return ast.Expr{}, err
			}
			cLenVar := g.bind("clen", cLen)
			flatBufVar := g.bindAlways("fmat", bufExpr)
			pi := g.freshParam("ri")
			pj := g.freshParam("cj")
			flatIdx := g.prim(ast.OpAdd, g.prim(ast.OpMul, astIdent(pi), cLenVar), astIdent(pj))
			bufExpr = g.bind("mat2d", g.prim(ast.OpTabulate2D,
				g.prim(ast.OpIota, rLen),
				g.prim(ast.OpIota, cLenVar),
				astBlock([]string{pi, pj}, ast.Body{Result: g.prim(ast.OpAt, astIdent(flatBufVar), flatIdx)}),
			))
		}
		return bufExpr, nil
	}
	return astZeroCot(), nil
}

func (s *layADScope) dimLenScalarExpr(g *astGen, dim LayDim) (ast.Expr, error) {
	if dim.Concrete > 0 {
		return astInt(dim.Concrete), nil
	}
	if dim.HostVar != "" {
		return s.fwdHost[dim.HostVar], nil
	}
	var prod ast.Expr
	hasProd := false
	for _, a := range dim.Atoms {
		var term ast.Expr
		if lit, err := strconv.Atoi(a); err == nil {
			term = astInt(lit)
		} else if le, ok := s.dimLenExp[a]; ok {
			term = le
		} else if w, ok := s.dimWit[a]; ok {
			term = g.prim(ast.OpSize, w)
		} else {
			return ast.Expr{}, fmt.Errorf("missing runtime dimension length for %q", dim.Display())
		}
		if !hasProd {
			prod = term
			hasProd = true
		} else {
			prod = g.prim(ast.OpMul, prod, term)
		}
	}
	return prod, nil
}

func (s *layADScope) emitScalaBackwardStmts(g *astGen, stmts []LayStmt) error {
	for idx := len(stmts) - 1; idx >= 0; idx-- {
		st := stmts[idx]
		switch st.Kind {
		case LayStmtHost:
			if err := s.emitBwdHost(g, st); err != nil {
				return err
			}
		case LayStmtMatView:
			if len(s.cotBuf[st.OutBufID]) == 0 {
				continue
			}
			dOutBuf, hasCot, err := s.materializeBufCot(g, st.OutBufID)
			if err != nil {
				return err
			}
			if hasCot {
				s.propagateViewCot(g, st.SrcView, dOutBuf, nil, nil)
			}
		case LayStmtUnzip:
			if err := s.emitBwdUnzip(g, st); err != nil {
				return err
			}
		case LayStmtCollect:
			if len(s.cotBuf[st.OutBufID]) == 0 {
				continue
			}
			if isTabulate2DStmt(st) {
				if err := s.emitBwdTabulate2D(g, st); err != nil {
					return err
				}
			} else {
				if err := s.emitBwdCollect(g, st); err != nil {
					return err
				}
			}
		case LayStmtInject:
			if err := s.emitBwdInject(g, st); err != nil {
				return err
			}
		case LayStmtReduce2D:
			if len(s.cotBuf[st.OutBufID]) == 0 {
				continue
			}
			if err := s.emitBwdReduce2D(g, st); err != nil {
				return err
			}
		case LayStmtIf:
			if err := s.emitBwdScalaIf(g, st); err != nil {
				return err
			}
		case LayStmtCustomGrad:
			if err := s.emitBwdStageCustomGrad(g, st); err != nil {
				return err
			}
		case LayStmtLuSolve:
			if len(s.cotBuf[st.OutBufID]) == 0 {
				continue
			}
			if err := s.emitBwdLuSolve(g, st); err != nil {
				return err
			}
		case LayStmtLuFactor:
			if s.actBuf[st.LuMatBufID] || len(s.cotBuf[st.OutBufID]) > 0 {
				return fmt.Errorf("@grad does not support direct differentiation of internal op Solver.luFactor; differentiate Solver.luSolve instead")
			}
		case LayStmtLuSolveFactored:
			if err := s.emitBwdLuSolveFactored(g, st); err != nil {
				return err
			}
		case LayStmtKrylov:
			if len(s.cotBuf[st.OutBufID]) == 0 {
				continue
			}
			if err := s.emitBwdKrylov(g, st); err != nil {
				return err
			}
		case LayStmtConverge:
			if st.ConvIsSolves {
				if err := s.emitBwdSolves(g, st); err != nil {
					return err
				}
			} else {
				if err := s.emitBwdConverge(g, st); err != nil {
					return err
				}
			}
		case LayStmtScatterAdd:
			if len(s.cotBuf[st.OutBufID]) == 0 {
				continue
			}
			if err := s.emitBwdScatterAdd(g, st); err != nil {
				return err
			}
		case LayStmtEvolve:
			for _, aid := range st.EvolveAnchorBufIDs {
				if aid != "" && len(s.cotBuf[aid]) > 0 {
					return fmt.Errorf("@grad does not support direct differentiation through Solver.evolveCheckpointed anchors; differentiate Solver.evolve instead")
				}
			}
			if err := s.emitBwdEvolve(g, st); err != nil {
				return err
			}
		case LayStmtEvolveBwd:
			return fmt.Errorf("@grad does not support differentiating internal op Solver.evolveBwd; differentiate Solver.evolve instead")
		}
	}
	return nil
}

func (s *layADScope) emitBwdUnzip(g *astGen, st LayStmt) error {
	arity := len(st.UnzipBufIDs)
	slotExprs := make([]ast.Expr, arity)
	slotHas := make([]bool, arity)
	var zippedCotBufs []ast.Expr
	var zippedSlotIdx []int
	for j, bid := range st.UnzipBufIDs {
		if !s.actBuf[bid] || len(s.cotBuf[bid]) == 0 {
			continue
		}
		ce, has, err := s.materializeBufCot(g, bid)
		if err != nil {
			return err
		}
		if has {
			slotHas[j] = true
			slotExprs[j] = ce
			zippedCotBufs = append(zippedCotBufs, ce)
			zippedSlotIdx = append(zippedSlotIdx, j)
		}
	}
	if len(zippedCotBufs) == 0 {
		return nil
	}

	inView := st.Views[0]
	parSh := DefaultConcreteShape(inView.ElemShape)
	viewAct := s.viewHasActiveLeaf(inView) && CotShape(parSh).Kind != KindZeroCot
	outTupleSh := TupleShape(st.UnzipElemShapes)

	ad, activeCapIdx, activeCapCotShapes, err := s.lowerPlyBlockAD(
		st.PlyBody, st.BlockPars, []Shape{parSh}, []bool{viewAct},
		st.HostCaps, st.HostCapShapes, st.BufCaps, outTupleSh, "unzipToBuf",
	)
	if err != nil {
		return err
	}
	hasActiveBufCap := s.hasActiveScatterBufCap(st.BufCaps)
	if !viewAct && len(activeCapIdx) == 0 && !hasActiveBufCap {
		return nil
	}

	needsPrimal := len(ad.TapeShapes) > 0
	var inViews []ast.Expr
	if needsPrimal {
		inViews = append(inViews, layBufViewToExpr(g.dialect, inView, func(id string) string { return s.fwdIdent(id) }))
	}
	inViews = append(inViews, zippedCotBufs...)
	zippedIn := packViewsZipRight(g.dialect, inViews)

	emitAllUnzipGrads := func(eg *astGen, zExpr ast.Expr) ([]ast.Expr, error) {
		parts := unpackExprTupleRight(eg, zExpr, len(inViews))
		partOff := 0
		var tapes []ast.Expr
		if needsPrimal {
			fwdIns := []ast.Expr{parts[0]}
			partOff = 1
			for _, hc := range st.HostCaps {
				fwdIns = append(fwdIns, s.fwdHost[hc])
			}
			for _, bc := range st.BufCaps {
				fwdIns = append(fwdIns, s.fwdBuf[bc.BufID])
			}
			var err error
			_, tapes, err = ad.emitFwd(eg, fwdIns)
			if err != nil {
				return nil, err
			}
		}
		dElems := make([]ast.Expr, arity)
		kAct := 0
		for j := 0; j < arity; j++ {
			if slotHas[j] && kAct < len(zippedSlotIdx) && zippedSlotIdx[kAct] == j {
				dElems[j] = parts[partOff+kAct]
				kAct++
			} else {
				cSh := CotShape(DefaultConcreteShape(st.UnzipElemShapes[j]))
				if cSh.Kind == KindZeroCot {
					dElems[j] = astZeroCot()
				} else {
					zEl, err := buildZeroExpr(eg, cSh, nil)
					if err != nil {
						return nil, err
					}
					dElems[j] = zEl
				}
			}
		}
		return ad.emitBwd(eg, tapes, astMakeTuple(dElems), nil)
	}

	buildElemBwd := func(eg *astGen, zExpr ast.Expr) (ast.Expr, []ast.Expr, error) {
		grads, err := emitAllUnzipGrads(eg, zExpr)
		if err != nil {
			return ast.Expr{}, nil, err
		}
		var vCot ast.Expr
		if viewAct {
			vCot = grads[0]
		}
		capCots := make([]ast.Expr, len(activeCapIdx))
		for k, ci := range activeCapIdx {
			capCots[k] = grads[1+ci]
		}
		return vCot, capCots, nil
	}

	if !viewAct {
		if len(activeCapIdx) > 0 {
			capsTupleSh := TupleShapeOrSingle(activeCapCotShapes)
			zInit, err := buildZeroExpr(g, capsTupleSh, nil)
			if err != nil {
				return err
			}
			pAcc := g.freshParam("cacc")
			pZ := g.freshParam("cz")
			sg := g.subGen()
			_, capCots, err := buildElemBwd(sg, astIdent(pZ))
			if err != nil {
				return err
			}
			stepSum := buildAddCotExpr(sg, capsTupleSh, astIdent(pAcc), packExprTupleRight(capCots))
			reduced := g.bind("dcaps", g.layFold(zippedIn, zInit, astBlock([]string{pAcc, pZ}, sg.finish(stepSum))))
			unpacked := unpackExprTupleRight(g, reduced, len(activeCapIdx))
			for k, ci := range activeCapIdx {
				s.addHostCot(st.HostCaps[ci], unpacked[k])
			}
		}
		return s.emitActiveBufCapScatters(g, ad, st.BufCaps, 1+len(st.HostCaps), zippedIn, emitAllUnzipGrads)
	}

	pZ := g.freshParam("cz")
	sg := g.subGen()
	vCot, capCots, err := buildElemBwd(sg, astIdent(pZ))
	if err != nil {
		return err
	}
	var allSlots []ast.Expr
	allSlots = append(allSlots, vCot)
	allSlots = append(allSlots, capCots...)
	totalSlots := len(allSlots)
	bwdBuf := g.bind("dunz", g.matMap(zippedIn, astBlock([]string{pZ}, sg.finish(packExprTupleRight(allSlots)))))
	var vProj func(eg *astGen, el ast.Expr) ast.Expr
	if totalSlots > 1 {
		vProj = func(eg *astGen, el ast.Expr) ast.Expr {
			return unpackExprTupleSlotRight(eg, el, totalSlots, 0)
		}
	}
	s.propagateViewCot(g, inView, bwdBuf, vProj, nil)
	if len(activeCapIdx) > 0 {
		capsTupleSh := TupleShapeOrSingle(activeCapCotShapes)
		zInit, err := buildZeroExpr(g, capsTupleSh, nil)
		if err != nil {
			return err
		}
		pAcc := g.freshParam("cacc")
		pEl := g.freshParam("cel")
		rg := g.subGen()
		capParts := make([]ast.Expr, len(activeCapIdx))
		for k := range activeCapIdx {
			capParts[k] = unpackExprTupleSlotRight(rg, astIdent(pEl), totalSlots, 1+k)
		}
		reduced := g.bind("dcaps", g.layFold(bwdBuf, zInit,
			astBlock([]string{pAcc, pEl}, rg.finish(buildAddCotExpr(rg, capsTupleSh, astIdent(pAcc), packExprTupleRight(capParts)))),
		))
		unpacked := unpackExprTupleRight(g, reduced, len(activeCapIdx))
		for k, ci := range activeCapIdx {
			s.addHostCot(st.HostCaps[ci], unpacked[k])
		}
	}
	return s.emitActiveBufCapScatters(g, ad, st.BufCaps, 1+len(st.HostCaps), zippedIn, emitAllUnzipGrads)
}

func (s *layADScope) emitBwdScatterAdd(g *astGen, st LayStmt) error {
	dOutBuf, hasCot, err := s.materializeBufCot(g, st.OutBufID)
	if err != nil || !hasCot {
		return err
	}
	if s.actBuf[st.ScatterDestBufID] {
		s.cotBuf[st.ScatterDestBufID] = append(s.cotBuf[st.ScatterDestBufID], layBufCotContrib{srcBufExpr: dOutBuf})
	}

	srcView := st.Views[0]
	srcSh := DefaultConcreteShape(srcView.ElemShape)
	viewAct := s.viewHasActiveLeaf(srcView) && CotShape(srcSh).Kind != KindZeroCot

	ad, activeCapIdx, activeCapCotShapes, err := s.lowerPlyBlockAD(
		st.PlyBody, st.BlockPars, []Shape{srcSh}, []bool{viewAct},
		st.HostCaps, st.HostCapShapes, st.BufCaps, st.ScatterPairShape, "scatterAdd",
	)
	if err != nil {
		return err
	}
	hasActiveBufCap := s.hasActiveScatterBufCap(st.BufCaps)
	if !viewAct && len(activeCapIdx) == 0 && !hasActiveBufCap {
		return nil
	}

	srcViewExpr := layBufViewToExpr(g.dialect, srcView, func(id string) string { return s.fwdIdent(id) })
	dOutVar := g.bindAlways("dscout", dOutBuf)

	emitAllGrads := func(eg *astGen, xExpr ast.Expr) ([]ast.Expr, error) {
		fwdIns := []ast.Expr{xExpr}
		for _, hc := range st.HostCaps {
			fwdIns = append(fwdIns, s.fwdHost[hc])
		}
		for _, bc := range st.BufCaps {
			fwdIns = append(fwdIns, s.fwdBuf[bc.BufID])
		}
		fwdOut, tapes, err := ad.emitFwd(eg, fwdIns)
		if err != nil {
			return nil, err
		}
		var dF ast.Expr
		if !st.ScatterIsArr {
			idxE, _ := eg.unpackPair(eg.bind("scfp", fwdOut))
			dDelta := eg.bind("scdg", eg.prim(ast.OpAt, astIdent(dOutVar), idxE))
			dF = astTuple2(astZeroCot(), dDelta)
		} else {
			arrB := eg.bind("scfa", fwdOut)
			dPairs := make([]ast.Expr, st.ScatterK)
			for k := 0; k < st.ScatterK; k++ {
				pk := eg.bind("scfp", eg.prim(ast.OpAt, arrB, astInt(k)))
				idxK, _ := eg.unpackPair(pk)
				dDeltaK := eg.bind("scdg", eg.prim(ast.OpAt, astIdent(dOutVar), idxK))
				dPairs[k] = astTuple2(astZeroCot(), dDeltaK)
			}
			dF = ast.MakePrimSend(eg.dialect, ast.OpArrLit, nil, dPairs...)
		}
		return ad.emitBwd(eg, tapes, dF, nil)
	}

	buildElemBwd := func(eg *astGen, xExpr ast.Expr) (ast.Expr, []ast.Expr, error) {
		grads, err := emitAllGrads(eg, xExpr)
		if err != nil {
			return ast.Expr{}, nil, err
		}
		var vCot ast.Expr
		if viewAct {
			vCot = grads[0]
		}
		capCots := make([]ast.Expr, len(activeCapIdx))
		for k, ci := range activeCapIdx {
			capCots[k] = grads[1+ci]
		}
		return vCot, capCots, nil
	}

	if !viewAct {
		if len(activeCapIdx) > 0 {
			capsTupleSh := TupleShapeOrSingle(activeCapCotShapes)
			zInit, err := buildZeroExpr(g, capsTupleSh, nil)
			if err != nil {
				return err
			}
			pAcc := g.freshParam("sacc")
			pX := g.freshParam("sx")
			sg := g.subGen()
			_, capCots, err := buildElemBwd(sg, astIdent(pX))
			if err != nil {
				return err
			}
			stepSum := buildAddCotExpr(sg, capsTupleSh, astIdent(pAcc), packExprTupleRight(capCots))
			reduced := g.bind("dcaps", g.layFold(srcViewExpr, zInit, astBlock([]string{pAcc, pX}, sg.finish(stepSum))))
			unpacked := unpackExprTupleRight(g, reduced, len(activeCapIdx))
			for k, ci := range activeCapIdx {
				s.addHostCot(st.HostCaps[ci], unpacked[k])
			}
		}
		return s.emitActiveBufCapScatters(g, ad, st.BufCaps, 1+len(st.HostCaps), srcViewExpr, emitAllGrads)
	}

	pX := g.freshParam("sx")
	sg := g.subGen()
	vCot, capCots, err := buildElemBwd(sg, astIdent(pX))
	if err != nil {
		return err
	}
	var allSlots []ast.Expr
	allSlots = append(allSlots, vCot)
	allSlots = append(allSlots, capCots...)
	totalSlots := len(allSlots)
	bwdBuf := g.bind("dsca", g.matMap(srcViewExpr, astBlock([]string{pX}, sg.finish(packExprTupleRight(allSlots)))))
	var vProj func(eg *astGen, el ast.Expr) ast.Expr
	if totalSlots > 1 {
		vProj = func(eg *astGen, el ast.Expr) ast.Expr {
			return unpackExprTupleSlotRight(eg, el, totalSlots, 0)
		}
	}
	s.propagateViewCot(g, srcView, bwdBuf, vProj, nil)
	if len(activeCapIdx) > 0 {
		capsTupleSh := TupleShapeOrSingle(activeCapCotShapes)
		zInit, err := buildZeroExpr(g, capsTupleSh, nil)
		if err != nil {
			return err
		}
		pAcc := g.freshParam("sacc")
		pEl := g.freshParam("sel")
		rg := g.subGen()
		capParts := make([]ast.Expr, len(activeCapIdx))
		for k := range activeCapIdx {
			capParts[k] = unpackExprTupleSlotRight(rg, astIdent(pEl), totalSlots, 1+k)
		}
		reduced := g.bind("dcaps", g.layFold(bwdBuf, zInit,
			astBlock([]string{pAcc, pEl}, rg.finish(buildAddCotExpr(rg, capsTupleSh, astIdent(pAcc), packExprTupleRight(capParts)))),
		))
		unpacked := unpackExprTupleRight(g, reduced, len(activeCapIdx))
		for k, ci := range activeCapIdx {
			s.addHostCot(st.HostCaps[ci], unpacked[k])
		}
	}
	return s.emitActiveBufCapScatters(g, ad, st.BufCaps, 1+len(st.HostCaps), srcViewExpr, emitAllGrads)
}

func evolveAnchorSSAID(st LayStmt, slotIdx int) string {
	base := "ev"
	if len(st.EvolveSlots) > 0 && st.EvolveSlots[0].OutID != "" {
		base = st.EvolveSlots[0].OutID
	}
	return fmt.Sprintf("%s_evanc_%d", base, slotIdx)
}

func evolveStepHasActiveOuterParam(st LayStmt, outerActHost, outerActBuf map[string]bool) bool {
	ah := make(map[string]bool, len(outerActHost))
	for k, v := range outerActHost {
		if v {
			ah[k] = true
		}
	}
	ab := make(map[string]bool, len(outerActBuf))
	for k, v := range outerActBuf {
		if v {
			ab[k] = true
		}
	}
	for _, sl := range st.EvolveSlots {
		if sl.IsBuf {
			delete(ab, sl.InID)
		} else {
			delete(ah, sl.InID)
		}
	}
	propagateLayStmtsActivity(st.EvolveStepStmts, ah, ab)
	for _, sl := range st.EvolveSlots {
		if sl.IsBuf {
			if ab[sl.NextID] {
				return true
			}
		} else if ah[sl.NextID] {
			return true
		}
	}
	return false
}

func (s *layADScope) emitReshapeFlatTo2D(g *astGen, flatExpr ast.Expr, rowsDim, colsDim LayDim) (ast.Expr, error) {
	rLen, err := s.dimLenScalarExpr(g, rowsDim)
	if err != nil {
		return ast.Expr{}, err
	}
	cLen, err := s.dimLenScalarExpr(g, colsDim)
	if err != nil {
		return ast.Expr{}, err
	}
	cLenVar := g.bind("eclen", cLen)
	flatVar := g.bindAlways("efmat", flatExpr)
	pi := g.freshParam("eri")
	pj := g.freshParam("ecj")
	flatIdx := g.prim(ast.OpAdd, g.prim(ast.OpMul, astIdent(pi), cLenVar), astIdent(pj))
	return g.bind("emat2d", g.prim(ast.OpTabulate2D,
		g.prim(ast.OpIota, rLen),
		g.prim(ast.OpIota, cLenVar),
		astBlock([]string{pi, pj}, ast.Body{Result: g.prim(ast.OpAt, astIdent(flatVar), flatIdx)}),
	)), nil
}

func (s *layADScope) emitFlatten2DToFlat(g *astGen, mat2dExpr ast.Expr, rowsDim, colsDim LayDim) (ast.Expr, error) {
	rLen, err := s.dimLenScalarExpr(g, rowsDim)
	if err != nil {
		return ast.Expr{}, err
	}
	cLen, err := s.dimLenScalarExpr(g, colsDim)
	if err != nil {
		return ast.Expr{}, err
	}
	cLenVar := g.bind("fclen", cLen)
	totVar := g.bind("ftot", g.prim(ast.OpMul, rLen, cLenVar))
	matVar := g.bindAlways("fmat2", mat2dExpr)
	pk := g.freshParam("fk")
	rIdx := g.prim(ast.OpDiv, astIdent(pk), cLenVar)
	cIdx := g.prim(ast.OpMod, astIdent(pk), cLenVar)
	return g.bind("eflat", g.matMap(
		g.prim(ast.OpIota, totVar),
		astBlock([]string{pk}, ast.Body{Result: g.prim(ast.OpAt, astIdent(matVar), rIdx, cIdx)}),
	)), nil
}

func isSingleOuterProdBufCot(contribs []layBufCotContrib) bool {
	return len(contribs) == 1 && contribs[0].outerProd != nil && contribs[0].shift == nil && contribs[0].projFn == nil
}

func (s *layADScope) emitBwdEvolve(g *astGen, st LayStmt) error {
	anyContrib := false
	for _, sl := range st.EvolveSlots {
		if sl.IsBuf {
			cSh := CotShape(DefaultConcreteShape(sl.ElemShape))
			if cSh.Kind != KindZeroCot && s.actBuf[sl.OutID] && len(s.cotBuf[sl.OutID]) > 0 {
				anyContrib = true
				break
			}
		} else {
			cSh := CotShape(DefaultConcreteShape(sl.HostShape))
			if cSh.Kind != KindZeroCot && s.actHost[sl.OutID] && len(s.cotHost[sl.OutID]) > 0 {
				anyContrib = true
				break
			}
		}
	}
	if !anyContrib {
		return nil
	}

	// 1. Collect incoming cotangents for every float-bearing state slot:
	var floatSlotIndices []int
	var dOutSlotExprs []ast.Expr
	hasAnyCot := false
	for i, sl := range st.EvolveSlots {
		if sl.IsBuf {
			cSh := CotShape(DefaultConcreteShape(sl.ElemShape))
			if cSh.Kind == KindZeroCot {
				continue
			}
			floatSlotIndices = append(floatSlotIndices, i)
			if s.actBuf[sl.OutID] {
				dBuf, has, err := s.materializeBufCot(g, sl.OutID)
				if err != nil {
					return err
				}
				if has {
					if sl.Is2D && isSingleOuterProdBufCot(s.cotBuf[sl.OutID]) {
						dBuf, err = s.emitFlatten2DToFlat(g, dBuf, sl.RowsDim, sl.ColsDim)
						if err != nil {
							return err
						}
					}
					hasAnyCot = true
					dOutSlotExprs = append(dOutSlotExprs, dBuf)
					continue
				}
			}
			zEl, err := buildZeroExpr(g, cSh, nil)
			if err != nil {
				return err
			}
			witV, err := s.dimWitnessViewExpr(g, sl.Dim)
			if err != nil {
				return err
			}
			pZ := g.freshParam("ez")
			dOutSlotExprs = append(dOutSlotExprs, g.bind("ezb", g.matMap(witV, astBlock([]string{pZ}, ast.Body{Result: zEl}))))
		} else {
			cSh := CotShape(DefaultConcreteShape(sl.HostShape))
			if cSh.Kind == KindZeroCot {
				continue
			}
			floatSlotIndices = append(floatSlotIndices, i)
			if s.actHost[sl.OutID] {
				dH, has, err := s.materializeHostCot(g, sl.OutID)
				if err != nil {
					return err
				}
				if has {
					hasAnyCot = true
					dOutSlotExprs = append(dOutSlotExprs, dH)
					continue
				}
			}
			zH, err := buildZeroExpr(g, cSh, nil)
			if err != nil {
				return err
			}
			dOutSlotExprs = append(dOutSlotExprs, zH)
		}
	}
	if !hasAnyCot || len(floatSlotIndices) == 0 {
		return nil
	}

	// 2. Pack read-only anchor buffers from Tape:
	ancExprs := make([]ast.Expr, len(st.EvolveSlots))
	for i := range st.EvolveSlots {
		ancExprs[i] = astIdent(s.fwdIdent(evolveAnchorSSAID(st, i)))
	}
	anchorsPack := packExprTupleRight(ancExprs)
	dOutPack := packExprTupleRight(dOutSlotExprs)

	// 3. Build `stepFwd = { flatS => flatNext }`:
	localH, localB := collectScalaDefinedIDsInStmts(st.EvolveStepStmts)
	for _, sl := range st.EvolveSlots {
		if sl.IsBuf {
			localB[sl.InID] = true
		} else {
			localH[sl.InID] = true
		}
	}
	pFwdS := g.freshParam("efs")
	fwdPref := g.freshParam("efp") + "_"
	fwdSSA := func(id string) string {
		if localH[id] || localB[id] {
			return fwdPref + id
		}
		return s.fwdIdent(id)
	}
	fg := g.subGen()
	fwdParts := unpackExprTupleRight(fg, astIdent(pFwdS), len(st.EvolveSlots))
	for i, sl := range st.EvolveSlots {
		v := fwdSSA(sl.InID)
		valExpr := fwdParts[i]
		if sl.IsBuf && sl.Is2D {
			var err error
			valExpr, err = s.emitReshapeFlatTo2D(fg, valExpr, sl.RowsDim, sl.ColsDim)
			if err != nil {
				return err
			}
		}
		fg.temps = append(fg.temps, v)
		fg.stmts = append(fg.stmts, ast.AssignStmt{Var: v, Value: valExpr})
	}
	if err := emitScalaLayStmtsPrimal(fg, s.shapeMap, st.EvolveStepStmts, fwdSSA, map[string]bool{}); err != nil {
		return err
	}
	fwdNextExprs := make([]ast.Expr, len(st.EvolveSlots))
	for i, sl := range st.EvolveSlots {
		nx := astIdent(fwdSSA(sl.NextID))
		if sl.IsBuf && sl.Is2D {
			var err error
			nx, err = s.emitFlatten2DToFlat(fg, nx, sl.RowsDim, sl.ColsDim)
			if err != nil {
				return err
			}
		}
		fwdNextExprs[i] = nx
	}
	stepFwdClos := astBlock([]string{pFwdS}, fg.finish(packExprTupleRight(fwdNextExprs)))

	// 4. Build `stepBwd = { (flatS, flatDSNext) => (flatDS, flatDOuter) }`:
	pBwdS := g.freshParam("ebs")
	pBwdD := g.freshParam("ebd")
	bwdPref := g.freshParam("ebp") + "_"
	bwdSSA := func(id string) string {
		if localH[id] || localB[id] {
			return bwdPref + id
		}
		return s.fwdIdent(id)
	}
	bg := g.subGen()
	bwdSParts := unpackExprTupleRight(bg, astIdent(pBwdS), len(st.EvolveSlots))
	for i, sl := range st.EvolveSlots {
		v := bwdSSA(sl.InID)
		valExpr := bwdSParts[i]
		if sl.IsBuf && sl.Is2D {
			var err error
			valExpr, err = s.emitReshapeFlatTo2D(bg, valExpr, sl.RowsDim, sl.ColsDim)
			if err != nil {
				return err
			}
		}
		bg.temps = append(bg.temps, v)
		bg.stmts = append(bg.stmts, ast.AssignStmt{Var: v, Value: valExpr})
	}
	if err := emitScalaLayStmtsPrimal(bg, s.shapeMap, st.EvolveStepStmts, bwdSSA, nil); err != nil {
		return err
	}

	ah := make(map[string]bool, len(s.actHost))
	for k, v := range s.actHost {
		if v {
			ah[k] = true
		}
	}
	ab := make(map[string]bool, len(s.actBuf))
	for k, v := range s.actBuf {
		if v {
			ab[k] = true
		}
	}
	for _, si := range floatSlotIndices {
		sl := st.EvolveSlots[si]
		if sl.IsBuf {
			ab[sl.InID] = true
		} else {
			ah[sl.InID] = true
		}
	}
	propagateLayStmtsActivity(st.EvolveStepStmts, ah, ab)
	pScope := s.makeScopedSubADScope(bwdSSA, localH, localB, ah, ab)
	stepHostSeeds := map[string]bool{}
	for _, sl := range st.EvolveSlots {
		if !sl.IsBuf {
			stepHostSeeds[sl.NextID] = true
		}
	}
	pScope.hostStmtGuards = computeLayHostStmtGuards(s.plan, st.EvolveStepStmts, stepHostSeeds)

	bwdDParts := unpackExprTupleRight(bg, astIdent(pBwdD), len(floatSlotIndices))
	for k, si := range floatSlotIndices {
		sl := st.EvolveSlots[si]
		if sl.IsBuf {
			if ab[sl.NextID] {
				pScope.cotBuf[sl.NextID] = append(pScope.cotBuf[sl.NextID], layBufCotContrib{srcBufExpr: bwdDParts[k]})
			}
		} else {
			if ah[sl.NextID] {
				pScope.addHostCot(sl.NextID, bwdDParts[k])
			}
		}
	}
	if err := pScope.emitScalaBackwardStmts(bg, st.EvolveStepStmts); err != nil {
		return err
	}

	// Collect state cotangent outputs `flatDS` (in `floatSlotIndices` order):
	dSExprs := make([]ast.Expr, len(floatSlotIndices))
	for k, si := range floatSlotIndices {
		sl := st.EvolveSlots[si]
		if sl.IsBuf {
			dBuf, has, err := pScope.materializeBufCot(bg, sl.InID)
			if err != nil {
				return err
			}
			if has {
				if sl.Is2D && isSingleOuterProdBufCot(pScope.cotBuf[sl.InID]) {
					dBuf, err = pScope.emitFlatten2DToFlat(bg, dBuf, sl.RowsDim, sl.ColsDim)
					if err != nil {
						return err
					}
				}
				dSExprs[k] = dBuf
			} else {
				cSh := CotShape(DefaultConcreteShape(sl.ElemShape))
				zEl, err := buildZeroExpr(bg, cSh, nil)
				if err != nil {
					return err
				}
				witV, err := pScope.dimWitnessViewExpr(bg, sl.Dim)
				if err != nil {
					return err
				}
				pZ := bg.freshParam("edz")
				dSExprs[k] = bg.bind("edzb", bg.matMap(witV, astBlock([]string{pZ}, ast.Body{Result: zEl})))
			}
		} else {
			dH, has, err := pScope.materializeHostCot(bg, sl.InID)
			if err != nil {
				return err
			}
			if has {
				dSExprs[k] = dH
			} else {
				cSh := CotShape(DefaultConcreteShape(sl.HostShape))
				zH, err := buildZeroExpr(bg, cSh, nil)
				if err != nil {
					return err
				}
				dSExprs[k] = zH
			}
		}
	}

	// Collect outer parameter cotangents in deterministic sorted order:
	var outerHosts []string
	for hv, list := range pScope.cotHost {
		if !localH[hv] && s.actHost[hv] && len(list) > 0 {
			outerHosts = append(outerHosts, hv)
		}
	}
	sort.Strings(outerHosts)
	var outerBufs []string
	for bid, list := range pScope.cotBuf {
		if !localB[bid] && s.actBuf[bid] && len(list) > 0 {
			outerBufs = append(outerBufs, bid)
		}
	}
	sort.Strings(outerBufs)

	var dOuterExprs []ast.Expr
	for _, hv := range outerHosts {
		dH, has, err := pScope.materializeHostCot(bg, hv)
		if err != nil {
			return err
		}
		if !has {
			cSh := CotShape(DefaultConcreteShape(s.plan.HostShapes[hv]))
			dH, err = buildZeroExpr(bg, cSh, nil)
			if err != nil {
				return err
			}
		}
		dOuterExprs = append(dOuterExprs, dH)
	}
	for _, bid := range outerBufs {
		dB, has, err := pScope.materializeBufCot(bg, bid)
		if err != nil {
			return err
		}
		if !has {
			meta := s.plan.Bufs[bid]
			cSh := CotShape(DefaultConcreteShape(meta.ElemShape))
			zEl, err := buildZeroExpr(bg, cSh, nil)
			if err != nil {
				return err
			}
			witV, err := pScope.dimWitnessViewExpr(bg, meta.Dim)
			if err != nil {
				return err
			}
			pZ := bg.freshParam("eoz")
			dB = bg.bind("eozb", bg.matMap(witV, astBlock([]string{pZ}, ast.Body{Result: zEl})))
		}
		dOuterExprs = append(dOuterExprs, dB)
	}
	hasOuter := len(dOuterExprs) > 0
	if !hasOuter {
		dOuterExprs = []ast.Expr{astFloat(0.0)}
	}
	stepBwdClos := astBlock([]string{pBwdS, pBwdD}, bg.finish(astTuple2(packExprTupleRight(dSExprs), packExprTupleRight(dOuterExprs))))

	// 5. Emit `Solver.evolveBwd`:
	evBwd := g.bind("evb", g.prim(
		ast.OpEvolveBwd,
		anchorsPack,
		dOutPack,
		s.fwdHost[st.EvolveStepsHostVar],
		astInt(st.EvolveCheckpoints),
		stepFwdClos,
		stepBwdClos,
	))
	dState0Pack, dOuterTotalPack := g.unpackPair(evBwd)
	dState0Parts := unpackExprTupleRight(g, dState0Pack, len(floatSlotIndices))
	for k, si := range floatSlotIndices {
		sl := st.EvolveSlots[si]
		if sl.IsBuf {
			if s.actBuf[sl.InitID] {
				s.cotBuf[sl.InitID] = append(s.cotBuf[sl.InitID], layBufCotContrib{srcBufExpr: dState0Parts[k]})
			}
		} else if s.actHost[sl.InitID] {
			s.addHostCot(sl.InitID, dState0Parts[k])
		}
	}
	if hasOuter {
		dOuterParts := unpackExprTupleRight(g, dOuterTotalPack, len(outerHosts)+len(outerBufs))
		for i, hv := range outerHosts {
			s.addHostCot(hv, dOuterParts[i])
		}
		for i, bid := range outerBufs {
			s.cotBuf[bid] = append(s.cotBuf[bid], layBufCotContrib{srcBufExpr: dOuterParts[len(outerHosts)+i]})
		}
	}
	return nil
}

func (s *layADScope) emitBwdLuSolve(g *astGen, st LayStmt) error {
	dX, hasCot, err := s.materializeBufCot(g, st.OutBufID)
	if err != nil || !hasCot {
		return err
	}
	luID := st.OutBufID + "_lu"
	pivID := st.OutBufID + "_piv"
	// Solve A^T * lambda = dX in O(N^2) reusing cached (LU, piv) factors from Tape!
	lambda := g.bind("lul", g.prim(
		ast.OpLuSolveFactored,
		astIdent(s.fwdIdent(luID)),
		astIdent(s.fwdIdent(pivID)),
		dX,
		astBool(true),
	))
	if s.actBuf[st.LuRhsBufID] {
		s.cotBuf[st.LuRhsBufID] = append(s.cotBuf[st.LuRhsBufID], layBufCotContrib{srcBufExpr: lambda})
	}
	if s.actBuf[st.LuMatBufID] {
		// Propagate rank-1 outer product `-lambda(i) * x(j)`: fuses matrix-free into `tabulate2d`!
		s.cotBuf[st.LuMatBufID] = append(s.cotBuf[st.LuMatBufID], layBufCotContrib{
			outerProd: &layOuterProdCot{
				rowBufExpr: lambda,
				colBufExpr: s.fwdBuf[st.OutBufID],
				negate:     true,
			},
		})
	}
	return nil
}

func (s *layADScope) emitBwdLuSolveFactored(g *astGen, st LayStmt) error {
	dX, hasCot, err := s.materializeBufCot(g, st.OutBufID)
	if err != nil || !hasCot {
		return err
	}
	if s.actBuf[st.LuMatBufID] {
		return fmt.Errorf("@grad does not support differentiating internal op Solver.luSolveFactored with respect to an active LU factor; differentiate Solver.luSolve instead")
	}
	lambda := g.bind("lulf", g.prim(
		ast.OpLuSolveFactored,
		s.fwdBuf[st.LuMatBufID],
		s.fwdBuf[st.LuPivBufID],
		dX,
		astBool(!st.LuTranspose),
	))
	if s.actBuf[st.LuRhsBufID] {
		s.cotBuf[st.LuRhsBufID] = append(s.cotBuf[st.LuRhsBufID], layBufCotContrib{srcBufExpr: lambda})
	}
	return nil
}

func propagateLayStmtsActivity(stmts []LayStmt, actHost, actBuf map[string]bool) {
	var viewIsActive func(v *LayBufView) bool
	viewIsActive = func(v *LayBufView) bool {
		if v == nil {
			return false
		}
		switch v.Kind {
		case LayViewPhysical:
			return actBuf[v.BufID]
		case LayViewIota:
			return false
		case LayViewShift3D, LayViewGrid2DRow, LayViewGrid2DCol:
			return viewIsActive(v.Base)
		case LayViewMap:
			if viewIsActive(v.Base) {
				return true
			}
			for _, hc := range v.MapHostCaps {
				if actHost[hc] {
					return true
				}
			}
			for _, bc := range v.MapBufCaps {
				if actBuf[bc.BufID] {
					return true
				}
			}
			return false
		case LayViewZip:
			return viewIsActive(v.Left) || viewIsActive(v.Right)
		}
		return false
	}
	var layValHasActive func(v LayVal) bool
	layValHasActive = func(v LayVal) bool {
		switch v.Kind {
		case LayValHost:
			return actHost[v.HostVar]
		case LayValBuf:
			return viewIsActive(v.View)
		case LayValPair:
			return layValHasActive(*v.Left) || layValHasActive(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				if layValHasActive(f) {
					return true
				}
			}
		}
		return false
	}
	var markLayValActive func(v LayVal)
	markLayValActive = func(v LayVal) {
		switch v.Kind {
		case LayValHost:
			if shapeHasFloat(v.HostShape) {
				actHost[v.HostVar] = true
			}
		case LayValBuf:
			if v.View != nil && v.View.Kind == LayViewPhysical && shapeHasFloat(v.View.ElemShape) {
				actBuf[v.View.BufID] = true
			}
		case LayValPair:
			markLayValActive(*v.Left)
			markLayValActive(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				markLayValActive(f)
			}
		}
	}
	for _, st := range stmts {
		switch st.Kind {
		case LayStmtHost:
			if !shapeHasFloat(st.OutHostShape) {
				continue
			}
			active := false
			for _, hv := range st.HostInVars {
				if actHost[hv] {
					active = true
				}
			}
			for _, bc := range st.HostBufCaps {
				if actBuf[bc.BufID] {
					active = true
				}
			}
			if active {
				actHost[st.OutHostVar] = true
			}
		case LayStmtMatView:
			if shapeHasFloat(st.OutElemShape) && viewIsActive(st.SrcView) {
				actBuf[st.OutBufID] = true
			}
		case LayStmtUnzip:
			active := viewIsActive(st.Views[0])
			for _, hc := range st.HostCaps {
				if actHost[hc] {
					active = true
				}
			}
			for _, bc := range st.BufCaps {
				if actBuf[bc.BufID] {
					active = true
				}
			}
			if active {
				for j, bid := range st.UnzipBufIDs {
					if shapeHasFloat(st.UnzipElemShapes[j]) {
						actBuf[bid] = true
					}
				}
			}
		case LayStmtCollect:
			if !shapeHasFloat(st.OutElemShape) {
				continue
			}
			active := false
			for _, vw := range st.Views {
				if viewIsActive(vw) {
					active = true
				}
			}
			for _, hc := range st.HostCaps {
				if actHost[hc] {
					active = true
				}
			}
			for _, bc := range st.BufCaps {
				if actBuf[bc.BufID] {
					active = true
				}
			}
			if active {
				actBuf[st.OutBufID] = true
			}
		case LayStmtInject:
			if !shapeHasFloat(st.AccShape) {
				continue
			}
			active := actHost[st.InitHostVar] || viewIsActive(st.Views[0])
			for _, hc := range st.HostCaps {
				if actHost[hc] {
					active = true
				}
			}
			for _, bc := range st.BufCaps {
				if actBuf[bc.BufID] {
					active = true
				}
			}
			if active {
				actHost[st.OutHostVar] = true
			}
		case LayStmtReduce2D:
			if !shapeHasFloat(st.AccShape) {
				continue
			}
			active := actHost[st.InitHostVar] || viewIsActive(st.OuterView) || viewIsActive(st.InnerView)
			for _, hc := range st.HostCaps {
				if actHost[hc] {
					active = true
				}
			}
			for _, bc := range st.BufCaps {
				if actBuf[bc.BufID] {
					active = true
				}
			}
			if active {
				actBuf[st.OutBufID] = true
			}
		case LayStmtIf:
			propagateLayStmtsActivity(st.ThenStmts, actHost, actBuf)
			propagateLayStmtsActivity(st.ElseStmts, actHost, actBuf)
			for _, bs := range st.BranchSlots {
				if bs.IsBuf {
					if shapeHasFloat(bs.ElemShape) && (actBuf[bs.ThenID] || actBuf[bs.ElseID]) {
						actBuf[bs.OutID] = true
					}
				} else {
					if shapeHasFloat(bs.HostShape) && (actHost[bs.ThenID] || actHost[bs.ElseID]) {
						actHost[bs.OutID] = true
					}
				}
			}
		case LayStmtCustomGrad:
			ov := st.CustomGradSpec
			dimOff := len(ov.DimParams)
			active := false
			for j := range ov.Params {
				if ov.ParamActive[j] && layValHasActive(st.CustomArgVals[dimOff+j]) {
					active = true
				}
			}
			if active {
				markLayValActive(st.CustomOutVal)
			}
		case LayStmtLuSolve, LayStmtLuSolveFactored:
			if actBuf[st.LuMatBufID] || actBuf[st.LuRhsBufID] {
				actBuf[st.OutBufID] = true
			}
		case LayStmtLuFactor:
			if actBuf[st.LuMatBufID] {
				actBuf[st.OutBufID] = true
			}
		case LayStmtKrylov:
			if actBuf[st.KrylovRhsBufID] || krylovOpHasActiveOuterParam(st, actHost, actBuf) {
				actBuf[st.OutBufID] = true
			}
			case LayStmtConverge:
				if convergeStepHasActiveOuterParam(st, actHost, actBuf) {
					for _, sl := range st.ConvSlots {
						if sl.IsBuf {
							if shapeHasFloat(sl.ElemShape) {
								actBuf[sl.OutID] = true
							}
						} else if shapeHasFloat(sl.HostShape) {
							actHost[sl.OutID] = true
						}
					}
				}
			case LayStmtScatterAdd:
				active := actBuf[st.ScatterDestBufID] || viewIsActive(st.Views[0])
				for _, hc := range st.HostCaps {
					if actHost[hc] {
						active = true
					}
				}
				for _, bc := range st.BufCaps {
					if actBuf[bc.BufID] {
						active = true
					}
				}
				if active && shapeHasFloat(st.OutElemShape) {
					actBuf[st.OutBufID] = true
				}
			case LayStmtEvolve:
				active := evolveStepHasActiveOuterParam(st, actHost, actBuf)
				for _, sl := range st.EvolveSlots {
					if sl.IsBuf {
						if actBuf[sl.InitID] {
							active = true
						}
					} else if actHost[sl.InitID] {
						active = true
					}
				}
				if active {
					for i, sl := range st.EvolveSlots {
						if sl.IsBuf {
							if shapeHasFloat(sl.ElemShape) {
								actBuf[sl.OutID] = true
								if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
									actBuf[st.EvolveAnchorBufIDs[i]] = true
								}
							}
						} else if shapeHasFloat(sl.HostShape) {
							actHost[sl.OutID] = true
							if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
								actBuf[st.EvolveAnchorBufIDs[i]] = true
							}
						}
					}
				}
		}
	}
}

func krylovOpHasActiveOuterParam(st LayStmt, outerActHost, outerActBuf map[string]bool) bool {
	ah := make(map[string]bool, len(outerActHost))
	for k, v := range outerActHost {
		if v {
			ah[k] = true
		}
	}
	ab := make(map[string]bool, len(outerActBuf))
	for k, v := range outerActBuf {
		if v {
			ab[k] = true
		}
	}
	delete(ab, st.KrylovOpInBufID)
	propagateLayStmtsActivity(st.KrylovOpStmts, ah, ab)
	return ab[st.KrylovOpOutBufID]
}

func emitKrylovSubClosurePrimal(
	g *astGen,
	shapeMap map[string]ast.ShapeDecl,
	inBufID, outBufID string,
	subStmts []LayStmt,
	outerSSA func(string) string,
	tag string,
) (ast.Expr, error) {
	pIn := g.freshParam(tag + "x")
	if len(subStmts) == 0 && outBufID == inBufID {
		return astBlock([]string{pIn}, ast.Body{Result: astIdent(pIn)}), nil
	}
	localH, localB := collectScalaDefinedIDsInStmts(subStmts)
	pref := g.freshParam(tag) + "_"
	subSSA := func(id string) string {
		if id == inBufID {
			return pIn
		}
		if localH[id] || localB[id] {
			return pref + id
		}
		return outerSSA(id)
	}
	sg := g.subGen()
	if err := emitScalaLayStmtsPrimal(sg, shapeMap, subStmts, subSSA, nil); err != nil {
		return ast.Expr{}, err
	}
	return astBlock([]string{pIn}, sg.finish(astIdent(subSSA(outBufID)))), nil
}

func (s *layADScope) makeScopedSubADScope(
	subSSA func(string) string,
	localH, localB map[string]bool,
	actHost, actBuf map[string]bool,
) *layADScope {
	sub := s.cloneEmptyCotScope()
	sub.actHost = actHost
	sub.actBuf = actBuf
	for id := range localH {
		sub.fwdHost[id] = astIdent(subSSA(id))
	}
	for id := range localB {
		sub.fwdBuf[id] = astIdent(subSSA(id))
	}
	return sub
}

func (s *layADScope) buildLinearVecTransposeClosure(
	g *astGen,
	inBufID, outBufID string,
	subStmts []LayStmt,
	evalAtBuf ast.Expr,
	tag string,
) (ast.Expr, error) {
	vPar := g.freshParam(tag + "v")
	if len(subStmts) == 0 && outBufID == inBufID {
		return astBlock([]string{vPar}, ast.Body{Result: astIdent(vPar)}), nil
	}
	localH, localB := collectScalaDefinedIDsInStmts(subStmts)
	localB[inBufID] = true
	pref := g.freshParam(tag) + "_"
	subSSA := func(id string) string {
		if id == inBufID || localH[id] || localB[id] {
			return pref + id
		}
		return s.fwdIdent(id)
	}
	tg := g.subGen()
	inVar := subSSA(inBufID)
	tg.temps = append(tg.temps, inVar)
	tg.stmts = append(tg.stmts, ast.AssignStmt{Var: inVar, Value: evalAtBuf})
	if err := emitScalaLayStmtsPrimal(tg, s.shapeMap, subStmts, subSSA, nil); err != nil {
		return ast.Expr{}, err
	}
	// Mark ONLY `inBufID` active (all outer captures are GradZero for linear transpose!).
	ah := map[string]bool{}
	ab := map[string]bool{inBufID: true}
	propagateLayStmtsActivity(subStmts, ah, ab)
	tScope := s.makeScopedSubADScope(subSSA, localH, localB, ah, ab)
	tScope.hostStmtGuards = computeLayHostStmtGuards(s.plan, subStmts, nil)
	if ab[outBufID] {
		tScope.cotBuf[outBufID] = append(tScope.cotBuf[outBufID], layBufCotContrib{srcBufExpr: astIdent(vPar)})
	}
	if err := tScope.emitScalaBackwardStmts(tg, subStmts); err != nil {
		return ast.Expr{}, err
	}
	dIn, _, err := tScope.materializeBufCot(tg, inBufID)
	if err != nil {
		return ast.Expr{}, err
	}
	return astBlock([]string{vPar}, tg.finish(dIn)), nil
}

func (s *layADScope) emitBwdKrylov(g *astGen, st LayStmt) error {
	dX, hasCot, err := s.materializeBufCot(g, st.OutBufID)
	if err != nil || !hasCot {
		return err
	}

	// Build zero initial guess buffer `zeroBuf: Buf[T, N]` for the adjoint linear solve A^T * lambda = dX:
	witView, err := s.dimWitnessViewExpr(g, st.KrylovDim)
	if err != nil {
		return err
	}
	zEl, err := buildZeroExpr(g, DefaultConcreteShape(st.KrylovElemShape), nil)
	if err != nil {
		return err
	}
	pZ := g.freshParam("kz")
	zeroBuf := g.bind("kz0", g.matMap(witView, astBlock([]string{pZ}, ast.Body{Result: zEl})))

	var opBwdClos, preBwdClos ast.Expr
	kOp := ast.OpPcg
	if !st.KrylovIsBiCGSTAB {
		// SPD PCG reuses symmetric operator and preconditioner directly!
		opBwdClos, err = emitKrylovSubClosurePrimal(g, s.shapeMap, st.KrylovOpInBufID, st.KrylovOpOutBufID, st.KrylovOpStmts, s.fwdIdent, "kpo")
		if err != nil {
			return err
		}
		preBwdClos, err = emitKrylovSubClosurePrimal(g, s.shapeMap, st.KrylovPreInBufID, st.KrylovPreOutBufID, st.KrylovPreStmts, s.fwdIdent, "kpp")
		if err != nil {
			return err
		}
	} else {
		// Nonsymmetric BiCGSTAB synthesizes linear vector transposes `operatorT` and `precondT` (GradZero wrt params)!
		kOp = ast.OpBicgstab
		opBwdClos, err = s.buildLinearVecTransposeClosure(g, st.KrylovOpInBufID, st.KrylovOpOutBufID, st.KrylovOpStmts, zeroBuf, "kot")
		if err != nil {
			return err
		}
		preBwdClos, err = s.buildLinearVecTransposeClosure(g, st.KrylovPreInBufID, st.KrylovPreOutBufID, st.KrylovPreStmts, zeroBuf, "kpt")
		if err != nil {
			return err
		}
	}

	lambda := g.bind("klam", g.prim(
		kOp,
		dX,
		zeroBuf,
		s.fwdHost[st.KrylovTolHostVar],
		s.fwdHost[st.KrylovMaxItersHostVar],
		opBwdClos,
		preBwdClos,
	))

	// d(rhs) += lambda
	if s.actBuf[st.KrylovRhsBufID] {
		s.cotBuf[st.KrylovRhsBufID] = append(s.cotBuf[st.KrylovRhsBufID], layBufCotContrib{srcBufExpr: lambda})
	}

	// Parameter gradient: evaluate `operator`'s VJP ONCE at (x*, -lambda):
	if krylovOpHasActiveOuterParam(st, s.actHost, s.actBuf) {
		pNeg := g.freshParam("kn")
		negLambda := g.bind("knlam", g.matMap(lambda, astBlock([]string{pNeg}, ast.Body{Result: g.prim(ast.OpNeg, astIdent(pNeg))})))

		localH, localB := collectScalaDefinedIDsInStmts(st.KrylovOpStmts)
		localB[st.KrylovOpInBufID] = true
		pref := g.freshParam("kp") + "_"
		subSSA := func(id string) string {
			if id == st.KrylovOpInBufID || localH[id] || localB[id] {
				return pref + id
			}
			return s.fwdIdent(id)
		}
		inVar := subSSA(st.KrylovOpInBufID)
		g.temps = append(g.temps, inVar)
		g.stmts = append(g.stmts, ast.AssignStmt{Var: inVar, Value: s.fwdBuf[st.OutBufID]})
		if err := emitScalaLayStmtsPrimal(g, s.shapeMap, st.KrylovOpStmts, subSSA, nil); err != nil {
			return err
		}

		ah := make(map[string]bool, len(s.actHost))
		for k, v := range s.actHost {
			if v {
				ah[k] = true
			}
		}
		ab := make(map[string]bool, len(s.actBuf))
		for k, v := range s.actBuf {
			if v {
				ab[k] = true
			}
		}
		delete(ab, st.KrylovOpInBufID)
		propagateLayStmtsActivity(st.KrylovOpStmts, ah, ab)
		pScope := s.makeScopedSubADScope(subSSA, localH, localB, ah, ab)
		pScope.hostStmtGuards = computeLayHostStmtGuards(s.plan, st.KrylovOpStmts, nil)
		if ab[st.KrylovOpOutBufID] {
			pScope.cotBuf[st.KrylovOpOutBufID] = append(pScope.cotBuf[st.KrylovOpOutBufID], layBufCotContrib{srcBufExpr: negLambda})
		}
		if err := pScope.emitScalaBackwardStmts(g, st.KrylovOpStmts); err != nil {
			return err
		}
		for hv, list := range pScope.cotHost {
			if !localH[hv] && s.actHost[hv] {
				s.cotHost[hv] = append(s.cotHost[hv], list...)
			}
		}
		for bid, list := range pScope.cotBuf {
			if !localB[bid] && s.actBuf[bid] {
				s.cotBuf[bid] = append(s.cotBuf[bid], list...)
			}
		}
	}
	return nil
}

func convergeStepHasActiveOuterParam(st LayStmt, outerActHost, outerActBuf map[string]bool) bool {
	ah := make(map[string]bool, len(outerActHost))
	for k, v := range outerActHost {
		if v {
			ah[k] = true
		}
	}
	ab := make(map[string]bool, len(outerActBuf))
	for k, v := range outerActBuf {
		if v {
			ab[k] = true
		}
	}
	for _, sl := range st.ConvSlots {
		if sl.IsBuf {
			delete(ab, sl.InID)
		} else {
			delete(ah, sl.InID)
		}
	}
	propagateLayStmtsActivity(st.ConvStepStmts, ah, ab)
	for _, sl := range st.ConvSlots {
		if sl.IsBuf {
			if ab[sl.NextID] {
				return true
			}
		} else if ah[sl.NextID] {
			return true
		}
	}
	return false
}

func flattenCotValueToF64Leaves(g *astGen, expr ast.Expr, sh Shape, out *[]ast.Expr) {
	sh = DefaultConcreteShape(sh)
	switch sh.Kind {
	case KindFloat64:
		*out = append(*out, expr)
	case KindFloat, KindFloatLit:
		*out = append(*out, g.prim(ast.OpToF64, expr))
	case KindPair:
		l, r := g.unpackPair(g.bind("fcp", expr))
		flattenCotValueToF64Leaves(g, l, *sh.Left, out)
		flattenCotValueToF64Leaves(g, r, *sh.Right, out)
	case KindShape:
		v := g.bind("fcs", expr)
		for i, sl := range sh.SlotShapes {
			flattenCotValueToF64Leaves(g, astSlotRead(v, sh.SlotNames[i]), sl, out)
		}
	case KindArray:
		v := g.bind("fca", expr)
		for i := 0; i < sh.ArrayLen; i++ {
			flattenCotValueToF64Leaves(g, g.prim(ast.OpAt, v, astInt(i)), *sh.Elem, out)
		}
	}
}

func rebuildCotValueFromF64Leaves(g *astGen, sh Shape, leaves []ast.Expr, idx *int) ast.Expr {
	sh = DefaultConcreteShape(sh)
	switch sh.Kind {
	case KindZeroCot:
		return astZeroCot()
	case KindFloat64:
		e := leaves[*idx]
		*idx++
		return e
	case KindFloat, KindFloatLit:
		e := g.prim(ast.OpToF32, leaves[*idx])
		*idx++
		return e
	case KindPair:
		l := rebuildCotValueFromF64Leaves(g, *sh.Left, leaves, idx)
		r := rebuildCotValueFromF64Leaves(g, *sh.Right, leaves, idx)
		return astTuple2(l, r)
	case KindShape:
		flds := make([]ast.Expr, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			flds[i] = rebuildCotValueFromF64Leaves(g, sl, leaves, idx)
		}
		return astShapeCtor(sh, flds)
	case KindArray:
		els := make([]ast.Expr, sh.ArrayLen)
		for i := 0; i < sh.ArrayLen; i++ {
			els[i] = rebuildCotValueFromF64Leaves(g, *sh.Elem, leaves, idx)
		}
		return ast.MakeArrLit(els...)
	}
	return astZeroCot()
}

func packHostSlotsToF64Buf(g *astGen, slotExprs []ast.Expr, slotCotShapes []Shape) (ast.Expr, int) {
	var leaves []ast.Expr
	for i, e := range slotExprs {
		flattenCotValueToF64Leaves(g, e, slotCotShapes[i], &leaves)
	}
	k := len(leaves)
	pi := g.freshParam("ci")
	if k == 1 {
		f0 := g.bind("cf0", leaves[0])
		return g.bind("cvb", g.matMap(g.prim(ast.OpIota, astInt(1)), astBlock([]string{pi}, ast.Body{Result: f0}))), 1
	}
	arr := g.bind("cfa", ast.MakeArrLit(leaves...))
	return g.bind("cvb", g.matMap(g.prim(ast.OpIota, astInt(k)), astBlock([]string{pi}, ast.Body{Result: g.prim(ast.OpAt, arr, astIdent(pi))}))), k
}

func unpackF64BufToHostSlots(g *astGen, bufExpr ast.Expr, slotCotShapes []Shape, k int) []ast.Expr {
	bVar := g.bindAlways("cub", bufExpr)
	leaves := make([]ast.Expr, k)
	for i := 0; i < k; i++ {
		leaves[i] = g.bind("cuf", g.prim(ast.OpAt, astIdent(bVar), astInt(i)))
	}
	idx := 0
	out := make([]ast.Expr, len(slotCotShapes))
	for i, sh := range slotCotShapes {
		out[i] = rebuildCotValueFromF64Leaves(g, sh, leaves, &idx)
	}
	return out
}

func (s *layADScope) emitBwdConverge(g *astGen, st LayStmt) error {
	// Collect all float-bearing state slots (coupled in `(I - J_x^T) lambda = dX*`).
	var floatSlots []LayConvergeSlot
	for _, sl := range st.ConvSlots {
		if sl.IsBuf {
			if shapeHasFloat(sl.ElemShape) {
				floatSlots = append(floatSlots, sl)
			}
		} else if shapeHasFloat(sl.HostShape) {
			floatSlots = append(floatSlots, sl)
		}
	}
	if len(floatSlots) == 0 {
		return nil
	}

	anyContrib := false
	for _, sl := range floatSlots {
		if sl.IsBuf {
			if s.actBuf[sl.OutID] && len(s.cotBuf[sl.OutID]) > 0 {
				anyContrib = true
				break
			}
		} else if s.actHost[sl.OutID] && len(s.cotHost[sl.OutID]) > 0 {
			anyContrib = true
			break
		}
	}
	if !anyContrib {
		return nil
	}

	dOutSlots := make([]ast.Expr, len(floatSlots))
	hasAnyCot := false
	for i, sl := range floatSlots {
		var ce ast.Expr
		var has bool
		var err error
		if sl.IsBuf {
			ce, has, err = s.materializeBufCot(g, sl.OutID)
		} else {
			ce, has, err = s.materializeHostCot(g, sl.OutID)
		}
		if err != nil {
			return err
		}
		if has {
			hasAnyCot = true
		}
		dOutSlots[i] = ce
	}
	if !hasAnyCot {
		return nil
	}

	// 1. Evaluate `step` ONCE at the converged fixed point `x = x*`, caching all local primal
	//    intermediates (including `Solver.luSolve` LU factors!) for reuse across every IFT BiCGSTAB
	//    iteration AND the final parameter VJP!
	localH, localB := collectScalaDefinedIDsInStmts(st.ConvStepStmts)
	for _, sl := range st.ConvSlots {
		if sl.IsBuf {
			localB[sl.InID] = true
		} else {
			localH[sl.InID] = true
		}
	}
	pref := g.freshParam("cvf") + "_"
	subSSA := func(id string) string {
		if localH[id] || localB[id] {
			return pref + id
		}
		return s.fwdIdent(id)
	}
	for _, sl := range st.ConvSlots {
		inVar := subSSA(sl.InID)
		g.temps = append(g.temps, inVar)
		if sl.IsBuf {
			g.stmts = append(g.stmts, ast.AssignStmt{Var: inVar, Value: s.fwdBuf[sl.OutID]})
		} else {
			g.stmts = append(g.stmts, ast.AssignStmt{Var: inVar, Value: s.fwdHost[sl.OutID]})
		}
	}
	if err := emitScalaLayStmtsPrimal(g, s.shapeMap, st.ConvStepStmts, subSSA, nil); err != nil {
		return err
	}

	stepHostSeeds := map[string]bool{}
	for _, sl := range floatSlots {
		if !sl.IsBuf {
			stepHostSeeds[sl.NextID] = true
		}
	}

	// Helper: computes `J_x^T * seedSlots` using the cached `x*` intermediates (`GradZero` wrt outer params).
	emitStepJxT := func(eg *astGen, seedSlots []ast.Expr) ([]ast.Expr, error) {
		ah := map[string]bool{}
		ab := map[string]bool{}
		for _, sl := range floatSlots {
			if sl.IsBuf {
				ab[sl.InID] = true
			} else {
				ah[sl.InID] = true
			}
		}
		propagateLayStmtsActivity(st.ConvStepStmts, ah, ab)
		jScope := s.makeScopedSubADScope(subSSA, localH, localB, ah, ab)
		jScope.hostStmtGuards = computeLayHostStmtGuards(s.plan, st.ConvStepStmts, stepHostSeeds)
		for i, sl := range floatSlots {
			if sl.IsBuf {
				if ab[sl.NextID] {
					jScope.cotBuf[sl.NextID] = append(jScope.cotBuf[sl.NextID], layBufCotContrib{srcBufExpr: seedSlots[i]})
				}
			} else {
				jScope.addHostCot(sl.NextID, seedSlots[i])
			}
		}
		if err := jScope.emitScalaBackwardStmts(eg, st.ConvStepStmts); err != nil {
			return nil, err
		}
		out := make([]ast.Expr, len(floatSlots))
		for i, sl := range floatSlots {
			var ce ast.Expr
			var err error
			if sl.IsBuf {
				ce, _, err = jScope.materializeBufCot(eg, sl.InID)
			} else {
				ce, _, err = jScope.materializeHostCot(eg, sl.InID)
			}
			if err != nil {
				return nil, err
			}
			out[i] = ce
		}
		return out, nil
	}

	// 2. Solve `(I - J_x^T) lambda = dX*` via `Solver.bicgstab` (`tol_adj <= tol`, raising `FAULT_NOCONVERGE` on miss):
	tolExpr := s.fwdHost[st.ConvTolHostVar]
	maxItExpr := s.fwdHost[st.ConvMaxItersHostVar]
	tightTol := g.bind("ctol", g.prim(ast.OpSelect,
		g.prim(ast.OpLt, tolExpr, g.prim(ast.OpToF64, astFloat(1e-10))),
		tolExpr,
		g.prim(ast.OpToF64, astFloat(1e-10)),
	))

	allHost := true
	for _, sl := range floatSlots {
		if sl.IsBuf {
			allHost = false
			break
		}
	}

	var lambdaSlots []ast.Expr
	if len(floatSlots) == 1 && floatSlots[0].IsBuf && (DefaultConcreteShape(floatSlots[0].ElemShape).Kind == KindFloat || DefaultConcreteShape(floatSlots[0].ElemShape).Kind == KindFloat64) {
		// Case 1: Single scalar-float `Buf[T, N]` -> direct `Solver.bicgstab` with 0 pack/unpack overhead!
		sl := floatSlots[0]
		elSh := DefaultConcreteShape(sl.ElemShape)
		adjTol := tightTol
		if elSh.Kind == KindFloat {
			adjTol = tolExpr
		}
		witView, err := s.dimWitnessViewExpr(g, sl.Dim)
		if err != nil {
			return err
		}
		nLenExpr, err := s.dimLenScalarExpr(g, sl.Dim)
		if err != nil {
			return err
		}
		minBudget := g.bind("cmin", g.prim(ast.OpAdd, g.prim(ast.OpMul, astInt(2), nLenExpr), astInt(20)))
		adjMaxIt := g.bind("cmax", g.prim(ast.OpSelect,
			g.prim(ast.OpLt, maxItExpr, minBudget),
			minBudget,
			maxItExpr,
		))
		zEl, err := buildZeroExpr(g, elSh, nil)
		if err != nil {
			return err
		}
		pZ := g.freshParam("cz")
		zeroBuf := g.bind("cz0", g.matMap(witView, astBlock([]string{pZ}, ast.Body{Result: zEl})))

		pV := g.freshParam("cv")
		og := g.subGen()
		jvSlots, err := emitStepJxT(og, []ast.Expr{astIdent(pV)})
		if err != nil {
			return err
		}
		pPair := og.freshParam("cp")
		sgSub := og.subGen()
		aE, bE := sgSub.unpackPair(astIdent(pPair))
		diffBuf := og.bind("cdiff", og.matMap(packViewsZip2(og.dialect, astIdent(pV), jvSlots[0]),
			astBlock([]string{pPair}, sgSub.finish(sgSub.prim(ast.OpSub, aE, bE)))))
		opClos := astBlock([]string{pV}, og.finish(diffBuf))

		pR := g.freshParam("cr")
		preClos := astBlock([]string{pR}, ast.Body{Result: astIdent(pR)})

		lam := g.bind("clam", g.prim(ast.OpBicgstab, dOutSlots[0], zeroBuf, adjTol, adjMaxIt, opClos, preClos))
		lambdaSlots = []ast.Expr{lam}
	} else if allHost {
		// Case 2: Pure host state (scalar `F64`/`F32`, tuple `(F64, F64)`, value `case class Attitude`, ...):
		slotCotShapes := make([]Shape, len(floatSlots))
		for i, sl := range floatSlots {
			slotCotShapes[i] = CotShape(DefaultConcreteShape(sl.HostShape))
		}
		dXBuf, k := packHostSlotsToF64Buf(g, dOutSlots, slotCotShapes)
		pZ := g.freshParam("cz")
		zeroBuf := g.bind("cz0", g.matMap(g.prim(ast.OpIota, astInt(k)), astBlock([]string{pZ}, ast.Body{Result: g.prim(ast.OpToF64, astFloat(0.0))})))
		minBudget := 2*k + 20
		adjMaxIt := g.bind("cmax", g.prim(ast.OpSelect,
			g.prim(ast.OpLt, maxItExpr, astInt(minBudget)),
			astInt(minBudget),
			maxItExpr,
		))

		pV := g.freshParam("cv")
		og := g.subGen()
		vSlots := unpackF64BufToHostSlots(og, astIdent(pV), slotCotShapes, k)
		jvSlots, err := emitStepJxT(og, vSlots)
		if err != nil {
			return err
		}
		jvBuf, _ := packHostSlotsToF64Buf(og, jvSlots, slotCotShapes)
		pPair := og.freshParam("cp")
		sgSub := og.subGen()
		aE, bE := sgSub.unpackPair(astIdent(pPair))
		diffBuf := og.bind("cdiff", og.matMap(packViewsZip2(og.dialect, astIdent(pV), jvBuf),
			astBlock([]string{pPair}, sgSub.finish(sgSub.prim(ast.OpSub, aE, bE)))))
		opClos := astBlock([]string{pV}, og.finish(diffBuf))

		pR := g.freshParam("cr")
		preClos := astBlock([]string{pR}, ast.Body{Result: astIdent(pR)})

		lamBuf := g.bind("clam", g.prim(ast.OpBicgstab, dXBuf, zeroBuf, tightTol, adjMaxIt, opClos, preClos))
		lambdaSlots = unpackF64BufToHostSlots(g, lamBuf, slotCotShapes, k)
	} else {
		// Case 3: Equal-dim `Buf[Struct, N]` / multi-buffer container `VOFState[C]` flattened into `Buf[F64, K*N]`:
		var commonDim LayDim
		allEqualBuf := true
		for i, sl := range floatSlots {
			if !sl.IsBuf {
				allEqualBuf = false
				break
			}
			if i == 0 {
				commonDim = sl.Dim
			} else if !sl.Dim.Equal(commonDim) {
				allEqualBuf = false
				break
			}
		}
		if !allEqualBuf {
			return fmt.Errorf("@grad Solver.converge: mixed host/buffer or unequal-dimension composite states are not yet supported in IFT adjoint")
		}
		slotCotShapes := make([]Shape, len(floatSlots))
		leavesPerSlot := make([]int, len(floatSlots))
		totalK := 0
		for i, sl := range floatSlots {
			cSh := CotShape(DefaultConcreteShape(sl.ElemShape))
			slotCotShapes[i] = cSh
			dummyG := g.subGen()
			var dummyLeaves []ast.Expr
			flattenCotValueToF64Leaves(dummyG, astIdent("_d"), cSh, &dummyLeaves)
			leavesPerSlot[i] = len(dummyLeaves)
			totalK += len(dummyLeaves)
		}
		nLenExpr, err := s.dimLenScalarExpr(g, commonDim)
		if err != nil {
			return err
		}
		nLenVar := g.bind("cn", nLenExpr)
		totalLenVar := g.bind("ckn", g.prim(ast.OpMul, astInt(totalK), nLenVar))

		packBufsToFlat := func(eg *astGen, bufs []ast.Expr) ast.Expr {
			bVars := make([]string, len(bufs))
			for i, b := range bufs {
				bVars[i] = eg.bindAlways("cpb", b)
			}
			pIdx := eg.freshParam("ci")
			sg := eg.subGen()
			slotK := sg.bind("sk", sg.prim(ast.OpDiv, astIdent(pIdx), nLenVar))
			elemI := sg.bind("ei", sg.prim(ast.OpMod, astIdent(pIdx), nLenVar))
			var allF64 []ast.Expr
			for i := range bufs {
				el := sg.bind("cel", sg.prim(ast.OpAt, astIdent(bVars[i]), elemI))
				flattenCotValueToF64Leaves(sg, el, slotCotShapes[i], &allF64)
			}
			arr := sg.bind("ca", ast.MakeArrLit(allF64...))
			return eg.bind("cflat", eg.matMap(eg.prim(ast.OpIota, totalLenVar),
				astBlock([]string{pIdx}, sg.finish(sg.prim(ast.OpAt, arr, slotK)))))
		}
		unpackFlatToBufs := func(eg *astGen, flatBuf ast.Expr) []ast.Expr {
			fVar := eg.bindAlways("cfb", flatBuf)
			outBufs := make([]ast.Expr, len(floatSlots))
			off := 0
			for i := range floatSlots {
				kSlot := leavesPerSlot[i]
				pI := eg.freshParam("ui")
				sg := eg.subGen()
				slotLeaves := make([]ast.Expr, kSlot)
				for j := 0; j < kSlot; j++ {
					flatIdx := sg.prim(ast.OpAdd, sg.prim(ast.OpMul, astInt(off+j), nLenVar), astIdent(pI))
					slotLeaves[j] = sg.bind("uf", sg.prim(ast.OpAt, astIdent(fVar), flatIdx))
				}
				idx := 0
				rebuilt := rebuildCotValueFromF64Leaves(sg, slotCotShapes[i], slotLeaves, &idx)
				outBufs[i] = eg.bind("cub", eg.matMap(eg.prim(ast.OpIota, nLenVar), astBlock([]string{pI}, sg.finish(rebuilt))))
				off += kSlot
			}
			return outBufs
		}

		dXBuf := packBufsToFlat(g, dOutSlots)
		pZ := g.freshParam("cz")
		zeroBuf := g.bind("cz0", g.matMap(g.prim(ast.OpIota, totalLenVar), astBlock([]string{pZ}, ast.Body{Result: g.prim(ast.OpToF64, astFloat(0.0))})))

		pV := g.freshParam("cv")
		og := g.subGen()
		vBufs := unpackFlatToBufs(og, astIdent(pV))
		jvBufs, err := emitStepJxT(og, vBufs)
		if err != nil {
			return err
		}
		jvFlat := packBufsToFlat(og, jvBufs)
		pPair := og.freshParam("cp")
		sgSub := og.subGen()
		aE, bE := sgSub.unpackPair(astIdent(pPair))
		diffBuf := og.bind("cdiff", og.matMap(packViewsZip2(og.dialect, astIdent(pV), jvFlat),
			astBlock([]string{pPair}, sgSub.finish(sgSub.prim(ast.OpSub, aE, bE)))))
		opClos := astBlock([]string{pV}, og.finish(diffBuf))

		pR := g.freshParam("cr")
		preClos := astBlock([]string{pR}, ast.Body{Result: astIdent(pR)})

		minBudget := g.bind("cmin", g.prim(ast.OpAdd, g.prim(ast.OpMul, astInt(2), totalLenVar), astInt(20)))
		adjMaxIt := g.bind("cmax", g.prim(ast.OpSelect,
			g.prim(ast.OpLt, maxItExpr, minBudget),
			minBudget,
			maxItExpr,
		))
		lamFlat := g.bind("clam", g.prim(ast.OpBicgstab, dXBuf, zeroBuf, tightTol, adjMaxIt, opClos, preClos))
		lambdaSlots = unpackFlatToBufs(g, lamFlat)
	}

	// 3. One-shot parameter VJP at `x*` seeded with `+lambda` (reusing the cached `x*` intermediates!):
	if convergeStepHasActiveOuterParam(st, s.actHost, s.actBuf) {
		ah := make(map[string]bool, len(s.actHost))
		for k, v := range s.actHost {
			if v {
				ah[k] = true
			}
		}
		ab := make(map[string]bool, len(s.actBuf))
		for k, v := range s.actBuf {
			if v {
				ab[k] = true
			}
		}
		for _, sl := range st.ConvSlots {
			if sl.IsBuf {
				delete(ab, sl.InID)
			} else {
				delete(ah, sl.InID)
			}
		}
		propagateLayStmtsActivity(st.ConvStepStmts, ah, ab)
		pScope := s.makeScopedSubADScope(subSSA, localH, localB, ah, ab)
		pScope.hostStmtGuards = computeLayHostStmtGuards(s.plan, st.ConvStepStmts, stepHostSeeds)
		for i, sl := range floatSlots {
			if sl.IsBuf {
				if ab[sl.NextID] {
					pScope.cotBuf[sl.NextID] = append(pScope.cotBuf[sl.NextID], layBufCotContrib{srcBufExpr: lambdaSlots[i]})
				}
			} else {
				pScope.addHostCot(sl.NextID, lambdaSlots[i])
			}
		}
		if err := pScope.emitScalaBackwardStmts(g, st.ConvStepStmts); err != nil {
			return err
		}
		for hv, list := range pScope.cotHost {
			if !localH[hv] && s.actHost[hv] {
				s.cotHost[hv] = append(s.cotHost[hv], list...)
			}
		}
		for bid, list := range pScope.cotBuf {
			if !localB[bid] && s.actBuf[bid] {
				s.cotBuf[bid] = append(s.cotBuf[bid], list...)
			}
		}
	}
	return nil
}

// emitBwdSolves implements the stage-level decoupled Implicit Function Theorem reverse pass
// for `Solver.solves(xStar, resTol, maxIters) { x => residual(x, params...) }`:
//  1. Evaluates `residual` ONCE at `x*` (from `Tape`), caching local primal intermediates
//     (including `Solver.luSolve` LU factors) so every BiCGSTAB matvec only runs `residual.bwd`.
//  2. Solves `J_x(x*, params)^T * lambda = -dOut` matrix-free via `Solver.bicgstab` with budget
//     `maxIters` (raising `FAULT_NOCONVERGE` on non-convergence or `maxIters <= 0`).
//  3. Propagates `+lambda` once into active outer `params` (`dxStar = 0`, so upstream primal
//     root-finders producing `xStar` receive zero cotangent and are neither taped nor differentiated!).
func (s *layADScope) emitBwdSolves(g *astGen, st LayStmt) error {
	var floatSlots []LayConvergeSlot
	for _, sl := range st.ConvSlots {
		if sl.IsBuf {
			if shapeHasFloat(sl.ElemShape) {
				floatSlots = append(floatSlots, sl)
			}
		} else if shapeHasFloat(sl.HostShape) {
			floatSlots = append(floatSlots, sl)
		}
	}
	if len(floatSlots) == 0 {
		return nil
	}

	anyContrib := false
	for _, sl := range floatSlots {
		if sl.IsBuf {
			if s.actBuf[sl.OutID] && len(s.cotBuf[sl.OutID]) > 0 {
				anyContrib = true
				break
			}
		} else if s.actHost[sl.OutID] && len(s.cotHost[sl.OutID]) > 0 {
			anyContrib = true
			break
		}
	}
	if !anyContrib {
		return nil
	}

	dOutSlots := make([]ast.Expr, len(floatSlots))
	hasAnyCot := false
	for i, sl := range floatSlots {
		var ce ast.Expr
		var has bool
		var err error
		if sl.IsBuf {
			ce, has, err = s.materializeBufCot(g, sl.OutID)
		} else {
			ce, has, err = s.materializeHostCot(g, sl.OutID)
		}
		if err != nil {
			return err
		}
		if has {
			hasAnyCot = true
		}
		dOutSlots[i] = ce
	}
	if !hasAnyCot {
		return nil
	}

	// 1. Evaluate `residual` ONCE at `x = x*`, caching all local primal intermediates
	//    (including any `Solver.luSolve` LU factors) outside the BiCGSTAB loop:
	localH, localB := collectScalaDefinedIDsInStmts(st.ConvStepStmts)
	for _, sl := range st.ConvSlots {
		if sl.IsBuf {
			localB[sl.InID] = true
		} else {
			localH[sl.InID] = true
		}
	}
	pref := g.freshParam("svf") + "_"
	subSSA := func(id string) string {
		if localH[id] || localB[id] {
			return pref + id
		}
		return s.fwdIdent(id)
	}
	for _, sl := range st.ConvSlots {
		inVar := subSSA(sl.InID)
		g.temps = append(g.temps, inVar)
		if sl.IsBuf {
			g.stmts = append(g.stmts, ast.AssignStmt{Var: inVar, Value: s.fwdBuf[sl.OutID]})
		} else {
			g.stmts = append(g.stmts, ast.AssignStmt{Var: inVar, Value: s.fwdHost[sl.OutID]})
		}
	}
	if err := emitScalaLayStmtsPrimal(g, s.shapeMap, st.ConvStepStmts, subSSA, nil); err != nil {
		return err
	}

	stepHostSeeds := map[string]bool{}
	for _, sl := range floatSlots {
		if !sl.IsBuf {
			stepHostSeeds[sl.NextID] = true
		}
	}

	// Helper: computes `J_x(R)^T * seedSlots` reusing cached `x*` primal intermediates (`GradZero` wrt outer params).
	emitResJxT := func(eg *astGen, seedSlots []ast.Expr) ([]ast.Expr, error) {
		ah := map[string]bool{}
		ab := map[string]bool{}
		for _, sl := range floatSlots {
			if sl.IsBuf {
				ab[sl.InID] = true
			} else {
				ah[sl.InID] = true
			}
		}
		propagateLayStmtsActivity(st.ConvStepStmts, ah, ab)
		jScope := s.makeScopedSubADScope(subSSA, localH, localB, ah, ab)
		jScope.hostStmtGuards = computeLayHostStmtGuards(s.plan, st.ConvStepStmts, stepHostSeeds)
		for i, sl := range floatSlots {
			if sl.IsBuf {
				if ab[sl.NextID] {
					jScope.cotBuf[sl.NextID] = append(jScope.cotBuf[sl.NextID], layBufCotContrib{srcBufExpr: seedSlots[i]})
				}
			} else {
				jScope.addHostCot(sl.NextID, seedSlots[i])
			}
		}
		if err := jScope.emitScalaBackwardStmts(eg, st.ConvStepStmts); err != nil {
			return nil, err
		}
		out := make([]ast.Expr, len(floatSlots))
		for i, sl := range floatSlots {
			var ce ast.Expr
			var err error
			if sl.IsBuf {
				ce, _, err = jScope.materializeBufCot(eg, sl.InID)
			} else {
				ce, _, err = jScope.materializeHostCot(eg, sl.InID)
			}
			if err != nil {
				return nil, err
			}
			out[i] = ce
		}
		return out, nil
	}

	// 2. Solve `J_x(R)^T * lambda = -dOut` via `Solver.bicgstab`:
	tolExpr := s.fwdHost[st.ConvTolHostVar]
	maxItExpr := s.fwdHost[st.ConvMaxItersHostVar]
	cap1e10 := g.prim(ast.OpToF64, astFloat(1e-10))
	zeroF64 := g.prim(ast.OpToF64, astFloat(0.0))
	isFinPosLoose := g.prim(ast.OpAnd,
		g.prim(ast.OpGt, tolExpr, cap1e10),
		g.prim(ast.OpEq, g.prim(ast.OpMul, tolExpr, zeroF64), zeroF64),
	)
	tightTol := g.bind("stol", g.prim(ast.OpSelect, isFinPosLoose, cap1e10, tolExpr))
	// Respect the caller's explicit `maxIters` budget, while forcing `-1` (`FAULT_NOCONVERGE`) when `maxIters <= 0`:
	adjMaxIt := g.bind("smax", g.prim(ast.OpSelect,
		g.prim(ast.OpLe, maxItExpr, astInt(0)),
		astInt(-1),
		maxItExpr,
	))

	allHost := true
	for _, sl := range floatSlots {
		if sl.IsBuf {
			allHost = false
			break
		}
	}

	var commonDim LayDim
	allEqual1DBuf := true
	for i, sl := range floatSlots {
		if !sl.IsBuf || sl.Is2D {
			allEqual1DBuf = false
			break
		}
		if i == 0 {
			commonDim = sl.Dim
		} else if !sl.Dim.Equal(commonDim) {
			allEqual1DBuf = false
			break
		}
	}

	var lambdaSlots []ast.Expr
	if len(floatSlots) == 1 && floatSlots[0].IsBuf && !floatSlots[0].Is2D &&
		(DefaultConcreteShape(floatSlots[0].ElemShape).Kind == KindFloat || DefaultConcreteShape(floatSlots[0].ElemShape).Kind == KindFloat64) {
		// Case 1: Single scalar-float `Buf[T, N]` -> direct `Solver.bicgstab` with 0 pack/unpack overhead
		// and 0 extra zip-sub dispatches inside BiCGSTAB!
		sl := floatSlots[0]
		elSh := DefaultConcreteShape(sl.ElemShape)
		adjTol := tightTol
		if elSh.Kind == KindFloat {
			adjTol = tolExpr
		}
		witView, err := s.dimWitnessViewExpr(g, sl.Dim)
		if err != nil {
			return err
		}
		zEl, err := buildZeroExpr(g, elSh, nil)
		if err != nil {
			return err
		}
		pZ := g.freshParam("sz")
		zeroBuf := g.bind("sz0", g.matMap(witView, astBlock([]string{pZ}, ast.Body{Result: zEl})))
		pN := g.freshParam("sn")
		negRhs := g.bind("srhs", g.matMap(dOutSlots[0], astBlock([]string{pN}, ast.Body{Result: g.prim(ast.OpNeg, astIdent(pN))})))

		pV := g.freshParam("sv")
		og := g.subGen()
		jvSlots, err := emitResJxT(og, []ast.Expr{astIdent(pV)})
		if err != nil {
			return err
		}
		opClos := astBlock([]string{pV}, og.finish(jvSlots[0]))

		pR := g.freshParam("sr")
		preClos := astBlock([]string{pR}, ast.Body{Result: astIdent(pR)})

		lam := g.bind("slam", g.prim(ast.OpBicgstab, negRhs, zeroBuf, adjTol, adjMaxIt, opClos, preClos))
		lambdaSlots = []ast.Expr{lam}
	} else if allHost {
		// Case 2: Pure host state (scalar, tuple, Arr, or value case class):
		slotCotShapes := make([]Shape, len(floatSlots))
		for i, sl := range floatSlots {
			slotCotShapes[i] = CotShape(DefaultConcreteShape(sl.HostShape))
		}
		dXBuf, k := packHostSlotsToF64Buf(g, dOutSlots, slotCotShapes)
		pN := g.freshParam("sn")
		negRhs := g.bind("srhs", g.matMap(dXBuf, astBlock([]string{pN}, ast.Body{Result: g.prim(ast.OpNeg, astIdent(pN))})))
		pZ := g.freshParam("sz")
		zeroBuf := g.bind("sz0", g.matMap(g.prim(ast.OpIota, astInt(k)), astBlock([]string{pZ}, ast.Body{Result: zeroF64})))

		pV := g.freshParam("sv")
		og := g.subGen()
		vSlots := unpackF64BufToHostSlots(og, astIdent(pV), slotCotShapes, k)
		jvSlots, err := emitResJxT(og, vSlots)
		if err != nil {
			return err
		}
		jvBuf, _ := packHostSlotsToF64Buf(og, jvSlots, slotCotShapes)
		opClos := astBlock([]string{pV}, og.finish(jvBuf))

		pR := g.freshParam("sr")
		preClos := astBlock([]string{pR}, ast.Body{Result: astIdent(pR)})

		lamBuf := g.bind("slam", g.prim(ast.OpBicgstab, negRhs, zeroBuf, tightTol, adjMaxIt, opClos, preClos))
		lambdaSlots = unpackF64BufToHostSlots(g, lamBuf, slotCotShapes, k)
	} else if allEqual1DBuf {
		// Case 3: Equal-dimension 1D buffers (`Buf[Struct, N]`, `(Buf[T, N], Buf[T, N])`, `PairState[N]`):
		slotCotShapes := make([]Shape, len(floatSlots))
		leavesPerSlot := make([]int, len(floatSlots))
		totalK := 0
		for i, sl := range floatSlots {
			cSh := CotShape(DefaultConcreteShape(sl.ElemShape))
			slotCotShapes[i] = cSh
			dummyG := g.subGen()
			var dummyLeaves []ast.Expr
			flattenCotValueToF64Leaves(dummyG, astIdent("_d"), cSh, &dummyLeaves)
			leavesPerSlot[i] = len(dummyLeaves)
			totalK += len(dummyLeaves)
		}
		nLenExpr, err := s.dimLenScalarExpr(g, commonDim)
		if err != nil {
			return err
		}
		nLenVar := g.bind("snl", nLenExpr)
		totalLenVar := g.bind("skn", g.prim(ast.OpMul, astInt(totalK), nLenVar))

		packBufsToFlat := func(eg *astGen, bufs []ast.Expr) ast.Expr {
			bVars := make([]string, len(bufs))
			for i, b := range bufs {
				bVars[i] = eg.bindAlways("spb", b)
			}
			pIdx := eg.freshParam("si")
			sg := eg.subGen()
			slotK := sg.bind("sk", sg.prim(ast.OpDiv, astIdent(pIdx), nLenVar))
			elemI := sg.bind("ei", sg.prim(ast.OpMod, astIdent(pIdx), nLenVar))
			var allF64 []ast.Expr
			for i := range bufs {
				el := sg.bind("sel", sg.prim(ast.OpAt, astIdent(bVars[i]), elemI))
				flattenCotValueToF64Leaves(sg, el, slotCotShapes[i], &allF64)
			}
			arr := sg.bind("sa", ast.MakeArrLit(allF64...))
			return eg.bind("sflat", eg.matMap(eg.prim(ast.OpIota, totalLenVar),
				astBlock([]string{pIdx}, sg.finish(sg.prim(ast.OpAt, arr, slotK)))))
		}
		unpackFlatToBufs := func(eg *astGen, flatBuf ast.Expr) []ast.Expr {
			fVar := eg.bindAlways("sfb", flatBuf)
			outBufs := make([]ast.Expr, len(floatSlots))
			off := 0
			for i := range floatSlots {
				kSlot := leavesPerSlot[i]
				pI := eg.freshParam("sui")
				sg := eg.subGen()
				slotLeaves := make([]ast.Expr, kSlot)
				for j := 0; j < kSlot; j++ {
					flatIdx := sg.prim(ast.OpAdd, sg.prim(ast.OpMul, astInt(off+j), nLenVar), astIdent(pI))
					slotLeaves[j] = sg.bind("suf", sg.prim(ast.OpAt, astIdent(fVar), flatIdx))
				}
				idx := 0
				rebuilt := rebuildCotValueFromF64Leaves(sg, slotCotShapes[i], slotLeaves, &idx)
				outBufs[i] = eg.bind("sub", eg.matMap(eg.prim(ast.OpIota, nLenVar), astBlock([]string{pI}, sg.finish(rebuilt))))
				off += kSlot
			}
			return outBufs
		}

		dXBuf := packBufsToFlat(g, dOutSlots)
		pN := g.freshParam("sn")
		negRhs := g.bind("srhs", g.matMap(dXBuf, astBlock([]string{pN}, ast.Body{Result: g.prim(ast.OpNeg, astIdent(pN))})))
		pZ := g.freshParam("sz")
		zeroBuf := g.bind("sz0", g.matMap(g.prim(ast.OpIota, totalLenVar), astBlock([]string{pZ}, ast.Body{Result: zeroF64})))

		pV := g.freshParam("sv")
		og := g.subGen()
		vBufs := unpackFlatToBufs(og, astIdent(pV))
		jvBufs, err := emitResJxT(og, vBufs)
		if err != nil {
			return err
		}
		jvFlat := packBufsToFlat(og, jvBufs)
		opClos := astBlock([]string{pV}, og.finish(jvFlat))

		pR := g.freshParam("sr")
		preClos := astBlock([]string{pR}, ast.Body{Result: astIdent(pR)})

		lamFlat := g.bind("slam", g.prim(ast.OpBicgstab, negRhs, zeroBuf, tightTol, adjMaxIt, opClos, preClos))
		lambdaSlots = unpackFlatToBufs(g, lamFlat)
	} else {
		// Case 4: General heterogeneous pure-float composite state (mixed host + buffer, unequal dims, or Buf2D):
		type hetSlotMeta struct {
			cotSh   Shape
			k       int
			elemCnt ast.Expr // 1 for host, dimLen for 1D buf, rowsLen*colsLen for 2D buf
			rowsCnt ast.Expr // Is2D
			colsCnt ast.Expr // Is2D
			offExpr ast.Expr // start index in flat F64 vector
			endExpr ast.Expr // exclusive end index in flat F64 vector
		}
		metas := make([]hetSlotMeta, len(floatSlots))
		curOff := astInt(0)
		for i, sl := range floatSlots {
			var cSh Shape
			if sl.IsBuf {
				cSh = CotShape(DefaultConcreteShape(sl.ElemShape))
			} else {
				cSh = CotShape(DefaultConcreteShape(sl.HostShape))
			}
			dummyG := g.subGen()
			var dummyLeaves []ast.Expr
			flattenCotValueToF64Leaves(dummyG, astIdent("_d"), cSh, &dummyLeaves)
			k := len(dummyLeaves)

			var elemCnt, rowsCnt, colsCnt ast.Expr
			if !sl.IsBuf {
				elemCnt = astInt(1)
			} else if sl.Is2D {
				rE, err := s.dimLenScalarExpr(g, sl.RowsDim)
				if err != nil {
					return err
				}
				cE, err := s.dimLenScalarExpr(g, sl.ColsDim)
				if err != nil {
					return err
				}
				rowsCnt = g.bind("shr", rE)
				colsCnt = g.bind("shc", cE)
				elemCnt = g.bind("shn", g.prim(ast.OpMul, rowsCnt, colsCnt))
			} else {
				nE, err := s.dimLenScalarExpr(g, sl.Dim)
				if err != nil {
					return err
				}
				elemCnt = g.bind("shn", nE)
			}
			slotTot := g.bind("shl", g.prim(ast.OpMul, astInt(k), elemCnt))
			nextOff := g.bind("sho", g.prim(ast.OpAdd, curOff, slotTot))
			metas[i] = hetSlotMeta{
				cotSh:   cSh,
				k:       k,
				elemCnt: elemCnt,
				rowsCnt: rowsCnt,
				colsCnt: colsCnt,
				offExpr: curOff,
				endExpr: nextOff,
			}
			curOff = nextOff
		}
		totalLenVar := curOff

		packHetToFlat := func(eg *astGen, slotExprs []ast.Expr) ast.Expr {
			boundVars := make([]string, len(slotExprs))
			hostArrVars := make([]string, len(slotExprs))
			for i, se := range slotExprs {
				if floatSlots[i].IsBuf {
					boundVars[i] = eg.bindAlways("shb", se)
				} else {
					var hLeaves []ast.Expr
					flattenCotValueToF64Leaves(eg, se, metas[i].cotSh, &hLeaves)
					if len(hLeaves) == 1 {
						boundVars[i] = eg.bindAlways("shf", hLeaves[0])
					} else {
						hostArrVars[i] = eg.bindAlways("sha", ast.MakeArrLit(hLeaves...))
					}
				}
			}
			pIdx := eg.freshParam("shi")
			readSlotBody := func(i int) ast.Body {
				bg := eg.subGen()
				m := metas[i]
				sl := floatSlots[i]
				rel := bg.bind("srel", bg.prim(ast.OpSub, astIdent(pIdx), m.offExpr))
				if !sl.IsBuf {
					if m.k == 1 {
						return bg.finish(astIdent(boundVars[i]))
					}
					return bg.finish(bg.prim(ast.OpAt, astIdent(hostArrVars[i]), rel))
				}
				leafJ := bg.bind("slj", bg.prim(ast.OpDiv, rel, m.elemCnt))
				elemIdx := bg.bind("sei", bg.prim(ast.OpMod, rel, m.elemCnt))
				var el ast.Expr
				if sl.Is2D {
					rIdx := bg.prim(ast.OpDiv, elemIdx, m.colsCnt)
					cIdx := bg.prim(ast.OpMod, elemIdx, m.colsCnt)
					el = bg.bind("sel2", bg.prim(ast.OpAt, astIdent(boundVars[i]), rIdx, cIdx))
				} else {
					el = bg.bind("sel1", bg.prim(ast.OpAt, astIdent(boundVars[i]), elemIdx))
				}
				var leaves []ast.Expr
				flattenCotValueToF64Leaves(bg, el, m.cotSh, &leaves)
				if m.k == 1 {
					return bg.finish(leaves[0])
				}
				arr := bg.bind("sla", ast.MakeArrLit(leaves...))
				return bg.finish(bg.prim(ast.OpAt, arr, leafJ))
			}
			var buildDispatchBody func(i int) ast.Body
			buildDispatchBody = func(i int) ast.Body {
				if i == len(floatSlots)-1 {
					return readSlotBody(i)
				}
				cg := eg.subGen()
				inI := cg.prim(ast.OpLt, astIdent(pIdx), metas[i].endExpr)
				ifExpr := cg.prim(ast.OpIf, inI,
					astBlock(nil, readSlotBody(i)),
					astBlock(nil, buildDispatchBody(i+1)),
				)
				return cg.finish(ifExpr)
			}
			return eg.bind("shflat", eg.matMap(eg.prim(ast.OpIota, totalLenVar),
				astBlock([]string{pIdx}, buildDispatchBody(0))))
		}

		unpackFlatToHet := func(eg *astGen, flatBuf ast.Expr) []ast.Expr {
			fVar := eg.bindAlways("shfb", flatBuf)
			out := make([]ast.Expr, len(floatSlots))
			for i, sl := range floatSlots {
				m := metas[i]
				if !sl.IsBuf {
					leaves := make([]ast.Expr, m.k)
					for j := 0; j < m.k; j++ {
						leaves[j] = eg.bind("shuf", eg.prim(ast.OpAt, astIdent(fVar), eg.prim(ast.OpAdd, m.offExpr, astInt(j))))
					}
					idx := 0
					out[i] = rebuildCotValueFromF64Leaves(eg, m.cotSh, leaves, &idx)
				} else if sl.Is2D {
					pR := eg.freshParam("sur")
					pC := eg.freshParam("suc")
					sg := eg.subGen()
					eIdx := sg.bind("suei", sg.prim(ast.OpAdd, sg.prim(ast.OpMul, astIdent(pR), m.colsCnt), astIdent(pC)))
					leaves := make([]ast.Expr, m.k)
					for j := 0; j < m.k; j++ {
						fIdx := sg.prim(ast.OpAdd, m.offExpr, sg.prim(ast.OpAdd, sg.prim(ast.OpMul, astInt(j), m.elemCnt), eIdx))
						leaves[j] = sg.bind("suf2", sg.prim(ast.OpAt, astIdent(fVar), fIdx))
					}
					idx := 0
					rebuilt := rebuildCotValueFromF64Leaves(sg, m.cotSh, leaves, &idx)
					out[i] = eg.bind("sub2", eg.prim(ast.OpTabulate2D,
						eg.prim(ast.OpIota, m.rowsCnt),
						eg.prim(ast.OpIota, m.colsCnt),
						astBlock([]string{pR, pC}, sg.finish(rebuilt)),
					))
				} else {
					pI := eg.freshParam("sui")
					sg := eg.subGen()
					leaves := make([]ast.Expr, m.k)
					for j := 0; j < m.k; j++ {
						fIdx := sg.prim(ast.OpAdd, m.offExpr, sg.prim(ast.OpAdd, sg.prim(ast.OpMul, astInt(j), m.elemCnt), astIdent(pI)))
						leaves[j] = sg.bind("suf1", sg.prim(ast.OpAt, astIdent(fVar), fIdx))
					}
					idx := 0
					rebuilt := rebuildCotValueFromF64Leaves(sg, m.cotSh, leaves, &idx)
					out[i] = eg.bind("sub1", eg.matMap(eg.prim(ast.OpIota, m.elemCnt),
						astBlock([]string{pI}, sg.finish(rebuilt))))
				}
			}
			return out
		}

		dXBuf := packHetToFlat(g, dOutSlots)
		pN := g.freshParam("sn")
		negRhs := g.bind("srhs", g.matMap(dXBuf, astBlock([]string{pN}, ast.Body{Result: g.prim(ast.OpNeg, astIdent(pN))})))
		pZ := g.freshParam("sz")
		zeroBuf := g.bind("sz0", g.matMap(g.prim(ast.OpIota, totalLenVar), astBlock([]string{pZ}, ast.Body{Result: zeroF64})))

		pV := g.freshParam("sv")
		og := g.subGen()
		vSlots := unpackFlatToHet(og, astIdent(pV))
		jvSlots, err := emitResJxT(og, vSlots)
		if err != nil {
			return err
		}
		jvFlat := packHetToFlat(og, jvSlots)
		opClos := astBlock([]string{pV}, og.finish(jvFlat))

		pR := g.freshParam("sr")
		preClos := astBlock([]string{pR}, ast.Body{Result: astIdent(pR)})

		lamFlat := g.bind("slam", g.prim(ast.OpBicgstab, negRhs, zeroBuf, tightTol, adjMaxIt, opClos, preClos))
		lambdaSlots = unpackFlatToHet(g, lamFlat)
	}

	// 3. One-shot parameter VJP at `x*` seeded with `+lambda` (zero cotangent to `xStar`, reusing cached `x*` intermediates!):
	if convergeStepHasActiveOuterParam(st, s.actHost, s.actBuf) {
		ah := make(map[string]bool, len(s.actHost))
		for k, v := range s.actHost {
			if v {
				ah[k] = true
			}
		}
		ab := make(map[string]bool, len(s.actBuf))
		for k, v := range s.actBuf {
			if v {
				ab[k] = true
			}
		}
		for _, sl := range st.ConvSlots {
			if sl.IsBuf {
				delete(ab, sl.InID)
			} else {
				delete(ah, sl.InID)
			}
		}
		propagateLayStmtsActivity(st.ConvStepStmts, ah, ab)
		pScope := s.makeScopedSubADScope(subSSA, localH, localB, ah, ab)
		pScope.hostStmtGuards = computeLayHostStmtGuards(s.plan, st.ConvStepStmts, stepHostSeeds)
		for i, sl := range floatSlots {
			if sl.IsBuf {
				if ab[sl.NextID] {
					pScope.cotBuf[sl.NextID] = append(pScope.cotBuf[sl.NextID], layBufCotContrib{srcBufExpr: lambdaSlots[i]})
				}
			} else {
				pScope.addHostCot(sl.NextID, lambdaSlots[i])
			}
		}
		if err := pScope.emitScalaBackwardStmts(g, st.ConvStepStmts); err != nil {
			return err
		}
		for hv, list := range pScope.cotHost {
			if !localH[hv] && s.actHost[hv] {
				s.cotHost[hv] = append(s.cotHost[hv], list...)
			}
		}
		for bid, list := range pScope.cotBuf {
			if !localB[bid] && s.actBuf[bid] {
				s.cotBuf[bid] = append(s.cotBuf[bid], list...)
			}
		}
	}
	return nil
}

func (s *layADScope) emitBwdTabulate2D(g *astGen, st LayStmt) error {
	// Matrix-free fusion: if every cotangent contribution on this `tabulate2d` matrix is a rank-1
	// outer product (e.g. from `Solver.luSolve`), compute `dy = sum_k (+/-) row_k(i) * col_k(j)`
	// directly in registers inside the two `reduce2d` passes with 0 extra N*N DRAM matrices!
	rawContribs := s.cotBuf[st.OutBufID]
	var fusedOuter []*layOuterProdCot
	if s.actBuf[st.OutBufID] && len(rawContribs) > 0 {
		allOuter := true
		for _, c := range rawContribs {
			if c.outerProd == nil {
				allOuter = false
				break
			}
		}
		if allOuter {
			fusedOuter = make([]*layOuterProdCot, len(rawContribs))
			for i, c := range rawContribs {
				fusedOuter[i] = c.outerProd
			}
		}
	}

	var dOutBuf ast.Expr
	if len(fusedOuter) == 0 {
		var hasCot bool
		var err error
		dOutBuf, hasCot, err = s.materializeBufCot(g, st.OutBufID)
		if err != nil || !hasCot {
			return err
		}
	}
	rowBase := st.Views[0].Base
	colBase := st.Views[1].Base
	rowSh := DefaultConcreteShape(rowBase.ElemShape)
	colSh := DefaultConcreteShape(colBase.ElemShape)
	rowAct := s.viewHasActiveLeaf(rowBase) && CotShape(rowSh).Kind != KindZeroCot
	colAct := s.viewHasActiveLeaf(colBase) && CotShape(colSh).Kind != KindZeroCot

	ad, activeCapIdx, activeCapCotShapes, err := s.lowerPlyBlockAD(
		st.PlyBody,
		st.BlockPars,
		[]Shape{rowSh, colSh},
		[]bool{rowAct, colAct},
		st.HostCaps,
		st.HostCapShapes,
		st.BufCaps,
		st.OutElemShape,
		"tabulate2d",
	)
	if err != nil {
		return err
	}
	if !rowAct && !colAct && len(activeCapIdx) == 0 && !s.hasActiveScatterBufCap(st.BufCaps) {
		return nil
	}

	var dMatVar string
	var outerRowVars, outerColVars []string
	var outerNegs []bool
	if len(fusedOuter) > 0 {
		outerRowVars = make([]string, len(fusedOuter))
		outerColVars = make([]string, len(fusedOuter))
		outerNegs = make([]bool, len(fusedOuter))
		for k, op := range fusedOuter {
			outerRowVars[k] = g.bindAlways("lur", op.rowBufExpr)
			outerColVars[k] = g.bindAlways("lux", op.colBufExpr)
			outerNegs[k] = op.negate
		}
	} else {
		dMatVar = g.bindAlways("dtab", dOutBuf)
	}
	rowLenExpr, err := s.dimLenScalarExpr(g, rowBase.Dim)
	if err != nil {
		return err
	}
	colLenExpr, err := s.dimLenScalarExpr(g, colBase.Dim)
	if err != nil {
		return err
	}
	rowLenVar := g.bind("rlen", rowLenExpr)
	colLenVar := g.bind("clen", colLenExpr)

	emitDYAt := func(sg *astGen, rIdx, cIdx ast.Expr) ast.Expr {
		if len(fusedOuter) > 0 {
			var acc ast.Expr
			for k := range fusedOuter {
				rv := sg.prim(ast.OpAt, astIdent(outerRowVars[k]), rIdx)
				cv := sg.prim(ast.OpAt, astIdent(outerColVars[k]), cIdx)
				term := sg.prim(ast.OpMul, rv, cv)
				if outerNegs[k] {
					term = sg.prim(ast.OpNeg, term)
				}
				if k == 0 {
					acc = term
				} else {
					acc = sg.prim(ast.OpAdd, acc, term)
				}
			}
			return sg.bind("dy", acc)
		}
		flatIdx := sg.prim(ast.OpAdd, sg.prim(ast.OpMul, rIdx, colLenVar), cIdx)
		return sg.bind("dy", sg.prim(ast.OpAt, astIdent(dMatVar), flatIdx))
	}

	rowViewExpr := layBufViewToExpr(g.dialect, rowBase, func(id string) string { return s.fwdIdent(id) })
	colViewExpr := layBufViewToExpr(g.dialect, colBase, func(id string) string { return s.fwdIdent(id) })
	rowWithIdx := packViewsZip2(g.dialect, rowViewExpr, g.prim(ast.OpIota, rowLenVar))
	colWithIdx := packViewsZip2(g.dialect, colViewExpr, g.prim(ast.OpIota, colLenVar))

	// 1. `dRows` (`M` elements) + `dCaps` via 2D reduction over `(rowWithIdx, colWithIdx)`:
	if rowAct || len(activeCapIdx) > 0 {
		var rowShapes []Shape
		if rowAct {
			rowShapes = append(rowShapes, CotShape(rowSh))
		}
		rowShapes = append(rowShapes, activeCapCotShapes...)
		fullRowCotSh := TupleShapeOrSingle(rowShapes)
		floatAccSh, needsFloatPack := floatOnlyCarrierShape(s.shapeMap, fullRowCotSh)
		zFloatInit, err := buildZeroExpr(g, floatAccSh, nil)
		if err != nil {
			return err
		}

		pRP := g.freshParam("rp")
		pCP := g.freshParam("cp")
		sg := g.subGen()
		rEl, rIdx := sg.unpackPair(astIdent(pRP))
		cEl, cIdx := sg.unpackPair(astIdent(pCP))
		dyEl := emitDYAt(sg, rIdx, cIdx)

		fwdIns := []ast.Expr{rEl, cEl}
		for _, hc := range st.HostCaps {
			fwdIns = append(fwdIns, s.fwdHost[hc])
		}
		for _, bc := range st.BufCaps {
			fwdIns = append(fwdIns, s.fwdBuf[bc.BufID])
		}
		_, tapes, err := ad.emitFwd(sg, fwdIns)
		if err != nil {
			return err
		}
		grads, err := ad.emitBwd(sg, tapes, dyEl, nil)
		if err != nil {
			return err
		}
		var outParts []ast.Expr
		if rowAct {
			outParts = append(outParts, grads[0])
		}
		for _, ci := range activeCapIdx {
			outParts = append(outParts, grads[2+ci])
		}
		packedOut := packExprTupleRight(outParts)
		if needsFloatPack {
			packedOut = packFloatLeavesOnlyExpr(sg, fullRowCotSh, packedOut)
		}

		rowBuf := g.bind("dtrow", g.prim(ast.OpReduce2D, rowWithIdx, colWithIdx, zFloatInit,
			astBlock([]string{pRP, pCP}, sg.finish(packedOut)),
		))
		if needsFloatPack {
			px := g.freshParam("uf")
			ug := g.subGen()
			unpackedCot := unpackFloatLeavesToCotShapeExpr(ug, fullRowCotSh, astIdent(px))
			rowBuf = g.bind("dtrowc", g.matMap(rowBuf, astBlock([]string{px}, ug.finish(unpackedCot))))
		}

		totalSlots := len(rowShapes)
		if rowAct {
			var rProj func(eg *astGen, el ast.Expr) ast.Expr
			if totalSlots > 1 {
				rProj = func(eg *astGen, el ast.Expr) ast.Expr {
					return unpackExprTupleSlotRight(eg, el, totalSlots, 0)
				}
			}
			s.propagateViewCot(g, rowBase, rowBuf, rProj, nil)
		}
		if len(activeCapIdx) > 0 {
			capsTupleSh := TupleShapeOrSingle(activeCapCotShapes)
			zCaps, err := buildZeroExpr(g, capsTupleSh, nil)
			if err != nil {
				return err
			}
			pA := g.freshParam("ca")
			pR := g.freshParam("cr")
			rg := g.subGen()
			startSlot := 0
			if rowAct {
				startSlot = 1
			}
			capParts := make([]ast.Expr, len(activeCapIdx))
			for k := range activeCapIdx {
				capParts[k] = unpackExprTupleSlotRight(rg, astIdent(pR), totalSlots, startSlot+k)
			}
			reduced := g.bind("dtcaps", g.layFold(rowBuf, zCaps,
				astBlock([]string{pA, pR}, rg.finish(buildAddCotExpr(rg, capsTupleSh, astIdent(pA), packExprTupleRight(capParts)))),
			))
			unpacked := unpackExprTupleRight(g, reduced, len(activeCapIdx))
			for k, ci := range activeCapIdx {
				s.addHostCot(st.HostCaps[ci], unpacked[k])
			}
		}
	}

	// 2. `dCols` (`N` elements) via TRANSPOSED 2D reduction over `(colWithIdx, rowWithIdx)` (`0` atomics!):
	if colAct {
		colCotSh := CotShape(colSh)
		floatColSh, needsFloatPack := floatOnlyCarrierShape(s.shapeMap, colCotSh)
		zFloatInit, err := buildZeroExpr(g, floatColSh, nil)
		if err != nil {
			return err
		}

		pCP := g.freshParam("cp")
		pRP := g.freshParam("rp")
		sg := g.subGen()
		cEl, cIdx := sg.unpackPair(astIdent(pCP))
		rEl, rIdx := sg.unpackPair(astIdent(pRP))
		dyEl := emitDYAt(sg, rIdx, cIdx)

		fwdIns := []ast.Expr{rEl, cEl}
		for _, hc := range st.HostCaps {
			fwdIns = append(fwdIns, s.fwdHost[hc])
		}
		for _, bc := range st.BufCaps {
			fwdIns = append(fwdIns, s.fwdBuf[bc.BufID])
		}
		_, tapes, err := ad.emitFwd(sg, fwdIns)
		if err != nil {
			return err
		}
		grads, err := ad.emitBwd(sg, tapes, dyEl, nil)
		if err != nil {
			return err
		}
		dColExpr := grads[1]
		if needsFloatPack {
			dColExpr = packFloatLeavesOnlyExpr(sg, colCotSh, dColExpr)
		}

		dColBuf := g.bind("dtcol", g.prim(ast.OpReduce2D, colWithIdx, rowWithIdx, zFloatInit,
			astBlock([]string{pCP, pRP}, sg.finish(dColExpr)),
		))
		if needsFloatPack {
			px := g.freshParam("uf")
			ug := g.subGen()
			unpackedCot := unpackFloatLeavesToCotShapeExpr(ug, colCotSh, astIdent(px))
			dColBuf = g.bind("dtcolc", g.matMap(dColBuf, astBlock([]string{px}, ug.finish(unpackedCot))))
		}
		s.propagateViewCot(g, colBase, dColBuf, nil, nil)
	}
	if s.hasActiveScatterBufCap(st.BufCaps) {
		pR := g.freshParam("tr")
		rowMat := g.bind("tbrm", g.matMap(rowViewExpr, astBlock([]string{pR}, ast.Body{Result: astIdent(pR)})))
		pC := g.freshParam("tc")
		colMat := g.bind("tbcm", g.matMap(colViewExpr, astBlock([]string{pC}, ast.Body{Result: astIdent(pC)})))
		flatRange := g.prim(ast.OpIota, g.prim(ast.OpMul, rowLenVar, colLenVar))
		if err := s.emitActiveBufCapScatters(g, ad, st.BufCaps, 2+len(st.HostCaps), flatRange, func(eg *astGen, flatIdx ast.Expr) ([]ast.Expr, error) {
			rIdx := eg.bind("tbr", eg.prim(ast.OpDiv, flatIdx, colLenVar))
			cIdx := eg.bind("tbc", eg.prim(ast.OpMod, flatIdx, colLenVar))
			rEl := eg.bind("tbre", eg.prim(ast.OpAt, rowMat, rIdx))
			cEl := eg.bind("tbce", eg.prim(ast.OpAt, colMat, cIdx))
			dyEl := emitDYAt(eg, rIdx, cIdx)
			fwdIns := []ast.Expr{rEl, cEl}
			for _, hc := range st.HostCaps {
				fwdIns = append(fwdIns, s.fwdHost[hc])
			}
			for _, bc := range st.BufCaps {
				fwdIns = append(fwdIns, s.fwdBuf[bc.BufID])
			}
			_, tapes, err := ad.emitFwd(eg, fwdIns)
			if err != nil {
				return nil, err
			}
			return ad.emitBwd(eg, tapes, dyEl, nil)
		}); err != nil {
			return err
		}
	}
	return nil
}

func collectScalaDefinedIDsInStmts(stmts []LayStmt) (hosts map[string]bool, bufs map[string]bool) {
	hosts = map[string]bool{}
	bufs = map[string]bool{}
	var walkVal func(v LayVal)
	walkVal = func(v LayVal) {
		switch v.Kind {
		case LayValHost:
			hosts[v.HostVar] = true
		case LayValBuf:
			if v.View != nil && v.View.Kind == LayViewPhysical {
				bufs[v.View.BufID] = true
			}
		case LayValPair:
			walkVal(*v.Left)
			walkVal(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				walkVal(f)
			}
		}
	}
	var walk func(list []LayStmt)
	walk = func(list []LayStmt) {
		for _, st := range list {
			switch st.Kind {
			case LayStmtHost, LayStmtInject:
				hosts[st.OutHostVar] = true
			case LayStmtMatView, LayStmtCollect, LayStmtReduce2D, LayStmtLuSolveFactored, LayStmtKrylov, LayStmtScatterAdd:
				bufs[st.OutBufID] = true
			case LayStmtConverge:
				for _, sl := range st.ConvSlots {
					if sl.IsBuf {
						bufs[sl.OutID] = true
					} else {
						hosts[sl.OutID] = true
					}
				}
			case LayStmtEvolve:
				for i, sl := range st.EvolveSlots {
					if sl.IsBuf {
						bufs[sl.OutID] = true
					} else {
						hosts[sl.OutID] = true
					}
					bufs[evolveAnchorSSAID(st, i)] = true
				}
				for _, aid := range st.EvolveAnchorBufIDs {
					if aid != "" {
						bufs[aid] = true
					}
				}
			case LayStmtLuSolve:
				bufs[st.OutBufID] = true
				bufs[st.OutBufID+"_lu"] = true
				bufs[st.OutBufID+"_piv"] = true
			case LayStmtLuFactor:
				bufs[st.OutBufID] = true
				bufs[st.LuOutPivBufID] = true
			case LayStmtUnzip:
				for _, bid := range st.UnzipBufIDs {
					bufs[bid] = true
				}
			case LayStmtCustomGrad:
				walkVal(st.CustomOutVal)
			case LayStmtIf:
				walk(st.ThenStmts)
				walk(st.ElseStmts)
				for _, bs := range st.BranchSlots {
					if bs.IsBuf {
						bufs[bs.OutID] = true
					} else {
						hosts[bs.OutID] = true
					}
				}
			}
		}
	}
	walk(stmts)
	return hosts, bufs
}

func (s *layADScope) emitBwdScalaIf(g *astGen, st LayStmt) error {
	type branchOutCot struct {
		slot    LayBranchSlot
		cotExpr ast.Expr
	}
	var activeOuts []branchOutCot
	for _, bs := range st.BranchSlots {
		if bs.IsBuf {
			ce, has, err := s.materializeBufCot(g, bs.OutID)
			if err != nil {
				return err
			}
			if has {
				activeOuts = append(activeOuts, branchOutCot{slot: bs, cotExpr: ce})
			}
		} else {
			ce, has, err := s.materializeHostCot(g, bs.OutID)
			if err != nil {
				return err
			}
			if has {
				activeOuts = append(activeOuts, branchOutCot{slot: bs, cotExpr: ce})
			}
		}
	}
	if len(activeOuts) == 0 {
		return nil
	}

	ssaName := func(id string) string { return "ssa_" + id }
	thenLocalH, thenLocalB := collectScalaDefinedIDsInStmts(st.ThenStmts)
	elseLocalH, elseLocalB := collectScalaDefinedIDsInStmts(st.ElseStmts)

	gThen := g.subGen()
	if err := emitScalaLayStmtsPrimal(gThen, s.shapeMap, st.ThenStmts, ssaName, nil); err != nil {
		return err
	}
	thenScope := s.cloneEmptyCotScope()
	thenScope.hostStmtGuards = computeLayHostStmtGuards(s.plan, st.ThenStmts, collectBranchSlotHostSeeds(st.BranchSlots, true))
	for _, ao := range activeOuts {
		if ao.slot.IsBuf {
			if thenScope.actBuf[ao.slot.ThenID] {
				thenScope.cotBuf[ao.slot.ThenID] = append(thenScope.cotBuf[ao.slot.ThenID], layBufCotContrib{srcBufExpr: ao.cotExpr})
			}
		} else {
			thenScope.addHostCot(ao.slot.ThenID, ao.cotExpr)
		}
	}
	if err := thenScope.emitScalaBackwardStmts(gThen, st.ThenStmts); err != nil {
		return err
	}

	gElse := g.subGen()
	if err := emitScalaLayStmtsPrimal(gElse, s.shapeMap, st.ElseStmts, ssaName, nil); err != nil {
		return err
	}
	elseScope := s.cloneEmptyCotScope()
	elseScope.hostStmtGuards = computeLayHostStmtGuards(s.plan, st.ElseStmts, collectBranchSlotHostSeeds(st.BranchSlots, false))
	for _, ao := range activeOuts {
		if ao.slot.IsBuf {
			if elseScope.actBuf[ao.slot.ElseID] {
				elseScope.cotBuf[ao.slot.ElseID] = append(elseScope.cotBuf[ao.slot.ElseID], layBufCotContrib{srcBufExpr: ao.cotExpr})
			}
		} else {
			elseScope.addHostCot(ao.slot.ElseID, ao.cotExpr)
		}
	}
	if err := elseScope.emitScalaBackwardStmts(gElse, st.ElseStmts); err != nil {
		return err
	}

	type outerCotTarget struct {
		id    string
		isBuf bool
	}
	var targets []outerCotTarget
	for hv := range s.plan.HostShapes {
		if thenLocalH[hv] || elseLocalH[hv] {
			continue
		}
		if len(thenScope.cotHost[hv]) > 0 || len(elseScope.cotHost[hv]) > 0 {
			targets = append(targets, outerCotTarget{id: hv, isBuf: false})
		}
	}
	for i := 0; i < len(targets); i++ {
		for j := i + 1; j < len(targets); j++ {
			if targets[j].id < targets[i].id {
				targets[i], targets[j] = targets[j], targets[i]
			}
		}
	}
	for _, bid := range s.plan.BufOrder {
		if thenLocalB[bid] || elseLocalB[bid] {
			continue
		}
		if len(thenScope.cotBuf[bid]) > 0 || len(elseScope.cotBuf[bid]) > 0 {
			targets = append(targets, outerCotTarget{id: bid, isBuf: true})
		}
	}
	if len(targets) == 0 {
		return nil
	}

	thenOuts := make([]ast.Expr, len(targets))
	elseOuts := make([]ast.Expr, len(targets))
	for i, tgt := range targets {
		if tgt.isBuf {
			te, _, err := thenScope.materializeBufCot(gThen, tgt.id)
			if err != nil {
				return err
			}
			ee, _, err := elseScope.materializeBufCot(gElse, tgt.id)
			if err != nil {
				return err
			}
			thenOuts[i] = te
			elseOuts[i] = ee
		} else {
			te, _, err := thenScope.materializeHostCot(gThen, tgt.id)
			if err != nil {
				return err
			}
			ee, _, err := elseScope.materializeHostCot(gElse, tgt.id)
			if err != nil {
				return err
			}
			thenOuts[i] = te
			elseOuts[i] = ee
		}
	}

	ifRes := g.bind("dif", g.prim(ast.OpIf, s.fwdHost[st.CondHostVar],
		astBlock(nil, gThen.finish(packExprTupleRight(thenOuts))),
		astBlock(nil, gElse.finish(packExprTupleRight(elseOuts))),
	))
	unpacked := unpackExprTupleRight(g, ifRes, len(targets))
	for i, tgt := range targets {
		if tgt.isBuf {
			s.cotBuf[tgt.id] = append(s.cotBuf[tgt.id], layBufCotContrib{srcBufExpr: unpacked[i]})
		} else {
			s.addHostCot(tgt.id, unpacked[i])
		}
	}
	return nil
}

func (s *layADScope) packLayValScalaCot(g *astGen, v LayVal, cotTy ast.TypeExpr) (ast.Expr, bool, error) {
	switch v.Kind {
	case LayValHost:
		ce, has, err := s.materializeHostCot(g, v.HostVar)
		if err != nil {
			return ast.Expr{}, false, err
		}
		anon := 0
		scalaSh, err := resolveTypeExprRec(s.shapeMap, cotTy, nil, nil, KindFloat, &anon, true)
		if err != nil {
			return ast.Expr{}, false, err
		}
		internalSh := CotShape(DefaultConcreteShape(v.HostShape))
		return projectInternalCotToScalaCotExpr(g, ce, internalSh, DefaultConcreteShape(scalaSh)), has, nil

	case LayValBuf:
		bid := v.View.BufID
		be, has, err := s.materializeBufCot(g, bid)
		if err != nil {
			return ast.Expr{}, false, err
		}
		internalElem := CotShape(DefaultConcreteShape(v.View.ElemShape))
		if cotTy.Kind == ast.TypeArray && cotTy.Elem != nil {
			anon := 0
			scalaElem, err := resolveTypeExprRec(s.shapeMap, *cotTy.Elem, nil, nil, KindFloat, &anon, true)
			if err == nil && !DefaultConcreteShape(scalaElem).Equal(internalElem) {
				pe := g.freshParam("prj")
				sg := g.subGen()
				prjEl := projectInternalCotToScalaCotExpr(sg, astIdent(pe), internalElem, DefaultConcreteShape(scalaElem))
				be = g.bind("cprj", g.matMap(be, astBlock([]string{pe}, sg.finish(prjEl))))
			}
		}
		if cotTy.IsBuf2D {
			rLen, err := s.dimLenScalarExpr(g, v.View.RowsDim)
			if err != nil {
				return ast.Expr{}, false, err
			}
			cLen, err := s.dimLenScalarExpr(g, v.View.ColsDim)
			if err != nil {
				return ast.Expr{}, false, err
			}
			cLenVar := g.bind("clen", cLen)
			flatVar := g.bindAlways("cfmat", be)
			pi := g.freshParam("ri")
			pj := g.freshParam("cj")
			flatIdx := g.prim(ast.OpAdd, g.prim(ast.OpMul, astIdent(pi), cLenVar), astIdent(pj))
			be = g.bind("cmat2d", g.prim(ast.OpTabulate2D,
				g.prim(ast.OpIota, rLen),
				g.prim(ast.OpIota, cLenVar),
				astBlock([]string{pi, pj}, ast.Body{Result: g.prim(ast.OpAt, astIdent(flatVar), flatIdx)}),
			))
		}
		return be, has, nil

	case LayValPair:
		children := layTupleValChildren(v)
		parts := make([]ast.Expr, len(children))
		anyHas := false
		for i, ch := range children {
			var elTy ast.TypeExpr
			if cotTy.Kind == ast.TypeTuple && i < len(cotTy.Tuple) {
				elTy = cotTy.Tuple[i]
			}
			pe, ph, err := s.packLayValScalaCot(g, ch, elTy)
			if err != nil {
				return ast.Expr{}, false, err
			}
			parts[i] = pe
			if ph {
				anyHas = true
			}
		}
		return astMakeTuple(parts), anyHas, nil

	case LayValContainer:
		cotSD, okCot := s.shapeMap[cotTy.Name]
		if !okCot {
			return ast.Expr{}, false, fmt.Errorf("internal error: missing cotangent container shape %q", cotTy.Name)
		}
		fieldByName := map[string]LayVal{}
		for i, sn := range v.SlotNames {
			fieldByName[sn] = v.Fields[i]
		}
		args := make([]ast.Expr, len(cotSD.Slots))
		anyHas := false
		for i, csl := range cotSD.Slots {
			fe, fh, err := s.packLayValScalaCot(g, fieldByName[csl.Name], csl.Type)
			if err != nil {
				return ast.Expr{}, false, err
			}
			args[i] = fe
			if fh {
				anyHas = true
			}
		}
		return astLayShapeCtor(cotSD, args), anyHas, nil
	}
	return astZeroCot(), false, nil
}

func (s *layADScope) emitBwdStageCustomGrad(g *astGen, st LayStmt) error {
	ov := st.CustomGradSpec
	dOutExpr, hasAnyCot, err := s.packLayValScalaCot(g, st.CustomOutVal, ov.OutCotType)
	if err != nil || !hasAnyCot {
		return err
	}
	ssaName := func(id string) string { return s.fwdIdent(id) }
	dimCount := len(ov.DimParams)
	bwdArgs := make([]ast.Expr, 0, dimCount+2)
	for i := 0; i < dimCount; i++ {
		dExpr, err := s.dimLenScalarExpr(g, st.CustomDimArgs[i])
		if err != nil {
			return err
		}
		bwdArgs = append(bwdArgs, dExpr)
	}
	bwdArgs = append(bwdArgs, astIdent(ssaName(st.CustomTapeID)), dOutExpr)

	r := astIdent(ov.Module)
	gradRes := g.bind("cstg", ast.Expr{
		Kind:         ast.ExprSend,
		Receiver:     &r,
		Selector:     ov.BwdMethodSel,
		Args:         bwdArgs,
		SendKind:     ast.SendModuleMethod,
		TargetModule: ov.Module,
	})

	for j, p := range ov.Params {
		if !ov.ParamActive[j] {
			continue
		}
		if err := s.seedScalaResultCotangent(g, st.CustomArgVals[dimCount+j], ov.ParamCotTypes[j], astSlotRead(gradRes, p.Name)); err != nil {
			return err
		}
	}
	return nil
}

func collectLayValHostVarsSet(v LayVal) map[string]bool {
	out := map[string]bool{}
	var walk func(cur LayVal)
	walk = func(cur LayVal) {
		switch cur.Kind {
		case LayValHost:
			if cur.HostVar != "" {
				out[cur.HostVar] = true
			}
		case LayValPair:
			if cur.Left != nil {
				walk(*cur.Left)
			}
			if cur.Right != nil {
				walk(*cur.Right)
			}
		case LayValContainer:
			for _, f := range cur.Fields {
				walk(f)
			}
		}
	}
	walk(v)
	return out
}

func collectBranchSlotHostSeeds(slots []LayBranchSlot, isThen bool) map[string]bool {
	out := map[string]bool{}
	for _, bs := range slots {
		if bs.IsBuf {
			continue
		}
		if isThen {
			out[bs.ThenID] = true
		} else {
			out[bs.ElseID] = true
		}
	}
	return out
}

type hostBoolCondGuard struct {
	gTrue  *fwdGuard
	gFalse *fwdGuard
	exact  bool
	total  bool // evaluating it never faults, so it may be tested even where the closure would not have evaluated it
}

func evalLayHostBoolCondGuard(
	e ast.Expr,
	inSet map[string]bool,
	hostShapes map[string]Shape,
	shadowed map[string]bool,
	localBool map[string]hostBoolCondGuard,
) hostBoolCondGuard {
	switch e.Kind {
	case ast.ExprBool:
		if e.BoolVal {
			return hostBoolCondGuard{gTrue: fwdGuardTrue, gFalse: fwdGuardFalse, exact: true}
		}
		return hostBoolCondGuard{gTrue: fwdGuardFalse, gFalse: fwdGuardTrue, exact: true}
	case ast.ExprIdent:
		if lb, ok := localBool[e.Sym]; ok {
			return lb
		}
		if !shadowed[e.Sym] && inSet[e.Sym] && hostShapes[e.Sym].Kind == KindBool {
			return hostBoolCondGuard{
				gTrue:  fgMakeAtom(e.Sym, false),
				gFalse: fgMakeAtom(e.Sym, true),
				exact:  true,
			}
		}
	case ast.ExprSend:
		if e.SendKind == ast.SendValue && e.Receiver != nil {
			switch e.EffectiveOp() {
			case ast.OpNot:
				if len(e.Args) == 0 {
					sub := evalLayHostBoolCondGuard(*e.Receiver, inSet, hostShapes, shadowed, localBool)
					return hostBoolCondGuard{gTrue: sub.gFalse, gFalse: sub.gTrue, exact: sub.exact, total: sub.total}
				}
			case ast.OpAnd:
				if len(e.Args) == 1 {
					lhs := evalLayHostBoolCondGuard(*e.Receiver, inSet, hostShapes, shadowed, localBool)
					rhs := evalLayHostBoolCondGuard(e.Args[0], inSet, hostShapes, shadowed, localBool)
					if !lhs.exact {
						out := hostBoolCondGuard{gTrue: lhs.gTrue, gFalse: fwdGuardTrue, exact: false}
						if rhs.total {
							out.gTrue = fgMakeAnd(lhs.gTrue, rhs.gTrue)
						}
						return out
					}
					return hostBoolCondGuard{
						gTrue:  fgMakeAnd(lhs.gTrue, rhs.gTrue),
						gFalse: fgMakeOr(lhs.gFalse, rhs.gFalse),
						exact:  lhs.exact && rhs.exact,
						total:  lhs.total && rhs.total,
					}
				}
			case ast.OpOr:
				if len(e.Args) == 1 {
					lhs := evalLayHostBoolCondGuard(*e.Receiver, inSet, hostShapes, shadowed, localBool)
					rhs := evalLayHostBoolCondGuard(e.Args[0], inSet, hostShapes, shadowed, localBool)
					if !lhs.exact {
						out := hostBoolCondGuard{gTrue: fwdGuardTrue, gFalse: lhs.gFalse, exact: false}
						if rhs.total {
							out.gFalse = fgMakeAnd(lhs.gFalse, rhs.gFalse)
						}
						return out
					}
					return hostBoolCondGuard{
						gTrue:  fgMakeOr(lhs.gTrue, rhs.gTrue),
						gFalse: fgMakeAnd(lhs.gFalse, rhs.gFalse),
						exact:  lhs.exact && rhs.exact,
						total:  lhs.total && rhs.total,
					}
				}
			case ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe:
				if len(localBool) > 0 {
					if lb, ok := localBool[hostCondKey(e)]; ok {
						return lb
					}
				}
			}
		}
	}
	return hostBoolCondGuard{gTrue: fwdGuardTrue, gFalse: fwdGuardTrue, exact: false}
}

// hostCondKey is the `localBool` key of a closure comparison lifted by `liftClosureHostConds` (never a valid identifier).
func hostCondKey(e ast.Expr) string { return "cond:" + ast.FormatExpr(e) }

// mayFaultOp reports whether `op` can raise a fault on finite inputs.
func mayFaultOp(op ast.PrimOp) bool {
	switch op {
	case ast.OpDiv, ast.OpMod, ast.OpSqrt, ast.OpLn, ast.OpRsqrt, ast.OpFloorI32, ast.OpToI32, ast.OpSin, ast.OpCos, ast.OpExp, ast.OpAt:
		return true
	}
	return false
}

func exprMayFault(e ast.Expr) bool {
	if e.Receiver != nil && exprMayFault(*e.Receiver) {
		return true
	}
	for _, a := range e.Args {
		if exprMayFault(a) {
			return true
		}
	}
	for _, el := range e.Tuple {
		if exprMayFault(el) {
			return true
		}
	}
	if e.BlockBody != nil {
		for _, as := range e.BlockBody.Assigns {
			if exprMayFault(as.Value) {
				return true
			}
		}
		if exprMayFault(e.BlockBody.Result) {
			return true
		}
	}
	if e.Kind == ast.ExprSend {
		// A call to a method may fault anywhere in its body.
		return e.SendKind != ast.SendValue || mayFaultOp(e.EffectiveOp())
	}
	return false
}

// liftClosureHostConds gives `computeLayHostStmtGuards` a host variable for each comparison that a closure makes
// between host values only, such as `y > 0.0` in
//
//	val r = y.sqrt
//	xs.view.map { x => select(y > 0.0, x * r, x * y) }
//
// Guards can only name host variables, so without one `r` counts as always live: the tape and the reverse sweep then
// raise its fault even when no element uses it. Closure bodies are left unchanged. Runs after
// `normalizeScalaLayPlanViews`, which folds mapped views into `PlyBody`.
//
// Only closures that capture a host value which may fault are considered, and only comparisons that cannot fault
// themselves are lifted: the closure may never have evaluated them. That also makes it safe to place each one before
// the outermost `if` where its operands are defined, so that guards on values defined there can use it.
func liftClosureHostConds(plan *LayKernelPlan) {
	mayFault := map[string]bool{}
	canFault := func(e ast.Expr, inVars []string) bool {
		for _, hv := range inVars {
			if mayFault[hv] {
				return true
			}
		}
		return exprMayFault(e)
	}
	// `visit` returns the rewritten statements and the lifted conditions that don't depend on anything they define.
	var visit func(stmts []LayStmt) (out, hoisted []LayStmt)
	visit = func(stmts []LayStmt) (out, hoisted []LayStmt) {
		local := map[string]bool{}
		place := func(conds []LayStmt) {
			for _, c := range conds {
				usesLocal := false
				for _, hv := range c.HostInVars {
					usesLocal = usesLocal || local[hv]
				}
				if usesLocal {
					out = append(out, c)
				} else {
					hoisted = append(hoisted, c)
				}
			}
		}
		for _, st := range stmts {
			switch st.Kind {
			case LayStmtHost:
				if canFault(st.HostExpr, st.HostInVars) {
					mayFault[st.OutHostVar] = true
				}
			case LayStmtIf:
				var fromThen, fromElse []LayStmt
				st.ThenStmts, fromThen = visit(st.ThenStmts)
				st.ElseStmts, fromElse = visit(st.ElseStmts)
				place(fromThen)
				place(fromElse)
				for _, bs := range st.BranchSlots {
					if !bs.IsBuf && (mayFault[bs.ThenID] || mayFault[bs.ElseID]) {
						mayFault[bs.OutID] = true
					}
				}
			default:
				capFaults := false
				for _, hc := range st.HostCaps {
					capFaults = capFaults || mayFault[hc]
				}
				if !capFaults {
					break
				}
				conds := collectClosureHostConds(st.PlyBody, st.HostCaps)
				keys := make([]string, 0, len(conds))
				for k, cond := range conds {
					if !canFault(cond.expr, cond.inVars) {
						keys = append(keys, k)
					}
				}
				sort.Strings(keys)
				for _, k := range keys {
					cond := conds[k]
					shapes := make([]Shape, len(cond.inVars))
					for i, v := range cond.inVars {
						shapes[i] = plan.HostShapes[v]
					}
					n := len(plan.HostShapes) + 1
					hv := fmt.Sprintf("h_%d", n)
					for _, taken := plan.HostShapes[hv]; taken; _, taken = plan.HostShapes[hv] {
						n++
						hv = fmt.Sprintf("h_%d", n)
					}
					plan.HostShapes[hv] = ScalarShape(KindBool)
					place([]LayStmt{{
						Kind:         LayStmtHost,
						HostExpr:     cond.expr,
						HostInVars:   cond.inVars,
						HostInShapes: shapes,
						OutHostVar:   hv,
						OutHostShape: ScalarShape(KindBool),
					}})
					if st.HostConds == nil {
						st.HostConds = map[string]string{}
					}
					st.HostConds[k] = hv
				}
			}
			defined, _ := collectScalaDefinedIDsInStmts([]LayStmt{st})
			for hv := range defined {
				local[hv] = true
			}
			out = append(out, st)
		}
		return out, hoisted
	}
	// Nothing is left to hoist past at the top level: conditions on parameters alone can come first.
	out, hoisted := visit(plan.Stmts)
	plan.Stmts = append(hoisted, out...)
}

type closureHostCond struct {
	expr   ast.Expr
	inVars []string
}

// maxLiftedCondNodes bounds a lifted comparison after its local temporaries are substituted in.
const maxLiftedCondNodes = 64

// collectClosureHostConds finds the comparisons in `body` whose operands are literals, scalar captures in `hostCaps`
// and arithmetic on those, rewritten in terms of host variables. Keys are `hostCondKey` of the comparison as written.
func collectClosureHostConds(body ast.Body, hostCaps []string) map[string]closureHostCond {
	found := map[string]closureHostCond{}
	ambiguous := map[string]bool{}
	// `env` maps every name in scope to its host-only value, or nil when it depends on an element.
	env := make(map[string]*ast.Expr, len(hostCaps))
	for _, hc := range hostCaps {
		id := astIdent(hc)
		env[layHostCapParam(hc)] = &id
	}
	var noteHostVars func(e ast.Expr, used map[string]bool, budget *int)
	noteHostVars = func(e ast.Expr, used map[string]bool, budget *int) {
		*budget--
		if e.Kind == ast.ExprIdent {
			used[e.Sym] = true
		}
		if e.Receiver != nil {
			noteHostVars(*e.Receiver, used, budget)
		}
		for _, a := range e.Args {
			noteHostVars(a, used, budget)
		}
	}
	var resolve func(e ast.Expr, env map[string]*ast.Expr, used map[string]bool, budget *int) (ast.Expr, bool)
	resolve = func(e ast.Expr, env map[string]*ast.Expr, used map[string]bool, budget *int) (ast.Expr, bool) {
		if *budget--; *budget < 0 {
			return e, false
		}
		switch e.Kind {
		case ast.ExprInt, ast.ExprFloat, ast.ExprBool:
			return e.Clone(), true
		case ast.ExprIdent:
			v := env[e.Sym]
			if v == nil {
				return e, false
			}
			// Values in `env` are already in terms of host variables.
			noteHostVars(*v, used, budget)
			return v.Clone(), *budget >= 0
		case ast.ExprSend:
			if e.SendKind != ast.SendValue || e.Receiver == nil {
				return e, false
			}
			switch e.EffectiveOp() {
			case ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe, ast.OpNot, ast.OpAnd, ast.OpOr,
				ast.OpAdd, ast.OpSub, ast.OpMul, ast.OpDiv, ast.OpMod, ast.OpNeg,
				ast.OpSqrt, ast.OpLn, ast.OpAtan2, ast.OpRsqrt, ast.OpToF32, ast.OpToF64, ast.OpToI32, ast.OpFloorI32:
			default:
				return e, false
			}
			out := e.Clone()
			r, ok := resolve(*e.Receiver, env, used, budget)
			if !ok {
				return e, false
			}
			out.Receiver = &r
			for i, a := range e.Args {
				ra, ok := resolve(a, env, used, budget)
				if !ok {
					return e, false
				}
				out.Args[i] = ra
			}
			return out, true
		}
		return e, false
	}
	var walk func(e ast.Expr, env map[string]*ast.Expr)
	var walkBody func(b ast.Body, params []string, env map[string]*ast.Expr)
	walkBody = func(b ast.Body, params []string, outer map[string]*ast.Expr) {
		env := make(map[string]*ast.Expr, len(outer)+len(params)+len(b.Assigns))
		for k, v := range outer {
			env[k] = v
		}
		for _, p := range params {
			env[p] = nil
		}
		for _, as := range b.Assigns {
			walk(as.Value, env)
			for _, tp := range as.TuplePat {
				env[tp] = nil
			}
			if as.Var != "" {
				env[as.Var] = nil
				budget := maxLiftedCondNodes
				if v, ok := resolve(as.Value, env, map[string]bool{}, &budget); ok {
					env[as.Var] = &v
				}
			}
		}
		walk(b.Result, env)
	}
	walk = func(e ast.Expr, env map[string]*ast.Expr) {
		if e.Kind == ast.ExprSend && e.SendKind == ast.SendValue {
			switch e.EffectiveOp() {
			case ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe:
				used := map[string]bool{}
				budget := maxLiftedCondNodes
				v, ok := resolve(e, env, used, &budget)
				k := hostCondKey(e)
				if prev, dup := found[k]; !ok || (dup && ast.FormatExpr(prev.expr) != ast.FormatExpr(v)) {
					ambiguous[k] = true
				} else if len(used) > 0 {
					inVars := make([]string, 0, len(used))
					for hv := range used {
						inVars = append(inVars, hv)
					}
					sort.Strings(inVars)
					found[k] = closureHostCond{expr: v, inVars: inVars}
				}
			}
		}
		if e.Receiver != nil {
			walk(*e.Receiver, env)
		}
		for _, a := range e.Args {
			walk(a, env)
		}
		for _, el := range e.Tuple {
			walk(el, env)
		}
		if e.BlockBody != nil {
			walkBody(*e.BlockBody, e.BlockPars, env)
		}
	}
	walkBody(body, nil, env)
	for k := range ambiguous {
		delete(found, k)
	}
	return found
}

func propagateLayHostExprGuardsRec(
	e ast.Expr,
	g *fwdGuard,
	inSet map[string]bool,
	hostShapes map[string]Shape,
	shadowed map[string]bool,
	localBool map[string]hostBoolCondGuard,
	localSet map[string]bool,
	addLocal func(string, *fwdGuard),
	add func(string, *fwdGuard),
) {
	if g == nil || g.kind == fgFalse {
		return
	}
	if e.Kind == ast.ExprSend && len(localBool) > 0 {
		switch e.EffectiveOp() {
		case ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe:
			// A lifted comparison is live wherever the closure evaluates it.
			if lb, ok := localBool[hostCondKey(e)]; ok && lb.gTrue.kind == fgAtom {
				add(lb.gTrue.varName, g)
			}
		}
	}
	switch e.Kind {
	case ast.ExprIdent:
		if localSet[e.Sym] {
			addLocal(e.Sym, g)
			return
		}
		if !shadowed[e.Sym] && inSet[e.Sym] {
			add(e.Sym, g)
		}
	case ast.ExprTuple:
		for _, el := range e.Tuple {
			propagateLayHostExprGuardsRec(el, g, inSet, hostShapes, shadowed, localBool, localSet, addLocal, add)
		}
	case ast.ExprBlock:
		if e.BlockBody != nil {
			b := e.BlockBody
			subShadow := make(map[string]bool, len(shadowed)+len(e.BlockPars)+len(b.Assigns))
			for k, v := range shadowed {
				subShadow[k] = v
			}
			for _, bp := range e.BlockPars {
				subShadow[bp] = true
			}
			subLocalBool := make(map[string]hostBoolCondGuard, len(localBool)+len(b.Assigns))
			for k, v := range localBool {
				subLocalBool[k] = v
			}
			subLocalSet := make(map[string]bool, len(localSet)+len(b.Assigns)*2)
			for k, v := range localSet {
				subLocalSet[k] = v
			}
			definedHere := map[string]bool{}
			for _, asgn := range b.Assigns {
				if asgn.Var != "" {
					subLocalBool[asgn.Var] = evalLayHostBoolCondGuard(asgn.Value, inSet, hostShapes, subShadow, subLocalBool)
					subShadow[asgn.Var] = true
					subLocalSet[asgn.Var] = true
					definedHere[asgn.Var] = true
				}
				for _, tp := range asgn.TuplePat {
					delete(subLocalBool, tp)
					subShadow[tp] = true
					subLocalSet[tp] = true
					definedHere[tp] = true
				}
			}
			localGuards := map[string]*fwdGuard{}
			subAddLocal := func(lv string, fg *fwdGuard) {
				if definedHere[lv] {
					localGuards[lv] = fgMakeOr(localGuards[lv], fg)
				} else if addLocal != nil {
					addLocal(lv, fg)
				}
			}
			propagateLayHostExprGuardsRec(b.Result, g, inSet, hostShapes, subShadow, subLocalBool, subLocalSet, subAddLocal, add)
			for i := len(b.Assigns) - 1; i >= 0; i-- {
				asgn := b.Assigns[i]
				gAsgn := fwdGuardFalse
				if asgn.Var != "" {
					gAsgn = fgMakeOr(gAsgn, localGuards[asgn.Var])
				}
				for _, tp := range asgn.TuplePat {
					gAsgn = fgMakeOr(gAsgn, localGuards[tp])
				}
				if gAsgn.kind == fgFalse {
					continue
				}
				propagateLayHostExprGuardsRec(asgn.Value, gAsgn, inSet, hostShapes, subShadow, subLocalBool, subLocalSet, subAddLocal, add)
			}
		}
	case ast.ExprSend:
		if e.SendKind == ast.SendValue && e.Receiver != nil {
			op := e.EffectiveOp()
			if (op == ast.OpSelect || op == ast.OpIf) && len(e.Args) == 2 {
				propagateLayHostExprGuardsRec(*e.Receiver, g, inSet, hostShapes, shadowed, localBool, localSet, addLocal, add)
				cg := evalLayHostBoolCondGuard(*e.Receiver, inSet, hostShapes, shadowed, localBool)
				propagateLayHostExprGuardsRec(e.Args[0], fgMakeAnd(g, cg.gTrue), inSet, hostShapes, shadowed, localBool, localSet, addLocal, add)
				propagateLayHostExprGuardsRec(e.Args[1], fgMakeAnd(g, cg.gFalse), inSet, hostShapes, shadowed, localBool, localSet, addLocal, add)
				return
			}
			if op == ast.OpAnd && len(e.Args) == 1 {
				propagateLayHostExprGuardsRec(*e.Receiver, g, inSet, hostShapes, shadowed, localBool, localSet, addLocal, add)
				cg := evalLayHostBoolCondGuard(*e.Receiver, inSet, hostShapes, shadowed, localBool)
				propagateLayHostExprGuardsRec(e.Args[0], fgMakeAnd(g, cg.gTrue), inSet, hostShapes, shadowed, localBool, localSet, addLocal, add)
				return
			}
			if op == ast.OpOr && len(e.Args) == 1 {
				propagateLayHostExprGuardsRec(*e.Receiver, g, inSet, hostShapes, shadowed, localBool, localSet, addLocal, add)
				cg := evalLayHostBoolCondGuard(*e.Receiver, inSet, hostShapes, shadowed, localBool)
				propagateLayHostExprGuardsRec(e.Args[0], fgMakeAnd(g, cg.gFalse), inSet, hostShapes, shadowed, localBool, localSet, addLocal, add)
				return
			}
		}
		if e.Receiver != nil {
			propagateLayHostExprGuardsRec(*e.Receiver, g, inSet, hostShapes, shadowed, localBool, localSet, addLocal, add)
		}
		for _, a := range e.Args {
			propagateLayHostExprGuardsRec(a, g, inSet, hostShapes, shadowed, localBool, localSet, addLocal, add)
		}
	}
}

func propagateLayHostExprGuards(
	e ast.Expr,
	g *fwdGuard,
	inSet map[string]bool,
	hostShapes map[string]Shape,
	shadowed map[string]bool,
	add func(string, *fwdGuard),
) {
	propagateLayHostExprGuardsRec(e, g, inSet, hostShapes, shadowed, nil, nil, nil, add)
}

func remapFwdGuardVars(fg *fwdGuard, m map[string]string) *fwdGuard {
	if fg == nil || fg.kind == fgFalse || fg.kind == fgTrue {
		return fg
	}
	switch fg.kind {
	case fgAtom:
		if mapped, ok := m[fg.varName]; ok {
			return fgMakeAtom(mapped, fg.neg)
		}
		return fg
	case fgAnd:
		return fgMakeAnd(remapFwdGuardVars(fg.left, m), remapFwdGuardVars(fg.right, m))
	case fgOr:
		return fgMakeOr(remapFwdGuardVars(fg.left, m), remapFwdGuardVars(fg.right, m))
	}
	return fg
}

// widenFwdGuardAtoms replaces every atom over a variable in `drop` with `true`. Negation only occurs on atoms, so the
// result is always implied by `fg`: it may keep a cotangent contribution live, but never masks one that is needed.
func widenFwdGuardAtoms(fg *fwdGuard, drop map[string]bool, memo map[*fwdGuard]*fwdGuard) *fwdGuard {
	if fg == nil || fg.kind == fgFalse || fg.kind == fgTrue {
		return fg
	}
	if out, ok := memo[fg]; ok {
		return out
	}
	out := fg
	switch fg.kind {
	case fgAtom:
		if drop[fg.varName] {
			out = fwdGuardTrue
		}
	case fgAnd:
		out = fgMakeAnd(widenFwdGuardAtoms(fg.left, drop, memo), widenFwdGuardAtoms(fg.right, drop, memo))
	case fgOr:
		out = fgMakeOr(widenFwdGuardAtoms(fg.left, drop, memo), widenFwdGuardAtoms(fg.right, drop, memo))
	}
	memo[fg] = out
	return out
}

func propagateLayClosureBodyGuards(
	body ast.Body,
	blockPars []string,
	hostCaps []string,
	outerGuard *fwdGuard,
	hostShapes map[string]Shape,
	hostConds map[string]string,
	add func(string, *fwdGuard),
) map[string]*fwdGuard {
	if outerGuard == nil || outerGuard.kind == fgFalse {
		return nil
	}
	inSet := make(map[string]bool, len(hostCaps)+len(blockPars))
	paramShapes := make(map[string]Shape, len(hostCaps)+len(blockPars))
	capToHost := make(map[string]string, len(hostCaps))
	for _, hc := range hostCaps {
		cp := layHostCapParam(hc)
		inSet[cp] = true
		paramShapes[cp] = hostShapes[hc]
		capToHost[cp] = hc
	}
	blockParSet := make(map[string]bool, len(blockPars))
	for _, bp := range blockPars {
		inSet[bp] = true
		paramShapes[bp] = ScalarShape(KindZeroCot)
		blockParSet[bp] = true
	}
	parGuards := make(map[string]*fwdGuard, len(blockPars))
	blk := ast.Expr{Kind: ast.ExprBlock, BlockBody: &body}
	lifted := make(map[string]hostBoolCondGuard, len(hostConds))
	liftedVars := make(map[string]bool, len(hostConds))
	for k, hv := range hostConds {
		lifted[k] = hostBoolCondGuard{gTrue: fgMakeAtom(hv, false), gFalse: fgMakeAtom(hv, true), exact: true, total: true}
		liftedVars[hv] = true
	}
	propagateLayHostExprGuardsRec(blk, outerGuard, inSet, paramShapes, nil, lifted, nil, nil, func(sym string, fg *fwdGuard) {
		remapped := remapFwdGuardVars(fg, capToHost)
		if liftedVars[sym] {
			add(sym, remapped)
			return
		}
		if hc, isCap := capToHost[sym]; isCap {
			add(hc, remapped)
		} else if blockParSet[sym] {
			parGuards[sym] = fgMakeOr(parGuards[sym], remapped)
		}
	})
	return parGuards
}

func computeLayHostStmtGuards(plan *LayKernelPlan, stmts []LayStmt, liveSeeds map[string]bool) map[string]*fwdGuard {
	if plan == nil || len(stmts) == 0 {
		return nil
	}
	guards := map[string]*fwdGuard{}
	addGuard := func(hv string, fg *fwdGuard) {
		if hv == "" || fg == nil || fg.kind == fgFalse {
			return
		}
		guards[hv] = fgMakeOr(guards[hv], fg)
	}
	for hv := range liveSeeds {
		addGuard(hv, fwdGuardTrue)
	}

	var markView func(v *LayBufView, stageGuard, elemGuard *fwdGuard)
	markView = func(v *LayBufView, stageGuard, elemGuard *fwdGuard) {
		if v == nil || stageGuard == nil || stageGuard.kind == fgFalse {
			return
		}
		addGuard(v.Dim.HostVar, stageGuard)
		addGuard(v.RowsDim.HostVar, stageGuard)
		addGuard(v.ColsDim.HostVar, stageGuard)
		addGuard(v.IotaLenHost, stageGuard)
		addGuard(v.DimsHostVar, stageGuard)
		addGuard(v.DeltaHostVar, stageGuard)
		for _, bc := range v.MapBufCaps {
			addGuard(bc.Dim.HostVar, stageGuard)
		}
		if v.Kind == LayViewMap {
			parGuards := propagateLayClosureBodyGuards(v.MapBody, []string{v.MapPar}, v.MapHostCaps, elemGuard, plan.HostShapes, nil, addGuard)
			baseElemGuard := fgMakeAnd(elemGuard, parGuards[v.MapPar])
			markView(v.Base, stageGuard, baseElemGuard)
			return
		}
		markView(v.Base, stageGuard, elemGuard)
		markView(v.Left, stageGuard, elemGuard)
		markView(v.Right, stageGuard, elemGuard)
	}

	var walkStmtsBackward func(list []LayStmt, outerGuard *fwdGuard)
	walkStmtsBackward = func(list []LayStmt, outerGuard *fwdGuard) {
		if outerGuard == nil || outerGuard.kind == fgFalse {
			return
		}
		for i := len(list) - 1; i >= 0; i-- {
			st := list[i]
			switch st.Kind {
			case LayStmtHost:
				gOut := fgMakeAnd(outerGuard, guards[st.OutHostVar])
				if guards[st.OutHostVar] == nil {
					guards[st.OutHostVar] = fwdGuardFalse
				}
				if gOut.kind == fgFalse {
					continue
				}
				for _, bc := range st.HostBufCaps {
					addGuard(bc.Dim.HostVar, gOut)
				}
				inSet := make(map[string]bool, len(st.HostInVars))
				for _, hv := range st.HostInVars {
					inSet[hv] = true
				}
				propagateLayHostExprGuards(st.HostExpr, gOut, inSet, plan.HostShapes, nil, addGuard)

			case LayStmtIf:
				addGuard(st.CondHostVar, outerGuard)
				gThen := fgMakeAnd(outerGuard, fgMakeAtom(st.CondHostVar, false))
				gElse := fgMakeAnd(outerGuard, fgMakeAtom(st.CondHostVar, true))
				for _, bs := range st.BranchSlots {
					if !bs.IsBuf {
						slotG := guards[bs.OutID]
						if slotG == nil {
							slotG = outerGuard
						}
						addGuard(bs.ThenID, fgMakeAnd(gThen, slotG))
						addGuard(bs.ElseID, fgMakeAnd(gElse, slotG))
					}
				}
				walkStmtsBackward(st.ThenStmts, gThen)
				walkStmtsBackward(st.ElseStmts, gElse)
				// Conditions computed inside a branch are out of scope outside it, so guards on values defined
				// outside this `if` must not mention them.
				branchLocal, _ := collectScalaDefinedIDsInStmts(st.ThenStmts)
				elseLocal, _ := collectScalaDefinedIDsInStmts(st.ElseStmts)
				for hv := range elseLocal {
					branchLocal[hv] = true
				}
				memo := map[*fwdGuard]*fwdGuard{}
				for hv, fg := range guards {
					if !branchLocal[hv] {
						guards[hv] = widenFwdGuardAtoms(fg, branchLocal, memo)
					}
				}

			case LayStmtKrylov:
				addGuard(st.KrylovTolHostVar, outerGuard)
				addGuard(st.KrylovMaxItersHostVar, outerGuard)
				addGuard(st.KrylovDim.HostVar, outerGuard)
				addGuard(st.OutDim.HostVar, outerGuard)
				walkStmtsBackward(st.KrylovOpStmts, outerGuard)
				walkStmtsBackward(st.KrylovPreStmts, outerGuard)
				opLocal, _ := collectScalaDefinedIDsInStmts(st.KrylovOpStmts)
				preLocal, _ := collectScalaDefinedIDsInStmts(st.KrylovPreStmts)
				for hv := range preLocal {
					opLocal[hv] = true
				}
				memo := map[*fwdGuard]*fwdGuard{}
				for hv, fg := range guards {
					if !opLocal[hv] {
						guards[hv] = widenFwdGuardAtoms(fg, opLocal, memo)
					}
				}

			case LayStmtConverge:
				addGuard(st.ConvTolHostVar, outerGuard)
				addGuard(st.ConvMaxItersHostVar, outerGuard)
				addGuard(st.ConvResHostVar, outerGuard)
				for _, sl := range st.ConvSlots {
					if sl.IsBuf {
						addGuard(sl.Dim.HostVar, outerGuard)
						addGuard(sl.RowsDim.HostVar, outerGuard)
						addGuard(sl.ColsDim.HostVar, outerGuard)
					} else {
						addGuard(sl.InitID, outerGuard)
						addGuard(sl.NextID, outerGuard)
					}
				}
				walkStmtsBackward(st.ConvStepStmts, outerGuard)
				stepLocal, _ := collectScalaDefinedIDsInStmts(st.ConvStepStmts)
				for _, sl := range st.ConvSlots {
					if !sl.IsBuf {
						stepLocal[sl.InID] = true
					}
				}
				memo := map[*fwdGuard]*fwdGuard{}
				for hv, fg := range guards {
					if !stepLocal[hv] {
						guards[hv] = widenFwdGuardAtoms(fg, stepLocal, memo)
					}
				}

			case LayStmtEvolve:
				addGuard(st.EvolveStepsHostVar, outerGuard)
				for _, sl := range st.EvolveSlots {
					if sl.IsBuf {
						addGuard(sl.Dim.HostVar, outerGuard)
						addGuard(sl.RowsDim.HostVar, outerGuard)
						addGuard(sl.ColsDim.HostVar, outerGuard)
					} else {
						addGuard(sl.InitID, outerGuard)
						addGuard(sl.NextID, outerGuard)
					}
				}
				walkStmtsBackward(st.EvolveStepStmts, outerGuard)
				stepLocal, _ := collectScalaDefinedIDsInStmts(st.EvolveStepStmts)
				for _, sl := range st.EvolveSlots {
					if !sl.IsBuf {
						stepLocal[sl.InID] = true
					}
				}
				memo := map[*fwdGuard]*fwdGuard{}
				for hv, fg := range guards {
					if !stepLocal[hv] {
						guards[hv] = widenFwdGuardAtoms(fg, stepLocal, memo)
					}
				}

			default:
				addGuard(st.OutDim.HostVar, outerGuard)
				addGuard(st.LuDim.HostVar, outerGuard)
				addGuard(st.InitHostVar, outerGuard)
				addGuard(st.CondHostVar, outerGuard)
				for _, bc := range st.BufCaps {
					addGuard(bc.Dim.HostVar, outerGuard)
				}
				if len(st.HostCaps) > 0 {
					propagateLayClosureBodyGuards(st.PlyBody, st.BlockPars, st.HostCaps, outerGuard, plan.HostShapes, st.HostConds, addGuard)
				}
				markView(st.SrcView, outerGuard, outerGuard)
				markView(st.OuterView, outerGuard, outerGuard)
				markView(st.InnerView, outerGuard, outerGuard)
				for _, vw := range st.Views {
					markView(vw, outerGuard, outerGuard)
				}
				for _, av := range st.CustomArgVals {
					for hv := range collectLayValHostVarsSet(av) {
						addGuard(hv, outerGuard)
					}
				}
			}
		}
	}

	walkStmtsBackward(stmts, fwdGuardTrue)

	hasNonTrue := false
	for _, st := range stmts {
		if st.Kind == LayStmtHost {
			fg := guards[st.OutHostVar]
			if fg == nil || fg.kind != fgTrue {
				hasNonTrue = true
				break
			}
		}
	}
	if !hasNonTrue {
		return nil
	}
	return guards
}
