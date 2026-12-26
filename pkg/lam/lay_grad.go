package lam

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// =============================================================================
// Coupled `.lay` + `.lam` Reverse-Mode Automatic Differentiation (`docs/language.md` §7)
// =============================================================================

type layOuterProdCot struct {
	rowBufExpr ast.Expr // lambda: Buf[F64, N]
	colBufExpr ast.Expr // x:      Buf[F64, N]
	negate     bool     // true for -lambda(i) * x(j)
}

type layBufCotContrib struct {
	srcBufExpr ast.Expr
	shift      *layShiftCotSpec
	projFn     func(g *astGen, elem ast.Expr) ast.Expr // nil => identity projection `elem -> elem`
	outerProd  *layOuterProdCot                        // non-nil => rank-1 outer product `(+/-) row(i) * col(j)`
}

type layShiftCotSpec struct {
	dimsExpr     ast.Expr
	negDeltaExpr ast.Expr
	haloMode     string // "periodic" or "zero"
}

// layCotTypeExpr computes `Cot(T)` as an `ast.TypeExpr` for `.lay` parameters & container shapes (§5):
//   - types with no float leaves (`i32`, `bool`, `ZeroCot`, `i32[N]`, `bool[N]`, `AMRMesh[C, F]`) -> `ZeroCot`
//   - `.lam` value shapes with >= 1 float leaf (including mixed `PegasusBracket`) -> `S` itself (concrete precision)
//   - `.lay` container shapes with ONLY float-bearing slots (`VOFState[C]`) -> `S[...]` itself
//   - `.lay` container shapes mixing float and non-float slots -> synthesized `shape <ShapeName>Cot[...]`
//     replacing non-float slots with `ZeroCot` so zero-gradient buffers are never allocated!
func layCotTypeExpr(
	c *ast.Corpus,
	shapeMap map[string]ast.ShapeDecl,
	ty ast.TypeExpr,
	subst map[string]ast.DimSpec,
	auxMap map[string]ast.ShapeDecl,
	auxOrder *[]string,
) (ast.TypeExpr, bool, error) {
	// Normalize 1-arg container shape `VOFState[C]` if parsed as `TypeArray`:
	if ty.Kind == ast.TypeArray && ty.Elem != nil && ty.Elem.Kind == ast.TypeNamed && len(ty.Elem.TypeArgs) == 0 {
		if sd, ok := shapeMap[ty.Elem.Name]; ok && len(sd.DimParams) == 1 {
			ty = ast.TypeExpr{
				Kind:     ast.TypeNamed,
				Name:     ty.Elem.Name,
				TypeArgs: []ast.DimSpec{ty.Dim},
				Prec:     ty.Elem.Prec,
			}
		}
	}

	switch ty.Kind {
	case ast.TypeBuiltin:
		switch ty.Name {
		case "f32", "Float":
			return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f32"}, true, nil
		case "f64":
			return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f64"}, true, nil
		default:
			return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}, false, nil
		}

	case ast.TypeTuple:
		elems := make([]ast.TypeExpr, len(ty.Tuple))
		anyFloat := false
		for i, el := range ty.Tuple {
			ct, hf, err := layCotTypeExpr(c, shapeMap, el, subst, auxMap, auxOrder)
			if err != nil {
				return ast.TypeExpr{}, false, err
			}
			elems[i] = ct
			if hf {
				anyFloat = true
			}
		}
		if !anyFloat {
			return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}, false, nil
		}
		return ast.TypeExpr{Kind: ast.TypeTuple, Tuple: elems}, true, nil

	case ast.TypeArray:
		elCot, hf, err := layCotTypeExpr(c, shapeMap, *ty.Elem, subst, auxMap, auxOrder)
		if err != nil {
			return ast.TypeExpr{}, false, err
		}
		if !hf {
			return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}, false, nil
		}
		dim := substDimSpec(ty.Dim, subst)
		return ast.TypeExpr{Kind: ast.TypeArray, Elem: &elCot, Dim: dim}, true, nil

	case ast.TypeNamed:
		sd, ok := shapeMap[ty.Name]
		if !ok {
			return ast.TypeExpr{}, false, fmt.Errorf("unknown shape %q", ty.Name)
		}
		if len(sd.DimParams) == 0 {
			// `.lam` value shape:
			anon := 0
			sh, err := resolveTypeExprRec(shapeMap, ty, nil, nil, KindFloat, &anon, true)
			if err != nil {
				return ast.TypeExpr{}, false, err
			}
			sh = DefaultConcreteShape(sh)
			if !shapeHasFloat(sh) {
				return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}, false, nil
			}
			return ShapeToTypeExprWithMap(shapeMap, sh), true, nil
		}

		// Parameterized `.lay` container shape (`len(sd.DimParams) > 0`):
		if len(ty.TypeArgs) != len(sd.DimParams) {
			return ast.TypeExpr{}, false, fmt.Errorf("container shape %s expects %d dimension arguments, got %d",
				sd.Name, len(sd.DimParams), len(ty.TypeArgs))
		}
		// Compute canonical slot cotangent types in terms of `sd.DimParams`:
		formalSubst := make(map[string]ast.DimSpec, len(sd.DimParams))
		for _, dp := range sd.DimParams {
			formalSubst[dp] = ast.DimSpec{Atoms: []string{dp}}
		}
		slotCots := make([]ast.SlotDecl, len(sd.Slots))
		anyFloat := false
		allIdentical := true
		for i, sl := range sd.Slots {
			slTy := sl.Type
			if ty.Prec == "f64" {
				slTy = applyPrecOverrideToTypeExpr(shapeMap, slTy, "f64")
			} else if ty.Prec == "f32" {
				slTy = applyPrecOverrideToTypeExpr(shapeMap, slTy, "f32")
			}
			ct, hf, err := layCotTypeExpr(c, shapeMap, slTy, formalSubst, auxMap, auxOrder)
			if err != nil {
				return ast.TypeExpr{}, false, err
			}
			if hf {
				anyFloat = true
			}
			origConcrete := concretizePolyFloatInTypeExpr(shapeMap, slTy)
			if ast.FormatTypeExpr(ct) != ast.FormatTypeExpr(origConcrete) {
				allIdentical = false
			}
			slotCots[i] = ast.SlotDecl{Name: sl.Name, Type: ct}
		}
		if !anyFloat {
			return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}, false, nil
		}
		mappedArgs := make([]ast.DimSpec, len(ty.TypeArgs))
		for i, ta := range ty.TypeArgs {
			mappedArgs[i] = substDimSpec(ta, subst)
		}
		if allIdentical {
			return ast.TypeExpr{
				Kind:     ast.TypeNamed,
				Name:     sd.Name,
				TypeArgs: mappedArgs,
				Prec:     ty.Prec,
			}, true, nil
		}

		// Mixed float + non-float `.lay` container shape -> synthesize `shape <ShapeName>Cot[...]`:
		cotShapeName := sd.Name + "Cot"
		if ty.Prec == "f64" && ShapeDeclHasPolyFloat(shapeMap, sd) {
			cotShapeName = sd.Name + "F64Cot"
		}
		usedDimSet := map[string]bool{}
		for _, sc := range slotCots {
			collectTypeExprDimAtoms(sc.Type, usedDimSet)
		}
		var keptDimParams []string
		var keptMappedArgs []ast.DimSpec
		for i, dp := range sd.DimParams {
			if usedDimSet[dp] {
				keptDimParams = append(keptDimParams, dp)
				keptMappedArgs = append(keptMappedArgs, mappedArgs[i])
			}
		}
		if _, exists := auxMap[cotShapeName]; !exists {
			cotSD := ast.ShapeDecl{
				Name:      cotShapeName,
				Module:    c.Module,
				DimParams: keptDimParams,
				Slots:     slotCots,
				IsLay:     c.IsLay,
			}
			auxMap[cotShapeName] = cotSD
			*auxOrder = append(*auxOrder, cotShapeName)
		}
		return ast.TypeExpr{
			Kind:     ast.TypeNamed,
			Name:     cotShapeName,
			TypeArgs: keptMappedArgs,
		}, true, nil
	}
	return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}, false, nil
}

func substDimSpec(d ast.DimSpec, subst map[string]ast.DimSpec) ast.DimSpec {
	if d.IsEmpty || len(subst) == 0 {
		return d.Clone()
	}
	var atoms []string
	for _, a := range d.Atoms {
		if rep, ok := subst[a]; ok && !rep.IsEmpty {
			atoms = append(atoms, rep.Atoms...)
		} else {
			atoms = append(atoms, a)
		}
	}
	return ast.DimSpec{Atoms: atoms}
}

func applyPrecOverrideToTypeExpr(shapeMap map[string]ast.ShapeDecl, t ast.TypeExpr, prec string) ast.TypeExpr {
	switch t.Kind {
	case ast.TypeBuiltin:
		if t.Name == "Float" {
			return ast.TypeExpr{Kind: ast.TypeBuiltin, Name: prec}
		}
	case ast.TypeTuple:
		els := make([]ast.TypeExpr, len(t.Tuple))
		for i, el := range t.Tuple {
			els[i] = applyPrecOverrideToTypeExpr(shapeMap, el, prec)
		}
		return ast.TypeExpr{Kind: ast.TypeTuple, Tuple: els}
	case ast.TypeArray:
		el := applyPrecOverrideToTypeExpr(shapeMap, *t.Elem, prec)
		return ast.TypeExpr{Kind: ast.TypeArray, Elem: &el, Dim: t.Dim.Clone()}
	case ast.TypeNamed:
		if t.Prec == "" {
			if sd, ok := shapeMap[t.Name]; ok && ShapeDeclHasPolyFloat(shapeMap, sd) {
				cp := t.Clone()
				cp.Prec = prec
				return cp
			}
		}
	}
	return t.Clone()
}

func concretizePolyFloatInTypeExpr(shapeMap map[string]ast.ShapeDecl, t ast.TypeExpr) ast.TypeExpr {
	return applyPrecOverrideToTypeExpr(shapeMap, t, "f32")
}

func collectTypeExprDimAtoms(t ast.TypeExpr, out map[string]bool) {
	switch t.Kind {
	case ast.TypeArray:
		for _, a := range t.Dim.Atoms {
			if _, err := strconv.Atoi(a); err != nil && a != "" {
				out[a] = true
			}
		}
		if t.Elem != nil {
			collectTypeExprDimAtoms(*t.Elem, out)
		}
	case ast.TypeNamed:
		for _, ta := range t.TypeArgs {
			for _, a := range ta.Atoms {
				if _, err := strconv.Atoi(a); err != nil && a != "" {
					out[a] = true
				}
			}
		}
	case ast.TypeTuple:
		for _, el := range t.Tuple {
			collectTypeExprDimAtoms(el, out)
		}
	}
}

func collectOrderedTypeExprDims(types []ast.TypeExpr) []string {
	seen := map[string]bool{}
	var dims []string
	var walk func(t ast.TypeExpr)
	walk = func(t ast.TypeExpr) {
		switch t.Kind {
		case ast.TypeArray:
			for _, a := range t.Dim.Atoms {
				if _, err := strconv.Atoi(a); err != nil && a != "" && !seen[a] {
					seen[a] = true
					dims = append(dims, a)
				}
			}
			if t.Elem != nil {
				walk(*t.Elem)
			}
		case ast.TypeNamed:
			for _, ta := range t.TypeArgs {
				for _, a := range ta.Atoms {
					if _, err := strconv.Atoi(a); err != nil && a != "" && !seen[a] {
						seen[a] = true
						dims = append(dims, a)
					}
				}
			}
		case ast.TypeTuple:
			for _, el := range t.Tuple {
				walk(el)
			}
		}
	}
	for _, t := range types {
		walk(t)
	}
	return dims
}

// =============================================================================
// Top-Level `.lay` Entrypoints (`differentiateLayKernelDecl` & `differentiateLayMethodDecl`)
// =============================================================================

func differentiateLayKernelDecl(c *ast.Corpus, kd ast.KernelDecl, opts GradOptions) (*GradDeclResult, error) {
	// Normalize any unindexed `T[]` parameter to a fresh symbolic dimension `T[N_i]` (§5):
	anonIdx := 0
	normParams := make([]ast.KernelParam, len(kd.Params))
	paramNames := make([]string, len(kd.Params))
	var bindAnon func(t ast.TypeExpr) ast.TypeExpr
	bindAnon = func(t ast.TypeExpr) ast.TypeExpr {
		switch t.Kind {
		case ast.TypeArray:
			dim := t.Dim.Clone()
			if dim.IsEmpty {
				dim = ast.DimSpec{Atoms: []string{fmt.Sprintf("N_%d", anonIdx)}}
				anonIdx++
			}
			el := bindAnon(*t.Elem)
			return ast.TypeExpr{Kind: ast.TypeArray, Elem: &el, Dim: dim}
		case ast.TypeTuple:
			elems := make([]ast.TypeExpr, len(t.Tuple))
			for i := range t.Tuple {
				elems[i] = bindAnon(t.Tuple[i])
			}
			return ast.TypeExpr{Kind: ast.TypeTuple, Tuple: elems}
		}
		return t.Clone()
	}
	for i, p := range kd.Params {
		normParams[i] = ast.KernelParam{Name: p.Name, Type: bindAnon(p.Type)}
		paramNames[i] = p.Name
	}
	normKD := kd
	normKD.Params = normParams

	plan, err := LowerLayKernel(c, normKD)
	if err != nil {
		return nil, err
	}

	shapeMap := c.ShapeMap()
	auxMap := map[string]ast.ShapeDecl{}
	var auxOrder []string

	paramCotTypes := make([]ast.TypeExpr, len(normParams))
	paramHasFloat := make([]bool, len(normParams))
	for i, p := range normParams {
		ct, hf, err := layCotTypeExpr(c, shapeMap, p.Type, nil, auxMap, &auxOrder)
		if err != nil {
			return nil, err
		}
		paramCotTypes[i] = ct
		paramHasFloat[i] = hf
	}

	if len(opts.ActiveMask) > 0 && len(opts.ActiveMask) != len(normParams) {
		return nil, fmt.Errorf("-active count %d != kernel parameter count %d", len(opts.ActiveMask), len(normParams))
	}
	paramAct := make([]bool, len(normParams))
	for i := range normParams {
		if len(opts.ActiveMask) > 0 {
			paramAct[i] = opts.ActiveMask[i]
		} else {
			paramAct[i] = paramHasFloat[i]
		}
		if !paramAct[i] {
			paramCotTypes[i] = ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
		}
	}

	// Only keep synthesized `<Shape>Cot` declarations actually referenced by active parameter cotangent types:
	usedAuxShapes := map[string]bool{}
	for _, ct := range paramCotTypes {
		collectNamedShapesInTypeExpr(ct, usedAuxShapes)
	}
	var auxDecls []ast.ShapeDecl
	fullShapeMap := make(map[string]ast.ShapeDecl, len(shapeMap)+len(auxOrder))
	for k, v := range shapeMap {
		fullShapeMap[k] = v
	}
	for _, name := range auxOrder {
		if usedAuxShapes[name] {
			auxDecls = append(auxDecls, auxMap[name])
			fullShapeMap[name] = auxMap[name]
		}
	}

	names, err := ast.GradNamesForKernel(kd.Module, kd.Selector, kd.Keywords, opts.CustomName)
	if err != nil {
		return nil, err
	}
	stem := names.Stem
	if err := checkGradStemCollision(c, stem, kd.Selector, true); err != nil {
		return nil, err
	}
	if err := checkGradSelectorCollision(c, kd.Module, "", names, opts.Split); err != nil {
		return nil, err
	}

	gradShapeDecl, gradShape := buildLayGradShapeDecl(fullShapeMap, kd.Module, stem+"Grad", false, ast.TypeExpr{}, paramNames, paramCotTypes, c.IsLay)
	fullShapeMap[gradShapeDecl.Name] = gradShapeDecl

	dOutName := uniqueParamName("dOut", paramNames)
	dOutType := normKD.ReturnType.Clone()

	// Run the SSA `.lay` AD compiler once to synthesize combined VJP AND split Fwd + Bwd!
	compiledAD, err := compileLayPlanAD(c, fullShapeMap, plan, normParams, paramAct, paramCotTypes, dOutName, dOutType, stem, opts.KeepPrimal, false, "")
	if err != nil {
		return nil, err
	}

	vjpKws := names.VJPKws
	var vjpParams []ast.KernelParam
	if len(normParams) == 0 {
		vjpParams = []ast.KernelParam{{Name: dOutName, Type: dOutType}}
	} else {
		vjpParams = append(append([]ast.KernelParam(nil), normParams...), ast.KernelParam{Name: dOutName, Type: dOutType})
	}
	vjpRetType := ShapeToTypeExprForLay(gradShapeDecl)
	if opts.KeepPrimal {
		vjpRetType = ast.TypeExpr{Kind: ast.TypeTuple, Tuple: []ast.TypeExpr{dOutType, vjpRetType}}
	}
	vjpKernel := &ast.KernelDecl{
		Module:     kd.Module,
		Selector:   strings.Join(vjpKws, ""),
		Keywords:   vjpKws,
		Params:     vjpParams,
		ReturnType: vjpRetType,
		Body:       compiledAD.vjpBody,
		IsLay:      true,
	}

	fwdRetType := ast.TypeExpr{Kind: ast.TypeTuple, Tuple: []ast.TypeExpr{dOutType, ShapeToTypeExprForLay(compiledAD.tapeShapeDecl)}}
	fwdKernel := &ast.KernelDecl{
		Module:     kd.Module,
		Selector:   names.FwdSel,
		Keywords:   names.FwdKws,
		Params:     normParams,
		ReturnType: fwdRetType,
		Body:       compiledAD.fwdBody,
		IsLay:      true,
	}

	bwdKws := names.BwdKws
	bwdKernel := &ast.KernelDecl{
		Module:   kd.Module,
		Selector: strings.Join(bwdKws, ""),
		Keywords: bwdKws,
		Params: []ast.KernelParam{
			{Name: "tape", Type: ShapeToTypeExprForLay(compiledAD.tapeShapeDecl)},
			{Name: "dOut", Type: dOutType},
		},
		ReturnType: ShapeToTypeExprForLay(gradShapeDecl),
		Body:       compiledAD.bwdBody,
		IsLay:      true,
	}

	retAnon := 0
	outSh, _ := ResolveTypeExpr(c, dOutType, nil, &retAnon, true)

	return &GradDeclResult{
		AuxShapeDecls: auxDecls,
		Stem:          stem,
		OutShape:      outSh,
		GradShape:     gradShape,
		TapeShape:     compiledAD.tapeShape,
		HasTape:       compiledAD.hasTape,
		GradShapeDecl: gradShapeDecl,
		TapeShapeDecl: &compiledAD.tapeShapeDecl,
		VJPKernel:     vjpKernel,
		FwdKernel:     fwdKernel,
		BwdKernel:     bwdKernel,
	}, nil
}

func layValToTypeExpr(v LayVal) (ast.TypeExpr, error) {
	switch v.Kind {
	case LayValHost:
		return ShapeToTypeExpr(DefaultConcreteShape(v.HostShape)), nil
	case LayValBuf:
		el := ShapeToTypeExpr(DefaultConcreteShape(v.View.ElemShape))
		dim := parseDimStringToSpec(v.View.Dim.Display())
		return ast.TypeExpr{Kind: ast.TypeArray, Elem: &el, Dim: dim}, nil
	case LayValPair:
		l, err := layValToTypeExpr(*v.Left)
		if err != nil {
			return ast.TypeExpr{}, err
		}
		r, err := layValToTypeExpr(*v.Right)
		if err != nil {
			return ast.TypeExpr{}, err
		}
		var elems []ast.TypeExpr
		elems = append(elems, l)
		if r.Kind == ast.TypeTuple {
			elems = append(elems, r.Tuple...)
		} else {
			elems = append(elems, r)
		}
		return ast.TypeExpr{Kind: ast.TypeTuple, Tuple: elems}, nil
	case LayValContainer:
		args := make([]ast.DimSpec, len(v.TypeArgs))
		for i, ta := range v.TypeArgs {
			args[i] = parseDimStringToSpec(ta.Display())
		}
		return ast.TypeExpr{Kind: ast.TypeNamed, Name: v.ShapeName, TypeArgs: args}, nil
	}
	return ast.TypeExpr{}, fmt.Errorf("cannot represent %s as a .lay TypeExpr", v.TypeString())
}

func collectNamedShapesInTypeExpr(t ast.TypeExpr, out map[string]bool) {
	switch t.Kind {
	case ast.TypeNamed:
		out[t.Name] = true
		for _, va := range t.ValTypeArgs {
			collectNamedShapesInTypeExpr(va, out)
		}
	case ast.TypeTuple:
		for _, el := range t.Tuple {
			collectNamedShapesInTypeExpr(el, out)
		}
	case ast.TypeArray:
		if t.Elem != nil {
			collectNamedShapesInTypeExpr(*t.Elem, out)
		}
	}
}

func ShapeToTypeExprForLay(sd ast.ShapeDecl) ast.TypeExpr {
	args := make([]ast.DimSpec, len(sd.DimParams))
	for i, dp := range sd.DimParams {
		args[i] = ast.DimSpec{Atoms: []string{dp}}
	}
	return ast.TypeExpr{Kind: ast.TypeNamed, Name: sd.Name, TypeArgs: args}
}

func buildLayGradShapeDecl(
	shapeMap map[string]ast.ShapeDecl,
	module string,
	name string,
	hasSelf bool,
	selfCotType ast.TypeExpr,
	paramNames []string,
	paramCotTypes []ast.TypeExpr,
	isLay bool,
) (ast.ShapeDecl, Shape) {
	var slots []ast.SlotDecl
	var slotNames []string
	var allTypes []ast.TypeExpr
	if hasSelf {
		slots = append(slots, ast.SlotDecl{Name: "dSelf", Type: selfCotType})
		slotNames = append(slotNames, "dSelf")
		allTypes = append(allTypes, selfCotType)
	}
	for i, pn := range paramNames {
		dName := "d" + strings.ToUpper(pn[:1]) + pn[1:]
		slots = append(slots, ast.SlotDecl{Name: dName, Type: paramCotTypes[i]})
		slotNames = append(slotNames, dName)
		allTypes = append(allTypes, paramCotTypes[i])
	}
	if len(slots) == 0 {
		zc := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
		slots = []ast.SlotDecl{{Name: "empty", Type: zc}}
		slotNames = []string{"empty"}
		allTypes = []ast.TypeExpr{zc}
	}
	dimParams := collectOrderedTypeExprDims(allTypes)
	sd := ast.ShapeDecl{
		Name:      name,
		Module:    module,
		DimParams: dimParams,
		Slots:     slots,
		IsLay:     isLay,
	}
	slotShapes := make([]Shape, len(slots))
	for i, sl := range slots {
		anon := 0
		sh, err := resolveTypeExprRec(shapeMap, sl.Type, nil, nil, KindFloat, &anon, true)
		if err != nil {
			sh = ScalarShape(KindZeroCot)
		}
		slotShapes[i] = sh
	}
	return sd, NominalShape(name, dimParams, slotNames, slotShapes)
}

func buildLayTapeShapeDecl(
	shapeMap map[string]ast.ShapeDecl,
	module string,
	name string,
	slotTypes []ast.TypeExpr,
	isLay bool,
) (ast.ShapeDecl, Shape, bool) {
	hasTape := len(slotTypes) > 0
	var slots []ast.SlotDecl
	var slotNames []string
	if !hasTape {
		zc := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
		slots = []ast.SlotDecl{{Name: "empty", Type: zc}}
		slotNames = []string{"empty"}
	} else {
		for i, st := range slotTypes {
			sn := fmt.Sprintf("s%d", i+1)
			slots = append(slots, ast.SlotDecl{Name: sn, Type: st})
			slotNames = append(slotNames, sn)
		}
	}
	dimParams := collectOrderedTypeExprDims(slotTypes)
	sd := ast.ShapeDecl{
		Name:      name,
		Module:    module,
		DimParams: dimParams,
		Slots:     slots,
		IsLay:     isLay,
	}
	slotShapes := make([]Shape, len(slots))
	for i, sl := range slots {
		anon := 0
		sh, err := resolveTypeExprRec(shapeMap, sl.Type, nil, nil, KindFloat, &anon, true)
		if err != nil {
			sh = ScalarShape(KindZeroCot)
		}
		slotShapes[i] = sh
	}
	return sd, NominalShape(name, dimParams, slotNames, slotShapes), hasTape
}

// =============================================================================
// `.lay` SSA AD Compiler (`compileLayPlanAD`)
// =============================================================================

type layCompiledAD struct {
	vjpBody       ast.Body
	fwdBody       ast.Body
	bwdBody       ast.Body // for `kernel ..._bwd: tape dOut: dOut`
	bwdBodyMethod ast.Body // for `<Stem>Tape >> bwd: dOut` (reads `self` instead of `tape`)
	tapeShapeDecl ast.ShapeDecl
	tapeShape     Shape
	hasTape       bool
}

type layADScope struct {
	c              *ast.Corpus
	shapeMap       map[string]ast.ShapeDecl
	plan           *LayKernelPlan
	actHost        map[string]bool
	actBuf         map[string]bool
	fwdHost        map[string]ast.Expr
	fwdBuf         map[string]ast.Expr
	dimWit         map[string]ast.Expr // symbolic atom `N` (or `N*M`) -> `.lay` buffer or `i32` length expression
	dimLenExp      map[string]ast.Expr // symbolic atom `N` -> `i32` length expression (`buf length`)
	cotHost        map[string][]ast.Expr
	cotBuf         map[string][]layBufCotContrib
	hostStmtGuards map[string]*fwdGuard
	guardCaches    map[*astGen]map[*fwdGuard]ast.Expr
}

func (s *layADScope) guardCacheFor(g *astGen) map[*fwdGuard]ast.Expr {
	if s.guardCaches == nil {
		s.guardCaches = map[*astGen]map[*fwdGuard]ast.Expr{}
	}
	cache, ok := s.guardCaches[g]
	if !ok {
		cache = map[*fwdGuard]ast.Expr{}
		s.guardCaches[g] = cache
	}
	return cache
}

func layTupleValChildren(v LayVal) []LayVal {
	if v.Kind != LayValPair {
		return []LayVal{v}
	}
	if v.TupleArity >= 3 {
		out := make([]LayVal, 0, v.TupleArity)
		cur := v
		for i := 0; i < v.TupleArity-1 && cur.Kind == LayValPair; i++ {
			out = append(out, *cur.Left)
			cur = *cur.Right
		}
		out = append(out, cur)
		return out
	}
	return []LayVal{*v.Left, *v.Right}
}

func compileLayPlanAD(
	c *ast.Corpus,
	fullShapeMap map[string]ast.ShapeDecl,
	plan *LayKernelPlan,
	normParams []ast.KernelParam,
	paramAct []bool,
	paramCotTypes []ast.TypeExpr,
	dOutName string,
	dOutType ast.TypeExpr,
	stem string,
	keepPrimal bool,
	isInstanceMethod bool,
	selfParamAlias string,
) (*layCompiledAD, error) {
	actHost := map[string]bool{}
	actBuf := map[string]bool{}

	// 1. Seed parameter leaf activity (`in_<cPrefix>`) and propagate forward across `plan.Stmts`:
	var seedParamAct func(ty ast.TypeExpr, cPrefix string, subst map[string]LayDim, isActive bool) error
	anonSeed := 0
	seedLeafIdx := 0
	seedParamAct = func(ty ast.TypeExpr, cPrefix string, subst map[string]LayDim, isActive bool) error {
		if ty.Kind == ast.TypeArray && ty.Elem != nil && ty.Elem.Kind == ast.TypeNamed && len(ty.Elem.TypeArgs) == 0 {
			if sd, ok := fullShapeMap[ty.Elem.Name]; ok && len(sd.DimParams) == 1 {
				ty = ast.TypeExpr{Kind: ast.TypeNamed, Name: ty.Elem.Name, TypeArgs: []ast.DimSpec{ty.Dim}, Prec: ty.Elem.Prec}
			}
		}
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
	for i, p := range normParams {
		if err := seedParamAct(p.Type, p.Name, nil, paramAct[i]); err != nil {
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
		case LayViewShift3D:
			return viewIsActive(vw.Base)
		case LayViewZip:
			return viewIsActive(vw.Left) || viewIsActive(vw.Right)
		}
		return false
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
			}
		}
	}
	propagateStmtsAct(plan.Stmts)

	// 2. Build primal AST in a temporary `gFwdFull` where every SSA variable `h_k` / `buf_k` has a stable canonical
	// identifier `ssa_<id>` so the backward AST can reference needed primal values symbolically (both directly in
	// combined `vjp:` and via `<Stem>Tape` slots in `-split`!).
	pNames := make([]string, len(normParams))
	for i, p := range normParams {
		pNames[i] = p.Name
	}
	baseReserved := collectGradReservedIdents(c, append(append([]string{"tape", "dOut", "self"}, pNames...), dOutName)...)

	ssaName := func(id string) string {
		return "ssa_" + id
	}

	// Build backward AST statements first using `ssa_<id>` placeholders for primal SSA variables!
	gBwdCore := newASTGenForCorpus(c, baseReserved)
	bwdScope := &layADScope{
		c:         c,
		shapeMap:  fullShapeMap,
		plan:      plan,
		actHost:   actHost,
		actBuf:    actBuf,
		fwdHost:   map[string]ast.Expr{},
		fwdBuf:    map[string]ast.Expr{},
		dimWit:    map[string]ast.Expr{},
		dimLenExp: map[string]ast.Expr{},
		cotHost:   map[string][]ast.Expr{},
		cotBuf:    map[string][]layBufCotContrib{},
	}
	for hv := range plan.HostShapes {
		bwdScope.fwdHost[hv] = astIdent(ssaName(hv))
	}
	for _, bid := range plan.BufOrder {
		meta := plan.Bufs[bid]
		bwdScope.fwdBuf[bid] = astIdent(ssaName(bid))
		dStr := meta.Dim.Display()
		if _, exists := bwdScope.dimWit[dStr]; !exists && meta.IsInput {
			bwdScope.dimWit[dStr] = astIdent(ssaName(bid))
			if len(meta.Dim.Atoms) == 1 {
				bwdScope.dimLenExp[meta.Dim.Atoms[0]] = gBwdCore.prim(ast.OpSize, astIdent(ssaName(bid)))
			}
		}
	}
	// Also register non-input buffers as fallback dimension witnesses if needed:
	for _, bid := range plan.BufOrder {
		meta := plan.Bufs[bid]
		dStr := meta.Dim.Display()
		if _, exists := bwdScope.dimWit[dStr]; !exists && meta.Dim.HostVar == "" {
			bwdScope.dimWit[dStr] = astIdent(ssaName(bid))
			if len(meta.Dim.Atoms) == 1 {
				if _, okL := bwdScope.dimLenExp[meta.Dim.Atoms[0]]; !okL {
					bwdScope.dimLenExp[meta.Dim.Atoms[0]] = gBwdCore.prim(ast.OpSize, astIdent(ssaName(bid)))
				}
			}
		}
	}

	// Seed output cotangent `dOut` into `bwdScope` matching `plan.Result`:
	if err := bwdScope.seedResultCotangent(gBwdCore, plan.Result, dOutType, astIdent("__dOut_arg__")); err != nil {
		return nil, err
	}

	// Reverse sweep across `plan.Stmts`:
	if err := bwdScope.emitBackwardStmts(gBwdCore, plan.Stmts); err != nil {
		return nil, err
	}

	// Materialize final parameter cotangents & construct `<Stem>Grad`:
	gradArgs := make([]ast.Expr, len(normParams))
	packLeafIdx := 0
	for i, p := range normParams {
		cotTy := paramCotTypes[i]
		if !paramAct[i] {
			cotTy = ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
		}
		var err error
		anonPack := 0
		gradArgs[i], err = bwdScope.packParamCotangent(gBwdCore, p.Type, cotTy, p.Name, nil, &anonPack, &packLeafIdx)
		if err != nil {
			return nil, err
		}
	}
	gradShapeDeclName := stem + "Grad"
	gradSD := fullShapeMap[gradShapeDeclName]
	var gradCtorExpr ast.Expr
	if len(gradSD.Slots) == 1 && len(normParams) == 0 {
		gradCtorExpr = astLayShapeCtor(gradSD, []ast.Expr{astZeroCot()})
	} else {
		gradCtorExpr = astLayShapeCtor(gradSD, gradArgs)
	}
	bwdCoreBody := gBwdCore.finish(gradCtorExpr)

	// 3. Determine which `ssa_<id>` primal variables are referenced free in `bwdCoreBody`:
	usedSSA := collectFreeSSAIdentsInBody(bwdCoreBody)

	// Order taped SSA variables deterministically (`plan.HostShapes` inputs + `plan.BufOrder` + statement outputs):
	type tapeItem struct {
		ssaVar   string
		origID   string
		isBuf    bool
		typeExpr ast.TypeExpr
	}
	var tapeItems []tapeItem
	seenTapeSSA := map[string]bool{}
	addTapeSSA := func(origID string, isBuf bool) {
		sv := ssaName(origID)
		if !usedSSA[sv] || seenTapeSSA[sv] {
			return
		}
		if isBuf {
			meta, ok := plan.Bufs[origID]
			if !ok {
				return
			}
			// Never tape buffers whose dimension comes from a runtime local `i32` host variable (`Dim.HostVar != ""`)
			// unless expressible in `ShapeDecl`; if `Dim.HostVar != ""`, `origID` isn't a top-level symbolic dim!
			if meta.Dim.HostVar != "" {
				return
			}
			elTy := ShapeToTypeExprWithMap(fullShapeMap, DefaultConcreteShape(meta.ElemShape))
			dimSpec := parseDimStringToSpec(meta.Dim.Display())
			seenTapeSSA[sv] = true
			tapeItems = append(tapeItems, tapeItem{
				ssaVar:   sv,
				origID:   origID,
				isBuf:    true,
				typeExpr: ast.TypeExpr{Kind: ast.TypeArray, Elem: &elTy, Dim: dimSpec},
			})
		} else {
			sh, ok := plan.HostShapes[origID]
			if !ok || sh.Kind == KindZeroCot {
				return
			}
			seenTapeSSA[sv] = true
			tapeItems = append(tapeItems, tapeItem{
				ssaVar:   sv,
				origID:   origID,
				isBuf:    false,
				typeExpr: ShapeToTypeExprWithMap(fullShapeMap, DefaultConcreteShape(sh)),
			})
		}
	}

	// Walk inputs and `plan.Stmts` in forward order so `tapeItems` follows deterministic execution order:
	for _, inABI := range plan.Inputs {
		addTapeSSA(inABI.Name, inABI.IsBuf)
	}
	var walkStmtOutputsForTape func(stmts []LayStmt)
	walkStmtOutputsForTape = func(stmts []LayStmt) {
		for _, st := range stmts {
			switch st.Kind {
			case LayStmtHost:
				addTapeSSA(st.OutHostVar, false)
			case LayStmtMatView, LayStmtCollect, LayStmtReduce2D:
				addTapeSSA(st.OutBufID, true)
			case LayStmtInject:
				addTapeSSA(st.OutHostVar, false)
			case LayStmtIf:
				// Note: variables defined ONLY inside `ThenStmts`/`ElseStmts` are scoped locally inside that arm;
				// only `BranchSlots` outputs escape `LayStmtIf`!
				for _, bs := range st.BranchSlots {
					addTapeSSA(bs.OutID, bs.IsBuf)
				}
			}
		}
	}
	walkStmtOutputsForTape(plan.Stmts)

	// Check whether any symbolic dimension in `GradShape` is NOT yet linearly bound by `dOutType` or `tapeItems`:
	// If so, add a lightweight `(inputBuf length) iota` (`i32[Dim]`) witness slot to `Tape` so `..._bwd:` binds every
	// output symbolic dimension linearly!
	boundInBwd := map[string]bool{}
	var markLinearBound func(t ast.TypeExpr)
	markLinearBound = func(t ast.TypeExpr) {
		switch t.Kind {
		case ast.TypeArray:
			if !t.Dim.IsEmpty && len(t.Dim.Atoms) == 1 {
				if _, err := strconv.Atoi(t.Dim.Atoms[0]); err != nil {
					boundInBwd[t.Dim.Atoms[0]] = true
				}
			}
			if t.Elem != nil {
				markLinearBound(*t.Elem)
			}
		case ast.TypeNamed:
			for _, ta := range t.TypeArgs {
				if !ta.IsEmpty && len(ta.Atoms) == 1 {
					if _, err := strconv.Atoi(ta.Atoms[0]); err != nil {
						boundInBwd[ta.Atoms[0]] = true
					}
				}
			}
		case ast.TypeTuple:
			for _, el := range t.Tuple {
				markLinearBound(el)
			}
		}
	}
	markLinearBound(dOutType)
	for _, ti := range tapeItems {
		markLinearBound(ti.typeExpr)
	}

	type dimWitnessTape struct {
		dimAtom  string
		srcBufID string
	}
	var extraDimTapes []dimWitnessTape
	for _, gd := range gradSD.DimParams {
		if boundInBwd[gd] {
			continue
		}
		// Find an input buffer with linear dimension `gd`:
		for _, bid := range plan.BufOrder {
			meta := plan.Bufs[bid]
			if meta.IsInput && meta.Dim.Concrete == 0 && len(meta.Dim.Atoms) == 1 && meta.Dim.Atoms[0] == gd {
				extraDimTapes = append(extraDimTapes, dimWitnessTape{dimAtom: gd, srcBufID: bid})
				boundInBwd[gd] = true
				break
			}
		}
	}

	var tapeSlotTypes []ast.TypeExpr
	for _, ti := range tapeItems {
		tapeSlotTypes = append(tapeSlotTypes, ti.typeExpr)
	}
	for _, edt := range extraDimTapes {
		i32Ty := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "i32"}
		tapeSlotTypes = append(tapeSlotTypes, ast.TypeExpr{
			Kind: ast.TypeArray,
			Elem: &i32Ty,
			Dim:  ast.DimSpec{Atoms: []string{edt.dimAtom}},
		})
	}
	tapeShapeDecl, tapeShape, hasTape := buildLayTapeShapeDecl(fullShapeMap, plan.Kernel.Module, stem+"Tape", tapeSlotTypes, true)

	// 4. Assemble Combined `vjpBody` (pruning dead primal stages whose outputs are unused by `bwdCoreBody` when `!keepPrimal`!):
	gPrimalVJP := newASTGenForCorpus(c, baseReserved)
	if err := emitLayPrimalIntoGen(gPrimalVJP, fullShapeMap, plan, normParams, ssaName, isInstanceMethod, selfParamAlias); err != nil {
		return nil, err
	}
	primalResVJP := reconstructLayValExpr(gPrimalVJP.dialect, plan.Result, ssaName)
	vjpBwdSubst := map[string]ast.Expr{"__dOut_arg__": astIdent(dOutName)}

	gVJP := newASTGenForCorpus(c, baseReserved)
	if keepPrimal {
		gVJP.temps = append(gVJP.temps, gPrimalVJP.temps...)
		gVJP.stmts = append(gVJP.stmts, gPrimalVJP.stmts...)
	} else {
		keptTemps, keptStmts := pruneDeadPrimalStmts(gPrimalVJP.temps, gPrimalVJP.stmts, usedSSA)
		gVJP.temps = append(gVJP.temps, keptTemps...)
		gVJP.stmts = append(gVJP.stmts, keptStmts...)
	}
	appendSubstitutedBody(gVJP, bwdCoreBody, vjpBwdSubst)
	vjpGradExpr := substIdentsInExpr(bwdCoreBody.Result, vjpBwdSubst)
	vjpFinal := vjpGradExpr
	if keepPrimal {
		vjpFinal = astTuple2(primalResVJP, vjpGradExpr)
	}
	vjpBody := gVJP.finish(vjpFinal)

	// 5. Assemble Split `fwdBody`:
	gFwd := newASTGenForCorpus(c, baseReserved)
	if err := emitLayPrimalIntoGen(gFwd, fullShapeMap, plan, normParams, ssaName, isInstanceMethod, selfParamAlias); err != nil {
		return nil, err
	}
	primalResFwd := reconstructLayValExpr(gFwd.dialect, plan.Result, ssaName)
	var tapeSlotExprs []ast.Expr
	if !hasTape {
		tapeSlotExprs = []ast.Expr{astZeroCot()}
	} else {
		for _, ti := range tapeItems {
			tapeSlotExprs = append(tapeSlotExprs, astIdent(ti.ssaVar))
		}
		for _, edt := range extraDimTapes {
			// Materialize `(srcBuf size) iota` into the tape:
			lenExpr := gFwd.prim(ast.OpSize, astIdent(ssaName(edt.srcBufID)))
			iotaView := gFwd.prim(ast.OpIota, lenExpr)
			px := gFwd.freshParam("wi")
			witBuf := gFwd.bind("dwit", gFwd.prim(ast.OpMap, iotaView,
				astBlock([]string{px}, ast.Body{Result: astIdent(px)}),
			))
			tapeSlotExprs = append(tapeSlotExprs, witBuf)
		}
	}
	tapeCtorExpr := astLayShapeCtor(tapeShapeDecl, tapeSlotExprs)
	fwdBody := gFwd.finish(astTuple2(primalResFwd, tapeCtorExpr))

	// 6. Assemble Split `bwdBody` (kernel `tape` receiver) and `bwdBodyMethod` (method `self` receiver):
	buildSplitBwdBody := func(tapeRecv ast.Expr) ast.Body {
		gB := newASTGenForCorpus(c, baseReserved)
		subst := map[string]ast.Expr{"__dOut_arg__": astIdent("dOut")}
		slotIdx := 0
		for _, ti := range tapeItems {
			sn := tapeShapeDecl.Slots[slotIdx].Name
			slotIdx++
			v := gB.bind("ts", astSlotRead(tapeRecv, sn))
			subst[ti.ssaVar] = v
		}
		for _, edt := range extraDimTapes {
			sn := tapeShapeDecl.Slots[slotIdx].Name
			slotIdx++
			v := gB.bind("tw", astSlotRead(tapeRecv, sn))
			// If `ssa_<srcBufID>` was only referenced for its size / dimension witness, map it to `v`!
			sv := ssaName(edt.srcBufID)
			if _, already := subst[sv]; !already {
				subst[sv] = v
			}
		}
		appendSubstitutedBody(gB, bwdCoreBody, subst)
		res := substIdentsInExpr(bwdCoreBody.Result, subst)
		return gB.finish(res)
	}

	return &layCompiledAD{
		vjpBody:       vjpBody,
		fwdBody:       fwdBody,
		bwdBody:       buildSplitBwdBody(astIdent("tape")),
		bwdBodyMethod: buildSplitBwdBody(ast.Expr{Kind: ast.ExprSelf}),
		tapeShapeDecl: tapeShapeDecl,
		tapeShape:     tapeShape,
		hasTape:       hasTape,
	}, nil
}

func astLayShapeCtor(sd ast.ShapeDecl, args []ast.Expr) ast.Expr {
	kws := make([]string, len(sd.Slots))
	var sb strings.Builder
	for i, sl := range sd.Slots {
		kws[i] = sl.Name + ":"
		sb.WriteString(kws[i])
	}
	r := astIdent(sd.Name)
	return ast.Expr{
		Kind:        ast.ExprSend,
		Receiver:    &r,
		Selector:    sb.String(),
		Keywords:    kws,
		Args:        args,
		SendKind:    ast.SendShapeCtor,
		TargetShape: sd.Name,
	}
}

// =============================================================================
// Forward Primal Re-Emission into `ssa_<id>` Bindings
// =============================================================================

func emitLayPrimalIntoGen(
	g *astGen,
	shapeMap map[string]ast.ShapeDecl,
	plan *LayKernelPlan,
	normParams []ast.KernelParam,
	ssaName func(string) string,
	isInstanceMethod bool,
	selfParamAlias string,
) error {
	bindSSA := func(id string, expr ast.Expr) {
		v := ssaName(id)
		g.temps = append(g.temps, v)
		g.stmts = append(g.stmts, ast.AssignStmt{Var: v, Value: expr})
	}

	// Unpack input parameters into `ssa_in_<cPrefix>`:
	anonIn := 0
	unpackLeafIdx := 0
	var unpackParam func(ty ast.TypeExpr, expr ast.Expr, cPrefix string, subst map[string]LayDim) error
	unpackParam = func(ty ast.TypeExpr, expr ast.Expr, cPrefix string, subst map[string]LayDim) error {
		if ty.Kind == ast.TypeArray && ty.Elem != nil && ty.Elem.Kind == ast.TypeNamed && len(ty.Elem.TypeArgs) == 0 {
			if sd, ok := shapeMap[ty.Elem.Name]; ok && len(sd.DimParams) == 1 {
				ty = ast.TypeExpr{Kind: ast.TypeNamed, Name: ty.Elem.Name, TypeArgs: []ast.DimSpec{ty.Dim}, Prec: ty.Elem.Prec}
			}
		}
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

	for _, p := range normParams {
		pExpr := astIdent(p.Name)
		if isInstanceMethod && p.Name == selfParamAlias {
			pExpr = ast.Expr{Kind: ast.ExprSelf}
		}
		if err := unpackParam(p.Type, pExpr, p.Name, nil); err != nil {
			return err
		}
	}

	// Emit `plan.Stmts` in forward order:
	return emitLayStmtsPrimal(g, plan.Stmts, ssaName)
}

func emitLayStmtsPrimal(g *astGen, stmts []LayStmt, ssaName func(string) string) error {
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
			bindSSA(st.OutBufID, g.prim(ast.OpMap, vwExpr,
				astBlock([]string{px}, ast.Body{Result: astIdent(px)}),
			))

		case LayStmtCollect:
			subst := buildPlyCaptureSubst(st.HostCaps, st.BufCaps, ssaName)
			body := substIdentsInBody(st.PlyBody, subst, st.BlockPars)
			if len(st.Views) == 1 {
				v0 := layBufViewToExpr(g.dialect, st.Views[0], ssaName)
				bindSSA(st.OutBufID, g.prim(ast.OpMap, v0,
					astBlock(st.BlockPars, body),
				))
			} else {
				v0 := layBufViewToExpr(g.dialect, st.Views[0], ssaName)
				v1 := layBufViewToExpr(g.dialect, st.Views[1], ssaName)
				bindSSA(st.OutBufID, g.zipMap(v0, v1, st.BlockPars[0], st.BlockPars[1], body))
			}

		case LayStmtInject:
			subst := buildPlyCaptureSubst(st.HostCaps, st.BufCaps, ssaName)
			body := substIdentsInBody(st.PlyBody, subst, st.BlockPars)
			v0 := layBufViewToExpr(g.dialect, st.Views[0], ssaName)
			bindSSA(st.OutHostVar, g.prim(ast.OpFoldLeft, v0,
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
			if err := emitLayStmtsPrimal(gThen, st.ThenStmts, ssaName); err != nil {
				return err
			}
			gElse := g.subGen()
			if err := emitLayStmtsPrimal(gElse, st.ElseStmts, ssaName); err != nil {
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
		case LayStmtLuSolve, LayStmtLuFactor, LayStmtLuSolveFactored, LayStmtKrylov, LayStmtConverge, LayStmtScatterAdd, LayStmtEvolve, LayStmtEvolveBwd:
			return fmt.Errorf("AD for Phase 2/3 statement %v is only supported in Scala .lay @grad kernels", st.Kind)
		}
	}
	return nil
}

func buildPlyCaptureSubst(hostCaps []string, bufCaps []LayCapturedBuf, ssaName func(string) string) map[string]ast.Expr {
	subst := map[string]ast.Expr{}
	for _, hc := range hostCaps {
		subst[layHostCapParam(hc)] = astIdent(ssaName(hc))
	}
	for _, bc := range bufCaps {
		subst[bc.VarName] = astIdent(ssaName(bc.BufID))
	}
	return subst
}

func layBufViewToExpr(dialect ast.SyntaxDialect, vw *LayBufView, ssaName func(string) string) ast.Expr {
	switch vw.Kind {
	case LayViewPhysical:
		return astIdent(ssaName(vw.BufID))
	case LayViewIota:
		if vw.Dim.HostVar != "" {
			return astPrimD(dialect, ast.OpIota, astIdent(ssaName(vw.Dim.HostVar)))
		}
		if vw.Dim.Concrete > 0 {
			return astPrimD(dialect, ast.OpIota, astInt(vw.Dim.Concrete))
		}
		if vw.IotaLenHost != "" {
			return astPrimD(dialect, ast.OpIota, astIdent(ssaName(vw.IotaLenHost)))
		}
		return astPrimD(dialect, ast.OpIota, astInt(1))
	case LayViewShift3D:
		base := layBufViewToExpr(dialect, vw.Base, ssaName)
		haloSym := ast.Expr{Kind: ast.ExprSymbol, Sym: vw.HaloMode}
		return astPrimD(dialect, ast.OpShift3DHalo, base,
			astIdent(ssaName(vw.DimsHostVar)),
			astIdent(ssaName(vw.DeltaHostVar)),
			haloSym,
		)
	case LayViewZip:
		if vw.ElemShape.TupleArity >= 3 {
			elems := make([]ast.Expr, 0, vw.ElemShape.TupleArity)
			cur := vw
			for i := 0; i < vw.ElemShape.TupleArity-1 && cur != nil && cur.Kind == LayViewZip; i++ {
				elems = append(elems, layBufViewToExpr(dialect, cur.Left, ssaName))
				cur = cur.Right
			}
			elems = append(elems, layBufViewToExpr(dialect, cur, ssaName))
			if dialect == ast.DialectScala {
				return astPrimD(dialect, ast.OpViewZip, elems[0], elems[1:]...)
			}
			return astMakeTuple(elems)
		}
		return packViewsZip2(dialect, layBufViewToExpr(dialect, vw.Left, ssaName), layBufViewToExpr(dialect, vw.Right, ssaName))
	case LayViewMap:
		base := layBufViewToExpr(dialect, vw.Base, ssaName)
		if dialect == ast.DialectScala {
			base = astPrimD(dialect, ast.OpView, base)
		}
		subst := buildPlyCaptureSubst(vw.MapHostCaps, vw.MapBufCaps, ssaName)
		body := substIdentsInBody(vw.MapBody, subst, []string{vw.MapPar})
		return astPrimD(dialect, ast.OpMap, base, astBlock([]string{vw.MapPar}, body))
	}
	return astZeroCot()
}

func packViewsZip2(dialect ast.SyntaxDialect, a, b ast.Expr) ast.Expr {
	if dialect == ast.DialectScala {
		return astPrimD(dialect, ast.OpZip, a, b)
	}
	return astTuple2(a, b)
}

func packViewsZipRight(dialect ast.SyntaxDialect, views []ast.Expr) ast.Expr {
	if len(views) == 0 {
		return astZeroCot()
	}
	if len(views) == 1 {
		return views[0]
	}
	if dialect == ast.DialectScala {
		cur := views[len(views)-1]
		for i := len(views) - 2; i >= 0; i-- {
			cur = astPrimD(dialect, ast.OpZip, views[i], cur)
		}
		return cur
	}
	return packExprTupleRight(views)
}

func (g *astGen) matMap(recv ast.Expr, block ast.Expr) ast.Expr {
	if g.dialect == ast.DialectScala {
		vw := g.prim(ast.OpView, recv)
		mp := g.prim(ast.OpMap, vw, block)
		return g.prim(ast.OpToBuf, mp)
	}
	return g.prim(ast.OpMap, recv, block)
}

func (g *astGen) layFold(recv, init, block ast.Expr) ast.Expr {
	if g.dialect == ast.DialectScala {
		return g.prim(ast.OpFold, recv, init, block)
	}
	return g.prim(ast.OpFoldLeft, recv, init, block)
}

func reconstructLayValExpr(dialect ast.SyntaxDialect, v LayVal, ssaName func(string) string) ast.Expr {
	switch v.Kind {
	case LayValHost:
		return astIdent(ssaName(v.HostVar))
	case LayValBuf:
		return layBufViewToExpr(dialect, v.View, ssaName)
	case LayValPair:
		if v.TupleArity >= 3 {
			elems := make([]ast.Expr, 0, v.TupleArity)
			cur := v
			for i := 0; i < v.TupleArity-1 && cur.Kind == LayValPair; i++ {
				elems = append(elems, reconstructLayValExpr(dialect, *cur.Left, ssaName))
				cur = *cur.Right
			}
			elems = append(elems, reconstructLayValExpr(dialect, cur, ssaName))
			return astMakeTuple(elems)
		}
		return astTuple2(reconstructLayValExpr(dialect, *v.Left, ssaName), reconstructLayValExpr(dialect, *v.Right, ssaName))
	case LayValContainer:
		kws := make([]string, len(v.SlotNames))
		args := make([]ast.Expr, len(v.Fields))
		var sb strings.Builder
		for i, sn := range v.SlotNames {
			kws[i] = sn + ":"
			sb.WriteString(kws[i])
			args[i] = reconstructLayValExpr(dialect, v.Fields[i], ssaName)
		}
		r := astIdent(v.ShapeName)
		return ast.Expr{
			Kind:        ast.ExprSend,
			Receiver:    &r,
			Selector:    sb.String(),
			Keywords:    kws,
			Args:        args,
			SendKind:    ast.SendShapeCtor,
			TargetShape: v.ShapeName,
		}
	}
	return astZeroCot()
}

// =============================================================================
// Backward Reverse-Sweep & `.lay` Stage Adjoint Rules
// =============================================================================

func (s *layADScope) seedResultCotangent(g *astGen, res LayVal, retType ast.TypeExpr, dOutExpr ast.Expr) error {
	if retType.Kind == ast.TypeArray && retType.Elem != nil && retType.Elem.Kind == ast.TypeNamed && len(retType.Elem.TypeArgs) == 0 {
		if sd, ok := s.shapeMap[retType.Elem.Name]; ok && len(sd.DimParams) == 1 {
			retType = ast.TypeExpr{Kind: ast.TypeNamed, Name: retType.Elem.Name, TypeArgs: []ast.DimSpec{retType.Dim}, Prec: retType.Elem.Prec}
		}
	}
	switch res.Kind {
	case LayValHost:
		if s.actHost[res.HostVar] && shapeHasFloat(res.HostShape) {
			s.addHostCot(res.HostVar, g.bind("dh", dOutExpr))
		}
		return nil
	case LayValBuf:
		if shapeHasFloat(res.View.ElemShape) {
			bound := g.bind("db", dOutExpr)
			s.propagateViewCot(g, res.View, bound, nil, nil)
		}
		return nil
	case LayValPair:
		children := layTupleValChildren(res)
		parts := g.unpackTuple(g.bind("dp", dOutExpr), len(children))
		for i, ch := range children {
			var elTy ast.TypeExpr
			if retType.Kind == ast.TypeTuple && i < len(retType.Tuple) {
				elTy = retType.Tuple[i]
			}
			if err := s.seedResultCotangent(g, ch, elTy, parts[i]); err != nil {
				return err
			}
		}
		return nil
	case LayValContainer:
		bound := g.bind("dc", dOutExpr)
		sd := s.shapeMap[res.ShapeName]
		for i, sn := range res.SlotNames {
			var slTy ast.TypeExpr
			if i < len(sd.Slots) {
				slTy = sd.Slots[i].Type
			}
			if err := s.seedResultCotangent(g, res.Fields[i], slTy, astSlotRead(bound, sn)); err != nil {
				return err
			}
		}
		return nil
	}
	return nil
}

func (s *layADScope) addHostCot(hostID string, delta ast.Expr) {
	if !s.actHost[hostID] || delta.Kind == ast.ExprZeroCot {
		return
	}
	if !shapeHasFloat(s.plan.HostShapes[hostID]) {
		return
	}
	s.cotHost[hostID] = append(s.cotHost[hostID], delta)
}

func (s *layADScope) materializeHostCot(g *astGen, hostID string) (ast.Expr, bool, error) {
	sh := DefaultConcreteShape(s.plan.HostShapes[hostID])
	cotSh := CotShape(sh)
	if !s.actHost[hostID] || cotSh.Kind == KindZeroCot {
		return astZeroCot(), false, nil
	}
	parts := s.cotHost[hostID]
	if len(parts) == 0 {
		z, err := buildZeroExpr(g, cotSh, nil)
		return z, false, err
	}
	acc := parts[0]
	for i := 1; i < len(parts); i++ {
		acc = g.bind("hsum", buildAddCotExpr(g, cotSh, acc, parts[i]))
	}
	return acc, true, nil
}

func (s *layADScope) propagateViewCot(
	g *astGen,
	vw *LayBufView,
	baseBufExpr ast.Expr,
	projFn func(g *astGen, elem ast.Expr) ast.Expr,
	curShift *layShiftCotSpec,
) {
	if vw == nil || !shapeHasFloat(vw.ElemShape) {
		return
	}
	switch vw.Kind {
	case LayViewIota:
		return

	case LayViewPhysical:
		if !s.actBuf[vw.BufID] {
			return
		}
		s.cotBuf[vw.BufID] = append(s.cotBuf[vw.BufID], layBufCotContrib{
			srcBufExpr: baseBufExpr,
			shift:      curShift,
			projFn:     projFn,
		})

	case LayViewZip:
		if vw.ElemShape.TupleArity >= 3 {
			arity := vw.ElemShape.TupleArity
			children := make([]*LayBufView, 0, arity)
			cur := vw
			for i := 0; i < arity-1 && cur != nil && cur.Kind == LayViewZip; i++ {
				children = append(children, cur.Left)
				cur = cur.Right
			}
			children = append(children, cur)
			for i, ch := range children {
				if !s.viewHasActiveLeaf(ch) || !shapeHasFloat(ch.ElemShape) {
					continue
				}
				idx := i + 1
				prev := projFn
				projChild := func(eg *astGen, el ast.Expr) ast.Expr {
					curEl := el
					if prev != nil {
						curEl = prev(eg, curEl)
					}
					return ast.MakeTupleProj(eg.bind("zt", curEl), idx)
				}
				s.propagateViewCot(g, ch, baseBufExpr, projChild, curShift)
			}
			return
		}
		hasL := s.viewHasActiveLeaf(vw.Left) && shapeHasFloat(vw.Left.ElemShape)
		hasR := s.viewHasActiveLeaf(vw.Right) && shapeHasFloat(vw.Right.ElemShape)
		if !hasL && !hasR {
			return
		}
		// Note: `baseBufExpr` at `projFn` holds `PairShape(Cot(Left), Cot(Right))` when produced by `.lam` `CotShape`!
		if hasL {
			prev := projFn
			projL := func(eg *astGen, el ast.Expr) ast.Expr {
				cur := el
				if prev != nil {
					cur = prev(eg, cur)
				}
				l, _ := eg.unpackPair(eg.bind("zl", cur))
				return l
			}
			s.propagateViewCot(g, vw.Left, baseBufExpr, projL, curShift)
		}
		if hasR {
			prev := projFn
			projR := func(eg *astGen, el ast.Expr) ast.Expr {
				cur := el
				if prev != nil {
					cur = prev(eg, cur)
				}
				_, r := eg.unpackPair(eg.bind("zr", cur))
				return r
			}
			s.propagateViewCot(g, vw.Right, baseBufExpr, projR, curShift)
		}

	case LayViewShift3D:
		if !s.viewHasActiveLeaf(vw.Base) {
			return
		}
		dimsExpr := s.fwdHost[vw.DimsHostVar]
		deltaExpr := s.fwdHost[vw.DeltaHostVar]
		negDelta := buildNegatedI3TupleExpr(g, deltaExpr)

		nextBase := baseBufExpr
		nextProj := projFn
		if curShift != nil {
			// Materialize outer shift first so nested `#zero` boundary clips compose accurately!
			shiftedOuter := g.prim(ast.OpShift3DHalo, baseBufExpr,
				curShift.dimsExpr,
				curShift.negDeltaExpr,
				ast.Expr{Kind: ast.ExprSymbol, Sym: curShift.haloMode},
			)
			px := g.freshParam("sh")
			sg := g.subGen()
			bodyRes := astIdent(px)
			if projFn != nil {
				bodyRes = projFn(sg, bodyRes)
			}
			nextBase = g.bind("shmat", g.matMap(shiftedOuter,
				astBlock([]string{px}, sg.finish(bodyRes)),
			))
			nextProj = nil
		}
		s.propagateViewCot(g, vw.Base, nextBase, nextProj, &layShiftCotSpec{
			dimsExpr:     dimsExpr,
			negDeltaExpr: negDelta,
			haloMode:     vw.HaloMode,
		})
	}
}

func (s *layADScope) viewHasActiveLeaf(vw *LayBufView) bool {
	if vw == nil {
		return false
	}
	switch vw.Kind {
	case LayViewPhysical:
		return s.actBuf[vw.BufID]
	case LayViewShift3D:
		return s.viewHasActiveLeaf(vw.Base)
	case LayViewZip:
		return s.viewHasActiveLeaf(vw.Left) || s.viewHasActiveLeaf(vw.Right)
	}
	return false
}

func buildNegatedI3TupleExpr(g *astGen, deltaExpr ast.Expr) ast.Expr {
	dParts := g.unpackTuple(g.bind("dl", deltaExpr), 3)
	return g.bind("ndl", astMakeTuple([]ast.Expr{
		g.prim(ast.OpNeg, dParts[0]),
		g.prim(ast.OpNeg, dParts[1]),
		g.prim(ast.OpNeg, dParts[2]),
	}))
}

func (s *layADScope) dimWitnessViewExpr(g *astGen, dim LayDim) (ast.Expr, error) {
	if dim.Concrete > 0 {
		return g.prim(ast.OpIota, astInt(dim.Concrete)), nil
	}
	if dim.HostVar != "" {
		return g.prim(ast.OpIota, s.fwdHost[dim.HostVar]), nil
	}
	dStr := dim.Display()
	if w, ok := s.dimWit[dStr]; ok {
		return w, nil
	}
	// Construct product length `N*M` from per-atom `dimLenExp` and return `(prodLen) iota`!
	var prodExpr ast.Expr
	hasProd := false
	for _, a := range dim.Atoms {
		var term ast.Expr
		if lit, err := strconv.Atoi(a); err == nil {
			term = astInt(lit)
		} else if le, ok := s.dimLenExp[a]; ok {
			term = le
		} else {
			return ast.Expr{}, fmt.Errorf("missing runtime dimension witness for %q", dStr)
		}
		if !hasProd {
			prodExpr = term
			hasProd = true
		} else {
			prodExpr = g.prim(ast.OpMul, prodExpr, term)
		}
	}
	return g.prim(ast.OpIota, g.bind("dlen", prodExpr)), nil
}

func (s *layADScope) materializeBufCot(g *astGen, bufID string) (ast.Expr, bool, error) {
	meta := s.plan.Bufs[bufID]
	cotElem := CotShape(DefaultConcreteShape(meta.ElemShape))
	if !s.actBuf[bufID] || cotElem.Kind == KindZeroCot {
		return astZeroCot(), false, nil
	}
	contribs := s.cotBuf[bufID]
	if len(contribs) == 0 {
		witView, err := s.dimWitnessViewExpr(g, meta.Dim)
		if err != nil {
			return ast.Expr{}, false, err
		}
		sg := g.subGen()
		zEl, err := buildZeroExpr(sg, cotElem, nil)
		if err != nil {
			return ast.Expr{}, false, err
		}
		px := g.freshParam("zb")
		zeroBuf := g.bind("zbuf", g.matMap(witView,
			astBlock([]string{px}, sg.finish(zEl)),
		))
		return zeroBuf, false, nil
	}

	// Fast path: 1 direct unshifted buffer with identity projection -> 0 extra dispatches!
	if len(contribs) == 1 && contribs[0].shift == nil && contribs[0].projFn == nil && contribs[0].outerProd == nil {
		return contribs[0].srcBufExpr, true, nil
	}

	// Materialize any rank-1 outer-product cotangents (e.g. from `Solver.luSolve` when `aMat` is a direct
	// `Buf2D` input rather than a `tabulate2d` stage where `emitBwdTabulate2D` fuses them matrix-free).
	normContribs := make([]layBufCotContrib, len(contribs))
	for i, c := range contribs {
		if c.outerProd != nil {
			pr := g.freshParam("opr")
			pc := g.freshParam("opc")
			prod := g.prim(ast.OpMul, astIdent(pr), astIdent(pc))
			if c.outerProd.negate {
				prod = g.prim(ast.OpNeg, prod)
			}
			matExpr := g.bind("dluA", g.prim(ast.OpTabulate2D,
				c.outerProd.rowBufExpr,
				c.outerProd.colBufExpr,
				astBlock([]string{pr, pc}, ast.Body{Result: prod}),
			))
			normContribs[i] = layBufCotContrib{srcBufExpr: matExpr}
		} else {
			normContribs[i] = c
		}
	}
	contribs = normContribs
	if len(contribs) == 1 && contribs[0].shift == nil && contribs[0].projFn == nil {
		return contribs[0].srcBufExpr, true, nil
	}

	// Fuse shifted and/or multi-consumer buffer cotangents in batches of <= 24 buffers
	// so Metal kernels never exceed MSL's 31-buffer (`[[buffer(0..30)]]`) binding table limit!
	const maxFusedCotBufs = 24
	fuseBatch := func(batch []layBufCotContrib) ast.Expr {
		if len(batch) == 1 && batch[0].shift == nil && batch[0].projFn == nil {
			return batch[0].srcBufExpr
		}
		viewExprs := make([]ast.Expr, len(batch))
		for i, c := range batch {
			ve := c.srcBufExpr
			if c.shift != nil {
				ve = g.prim(ast.OpShift3DHalo, ve,
					c.shift.dimsExpr,
					c.shift.negDeltaExpr,
					ast.Expr{Kind: ast.ExprSymbol, Sym: c.shift.haloMode},
				)
			}
			viewExprs[i] = ve
		}
		zipped := packViewsZipRight(g.dialect, viewExprs)
		pz := g.freshParam("cz")
		sg := g.subGen()
		parts := unpackExprTupleRight(sg, astIdent(pz), len(batch))
		var sumExpr ast.Expr
		for i, c := range batch {
			term := parts[i]
			if c.projFn != nil {
				term = c.projFn(sg, term)
			}
			if i == 0 {
				sumExpr = term
			} else {
				sumExpr = sg.bind("csum", buildAddCotExpr(sg, cotElem, sumExpr, term))
			}
		}
		return g.bind("dbuf", g.matMap(zipped,
			astBlock([]string{pz}, sg.finish(sumExpr)),
		))
	}
	work := append([]layBufCotContrib(nil), contribs...)
	for len(work) > maxFusedCotBufs {
		partial := fuseBatch(work[:maxFusedCotBufs])
		next := make([]layBufCotContrib, 0, 1+len(work)-maxFusedCotBufs)
		next = append(next, layBufCotContrib{srcBufExpr: partial})
		next = append(next, work[maxFusedCotBufs:]...)
		work = next
	}
	return fuseBatch(work), true, nil
}

func (s *layADScope) packParamCotangent(
	g *astGen,
	primalTy ast.TypeExpr,
	cotTy ast.TypeExpr,
	cPrefix string,
	subst map[string]LayDim,
	anonCounter *int,
	leafIdx *int,
) (ast.Expr, error) {
	isZeroCot := cotTy.Kind == ast.TypeBuiltin && cotTy.Name == "ZeroCot"
	if primalTy.Kind == ast.TypeArray && primalTy.Elem != nil && primalTy.Elem.Kind == ast.TypeNamed && len(primalTy.Elem.TypeArgs) == 0 {
		if sd, ok := s.shapeMap[primalTy.Elem.Name]; ok && len(sd.DimParams) == 1 {
			primalTy = ast.TypeExpr{Kind: ast.TypeNamed, Name: primalTy.Elem.Name, TypeArgs: []ast.DimSpec{primalTy.Dim}, Prec: primalTy.Elem.Prec}
		}
	}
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
			zTy := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
			if isZeroCot {
				for _, sl := range sd.Slots {
					if _, err := s.packParamCotangent(g, sl.Type, zTy, cPrefix+"_"+sl.Name, childSubst, anonCounter, leafIdx); err != nil {
						return ast.Expr{}, err
					}
				}
				return astZeroCot(), nil
			}
			cotSD, okCot := s.shapeMap[cotTy.Name]
			if !okCot {
				return ast.Expr{}, fmt.Errorf("internal error: missing cotangent container shape %q", cotTy.Name)
			}
			// Notice: in Scala `.lay`, `Struct.Cot` strips zero-float fields instead of inserting `ZeroCot` slots!
			// Walk `sd.Slots` in primal declaration order so `*leafIdx` advances in exact sync with `plan.AllInputLeafIDs`.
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
				fa, err := s.packParamCotangent(g, psl.Type, cSlTy, cPrefix+"_"+psl.Name, childSubst, anonCounter, leafIdx)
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
		return expr, err
	}

	switch primalTy.Kind {
	case ast.TypeTuple:
		parts := make([]ast.Expr, len(primalTy.Tuple))
		for i, el := range primalTy.Tuple {
			var elCot ast.TypeExpr
			if !isZeroCot && cotTy.Kind == ast.TypeTuple && i < len(cotTy.Tuple) {
				elCot = cotTy.Tuple[i]
			} else {
				elCot = ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "ZeroCot"}
			}
			pe, err := s.packParamCotangent(g, el, elCot, fmt.Sprintf("%s_%d", cPrefix, i), subst, anonCounter, leafIdx)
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
		expr, _, err := s.materializeBufCot(g, id)
		return expr, err
	}
	return astZeroCot(), nil
}

func (s *layADScope) emitBackwardStmts(g *astGen, stmts []LayStmt) error {
	for idx := len(stmts) - 1; idx >= 0; idx-- {
		st := stmts[idx]
		switch st.Kind {
		case LayStmtHost:
			if err := s.emitBwdHost(g, st); err != nil {
				return err
			}
		case LayStmtMatView:
			dOutBuf, hasCot, err := s.materializeBufCot(g, st.OutBufID)
			if err != nil {
				return err
			}
			if hasCot {
				s.propagateViewCot(g, st.SrcView, dOutBuf, nil, nil)
			}
		case LayStmtCollect:
			if err := s.emitBwdCollect(g, st); err != nil {
				return err
			}
		case LayStmtInject:
			if err := s.emitBwdInject(g, st); err != nil {
				return err
			}
		case LayStmtReduce2D:
			if err := s.emitBwdReduce2D(g, st); err != nil {
				return err
			}
		case LayStmtIf:
			if err := s.emitBwdIf(g, st); err != nil {
				return err
			}
		case LayStmtLuSolve, LayStmtLuFactor, LayStmtLuSolveFactored, LayStmtKrylov, LayStmtConverge, LayStmtScatterAdd, LayStmtEvolve, LayStmtEvolveBwd:
			return fmt.Errorf("AD for Phase 2/3 statement %v is only supported in Scala .lay @grad kernels", st.Kind)
		}
	}
	return nil
}

// --- Rule A: `LayStmtHost` (`.lam` host expression, including optional active `buf at: idx`) ---

type hostExtractedBufAt struct {
	tempParam  string
	bufID      string
	elemShape  Shape
	idxExpr    ast.Expr
	guardExprs []ast.Expr
}

func (s *layADScope) emitBwdHost(g *astGen, st LayStmt) error {
	var stmtFG *fwdGuard
	if s.hostStmtGuards != nil {
		stmtFG = s.hostStmtGuards[st.OutHostVar]
		if stmtFG != nil && stmtFG.kind == fgFalse {
			return nil
		}
	}
	dOut, hasCot, err := s.materializeHostCot(g, st.OutHostVar)
	if err != nil || !hasCot {
		return err
	}
	var stmtGuardExpr *ast.Expr
	if stmtFG != nil && stmtFG.kind != fgTrue {
		ge := emitFwdGuardExpr(g, s.fwdHost, stmtFG, s.guardCacheFor(g))
		stmtGuardExpr = &ge
	}

	// Pre-partially-evaluate `st.HostExpr` so bounded compile-time `Arr` / `iota` folds and maps
	// (such as `Arr(0, 1, 2).foldLeft(0.0) { (a, i) => a + x(i) * x(i) }`) unroll before we extract
	// active `buf at: idx` reads, and so we always operate on a fresh cloned AST rather than mutating `st.HostExpr`.
	retSh := DefaultConcreteShape(st.OutHostShape)
	var preNames []string
	var preShapes []Shape
	for i, hv := range st.HostInVars {
		preNames = append(preNames, hv)
		preShapes = append(preShapes, DefaultConcreteShape(st.HostInShapes[i]))
	}
	for _, bc := range st.HostBufCaps {
		preNames = append(preNames, bc.VarName)
		if bc.Dim.Concrete > 0 {
			preShapes = append(preShapes, ArrayShape(bc.Dim.Concrete, DefaultConcreteShape(bc.ElemShape)))
		} else {
			preShapes = append(preShapes, SymbolicArrayShape("N_cap", DefaultConcreteShape(bc.ElemShape)))
		}
	}
	peRes, err := PartialEvalBody(s.c, ast.Body{Result: st.HostExpr.Clone()}, false, Shape{}, preNames, preShapes, PEOptions{
		HoistInlineConstArrays:   false,
		ReturnShape:              &retSh,
		ForbidRuntimeBufferLoops: true,
		UnrollDynamicFixedArrays: true,
		OpaqueMethods:            buildADOpaqueMethods(s.c),
	})
	if err != nil {
		return err
	}

	// Check if `peRes.Body` reads `bc.VarName at: idxExpr` on any active `bc.BufID`:
	activeBufByVar := map[string]LayCapturedBuf{}
	for _, bc := range st.HostBufCaps {
		if s.actBuf[bc.BufID] && shapeHasFloat(bc.ElemShape) {
			activeBufByVar[bc.VarName] = bc
		}
	}

	hostBody := peRes.Body.Clone()
	var extracted []hostExtractedBufAt
	if len(activeBufByVar) > 0 {
		seq := 0
		var rewriteBody func(b ast.Body, guards []ast.Expr, localSubst map[string]ast.Expr) ast.Body
		var rewrite func(e ast.Expr, guards []ast.Expr, localSubst map[string]ast.Expr) ast.Expr
		rewriteBody = func(b ast.Body, guards []ast.Expr, parentSubst map[string]ast.Expr) ast.Body {
			out := b.Clone()
			localSubst := make(map[string]ast.Expr, len(parentSubst)+len(out.Assigns))
			for k, v := range parentSubst {
				localSubst[k] = v
			}
			for i := range out.Assigns {
				// Record pure pre-rewrite binding resolved against earlier local temps so integer index/guard expressions never reference local temps.
				if out.Assigns[i].Var != "" && len(out.Assigns[i].TuplePat) == 0 {
					localSubst[out.Assigns[i].Var] = substIdentsInExpr(out.Assigns[i].Value, localSubst)
				}
				out.Assigns[i].Value = rewrite(out.Assigns[i].Value, guards, localSubst)
			}
			out.Result = rewrite(out.Result, guards, localSubst)
			return out
		}
		rewrite = func(e ast.Expr, guards []ast.Expr, localSubst map[string]ast.Expr) ast.Expr {
			switch e.Kind {
			case ast.ExprTuple:
				els := make([]ast.Expr, len(e.Tuple))
				for i, el := range e.Tuple {
					els[i] = rewrite(el, guards, localSubst)
				}
				e.Tuple = els
				return e
			case ast.ExprBlock:
				if e.BlockBody != nil {
					childSubst := make(map[string]ast.Expr, len(localSubst))
					for k, v := range localSubst {
						childSubst[k] = v
					}
					for _, bp := range e.BlockPars {
						delete(childSubst, bp)
					}
					nb := rewriteBody(*e.BlockBody, guards, childSubst)
					e.BlockBody = &nb
				}
				return e
			case ast.ExprSend:
				if e.SendKind == ast.SendValue && (e.EffectiveOp() == ast.OpIf || e.EffectiveOp() == ast.OpSelect) && len(e.Args) == 2 && e.Receiver != nil {
					cond := rewrite(*e.Receiver, guards, localSubst)
					guardCond := substIdentsInExpr(cond, localSubst)
					e.Receiver = &cond
					tArg := e.Args[0]
					if tArg.Kind == ast.ExprBlock && tArg.BlockBody != nil {
						tb := rewriteBody(*tArg.BlockBody, append(append([]ast.Expr(nil), guards...), guardCond), localSubst)
						tArg.BlockBody = &tb
					} else {
						tArg = rewrite(tArg, append(append([]ast.Expr(nil), guards...), guardCond), localSubst)
					}
					fArg := e.Args[1]
					notCond := g.prim(ast.OpNot, guardCond)
					if fArg.Kind == ast.ExprBlock && fArg.BlockBody != nil {
						fb := rewriteBody(*fArg.BlockBody, append(append([]ast.Expr(nil), guards...), notCond), localSubst)
						fArg.BlockBody = &fb
					} else {
						fArg = rewrite(fArg, append(append([]ast.Expr(nil), guards...), notCond), localSubst)
					}
					e.Args = []ast.Expr{tArg, fArg}
					return e
				}
				var recv ast.Expr
				if e.Receiver != nil {
					recv = rewrite(*e.Receiver, guards, localSubst)
					e.Receiver = &recv
				}
				args := make([]ast.Expr, len(e.Args))
				for i, a := range e.Args {
					args[i] = rewrite(a, guards, localSubst)
				}
				e.Args = args
				if e.SendKind == ast.SendValue && e.EffectiveOp() == ast.OpAt && len(e.Args) == 1 && e.Receiver != nil && e.Receiver.Kind == ast.ExprIdent {
					if bc, isActBuf := activeBufByVar[e.Receiver.Sym]; isActBuf {
						seq++
						tp := fmt.Sprintf("hat_%d", seq)
						extracted = append(extracted, hostExtractedBufAt{
							tempParam:  tp,
							bufID:      bc.BufID,
							elemShape:  DefaultConcreteShape(bc.ElemShape),
							idxExpr:    substIdentsInExpr(e.Args[0], localSubst),
							guardExprs: append([]ast.Expr(nil), guards...),
						})
						return astIdent(tp)
					}
				}
				return e
			}
			return e
		}
		var initGuards []ast.Expr
		if stmtGuardExpr != nil {
			initGuards = []ast.Expr{*stmtGuardExpr}
		}
		hostBody = rewriteBody(hostBody, initGuards, nil)
	}

	var pNames []string
	var pShapes []Shape
	var pAct []bool
	var inExprs []ast.Expr

	for i, hv := range st.HostInVars {
		pNames = append(pNames, hv)
		sh := DefaultConcreteShape(st.HostInShapes[i])
		pShapes = append(pShapes, sh)
		pAct = append(pAct, s.actHost[hv] && shapeHasFloat(sh))
		inExprs = append(inExprs, s.fwdHost[hv])
	}
	for _, bc := range st.HostBufCaps {
		pNames = append(pNames, bc.VarName)
		pShapes = append(pShapes, SymbolicArrayShape("N_cap", DefaultConcreteShape(bc.ElemShape)))
		pAct = append(pAct, false) // active `at:` reads were extracted into `extracted` above!
		inExprs = append(inExprs, s.fwdBuf[bc.BufID])
	}
	inSubst := map[string]ast.Expr{}
	for _, hv := range st.HostInVars {
		inSubst[hv] = s.fwdHost[hv]
	}
	for _, bc := range st.HostBufCaps {
		inSubst[bc.VarName] = s.fwdBuf[bc.BufID]
	}
	extractedIdxBound := make([]ast.Expr, len(extracted))
	extractedGuardBound := make([]*ast.Expr, len(extracted))
	for i, ex := range extracted {
		pNames = append(pNames, ex.tempParam)
		pShapes = append(pShapes, ex.elemShape)
		pAct = append(pAct, true)
		var guardBound *ast.Expr
		if len(ex.guardExprs) > 0 {
			gExpr := substIdentsInExpr(ex.guardExprs[0], inSubst)
			for _, ge := range ex.guardExprs[1:] {
				gExpr = g.prim(ast.OpSelect, gExpr, substIdentsInExpr(ge, inSubst), astBool(false))
			}
			gb := g.bind("hgrd", gExpr)
			guardBound = &gb
			extractedGuardBound[i] = guardBound
		}
		var idxBound ast.Expr
		var valExpr ast.Expr
		if guardBound != nil {
			idxBound = g.bind("hidx", g.prim(ast.OpIf, *guardBound,
				astBlock(nil, ast.Body{Result: substIdentsInExpr(ex.idxExpr, inSubst)}),
				astBlock(nil, ast.Body{Result: astInt(0)}),
			))
			zg := g.subGen()
			zPrimal, zErr := buildZeroExpr(zg, ex.elemShape, nil)
			if zErr != nil {
				return zErr
			}
			valExpr = g.prim(ast.OpIf, *guardBound,
				astBlock(nil, ast.Body{Result: g.prim(ast.OpAt, s.fwdBuf[ex.bufID], idxBound)}),
				astBlock(nil, zg.finish(zPrimal)),
			)
		} else {
			idxBound = g.bind("hidx", substIdentsInExpr(ex.idxExpr, inSubst))
			valExpr = g.prim(ast.OpAt, s.fwdBuf[ex.bufID], idxBound)
		}
		extractedIdxBound[i] = idxBound
		valBound := g.bind("hval", valExpr)
		inSubst[ex.tempParam] = valBound
		inExprs = append(inExprs, valBound)
	}

	lowerer := newANFLowerer(peRes.Corpus)
	fn, err := lowerer.lowerEntry(hostBody, false, Shape{}, false, pNames, pShapes, pAct, &retSh)
	if err != nil {
		return err
	}
	ad, err := diffANFFunc(fn)
	if err != nil {
		return err
	}
	_, tapes, err := ad.emitFwd(g, inExprs)
	if err != nil {
		return err
	}
	grads, err := ad.emitBwd(g, tapes, dOut, s.dimWit)
	if err != nil {
		return err
	}

	for i, hv := range st.HostInVars {
		if pAct[i] {
			contrib := grads[i]
			if stmtGuardExpr != nil && contrib.Kind != ast.ExprZeroCot {
				cotSh := CotShape(pShapes[i])
				zCot, zErr := buildZeroExpr(g, cotSh, s.dimWit)
				if zErr != nil {
					return zErr
				}
				contrib = g.bind("hcg", emitGatedSelectOrIfExpr(g, cotSh, *stmtGuardExpr, contrib, zCot))
			}
			s.addHostCot(hv, contrib)
		}
	}
	baseEx := len(st.HostInVars) + len(st.HostBufCaps)
	var activeBufOrder []string
	exIndicesByBuf := map[string][]int{}
	for i, ex := range extracted {
		if grads[baseEx+i].Kind == ast.ExprZeroCot {
			continue
		}
		if _, seen := exIndicesByBuf[ex.bufID]; !seen {
			activeBufOrder = append(activeBufOrder, ex.bufID)
		}
		exIndicesByBuf[ex.bufID] = append(exIndicesByBuf[ex.bufID], i)
	}
	for _, bid := range activeBufOrder {
		idxs := exIndicesByBuf[bid]
		cotElem := CotShape(extracted[idxs[0]].elemShape)
		sgZ := g.subGen()
		zEl, err := buildZeroExpr(sgZ, cotElem, nil)
		if err != nil {
			return err
		}
		zFinished := sgZ.finish(zEl)
		if len(zFinished.Assigns) > 0 {
			g.temps = append(g.temps, zFinished.Temps...)
			g.stmts = append(g.stmts, zFinished.Assigns...)
		}
		zBound := g.bind("zat", zFinished.Result)
		dAtBounds := make([]ast.Expr, len(idxs))
		for k, i := range idxs {
			da := g.bind("hd", grads[baseEx+i])
			if stmtGuardExpr != nil {
				da = g.bind("hag", emitGatedSelectOrIfExpr(g, cotElem, *stmtGuardExpr, da, zBound))
			}
			dAtBounds[k] = da
		}
		iotaExpr := g.prim(ast.OpIota, g.prim(ast.OpSize, s.fwdBuf[bid]))
		if shapeHasArray(cotElem) {
			for k, i := range idxs {
				pi := g.freshParam("ai")
				matchCond := g.prim(ast.OpEq, astIdent(pi), extractedIdxBound[i])
				if extractedGuardBound[i] != nil {
					matchCond = g.prim(ast.OpAnd, *extractedGuardBound[i], matchCond)
				}
				selResult := g.prim(ast.OpIf, matchCond,
					astBlock(nil, ast.Body{Result: dAtBounds[k]}),
					astBlock(nil, ast.Body{Result: zBound}),
				)
				oneHot := g.bind("dhat", g.matMap(iotaExpr,
					astBlock([]string{pi}, ast.Body{Result: selResult}),
				))
				s.cotBuf[bid] = append(s.cotBuf[bid], layBufCotContrib{srcBufExpr: oneHot})
			}
			continue
		}
		pi := g.freshParam("ai")
		cg := g.subGen()
		cur := zBound
		for k, i := range idxs {
			matchCond := cg.prim(ast.OpEq, astIdent(pi), extractedIdxBound[i])
			if extractedGuardBound[i] != nil {
				matchCond = cg.prim(ast.OpAnd, *extractedGuardBound[i], matchCond)
			}
			term := cg.prim(ast.OpSelect, matchCond, dAtBounds[k], zBound)
			if k == 0 {
				cur = cg.bind("hacc", term)
			} else {
				cur = cg.bind("hacc", buildAddCotExpr(cg, cotElem, cur, term))
			}
		}
		oneHot := g.bind("dhat", g.matMap(iotaExpr,
			astBlock([]string{pi}, cg.finish(cur)),
		))
		s.cotBuf[bid] = append(s.cotBuf[bid], layBufCotContrib{srcBufExpr: oneHot})
	}
	return nil
}

// --- Rule C: `LayStmtCollect` ---

func bodyUsesIdentWithAt(b ast.Body, varName string) bool {
	var walkExpr func(e ast.Expr) bool
	var walkBody func(body ast.Body) bool
	walkBody = func(body ast.Body) bool {
		for _, a := range body.Assigns {
			if walkExpr(a.Value) {
				return true
			}
		}
		return walkExpr(body.Result)
	}
	walkExpr = func(e ast.Expr) bool {
		switch e.Kind {
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				if walkExpr(el) {
					return true
				}
			}
		case ast.ExprBlock:
			if e.BlockBody != nil && walkBody(*e.BlockBody) {
				return true
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.EffectiveOp() == ast.OpAt && e.Receiver != nil &&
				e.Receiver.Kind == ast.ExprIdent && e.Receiver.Sym == varName {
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

func (s *layADScope) checkActiveCapturedBuffersInPly(body ast.Body, bufCaps []LayCapturedBuf, where string) error {
	dialect := corpusDialect(s.c)
	for _, bc := range bufCaps {
		if s.actBuf[bc.BufID] && shapeHasFloat(bc.ElemShape) && bodyUsesIdentWithAt(body, bc.VarName) {
			return fmt.Errorf("%s: differentiating per-thread indexed %q on active runtime float buffer %q requires %s (Phase 3) or marking the lookup table inactive via -active",
				where, ast.OpAt.Format(dialect), bc.VarName, ast.OpScatterAdd.Format(dialect))
		}
	}
	return nil
}

func (s *layADScope) hasActiveScatterBufCap(bufCaps []LayCapturedBuf) bool {
	if s.c == nil || s.c.Dialect != ast.DialectScala {
		return false
	}
	for _, bc := range bufCaps {
		if s.actBuf[bc.BufID] && shapeHasFloat(bc.ElemShape) {
			return true
		}
	}
	return false
}

// emitActiveBufCapScatters propagates reverse-mode cotangents into every active captured runtime buffer
// (`buf(i)` / `mat(i, j)` gathers inside a `.lay` closure) in O(N + M) work via deterministic `scatterAdd`.
func (s *layADScope) emitActiveBufCapScatters(
	g *astGen,
	ad *compiledAD,
	bufCaps []LayCapturedBuf,
	bufParamOffset int,
	srcExpr ast.Expr,
	emitGrads func(eg *astGen, elemExpr ast.Expr) ([]ast.Expr, error),
) error {
	if !s.hasActiveScatterBufCap(bufCaps) {
		return nil
	}
	for bci, bc := range bufCaps {
		if !s.actBuf[bc.BufID] || !shapeHasFloat(bc.ElemShape) {
			continue
		}
		pIdx := bufParamOffset + bci
		cotSh := CotShape(DefaultConcreteShape(bc.ElemShape))
		if cotSh.Kind == KindZeroCot {
			continue
		}
		pZ := g.freshParam("sz")
		sg := g.subGen()
		grads, err := emitGrads(sg, astIdent(pZ))
		if err != nil {
			return err
		}
		cnt := 0
		if pIdx < len(ad.ParamScatterCounts) {
			cnt = ad.ParamScatterCounts[pIdx]
		}
		if cnt == 0 {
			continue
		}
		guarded := pIdx < len(ad.ParamScatterGuarded) && ad.ParamScatterGuarded[pIdx]
		floatSh, needsFloatPack := floatOnlyCarrierShape(s.shapeMap, cotSh)
		scatterOut := grads[pIdx]
		if needsFloatPack {
			packPair := func(pe ast.Expr) ast.Expr {
				idxE, dE := sg.unpackPair(sg.bind("spp", pe))
				return astTuple2(idxE, packFloatLeavesOnlyExpr(sg, cotSh, dE))
			}
			if cnt == 1 {
				scatterOut = packPair(scatterOut)
			} else {
				arrB := sg.bind("spa", scatterOut)
				packedPairs := make([]ast.Expr, cnt)
				for k := 0; k < cnt; k++ {
					packedPairs[k] = packPair(sg.bind("spe", sg.prim(ast.OpAt, arrB, astInt(k))))
				}
				scatterOut = ast.MakePrimSend(sg.dialect, ast.OpArrLit, nil, packedPairs...)
			}
		}
		zEl, err := buildZeroExpr(g, floatSh, nil)
		if err != nil {
			return err
		}
		dimView, err := s.dimWitnessViewExpr(g, bc.Dim)
		if err != nil {
			return err
		}
		pZero := g.freshParam("zb")
		zBuf := g.bind("zsb", g.matMap(dimView, astBlock([]string{pZero}, ast.Body{Result: zEl})))
		scatterCall := g.prim(ast.OpScatterAdd, zBuf, srcExpr, astBlock([]string{pZ}, sg.finish(scatterOut)))
		var scattered ast.Expr
		if guarded {
			var sizeExpr ast.Expr
			if meta, ok := s.plan.Bufs[bc.BufID]; ok && meta.Is2D {
				sizeExpr = g.prim(ast.OpMul, g.prim(ast.OpRows, s.fwdBuf[bc.BufID]), g.prim(ast.OpCols, s.fwdBuf[bc.BufID]))
			} else {
				sizeExpr = g.prim(ast.OpSize, s.fwdBuf[bc.BufID])
			}
			hasElems := g.prim(ast.OpGt, sizeExpr, astInt(0))
			scattered = g.bind("dsc", g.prim(ast.OpIf, hasElems,
				astBlock(nil, ast.Body{Result: scatterCall}),
				astBlock(nil, ast.Body{Result: zBuf}),
			))
		} else {
			scattered = g.bind("dsc", scatterCall)
		}
		if needsFloatPack {
			px := g.freshParam("uf")
			ug := g.subGen()
			unpackedCot := unpackFloatLeavesToCotShapeExpr(ug, cotSh, astIdent(px))
			scattered = g.bind("dscu", g.matMap(scattered, astBlock([]string{px}, ug.finish(unpackedCot))))
		}
		s.cotBuf[bc.BufID] = append(s.cotBuf[bc.BufID], layBufCotContrib{srcBufExpr: scattered})
	}
	return nil
}

func (s *layADScope) lowerPlyBlockAD(
	body ast.Body,
	parNames []string,
	parShapes []Shape,
	parAct []bool,
	hostCaps []string,
	hostCapShapes []Shape,
	bufCaps []LayCapturedBuf,
	outShape Shape,
	where string,
) (*compiledAD, []int, []Shape, error) {
	isScala := s.c != nil && s.c.Dialect == ast.DialectScala
	if !isScala {
		if err := s.checkActiveCapturedBuffersInPly(body, bufCaps, where); err != nil {
			return nil, nil, nil, err
		}
	}
	var allNames []string
	var allShapes []Shape
	var allAct []bool
	allNames = append(allNames, parNames...)
	for _, sh := range parShapes {
		allShapes = append(allShapes, DefaultConcreteShape(sh))
	}
	allAct = append(allAct, parAct...)

	capSubst := make(map[string]ast.Expr, len(hostCaps)+len(bufCaps))
	var activeCapIndices []int
	var activeCapCotShapes []Shape
	for i, hc := range hostCaps {
		sh := DefaultConcreteShape(hostCapShapes[i])
		isAct := s.actHost[hc] && CotShape(sh).Kind != KindZeroCot
		if isAct {
			activeCapIndices = append(activeCapIndices, i)
			activeCapCotShapes = append(activeCapCotShapes, CotShape(sh))
		}
		canonName := fmt.Sprintf("_hcap_%04d", i)
		capSubst[layHostCapParam(hc)] = astIdent(canonName)
		allNames = append(allNames, canonName)
		allShapes = append(allShapes, sh)
		allAct = append(allAct, isAct)
	}
	bufStart := len(allNames)
	var scatterFlags []bool
	for i, bc := range bufCaps {
		sh := DefaultConcreteShape(bc.ElemShape)
		isSc := isScala && s.actBuf[bc.BufID] && CotShape(sh).Kind != KindZeroCot
		canonName := fmt.Sprintf("_capbuf_%04d", i)
		capSubst[bc.VarName] = astIdent(canonName)
		allNames = append(allNames, canonName)
		allShapes = append(allShapes, SymbolicArrayShape("N_cap", sh))
		allAct = append(allAct, isSc)
		scatterFlags = append(scatterFlags, isSc)
	}
	if len(capSubst) > 0 {
		body = substIdentsInBody(body, capSubst, parNames)
	}

	retConcrete := DefaultConcreteShape(outShape)
	lowerer := newANFLowerer(s.c)
	fn, err := lowerer.lowerEntry(body, false, Shape{}, false, allNames, allShapes, allAct, &retConcrete)
	if err != nil {
		return nil, nil, nil, err
	}
	for i, isSc := range scatterFlags {
		if isSc && bufStart+i < len(fn.Params) {
			fn.Params[bufStart+i].ScatterCap = true
		}
	}
	ad, err := diffANFFunc(fn)
	if err != nil {
		return nil, nil, nil, err
	}
	return ad, activeCapIndices, activeCapCotShapes, nil
}

func (s *layADScope) emitBwdCollect(g *astGen, st LayStmt) error {
	dOutBuf, hasCot, err := s.materializeBufCot(g, st.OutBufID)
	if err != nil || !hasCot {
		return err
	}

	parShapes := make([]Shape, len(st.Views))
	parAct := make([]bool, len(st.Views))
	var activeViewIdx []int
	for j, vw := range st.Views {
		sh := DefaultConcreteShape(vw.ElemShape)
		parShapes[j] = sh
		isAct := s.viewHasActiveLeaf(vw) && CotShape(sh).Kind != KindZeroCot
		parAct[j] = isAct
		if isAct {
			activeViewIdx = append(activeViewIdx, j)
		}
	}

	ad, activeCapIdx, activeCapCotShapes, err := s.lowerPlyBlockAD(
		st.PlyBody, st.BlockPars, parShapes, parAct, st.HostCaps, st.HostCapShapes, st.BufCaps, st.OutElemShape, ast.OpMap.Format(g.dialect),
	)
	if err != nil {
		return err
	}
	hasActiveBufCap := s.hasActiveScatterBufCap(st.BufCaps)
	if len(activeViewIdx) == 0 && len(activeCapIdx) == 0 && !hasActiveBufCap {
		return nil
	}

	needsPrimalViews := len(ad.TapeShapes) > 0
	var inViewExprs []ast.Expr
	if needsPrimalViews {
		for _, vw := range st.Views {
			inViewExprs = append(inViewExprs, layBufViewToExpr(g.dialect, vw, func(id string) string { return s.fwdIdent(id) }))
		}
	}
	inViewExprs = append(inViewExprs, dOutBuf)
	zippedIn := packViewsZipRight(g.dialect, inViewExprs)

	emitAllGrads := func(eg *astGen, zExpr ast.Expr) ([]ast.Expr, error) {
		parts := unpackExprTupleRight(eg, zExpr, len(inViewExprs))
		var dEl ast.Expr
		var tapes []ast.Expr
		if needsPrimalViews {
			var fwdIns []ast.Expr
			for j := range st.Views {
				fwdIns = append(fwdIns, parts[j])
			}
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
			dEl = parts[len(st.Views)]
		} else {
			dEl = parts[0]
		}
		return ad.emitBwd(eg, tapes, dEl, nil)
	}

	buildElemBwdExprs := func(eg *astGen, zExpr ast.Expr) ([]ast.Expr, []ast.Expr, error) {
		grads, err := emitAllGrads(eg, zExpr)
		if err != nil {
			return nil, nil, err
		}
		viewCots := make([]ast.Expr, len(activeViewIdx))
		for k, j := range activeViewIdx {
			viewCots[k] = grads[j]
		}
		capCots := make([]ast.Expr, len(activeCapIdx))
		for k, ci := range activeCapIdx {
			capCots[k] = grads[len(st.Views)+ci]
		}
		return viewCots, capCots, nil
	}

	// Case 1: Only captured host scalars / captured buffers are active:
	if len(activeViewIdx) == 0 {
		if len(activeCapIdx) > 0 {
			capsTupleSh := TupleShapeOrSingle(activeCapCotShapes)
			zInit, err := buildZeroExpr(g, capsTupleSh, nil)
			if err != nil {
				return err
			}
			pAcc := g.freshParam("cacc")
			pZ := g.freshParam("cz")
			sg := g.subGen()
			_, capCots, err := buildElemBwdExprs(sg, astIdent(pZ))
			if err != nil {
				return err
			}
			stepSum := buildAddCotExpr(sg, capsTupleSh, astIdent(pAcc), packExprTupleRight(capCots))
			reduced := g.bind("dcaps", g.layFold(zippedIn,
				zInit,
				astBlock([]string{pAcc, pZ}, sg.finish(stepSum)),
			))
			unpackedCaps := unpackExprTupleRight(g, reduced, len(activeCapIdx))
			for k, ci := range activeCapIdx {
				s.addHostCot(st.HostCaps[ci], unpackedCaps[k])
			}
		}
		return s.emitActiveBufCapScatters(g, ad, st.BufCaps, len(st.Views)+len(st.HostCaps), zippedIn, emitAllGrads)
	}

	// Case 2: Active views (with optional active host captures):
	pZ := g.freshParam("cz")
	sg := g.subGen()
	viewCots, capCots, err := buildElemBwdExprs(sg, astIdent(pZ))
	if err != nil {
		return err
	}
	var allSlotExprs []ast.Expr
	allSlotExprs = append(allSlotExprs, viewCots...)
	allSlotExprs = append(allSlotExprs, capCots...)
	totalSlots := len(allSlotExprs)

	bwdBuf := g.bind("dcol", g.matMap(zippedIn,
		astBlock([]string{pZ}, sg.finish(packExprTupleRight(allSlotExprs))),
	))

	for k, j := range activeViewIdx {
		slotIdx := k
		var proj func(eg *astGen, el ast.Expr) ast.Expr
		if totalSlots > 1 {
			proj = func(eg *astGen, el ast.Expr) ast.Expr {
				return unpackExprTupleSlotRight(eg, el, totalSlots, slotIdx)
			}
		}
		s.propagateViewCot(g, st.Views[j], bwdBuf, proj, nil)
	}

	if len(activeCapIdx) > 0 {
		capsTupleSh := TupleShapeOrSingle(activeCapCotShapes)
		zInit, err := buildZeroExpr(g, capsTupleSh, nil)
		if err != nil {
			return err
		}
		pAcc := g.freshParam("cacc")
		pEl := g.freshParam("cel")
		rg := g.subGen()
		capPartExprs := make([]ast.Expr, len(activeCapIdx))
		for k := range activeCapIdx {
			slotIdx := len(activeViewIdx) + k
			capPartExprs[k] = unpackExprTupleSlotRight(rg, astIdent(pEl), totalSlots, slotIdx)
		}
		stepSum := buildAddCotExpr(rg, capsTupleSh, astIdent(pAcc), packExprTupleRight(capPartExprs))
		reduced := g.bind("dcaps", g.layFold(bwdBuf,
			zInit,
			astBlock([]string{pAcc, pEl}, rg.finish(stepSum)),
		))
		unpackedCaps := unpackExprTupleRight(g, reduced, len(activeCapIdx))
		for k, ci := range activeCapIdx {
			s.addHostCot(st.HostCaps[ci], unpackedCaps[k])
		}
	}
	return s.emitActiveBufCapScatters(g, ad, st.BufCaps, len(st.Views)+len(st.HostCaps), zippedIn, emitAllGrads)
}

// --- Rule D: `LayStmtInject` (additive & `max`/`min` selection) ---

func (s *layADScope) emitBwdInject(g *astGen, st LayStmt) error {
	dOut, hasCot, err := s.materializeHostCot(g, st.OutHostVar)
	if err != nil || !hasCot {
		return err
	}
	foldLabel := ast.OpFoldLeft.Format(g.dialect)
	fp := st.FoldPlan
	view := st.Views[0]
	elemSh := DefaultConcreteShape(view.ElemShape)
	viewAct := s.viewHasActiveLeaf(view) && CotShape(elemSh).Kind != KindZeroCot

	if s.c == nil || s.c.Dialect != ast.DialectScala {
		if err := s.checkActiveCapturedBuffersInPly(st.PlyBody, st.BufCaps, foldLabel); err != nil {
			return err
		}
	}

	if !fp.HasSelection {
		// Pure identity-additive / noop fold (`out = init + sum_i delta(view[i], caps)`):
		if s.actHost[st.InitHostVar] {
			s.addHostCot(st.InitHostVar, dOut)
		}
		// Build `delta(elem, caps)` of shape `st.AccShape` from `fp.Rules`:
		leafExprs := make([]ast.Expr, len(fp.Rules))
		anyAddFloat := false
		for k, r := range fp.Rules {
			if r.Op == LayFoldAdd && IsFloatKind(r.LeafKind) {
				leafExprs[k] = r.Expr
				anyAddFloat = true
			} else {
				leafExprs[k] = assocScalarZeroExpr(g.dialect, r.LeafKind)
			}
		}
		if !anyAddFloat {
			return nil
		}
		off := 0
		deltaExpr := unflattenScalarExprsToShape(g.dialect, leafExprs, &off, DefaultConcreteShape(st.AccShape))
		ad, activeCapIdx, activeCapCotShapes, err := s.lowerPlyBlockAD(
			ast.Body{Result: deltaExpr},
			[]string{fp.ElemParam},
			[]Shape{elemSh},
			[]bool{viewAct},
			st.HostCaps,
			st.HostCapShapes,
			st.BufCaps,
			st.AccShape,
			foldLabel,
		)
		if err != nil {
			return err
		}
		hasActiveBufCap := s.hasActiveScatterBufCap(st.BufCaps)
		if !viewAct && len(activeCapIdx) == 0 && !hasActiveBufCap {
			return nil
		}

		needsPrimalView := len(ad.TapeShapes) > 0
		var mapSrcExpr ast.Expr
		if needsPrimalView {
			mapSrcExpr = layBufViewToExpr(g.dialect, view, func(id string) string { return s.fwdIdent(id) })
		} else {
			mapSrcExpr, err = s.dimWitnessViewExpr(g, view.Dim)
			if err != nil {
				return err
			}
		}

		emitAllDeltaGrads := func(eg *astGen, elVar ast.Expr) ([]ast.Expr, error) {
			var tapes []ast.Expr
			if needsPrimalView {
				fwdIns := []ast.Expr{elVar}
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
			return ad.emitBwd(eg, tapes, dOut, nil)
		}

		buildDeltaBwd := func(eg *astGen, elVar ast.Expr) (ast.Expr, []ast.Expr, error) {
			grads, err := emitAllDeltaGrads(eg, elVar)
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
				pAcc := g.freshParam("iacc")
				pEl := g.freshParam("iel")
				sg := g.subGen()
				_, capCots, err := buildDeltaBwd(sg, astIdent(pEl))
				if err != nil {
					return err
				}
				stepSum := buildAddCotExpr(sg, capsTupleSh, astIdent(pAcc), packExprTupleRight(capCots))
				reduced := g.bind("dcaps", g.layFold(mapSrcExpr,
					zInit,
					astBlock([]string{pAcc, pEl}, sg.finish(stepSum)),
				))
				unpacked := unpackExprTupleRight(g, reduced, len(activeCapIdx))
				for k, ci := range activeCapIdx {
					s.addHostCot(st.HostCaps[ci], unpacked[k])
				}
			}
			return s.emitActiveBufCapScatters(g, ad, st.BufCaps, 1+len(st.HostCaps), mapSrcExpr, emitAllDeltaGrads)
		}

		pEl := g.freshParam("iel")
		sg := g.subGen()
		vCot, capCots, err := buildDeltaBwd(sg, astIdent(pEl))
		if err != nil {
			return err
		}
		var allSlots []ast.Expr
		allSlots = append(allSlots, vCot)
		allSlots = append(allSlots, capCots...)
		totalSlots := len(allSlots)
		bwdBuf := g.bind("dinj", g.matMap(mapSrcExpr,
			astBlock([]string{pEl}, sg.finish(packExprTupleRight(allSlots))),
		))
		var vProj func(eg *astGen, el ast.Expr) ast.Expr
		if totalSlots > 1 {
			vProj = func(eg *astGen, el ast.Expr) ast.Expr {
				return unpackExprTupleSlotRight(eg, el, totalSlots, 0)
			}
		}
		s.propagateViewCot(g, view, bwdBuf, vProj, nil)
		if len(activeCapIdx) > 0 {
			capsTupleSh := TupleShapeOrSingle(activeCapCotShapes)
			zInit, err := buildZeroExpr(g, capsTupleSh, nil)
			if err != nil {
				return err
			}
			pAcc := g.freshParam("cacc")
			pQ := g.freshParam("cq")
			rg := g.subGen()
			capParts := make([]ast.Expr, len(activeCapIdx))
			for k := range activeCapIdx {
				capParts[k] = unpackExprTupleSlotRight(rg, astIdent(pQ), totalSlots, 1+k)
			}
			stepSum := buildAddCotExpr(rg, capsTupleSh, astIdent(pAcc), packExprTupleRight(capParts))
			reduced := g.bind("dcaps", g.layFold(bwdBuf,
				zInit,
				astBlock([]string{pAcc, pQ}, rg.finish(stepSum)),
			))
			unpacked := unpackExprTupleRight(g, reduced, len(activeCapIdx))
			for k, ci := range activeCapIdx {
				s.addHostCot(st.HostCaps[ci], unpacked[k])
			}
		}
		return s.emitActiveBufCapScatters(g, ad, st.BufCaps, 1+len(st.HostCaps), mapSrcExpr, emitAllDeltaGrads)
	}

	// Selection fold (`fp.HasSelection == true`, e.g. `max`, `min`, `{ min. max }`, argmax payload):
	accConcrete := DefaultConcreteShape(st.AccShape)
	dOutLeaves := flattenExprToScalarLeaves(g, dOut, accConcrete)
	initLeaves := flattenExprToScalarLeaves(g, s.fwdHost[st.InitHostVar], accConcrete)
	viewExpr := layBufViewToExpr(g.dialect, view, func(id string) string { return s.fwdIdent(id) })
	iotaExpr := g.prim(ast.OpIota, g.prim(ast.OpSize, viewExpr))
	zipViewIdx := packViewsZip2(g.dialect, viewExpr, iotaExpr)
	capSubst := buildPlyCaptureSubst(st.HostCaps, st.BufCaps, func(id string) string { return s.fwdIdent(id) })

	// For each distinct controlling `KeyLeaf`, run a verified-associative `{ bestKey. winIdx }` fold
	// finding `winIdx` (`-1` if `init` won, or lowest winning index `0 <= i < N`)!
	winIdxByKey := map[int]ast.Expr{}
	for _, r := range fp.Rules {
		if (r.Op != LayFoldSelectMax && r.Op != LayFoldSelectMin) || !IsFloatKind(r.LeafKind) {
			continue
		}
		if _, done := winIdxByKey[r.KeyLeaf]; done {
			continue
		}
		kr := fp.Rules[r.KeyLeaf]
		initKey := initLeaves[r.KeyLeaf]
		pAcc := g.freshParam("sacc")
		pPair := g.freshParam("spair")
		sg := g.subGen()
		bestK, bestI := sg.unpackPair(astIdent(pAcc))
		elE, idxE := sg.unpackPair(astIdent(pPair))
		elSubst := map[string]ast.Expr{}
		for k, v := range capSubst {
			elSubst[k] = v
		}
		elSubst[fp.ElemParam] = elE
		candKey := substIdentsInExpr(kr.Expr, elSubst)
		cmpOp := ast.OpGt
		if kr.Op == LayFoldSelectMin {
			cmpOp = ast.OpLt
		}
		if kr.TieHigh {
			if cmpOp == ast.OpGt {
				cmpOp = ast.OpGe
			} else {
				cmpOp = ast.OpLe
			}
		}
		selStep := sg.prim(ast.OpSelect, sg.prim(cmpOp, candKey, bestK),
			astTuple2(candKey, idxE),
			astTuple2(bestK, bestI),
		)
		if kr.HasFilter {
			filt := substIdentsInExpr(kr.FilterExpr, elSubst)
			selStep = sg.prim(ast.OpIf, filt,
				astBlock(nil, ast.Body{Result: selStep}),
				astBlock(nil, ast.Body{Result: astTuple2(bestK, bestI)}),
			)
		}
		winPair := g.bind("winp", g.layFold(zipViewIdx,
			astTuple2(initKey, astInt(-1)),
			astBlock([]string{pAcc, pPair}, sg.finish(selStep)),
		))
		_, winIdx := g.unpackPair(winPair)
		winIdxByKey[r.KeyLeaf] = winIdx
	}

	// 1. `dInit`: each leaf `k` gets `dOut_k` on `LayFoldAdd`/`LayFoldNoop`, or `(winIdx < 0) ? dOut_k : 0.0` on selection!
	if s.actHost[st.InitHostVar] && shapeHasFloat(accConcrete) {
		dInitLeaves := make([]ast.Expr, len(fp.Rules))
		for k, r := range fp.Rules {
			if !IsFloatKind(r.LeafKind) {
				dInitLeaves[k] = assocScalarZeroExpr(g.dialect, r.LeafKind)
				continue
			}
			switch r.Op {
			case LayFoldAdd, LayFoldNoop:
				dInitLeaves[k] = dOutLeaves[k]
			case LayFoldSelectMax, LayFoldSelectMin:
				wIdx := winIdxByKey[r.KeyLeaf]
				dInitLeaves[k] = g.prim(ast.OpSelect, g.prim(ast.OpLt, wIdx, astInt(0)),
					dOutLeaves[k],
					assocScalarZeroExpr(g.dialect, r.LeafKind),
				)
			default:
				dInitLeaves[k] = assocScalarZeroExpr(g.dialect, r.LeafKind)
			}
		}
		off := 0
		s.addHostCot(st.InitHostVar, unflattenScalarExprsToShape(g.dialect, dInitLeaves, &off, accConcrete))
	}

	// 2. Per-element VJP over `{ view. (view size) iota }` where element `(el, idx)` receives per-leaf
	// cotangent `dLeaf_k = dOut_k` (for `LayFoldAdd`) or `(idx == winIdx) ? dOut_k : 0.0` (for selection)!
	var selKeyLeaves []int
	for keyLeaf := range winIdxByKey {
		selKeyLeaves = append(selKeyLeaves, keyLeaf)
	}
	sort.Ints(selKeyLeaves)
	wonParamByKey := make(map[int]string, len(selKeyLeaves))
	var wonParams []string
	for _, keyLeaf := range selKeyLeaves {
		wp := g.freshParam("swon")
		wonParamByKey[keyLeaf] = wp
		wonParams = append(wonParams, wp)
	}

	candLeafExprs := make([]ast.Expr, len(fp.Rules))
	anyElemFloat := false
	for k, r := range fp.Rules {
		if IsFloatKind(r.LeafKind) && (r.Op == LayFoldAdd || r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin) {
			candExpr := r.Expr
			if r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin {
				if r.HasFilter {
					candExpr = g.prim(ast.OpIf, r.FilterExpr,
						astBlock(nil, ast.Body{Result: candExpr}),
						astBlock(nil, ast.Body{Result: assocScalarZeroExpr(g.dialect, r.LeafKind)}),
					)
				}
				if wp, ok := wonParamByKey[r.KeyLeaf]; ok {
					candExpr = g.prim(ast.OpIf, astIdent(wp),
						astBlock(nil, ast.Body{Result: candExpr}),
						astBlock(nil, ast.Body{Result: assocScalarZeroExpr(g.dialect, r.LeafKind)}),
					)
				}
			}
			candLeafExprs[k] = candExpr
			anyElemFloat = true
		} else {
			candLeafExprs[k] = assocScalarZeroExpr(g.dialect, r.LeafKind)
		}
	}
	if !anyElemFloat {
		return nil
	}
	off := 0
	candTupleExpr := unflattenScalarExprsToShape(g.dialect, candLeafExprs, &off, accConcrete)
	adParamNames := append([]string{fp.ElemParam}, wonParams...)
	adParamShapes := make([]Shape, 0, 1+len(wonParams))
	adParamShapes = append(adParamShapes, elemSh)
	adParamAct := make([]bool, 0, 1+len(wonParams))
	adParamAct = append(adParamAct, viewAct)
	for range wonParams {
		adParamShapes = append(adParamShapes, ScalarShape(KindBool))
		adParamAct = append(adParamAct, false)
	}
	ad, activeCapIdx, activeCapCotShapes, err := s.lowerPlyBlockAD(
		ast.Body{Result: candTupleExpr},
		adParamNames,
		adParamShapes,
		adParamAct,
		st.HostCaps,
		st.HostCapShapes,
		st.BufCaps,
		accConcrete,
		foldLabel,
	)
	if err != nil {
		return err
	}
	hasActiveBufCap := s.hasActiveScatterBufCap(st.BufCaps)
	if !viewAct && len(activeCapIdx) == 0 && !hasActiveBufCap {
		return nil
	}

	emitSelGrads := func(eg *astGen, pairExpr ast.Expr) ([]ast.Expr, error) {
		elE, idxE := eg.unpackPair(pairExpr)
		elemDOutLeaves := make([]ast.Expr, len(fp.Rules))
		for k, r := range fp.Rules {
			if !IsFloatKind(r.LeafKind) {
				elemDOutLeaves[k] = assocScalarZeroExpr(eg.dialect, r.LeafKind)
				continue
			}
			switch r.Op {
			case LayFoldAdd:
				elemDOutLeaves[k] = dOutLeaves[k]
			case LayFoldSelectMax, LayFoldSelectMin:
				wIdx := winIdxByKey[r.KeyLeaf]
				elemDOutLeaves[k] = eg.prim(ast.OpSelect, eg.prim(ast.OpEq, idxE, wIdx),
					dOutLeaves[k],
					assocScalarZeroExpr(eg.dialect, r.LeafKind),
				)
			default:
				elemDOutLeaves[k] = assocScalarZeroExpr(eg.dialect, r.LeafKind)
			}
		}
		offD := 0
		elemDOut := eg.bind("edout", unflattenScalarExprsToShape(eg.dialect, elemDOutLeaves, &offD, accConcrete))

		fwdIns := []ast.Expr{elE}
		for _, keyLeaf := range selKeyLeaves {
			fwdIns = append(fwdIns, eg.prim(ast.OpEq, idxE, winIdxByKey[keyLeaf]))
		}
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
		return ad.emitBwd(eg, tapes, elemDOut, nil)
	}
	capGradOffset := 1 + len(wonParams)

	if !viewAct {
		if len(activeCapIdx) > 0 {
			pPair := g.freshParam("spair")
			sg := g.subGen()
			grads, err := emitSelGrads(sg, astIdent(pPair))
			if err != nil {
				return err
			}
			capsTupleSh := TupleShapeOrSingle(activeCapCotShapes)
			zInit, err := buildZeroExpr(g, capsTupleSh, nil)
			if err != nil {
				return err
			}
			capCots := make([]ast.Expr, len(activeCapIdx))
			for k, ci := range activeCapIdx {
				capCots[k] = grads[capGradOffset+ci]
			}
			bwdCapsBuf := g.bind("dscap", g.matMap(zipViewIdx,
				astBlock([]string{pPair}, sg.finish(packExprTupleRight(capCots))),
			))
			pA := g.freshParam("ca")
			pE := g.freshParam("ce")
			rg := g.subGen()
			reduced := g.bind("dcaps", g.layFold(bwdCapsBuf,
				zInit,
				astBlock([]string{pA, pE}, rg.finish(buildAddCotExpr(rg, capsTupleSh, astIdent(pA), astIdent(pE)))),
			))
			unpacked := unpackExprTupleRight(g, reduced, len(activeCapIdx))
			for k, ci := range activeCapIdx {
				s.addHostCot(st.HostCaps[ci], unpacked[k])
			}
		}
		return s.emitActiveBufCapScatters(g, ad, st.BufCaps, capGradOffset+len(st.HostCaps), zipViewIdx, emitSelGrads)
	}

	pPair := g.freshParam("spair")
	sg := g.subGen()
	grads, err := emitSelGrads(sg, astIdent(pPair))
	if err != nil {
		return err
	}
	var allSlots []ast.Expr
	allSlots = append(allSlots, grads[0])
	for _, ci := range activeCapIdx {
		allSlots = append(allSlots, grads[capGradOffset+ci])
	}
	totalSlots := len(allSlots)
	bwdBuf := g.bind("dsel", g.matMap(zipViewIdx,
		astBlock([]string{pPair}, sg.finish(packExprTupleRight(allSlots))),
	))
	var vProj func(eg *astGen, el ast.Expr) ast.Expr
	if totalSlots > 1 {
		vProj = func(eg *astGen, el ast.Expr) ast.Expr {
			return unpackExprTupleSlotRight(eg, el, totalSlots, 0)
		}
	}
	s.propagateViewCot(g, view, bwdBuf, vProj, nil)
	if len(activeCapIdx) > 0 {
		capsTupleSh := TupleShapeOrSingle(activeCapCotShapes)
		zInit, err := buildZeroExpr(g, capsTupleSh, nil)
		if err != nil {
			return err
		}
		pA := g.freshParam("ca")
		pQ := g.freshParam("cq")
		rg := g.subGen()
		capParts := make([]ast.Expr, len(activeCapIdx))
		for k := range activeCapIdx {
			capParts[k] = unpackExprTupleSlotRight(rg, astIdent(pQ), totalSlots, 1+k)
		}
		reduced := g.bind("dcaps", g.layFold(bwdBuf,
			zInit,
			astBlock([]string{pA, pQ}, rg.finish(buildAddCotExpr(rg, capsTupleSh, astIdent(pA), packExprTupleRight(capParts)))),
		))
		unpacked := unpackExprTupleRight(g, reduced, len(activeCapIdx))
		for k, ci := range activeCapIdx {
			s.addHostCot(st.HostCaps[ci], unpacked[k])
		}
	}
	return s.emitActiveBufCapScatters(g, ad, st.BufCaps, capGradOffset+len(st.HostCaps), zipViewIdx, emitSelGrads)
}

// --- Rule E: `LayStmtReduce2D` (Transposed Zero-Atomic 2D Adjoint) ---

func (s *layADScope) emitBwdReduce2D(g *astGen, st LayStmt) error {
	dOutBuf, hasCot, err := s.materializeBufCot(g, st.OutBufID)
	if err != nil || !hasCot {
		return err
	}
	accSh := DefaultConcreteShape(st.AccShape)
	accCotSh := CotShape(accSh)
	if accCotSh.Kind == KindZeroCot {
		return nil
	}

	// 1. `dInit = sum_{m=0}^{M-1} dOut[m]` via 1D fold:
	if s.actHost[st.InitHostVar] && accCotSh.Kind != KindZeroCot {
		zAcc, err := buildZeroExpr(g, accCotSh, nil)
		if err != nil {
			return err
		}
		pA := g.freshParam("ra")
		pY := g.freshParam("ry")
		rg := g.subGen()
		dInit := g.bind("drinit", g.layFold(dOutBuf,
			zAcc,
			astBlock([]string{pA, pY}, rg.finish(buildAddCotExpr(rg, accCotSh, astIdent(pA), astIdent(pY)))),
		))
		s.addHostCot(st.InitHostVar, dInit)
	}

	outerSh := DefaultConcreteShape(st.OuterView.ElemShape)
	innerSh := DefaultConcreteShape(st.InnerView.ElemShape)
	outerAct := s.viewHasActiveLeaf(st.OuterView) && CotShape(outerSh).Kind != KindZeroCot
	innerAct := s.viewHasActiveLeaf(st.InnerView) && CotShape(innerSh).Kind != KindZeroCot

	ad, activeCapIdx, activeCapCotShapes, err := s.lowerPlyBlockAD(
		st.PlyBody,
		st.BlockPars,
		[]Shape{outerSh, innerSh},
		[]bool{outerAct, innerAct},
		st.HostCaps,
		st.HostCapShapes,
		st.BufCaps,
		accSh,
		ast.OpReduce2D.Format(g.dialect),
	)
	if err != nil {
		return err
	}

	outerViewExpr := layBufViewToExpr(g.dialect, st.OuterView, func(id string) string { return s.fwdIdent(id) })
	innerViewExpr := layBufViewToExpr(g.dialect, st.InnerView, func(id string) string { return s.fwdIdent(id) })
	outerAndDOut := packViewsZip2(g.dialect, outerViewExpr, dOutBuf)

	// 2. `dOuter` (`M` rows) & `dCaps` via 2D reduction:
	if outerAct || len(activeCapIdx) > 0 {
		var rowShapes []Shape
		if outerAct {
			rowShapes = append(rowShapes, CotShape(outerSh))
		}
		rowShapes = append(rowShapes, activeCapCotShapes...)
		fullRowCotSh := TupleShapeOrSingle(rowShapes)
		floatAccSh, needsFloatPack := floatOnlyCarrierShape(s.shapeMap, fullRowCotSh)
		zFloatInit, err := buildZeroExpr(g, floatAccSh, nil)
		if err != nil {
			return err
		}

		pMPair := g.freshParam("mp")
		pPEl := g.freshParam("pel")
		sg := g.subGen()
		mEl, dyEl := sg.unpackPair(astIdent(pMPair))
		fwdIns := []ast.Expr{mEl, astIdent(pPEl)}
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
		if outerAct {
			outParts = append(outParts, grads[0])
		}
		for _, ci := range activeCapIdx {
			outParts = append(outParts, grads[2+ci])
		}
		packedOut := packExprTupleRight(outParts)
		if needsFloatPack {
			packedOut = packFloatLeavesOnlyExpr(sg, fullRowCotSh, packedOut)
		}

		rowBuf := g.bind("drout", g.prim(ast.OpReduce2D, outerAndDOut,
			innerViewExpr,
			zFloatInit,
			astBlock([]string{pMPair, pPEl}, sg.finish(packedOut)),
		))

		if needsFloatPack {
			px := g.freshParam("uf")
			ug := g.subGen()
			unpackedCot := unpackFloatLeavesToCotShapeExpr(ug, fullRowCotSh, astIdent(px))
			rowBuf = g.bind("droutc", g.matMap(rowBuf,
				astBlock([]string{px}, ug.finish(unpackedCot)),
			))
		}

		totalSlots := len(rowShapes)
		if outerAct {
			var oProj func(eg *astGen, el ast.Expr) ast.Expr
			if totalSlots > 1 {
				oProj = func(eg *astGen, el ast.Expr) ast.Expr {
					return unpackExprTupleSlotRight(eg, el, totalSlots, 0)
				}
			}
			s.propagateViewCot(g, st.OuterView, rowBuf, oProj, nil)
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
			if outerAct {
				startSlot = 1
			}
			capParts := make([]ast.Expr, len(activeCapIdx))
			for k := range activeCapIdx {
				capParts[k] = unpackExprTupleSlotRight(rg, astIdent(pR), totalSlots, startSlot+k)
			}
			reduced := g.bind("drcaps", g.layFold(rowBuf,
				zCaps,
				astBlock([]string{pA, pR}, rg.finish(buildAddCotExpr(rg, capsTupleSh, astIdent(pA), packExprTupleRight(capParts)))),
			))
			unpacked := unpackExprTupleRight(g, reduced, len(activeCapIdx))
			for k, ci := range activeCapIdx {
				s.addHostCot(st.HostCaps[ci], unpacked[k])
			}
		}
	}

	// 3. `dInner` (`P` elements) via TRANSPOSED 2D reduction (`0` atomics!):
	if innerAct {
		innerCotSh := CotShape(innerSh)
		floatInnerSh, needsFloatPack := floatOnlyCarrierShape(s.shapeMap, innerCotSh)
		zFloatInit, err := buildZeroExpr(g, floatInnerSh, nil)
		if err != nil {
			return err
		}

		pPEl := g.freshParam("pel")
		pMPair := g.freshParam("mp")
		sg := g.subGen()
		mEl, dyEl := sg.unpackPair(astIdent(pMPair))
		fwdIns := []ast.Expr{mEl, astIdent(pPEl)}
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
		dPExpr := grads[1]
		if needsFloatPack {
			dPExpr = packFloatLeavesOnlyExpr(sg, innerCotSh, dPExpr)
		}

		dInnerBuf := g.bind("drin", g.prim(ast.OpReduce2D, innerViewExpr,
			outerAndDOut,
			zFloatInit,
			astBlock([]string{pPEl, pMPair}, sg.finish(dPExpr)),
		))
		if needsFloatPack {
			px := g.freshParam("uf")
			ug := g.subGen()
			unpackedCot := unpackFloatLeavesToCotShapeExpr(ug, innerCotSh, astIdent(px))
			dInnerBuf = g.bind("drinc", g.matMap(dInnerBuf,
				astBlock([]string{px}, ug.finish(unpackedCot)),
			))
		}
		s.propagateViewCot(g, st.InnerView, dInnerBuf, nil, nil)
	}
	if s.hasActiveScatterBufCap(st.BufCaps) {
		pOut := g.freshParam("ro")
		outerMat := g.bind("r2om", g.matMap(outerViewExpr, astBlock([]string{pOut}, ast.Body{Result: astIdent(pOut)})))
		pIn := g.freshParam("ri")
		innerMat := g.bind("r2im", g.matMap(innerViewExpr, astBlock([]string{pIn}, ast.Body{Result: astIdent(pIn)})))
		pLen := g.bind("r2pl", g.prim(ast.OpSize, innerMat))
		mLen := g.bind("r2ml", g.prim(ast.OpSize, outerMat))
		flatRange := g.prim(ast.OpIota, g.prim(ast.OpMul, mLen, pLen))
		if err := s.emitActiveBufCapScatters(g, ad, st.BufCaps, 2+len(st.HostCaps), flatRange, func(eg *astGen, flatIdx ast.Expr) ([]ast.Expr, error) {
			rIdx := eg.bind("r2r", eg.prim(ast.OpDiv, flatIdx, pLen))
			cIdx := eg.bind("r2c", eg.prim(ast.OpMod, flatIdx, pLen))
			mEl := eg.bind("r2me", eg.prim(ast.OpAt, outerMat, rIdx))
			pEl := eg.bind("r2pe", eg.prim(ast.OpAt, innerMat, cIdx))
			dyEl := eg.bind("r2dy", eg.prim(ast.OpAt, dOutBuf, rIdx))
			fwdIns := []ast.Expr{mEl, pEl}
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

// --- Rule F: `LayStmtIf` (`cond ifTrue: [ thenBwd ] ifFalse: [ elseBwd ]`) ---

func collectDefinedIDsInStmts(stmts []LayStmt) (hosts map[string]bool, bufs map[string]bool) {
	hosts = map[string]bool{}
	bufs = map[string]bool{}
	var walk func(list []LayStmt)
	walk = func(list []LayStmt) {
		for _, st := range list {
			switch st.Kind {
			case LayStmtHost, LayStmtInject:
				hosts[st.OutHostVar] = true
			case LayStmtMatView, LayStmtCollect, LayStmtReduce2D:
				bufs[st.OutBufID] = true
			case LayStmtIf:
				th, tb := collectDefinedIDsInStmts(st.ThenStmts)
				eh, eb := collectDefinedIDsInStmts(st.ElseStmts)
				for k := range th {
					hosts[k] = true
				}
				for k := range eh {
					hosts[k] = true
				}
				for k := range tb {
					bufs[k] = true
				}
				for k := range eb {
					bufs[k] = true
				}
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

func (s *layADScope) cloneEmptyCotScope() *layADScope {
	fh := make(map[string]ast.Expr, len(s.fwdHost))
	for k, v := range s.fwdHost {
		fh[k] = v
	}
	fb := make(map[string]ast.Expr, len(s.fwdBuf))
	for k, v := range s.fwdBuf {
		fb[k] = v
	}
	return &layADScope{
		c:         s.c,
		shapeMap:  s.shapeMap,
		plan:      s.plan,
		actHost:   s.actHost,
		actBuf:    s.actBuf,
		fwdHost:   fh,
		fwdBuf:    fb,
		dimWit:    s.dimWit,
		dimLenExp: s.dimLenExp,
		cotHost:   map[string][]ast.Expr{},
		cotBuf:    map[string][]layBufCotContrib{},
	}
}

func (s *layADScope) emitBwdIf(g *astGen, st LayStmt) error {
	// Materialize cotangents of `st.BranchSlots`:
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
	thenLocalH, thenLocalB := collectDefinedIDsInStmts(st.ThenStmts)
	elseLocalH, elseLocalB := collectDefinedIDsInStmts(st.ElseStmts)

	// Differentiate `ThenStmts` inside `gThen`:
	gThen := g.subGen()
	if err := emitLayStmtsPrimal(gThen, st.ThenStmts, ssaName); err != nil {
		return err
	}
	thenScope := s.cloneEmptyCotScope()
	for _, ao := range activeOuts {
		if ao.slot.IsBuf {
			if thenScope.actBuf[ao.slot.ThenID] {
				thenScope.cotBuf[ao.slot.ThenID] = append(thenScope.cotBuf[ao.slot.ThenID], layBufCotContrib{srcBufExpr: ao.cotExpr})
			}
		} else {
			thenScope.addHostCot(ao.slot.ThenID, ao.cotExpr)
		}
	}
	if err := thenScope.emitBackwardStmts(gThen, st.ThenStmts); err != nil {
		return err
	}

	// Differentiate `ElseStmts` inside `gElse`:
	gElse := g.subGen()
	if err := emitLayStmtsPrimal(gElse, st.ElseStmts, ssaName); err != nil {
		return err
	}
	elseScope := s.cloneEmptyCotScope()
	for _, ao := range activeOuts {
		if ao.slot.IsBuf {
			if elseScope.actBuf[ao.slot.ElseID] {
				elseScope.cotBuf[ao.slot.ElseID] = append(elseScope.cotBuf[ao.slot.ElseID], layBufCotContrib{srcBufExpr: ao.cotExpr})
			}
		} else {
			elseScope.addHostCot(ao.slot.ElseID, ao.cotExpr)
		}
	}
	if err := elseScope.emitBackwardStmts(gElse, st.ElseStmts); err != nil {
		return err
	}

	// Collect ordered union of outer (non-branch-local) SSA targets touched by `thenScope` or `elseScope`:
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
	// Sort host targets by ID for deterministic generated code!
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

func (s *layADScope) fwdIdent(id string) string {
	if e, ok := s.fwdHost[id]; ok && e.Kind == ast.ExprIdent {
		return e.Sym
	}
	if e, ok := s.fwdBuf[id]; ok && e.Kind == ast.ExprIdent {
		return e.Sym
	}
	return "ssa_" + id
}

// =============================================================================
// Tuple / Leaf Packing & AST Substitution Utilities
// =============================================================================

func TupleShapeOrSingle(shapes []Shape) Shape {
	if len(shapes) == 0 {
		return ScalarShape(KindZeroCot)
	}
	if len(shapes) == 1 {
		return shapes[0]
	}
	cur := shapes[len(shapes)-1]
	for i := len(shapes) - 2; i >= 0; i-- {
		cur = PairShape(shapes[i], cur)
		cur.TupleArity = 2
	}
	return cur
}

func packExprTupleRight(exprs []ast.Expr) ast.Expr {
	if len(exprs) == 0 {
		return astZeroCot()
	}
	if len(exprs) == 1 {
		return exprs[0]
	}
	cur := exprs[len(exprs)-1]
	for i := len(exprs) - 2; i >= 0; i-- {
		cur = astTuple2(exprs[i], cur)
	}
	return cur
}

func unpackExprTupleRight(g *astGen, expr ast.Expr, count int) []ast.Expr {
	if count <= 0 {
		return nil
	}
	if count == 1 {
		return []ast.Expr{expr}
	}
	out := make([]ast.Expr, count)
	cur := g.bind("ut", expr)
	for i := 0; i < count-1; i++ {
		l, r := g.unpackPair(cur)
		out[i] = l
		cur = r
	}
	out[count-1] = cur
	return out
}

func unpackExprTupleSlotRight(g *astGen, expr ast.Expr, total int, idx int) ast.Expr {
	if total <= 1 {
		return expr
	}
	cur := g.bind("us", expr)
	for i := 0; i < total-1; i++ {
		l, r := g.unpackPair(cur)
		if i == idx {
			return l
		}
		cur = r
	}
	return cur
}

func flattenExprToScalarLeaves(g *astGen, expr ast.Expr, sh Shape) []ast.Expr {
	var out []ast.Expr
	var rec func(e ast.Expr, s Shape)
	rec = func(e ast.Expr, s Shape) {
		switch s.Kind {
		case KindFloat, KindFloat64, KindFloatLit, KindInt, KindBool, KindZeroCot:
			out = append(out, e)
		case KindPair:
			children := TupleChildShapes(s)
			parts := g.unpackTuple(g.bind("fp", e), len(children))
			for i, ch := range children {
				rec(parts[i], ch)
			}
		case KindShape:
			b := g.bind("fs", e)
			for i, sl := range s.SlotShapes {
				rec(astSlotRead(b, s.SlotNames[i]), sl)
			}
		case KindArray:
			b := g.bind("fa", e)
			for i := 0; i < s.ArrayLen; i++ {
				rec(g.prim(ast.OpAt, b, astInt(i)), *s.Elem)
			}
		}
	}
	rec(expr, sh)
	return out
}

func unflattenScalarExprsToShape(dialect ast.SyntaxDialect, leaves []ast.Expr, off *int, sh Shape) ast.Expr {
	switch sh.Kind {
	case KindFloat, KindFloat64, KindFloatLit, KindInt, KindBool, KindZeroCot:
		v := leaves[*off]
		*off++
		return v
	case KindPair:
		children := TupleChildShapes(sh)
		elems := make([]ast.Expr, len(children))
		for i, ch := range children {
			elems[i] = unflattenScalarExprsToShape(dialect, leaves, off, ch)
		}
		return astMakeTuple(elems)
	case KindShape:
		fields := make([]ast.Expr, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			fields[i] = unflattenScalarExprsToShape(dialect, leaves, off, sl)
		}
		return astShapeCtor(sh, fields)
	case KindArray:
		elems := make([]ast.Expr, sh.ArrayLen)
		for i := 0; i < sh.ArrayLen; i++ {
			elems[i] = unflattenScalarExprsToShape(dialect, leaves, off, *sh.Elem)
		}
		if sh.ArrayLen <= 0 {
			return astZeroCot()
		}
		if dialect == ast.DialectScala {
			return ast.MakeArrLit(elems...)
		}
		idxName := "arri"
		sel := elems[sh.ArrayLen-1]
		for i := sh.ArrayLen - 2; i >= 0; i-- {
			cond := astPrimD(dialect, ast.OpEq, astIdent(idxName), astInt(i))
			if shapeHasArray(*sh.Elem) {
				sel = astPrimD(dialect, ast.OpIf, cond,
					astBlock(nil, ast.Body{Result: elems[i]}),
					astBlock(nil, ast.Body{Result: sel}),
				)
			} else {
				sel = astPrimD(dialect, ast.OpSelect, cond, elems[i], sel)
			}
		}
		return astPrimD(dialect, ast.OpMap, astPrimD(dialect, ast.OpIota, astInt(sh.ArrayLen)),
			astBlock([]string{idxName}, ast.Body{Result: sel}),
		)
	}
	return astZeroCot()
}

func floatOnlyCarrierShape(shapeMap map[string]ast.ShapeDecl, cotSh Shape) (Shape, bool) {
	if IsLayFloatOnlyValueShape(shapeMap, cotSh) {
		return cotSh, false
	}
	kinds, _ := FlattenLayValueLeaves(cotSh, "c")
	var floatShapes []Shape
	for _, k := range kinds {
		if IsFloatKind(k) {
			if k == KindFloat64 {
				floatShapes = append(floatShapes, ScalarShape(KindFloat64))
			} else {
				floatShapes = append(floatShapes, ScalarShape(KindFloat))
			}
		}
	}
	return TupleShapeOrSingle(floatShapes), true
}

func packFloatLeavesOnlyExpr(g *astGen, cotSh Shape, expr ast.Expr) ast.Expr {
	leaves := flattenExprToScalarLeaves(g, expr, cotSh)
	kinds, _ := FlattenLayValueLeaves(cotSh, "c")
	var floats []ast.Expr
	for i, k := range kinds {
		if IsFloatKind(k) {
			floats = append(floats, leaves[i])
		}
	}
	return packExprTupleRight(floats)
}

func unpackFloatLeavesToCotShapeExpr(g *astGen, cotSh Shape, floatTupleExpr ast.Expr) ast.Expr {
	kinds, _ := FlattenLayValueLeaves(cotSh, "c")
	numFloats := 0
	for _, k := range kinds {
		if IsFloatKind(k) {
			numFloats++
		}
	}
	floatParts := unpackExprTupleRight(g, floatTupleExpr, numFloats)
	allLeaves := make([]ast.Expr, len(kinds))
	fi := 0
	for i, k := range kinds {
		if IsFloatKind(k) {
			allLeaves[i] = floatParts[fi]
			fi++
		} else {
			allLeaves[i] = assocScalarZeroExpr(g.dialect, k)
		}
	}
	off := 0
	return unflattenScalarExprsToShape(g.dialect, allLeaves, &off, cotSh)
}

func substIdentsInBody(b ast.Body, subst map[string]ast.Expr, shadowed []string) ast.Body {
	sh := map[string]bool{}
	for _, p := range shadowed {
		sh[p] = true
	}
	for _, t := range b.Temps {
		sh[t] = true
	}
	filtered := map[string]ast.Expr{}
	for k, v := range subst {
		if !sh[k] {
			filtered[k] = v
		}
	}
	out := ast.Body{
		Temps:   append([]string(nil), b.Temps...),
		Assigns: make([]ast.AssignStmt, len(b.Assigns)),
	}
	for i, a := range b.Assigns {
		out.Assigns[i] = ast.AssignStmt{
			Var:      a.Var,
			TuplePat: append([]string(nil), a.TuplePat...),
			Value:    substIdentsInExpr(a.Value, filtered),
		}
	}
	out.Result = substIdentsInExpr(b.Result, filtered)
	return out
}

func substIdentsInExpr(e ast.Expr, subst map[string]ast.Expr) ast.Expr {
	if len(subst) == 0 {
		return e
	}
	switch e.Kind {
	case ast.ExprIdent:
		if rep, ok := subst[e.Sym]; ok {
			return rep
		}
		return e
	case ast.ExprTuple:
		els := make([]ast.Expr, len(e.Tuple))
		for i, el := range e.Tuple {
			els[i] = substIdentsInExpr(el, subst)
		}
		e.Tuple = els
		return e
	case ast.ExprBlock:
		if e.BlockBody != nil {
			nb := substIdentsInBody(*e.BlockBody, subst, e.BlockPars)
			e.BlockBody = &nb
		}
		return e
	case ast.ExprSend:
		if e.Receiver != nil {
			nr := substIdentsInExpr(*e.Receiver, subst)
			e.Receiver = &nr
		}
		args := make([]ast.Expr, len(e.Args))
		for i, a := range e.Args {
			args[i] = substIdentsInExpr(a, subst)
		}
		e.Args = args
		return e
	}
	return e
}

func appendSubstitutedBody(g *astGen, b ast.Body, subst map[string]ast.Expr) {
	g.temps = append(g.temps, b.Temps...)
	for _, a := range b.Assigns {
		g.stmts = append(g.stmts, ast.AssignStmt{
			Var:      a.Var,
			TuplePat: append([]string(nil), a.TuplePat...),
			Value:    substIdentsInExpr(a.Value, subst),
		})
	}
}

func collectFreeSSAIdentsInBody(b ast.Body) map[string]bool {
	defined := map[string]bool{}
	for _, t := range b.Temps {
		defined[t] = true
	}
	for _, a := range b.Assigns {
		if a.Var != "" {
			defined[a.Var] = true
		}
		for _, tp := range a.TuplePat {
			defined[tp] = true
		}
	}
	free := map[string]bool{}
	type ssaBoundNode struct {
		parent *ssaBoundNode
		names  map[string]bool
	}
	isBound := func(n *ssaBoundNode, s string) bool {
		for cur := n; cur != nil; cur = cur.parent {
			if cur.names[s] {
				return true
			}
		}
		return false
	}
	var walkExpr func(e ast.Expr, bound *ssaBoundNode)
	var walkBody func(body ast.Body, extraPars []string, bound *ssaBoundNode)
	walkBody = func(body ast.Body, extraPars []string, bound *ssaBoundNode) {
		var local map[string]bool
		addLocal := func(s string) {
			if !strings.HasPrefix(s, "ssa_") {
				return
			}
			if local == nil {
				local = map[string]bool{}
			}
			local[s] = true
		}
		for _, p := range extraPars {
			addLocal(p)
		}
		for _, t := range body.Temps {
			addLocal(t)
		}
		cur := bound
		if local != nil {
			cur = &ssaBoundNode{parent: bound, names: local}
		}
		for _, a := range body.Assigns {
			walkExpr(a.Value, cur)
			if strings.HasPrefix(a.Var, "ssa_") {
				if cur == bound {
					local = map[string]bool{}
					cur = &ssaBoundNode{parent: bound, names: local}
				}
				local[a.Var] = true
			}
			for _, tp := range a.TuplePat {
				if strings.HasPrefix(tp, "ssa_") {
					if cur == bound {
						local = map[string]bool{}
						cur = &ssaBoundNode{parent: bound, names: local}
					}
					local[tp] = true
				}
			}
		}
		walkExpr(body.Result, cur)
	}
	walkExpr = func(e ast.Expr, bound *ssaBoundNode) {
		switch e.Kind {
		case ast.ExprIdent:
			if strings.HasPrefix(e.Sym, "ssa_") && !isBound(bound, e.Sym) {
				free[e.Sym] = true
			}
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				walkExpr(el, bound)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				walkBody(*e.BlockBody, e.BlockPars, bound)
			}
		case ast.ExprSend:
			if e.Receiver != nil {
				walkExpr(*e.Receiver, bound)
			}
			for _, a := range e.Args {
				walkExpr(a, bound)
			}
		}
	}
	var rootBound *ssaBoundNode
	if len(defined) > 0 {
		rootBound = &ssaBoundNode{names: defined}
	}
	walkBody(b, nil, rootBound)
	return free
}

func pruneDeadPrimalStmts(temps []string, stmts []ast.AssignStmt, initialLive map[string]bool) ([]string, []ast.AssignStmt) {
	live := make(map[string]bool, len(initialLive))
	for k, v := range initialLive {
		if v {
			live[k] = true
		}
	}
	keepStmt := make([]bool, len(stmts))
	for i := len(stmts) - 1; i >= 0; i-- {
		a := stmts[i]
		needed := false
		if a.Var != "" && live[a.Var] {
			needed = true
		}
		for _, tp := range a.TuplePat {
			if live[tp] {
				needed = true
			}
		}
		if !needed {
			continue
		}
		keepStmt[i] = true
		collectAllLowerIdentsInExpr(a.Value, live)
	}
	var outStmts []ast.AssignStmt
	definedTemps := map[string]bool{}
	for i, a := range stmts {
		if keepStmt[i] {
			outStmts = append(outStmts, a)
			if a.Var != "" {
				definedTemps[a.Var] = true
			}
			for _, tp := range a.TuplePat {
				definedTemps[tp] = true
			}
		}
	}
	var outTemps []string
	seenTemp := map[string]bool{}
	for _, t := range temps {
		if definedTemps[t] && !seenTemp[t] {
			seenTemp[t] = true
			outTemps = append(outTemps, t)
		}
	}
	return outTemps, outStmts
}

func collectAllLowerIdentsInExpr(e ast.Expr, out map[string]bool) {
	switch e.Kind {
	case ast.ExprIdent:
		if len(e.Sym) > 0 && e.Sym[0] >= 'a' && e.Sym[0] <= 'z' || strings.HasPrefix(e.Sym, "_") {
			out[e.Sym] = true
		}
	case ast.ExprTuple:
		for _, el := range e.Tuple {
			collectAllLowerIdentsInExpr(el, out)
		}
	case ast.ExprBlock:
		if e.BlockBody != nil {
			for _, a := range e.BlockBody.Assigns {
				collectAllLowerIdentsInExpr(a.Value, out)
			}
			collectAllLowerIdentsInExpr(e.BlockBody.Result, out)
		}
	case ast.ExprSend:
		if e.Receiver != nil {
			collectAllLowerIdentsInExpr(*e.Receiver, out)
		}
		for _, a := range e.Args {
			collectAllLowerIdentsInExpr(a, out)
		}
	}
}
