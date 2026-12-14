package lam

import (
	"github.com/electricshipwrights/laminate/pkg/ast"
)

// =============================================================================
// Selection Folds in ANF Value Smalltalk (`max`, `min`, `argmax`, range `(min, max)`,
// "last element matching a condition"):
//
// Recognizes `inject:into:` bodies where every float leaf `k` of the accumulator is
// either kept unchanged (`selS(k)`) or replaced by a value with zero differentiable
// dependence on the accumulator (`selN` — comparisons against `acc` are allowed).
// =============================================================================

type selTag int

const (
	selN selTag = iota // no differentiable dependence on the accumulator
	selT               // tainted by differentiable arithmetic dependence on the accumulator
	selS               // accumulator float leaf `Leaf`, carried as `{ val. { winnerIdx. snap } }`
)

type selItem struct {
	Shape  Shape
	Left   *selItem
	Right  *selItem
	Fields []selItem
	Tag    selTag
	Leaf   int
}

func selPlain(s Shape, tag selTag) selItem {
	switch s.Kind {
	case KindPair:
		l := selPlain(*s.Left, tag)
		r := selPlain(*s.Right, tag)
		return selItem{Shape: s, Left: &l, Right: &r}
	case KindShape:
		flds := make([]selItem, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = selPlain(sl, tag)
		}
		return selItem{Shape: s, Fields: flds}
	case KindFloat, KindArray:
		return selItem{Shape: s, Tag: tag}
	}
	return selItem{Shape: s}
}

func selAcc(s Shape, next *int) selItem {
	switch s.Kind {
	case KindPair:
		l := selAcc(*s.Left, next)
		r := selAcc(*s.Right, next)
		return selItem{Shape: s, Left: &l, Right: &r}
	case KindShape:
		flds := make([]selItem, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = selAcc(sl, next)
		}
		return selItem{Shape: s, Fields: flds}
	case KindFloat:
		k := *next
		*next++
		return selItem{Shape: s, Tag: selS, Leaf: k}
	}
	return selItem{Shape: s}
}

func (it selItem) tainted() bool {
	if it.Left != nil {
		return it.Left.tainted() || it.Right.tainted()
	}
	if len(it.Fields) > 0 {
		for _, f := range it.Fields {
			if f.tainted() {
				return true
			}
		}
		return false
	}
	return it.Tag != selN
}

func selToPlain(it selItem) selItem {
	if it.Left != nil {
		l, r := selToPlain(*it.Left), selToPlain(*it.Right)
		return selItem{Shape: it.Shape, Left: &l, Right: &r}
	}
	if len(it.Fields) > 0 {
		flds := make([]selItem, len(it.Fields))
		for i, f := range it.Fields {
			flds[i] = selToPlain(f)
		}
		return selItem{Shape: it.Shape, Fields: flds}
	}
	if it.Tag == selS {
		return selItem{Shape: it.Shape, Tag: selT}
	}
	return it
}

func selMerge(a, b selItem) (selItem, bool) {
	if a.Left != nil && b.Left != nil {
		l, ok1 := selMerge(*a.Left, *b.Left)
		r, ok2 := selMerge(*a.Right, *b.Right)
		return selItem{Shape: a.Shape, Left: &l, Right: &r}, ok1 && ok2
	}
	if len(a.Fields) > 0 && len(b.Fields) == len(a.Fields) {
		flds := make([]selItem, len(a.Fields))
		for i := range a.Fields {
			m, ok := selMerge(a.Fields[i], b.Fields[i])
			if !ok {
				return selItem{}, false
			}
			flds[i] = m
		}
		return selItem{Shape: a.Shape, Fields: flds}, true
	}
	switch {
	case a.Tag == selS && b.Tag == selS:
		return a, a.Leaf == b.Leaf
	case a.Tag == selT || b.Tag == selT:
		return selItem{Shape: a.Shape, Tag: selT}, true
	case a.Tag == selS:
		return a, true
	case b.Tag == selS:
		return b, true
	}
	return a, true
}

func countFloatLeaves(s Shape) int {
	switch s.Kind {
	case KindFloat:
		return 1
	case KindPair:
		return countFloatLeaves(*s.Left) + countFloatLeaves(*s.Right)
	case KindShape:
		n := 0
		for _, sl := range s.SlotShapes {
			n += countFloatLeaves(sl)
		}
		return n
	}
	return 0
}

// selItemRuntimeShape returns the actual Value Smalltalk Tuple/scalar Shape used to carry `it` at runtime
// (converting any `KindShape` that holds augmented `selS` float leaves into an anonymous right-nested Tuple).
func selItemRuntimeShape(it selItem, accShape Shape) Shape {
	if it.Left != nil {
		return PairShape(selItemRuntimeShape(*it.Left, accShape), selItemRuntimeShape(*it.Right, accShape))
	}
	if len(it.Fields) > 0 {
		if !hasAnySelS(it) {
			return it.Shape
		}
		if len(it.Fields) == 1 {
			return selItemRuntimeShape(it.Fields[0], accShape)
		}
		shs := make([]Shape, len(it.Fields))
		for i, f := range it.Fields {
			shs[i] = selItemRuntimeShape(f, accShape)
		}
		return TupleShape(shs)
	}
	if it.Shape.Kind == KindFloat && it.Tag == selS {
		return PairShape(it.Shape, PairShape(ScalarShape(KindInt), accShape))
	}
	return it.Shape
}

func hasAnySelS(it selItem) bool {
	if it.Left != nil {
		return hasAnySelS(*it.Left) || hasAnySelS(*it.Right)
	}
	if len(it.Fields) > 0 {
		for _, f := range it.Fields {
			if hasAnySelS(f) {
				return true
			}
		}
		return false
	}
	return it.Tag == selS
}

func selCoerceExpr(g *astGen, expr ast.Expr, from, to selItem, zeroAccExpr ast.Expr) ast.Expr {
	if from.Left != nil && to.Left != nil {
		if !hasAnySelS(from) && !hasAnySelS(to) {
			return expr
		}
		v := g.bind("sc", expr)
		l, r := g.unpackPair(v)
		cl := selCoerceExpr(g, l, *from.Left, *to.Left, zeroAccExpr)
		cr := selCoerceExpr(g, r, *from.Right, *to.Right, zeroAccExpr)
		return astTuple2(cl, cr)
	}
	if len(from.Fields) > 0 && len(to.Fields) == len(from.Fields) {
		fromAug := hasAnySelS(from)
		toAug := hasAnySelS(to)
		if !fromAug && !toAug {
			return expr
		}
		v := g.bind("shc", expr)
		var fExprs []ast.Expr
		if fromAug {
			if len(from.Fields) == 1 {
				fExprs = []ast.Expr{v}
			} else {
				shs := make([]Shape, len(from.Fields))
				fExprs = unpackTapeTupleExpr(g, v, shs)
			}
		} else {
			fExprs = make([]ast.Expr, len(from.Fields))
			for i, sn := range from.Shape.SlotNames {
				fExprs[i] = astUnary(v, sn)
			}
		}
		cExprs := make([]ast.Expr, len(from.Fields))
		for i := range from.Fields {
			cExprs[i] = selCoerceExpr(g, fExprs[i], from.Fields[i], to.Fields[i], zeroAccExpr)
		}
		if toAug {
			if len(cExprs) == 1 {
				return cExprs[0]
			}
			return packTapeTupleExpr(cExprs)
		}
		return astShapeCtor(to.Shape, cExprs)
	}
	if from.Shape.Kind != KindFloat || from.Tag == to.Tag {
		return expr
	}
	if from.Tag == selS {
		// Strip provenance `{ val. { w. snap } } -> val`
		l, _ := g.unpackPair(g.bind("sp", expr))
		return l
	}
	if to.Tag == selS {
		// Promote fresh candidate `val -> { val. { -2. zeroAcc } }`
		return astTuple2(expr, astTuple2(astInt(-2), zeroAccExpr))
	}
	return expr
}

// selPromoteInit replaces every float leaf `v` of `initExpr` (`s`) with `{ v. { -1. fullInitExpr } }`.
func selPromoteInit(g *astGen, expr ast.Expr, it selItem, fullInitExpr ast.Expr) ast.Expr {
	if it.Left != nil {
		v := g.bind("pi", expr)
		l, r := g.unpackPair(v)
		return astTuple2(selPromoteInit(g, l, *it.Left, fullInitExpr), selPromoteInit(g, r, *it.Right, fullInitExpr))
	}
	if len(it.Fields) > 0 {
		if !hasAnySelS(it) {
			return expr
		}
		v := g.bind("pis", expr)
		parts := make([]ast.Expr, len(it.Fields))
		for i, sn := range it.Shape.SlotNames {
			parts[i] = selPromoteInit(g, astUnary(v, sn), it.Fields[i], fullInitExpr)
		}
		if len(parts) == 1 {
			return parts[0]
		}
		return packTapeTupleExpr(parts)
	}
	if it.Shape.Kind == KindFloat && it.Tag == selS {
		return astTuple2(expr, astTuple2(astInt(-1), fullInitExpr))
	}
	return expr
}

// selFixStepLeaves updates any leaf in `augExpr` (`it`) whose `w == -2` to `{ v. { stepIdx. plainAcc } }`.
func selFixStepLeaves(g *astGen, augExpr ast.Expr, it selItem, stepIdxExpr, plainAccExpr ast.Expr) ast.Expr {
	if it.Left != nil {
		if !hasAnySelS(it) {
			return augExpr
		}
		v := g.bind("fx", augExpr)
		l, r := g.unpackPair(v)
		return astTuple2(
			selFixStepLeaves(g, l, *it.Left, stepIdxExpr, plainAccExpr),
			selFixStepLeaves(g, r, *it.Right, stepIdxExpr, plainAccExpr),
		)
	}
	if len(it.Fields) > 0 {
		if !hasAnySelS(it) {
			return augExpr
		}
		v := g.bind("fxs", augExpr)
		var parts []ast.Expr
		if len(it.Fields) == 1 {
			parts = []ast.Expr{v}
		} else {
			parts = unpackTapeTupleExpr(g, v, make([]Shape, len(it.Fields)))
		}
		fixed := make([]ast.Expr, len(parts))
		for i := range parts {
			fixed[i] = selFixStepLeaves(g, parts[i], it.Fields[i], stepIdxExpr, plainAccExpr)
		}
		if len(fixed) == 1 {
			return fixed[0]
		}
		return packTapeTupleExpr(fixed)
	}
	if it.Shape.Kind == KindFloat && it.Tag == selS {
		val, prov := g.unpackPair(g.bind("fl", augExpr))
		wOld, _ := g.unpackPair(prov)
		isNew := astBin(wOld, "=", astInt(-2))
		newProv := astTuple2(stepIdxExpr, plainAccExpr)
		chosenProv := astKw(isNew, []string{"select:", "else:"}, []ast.Expr{newProv, prov})
		return astTuple2(val, chosenProv)
	}
	return augExpr
}

// selExtractLeafProvenance extracts `(w_k, snap_k)` for float leaf `targetLeaf` from `augAccExpr` (`it`).
func selExtractLeafProvenance(g *astGen, augAccExpr ast.Expr, it selItem, targetLeaf int) (ast.Expr, ast.Expr) {
	if it.Left != nil {
		nl := countFloatLeaves(it.Left.Shape)
		l, r := g.unpackPair(g.bind("ep", augAccExpr))
		if targetLeaf < nl {
			return selExtractLeafProvenance(g, l, *it.Left, targetLeaf)
		}
		return selExtractLeafProvenance(g, r, *it.Right, targetLeaf)
	}
	if len(it.Fields) > 0 {
		v := g.bind("eps", augAccExpr)
		var parts []ast.Expr
		if len(it.Fields) == 1 {
			parts = []ast.Expr{v}
		} else {
			parts = unpackTapeTupleExpr(g, v, make([]Shape, len(it.Fields)))
		}
		for i, f := range it.Fields {
			if containsSelLeaf(f, targetLeaf) {
				return selExtractLeafProvenance(g, parts[i], f, targetLeaf)
			}
		}
	}
	_, prov := g.unpackPair(g.bind("el", augAccExpr))
	return g.unpackPair(prov)
}

func containsSelLeaf(it selItem, targetLeaf int) bool {
	if it.Left != nil {
		return containsSelLeaf(*it.Left, targetLeaf) || containsSelLeaf(*it.Right, targetLeaf)
	}
	if len(it.Fields) > 0 {
		for _, f := range it.Fields {
			if containsSelLeaf(f, targetLeaf) {
				return true
			}
		}
		return false
	}
	return it.Tag == selS && it.Leaf == targetLeaf
}

// selMaskCotangent zeroes every float leaf of `dv` (`cotSh`) except float leaf `keepLeaf` (using `ZeroCot`/`0`/`false` on non-float leaves).
func selMaskCotangent(g *astGen, dv ast.Expr, cotSh Shape, keepLeaf int, curLeaf *int) ast.Expr {
	switch cotSh.Kind {
	case KindZeroCot:
		return astZeroCot()
	case KindInt:
		return astInt(0)
	case KindBool:
		return astBool(false)
	case KindFloat:
		idx := *curLeaf
		*curLeaf++
		if idx == keepLeaf {
			return dv
		}
		return astFloat(0.0)
	case KindPair:
		l, r := g.unpackPair(g.bind("mp", dv))
		ml := selMaskCotangent(g, l, *cotSh.Left, keepLeaf, curLeaf)
		mr := selMaskCotangent(g, r, *cotSh.Right, keepLeaf, curLeaf)
		return astTuple2(ml, mr)
	case KindShape:
		v := g.bind("ms", dv)
		flds := make([]ast.Expr, len(cotSh.SlotShapes))
		for i, sl := range cotSh.SlotShapes {
			flds[i] = selMaskCotangent(g, astUnary(v, cotSh.SlotNames[i]), sl, keepLeaf, curLeaf)
		}
		return astShapeCtor(cotSh, flds)
	}
	return dv
}

type selReducePlan struct {
	TapeShapes []Shape
	emitFwd    func(g *astGen, arrExpr, initExpr ast.Expr, capExprs []ast.Expr, wMap map[string]ast.Expr) (ast.Expr, []ast.Expr, error)
	emitBwd    func(g *astGen, tapeExprs []ast.Expr, dv ast.Expr, dimWitness map[string]ast.Expr) (ast.Expr, ast.Expr, []ast.Expr, error)
}

func tryPlanSelectionReduce(
	stepFn *anfFunc,
	arrSh Shape,
	accSh Shape,
	capVars []string,
	parentAct map[string]bool,
) (*selReducePlan, bool, error) {
	nLeaves := countFloatLeaves(accSh)
	if nLeaves == 0 || shapeHasArray(accSh) {
		return nil, false, nil
	}

	// 1. Analyze ANF statements of `stepFn` to assign `selItem` tags to every variable.
	tags := map[string]selItem{}
	nextLeaf := 0
	wantAccItem := selAcc(accSh, &nextLeaf)
	tags[stepFn.Params[0].Name] = wantAccItem
	for i := 1; i < len(stepFn.Params); i++ {
		tags[stepFn.Params[i].Name] = selPlain(stepFn.Params[i].Shape, selN)
	}

	for _, st := range stepFn.Stmts {
		switch st.Op {
		case opLitInt, opLitFloat, opLitBool, opLitZeroCot:
			tags[st.Dst] = selPlain(st.DstShape, selN)
		case opPairMake:
			l, r := tags[st.Args[0]], tags[st.Args[1]]
			tags[st.Dst] = selItem{Shape: st.DstShape, Left: &l, Right: &r}
		case opPairLeft:
			pt := tags[st.Args[0]]
			if pt.Left == nil {
				return nil, false, nil
			}
			tags[st.Dst] = *pt.Left
		case opPairRight:
			pt := tags[st.Args[0]]
			if pt.Right == nil {
				return nil, false, nil
			}
			tags[st.Dst] = *pt.Right
		case opShapeMake:
			flds := make([]selItem, len(st.Args))
			for i, a := range st.Args {
				flds[i] = tags[a]
			}
			tags[st.Dst] = selItem{Shape: st.DstShape, Fields: flds}
		case opShapeGet:
			stTag := tags[st.Args[0]]
			if st.SlotIdx >= len(stTag.Fields) {
				return nil, false, nil
			}
			tags[st.Dst] = stTag.Fields[st.SlotIdx]
		case opSelect:
			m, ok := selMerge(tags[st.Args[1]], tags[st.Args[2]])
			if !ok {
				return nil, false, nil
			}
			tags[st.Dst] = m
		case opBranch:
			// Keep `opBranch` folds on the general `scan:into:` path for simplicity.
			return nil, false, nil
		default:
			tainted := false
			for _, a := range st.Args {
				if tags[a].tainted() {
					tainted = true
				}
			}
			for _, c := range st.Captures {
				if tags[c].tainted() {
					tainted = true
				}
			}
			tag := selN
			if tainted && shapeHasFloat(st.DstShape) {
				tag = selT
			}
			tags[st.Dst] = selPlain(st.DstShape, tag)
		}
	}

	var compatible func(got, want selItem) bool
	compatible = func(got, want selItem) bool {
		if got.Left != nil && want.Left != nil {
			return compatible(*got.Left, *want.Left) && compatible(*got.Right, *want.Right)
		}
		if len(got.Fields) > 0 && len(got.Fields) == len(want.Fields) {
			for i := range got.Fields {
				if !compatible(got.Fields[i], want.Fields[i]) {
					return false
				}
			}
			return true
		}
		if got.Shape.Kind != KindFloat {
			return true
		}
		return got.Tag == selN || (got.Tag == selS && got.Leaf == want.Leaf)
	}
	resTag := tags[stepFn.Result]
	if !compatible(resTag, wantAccItem) {
		return nil, false, nil
	}

	// 2. Differentiate `stepFn` with `acc` INACTIVE (`Params[0].Active = false`) and `elem` + active `caps` active!
	subForBwd := *stepFn
	subForBwd.Params = make([]anfParam, len(stepFn.Params))
	copy(subForBwd.Params, stepFn.Params)
	subForBwd.Params[0].Active = false
	subForBwd.Params[1].Active = shapeHasFloat(subForBwd.Params[1].Shape)
	for ci, cVar := range capVars {
		subForBwd.Params[2+ci].Active = parentAct[cVar] && shapeHasFloat(subForBwd.Params[2+ci].Shape)
	}
	stepConstAccAD, err := diffANFFunc(&subForBwd)
	if err != nil {
		return nil, false, err
	}

	augAccRuntimeShape := selItemRuntimeShape(wantAccItem, accSh)
	tapeShapes := []Shape{arrSh, augAccRuntimeShape}
	for ci := range capVars {
		tapeShapes = append(tapeShapes, stepFn.Params[2+ci].Shape)
	}
	plainTarget := selPlain(accSh, selN)

	plan := &selReducePlan{
		TapeShapes: tapeShapes,
	}

	plan.emitFwd = func(g *astGen, arrExpr, initExpr ast.Expr, capExprs []ast.Expr, wMap map[string]ast.Expr) (ast.Expr, []ast.Expr, error) {
		indices, err := buildIndicesExpr(g, arrSh, wMap)
		if err != nil {
			return ast.Expr{}, nil, err
		}
		pe, pi := g.freshParam("se"), g.freshParam("si")
		indexedArr := g.bind("idxa", astKw(arrExpr, []string{"with:", "collect:"}, []ast.Expr{
			indices,
			astBlock([]string{pe, pi}, ast.Body{Result: astTuple2(astIdent(pe), astIdent(pi))}),
		}))

		initBound := g.bind("ini", initExpr)
		augInit := g.bind("agini", selPromoteInit(g, initBound, wantAccItem, initBound))
		zeroAcc, err := buildZeroExpr(g, accSh, wMap)
		if err != nil {
			return ast.Expr{}, nil, err
		}
		zeroAccBound := g.bind("zac", zeroAcc)

		// Build augmented fold step `[ :augAcc :elemAndIdx | ... ]`:
		pAug, pPair := g.freshParam("ag"), g.freshParam("ep")
		sg := &astGen{nextID: g.nextID}
		elemExpr, idxExpr := sg.unpackPair(astIdent(pPair))
		plainAccBefore := sg.bind("placc", selCoerceExpr(sg, astIdent(pAug), wantAccItem, plainTarget, zeroAccBound))

		// Evaluate rewritten ANF statements carrying provenance:
		sEnv := map[string]ast.Expr{
			stepFn.Params[0].Name: astIdent(pAug),
			stepFn.Params[1].Name: elemExpr,
		}
		for ci := range capExprs {
			sEnv[stepFn.Params[2+ci].Name] = capExprs[ci]
		}

		for _, st := range stepFn.Stmts {
			var expr ast.Expr
			switch st.Op {
			case opLitInt:
				expr = astInt(int(st.IntVal))
			case opLitFloat:
				expr = astFloat(st.FloatVal)
			case opLitBool:
				expr = astBool(st.BoolVal)
			case opLitZeroCot:
				expr = astZeroCot()
			case opPairMake:
				expr = astTuple2(sEnv[st.Args[0]], sEnv[st.Args[1]])
			case opPairLeft:
				l, _ := sg.unpackPair(sEnv[st.Args[0]])
				expr = l
			case opPairRight:
				_, r := sg.unpackPair(sEnv[st.Args[0]])
				expr = r
			case opShapeMake:
				if hasAnySelS(tags[st.Dst]) {
					flds := make([]ast.Expr, len(st.Args))
					for k, a := range st.Args {
						flds[k] = sEnv[a]
					}
					if len(flds) == 1 {
						expr = flds[0]
					} else {
						expr = packTapeTupleExpr(flds)
					}
				} else {
					flds := make([]ast.Expr, len(st.Args))
					for k, a := range st.Args {
						flds[k] = sEnv[a]
					}
					expr = astShapeCtor(st.DstShape, flds)
				}
			case opShapeGet:
				srcIt := tags[st.Args[0]]
				if hasAnySelS(srcIt) {
					if len(srcIt.Fields) == 1 {
						expr = sEnv[st.Args[0]]
					} else {
						parts := unpackTapeTupleExpr(sg, sEnv[st.Args[0]], make([]Shape, len(srcIt.Fields)))
						expr = parts[st.SlotIdx]
					}
				} else {
					expr = astUnary(sEnv[st.Args[0]], srcIt.Shape.SlotNames[st.SlotIdx])
				}
			case opSelect:
				mTag := tags[st.Dst]
				tCoerced := selCoerceExpr(sg, sEnv[st.Args[1]], tags[st.Args[1]], mTag, zeroAccBound)
				fCoerced := selCoerceExpr(sg, sEnv[st.Args[2]], tags[st.Args[2]], mTag, zeroAccBound)
				expr = astKw(sEnv[st.Args[0]], []string{"select:", "else:"}, []ast.Expr{tCoerced, fCoerced})
			default:
				// Plain operation: coerce any augmented `selS` operands to plain values first!
				coercedArgs := make([]ast.Expr, len(st.Args))
				for k, a := range st.Args {
					aIt := tags[a]
					coercedArgs[k] = selCoerceExpr(sg, sEnv[a], aIt, selToPlain(aIt), zeroAccBound)
				}
				coercedCaps := make([]ast.Expr, len(st.Captures))
				for k, c := range st.Captures {
					cIt := tags[c]
					coercedCaps[k] = selCoerceExpr(sg, sEnv[c], cIt, selToPlain(cIt), zeroAccBound)
				}
				expr = emitSinglePlainANFOp(sg, stepFn, st, coercedArgs, coercedCaps)
			}
			sEnv[st.Dst] = sg.bind("sv", expr)
		}

		rawRes := selCoerceExpr(sg, sEnv[stepFn.Result], resTag, wantAccItem, zeroAccBound)
		fixedRes := selFixStepLeaves(sg, rawRes, wantAccItem, idxExpr, plainAccBefore)
		g.nextID = sg.nextID

		finalAug := g.bind("agf", astKw(indexedArr, []string{"inject:", "into:"}, []ast.Expr{
			augInit,
			astBlock([]string{pAug, pPair}, sg.finish(fixedRes)),
		}))
		plainOut := g.bind("selout", selCoerceExpr(g, finalAug, wantAccItem, plainTarget, zeroAccBound))

		tapes := append([]ast.Expr{arrExpr, finalAug}, capExprs...)
		return plainOut, tapes, nil
	}

	plan.emitBwd = func(g *astGen, tapeExprs []ast.Expr, dv ast.Expr, dimWitness map[string]ast.Expr) (ast.Expr, ast.Expr, []ast.Expr, error) {
		arrExpr := tapeExprs[0]
		finalAug := tapeExprs[1]
		capExprs := tapeExprs[2:]

		arrCotSh := CotShape(arrSh)
		elemCotSh := CotShape(*arrSh.Elem)
		accCotSh := CotShape(accSh)
		capCotShapes := make([]Shape, len(capVars))
		for ci := range capVars {
			capCotShapes[ci] = CotShape(stepFn.Params[2+ci].Shape)
		}

		indices, err := buildIndicesExpr(g, arrSh, dimWitness)
		if err != nil {
			return ast.Expr{}, ast.Expr{}, nil, err
		}

		zArr, err := buildZeroExpr(g, arrCotSh, dimWitness)
		if err != nil {
			return ast.Expr{}, ast.Expr{}, nil, err
		}
		zElem, err := buildZeroExpr(g, elemCotSh, dimWitness)
		if err != nil {
			return ast.Expr{}, ast.Expr{}, nil, err
		}
		zElemBound := g.bind("zel", zElem)
		zAcc, err := buildZeroExpr(g, accCotSh, dimWitness)
		if err != nil {
			return ast.Expr{}, ast.Expr{}, nil, err
		}
		zCaps := make([]ast.Expr, len(capCotShapes))
		for ci, csh := range capCotShapes {
			zc, err := buildZeroExpr(g, csh, dimWitness)
			if err != nil {
				return ast.Expr{}, ast.Expr{}, nil, err
			}
			zCaps[ci] = g.bind("zcp", zc)
		}

		dArrTotal := g.bind("dar", zArr)
		dInitTotal := g.bind("din", zAcc)
		dCapsTotal := make([]ast.Expr, len(capCotShapes))
		copy(dCapsTotal, zCaps)

		contribShapes := append([]Shape{arrCotSh, accCotSh}, capCotShapes...)

		for k := 0; k < nLeaves; k++ {
			wK, snapK := selExtractLeafProvenance(g, finalAug, wantAccItem, k)
			curLeaf := 0
			dvMasked := g.bind("dvm", selMaskCotangent(g, dv, accCotSh, k, &curLeaf))

			// When `wK = -1` (initial value won): `{ zArr. dvMasked. zCaps... }`
			tg := &astGen{nextID: g.nextID}
			initWinTuple := packTapeTupleExpr(append([]ast.Expr{dArrTotal, dvMasked}, zCaps...))
			// Wait: for leaf k contribution alone, use `zArr`!
			zArrK, err := buildZeroExpr(tg, arrCotSh, dimWitness)
			if err != nil {
				return ast.Expr{}, ast.Expr{}, nil, err
			}
			initWinTuple = packTapeTupleExpr(append([]ast.Expr{zArrK, dvMasked}, zCaps...))

			// When `wK >= 0` (step `wK` won): evaluate `stepConstAccAD` at `(snapK, arr at: wK, caps...)`!
			fg := &astGen{nextID: tg.nextID}
			winElem := fg.bind("wel", astKw(arrExpr, []string{"at:"}, []ast.Expr{wK}))
			stepIns := append([]ast.Expr{snapK, winElem}, capExprs...)
			_, stepTapes, err := stepConstAccAD.emitFwd(fg, stepIns)
			if err != nil {
				return ast.Expr{}, ast.Expr{}, nil, err
			}
			stepGrads, err := stepConstAccAD.emitBwd(fg, stepTapes, dvMasked, dimWitness)
			if err != nil {
				return ast.Expr{}, ast.Expr{}, nil, err
			}
			dElemWin := stepGrads[1]
			var dArrK ast.Expr
			if arrCotSh.Kind == KindZeroCot || elemCotSh.Kind == KindZeroCot {
				dArrK = astZeroCot()
			} else {
				pi := fg.freshParam("i")
				dArrK = fg.bind("oh", astKw(indices, []string{"collect:"}, []ast.Expr{
					astBlock([]string{pi}, ast.Body{
						Result: astCondMux(astBin(astIdent(pi), "=", wK), dElemWin, zElemBound, elemCotSh),
					}),
				}))
			}
			zAccK, err := buildZeroExpr(fg, accCotSh, dimWitness)
			if err != nil {
				return ast.Expr{}, ast.Expr{}, nil, err
			}
			stepWinTuple := packTapeTupleExpr(append([]ast.Expr{dArrK, zAccK}, stepGrads[2:]...))
			g.nextID = fg.nextID

			leafContrib := g.bind("lfc", astKw(astBin(wK, "=", astInt(-1)), []string{"ifTrue:", "ifFalse:"}, []ast.Expr{
				astBlock(nil, tg.finish(initWinTuple)),
				astBlock(nil, fg.finish(stepWinTuple)),
			}))
			parts := unpackTapeTupleExpr(g, leafContrib, contribShapes)
			if arrCotSh.Kind != KindZeroCot {
				dArrTotal = g.bind("dar", buildAddCotExpr(g, arrCotSh, dArrTotal, parts[0]))
			}
			if accCotSh.Kind != KindZeroCot {
				dInitTotal = g.bind("din", buildAddCotExpr(g, accCotSh, dInitTotal, parts[1]))
			}
			for ci, csh := range capCotShapes {
				if csh.Kind != KindZeroCot {
					dCapsTotal[ci] = g.bind("dcp", buildAddCotExpr(g, csh, dCapsTotal[ci], parts[2+ci]))
				}
			}
		}

		return dArrTotal, dInitTotal, dCapsTotal, nil
	}

	return plan, true, nil
}

func emitSinglePlainANFOp(g *astGen, fn *anfFunc, st anfStmt, args []ast.Expr, caps []ast.Expr) ast.Expr {
	switch st.Op {
	case opUnary:
		if st.StrOp == "iota" {
			return astUnary(astInt(st.Start), "iota")
		}
		return astUnary(args[0], st.StrOp)
	case opBinary:
		return astBin(args[0], st.StrOp, args[1])
	case opViewAt:
		return astKw(args[0], []string{"at:"}, []ast.Expr{args[1]})
	case opViewRotate:
		return astKw(args[0], []string{"rotate:"}, []ast.Expr{args[1]})
	case opViewSlice:
		return astKw(args[0], []string{"sliceFrom:", "dropLast:"}, []ast.Expr{astInt(st.Start), astInt(st.DropLast)})
	case opViewShift3D:
		return astKw(args[0], []string{"shift3d:", "by:"}, []ast.Expr{args[1], args[2]})
	case opMap:
		pe := g.freshParam("el")
		sg := &astGen{nextID: g.nextID}
		subOut := emitPrimalOnly(sg, st.SubFn1, append([]ast.Expr{astIdent(pe)}, caps...))
		g.nextID = sg.nextID
		return astKw(args[0], []string{"collect:"}, []ast.Expr{astBlock([]string{pe}, sg.finish(subOut))})
	case opZip:
		pa, pb := g.freshParam("ea"), g.freshParam("eb")
		sg := &astGen{nextID: g.nextID}
		subOut := emitPrimalOnly(sg, st.SubFn1, append([]ast.Expr{astIdent(pa), astIdent(pb)}, caps...))
		g.nextID = sg.nextID
		return astKw(args[0], []string{"with:", "collect:"}, []ast.Expr{args[1], astBlock([]string{pa, pb}, sg.finish(subOut))})
	case opReduce:
		pa, pe := g.freshParam("acc"), g.freshParam("el")
		sg := &astGen{nextID: g.nextID}
		subOut := emitPrimalOnly(sg, st.SubFn1, append([]ast.Expr{astIdent(pa), astIdent(pe)}, caps...))
		g.nextID = sg.nextID
		return astKw(args[0], []string{"inject:", "into:"}, []ast.Expr{args[1], astBlock([]string{pa, pe}, sg.finish(subOut))})
	case opScan:
		pa, pe := g.freshParam("acc"), g.freshParam("el")
		sg := &astGen{nextID: g.nextID}
		subOut := emitPrimalOnly(sg, st.SubFn1, append([]ast.Expr{astIdent(pa), astIdent(pe)}, caps...))
		g.nextID = sg.nextID
		return astKw(args[0], []string{"scan:", "into:"}, []ast.Expr{args[1], astBlock([]string{pa, pe}, sg.finish(subOut))})
	}
	_ = fn
	return astZeroCot()
}
