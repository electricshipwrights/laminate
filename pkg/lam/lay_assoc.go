package lam

import (
	"fmt"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// LayFoldOpKind classifies each verified associative leaf reduction in `.lay` `inject:into:` (§4.2).
type LayFoldOpKind int

const (
	LayFoldNoop      LayFoldOpKind = iota // leaf stays equal to `init` (`acc'_k = acc_k` or `ZeroCot`)
	LayFoldAdd                            // identity-additive sum (`acc'_k = acc_k + delta(a)` on f32/f64/i32)
	LayFoldBoolAnd                        // boolean conjunction (`acc'_k = acc_k & pred(a)` on bool, identity true)
	LayFoldBoolOr                         // boolean disjunction (`acc'_k = acc_k | pred(a)` on bool, identity false)
	LayFoldSelectMax                      // max-key selection (`cand(a)` vs `acc` on `KeyLeaf`, tie-break lower index)
	LayFoldSelectMin                      // min-key selection (`cand(a)` vs `acc` on `KeyLeaf`, tie-break lower index)
)

// LayFoldLeafRule describes the verified associative reduction rule for scalar leaf `k` of `AccShape`.
type LayFoldLeafRule struct {
	Op         LayFoldOpKind
	LeafKind   Kind
	Label      string
	Expr       ast.Expr // per-element `delta(a)`, `pred(a)`, or `cand_k(a)` (independent of `acc`)
	LazyGuard  bool     // true when `Expr` / `FilterExpr` came from lazy `ifTrue:ifFalse:`
	KeyLeaf    int      // controlling key leaf index for LayFoldSelectMax / LayFoldSelectMin
	TieHigh    bool     // true when equal-key ties prefer the higher index (candidate replaces accumulator on tie)
	HasFilter  bool     // true when selection only considers elements satisfying `FilterExpr`
	FilterExpr ast.Expr // optional `bool` filter predicate `keep(a)` (independent of `acc`)
	MapSlot    int      // index into `LayFoldPlan.MapSlotShapes` (-1 for LayFoldNoop)
	FilterSlot int      // index into `LayFoldPlan.MapSlotShapes` for `FilterExpr` (-1 when !HasFilter)
}

// CarriesCandidateFault reports whether leaf `leafIdx` carries its own per-candidate fault word (`flt%d`)
// that is only committed if that candidate wins selection or is not short-circuited by an earlier boolean leaf.
func (r LayFoldLeafRule) CarriesCandidateFault(leafIdx int) bool {
	if r.LeafKind == KindZeroCot {
		return false
	}
	if (r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin) && leafIdx != r.KeyLeaf {
		return true
	}
	if (r.Op == LayFoldBoolAnd || r.Op == LayFoldBoolOr) && r.LazyGuard {
		return true
	}
	return false
}

// HasShortCircuitBool reports whether any leaf in `fp` uses left-to-right short-circuiting boolean reduction.
func (fp *LayFoldPlan) HasShortCircuitBool() bool {
	for _, r := range fp.Rules {
		if (r.Op == LayFoldBoolAnd || r.Op == LayFoldBoolOr) && r.LazyGuard {
			return true
		}
	}
	return false
}

// LayFoldPlan holds the static associativity proof and per-element `.lam` map body for a `.lay` `inject:into:`.
type LayFoldPlan struct {
	AccShape      Shape
	ElemShape     Shape
	AccParam      string
	ElemParam     string
	LeafKinds     []Kind
	LeafLabels    []string
	Rules         []LayFoldLeafRule
	MapSlotShapes []Shape
	MapOutShape   Shape
	MapBody       ast.Body
	HasSelection  bool
}

// IsLayValueShape reports whether `s` is a concrete per-thread `.lam` value shape (no runtime symbolic arrays,
// no parameterized `.lay` container shapes, and no compile-time block closures).
func IsLayValueShape(shapeMap map[string]ast.ShapeDecl, s Shape) bool {
	switch s.Kind {
	case KindFloat, KindFloat64, KindFloatLit, KindInt, KindBool, KindZeroCot:
		return true
	case KindPair:
		return IsLayValueShape(shapeMap, *s.Left) && IsLayValueShape(shapeMap, *s.Right)
	case KindShape:
		if len(s.TypeArgs) > 0 {
			return false
		}
		if sd, ok := shapeMap[s.ShapeName]; ok && len(sd.DimParams) > 0 {
			return false
		}
		for _, sl := range s.SlotShapes {
			if !IsLayValueShape(shapeMap, sl) {
				return false
			}
		}
		return true
	case KindArray:
		return s.ArrayLen > 0 && s.DimSym == "" && s.Elem != nil && IsLayValueShape(shapeMap, *s.Elem)
	default:
		return false
	}
}

// IsLayFloatOnlyValueShape reports whether `s` is a concrete `.lam` value shape with >= 1 leaf and ONLY
// concrete float (`f32` or `f64`) leaves, as required for `.lay` `reduce2dWith:init:into:` accumulators (§4.2).
func IsLayFloatOnlyValueShape(shapeMap map[string]ast.ShapeDecl, s Shape) bool {
	if !IsLayValueShape(shapeMap, s) {
		return false
	}
	hasFloat := false
	var check func(sh Shape) bool
	check = func(sh Shape) bool {
		switch sh.Kind {
		case KindFloat, KindFloat64:
			hasFloat = true
			return true
		case KindPair:
			return check(*sh.Left) && check(*sh.Right)
		case KindShape:
			for _, sl := range sh.SlotShapes {
				if !check(sl) {
					return false
				}
			}
			return true
		case KindArray:
			return sh.ArrayLen > 0 && sh.Elem != nil && check(*sh.Elem)
		default:
			return false
		}
	}
	return check(s) && hasFloat
}

// FlattenLayValueLeaves returns the deterministic concrete scalar leaf kinds and diagnostic labels of `s`.
func FlattenLayValueLeaves(s Shape, prefix string) ([]Kind, []string) {
	var kinds []Kind
	var labels []string
	var rec func(sh Shape, p string)
	rec = func(sh Shape, p string) {
		switch sh.Kind {
		case KindFloat, KindFloat64, KindInt, KindBool, KindZeroCot:
			kinds = append(kinds, sh.Kind)
			labels = append(labels, p)
		case KindFloatLit:
			kinds = append(kinds, KindFloat)
			labels = append(labels, p)
		case KindPair:
			rec(*sh.Left, p+".0")
			rec(*sh.Right, p+".1")
		case KindShape:
			for i, sl := range sh.SlotShapes {
				rec(sl, p+"."+sh.SlotNames[i])
			}
		case KindArray:
			for i := 0; i < sh.ArrayLen; i++ {
				rec(*sh.Elem, fmt.Sprintf("%s[%d]", p, i))
			}
		}
	}
	rec(s, prefix)
	return kinds, labels
}

type assocNodeTag int

const (
	assocElemOnly assocNodeTag = iota
	assocAccLeaf
	assocAdd
	assocBoolAnd
	assocBoolOr
	assocCmpAccCand // comparison between `AccLeaf(keyLeaf)` and `candKeyExpr`
	assocSelect
	assocTainted
)

type assocCmpDir int

const (
	assocCmpAccGtCand assocCmpDir = iota // `acc_k > cand` or `acc_k >= cand`
	assocCmpAccLtCand                    // `acc_k < cand` or `acc_k <= cand`
)

type layAssocVal struct {
	shape Shape

	// Compound values (`KindPair`, `KindShape`, literal `KindArray`, or `KindQuot`):
	left      *layAssocVal
	right     *layAssocVal
	fields    []layAssocVal
	elems     []layAssocVal
	quotPars  []string
	quotBody  *ast.Body
	quotEnv   *layAssocEnv

	// Scalar leaf fields:
	tag         assocNodeTag
	expr        ast.Expr // for assocElemOnly, assocAdd (delta), assocBoolAnd/Or (pred), assocSelect (cand)
	leafIdx     int      // for assocAccLeaf, assocAdd, assocBoolAnd, assocBoolOr, assocSelect
	keyLeaf       int      // for assocCmpAccCand & assocSelect
	candKeyExpr   ast.Expr // for assocCmpAccCand & assocSelect
	cmpDir        assocCmpDir
	cmpTrueOnTie  bool          // true when comparison operator is `<=` or `>=`
	selOp         LayFoldOpKind // LayFoldSelectMax or LayFoldSelectMin
	tieHigh       bool          // true when equal-key ties select the candidate (higher index)
	hasFilter     bool
	filterExpr  ast.Expr
	lazyGuard   bool
	taintReason string
}

type layAssocEnv struct {
	vars    map[string]layAssocVal
	hasSelf bool
	self    layAssocVal
}

func (e *layAssocEnv) clone() *layAssocEnv {
	cp := &layAssocEnv{
		vars:    make(map[string]layAssocVal, len(e.vars)),
		hasSelf: e.hasSelf,
		self:    e.self,
	}
	for k, v := range e.vars {
		cp.vars[k] = v
	}
	return cp
}

func assocScalarZeroExpr(k Kind) ast.Expr {
	switch k {
	case KindFloat64:
		return astUnary(astFloat(0.0), "f64")
	case KindFloat, KindFloatLit:
		return astFloat(0.0)
	case KindInt:
		return astInt(0)
	case KindBool:
		return astBool(false)
	case KindZeroCot:
		return astZeroCot()
	default:
		return astFloat(0.0)
	}
}

func makeAssocAccVal(s Shape, nextLeaf *int) layAssocVal {
	switch s.Kind {
	case KindPair:
		l := makeAssocAccVal(*s.Left, nextLeaf)
		r := makeAssocAccVal(*s.Right, nextLeaf)
		return layAssocVal{shape: s, left: &l, right: &r}
	case KindShape:
		flds := make([]layAssocVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = makeAssocAccVal(sl, nextLeaf)
		}
		return layAssocVal{shape: s, fields: flds}
	case KindArray:
		els := make([]layAssocVal, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			els[i] = makeAssocAccVal(*s.Elem, nextLeaf)
		}
		return layAssocVal{shape: s, elems: els}
	case KindZeroCot:
		k := *nextLeaf
		*nextLeaf++
		return layAssocVal{shape: s, tag: assocElemOnly, expr: astZeroCot(), leafIdx: k}
	default:
		k := *nextLeaf
		*nextLeaf++
		return layAssocVal{shape: s, tag: assocAccLeaf, leafIdx: k}
	}
}

func makeAssocElemVal(s Shape, expr ast.Expr) layAssocVal {
	switch s.Kind {
	case KindPair:
		// Unpack right-nested tuple via synthesized projections? We cannot project anonymous tuples with unary sends,
		// so bind or project via inline destructure block `[ | a b | { a. b } := expr. a ]`!
		lExpr := astUnary(astBlock(nil, ast.Body{
			Temps:   []string{"assocl", "assocr"},
			Assigns: []ast.AssignStmt{{TuplePat: []string{"assocl", "assocr"}, Value: expr}},
			Result:  astIdent("assocl"),
		}), "value")
		rExpr := astUnary(astBlock(nil, ast.Body{
			Temps:   []string{"assocl", "assocr"},
			Assigns: []ast.AssignStmt{{TuplePat: []string{"assocl", "assocr"}, Value: expr}},
			Result:  astIdent("assocr"),
		}), "value")
		l := makeAssocElemVal(*s.Left, lExpr)
		r := makeAssocElemVal(*s.Right, rExpr)
		return layAssocVal{shape: s, left: &l, right: &r}
	case KindShape:
		flds := make([]layAssocVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = makeAssocElemVal(sl, astUnary(expr, s.SlotNames[i]))
		}
		return layAssocVal{shape: s, fields: flds}
	case KindArray:
		els := make([]layAssocVal, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			els[i] = makeAssocElemVal(*s.Elem, astKw(expr, []string{"at:"}, []ast.Expr{astInt(i)}))
		}
		return layAssocVal{shape: s, elems: els}
	default:
		return layAssocVal{shape: s, tag: assocElemOnly, expr: expr}
	}
}

func makeAssocTaintedVal(s Shape, reason string) layAssocVal {
	switch s.Kind {
	case KindPair:
		l := makeAssocTaintedVal(*s.Left, reason)
		r := makeAssocTaintedVal(*s.Right, reason)
		return layAssocVal{shape: s, left: &l, right: &r}
	case KindShape:
		flds := make([]layAssocVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = makeAssocTaintedVal(sl, reason)
		}
		return layAssocVal{shape: s, fields: flds}
	case KindArray:
		els := make([]layAssocVal, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			els[i] = makeAssocTaintedVal(*s.Elem, reason)
		}
		return layAssocVal{shape: s, elems: els}
	default:
		return layAssocVal{shape: s, tag: assocTainted, taintReason: reason}
	}
}

func flattenAssocScalars(v layAssocVal, out *[]layAssocVal) {
	switch v.shape.Kind {
	case KindPair:
		flattenAssocScalars(*v.left, out)
		flattenAssocScalars(*v.right, out)
	case KindShape:
		for _, f := range v.fields {
			flattenAssocScalars(f, out)
		}
	case KindArray:
		for _, el := range v.elems {
			flattenAssocScalars(el, out)
		}
	default:
		*out = append(*out, v)
	}
}

func assocCondExpr(cond, tExpr, fExpr ast.Expr, lazy bool) ast.Expr {
	if lazy {
		return astKw(cond, []string{"ifTrue:", "ifFalse:"}, []ast.Expr{
			astBlock(nil, ast.Body{Result: tExpr}),
			astBlock(nil, ast.Body{Result: fExpr}),
		})
	}
	return astKw(cond, []string{"select:", "else:"}, []ast.Expr{tExpr, fExpr})
}

func castAssocPrecision(shapeMap map[string]ast.ShapeDecl, v layAssocVal, toF64 bool, topLevel bool) (layAssocVal, error) {
	newSh, err := CastShapeFloatPrec(shapeMap, v.shape, toF64, topLevel)
	if err != nil {
		return layAssocVal{}, err
	}
	op := "f32"
	if toF64 {
		op = "f64"
	}
	switch v.shape.Kind {
	case KindPair:
		l, err := castAssocPrecision(shapeMap, *v.left, toF64, false)
		if err != nil {
			return layAssocVal{}, err
		}
		r, err := castAssocPrecision(shapeMap, *v.right, toF64, false)
		if err != nil {
			return layAssocVal{}, err
		}
		return layAssocVal{shape: newSh, left: &l, right: &r}, nil
	case KindShape:
		flds := make([]layAssocVal, len(v.fields))
		for i := range v.fields {
			if !v.fields[i].shape.Equal(newSh.SlotShapes[i]) {
				cf, err := castAssocPrecision(shapeMap, v.fields[i], toF64, false)
				if err != nil {
					return layAssocVal{}, err
				}
				flds[i] = cf
			} else {
				flds[i] = v.fields[i]
			}
		}
		return layAssocVal{shape: newSh, fields: flds}, nil
	case KindArray:
		els := make([]layAssocVal, len(v.elems))
		for i := range v.elems {
			ce, err := castAssocPrecision(shapeMap, v.elems[i], toF64, false)
			if err != nil {
				return layAssocVal{}, err
			}
			els[i] = ce
		}
		return layAssocVal{shape: newSh, elems: els}, nil
	default:
		if v.shape.Equal(newSh) && v.shape.Kind != KindFloatLit {
			return v, nil
		}
		if v.tag == assocElemOnly {
			return layAssocVal{shape: newSh, tag: assocElemOnly, expr: astUnary(v.expr, op)}, nil
		}
		return layAssocVal{shape: newSh, tag: assocTainted, taintReason: fmt.Sprintf("precision cast %q on accumulator value", op)}, nil
	}
}

func coerceAssocValToShape(v layAssocVal, target Shape) layAssocVal {
	if v.shape.Equal(target) {
		return v
	}
	switch target.Kind {
	case KindFloat64:
		if v.shape.Kind == KindFloatLit && v.tag == assocElemOnly {
			return layAssocVal{shape: target, tag: assocElemOnly, expr: astUnary(v.expr, "f64")}
		}
	case KindFloat:
		if v.shape.Kind == KindFloatLit && v.tag == assocElemOnly {
			return layAssocVal{shape: target, tag: assocElemOnly, expr: v.expr}
		}
	case KindPair:
		if v.shape.Kind == KindPair {
			l := coerceAssocValToShape(*v.left, *target.Left)
			r := coerceAssocValToShape(*v.right, *target.Right)
			return layAssocVal{shape: target, left: &l, right: &r}
		}
	case KindShape:
		if v.shape.Kind == KindShape && len(v.fields) == len(target.SlotShapes) {
			flds := make([]layAssocVal, len(v.fields))
			for i := range v.fields {
				flds[i] = coerceAssocValToShape(v.fields[i], target.SlotShapes[i])
			}
			return layAssocVal{shape: target, fields: flds}
		}
	case KindArray:
		if v.shape.Kind == KindArray && len(v.elems) == target.ArrayLen {
			els := make([]layAssocVal, len(v.elems))
			for i := range v.elems {
				els[i] = coerceAssocValToShape(v.elems[i], *target.Elem)
			}
			return layAssocVal{shape: target, elems: els}
		}
	}
	return v
}

func mergeAssocCond(cond, tVal, fVal layAssocVal, lazy bool) (layAssocVal, error) {
	uSh, ok := UnifyShapes(tVal.shape, fVal.shape)
	if !ok {
		return layAssocVal{}, fmt.Errorf("conditional branch type mismatch: %s vs %s", tVal.shape.String(), fVal.shape.String())
	}
	tVal = coerceAssocValToShape(tVal, uSh)
	fVal = coerceAssocValToShape(fVal, uSh)

	var mergeRec func(tv, fv layAssocVal) layAssocVal
	mergeRec = func(tv, fv layAssocVal) layAssocVal {
		switch tv.shape.Kind {
		case KindPair:
			l := mergeRec(*tv.left, *fv.left)
			r := mergeRec(*tv.right, *fv.right)
			return layAssocVal{shape: tv.shape, left: &l, right: &r}
		case KindShape:
			flds := make([]layAssocVal, len(tv.fields))
			for i := range tv.fields {
				flds[i] = mergeRec(tv.fields[i], fv.fields[i])
			}
			return layAssocVal{shape: tv.shape, fields: flds}
		case KindArray:
			els := make([]layAssocVal, len(tv.elems))
			for i := range tv.elems {
				els[i] = mergeRec(tv.elems[i], fv.elems[i])
			}
			return layAssocVal{shape: tv.shape, elems: els}
		}

		// Scalar leaf merge:
		if cond.tag == assocElemOnly {
			cExpr := cond.expr
			// 1. Both ElemOnly:
			if tv.tag == assocElemOnly && fv.tag == assocElemOnly {
				return layAssocVal{
					shape: tv.shape,
					tag:   assocElemOnly,
					expr:  assocCondExpr(cExpr, tv.expr, fv.expr, lazy),
				}
			}
			// 2. Identity-additive (`AccAdd` / `AccLeaf` on same leaf):
			tIsAcc, tLeaf, tDelta := asAssocAddLeaf(tv)
			fIsAcc, fLeaf, fDelta := asAssocAddLeaf(fv)
			if tIsAcc && fIsAcc && tLeaf == fLeaf {
				if tv.tag == assocAccLeaf && fv.tag == assocAccLeaf {
					return tv
				}
				return layAssocVal{
					shape:     tv.shape,
					tag:       assocAdd,
					leafIdx:   tLeaf,
					expr:      assocCondExpr(cExpr, tDelta, fDelta, lazy),
					lazyGuard: lazy || tv.lazyGuard || fv.lazyGuard,
				}
			}
			// 3. Boolean `&` / `|` on same leaf:
			if tv.shape.Kind == KindBool {
				if (tv.tag == assocBoolAnd || tv.tag == assocAccLeaf) && (fv.tag == assocBoolAnd || fv.tag == assocAccLeaf) {
					tl, tp := tv.leafIdx, tv.expr
					if tv.tag == assocAccLeaf {
						tp = astBool(true)
					}
					fl, fp := fv.leafIdx, fv.expr
					if fv.tag == assocAccLeaf {
						fp = astBool(true)
					}
					if tl == fl && (tv.tag == assocBoolAnd || fv.tag == assocBoolAnd) {
						return layAssocVal{
							shape:     tv.shape,
							tag:       assocBoolAnd,
							leafIdx:   tl,
							expr:      assocCondExpr(cExpr, tp, fp, lazy),
							lazyGuard: tv.lazyGuard || fv.lazyGuard,
						}
					}
				}
				if (tv.tag == assocBoolOr || tv.tag == assocAccLeaf) && (fv.tag == assocBoolOr || fv.tag == assocAccLeaf) {
					tl, tp := tv.leafIdx, tv.expr
					if tv.tag == assocAccLeaf {
						tp = astBool(false)
					}
					fl, fp := fv.leafIdx, fv.expr
					if fv.tag == assocAccLeaf {
						fp = astBool(false)
					}
					if tl == fl && (tv.tag == assocBoolOr || fv.tag == assocBoolOr) {
						return layAssocVal{
							shape:     tv.shape,
							tag:       assocBoolOr,
							leafIdx:   tl,
							expr:      assocCondExpr(cExpr, tp, fp, lazy),
							lazyGuard: tv.lazyGuard || fv.lazyGuard,
						}
					}
				}
			}
			// 4. Filtered selection (`cond(a) select: selNode else: AccLeaf(j)` or `cond(a) select: AccLeaf(j) else: selNode`):
			if tv.tag == assocSelect && fv.tag == assocAccLeaf && tv.leafIdx == fv.leafIdx {
				filt := cExpr
				if tv.hasFilter {
					filt = astBin(cExpr, "&", tv.filterExpr)
				}
				out := tv
				out.hasFilter = true
				out.filterExpr = filt
				out.lazyGuard = out.lazyGuard || lazy
				return out
			}
			if fv.tag == assocSelect && tv.tag == assocAccLeaf && fv.leafIdx == tv.leafIdx {
				notC := astUnary(cExpr, "not")
				filt := notC
				if fv.hasFilter {
					filt = astBin(notC, "&", fv.filterExpr)
				}
				out := fv
				out.hasFilter = true
				out.filterExpr = filt
				out.lazyGuard = out.lazyGuard || lazy
				return out
			}
		}

		// 5. `AccLeaf(keyLeaf) cmp candKey` selecting between `AccLeaf(j)` and `ElemOnly(cand_j)`:
		if cond.tag == assocCmpAccCand {
			if tv.tag == assocAccLeaf && fv.tag == assocElemOnly {
				op := LayFoldSelectMax
				if cond.cmpDir == assocCmpAccLtCand {
					op = LayFoldSelectMin
				}
				return layAssocVal{
					shape:       tv.shape,
					tag:         assocSelect,
					leafIdx:     tv.leafIdx,
					keyLeaf:     cond.keyLeaf,
					candKeyExpr: cond.candKeyExpr,
					selOp:       op,
					tieHigh:     !cond.cmpTrueOnTie,
					expr:        fv.expr,
					lazyGuard:   lazy,
				}
			}
			if tv.tag == assocElemOnly && fv.tag == assocAccLeaf {
				op := LayFoldSelectMin
				if cond.cmpDir == assocCmpAccLtCand {
					op = LayFoldSelectMax
				}
				return layAssocVal{
					shape:       tv.shape,
					tag:         assocSelect,
					leafIdx:     fv.leafIdx,
					keyLeaf:     cond.keyLeaf,
					candKeyExpr: cond.candKeyExpr,
					selOp:       op,
					tieHigh:     cond.cmpTrueOnTie,
					expr:        tv.expr,
					lazyGuard:   lazy,
				}
			}
		}

		// 5b. Short-circuit boolean conjunction/disjunction (`acc ifTrue: [ pred(a) ] ifFalse: [ false ]` or `acc ifTrue: [ true ] ifFalse: [ pred(a) ]`):
		if tv.shape.Kind == KindBool {
			if (cond.tag == assocAccLeaf || cond.tag == assocBoolAnd) &&
				tv.tag == assocElemOnly && fv.tag == assocElemOnly &&
				fv.expr.Kind == ast.ExprBool && !fv.expr.BoolVal {
				pred := tv.expr
				lg := lazy
				if cond.tag == assocBoolAnd {
					pred = assocCondExpr(cond.expr, tv.expr, astBool(false), lazy)
					lg = cond.lazyGuard
				}
				return layAssocVal{
					shape:     ScalarShape(KindBool),
					tag:       assocBoolAnd,
					leafIdx:   cond.leafIdx,
					expr:      pred,
					lazyGuard: lg,
				}
			}
			if (cond.tag == assocAccLeaf || cond.tag == assocBoolOr) &&
				tv.tag == assocElemOnly && fv.tag == assocElemOnly &&
				tv.expr.Kind == ast.ExprBool && tv.expr.BoolVal {
				pred := fv.expr
				lg := lazy
				if cond.tag == assocBoolOr {
					pred = assocCondExpr(cond.expr, astBool(true), fv.expr, lazy)
					lg = cond.lazyGuard
				}
				return layAssocVal{
					shape:     ScalarShape(KindBool),
					tag:       assocBoolOr,
					leafIdx:   cond.leafIdx,
					expr:      pred,
					lazyGuard: lg,
				}
			}
		}

		return layAssocVal{
			shape:       tv.shape,
			tag:         assocTainted,
			taintReason: "conditional mixes accumulator and non-accumulator values outside an associative additive, boolean, or max/min selection pattern",
		}
	}

	return mergeRec(tVal, fVal), nil
}

func asAssocAddLeaf(v layAssocVal) (ok bool, leaf int, delta ast.Expr) {
	if v.shape.Kind != KindFloat && v.shape.Kind != KindFloat64 && v.shape.Kind != KindInt {
		return false, -1, ast.Expr{}
	}
	switch v.tag {
	case assocAccLeaf:
		return true, v.leafIdx, assocScalarZeroExpr(v.shape.Kind)
	case assocAdd:
		return true, v.leafIdx, v.expr
	}
	return false, -1, ast.Expr{}
}

// AnalyzeLayAssociativeFold verifies that a `.lay` `inject:into:` block `[ :accParam :elemParam | blockBody ]`
// is associative across all scalar leaves of `accShape` (§4.2) and extracts its `LayFoldPlan`.
func AnalyzeLayAssociativeFold(
	c *ast.Corpus,
	accShape Shape,
	elemShape Shape,
	accParam string,
	elemParam string,
	blockBody ast.Body,
	capNames []string,
	capShapes []Shape,
) (*LayFoldPlan, error) {
	shapeMap := c.ShapeMap()
	accConcrete := DefaultConcreteShape(accShape)
	elemConcrete := DefaultConcreteShape(elemShape)
	if !IsLayValueShape(shapeMap, accConcrete) {
		return nil, fmt.Errorf(".lay inject:into: accumulator must be a per-thread value type (got %s)", accShape.String())
	}
	if !IsLayValueShape(shapeMap, elemConcrete) {
		return nil, fmt.Errorf(".lay inject:into: element must be a per-thread value type (got %s)", elemShape.String())
	}

	// First run `.lam` PartialEvalBody to verify full `.lam` type safety & absence of unconditional compile-time faults.
	peNames := append([]string{accParam, elemParam}, capNames...)
	peShapes := append([]Shape{accConcrete, elemConcrete}, capShapes...)
	if _, err := PartialEvalBody(c, blockBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   false,
		ReturnShape:              &accConcrete,
		ForbidRuntimeBufferLoops: true,
	}); err != nil {
		return nil, fmt.Errorf("in .lay inject:into: block: %w", err)
	}

	leafKinds, leafLabels := FlattenLayValueLeaves(accConcrete, accParam)
	nextLeaf := 0
	accVal := makeAssocAccVal(accConcrete, &nextLeaf)
	elemVal := makeAssocElemVal(elemConcrete, astIdent(elemParam))

	env := &layAssocEnv{
		vars: map[string]layAssocVal{
			accParam:  accVal,
			elemParam: elemVal,
		},
	}
	for i, cn := range capNames {
		cs := DefaultConcreteShape(capShapes[i])
		if cs.Kind == KindArray && cs.ArrayLen == 0 {
			// Read-only captured `.lay` buffer handle (`at:` / `length` supported on ElemOnly indices).
			env.vars[cn] = layAssocVal{shape: cs, tag: assocElemOnly, expr: astIdent(cn)}
		} else {
			env.vars[cn] = makeAssocElemVal(cs, astIdent(cn))
		}
	}

	constCache := map[string]layAssocVal{}
	modMethods := c.ModuleMethodMap()

	var evalBody func(b ast.Body, e *layAssocEnv) (layAssocVal, error)
	var evalExpr func(ex ast.Expr, e *layAssocEnv) (layAssocVal, error)

	evalBody = func(b ast.Body, e *layAssocEnv) (layAssocVal, error) {
		scope := e.clone()
		for _, a := range b.Assigns {
			v, err := evalExpr(a.Value, scope)
			if err != nil {
				return layAssocVal{}, err
			}
			if a.Var != "" {
				scope.vars[a.Var] = v
			} else {
				cur := v
				for i := 0; i < len(a.TuplePat); i++ {
					if i < len(a.TuplePat)-1 {
						if cur.shape.Kind != KindPair || cur.left == nil || cur.right == nil {
							return layAssocVal{}, fmt.Errorf("tuple destructuring expects Tuple, got %s", cur.shape.String())
						}
						scope.vars[a.TuplePat[i]] = *cur.left
						cur = *cur.right
					} else {
						scope.vars[a.TuplePat[i]] = cur
					}
				}
			}
		}
		return evalExpr(b.Result, scope)
	}

	evalExpr = func(ex ast.Expr, e *layAssocEnv) (layAssocVal, error) {
		switch ex.Kind {
		case ast.ExprInt:
			return layAssocVal{shape: ScalarShape(KindInt), tag: assocElemOnly, expr: ex}, nil
		case ast.ExprFloat:
			return layAssocVal{shape: ScalarShape(KindFloatLit), tag: assocElemOnly, expr: ex}, nil
		case ast.ExprBool:
			return layAssocVal{shape: ScalarShape(KindBool), tag: assocElemOnly, expr: ex}, nil
		case ast.ExprZeroCot:
			return layAssocVal{shape: ScalarShape(KindZeroCot), tag: assocElemOnly, expr: ex}, nil
		case ast.ExprSelf:
			if !e.hasSelf {
				return layAssocVal{}, fmt.Errorf("unbound self")
			}
			return e.self, nil
		case ast.ExprIdent:
			if ex.IsConst {
				if cv, ok := constCache[ex.Sym]; ok {
					return cv, nil
				}
				cd, ok := c.ConstMap()[ex.Sym]
				if !ok {
					return layAssocVal{}, fmt.Errorf("unknown constant %q", ex.Sym)
				}
				cv, err := evalExpr(cd.Value, &layAssocEnv{vars: map[string]layAssocVal{}})
				if err != nil {
					return layAssocVal{}, err
				}
				// Reference the top-level constant symbol directly on ElemOnly values.
				cv = makeAssocElemVal(DefaultConcreteShape(cv.shape), ast.Expr{Kind: ast.ExprIdent, Sym: ex.Sym, IsConst: true})
				constCache[ex.Sym] = cv
				return cv, nil
			}
			v, ok := e.vars[ex.Sym]
			if !ok {
				return layAssocVal{}, fmt.Errorf("unbound identifier %q", ex.Sym)
			}
			return v, nil
		case ast.ExprTuple:
			cur, err := evalExpr(ex.Tuple[len(ex.Tuple)-1], e)
			if err != nil {
				return layAssocVal{}, err
			}
			for i := len(ex.Tuple) - 2; i >= 0; i-- {
				lhs, err := evalExpr(ex.Tuple[i], e)
				if err != nil {
					return layAssocVal{}, err
				}
				l, r := lhs, cur
				cur = layAssocVal{shape: PairShape(l.shape, r.shape), left: &l, right: &r}
			}
			return cur, nil
		case ast.ExprBlock:
			return layAssocVal{
				shape:    Shape{Kind: KindQuot},
				quotPars: ex.BlockPars,
				quotBody: ex.BlockBody,
				quotEnv:  e.clone(),
			}, nil

		case ast.ExprSend:
			switch ex.SendKind {
			case ast.SendShapeCtor:
				sd, ok := shapeMap[ex.TargetShape]
				if !ok {
					return layAssocVal{}, fmt.Errorf("unknown shape %q", ex.TargetShape)
				}
				args := make([]layAssocVal, len(ex.Args))
				argShapes := make([]Shape, len(ex.Args))
				for i, a := range ex.Args {
					av, err := evalExpr(a, e)
					if err != nil {
						return layAssocVal{}, err
					}
					args[i] = av
					argShapes[i] = av.shape
				}
				sh, err := ConstructNominalShape(shapeMap, sd, argShapes)
				if err != nil {
					return layAssocVal{}, err
				}
				for i := range args {
					args[i] = coerceAssocValToShape(args[i], sh.SlotShapes[i])
				}
				return layAssocVal{shape: sh, fields: args}, nil

			case ast.SendShapeFromTuple:
				sd, ok := shapeMap[ex.TargetShape]
				if !ok {
					return layAssocVal{}, fmt.Errorf("unknown shape %q", ex.TargetShape)
				}
				tup, err := evalExpr(ex.Args[0], e)
				if err != nil {
					return layAssocVal{}, err
				}
				args := make([]layAssocVal, len(sd.Slots))
				argShapes := make([]Shape, len(sd.Slots))
				cur := tup
				for i := 0; i < len(sd.Slots); i++ {
					if i < len(sd.Slots)-1 {
						if cur.shape.Kind != KindPair {
							return layAssocVal{}, fmt.Errorf("%s fromTuple: arity mismatch", sd.Name)
						}
						args[i] = *cur.left
						argShapes[i] = cur.left.shape
						cur = *cur.right
					} else {
						args[i] = cur
						argShapes[i] = cur.shape
					}
				}
				sh, err := ConstructNominalShape(shapeMap, sd, argShapes)
				if err != nil {
					return layAssocVal{}, err
				}
				for i := range args {
					args[i] = coerceAssocValToShape(args[i], sh.SlotShapes[i])
				}
				return layAssocVal{shape: sh, fields: args}, nil

			case ast.SendModuleMethod:
				mk := ex.TargetModule + "." + ex.Selector
				md, ok := modMethods[mk]
				if !ok {
					return layAssocVal{}, fmt.Errorf("unknown module method %q", mk)
				}
				if md.IsLay {
					return layAssocVal{}, fmt.Errorf("per-thread .lay inject:into: block cannot invoke .lay stage method %q", mk)
				}
				callee := &layAssocEnv{vars: make(map[string]layAssocVal, len(md.Params))}
				for i, p := range md.Params {
					av, err := evalExpr(ex.Args[i], e)
					if err != nil {
						return layAssocVal{}, err
					}
					callee.vars[p] = av
				}
				return evalBody(md.Body, callee)
			}

			if ast.IsLayOnlySelector(ex.Selector) {
				return layAssocVal{}, fmt.Errorf("per-thread .lay inject:into: block cannot invoke .lay stage primitive %q", ex.Selector)
			}

			recv, err := evalExpr(*ex.Receiver, e)
			if err != nil {
				return layAssocVal{}, err
			}

			// Lazy `ifTrue:ifFalse:` evaluates block arguments rather than value arguments:
			if recv.shape.Kind == KindBool && ex.Selector == "ifTrue:ifFalse:" && len(ex.Args) == 2 {
				tb, err := evalExpr(ex.Args[0], e)
				if err != nil {
					return layAssocVal{}, err
				}
				fb, err := evalExpr(ex.Args[1], e)
				if err != nil {
					return layAssocVal{}, err
				}
				if tb.shape.Kind != KindQuot || fb.shape.Kind != KindQuot || len(tb.quotPars) != 0 || len(fb.quotPars) != 0 {
					return layAssocVal{}, fmt.Errorf("ifTrue:ifFalse: expects 0-arg blocks")
				}
				tv, err := evalBody(*tb.quotBody, tb.quotEnv)
				if err != nil {
					return layAssocVal{}, err
				}
				fv, err := evalBody(*fb.quotBody, fb.quotEnv)
				if err != nil {
					return layAssocVal{}, err
				}
				return mergeAssocCond(recv, tv, fv, true)
			}

			args := make([]layAssocVal, len(ex.Args))
			for i, a := range ex.Args {
				av, err := evalExpr(a, e)
				if err != nil {
					return layAssocVal{}, err
				}
				args[i] = av
			}

			// Block unquoting (`value`, `value:`, `value:value:`):
			if recv.shape.Kind == KindQuot {
				if (ex.Selector == "value" && len(args) == 0) ||
					(ex.Selector == "value:" && len(args) == 1) ||
					(ex.Selector == "value:value:" && len(args) == 2) {
					if len(recv.quotPars) != len(args) {
						return layAssocVal{}, fmt.Errorf("%s expects %d block parameters", ex.Selector, len(args))
					}
					qe := recv.quotEnv.clone()
					for i, p := range recv.quotPars {
						qe.vars[p] = args[i]
					}
					return evalBody(*recv.quotBody, qe)
				}
			}

			// Shape slot read & `asTuple`:
			if recv.shape.Kind == KindShape {
				if idx := recv.shape.SlotIndex(ex.Selector); idx >= 0 && len(args) == 0 {
					return recv.fields[idx], nil
				}
				if ex.Selector == "asTuple" && len(args) == 0 && len(recv.fields) >= 2 {
					cur := recv.fields[len(recv.fields)-1]
					for i := len(recv.fields) - 2; i >= 0; i-- {
						l, r := recv.fields[i], cur
						cur = layAssocVal{shape: PairShape(l.shape, r.shape), left: &l, right: &r}
					}
					return cur, nil
				}
			}

			// User instance method dispatch:
			if md, ok := c.LookupInstanceMethod(recv.shape.ReceiverTypeName(), ex.Selector); ok {
				if md.IsLay {
					return layAssocVal{}, fmt.Errorf("per-thread .lay inject:into: block cannot invoke .lay stage method %q", md.Key())
				}
				callee := &layAssocEnv{
					vars:    make(map[string]layAssocVal, len(md.Params)),
					hasSelf: true,
					self:    recv,
				}
				for i, p := range md.Params {
					callee.vars[p] = args[i]
				}
				return evalBody(md.Body, callee)
			}

			// Precision casts `f32` / `f64`:
			if (ex.Selector == "f32" || ex.Selector == "f64") && len(args) == 0 {
				return castAssocPrecision(shapeMap, recv, ex.Selector == "f64", true)
			}

			// `select:else:`:
			if recv.shape.Kind == KindBool && ex.Selector == "select:else:" && len(args) == 2 {
				return mergeAssocCond(recv, args[0], args[1], false)
			}

			// Array primitives inside per-thread block (literal-sized `.lam` arrays or read-only captured buffer `at:`/`length`):
			if recv.shape.Kind == KindArray {
				return evalAssocArrayPrim(recv, ex, args, evalBody)
			}
			if recv.shape.Kind == KindInt && ex.Selector == "iota" && len(args) == 0 {
				if ex.Receiver.Kind != ast.ExprInt || ex.Receiver.IntVal <= 0 {
					return layAssocVal{}, fmt.Errorf("iota inside .lam block requires a positive integer literal")
				}
				n := int(ex.Receiver.IntVal)
				els := make([]layAssocVal, n)
				for i := 0; i < n; i++ {
					els[i] = layAssocVal{shape: ScalarShape(KindInt), tag: assocElemOnly, expr: astInt(i)}
				}
				return layAssocVal{shape: ArrayShape(n, ScalarShape(KindInt)), elems: els}, nil
			}

			// Scalar primitives:
			return evalAssocScalarPrim(recv, ex.Selector, args)
		}
		return layAssocVal{}, fmt.Errorf("unsupported expression in .lay inject:into: analysis")
	}

	res, err := evalBody(blockBody, env)
	if err != nil {
		return nil, err
	}
	res = coerceAssocValToShape(res, accConcrete)

	var leaves []layAssocVal
	flattenAssocScalars(res, &leaves)
	if len(leaves) != len(leafKinds) {
		return nil, fmt.Errorf(".lay inject:into: internal leaf count mismatch (%d vs %d)", len(leaves), len(leafKinds))
	}

	rules := make([]LayFoldLeafRule, len(leaves))
	hasSelection := false
	for k, lv := range leaves {
		lk := leafKinds[k]
		lbl := leafLabels[k]
		if lk == KindZeroCot {
			rules[k] = LayFoldLeafRule{Op: LayFoldNoop, LeafKind: lk, Label: lbl, MapSlot: -1, FilterSlot: -1}
			continue
		}
		switch lv.tag {
		case assocAccLeaf:
			if lv.leafIdx != k {
				return nil, fmt.Errorf(".lay inject:into: non-associative cross-leaf permutation (%s reads %s)",
					lbl, leafLabels[lv.leafIdx])
			}
			rules[k] = LayFoldLeafRule{Op: LayFoldNoop, LeafKind: lk, Label: lbl, MapSlot: -1, FilterSlot: -1}

		case assocAdd:
			if lv.leafIdx != k {
				return nil, fmt.Errorf(".lay inject:into: non-associative cross-leaf sum (%s accumulates %s)",
					lbl, leafLabels[lv.leafIdx])
			}
			rules[k] = LayFoldLeafRule{
				Op:         LayFoldAdd,
				LeafKind:   lk,
				Label:      lbl,
				Expr:       lv.expr,
				LazyGuard:  lv.lazyGuard,
				MapSlot:    -1,
				FilterSlot: -1,
			}

		case assocBoolAnd:
			if lv.leafIdx != k {
				return nil, fmt.Errorf(".lay inject:into: non-associative cross-leaf '&' (%s reads %s)",
					lbl, leafLabels[lv.leafIdx])
			}
			rules[k] = LayFoldLeafRule{
				Op:         LayFoldBoolAnd,
				LeafKind:   lk,
				Label:      lbl,
				Expr:       lv.expr,
				LazyGuard:  lv.lazyGuard,
				MapSlot:    -1,
				FilterSlot: -1,
			}

		case assocBoolOr:
			if lv.leafIdx != k {
				return nil, fmt.Errorf(".lay inject:into: non-associative cross-leaf '|' (%s reads %s)",
					lbl, leafLabels[lv.leafIdx])
			}
			rules[k] = LayFoldLeafRule{
				Op:         LayFoldBoolOr,
				LeafKind:   lk,
				Label:      lbl,
				Expr:       lv.expr,
				LazyGuard:  lv.lazyGuard,
				MapSlot:    -1,
				FilterSlot: -1,
			}

		case assocSelect:
			if lv.leafIdx != k {
				return nil, fmt.Errorf(".lay inject:into: non-associative cross-leaf selection (%s selects %s)",
					lbl, leafLabels[lv.leafIdx])
			}
			hasSelection = true
			rules[k] = LayFoldLeafRule{
				Op:         lv.selOp,
				LeafKind:   lk,
				Label:      lbl,
				Expr:       lv.expr,
				LazyGuard:  lv.lazyGuard,
				KeyLeaf:    lv.keyLeaf,
				TieHigh:    lv.tieHigh,
				HasFilter:  lv.hasFilter,
				FilterExpr: lv.filterExpr,
				MapSlot:    -1,
				FilterSlot: -1,
			}

		case assocElemOnly:
			return nil, fmt.Errorf(".lay inject:into: non-associative overwrite on %s (result ignores accumulator; tree reduction requires associative +, &/|, or max/min selection)", lbl)

		default:
			reason := lv.taintReason
			if reason == "" {
				reason = "non-associative dependence on accumulator"
			}
			return nil, fmt.Errorf(".lay inject:into: non-associative fold on %s (%s)", lbl, reason)
		}
	}

	// Verify key-leaf transitivity for every selection leaf (`rules[keyLeaf]` must perform the exact same
	// max/min selection on `candKeyExpr` with matching filter predicate!).
	for k, r := range rules {
		if r.Op != LayFoldSelectMax && r.Op != LayFoldSelectMin {
			continue
		}
		keyIdx := r.KeyLeaf
		if keyIdx < 0 || keyIdx >= len(rules) {
			return nil, fmt.Errorf(".lay inject:into: invalid selection key on %s", r.Label)
		}
		kr := rules[keyIdx]
		if kr.Op != r.Op || kr.KeyLeaf != keyIdx || (k != keyIdx && kr.TieHigh != r.TieHigh) {
			return nil, fmt.Errorf(".lay inject:into: non-associative selection on %s (key leaf %s does not update with matching max/min comparator and tie-breaking)",
				r.Label, leafLabels[keyIdx])
		}
		if ast.FormatExpr(kr.Expr) != ast.FormatExpr(leaves[k].candKeyExpr) {
			return nil, fmt.Errorf(".lay inject:into: non-associative selection on %s (compared %s against %s, but updated %s with %s)",
				r.Label, leafLabels[keyIdx], ast.FormatExpr(leaves[k].candKeyExpr), leafLabels[keyIdx], ast.FormatExpr(kr.Expr))
		}
		if kr.HasFilter != r.HasFilter || (r.HasFilter && ast.FormatExpr(kr.FilterExpr) != ast.FormatExpr(r.FilterExpr)) {
			return nil, fmt.Errorf(".lay inject:into: selection payload %s and key %s have mismatched filter conditions",
				r.Label, leafLabels[keyIdx])
		}
	}

	plan := &LayFoldPlan{
		AccShape:     accConcrete,
		ElemShape:    elemConcrete,
		AccParam:     accParam,
		ElemParam:    elemParam,
		LeafKinds:    leafKinds,
		LeafLabels:   leafLabels,
		Rules:        rules,
		HasSelection: hasSelection,
	}
	buildLayFoldMapBody(plan)
	return plan, nil
}

func buildLayFoldMapBody(plan *LayFoldPlan) {
	var exprs []ast.Expr
	var shapes []Shape
	filterSlotByCode := map[string]int{}

	for i := range plan.Rules {
		r := &plan.Rules[i]
		if r.Op == LayFoldNoop {
			continue
		}
		valExpr := r.Expr
		if (r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin) && r.HasFilter {
			// Guard candidate evaluation behind `FilterExpr` so filtered-out elements never raise spurious domain/div-zero faults.
			valExpr = assocCondExpr(r.FilterExpr, r.Expr, assocScalarZeroExpr(r.LeafKind), r.LazyGuard)
			code := ast.FormatExpr(r.FilterExpr)
			if slot, ok := filterSlotByCode[code]; ok {
				r.FilterSlot = slot
			} else {
				slot := len(exprs)
				filterSlotByCode[code] = slot
				r.FilterSlot = slot
				exprs = append(exprs, r.FilterExpr)
				shapes = append(shapes, ScalarShape(KindBool))
			}
		}
		r.MapSlot = len(exprs)
		exprs = append(exprs, valExpr)
		shapes = append(shapes, ScalarShape(r.LeafKind))
	}

	plan.MapSlotShapes = shapes
	if len(exprs) == 0 {
		plan.MapOutShape = ScalarShape(KindZeroCot)
		plan.MapBody = ast.Body{Result: astZeroCot()}
		return
	}
	if len(exprs) == 1 {
		plan.MapOutShape = shapes[0]
		plan.MapBody = ast.Body{Result: exprs[0]}
		return
	}
	plan.MapOutShape = TupleShape(shapes)
	plan.MapBody = ast.Body{Result: ast.Expr{Kind: ast.ExprTuple, Tuple: exprs}}
}

func evalAssocArrayPrim(
	recv layAssocVal,
	ex ast.Expr,
	args []layAssocVal,
	evalBody func(b ast.Body, e *layAssocEnv) (layAssocVal, error),
) (layAssocVal, error) {
	// Captured runtime `.lay` buffer handle (`ArrayLen == 0`): supports `length` and `at:` when index is ElemOnly!
	if recv.shape.ArrayLen == 0 {
		switch ex.Selector {
		case "length":
			if len(args) == 0 {
				return layAssocVal{shape: ScalarShape(KindInt), tag: assocElemOnly, expr: astUnary(recv.expr, "length")}, nil
			}
		case "at:":
			if len(args) == 1 {
				if args[0].tag != assocElemOnly {
					return makeAssocTaintedVal(*recv.shape.Elem, "buffer index depends on accumulator"), nil
				}
				return makeAssocElemVal(*recv.shape.Elem, astKw(recv.expr, []string{"at:"}, []ast.Expr{args[0].expr})), nil
			}
		}
		return layAssocVal{}, fmt.Errorf("captured .lay buffer inside inject:into: block only supports read-only 'at:' and 'length' (got %q)", ex.Selector)
	}

	n := len(recv.elems)
	switch ex.Selector {
	case "length":
		return layAssocVal{shape: ScalarShape(KindInt), tag: assocElemOnly, expr: astInt(n)}, nil
	case "at:":
		if ex.Args[0].Kind == ast.ExprInt {
			idx := int(ex.Args[0].IntVal)
			if idx >= 0 && idx < n {
				return recv.elems[idx], nil
			}
		}
		// Dynamic index into literal array: valid if all array elements and index are ElemOnly!
		if args[0].tag != assocElemOnly {
			return makeAssocTaintedVal(*recv.shape.Elem, "array index depends on accumulator"), nil
		}
		var elemExprs []ast.Expr
		allElemOnly := true
		for _, el := range recv.elems {
			exEl, ok := reconstructElemOnlyExpr(el)
			if !ok {
				allElemOnly = false
				break
			}
			elemExprs = append(elemExprs, exEl)
		}
		if !allElemOnly {
			return makeAssocTaintedVal(*recv.shape.Elem, "dynamic 'at:' on accumulator-dependent array"), nil
		}
		// Build bounds-checked select chain for dynamic index so out-of-range indices raise FAULT_OOB:
		cur := elemExprs[n-1]
		for i := n - 2; i >= 0; i-- {
			cur = astKw(astBin(args[0].expr, "=", astInt(i)), []string{"select:", "else:"}, []ast.Expr{elemExprs[i], cur})
		}
		oobTrap := peLazyFaultTrapExpr(DefaultConcreteShape(*recv.shape.Elem), FaultOOB)
		inBounds := astBin(astBin(args[0].expr, ">=", astInt(0)), "&", astBin(args[0].expr, "<", astInt(n)))
		guarded := astKw(inBounds, []string{"ifTrue:", "ifFalse:"}, []ast.Expr{
			astBlock(nil, ast.Body{Result: cur}),
			astBlock(nil, ast.Body{Result: oobTrap}),
		})
		return makeAssocElemVal(*recv.shape.Elem, guarded), nil

	case "rotate:":
		if ex.Args[0].Kind != ast.ExprInt {
			return makeAssocTaintedVal(recv.shape, "non-literal rotate: inside fold"), nil
		}
		k := int(ex.Args[0].IntVal) % n
		if k < 0 {
			k += n
		}
		els := make([]layAssocVal, n)
		for i := 0; i < n; i++ {
			els[i] = recv.elems[(i+k)%n]
		}
		return layAssocVal{shape: recv.shape, elems: els}, nil

	case "sliceFrom:dropLast:":
		if ex.Args[0].Kind != ast.ExprInt || ex.Args[1].Kind != ast.ExprInt {
			return makeAssocTaintedVal(recv.shape, "non-literal slice inside fold"), nil
		}
		s, d := int(ex.Args[0].IntVal), int(ex.Args[1].IntVal)
		if s < 0 || d < 0 || s+d >= n {
			return layAssocVal{}, fmt.Errorf("invalid sliceFrom: %d dropLast: %d on length %d", s, d, n)
		}
		sub := append([]layAssocVal(nil), recv.elems[s:n-d]...)
		return layAssocVal{shape: ArrayShape(len(sub), *recv.shape.Elem), elems: sub}, nil

	case "collect:":
		q := args[0]
		els := make([]layAssocVal, n)
		for i := 0; i < n; i++ {
			qe := q.quotEnv.clone()
			qe.vars[q.quotPars[0]] = recv.elems[i]
			ev, err := evalBody(*q.quotBody, qe)
			if err != nil {
				return layAssocVal{}, err
			}
			els[i] = ev
		}
		elSh := els[0].shape
		for i := 1; i < n; i++ {
			if u, ok := UnifyShapes(elSh, els[i].shape); ok {
				elSh = u
			}
		}
		for i := range els {
			els[i] = coerceAssocValToShape(els[i], elSh)
		}
		return layAssocVal{shape: ArrayShape(n, elSh), elems: els}, nil

	case "with:collect:":
		other, q := args[0], args[1]
		if other.shape.Kind != KindArray || len(other.elems) != n {
			return layAssocVal{}, fmt.Errorf("with:collect: length mismatch")
		}
		els := make([]layAssocVal, n)
		for i := 0; i < n; i++ {
			qe := q.quotEnv.clone()
			qe.vars[q.quotPars[0]] = recv.elems[i]
			qe.vars[q.quotPars[1]] = other.elems[i]
			ev, err := evalBody(*q.quotBody, qe)
			if err != nil {
				return layAssocVal{}, err
			}
			els[i] = ev
		}
		elSh := els[0].shape
		for i := 1; i < n; i++ {
			if u, ok := UnifyShapes(elSh, els[i].shape); ok {
				elSh = u
			}
		}
		for i := range els {
			els[i] = coerceAssocValToShape(els[i], elSh)
		}
		return layAssocVal{shape: ArrayShape(n, elSh), elems: els}, nil

	case "inject:into:":
		cur, q := args[0], args[1]
		for i := 0; i < n; i++ {
			qe := q.quotEnv.clone()
			qe.vars[q.quotPars[0]] = cur
			qe.vars[q.quotPars[1]] = recv.elems[i]
			ev, err := evalBody(*q.quotBody, qe)
			if err != nil {
				return layAssocVal{}, err
			}
			if u, ok := UnifyShapes(cur.shape, ev.shape); ok {
				ev = coerceAssocValToShape(ev, u)
			}
			cur = ev
		}
		return cur, nil

	case "scan:into:":
		cur, q := args[0], args[1]
		els := make([]layAssocVal, n)
		for i := 0; i < n; i++ {
			qe := q.quotEnv.clone()
			qe.vars[q.quotPars[0]] = cur
			qe.vars[q.quotPars[1]] = recv.elems[i]
			ev, err := evalBody(*q.quotBody, qe)
			if err != nil {
				return layAssocVal{}, err
			}
			if u, ok := UnifyShapes(cur.shape, ev.shape); ok {
				ev = coerceAssocValToShape(ev, u)
			}
			cur = ev
			els[i] = cur
		}
		return layAssocVal{shape: ArrayShape(n, cur.shape), elems: els}, nil
	}
	return makeAssocTaintedVal(recv.shape, fmt.Sprintf("unsupported array op %q in fold", ex.Selector)), nil
}

func reconstructElemOnlyExpr(v layAssocVal) (ast.Expr, bool) {
	switch v.shape.Kind {
	case KindPair:
		l, okL := reconstructElemOnlyExpr(*v.left)
		r, okR := reconstructElemOnlyExpr(*v.right)
		if !okL || !okR {
			return ast.Expr{}, false
		}
		return astTuple2(l, r), true
	case KindShape:
		args := make([]ast.Expr, len(v.fields))
		for i, f := range v.fields {
			fe, ok := reconstructElemOnlyExpr(f)
			if !ok {
				return ast.Expr{}, false
			}
			args[i] = fe
		}
		return astShapeCtor(v.shape, args), true
	case KindArray:
		return ast.Expr{}, false
	default:
		if v.tag != assocElemOnly {
			return ast.Expr{}, false
		}
		return v.expr, true
	}
}

func resolveScalarArithKind(a, b Kind, forceFloat bool) Kind {
	if a == KindFloat64 || b == KindFloat64 {
		return KindFloat64
	}
	if a == KindFloat || b == KindFloat {
		return KindFloat
	}
	if a == KindFloatLit || b == KindFloatLit {
		return KindFloatLit
	}
	if forceFloat {
		return KindFloat
	}
	return KindInt
}

func evalAssocScalarPrim(recv layAssocVal, sel string, args []layAssocVal) (layAssocVal, error) {
	// Unary scalar ops:
	if len(args) == 0 {
		switch sel {
		case "negated":
			if recv.tag == assocElemOnly {
				return layAssocVal{shape: recv.shape, tag: assocElemOnly, expr: astUnary(recv.expr, "negated")}, nil
			}
			return layAssocVal{shape: recv.shape, tag: assocTainted, taintReason: "negating accumulator is not associative"}, nil
		case "not":
			if recv.tag == assocElemOnly {
				return layAssocVal{shape: ScalarShape(KindBool), tag: assocElemOnly, expr: astUnary(recv.expr, "not")}, nil
			}
			if recv.tag == assocCmpAccCand {
				invDir := assocCmpAccLtCand
				if recv.cmpDir == assocCmpAccLtCand {
					invDir = assocCmpAccGtCand
				}
				out := recv
				out.cmpDir = invDir
				out.cmpTrueOnTie = !recv.cmpTrueOnTie
				return out, nil
			}
			return layAssocVal{shape: ScalarShape(KindBool), tag: assocTainted, taintReason: "'not' on accumulator boolean is not associative"}, nil
		case "sin", "cos", "exp", "sqrt":
			outK := recv.shape.Kind
			if outK == KindInt {
				outK = KindFloat
			}
			if recv.tag == assocElemOnly {
				return layAssocVal{shape: ScalarShape(outK), tag: assocElemOnly, expr: astUnary(recv.expr, sel)}, nil
			}
			return layAssocVal{shape: ScalarShape(outK), tag: assocTainted, taintReason: fmt.Sprintf("nonlinear %q on accumulator", sel)}, nil
		}
	}

	if len(args) == 1 {
		rhs := args[0]
		switch sel {
		case "+", "-", "*", "/", "%":
			outK := resolveScalarArithKind(recv.shape.Kind, rhs.shape.Kind, false)
			outSh := ScalarShape(outK)
			coerceElem := func(e ast.Expr, have Kind) ast.Expr {
				if outK == KindFloat64 && have == KindInt {
					return astUnary(e, "f64")
				}
				return e
			}
			if recv.tag == assocElemOnly && rhs.tag == assocElemOnly {
				return layAssocVal{shape: outSh, tag: assocElemOnly, expr: astBin(recv.expr, sel, rhs.expr)}, nil
			}
			if sel == "+" {
				if okL, leafL, deltaL := asAssocAddLeaf(recv); okL && rhs.tag == assocElemOnly {
					rhsE := coerceElem(rhs.expr, rhs.shape.Kind)
					var newDelta ast.Expr
					if recv.tag == assocAccLeaf {
						newDelta = rhsE
					} else {
						newDelta = astBin(deltaL, "+", rhsE)
					}
					return layAssocVal{shape: outSh, tag: assocAdd, leafIdx: leafL, expr: newDelta, lazyGuard: recv.lazyGuard}, nil
				}
				if recv.tag == assocElemOnly {
					if okR, leafR, deltaR := asAssocAddLeaf(rhs); okR {
						lhsE := coerceElem(recv.expr, recv.shape.Kind)
						var newDelta ast.Expr
						if rhs.tag == assocAccLeaf {
							newDelta = lhsE
						} else {
							newDelta = astBin(lhsE, "+", deltaR)
						}
						return layAssocVal{shape: outSh, tag: assocAdd, leafIdx: leafR, expr: newDelta, lazyGuard: rhs.lazyGuard}, nil
					}
				}
			}
			if sel == "-" {
				// `acc - delta == acc + (-delta)` is identity-additive, whereas `delta - acc` is NOT associative!
				if okL, leafL, deltaL := asAssocAddLeaf(recv); okL && rhs.tag == assocElemOnly {
					negRhs := astUnary(coerceElem(rhs.expr, rhs.shape.Kind), "negated")
					var newDelta ast.Expr
					if recv.tag == assocAccLeaf {
						newDelta = negRhs
					} else {
						newDelta = astBin(deltaL, "+", negRhs)
					}
					return layAssocVal{shape: outSh, tag: assocAdd, leafIdx: leafL, expr: newDelta, lazyGuard: recv.lazyGuard}, nil
				}
			}
			return layAssocVal{
				shape:       outSh,
				tag:         assocTainted,
				taintReason: fmt.Sprintf("non-associative '%s' involving accumulator", sel),
			}, nil

		case "&", "|":
			outSh := ScalarShape(KindBool)
			if recv.tag == assocElemOnly && rhs.tag == assocElemOnly {
				return layAssocVal{shape: outSh, tag: assocElemOnly, expr: astBin(recv.expr, sel, rhs.expr)}, nil
			}
			wantTag := assocBoolAnd
			if sel == "|" {
				wantTag = assocBoolOr
			}
			isAccBool := func(v layAssocVal) (bool, int, ast.Expr) {
				if v.tag == assocAccLeaf {
					return true, v.leafIdx, ast.Expr{}
				}
				if v.tag == wantTag {
					return true, v.leafIdx, v.expr
				}
				return false, -1, ast.Expr{}
			}
			if okL, leafL, pL := isAccBool(recv); okL && rhs.tag == assocElemOnly {
				pred := rhs.expr
				lg := true
				if recv.tag == wantTag {
					pred = astBin(pL, sel, rhs.expr)
					lg = recv.lazyGuard
				}
				return layAssocVal{shape: outSh, tag: wantTag, leafIdx: leafL, expr: pred, lazyGuard: lg}, nil
			}
			if recv.tag == assocElemOnly {
				if okR, leafR, pR := isAccBool(rhs); okR {
					pred := recv.expr
					if rhs.tag == wantTag {
						pred = astBin(recv.expr, sel, pR)
					}
					return layAssocVal{shape: outSh, tag: wantTag, leafIdx: leafR, expr: pred}, nil
				}
			}
			return layAssocVal{shape: outSh, tag: assocTainted, taintReason: fmt.Sprintf("non-associative '%s' on accumulator", sel)}, nil

		case "=", "~=", "<", ">", "<=", ">=":
			outSh := ScalarShape(KindBool)
			if recv.tag == assocElemOnly && rhs.tag == assocElemOnly {
				return layAssocVal{shape: outSh, tag: assocElemOnly, expr: astBin(recv.expr, sel, rhs.expr)}, nil
			}
			if sel == "<" || sel == "<=" || sel == ">" || sel == ">=" {
				trueOnTie := sel == "<=" || sel == ">="
				if recv.tag == assocAccLeaf && rhs.tag == assocElemOnly {
					dir := assocCmpAccGtCand
					if sel == "<" || sel == "<=" {
						dir = assocCmpAccLtCand
					}
					return layAssocVal{
						shape:        outSh,
						tag:          assocCmpAccCand,
						keyLeaf:      recv.leafIdx,
						candKeyExpr:  coerceCandKeyExpr(rhs.expr, rhs.shape.Kind, recv.shape.Kind),
						cmpDir:       dir,
						cmpTrueOnTie: trueOnTie,
					}, nil
				}
				if recv.tag == assocElemOnly && rhs.tag == assocAccLeaf {
					// `cand > acc` <=> `acc < cand`; `cand < acc` <=> `acc > cand`
					dir := assocCmpAccLtCand
					if sel == "<" || sel == "<=" {
						dir = assocCmpAccGtCand
					}
					return layAssocVal{
						shape:        outSh,
						tag:          assocCmpAccCand,
						keyLeaf:      rhs.leafIdx,
						candKeyExpr:  coerceCandKeyExpr(recv.expr, recv.shape.Kind, rhs.shape.Kind),
						cmpDir:       dir,
						cmpTrueOnTie: trueOnTie,
					}, nil
				}
			}
			return layAssocVal{shape: outSh, tag: assocTainted, taintReason: fmt.Sprintf("comparison '%s' on modified accumulator", sel)}, nil
		}
	}

	return layAssocVal{
		shape:       recv.shape,
		tag:         assocTainted,
		taintReason: fmt.Sprintf("unsupported operation %q on accumulator", sel),
	}, nil
}

func coerceCandKeyExpr(e ast.Expr, haveKind, wantKind Kind) ast.Expr {
	if wantKind == KindFloat64 && haveKind == KindFloatLit {
		return astUnary(e, "f64")
	}
	if (wantKind == KindFloat || wantKind == KindFloat64) && haveKind == KindInt {
		op := "f32"
		if wantKind == KindFloat64 {
			op = "f64"
		}
		return astUnary(e, op)
	}
	return e
}

func init() {
	_ = strings.Join
}
