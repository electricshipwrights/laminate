package lam

import (
	"crypto/sha256"
	"encoding/hex"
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
		if sd, ok := shapeMap[s.ShapeName]; ok && shapeDeclIsLayContainer(sd) {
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

func assocScalarZeroExpr(dialect ast.SyntaxDialect, k Kind) ast.Expr {
	switch k {
	case KindFloat64:
		return astPrimD(dialect, ast.OpToF64, astFloat(0.0))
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

func makeAssocElemVal(dialect ast.SyntaxDialect, s Shape, expr ast.Expr) layAssocVal {
	switch s.Kind {
	case KindPair:
		lExpr := astPrimD(dialect, ast.OpApplyQuot, astBlock(nil, ast.Body{
			Temps:   []string{"assocl", "assocr"},
			Assigns: []ast.AssignStmt{{TuplePat: []string{"assocl", "assocr"}, Value: expr}},
			Result:  astIdent("assocl"),
		}))
		rExpr := astPrimD(dialect, ast.OpApplyQuot, astBlock(nil, ast.Body{
			Temps:   []string{"assocl", "assocr"},
			Assigns: []ast.AssignStmt{{TuplePat: []string{"assocl", "assocr"}, Value: expr}},
			Result:  astIdent("assocr"),
		}))
		l := makeAssocElemVal(dialect, *s.Left, lExpr)
		r := makeAssocElemVal(dialect, *s.Right, rExpr)
		return layAssocVal{shape: s, left: &l, right: &r}
	case KindShape:
		flds := make([]layAssocVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = makeAssocElemVal(dialect, sl, astSlotRead(expr, s.SlotNames[i]))
		}
		return layAssocVal{shape: s, fields: flds}
	case KindArray:
		els := make([]layAssocVal, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			els[i] = makeAssocElemVal(dialect, *s.Elem, astPrimD(dialect, ast.OpAt, expr, astInt(i)))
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

func assocCondExpr(dialect ast.SyntaxDialect, cond, tExpr, fExpr ast.Expr, lazy bool) ast.Expr {
	if lazy {
		return astPrimD(dialect, ast.OpIf, cond,
			astBlock(nil, ast.Body{Result: tExpr}),
			astBlock(nil, ast.Body{Result: fExpr}),
		)
	}
	return astPrimD(dialect, ast.OpSelect, cond, tExpr, fExpr)
}

func castAssocPrecision(dialect ast.SyntaxDialect, shapeMap map[string]ast.ShapeDecl, v layAssocVal, toF64 bool, topLevel bool) (layAssocVal, error) {
	newSh, err := CastShapeFloatPrecDialect(dialect, shapeMap, v.shape, toF64, topLevel)
	if err != nil {
		return layAssocVal{}, err
	}
	castOp := ast.OpToF32
	if toF64 {
		castOp = ast.OpToF64
	}
	switch v.shape.Kind {
	case KindPair:
		l, err := castAssocPrecision(dialect, shapeMap, *v.left, toF64, false)
		if err != nil {
			return layAssocVal{}, err
		}
		r, err := castAssocPrecision(dialect, shapeMap, *v.right, toF64, false)
		if err != nil {
			return layAssocVal{}, err
		}
		return layAssocVal{shape: newSh, left: &l, right: &r}, nil
	case KindShape:
		flds := make([]layAssocVal, len(v.fields))
		for i := range v.fields {
			if !v.fields[i].shape.Equal(newSh.SlotShapes[i]) {
				cf, err := castAssocPrecision(dialect, shapeMap, v.fields[i], toF64, false)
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
			ce, err := castAssocPrecision(dialect, shapeMap, v.elems[i], toF64, false)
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
			return layAssocVal{shape: newSh, tag: assocElemOnly, expr: astPrimD(dialect, castOp, v.expr)}, nil
		}
		return layAssocVal{shape: newSh, tag: assocTainted, taintReason: fmt.Sprintf("precision cast %q on accumulator value", castOp.Format(dialect))}, nil
	}
}

func coerceAssocValToShape(dialect ast.SyntaxDialect, v layAssocVal, target Shape) layAssocVal {
	if v.shape.Equal(target) {
		return v
	}
	switch target.Kind {
	case KindFloat64:
		if v.shape.Kind == KindFloatLit && v.tag == assocElemOnly {
			return layAssocVal{shape: target, tag: assocElemOnly, expr: astPrimD(dialect, ast.OpToF64, v.expr)}
		}
	case KindFloat:
		if v.shape.Kind == KindFloatLit && v.tag == assocElemOnly {
			return layAssocVal{shape: target, tag: assocElemOnly, expr: v.expr}
		}
	case KindPair:
		if v.shape.Kind == KindPair {
			l := coerceAssocValToShape(dialect, *v.left, *target.Left)
			r := coerceAssocValToShape(dialect, *v.right, *target.Right)
			return layAssocVal{shape: target, left: &l, right: &r}
		}
	case KindShape:
		if v.shape.Kind == KindShape && len(v.fields) == len(target.SlotShapes) {
			flds := make([]layAssocVal, len(v.fields))
			for i := range v.fields {
				flds[i] = coerceAssocValToShape(dialect, v.fields[i], target.SlotShapes[i])
			}
			return layAssocVal{shape: target, fields: flds}
		}
	case KindArray:
		if v.shape.Kind == KindArray && len(v.elems) == target.ArrayLen {
			els := make([]layAssocVal, len(v.elems))
			for i := range v.elems {
				els[i] = coerceAssocValToShape(dialect, v.elems[i], *target.Elem)
			}
			return layAssocVal{shape: target, elems: els}
		}
	}
	return v
}

func mergeAssocCond(dialect ast.SyntaxDialect, cond, tVal, fVal layAssocVal, lazy bool) (layAssocVal, error) {
	uSh, ok := UnifyShapes(tVal.shape, fVal.shape)
	if !ok {
		return layAssocVal{}, fmt.Errorf("conditional branch type mismatch: %s vs %s", tVal.shape.String(), fVal.shape.String())
	}
	tVal = coerceAssocValToShape(dialect, tVal, uSh)
	fVal = coerceAssocValToShape(dialect, fVal, uSh)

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
					expr:  assocCondExpr(dialect, cExpr, tv.expr, fv.expr, lazy),
				}
			}
			// 2. Identity-additive (`AccAdd` / `AccLeaf` on same leaf):
			tIsAcc, tLeaf, tDelta := asAssocAddLeaf(dialect, tv)
			fIsAcc, fLeaf, fDelta := asAssocAddLeaf(dialect, fv)
			if tIsAcc && fIsAcc && tLeaf == fLeaf {
				if tv.tag == assocAccLeaf && fv.tag == assocAccLeaf {
					return tv
				}
				return layAssocVal{
					shape:     tv.shape,
					tag:       assocAdd,
					leafIdx:   tLeaf,
					expr:      assocCondExpr(dialect, cExpr, tDelta, fDelta, lazy),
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
							expr:      assocCondExpr(dialect, cExpr, tp, fp, lazy),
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
							expr:      assocCondExpr(dialect, cExpr, tp, fp, lazy),
							lazyGuard: tv.lazyGuard || fv.lazyGuard,
						}
					}
				}
			}
			// 4. Filtered selection:
			if tv.tag == assocSelect && fv.tag == assocAccLeaf && tv.leafIdx == fv.leafIdx {
				filt := cExpr
				if tv.hasFilter {
					filt = astPrimD(dialect, ast.OpAnd, cExpr, tv.filterExpr)
				}
				out := tv
				out.hasFilter = true
				out.filterExpr = filt
				out.lazyGuard = out.lazyGuard || lazy
				return out
			}
			if fv.tag == assocSelect && tv.tag == assocAccLeaf && fv.leafIdx == tv.leafIdx {
				notC := astPrimD(dialect, ast.OpNot, cExpr)
				filt := notC
				if fv.hasFilter {
					filt = astPrimD(dialect, ast.OpAnd, notC, fv.filterExpr)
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
					pred = assocCondExpr(dialect, cond.expr, tv.expr, astBool(false), lazy)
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
					pred = assocCondExpr(dialect, cond.expr, astBool(true), fv.expr, lazy)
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

func asAssocAddLeaf(dialect ast.SyntaxDialect, v layAssocVal) (ok bool, leaf int, delta ast.Expr) {
	if v.shape.Kind != KindFloat && v.shape.Kind != KindFloat64 && v.shape.Kind != KindInt {
		return false, -1, ast.Expr{}
	}
	switch v.tag {
	case assocAccLeaf:
		return true, v.leafIdx, assocScalarZeroExpr(dialect, v.shape.Kind)
	case assocAdd:
		return true, v.leafIdx, v.expr
	}
	return false, -1, ast.Expr{}
}

// AnalyzeLayAssociativeFold verifies that a `.lay` parallel fold block `[ :accParam :elemParam | blockBody ]`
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
	dialect := corpusDialect(c)
	foldName := ast.OpFoldLeft.Format(dialect)
	shapeMap := c.ShapeMap()
	accConcrete := DefaultConcreteShape(accShape)
	elemConcrete := DefaultConcreteShape(elemShape)
	if !IsLayValueShape(shapeMap, accConcrete) {
		return nil, fmt.Errorf(".lay %s accumulator must be a per-thread value type (got %s)", foldName, accShape.String())
	}
	if !IsLayValueShape(shapeMap, elemConcrete) {
		return nil, fmt.Errorf(".lay %s element must be a per-thread value type (got %s)", foldName, elemShape.String())
	}

	// First run `.lam` PartialEvalBody to verify full `.lam` type safety & absence of unconditional compile-time faults.
	peNames := append([]string{accParam, elemParam}, capNames...)
	peShapes := append([]Shape{accConcrete, elemConcrete}, capShapes...)
	if _, err := PartialEvalBody(c, blockBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   false,
		ReturnShape:              &accConcrete,
		ForbidRuntimeBufferLoops: true,
	}); err != nil {
		return nil, fmt.Errorf("in .lay %s block: %w", foldName, err)
	}

	leafKinds, leafLabels := FlattenLayValueLeaves(accConcrete, accParam)
	nextLeaf := 0
	accVal := makeAssocAccVal(accConcrete, &nextLeaf)
	elemVal := makeAssocElemVal(dialect, elemConcrete, astIdent(elemParam))

	env := &layAssocEnv{
		vars: map[string]layAssocVal{
			accParam:  accVal,
			elemParam: elemVal,
		},
	}
	for i, cn := range capNames {
		cs := DefaultConcreteShape(capShapes[i])
		if cs.Kind == KindArray && cs.ArrayLen == 0 {
			env.vars[cn] = layAssocVal{shape: cs, tag: assocElemOnly, expr: astIdent(cn)}
		} else {
			env.vars[cn] = makeAssocElemVal(dialect, cs, astIdent(cn))
		}
	}

	constCache := map[string]layAssocVal{}
	modMethods := c.ModuleMethodMap()

	var evalBody func(b ast.Body, e *layAssocEnv) (layAssocVal, error)
	var evalBodyScoped func(b ast.Body, e *layAssocEnv, lift bool) (layAssocVal, error)
	var evalExpr func(ex ast.Expr, e *layAssocEnv) (layAssocVal, error)

	// Each body hoists its pure element-only values into `_ae_` temps. An eagerly evaluated body (inlined method,
	// applied block, unrolled array primitive) appends its temps to the enclosing body's list, so callers refer to
	// them by name. Wrapping each result leaf in its own copy of the temps instead grows exponentially with call
	// depth: a method returning k leaves copies its body k times, at every level of nesting. Lazy `if` arms and
	// `solves` residuals keep their temps local: lifting would evaluate guarded faults unconditionally, and a
	// residual's temps refer to its own parameter.
	//
	// Temps are named by a hash of their value, so the same computation reached twice (a selection key and its
	// payload, say) formats identically, which the selection checks below rely on, and a scope binds it only once.
	type assocBodySink struct {
		temps   []string
		assigns []ast.AssignStmt
		bound   map[string]bool
	}
	var sinks []*assocBodySink
	bindTemp := func(sk *assocBodySink, name string, value ast.Expr) {
		if sk.bound[name] {
			return
		}
		sk.bound[name] = true
		sk.temps = append(sk.temps, name)
		sk.assigns = append(sk.assigns, ast.AssignStmt{Var: name, Value: value})
	}

	evalBody = func(b ast.Body, e *layAssocEnv) (layAssocVal, error) {
		return evalBodyScoped(b, e, true)
	}

	// residualElemOnlyFold keeps a `foldLeft` whose receiver, initial value and step are all element-only as one
	// runtime loop: the step block is evaluated once on symbolic parameters and the fold is bound to an `_ae_`
	// temp. Unrolling it instead (as `evalAssocArrayPrim` does) copies the step body once per iteration into the
	// map body, which the compiler then inlines in full: a few fixed-count Newton loops overflow the SSA budget.
	// Returns ok == false, and the caller unrolls, when any part depends on the accumulator or the residual form
	// cannot be built; it never fails where unrolling would succeed.
	residualFoldDepth := 0
	residualElemOnlyFold := func(ex ast.Expr, recv, init, q layAssocVal) (layAssocVal, bool) {
		if len(sinks) == 0 || len(recv.elems) == 0 || recv.shape.Elem == nil || isRuntimeBufAssocVal(recv) ||
			!isPureAssocElemOnly(recv) || isRuntimeBufAssocVal(init) || !isPureAssocElemOnly(init) ||
			len(q.quotPars) != 2 || q.quotBody == nil || q.quotEnv == nil || shapeHasFloatLit(*recv.shape.Elem) {
			return layAssocVal{}, false
		}
		elSh := *recv.shape.Elem
		// Parameter names are deterministic (selection checks compare formatted expressions) and include the
		// nesting depth, so a fold nested in the same fold syntax (a helper called from its own step) does not
		// shadow the outer loop's parameters.
		h := sha256.Sum256([]byte(ast.FormatExpr(ex)))
		tag := fmt.Sprintf("%s_%d", hex.EncodeToString(h[:6]), residualFoldDepth)
		accP, elP := "_af_acc_"+tag, "_af_el_"+tag
		// evalStep evaluates the step once with symbolic parameters. Its temps lift into a fresh sink that becomes
		// the loop body's own statements; temps already bound in an enclosing scope are visible inside the loop,
		// so they are marked bound rather than recomputed (and re-declared) in the body.
		evalStep := func(accSh Shape) (layAssocVal, *assocBodySink, error) {
			qe := q.quotEnv.clone()
			qe.vars[q.quotPars[0]] = makeAssocElemVal(dialect, accSh, astIdent(accP))
			qe.vars[q.quotPars[1]] = makeAssocElemVal(dialect, elSh, astIdent(elP))
			stepSink := &assocBodySink{bound: map[string]bool{}}
			for _, sk := range sinks {
				for name := range sk.bound {
					stepSink.bound[name] = true
				}
			}
			sinks = append(sinks, stepSink)
			residualFoldDepth++
			v, err := evalBody(*q.quotBody, qe)
			residualFoldDepth--
			sinks = sinks[:len(sinks)-1]
			return v, stepSink, err
		}
		// Float-literal accumulator leaves take their precision from the step (an f64 loop started at `0.0`):
		// probe with the literal shape first, as `emitResidualInject` does in the partial evaluator.
		accSh := init.shape
		if shapeHasFloatLit(accSh) {
			probe, _, err := evalStep(accSh)
			if err != nil {
				return layAssocVal{}, false
			}
			u, ok := UnifyShapes(accSh, probe.shape)
			if !ok {
				return layAssocVal{}, false
			}
			accSh = u
		}
		accSh = DefaultConcreteShape(accSh)
		stepVal, stepSink, err := evalStep(accSh)
		if err != nil || !isPureAssocElemOnly(stepVal) || isRuntimeBufAssocVal(stepVal) {
			return layAssocVal{}, false
		}
		if u, ok := UnifyShapes(accSh, stepVal.shape); !ok || !DefaultConcreteShape(u).Equal(accSh) {
			return layAssocVal{}, false
		}
		stepVal = coerceAssocValToShape(dialect, stepVal, accSh)
		init = coerceAssocValToShape(dialect, init, accSh)
		recvExpr := astPrimD(dialect, ast.OpIota, astInt(len(recv.elems)))
		for i, el := range recv.elems {
			if el.shape.Kind != KindInt || el.expr.Kind != ast.ExprInt || el.expr.IntVal != int64(i) {
				recvExpr = assocElemValToExpr(dialect, recv)
				break
			}
		}
		foldExpr := astPrimD(dialect, ast.OpFoldLeft, recvExpr, assocElemValToExpr(dialect, init),
			astBlock([]string{accP, elP}, ast.Body{
				Temps:   stepSink.temps,
				Assigns: stepSink.assigns,
				Result:  assocElemValToExpr(dialect, stepVal),
			}))
		sum := sha256.Sum256([]byte(ast.FormatExpr(foldExpr)))
		tmp := "_ae_" + hex.EncodeToString(sum[:8])
		bindTemp(sinks[len(sinks)-1], tmp, foldExpr)
		return makeAssocElemVal(dialect, accSh, astIdent(tmp)), true
	}

	evalBodyScoped = func(b ast.Body, e *layAssocEnv, lift bool) (layAssocVal, error) {
		sink := &assocBodySink{bound: map[string]bool{}}
		sinks = append(sinks, sink)
		defer func() { sinks = sinks[:len(sinks)-1] }()
		scope := e.clone()
		for _, a := range b.Assigns {
			v, err := evalExpr(a.Value, scope)
			if err != nil {
				return layAssocVal{}, err
			}
			if a.Value.Kind != ast.ExprIdent && isPureAssocElemOnly(v) && !isRuntimeBufAssocVal(v) && !isTrivialAssocElemAtom(v) {
				value := assocElemValToExpr(dialect, v)
				sum := sha256.Sum256([]byte(ast.FormatExpr(value)))
				tmp := "_ae_" + hex.EncodeToString(sum[:8])
				bindTemp(sink, tmp, value)
				v = makeAssocElemVal(dialect, DefaultConcreteShape(v.shape), astIdent(tmp))
			}
			if a.Var != "" {
				scope.vars[a.Var] = v
			} else {
				if a.StrictTupleArity {
					if err := checkStrictTuplePatArity(a.TuplePat, v.shape); err != nil {
						return layAssocVal{}, err
					}
				}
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
		res, err := evalExpr(b.Result, scope)
		if err != nil {
			return layAssocVal{}, err
		}
		if len(sink.assigns) > 0 {
			if lift && len(sinks) >= 2 {
				parent := sinks[len(sinks)-2]
				for i, name := range sink.temps {
					bindTemp(parent, name, sink.assigns[i].Value)
				}
			} else {
				res = wrapAssocValWithLocalAssigns(dialect, res, sink.temps, sink.assigns)
			}
		}
		return res, nil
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
				cv = makeAssocElemVal(dialect, DefaultConcreteShape(cv.shape), ast.Expr{Kind: ast.ExprIdent, Sym: ex.Sym, IsConst: true})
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
				pSh := PairShape(l.shape, r.shape)
				pSh.TupleArity = len(ex.Tuple) - i
				cur = layAssocVal{shape: pSh, left: &l, right: &r}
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
					args[i] = coerceAssocValToShape(dialect, args[i], sh.SlotShapes[i])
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
					args[i] = coerceAssocValToShape(dialect, args[i], sh.SlotShapes[i])
				}
				return layAssocVal{shape: sh, fields: args}, nil

			case ast.SendModuleMethod:
				mk := ex.TargetModule + "." + ex.Selector
				md, ok := modMethods[mk]
				if !ok {
					return layAssocVal{}, fmt.Errorf("unknown module method %q", mk)
				}
				if md.IsLay {
					return layAssocVal{}, fmt.Errorf("per-thread .lay %s block cannot invoke .lay stage method %q", foldName, mk)
				}
				evaledArgs := make([]layAssocVal, len(md.Params))
				allPureElem := true
				for i := range md.Params {
					av, err := evalExpr(ex.Args[i], e)
					if err != nil {
						return layAssocVal{}, err
					}
					evaledArgs[i] = av
					if !isPureAssocElemOnly(av) || isRuntimeBufAssocVal(av) {
						allPureElem = false
					}
				}
				if allPureElem {
					argShapes := make([]Shape, len(evaledArgs))
					argExprs := make([]ast.Expr, len(evaledArgs))
					for i, av := range evaledArgs {
						argShapes[i] = DefaultConcreteShape(av.shape)
						argExprs[i] = assocElemValToExpr(dialect, av)
					}
					peRes, peErr := PartialEvalBody(c, md.Body, false, Shape{}, md.Params, argShapes, PEOptions{
						HoistInlineConstArrays:   false,
						ForbidRuntimeBufferLoops: true,
					})
					if peErr == nil && IsLayValueShape(shapeMap, DefaultConcreteShape(peRes.OutShape)) {
						r := astIdent(ex.TargetModule)
						callExpr := ast.Expr{
							Kind:         ast.ExprSend,
							Receiver:     &r,
							Selector:     ex.Selector,
							Keywords:     ex.Keywords,
							Args:         argExprs,
							SendKind:     ast.SendModuleMethod,
							TargetModule: ex.TargetModule,
						}
						return makeAssocElemVal(dialect, DefaultConcreteShape(peRes.OutShape), callExpr), nil
					}
				}
				callee := &layAssocEnv{vars: make(map[string]layAssocVal, len(md.Params))}
				for i, p := range md.Params {
					callee.vars[p] = evaledArgs[i]
				}
				return evalBody(md.Body, callee)
			}

			op := ex.EffectiveOp()
			if op.IsLayOnly() {
				return layAssocVal{}, fmt.Errorf("per-thread .lay %s block cannot invoke .lay stage primitive %q",
					foldName, ast.FormatSendLabel(dialect, ex))
			}

			if op == ast.OpSelectPrec && len(ex.Args) == 2 {
				var shapes []Shape
				shapes = append(shapes, accConcrete, elemConcrete)
				if e.hasSelf {
					shapes = append(shapes, e.self.shape)
				}
				for _, bv := range e.vars {
					shapes = append(shapes, bv.shape)
				}
				fk, _ := ambientConcreteFloatKind(shapes...)
				armIdx := 0
				if fk == KindFloat64 {
					armIdx = 1
				}
				return evalExpr(ex.Args[armIdx], e)
			}

			if op == ast.OpArrLit {
				if len(ex.Args) == 0 {
					return layAssocVal{}, fmt.Errorf("%s: array literal requires at least 1 element", op.Format(dialect))
				}
				els := make([]layAssocVal, len(ex.Args))
				for i, a := range ex.Args {
					av, err := evalExpr(a, e)
					if err != nil {
						return layAssocVal{}, err
					}
					els[i] = av
				}
				elSh := els[0].shape
				for i := 1; i < len(els); i++ {
					if u, ok := UnifyShapes(elSh, els[i].shape); ok {
						elSh = u
					}
				}
				for i := range els {
					els[i] = coerceAssocValToShape(dialect, els[i], elSh)
				}
				return layAssocVal{shape: ArrayShape(len(els), elSh), elems: els}, nil
			}

			recv, err := evalExpr(*ex.Receiver, e)
			if err != nil {
				return layAssocVal{}, err
			}

			if op == ast.OpTupleProj {
				if _, err := ProjectTupleShape(recv.shape, ex.TupleIdx); err != nil {
					return layAssocVal{}, err
				}
				arity := EffectiveTupleArity(recv.shape)
				cur := recv
				for step := 1; step < ex.TupleIdx; step++ {
					cur = *cur.right
				}
				if ex.TupleIdx < arity {
					return *cur.left, nil
				}
				return cur, nil
			}

			// Lazy conditional evaluates block arguments rather than value arguments:
			if recv.shape.Kind == KindBool && op == ast.OpIf && len(ex.Args) == 2 {
				tb, err := evalExpr(ex.Args[0], e)
				if err != nil {
					return layAssocVal{}, err
				}
				fb, err := evalExpr(ex.Args[1], e)
				if err != nil {
					return layAssocVal{}, err
				}
				if tb.shape.Kind != KindQuot || fb.shape.Kind != KindQuot || len(tb.quotPars) != 0 || len(fb.quotPars) != 0 {
					return layAssocVal{}, fmt.Errorf("%s expects 0-arg blocks", op.Format(dialect))
				}
				tv, err := evalBodyScoped(*tb.quotBody, tb.quotEnv, false)
				if err != nil {
					return layAssocVal{}, err
				}
				fv, err := evalBodyScoped(*fb.quotBody, fb.quotEnv, false)
				if err != nil {
					return layAssocVal{}, err
				}
				return mergeAssocCond(dialect, recv, tv, fv, true)
			}

			args := make([]layAssocVal, len(ex.Args))
			for i, a := range ex.Args {
				av, err := evalExpr(a, e)
				if err != nil {
					return layAssocVal{}, err
				}
				args[i] = av
			}

			effSel := ex.EffectiveSelector(dialect)

			// Block unquoting:
			if recv.shape.Kind == KindQuot {
				if op == ast.OpApplyQuot || op == ast.OpAt {
					if len(recv.quotPars) != len(args) {
						return layAssocVal{}, fmt.Errorf("%s expects %d block parameters", ast.FormatSendLabel(dialect, ex), len(args))
					}
					qe := recv.quotEnv.clone()
					for i, p := range recv.quotPars {
						qe.vars[p] = args[i]
					}
					return evalBody(*recv.quotBody, qe)
				}
			}

			// Shape slot read, `.copy(...)`, & tuple conversion:
			if recv.shape.Kind == KindShape {
				if op == ast.OpCopy {
					sd, ok := shapeMap[recv.shape.ShapeName]
					if !ok {
						return layAssocVal{}, fmt.Errorf("unknown shape %q", recv.shape.ShapeName)
					}
					nextFields := make([]layAssocVal, len(sd.Slots))
					copy(nextFields, recv.fields)
					for k, kw := range ex.Keywords {
						idx := recv.shape.SlotIndex(kw)
						if idx < 0 {
							return layAssocVal{}, fmt.Errorf("case class %s has no field %q in .copy(...)", sd.Name, kw)
						}
						nextFields[idx] = args[k]
					}
					argShapes := make([]Shape, len(sd.Slots))
					for i := range nextFields {
						argShapes[i] = nextFields[i].shape
					}
					sh, err := ConstructNominalShape(shapeMap, sd, argShapes)
					if err != nil {
						return layAssocVal{}, err
					}
					return layAssocVal{shape: sh, fields: nextFields}, nil
				}
				if effSel != "" && op != ast.OpToF32 && op != ast.OpToF64 && op != ast.OpSolves {
					if idx := recv.shape.SlotIndex(effSel); idx >= 0 && len(args) == 0 {
						return recv.fields[idx], nil
					}
				}
				if op == ast.OpAsTuple && len(args) == 0 && len(recv.fields) >= 2 {
					cur := recv.fields[len(recv.fields)-1]
					for i := len(recv.fields) - 2; i >= 0; i-- {
						l, r := recv.fields[i], cur
						pSh := PairShape(l.shape, r.shape)
						pSh.TupleArity = len(recv.fields) - i
						cur = layAssocVal{shape: pSh, left: &l, right: &r}
					}
					return cur, nil
				}
			}

			// User instance method dispatch:
			if effSel != "" {
				if md, ok := c.LookupInstanceMethod(recv.shape.ReceiverTypeName(), effSel); ok {
					if md.IsLay {
						return layAssocVal{}, fmt.Errorf("per-thread .lay %s block cannot invoke .lay stage method %q", foldName, md.Key())
					}
					callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, ex.ArgNames, md.Key())
					if rErr != nil {
						return layAssocVal{}, rErr
					}
					callee := &layAssocEnv{
						vars:    make(map[string]layAssocVal, len(md.Params)),
						hasSelf: true,
						self:    recv,
					}
					for i, p := range md.Params {
						callee.vars[p] = callArgs[i]
					}
					return evalBody(md.Body, callee)
				}
			}

			// Precision casts:
			if (op == ast.OpToF32 || op == ast.OpToF64) && len(args) == 0 {
				return castAssocPrecision(dialect, shapeMap, recv, op == ast.OpToF64, true)
			}

			// Branchless select:
			if recv.shape.Kind == KindBool && op == ast.OpSelect && len(args) == 2 {
				return mergeAssocCond(dialect, recv, args[0], args[1], false)
			}

			// Array primitives inside per-thread block:
			if recv.shape.Kind == KindArray {
				if op == ast.OpFoldLeft && len(args) == 2 && args[1].shape.Kind == KindQuot {
					if v, ok := residualElemOnlyFold(ex, recv, args[0], args[1]); ok {
						return v, nil
					}
				}
				return evalAssocArrayPrim(dialect, recv, ex, op, args, evalBody)
			}
			if recv.shape.Kind == KindInt && op == ast.OpIota && len(args) == 0 {
				if ex.Receiver.Kind != ast.ExprInt || ex.Receiver.IntVal <= 0 {
					return layAssocVal{}, fmt.Errorf("%s inside .lam block requires a positive integer literal", op.Format(dialect))
				}
				n := int(ex.Receiver.IntVal)
				els := make([]layAssocVal, n)
				for i := 0; i < n; i++ {
					els[i] = layAssocVal{shape: ScalarShape(KindInt), tag: assocElemOnly, expr: astInt(i)}
				}
				return layAssocVal{shape: ArrayShape(n, ScalarShape(KindInt)), elems: els}, nil
			}

			// Implicit algebraic root claim `x.solves(resTol) { s => residual }`:
			if op == ast.OpSolves && len(args) == 2 && args[1].shape.Kind == KindQuot && len(args[1].quotPars) == 1 {
				qe := args[1].quotEnv.clone()
				sPar := args[1].quotPars[0]
				qe.vars[sPar] = makeAssocElemVal(dialect, DefaultConcreteShape(recv.shape), astIdent(sPar))
				resVal, rErr := evalBodyScoped(*args[1].quotBody, qe, false)
				if rErr != nil {
					return layAssocVal{}, rErr
				}
				if !isPureAssocElemOnly(recv) || !isPureAssocElemOnly(args[0]) || !isPureAssocElemOnly(resVal) {
					return makeAssocTaintedVal(recv.shape, "solves depends on accumulator"), nil
				}
				solvesExpr := astPrimD(dialect, ast.OpSolves,
					assocElemValToExpr(dialect, recv),
					assocElemValToExpr(dialect, args[0]),
					astBlock([]string{sPar}, ast.Body{Result: assocElemValToExpr(dialect, resVal)}),
				)
				return makeAssocElemVal(dialect, DefaultConcreteShape(recv.shape), solvesExpr), nil
			}

			// Scalar primitives:
			return evalAssocScalarPrim(dialect, recv, ex, op, args)
		}
		return layAssocVal{}, fmt.Errorf("unsupported expression in .lay %s analysis", foldName)
	}

	res, err := evalBody(blockBody, env)
	if err != nil {
		return nil, err
	}
	res = coerceAssocValToShape(dialect, res, accConcrete)

	var leaves []layAssocVal
	flattenAssocScalars(res, &leaves)
	if len(leaves) != len(leafKinds) {
		return nil, fmt.Errorf(".lay %s internal leaf count mismatch (%d vs %d)", foldName, len(leaves), len(leafKinds))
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
				return nil, fmt.Errorf(".lay %s non-associative cross-leaf permutation (%s reads %s)",
					foldName, lbl, leafLabels[lv.leafIdx])
			}
			rules[k] = LayFoldLeafRule{Op: LayFoldNoop, LeafKind: lk, Label: lbl, MapSlot: -1, FilterSlot: -1}

		case assocAdd:
			if lv.leafIdx != k {
				return nil, fmt.Errorf(".lay %s non-associative cross-leaf sum (%s accumulates %s)",
					foldName, lbl, leafLabels[lv.leafIdx])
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
				return nil, fmt.Errorf(".lay %s non-associative cross-leaf '&' (%s reads %s)",
					foldName, lbl, leafLabels[lv.leafIdx])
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
				return nil, fmt.Errorf(".lay %s non-associative cross-leaf '|' (%s reads %s)",
					foldName, lbl, leafLabels[lv.leafIdx])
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
				return nil, fmt.Errorf(".lay %s non-associative cross-leaf selection (%s selects %s)",
					foldName, lbl, leafLabels[lv.leafIdx])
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
			return nil, fmt.Errorf(".lay %s non-associative overwrite on %s (result ignores accumulator; tree reduction requires associative +, &/|, or max/min selection)", foldName, lbl)

		default:
			reason := lv.taintReason
			if reason == "" {
				reason = "non-associative dependence on accumulator"
			}
			return nil, fmt.Errorf(".lay %s non-associative fold on %s (%s)", foldName, lbl, reason)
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
			return nil, fmt.Errorf(".lay %s invalid selection key on %s", foldName, r.Label)
		}
		kr := rules[keyIdx]
		if kr.Op != r.Op || kr.KeyLeaf != keyIdx || (k != keyIdx && kr.TieHigh != r.TieHigh) {
			return nil, fmt.Errorf(".lay %s non-associative selection on %s (key leaf %s does not update with matching max/min comparator and tie-breaking)",
				foldName, r.Label, leafLabels[keyIdx])
		}
		if ast.FormatExpr(kr.Expr) != ast.FormatExpr(leaves[k].candKeyExpr) {
			return nil, fmt.Errorf(".lay %s non-associative selection on %s (compared %s against %s, but updated %s with %s)",
				foldName, r.Label, leafLabels[keyIdx], ast.FormatExpr(leaves[k].candKeyExpr), leafLabels[keyIdx], ast.FormatExpr(kr.Expr))
		}
		if kr.HasFilter != r.HasFilter || (r.HasFilter && ast.FormatExpr(kr.FilterExpr) != ast.FormatExpr(r.FilterExpr)) {
			return nil, fmt.Errorf(".lay %s selection payload %s and key %s have mismatched filter conditions",
				foldName, r.Label, leafLabels[keyIdx])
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
	buildLayFoldMapBody(dialect, plan)
	return plan, nil
}

func buildLayFoldMapBody(dialect ast.SyntaxDialect, plan *LayFoldPlan) {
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
			valExpr = assocCondExpr(dialect, r.FilterExpr, r.Expr, assocScalarZeroExpr(dialect, r.LeafKind), r.LazyGuard)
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
	dialect ast.SyntaxDialect,
	recv layAssocVal,
	ex ast.Expr,
	op ast.PrimOp,
	args []layAssocVal,
	evalBody func(b ast.Body, e *layAssocEnv) (layAssocVal, error),
) (layAssocVal, error) {
	// Captured runtime `.lay` buffer handle (`ArrayLen == 0`): supports size and element read when index is ElemOnly!
	if recv.shape.ArrayLen == 0 {
		switch op {
		case ast.OpSize:
			if len(args) == 0 {
				return layAssocVal{shape: ScalarShape(KindInt), tag: assocElemOnly, expr: astPrimD(dialect, ast.OpSize, recv.expr)}, nil
			}
		case ast.OpAt:
			if len(args) == 1 {
				if args[0].tag != assocElemOnly {
					return makeAssocTaintedVal(*recv.shape.Elem, "buffer index depends on accumulator"), nil
				}
				return makeAssocElemVal(dialect, *recv.shape.Elem, astPrimD(dialect, ast.OpAt, recv.expr, args[0].expr)), nil
			}
		}
		return layAssocVal{}, fmt.Errorf("captured .lay buffer inside %s block only supports read-only %q and %q (got %q)",
			ast.OpFoldLeft.Format(dialect), ast.OpAt.Format(dialect), ast.OpSize.Format(dialect), ast.FormatSendLabel(dialect, ex))
	}

	n := len(recv.elems)
	switch op {
	case ast.OpSize:
		return layAssocVal{shape: ScalarShape(KindInt), tag: assocElemOnly, expr: astInt(n)}, nil
	case ast.OpAt:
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
			return makeAssocTaintedVal(*recv.shape.Elem, "dynamic index on accumulator-dependent array"), nil
		}
		// Build bounds-checked select chain for dynamic index so out-of-range indices raise FAULT_OOB:
		cur := elemExprs[n-1]
		for i := n - 2; i >= 0; i-- {
			cur = astPrimD(dialect, ast.OpSelect, astPrimD(dialect, ast.OpEq, args[0].expr, astInt(i)), elemExprs[i], cur)
		}
		oobTrap := peLazyFaultTrapExpr(dialect, DefaultConcreteShape(*recv.shape.Elem), FaultOOB)
		inBounds := astPrimD(dialect, ast.OpAnd,
			astPrimD(dialect, ast.OpGe, args[0].expr, astInt(0)),
			astPrimD(dialect, ast.OpLt, args[0].expr, astInt(n)),
		)
		guarded := astPrimD(dialect, ast.OpIf, inBounds,
			astBlock(nil, ast.Body{Result: cur}),
			astBlock(nil, ast.Body{Result: oobTrap}),
		)
		return makeAssocElemVal(dialect, *recv.shape.Elem, guarded), nil

	case ast.OpRotate:
		if ex.Args[0].Kind != ast.ExprInt {
			return makeAssocTaintedVal(recv.shape, "non-literal rotate inside fold"), nil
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

	case ast.OpSlice:
		if ex.Args[0].Kind != ast.ExprInt || ex.Args[1].Kind != ast.ExprInt {
			return makeAssocTaintedVal(recv.shape, "non-literal slice inside fold"), nil
		}
		s, d := int(ex.Args[0].IntVal), int(ex.Args[1].IntVal)
		if s < 0 || d < 0 || s+d >= n {
			return layAssocVal{}, fmt.Errorf("invalid %s (%d, %d) on length %d", op.Format(dialect), s, d, n)
		}
		sub := append([]layAssocVal(nil), recv.elems[s:n-d]...)
		return layAssocVal{shape: ArrayShape(len(sub), *recv.shape.Elem), elems: sub}, nil

	case ast.OpUpdated:
		if ex.Args[0].Kind != ast.ExprInt {
			return makeAssocTaintedVal(recv.shape, "non-literal updated inside fold"), nil
		}
		k := int(ex.Args[0].IntVal)
		if k < 0 || k >= n {
			return makeAssocTaintedVal(recv.shape, "OOB updated inside fold"), nil
		}
		els := append([]layAssocVal(nil), recv.elems...)
		els[k] = args[1]
		return layAssocVal{shape: recv.shape, elems: els}, nil

	case ast.OpZip:
		other := args[0]
		if other.shape.Kind != KindArray || len(other.elems) != n {
			return layAssocVal{}, fmt.Errorf("%s: length mismatch", op.Format(dialect))
		}
		pSh := TupleShape([]Shape{*recv.shape.Elem, *other.shape.Elem})
		els := make([]layAssocVal, n)
		for i := 0; i < n; i++ {
			l, r := recv.elems[i], other.elems[i]
			els[i] = layAssocVal{shape: pSh, left: &l, right: &r}
		}
		return layAssocVal{shape: ArrayShape(n, pSh), elems: els}, nil

	case ast.OpMap:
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
			els[i] = coerceAssocValToShape(dialect, els[i], elSh)
		}
		return layAssocVal{shape: ArrayShape(n, elSh), elems: els}, nil

	case ast.OpWithMap:
		other, q := args[0], args[1]
		if other.shape.Kind != KindArray || len(other.elems) != n {
			return layAssocVal{}, fmt.Errorf("%s: length mismatch", op.Format(dialect))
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
			els[i] = coerceAssocValToShape(dialect, els[i], elSh)
		}
		return layAssocVal{shape: ArrayShape(n, elSh), elems: els}, nil

	case ast.OpFoldLeft:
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
				ev = coerceAssocValToShape(dialect, ev, u)
			}
			cur = ev
		}
		return cur, nil

	case ast.OpScan:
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
				ev = coerceAssocValToShape(dialect, ev, u)
			}
			cur = ev
			els[i] = cur
		}
		return layAssocVal{shape: ArrayShape(n, cur.shape), elems: els}, nil
	}
	return makeAssocTaintedVal(recv.shape, fmt.Sprintf("unsupported array op %q in fold", ast.FormatSendLabel(dialect, ex))), nil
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

func evalAssocScalarPrim(dialect ast.SyntaxDialect, recv layAssocVal, ex ast.Expr, op ast.PrimOp, args []layAssocVal) (layAssocVal, error) {
	opLabel := ast.FormatSendLabel(dialect, ex)
	// Unary scalar ops:
	if len(args) == 0 {
		switch op {
		case ast.OpNeg:
			if recv.tag == assocElemOnly {
				return layAssocVal{shape: recv.shape, tag: assocElemOnly, expr: astPrimD(dialect, ast.OpNeg, recv.expr)}, nil
			}
			return layAssocVal{shape: recv.shape, tag: assocTainted, taintReason: "negating accumulator is not associative"}, nil
		case ast.OpNot:
			if recv.tag == assocElemOnly {
				return layAssocVal{shape: ScalarShape(KindBool), tag: assocElemOnly, expr: astPrimD(dialect, ast.OpNot, recv.expr)}, nil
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
			return layAssocVal{shape: ScalarShape(KindBool), tag: assocTainted, taintReason: fmt.Sprintf("%q on accumulator boolean is not associative", opLabel)}, nil
		case ast.OpSin, ast.OpCos, ast.OpExp, ast.OpSqrt, ast.OpLn, ast.OpRsqrt:
			outK := recv.shape.Kind
			if outK == KindInt {
				outK = KindFloat
			}
			if recv.tag == assocElemOnly {
				return layAssocVal{shape: ScalarShape(outK), tag: assocElemOnly, expr: astPrimD(dialect, op, recv.expr)}, nil
			}
			return layAssocVal{shape: ScalarShape(outK), tag: assocTainted, taintReason: fmt.Sprintf("nonlinear %q on accumulator", opLabel)}, nil
		case ast.OpFloorI32, ast.OpToI32:
			if recv.tag == assocElemOnly {
				return layAssocVal{shape: ScalarShape(KindInt), tag: assocElemOnly, expr: astPrimD(dialect, op, recv.expr)}, nil
			}
			return layAssocVal{shape: ScalarShape(KindInt), tag: assocTainted, taintReason: fmt.Sprintf("nonlinear %q on accumulator", opLabel)}, nil
		}
	}

	if len(args) == 1 {
		rhs := args[0]
		switch op {
		case ast.OpAtan2:
			outK := resolveScalarArithKind(recv.shape.Kind, rhs.shape.Kind, true)
			outSh := ScalarShape(outK)
			if recv.tag == assocElemOnly && rhs.tag == assocElemOnly {
				return layAssocVal{shape: outSh, tag: assocElemOnly, expr: astPrimD(dialect, ast.OpAtan2, recv.expr, rhs.expr)}, nil
			}
			return layAssocVal{shape: outSh, tag: assocTainted, taintReason: fmt.Sprintf("nonlinear %q on accumulator", opLabel)}, nil
		case ast.OpAdd, ast.OpSub, ast.OpMul, ast.OpDiv, ast.OpMod:
			outK := resolveScalarArithKind(recv.shape.Kind, rhs.shape.Kind, false)
			outSh := ScalarShape(outK)
			coerceElem := func(e ast.Expr, have Kind) ast.Expr {
				if outK == KindFloat64 && have == KindInt {
					return astPrimD(dialect, ast.OpToF64, e)
				}
				return e
			}
			if recv.tag == assocElemOnly && rhs.tag == assocElemOnly {
				return layAssocVal{shape: outSh, tag: assocElemOnly, expr: astPrimD(dialect, op, recv.expr, rhs.expr)}, nil
			}
			if op == ast.OpAdd {
				if okL, leafL, deltaL := asAssocAddLeaf(dialect, recv); okL && rhs.tag == assocElemOnly {
					rhsE := coerceElem(rhs.expr, rhs.shape.Kind)
					var newDelta ast.Expr
					if recv.tag == assocAccLeaf {
						newDelta = rhsE
					} else {
						newDelta = astPrimD(dialect, ast.OpAdd, deltaL, rhsE)
					}
					return layAssocVal{shape: outSh, tag: assocAdd, leafIdx: leafL, expr: newDelta, lazyGuard: recv.lazyGuard}, nil
				}
				if recv.tag == assocElemOnly {
					if okR, leafR, deltaR := asAssocAddLeaf(dialect, rhs); okR {
						lhsE := coerceElem(recv.expr, recv.shape.Kind)
						var newDelta ast.Expr
						if rhs.tag == assocAccLeaf {
							newDelta = lhsE
						} else {
							newDelta = astPrimD(dialect, ast.OpAdd, lhsE, deltaR)
						}
						return layAssocVal{shape: outSh, tag: assocAdd, leafIdx: leafR, expr: newDelta, lazyGuard: rhs.lazyGuard}, nil
					}
				}
			}
			if op == ast.OpSub {
				// `acc - delta == acc + (-delta)` is identity-additive, whereas `delta - acc` is NOT associative!
				if okL, leafL, deltaL := asAssocAddLeaf(dialect, recv); okL && rhs.tag == assocElemOnly {
					negRhs := astPrimD(dialect, ast.OpNeg, coerceElem(rhs.expr, rhs.shape.Kind))
					var newDelta ast.Expr
					if recv.tag == assocAccLeaf {
						newDelta = negRhs
					} else {
						newDelta = astPrimD(dialect, ast.OpAdd, deltaL, negRhs)
					}
					return layAssocVal{shape: outSh, tag: assocAdd, leafIdx: leafL, expr: newDelta, lazyGuard: recv.lazyGuard}, nil
				}
			}
			return layAssocVal{
				shape:       outSh,
				tag:         assocTainted,
				taintReason: fmt.Sprintf("non-associative '%s' involving accumulator", opLabel),
			}, nil

		case ast.OpAnd, ast.OpOr:
			outSh := ScalarShape(KindBool)
			if recv.tag == assocElemOnly && rhs.tag == assocElemOnly {
				return layAssocVal{shape: outSh, tag: assocElemOnly, expr: astPrimD(dialect, op, recv.expr, rhs.expr)}, nil
			}
			wantTag := assocBoolAnd
			if op == ast.OpOr {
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
					pred = astPrimD(dialect, op, pL, rhs.expr)
					lg = recv.lazyGuard
				}
				return layAssocVal{shape: outSh, tag: wantTag, leafIdx: leafL, expr: pred, lazyGuard: lg}, nil
			}
			if recv.tag == assocElemOnly {
				if okR, leafR, pR := isAccBool(rhs); okR {
					pred := recv.expr
					if rhs.tag == wantTag {
						pred = astPrimD(dialect, op, recv.expr, pR)
					}
					return layAssocVal{shape: outSh, tag: wantTag, leafIdx: leafR, expr: pred}, nil
				}
			}
			return layAssocVal{shape: outSh, tag: assocTainted, taintReason: fmt.Sprintf("non-associative '%s' on accumulator", opLabel)}, nil

		case ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe:
			outSh := ScalarShape(KindBool)
			if recv.tag == assocElemOnly && rhs.tag == assocElemOnly {
				return layAssocVal{shape: outSh, tag: assocElemOnly, expr: astPrimD(dialect, op, recv.expr, rhs.expr)}, nil
			}
			if op == ast.OpLt || op == ast.OpLe || op == ast.OpGt || op == ast.OpGe {
				trueOnTie := op == ast.OpLe || op == ast.OpGe
				if recv.tag == assocAccLeaf && rhs.tag == assocElemOnly {
					dir := assocCmpAccGtCand
					if op == ast.OpLt || op == ast.OpLe {
						dir = assocCmpAccLtCand
					}
					return layAssocVal{
						shape:        outSh,
						tag:          assocCmpAccCand,
						keyLeaf:      recv.leafIdx,
						candKeyExpr:  coerceCandKeyExpr(dialect, rhs.expr, rhs.shape.Kind, recv.shape.Kind),
						cmpDir:       dir,
						cmpTrueOnTie: trueOnTie,
					}, nil
				}
				if recv.tag == assocElemOnly && rhs.tag == assocAccLeaf {
					// `cand > acc` <=> `acc < cand`; `cand < acc` <=> `acc > cand`
					dir := assocCmpAccLtCand
					if op == ast.OpLt || op == ast.OpLe {
						dir = assocCmpAccGtCand
					}
					return layAssocVal{
						shape:        outSh,
						tag:          assocCmpAccCand,
						keyLeaf:      rhs.leafIdx,
						candKeyExpr:  coerceCandKeyExpr(dialect, recv.expr, recv.shape.Kind, rhs.shape.Kind),
						cmpDir:       dir,
						cmpTrueOnTie: trueOnTie,
					}, nil
				}
			}
			return layAssocVal{shape: outSh, tag: assocTainted, taintReason: fmt.Sprintf("comparison '%s' on modified accumulator", opLabel)}, nil
		}
	}

	return layAssocVal{
		shape:       recv.shape,
		tag:         assocTainted,
		taintReason: fmt.Sprintf("unsupported operation %q on accumulator", opLabel),
	}, nil
}

func coerceCandKeyExpr(dialect ast.SyntaxDialect, e ast.Expr, haveKind, wantKind Kind) ast.Expr {
	if wantKind == KindFloat64 && haveKind == KindFloatLit {
		return astPrimD(dialect, ast.OpToF64, e)
	}
	if (wantKind == KindFloat || wantKind == KindFloat64) && haveKind == KindInt {
		castOp := ast.OpToF32
		if wantKind == KindFloat64 {
			castOp = ast.OpToF64
		}
		return astPrimD(dialect, castOp, e)
	}
	return e
}

func init() {
	_ = strings.Join
}

func isPureAssocElemOnly(v layAssocVal) bool {
	switch v.shape.Kind {
	case KindQuot:
		return false
	case KindPair:
		return v.left != nil && v.right != nil && isPureAssocElemOnly(*v.left) && isPureAssocElemOnly(*v.right)
	case KindShape:
		for _, f := range v.fields {
			if !isPureAssocElemOnly(f) {
				return false
			}
		}
		return true
	case KindArray:
		if v.shape.ArrayLen == 0 {
			return v.tag == assocElemOnly && !v.lazyGuard
		}
		for _, el := range v.elems {
			if !isPureAssocElemOnly(el) {
				return false
			}
		}
		return true
	default:
		return v.tag == assocElemOnly && !v.lazyGuard
	}
}

func isRuntimeBufAssocVal(v layAssocVal) bool {
	switch v.shape.Kind {
	case KindArray:
		return v.shape.ArrayLen == 0 || (len(v.elems) > 0 && isRuntimeBufAssocVal(v.elems[0]))
	case KindPair:
		return (v.left != nil && isRuntimeBufAssocVal(*v.left)) || (v.right != nil && isRuntimeBufAssocVal(*v.right))
	case KindShape:
		for _, f := range v.fields {
			if isRuntimeBufAssocVal(f) {
				return true
			}
		}
	}
	return false
}

func isTrivialAssocElemAtom(v layAssocVal) bool {
	switch v.shape.Kind {
	case KindPair, KindShape, KindArray, KindQuot:
		return false
	default:
		k := v.expr.Kind
		return k == ast.ExprIdent || k == ast.ExprInt || k == ast.ExprFloat || k == ast.ExprBool || k == ast.ExprZeroCot
	}
}

func assocElemValToExpr(dialect ast.SyntaxDialect, v layAssocVal) ast.Expr {
	switch v.shape.Kind {
	case KindPair:
		return astTuple2(assocElemValToExpr(dialect, *v.left), assocElemValToExpr(dialect, *v.right))
	case KindShape:
		sh := DefaultConcreteShape(v.shape)
		fields := make([]ast.Expr, len(v.fields))
		for i, f := range v.fields {
			fields[i] = assocElemValToExpr(dialect, f)
		}
		return astShapeCtor(sh, fields)
	case KindArray:
		if v.shape.ArrayLen == 0 {
			return v.expr
		}
		var leaves []ast.Expr
		for _, el := range v.elems {
			leaves = append(leaves, assocElemValToExpr(dialect, el))
		}
		if len(leaves) == 0 {
			return astZeroCot()
		}
		if dialect == ast.DialectScala {
			return ast.MakeArrLit(leaves...)
		}
		idxName := "__arr_i"
		sel := leaves[len(leaves)-1]
		for i := len(leaves) - 2; i >= 0; i-- {
			sel = astPrimD(dialect, ast.OpSelect, astPrimD(dialect, ast.OpEq, astIdent(idxName), astInt(i)), leaves[i], sel)
		}
		return astPrimD(dialect, ast.OpMap, astPrimD(dialect, ast.OpIota, astInt(len(leaves))),
			astBlock([]string{idxName}, ast.Body{Result: sel}),
		)
	default:
		if v.shape.Kind == KindFloat64 && v.expr.Kind == ast.ExprFloat {
			return astPrimD(dialect, ast.OpToF64, v.expr)
		}
		return v.expr
	}
}

func wrapExprWithPrunedLocalAssigns(dialect ast.SyntaxDialect, localSet map[string]bool, localTemps []string, localAssigns []ast.AssignStmt, expr ast.Expr) ast.Expr {
	free := map[string]bool{}
	collectAllLowerIdentsInExpr(expr, free)
	usesAny := false
	for id := range free {
		if localSet[id] {
			usesAny = true
			break
		}
	}
	if !usesAny {
		return expr
	}
	keptTemps, keptStmts := pruneDeadPrimalStmts(localTemps, localAssigns, free)
	if len(keptStmts) == 0 {
		return expr
	}
	return astPrimD(dialect, ast.OpApplyQuot, astBlock(nil, ast.Body{
		Temps:   keptTemps,
		Assigns: keptStmts,
		Result:  expr,
	}))
}

func wrapAssocValWithLocalAssigns(dialect ast.SyntaxDialect, v layAssocVal, localTemps []string, localAssigns []ast.AssignStmt) layAssocVal {
	localSet := make(map[string]bool, len(localTemps))
	for _, t := range localTemps {
		localSet[t] = true
	}
	var walk func(cur layAssocVal) layAssocVal
	walk = func(cur layAssocVal) layAssocVal {
		switch cur.shape.Kind {
		case KindQuot:
			return cur
		case KindPair:
			if cur.left != nil && cur.right != nil {
				l := walk(*cur.left)
				r := walk(*cur.right)
				cur.left = &l
				cur.right = &r
			}
			return cur
		case KindShape:
			if len(cur.fields) > 0 {
				flds := make([]layAssocVal, len(cur.fields))
				for i, f := range cur.fields {
					flds[i] = walk(f)
				}
				cur.fields = flds
			}
			return cur
		case KindArray:
			if cur.shape.ArrayLen == 0 {
				return cur
			}
			els := make([]layAssocVal, len(cur.elems))
			for i, el := range cur.elems {
				els[i] = walk(el)
			}
			cur.elems = els
			return cur
		default:
			cur.expr = wrapExprWithPrunedLocalAssigns(dialect, localSet, localTemps, localAssigns, cur.expr)
			cur.candKeyExpr = wrapExprWithPrunedLocalAssigns(dialect, localSet, localTemps, localAssigns, cur.candKeyExpr)
			if cur.hasFilter {
				cur.filterExpr = wrapExprWithPrunedLocalAssigns(dialect, localSet, localTemps, localAssigns, cur.filterExpr)
			}
			return cur
		}
	}
	return walk(v)
}
