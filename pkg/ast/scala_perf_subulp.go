package ast

import (
	"math"
	"sort"
	"strings"
)

// F32SubULPTolThreshold is just below IEEE-754 F32 machine epsilon (2^-23 ~= 1.1920929e-7).
// Positive tolerances strictly below this threshold cannot distinguish 1-ULP differences around O(1) in F32.
const F32SubULPTolThreshold = 1e-7

// SubULPTolSite records a relational comparison (<, <=, >, >=) or .solves tolerance
// where a positive nonzero float literal 0 < Val < 1e-7 specialized to F32 precision.
type SubULPTolSite struct {
	Val       float64
	Op        string // "<", "<=", ">", ">=", "solves"
	LamFile   string // non-empty when the comparison or literal originated in .lam
	LamLine   int
	LamCol    int
	LamMethod string // enclosing .lam method (e.g. "solveKepler" or "Panel.step")
	LayFile   string // .lay call site (when specialized from .lam) or .lay comparison site
	LayLine   int
	LayCol    int
	LayDecl   string // human-readable enclosing .lay def / kernel def name
	DeclKey   string // Corpus kernel selector or MethodDecl.Key() for reachability filtering
	IsKernel  bool
}

type subULPLitOrigin struct {
	Val       float64
	File      string
	Line      int
	Col       int
	FromLam   bool
	LamMethod string
}

type subULPCandidate struct {
	val       float64
	op        string
	precTy    LayType
	lamFile   string
	lamLine   int
	lamCol    int
	lamMethod string
	layFile   string
	layLine   int
	layCol    int
}

func isSubULPF32LitValue(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0 && v < F32SubULPTolThreshold
}

func (bc *layBodyChecker) inStdlibMathLam() bool {
	for k, active := range bc.lamCallStack {
		if active && (strings.HasPrefix(k, "stdlib__math.") || k == "Float>>max" || k == "Float>>min" || k == "Float>>nonZero") {
			return true
		}
	}
	return false
}

func (bc *layBodyChecker) currentLamMethodLabel() string {
	if len(bc.lamMethodOrder) == 0 {
		return ""
	}
	return bc.lamMethodOrder[len(bc.lamMethodOrder)-1]
}

func firstNonEmptyExprSpan(e Expr, defaultFile string) (file string, line, col int) {
	if e.Line > 0 {
		f := e.File
		if f == "" {
			f = defaultFile
		}
		return f, e.Line, e.Col
	}
	if e.Receiver != nil {
		if f, l, c := firstNonEmptyExprSpan(*e.Receiver, defaultFile); l > 0 {
			return f, l, c
		}
	}
	for _, a := range e.Args {
		if f, l, c := firstNonEmptyExprSpan(a, defaultFile); l > 0 {
			return f, l, c
		}
	}
	for _, el := range e.Tuple {
		if f, l, c := firstNonEmptyExprSpan(el, defaultFile); l > 0 {
			return f, l, c
		}
	}
	if e.BlockBody != nil {
		for _, asgn := range e.BlockBody.Assigns {
			if f, l, c := firstNonEmptyExprSpan(asgn.Value, defaultFile); l > 0 {
				return f, l, c
			}
		}
		if f, l, c := firstNonEmptyExprSpan(e.BlockBody.Result, defaultFile); l > 0 {
			return f, l, c
		}
	}
	return defaultFile, 0, 0
}

func isRelCompOp(op PrimOp) bool {
	return op == OpLt || op == OpLe || op == OpGt || op == OpGe
}

func cloneLocalValExprs(src map[string]Expr) map[string]Expr {
	out := make(map[string]Expr, len(src))
	for k, v := range src {
		out[k] = v
	}
	return out
}

func extractConstPosFloatLit(e Expr, localVals map[string]Expr, depth int) (float64, bool) {
	if depth > 8 {
		return 0, false
	}
	switch e.Kind {
	case ExprFloat:
		if e.FloatVal > 0 {
			return e.FloatVal, true
		}
	case ExprIdent:
		if !e.IsConst {
			if rhs, ok := localVals[e.Sym]; ok {
				return extractConstPosFloatLit(rhs, localVals, depth+1)
			}
		}
	case ExprSend:
		op := e.EffectiveOp()
		if (op == OpToF32 || op == OpToF64) && len(e.Args) == 0 && e.Receiver != nil {
			return extractConstPosFloatLit(*e.Receiver, localVals, depth+1)
		}
	}
	return 0, false
}

func unwrapTrivialBlockExpr(e Expr) Expr {
	if e.Kind == ExprBlock && e.BlockBody != nil && len(e.BlockPars) == 0 && len(e.BlockBody.Assigns) == 0 {
		return e.BlockBody.Result
	}
	return e
}

func exprIsSameClampLit(e Expr, lit float64, localVals map[string]Expr) bool {
	e = unwrapTrivialBlockExpr(e)
	if v, ok := extractConstPosFloatLit(e, localVals, 0); ok {
		diff := math.Abs(v - lit)
		return diff <= 1e-15*math.Max(1.0, math.Abs(lit))
	}
	return false
}

func exprSyntacticKey(e Expr) string {
	e = unwrapTrivialBlockExpr(e)
	if e.Kind == ExprSend {
		op := e.EffectiveOp()
		if (op == OpToF32 || op == OpToF64) && len(e.Args) == 0 && e.Receiver != nil {
			return exprSyntacticKey(*e.Receiver)
		}
	}
	return FormatExpr(e)
}

func stripAbsWrapper(e Expr, localVals map[string]Expr, depth int) Expr {
	if depth > 6 {
		return e
	}
	if e.Kind == ExprIdent && !e.IsConst {
		if rhs, ok := localVals[e.Sym]; ok {
			// Keep identifier checks at caller too; unwrap if rhs is an abs wrapper.
			inner := stripAbsWrapper(rhs, localVals, depth+1)
			if exprSyntacticKey(inner) != exprSyntacticKey(rhs) {
				return inner
			}
		}
	}
	if e.Kind != ExprSend {
		return e
	}
	effSel := e.EffectiveSelector(DialectScala)
	lowSel := strings.ToLower(effSel)
	if (lowSel == "abs" || strings.Contains(lowSel, "abs")) && len(e.Args) == 0 && e.Receiver != nil {
		return stripAbsWrapper(*e.Receiver, localVals, depth+1)
	}
	op := e.EffectiveOp()
	// `x.max(-x)` or `(-x).max(x)`
	if effSel == "max" && len(e.Args) == 1 && e.Receiver != nil {
		if e.Args[0].Kind == ExprSend && e.Args[0].EffectiveOp() == OpNeg && e.Args[0].Receiver != nil &&
			exprSyntacticKey(*e.Receiver) == exprSyntacticKey(*e.Args[0].Receiver) {
			return *e.Receiver
		}
		if e.Receiver.Kind == ExprSend && e.Receiver.EffectiveOp() == OpNeg && e.Receiver.Receiver != nil &&
			exprSyntacticKey(*e.Receiver.Receiver) == exprSyntacticKey(e.Args[0]) {
			return e.Args[0]
		}
	}
	// `select(d < 0.0, -d, d)` or `select(d > 0.0, d, -d)`
	if op == OpSelect && len(e.Args) == 2 {
		a0, a1 := e.Args[0], e.Args[1]
		if a0.Kind == ExprSend && a0.EffectiveOp() == OpNeg && a0.Receiver != nil &&
			exprSyntacticKey(*a0.Receiver) == exprSyntacticKey(a1) {
			return a1
		}
		if a1.Kind == ExprSend && a1.EffectiveOp() == OpNeg && a1.Receiver != nil &&
			exprSyntacticKey(*a1.Receiver) == exprSyntacticKey(a0) {
			return a0
		}
	}
	return e
}

func exprMentionsKey(e Expr, targetKeys map[string]bool, localVals map[string]Expr, depth int) bool {
	if depth > 6 || len(targetKeys) == 0 {
		return false
	}
	if targetKeys[exprSyntacticKey(e)] {
		return true
	}
	switch e.Kind {
	case ExprIdent:
		if !e.IsConst {
			if rhs, ok := localVals[e.Sym]; ok {
				return exprMentionsKey(rhs, targetKeys, localVals, depth+1)
			}
		}
	case ExprTuple:
		for _, el := range e.Tuple {
			if exprMentionsKey(el, targetKeys, localVals, depth) {
				return true
			}
		}
	case ExprBlock:
		if e.BlockBody != nil {
			for _, a := range e.BlockBody.Assigns {
				if exprMentionsKey(a.Value, targetKeys, localVals, depth) {
					return true
				}
			}
			return exprMentionsKey(e.BlockBody.Result, targetKeys, localVals, depth)
		}
	case ExprSend:
		if e.Receiver != nil && exprMentionsKey(*e.Receiver, targetKeys, localVals, depth) {
			return true
		}
		for _, a := range e.Args {
			if exprMentionsKey(a, targetKeys, localVals, depth) {
				return true
			}
		}
	}
	return false
}

func armDividesByGuardedTarget(arm Expr, otherExpr Expr, localVals map[string]Expr) bool {
	targets := map[string]bool{}
	addTarget := func(ex Expr) {
		k := exprSyntacticKey(ex)
		if k != "" && k != "?" {
			targets[k] = true
		}
	}
	addTarget(otherExpr)
	stripped := stripAbsWrapper(otherExpr, localVals, 0)
	addTarget(stripped)
	if stripped.Kind == ExprIdent && !stripped.IsConst {
		if rhs, ok := localVals[stripped.Sym]; ok {
			addTarget(stripAbsWrapper(rhs, localVals, 0))
		}
	}

	found := false
	var walkE func(e Expr)
	var walkB func(b Body)
	walkB = func(b Body) {
		for _, a := range b.Assigns {
			walkE(a.Value)
		}
		walkE(b.Result)
	}
	walkE = func(e Expr) {
		if found {
			return
		}
		switch e.Kind {
		case ExprTuple:
			for _, el := range e.Tuple {
				walkE(el)
			}
		case ExprBlock:
			if e.BlockBody != nil {
				walkB(*e.BlockBody)
			}
		case ExprSend:
			if e.EffectiveOp() == OpDiv && len(e.Args) == 1 {
				if exprMentionsKey(e.Args[0], targets, localVals, 0) {
					found = true
					return
				}
			}
			if e.Receiver != nil {
				walkE(*e.Receiver)
			}
			for _, a := range e.Args {
				walkE(a)
			}
		}
	}
	walkE(arm)
	return found
}

// markSafeSubULPComparisons scans a single Body scope (without descending into nested closures)
// and returns safeCmpPtrs identifying relational comparison *Expr nodes that act
// as floor/ceiling clamps (`select(x < 1e-12, 1e-12, x)`) or direct division-by-zero guards (`select(d > 1e-12, a / d, 0.0)`).
func markSafeSubULPComparisons(b *Body, outerVals map[string]Expr) map[*Expr]bool {
	localVals := cloneLocalValExprs(outerVals)
	safeCmps := map[*Expr]bool{}
	if b == nil {
		return safeCmps
	}
	cmpByVar := map[string]*Expr{}

	var collectControllingCmps func(cond *Expr, out *[]*Expr)
	collectControllingCmps = func(cond *Expr, out *[]*Expr) {
		if cond == nil {
			return
		}
		switch cond.Kind {
		case ExprIdent:
			if p, ok := cmpByVar[cond.Sym]; ok {
				*out = append(*out, p)
			}
		case ExprSend:
			op := cond.EffectiveOp()
			if isRelCompOp(op) && len(cond.Args) == 1 && cond.Receiver != nil {
				*out = append(*out, cond)
				return
			}
			if op == OpNot && cond.Receiver != nil {
				collectControllingCmps(cond.Receiver, out)
			} else if (op == OpAnd || op == OpOr) && cond.Receiver != nil && len(cond.Args) == 1 {
				collectControllingCmps(cond.Receiver, out)
				collectControllingCmps(&cond.Args[0], out)
			}
		}
	}

	inspectBranch := func(cond *Expr, tArm, fArm Expr) {
		var cmps []*Expr
		collectControllingCmps(cond, &cmps)
		for _, cp := range cmps {
			if cp.Receiver == nil || len(cp.Args) != 1 {
				continue
			}
			var lit float64
			var other Expr
			hasLit := false
			if v, ok := extractConstPosFloatLit(cp.Args[0], localVals, 0); ok && isSubULPF32LitValue(v) {
				lit, other, hasLit = v, *cp.Receiver, true
			} else if v, ok := extractConstPosFloatLit(*cp.Receiver, localVals, 0); ok && isSubULPF32LitValue(v) {
				lit, other, hasLit = v, cp.Args[0], true
			}
			if !hasLit {
				continue
			}
			otherKey := exprSyntacticKey(other)
			if (exprIsSameClampLit(tArm, lit, localVals) && exprSyntacticKey(fArm) == otherKey) ||
				(exprIsSameClampLit(fArm, lit, localVals) && exprSyntacticKey(tArm) == otherKey) {
				safeCmps[cp] = true
				continue
			}
			if armDividesByGuardedTarget(tArm, other, localVals) || armDividesByGuardedTarget(fArm, other, localVals) {
				safeCmps[cp] = true
			}
		}
	}

	var scanExpr func(ep *Expr)
	scanExpr = func(ep *Expr) {
		if ep == nil {
			return
		}
		switch ep.Kind {
		case ExprTuple:
			for i := range ep.Tuple {
				scanExpr(&ep.Tuple[i])
			}
		case ExprSend:
			op := ep.EffectiveOp()
			if (op == OpSelect || op == OpIf) && ep.Receiver != nil && len(ep.Args) == 2 {
				inspectBranch(ep.Receiver, ep.Args[0], ep.Args[1])
				// For `OpIf`, arms are 0-param `ExprBlock`s representing lazy control flow in the same scope:
				scanExpr(ep.Receiver)
				for i := 0; i < 2; i++ {
					if op == OpIf && ep.Args[i].Kind == ExprBlock && ep.Args[i].BlockBody != nil && len(ep.Args[i].BlockPars) == 0 {
						subB := ep.Args[i].BlockBody
						for j := range subB.Assigns {
							scanExpr(&subB.Assigns[j].Value)
						}
						scanExpr(&subB.Result)
					} else {
						scanExpr(&ep.Args[i])
					}
				}
				return
			}
			if ep.Receiver != nil {
				scanExpr(ep.Receiver)
			}
			for i := range ep.Args {
				scanExpr(&ep.Args[i])
			}
		}
	}

	for i := range b.Assigns {
		a := &b.Assigns[i]
		scanExpr(&a.Value)
		if a.Var != "" {
			localVals[a.Var] = a.Value
			if a.Value.Kind == ExprSend && isRelCompOp(a.Value.EffectiveOp()) {
				cmpByVar[a.Var] = &a.Value
			} else {
				delete(cmpByVar, a.Var)
			}
		} else {
			for _, tp := range a.TuplePat {
				if tp != "" && tp != "_" {
					delete(localVals, tp)
					delete(cmpByVar, tp)
				}
			}
		}
	}
	scanExpr(&b.Result)
	return safeCmps
}

func isCompileTimeConstAstExpr(e Expr, localVals map[string]Expr) bool {
	var check func(ex Expr, depth int) bool
	check = func(ex Expr, depth int) bool {
		if depth > 12 {
			return false
		}
		switch ex.Kind {
		case ExprInt, ExprFloat, ExprBool, ExprZeroCot, ExprSymbol:
			return true
		case ExprIdent:
			if ex.IsConst {
				return true
			}
			if rhs, ok := localVals[ex.Sym]; ok {
				return check(rhs, depth+1)
			}
			return false
		case ExprTuple:
			for _, el := range ex.Tuple {
				if !check(el, depth+1) {
					return false
				}
			}
			return true
		case ExprSend:
			op := ex.EffectiveOp()
			if op != OpNone && op != OpAt && op != OpApplyQuot {
				if ex.Receiver != nil && !check(*ex.Receiver, depth+1) {
					return false
				}
				for _, a := range ex.Args {
					if !check(a, depth+1) {
						return false
					}
				}
				return ex.Receiver != nil || len(ex.Args) > 0
			}
		}
		return false
	}
	return check(e, 0)
}

func identLooksLikeSquaredName(name string) bool {
	if strings.Contains(name, "Sq") || strings.HasSuffix(strings.ToLower(name), "sq") {
		return true
	}
	switch strings.ToLower(name) {
	case "r2", "d2", "l2", "ds2", "dr2":
		return true
	}
	return false
}

func identLooksLikeResidualOrDiffName(name string) bool {
	low := strings.ToLower(name)
	for _, kw := range []string{"err", "res", "tol", "diff", "delta", "step", "corr", "conv", "change", "du", "dx", "df"} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

func isStructuralSquaredExpr(e Expr, localVals map[string]Expr, depth int) bool {
	if depth > 8 {
		return false
	}
	switch e.Kind {
	case ExprIdent:
		if identLooksLikeSquaredName(e.Sym) {
			return true
		}
		if !e.IsConst {
			if rhs, ok := localVals[e.Sym]; ok {
				return isStructuralSquaredExpr(rhs, localVals, depth+1)
			}
		}
	case ExprSend:
		op := e.EffectiveOp()
		if (op == OpToF32 || op == OpToF64) && len(e.Args) == 0 && e.Receiver != nil {
			return isStructuralSquaredExpr(*e.Receiver, localVals, depth+1)
		}
		sel := e.EffectiveSelector(DialectScala)
		if (sel == "sq" || sel == "normSq" || sel == "lenSq" || sel == "magSq") && len(e.Args) == 0 {
			return true
		}
		if op == OpMul && e.Receiver != nil && len(e.Args) == 1 {
			if exprSyntacticKey(*e.Receiver) == exprSyntacticKey(e.Args[0]) {
				return true
			}
		}
		if op == OpAdd && e.Receiver != nil && len(e.Args) == 1 {
			return isStructuralSquaredExpr(*e.Receiver, localVals, depth+1) &&
				isStructuralSquaredExpr(e.Args[0], localVals, depth+1)
		}
	}
	return false
}

func exprHasDifferenceOrAbs(e Expr, localVals map[string]Expr, depth int) bool {
	if depth > 6 {
		return false
	}
	switch e.Kind {
	case ExprIdent:
		if identLooksLikeResidualOrDiffName(e.Sym) {
			return true
		}
		if !e.IsConst {
			if rhs, ok := localVals[e.Sym]; ok {
				return exprHasDifferenceOrAbs(rhs, localVals, depth+1)
			}
		}
	case ExprSend:
		op := e.EffectiveOp()
		if op == OpSub && len(e.Args) == 1 {
			return true
		}
		if e.EffectiveSelector(DialectScala) == "abs" {
			return true
		}
		if e.Receiver != nil && exprHasDifferenceOrAbs(*e.Receiver, localVals, depth+1) {
			return true
		}
		for _, a := range e.Args {
			if exprHasDifferenceOrAbs(a, localVals, depth+1) {
				return true
			}
		}
	}
	return false
}

func isSquaredOrUnderflowFloorAstExpr(other Expr, litVal float64, localVals map[string]Expr) bool {
	if isStructuralSquaredExpr(other, localVals, 0) {
		return true
	}
	// Ultra-tiny literals (<= 1e-18, e.g. 1e-20, 1e-24, 1e-30) on non-difference/non-residual expressions
	// are FLT_MIN underflow / zero-area guards rather than F64 convergence tolerances ported to F32.
	if litVal <= 1e-18 && !exprHasDifferenceOrAbs(other, localVals, 0) {
		return true
	}
	return false
}

func (bc *layBodyChecker) maybeRecordSubULPComparison(
	cmpExpr *Expr,
	op PrimOp,
	lhsOrig, rhsOrig *subULPLitOrigin,
	unifiedTy LayType,
	inLam bool,
	laySite Expr,
) {
	if bc.skipPerfHints || bc.inStdlibMathLam() {
		return
	}
	if cmpExpr == nil || cmpExpr.Receiver == nil || len(cmpExpr.Args) != 1 {
		return
	}
	if (lhsOrig == nil && rhsOrig == nil) || (lhsOrig != nil && rhsOrig != nil) {
		return
	}
	if bc.safeSubULPCmps != nil && bc.safeSubULPCmps[cmpExpr] {
		return
	}
	var orig *subULPLitOrigin
	var other Expr
	if rhsOrig != nil {
		orig = rhsOrig
		other = *cmpExpr.Receiver
	} else {
		orig = lhsOrig
		other = cmpExpr.Args[0]
	}
	if !isSubULPF32LitValue(orig.Val) {
		return
	}
	if isCompileTimeConstAstExpr(other, bc.activeLocalVals) {
		return
	}
	if isSquaredOrUnderflowFloorAstExpr(other, orig.Val, bc.activeLocalVals) {
		return
	}

	cand := subULPCandidate{
		val:    orig.Val,
		op:     op.Format(DialectScala),
		precTy: unifiedTy,
	}
	if orig.FromLam {
		cand.lamFile = orig.File
		cand.lamLine = orig.Line
		cand.lamCol = orig.Col
		cand.lamMethod = orig.LamMethod
		if cand.lamMethod == "" && inLam {
			cand.lamMethod = bc.currentLamMethodLabel()
		}
		if cand.lamLine == 0 && inLam {
			cand.lamFile, cand.lamLine, cand.lamCol = firstNonEmptyExprSpan(*cmpExpr, "")
		}
		if inLam {
			cand.layFile, cand.layLine, cand.layCol = firstNonEmptyExprSpan(laySite, bc.defaultFile)
		} else {
			cand.layFile, cand.layLine, cand.layCol = firstNonEmptyExprSpan(*cmpExpr, bc.defaultFile)
		}
	} else if inLam {
		// The sub-ULP literal itself came from `.lay` (e.g. passed as an argument into a `.lam` helper):
		// do not misattribute the `.lay` literal span as a `.lam` definition site.
		if orig.Line > 0 {
			cand.layFile, cand.layLine, cand.layCol = orig.File, orig.Line, orig.Col
		} else {
			cand.layFile, cand.layLine, cand.layCol = firstNonEmptyExprSpan(laySite, bc.defaultFile)
		}
	} else {
		cand.layFile, cand.layLine, cand.layCol = firstNonEmptyExprSpan(*cmpExpr, bc.defaultFile)
		if cand.layLine == 0 && orig.Line > 0 {
			cand.layFile, cand.layLine, cand.layCol = orig.File, orig.Line, orig.Col
		}
	}
	bc.subULPCands = append(bc.subULPCands, cand)
}

func (bc *layBodyChecker) maybeRecordSubULPSolves(
	solvesExpr *Expr,
	tolOrig *subULPLitOrigin,
	precTy LayType,
	inLam bool,
	laySite Expr,
) {
	if bc.skipPerfHints || bc.inStdlibMathLam() || tolOrig == nil || !isSubULPF32LitValue(tolOrig.Val) {
		return
	}
	cand := subULPCandidate{
		val:    tolOrig.Val,
		op:     "solves",
		precTy: precTy,
	}
	if tolOrig.FromLam {
		cand.lamFile = tolOrig.File
		cand.lamLine = tolOrig.Line
		cand.lamCol = tolOrig.Col
		cand.lamMethod = tolOrig.LamMethod
		if cand.lamMethod == "" && inLam {
			cand.lamMethod = bc.currentLamMethodLabel()
		}
		if cand.lamLine == 0 && inLam && solvesExpr != nil {
			cand.lamFile, cand.lamLine, cand.lamCol = firstNonEmptyExprSpan(*solvesExpr, "")
		}
		if inLam {
			cand.layFile, cand.layLine, cand.layCol = firstNonEmptyExprSpan(laySite, bc.defaultFile)
		} else if solvesExpr != nil {
			cand.layFile, cand.layLine, cand.layCol = firstNonEmptyExprSpan(*solvesExpr, bc.defaultFile)
		}
	} else if inLam {
		if tolOrig.Line > 0 {
			cand.layFile, cand.layLine, cand.layCol = tolOrig.File, tolOrig.Line, tolOrig.Col
		} else {
			cand.layFile, cand.layLine, cand.layCol = firstNonEmptyExprSpan(laySite, bc.defaultFile)
		}
	} else if solvesExpr != nil {
		cand.layFile, cand.layLine, cand.layCol = firstNonEmptyExprSpan(*solvesExpr, bc.defaultFile)
		if cand.layLine == 0 && tolOrig.Line > 0 {
			cand.layFile, cand.layLine, cand.layCol = tolOrig.File, tolOrig.Line, tolOrig.Col
		}
	}
	bc.subULPCands = append(bc.subULPCands, cand)
}

func (bc *layBodyChecker) promoteResolvedSubULPCandidates(typeSubst map[string]LayType) {
	if bc.skipPerfHints || len(bc.subULPCands) == 0 {
		return
	}
	for _, cand := range bc.subULPCands {
		resTy := substituteLayType(cand.precTy, typeSubst, nil).Deref()
		if resTy.Kind != LayF32 {
			continue
		}
		declKey := bc.declKey
		if bc.sig != nil && !bc.sig.decl.IsKernel && len(typeSubst) > 0 {
			selName, _ := bc.chk.computeMonoSelectorForSig(bc.sig, typeSubst)
			if bc.sig.isInstance {
				recv := bc.chk.mapLayReceiverToCorpusReceiver(substituteLayType(bc.sig.recvType, typeSubst, nil))
				declKey = recv + ">>" + selName
			} else {
				declKey = bc.sig.pkg.modName + "." + selName
			}
		}
		if declKey == "" {
			continue
		}
		bc.chk.subULPTolSites = append(bc.chk.subULPTolSites, SubULPTolSite{
			Val:       cand.val,
			Op:        cand.op,
			LamFile:   cand.lamFile,
			LamLine:   cand.lamLine,
			LamCol:    cand.lamCol,
			LamMethod: cand.lamMethod,
			LayFile:   cand.layFile,
			LayLine:   cand.layLine,
			LayCol:    cand.layCol,
			LayDecl:   bc.declLabel,
			DeclKey:   declKey,
			IsKernel:  bc.declIsKernel,
		})
	}
}

func normalizeSubULPTolSites(sites []SubULPTolSite) []SubULPTolSite {
	if len(sites) == 0 {
		return nil
	}
	seen := make(map[SubULPTolSite]bool, len(sites))
	out := make([]SubULPTolSite, 0, len(sites))
	for _, s := range sites {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i], out[j]
		if a.LayFile != b.LayFile {
			return a.LayFile < b.LayFile
		}
		if a.LayLine != b.LayLine {
			return a.LayLine < b.LayLine
		}
		if a.LayCol != b.LayCol {
			return a.LayCol < b.LayCol
		}
		if a.LamFile != b.LamFile {
			return a.LamFile < b.LamFile
		}
		if a.LamLine != b.LamLine {
			return a.LamLine < b.LamLine
		}
		if a.LamCol != b.LamCol {
			return a.LamCol < b.LamCol
		}
		return a.LayDecl < b.LayDecl
	})
	return out
}
