package ast

import (
	"math"
	"sort"
	"strings"
)

// F32SubULPTolThreshold is just below IEEE-754 F32 machine epsilon (2^-23 ~= 1.1920929e-7).
// Positive tolerances strictly below this threshold cannot distinguish 1-ULP differences around O(1) in F32.
const F32SubULPTolThreshold = 1e-7

// F32NormalMin is IEEE-754 binary32 minimum positive normal magnitude (FLT_MIN = 2^-126 ~= 1.1754944e-38).
// Any positive threshold 0 < val < F32NormalMin is subnormal in F32 and underflows / flushes to 0.0f on GPU FTZ.
const F32NormalMin = 1.1754944e-38

// SubULPTolSite records a relational comparison (<, <=, >, >=) or .solves tolerance
// where a positive nonzero float literal 0 < Val < 1e-7 specialized to F32 precision.
type SubULPTolSite struct {
	Val           float64
	Op            string // "<", "<=", ">", ">=", "solves"
	IsSubnormal   bool   // true when 0 < Val < F32NormalMin (subnormal / FTZ underflow in F32)
	IsPolymorphic bool   // true when specialized from .lam, generic [T: Float] .lay, or unsuffixed literal
	LamFile       string // non-empty when the comparison or literal originated in .lam
	LamLine       int
	LamCol        int
	LamMethod     string // enclosing .lam method (e.g. "solveKepler" or "Panel.step")
	LayFile       string // .lay call site (when specialized from .lam) or .lay comparison site
	LayLine       int
	LayCol        int
	LayDecl       string // human-readable enclosing .lay def / kernel def name
	DeclKey       string // Corpus kernel selector or MethodDecl.Key() for reachability filtering
	IsKernel      bool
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
	val           float64
	op            string
	precTy        LayType
	guards        []laySelectPrecGuard
	isPolymorphic bool
	lamFile       string
	lamLine       int
	lamCol        int
	lamMethod     string
	layFile       string
	layLine       int
	layCol        int
}

func isSubULPF32LitValue(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0 && v < F32SubULPTolThreshold
}

func isSubnormalF32LitValue(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0 && v < F32NormalMin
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

func (bc *layBodyChecker) sigHasValueTypeParams() bool {
	if bc.sig == nil {
		return false
	}
	for _, tp := range bc.sig.typeParams {
		if tp.Bound != ScalaBoundDim {
			return true
		}
	}
	return false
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

func extractConstFiniteFloat(e Expr, localVals map[string]Expr, depth int) (val float64, hasFloat bool, ok bool) {
	if depth > 10 {
		return 0, false, false
	}
	e = unwrapTrivialBlockExpr(e)
	switch e.Kind {
	case ExprFloat:
		if math.IsNaN(e.FloatVal) || math.IsInf(e.FloatVal, 0) {
			return 0, false, false
		}
		return e.FloatVal, true, true
	case ExprInt:
		return float64(e.IntVal), false, true
	case ExprIdent:
		if !e.IsConst {
			if rhs, exists := localVals[e.Sym]; exists {
				return extractConstFiniteFloat(rhs, localVals, depth+1)
			}
		}
	case ExprSend:
		op := e.EffectiveOp()
		if (op == OpToF32 || op == OpToF64) && len(e.Args) == 0 && e.Receiver != nil {
			v, _, innerOK := extractConstFiniteFloat(*e.Receiver, localVals, depth+1)
			return v, true, innerOK
		}
		if op == OpNeg && len(e.Args) == 0 && e.Receiver != nil {
			v, hf, innerOK := extractConstFiniteFloat(*e.Receiver, localVals, depth+1)
			return -v, hf, innerOK
		}
		if e.EffectiveSelector(DialectScala) == "sq" && len(e.Args) == 0 && e.Receiver != nil {
			v, hf, innerOK := extractConstFiniteFloat(*e.Receiver, localVals, depth+1)
			if !innerOK || !hf {
				return 0, false, false
			}
			p := v * v
			if math.IsNaN(p) || math.IsInf(p, 0) {
				return 0, false, false
			}
			return p, true, true
		}
		if (op == OpMul || op == OpDiv || op == OpAdd || op == OpSub) && e.Receiver != nil && len(e.Args) == 1 {
			lv, lhf, lok := extractConstFiniteFloat(*e.Receiver, localVals, depth+1)
			rv, rhf, rok := extractConstFiniteFloat(e.Args[0], localVals, depth+1)
			if !lok || !rok || (!lhf && !rhf) {
				return 0, false, false
			}
			var res float64
			switch op {
			case OpMul:
				res = lv * rv
			case OpDiv:
				if rv == 0 {
					return 0, false, false
				}
				res = lv / rv
			case OpAdd:
				res = lv + rv
			case OpSub:
				res = lv - rv
			}
			if math.IsNaN(res) || math.IsInf(res, 0) {
				return 0, false, false
			}
			return res, true, true
		}
	}
	return 0, false, false
}

func extractConstPosFloatLit(e Expr, localVals map[string]Expr, depth int) (float64, bool) {
	v, hasFloat, ok := extractConstFiniteFloat(e, localVals, depth)
	if ok && hasFloat && v > 0 {
		return v, true
	}
	return 0, false
}

func exprHasExplicitF32Suffix(e Expr, localVals map[string]Expr, depth int) bool {
	if depth > 8 {
		return false
	}
	e = unwrapTrivialBlockExpr(e)
	switch e.Kind {
	case ExprFloat:
		return e.FloatSuffix == 'f'
	case ExprIdent:
		if !e.IsConst {
			if rhs, ok := localVals[e.Sym]; ok {
				return exprHasExplicitF32Suffix(rhs, localVals, depth+1)
			}
		}
	case ExprSend:
		op := e.EffectiveOp()
		if op == OpToF32 && len(e.Args) == 0 {
			return true
		}
		if e.Receiver != nil && exprHasExplicitF32Suffix(*e.Receiver, localVals, depth+1) {
			return true
		}
		for _, a := range e.Args {
			if exprHasExplicitF32Suffix(a, localVals, depth+1) {
				return true
			}
		}
	}
	return false
}

func unwrapLocalValOriginExpr(e Expr, localVals map[string]Expr, depth int) Expr {
	if depth > 8 {
		return e
	}
	e = unwrapTrivialBlockExpr(e)
	if e.Kind == ExprIdent && !e.IsConst {
		if rhs, ok := localVals[e.Sym]; ok {
			return unwrapLocalValOriginExpr(rhs, localVals, depth+1)
		}
	}
	return e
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

func exprTargetAndRootKeys(ex Expr, localVals map[string]Expr) map[string]bool {
	keys := map[string]bool{}
	add := func(e Expr) {
		k := exprSyntacticKey(e)
		if k != "" && k != "?" {
			keys[k] = true
		}
	}
	add(ex)
	stripped := stripAbsWrapper(ex, localVals, 0)
	add(stripped)
	// Also include struct receiver for field projections like `p.y.atan2(p.x)` guarded by `p.norm > 1e-12`:
	if stripped.Kind == ExprSend && stripped.EffectiveOp() == OpNone && len(stripped.Args) == 0 && stripped.Receiver != nil {
		if !isCompileTimeConstAstExpr(*stripped.Receiver, localVals) {
			add(*stripped.Receiver)
		}
	}
	return keys
}

func identLooksLikeRadialAtan2GuardName(name string) bool {
	if identLooksLikeResidualOrDiffName(name) {
		return false
	}
	if identLooksLikeSquaredName(name) {
		return true
	}
	switch strings.ToLower(name) {
	case "r", "rad", "radius", "hypot", "norm", "mag", "dist", "len":
		return true
	}
	return false
}

func exprValidForRadialAtan2Guard(other Expr, yExpr, xExpr Expr, curVals map[string]Expr) bool {
	if exprHasUnsubsquaredDifference(other, curVals, 0) {
		return false
	}
	yKeys := exprTargetAndRootKeys(yExpr, curVals)
	xKeys := exprTargetAndRootKeys(xExpr, curVals)
	if exprMentionsKey(other, yKeys, curVals, 0) && exprMentionsKey(other, xKeys, curVals, 0) {
		return true
	}
	stripped := stripAbsWrapper(other, curVals, 0)
	if stripped.Kind == ExprIdent && !stripped.IsConst {
		if _, hasLocal := curVals[stripped.Sym]; !hasLocal && identLooksLikeRadialAtan2GuardName(stripped.Sym) {
			return true
		}
	}
	return false
}

// armDividesByGuardedTarget reports whether `arm` evaluates a singularity-sensitive primitive
// (`OpDiv` denominator, `OpRsqrt` receiver, `OpLn` receiver, or `OpAtan2` receiver/arg) on `otherExpr`.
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
	var walkE func(e Expr, curVals map[string]Expr)
	var walkB func(b Body, curVals map[string]Expr)
	walkB = func(b Body, curVals map[string]Expr) {
		nextVals := cloneLocalValExprs(curVals)
		for _, a := range b.Assigns {
			walkE(a.Value, nextVals)
			if found {
				return
			}
			if a.Var != "" {
				nextVals[a.Var] = a.Value
			} else {
				for _, tp := range a.TuplePat {
					if tp != "" && tp != "_" {
						delete(nextVals, tp)
					}
				}
			}
		}
		walkE(b.Result, nextVals)
	}
	walkE = func(e Expr, curVals map[string]Expr) {
		if found {
			return
		}
		switch e.Kind {
		case ExprTuple:
			for _, el := range e.Tuple {
				walkE(el, curVals)
			}
		case ExprBlock:
			if e.BlockBody != nil {
				walkB(*e.BlockBody, curVals)
			}
		case ExprSend:
			op := e.EffectiveOp()
			switch {
			case op == OpDiv && len(e.Args) == 1:
				if exprMentionsKey(e.Args[0], targets, curVals, 0) {
					found = true
					return
				}
			case (op == OpRsqrt || op == OpLn) && len(e.Args) == 0 && e.Receiver != nil:
				if exprMentionsKey(*e.Receiver, targets, curVals, 0) {
					found = true
					return
				}
			case op == OpAtan2 && len(e.Args) == 1 && e.Receiver != nil:
				if exprMentionsKey(*e.Receiver, targets, curVals, 0) ||
					exprMentionsKey(e.Args[0], targets, curVals, 0) ||
					exprValidForRadialAtan2Guard(otherExpr, *e.Receiver, e.Args[0], curVals) {
					found = true
					return
				}
			}
			if e.Receiver != nil {
				walkE(*e.Receiver, curVals)
			}
			for _, a := range e.Args {
				walkE(a, curVals)
			}
		}
	}
	walkE(arm, localVals)
	return found
}

// markSafeSubULPComparisons scans a single Body scope (without descending into nested closures)
// and returns safeCmpPtrs identifying relational comparison *Expr nodes that act
// as floor/ceiling clamps (`select(x < 1e-12, 1e-12, x)`), singularity guards (`/, .rsqrt, .ln, .atan2`),
// or conditions consumed exclusively inside the `onF64` arm (`Args[1]`) of `selectPrec(onF32, onF64)`.
// Subnormal F32 thresholds (`0 < lit < F32NormalMin`) are never marked safe for F32 clamps or singularity guards.
func markSafeSubULPComparisons(b *Body, outerVals map[string]Expr) map[*Expr]bool {
	localVals := cloneLocalValExprs(outerVals)
	safeCmps := map[*Expr]bool{}
	if b == nil {
		return safeCmps
	}
	cmpByVar := map[string]*Expr{}
	usedInF64Arm := map[string]bool{}
	usedOutsideF64Arm := map[string]bool{}
	f64ArmDepth := 0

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
			// Subnormal F32 thresholds (< FLT_MIN ~= 1.1754944e-38) flush to 0.0f on GPU FTZ and are never safe!
			if !hasLit || lit < F32NormalMin {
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
		case ExprIdent:
			if !ep.IsConst {
				if f64ArmDepth > 0 {
					usedInF64Arm[ep.Sym] = true
				} else {
					usedOutsideF64Arm[ep.Sym] = true
				}
			}
		case ExprTuple:
			for i := range ep.Tuple {
				scanExpr(&ep.Tuple[i])
			}
		case ExprSend:
			op := ep.EffectiveOp()
			if op == OpSelectPrec && len(ep.Args) == 2 {
				scanExpr(&ep.Args[0])
				f64ArmDepth++
				scanExpr(&ep.Args[1])
				f64ArmDepth--
				return
			}
			if f64ArmDepth > 0 && isRelCompOp(op) && ep.Receiver != nil && len(ep.Args) == 1 {
				if !exprHasExplicitF32Suffix(*ep, localVals, 0) {
					safeCmps[ep] = true
				}
			}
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

	for sym, cp := range cmpByVar {
		if usedInF64Arm[sym] && !usedOutsideF64Arm[sym] && !exprHasExplicitF32Suffix(*cp, localVals, 0) {
			safeCmps[cp] = true
		}
	}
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

func splitIdentWords(name string) []string {
	var words []string
	var cur strings.Builder
	flush := func() {
		if cur.Len() > 0 {
			words = append(words, strings.ToLower(cur.String()))
			cur.Reset()
		}
	}
	for i := 0; i < len(name); i++ {
		c := name[i]
		if c == '_' || c == '.' || c == ':' {
			flush()
			continue
		}
		if cur.Len() > 0 {
			prev := name[i-1]
			prevUpper := prev >= 'A' && prev <= 'Z'
			prevLower := prev >= 'a' && prev <= 'z'
			prevDigit := prev >= '0' && prev <= '9'
			curUpper := c >= 'A' && c <= 'Z'
			curLower := c >= 'a' && c <= 'z'
			curDigit := c >= '0' && c <= '9'
			nextLower := i+1 < len(name) && name[i+1] >= 'a' && name[i+1] <= 'z'
			switch {
			case prevLower && curUpper:
				flush()
			case prevUpper && curUpper && nextLower:
				flush()
			case (prevUpper || prevLower) && curDigit:
				flush()
			case prevDigit && (curUpper || curLower):
				flush()
			}
			_ = curLower
		}
		cur.WriteByte(c)
	}
	flush()
	return words
}

func identLooksLikeSquaredName(name string) bool {
	if strings.Contains(name, "Sq") || strings.HasSuffix(strings.ToLower(name), "sq") {
		return true
	}
	for _, w := range splitIdentWords(name) {
		if w == "sq" || w == "squared" {
			return true
		}
	}
	switch strings.ToLower(name) {
	case "r2", "d2", "l2", "ds2", "dr2", "norm2", "mag2", "len2", "dist2":
		return true
	}
	return false
}

func identLooksLikeSolverErrorName(name string) bool {
	for _, w := range splitIdentWords(name) {
		switch {
		case strings.HasPrefix(w, "err"),
			w == "res" || strings.HasPrefix(w, "resid"),
			w == "tol" || strings.HasPrefix(w, "toler"),
			w == "corr" || strings.HasPrefix(w, "correct"),
			w == "conv" || strings.HasPrefix(w, "converg"):
			return true
		}
	}
	return false
}

func identLooksLikeResidualOrDiffName(name string) bool {
	if identLooksLikeSolverErrorName(name) {
		return true
	}
	for _, w := range splitIdentWords(name) {
		switch {
		case strings.HasPrefix(w, "diff"),
			strings.HasPrefix(w, "delta"),
			strings.HasPrefix(w, "step"),
			strings.HasPrefix(w, "change"),
			w == "du" || w == "dx" || w == "df":
			return true
		}
	}
	return false
}

func identLooksLikeAreaOrDetName(name string) bool {
	if identLooksLikeResidualOrDiffName(name) {
		return false
	}
	for _, w := range splitIdentWords(name) {
		switch {
		case w == "area" || w == "areas",
			w == "det" || strings.HasPrefix(w, "determinant"),
			w == "jac" || strings.HasPrefix(w, "jacobian"):
			return true
		}
	}
	return false
}

func identLooksLikeVolumeName(name string) bool {
	if identLooksLikeResidualOrDiffName(name) {
		return false
	}
	for _, w := range splitIdentWords(name) {
		if w == "vol" || w == "vols" || w == "volume" || w == "volumes" {
			return true
		}
	}
	return false
}

func identGeometricDegree(name string) int {
	if identLooksLikeResidualOrDiffName(name) {
		return 1
	}
	if identLooksLikeVolumeName(name) {
		return 3
	}
	if identLooksLikeSquaredName(name) || identLooksLikeAreaOrDetName(name) {
		return 2
	}
	return 1
}

func isStructuralSquaredExpr(e Expr, localVals map[string]Expr, depth int) bool {
	if depth > 8 {
		return false
	}
	e = unwrapTrivialBlockExpr(e)
	switch e.Kind {
	case ExprIdent:
		if identLooksLikeSquaredName(e.Sym) && !isCompileTimeConstAstExpr(e, localVals) {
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
		if op == OpNone && len(e.Args) == 0 && identLooksLikeSquaredName(sel) {
			return true
		}
		if sel == "dot" && e.Receiver != nil && len(e.Args) == 1 &&
			exprSyntacticKey(*e.Receiver) == exprSyntacticKey(e.Args[0]) {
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

// exprGeometricDegree estimates the homogeneous geometric length degree of `e`:
//   - compile-time constants (e.g. `0.5`, `2.0`): degree `0`
//   - linear coordinates / distances / `rSq.sqrt` / `(p - q).norm`: degree `1`
//   - squared magnitudes, `.cross(...)`, `la * lb`, `area`/`det`/`jac`: degree `2`
//   - `rSafe * rSq`, `la * lb * lc`, `vol`/`volume`: degree `3` (or higher)
func exprGeometricDegree(e Expr, localVals map[string]Expr, depth int) int {
	if depth > 10 {
		return 1
	}
	e = unwrapTrivialBlockExpr(e)
	if isCompileTimeConstAstExpr(e, localVals) {
		return 0
	}
	switch e.Kind {
	case ExprIdent:
		if identLooksLikeResidualOrDiffName(e.Sym) {
			return 1
		}
		nameDeg := identGeometricDegree(e.Sym)
		if !e.IsConst {
			if rhs, ok := localVals[e.Sym]; ok {
				rhsDeg := exprGeometricDegree(rhs, localVals, depth+1)
				if nameDeg > rhsDeg {
					return nameDeg
				}
				return rhsDeg
			}
		}
		return nameDeg

	case ExprSend:
		op := e.EffectiveOp()
		if (op == OpToF32 || op == OpToF64 || op == OpNeg) && len(e.Args) == 0 && e.Receiver != nil {
			return exprGeometricDegree(*e.Receiver, localVals, depth+1)
		}
		if op == OpSqrt && len(e.Args) == 0 && e.Receiver != nil {
			d := exprGeometricDegree(*e.Receiver, localVals, depth+1)
			if d/2 >= 1 {
				return d / 2
			}
			return 1
		}
		if op == OpMul && e.Receiver != nil && len(e.Args) == 1 {
			if v, _, ok := extractConstFiniteFloat(*e.Receiver, localVals, 0); ok && v == 0 {
				return 0
			}
			if v, _, ok := extractConstFiniteFloat(e.Args[0], localVals, 0); ok && v == 0 {
				return 0
			}
			if exprSyntacticKey(*e.Receiver) == exprSyntacticKey(e.Args[0]) {
				d := exprGeometricDegree(*e.Receiver, localVals, depth+1)
				if d < 1 {
					return 0
				}
				return 2 * d
			}
			return exprGeometricDegree(*e.Receiver, localVals, depth+1) +
				exprGeometricDegree(e.Args[0], localVals, depth+1)
		}
		if op == OpDiv && e.Receiver != nil && len(e.Args) == 1 {
			dNum := exprGeometricDegree(*e.Receiver, localVals, depth+1)
			dDen := exprGeometricDegree(e.Args[0], localVals, depth+1)
			if dNum-dDen >= 1 {
				return dNum - dDen
			}
			return 1
		}
		if op == OpAdd && e.Receiver != nil && len(e.Args) == 1 {
			if v, ok := extractConstPosFloatLit(e.Args[0], localVals, 0); ok && v < F32SubULPTolThreshold {
				return exprGeometricDegree(*e.Receiver, localVals, depth+1)
			}
			if v, ok := extractConstPosFloatLit(*e.Receiver, localVals, 0); ok && v < F32SubULPTolThreshold {
				return exprGeometricDegree(e.Args[0], localVals, depth+1)
			}
			d1 := exprGeometricDegree(*e.Receiver, localVals, depth+1)
			d2 := exprGeometricDegree(e.Args[0], localVals, depth+1)
			if d1 >= 1 && d2 >= 1 {
				if d1 < d2 {
					return d1
				}
				return d2
			}
			return 1
		}

		sel := e.EffectiveSelector(DialectScala)
		if (sel == "sq" || sel == "normSq" || sel == "lenSq" || sel == "magSq") && len(e.Args) == 0 {
			if e.Receiver != nil {
				d := exprGeometricDegree(*e.Receiver, localVals, depth+1)
				if d >= 1 {
					return 2 * d
				}
			}
			return 2
		}
		if sel == "cross" && e.Receiver != nil && len(e.Args) == 1 {
			d1 := exprGeometricDegree(*e.Receiver, localVals, depth+1)
			d2 := exprGeometricDegree(e.Args[0], localVals, depth+1)
			if d1+d2 >= 2 {
				return d1 + d2
			}
			return 2
		}
		if sel == "dot" && e.Receiver != nil && len(e.Args) == 1 {
			d1 := exprGeometricDegree(*e.Receiver, localVals, depth+1)
			d2 := exprGeometricDegree(e.Args[0], localVals, depth+1)
			if exprSyntacticKey(*e.Receiver) == exprSyntacticKey(e.Args[0]) {
				if d1 >= 1 {
					return 2 * d1
				}
				return 2
			}
			if d1 >= 2 || d2 >= 2 {
				return d1 + d2
			}
			return 1
		}
		if (sel == "norm" || sel == "len" || sel == "length" || sel == "mag" || sel == "magnitude") &&
			len(e.Args) == 0 && e.Receiver != nil {
			d := exprGeometricDegree(*e.Receiver, localVals, depth+1)
			if d >= 1 {
				return d
			}
			return 1
		}
		if op == OpNone && len(e.Args) == 0 {
			return identGeometricDegree(sel)
		}
	}
	return 1
}

func isPositiveGeometricMagnitudeSend(e Expr) bool {
	if e.Kind != ExprSend {
		return false
	}
	op := e.EffectiveOp()
	if op == OpMul && e.Receiver != nil && len(e.Args) == 1 &&
		exprSyntacticKey(*e.Receiver) == exprSyntacticKey(e.Args[0]) {
		return true
	}
	sel := e.EffectiveSelector(DialectScala)
	switch sel {
	case "sq", "normSq", "lenSq", "magSq", "norm", "len", "length", "mag", "magnitude":
		return len(e.Args) == 0 && e.Receiver != nil
	case "cross":
		return len(e.Args) == 1 && e.Receiver != nil
	case "dot":
		return len(e.Args) == 1 && e.Receiver != nil &&
			exprSyntacticKey(*e.Receiver) == exprSyntacticKey(e.Args[0])
	}
	return false
}

func exprMentionsSolverErrorIdent(e Expr, localVals map[string]Expr, depth int) bool {
	if depth > 6 {
		return false
	}
	e = unwrapTrivialBlockExpr(e)
	switch e.Kind {
	case ExprIdent:
		if identLooksLikeSolverErrorName(e.Sym) {
			return true
		}
		if !e.IsConst {
			if rhs, ok := localVals[e.Sym]; ok {
				return exprMentionsSolverErrorIdent(rhs, localVals, depth+1)
			}
		}
	case ExprSend:
		if e.EffectiveOp() == OpNone && len(e.Args) == 0 && identLooksLikeSolverErrorName(e.EffectiveSelector(DialectScala)) {
			return true
		}
		if e.Receiver != nil && exprMentionsSolverErrorIdent(*e.Receiver, localVals, depth+1) {
			return true
		}
		for _, a := range e.Args {
			if exprMentionsSolverErrorIdent(a, localVals, depth+1) {
				return true
			}
		}
	}
	return false
}

func exprRawMultiDimDetOrTripleProduct(e Expr, localVals map[string]Expr, depth int) int {
	if depth > 8 {
		return 1
	}
	e = unwrapTrivialBlockExpr(e)
	if isCompileTimeConstAstExpr(e, localVals) {
		return 0
	}
	if e.Kind == ExprSend {
		op := e.EffectiveOp()
		if (op == OpAdd || op == OpSub) && e.Receiver != nil && len(e.Args) == 1 {
			d1 := exprRawMultiDimDetOrTripleProduct(*e.Receiver, localVals, depth+1)
			d2 := exprRawMultiDimDetOrTripleProduct(e.Args[0], localVals, depth+1)
			if d1 >= 2 && d2 >= 2 {
				if d1 < d2 {
					return d1
				}
				return d2
			}
			return 1
		}
		if op == OpMul && e.Receiver != nil && len(e.Args) == 1 {
			return exprRawMultiDimDetOrTripleProduct(*e.Receiver, localVals, depth+1) +
				exprRawMultiDimDetOrTripleProduct(e.Args[0], localVals, depth+1)
		}
		if op == OpDiv && e.Receiver != nil && len(e.Args) == 1 {
			dNum := exprRawMultiDimDetOrTripleProduct(*e.Receiver, localVals, depth+1)
			dDen := exprRawMultiDimDetOrTripleProduct(e.Args[0], localVals, depth+1)
			if dNum-dDen >= 1 {
				return dNum - dDen
			}
			return 1
		}
	}
	return exprGeometricDegree(e, localVals, depth)
}

func exprHasUnsubsquaredDifference(e Expr, localVals map[string]Expr, depth int) bool {
	if depth > 8 {
		return false
	}
	e = unwrapTrivialBlockExpr(e)
	switch e.Kind {
	case ExprIdent:
		if identLooksLikeResidualOrDiffName(e.Sym) {
			return true
		}
		if !e.IsConst {
			if rhs, ok := localVals[e.Sym]; ok {
				return exprHasUnsubsquaredDifference(rhs, localVals, depth+1)
			}
		}
	case ExprSend:
		if isPositiveGeometricMagnitudeSend(e) {
			return exprMentionsSolverErrorIdent(e, localVals, depth+1)
		}
		op := e.EffectiveOp()
		if op == OpSub && len(e.Args) == 1 {
			return true
		}
		if op == OpNone && len(e.Args) == 0 && identLooksLikeResidualOrDiffName(e.EffectiveSelector(DialectScala)) {
			return true
		}
		if e.Receiver != nil && exprHasUnsubsquaredDifference(*e.Receiver, localVals, depth+1) {
			return true
		}
		for _, a := range e.Args {
			if exprHasUnsubsquaredDifference(a, localVals, depth+1) {
				return true
			}
		}
	}
	return false
}

func exprHasDifferenceOrAbs(e Expr, localVals map[string]Expr, depth int) bool {
	if depth > 8 {
		return false
	}
	e = unwrapTrivialBlockExpr(e)
	switch e.Kind {
	case ExprIdent:
		if identLooksLikeResidualOrDiffName(e.Sym) {
			return true
		}
		if !e.IsConst {
			if rhs, ok := localVals[e.Sym]; ok {
				// Allow 2D/3D determinant / shoelace-area / triple-product definitions bound directly
				// to an `area`/`det`/`jac`/`vol`-named local when free of solver residual identifiers:
				if (identLooksLikeAreaOrDetName(e.Sym) || identLooksLikeVolumeName(e.Sym)) &&
					!exprMentionsSolverErrorIdent(rhs, localVals, depth+1) &&
					exprRawMultiDimDetOrTripleProduct(rhs, localVals, depth+1) >= 2 {
					return false
				}
				return exprHasDifferenceOrAbs(rhs, localVals, depth+1)
			}
		}
	case ExprSend:
		// Coordinate displacements `(v1 - v0)` or `dx` inside `.norm`/`.normSq`/`.sq`/`.cross`/`x * x`
		// produce unsigned/positive geometric magnitudes rather than cancellation residuals.
		if isPositiveGeometricMagnitudeSend(e) {
			return exprMentionsSolverErrorIdent(e, localVals, depth+1)
		}
		op := e.EffectiveOp()
		if op == OpSub && len(e.Args) == 1 {
			return true
		}
		sel := e.EffectiveSelector(DialectScala)
		lowSel := strings.ToLower(sel)
		if (lowSel == "abs" || strings.Contains(lowSel, "abs")) && len(e.Args) == 0 {
			return true
		}
		if op == OpSelect && len(e.Args) == 2 && exprSyntacticKey(stripAbsWrapper(e, nil, 0)) != exprSyntacticKey(e) {
			return true
		}
		if op == OpNone && len(e.Args) == 0 && identLooksLikeResidualOrDiffName(sel) {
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
	// Subnormal F32 thresholds (< FLT_MIN ~= 1.1754944e-38) underflow / flush to 0.0f on GPU FTZ
	// and must ALWAYS be flagged when specialized to F32.
	if litVal < F32NormalMin {
		return false
	}
	if isStructuralSquaredExpr(other, localVals, 0) {
		return true
	}
	// Higher-degree (degree >= 2) geometric products & area/volume/determinant magnitudes
	// without cancellation differences or residual names (e.g. rSafe * rSq > 1e-12,
	// la * lb * lc <= 1e-12, wt.area > 1e-14, 0.5 * (v1 - v0).cross(v2 - v0).norm > 1e-14).
	if exprGeometricDegree(other, localVals, 0) >= 2 && !exprHasDifferenceOrAbs(other, localVals, 0) {
		return true
	}
	// Ultra-tiny normalized F32 literals (F32NormalMin <= litVal <= 1e-18, e.g. 1e-20, 1e-24, 1e-30)
	// on non-difference/non-residual expressions are FLT_MIN underflow / zero-area guards
	// rather than F64 convergence tolerances ported to F32.
	if litVal <= 1e-18 && !exprHasDifferenceOrAbs(other, localVals, 0) {
		return true
	}
	return false
}

func (bc *layBodyChecker) synthSubULPLitOrigin(parentExpr *Expr, litExpr Expr, val float64, inLam bool) *subULPLitOrigin {
	f, l, c := firstNonEmptyExprSpan(litExpr, "")
	if l == 0 && parentExpr != nil {
		f, l, c = firstNonEmptyExprSpan(*parentExpr, "")
	}
	if l == 0 {
		root := unwrapLocalValOriginExpr(litExpr, bc.activeLocalVals, 0)
		f, l, c = firstNonEmptyExprSpan(root, "")
	}
	if inLam {
		fromLam := f == "" || strings.HasSuffix(f, ".lam") || f == "<companion.lam>" || f == "<memory>"
		if fromLam {
			return &subULPLitOrigin{
				Val:       val,
				File:      f,
				Line:      l,
				Col:       c,
				FromLam:   true,
				LamMethod: bc.currentLamMethodLabel(),
			}
		}
		return &subULPLitOrigin{Val: val, File: f, Line: l, Col: c}
	}
	if f == "" {
		f = bc.defaultFile
	}
	return &subULPLitOrigin{Val: val, File: f, Line: l, Col: c}
}

func isDeadSelectPrecForF32SubULP(guards []laySelectPrecGuard, typeSubst map[string]LayType) bool {
	if dead, _ := selectPrecGuardsStatus(guards, typeSubst); dead {
		return true
	}
	for _, g := range guards {
		if g.Arm != 64 {
			continue
		}
		if g.Meta == nil {
			return true
		}
		gr := g.Meta.find()
		if gr.resolved == nil {
			return true
		}
		gt := substituteLayType(*gr.resolved, typeSubst, nil).Deref()
		// `selectPrec(onF32, onF64)` discards `Args[1]` (`onF64`, `Arm == 64`) unless resolved to `LayF64`.
		if gt.Kind != LayF64 {
			return true
		}
	}
	return false
}

func (bc *layBodyChecker) copyActivePrecGuards() []laySelectPrecGuard {
	if len(bc.curPrecGuards) == 0 {
		return nil
	}
	return append([]laySelectPrecGuard(nil), bc.curPrecGuards...)
}

func (bc *layBodyChecker) maybeRecordSubULPComparison(
	cmpExpr *Expr,
	op PrimOp,
	lhsOrig, rhsOrig *subULPLitOrigin,
	unifiedTy LayType,
	inLam bool,
	laySite Expr,
) {
	if bc.skipPerfHints {
		return
	}
	if cmpExpr == nil || cmpExpr.Receiver == nil || len(cmpExpr.Args) != 1 {
		return
	}
	if lhsOrig == nil && rhsOrig == nil {
		if v, ok := extractConstPosFloatLit(cmpExpr.Args[0], bc.activeLocalVals, 0); ok && isSubULPF32LitValue(v) {
			rhsOrig = bc.synthSubULPLitOrigin(cmpExpr, cmpExpr.Args[0], v, inLam)
		}
		if v, ok := extractConstPosFloatLit(*cmpExpr.Receiver, bc.activeLocalVals, 0); ok && isSubULPF32LitValue(v) {
			lhsOrig = bc.synthSubULPLitOrigin(cmpExpr, *cmpExpr.Receiver, v, inLam)
		}
	}
	if (lhsOrig == nil && rhsOrig == nil) || (lhsOrig != nil && rhsOrig != nil) {
		return
	}
	var orig *subULPLitOrigin
	var litExpr, other Expr
	if rhsOrig != nil {
		orig = rhsOrig
		litExpr = cmpExpr.Args[0]
		other = *cmpExpr.Receiver
	} else {
		orig = lhsOrig
		litExpr = *cmpExpr.Receiver
		other = cmpExpr.Args[0]
	}
	if !isSubULPF32LitValue(orig.Val) {
		return
	}
	// Subnormal F32 thresholds (< FLT_MIN) flush to 0.0f on GPU FTZ and bypass stdlib.math / clamp / guard exemptions.
	if orig.Val >= F32NormalMin {
		if bc.inStdlibMathLam() {
			return
		}
		if bc.safeSubULPCmps != nil && bc.safeSubULPCmps[cmpExpr] {
			return
		}
	}
	if isCompileTimeConstAstExpr(other, bc.activeLocalVals) {
		return
	}
	if isSquaredOrUnderflowFloorAstExpr(other, orig.Val, bc.activeLocalVals) {
		return
	}

	isPoly := inLam || orig.FromLam || bc.sigHasValueTypeParams() || !exprHasExplicitF32Suffix(litExpr, bc.activeLocalVals, 0)
	cand := subULPCandidate{
		val:           orig.Val,
		op:            op.Format(DialectScala),
		precTy:        unifiedTy,
		guards:        bc.copyActivePrecGuards(),
		isPolymorphic: isPoly,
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
	if bc.skipPerfHints {
		return
	}
	if tolOrig == nil && solvesExpr != nil && len(solvesExpr.Args) >= 1 {
		if v, ok := extractConstPosFloatLit(solvesExpr.Args[0], bc.activeLocalVals, 0); ok && isSubULPF32LitValue(v) {
			tolOrig = bc.synthSubULPLitOrigin(solvesExpr, solvesExpr.Args[0], v, inLam)
		}
	}
	if tolOrig == nil || !isSubULPF32LitValue(tolOrig.Val) {
		return
	}
	if tolOrig.Val >= F32NormalMin && bc.inStdlibMathLam() {
		return
	}
	hasExplicitF32 := false
	if solvesExpr != nil && len(solvesExpr.Args) >= 1 {
		hasExplicitF32 = exprHasExplicitF32Suffix(solvesExpr.Args[0], bc.activeLocalVals, 0)
	}
	isPoly := inLam || tolOrig.FromLam || bc.sigHasValueTypeParams() || !hasExplicitF32
	cand := subULPCandidate{
		val:           tolOrig.Val,
		op:            "solves",
		precTy:        precTy,
		guards:        bc.copyActivePrecGuards(),
		isPolymorphic: isPoly,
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
		if isDeadSelectPrecForF32SubULP(cand.guards, typeSubst) {
			continue
		}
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
			Val:           cand.val,
			Op:            cand.op,
			IsSubnormal:   isSubnormalF32LitValue(cand.val),
			IsPolymorphic: cand.isPolymorphic,
			LamFile:       cand.lamFile,
			LamLine:       cand.lamLine,
			LamCol:        cand.lamCol,
			LamMethod:     cand.lamMethod,
			LayFile:       cand.layFile,
			LayLine:       cand.layLine,
			LayCol:        cand.layCol,
			LayDecl:       bc.declLabel,
			DeclKey:       declKey,
			IsKernel:      bc.declIsKernel,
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
