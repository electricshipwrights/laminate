package lam

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// FaultMask encodes value-carried compile-time (Step 3) and runtime (Step 4) fault bits (§4.3, §6.1).
type FaultMask uint32

const (
	FaultNone       FaultMask = 0
	FaultDivZero    FaultMask = 1 << 0 // FAULT_DIV_ZERO: int `/` or `%` by 0, float `/` by 0.0
	FaultDomain     FaultMask = 1 << 1 // FAULT_DOMAIN: `sqrt` on x < -1e-6
	FaultNonFinite  FaultMask = 1 << 2 // FAULT_NONFINITE: NaN or Inf produced by float evaluation
	FaultOOB        FaultMask = 1 << 3 // FAULT_OOB: `at:` index outside [0, N)
	FaultNoConverge FaultMask = 1 << 4 // FAULT_NOCONVERGE: iterative/linear solver non-convergence (Phase 2)
)

func (m FaultMask) String() string {
	if m == FaultNone {
		return "FAULT_NONE"
	}
	var names []string
	if m&FaultDivZero != 0 {
		names = append(names, "FAULT_DIV_ZERO")
	}
	if m&FaultDomain != 0 {
		names = append(names, "FAULT_DOMAIN")
	}
	if m&FaultNonFinite != 0 {
		names = append(names, "FAULT_NONFINITE")
	}
	if m&FaultOOB != 0 {
		names = append(names, "FAULT_OOB")
	}
	if m&FaultNoConverge != 0 {
		names = append(names, "FAULT_NOCONVERGE")
	}
	return strings.Join(names, "|")
}

// CompileTimeFaultError is returned when a poisoned `KnownFault` reaches an output or remains live
// behind a dynamic `select:else:` condition (§4.3 item 1).
type CompileTimeFaultError struct {
	Fault FaultMask
	Msg   string
}

func (e *CompileTimeFaultError) Error() string {
	return fmt.Sprintf("compile-time fault (%s): %s", e.Fault.String(), e.Msg)
}

const (
	// MaxUnrollTripProduct is the maximum cumulative nested trip product for `.lam` literal-fold unrolling (§4.3 item 4).
	MaxUnrollTripProduct = 32
	// MaxUnrollExpandedOps is the maximum expanded AST compute-op budget for `.lam` literal-fold unrolling (§4.3 item 4).
	MaxUnrollExpandedOps = 512
	// maxKnownArrayMaterialize bounds compile-time constant table materialization so huge `N iota` checks step limits cleanly.
	maxKnownArrayMaterialize = 4096
	// maxPEKnownSOACFoldSteps bounds compile-time interpretation of a single all-Known SOAC/constant before falling back to a residual runtime loop.
	maxPEKnownSOACFoldSteps = 65536
	// maxPETotalFoldSteps bounds cumulative compile-time Known-fold steps across a whole PartialEvalBody pass.
	maxPETotalFoldSteps = 131072
)

var (
	errPEFoldBudgetExceeded = errors.New("pe compile-time fold budget exceeded")
	errPEFoldNotPure        = errors.New("pe compile-time fold produced residual runtime ops")
)

// PEOptions configures compile-time partial evaluation (`PartialEvalBody`).
type PEOptions struct {
	// HoistInlineConstArrays synthesizes top-level constant symbols (`PEConst_<id>`) for inline `Known` arrays
	// that survive partial evaluation (e.g. `((4 iota) collect: [ :i | 3 - i ]) at: q`), enabling file-scope
	// Metal `constant` / C99 `static const` hoisting and `0` `W_dyn` VM caching.
	// Left false during `lam grad` source synthesis so `lam grad -write` never emits synthetic global names.
	HoistInlineConstArrays bool
	// EnforceLazyIotaStepLimit declines compile-time `iota` folding when `n > MaxSteps` so the VM enforces
	// its runtime step budget on huge `N iota` expressions.
	EnforceLazyIotaStepLimit bool
	MaxSteps                 int
}

// PEResult holds the partially evaluated `ast.Body`, augmented `*ast.Corpus`, and pre-evaluated `Known` constant values.
type PEResult struct {
	Corpus      *ast.Corpus
	Body        ast.Body
	OutShape    Shape
	KnownConsts map[string]Value
}

type pePullKind int

const (
	pePullMap pePullKind = iota + 1
	pePullZip
)

type pePullView struct {
	kind   pePullKind
	src    *peVal
	srcB   *peVal
	elems  []peVal
	elemsB []peVal
	q      peVal
}

type peVal struct {
	shape Shape

	// Compile-time lexical block closure (`KindQuot`):
	isQuot      bool
	quotParams  []string
	quotBody    ast.Body
	quotCapt    map[string]peVal
	quotHasSelf bool
	quotSelf    *peVal

	// Value-carried fault taint (`KnownFault`):
	fault         FaultMask
	faultMsg      string
	faultLazyExpr func(b *peBuilder) (ast.Expr, error)

	// Known scalar value (`KindInt`, `KindBool`, `KindFloat`, `KindFloat64`, `KindFloatLit`, `KindZeroCot`):
	isKnown bool
	i32     int32
	f64     float64
	b       bool

	// Structural composite trees (`KindPair`, `KindShape`):
	left   *peVal
	right  *peVal
	fields []peVal

	// Compile-time element vector for `KindArray` (`n iota`, `Known` tables, or small slice/rotate views):
	knownElems     []peVal
	iotaLen        int // > 0 for huge `n iota` (`n > maxKnownArrayMaterialize`) where `at: Known(k)` still folds in O(1)
	constSym       string
	sharedConstSym *string
	pull           *pePullView

	// Runtime AST expression for dynamic scalars, dynamic arrays, or whole unmodified composite parameters:
	hasExpr  bool
	expr     ast.Expr
	lazyExpr func(b *peBuilder) (ast.Expr, error)
}

type peEnv struct {
	vars    map[string]peVal
	hasSelf bool
	self    peVal
}

type peBuilder struct {
	nextID    *int
	usedIDs   map[string]bool
	temps     []string
	assigns   []ast.AssignStmt
	finished  bool
	discarded bool
}

func newPEBuilder(nextID *int, used map[string]bool) *peBuilder {
	return &peBuilder{
		nextID:  nextID,
		usedIDs: used,
	}
}

func (b *peBuilder) freshName(prefix string) string {
	for {
		*b.nextID++
		cand := fmt.Sprintf("pe_%s_%d", prefix, *b.nextID)
		if !b.usedIDs[cand] {
			b.usedIDs[cand] = true
			return cand
		}
	}
}

func (b *peBuilder) bind(prefix string, e ast.Expr) ast.Expr {
	if e.Kind == ast.ExprIdent || e.Kind == ast.ExprSelf || e.Kind == ast.ExprInt ||
		e.Kind == ast.ExprBool || e.Kind == ast.ExprZeroCot {
		return e
	}
	if e.Kind == ast.ExprFloat && (e.FloatVal == 0 || (math.Abs(e.FloatVal) >= 1e-28 && math.Abs(e.FloatVal) <= 1e35)) {
		return e
	}
	nm := b.freshName(prefix)
	b.temps = append(b.temps, nm)
	b.assigns = append(b.assigns, ast.AssignStmt{Var: nm, Value: e})
	return ast.Expr{Kind: ast.ExprIdent, Sym: nm}
}

func (b *peBuilder) finish(res ast.Expr) ast.Body {
	b.finished = true
	return ast.Body{
		Temps:   b.temps,
		Assigns: b.assigns,
		Result:  res,
	}
}

type partialEvaluator struct {
	corpus           *ast.Corpus
	outCorpus        *ast.Corpus
	opts             PEOptions
	shapes           map[string]ast.ShapeDecl
	consts           map[string]ast.ConstDecl
	modMethods       map[string]ast.MethodDecl
	constCache         map[string]peVal
	knownConsts        map[string]Value
	hoistedTableByKey  map[string]string
	methodOpCache      map[string][2]int
	methodOpVisiting map[string]bool
	usedNames        map[string]bool
	nextVarID        int
	nextConstID      int
	steps            int
	maxSteps         int
	foldStepLimit    int
	foldStepsUsed    int
	disableKnownFold bool
	depth            int
	tripProduct      int
}

// PartialEvalBody runs 64-bit compile-time partial evaluation, value-carried `KnownFault` propagation,
// `Known(bool)` `select:else:` / `ifTrue:ifFalse:` specialization, `Known` constant-table extraction,
// and op-budgeted (`<= 32` cumulative trip product, `<= 512` ops) literal-fold unrolling ahead of
// `W_dyn` (`VM`), `lam grad`, and C99/`c-emu`/Metal codegen (§4.3).
func PartialEvalBody(
	corpus *ast.Corpus,
	body ast.Body,
	hasSelf bool,
	selfShape Shape,
	paramNames []string,
	paramShapes []Shape,
	opts PEOptions,
) (*PEResult, error) {
	if corpus == nil {
		corpus = &ast.Corpus{Module: "Main"}
	}
	if len(paramNames) != len(paramShapes) {
		return nil, fmt.Errorf("partial eval: %d param names vs %d param shapes", len(paramNames), len(paramShapes))
	}
	used := map[string]bool{}
	for _, s := range corpus.Shapes {
		used[s.Name] = true
	}
	for _, c := range corpus.Consts {
		used[c.Name] = true
	}
	for _, p := range paramNames {
		used[p] = true
	}
	outC := corpus.Clone()
	maxSteps := DefaultMaxSteps
	if opts.MaxSteps > 0 {
		maxSteps = opts.MaxSteps
	}
	pe := &partialEvaluator{
		corpus:            corpus,
		outCorpus:         outC,
		opts:              opts,
		shapes:            outC.ShapeMap(),
		consts:            outC.ConstMap(),
		modMethods:        outC.ModuleMethodMap(),
		constCache:        map[string]peVal{},
		knownConsts:       map[string]Value{},
		hoistedTableByKey: map[string]string{},
		methodOpCache:     map[string][2]int{},
		methodOpVisiting:  map[string]bool{},
		usedNames:         used,
		maxSteps:          maxSteps,
		tripProduct:       1,
	}

	rootB := newPEBuilder(&pe.nextVarID, pe.usedNames)
	env := &peEnv{vars: make(map[string]peVal, len(paramNames))}
	if hasSelf {
		env.hasSelf = true
		env.self = peMakeDynamicParam(ast.Expr{Kind: ast.ExprSelf}, selfShape)
	}
	for i, p := range paramNames {
		env.vars[p] = peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: p}, paramShapes[i])
	}

	resVal, err := pe.evalBody(rootB, body, env)
	if err != nil {
		return nil, err
	}
	if resVal.isQuot {
		return nil, fmt.Errorf("entrypoint cannot return a block closure")
	}
	if err := checkNoLiveFault(resVal); err != nil {
		return nil, err
	}
	resExpr, err := pe.valToExpr(rootB, resVal, false)
	if err != nil {
		return nil, err
	}
	return &PEResult{
		Corpus:      pe.outCorpus,
		Body:        rootB.finish(resExpr),
		OutShape:    resVal.shape,
		KnownConsts: pe.knownConsts,
	}, nil
}

func peKnownInt(v int32) peVal {
	return peVal{shape: ScalarShape(KindInt), isKnown: true, i32: v}
}

func peKnownBool(v bool) peVal {
	return peVal{shape: ScalarShape(KindBool), isKnown: true, b: v}
}

func peKnownZeroCot() peVal {
	return peVal{shape: ScalarShape(KindZeroCot), isKnown: true}
}

func peKnownFloat(fk Kind, v float64) peVal {
	if fk == KindFloat {
		// Preserve 64-bit IEEE value in `f64` so 64-bit C99 oracle & VM match `x f32` precision tag semantics,
		// while `TargetMetal` / `TargetCEmu` round `f32` constants to `float32`.
		return peVal{shape: ScalarShape(KindFloat), isKnown: true, f64: v}
	}
	if fk == KindFloat64 {
		return peVal{shape: ScalarShape(KindFloat64), isKnown: true, f64: v}
	}
	return peVal{shape: ScalarShape(KindFloatLit), isKnown: true, f64: v}
}

func (v peVal) isNumeric() bool {
	return v.shape.Kind == KindInt || IsFloatKind(v.shape.Kind)
}

func (v peVal) asF64() float64 {
	if v.shape.Kind == KindInt {
		return float64(v.i32)
	}
	return v.f64
}

func peFaultWithShape(sh Shape, mask FaultMask, msg string) peVal {
	switch sh.Kind {
	case KindPair:
		l := peFaultWithShape(*sh.Left, mask, msg)
		r := peFaultWithShape(*sh.Right, mask, msg)
		return peVal{shape: sh, left: &l, right: &r}
	case KindShape:
		fields := make([]peVal, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			fields[i] = peFaultWithShape(sl, mask, msg)
		}
		return peVal{shape: sh, fields: fields}
	default:
		return peVal{shape: sh, fault: mask, faultMsg: msg}
	}
}

func firstFaultInVal(v peVal) (FaultMask, string) {
	if v.fault != FaultNone {
		return v.fault, v.faultMsg
	}
	switch v.shape.Kind {
	case KindPair:
		if v.left != nil {
			if m, s := firstFaultInVal(*v.left); m != FaultNone {
				return m, s
			}
		}
		if v.right != nil {
			if m, s := firstFaultInVal(*v.right); m != FaultNone {
				return m, s
			}
		}
	case KindShape:
		for _, fv := range v.fields {
			if m, s := firstFaultInVal(fv); m != FaultNone {
				return m, s
			}
		}
	case KindArray:
		for _, el := range v.knownElems {
			if m, s := firstFaultInVal(el); m != FaultNone {
				return m, s
			}
		}
	}
	return FaultNone, ""
}

func checkNoLiveFault(v peVal) error {
	if m, msg := firstFaultInVal(v); m != FaultNone {
		return &CompileTimeFaultError{Fault: m, Msg: msg}
	}
	return nil
}

func isDeeplyKnown(v peVal) bool {
	if v.isQuot || v.fault != FaultNone || v.pull != nil {
		return false
	}
	switch v.shape.Kind {
	case KindInt, KindBool, KindFloat, KindFloat64, KindFloatLit, KindZeroCot:
		return v.isKnown
	case KindPair:
		return v.left != nil && v.right != nil && isDeeplyKnown(*v.left) && isDeeplyKnown(*v.right)
	case KindShape:
		if len(v.fields) != len(v.shape.SlotShapes) {
			return false
		}
		for _, fv := range v.fields {
			if !isDeeplyKnown(fv) {
				return false
			}
		}
		return true
	case KindArray:
		if len(v.knownElems) == 0 {
			return false
		}
		for _, el := range v.knownElems {
			if !isDeeplyKnown(el) {
				return false
			}
		}
		return true
	}
	return false
}

func isDeeplyKnownOrFault(v peVal) bool {
	if v.isQuot || v.pull != nil {
		return false
	}
	if v.fault != FaultNone {
		return true
	}
	switch v.shape.Kind {
	case KindInt, KindBool, KindFloat, KindFloat64, KindFloatLit, KindZeroCot:
		return v.isKnown
	case KindPair:
		return v.left != nil && v.right != nil && isDeeplyKnownOrFault(*v.left) && isDeeplyKnownOrFault(*v.right)
	case KindShape:
		if len(v.fields) != len(v.shape.SlotShapes) {
			return false
		}
		for _, fv := range v.fields {
			if !isDeeplyKnownOrFault(fv) {
				return false
			}
		}
		return true
	case KindArray:
		if len(v.knownElems) == 0 {
			return false
		}
		for _, el := range v.knownElems {
			if !isDeeplyKnownOrFault(el) {
				return false
			}
		}
		return true
	}
	return false
}

func (pe *partialEvaluator) runPureKnownAttempt(fn func(foldB *peBuilder) (peVal, error)) (peVal, bool, error) {
	if pe.disableKnownFold || pe.foldStepsUsed >= maxPETotalFoldSteps {
		return peVal{}, false, nil
	}
	remTotal := maxPETotalFoldSteps - pe.foldStepsUsed
	budget := maxPEKnownSOACFoldSteps
	if remTotal < budget {
		budget = remTotal
	}
	savedSteps := pe.steps
	savedNextVarID := pe.nextVarID
	savedFoldLimit := pe.foldStepLimit
	newLimit := savedSteps + budget
	if savedFoldLimit > 0 && savedFoldLimit < newLimit {
		newLimit = savedFoldLimit
	}
	pe.foldStepLimit = newLimit
	foldB := newPEBuilder(&pe.nextVarID, pe.usedNames)
	val, err := fn(foldB)
	foldB.discarded = true
	pe.foldStepLimit = savedFoldLimit
	used := pe.steps - savedSteps
	if used > 0 && savedFoldLimit == 0 {
		pe.foldStepsUsed += used
	}
	if err != nil {
		if errors.Is(err, errPEFoldBudgetExceeded) || errors.Is(err, errPEFoldNotPure) {
			pe.steps = savedSteps + 1
			pe.nextVarID = savedNextVarID
			return peVal{}, false, nil
		}
		return peVal{}, false, err
	}
	if len(foldB.assigns) > 0 || !isDeeplyKnownOrFault(val) {
		pe.steps = savedSteps + 1
		pe.nextVarID = savedNextVarID
		return peVal{}, false, nil
	}
	if savedFoldLimit == 0 {
		pe.steps = savedSteps + 1
	}
	return val, true, nil
}

func makeLazyArrayExpr(defB *peBuilder, buildFn func(targetB *peBuilder) (ast.Expr, error)) func(*peBuilder) (ast.Expr, error) {
	var shared *ast.Expr
	var perBuilder map[*peBuilder]ast.Expr
	return func(callB *peBuilder) (ast.Expr, error) {
		if shared != nil {
			return *shared, nil
		}
		if perBuilder != nil {
			if e, ok := perBuilder[callB]; ok {
				return e, nil
			}
		}
		targetB := callB
		useShared := false
		if defB != nil && !defB.finished && !defB.discarded {
			targetB = defB
			useShared = true
		}
		raw, err := buildFn(targetB)
		if err != nil {
			return ast.Expr{}, err
		}
		bound := targetB.bind("arr", raw)
		if useShared {
			shared = &bound
		} else {
			if perBuilder == nil {
				perBuilder = map[*peBuilder]ast.Expr{}
			}
			perBuilder[callB] = bound
		}
		return bound, nil
	}
}

func peValToRuntimeValue(v peVal) (Value, error) {
	sh := DefaultConcreteShape(v.shape)
	switch v.shape.Kind {
	case KindZeroCot:
		return ZeroCotVal(), nil
	case KindInt:
		return IntVal(v.i32), nil
	case KindBool:
		return BoolVal(v.b), nil
	case KindFloat, KindFloatLit:
		return FloatVal64(v.f64), nil
	case KindFloat64:
		return Float64Val(v.f64), nil
	case KindPair:
		l, err := peValToRuntimeValue(*v.left)
		if err != nil {
			return Value{}, err
		}
		r, err := peValToRuntimeValue(*v.right)
		if err != nil {
			return Value{}, err
		}
		return PairVal(l, r)
	case KindShape:
		fields := make([]Value, len(v.fields))
		for i, fv := range v.fields {
			rv, err := peValToRuntimeValue(fv)
			if err != nil {
				return Value{}, err
			}
			fields[i] = rv
		}
		return ShapeVal(sh, fields)
	case KindArray:
		elems := make([]Value, len(v.knownElems))
		for i, el := range v.knownElems {
			ev, err := peValToRuntimeValue(el)
			if err != nil {
				return Value{}, err
			}
			elems[i] = ev
		}
		return ArrayVal(elems)
	}
	return Value{}, fmt.Errorf("cannot convert %s to Known Value", v.shape.String())
}

func peMakeDynamicParam(atomExpr ast.Expr, sh Shape) peVal {
	switch sh.Kind {
	case KindZeroCot:
		return peKnownZeroCot()
	case KindShape:
		fields := make([]peVal, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			sn := sh.SlotNames[i]
			fields[i] = peMakeDynamicParam(astUnary(atomExpr, sn), sl)
		}
		return peVal{shape: sh, fields: fields, hasExpr: true, expr: atomExpr}
	default:
		return peVal{shape: sh, hasExpr: true, expr: atomExpr}
	}
}

func peDynamicFromExpr(b *peBuilder, e ast.Expr, sh Shape) peVal {
	switch sh.Kind {
	case KindZeroCot:
		return peKnownZeroCot()
	case KindPair:
		bound := b.bind("tup", e)
		ln := b.freshName("tl")
		rn := b.freshName("tr")
		b.temps = append(b.temps, ln, rn)
		b.assigns = append(b.assigns, ast.AssignStmt{
			TuplePat: []string{ln, rn},
			Value:    bound,
		})
		l := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: ln}, *sh.Left)
		r := peDynamicPairTail(b, ast.Expr{Kind: ast.ExprIdent, Sym: rn}, *sh.Right)
		return peVal{shape: sh, left: &l, right: &r, hasExpr: true, expr: bound}
	case KindShape:
		bound := b.bind("sh", e)
		return peMakeDynamicParam(bound, sh)
	default:
		return peVal{shape: sh, hasExpr: true, expr: e}
	}
}

func peDynamicPairTail(b *peBuilder, atom ast.Expr, sh Shape) peVal {
	if sh.Kind == KindPair {
		return peDynamicFromExpr(b, atom, sh)
	}
	return peMakeDynamicParam(atom, sh)
}

func ensurePairChildren(b *peBuilder, v peVal) peVal {
	if v.shape.Kind == KindPair && (v.left == nil || v.right == nil) && v.hasExpr {
		return peDynamicFromExpr(b, v.expr, v.shape)
	}
	return v
}

func peBindDynamicLeaves(b *peBuilder, v peVal) peVal {
	if v.isQuot || v.fault != FaultNone || v.isKnown {
		return v
	}
	switch v.shape.Kind {
	case KindPair:
		if v.left != nil && v.right != nil {
			l := peBindDynamicLeaves(b, *v.left)
			r := peBindDynamicLeaves(b, *v.right)
			return peVal{shape: v.shape, left: &l, right: &r}
		}
	case KindShape:
		if len(v.fields) == len(v.shape.SlotShapes) {
			fields := make([]peVal, len(v.fields))
			allSameWhole := v.hasExpr
			for i, fv := range v.fields {
				fields[i] = peBindDynamicLeaves(b, fv)
				if !fv.hasExpr {
					allSameWhole = false
				}
			}
			out := peVal{shape: v.shape, fields: fields}
			if allSameWhole && (v.expr.Kind == ast.ExprIdent || v.expr.Kind == ast.ExprSelf) {
				out.hasExpr = true
				out.expr = v.expr
			}
			return out
		}
	}
	if v.hasExpr {
		bound := b.bind("v", v.expr)
		cp := v
		cp.expr = bound
		return cp
	}
	return v
}

func (pe *partialEvaluator) materializePullIfNeeded(b *peBuilder, v peVal) (peVal, error) {
	if v.pull == nil {
		return v, nil
	}
	pv := v.pull
	switch pv.kind {
	case pePullMap:
		srcVal := peVal{shape: ArrayShape(len(pv.elems), pv.elems[0].shape), knownElems: pv.elems}
		if pv.src != nil {
			srcVal = *pv.src
		}
		srcExpr, err := pe.valToExpr(b, srcVal, false)
		if err != nil {
			return peVal{}, err
		}
		pName := b.freshName("el")
		subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
		pVal := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pName}, pv.elems[0].shape)
		savedTrip := pe.tripProduct
		pe.tripProduct = 1
		bodyOut, err := pe.execQuot(subB, pv.q, []peVal{pVal}, "collect:")
		pe.tripProduct = savedTrip
		if err != nil {
			return peVal{}, err
		}
		outExpr, err := pe.valToExpr(subB, bodyOut, true)
		if err != nil {
			return peVal{}, err
		}
		arrExpr := b.bind("arr", astKw(srcExpr, []string{"collect:"}, []ast.Expr{
			astBlock([]string{pName}, subB.finish(outExpr)),
		}))
		return peVal{shape: ArrayShape(len(pv.elems), bodyOut.shape), hasExpr: true, expr: arrExpr}, nil

	case pePullZip:
		srcA := peVal{shape: ArrayShape(len(pv.elems), pv.elems[0].shape), knownElems: pv.elems}
		if pv.src != nil {
			srcA = *pv.src
		}
		srcB := peVal{shape: ArrayShape(len(pv.elemsB), pv.elemsB[0].shape), knownElems: pv.elemsB}
		if pv.srcB != nil {
			srcB = *pv.srcB
		}
		exprA, err := pe.valToExpr(b, srcA, false)
		if err != nil {
			return peVal{}, err
		}
		exprB, err := pe.valToExpr(b, srcB, false)
		if err != nil {
			return peVal{}, err
		}
		pa, pb := b.freshName("za"), b.freshName("zb")
		subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
		va := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pa}, pv.elems[0].shape)
		vb := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pb}, pv.elemsB[0].shape)
		savedTrip := pe.tripProduct
		pe.tripProduct = 1
		bodyOut, err := pe.execQuot(subB, pv.q, []peVal{va, vb}, "with:collect:")
		pe.tripProduct = savedTrip
		if err != nil {
			return peVal{}, err
		}
		outExpr, err := pe.valToExpr(subB, bodyOut, true)
		if err != nil {
			return peVal{}, err
		}
		arrExpr := b.bind("arr", astKw(exprA, []string{"with:", "collect:"}, []ast.Expr{
			exprB,
			astBlock([]string{pa, pb}, subB.finish(outExpr)),
		}))
		return peVal{shape: ArrayShape(len(pv.elems), bodyOut.shape), hasExpr: true, expr: arrExpr}, nil
	}
	return v, nil
}

func buildInRangeFloatExpr(fk Kind, val float64, explicitF32Cast bool) ast.Expr {
	wrap := func(f float64) ast.Expr {
		lit := ast.Expr{Kind: ast.ExprFloat, FloatVal: f}
		if fk == KindFloat64 {
			return astUnary(lit, "f64")
		}
		if fk == KindFloat && explicitF32Cast {
			return astUnary(lit, "f32")
		}
		return lit
	}
	if val == 0 || math.IsNaN(val) || math.IsInf(val, 0) {
		return wrap(0.0)
	}
	absV := math.Abs(val)
	if absV >= 1e-28 && absV <= 1e35 {
		return wrap(val)
	}
	rem := val
	var factors []float64
	if absV > 1e35 {
		stepUp := math.Ldexp(1.0, 100) // ~1.2676506002282294e+30 in [1e-28, 1e35]
		for math.Abs(rem) > 1e35 {
			rem = math.Ldexp(rem, -100)
			factors = append(factors, stepUp)
		}
	} else {
		stepDown := math.Ldexp(1.0, -90) // ~8.077935669463161e-28 in [1e-28, 1e35]
		for rem != 0 && math.Abs(rem) < 1e-28 {
			rem = math.Ldexp(rem, 90)
			factors = append(factors, stepDown)
		}
	}
	cur := wrap(rem)
	for _, fac := range factors {
		cur = astBin(cur, "*", wrap(fac))
	}
	return cur
}

func peFloatExpr(fk Kind, val float64) ast.Expr {
	lit := ast.Expr{Kind: ast.ExprFloat, FloatVal: val}
	switch fk {
	case KindFloat64:
		return astUnary(lit, "f64")
	case KindFloat:
		return astUnary(lit, "f32")
	default:
		return lit
	}
}

func peLazyFaultTrapExpr(sh Shape, fault FaultMask) ast.Expr {
	switch sh.Kind {
	case KindInt:
		if fault&FaultOOB != 0 {
			return astKw(astUnary(astInt(1), "iota"), []string{"at:"}, []ast.Expr{astInt(1)})
		}
		return astBin(astInt(1), "/", astInt(0))
	case KindBool:
		if fault&FaultOOB != 0 {
			return astBin(astKw(astUnary(astInt(1), "iota"), []string{"at:"}, []ast.Expr{astInt(1)}), "=", astInt(0))
		}
		return astBin(astBin(astInt(1), "/", astInt(0)), "=", astInt(0))
	case KindFloat64:
		if fault&FaultOOB != 0 {
			return astUnary(astKw(astUnary(astInt(1), "iota"), []string{"at:"}, []ast.Expr{astInt(1)}), "f64")
		}
		if fault&FaultDomain != 0 {
			return astUnary(astUnary(astFloat(-4.0), "f64"), "sqrt")
		}
		return astBin(astUnary(astFloat(1.0), "f64"), "/", astUnary(astFloat(0.0), "f64"))
	case KindFloat, KindFloatLit:
		if fault&FaultOOB != 0 {
			return astUnary(astKw(astUnary(astInt(1), "iota"), []string{"at:"}, []ast.Expr{astInt(1)}), "f32")
		}
		if fault&FaultDomain != 0 {
			return astUnary(astFloat(-4.0), "sqrt")
		}
		return astBin(astFloat(1.0), "/", astFloat(0.0))
	case KindPair:
		return astTuple2(peLazyFaultTrapExpr(*sh.Left, fault), peLazyFaultTrapExpr(*sh.Right, fault))
	case KindShape:
		fields := make([]ast.Expr, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			fields[i] = peLazyFaultTrapExpr(sl, fault)
		}
		return astShapeCtor(sh, fields)
	case KindArray:
		el := peLazyFaultTrapExpr(*sh.Elem, fault)
		n := sh.ArrayLen
		if n <= 0 {
			n = 1
		}
		return astKw(astUnary(astInt(n), "iota"), []string{"collect:"}, []ast.Expr{
			astBlock([]string{"pe_fi"}, ast.Body{Result: el}),
		})
	}
	return astZeroCot()
}

func canonicalTableDedupKey(v Value) string {
	var sb strings.Builder
	sb.WriteString(v.Shape.String())
	sb.WriteByte(':')
	var walk func(cur Value)
	walk = func(cur Value) {
		switch cur.Kind {
		case KindZeroCot:
			sb.WriteString("z;")
		case KindInt:
			sb.WriteString(strconv.FormatInt(int64(cur.I32), 16))
			sb.WriteByte(';')
		case KindBool:
			if cur.Bool {
				sb.WriteString("1;")
			} else {
				sb.WriteString("0;")
			}
		case KindFloat, KindFloatLit:
			sb.WriteString(strconv.FormatUint(uint64(math.Float32bits(cur.AsF32())), 16))
			sb.WriteByte(';')
		case KindFloat64:
			sb.WriteString(strconv.FormatUint(math.Float64bits(cur.AsF64()), 16))
			sb.WriteByte(';')
		case KindPair:
			walk(*cur.Left)
			walk(*cur.Right)
		case KindShape:
			for _, f := range cur.Fields {
				walk(f)
			}
		case KindArray:
			for _, e := range cur.Elems {
				walk(e)
			}
		}
	}
	walk(v)
	return sb.String()
}

func (pe *partialEvaluator) valToExpr(b *peBuilder, v peVal, allowLazyFault bool) (ast.Expr, error) {
	if v.fault != FaultNone {
		if allowLazyFault {
			if v.faultLazyExpr != nil {
				if fe, err := v.faultLazyExpr(b); err == nil {
					return fe, nil
				}
			}
			return peLazyFaultTrapExpr(DefaultConcreteShape(v.shape), v.fault), nil
		}
		return ast.Expr{}, &CompileTimeFaultError{Fault: v.fault, Msg: v.faultMsg}
	}
	if v.pull != nil {
		mv, err := pe.materializePullIfNeeded(b, v)
		if err != nil {
			return ast.Expr{}, err
		}
		return pe.valToExpr(b, mv, allowLazyFault)
	}
	switch v.shape.Kind {
	case KindZeroCot:
		return astZeroCot(), nil
	case KindInt:
		if v.isKnown {
			return astInt(int(v.i32)), nil
		}
		return v.expr, nil
	case KindBool:
		if v.isKnown {
			return astBool(v.b), nil
		}
		return v.expr, nil
	case KindFloat, KindFloat64, KindFloatLit:
		if v.isKnown {
			if !pe.opts.HoistInlineConstArrays {
				return buildInRangeFloatExpr(v.shape.Kind, v.f64, true), nil
			}
			return peFloatExpr(v.shape.Kind, v.f64), nil
		}
		return v.expr, nil
	case KindPair:
		if v.left == nil || v.right == nil {
			if v.hasExpr {
				return v.expr, nil
			}
			return ast.Expr{}, fmt.Errorf("missing pair children in partial evaluator")
		}
		le, err := pe.valToExpr(b, *v.left, allowLazyFault)
		if err != nil {
			return ast.Expr{}, err
		}
		re, err := pe.valToExpr(b, *v.right, allowLazyFault)
		if err != nil {
			return ast.Expr{}, err
		}
		return astTuple2(le, re), nil
	case KindShape:
		if fm, _ := firstFaultInVal(v); fm == FaultNone && v.hasExpr && (v.expr.Kind == ast.ExprIdent || v.expr.Kind == ast.ExprSelf) {
			return v.expr, nil
		}
		fields := make([]ast.Expr, len(v.fields))
		for i, fv := range v.fields {
			fe, err := pe.valToExpr(b, fv, allowLazyFault)
			if err != nil {
				return ast.Expr{}, err
			}
			fields[i] = fe
		}
		return astShapeCtor(v.shape, fields), nil
	case KindArray:
		if v.iotaLen > 0 {
			return astUnary(astInt(v.iotaLen), "iota"), nil
		}
		if len(v.knownElems) > 0 {
			// Check if this is an exact `0 .. N-1` `i32` iota sequence:
			isIota := v.shape.Elem != nil && v.shape.Elem.Kind == KindInt
			if isIota {
				for idx, el := range v.knownElems {
					if !el.isKnown || el.fault != FaultNone || el.i32 != int32(idx) {
						isIota = false
						break
					}
				}
			}
			if isIota {
				return astUnary(astInt(len(v.knownElems)), "iota"), nil
			}
			if !allowLazyFault {
				if err := checkNoLiveFault(v); err != nil {
					return ast.Expr{}, err
				}
			}
			if isDeeplyKnown(v) {
				if v.sharedConstSym != nil && *v.sharedConstSym != "" {
					return ast.Expr{Kind: ast.ExprIdent, Sym: *v.sharedConstSym, IsConst: true}, nil
				}
				rv, err := peValToRuntimeValue(v)
				if err != nil {
					return ast.Expr{}, err
				}
				if v.constSym != "" {
					pe.knownConsts[v.constSym] = rv
					return ast.Expr{Kind: ast.ExprIdent, Sym: v.constSym, IsConst: true}, nil
				}
				if pe.opts.HoistInlineConstArrays {
					dedupKey := canonicalTableDedupKey(rv)
					if existingSym, ok := pe.hoistedTableByKey[dedupKey]; ok {
						if v.sharedConstSym != nil {
							*v.sharedConstSym = existingSym
						}
						return ast.Expr{Kind: ast.ExprIdent, Sym: existingSym, IsConst: true}, nil
					}
					sym := pe.freshConstSym()
					pe.hoistedTableByKey[dedupKey] = sym
					if v.sharedConstSym != nil {
						*v.sharedConstSym = sym
					}
					pe.knownConsts[sym] = rv
					var dummyExpr ast.Expr
					if v.hasExpr {
						dummyExpr = v.expr
					} else {
						el0Expr, err := pe.valToExpr(b, v.knownElems[0], false)
						if err != nil {
							return ast.Expr{}, err
						}
						dummyExpr = astKw(astUnary(astInt(len(v.knownElems)), "iota"), []string{"collect:"}, []ast.Expr{
							astBlock([]string{"pe_ci"}, ast.Body{Result: el0Expr}),
						})
					}
					pe.outCorpus.Consts = append(pe.outCorpus.Consts, ast.ConstDecl{
						Name:   sym,
						Module: pe.outCorpus.Module,
						Value:  dummyExpr,
					})
					return ast.Expr{Kind: ast.ExprIdent, Sym: sym, IsConst: true}, nil
				}
			}
			if v.hasExpr {
				return v.expr, nil
			}
			if v.lazyExpr != nil {
				if le, err := v.lazyExpr(b); err == nil {
					return le, nil
				}
			}
			// Reconstruct small constant/mixed register array via `(N iota) collect:` if needed in grad source mode:
			return pe.buildSelectChainArrayExpr(b, v, allowLazyFault)
		}
		if v.hasExpr {
			return v.expr, nil
		}
	}
	return ast.Expr{}, fmt.Errorf("cannot lower partial-eval value of shape %s", v.shape.String())
}

func (pe *partialEvaluator) buildSelectChainArrayExpr(b *peBuilder, v peVal, allowLazyFault bool) (ast.Expr, error) {
	n := len(v.knownElems)
	elSh := DefaultConcreteShape(*v.shape.Elem)
	elemExprs := make([]ast.Expr, n)
	for i := 0; i < n; i++ {
		cv, err := pe.coerceValToShape(b, v.knownElems[i], elSh)
		if err != nil {
			return ast.Expr{}, err
		}
		ee, err := pe.valToExpr(b, cv, allowLazyFault)
		if err != nil {
			return ast.Expr{}, err
		}
		elemExprs[i] = b.bind("ae", ee)
	}
	idxParam := b.freshName("ci")
	idxIdent := ast.Expr{Kind: ast.ExprIdent, Sym: idxParam}
	cur := elemExprs[n-1]
	for i := n - 2; i >= 0; i-- {
		cond := astBin(idxIdent, "=", astInt(i))
		if shapeHasArray(elSh) {
			cur = astKw(cond, []string{"ifTrue:", "ifFalse:"}, []ast.Expr{
				astBlock(nil, ast.Body{Result: elemExprs[i]}),
				astBlock(nil, ast.Body{Result: cur}),
			})
		} else {
			cur = astKw(cond, []string{"select:", "else:"}, []ast.Expr{elemExprs[i], cur})
		}
	}
	return astKw(astUnary(astInt(n), "iota"), []string{"collect:"}, []ast.Expr{
		astBlock([]string{idxParam}, ast.Body{Result: cur}),
	}), nil
}

func (pe *partialEvaluator) freshConstSym() string {
	for {
		pe.nextConstID++
		cand := fmt.Sprintf("PEConst_%d", pe.nextConstID)
		if !pe.usedNames[cand] {
			pe.usedNames[cand] = true
			return cand
		}
	}
}

func (pe *partialEvaluator) evalConst(name string) (peVal, error) {
	if v, ok := pe.constCache[name]; ok {
		return v, nil
	}
	cd, ok := pe.consts[name]
	if !ok {
		return peVal{}, fmt.Errorf("unknown constant %q", name)
	}
	if cd.Value.Kind == ast.ExprBlock {
		constB := newPEBuilder(&pe.nextVarID, pe.usedNames)
		v, err := pe.evalExpr(constB, cd.Value, &peEnv{vars: map[string]peVal{}})
		if err != nil {
			return peVal{}, err
		}
		pe.constCache[name] = v
		return v, nil
	}
	v, okFold, err := pe.runPureKnownAttempt(func(foldB *peBuilder) (peVal, error) {
		return pe.evalExpr(foldB, cd.Value, &peEnv{vars: map[string]peVal{}})
	})
	if err != nil {
		return peVal{}, err
	}
	if okFold {
		if v.shape.Kind == KindArray {
			v.constSym = name
			v.hasExpr = true
			v.expr = ast.Expr{Kind: ast.ExprIdent, Sym: name, IsConst: true}
			if isDeeplyKnown(v) {
				if rv, rErr := peValToRuntimeValue(v); rErr == nil {
					pe.knownConsts[name] = rv
				}
			}
		}
		pe.constCache[name] = v
		return v, nil
	}
	// Constant exceeds compile-time fold budget or leaves residual runtime ops (e.g. `(5000 iota) inject: ...`):
	// infer its concrete shape in one symbolic pass (`disableKnownFold = true`) and preserve `ExprIdent{IsConst: true}`.
	savedDis := pe.disableKnownFold
	savedSteps := pe.steps
	pe.disableKnownFold = true
	probeB := newPEBuilder(&pe.nextVarID, pe.usedNames)
	pv, err := pe.evalExpr(probeB, cd.Value, &peEnv{vars: map[string]peVal{}})
	probeB.discarded = true
	pe.disableKnownFold = savedDis
	pe.steps = savedSteps + 1
	if err != nil {
		return peVal{}, err
	}
	if err := checkNoLiveFault(pv); err != nil {
		return peVal{}, err
	}
	dynConst := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: name, IsConst: true}, DefaultConcreteShape(pv.shape))
	if dynConst.shape.Kind == KindArray {
		dynConst.constSym = name
	}
	if !pe.disableKnownFold && pe.foldStepLimit == 0 {
		pe.constCache[name] = dynConst
	}
	return dynConst, nil
}

func (pe *partialEvaluator) evalBody(b *peBuilder, body ast.Body, env *peEnv) (peVal, error) {
	if pe.depth >= 512 {
		return peVal{}, fmt.Errorf("call depth exceeded")
	}
	pe.depth++
	defer func() { pe.depth-- }()

	localVars := make(map[string]peVal, len(env.vars)+len(body.Temps))
	for k, v := range env.vars {
		localVars[k] = v
	}
	localEnv := &peEnv{
		vars:    localVars,
		hasSelf: env.hasSelf,
		self:    env.self,
	}

	for idx, asgn := range body.Assigns {
		val, err := pe.evalExpr(b, asgn.Value, localEnv)
		if err != nil {
			return peVal{}, err
		}
		if len(asgn.TuplePat) > 0 {
			if val.shape.Kind == KindShape {
				return peVal{}, fmt.Errorf("cannot destructure nominal shape %s with '{ ... } :='; use named slot readers or 'asTuple'",
					val.shape.ShapeName)
			}
			if val.isQuot {
				return peVal{}, fmt.Errorf("cannot destructure %s with '{ ... } :='", val.shape.String())
			}
			cur := val
			for i := 0; i < len(asgn.TuplePat)-1; i++ {
				cur = ensurePairChildren(b, cur)
				if cur.shape.Kind != KindPair || cur.left == nil || cur.right == nil {
					return peVal{}, fmt.Errorf("tuple destructuring '{ %s } :=' expected Tuple, got %s",
						strings.Join(asgn.TuplePat, ". "), cur.shape.String())
				}
				localEnv.vars[asgn.TuplePat[i]] = peBindIfMultiRead(b, *cur.left, asgn.TuplePat[i], body.Assigns[idx+1:], body.Result)
				cur = *cur.right
			}
			lastPat := asgn.TuplePat[len(asgn.TuplePat)-1]
			localEnv.vars[lastPat] = peBindIfMultiRead(b, cur, lastPat, body.Assigns[idx+1:], body.Result)
		} else {
			reads := countVarReadsInRemaining(asgn.Var, body.Assigns[idx+1:], body.Result)
			if val.pull != nil && reads > 1 {
				val, err = pe.materializePullIfNeeded(b, val)
				if err != nil {
					return peVal{}, err
				}
			}
			if reads > 1 {
				val = peBindDynamicLeaves(b, val)
			}
			localEnv.vars[asgn.Var] = val
		}
	}
	return pe.evalExpr(b, body.Result, localEnv)
}

func peBindIfMultiRead(b *peBuilder, v peVal, name string, rem []ast.AssignStmt, res ast.Expr) peVal {
	if countVarReadsInRemaining(name, rem, res) > 1 {
		return peBindDynamicLeaves(b, v)
	}
	return v
}

func (pe *partialEvaluator) evalExpr(b *peBuilder, e ast.Expr, env *peEnv) (peVal, error) {
	pe.steps++
	if pe.foldStepLimit > 0 && pe.steps > pe.foldStepLimit {
		return peVal{}, errPEFoldBudgetExceeded
	}
	if pe.steps > pe.maxSteps {
		return peVal{}, fmt.Errorf("step limit (%d) exceeded", pe.maxSteps)
	}

	switch e.Kind {
	case ast.ExprInt:
		return peKnownInt(int32(e.IntVal)), nil
	case ast.ExprFloat:
		return peKnownFloat(KindFloatLit, e.FloatVal), nil
	case ast.ExprBool:
		return peKnownBool(e.BoolVal), nil
	case ast.ExprZeroCot:
		return peKnownZeroCot(), nil
	case ast.ExprSelf:
		if !env.hasSelf {
			return peVal{}, fmt.Errorf("'self' used outside instance method")
		}
		return env.self, nil
	case ast.ExprIdent:
		if e.IsConst {
			return pe.evalConst(e.Sym)
		}
		v, ok := env.vars[e.Sym]
		if !ok {
			return peVal{}, fmt.Errorf("unbound variable %q", e.Sym)
		}
		return v, nil
	case ast.ExprTuple:
		if len(e.Tuple) < 2 {
			return peVal{}, fmt.Errorf("tuple requires at least 2 elements")
		}
		elems := make([]peVal, len(e.Tuple))
		for i, el := range e.Tuple {
			ev, err := pe.evalExpr(b, el, env)
			if err != nil {
				return peVal{}, err
			}
			if ev.isQuot {
				return peVal{}, fmt.Errorf("cannot pack a block closure into a tuple")
			}
			elems[i] = ev
		}
		return peMakeTuple(elems), nil
	case ast.ExprBlock:
		free := map[string]bool{}
		collectFreeVarsInBody(*e.BlockBody, e.BlockPars, free)
		capt := make(map[string]peVal, len(free))
		for k := range free {
			if cv, ok := env.vars[k]; ok {
				if cv.pull != nil {
					mv, err := pe.materializePullIfNeeded(b, cv)
					if err != nil {
						return peVal{}, err
					}
					cv = mv
				}
				capt[k] = peBindDynamicLeaves(b, cv)
			}
		}
		q := peVal{
			isQuot:      true,
			shape:       Shape{Kind: KindQuot},
			quotParams:  append([]string(nil), e.BlockPars...),
			quotBody:    *e.BlockBody,
			quotCapt:    capt,
			quotHasSelf: env.hasSelf,
		}
		if env.hasSelf {
			sv := peBindDynamicLeaves(b, env.self)
			q.quotSelf = &sv
		}
		return q, nil
	case ast.ExprSend:
		return pe.evalSend(b, e, env)
	}
	return peVal{}, fmt.Errorf("unsupported expression kind %v in partial evaluator", e.Kind)
}

func peMakeTuple(elems []peVal) peVal {
	cur := elems[len(elems)-1]
	for i := len(elems) - 2; i >= 0; i-- {
		l, r := elems[i], cur
		cur = peVal{
			shape: PairShape(l.shape, r.shape),
			left:  &l,
			right: &r,
		}
	}
	return cur
}

func (pe *partialEvaluator) execQuot(b *peBuilder, q peVal, args []peVal, caller string) (peVal, error) {
	if !q.isQuot {
		return peVal{}, fmt.Errorf("%s: expected block `[ ... ]`, got %s", caller, q.shape.String())
	}
	if len(args) != len(q.quotParams) {
		return peVal{}, fmt.Errorf("%s: block expects %d parameters (%v), got %d",
			caller, len(q.quotParams), q.quotParams, len(args))
	}
	bVars := make(map[string]peVal, len(q.quotCapt)+len(args))
	for k, v := range q.quotCapt {
		bVars[k] = v
	}
	for i, p := range q.quotParams {
		bVars[p] = peBindIfMultiRead(b, args[i], p, q.quotBody.Assigns, q.quotBody.Result)
	}
	bEnv := &peEnv{
		vars:    bVars,
		hasSelf: q.quotHasSelf,
	}
	if q.quotHasSelf && q.quotSelf != nil {
		bEnv.self = *q.quotSelf
	}
	return pe.evalBody(b, q.quotBody, bEnv)
}

func (pe *partialEvaluator) constructShape(b *peBuilder, shapeName string, args []peVal) (peVal, error) {
	sd, ok := pe.shapes[shapeName]
	if !ok {
		return peVal{}, fmt.Errorf("unknown shape %q", shapeName)
	}
	if len(args) != len(sd.Slots) {
		return peVal{}, fmt.Errorf("shape %s expects %d slots, got %d", shapeName, len(sd.Slots), len(args))
	}
	argShapes := make([]Shape, len(args))
	for i, av := range args {
		if av.isQuot {
			return peVal{}, fmt.Errorf("shape %s slot %q cannot hold a block closure", shapeName, sd.Slots[i].Name)
		}
		argShapes[i] = av.shape
	}
	sh, err := ConstructNominalShape(pe.shapes, sd, argShapes)
	if err != nil {
		return peVal{}, err
	}
	fields := make([]peVal, len(args))
	for i, av := range args {
		cv, err := pe.coerceValToShape(b, av, sh.SlotShapes[i])
		if err != nil {
			return peVal{}, err
		}
		fields[i] = cv
	}
	return peVal{shape: sh, fields: fields}, nil
}

func (pe *partialEvaluator) coerceValToShape(b *peBuilder, v peVal, target Shape) (peVal, error) {
	if v.fault != FaultNone {
		out := peFaultWithShape(target, v.fault, v.faultMsg)
		out.faultLazyExpr = v.faultLazyExpr
		return out, nil
	}
	if v.shape.Kind == KindFloatLit && IsFloatKind(target.Kind) {
		if target.Kind == KindFloatLit {
			return v, nil
		}
		if v.isKnown {
			return peKnownFloat(target.Kind, v.f64), nil
		}
		e, err := pe.valToExpr(b, v, false)
		if err != nil {
			return peVal{}, err
		}
		op := "f32"
		if target.Kind == KindFloat64 {
			op = "f64"
		}
		return peVal{shape: ScalarShape(target.Kind), hasExpr: true, expr: astUnary(e, op)}, nil
	}
	if v.shape.Kind != target.Kind {
		return peVal{}, fmt.Errorf("cannot coerce %s to %s", v.shape.String(), target.String())
	}
	switch v.shape.Kind {
	case KindFloat, KindFloat64, KindFloatLit, KindInt, KindBool, KindZeroCot:
		return v, nil
	case KindPair:
		v = ensurePairChildren(b, v)
		l, err := pe.coerceValToShape(b, *v.left, *target.Left)
		if err != nil {
			return peVal{}, err
		}
		r, err := pe.coerceValToShape(b, *v.right, *target.Right)
		if err != nil {
			return peVal{}, err
		}
		return peVal{shape: PairShape(l.shape, r.shape), left: &l, right: &r}, nil
	case KindShape:
		fields := make([]peVal, len(v.fields))
		for i := range v.fields {
			fv, err := pe.coerceValToShape(b, v.fields[i], target.SlotShapes[i])
			if err != nil {
				return peVal{}, err
			}
			fields[i] = fv
		}
		out := peVal{shape: target, fields: fields}
		if v.hasExpr && v.shape.Equal(target) {
			out.hasExpr = true
			out.expr = v.expr
		}
		return out, nil
	case KindArray:
		if v.shape.Equal(target) {
			return v, nil
		}
		if len(v.knownElems) > 0 {
			elems := make([]peVal, len(v.knownElems))
			for i, el := range v.knownElems {
				ce, err := pe.coerceValToShape(b, el, *target.Elem)
				if err != nil {
					return peVal{}, err
				}
				elems[i] = ce
			}
			return peVal{
				shape:          target,
				knownElems:     elems,
				constSym:       v.constSym,
				sharedConstSym: v.sharedConstSym,
				hasExpr:        v.hasExpr,
				expr:           v.expr,
				lazyExpr:       v.lazyExpr,
			}, nil
		}
		e, err := pe.valToExpr(b, v, false)
		if err != nil {
			return peVal{}, err
		}
		return peVal{shape: target, hasExpr: true, expr: e}, nil
	}
	return v, nil
}

func (pe *partialEvaluator) coerceForSelect(b *peBuilder, v peVal, target Shape) (peVal, error) {
	if v.shape.Kind == KindInt && IsFloatKind(target.Kind) {
		fk := DefaultConcreteShape(target).Kind
		if v.fault != FaultNone {
			out := peFaultWithShape(ScalarShape(fk), v.fault, v.faultMsg)
			if v.faultLazyExpr != nil {
				op := "f32"
				if fk == KindFloat64 {
					op = "f64"
				}
				prevFn := v.faultLazyExpr
				out.faultLazyExpr = func(fb *peBuilder) (ast.Expr, error) {
					inner, err := prevFn(fb)
					if err != nil {
						return ast.Expr{}, err
					}
					return astUnary(inner, op), nil
				}
			}
			return out, nil
		}
		if v.isKnown {
			return peKnownFloat(fk, float64(v.i32)), nil
		}
		op := "f32"
		if fk == KindFloat64 {
			op = "f64"
		}
		return peVal{shape: ScalarShape(fk), hasExpr: true, expr: astUnary(v.expr, op)}, nil
	}
	if v.shape.Kind == KindPair && target.Kind == KindPair {
		v = ensurePairChildren(b, v)
		l, err := pe.coerceForSelect(b, *v.left, *target.Left)
		if err != nil {
			return peVal{}, err
		}
		r, err := pe.coerceForSelect(b, *v.right, *target.Right)
		if err != nil {
			return peVal{}, err
		}
		return peVal{shape: PairShape(l.shape, r.shape), left: &l, right: &r}, nil
	}
	return pe.coerceValToShape(b, v, target)
}

func (pe *partialEvaluator) castFloatPrec(b *peBuilder, v peVal, toF64 bool, topLevel bool) (peVal, error) {
	if v.isQuot {
		prec := "f32"
		if toF64 {
			prec = "f64"
		}
		return peVal{}, fmt.Errorf("cannot apply precision cast %q to a block closure", prec)
	}
	newShape, err := CastShapeFloatPrec(pe.shapes, v.shape, toF64, topLevel)
	if err != nil {
		return peVal{}, err
	}
	targetKind := KindFloat
	opName := "f32"
	if toF64 {
		targetKind = KindFloat64
		opName = "f64"
	}
	if v.fault != FaultNone {
		return peFaultWithShape(newShape, v.fault, v.faultMsg), nil
	}
	switch v.shape.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		if v.isKnown {
			return peKnownFloat(targetKind, v.f64), nil
		}
		if v.shape.Kind == targetKind {
			return v, nil
		}
		return peVal{shape: ScalarShape(targetKind), hasExpr: true, expr: astUnary(v.expr, opName)}, nil
	case KindInt:
		if topLevel {
			if v.isKnown {
				return peKnownFloat(targetKind, float64(v.i32)), nil
			}
			return peVal{shape: ScalarShape(targetKind), hasExpr: true, expr: astUnary(v.expr, opName)}, nil
		}
		return v, nil
	case KindPair:
		v = ensurePairChildren(b, v)
		l, err := pe.castFloatPrec(b, *v.left, toF64, false)
		if err != nil {
			return peVal{}, err
		}
		r, err := pe.castFloatPrec(b, *v.right, toF64, false)
		if err != nil {
			return peVal{}, err
		}
		return peVal{shape: newShape, left: &l, right: &r}, nil
	case KindShape:
		fields := make([]peVal, len(v.fields))
		for i, fv := range v.fields {
			cf, err := pe.castFloatPrec(b, fv, toF64, false)
			if err != nil {
				return peVal{}, err
			}
			fields[i] = cf
		}
		return peVal{shape: newShape, fields: fields}, nil
	case KindArray:
		if v.pull != nil {
			mv, err := pe.materializePullIfNeeded(b, v)
			if err != nil {
				return peVal{}, err
			}
			v = mv
		}
		if len(v.knownElems) > 0 {
			elems := make([]peVal, len(v.knownElems))
			for i, el := range v.knownElems {
				ce, err := pe.castFloatPrec(b, el, toF64, false)
				if err != nil {
					return peVal{}, err
				}
				elems[i] = ce
			}
			return peVal{shape: newShape, knownElems: elems}, nil
		}
		e, err := pe.valToExpr(b, v, false)
		if err != nil {
			return peVal{}, err
		}
		if v.shape.Equal(newShape) {
			return v, nil
		}
		return peVal{shape: newShape, hasExpr: true, expr: astUnary(e, opName)}, nil
	}
	return v, nil
}

func (pe *partialEvaluator) evalSend(b *peBuilder, e ast.Expr, env *peEnv) (peVal, error) {
	args := make([]peVal, len(e.Args))
	for i, ae := range e.Args {
		av, err := pe.evalExpr(b, ae, env)
		if err != nil {
			return peVal{}, err
		}
		args[i] = av
	}

	switch e.SendKind {
	case ast.SendShapeCtor:
		return pe.constructShape(b, e.TargetShape, args)

	case ast.SendShapeFromTuple:
		sd, ok := pe.shapes[e.TargetShape]
		if !ok {
			return peVal{}, fmt.Errorf("unknown shape %q", e.TargetShape)
		}
		k := len(sd.Slots)
		fields := make([]peVal, k)
		cur := args[0]
		for i := 0; i < k-1; i++ {
			cur = ensurePairChildren(b, cur)
			if cur.shape.Kind != KindPair || cur.left == nil || cur.right == nil {
				return peVal{}, fmt.Errorf("%s fromTuple: expected %d-element Tuple, got %s",
					sd.Name, k, args[0].shape.String())
			}
			fields[i] = *cur.left
			cur = *cur.right
		}
		fields[k-1] = cur
		return pe.constructShape(b, e.TargetShape, fields)

	case ast.SendModuleMethod:
		mk := e.TargetModule + "." + e.Selector
		md, ok := pe.modMethods[mk]
		if !ok {
			return peVal{}, fmt.Errorf("unknown module method %q", mk)
		}
		mEnv := &peEnv{vars: make(map[string]peVal, len(md.Params))}
		for i, p := range md.Params {
			mEnv.vars[p] = peBindIfMultiRead(b, args[i], p, md.Body.Assigns, md.Body.Result)
		}
		return pe.evalBody(b, md.Body, mEnv)
	}

	recv, err := pe.evalExpr(b, *e.Receiver, env)
	if err != nil {
		return peVal{}, err
	}

	// 1. Synthesized shape slot readers & `asTuple`
	if recv.shape.Kind == KindShape {
		if idx := recv.shape.SlotIndex(e.Selector); idx >= 0 && len(args) == 0 {
			return recv.fields[idx], nil
		}
		if e.Selector == "asTuple" && len(args) == 0 && len(recv.fields) >= 2 {
			return peMakeTuple(recv.fields), nil
		}
	}

	// 2. Built-in `.lam` primitives
	if handled, res, primErr := pe.tryEvalPrimitive(b, recv, e.Selector, args); handled {
		return res, primErr
	}

	// 3. User `Type >> selector` instance methods
	recvType := recv.shape.ReceiverTypeName()
	if md, ok := pe.corpus.LookupInstanceMethod(recvType, e.Selector); ok {
		selfBound := recv
		if countSelfReadsInBody(md.Body) > 1 {
			selfBound = peBindDynamicLeaves(b, recv)
		}
		mEnv := &peEnv{
			vars:    make(map[string]peVal, len(md.Params)),
			hasSelf: true,
			self:    selfBound,
		}
		for i, p := range md.Params {
			mEnv.vars[p] = peBindIfMultiRead(b, args[i], p, md.Body.Assigns, md.Body.Result)
		}
		return pe.evalBody(b, md.Body, mEnv)
	}

	return peVal{}, fmt.Errorf("receiver %s (%s) does not understand %q", recvType, recv.shape.String(), e.Selector)
}

func countSelfReadsInExpr(e ast.Expr) int {
	switch e.Kind {
	case ast.ExprSelf:
		return 1
	case ast.ExprTuple:
		n := 0
		for _, el := range e.Tuple {
			n += countSelfReadsInExpr(el)
		}
		return n
	case ast.ExprBlock:
		if e.BlockBody != nil {
			n := 0
			for _, a := range e.BlockBody.Assigns {
				n += countSelfReadsInExpr(a.Value)
			}
			n += countSelfReadsInExpr(e.BlockBody.Result)
			if n > 0 {
				return 2
			}
		}
	case ast.ExprSend:
		n := 0
		if e.SendKind == ast.SendValue && e.Receiver != nil {
			n += countSelfReadsInExpr(*e.Receiver)
		}
		for _, arg := range e.Args {
			n += countSelfReadsInExpr(arg)
		}
		return n
	}
	return 0
}

func countSelfReadsInBody(body ast.Body) int {
	n := 0
	for _, a := range body.Assigns {
		n += countSelfReadsInExpr(a.Value)
	}
	return n + countSelfReadsInExpr(body.Result)
}

func (pe *partialEvaluator) tryEvalPrimitive(b *peBuilder, recv peVal, sel string, args []peVal) (bool, peVal, error) {
	if (sel == "f32" || sel == "f64") && len(args) == 0 {
		res, err := pe.castFloatPrec(b, recv, sel == "f64", true)
		return true, res, err
	}

	if recv.isQuot {
		switch sel {
		case "value", "value:", "value:value:":
			res, err := pe.execQuot(b, recv, args, sel)
			return true, res, err
		}
	}

	if recv.isNumeric() {
		switch sel {
		case "+", "-", "*":
			rhs := args[0]
			if !rhs.isNumeric() {
				return true, peVal{}, fmt.Errorf("%s >> %s expects Float or Int, got %s; write scalar-shape operations on the shape (e.g. 'v scale: s')",
					recv.shape.ReceiverTypeName(), sel, rhs.shape.String())
			}
			isInt, fk, _, _, err := resolveBinaryNumericKind(recv.shape.Kind, rhs.shape.Kind, sel)
			if err != nil {
				return true, peVal{}, err
			}
			outSh := ScalarShape(fk)
			if isInt {
				outSh = ScalarShape(KindInt)
			}
			if recv.fault != FaultNone || rhs.fault != FaultNone {
				msg := recv.faultMsg
				if msg == "" {
					msg = rhs.faultMsg
				}
				return true, peFaultWithShape(outSh, recv.fault|rhs.fault, msg), nil
			}
			if recv.isKnown && rhs.isKnown {
				if isInt {
					switch sel {
					case "+":
						return true, peKnownInt(recv.i32 + rhs.i32), nil
					case "-":
						return true, peKnownInt(recv.i32 - rhs.i32), nil
					case "*":
						return true, peKnownInt(recv.i32 * rhs.i32), nil
					}
				}
				af, bf := recv.asF64(), rhs.asF64()
				var rf float64
				switch sel {
				case "+":
					rf = af + bf
				case "-":
					rf = af - bf
				case "*":
					rf = af * bf
				}
				if math.IsNaN(rf) || math.IsInf(rf, 0) {
					return true, peFaultWithShape(outSh, FaultNonFinite, fmt.Sprintf("%s: non-finite float result", sel)), nil
				}
				return true, peKnownFloat(fk, rf), nil
			}
			le, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			re, err := pe.valToExpr(b, rhs, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: astBin(le, sel, re)}, nil

		case "/":
			rhs := args[0]
			if !rhs.isNumeric() {
				return true, peVal{}, fmt.Errorf("%s >> / expects Float or Int, got %s", recv.shape.ReceiverTypeName(), rhs.shape.String())
			}
			isInt, fk, _, _, err := resolveBinaryNumericKind(recv.shape.Kind, rhs.shape.Kind, sel)
			if err != nil {
				return true, peVal{}, err
			}
			outSh := ScalarShape(fk)
			if isInt {
				outSh = ScalarShape(KindInt)
			}
			if recv.fault != FaultNone || rhs.fault != FaultNone {
				msg := recv.faultMsg
				if msg == "" {
					msg = rhs.faultMsg
				}
				return true, peFaultWithShape(outSh, recv.fault|rhs.fault, msg), nil
			}
			if recv.isKnown && rhs.isKnown {
				if isInt {
					if rhs.i32 == 0 {
						return true, peFaultWithShape(outSh, FaultDivZero, "/: integer division by zero"), nil
					}
					q, _ := euclidDivMod32(recv.i32, rhs.i32)
					return true, peKnownInt(q), nil
				}
				bf := rhs.asF64()
				if bf == 0.0 {
					return true, peFaultWithShape(outSh, FaultDivZero, "/: float division by zero"), nil
				}
				rf := recv.asF64() / bf
				if math.IsNaN(rf) || math.IsInf(rf, 0) {
					return true, peFaultWithShape(outSh, FaultNonFinite, "/: non-finite float result"), nil
				}
				return true, peKnownFloat(fk, rf), nil
			}
			le, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			re, err := pe.valToExpr(b, rhs, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: astBin(le, "/", re)}, nil

		case "%":
			rhs := args[0]
			if recv.shape.Kind != KindInt || rhs.shape.Kind != KindInt {
				return true, peVal{}, fmt.Errorf("%%: expected i32 operands, got %s and %s", recv.shape.String(), rhs.shape.String())
			}
			outSh := ScalarShape(KindInt)
			if recv.fault != FaultNone || rhs.fault != FaultNone {
				msg := recv.faultMsg
				if msg == "" {
					msg = rhs.faultMsg
				}
				return true, peFaultWithShape(outSh, recv.fault|rhs.fault, msg), nil
			}
			if recv.isKnown && rhs.isKnown {
				if rhs.i32 == 0 {
					return true, peFaultWithShape(outSh, FaultDivZero, "%: modulo by zero"), nil
				}
				_, r := euclidDivMod32(recv.i32, rhs.i32)
				return true, peKnownInt(r), nil
			}
			le, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			re, err := pe.valToExpr(b, rhs, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: astBin(le, "%", re)}, nil

		case "negated":
			if recv.fault != FaultNone {
				return true, recv, nil
			}
			if recv.isKnown {
				if recv.shape.Kind == KindInt {
					return true, peKnownInt(-recv.i32), nil
				}
				return true, peKnownFloat(recv.shape.Kind, -recv.f64), nil
			}
			re, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: recv.shape, hasExpr: true, expr: astUnary(re, "negated")}, nil

		case "sin", "cos", "exp":
			fk, _, _ := unaryFloatKindAndCost(recv.shape.Kind)
			outSh := ScalarShape(fk)
			if recv.fault != FaultNone {
				return true, peFaultWithShape(outSh, recv.fault, recv.faultMsg), nil
			}
			if recv.isKnown {
				xf := recv.asF64()
				var rf float64
				switch sel {
				case "sin":
					rf = math.Sin(xf)
				case "cos":
					rf = math.Cos(xf)
				case "exp":
					rf = math.Exp(xf)
				}
				if math.IsNaN(rf) || math.IsInf(rf, 0) {
					return true, peFaultWithShape(outSh, FaultNonFinite, fmt.Sprintf("%s: non-finite float result", sel)), nil
				}
				return true, peKnownFloat(fk, rf), nil
			}
			re, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: astUnary(re, sel)}, nil

		case "sqrt":
			fk, _, _ := unaryFloatKindAndCost(recv.shape.Kind)
			outSh := ScalarShape(fk)
			if recv.fault != FaultNone {
				return true, peFaultWithShape(outSh, recv.fault, recv.faultMsg), nil
			}
			if recv.isKnown {
				xf := recv.asF64()
				if xf < -1e-6 {
					return true, peFaultWithShape(outSh, FaultDomain, fmt.Sprintf("sqrt: negative argument %v", xf)), nil
				}
				if xf < 0 {
					xf = 0
				}
				return true, peKnownFloat(fk, math.Sqrt(xf)), nil
			}
			re, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: astUnary(re, "sqrt")}, nil

		case "=", "~=", "<", ">", "<=", ">=":
			rhs := args[0]
			if !rhs.isNumeric() {
				return true, peVal{}, fmt.Errorf("%s: expected numeric right-hand operand, got %s", sel, rhs.shape.String())
			}
			isInt, _, _, _, err := resolveBinaryNumericKind(recv.shape.Kind, rhs.shape.Kind, sel)
			if err != nil {
				return true, peVal{}, err
			}
			outSh := ScalarShape(KindBool)
			if recv.fault != FaultNone || rhs.fault != FaultNone {
				msg := recv.faultMsg
				if msg == "" {
					msg = rhs.faultMsg
				}
				return true, peFaultWithShape(outSh, recv.fault|rhs.fault, msg), nil
			}
			if recv.isKnown && rhs.isKnown {
				var ans bool
				if isInt {
					switch sel {
					case "=":
						ans = recv.i32 == rhs.i32
					case "~=":
						ans = recv.i32 != rhs.i32
					case "<":
						ans = recv.i32 < rhs.i32
					case ">":
						ans = recv.i32 > rhs.i32
					case "<=":
						ans = recv.i32 <= rhs.i32
					case ">=":
						ans = recv.i32 >= rhs.i32
					}
				} else {
					af, bf := recv.asF64(), rhs.asF64()
					switch sel {
					case "=":
						ans = af == bf
					case "~=":
						ans = af != bf
					case "<":
						ans = af < bf
					case ">":
						ans = af > bf
					case "<=":
						ans = af <= bf
					case ">=":
						ans = af >= bf
					}
				}
				return true, peKnownBool(ans), nil
			}
			le, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			re, err := pe.valToExpr(b, rhs, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: astBin(le, sel, re)}, nil

		case "iota":
			if recv.shape.Kind != KindInt || !recv.isKnown || recv.fault != FaultNone {
				if recv.shape.Kind != KindInt {
					return true, peVal{}, fmt.Errorf("iota: receiver must be i32, got %s", recv.shape.String())
				}
				if recv.fault != FaultNone {
					return true, peVal{}, &CompileTimeFaultError{Fault: recv.fault, Msg: recv.faultMsg}
				}
				return true, peVal{}, fmt.Errorf("iota: length must be a positive compile-time integer constant")
			}
			n := int(recv.i32)
			if n < 1 {
				return true, peVal{}, fmt.Errorf("iota: length must be a positive integer, got %d", n)
			}
			if pe.opts.EnforceLazyIotaStepLimit && int64(pe.steps)+int64(n) > int64(pe.maxSteps) {
				return true, peVal{}, fmt.Errorf("step limit (%d) exceeded", pe.maxSteps)
			}
			sh := ArrayShape(n, ScalarShape(KindInt))
			if n <= maxKnownArrayMaterialize {
				if int64(pe.steps)+int64(n) > int64(pe.maxSteps) {
					return true, peVal{}, fmt.Errorf("step limit (%d) exceeded", pe.maxSteps)
				}
				pe.steps += n
				elems := make([]peVal, n)
				for i := 0; i < n; i++ {
					elems[i] = peKnownInt(int32(i))
				}
				return true, peVal{shape: sh, knownElems: elems, sharedConstSym: new(string)}, nil
			}
			return true, peVal{shape: sh, iotaLen: n, hasExpr: true, expr: astUnary(astInt(n), "iota")}, nil
		}
	}

	if recv.shape.Kind == KindBool {
		switch sel {
		case "=", "~=":
			rhs := args[0]
			if rhs.shape.Kind != KindBool {
				return true, peVal{}, fmt.Errorf("%s on Bool expects Bool, got %s", sel, rhs.shape.String())
			}
			if recv.fault != FaultNone || rhs.fault != FaultNone {
				msg := recv.faultMsg
				if msg == "" {
					msg = rhs.faultMsg
				}
				return true, peFaultWithShape(ScalarShape(KindBool), recv.fault|rhs.fault, msg), nil
			}
			if recv.isKnown && rhs.isKnown {
				eq := recv.b == rhs.b
				if sel == "~=" {
					eq = !eq
				}
				return true, peKnownBool(eq), nil
			}
			le, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			re, err := pe.valToExpr(b, rhs, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: ScalarShape(KindBool), hasExpr: true, expr: astBin(le, sel, re)}, nil

		case "not":
			if recv.fault != FaultNone {
				return true, recv, nil
			}
			if recv.isKnown {
				return true, peKnownBool(!recv.b), nil
			}
			re, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: ScalarShape(KindBool), hasExpr: true, expr: astUnary(re, "not")}, nil

		case "&", "|":
			rhs := args[0]
			if rhs.shape.Kind != KindBool {
				return true, peVal{}, fmt.Errorf("%s expects Bool, got %s", sel, rhs.shape.String())
			}
			if recv.fault != FaultNone || rhs.fault != FaultNone {
				msg := recv.faultMsg
				if msg == "" {
					msg = rhs.faultMsg
				}
				return true, peFaultWithShape(ScalarShape(KindBool), recv.fault|rhs.fault, msg), nil
			}
			if recv.isKnown && rhs.isKnown {
				if sel == "&" {
					return true, peKnownBool(recv.b && rhs.b), nil
				}
				return true, peKnownBool(recv.b || rhs.b), nil
			}
			if sel == "&" {
				if recv.isKnown {
					if !recv.b {
						return true, peKnownBool(false), nil
					}
					return true, rhs, nil
				}
				if rhs.isKnown {
					if !rhs.b {
						return true, peKnownBool(false), nil
					}
					return true, recv, nil
				}
			} else {
				if recv.isKnown {
					if recv.b {
						return true, peKnownBool(true), nil
					}
					return true, rhs, nil
				}
				if rhs.isKnown {
					if rhs.b {
						return true, peKnownBool(true), nil
					}
					return true, recv, nil
				}
			}
			le, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			re, err := pe.valToExpr(b, rhs, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: ScalarShape(KindBool), hasExpr: true, expr: astBin(le, sel, re)}, nil

		case "select:else:":
			res, err := pe.evalSelect(b, recv, args[0], args[1])
			return true, res, err

		case "ifTrue:ifFalse:":
			res, err := pe.evalBranch(b, recv, args[0], args[1])
			return true, res, err
		}
	}

	if recv.shape.Kind == KindArray {
		res, handled, err := pe.tryEvalArrayPrimitive(b, recv, sel, args)
		if handled {
			return true, res, err
		}
	}

	return false, peVal{}, nil
}

func (pe *partialEvaluator) evalSelect(b *peBuilder, cond, tVal, fVal peVal) (peVal, error) {
	if tVal.isQuot || fVal.isQuot {
		return peVal{}, fmt.Errorf("select:else: cannot select over block closures (use ifTrue:ifFalse:)")
	}
	if tVal.shape.Kind == KindArray || fVal.shape.Kind == KindArray || shapeHasArray(tVal.shape) || shapeHasArray(fVal.shape) {
		return peVal{}, fmt.Errorf("select:else: non-register array types %s vs %s", tVal.shape.String(), fVal.shape.String())
	}
	uShape, ok := unifySelectShapes(tVal.shape, fVal.shape)
	if !ok {
		return peVal{}, fmt.Errorf("select:else: mismatched types %s vs %s", tVal.shape.String(), fVal.shape.String())
	}
	tv, err := pe.coerceForSelect(b, tVal, uShape)
	if err != nil {
		return peVal{}, err
	}
	fv, err := pe.coerceForSelect(b, fVal, uShape)
	if err != nil {
		return peVal{}, err
	}
	// If `cond` itself is tainted by `KnownFault`, taint propagates unconditionally (`cond.fault | ...`, §4.3 item 1 & §6.1).
	if cond.fault != FaultNone {
		return peFaultWithShape(uShape, cond.fault, cond.faultMsg), nil
	}
	// `Known(bool)` specialization: discard the unselected arm and any `KnownFault` inside it!
	if cond.isKnown {
		if cond.b {
			return tv, nil
		}
		return fv, nil
	}
	// Dynamic condition: if any leaf of either arm carries a compile-time `KnownFault`, that `KnownFault` remains live
	// behind a dynamic `select:else:` condition (§4.3 item 1).
	var mergeLeaves func(a, bLeaf peVal, sh Shape, condAtom ast.Expr) (peVal, error)
	condExpr, err := pe.valToExpr(b, cond, false)
	if err != nil {
		return peVal{}, err
	}
	condAtom := b.bind("sc", condExpr)
	mergeLeaves = func(a, bLeaf peVal, sh Shape, cAtom ast.Expr) (peVal, error) {
		if a.fault != FaultNone || bLeaf.fault != FaultNone {
			msg := a.faultMsg
			if msg == "" {
				msg = bLeaf.faultMsg
			}
			return peFaultWithShape(sh, a.fault|bLeaf.fault, msg), nil
		}
		switch sh.Kind {
		case KindZeroCot:
			return peKnownZeroCot(), nil
		case KindPair:
			l, err := mergeLeaves(*a.left, *bLeaf.left, *sh.Left, cAtom)
			if err != nil {
				return peVal{}, err
			}
			r, err := mergeLeaves(*a.right, *bLeaf.right, *sh.Right, cAtom)
			if err != nil {
				return peVal{}, err
			}
			return peVal{shape: sh, left: &l, right: &r}, nil
		case KindShape:
			fields := make([]peVal, len(sh.SlotShapes))
			for i, sl := range sh.SlotShapes {
				mf, err := mergeLeaves(a.fields[i], bLeaf.fields[i], sl, cAtom)
				if err != nil {
					return peVal{}, err
				}
				fields[i] = mf
			}
			return peVal{shape: sh, fields: fields}, nil
		default:
			ae, err := pe.valToExpr(b, a, false)
			if err != nil {
				return peVal{}, err
			}
			be, err := pe.valToExpr(b, bLeaf, false)
			if err != nil {
				return peVal{}, err
			}
			return peVal{
				shape:   sh,
				hasExpr: true,
				expr:    astKw(cAtom, []string{"select:", "else:"}, []ast.Expr{ae, be}),
			}, nil
		}
	}
	// When selecting over a scalar directly, emit 1 `select:else:`; when selecting over a composite with clean leaves,
	// emit 1 composite `select:else:` so `W_dyn` counts 1 `select:else:` op matching the source!
	if mf, fmsg := firstFaultInVal(tv); mf != FaultNone {
		mf2, _ := firstFaultInVal(fv)
		return peFaultWithShape(uShape, mf|mf2, fmsg), nil
	}
	if mf, fmsg := firstFaultInVal(fv); mf != FaultNone {
		return peFaultWithShape(uShape, mf, fmsg), nil
	}
	_ = mergeLeaves
	te, err := pe.valToExpr(b, tv, false)
	if err != nil {
		return peVal{}, err
	}
	fe, err := pe.valToExpr(b, fv, false)
	if err != nil {
		return peVal{}, err
	}
	return peDynamicFromExpr(b, astKw(condAtom, []string{"select:", "else:"}, []ast.Expr{te, fe}), uShape), nil
}

func unifyBranchShapes(a, b Shape) (Shape, bool) {
	if (IsFloatKind(a.Kind) && b.Kind == KindInt) || (a.Kind == KindInt && IsFloatKind(b.Kind)) {
		_, fk, _, _, err := resolveBinaryNumericKind(a.Kind, b.Kind, "ifTrue:ifFalse:")
		if err == nil {
			return DefaultConcreteShape(ScalarShape(fk)), true
		}
	}
	return UnifyShapes(a, b)
}

func (pe *partialEvaluator) evalBranch(b *peBuilder, cond, tQ, fQ peVal) (peVal, error) {
	if !tQ.isQuot || !fQ.isQuot || len(tQ.quotParams) != 0 || len(fQ.quotParams) != 0 {
		return peVal{}, fmt.Errorf("ifTrue:ifFalse: expects two 0-parameter blocks")
	}

	if cond.fault != FaultNone {
		tb := newPEBuilder(&pe.nextVarID, pe.usedNames)
		fb := newPEBuilder(&pe.nextVarID, pe.usedNames)
		tv, err := pe.execQuot(tb, tQ, nil, "ifTrue:ifFalse:")
		tb.discarded = true
		if err != nil {
			return peVal{}, err
		}
		fv, err := pe.execQuot(fb, fQ, nil, "ifTrue:ifFalse:")
		fb.discarded = true
		if err != nil {
			return peVal{}, err
		}
		if tv.isQuot || fv.isQuot {
			return peVal{}, fmt.Errorf("ifTrue:ifFalse: cannot return a block closure")
		}
		uShape, ok := unifyBranchShapes(tv.shape, fv.shape)
		if !ok {
			return peVal{}, fmt.Errorf("ifTrue:ifFalse: arm return type mismatch %s vs %s", tv.shape.String(), fv.shape.String())
		}
		return peFaultWithShape(DefaultConcreteShape(uShape), cond.fault, cond.faultMsg), nil
	}

	// `Known(bool)` specialization: evaluate only the chosen arm in `b` (type-checking the unchosen arm in a scratch builder)!
	if cond.isKnown {
		chosenQ, unchosenQ := fQ, tQ
		if cond.b {
			chosenQ, unchosenQ = tQ, fQ
		}
		savedSteps := pe.steps
		scratchB := newPEBuilder(&pe.nextVarID, pe.usedNames)
		unchosenVal, err := pe.execQuot(scratchB, unchosenQ, nil, "ifTrue:ifFalse:")
		scratchB.discarded = true
		pe.steps = savedSteps
		if err != nil {
			return peVal{}, err
		}
		if unchosenVal.isQuot {
			return peVal{}, fmt.Errorf("ifTrue:ifFalse: cannot return a block closure")
		}
		chosenVal, err := pe.execQuot(b, chosenQ, nil, "ifTrue:ifFalse:")
		if err != nil {
			return peVal{}, err
		}
		if chosenVal.isQuot {
			return peVal{}, fmt.Errorf("ifTrue:ifFalse: cannot return a block closure")
		}
		uShape, ok := unifyBranchShapes(chosenVal.shape, unchosenVal.shape)
		if !ok {
			return peVal{}, fmt.Errorf("ifTrue:ifFalse: arm return type mismatch %s vs %s",
				chosenVal.shape.String(), unchosenVal.shape.String())
		}
		return pe.coerceForSelect(b, chosenVal, DefaultConcreteShape(uShape))
	}

	// Dynamic `ifTrue:ifFalse:`: partially evaluate each arm inside its own lexical block builder.
	tb := newPEBuilder(&pe.nextVarID, pe.usedNames)
	tv, err := pe.execQuot(tb, tQ, nil, "ifTrue:ifFalse:")
	if err != nil {
		return peVal{}, err
	}
	fb := newPEBuilder(&pe.nextVarID, pe.usedNames)
	fv, err := pe.execQuot(fb, fQ, nil, "ifTrue:ifFalse:")
	if err != nil {
		return peVal{}, err
	}
	if tv.isQuot || fv.isQuot {
		return peVal{}, fmt.Errorf("ifTrue:ifFalse: cannot return a block closure")
	}
	uShape, ok := unifyBranchShapes(tv.shape, fv.shape)
	if !ok {
		return peVal{}, fmt.Errorf("ifTrue:ifFalse: arm return type mismatch %s vs %s", tv.shape.String(), fv.shape.String())
	}
	uShape = DefaultConcreteShape(uShape)
	tv, err = pe.coerceForSelect(tb, tv, uShape)
	if err != nil {
		return peVal{}, err
	}
	fv, err = pe.coerceForSelect(fb, fv, uShape)
	if err != nil {
		return peVal{}, err
	}
	condExpr, err := pe.valToExpr(b, cond, false)
	if err != nil {
		return peVal{}, err
	}
	te, err := pe.valToExpr(tb, tv, true)
	if err != nil {
		return peVal{}, err
	}
	fe, err := pe.valToExpr(fb, fv, true)
	if err != nil {
		return peVal{}, err
	}
	brExpr := astKw(condExpr, []string{"ifTrue:", "ifFalse:"}, []ast.Expr{
		astBlock(nil, tb.finish(te)),
		astBlock(nil, fb.finish(fe)),
	})
	return peDynamicFromExpr(b, brExpr, uShape), nil
}

func (pe *partialEvaluator) pullElemAt(b *peBuilder, arr peVal, idx int) (peVal, error) {
	if arr.iotaLen > 0 {
		return peKnownInt(int32(idx)), nil
	}
	if arr.pull != nil {
		pv := arr.pull
		switch pv.kind {
		case pePullMap:
			return pe.execQuot(b, pv.q, []peVal{pv.elems[idx]}, "collect:")
		case pePullZip:
			return pe.execQuot(b, pv.q, []peVal{pv.elems[idx], pv.elemsB[idx]}, "with:collect:")
		}
	}
	return arr.knownElems[idx], nil
}

func (arr peVal) compileTimeLen() (int, bool) {
	if arr.iotaLen > 0 {
		return arr.iotaLen, true
	}
	if len(arr.knownElems) > 0 {
		return len(arr.knownElems), true
	}
	if arr.pull != nil {
		return len(arr.pull.elems), true
	}
	return 0, false
}

func isQuotAllCapturesKnown(q peVal) bool {
	if q.quotHasSelf && q.quotSelf != nil && !isDeeplyKnown(*q.quotSelf) {
		return false
	}
	for _, cv := range q.quotCapt {
		if cv.isQuot {
			if !isQuotAllCapturesKnown(cv) {
				return false
			}
			continue
		}
		if !isDeeplyKnown(cv) {
			return false
		}
	}
	return true
}

func (pe *partialEvaluator) estimateMethodOpsAndTrip(md ast.MethodDecl, depth int) (int, int) {
	k := md.Key()
	if cached, ok := pe.methodOpCache[k]; ok {
		return cached[0], cached[1]
	}
	if pe.methodOpVisiting[k] {
		return 1, 1
	}
	pe.methodOpVisiting[k] = true
	ops, trip := pe.estimateBodyOpsAndInnerTrip(md.Body, depth+1)
	pe.methodOpVisiting[k] = false
	pe.methodOpCache[k] = [2]int{ops, trip}
	return ops, trip
}

func (pe *partialEvaluator) estimateBodyOpsAndInnerTrip(body ast.Body, depth int) (ops int, innerTrip int) {
	if depth > 16 {
		return MaxUnrollExpandedOps + 1, MaxUnrollTripProduct + 1
	}
	maxInnerTrip := 1
	var walkExpr func(e ast.Expr) int
	var walkBody func(bb ast.Body) int
	walkBody = func(bb ast.Body) int {
		sum := 0
		for _, a := range bb.Assigns {
			sum += walkExpr(a.Value)
		}
		sum += walkExpr(bb.Result)
		return sum
	}
	walkExpr = func(e ast.Expr) int {
		switch e.Kind {
		case ast.ExprTuple:
			s := 0
			for _, el := range e.Tuple {
				s += walkExpr(el)
			}
			return s
		case ast.ExprBlock:
			if e.BlockBody != nil {
				return walkBody(*e.BlockBody)
			}
			return 0
		case ast.ExprSend:
			s := 1
			if e.SendKind == ast.SendModuleMethod {
				mk := e.TargetModule + "." + e.Selector
				if md, ok := pe.modMethods[mk]; ok {
					mOps, mTrip := pe.estimateMethodOpsAndTrip(md, depth)
					s += mOps
					if mTrip > maxInnerTrip {
						maxInnerTrip = mTrip
					}
				}
			} else if e.SendKind == ast.SendValue && e.Receiver != nil {
				s += walkExpr(*e.Receiver)
				if e.Selector == "inject:into:" && len(e.Args) == 2 && e.Args[1].Kind == ast.ExprBlock && e.Args[1].BlockBody != nil {
					subOps, subTrip := pe.estimateBodyOpsAndInnerTrip(*e.Args[1].BlockBody, depth+1)
					if litN, ok := pe.staticIotaOrConstLen(*e.Receiver); ok {
						candTrip := litN * subTrip
						if candTrip > maxInnerTrip {
							maxInnerTrip = candTrip
						}
						for _, arg := range e.Args[:1] {
							s += walkExpr(arg)
						}
						return s + litN*subOps
					}
					_ = subOps
				}
				if !ast.IsPrimitive(e.Selector) {
					for _, md := range pe.corpus.Methods {
						if md.IsInstance && md.Selector == e.Selector {
							mOps, mTrip := pe.estimateMethodOpsAndTrip(md, depth)
							s += mOps
							if mTrip > maxInnerTrip {
								maxInnerTrip = mTrip
							}
							break
						}
					}
				}
			}
			for _, arg := range e.Args {
				s += walkExpr(arg)
			}
			return s
		}
		return 0
	}
	totalOps := walkBody(body)
	return totalOps, maxInnerTrip
}

func (pe *partialEvaluator) staticIotaOrConstLen(e ast.Expr) (int, bool) {
	if e.Kind == ast.ExprSend && e.Selector == "iota" && len(e.Args) == 0 && e.Receiver != nil && e.Receiver.Kind == ast.ExprInt {
		if e.Receiver.IntVal > 0 && e.Receiver.IntVal <= maxKnownArrayMaterialize {
			return int(e.Receiver.IntVal), true
		}
	}
	if e.Kind == ast.ExprIdent && e.IsConst {
		if cv, err := pe.evalConst(e.Sym); err == nil && cv.shape.Kind == KindArray && cv.shape.ArrayLen > 0 {
			return cv.shape.ArrayLen, true
		}
	}
	return 0, false
}

func (pe *partialEvaluator) tryEvalArrayPrimitive(b *peBuilder, recv peVal, sel string, args []peVal) (peVal, bool, error) {
	switch sel {
	case "length":
		if recv.shape.ArrayLen > 0 {
			return peKnownInt(int32(recv.shape.ArrayLen)), true, nil
		}
		re, err := pe.valToExpr(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		return peVal{shape: ScalarShape(KindInt), hasExpr: true, expr: astUnary(re, "length")}, true, nil

	case "at:":
		idx := args[0]
		if idx.shape.Kind != KindInt {
			return peVal{}, true, fmt.Errorf("at: expected i32 index, got %s", idx.shape.String())
		}
		elSh := *recv.shape.Elem
		if idx.fault != FaultNone {
			return peFaultWithShape(elSh, idx.fault, idx.faultMsg), true, nil
		}
		if ctLen, hasCT := recv.compileTimeLen(); hasCT && idx.isKnown {
			k := int(idx.i32)
			if k < 0 || k >= ctLen {
				fv := peFaultWithShape(elSh, FaultOOB, fmt.Sprintf("at: index %d out of bounds [0, %d)", k, ctLen))
				origRecv := recv
				badIdx := k
				fv.faultLazyExpr = func(fb *peBuilder) (ast.Expr, error) {
					re, err := pe.valToExpr(fb, origRecv, true)
					if err != nil {
						return ast.Expr{}, err
					}
					return astKw(re, []string{"at:"}, []ast.Expr{astInt(badIdx)}), nil
				}
				return fv, true, nil
			}
			el, err := pe.pullElemAt(b, recv, k)
			return el, true, err
		}
		re, err := pe.valToExpr(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		ie, err := pe.valToExpr(b, idx, false)
		if err != nil {
			return peVal{}, true, err
		}
		return peDynamicFromExpr(b, astKw(re, []string{"at:"}, []ast.Expr{ie}), elSh), true, nil

	case "rotate:":
		k := args[0]
		if k.shape.Kind != KindInt {
			return peVal{}, true, fmt.Errorf("rotate: expected i32 offset, got %s", k.shape.String())
		}
		if k.fault != FaultNone {
			return peVal{}, true, &CompileTimeFaultError{Fault: k.fault, Msg: k.faultMsg}
		}
		if recv.pull != nil {
			mv, err := pe.materializePullIfNeeded(b, recv)
			if err != nil {
				return peVal{}, true, err
			}
			recv = mv
		}
		if len(recv.knownElems) > 0 && k.isKnown {
			n := len(recv.knownElems)
			out := make([]peVal, n)
			for i := 0; i < n; i++ {
				j := (i + int(k.i32)) % n
				if j < 0 {
					j += n
				}
				out[i] = recv.knownElems[j]
			}
			origRecv, origK := recv, k
			return peVal{
				shape:          recv.shape,
				knownElems:     out,
				sharedConstSym: new(string),
				lazyExpr: makeLazyArrayExpr(b, func(tb *peBuilder) (ast.Expr, error) {
					re, err := pe.valToExpr(tb, origRecv, false)
					if err != nil {
						return ast.Expr{}, err
					}
					ke, err := pe.valToExpr(tb, origK, false)
					if err != nil {
						return ast.Expr{}, err
					}
					return astKw(re, []string{"rotate:"}, []ast.Expr{ke}), nil
				}),
			}, true, nil
		}
		re, err := pe.valToExpr(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		ke, err := pe.valToExpr(b, k, false)
		if err != nil {
			return peVal{}, true, err
		}
		return peVal{shape: recv.shape, hasExpr: true, expr: astKw(re, []string{"rotate:"}, []ast.Expr{ke})}, true, nil

	case "sliceFrom:dropLast:":
		s, d := args[0], args[1]
		if s.shape.Kind != KindInt || d.shape.Kind != KindInt || !s.isKnown || !d.isKnown {
			if s.fault != FaultNone {
				return peVal{}, true, &CompileTimeFaultError{Fault: s.fault, Msg: s.faultMsg}
			}
			if d.fault != FaultNone {
				return peVal{}, true, &CompileTimeFaultError{Fault: d.fault, Msg: d.faultMsg}
			}
			return peVal{}, true, fmt.Errorf("sliceFrom:dropLast: bounds must be compile-time integer constants")
		}
		if s.fault != FaultNone {
			return peVal{}, true, &CompileTimeFaultError{Fault: s.fault, Msg: s.faultMsg}
		}
		if d.fault != FaultNone {
			return peVal{}, true, &CompileTimeFaultError{Fault: d.fault, Msg: d.faultMsg}
		}
		start, dropEnd := int(s.i32), int(d.i32)
		if start < 0 || dropEnd < 0 {
			return peVal{}, true, fmt.Errorf("sliceFrom:dropLast: negative bound start=%d drop=%d", start, dropEnd)
		}
		if recv.shape.ArrayLen > 0 && start+dropEnd >= recv.shape.ArrayLen {
			return peVal{}, true, fmt.Errorf("sliceFrom:dropLast: invalid bounds start=%d drop=%d for length %d",
				start, dropEnd, recv.shape.ArrayLen)
		}
		if recv.pull != nil {
			mv, err := pe.materializePullIfNeeded(b, recv)
			if err != nil {
				return peVal{}, true, err
			}
			recv = mv
		}
		var newSh Shape
		if recv.shape.ArrayLen > 0 {
			newSh = ArrayShape(recv.shape.ArrayLen-start-dropEnd, *recv.shape.Elem)
		} else {
			newSh = SymbolicArrayShape(recv.shape.DimSym+"'", *recv.shape.Elem)
		}
		if len(recv.knownElems) > 0 {
			sliced := append([]peVal(nil), recv.knownElems[start:len(recv.knownElems)-dropEnd]...)
			origRecv := recv
			return peVal{
				shape:          newSh,
				knownElems:     sliced,
				sharedConstSym: new(string),
				lazyExpr: makeLazyArrayExpr(b, func(tb *peBuilder) (ast.Expr, error) {
					re, err := pe.valToExpr(tb, origRecv, false)
					if err != nil {
						return ast.Expr{}, err
					}
					return astKw(re, []string{"sliceFrom:", "dropLast:"}, []ast.Expr{astInt(start), astInt(dropEnd)}), nil
				}),
			}, true, nil
		}
		re, err := pe.valToExpr(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		return peVal{
			shape:   newSh,
			hasExpr: true,
			expr:    astKw(re, []string{"sliceFrom:", "dropLast:"}, []ast.Expr{astInt(start), astInt(dropEnd)}),
		}, true, nil

	case "shift3d:by:":
		dims, delta := args[0], args[1]
		unpackI3 := func(v peVal, label string) (int, int, int, bool, error) {
			v = ensurePairChildren(b, v)
			if v.shape.Kind == KindPair && v.left != nil && v.right != nil {
				vr := ensurePairChildren(b, *v.right)
				v.right = &vr
			}
			if v.shape.Kind == KindPair && v.left != nil && v.left.shape.Kind == KindInt &&
				v.right != nil && v.right.shape.Kind == KindPair &&
				v.right.left != nil && v.right.left.shape.Kind == KindInt &&
				v.right.right != nil && v.right.right.shape.Kind == KindInt {
				a, b2, c := *v.left, *v.right.left, *v.right.right
				if a.fault != FaultNone {
					return 0, 0, 0, false, &CompileTimeFaultError{Fault: a.fault, Msg: a.faultMsg}
				}
				if b2.fault != FaultNone {
					return 0, 0, 0, false, &CompileTimeFaultError{Fault: b2.fault, Msg: b2.faultMsg}
				}
				if c.fault != FaultNone {
					return 0, 0, 0, false, &CompileTimeFaultError{Fault: c.fault, Msg: c.faultMsg}
				}
				if a.isKnown && b2.isKnown && c.isKnown {
					return int(a.i32), int(b2.i32), int(c.i32), true, nil
				}
				return 0, 0, 0, false, nil
			}
			return 0, 0, 0, false, fmt.Errorf("shift3d:by: %s must be { i32. i32. i32 }, got %s", label, v.shape.String())
		}
		nx, ny, nz, dimsKnown, err := unpackI3(dims, "dims")
		if err != nil {
			return peVal{}, true, err
		}
		dx, dy, dz, deltaKnown, err := unpackI3(delta, "delta")
		if err != nil {
			return peVal{}, true, err
		}
		if dimsKnown && recv.shape.ArrayLen > 0 {
			if nx <= 0 || ny <= 0 || nz <= 0 || nx*ny*nz != recv.shape.ArrayLen {
				return peVal{}, true, fmt.Errorf("shift3d:by: dims (%d, %d, %d) != array length %d",
					nx, ny, nz, recv.shape.ArrayLen)
			}
		}
		if recv.pull != nil {
			mv, err := pe.materializePullIfNeeded(b, recv)
			if err != nil {
				return peVal{}, true, err
			}
			recv = mv
		}
		if len(recv.knownElems) > 0 && dimsKnown && deltaKnown {
			emod := func(a, m int) int {
				r := a % m
				if r < 0 {
					r += m
				}
				return r
			}
			out := make([]peVal, len(recv.knownElems))
			for ix := 0; ix < nx; ix++ {
				sx := emod(ix+dx, nx)
				for iy := 0; iy < ny; iy++ {
					sy := emod(iy+dy, ny)
					for iz := 0; iz < nz; iz++ {
						sz := emod(iz+dz, nz)
						out[(ix*ny+iy)*nz+iz] = recv.knownElems[(sx*ny+sy)*nz+sz]
					}
				}
			}
			origRecv, origDims, origDelta := recv, dims, delta
			return peVal{
				shape:          recv.shape,
				knownElems:     out,
				sharedConstSym: new(string),
				lazyExpr: makeLazyArrayExpr(b, func(tb *peBuilder) (ast.Expr, error) {
					re, err := pe.valToExpr(tb, origRecv, false)
					if err != nil {
						return ast.Expr{}, err
					}
					de, err := pe.valToExpr(tb, origDims, false)
					if err != nil {
						return ast.Expr{}, err
					}
					dle, err := pe.valToExpr(tb, origDelta, false)
					if err != nil {
						return ast.Expr{}, err
					}
					return astKw(re, []string{"shift3d:", "by:"}, []ast.Expr{de, dle}), nil
				}),
			}, true, nil
		}
		re, err := pe.valToExpr(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		de, err := pe.valToExpr(b, dims, false)
		if err != nil {
			return peVal{}, true, err
		}
		dle, err := pe.valToExpr(b, delta, false)
		if err != nil {
			return peVal{}, true, err
		}
		return peVal{shape: recv.shape, hasExpr: true, expr: astKw(re, []string{"shift3d:", "by:"}, []ast.Expr{de, dle})}, true, nil

	case "collect:":
		q := args[0]
		if !q.isQuot || len(q.quotParams) != 1 {
			return peVal{}, true, fmt.Errorf("collect: expects a 1-parameter block")
		}
		emitResidualCollect := func(tb *peBuilder, rVal peVal) (peVal, error) {
			re, err := pe.valToExpr(tb, rVal, false)
			if err != nil {
				return peVal{}, err
			}
			pName := tb.freshName("el")
			subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			pVal := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pName}, *rVal.shape.Elem)
			savedTrip := pe.tripProduct
			pe.tripProduct = 1
			bodyOut, err := pe.execQuot(subB, q, []peVal{pVal}, "collect:")
			pe.tripProduct = savedTrip
			if err != nil {
				return peVal{}, err
			}
			if bodyOut.isQuot {
				return peVal{}, fmt.Errorf("collect: block cannot return a block closure")
			}
			if err := checkNoLiveFault(bodyOut); err != nil {
				return peVal{}, err
			}
			outEl := DefaultConcreteShape(bodyOut.shape)
			bodyOut, err = pe.coerceValToShape(subB, bodyOut, outEl)
			if err != nil {
				return peVal{}, err
			}
			outExpr, err := pe.valToExpr(subB, bodyOut, false)
			if err != nil {
				return peVal{}, err
			}
			var outSh Shape
			if rVal.shape.ArrayLen > 0 {
				outSh = ArrayShape(rVal.shape.ArrayLen, outEl)
			} else {
				outSh = SymbolicArrayShape(rVal.shape.DimSym, outEl)
			}
			return peVal{
				shape:   outSh,
				hasExpr: true,
				expr:    astKw(re, []string{"collect:"}, []ast.Expr{astBlock([]string{pName}, subB.finish(outExpr))}),
			}, nil
		}

		// 1. Pure compile-time constant table evaluation (`Gauss9 := 9 iota collect: ...`, 64-entry LUTs):
		if len(recv.knownElems) > 0 && isDeeplyKnown(recv) && isQuotAllCapturesKnown(q) {
			folded, okFold, err := pe.runPureKnownAttempt(func(foldB *peBuilder) (peVal, error) {
				n := len(recv.knownElems)
				outElems := make([]peVal, n)
				var uElem Shape
				for i := 0; i < n; i++ {
					ev, err := pe.execQuot(foldB, q, []peVal{recv.knownElems[i]}, "collect:")
					if err != nil {
						return peVal{}, err
					}
					if ev.isQuot {
						return peVal{}, fmt.Errorf("collect: block cannot return a block closure")
					}
					if len(foldB.assigns) > 0 || !isDeeplyKnownOrFault(ev) {
						return peVal{}, errPEFoldNotPure
					}
					if i == 0 {
						uElem = ev.shape
					} else {
						var ok bool
						uElem, ok = UnifyShapes(uElem, ev.shape)
						if !ok {
							return peVal{}, fmt.Errorf("heterogeneous array element at %d: expected %s, got %s",
								i, outElems[0].shape.String(), ev.shape.String())
						}
					}
					outElems[i] = ev
				}
				uElem = DefaultConcreteShape(uElem)
				for i := range outElems {
					cv, err := pe.coerceValToShape(foldB, outElems[i], uElem)
					if err != nil {
						return peVal{}, err
					}
					outElems[i] = cv
				}
				return peVal{shape: ArrayShape(n, uElem), knownElems: outElems}, nil
			})
			if err != nil {
				return peVal{}, true, err
			}
			if okFold {
				origRecv := recv
				folded.sharedConstSym = new(string)
				folded.lazyExpr = makeLazyArrayExpr(b, func(tb *peBuilder) (ast.Expr, error) {
					rv, err := emitResidualCollect(tb, origRecv)
					if err != nil {
						return ast.Expr{}, err
					}
					return rv.expr, nil
				})
				return folded, true, nil
			}
		}

		// 2. Single-use pull view over a small `Known` array (`(9 iota collect: blk) inject: ...`):
		if !pe.disableKnownFold && len(recv.knownElems) > 0 && len(recv.knownElems) <= MaxUnrollTripProduct {
			// Probe element shape on a symbolic element parameter:
			probeB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			pSym := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: "pe_probe"}, *recv.shape.Elem)
			savedSteps, savedTrip, savedDis := pe.steps, pe.tripProduct, pe.disableKnownFold
			pe.tripProduct = 1
			pe.disableKnownFold = true
			probeOut, err := pe.execQuot(probeB, q, []peVal{pSym}, "collect:")
			probeB.discarded = true
			pe.steps, pe.tripProduct, pe.disableKnownFold = savedSteps, savedTrip, savedDis
			if err != nil {
				return peVal{}, true, err
			}
			if probeOut.isQuot {
				return peVal{}, true, fmt.Errorf("collect: block cannot return a block closure")
			}
			outEl := DefaultConcreteShape(probeOut.shape)
			srcCopy := recv
			return peVal{
				shape: ArrayShape(len(recv.knownElems), outEl),
				pull:  &pePullView{kind: pePullMap, src: &srcCopy, elems: recv.knownElems, q: q},
			}, true, nil
		}

		// 3. Dynamic runtime `collect:`: partially evaluate block body once with a fresh dynamic parameter.
		rv, err := emitResidualCollect(b, recv)
		if err != nil {
			return peVal{}, true, err
		}
		return rv, true, nil

	case "with:collect:":
		other, q := args[0], args[1]
		if other.shape.Kind != KindArray {
			return peVal{}, true, fmt.Errorf("with:collect: expected array first argument, got %s", other.shape.String())
		}
		if recv.shape.ArrayLen != other.shape.ArrayLen || recv.shape.DimSym != other.shape.DimSym {
			return peVal{}, true, fmt.Errorf("with:collect: length mismatch %s vs %s", recv.shape.String(), other.shape.String())
		}
		if !q.isQuot || len(q.quotParams) != 2 {
			return peVal{}, true, fmt.Errorf("with:collect: expects a 2-parameter block")
		}
		emitResidualZip := func(tb *peBuilder, rA, rB peVal) (peVal, error) {
			reA, err := pe.valToExpr(tb, rA, false)
			if err != nil {
				return peVal{}, err
			}
			reB, err := pe.valToExpr(tb, rB, false)
			if err != nil {
				return peVal{}, err
			}
			pa, pb := tb.freshName("za"), tb.freshName("zb")
			subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			va := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pa}, *rA.shape.Elem)
			vb := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pb}, *rB.shape.Elem)
			savedTrip := pe.tripProduct
			pe.tripProduct = 1
			bodyOut, err := pe.execQuot(subB, q, []peVal{va, vb}, "with:collect:")
			pe.tripProduct = savedTrip
			if err != nil {
				return peVal{}, err
			}
			if bodyOut.isQuot {
				return peVal{}, fmt.Errorf("with:collect: block cannot return a block closure")
			}
			if err := checkNoLiveFault(bodyOut); err != nil {
				return peVal{}, err
			}
			outEl := DefaultConcreteShape(bodyOut.shape)
			bodyOut, err = pe.coerceValToShape(subB, bodyOut, outEl)
			if err != nil {
				return peVal{}, err
			}
			outExpr, err := pe.valToExpr(subB, bodyOut, false)
			if err != nil {
				return peVal{}, err
			}
			var outSh Shape
			if rA.shape.ArrayLen > 0 {
				outSh = ArrayShape(rA.shape.ArrayLen, outEl)
			} else {
				outSh = SymbolicArrayShape(rA.shape.DimSym, outEl)
			}
			return peVal{
				shape:   outSh,
				hasExpr: true,
				expr: astKw(reA, []string{"with:", "collect:"}, []ast.Expr{
					reB,
					astBlock([]string{pa, pb}, subB.finish(outExpr)),
				}),
			}, nil
		}

		if len(recv.knownElems) > 0 && len(other.knownElems) == len(recv.knownElems) &&
			isDeeplyKnown(recv) && isDeeplyKnown(other) && isQuotAllCapturesKnown(q) {
			folded, okFold, err := pe.runPureKnownAttempt(func(foldB *peBuilder) (peVal, error) {
				n := len(recv.knownElems)
				outElems := make([]peVal, n)
				var uElem Shape
				for i := 0; i < n; i++ {
					ev, err := pe.execQuot(foldB, q, []peVal{recv.knownElems[i], other.knownElems[i]}, "with:collect:")
					if err != nil {
						return peVal{}, err
					}
					if ev.isQuot {
						return peVal{}, fmt.Errorf("with:collect: block cannot return a block closure")
					}
					if len(foldB.assigns) > 0 || !isDeeplyKnownOrFault(ev) {
						return peVal{}, errPEFoldNotPure
					}
					if i == 0 {
						uElem = ev.shape
					} else {
						var ok bool
						uElem, ok = UnifyShapes(uElem, ev.shape)
						if !ok {
							return peVal{}, fmt.Errorf("heterogeneous array element at %d: expected %s, got %s",
								i, outElems[0].shape.String(), ev.shape.String())
						}
					}
					outElems[i] = ev
				}
				uElem = DefaultConcreteShape(uElem)
				for i := range outElems {
					cv, err := pe.coerceValToShape(foldB, outElems[i], uElem)
					if err != nil {
						return peVal{}, err
					}
					outElems[i] = cv
				}
				return peVal{shape: ArrayShape(n, uElem), knownElems: outElems}, nil
			})
			if err != nil {
				return peVal{}, true, err
			}
			if okFold {
				origA, origB := recv, other
				folded.sharedConstSym = new(string)
				folded.lazyExpr = makeLazyArrayExpr(b, func(tb *peBuilder) (ast.Expr, error) {
					rv, err := emitResidualZip(tb, origA, origB)
					if err != nil {
						return ast.Expr{}, err
					}
					return rv.expr, nil
				})
				return folded, true, nil
			}
		}

		rv, err := emitResidualZip(b, recv, other)
		if err != nil {
			return peVal{}, true, err
		}
		return rv, true, nil

	case "inject:into:":
		initVal, q := args[0], args[1]
		if initVal.isQuot {
			return peVal{}, true, fmt.Errorf("inject:into: accumulator cannot be a block")
		}
		if !q.isQuot || len(q.quotParams) != 2 {
			return peVal{}, true, fmt.Errorf("inject:into: expects a 2-parameter block")
		}

		emitResidualInject := func(tb *peBuilder, rVal, iVal peVal) (peVal, error) {
			re, err := pe.valToExpr(tb, rVal, false)
			if err != nil {
				return peVal{}, err
			}
			pAccName, pElName := tb.freshName("acc"), tb.freshName("el")
			accShape := iVal.shape
			if shapeHasFloatLit(accShape) {
				probeB := newPEBuilder(&pe.nextVarID, pe.usedNames)
				pAcc := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pAccName}, accShape)
				pEl := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pElName}, *rVal.shape.Elem)
				savedSteps, savedTrip, savedDis := pe.steps, pe.tripProduct, pe.disableKnownFold
				pe.tripProduct = 1
				pe.disableKnownFold = true
				probeNext, err := pe.execQuot(probeB, q, []peVal{pAcc, pEl}, "inject:into:")
				probeB.discarded = true
				pe.steps, pe.tripProduct, pe.disableKnownFold = savedSteps, savedTrip, savedDis
				if err != nil {
					return peVal{}, err
				}
				u, ok := UnifyShapes(accShape, probeNext.shape)
				if !ok {
					return peVal{}, fmt.Errorf("inject:into: step must preserve accumulator type %s, got %s",
						accShape.String(), probeNext.shape.String())
				}
				accShape = u
			}
			accShape = DefaultConcreteShape(accShape)
			initCoerced, err := pe.coerceValToShape(tb, iVal, accShape)
			if err != nil {
				return peVal{}, err
			}
			ie, err := pe.valToExpr(tb, initCoerced, false)
			if err != nil {
				return peVal{}, err
			}

			subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			vAcc := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pAccName}, accShape)
			vEl := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pElName}, *rVal.shape.Elem)
			savedTrip := pe.tripProduct
			pe.tripProduct = 1
			stepOut, err := pe.execQuot(subB, q, []peVal{vAcc, vEl}, "inject:into:")
			pe.tripProduct = savedTrip
			if err != nil {
				return peVal{}, err
			}
			u, ok := UnifyShapes(accShape, stepOut.shape)
			if !ok || !u.Equal(accShape) {
				return peVal{}, fmt.Errorf("inject:into: step must preserve accumulator type %s, got %s",
					accShape.String(), stepOut.shape.String())
			}
			if err := checkNoLiveFault(stepOut); err != nil {
				return peVal{}, err
			}
			stepOut, err = pe.coerceValToShape(subB, stepOut, accShape)
			if err != nil {
				return peVal{}, err
			}
			se, err := pe.valToExpr(subB, stepOut, false)
			if err != nil {
				return peVal{}, err
			}
			foldExpr := astKw(re, []string{"inject:", "into:"}, []ast.Expr{
				ie,
				astBlock([]string{pAccName, pElName}, subB.finish(se)),
			})
			return peDynamicFromExpr(tb, foldExpr, accShape), nil
		}

		// 1. Pure compile-time `Known` fold (e.g. compile-time Newton root-finder building a 64-entry LUT):
		if len(recv.knownElems) > 0 && isDeeplyKnown(recv) && isDeeplyKnown(initVal) && isQuotAllCapturesKnown(q) {
			folded, okFold, err := pe.runPureKnownAttempt(func(foldB *peBuilder) (peVal, error) {
				acc := initVal
				accShape := initVal.shape
				for i, el := range recv.knownElems {
					next, err := pe.execQuot(foldB, q, []peVal{acc, el}, "inject:into:")
					if err != nil {
						return peVal{}, err
					}
					u, ok := UnifyShapes(accShape, next.shape)
					if !ok || (i > 0 && !u.Equal(accShape)) {
						return peVal{}, fmt.Errorf("inject:into: step must preserve accumulator type %s, got %s",
							accShape.String(), next.shape.String())
					}
					if len(foldB.assigns) > 0 || !isDeeplyKnownOrFault(next) {
						return peVal{}, errPEFoldNotPure
					}
					accShape = DefaultConcreteShape(u)
					acc, err = pe.coerceValToShape(foldB, next, accShape)
					if err != nil {
						return peVal{}, err
					}
				}
				return acc, nil
			})
			if err != nil {
				return peVal{}, true, err
			}
			if okFold {
				if folded.shape.Kind == KindArray {
					origRecv, origInit := recv, initVal
					folded.sharedConstSym = new(string)
					folded.lazyExpr = makeLazyArrayExpr(b, func(tb *peBuilder) (ast.Expr, error) {
						rv, err := emitResidualInject(tb, origRecv, origInit)
						if err != nil {
							return ast.Expr{}, err
						}
						return rv.expr, nil
					})
				}
				return folded, true, nil
			}
		}

		// 2. Budgeted literal-fold unrolling (`<= 32` cumulative trip product, `<= 512` expanded AST ops, §4.3 item 4):
		if !pe.disableKnownFold {
			if ctLen, hasCT := recv.compileTimeLen(); hasCT && ctLen <= MaxUnrollTripProduct {
				stepOps, innerTrip := pe.estimateBodyOpsAndInnerTrip(q.quotBody, 0)
				extraPullOps := 0
				if recv.pull != nil {
					pOps, pTrip := pe.estimateBodyOpsAndInnerTrip(recv.pull.q.quotBody, 0)
					extraPullOps = pOps
					if pTrip > innerTrip {
						innerTrip = pTrip
					}
				}
				cumTrip := pe.tripProduct * ctLen * innerTrip
				expandedOps := ctLen * (stepOps + extraPullOps)
				if cumTrip <= MaxUnrollTripProduct && expandedOps <= MaxUnrollExpandedOps {
					savedTrip := pe.tripProduct
					pe.tripProduct = savedTrip * ctLen
					acc := peBindDynamicLeaves(b, initVal)
					accShape := initVal.shape
					for i := 0; i < ctLen; i++ {
						el, err := pe.pullElemAt(b, recv, i)
						if err != nil {
							pe.tripProduct = savedTrip
							return peVal{}, true, err
						}
						el = peBindDynamicLeaves(b, el)
						next, err := pe.execQuot(b, q, []peVal{acc, el}, "inject:into:")
						if err != nil {
							pe.tripProduct = savedTrip
							return peVal{}, true, err
						}
						u, ok := UnifyShapes(accShape, next.shape)
						if !ok || (i > 0 && !u.Equal(accShape)) {
							pe.tripProduct = savedTrip
							return peVal{}, true, fmt.Errorf("inject:into: step must preserve accumulator type %s, got %s",
								accShape.String(), next.shape.String())
						}
						accShape = DefaultConcreteShape(u)
						next, err = pe.coerceValToShape(b, next, accShape)
						if err != nil {
							pe.tripProduct = savedTrip
							return peVal{}, true, err
						}
						acc = peBindDynamicLeaves(b, next)
					}
					pe.tripProduct = savedTrip
					return acc, true, nil
				}
			}
		}

		// 3. Keep compact loop (`for` / `inject:into:`) when dynamic array or above unrolling budget:
		rv, err := emitResidualInject(b, recv, initVal)
		return rv, true, err

	case "scan:into:":
		initVal, q := args[0], args[1]
		if initVal.isQuot {
			return peVal{}, true, fmt.Errorf("scan:into: accumulator cannot be a block")
		}
		if !q.isQuot || len(q.quotParams) != 2 {
			return peVal{}, true, fmt.Errorf("scan:into: expects a 2-parameter block")
		}
		emitResidualScan := func(tb *peBuilder, rVal, iVal peVal) (peVal, error) {
			re, err := pe.valToExpr(tb, rVal, false)
			if err != nil {
				return peVal{}, err
			}
			pAccName, pElName := tb.freshName("sacc"), tb.freshName("sel")
			accShape := iVal.shape
			if shapeHasFloatLit(accShape) {
				probeB := newPEBuilder(&pe.nextVarID, pe.usedNames)
				pAcc := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pAccName}, accShape)
				pEl := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pElName}, *rVal.shape.Elem)
				savedSteps, savedTrip, savedDis := pe.steps, pe.tripProduct, pe.disableKnownFold
				pe.tripProduct = 1
				pe.disableKnownFold = true
				probeNext, err := pe.execQuot(probeB, q, []peVal{pAcc, pEl}, "scan:into:")
				probeB.discarded = true
				pe.steps, pe.tripProduct, pe.disableKnownFold = savedSteps, savedTrip, savedDis
				if err != nil {
					return peVal{}, err
				}
				u, ok := UnifyShapes(accShape, probeNext.shape)
				if !ok {
					return peVal{}, fmt.Errorf("scan:into: step must preserve accumulator type %s, got %s",
						accShape.String(), probeNext.shape.String())
				}
				accShape = u
			}
			accShape = DefaultConcreteShape(accShape)
			initCoerced, err := pe.coerceValToShape(tb, iVal, accShape)
			if err != nil {
				return peVal{}, err
			}
			ie, err := pe.valToExpr(tb, initCoerced, false)
			if err != nil {
				return peVal{}, err
			}

			subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			vAcc := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pAccName}, accShape)
			vEl := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pElName}, *rVal.shape.Elem)
			savedTrip := pe.tripProduct
			pe.tripProduct = 1
			stepOut, err := pe.execQuot(subB, q, []peVal{vAcc, vEl}, "scan:into:")
			pe.tripProduct = savedTrip
			if err != nil {
				return peVal{}, err
			}
			u, ok := UnifyShapes(accShape, stepOut.shape)
			if !ok || !u.Equal(accShape) {
				return peVal{}, fmt.Errorf("scan:into: step must preserve accumulator type %s, got %s",
					accShape.String(), stepOut.shape.String())
			}
			if err := checkNoLiveFault(stepOut); err != nil {
				return peVal{}, err
			}
			stepOut, err = pe.coerceValToShape(subB, stepOut, accShape)
			if err != nil {
				return peVal{}, err
			}
			se, err := pe.valToExpr(subB, stepOut, false)
			if err != nil {
				return peVal{}, err
			}
			var outSh Shape
			if rVal.shape.ArrayLen > 0 {
				outSh = ArrayShape(rVal.shape.ArrayLen, accShape)
			} else {
				outSh = SymbolicArrayShape(rVal.shape.DimSym, accShape)
			}
			return peVal{
				shape:   outSh,
				hasExpr: true,
				expr: astKw(re, []string{"scan:", "into:"}, []ast.Expr{
					ie,
					astBlock([]string{pAccName, pElName}, subB.finish(se)),
				}),
			}, nil
		}

		if len(recv.knownElems) > 0 && isDeeplyKnown(recv) && isDeeplyKnown(initVal) && isQuotAllCapturesKnown(q) {
			folded, okFold, err := pe.runPureKnownAttempt(func(foldB *peBuilder) (peVal, error) {
				acc := initVal
				accShape := initVal.shape
				outElems := make([]peVal, len(recv.knownElems))
				for i, el := range recv.knownElems {
					next, err := pe.execQuot(foldB, q, []peVal{acc, el}, "scan:into:")
					if err != nil {
						return peVal{}, err
					}
					u, ok := UnifyShapes(accShape, next.shape)
					if !ok || (i > 0 && !u.Equal(accShape)) {
						return peVal{}, fmt.Errorf("scan:into: step must preserve accumulator type %s, got %s",
							accShape.String(), next.shape.String())
					}
					if len(foldB.assigns) > 0 || !isDeeplyKnownOrFault(next) {
						return peVal{}, errPEFoldNotPure
					}
					accShape = DefaultConcreteShape(u)
					acc, err = pe.coerceValToShape(foldB, next, accShape)
					if err != nil {
						return peVal{}, err
					}
					outElems[i] = acc
				}
				for i := range outElems {
					cv, err := pe.coerceValToShape(foldB, outElems[i], accShape)
					if err != nil {
						return peVal{}, err
					}
					outElems[i] = cv
				}
				return peVal{shape: ArrayShape(len(outElems), accShape), knownElems: outElems}, nil
			})
			if err != nil {
				return peVal{}, true, err
			}
			if okFold {
				origRecv, origInit := recv, initVal
				folded.sharedConstSym = new(string)
				folded.lazyExpr = makeLazyArrayExpr(b, func(tb *peBuilder) (ast.Expr, error) {
					rv, err := emitResidualScan(tb, origRecv, origInit)
					if err != nil {
						return ast.Expr{}, err
					}
					return rv.expr, nil
				})
				return folded, true, nil
			}
		}

		rv, err := emitResidualScan(b, recv, initVal)
		if err != nil {
			return peVal{}, true, err
		}
		return rv, true, nil
	}

	return peVal{}, false, nil
}
