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
// behind a dynamic branchless `select` condition.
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
	// that survive partial evaluation (e.g. dynamic gather into a constant array), enabling file-scope
	// Metal `constant` / C99 `static const` hoisting and `0` `W_dyn` VM caching.
	// Left false during `lam grad` source synthesis so `lam grad -write` never emits synthetic global names.
	HoistInlineConstArrays bool
	// EnforceLazyIotaStepLimit declines compile-time `iota` folding when `n > MaxSteps` so the VM enforces
	// its runtime step budget on huge `N iota` expressions.
	EnforceLazyIotaStepLimit bool
	MaxSteps                 int
	// ReturnShape optionally supplies the declared return shape of a `kernel` entrypoint so polymorphic
	// `KindFloatLit` leaves (including `Int` promoted across a `Known(bool)` branch) specialize to `f64`/`f32`.
	ReturnShape *Shape
	// ForbidRuntimeBufferLoops rejects per-thread combinators/views (map, fold, rotate, etc.)
	// on symbolic-length runtime `.lay` Buffers captured inside per-thread `.lam` plies (allowing only `at:` and `length`).
	ForbidRuntimeBufferLoops bool
	// UnrollDynamicFixedArrays populates element handles `p at: 0 .. n-1` on fixed-length (`<= MaxUnrollTripProduct`)
	// input array parameters so host-side `Arr` folds/maps reading active `.lay` buffers unroll before AD gather extraction.
	UnrollDynamicFixedArrays bool
	// OpaqueMethods keeps calls to the listed module methods (`Module.Selector`) as opaque residual
	// `SendModuleMethod` calls instead of inlining their primal bodies (used during AD lowering so custom
	// `grad` overrides fire at every transitive call site per §7.2).
	OpaqueMethods map[string]PEOpaqueMethodSig
	// KeepDynamicSelectFaults leaves a constant fault in one arm of a `select` with a runtime condition as a residual
	// runtime fault (§6.2 discards it when that arm is not chosen) instead of reporting it at compile time.
	KeepDynamicSelectFaults bool
}

// PEOpaqueMethodSig describes the concrete parameter and return shapes of an opaque module method in `PEOptions`.
type PEOpaqueMethodSig struct {
	ParamShapes []Shape
	OutShape    Shape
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
	isKnown          bool
	i32              int32
	f64              float64
	b                bool
	hasOutOfDF64Lit  bool
	outOfDF64Lit     float64
	hasOutOfF32Lit   bool
	outOfF32Lit      float64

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
	hasExpr      bool
	expr         ast.Expr
	intPromoted  bool // `shape.Kind == KindFloatLit`, `!isKnown`, and `expr` is an `i32` AST expression awaiting float precision
	lazyExpr     func(b *peBuilder, allowLazyFault bool) (ast.Expr, error)
	polyCoerceFn func(b *peBuilder, target Shape) (peVal, bool, error)
}

type peEnv struct {
	vars    map[string]peVal
	hasSelf bool
	self    peVal
}

type peBuilder struct {
	nextID        *int
	usedIDs       map[string]bool
	temps         []string
	assigns       []ast.AssignStmt
	cse           map[string]string
	isFoldAttempt bool
	finished      bool
	discarded     bool
}

func newPEBuilder(nextID *int, used map[string]bool) *peBuilder {
	return &peBuilder{
		nextID:  nextID,
		usedIDs: used,
	}
}

func isPEConcreteScalarKind(k Kind) bool {
	return k == KindFloat || k == KindFloat64 || k == KindInt || k == KindBool
}

func isPEPureCSEPrimOp(op ast.PrimOp) bool {
	switch op {
	case ast.OpAdd, ast.OpSub, ast.OpMul, ast.OpDiv, ast.OpMod, ast.OpNeg,
		ast.OpSin, ast.OpCos, ast.OpExp, ast.OpSqrt, ast.OpLn, ast.OpAtan2, ast.OpRsqrt,
		ast.OpToF32, ast.OpToF64, ast.OpFloorI32, ast.OpToI32,
		ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe,
		ast.OpNot, ast.OpAnd, ast.OpOr,
		ast.OpSelect, ast.OpAt, ast.OpUpdated, ast.OpSize:
		return true
	}
	return false
}

// peExprCSEKey builds an injective, IEEE-bit-exact canonical key for pure referentially-transparent
// scalar/value expressions (preserving exact operand order and -0.0 sign bits for G2/G5/G6 parity).
func peExprCSEKey(e ast.Expr) (string, bool) {
	switch e.Kind {
	case ast.ExprIdent:
		if e.IsConst {
			return fmt.Sprintf("C%d:%s", len(e.Sym), e.Sym), true
		}
		return fmt.Sprintf("V%d:%s", len(e.Sym), e.Sym), true
	case ast.ExprSelf:
		return "S", true
	case ast.ExprInt:
		return fmt.Sprintf("I:%d", e.IntVal), true
	case ast.ExprBool:
		if e.BoolVal {
			return "B1", true
		}
		return "B0", true
	case ast.ExprZeroCot:
		return "Z", true
	case ast.ExprFloat:
		return fmt.Sprintf("F:%016x:%d:%t", math.Float64bits(e.FloatVal), e.FloatSuffix, e.FloatFolded), true
	case ast.ExprTuple:
		parts := make([]string, len(e.Tuple))
		for i, el := range e.Tuple {
			ek, ok := peExprCSEKey(el)
			if !ok {
				return "", false
			}
			parts[i] = ek
		}
		return fmt.Sprintf("T%d(%s)", len(parts), strings.Join(parts, ",")), true
	case ast.ExprSend:
		switch e.SendKind {
		case ast.SendShapeCtor:
			parts := make([]string, len(e.Args))
			for i, arg := range e.Args {
				ak, ok := peExprCSEKey(arg)
				if !ok {
					return "", false
				}
				parts[i] = ak
			}
			return fmt.Sprintf("K%d:%s(%s)", len(e.TargetShape), e.TargetShape, strings.Join(parts, ",")), true
		case ast.SendValue:
			if e.Receiver == nil {
				return "", false
			}
			rk, ok := peExprCSEKey(*e.Receiver)
			if !ok {
				return "", false
			}
			op := e.EffectiveOp()
			if op == ast.OpNone && len(e.Args) == 0 && e.Selector != "" {
				return fmt.Sprintf("R(%s).%d:%s", rk, len(e.Selector), e.Selector), true
			}
			if !isPEPureCSEPrimOp(op) {
				return "", false
			}
			parts := make([]string, len(e.Args))
			for i, arg := range e.Args {
				ak, ok := peExprCSEKey(arg)
				if !ok {
					return "", false
				}
				parts[i] = ak
			}
			return fmt.Sprintf("P%d(%s;%s)", op, rk, strings.Join(parts, ",")), true
		}
	}
	return "", false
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

func isPEAtomicBindExpr(e ast.Expr) bool {
	if e.Kind == ast.ExprIdent || e.Kind == ast.ExprSelf || e.Kind == ast.ExprInt ||
		e.Kind == ast.ExprBool || e.Kind == ast.ExprZeroCot {
		return true
	}
	if e.Kind == ast.ExprFloat && (e.FloatVal == 0 || (math.Abs(e.FloatVal) >= 1e-28 && math.Abs(e.FloatVal) <= 1e35)) {
		return true
	}
	return false
}

func (b *peBuilder) bindWithCSEKey(prefix string, e ast.Expr, keyPrefix string) ast.Expr {
	if isPEAtomicBindExpr(e) {
		return e
	}
	var cseKey string
	hasKey := false
	if !b.isFoldAttempt {
		if rawKey, ok := peExprCSEKey(e); ok {
			cseKey = keyPrefix + rawKey
			hasKey = true
			if b.cse != nil {
				if existing, found := b.cse[cseKey]; found {
					return ast.Expr{Kind: ast.ExprIdent, Sym: existing}
				}
			}
		}
	}
	nm := b.freshName(prefix)
	b.temps = append(b.temps, nm)
	b.assigns = append(b.assigns, ast.AssignStmt{Var: nm, Value: e})
	if hasKey {
		if b.cse == nil {
			b.cse = map[string]string{}
		}
		b.cse[cseKey] = nm
	}
	return ast.Expr{Kind: ast.ExprIdent, Sym: nm}
}

func (b *peBuilder) bind(prefix string, e ast.Expr) ast.Expr {
	return b.bindWithCSEKey(prefix, e, "u:")
}

func (b *peBuilder) bindConcrete(prefix string, e ast.Expr, sh Shape) ast.Expr {
	if b == nil || b.isFoldAttempt || !isPEConcreteScalarKind(sh.Kind) {
		return e
	}
	// Do not bind constant literal precision wrappers like `0.5.toF64` into runtime temps.
	if e.Kind == ast.ExprSend && e.SendKind == ast.SendValue &&
		(e.EffectiveOp() == ast.OpToF32 || e.EffectiveOp() == ast.OpToF64) &&
		len(e.Args) == 0 && e.Receiver != nil && e.Receiver.Kind == ast.ExprFloat {
		return e
	}
	return b.bindWithCSEKey(prefix, e, fmt.Sprintf("t:%d:", sh.Kind))
}

func (b *peBuilder) finish(res ast.Expr) ast.Body {
	b.finished = true
	raw := ast.Body{
		Temps:   b.temps,
		Assigns: b.assigns,
		Result:  res,
	}
	return pePruneBodyWithAlloc(raw, b.nextID, b.usedIDs)
}

func peMarkLiveInExpr(e ast.Expr, shadowed map[string]bool, live map[string]bool) {
	switch e.Kind {
	case ast.ExprIdent:
		if !e.IsConst && !shadowed[e.Sym] {
			live[e.Sym] = true
		}
	case ast.ExprTuple:
		for _, el := range e.Tuple {
			peMarkLiveInExpr(el, shadowed, live)
		}
	case ast.ExprBlock:
		if e.BlockBody != nil {
			inner := make(map[string]bool, len(shadowed)+len(e.BlockPars)+len(e.BlockBody.Temps))
			for k, v := range shadowed {
				inner[k] = v
			}
			for _, bp := range e.BlockPars {
				inner[bp] = true
			}
			for _, t := range e.BlockBody.Temps {
				inner[t] = true
			}
			for _, a := range e.BlockBody.Assigns {
				peMarkLiveInExpr(a.Value, inner, live)
			}
			peMarkLiveInExpr(e.BlockBody.Result, inner, live)
		}
	case ast.ExprSend:
		if e.SendKind == ast.SendValue && e.Receiver != nil {
			peMarkLiveInExpr(*e.Receiver, shadowed, live)
		}
		for _, arg := range e.Args {
			peMarkLiveInExpr(arg, shadowed, live)
		}
	}
}

// peBackwardDCE eliminates dead SSA assignments (and dead Temps) backward from `body.Result`.
// Under G6 (§6.2), fault taints are strictly value-carried: any expression that never reaches
// `body.Result` contributes zero fault bits, making backward liveness DCE 100% fault-sound.
func peBackwardDCE(body ast.Body) (ast.Body, bool) {
	if len(body.Assigns) == 0 {
		if len(body.Temps) == 0 {
			return body, false
		}
		return ast.Body{Result: body.Result}, true
	}
	live := make(map[string]bool, len(body.Assigns)+8)
	peMarkLiveInExpr(body.Result, nil, live)

	keptRev := make([]ast.AssignStmt, 0, len(body.Assigns))
	keptTemp := make(map[string]bool, len(body.Temps))
	changed := false

	for i := len(body.Assigns) - 1; i >= 0; i-- {
		a := body.Assigns[i]
		if a.Var != "" {
			if !live[a.Var] {
				changed = true
				continue
			}
			keptTemp[a.Var] = true
			keptRev = append(keptRev, a)
			peMarkLiveInExpr(a.Value, nil, live)
		} else if len(a.TuplePat) > 0 {
			anyLive := false
			for _, tp := range a.TuplePat {
				if tp != "_" && live[tp] {
					anyLive = true
					break
				}
			}
			if !anyLive {
				changed = true
				continue
			}
			for _, tp := range a.TuplePat {
				if tp != "_" {
					keptTemp[tp] = true
				}
			}
			keptRev = append(keptRev, a)
			peMarkLiveInExpr(a.Value, nil, live)
		}
	}

	if !changed {
		allTempsKept := true
		for _, t := range body.Temps {
			if !keptTemp[t] {
				allTempsKept = false
				break
			}
		}
		if allTempsKept {
			return body, false
		}
	}

	keptAssigns := make([]ast.AssignStmt, len(keptRev))
	for i := range keptRev {
		keptAssigns[i] = keptRev[len(keptRev)-1-i]
	}
	var keptTemps []string
	if len(keptAssigns) > 0 {
		keptTemps = make([]string, 0, len(body.Temps))
		seenT := make(map[string]bool, len(body.Temps))
		for _, t := range body.Temps {
			if keptTemp[t] && !seenT[t] {
				seenT[t] = true
				keptTemps = append(keptTemps, t)
			}
		}
	}
	return ast.Body{
		Temps:   keptTemps,
		Assigns: keptAssigns,
		Result:  body.Result,
	}, true
}

func peExtractShapeCtorSlots(e ast.Expr) (string, []string, bool) {
	if e.Kind != ast.ExprSend || e.SendKind != ast.SendShapeCtor || len(e.Keywords) < 2 || len(e.Keywords) != len(e.Args) {
		return "", nil, false
	}
	slots := make([]string, len(e.Keywords))
	for i, kw := range e.Keywords {
		slots[i] = strings.TrimSuffix(kw, ":")
	}
	return e.TargetShape, slots, true
}

func peProjectShapeSlotExpr(e ast.Expr, slot string) ast.Expr {
	if e.Kind == ast.ExprSend && e.SendKind == ast.SendShapeCtor && len(e.Keywords) == len(e.Args) {
		wantKW := slot + ":"
		for i, kw := range e.Keywords {
			if kw == wantKW {
				return e.Args[i]
			}
		}
	}
	return astSlotRead(e, slot)
}

func peProjectPairArmExpr(e ast.Expr, keepLeft bool) ast.Expr {
	if keepLeft {
		return e.Tuple[0]
	}
	if len(e.Tuple) == 2 {
		return e.Tuple[1]
	}
	return ast.Expr{Kind: ast.ExprTuple, Tuple: append([]ast.Expr(nil), e.Tuple[1:]...)}
}

func peScanVarSlotReads(stmts []ast.AssignStmt, res ast.Expr, target string, validSlots map[string]int) (totalUses int, allSlotReads bool, readSlotMask []bool) {
	allSlotReads = true
	readSlotMask = make([]bool, len(validSlots))
	var walk func(e ast.Expr, shadowed bool)
	walk = func(e ast.Expr, shadowed bool) {
		if shadowed {
			return
		}
		switch e.Kind {
		case ast.ExprIdent:
			if !e.IsConst && e.Sym == target {
				totalUses++
				allSlotReads = false
			}
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				walk(el, false)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				sh := false
				for _, bp := range e.BlockPars {
					if bp == target {
						sh = true
						break
					}
				}
				if !sh {
					for _, t := range e.BlockBody.Temps {
						if t == target {
							sh = true
							break
						}
					}
				}
				if !sh {
					for _, a := range e.BlockBody.Assigns {
						walk(a.Value, false)
					}
					walk(e.BlockBody.Result, false)
				}
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.Receiver != nil &&
				e.Receiver.Kind == ast.ExprIdent && !e.Receiver.IsConst && e.Receiver.Sym == target &&
				e.EffectiveOp() == ast.OpNone && len(e.Args) == 0 {
				if idx, ok := validSlots[e.Selector]; ok {
					totalUses++
					readSlotMask[idx] = true
					return
				}
			}
			if e.SendKind == ast.SendValue && e.Receiver != nil {
				walk(*e.Receiver, false)
			}
			for _, arg := range e.Args {
				walk(arg, false)
			}
		}
	}
	for _, a := range stmts {
		walk(a.Value, false)
	}
	walk(res, false)
	return totalUses, allSlotReads, readSlotMask
}

func peReplaceVarSlotReads(e ast.Expr, target string, slotReplacements map[string]ast.Expr) ast.Expr {
	switch e.Kind {
	case ast.ExprTuple:
		els := make([]ast.Expr, len(e.Tuple))
		for i, el := range e.Tuple {
			els[i] = peReplaceVarSlotReads(el, target, slotReplacements)
		}
		e.Tuple = els
		return e
	case ast.ExprBlock:
		if e.BlockBody != nil {
			for _, bp := range e.BlockPars {
				if bp == target {
					return e
				}
			}
			for _, t := range e.BlockBody.Temps {
				if t == target {
					return e
				}
			}
			nb := e.BlockBody.Clone()
			for i := range nb.Assigns {
				nb.Assigns[i].Value = peReplaceVarSlotReads(nb.Assigns[i].Value, target, slotReplacements)
			}
			nb.Result = peReplaceVarSlotReads(nb.Result, target, slotReplacements)
			e.BlockBody = &nb
		}
		return e
	case ast.ExprSend:
		if e.SendKind == ast.SendValue && e.Receiver != nil &&
			e.Receiver.Kind == ast.ExprIdent && !e.Receiver.IsConst && e.Receiver.Sym == target &&
			e.EffectiveOp() == ast.OpNone && len(e.Args) == 0 {
			if rep, ok := slotReplacements[e.Selector]; ok {
				return rep
			}
		}
		if e.SendKind == ast.SendValue && e.Receiver != nil {
			nr := peReplaceVarSlotReads(*e.Receiver, target, slotReplacements)
			e.Receiver = &nr
		}
		if len(e.Args) > 0 {
			args := make([]ast.Expr, len(e.Args))
			for i, arg := range e.Args {
				args[i] = peReplaceVarSlotReads(arg, target, slotReplacements)
			}
			e.Args = args
		}
		return e
	}
	return e
}

func peCountVarUsesInTail(stmts []ast.AssignStmt, res ast.Expr, target string) int {
	if target == "" || target == "_" {
		return 0
	}
	cnt := 0
	var walk func(e ast.Expr)
	walk = func(e ast.Expr) {
		switch e.Kind {
		case ast.ExprIdent:
			if !e.IsConst && e.Sym == target {
				cnt++
			}
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				walk(el)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				for _, bp := range e.BlockPars {
					if bp == target {
						return
					}
				}
				for _, t := range e.BlockBody.Temps {
					if t == target {
						return
					}
				}
				for _, a := range e.BlockBody.Assigns {
					walk(a.Value)
				}
				walk(e.BlockBody.Result)
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.Receiver != nil {
				walk(*e.Receiver)
			}
			for _, arg := range e.Args {
				walk(arg)
			}
		}
	}
	for _, a := range stmts {
		walk(a.Value)
	}
	walk(res)
	return cnt
}

// peNarrowCompositeProjections pushes field/tuple projections through `select` and `if`
// when downstream code reads strictly fewer than all slots of a constructed composite value,
// exposing unused slots of both arms to backward liveness DCE.
func peNarrowCompositeProjections(body ast.Body, nextID *int, usedIDs map[string]bool) (ast.Body, bool) {
	if len(body.Assigns) == 0 {
		return body, false
	}
	allocFresh := func(base string) string {
		if nextID != nil && usedIDs != nil {
			for {
				*nextID++
				cand := fmt.Sprintf("pe_%s_%d", base, *nextID)
				if !usedIDs[cand] {
					usedIDs[cand] = true
					return cand
				}
			}
		}
		used := map[string]bool{}
		for _, t := range body.Temps {
			used[t] = true
		}
		k := 1
		for {
			cand := fmt.Sprintf("pe_%s_%d", base, k)
			if !used[cand] {
				return cand
			}
			k++
		}
	}

	for i, a := range body.Assigns {
		if a.Var == "" || a.Value.Kind != ast.ExprSend || a.Value.SendKind != ast.SendValue || a.Value.Receiver == nil || len(a.Value.Args) != 2 {
			continue
		}
		op := a.Value.EffectiveOp()
		if op != ast.OpSelect && op != ast.OpIf {
			continue
		}

		if op == ast.OpSelect {
			tArm, fArm := a.Value.Args[0], a.Value.Args[1]
			// 1. Nominal `case class` projection narrowing on `select(c, Shape(...), Shape(...))`:
			shName, slots, okT := peExtractShapeCtorSlots(tArm)
			shNameF, slotsF, okF := peExtractShapeCtorSlots(fArm)
			if (okT || okF) && (!okT || !okF || (shName == shNameF && len(slots) == len(slotsF))) {
				if !okT {
					slots = slotsF
				}
				slotIdx := make(map[string]int, len(slots))
				for si, sn := range slots {
					slotIdx[sn] = si
				}
				totalUses, allSlotReads, readMask := peScanVarSlotReads(body.Assigns[i+1:], body.Result, a.Var, slotIdx)
				if totalUses > 0 && allSlotReads {
					var readSlots []string
					for si, sn := range slots {
						if readMask[si] {
							readSlots = append(readSlots, sn)
						}
					}
					if len(readSlots) > 0 && len(readSlots) < len(slots) {
						var newAssigns []ast.AssignStmt
						newAssigns = append(newAssigns, body.Assigns[:i]...)
						newTemps := append([]string(nil), body.Temps...)
						slotRep := make(map[string]ast.Expr, len(readSlots))
						for ri, sn := range readSlots {
							var sv string
							if len(readSlots) == 1 && ri == 0 {
								sv = a.Var
							} else {
								sv = allocFresh("sel")
								newTemps = append(newTemps, sv)
							}
							selE := a.Value
							selE.Args = []ast.Expr{peProjectShapeSlotExpr(tArm, sn), peProjectShapeSlotExpr(fArm, sn)}
							newAssigns = append(newAssigns, ast.AssignStmt{Var: sv, Value: selE})
							slotRep[sn] = ast.Expr{Kind: ast.ExprIdent, Sym: sv}
						}
						for _, rem := range body.Assigns[i+1:] {
							rem.Value = peReplaceVarSlotReads(rem.Value, a.Var, slotRep)
							newAssigns = append(newAssigns, rem)
						}
						newRes := peReplaceVarSlotReads(body.Result, a.Var, slotRep)
						return ast.Body{Temps: newTemps, Assigns: newAssigns, Result: newRes}, true
					}
				}
			}

			// 2. Pair destructuring narrowing on `v = select(c, (t0, t1...), (f0, f1...)); (ln, rn) = v`:
			if tArm.Kind == ast.ExprTuple && fArm.Kind == ast.ExprTuple && len(tArm.Tuple) >= 2 && len(tArm.Tuple) == len(fArm.Tuple) {
				if peCountVarUsesInTail(body.Assigns[i+1:], body.Result, a.Var) == 1 {
					for j := i + 1; j < len(body.Assigns); j++ {
						aj := body.Assigns[j]
						if len(aj.TuplePat) == 2 && aj.Value.Kind == ast.ExprIdent && !aj.Value.IsConst && aj.Value.Sym == a.Var {
							lUses := peCountVarUsesInTail(body.Assigns[j+1:], body.Result, aj.TuplePat[0])
							rUses := peCountVarUsesInTail(body.Assigns[j+1:], body.Result, aj.TuplePat[1])
							if (lUses > 0) != (rUses > 0) {
								keepLeft := lUses > 0
								keptVar := aj.TuplePat[0]
								if !keepLeft {
									keptVar = aj.TuplePat[1]
								}
								selE := a.Value
								selE.Args = []ast.Expr{peProjectPairArmExpr(tArm, keepLeft), peProjectPairArmExpr(fArm, keepLeft)}
								var newAssigns []ast.AssignStmt
								newAssigns = append(newAssigns, body.Assigns[:i]...)
								newAssigns = append(newAssigns, body.Assigns[i+1:j]...)
								newAssigns = append(newAssigns, ast.AssignStmt{Var: keptVar, Value: selE})
								newAssigns = append(newAssigns, body.Assigns[j+1:]...)
								return ast.Body{Temps: body.Temps, Assigns: newAssigns, Result: body.Result}, true
							}
							break
						}
					}
				}
			}
		}

		if op == ast.OpIf {
			tBlk, fBlk := a.Value.Args[0], a.Value.Args[1]
			if tBlk.Kind != ast.ExprBlock || fBlk.Kind != ast.ExprBlock || tBlk.BlockBody == nil || fBlk.BlockBody == nil || len(tBlk.BlockPars) != 0 || len(fBlk.BlockPars) != 0 {
				continue
			}
			// 1. Single-slot nominal `case class` projection narrowing on `if (c) { ... Shape(...) } else { ... Shape(...) }`:
			shName, slots, okT := peExtractShapeCtorSlots(tBlk.BlockBody.Result)
			shNameF, slotsF, okF := peExtractShapeCtorSlots(fBlk.BlockBody.Result)
			if (okT || okF) && (!okT || !okF || (shName == shNameF && len(slots) == len(slotsF))) {
				if !okT {
					slots = slotsF
				}
				slotIdx := make(map[string]int, len(slots))
				for si, sn := range slots {
					slotIdx[sn] = si
				}
				totalUses, allSlotReads, readMask := peScanVarSlotReads(body.Assigns[i+1:], body.Result, a.Var, slotIdx)
				if totalUses > 0 && allSlotReads {
					var readSlots []string
					for si, sn := range slots {
						if readMask[si] {
							readSlots = append(readSlots, sn)
						}
					}
					if len(readSlots) == 1 {
						sn := readSlots[0]
						tb := tBlk.BlockBody.Clone()
						tb.Result = peProjectShapeSlotExpr(tb.Result, sn)
						tb = pePruneBodyWithAlloc(tb, nextID, usedIDs)
						fb := fBlk.BlockBody.Clone()
						fb.Result = peProjectShapeSlotExpr(fb.Result, sn)
						fb = pePruneBodyWithAlloc(fb, nextID, usedIDs)
						ifE := a.Value
						nt, nf := tBlk, fBlk
						nt.BlockBody = &tb
						nf.BlockBody = &fb
						ifE.Args = []ast.Expr{nt, nf}
						slotRep := map[string]ast.Expr{sn: {Kind: ast.ExprIdent, Sym: a.Var}}
						newAssigns := make([]ast.AssignStmt, len(body.Assigns))
						copy(newAssigns, body.Assigns)
						newAssigns[i] = ast.AssignStmt{Var: a.Var, Value: ifE}
						for k := i + 1; k < len(newAssigns); k++ {
							newAssigns[k].Value = peReplaceVarSlotReads(newAssigns[k].Value, a.Var, slotRep)
						}
						newRes := peReplaceVarSlotReads(body.Result, a.Var, slotRep)
						return ast.Body{Temps: body.Temps, Assigns: newAssigns, Result: newRes}, true
					}
				}
			}

			// 2. Pair destructuring narrowing on `v = if (c) { ... (t0, t1...) } else { ... (f0, f1...) }; (ln, rn) = v`:
			tRes, fRes := tBlk.BlockBody.Result, fBlk.BlockBody.Result
			if tRes.Kind == ast.ExprTuple && fRes.Kind == ast.ExprTuple && len(tRes.Tuple) >= 2 && len(tRes.Tuple) == len(fRes.Tuple) {
				if peCountVarUsesInTail(body.Assigns[i+1:], body.Result, a.Var) == 1 {
					for j := i + 1; j < len(body.Assigns); j++ {
						aj := body.Assigns[j]
						if len(aj.TuplePat) == 2 && aj.Value.Kind == ast.ExprIdent && !aj.Value.IsConst && aj.Value.Sym == a.Var {
							lUses := peCountVarUsesInTail(body.Assigns[j+1:], body.Result, aj.TuplePat[0])
							rUses := peCountVarUsesInTail(body.Assigns[j+1:], body.Result, aj.TuplePat[1])
							if (lUses > 0) != (rUses > 0) {
								keepLeft := lUses > 0
								keptVar := aj.TuplePat[0]
								if !keepLeft {
									keptVar = aj.TuplePat[1]
								}
								tb := tBlk.BlockBody.Clone()
								tb.Result = peProjectPairArmExpr(tb.Result, keepLeft)
								tb = pePruneBodyWithAlloc(tb, nextID, usedIDs)
								fb := fBlk.BlockBody.Clone()
								fb.Result = peProjectPairArmExpr(fb.Result, keepLeft)
								fb = pePruneBodyWithAlloc(fb, nextID, usedIDs)
								ifE := a.Value
								nt, nf := tBlk, fBlk
								nt.BlockBody = &tb
								nf.BlockBody = &fb
								ifE.Args = []ast.Expr{nt, nf}
								var newAssigns []ast.AssignStmt
								newAssigns = append(newAssigns, body.Assigns[:i]...)
								newAssigns = append(newAssigns, body.Assigns[i+1:j]...)
								newAssigns = append(newAssigns, ast.AssignStmt{Var: keptVar, Value: ifE})
								newAssigns = append(newAssigns, body.Assigns[j+1:]...)
								return ast.Body{Temps: body.Temps, Assigns: newAssigns, Result: body.Result}, true
							}
							break
						}
					}
				}
			}
		}
	}
	return body, false
}

func peIsInlineableSingleUseExpr(e ast.Expr, usedAsSlotRecv bool) bool {
	if isPEAtomicBindExpr(e) {
		return true
	}
	switch e.Kind {
	case ast.ExprTuple:
		return !usedAsSlotRecv
	case ast.ExprSend:
		if e.SendKind == ast.SendShapeCtor {
			return !usedAsSlotRecv
		}
		if e.SendKind != ast.SendValue {
			return false
		}
		op := e.EffectiveOp()
		if op == ast.OpNone && len(e.Args) == 0 && e.Selector != "" {
			return true
		}
		if !isPEPureCSEPrimOp(op) {
			return false
		}
		if (op == ast.OpAt || op == ast.OpSelect) && usedAsSlotRecv {
			return false
		}
		return true
	}
	return false
}

func peSubstTopLevelNoBlocks(e ast.Expr, subst map[string]ast.Expr) ast.Expr {
	if len(subst) == 0 {
		return e
	}
	switch e.Kind {
	case ast.ExprIdent:
		if !e.IsConst {
			if rep, ok := subst[e.Sym]; ok {
				return rep
			}
		}
		return e
	case ast.ExprTuple:
		els := make([]ast.Expr, len(e.Tuple))
		for i, el := range e.Tuple {
			els[i] = peSubstTopLevelNoBlocks(el, subst)
		}
		e.Tuple = els
		return e
	case ast.ExprBlock:
		return e
	case ast.ExprSend:
		if e.SendKind == ast.SendValue && e.Receiver != nil {
			nr := peSubstTopLevelNoBlocks(*e.Receiver, subst)
			e.Receiver = &nr
		}
		if len(e.Args) > 0 {
			args := make([]ast.Expr, len(e.Args))
			for i, arg := range e.Args {
				args[i] = peSubstTopLevelNoBlocks(arg, subst)
			}
			e.Args = args
		}
		return e
	}
	return e
}

// peCompactSingleUsePureTemps folds single-use top-level pure scalar temporaries back into
// their sole top-level use site while retaining all multi-use CSE-shared temporaries and
// all temporaries referenced inside nested blocks (`OpIf`, `OpMap`, `OpFoldLeft`, `OpScan`, `OpSolves`).
func peCompactSingleUsePureTemps(body ast.Body) ast.Body {
	if len(body.Assigns) == 0 {
		return body
	}
	topUses := make(map[string]int, len(body.Temps))
	nestedUses := make(map[string]int, len(body.Temps))
	tuplePatRHS := make(map[string]bool)
	slotRecv := make(map[string]bool)

	var countExpr func(e ast.Expr, inBlock bool, shadowed map[string]bool)
	countExpr = func(e ast.Expr, inBlock bool, shadowed map[string]bool) {
		switch e.Kind {
		case ast.ExprIdent:
			if !e.IsConst && !shadowed[e.Sym] {
				if inBlock {
					nestedUses[e.Sym]++
				} else {
					topUses[e.Sym]++
				}
			}
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				countExpr(el, inBlock, shadowed)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				inner := make(map[string]bool, len(shadowed)+len(e.BlockPars)+len(e.BlockBody.Temps))
				for k, v := range shadowed {
					inner[k] = v
				}
				for _, bp := range e.BlockPars {
					inner[bp] = true
				}
				for _, t := range e.BlockBody.Temps {
					inner[t] = true
				}
				for _, a := range e.BlockBody.Assigns {
					countExpr(a.Value, true, inner)
				}
				countExpr(e.BlockBody.Result, true, inner)
			}
		case ast.ExprSend:
			if !inBlock && e.SendKind == ast.SendValue && e.Receiver != nil &&
				e.Receiver.Kind == ast.ExprIdent && !e.Receiver.IsConst &&
				e.EffectiveOp() == ast.OpNone && len(e.Args) == 0 && e.Selector != "" {
				slotRecv[e.Receiver.Sym] = true
			}
			if e.SendKind == ast.SendValue && e.Receiver != nil {
				countExpr(*e.Receiver, inBlock, shadowed)
			}
			for _, arg := range e.Args {
				countExpr(arg, inBlock, shadowed)
			}
		}
	}

	for _, a := range body.Assigns {
		if len(a.TuplePat) > 0 && a.Value.Kind == ast.ExprIdent && !a.Value.IsConst {
			tuplePatRHS[a.Value.Sym] = true
		}
		countExpr(a.Value, false, nil)
	}
	countExpr(body.Result, false, nil)

	subst := make(map[string]ast.Expr)
	keptAssigns := make([]ast.AssignStmt, 0, len(body.Assigns))
	keptTemp := make(map[string]bool, len(body.Temps))

	for _, a := range body.Assigns {
		a.Value = peSubstTopLevelNoBlocks(a.Value, subst)
		if a.Var != "" && topUses[a.Var] == 1 && nestedUses[a.Var] == 0 && !tuplePatRHS[a.Var] &&
			peIsInlineableSingleUseExpr(a.Value, slotRecv[a.Var]) {
			subst[a.Var] = a.Value
			continue
		}
		if a.Var != "" {
			keptTemp[a.Var] = true
		} else {
			for _, tp := range a.TuplePat {
				if tp != "_" {
					keptTemp[tp] = true
				}
			}
		}
		keptAssigns = append(keptAssigns, a)
	}
	if len(subst) == 0 {
		return body
	}
	newRes := peSubstTopLevelNoBlocks(body.Result, subst)
	var keptTemps []string
	if len(keptAssigns) > 0 {
		keptTemps = make([]string, 0, len(body.Temps))
		for _, t := range body.Temps {
			if keptTemp[t] {
				keptTemps = append(keptTemps, t)
			}
		}
	}
	return ast.Body{
		Temps:   keptTemps,
		Assigns: keptAssigns,
		Result:  newRes,
	}
}

func pePruneBodyWithAlloc(body ast.Body, nextID *int, usedIDs map[string]bool) ast.Body {
	for {
		var dceChanged, narrowChanged bool
		body, dceChanged = peBackwardDCE(body)
		body, narrowChanged = peNarrowCompositeProjections(body, nextID, usedIDs)
		if !dceChanged && !narrowChanged {
			break
		}
	}
	return peCompactSingleUsePureTemps(body)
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
// `Known(bool)` conditional specialization, `Known` constant-table extraction,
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
	// Shallow-copy the Corpus header and Consts slice: PartialEvalBody only ever
	// appends hoisted inline const arrays to outC.Consts and never mutates Shapes,
	// Methods, or Kernels. Avoiding a full AST deep-clone eliminates an O(N*M)
	// bottleneck when PartialEvalBody is called per host/closure statement.
	cCopy := *corpus
	cCopy.Consts = append([]ast.ConstDecl(nil), corpus.Consts...)
	outC := &cCopy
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
		pv := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: p}, paramShapes[i])
		if opts.UnrollDynamicFixedArrays {
			pv = pe.populateDynamicFixedArrayElems(pv)
		}
		env.vars[p] = pv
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
	if opts.ReturnShape != nil {
		resVal, err = pe.specializeValToReturnShape(rootB, resVal, *opts.ReturnShape)
		if err != nil {
			return nil, err
		}
	}
	if err := peCheckScalaLitRangeTree(pe.dialect(), resVal); err != nil {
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

func pePropagateScalaLitRange(out peVal, srcs ...peVal) peVal {
	if out.shape.Kind != KindFloatLit {
		return out
	}
	for _, s := range srcs {
		if s.shape.Kind == KindFloatLit {
			if s.hasOutOfDF64Lit && !out.hasOutOfDF64Lit {
				out.hasOutOfDF64Lit = true
				out.outOfDF64Lit = s.outOfDF64Lit
			}
			if s.hasOutOfF32Lit && !out.hasOutOfF32Lit {
				out.hasOutOfF32Lit = true
				out.outOfF32Lit = s.outOfF32Lit
			}
		}
	}
	return out
}

func peCheckScalaLitRange(dialect ast.SyntaxDialect, v peVal, targetKind Kind) error {
	if dialect != ast.DialectScala || v.shape.Kind != KindFloatLit {
		return nil
	}
	switch targetKind {
	case KindFloat64:
		if v.hasOutOfDF64Lit {
			return fmt.Errorf("float literal %g specialized to F64 is outside df64 safe literal range [1e-28, 1e35] (§2.2); decompose as a product of in-range literals", v.outOfDF64Lit)
		}
	case KindFloat:
		if v.hasOutOfF32Lit {
			return fmt.Errorf("float literal %g specialized to F32 is outside IEEE binary32 normal range [1.18e-38, 3.40e38] (§2.2)", v.outOfF32Lit)
		}
	}
	return nil
}

func peCheckScalaLitRangeTreeForKind(dialect ast.SyntaxDialect, v peVal, targetKind Kind) error {
	if dialect != ast.DialectScala {
		return nil
	}
	switch v.shape.Kind {
	case KindFloatLit:
		return peCheckScalaLitRange(dialect, v, targetKind)
	case KindPair:
		if v.left != nil {
			if err := peCheckScalaLitRangeTreeForKind(dialect, *v.left, targetKind); err != nil {
				return err
			}
		}
		if v.right != nil {
			return peCheckScalaLitRangeTreeForKind(dialect, *v.right, targetKind)
		}
	case KindShape:
		for _, fv := range v.fields {
			if err := peCheckScalaLitRangeTreeForKind(dialect, fv, targetKind); err != nil {
				return err
			}
		}
	case KindArray:
		for _, ev := range v.knownElems {
			if err := peCheckScalaLitRangeTreeForKind(dialect, ev, targetKind); err != nil {
				return err
			}
		}
	}
	return nil
}

func peCheckScalaLitRangeTree(dialect ast.SyntaxDialect, v peVal) error {
	return peCheckScalaLitRangeTreeForKind(dialect, v, KindFloat)
}

func specializeShapeFloatLitsToKind(s Shape, fk Kind) Shape {
	if fk == KindFloat64 {
		return promoteFloatLitsToF64Shape(s)
	}
	return DefaultConcreteShape(s)
}

func (pe *partialEvaluator) makePolymorphicCompositeVal(
	sh Shape,
	checkRange func(fk Kind) error,
	emitAtKind func(cb *peBuilder, fk Kind, allowLazyFault bool) (ast.Expr, error),
) peVal {
	cache32 := map[*peBuilder]ast.Expr{}
	cache64 := map[*peBuilder]ast.Expr{}
	getBase := func(cb *peBuilder, fk Kind, allowLazyFault bool) (ast.Expr, error) {
		if checkRange != nil {
			if err := checkRange(fk); err != nil {
				return ast.Expr{}, err
			}
		}
		cache := cache32
		if fk == KindFloat64 {
			cache = cache64
		}
		if e, ok := cache[cb]; ok {
			return e, nil
		}
		raw, err := emitAtKind(cb, fk, allowLazyFault)
		if err != nil {
			return ast.Expr{}, err
		}
		bound := cb.bind("poly", raw)
		cache[cb] = bound
		return bound, nil
	}

	var buildNode func(curSh Shape, proj func(cb *peBuilder, base ast.Expr) ast.Expr) peVal
	buildNode = func(curSh Shape, proj func(cb *peBuilder, base ast.Expr) ast.Expr) peVal {
		mkLazy := func() func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
			return func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
				base, err := getBase(tb, KindFloat, allowLazyFault)
				if err != nil {
					return ast.Expr{}, err
				}
				return proj(tb, base), nil
			}
		}
		mkCoerce := func(nodeSh Shape) func(cb *peBuilder, target Shape) (peVal, bool, error) {
			return func(cb *peBuilder, target Shape) (peVal, bool, error) {
				if shapeHasFloatLit(target) {
					return peVal{}, false, nil
				}
				fk := KindFloat
				if peShapeHasFloat64(target) {
					fk = KindFloat64
				}
				wantSh := specializeShapeFloatLitsToKind(nodeSh, fk)
				if !wantSh.Equal(target) {
					return peVal{}, false, nil
				}
				base, err := getBase(cb, fk, false)
				if err != nil {
					return peVal{}, true, err
				}
				return peDynamicFromExpr(cb, proj(cb, base), target), true, nil
			}
		}

		switch curSh.Kind {
		case KindFloatLit:
			return peVal{
				shape:        curSh,
				lazyExpr:     mkLazy(),
				polyCoerceFn: mkCoerce(curSh),
			}
		case KindShape:
			fields := make([]peVal, len(curSh.SlotShapes))
			for i, sl := range curSh.SlotShapes {
				sn := curSh.SlotNames[i]
				fields[i] = buildNode(sl, func(cb *peBuilder, base ast.Expr) ast.Expr {
					return astSlotRead(base, sn)
				})
			}
			return peVal{
				shape:        curSh,
				fields:       fields,
				lazyExpr:     mkLazy(),
				polyCoerceFn: mkCoerce(curSh),
			}
		case KindPair:
			type lrPair struct{ l, r ast.Expr }
			splitCache := map[*peBuilder]map[string]lrPair{}
			getSplit := func(cb *peBuilder, base ast.Expr) lrPair {
				m := splitCache[cb]
				if m == nil {
					m = map[string]lrPair{}
					splitCache[cb] = m
				}
				key := base.Sym
				if key != "" {
					if p, ok := m[key]; ok {
						return p
					}
				}
				ln, rn := cb.freshName("pl"), cb.freshName("pr")
				cb.temps = append(cb.temps, ln, rn)
				cb.assigns = append(cb.assigns, ast.AssignStmt{TuplePat: []string{ln, rn}, Value: base})
				p := lrPair{l: astIdent(ln), r: astIdent(rn)}
				if key != "" {
					m[key] = p
				}
				return p
			}
			lVal := buildNode(*curSh.Left, func(cb *peBuilder, base ast.Expr) ast.Expr {
				return getSplit(cb, base).l
			})
			rVal := buildNode(*curSh.Right, func(cb *peBuilder, base ast.Expr) ast.Expr {
				return getSplit(cb, base).r
			})
			return peVal{
				shape:        curSh,
				left:         &lVal,
				right:        &rVal,
				lazyExpr:     mkLazy(),
				polyCoerceFn: mkCoerce(curSh),
			}
		default:
			return peVal{
				shape:    curSh,
				lazyExpr: mkLazy(),
			}
		}
	}

	return buildNode(sh, func(_ *peBuilder, base ast.Expr) ast.Expr { return base })
}

func (pe *partialEvaluator) wrapPolyUnaryFloat(op ast.PrimOp, recv peVal) peVal {
	origRecv := recv
	return pePropagateScalaLitRange(peVal{
		shape: ScalarShape(KindFloatLit),
		lazyExpr: func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
			c32, err := pe.coerceValToShape(tb, origRecv, ScalarShape(KindFloat))
			if err != nil {
				return ast.Expr{}, err
			}
			re32, err := pe.valToExpr(tb, c32, allowLazyFault)
			if err != nil {
				return ast.Expr{}, err
			}
			return pe.prim(op, re32), nil
		},
		polyCoerceFn: func(cb *peBuilder, target Shape) (peVal, bool, error) {
			if !IsFloatKind(target.Kind) || target.Kind == KindFloatLit {
				return peVal{}, false, nil
			}
			cT, err := pe.coerceValToShape(cb, origRecv, ScalarShape(target.Kind))
			if err != nil {
				return peVal{}, true, err
			}
			reT, err := pe.valToExpr(cb, cT, false)
			if err != nil {
				return peVal{}, true, err
			}
			return peDynamicFromExpr(cb, pe.prim(op, reT), ScalarShape(target.Kind)), true, nil
		},
	}, origRecv)
}

func (pe *partialEvaluator) wrapPolyBinaryFloat(op ast.PrimOp, lhs, rhs peVal) peVal {
	origL, origR := lhs, rhs
	return pePropagateScalaLitRange(peVal{
		shape: ScalarShape(KindFloatLit),
		lazyExpr: func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
			cL, err := pe.coerceValToShape(tb, origL, ScalarShape(KindFloat))
			if err != nil {
				return ast.Expr{}, err
			}
			cR, err := pe.coerceValToShape(tb, origR, ScalarShape(KindFloat))
			if err != nil {
				return ast.Expr{}, err
			}
			le, err := pe.valToExpr(tb, cL, allowLazyFault)
			if err != nil {
				return ast.Expr{}, err
			}
			re, err := pe.valToExpr(tb, cR, allowLazyFault)
			if err != nil {
				return ast.Expr{}, err
			}
			return pe.prim(op, le, re), nil
		},
		polyCoerceFn: func(cb *peBuilder, target Shape) (peVal, bool, error) {
			if !IsFloatKind(target.Kind) || target.Kind == KindFloatLit {
				return peVal{}, false, nil
			}
			cL, err := pe.coerceValToShape(cb, origL, ScalarShape(target.Kind))
			if err != nil {
				return peVal{}, true, err
			}
			cR, err := pe.coerceValToShape(cb, origR, ScalarShape(target.Kind))
			if err != nil {
				return peVal{}, true, err
			}
			le, err := pe.valToExpr(cb, cL, false)
			if err != nil {
				return peVal{}, true, err
			}
			re, err := pe.valToExpr(cb, cR, false)
			if err != nil {
				return peVal{}, true, err
			}
			return peDynamicFromExpr(cb, pe.prim(op, le, re), ScalarShape(target.Kind)), true, nil
		},
	}, origL, origR)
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

// peAttachLazyExprToFaultVal attaches a memoized residual AST builder `buildWhole` to `v` AND recursively
// attaches projected residual AST builders to all `KindPair` / `KindShape` / `KindArray` descendants so
// both whole-value emission (`valToExpr`) and destructuring / slot projection (`{ a. b } := v`, `v slot`)
// preserve the exact original faulting subexpression inside lazy runtime branch arms.
func peAttachLazyExprToFaultVal(v peVal, buildWhole func(*peBuilder) (ast.Expr, error)) peVal {
	if buildWhole == nil {
		return v
	}
	isComposite := v.shape.Kind == KindPair || v.shape.Kind == KindShape || v.shape.Kind == KindArray
	exprCache := map[*peBuilder]ast.Expr{}
	memoExpr := func(fb *peBuilder) (ast.Expr, error) {
		if e, ok := exprCache[fb]; ok {
			return e, nil
		}
		raw, err := buildWhole(fb)
		if err != nil {
			return ast.Expr{}, err
		}
		if isComposite && raw.Kind != ast.ExprIdent && raw.Kind != ast.ExprSelf {
			raw = fb.bind("flt", raw)
		}
		exprCache[fb] = raw
		return raw, nil
	}
	v.faultLazyExpr = memoExpr
	switch v.shape.Kind {
	case KindPair:
		if v.left != nil && v.right != nil {
			unpackCache := map[*peBuilder][2]ast.Expr{}
			memoUnpack := func(fb *peBuilder) (ast.Expr, ast.Expr, error) {
				if p, ok := unpackCache[fb]; ok {
					return p[0], p[1], nil
				}
				be, err := memoExpr(fb)
				if err != nil {
					return ast.Expr{}, ast.Expr{}, err
				}
				ln, rn := fb.freshName("fl"), fb.freshName("fr")
				fb.temps = append(fb.temps, ln, rn)
				fb.assigns = append(fb.assigns, ast.AssignStmt{TuplePat: []string{ln, rn}, Value: be})
				pair := [2]ast.Expr{{Kind: ast.ExprIdent, Sym: ln}, {Kind: ast.ExprIdent, Sym: rn}}
				unpackCache[fb] = pair
				return pair[0], pair[1], nil
			}
			l := peAttachLazyExprToFaultVal(*v.left, func(fb *peBuilder) (ast.Expr, error) {
				le, _, err := memoUnpack(fb)
				return le, err
			})
			r := peAttachLazyExprToFaultVal(*v.right, func(fb *peBuilder) (ast.Expr, error) {
				_, re, err := memoUnpack(fb)
				return re, err
			})
			v.left = &l
			v.right = &r
		}
	case KindShape:
		if len(v.fields) == len(v.shape.SlotNames) {
			fields := make([]peVal, len(v.fields))
			for i := range v.fields {
				sn := v.shape.SlotNames[i]
				fields[i] = peAttachLazyExprToFaultVal(v.fields[i], func(fb *peBuilder) (ast.Expr, error) {
					be, err := memoExpr(fb)
					if err != nil {
						return ast.Expr{}, err
					}
					return astSlotRead(be, sn), nil
				})
			}
			v.fields = fields
		}
	case KindArray:
		if len(v.knownElems) > 0 {
			elems := make([]peVal, len(v.knownElems))
			for i := range v.knownElems {
				idx := i
				elems[i] = peAttachLazyExprToFaultVal(v.knownElems[i], func(fb *peBuilder) (ast.Expr, error) {
					be, err := memoExpr(fb)
					if err != nil {
						return ast.Expr{}, err
					}
					return astPrim(ast.OpAt, be, astInt(idx)), nil
				})
			}
			v.knownElems = elems
		}
	}
	return v
}

func firstFaultScalarLeaf(v peVal) (peVal, bool) {
	switch v.shape.Kind {
	case KindInt, KindBool, KindFloat, KindFloat64, KindFloatLit:
		if v.fault != FaultNone {
			return v, true
		}
	case KindPair:
		if v.left != nil {
			if lf, ok := firstFaultScalarLeaf(*v.left); ok {
				return lf, true
			}
		}
		if v.right != nil {
			if rf, ok := firstFaultScalarLeaf(*v.right); ok {
				return rf, true
			}
		}
	case KindShape:
		for _, fv := range v.fields {
			if lf, ok := firstFaultScalarLeaf(fv); ok {
				return lf, true
			}
		}
	case KindArray:
		for _, el := range v.knownElems {
			if lf, ok := firstFaultScalarLeaf(el); ok {
				return lf, true
			}
		}
	}
	return peVal{}, false
}

func peProjectFirstScalarExpr(fb *peBuilder, expr ast.Expr, sh Shape) (ast.Expr, bool) {
	switch sh.Kind {
	case KindInt, KindBool, KindFloat, KindFloat64, KindFloatLit:
		return expr, true
	case KindPair:
		bound := expr
		if bound.Kind != ast.ExprIdent && bound.Kind != ast.ExprSelf {
			bound = fb.bind("fp", bound)
		}
		ln, rn := fb.freshName("fpl"), fb.freshName("fpr")
		fb.temps = append(fb.temps, ln, rn)
		fb.assigns = append(fb.assigns, ast.AssignStmt{TuplePat: []string{ln, rn}, Value: bound})
		if le, ok := peProjectFirstScalarExpr(fb, ast.Expr{Kind: ast.ExprIdent, Sym: ln}, *sh.Left); ok {
			return le, true
		}
		return peProjectFirstScalarExpr(fb, ast.Expr{Kind: ast.ExprIdent, Sym: rn}, *sh.Right)
	case KindShape:
		bound := expr
		if bound.Kind != ast.ExprIdent && bound.Kind != ast.ExprSelf {
			bound = fb.bind("fs", bound)
		}
		for i, sl := range sh.SlotShapes {
			if fe, ok := peProjectFirstScalarExpr(fb, astSlotRead(bound, sh.SlotNames[i]), sl); ok {
				return fe, true
			}
		}
	case KindArray:
		return peProjectFirstScalarExpr(fb, astPrim(ast.OpAt, expr, astInt(0)), *sh.Elem)
	}
	return ast.Expr{}, false
}

func peShapeHasFloat64(s Shape) bool {
	switch s.Kind {
	case KindFloat64:
		return true
	case KindPair:
		return peShapeHasFloat64(*s.Left) || peShapeHasFloat64(*s.Right)
	case KindShape:
		for _, sl := range s.SlotShapes {
			if peShapeHasFloat64(sl) {
				return true
			}
		}
	case KindArray:
		return s.Elem != nil && peShapeHasFloat64(*s.Elem)
	}
	return false
}

func peShapesCompatibleAccStep(prev, nextUnified Shape) bool {
	if prev.Equal(nextUnified) {
		return true
	}
	if prev.Kind == KindFloatLit && IsFloatKind(nextUnified.Kind) {
		return true
	}
	if prev.Kind != nextUnified.Kind {
		return false
	}
	switch prev.Kind {
	case KindPair:
		return peShapesCompatibleAccStep(*prev.Left, *nextUnified.Left) && peShapesCompatibleAccStep(*prev.Right, *nextUnified.Right)
	case KindShape:
		if prev.ShapeName != nextUnified.ShapeName || len(prev.SlotShapes) != len(nextUnified.SlotShapes) {
			return false
		}
		for i := range prev.SlotShapes {
			if !peShapesCompatibleAccStep(prev.SlotShapes[i], nextUnified.SlotShapes[i]) {
				return false
			}
		}
		return true
	case KindArray:
		return prev.ArrayLen == nextUnified.ArrayLen && prev.DimSym == nextUnified.DimSym &&
			peShapesCompatibleAccStep(*prev.Elem, *nextUnified.Elem)
	}
	return false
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
	foldB.isFoldAttempt = true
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

func makeLazyArrayExpr(defB *peBuilder, hasFault bool, buildFn func(targetB *peBuilder, allowLazyFault bool) (ast.Expr, error)) func(*peBuilder, bool) (ast.Expr, error) {
	var shared *ast.Expr
	var perBuilder map[*peBuilder]ast.Expr
	return func(callB *peBuilder, allowLazyFault bool) (ast.Expr, error) {
		if !hasFault && shared != nil {
			return *shared, nil
		}
		if perBuilder != nil {
			if e, ok := perBuilder[callB]; ok {
				return e, nil
			}
		}
		targetB := callB
		useShared := false
		if !hasFault && defB != nil && !defB.finished && !defB.discarded {
			targetB = defB
			useShared = true
		}
		raw, err := buildFn(targetB, allowLazyFault)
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
			fields[i] = peMakeDynamicParam(astSlotRead(atomExpr, sn), sl)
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
		return peVal{shape: sh, hasExpr: true, expr: b.bindConcrete("v", e, sh)}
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
	case KindArray:
		if len(v.knownElems) > 0 && !v.hasExpr && !isDeeplyKnown(v) {
			elems := make([]peVal, len(v.knownElems))
			for i, el := range v.knownElems {
				elems[i] = peBindDynamicLeaves(b, el)
			}
			cp := v
			cp.knownElems = elems
			cp.lazyExpr = nil
			return cp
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

func (pe *partialEvaluator) materializePullTreeIfNeeded(b *peBuilder, v peVal) (peVal, error) {
	if v.pull != nil {
		return pe.materializePullIfNeeded(b, v)
	}
	switch v.shape.Kind {
	case KindPair:
		if v.left != nil && v.right != nil {
			l, err := pe.materializePullTreeIfNeeded(b, *v.left)
			if err != nil {
				return peVal{}, err
			}
			r, err := pe.materializePullTreeIfNeeded(b, *v.right)
			if err != nil {
				return peVal{}, err
			}
			return peVal{shape: v.shape, left: &l, right: &r}, nil
		}
	case KindShape:
		if len(v.fields) == len(v.shape.SlotShapes) {
			anyChanged := false
			fields := make([]peVal, len(v.fields))
			for i, fv := range v.fields {
				mf, err := pe.materializePullTreeIfNeeded(b, fv)
				if err != nil {
					return peVal{}, err
				}
				if fv.pull != nil || (!fv.hasExpr && mf.hasExpr) {
					anyChanged = true
				}
				fields[i] = mf
			}
			out := peVal{shape: v.shape, fields: fields}
			if !anyChanged && v.hasExpr {
				out.hasExpr = true
				out.expr = v.expr
			}
			return out, nil
		}
	case KindArray:
		if len(v.knownElems) > 0 && !v.hasExpr && !isDeeplyKnown(v) {
			anyChanged := false
			elems := make([]peVal, len(v.knownElems))
			for i, el := range v.knownElems {
				mel, err := pe.materializePullTreeIfNeeded(b, el)
				if err != nil {
					return peVal{}, err
				}
				if el.pull != nil || (!el.hasExpr && mel.hasExpr) {
					anyChanged = true
				}
				elems[i] = mel
			}
			if anyChanged {
				cp := v
				cp.knownElems = elems
				cp.lazyExpr = nil
				return cp, nil
			}
		}
	}
	return v, nil
}

func (pe *partialEvaluator) probePullElementFaults(pv *pePullView) (FaultMask, string, error) {
	if pe.disableKnownFold {
		return FaultNone, "", nil
	}
	stepOps, _ := pe.estimateBodyOpsAndInnerTrip(pv.q.quotBody, 0)
	if len(pv.elems)*stepOps > MaxUnrollExpandedOps {
		return FaultNone, "", nil
	}
	savedSteps := pe.steps
	savedNextID := pe.nextVarID
	defer func() {
		pe.steps = savedSteps
		pe.nextVarID = savedNextID
	}()
	for idx := range pv.elems {
		scratchB := newPEBuilder(&pe.nextVarID, pe.usedNames)
		var elOut peVal
		var err error
		if pv.kind == pePullZip {
			elOut, err = pe.execQuot(scratchB, pv.q, []peVal{pv.elems[idx], pv.elemsB[idx]}, ast.OpWithMap.Format(pe.dialect()))
		} else {
			elOut, err = pe.execQuot(scratchB, pv.q, []peVal{pv.elems[idx]}, ast.OpMap.Format(pe.dialect()))
		}
		scratchB.discarded = true
		if err != nil {
			if errors.Is(err, errPEFoldBudgetExceeded) {
				return FaultNone, "", nil
			}
			return FaultNone, "", err
		}
		if fm, fmsg := firstFaultInVal(elOut); fm != FaultNone {
			return fm, fmsg, nil
		}
	}
	return FaultNone, "", nil
}

func peHasIntPromotedLeaf(v peVal) bool {
	if v.intPromoted {
		return true
	}
	if v.left != nil && peHasIntPromotedLeaf(*v.left) {
		return true
	}
	if v.right != nil && peHasIntPromotedLeaf(*v.right) {
		return true
	}
	for _, fv := range v.fields {
		if peHasIntPromotedLeaf(fv) {
			return true
		}
	}
	return false
}

func peMapOutElemShape(v peVal) Shape {
	if peHasIntPromotedLeaf(v) {
		return DefaultConcreteShape(v.shape)
	}
	return v.shape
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
		buildMapLoop := func(tb *peBuilder, allowLazyFault bool) (peVal, FaultMask, string, error) {
			pName := tb.freshName("el")
			subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			pVal := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pName}, pv.elems[0].shape)
			savedTrip := pe.tripProduct
			pe.tripProduct = 1
			mapName := ast.OpMap.Format(pe.dialect())
			bodyOut, err := pe.execQuot(subB, pv.q, []peVal{pVal}, mapName)
			pe.tripProduct = savedTrip
			if err != nil {
				subB.discarded = true
				return peVal{}, FaultNone, "", err
			}
			if bodyOut.isQuot {
				subB.discarded = true
				return peVal{}, FaultNone, "", fmt.Errorf("%s: block cannot return a block closure", mapName)
			}
			outEl := peMapOutElemShape(bodyOut)
			outSh := ArrayShape(len(pv.elems), outEl)
			fm, fmsg := firstFaultInVal(srcVal)
			if fmBody, fmsgBody := firstFaultInVal(bodyOut); fmBody != FaultNone {
				fm |= fmBody
				if fmsg == "" {
					fmsg = fmsgBody
				}
			}
			if fm == FaultNone && !allowLazyFault {
				fmElem, fmsgElem, pErr := pe.probePullElementFaults(pv)
				if pErr != nil {
					subB.discarded = true
					return peVal{}, FaultNone, "", pErr
				}
				if fmElem != FaultNone {
					fm, fmsg = fmElem, fmsgElem
				}
			}
			if fm != FaultNone && !allowLazyFault {
				subB.discarded = true
				return peVal{shape: outSh}, fm, fmsg, nil
			}
			srcExpr, err := pe.valToExpr(tb, srcVal, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, FaultNone, "", err
			}
			bodyOut, err = pe.coerceValToShape(subB, bodyOut, outEl)
			if err != nil {
				subB.discarded = true
				return peVal{}, FaultNone, "", err
			}
			outExpr, err := pe.valToExpr(subB, bodyOut, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, FaultNone, "", err
			}
			arrExpr := tb.bind("arr", pe.prim(ast.OpMap, srcExpr,
				astBlock([]string{pName}, subB.finish(outExpr)),
			))
			return peVal{shape: outSh, hasExpr: true, expr: arrExpr}, FaultNone, "", nil
		}
		mv, fm, fmsg, err := buildMapLoop(b, false)
		if err != nil {
			return peVal{}, err
		}
		if fm != FaultNone {
			fv := peFaultWithShape(mv.shape, fm, fmsg)
			fv.faultLazyExpr = func(fb *peBuilder) (ast.Expr, error) {
				lv, _, _, lErr := buildMapLoop(fb, true)
				if lErr != nil {
					return ast.Expr{}, lErr
				}
				return lv.expr, nil
			}
			return fv, nil
		}
		return mv, nil

	case pePullZip:
		srcA := peVal{shape: ArrayShape(len(pv.elems), pv.elems[0].shape), knownElems: pv.elems}
		if pv.src != nil {
			srcA = *pv.src
		}
		srcB := peVal{shape: ArrayShape(len(pv.elemsB), pv.elemsB[0].shape), knownElems: pv.elemsB}
		if pv.srcB != nil {
			srcB = *pv.srcB
		}
		buildZipLoop := func(tb *peBuilder, allowLazyFault bool) (peVal, FaultMask, string, error) {
			pa, pb := tb.freshName("za"), tb.freshName("zb")
			subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			va := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pa}, pv.elems[0].shape)
			vb := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pb}, pv.elemsB[0].shape)
			savedTrip := pe.tripProduct
			pe.tripProduct = 1
			wmName := ast.OpWithMap.Format(pe.dialect())
			bodyOut, err := pe.execQuot(subB, pv.q, []peVal{va, vb}, wmName)
			pe.tripProduct = savedTrip
			if err != nil {
				subB.discarded = true
				return peVal{}, FaultNone, "", err
			}
			if bodyOut.isQuot {
				subB.discarded = true
				return peVal{}, FaultNone, "", fmt.Errorf("%s: block cannot return a block closure", wmName)
			}
			outEl := peMapOutElemShape(bodyOut)
			outSh := ArrayShape(len(pv.elems), outEl)
			fm, fmsg := firstFaultInVal(srcA)
			if fmB, fmsgB := firstFaultInVal(srcB); fmB != FaultNone {
				fm |= fmB
				if fmsg == "" {
					fmsg = fmsgB
				}
			}
			if fmBody, fmsgBody := firstFaultInVal(bodyOut); fmBody != FaultNone {
				fm |= fmBody
				if fmsg == "" {
					fmsg = fmsgBody
				}
			}
			if fm == FaultNone && !allowLazyFault {
				fmElem, fmsgElem, pErr := pe.probePullElementFaults(pv)
				if pErr != nil {
					subB.discarded = true
					return peVal{}, FaultNone, "", pErr
				}
				if fmElem != FaultNone {
					fm, fmsg = fmElem, fmsgElem
				}
			}
			if fm != FaultNone && !allowLazyFault {
				subB.discarded = true
				return peVal{shape: outSh}, fm, fmsg, nil
			}
			exprA, err := pe.valToExpr(tb, srcA, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, FaultNone, "", err
			}
			exprB, err := pe.valToExpr(tb, srcB, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, FaultNone, "", err
			}
			bodyOut, err = pe.coerceValToShape(subB, bodyOut, outEl)
			if err != nil {
				subB.discarded = true
				return peVal{}, FaultNone, "", err
			}
			outExpr, err := pe.valToExpr(subB, bodyOut, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, FaultNone, "", err
			}
			arrExpr := tb.bind("arr", pe.prim(ast.OpWithMap, exprA,
				exprB,
				astBlock([]string{pa, pb}, subB.finish(outExpr)),
			))
			return peVal{shape: outSh, hasExpr: true, expr: arrExpr}, FaultNone, "", nil
		}
		mv, fm, fmsg, err := buildZipLoop(b, false)
		if err != nil {
			return peVal{}, err
		}
		if fm != FaultNone {
			fv := peFaultWithShape(mv.shape, fm, fmsg)
			fv.faultLazyExpr = func(fb *peBuilder) (ast.Expr, error) {
				lv, _, _, lErr := buildZipLoop(fb, true)
				if lErr != nil {
					return ast.Expr{}, lErr
				}
				return lv.expr, nil
			}
			return fv, nil
		}
		return mv, nil
	}
	return v, nil
}

func (pe *partialEvaluator) dialect() ast.SyntaxDialect {
	return corpusDialect(pe.corpus)
}

func (pe *partialEvaluator) prim(op ast.PrimOp, recv ast.Expr, args ...ast.Expr) ast.Expr {
	return astPrimD(pe.dialect(), op, recv, args...)
}

func buildInRangeFloatExpr(dialect ast.SyntaxDialect, fk Kind, val float64, explicitF32Cast bool) ast.Expr {
	wrap := func(f float64) ast.Expr {
		lit := ast.Expr{Kind: ast.ExprFloat, FloatVal: f}
		if fk == KindFloat64 {
			return astPrimD(dialect, ast.OpToF64, lit)
		}
		if fk == KindFloat && explicitF32Cast {
			return astPrimD(dialect, ast.OpToF32, lit)
		}
		return lit
	}
	if math.IsNaN(val) || math.IsInf(val, 0) {
		return wrap(0.0)
	}
	if val == 0 {
		return wrap(val)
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
		cur = astPrimD(dialect, ast.OpMul, cur, wrap(fac))
	}
	return cur
}

func peFloatExpr(dialect ast.SyntaxDialect, fk Kind, val float64) ast.Expr {
	lit := ast.Expr{Kind: ast.ExprFloat, FloatVal: val, FloatFolded: fk == KindFloat || fk == KindFloat64}
	switch fk {
	case KindFloat64:
		return astPrimD(dialect, ast.OpToF64, lit)
	case KindFloat:
		return astPrimD(dialect, ast.OpToF32, lit)
	default:
		return lit
	}
}

func peLazyFaultTrapExpr(dialect ast.SyntaxDialect, sh Shape, fault FaultMask) ast.Expr {
	p := func(op ast.PrimOp, recv ast.Expr, args ...ast.Expr) ast.Expr {
		return astPrimD(dialect, op, recv, args...)
	}
	switch sh.Kind {
	case KindInt:
		if fault&FaultOOB != 0 {
			return p(ast.OpAt, p(ast.OpIota, astInt(1)), astInt(1))
		}
		if fault&FaultDomain != 0 {
			return p(ast.OpToI32, astFloat(1e20))
		}
		if fault&FaultNonFinite != 0 {
			return p(ast.OpToI32, p(ast.OpExp, astFloat(1000.0)))
		}
		return p(ast.OpDiv, astInt(1), astInt(0))
	case KindBool:
		if fault&FaultOOB != 0 {
			return p(ast.OpEq, p(ast.OpAt, p(ast.OpIota, astInt(1)), astInt(1)), astInt(0))
		}
		if fault&FaultDomain != 0 {
			return p(ast.OpEq, p(ast.OpToI32, astFloat(1e20)), astInt(0))
		}
		if fault&FaultNonFinite != 0 {
			return p(ast.OpEq, p(ast.OpToI32, p(ast.OpExp, astFloat(1000.0))), astInt(0))
		}
		return p(ast.OpEq, p(ast.OpDiv, astInt(1), astInt(0)), astInt(0))
	case KindFloat64:
		if fault&FaultOOB != 0 {
			return p(ast.OpToF64, p(ast.OpAt, p(ast.OpIota, astInt(1)), astInt(1)))
		}
		if fault&FaultDomain != 0 {
			return p(ast.OpSqrt, p(ast.OpToF64, astFloat(-4.0)))
		}
		return p(ast.OpDiv, p(ast.OpToF64, astFloat(1.0)), p(ast.OpToF64, astFloat(0.0)))
	case KindFloat, KindFloatLit:
		if fault&FaultOOB != 0 {
			return p(ast.OpToF32, p(ast.OpAt, p(ast.OpIota, astInt(1)), astInt(1)))
		}
		if fault&FaultDomain != 0 {
			return p(ast.OpSqrt, astFloat(-4.0))
		}
		return p(ast.OpDiv, astFloat(1.0), astFloat(0.0))
	case KindPair:
		return astTuple2(peLazyFaultTrapExpr(dialect, *sh.Left, fault), peLazyFaultTrapExpr(dialect, *sh.Right, fault))
	case KindShape:
		fields := make([]ast.Expr, len(sh.SlotShapes))
		for i, sl := range sh.SlotShapes {
			fields[i] = peLazyFaultTrapExpr(dialect, sl, fault)
		}
		return astShapeCtor(sh, fields)
	case KindArray:
		el := peLazyFaultTrapExpr(dialect, *sh.Elem, fault)
		n := sh.ArrayLen
		if n <= 0 {
			n = 1
		}
		return p(ast.OpMap, p(ast.OpIota, astInt(n)),
			astBlock([]string{"pe_fi"}, ast.Body{Result: el}),
		)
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
		case KindFloat, KindFloatLit, KindFloat64:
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
	if fm, fmsg := firstFaultInVal(v); fm != FaultNone && (v.fault != FaultNone || v.faultLazyExpr != nil) {
		if allowLazyFault {
			if v.faultLazyExpr != nil {
				if fe, err := v.faultLazyExpr(b); err == nil {
					return fe, nil
				}
			}
			return peLazyFaultTrapExpr(pe.dialect(), DefaultConcreteShape(v.shape), fm), nil
		}
		return ast.Expr{}, &CompileTimeFaultError{Fault: fm, Msg: fmsg}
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
			chkKind := v.shape.Kind
			if chkKind == KindFloatLit {
				chkKind = KindFloat
			}
			if err := peCheckScalaLitRange(pe.dialect(), v, chkKind); err != nil {
				return ast.Expr{}, err
			}
			needDecomp := !pe.opts.HoistInlineConstArrays ||
				(v.shape.Kind == KindFloat64 && v.f64 != 0 && (math.Abs(v.f64) < 1e-28 || math.Abs(v.f64) > 1e35))
			if needDecomp {
				return buildInRangeFloatExpr(pe.dialect(), v.shape.Kind, v.f64, !pe.opts.HoistInlineConstArrays), nil
			}
			return peFloatExpr(pe.dialect(), v.shape.Kind, v.f64), nil
		}
		if v.intPromoted {
			return pe.prim(ast.OpToF32, v.expr), nil
		}
		if !v.hasExpr && v.lazyExpr != nil {
			return v.lazyExpr(b, allowLazyFault)
		}
		return v.expr, nil
	case KindPair:
		if v.shape.TupleArity >= 3 {
			elems := make([]ast.Expr, v.shape.TupleArity)
			cur := v
			for i := 0; i < v.shape.TupleArity-1; i++ {
				if cur.left == nil || cur.right == nil {
					if v.hasExpr {
						return v.expr, nil
					}
					return ast.Expr{}, fmt.Errorf("missing pair children in partial evaluator")
				}
				ee, err := pe.valToExpr(b, *cur.left, allowLazyFault)
				if err != nil {
					return ast.Expr{}, err
				}
				elems[i] = ee
				cur = *cur.right
			}
			lastE, err := pe.valToExpr(b, cur, allowLazyFault)
			if err != nil {
				return ast.Expr{}, err
			}
			elems[v.shape.TupleArity-1] = lastE
			return ast.Expr{Kind: ast.ExprTuple, Tuple: elems}, nil
		}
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
			return pe.prim(ast.OpIota, astInt(v.iotaLen)), nil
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
				return pe.prim(ast.OpIota, astInt(len(v.knownElems))), nil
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
						dummyExpr = pe.prim(ast.OpMap, pe.prim(ast.OpIota, astInt(len(v.knownElems))),
							astBlock([]string{"pe_ci"}, ast.Body{Result: el0Expr}),
						)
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
				if le, err := v.lazyExpr(b, allowLazyFault); err == nil {
					return le, nil
				}
			}
			// Reconstruct small constant/mixed register array in residual AST:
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
	if pe.dialect() == ast.DialectScala {
		return ast.MakeArrLit(elemExprs...), nil
	}
	idxParam := b.freshName("ci")
	idxIdent := ast.Expr{Kind: ast.ExprIdent, Sym: idxParam}
	cur := elemExprs[n-1]
	for i := n - 2; i >= 0; i-- {
		cond := pe.prim(ast.OpEq, idxIdent, astInt(i))
		if shapeHasArray(elSh) {
			cur = pe.prim(ast.OpIf, cond,
				astBlock(nil, ast.Body{Result: elemExprs[i]}),
				astBlock(nil, ast.Body{Result: cur}),
			)
		} else {
			cur = pe.prim(ast.OpSelect, cond, elemExprs[i], cur)
		}
	}
	return pe.prim(ast.OpMap, pe.prim(ast.OpIota, astInt(n)),
		astBlock([]string{idxParam}, ast.Body{Result: cur}),
	), nil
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
		savedDis, savedLimit, savedTrip := pe.disableKnownFold, pe.foldStepLimit, pe.tripProduct
		pe.disableKnownFold, pe.foldStepLimit, pe.tripProduct = false, 0, 1
		constB := newPEBuilder(&pe.nextVarID, pe.usedNames)
		v, err := pe.evalExpr(constB, cd.Value, &peEnv{vars: map[string]peVal{}})
		pe.disableKnownFold, pe.foldStepLimit, pe.tripProduct = savedDis, savedLimit, savedTrip
		if err != nil {
			return peVal{}, err
		}
		pe.constCache[name] = v
		return v, nil
	}
	savedOuterDis, savedOuterLimit, savedOuterTrip := pe.disableKnownFold, pe.foldStepLimit, pe.tripProduct
	pe.disableKnownFold, pe.foldStepLimit, pe.tripProduct = false, 0, 1
	v, okFold, err := pe.runPureKnownAttempt(func(foldB *peBuilder) (peVal, error) {
		return pe.evalExpr(foldB, cd.Value, &peEnv{vars: map[string]peVal{}})
	})
	pe.disableKnownFold, pe.foldStepLimit, pe.tripProduct = savedOuterDis, savedOuterLimit, savedOuterTrip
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
	// Constant exceeds compile-time fold budget or leaves residual runtime ops (e.g. large runtime fold):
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

	multiReads := computeBodyAssignMultiRead(body)
	for idx, asgn := range body.Assigns {
		val, err := pe.evalExpr(b, asgn.Value, localEnv)
		if err != nil {
			return peVal{}, err
		}
		if len(asgn.TuplePat) > 0 {
			if val.shape.Kind == KindShape {
				return peVal{}, fmt.Errorf("%s", formatNominalDestructureDiag(pe.dialect(), val.shape.ShapeName))
			}
			if val.isQuot {
				return peVal{}, fmt.Errorf("cannot destructure %s with '{ ... } :='", val.shape.String())
			}
			if asgn.StrictTupleArity {
				if err := checkStrictTuplePatArity(asgn.TuplePat, val.shape); err != nil {
					return peVal{}, err
				}
			}
			cur := val
			tm := multiReads.tupleMulti[idx]
			for i := 0; i < len(asgn.TuplePat)-1; i++ {
				cur = ensurePairChildren(b, cur)
				if cur.shape.Kind != KindPair || cur.left == nil || cur.right == nil {
					return peVal{}, fmt.Errorf("tuple destructuring '{ %s } :=' expected Tuple, got %s",
						strings.Join(asgn.TuplePat, ". "), cur.shape.String())
				}
				bv, err := pe.bindIfFlag(b, *cur.left, tm[i])
				if err != nil {
					return peVal{}, err
				}
				localEnv.vars[asgn.TuplePat[i]] = bv
				cur = *cur.right
			}
			lastIdx := len(asgn.TuplePat) - 1
			lastPat := asgn.TuplePat[lastIdx]
			bv, err := pe.bindIfFlag(b, cur, tm[lastIdx])
			if err != nil {
				return peVal{}, err
			}
			localEnv.vars[lastPat] = bv
		} else {
			bv, err := pe.bindIfFlag(b, val, multiReads.varMulti[idx])
			if err != nil {
				return peVal{}, err
			}
			localEnv.vars[asgn.Var] = bv
		}
	}
	return pe.evalExpr(b, body.Result, localEnv)
}

func (pe *partialEvaluator) bindIfFlag(b *peBuilder, v peVal, multiRead bool) (peVal, error) {
	if multiRead {
		mv, err := pe.materializePullTreeIfNeeded(b, v)
		if err != nil {
			return peVal{}, err
		}
		return peBindDynamicLeaves(b, mv), nil
	}
	return v, nil
}

func (pe *partialEvaluator) bindIfMultiRead(b *peBuilder, v peVal, name string, rem []ast.AssignStmt, res ast.Expr) (peVal, error) {
	return pe.bindIfFlag(b, v, countVarReadsInRemaining(name, rem, res) > 1)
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
		fv := peKnownFloat(KindFloatLit, e.FloatVal)
		if pe.dialect() == ast.DialectScala && e.FloatVal != 0 && !e.FloatFolded {
			absV := math.Abs(e.FloatVal)
			if absV < 1e-28 || absV > 1e35 {
				fv.hasOutOfDF64Lit = true
				fv.outOfDF64Lit = e.FloatVal
			}
			if absV < 1.1754943508222875e-38 || absV > math.MaxFloat32 {
				fv.hasOutOfF32Lit = true
				fv.outOfF32Lit = e.FloatVal
			}
		}
		return fv, nil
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
		freeKeys := collectFreeVarsOrdered(*e.BlockBody, e.BlockPars)
		capt := make(map[string]peVal, len(freeKeys))
		for _, k := range freeKeys {
			if cv, ok := env.vars[k]; ok {
				mv, err := pe.materializePullTreeIfNeeded(b, cv)
				if err != nil {
					return peVal{}, err
				}
				capt[k] = peBindDynamicLeaves(b, mv)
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
			msv, err := pe.materializePullTreeIfNeeded(b, env.self)
			if err != nil {
				return peVal{}, err
			}
			sv := peBindDynamicLeaves(b, msv)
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
		sh := PairShape(l.shape, r.shape)
		sh.TupleArity = len(elems) - i
		cur = peVal{
			shape: sh,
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
		bv, err := pe.bindIfMultiRead(b, args[i], p, q.quotBody.Assigns, q.quotBody.Result)
		if err != nil {
			return peVal{}, err
		}
		bVars[p] = bv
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

func (pe *partialEvaluator) specializeValToReturnShape(b *peBuilder, v peVal, retSym Shape) (peVal, error) {
	if v.polyCoerceFn != nil && shapeHasFloatLit(v.shape) && !shapeHasFloatLit(retSym) {
		if cv, handled, err := v.polyCoerceFn(b, DefaultConcreteShape(retSym)); handled || err != nil {
			return cv, err
		}
	}
	if v.shape.Kind == KindFloatLit && IsFloatKind(retSym.Kind) {
		return pe.coerceValToShape(b, v, ScalarShape(retSym.Kind))
	}
	switch v.shape.Kind {
	case KindPair:
		if retSym.Kind == KindPair {
			v = ensurePairChildren(b, v)
			l, err := pe.specializeValToReturnShape(b, *v.left, *retSym.Left)
			if err != nil {
				return peVal{}, err
			}
			r, err := pe.specializeValToReturnShape(b, *v.right, *retSym.Right)
			if err != nil {
				return peVal{}, err
			}
			newSh := PairShape(l.shape, r.shape)
			newSh.TupleArity = retSym.TupleArity
			if newSh.TupleArity == 0 {
				newSh.TupleArity = v.shape.TupleArity
			}
			out := peVal{shape: newSh, left: &l, right: &r}
			if v.faultLazyExpr != nil && DefaultConcreteShape(v.shape).Equal(DefaultConcreteShape(newSh)) {
				out.faultLazyExpr = v.faultLazyExpr
			}
			return out, nil
		}
	case KindShape:
		if retSym.Kind == KindShape && v.shape.ShapeName == retSym.ShapeName && len(v.fields) == len(retSym.SlotShapes) {
			fields := make([]peVal, len(v.fields))
			slotShapes := make([]Shape, len(v.fields))
			for i := range v.fields {
				fv, err := pe.specializeValToReturnShape(b, v.fields[i], retSym.SlotShapes[i])
				if err != nil {
					return peVal{}, err
				}
				fields[i] = fv
				slotShapes[i] = fv.shape
			}
			newSh := NominalShapeWithPrec(retSym.ShapeName, retSym.ShapePrec, v.shape.TypeArgs, v.shape.SlotNames, slotShapes)
			out := peVal{shape: newSh, fields: fields}
			if v.hasExpr && v.shape.Equal(newSh) {
				out.hasExpr = true
				out.expr = v.expr
			}
			if v.faultLazyExpr != nil && DefaultConcreteShape(v.shape).Equal(DefaultConcreteShape(newSh)) {
				out.faultLazyExpr = v.faultLazyExpr
			}
			return out, nil
		}
	case KindArray:
		if retSym.Kind == KindArray && retSym.Elem != nil {
			if len(v.knownElems) > 0 {
				elems := make([]peVal, len(v.knownElems))
				for i, el := range v.knownElems {
					ce, err := pe.specializeValToReturnShape(b, el, *retSym.Elem)
					if err != nil {
						return peVal{}, err
					}
					elems[i] = ce
				}
				newElemSh := elems[0].shape
				newSh := ArrayShape(len(elems), newElemSh)
				return pe.coerceValToShape(b, v, newSh)
			}
			if shapeHasFloatLit(v.shape) && peShapeHasFloat64(retSym) {
				return pe.coerceValToShape(b, v, promoteFloatLitsToF64Shape(v.shape))
			}
		}
	}
	return v, nil
}

func (pe *partialEvaluator) coerceValToShape(b *peBuilder, v peVal, target Shape) (peVal, error) {
	if v.fault != FaultNone {
		out := peFaultWithShape(target, v.fault, v.faultMsg)
		lazyFn := v.faultLazyExpr
		if lazyFn != nil && !DefaultConcreteShape(v.shape).Equal(DefaultConcreteShape(target)) {
			castOp := ast.OpNone
			if peShapeHasFloat64(target) && !peShapeHasFloat64(v.shape) {
				castOp = ast.OpToF64
			} else if !peShapeHasFloat64(target) && peShapeHasFloat64(v.shape) {
				castOp = ast.OpToF32
			}
			if castOp != ast.OpNone {
				prevFn := lazyFn
				lazyFn = func(fb *peBuilder) (ast.Expr, error) {
					inner, err := prevFn(fb)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(castOp, inner), nil
				}
			}
		}
		return peAttachLazyExprToFaultVal(out, lazyFn), nil
	}
	if v.polyCoerceFn != nil {
		if cv, handled, err := v.polyCoerceFn(b, target); handled || err != nil {
			return cv, err
		}
	}
	if v.shape.Kind == KindFloatLit && IsFloatKind(target.Kind) {
		if target.Kind == KindFloatLit {
			return v, nil
		}
		if err := peCheckScalaLitRange(pe.dialect(), v, target.Kind); err != nil {
			return peVal{}, err
		}
		if v.isKnown {
			return peKnownFloat(target.Kind, v.f64), nil
		}
		var e ast.Expr
		if v.intPromoted {
			e = v.expr
		} else {
			var err error
			e, err = pe.valToExpr(b, v, false)
			if err != nil {
				return peVal{}, err
			}
		}
		castOp := ast.OpToF32
		if target.Kind == KindFloat64 {
			castOp = ast.OpToF64
		}
		outSh := ScalarShape(target.Kind)
		return peVal{shape: outSh, hasExpr: true, expr: b.bindConcrete("cast", pe.prim(castOp, e), outSh)}, nil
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
		newSh := PairShape(l.shape, r.shape)
		newSh.TupleArity = target.TupleArity
		if newSh.TupleArity == 0 {
			newSh.TupleArity = v.shape.TupleArity
		}
		out := peVal{shape: newSh, left: &l, right: &r}
		if v.faultLazyExpr != nil && DefaultConcreteShape(v.shape).Equal(DefaultConcreteShape(target)) {
			out.faultLazyExpr = v.faultLazyExpr
		}
		return out, nil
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
		if v.faultLazyExpr != nil && DefaultConcreteShape(v.shape).Equal(DefaultConcreteShape(target)) {
			out.faultLazyExpr = v.faultLazyExpr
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
			// If `target` stays at default `f32` precision, reuse `v`'s expression/lazyExpr directly;
			// if `target` promotes `KindFloatLit` leaves to `f64`, wrap with `f64` cast.
			if DefaultConcreteShape(v.shape).Equal(DefaultConcreteShape(target)) {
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
			origV := v
			fmOrig, _ := firstFaultInVal(origV)
			return peVal{
				shape:          target,
				knownElems:     elems,
				sharedConstSym: new(string),
				lazyExpr: makeLazyArrayExpr(b, fmOrig != FaultNone, func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
					origE, err := pe.valToExpr(tb, origV, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(ast.OpToF64, origE), nil
				}),
			}, nil
		}
		e, err := pe.valToExpr(b, v, false)
		if err != nil {
			return peVal{}, err
		}
		if !DefaultConcreteShape(v.shape).Equal(DefaultConcreteShape(target)) && peShapeHasFloat64(target) {
			e = pe.prim(ast.OpToF64, e)
		}
		return peVal{shape: target, hasExpr: true, expr: e}, nil
	}
	return v, nil
}

func (pe *partialEvaluator) coerceForSelect(b *peBuilder, v peVal, target Shape, inResidualMux bool) (peVal, error) {
	if v.shape.Kind == KindInt && IsFloatKind(target.Kind) {
		fk := target.Kind
		if v.fault != FaultNone {
			out := peFaultWithShape(ScalarShape(fk), v.fault, v.faultMsg)
			if v.faultLazyExpr != nil {
				if fk == KindFloatLit && inResidualMux {
					out.faultLazyExpr = v.faultLazyExpr
				} else {
					castOp := ast.OpToF32
					if fk == KindFloat64 {
						castOp = ast.OpToF64
					}
					prevFn := v.faultLazyExpr
					out.faultLazyExpr = func(fb *peBuilder) (ast.Expr, error) {
						inner, err := prevFn(fb)
						if err != nil {
							return ast.Expr{}, err
						}
						return pe.prim(castOp, inner), nil
					}
				}
			}
			return out, nil
		}
		if v.isKnown {
			return peKnownFloat(fk, float64(v.i32)), nil
		}
		if fk == KindFloatLit {
			if inResidualMux {
				// Inside a residual conditional whose other arm already carries
				// `KindFloatLit` in AST, keep `v` as `i32` so the mux itself infers `KindFloatLit` at 0 extra ops.
				return v, nil
			}
			return peVal{shape: ScalarShape(KindFloatLit), hasExpr: true, expr: v.expr, intPromoted: true}, nil
		}
		castOp := ast.OpToF32
		if fk == KindFloat64 {
			castOp = ast.OpToF64
		}
		outSh := ScalarShape(fk)
		return peVal{shape: outSh, hasExpr: true, expr: b.bindConcrete("cast", pe.prim(castOp, v.expr), outSh)}, nil
	}
	if v.shape.Kind == KindPair && target.Kind == KindPair {
		v = ensurePairChildren(b, v)
		l, err := pe.coerceForSelect(b, *v.left, *target.Left, inResidualMux)
		if err != nil {
			return peVal{}, err
		}
		r, err := pe.coerceForSelect(b, *v.right, *target.Right, inResidualMux)
		if err != nil {
			return peVal{}, err
		}
		newSh := PairShape(l.shape, r.shape)
		newSh.TupleArity = target.TupleArity
		if newSh.TupleArity == 0 {
			newSh.TupleArity = v.shape.TupleArity
		}
		return peVal{shape: newSh, left: &l, right: &r}, nil
	}
	return pe.coerceValToShape(b, v, target)
}

func (pe *partialEvaluator) castFloatPrec(b *peBuilder, v peVal, toF64 bool, topLevel bool) (peVal, error) {
	dialect := pe.dialect()
	topOp := ast.OpToF32
	if toF64 {
		topOp = ast.OpToF64
	}
	if v.isQuot {
		return peVal{}, fmt.Errorf("cannot apply precision cast %q to a block closure", topOp.Format(dialect))
	}
	newShape, err := CastShapeFloatPrecDialect(dialect, pe.shapes, v.shape, toF64, topLevel)
	if err != nil {
		return peVal{}, err
	}

	var conv func(cur peVal, sh Shape, isTop bool) (peVal, error)
	conv = func(cur peVal, sh Shape, isTop bool) (peVal, error) {
		if cur.fault != FaultNone {
			out := peFaultWithShape(sh, cur.fault, cur.faultMsg)
			if cur.faultLazyExpr != nil && !cur.shape.Equal(sh) {
				prevFn := cur.faultLazyExpr
				out.faultLazyExpr = func(fb *peBuilder) (ast.Expr, error) {
					inner, err := prevFn(fb)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(topOp, inner), nil
				}
			} else {
				out.faultLazyExpr = cur.faultLazyExpr
			}
			return out, nil
		}
		if cur.polyCoerceFn != nil && shapeHasFloatLit(cur.shape) && !shapeHasFloatLit(sh) {
			if cv, handled, err := cur.polyCoerceFn(b, sh); handled || err != nil {
				return cv, err
			}
		}
		switch cur.shape.Kind {
		case KindFloat, KindFloat64, KindFloatLit:
			targetKind := sh.Kind
			if err := peCheckScalaLitRange(dialect, cur, targetKind); err != nil {
				return peVal{}, err
			}
			castOp := ast.OpToF32
			if targetKind == KindFloat64 {
				castOp = ast.OpToF64
			}
			if cur.isKnown {
				return peKnownFloat(targetKind, cur.f64), nil
			}
			if cur.polyCoerceFn != nil {
				if cv, handled, err := cur.polyCoerceFn(b, ScalarShape(targetKind)); handled || err != nil {
					return cv, err
				}
			}
			if cur.shape.Kind == targetKind && !cur.intPromoted {
				return cur, nil
			}
			re, err := pe.valToExpr(b, cur, false)
			if err != nil {
				return peVal{}, err
			}
			outSh := ScalarShape(targetKind)
			return peVal{shape: outSh, hasExpr: true, expr: b.bindConcrete("cast", pe.prim(castOp, re), outSh)}, nil
		case KindInt:
			if isTop {
				targetKind := sh.Kind
				castOp := ast.OpToF32
				if targetKind == KindFloat64 {
					castOp = ast.OpToF64
				}
				if cur.isKnown {
					return peKnownFloat(targetKind, float64(cur.i32)), nil
				}
				outSh := ScalarShape(targetKind)
				return peVal{shape: outSh, hasExpr: true, expr: b.bindConcrete("cast", pe.prim(castOp, cur.expr), outSh)}, nil
			}
			return cur, nil
		case KindPair:
			cur = ensurePairChildren(b, cur)
			l, err := conv(*cur.left, *sh.Left, false)
			if err != nil {
				return peVal{}, err
			}
			r, err := conv(*cur.right, *sh.Right, false)
			if err != nil {
				return peVal{}, err
			}
			return peVal{shape: sh, left: &l, right: &r}, nil
		case KindShape:
			fields := make([]peVal, len(cur.fields))
			for i, fv := range cur.fields {
				cf, err := conv(fv, sh.SlotShapes[i], false)
				if err != nil {
					return peVal{}, err
				}
				fields[i] = cf
			}
			out := peVal{shape: sh, fields: fields}
			if cur.hasExpr && cur.shape.Equal(sh) {
				out.hasExpr = true
				out.expr = cur.expr
			}
			return out, nil
		case KindArray:
			if cur.pull != nil {
				mv, err := pe.materializePullIfNeeded(b, cur)
				if err != nil {
					return peVal{}, err
				}
				cur = mv
				if cur.fault != FaultNone {
					return conv(cur, sh, false)
				}
			}
			if cur.shape.Equal(sh) {
				return cur, nil
			}
			if len(cur.knownElems) > 0 {
				elems := make([]peVal, len(cur.knownElems))
				for i, el := range cur.knownElems {
					ce, err := conv(el, *sh.Elem, false)
					if err != nil {
						return peVal{}, err
					}
					elems[i] = ce
				}
				origCur := cur
				fmCur, _ := firstFaultInVal(origCur)
				return peVal{
					shape:          sh,
					knownElems:     elems,
					sharedConstSym: new(string),
					lazyExpr: makeLazyArrayExpr(b, fmCur != FaultNone, func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
						origE, err := pe.valToExpr(tb, origCur, allowLazyFault)
						if err != nil {
							return ast.Expr{}, err
						}
						return pe.prim(topOp, origE), nil
					}),
				}, nil
			}
			e, err := pe.valToExpr(b, cur, false)
			if err != nil {
				return peVal{}, err
			}
			return peVal{shape: sh, hasExpr: true, expr: pe.prim(topOp, e)}, nil
		}
		return cur, nil
	}
	return conv(v, newShape, topLevel)
}

func liftPESelectPrecShape(s0, s1 Shape) (Shape, bool) {
	if IsFloatKind(s0.Kind) && IsFloatKind(s1.Kind) {
		return ScalarShape(KindFloatLit), true
	}
	if s0.Kind == KindInt && IsFloatKind(s1.Kind) {
		return ScalarShape(KindFloatLit), true
	}
	if IsFloatKind(s0.Kind) && s1.Kind == KindInt {
		return ScalarShape(KindFloatLit), true
	}
	if s0.Kind == KindInt && s1.Kind == KindInt {
		return ScalarShape(KindInt), true
	}
	if s0.Kind == KindBool && s1.Kind == KindBool {
		return ScalarShape(KindBool), true
	}
	if s0.Kind == KindPair && s1.Kind == KindPair {
		l, okL := liftPESelectPrecShape(*s0.Left, *s1.Left)
		r, okR := liftPESelectPrecShape(*s0.Right, *s1.Right)
		if !okL || !okR {
			return Shape{}, false
		}
		out := PairShape(l, r)
		out.TupleArity = s0.TupleArity
		return out, true
	}
	if s0.Kind == KindShape && s1.Kind == KindShape && s0.ShapeName == s1.ShapeName && len(s0.SlotShapes) == len(s1.SlotShapes) {
		slots := make([]Shape, len(s0.SlotShapes))
		for i := range s0.SlotShapes {
			sl, ok := liftPESelectPrecShape(s0.SlotShapes[i], s1.SlotShapes[i])
			if !ok {
				return Shape{}, false
			}
			slots[i] = sl
		}
		out := s0
		out.ShapePrec = ""
		out.SlotShapes = slots
		return out, true
	}
	if s0.Kind == KindArray && s1.Kind == KindArray && s0.ArrayLen == s1.ArrayLen && s0.ArrayLen > 0 {
		el, ok := liftPESelectPrecShape(*s0.Elem, *s1.Elem)
		if !ok {
			return Shape{}, false
		}
		return ArrayShape(s0.ArrayLen, el), true
	}
	return UnifyShapes(s0, s1)
}

func (pe *partialEvaluator) evalSelectPrec(b *peBuilder, e ast.Expr, env *peEnv) (peVal, error) {
	if len(e.Args) != 2 {
		return peVal{}, fmt.Errorf("selectPrec expects 2 arguments, got %d", len(e.Args))
	}
	var shapes []Shape
	if env.hasSelf && !env.self.isQuot {
		shapes = append(shapes, env.self.shape)
	}
	for _, pv := range env.vars {
		if !pv.isQuot {
			shapes = append(shapes, pv.shape)
		}
	}
	if pe.opts.ReturnShape != nil {
		shapes = append(shapes, *pe.opts.ReturnShape)
	}
	fk, ok, conflict := classifyAmbientConcreteFloatKind(shapes...)
	if ok {
		armIdx := 0
		if fk == KindFloat64 {
			armIdx = 1
		}
		v, err := pe.evalExpr(b, e.Args[armIdx], env)
		if err != nil {
			return peVal{}, err
		}
		if shapeHasFloatLit(v.shape) {
			return pe.coerceValToShape(b, v, specializeShapeFloatLitsToKind(v.shape, fk))
		}
		return v, nil
	}

	// Deferred polymorphic precision context:
	b32 := newPEBuilder(b.nextID, b.usedIDs)
	v32, err := pe.evalExpr(b32, e.Args[0], env)
	b32.discarded = true
	if err != nil {
		return peVal{}, err
	}
	b64 := newPEBuilder(b.nextID, b.usedIDs)
	v64, err := pe.evalExpr(b64, e.Args[1], env)
	b64.discarded = true
	if err != nil {
		return peVal{}, err
	}
	polySh, ok := liftPESelectPrecShape(v32.shape, v64.shape)
	if !ok {
		return peVal{}, fmt.Errorf("selectPrec: incompatible arm shapes %s and %s", v32.shape.String(), v64.shape.String())
	}
	if conflict && !shapeHasFloatLit(polySh) {
		return peVal{}, fmt.Errorf("selectPrec: ambiguous precision in mixed F32/F64 scope")
	}
	dialect := pe.dialect()
	if polySh.Kind == KindFloatLit && len(b32.assigns) == 0 && len(b64.assigns) == 0 &&
		v32.isKnown && v64.isKnown && v32.fault == FaultNone && v64.fault == FaultNone {
		return peVal{
			shape: ScalarShape(KindFloatLit),
			lazyExpr: func(tb *peBuilder, _ bool) (ast.Expr, error) {
				if err := peCheckScalaLitRange(dialect, v32, KindFloat); err != nil {
					return ast.Expr{}, err
				}
				return pe.prim(ast.OpToF32, astFloat(v32.asF64())), nil
			},
			polyCoerceFn: func(cb *peBuilder, target Shape) (peVal, bool, error) {
				switch target.Kind {
				case KindFloat:
					if err := peCheckScalaLitRange(dialect, v32, KindFloat); err != nil {
						return peVal{}, true, err
					}
					return peKnownFloat(KindFloat, v32.asF64()), true, nil
				case KindFloat64:
					if err := peCheckScalaLitRange(dialect, v64, KindFloat64); err != nil {
						return peVal{}, true, err
					}
					return peKnownFloat(KindFloat64, v64.asF64()), true, nil
				}
				return peVal{}, false, nil
			},
		}, nil
	}
	envClone := &peEnv{
		vars:    make(map[string]peVal, len(env.vars)),
		hasSelf: env.hasSelf,
		self:    env.self,
	}
	for k, val := range env.vars {
		envClone.vars[k] = val
	}
	a0, a1 := e.Args[0].Clone(), e.Args[1].Clone()
	return pe.makePolymorphicCompositeVal(
		polySh,
		nil,
		func(cb *peBuilder, fk Kind, allowLazyFault bool) (ast.Expr, error) {
			arm := a0
			if fk == KindFloat64 {
				arm = a1
			}
			av, err := pe.evalExpr(cb, arm, envClone)
			if err != nil {
				return ast.Expr{}, err
			}
			targetSh := specializeShapeFloatLitsToKind(polySh, fk)
			cv, err := pe.coerceValToShape(cb, av, targetSh)
			if err != nil {
				return ast.Expr{}, err
			}
			return pe.valToExpr(cb, cv, allowLazyFault)
		},
	), nil
}

func (pe *partialEvaluator) evalSend(b *peBuilder, e ast.Expr, env *peEnv) (peVal, error) {
	if e.EffectiveOp() == ast.OpSelectPrec {
		return pe.evalSelectPrec(b, e, env)
	}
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
		if sig, isOpaque := pe.opts.OpaqueMethods[mk]; isOpaque {
			if len(args) != len(sig.ParamShapes) {
				return peVal{}, fmt.Errorf("opaque method %s expects %d args, got %d", mk, len(sig.ParamShapes), len(args))
			}
			var combinedFault FaultMask
			var faultMsg string
			for _, av := range args {
				if fm, fmsg := firstFaultInVal(av); fm != FaultNone {
					combinedFault |= fm
					if faultMsg == "" {
						faultMsg = fmsg
					}
				}
			}
			buildCall := func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
				argExprs := make([]ast.Expr, len(args))
				for i, av := range args {
					cv, err := pe.coerceValToShape(tb, av, sig.ParamShapes[i])
					if err != nil {
						return ast.Expr{}, err
					}
					ae, err := pe.valToExpr(tb, cv, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					argExprs[i] = ae
				}
				r := ast.Expr{Kind: ast.ExprIdent, Sym: e.TargetModule}
				return ast.Expr{
					Kind:         ast.ExprSend,
					Receiver:     &r,
					Selector:     e.Selector,
					Keywords:     e.Keywords,
					Args:         argExprs,
					SendKind:     ast.SendModuleMethod,
					TargetModule: e.TargetModule,
				}, nil
			}
			if combinedFault != FaultNone {
				return peAttachLazyExprToFaultVal(peFaultWithShape(sig.OutShape, combinedFault, faultMsg), func(fb *peBuilder) (ast.Expr, error) {
					return buildCall(fb, true)
				}), nil
			}
			callExpr, err := buildCall(b, false)
			if err != nil {
				return peVal{}, err
			}
			bound := b.bind("om", callExpr)
			return peMakeDynamicParam(bound, sig.OutShape), nil
		}
		md, ok := pe.modMethods[mk]
		if !ok {
			return peVal{}, fmt.Errorf("unknown module method %q", mk)
		}
		mEnv := &peEnv{vars: make(map[string]peVal, len(md.Params))}
		for i, p := range md.Params {
			bv, err := pe.bindIfMultiRead(b, args[i], p, md.Body.Assigns, md.Body.Result)
			if err != nil {
				return peVal{}, err
			}
			mEnv.vars[p] = bv
		}
		return pe.evalBody(b, md.Body, mEnv)
	}

	dialect := pe.dialect()
	op := e.EffectiveOp()
	if op == ast.OpArrLit {
		return pe.evalArrLit(b, args)
	}

	recv, err := pe.evalExpr(b, *e.Receiver, env)
	if err != nil {
		return peVal{}, err
	}

	if op == ast.OpTupleProj {
		return pe.projectTupleVal(b, recv, e.TupleIdx)
	}

	effSel := e.EffectiveSelector(dialect)

	// 1. Synthesized shape slot readers, `.copy(...)`, & tuple conversion
	if recv.shape.Kind == KindShape {
		if op == ast.OpCopy {
			return pe.evalShapeCopy(b, recv, e.Keywords, args)
		}
		if effSel != "" && op != ast.OpToF32 && op != ast.OpToF64 && op != ast.OpSolves {
			if idx := recv.shape.SlotIndex(effSel); idx >= 0 && len(args) == 0 {
				return recv.fields[idx], nil
			}
		}
		if op == ast.OpAsTuple && len(args) == 0 && len(recv.fields) >= 2 {
			return peMakeTuple(recv.fields), nil
		}
		if (op == ast.OpEq || op == ast.OpNe) && effSel != "" {
			recvType := recv.shape.ReceiverTypeName()
			if md, ok := pe.corpus.LookupInstanceMethod(recvType, effSel); ok {
				callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
				if rErr != nil {
					return peVal{}, rErr
				}
				return pe.evalInstanceMethodCall(b, md, recv, callArgs)
			}
		}
	}

	// 2. Built-in `.lam` primitives
	if op != ast.OpNone {
		if handled, res, primErr := pe.tryEvalPrimitive(b, recv, op, args); handled {
			return res, primErr
		}
	}

	// 3. User instance methods
	recvType := recv.shape.ReceiverTypeName()
	if effSel != "" {
		if md, ok := pe.corpus.LookupInstanceMethod(recvType, effSel); ok {
			callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
			if rErr != nil {
				return peVal{}, rErr
			}
			return pe.evalInstanceMethodCall(b, md, recv, callArgs)
		}
	}

	return peVal{}, formatUnknownMemberDiag("", dialect, pe.corpus != nil && pe.corpus.IsLay, recvType, recv.shape.String(), e)
}

func (pe *partialEvaluator) evalInstanceMethodCall(b *peBuilder, md ast.MethodDecl, recv peVal, callArgs []peVal) (peVal, error) {
	selfBound := recv
	if countSelfReadsInBody(md.Body) > 1 {
		ms, err := pe.materializePullTreeIfNeeded(b, recv)
		if err != nil {
			return peVal{}, err
		}
		selfBound = peBindDynamicLeaves(b, ms)
	}
	mEnv := &peEnv{
		vars:    make(map[string]peVal, len(md.Params)),
		hasSelf: true,
		self:    selfBound,
	}
	for i, p := range md.Params {
		bv, err := pe.bindIfMultiRead(b, callArgs[i], p, md.Body.Assigns, md.Body.Result)
		if err != nil {
			return peVal{}, err
		}
		mEnv.vars[p] = bv
	}
	return pe.evalBody(b, md.Body, mEnv)
}

func (pe *partialEvaluator) projectTupleVal(b *peBuilder, recv peVal, idx int) (peVal, error) {
	if _, err := ProjectTupleShape(recv.shape, idx); err != nil {
		return peVal{}, err
	}
	arity := EffectiveTupleArity(recv.shape)
	cur := recv
	for step := 1; step < idx; step++ {
		cur = ensurePairChildren(b, cur)
		cur = *cur.right
	}
	if idx < arity {
		cur = ensurePairChildren(b, cur)
		return *cur.left, nil
	}
	return cur, nil
}

func (pe *partialEvaluator) evalArrLit(b *peBuilder, args []peVal) (peVal, error) {
	opName := ast.OpArrLit.Format(pe.dialect())
	if len(args) == 0 {
		return peVal{}, fmt.Errorf("%s: array literal requires at least 1 element", opName)
	}
	if args[0].isQuot {
		return peVal{}, fmt.Errorf("%s: array literal cannot contain block closures", opName)
	}
	elemShape := args[0].shape
	for i := 1; i < len(args); i++ {
		if args[i].isQuot {
			return peVal{}, fmt.Errorf("%s: array literal cannot contain block closures", opName)
		}
		u, ok := UnifyShapes(elemShape, args[i].shape)
		if !ok {
			return peVal{}, fmt.Errorf("%s: heterogeneous element at %d: expected %s, got %s",
				opName, i, elemShape.String(), args[i].shape.String())
		}
		elemShape = u
	}
	elems := make([]peVal, len(args))
	for i, a := range args {
		ce, err := pe.coerceValToShape(b, a, elemShape)
		if err != nil {
			return peVal{}, err
		}
		elems[i] = ce
	}
	return peVal{
		shape:          ArrayShape(len(elems), elemShape),
		knownElems:     elems,
		sharedConstSym: new(string),
	}, nil
}

func (pe *partialEvaluator) tryEvalPrimitive(b *peBuilder, recv peVal, op ast.PrimOp, args []peVal) (bool, peVal, error) {
	dialect := pe.dialect()
	opName := op.FormatWithArity(dialect, len(args))
	if (op == ast.OpToF32 || op == ast.OpToF64) && len(args) == 0 {
		res, err := pe.castFloatPrec(b, recv, op == ast.OpToF64, true)
		return true, res, err
	}

	if recv.isQuot {
		if op == ast.OpApplyQuot || op == ast.OpAt {
			res, err := pe.execQuot(b, recv, args, opName)
			return true, res, err
		}
	}

	if op == ast.OpSolves && len(args) == 2 {
		res, err := pe.evalSolves(b, recv, args[0], args[1], opName)
		return true, res, err
	}

	if recv.isNumeric() {
		switch op {
		case ast.OpAdd, ast.OpSub, ast.OpMul:
			rhs := args[0]
			if !rhs.isNumeric() {
				return true, peVal{}, fmt.Errorf("%s",
					ast.FormatScalarShapeArithDiag(dialect, recv.shape.ReceiverTypeName(), op, rhs.shape.String()))
			}
			isInt, fk, _, _, err := resolveBinaryNumericKind(dialect, recv.shape.Kind, rhs.shape.Kind, op)
			if err != nil {
				return true, peVal{}, err
			}
			if !isInt && (fk == KindFloat || fk == KindFloat64) {
				if recv.polyCoerceFn != nil {
					recv, err = pe.coerceValToShape(b, recv, ScalarShape(fk))
					if err != nil {
						return true, peVal{}, err
					}
				}
				if rhs.polyCoerceFn != nil {
					rhs, err = pe.coerceValToShape(b, rhs, ScalarShape(fk))
					if err != nil {
						return true, peVal{}, err
					}
				}
				if err := peCheckScalaLitRange(dialect, recv, fk); err != nil {
					return true, peVal{}, err
				}
				if err := peCheckScalaLitRange(dialect, rhs, fk); err != nil {
					return true, peVal{}, err
				}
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
				return true, pe.makeBinaryNumericFault(outSh, recv.fault|rhs.fault, msg, recv, rhs, isInt, fk, op), nil
			}
			if recv.isKnown && rhs.isKnown {
				if isInt {
					switch op {
					case ast.OpAdd:
						return true, peKnownInt(recv.i32 + rhs.i32), nil
					case ast.OpSub:
						return true, peKnownInt(recv.i32 - rhs.i32), nil
					case ast.OpMul:
						return true, peKnownInt(recv.i32 * rhs.i32), nil
					}
				}
				af, bf := recv.asF64(), rhs.asF64()
				var rf float64
				switch op {
				case ast.OpAdd:
					rf = af + bf
				case ast.OpSub:
					rf = af - bf
				case ast.OpMul:
					rf = af * bf
				}
				if math.IsNaN(rf) || math.IsInf(rf, 0) {
					return true, pe.makeBinaryNumericFault(outSh, FaultNonFinite, fmt.Sprintf("%s: non-finite float result", opName), recv, rhs, isInt, fk, op), nil
				}
				return true, pePropagateScalaLitRange(peKnownFloat(fk, rf), recv, rhs), nil
			}
			if !isInt && fk == KindFloatLit && (recv.polyCoerceFn != nil || rhs.polyCoerceFn != nil) {
				return true, pe.wrapPolyBinaryFloat(op, recv, rhs), nil
			}
			le, re, fkOut, err := pe.lowerBinaryNumericOperands(b, recv, rhs, isInt, fk)
			if err != nil {
				return true, peVal{}, err
			}
			if !isInt {
				outSh = ScalarShape(fkOut)
			}
			return true, pePropagateScalaLitRange(peVal{shape: outSh, hasExpr: true, expr: b.bindConcrete("op", pe.prim(op, le, re), outSh)}, recv, rhs), nil

		case ast.OpDiv:
			rhs := args[0]
			if !rhs.isNumeric() {
				return true, peVal{}, fmt.Errorf("%s expects Float or Int, got %s",
					ast.FormatReceiverOp(dialect, recv.shape.ReceiverTypeName(), op), rhs.shape.String())
			}
			isInt, fk, _, _, err := resolveBinaryNumericKind(dialect, recv.shape.Kind, rhs.shape.Kind, op)
			if err != nil {
				return true, peVal{}, err
			}
			if !isInt && (fk == KindFloat || fk == KindFloat64) {
				if recv.polyCoerceFn != nil {
					recv, err = pe.coerceValToShape(b, recv, ScalarShape(fk))
					if err != nil {
						return true, peVal{}, err
					}
				}
				if rhs.polyCoerceFn != nil {
					rhs, err = pe.coerceValToShape(b, rhs, ScalarShape(fk))
					if err != nil {
						return true, peVal{}, err
					}
				}
				if err := peCheckScalaLitRange(dialect, recv, fk); err != nil {
					return true, peVal{}, err
				}
				if err := peCheckScalaLitRange(dialect, rhs, fk); err != nil {
					return true, peVal{}, err
				}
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
				return true, pe.makeBinaryNumericFault(outSh, recv.fault|rhs.fault, msg, recv, rhs, isInt, fk, ast.OpDiv), nil
			}
			if recv.isKnown && rhs.isKnown {
				if isInt {
					if rhs.i32 == 0 {
						return true, pe.makeBinaryNumericFault(outSh, FaultDivZero, "/: integer division by zero", recv, rhs, isInt, fk, ast.OpDiv), nil
					}
					q, _ := euclidDivMod32(recv.i32, rhs.i32)
					return true, peKnownInt(q), nil
				}
				bf := rhs.asF64()
				if bf == 0.0 {
					return true, pe.makeBinaryNumericFault(outSh, FaultDivZero, "/: float division by zero", recv, rhs, isInt, fk, ast.OpDiv), nil
				}
				rf := recv.asF64() / bf
				if math.IsNaN(rf) || math.IsInf(rf, 0) {
					return true, pe.makeBinaryNumericFault(outSh, FaultNonFinite, "/: non-finite float result", recv, rhs, isInt, fk, ast.OpDiv), nil
				}
				return true, pePropagateScalaLitRange(peKnownFloat(fk, rf), recv, rhs), nil
			}
			if !isInt && fk == KindFloatLit && (recv.polyCoerceFn != nil || rhs.polyCoerceFn != nil) {
				return true, pe.wrapPolyBinaryFloat(ast.OpDiv, recv, rhs), nil
			}
			le, re, fkOut, err := pe.lowerBinaryNumericOperands(b, recv, rhs, isInt, fk)
			if err != nil {
				return true, peVal{}, err
			}
			if !isInt {
				outSh = ScalarShape(fkOut)
			}
			return true, pePropagateScalaLitRange(peVal{shape: outSh, hasExpr: true, expr: b.bindConcrete("div", pe.prim(ast.OpDiv, le, re), outSh)}, recv, rhs), nil

		case ast.OpMod:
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
				return true, pe.makeBinarySimpleFault(outSh, recv.fault|rhs.fault, msg, recv, rhs, ast.OpMod), nil
			}
			if recv.isKnown && rhs.isKnown {
				if rhs.i32 == 0 {
					return true, pe.makeBinarySimpleFault(outSh, FaultDivZero, "%: modulo by zero", recv, rhs, ast.OpMod), nil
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
			return true, peVal{shape: outSh, hasExpr: true, expr: b.bindConcrete("mod", pe.prim(ast.OpMod, le, re), outSh)}, nil

		case ast.OpNeg:
			if recv.fault != FaultNone {
				return true, pe.makeUnaryFault(recv.shape, recv.fault, recv.faultMsg, recv, ast.OpNeg), nil
			}
			if recv.isKnown {
				if recv.shape.Kind == KindInt {
					return true, peKnownInt(-recv.i32), nil
				}
				return true, pePropagateScalaLitRange(peKnownFloat(recv.shape.Kind, -recv.f64), recv), nil
			}
			if recv.shape.Kind == KindFloatLit && (recv.polyCoerceFn != nil || recv.intPromoted) {
				return true, pe.wrapPolyUnaryFloat(ast.OpNeg, recv), nil
			}
			re, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, pePropagateScalaLitRange(peVal{shape: recv.shape, hasExpr: true, expr: b.bindConcrete("neg", pe.prim(ast.OpNeg, re), recv.shape)}, recv), nil

		case ast.OpSin, ast.OpCos, ast.OpExp:
			fk, _, _ := unaryFloatKindAndCost(recv.shape.Kind)
			outSh := ScalarShape(fk)
			if recv.fault != FaultNone {
				return true, pe.makeUnaryFault(outSh, recv.fault, recv.faultMsg, recv, op), nil
			}
			if recv.isKnown {
				xf := recv.asF64()
				if (op == ast.OpSin || op == ast.OpCos) && !(xf >= -MaxTrigDomainRad && xf <= MaxTrigDomainRad) {
					return true, pe.makeUnaryFault(outSh, FaultDomain, fmt.Sprintf("%s: argument %g outside supported radian domain [-2^33, 2^33]", opName, xf), recv, op), nil
				}
				var rf float64
				switch op {
				case ast.OpSin:
					rf = libmSin(xf)
				case ast.OpCos:
					rf = libmCos(xf)
				case ast.OpExp:
					rf = libmExp(xf)
				}
				if math.IsNaN(rf) || math.IsInf(rf, 0) {
					return true, pe.makeUnaryFault(outSh, FaultNonFinite, fmt.Sprintf("%s: non-finite float result", opName), recv, op), nil
				}
				return true, peKnownFloat(fk, rf), nil
			}
			if fk == KindFloatLit && (recv.polyCoerceFn != nil || recv.intPromoted) {
				return true, pe.wrapPolyUnaryFloat(op, recv), nil
			}
			re, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: b.bindConcrete("sfu", pe.prim(op, re), outSh)}, nil

		case ast.OpSqrt:
			fk, _, _ := unaryFloatKindAndCost(recv.shape.Kind)
			outSh := ScalarShape(fk)
			if recv.fault != FaultNone {
				return true, pe.makeUnaryFault(outSh, recv.fault, recv.faultMsg, recv, ast.OpSqrt), nil
			}
			if recv.isKnown {
				xf := recv.asF64()
				if fk == KindFloatLit && xf < -1e-6 && float32(xf) >= float32(-1e-6) {
					re, err := pe.valToExpr(b, recv, false)
					if err != nil {
						return true, peVal{}, err
					}
					return true, peVal{shape: outSh, hasExpr: true, expr: pe.prim(ast.OpSqrt, re)}, nil
				}
				isDomainFault := xf < -1e-6
				if fk == KindFloat {
					isDomainFault = float32(xf) < float32(-1e-6)
				}
				if isDomainFault {
					return true, pe.makeUnaryFault(outSh, FaultDomain, fmt.Sprintf("sqrt: negative argument %v", xf), recv, ast.OpSqrt), nil
				}
				if xf < 0 {
					xf = 0
				}
				return true, peKnownFloat(fk, math.Sqrt(xf)), nil
			}
			if fk == KindFloatLit && (recv.polyCoerceFn != nil || recv.intPromoted) {
				return true, pe.wrapPolyUnaryFloat(ast.OpSqrt, recv), nil
			}
			re, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: b.bindConcrete("sqrt", pe.prim(ast.OpSqrt, re), outSh)}, nil

		case ast.OpLn, ast.OpRsqrt:
			fk, _, _ := unaryFloatKindAndCost(recv.shape.Kind)
			outSh := ScalarShape(fk)
			if recv.fault != FaultNone {
				return true, pe.makeUnaryFault(outSh, recv.fault, recv.faultMsg, recv, op), nil
			}
			if recv.isKnown {
				xf := recv.asF64()
				if math.IsNaN(xf) || math.IsInf(xf, 0) {
					return true, pe.makeUnaryFault(outSh, FaultNonFinite, fmt.Sprintf("%s: non-finite argument %v", opName, xf), recv, op), nil
				}
				if fk == KindFloat {
					f32 := float64(float32(xf))
					if math.IsNaN(f32) || math.IsInf(f32, 0) {
						return true, pe.makeUnaryFault(outSh, FaultNonFinite, fmt.Sprintf("%s: non-finite f32 argument %v", opName, xf), recv, op), nil
					}
					if f32 <= 0.0 {
						return true, pe.makeUnaryFault(outSh, FaultDomain, fmt.Sprintf("%s: non-positive argument %v", opName, xf), recv, op), nil
					}
				} else if xf <= 0.0 {
					return true, pe.makeUnaryFault(outSh, FaultDomain, fmt.Sprintf("%s: non-positive argument %v", opName, xf), recv, op), nil
				} else if fk == KindFloatLit {
					f32 := float64(float32(xf))
					if f32 <= 0.0 || math.IsNaN(f32) || math.IsInf(f32, 0) {
						origRecv := recv
						return true, pePropagateScalaLitRange(peVal{
							shape: ScalarShape(KindFloatLit),
							lazyExpr: func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
								c32, err := pe.coerceValToShape(tb, origRecv, ScalarShape(KindFloat))
								if err != nil {
									return ast.Expr{}, err
								}
								_, res32, err := pe.tryEvalPrimitive(tb, c32, op, nil)
								if err != nil {
									return ast.Expr{}, err
								}
								return pe.valToExpr(tb, res32, allowLazyFault)
							},
							polyCoerceFn: func(cb *peBuilder, target Shape) (peVal, bool, error) {
								if target.Kind != KindFloat && target.Kind != KindFloat64 {
									return peVal{}, false, nil
								}
								cT, err := pe.coerceValToShape(cb, origRecv, ScalarShape(target.Kind))
								if err != nil {
									return peVal{}, true, err
								}
								_, resT, err := pe.tryEvalPrimitive(cb, cT, op, nil)
								return resT, true, err
							},
						}, origRecv), nil
					}
				}
				var rf float64
				if op == ast.OpLn {
					rf = math.Log(xf)
				} else {
					rf = 1.0 / math.Sqrt(xf)
				}
				if math.IsNaN(rf) || math.IsInf(rf, 0) {
					return true, pe.makeUnaryFault(outSh, FaultNonFinite, fmt.Sprintf("%s: non-finite result", opName), recv, op), nil
				}
				return true, pePropagateScalaLitRange(peKnownFloat(fk, rf), recv), nil
			}
			if fk == KindFloatLit && (recv.polyCoerceFn != nil || recv.intPromoted) {
				return true, pe.wrapPolyUnaryFloat(op, recv), nil
			}
			re, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: pe.prim(op, re)}, nil

		case ast.OpAtan2:
			rhs := args[0]
			if !rhs.isNumeric() {
				return true, peVal{}, fmt.Errorf("%s expects Float or Int, got %s",
					ast.FormatReceiverOp(dialect, recv.shape.ReceiverTypeName(), op), rhs.shape.String())
			}
			fk := KindFloatLit
			if recv.shape.Kind != KindInt || rhs.shape.Kind != KindInt {
				var err error
				_, fk, _, _, err = resolveBinaryNumericKind(dialect, recv.shape.Kind, rhs.shape.Kind, ast.OpAtan2)
				if err != nil {
					return true, peVal{}, err
				}
			}
			if fk == KindFloat || fk == KindFloat64 {
				if recv.polyCoerceFn != nil {
					var err error
					recv, err = pe.coerceValToShape(b, recv, ScalarShape(fk))
					if err != nil {
						return true, peVal{}, err
					}
				}
				if rhs.polyCoerceFn != nil {
					var err error
					rhs, err = pe.coerceValToShape(b, rhs, ScalarShape(fk))
					if err != nil {
						return true, peVal{}, err
					}
				}
				if err := peCheckScalaLitRange(dialect, recv, fk); err != nil {
					return true, peVal{}, err
				}
				if err := peCheckScalaLitRange(dialect, rhs, fk); err != nil {
					return true, peVal{}, err
				}
			}
			outSh := ScalarShape(fk)
			if recv.fault != FaultNone || rhs.fault != FaultNone {
				msg := recv.faultMsg
				if msg == "" {
					msg = rhs.faultMsg
				}
				return true, pe.makeBinaryNumericFault(outSh, recv.fault|rhs.fault, msg, recv, rhs, false, fk, ast.OpAtan2), nil
			}
			if recv.isKnown && rhs.isKnown {
				yf, xf := recv.asF64(), rhs.asF64()
				if math.IsNaN(yf) || math.IsInf(yf, 0) || math.IsNaN(xf) || math.IsInf(xf, 0) {
					return true, pe.makeBinaryNumericFault(outSh, FaultNonFinite, "atan2: non-finite float operand", recv, rhs, false, fk, ast.OpAtan2), nil
				}
				if fk == KindFloat {
					yf32, xf32 := float64(float32(yf)), float64(float32(xf))
					if math.IsNaN(yf32) || math.IsInf(yf32, 0) || math.IsNaN(xf32) || math.IsInf(xf32, 0) {
						return true, pe.makeBinaryNumericFault(outSh, FaultNonFinite, "atan2: non-finite f32 operand", recv, rhs, false, fk, ast.OpAtan2), nil
					}
				} else if fk == KindFloatLit {
					yf32, xf32 := float64(float32(yf)), float64(float32(xf))
					if math.IsNaN(yf32) || math.IsInf(yf32, 0) || math.IsNaN(xf32) || math.IsInf(xf32, 0) {
						origL, origR := recv, rhs
						return true, pePropagateScalaLitRange(peVal{
							shape: ScalarShape(KindFloatLit),
							lazyExpr: func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
								cL, err := pe.coerceValToShape(tb, origL, ScalarShape(KindFloat))
								if err != nil {
									return ast.Expr{}, err
								}
								cR, err := pe.coerceValToShape(tb, origR, ScalarShape(KindFloat))
								if err != nil {
									return ast.Expr{}, err
								}
								_, res32, err := pe.tryEvalPrimitive(tb, cL, ast.OpAtan2, []peVal{cR})
								if err != nil {
									return ast.Expr{}, err
								}
								return pe.valToExpr(tb, res32, allowLazyFault)
							},
							polyCoerceFn: func(cb *peBuilder, target Shape) (peVal, bool, error) {
								if target.Kind != KindFloat && target.Kind != KindFloat64 {
									return peVal{}, false, nil
								}
								cL, err := pe.coerceValToShape(cb, origL, ScalarShape(target.Kind))
								if err != nil {
									return peVal{}, true, err
								}
								cR, err := pe.coerceValToShape(cb, origR, ScalarShape(target.Kind))
								if err != nil {
									return peVal{}, true, err
								}
								_, resT, err := pe.tryEvalPrimitive(cb, cL, ast.OpAtan2, []peVal{cR})
								return resT, true, err
							},
						}, origL, origR), nil
					}
				}
				var rf float64
				if yf == 0.0 && xf == 0.0 {
					rf = 0.0
				} else {
					rf = math.Atan2(yf, xf)
				}
				return true, pePropagateScalaLitRange(peKnownFloat(fk, rf), recv, rhs), nil
			}
			if fk == KindFloatLit && (recv.polyCoerceFn != nil || rhs.polyCoerceFn != nil || recv.shape.Kind == KindInt || rhs.shape.Kind == KindInt) {
				if recv.shape.Kind == KindInt {
					re, err := pe.valToExpr(b, recv, false)
					if err != nil {
						return true, peVal{}, err
					}
					recv = peVal{shape: ScalarShape(KindFloatLit), hasExpr: true, expr: re, intPromoted: true}
				}
				if rhs.shape.Kind == KindInt {
					re, err := pe.valToExpr(b, rhs, false)
					if err != nil {
						return true, peVal{}, err
					}
					rhs = peVal{shape: ScalarShape(KindFloatLit), hasExpr: true, expr: re, intPromoted: true}
				}
				return true, pe.wrapPolyBinaryFloat(ast.OpAtan2, recv, rhs), nil
			}
			le, re, fkOut, err := pe.lowerBinaryNumericOperands(b, recv, rhs, false, fk)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: ScalarShape(fkOut), hasExpr: true, expr: pe.prim(ast.OpAtan2, le, re)}, nil

		case ast.OpFloorI32, ast.OpToI32:
			outSh := ScalarShape(KindInt)
			if recv.shape.Kind == KindInt {
				return true, recv, nil
			}
			fk, _, _ := unaryFloatKindAndCost(recv.shape.Kind)
			if recv.fault != FaultNone {
				return true, pe.makeUnaryFault(outSh, recv.fault, recv.faultMsg, recv, op), nil
			}
			if recv.isKnown {
				iv, df := evalFloatToI32(fk, recv.asF64(), op == ast.OpFloorI32)
				if df != FaultNone {
					return true, pe.makeUnaryFault(outSh, df, fmt.Sprintf("%s: argument %v out of i32 range", opName, recv.asF64()), recv, op), nil
				}
				return true, peKnownInt(iv), nil
			}
			if fk == KindFloatLit && recv.polyCoerceFn != nil {
				var err error
				recv, err = pe.coerceValToShape(b, recv, ScalarShape(KindFloat))
				if err != nil {
					return true, peVal{}, err
				}
			}
			re, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: pe.prim(op, re)}, nil

		case ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe:
			rhs := args[0]
			if !rhs.isNumeric() {
				return true, peVal{}, fmt.Errorf("%s: expected numeric right-hand operand, got %s", opName, rhs.shape.String())
			}
			isInt, cmpFK, _, _, err := resolveBinaryNumericKind(dialect, recv.shape.Kind, rhs.shape.Kind, op)
			if err != nil {
				return true, peVal{}, err
			}
			if !isInt && (cmpFK == KindFloat || cmpFK == KindFloat64) {
				if recv.polyCoerceFn != nil {
					recv, err = pe.coerceValToShape(b, recv, ScalarShape(cmpFK))
					if err != nil {
						return true, peVal{}, err
					}
				}
				if rhs.polyCoerceFn != nil {
					rhs, err = pe.coerceValToShape(b, rhs, ScalarShape(cmpFK))
					if err != nil {
						return true, peVal{}, err
					}
				}
				if err := peCheckScalaLitRange(dialect, recv, cmpFK); err != nil {
					return true, peVal{}, err
				}
				if err := peCheckScalaLitRange(dialect, rhs, cmpFK); err != nil {
					return true, peVal{}, err
				}
			}
			outSh := ScalarShape(KindBool)
			if recv.fault != FaultNone || rhs.fault != FaultNone {
				msg := recv.faultMsg
				if msg == "" {
					msg = rhs.faultMsg
				}
				return true, pe.makeBinaryNumericFault(outSh, recv.fault|rhs.fault, msg, recv, rhs, isInt, cmpFK, op), nil
			}
			if recv.isKnown && rhs.isKnown {
				var ans bool
				if isInt {
					switch op {
					case ast.OpEq:
						ans = recv.i32 == rhs.i32
					case ast.OpNe:
						ans = recv.i32 != rhs.i32
					case ast.OpLt:
						ans = recv.i32 < rhs.i32
					case ast.OpGt:
						ans = recv.i32 > rhs.i32
					case ast.OpLe:
						ans = recv.i32 <= rhs.i32
					case ast.OpGe:
						ans = recv.i32 >= rhs.i32
					}
				} else {
					af, bf := recv.asF64(), rhs.asF64()
					switch op {
					case ast.OpEq:
						ans = af == bf
					case ast.OpNe:
						ans = af != bf
					case ast.OpLt:
						ans = af < bf
					case ast.OpGt:
						ans = af > bf
					case ast.OpLe:
						ans = af <= bf
					case ast.OpGe:
						ans = af >= bf
					}
				}
				return true, peKnownBool(ans), nil
			}
			le, re, _, err := pe.lowerBinaryNumericOperands(b, recv, rhs, isInt, cmpFK)
			if err != nil {
				return true, peVal{}, err
			}
			return true, peVal{shape: outSh, hasExpr: true, expr: b.bindConcrete("cmp", pe.prim(op, le, re), outSh)}, nil

		case ast.OpIota:
			if recv.shape.Kind != KindInt || !recv.isKnown || recv.fault != FaultNone {
				if recv.shape.Kind != KindInt {
					return true, peVal{}, fmt.Errorf("%s: receiver must be i32, got %s", opName, recv.shape.String())
				}
				if recv.fault != FaultNone {
					return true, peVal{}, &CompileTimeFaultError{Fault: recv.fault, Msg: recv.faultMsg}
				}
				return true, peVal{}, fmt.Errorf("%s: length must be a positive compile-time integer constant", opName)
			}
			n := int(recv.i32)
			if n < 1 {
				return true, peVal{}, fmt.Errorf("%s: length must be a positive integer, got %d", opName, n)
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
			return true, peVal{shape: sh, iotaLen: n, hasExpr: true, expr: pe.prim(ast.OpIota, astInt(n))}, nil
		}
	}

	if recv.shape.Kind == KindBool {
		switch op {
		case ast.OpEq, ast.OpNe:
			rhs := args[0]
			if rhs.shape.Kind != KindBool {
				return true, peVal{}, fmt.Errorf("%s on Bool expects Bool, got %s", opName, rhs.shape.String())
			}
			if recv.fault != FaultNone || rhs.fault != FaultNone {
				msg := recv.faultMsg
				if msg == "" {
					msg = rhs.faultMsg
				}
				return true, pe.makeBinarySimpleFault(ScalarShape(KindBool), recv.fault|rhs.fault, msg, recv, rhs, op), nil
			}
			if recv.isKnown && rhs.isKnown {
				eq := recv.b == rhs.b
				if op == ast.OpNe {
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
			boolSh := ScalarShape(KindBool)
			return true, peVal{shape: boolSh, hasExpr: true, expr: b.bindConcrete("beq", pe.prim(op, le, re), boolSh)}, nil

		case ast.OpNot:
			if recv.fault != FaultNone {
				return true, pe.makeUnaryFault(ScalarShape(KindBool), recv.fault, recv.faultMsg, recv, ast.OpNot), nil
			}
			if recv.isKnown {
				return true, peKnownBool(!recv.b), nil
			}
			re, err := pe.valToExpr(b, recv, false)
			if err != nil {
				return true, peVal{}, err
			}
			boolSh := ScalarShape(KindBool)
			return true, peVal{shape: boolSh, hasExpr: true, expr: b.bindConcrete("not", pe.prim(ast.OpNot, re), boolSh)}, nil

		case ast.OpAnd, ast.OpOr:
			rhs := args[0]
			if rhs.shape.Kind != KindBool {
				return true, peVal{}, fmt.Errorf("%s expects Bool, got %s", opName, rhs.shape.String())
			}
			// In Scala dialect, `a && b` has `select(a, b, false)` fault-masking semantics (§3.3, §6.2):
			// if `a` is `Known(false)` (or `Known(true)` for `||`), discard `b`'s `KnownFault`!
			if dialect == ast.DialectScala && recv.fault == FaultNone && recv.isKnown {
				if op == ast.OpAnd && !recv.b {
					return true, peKnownBool(false), nil
				}
				if op == ast.OpOr && recv.b {
					return true, peKnownBool(true), nil
				}
			}
			if recv.fault != FaultNone || rhs.fault != FaultNone {
				msg := recv.faultMsg
				if msg == "" {
					msg = rhs.faultMsg
				}
				return true, pe.makeBinarySimpleFault(ScalarShape(KindBool), recv.fault|rhs.fault, msg, recv, rhs, op), nil
			}
			if recv.isKnown && rhs.isKnown {
				if op == ast.OpAnd {
					return true, peKnownBool(recv.b && rhs.b), nil
				}
				return true, peKnownBool(recv.b || rhs.b), nil
			}
			if op == ast.OpAnd {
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
			boolSh := ScalarShape(KindBool)
			return true, peVal{shape: boolSh, hasExpr: true, expr: b.bindConcrete("log", pe.prim(op, le, re), boolSh)}, nil

		case ast.OpSelect:
			res, err := pe.evalSelect(b, recv, args[0], args[1])
			return true, res, err

		case ast.OpIf:
			res, err := pe.evalBranch(b, recv, args[0], args[1])
			return true, res, err
		}
	}

	if recv.shape.Kind == KindArray {
		res, handled, err := pe.tryEvalArrayPrimitive(b, recv, op, args)
		if handled {
			return true, res, err
		}
	}

	if (op == ast.OpEq || op == ast.OpNe) && len(args) == 1 && (recv.shape.Kind == KindPair || recv.shape.Kind == KindShape) {
		res, err := pe.evalStructuralEq(b, recv, args[0], op == ast.OpNe, opName)
		return true, res, err
	}

	return false, peVal{}, nil
}

func (pe *partialEvaluator) evalShapeCopy(b *peBuilder, recv peVal, fields []string, vals []peVal) (peVal, error) {
	sd, ok := pe.shapes[recv.shape.ShapeName]
	if !ok {
		return peVal{}, fmt.Errorf("unknown shape %q", recv.shape.ShapeName)
	}
	nextFields := make([]peVal, len(sd.Slots))
	copy(nextFields, recv.fields)
	for i, kw := range fields {
		idx := recv.shape.SlotIndex(kw)
		if idx < 0 {
			return peVal{}, fmt.Errorf("case class %s has no field %q in .copy(...)", sd.Name, kw)
		}
		nextFields[idx] = vals[i]
	}
	return pe.constructShape(b, sd.Name, nextFields)
}

func peIsAllKnownPureFloat(v peVal) bool {
	if v.fault != FaultNone {
		return false
	}
	switch v.shape.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		return v.isKnown
	case KindPair:
		return v.left != nil && v.right != nil && peIsAllKnownPureFloat(*v.left) && peIsAllKnownPureFloat(*v.right)
	case KindShape:
		for _, f := range v.fields {
			if !peIsAllKnownPureFloat(f) {
				return false
			}
		}
		return true
	case KindArray:
		if len(v.knownElems) != v.shape.ArrayLen {
			return false
		}
		for _, e := range v.knownElems {
			if !peIsAllKnownPureFloat(e) {
				return false
			}
		}
		return true
	}
	return false
}

func collectKnownPureFloatLeaves(v peVal, out *[]float64) {
	switch v.shape.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		*out = append(*out, v.f64)
	case KindPair:
		collectKnownPureFloatLeaves(*v.left, out)
		collectKnownPureFloatLeaves(*v.right, out)
	case KindShape:
		for _, f := range v.fields {
			collectKnownPureFloatLeaves(f, out)
		}
	case KindArray:
		for _, e := range v.knownElems {
			collectKnownPureFloatLeaves(e, out)
		}
	}
}

func (pe *partialEvaluator) evalSolves(b *peBuilder, xVal, tolVal, q peVal, opName string) (peVal, error) {
	dialect := pe.dialect()
	if !q.isQuot || len(q.quotParams) != 1 {
		return peVal{}, fmt.Errorf("%s: expects a 1-parameter residual closure", opName)
	}
	var capShapes []Shape
	for _, cv := range q.quotCapt {
		capShapes = append(capShapes, cv.shape)
	}
	if q.quotHasSelf && q.quotSelf != nil {
		capShapes = append(capShapes, q.quotSelf.shape)
	}
	fk, _, unifiedX, err := ValidateSolvesShape(dialect, xVal.shape, tolVal.shape, false, capShapes...)
	if err != nil {
		return peVal{}, err
	}
	if shapeHasFloatLit(unifiedX) {
		probeB := newPEBuilder(&pe.nextVarID, pe.usedNames)
		pSym := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: "pe_solves_probe"}, unifiedX)
		savedSteps, savedTrip, savedDis := pe.steps, pe.tripProduct, pe.disableKnownFold
		pe.tripProduct = 1
		pe.disableKnownFold = true
		probeOut, probeErr := pe.execQuot(probeB, q, []peVal{pSym}, opName)
		probeB.discarded = true
		pe.steps, pe.tripProduct, pe.disableKnownFold = savedSteps, savedTrip, savedDis
		if probeErr != nil {
			return peVal{}, probeErr
		}
		if probeOut.isQuot {
			return peVal{}, fmt.Errorf("%s: residual closure cannot return a closure", opName)
		}
		uX, uFK, uErr := UnifySolvesResidualShape(dialect, unifiedX, probeOut.shape)
		if uErr != nil {
			return peVal{}, uErr
		}
		unifiedX = uX
		fk = uFK
	}
	xCoerced, err := pe.coerceValToShape(b, xVal, unifiedX)
	if err != nil {
		return peVal{}, err
	}
	tolCoerced, err := pe.coerceValToShape(b, tolVal, ScalarShape(fk))
	if err != nil {
		return peVal{}, err
	}

	// Build residual closure AST symbolically (both to validate residual shape & for dynamic / AD emission).
	buildResidualBlock := func(tb *peBuilder, targetXSh Shape, allowLazyFault bool) (ast.Expr, Shape, error) {
		pName := tb.freshName("s")
		subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
		pVal := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pName}, targetXSh)
		savedTrip := pe.tripProduct
		pe.tripProduct = 1
		bodyOut, err := pe.execQuot(subB, q, []peVal{pVal}, opName)
		pe.tripProduct = savedTrip
		if err != nil {
			subB.discarded = true
			return ast.Expr{}, Shape{}, err
		}
		if bodyOut.isQuot {
			subB.discarded = true
			return ast.Expr{}, Shape{}, fmt.Errorf("%s: residual closure cannot return a closure", opName)
		}
		if err := CheckSolvesResidualShape(dialect, targetXSh, bodyOut.shape); err != nil {
			subB.discarded = true
			return ast.Expr{}, Shape{}, err
		}
		bodyCoerced, err := pe.coerceValToShape(subB, bodyOut, targetXSh)
		if err != nil {
			subB.discarded = true
			return ast.Expr{}, Shape{}, err
		}
		resExpr, err := pe.valToExpr(subB, bodyCoerced, allowLazyFault)
		if err != nil {
			subB.discarded = true
			return ast.Expr{}, Shape{}, err
		}
		return astBlock([]string{pName}, subB.finish(resExpr)), targetXSh, nil
	}

	// Fold `OpSolves` to a `Known` constant whenever `x`, `resTol`, and `r(x)` are all compile-time `Known`
	// pure-float constants (0 dynamic/active dependencies, preserving polymorphic `KindFloatLit` for `val Root` and AD!).
	if !pe.disableKnownFold && peIsAllKnownPureFloat(xCoerced) && tolCoerced.isKnown && tolCoerced.fault == FaultNone {
		foldB := newPEBuilder(&pe.nextVarID, pe.usedNames)
		foldB.isFoldAttempt = true
		savedTrip := pe.tripProduct
		pe.tripProduct = 1
		resKnown, kErr := pe.execQuot(foldB, q, []peVal{xCoerced}, opName)
		pe.tripProduct = savedTrip
		hasResidualAssigns := len(foldB.assigns) > 0
		foldB.discarded = true
		if kErr != nil {
			return peVal{}, kErr
		}
		if err := CheckSolvesResidualShape(dialect, unifiedX, resKnown.shape); err != nil {
			return peVal{}, err
		}
		if !hasResidualAssigns {
			resKnown, err = pe.coerceValToShape(foldB, resKnown, unifiedX)
			if err != nil {
				return peVal{}, err
			}
			if mf, fmsg := firstFaultInVal(resKnown); mf != FaultNone {
				concFK0, _, concX0, cErr := ValidateSolvesShape(dialect, unifiedX, ScalarShape(fk), true, capShapes...)
				if cErr != nil {
					return peVal{}, cErr
				}
				origX, err := pe.coerceValToShape(b, xCoerced, concX0)
				if err != nil {
					return peVal{}, err
				}
				origTol, err := pe.coerceValToShape(b, tolCoerced, ScalarShape(concFK0))
				if err != nil {
					return peVal{}, err
				}
				return peAttachLazyExprToFaultVal(peFaultWithShape(unifiedX, mf, fmsg), func(fb *peBuilder) (ast.Expr, error) {
					xe, err := pe.valToExpr(fb, origX, true)
					if err != nil {
						return ast.Expr{}, err
					}
					te, err := pe.valToExpr(fb, origTol, true)
					if err != nil {
						return ast.Expr{}, err
					}
					blk, _, err := buildResidualBlock(fb, concX0, true)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(ast.OpSolves, xe, te, blk), nil
				}), nil
			}
			if peIsAllKnownPureFloat(resKnown) {
				tolF := tolCoerced.f64
				var rLeaves []float64
				collectKnownPureFloatLeaves(resKnown, &rLeaves)
				converged := tolF >= 0.0
				for _, ri := range rLeaves {
					if math.IsNaN(ri) || math.IsInf(ri, 0) || !(math.Abs(ri) <= tolF) {
						converged = false
						break
					}
				}
				if converged {
					return xCoerced, nil
				}
				concFK0, _, concX0, cErr := ValidateSolvesShape(dialect, unifiedX, ScalarShape(fk), true, capShapes...)
				if cErr != nil {
					return peVal{}, cErr
				}
				origX, err := pe.coerceValToShape(b, xCoerced, concX0)
				if err != nil {
					return peVal{}, err
				}
				origTol, err := pe.coerceValToShape(b, tolCoerced, ScalarShape(concFK0))
				if err != nil {
					return peVal{}, err
				}
				return peAttachLazyExprToFaultVal(peFaultWithShape(unifiedX, FaultNoConverge, "solves residual exceeded resTol"), func(fb *peBuilder) (ast.Expr, error) {
					xe, err := pe.valToExpr(fb, origX, true)
					if err != nil {
						return ast.Expr{}, err
					}
					te, err := pe.valToExpr(fb, origTol, true)
					if err != nil {
						return ast.Expr{}, err
					}
					blk, _, err := buildResidualBlock(fb, concX0, true)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(ast.OpSolves, xe, te, blk), nil
				}), nil
			}
		}
	}

	// When `unifiedX` remains polymorphic (`KindFloatLit` leaves, e.g. `(3.0).solves(1e-4) { s => s - n }`
	// whose residual captures only `I32`/`Bool`) and neither `x` nor `resTol` has an unconditional fault,
	// defer `F32` vs `F64` specialization until surrounding context requests a concrete float precision!
	if shapeHasFloatLit(unifiedX) {
		mx, _ := firstFaultInVal(xCoerced)
		if mx == FaultNone && tolCoerced.fault == FaultNone {
			origX, origTol := xCoerced, tolCoerced
			return pe.makePolymorphicCompositeVal(
				unifiedX,
				func(targetFK Kind) error {
					if err := peCheckScalaLitRangeTreeForKind(dialect, origX, targetFK); err != nil {
						return err
					}
					return peCheckScalaLitRange(dialect, origTol, targetFK)
				},
				func(cb *peBuilder, targetFK Kind, allowLazyFault bool) (ast.Expr, error) {
					targetXSh := specializeShapeFloatLitsToKind(unifiedX, targetFK)
					xT, err := pe.coerceValToShape(cb, origX, targetXSh)
					if err != nil {
						return ast.Expr{}, err
					}
					tolT, err := pe.coerceValToShape(cb, origTol, ScalarShape(targetFK))
					if err != nil {
						return ast.Expr{}, err
					}
					xe, err := pe.valToExpr(cb, xT, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					te, err := pe.valToExpr(cb, tolT, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					blk, _, err := buildResidualBlock(cb, targetXSh, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(ast.OpSolves, xe, te, blk), nil
				},
			), nil
		}
	}

	// Dynamic `x` / `resTol` / captures (or pre-AD lowering): emit concrete `OpSolves` AST node.
	concFK, _, concX, err := ValidateSolvesShape(dialect, unifiedX, ScalarShape(fk), true, capShapes...)
	if err != nil {
		return peVal{}, err
	}
	xConc, err := pe.coerceValToShape(b, xCoerced, concX)
	if err != nil {
		return peVal{}, err
	}
	tolConc, err := pe.coerceValToShape(b, tolCoerced, ScalarShape(concFK))
	if err != nil {
		return peVal{}, err
	}
	if mf, fmsg := firstFaultInVal(xConc); mf != FaultNone {
		origX, origTol := xConc, tolConc
		return peAttachLazyExprToFaultVal(peFaultWithShape(concX, mf|tolConc.fault, fmsg), func(fb *peBuilder) (ast.Expr, error) {
			xe, err := pe.valToExpr(fb, origX, true)
			if err != nil {
				return ast.Expr{}, err
			}
			te, err := pe.valToExpr(fb, origTol, true)
			if err != nil {
				return ast.Expr{}, err
			}
			blk, _, err := buildResidualBlock(fb, concX, true)
			if err != nil {
				return ast.Expr{}, err
			}
			return pe.prim(ast.OpSolves, xe, te, blk), nil
		}), nil
	}
	if tolConc.fault != FaultNone {
		origX, origTol := xConc, tolConc
		return peAttachLazyExprToFaultVal(peFaultWithShape(concX, tolConc.fault, tolConc.faultMsg), func(fb *peBuilder) (ast.Expr, error) {
			xe, err := pe.valToExpr(fb, origX, true)
			if err != nil {
				return ast.Expr{}, err
			}
			te, err := pe.valToExpr(fb, origTol, true)
			if err != nil {
				return ast.Expr{}, err
			}
			blk, _, err := buildResidualBlock(fb, concX, true)
			if err != nil {
				return ast.Expr{}, err
			}
			return pe.prim(ast.OpSolves, xe, te, blk), nil
		}), nil
	}
	resBlk, _, err := buildResidualBlock(b, concX, false)
	if err != nil {
		return peVal{}, err
	}
	xe, err := pe.valToExpr(b, xConc, false)
	if err != nil {
		return peVal{}, err
	}
	te, err := pe.valToExpr(b, tolConc, false)
	if err != nil {
		return peVal{}, err
	}
	return peDynamicFromExpr(b, pe.prim(ast.OpSolves, xe, te, resBlk), concX), nil
}

func (pe *partialEvaluator) evalStructuralEq(b *peBuilder, lhs, rhs peVal, isNe bool, opName string) (peVal, error) {
	u, ok := UnifyShapes(lhs.shape, rhs.shape)
	if !ok {
		return peVal{}, fmt.Errorf("%s: incompatible types %s and %s", opName, lhs.shape.String(), rhs.shape.String())
	}
	lc, err := pe.coerceValToShape(b, lhs, u)
	if err != nil {
		return peVal{}, err
	}
	rc, err := pe.coerceValToShape(b, rhs, u)
	if err != nil {
		return peVal{}, err
	}
	var eqRec func(x, y peVal) (peVal, error)
	eqRec = func(x, y peVal) (peVal, error) {
		switch x.shape.Kind {
		case KindInt, KindBool, KindFloat, KindFloat64, KindFloatLit:
			_, res, err := pe.tryEvalPrimitive(b, x, ast.OpEq, []peVal{y})
			return res, err
		case KindPair:
			x = ensurePairChildren(b, x)
			y = ensurePairChildren(b, y)
			lEq, err := eqRec(*x.left, *y.left)
			if err != nil {
				return peVal{}, err
			}
			rEq, err := eqRec(*x.right, *y.right)
			if err != nil {
				return peVal{}, err
			}
			_, both, err := pe.tryEvalPrimitive(b, lEq, ast.OpAnd, []peVal{rEq})
			return both, err
		case KindShape:
			cur := peKnownBool(true)
			for i := range x.fields {
				fEq, err := eqRec(x.fields[i], y.fields[i])
				if err != nil {
					return peVal{}, err
				}
				if i == 0 {
					cur = fEq
				} else {
					_, cur, err = pe.tryEvalPrimitive(b, cur, ast.OpAnd, []peVal{fEq})
					if err != nil {
						return peVal{}, err
					}
				}
			}
			return cur, nil
		default:
			return peVal{}, fmt.Errorf("%s is not supported on %s", opName, x.shape.String())
		}
	}
	eqVal, err := eqRec(lc, rc)
	if err != nil {
		return peVal{}, err
	}
	if isNe {
		_, neVal, err := pe.tryEvalPrimitive(b, eqVal, ast.OpNot, nil)
		return neVal, err
	}
	return eqVal, nil
}

func (pe *partialEvaluator) makeBinaryNumericFault(
	outSh Shape,
	mask FaultMask,
	msg string,
	lhs, rhs peVal,
	isInt bool,
	fk Kind,
	op ast.PrimOp,
) peVal {
	fv := peFaultWithShape(outSh, mask, msg)
	origL, origR := lhs, rhs
	fv.faultLazyExpr = func(fb *peBuilder) (ast.Expr, error) {
		le, re, _, err := pe.lowerBinaryNumericOperandsMode(fb, origL, origR, isInt, fk, true)
		if err != nil {
			return ast.Expr{}, err
		}
		return pe.prim(op, le, re), nil
	}
	return fv
}

func (pe *partialEvaluator) makeBinarySimpleFault(
	outSh Shape,
	mask FaultMask,
	msg string,
	lhs, rhs peVal,
	op ast.PrimOp,
) peVal {
	fv := peFaultWithShape(outSh, mask, msg)
	origL, origR := lhs, rhs
	fv.faultLazyExpr = func(fb *peBuilder) (ast.Expr, error) {
		le, err := pe.valToExpr(fb, origL, true)
		if err != nil {
			return ast.Expr{}, err
		}
		re, err := pe.valToExpr(fb, origR, true)
		if err != nil {
			return ast.Expr{}, err
		}
		return pe.prim(op, le, re), nil
	}
	return fv
}

func (pe *partialEvaluator) makeUnaryFault(
	outSh Shape,
	mask FaultMask,
	msg string,
	recv peVal,
	op ast.PrimOp,
) peVal {
	fv := peFaultWithShape(outSh, mask, msg)
	origRecv := recv
	fv.faultLazyExpr = func(fb *peBuilder) (ast.Expr, error) {
		re, err := pe.valToExpr(fb, origRecv, true)
		if err != nil {
			return ast.Expr{}, err
		}
		return pe.prim(op, re), nil
	}
	return fv
}

func (pe *partialEvaluator) lowerBinaryNumericOperands(
	b *peBuilder,
	lhs, rhs peVal,
	isInt bool,
	fk Kind,
) (ast.Expr, ast.Expr, Kind, error) {
	return pe.lowerBinaryNumericOperandsMode(b, lhs, rhs, isInt, fk, false)
}

func (pe *partialEvaluator) lowerBinaryNumericOperandsMode(
	b *peBuilder,
	lhs, rhs peVal,
	isInt bool,
	fk Kind,
	allowLazyFault bool,
) (ast.Expr, ast.Expr, Kind, error) {
	if !isInt && (lhs.intPromoted || rhs.intPromoted) {
		switch fk {
		case KindFloat, KindFloat64:
			if lhs.intPromoted {
				var err error
				lhs, err = pe.coerceValToShape(b, lhs, ScalarShape(fk))
				if err != nil {
					return ast.Expr{}, ast.Expr{}, fk, err
				}
			}
			if rhs.intPromoted {
				var err error
				rhs, err = pe.coerceValToShape(b, rhs, ScalarShape(fk))
				if err != nil {
					return ast.Expr{}, ast.Expr{}, fk, err
				}
			}
		case KindFloatLit:
			if lhs.intPromoted && rhs.shape.Kind == KindInt && rhs.isKnown && rhs.fault == FaultNone {
				rhs = peKnownFloat(KindFloatLit, float64(rhs.i32))
				re, err := pe.valToExpr(b, rhs, allowLazyFault)
				if err != nil {
					return ast.Expr{}, ast.Expr{}, fk, err
				}
				return lhs.expr, re, KindFloatLit, nil
			}
			if rhs.intPromoted && lhs.shape.Kind == KindInt && lhs.isKnown && lhs.fault == FaultNone {
				lhs = peKnownFloat(KindFloatLit, float64(lhs.i32))
				le, err := pe.valToExpr(b, lhs, allowLazyFault)
				if err != nil {
					return ast.Expr{}, ast.Expr{}, fk, err
				}
				return le, rhs.expr, KindFloatLit, nil
			}
			if lhs.intPromoted && !rhs.intPromoted && rhs.shape.Kind == KindFloatLit {
				re, err := pe.valToExpr(b, rhs, allowLazyFault)
				if err != nil {
					return ast.Expr{}, ast.Expr{}, fk, err
				}
				return lhs.expr, re, KindFloatLit, nil
			}
			if rhs.intPromoted && !lhs.intPromoted && lhs.shape.Kind == KindFloatLit {
				le, err := pe.valToExpr(b, lhs, allowLazyFault)
				if err != nil {
					return ast.Expr{}, ast.Expr{}, fk, err
				}
				return le, rhs.expr, KindFloatLit, nil
			}
			// Both operands are dynamic `i32` expressions in AST; specialize to default `f32`.
			fk = KindFloat
			if lhs.intPromoted {
				var err error
				lhs, err = pe.coerceValToShape(b, lhs, ScalarShape(KindFloat))
				if err != nil {
					return ast.Expr{}, ast.Expr{}, fk, err
				}
			}
			if rhs.intPromoted {
				var err error
				rhs, err = pe.coerceValToShape(b, rhs, ScalarShape(KindFloat))
				if err != nil {
					return ast.Expr{}, ast.Expr{}, fk, err
				}
			}
		}
	}
	if !isInt && (fk == KindFloat || fk == KindFloat64) {
		if lhs.polyCoerceFn != nil {
			var err error
			lhs, err = pe.coerceValToShape(b, lhs, ScalarShape(fk))
			if err != nil {
				return ast.Expr{}, ast.Expr{}, fk, err
			}
		}
		if rhs.polyCoerceFn != nil {
			var err error
			rhs, err = pe.coerceValToShape(b, rhs, ScalarShape(fk))
			if err != nil {
				return ast.Expr{}, ast.Expr{}, fk, err
			}
		}
	}
	le, err := pe.valToExpr(b, lhs, allowLazyFault)
	if err != nil {
		return ast.Expr{}, ast.Expr{}, fk, err
	}
	re, err := pe.valToExpr(b, rhs, allowLazyFault)
	if err != nil {
		return ast.Expr{}, ast.Expr{}, fk, err
	}
	return le, re, fk, nil
}

func (pe *partialEvaluator) evalSelect(b *peBuilder, cond, tVal, fVal peVal) (peVal, error) {
	selName := ast.OpSelect.Format(pe.dialect())
	if tVal.isQuot || fVal.isQuot {
		return peVal{}, fmt.Errorf("%s: cannot select over block closures (use %s)", selName, ast.OpIf.Format(pe.dialect()))
	}
	if tVal.shape.Kind == KindArray || fVal.shape.Kind == KindArray || shapeHasArray(tVal.shape) || shapeHasArray(fVal.shape) {
		return peVal{}, fmt.Errorf("%s: non-register array types %s vs %s", selName, tVal.shape.String(), fVal.shape.String())
	}
	uShape, ok := unifySelectShapes(tVal.shape, fVal.shape)
	if !ok {
		return peVal{}, fmt.Errorf("%s: mismatched types %s vs %s", selName, tVal.shape.String(), fVal.shape.String())
	}
	makeLazySelectExpr := func(cVal, tvVal, fvVal peVal) func(*peBuilder) (ast.Expr, error) {
		return func(fb *peBuilder) (ast.Expr, error) {
			tvC, err := pe.coerceForSelect(fb, tvVal, uShape, !fvVal.intPromoted)
			if err != nil {
				return ast.Expr{}, err
			}
			fvC, err := pe.coerceForSelect(fb, fvVal, uShape, !tvVal.intPromoted)
			if err != nil {
				return ast.Expr{}, err
			}
			ce, err := pe.valToExpr(fb, cVal, true)
			if err != nil {
				return ast.Expr{}, err
			}
			cAtom := fb.bind("sc", ce)
			te, err := pe.valToExpr(fb, tvC, true)
			if err != nil {
				return ast.Expr{}, err
			}
			fe, err := pe.valToExpr(fb, fvC, true)
			if err != nil {
				return ast.Expr{}, err
			}
			return pe.prim(ast.OpSelect, cAtom, te, fe), nil
		}
	}
	// If `cond` itself is tainted by `KnownFault`, taint propagates unconditionally (`cond.fault | ...`).
	if cond.fault != FaultNone {
		return peAttachLazyExprToFaultVal(peFaultWithShape(uShape, cond.fault, cond.faultMsg), makeLazySelectExpr(cond, tVal, fVal)), nil
	}
	// `Known(bool)` specialization: discard the unselected arm and any `KnownFault` inside it!
	if cond.isKnown {
		if cond.b {
			return pe.coerceForSelect(b, tVal, uShape, false)
		}
		return pe.coerceForSelect(b, fVal, uShape, false)
	}
	tv, err := pe.coerceForSelect(b, tVal, uShape, !fVal.intPromoted)
	if err != nil {
		return peVal{}, err
	}
	fv, err := pe.coerceForSelect(b, fVal, uShape, !tVal.intPromoted)
	if err != nil {
		return peVal{}, err
	}
	// Dynamic condition: if any leaf of either arm carries a compile-time `KnownFault`, that `KnownFault` remains live
	// behind a dynamic branchless `select` condition.
	if pe.opts.KeepDynamicSelectFaults {
		tf, _ := firstFaultInVal(tv)
		ff, _ := firstFaultInVal(fv)
		if tf != FaultNone || ff != FaultNone {
			e, err := makeLazySelectExpr(cond, tVal, fVal)(b)
			if err != nil {
				return peVal{}, err
			}
			return peDynamicFromExpr(b, e, uShape), nil
		}
	}
	if mf, fmsg := firstFaultInVal(tv); mf != FaultNone {
		mf2, _ := firstFaultInVal(fv)
		return peAttachLazyExprToFaultVal(peFaultWithShape(uShape, mf|mf2, fmsg), makeLazySelectExpr(cond, tVal, fVal)), nil
	}
	if mf, fmsg := firstFaultInVal(fv); mf != FaultNone {
		return peAttachLazyExprToFaultVal(peFaultWithShape(uShape, mf, fmsg), makeLazySelectExpr(cond, tVal, fVal)), nil
	}
	condExpr, err := pe.valToExpr(b, cond, false)
	if err != nil {
		return peVal{}, err
	}
	condAtom := b.bind("sc", condExpr)
	te, err := pe.valToExpr(b, tv, false)
	if err != nil {
		return peVal{}, err
	}
	fe, err := pe.valToExpr(b, fv, false)
	if err != nil {
		return peVal{}, err
	}
	return peDynamicFromExpr(b, pe.prim(ast.OpSelect, condAtom, te, fe), uShape), nil
}

func unifyBranchShapes(dialect ast.SyntaxDialect, a, b Shape) (Shape, bool) {
	if (IsFloatKind(a.Kind) && b.Kind == KindInt) || (a.Kind == KindInt && IsFloatKind(b.Kind)) {
		_, fk, _, _, err := resolveBinaryNumericKind(dialect, a.Kind, b.Kind, ast.OpIf)
		if err == nil {
			return ScalarShape(fk), true
		}
	}
	return UnifyShapes(a, b)
}

func (pe *partialEvaluator) evalBranch(b *peBuilder, cond, tQ, fQ peVal) (peVal, error) {
	dialect := pe.dialect()
	ifName := ast.OpIf.Format(dialect)
	if !tQ.isQuot || !fQ.isQuot || len(tQ.quotParams) != 0 || len(fQ.quotParams) != 0 {
		return peVal{}, fmt.Errorf("%s: expects two 0-parameter blocks", ifName)
	}

	if cond.fault != FaultNone {
		tb := newPEBuilder(&pe.nextVarID, pe.usedNames)
		fb := newPEBuilder(&pe.nextVarID, pe.usedNames)
		tv, err := pe.execQuot(tb, tQ, nil, ifName)
		tb.discarded = true
		if err != nil {
			return peVal{}, err
		}
		fv, err := pe.execQuot(fb, fQ, nil, ifName)
		fb.discarded = true
		if err != nil {
			return peVal{}, err
		}
		if tv.isQuot || fv.isQuot {
			return peVal{}, fmt.Errorf("%s: cannot return a block closure", ifName)
		}
		uShape, ok := unifyBranchShapes(dialect, tv.shape, fv.shape)
		if !ok {
			return peVal{}, fmt.Errorf("%s: arm return type mismatch %s vs %s", ifName, tv.shape.String(), fv.shape.String())
		}
		origCond, origTQ, origFQ := cond, tQ, fQ
		return peAttachLazyExprToFaultVal(peFaultWithShape(uShape, cond.fault, cond.faultMsg), func(lazyB *peBuilder) (ast.Expr, error) {
			tb2 := newPEBuilder(&pe.nextVarID, pe.usedNames)
			tv2, err := pe.execQuot(tb2, origTQ, nil, ifName)
			if err != nil {
				return ast.Expr{}, err
			}
			fb2 := newPEBuilder(&pe.nextVarID, pe.usedNames)
			fv2, err := pe.execQuot(fb2, origFQ, nil, ifName)
			if err != nil {
				return ast.Expr{}, err
			}
			tProm, fProm := tv2.intPromoted, fv2.intPromoted
			tv2, err = pe.coerceForSelect(tb2, tv2, uShape, !fProm)
			if err != nil {
				return ast.Expr{}, err
			}
			fv2, err = pe.coerceForSelect(fb2, fv2, uShape, !tProm)
			if err != nil {
				return ast.Expr{}, err
			}
			ce, err := pe.valToExpr(lazyB, origCond, true)
			if err != nil {
				return ast.Expr{}, err
			}
			te, err := pe.valToExpr(tb2, tv2, true)
			if err != nil {
				return ast.Expr{}, err
			}
			fe, err := pe.valToExpr(fb2, fv2, true)
			if err != nil {
				return ast.Expr{}, err
			}
			return pe.prim(ast.OpIf, ce,
				astBlock(nil, tb2.finish(te)),
				astBlock(nil, fb2.finish(fe)),
			), nil
		}), nil
	}

	// `Known(bool)` specialization: evaluate only the chosen arm in `b` (type-checking the unchosen arm in a scratch builder)!
	if cond.isKnown {
		chosenQ, unchosenQ := fQ, tQ
		if cond.b {
			chosenQ, unchosenQ = tQ, fQ
		}
		savedSteps := pe.steps
		scratchB := newPEBuilder(&pe.nextVarID, pe.usedNames)
		unchosenVal, err := pe.execQuot(scratchB, unchosenQ, nil, ifName)
		scratchB.discarded = true
		pe.steps = savedSteps
		if err != nil {
			return peVal{}, err
		}
		if unchosenVal.isQuot {
			return peVal{}, fmt.Errorf("%s: cannot return a block closure", ifName)
		}
		chosenVal, err := pe.execQuot(b, chosenQ, nil, ifName)
		if err != nil {
			return peVal{}, err
		}
		if chosenVal.isQuot {
			return peVal{}, fmt.Errorf("%s: cannot return a block closure", ifName)
		}
		uShape, ok := unifyBranchShapes(dialect, chosenVal.shape, unchosenVal.shape)
		if !ok {
			return peVal{}, fmt.Errorf("%s: arm return type mismatch %s vs %s",
				ifName, chosenVal.shape.String(), unchosenVal.shape.String())
		}
		return pe.coerceForSelect(b, chosenVal, uShape, false)
	}

	// Dynamic conditional branch: partially evaluate each arm inside its own lexical block builder.
	tb := newPEBuilder(&pe.nextVarID, pe.usedNames)
	tv, err := pe.execQuot(tb, tQ, nil, ifName)
	if err != nil {
		return peVal{}, err
	}
	fb := newPEBuilder(&pe.nextVarID, pe.usedNames)
	fv, err := pe.execQuot(fb, fQ, nil, ifName)
	if err != nil {
		return peVal{}, err
	}
	if tv.isQuot || fv.isQuot {
		return peVal{}, fmt.Errorf("%s: cannot return a block closure", ifName)
	}
	uShape, ok := unifyBranchShapes(dialect, tv.shape, fv.shape)
	if !ok {
		return peVal{}, fmt.Errorf("%s: arm return type mismatch %s vs %s", ifName, tv.shape.String(), fv.shape.String())
	}
	tOrigProm, fOrigProm := tv.intPromoted, fv.intPromoted
	tv, err = pe.coerceForSelect(tb, tv, uShape, !fOrigProm)
	if err != nil {
		return peVal{}, err
	}
	fv, err = pe.coerceForSelect(fb, fv, uShape, !tOrigProm)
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
	brExpr := pe.prim(ast.OpIf, condExpr,
		astBlock(nil, tb.finish(te)),
		astBlock(nil, fb.finish(fe)),
	)
	return peDynamicFromExpr(b, brExpr, uShape), nil
}

func (pe *partialEvaluator) populateDynamicFixedArrayElems(pv peVal) peVal {
	const maxUnrollFixedArr = 1024
	switch pv.shape.Kind {
	case KindArray:
		if pv.shape.ArrayLen > 0 && pv.shape.ArrayLen <= maxUnrollFixedArr && len(pv.knownElems) == 0 && pv.hasExpr {
			n := pv.shape.ArrayLen
			elSh := *pv.shape.Elem
			elems := make([]peVal, n)
			for k := 0; k < n; k++ {
				el := peMakeDynamicParam(pe.prim(ast.OpAt, pv.expr, astInt(k)), elSh)
				elems[k] = pe.populateDynamicFixedArrayElems(el)
			}
			pv.knownElems = elems
		}
	case KindPair:
		if pv.left != nil && pv.right != nil {
			l := pe.populateDynamicFixedArrayElems(*pv.left)
			r := pe.populateDynamicFixedArrayElems(*pv.right)
			pv.left = &l
			pv.right = &r
		}
	case KindShape:
		if len(pv.fields) > 0 {
			flds := make([]peVal, len(pv.fields))
			for i, f := range pv.fields {
				flds[i] = pe.populateDynamicFixedArrayElems(f)
			}
			pv.fields = flds
		}
	}
	return pv
}

func (pe *partialEvaluator) pullElemAt(b *peBuilder, arr peVal, idx int) (peVal, error) {
	if arr.iotaLen > 0 {
		return peKnownInt(int32(idx)), nil
	}
	if arr.pull != nil {
		pv := arr.pull
		switch pv.kind {
		case pePullMap:
			return pe.execQuot(b, pv.q, []peVal{pv.elems[idx]}, ast.OpMap.Format(pe.dialect()))
		case pePullZip:
			return pe.execQuot(b, pv.q, []peVal{pv.elems[idx], pv.elemsB[idx]}, ast.OpWithMap.Format(pe.dialect()))
		}
	}
	if idx < len(arr.knownElems) {
		return arr.knownElems[idx], nil
	}
	if pe.opts.UnrollDynamicFixedArrays && arr.shape.Kind == KindArray && arr.shape.ArrayLen > 0 {
		ae, err := pe.valToExpr(b, arr, false)
		if err != nil {
			return peVal{}, err
		}
		return pe.populateDynamicFixedArrayElems(peMakeDynamicParam(pe.prim(ast.OpAt, ae, astInt(idx)), *arr.shape.Elem)), nil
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
				eOp := e.EffectiveOp()
				if eOp == ast.OpFoldLeft && len(e.Args) == 2 && e.Args[1].Kind == ast.ExprBlock && e.Args[1].BlockBody != nil {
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
				if eOp == ast.OpNone && e.Selector != "" {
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
	if e.Kind == ast.ExprSend {
		switch e.EffectiveOp() {
		case ast.OpIota:
			if len(e.Args) == 0 && e.Receiver != nil && e.Receiver.Kind == ast.ExprInt {
				if e.Receiver.IntVal > 0 && e.Receiver.IntVal <= maxKnownArrayMaterialize {
					return int(e.Receiver.IntVal), true
				}
			}
		case ast.OpArrLit:
			if len(e.Args) > 0 && len(e.Args) <= maxKnownArrayMaterialize {
				return len(e.Args), true
			}
		}
	}
	if e.Kind == ast.ExprIdent && e.IsConst {
		if cv, err := pe.evalConst(e.Sym); err == nil && cv.shape.Kind == KindArray && cv.shape.ArrayLen > 0 {
			return cv.shape.ArrayLen, true
		}
	}
	return 0, false
}

func (pe *partialEvaluator) tryEvalArrayPrimitive(b *peBuilder, recv peVal, op ast.PrimOp, args []peVal) (peVal, bool, error) {
	dialect := pe.dialect()
	opName := op.Format(dialect)
	if pe.opts.ForbidRuntimeBufferLoops {
		if recv.shape.ArrayLen == 0 && recv.shape.DimSym != "" && op != ast.OpSize && op != ast.OpAt {
			return peVal{}, true, fmt.Errorf("cannot apply per-thread %q to runtime-sized .lay Buffer %s inside a .lam ply; only read-only %q and %q are allowed",
				opName, recv.shape.String(), ast.OpAt.Format(dialect), ast.OpSize.Format(dialect))
		}
		if (op == ast.OpWithMap || op == ast.OpZip) && len(args) >= 1 && args[0].shape.Kind == KindArray && args[0].shape.ArrayLen == 0 && args[0].shape.DimSym != "" {
			return peVal{}, true, fmt.Errorf("cannot apply per-thread %q to runtime-sized .lay Buffer %s inside a .lam ply",
				opName, args[0].shape.String())
		}
	}
	switch op {
	case ast.OpSize:
		makeLenFault := func(fm FaultMask, fmsg string, origRecv peVal, faultIdx int) peVal {
			arrLen := origRecv.shape.ArrayLen
			if arrLen <= 0 {
				if ctLen, ok := origRecv.compileTimeLen(); ok {
					arrLen = ctLen
				}
			}
			return peAttachLazyExprToFaultVal(peFaultWithShape(ScalarShape(KindInt), fm, fmsg), func(fb *peBuilder) (ast.Expr, error) {
				if arrLen > 0 {
					if faultIdx >= 0 {
						elVal, err := pe.pullElemAt(fb, origRecv, faultIdx)
						if err == nil {
							if leaf, ok := firstFaultScalarLeaf(elVal); ok {
								if le, lErr := pe.valToExpr(fb, leaf, true); lErr == nil {
									lv := fb.bind("flen", le)
									return pe.prim(ast.OpSelect, pe.prim(ast.OpEq, lv, lv), astInt(arrLen), astInt(arrLen)), nil
								}
							}
						}
					}
					if leaf, ok := firstFaultScalarLeaf(origRecv); ok {
						if le, lErr := pe.valToExpr(fb, leaf, true); lErr == nil {
							lv := fb.bind("flen", le)
							return pe.prim(ast.OpSelect, pe.prim(ast.OpEq, lv, lv), astInt(arrLen), astInt(arrLen)), nil
						}
					}
					if origRecv.fault != FaultNone && origRecv.shape.Elem != nil {
						if re, rErr := pe.valToExpr(fb, origRecv, true); rErr == nil {
							if peExpr, ok := peProjectFirstScalarExpr(fb, pe.prim(ast.OpAt, re, astInt(0)), *origRecv.shape.Elem); ok {
								lv := fb.bind("flen", peExpr)
								return pe.prim(ast.OpSelect, pe.prim(ast.OpEq, lv, lv), astInt(arrLen), astInt(arrLen)), nil
							}
						}
					}
				}
				return peLazyFaultTrapExpr(dialect, ScalarShape(KindInt), fm), nil
			})
		}
		if recv.pull != nil {
			if ctLen, ok := recv.compileTimeLen(); ok {
				savedSteps, savedNextID := pe.steps, pe.nextVarID
				for idx := 0; idx < ctLen; idx++ {
					scratchB := newPEBuilder(&pe.nextVarID, pe.usedNames)
					elOut, pErr := pe.pullElemAt(scratchB, recv, idx)
					scratchB.discarded = true
					if pErr != nil {
						break
					}
					if fm, fmsg := firstFaultInVal(elOut); fm != FaultNone {
						pe.steps, pe.nextVarID = savedSteps, savedNextID
						return makeLenFault(fm, fmsg, recv, idx), true, nil
					}
				}
				pe.steps, pe.nextVarID = savedSteps, savedNextID
			}
			scratchB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			mv, err := pe.materializePullIfNeeded(scratchB, recv)
			scratchB.discarded = true
			if err != nil {
				return peVal{}, true, err
			}
			if fm, fmsg := firstFaultInVal(mv); fm != FaultNone {
				return makeLenFault(fm, fmsg, recv, -1), true, nil
			}
		}
		if fm, fmsg := firstFaultInVal(recv); fm != FaultNone {
			return makeLenFault(fm, fmsg, recv, -1), true, nil
		}
		if recv.shape.ArrayLen > 0 {
			return peKnownInt(int32(recv.shape.ArrayLen)), true, nil
		}
		re, err := pe.valToExpr(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		i32Sh := ScalarShape(KindInt)
		return peVal{shape: i32Sh, hasExpr: true, expr: b.bindConcrete("sz", pe.prim(ast.OpSize, re), i32Sh)}, true, nil

	case ast.OpAt:
		idx := args[0]
		if idx.shape.Kind != KindInt {
			return peVal{}, true, fmt.Errorf("%s expected i32 index, got %s", opName, idx.shape.String())
		}
		elSh := *recv.shape.Elem
		if idx.fault != FaultNone {
			origRecv, origIdx := recv, idx
			fv := peAttachLazyExprToFaultVal(peFaultWithShape(elSh, idx.fault, idx.faultMsg), func(fb *peBuilder) (ast.Expr, error) {
				re, err := pe.valToExpr(fb, origRecv, true)
				if err != nil {
					return ast.Expr{}, err
				}
				ie, err := pe.valToExpr(fb, origIdx, true)
				if err != nil {
					return ast.Expr{}, err
				}
				return pe.prim(ast.OpAt, re, ie), nil
			})
			return fv, true, nil
		}
		if ctLen, hasCT := recv.compileTimeLen(); hasCT && idx.isKnown {
			k := int(idx.i32)
			if k < 0 || k >= ctLen {
				origRecv := recv
				badIdx := k
				fv := peAttachLazyExprToFaultVal(peFaultWithShape(elSh, FaultOOB, fmt.Sprintf("%s index %d out of bounds [0, %d)", opName, k, ctLen)), func(fb *peBuilder) (ast.Expr, error) {
					re, err := pe.valToExpr(fb, origRecv, true)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(ast.OpAt, re, astInt(badIdx)), nil
				})
				return fv, true, nil
			}
			el, err := pe.pullElemAt(b, recv, k)
			return el, true, err
		}
		if recv.pull != nil {
			mv, err := pe.materializePullIfNeeded(b, recv)
			if err != nil {
				return peVal{}, true, err
			}
			recv = mv
		}
		if fm, fmsg := firstFaultInVal(recv); fm != FaultNone {
			origRecv, origIdx := recv, idx
			fv := peAttachLazyExprToFaultVal(peFaultWithShape(elSh, fm, fmsg), func(fb *peBuilder) (ast.Expr, error) {
				re, err := pe.valToExpr(fb, origRecv, true)
				if err != nil {
					return ast.Expr{}, err
				}
				ie, err := pe.valToExpr(fb, origIdx, true)
				if err != nil {
					return ast.Expr{}, err
				}
				return pe.prim(ast.OpAt, re, ie), nil
			})
			return fv, true, nil
		}
		ie, err := pe.valToExpr(b, idx, false)
		if err != nil {
			return peVal{}, true, err
		}
		if isDeeplyKnown(recv) && shapeHasFloatLit(elSh) {
			ieBound := b.bind("idx", ie)
			origRecv := recv
			return pe.makePolymorphicCompositeVal(
				elSh,
				func(targetFK Kind) error {
					return peCheckScalaLitRangeTreeForKind(pe.dialect(), origRecv, targetFK)
				},
				func(cb *peBuilder, targetFK Kind, allowLazyFault bool) (ast.Expr, error) {
					targetElSh := specializeShapeFloatLitsToKind(elSh, targetFK)
					arrCoerced, err := pe.coerceValToShape(cb, origRecv, ArrayShape(len(origRecv.knownElems), targetElSh))
					if err != nil {
						return ast.Expr{}, err
					}
					reT, err := pe.valToExpr(cb, arrCoerced, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(ast.OpAt, reT, ieBound), nil
				},
			), true, nil
		}
		re, err := pe.valToExpr(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		return peDynamicFromExpr(b, pe.prim(ast.OpAt, re, ie), elSh), true, nil

	case ast.OpRotate:
		k := args[0]
		if k.shape.Kind != KindInt {
			return peVal{}, true, fmt.Errorf("%s expected i32 offset, got %s", opName, k.shape.String())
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
			fmRot, _ := firstFaultInVal(origRecv)
			return peVal{
				shape:          recv.shape,
				knownElems:     out,
				sharedConstSym: new(string),
				lazyExpr: makeLazyArrayExpr(b, fmRot != FaultNone, func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
					re, err := pe.valToExpr(tb, origRecv, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					ke, err := pe.valToExpr(tb, origK, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(ast.OpRotate, re, ke), nil
				}),
			}, true, nil
		}
		if fmRecv, msgRecv := firstFaultInVal(recv); fmRecv != FaultNone || k.fault != FaultNone {
			msg := msgRecv
			if msg == "" {
				msg = k.faultMsg
			}
			origRecv, origK := recv, k
			fv := peAttachLazyExprToFaultVal(peFaultWithShape(recv.shape, fmRecv|k.fault, msg), func(fb *peBuilder) (ast.Expr, error) {
				re, err := pe.valToExpr(fb, origRecv, true)
				if err != nil {
					return ast.Expr{}, err
				}
				ke, err := pe.valToExpr(fb, origK, true)
				if err != nil {
					return ast.Expr{}, err
				}
				return pe.prim(ast.OpRotate, re, ke), nil
			})
			return fv, true, nil
		}
		re, err := pe.valToExpr(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		ke, err := pe.valToExpr(b, k, false)
		if err != nil {
			return peVal{}, true, err
		}
		return peVal{shape: recv.shape, hasExpr: true, expr: pe.prim(ast.OpRotate, re, ke)}, true, nil

	case ast.OpSlice:
		s, d := args[0], args[1]
		if s.shape.Kind != KindInt || d.shape.Kind != KindInt || !s.isKnown || !d.isKnown {
			if s.fault != FaultNone {
				return peVal{}, true, &CompileTimeFaultError{Fault: s.fault, Msg: s.faultMsg}
			}
			if d.fault != FaultNone {
				return peVal{}, true, &CompileTimeFaultError{Fault: d.fault, Msg: d.faultMsg}
			}
			return peVal{}, true, fmt.Errorf("%s: bounds must be compile-time integer constants", opName)
		}
		if s.fault != FaultNone {
			return peVal{}, true, &CompileTimeFaultError{Fault: s.fault, Msg: s.faultMsg}
		}
		if d.fault != FaultNone {
			return peVal{}, true, &CompileTimeFaultError{Fault: d.fault, Msg: d.faultMsg}
		}
		start, dropEnd := int(s.i32), int(d.i32)
		if start < 0 || dropEnd < 0 {
			return peVal{}, true, fmt.Errorf("%s: negative bound start=%d drop=%d", opName, start, dropEnd)
		}
		if recv.shape.ArrayLen > 0 && start+dropEnd >= recv.shape.ArrayLen {
			return peVal{}, true, fmt.Errorf("%s: invalid bounds start=%d drop=%d for length %d",
				opName, start, dropEnd, recv.shape.ArrayLen)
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
			fmSl, _ := firstFaultInVal(origRecv)
			return peVal{
				shape:          newSh,
				knownElems:     sliced,
				sharedConstSym: new(string),
				lazyExpr: makeLazyArrayExpr(b, fmSl != FaultNone, func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
					re, err := pe.valToExpr(tb, origRecv, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(ast.OpSlice, re, astInt(start), astInt(dropEnd)), nil
				}),
			}, true, nil
		}
		if fmRecv, msgRecv := firstFaultInVal(recv); fmRecv != FaultNone {
			origRecv := recv
			fv := peAttachLazyExprToFaultVal(peFaultWithShape(newSh, fmRecv, msgRecv), func(fb *peBuilder) (ast.Expr, error) {
				re, err := pe.valToExpr(fb, origRecv, true)
				if err != nil {
					return ast.Expr{}, err
				}
				return pe.prim(ast.OpSlice, re, astInt(start), astInt(dropEnd)), nil
			})
			return fv, true, nil
		}
		re, err := pe.valToExpr(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		return peVal{
			shape:   newSh,
			hasExpr: true,
			expr:    pe.prim(ast.OpSlice, re, astInt(start), astInt(dropEnd)),
		}, true, nil

	case ast.OpUpdated:
		idx, newVal := args[0], args[1]
		if idx.shape.Kind != KindInt {
			return peVal{}, true, fmt.Errorf("%s expected i32 index, got %s", opName, idx.shape.String())
		}
		if newVal.isQuot {
			return peVal{}, true, fmt.Errorf("%s: value cannot be a block closure", opName)
		}
		uElem, ok := UnifyShapes(*recv.shape.Elem, newVal.shape)
		if !ok {
			return peVal{}, true, fmt.Errorf("%s: value type %s incompatible with array element %s",
				opName, newVal.shape.String(), recv.shape.Elem.String())
		}
		var outSh Shape
		if recv.shape.ArrayLen > 0 {
			outSh = ArrayShape(recv.shape.ArrayLen, uElem)
		} else {
			outSh = SymbolicArrayShape(recv.shape.DimSym, uElem)
		}
		buildLazyResidual := func(origRecv, origIdx, origVal peVal) func(*peBuilder) (ast.Expr, error) {
			return func(fb *peBuilder) (ast.Expr, error) {
				rc, err := pe.coerceValToShape(fb, origRecv, outSh)
				if err != nil {
					return ast.Expr{}, err
				}
				re, err := pe.valToExpr(fb, rc, true)
				if err != nil {
					return ast.Expr{}, err
				}
				ie, err := pe.valToExpr(fb, origIdx, true)
				if err != nil {
					return ast.Expr{}, err
				}
				vc, err := pe.coerceValToShape(fb, origVal, uElem)
				if err != nil {
					return ast.Expr{}, err
				}
				ve, err := pe.valToExpr(fb, vc, true)
				if err != nil {
					return ast.Expr{}, err
				}
				return pe.prim(ast.OpUpdated, re, ie, ve), nil
			}
		}
		if recv.fault != FaultNone || idx.fault != FaultNone {
			msg := recv.faultMsg
			if msg == "" {
				msg = idx.faultMsg
			}
			fv := peAttachLazyExprToFaultVal(peFaultWithShape(outSh, recv.fault|idx.fault, msg), buildLazyResidual(recv, idx, newVal))
			return fv, true, nil
		}

		// Zero-overhead Known(i) partial evaluation: replace slot i directly in compile-time element representation!
		if idx.isKnown {
			k := int(idx.i32)
			ctLen, hasCT := recv.compileTimeLen()
			if !hasCT && recv.shape.ArrayLen > 0 && recv.shape.ArrayLen <= maxKnownArrayMaterialize {
				ctLen, hasCT = recv.shape.ArrayLen, true
			}
			if hasCT {
				if k < 0 || k >= ctLen {
					fv := peAttachLazyExprToFaultVal(
						peFaultWithShape(outSh, FaultOOB, fmt.Sprintf("%s index %d out of bounds [0, %d)", opName, k, ctLen)),
						buildLazyResidual(recv, idx, newVal),
					)
					return fv, true, nil
				}
				nvCoerced, err := pe.coerceValToShape(b, newVal, uElem)
				if err != nil {
					return peVal{}, true, err
				}
				if len(recv.knownElems) == ctLen {
					elems := make([]peVal, ctLen)
					if recv.shape.Elem.Equal(uElem) {
						copy(elems, recv.knownElems)
					} else {
						for j := 0; j < ctLen; j++ {
							if j == k {
								continue
							}
							ce, err := pe.coerceValToShape(b, recv.knownElems[j], uElem)
							if err != nil {
								return peVal{}, true, err
							}
							elems[j] = ce
						}
					}
					elems[k] = nvCoerced
					return peVal{
						shape:          outSh,
						knownElems:     elems,
						sharedConstSym: new(string),
					}, true, nil
				}
				if recv.iotaLen == ctLen {
					elems := make([]peVal, ctLen)
					for j := 0; j < ctLen; j++ {
						if j == k {
							elems[j] = nvCoerced
							continue
						}
						ce, err := pe.coerceValToShape(b, peKnownInt(int32(j)), uElem)
						if err != nil {
							return peVal{}, true, err
						}
						elems[j] = ce
					}
					return peVal{
						shape:          outSh,
						knownElems:     elems,
						sharedConstSym: new(string),
					}, true, nil
				}
				if recv.pull != nil && len(recv.pull.elems) == ctLen {
					elems := make([]peVal, ctLen)
					for j := 0; j < ctLen; j++ {
						if j == k {
							elems[j] = nvCoerced
							continue
						}
						elJ, err := pe.pullElemAt(b, recv, j)
						if err != nil {
							return peVal{}, true, err
						}
						ce, err := pe.coerceValToShape(b, elJ, uElem)
						if err != nil {
							return peVal{}, true, err
						}
						elems[j] = peBindDynamicLeaves(b, ce)
					}
					return peVal{
						shape:          outSh,
						knownElems:     elems,
						sharedConstSym: new(string),
					}, true, nil
				}
				if recv.shape.ArrayLen == ctLen && (ctLen <= MaxUnrollTripProduct || pe.opts.UnrollDynamicFixedArrays) {
					rc, err := pe.coerceValToShape(b, recv, outSh)
					if err != nil {
						return peVal{}, true, err
					}
					re, err := pe.valToExpr(b, rc, false)
					if err != nil {
						return peVal{}, true, err
					}
					reBound := b.bind("au", re)
					elems := make([]peVal, ctLen)
					for j := 0; j < ctLen; j++ {
						if j == k {
							elems[j] = nvCoerced
							continue
						}
						ej := peMakeDynamicParam(pe.prim(ast.OpAt, reBound, astInt(j)), uElem)
						if pe.opts.UnrollDynamicFixedArrays {
							ej = pe.populateDynamicFixedArrayElems(ej)
						}
						elems[j] = ej
					}
					return peVal{
						shape:          outSh,
						knownElems:     elems,
						sharedConstSym: new(string),
					}, true, nil
				}
			}
		}

		if recv.pull != nil {
			mv, err := pe.materializePullIfNeeded(b, recv)
			if err != nil {
				return peVal{}, true, err
			}
			recv = mv
		}
		rc, err := pe.coerceValToShape(b, recv, outSh)
		if err != nil {
			return peVal{}, true, err
		}
		re, err := pe.valToExpr(b, rc, true)
		if err != nil {
			return peVal{}, true, err
		}
		ie, err := pe.valToExpr(b, idx, false)
		if err != nil {
			return peVal{}, true, err
		}
		vc, err := pe.coerceValToShape(b, newVal, uElem)
		if err != nil {
			return peVal{}, true, err
		}
		ve, err := pe.valToExpr(b, vc, true)
		if err != nil {
			return peVal{}, true, err
		}
		return peVal{
			shape:   outSh,
			hasExpr: true,
			expr:    pe.prim(ast.OpUpdated, re, ie, ve),
		}, true, nil

	case ast.OpShift3D:
		dims, delta := args[0], args[1]
		unpackI3 := func(v peVal, label string) (int, int, int, bool, FaultMask, string, error) {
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
				if fm := a.fault | b2.fault | c.fault; fm != FaultNone {
					msg := a.faultMsg
					if msg == "" {
						msg = b2.faultMsg
					}
					if msg == "" {
						msg = c.faultMsg
					}
					return 0, 0, 0, false, fm, msg, nil
				}
				if a.isKnown && b2.isKnown && c.isKnown {
					return int(a.i32), int(b2.i32), int(c.i32), true, FaultNone, "", nil
				}
				return 0, 0, 0, false, FaultNone, "", nil
			}
			return 0, 0, 0, false, FaultNone, "", fmt.Errorf("%s: %s must be { i32. i32. i32 }, got %s", opName, label, v.shape.String())
		}
		nx, ny, nz, dimsKnown, fmDims, msgDims, err := unpackI3(dims, "dims")
		if err != nil {
			return peVal{}, true, err
		}
		dx, dy, dz, deltaKnown, fmDelta, msgDelta, err := unpackI3(delta, "delta")
		if err != nil {
			return peVal{}, true, err
		}
		if dimsKnown && recv.shape.ArrayLen > 0 {
			arrLen := recv.shape.ArrayLen
			if nx <= 0 || ny <= 0 || nz <= 0 || nx > arrLen || ny > arrLen/nx || nx*ny*nz != arrLen {
				fmDims |= FaultOOB
				if msgDims == "" {
					msgDims = fmt.Sprintf("%s: dims (%d, %d, %d) != array length %d", opName, nx, ny, nz, arrLen)
				}
			}
		}
		if recv.pull != nil {
			mv, err := pe.materializePullIfNeeded(b, recv)
			if err != nil {
				return peVal{}, true, err
			}
			recv = mv
		}
		if len(recv.knownElems) > 0 && dimsKnown && deltaKnown && (fmDims|fmDelta) == FaultNone {
			emod := func(a, m int) int {
				r := a % m
				if r < 0 {
					r += m
				}
				return r
			}
			out := make([]peVal, len(recv.knownElems))
			for ix := 0; ix < nx; ix++ {
				sx := emod(ix+(dx%nx), nx)
				for iy := 0; iy < ny; iy++ {
					sy := emod(iy+(dy%ny), ny)
					for iz := 0; iz < nz; iz++ {
						sz := emod(iz+(dz%nz), nz)
						out[(ix*ny+iy)*nz+iz] = recv.knownElems[(sx*ny+sy)*nz+sz]
					}
				}
			}
			origRecv, origDims, origDelta := recv, dims, delta
			fmSh, _ := firstFaultInVal(origRecv)
			return peVal{
				shape:          recv.shape,
				knownElems:     out,
				sharedConstSym: new(string),
				lazyExpr: makeLazyArrayExpr(b, fmSh != FaultNone, func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
					re, err := pe.valToExpr(tb, origRecv, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					de, err := pe.valToExpr(tb, origDims, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					dle, err := pe.valToExpr(tb, origDelta, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(ast.OpShift3D, re, de, dle), nil
				}),
			}, true, nil
		}
		if fmRecv, msgRecv := firstFaultInVal(recv); (fmRecv | fmDims | fmDelta) != FaultNone {
			msg := msgRecv
			if msg == "" {
				msg = msgDims
			}
			if msg == "" {
				msg = msgDelta
			}
			origRecv, origDims, origDelta := recv, dims, delta
			fv := peAttachLazyExprToFaultVal(peFaultWithShape(recv.shape, fmRecv|fmDims|fmDelta, msg), func(fb *peBuilder) (ast.Expr, error) {
				re, err := pe.valToExpr(fb, origRecv, true)
				if err != nil {
					return ast.Expr{}, err
				}
				de, err := pe.valToExpr(fb, origDims, true)
				if err != nil {
					return ast.Expr{}, err
				}
				dle, err := pe.valToExpr(fb, origDelta, true)
				if err != nil {
					return ast.Expr{}, err
				}
				return pe.prim(ast.OpShift3D, re, de, dle), nil
			})
			return fv, true, nil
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
		return peVal{shape: recv.shape, hasExpr: true, expr: pe.prim(ast.OpShift3D, re, de, dle)}, true, nil

	case ast.OpZip:
		other := args[0]
		if other.shape.Kind != KindArray {
			return peVal{}, true, fmt.Errorf("%s: expected array argument, got %s", opName, other.shape.String())
		}
		if recv.shape.ArrayLen != other.shape.ArrayLen || recv.shape.DimSym != other.shape.DimSym {
			return peVal{}, true, fmt.Errorf("%s: length mismatch %s vs %s", opName, recv.shape.String(), other.shape.String())
		}
		if recv.pull != nil {
			mv, err := pe.materializePullIfNeeded(b, recv)
			if err != nil {
				return peVal{}, true, err
			}
			recv = mv
		}
		if other.pull != nil {
			mv, err := pe.materializePullIfNeeded(b, other)
			if err != nil {
				return peVal{}, true, err
			}
			other = mv
		}
		pairElSh := TupleShape([]Shape{*recv.shape.Elem, *other.shape.Elem})
		var outSh Shape
		if recv.shape.ArrayLen > 0 {
			outSh = ArrayShape(recv.shape.ArrayLen, pairElSh)
		} else {
			outSh = SymbolicArrayShape(recv.shape.DimSym, pairElSh)
		}
		if len(recv.knownElems) > 0 && len(other.knownElems) == len(recv.knownElems) {
			n := len(recv.knownElems)
			elems := make([]peVal, n)
			for i := 0; i < n; i++ {
				elems[i] = peMakeTuple([]peVal{recv.knownElems[i], other.knownElems[i]})
			}
			origA, origB := recv, other
			fmA, _ := firstFaultInVal(origA)
			fmB, _ := firstFaultInVal(origB)
			return peVal{
				shape:          outSh,
				knownElems:     elems,
				sharedConstSym: new(string),
				lazyExpr: makeLazyArrayExpr(b, (fmA|fmB) != FaultNone, func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
					reA, err := pe.valToExpr(tb, origA, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					reB, err := pe.valToExpr(tb, origB, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					return pe.prim(ast.OpZip, reA, reB), nil
				}),
			}, true, nil
		}
		if fmA, msgA := firstFaultInVal(recv); fmA != FaultNone {
			fmB, _ := firstFaultInVal(other)
			origA, origB := recv, other
			return peAttachLazyExprToFaultVal(peFaultWithShape(outSh, fmA|fmB, msgA), func(fb *peBuilder) (ast.Expr, error) {
				reA, err := pe.valToExpr(fb, origA, true)
				if err != nil {
					return ast.Expr{}, err
				}
				reB, err := pe.valToExpr(fb, origB, true)
				if err != nil {
					return ast.Expr{}, err
				}
				return pe.prim(ast.OpZip, reA, reB), nil
			}), true, nil
		}
		if fmB, msgB := firstFaultInVal(other); fmB != FaultNone {
			origA, origB := recv, other
			return peAttachLazyExprToFaultVal(peFaultWithShape(outSh, fmB, msgB), func(fb *peBuilder) (ast.Expr, error) {
				reA, err := pe.valToExpr(fb, origA, true)
				if err != nil {
					return ast.Expr{}, err
				}
				reB, err := pe.valToExpr(fb, origB, true)
				if err != nil {
					return ast.Expr{}, err
				}
				return pe.prim(ast.OpZip, reA, reB), nil
			}), true, nil
		}
		reA, err := pe.valToExpr(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		reB, err := pe.valToExpr(b, other, false)
		if err != nil {
			return peVal{}, true, err
		}
		return peVal{shape: outSh, hasExpr: true, expr: pe.prim(ast.OpZip, reA, reB)}, true, nil

	case ast.OpMap:
		q := args[0]
		if !q.isQuot || len(q.quotParams) != 1 {
			return peVal{}, true, fmt.Errorf("%s: expects a 1-parameter block", opName)
		}
		var emitResidualCollect func(tb *peBuilder, rVal peVal, allowLazyFault bool) (peVal, error)
		emitResidualCollect = func(tb *peBuilder, rVal peVal, allowLazyFault bool) (peVal, error) {
			pName := tb.freshName("el")
			subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			pVal := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pName}, *rVal.shape.Elem)
			savedTrip := pe.tripProduct
			pe.tripProduct = 1
			bodyOut, err := pe.execQuot(subB, q, []peVal{pVal}, opName)
			pe.tripProduct = savedTrip
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			if bodyOut.isQuot {
				subB.discarded = true
				return peVal{}, fmt.Errorf("%s: block cannot return a block closure", opName)
			}
			outEl := peMapOutElemShape(bodyOut)
			var outSh Shape
			if rVal.shape.ArrayLen > 0 {
				outSh = ArrayShape(rVal.shape.ArrayLen, outEl)
			} else {
				outSh = SymbolicArrayShape(rVal.shape.DimSym, outEl)
			}
			if !allowLazyFault {
				fm, fmsg := firstFaultInVal(rVal)
				if fmBody, fmsgBody := firstFaultInVal(bodyOut); fmBody != FaultNone {
					fm |= fmBody
					if fmsg == "" {
						fmsg = fmsgBody
					}
				}
				if fm != FaultNone {
					subB.discarded = true
					origR := rVal
					fv := peAttachLazyExprToFaultVal(peFaultWithShape(outSh, fm, fmsg), func(fb *peBuilder) (ast.Expr, error) {
						rv, lErr := emitResidualCollect(fb, origR, true)
						if lErr != nil {
							return ast.Expr{}, lErr
						}
						return rv.expr, nil
					})
					return fv, nil
				}
			}
			re, err := pe.valToExpr(tb, rVal, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			bodyOut, err = pe.coerceValToShape(subB, bodyOut, outEl)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			outExpr, err := pe.valToExpr(subB, bodyOut, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			return peVal{
				shape:   outSh,
				hasExpr: true,
				expr:    pe.prim(ast.OpMap, re, astBlock([]string{pName}, subB.finish(outExpr))),
			}, nil
		}

		// 1. Pure compile-time constant table evaluation (e.g. 9-point quadrature, 64-entry LUTs):
		if len(recv.knownElems) > 0 && isDeeplyKnown(recv) && isQuotAllCapturesKnown(q) {
			folded, okFold, err := pe.runPureKnownAttempt(func(foldB *peBuilder) (peVal, error) {
				n := len(recv.knownElems)
				outElems := make([]peVal, n)
				var uElem Shape
				for i := 0; i < n; i++ {
					ev, err := pe.execQuot(foldB, q, []peVal{recv.knownElems[i]}, opName)
					if err != nil {
						return peVal{}, err
					}
					if ev.isQuot {
						return peVal{}, fmt.Errorf("%s: block cannot return a block closure", opName)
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
				fmFold, _ := firstFaultInVal(folded)
				folded.sharedConstSym = new(string)
				folded.lazyExpr = makeLazyArrayExpr(b, fmFold != FaultNone, func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
					rv, err := emitResidualCollect(tb, origRecv, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					if !rv.hasExpr {
						return ast.Expr{}, fmt.Errorf("%s: missing residual expression", opName)
					}
					return rv.expr, nil
				})
				return folded, true, nil
			}
		}

		// 2a. Eager elementwise unrolling for host AD active-buffer gather extraction (`UnrollDynamicFixedArrays`):
		if pe.opts.UnrollDynamicFixedArrays && !pe.disableKnownFold {
			ctLen, hasCT := recv.compileTimeLen()
			if !hasCT && recv.shape.Kind == KindArray && recv.shape.ArrayLen > 0 && recv.shape.ArrayLen <= 1024 {
				ctLen, hasCT = recv.shape.ArrayLen, true
			}
			if hasCT && ctLen > 0 && ctLen <= 1024 {
				outElems := make([]peVal, ctLen)
				var uElem Shape
				for i := 0; i < ctLen; i++ {
					el, err := pe.pullElemAt(b, recv, i)
					if err != nil {
						return peVal{}, true, err
					}
					ev, err := pe.execQuot(b, q, []peVal{peBindDynamicLeaves(b, el)}, opName)
					if err != nil {
						return peVal{}, true, err
					}
					if ev.isQuot {
						return peVal{}, true, fmt.Errorf("%s: block cannot return a block closure", opName)
					}
					if i == 0 {
						uElem = ev.shape
					} else {
						var ok bool
						uElem, ok = UnifyShapes(uElem, ev.shape)
						if !ok {
							return peVal{}, true, fmt.Errorf("heterogeneous array element at %d: expected %s, got %s",
								i, outElems[0].shape.String(), ev.shape.String())
						}
					}
					outElems[i] = ev
				}
				uElem = DefaultConcreteShape(uElem)
				for i := range outElems {
					cv, err := pe.coerceValToShape(b, outElems[i], uElem)
					if err != nil {
						return peVal{}, true, err
					}
					outElems[i] = peBindDynamicLeaves(b, cv)
				}
				return peVal{shape: ArrayShape(ctLen, uElem), knownElems: outElems}, true, nil
			}
		}

		// 2. Single-use pull view over a small `Known` array:
		if !pe.disableKnownFold && len(recv.knownElems) > 0 && len(recv.knownElems) <= MaxUnrollTripProduct {
			// Probe element shape on a symbolic element parameter:
			probeB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			pSym := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: "pe_probe"}, *recv.shape.Elem)
			savedSteps, savedTrip, savedDis := pe.steps, pe.tripProduct, pe.disableKnownFold
			pe.tripProduct = 1
			pe.disableKnownFold = true
			probeOut, err := pe.execQuot(probeB, q, []peVal{pSym}, opName)
			probeB.discarded = true
			pe.steps, pe.tripProduct, pe.disableKnownFold = savedSteps, savedTrip, savedDis
			if err != nil {
				return peVal{}, true, err
			}
			if probeOut.isQuot {
				return peVal{}, true, fmt.Errorf("%s: block cannot return a block closure", opName)
			}
			outEl := peMapOutElemShape(probeOut)
			srcCopy := recv
			return peVal{
				shape: ArrayShape(len(recv.knownElems), outEl),
				pull:  &pePullView{kind: pePullMap, src: &srcCopy, elems: recv.knownElems, q: q},
			}, true, nil
		}

		// 3. Dynamic runtime map: partially evaluate block body once with a fresh dynamic parameter.
		rv, err := emitResidualCollect(b, recv, false)
		if err != nil {
			return peVal{}, true, err
		}
		return rv, true, nil

	case ast.OpWithMap:
		other, q := args[0], args[1]
		if other.shape.Kind != KindArray {
			return peVal{}, true, fmt.Errorf("%s: expected array first argument, got %s", opName, other.shape.String())
		}
		if recv.shape.ArrayLen != other.shape.ArrayLen || recv.shape.DimSym != other.shape.DimSym {
			return peVal{}, true, fmt.Errorf("%s: length mismatch %s vs %s", opName, recv.shape.String(), other.shape.String())
		}
		if !q.isQuot || len(q.quotParams) != 2 {
			return peVal{}, true, fmt.Errorf("%s: expects a 2-parameter block", opName)
		}
		var emitResidualZip func(tb *peBuilder, rA, rB peVal, allowLazyFault bool) (peVal, error)
		emitResidualZip = func(tb *peBuilder, rA, rB peVal, allowLazyFault bool) (peVal, error) {
			if peShapeHasFloat64(rB.shape) && shapeHasFloatLit(rA.shape) {
				if cA, cErr := pe.coerceValToShape(tb, rA, promoteFloatLitsToF64Shape(rA.shape)); cErr == nil {
					rA = cA
				}
			}
			if peShapeHasFloat64(rA.shape) && shapeHasFloatLit(rB.shape) {
				if cB, cErr := pe.coerceValToShape(tb, rB, promoteFloatLitsToF64Shape(rB.shape)); cErr == nil {
					rB = cB
				}
			}
			pa, pb := tb.freshName("za"), tb.freshName("zb")
			subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			va := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pa}, *rA.shape.Elem)
			vb := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pb}, *rB.shape.Elem)
			savedTrip := pe.tripProduct
			pe.tripProduct = 1
			bodyOut, err := pe.execQuot(subB, q, []peVal{va, vb}, opName)
			pe.tripProduct = savedTrip
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			if bodyOut.isQuot {
				subB.discarded = true
				return peVal{}, fmt.Errorf("%s: block cannot return a block closure", opName)
			}
			outEl := peMapOutElemShape(bodyOut)
			var outSh Shape
			if rA.shape.ArrayLen > 0 {
				outSh = ArrayShape(rA.shape.ArrayLen, outEl)
			} else {
				outSh = SymbolicArrayShape(rA.shape.DimSym, outEl)
			}
			if !allowLazyFault {
				fm, fmsg := firstFaultInVal(rA)
				if fmB, fmsgB := firstFaultInVal(rB); fmB != FaultNone {
					fm |= fmB
					if fmsg == "" {
						fmsg = fmsgB
					}
				}
				if fmBody, fmsgBody := firstFaultInVal(bodyOut); fmBody != FaultNone {
					fm |= fmBody
					if fmsg == "" {
						fmsg = fmsgBody
					}
				}
				if fm != FaultNone {
					subB.discarded = true
					origA, origB := rA, rB
					fv := peAttachLazyExprToFaultVal(peFaultWithShape(outSh, fm, fmsg), func(fb *peBuilder) (ast.Expr, error) {
						rv, lErr := emitResidualZip(fb, origA, origB, true)
						if lErr != nil {
							return ast.Expr{}, lErr
						}
						return rv.expr, nil
					})
					return fv, nil
				}
			}
			reA, err := pe.valToExpr(tb, rA, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			reB, err := pe.valToExpr(tb, rB, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			bodyOut, err = pe.coerceValToShape(subB, bodyOut, outEl)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			outExpr, err := pe.valToExpr(subB, bodyOut, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			return peVal{
				shape:   outSh,
				hasExpr: true,
				expr: pe.prim(ast.OpWithMap, reA,
					reB,
					astBlock([]string{pa, pb}, subB.finish(outExpr)),
				),
			}, nil
		}

		if len(recv.knownElems) > 0 && len(other.knownElems) == len(recv.knownElems) &&
			isDeeplyKnown(recv) && isDeeplyKnown(other) && isQuotAllCapturesKnown(q) {
			folded, okFold, err := pe.runPureKnownAttempt(func(foldB *peBuilder) (peVal, error) {
				n := len(recv.knownElems)
				outElems := make([]peVal, n)
				var uElem Shape
				for i := 0; i < n; i++ {
					ev, err := pe.execQuot(foldB, q, []peVal{recv.knownElems[i], other.knownElems[i]}, opName)
					if err != nil {
						return peVal{}, err
					}
					if ev.isQuot {
						return peVal{}, fmt.Errorf("%s: block cannot return a block closure", opName)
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
				fmFold, _ := firstFaultInVal(folded)
				folded.sharedConstSym = new(string)
				folded.lazyExpr = makeLazyArrayExpr(b, fmFold != FaultNone, func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
					rv, err := emitResidualZip(tb, origA, origB, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					if !rv.hasExpr {
						return ast.Expr{}, fmt.Errorf("%s: missing residual expression", opName)
					}
					return rv.expr, nil
				})
				return folded, true, nil
			}
		}

		if pe.opts.UnrollDynamicFixedArrays && !pe.disableKnownFold {
			ctLen, hasCT := recv.compileTimeLen()
			if !hasCT && recv.shape.Kind == KindArray && recv.shape.ArrayLen > 0 && recv.shape.ArrayLen <= 1024 {
				ctLen, hasCT = recv.shape.ArrayLen, true
			}
			if hasCT && ctLen > 0 && ctLen <= 1024 {
				outElems := make([]peVal, ctLen)
				var uElem Shape
				for i := 0; i < ctLen; i++ {
					ea, err := pe.pullElemAt(b, recv, i)
					if err != nil {
						return peVal{}, true, err
					}
					eb, err := pe.pullElemAt(b, other, i)
					if err != nil {
						return peVal{}, true, err
					}
					ev, err := pe.execQuot(b, q, []peVal{peBindDynamicLeaves(b, ea), peBindDynamicLeaves(b, eb)}, opName)
					if err != nil {
						return peVal{}, true, err
					}
					if ev.isQuot {
						return peVal{}, true, fmt.Errorf("%s: block cannot return a block closure", opName)
					}
					if i == 0 {
						uElem = ev.shape
					} else {
						var ok bool
						uElem, ok = UnifyShapes(uElem, ev.shape)
						if !ok {
							return peVal{}, true, fmt.Errorf("heterogeneous array element at %d: expected %s, got %s",
								i, outElems[0].shape.String(), ev.shape.String())
						}
					}
					outElems[i] = ev
				}
				uElem = DefaultConcreteShape(uElem)
				for i := range outElems {
					cv, err := pe.coerceValToShape(b, outElems[i], uElem)
					if err != nil {
						return peVal{}, true, err
					}
					outElems[i] = peBindDynamicLeaves(b, cv)
				}
				return peVal{shape: ArrayShape(ctLen, uElem), knownElems: outElems}, true, nil
			}
		}

		rv, err := emitResidualZip(b, recv, other, false)
		if err != nil {
			return peVal{}, true, err
		}
		return rv, true, nil

	case ast.OpFoldLeft:
		initVal, q := args[0], args[1]
		if initVal.isQuot {
			return peVal{}, true, fmt.Errorf("%s: accumulator cannot be a block", opName)
		}
		if !q.isQuot || len(q.quotParams) != 2 {
			return peVal{}, true, fmt.Errorf("%s: expects a 2-parameter block", opName)
		}

		var emitResidualInject func(tb *peBuilder, rVal, iVal peVal, allowLazyFault bool) (peVal, ast.Expr, error)
		emitResidualInject = func(tb *peBuilder, rVal, iVal peVal, allowLazyFault bool) (peVal, ast.Expr, error) {
			pAccName, pElName := tb.freshName("acc"), tb.freshName("el")
			accShape := iVal.shape
			if shapeHasFloatLit(accShape) {
				probeB := newPEBuilder(&pe.nextVarID, pe.usedNames)
				pAcc := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pAccName}, accShape)
				pEl := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pElName}, *rVal.shape.Elem)
				savedSteps, savedTrip, savedDis := pe.steps, pe.tripProduct, pe.disableKnownFold
				pe.tripProduct = 1
				pe.disableKnownFold = true
				probeNext, err := pe.execQuot(probeB, q, []peVal{pAcc, pEl}, opName)
				probeB.discarded = true
				pe.steps, pe.tripProduct, pe.disableKnownFold = savedSteps, savedTrip, savedDis
				if err != nil {
					return peVal{}, ast.Expr{}, err
				}
				u, ok := UnifyShapes(accShape, probeNext.shape)
				if !ok {
					return peVal{}, ast.Expr{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
						opName, accShape.String(), probeNext.shape.String())
				}
				accShape = u
			}
			accShape = DefaultConcreteShape(accShape)
			if peShapeHasFloat64(accShape) && shapeHasFloatLit(rVal.shape) {
				if cR, cErr := pe.coerceValToShape(tb, rVal, promoteFloatLitsToF64Shape(rVal.shape)); cErr == nil {
					rVal = cR
				}
			}

			subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			vAcc := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pAccName}, accShape)
			vEl := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pElName}, *rVal.shape.Elem)
			savedTrip := pe.tripProduct
			pe.tripProduct = 1
			stepOut, err := pe.execQuot(subB, q, []peVal{vAcc, vEl}, opName)
			pe.tripProduct = savedTrip
			if err != nil {
				subB.discarded = true
				return peVal{}, ast.Expr{}, err
			}
			u, ok := UnifyShapes(accShape, stepOut.shape)
			if !ok || !u.Equal(accShape) {
				subB.discarded = true
				return peVal{}, ast.Expr{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
					opName, accShape.String(), stepOut.shape.String())
			}
			if !allowLazyFault {
				if rVal.pull != nil {
					mv, mErr := pe.materializePullIfNeeded(tb, rVal)
					if mErr != nil {
						subB.discarded = true
						return peVal{}, ast.Expr{}, mErr
					}
					rVal = mv
				}
				fm, fmsg := firstFaultInVal(rVal)
				if fmInit, fmsgInit := firstFaultInVal(iVal); fmInit != FaultNone {
					fm |= fmInit
					if fmsg == "" {
						fmsg = fmsgInit
					}
				}
				if fmStep, fmsgStep := firstFaultInVal(stepOut); fmStep != FaultNone {
					fm |= fmStep
					if fmsg == "" {
						fmsg = fmsgStep
					}
				}
				if fm != FaultNone {
					subB.discarded = true
					origR, origI := rVal, iVal
					fv := peAttachLazyExprToFaultVal(peFaultWithShape(accShape, fm, fmsg), func(fb *peBuilder) (ast.Expr, error) {
						_, fe, lErr := emitResidualInject(fb, origR, origI, true)
						return fe, lErr
					})
					return fv, ast.Expr{}, nil
				}
			}
			re, err := pe.valToExpr(tb, rVal, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, ast.Expr{}, err
			}
			initCoerced, err := pe.coerceValToShape(tb, iVal, accShape)
			if err != nil {
				subB.discarded = true
				return peVal{}, ast.Expr{}, err
			}
			ie, err := pe.valToExpr(tb, initCoerced, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, ast.Expr{}, err
			}
			stepOut, err = pe.coerceValToShape(subB, stepOut, accShape)
			if err != nil {
				subB.discarded = true
				return peVal{}, ast.Expr{}, err
			}
			se, err := pe.valToExpr(subB, stepOut, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, ast.Expr{}, err
			}
			foldExpr := pe.prim(ast.OpFoldLeft, re,
				ie,
				astBlock([]string{pAccName, pElName}, subB.finish(se)),
			)
			return peDynamicFromExpr(tb, foldExpr, accShape), foldExpr, nil
		}

		// 1. Pure compile-time `Known` fold (e.g. compile-time Newton root-finder building a 64-entry LUT):
		if len(recv.knownElems) > 0 && isDeeplyKnown(recv) && isDeeplyKnown(initVal) && isQuotAllCapturesKnown(q) {
			folded, okFold, err := pe.runPureKnownAttempt(func(foldB *peBuilder) (peVal, error) {
				acc := initVal
				accShape := initVal.shape
				for i, el := range recv.knownElems {
					next, err := pe.execQuot(foldB, q, []peVal{acc, el}, opName)
					if err != nil {
						return peVal{}, err
					}
					u, ok := UnifyShapes(accShape, next.shape)
					if !ok || (i > 0 && !peShapesCompatibleAccStep(accShape, u)) {
						return peVal{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
							opName, accShape.String(), next.shape.String())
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
					fmFold, _ := firstFaultInVal(folded)
					folded.sharedConstSym = new(string)
					folded.lazyExpr = makeLazyArrayExpr(b, fmFold != FaultNone, func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
						rv, fe, err := emitResidualInject(tb, origRecv, origInit, allowLazyFault)
						if err != nil {
							return ast.Expr{}, err
						}
						if !rv.hasExpr {
							return ast.Expr{}, fmt.Errorf("%s: missing residual expression", opName)
						}
						return fe, nil
					})
				}
				return folded, true, nil
			}
		}

		// 2. Budgeted literal-fold unrolling (`<= 32` cumulative trip product, `<= 512` expanded AST ops):
		if !pe.disableKnownFold {
			ctLen, hasCT := recv.compileTimeLen()
			if !hasCT && pe.opts.UnrollDynamicFixedArrays && recv.shape.Kind == KindArray && recv.shape.ArrayLen > 0 && recv.shape.ArrayLen <= 1024 {
				ctLen, hasCT = recv.shape.ArrayLen, true
			}
			if hasCT && (ctLen <= MaxUnrollTripProduct || (pe.opts.UnrollDynamicFixedArrays && ctLen <= 1024)) {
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
				if pe.opts.UnrollDynamicFixedArrays || (cumTrip <= MaxUnrollTripProduct && expandedOps <= MaxUnrollExpandedOps) {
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
						next, err := pe.execQuot(b, q, []peVal{acc, el}, opName)
						if err != nil {
							pe.tripProduct = savedTrip
							return peVal{}, true, err
						}
						u, ok := UnifyShapes(accShape, next.shape)
						if !ok || (i > 0 && !peShapesCompatibleAccStep(accShape, u)) {
							pe.tripProduct = savedTrip
							return peVal{}, true, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
								opName, accShape.String(), next.shape.String())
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

		// 3. Keep compact loop when dynamic array or above unrolling budget:
		rv, _, err := emitResidualInject(b, recv, initVal, false)
		return rv, true, err

	case ast.OpScan:
		initVal, q := args[0], args[1]
		if initVal.isQuot {
			return peVal{}, true, fmt.Errorf("%s: accumulator cannot be a block", opName)
		}
		if !q.isQuot || len(q.quotParams) != 2 {
			return peVal{}, true, fmt.Errorf("%s: expects a 2-parameter block", opName)
		}
		var emitResidualScan func(tb *peBuilder, rVal, iVal peVal, allowLazyFault bool) (peVal, error)
		emitResidualScan = func(tb *peBuilder, rVal, iVal peVal, allowLazyFault bool) (peVal, error) {
			pAccName, pElName := tb.freshName("sacc"), tb.freshName("sel")
			accShape := iVal.shape
			if shapeHasFloatLit(accShape) {
				probeB := newPEBuilder(&pe.nextVarID, pe.usedNames)
				pAcc := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pAccName}, accShape)
				pEl := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pElName}, *rVal.shape.Elem)
				savedSteps, savedTrip, savedDis := pe.steps, pe.tripProduct, pe.disableKnownFold
				pe.tripProduct = 1
				pe.disableKnownFold = true
				probeNext, err := pe.execQuot(probeB, q, []peVal{pAcc, pEl}, opName)
				probeB.discarded = true
				pe.steps, pe.tripProduct, pe.disableKnownFold = savedSteps, savedTrip, savedDis
				if err != nil {
					return peVal{}, err
				}
				u, ok := UnifyShapes(accShape, probeNext.shape)
				if !ok {
					return peVal{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
						opName, accShape.String(), probeNext.shape.String())
				}
				accShape = u
			}
			accShape = DefaultConcreteShape(accShape)
			if peShapeHasFloat64(accShape) && shapeHasFloatLit(rVal.shape) {
				if cR, cErr := pe.coerceValToShape(tb, rVal, promoteFloatLitsToF64Shape(rVal.shape)); cErr == nil {
					rVal = cR
				}
			}
			var outSh Shape
			if rVal.shape.ArrayLen > 0 {
				outSh = ArrayShape(rVal.shape.ArrayLen, accShape)
			} else {
				outSh = SymbolicArrayShape(rVal.shape.DimSym, accShape)
			}

			subB := newPEBuilder(&pe.nextVarID, pe.usedNames)
			vAcc := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pAccName}, accShape)
			vEl := peMakeDynamicParam(ast.Expr{Kind: ast.ExprIdent, Sym: pElName}, *rVal.shape.Elem)
			savedTrip := pe.tripProduct
			pe.tripProduct = 1
			stepOut, err := pe.execQuot(subB, q, []peVal{vAcc, vEl}, opName)
			pe.tripProduct = savedTrip
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			u, ok := UnifyShapes(accShape, stepOut.shape)
			if !ok || !u.Equal(accShape) {
				subB.discarded = true
				return peVal{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
					opName, accShape.String(), stepOut.shape.String())
			}
			if !allowLazyFault {
				if rVal.pull != nil {
					mv, mErr := pe.materializePullIfNeeded(tb, rVal)
					if mErr != nil {
						subB.discarded = true
						return peVal{}, mErr
					}
					rVal = mv
				}
				fm, fmsg := firstFaultInVal(rVal)
				if fmInit, fmsgInit := firstFaultInVal(iVal); fmInit != FaultNone {
					fm |= fmInit
					if fmsg == "" {
						fmsg = fmsgInit
					}
				}
				if fmStep, fmsgStep := firstFaultInVal(stepOut); fmStep != FaultNone {
					fm |= fmStep
					if fmsg == "" {
						fmsg = fmsgStep
					}
				}
				if fm != FaultNone {
					subB.discarded = true
					origR, origI := rVal, iVal
					fv := peAttachLazyExprToFaultVal(peFaultWithShape(outSh, fm, fmsg), func(fb *peBuilder) (ast.Expr, error) {
						rv, lErr := emitResidualScan(fb, origR, origI, true)
						if lErr != nil {
							return ast.Expr{}, lErr
						}
						return rv.expr, nil
					})
					return fv, nil
				}
			}
			re, err := pe.valToExpr(tb, rVal, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			initCoerced, err := pe.coerceValToShape(tb, iVal, accShape)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			ie, err := pe.valToExpr(tb, initCoerced, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			stepOut, err = pe.coerceValToShape(subB, stepOut, accShape)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			se, err := pe.valToExpr(subB, stepOut, allowLazyFault)
			if err != nil {
				subB.discarded = true
				return peVal{}, err
			}
			return peVal{
				shape:   outSh,
				hasExpr: true,
				expr: pe.prim(ast.OpScan, re,
					ie,
					astBlock([]string{pAccName, pElName}, subB.finish(se)),
				),
			}, nil
		}

		if len(recv.knownElems) > 0 && isDeeplyKnown(recv) && isDeeplyKnown(initVal) && isQuotAllCapturesKnown(q) {
			folded, okFold, err := pe.runPureKnownAttempt(func(foldB *peBuilder) (peVal, error) {
				acc := initVal
				accShape := initVal.shape
				outElems := make([]peVal, len(recv.knownElems))
				for i, el := range recv.knownElems {
					next, err := pe.execQuot(foldB, q, []peVal{acc, el}, opName)
					if err != nil {
						return peVal{}, err
					}
					u, ok := UnifyShapes(accShape, next.shape)
					if !ok || (i > 0 && !peShapesCompatibleAccStep(accShape, u)) {
						return peVal{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
							opName, accShape.String(), next.shape.String())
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
				fmFold, _ := firstFaultInVal(folded)
				folded.sharedConstSym = new(string)
				folded.lazyExpr = makeLazyArrayExpr(b, fmFold != FaultNone, func(tb *peBuilder, allowLazyFault bool) (ast.Expr, error) {
					rv, err := emitResidualScan(tb, origRecv, origInit, allowLazyFault)
					if err != nil {
						return ast.Expr{}, err
					}
					if !rv.hasExpr {
						return ast.Expr{}, fmt.Errorf("%s: missing residual expression", opName)
					}
					return rv.expr, nil
				})
				return folded, true, nil
			}
		}

		if pe.opts.UnrollDynamicFixedArrays && !pe.disableKnownFold {
			ctLen, hasCT := recv.compileTimeLen()
			if !hasCT && recv.shape.Kind == KindArray && recv.shape.ArrayLen > 0 && recv.shape.ArrayLen <= 1024 {
				ctLen, hasCT = recv.shape.ArrayLen, true
			}
			if hasCT && ctLen > 0 && ctLen <= 1024 {
				acc := peBindDynamicLeaves(b, initVal)
				accShape := initVal.shape
				outElems := make([]peVal, ctLen)
				for i := 0; i < ctLen; i++ {
					el, err := pe.pullElemAt(b, recv, i)
					if err != nil {
						return peVal{}, true, err
					}
					next, err := pe.execQuot(b, q, []peVal{acc, peBindDynamicLeaves(b, el)}, opName)
					if err != nil {
						return peVal{}, true, err
					}
					u, ok := UnifyShapes(accShape, next.shape)
					if !ok || (i > 0 && !peShapesCompatibleAccStep(accShape, u)) {
						return peVal{}, true, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
							opName, accShape.String(), next.shape.String())
					}
					accShape = DefaultConcreteShape(u)
					next, err = pe.coerceValToShape(b, next, accShape)
					if err != nil {
						return peVal{}, true, err
					}
					acc = peBindDynamicLeaves(b, next)
					outElems[i] = acc
				}
				for i := range outElems {
					cv, err := pe.coerceValToShape(b, outElems[i], accShape)
					if err != nil {
						return peVal{}, true, err
					}
					outElems[i] = peBindDynamicLeaves(b, cv)
				}
				return peVal{shape: ArrayShape(ctLen, accShape), knownElems: outElems}, true, nil
			}
		}

		rv, err := emitResidualScan(b, recv, initVal, false)
		if err != nil {
			return peVal{}, true, err
		}
		return rv, true, nil
	}

	return peVal{}, false, nil
}
