package lam

import (
	"fmt"
	"sort"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

const (
	PerfEagerSelect          = "PERF_EAGER_SELECT"
	PerfAffineGather         = "PERF_AFFINE_GATHER"
	PerfLoopInvariantStage   = "PERF_LOOP_INVARIANT_STAGE"
	PerfUnusedStage          = "PERF_UNUSED_STAGE"
	PerfF32SubULPTol         = "PERF_F32_SUB_ULP_TOL"
	PerfUnfusedSiblingStages = "PERF_UNFUSED_SIBLING_STAGES"
)

const (
	PerfSeverityWarning = "warning"
)

const (
	perfEagerSelectMinWDyn = 12.0
	perfEagerSelectMinSFUs = 1
	perfEagerSelectMinDivs = 2
)

// PerfWarning describes a single static performance lint diagnostic emitted by AnalyzeCorpusPerf.
type PerfWarning struct {
	Code           string
	Severity       string
	Location       string
	KernelOrMethod string
	Message        string
}

// FormatPerfWarning renders a PerfWarning as a concise single-line CLI hint.
func FormatPerfWarning(w PerfWarning) string {
	switch {
	case w.Location != "" && w.KernelOrMethod != "":
		return fmt.Sprintf("[%s] %s (in %s): %s", w.Code, w.Location, w.KernelOrMethod, w.Message)
	case w.Location != "":
		return fmt.Sprintf("[%s] %s: %s", w.Code, w.Location, w.Message)
	case w.KernelOrMethod != "":
		return fmt.Sprintf("[%s] (in %s): %s", w.Code, w.KernelOrMethod, w.Message)
	default:
		return fmt.Sprintf("[%s] %s", w.Code, w.Message)
	}
}

func formatSpanLocation(file string, line, col int) string {
	if line <= 0 {
		return strings.TrimSpace(file)
	}
	if strings.TrimSpace(file) == "" {
		return fmt.Sprintf("line %d:%d", line, col)
	}
	return fmt.Sprintf("%s:%d:%d", file, line, col)
}

func firstExprSpanLoc(e ast.Expr) (string, int, int) {
	if e.Line > 0 {
		return e.File, e.Line, e.Col
	}
	if e.Receiver != nil {
		if f, l, c := firstExprSpanLoc(*e.Receiver); l > 0 {
			return f, l, c
		}
	}
	for _, a := range e.Args {
		if f, l, c := firstExprSpanLoc(a); l > 0 {
			return f, l, c
		}
	}
	for _, el := range e.Tuple {
		if f, l, c := firstExprSpanLoc(el); l > 0 {
			return f, l, c
		}
	}
	if e.BlockBody != nil {
		for _, asgn := range e.BlockBody.Assigns {
			if f, l, c := firstExprSpanLoc(asgn.Value); l > 0 {
				return f, l, c
			}
		}
		if f, l, c := firstExprSpanLoc(e.BlockBody.Result); l > 0 {
			return f, l, c
		}
	}
	return e.File, 0, 0
}

// AnalyzeCorpusPerf runs all 6 static performance lint checks over a validated Laminate Corpus
// and returns deterministically sorted, deduplicated PerfWarning diagnostics.
func AnalyzeCorpusPerf(c *ast.Corpus) ([]PerfWarning, error) {
	if c == nil {
		return nil, fmt.Errorf("nil corpus")
	}
	InitLamPrimitives()
	if err := c.ValidateAndSortDAG(); err != nil {
		return nil, err
	}

	ctx := newPerfAnalyzer(c)
	ctx.checkSubULPF32Tolerances()
	if err := ctx.analyzeKernelsAndStages(); err != nil {
		return nil, err
	}
	ctx.analyzeStandaloneMethods()

	return ctx.finalizeWarnings(), nil
}

type perfAnalyzer struct {
	corpus       *ast.Corpus
	shapeMap     map[string]ast.ShapeDecl
	slotNames    map[string]bool
	constMap     map[string]ast.ConstDecl
	modMethods   map[string]ast.MethodDecl
	instMethods  map[string]ast.MethodDecl
	methodsBySel map[string][]ast.MethodDecl

	gradKernels    map[string]bool // kernel Selector -> @grad
	gradMethods    map[string]bool // MethodDecl.Key() -> @grad or transitively called by @grad
	reachableMeths map[string]bool // reachable from any user kernel or .lay method

	checkedSelectLocs map[string]bool // avoid duplicate PERF_EAGER_SELECT on same source span
	warnings          []PerfWarning
}

func newPerfAnalyzer(c *ast.Corpus) *perfAnalyzer {
	pa := &perfAnalyzer{
		corpus:            c,
		shapeMap:          c.ShapeMap(),
		slotNames:         map[string]bool{},
		constMap:          c.ConstMap(),
		modMethods:        c.ModuleMethodMap(),
		instMethods:       c.InstanceMethodMap(),
		methodsBySel:      map[string][]ast.MethodDecl{},
		gradKernels:       map[string]bool{},
		gradMethods:       map[string]bool{},
		reachableMeths:    map[string]bool{},
		checkedSelectLocs: map[string]bool{},
	}
	for _, sd := range c.Shapes {
		for _, sl := range sd.Slots {
			if sl.Name != "" {
				pa.slotNames[sl.Name] = true
			}
		}
	}
	for _, md := range c.Methods {
		if md.IsInstance {
			pa.methodsBySel[md.Selector] = append(pa.methodsBySel[md.Selector], md)
		}
	}
	pa.computeReachabilityAndGradClosure()
	return pa
}

func (pa *perfAnalyzer) emit(w PerfWarning) {
	if w.Severity == "" {
		w.Severity = PerfSeverityWarning
	}
	pa.warnings = append(pa.warnings, w)
}

func (pa *perfAnalyzer) finalizeWarnings() []PerfWarning {
	if len(pa.warnings) == 0 {
		return nil
	}
	type dedupKey struct {
		code  string
		loc   string
		owner string
		msg   string
	}
	seen := make(map[dedupKey]bool, len(pa.warnings))
	out := make([]PerfWarning, 0, len(pa.warnings))
	for _, w := range pa.warnings {
		dk := dedupKey{code: w.Code, loc: w.Location, owner: w.KernelOrMethod, msg: w.Message}
		if !seen[dk] {
			seen[dk] = true
			out = append(out, w)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i], out[j]
		if a.Location != b.Location {
			if a.Location == "" {
				return false
			}
			if b.Location == "" {
				return true
			}
			return a.Location < b.Location
		}
		if a.KernelOrMethod != b.KernelOrMethod {
			return a.KernelOrMethod < b.KernelOrMethod
		}
		if a.Code != b.Code {
			return a.Code < b.Code
		}
		return a.Message < b.Message
	})
	return out
}

func isUserKernelDecl(c *ast.Corpus, kd ast.KernelDecl) bool {
	return !kd.IsSynthesized && !ast.IsGeneratedADKernel(c, kd)
}

func isUserMethodDecl(md ast.MethodDecl) bool {
	if md.IsSynthesized {
		return false
	}
	if strings.HasPrefix(md.Selector, "__") || strings.Contains(md.Selector, "__f64lit") {
		return false
	}
	return true
}

func formatMethodOwnerLabel(md ast.MethodDecl) string {
	if md.IsInstance && md.Receiver != "" {
		return md.Receiver + "." + md.Selector
	}
	return md.Selector
}

func (pa *perfAnalyzer) collectBodyCallees(b ast.Body) []string {
	var keys []string
	seen := map[string]bool{}
	addKey := func(k string) {
		if !seen[k] {
			seen[k] = true
			keys = append(keys, k)
		}
	}
	var walkE func(e ast.Expr)
	var walkB func(body ast.Body)
	walkB = func(body ast.Body) {
		for _, a := range body.Assigns {
			walkE(a.Value)
		}
		walkE(body.Result)
	}
	walkE = func(e ast.Expr) {
		switch e.Kind {
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				walkE(el)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				walkB(*e.BlockBody)
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendModuleMethod {
				mk := e.TargetModule + "." + e.Selector
				if _, ok := pa.modMethods[mk]; ok {
					addKey(mk)
				}
			} else if e.SendKind == ast.SendValue {
				sel := e.EffectiveSelector(pa.corpus.Dialect)
				for _, cand := range pa.methodsBySel[sel] {
					addKey(cand.Key())
				}
				if e.Receiver != nil {
					walkE(*e.Receiver)
				}
			}
			for _, a := range e.Args {
				walkE(a)
			}
		}
	}
	walkB(b)
	return keys
}

func (pa *perfAnalyzer) computeReachabilityAndGradClosure() {
	kernMap := pa.corpus.KernelMap()
	for _, sp := range pa.corpus.ScalaGradSpecs {
		if sp.IsKernel {
			pa.gradKernels[sp.OrigName] = true
		} else {
			pa.gradMethods[sp.Module+"."+sp.MonoPrimalSel] = true
		}
	}
	for _, kd := range pa.corpus.Kernels {
		if !isUserKernelDecl(pa.corpus, kd) {
			continue
		}
		if _, hasVJP := kernMap[kd.Selector+".vjp"]; hasVJP {
			pa.gradKernels[kd.Selector] = true
		}
	}

	methodByKey := make(map[string]ast.MethodDecl, len(pa.corpus.Methods))
	for _, md := range pa.corpus.Methods {
		methodByKey[md.Key()] = md
	}

	var reachQ []string
	enqReach := func(k string) {
		if !pa.reachableMeths[k] {
			if _, ok := methodByKey[k]; ok {
				pa.reachableMeths[k] = true
				reachQ = append(reachQ, k)
			}
		}
	}

	var gradQ []string
	enqGrad := func(k string) {
		if !pa.gradMethods[k] {
			if _, ok := methodByKey[k]; ok {
				pa.gradMethods[k] = true
				gradQ = append(gradQ, k)
			}
		}
	}
	for k := range pa.gradMethods {
		if _, ok := methodByKey[k]; ok {
			gradQ = append(gradQ, k)
		}
	}

	for _, kd := range pa.corpus.Kernels {
		if !isUserKernelDecl(pa.corpus, kd) {
			continue
		}
		callees := pa.collectBodyCallees(kd.Body)
		isGradK := pa.gradKernels[kd.Selector]
		for _, ck := range callees {
			enqReach(ck)
			if isGradK {
				enqGrad(ck)
			}
		}
	}
	for _, md := range pa.corpus.Methods {
		if md.IsLay && !md.IsSynthesized {
			enqReach(md.Key())
		}
	}

	for len(reachQ) > 0 {
		cur := reachQ[0]
		reachQ = reachQ[1:]
		for _, ck := range pa.collectBodyCallees(methodByKey[cur].Body) {
			enqReach(ck)
		}
	}
	for len(gradQ) > 0 {
		cur := gradQ[0]
		gradQ = gradQ[1:]
		for _, ck := range pa.collectBodyCallees(methodByKey[cur].Body) {
			enqGrad(ck)
		}
	}
}

// =============================================================================
// Check 5: `PERF_F32_SUB_ULP_TOL` — Sub-ULP `F32` Tolerance Specialization
// =============================================================================

func (pa *perfAnalyzer) checkSubULPF32Tolerances() {
	if len(pa.corpus.SubULPF32TolSites) > 0 {
		kernSet := make(map[string]bool, len(pa.corpus.Kernels))
		for _, kd := range pa.corpus.Kernels {
			if isUserKernelDecl(pa.corpus, kd) {
				kernSet[kd.Selector] = true
			}
		}
		methSet := make(map[string]bool, len(pa.corpus.Methods))
		for _, md := range pa.corpus.Methods {
			if !md.IsSynthesized {
				methSet[md.Key()] = true
			}
		}

		for _, site := range pa.corpus.SubULPF32TolSites {
			// Skip sites from imported definitions pruned during dead-definition tree-shaking:
			if site.DeclKey != "" {
				if site.IsKernel && !kernSet[site.DeclKey] {
					continue
				}
				if !site.IsKernel && !methSet[site.DeclKey] {
					continue
				}
			}

			loc := formatSpanLocation(site.LayFile, site.LayLine, site.LayCol)
			if loc == "" && site.LamLine > 0 {
				loc = formatSpanLocation(site.LamFile, site.LamLine, site.LamCol)
			}
			isSubnormal := site.IsSubnormal || (site.Val > 0 && site.Val < ast.F32NormalMin)
			originNote := ""
			if site.LamFile != "" || site.LamMethod != "" {
				lamLoc := formatSpanLocation(site.LamFile, site.LamLine, site.LamCol)
				layLoc := formatSpanLocation(site.LayFile, site.LayLine, site.LayCol)
				fromDesc := ".lam"
				if site.LamMethod != "" {
					fromDesc = fmt.Sprintf(".lam '%s'", site.LamMethod)
				}
				if lamLoc != "" {
					fromDesc += " at " + lamLoc
				}
				atDesc := "F32"
				if layLoc != "" {
					atDesc = "F32 at " + layLoc
				}
				originNote = fmt.Sprintf(" (defined in %s, specialized to %s)", fromDesc, atDesc)
			}
			var msg string
			if isSubnormal {
				if site.Op == "solves" {
					msg = fmt.Sprintf("subnormal F32 '.solves(%g)' residual tolerance%s: %g is below F32 normal min (~1.18e-38, FLT_MIN) and underflows / flushes to zero (FTZ) on GPU; use selectPrec(1e-6, <f64Tol>) or widen to F64",
						site.Val, originNote, site.Val)
				} else {
					msg = fmt.Sprintf("subnormal F32 threshold comparison '%s %g'%s: %g is below F32 normal min (~1.18e-38, FLT_MIN) and underflows / flushes to zero (FTZ) on GPU; use a normalized F32 floor (>= 1.18e-38, e.g. selectPrec(1e-30, <f64Floor>)) or widen to F64",
						site.Op, site.Val, originNote, site.Val)
				}
			} else {
				fixHint := fmt.Sprintf("use selectPrec(1e-6, %g) to preserve F64 precision, widen to F64, or use an F32-representable tolerance (>= 1e-6)", site.Val)
				if !site.IsPolymorphic && site.LamFile == "" && site.LamMethod == "" {
					fixHint = fmt.Sprintf("widen to F64 or use an F32-representable tolerance (>= 1e-6, or selectPrec(1e-6, %g) in polymorphic code)", site.Val)
				}
				if site.Op == "solves" {
					msg = fmt.Sprintf("sub-ULP F32 '.solves(%g)' residual tolerance%s: %g is below F32 machine epsilon (~1.19e-7), risking spurious FAULT_NOCONVERGE; %s",
						site.Val, originNote, site.Val, fixHint)
				} else {
					msg = fmt.Sprintf("sub-ULP F32 tolerance comparison '%s %g'%s: %g is below F32 machine epsilon (~1.19e-7), so early-exit / convergence checks may never trigger; %s",
						site.Op, site.Val, originNote, site.Val, fixHint)
				}
			}
			pa.emit(PerfWarning{
				Code:           PerfF32SubULPTol,
				Severity:       PerfSeverityWarning,
				Location:       loc,
				KernelOrMethod: site.LayDecl,
				Message:        msg,
			})
		}
	}
}

// =============================================================================
// Lowered `.lay` Kernel & Stage Analysis (Checks 1, 2, 3, 4, 6)
// =============================================================================

func (pa *perfAnalyzer) analyzeKernelsAndStages() error {
	if !pa.corpus.IsLay {
		for _, kd := range pa.corpus.Kernels {
			if !isUserKernelDecl(pa.corpus, kd) {
				continue
			}
			env := newSelectLintEnv(false)
			for _, p := range kd.Params {
				isF64 := typeExprHasF64(pa.shapeMap, p.Type)
				env.vars[p.Name] = selectVarMeta{
					isUniform: false,
					isF64:     isF64,
					typeName:  typeExprReceiverName(p.Type),
				}
			}
			pa.lintBodyForEagerSelect(kd.Body, env, kd.Selector, nil)
		}
		return nil
	}

	loweredMethods := map[string]bool{}
	analyzePlan := func(plan *LayKernelPlan, ownerName string, isGrad bool) {
		for _, st := range plan.Stmts {
			if st.ViaMethod != "" {
				loweredMethods[st.ViaMethod] = true
			}
		}
		for _, cl := range plan.Closures {
			if cl.ViaMethod != "" {
				loweredMethods[cl.ViaMethod] = true
			}
			pa.checkClosureAffineGather(plan, cl, ownerName, isGrad)
			pa.checkClosureEagerSelect(cl, ownerName)
		}
		// If the kernel had no stage closures (pure-host kernel), inspect its AST body directly for eager selects:
		if len(plan.Closures) == 0 {
			env := newSelectLintEnv(false)
			for _, p := range plan.Kernel.Params {
				isF64 := typeExprHasF64(pa.shapeMap, p.Type)
				env.vars[p.Name] = selectVarMeta{
					isUniform: false,
					isF64:     isF64,
					typeName:  typeExprReceiverName(p.Type),
				}
			}
			pa.lintBodyForEagerSelect(plan.Kernel.Body, env, ownerName, nil)
		}

		pa.checkLoopInvariantStagesInBlock(plan, plan.Stmts, ownerName)
		pa.checkUnusedStagesInPlan(plan, ownerName)
		pa.checkUnfusedSiblingStagesInBlock(plan, plan.Stmts, ownerName)
	}

	for _, kd := range pa.corpus.Kernels {
		if !isUserKernelDecl(pa.corpus, kd) {
			continue
		}
		plan, err := LowerLayKernel(pa.corpus, kd)
		if err != nil {
			return fmt.Errorf("kernel %s: %w", kd.Selector, err)
		}
		analyzePlan(plan, kd.Selector, pa.gradKernels[kd.Selector])
	}

	// Also lower any standalone uncalled `@grad` stage `def`s so libraries without a `kernel def` still get stage checks:
	for _, sp := range pa.corpus.ScalaGradSpecs {
		if sp.IsKernel || !sp.IsStage || sp.IsCustom {
			continue
		}
		if loweredMethods[sp.OrigName] || loweredMethods[sp.MonoPrimalSel] {
			continue
		}
		md, ok := pa.modMethods[sp.Module+"."+sp.MonoPrimalSel]
		if !ok || md.IsSynthesized {
			continue
		}
		synthKD := ast.KernelDecl{
			Module:     sp.Module,
			IsLay:      true,
			Selector:   sp.OrigName,
			DimParams:  append([]string(nil), sp.DimParams...),
			Params:     append([]ast.KernelParam(nil), sp.Params...),
			ReturnType: sp.ReturnType.Clone(),
			Body:       md.Body.Clone(),
		}
		if plan, err := LowerLayKernel(pa.corpus, synthKD); err == nil {
			analyzePlan(plan, sp.OrigName, true)
		}
	}

	return nil
}

func (pa *perfAnalyzer) analyzeStandaloneMethods() {
	hasLayEntry := false
	if pa.corpus.IsLay {
		for _, kd := range pa.corpus.Kernels {
			if isUserKernelDecl(pa.corpus, kd) {
				hasLayEntry = true
				break
			}
		}
		if !hasLayEntry {
			for _, md := range pa.corpus.Methods {
				if md.IsLay && !md.IsSynthesized {
					hasLayEntry = true
					break
				}
			}
		}
	}

	for _, md := range pa.corpus.Methods {
		if !isUserMethodDecl(md) {
			continue
		}
		if strings.HasPrefix(md.ImportedFrom, "stdlib.") {
			continue
		}
		// In `.lay` packages with kernels/stage defs, skip completely unreferenced companion `.lam` library helpers.
		if hasLayEntry && !md.IsLay && !pa.reachableMeths[md.Key()] {
			continue
		}
		isF64 := strings.HasSuffix(md.Selector, "_lay_F64") || strings.Contains(md.Selector, "_F64")
		env := newSelectLintEnv(isF64)
		if md.IsInstance && md.Receiver != "" {
			env.selfTypeName = md.Receiver
		}
		for _, p := range md.Params {
			env.vars[p] = selectVarMeta{isUniform: false, isF64: isF64}
		}
		pa.lintBodyForEagerSelect(md.Body, env, formatMethodOwnerLabel(md), map[string]bool{md.Key(): true})
	}
}

func typeExprReceiverName(t ast.TypeExpr) string {
	switch t.Kind {
	case ast.TypeBuiltin:
		switch t.Name {
		case "f32", "f64":
			return "Float"
		case "i32":
			return "Int"
		case "bool":
			return "Bool"
		}
	case ast.TypeNamed:
		if t.Name == "Buf" || t.Name == "Buf2D" {
			return "Buffer"
		}
		return t.Name
	case ast.TypeTuple:
		return "Tuple"
	case ast.TypeArray:
		return "Array"
	}
	return ""
}

func typeExprHasF64(shapeMap map[string]ast.ShapeDecl, t ast.TypeExpr) bool {
	switch t.Kind {
	case ast.TypeBuiltin:
		return t.Name == "f64"
	case ast.TypeNamed:
		if t.Prec == "f64" || strings.HasSuffix(t.Name, "_F64") {
			return true
		}
		for _, va := range t.ValTypeArgs {
			if typeExprHasF64(shapeMap, va) {
				return true
			}
		}
		if sd, ok := shapeMap[t.Name]; ok && !sd.Untyped {
			for _, sl := range sd.Slots {
				if typeExprHasF64(shapeMap, sl.Type) {
					return true
				}
			}
		}
	case ast.TypeTuple:
		for _, el := range t.Tuple {
			if typeExprHasF64(shapeMap, el) {
				return true
			}
		}
	case ast.TypeArray:
		return t.Elem != nil && typeExprHasF64(shapeMap, *t.Elem)
	}
	return false
}

// =============================================================================
// Check 1: `PERF_EAGER_SELECT` — Heavy / Asymmetric `select(cond, onTrue, onFalse)`
// =============================================================================

type selectVarMeta struct {
	isUniform    bool // true when derived solely from thread-uniform HostCaps / constants
	isF64        bool
	isRuntimeB   bool   // true when variable refers to a captured runtime .lay Buf / Buf2D
	typeName     string // concrete or nominal receiver type when statically known (e.g. "Float", "Panel")
	elemTypeName string // element receiver type when isRuntimeB is true
}

type selectLintEnv struct {
	defaultF64      bool
	hasThreadInputs bool // true inside a .lay per-thread closure where uniform vs thread-varying is known
	selfUniform     bool
	selfIsBuf       bool
	selfTypeName    string
	vars            map[string]selectVarMeta
}

func newSelectLintEnv(defaultF64 bool) *selectLintEnv {
	return &selectLintEnv{
		defaultF64: defaultF64,
		vars:       map[string]selectVarMeta{},
	}
}

func (e *selectLintEnv) clone() *selectLintEnv {
	out := &selectLintEnv{
		defaultF64:      e.defaultF64,
		hasThreadInputs: e.hasThreadInputs,
		selfUniform:     e.selfUniform,
		selfIsBuf:       e.selfIsBuf,
		selfTypeName:    e.selfTypeName,
		vars:            make(map[string]selectVarMeta, len(e.vars)),
	}
	for k, v := range e.vars {
		out.vars[k] = v
	}
	return out
}

type armEstCost struct {
	wDyn       float64
	sfuCount   int
	divCount   int
	bufGathers int
}

func (a *armEstCost) add(o armEstCost) {
	a.wDyn += o.wDyn
	a.sfuCount += o.sfuCount
	a.divCount += o.divCount
	a.bufGathers += o.bufGathers
}

func (a armEstCost) scale(k int) armEstCost {
	if k <= 1 {
		return a
	}
	return armEstCost{
		wDyn:       a.wDyn * float64(k),
		sfuCount:   a.sfuCount * k,
		divCount:   a.divCount * k,
		bufGathers: a.bufGathers * k,
	}
}

func maxArmEstCost(a, b armEstCost) armEstCost {
	out := a
	if b.wDyn > out.wDyn {
		out.wDyn = b.wDyn
	}
	if b.sfuCount > out.sfuCount {
		out.sfuCount = b.sfuCount
	}
	if b.divCount > out.divCount {
		out.divCount = b.divCount
	}
	if b.bufGathers > out.bufGathers {
		out.bufGathers = b.bufGathers
	}
	return out
}

func (a armEstCost) isHeavy() bool {
	return a.wDyn >= perfEagerSelectMinWDyn ||
		a.sfuCount >= perfEagerSelectMinSFUs ||
		a.divCount >= perfEagerSelectMinDivs ||
		a.bufGathers >= 1
}

func (a armEstCost) summary() string {
	var parts []string
	parts = append(parts, fmt.Sprintf("est. W_dyn=%.1f", a.wDyn))
	if a.sfuCount > 0 {
		parts = append(parts, fmt.Sprintf("%d SFU op(s)", a.sfuCount))
	}
	if a.divCount > 0 {
		parts = append(parts, fmt.Sprintf("%d div(s)", a.divCount))
	}
	if a.bufGathers > 0 {
		parts = append(parts, fmt.Sprintf("%d buffer gather(s)", a.bufGathers))
	}
	return strings.Join(parts, ", ")
}

func (pa *perfAnalyzer) checkClosureEagerSelect(cl LayClosureRecord, kernelName string) {
	env := newSelectLintEnv(false)
	env.hasThreadInputs = true
	if cl.BlockEnv != nil {
		if cl.BlockEnv.hasSelf {
			sv := cl.BlockEnv.self
			env.selfUniform = sv.Kind == LayValHost
			env.selfIsBuf = sv.Kind == LayValBuf || sv.Kind == LayValContainer
			env.selfTypeName = sv.ReceiverTypeName()
			if sv.Kind == LayValHost && shapeHasF64Leaf(sv.HostShape) {
				env.defaultF64 = true
			}
		}
		for name, ov := range cl.BlockEnv.vars {
			switch ov.Kind {
			case LayValHost:
				f64 := shapeHasF64Leaf(ov.HostShape)
				env.vars[name] = selectVarMeta{isUniform: true, isF64: f64, typeName: ov.ReceiverTypeName()}
			case LayValBuf, LayValContainer:
				f64 := ov.Kind == LayValBuf && ov.View != nil && shapeHasF64Leaf(ov.View.ElemShape)
				elemTy := ""
				if ov.Kind == LayValBuf && ov.View != nil {
					elemTy = ov.View.ElemShape.ReceiverTypeName()
				}
				env.vars[name] = selectVarMeta{
					isUniform:    false,
					isF64:        f64,
					isRuntimeB:   true,
					typeName:     ov.ReceiverTypeName(),
					elemTypeName: elemTy,
				}
			case LayValPair:
				env.vars[name] = selectVarMeta{
					isUniform:  !ov.IsBufferOrZip(),
					isRuntimeB: ov.IsBufferOrZip(),
					typeName:   ov.ReceiverTypeName(),
				}
			}
		}
	}

	// Bind per-thread closure parameters as non-uniform (`isUniform: false`):
	parShapes := closureParamShapesForViews(cl.Views, len(cl.BlockPars))
	anyF64Par := false
	for i, bp := range cl.BlockPars {
		f64 := i < len(parShapes) && shapeHasF64Leaf(parShapes[i])
		if f64 {
			anyF64Par = true
		}
		tyName := ""
		if i < len(parShapes) && parShapes[i].Kind != 0 {
			tyName = parShapes[i].ReceiverTypeName()
		}
		env.vars[bp] = selectVarMeta{isUniform: false, isF64: f64, typeName: tyName}
	}
	if anyF64Par {
		env.defaultF64 = true
	}

	owner := kernelName
	if cl.ViaMethod != "" {
		owner = fmt.Sprintf("%s (in %s)", kernelName, cl.ViaMethod)
	}
	pa.lintBodyForEagerSelect(cl.RawBody, env, owner, map[string]bool{})
}

func closureParamShapesForViews(views []*LayBufView, numPars int) []Shape {
	out := make([]Shape, numPars)
	if len(views) == 1 && numPars == 2 {
		// `.fold(zero) { (acc, elem) => ... }`
		if views[0] != nil {
			out[0] = views[0].ElemShape
			out[1] = views[0].ElemShape
		}
		return out
	}
	for i := 0; i < numPars && i < len(views); i++ {
		if views[i] != nil {
			out[i] = views[i].ElemShape
		}
	}
	return out
}

func countBodyIdentUses(b ast.Body) map[string]int {
	counts := map[string]int{}
	var walkE func(e ast.Expr, shadowed map[string]bool)
	var walkB func(body ast.Body, shadowed map[string]bool)
	walkB = func(body ast.Body, shadowed map[string]bool) {
		cur := make(map[string]bool, len(shadowed))
		for k := range shadowed {
			cur[k] = true
		}
		for _, a := range body.Assigns {
			walkE(a.Value, cur)
			if a.Var != "" && cur[a.Var] {
				// shadowed by inner scope only
			}
		}
		walkE(body.Result, cur)
	}
	walkE = func(e ast.Expr, shadowed map[string]bool) {
		switch e.Kind {
		case ast.ExprIdent:
			if !e.IsConst && !shadowed[e.Sym] {
				counts[e.Sym]++
			}
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				walkE(el, shadowed)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				// Count reads of outer variables before any local shadowing:
				curSub := make(map[string]bool, len(shadowed)+len(e.BlockPars))
				for k := range shadowed {
					curSub[k] = true
				}
				for _, p := range e.BlockPars {
					curSub[p] = true
				}
				for _, a := range e.BlockBody.Assigns {
					walkE(a.Value, curSub)
					if a.Var != "" {
						curSub[a.Var] = true
					}
					for _, tp := range a.TuplePat {
						curSub[tp] = true
					}
				}
				walkE(e.BlockBody.Result, curSub)
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.Receiver != nil {
				walkE(*e.Receiver, shadowed)
			}
			for _, a := range e.Args {
				walkE(a, shadowed)
			}
		}
	}
	walkB(b, nil)
	return counts
}

func countIdentUsesInExpr(e ast.Expr) map[string]int {
	return countBodyIdentUses(ast.Body{Result: e})
}

func (pa *perfAnalyzer) exprIsCompileTimeConst(e ast.Expr, localAssigns map[string]ast.Expr, depth int) bool {
	if depth > 10 {
		return false
	}
	switch e.Kind {
	case ast.ExprInt, ast.ExprFloat, ast.ExprBool, ast.ExprZeroCot, ast.ExprSymbol:
		return true
	case ast.ExprIdent:
		if e.IsConst {
			return true
		}
		if rhs, ok := localAssigns[e.Sym]; ok {
			return pa.exprIsCompileTimeConst(rhs, localAssigns, depth+1)
		}
		return false
	case ast.ExprTuple:
		for _, el := range e.Tuple {
			if !pa.exprIsCompileTimeConst(el, localAssigns, depth+1) {
				return false
			}
		}
		return true
	case ast.ExprSend:
		op := e.EffectiveOp()
		if op != ast.OpNone && op != ast.OpAt && op != ast.OpApplyQuot {
			if e.Receiver != nil && !pa.exprIsCompileTimeConst(*e.Receiver, localAssigns, depth+1) {
				return false
			}
			for _, a := range e.Args {
				if !pa.exprIsCompileTimeConst(a, localAssigns, depth+1) {
					return false
				}
			}
			return e.Receiver != nil || len(e.Args) > 0
		}
	}
	return false
}

func (pa *perfAnalyzer) exprIsThreadUniform(e ast.Expr, env *selectLintEnv, localAssigns map[string]ast.Expr, depth int) (isUniform bool, hasRuntimeVar bool) {
	if !env.hasThreadInputs || depth > 12 {
		return false, false
	}
	var walk func(ex ast.Expr, d int) (bool, bool)
	walk = func(ex ast.Expr, d int) (bool, bool) {
		if d > 12 {
			return false, false
		}
		switch ex.Kind {
		case ast.ExprInt, ast.ExprFloat, ast.ExprBool, ast.ExprZeroCot, ast.ExprSymbol:
			return true, false
		case ast.ExprSelf:
			return env.selfUniform && !env.selfIsBuf, env.selfUniform
		case ast.ExprIdent:
			if ex.IsConst {
				return true, false
			}
			if rhs, ok := localAssigns[ex.Sym]; ok {
				return walk(rhs, d+1)
			}
			if vm, ok := env.vars[ex.Sym]; ok {
				if vm.isRuntimeB || !vm.isUniform {
					return false, true
				}
				return true, true
			}
			return false, false
		case ast.ExprTuple:
			hasRT := false
			for _, el := range ex.Tuple {
				u, rt := walk(el, d+1)
				if !u {
					return false, true
				}
				hasRT = hasRT || rt
			}
			return true, hasRT
		case ast.ExprSend:
			if ex.EffectiveOp() == ast.OpAt && ex.Receiver != nil {
				if pa.recvIsRuntimeBuf(*ex.Receiver, env) {
					// Even `buf(0)` reads DRAM, though `buf(uniform)` is technically uniform; treat gathers as non-host-cap.
					return false, true
				}
			}
			hasRT := false
			if ex.SendKind == ast.SendValue && ex.Receiver != nil {
				u, rt := walk(*ex.Receiver, d+1)
				if !u {
					return false, true
				}
				hasRT = hasRT || rt
			}
			for _, a := range ex.Args {
				u, rt := walk(a, d+1)
				if !u {
					return false, true
				}
				hasRT = hasRT || rt
			}
			return true, hasRT
		}
		return false, false
	}
	u, hasRT := walk(e, depth)
	return u && hasRT, hasRT
}

func (pa *perfAnalyzer) recvIsRuntimeBuf(recv ast.Expr, env *selectLintEnv) bool {
	switch recv.Kind {
	case ast.ExprSelf:
		return env.selfIsBuf
	case ast.ExprIdent:
		if strings.HasPrefix(recv.Sym, "_capbuf_") {
			return true
		}
		return env.vars[recv.Sym].isRuntimeB
	case ast.ExprSend:
		if recv.Receiver != nil {
			return pa.recvIsRuntimeBuf(*recv.Receiver, env)
		}
	}
	return false
}

func (pa *perfAnalyzer) inferExprF64(e ast.Expr, env *selectLintEnv, localAssigns map[string]ast.Expr, depth int) bool {
	if depth > 8 {
		return env.defaultF64
	}
	switch e.Kind {
	case ast.ExprFloat:
		if e.FloatSuffix == 'd' {
			return true
		}
		if e.FloatSuffix == 'f' {
			return false
		}
		return env.defaultF64
	case ast.ExprIdent:
		if strings.HasSuffix(e.Sym, "__f64lit") {
			return true
		}
		if rhs, ok := localAssigns[e.Sym]; ok {
			return pa.inferExprF64(rhs, env, localAssigns, depth+1)
		}
		if vm, ok := env.vars[e.Sym]; ok {
			return vm.isF64
		}
		return env.defaultF64
	case ast.ExprSend:
		op := e.EffectiveOp()
		if op == ast.OpToF64 {
			return true
		}
		if op == ast.OpToF32 {
			return false
		}
		if strings.HasSuffix(e.Selector, "_lay_F64") || strings.Contains(e.Selector, "__f64lit") {
			return true
		}
		if e.Receiver != nil && pa.inferExprF64(*e.Receiver, env, localAssigns, depth+1) {
			return true
		}
		for _, a := range e.Args {
			if pa.inferExprF64(a, env, localAssigns, depth+1) {
				return true
			}
		}
	}
	return env.defaultF64
}

func staticCollectionTripCount(recv ast.Expr) int {
	if recv.Kind == ast.ExprSend {
		if recv.EffectiveOp() == ast.OpIota && recv.Receiver != nil && recv.Receiver.Kind == ast.ExprInt && recv.Receiver.IntVal > 1 {
			return int(recv.Receiver.IntVal)
		}
		if recv.EffectiveOp() == ast.OpArrLit && len(recv.Args) > 1 {
			return len(recv.Args)
		}
	}
	return 1
}

func countBodyDefNames(b ast.Body) map[string]int {
	defs := map[string]int{}
	for _, a := range b.Assigns {
		if a.Var != "" && a.Var != "_" {
			defs[a.Var]++
		}
		for _, tp := range a.TuplePat {
			if tp != "" && tp != "_" {
				defs[tp]++
			}
		}
	}
	return defs
}

// computeArmExclusiveCone computes the transitive single-use/arm-exclusive cone of local bindings
// in `assignsSoFar` consumed exclusively by `arm`:
//   - A scalar `val v = rhs` (uniquely defined in the enclosing body) is arm-exclusive iff
//     `bodyUseCounts[v] > 0` and all `bodyUseCounts[v]` reads occur inside `arm` or inside already-arm-exclusive `rhs`s.
//   - A tuple destructuring `val (t1, ..., tk) = rhs` is arm-exclusive iff every non-`_` `ti` is uniquely defined,
//     has `coneUses[ti] == bodyUseCounts[ti]` (either unused `0` or exclusively consumed in the cone),
//     and at least one `ti` has `coneUses[ti] > 0`.
func computeArmExclusiveCone(
	arm ast.Expr,
	assignsSoFar []ast.AssignStmt,
	bodyDefCounts map[string]int,
	bodyUseCounts map[string]int,
) (
	exclusiveVars map[string]ast.Expr,
	exclusiveTuples map[int]ast.Expr,
	varToTupleIdx map[string]int,
) {
	exclusiveVars = map[string]ast.Expr{}
	exclusiveTuples = map[int]ast.Expr{}
	varToTupleIdx = map[string]int{}
	if len(assignsSoFar) == 0 || len(bodyUseCounts) == 0 {
		return exclusiveVars, exclusiveTuples, varToTupleIdx
	}

	coneUses := countIdentUsesInExpr(arm)
	admittedAssign := make([]bool, len(assignsSoFar))

	for {
		changed := false
		for idx := len(assignsSoFar) - 1; idx >= 0; idx-- {
			if admittedAssign[idx] {
				continue
			}
			a := assignsSoFar[idx]
			if a.Var != "" && a.Var != "_" {
				if bodyDefCounts[a.Var] != 1 {
					continue
				}
				tot := bodyUseCounts[a.Var]
				if tot > 0 && coneUses[a.Var] == tot {
					admittedAssign[idx] = true
					exclusiveVars[a.Var] = a.Value
					for k, c := range countIdentUsesInExpr(a.Value) {
						coneUses[k] += c
					}
					changed = true
				}
			} else if len(a.TuplePat) > 0 {
				allExcl := true
				anyUsed := false
				for _, tv := range a.TuplePat {
					if tv == "" || tv == "_" {
						continue
					}
					if bodyDefCounts[tv] != 1 || coneUses[tv] != bodyUseCounts[tv] {
						allExcl = false
						break
					}
					if coneUses[tv] > 0 {
						anyUsed = true
					}
				}
				if allExcl && anyUsed {
					admittedAssign[idx] = true
					exclusiveTuples[idx] = a.Value
					for _, tv := range a.TuplePat {
						if tv != "" && tv != "_" {
							varToTupleIdx[tv] = idx
						}
					}
					for k, c := range countIdentUsesInExpr(a.Value) {
						coneUses[k] += c
					}
					changed = true
				}
			}
		}
		if !changed {
			break
		}
	}
	return exclusiveVars, exclusiveTuples, varToTupleIdx
}

func stripMonoTypeSuffix(name string) string {
	for _, suf := range []string{"_lay_F32", "_lay_F64", "_F32", "_F64"} {
		if strings.HasSuffix(name, suf) {
			return strings.TrimSuffix(name, suf)
		}
	}
	if i := strings.Index(name, "_lay_"); i > 0 {
		return name[:i]
	}
	return name
}

func (pa *perfAnalyzer) lookupShapeDecl(typeName string) (ast.ShapeDecl, bool) {
	if typeName == "" {
		return ast.ShapeDecl{}, false
	}
	if sd, ok := pa.shapeMap[typeName]; ok {
		return sd, true
	}
	base := stripMonoTypeSuffix(typeName)
	if base != typeName {
		if sd, ok := pa.shapeMap[base]; ok {
			return sd, true
		}
	}
	return ast.ShapeDecl{}, false
}

func (pa *perfAnalyzer) shapeHasSlot(typeName, slot string) (ast.TypeExpr, bool) {
	sd, ok := pa.lookupShapeDecl(typeName)
	if !ok {
		return ast.TypeExpr{}, false
	}
	for _, sl := range sd.Slots {
		if sl.Name == slot {
			return sl.Type, true
		}
	}
	return ast.TypeExpr{}, false
}

func (pa *perfAnalyzer) inferExprReceiverType(
	e ast.Expr,
	env *selectLintEnv,
	localAssigns map[string]ast.Expr,
	shadowed map[string]bool,
	depth int,
) string {
	if depth > 8 {
		return ""
	}
	switch e.Kind {
	case ast.ExprFloat:
		return "Float"
	case ast.ExprInt:
		return "Int"
	case ast.ExprBool:
		return "Bool"
	case ast.ExprTuple:
		return "Tuple"
	case ast.ExprSelf:
		return env.selfTypeName
	case ast.ExprIdent:
		if e.IsConst {
			if cd, ok := pa.constMap[e.Sym]; ok {
				return pa.inferExprReceiverType(cd.Value, env, nil, nil, depth+1)
			}
			return ""
		}
		if shadowed[e.Sym] {
			return ""
		}
		if vm, ok := env.vars[e.Sym]; ok && vm.typeName != "" {
			return vm.typeName
		}
		if rhs, ok := localAssigns[e.Sym]; ok {
			return pa.inferExprReceiverType(rhs, env, localAssigns, shadowed, depth+1)
		}
	case ast.ExprBlock:
		if e.BlockBody != nil && len(e.BlockPars) == 0 {
			sub := make(map[string]bool, len(shadowed)+len(e.BlockBody.Assigns))
			for k := range shadowed {
				sub[k] = true
			}
			for _, a := range e.BlockBody.Assigns {
				if a.Var != "" {
					sub[a.Var] = true
				}
				for _, tp := range a.TuplePat {
					sub[tp] = true
				}
			}
			return pa.inferExprReceiverType(e.BlockBody.Result, env, localAssigns, sub, depth+1)
		}
	case ast.ExprSend:
		if e.SendKind == ast.SendShapeCtor || e.SendKind == ast.SendShapeFromTuple {
			if e.TargetShape != "" {
				return e.TargetShape
			}
			return e.Selector
		}
		op := e.EffectiveOp()
		switch op {
		case ast.OpSin, ast.OpCos, ast.OpExp, ast.OpSqrt, ast.OpToF32, ast.OpToF64:
			return "Float"
		case ast.OpDiv:
			if e.Receiver != nil && len(e.Args) == 1 {
				lt := pa.inferExprReceiverType(*e.Receiver, env, localAssigns, shadowed, depth+1)
				rt := pa.inferExprReceiverType(e.Args[0], env, localAssigns, shadowed, depth+1)
				if lt == "Int" && rt == "Int" {
					return "Int"
				}
				if lt == "Float" || rt == "Float" {
					return "Float"
				}
			}
		case ast.OpAdd, ast.OpSub, ast.OpMul:
			if e.Receiver != nil && len(e.Args) == 1 {
				lt := pa.inferExprReceiverType(*e.Receiver, env, localAssigns, shadowed, depth+1)
				rt := pa.inferExprReceiverType(e.Args[0], env, localAssigns, shadowed, depth+1)
				if lt == "Float" || rt == "Float" {
					return "Float"
				}
				if lt == "Int" && rt == "Int" {
					return "Int"
				}
			}
		case ast.OpNeg:
			if e.Receiver != nil {
				return pa.inferExprReceiverType(*e.Receiver, env, localAssigns, shadowed, depth+1)
			}
		case ast.OpMod:
			return "Int"
		case ast.OpLt, ast.OpLe, ast.OpGt, ast.OpGe, ast.OpEq, ast.OpNe, ast.OpNot, ast.OpAnd, ast.OpOr, ast.OpSolves:
			return "Bool"
		case ast.OpSelect, ast.OpIf:
			if len(e.Args) == 2 {
				if t0 := pa.inferExprReceiverType(e.Args[0], env, localAssigns, shadowed, depth+1); t0 != "" {
					return t0
				}
				return pa.inferExprReceiverType(e.Args[1], env, localAssigns, shadowed, depth+1)
			}
		case ast.OpAt:
			if e.Receiver != nil && e.Receiver.Kind == ast.ExprIdent && !shadowed[e.Receiver.Sym] {
				if vm, ok := env.vars[e.Receiver.Sym]; ok && vm.elemTypeName != "" {
					return vm.elemTypeName
				}
			}
		case ast.OpNone:
			if e.SendKind == ast.SendValue && e.Receiver != nil && len(e.Args) == 0 {
				rt := pa.inferExprReceiverType(*e.Receiver, env, localAssigns, shadowed, depth+1)
				if rt != "" {
					sel := e.EffectiveSelector(pa.corpus.Dialect)
					if slTy, ok := pa.shapeHasSlot(rt, sel); ok {
						return typeExprReceiverName(slTy)
					}
				}
			}
		}
	}
	return ""
}

func (pa *perfAnalyzer) resolveInstMethodForCall(
	e ast.Expr,
	env *selectLintEnv,
	localAssigns map[string]ast.Expr,
	shadowed map[string]bool,
	preferF64 bool,
) (ast.MethodDecl, bool) {
	if e.Receiver == nil {
		return ast.MethodDecl{}, false
	}
	sel := e.EffectiveSelector(pa.corpus.Dialect)
	arity := len(e.Args)
	recvType := pa.inferExprReceiverType(*e.Receiver, env, localAssigns, shadowed, 0)

	// 1. Known struct field projection (`len(e.Args) == 0` on a shape declaring slot `sel`) has 0 method cost.
	if arity == 0 && recvType != "" {
		if _, isField := pa.shapeHasSlot(recvType, sel); isField {
			return ast.MethodDecl{}, false
		}
	}

	// 2. Filter candidate instance methods by exact arity and non-synthesized status.
	rawCands := pa.methodsBySel[sel]
	if len(rawCands) == 0 {
		return ast.MethodDecl{}, false
	}
	var cands []ast.MethodDecl
	for _, m := range rawCands {
		if !m.IsSynthesized && len(m.Params) == arity {
			cands = append(cands, m)
		}
	}
	if len(cands) == 0 {
		return ast.MethodDecl{}, false
	}

	// 3. When receiver type is statically known, resolve strictly against that receiver type (or trait chain).
	if recvType != "" {
		if md, ok := ast.LookupInstanceMethodInMap(pa.instMethods, recvType, sel); ok && !md.IsSynthesized && len(md.Params) == arity {
			return md, true
		}
		baseRecv := stripMonoTypeSuffix(recvType)
		var baseMatches []ast.MethodDecl
		for _, m := range cands {
			if stripMonoTypeSuffix(m.Receiver) == baseRecv {
				baseMatches = append(baseMatches, m)
			}
		}
		if len(baseMatches) == 1 {
			return baseMatches[0], true
		}
		if len(baseMatches) > 1 {
			for _, m := range baseMatches {
				mIsF64 := strings.HasSuffix(m.Receiver, "_F64") || strings.HasSuffix(m.Selector, "_F64")
				if mIsF64 == preferF64 {
					return m, true
				}
			}
			return baseMatches[0], true
		}
		return ast.MethodDecl{}, false
	}

	// 4. Unknown receiver type (e.g. untyped `.lam` parameter):
	//    Never misattribute a potential 0-arg case-class field read (`p.area`) to an unrelated method!
	if arity == 0 && pa.slotNames[sel] {
		return ast.MethodDecl{}, false
	}
	if len(cands) == 1 {
		return cands[0], true
	}
	// Multiple candidates with unknown receiver: only resolve if all candidates are F32/F64 monomorphizations
	// of the exact same base receiver type; otherwise treat as ambiguous and skip.
	firstBase := stripMonoTypeSuffix(cands[0].Receiver)
	for _, m := range cands[1:] {
		if stripMonoTypeSuffix(m.Receiver) != firstBase {
			return ast.MethodDecl{}, false
		}
	}
	for _, m := range cands {
		mIsF64 := strings.HasSuffix(m.Receiver, "_F64") || strings.HasSuffix(m.Selector, "_F64")
		if mIsF64 == preferF64 {
			return m, true
		}
	}
	return cands[0], true
}

func (pa *perfAnalyzer) estimateExclusiveArmCost(
	arm ast.Expr,
	env *selectLintEnv,
	localAssigns map[string]ast.Expr,
	assignsSoFar []ast.AssignStmt,
	bodyDefCounts map[string]int,
	bodyUseCounts map[string]int,
	visitedMethods map[string]bool,
) armEstCost {
	exclusiveVars, exclusiveTuples, varToTupleIdx := computeArmExclusiveCone(arm, assignsSoFar, bodyDefCounts, bodyUseCounts)
	expandedVars := map[string]bool{}
	expandedTuples := map[int]bool{}

	var estExpr func(e ast.Expr, shadowed map[string]bool) armEstCost
	var estBody func(b ast.Body, shadowed map[string]bool) armEstCost

	estBody = func(b ast.Body, shadowed map[string]bool) armEstCost {
		var tot armEstCost
		cur := make(map[string]bool, len(shadowed)+len(b.Assigns))
		for k := range shadowed {
			cur[k] = true
		}
		for _, a := range b.Assigns {
			tot.add(estExpr(a.Value, cur))
			if a.Var != "" {
				cur[a.Var] = true
			}
			for _, tp := range a.TuplePat {
				cur[tp] = true
			}
		}
		tot.add(estExpr(b.Result, cur))
		return tot
	}

	estExpr = func(e ast.Expr, shadowed map[string]bool) armEstCost {
		if len(shadowed) == 0 && pa.exprIsCompileTimeConst(e, localAssigns, 0) {
			return armEstCost{}
		}
		if len(shadowed) > 0 && pa.exprIsCompileTimeConst(e, nil, 0) {
			return armEstCost{}
		}
		switch e.Kind {
		case ast.ExprIdent:
			if e.IsConst || shadowed[e.Sym] {
				return armEstCost{}
			}
			if rhs, isExcl := exclusiveVars[e.Sym]; isExcl && !expandedVars[e.Sym] {
				expandedVars[e.Sym] = true
				return estExpr(rhs, nil)
			}
			if tIdx, hasTup := varToTupleIdx[e.Sym]; hasTup && !expandedTuples[tIdx] {
				if rhs, isExcl := exclusiveTuples[tIdx]; isExcl {
					expandedTuples[tIdx] = true
					return estExpr(rhs, nil)
				}
			}
			return armEstCost{}

		case ast.ExprTuple:
			var tot armEstCost
			for _, el := range e.Tuple {
				tot.add(estExpr(el, shadowed))
			}
			return tot

		case ast.ExprBlock:
			if e.BlockBody != nil {
				sub := make(map[string]bool, len(shadowed)+len(e.BlockPars))
				for k := range shadowed {
					sub[k] = true
				}
				for _, bp := range e.BlockPars {
					sub[bp] = true
				}
				return estBody(*e.BlockBody, sub)
			}
			return armEstCost{}

		case ast.ExprSend:
			if e.SendKind == ast.SendShapeCtor || e.SendKind == ast.SendShapeFromTuple {
				var tot armEstCost
				for _, a := range e.Args {
					tot.add(estExpr(a, shadowed))
				}
				return tot
			}

			if e.SendKind == ast.SendModuleMethod {
				var tot armEstCost
				argF64 := env.defaultF64
				for _, a := range e.Args {
					tot.add(estExpr(a, shadowed))
					if pa.inferExprF64(a, env, localAssigns, 0) {
						argF64 = true
					}
				}
				mk := e.TargetModule + "." + e.Selector
				if md, ok := pa.modMethods[mk]; ok && !visitedMethods[mk] {
					tot.add(pa.estimateMethodBodyCost(md, argF64, visitedMethods))
				}
				return tot
			}

			op := e.EffectiveOp()
			if op == ast.OpIf && e.Receiver != nil && len(e.Args) == 2 {
				cCost := estExpr(*e.Receiver, shadowed)
				tCost := estExpr(e.Args[0], shadowed)
				fCost := estExpr(e.Args[1], shadowed)
				cCost.add(maxArmEstCost(tCost, fCost))
				return cCost
			}

			if (op == ast.OpMap || op == ast.OpFoldLeft || op == ast.OpScan) && e.Receiver != nil && len(e.Args) >= 1 {
				var tot armEstCost
				tot.add(estExpr(*e.Receiver, shadowed))
				trips := staticCollectionTripCount(*e.Receiver)
				fnIdx := len(e.Args) - 1
				if fnIdx == 1 {
					tot.add(estExpr(e.Args[0], shadowed))
				}
				bodyCost := estExpr(e.Args[fnIdx], shadowed).scale(trips)
				tot.add(bodyCost)
				return tot
			}

			var tot armEstCost
			if e.Receiver != nil {
				tot.add(estExpr(*e.Receiver, shadowed))
			}
			for _, a := range e.Args {
				tot.add(estExpr(a, shadowed))
			}

			isF64 := pa.inferExprF64(e, env, localAssigns, 0)
			alu := 1.0
			sfu := 4.0
			if isF64 {
				alu = 6.0
				sfu = 28.0
			}

			// User instance / extension method call:
			if op == ast.OpNone {
				if md, ok := pa.resolveInstMethodForCall(e, env, localAssigns, shadowed, isF64); ok && !visitedMethods[md.Key()] {
					tot.add(pa.estimateMethodBodyCost(md, isF64, visitedMethods))
				}
				return tot
			}

			switch op {
			case ast.OpSin, ast.OpCos, ast.OpExp, ast.OpSqrt:
				tot.sfuCount++
				tot.wDyn += sfu
			case ast.OpDiv:
				tot.divCount++
				tot.wDyn += alu
			case ast.OpMod:
				tot.divCount++
				tot.wDyn += 1.0
			case ast.OpAdd, ast.OpSub, ast.OpMul, ast.OpNeg, ast.OpToF32, ast.OpToF64:
				tot.wDyn += alu
			case ast.OpLt, ast.OpLe, ast.OpGt, ast.OpGe, ast.OpEq, ast.OpNe:
				tot.wDyn += alu
			case ast.OpNot, ast.OpAnd, ast.OpOr:
				tot.wDyn += 1.0
			case ast.OpSelect:
				tot.wDyn += alu
			case ast.OpAt:
				if e.Receiver != nil && !isShadowedIdent(*e.Receiver, shadowed) && pa.recvIsRuntimeBuf(*e.Receiver, env) {
					tot.bufGathers++
					tot.wDyn += 1.5
				} else if len(e.Args) == 1 && !pa.exprIsCompileTimeConst(e.Args[0], localAssigns, 0) {
					tot.wDyn += 1.5
				}
			case ast.OpSolves:
				tot.wDyn += alu
			}
			return tot
		}
		return armEstCost{}
	}

	return estExpr(arm, nil)
}

func isShadowedIdent(e ast.Expr, shadowed map[string]bool) bool {
	return len(shadowed) > 0 && e.Kind == ast.ExprIdent && shadowed[e.Sym]
}

func (pa *perfAnalyzer) estimateMethodBodyCost(md ast.MethodDecl, isF64 bool, visited map[string]bool) armEstCost {
	key := md.Key()
	nextVisited := make(map[string]bool, len(visited)+1)
	for k, v := range visited {
		nextVisited[k] = v
	}
	nextVisited[key] = true

	subEnv := newSelectLintEnv(isF64 || strings.HasSuffix(md.Selector, "_lay_F64") || strings.Contains(md.Selector, "__f64lit"))
	if md.IsInstance && md.Receiver != "" {
		subEnv.selfTypeName = md.Receiver
	}
	for _, p := range md.Params {
		subEnv.vars[p] = selectVarMeta{isF64: subEnv.defaultF64}
	}
	localAssigns := map[string]ast.Expr{}
	for _, a := range md.Body.Assigns {
		if a.Var != "" {
			localAssigns[a.Var] = a.Value
		}
	}
	// Estimate whole body cost by wrapping `md.Body` as a 0-arg block (`assignsSoFar: nil` and `bodyUseCounts: nil`
	// because `estBody` already sums every `Assign.Value` in `md.Body` once).
	bc := md.Body
	blk := ast.Expr{Kind: ast.ExprBlock, BlockBody: &bc}
	return pa.estimateExclusiveArmCost(blk, subEnv, localAssigns, nil, nil, nil, nextVisited)
}

func (pa *perfAnalyzer) lintBodyForEagerSelect(
	b ast.Body,
	env *selectLintEnv,
	owner string,
	callStack map[string]bool,
) {
	if callStack == nil {
		callStack = map[string]bool{}
	}
	scope := env.clone()
	defCounts := countBodyDefNames(b)
	useCounts := countBodyIdentUses(b)
	localAssigns := map[string]ast.Expr{}
	var assignsSoFar []ast.AssignStmt

	var scanExpr func(e ast.Expr)
	scanExpr = func(e ast.Expr) {
		switch e.Kind {
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				scanExpr(el)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				childEnv := scope.clone()
				for _, bp := range e.BlockPars {
					childEnv.vars[bp] = selectVarMeta{isUniform: false, isF64: scope.defaultF64}
				}
				pa.lintBodyForEagerSelect(*e.BlockBody, childEnv, owner, callStack)
			}
		case ast.ExprSend:
			op := e.EffectiveOp()
			// Propagate thread-uniformity into user value helper calls when analyzing a .lay closure:
			if scope.hasThreadInputs {
				pa.propagateClosureCallToMethod(e, scope, localAssigns, callStack)
			}
			if op == ast.OpSelect && e.Receiver != nil && len(e.Args) == 2 {
				pa.inspectSelectExpr(e, scope, localAssigns, assignsSoFar, defCounts, useCounts, owner)
			}
			if e.Receiver != nil {
				scanExpr(*e.Receiver)
			}
			for _, a := range e.Args {
				scanExpr(a)
			}
		}
	}

	for _, a := range b.Assigns {
		scanExpr(a.Value)
		u, _ := pa.exprIsThreadUniform(a.Value, scope, localAssigns, 0)
		f64 := pa.inferExprF64(a.Value, scope, localAssigns, 0)
		tyName := pa.inferExprReceiverType(a.Value, scope, localAssigns, nil, 0)
		assignsSoFar = append(assignsSoFar, a)
		if a.Var != "" {
			localAssigns[a.Var] = a.Value
			scope.vars[a.Var] = selectVarMeta{isUniform: u, isF64: f64, typeName: tyName}
		} else if len(a.TuplePat) > 0 {
			for _, tv := range a.TuplePat {
				delete(localAssigns, tv)
				scope.vars[tv] = selectVarMeta{isUniform: u, isF64: f64}
			}
		}
	}
	scanExpr(b.Result)
}

func (pa *perfAnalyzer) propagateClosureCallToMethod(
	e ast.Expr,
	env *selectLintEnv,
	localAssigns map[string]ast.Expr,
	callStack map[string]bool,
) {
	var md ast.MethodDecl
	var ok bool
	selfUniform := false
	selfF64 := env.defaultF64
	selfTyName := ""

	if e.SendKind == ast.SendModuleMethod {
		md, ok = pa.modMethods[e.TargetModule+"."+e.Selector]
	} else if e.SendKind == ast.SendValue && e.EffectiveOp() == ast.OpNone && e.Receiver != nil {
		selfUniform, _ = pa.exprIsThreadUniform(*e.Receiver, env, localAssigns, 0)
		selfF64 = pa.inferExprF64(*e.Receiver, env, localAssigns, 0)
		selfTyName = pa.inferExprReceiverType(*e.Receiver, env, localAssigns, nil, 0)
		md, ok = pa.resolveInstMethodForCall(e, env, localAssigns, nil, selfF64)
	}
	if !ok || md.IsLay || md.IsSynthesized || strings.HasPrefix(md.ImportedFrom, "stdlib.") {
		return
	}
	if len(e.Args) != len(md.Params) || callStack[md.Key()] {
		return
	}
	calleeEnv := newSelectLintEnv(selfF64)
	calleeEnv.hasThreadInputs = true
	calleeEnv.selfUniform = selfUniform
	if selfTyName != "" {
		calleeEnv.selfTypeName = selfTyName
	} else if md.IsInstance && md.Receiver != "" {
		calleeEnv.selfTypeName = md.Receiver
	}
	anyF64 := selfF64
	for i, p := range md.Params {
		u, _ := pa.exprIsThreadUniform(e.Args[i], env, localAssigns, 0)
		f64 := pa.inferExprF64(e.Args[i], env, localAssigns, 0)
		argTy := pa.inferExprReceiverType(e.Args[i], env, localAssigns, nil, 0)
		if f64 {
			anyF64 = true
		}
		calleeEnv.vars[p] = selectVarMeta{isUniform: u, isF64: f64, typeName: argTy}
	}
	calleeEnv.defaultF64 = anyF64

	nextStack := make(map[string]bool, len(callStack)+1)
	for k, v := range callStack {
		nextStack[k] = v
	}
	nextStack[md.Key()] = true
	pa.lintBodyForEagerSelect(md.Body, calleeEnv, formatMethodOwnerLabel(md), nextStack)
}

func (pa *perfAnalyzer) inspectSelectExpr(
	e ast.Expr,
	env *selectLintEnv,
	localAssigns map[string]ast.Expr,
	assignsSoFar []ast.AssignStmt,
	defCounts map[string]int,
	useCounts map[string]int,
	owner string,
) {
	cond := *e.Receiver
	// Compile-time constant boolean conditions are eliminated by 64-bit partial evaluation (§6.3) with 0 runtime cost.
	if pa.exprIsCompileTimeConst(cond, localAssigns, 0) {
		return
	}
	// Skip host-dispatched stage `select`s (lowered as `LayStmtIf` in `lay.go`).
	if pa.corpus.IsLay && (bodyContainsLayStageOp(pa.corpus, ast.Body{Result: e.Args[0]}) || bodyContainsLayStageOp(pa.corpus, ast.Body{Result: e.Args[1]})) {
		return
	}

	costTrue := pa.estimateExclusiveArmCost(e.Args[0], env, localAssigns, assignsSoFar, defCounts, useCounts, map[string]bool{})
	costFalse := pa.estimateExclusiveArmCost(e.Args[1], env, localAssigns, assignsSoFar, defCounts, useCounts, map[string]bool{})
	if !costTrue.isHeavy() && !costFalse.isHeavy() {
		return
	}

	f, l, col := firstExprSpanLoc(e)
	loc := formatSpanLocation(f, l, col)
	isUniform, _ := pa.exprIsThreadUniform(cond, env, localAssigns, 0)
	isKnownThreadVarying := env.hasThreadInputs && !isUniform
	if loc != "" {
		// Priority order across multiple call sites / passes for the same `select` span:
		//   1. `varying` (`env.hasThreadInputs && !isUniform`): at least one per-thread call site has a
		//      thread-varying condition, so NEVER claim the condition is globally thread-uniform.
		//   2. `uniform` (`env.hasThreadInputs && isUniform`): all observed per-thread call sites are uniform.
		//   3. `standalone` (`!env.hasThreadInputs`): fallback when not reached from a per-thread closure.
		if pa.checkedSelectLocs[loc+":varying"] {
			return
		}
		if isKnownThreadVarying {
			if pa.checkedSelectLocs[loc+":uniform"] || pa.checkedSelectLocs[loc+":standalone"] {
				filtered := pa.warnings[:0]
				for _, w := range pa.warnings {
					if !(w.Code == PerfEagerSelect && w.Location == loc) {
						filtered = append(filtered, w)
					}
				}
				pa.warnings = filtered
			}
			pa.checkedSelectLocs[loc+":varying"] = true
		} else if isUniform {
			if pa.checkedSelectLocs[loc+":uniform"] {
				return
			}
			if pa.checkedSelectLocs[loc+":standalone"] {
				filtered := pa.warnings[:0]
				for _, w := range pa.warnings {
					if !(w.Code == PerfEagerSelect && w.Location == loc) {
						filtered = append(filtered, w)
					}
				}
				pa.warnings = filtered
			}
			pa.checkedSelectLocs[loc+":uniform"] = true
		} else {
			if pa.checkedSelectLocs[loc+":uniform"] || pa.checkedSelectLocs[loc+":standalone"] {
				return
			}
			pa.checkedSelectLocs[loc+":standalone"] = true
		}
	}

	heavyArm := "onTrue"
	heavyCost := costTrue
	if costFalse.isHeavy() && (!costTrue.isHeavy() || costFalse.wDyn > costTrue.wDyn) {
		heavyArm = "onFalse"
		heavyCost = costFalse
	}

	var msg string
	if isUniform {
		msg = fmt.Sprintf("eager 'select' evaluates heavy %s arm unconditionally (%s); condition is thread-uniform (zero warp divergence); replace 'select' with 'if (...) ... else ...' to skip untaken work",
			heavyArm, heavyCost.summary())
	} else {
		msg = fmt.Sprintf("eager 'select' evaluates heavy %s arm unconditionally (%s); replace 'select' with per-thread 'if (...) ... else ...' to skip untaken work on coherent warps",
			heavyArm, heavyCost.summary())
	}

	pa.emit(PerfWarning{
		Code:           PerfEagerSelect,
		Severity:       PerfSeverityWarning,
		Location:       loc,
		KernelOrMethod: owner,
		Message:        msg,
	})
}

// =============================================================================
// Check 2: `PERF_AFFINE_GATHER` — Manual Index Gather `buf(idx)` / `buf(idx ± offset)`
// =============================================================================

type affineIdxKind int

const (
	affineIdxNone affineIdxKind = iota
	affineIdxIdentity
	affineIdxOffset
)

type iotaVarInfo struct {
	rootVar string
	dim     LayDim
}

type affineScanScope struct {
	shadowed      map[string]bool
	threadVarying map[string]bool
	localDefs     map[string]ast.Expr
	iotaVars      map[string]iotaVarInfo
	tupleViews    map[string]*LayBufView
}

func (s *affineScanScope) clone() *affineScanScope {
	out := &affineScanScope{
		shadowed:      make(map[string]bool, len(s.shadowed)),
		threadVarying: make(map[string]bool, len(s.threadVarying)),
		localDefs:     make(map[string]ast.Expr, len(s.localDefs)),
		iotaVars:      make(map[string]iotaVarInfo, len(s.iotaVars)),
		tupleViews:    make(map[string]*LayBufView, len(s.tupleViews)),
	}
	for k, v := range s.shadowed {
		out.shadowed[k] = v
	}
	for k, v := range s.threadVarying {
		out.threadVarying[k] = v
	}
	for k, v := range s.localDefs {
		out.localDefs[k] = v
	}
	for k, v := range s.iotaVars {
		out.iotaVars[k] = v
	}
	for k, v := range s.tupleViews {
		out.tupleViews[k] = v
	}
	return out
}

func (s *affineScanScope) shadowName(name string) {
	if name == "" || name == "_" {
		return
	}
	s.shadowed[name] = true
	delete(s.localDefs, name)
	delete(s.threadVarying, name)
	delete(s.tupleViews, name)
	for k, info := range s.iotaVars {
		if k == name || info.rootVar == name {
			delete(s.iotaVars, k)
		}
	}
}

func (s *affineScanScope) bindView(vw *LayBufView, exprKey, rootVar string) {
	if vw == nil || exprKey == "" || exprKey == "_" {
		return
	}
	switch vw.Kind {
	case LayViewIota:
		s.iotaVars[exprKey] = iotaVarInfo{rootVar: rootVar, dim: vw.Dim}
	case LayViewZip:
		s.tupleViews[exprKey] = vw
		s.bindView(vw.Left, fmt.Sprintf("(%s)._1", exprKey), rootVar)
		s.bindView(vw.Right, fmt.Sprintf("(%s)._2", exprKey), rootVar)
	}
}

func (pa *perfAnalyzer) checkClosureAffineGather(
	plan *LayKernelPlan,
	cl LayClosureRecord,
	kernelName string,
	kernelIsGrad bool,
) {
	if cl.BlockEnv == nil || len(cl.Views) == 0 || len(cl.BlockPars) == 0 {
		return
	}

	initScope := &affineScanScope{
		shadowed:      map[string]bool{},
		threadVarying: map[string]bool{},
		localDefs:     map[string]ast.Expr{},
		iotaVars:      map[string]iotaVarInfo{},
		tupleViews:    map[string]*LayBufView{},
	}
	for _, bp := range cl.BlockPars {
		if bp != "" && bp != "_" {
			initScope.shadowed[bp] = true
			initScope.threadVarying[bp] = true
		}
	}
	if len(cl.Views) == 1 && len(cl.BlockPars) == 2 {
		// `.fold(zero) { (acc, elem) => ... }`: second parameter binds to `cl.Views[0]`.
		initScope.bindView(cl.Views[0], cl.BlockPars[1], cl.BlockPars[1])
	} else {
		for i := 0; i < len(cl.Views) && i < len(cl.BlockPars); i++ {
			initScope.bindView(cl.Views[i], cl.BlockPars[i], cl.BlockPars[i])
		}
	}
	if len(initScope.iotaVars) == 0 && len(initScope.tupleViews) == 0 {
		return
	}

	isGrad := kernelIsGrad
	if !isGrad && cl.ViaMethod != "" {
		// Check if the enclosing helper method itself is @grad or in the @grad closure:
		for k := range pa.gradMethods {
			if strings.HasSuffix(k, "."+cl.ViaMethod) || strings.HasSuffix(k, ">>"+cl.ViaMethod) || k == cl.ViaMethod {
				isGrad = true
				break
			}
		}
	}

	owner := kernelName
	if cl.ViaMethod != "" {
		owner = fmt.Sprintf("%s (in %s)", kernelName, cl.ViaMethod)
	}

	var scanBody func(b ast.Body, sc *affineScanScope)
	var scanExpr func(e ast.Expr, sc *affineScanScope)

	scanBody = func(b ast.Body, sc *affineScanScope) {
		cur := sc.clone()
		for _, a := range b.Assigns {
			scanExpr(a.Value, cur)
			varies := exprDependsOnVars(a.Value, cur.threadVarying)
			if a.Var != "" {
				var aliasIota *iotaVarInfo
				var aliasTup *LayBufView
				if a.Value.Kind == ast.ExprIdent {
					if info, ok := cur.iotaVars[a.Value.Sym]; ok {
						cp := info
						aliasIota = &cp
					}
					if vw, ok := cur.tupleViews[a.Value.Sym]; ok {
						aliasTup = vw
					}
				} else if a.Value.Kind == ast.ExprSend && a.Value.EffectiveOp() == ast.OpTupleProj {
					key := ast.FormatExpr(a.Value)
					if info, ok := cur.iotaVars[key]; ok {
						cp := info
						aliasIota = &cp
					}
					if vw, ok := cur.tupleViews[key]; ok {
						aliasTup = vw
					}
				}
				cur.shadowName(a.Var)
				if !exprDependsOnVars(a.Value, map[string]bool{a.Var: true}) {
					cur.localDefs[a.Var] = a.Value
				}
				if varies {
					cur.threadVarying[a.Var] = true
				}
				if aliasIota != nil {
					cur.iotaVars[a.Var] = iotaVarInfo{rootVar: a.Var, dim: aliasIota.dim}
				}
				if aliasTup != nil {
					cur.bindView(aliasTup, a.Var, a.Var)
				}
			} else {
				var tupVw *LayBufView
				if a.Value.Kind == ast.ExprIdent && len(a.TuplePat) == 2 {
					tupVw = cur.tupleViews[a.Value.Sym]
				}
				for _, tp := range a.TuplePat {
					if tp == "" || tp == "_" {
						continue
					}
					cur.shadowName(tp)
					if varies {
						cur.threadVarying[tp] = true
					}
				}
				if tupVw != nil {
					cur.bindView(tupVw.Left, a.TuplePat[0], a.TuplePat[0])
					cur.bindView(tupVw.Right, a.TuplePat[1], a.TuplePat[1])
				}
			}
		}
		scanExpr(b.Result, cur)
	}

	scanExpr = func(e ast.Expr, sc *affineScanScope) {
		switch e.Kind {
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				scanExpr(el, sc)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				sub := sc.clone()
				for _, bp := range e.BlockPars {
					if bp != "" && bp != "_" {
						sub.shadowName(bp)
						sub.threadVarying[bp] = true
					}
				}
				scanBody(*e.BlockBody, sub)
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.EffectiveOp() == ast.OpAt && e.Receiver != nil && len(e.Args) == 1 {
				if bufLabel, bufDim, ok := resolveCaptured1DBuf(*e.Receiver, cl.BlockEnv, sc.shadowed); ok && len(sc.iotaVars) > 0 {
					keys := make([]string, 0, len(sc.iotaVars))
					for k := range sc.iotaVars {
						keys = append(keys, k)
					}
					sort.Strings(keys)
					for _, idxExprKey := range keys {
						iotaDim := sc.iotaVars[idxExprKey].dim
						if !bufDim.Equal(iotaDim) {
							continue
						}
						kind := classifyAffineIndexExpr(e.Args[0], idxExprKey, sc.localDefs, sc.threadVarying)
						if kind == affineIdxNone {
							continue
						}
						f, l, col := firstExprSpanLoc(e)
						if l == 0 {
							f, l, col = cl.SpanFile, cl.SpanLine, cl.SpanCol
						}
						loc := formatSpanLocation(f, l, col)
						dimStr := iotaDim.Display()
						idxStr := ast.FormatExpr(e.Args[0])
						gradNote := ""
						if isGrad {
							gradNote = "; in @grad reverse-mode AD, random 'buf(idx)' gathers differentiate into multi-pass atomic 'scatterAdd' stages instead of zero-atomic pull/shift3d adjoints"
						}
						var msg string
						if kind == affineIdxIdentity {
							msg = fmt.Sprintf("closure over (0 until %s) manually gathers '%s(%s)' from same-dimension 1D Buf[_, %s]; fuse directly via '%s.view' (or '.zip(%s)') instead of random index gather%s",
								dimStr, bufLabel, idxStr, dimStr, bufLabel, bufLabel, gradNote)
						} else {
							msg = fmt.Sprintf("closure over (0 until %s) manually gathers neighbor '%s(%s)' from same-dimension 1D Buf[_, %s]; use '%s.view.shift3d(dims, delta, Halo.*)' (or '%s.shift3d(...)') instead of affine index gather%s",
								dimStr, bufLabel, idxStr, dimStr, bufLabel, bufLabel, gradNote)
						}
						pa.emit(PerfWarning{
							Code:           PerfAffineGather,
							Severity:       PerfSeverityWarning,
							Location:       loc,
							KernelOrMethod: owner,
							Message:        msg,
						})
						break
					}
				}
			}
			if e.Receiver != nil {
				scanExpr(*e.Receiver, sc)
			}
			for _, a := range e.Args {
				scanExpr(a, sc)
			}
		}
	}

	scanBody(cl.RawBody, initScope)
	_ = plan
}

func resolveCaptured1DBuf(recv ast.Expr, env *layEnv, shadowed map[string]bool) (label string, dim LayDim, ok bool) {
	var resolveVal func(e ast.Expr) (LayVal, string, bool)
	resolveVal = func(e ast.Expr) (LayVal, string, bool) {
		switch e.Kind {
		case ast.ExprSelf:
			if env.hasSelf {
				return env.self, "this", true
			}
		case ast.ExprIdent:
			if !e.IsConst && !shadowed[e.Sym] {
				if v, exists := env.vars[e.Sym]; exists {
					return v, e.Sym, true
				}
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.Receiver != nil && len(e.Args) == 0 {
				pv, pl, pOK := resolveVal(*e.Receiver)
				if !pOK {
					return LayVal{}, "", false
				}
				if e.EffectiveOp() == ast.OpTupleProj && pv.Kind == LayValPair {
					// Project tuple element 1-based:
					arity := layPairTupleArity(pv)
					if e.TupleIdx >= 1 && e.TupleIdx <= arity {
						cur := pv
						for s := 1; s < e.TupleIdx; s++ {
							cur = *cur.Right
						}
						if e.TupleIdx < arity {
							return *cur.Left, fmt.Sprintf("%s._%d", pl, e.TupleIdx), true
						}
						return cur, fmt.Sprintf("%s._%d", pl, e.TupleIdx), true
					}
				}
				if pv.Kind == LayValContainer {
					sel := e.EffectiveSelector(ast.DialectScala)
					for i, sn := range pv.SlotNames {
						if sn == sel {
							return pv.Fields[i], pl + "." + sn, true
						}
					}
				}
			}
		}
		return LayVal{}, "", false
	}

	v, lbl, found := resolveVal(recv)
	if !found || v.Kind != LayValBuf || v.View == nil || v.View.Is2D {
		return "", LayDim{}, false
	}
	return lbl, v.View.Dim, true
}

func exprDependsOnVars(e ast.Expr, vars map[string]bool) bool {
	if len(vars) == 0 {
		return false
	}
	found := false
	var walk func(ex ast.Expr, shadowed map[string]bool)
	walk = func(ex ast.Expr, shadowed map[string]bool) {
		if found {
			return
		}
		switch ex.Kind {
		case ast.ExprIdent:
			if !ex.IsConst && !shadowed[ex.Sym] && vars[ex.Sym] {
				found = true
			}
		case ast.ExprTuple:
			for _, el := range ex.Tuple {
				walk(el, shadowed)
			}
		case ast.ExprBlock:
			if ex.BlockBody != nil {
				sub := make(map[string]bool, len(shadowed)+len(ex.BlockPars)+len(ex.BlockBody.Assigns))
				for k := range shadowed {
					sub[k] = true
				}
				for _, bp := range ex.BlockPars {
					sub[bp] = true
				}
				for _, a := range ex.BlockBody.Assigns {
					walk(a.Value, sub)
					if a.Var != "" {
						sub[a.Var] = true
					}
					for _, tp := range a.TuplePat {
						sub[tp] = true
					}
				}
				walk(ex.BlockBody.Result, sub)
			}
		case ast.ExprSend:
			if ex.Receiver != nil {
				walk(*ex.Receiver, shadowed)
			}
			for _, a := range ex.Args {
				walk(a, shadowed)
			}
		}
	}
	walk(e, nil)
	return found
}

// classifyAffineIndexExpr decomposes `idxExpr` into `coeff * targetIdx + offset`
// where `offset` is completely independent of per-thread closure variables.
//   - `coeff == 1 && !hasOffset` -> `affineIdxIdentity` (`buf(idx)`)
//   - `coeff == 1 && hasOffset`  -> `affineIdxOffset` (`buf(idx + k)`, `buf(idx - stride)`)
func classifyAffineIndexExpr(
	idxExpr ast.Expr,
	targetIdxKey string,
	localDefs map[string]ast.Expr,
	threadVarying map[string]bool,
) affineIdxKind {
	type linForm struct {
		coeff     int
		hasOffset bool
		ok        bool
	}
	var decompose func(e ast.Expr, depth int) linForm
	decompose = func(e ast.Expr, depth int) linForm {
		if depth > 10 {
			return linForm{}
		}
		if e.Kind == ast.ExprIdent && e.Sym == targetIdxKey {
			return linForm{coeff: 1, hasOffset: false, ok: true}
		}
		if ast.FormatExpr(e) == targetIdxKey {
			return linForm{coeff: 1, hasOffset: false, ok: true}
		}
		if e.Kind == ast.ExprIdent && !e.IsConst {
			if rhs, hasDef := localDefs[e.Sym]; hasDef {
				return decompose(rhs, depth+1)
			}
		}
		if !exprDependsOnVars(e, threadVarying) {
			isZero := e.Kind == ast.ExprInt && e.IntVal == 0
			return linForm{coeff: 0, hasOffset: !isZero, ok: true}
		}
		if e.Kind == ast.ExprSend {
			op := e.EffectiveOp()
			if op == ast.OpAdd && e.Receiver != nil && len(e.Args) == 1 {
				l := decompose(*e.Receiver, depth+1)
				r := decompose(e.Args[0], depth+1)
				if !l.ok || !r.ok {
					return linForm{}
				}
				return linForm{coeff: l.coeff + r.coeff, hasOffset: l.hasOffset || r.hasOffset, ok: true}
			}
			if op == ast.OpSub && e.Receiver != nil && len(e.Args) == 1 {
				l := decompose(*e.Receiver, depth+1)
				r := decompose(e.Args[0], depth+1)
				if !l.ok || !r.ok {
					return linForm{}
				}
				return linForm{coeff: l.coeff - r.coeff, hasOffset: l.hasOffset || r.hasOffset, ok: true}
			}
			if op == ast.OpNeg && e.Receiver != nil && len(e.Args) == 0 {
				sub := decompose(*e.Receiver, depth+1)
				if !sub.ok {
					return linForm{}
				}
				return linForm{coeff: -sub.coeff, hasOffset: sub.hasOffset, ok: true}
			}
		}
		return linForm{}
	}

	lf := decompose(idxExpr, 0)
	if !lf.ok || lf.coeff != 1 {
		return affineIdxNone
	}
	if lf.hasOffset {
		return affineIdxOffset
	}
	return affineIdxIdentity
}

// =============================================================================
// Shared `.lay` Stage Introspection Helpers (Checks 3, 4, 6)
// =============================================================================

func isPerfTabulate2DStmt(plan *LayKernelPlan, st LayStmt) bool {
	if isTabulate2DStmt(st) {
		return true
	}
	if st.Kind == LayStmtCollect && plan != nil {
		return plan.Bufs[st.OutBufID].Is2D
	}
	return false
}

func describeLayStage(plan *LayKernelPlan, st LayStmt) (opName string, dimDesc string) {
	switch st.Kind {
	case LayStmtMatView:
		opName = "toBuf"
		if st.SrcView != nil {
			switch st.SrcView.Kind {
			case LayViewShift3D:
				opName = "shift3d.toBuf"
			case LayViewMap:
				opName = "view.map.toBuf"
			case LayViewZip:
				opName = "zip.toBuf"
			case LayViewIota:
				opName = "(0 until ...).toBuf"
			}
		}
		return opName, st.OutDim.Display()
	case LayStmtCollect:
		if isPerfTabulate2DStmt(plan, st) {
			if plan != nil {
				m := plan.Bufs[st.OutBufID]
				if m.Is2D {
					return "tabulate2d", m.RowsDim.Display() + " x " + m.ColsDim.Display()
				}
			}
			return "tabulate2d", st.OutDim.Display()
		}
		return "map", st.OutDim.Display()
	case LayStmtUnzip:
		return "unzipToBuf", st.OutDim.Display()
	case LayStmtInject:
		return "fold/sum", st.OutDim.Display()
	case LayStmtReduce2D:
		if st.OuterView != nil && st.InnerView != nil {
			return "reduce2d", st.OuterView.Dim.Display() + " x " + st.InnerView.Dim.Display()
		}
		return "reduce2d", st.OutDim.Display()
	case LayStmtScatterAdd:
		if len(st.Views) > 0 && st.Views[0] != nil {
			return "scatterAdd", st.Views[0].Dim.Display() + " -> " + st.OutDim.Display()
		}
		return "scatterAdd", st.OutDim.Display()
	case LayStmtLuSolve:
		return "Solver.luSolve", st.LuDim.Display() + " x " + st.LuDim.Display()
	case LayStmtLuFactor:
		return "Solver.luFactor", st.LuDim.Display() + " x " + st.LuDim.Display()
	case LayStmtLuSolveFactored:
		return "Solver.luSolveFactored", st.LuDim.Display() + " x " + st.LuDim.Display()
	case LayStmtKrylov:
		if st.KrylovIsBiCGSTAB {
			return "Solver.bicgstab", st.KrylovDim.Display()
		}
		return "Solver.pcg", st.KrylovDim.Display()
	case LayStmtConverge:
		return "Solver.converge", ""
	case LayStmtEvolve:
		return "Solver.evolve", ""
	case LayStmtIf:
		return "if/else", ""
	}
	return "stage", st.OutDim.Display()
}

func collectViewDependencies(v *LayBufView, bufs map[string]bool, hosts map[string]bool) {
	if v == nil {
		return
	}
	if v.Dim.HostVar != "" {
		hosts[v.Dim.HostVar] = true
	}
	switch v.Kind {
	case LayViewPhysical:
		if v.BufID != "" {
			bufs[v.BufID] = true
		}
	case LayViewIota:
		if v.IotaLenHost != "" {
			hosts[v.IotaLenHost] = true
		}
	case LayViewShift3D:
		if v.DimsHostVar != "" {
			hosts[v.DimsHostVar] = true
		}
		if v.DeltaHostVar != "" {
			hosts[v.DeltaHostVar] = true
		}
		collectViewDependencies(v.Base, bufs, hosts)
	case LayViewZip:
		collectViewDependencies(v.Left, bufs, hosts)
		collectViewDependencies(v.Right, bufs, hosts)
	case LayViewMap:
		for _, hc := range v.MapHostCaps {
			hosts[hc] = true
		}
		for _, bc := range v.MapBufCaps {
			if bc.BufID != "" {
				bufs[bc.BufID] = true
			}
		}
		collectViewDependencies(v.Base, bufs, hosts)
	case LayViewGrid2DRow, LayViewGrid2DCol:
		if v.ColsDim.HostVar != "" {
			hosts[v.ColsDim.HostVar] = true
		}
		collectViewDependencies(v.Base, bufs, hosts)
	}
}

func collectStmtDirectInputs(st LayStmt, bufs map[string]bool, hosts map[string]bool) {
	if st.OutDim.HostVar != "" {
		hosts[st.OutDim.HostVar] = true
	}
	switch st.Kind {
	case LayStmtHost:
		for _, hv := range st.HostInVars {
			hosts[hv] = true
		}
		for _, bc := range st.HostBufCaps {
			bufs[bc.BufID] = true
		}
	case LayStmtMatView, LayStmtUnzip:
		collectViewDependencies(st.SrcView, bufs, hosts)
	case LayStmtCollect:
		for _, vw := range st.Views {
			collectViewDependencies(vw, bufs, hosts)
		}
		for _, hc := range st.HostCaps {
			hosts[hc] = true
		}
		for _, bc := range st.BufCaps {
			bufs[bc.BufID] = true
		}
	case LayStmtInject:
		if st.InitHostVar != "" {
			hosts[st.InitHostVar] = true
		}
		for _, vw := range st.Views {
			collectViewDependencies(vw, bufs, hosts)
		}
		for _, hc := range st.HostCaps {
			hosts[hc] = true
		}
		for _, bc := range st.BufCaps {
			bufs[bc.BufID] = true
		}
	case LayStmtReduce2D:
		if st.InitHostVar != "" {
			hosts[st.InitHostVar] = true
		}
		collectViewDependencies(st.OuterView, bufs, hosts)
		collectViewDependencies(st.InnerView, bufs, hosts)
		for _, hc := range st.HostCaps {
			hosts[hc] = true
		}
		for _, bc := range st.BufCaps {
			bufs[bc.BufID] = true
		}
	case LayStmtScatterAdd:
		if st.ScatterDestBufID != "" {
			bufs[st.ScatterDestBufID] = true
		}
		for _, vw := range st.Views {
			collectViewDependencies(vw, bufs, hosts)
		}
		for _, hc := range st.HostCaps {
			hosts[hc] = true
		}
		for _, bc := range st.BufCaps {
			bufs[bc.BufID] = true
		}
	case LayStmtLuSolve:
		bufs[st.LuMatBufID] = true
		bufs[st.LuRhsBufID] = true
	case LayStmtLuFactor:
		bufs[st.LuMatBufID] = true
	case LayStmtLuSolveFactored:
		bufs[st.LuMatBufID] = true
		bufs[st.LuPivBufID] = true
		bufs[st.LuRhsBufID] = true
	case LayStmtKrylov:
		bufs[st.KrylovRhsBufID] = true
		bufs[st.KrylovX0BufID] = true
		hosts[st.KrylovTolHostVar] = true
		hosts[st.KrylovMaxItersHostVar] = true
		collectBlockExternalReads(st.KrylovOpStmts, map[string]bool{st.KrylovOpInBufID: true}, nil, bufs, hosts)
		collectBlockExternalReads(st.KrylovPreStmts, map[string]bool{st.KrylovPreInBufID: true}, nil, bufs, hosts)
	case LayStmtIf:
		hosts[st.CondHostVar] = true
		collectBlockExternalReads(st.ThenStmts, nil, nil, bufs, hosts)
		collectBlockExternalReads(st.ElseStmts, nil, nil, bufs, hosts)
	case LayStmtConverge:
		hosts[st.ConvTolHostVar] = true
		hosts[st.ConvMaxItersHostVar] = true
		localB := map[string]bool{}
		localH := map[string]bool{}
		for _, sl := range st.ConvSlots {
			if sl.IsBuf {
				bufs[sl.InitID] = true
				localB[sl.InID] = true
			} else {
				hosts[sl.InitID] = true
				localH[sl.InID] = true
			}
		}
		collectBlockExternalReads(st.ConvStepStmts, localB, localH, bufs, hosts)
	case LayStmtEvolve:
		hosts[st.EvolveStepsHostVar] = true
		localB := map[string]bool{}
		localH := map[string]bool{}
		for _, sl := range st.EvolveSlots {
			if sl.IsBuf {
				bufs[sl.InitID] = true
				localB[sl.InID] = true
			} else {
				hosts[sl.InitID] = true
				localH[sl.InID] = true
			}
		}
		collectBlockExternalReads(st.EvolveStepStmts, localB, localH, bufs, hosts)
	}
}

func collectStmtOutputs(st LayStmt, bufs map[string]bool, hosts map[string]bool) {
	switch st.Kind {
	case LayStmtHost:
		if st.OutHostVar != "" {
			hosts[st.OutHostVar] = true
		}
	case LayStmtMatView, LayStmtCollect, LayStmtReduce2D, LayStmtScatterAdd, LayStmtLuSolve, LayStmtLuSolveFactored, LayStmtKrylov:
		if st.OutBufID != "" {
			bufs[st.OutBufID] = true
		}
	case LayStmtLuFactor:
		if st.OutBufID != "" {
			bufs[st.OutBufID] = true
		}
		if st.LuOutPivBufID != "" {
			bufs[st.LuOutPivBufID] = true
		}
	case LayStmtUnzip:
		for _, id := range st.UnzipBufIDs {
			bufs[id] = true
		}
	case LayStmtInject:
		if st.OutHostVar != "" {
			hosts[st.OutHostVar] = true
		}
	case LayStmtIf:
		for _, sl := range st.BranchSlots {
			if sl.IsBuf {
				bufs[sl.OutID] = true
			} else {
				hosts[sl.OutID] = true
			}
		}
	case LayStmtConverge:
		for _, sl := range st.ConvSlots {
			if sl.IsBuf {
				bufs[sl.OutID] = true
			} else {
				hosts[sl.OutID] = true
			}
		}
	case LayStmtEvolve:
		for _, sl := range st.EvolveSlots {
			if sl.IsBuf {
				bufs[sl.OutID] = true
			} else {
				hosts[sl.OutID] = true
			}
		}
		for _, aid := range st.EvolveAnchorBufIDs {
			if aid != "" {
				bufs[aid] = true
			}
		}
	}
}

func collectBlockExternalReads(stmts []LayStmt, definedBufs, definedHosts, extBufs, extHosts map[string]bool) {
	locB := map[string]bool{}
	locH := map[string]bool{}
	for k := range definedBufs {
		locB[k] = true
	}
	for k := range definedHosts {
		locH[k] = true
	}
	for _, st := range stmts {
		inB := map[string]bool{}
		inH := map[string]bool{}
		collectStmtDirectInputs(st, inB, inH)
		for b := range inB {
			if !locB[b] {
				extBufs[b] = true
			}
		}
		for h := range inH {
			if !locH[h] {
				extHosts[h] = true
			}
		}
		collectStmtOutputs(st, locB, locH)
	}
}

// =============================================================================
// Check 3: `PERF_LOOP_INVARIANT_STAGE` — Loop-Invariant `.lay` Stage in Solver Loops
// =============================================================================

func (pa *perfAnalyzer) checkLoopInvariantStagesInBlock(plan *LayKernelPlan, stmts []LayStmt, kernelName string) {
	for _, st := range stmts {
		switch st.Kind {
		case LayStmtIf:
			pa.checkLoopInvariantStagesInBlock(plan, st.ThenStmts, kernelName)
			pa.checkLoopInvariantStagesInBlock(plan, st.ElseStmts, kernelName)
		case LayStmtKrylov:
			pa.checkLoopStageBody(plan, "Solver.pcg/bicgstab", []LayConvergeSlot{{IsBuf: true, InID: st.KrylovOpInBufID}}, st.KrylovOpStmts, kernelName)
			pa.checkLoopStageBody(plan, "Solver.pcg/bicgstab", []LayConvergeSlot{{IsBuf: true, InID: st.KrylovPreInBufID}}, st.KrylovPreStmts, kernelName)
		case LayStmtConverge:
			pa.checkLoopStageBody(plan, "Solver.converge", st.ConvSlots, st.ConvStepStmts, kernelName)
			pa.checkLoopInvariantStagesInBlock(plan, st.ConvStepStmts, kernelName)
		case LayStmtEvolve:
			pa.checkLoopStageBody(plan, "Solver.evolve", st.EvolveSlots, st.EvolveStepStmts, kernelName)
			pa.checkLoopInvariantStagesInBlock(plan, st.EvolveStepStmts, kernelName)
		}
	}
}

func (pa *perfAnalyzer) checkLoopStageBody(
	plan *LayKernelPlan,
	solverLabel string,
	slots []LayConvergeSlot,
	stepStmts []LayStmt,
	kernelName string,
) {
	taintedBufs := map[string]bool{}
	taintedHosts := map[string]bool{}
	for _, sl := range slots {
		if sl.IsBuf {
			taintedBufs[sl.InID] = true
		} else {
			taintedHosts[sl.InID] = true
		}
	}

	var walkStepStmts func(list []LayStmt)
	walkStepStmts = func(list []LayStmt) {
		for _, st := range list {
			inB := map[string]bool{}
			inH := map[string]bool{}
			collectStmtDirectInputs(st, inB, inH)
			dependsOnState := false
			for b := range inB {
				if taintedBufs[b] {
					dependsOnState = true
					break
				}
			}
			if !dependsOnState {
				for h := range inH {
					if taintedHosts[h] {
						dependsOnState = true
						break
					}
				}
			}

			if st.Kind == LayStmtHost {
				if dependsOnState {
					taintedHosts[st.OutHostVar] = true
				}
				continue
			}

			if st.Kind == LayStmtIf {
				condTainted := taintedHosts[st.CondHostVar]
				if !condTainted {
					walkStepStmts(st.ThenStmts)
					walkStepStmts(st.ElseStmts)
				} else {
					// Propagate state taint through conditional arms without flagging state-gated branches as unconditional invariants:
					pa.propagateLoopTaintOnly(st.ThenStmts, taintedBufs, taintedHosts)
					pa.propagateLoopTaintOnly(st.ElseStmts, taintedBufs, taintedHosts)
				}
				for _, sl := range st.BranchSlots {
					armTainted := condTainted
					if sl.IsBuf {
						armTainted = armTainted || taintedBufs[sl.ThenID] || taintedBufs[sl.ElseID]
						if armTainted {
							taintedBufs[sl.OutID] = true
						}
					} else {
						armTainted = armTainted || taintedHosts[sl.ThenID] || taintedHosts[sl.ElseID]
						if armTainted {
							taintedHosts[sl.OutID] = true
						}
					}
				}
				continue
			}

			if dependsOnState {
				collectStmtOutputs(st, taintedBufs, taintedHosts)
				continue
			}

			// Stage has zero transitive dependency on loop state slots!
			opName, dimDesc := describeLayStage(plan, st)
			dimClause := ""
			if dimDesc != "" {
				dimClause = fmt.Sprintf(" (dim %s)", dimDesc)
			}
			owner := kernelName
			if st.ViaMethod != "" {
				owner = fmt.Sprintf("%s (in %s)", kernelName, st.ViaMethod)
			}
			loc := formatSpanLocation(st.SpanFile, st.SpanLine, st.SpanCol)
			pa.emit(PerfWarning{
				Code:           PerfLoopInvariantStage,
				Severity:       PerfSeverityWarning,
				Location:       loc,
				KernelOrMethod: owner,
				Message: fmt.Sprintf("loop-invariant .lay stage '%s'%s inside '%s' has zero dependency on loop state and re-runs identically every iteration; hoist it before '%s'",
					opName, dimClause, solverLabel, solverLabel),
			})
		}
	}

	walkStepStmts(stepStmts)
}

func (pa *perfAnalyzer) propagateLoopTaintOnly(stmts []LayStmt, taintedBufs, taintedHosts map[string]bool) {
	for _, st := range stmts {
		inB := map[string]bool{}
		inH := map[string]bool{}
		collectStmtDirectInputs(st, inB, inH)
		dep := false
		for b := range inB {
			if taintedBufs[b] {
				dep = true
				break
			}
		}
		if !dep {
			for h := range inH {
				if taintedHosts[h] {
					dep = true
					break
				}
			}
		}
		if dep {
			collectStmtOutputs(st, taintedBufs, taintedHosts)
		}
	}
}

// =============================================================================
// Check 4: `PERF_UNUSED_STAGE` — Discarded `.lay` Stage / Solver Output
// =============================================================================

func markLayValLive(v LayVal, liveBufs, liveHosts map[string]bool) {
	switch v.Kind {
	case LayValHost:
		if v.HostVar != "" {
			liveHosts[v.HostVar] = true
		}
	case LayValBuf:
		collectViewDependencies(v.View, liveBufs, liveHosts)
	case LayValPair:
		if v.Left != nil {
			markLayValLive(*v.Left, liveBufs, liveHosts)
		}
		if v.Right != nil {
			markLayValLive(*v.Right, liveBufs, liveHosts)
		}
	case LayValContainer:
		for _, f := range v.Fields {
			markLayValLive(f, liveBufs, liveHosts)
		}
	}
}

func (pa *perfAnalyzer) checkUnusedStagesInPlan(plan *LayKernelPlan, kernelName string) {
	liveBufs := map[string]bool{}
	liveHosts := map[string]bool{}
	for id, meta := range plan.Bufs {
		if meta.IsOutput {
			liveBufs[id] = true
		}
	}
	markLayValLive(plan.Result, liveBufs, liveHosts)
	pa.walkBlockLivenessBackward(plan, plan.Stmts, liveBufs, liveHosts, kernelName, true)
}

func (pa *perfAnalyzer) emitUnusedStageWarning(plan *LayKernelPlan, st LayStmt, kernelName, extraDetail string) {
	opName, dimDesc := describeLayStage(plan, st)
	dimClause := ""
	if dimDesc != "" {
		dimClause = fmt.Sprintf(" (dim %s)", dimDesc)
	}
	viaClause := ""
	if st.ViaMethod != "" {
		viaClause = fmt.Sprintf(" in helper '%s'", st.ViaMethod)
	}
	loc := formatSpanLocation(st.SpanFile, st.SpanLine, st.SpanCol)
	msg := fmt.Sprintf("unused .lay stage '%s'%s%s: stage output has zero downstream consumers and is not part of '%s' return value%s; remove or avoid computing discarded stage outputs",
		opName, dimClause, viaClause, kernelName, extraDetail)
	pa.emit(PerfWarning{
		Code:           PerfUnusedStage,
		Severity:       PerfSeverityWarning,
		Location:       loc,
		KernelOrMethod: kernelName,
		Message:        msg,
	})
}

func cloneBoolSet(m map[string]bool) map[string]bool {
	out := make(map[string]bool, len(m))
	for k, v := range m {
		if v {
			out[k] = true
		}
	}
	return out
}

func mergeBoolSet(dst, src map[string]bool) {
	for k, v := range src {
		if v {
			dst[k] = true
		}
	}
}

func (pa *perfAnalyzer) walkBlockLivenessBackward(
	plan *LayKernelPlan,
	stmts []LayStmt,
	liveBufs, liveHosts map[string]bool,
	kernelName string,
	emitWarnings bool,
) {
	for i := len(stmts) - 1; i >= 0; i-- {
		st := stmts[i]
		switch st.Kind {
		case LayStmtHost:
			if liveHosts[st.OutHostVar] {
				for _, hv := range st.HostInVars {
					liveHosts[hv] = true
				}
				for _, bc := range st.HostBufCaps {
					liveBufs[bc.BufID] = true
				}
			}

		case LayStmtMatView, LayStmtCollect, LayStmtReduce2D, LayStmtScatterAdd, LayStmtLuSolve, LayStmtLuSolveFactored:
			if !liveBufs[st.OutBufID] {
				if emitWarnings && !st.IsABICopy {
					pa.emitUnusedStageWarning(plan, st, kernelName, "")
				}
				continue
			}
			collectStmtDirectInputs(st, liveBufs, liveHosts)

		case LayStmtLuFactor:
			if !liveBufs[st.OutBufID] && !liveBufs[st.LuOutPivBufID] {
				if emitWarnings {
					pa.emitUnusedStageWarning(plan, st, kernelName, "")
				}
				continue
			}
			collectStmtDirectInputs(st, liveBufs, liveHosts)

		case LayStmtInject:
			if !liveHosts[st.OutHostVar] {
				if emitWarnings {
					pa.emitUnusedStageWarning(plan, st, kernelName, "")
				}
				continue
			}
			collectStmtDirectInputs(st, liveBufs, liveHosts)

		case LayStmtUnzip:
			liveCnt := 0
			var deadIndices []string
			for idx, id := range st.UnzipBufIDs {
				if liveBufs[id] {
					liveCnt++
				} else {
					deadIndices = append(deadIndices, fmt.Sprintf("._%d", idx+1))
				}
			}
			if liveCnt == 0 {
				if emitWarnings {
					pa.emitUnusedStageWarning(plan, st, kernelName, "")
				}
				continue
			}
			if emitWarnings && len(deadIndices) > 0 {
				pa.emitUnusedStageWarning(plan, st, kernelName,
					fmt.Sprintf(" (tuple output slot(s) %s written to DRAM and discarded)", strings.Join(deadIndices, ", ")))
			}
			collectStmtDirectInputs(st, liveBufs, liveHosts)

		case LayStmtKrylov:
			if !liveBufs[st.OutBufID] {
				if emitWarnings {
					pa.emitUnusedStageWarning(plan, st, kernelName, "")
				}
				continue
			}
			liveBufs[st.KrylovRhsBufID] = true
			liveBufs[st.KrylovX0BufID] = true
			liveHosts[st.KrylovTolHostVar] = true
			liveHosts[st.KrylovMaxItersHostVar] = true

			opB, opH := cloneBoolSet(liveBufs), cloneBoolSet(liveHosts)
			opB[st.KrylovOpOutBufID] = true
			pa.walkBlockLivenessBackward(plan, st.KrylovOpStmts, opB, opH, kernelName, emitWarnings)
			delete(opB, st.KrylovOpInBufID)
			mergeBoolSet(liveBufs, opB)
			mergeBoolSet(liveHosts, opH)

			preB, preH := cloneBoolSet(liveBufs), cloneBoolSet(liveHosts)
			preB[st.KrylovPreOutBufID] = true
			pa.walkBlockLivenessBackward(plan, st.KrylovPreStmts, preB, preH, kernelName, emitWarnings)
			delete(preB, st.KrylovPreInBufID)
			mergeBoolSet(liveBufs, preB)
			mergeBoolSet(liveHosts, preH)

		case LayStmtIf:
			thenB, thenH := cloneBoolSet(liveBufs), cloneBoolSet(liveHosts)
			elseB, elseH := cloneBoolSet(liveBufs), cloneBoolSet(liveHosts)
			anyLive := false
			for _, sl := range st.BranchSlots {
				if sl.IsBuf {
					if liveBufs[sl.OutID] {
						anyLive = true
						thenB[sl.ThenID] = true
						elseB[sl.ElseID] = true
					}
				} else {
					if liveHosts[sl.OutID] {
						anyLive = true
						thenH[sl.ThenID] = true
						elseH[sl.ElseID] = true
					}
				}
			}
			pa.walkBlockLivenessBackward(plan, st.ThenStmts, thenB, thenH, kernelName, emitWarnings)
			pa.walkBlockLivenessBackward(plan, st.ElseStmts, elseB, elseH, kernelName, emitWarnings)
			mergeBoolSet(liveBufs, thenB)
			mergeBoolSet(liveBufs, elseB)
			mergeBoolSet(liveHosts, thenH)
			mergeBoolSet(liveHosts, elseH)
			if anyLive {
				liveHosts[st.CondHostVar] = true
			}

		case LayStmtConverge:
			pa.analyzeLoopLiveness(plan, st, st.ConvSlots, nil, st.ConvStepStmts,
				[]string{st.ConvTolHostVar, st.ConvMaxItersHostVar}, st.ConvResHostVar,
				liveBufs, liveHosts, kernelName, emitWarnings)

		case LayStmtEvolve:
			pa.analyzeLoopLiveness(plan, st, st.EvolveSlots, st.EvolveAnchorBufIDs, st.EvolveStepStmts,
				[]string{st.EvolveStepsHostVar}, "",
				liveBufs, liveHosts, kernelName, emitWarnings)
		}
	}
}

func (pa *perfAnalyzer) analyzeLoopLiveness(
	plan *LayKernelPlan,
	loopStmt LayStmt,
	slots []LayConvergeSlot,
	anchorBufIDs []string,
	stepStmts []LayStmt,
	ctrlHostVars []string,
	stepResHostVar string,
	liveBufs, liveHosts map[string]bool,
	kernelName string,
	emitWarnings bool,
) {
	liveSlot := make([]bool, len(slots))
	anyOutLive := false
	for i, sl := range slots {
		if (sl.IsBuf && liveBufs[sl.OutID]) || (!sl.IsBuf && liveHosts[sl.OutID]) {
			liveSlot[i] = true
			anyOutLive = true
		}
		if i < len(anchorBufIDs) && anchorBufIDs[i] != "" && liveBufs[anchorBufIDs[i]] {
			liveSlot[i] = true
			anyOutLive = true
		}
	}
	if !anyOutLive {
		if emitWarnings {
			pa.emitUnusedStageWarning(plan, loopStmt, kernelName, "")
		}
		return
	}

	// Fixed-point propagation across loop iterations (`NextID` <- `StepStmts` <- `InID`):
	for {
		stepB := cloneBoolSet(liveBufs)
		stepH := cloneBoolSet(liveHosts)
		if stepResHostVar != "" {
			stepH[stepResHostVar] = true
		}
		for i, sl := range slots {
			if liveSlot[i] {
				if sl.IsBuf {
					stepB[sl.NextID] = true
				} else {
					stepH[sl.NextID] = true
				}
			}
		}
		pa.walkBlockLivenessBackward(plan, stepStmts, stepB, stepH, kernelName, false)
		changed := false
		for i, sl := range slots {
			if !liveSlot[i] {
				if (sl.IsBuf && stepB[sl.InID]) || (!sl.IsBuf && stepH[sl.InID]) {
					liveSlot[i] = true
					changed = true
				}
			}
		}
		if !changed {
			break
		}
	}

	// Final backward pass over `stepStmts` with warning emission enabled:
	finalB := cloneBoolSet(liveBufs)
	finalH := cloneBoolSet(liveHosts)
	if stepResHostVar != "" {
		finalH[stepResHostVar] = true
	}
	for i, sl := range slots {
		if liveSlot[i] {
			if sl.IsBuf {
				finalB[sl.NextID] = true
				liveBufs[sl.InitID] = true
			} else {
				finalH[sl.NextID] = true
				liveHosts[sl.InitID] = true
			}
		}
	}
	pa.walkBlockLivenessBackward(plan, stepStmts, finalB, finalH, kernelName, emitWarnings)
	for _, sl := range slots {
		if sl.IsBuf {
			delete(finalB, sl.InID)
		} else {
			delete(finalH, sl.InID)
		}
	}
	mergeBoolSet(liveBufs, finalB)
	mergeBoolSet(liveHosts, finalH)
	for _, hv := range ctrlHostVars {
		if hv != "" {
			liveHosts[hv] = true
		}
	}
}

// =============================================================================
// Check 6: `PERF_UNFUSED_SIBLING_STAGES` — Unfused Same-Dimension `.toBuf` Stages
// =============================================================================

func is1DElementwiseMatStage(plan *LayKernelPlan, st LayStmt) bool {
	if st.IsABICopy {
		return false
	}
	if st.Kind != LayStmtMatView && st.Kind != LayStmtCollect {
		return false
	}
	if isPerfTabulate2DStmt(plan, st) {
		return false
	}
	if plan != nil && plan.Bufs[st.OutBufID].Is2D {
		return false
	}
	return true
}

func formatBufLabel(plan *LayKernelPlan, bufID string) string {
	if plan != nil {
		for _, in := range plan.Inputs {
			if in.IsBuf && in.Name == bufID && in.Label != "" {
				return in.Label
			}
		}
	}
	return bufID
}

func (pa *perfAnalyzer) checkUnfusedSiblingStagesInBlock(plan *LayKernelPlan, stmts []LayStmt, kernelName string) {
	// Recurse into nested stage blocks first:
	for _, st := range stmts {
		switch st.Kind {
		case LayStmtIf:
			pa.checkUnfusedSiblingStagesInBlock(plan, st.ThenStmts, kernelName)
			pa.checkUnfusedSiblingStagesInBlock(plan, st.ElseStmts, kernelName)
		case LayStmtKrylov:
			pa.checkUnfusedSiblingStagesInBlock(plan, st.KrylovOpStmts, kernelName)
			pa.checkUnfusedSiblingStagesInBlock(plan, st.KrylovPreStmts, kernelName)
		case LayStmtConverge:
			pa.checkUnfusedSiblingStagesInBlock(plan, st.ConvStepStmts, kernelName)
		case LayStmtEvolve:
			pa.checkUnfusedSiblingStagesInBlock(plan, st.EvolveStepStmts, kernelName)
		}
	}

	n := len(stmts)
	if n < 2 {
		return
	}

	// Build full transitive statement-to-statement dependency bitsets across BOTH BufIDs and HostVars
	// so stages separated by an intermediate reduction/host dependency (e.g. `s = a.sum; b = u.map(_ / s)`)
	// are recognized as dependent and never falsely suggested for fusion.
	prodByBuf := map[string]int{}
	prodByHost := map[string]int{}
	transDeps := make([]map[int]bool, n)
	stmtReadBufs := make([]map[string]bool, n)

	for i, st := range stmts {
		inB := map[string]bool{}
		inH := map[string]bool{}
		collectStmtDirectInputs(st, inB, inH)
		stmtReadBufs[i] = inB

		deps := map[int]bool{}
		addDep := func(prev int) {
			deps[prev] = true
			for anc := range transDeps[prev] {
				deps[anc] = true
			}
		}
		for b := range inB {
			if prev, ok := prodByBuf[b]; ok {
				addDep(prev)
			}
		}
		for h := range inH {
			if prev, ok := prodByHost[h]; ok {
				addDep(prev)
			}
		}
		transDeps[i] = deps

		outB := map[string]bool{}
		outH := map[string]bool{}
		collectStmtOutputs(st, outB, outH)
		for b := range outB {
			prodByBuf[b] = i
		}
		for h := range outH {
			prodByHost[h] = i
		}
	}

	grouped := make([]bool, n)
	for i := 0; i < n; i++ {
		if grouped[i] || !is1DElementwiseMatStage(plan, stmts[i]) || len(stmtReadBufs[i]) == 0 {
			continue
		}
		group := []int{i}
		sharedBufSet := map[string]bool{}

		for j := i + 1; j < n; j++ {
			if grouped[j] || !is1DElementwiseMatStage(plan, stmts[j]) || len(stmtReadBufs[j]) == 0 {
				continue
			}
			if !stmts[i].OutDim.Equal(stmts[j].OutDim) {
				continue
			}
			// `j` must be independent of every stage already in `group`:
			independent := true
			for _, gIdx := range group {
				if transDeps[j][gIdx] {
					independent = false
					break
				}
			}
			if !independent {
				continue
			}
			// `j` must read at least one physical input buffer overlapping with an existing member of `group`:
			var overlaps []string
			for _, gIdx := range group {
				for b := range stmtReadBufs[j] {
					if stmtReadBufs[gIdx][b] {
						overlaps = append(overlaps, b)
					}
				}
			}
			if len(overlaps) == 0 {
				continue
			}
			group = append(group, j)
			for _, b := range overlaps {
				sharedBufSet[b] = true
			}
		}

		if len(group) < 2 {
			continue
		}
		for _, gIdx := range group {
			grouped[gIdx] = true
		}

		var sharedLabels []string
		for b := range sharedBufSet {
			sharedLabels = append(sharedLabels, formatBufLabel(plan, b))
		}
		sort.Strings(sharedLabels)

		var stageLabels []string
		for _, gIdx := range group {
			opN, _ := describeLayStage(plan, stmts[gIdx])
			if stmts[gIdx].SpanLine > 0 {
				stageLabels = append(stageLabels, fmt.Sprintf("%s@L%d", opN, stmts[gIdx].SpanLine))
			} else {
				stageLabels = append(stageLabels, opN)
			}
		}

		anchor := stmts[group[len(group)-1]]
		loc := formatSpanLocation(anchor.SpanFile, anchor.SpanLine, anchor.SpanCol)
		owner := kernelName
		if anchor.ViaMethod != "" {
			owner = fmt.Sprintf("%s (in %s)", kernelName, anchor.ViaMethod)
		}
		pa.emit(PerfWarning{
			Code:           PerfUnfusedSiblingStages,
			Severity:       PerfSeverityWarning,
			Location:       loc,
			KernelOrMethod: owner,
			Message: fmt.Sprintf("%d independent 1D stages (%s) over dimension %s read shared input buffer(s) [%s] in separate GPU dispatches; fuse them into a single '.view.map { ... }.unzipToBuf' pass to eliminate redundant dispatches and DRAM reads",
				len(group), strings.Join(stageLabels, ", "), stmts[i].OutDim.Display(), strings.Join(sharedLabels, ", ")),
		})
	}
}
