package ast

import (
	"fmt"
	"path/filepath"
	"sort"
	"strings"
)

func canonicalModulePath(p string) (string, error) {
	abs, err := filepath.Abs(p)
	if err != nil {
		return "", err
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return filepath.Clean(resolved), nil
	}
	return filepath.Clean(abs), nil
}

// LoadCorpusFile reads and parses a Scala `.lam` or `.lay` file from disk, recursively resolving package
// `import` declarations with diamond deduplication, cycle detection, companion `.lam`+`.lay` pairing,
// and dead-definition tree-shaking of unused imported items.
func LoadCorpusFile(path string) (*Corpus, error) {
	return LoadCorpusFileWithRoots(path)
}

// LoadCorpusFileWithRoots behaves like LoadCorpusFile while retaining any imported definitions
// referenced by `extraRoots` during dead-definition tree-shaking.
func LoadCorpusFileWithRoots(path string, extraRoots ...string) (*Corpus, error) {
	canon, err := canonicalModulePath(path)
	if err != nil {
		return nil, err
	}
	var opts []ScalaLoadOption
	if len(extraRoots) > 0 {
		opts = append(opts, WithScalaExtraRoots(extraRoots...))
	}
	if strings.HasSuffix(canon, ".lay") {
		return LoadScalaLayFile(canon, opts...)
	}
	return LoadScalaLamFile(canon, opts...)
}

// LoadCorpusFileForGrad loads `path` while retaining `targetSpec` as an extra root during tree-shaking.
func LoadCorpusFileForGrad(path, targetSpec, _ string) (*Corpus, error) {
	var roots []string
	if strings.TrimSpace(targetSpec) != "" {
		roots = []string{targetSpec}
	}
	return LoadCorpusFileWithRoots(path, roots...)
}

// ResolveGradTargetKey normalizes a `-word` CLI string (such as `Float.cis`, `Complex.mul:`, `Geom.gaussPoint:`, `kernel.polyArea:`)
// into a canonical method key (`Float>>cis`, `Complex>>*`, `Geometry.gaussPoint:`) or kernel selector.
func (c *Corpus) ResolveMethodTargetKey(target string) (isKernel bool, key string) {
	if strings.HasPrefix(target, "kernel.") {
		return true, strings.TrimPrefix(target, "kernel.")
	}
	if !strings.Contains(target, ".") && !strings.Contains(target, ">>") {
		return true, target
	}
	if strings.Contains(target, ">>") {
		parts := strings.SplitN(target, ">>", 2)
		sel := parts[1]
		if op, ok := AliasToBinaryOp(sel); ok {
			sel = op
		}
		return false, parts[0] + ">>" + sel
	}
	parts := strings.SplitN(target, ".", 2)
	qual, sel := parts[0], parts[1]
	binSel := sel
	if op, ok := AliasToBinaryOp(sel); ok {
		binSel = op
	}
	// Check instance method first (`<Receiver>.<selector>`, e.g. `Float.cis`, `Complex.mul:`),
	// then module method (`<ModuleOrAlias>.<selector>`, e.g. `Complex.fromPolarR:theta:`).
	im := c.InstanceMethodMap()
	if _, ok := im[qual+">>"+binSel]; ok {
		return false, qual + ">>" + binSel
	}
	if _, ok := im[qual+">>"+sel]; ok {
		return false, qual + ">>" + sel
	}
	modName := qual
	if m, ok := c.AliasMap[qual]; ok {
		modName = m
	}
	mm := c.ModuleMethodMap()
	if _, ok := mm[modName+"."+sel]; ok {
		return false, modName + "." + sel
	}
	return false, qual + ">>" + binSel
}

func treeShakeImported(c *Corpus, extraRoots []string, keepAllShapes bool) {
	shapeMap := c.ShapeMap()
	constMap := c.ConstMap()
	methodByKey := map[string]MethodDecl{}
	methodsBySel := map[string][]string{} // instance selector -> method keys
	for _, m := range c.Methods {
		k := m.Key()
		methodByKey[k] = m
		if m.IsInstance {
			methodsBySel[m.Selector] = append(methodsBySel[m.Selector], k)
		}
	}

	keepShape := map[string]bool{}
	keepConst := map[string]bool{}
	keepMethod := map[string]bool{}

	var shapeQ, constQ, methodQ []string
	enqShape := func(name string) {
		if !keepShape[name] {
			if _, ok := shapeMap[name]; ok {
				keepShape[name] = true
				shapeQ = append(shapeQ, name)
			}
		}
	}
	enqConst := func(name string) {
		if !keepConst[name] {
			if _, ok := constMap[name]; ok {
				keepConst[name] = true
				constQ = append(constQ, name)
			}
		}
	}
	enqMethod := func(key string) {
		if !keepMethod[key] {
			if _, ok := methodByKey[key]; ok {
				keepMethod[key] = true
				methodQ = append(methodQ, key)
			}
		}
	}

	walkType := func(t TypeExpr) {}
	var collectTypeShapes func(t TypeExpr)
	collectTypeShapes = func(t TypeExpr) {
		switch t.Kind {
		case TypeNamed:
			enqShape(t.Name)
			for _, va := range t.ValTypeArgs {
				collectTypeShapes(va)
			}
		case TypeTuple:
			for _, el := range t.Tuple {
				collectTypeShapes(el)
			}
		case TypeArray:
			if t.Elem != nil {
				collectTypeShapes(*t.Elem)
			}
		}
	}
	_ = walkType

	var walkExpr func(e Expr)
	var walkBody func(b Body)
	walkBody = func(b Body) {
		for _, a := range b.Assigns {
			walkExpr(a.Value)
		}
		walkExpr(b.Result)
	}
	walkExpr = func(e Expr) {
		switch e.Kind {
		case ExprIdent:
			if e.IsConst {
				enqConst(e.Sym)
			}
		case ExprTuple:
			for _, el := range e.Tuple {
				walkExpr(el)
			}
		case ExprBlock:
			if e.BlockBody != nil {
				walkBody(*e.BlockBody)
			}
		case ExprSend:
			if e.SendKind == SendShapeCtor || e.SendKind == SendShapeFromTuple {
				enqShape(e.TargetShape)
			} else if e.SendKind == SendModuleMethod {
				enqMethod(e.TargetModule + "." + e.Selector)
			} else {
				if e.Receiver != nil {
					walkExpr(*e.Receiver)
				}
				for _, k := range methodsBySel[e.EffectiveSelector(c.Dialect)] {
					enqMethod(k)
				}
			}
			for _, arg := range e.Args {
				walkExpr(arg)
			}
		}
	}

	// Enqueue all root-local declarations and extraRoots.
	for _, s := range c.Shapes {
		if (keepAllShapes && !IsReservedGradShapeName(s.Name)) || s.ImportedFrom == "" {
			enqShape(s.Name)
		}
	}
	for _, cd := range c.Consts {
		if cd.ImportedFrom == "" {
			enqConst(cd.Name)
		}
	}
	for _, m := range c.Methods {
		if m.ImportedFrom == "" {
			enqMethod(m.Key())
		}
	}
	for _, kd := range c.Kernels {
		for _, p := range kd.Params {
			collectTypeShapes(p.Type)
		}
		collectTypeShapes(kd.ReturnType)
		walkBody(kd.Body)
	}
	for _, r := range extraRoots {
		if r == "" {
			continue
		}
		if _, ok := shapeMap[r]; ok {
			enqShape(r)
			continue
		}
		if _, ok := constMap[r]; ok {
			enqConst(r)
			continue
		}
		isK, key := c.ResolveMethodTargetKey(r)
		if !isK {
			enqMethod(key)
		}
	}

	for len(shapeQ) > 0 || len(constQ) > 0 || len(methodQ) > 0 {
		for len(shapeQ) > 0 {
			sn := shapeQ[0]
			shapeQ = shapeQ[1:]
			for _, sl := range shapeMap[sn].Slots {
				collectTypeShapes(sl.Type)
			}
		}
		for len(constQ) > 0 {
			cn := constQ[0]
			constQ = constQ[1:]
			walkExpr(constMap[cn].Value)
		}
		for len(methodQ) > 0 {
			mk := methodQ[0]
			methodQ = methodQ[1:]
			md := methodByKey[mk]
			if md.IsInstance && !BuiltinCapitalizedNames[md.Receiver] {
				enqShape(md.Receiver)
			}
			walkBody(md.Body)
		}
	}

	var prunedShapes []ShapeDecl
	for _, s := range c.Shapes {
		if s.ImportedFrom == "" || keepShape[s.Name] {
			prunedShapes = append(prunedShapes, s)
		}
	}
	var prunedConsts []ConstDecl
	for _, cd := range c.Consts {
		if cd.ImportedFrom == "" || keepConst[cd.Name] {
			prunedConsts = append(prunedConsts, cd)
		}
	}
	var prunedMethods []MethodDecl
	for _, m := range c.Methods {
		if m.ImportedFrom == "" || keepMethod[m.Key()] {
			prunedMethods = append(prunedMethods, m)
		}
	}
	c.Shapes = prunedShapes
	c.Consts = prunedConsts
	c.Methods = prunedMethods
}

func resolveBodyQualifiers(b *Body, aliasMap map[string]string, shapeMap map[string]ShapeDecl, constMap map[string]ConstDecl, modMethods map[string]MethodDecl, kernelSet map[string]bool) error {
	for i := range b.Assigns {
		if err := resolveExprQualifiers(&b.Assigns[i].Value, aliasMap, shapeMap, constMap, modMethods, kernelSet); err != nil {
			return err
		}
	}
	return resolveExprQualifiers(&b.Result, aliasMap, shapeMap, constMap, modMethods, kernelSet)
}

func resolveExprQualifiers(e *Expr, aliasMap map[string]string, shapeMap map[string]ShapeDecl, constMap map[string]ConstDecl, modMethods map[string]MethodDecl, kernelSet map[string]bool) error {
	switch e.Kind {
	case ExprIdent:
		if isASCIIUpper(e.Sym[0]) {
			if _, isConst := constMap[e.Sym]; isConst {
				e.IsConst = true
				return nil
			}
			if _, isShape := shapeMap[e.Sym]; isShape {
				return fmt.Errorf("shape name %q cannot be used as a standalone runtime value (use '%s ...' constructor send)", e.Sym, e.Sym)
			}
			if _, isMod := aliasMap[e.Sym]; isMod {
				return fmt.Errorf("module qualifier %q cannot be used as a standalone runtime value", e.Sym)
			}
			if BuiltinCapitalizedNames[e.Sym] {
				return fmt.Errorf("type name %q cannot be used as a runtime value", e.Sym)
			}
			return fmt.Errorf("unknown capitalized identifier %q", e.Sym)
		}
	case ExprTuple:
		for i := range e.Tuple {
			if err := resolveExprQualifiers(&e.Tuple[i], aliasMap, shapeMap, constMap, modMethods, kernelSet); err != nil {
				return err
			}
		}
	case ExprBlock:
		if e.BlockBody != nil {
			return resolveBodyQualifiers(e.BlockBody, aliasMap, shapeMap, constMap, modMethods, kernelSet)
		}
	case ExprSend:
		for i := range e.Args {
			if err := resolveExprQualifiers(&e.Args[i], aliasMap, shapeMap, constMap, modMethods, kernelSet); err != nil {
				return err
			}
		}
		// Already resolved in a previous pass?
		if e.SendKind != SendValue {
			return nil
		}
		if e.Receiver != nil && e.Receiver.Kind == ExprIdent && isASCIIUpper(e.Receiver.Sym[0]) {
			qual := e.Receiver.Sym
			if _, isConst := constMap[qual]; isConst {
				e.Receiver.IsConst = true
				e.SendKind = SendValue
				return nil
			}
			sh, isShape := shapeMap[qual]
			targetMod, isMod := aliasMap[qual]
			if isShape {
				ctorSel := sh.ConstructorSelector()
				if e.Selector == ctorSel {
					e.Op = OpNone
					e.SendKind = SendShapeCtor
					e.TargetShape = sh.Name
					return nil
				}
				if e.Selector == "fromTuple:" && len(sh.Slots) >= 2 && len(sh.DimParams) == 0 {
					e.Op = OpNone
					e.SendKind = SendShapeFromTuple
					e.TargetShape = sh.Name
					return nil
				}
			}
			if isMod {
				if kernelSet[targetMod+"."+e.Selector] {
					return fmt.Errorf("kernel %q in module %s is a top-level entrypoint and cannot be called from an expression", e.Selector, targetMod)
				}
				if _, ok := modMethods[targetMod+"."+e.Selector]; ok {
					e.Op = OpNone
					e.SendKind = SendModuleMethod
					e.TargetModule = targetMod
					return nil
				}
				if isShape {
					return fmt.Errorf("unknown constructor or module method '%s %s' (shape %s expects %q)",
						qual, e.Selector, sh.Name, sh.ConstructorSelector())
				}
				return fmt.Errorf("module %s has no method %q", targetMod, e.Selector)
			}
			if isShape {
				return fmt.Errorf("shape %s has no static constructor %q (expected %q)", sh.Name, e.Selector, sh.ConstructorSelector())
			}
			if BuiltinCapitalizedNames[qual] {
				return fmt.Errorf("built-in receiver class %q has no static/class methods", qual)
			}
			return fmt.Errorf("unknown module or shape qualifier %q", qual)
		}
		if e.Receiver != nil {
			return resolveExprQualifiers(e.Receiver, aliasMap, shapeMap, constMap, modMethods, kernelSet)
		}
	}
	return nil
}

func normalizeTypeExprWithShapes(t TypeExpr, shapeMap map[string]ShapeDecl, inArrayElem bool) (TypeExpr, error) {
	switch t.Kind {
	case TypeBuiltin:
		return t, nil
	case TypeNamed:
		sh, ok := shapeMap[t.Name]
		if !ok {
			return TypeExpr{}, fmt.Errorf("unknown shape type %q", t.Name)
		}
		if len(sh.DimParams) != len(t.TypeArgs) {
			return TypeExpr{}, fmt.Errorf("shape %s expects %d dimension parameters, got %d",
				sh.Name, len(sh.DimParams), len(t.TypeArgs))
		}
		if len(sh.DimParams) > 0 && inArrayElem {
			return TypeExpr{}, fmt.Errorf("parameterized container shape %s cannot be nested as an array element", sh.Name)
		}
		if len(t.ValTypeArgs) > 0 {
			vargs := make([]TypeExpr, len(t.ValTypeArgs))
			for i := range t.ValTypeArgs {
				nv, err := normalizeTypeExprWithShapes(t.ValTypeArgs[i], shapeMap, true)
				if err != nil {
					return TypeExpr{}, err
				}
				vargs[i] = nv
			}
			out := t.Clone()
			out.ValTypeArgs = vargs
			return out, nil
		}
		return t, nil
	case TypeTuple:
		elems := make([]TypeExpr, len(t.Tuple))
		for i := range t.Tuple {
			nt, err := normalizeTypeExprWithShapes(t.Tuple[i], shapeMap, inArrayElem)
			if err != nil {
				return TypeExpr{}, err
			}
			elems[i] = nt
		}
		return TypeExpr{Kind: TypeTuple, Tuple: elems}, nil
	case TypeArray:
		// Disambiguate 1-param parameterized shape `VOFState[C]` from 1D array `Complex[N]`:
		if t.Elem != nil && t.Elem.Kind == TypeNamed && len(t.Elem.TypeArgs) == 0 {
			if sh, ok := shapeMap[t.Elem.Name]; ok && len(sh.DimParams) == 1 {
				if inArrayElem {
					return TypeExpr{}, fmt.Errorf("parameterized container shape %s cannot be nested as an array element", sh.Name)
				}
				if t.Dim.IsEmpty {
					return TypeExpr{}, fmt.Errorf("shape %s[%s] requires an explicit dimension argument", sh.Name, sh.DimParams[0])
				}
				return TypeExpr{
					Kind:     TypeNamed,
					Name:     t.Elem.Name,
					TypeArgs: []DimSpec{t.Dim},
					Prec:     t.Elem.Prec,
				}, nil
			}
		}
		el, err := normalizeTypeExprWithShapes(*t.Elem, shapeMap, true)
		if err != nil {
			return TypeExpr{}, err
		}
		out := t.Clone()
		out.Elem = &el
		return out, nil
	}
	return t, nil
}

func validateKernelDecl(kd *KernelDecl, shapeMap map[string]ShapeDecl) error {
	linearBound := map[string]bool{}
	for _, dp := range kd.DimParams {
		linearBound[dp] = true
	}
	var collectLinear func(t TypeExpr)
	collectLinear = func(t TypeExpr) {
		switch t.Kind {
		case TypeArray:
			if !t.Dim.IsEmpty && len(t.Dim.Atoms) == 1 && isASCIIUpper(t.Dim.Atoms[0][0]) {
				linearBound[t.Dim.Atoms[0]] = true
			}
			if t.Elem != nil {
				collectLinear(*t.Elem)
			}
		case TypeNamed:
			for _, arg := range t.TypeArgs {
				if !arg.IsEmpty && len(arg.Atoms) == 1 && isASCIIUpper(arg.Atoms[0][0]) {
					linearBound[arg.Atoms[0]] = true
				}
			}
		case TypeTuple:
			for _, el := range t.Tuple {
				collectLinear(el)
			}
		}
	}

	for i := range kd.Params {
		nt, err := normalizeTypeExprWithShapes(kd.Params[i].Type, shapeMap, false)
		if err != nil {
			return fmt.Errorf("kernel %s parameter %q: %w", kd.Selector, kd.Params[i].Name, err)
		}
		kd.Params[i].Type = nt
		collectLinear(nt)
	}
	nRet, err := normalizeTypeExprWithShapes(kd.ReturnType, shapeMap, false)
	if err != nil {
		return fmt.Errorf("kernel %s return type: %w", kd.Selector, err)
	}
	kd.ReturnType = nRet

	var checkDims func(t TypeExpr, isReturn bool) error
	checkDims = func(t TypeExpr, isReturn bool) error {
		switch t.Kind {
		case TypeArray:
			if t.Dim.IsEmpty && isReturn {
				return fmt.Errorf("kernel %s return type cannot use unindexed '[]'; bind a symbolic dimension (e.g. 'T[N]') on an input parameter", kd.Selector)
			}
			for _, atom := range t.Dim.Atoms {
				if isASCIIUpper(atom[0]) && !linearBound[atom] {
					return fmt.Errorf("symbolic dimension %q in kernel %s must appear linearly (e.g. T[%s]) in at least one input parameter",
						atom, kd.Selector, atom)
				}
			}
			if t.Elem != nil {
				return checkDims(*t.Elem, isReturn)
			}
		case TypeNamed:
			for _, arg := range t.TypeArgs {
				for _, atom := range arg.Atoms {
					if isASCIIUpper(atom[0]) && !linearBound[atom] {
						return fmt.Errorf("symbolic dimension %q in kernel %s must appear linearly in at least one input parameter",
							atom, kd.Selector)
					}
				}
			}
		case TypeTuple:
			for _, el := range t.Tuple {
				if err := checkDims(el, isReturn); err != nil {
					return err
				}
			}
		}
		return nil
	}
	for _, p := range kd.Params {
		if err := checkDims(p.Type, false); err != nil {
			return err
		}
	}
	return checkDims(kd.ReturnType, true)
}

type bodyScopeChain struct {
	parent   *bodyScopeChain
	params   map[string]bool
	temps    map[string]bool
	assigned map[string]bool
}

func (sc *bodyScopeChain) isAssignedOuter(name string) bool {
	for cur := sc; cur != nil; cur = cur.parent {
		if cur.params[name] || cur.assigned[name] {
			return true
		}
	}
	return false
}

func (sc *bodyScopeChain) isAnyOuter(name string) bool {
	for cur := sc; cur != nil; cur = cur.parent {
		if cur.params[name] || cur.temps[name] || cur.assigned[name] {
			return true
		}
	}
	return false
}

func validateBodyScope(b Body, allowSelf bool, params []string, outerVars map[string]bool) error {
	var root *bodyScopeChain
	if len(outerVars) > 0 {
		root = &bodyScopeChain{assigned: outerVars}
	}
	return validateBodyScopeChain(b, allowSelf, params, root)
}

func validateBodyScopeChain(b Body, allowSelf bool, params []string, outer *bodyScopeChain) error {
	paramSet := make(map[string]bool, len(params))
	for _, p := range params {
		paramSet[p] = true
	}
	tempSet := make(map[string]bool, len(b.Temps))
	for _, t := range b.Temps {
		if paramSet[t] {
			return fmt.Errorf("temporary variable %q in '| ... |' shadows parameter %q in the same scope", t, t)
		}
		tempSet[t] = true
	}
	assigned := make(map[string]bool, len(b.Temps))
	curScope := &bodyScopeChain{
		parent:   outer,
		params:   paramSet,
		temps:    tempSet,
		assigned: assigned,
	}

	var checkExpr func(e Expr) error
	checkExpr = func(e Expr) error {
		switch e.Kind {
		case ExprSelf:
			if !allowSelf {
				return fmt.Errorf("'self' is only allowed inside 'Type >>' instance methods")
			}
		case ExprIdent:
			if e.IsConst {
				return nil
			}
			if tempSet[e.Sym] {
				if !assigned[e.Sym] {
					return fmt.Errorf("temporary variable %q read before definite assignment", e.Sym)
				}
				return nil
			}
			if paramSet[e.Sym] || outer.isAssignedOuter(e.Sym) {
				return nil
			}
			return fmt.Errorf("unbound variable %q", e.Sym)
		case ExprTuple:
			for _, el := range e.Tuple {
				if err := checkExpr(el); err != nil {
					return err
				}
			}
		case ExprBlock:
			if e.BlockBody != nil {
				if err := validateBodyScopeChain(*e.BlockBody, allowSelf, e.BlockPars, curScope); err != nil {
					return err
				}
			}
		case ExprSend:
			if e.SendKind == SendValue && e.Receiver != nil {
				if err := checkExpr(*e.Receiver); err != nil {
					return err
				}
			}
			for _, arg := range e.Args {
				if err := checkExpr(arg); err != nil {
					return err
				}
			}
		}
		return nil
	}

	for _, a := range b.Assigns {
		if err := checkExpr(a.Value); err != nil {
			return err
		}
		targets := a.TuplePat
		if a.Var != "" {
			targets = []string{a.Var}
		}
		for _, v := range targets {
			if paramSet[v] {
				return fmt.Errorf("cannot assign to parameter %q with ':=' (declare a local in '| ... |')", v)
			}
			if !tempSet[v] {
				if outer.isAnyOuter(v) {
					return fmt.Errorf("cannot assign to outer variable %q inside a block; use 'inject:into:' for stateful folds", v)
				}
				return fmt.Errorf("variable %q assigned with ':=' must be declared in the enclosing '| ... |' bar", v)
			}
			assigned[v] = true
		}
	}
	return checkExpr(b.Result)
}

// ValidateAndSortDAG verifies:
//  1. Shape declarations are acyclic, declare valid slot types & dimension parameters, and respect reserved `lam grad` suffixes.
//  2. Companion modules do not overlap synthesized shape constructors (`kw1:kw2:`, `fromTuple:`), and `Type >>` methods
//     only attach to valid value types/shapes without redefining built-in primitives or synthesized slot readers.
//  3. Lexical scopes, `| temps |`, definite assignment, `self`, and `kernel` symbolic dimensions are valid.
//  4. All referenced selectors exist and constants/methods form a strict acyclic call DAG, sorted in topological order.
func (c *Corpus) ValidateAndSortDAG() error {
	if c.Module == "" {
		c.Module = "Main"
	}
	if len(c.AliasMap) == 0 {
		c.AliasMap = map[string]string{c.Module: c.Module}
	}

	// 1. Validate & topologically sort `Shapes`.
	shapeMap := map[string]ShapeDecl{}
	shapeOrigIdx := map[string]int{}
	for i, s := range c.Shapes {
		if _, dup := shapeMap[s.Name]; dup {
			return fmt.Errorf("duplicate shape %q", s.Name)
		}
		shapeMap[s.Name] = s
		shapeOrigIdx[s.Name] = i
	}

	// Check reserved `_[0-9]+(Grad|Tape)` shapes (allowed iff paired with a VJP/Fwd/Bwd method or kernel).
	gradLinkedShapes := collectGradLinkedShapes(c)
	for _, s := range c.Shapes {
		if IsReservedGradShapeName(s.Name) && !gradLinkedShapes[s.Name] {
			return fmt.Errorf("shape name %q ending in '_<k>Grad' or '_<k>Tape' is reserved for 'lam grad'", s.Name)
		}
	}

	shapeDeps := map[string][]string{}
	for i := range c.Shapes {
		s := &c.Shapes[i]
		dimParamSet := map[string]bool{}
		for _, dp := range s.DimParams {
			dimParamSet[dp] = true
		}
		usedDims := map[string]bool{}
		var deps []string
		seenDep := map[string]bool{}

		var checkSlotType func(t TypeExpr) error
		checkSlotType = func(t TypeExpr) error {
			switch t.Kind {
			case TypeNamed:
				depSh, ok := shapeMap[t.Name]
				if !ok {
					return fmt.Errorf("shape %s references unknown shape %q", s.Name, t.Name)
				}
				if len(depSh.DimParams) > 0 && len(s.DimParams) == 0 && !(s.IsSynthesized && typeArgsAllLiteral(t)) {
					// A synthesized `Grad`/`Tape` for a kernel with no symbolic dimensions may hold a
					// fixed-size container such as `Lt[3]` (#18); it is never a buffer element.
					return fmt.Errorf("value shape %s cannot contain parameterized container shape %s", s.Name, depSh.Name)
				}
				for _, arg := range t.TypeArgs {
					for _, atom := range arg.Atoms {
						if isASCIIUpper(atom[0]) {
							if !dimParamSet[atom] {
								return fmt.Errorf("slot in shape %s references undeclared symbolic dimension %q", s.Name, atom)
							}
							usedDims[atom] = true
						}
					}
				}
				if !seenDep[t.Name] {
					seenDep[t.Name] = true
					deps = append(deps, t.Name)
				}
				for _, va := range t.ValTypeArgs {
					if err := checkSlotType(va); err != nil {
						return err
					}
				}
			case TypeArray:
				if t.Dim.IsEmpty {
					return fmt.Errorf("shape %s cannot declare unindexed '[]' slot (use literal length or shape dimension parameter)", s.Name)
				}
				for _, atom := range t.Dim.Atoms {
					if isASCIIUpper(atom[0]) {
						if len(s.DimParams) == 0 {
							return fmt.Errorf("value shape %s cannot use symbolic dimension %q without declaring 'shape %s[%s]'", s.Name, atom, s.Name, atom)
						}
						if !dimParamSet[atom] {
							return fmt.Errorf("slot in shape %s references undeclared symbolic dimension %q (declared: %v)", s.Name, atom, s.DimParams)
						}
						usedDims[atom] = true
					}
				}
				if t.Elem != nil {
					return checkSlotType(*t.Elem)
				}
			case TypeTuple:
				for _, el := range t.Tuple {
					if err := checkSlotType(el); err != nil {
						return err
					}
				}
			}
			return nil
		}

		if !s.Untyped {
			for j := range s.Slots {
				nt, err := normalizeTypeExprWithShapes(s.Slots[j].Type, shapeMap, false)
				if err != nil {
					return fmt.Errorf("in shape %s slot %q: %w", s.Name, s.Slots[j].Name, err)
				}
				s.Slots[j].Type = nt
				if err := checkSlotType(nt); err != nil {
					return err
				}
			}
		}
		shapeMap[s.Name] = *s
		shapeDeps[s.Name] = deps
	}

	shapeState := map[string]int{}
	var sortedShapes []ShapeDecl
	var visitShape func(name string) error
	visitShape = func(name string) error {
		switch shapeState[name] {
		case 1:
			return fmt.Errorf("cyclic shape definition involving %q", name)
		case 2:
			return nil
		}
		shapeState[name] = 1
		for _, dep := range shapeDeps[name] {
			if err := visitShape(dep); err != nil {
				return err
			}
		}
		shapeState[name] = 2
		sortedShapes = append(sortedShapes, shapeMap[name])
		return nil
	}
	shapeNames := make([]string, len(c.Shapes))
	for i, s := range c.Shapes {
		shapeNames[i] = s.Name
	}
	sort.Slice(shapeNames, func(i, j int) bool { return shapeOrigIdx[shapeNames[i]] < shapeOrigIdx[shapeNames[j]] })
	for _, sn := range shapeNames {
		if err := visitShape(sn); err != nil {
			return err
		}
	}
	c.Shapes = sortedShapes
	shapeMap = c.ShapeMap()

	// 2. Validate method receivers, primitive/slot collisions, companion constructor overlap, and kernel signatures.
	constMap := c.ConstMap()
	modMethods := c.ModuleMethodMap()
	instMethods := map[string]MethodDecl{}
	allInstSels := map[string][]string{} // selector -> []methodKey
	allSlotSels := map[string]bool{}
	for _, s := range c.Shapes {
		for _, sl := range s.Slots {
			allSlotSels[sl.Name] = true
		}
	}

	for _, m := range c.Methods {
		if m.IsInstance {
			if !m.IsLay && m.Receiver == "Buffer" {
				return fmt.Errorf("instance method 'Buffer >> %s' is a .lay stage method and cannot be defined in a .lam file", m.Selector)
			}
			if !BuiltinCapitalizedNames[m.Receiver] {
				if _, isShape := shapeMap[m.Receiver]; !isShape {
					return fmt.Errorf("instance method '%s >> %s' receiver %q is neither a built-in value type nor a declared shape",
						m.Receiver, m.Selector, m.Receiver)
				}
			}
			if c.Dialect == DialectScala {
				if IsScalaBuiltinMethodOnReceiver(m.Receiver, m.Selector) {
					return fmt.Errorf("cannot redefine built-in primitive '%s.%s'", m.Receiver, m.Selector)
				}
			} else if IsBuiltinMethodOnReceiver(m.Receiver, m.Selector) {
				return fmt.Errorf("cannot redefine built-in primitive '%s >> %s'", m.Receiver, m.Selector)
			}
			if sh, isShape := shapeMap[m.Receiver]; isShape {
				for _, sl := range sh.Slots {
					if m.Selector == sl.Name {
						return fmt.Errorf("instance method '%s >> %s' collides with shape slot reader %q", sh.Name, m.Selector, sl.Name)
					}
				}
				if c.Dialect != DialectScala && m.Selector == "asTuple" && len(sh.Slots) >= 2 {
					return fmt.Errorf("instance method '%s >> asTuple' collides with synthesized tuple conversion", sh.Name)
				}
			}
			k := m.Key()
			if _, dup := instMethods[k]; dup {
				return fmt.Errorf("duplicate instance method '%s >> %s'", m.Receiver, m.Selector)
			}
			instMethods[k] = m
			allInstSels[m.Selector] = append(allInstSels[m.Selector], k)
		} else {
			// Check companion `shape <Module>` constructor overlap (§1.2).
			if sh, hasComp := shapeMap[m.Module]; hasComp && sh.Module == m.Module {
				if m.Selector == sh.ConstructorSelector() || (m.Selector == "fromTuple:" && len(sh.Slots) >= 2 && len(sh.DimParams) == 0) {
					return fmt.Errorf("module method '%s.%s' overlaps synthesized constructor on companion shape %s",
						m.Module, m.Selector, sh.Name)
				}
			}
		}
	}

	kernelSet := map[string]bool{}
	for i := range c.Kernels {
		kd := &c.Kernels[i]
		if c.IsLay {
			kd.IsLay = true
		}
		if kd.Module == "" {
			kd.Module = c.Module
		}
		if _, dup := modMethods[kd.Module+"."+kd.Selector]; dup {
			return fmt.Errorf("kernel selector %q collides with module method in %s", kd.Selector, kd.Module)
		}
		if kernelSet[kd.Module+"."+kd.Selector] {
			return fmt.Errorf("duplicate kernel %q", kd.Selector)
		}
		kernelSet[kd.Module+"."+kd.Selector] = true
		if sh, hasComp := shapeMap[kd.Module]; hasComp && sh.Module == kd.Module {
			if kd.Selector == sh.ConstructorSelector() || (kd.Selector == "fromTuple:" && len(sh.Slots) >= 2) {
				return fmt.Errorf("kernel '%s' overlaps synthesized constructor on companion shape %s", kd.Selector, sh.Name)
			}
		}
		if err := validateKernelDecl(kd, shapeMap); err != nil {
			return err
		}
	}

	// Ensure qualifiers are resolved (for single-file or programmatically augmented corpora).
	for i := range c.Consts {
		if err := resolveExprQualifiers(&c.Consts[i].Value, c.AliasMap, shapeMap, constMap, modMethods, kernelSet); err != nil {
			return fmt.Errorf("in constant %s: %w", c.Consts[i].Name, err)
		}
		if err := validateBodyScope(Body{Result: c.Consts[i].Value}, false, nil, nil); err != nil {
			return fmt.Errorf("in constant %s: %w", c.Consts[i].Name, err)
		}
		constMap[c.Consts[i].Name] = c.Consts[i]
	}
	for i := range c.Methods {
		md := &c.Methods[i]
		if err := resolveBodyQualifiers(&md.Body, c.AliasMap, shapeMap, constMap, modMethods, kernelSet); err != nil {
			return fmt.Errorf("in %s: %w", md.Key(), err)
		}
		if err := validateBodyScope(md.Body, md.IsInstance, md.Params, nil); err != nil {
			return fmt.Errorf("in %s: %w", md.Key(), err)
		}
	}
	for i := range c.Kernels {
		kd := &c.Kernels[i]
		if err := resolveBodyQualifiers(&kd.Body, c.AliasMap, shapeMap, constMap, modMethods, kernelSet); err != nil {
			return fmt.Errorf("in kernel %s: %w", kd.Selector, err)
		}
		pNames := make([]string, 0, len(kd.Params)+len(kd.DimParams))
		for _, p := range kd.Params {
			pNames = append(pNames, p.Name)
		}
		for _, dp := range kd.DimParams {
			pNames = append(pNames, "_dim_"+dp)
		}
		if err := validateBodyScope(kd.Body, false, pNames, nil); err != nil {
			return fmt.Errorf("in kernel %s: %w", kd.Selector, err)
		}
	}

	// 3. Validate selector existence & acyclic call DAG over Consts and Methods.
	isKnownValueSelector := func(sel string) bool {
		if IsPrimitive(sel) || IsLayOnlySelector(sel) || sel == "asTuple" || sel == "f32" || sel == "f64" || allSlotSels[sel] {
			return true
		}
		return len(allInstSels[sel]) > 0
	}

	capTagDepth := func(t string) string {
		if len(t) > 128 {
			if strings.HasPrefix(t, "Tuple(") {
				return "Tuple"
			}
			if strings.HasPrefix(t, "Array:") {
				return "Array"
			}
			return ""
		}
		if strings.HasPrefix(t, "Array:Array:") {
			return "Array:Array"
		}
		if strings.HasPrefix(t, "Union:") {
			parts := strings.Split(strings.TrimPrefix(t, "Union:"), "|")
			if len(parts) > 8 {
				return ""
			}
		}
		depth := 0
		for i := 0; i < len(t); i++ {
			if t[i] == '(' {
				depth++
				if depth > 4 {
					return "Tuple"
				}
			} else if t[i] == ')' {
				depth--
			}
		}
		return t
	}
	makePairTag := func(a, b string) string {
		if a == "" && b == "" {
			return "Tuple"
		}
		return capTagDepth("Tuple(" + a + "," + b + ")")
	}
	makeTupleTag := func(elems []string) string {
		if len(elems) < 2 {
			return "Tuple"
		}
		cur := elems[len(elems)-1]
		for i := len(elems) - 2; i >= 0; i-- {
			cur = makePairTag(elems[i], cur)
		}
		return cur
	}
	splitPairTag := func(t string) (string, string, bool) {
		if !strings.HasPrefix(t, "Tuple(") || !strings.HasSuffix(t, ")") {
			return "", "", false
		}
		inner := t[6 : len(t)-1]
		depth := 0
		for i := 0; i < len(inner); i++ {
			switch inner[i] {
			case '(':
				depth++
			case ')':
				depth--
			case ',':
				if depth == 0 {
					return inner[:i], inner[i+1:], true
				}
			}
		}
		return "", "", false
	}
	var typeExprTag func(ty TypeExpr) string
	typeExprTag = func(ty TypeExpr) string {
		switch ty.Kind {
		case TypeNamed:
			return ty.Name
		case TypeTuple:
			ts := make([]string, len(ty.Tuple))
			for i, el := range ty.Tuple {
				ts[i] = typeExprTag(el)
			}
			return makeTupleTag(ts)
		case TypeArray:
			if ty.Elem != nil {
				et := typeExprTag(*ty.Elem)
				if et != "" {
					return capTagDepth("Array:" + et)
				}
			}
			return "Array"
		case TypeBuiltin:
			switch ty.Name {
			case "Float", "f32", "f64":
				return "Float"
			case "i32":
				return "Int"
			case "bool":
				return "Bool"
			case "ZeroCot":
				return "ZeroCot"
			}
		}
		return ""
	}

	// Precompute slot return types across shapes so slot reads on unannotated parameters (`o a`, `o re`)
	// resolve to their exact slot type (when unique) or narrow candidate set instead of unknown `""`.
	slotPossibleTypes := map[string][]string{}
	addSlotPossibleType := func(slotName, st string) {
		for _, ex := range slotPossibleTypes[slotName] {
			if ex == st {
				return
			}
		}
		slotPossibleTypes[slotName] = append(slotPossibleTypes[slotName], st)
	}
	for _, s := range c.Shapes {
		if s.Untyped {
			for _, sl := range s.Slots {
				addSlotPossibleType(sl.Name, "?")
			}
			continue
		}
		for _, sl := range s.Slots {
			st := typeExprTag(sl.Type)
			if st == "" {
				st = "?"
			}
			addSlotPossibleType(sl.Name, st)
		}
	}
	knownMethodRet := map[string]string{}

	type specMethodCall struct {
		key     string
		argTags []string
	}

	// inferBodyEdges performs local receiver & parameter type propagation (`self`, literals, constructors, slot reads,
	// `.lay` stratification checks, and speculative parameter bindings) so non-recursive overloaded operators (`Cx >> +`,
	// `Du >> +` written `o re + self re`) and decorators never trigger false cycles while genuine recursion through
	// polymorphic parameters (`A >> down: o [ ... o down: (A v: ...) ]`) is caught statically at load time.
	inferBodyEdges := func(b Body, selfType string, callerKey string, callerIsLay bool, paramNames []string, paramTags []string, isSpeculative bool) (constDeps []string, specCalls []specMethodCall, unspecMethodDeps []string, retTag string, err error) {
		seenC := map[string]bool{}
		seenUnspecM := map[string]bool{}
		seenSpecM := map[string]bool{}
		addC := func(cn string) {
			if !seenC[cn] {
				seenC[cn] = true
				constDeps = append(constDeps, cn)
			}
		}
		addUnspecM := func(mk string) {
			if !seenUnspecM[mk] {
				seenUnspecM[mk] = true
				unspecMethodDeps = append(unspecMethodDeps, mk)
			}
		}
		addSpecCall := func(mk string, args []string) {
			capped := make([]string, len(args))
			for i, a := range args {
				capped[i] = capTagDepth(a)
			}
			sig := mk + "(" + strings.Join(capped, ";") + ")"
			if !seenSpecM[sig] {
				seenSpecM[sig] = true
				specCalls = append(specCalls, specMethodCall{key: mk, argTags: capped})
			}
		}

		makeArrayTag := func(et string) string {
			if et != "" && et != "Invalid" {
				return capTagDepth("Array:" + et)
			}
			return "Array"
		}
		arrayElemTag := func(t string) string {
			if strings.HasPrefix(t, "Array:") {
				return strings.TrimPrefix(t, "Array:")
			}
			return ""
		}

		localTypes := map[string]string{}
		for i, pn := range paramNames {
			if i < len(paramTags) && paramTags[i] != "" {
				localTypes[pn] = paramTags[i]
			}
		}
		type localTypeUndo struct {
			key string
			val string
			had bool
		}
		var undoStack []localTypeUndo
		undoDepth := 0
		setLocal := func(k, v string) {
			if undoDepth > 0 {
				old, had := localTypes[k]
				undoStack = append(undoStack, localTypeUndo{key: k, val: old, had: had})
			}
			localTypes[k] = v
		}
		delLocal := func(k string) {
			if undoDepth > 0 {
				old, had := localTypes[k]
				if !had {
					return
				}
				undoStack = append(undoStack, localTypeUndo{key: k, val: old, had: true})
			}
			delete(localTypes, k)
		}

		var infer func(e Expr) (string, error)
		var walkB func(bb Body) (string, error)
		inferBlock := func(e Expr, bParamTags []string) (string, error) {
			if e.Kind != ExprBlock || e.BlockBody == nil {
				return infer(e)
			}
			mark := len(undoStack)
			undoDepth++
			for idx, bp := range e.BlockPars {
				if idx < len(bParamTags) && bParamTags[idx] != "" {
					setLocal(bp, bParamTags[idx])
				} else {
					delLocal(bp)
				}
			}
			for _, t := range e.BlockBody.Temps {
				delLocal(t)
			}
			ret, err := walkB(*e.BlockBody)
			for i := len(undoStack) - 1; i >= mark; i-- {
				u := undoStack[i]
				if u.had {
					localTypes[u.key] = u.val
				} else {
					delete(localTypes, u.key)
				}
			}
			undoStack = undoStack[:mark]
			undoDepth--
			return ret, err
		}
		walkB = func(bb Body) (string, error) {
			for _, a := range bb.Assigns {
				rt, err := infer(a.Value)
				if err != nil {
					return "", err
				}
				if a.Var != "" {
					if rt != "" {
						setLocal(a.Var, rt)
					} else {
						delLocal(a.Var)
					}
				}
				if len(a.TuplePat) > 0 {
					if rt != "" {
						if _, isSh := shapeMap[rt]; isSh {
							return "", fmt.Errorf("cannot destructure case class %s with tuple pattern; access fields by name", rt)
						}
					}
					if rt == "Invalid" {
						for _, p := range a.TuplePat {
							setLocal(p, "Invalid")
						}
					} else {
						cur := rt
						for idx, p := range a.TuplePat {
							if idx == len(a.TuplePat)-1 {
								if cur != "" {
									setLocal(p, cur)
								} else {
									delLocal(p)
								}
							} else if h, tl, ok := splitPairTag(cur); ok {
								if h != "" {
									setLocal(p, h)
								} else {
									delLocal(p)
								}
								cur = tl
							} else {
								delLocal(p)
								cur = ""
							}
						}
					}
				}
			}
			return infer(bb.Result)
		}
		inferBuiltinOnBase := func(baseRT, fullRT, sel string, argTags []string) (string, bool) {
			switch baseRT {
			case "Float":
				switch sel {
				case "+", "-", "*", "/", "negated", "sin", "cos", "exp", "sqrt", "ln", "atan2:", "rsqrt", "f32", "f64":
					return "Float", true
				case "toI32", "floorI32":
					return "Int", true
				case "=", "~=", "<", ">", "<=", ">=":
					return "Bool", true
				}
			case "Int":
				switch sel {
				case "negated", "%", "toI32", "floorI32":
					return "Int", true
				case "+", "-", "*", "/":
					if len(argTags) == 1 && argTags[0] == "Float" {
						return "Float", true
					}
					if len(argTags) == 1 && argTags[0] == "Int" {
						return "Int", true
					}
					return "", true
				case "f32", "f64", "sin", "cos", "exp", "sqrt", "ln", "atan2:", "rsqrt":
					return "Float", true
				case "=", "~=", "<", ">", "<=", ">=":
					return "Bool", true
				case "iota":
					return "Array:Int", true
				}
			case "Number":
				switch sel {
				case "+", "-", "*", "/", "negated", "sin", "cos", "exp", "sqrt", "ln", "atan2:", "rsqrt", "f32", "f64":
					return "Number", true
				case "toI32", "floorI32":
					return "Int", true
				case "=", "~=", "<", ">", "<=", ">=":
					return "Bool", true
				}
			case "Bool":
				switch sel {
				case "not", "&", "|", "=", "~=":
					return "Bool", true
				case "select:else:", "ifTrue:ifFalse:":
					if len(argTags) == 2 && argTags[0] != "" && argTags[0] == argTags[1] {
						return argTags[0], true
					}
					if len(argTags) == 2 && argTags[0] == "Invalid" {
						return argTags[1], true
					}
					if len(argTags) == 2 && argTags[1] == "Invalid" {
						return argTags[0], true
					}
					return "", true
				}
			case "Array", "Buffer":
				switch sel {
				case "length":
					return "Int", true
				case "at:":
					return arrayElemTag(fullRT), true
				case "rotate:", "sliceFrom:dropLast:", "shift3d:by:", "reversed", "shift3d:by:halo:", "scatterAddFrom:using:":
					return fullRT, true
				case "at:put:":
					if fullRT == "Array" && len(argTags) == 2 && argTags[1] != "" {
						return makeArrayTag(argTags[1]), true
					}
					return fullRT, true
				case "zip:":
					if len(argTags) == 1 {
						return makeArrayTag(makePairTag(arrayElemTag(fullRT), arrayElemTag(argTags[0]))), true
					}
					return "Array", true
				case "collect:":
					return makeArrayTag(argTags[0]), true
				case "with:collect:", "with:collect2d:":
					if len(argTags) == 2 {
						return makeArrayTag(argTags[1]), true
					}
					return "Array", true
				case "reduce2dWith:init:into:":
					if len(argTags) == 3 {
						if argTags[1] != "" {
							return makeArrayTag(argTags[1]), true
						}
						return makeArrayTag(argTags[2]), true
					}
					return "Array", true
				case "inject:into:":
					if len(argTags) == 2 && argTags[0] != "" {
						return argTags[0], true
					}
					return "", true
				case "scan:into:":
					if len(argTags) == 2 {
						return makeArrayTag(argTags[0]), true
					}
					return "Array", true
				}
			case "Tuple", "ZeroCot":
				if sel == "f32" || sel == "f64" {
					return fullRT, true
				}
			}
			if IsBuiltinMethodOnReceiver("Value", sel) || (baseRT != "" && IsBuiltinMethodOnReceiver(baseRT, sel)) {
				return "", true
			}
			return "", false
		}

		infer = func(e Expr) (string, error) {
			switch e.Kind {
			case ExprInt:
				return "Int", nil
			case ExprFloat:
				return "Float", nil
			case ExprBool:
				return "Bool", nil
			case ExprZeroCot:
				return "ZeroCot", nil
			case ExprSymbol:
				return "Symbol", nil
			case ExprSelf:
				return selfType, nil
			case ExprIdent:
				if e.IsConst {
					addC(e.Sym)
					return "", nil
				}
				return localTypes[e.Sym], nil
			case ExprTuple:
				ts := make([]string, len(e.Tuple))
				for i, el := range e.Tuple {
					t, err := infer(el)
					if err != nil {
						return "", err
					}
					if isSpeculative && t == "Invalid" {
						return "Invalid", nil
					}
					ts[i] = t
				}
				return makeTupleTag(ts), nil
			case ExprBlock:
				if _, err := inferBlock(e, nil); err != nil {
					return "", err
				}
				return "Block", nil
			case ExprSend:
				switch e.SendKind {
				case SendShapeCtor, SendShapeFromTuple:
					for _, arg := range e.Args {
						t, err := infer(arg)
						if err != nil {
							return "", err
						}
						if isSpeculative && t == "Invalid" {
							return "Invalid", nil
						}
					}
					return e.TargetShape, nil
				case SendModuleMethod:
					argTags := make([]string, len(e.Args))
					for i, arg := range e.Args {
						t, err := infer(arg)
						if err != nil {
							return "", err
						}
						if isSpeculative && t == "Invalid" {
							return "Invalid", nil
						}
						argTags[i] = t
					}
					mk := e.TargetModule + "." + e.Selector
					targetMD, ok := modMethods[mk]
					if !ok {
						return "", fmt.Errorf("unknown module method %q", mk)
					}
					if !callerIsLay && targetMD.IsLay {
						return "", fmt.Errorf(".lam ply cannot invoke .lay stage method %q (stratification violation)", mk)
					}
					addUnspecM(mk)
					addSpecCall(mk, argTags)
					return knownMethodRet[mk], nil
				default:
					if !callerIsLay && (e.Op.IsLayOnly() || IsLayOnlySelector(e.Selector)) {
						return "", fmt.Errorf("selector %q is a .lay stage primitive and cannot be used inside a .lam ply", FormatSendLabel(c.Dialect, e))
					}
					if e.Op == OpSelectPrec && len(e.Args) == 2 {
						t0, err := infer(e.Args[0])
						if err != nil {
							return "", err
						}
						t1, err := infer(e.Args[1])
						if err != nil {
							return "", err
						}
						if isSpeculative && (t0 == "Invalid" || t1 == "Invalid") {
							return "Invalid", nil
						}
						if t0 != "" && t0 == t1 {
							return t0, nil
						}
						return "", nil
					}
					if e.Op == OpArrLit {
						var elemTag string
						for _, arg := range e.Args {
							at, err := infer(arg)
							if err != nil {
								return "", err
							}
							if isSpeculative && at == "Invalid" {
								return "Invalid", nil
							}
							if elemTag == "" && at != "" {
								elemTag = at
							}
						}
						if elemTag != "" {
							return "Array:" + elemTag, nil
						}
						return "Array", nil
					}
					rt, err := infer(*e.Receiver)
					if err != nil {
						return "", err
					}
					if isSpeculative && rt == "Invalid" {
						return "Invalid", nil
					}
					var candidateRTs []string
					if strings.HasPrefix(rt, "Union:") {
						candidateRTs = strings.Split(strings.TrimPrefix(rt, "Union:"), "|")
						rt = ""
					}
					baseRT := rt
					if strings.HasPrefix(rt, "Array:") {
						baseRT = "Array"
					} else if strings.HasPrefix(rt, "Tuple(") {
						baseRT = "Tuple"
					}
					argTags := make([]string, len(e.Args))
					switch e.Op {
					case OpMap:
						if len(e.Args) == 1 {
							br, err := inferBlock(e.Args[0], []string{arrayElemTag(rt)})
							if err != nil {
								return "", err
							}
							argTags[0] = br
						}
					case OpWithMap, OpTabulate2D:
						if len(e.Args) == 2 {
							ot, err := infer(e.Args[0])
							if err != nil {
								return "", err
							}
							if isSpeculative && ot == "Invalid" {
								return "Invalid", nil
							}
							argTags[0] = ot
							br, err := inferBlock(e.Args[1], []string{arrayElemTag(rt), arrayElemTag(ot)})
							if err != nil {
								return "", err
							}
							argTags[1] = br
						}
					case OpReduce2D:
						if len(e.Args) == 3 {
							ot, err := infer(e.Args[0])
							if err != nil {
								return "", err
							}
							it, err := infer(e.Args[1])
							if err != nil {
								return "", err
							}
							br, err := inferBlock(e.Args[2], []string{arrayElemTag(rt), arrayElemTag(ot)})
							if err != nil {
								return "", err
							}
							argTags[0], argTags[1], argTags[2] = ot, it, br
						}
					case OpScatterAdd:
						if len(e.Args) == 2 {
							st, err := infer(e.Args[0])
							if err != nil {
								return "", err
							}
							br, err := inferBlock(e.Args[1], []string{arrayElemTag(st)})
							if err != nil {
								return "", err
							}
							argTags[0], argTags[1] = st, br
						}
					case OpFoldLeft, OpFold, OpScan:
						if len(e.Args) == 2 {
							it, err := infer(e.Args[0])
							if err != nil {
								return "", err
							}
							if isSpeculative && it == "Invalid" {
								return "Invalid", nil
							}
							argTags[0] = it
							br, err := inferBlock(e.Args[1], []string{it, arrayElemTag(rt)})
							if err != nil {
								return "", err
							}
							argTags[1] = br
						}
					case OpSolves:
						if len(e.Args) == 2 {
							tt, err := infer(e.Args[0])
							if err != nil {
								return "", err
							}
							if isSpeculative && tt == "Invalid" {
								return "Invalid", nil
							}
							argTags[0] = tt
							br, err := inferBlock(e.Args[1], []string{rt})
							if err != nil {
								return "", err
							}
							argTags[1] = br
						}
					case OpIf:
						if len(e.Args) == 2 {
							tTag, err := inferBlock(e.Args[0], nil)
							if err != nil {
								return "", err
							}
							fTag, err := inferBlock(e.Args[1], nil)
							if err != nil {
								return "", err
							}
							argTags[0], argTags[1] = tTag, fTag
						}
					default:
						for idx, arg := range e.Args {
							at, err := infer(arg)
							if err != nil {
								return "", err
							}
							if isSpeculative && at == "Invalid" {
								return "Invalid", nil
							}
							argTags[idx] = at
						}
					}
					if e.Op == OpTupleProj {
						if rt != "" {
							if _, isSh := shapeMap[baseRT]; isSh {
								if isSpeculative {
									return "Invalid", nil
								}
								return "", fmt.Errorf("cannot project tuple field ._%d on case class %s", e.TupleIdx, baseRT)
							}
						}
						return "", nil
					}
					if e.Op == OpCopy {
						for _, kw := range e.Keywords {
							if !allSlotSels[kw] {
								return "", fmt.Errorf("unknown field %q in .copy(...)", kw)
							}
						}
						if sh, isSh := shapeMap[baseRT]; isSh {
							for _, kw := range e.Keywords {
								hasField := false
								for _, sl := range sh.Slots {
									if sl.Name == kw {
										hasField = true
										break
									}
								}
								if !hasField {
									if isSpeculative {
										return "Invalid", nil
									}
									return "", fmt.Errorf("case class %s has no field %q in .copy(...)", baseRT, kw)
								}
							}
							return baseRT, nil
						}
						if baseRT != "" && baseRT != "Value" {
							if isSpeculative {
								return "Invalid", nil
							}
							return "", fmt.Errorf(".copy(...) requires a case class receiver, got %s", baseRT)
						}
						return "", nil
					}
					switch e.Op {
					case OpSolves, OpLaySolves, OpConverge, OpLayLoop, OpEvolve:
						return rt, nil
					case OpZip, OpViewZip:
						return "Array:Tuple", nil
					case OpView, OpToBuf:
						return rt, nil
					case OpViewMap:
						return "Array", nil
					case OpStencil6:
						return "Array:Stencil6", nil
					case OpUnzipToBuf, OpToBufs:
						return "Tuple", nil
					case OpRows, OpCols:
						return "Int", nil
					case OpAt:
						if baseRT == "Array" || baseRT == "Buffer" {
							return arrayElemTag(rt), nil
						}
					case OpFold:
						if len(argTags) == 2 && argTags[0] != "" {
							return argTags[0], nil
						}
						return "", nil
					case OpLuFactor, OpEvolveCheckpointed, OpEvolveBwd:
						return "Tuple", nil
					case OpLuSolve, OpLuSolveFactored, OpPcg, OpBicgstab:
						return "Array:Float", nil
					}
					effSel := e.EffectiveSelector(c.Dialect)
					if effSel == "" && e.Op != OpNone && c.Dialect == DialectSmalltalk {
						effSel, _, _ = e.Op.SmalltalkSelector(len(e.Args))
					}
					if e.Op == OpNone && !isKnownValueSelector(effSel) {
						return "", fmt.Errorf("unknown selector %q", effSel)
					}
					if baseRT != "" && baseRT != "Block" {
						if sh, isSh := shapeMap[baseRT]; isSh && len(e.Args) == 0 && e.Op != OpToF32 && e.Op != OpToF64 {
							for _, sl := range sh.Slots {
								if sl.Name == effSel {
									if sh.Untyped {
										return "", nil
									}
									return typeExprTag(sl.Type), nil
								}
							}
						}
						if md, ok := LookupInstanceMethodInMap(instMethods, baseRT, effSel); ok {
							if !callerIsLay && md.IsLay {
								return "", fmt.Errorf(".lam ply cannot invoke .lay stage method %q (stratification violation)", md.Key())
							}
							reorderedTags := argTags
							if len(e.ArgNames) > 0 {
								if rt2, rErr := ReorderNamedArgs(md.Params, argTags, e.ArgNames, md.Key()); rErr == nil {
									reorderedTags = rt2
								} else if !isSpeculative {
									return "", rErr
								}
							}
							addUnspecM(md.Key())
							addSpecCall(md.Key(), reorderedTags)
							return knownMethodRet[md.Key()], nil
						}
						if callerIsLay && baseRT == "Array" {
							if md, ok := LookupInstanceMethodInMap(instMethods, "Buffer", effSel); ok {
								addUnspecM(md.Key())
								addSpecCall(md.Key(), argTags)
								return knownMethodRet[md.Key()], nil
							}
						}
						smSel := effSel
						if c.Dialect == DialectScala && e.Op != OpNone {
							smSel, _, _ = e.Op.SmalltalkSelector(len(e.Args))
						}
						if bRet, ok := inferBuiltinOnBase(baseRT, rt, smSel, argTags); ok {
							return bRet, nil
						}
						if sh, isSh := shapeMap[baseRT]; isSh {
							if e.Op == OpToF32 || e.Op == OpToF64 {
								return baseRT, nil
							}
							if e.Op == OpEq || e.Op == OpNe {
								return "Bool", nil
							}
							foundSlot := (e.Op == OpAsTuple && len(sh.Slots) >= 2)
							var slotRet string
							if e.Op == OpAsTuple && len(sh.Slots) >= 2 && !sh.Untyped {
								sts := make([]string, len(sh.Slots))
								for si, sl := range sh.Slots {
									sts[si] = typeExprTag(sl.Type)
								}
								slotRet = makeTupleTag(sts)
							}
							for _, sl := range sh.Slots {
								if sl.Name == effSel && len(e.Args) == 0 {
									foundSlot = true
									if !sh.Untyped {
										slotRet = typeExprTag(sl.Type)
									}
								}
							}
							if !foundSlot && !IsBuiltinMethodOnReceiver("Value", smSel) {
								if isSpeculative {
									return "Invalid", nil
								}
								return "", fmt.Errorf("shape %s does not understand %q", baseRT, FormatSendLabel(c.Dialect, e))
							}
							return slotRet, nil
						}
						if baseRT == "Tuple" && (e.Op == OpEq || e.Op == OpNe) {
							return "Bool", nil
						}
						if baseRT != "Value" && baseRT != "Number" {
							if isSpeculative {
								return "Invalid", nil
							}
							return "", nil
						}
					}
					if len(candidateRTs) > 0 {
						smSel := effSel
						if c.Dialect == DialectScala && e.Op != OpNone {
							smSel, _, _ = e.Op.SmalltalkSelector(len(e.Args))
						}
						var unionRets []string
						anyValid := false
						hasUnknownRet := false
						addSingleRet := func(r string) {
							if r == "Invalid" {
								return
							}
							if r == "" || r == "?" {
								hasUnknownRet = true
								return
							}
							for _, ex := range unionRets {
								if ex == r {
									return
								}
							}
							unionRets = append(unionRets, r)
						}
						addRet := func(r string) {
							if strings.HasPrefix(r, "Union:") {
								for _, part := range strings.Split(strings.TrimPrefix(r, "Union:"), "|") {
									addSingleRet(part)
								}
								return
							}
							addSingleRet(r)
						}
						for _, crt := range candidateRTs {
							if crt == "?" {
								// Open-union unknown member: preserve openness without fanning out
								// to unrelated implementations in the unannotated-receiver fallback.
								anyValid = true
								hasUnknownRet = true
								continue
							}
							cb := crt
							if strings.HasPrefix(crt, "Array:") {
								cb = "Array"
							} else if strings.HasPrefix(crt, "Tuple(") {
								cb = "Tuple"
							}
							if md, ok := LookupInstanceMethodInMap(instMethods, cb, effSel); ok {
								anyValid = true
								addUnspecM(md.Key())
								addSpecCall(md.Key(), argTags)
								addRet(knownMethodRet[md.Key()])
							} else if bRet, ok := inferBuiltinOnBase(cb, crt, smSel, argTags); ok {
								anyValid = true
								addRet(bRet)
							} else if sh, isSh := shapeMap[cb]; isSh {
								if e.Op == OpToF32 || e.Op == OpToF64 {
									anyValid = true
									addRet(cb)
								} else if e.Op == OpAsTuple && len(sh.Slots) >= 2 {
									anyValid = true
									addRet("Tuple")
								} else {
									for _, sl := range sh.Slots {
										if sl.Name == effSel && len(e.Args) == 0 {
											anyValid = true
											if sh.Untyped {
												addRet("")
											} else {
												addRet(typeExprTag(sl.Type))
											}
										}
									}
								}
							}
						}
						if !anyValid && isSpeculative {
							return "Invalid", nil
						}
						if hasUnknownRet {
							if len(unionRets) > 0 {
								return "Union:" + strings.Join(unionRets, "|") + "|?", nil
							}
							return "", nil
						}
						if len(unionRets) == 1 {
							return unionRets[0], nil
						}
						if len(unionRets) > 1 {
							return "Union:" + strings.Join(unionRets, "|"), nil
						}
						return "", nil
					}
					// Receiver type is an unannotated parameter or polymorphic result:
					if effSel != "" && allSlotSels[effSel] && len(allInstSels[effSel]) == 0 && e.Op == OpNone {
						pts := slotPossibleTypes[effSel]
						if len(pts) == 1 {
							if pts[0] == "?" {
								return "", nil
							}
							return pts[0], nil
						}
						if len(pts) > 1 {
							return "Union:" + strings.Join(pts, "|"), nil
						}
						return "", nil
					}
					impls := allInstSels[effSel]
					if len(impls) == 1 && e.Op == OpNone && !IsPrimitive(effSel) && !allSlotSels[effSel] {
						// Unique user-defined method selector: check stratification and add edge unconditionally.
						for _, imd := range c.Methods {
							if imd.Key() == impls[0] && !callerIsLay && imd.IsLay {
								return "", fmt.Errorf(".lam ply cannot invoke .lay stage method %q (stratification violation)", impls[0])
							}
						}
						addUnspecM(impls[0])
						addSpecCall(impls[0], argTags)
						return knownMethodRet[impls[0]], nil
					}
					for _, k := range impls {
						if k == callerKey {
							continue
						}
						if e.Op == OpNone && !IsPrimitive(effSel) {
							addUnspecM(k)
							addSpecCall(k, nil)
						}
					}
					return "", nil
				}
			}
			return "", nil
		}

		retTag, err = walkB(b)
		return constDeps, specCalls, unspecMethodDeps, retTag, err
	}

	// Pre-pass: infer user-method return types (4 iterations propagate helper chains).
	for pass := 0; pass < 4; pass++ {
		for _, md := range c.Methods {
			selfT := ""
			if md.IsInstance {
				selfT = md.Receiver
			}
			if _, _, _, rTag, err := inferBodyEdges(md.Body, selfT, md.Key(), md.IsLay, md.Params, nil, false); err == nil && rTag != "" && !strings.HasPrefix(rTag, "Union:") && rTag != "Invalid" {
				knownMethodRet[md.Key()] = rTag
			}
		}
	}

	// Sort Constants topologically and check constant-method cycles.
	constOrig := map[string]int{}
	for i, cd := range c.Consts {
		constOrig[cd.Name] = i
	}
	methodOrig := map[string]int{}
	methodMap := map[string]MethodDecl{}
	for i, md := range c.Methods {
		k := md.Key()
		methodOrig[k] = i
		methodMap[k] = md
	}

	type dagEdgeSet struct {
		consts    []string
		specCalls []specMethodCall
		unspecM   []string
	}
	constEdges := map[string]dagEdgeSet{}
	for _, cd := range c.Consts {
		// Top-level constants are compile-time `.lam` expressions even when declared inside a `.lay` file.
		cdC, cdSpec, cdUnspec, _, err := inferBodyEdges(Body{Result: cd.Value}, "", "", false, nil, nil, false)
		if err != nil {
			return fmt.Errorf("in constant %s: %w", cd.Name, err)
		}
		constEdges[cd.Name] = dagEdgeSet{consts: cdC, specCalls: cdSpec, unspecM: cdUnspec}
	}
	methodEdges := map[string]dagEdgeSet{}
	for _, md := range c.Methods {
		selfT := ""
		if md.IsInstance {
			selfT = md.Receiver
		}
		mdC, mdSpec, mdUnspec, _, err := inferBodyEdges(md.Body, selfT, md.Key(), md.IsLay, md.Params, nil, false)
		if err != nil {
			return fmt.Errorf("in %s: %w", md.Key(), err)
		}
		methodEdges[md.Key()] = dagEdgeSet{consts: mdC, specCalls: mdSpec, unspecM: mdUnspec}
	}
	var kernelSpecCalls []specMethodCall
	for _, kd := range c.Kernels {
		pNames := make([]string, len(kd.Params))
		pTags := make([]string, len(kd.Params))
		for i, p := range kd.Params {
			pNames[i] = p.Name
			pTags[i] = typeExprTag(p.Type)
		}
		if _, _, _, _, err := inferBodyEdges(kd.Body, "", "", kd.IsLay, nil, nil, false); err != nil {
			return fmt.Errorf("in kernel %s: %w", kd.Selector, err)
		}
		if _, kSpec, _, _, err := inferBodyEdges(kd.Body, "", "", kd.IsLay, pNames, pTags, true); err == nil {
			kernelSpecCalls = append(kernelSpecCalls, kSpec...)
		}
	}

	// 1. Exact specialized joint (Const, (MethodKey, ParamTags)) DFS to reject all direct, mutual, and parameter recursion.
	specCState := map[string]int{}
	specMState := map[string]int{}
	activeMethodDepth := map[string]int{}
	maxMethodActiveDepth := len(c.Shapes) + 6

	var visitSpecConst func(cn string) error
	var visitSpecMethod func(mk string, pTags []string, isSpec bool) error

	visitSpecConst = func(cn string) error {
		switch specCState[cn] {
		case 1:
			return fmt.Errorf("cyclic constant definition involving %q", cn)
		case 2:
			return nil
		}
		specCState[cn] = 1
		e := constEdges[cn]
		for _, dc := range e.consts {
			if err := visitSpecConst(dc); err != nil {
				return err
			}
		}
		for _, sc := range e.specCalls {
			if err := visitSpecMethod(sc.key, sc.argTags, true); err != nil {
				return err
			}
		}
		specCState[cn] = 2
		return nil
	}

	visitSpecMethod = func(mk string, pTags []string, isSpec bool) error {
		md, exists := methodMap[mk]
		if !exists {
			return nil
		}
		normTags := make([]string, len(md.Params))
		allEmpty := true
		for i := range normTags {
			if i < len(pTags) && pTags[i] != "" {
				normTags[i] = capTagDepth(pTags[i])
				allEmpty = false
			}
		}
		instKey := mk + "(" + strings.Join(normTags, ";") + ")"
		switch specMState[instKey] {
		case 1:
			return fmt.Errorf("cyclic method definition involving %q (recursion is disallowed; use SOACs like inject:into:)", mk)
		case 2:
			return nil
		}
		if activeMethodDepth[mk] > maxMethodActiveDepth {
			return fmt.Errorf("cyclic method definition involving %q (recursion is disallowed; use SOACs like inject:into:)", mk)
		}
		specMState[instKey] = 1
		activeMethodDepth[mk]++

		var cDeps []string
		var sCalls []specMethodCall
		if allEmpty {
			e := methodEdges[mk]
			cDeps = e.consts
			sCalls = e.specCalls
		} else {
			selfT := ""
			if md.IsInstance {
				selfT = md.Receiver
			}
			cd, sc, _, _, err := inferBodyEdges(md.Body, selfT, mk, md.IsLay, md.Params, normTags, isSpec)
			if err != nil {
				activeMethodDepth[mk]--
				specMState[instKey] = 2
				return nil
			}
			cDeps = cd
			sCalls = sc
		}
		for _, dc := range cDeps {
			if err := visitSpecConst(dc); err != nil {
				return err
			}
		}
		sort.Slice(sCalls, func(i, j int) bool {
			if methodOrig[sCalls[i].key] != methodOrig[sCalls[j].key] {
				return methodOrig[sCalls[i].key] < methodOrig[sCalls[j].key]
			}
			return strings.Join(sCalls[i].argTags, ";") < strings.Join(sCalls[j].argTags, ";")
		})
		for _, sc := range sCalls {
			if err := visitSpecMethod(sc.key, sc.argTags, true); err != nil {
				return err
			}
		}
		activeMethodDepth[mk]--
		specMState[instKey] = 2
		return nil
	}

	cNames := make([]string, len(c.Consts))
	for i, cd := range c.Consts {
		cNames[i] = cd.Name
	}
	sort.Slice(cNames, func(i, j int) bool { return constOrig[cNames[i]] < constOrig[cNames[j]] })
	for _, cn := range cNames {
		if err := visitSpecConst(cn); err != nil {
			return err
		}
	}

	mKeys := make([]string, len(c.Methods))
	for i, md := range c.Methods {
		mKeys[i] = md.Key()
	}
	sort.Slice(mKeys, func(i, j int) bool { return methodOrig[mKeys[i]] < methodOrig[mKeys[j]] })
	for _, mk := range mKeys {
		if err := visitSpecMethod(mk, nil, false); err != nil {
			return err
		}
	}
	for _, sc := range kernelSpecCalls {
		if err := visitSpecMethod(sc.key, sc.argTags, true); err != nil {
			return err
		}
	}

	// 2. Topological ordering of Consts and Methods (cycle-freedom has already been established above).
	cState := map[string]int{}
	mState := map[string]int{}
	var sortedConsts []ConstDecl
	var sortedMethods []MethodDecl

	var sortConst func(cn string) error
	var sortMethod func(mk string) error

	sortConst = func(cn string) error {
		switch cState[cn] {
		case 1:
			return fmt.Errorf("cyclic constant definition involving %q", cn)
		case 2:
			return nil
		}
		cState[cn] = 1
		e := constEdges[cn]
		for _, dc := range e.consts {
			if err := sortConst(dc); err != nil {
				return err
			}
		}
		for _, dm := range e.unspecM {
			if err := sortMethod(dm); err != nil {
				return err
			}
		}
		cState[cn] = 2
		sortedConsts = append(sortedConsts, constMap[cn])
		return nil
	}

	sortMethod = func(mk string) error {
		if mState[mk] != 0 {
			return nil
		}
		mState[mk] = 1
		e := methodEdges[mk]
		for _, dc := range e.consts {
			if err := sortConst(dc); err != nil {
				return err
			}
		}
		deps := append([]string(nil), e.unspecM...)
		sort.Slice(deps, func(i, j int) bool { return methodOrig[deps[i]] < methodOrig[deps[j]] })
		for _, dm := range deps {
			if err := sortMethod(dm); err != nil {
				return err
			}
		}
		mState[mk] = 2
		sortedMethods = append(sortedMethods, methodMap[mk])
		return nil
	}

	for _, cn := range cNames {
		if err := sortConst(cn); err != nil {
			return err
		}
	}
	for _, mk := range mKeys {
		if err := sortMethod(mk); err != nil {
			return err
		}
	}

	c.Consts = sortedConsts
	c.Methods = sortedMethods
	return nil
}

func isADGeneratedSelector(sel string) bool {
	return strings.HasSuffix(sel, "Vjp:") ||
		strings.HasSuffix(sel, "vjp:") ||
		strings.HasSuffix(sel, "Fwd") ||
		strings.Contains(sel, "Fwd:") ||
		sel == "bwd:" ||
		strings.Contains(sel, "_bwd:")
}

func collectGradLinkedShapes(c *Corpus) map[string]bool {
	linked := map[string]bool{}
	var markType func(t TypeExpr)
	markType = func(t TypeExpr) {
		switch t.Kind {
		case TypeNamed:
			linked[t.Name] = true
			for _, va := range t.ValTypeArgs {
				markType(va)
			}
		case TypeTuple:
			for _, el := range t.Tuple {
				markType(el)
			}
		case TypeArray:
			if t.Elem != nil {
				markType(*t.Elem)
			}
		}
	}
	var markExpr func(e Expr)
	var markBody func(b Body)
	markBody = func(b Body) {
		for _, a := range b.Assigns {
			markExpr(a.Value)
		}
		markExpr(b.Result)
	}
	markExpr = func(e Expr) {
		switch e.Kind {
		case ExprIdent:
			if isASCIIUpper(e.Sym[0]) {
				linked[e.Sym] = true
			}
		case ExprTuple:
			for _, el := range e.Tuple {
				markExpr(el)
			}
		case ExprBlock:
			if e.BlockBody != nil {
				markBody(*e.BlockBody)
			}
		case ExprSend:
			if e.TargetShape != "" {
				linked[e.TargetShape] = true
			}
			if e.Receiver != nil {
				markExpr(*e.Receiver)
			}
			for _, arg := range e.Args {
				markExpr(arg)
			}
		}
	}

	for _, md := range c.Methods {
		if isADGeneratedSelector(md.Selector) || (md.IsInstance && IsReservedGradShapeName(md.Receiver)) {
			if md.IsInstance {
				linked[md.Receiver] = true
			}
			markBody(md.Body)
		}
	}
	for _, kd := range c.Kernels {
		if isADGeneratedSelector(kd.Selector) {
			for _, p := range kd.Params {
				markType(p.Type)
			}
			markType(kd.ReturnType)
			markBody(kd.Body)
		}
	}
	return linked
}

// IsGeneratedADKernel reports whether `kd` is a `lam grad`-generated VJP, Fwd, or Bwd kernel
// (distinguished from hand-written kernels by both an AD selector and a reference to a reserved `Grad`/`Tape` shape).
func IsGeneratedADKernel(c *Corpus, kd KernelDecl) bool {
	if kd.IsSynthesized {
		return true
	}
	if c != nil && c.Dialect == DialectScala &&
		(strings.HasSuffix(kd.Selector, ".fwd") || strings.HasSuffix(kd.Selector, ".bwd") || strings.HasSuffix(kd.Selector, ".vjp")) {
		return true
	}
	if c == nil || !isADGeneratedSelector(kd.Selector) {
		return false
	}
	reserved := map[string]bool{}
	for _, s := range c.Shapes {
		if IsReservedGradShapeName(s.Name) {
			reserved[s.Name] = true
		}
	}
	return len(reserved) > 0 && KernelReferencesShapes(kd, reserved)
}

// typeArgsAllLiteral reports whether every dimension argument of t is a
// literal size (`Lt[3]`), with no symbolic dimension (`Lt[N]`).
func typeArgsAllLiteral(t TypeExpr) bool {
	for _, arg := range t.TypeArgs {
		for _, atom := range arg.Atoms {
			if atom == "" || isASCIIUpper(atom[0]) {
				return false
			}
		}
	}
	return true
}
