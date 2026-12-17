package ast

import (
	"fmt"
	"os"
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

// ParseCorpus parses an in-memory Value Smalltalk `.lam` source string (defaulting `<ModuleName>` to `Main`),
// validates lexical scopes, definite assignment, static qualifiers, and acyclic call/shape DAGs.
// For files with `import '...'` declarations, use LoadCorpusFile or ParseCorpusWithDir.
func ParseCorpus(src string) (*Corpus, error) {
	rf, err := parseRawFile(src, "Main", false)
	if err != nil {
		return nil, err
	}
	if len(rf.Imports) > 0 {
		return nil, fmt.Errorf("cannot resolve import %q without a base directory (use LoadCorpusFile or ParseCorpusWithDir)", rf.Imports[0].Path)
	}
	c, err := buildSingleFileCorpus(rf, "", nil, nil, false)
	if err != nil {
		return nil, err
	}
	return c, nil
}

// ParseCorpusLay parses an in-memory Value Smalltalk `.lay` stage source string (defaulting `<ModuleName>` to `Main`).
func ParseCorpusLay(src string) (*Corpus, error) {
	rf, err := parseRawFile(src, "Main", true)
	if err != nil {
		return nil, err
	}
	if len(rf.Imports) > 0 {
		return nil, fmt.Errorf("cannot resolve import %q without a base directory (use LoadCorpusFile or ParseCorpusWithPath)", rf.Imports[0].Path)
	}
	return buildSingleFileCorpus(rf, "", nil, nil, false)
}

// LoadCorpusFile reads and parses a `.lam` or `.lay` file from disk, recursively resolving `import '...' [as Alias]`
// declarations with diamond deduplication, cycle detection, sibling `.lam`+`.lay` module pairing, stem-collision checks,
// and dead-definition tree-shaking of unused imported items.
func LoadCorpusFile(path string) (*Corpus, error) {
	return LoadCorpusFileWithRoots(path)
}

// IsScalaPackageSource reports whether `src` begins (after leading whitespace and `//` or `/* */` comments)
// with a Scala `.lam`/`.lay` `package <ident>` declaration (`docs/language.md` §2.2).
func IsScalaPackageSource(src string) bool {
	i, n := 0, len(src)
	for i < n {
		c := src[i]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			i++
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '/' {
			i += 2
			for i < n && src[i] != '\n' {
				i++
			}
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '*' {
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				i++
			}
			if i+1 < n {
				i += 2
			}
			continue
		}
		break
	}
	const kw = "package"
	if i+len(kw) < n && src[i:i+len(kw)] == kw {
		next := src[i+len(kw)]
		return next == ' ' || next == '\t' || next == '\r' || next == '\n'
	}
	return false
}

// LoadCorpusFileWithRoots behaves like LoadCorpusFile while retaining any imported definitions
// referenced by `extraRoots` (such as a `lam grad -word` target) during dead-definition tree-shaking.
func LoadCorpusFileWithRoots(path string, extraRoots ...string) (*Corpus, error) {
	canon, err := canonicalModulePath(path)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(canon)
	if err != nil {
		return nil, err
	}
	src := string(data)
	if IsScalaPackageSource(src) {
		var opts []ScalaLoadOption
		if len(extraRoots) > 0 {
			opts = append(opts, WithScalaExtraRoots(extraRoots...))
		}
		if strings.HasSuffix(canon, ".lay") {
			return LoadScalaLayFile(canon, opts...)
		}
		return LoadScalaLamFile(canon, opts...)
	}
	return loadCorpusWithDir(src, filepath.Dir(canon), canon, strings.HasSuffix(canon, ".lay"), extraRoots, "", "")
}

// LoadCorpusFileForGrad loads `path` for `lam grad -word <targetSpec> [-name <customName>]`, stripping any
// previously generated AD declarations owned by `(targetSpec, customName)` from the raw AST before semantic
// and DAG validation so `lam grad -write` succeeds even when stale generated code no longer typechecks.
func LoadCorpusFileForGrad(path, targetSpec, customName string) (*Corpus, error) {
	canon, err := canonicalModulePath(path)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(canon)
	if err != nil {
		return nil, err
	}
	src := string(data)
	if IsScalaPackageSource(src) {
		var roots []string
		if strings.TrimSpace(targetSpec) != "" {
			roots = []string{targetSpec}
		}
		return LoadCorpusFileWithRoots(canon, roots...)
	}
	isLay := strings.HasSuffix(canon, ".lay")
	dir := filepath.Dir(canon)
	c, err := loadCorpusWithDirVerify(src, dir, canon, isLay, []string{targetSpec}, targetSpec, customName, nil, false)
	if err == nil {
		return c, nil
	}
	// If full validation failed because an unrelated sibling VJP is stale or a caller already invokes the stripped VJP,
	// retry validating only the transitive closure of `targetSpec` while snapshotting raw siblings for collision checks.
	if cPruned, pErr := loadCorpusWithDirVerify(src, dir, canon, isLay, []string{targetSpec}, targetSpec, customName, nil, true); pErr == nil {
		return cPruned, nil
	}
	return nil, err
}

// ParseRawDeclsForWrite parses a single `.lam` or `.lay` file into raw top-level declarations (preserving exact
// `[StartByte, EndByte)` spans) without running semantic or constructor validation, used by `WriteGradToFile`.
func ParseRawDeclsForWrite(path string) (*Corpus, error) {
	canon, err := canonicalModulePath(path)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(canon)
	if err != nil {
		return nil, err
	}
	rf, err := parseRawFile(string(data), PascalCaseStem(canon), strings.HasSuffix(canon, ".lay"))
	if err != nil {
		return nil, err
	}
	return &Corpus{
		Module:  rf.Module,
		IsLay:   rf.IsLay,
		Imports: rf.Imports,
		Shapes:  rf.Shapes,
		Consts:  rf.Consts,
		Methods: rf.Methods,
		Kernels: rf.Kernels,
	}, nil
}

// ParseCorpusWithDir parses `src` while resolving relative `import '...'` paths against `baseDir`.
func ParseCorpusWithDir(src string, baseDir string, extraRoots ...string) (*Corpus, error) {
	absDir, err := filepath.Abs(baseDir)
	if err != nil {
		return nil, err
	}
	if resolved, err := filepath.EvalSymlinks(absDir); err == nil {
		absDir = resolved
	}
	return loadCorpusWithDir(src, filepath.Clean(absDir), "", false, extraRoots, "", "")
}

// ParseCorpusWithPath parses in-memory `src` as if loaded from `filePath` (deriving default `<ModuleName>`,
// `.lay` status, sibling `.lam`/`.lay` pairing, and relative `import` resolution from `filePath`).
func ParseCorpusWithPath(src string, filePath string, extraRoots ...string) (*Corpus, error) {
	canon, err := canonicalModulePath(filePath)
	if err != nil {
		return nil, err
	}
	return loadCorpusWithDir(src, filepath.Dir(canon), canon, strings.HasSuffix(canon, ".lay"), extraRoots, "", "")
}

// ParseCorpusForGradVerify validates in-memory `src` (at `filePath`) after `WriteGradToFile` splices in the
// declarations for `verifyShapes`: local uniqueness is checked on the entire file, while any stale generated AD
// declarations belonging to OTHER `*Grad`/`*Tape` shapes (not in `verifyShapes`) are excluded from body validation
// so regenerating one stale VJP at a time never deadlocks on a second stale VJP in the same file.
func ParseCorpusForGradVerify(src string, filePath string, verifyShapes map[string]bool) (*Corpus, error) {
	canon, err := canonicalModulePath(filePath)
	if err != nil {
		return nil, err
	}
	if c, err := loadCorpusWithDirVerify(src, filepath.Dir(canon), canon, strings.HasSuffix(canon, ".lay"), nil, "", "", verifyShapes, false); err == nil {
		return c, nil
	}
	return loadCorpusWithDirVerify(src, filepath.Dir(canon), canon, strings.HasSuffix(canon, ".lay"), nil, "", "", verifyShapes, true)
}

func buildSingleFileCorpus(rf *rawFile, gradStripTarget string, verifyShapes map[string]bool, strippedOwnSels map[string]bool, pruneToTarget bool) (*Corpus, error) {
	if err := checkLocalUniqueness(rf, "<memory>"); err != nil {
		return nil, err
	}
	c := &Corpus{
		Module:   rf.Module,
		IsLay:    rf.IsLay,
		Imports:  rf.Imports,
		Shapes:   rf.Shapes,
		Consts:   rf.Consts,
		Methods:  rf.Methods,
		Kernels:  rf.Kernels,
		AliasMap: map[string]string{rf.Module: rf.Module},
	}
	if pruneToTarget && gradStripTarget != "" {
		snapshotRawDecls(c)
		stripForeignGeneratedADDecls(c, nil, strippedOwnSels)
	} else if pruneToTarget && len(verifyShapes) > 0 {
		stripForeignGeneratedADDecls(c, verifyShapes, nil)
	}
	if err := c.ValidateAndSortDAG(); err != nil {
		return nil, err
	}
	return c, nil
}

func snapshotRawDecls(c *Corpus) {
	c.AllRawShapes = make([]ShapeDecl, len(c.Shapes))
	for i := range c.Shapes {
		c.AllRawShapes[i] = c.Shapes[i].Clone()
	}
	c.AllRawMethods = make([]MethodDecl, len(c.Methods))
	for i := range c.Methods {
		c.AllRawMethods[i] = c.Methods[i].Clone()
	}
	c.AllRawKernels = make([]KernelDecl, len(c.Kernels))
	for i := range c.Kernels {
		c.AllRawKernels[i] = c.Kernels[i].Clone()
	}
}

// stripForeignGeneratedADDecls removes generated AD declarations belonging to reserved `*Grad`/`*Tape` shapes
// OTHER than `verifyShapes` (along with direct callers of those stripped selectors or `extraDroppedSels`)
// while keeping all hand-written user methods and kernels intact so broken unrelated declarations still report errors.
func stripForeignGeneratedADDecls(c *Corpus, verifyShapes map[string]bool, extraDroppedSels map[string]bool) {
	foreignShapes := map[string]bool{}
	for _, s := range c.Shapes {
		if IsReservedGradShapeName(s.Name) && !verifyShapes[s.Name] {
			foreignShapes[s.Name] = true
		}
	}
	if len(foreignShapes) == 0 && len(extraDroppedSels) == 0 {
		return
	}
	droppedModSels := map[string]bool{}
	droppedInstSels := map[string]bool{}
	for sel := range extraDroppedSels {
		droppedModSels[sel] = true
		droppedInstSels[sel] = true
	}
	var keptMethods []MethodDecl
	for _, m := range c.Methods {
		isForeignAD := (isADGeneratedSelector(m.Selector) || (m.IsInstance && foreignShapes[m.Receiver])) &&
			(MethodReferencesShapes(m, foreignShapes) || (m.IsInstance && foreignShapes[m.Receiver]))
		if isForeignAD {
			if m.IsInstance {
				droppedInstSels[m.Selector] = true
			} else {
				droppedModSels[m.Selector] = true
			}
			continue
		}
		keptMethods = append(keptMethods, m)
	}
	var keptKernels []KernelDecl
	for _, k := range c.Kernels {
		if isADGeneratedSelector(k.Selector) && KernelReferencesShapes(k, foreignShapes) {
			droppedModSels[k.Selector] = true
			continue
		}
		keptKernels = append(keptKernels, k)
	}
	if len(droppedModSels) > 0 || len(droppedInstSels) > 0 {
		bodyCallsDropped := func(b Body) bool {
			var hit bool
			var walkE func(e Expr)
			var walkB func(bb Body)
			walkB = func(bb Body) {
				for _, a := range bb.Assigns {
					walkE(a.Value)
				}
				walkE(bb.Result)
			}
			walkE = func(e Expr) {
				if hit {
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
					if droppedModSels[e.Selector] || droppedInstSels[e.Selector] {
						hit = true
						return
					}
					if e.Receiver != nil {
						walkE(*e.Receiver)
					}
					for _, a := range e.Args {
						walkE(a)
					}
				}
			}
			walkB(b)
			return hit
		}
		var km2 []MethodDecl
		for _, m := range keptMethods {
			if !bodyCallsDropped(m.Body) {
				km2 = append(km2, m)
			}
		}
		keptMethods = km2
		var kk2 []KernelDecl
		for _, k := range keptKernels {
			if !bodyCallsDropped(k.Body) {
				kk2 = append(kk2, k)
			}
		}
		keptKernels = kk2
	}
	c.Methods = keptMethods
	c.Kernels = keptKernels
	candCotByForeign := map[string]bool{}
	for _, s := range c.Shapes {
		if foreignShapes[s.Name] {
			for _, sl := range s.Slots {
				for _, s2 := range c.Shapes {
					if strings.HasSuffix(s2.Name, "Cot") && len(s2.Name) > 3 && !verifyShapes[s2.Name] {
						if typeReferencesShapes(sl.Type, map[string]bool{s2.Name: true}) {
							candCotByForeign[s2.Name] = true
						}
					}
				}
			}
		}
	}
	linked := collectGradLinkedShapes(c)
	var keptShapes []ShapeDecl
	for _, s := range c.Shapes {
		if (foreignShapes[s.Name] || candCotByForeign[s.Name]) && !linked[s.Name] {
			continue
		}
		keptShapes = append(keptShapes, s)
	}
	c.Shapes = keptShapes
}

// pruneCorpusToGradTarget snapshots all raw declarations onto `c.AllRaw*` (for collision checks) and prunes
// `c.Kernels`, `c.Methods`, `c.Consts`, and unreferenced reserved `*Grad`/`*Tape` shapes to the transitive
// dependency closure of `targetSpec` so unreferenced stale sibling VJPs or callers of `targetSpec`'s VJP never
// fail validation before `DifferentiateTarget` can run.
func pruneCorpusToGradTarget(c *Corpus, aliasByImp func(string) map[string]string, targetSpec string) {
	c.AllRawShapes = make([]ShapeDecl, len(c.Shapes))
	for i := range c.Shapes {
		c.AllRawShapes[i] = c.Shapes[i].Clone()
	}
	c.AllRawMethods = make([]MethodDecl, len(c.Methods))
	for i := range c.Methods {
		c.AllRawMethods[i] = c.Methods[i].Clone()
	}
	c.AllRawKernels = make([]KernelDecl, len(c.Kernels))
	for i := range c.Kernels {
		c.AllRawKernels[i] = c.Kernels[i].Clone()
	}

	isKernel, key := c.ResolveMethodTargetKey(targetSpec)
	km := c.KernelMap()
	im := c.InstanceMethodMap()
	mm := c.ModuleMethodMap()
	if isKernel {
		if _, ok := km[key]; !ok {
			if _, isMod := mm[c.Module+"."+key]; isMod {
				isKernel = false
				key = c.Module + "." + key
			} else {
				return
			}
		}
	} else {
		_, okI := im[key]
		_, okM := mm[key]
		if !okI && !okM {
			return
		}
	}

	constMap := c.ConstMap()
	methodByKey := map[string]MethodDecl{}
	instBySel := map[string][]string{}
	reservedShapes := map[string]bool{}
	for _, s := range c.Shapes {
		if IsReservedGradShapeName(s.Name) {
			reservedShapes[s.Name] = true
		}
	}
	for _, m := range c.Methods {
		mk := m.Key()
		methodByKey[mk] = m
		if m.IsInstance {
			// Skip unrelated generated AD methods during wildcard selector expansion unless explicitly targeted.
			if (isADGeneratedSelector(m.Selector) || reservedShapes[m.Receiver]) && MethodReferencesShapes(m, reservedShapes) {
				continue
			}
			instBySel[m.Selector] = append(instBySel[m.Selector], mk)
		}
	}

	keepConst := map[string]bool{}
	keepMethod := map[string]bool{}
	var constQ, methodQ []string
	enqConst := func(cn string) {
		if !keepConst[cn] {
			if _, ok := constMap[cn]; ok {
				keepConst[cn] = true
				constQ = append(constQ, cn)
			}
		}
	}
	enqMethod := func(mk string) {
		if !keepMethod[mk] {
			if _, ok := methodByKey[mk]; ok {
				keepMethod[mk] = true
				methodQ = append(methodQ, mk)
			}
		}
	}

	var walkExpr func(e Expr, am map[string]string)
	var walkBody func(b Body, am map[string]string)
	walkBody = func(b Body, am map[string]string) {
		for _, a := range b.Assigns {
			walkExpr(a.Value, am)
		}
		walkExpr(b.Result, am)
	}
	walkExpr = func(e Expr, am map[string]string) {
		switch e.Kind {
		case ExprIdent:
			if isASCIIUpper(e.Sym[0]) {
				enqConst(e.Sym)
			}
		case ExprTuple:
			for _, el := range e.Tuple {
				walkExpr(el, am)
			}
		case ExprBlock:
			if e.BlockBody != nil {
				walkBody(*e.BlockBody, am)
			}
		case ExprSend:
			for _, arg := range e.Args {
				walkExpr(arg, am)
			}
			if e.SendKind == SendModuleMethod {
				enqMethod(e.TargetModule + "." + e.Selector)
				return
			}
			if e.SendKind == SendShapeCtor || e.SendKind == SendShapeFromTuple {
				return
			}
			if e.Receiver != nil && e.Receiver.Kind == ExprIdent && isASCIIUpper(e.Receiver.Sym[0]) {
				qual := e.Receiver.Sym
				effSel := e.EffectiveSelector(c.Dialect)
				if _, isConst := constMap[qual]; isConst {
					enqConst(qual)
					for _, mk := range instBySel[effSel] {
						enqMethod(mk)
					}
					return
				}
				if targetMod, isMod := am[qual]; isMod {
					enqMethod(targetMod + "." + effSel)
				}
				return
			}
			if e.Receiver != nil {
				walkExpr(*e.Receiver, am)
			}
			for _, mk := range instBySel[e.EffectiveSelector(c.Dialect)] {
				enqMethod(mk)
			}
		}
	}

	if isKernel {
		kd := km[key]
		walkBody(kd.Body, aliasByImp(""))
		c.Kernels = []KernelDecl{kd}
	} else {
		c.Kernels = nil
		enqMethod(key)
	}

	for len(constQ) > 0 || len(methodQ) > 0 {
		for len(constQ) > 0 {
			cn := constQ[0]
			constQ = constQ[1:]
			cd := constMap[cn]
			walkExpr(cd.Value, aliasByImp(cd.ImportedFrom))
		}
		for len(methodQ) > 0 {
			mk := methodQ[0]
			methodQ = methodQ[1:]
			md := methodByKey[mk]
			walkBody(md.Body, aliasByImp(md.ImportedFrom))
		}
	}

	var keptConsts []ConstDecl
	for _, cd := range c.Consts {
		if keepConst[cd.Name] {
			keptConsts = append(keptConsts, cd)
		}
	}
	var keptMethods []MethodDecl
	for _, md := range c.Methods {
		if keepMethod[md.Key()] {
			keptMethods = append(keptMethods, md)
		}
	}
	c.Consts = keptConsts
	c.Methods = keptMethods

	linked := collectGradLinkedShapes(c)
	var keptShapes []ShapeDecl
	for _, s := range c.Shapes {
		if IsReservedGradShapeName(s.Name) && !linked[s.Name] {
			continue
		}
		keptShapes = append(keptShapes, s)
	}
	c.Shapes = keptShapes
}

type loadedUnit struct {
	canon      string // canonical file path (or "<root>" for in-memory root)
	display    string
	dir        string
	isLay      bool
	raw        *rawFile
	aliasMap   map[string]string // local qualifier -> canonical `<ModuleName>`
	pairedWith string            // canonical path of paired `.lam` half when `foo.lay` imports sibling `foo.lam`
	deps       []string          // topological transitive canonical paths
}

func checkLocalUniqueness(rf *rawFile, label string) error {
	shapes := map[string]bool{}
	for _, s := range rf.Shapes {
		if shapes[s.Name] {
			return fmt.Errorf("in %s: duplicate shape %q", label, s.Name)
		}
		shapes[s.Name] = true
	}
	consts := map[string]bool{}
	for _, c := range rf.Consts {
		if shapes[c.Name] {
			return fmt.Errorf("in %s: constant %q collides with shape %q", label, c.Name, c.Name)
		}
		if c.Name == rf.Module {
			return fmt.Errorf("in %s: constant %q collides with module name %q", label, c.Name, rf.Module)
		}
		if consts[c.Name] {
			return fmt.Errorf("in %s: duplicate constant %q", label, c.Name)
		}
		consts[c.Name] = true
	}
	instMethods := map[string]bool{}
	modSelectors := map[string]string{} // selector -> "module method" or "kernel"
	for _, m := range rf.Methods {
		if m.IsInstance {
			k := m.Key()
			if instMethods[k] {
				return fmt.Errorf("in %s: duplicate instance method '%s >> %s'", label, m.Receiver, m.Selector)
			}
			instMethods[k] = true
		} else {
			if prev, dup := modSelectors[m.Selector]; dup {
				return fmt.Errorf("in %s: duplicate module selector %q (already defined as %s)", label, m.Selector, prev)
			}
			modSelectors[m.Selector] = "module method"
		}
	}
	for _, k := range rf.Kernels {
		if prev, dup := modSelectors[k.Selector]; dup {
			return fmt.Errorf("in %s: kernel selector %q collides with %s %q in module %s", label, k.Selector, prev, k.Selector, rf.Module)
		}
		modSelectors[k.Selector] = "kernel"
	}
	return nil
}

// stripGradOwnedDeclsFromRaw drops, from one raw file, the declarations a previous `lam grad` run generated
// for `(targetSpec, customName)`, so that stale generated code cannot fail validation before it is replaced.
//
// A declaration is dropped only when it has one of the variant's generated names AND refers to the variant's
// reserved Grad/Tape shape: a hand-written declaration that happens to share a generated selector is kept.
// `qualIsThisModule` says whether the `<Qualifier>` of a `<Qualifier>.<selector>` target names this file's
// module (directly or through an import alias of the root file); module methods match only in that case.
func stripGradOwnedDeclsFromRaw(rf *rawFile, targetSpec, customName string, qualIsThisModule bool) []string {
	targetSpec = strings.TrimSpace(targetSpec)
	customName = strings.TrimSpace(customName)
	if targetSpec == "" {
		return nil
	}
	dropShapes := map[string]bool{}
	dropMethodKeys := map[string]bool{}
	dropKernels := map[string]bool{}

	for _, kd := range rf.Kernels {
		if targetSpec != kd.Selector && targetSpec != "kernel."+kd.Selector {
			continue
		}
		names, err := GradNamesForKernel(rf.Module, kd.Selector, kd.Keywords, customName)
		if err != nil {
			continue // reported by `lam grad` itself once the corpus is loaded
		}
		dropShapes[names.GradShapeName()] = true
		dropShapes[names.TapeShapeName()] = true
		dropKernels[names.VJPSel()] = true
		dropKernels[names.FwdSel] = true
		dropKernels[names.BwdSel()] = true
	}

	if dot := strings.IndexByte(targetSpec, '.'); dot > 0 && targetSpec[:dot] != "kernel" {
		lhs, rhs := targetSpec[:dot], targetSpec[dot+1:]
		if op, ok := AliasToBinaryOp(rhs); ok {
			rhs = op
		}
		// `<Receiver>.<selector>` resolves to an instance method before a module method.
		hasInstance := false
		for _, md := range rf.Methods {
			if md.IsInstance && md.Receiver == lhs && md.Selector == rhs {
				hasInstance = true
				break
			}
		}
		for _, md := range rf.Methods {
			if md.Selector != rhs {
				continue
			}
			if md.IsInstance {
				if md.Receiver != lhs {
					continue
				}
			} else if hasInstance || !qualIsThisModule {
				continue
			}
			names, err := GradNamesForMethod(md, customName)
			if err != nil {
				continue
			}
			dropShapes[names.GradShapeName()] = true
			dropShapes[names.TapeShapeName()] = true
			mk := func(sel string) string {
				if md.IsInstance {
					return md.Receiver + ">>" + sel
				}
				return rf.Module + "." + sel
			}
			dropMethodKeys[mk(names.VJPSel())] = true
			dropMethodKeys[mk(names.FwdSel)] = true
			dropMethodKeys[names.TapeShapeName()+">>"+names.BwdSel()] = true
		}
	}

	var strippedSels []string
	candCotShapes := map[string]bool{}
	for _, s := range rf.Shapes {
		if strings.HasSuffix(s.Name, "Cot") && len(s.Name) > 3 {
			candCotShapes[s.Name] = true
		}
	}
	referencedCotByDropped := map[string]bool{}

	if len(dropMethodKeys) > 0 {
		kept := rf.Methods[:0]
		for _, m := range rf.Methods {
			if dropMethodKeys[m.Key()] && MethodReferencesShapes(m, dropShapes) {
				strippedSels = append(strippedSels, m.Selector)
				for cs := range candCotShapes {
					if MethodReferencesShapes(m, map[string]bool{cs: true}) {
						referencedCotByDropped[cs] = true
					}
				}
				continue
			}
			kept = append(kept, m)
		}
		rf.Methods = kept
	}
	if len(dropKernels) > 0 {
		kept := rf.Kernels[:0]
		for _, k := range rf.Kernels {
			if dropKernels[k.Selector] && KernelReferencesShapes(k, dropShapes) {
				strippedSels = append(strippedSels, k.Selector)
				for cs := range candCotShapes {
					if KernelReferencesShapes(k, map[string]bool{cs: true}) {
						referencedCotByDropped[cs] = true
					}
				}
				continue
			}
			kept = append(kept, k)
		}
		rf.Kernels = kept
	}
	for _, s := range rf.Shapes {
		if dropShapes[s.Name] {
			for _, sl := range s.Slots {
				for cs := range candCotShapes {
					if typeReferencesShapes(sl.Type, map[string]bool{cs: true}) {
						referencedCotByDropped[cs] = true
					}
				}
			}
		}
	}
	for cs := range referencedCotByDropped {
		stillUsed := false
		csSet := map[string]bool{cs: true}
		for _, m := range rf.Methods {
			if MethodReferencesShapes(m, csSet) {
				stillUsed = true
				break
			}
		}
		if !stillUsed {
			for _, k := range rf.Kernels {
				if KernelReferencesShapes(k, csSet) {
					stillUsed = true
					break
				}
			}
		}
		if !stillUsed {
			for _, s := range rf.Shapes {
				if !dropShapes[s.Name] && s.Name != cs {
					for _, sl := range s.Slots {
						if typeReferencesShapes(sl.Type, csSet) {
							stillUsed = true
							break
						}
					}
				}
			}
		}
		if !stillUsed {
			dropShapes[cs] = true
		}
	}
	if len(dropShapes) > 0 {
		kept := rf.Shapes[:0]
		for _, s := range rf.Shapes {
			if !dropShapes[s.Name] {
				kept = append(kept, s)
			}
		}
		rf.Shapes = kept
	}
	return strippedSels
}

// gradTargetQualifier returns the `<Qualifier>` of a `<Qualifier>.<selector>` grad target ("" for kernels).
func gradTargetQualifier(targetSpec string) string {
	targetSpec = strings.TrimSpace(targetSpec)
	dot := strings.IndexByte(targetSpec, '.')
	if dot <= 0 || targetSpec[:dot] == "kernel" {
		return ""
	}
	return targetSpec[:dot]
}

func loadCorpusWithDir(src, baseDir, selfCanon string, selfIsLay bool, extraRoots []string, gradStripTarget, gradStripCustom string) (*Corpus, error) {
	return loadCorpusWithDirVerify(src, baseDir, selfCanon, selfIsLay, extraRoots, gradStripTarget, gradStripCustom, nil, false)
}

func loadCorpusWithDirVerify(src, baseDir, selfCanon string, selfIsLay bool, extraRoots []string, gradStripTarget, gradStripCustom string, verifyShapes map[string]bool, pruneToTarget bool) (*Corpus, error) {
	defaultMod := "Main"
	if selfCanon != "" {
		defaultMod = PascalCaseStem(selfCanon)
	}
	rootRaw, err := parseRawFile(src, defaultMod, selfIsLay)
	if err != nil {
		return nil, err
	}
	// Which files does the target's module qualifier name? Either a file whose module has that name, or the
	// file a root `import ... as <Qualifier>` points at.
	gradQual := gradTargetQualifier(gradStripTarget)
	gradQualIsAlias := false
	gradAliasCanon := map[string]bool{}
	if gradQual != "" {
		for _, imp := range rootRaw.Imports {
			if imp.Alias != gradQual {
				continue
			}
			gradQualIsAlias = true
			target := imp.Path
			if !filepath.IsAbs(target) {
				target = filepath.Join(baseDir, imp.Path)
			}
			if canon, err := canonicalModulePath(target); err == nil {
				gradAliasCanon[canon] = true
			}
		}
	}
	strippedOwnSels := map[string]bool{}
	if gradStripTarget != "" {
		for _, sel := range stripGradOwnedDeclsFromRaw(rootRaw, gradStripTarget, gradStripCustom, !gradQualIsAlias && rootRaw.Module == gradQual) {
			strippedOwnSels[sel] = true
		}
	}
	if len(rootRaw.Imports) == 0 {
		return buildSingleFileCorpus(rootRaw, gradStripTarget, verifyShapes, strippedOwnSels, pruneToTarget)
	}

	rootKey := selfCanon
	rootDisplay := selfCanon
	if rootKey == "" {
		rootKey = "<root>"
		rootDisplay = "<root>"
	}
	if err := checkLocalUniqueness(rootRaw, rootDisplay); err != nil {
		return nil, err
	}

	visiting := map[string]bool{rootKey: true}
	units := map[string]*loadedUnit{}
	var loadOrder []string

	var loadFile func(modPath string, importerIsLay bool) (*loadedUnit, error)
	loadFile = func(modPath string, importerIsLay bool) (*loadedUnit, error) {
		canon, err := canonicalModulePath(modPath)
		if err != nil {
			return nil, err
		}
		depIsLay := strings.HasSuffix(canon, ".lay")
		if !importerIsLay && depIsLay {
			return nil, fmt.Errorf("cannot import .lay stage file %q from a .lam file (stratification violation)", modPath)
		}
		if visiting[canon] {
			return nil, fmt.Errorf("cyclic import involving %q", modPath)
		}
		if u, ok := units[canon]; ok {
			return u, nil
		}
		visiting[canon] = true
		data, err := os.ReadFile(canon)
		if err != nil {
			visiting[canon] = false
			return nil, fmt.Errorf("import %q: %w", modPath, err)
		}
		rf, err := parseRawFile(string(data), PascalCaseStem(canon), depIsLay)
		if err != nil {
			visiting[canon] = false
			return nil, fmt.Errorf("in %s: %w", modPath, err)
		}
		if gradStripTarget != "" {
			qualHere := gradAliasCanon[canon] || (!gradQualIsAlias && rf.Module == gradQual)
			for _, sel := range stripGradOwnedDeclsFromRaw(rf, gradStripTarget, gradStripCustom, qualHere) {
				strippedOwnSels[sel] = true
			}
		}
		if err := checkLocalUniqueness(rf, modPath); err != nil {
			visiting[canon] = false
			return nil, err
		}

		u := &loadedUnit{
			canon:    canon,
			display:  canon,
			dir:      filepath.Dir(canon),
			isLay:    depIsLay,
			raw:      rf,
			aliasMap: map[string]string{rf.Module: rf.Module},
		}

		seenDep := map[string]bool{}
		for _, imp := range rf.Imports {
			target := imp.Path
			if !filepath.IsAbs(target) {
				target = filepath.Join(u.dir, imp.Path)
			}
			depUnit, err := loadFile(target, depIsLay)
			if err != nil {
				visiting[canon] = false
				return nil, err
			}
			isSameModPair := depIsLay && !depUnit.isLay && u.dir == depUnit.dir && depUnit.raw.Module == rf.Module
			if isSameModPair {
				if imp.Alias != "" {
					visiting[canon] = false
					return nil, fmt.Errorf("in %s: 'as %s' alias is disallowed on paired sibling import %q of module %s",
						modPath, imp.Alias, imp.Path, rf.Module)
				}
				u.pairedWith = depUnit.canon
			} else {
				qual := depUnit.raw.Module
				if imp.Alias != "" {
					qual = imp.Alias
				}
				if prevMod, exists := u.aliasMap[qual]; exists && prevMod != depUnit.raw.Module {
					visiting[canon] = false
					return nil, fmt.Errorf("in %s: module qualifier %q collides between %s and %s", modPath, qual, prevMod, depUnit.raw.Module)
				}
				u.aliasMap[qual] = depUnit.raw.Module
			}
			for _, td := range depUnit.deps {
				if !seenDep[td] {
					seenDep[td] = true
					u.deps = append(u.deps, td)
				}
			}
			if !seenDep[depUnit.canon] {
				seenDep[depUnit.canon] = true
				u.deps = append(u.deps, depUnit.canon)
			}
		}

		visiting[canon] = false
		units[canon] = u
		loadOrder = append(loadOrder, canon)
		return u, nil
	}

	rootUnit := &loadedUnit{
		canon:    rootKey,
		display:  rootDisplay,
		dir:      baseDir,
		isLay:    selfIsLay,
		raw:      rootRaw,
		aliasMap: map[string]string{rootRaw.Module: rootRaw.Module},
	}
	seenRootDep := map[string]bool{}
	for _, imp := range rootRaw.Imports {
		target := imp.Path
		if !filepath.IsAbs(target) {
			target = filepath.Join(baseDir, imp.Path)
		}
		depUnit, err := loadFile(target, selfIsLay)
		if err != nil {
			return nil, err
		}
		isSameModPair := selfIsLay && !depUnit.isLay && baseDir == depUnit.dir && depUnit.raw.Module == rootRaw.Module
		if isSameModPair {
			if imp.Alias != "" {
				return nil, fmt.Errorf("'as %s' alias is disallowed on paired sibling import %q of module %s",
					imp.Alias, imp.Path, rootRaw.Module)
			}
			rootUnit.pairedWith = depUnit.canon
		} else {
			qual := depUnit.raw.Module
			if imp.Alias != "" {
				qual = imp.Alias
			}
			if prevMod, exists := rootUnit.aliasMap[qual]; exists && prevMod != depUnit.raw.Module {
				return nil, fmt.Errorf("module qualifier %q collides between %s and %s", qual, prevMod, depUnit.raw.Module)
			}
			rootUnit.aliasMap[qual] = depUnit.raw.Module
		}
		for _, td := range depUnit.deps {
			if !seenRootDep[td] {
				seenRootDep[td] = true
				rootUnit.deps = append(rootUnit.deps, td)
			}
		}
		if !seenRootDep[depUnit.canon] {
			seenRootDep[depUnit.canon] = true
			rootUnit.deps = append(rootUnit.deps, depUnit.canon)
		}
	}
	units[rootKey] = rootUnit
	allKeys := append(append([]string(nil), loadOrder...), rootKey)

	// 1. Check `<ModuleName>` collisions across the transitive closure (allowing only paired sibling `.lay`+`.lam` halves).
	modOwner := map[string]*loadedUnit{}
	for _, k := range allKeys {
		u := units[k]
		mName := u.raw.Module
		if prev, exists := modOwner[mName]; exists {
			isPair := (u.pairedWith == prev.canon) || (prev.pairedWith == u.canon)
			if !isPair {
				return nil, fmt.Errorf("module name collision %q between %s and %s: add an explicit 'module DistinctName' header",
					mName, prev.display, u.display)
			}
		} else {
			modOwner[mName] = u
		}
	}

	// 2. Merge declarations across closure, checking global capitalized table, companion shapes, and method uniqueness.
	shapeOrigin := map[string]string{}  // ShapeName -> display path
	shapeMod := map[string]string{}     // ShapeName -> ModuleName
	constOrigin := map[string]string{}  // ConstName -> display path
	instOrigin := map[string]string{}   // Receiver>>Selector -> display path
	modSelOrigin := map[string]string{} // Module.Selector -> display path (checks paired .lam+.lay halves)

	var allShapes []ShapeDecl
	var allConsts []ConstDecl
	var allMethods []MethodDecl

	for _, k := range allKeys {
		u := units[k]
		impTag := u.canon
		if k == rootKey {
			impTag = ""
		}
		for _, s := range u.raw.Shapes {
			if prev, dup := shapeOrigin[s.Name]; dup {
				return nil, fmt.Errorf("duplicate shape %q (defined in both %s and %s)", s.Name, prev, u.display)
			}
			if prev, dup := constOrigin[s.Name]; dup {
				return nil, fmt.Errorf("shape %q in %s collides with constant %q in %s", s.Name, u.display, s.Name, prev)
			}
			if owner, modExists := modOwner[s.Name]; modExists && s.Module != s.Name {
				return nil, fmt.Errorf("shape %q in %s (module %s) collides with module %s (%s); companion shapes must be declared inside module %s",
					s.Name, u.display, s.Module, s.Name, owner.display, s.Name)
			}
			shapeOrigin[s.Name] = u.display
			shapeMod[s.Name] = s.Module
			sc := s.Clone()
			sc.ImportedFrom = impTag
			allShapes = append(allShapes, sc)
		}
		for _, cd := range u.raw.Consts {
			if prev, dup := constOrigin[cd.Name]; dup {
				return nil, fmt.Errorf("duplicate constant %q (defined in both %s and %s)", cd.Name, prev, u.display)
			}
			if prev, dup := shapeOrigin[cd.Name]; dup {
				return nil, fmt.Errorf("constant %q in %s collides with shape %q in %s", cd.Name, u.display, cd.Name, prev)
			}
			if owner, modExists := modOwner[cd.Name]; modExists {
				return nil, fmt.Errorf("constant %q in %s collides with module %s (%s)", cd.Name, u.display, cd.Name, owner.display)
			}
			constOrigin[cd.Name] = u.display
			cc := cd.Clone()
			cc.ImportedFrom = impTag
			allConsts = append(allConsts, cc)
		}
	}

	// Verify local alias qualifiers in every unit don't collide with non-companion shapes or constants.
	for _, k := range allKeys {
		u := units[k]
		for qual, targetMod := range u.aliasMap {
			if cPath, isConst := constOrigin[qual]; isConst {
				return nil, fmt.Errorf("in %s: module qualifier %q collides with constant %q (defined in %s)", u.display, qual, qual, cPath)
			}
			if sm, isShape := shapeMod[qual]; isShape && sm != targetMod {
				return nil, fmt.Errorf("in %s: module qualifier %q (for module %s) collides with shape %q (defined in module %s)",
					u.display, qual, targetMod, qual, sm)
			}
		}
	}

	for _, k := range allKeys {
		u := units[k]
		impTag := u.canon
		if k == rootKey {
			impTag = ""
		}
		for _, md := range u.raw.Methods {
			mc := md.Clone()
			mc.ImportedFrom = impTag
			if mc.IsInstance {
				key := mc.Key()
				if prev, dup := instOrigin[key]; dup {
					return nil, fmt.Errorf("duplicate instance method '%s >> %s' (defined in both %s and %s)",
						mc.Receiver, mc.Selector, prev, u.display)
				}
				instOrigin[key] = u.display
			} else {
				key := mc.Key()
				if prev, dup := modSelOrigin[key]; dup {
					return nil, fmt.Errorf("duplicate module method '%s.%s' across paired module files (%s and %s)",
						mc.Module, mc.Selector, prev, u.display)
				}
				modSelOrigin[key] = u.display
			}
			allMethods = append(allMethods, mc)
		}
		for _, kd := range u.raw.Kernels {
			key := kd.Module + "." + kd.Selector
			if prev, dup := modSelOrigin[key]; dup {
				return nil, fmt.Errorf("kernel selector %q in %s collides with '%s' in %s",
					kd.Selector, u.display, key, prev)
			}
			modSelOrigin[key] = u.display
		}
	}

	// 3. Resolve static qualifiers per file using each file's own `aliasMap` before merging!
	full := &Corpus{
		Module:   rootRaw.Module,
		IsLay:    selfIsLay,
		Imports:  append([]ImportDecl(nil), rootRaw.Imports...),
		Shapes:   allShapes,
		Consts:   allConsts,
		Methods:  allMethods,
		Kernels:  append([]KernelDecl(nil), rootRaw.Kernels...),
		AliasMap: rootUnit.aliasMap,
	}
	shapeMap := full.ShapeMap()
	constMap := full.ConstMap()
	modMethods := full.ModuleMethodMap()
	kernelSet := map[string]bool{}
	for _, k := range allKeys {
		for _, kd := range units[k].raw.Kernels {
			kernelSet[kd.Module+"."+kd.Selector] = true
		}
	}

	aliasByImp := func(impFrom string) map[string]string {
		if impFrom == "" {
			return rootUnit.aliasMap
		}
		return units[impFrom].aliasMap
	}
	if pruneToTarget && gradStripTarget != "" {
		snapshotRawDecls(full)
		stripForeignGeneratedADDecls(full, nil, strippedOwnSels)
	} else if pruneToTarget && len(verifyShapes) > 0 {
		stripForeignGeneratedADDecls(full, verifyShapes, nil)
	}
	shapeMap = full.ShapeMap()
	constMap = full.ConstMap()
	modMethods = full.ModuleMethodMap()

	for i := range full.Consts {
		am := aliasByImp(full.Consts[i].ImportedFrom)
		if err := resolveExprQualifiers(&full.Consts[i].Value, am, shapeMap, constMap, modMethods, kernelSet); err != nil {
			return nil, fmt.Errorf("in constant %s: %w", full.Consts[i].Name, err)
		}
	}
	for i := range full.Methods {
		am := aliasByImp(full.Methods[i].ImportedFrom)
		if err := resolveBodyQualifiers(&full.Methods[i].Body, am, shapeMap, constMap, modMethods, kernelSet); err != nil {
			return nil, fmt.Errorf("in %s: %w", full.Methods[i].Key(), err)
		}
	}
	for i := range full.Kernels {
		if err := resolveBodyQualifiers(&full.Kernels[i].Body, rootUnit.aliasMap, shapeMap, constMap, modMethods, kernelSet); err != nil {
			return nil, fmt.Errorf("in kernel %s: %w", full.Kernels[i].Selector, err)
		}
	}

	// Validate EVERY imported unit's own kernels too so errors in imported files are caught even before tree-shaking
	// (skipped when loading for `lam grad` or verifying a single `-write` block so stale unrelated kernels don't block regeneration).
	if !pruneToTarget {
		for _, k := range loadOrder {
			u := units[k]
			for i := range u.raw.Kernels {
				kd := u.raw.Kernels[i].Clone()
				if err := resolveBodyQualifiers(&kd.Body, u.aliasMap, shapeMap, constMap, modMethods, kernelSet); err != nil {
					return nil, fmt.Errorf("in %s kernel %s: %w", u.display, kd.Selector, err)
				}
				if err := validateKernelDecl(&kd, shapeMap); err != nil {
					return nil, fmt.Errorf("in %s: %w", u.display, err)
				}
			}
		}
	}

	if err := full.ValidateAndSortDAG(); err != nil {
		return nil, err
	}

	// 4. Tree-shake unreachable imported shapes, constants, and methods (retaining root declarations + extraRoots;
	//    for `lam grad`, retain all imported shapes so `-in` type annotations can reference shapes used only via slot readers).
	treeShakeImported(full, extraRoots, gradStripTarget != "")
	return full, nil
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

func validateBodyScope(b Body, allowSelf bool, params []string, outerVars map[string]bool) error {
	paramSet := map[string]bool{}
	for _, p := range params {
		paramSet[p] = true
	}
	tempSet := map[string]bool{}
	for _, t := range b.Temps {
		if paramSet[t] {
			return fmt.Errorf("temporary variable %q in '| ... |' shadows parameter %q in the same scope", t, t)
		}
		tempSet[t] = true
	}
	assigned := map[string]bool{}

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
			if paramSet[e.Sym] || outerVars[e.Sym] {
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
			childOuter := map[string]bool{}
			for k := range outerVars {
				childOuter[k] = true
			}
			for k := range paramSet {
				childOuter[k] = true
			}
			for k := range assigned {
				childOuter[k] = true
			}
			// Also track unassigned outer temps so attempting to mutate or read them inside a block yields a clear error.
			for t := range tempSet {
				if !assigned[t] {
					// If read inside block before assigned, we want a definite-assignment error; if assigned inside block, outer-mutation error.
				}
			}
			if e.BlockBody != nil {
				if err := validateBlockScope(*e.BlockBody, allowSelf, e.BlockPars, childOuter, tempSet, assigned); err != nil {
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
				if outerVars[v] {
					return fmt.Errorf("cannot assign to outer variable %q inside a block; use 'inject:into:' for stateful folds", v)
				}
				return fmt.Errorf("variable %q assigned with ':=' must be declared in the enclosing '| ... |' bar", v)
			}
			assigned[v] = true
		}
	}
	return checkExpr(b.Result)
}

func validateBlockScope(b Body, allowSelf bool, blockPars []string, assignedOuter map[string]bool, enclosingTemps map[string]bool, enclosingAssigned map[string]bool) error {
	// Check if any assignment inside the block targets an unassigned enclosing temp (still an outer mutation!).
	blockTempSet := map[string]bool{}
	for _, t := range b.Temps {
		blockTempSet[t] = true
	}
	blockParSet := map[string]bool{}
	for _, p := range blockPars {
		blockParSet[p] = true
	}
	for _, a := range b.Assigns {
		targets := a.TuplePat
		if a.Var != "" {
			targets = []string{a.Var}
		}
		for _, v := range targets {
			if !blockTempSet[v] && !blockParSet[v] && (assignedOuter[v] || enclosingTemps[v]) {
				return fmt.Errorf("cannot assign to outer variable %q inside a block; use 'inject:into:' for stateful folds", v)
			}
		}
	}
	return validateBodyScope(b, allowSelf, blockPars, assignedOuter)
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
				if len(depSh.DimParams) > 0 && len(s.DimParams) == 0 {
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
	for _, s := range c.Shapes {
		if s.Untyped {
			continue
		}
		for _, sl := range s.Slots {
			st := typeExprTag(sl.Type)
			if st != "" {
				dup := false
				for _, ex := range slotPossibleTypes[sl.Name] {
					if ex == st {
						dup = true
						break
					}
				}
				if !dup {
					slotPossibleTypes[sl.Name] = append(slotPossibleTypes[sl.Name], st)
				}
			}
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

		var infer func(e Expr) (string, error)
		var walkB func(bb Body) (string, error)
		inferBlock := func(e Expr, bParamTags []string) (string, error) {
			if e.Kind != ExprBlock || e.BlockBody == nil {
				return infer(e)
			}
			saved := make(map[string]string, len(localTypes))
			for k, v := range localTypes {
				saved[k] = v
			}
			for idx, bp := range e.BlockPars {
				if idx < len(bParamTags) && bParamTags[idx] != "" {
					localTypes[bp] = bParamTags[idx]
				} else {
					delete(localTypes, bp)
				}
			}
			for _, t := range e.BlockBody.Temps {
				delete(localTypes, t)
			}
			ret, err := walkB(*e.BlockBody)
			localTypes = saved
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
						localTypes[a.Var] = rt
					} else {
						delete(localTypes, a.Var)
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
							localTypes[p] = "Invalid"
						}
					} else {
						cur := rt
						for idx, p := range a.TuplePat {
							if idx == len(a.TuplePat)-1 {
								if cur != "" {
									localTypes[p] = cur
								} else {
									delete(localTypes, p)
								}
							} else if h, tl, ok := splitPairTag(cur); ok {
								if h != "" {
									localTypes[p] = h
								} else {
									delete(localTypes, p)
								}
								cur = tl
							} else {
								delete(localTypes, p)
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
				case "+", "-", "*", "/", "negated", "sin", "cos", "exp", "sqrt", "f32", "f64":
					return "Float", true
				case "=", "~=", "<", ">", "<=", ">=":
					return "Bool", true
				}
			case "Int":
				switch sel {
				case "negated", "%":
					return "Int", true
				case "+", "-", "*", "/":
					if len(argTags) == 1 && argTags[0] == "Float" {
						return "Float", true
					}
					if len(argTags) == 1 && argTags[0] == "Int" {
						return "Int", true
					}
					return "", true
				case "f32", "f64":
					return "Float", true
				case "=", "~=", "<", ">", "<=", ">=":
					return "Bool", true
				case "iota":
					return "Array:Int", true
				}
			case "Number":
				switch sel {
				case "+", "-", "*", "/", "negated", "sin", "cos", "exp", "sqrt", "f32", "f64":
					return "Number", true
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
					case OpSolves, OpConverge, OpEvolve:
						return rt, nil
					case OpZip:
						return "Array:Tuple", nil
					case OpView, OpToBuf:
						return rt, nil
					case OpUnzipToBuf:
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
					case OpLuSolve, OpPcg, OpBicgstab:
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
						if md, ok := c.LookupInstanceMethod(baseRT, effSel); ok {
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
							if md, ok := c.LookupInstanceMethod("Buffer", effSel); ok {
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
						var unionRets []string
						anyValid := false
						addRet := func(r string) {
							if r == "" || r == "Invalid" {
								return
							}
							for _, ex := range unionRets {
								if ex == r {
									return
								}
							}
							unionRets = append(unionRets, r)
						}
						for _, crt := range candidateRTs {
							cb := crt
							if strings.HasPrefix(crt, "Array:") {
								cb = "Array"
							}
							if md, ok := c.LookupInstanceMethod(cb, effSel); ok {
								anyValid = true
								addUnspecM(md.Key())
								addSpecCall(md.Key(), argTags)
								addRet(knownMethodRet[md.Key()])
							} else if bRet, ok := inferBuiltinOnBase(cb, crt, effSel, argTags); ok {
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
										if sl.Name == e.Selector {
											anyValid = true
											addRet(typeExprTag(sl.Type))
										}
									}
								}
							}
						}
						if !anyValid && isSpeculative {
							return "Invalid", nil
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
