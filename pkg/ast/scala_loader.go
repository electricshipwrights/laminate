package ast

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/electricshipwrights/laminate/stdlib"
)

// ScalaLoadOptions configures package search roots and tree-shaking for Scala `.lam` / `.lay` loading.
type ScalaLoadOptions struct {
	SearchPaths  []string
	StdlibDir    string
	ExtraRoots   []string
	KeepAllDecls bool
}

// ScalaLoadOption mutates ScalaLoadOptions.
type ScalaLoadOption func(*ScalaLoadOptions)

// WithScalaSearchPaths adds `-I`-style workspace/package search roots.
func WithScalaSearchPaths(paths ...string) ScalaLoadOption {
	return func(o *ScalaLoadOptions) {
		o.SearchPaths = append(o.SearchPaths, paths...)
	}
}

// WithScalaStdlibDir configures the root directory for `stdlib.*` imports (may point either to `stdlib/` itself or its parent directory).
func WithScalaStdlibDir(dir string) ScalaLoadOption {
	return func(o *ScalaLoadOptions) {
		o.StdlibDir = dir
	}
}

// WithScalaExtraRoots retains named imported declarations during dead-definition tree-shaking.
func WithScalaExtraRoots(roots ...string) ScalaLoadOption {
	return func(o *ScalaLoadOptions) {
		o.ExtraRoots = append(o.ExtraRoots, roots...)
	}
}

// WithScalaKeepAllDecls disables dead-definition tree-shaking of imported declarations.
func WithScalaKeepAllDecls() ScalaLoadOption {
	return func(o *ScalaLoadOptions) {
		o.KeepAllDecls = true
	}
}

// ParseScalaLam parses and validates an in-memory single-file Scala-lite `.lam` source string.
// For files with `import ...` declarations, use LoadScalaLamFile or ParseScalaLamWithDir.
func ParseScalaLam(src string) (*Corpus, error) {
	rf, err := parseRawScalaLamFile(src, "<memory>")
	if err != nil {
		return nil, err
	}
	if len(rf.Imports) > 0 {
		return nil, fmt.Errorf("cannot resolve import %q without a base directory (use LoadScalaLamFile or ParseScalaLamWithDir)", rf.Imports[0].PackagePath)
	}
	return loadScalaLamRoot([]*rawScalaLamFile{rf}, "", "<memory>", ScalaLoadOptions{})
}

// ParseScalaLamWithDir parses in-memory Scala-lite `.lam` source while resolving `import` packages against `baseDir` and `opts`.
func ParseScalaLamWithDir(src, baseDir string, opts ...ScalaLoadOption) (*Corpus, error) {
	var cfg ScalaLoadOptions
	for _, fn := range opts {
		fn(&cfg)
	}
	cleanDir := ""
	if strings.TrimSpace(baseDir) != "" {
		absDir, err := filepath.Abs(baseDir)
		if err != nil {
			return nil, err
		}
		if resolved, err := filepath.EvalSymlinks(absDir); err == nil {
			absDir = resolved
		}
		cleanDir = filepath.Clean(absDir)
	}
	rf, err := parseRawScalaLamFile(src, "<memory>")
	if err != nil {
		return nil, err
	}
	return loadScalaLamRoot([]*rawScalaLamFile{rf}, cleanDir, "<memory>", cfg)
}

// LoadScalaLamFile reads, parses, resolves transitive `.lam` package imports, and validates a Scala-lite `.lam` file from disk.
func LoadScalaLamFile(path string, opts ...ScalaLoadOption) (*Corpus, error) {
	var cfg ScalaLoadOptions
	for _, fn := range opts {
		fn(&cfg)
	}
	canon, err := canonicalModulePath(path)
	if err != nil {
		return nil, err
	}
	if strings.HasSuffix(canon, ".lay") {
		return nil, fmt.Errorf("LoadScalaLamFile expects a .lam file, got %q", path)
	}
	data, err := os.ReadFile(canon)
	if err != nil {
		return nil, err
	}
	rf, err := parseRawScalaLamFile(string(data), canon)
	if err != nil {
		return nil, err
	}
	return loadScalaLamRoot([]*rawScalaLamFile{rf}, filepath.Dir(canon), canon, cfg)
}

type scalaLoadedPkg struct {
	pkgName string // dotted package name (e.g. "stdlib.complex")
	modName string // mangled module ID (e.g. "stdlib__complex")
	isRoot  bool
	files   []*rawScalaLamFile
	shapes  map[string]ShapeDecl
	consts  map[string]*ConstDecl // pointer so internal collision renaming updates lookup
	defs    map[string]MethodDecl // top-level functions (`!IsInstance`)
	exts    map[string]MethodDecl // `Receiver>>Selector` instance & extension methods
}

func defaultScalaPackageName(filePath, workspaceRoot string) string {
	if filePath == "" || filePath == "<memory>" {
		return "main"
	}
	if workspaceRoot != "" {
		if rel, err := filepath.Rel(workspaceRoot, filePath); err == nil && !strings.HasPrefix(rel, "..") {
			noExt := strings.TrimSuffix(rel, filepath.Ext(rel))
			parts := strings.Split(filepath.ToSlash(noExt), "/")
			// Collapse `foo/foo.lam` to `foo` when file stem matches parent directory name.
			if len(parts) >= 2 && parts[len(parts)-1] == parts[len(parts)-2] {
				parts = parts[:len(parts)-1]
			}
			valid := true
			for i, seg := range parts {
				seg = strings.ToLower(strings.ReplaceAll(seg, "-", "_"))
				if seg == "" || strings.Contains(seg, "__") || !isASCIILower(seg[0]) {
					valid = false
					break
				}
				parts[i] = seg
			}
			if valid && len(parts) > 0 {
				return strings.Join(parts, ".")
			}
		}
	}
	base := filepath.Base(filePath)
	stem := strings.TrimSuffix(base, filepath.Ext(base))
	stem = strings.ToLower(strings.ReplaceAll(stem, "-", "_"))
	stem = strings.ReplaceAll(stem, "__", "_")
	if stem == "" || !isASCIILower(stem[0]) {
		return "main"
	}
	return stem
}

func findWorkspaceRoot(startDir string) string {
	if startDir == "" {
		return ""
	}
	cur := startDir
	for {
		if _, err := os.Stat(filepath.Join(cur, "laminate.toml")); err == nil {
			return cur
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return ""
		}
		cur = parent
	}
}

func buildScalaSearchRoots(baseDir string, cfg ScalaLoadOptions) (workspaceRoot string, roots []string) {
	seen := map[string]bool{}
	addRoot := func(dir string) {
		if strings.TrimSpace(dir) == "" {
			return
		}
		if canon, err := canonicalModulePath(dir); err == nil && !seen[canon] {
			if info, sErr := os.Stat(canon); sErr == nil && info.IsDir() {
				seen[canon] = true
				roots = append(roots, canon)
			}
		}
	}
	for _, sp := range cfg.SearchPaths {
		addRoot(sp)
	}
	workspaceRoot = findWorkspaceRoot(baseDir)
	if workspaceRoot != "" {
		addRoot(workspaceRoot)
	}
	if baseDir != "" {
		addRoot(baseDir)
		// Walk up a few ancestor levels so `examples/geometry/foo.lam` finds sibling `<repo>/stdlib/` automatically.
		cur := baseDir
		for depth := 0; depth < 4; depth++ {
			parent := filepath.Dir(cur)
			if parent == cur {
				break
			}
			addRoot(parent)
			cur = parent
		}
	}
	return workspaceRoot, roots
}

func readScalaSourceBytes(path string) ([]byte, error) {
	if data, ok, err := stdlib.ReadVirtualFile(path); ok {
		return data, err
	}
	return os.ReadFile(path)
}

// resolveScalaLamPackageFiles locates the `.lam` file(s) for `pkgPath` (e.g. `stdlib.complex`).
func resolveScalaLamPackageFiles(pkgPath, baseDir string, roots []string, cfg ScalaLoadOptions) ([]string, error) {
	segs := strings.Split(pkgPath, ".")
	var candTargets []string

	if segs[0] == "stdlib" && strings.TrimSpace(cfg.StdlibDir) != "" {
		if stdCanon, err := canonicalModulePath(cfg.StdlibDir); err == nil {
			// Support `StdlibDir` pointing either directly to `.../stdlib` or to its parent directory.
			if len(segs) > 1 {
				candTargets = append(candTargets, filepath.Join(append([]string{stdCanon}, segs[1:]...)...))
			}
			candTargets = append(candTargets, filepath.Join(append([]string{stdCanon}, segs...)...))
		}
	}
	for _, r := range roots {
		candTargets = append(candTargets, filepath.Join(append([]string{r}, segs...)...))
	}
	// Also allow single-directory sibling imports (`import complex.*` when `baseDir/complex.lam` exists; already covered by `baseDir` in `roots`).

	var foundLayOnly string
	for _, target := range candTargets {
		// 1. Single `.lam` file `<target>.lam`
		lamFile := target + ".lam"
		if info, err := os.Stat(lamFile); err == nil && !info.IsDir() {
			canon, err := canonicalModulePath(lamFile)
			if err != nil {
				return nil, err
			}
			return []string{canon}, nil
		}
		// 2. Package directory `<target>/*.lam`
		if info, err := os.Stat(target); err == nil && info.IsDir() {
			entries, err := os.ReadDir(target)
			if err == nil {
				var lamFiles []string
				var layFiles []string
				for _, ent := range entries {
					if ent.IsDir() {
						continue
					}
					if strings.HasSuffix(ent.Name(), ".lam") {
						if c, cErr := canonicalModulePath(filepath.Join(target, ent.Name())); cErr == nil {
							lamFiles = append(lamFiles, c)
						}
					} else if strings.HasSuffix(ent.Name(), ".lay") {
						layFiles = append(layFiles, filepath.Join(target, ent.Name()))
					}
				}
				sort.Strings(lamFiles)
				if len(lamFiles) > 0 {
					return lamFiles, nil
				}
				if len(layFiles) > 0 && foundLayOnly == "" {
					foundLayOnly = layFiles[0]
				}
			}
		}
		// Check if `<target>.lay` exists without `<target>.lam` (stratification violation!).
		layFile := target + ".lay"
		if info, err := os.Stat(layFile); err == nil && !info.IsDir() && foundLayOnly == "" {
			foundLayOnly = layFile
		}
	}

	if vfiles := stdlib.ResolveVirtualLamFiles(segs); len(vfiles) > 0 {
		return vfiles, nil
	}
	if foundLayOnly != "" {
		return nil, fmt.Errorf("cannot import .lay-only package %q (%s) from a .lam file (stratification violation: .lam never depends on .lay)", pkgPath, foundLayOnly)
	}
	return nil, fmt.Errorf("cannot find .lam package %q", pkgPath)
}

func loadScalaLamRoot(rootFiles []*rawScalaLamFile, baseDir, rootLabel string, cfg ScalaLoadOptions) (*Corpus, error) {
	wsRoot, searchRoots := buildScalaSearchRoots(baseDir, cfg)

	rootPkgName := rootFiles[0].Package
	if rootPkgName == "" {
		rootPkgName = defaultScalaPackageName(rootLabel, wsRoot)
	}

	pkgsByKey := map[string]*scalaLoadedPkg{}
	visiting := map[string]bool{}
	var pkgOrder []*scalaLoadedPkg

	buildPkgStruct := func(pkgName string, files []*rawScalaLamFile, isRoot bool) (*scalaLoadedPkg, error) {
		for _, rf := range files {
			if rf.HasPackage && rf.Package != pkgName {
				return nil, fmt.Errorf("in %s: declared 'package %s' does not match expected package %q", rf.Label, rf.Package, pkgName)
			}
			rf.Package = pkgName
		}
		modName := ManglePackageName(pkgName)
		lp := &scalaLoadedPkg{
			pkgName: pkgName,
			modName: modName,
			isRoot:  isRoot,
			files:   files,
			shapes:  map[string]ShapeDecl{},
			consts:  map[string]*ConstDecl{},
			defs:    map[string]MethodDecl{},
			exts:    map[string]MethodDecl{},
		}
		for _, rf := range files {
			for i := range rf.Shapes {
				s := &rf.Shapes[i]
				s.Module = modName
				if _, dup := lp.shapes[s.Name]; dup {
					return nil, fmt.Errorf("in %s: duplicate case class %q in package %s", rf.Label, s.Name, pkgName)
				}
				if _, dup := lp.consts[s.Name]; dup {
					return nil, fmt.Errorf("in %s: case class %q collides with top-level val %q in package %s", rf.Label, s.Name, s.Name, pkgName)
				}
				if _, dup := lp.defs[s.Name]; dup {
					return nil, fmt.Errorf("in %s: case class %q collides with top-level def %q in package %s", rf.Label, s.Name, s.Name, pkgName)
				}
				lp.shapes[s.Name] = *s
			}
			for i := range rf.Consts {
				cd := &rf.Consts[i]
				cd.Module = modName
				if _, dup := lp.consts[cd.Name]; dup {
					return nil, fmt.Errorf("in %s: duplicate top-level val %q in package %s", rf.Label, cd.Name, pkgName)
				}
				if _, dup := lp.shapes[cd.Name]; dup {
					return nil, fmt.Errorf("in %s: top-level val %q collides with case class %q in package %s", rf.Label, cd.Name, cd.Name, pkgName)
				}
				lp.consts[cd.Name] = cd
			}
			for i := range rf.Methods {
				md := &rf.Methods[i]
				md.Module = modName
				if md.IsInstance {
					k := md.Key()
					if _, dup := lp.exts[k]; dup {
						return nil, fmt.Errorf("in %s: duplicate extension/instance method '%s.%s' in package %s", rf.Label, md.Receiver, md.Selector, pkgName)
					}
					lp.exts[k] = *md
				} else {
					if _, dup := lp.defs[md.Selector]; dup {
						return nil, fmt.Errorf("in %s: duplicate top-level def %q in package %s", rf.Label, md.Selector, pkgName)
					}
					if _, dup := lp.shapes[md.Selector]; dup {
						return nil, fmt.Errorf("in %s: top-level def %q collides with case class %q in package %s", rf.Label, md.Selector, md.Selector, pkgName)
					}
					lp.defs[md.Selector] = *md
				}
			}
		}
		return lp, nil
	}

	rootKey := "root:" + rootPkgName
	visiting[rootKey] = true

	var loadDepPkg func(pkgPath, importerLabel string, line, col int) (*scalaLoadedPkg, error)
	loadDepPkg = func(pkgPath, importerLabel string, line, col int) (*scalaLoadedPkg, error) {
		if pkgPath == rootPkgName {
			return nil, fmt.Errorf("%s:%d:%d: cyclic package import involving %q", importerLabel, line, col, pkgPath)
		}
		filePaths, err := resolveScalaLamPackageFiles(pkgPath, baseDir, searchRoots, cfg)
		if err != nil {
			return nil, fmt.Errorf("%s:%d:%d: %w", importerLabel, line, col, err)
		}
		pkgKey := strings.Join(filePaths, "|")
		if visiting[pkgKey] {
			return nil, fmt.Errorf("%s:%d:%d: cyclic package import involving %q", importerLabel, line, col, pkgPath)
		}
		if existing, ok := pkgsByKey[pkgKey]; ok {
			return existing, nil
		}
		visiting[pkgKey] = true
		var parsedFiles []*rawScalaLamFile
		for _, fp := range filePaths {
			data, rErr := readScalaSourceBytes(fp)
			if rErr != nil {
				visiting[pkgKey] = false
				return nil, fmt.Errorf("reading %s: %w", fp, rErr)
			}
			rf, pErr := parseRawScalaLamFile(string(data), fp)
			if pErr != nil {
				visiting[pkgKey] = false
				return nil, pErr
			}
			parsedFiles = append(parsedFiles, rf)
		}
		// Load transitive imports first
		for _, rf := range parsedFiles {
			for _, imp := range rf.Imports {
				if _, dErr := loadDepPkg(imp.PackagePath, rf.Label, imp.Line, imp.Col); dErr != nil {
					visiting[pkgKey] = false
					return nil, dErr
				}
			}
		}
		lp, bErr := buildPkgStruct(pkgPath, parsedFiles, false)
		if bErr != nil {
			visiting[pkgKey] = false
			return nil, bErr
		}
		visiting[pkgKey] = false
		pkgsByKey[pkgKey] = lp
		pkgOrder = append(pkgOrder, lp)
		return lp, nil
	}

	// Map `(importerLabel, PackagePath)` -> resolved `*scalaLoadedPkg`
	resolvedImpTarget := map[string]*scalaLoadedPkg{}
	var loadImportsForFiles func(files []*rawScalaLamFile) error
	loadImportsForFiles = func(files []*rawScalaLamFile) error {
		for _, rf := range files {
			for _, imp := range rf.Imports {
				dep, err := loadDepPkg(imp.PackagePath, rf.Label, imp.Line, imp.Col)
				if err != nil {
					return err
				}
				resolvedImpTarget[rf.Label+"\x00"+imp.PackagePath] = dep
			}
		}
		return nil
	}
	if err := loadImportsForFiles(rootFiles); err != nil {
		return nil, err
	}
	// Populate `resolvedImpTarget` for transitive packages as well.
	for _, lp := range pkgOrder {
		for _, rf := range lp.files {
			for _, imp := range rf.Imports {
				dep, err := loadDepPkg(imp.PackagePath, rf.Label, imp.Line, imp.Col)
				if err != nil {
					return nil, err
				}
				resolvedImpTarget[rf.Label+"\x00"+imp.PackagePath] = dep
			}
		}
	}

	rootPkg, err := buildPkgStruct(rootPkgName, rootFiles, true)
	if err != nil {
		return nil, err
	}
	visiting[rootKey] = false
	allPkgs := append(append([]*scalaLoadedPkg(nil), pkgOrder...), rootPkg)

	// Disambiguate colliding `val` constant names across distinct packages internally (`pkg__Const`)
	// while keeping non-colliding constant names (`Gauss9`) verbatim.
	constOwners := map[string][]*scalaLoadedPkg{}
	for _, lp := range allPkgs {
		for origName := range lp.consts {
			constOwners[origName] = append(constOwners[origName], lp)
		}
	}
	for origName, owners := range constOwners {
		if len(owners) > 1 {
			for _, lp := range owners {
				if !lp.isRoot {
					lp.consts[origName].Name = lp.modName + "_" + origName
				}
			}
		}
	}

	// Resolve any qualified `extension (x: alias.Shape)` receiver names before checking global extension coherence!
	verifiedQualRecv := map[*MethodDecl]bool{}
	for _, lp := range allPkgs {
		for _, rf := range lp.files {
			fileAliases := map[string]*scalaLoadedPkg{}
			for _, imp := range rf.Imports {
				if imp.Kind == scalaImportAlias {
					fileAliases[imp.Alias] = resolvedImpTarget[rf.Label+"\x00"+imp.PackagePath]
				}
			}
			for i := range rf.Methods {
				md := &rf.Methods[i]
				if md.IsInstance && strings.Contains(md.Receiver, ".") {
					oldKey := md.Key()
					parts := strings.SplitN(md.Receiver, ".", 2)
					alPkg, ok := fileAliases[parts[0]]
					if !ok {
						return nil, fmt.Errorf("in %s: unknown package alias %q in extension receiver %q", rf.Label, parts[0], md.Receiver)
					}
					if _, hasSh := alPkg.shapes[parts[1]]; !hasSh {
						return nil, fmt.Errorf("in %s: package %s has no case class %q", rf.Label, alPkg.pkgName, parts[1])
					}
					delete(lp.exts, oldKey)
					md.Receiver = parts[1]
					verifiedQualRecv[md] = true
					newKey := md.Key()
					if _, dup := lp.exts[newKey]; dup {
						return nil, fmt.Errorf("in %s: duplicate extension method '%s.%s'", rf.Label, md.Receiver, md.Selector)
					}
					lp.exts[newKey] = *md
				}
			}
		}
	}

	// Check global `case class` name uniqueness and transitive `(ReceiverType, methodName)` extension coherence (§2.3).
	shapeOwner := map[string]string{}
	extOwner := map[string]string{}
	var allInstMethods []MethodDecl
	for _, lp := range allPkgs {
		for sName := range lp.shapes {
			if prev, dup := shapeOwner[sName]; dup {
				return nil, fmt.Errorf("duplicate case class %q across packages (%s and %s)", sName, prev, lp.pkgName)
			}
			shapeOwner[sName] = lp.pkgName
		}
		for _, rf := range lp.files {
			for _, md := range rf.Methods {
				if !md.IsInstance {
					continue
				}
				k := md.Key()
				if prev, dup := extOwner[k]; dup {
					return nil, fmt.Errorf("conflicting extension/instance method '%s.%s' across packages (%s and %s); (ReceiverType, methodName) must be unique across transitive imports",
						md.Receiver, md.Selector, prev, lp.pkgName)
				}
				extOwner[k] = lp.pkgName
				allInstMethods = append(allInstMethods, md)
			}
		}
	}

	// Index all instance/extension methods by selector and all case class slot names across loaded packages.
	instBySelector := map[string][]MethodDecl{}
	for _, md := range allInstMethods {
		instBySelector[md.Selector] = append(instBySelector[md.Selector], md)
	}
	allSlotNames := map[string]bool{}
	for _, lp := range allPkgs {
		for _, rf := range lp.files {
			for _, sh := range rf.Shapes {
				for _, sl := range sh.Slots {
					allSlotNames[sl.Name] = true
				}
			}
		}
	}

	// Resolve imports, static calls, curried calls, and named arguments inside every file of every loaded package.
	for _, lp := range allPkgs {
		for _, rf := range lp.files {
			scope, err := buildScalaFileScope(lp, rf, resolvedImpTarget)
			if err != nil {
				return nil, err
			}
			scope.allSlotNames = allSlotNames
			// Verify all `extension (x: Tag)` receivers in `rf` name either a built-in `.lam` tag or an in-scope `case class`.
			for i := range rf.Methods {
				md := &rf.Methods[i]
				if md.IsInstance && !BuiltinCapitalizedNames[md.Receiver] && !verifiedQualRecv[md] {
					if _, ok := scope.lookupShape(md.Receiver); !ok {
						return nil, fmt.Errorf("in %s: unknown case class %q in extension receiver (did you forget to import its package?)", rf.Label, md.Receiver)
					}
				}
			}
			for i := range rf.Consts {
				if err := scope.resolveExpr(&rf.Consts[i].Value, instBySelector); err != nil {
					return nil, fmt.Errorf("in %s (val %s): %w", rf.Label, rf.Consts[i].Name, err)
				}
			}
			for i := range rf.Methods {
				if err := scope.resolveBody(&rf.Methods[i].Body, instBySelector); err != nil {
					return nil, fmt.Errorf("in %s (def %s): %w", rf.Label, rf.Methods[i].Selector, err)
				}
			}
		}
	}

	// Assemble merged `Corpus`.
	var allShapes []ShapeDecl
	var allConsts []ConstDecl
	var allMethods []MethodDecl
	for _, lp := range allPkgs {
		impFrom := lp.pkgName
		if lp.isRoot {
			impFrom = ""
		}
		for _, rf := range lp.files {
			for _, s := range rf.Shapes {
				sc := s.Clone()
				sc.ImportedFrom = impFrom
				allShapes = append(allShapes, sc)
			}
			for _, cd := range rf.Consts {
				cc := cd.Clone()
				cc.ImportedFrom = impFrom
				allConsts = append(allConsts, cc)
			}
			for _, md := range rf.Methods {
				mc := md.Clone()
				mc.ImportedFrom = impFrom
				allMethods = append(allMethods, mc)
			}
		}
	}

	aliasMap := map[string]string{rootPkg.modName: rootPkg.modName}
	var corpusImports []ImportDecl
	for _, rf := range rootPkg.files {
		for _, imp := range rf.Imports {
			dep := resolvedImpTarget[rf.Label+"\x00"+imp.PackagePath]
			corpusImports = append(corpusImports, ImportDecl{Path: imp.PackagePath, Alias: imp.Alias})
			if imp.Kind == scalaImportAlias && imp.Alias != "" && dep != nil {
				aliasMap[imp.Alias] = dep.modName
			}
		}
	}

	var srcEntries []SourceFileEntry
	for _, lp := range allPkgs {
		for _, rf := range lp.files {
			srcEntries = append(srcEntries, SourceFileEntry{
				Key:    BuildSourceFileKey(lp.pkgName, rf.Label, ".lam"),
				SHA256: ComputeSourceSHA256Hex(rf.Source),
			})
		}
	}

	corpus := &Corpus{
		Dialect:     DialectScala,
		Package:     rootPkg.pkgName,
		Module:      rootPkg.modName,
		IsLay:       false,
		Imports:     corpusImports,
		SourceFiles: NormalizeSourceFiles(srcEntries),
		Shapes:      allShapes,
		Consts:      allConsts,
		Methods:     allMethods,
		AliasMap:    aliasMap,
	}

	if err := corpus.ValidateAndSortDAG(); err != nil {
		return nil, err
	}

	if !cfg.KeepAllDecls && len(pkgOrder) > 0 {
		treeShakeImported(corpus, cfg.ExtraRoots, false)
	}
	return corpus, nil
}

type scalaSymKind int

const (
	scalaSymShape scalaSymKind = iota
	scalaSymConst
	scalaSymDef
)

type scalaBoundSym struct {
	kind  scalaSymKind
	pkg   string
	shape ShapeDecl
	cnst  *ConstDecl
	def   MethodDecl
}

type scalaFileScope struct {
	label        string
	ownPkg       *scalaLoadedPkg
	pkgAliases   map[string]*scalaLoadedPkg
	explicitSym  map[string]scalaBoundSym
	wildcardSym  map[string]scalaBoundSym
	ambigWild    map[string][]string // name -> conflicting package names
	allSlotNames map[string]bool
}

func buildScalaFileScope(ownPkg *scalaLoadedPkg, rf *rawScalaLamFile, resolvedImpTarget map[string]*scalaLoadedPkg) (*scalaFileScope, error) {
	sc := &scalaFileScope{
		label:       rf.Label,
		ownPkg:      ownPkg,
		pkgAliases:  map[string]*scalaLoadedPkg{},
		explicitSym: map[string]scalaBoundSym{},
		wildcardSym: map[string]scalaBoundSym{},
		ambigWild:   map[string][]string{},
	}

	// Own-package symbols are always directly in scope.
	for name, sh := range ownPkg.shapes {
		sc.explicitSym[name] = scalaBoundSym{kind: scalaSymShape, pkg: ownPkg.pkgName, shape: sh}
	}
	for origName, cd := range ownPkg.consts {
		sc.explicitSym[origName] = scalaBoundSym{kind: scalaSymConst, pkg: ownPkg.pkgName, cnst: cd}
	}
	for name, md := range ownPkg.defs {
		sc.explicitSym[name] = scalaBoundSym{kind: scalaSymDef, pkg: ownPkg.pkgName, def: md}
	}

	addWild := func(name string, sym scalaBoundSym) {
		if prev, exists := sc.wildcardSym[name]; exists {
			if prev.pkg != sym.pkg {
				sc.ambigWild[name] = appendUniqueStr(appendUniqueStr(sc.ambigWild[name], prev.pkg), sym.pkg)
			}
			return
		}
		sc.wildcardSym[name] = sym
	}

	for _, imp := range rf.Imports {
		dep := resolvedImpTarget[rf.Label+"\x00"+imp.PackagePath]
		if dep == nil {
			return nil, fmt.Errorf("%s:%d:%d: unresolved package %q", rf.Label, imp.Line, imp.Col, imp.PackagePath)
		}
		switch imp.Kind {
		case scalaImportAlias:
			if prev, dup := sc.pkgAliases[imp.Alias]; dup && prev.pkgName != dep.pkgName {
				return nil, fmt.Errorf("%s:%d:%d: import alias %q collides between packages %s and %s",
					rf.Label, imp.Line, imp.Col, imp.Alias, prev.pkgName, dep.pkgName)
			}
			sc.pkgAliases[imp.Alias] = dep

		case scalaImportWildcard:
			for name, sh := range dep.shapes {
				addWild(name, scalaBoundSym{kind: scalaSymShape, pkg: dep.pkgName, shape: sh})
			}
			for origName, cd := range dep.consts {
				addWild(origName, scalaBoundSym{kind: scalaSymConst, pkg: dep.pkgName, cnst: cd})
			}
			for name, md := range dep.defs {
				addWild(name, scalaBoundSym{kind: scalaSymDef, pkg: dep.pkgName, def: md})
			}

		case scalaImportSelective:
			for _, sel := range imp.Selectors {
				localName := sel.Name
				if sel.Alias != "" {
					localName = sel.Alias
				}
				if sh, ok := dep.shapes[sel.Name]; ok {
					if !isASCIIUpper(localName[0]) {
						return nil, fmt.Errorf("%s:%d:%d: imported case class %q alias %q must use UpperCamelCase",
							rf.Label, sel.Line, sel.Col, sel.Name, localName)
					}
					if prev, dup := sc.explicitSym[localName]; dup && prev.pkg != dep.pkgName {
						return nil, fmt.Errorf("%s:%d:%d: imported symbol %q from %s collides with %q in %s",
							rf.Label, sel.Line, sel.Col, localName, dep.pkgName, localName, prev.pkg)
					}
					sc.explicitSym[localName] = scalaBoundSym{kind: scalaSymShape, pkg: dep.pkgName, shape: sh}
					continue
				}
				if cd, ok := dep.consts[sel.Name]; ok {
					if !isASCIIUpper(localName[0]) {
						return nil, fmt.Errorf("%s:%d:%d: imported val constant %q alias %q must use UpperCamelCase",
							rf.Label, sel.Line, sel.Col, sel.Name, localName)
					}
					if prev, dup := sc.explicitSym[localName]; dup && prev.pkg != dep.pkgName {
						return nil, fmt.Errorf("%s:%d:%d: imported symbol %q from %s collides with %q in %s",
							rf.Label, sel.Line, sel.Col, localName, dep.pkgName, localName, prev.pkg)
					}
					sc.explicitSym[localName] = scalaBoundSym{kind: scalaSymConst, pkg: dep.pkgName, cnst: cd}
					continue
				}
				if md, ok := dep.defs[sel.Name]; ok {
					if !isASCIILower(localName[0]) {
						return nil, fmt.Errorf("%s:%d:%d: imported def %q alias %q must use lowerCamelCase",
							rf.Label, sel.Line, sel.Col, sel.Name, localName)
					}
					if prev, dup := sc.explicitSym[localName]; dup && prev.pkg != dep.pkgName {
						return nil, fmt.Errorf("%s:%d:%d: imported symbol %q from %s collides with %q in %s",
							rf.Label, sel.Line, sel.Col, localName, dep.pkgName, localName, prev.pkg)
					}
					sc.explicitSym[localName] = scalaBoundSym{kind: scalaSymDef, pkg: dep.pkgName, def: md}
					continue
				}
				// Also allow naming an `extension` method in selective imports (`import pkg.{myExt, +}`) without `as` rename (§2.3).
				hasExt := false
				for _, em := range dep.exts {
					if em.Selector == sel.Name {
						hasExt = true
						break
					}
				}
				if hasExt {
					if sel.Alias != "" && sel.Alias != sel.Name {
						return nil, fmt.Errorf("%s:%d:%d: extension method %q cannot be renamed with 'as %s'",
							rf.Label, sel.Line, sel.Col, sel.Name, sel.Alias)
					}
					continue
				}
				return nil, fmt.Errorf("%s:%d:%d: package %q has no member %q",
					rf.Label, sel.Line, sel.Col, dep.pkgName, sel.Name)
			}
		}
	}
	return sc, nil
}

func appendUniqueStr(xs []string, s string) []string {
	for _, ex := range xs {
		if ex == s {
			return xs
		}
	}
	return append(xs, s)
}

func (sc *scalaFileScope) lookup(name string) (scalaBoundSym, error) {
	if sym, ok := sc.explicitSym[name]; ok {
		return sym, nil
	}
	if pkgs, ambig := sc.ambigWild[name]; ambig {
		return scalaBoundSym{}, fmt.Errorf("ambiguous reference to %q (imported via wildcard from packages %s)",
			name, strings.Join(pkgs, " and "))
	}
	if sym, ok := sc.wildcardSym[name]; ok {
		return sym, nil
	}
	return scalaBoundSym{}, fmt.Errorf("not found")
}

func (sc *scalaFileScope) lookupShape(name string) (ShapeDecl, bool) {
	if sym, err := sc.lookup(name); err == nil && sym.kind == scalaSymShape {
		return sym.shape, true
	}
	return ShapeDecl{}, false
}

func (sc *scalaFileScope) resolveBody(b *Body, instBySel map[string][]MethodDecl) error {
	for i := range b.Assigns {
		if err := sc.resolveExpr(&b.Assigns[i].Value, instBySel); err != nil {
			return err
		}
	}
	return sc.resolveExpr(&b.Result, instBySel)
}

type pendingClause struct {
	args       []Expr
	argNames   []string
	namedCount int
}

// unwindPostfixClauses peels outer `OpAt` / `OpApplyQuot` layers off an unresolved static/method call chain
// so curried multi-clause calls `fn(a, b)(c)` can merge their exact `len(md.ParamClauses)` clauses while
// leaving any trailing `arr(i)` indexing clauses intact.
func unwindPostfixClauses(e Expr) (base Expr, extra []pendingClause) {
	cur := e
	for cur.Kind == ExprSend && cur.SendKind == SendValue && (cur.Op == OpAt || cur.Op == OpApplyQuot) && cur.Receiver != nil {
		inner := *cur.Receiver
		// Only peel onto an inner `ExprSend` that might be a static/method call!
		if inner.Kind != ExprSend || inner.SendKind != SendValue {
			break
		}
		if inner.Op != OpNone && inner.Op != OpAt && inner.Op != OpApplyQuot {
			break
		}
		extra = append(extra, pendingClause{
			args:       cur.Args,
			argNames:   cur.ArgNames,
			namedCount: cur.NamedArgCount,
		})
		cur = inner
	}
	// Reverse `extra` into left-to-right source order.
	for i, j := 0, len(extra)-1; i < j; i, j = i+1, j-1 {
		extra[i], extra[j] = extra[j], extra[i]
	}
	return cur, extra
}

func wrapRemainingIndexingClauses(base Expr, rem []pendingClause) (Expr, error) {
	cur := base
	for _, cl := range rem {
		for _, n := range cl.argNames {
			if n != "" {
				return Expr{}, fmt.Errorf("array indexing / closure application does not accept named argument %q", n)
			}
		}
		op := OpAt
		if len(cl.args) == 0 {
			op = OpApplyQuot
		}
		send := MakePrimSend(DialectScala, op, &cur, cl.args...)
		cur = send
	}
	return cur, nil
}

func resolveCallAgainstShapeCtor(sh ShapeDecl, clauses []pendingClause) (Expr, error) {
	if len(clauses) == 0 {
		return Expr{}, fmt.Errorf("case class %s cannot be used as a standalone value (construct with '%s(...)')", sh.Name, sh.Name)
	}
	slotNames := make([]string, len(sh.Slots))
	for i, sl := range sh.Slots {
		slotNames[i] = sl.Name
	}
	cl0 := clauses[0]
	reordered, err := ReorderNamedArgs(slotNames, cl0.args, cl0.argNames, sh.Name)
	if err != nil {
		return Expr{}, err
	}
	r := Expr{Kind: ExprIdent, Sym: sh.Name}
	ctor := Expr{
		Kind:        ExprSend,
		Receiver:    &r,
		Selector:    sh.ConstructorSelector(),
		Args:        reordered,
		SendKind:    SendShapeCtor,
		TargetShape: sh.Name,
	}
	return wrapRemainingIndexingClauses(ctor, clauses[1:])
}

func resolveCallAgainstModuleDef(md MethodDecl, clauses []pendingClause, isZeroClauseProp bool) (Expr, error) {
	r := Expr{Kind: ExprIdent, Sym: md.Module}
	// 0-clause `def twoPi = ...`
	if len(md.ParamClauses) == 0 {
		call := Expr{
			Kind:         ExprSend,
			Receiver:     &r,
			Selector:     md.Selector,
			SendKind:     SendModuleMethod,
			TargetModule: md.Module,
		}
		if isZeroClauseProp {
			return call, nil
		}
		return wrapRemainingIndexingClauses(call, clauses)
	}
	if isZeroClauseProp || len(clauses) < len(md.ParamClauses) {
		return Expr{}, fmt.Errorf("function %q expects %d argument clause(s), got %d",
			md.Selector, len(md.ParamClauses), len(clauses))
	}
	var allArgs []Expr
	totalNamed := 0
	for ci, paramList := range md.ParamClauses {
		cl := clauses[ci]
		reordered, err := ReorderNamedArgs(paramList, cl.args, cl.argNames, md.Selector)
		if err != nil {
			return Expr{}, err
		}
		allArgs = append(allArgs, reordered...)
		totalNamed += cl.namedCount
	}
	call := Expr{
		Kind:          ExprSend,
		Receiver:      &r,
		Selector:      md.Selector,
		Args:          allArgs,
		NamedArgCount: totalNamed,
		SendKind:      SendModuleMethod,
		TargetModule:  md.Module,
	}
	return wrapRemainingIndexingClauses(call, clauses[len(md.ParamClauses):])
}

func (sc *scalaFileScope) resolveExpr(e *Expr, instBySel map[string][]MethodDecl) error {
	switch e.Kind {
	case ExprIdent:
		if ub, isUnbound := unpackUnboundScalaIdent(*e); isUnbound {
			if _, isAlias := sc.pkgAliases[ub]; isAlias {
				return fmt.Errorf("package alias %q cannot be used as a standalone runtime value", ub)
			}
			if isForbiddenScalaTypeName(ub) {
				return fmt.Errorf("type/module name %q cannot be used as a standalone runtime value", ub)
			}
			sym, err := sc.lookup(ub)
			if err != nil {
				if strings.Contains(err.Error(), "ambiguous") {
					return err
				}
				return fmt.Errorf("unbound identifier %q", ub)
			}
			switch sym.kind {
			case scalaSymConst:
				*e = Expr{Kind: ExprIdent, Sym: sym.cnst.Name, IsConst: true}
				return nil
			case scalaSymDef:
				res, err := resolveCallAgainstModuleDef(sym.def, nil, true)
				if err != nil {
					return err
				}
				*e = res
				return nil
			case scalaSymShape:
				return fmt.Errorf("case class %q cannot be used as a standalone value (construct with '%s(...)')", sym.shape.Name, sym.shape.Name)
			}
		}
		return nil

	case ExprTuple:
		for i := range e.Tuple {
			if err := sc.resolveExpr(&e.Tuple[i], instBySel); err != nil {
				return err
			}
		}
		return nil

	case ExprBlock:
		if e.BlockBody != nil {
			return sc.resolveBody(e.BlockBody, instBySel)
		}
		return nil

	case ExprSend:
		base, extra := unwindPostfixClauses(*e)
		// Resolve all argument subexpressions first!
		for i := range base.Args {
			if err := sc.resolveExpr(&base.Args[i], instBySel); err != nil {
				return err
			}
		}
		for ci := range extra {
			for ai := range extra[ci].args {
				if err := sc.resolveExpr(&extra[ci].args[ai], instBySel); err != nil {
					return err
				}
			}
		}

		// Case A: Unqualified static call `ident(c1)...` (`base.Op == OpNone && base.Selector == "" && isUnbound(*base.Receiver)`)
		if base.SendKind == SendValue && base.Op == OpNone && base.Selector == "" && base.Receiver != nil {
			if ub, isUnbound := unpackUnboundScalaIdent(*base.Receiver); isUnbound {
				clauses := append([]pendingClause{{
					args:       base.Args,
					argNames:   base.ArgNames,
					namedCount: base.NamedArgCount,
				}}, extra...)
				if _, isAlias := sc.pkgAliases[ub]; isAlias {
					return fmt.Errorf("package alias %q cannot be called directly (write '%s.member(...)')", ub, ub)
				}
				if isForbiddenScalaTypeName(ub) {
					return fmt.Errorf("type/module %q cannot be called as a constructor in .lam", ub)
				}
				sym, err := sc.lookup(ub)
				if err != nil {
					if strings.Contains(err.Error(), "ambiguous") {
						return err
					}
					return fmt.Errorf("unknown function or case class %q", ub)
				}
				switch sym.kind {
				case scalaSymShape:
					res, err := resolveCallAgainstShapeCtor(sym.shape, clauses)
					if err != nil {
						return err
					}
					*e = res
					return nil
				case scalaSymDef:
					res, err := resolveCallAgainstModuleDef(sym.def, clauses, false)
					if err != nil {
						return err
					}
					*e = res
					return nil
				case scalaSymConst:
					cExpr := Expr{Kind: ExprIdent, Sym: sym.cnst.Name, IsConst: true}
					res, err := wrapRemainingIndexingClauses(cExpr, clauses)
					if err != nil {
						return err
					}
					*e = res
					return nil
				}
			}
		}

		// Case B: Qualified package alias access/call `alias.member` or `alias.member(c1)...`
		if base.SendKind == SendValue && base.Op == OpNone && base.Selector != "" && base.Receiver != nil {
			if ub, isUnbound := unpackUnboundScalaIdent(*base.Receiver); isUnbound {
				if targetPkg, isAlias := sc.pkgAliases[ub]; isAlias {
					isZeroProp := len(base.Keywords) == 1 && base.Keywords[0] == "\x00prop"
					var clauses []pendingClause
					if !isZeroProp {
						clauses = append([]pendingClause{{
							args:       base.Args,
							argNames:   base.ArgNames,
							namedCount: base.NamedArgCount,
						}}, extra...)
					}
					mName := base.Selector
					if sh, ok := targetPkg.shapes[mName]; ok {
						if isZeroProp {
							return fmt.Errorf("case class '%s.%s' cannot be used as a standalone value (construct with '%s.%s(...)')", ub, mName, ub, mName)
						}
						res, err := resolveCallAgainstShapeCtor(sh, clauses)
						if err != nil {
							return err
						}
						*e = res
						return nil
					}
					if md, ok := targetPkg.defs[mName]; ok {
						res, err := resolveCallAgainstModuleDef(md, clauses, isZeroProp)
						if err != nil {
							return err
						}
						*e = res
						return nil
					}
					if cd, ok := targetPkg.consts[mName]; ok {
						cExpr := Expr{Kind: ExprIdent, Sym: cd.Name, IsConst: true}
						if isZeroProp {
							*e = cExpr
							return nil
						}
						res, err := wrapRemainingIndexingClauses(cExpr, clauses)
						if err != nil {
							return err
						}
						*e = res
						return nil
					}
					return fmt.Errorf("package %q (alias %q) has no member %q", targetPkg.pkgName, ub, mName)
				}
			}
		}

		// Case C: Instance / extension method call or primitive send
		if base.Receiver != nil {
			if err := sc.resolveExpr(base.Receiver, instBySel); err != nil {
				return err
			}
		}
		if base.SendKind == SendValue && base.Op == OpNone && base.Selector != "" {
			cands := instBySel[base.Selector]
			if len(cands) == 0 && !(len(base.Args) == 0 && sc.allSlotNames[base.Selector]) && IsLayOnlyStageMethodName(base.Selector) {
				return fmt.Errorf("'.%s' is a .lay buffer/view stage operation and cannot be used inside an untyped .lam file", base.Selector)
			}
			// Merge curried clauses if all candidate instance methods for `base.Selector` expect >1 parameter clauses.
			if len(cands) > 0 && len(extra) > 0 {
				wantClauses := len(cands[0].ParamClauses)
				allAgree := wantClauses > 1
				for _, cm := range cands[1:] {
					if len(cm.ParamClauses) != wantClauses {
						allAgree = false
						break
					}
				}
				if allAgree && 1+len(extra) >= wantClauses {
					clauses := append([]pendingClause{{
						args:       base.Args,
						argNames:   base.ArgNames,
						namedCount: base.NamedArgCount,
					}}, extra[:wantClauses-1]...)
					extra = extra[wantClauses-1:]

					// Check if all candidates share identical per-clause parameter names; if so, reorder per clause!
					sameParamNames := true
					for _, cm := range cands[1:] {
						for ci := 0; ci < wantClauses; ci++ {
							if strings.Join(cm.ParamClauses[ci], ",") != strings.Join(cands[0].ParamClauses[ci], ",") {
								sameParamNames = false
								break
							}
						}
					}
					var mergedArgs []Expr
					var mergedNames []string
					hasAnyNamed := false
					totalNamed := 0
					for ci, cl := range clauses {
						totalNamed += cl.namedCount
						if sameParamNames {
							ro, err := ReorderNamedArgs(cands[0].ParamClauses[ci], cl.args, cl.argNames, base.Selector)
							if err != nil {
								return err
							}
							mergedArgs = append(mergedArgs, ro...)
						} else {
							mergedArgs = append(mergedArgs, cl.args...)
							if len(cl.argNames) > 0 {
								hasAnyNamed = true
							}
							for ai := range cl.args {
								nm := ""
								if ai < len(cl.argNames) {
									nm = cl.argNames[ai]
								}
								mergedNames = append(mergedNames, nm)
							}
						}
					}
					base.Args = mergedArgs
					base.NamedArgCount = totalNamed
					if sameParamNames || !hasAnyNamed {
						base.ArgNames = nil
					} else {
						base.ArgNames = mergedNames
					}
				}
			}
			// Single-clause named argument static reordering when all candidates of matching arity agree on parameter names:
			if len(base.ArgNames) > 0 && len(cands) > 0 {
				var matching []MethodDecl
				for _, cm := range cands {
					if len(cm.Params) == len(base.Args) {
						matching = append(matching, cm)
					}
				}
				if len(matching) > 0 {
					sameParams := true
					for _, cm := range matching[1:] {
						if strings.Join(cm.Params, ",") != strings.Join(matching[0].Params, ",") {
							sameParams = false
							break
						}
					}
					if sameParams {
						ro, err := ReorderNamedArgs(matching[0].Params, base.Args, base.ArgNames, base.Selector)
						if err != nil {
							return err
						}
						base.Args = ro
						base.ArgNames = nil
					}
				}
			}
		} else if len(base.ArgNames) > 0 {
			for _, n := range base.ArgNames {
				if n != "" {
					return fmt.Errorf("operation %q does not accept named argument %q", FormatSendLabel(DialectScala, base), n)
				}
			}
			base.ArgNames = nil
		}

		res, err := wrapRemainingIndexingClauses(base, extra)
		if err != nil {
			return err
		}
		*e = res
		return nil
	}
	return nil
}
