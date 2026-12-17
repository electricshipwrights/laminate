package ast

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/electricshipwrights/laminate/stdlib"
)

// ParseScalaLay parses, statically typechecks (Pass 0 & Pass 1), and monomorphizes an in-memory
// single-file Scala `.lay` source string. For files with `import` declarations or companion `.lam` files,
// use ParseScalaLayWithCompanion, ParseScalaLayWithDir, or LoadScalaLayFile.
func ParseScalaLay(src string) (*Corpus, error) {
	rf, err := parseRawScalaLayFile(src, "<memory.lay>")
	if err != nil {
		return nil, err
	}
	if len(rf.Imports) > 0 {
		return nil, fmt.Errorf("cannot resolve import %q without a base directory (use LoadScalaLayFile or ParseScalaLayWithDir)", rf.Imports[0].PackagePath)
	}
	return loadScalaLayRoot(nil, []*rawScalaLayFile{rf}, "", "<memory.lay>", ScalaLoadOptions{})
}

// ParseScalaLayWithCompanion parses, merges, statically typechecks, and monomorphizes an in-memory
// companion pair (`foo.lam` + `foo.lay`) without requiring files on disk.
func ParseScalaLayWithCompanion(lamSrc, laySrc string) (*Corpus, error) {
	var lamFiles []*rawScalaLamFile
	if strings.TrimSpace(lamSrc) != "" {
		lf, err := parseRawScalaLamFile(lamSrc, "<companion.lam>")
		if err != nil {
			return nil, err
		}
		if len(lf.Imports) > 0 {
			return nil, fmt.Errorf("cannot resolve import %q in companion .lam without a base directory (use ParseScalaLayWithCompanionAndDir)", lf.Imports[0].PackagePath)
		}
		lamFiles = append(lamFiles, lf)
	}
	rf, err := parseRawScalaLayFile(laySrc, "<companion.lay>")
	if err != nil {
		return nil, err
	}
	if len(rf.Imports) > 0 {
		return nil, fmt.Errorf("cannot resolve import %q without a base directory (use ParseScalaLayWithCompanionAndDir)", rf.Imports[0].PackagePath)
	}
	return loadScalaLayRoot(lamFiles, []*rawScalaLayFile{rf}, "", "<companion.lay>", ScalaLoadOptions{})
}

// ParseScalaLayWithDir parses and typechecks in-memory Scala `.lay` source while resolving `import` packages against `baseDir` and `opts`.
func ParseScalaLayWithDir(src, baseDir string, opts ...ScalaLoadOption) (*Corpus, error) {
	return ParseScalaLayWithCompanionAndDir("", src, baseDir, opts...)
}

// ParseScalaLayWithCompanionAndDir parses and typechecks an in-memory `(lamSrc, laySrc)` companion pair while resolving `import` packages against `baseDir` and `opts`.
func ParseScalaLayWithCompanionAndDir(lamSrc, laySrc, baseDir string, opts ...ScalaLoadOption) (*Corpus, error) {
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
	var lamFiles []*rawScalaLamFile
	if strings.TrimSpace(lamSrc) != "" {
		lf, err := parseRawScalaLamFile(lamSrc, "<companion.lam>")
		if err != nil {
			return nil, err
		}
		lamFiles = append(lamFiles, lf)
	}
	rf, err := parseRawScalaLayFile(laySrc, "<memory.lay>")
	if err != nil {
		return nil, err
	}
	return loadScalaLayRoot(lamFiles, []*rawScalaLayFile{rf}, cleanDir, "<memory.lay>", cfg)
}

// LoadScalaLayFile reads, merges any same-directory companion `<stem>.lam` file (§2.3), resolves transitive
// `.lam` and `.lay` package imports, runs Pass-0 & Pass-1 static typechecking, and monomorphizes `path` into a `*Corpus`.
func LoadScalaLayFile(path string, opts ...ScalaLoadOption) (*Corpus, error) {
	var cfg ScalaLoadOptions
	for _, fn := range opts {
		fn(&cfg)
	}
	canon, err := canonicalModulePath(path)
	if err != nil {
		return nil, err
	}
	if !strings.HasSuffix(canon, ".lay") {
		return nil, fmt.Errorf("LoadScalaLayFile expects a .lay file, got %q", path)
	}
	data, err := os.ReadFile(canon)
	if err != nil {
		return nil, err
	}
	rf, err := parseRawScalaLayFile(string(data), canon)
	if err != nil {
		return nil, err
	}

	var lamFiles []*rawScalaLamFile
	stem := strings.TrimSuffix(canon, ".lay")
	sibLam := stem + ".lam"
	if info, sErr := os.Stat(sibLam); sErr == nil && !info.IsDir() {
		sibCanon, cErr := canonicalModulePath(sibLam)
		if cErr != nil {
			return nil, cErr
		}
		lamData, rErr := os.ReadFile(sibCanon)
		if rErr != nil {
			return nil, rErr
		}
		lf, pErr := parseRawScalaLamFile(string(lamData), sibCanon)
		if pErr != nil {
			return nil, pErr
		}
		lamFiles = append(lamFiles, lf)
	}
	return loadScalaLayRoot(lamFiles, []*rawScalaLayFile{rf}, filepath.Dir(canon), canon, cfg)
}

type scalaLayPkg struct {
	pkgName  string
	modName  string
	isRoot   bool
	lamFiles []*rawScalaLamFile
	layFiles []*rawScalaLayFile

	// `.lam` half declarations:
	lamShapes map[string]ShapeDecl
	lamConsts map[string]*ConstDecl
	lamDefs   map[string]MethodDecl
	lamExts   map[string]MethodDecl // `Receiver>>Selector`

	// `.lay` half declarations:
	typeAliases map[string]scalaLayTypeAlias
	layClasses  map[string]*scalaLayClassDecl // includes companion-refined `.lam` shapes (`refinedLam[name] == true`)
	refinedLam  map[string]bool
	layConsts   map[string]*scalaLayConstDecl
	layDefs     map[string]*scalaLayDefDecl // top-level `.lay` `def` and `kernel def`
	layExts     []*scalaLayExtDecl
	gradBlocks  []scalaLayGradBlock
}

func resolveScalaAnyPackageFiles(pkgPath string, roots []string, cfg ScalaLoadOptions) (lamPaths []string, layPaths []string, err error) {
	segs := strings.Split(pkgPath, ".")
	var candTargets []string

	if segs[0] == "stdlib" && strings.TrimSpace(cfg.StdlibDir) != "" {
		if stdCanon, cErr := canonicalModulePath(cfg.StdlibDir); cErr == nil {
			if len(segs) > 1 {
				candTargets = append(candTargets, filepath.Join(append([]string{stdCanon}, segs[1:]...)...))
			}
			candTargets = append(candTargets, filepath.Join(append([]string{stdCanon}, segs...)...))
		}
	}
	for _, r := range roots {
		candTargets = append(candTargets, filepath.Join(append([]string{r}, segs...)...))
	}

	for _, target := range candTargets {
		var lams, lays []string
		lamFile := target + ".lam"
		layFile := target + ".lay"
		if info, sErr := os.Stat(lamFile); sErr == nil && !info.IsDir() {
			if c, cErr := canonicalModulePath(lamFile); cErr == nil {
				lams = append(lams, c)
			}
		}
		if info, sErr := os.Stat(layFile); sErr == nil && !info.IsDir() {
			if c, cErr := canonicalModulePath(layFile); cErr == nil {
				lays = append(lays, c)
			}
		}
		if len(lams) > 0 || len(lays) > 0 {
			return lams, lays, nil
		}

		if info, sErr := os.Stat(target); sErr == nil && info.IsDir() {
			entries, dErr := os.ReadDir(target)
			if dErr == nil {
				for _, ent := range entries {
					if ent.IsDir() {
						continue
					}
					if strings.HasSuffix(ent.Name(), ".lam") {
						if c, cErr := canonicalModulePath(filepath.Join(target, ent.Name())); cErr == nil {
							lams = append(lams, c)
						}
					} else if strings.HasSuffix(ent.Name(), ".lay") {
						if c, cErr := canonicalModulePath(filepath.Join(target, ent.Name())); cErr == nil {
							lays = append(lays, c)
						}
					}
				}
				sort.Strings(lams)
				sort.Strings(lays)
				if len(lams) > 0 || len(lays) > 0 {
					return lams, lays, nil
				}
			}
		}
	}

	if vfiles := stdlib.ResolveVirtualLamFiles(segs); len(vfiles) > 0 {
		return vfiles, nil, nil
	}

	return nil, nil, fmt.Errorf("cannot find package %q", pkgPath)
}

func loadScalaLayRoot(
	rootLamFiles []*rawScalaLamFile,
	rootLayFiles []*rawScalaLayFile,
	baseDir, rootLabel string,
	cfg ScalaLoadOptions,
) (*Corpus, error) {
	wsRoot, searchRoots := buildScalaSearchRoots(baseDir, cfg)

	rootPkgName := ""
	if len(rootLayFiles) > 0 && rootLayFiles[0].HasPackage {
		rootPkgName = rootLayFiles[0].Package
	} else if len(rootLamFiles) > 0 && rootLamFiles[0].HasPackage {
		rootPkgName = rootLamFiles[0].Package
	} else {
		rootPkgName = defaultScalaPackageName(rootLabel, wsRoot)
	}

	pkgsByKey := map[string]*scalaLayPkg{}
	visiting := map[string]bool{}
	var pkgOrder []*scalaLayPkg

	buildLayPkg := func(pkgName string, lams []*rawScalaLamFile, lays []*rawScalaLayFile, isRoot bool) (*scalaLayPkg, error) {
		for _, lf := range lams {
			if lf.HasPackage && lf.Package != pkgName {
				return nil, fmt.Errorf("in %s: companion .lam declares 'package %s', which does not match package %q", lf.Label, lf.Package, pkgName)
			}
			lf.Package = pkgName
		}
		for _, yf := range lays {
			if yf.HasPackage && yf.Package != pkgName {
				return nil, fmt.Errorf("in %s: declared 'package %s' does not match expected package %q", yf.Label, yf.Package, pkgName)
			}
			yf.Package = pkgName
		}
		modName := ManglePackageName(pkgName)
		lp := &scalaLayPkg{
			pkgName:     pkgName,
			modName:     modName,
			isRoot:      isRoot,
			lamFiles:    lams,
			layFiles:    lays,
			lamShapes:   map[string]ShapeDecl{},
			lamConsts:   map[string]*ConstDecl{},
			lamDefs:     map[string]MethodDecl{},
			lamExts:     map[string]MethodDecl{},
			typeAliases: map[string]scalaLayTypeAlias{},
			layClasses:  map[string]*scalaLayClassDecl{},
			refinedLam:  map[string]bool{},
			layConsts:   map[string]*scalaLayConstDecl{},
			layDefs:     map[string]*scalaLayDefDecl{},
		}

		// 1. Register `.lam` half declarations:
		for _, lf := range lams {
			for i := range lf.Shapes {
				s := &lf.Shapes[i]
				s.Module = modName
				if _, dup := lp.lamShapes[s.Name]; dup {
					return nil, fmt.Errorf("in %s: duplicate case class %q in package %s", lf.Label, s.Name, pkgName)
				}
				if _, dup := lp.lamConsts[s.Name]; dup {
					return nil, fmt.Errorf("in %s: case class %q collides with top-level val %q in package %s", lf.Label, s.Name, s.Name, pkgName)
				}
				lp.lamShapes[s.Name] = *s
			}
			for i := range lf.Consts {
				cd := &lf.Consts[i]
				cd.Module = modName
				if _, dup := lp.lamConsts[cd.Name]; dup {
					return nil, fmt.Errorf("in %s: duplicate top-level val %q in package %s", lf.Label, cd.Name, pkgName)
				}
				if _, dup := lp.lamShapes[cd.Name]; dup {
					return nil, fmt.Errorf("in %s: top-level val %q collides with case class %q in package %s", lf.Label, cd.Name, cd.Name, pkgName)
				}
				lp.lamConsts[cd.Name] = cd
			}
			for i := range lf.Methods {
				md := &lf.Methods[i]
				md.Module = modName
				if md.IsInstance {
					k := md.Key()
					if _, dup := lp.lamExts[k]; dup {
						return nil, fmt.Errorf("in %s: duplicate extension/instance method '%s.%s' in package %s", lf.Label, md.Receiver, md.Selector, pkgName)
					}
					lp.lamExts[k] = *md
				} else {
					if _, dup := lp.lamDefs[md.Selector]; dup {
						return nil, fmt.Errorf("in %s: duplicate top-level def %q in package %s", lf.Label, md.Selector, pkgName)
					}
					if _, dup := lp.lamShapes[md.Selector]; dup {
						return nil, fmt.Errorf("in %s: top-level def %q collides with case class %q in package %s", lf.Label, md.Selector, md.Selector, pkgName)
					}
					lp.lamDefs[md.Selector] = *md
				}
			}
		}

		// 2. Register `.lay` half declarations, enforcing companion uniqueness & 1-for-1 heterogeneous layout refinement (§2.3):
		for _, yf := range lays {
			for _, ta := range yf.TypeAliases {
				if _, dup := lp.typeAliases[ta.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: duplicate type alias %q in package %s", yf.Label, ta.Line, ta.Col, ta.Name, pkgName)
				}
				if _, dup := lp.lamShapes[ta.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: type alias %q collides with companion .lam case class %q", yf.Label, ta.Line, ta.Col, ta.Name, ta.Name)
				}
				if _, dup := lp.lamConsts[ta.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: type alias %q collides with top-level val %q", yf.Label, ta.Line, ta.Col, ta.Name, ta.Name)
				}
				lp.typeAliases[ta.Name] = ta
			}

			for i := range yf.Classes {
				cls := &yf.Classes[i]
				if _, dup := lp.layClasses[cls.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: duplicate case class %q in .lay package %s", yf.Label, cls.Line, cls.Col, cls.Name, pkgName)
				}
				if _, dup := lp.typeAliases[cls.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: case class %q collides with type alias %q", yf.Label, cls.Line, cls.Col, cls.Name, cls.Name)
				}
				if _, dup := lp.lamConsts[cls.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: case class %q collides with top-level val %q", yf.Label, cls.Line, cls.Col, cls.Name, cls.Name)
				}
				if lamSh, hasLam := lp.lamShapes[cls.Name]; hasLam {
					// Companion heterogeneous layout refinement (§2.3 & §4.2): field count, names, and order MUST match 1-for-1!
					if len(cls.Fields) != len(lamSh.Slots) {
						lamNames := make([]string, len(lamSh.Slots))
						for fi, sl := range lamSh.Slots {
							lamNames[fi] = sl.Name
						}
						layNames := make([]string, len(cls.Fields))
						for fi, fl := range cls.Fields {
							layNames[fi] = fl.Name
						}
						return nil, fmt.Errorf("%s:%d:%d: companion .lay case class %s has %d fields (%s), but .lam case class %s declares %d fields (%s); companion layout refinement requires 1-for-1 matching field names and order",
							yf.Label, cls.Line, cls.Col, cls.Name, len(cls.Fields), strings.Join(layNames, ", "),
							cls.Name, len(lamSh.Slots), strings.Join(lamNames, ", "))
					}
					for fi, fl := range cls.Fields {
						if fl.Name != lamSh.Slots[fi].Name {
							return nil, fmt.Errorf("%s:%d:%d: companion .lay case class %s field #%d is %q, but .lam case class %s declares %q; companion layout refinement requires identical field names and order",
								yf.Label, fl.Line, fl.Col, cls.Name, fi+1, fl.Name, cls.Name, lamSh.Slots[fi].Name)
						}
					}
					lp.refinedLam[cls.Name] = true
				}
				lp.layClasses[cls.Name] = cls
			}

			for i := range yf.Consts {
				cd := &yf.Consts[i]
				if _, dup := lp.layConsts[cd.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: duplicate top-level val %q in package %s", yf.Label, cd.Line, cd.Col, cd.Name, pkgName)
				}
				if _, dup := lp.lamConsts[cd.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: top-level val %q in .lay collides with companion .lam val %q", yf.Label, cd.Line, cd.Col, cd.Name, cd.Name)
				}
				if _, dup := lp.lamShapes[cd.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: top-level val %q collides with case class %q", yf.Label, cd.Line, cd.Col, cd.Name, cd.Name)
				}
				if _, dup := lp.layClasses[cd.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: top-level val %q collides with case class %q", yf.Label, cd.Line, cd.Col, cd.Name, cd.Name)
				}
				if _, dup := lp.typeAliases[cd.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: top-level val %q collides with type alias %q", yf.Label, cd.Line, cd.Col, cd.Name, cd.Name)
				}
				lp.layConsts[cd.Name] = cd
			}

			for i := range yf.Defs {
				dd := &yf.Defs[i]
				if _, dup := lp.layDefs[dd.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: duplicate top-level def/kernel %q in package %s", yf.Label, dd.Line, dd.Col, dd.Name, pkgName)
				}
				if _, dup := lp.lamDefs[dd.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: top-level def %q in .lay collides with companion .lam def %q", yf.Label, dd.Line, dd.Col, dd.Name, dd.Name)
				}
				if _, dup := lp.lamShapes[dd.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: top-level def %q collides with case class %q", yf.Label, dd.Line, dd.Col, dd.Name, dd.Name)
				}
				if _, dup := lp.layClasses[dd.Name]; dup {
					return nil, fmt.Errorf("%s:%d:%d: top-level def %q collides with case class %q", yf.Label, dd.Line, dd.Col, dd.Name, dd.Name)
				}
				lp.layDefs[dd.Name] = dd
			}

			for i := range yf.Extensions {
				lp.layExts = append(lp.layExts, &yf.Extensions[i])
			}
			lp.gradBlocks = append(lp.gradBlocks, yf.GradBlocks...)
		}

		return lp, nil
	}

	rootKey := "root:" + rootPkgName
	visiting[rootKey] = true
	resolvedImpTarget := map[string]*scalaLayPkg{}

	var loadDepPkg func(pkgPath, importerLabel string, importerIsLam bool, line, col int) (*scalaLayPkg, error)
	loadDepPkg = func(pkgPath, importerLabel string, importerIsLam bool, line, col int) (*scalaLayPkg, error) {
		if pkgPath == rootPkgName {
			return nil, fmt.Errorf("%s:%d:%d: cyclic package import involving %q", importerLabel, line, col, pkgPath)
		}
		lamPaths, layPaths, err := resolveScalaAnyPackageFiles(pkgPath, searchRoots, cfg)
		if err != nil {
			return nil, fmt.Errorf("%s:%d:%d: %w", importerLabel, line, col, err)
		}
		if importerIsLam && len(lamPaths) == 0 {
			return nil, fmt.Errorf("%s:%d:%d: cannot import .lay-only package %q from a .lam file (stratification violation: .lam never depends on .lay)",
				importerLabel, line, col, pkgPath)
		}
		pkgKey := strings.Join(append(append([]string(nil), lamPaths...), layPaths...), "|")
		if visiting[pkgKey] {
			return nil, fmt.Errorf("%s:%d:%d: cyclic package import involving %q", importerLabel, line, col, pkgPath)
		}
		if existing, ok := pkgsByKey[pkgKey]; ok {
			return existing, nil
		}
		visiting[pkgKey] = true

		var parsedLams []*rawScalaLamFile
		var parsedLays []*rawScalaLayFile
		effectivePkgName := pkgPath
		for _, fp := range lamPaths {
			data, rErr := readScalaSourceBytes(fp)
			if rErr != nil {
				visiting[pkgKey] = false
				return nil, fmt.Errorf("reading %s: %w", fp, rErr)
			}
			lf, pErr := parseRawScalaLamFile(string(data), fp)
			if pErr != nil {
				visiting[pkgKey] = false
				return nil, pErr
			}
			parsedLams = append(parsedLams, lf)
		}
		for _, fp := range layPaths {
			data, rErr := readScalaSourceBytes(fp)
			if rErr != nil {
				visiting[pkgKey] = false
				return nil, fmt.Errorf("reading %s: %w", fp, rErr)
			}
			yf, pErr := parseRawScalaLayFile(string(data), fp)
			if pErr != nil {
				visiting[pkgKey] = false
				return nil, pErr
			}
			parsedLays = append(parsedLays, yf)
		}

		for _, lf := range parsedLams {
			for _, imp := range lf.Imports {
				dep, dErr := loadDepPkg(imp.PackagePath, lf.Label, true, imp.Line, imp.Col)
				if dErr != nil {
					visiting[pkgKey] = false
					return nil, dErr
				}
				resolvedImpTarget[lf.Label+"\x00"+imp.PackagePath] = dep
			}
		}
		for _, yf := range parsedLays {
			for _, imp := range yf.Imports {
				dep, dErr := loadDepPkg(imp.PackagePath, yf.Label, false, imp.Line, imp.Col)
				if dErr != nil {
					visiting[pkgKey] = false
					return nil, dErr
				}
				resolvedImpTarget[yf.Label+"\x00"+imp.PackagePath] = dep
			}
		}

		lp, bErr := buildLayPkg(effectivePkgName, parsedLams, parsedLays, false)
		if bErr != nil {
			visiting[pkgKey] = false
			return nil, bErr
		}
		visiting[pkgKey] = false
		pkgsByKey[pkgKey] = lp
		pkgOrder = append(pkgOrder, lp)
		return lp, nil
	}

	for _, lf := range rootLamFiles {
		for _, imp := range lf.Imports {
			dep, err := loadDepPkg(imp.PackagePath, lf.Label, true, imp.Line, imp.Col)
			if err != nil {
				return nil, err
			}
			resolvedImpTarget[lf.Label+"\x00"+imp.PackagePath] = dep
		}
	}
	for _, yf := range rootLayFiles {
		for _, imp := range yf.Imports {
			dep, err := loadDepPkg(imp.PackagePath, yf.Label, false, imp.Line, imp.Col)
			if err != nil {
				return nil, err
			}
			resolvedImpTarget[yf.Label+"\x00"+imp.PackagePath] = dep
		}
	}

	rootPkg, err := buildLayPkg(rootPkgName, rootLamFiles, rootLayFiles, true)
	if err != nil {
		return nil, err
	}
	visiting[rootKey] = false
	allPkgs := append(append([]*scalaLayPkg(nil), pkgOrder...), rootPkg)

	// Step A: Resolve all `.lam` halves strictly against `.lam`-only package views (enforcing §2.3 rule 1:
	// `.lam` never sees `.lay` shapes, `.lay` vals, or `.lay` defs!).
	if err := resolveLamHalvesStrictly(allPkgs, resolvedImpTarget); err != nil {
		return nil, err
	}

	// Step B: Run Pass-0 + Pass-1 static typechecking & monomorphization on all `.lay` declarations!
	corpus, err := checkAndMonomorphizeScalaLay(allPkgs, rootPkg, resolvedImpTarget)
	if err != nil {
		return nil, err
	}

	var srcEntries []SourceFileEntry
	for _, lp := range allPkgs {
		for _, lf := range lp.lamFiles {
			srcEntries = append(srcEntries, SourceFileEntry{
				Key:    BuildSourceFileKey(lp.pkgName, lf.Label, ".lam"),
				SHA256: ComputeSourceSHA256Hex(lf.Source),
			})
		}
		for _, yf := range lp.layFiles {
			srcEntries = append(srcEntries, SourceFileEntry{
				Key:    BuildSourceFileKey(lp.pkgName, yf.Label, ".lay"),
				SHA256: ComputeSourceSHA256Hex(yf.Source),
			})
		}
	}
	corpus.SourceFiles = NormalizeSourceFiles(srcEntries)

	if err := corpus.ValidateAndSortDAG(); err != nil {
		return nil, err
	}

	if !cfg.KeepAllDecls && len(pkgOrder) > 0 {
		treeShakeImported(corpus, cfg.ExtraRoots, false)
	}
	return corpus, nil
}

// resolveLamHalvesStrictly projects each `scalaLayPkg` down to its `.lam`-only view (`scalaLoadedPkg`)
// and runs `.lam` scope resolution, constant collision disambiguation, and `.lam` extension coherence checks.
func resolveLamHalvesStrictly(allPkgs []*scalaLayPkg, resolvedImpTarget map[string]*scalaLayPkg) error {
	lamProj := make(map[*scalaLayPkg]*scalaLoadedPkg, len(allPkgs))
	var lamList []*scalaLoadedPkg
	for _, lp := range allPkgs {
		proj := &scalaLoadedPkg{
			pkgName: lp.pkgName,
			modName: lp.modName,
			isRoot:  lp.isRoot,
			files:   lp.lamFiles,
			shapes:  lp.lamShapes,
			consts:  lp.lamConsts,
			defs:    lp.lamDefs,
			exts:    lp.lamExts,
		}
		lamProj[lp] = proj
		lamList = append(lamList, proj)
	}

	lamImpTarget := make(map[string]*scalaLoadedPkg, len(resolvedImpTarget))
	for k, v := range resolvedImpTarget {
		lamImpTarget[k] = lamProj[v]
	}

	// Disambiguate colliding `.lam` / `.lay` `val` constant names across distinct packages internally (`pkg_Const`).
	constOwnerCount := map[string]int{}
	for _, fullLP := range allPkgs {
		seenInPkg := map[string]bool{}
		for origName := range fullLP.lamConsts {
			seenInPkg[origName] = true
		}
		for origName := range fullLP.layConsts {
			seenInPkg[origName] = true
		}
		for origName := range seenInPkg {
			constOwnerCount[origName]++
		}
	}
	for _, lp := range lamList {
		if lp.isRoot {
			continue
		}
		for origName, cd := range lp.consts {
			if constOwnerCount[origName] > 1 {
				cd.Name = lp.modName + "_" + origName
			}
		}
	}

	verifiedQualRecv := map[*MethodDecl]bool{}
	for _, lp := range lamList {
		for _, rf := range lp.files {
			fileAliases := map[string]*scalaLoadedPkg{}
			for _, imp := range rf.Imports {
				if imp.Kind == scalaImportAlias {
					fileAliases[imp.Alias] = lamImpTarget[rf.Label+"\x00"+imp.PackagePath]
				}
			}
			for i := range rf.Methods {
				md := &rf.Methods[i]
				if md.IsInstance && strings.Contains(md.Receiver, ".") {
					oldKey := md.Key()
					parts := strings.SplitN(md.Receiver, ".", 2)
					alPkg, ok := fileAliases[parts[0]]
					if !ok {
						return fmt.Errorf("in %s: unknown package alias %q in extension receiver %q", rf.Label, parts[0], md.Receiver)
					}
					if _, hasSh := alPkg.shapes[parts[1]]; !hasSh {
						return fmt.Errorf("in %s: package %s has no .lam case class %q", rf.Label, alPkg.pkgName, parts[1])
					}
					delete(lp.exts, oldKey)
					md.Receiver = parts[1]
					verifiedQualRecv[md] = true
					newKey := md.Key()
					if _, dup := lp.exts[newKey]; dup {
						return fmt.Errorf("in %s: duplicate extension method '%s.%s'", rf.Label, md.Receiver, md.Selector)
					}
					lp.exts[newKey] = *md
				}
			}
		}
	}

	shapeOwner := map[string]string{}
	extOwner := map[string]string{}
	var allInstMethods []MethodDecl
	for _, lp := range lamList {
		for sName := range lp.shapes {
			if prev, dup := shapeOwner[sName]; dup {
				return fmt.Errorf("duplicate case class %q across packages (%s and %s)", sName, prev, lp.pkgName)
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
					return fmt.Errorf("conflicting extension/instance method '%s.%s' across packages (%s and %s); (ReceiverType, methodName) must be unique across transitive imports",
						md.Receiver, md.Selector, prev, lp.pkgName)
				}
				extOwner[k] = lp.pkgName
				allInstMethods = append(allInstMethods, md)
			}
		}
	}

	instBySelector := map[string][]MethodDecl{}
	for _, md := range allInstMethods {
		instBySelector[md.Selector] = append(instBySelector[md.Selector], md)
	}

	for _, lp := range lamList {
		for _, rf := range lp.files {
			scope, err := buildScalaFileScope(lp, rf, lamImpTarget)
			if err != nil {
				return err
			}
			for i := range rf.Methods {
				md := &rf.Methods[i]
				if md.IsInstance && !BuiltinCapitalizedNames[md.Receiver] && !verifiedQualRecv[md] {
					if _, ok := scope.lookupShape(md.Receiver); !ok {
						return fmt.Errorf("in %s: unknown .lam case class %q in extension receiver (stratification: .lam cannot extend .lay-only types)", rf.Label, md.Receiver)
					}
				}
			}
			for i := range rf.Consts {
				if err := scope.resolveExpr(&rf.Consts[i].Value, instBySelector); err != nil {
					return fmt.Errorf("in %s (val %s): %w", rf.Label, rf.Consts[i].Name, err)
				}
			}
			for i := range rf.Methods {
				if err := scope.resolveBody(&rf.Methods[i].Body, instBySelector); err != nil {
					return fmt.Errorf("in %s (def %s): %w", rf.Label, rf.Methods[i].Selector, err)
				}
				if rf.Methods[i].IsInstance {
					lp.exts[rf.Methods[i].Key()] = rf.Methods[i]
				} else {
					lp.defs[rf.Methods[i].Selector] = rf.Methods[i]
				}
			}
		}
	}
	return nil
}
