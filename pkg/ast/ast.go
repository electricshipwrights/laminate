package ast

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

// PrimitiveInfo documents a base primitive for CLI inspection and validation.
type PrimitiveInfo struct {
	Name     string
	Category string
	Effect   string
	Desc     string
}

var (
	BasePrimitives []PrimitiveInfo
	primitiveSet   = map[string]bool{}
)

// SetActivePrimitives configures the primitive vocabulary recognized by the parser and DAG validator.
func SetActivePrimitives(prims []PrimitiveInfo) {
	BasePrimitives = prims
	m := make(map[string]bool, len(prims))
	for _, p := range prims {
		m[p.Name] = true
	}
	primitiveSet = m
}

func IsPrimitive(name string) bool {
	return primitiveSet[name]
}

// AtomKind classifies atomic AST nodes.
type AtomKind int

const (
	AtomSym AtomKind = iota
	AtomInt
	AtomFloat
	AtomBool
	AtomStr
)

// Node represents a single AST element in a sequence: either an atomic token
// or a bracketed quotation [ ... ].
type Node struct {
	IsQuot bool
	Atom   AtomKind
	Sym    string
	Int    int64
	Float  float64
	Bool   bool
	Str    string
	Items  []Node
}

func SymNode(s string) Node    { return Node{Atom: AtomSym, Sym: s} }
func IntNode(n int64) Node     { return Node{Atom: AtomInt, Int: n} }
func FloatNode(f float64) Node { return Node{Atom: AtomFloat, Float: f} }
func BoolNode(b bool) Node     { return Node{Atom: AtomBool, Bool: b} }
func StrNode(s string) Node    { return Node{Atom: AtomStr, Str: s} }
func QuotNode(ns []Node) Node {
	return Node{IsQuot: true, Items: CloneNodes(ns)}
}

func (n Node) Clone() Node {
	if !n.IsQuot {
		return n
	}
	return Node{IsQuot: true, Items: CloneNodes(n.Items)}
}

func CloneNodes(ns []Node) []Node {
	cp := make([]Node, len(ns))
	for i := range ns {
		cp[i] = ns[i].Clone()
	}
	return cp
}

// FormatNode prints a single AST node back to Laminate source syntax.
func FormatNode(n Node) string {
	if !n.IsQuot {
		switch n.Atom {
		case AtomSym:
			return n.Sym
		case AtomInt:
			return strconv.FormatInt(n.Int, 10)
		case AtomFloat:
			s := strconv.FormatFloat(n.Float, 'g', -1, 64)
			if !strings.ContainsAny(s, ".eE") {
				s += ".0"
			}
			return s
		case AtomBool:
			if n.Bool {
				return "true"
			}
			return "false"
		case AtomStr:
			return strconv.Quote(n.Str)
		}
	}
	if len(n.Items) == 0 {
		return "[ ]"
	}
	return "[ " + FormatSeq(n.Items) + " ]"
}

func FormatSeq(ns []Node) string {
	parts := make([]string, len(ns))
	for i, n := range ns {
		parts[i] = FormatNode(n)
	}
	return strings.Join(parts, " ")
}

// WordDef is a dictionary entry `: Name Body... ;`.
// ImportedFrom is empty for words defined in the root corpus and set to the canonical
// module file path for words brought in via `import "..." ;`.
type WordDef struct {
	Name         string
	Body         []Node
	ImportedFrom string
}

func (w WordDef) Clone() WordDef {
	return WordDef{Name: w.Name, Body: CloneNodes(w.Body), ImportedFrom: w.ImportedFrom}
}

// Solution is a problem entrypoint `@ProblemID Body... ;`.
type Solution struct {
	ProblemID string
	Body      []Node
}

func (s Solution) Clone() Solution {
	return Solution{ProblemID: s.ProblemID, Body: CloneNodes(s.Body)}
}

// Corpus holds optional top-level import paths, the acyclic dictionary, and all entrypoint definitions.
type Corpus struct {
	Imports   []string
	Dict      []WordDef
	Solutions []Solution
}

func (c *Corpus) Clone() *Corpus {
	out := &Corpus{
		Imports:   append([]string(nil), c.Imports...),
		Dict:      make([]WordDef, len(c.Dict)),
		Solutions: make([]Solution, len(c.Solutions)),
	}
	for i := range c.Dict {
		out.Dict[i] = c.Dict[i].Clone()
	}
	for i := range c.Solutions {
		out.Solutions[i] = c.Solutions[i].Clone()
	}
	return out
}

func (c *Corpus) DictMap() map[string]WordDef {
	m := make(map[string]WordDef, len(c.Dict))
	for _, w := range c.Dict {
		m[w.Name] = w
	}
	return m
}

func (c *Corpus) SolutionMap() map[string]Solution {
	m := make(map[string]Solution, len(c.Solutions))
	for _, s := range c.Solutions {
		m[s.ProblemID] = s
	}
	return m
}

// Tokenize splits Laminate source code into raw string tokens (stripping '#' line comments).
func Tokenize(src string) ([]string, error) {
	var tokens []string
	i := 0
	n := len(src)
	for i < n {
		ch := rune(src[i])
		if unicode.IsSpace(ch) {
			i++
			continue
		}
		if src[i] == '#' {
			for i < n && src[i] != '\n' {
				i++
			}
			continue
		}
		if src[i] == '[' || src[i] == ']' || src[i] == ':' || src[i] == ';' {
			tokens = append(tokens, src[i:i+1])
			i++
			continue
		}
		if src[i] == '"' {
			start := i
			i++
			for i < n && src[i] != '"' {
				if src[i] == '\\' {
					i++
					if i >= n {
						return nil, fmt.Errorf("unterminated string escape")
					}
				}
				i++
			}
			if i >= n {
				return nil, fmt.Errorf("unterminated string literal")
			}
			i++
			tokens = append(tokens, src[start:i])
			continue
		}
		start := i
		for i < n {
			c := src[i]
			if unicode.IsSpace(rune(c)) || c == '#' || c == '[' || c == ']' || c == ':' || c == ';' || c == '"' {
				break
			}
			i++
		}
		tokens = append(tokens, src[start:i])
	}
	return tokens, nil
}

func parseAtom(tok string) (Node, error) {
	if strings.HasPrefix(tok, "\"") {
		unq, err := strconv.Unquote(tok)
		if err != nil {
			return Node{}, fmt.Errorf("invalid string literal %s: %w", tok, err)
		}
		return StrNode(unq), nil
	}
	if IsAmbiguousLeadingDot(tok) {
		digits := tok[1:]
		return Node{}, fmt.Errorf("ambiguous leading-dot token %q: write \"0.%s\" for float literal, or \"..\" / \"._%s\" for tuple plumbing", tok, digits, digits)
	}
	if tok == "true" {
		return BoolNode(true), nil
	}
	if tok == "false" {
		return BoolNode(false), nil
	}
	if v, err := strconv.ParseInt(tok, 10, 64); err == nil {
		return IntNode(v), nil
	}
	if isFloatLiteralToken(tok) {
		if f, err := strconv.ParseFloat(tok, 64); err == nil {
			return FloatNode(f), nil
		}
	}
	return SymNode(tok), nil
}

// IsAmbiguousLeadingDot matches `^\.[0-9]+$` (e.g. `.3`, `.25`), rejected to prevent
// confusion between leading-dot float literals (`0.3`) and tuple-unpair sigil words (`..`, `._3`).
func IsAmbiguousLeadingDot(tok string) bool {
	if len(tok) < 2 || tok[0] != '.' {
		return false
	}
	for i := 1; i < len(tok); i++ {
		if tok[i] < '0' || tok[i] > '9' {
			return false
		}
	}
	return true
}

func isFloatLiteralToken(tok string) bool {
	if len(tok) == 0 || strings.ContainsRune(tok, '_') {
		return false
	}
	lower := strings.ToLower(tok)
	if strings.Contains(lower, "nan") || strings.Contains(lower, "inf") || strings.Contains(lower, "0x") {
		return false
	}
	if !strings.ContainsAny(tok, ".eE") {
		return false
	}
	startsWithDigit := unicode.IsDigit(rune(tok[0])) ||
		(len(tok) > 1 && (tok[0] == '-' || tok[0] == '+') && unicode.IsDigit(rune(tok[1])))
	if !startsWithDigit {
		return false
	}
	_, err := strconv.ParseFloat(tok, 64)
	return err == nil
}

// ParseSeq parses a standalone sequence of Laminate tokens.
func ParseSeq(src string) ([]Node, error) {
	toks, err := Tokenize(src)
	if err != nil {
		return nil, err
	}
	nodes, next, err := parseItems(toks, 0, "")
	if err != nil {
		return nil, err
	}
	if next != len(toks) {
		return nil, fmt.Errorf("unexpected token %q", toks[next])
	}
	return nodes, nil
}

func parseItems(toks []string, pos int, stopTok string) ([]Node, int, error) {
	var out []Node
	for pos < len(toks) {
		tok := toks[pos]
		if stopTok != "" && tok == stopTok {
			return out, pos + 1, nil
		}
		if tok == "]" || tok == ";" || tok == ":" {
			return nil, pos, fmt.Errorf("unexpected token %q", tok)
		}
		if tok == "[" {
			inner, next, err := parseItems(toks, pos+1, "]")
			if err != nil {
				return nil, next, err
			}
			out = append(out, Node{IsQuot: true, Items: inner})
			pos = next
			continue
		}
		atom, err := parseAtom(tok)
		if err != nil {
			return nil, pos, err
		}
		out = append(out, atom)
		pos++
	}
	if stopTok != "" {
		return nil, pos, fmt.Errorf("expected closing %q before end of input", stopTok)
	}
	return out, pos, nil
}

type rawCorpusDecls struct {
	Imports   []string
	Dict      []WordDef
	Solutions []Solution
}

func parseCorpusDecls(src string) (*rawCorpusDecls, error) {
	toks, err := Tokenize(src)
	if err != nil {
		return nil, err
	}
	raw := &rawCorpusDecls{}
	seenWords := make(map[string]bool)
	seenProbs := make(map[string]bool)
	pos := 0
	for pos < len(toks) {
		tok := toks[pos]
		if tok == "import" {
			if pos+1 >= len(toks) {
				return nil, fmt.Errorf("expected quoted string path after 'import'")
			}
			pathTok := toks[pos+1]
			if !strings.HasPrefix(pathTok, "\"") {
				return nil, fmt.Errorf("expected quoted string path after 'import', got %q", pathTok)
			}
			impPath, err := strconv.Unquote(pathTok)
			if err != nil {
				return nil, fmt.Errorf("invalid import path %s: %w", pathTok, err)
			}
			if strings.TrimSpace(impPath) == "" {
				return nil, fmt.Errorf("import path cannot be empty")
			}
			if pos+2 >= len(toks) || toks[pos+2] != ";" {
				return nil, fmt.Errorf("expected ';' after import %s", pathTok)
			}
			raw.Imports = append(raw.Imports, impPath)
			pos += 3
			continue
		}
		if tok == ":" {
			if pos+1 >= len(toks) {
				return nil, fmt.Errorf("expected word name after ':'")
			}
			name := toks[pos+1]
			if name == ":" || name == ";" || name == "[" || name == "]" || strings.HasPrefix(name, "@") || strings.HasPrefix(name, "\"") {
				return nil, fmt.Errorf("invalid word name %q", name)
			}
			if name == "import" {
				return nil, fmt.Errorf("cannot redefine reserved keyword %q", name)
			}
			if IsAmbiguousLeadingDot(name) {
				digits := name[1:]
				return nil, fmt.Errorf("ambiguous leading-dot token %q: write \"0.%s\" for float literal, or \"..\" / \"._%s\" for tuple plumbing", name, digits, digits)
			}
			if _, err := strconv.ParseInt(name, 10, 64); err == nil || isFloatLiteralToken(name) || name == "true" || name == "false" {
				return nil, fmt.Errorf("word name %q cannot be a literal", name)
			}
			if sig, removed := removedLegacyRoutingSigil(name); removed {
				return nil, fmt.Errorf("legacy routing word name %q is removed (use sigil %q)", name, sig)
			}
			if IsPrimitive(name) {
				return nil, fmt.Errorf("cannot redefine base primitive %q", name)
			}
			if seenWords[name] {
				return nil, fmt.Errorf("duplicate word definition %q", name)
			}
			body, next, err := parseItems(toks, pos+2, ";")
			if err != nil {
				return nil, fmt.Errorf("in definition %q: %w", name, err)
			}
			seenWords[name] = true
			raw.Dict = append(raw.Dict, WordDef{Name: name, Body: body})
			pos = next
			continue
		}
		if strings.HasPrefix(tok, "@") && len(tok) > 1 {
			probID := tok[1:]
			if seenProbs[probID] {
				return nil, fmt.Errorf("duplicate solution for @%s", probID)
			}
			body, next, err := parseItems(toks, pos+1, ";")
			if err != nil {
				return nil, fmt.Errorf("in solution @%s: %w", probID, err)
			}
			seenProbs[probID] = true
			raw.Solutions = append(raw.Solutions, Solution{ProblemID: probID, Body: body})
			pos = next
			continue
		}
		return nil, fmt.Errorf("unexpected top-level token %q (expected 'import \"...\" ;', ': name ... ;', or '@problem_id ... ;')", tok)
	}
	return raw, nil
}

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

// ParseCorpus parses an in-memory `.lam` corpus string containing `: word body... ;` definitions
// and `@problem_id body... ;` entrypoints, validating acyclic DAG and sigil naming rules.
// For corpora containing `import "..." ;` directives, use LoadCorpusFile or ParseCorpusWithDir.
func ParseCorpus(src string) (*Corpus, error) {
	raw, err := parseCorpusDecls(src)
	if err != nil {
		return nil, err
	}
	if len(raw.Imports) > 0 {
		return nil, fmt.Errorf("cannot resolve import %q without a base directory (use LoadCorpusFile or ParseCorpusWithDir)", raw.Imports[0])
	}
	c := &Corpus{Dict: raw.Dict, Solutions: raw.Solutions}
	if err := c.ValidateAndSortDAG(); err != nil {
		return nil, err
	}
	return c, nil
}

// LoadCorpusFile reads and parses a `.lam` corpus from disk, recursively resolving `import "..." ;`
// directives relative to each importing file's directory with diamond deduplication, cycle detection,
// and dead-word pruning of unused imported definitions.
func LoadCorpusFile(path string) (*Corpus, error) {
	return LoadCorpusFileWithRoots(path)
}

// LoadCorpusFileWithRoots behaves like LoadCorpusFile while additionally retaining any imported words
// named in extraRoots (and their transitive dependencies) during dead-word tree-shaking.
func LoadCorpusFileWithRoots(path string, extraRoots ...string) (*Corpus, error) {
	canon, err := canonicalModulePath(path)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(canon)
	if err != nil {
		return nil, err
	}
	return parseCorpusWithDir(string(data), filepath.Dir(canon), canon, extraRoots)
}

// ParseCorpusWithDir parses `src` while resolving relative `import "..." ;` directives against `baseDir`.
func ParseCorpusWithDir(src string, baseDir string, extraRoots ...string) (*Corpus, error) {
	absDir, err := filepath.Abs(baseDir)
	if err != nil {
		return nil, err
	}
	if resolved, err := filepath.EvalSymlinks(absDir); err == nil {
		absDir = resolved
	}
	return parseCorpusWithDir(src, filepath.Clean(absDir), "", extraRoots)
}

func parseCorpusWithDir(src, baseDir, selfCanon string, extraRoots []string) (*Corpus, error) {
	rootRaw, err := parseCorpusDecls(src)
	if err != nil {
		return nil, err
	}
	if len(rootRaw.Imports) == 0 {
		c := &Corpus{Dict: rootRaw.Dict, Solutions: rootRaw.Solutions}
		if err := c.ValidateAndSortDAG(); err != nil {
			return nil, err
		}
		return c, nil
	}

	visiting := make(map[string]bool)
	if selfCanon != "" {
		visiting[selfCanon] = true
	}
	loaded := make(map[string]bool)
	localWords := make(map[string][]WordDef)
	transDeps := make(map[string][]string)

	var loadModule func(modPath string) (string, error)
	loadModule = func(modPath string) (string, error) {
		canon, err := canonicalModulePath(modPath)
		if err != nil {
			return "", err
		}
		if visiting[canon] {
			return "", fmt.Errorf("cyclic import involving %q", modPath)
		}
		if loaded[canon] {
			return canon, nil
		}
		visiting[canon] = true
		data, err := os.ReadFile(canon)
		if err != nil {
			visiting[canon] = false
			return "", fmt.Errorf("import %q: %w", modPath, err)
		}
		modRaw, err := parseCorpusDecls(string(data))
		if err != nil {
			visiting[canon] = false
			return "", fmt.Errorf("in %s: %w", modPath, err)
		}

		seenDep := make(map[string]bool)
		var deps []string
		modDir := filepath.Dir(canon)
		for _, imp := range modRaw.Imports {
			depTarget := imp
			if !filepath.IsAbs(depTarget) {
				depTarget = filepath.Join(modDir, imp)
			}
			depCanon, err := loadModule(depTarget)
			if err != nil {
				visiting[canon] = false
				return "", err
			}
			for _, td := range transDeps[depCanon] {
				if !seenDep[td] {
					seenDep[td] = true
					deps = append(deps, td)
				}
			}
			if !seenDep[depCanon] {
				seenDep[depCanon] = true
				deps = append(deps, depCanon)
			}
		}

		modImported := make(map[string]WordDef)
		var modDict []WordDef
		for _, d := range deps {
			for _, w := range localWords[d] {
				if prev, dup := modImported[w.Name]; dup {
					visiting[canon] = false
					return "", fmt.Errorf("in %s: duplicate imported word %q (defined in both %s and %s)",
						modPath, w.Name, prev.ImportedFrom, w.ImportedFrom)
				}
				modImported[w.Name] = w
				modDict = append(modDict, w.Clone())
			}
		}
		taggedLocal := make([]WordDef, len(modRaw.Dict))
		for i, w := range modRaw.Dict {
			if prev, dup := modImported[w.Name]; dup {
				visiting[canon] = false
				return "", fmt.Errorf("in %s: duplicate word definition %q (already imported from %s)",
					modPath, w.Name, prev.ImportedFrom)
			}
			tw := w.Clone()
			tw.ImportedFrom = canon
			taggedLocal[i] = tw
			modDict = append(modDict, tw)
		}
		modCheck := &Corpus{Dict: modDict, Solutions: modRaw.Solutions}
		if err := modCheck.ValidateAndSortDAG(); err != nil {
			visiting[canon] = false
			return "", fmt.Errorf("in %s: %w", modPath, err)
		}

		localWords[canon] = taggedLocal
		transDeps[canon] = deps
		visiting[canon] = false
		loaded[canon] = true
		return canon, nil
	}

	seenRootDep := make(map[string]bool)
	var rootDeps []string
	for _, imp := range rootRaw.Imports {
		depTarget := imp
		if !filepath.IsAbs(depTarget) {
			depTarget = filepath.Join(baseDir, imp)
		}
		depCanon, err := loadModule(depTarget)
		if err != nil {
			return nil, err
		}
		for _, td := range transDeps[depCanon] {
			if !seenRootDep[td] {
				seenRootDep[td] = true
				rootDeps = append(rootDeps, td)
			}
		}
		if !seenRootDep[depCanon] {
			seenRootDep[depCanon] = true
			rootDeps = append(rootDeps, depCanon)
		}
	}

	importedMap := make(map[string]WordDef)
	var allDict []WordDef
	for _, d := range rootDeps {
		for _, w := range localWords[d] {
			if prev, dup := importedMap[w.Name]; dup {
				return nil, fmt.Errorf("duplicate imported word %q (defined in both %s and %s)",
					w.Name, prev.ImportedFrom, w.ImportedFrom)
			}
			importedMap[w.Name] = w
			allDict = append(allDict, w.Clone())
		}
	}
	for _, w := range rootRaw.Dict {
		if prev, dup := importedMap[w.Name]; dup {
			return nil, fmt.Errorf("duplicate word definition %q (already imported from %s)",
				w.Name, prev.ImportedFrom)
		}
		allDict = append(allDict, w.Clone())
	}

	full := &Corpus{
		Imports:   append([]string(nil), rootRaw.Imports...),
		Dict:      allDict,
		Solutions: rootRaw.Solutions,
	}
	if err := full.ValidateAndSortDAG(); err != nil {
		return nil, err
	}

	// Tree-shake imported words that are not transitively reachable from root local definitions,
	// root @entrypoints, or explicit extraRoots.
	fullMap := full.DictMap()
	keep := make(map[string]bool)
	var queue []string
	enqueue := func(sym string) {
		if !keep[sym] {
			if _, ok := fullMap[sym]; ok {
				keep[sym] = true
				queue = append(queue, sym)
			}
		}
	}
	for _, w := range rootRaw.Dict {
		enqueue(w.Name)
	}
	for _, s := range rootRaw.Solutions {
		syms := make(map[string]bool)
		CollectSyms(s.Body, syms)
		for sym := range syms {
			enqueue(sym)
		}
	}
	for _, r := range extraRoots {
		if r != "" {
			enqueue(r)
		}
	}
	for len(queue) > 0 {
		curr := queue[0]
		queue = queue[1:]
		syms := make(map[string]bool)
		CollectSyms(fullMap[curr].Body, syms)
		for sym := range syms {
			enqueue(sym)
		}
	}

	pruned := make([]WordDef, 0, len(keep))
	for _, w := range full.Dict {
		if w.ImportedFrom == "" || keep[w.Name] {
			pruned = append(pruned, w)
		}
	}
	full.Dict = pruned
	return full, nil
}

// CollectSyms gathers all symbol references recursively inside a node slice.
func CollectSyms(ns []Node, out map[string]bool) {
	for _, n := range ns {
		if n.IsQuot {
			CollectSyms(n.Items, out)
		} else if n.Atom == AtomSym {
			out[n.Sym] = true
		}
	}
}

func countSymsInSeq(ns []Node, counts map[string]int) {
	for _, n := range ns {
		if n.IsQuot {
			countSymsInSeq(n.Items, counts)
		} else if n.Atom == AtomSym {
			counts[n.Sym]++
		}
	}
}

// CountAllSymRefs counts total occurrences of every symbol across dictionary bodies and entrypoints.
func CountAllSymRefs(c *Corpus) map[string]int {
	counts := make(map[string]int)
	for _, w := range c.Dict {
		countSymsInSeq(w.Body, counts)
	}
	for _, s := range c.Solutions {
		countSymsInSeq(s.Body, counts)
	}
	return counts
}

// ValidateAndSortDAG verifies:
//  1. Every referenced symbol is a base Laminate primitive or defined dictionary word (rejecting removed v1 aliases).
//  2. Dictionary definitions form a strict acyclic DAG, sorted in topological order.
//  3. Bidirectional pure-plumbing naming: pure-plumbing words ([plumb]) MUST use sigils+digits only
//     (0 ASCII letters, >=1 sigil, not ^\.[0-9]+$); compute words ([comp]) MUST contain >=1 ASCII letter.
func (c *Corpus) ValidateAndSortDAG() error {
	dictMap := make(map[string]WordDef, len(c.Dict))
	origOrder := make(map[string]int, len(c.Dict))
	for i, w := range c.Dict {
		if w.Name == "import" {
			return fmt.Errorf("cannot redefine reserved keyword %q", w.Name)
		}
		if IsAmbiguousLeadingDot(w.Name) {
			digits := w.Name[1:]
			return fmt.Errorf("ambiguous leading-dot token %q: write \"0.%s\" for float literal, or \"..\" / \"._%s\" for tuple plumbing", w.Name, digits, digits)
		}
		if sig, removed := removedLegacyRoutingSigil(w.Name); removed {
			return fmt.Errorf("legacy routing word name %q is removed (use sigil %q)", w.Name, sig)
		}
		if IsPrimitive(w.Name) {
			return fmt.Errorf("cannot redefine primitive %q", w.Name)
		}
		if _, dup := dictMap[w.Name]; dup {
			return fmt.Errorf("duplicate definition %q", w.Name)
		}
		dictMap[w.Name] = w
		origOrder[w.Name] = i
	}

	for _, w := range c.Dict {
		syms := make(map[string]bool)
		CollectSyms(w.Body, syms)
		for sym := range syms {
			if sig, removed := removedLegacyRoutingSigil(sym); removed {
				return fmt.Errorf("legacy routing word %q in word %q is removed (use sigil %q)", sym, w.Name, sig)
			}
			if !IsPrimitive(sym) {
				if _, ok := dictMap[sym]; !ok {
					return fmt.Errorf("word %q references unknown word %q", w.Name, sym)
				}
			}
		}
	}
	for _, s := range c.Solutions {
		syms := make(map[string]bool)
		CollectSyms(s.Body, syms)
		for sym := range syms {
			if sig, removed := removedLegacyRoutingSigil(sym); removed {
				return fmt.Errorf("legacy routing word %q in @%s is removed (use sigil %q)", sym, s.ProblemID, sig)
			}
			if !IsPrimitive(sym) {
				if _, ok := dictMap[sym]; !ok {
					return fmt.Errorf("solution @%s references unknown word %q", s.ProblemID, sym)
				}
			}
		}
	}

	const (
		unvisited = 0
		visiting  = 1
		visited   = 2
	)
	state := make(map[string]int, len(c.Dict))
	var sorted []WordDef

	names := make([]string, len(c.Dict))
	for i, w := range c.Dict {
		names[i] = w.Name
	}
	sort.Slice(names, func(i, j int) bool {
		return origOrder[names[i]] < origOrder[names[j]]
	})

	var visit func(name string) error
	visit = func(name string) error {
		switch state[name] {
		case visiting:
			return fmt.Errorf("cyclic word definition involving %q (named recursion is disallowed; use combinators like reduce/scan/map)", name)
		case visited:
			return nil
		}
		state[name] = visiting
		w := dictMap[name]
		syms := make(map[string]bool)
		CollectSyms(w.Body, syms)
		depNames := make([]string, 0, len(syms))
		for sym := range syms {
			if _, isDef := dictMap[sym]; isDef {
				depNames = append(depNames, sym)
			}
		}
		sort.Slice(depNames, func(i, j int) bool {
			return origOrder[depNames[i]] < origOrder[depNames[j]]
		})
		for _, dep := range depNames {
			if err := visit(dep); err != nil {
				return err
			}
		}
		state[name] = visited
		sorted = append(sorted, w)
		return nil
	}

	for _, name := range names {
		if err := visit(name); err != nil {
			return err
		}
	}
	c.Dict = sorted

	plumbMap := c.ClassifyPlumbingWords()
	for _, w := range c.Dict {
		if plumbMap[w.Name] {
			if !IsValidPlumbingWordName(w.Name) {
				return fmt.Errorf("pure-plumbing word %q must use a sigil+digit name (chars in {^ _ ~ \\ , . ' 0-9} with >=1 sigil and 0 letters)", w.Name)
			}
		} else {
			if !HasASCIILetter(w.Name) {
				return fmt.Errorf("compute word %q must contain at least one ASCII letter (a-z, A-Z)", w.Name)
			}
		}
	}
	return nil
}

func inlineSeq(ns []Node, target string, body []Node) []Node {
	var out []Node
	for _, n := range ns {
		if n.IsQuot {
			out = append(out, Node{IsQuot: true, Items: inlineSeq(n.Items, target, body)})
			continue
		}
		if n.Atom == AtomSym && n.Sym == target {
			out = append(out, CloneNodes(body)...)
			continue
		}
		out = append(out, n.Clone())
	}
	return out
}

// InlineWord substitutes a single defined word across all dictionary bodies and solutions.
func InlineWord(c *Corpus, name string) (*Corpus, error) {
	dm := c.DictMap()
	target, ok := dm[name]
	if !ok {
		return nil, fmt.Errorf("word %q not found", name)
	}
	out := &Corpus{
		Dict:      make([]WordDef, 0, len(c.Dict)-1),
		Solutions: make([]Solution, len(c.Solutions)),
	}
	for _, w := range c.Dict {
		if w.Name == name {
			continue
		}
		out.Dict = append(out.Dict, WordDef{
			Name: w.Name,
			Body: inlineSeq(w.Body, name, target.Body),
		})
	}
	for i, s := range c.Solutions {
		out.Solutions[i] = Solution{
			ProblemID: s.ProblemID,
			Body:      inlineSeq(s.Body, name, target.Body),
		}
	}
	return out, nil
}

// ExpandAllToPrimitives inlines all dictionary words in reverse topological order down to base primitives.
func ExpandAllToPrimitives(c *Corpus) (*Corpus, error) {
	curr := c.Clone()
	if err := curr.ValidateAndSortDAG(); err != nil {
		return nil, err
	}
	for len(curr.Dict) > 0 {
		last := curr.Dict[len(curr.Dict)-1].Name
		next, err := InlineWord(curr, last)
		if err != nil {
			return nil, err
		}
		curr = next
	}
	return curr, nil
}

// FormatCorpus formats a Corpus back into canonical `.lam` text.
func FormatCorpus(c *Corpus) string {
	var sb strings.Builder
	sb.WriteString("# === Dictionary ===\n")
	if len(c.Dict) == 0 {
		sb.WriteString("# (empty)\n")
	}
	for _, w := range c.Dict {
		if len(w.Body) == 0 {
			fmt.Fprintf(&sb, ": %s ;\n", w.Name)
		} else {
			fmt.Fprintf(&sb, ": %s %s ;\n", w.Name, FormatSeq(w.Body))
		}
	}
	sb.WriteString("\n# === Solutions ===\n")
	for _, s := range c.Solutions {
		if len(s.Body) == 0 {
			fmt.Fprintf(&sb, "@%s ;\n", s.ProblemID)
		} else {
			fmt.Fprintf(&sb, "@%s %s ;\n", s.ProblemID, FormatSeq(s.Body))
		}
	}
	return sb.String()
}
