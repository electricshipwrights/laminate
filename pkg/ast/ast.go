package ast

import (
	"fmt"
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
type WordDef struct {
	Name string
	Body []Node
}

func (w WordDef) Clone() WordDef {
	return WordDef{Name: w.Name, Body: CloneNodes(w.Body)}
}

// Solution is a problem entrypoint `@ProblemID Body... ;`.
type Solution struct {
	ProblemID string
	Body      []Node
}

func (s Solution) Clone() Solution {
	return Solution{ProblemID: s.ProblemID, Body: CloneNodes(s.Body)}
}

// Corpus holds the acyclic dictionary and all entrypoint definitions.
type Corpus struct {
	Dict      []WordDef
	Solutions []Solution
}

func (c *Corpus) Clone() *Corpus {
	out := &Corpus{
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

// ParseCorpus parses a `.lam` corpus file containing `: word body... ;` definitions
// and `@problem_id body... ;` entrypoints, validating acyclic DAG and sigil naming rules.
func ParseCorpus(src string) (*Corpus, error) {
	toks, err := Tokenize(src)
	if err != nil {
		return nil, err
	}
	c := &Corpus{}
	seenWords := make(map[string]bool)
	seenProbs := make(map[string]bool)
	pos := 0
	for pos < len(toks) {
		tok := toks[pos]
		if tok == ":" {
			if pos+1 >= len(toks) {
				return nil, fmt.Errorf("expected word name after ':'")
			}
			name := toks[pos+1]
			if name == ":" || name == ";" || name == "[" || name == "]" || strings.HasPrefix(name, "@") || strings.HasPrefix(name, "\"") {
				return nil, fmt.Errorf("invalid word name %q", name)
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
			c.Dict = append(c.Dict, WordDef{Name: name, Body: body})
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
			c.Solutions = append(c.Solutions, Solution{ProblemID: probID, Body: body})
			pos = next
			continue
		}
		return nil, fmt.Errorf("unexpected top-level token %q (expected ': name ... ;' or '@problem_id ... ;')", tok)
	}
	if err := c.ValidateAndSortDAG(); err != nil {
		return nil, err
	}
	return c, nil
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
