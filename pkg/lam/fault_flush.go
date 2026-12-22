package lam

import (
	"fmt"
	"regexp"
	"strings"
)

// faultNode records how a fault variable was built: the OR of `or`, a selection between `t` and `f` on `cond`, or the
// expression `atom`.
type faultNode struct {
	or         []string
	cond, t, f string
	atom       string
}

// metalFaultBatch is how many fault words a Metal stage combines before it writes them out. Measured on an M1 with the
// laminate-physics kernels: at 16 the writes themselves slow URANS by about 15%, and from 48 VOF starts to spill.
const metalFaultBatch = 32

var (
	cLocalDefRe = regexp.MustCompile(`^const (int|bool|float|uint|df64) (\w+) = (.*);$`)
	// Numbers are matched first so that suffixes and exponents are not taken for identifiers.
	cTokenRe            = regexp.MustCompile(`\.?\d[\w.]*(?:[eE][-+]\d+\w*)?|\.?[A-Za-z_]\w*`)
	swiftStagePureTokRe = regexp.MustCompile(`^(_sh|_sd)\d+(_flt|_eflt)?$`)
)

// emitMetalFaultCommit finishes a Metal kernel body whose fault is the OR of `faults`. The reported bits are those of a
// single commit at the end of the body, but that form is slow in large kernels: Apple's compiler then keeps every
// checked value in a register until the end and starts spilling. So this
//
//   - computes repeated pure expressions once;
//   - drops a fault from every selection when it is also reported unconditionally;
//   - writes faults out every `metalFaultBatch` words, next to the values they check.
//
// `readOnly` names the buffers that the kernel does not write.
func (c *compiler) emitMetalFaultCommit(faults []string, readOnly []string) {
	pad := strings.Repeat("    ", c.indent)
	pure := map[string]bool{"_args": true, "_stage_n": true, "gid": true}
	for _, b := range readOnly {
		pure[b] = true
	}
	isPure := func(expr string) bool {
		for _, loc := range cTokenRe.FindAllStringIndex(expr, -1) {
			tok := expr[loc[0]:loc[1]]
			isCall := loc[1] < len(expr) && expr[loc[1]] == '('
			switch {
			case tok[0] == '.' || tok[0] >= '0' && tok[0] <= '9':
			case isCall && !strings.HasPrefix(tok, "atomic_"):
			case pure[tok] || strings.HasPrefix(tok, "LAM_FAULT_") || swiftStagePureTokRe.MatchString(tok):
			case tok == "int" || tok == "uint" || tok == "float" || tok == "long" || tok == "bool" || tok == "true" || tok == "false":
			default:
				return false
			}
		}
		return true
	}
	for _, ln := range c.constLines {
		if m := cLocalDefRe.FindStringSubmatch(strings.TrimSpace(ln)); m != nil {
			pure[m[2]] = true
		}
	}

	// Share repeated pure expressions. Only definitions at the top level of the body are in scope everywhere after.
	renamed := map[string]string{}
	rename := func(s string) string {
		if len(renamed) == 0 {
			return s
		}
		return cTokenRe.ReplaceAllStringFunc(s, func(tok string) string {
			if to, ok := renamed[tok]; ok {
				return to
			}
			return tok
		})
	}
	var lines []string
	defLine := map[string]int{}
	firstWith := map[string]string{}
	for _, ln := range c.lines {
		ln = rename(ln)
		if m := topLevelDef(ln, pad); m != nil {
			if isPure(m[3]) {
				key := m[1] + " " + m[3]
				if prev, ok := firstWith[key]; ok {
					renamed[m[2]] = prev
					continue
				}
				firstWith[key] = m[2]
				pure[m[2]] = true
			}
			defLine[m[2]] = len(lines)
		}
		lines = append(lines, ln)
	}

	// node returns how `name` was built, or false if it must be used as it is.
	node := func(name string) (faultNode, bool) {
		if _, ok := defLine[name]; !ok {
			return faultNode{}, false
		}
		n, ok := c.faultNodes[name]
		if ok && n.atom != "" {
			if a := rename(n.atom); c.isFaultVar(a) {
				return faultNode{or: []string{a}}, true
			}
		}
		return n, ok
	}
	// atomKey identifies equal faults. An expression over mutable state may differ between two definitions.
	atomKey := func(name string) string {
		if n, ok := node(name); ok && n.atom != "" {
			if a := rename(n.atom); isPure(a) {
				return a
			}
		}
		return name
	}

	// Collect what is reported unconditionally, each next to its definition, and the selections.
	end := len(lines)
	at := map[int][]string{}
	always := map[string]bool{}
	visited := map[string]bool{}
	type selection struct {
		name string
		line int
	}
	var selections []selection
	var collect func(name string, line int)
	collect = func(name string, line int) {
		name = rename(name)
		if name == "" || name == "0u" || visited[name] {
			return
		}
		visited[name] = true
		n, ok := node(name)
		if d, isDef := defLine[name]; isDef {
			line = d
		}
		switch {
		case ok && n.or != nil:
			for _, in := range n.or {
				collect(in, line)
			}
		case ok && n.cond != "":
			selections = append(selections, selection{name, line})
		default:
			if key := atomKey(name); !always[key] {
				always[key] = true
				at[line] = append(at[line], name)
			}
		}
	}
	for _, f := range faults {
		collect(f, end)
	}

	// rest returns what `name` reports beyond the unconditional faults ("" if nothing).
	restOf := map[string]string{}
	restDef := map[int]string{}
	var rest func(name string) string
	rest = func(name string) (out string) {
		name = rename(name)
		if name == "" || name == "0u" || always[atomKey(name)] {
			return ""
		}
		if r, ok := restOf[name]; ok {
			return r
		}
		defer func() { restOf[name] = out }()
		n, ok := node(name)
		define := func(expr string) string {
			restDef[defLine[name]] = fmt.Sprintf("%sconst uint %s_r = %s;", pad, name, expr)
			return name + "_r"
		}
		switch {
		case ok && n.or != nil:
			var parts []string
			seen := map[string]bool{}
			for _, in := range n.or {
				if r := rest(in); r != "" && !seen[r] {
					seen[r] = true
					parts = append(parts, r)
				}
			}
			switch len(parts) {
			case 0:
				return ""
			case 1:
				return parts[0]
			}
			return define("(" + strings.Join(parts, ") | (") + ")")
		case ok && n.cond != "":
			t, f := rest(n.t), rest(n.f)
			if t == f {
				return t
			}
			if t == "" {
				t = "0u"
			}
			if f == "" {
				f = "0u"
			}
			return define(fmt.Sprintf("((%s) ? (%s) : (%s))", rename(n.cond), t, f))
		}
		return name
	}
	reported := map[string]bool{}
	for _, s := range selections {
		if r := rest(s.name); r != "" && !reported[r] {
			reported[r] = true
			at[s.line] = append(at[s.line], r)
		}
	}

	var out, batch []string
	flush := func() {
		if len(batch) == 0 {
			return
		}
		word := batch[0]
		if len(batch) > 1 || !c.isFaultVar(word) {
			word = c.fresh("flt")
			out = append(out, fmt.Sprintf("%sconst uint %s = (%s);", pad, word, strings.Join(batch, ") | (")))
		}
		out = append(out,
			fmt.Sprintf("%sif (%s != 0u) {", pad, word),
			fmt.Sprintf("%s    atomic_fetch_or_explicit(fault_bits, %s, memory_order_relaxed);", pad, word),
			pad+"}")
		batch = nil
	}
	for i, ln := range lines {
		out = append(out, ln)
		if d, ok := restDef[i]; ok {
			out = append(out, d)
		}
		batch = append(batch, at[i]...)
		if len(batch) >= metalFaultBatch {
			flush()
		}
	}
	batch = append(batch, at[end]...)
	flush()

	// Drop the fault variables that nothing uses any more.
	used := map[string]bool{}
	kept := len(out)
	for i := len(out) - 1; i >= 0; i-- {
		text := out[i]
		if m := topLevelDef(text, pad); m != nil && c.isFaultVar(strings.TrimSuffix(m[2], "_r")) {
			if !used[m[2]] {
				continue
			}
			text = m[3]
		}
		for _, tok := range cTokenRe.FindAllString(text, -1) {
			used[tok] = true
		}
		kept--
		out[kept] = out[i]
	}
	c.lines = out[kept:]
}

// isFaultVar reports whether `name` was defined by `letFault`.
func (c *compiler) isFaultVar(name string) bool {
	_, ok := c.faultNodes[name]
	return ok
}

// topLevelDef matches `const <type> <name> = <expr>;` at exactly the indentation `pad`.
func topLevelDef(line, pad string) []string {
	if !strings.HasPrefix(line, pad+"const ") {
		return nil
	}
	return cLocalDefRe.FindStringSubmatch(line[len(pad):])
}
