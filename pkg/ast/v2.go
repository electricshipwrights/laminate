package ast

// V2UnitScale is the exact integer denominator for Laminate static costs:
// 20 units = 1.00, 1 unit = 0.05.
const V2UnitScale = 20

func UnitsToScore(units int) float64 {
	return float64(units) / float64(V2UnitScale)
}

func removedLegacyRoutingSigil(sym string) (string, bool) {
	switch sym {
	case "dup":
		return "^", true
	case "drop":
		return "_", true
	case "swap":
		return "~", true
	case "dip":
		return `\`, true
	case "pair":
		return ",", true
	case "unpair":
		return ".", true
	case "curry":
		return "'", true
	}
	return "", false
}

// IsRoutingSigil returns true iff sym is one of the 7 compile-time SymVal routing sigils.
func IsRoutingSigil(sym string) bool {
	switch sym {
	case "^", "_", "~", `\`, ",", ".", "'":
		return true
	}
	return false
}

// IsSigilChar returns true iff b is in the routing sigil alphabet S = { '^', '_', '~', '\', ',', '.', '\” }.
func IsSigilChar(b byte) bool {
	switch b {
	case '^', '_', '~', '\\', ',', '.', '\'':
		return true
	}
	return false
}

// IsSigilAndDigitOnly returns true iff name consists solely of characters in S U D
// with at least one character in S and 0 ASCII letters.
func IsSigilAndDigitOnly(name string) bool {
	if len(name) == 0 {
		return false
	}
	hasSigil := false
	for i := 0; i < len(name); i++ {
		b := name[i]
		if IsSigilChar(b) {
			hasSigil = true
		} else if b < '0' || b > '9' {
			return false
		}
	}
	return hasSigil
}

// IsValidPlumbingWordName returns true iff name is a legal user-defined pure-plumbing sigil+digit word name.
func IsValidPlumbingWordName(name string) bool {
	return IsSigilAndDigitOnly(name) && !IsAmbiguousLeadingDot(name) && !IsPrimitive(name)
}

// HasASCIILetter returns true iff name contains at least one ASCII letter ('a'-'z' or 'A'-'Z').
func HasASCIILetter(name string) bool {
	for i := 0; i < len(name); i++ {
		b := name[i]
		if (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') {
			return true
		}
	}
	return false
}

// ClassifyPlumbingWords inductively classifies every dictionary word in c as pure-plumbing (true)
// or compute-bearing (false) over the dictionary DAG.
func (c *Corpus) ClassifyPlumbingWords() map[string]bool {
	dictMap := make(map[string]WordDef, len(c.Dict))
	for _, w := range c.Dict {
		dictMap[w.Name] = w
	}
	state := make(map[string]int, len(c.Dict)) // 0=unvisited, 1=visiting, 2=done
	res := make(map[string]bool, len(c.Dict))

	var checkWord func(name string) bool
	var checkSeq func(ns []Node) bool
	checkSeq = func(ns []Node) bool {
		for _, n := range ns {
			if n.IsQuot {
				if !checkSeq(n.Items) {
					return false
				}
				continue
			}
			if n.Atom != AtomSym {
				return false
			}
			if _, isDef := dictMap[n.Sym]; isDef {
				if !checkWord(n.Sym) {
					return false
				}
				continue
			}
			if !IsRoutingSigil(n.Sym) {
				return false
			}
		}
		return true
	}
	checkWord = func(name string) bool {
		if state[name] == 2 {
			return res[name]
		}
		if state[name] == 1 {
			return false
		}
		state[name] = 1
		ans := checkSeq(dictMap[name].Body)
		state[name] = 2
		res[name] = ans
		return ans
	}

	for _, w := range c.Dict {
		checkWord(w.Name)
	}
	return res
}

// PrimCostUnits returns (computeUnits, plumbingUnits) for a base primitive token.
func PrimCostUnits(sym string) (int, int) {
	if IsRoutingSigil(sym) {
		return 0, 1
	}
	switch sym {
	case "/", "%", "sqrt", "exp", "sin", "cos":
		return 60, 0
	case "map", "zip", "reduce", "scan", "branch":
		return 30, 0
	default:
		// Standard compute primitives (+ - * = < > not and or select rotate shift3d slice at length iota i)
		return 20, 0
	}
}

// NodeCostUnits returns (computeUnits, plumbingUnits) for a single AST node.
func NodeCostUnits(n Node, plumbWords map[string]bool) (int, int) {
	if n.IsQuot {
		cU, pU := SeqCostUnits(n.Items, plumbWords)
		return cU, pU + 2 // '[' and ']' each cost 1 unit (0.05)
	}
	if n.Atom != AtomSym {
		return 20, 0
	}
	if isPlumb, isDict := plumbWords[n.Sym]; isDict {
		if isPlumb {
			return 0, 1
		}
		return 20, 0
	}
	return PrimCostUnits(n.Sym)
}

// SeqCostUnits returns (computeUnits, plumbingUnits) for a slice of AST nodes.
func SeqCostUnits(ns []Node, plumbWords map[string]bool) (int, int) {
	cSum, pSum := 0, 0
	for _, n := range ns {
		cU, pU := NodeCostUnits(n, plumbWords)
		cSum += cU
		pSum += pU
	}
	return cSum, pSum
}

// CorpusLedger holds the exact two-tier static cost breakdown in twentieth-units (20 units = 1.00).
type CorpusLedger struct {
	DictCompUnits   int
	DictPlumbUnits  int
	EntryCompUnits  int
	EntryPlumbUnits int
	ComputeUnits    int
	PlumbingUnits   int
	StaticUnits     int
	PlumbWords      int
	CompWords       int
	EntryUnitsByID  map[string]int
}

func (l CorpusLedger) DictUnits() int     { return l.DictCompUnits + l.DictPlumbUnits }
func (l CorpusLedger) EntryUnits() int    { return l.EntryCompUnits + l.EntryPlumbUnits }
func (l CorpusLedger) LDict() float64     { return UnitsToScore(l.DictUnits()) }
func (l CorpusLedger) LEntry() float64    { return UnitsToScore(l.EntryUnits()) }
func (l CorpusLedger) LCompute() float64  { return UnitsToScore(l.ComputeUnits) }
func (l CorpusLedger) LPlumbing() float64 { return UnitsToScore(l.PlumbingUnits) }
func (l CorpusLedger) LStatic() float64   { return UnitsToScore(l.StaticUnits) }

// ComputeLedger computes the exact two-tier static cost ledger of c.
func (c *Corpus) ComputeLedger() CorpusLedger {
	plumbMap := c.ClassifyPlumbingWords()
	led := CorpusLedger{
		EntryUnitsByID: make(map[string]int, len(c.Solutions)),
	}
	for _, w := range c.Dict {
		cU, pU := SeqCostUnits(w.Body, plumbMap)
		if plumbMap[w.Name] {
			led.PlumbWords++
			pU += 3 // +0.15 pure-plumbing word framing
		} else {
			led.CompWords++
			cU += 40 // +2.00 compute word framing
		}
		led.DictCompUnits += cU
		led.DictPlumbUnits += pU
	}
	for _, s := range c.Solutions {
		cU, pU := SeqCostUnits(s.Body, plumbMap)
		cU += 20 // +1.00 entrypoint framing
		led.EntryCompUnits += cU
		led.EntryPlumbUnits += pU
		led.EntryUnitsByID[s.ProblemID] = cU + pU
	}
	led.ComputeUnits = led.DictCompUnits + led.EntryCompUnits
	led.PlumbingUnits = led.DictPlumbUnits + led.EntryPlumbUnits
	led.StaticUnits = led.ComputeUnits + led.PlumbingUnits
	return led
}

// WordStat summarizes a defined word's classification, usage, and static definition cost.
type WordStat struct {
	Name         string
	IsPlumbing   bool
	Tag          string // "[plumb]" or "[comp]"
	Body         string
	Uses         int
	DefCostUnits int
}

func (w WordStat) DefCost() float64 { return UnitsToScore(w.DefCostUnits) }

// ComputeWordStats returns per-word classification ([plumb] vs [comp]), reference count, and definition cost.
func ComputeWordStats(c *Corpus) []WordStat {
	refs := CountAllSymRefs(c)
	plumbMap := c.ClassifyPlumbingWords()
	stats := make([]WordStat, 0, len(c.Dict))
	for _, w := range c.Dict {
		isPlumb := plumbMap[w.Name]
		tag := "[comp]"
		frameU := 40
		if isPlumb {
			tag = "[plumb]"
			frameU = 3
		}
		cU, pU := SeqCostUnits(w.Body, plumbMap)
		stats = append(stats, WordStat{
			Name:         w.Name,
			IsPlumbing:   isPlumb,
			Tag:          tag,
			Body:         FormatSeq(w.Body),
			Uses:         refs[w.Name],
			DefCostUnits: cU + pU + frameU,
		})
	}
	return stats
}
