package ast

import "strings"

// V2UnitScale is the exact integer denominator for Laminate static costs (§6):
// 20 units = 1.00, 1 unit = 0.05.
const V2UnitScale = 20

func UnitsToScore(units int) float64 {
	return float64(units) / float64(V2UnitScale)
}

// PrimSelectorCostUnits returns `(computeUnits, plumbingUnits)` for a built-in message selector (§6).
func PrimSelectorCostUnits(selector string) (int, int, bool) {
	switch selector {
	case "/", "%", "sqrt", "exp", "sin", "cos", "ln", "atan2:", "rsqrt":
		return 60, 0, true // 3.00
	case "collect:", "with:collect:", "with:collect2d:", "inject:into:", "scan:into:", "ifTrue:ifFalse:",
		"reduce2dWith:init:into:", "scatterAddFrom:using:", "luSolve:",
		"pcgFrom:tol:maxIters:operator:precond:",
		"bicgstabFrom:tol:maxIters:operator:precond:",
		"convergeTol:maxIters:step:",
		"evolveSteps:checkpoints:step:":
		return 30, 0, true // 1.50
	case "+", "-", "*", "negated", "f32", "f64", "toI32", "floorI32",
		"=", "~=", "<", ">", "<=", ">=", "not", "&", "|",
		"select:else:",
		"iota", "length", "at:", "rotate:", "sliceFrom:dropLast:", "at:put:", "shift3d:by:", "shift3d:by:halo:",
		"value", "value:", "value:value:":
		return 20, 0, true // 1.00
	case "asTuple":
		return 0, 1, true // 0.05 plumbing
	}
	return 0, 0, false
}

// CorpusLedger holds the exact §6 static cost breakdown in twentieth-units (20 units = 1.00).
type CorpusLedger struct {
	ShapePlumbUnits int
	ConstCompUnits  int
	ConstPlumbUnits int
	DictCompUnits   int
	DictPlumbUnits  int
	EntryCompUnits  int
	EntryPlumbUnits int
	ComputeUnits    int
	PlumbingUnits   int
	StaticUnits     int
	ShapeCount      int
	ConstCount      int
	InstanceMethods int
	ModuleMethods   int
	EntryUnitsByID  map[string]int
}

func (l CorpusLedger) DictUnits() int     { return l.ShapePlumbUnits + l.ConstCompUnits + l.ConstPlumbUnits + l.DictCompUnits + l.DictPlumbUnits }
func (l CorpusLedger) EntryUnits() int    { return l.EntryCompUnits + l.EntryPlumbUnits }
func (l CorpusLedger) LDict() float64     { return UnitsToScore(l.DictUnits()) }
func (l CorpusLedger) LEntry() float64    { return UnitsToScore(l.EntryUnits()) }
func (l CorpusLedger) LCompute() float64  { return UnitsToScore(l.ComputeUnits) }
func (l CorpusLedger) LPlumbing() float64 { return UnitsToScore(l.PlumbingUnits) }
func (l CorpusLedger) LStatic() float64   { return UnitsToScore(l.StaticUnits) }

// BodyCostUnits computes `(computeUnits, plumbingUnits)` for a method, kernel, or block Body under §6.
func (c *Corpus) BodyCostUnits(b Body, selfType string) (int, int) {
	shapeMap := c.ShapeMap()
	instMap := c.InstanceMethodMap()
	slotSels := map[string]bool{}
	for _, s := range c.Shapes {
		for _, sl := range s.Slots {
			slotSels[sl.Name] = true
		}
	}

	var exprCost func(e Expr) (int, int)
	var bodyCost func(bb Body) (int, int)

	bodyCost = func(bb Body) (int, int) {
		cSum, pSum := 0, 0
		for _, a := range bb.Assigns {
			ac, ap := exprCost(a.Value)
			cSum += ac
			pSum += ap
			if len(a.TuplePat) > 0 {
				// 0.05 per destructure element + 0.05 per bound `:=` identifier
				pSum += 2 * len(a.TuplePat)
			} else {
				// 0.05 per bound `:=` identifier
				pSum += 1
			}
		}
		rc, rp := exprCost(bb.Result)
		return cSum + rc, pSum + rp
	}

	isSlotRead := func(recv Expr, sel string) bool {
		if len(sel) == 0 || strings.Contains(sel, ":") {
			return false
		}
		if recv.Kind == ExprSelf && selfType != "" {
			if sh, ok := shapeMap[selfType]; ok {
				for _, sl := range sh.Slots {
					if sl.Name == sel {
						return true
					}
				}
				return false
			}
		}
		if !slotSels[sel] {
			return false
		}
		// Check if any user instance method also uses this unary selector
		for k := range instMap {
			if strings.HasSuffix(k, ">>"+sel) {
				return false
			}
		}
		return true
	}

	exprCost = func(e Expr) (int, int) {
		switch e.Kind {
		case ExprInt, ExprFloat, ExprBool, ExprSymbol:
			return 20, 0 // 1.00 literal
		case ExprZeroCot:
			return 0, 1 // 0.05 ZeroCot literal
		case ExprSelf:
			return 0, 1 // 0.05 `self` read
		case ExprIdent:
			if e.IsConst {
				return 20, 0 // 1.00 top-level capitalized constant read
			}
			return 0, 1 // 0.05 local/parameter read
		case ExprTuple:
			cSum, pSum := 0, len(e.Tuple) // 0.05 per tuple pack element
			for _, el := range e.Tuple {
				ec, ep := exprCost(el)
				cSum += ec
				pSum += ep
			}
			return cSum, pSum
		case ExprBlock:
			cSum, pSum := 0, len(e.BlockPars) // 0.05 per block `:param`
			if e.BlockBody != nil {
				bc, bp := bodyCost(*e.BlockBody)
				cSum += bc
				pSum += bp
			}
			return cSum, pSum
		case ExprSend:
			// Immediately-applied 0-param scoped `{ ... }` block in Scala pays only its inner body cost.
			if c.Dialect == DialectScala && e.Op == OpApplyQuot && len(e.Args) == 0 &&
				e.Receiver != nil && e.Receiver.Kind == ExprBlock && len(e.Receiver.BlockPars) == 0 && e.Receiver.BlockBody != nil {
				return bodyCost(*e.Receiver.BlockBody)
			}
			cSum, pSum := 0, e.NamedArgCount
			for _, arg := range e.Args {
				ac, ap := exprCost(arg)
				cSum += ac
				pSum += ap
			}
			switch e.SendKind {
			case SendShapeCtor, SendShapeFromTuple:
				// Static shape qualifier pays 0.00; each constructor argument slot pays 0.05.
				return cSum, (pSum - e.NamedArgCount) + len(e.Args)
			case SendModuleMethod:
				// Static module qualifier pays 0.00; the module ply send pays 1.00.
				return cSum + 20, pSum
			default:
				if e.Receiver != nil {
					rc, rp := exprCost(*e.Receiver)
					cSum += rc
					pSum += rp
				}
				if e.Op == OpCopy {
					// `.copy(...)` pays 0.00 compute and 0.05 per updated field slot (§8.2).
					return cSum, (pSum - e.NamedArgCount) + len(e.Args)
				}
				effSel := e.EffectiveSelector(c.Dialect)
				if e.Receiver != nil && effSel != "" && len(e.Args) == 0 && isSlotRead(*e.Receiver, effSel) {
					return cSum, pSum + 1 // 0.05 shape slot read
				}
				if pc, pp, isPrim := PrimOpCostUnits(e.Op); isPrim {
					return cSum + pc, pSum + pp
				}
				if pc, pp, isPrim := PrimSelectorCostUnits(e.Selector); isPrim {
					return cSum + pc, pSum + pp
				}
				// User instance ply send: 1.00
				return cSum + 20, pSum
			}
		}
		return 0, 0
	}

	return bodyCost(b)
}

// ComputeLedger computes the exact §6 / §8.2 static cost ledger of `c` (excluding compiler-synthesized in-memory `@grad` declarations).
func (c *Corpus) ComputeLedger() CorpusLedger {
	userShapeCount := 0
	for _, s := range c.Shapes {
		if !s.IsSynthesized {
			userShapeCount++
		}
	}
	led := CorpusLedger{
		ShapeCount:     userShapeCount,
		ConstCount:     len(c.Consts),
		EntryUnitsByID: make(map[string]int, len(c.Kernels)),
	}
	// Each `shape` / `case class` declaration pays +0.15 (3 plumbing units) framing; slot type annotations pay 0.00.
	led.ShapePlumbUnits = 3 * userShapeCount

	// Each top-level `Const := expr.` pays +0.15 (3 plumbing units) framing + expr AST cost.
	for _, cd := range c.Consts {
		cU, pU := c.BodyCostUnits(Body{Result: cd.Value}, "")
		led.ConstCompUnits += cU
		led.ConstPlumbUnits += pU + 3
	}

	// Helper plies pay +2.00 (40 compute units) framing + body AST cost.
	for _, md := range c.Methods {
		if md.IsSynthesized {
			continue
		}
		selfT := ""
		if md.IsInstance {
			led.InstanceMethods++
			selfT = md.Receiver
		} else {
			led.ModuleMethods++
		}
		cU, pU := c.BodyCostUnits(md.Body, selfT)
		cU += 40 // +2.00 helper ply framing
		led.DictCompUnits += cU
		led.DictPlumbUnits += pU
	}

	// `kernel` entrypoints pay +1.00 (20 compute units) framing + body AST cost; parameter/return TypeExprs pay 0.00.
	for _, kd := range c.Kernels {
		if kd.IsSynthesized {
			continue
		}
		cU, pU := c.BodyCostUnits(kd.Body, "")
		cU += 20 // +1.00 kernel framing
		led.EntryCompUnits += cU
		led.EntryPlumbUnits += pU
		led.EntryUnitsByID[kd.Selector] = cU + pU
	}

	led.ComputeUnits = led.ConstCompUnits + led.DictCompUnits + led.EntryCompUnits
	led.PlumbingUnits = led.ShapePlumbUnits + led.ConstPlumbUnits + led.DictPlumbUnits + led.EntryPlumbUnits
	led.StaticUnits = led.ComputeUnits + led.PlumbingUnits
	return led
}

// MethodStat summarizes a defined helper ply's kind, usage count, and static definition cost for `lam stats`.
type MethodStat struct {
	Name         string // e.g. "Float >> cis" or "Complex.zero"
	Tag          string // "[inst]" or "[mod]"
	Body         string
	Uses         int
	DefCostUnits int
	Decl         MethodDecl // the method itself, for callers that format it differently
}

func (m MethodStat) DefCost() float64 { return UnitsToScore(m.DefCostUnits) }

// ComputeMethodStats returns per-method kind (`[inst]` vs `[mod]`), static reference count, and definition cost.
func ComputeMethodStats(c *Corpus) []MethodStat {
	modRefs := map[string]int{}
	instSelRefs := map[string]int{}

	var countExpr func(e Expr)
	var countBody func(b Body)
	countBody = func(b Body) {
		for _, a := range b.Assigns {
			countExpr(a.Value)
		}
		countExpr(b.Result)
	}
	countExpr = func(e Expr) {
		switch e.Kind {
		case ExprTuple:
			for _, el := range e.Tuple {
				countExpr(el)
			}
		case ExprBlock:
			if e.BlockBody != nil {
				countBody(*e.BlockBody)
			}
		case ExprSend:
			for _, arg := range e.Args {
				countExpr(arg)
			}
			if e.SendKind == SendModuleMethod {
				modRefs[e.TargetModule+"."+e.Selector]++
			} else if e.SendKind == SendValue {
				if e.Receiver != nil {
					countExpr(*e.Receiver)
				}
				instSelRefs[e.EffectiveSelector(c.Dialect)]++
			}
		}
	}

	for _, cd := range c.Consts {
		countExpr(cd.Value)
	}
	for _, md := range c.Methods {
		if !md.IsSynthesized {
			countBody(md.Body)
		}
	}
	for _, kd := range c.Kernels {
		if !kd.IsSynthesized {
			countBody(kd.Body)
		}
	}

	stats := make([]MethodStat, 0, len(c.Methods))
	for _, md := range c.Methods {
		if md.IsSynthesized {
			continue
		}
		selfT := ""
		name := md.Module + "." + md.Selector
		tag := "[mod]"
		uses := modRefs[md.Key()]
		if md.IsInstance {
			selfT = md.Receiver
			name = md.Receiver + " >> " + md.Selector
			tag = "[inst]"
			uses = instSelRefs[md.Selector]
		}
		cU, pU := c.BodyCostUnits(md.Body, selfT)
		stats = append(stats, MethodStat{
			Name:         name,
			Tag:          tag,
			Body:         FormatBodyInline(md.Body),
			Uses:         uses,
			DefCostUnits: cU + pU + 40,
			Decl:         md,
		})
	}
	return stats
}
