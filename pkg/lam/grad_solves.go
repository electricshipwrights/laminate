package lam

import (
	"fmt"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func cloneANFFuncForSolves(sub *anfFunc, outerCaps []string, outerAct map[string]bool, sOnly bool) *anfFunc {
	cp := &anfFunc{
		Params:    make([]anfParam, len(sub.Params)),
		Stmts:     append([]anfStmt(nil), sub.Stmts...),
		Result:    sub.Result,
		OutShape:  sub.OutShape,
		VarShapes: make(map[string]Shape, len(sub.VarShapes)),
		ConstInts: make(map[string]int, len(sub.ConstInts)),
	}
	for k, v := range sub.VarShapes {
		cp.VarShapes[k] = v
	}
	for k, v := range sub.ConstInts {
		cp.ConstInts[k] = v
	}
	for i, p := range sub.Params {
		cp.Params[i] = p
		if i == 0 {
			cp.Params[i].Active = sOnly && shapeHasFloat(p.Shape)
		} else if !sOnly && i-1 < len(outerCaps) {
			cp.Params[i].Active = outerAct[outerCaps[i-1]] && shapeHasFloat(p.Shape)
		} else {
			cp.Params[i].Active = false
		}
	}
	return cp
}

func flattenPureFloatExpr(g *astGen, e ast.Expr, sh Shape) ([]ast.Expr, Kind, error) {
	var leaves []ast.Expr
	var fk Kind
	var walk func(cur ast.Expr, s Shape) error
	walk = func(cur ast.Expr, s Shape) error {
		switch s.Kind {
		case KindFloat, KindFloat64:
			fk = s.Kind
			leaves = append(leaves, g.bind("fl", cur))
			return nil
		case KindPair:
			bound := g.bind("fp", cur)
			l, r := g.unpackPair(bound)
			if err := walk(l, *s.Left); err != nil {
				return err
			}
			return walk(r, *s.Right)
		case KindShape:
			bound := g.bind("fs", cur)
			for i, slSh := range s.SlotShapes {
				if err := walk(astSlotRead(bound, s.SlotNames[i]), slSh); err != nil {
					return err
				}
			}
			return nil
		case KindArray:
			if s.ArrayLen <= 0 || s.Elem == nil {
				return fmt.Errorf("solves IFT cannot flatten symbolic buffer %s", s.String())
			}
			bound := g.bind("fa", cur)
			for i := 0; i < s.ArrayLen; i++ {
				if err := walk(g.prim(ast.OpAt, bound, astInt(i)), *s.Elem); err != nil {
					return err
				}
			}
			return nil
		default:
			return fmt.Errorf("solves IFT encountered non-float leaf %s", s.String())
		}
	}
	if err := walk(e, sh); err != nil {
		return nil, 0, err
	}
	return leaves, fk, nil
}

func packPureFloatExpr(g *astGen, leaves []ast.Expr, sh Shape) (ast.Expr, int) {
	switch sh.Kind {
	case KindFloat, KindFloat64:
		return leaves[0], 1
	case KindPair:
		lExpr, nL := packPureFloatExpr(g, leaves, *sh.Left)
		rExpr, nR := packPureFloatExpr(g, leaves[nL:], *sh.Right)
		return astTuple2(lExpr, rExpr), nL + nR
	case KindShape:
		flds := make([]ast.Expr, len(sh.SlotShapes))
		off := 0
		for i, slSh := range sh.SlotShapes {
			fe, nF := packPureFloatExpr(g, leaves[off:], slSh)
			flds[i] = fe
			off += nF
		}
		return astShapeCtor(sh, flds), off
	case KindArray:
		elems := make([]ast.Expr, sh.ArrayLen)
		off := 0
		for i := 0; i < sh.ArrayLen; i++ {
			ee, nE := packPureFloatExpr(g, leaves[off:], *sh.Elem)
			elems[i] = ee
			off += nE
		}
		return g.bind("pk", ast.MakeArrLit(elems...)), off
	}
	return leaves[0], 1
}

// emitSolvesIFTBwd implements the O(1)-register Implicit Function Theorem reverse pass for
// `x.solves(resTol) { s => r(s, captures...) }` (1 <= K <= 4 float leaves of uniform precision, §5.1):
//  1. Evaluates `J_s = dr/ds(x*)` (K x K) via K unit-vector pullbacks of `sOnlyAD`.
//  2. Solves `J_s^T * lambda = -dOut` (`-dOut / J_s` with `FAULT_DIV_ZERO` for K = 1;
//     unrolled K x K partial-pivoted Gaussian elimination with `FAULT_NOCONVERGE` on zero pivot for 2 <= K <= 4).
//  3. Pulls `lambda` back once into active `captures` via `capOnlyAD` (`+J_cap^T * lambda`).
func emitSolvesIFTBwd(
	g *astGen,
	fn *anfFunc,
	st anfStmt,
	sOnlyAD *compiledAD,
	capOnlyAD *compiledAD,
	tapeExprs []ast.Expr,
	tapeStart int,
	dOut ast.Expr,
	dimWitness map[string]ast.Expr,
	act map[string]bool,
	emitAdd func(v string, contrib ast.Expr),
) error {
	hasActiveCap := false
	for _, cVar := range st.Captures {
		if act[cVar] && CotShape(fn.VarShapes[cVar]).Kind != KindZeroCot {
			hasActiveCap = true
			break
		}
	}
	if !hasActiveCap {
		return nil
	}

	xShape := DefaultConcreteShape(st.DstShape)
	xStar := tapeExprs[tapeStart]
	resInExprs := make([]ast.Expr, 1+len(st.Captures))
	resInExprs[0] = xStar
	for j := range st.Captures {
		resInExprs[1+j] = tapeExprs[tapeStart+1+j]
	}

	dOutLeaves, fk, err := flattenPureFloatExpr(g, dOut, xShape)
	if err != nil {
		return err
	}
	k := len(dOutLeaves)
	if k < 1 || k > 4 {
		return fmt.Errorf("solves IFT expects 1..4 float leaves, got %d", k)
	}
	zeroT := g.floatLit(fk, 0.0)
	oneT := g.floatLit(fk, 1.0)

	// 1. Assemble `A = J_s^T` (`A[row][col] = d r_{col} / d s_{row}` at `x*`).
	_, sTapes, err := sOnlyAD.emitFwd(g, resInExprs)
	if err != nil {
		return err
	}
	A := make([][]ast.Expr, k)
	for r := 0; r < k; r++ {
		A[r] = make([]ast.Expr, k)
	}
	for col := 0; col < k; col++ {
		unitLeaves := make([]ast.Expr, k)
		for j := 0; j < k; j++ {
			if j == col {
				unitLeaves[j] = oneT
			} else {
				unitLeaves[j] = zeroT
			}
		}
		unitPacked, _ := packPureFloatExpr(g, unitLeaves, xShape)
		sGrads, err := sOnlyAD.emitBwd(g, sTapes, unitPacked, dimWitness)
		if err != nil {
			return err
		}
		jColLeaves, _, err := flattenPureFloatExpr(g, sGrads[0], xShape)
		if err != nil {
			return err
		}
		for row := 0; row < k; row++ {
			A[row][col] = jColLeaves[row]
		}
	}

	// 2. Solve `A * lam = -dOut` in precision `fk`.
	lam := make([]ast.Expr, k)
	if k == 1 {
		// K = 1: `lam_0 = -dOut_0 / (dr/ds)`, naturally raising `FAULT_DIV_ZERO` if `dr/ds == 0` (§5.1).
		negD := g.bind("nd", g.prim(ast.OpNeg, dOutLeaves[0]))
		lam[0] = g.bind("lm", g.prim(ast.OpDiv, negD, A[0][0]))
	} else {
		// 2 <= K <= 4: unrolled Gaussian elimination with partial pivoting + `FAULT_NOCONVERGE` on zero pivot (§5.1).
		bVec := make([]ast.Expr, k)
		for i := 0; i < k; i++ {
			bVec[i] = g.bind("nb", g.prim(ast.OpNeg, dOutLeaves[i]))
		}
		absExpr := func(v ast.Expr) ast.Expr {
			return g.bind("ab", g.prim(ast.OpSelect, g.prim(ast.OpLt, v, zeroT), g.prim(ast.OpNeg, v), v))
		}
		anySingular := astBool(false)

		for p := 0; p < k; p++ {
			// Pairwise partial-pivot swaps across rows `r = p+1 .. k-1` so `|A[p][p]|` is maximal.
			for r := p + 1; r < k; r++ {
				swap := g.bind("swp", g.prim(ast.OpGt, absExpr(A[r][p]), absExpr(A[p][p])))
				for c := p; c < k; c++ {
					ap := g.bind("ap", g.prim(ast.OpSelect, swap, A[r][c], A[p][c]))
					ar := g.bind("ar", g.prim(ast.OpSelect, swap, A[p][c], A[r][c]))
					A[p][c], A[r][c] = ap, ar
				}
				bp := g.bind("bp", g.prim(ast.OpSelect, swap, bVec[r], bVec[p]))
				br := g.bind("br", g.prim(ast.OpSelect, swap, bVec[p], bVec[r]))
				bVec[p], bVec[r] = bp, br
			}

			piv := A[p][p]
			isZero := g.bind("pz", g.prim(ast.OpEq, piv, zeroT))
			anySingular = g.bind("sng", g.prim(ast.OpSelect, anySingular, astBool(true), isZero))
			safePiv := g.bind("spv", g.prim(ast.OpSelect, isZero, oneT, piv))

			for r := p + 1; r < k; r++ {
				fac := g.bind("fac", g.prim(ast.OpDiv, A[r][p], safePiv))
				for c := p + 1; c < k; c++ {
					A[r][c] = g.bind("el", g.prim(ast.OpSub, A[r][c], g.prim(ast.OpMul, fac, A[p][c])))
				}
				bVec[r] = g.bind("eb", g.prim(ast.OpSub, bVec[r], g.prim(ast.OpMul, fac, bVec[p])))
			}
		}

		// Back-substitution `p = k-1 .. 0`.
		for p := k - 1; p >= 0; p-- {
			rhs := bVec[p]
			for c := p + 1; c < k; c++ {
				rhs = g.bind("bs", g.prim(ast.OpSub, rhs, g.prim(ast.OpMul, A[p][c], lam[c])))
			}
			isZero := g.prim(ast.OpEq, A[p][p], zeroT)
			safeDiag := g.prim(ast.OpSelect, isZero, oneT, A[p][p])
			lam[p] = g.bind("lm", g.prim(ast.OpDiv, rhs, safeDiag))
		}

		// Raise `FAULT_NOCONVERGE` (without `FAULT_DIV_ZERO`) if any pivot was zero:
		// `0.0.solves(select(anySingular, -1.0, 0.0)) { gs => gs }` has value 0.0, 0 captures (0 higher-order AD activity),
		// and attaches `FAULT_NOCONVERGE` iff `anySingular` is true.
		guardTol := g.prim(ast.OpSelect, anySingular, g.floatLit(fk, -1.0), zeroT)
		ps := g.freshParam("gs")
		faultZero := g.bind("fnc", g.prim(ast.OpSolves, zeroT, guardTol, astBlock([]string{ps}, ast.Body{Result: astIdent(ps)})))
		for i := 0; i < k; i++ {
			lam[i] = g.bind("lmf", g.prim(ast.OpSelect, anySingular, g.prim(ast.OpAdd, lam[i], faultZero), lam[i]))
		}
	}

	// 3. Propagate `lambda` into active captures (`+J_cap^T * lambda`).
	lambdaPacked, _ := packPureFloatExpr(g, lam, xShape)
	_, capTapes, err := capOnlyAD.emitFwd(g, resInExprs)
	if err != nil {
		return err
	}
	capGrads, err := capOnlyAD.emitBwd(g, capTapes, lambdaPacked, dimWitness)
	if err != nil {
		return err
	}
	for ci, cVar := range st.Captures {
		if act[cVar] && CotShape(fn.VarShapes[cVar]).Kind != KindZeroCot {
			emitAdd(cVar, capGrads[1+ci])
		}
	}
	return nil
}
