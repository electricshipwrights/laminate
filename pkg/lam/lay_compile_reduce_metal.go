package lam

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// =============================================================================
// Deterministic 2-Pass Tree Reduction Codegen (C99 / c-emu / Apple Metal)
// =============================================================================

type layFoldLeafCodeInfo struct {
	idx      int
	kind     Kind
	workType string // register/threadgroup type (`double` on TargetC; `float`/`df64_t`/`int`/`uchar` on TargetCEmu & TargetMetal)
}

func foldWorkType(k Kind, target Target) string {
	switch k {
	case KindFloat, KindFloatLit:
		if target == TargetC {
			return "double"
		}
		return "float"
	case KindFloat64:
		if target == TargetC {
			return "double"
		}
		return "df64"
	case KindInt:
		if target == TargetMetal {
			return "int"
		}
		return "int32_t"
	case KindBool:
		if target == TargetMetal {
			return "uchar"
		}
		return "uint8_t"
	default:
		return "uint8_t"
	}
}

func unpackSymTupleSlots(v SymVal, n int) []SymVal {
	if n == 0 {
		return nil
	}
	if n == 1 {
		return []SymVal{v}
	}
	out := make([]SymVal, n)
	cur := v
	for i := 0; i < n-1; i++ {
		out[i] = *cur.Left
		cur = *cur.Right
	}
	out[n-1] = cur
	return out
}

func flattenSymScalars(comp *compiler, v SymVal, s Shape, out *[]SymVal) error {
	s = DefaultConcreteShape(s)
	v, err := comp.coerceSymToShape(v, s)
	if err != nil {
		return err
	}
	switch s.Kind {
	case KindZeroCot:
		*out = append(*out, SymVal{Kind: KindZeroCot, Shape: s, FaultExpr: v.FaultExpr})
	case KindFloat, KindFloatLit, KindFloat64, KindInt, KindBool:
		*out = append(*out, comp.ensureScalarBound(v))
	case KindPair:
		if err := flattenSymScalars(comp, *v.Left, *s.Left, out); err != nil {
			return err
		}
		return flattenSymScalars(comp, *v.Right, *s.Right, out)
	case KindShape:
		for i, sl := range s.SlotShapes {
			if err := flattenSymScalars(comp, v.Fields[i], sl, out); err != nil {
				return err
			}
		}
	case KindArray:
		for i := 0; i < s.ArrayLen; i++ {
			el, err := v.Arr.ElemAt(comp, strconv.Itoa(i))
			if err != nil {
				return err
			}
			if err := flattenSymScalars(comp, el, *s.Elem, out); err != nil {
				return err
			}
		}
	}
	return nil
}

func rebuildSymFromFlatScalars(leaves []SymVal, idx *int, s Shape) SymVal {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindZeroCot:
		lv := leaves[*idx]
		*idx++
		return SymVal{Kind: KindZeroCot, Shape: s, FaultExpr: lv.FaultExpr}
	case KindFloat, KindFloatLit, KindFloat64, KindInt, KindBool:
		lv := leaves[*idx]
		*idx++
		return lv
	case KindPair:
		l := rebuildSymFromFlatScalars(leaves, idx, *s.Left)
		r := rebuildSymFromFlatScalars(leaves, idx, *s.Right)
		return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
	case KindShape:
		flds := make([]SymVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = rebuildSymFromFlatScalars(leaves, idx, sl)
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: flds}
	case KindArray:
		els := make([]SymVal, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			els[i] = rebuildSymFromFlatScalars(leaves, idx, *s.Elem)
		}
		elSh := *s.Elem
		return SymVal{
			Kind:  KindArray,
			Shape: s,
			Arr: &SymArray{
				Len:       s.ArrayLen,
				ElemShape: elSh,
				ElemAt: func(cc *compiler, idxE string) (SymVal, error) {
					if lit, err := strconv.Atoi(idxE); err == nil && lit >= 0 && lit < len(els) {
						return els[lit], nil
					}
					cur := els[len(els)-1]
					for i := len(els) - 2; i >= 0; i-- {
						cond := cc.letScalar(KindBool, fmt.Sprintf("((%s) == %d)", idxE, i))
						sel, err := cc.symSelect(cond, els[i], cur)
						if err != nil {
							return SymVal{}, err
						}
						cur = sel
					}
					oobFlt := cc.letFault(fmt.Sprintf("(((%s) >= 0 && (%s) < %d) ? 0u : LAM_FAULT_OOB)", idxE, idxE, len(els)))
					return cc.attachFaultToSym(cur, oobFlt), nil
				},
			},
		}
	}
	return SymVal{Kind: KindZeroCot, Shape: s}
}

func emitFoldStateStructAndCombiner(fp *LayFoldPlan, target Target, prefix string) (structName string, combineFnName string, decl string, usesDF64 bool) {
	structName = prefix + "_state_t"
	combineFnName = prefix + "_combine"
	i32Ty := "int32_t"
	u32Ty := "uint32_t"
	u8Ty := "uint8_t"
	inlineQual := "static inline"
	if target == TargetMetal {
		i32Ty = "int"
		u32Ty = "uint"
		u8Ty = "uchar"
		inlineQual = "inline"
	}

	var sb strings.Builder
	sb.WriteString("typedef struct {\n")
	hasAnyField := false
	// Emit fields in descending alignment order (8-byte `double`/`df64_t`, 4-byte `float`/`int`, 1-byte `uchar`)
	// to eliminate internal alignment padding inside threadgroup reduction arrays.
	for k, r := range fp.Rules {
		if r.LeafKind != KindFloat64 {
			continue
		}
		hasAnyField = true
		if target != TargetC {
			usesDF64 = true
		}
		fmt.Fprintf(&sb, "    %s v%d;\n", foldWorkType(r.LeafKind, target), k)
	}
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot || r.LeafKind == KindFloat64 || r.LeafKind == KindBool {
			continue
		}
		hasAnyField = true
		fmt.Fprintf(&sb, "    %s v%d;\n", foldWorkType(r.LeafKind, target), k)
	}
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot {
			continue
		}
		if r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin {
			fmt.Fprintf(&sb, "    %s idx%d;\n", i32Ty, k)
		}
		if r.CarriesCandidateFault(k) {
			fmt.Fprintf(&sb, "    %s flt%d;\n", u32Ty, k)
		}
	}
	for k, r := range fp.Rules {
		if r.LeafKind != KindBool {
			continue
		}
		hasAnyField = true
		fmt.Fprintf(&sb, "    %s v%d;\n", foldWorkType(r.LeafKind, target), k)
	}
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot {
			continue
		}
		fmt.Fprintf(&sb, "    %s ok%d;\n", u8Ty, k)
	}
	if !hasAnyField {
		fmt.Fprintf(&sb, "    %s _pad;\n", u8Ty)
	}
	fmt.Fprintf(&sb, "} %s;\n\n", structName)

	fmt.Fprintf(&sb, "%s %s %s(%s a, %s b) {\n", inlineQual, structName, combineFnName, structName, structName)
	fmt.Fprintf(&sb, "    %s out = a;\n", structName)
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot {
			continue
		}
		switch r.Op {
		case LayFoldNoop:
			fmt.Fprintf(&sb, "    out.v%d = a.v%d; out.ok%d = a.ok%d;\n", k, k, k, k)
		case LayFoldAdd:
			fmt.Fprintf(&sb, "    if (!a.ok%d) { out.v%d = b.v%d; out.ok%d = b.ok%d; } else if (!b.ok%d) { out.v%d = a.v%d; out.ok%d = a.ok%d; } else {\n",
				k, k, k, k, k, k, k, k, k, k)
			if r.LeafKind == KindFloat64 && target != TargetC {
				usesDF64 = true
				fmt.Fprintf(&sb, "        out.v%d = df64_add(a.v%d, b.v%d); out.ok%d = 1u;\n    }\n", k, k, k, k)
			} else {
				fmt.Fprintf(&sb, "        out.v%d = a.v%d + b.v%d; out.ok%d = 1u;\n    }\n", k, k, k, k)
			}
		case LayFoldBoolAnd:
			if r.CarriesCandidateFault(k) {
				fmt.Fprintf(&sb, "    if (!a.ok%d) { out.v%d = b.v%d; out.ok%d = b.ok%d; out.flt%d = b.flt%d; } else if (!b.ok%d) { out.v%d = a.v%d; out.ok%d = a.ok%d; out.flt%d = a.flt%d; } else if (a.v%d == 0) {\n",
					k, k, k, k, k, k, k, k, k, k, k, k, k, k, k)
				fmt.Fprintf(&sb, "        out.v%d = 0u; out.ok%d = 1u; out.flt%d = a.flt%d;\n    } else {\n", k, k, k, k)
				fmt.Fprintf(&sb, "        out.v%d = (b.v%d != 0) ? 1u : 0u; out.ok%d = 1u; out.flt%d = a.flt%d | b.flt%d;\n    }\n", k, k, k, k, k, k)
			} else {
				fmt.Fprintf(&sb, "    if (!a.ok%d) { out.v%d = b.v%d; out.ok%d = b.ok%d; } else if (!b.ok%d) { out.v%d = a.v%d; out.ok%d = a.ok%d; } else {\n",
					k, k, k, k, k, k, k, k, k, k)
				fmt.Fprintf(&sb, "        out.v%d = (a.v%d != 0 && b.v%d != 0) ? 1u : 0u; out.ok%d = 1u;\n    }\n", k, k, k, k)
			}
		case LayFoldBoolOr:
			if r.CarriesCandidateFault(k) {
				fmt.Fprintf(&sb, "    if (!a.ok%d) { out.v%d = b.v%d; out.ok%d = b.ok%d; out.flt%d = b.flt%d; } else if (!b.ok%d) { out.v%d = a.v%d; out.ok%d = a.ok%d; out.flt%d = a.flt%d; } else if (a.v%d != 0) {\n",
					k, k, k, k, k, k, k, k, k, k, k, k, k, k, k)
				fmt.Fprintf(&sb, "        out.v%d = 1u; out.ok%d = 1u; out.flt%d = a.flt%d;\n    } else {\n", k, k, k, k)
				fmt.Fprintf(&sb, "        out.v%d = (b.v%d != 0) ? 1u : 0u; out.ok%d = 1u; out.flt%d = a.flt%d | b.flt%d;\n    }\n", k, k, k, k, k, k)
			} else {
				fmt.Fprintf(&sb, "    if (!a.ok%d) { out.v%d = b.v%d; out.ok%d = b.ok%d; } else if (!b.ok%d) { out.v%d = a.v%d; out.ok%d = a.ok%d; } else {\n",
					k, k, k, k, k, k, k, k, k, k)
				fmt.Fprintf(&sb, "        out.v%d = (a.v%d != 0 || b.v%d != 0) ? 1u : 0u; out.ok%d = 1u;\n    }\n", k, k, k, k)
			}
		case LayFoldSelectMax, LayFoldSelectMin:
			key := r.KeyLeaf
			keyKind := fp.LeafKinds[key]
			isPayload := k != key
			if isPayload {
				fmt.Fprintf(&sb, "    if (!a.ok%d) { out.v%d = b.v%d; out.ok%d = b.ok%d; out.idx%d = b.idx%d; out.flt%d = b.flt%d; } else if (!b.ok%d) { out.v%d = a.v%d; out.ok%d = a.ok%d; out.idx%d = a.idx%d; out.flt%d = a.flt%d; } else {\n",
					key, k, k, k, k, k, k, k, k, key, k, k, k, k, k, k, k, k)
			} else {
				fmt.Fprintf(&sb, "    if (!a.ok%d) { out.v%d = b.v%d; out.ok%d = b.ok%d; out.idx%d = b.idx%d; } else if (!b.ok%d) { out.v%d = a.v%d; out.ok%d = a.ok%d; out.idx%d = a.idx%d; } else {\n",
					key, k, k, k, k, k, k, key, k, k, k, k, k, k)
			}
			var gtCmp, eqCmp string
			if keyKind == KindFloat64 && target != TargetC {
				usesDF64 = true
				if r.Op == LayFoldSelectMax {
					gtCmp = fmt.Sprintf("df64_gt(b.v%d, a.v%d)", key, key)
				} else {
					gtCmp = fmt.Sprintf("df64_lt(b.v%d, a.v%d)", key, key)
				}
				eqCmp = fmt.Sprintf("df64_eq(b.v%d, a.v%d)", key, key)
			} else {
				if r.Op == LayFoldSelectMax {
					gtCmp = fmt.Sprintf("(b.v%d > a.v%d)", key, key)
				} else {
					gtCmp = fmt.Sprintf("(b.v%d < a.v%d)", key, key)
				}
				eqCmp = fmt.Sprintf("(b.v%d == a.v%d)", key, key)
			}
			idxCmp := "<"
			if fp.Rules[key].TieHigh {
				idxCmp = ">"
			}
			fmt.Fprintf(&sb, "        bool _takeB = %s || (%s && (b.idx%d %s a.idx%d));\n", gtCmp, eqCmp, key, idxCmp, key)
			if isPayload {
				fmt.Fprintf(&sb, "        out.v%d = _takeB ? b.v%d : a.v%d; out.ok%d = 1u; out.idx%d = _takeB ? b.idx%d : a.idx%d; out.flt%d = _takeB ? b.flt%d : a.flt%d;\n    }\n",
					k, k, k, k, k, k, k, k, k, k)
			} else {
				fmt.Fprintf(&sb, "        out.v%d = _takeB ? b.v%d : a.v%d; out.ok%d = 1u; out.idx%d = _takeB ? b.idx%d : a.idx%d;\n    }\n",
					k, k, k, k, k, k, k)
			}
		}
	}
	sb.WriteString("    return out;\n}")
	return structName, combineFnName, sb.String(), usesDF64
}

func emitLayInjectHelperC(
	plan *LayKernelPlan,
	st LayStmt,
	target Target,
	reg *layCTypeReg,
	helperName string,
	hostExpr func(string) string,
) (helperSrc string, callLine string, usesDF64 bool, constDecls []string, err error) {
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	fp := st.FoldPlan
	view := st.Views[0]
	peNames, peShapes := buildPlyParamList([]string{fp.ElemParam}, []Shape{fp.ElemShape}, st.HostCaps, st.HostCapShapes, st.BufCaps)
	retSh := fp.MapOutShape
	peRes, err := PartialEvalBody(plan.Corpus, fp.MapBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   true,
		ReturnShape:              &retSh,
		ForbidRuntimeBufferLoops: true,
	})
	if err != nil {
		return "", "", false, nil, err
	}

	stateTy, combineFn, stateDecl, stateDF64 := emitFoldStateStructAndCombiner(fp, target, helperName)
	if stateDF64 {
		usesDF64 = true
	}

	// Build argument list for `helperName` and ctx fields for parallel chunk worker:
	physBufs := collectViewPhysBufs(st.Views, st.BufCaps)
	hostVars := collectViewHostVars(st.Views, st.HostCaps)
	// Also pass `st.InitHostVar` and any `DimParams` needed:
	var params []string
	var callArgs []string
	var ctxDecls []string
	var ctxUnpacks []string
	var ctxInits []string
	for _, dp := range plan.DimParams {
		dn := "dim_" + sanitizeABIIdent(dp)
		params = append(params, "int32_t "+dn)
		callArgs = append(callArgs, dn)
		ctxDecls = append(ctxDecls, "int32_t "+dn+";")
		ctxUnpacks = append(ctxUnpacks, fmt.Sprintf("const int32_t %s = _c->%s; (void)%s;", dn, dn, dn))
		ctxInits = append(ctxInits, dn)
	}
	for _, bid := range physBufs {
		meta := plan.Bufs[bid]
		if sz, _ := LayElemLayout(meta.ElemShape, target); sz > 0 {
			cTy := reg.cType(meta.ElemShape)
			params = append(params, fmt.Sprintf("const %s* %s", cTy, bid))
			callArgs = append(callArgs, bid)
			ctxDecls = append(ctxDecls, fmt.Sprintf("const %s* %s;", cTy, bid))
			ctxUnpacks = append(ctxUnpacks, fmt.Sprintf("const %s* restrict %s = _c->%s; (void)%s;", cTy, bid, bid, bid))
			ctxInits = append(ctxInits, bid)
		}
	}
	seenHV := map[string]bool{}
	addHV := func(hv string) {
		if hv == "" || seenHV[hv] {
			return
		}
		seenHV[hv] = true
		shC := DefaultConcreteShape(plan.HostShapes[hv])
		if sz, _ := LayElemLayout(shC, target); sz > 0 {
			cTy := reg.cType(shC)
			params = append(params, fmt.Sprintf("%s %s", cTy, hv))
			callArgs = append(callArgs, hv)
			ctxDecls = append(ctxDecls, fmt.Sprintf("%s %s;", cTy, hv))
			ctxUnpacks = append(ctxUnpacks, fmt.Sprintf("const %s %s = _c->%s; (void)%s;", cTy, hv, hv, hv))
			ctxInits = append(ctxInits, hv)
		}
		params = append(params, fmt.Sprintf("uint32_t %s_flt", hv))
		callArgs = append(callArgs, hv+"_flt")
		ctxDecls = append(ctxDecls, fmt.Sprintf("uint32_t %s_flt;", hv))
		ctxUnpacks = append(ctxUnpacks, fmt.Sprintf("const uint32_t %s_flt = _c->%s_flt; (void)%s_flt;", hv, hv, hv))
		ctxInits = append(ctxInits, hv+"_flt")
		if isCompositeHostFaultShape(shC) {
			fTy := reg.faultType(shC)
			params = append(params, fmt.Sprintf("%s %s_eflt", fTy, hv))
			callArgs = append(callArgs, hv+"_eflt")
			ctxDecls = append(ctxDecls, fmt.Sprintf("%s %s_eflt;", fTy, hv))
			ctxUnpacks = append(ctxUnpacks, fmt.Sprintf("const %s %s_eflt = _c->%s_eflt; (void)%s_eflt;", fTy, hv, hv, hv))
			ctxInits = append(ctxInits, hv+"_eflt")
		}
	}
	addHV(st.InitHostVar)
	for _, hv := range hostVars {
		addHV(hv)
	}
	outSz, _ := LayElemLayout(st.AccShape, target)
	if outSz > 0 {
		params = append(params, fmt.Sprintf("%s* out_val", reg.cType(st.AccShape)))
		callArgs = append(callArgs, "&"+st.OutHostVar)
	}
	params = append(params, "uint32_t* out_flt", "uint32_t* fault_bits")
	callArgs = append(callArgs, "&"+st.OutHostVar+"_flt", "fault_bits")

	// Compile per-element map body into SSA lines using `compiler`:
	comp := newCompiler(peRes.Corpus, target)
	comp.fnName = helperName + "_elem"
	comp.knownConsts = peRes.KnownConsts
	comp.pushHeapScope()
	nExpr := layDimCExpr(view.Dim, hostExpr)
	elSym, err := readLayViewElemSym(comp, reg, view, "_i", "_n", hostExpr)
	if err != nil {
		return "", "", false, nil, err
	}
	env := &symEnv{vars: map[string]SymVal{fp.ElemParam: elSym}}
	for i, hc := range st.HostCaps {
		env.vars[layHostCapParam(hc)] = readHostVarSym(comp, hc, hc+"_flt", hc+"_eflt", st.HostCapShapes[i])
	}
	for _, bc := range st.BufCaps {
		bLen := layDimCExpr(bc.Dim, hostExpr)
		elSh := bc.ElemShape
		bID := bc.BufID
		env.vars[bc.VarName] = SymVal{
			Kind:  KindArray,
			Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
			Arr: &SymArray{
				Len:       bc.Dim.Concrete,
				LenExpr:   bLen,
				ElemShape: elSh,
				ElemAt: func(cc *compiler, idx string) (SymVal, error) {
					return readGuardedLayBufElemSym(cc, reg, fmt.Sprintf("%s[%s]", bID, idx), bLen, elSh), nil
				},
			},
		}
	}
	mapRes, err := comp.evalBody(peRes.Body, env)
	if err != nil {
		return "", "", false, nil, err
	}
	mapRes, err = comp.coerceSymToShape(mapRes, fp.MapOutShape)
	if err != nil {
		return "", "", false, nil, err
	}
	slots := unpackSymTupleSlots(mapRes, len(fp.MapSlotShapes))
	var elemFaults []string
	elemFaults = append(elemFaults, comp.viewFaults...)
	if elSym.FaultExpr != "" {
		elemFaults = append(elemFaults, elSym.FaultExpr)
	}
	if len(fp.MapSlotShapes) > 1 && mapRes.FaultExpr != "" {
		elemFaults = append(elemFaults, mapRes.FaultExpr)
	}
	comp.emit("%s _el;", stateTy)
	comp.emit("memset(&_el, 0, sizeof(_el));")
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot || r.Op == LayFoldNoop {
			continue
		}
		sv := comp.ensureScalarBound(slots[r.MapSlot])
		var leafFaults []string
		if sv.FaultExpr != "" {
			leafFaults = append(leafFaults, sv.FaultExpr)
		}
		if r.LeafKind == KindFloat {
			if target == TargetC {
				leafFaults = append(leafFaults, fmt.Sprintf("(lam_isfinite_f64(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
			} else {
				leafFaults = append(leafFaults, fmt.Sprintf("(lam_isfinite_f32(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
			}
			comp.emit("_el.v%d = %s;", k, sv.Expr)
		} else if r.LeafKind == KindFloat64 {
			if target == TargetC {
				leafFaults = append(leafFaults, fmt.Sprintf("(lam_isfinite_f64(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
			} else {
				usesDF64 = true
				leafFaults = append(leafFaults, fmt.Sprintf("(df64_isfinite(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
			}
			comp.emit("_el.v%d = %s;", k, sv.Expr)
		} else if r.LeafKind == KindBool {
			comp.emit("_el.v%d = (%s) ? 1u : 0u;", k, sv.Expr)
		} else {
			comp.emit("_el.v%d = %s;", k, sv.Expr)
		}
		lfExpr := comp.orFaultExprs(leafFaults...)
		if (r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin) && r.HasFilter {
			fv := comp.ensureScalarBound(slots[r.FilterSlot])
			if fv.FaultExpr != "" {
				elemFaults = append(elemFaults, fv.FaultExpr)
			}
			comp.emit("_el.ok%d = (%s) ? 1u : 0u;", k, fv.Expr)
			if lfExpr != "" {
				lfExpr = fmt.Sprintf("((%s) ? (%s) : 0u)", fv.Expr, lfExpr)
			}
		} else {
			comp.emit("_el.ok%d = 1u;", k)
		}
		if r.CarriesCandidateFault(k) {
			if lfExpr != "" {
				comp.emit("_el.flt%d = %s;", k, lfExpr)
			}
		} else if lfExpr != "" {
			elemFaults = append(elemFaults, lfExpr)
		}
		if r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin {
			comp.emit("_el.idx%d = _i;", k)
		}
	}
	efExpr := comp.orFaultExprs(elemFaults...)
	if efExpr != "" {
		comp.emit("_tf |= %s;", efExpr)
	}
	comp.popAndEmitHeapScope()
	if comp.usesDF64 || comp.hasHoistedDF64 {
		usesDF64 = true
	}
	constDecls = append(constDecls, comp.fileConstDecls...)

	// Compile `init` unpack & final `out_val` pack:
	compEnd := newCompiler(plan.Corpus, target)
	var initScalars []SymVal
	if outSz > 0 {
		initSym := readTypedLValToSym(compEnd, st.InitHostVar, st.AccShape)
		if err := flattenSymScalars(compEnd, initSym, st.AccShape, &initScalars); err != nil {
			return "", "", false, nil, err
		}
	} else {
		initScalars = []SymVal{{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}}
	}
	compEnd.emit("%s _init_st;", stateTy)
	compEnd.emit("memset(&_init_st, 0, sizeof(_init_st));")
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot {
			continue
		}
		iv := initScalars[k]
		if r.LeafKind == KindBool {
			compEnd.emit("_init_st.v%d = (%s) ? 1u : 0u;", k, iv.Expr)
		} else {
			compEnd.emit("_init_st.v%d = %s;", k, iv.Expr)
		}
		compEnd.emit("_init_st.ok%d = 1u;", k)
		if r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin {
			compEnd.emit("_init_st.idx%d = -1;", k)
		}
	}
	compEnd.emit("%s _final_st = _p2_act[0] ? %s(_init_st, _p2_acc[0]) : _init_st;", stateTy, combineFn)
	finalLeaves := make([]SymVal, len(fp.Rules))
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot {
			finalLeaves[k] = SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}
		} else if r.LeafKind == KindBool {
			finalLeaves[k] = SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: fmt.Sprintf("(_final_st.v%d != 0)", k)}
		} else {
			finalLeaves[k] = SymVal{Kind: r.LeafKind, Shape: ScalarShape(r.LeafKind), Expr: fmt.Sprintf("_final_st.v%d", k)}
		}
	}
	rIdx := 0
	finalSym := rebuildSymFromFlatScalars(finalLeaves, &rIdx, st.AccShape)
	var endFaults []string
	endFaults = append(endFaults, "_tf", st.InitHostVar+"_flt")
	for k, r := range fp.Rules {
		if r.CarriesCandidateFault(k) {
			endFaults = append(endFaults, fmt.Sprintf("_final_st.flt%d", k))
		}
	}
	if outSz > 0 {
		if err := writeSymToTypedLVal(compEnd, "(*out_val)", finalSym, st.AccShape, &endFaults); err != nil {
			return "", "", false, nil, err
		}
	}
	endFlt := compEnd.orFaultExprs(endFaults...)
	if endFlt == "" {
		endFlt = "0u"
	}
	compEnd.emit("*out_flt = %s;", endFlt)
	compEnd.emit("*fault_bits |= *out_flt;")
	if compEnd.usesDF64 {
		usesDF64 = true
	}

	var sb strings.Builder
	sb.WriteString(stateDecl + "\n\n")
	tgSize, maxGroups := LayFoldTreeDims(fp)
	ctxType := helperName + "_pctx_t"
	workFn := helperName + "_pwork"
	fmt.Fprintf(&sb, "typedef struct {\n")
	for _, d := range ctxDecls {
		fmt.Fprintf(&sb, "    %s\n", d)
	}
	sb.WriteString("    int _n;\n    uint32_t _stride;\n")
	if fp.HasShortCircuitBool() {
		sb.WriteString("    uint32_t _chunk;\n")
	}
	fmt.Fprintf(&sb, "    %s* _p2_acc;\n    uint8_t* _p2_act;\n    uint32_t* _tf_ptr;\n", stateTy)
	fmt.Fprintf(&sb, "} %s;\n\n", ctxType)
	fmt.Fprintf(&sb, "static void %s(void* _vctx, int32_t _g_start, int32_t _g_end) {\n", workFn)
	fmt.Fprintf(&sb, "    const %s* _c = (const %s*)_vctx;\n", ctxType, ctxType)
	for _, u := range ctxUnpacks {
		fmt.Fprintf(&sb, "    %s\n", u)
	}
	sb.WriteString("    const int _n = _c->_n;\n    const uint32_t _stride = _c->_stride;\n")
	if fp.HasShortCircuitBool() {
		sb.WriteString("    const uint32_t _chunk = _c->_chunk;\n")
	}
	fmt.Fprintf(&sb, "    %s* _p2_acc = _c->_p2_acc;\n    uint8_t* _p2_act = _c->_p2_act;\n    uint32_t _tf = 0u;\n", stateTy)
	for _, cl := range comp.constLines {
		sb.WriteString("    " + strings.TrimSpace(cl) + "\n")
	}
	sb.WriteString("    for (int _g = _g_start; _g < _g_end; _g++) {\n")
	fmt.Fprintf(&sb, "        %s _tg_acc[%d];\n        uint8_t _tg_act[%d];\n", stateTy, tgSize, tgSize)
	sb.WriteString("        memset(_tg_act, 0, sizeof(_tg_act));\n")
	fmt.Fprintf(&sb, "        for (int _tid = 0; _tid < %d; _tid++) {\n", tgSize)
	fmt.Fprintf(&sb, "            int _gIdx = _g * %d + _tid;\n", tgSize)
	sb.WriteString("            uint8_t _has = 0u;\n")
	fmt.Fprintf(&sb, "            %s _cur;\n            memset(&_cur, 0, sizeof(_cur));\n", stateTy)
	if fp.HasShortCircuitBool() {
		sb.WriteString("            uint32_t _uStart = (uint32_t)_gIdx * _chunk;\n            if (_uStart >= (uint32_t)_n) continue;\n")
		sb.WriteString("            uint32_t _uEnd = _uStart + _chunk; if (_uEnd > (uint32_t)_n) _uEnd = (uint32_t)_n;\n")
		sb.WriteString("            for (uint32_t _ui = _uStart; _ui < _uEnd; _ui++) {\n                const int _i = (int)_ui;\n")
	} else {
		sb.WriteString("            if (_gIdx >= _n) continue;\n")
		sb.WriteString("            for (uint32_t _ui = (uint32_t)_gIdx; _ui < (uint32_t)_n; _ui += _stride) {\n                const int _i = (int)_ui;\n")
	}
	for _, ln := range comp.lines {
		sb.WriteString("                " + strings.TrimLeft(ln, " ") + "\n")
	}
	fmt.Fprintf(&sb, "                if (!_has) { _cur = _el; _has = 1u; } else { _cur = %s(_cur, _el); }\n", combineFn)
	sb.WriteString("            }\n")
	sb.WriteString("            _tg_acc[_tid] = _cur;\n            _tg_act[_tid] = _has;\n")
	sb.WriteString("        }\n")
	if fp.HasShortCircuitBool() {
		fmt.Fprintf(&sb, "        for (int _step = 1; _step < %d; _step <<= 1) {\n", tgSize)
		fmt.Fprintf(&sb, "            for (int _tid = 0; _tid + _step < %d; _tid += (_step << 1)) {\n", tgSize)
		fmt.Fprintf(&sb, "                if (_tg_act[_tid] && _tg_act[_tid + _step]) { _tg_acc[_tid] = %s(_tg_acc[_tid], _tg_acc[_tid + _step]); }\n", combineFn)
		sb.WriteString("                else if (!_tg_act[_tid] && _tg_act[_tid + _step]) { _tg_acc[_tid] = _tg_acc[_tid + _step]; _tg_act[_tid] = 1u; }\n")
		sb.WriteString("            }\n        }\n")
	} else {
		fmt.Fprintf(&sb, "        for (int _half = %d; _half >= 1; _half >>= 1) {\n", tgSize/2)
		sb.WriteString("            for (int _tid = 0; _tid < _half; _tid++) {\n")
		fmt.Fprintf(&sb, "                if (_tg_act[_tid] && _tg_act[_tid + _half]) { _tg_acc[_tid] = %s(_tg_acc[_tid], _tg_acc[_tid + _half]); }\n", combineFn)
		sb.WriteString("                else if (!_tg_act[_tid] && _tg_act[_tid + _half]) { _tg_acc[_tid] = _tg_acc[_tid + _half]; _tg_act[_tid] = 1u; }\n")
		sb.WriteString("            }\n        }\n")
	}
	sb.WriteString("        if (_tg_act[0]) { _p2_acc[_g] = _tg_acc[0]; _p2_act[_g] = 1u; }\n")
	sb.WriteString("    }\n")
	sb.WriteString("    if (_tf != 0u) { __atomic_fetch_or(_c->_tf_ptr, _tf, __ATOMIC_RELAXED); }\n")
	sb.WriteString("}\n\n")

	fmt.Fprintf(&sb, "LAM_NOINLINE static void %s(%s) {\n", helperName, strings.Join(params, ", "))
	fmt.Fprintf(&sb, "    const int _n = (%s);\n", nExpr)
	if allowZero {
		sb.WriteString("    if (_n < 0) { *out_flt = LAM_FAULT_OOB; *fault_bits |= LAM_FAULT_OOB; return; }\n")
	} else {
		sb.WriteString("    if (_n <= 0) { *out_flt = LAM_FAULT_OOB; *fault_bits |= LAM_FAULT_OOB; return; }\n")
	}
	fmt.Fprintf(&sb, "    int _ng = (int)(((uint32_t)_n + %du - 1u) / %du);\n", tgSize, tgSize)
	fmt.Fprintf(&sb, "    if (_ng > %d) _ng = %d;\n", maxGroups, maxGroups)
	fmt.Fprintf(&sb, "    const uint32_t _stride = (uint32_t)_ng * %du;\n", tgSize)
	fmt.Fprintf(&sb, "    %s _p2_acc[%d];\n    uint8_t _p2_act[%d];\n", stateTy, maxGroups, maxGroups)
	sb.WriteString("    memset(_p2_acc, 0, sizeof(_p2_acc));\n    memset(_p2_act, 0, sizeof(_p2_act));\n")
	if fp.HasShortCircuitBool() {
		sb.WriteString("    const uint32_t _chunk = ((uint32_t)_n + _stride - 1u) / _stride;\n")
	}
	sb.WriteString("    uint32_t _tf = 0u;\n")
	if allowZero {
		zLines := emitZeroLenShift3DFaultLinesC([]*LayBufView{view}, "_tf")
		if len(zLines) > 0 {
			sb.WriteString("    if (_n == 0) {\n")
			for _, zl := range zLines {
				sb.WriteString("        " + zl + "\n")
			}
			sb.WriteString("    }\n")
		}
	}
	pInits := append([]string(nil), ctxInits...)
	pInits = append(pInits, "_n", "_stride")
	if fp.HasShortCircuitBool() {
		pInits = append(pInits, "_chunk")
	}
	pInits = append(pInits, "_p2_acc", "_p2_act", "&_tf")
	fmt.Fprintf(&sb, "    %s _pctx = { %s };\n", ctxType, strings.Join(pInits, ", "))
	fmt.Fprintf(&sb, "    if (_n >= 2048 && _ng >= 4) { lam_par_for(_ng, 4, 1, %s, &_pctx); } else { %s(&_pctx, 0, _ng); }\n", workFn, workFn)
	if fp.HasShortCircuitBool() {
		fmt.Fprintf(&sb, "    for (int _step = 1; _step < %d; _step <<= 1) {\n", maxGroups)
		fmt.Fprintf(&sb, "        for (int _tid = 0; _tid + _step < %d; _tid += (_step << 1)) {\n", maxGroups)
		fmt.Fprintf(&sb, "            if (_p2_act[_tid] && _p2_act[_tid + _step]) { _p2_acc[_tid] = %s(_p2_acc[_tid], _p2_acc[_tid + _step]); }\n", combineFn)
		sb.WriteString("            else if (!_p2_act[_tid] && _p2_act[_tid + _step]) { _p2_acc[_tid] = _p2_acc[_tid + _step]; _p2_act[_tid] = 1u; }\n")
		sb.WriteString("        }\n    }\n")
	} else {
		fmt.Fprintf(&sb, "    for (int _half = %d; _half >= 1; _half >>= 1) {\n", maxGroups/2)
		sb.WriteString("        for (int _tid = 0; _tid < _half; _tid++) {\n")
		fmt.Fprintf(&sb, "            if (_p2_act[_tid] && _p2_act[_tid + _half]) { _p2_acc[_tid] = %s(_p2_acc[_tid], _p2_acc[_tid + _half]); }\n", combineFn)
		sb.WriteString("            else if (!_p2_act[_tid] && _p2_act[_tid + _half]) { _p2_acc[_tid] = _p2_acc[_tid + _half]; _p2_act[_tid] = 1u; }\n")
		sb.WriteString("        }\n    }\n")
	}
	for _, cl := range compEnd.constLines {
		sb.WriteString("    " + strings.TrimSpace(cl) + "\n")
	}
	for _, ln := range compEnd.lines {
		sb.WriteString("    " + strings.TrimLeft(ln, " ") + "\n")
	}
	sb.WriteString("}")

	call := fmt.Sprintf("%s(%s);", helperName, strings.Join(callArgs, ", "))
	return sb.String(), call, usesDF64, constDecls, nil
}

func emitAdditiveStateStruct(accShape Shape, target Target, prefix string) (stateTy string, addFn string, decl string, leafKinds []Kind, usesDF64 bool) {
	leafKinds, _ = FlattenLayValueLeaves(accShape, "acc")
	stateTy = prefix + "_acc_t"
	addFn = prefix + "_add"
	inlineQual := "static inline"
	if target == TargetMetal {
		inlineQual = "inline"
	}
	var sb strings.Builder
	sb.WriteString("typedef struct {\n")
	numEmitted := 0
	for k, lk := range leafKinds {
		if lk != KindFloat64 {
			continue
		}
		if target != TargetC {
			usesDF64 = true
		}
		fmt.Fprintf(&sb, "    %s v%d;\n", foldWorkType(lk, target), k)
		numEmitted++
	}
	for k, lk := range leafKinds {
		if lk == KindFloat64 || lk == KindBool || lk == KindZeroCot {
			continue
		}
		fmt.Fprintf(&sb, "    %s v%d;\n", foldWorkType(lk, target), k)
		numEmitted++
	}
	for k, lk := range leafKinds {
		if lk != KindBool {
			continue
		}
		fmt.Fprintf(&sb, "    %s v%d;\n", foldWorkType(lk, target), k)
		numEmitted++
	}
	if numEmitted == 0 {
		fmt.Fprintf(&sb, "    %s _empty;\n", foldWorkType(KindBool, target))
	}
	fmt.Fprintf(&sb, "} %s;\n\n", stateTy)
	fmt.Fprintf(&sb, "%s %s %s(%s a, %s b) {\n    %s out = a;\n", inlineQual, stateTy, addFn, stateTy, stateTy, stateTy)
	for k, lk := range leafKinds {
		switch lk {
		case KindZeroCot:
			continue
		case KindFloat64:
			if target != TargetC {
				fmt.Fprintf(&sb, "    out.v%d = df64_add(a.v%d, b.v%d);\n", k, k, k)
			} else {
				fmt.Fprintf(&sb, "    out.v%d = a.v%d + b.v%d;\n", k, k, k)
			}
		case KindInt:
			if target == TargetMetal {
				fmt.Fprintf(&sb, "    out.v%d = (int)((uint)a.v%d + (uint)b.v%d);\n", k, k, k)
			} else {
				fmt.Fprintf(&sb, "    out.v%d = (int32_t)((uint32_t)a.v%d + (uint32_t)b.v%d);\n", k, k, k)
			}
		case KindBool:
			fmt.Fprintf(&sb, "    out.v%d = (a.v%d != 0u || b.v%d != 0u) ? 1u : 0u;\n", k, k, k)
		default:
			fmt.Fprintf(&sb, "    out.v%d = a.v%d + b.v%d;\n", k, k, k)
		}
	}
	sb.WriteString("    return out;\n}")
	return stateTy, addFn, sb.String(), leafKinds, usesDF64
}

func emitLayReduce2DHelperC(
	plan *LayKernelPlan,
	st LayStmt,
	target Target,
	reg *layCTypeReg,
	helperName string,
	hostExpr func(string) string,
) (helperSrc string, callLine string, usesDF64 bool, constDecls []string, err error) {
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	outerElem := DefaultConcreteShape(st.OuterView.ElemShape)
	innerElem := DefaultConcreteShape(st.InnerView.ElemShape)
	peNames, peShapes := buildPlyParamList(st.BlockPars, []Shape{outerElem, innerElem}, st.HostCaps, st.HostCapShapes, st.BufCaps)
	retSh := st.AccShape
	peRes, err := PartialEvalBody(plan.Corpus, st.PlyBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   true,
		ReturnShape:              &retSh,
		ForbidRuntimeBufferLoops: true,
	})
	if err != nil {
		return "", "", false, nil, err
	}

	stateTy, addFn, stateDecl, leafKinds, stateDF64 := emitAdditiveStateStruct(st.AccShape, target, helperName)
	if stateDF64 {
		usesDF64 = true
	}

	views := []*LayBufView{st.OuterView, st.InnerView}
	physBufs := collectViewPhysBufs(views, st.BufCaps)
	hostVars := collectViewHostVars(views, st.HostCaps)

	var params []string
	var callArgs []string
	var ctxDecls []string
	var ctxUnpacks []string
	var ctxInits []string
	for _, dp := range plan.DimParams {
		dn := "dim_" + sanitizeABIIdent(dp)
		params = append(params, "int32_t "+dn)
		callArgs = append(callArgs, dn)
		ctxDecls = append(ctxDecls, "int32_t "+dn+";")
		ctxUnpacks = append(ctxUnpacks, fmt.Sprintf("const int32_t %s = _c->%s; (void)%s;", dn, dn, dn))
		ctxInits = append(ctxInits, dn)
	}
	for _, bid := range physBufs {
		meta := plan.Bufs[bid]
		if sz, _ := LayElemLayout(meta.ElemShape, target); sz > 0 {
			cTy := reg.cType(meta.ElemShape)
			params = append(params, fmt.Sprintf("const %s* %s", cTy, bid))
			callArgs = append(callArgs, bid)
			ctxDecls = append(ctxDecls, fmt.Sprintf("const %s* %s;", cTy, bid))
			ctxUnpacks = append(ctxUnpacks, fmt.Sprintf("const %s* restrict %s = _c->%s; (void)%s;", cTy, bid, bid, bid))
			ctxInits = append(ctxInits, bid)
		}
	}
	seenHV := map[string]bool{}
	addHV := func(hv string) {
		if hv == "" || seenHV[hv] {
			return
		}
		seenHV[hv] = true
		shC := DefaultConcreteShape(plan.HostShapes[hv])
		if sz, _ := LayElemLayout(shC, target); sz > 0 {
			cTy := reg.cType(shC)
			params = append(params, fmt.Sprintf("%s %s", cTy, hv))
			callArgs = append(callArgs, hv)
			ctxDecls = append(ctxDecls, fmt.Sprintf("%s %s;", cTy, hv))
			ctxUnpacks = append(ctxUnpacks, fmt.Sprintf("const %s %s = _c->%s; (void)%s;", cTy, hv, hv, hv))
			ctxInits = append(ctxInits, hv)
		}
		params = append(params, fmt.Sprintf("uint32_t %s_flt", hv))
		callArgs = append(callArgs, hv+"_flt")
		ctxDecls = append(ctxDecls, fmt.Sprintf("uint32_t %s_flt;", hv))
		ctxUnpacks = append(ctxUnpacks, fmt.Sprintf("const uint32_t %s_flt = _c->%s_flt; (void)%s_flt;", hv, hv, hv))
		ctxInits = append(ctxInits, hv+"_flt")
		if isCompositeHostFaultShape(shC) {
			fTy := reg.faultType(shC)
			params = append(params, fmt.Sprintf("%s %s_eflt", fTy, hv))
			callArgs = append(callArgs, hv+"_eflt")
			ctxDecls = append(ctxDecls, fmt.Sprintf("%s %s_eflt;", fTy, hv))
			ctxUnpacks = append(ctxUnpacks, fmt.Sprintf("const %s %s_eflt = _c->%s_eflt; (void)%s_eflt;", fTy, hv, hv, hv))
			ctxInits = append(ctxInits, hv+"_eflt")
		}
	}
	addHV(st.InitHostVar)
	for _, hv := range hostVars {
		addHV(hv)
	}
	params = append(params, fmt.Sprintf("%s* out_buf", reg.cType(st.AccShape)), "uint32_t* fault_bits")
	callArgs = append(callArgs, st.OutBufID, "fault_bits")

	mExpr := layDimCExpr(st.OuterView.Dim, hostExpr)
	pExpr := layDimCExpr(st.InnerView.Dim, hostExpr)

	// Compile inner `(m, p)` evaluation body:
	comp := newCompiler(peRes.Corpus, target)
	comp.fnName = helperName + "_pair"
	comp.knownConsts = peRes.KnownConsts
	comp.pushHeapScope()
	mSym, err := readLayViewElemSym(comp, reg, st.OuterView, "_m", "_mLen", hostExpr)
	if err != nil {
		return "", "", false, nil, err
	}
	pSym, err := readLayViewElemSym(comp, reg, st.InnerView, "_p", "_pLen", hostExpr)
	if err != nil {
		return "", "", false, nil, err
	}
	env := &symEnv{vars: map[string]SymVal{
		st.BlockPars[0]: mSym,
		st.BlockPars[1]: pSym,
	}}
	for i, hc := range st.HostCaps {
		env.vars[layHostCapParam(hc)] = readHostVarSym(comp, hc, hc+"_flt", hc+"_eflt", st.HostCapShapes[i])
	}
	for _, bc := range st.BufCaps {
		bLen := layDimCExpr(bc.Dim, hostExpr)
		elSh := bc.ElemShape
		bID := bc.BufID
		env.vars[bc.VarName] = SymVal{
			Kind:  KindArray,
			Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
			Arr: &SymArray{
				Len:       bc.Dim.Concrete,
				LenExpr:   bLen,
				ElemShape: elSh,
				ElemAt: func(cc *compiler, idx string) (SymVal, error) {
					return readGuardedLayBufElemSym(cc, reg, fmt.Sprintf("%s[%s]", bID, idx), bLen, elSh), nil
				},
			},
		}
	}
	pairRes, err := comp.evalBody(peRes.Body, env)
	if err != nil {
		return "", "", false, nil, err
	}
	var pairLeaves []SymVal
	if err := flattenSymScalars(comp, pairRes, st.AccShape, &pairLeaves); err != nil {
		return "", "", false, nil, err
	}
	var pairFaults []string
	pairFaults = append(pairFaults, comp.viewFaults...)
	if mSym.FaultExpr != "" {
		pairFaults = append(pairFaults, mSym.FaultExpr)
	}
	if pSym.FaultExpr != "" {
		pairFaults = append(pairFaults, pSym.FaultExpr)
	}
	if pairRes.FaultExpr != "" {
		pairFaults = append(pairFaults, pairRes.FaultExpr)
	}
	comp.emit("%s _el;", stateTy)
	for k, lk := range leafKinds {
		if lk == KindZeroCot {
			continue
		}
		lv := pairLeaves[k]
		if lv.FaultExpr != "" {
			pairFaults = append(pairFaults, lv.FaultExpr)
		}
		if lk == KindFloat {
			if target == TargetC {
				pairFaults = append(pairFaults, fmt.Sprintf("(lam_isfinite_f64(%s) ? 0u : LAM_FAULT_NONFINITE)", lv.Expr))
			} else {
				pairFaults = append(pairFaults, fmt.Sprintf("(lam_isfinite_f32(%s) ? 0u : LAM_FAULT_NONFINITE)", lv.Expr))
			}
		} else if lk == KindFloat64 {
			if target == TargetC {
				pairFaults = append(pairFaults, fmt.Sprintf("(lam_isfinite_f64(%s) ? 0u : LAM_FAULT_NONFINITE)", lv.Expr))
			} else {
				usesDF64 = true
				pairFaults = append(pairFaults, fmt.Sprintf("(df64_isfinite(%s) ? 0u : LAM_FAULT_NONFINITE)", lv.Expr))
			}
		}
		comp.emit("_el.v%d = %s;", k, lv.Expr)
	}
	pfExpr := comp.orFaultExprs(pairFaults...)
	if pfExpr != "" {
		comp.emit("_tf |= %s;", pfExpr)
	}
	comp.popAndEmitHeapScope()
	if comp.usesDF64 || comp.hasHoistedDF64 {
		usesDF64 = true
	}
	constDecls = append(constDecls, comp.fileConstDecls...)

	// Compile `init` unpack + per-row `out_buf[_m]` store:
	compInit := newCompiler(plan.Corpus, target)
	initSym := readTypedLValToSym(compInit, st.InitHostVar, st.AccShape)
	var initLeaves []SymVal
	if err := flattenSymScalars(compInit, initSym, st.AccShape, &initLeaves); err != nil {
		return "", "", false, nil, err
	}
	compInit.emit("%s _init_st;", stateTy)
	for k, lk := range leafKinds {
		if lk == KindZeroCot {
			continue
		}
		if lk == KindBool {
			compInit.emit("_init_st.v%d = (%s) ? 1u : 0u;", k, initLeaves[k].Expr)
		} else {
			compInit.emit("_init_st.v%d = %s;", k, initLeaves[k].Expr)
		}
	}

	compStore := newCompiler(plan.Corpus, target)
	rowSyms := make([]SymVal, len(leafKinds))
	for k, lk := range leafKinds {
		if lk == KindZeroCot {
			rowSyms[k] = SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}
		} else if lk == KindBool {
			rowSyms[k] = SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: fmt.Sprintf("(_row_st.v%d != 0u)", k)}
		} else {
			rowSyms[k] = SymVal{Kind: lk, Shape: ScalarShape(lk), Expr: fmt.Sprintf("_row_st.v%d", k)}
		}
	}
	rIdx := 0
	rowVal := rebuildSymFromFlatScalars(rowSyms, &rIdx, st.AccShape)
	var rowFaults []string
	if err := writeSymToTypedLVal(compStore, "out_buf[_m]", rowVal, st.AccShape, &rowFaults); err != nil {
		return "", "", false, nil, err
	}
	rfExpr := compStore.orFaultExprs(rowFaults...)
	if rfExpr != "" {
		compStore.emit("_tf |= %s;", rfExpr)
	}

	var sb strings.Builder
	sb.WriteString(stateDecl + "\n\n")
	tgSize, maxSplitK := LayReduce2DTreeDims(st.AccShape)
	r2dCtxType := helperName + "_pctx_t"
	r2dWorkFn := helperName + "_pwork"
	outCType := reg.cType(st.AccShape)
	fmt.Fprintf(&sb, "typedef struct {\n")
	for _, d := range ctxDecls {
		fmt.Fprintf(&sb, "    %s\n", d)
	}
	fmt.Fprintf(&sb, "    %s* out_buf;\n    int _mLen;\n    int _pLen;\n    int _splitK;\n    int _pStride;\n    %s _init_st;\n    uint32_t* _tf_ptr;\n", outCType, stateTy)
	fmt.Fprintf(&sb, "} %s;\n\n", r2dCtxType)
	fmt.Fprintf(&sb, "static void %s(void* _vctx, int32_t _m_start, int32_t _m_end) {\n", r2dWorkFn)
	fmt.Fprintf(&sb, "    const %s* _c = (const %s*)_vctx;\n", r2dCtxType, r2dCtxType)
	for _, u := range ctxUnpacks {
		fmt.Fprintf(&sb, "    %s\n", u)
	}
	fmt.Fprintf(&sb, "    %s* restrict out_buf = _c->out_buf;\n    const int _mLen = _c->_mLen; (void)_mLen;\n    const int _pLen = _c->_pLen;\n    const int _splitK = _c->_splitK;\n    const int _pStride = _c->_pStride;\n    const %s _init_st = _c->_init_st;\n    uint32_t _tf = 0u;\n", outCType, stateTy)
	for _, cl := range comp.constLines {
		sb.WriteString("    " + strings.TrimSpace(cl) + "\n")
	}
	sb.WriteString("    for (int _m = _m_start; _m < _m_end; _m++) {\n")
	fmt.Fprintf(&sb, "        %s _tiles[%d];\n        uint8_t _tAct[%d];\n", stateTy, maxSplitK, maxSplitK)
	sb.WriteString("        memset(_tAct, 0, sizeof(_tAct));\n")
	sb.WriteString("        for (int _tile = 0; _tile < _splitK; _tile++) {\n")
	fmt.Fprintf(&sb, "            %s _tg_acc[%d];\n            uint8_t _tg_act[%d];\n", stateTy, tgSize, tgSize)
	sb.WriteString("            memset(_tg_act, 0, sizeof(_tg_act));\n")
	fmt.Fprintf(&sb, "            for (int _tid = 0; _tid < %d; _tid++) {\n", tgSize)
	fmt.Fprintf(&sb, "                int _pStart = _tile * %d + _tid;\n", tgSize)
	sb.WriteString("                if (_pStart >= _pLen) continue;\n")
	sb.WriteString("                uint8_t _has = 0u;\n")
	fmt.Fprintf(&sb, "                %s _cur;\n                memset(&_cur, 0, sizeof(_cur));\n", stateTy)
	sb.WriteString("                for (uint32_t _up = (uint32_t)_pStart; _up < (uint32_t)_pLen; _up += (uint32_t)_pStride) {\n                    const int _p = (int)_up;\n")
	for _, ln := range comp.lines {
		sb.WriteString("                    " + strings.TrimLeft(ln, " ") + "\n")
	}
	fmt.Fprintf(&sb, "                    if (!_has) { _cur = _el; _has = 1u; } else { _cur = %s(_cur, _el); }\n", addFn)
	sb.WriteString("                }\n")
	sb.WriteString("                _tg_acc[_tid] = _cur;\n                _tg_act[_tid] = _has;\n")
	sb.WriteString("            }\n")
	fmt.Fprintf(&sb, "            for (int _half = %d; _half >= 1; _half >>= 1) {\n", tgSize/2)
	sb.WriteString("                for (int _tid = 0; _tid < _half; _tid++) {\n")
	fmt.Fprintf(&sb, "                    if (_tg_act[_tid] && _tg_act[_tid + _half]) { _tg_acc[_tid] = %s(_tg_acc[_tid], _tg_acc[_tid + _half]); }\n", addFn)
	sb.WriteString("                    else if (!_tg_act[_tid] && _tg_act[_tid + _half]) { _tg_acc[_tid] = _tg_acc[_tid + _half]; _tg_act[_tid] = 1u; }\n")
	sb.WriteString("                }\n            }\n")
	sb.WriteString("            if (_tg_act[0]) { _tiles[_tile] = _tg_acc[0]; _tAct[_tile] = 1u; }\n")
	sb.WriteString("        }\n")
	fmt.Fprintf(&sb, "        for (int _half = %d; _half >= 1; _half >>= 1) {\n", maxSplitK/2)
	sb.WriteString("            for (int _tid = 0; _tid < _half; _tid++) {\n")
	fmt.Fprintf(&sb, "                if (_tAct[_tid] && _tAct[_tid + _half]) { _tiles[_tid] = %s(_tiles[_tid], _tiles[_tid + _half]); }\n", addFn)
	sb.WriteString("                else if (!_tAct[_tid] && _tAct[_tid + _half]) { _tiles[_tid] = _tiles[_tid + _half]; _tAct[_tid] = 1u; }\n")
	sb.WriteString("            }\n        }\n")
	fmt.Fprintf(&sb, "        %s _row_st = _tAct[0] ? %s(_init_st, _tiles[0]) : _init_st;\n", stateTy, addFn)
	for _, cl := range compStore.constLines {
		sb.WriteString("        " + strings.TrimSpace(cl) + "\n")
	}
	for _, ln := range compStore.lines {
		sb.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
	}
	sb.WriteString("    }\n")
	sb.WriteString("    if (_tf != 0u) { __atomic_fetch_or(_c->_tf_ptr, _tf, __ATOMIC_RELAXED); }\n")
	sb.WriteString("}\n\n")

	fmt.Fprintf(&sb, "LAM_NOINLINE static void %s(%s) {\n", helperName, strings.Join(params, ", "))
	fmt.Fprintf(&sb, "    const int _mLen = (%s);\n    const int _pLen = (%s);\n", mExpr, pExpr)
	if allowZero {
		sb.WriteString("    if (_mLen < 0 || _pLen < 0) { *fault_bits |= LAM_FAULT_OOB; return; }\n")
		sb.WriteString("    if (_mLen == 0) {\n")
		for _, zl := range emitZeroLenShift3DFaultLinesC([]*LayBufView{st.OuterView}, "*fault_bits") {
			sb.WriteString("        " + zl + "\n")
		}
		iz := emitZeroLenShift3DFaultLinesC([]*LayBufView{st.InnerView}, "*fault_bits")
		if len(iz) > 0 {
			sb.WriteString("        if (_pLen == 0) {\n")
			for _, zl := range iz {
				sb.WriteString("            " + zl + "\n")
			}
			sb.WriteString("        }\n")
		}
		sb.WriteString("        return;\n    }\n")
	} else {
		sb.WriteString("    if (_mLen <= 0 || _pLen <= 0) { *fault_bits |= LAM_FAULT_OOB; return; }\n")
	}
	for _, cl := range compInit.constLines {
		sb.WriteString("    " + strings.TrimSpace(cl) + "\n")
	}
	for _, ln := range compInit.lines {
		sb.WriteString("    " + strings.TrimLeft(ln, " ") + "\n")
	}
	fmt.Fprintf(&sb, "    int _splitK = (_pLen + %d - 1) / %d;\n", tgSize, tgSize)
	fmt.Fprintf(&sb, "    if (_splitK > %d) _splitK = %d;\n", maxSplitK, maxSplitK)
	fmt.Fprintf(&sb, "    const int _pStride = _splitK * %d;\n", tgSize)
	fmt.Fprintf(&sb, "    uint32_t _tf = %s_flt;\n", st.InitHostVar)
	if allowZero {
		pZeroLines := append(
			emitActiveLenShift3DFaultLinesC([]*LayBufView{st.OuterView}, "_mLen", "_tf"),
			emitZeroLenShift3DFaultLinesC([]*LayBufView{st.InnerView}, "_tf")...,
		)
		if len(pZeroLines) > 0 {
			sb.WriteString("    if (_pLen == 0) {\n")
			for _, pl := range pZeroLines {
				sb.WriteString("        " + pl + "\n")
			}
			sb.WriteString("    }\n")
		}
	}
	r2dInits := append([]string(nil), ctxInits...)
	r2dInits = append(r2dInits, "out_buf", "_mLen", "_pLen", "_splitK", "_pStride", "_init_st", "&_tf")
	fmt.Fprintf(&sb, "    %s _pctx = { %s };\n", r2dCtxType, strings.Join(r2dInits, ", "))
	fmt.Fprintf(&sb, "    if ((int64_t)_mLen * (int64_t)_pLen >= 2048 && _mLen >= 16) { lam_par_for(_mLen, 16, 8, %s, &_pctx); } else { %s(&_pctx, 0, _mLen); }\n", r2dWorkFn, r2dWorkFn)
	sb.WriteString("    *fault_bits |= _tf;\n}")

	call := fmt.Sprintf("%s(%s);", helperName, strings.Join(callArgs, ", "))
	return sb.String(), call, usesDF64, constDecls, nil
}

// =============================================================================
// Apple Metal MSL Compute Shaders + Objective-C Batched Command-Buffer Driver
// =============================================================================

func compileLayPlanMetal(plan *LayKernelPlan, fnName string) (*CompiledLayKernel, error) {
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	mslReg := newLayCTypeReg(TargetMetal)
	hostReg := newLayCTypeReg(TargetCEmu) // identical byte layout to TargetMetal!

	registerAllTypes := func(r *layCTypeReg, t Target) {
		for _, in := range plan.Inputs {
			if in.IsBuf {
				r.cType(in.ElemShape)
			} else {
				r.cType(in.HostShape)
			}
		}
		for _, out := range plan.Outputs {
			if out.IsBuf {
				r.cType(out.ElemShape)
			} else {
				r.cType(out.HostShape)
			}
		}
		for _, bid := range plan.BufOrder {
			meta := plan.Bufs[bid]
			if sz, _ := LayElemLayout(meta.ElemShape, t); sz > 0 {
				r.cType(meta.ElemShape)
			}
		}
		var hKeys []string
		for hv := range plan.HostShapes {
			hKeys = append(hKeys, hv)
		}
		sort.Strings(hKeys)
		for _, hv := range hKeys {
			shC := DefaultConcreteShape(plan.HostShapes[hv])
			if sz, _ := LayElemLayout(shC, t); sz > 0 {
				r.cType(shC)
			}
			if isCompositeHostFaultShape(shC) {
				r.faultType(shC)
			}
		}
	}
	registerAllTypes(mslReg, TargetMetal)
	registerAllTypes(hostReg, TargetCEmu)

	var mslConstDecls []string
	seenMSLConst := map[string]bool{}
	var hostConstDecls []string
	seenHostConst := map[string]bool{}
	mslUsesDF64 := false
	hostUsesDF64 := false
	hostUsesLU := false
	hostUsesScatter := false
	hostUsesMetalKrylov := false

	var mslKernels []string
	var stageNames []string
	psoIdxByName := map[string]int{}
	addStageShader := func(kName, code string) int {
		idx := len(stageNames)
		stageNames = append(stageNames, kName)
		psoIdxByName[kName] = idx
		mslKernels = append(mslKernels, code)
		return idx
	}
	mslStageDedup := map[string]int{}
	registerDedupMetalShader := func(kName, ksWithPlaceholder string, comp *compiler) int {
		const placeholder = "__LAM_MTL_STAGE__"
		var keyBuf strings.Builder
		keyBuf.WriteString(ksWithPlaceholder)
		keyBuf.WriteString("\n--CONSTS--\n")
		for _, d := range comp.fileConstDecls {
			keyBuf.WriteString(d)
			keyBuf.WriteByte('\n')
		}
		sum := sha256.Sum256([]byte(keyBuf.String()))
		key := hex.EncodeToString(sum[:])
		if existingIdx, ok := mslStageDedup[key]; ok {
			return existingIdx
		}
		finalKS := strings.ReplaceAll(ksWithPlaceholder, placeholder, kName)
		for _, d := range comp.fileConstDecls {
			rd := strings.ReplaceAll(d, placeholder, kName)
			if !seenMSLConst[rd] {
				seenMSLConst[rd] = true
				mslConstDecls = append(mslConstDecls, rd)
			}
		}
		idx := addStageShader(kName, finalKS)
		mslStageDedup[key] = idx
		return idx
	}
	mslStagePairDedup := map[string][2]int{}
	registerDedupMetalStagePair := func(kBase, combinedWithPlaceholder string, constDecls []string) (int, int) {
		const placeholder = "__LAM_MTL_STAGE__"
		var keyBuf strings.Builder
		keyBuf.WriteString(combinedWithPlaceholder)
		keyBuf.WriteString("\n--CONSTS--\n")
		for _, d := range constDecls {
			keyBuf.WriteString(d)
			keyBuf.WriteByte('\n')
		}
		sum := sha256.Sum256([]byte(keyBuf.String()))
		key := hex.EncodeToString(sum[:])
		if pair, ok := mslStagePairDedup[key]; ok {
			return pair[0], pair[1]
		}
		finalKS := strings.ReplaceAll(combinedWithPlaceholder, placeholder, kBase)
		for _, d := range constDecls {
			rd := strings.ReplaceAll(d, placeholder, kBase)
			if !seenMSLConst[rd] {
				seenMSLConst[rd] = true
				mslConstDecls = append(mslConstDecls, rd)
			}
		}
		p1Name := kBase + "_p1"
		p2Name := kBase + "_p2"
		pso1 := len(stageNames)
		stageNames = append(stageNames, p1Name)
		psoIdxByName[p1Name] = pso1
		pso2 := len(stageNames)
		stageNames = append(stageNames, p2Name)
		psoIdxByName[p2Name] = pso2
		mslKernels = append(mslKernels, finalKS)
		mslStagePairDedup[key] = [2]int{pso1, pso2}
		return pso1, pso2
	}
	mslStageTripleDedup := map[string][3]int{}
	registerDedupMetalStageTriple := func(kBase, combinedWithPlaceholder string, constDecls []string) (int, int, int) {
		const placeholder = "__LAM_MTL_STAGE__"
		var keyBuf strings.Builder
		keyBuf.WriteString(combinedWithPlaceholder)
		keyBuf.WriteString("\n--CONSTS--\n")
		for _, d := range constDecls {
			keyBuf.WriteString(d)
			keyBuf.WriteByte('\n')
		}
		sum := sha256.Sum256([]byte(keyBuf.String()))
		key := hex.EncodeToString(sum[:])
		if triple, ok := mslStageTripleDedup[key]; ok {
			return triple[0], triple[1], triple[2]
		}
		finalKS := strings.ReplaceAll(combinedWithPlaceholder, placeholder, kBase)
		for _, d := range constDecls {
			rd := strings.ReplaceAll(d, placeholder, kBase)
			if !seenMSLConst[rd] {
				seenMSLConst[rd] = true
				mslConstDecls = append(mslConstDecls, rd)
			}
		}
		p1Name := kBase + "_p1"
		p2Name := kBase + "_p2"
		tName := kBase + "_tiled"
		pso1 := len(stageNames)
		stageNames = append(stageNames, p1Name)
		psoIdxByName[p1Name] = pso1
		pso2 := len(stageNames)
		stageNames = append(stageNames, p2Name)
		psoIdxByName[p2Name] = pso2
		psoT := len(stageNames)
		stageNames = append(stageNames, tName)
		psoIdxByName[tName] = psoT
		mslKernels = append(mslKernels, finalKS)
		mslStageTripleDedup[key] = [3]int{pso1, pso2, psoT}
		return pso1, pso2, psoT
	}

	var hostHelpers []string
	hostHelperDedup := map[string]string{}
	escapingHostVar := computeLayEscapingHostVars(plan)

	outPtrByBufID := map[string]string{}
	outPtrByHostVar := map[string][]string{}
	outIdx := 0
	var mapResultOutputs func(v LayVal)
	mapResultOutputs = func(v LayVal) {
		switch v.Kind {
		case LayValHost:
			if sz, _ := LayElemLayout(v.HostShape, TargetMetal); sz > 0 {
				outPtrByHostVar[v.HostVar] = append(outPtrByHostVar[v.HostVar], plan.Outputs[outIdx].Name)
				outIdx++
			}
		case LayValBuf:
			if sz, _ := LayElemLayout(v.View.ElemShape, TargetMetal); sz > 0 {
				outPtrByBufID[v.View.BufID] = plan.Outputs[outIdx].Name
				outIdx++
			}
		case LayValPair:
			mapResultOutputs(*v.Left)
			mapResultOutputs(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				mapResultOutputs(f)
			}
		}
	}
	mapResultOutputs(plan.Result)

	fixedMTLBuf := map[string]bool{}
	declaredInterMTLBuf := map[string]bool{}
	for _, in := range plan.Inputs {
		if in.IsBuf {
			fixedMTLBuf[in.Name] = true
		}
	}
	for bid := range outPtrByBufID {
		fixedMTLBuf[bid] = true
	}
	var interMTLBufs []string

	var hostLines []string
	emitHost := func(indent int, format string, args ...any) {
		hostLines = append(hostLines, strings.Repeat("    ", indent)+fmt.Sprintf(format, args...))
	}
	hostExpr := func(hv string) string { return hv }

	ensureMTLBufAllocated := func(indent int, bufID string, elemShape Shape, dim LayDim) {
		if fixedMTLBuf[bufID] {
			return
		}
		sz, _ := LayElemLayout(elemShape, TargetMetal)
		if sz == 0 {
			return
		}
		if !declaredInterMTLBuf[bufID] {
			declaredInterMTLBuf[bufID] = true
			interMTLBufs = append(interMTLBufs, bufID)
		}
		nExpr := layDimCExpr(dim, hostExpr)
		emitHost(indent, "if (%s == nil) {", bufID)
		emitHost(indent+1, "NSUInteger _bytes = (NSUInteger)((%s) > 0 ? (%s) : 1) * %du;", nExpr, nExpr, sz)
		emitHost(indent+1, "%s = [dev newBufferWithLength:_bytes options:MTLResourceStorageModeShared];", bufID)
		emitHost(indent, "}")
	}

	stageCounter := 0
	hostRunOutliner := &layHostRunOutliner{
		plan:            plan,
		target:          TargetCEmu,
		reg:             hostReg,
		fnName:          fnName,
		escapingHostVar: escapingHostVar,
		bufArgExpr: func(bid, cTy string) string {
			return fmt.Sprintf("(const %s*)[%s contents]", cTy, bid)
		},
		stageCounter:   &stageCounter,
		stageDedup:     hostHelperDedup,
		helpers:        &hostHelpers,
		seenConstDecl:  seenHostConst,
		fileConstDecls: &hostConstDecls,
		usesDF64:       &hostUsesDF64,
	}

	var emitStmtsMetal func(stmts []LayStmt, indent int) error
	emitStmtsMetal = func(stmts []LayStmt, indent int) error {
		for stmtIdx := 0; stmtIdx < len(stmts); stmtIdx++ {
			if stmts[stmtIdx].Kind == LayStmtHost {
				runEnd := stmtIdx + 1
				for runEnd < len(stmts) && stmts[runEnd].Kind == LayStmtHost {
					runEnd++
				}
				if runEnd-stmtIdx >= layMinOutlinedHostRun {
					needFlush := false
					for k := stmtIdx; k < runEnd; k++ {
						if len(stmts[k].HostBufCaps) > 0 {
							needFlush = true
							break
						}
					}
					if needFlush {
						emitHost(indent, "lam_flush_gpu(&cb, &enc);")
					}
					if err := hostRunOutliner.emitRun(stmts[stmtIdx:runEnd], indent, emitHost); err != nil {
						return err
					}
					stmtIdx = runEnd - 1
					continue
				}
			}
			st := stmts[stmtIdx]
			switch st.Kind {
			case LayStmtHost:
				if len(st.HostBufCaps) > 0 {
					emitHost(indent, "lam_flush_gpu(&cb, &enc);")
				}
				peNames := append([]string(nil), st.HostInVars...)
				peShapes := make([]Shape, len(st.HostInShapes))
				for i, s := range st.HostInShapes {
					peShapes[i] = DefaultConcreteShape(s)
				}
				for _, bc := range st.HostBufCaps {
					peNames = append(peNames, bc.VarName)
					if bc.Dim.Concrete > 0 {
						peShapes = append(peShapes, ArrayShape(bc.Dim.Concrete, bc.ElemShape))
					} else {
						peShapes = append(peShapes, SymbolicArrayShape(bc.Dim.Display(), bc.ElemShape))
					}
				}
				outConcrete := DefaultConcreteShape(st.OutHostShape)
				peRes, err := PartialEvalBody(plan.Corpus, ast.Body{Result: st.HostExpr}, false, Shape{}, peNames, peShapes, PEOptions{
					HoistInlineConstArrays:   true,
					ReturnShape:              &outConcrete,
					ForbidRuntimeBufferLoops: true,
				})
				if err != nil {
					return err
				}
				stageCounter++
				comp := newCompiler(peRes.Corpus, TargetCEmu)
				comp.fnName = fmt.Sprintf("%s_host_%d", fnName, stageCounter)
				comp.knownConsts = peRes.KnownConsts
				env := &symEnv{vars: make(map[string]SymVal)}
				for i, hv := range st.HostInVars {
					env.vars[hv] = readHostVarSym(comp, hv, hv+"_flt", hv+"_eflt", peShapes[i])
				}
				for _, bc := range st.HostBufCaps {
					bLen := layDimCExpr(bc.Dim, hostExpr)
					elSh := bc.ElemShape
					bID := bc.BufID
					cTy := hostReg.cType(elSh)
					env.vars[bc.VarName] = SymVal{
						Kind:  KindArray,
						Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
						Arr: &SymArray{
							Len:       bc.Dim.Concrete,
							LenExpr:   bLen,
							ElemShape: elSh,
							ElemAt: func(cc *compiler, idx string) (SymVal, error) {
								return readGuardedLayBufElemSym(cc, hostReg, fmt.Sprintf("((const %s*)[%s contents])[%s]", cTy, bID, idx), bLen, elSh), nil
							},
						},
					}
				}
				resSym, err := comp.evalBody(peRes.Body, env)
				if err != nil {
					return err
				}
				if err := writeHostVarSym(comp, st.OutHostVar, st.OutHostVar+"_flt", st.OutHostVar+"_eflt", resSym, outConcrete); err != nil {
					return err
				}
				if comp.usesDF64 || comp.hasHoistedDF64 {
					hostUsesDF64 = true
				}
				for _, cd := range comp.fileConstDecls {
					if !seenHostConst[cd] {
						seenHostConst[cd] = true
						hostConstDecls = append(hostConstDecls, cd)
					}
				}
				emitHost(indent, "{")
				for _, cl := range comp.constLines {
					emitHost(indent+1, "%s", strings.TrimSpace(cl))
				}
				for _, ln := range comp.lines {
					emitHost(indent+1, "%s", strings.TrimLeft(ln, " "))
				}
				for i := len(comp.heapScopes[0]) - 1; i >= 0; i-- {
					emitHost(indent+1, "free(%s);", comp.heapScopes[0][i])
				}
				emitHost(indent, "}")

			case LayStmtMatView, LayStmtCollect:
				ensureMTLBufAllocated(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				stageCounter++
				kName := fmt.Sprintf("%s_s%d", fnName, stageCounter)
				views := st.Views
				if st.Kind == LayStmtMatView {
					views = []*LayBufView{st.SrcView}
				}
				hostDisp, df64Used, err := buildMetal1DStage(plan, st, mslReg, hostReg, kName, views, registerDedupMetalShader)
				if err != nil {
					return err
				}
				if df64Used {
					mslUsesDF64 = true
				}
				for _, ln := range hostDisp {
					emitHost(indent, "%s", ln)
				}

			case LayStmtUnzip:
				for j, bid := range st.UnzipBufIDs {
					ensureMTLBufAllocated(indent, bid, st.UnzipElemShapes[j], st.OutDim)
				}
				stageCounter++
				kName := fmt.Sprintf("%s_unz%d", fnName, stageCounter)
				hostDisp, df64Used, err := buildMetalUnzip1DStage(plan, st, mslReg, hostReg, kName, registerDedupMetalShader)
				if err != nil {
					return err
				}
				if df64Used {
					mslUsesDF64 = true
				}
				for _, ln := range hostDisp {
					emitHost(indent, "%s", ln)
				}

			case LayStmtInject:
				stageCounter++
				kBase := fmt.Sprintf("%s_inj%d", fnName, stageCounter)
				hostDisp, df64MSL, df64Host, err := buildMetalInjectStage(plan, st, mslReg, hostReg, kBase, registerDedupMetalStagePair)
				if err != nil {
					return err
				}
				if df64MSL {
					mslUsesDF64 = true
				}
				if df64Host {
					hostUsesDF64 = true
				}
				for _, ln := range hostDisp {
					emitHost(indent, "%s", ln)
				}
				if isCompositeHostFaultShape(st.AccShape) {
					emitHost(indent, "memset(&%s_eflt, 0, sizeof(%s_eflt)); %s_eflt.top = %s_flt;", st.OutHostVar, st.OutHostVar, st.OutHostVar, st.OutHostVar)
				}

			case LayStmtReduce2D:
				ensureMTLBufAllocated(indent, st.OutBufID, st.AccShape, st.OuterView.Dim)
				stageCounter++
				kBase := fmt.Sprintf("%s_r2d%d", fnName, stageCounter)
				hostDisp, df64MSL, err := buildMetalReduce2DStage(plan, st, mslReg, hostReg, kBase, registerDedupMetalStagePair, registerDedupMetalStageTriple)
				if err != nil {
					return err
				}
				if df64MSL {
					mslUsesDF64 = true
				}
				for _, ln := range hostDisp {
					emitHost(indent, "%s", ln)
				}

			case LayStmtIf:
				emitHost(indent, "*(uint32_t*)[fault_buf contents] |= %s_flt;", st.CondHostVar)
				emitHost(indent, "if (%s != 0) {", st.CondHostVar)
				if err := emitStmtsMetal(st.ThenStmts, indent+1); err != nil {
					return err
				}
				for _, bs := range st.BranchSlots {
					if bs.IsBuf {
						if sz, _ := LayElemLayout(bs.ElemShape, TargetMetal); sz > 0 {
							ensureMTLBufAllocated(indent+1, bs.OutID, bs.ElemShape, bs.Dim)
							nExpr := layDimCExpr(bs.Dim, hostExpr)
							emitHost(indent+1, "if (%s != %s && (%s) > 0) {", bs.OutID, bs.ThenID, nExpr)
							emitHost(indent+2, "lam_flush_gpu(&cb, &enc);")
							emitHost(indent+2, "memcpy([%s contents], [%s contents], (size_t)(%s) * %du);", bs.OutID, bs.ThenID, nExpr, sz)
							emitHost(indent+1, "}")
						}
					} else {
						if sz, _ := LayElemLayout(bs.HostShape, TargetCEmu); sz > 0 {
							emitHost(indent+1, "%s = %s;", bs.OutID, bs.ThenID)
						}
						emitHost(indent+1, "%s_flt = %s_flt | %s_flt;", bs.OutID, bs.ThenID, st.CondHostVar)
						if isCompositeHostFaultShape(bs.HostShape) {
							emitHost(indent+1, "%s_eflt = %s_eflt; %s_eflt.top |= %s_flt;", bs.OutID, bs.ThenID, bs.OutID, st.CondHostVar)
						}
					}
				}
				emitHost(indent, "} else {")
				if err := emitStmtsMetal(st.ElseStmts, indent+1); err != nil {
					return err
				}
				for _, bs := range st.BranchSlots {
					if bs.IsBuf {
						if sz, _ := LayElemLayout(bs.ElemShape, TargetMetal); sz > 0 {
							ensureMTLBufAllocated(indent+1, bs.OutID, bs.ElemShape, bs.Dim)
							nExpr := layDimCExpr(bs.Dim, hostExpr)
							emitHost(indent+1, "if (%s != %s && (%s) > 0) {", bs.OutID, bs.ElseID, nExpr)
							emitHost(indent+2, "lam_flush_gpu(&cb, &enc);")
							emitHost(indent+2, "memcpy([%s contents], [%s contents], (size_t)(%s) * %du);", bs.OutID, bs.ElseID, nExpr, sz)
							emitHost(indent+1, "}")
						}
					} else {
						if sz, _ := LayElemLayout(bs.HostShape, TargetCEmu); sz > 0 {
							emitHost(indent+1, "%s = %s;", bs.OutID, bs.ElseID)
						}
						emitHost(indent+1, "%s_flt = %s_flt | %s_flt;", bs.OutID, bs.ElseID, st.CondHostVar)
						if isCompositeHostFaultShape(bs.HostShape) {
							emitHost(indent+1, "%s_eflt = %s_eflt; %s_eflt.top |= %s_flt;", bs.OutID, bs.ElseID, bs.OutID, st.CondHostVar)
						}
					}
				}
				emitHost(indent, "}")

			case LayStmtLuSolve:
				hostUsesLU = true
				ensureMTLBufAllocated(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				nExpr := layDimCExpr(st.LuDim, hostExpr)
				emitHost(indent, "lam_flush_gpu(&cb, &enc);")
				emitHost(indent, "lam_lu_solve_f64([%s contents], [%s contents], [%s contents], (%s), (uint32_t*)[fault_buf contents]);",
					st.LuMatBufID, st.LuRhsBufID, st.OutBufID, nExpr)

			case LayStmtLuFactor:
				hostUsesLU = true
				ensureMTLBufAllocated(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				ensureMTLBufAllocated(indent, st.LuOutPivBufID, ScalarShape(KindInt), st.LuDim)
				nExpr := layDimCExpr(st.LuDim, hostExpr)
				emitHost(indent, "lam_flush_gpu(&cb, &enc);")
				emitHost(indent, "lam_lu_factor_f64([%s contents], [%s contents], (int32_t*)[%s contents], (%s), (uint32_t*)[fault_buf contents]);",
					st.LuMatBufID, st.OutBufID, st.LuOutPivBufID, nExpr)

			case LayStmtLuSolveFactored:
				hostUsesLU = true
				ensureMTLBufAllocated(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				nExpr := layDimCExpr(st.LuDim, hostExpr)
				trInt := 0
				if st.LuTranspose {
					trInt = 1
				}
				emitHost(indent, "lam_flush_gpu(&cb, &enc);")
				emitHost(indent, "lam_lu_solve_factored_f64([%s contents], (const int32_t*)[%s contents], [%s contents], [%s contents], (%s), %d, (uint32_t*)[fault_buf contents]);",
					st.LuMatBufID, st.LuPivBufID, st.LuRhsBufID, st.OutBufID, nExpr, trInt)

			case LayStmtKrylov:
				hostUsesMetalKrylov = true
				mslUsesDF64 = true
				ensureMetalKrylovShaders(
					st.KrylovIsBiCGSTAB,
					func(name string) bool { _, ok := psoIdxByName[name]; return ok },
					func(name, code string) { addStageShader(name, code) },
				)
				ensureMTLBufAllocated(indent, st.KrylovOpInBufID, st.KrylovElemShape, st.KrylovDim)
				ensureMTLBufAllocated(indent, st.KrylovPreInBufID, st.KrylovElemShape, st.KrylovDim)
				ensureMTLBufAllocated(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				stageCounter++
				err := emitLayKrylovMetalObjC(
					st, stageCounter, psoIdxByName, hostExpr, emitHost, indent,
					func(subIndent int) error { return emitStmtsMetal(st.KrylovOpStmts, subIndent) },
					func(subIndent int) error { return emitStmtsMetal(st.KrylovPreStmts, subIndent) },
				)
				if err != nil {
					return err
				}

			case LayStmtConverge:
				hostUsesLU = true
				for _, sl := range st.ConvSlots {
					if sl.IsBuf {
						ensureMTLBufAllocated(indent, sl.InID, sl.ElemShape, sl.Dim)
						ensureMTLBufAllocated(indent, sl.OutID, sl.ElemShape, sl.Dim)
					}
				}
				stageCounter++
				allConvStmts := st.convAllStepStmts()
				err := emitLayConvergeLoop(
					st, stageCounter, TargetMetal, hostReg, hostExpr, emitHost, indent,
					func(subIndent int) error { return emitStmtsMetal(allConvStmts, subIndent) },
				)
				if err != nil {
					return err
				}

			case LayStmtScatterAdd:
				hostUsesScatter = true
				ensureMTLBufAllocated(indent, st.OutBufID, st.OutElemShape, st.OutDim)
				stageCounter++
				kName := fmt.Sprintf("%s_sca%d", fnName, stageCounter)
				hostDisp, df64MSL, err := buildMetalScatterAddStage(plan, st, mslReg, hostReg, kName, registerDedupMetalShader)
				if err != nil {
					return err
				}
				if df64MSL {
					mslUsesDF64 = true
				}
				for _, ln := range hostDisp {
					emitHost(indent, "%s", ln)
				}

			case LayStmtEvolve:
				for i, sl := range st.EvolveSlots {
					if sl.IsBuf {
						ensureMTLBufAllocated(indent, sl.InID, sl.ElemShape, sl.Dim)
						ensureMTLBufAllocated(indent, sl.OutID, sl.ElemShape, sl.Dim)
						if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
							ensureMTLBufAllocated(indent, st.EvolveAnchorBufIDs[i], sl.ElemShape, plan.Bufs[st.EvolveAnchorBufIDs[i]].Dim)
						}
					} else if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
						ensureMTLBufAllocated(indent, st.EvolveAnchorBufIDs[i], sl.HostShape, plan.Bufs[st.EvolveAnchorBufIDs[i]].Dim)
					}
				}
				stageCounter++
				err := emitLayEvolveLoop(
					st, stageCounter, TargetMetal, hostReg, hostExpr, emitHost, indent,
					func(subIndent int) error { return emitStmtsMetal(st.EvolveStepStmts, subIndent) },
				)
				if err != nil {
					return err
				}

			case LayStmtEvolveBwd:
				hostUsesScatter = true
				for _, sl := range st.EvolveSlots {
					if sl.IsBuf {
						ensureMTLBufAllocated(indent, sl.InID, sl.ElemShape, sl.Dim)
					}
				}
				for _, sl := range st.EvolveBwdCotSlots {
					if sl.IsBuf {
						ensureMTLBufAllocated(indent, sl.InID, sl.ElemShape, sl.Dim)
						ensureMTLBufAllocated(indent, sl.OutID, sl.ElemShape, sl.Dim)
					}
				}
				for _, sl := range st.EvolveBwdOuterSlots {
					if sl.IsBuf {
						ensureMTLBufAllocated(indent, sl.OutID, sl.ElemShape, sl.Dim)
					}
				}
				stageCounter++
				err := emitLayEvolveBwdLoop(
					st, stageCounter, TargetMetal, hostReg, hostExpr, emitHost, indent,
					func(subIndent int) error { return emitStmtsMetal(st.EvolveStepStmts, subIndent) },
					func(subIndent int) error { return emitStmtsMetal(st.EvolveBwdStepStmts, subIndent) },
				)
				if err != nil {
					return err
				}
			}
		}
		return nil
	}

	if err := emitStmtsMetal(plan.Stmts, 1); err != nil {
		return nil, err
	}
	emitHost(1, "lam_flush_gpu(&cb, &enc);")

	var outHostKeys []string
	for hv := range outPtrByHostVar {
		outHostKeys = append(outHostKeys, hv)
	}
	sort.Strings(outHostKeys)
	for _, hv := range outHostKeys {
		for _, outPtr := range outPtrByHostVar[hv] {
			emitHost(1, "*%s = %s;", outPtr, hv)
		}
		emitHost(1, "*fault_bits |= %s_flt;", hv)
	}
	var commitZeroSizeFaults func(v LayVal)
	commitZeroSizeFaults = func(v LayVal) {
		switch v.Kind {
		case LayValHost:
			if sz, _ := LayElemLayout(v.HostShape, TargetCEmu); sz == 0 {
				emitHost(1, "*fault_bits |= %s_flt;", v.HostVar)
			}
		case LayValPair:
			commitZeroSizeFaults(*v.Left)
			commitZeroSizeFaults(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				commitZeroSizeFaults(f)
			}
		}
	}
	commitZeroSizeFaults(plan.Result)
	emitHost(1, "*fault_bits |= *(const uint32_t*)[fault_buf contents];")

	// Assemble `.metal` shader source:
	provHdr := FormatProvenanceHeader(plan.Corpus)
	var msl strings.Builder
	msl.WriteString(provHdr)
	msl.WriteString("#include <metal_stdlib>\nusing namespace metal;\n")
	msl.WriteString(metalRuntimeHelpers)
	if mslUsesDF64 {
		msl.WriteString(metalDF64Runtime)
	}
	msl.WriteString("\n")
	for _, td := range mslReg.decls {
		msl.WriteString(td + "\n\n")
	}
	for _, fd := range mslReg.faultDecls {
		msl.WriteString(fd + "\n\n")
	}
	for _, cd := range mslConstDecls {
		msl.WriteString(cd + "\n")
	}
	for _, ks := range mslKernels {
		msl.WriteString("\n" + ks + "\n")
	}

	// Assemble Objective-C host driver function:
	var drvParams []string
	drvParams = append(drvParams, "id<MTLDevice> dev", "id<MTLCommandQueue> queue", "id<MTLComputePipelineState> __strong * psos")
	for _, dp := range plan.DimParams {
		drvParams = append(drvParams, fmt.Sprintf("int32_t dim_%s", sanitizeABIIdent(dp)))
	}
	for _, in := range plan.Inputs {
		if in.IsBuf {
			drvParams = append(drvParams, fmt.Sprintf("id<MTLBuffer> %s", in.Name))
		} else {
			drvParams = append(drvParams, fmt.Sprintf("%s %s", hostReg.cType(in.HostShape), in.Name))
		}
	}
	for _, out := range plan.Outputs {
		if out.IsBuf {
			drvParams = append(drvParams, fmt.Sprintf("id<MTLBuffer> %s", out.Name))
		} else {
			drvParams = append(drvParams, fmt.Sprintf("%s* %s", hostReg.cType(out.HostShape), out.Name))
		}
	}
	drvParams = append(drvParams, "uint32_t* fault_bits")

	var drv strings.Builder
	drv.WriteString("#import <Foundation/Foundation.h>\n#import <Metal/Metal.h>\n#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n")
	drv.WriteString("#if defined(__GNUC__) || defined(__clang__)\n#define LAM_NOINLINE __attribute__((noinline))\n#else\n#define LAM_NOINLINE\n#endif\n")
	drv.WriteString(cEmuRuntimeHelpers)
	if hostUsesDF64 {
		drv.WriteString(cEmuDF64Runtime)
	}
	if hostUsesLU {
		drv.WriteString("\n" + cLayLUHelpers + "\n")
	}
	if hostUsesScatter {
		drv.WriteString(cLayParHeaders)
		drv.WriteString("\n" + cLayParRuntime + "\n")
		drv.WriteString("\n" + cLayScatterHelpers + "\n")
	}
	if hostUsesMetalKrylov {
		drv.WriteString("\n" + objcMetalKrylovHelpers + "\n")
	}
	drv.WriteString("\n")
	for _, td := range hostReg.decls {
		drv.WriteString(td + "\n\n")
	}
	for _, fd := range hostReg.faultDecls {
		drv.WriteString(fd + "\n\n")
	}
	for _, cd := range hostConstDecls {
		drv.WriteString(cd + "\n")
	}
	for _, hh := range hostHelpers {
		drv.WriteString("\n" + hh + "\n")
	}
	drv.WriteString(`
static inline void lam_ensure_gpu(id<MTLCommandQueue> queue, id<MTLCommandBuffer>* cb, id<MTLComputeCommandEncoder>* enc) {
    if (*cb == nil) { *cb = [queue commandBuffer]; }
    if (*enc == nil) { *enc = [*cb computeCommandEncoder]; }
}
static inline void lam_flush_gpu(id<MTLCommandBuffer>* cb, id<MTLComputeCommandEncoder>* enc) {
    if (*enc != nil) { [*enc endEncoding]; *enc = nil; }
    if (*cb != nil) { [*cb commit]; [*cb waitUntilCompleted]; *cb = nil; }
}
static inline void lam_bind_args(id<MTLComputeCommandEncoder> enc, id<MTLDevice> dev, const void* ptr, NSUInteger len, NSUInteger idx) {
    if (len <= 4096) {
        [enc setBytes:ptr length:len atIndex:idx];
    } else {
        id<MTLBuffer> _ab = [dev newBufferWithBytes:ptr length:len options:MTLResourceStorageModeShared];
        [enc setBuffer:_ab offset:0 atIndex:idx];
    }
}
`)

	fmt.Fprintf(&drv, "\nstatic void %s_metal_run(%s) {\n", fnName, strings.Join(drvParams, ", "))
	for _, dp := range plan.DimParams {
		dn := "dim_" + sanitizeABIIdent(dp)
		if allowZero {
			fmt.Fprintf(&drv, "    if (%s < 0) { *fault_bits |= LAM_FAULT_OOB; return; }\n", dn)
		} else {
			fmt.Fprintf(&drv, "    if (%s <= 0) { *fault_bits |= LAM_FAULT_OOB; return; }\n", dn)
		}
	}
	for _, bid := range plan.BufOrder {
		meta := plan.Bufs[bid]
		if len(meta.Dim.Atoms) > 1 {
			fmt.Fprintf(&drv, "    {\n        int64_t _p = 1;\n")
			for _, a := range meta.Dim.Atoms {
				aExpr := a
				if _, err := strconv.Atoi(a); err != nil {
					aExpr = "dim_" + sanitizeABIIdent(a)
				}
				if allowZero {
					fmt.Fprintf(&drv, "        _p *= (int64_t)(%s);\n        if (_p < 0 || _p > 2147483647LL) { *fault_bits |= LAM_FAULT_OOB; return; }\n", aExpr)
				} else {
					fmt.Fprintf(&drv, "        _p *= (int64_t)(%s);\n        if (_p <= 0 || _p > 2147483647LL) { *fault_bits |= LAM_FAULT_OOB; return; }\n", aExpr)
				}
			}
			fmt.Fprintf(&drv, "    }\n")
		}
	}

	fmt.Fprintf(&drv, "    id<MTLBuffer> fault_buf = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];\n")
	fmt.Fprintf(&drv, "    *(uint32_t*)[fault_buf contents] = 0u;\n")
	fmt.Fprintf(&drv, "    id<MTLCommandBuffer> cb = nil;\n    id<MTLComputeCommandEncoder> enc = nil;\n")

	var hostVarKeys []string
	for hv := range plan.HostShapes {
		hostVarKeys = append(hostVarKeys, hv)
	}
	sort.Strings(hostVarKeys)
	for _, hv := range hostVarKeys {
		if !escapingHostVar[hv] {
			continue
		}
		shC := DefaultConcreteShape(plan.HostShapes[hv])
		isABIIn := false
		for _, in := range plan.Inputs {
			if !in.IsBuf && in.Name == hv {
				isABIIn = true
				break
			}
		}
		var dl strings.Builder
		dl.WriteString("    ")
		if !isABIIn {
			if sz, _ := LayElemLayout(shC, TargetCEmu); sz > 0 {
				cTy := hostReg.cType(shC)
				fmt.Fprintf(&dl, "%s %s = %s; ", cTy, hv, layCZeroInit(cTy))
			}
		}
		fmt.Fprintf(&dl, "uint32_t %s_flt = 0u;", hv)
		if isCompositeHostFaultShape(shC) {
			fmt.Fprintf(&dl, " %s %s_eflt = {0};", hostReg.faultType(shC), hv)
		}
		dl.WriteByte('\n')
		drv.WriteString(dl.String())
	}
	for _, dp := range plan.DimParams {
		if hv, ok := plan.DimHostVars[dp]; ok {
			fmt.Fprintf(&drv, "    %s = dim_%s;\n", hv, sanitizeABIIdent(dp))
		}
	}

	var outBufKeys []string
	for bid := range outPtrByBufID {
		outBufKeys = append(outBufKeys, bid)
	}
	sort.Strings(outBufKeys)
	for _, bid := range outBufKeys {
		fmt.Fprintf(&drv, "    id<MTLBuffer> %s = %s;\n", bid, outPtrByBufID[bid])
	}
	for _, bid := range interMTLBufs {
		fmt.Fprintf(&drv, "    id<MTLBuffer> %s = nil;\n", bid)
	}

	for _, ln := range hostLines {
		drv.WriteString(ln + "\n")
	}
	drv.WriteString("}\n")

	return &CompiledLayKernel{
		Target:     TargetMetal,
		FnName:     fnName,
		Source:     msl.String(),
		HostDriver: drv.String(),
		StageNames: stageNames,
		DimParams:  plan.DimParams,
		Inputs:     plan.Inputs,
		Outputs:    plan.Outputs,
		UsesDF64:   mslUsesDF64 || hostUsesDF64,
	}, nil
}

type metalStageIBSpec struct {
	mslType string
	bufID   string
}

type metalStageHVSpec struct {
	hasVal       bool
	mslValType   string
	hostValType  string
	hasEflt      bool
	mslEfltType  string
	hostEfltType string
	hv           string
}

type metalStageCanon struct {
	dAtoms        []string
	ibSpecs       []metalStageIBSpec
	hSpecs        []metalStageHVSpec
	canonPhysBufs []string
	hvExpr        func(string) string
	bufExpr       func(string) string
	dimExpr       func(string) string
}

func newMetalStageCanon(
	plan *LayKernelPlan,
	mslReg, hostReg *layCTypeReg,
	views []*LayBufView,
	hostCaps []string,
	bufCaps []LayCapturedBuf,
	extraHostVars ...string,
) *metalStageCanon {
	mc := &metalStageCanon{}
	dimAtoms := collectViewDimAtoms(views, bufCaps)
	dimMap := make(map[string]string, len(dimAtoms))
	for i, a := range dimAtoms {
		dimMap[a] = fmt.Sprintf("_args._d%d", i)
		mc.dAtoms = append(mc.dAtoms, a)
	}

	physBufs := collectViewPhysBufs(views, bufCaps)
	bufMap := make(map[string]string, len(physBufs))
	for _, bid := range physBufs {
		meta := plan.Bufs[bid]
		if sz, _ := LayElemLayout(meta.ElemShape, TargetMetal); sz > 0 {
			cn := fmt.Sprintf("_ib%d", len(mc.ibSpecs))
			bufMap[bid] = cn
			mc.canonPhysBufs = append(mc.canonPhysBufs, cn)
			mc.ibSpecs = append(mc.ibSpecs, metalStageIBSpec{
				mslType: mslReg.cType(meta.ElemShape),
				bufID:   bid,
			})
		}
	}

	hostVars := collectViewHostVars(views, hostCaps)
	seenHV := make(map[string]bool, len(hostVars)+len(extraHostVars))
	for _, hv := range hostVars {
		seenHV[hv] = true
	}
	for _, hv := range extraHostVars {
		if hv != "" && !seenHV[hv] {
			seenHV[hv] = true
			hostVars = append(hostVars, hv)
		}
	}
	for _, bc := range bufCaps {
		if bc.Dim.HostVar != "" && !seenHV[bc.Dim.HostVar] {
			seenHV[bc.Dim.HostVar] = true
			hostVars = append(hostVars, bc.Dim.HostVar)
		}
	}
	hvMap := make(map[string]string, len(hostVars))
	for i, hv := range hostVars {
		hvMap[hv] = fmt.Sprintf("_args._h%d", i)
		shC := DefaultConcreteShape(plan.HostShapes[hv])
		sz, _ := LayElemLayout(shC, TargetMetal)
		hsp := metalStageHVSpec{hv: hv}
		if sz > 0 {
			hsp.hasVal = true
			hsp.mslValType = mslReg.cType(shC)
			hsp.hostValType = hostReg.cType(shC)
		}
		if isCompositeHostFaultShape(shC) {
			hsp.hasEflt = true
			hsp.mslEfltType = mslReg.faultType(shC)
			hsp.hostEfltType = hostReg.faultType(shC)
		}
		mc.hSpecs = append(mc.hSpecs, hsp)
	}

	mc.hvExpr = func(hv string) string {
		if cn, ok := hvMap[hv]; ok {
			return cn
		}
		return "_args." + hv
	}
	mc.bufExpr = func(bid string) string {
		if cn, ok := bufMap[bid]; ok {
			return cn
		}
		return bid
	}
	mc.dimExpr = func(a string) string {
		if cn, ok := dimMap[a]; ok {
			return cn
		}
		return "_args.dim_" + sanitizeABIIdent(a)
	}
	return mc
}

func (mc *metalStageCanon) finalize(
	comp *compiler,
	stageNHostExpr string,
) (
	mslArgFields []string,
	hostArgFields []string,
	hostAssigns []string,
	mslBufParams []string,
	hostBindLines []string,
	nextBufSlot int,
) {
	return mc.finalizeMulti(
		[]*compiler{comp},
		[]string{"    int _stage_n;"},
		[]string{"    int32_t _stage_n;"},
		[]string{fmt.Sprintf("_a._stage_n = (%s);", stageNHostExpr)},
	)
}

func (mc *metalStageCanon) finalizeMulti(
	comps []*compiler,
	leadingMSL []string,
	leadingHost []string,
	leadingAssigns []string,
) (
	mslArgFields []string,
	hostArgFields []string,
	hostAssigns []string,
	mslBufParams []string,
	hostBindLines []string,
	nextBufSlot int,
) {
	dOldToNew := map[int]int{}
	ibOldToNew := map[int]int{}
	hOldToNew := map[int]int{}
	var dOrder, ibOrder, hOrder []int

	scanLine := func(ln string) {
		for _, m := range reStageParamTok.FindAllStringSubmatch(ln, -1) {
			idx, _ := strconv.Atoi(m[2])
			switch m[1] {
			case "_d":
				if idx < len(mc.dAtoms) {
					if _, ok := dOldToNew[idx]; !ok {
						dOldToNew[idx] = len(dOrder)
						dOrder = append(dOrder, idx)
					}
				}
			case "_ib":
				if idx < len(mc.ibSpecs) {
					if _, ok := ibOldToNew[idx]; !ok {
						ibOldToNew[idx] = len(ibOrder)
						ibOrder = append(ibOrder, idx)
					}
				}
			case "_h":
				if idx < len(mc.hSpecs) {
					if _, ok := hOldToNew[idx]; !ok {
						hOldToNew[idx] = len(hOrder)
						hOrder = append(hOrder, idx)
					}
				}
			}
		}
	}
	for _, comp := range comps {
		for _, cl := range comp.constLines {
			scanLine(cl)
		}
		for _, ln := range comp.lines {
			scanLine(ln)
		}
	}
	rewriteLine := func(ln string) string {
		return reStageParamTok.ReplaceAllStringFunc(ln, func(tok string) string {
			m := reStageParamTok.FindStringSubmatch(tok)
			if m == nil {
				return tok
			}
			idx, _ := strconv.Atoi(m[2])
			switch m[1] {
			case "_d":
				if nIdx, ok := dOldToNew[idx]; ok {
					return fmt.Sprintf("_d%d%s", nIdx, m[3])
				}
			case "_ib":
				if nIdx, ok := ibOldToNew[idx]; ok {
					return fmt.Sprintf("_ib%d%s", nIdx, m[3])
				}
			case "_h":
				if nIdx, ok := hOldToNew[idx]; ok {
					return fmt.Sprintf("_h%d%s", nIdx, m[3])
				}
			}
			return tok
		})
	}
	for _, comp := range comps {
		for i, cl := range comp.constLines {
			comp.constLines[i] = rewriteLine(cl)
		}
		for i, ln := range comp.lines {
			comp.lines[i] = rewriteLine(ln)
		}
	}

	mslArgFields = append(mslArgFields, leadingMSL...)
	hostArgFields = append(hostArgFields, leadingHost...)
	hostAssigns = append(hostAssigns, leadingAssigns...)

	for newIdx, oldIdx := range dOrder {
		dn := "dim_" + sanitizeABIIdent(mc.dAtoms[oldIdx])
		mslArgFields = append(mslArgFields, fmt.Sprintf("    int _d%d;", newIdx))
		hostArgFields = append(hostArgFields, fmt.Sprintf("    int32_t _d%d;", newIdx))
		hostAssigns = append(hostAssigns, fmt.Sprintf("_a._d%d = %s;", newIdx, dn))
	}
	for newIdx, oldIdx := range hOrder {
		hs := mc.hSpecs[oldIdx]
		if hs.hasVal {
			mslArgFields = append(mslArgFields, fmt.Sprintf("    %s _h%d;", hs.mslValType, newIdx))
			hostArgFields = append(hostArgFields, fmt.Sprintf("    %s _h%d;", hs.hostValType, newIdx))
			hostAssigns = append(hostAssigns, fmt.Sprintf("_a._h%d = %s;", newIdx, hs.hv))
		}
		mslArgFields = append(mslArgFields, fmt.Sprintf("    uint _h%d_flt;", newIdx))
		hostArgFields = append(hostArgFields, fmt.Sprintf("    uint32_t _h%d_flt;", newIdx))
		hostAssigns = append(hostAssigns, fmt.Sprintf("_a._h%d_flt = %s_flt;", newIdx, hs.hv))
		if hs.hasEflt {
			mslArgFields = append(mslArgFields, fmt.Sprintf("    %s _h%d_eflt;", hs.mslEfltType, newIdx))
			hostArgFields = append(hostArgFields, fmt.Sprintf("    %s _h%d_eflt;", hs.hostEfltType, newIdx))
			hostAssigns = append(hostAssigns, fmt.Sprintf("_a._h%d_eflt = %s_eflt;", newIdx, hs.hv))
		}
	}

	bufIdx := 0
	for newIdx, oldIdx := range ibOrder {
		ibs := mc.ibSpecs[oldIdx]
		mslBufParams = append(mslBufParams, fmt.Sprintf("    device const %s* _ib%d [[buffer(%d)]],", ibs.mslType, newIdx, bufIdx))
		hostBindLines = append(hostBindLines, fmt.Sprintf("[enc setBuffer:%s offset:0 atIndex:%d];", ibs.bufID, bufIdx))
		bufIdx++
	}
	return mslArgFields, hostArgFields, hostAssigns, mslBufParams, hostBindLines, bufIdx
}

func buildMetal1DStage(
	plan *LayKernelPlan,
	st LayStmt,
	mslReg, hostReg *layCTypeReg,
	kName string,
	views []*LayBufView,
	registerStage func(name, ksWithPlaceholder string, comp *compiler) int,
) (hostLines []string, usesDF64 bool, err error) {
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	comp := newCompiler(plan.Corpus, TargetMetal)
	var peRes *PEResult
	if st.Kind == LayStmtCollect {
		parShapes := make([]Shape, len(views))
		for i, vw := range views {
			parShapes[i] = DefaultConcreteShape(vw.ElemShape)
		}
		peNames, peShapes := buildPlyParamList(st.BlockPars, parShapes, st.HostCaps, st.HostCapShapes, st.BufCaps)
		retSh := st.OutElemShape
		peRes, err = PartialEvalBody(plan.Corpus, st.PlyBody, false, Shape{}, peNames, peShapes, PEOptions{
			HoistInlineConstArrays:   true,
			ReturnShape:              &retSh,
			ForbidRuntimeBufferLoops: true,
		})
		if err != nil {
			return nil, false, err
		}
		comp = newCompiler(peRes.Corpus, TargetMetal)
		comp.knownConsts = peRes.KnownConsts
	}
	const placeholder = "__LAM_MTL_STAGE__"
	comp.fnName = placeholder

	mc := newMetalStageCanon(plan, mslReg, hostReg, views, st.HostCaps, st.BufCaps)
	nExprHost := layDimCExpr(st.OutDim, func(hv string) string { return hv })

	var resSym SymVal
	if st.Kind == LayStmtMatView {
		resSym, err = readLayViewElemSymWithMap(comp, mslReg, st.SrcView, "((int)gid)", "_args._stage_n", mc.hvExpr, mc.bufExpr, mc.dimExpr)
		if err != nil {
			return nil, false, err
		}
	} else {
		env := &symEnv{vars: make(map[string]SymVal)}
		for i, bp := range st.BlockPars {
			vs, vErr := readLayViewElemSymWithMap(comp, mslReg, views[i], "((int)gid)", "_args._stage_n", mc.hvExpr, mc.bufExpr, mc.dimExpr)
			if vErr != nil {
				return nil, false, vErr
			}
			env.vars[bp] = vs
		}
		for i, hc := range st.HostCaps {
			ch := mc.hvExpr(hc)
			env.vars[layHostCapParam(hc)] = readHostVarSym(comp, ch, ch+"_flt", ch+"_eflt", st.HostCapShapes[i])
		}
		for _, bc := range st.BufCaps {
			bLen := layDimShaderExprWithMap(comp, bc.Dim, mc.hvExpr, mc.dimExpr)
			elSh := bc.ElemShape
			bName := mc.bufExpr(bc.BufID)
			env.vars[bc.VarName] = SymVal{
				Kind:  KindArray,
				Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
				Arr: &SymArray{
					Len:       bc.Dim.Concrete,
					LenExpr:   bLen,
					ElemShape: elSh,
					ElemAt: func(cc *compiler, idx string) (SymVal, error) {
						return readGuardedLayBufElemSym(cc, mslReg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
					},
				},
			}
		}
		resSym, err = comp.evalBody(peRes.Body, env)
		if err != nil {
			return nil, false, err
		}
	}

	var faults []string
	faults = append(faults, comp.viewFaults...)
	outSz, _ := LayElemLayout(st.OutElemShape, TargetMetal)
	if outSz > 0 {
		if err := writeSymToTypedLVal(comp, "out_buf[gid]", resSym, st.OutElemShape, &faults); err != nil {
			return nil, false, err
		}
	} else if resSym.FaultExpr != "" {
		faults = append(faults, resSym.FaultExpr)
	}
	comp.emitThreadFaultCommit(faults, mc.canonPhysBufs...)
	if comp.usesDF64 || comp.hasHoistedDF64 {
		usesDF64 = true
	}

	mslArgFields, hostArgFields, hostAssigns, mslBufParams, bindLines, bufIdx := mc.finalize(comp, nExprHost)

	argsStruct := placeholder + "_args_t"
	var ks strings.Builder
	ks.WriteString("typedef struct {\n" + strings.Join(mslArgFields, "\n") + "\n} " + argsStruct + ";\n\n")
	fmt.Fprintf(&ks, "kernel void %s(\n", placeholder)
	for _, bp := range mslBufParams {
		ks.WriteString(bp + "\n")
	}
	if outSz > 0 {
		fmt.Fprintf(&ks, "    device %s* out_buf [[buffer(%d)]],\n", mslReg.cType(st.OutElemShape), bufIdx)
		bindLines = append(bindLines, fmt.Sprintf("[enc setBuffer:%s offset:0 atIndex:%d];", st.OutBufID, bufIdx))
		bufIdx++
	}
	argsSlot := bufIdx
	fmt.Fprintf(&ks, "    constant %s& _args [[buffer(%d)]],\n", argsStruct, argsSlot)
	bufIdx++
	fltSlot := bufIdx
	fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", fltSlot)
	ks.WriteString("    uint gid [[thread_position_in_grid]]\n) {\n")
	ks.WriteString("    if (gid >= (uint)_args._stage_n) return;\n")
	for _, cl := range comp.constLines {
		ks.WriteString(cl + "\n")
	}
	for _, ln := range comp.lines {
		ks.WriteString(ln + "\n")
	}
	ks.WriteString("}")

	psoIdx := registerStage(kName, ks.String(), comp)

	if allowZero {
		hostLines = append(hostLines, fmt.Sprintf("if ((%s) < 0) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_OOB; } else if ((%s) == 0) {", nExprHost, nExprHost))
		for _, zl := range emitZeroLenShift3DFaultLinesC(views, "*(uint32_t*)[fault_buf contents]") {
			hostLines = append(hostLines, "    "+zl)
		}
		hostLines = append(hostLines, "} else {")
	} else {
		hostLines = append(hostLines, fmt.Sprintf("if ((%s) <= 0) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_OOB; } else {", nExprHost))
	}
	hostLines = append(hostLines, "    typedef struct {\n    "+strings.Join(hostArgFields, "\n    ")+"\n    } _lam_args_t;")
	hostLines = append(hostLines, "    _lam_args_t _a = {0};")
	for _, ha := range hostAssigns {
		hostLines = append(hostLines, "    "+ha)
	}
	hostLines = append(hostLines, "    lam_ensure_gpu(queue, &cb, &enc);")
	hostLines = append(hostLines, fmt.Sprintf("    [enc setComputePipelineState:psos[%d]];", psoIdx))
	for _, bl := range bindLines {
		hostLines = append(hostLines, "    "+bl)
	}
	hostLines = append(hostLines, fmt.Sprintf("    lam_bind_args(enc, dev, &_a, sizeof(_a), %d);", argsSlot))
	hostLines = append(hostLines, fmt.Sprintf("    [enc setBuffer:fault_buf offset:0 atIndex:%d];", fltSlot))
	hostLines = append(hostLines, fmt.Sprintf("    NSUInteger _tg = psos[%d].maxTotalThreadsPerThreadgroup; if (_tg > 256) _tg = 256; if (_tg == 0) _tg = 1;", psoIdx))
	hostLines = append(hostLines, "    [enc dispatchThreads:MTLSizeMake((NSUInteger)_a._stage_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(_tg, 1, 1)];")
	hostLines = append(hostLines, "}")

	return hostLines, usesDF64, nil
}

func buildMetalScatterAddStage(
	plan *LayKernelPlan,
	st LayStmt,
	mslReg, hostReg *layCTypeReg,
	kName string,
	registerStage func(name, ksWithPlaceholder string, comp *compiler) int,
) (hostLines []string, usesDF64 bool, err error) {
	views := st.Views
	srcSh := DefaultConcreteShape(views[0].ElemShape)
	peNames, peShapes := buildPlyParamList(st.BlockPars, []Shape{srcSh}, st.HostCaps, st.HostCapShapes, st.BufCaps)
	retSh := st.ScatterPairShape
	peRes, err := PartialEvalBody(plan.Corpus, st.PlyBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   true,
		ReturnShape:              &retSh,
		ForbidRuntimeBufferLoops: true,
	})
	if err != nil {
		return nil, false, err
	}
	const placeholder = "__LAM_MTL_STAGE__"
	comp := newCompiler(peRes.Corpus, TargetMetal)
	comp.knownConsts = peRes.KnownConsts
	comp.fnName = placeholder

	mc := newMetalStageCanon(plan, mslReg, hostReg, views, st.HostCaps, st.BufCaps)
	mExprHost := layDimCExpr(views[0].Dim, func(hv string) string { return hv })
	nExprHost := layDimCExpr(st.OutDim, func(hv string) string { return hv })

	env := &symEnv{vars: make(map[string]SymVal)}
	vs, vErr := readLayViewElemSymWithMap(comp, mslReg, views[0], "((int)gid)", "_args._stage_n", mc.hvExpr, mc.bufExpr, mc.dimExpr)
	if vErr != nil {
		return nil, false, vErr
	}
	env.vars[st.BlockPars[0]] = vs
	for i, hc := range st.HostCaps {
		ch := mc.hvExpr(hc)
		env.vars[layHostCapParam(hc)] = readHostVarSym(comp, ch, ch+"_flt", ch+"_eflt", st.HostCapShapes[i])
	}
	for _, bc := range st.BufCaps {
		bLen := layDimShaderExprWithMap(comp, bc.Dim, mc.hvExpr, mc.dimExpr)
		elSh := bc.ElemShape
		bName := mc.bufExpr(bc.BufID)
		env.vars[bc.VarName] = SymVal{
			Kind:  KindArray,
			Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
			Arr: &SymArray{
				Len:       bc.Dim.Concrete,
				LenExpr:   bLen,
				ElemShape: elSh,
				ElemAt: func(cc *compiler, idx string) (SymVal, error) {
					return readGuardedLayBufElemSym(cc, mslReg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
				},
			},
		}
	}
	resSym, err := comp.evalBody(peRes.Body, env)
	if err != nil {
		return nil, false, err
	}

	var faults []string
	faults = append(faults, comp.viewFaults...)
	if err := emitScatterAddWritePairs(comp, resSym, st, "out_idxs", "out_deltas", "((int)gid)", &faults); err != nil {
		return nil, false, err
	}
	comp.emitThreadFaultCommit(faults, mc.canonPhysBufs...)
	if comp.usesDF64 || comp.hasHoistedDF64 {
		usesDF64 = true
	}

	mslArgFields, hostArgFields, hostAssigns, mslBufParams, bindLines, bufIdx := mc.finalize(comp, mExprHost)

	argsStruct := placeholder + "_args_t"
	var ks strings.Builder
	ks.WriteString("typedef struct {\n" + strings.Join(mslArgFields, "\n") + "\n} " + argsStruct + ";\n\n")
	fmt.Fprintf(&ks, "kernel void %s(\n", placeholder)
	for _, bp := range mslBufParams {
		ks.WriteString(bp + "\n")
	}
	idxSlot := bufIdx
	fmt.Fprintf(&ks, "    device int* out_idxs [[buffer(%d)]],\n", idxSlot)
	bufIdx++
	delSlot := bufIdx
	fmt.Fprintf(&ks, "    device %s* out_deltas [[buffer(%d)]],\n", mslReg.cType(st.OutElemShape), delSlot)
	bufIdx++
	argsSlot := bufIdx
	fmt.Fprintf(&ks, "    constant %s& _args [[buffer(%d)]],\n", argsStruct, argsSlot)
	bufIdx++
	fltSlot := bufIdx
	fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", fltSlot)
	ks.WriteString("    uint gid [[thread_position_in_grid]]\n) {\n")
	ks.WriteString("    if (gid >= (uint)_args._stage_n) return;\n")
	for _, cl := range comp.constLines {
		ks.WriteString(cl + "\n")
	}
	for _, ln := range comp.lines {
		ks.WriteString(ln + "\n")
	}
	ks.WriteString("}")

	psoIdx := registerStage(kName, ks.String(), comp)

	leaves := layFloatLeafLayouts(st.OutElemShape, TargetMetal)
	elemSz, _ := LayElemLayout(st.OutElemShape, TargetMetal)
	var leafInits []string
	for _, lf := range leaves {
		f64i := 0
		if lf.IsF64 {
			f64i = 1
		}
		leafInits = append(leafInits, fmt.Sprintf("{%d, %d}", lf.ByteOff, f64i))
	}

	hostLines = append(hostLines, "{")
	hostLines = append(hostLines, fmt.Sprintf("    int32_t _sm = (int32_t)(%s);", mExprHost))
	hostLines = append(hostLines, fmt.Sprintf("    int32_t _sn = (int32_t)(%s);", nExprHost))
	hostLines = append(hostLines, fmt.Sprintf("    static const lam_float_leaf_t _slf[%d] = { %s };", len(leaves), strings.Join(leafInits, ", ")))
	hostLines = append(hostLines, "    if (_sm < 0 || _sn < 0) {")
	hostLines = append(hostLines, "        lam_flush_gpu(&cb, &enc);")
	hostLines = append(hostLines, "        *(uint32_t*)[fault_buf contents] |= LAM_FAULT_OOB;")
	hostLines = append(hostLines, "    } else if (_sm == 0) {")
	hostLines = append(hostLines, "        lam_flush_gpu(&cb, &enc);")
	for _, zl := range emitZeroLenShift3DFaultLinesC(views, "*(uint32_t*)[fault_buf contents]") {
		hostLines = append(hostLines, "        "+zl)
	}
	hostLines = append(hostLines, fmt.Sprintf("        lam_scatter_add_reduce([%s contents], [%s contents], NULL, NULL, _sn, 0, (size_t)%d, _slf, %d, 0, (uint32_t*)[fault_buf contents]);",
		st.ScatterDestBufID, st.OutBufID, elemSz, len(leaves)))
	hostLines = append(hostLines, "    } else {")
	hostLines = append(hostLines, fmt.Sprintf("        int64_t _se64 = (int64_t)_sm * (int64_t)%d;", st.ScatterK))
	hostLines = append(hostLines, "        if (_se64 > INT32_MAX) { lam_flush_gpu(&cb, &enc); *(uint32_t*)[fault_buf contents] |= LAM_FAULT_OOB; } else {")
	hostLines = append(hostLines, "            int32_t _se = (int32_t)_se64;")
	hostLines = append(hostLines, "            id<MTLBuffer> _scIdxBuf = [dev newBufferWithLength:(NSUInteger)_se * sizeof(int32_t) options:MTLResourceStorageModeShared];")
	hostLines = append(hostLines, fmt.Sprintf("            id<MTLBuffer> _scDelBuf = [dev newBufferWithLength:(NSUInteger)_se * (NSUInteger)%d options:MTLResourceStorageModeShared];", elemSz))
	hostLines = append(hostLines, "            typedef struct {\n            "+strings.Join(hostArgFields, "\n            ")+"\n            } _lam_args_t;")
	hostLines = append(hostLines, "            _lam_args_t _a = {0};")
	for _, ha := range hostAssigns {
		hostLines = append(hostLines, "            "+ha)
	}
	hostLines = append(hostLines, "            lam_ensure_gpu(queue, &cb, &enc);")
	hostLines = append(hostLines, fmt.Sprintf("            [enc setComputePipelineState:psos[%d]];", psoIdx))
	for _, bl := range bindLines {
		hostLines = append(hostLines, "            "+bl)
	}
	hostLines = append(hostLines, fmt.Sprintf("            [enc setBuffer:_scIdxBuf offset:0 atIndex:%d];", idxSlot))
	hostLines = append(hostLines, fmt.Sprintf("            [enc setBuffer:_scDelBuf offset:0 atIndex:%d];", delSlot))
	hostLines = append(hostLines, fmt.Sprintf("            lam_bind_args(enc, dev, &_a, sizeof(_a), %d);", argsSlot))
	hostLines = append(hostLines, fmt.Sprintf("            [enc setBuffer:fault_buf offset:0 atIndex:%d];", fltSlot))
	hostLines = append(hostLines, fmt.Sprintf("            NSUInteger _tg = psos[%d].maxTotalThreadsPerThreadgroup; if (_tg > 256) _tg = 256; if (_tg == 0) _tg = 1;", psoIdx))
	hostLines = append(hostLines, "            [enc dispatchThreads:MTLSizeMake((NSUInteger)_a._stage_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(_tg, 1, 1)];")
	hostLines = append(hostLines, "            lam_flush_gpu(&cb, &enc);")
	hostLines = append(hostLines, fmt.Sprintf("            lam_scatter_add_reduce([%s contents], [%s contents], (const int32_t*)[_scIdxBuf contents], [_scDelBuf contents], _sn, _se, (size_t)%d, _slf, %d, 0, (uint32_t*)[fault_buf contents]);",
		st.ScatterDestBufID, st.OutBufID, elemSz, len(leaves)))
	hostLines = append(hostLines, "        }")
	hostLines = append(hostLines, "    }")
	hostLines = append(hostLines, "}")

	return hostLines, usesDF64, nil
}

func buildMetalUnzip1DStage(
	plan *LayKernelPlan,
	st LayStmt,
	mslReg, hostReg *layCTypeReg,
	kName string,
	registerStage func(name, ksWithPlaceholder string, comp *compiler) int,
) (hostLines []string, usesDF64 bool, err error) {
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	const placeholder = "__LAM_MTL_STAGE__"
	comp := newCompiler(plan.Corpus, TargetMetal)
	comp.fnName = placeholder
	views := []*LayBufView{st.SrcView}
	mc := newMetalStageCanon(plan, mslReg, hostReg, views, nil, nil)
	nExprHost := layDimCExpr(st.OutDim, func(hv string) string { return hv })

	elSym, err := readLayViewElemSymWithMap(comp, mslReg, st.SrcView, "((int)gid)", "_args._stage_n", mc.hvExpr, mc.bufExpr, mc.dimExpr)
	if err != nil {
		return nil, false, err
	}
	k := len(st.UnzipBufIDs)
	parts := unpackSymTupleSlots(elSym, k)
	var faults []string
	faults = append(faults, comp.viewFaults...)
	if elSym.FaultExpr != "" {
		faults = append(faults, elSym.FaultExpr)
	}
	for j := 0; j < k; j++ {
		outSz, _ := LayElemLayout(st.UnzipElemShapes[j], TargetMetal)
		if outSz > 0 {
			if err := writeSymToTypedLVal(comp, fmt.Sprintf("out_buf_%d[gid]", j), parts[j], st.UnzipElemShapes[j], &faults); err != nil {
				return nil, false, err
			}
		} else if parts[j].FaultExpr != "" {
			faults = append(faults, parts[j].FaultExpr)
		}
	}
	comp.emitThreadFaultCommit(faults, mc.canonPhysBufs...)
	if comp.usesDF64 || comp.hasHoistedDF64 {
		usesDF64 = true
	}

	mslArgFields, hostArgFields, hostAssigns, mslBufParams, bindLines, bufIdx := mc.finalize(comp, nExprHost)

	argsStruct := placeholder + "_args_t"
	var ks strings.Builder
	ks.WriteString("typedef struct {\n" + strings.Join(mslArgFields, "\n") + "\n} " + argsStruct + ";\n\n")
	fmt.Fprintf(&ks, "kernel void %s(\n", placeholder)
	for _, bp := range mslBufParams {
		ks.WriteString(bp + "\n")
	}
	for j := 0; j < k; j++ {
		outSz, _ := LayElemLayout(st.UnzipElemShapes[j], TargetMetal)
		if outSz > 0 {
			fmt.Fprintf(&ks, "    device %s* out_buf_%d [[buffer(%d)]],\n", mslReg.cType(st.UnzipElemShapes[j]), j, bufIdx)
			bindLines = append(bindLines, fmt.Sprintf("[enc setBuffer:%s offset:0 atIndex:%d];", st.UnzipBufIDs[j], bufIdx))
			bufIdx++
		}
	}
	argsSlot := bufIdx
	fmt.Fprintf(&ks, "    constant %s& _args [[buffer(%d)]],\n", argsStruct, argsSlot)
	bufIdx++
	fltSlot := bufIdx
	fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", fltSlot)
	ks.WriteString("    uint gid [[thread_position_in_grid]]\n) {\n")
	ks.WriteString("    if (gid >= (uint)_args._stage_n) return;\n")
	for _, cl := range comp.constLines {
		ks.WriteString(cl + "\n")
	}
	for _, ln := range comp.lines {
		ks.WriteString(ln + "\n")
	}
	ks.WriteString("}")

	psoIdx := registerStage(kName, ks.String(), comp)

	if allowZero {
		hostLines = append(hostLines, fmt.Sprintf("if ((%s) < 0) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_OOB; } else if ((%s) == 0) {", nExprHost, nExprHost))
		for _, zl := range emitZeroLenShift3DFaultLinesC(views, "*(uint32_t*)[fault_buf contents]") {
			hostLines = append(hostLines, "    "+zl)
		}
		hostLines = append(hostLines, "} else {")
	} else {
		hostLines = append(hostLines, fmt.Sprintf("if ((%s) <= 0) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_OOB; } else {", nExprHost))
	}
	hostLines = append(hostLines, "    typedef struct {\n    "+strings.Join(hostArgFields, "\n    ")+"\n    } _lam_args_t;")
	hostLines = append(hostLines, "    _lam_args_t _a = {0};")
	for _, ha := range hostAssigns {
		hostLines = append(hostLines, "    "+ha)
	}
	hostLines = append(hostLines, "    lam_ensure_gpu(queue, &cb, &enc);")
	hostLines = append(hostLines, fmt.Sprintf("    [enc setComputePipelineState:psos[%d]];", psoIdx))
	for _, bl := range bindLines {
		hostLines = append(hostLines, "    "+bl)
	}
	hostLines = append(hostLines, fmt.Sprintf("    lam_bind_args(enc, dev, &_a, sizeof(_a), %d);", argsSlot))
	hostLines = append(hostLines, fmt.Sprintf("    [enc setBuffer:fault_buf offset:0 atIndex:%d];", fltSlot))
	hostLines = append(hostLines, fmt.Sprintf("    NSUInteger _tg = psos[%d].maxTotalThreadsPerThreadgroup; if (_tg > 256) _tg = 256; if (_tg == 0) _tg = 1;", psoIdx))
	hostLines = append(hostLines, "    [enc dispatchThreads:MTLSizeMake((NSUInteger)_a._stage_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(_tg, 1, 1)];")
	hostLines = append(hostLines, "}")

	return hostLines, usesDF64, nil
}

func buildMetalInjectStage(
	plan *LayKernelPlan,
	st LayStmt,
	mslReg, hostReg *layCTypeReg,
	kBase string,
	registerStagePair func(kBase, combinedWithPlaceholder string, constDecls []string) (int, int),
) (hostLines []string, mslUsesDF64, hostUsesDF64 bool, err error) {
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	fp := st.FoldPlan
	view := st.Views[0]
	peNames, peShapes := buildPlyParamList([]string{fp.ElemParam}, []Shape{fp.ElemShape}, st.HostCaps, st.HostCapShapes, st.BufCaps)
	retSh := fp.MapOutShape
	peRes, err := PartialEvalBody(plan.Corpus, fp.MapBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   true,
		ReturnShape:              &retSh,
		ForbidRuntimeBufferLoops: true,
	})
	if err != nil {
		return nil, false, false, err
	}

	const placeholder = "__LAM_MTL_STAGE__"
	stateTy, combineFn, stateDecl, stateDF64 := emitFoldStateStructAndCombiner(fp, TargetMetal, placeholder)
	if stateDF64 {
		mslUsesDF64 = true
	}

	mc := newMetalStageCanon(plan, mslReg, hostReg, st.Views, st.HostCaps, st.BufCaps, st.InitHostVar)
	nExprHost := layDimCExpr(view.Dim, func(hv string) string { return hv })
	tgSize, maxGroups := LayFoldTreeDims(fp)

	comp := newCompiler(peRes.Corpus, TargetMetal)
	comp.fnName = placeholder + "_p1"
	comp.knownConsts = peRes.KnownConsts
	elSym, err := readLayViewElemSymWithMap(comp, mslReg, view, "_i", "_args._n", mc.hvExpr, mc.bufExpr, mc.dimExpr)
	if err != nil {
		return nil, false, false, err
	}
	env := &symEnv{vars: map[string]SymVal{fp.ElemParam: elSym}}
	for i, hc := range st.HostCaps {
		hExpr := mc.hvExpr(hc)
		env.vars[layHostCapParam(hc)] = readHostVarSym(comp, hExpr, hExpr+"_flt", hExpr+"_eflt", st.HostCapShapes[i])
	}
	for _, bc := range st.BufCaps {
		bLen := layDimShaderExprWithMap(comp, bc.Dim, mc.hvExpr, mc.dimExpr)
		elSh := bc.ElemShape
		bName := mc.bufExpr(bc.BufID)
		env.vars[bc.VarName] = SymVal{
			Kind:  KindArray,
			Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
			Arr: &SymArray{
				Len:       bc.Dim.Concrete,
				LenExpr:   bLen,
				ElemShape: elSh,
				ElemAt: func(cc *compiler, idx string) (SymVal, error) {
					return readGuardedLayBufElemSym(cc, mslReg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
				},
			},
		}
	}
	mapRes, err := comp.evalBody(peRes.Body, env)
	if err != nil {
		return nil, false, false, err
	}
	mapRes, err = comp.coerceSymToShape(mapRes, fp.MapOutShape)
	if err != nil {
		return nil, false, false, err
	}
	slots := unpackSymTupleSlots(mapRes, len(fp.MapSlotShapes))
	var elemFaults []string
	elemFaults = append(elemFaults, comp.viewFaults...)
	if elSym.FaultExpr != "" {
		elemFaults = append(elemFaults, elSym.FaultExpr)
	}
	if len(fp.MapSlotShapes) > 1 && mapRes.FaultExpr != "" {
		elemFaults = append(elemFaults, mapRes.FaultExpr)
	}
	comp.emit("%s _el = {};", stateTy)
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot || r.Op == LayFoldNoop {
			continue
		}
		sv := comp.ensureScalarBound(slots[r.MapSlot])
		var leafFaults []string
		if sv.FaultExpr != "" {
			leafFaults = append(leafFaults, sv.FaultExpr)
		}
		if r.LeafKind == KindFloat {
			leafFaults = append(leafFaults, fmt.Sprintf("(lam_isfinite_f32(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
			comp.emit("_el.v%d = %s;", k, sv.Expr)
		} else if r.LeafKind == KindFloat64 {
			mslUsesDF64 = true
			leafFaults = append(leafFaults, fmt.Sprintf("(df64_isfinite(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
			comp.emit("_el.v%d = %s;", k, sv.Expr)
		} else if r.LeafKind == KindBool {
			comp.emit("_el.v%d = (%s) ? 1u : 0u;", k, sv.Expr)
		} else {
			comp.emit("_el.v%d = %s;", k, sv.Expr)
		}
		lfExpr := comp.orFaultExprs(leafFaults...)
		if (r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin) && r.HasFilter {
			fv := comp.ensureScalarBound(slots[r.FilterSlot])
			if fv.FaultExpr != "" {
				elemFaults = append(elemFaults, fv.FaultExpr)
			}
			comp.emit("_el.ok%d = (%s) ? 1u : 0u;", k, fv.Expr)
			if lfExpr != "" {
				lfExpr = fmt.Sprintf("((%s) ? (%s) : 0u)", fv.Expr, lfExpr)
			}
		} else {
			comp.emit("_el.ok%d = 1u;", k)
		}
		if r.CarriesCandidateFault(k) {
			if lfExpr != "" {
				comp.emit("_el.flt%d = %s;", k, lfExpr)
			}
		} else if lfExpr != "" {
			elemFaults = append(elemFaults, lfExpr)
		}
		if r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin {
			comp.emit("_el.idx%d = _i;", k)
		}
	}
	efExpr := comp.orFaultExprs(elemFaults...)
	if efExpr != "" {
		comp.emit("_tf |= %s;", efExpr)
	}
	if comp.usesDF64 || comp.hasHoistedDF64 {
		mslUsesDF64 = true
	}

	// Pass 2 root combine + store into `out_buf[0]` and `out_flt_buf[0]`:
	outSz, _ := LayElemLayout(st.AccShape, TargetMetal)
	compP2 := newCompiler(plan.Corpus, TargetMetal)
	initExpr := mc.hvExpr(st.InitHostVar)
	var initScalars []SymVal
	if outSz > 0 {
		initSym := readTypedLValToSym(compP2, initExpr, st.AccShape)
		if err := flattenSymScalars(compP2, initSym, st.AccShape, &initScalars); err != nil {
			return nil, false, false, err
		}
	} else {
		initScalars = []SymVal{{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}}
	}
	compP2.emit("%s _init_st = {};", stateTy)
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot {
			continue
		}
		iv := initScalars[k]
		if r.LeafKind == KindBool {
			compP2.emit("_init_st.v%d = (%s) ? 1u : 0u;", k, iv.Expr)
		} else {
			compP2.emit("_init_st.v%d = %s;", k, iv.Expr)
		}
		compP2.emit("_init_st.ok%d = 1u;", k)
		if r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin {
			compP2.emit("_init_st.idx%d = -1;", k)
		}
	}
	if maxGroups == 1 {
		compP2.emit("%s _final_st = (part_act[0] != 0u) ? %s(_init_st, part_acc[0]) : _init_st;", stateTy, combineFn)
	} else {
		compP2.emit("%s _final_st = (_tg_act[0] != 0u) ? %s(_init_st, _tg_acc[0]) : _init_st;", stateTy, combineFn)
	}
	finalLeaves := make([]SymVal, len(fp.Rules))
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot {
			finalLeaves[k] = SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}
		} else if r.LeafKind == KindBool {
			finalLeaves[k] = SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: fmt.Sprintf("(_final_st.v%d != 0u)", k)}
		} else {
			finalLeaves[k] = SymVal{Kind: r.LeafKind, Shape: ScalarShape(r.LeafKind), Expr: fmt.Sprintf("_final_st.v%d", k)}
		}
	}
	rIdx := 0
	finalSym := rebuildSymFromFlatScalars(finalLeaves, &rIdx, st.AccShape)
	var p2Faults []string
	p2Faults = append(p2Faults, initExpr+"_flt")
	for k, r := range fp.Rules {
		if r.CarriesCandidateFault(k) {
			p2Faults = append(p2Faults, fmt.Sprintf("_final_st.flt%d", k))
		}
	}
	if outSz > 0 {
		if err := writeSymToTypedLVal(compP2, "out_buf[0]", finalSym, st.AccShape, &p2Faults); err != nil {
			return nil, false, false, err
		}
	}
	p2Flt := compP2.orFaultExprs(p2Faults...)
	if p2Flt != "" {
		compP2.emit("atomic_fetch_or_explicit(fault_bits, %s, memory_order_relaxed);", p2Flt)
	}
	if compP2.usesDF64 {
		mslUsesDF64 = true
	}

	mslArgFields, hostArgFields, hostAssigns, mslBufParams, p1Binds, bufIdx := mc.finalizeMulti(
		[]*compiler{comp, compP2},
		[]string{"    int _n;", "    int _ng;"},
		[]string{"    int32_t _n;", "    int32_t _ng;"},
		[]string{
			fmt.Sprintf("_a._n = (%s);", nExprHost),
			fmt.Sprintf("_a._ng = (int32_t)(((uint32_t)_a._n + %du - 1u) / %du); if (_a._ng > %d) _a._ng = %d;",
				tgSize, tgSize, maxGroups, maxGroups),
		},
	)

	// Emit Pass 1 & Pass 2 Metal kernels using placeholder prefix for content-hash dedup:
	argsStruct := placeholder + "_args_t"
	p1Name := placeholder + "_p1"
	p2Name := placeholder + "_p2"
	var combined strings.Builder
	combined.WriteString(stateDecl + "\n\n")
	combined.WriteString("typedef struct {\n" + strings.Join(mslArgFields, "\n") + "\n} " + argsStruct + ";\n\n")
	fmt.Fprintf(&combined, "kernel void %s(\n", p1Name)
	for _, bp := range mslBufParams {
		combined.WriteString(bp + "\n")
	}
	partAccSlot := bufIdx
	bufIdx++
	partActSlot := bufIdx
	bufIdx++
	argsSlot := bufIdx
	bufIdx++
	fltSlot := bufIdx
	fmt.Fprintf(&combined, "    device %s* part_acc [[buffer(%d)]],\n", stateTy, partAccSlot)
	fmt.Fprintf(&combined, "    device uchar* part_act [[buffer(%d)]],\n", partActSlot)
	fmt.Fprintf(&combined, "    constant %s& _args [[buffer(%d)]],\n", argsStruct, argsSlot)
	fmt.Fprintf(&combined, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", fltSlot)
	combined.WriteString("    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
	if tgSize > 1 {
		fmt.Fprintf(&combined, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, tgSize, tgSize)
	}
	for _, cl := range comp.constLines {
		combined.WriteString(cl + "\n")
	}
	fmt.Fprintf(&combined, "    uint _gIdx = gid_g * %du + tid;\n", tgSize)
	fmt.Fprintf(&combined, "    uint _stride = (uint)_args._ng * %du;\n", tgSize)
	fmt.Fprintf(&combined, "    %s _cur = {};\n    uchar _has = 0u;\n    uint _tf = 0u;\n", stateTy)
	if fp.HasShortCircuitBool() {
		combined.WriteString("    uint _chunk = ((uint)_args._n + _stride - 1u) / _stride;\n")
		combined.WriteString("    uint _uStart = _gIdx * _chunk;\n    uint _uEnd = _uStart + _chunk; if (_uEnd > (uint)_args._n) _uEnd = (uint)_args._n;\n")
		combined.WriteString("    for (uint _ui = _uStart; _ui < _uEnd; _ui++) {\n        int _i = (int)_ui;\n")
	} else {
		combined.WriteString("    for (uint _ui = _gIdx; _ui < (uint)_args._n; _ui += _stride) {\n        int _i = (int)_ui;\n")
	}
	for _, ln := range comp.lines {
		combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
	}
	fmt.Fprintf(&combined, "        if (_has == 0u) { _cur = _el; _has = 1u; } else { _cur = %s(_cur, _el); }\n", combineFn)
	combined.WriteString("    }\n")
	combined.WriteString("    if (_tf != 0u) { atomic_fetch_or_explicit(fault_bits, _tf, memory_order_relaxed); }\n")
	if tgSize == 1 {
		combined.WriteString("    if (tid == 0u) { part_acc[gid_g] = _cur; part_act[gid_g] = _has; }\n}\n\n")
	} else {
		combined.WriteString("    _tg_acc[tid] = _cur;\n    _tg_act[tid] = _has;\n")
		combined.WriteString("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
		if fp.HasShortCircuitBool() {
			fmt.Fprintf(&combined, "    for (uint _step = 1u; _step < %du; _step <<= 1u) {\n", tgSize)
			fmt.Fprintf(&combined, "        if ((tid & ((_step << 1u) - 1u)) == 0u && (tid + _step) < %du) {\n", tgSize)
			fmt.Fprintf(&combined, "            if (_tg_act[tid] != 0u && _tg_act[tid + _step] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _step]); }\n", combineFn)
			combined.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _step] != 0u) { _tg_acc[tid] = _tg_acc[tid + _step]; _tg_act[tid] = 1u; }\n")
			combined.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
		} else {
			fmt.Fprintf(&combined, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", tgSize/2)
			combined.WriteString("        if (tid < _half) {\n")
			fmt.Fprintf(&combined, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", combineFn)
			combined.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
			combined.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
		}
		combined.WriteString("    if (tid == 0u) { part_acc[gid_g] = _tg_acc[0]; part_act[gid_g] = _tg_act[0]; }\n}\n\n")
	}

	fmt.Fprintf(&combined, "kernel void %s(\n", p2Name)
	fmt.Fprintf(&combined, "    device const %s* part_acc [[buffer(0)]],\n", stateTy)
	combined.WriteString("    device const uchar* part_act [[buffer(1)]],\n")
	if outSz > 0 {
		fmt.Fprintf(&combined, "    device %s* out_buf [[buffer(2)]],\n", mslReg.cType(st.AccShape))
	} else {
		combined.WriteString("    device uchar* out_buf [[buffer(2)]],\n")
	}
	fmt.Fprintf(&combined, "    constant %s& _args [[buffer(3)]],\n", argsStruct)
	combined.WriteString("    device atomic_uint* fault_bits [[buffer(4)]],\n    uint tid [[thread_position_in_threadgroup]]\n) {\n")
	if maxGroups > 1 {
		fmt.Fprintf(&combined, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, maxGroups, maxGroups)
		combined.WriteString("    if ((int)tid < _args._ng) { _tg_acc[tid] = part_acc[tid]; _tg_act[tid] = part_act[tid]; } else { _tg_act[tid] = 0u; }\n")
		combined.WriteString("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
		if fp.HasShortCircuitBool() {
			fmt.Fprintf(&combined, "    for (uint _step = 1u; _step < %du; _step <<= 1u) {\n", maxGroups)
			fmt.Fprintf(&combined, "        if ((tid & ((_step << 1u) - 1u)) == 0u && (tid + _step) < %du) {\n", maxGroups)
			fmt.Fprintf(&combined, "            if (_tg_act[tid] != 0u && _tg_act[tid + _step] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _step]); }\n", combineFn)
			combined.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _step] != 0u) { _tg_acc[tid] = _tg_acc[tid + _step]; _tg_act[tid] = 1u; }\n")
			combined.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
		} else {
			fmt.Fprintf(&combined, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", maxGroups/2)
			combined.WriteString("        if (tid < _half) {\n")
			fmt.Fprintf(&combined, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", combineFn)
			combined.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
			combined.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
		}
	}
	combined.WriteString("    if (tid == 0u) {\n")
	for _, cl := range compP2.constLines {
		combined.WriteString("        " + strings.TrimSpace(cl) + "\n")
	}
	for _, ln := range compP2.lines {
		combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
	}
	combined.WriteString("    }\n}")

	pso1, pso2 := registerStagePair(kBase, combined.String(), comp.fileConstDecls)

	// Estimate generous byte size of `stateTy` on host (<= 32 bytes * max(1, len(fp.Rules))):
	estStateBytes := 32 * (len(fp.Rules) + 1)
	outBufBytes := outSz
	if outBufBytes <= 0 {
		outBufBytes = 4
	}
	if allowZero {
		compZ := newCompiler(plan.Corpus, TargetCEmu)
		var zFaults []string
		zFaults = append(zFaults, st.InitHostVar+"_flt")
		if outSz > 0 {
			initSymH := readTypedLValToSym(compZ, st.InitHostVar, st.AccShape)
			if err := writeSymToTypedLVal(compZ, st.OutHostVar, initSymH, st.AccShape, &zFaults); err != nil {
				return nil, false, false, err
			}
		}
		if compZ.usesDF64 {
			hostUsesDF64 = true
		}
		zfE := compZ.orFaultExprs(zFaults...)
		if zfE == "" {
			zfE = "0u"
		}
		hostLines = append(hostLines, fmt.Sprintf("if ((%s) < 0) { %s_flt = LAM_FAULT_OOB; *(uint32_t*)[fault_buf contents] |= LAM_FAULT_OOB; } else if ((%s) == 0) {",
			nExprHost, st.OutHostVar, nExprHost))
		for _, ln := range compZ.lines {
			hostLines = append(hostLines, "    "+strings.TrimLeft(ln, " "))
		}
		hostLines = append(hostLines, fmt.Sprintf("    %s_flt = %s;", st.OutHostVar, zfE))
		for _, zl := range emitZeroLenShift3DFaultLinesC([]*LayBufView{view}, st.OutHostVar+"_flt") {
			hostLines = append(hostLines, "    "+zl)
		}
		hostLines = append(hostLines, fmt.Sprintf("    *(uint32_t*)[fault_buf contents] |= %s_flt;", st.OutHostVar))
		hostLines = append(hostLines, "} else {")
	} else {
		hostLines = append(hostLines, fmt.Sprintf("if ((%s) <= 0) { %s_flt = LAM_FAULT_OOB; *(uint32_t*)[fault_buf contents] |= LAM_FAULT_OOB; } else {",
			nExprHost, st.OutHostVar))
	}
	hostLines = append(hostLines, "    typedef struct {\n    "+strings.Join(hostArgFields, "\n    ")+"\n    } _lam_args_t;")
	hostLines = append(hostLines, "    _lam_args_t _a = {0};")
	for _, ha := range hostAssigns {
		hostLines = append(hostLines, "    "+ha)
	}
	hostLines = append(hostLines, fmt.Sprintf("    id<MTLBuffer> _pAcc = [dev newBufferWithLength:(NSUInteger)_a._ng * %du options:MTLResourceStorageModeShared];", estStateBytes))
	hostLines = append(hostLines, "    id<MTLBuffer> _pAct = [dev newBufferWithLength:(NSUInteger)_a._ng options:MTLResourceStorageModeShared];")
	hostLines = append(hostLines, fmt.Sprintf("    id<MTLBuffer> _outB = [dev newBufferWithLength:%du options:MTLResourceStorageModeShared];", outBufBytes))
	hostLines = append(hostLines, "    lam_ensure_gpu(queue, &cb, &enc);")
	hostLines = append(hostLines, fmt.Sprintf("    [enc setComputePipelineState:psos[%d]];", pso1))
	for _, bl := range p1Binds {
		hostLines = append(hostLines, "    "+bl)
	}
	hostLines = append(hostLines, fmt.Sprintf("    [enc setBuffer:_pAcc offset:0 atIndex:%d];", partAccSlot))
	hostLines = append(hostLines, fmt.Sprintf("    [enc setBuffer:_pAct offset:0 atIndex:%d];", partActSlot))
	hostLines = append(hostLines, fmt.Sprintf("    lam_bind_args(enc, dev, &_a, sizeof(_a), %d);", argsSlot))
	hostLines = append(hostLines, fmt.Sprintf("    [enc setBuffer:fault_buf offset:0 atIndex:%d];", fltSlot))
	hostLines = append(hostLines, fmt.Sprintf("    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_a._ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];", tgSize))
	hostLines = append(hostLines, fmt.Sprintf("    [enc setComputePipelineState:psos[%d]];", pso2))
	hostLines = append(hostLines, "    [enc setBuffer:_pAcc offset:0 atIndex:0];")
	hostLines = append(hostLines, "    [enc setBuffer:_pAct offset:0 atIndex:1];")
	hostLines = append(hostLines, "    [enc setBuffer:_outB offset:0 atIndex:2];")
	hostLines = append(hostLines, "    lam_bind_args(enc, dev, &_a, sizeof(_a), 3);")
	hostLines = append(hostLines, "    [enc setBuffer:fault_buf offset:0 atIndex:4];")
	hostLines = append(hostLines, fmt.Sprintf("    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];", maxGroups))
	hostLines = append(hostLines, "    lam_flush_gpu(&cb, &enc);")
	if outSz > 0 {
		hostLines = append(hostLines, fmt.Sprintf("    memcpy(&%s, [_outB contents], sizeof(%s));", st.OutHostVar, hostReg.cType(st.AccShape)))
	}
	hostLines = append(hostLines, fmt.Sprintf("    %s_flt = *(const uint32_t*)[fault_buf contents];", st.OutHostVar))
	hostLines = append(hostLines, "}")

	return hostLines, mslUsesDF64, hostUsesDF64, nil
}

func buildMetalReduce2DStage(
	plan *LayKernelPlan,
	st LayStmt,
	mslReg, hostReg *layCTypeReg,
	kBase string,
	registerStagePair func(kBase, combinedWithPlaceholder string, constDecls []string) (int, int),
	registerStageTriple func(kBase, combinedWithPlaceholder string, constDecls []string) (int, int, int),
) (hostLines []string, mslUsesDF64 bool, err error) {
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	outerElem := DefaultConcreteShape(st.OuterView.ElemShape)
	innerElem := DefaultConcreteShape(st.InnerView.ElemShape)
	peNames, peShapes := buildPlyParamList(st.BlockPars, []Shape{outerElem, innerElem}, st.HostCaps, st.HostCapShapes, st.BufCaps)
	retSh := st.AccShape
	peRes, err := PartialEvalBody(plan.Corpus, st.PlyBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   true,
		ReturnShape:              &retSh,
		ForbidRuntimeBufferLoops: true,
	})
	if err != nil {
		return nil, false, err
	}

	const placeholder = "__LAM_MTL_STAGE__"
	stateTy, addFn, stateDecl, leafKinds, stateDF64 := emitAdditiveStateStruct(st.AccShape, TargetMetal, placeholder)
	if stateDF64 {
		mslUsesDF64 = true
	}

	views := []*LayBufView{st.OuterView, st.InnerView}
	mc := newMetalStageCanon(plan, mslReg, hostReg, views, st.HostCaps, st.BufCaps, st.InitHostVar)
	mExprHost := layDimCExpr(st.OuterView.Dim, func(hv string) string { return hv })
	pExprHost := layDimCExpr(st.InnerView.Dim, func(hv string) string { return hv })
	tgSize, maxSplitK := LayReduce2DTreeDims(st.AccShape)
	tp := planMetalReduce2DTiling(st.OuterView, st.InnerView, outerElem, innerElem, placeholder)
	if tp.OuterDF64 || (tp.UseTiled && tp.InnerDF64) {
		mslUsesDF64 = true
	}

	var compOuter, compInner, compBody *compiler
	if tp.UseTiled {
		// Cooperative threadgroup-tiled path: hoist OuterView[_m] into `_m_val`, cooperatively
		// load InnerView[_pLoad] into `threadgroup _tg_inner[TILE_P]`, and share one `inline`
		// pair-evaluation helper across both `_tiled` and the tiny-M `_p1` fallback.
		compOuter = newCompiler(peRes.Corpus, TargetMetal)
		compOuter.fnName = placeholder + "_outer"
		compOuter.knownConsts = peRes.KnownConsts
		mSymRaw, err := readLayViewElemSymWithMap(compOuter, mslReg, st.OuterView, "_m", "_args._mLen", mc.hvExpr, mc.bufExpr, mc.dimExpr)
		if err != nil {
			return nil, false, err
		}
		if compOuter.lazyViewErr != nil {
			return nil, false, compOuter.lazyViewErr
		}
		outerLeaves, outerTopFaults, outerFaultMask, err := flattenWorkStructLeaves(compOuter, mSymRaw, outerElem)
		if err != nil {
			return nil, false, err
		}
		if len(outerFaultMask) > 0 {
			tp.OuterFaultMask = outerFaultMask
			tp.OuterTy, tp.OuterDecl, tp.OuterLeaves, tp.OuterBytes, tp.OuterDF64 =
				emitPackedMetalWorkStructWithFaults(outerElem, placeholder+"_outer", outerFaultMask)
			if tp.OuterBytes > metalReduce2DMaxOuterBytes {
				tp.UseTiled = false
			}
		}

		if tp.UseTiled {
			compInner = newCompiler(peRes.Corpus, TargetMetal)
			compInner.fnName = placeholder + "_inner"
			compInner.knownConsts = peRes.KnownConsts
			compInner.nextConstID = compOuter.nextConstID
			var innerLeaves []SymVal
			var innerTopFaults []string
			if !tp.InnerIsRange {
				pSymRaw, err := readLayViewElemSymWithMap(compInner, mslReg, st.InnerView, "_pLoad", "_args._pLen", mc.hvExpr, mc.bufExpr, mc.dimExpr)
				if err != nil {
					return nil, false, err
				}
				if compInner.lazyViewErr != nil {
					return nil, false, compInner.lazyViewErr
				}
				var innerFaultMask []bool
				innerLeaves, innerTopFaults, innerFaultMask, err = flattenWorkStructLeaves(compInner, pSymRaw, innerElem)
				if err != nil {
					return nil, false, err
				}
				if len(innerFaultMask) > 0 {
					tp.InnerFaultMask = innerFaultMask
					tp.InnerTy, tp.InnerDecl, tp.InnerLeaves, tp.InnerBytes, tp.InnerDF64 =
						emitPackedMetalWorkStructWithFaults(innerElem, placeholder+"_inner", innerFaultMask)
					tp.TileP = chooseMetalReduce2DTileP(tp.InnerBytes)
					if tp.TileP == 0 {
						tp.UseTiled = false
					}
				}
			}

			if tp.UseTiled {
				if tp.OuterBytes > 0 {
					packLeavesToWorkStruct(compOuter, outerLeaves, tp.OuterLeaves, tp.OuterFaultMask, "_m_val")
				}
				var outerFaults []string
				outerFaults = append(outerFaults, compOuter.viewFaults...)
				outerFaults = append(outerFaults, outerTopFaults...)
				if ofExpr := compOuter.orFaultExprs(outerFaults...); ofExpr != "" {
					compOuter.emit("_tf |= %s;", ofExpr)
				}

				if !tp.InnerIsRange {
					if tp.InnerBytes > 0 {
						packLeavesToWorkStruct(compInner, innerLeaves, tp.InnerLeaves, tp.InnerFaultMask, "_in_tmp")
					}
					var innerFaults []string
					innerFaults = append(innerFaults, compInner.viewFaults...)
					innerFaults = append(innerFaults, innerTopFaults...)
					if ifExpr := compInner.orFaultExprs(innerFaults...); ifExpr != "" {
						compInner.emit("_tf |= %s;", ifExpr)
					}
				}

				compBody = newCompiler(peRes.Corpus, TargetMetal)
				compBody.fnName = placeholder + "_pair"
				compBody.knownConsts = peRes.KnownConsts
				compBody.nextConstID = compInner.nextConstID
				mSym := unpackWorkStructToSym("_m_val", outerElem, tp.OuterLeaves, tp.OuterFaultMask)
				var pSym SymVal
				if tp.InnerIsRange {
					pSym = SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: "_in_idx"}
				} else {
					pSym = unpackWorkStructToSym("_in_el", innerElem, tp.InnerLeaves, tp.InnerFaultMask)
				}
				env := &symEnv{vars: map[string]SymVal{
					st.BlockPars[0]: mSym,
					st.BlockPars[1]: pSym,
				}}
				for i, hc := range st.HostCaps {
					hExpr := mc.hvExpr(hc)
					env.vars[layHostCapParam(hc)] = readHostVarSym(compBody, hExpr, hExpr+"_flt", hExpr+"_eflt", st.HostCapShapes[i])
				}
				for _, bc := range st.BufCaps {
					bLen := layDimShaderExprWithMap(compBody, bc.Dim, mc.hvExpr, mc.dimExpr)
					elSh := bc.ElemShape
					bName := mc.bufExpr(bc.BufID)
					env.vars[bc.VarName] = SymVal{
						Kind:  KindArray,
						Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
						Arr: &SymArray{
							Len:       bc.Dim.Concrete,
							LenExpr:   bLen,
							ElemShape: elSh,
							ElemAt: func(cc *compiler, idx string) (SymVal, error) {
								return readGuardedLayBufElemSym(cc, mslReg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
							},
						},
					}
				}
				pairRes, err := compBody.evalBody(peRes.Body, env)
				if err != nil {
					return nil, false, err
				}
				var pairLeaves []SymVal
				if err := flattenSymScalars(compBody, pairRes, st.AccShape, &pairLeaves); err != nil {
					return nil, false, err
				}
				var pairFaults []string
				pairFaults = append(pairFaults, compBody.viewFaults...)
				if pairRes.FaultExpr != "" {
					pairFaults = append(pairFaults, pairRes.FaultExpr)
				}
				compBody.emit("%s _el = {};", stateTy)
				for k, lk := range leafKinds {
					lv := pairLeaves[k]
					if lv.FaultExpr != "" {
						pairFaults = append(pairFaults, lv.FaultExpr)
					}
					if lk == KindZeroCot {
						continue
					}
					if lk == KindFloat {
						pairFaults = append(pairFaults, fmt.Sprintf("(lam_isfinite_f32(%s) ? 0u : LAM_FAULT_NONFINITE)", lv.Expr))
					} else if lk == KindFloat64 {
						mslUsesDF64 = true
						pairFaults = append(pairFaults, fmt.Sprintf("(df64_isfinite(%s) ? 0u : LAM_FAULT_NONFINITE)", lv.Expr))
					}
					if lk == KindBool {
						compBody.emit("_el.v%d = (%s) ? 1u : 0u;", k, lv.Expr)
					} else {
						compBody.emit("_el.v%d = %s;", k, lv.Expr)
					}
				}
				if pfExpr := compBody.orFaultExprs(pairFaults...); pfExpr != "" {
					compBody.emit("_tf |= %s;", pfExpr)
				}
				if tp.OuterDF64 || tp.InnerDF64 ||
					compOuter.usesDF64 || compOuter.hasHoistedDF64 ||
					compInner.usesDF64 || compInner.hasHoistedDF64 ||
					compBody.usesDF64 || compBody.hasHoistedDF64 {
					mslUsesDF64 = true
				}
			}
		}
	}
	if !tp.UseTiled {
		compBody = newCompiler(peRes.Corpus, TargetMetal)
		compBody.fnName = placeholder + "_p1"
		compBody.knownConsts = peRes.KnownConsts
		mSym, err := readLayViewElemSymWithMap(compBody, mslReg, st.OuterView, "_m", "_args._mLen", mc.hvExpr, mc.bufExpr, mc.dimExpr)
		if err != nil {
			return nil, false, err
		}
		pSym, err := readLayViewElemSymWithMap(compBody, mslReg, st.InnerView, "_p", "_args._pLen", mc.hvExpr, mc.bufExpr, mc.dimExpr)
		if err != nil {
			return nil, false, err
		}
		env := &symEnv{vars: map[string]SymVal{
			st.BlockPars[0]: mSym,
			st.BlockPars[1]: pSym,
		}}
		for i, hc := range st.HostCaps {
			hExpr := mc.hvExpr(hc)
			env.vars[layHostCapParam(hc)] = readHostVarSym(compBody, hExpr, hExpr+"_flt", hExpr+"_eflt", st.HostCapShapes[i])
		}
		for _, bc := range st.BufCaps {
			bLen := layDimShaderExprWithMap(compBody, bc.Dim, mc.hvExpr, mc.dimExpr)
			elSh := bc.ElemShape
			bName := mc.bufExpr(bc.BufID)
			env.vars[bc.VarName] = SymVal{
				Kind:  KindArray,
				Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
				Arr: &SymArray{
					Len:       bc.Dim.Concrete,
					LenExpr:   bLen,
					ElemShape: elSh,
					ElemAt: func(cc *compiler, idx string) (SymVal, error) {
						return readGuardedLayBufElemSym(cc, mslReg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
					},
				},
			}
		}
		pairRes, err := compBody.evalBody(peRes.Body, env)
		if err != nil {
			return nil, false, err
		}
		var pairLeaves []SymVal
		if err := flattenSymScalars(compBody, pairRes, st.AccShape, &pairLeaves); err != nil {
			return nil, false, err
		}
		var pairFaults []string
		pairFaults = append(pairFaults, compBody.viewFaults...)
		if mSym.FaultExpr != "" {
			pairFaults = append(pairFaults, mSym.FaultExpr)
		}
		if pSym.FaultExpr != "" {
			pairFaults = append(pairFaults, pSym.FaultExpr)
		}
		if pairRes.FaultExpr != "" {
			pairFaults = append(pairFaults, pairRes.FaultExpr)
		}
		compBody.emit("%s _el = {};", stateTy)
		for k, lk := range leafKinds {
			if lk == KindZeroCot {
				continue
			}
			lv := pairLeaves[k]
			if lv.FaultExpr != "" {
				pairFaults = append(pairFaults, lv.FaultExpr)
			}
			if lk == KindFloat {
				pairFaults = append(pairFaults, fmt.Sprintf("(lam_isfinite_f32(%s) ? 0u : LAM_FAULT_NONFINITE)", lv.Expr))
			} else if lk == KindFloat64 {
				mslUsesDF64 = true
				pairFaults = append(pairFaults, fmt.Sprintf("(df64_isfinite(%s) ? 0u : LAM_FAULT_NONFINITE)", lv.Expr))
			}
			if lk == KindBool {
				compBody.emit("_el.v%d = (%s) ? 1u : 0u;", k, lv.Expr)
			} else {
				compBody.emit("_el.v%d = %s;", k, lv.Expr)
			}
		}
		if pfExpr := compBody.orFaultExprs(pairFaults...); pfExpr != "" {
			compBody.emit("_tf |= %s;", pfExpr)
		}
		if compBody.usesDF64 || compBody.hasHoistedDF64 {
			mslUsesDF64 = true
		}
	}

	// Pass 2 root unpack `init` + store `out_buf[gid_g]`:
	emitRowStore := func(cc *compiler, dstExpr, actCond, accExpr string, faultToTF bool) error {
		initExpr := mc.hvExpr(st.InitHostVar)
		initSym := readTypedLValToSym(cc, initExpr, st.AccShape)
		var initLeaves []SymVal
		if err := flattenSymScalars(cc, initSym, st.AccShape, &initLeaves); err != nil {
			return err
		}
		cc.emit("%s _init_st = {};", stateTy)
		for k, lk := range leafKinds {
			if lk == KindZeroCot {
				continue
			}
			if lk == KindBool {
				cc.emit("_init_st.v%d = (%s) ? 1u : 0u;", k, initLeaves[k].Expr)
			} else {
				cc.emit("_init_st.v%d = %s;", k, initLeaves[k].Expr)
			}
		}
		cc.emit("%s _row_st = (%s) ? %s(_init_st, %s) : _init_st;", stateTy, actCond, addFn, accExpr)
		rowSyms := make([]SymVal, len(leafKinds))
		for k, lk := range leafKinds {
			if lk == KindZeroCot {
				rowSyms[k] = SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}
			} else if lk == KindBool {
				rowSyms[k] = SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: fmt.Sprintf("(_row_st.v%d != 0u)", k)}
			} else {
				rowSyms[k] = SymVal{Kind: lk, Shape: ScalarShape(lk), Expr: fmt.Sprintf("_row_st.v%d", k)}
			}
		}
		rIdx := 0
		rowVal := rebuildSymFromFlatScalars(rowSyms, &rIdx, st.AccShape)
		var stFaults []string
		stFaults = append(stFaults, initExpr+"_flt")
		if err := writeSymToTypedLVal(cc, dstExpr, rowVal, st.AccShape, &stFaults); err != nil {
			return err
		}
		if fltExpr := cc.orFaultExprs(stFaults...); fltExpr != "" {
			if faultToTF {
				cc.emit("_tf |= %s;", fltExpr)
			} else {
				cc.emit("atomic_fetch_or_explicit(fault_bits, %s, memory_order_relaxed);", fltExpr)
			}
		}
		if cc.usesDF64 {
			mslUsesDF64 = true
		}
		return nil
	}

	compP2 := newCompiler(plan.Corpus, TargetMetal)
	p2ActCond := "_tg_act[0] != 0u"
	p2AccExpr := "_tg_acc[0]"
	if maxSplitK == 1 {
		p2ActCond = "part_act[gid_g] != 0u"
		p2AccExpr = "part_acc[gid_g]"
	}
	if err := emitRowStore(compP2, "out_buf[gid_g]", p2ActCond, p2AccExpr, false); err != nil {
		return nil, false, err
	}

	var compTiledStore *compiler
	var allComps []*compiler
	if tp.UseTiled {
		compTiledStore = newCompiler(plan.Corpus, TargetMetal)
		if err := emitRowStore(compTiledStore, "out_buf[_m]", "_has != 0u", "_cur", true); err != nil {
			return nil, false, err
		}
		allComps = []*compiler{compOuter, compInner, compBody, compP2, compTiledStore}
	} else {
		allComps = []*compiler{compBody, compP2}
	}

	mslArgFields, hostArgFields, hostAssigns, mslBufParams, p1Binds, bufIdx := mc.finalizeMulti(
		allComps,
		[]string{"    int _mLen;", "    int _pLen;", "    int _splitK;"},
		[]string{"    int32_t _mLen;", "    int32_t _pLen;", "    int32_t _splitK;"},
		[]string{
			fmt.Sprintf("_a._mLen = (%s);", mExprHost),
			fmt.Sprintf("_a._pLen = (%s);", pExprHost),
			fmt.Sprintf("_a._splitK = (_a._pLen > 0) ? ((_a._pLen - 1) / %d + 1) : 1; if (_a._splitK > %d) _a._splitK = %d;",
				tgSize, maxSplitK, maxSplitK),
		},
	)

	// Respect Metal's 31-buffer binding limit (`_tiled` binds 5 fixed buffers after `mslBufParams`).
	emitTiled := tp.UseTiled && (bufIdx+5 <= 31)

	argsStruct := placeholder + "_args_t"
	p1Name := placeholder + "_p1"
	p2Name := placeholder + "_p2"
	tiledName := placeholder + "_tiled"
	pairFnName := placeholder + "_eval_pair"

	var combined strings.Builder
	combined.WriteString(stateDecl + "\n\n")
	if tp.UseTiled && tp.OuterDecl != "" {
		combined.WriteString(tp.OuterDecl + "\n\n")
	}
	if tp.UseTiled && !tp.InnerIsRange && tp.InnerDecl != "" {
		combined.WriteString(tp.InnerDecl + "\n\n")
	}
	combined.WriteString("typedef struct {\n" + strings.Join(mslArgFields, "\n") + "\n} " + argsStruct + ";\n\n")

	var helperFormals, helperCallArgs []string
	if tp.UseTiled {
		bufFormals, bufArgs := stripMSLBufferAttrs(mslBufParams)
		helperFormals = append(helperFormals, bufFormals...)
		helperCallArgs = append(helperCallArgs, bufArgs...)
		helperFormals = append(helperFormals, fmt.Sprintf("constant %s& _args", argsStruct))
		helperCallArgs = append(helperCallArgs, "_args")
		if tp.OuterBytes > 0 {
			helperFormals = append(helperFormals, fmt.Sprintf("%s _m_val", tp.OuterTy))
			helperCallArgs = append(helperCallArgs, "_m_val")
		}
		if tp.InnerIsRange {
			helperFormals = append(helperFormals, "int _in_idx")
		} else if tp.InnerBytes > 0 {
			helperFormals = append(helperFormals, fmt.Sprintf("%s _in_el", tp.InnerTy))
		}
		helperFormals = append(helperFormals, "thread uint& _tf")
		fmt.Fprintf(&combined, "inline %s %s(\n    %s\n) {\n", stateTy, pairFnName, strings.Join(helperFormals, ",\n    "))
		for _, cl := range compBody.constLines {
			combined.WriteString(cl + "\n")
		}
		for _, ln := range compBody.lines {
			combined.WriteString("    " + strings.TrimLeft(ln, " ") + "\n")
		}
		combined.WriteString("    return _el;\n}\n\n")
	}

	// Emit `_p1` (1-row-per-threadgroup Split-K kernel — primary when `!emitTiled`, tiny-M fallback when `emitTiled`):
	fmt.Fprintf(&combined, "kernel void %s(\n", p1Name)
	for _, bp := range mslBufParams {
		combined.WriteString(bp + "\n")
	}
	partAccSlot := bufIdx
	bufIdx++
	partActSlot := bufIdx
	bufIdx++
	argsSlot := bufIdx
	bufIdx++
	fltSlot := bufIdx
	fmt.Fprintf(&combined, "    device %s* part_acc [[buffer(%d)]],\n", stateTy, partAccSlot)
	fmt.Fprintf(&combined, "    device uchar* part_act [[buffer(%d)]],\n", partActSlot)
	fmt.Fprintf(&combined, "    constant %s& _args [[buffer(%d)]],\n", argsStruct, argsSlot)
	fmt.Fprintf(&combined, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", fltSlot)
	combined.WriteString("    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
	if tgSize > 1 {
		fmt.Fprintf(&combined, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, tgSize, tgSize)
	}
	if tp.UseTiled {
		for _, cl := range compOuter.constLines {
			combined.WriteString(cl + "\n")
		}
		for _, cl := range compInner.constLines {
			combined.WriteString(cl + "\n")
		}
	} else {
		for _, cl := range compBody.constLines {
			combined.WriteString(cl + "\n")
		}
	}
	combined.WriteString("    int _m = (int)(gid_g / (uint)_args._splitK);\n    int _tile = (int)(gid_g % (uint)_args._splitK);\n")
	fmt.Fprintf(&combined, "    uint _pStart = (uint)_tile * %du + tid;\n    uint _pStride = (uint)_args._splitK * %du;\n", tgSize, tgSize)
	fmt.Fprintf(&combined, "    %s _cur = {};\n    uchar _has = 0u;\n    uint _tf = 0u;\n", stateTy)
	if tp.UseTiled {
		if tp.OuterBytes > 0 {
			fmt.Fprintf(&combined, "    %s _m_val = {};\n", tp.OuterTy)
		}
		combined.WriteString("    if (_pStart < (uint)_args._pLen) {\n")
		for _, ln := range compOuter.lines {
			combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
		}
		combined.WriteString("    }\n")
		combined.WriteString("    for (uint _up = _pStart; _up < (uint)_args._pLen; _up += _pStride) {\n")
		p1Args := append([]string{}, helperCallArgs...)
		if tp.InnerIsRange {
			p1Args = append(p1Args, "(int)_up")
		} else {
			combined.WriteString("        int _pLoad = (int)_up;\n")
			if tp.InnerBytes > 0 {
				fmt.Fprintf(&combined, "        %s _in_tmp = {};\n", tp.InnerTy)
				p1Args = append(p1Args, "_in_tmp")
			}
			for _, ln := range compInner.lines {
				combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
			}
		}
		p1Args = append(p1Args, "_tf")
		fmt.Fprintf(&combined, "        %s _el = %s(%s);\n", stateTy, pairFnName, strings.Join(p1Args, ", "))
		fmt.Fprintf(&combined, "        if (_has == 0u) { _cur = _el; _has = 1u; } else { _cur = %s(_cur, _el); }\n", addFn)
		combined.WriteString("    }\n")
	} else {
		combined.WriteString("    for (uint _up = _pStart; _up < (uint)_args._pLen; _up += _pStride) {\n        int _p = (int)_up;\n")
		for _, ln := range compBody.lines {
			combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
		}
		fmt.Fprintf(&combined, "        if (_has == 0u) { _cur = _el; _has = 1u; } else { _cur = %s(_cur, _el); }\n", addFn)
		combined.WriteString("    }\n")
	}
	combined.WriteString("    if (_tf != 0u) { atomic_fetch_or_explicit(fault_bits, _tf, memory_order_relaxed); }\n")
	if tgSize == 1 {
		combined.WriteString("    if (tid == 0u) { part_acc[gid_g] = _cur; part_act[gid_g] = _has; }\n}\n\n")
	} else {
		combined.WriteString("    _tg_acc[tid] = _cur;\n    _tg_act[tid] = _has;\n")
		combined.WriteString("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
		fmt.Fprintf(&combined, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", tgSize/2)
		combined.WriteString("        if (tid < _half) {\n")
		fmt.Fprintf(&combined, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", addFn)
		combined.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
		combined.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
		combined.WriteString("    if (tid == 0u) { part_acc[gid_g] = _tg_acc[0]; part_act[gid_g] = _tg_act[0]; }\n}\n\n")
	}

	// Emit `_p2` (Split-K row-finalizer):
	fmt.Fprintf(&combined, "kernel void %s(\n", p2Name)
	fmt.Fprintf(&combined, "    device const %s* part_acc [[buffer(0)]],\n", stateTy)
	combined.WriteString("    device const uchar* part_act [[buffer(1)]],\n")
	fmt.Fprintf(&combined, "    device %s* out_buf [[buffer(2)]],\n", mslReg.cType(st.AccShape))
	fmt.Fprintf(&combined, "    constant %s& _args [[buffer(3)]],\n", argsStruct)
	combined.WriteString("    device atomic_uint* fault_bits [[buffer(4)]],\n    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
	if maxSplitK > 1 {
		fmt.Fprintf(&combined, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, maxSplitK, maxSplitK)
		combined.WriteString("    uint _base = gid_g * (uint)_args._splitK;\n")
		combined.WriteString("    if ((int)tid < _args._splitK) { _tg_acc[tid] = part_acc[_base + tid]; _tg_act[tid] = part_act[_base + tid]; } else { _tg_act[tid] = 0u; }\n")
		combined.WriteString("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
		fmt.Fprintf(&combined, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", maxSplitK/2)
		combined.WriteString("        if (tid < _half) {\n")
		fmt.Fprintf(&combined, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", addFn)
		combined.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
		combined.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
	}
	combined.WriteString("    if (tid == 0u) {\n")
	for _, cl := range compP2.constLines {
		combined.WriteString("        " + strings.TrimSpace(cl) + "\n")
	}
	for _, ln := range compP2.lines {
		combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
	}
	combined.WriteString("    }\n}")

	tOutSlot := partActSlot + 1
	tArgsSlot := tOutSlot + 1
	tFltSlot := tArgsSlot + 1
	if emitTiled {
		// Emit `_tiled` (cooperative `threadgroup`-shared 2D tiling: `TILE_M` rows x `TILE_P` inner elements):
		combined.WriteString("\n\n")
		fmt.Fprintf(&combined, "kernel void %s(\n", tiledName)
		for _, bp := range mslBufParams {
			combined.WriteString(bp + "\n")
		}
		fmt.Fprintf(&combined, "    device %s* part_acc [[buffer(%d)]],\n", stateTy, partAccSlot)
		fmt.Fprintf(&combined, "    device uchar* part_act [[buffer(%d)]],\n", partActSlot)
		fmt.Fprintf(&combined, "    device %s* out_buf [[buffer(%d)]],\n", mslReg.cType(st.AccShape), tOutSlot)
		fmt.Fprintf(&combined, "    constant %s& _args [[buffer(%d)]],\n", argsStruct, tArgsSlot)
		fmt.Fprintf(&combined, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", tFltSlot)
		combined.WriteString("    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
		useSharedInner := !tp.InnerIsRange && tp.InnerBytes > 0
		if useSharedInner {
			fmt.Fprintf(&combined, "    threadgroup %s _tg_inner[%d];\n", tp.InnerTy, tp.TileP)
		}
		for _, cl := range compOuter.constLines {
			combined.WriteString(cl + "\n")
		}
		for _, cl := range compInner.constLines {
			combined.WriteString(cl + "\n")
		}
		fmt.Fprintf(&combined, "    uint _nGroupsM = ((uint)_args._mLen + %du) / %du;\n", tp.TileM-1, tp.TileM)
		combined.WriteString("    uint _kTile = gid_g / _nGroupsM;\n    uint _mGroup = gid_g % _nGroupsM;\n")
		fmt.Fprintf(&combined, "    int _m = (int)(_mGroup * %du + tid);\n", tp.TileM)
		combined.WriteString("    uint _tf = 0u;\n")
		if tp.OuterBytes > 0 {
			fmt.Fprintf(&combined, "    %s _m_val = {};\n", tp.OuterTy)
		}
		combined.WriteString("    if (_m < _args._mLen) {\n")
		for _, ln := range compOuter.lines {
			combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
		}
		combined.WriteString("    }\n")
		fmt.Fprintf(&combined, "    %s _cur = {};\n    uchar _has = 0u;\n", stateTy)
		fmt.Fprintf(&combined, "    uint _pBaseStart = _kTile * %du;\n    uint _pBaseStride = (uint)_args._splitK * %du;\n", tp.TileP, tp.TileP)
		combined.WriteString("    for (uint _pBase = _pBaseStart; _pBase < (uint)_args._pLen; _pBase += _pBaseStride) {\n")
		if !tp.InnerIsRange {
			fmt.Fprintf(&combined, "        if (tid < %du) {\n", tp.TileP)
			combined.WriteString("            int _pLoad = (int)(_pBase + tid);\n")
			combined.WriteString("            if (_pLoad < _args._pLen) {\n")
			if useSharedInner {
				fmt.Fprintf(&combined, "                %s _in_tmp = {};\n", tp.InnerTy)
			}
			for _, ln := range compInner.lines {
				combined.WriteString("                " + strings.TrimLeft(ln, " ") + "\n")
			}
			if useSharedInner {
				combined.WriteString("                _tg_inner[tid] = _in_tmp;\n")
			}
			combined.WriteString("            }\n        }\n")
			if useSharedInner {
				combined.WriteString("        threadgroup_barrier(mem_flags::mem_threadgroup);\n")
			}
		}
		combined.WriteString("        if (_m < _args._mLen) {\n")
		fmt.Fprintf(&combined, "            uint _rem = (uint)_args._pLen - _pBase;\n            uint _tLim = (_rem < %du) ? _rem : %du;\n", tp.TileP, tp.TileP)
		combined.WriteString("            for (uint _k = 0u; _k < _tLim; _k++) {\n")
		tArgs := append([]string{}, helperCallArgs...)
		if tp.InnerIsRange {
			tArgs = append(tArgs, "(int)(_pBase + _k)")
		} else if useSharedInner {
			fmt.Fprintf(&combined, "                const %s _in_el = _tg_inner[_k];\n", tp.InnerTy)
			tArgs = append(tArgs, "_in_el")
		}
		tArgs = append(tArgs, "_tf")
		fmt.Fprintf(&combined, "                %s _el = %s(%s);\n", stateTy, pairFnName, strings.Join(tArgs, ", "))
		fmt.Fprintf(&combined, "                if (_has == 0u) { _cur = _el; _has = 1u; } else { _cur = %s(_cur, _el); }\n", addFn)
		combined.WriteString("            }\n        }\n")
		if useSharedInner {
			combined.WriteString("        threadgroup_barrier(mem_flags::mem_threadgroup);\n")
		}
		combined.WriteString("    }\n")
		combined.WriteString("    if (_m < _args._mLen) {\n")
		combined.WriteString("        if (_args._splitK == 1) {\n")
		for _, cl := range compTiledStore.constLines {
			combined.WriteString("            " + strings.TrimSpace(cl) + "\n")
		}
		for _, ln := range compTiledStore.lines {
			combined.WriteString("            " + strings.TrimLeft(ln, " ") + "\n")
		}
		combined.WriteString("        } else {\n")
		combined.WriteString("            uint _outSlot = (uint)_m * (uint)_args._splitK + _kTile;\n")
		combined.WriteString("            part_acc[_outSlot] = _cur;\n            part_act[_outSlot] = _has;\n")
		combined.WriteString("        }\n    }\n")
		combined.WriteString("    if (_tf != 0u) { atomic_fetch_or_explicit(fault_bits, _tf, memory_order_relaxed); }\n}")
	}

	var allConstDecls []string
	if tp.UseTiled {
		allConstDecls = mergeDedupStrings(compOuter.fileConstDecls, compInner.fileConstDecls, compBody.fileConstDecls, compP2.fileConstDecls, compTiledStore.fileConstDecls)
	} else {
		allConstDecls = mergeDedupStrings(compBody.fileConstDecls, compP2.fileConstDecls)
	}
	var pso1, pso2, psoTiled int
	if emitTiled {
		pso1, pso2, psoTiled = registerStageTriple(kBase, combined.String(), allConstDecls)
	} else {
		pso1, pso2 = registerStagePair(kBase, combined.String(), allConstDecls)
	}

	estStateBytes := 8 * (len(leafKinds) + 1)
	if allowZero {
		hostAccTy := hostReg.cType(st.AccShape)
		hostLines = append(hostLines, fmt.Sprintf("if ((%s) < 0 || (%s) < 0) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_OOB; } else if ((%s) == 0) {",
			mExprHost, pExprHost, mExprHost))
		for _, zl := range emitZeroLenShift3DFaultLinesC([]*LayBufView{st.OuterView}, "*(uint32_t*)[fault_buf contents]") {
			hostLines = append(hostLines, "    "+zl)
		}
		iz := emitZeroLenShift3DFaultLinesC([]*LayBufView{st.InnerView}, "*(uint32_t*)[fault_buf contents]")
		if len(iz) > 0 {
			hostLines = append(hostLines, fmt.Sprintf("    if ((%s) == 0) {", pExprHost))
			for _, zl := range iz {
				hostLines = append(hostLines, "        "+zl)
			}
			hostLines = append(hostLines, "    }")
		}
		hostLines = append(hostLines, fmt.Sprintf("} else if ((%s) == 0) {", pExprHost))
		hostLines = append(hostLines, "    lam_flush_gpu(&cb, &enc);")
		hostLines = append(hostLines, fmt.Sprintf("    *(uint32_t*)[fault_buf contents] |= %s_flt;", st.InitHostVar))
		for _, al := range emitActiveLenShift3DFaultLinesC([]*LayBufView{st.OuterView}, mExprHost, "*(uint32_t*)[fault_buf contents]") {
			hostLines = append(hostLines, "    "+al)
		}
		for _, zl := range emitZeroLenShift3DFaultLinesC([]*LayBufView{st.InnerView}, "*(uint32_t*)[fault_buf contents]") {
			hostLines = append(hostLines, "    "+zl)
		}
		hostLines = append(hostLines, fmt.Sprintf("    for (int _m = 0; _m < (%s); _m++) { ((%s*)[%s contents])[_m] = %s; }",
			mExprHost, hostAccTy, st.OutBufID, st.InitHostVar))
		hostLines = append(hostLines, "} else {")
	} else {
		hostLines = append(hostLines, fmt.Sprintf("if ((%s) <= 0 || (%s) <= 0) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_OOB; } else {",
			mExprHost, pExprHost))
	}
	hostLines = append(hostLines, "    typedef struct {\n    "+strings.Join(hostArgFields, "\n    ")+"\n    } _lam_args_t;")
	hostLines = append(hostLines, "    _lam_args_t _a = {0};")
	for _, ha := range hostAssigns {
		hostLines = append(hostLines, "    "+ha)
	}
	hostLines = append(hostLines, "    lam_ensure_gpu(queue, &cb, &enc);")
	if emitTiled {
		hostLines = append(hostLines, fmt.Sprintf("    if (_a._mLen >= %d || _a._pLen <= 256) {", metalReduce2DTiledMinM))
		hostLines = append(hostLines, fmt.Sprintf("        int32_t _nGroupsM = (_a._mLen - 1) / %d + 1;", tp.TileM))
		hostLines = append(hostLines, fmt.Sprintf("        int32_t _maxTilesP = (_a._pLen - 1) / %d + 1;", tp.TileP))
		hostLines = append(hostLines, fmt.Sprintf("        int32_t _tSplitK = 1;"))
		hostLines = append(hostLines, fmt.Sprintf("        if (_nGroupsM < %d && _maxTilesP > 1 && %d > 1) {", metalReduce2DTiledTargetTGs, maxSplitK))
		hostLines = append(hostLines, fmt.Sprintf("            _tSplitK = (%d + _nGroupsM - 1) / _nGroupsM;", metalReduce2DTiledTargetTGs))
		hostLines = append(hostLines, "            if (_tSplitK > _maxTilesP) _tSplitK = _maxTilesP;")
		hostLines = append(hostLines, fmt.Sprintf("            if (_tSplitK > %d) _tSplitK = %d;", maxSplitK, maxSplitK))
		hostLines = append(hostLines, "            if (_tSplitK < 1) _tSplitK = 1;")
		hostLines = append(hostLines, "        }")
		hostLines = append(hostLines, "        _a._splitK = _tSplitK;")
		hostLines = append(hostLines, "        NSUInteger _tGroups = (NSUInteger)_nGroupsM * (NSUInteger)_tSplitK;")
		hostLines = append(hostLines, "        id<MTLBuffer> _pAcc = fault_buf;")
		hostLines = append(hostLines, "        id<MTLBuffer> _pAct = fault_buf;")
		hostLines = append(hostLines, "        if (_tSplitK > 1) {")
		hostLines = append(hostLines, "            NSUInteger _pSlots = (NSUInteger)_a._mLen * (NSUInteger)_tSplitK;")
		hostLines = append(hostLines, fmt.Sprintf("            _pAcc = [dev newBufferWithLength:_pSlots * %du options:MTLResourceStorageModeShared];", estStateBytes))
		hostLines = append(hostLines, "            _pAct = [dev newBufferWithLength:_pSlots options:MTLResourceStorageModeShared];")
		hostLines = append(hostLines, "        }")
		hostLines = append(hostLines, fmt.Sprintf("        [enc setComputePipelineState:psos[%d]];", psoTiled))
		for _, bl := range p1Binds {
			hostLines = append(hostLines, "        "+bl)
		}
		hostLines = append(hostLines, fmt.Sprintf("        [enc setBuffer:_pAcc offset:0 atIndex:%d];", partAccSlot))
		hostLines = append(hostLines, fmt.Sprintf("        [enc setBuffer:_pAct offset:0 atIndex:%d];", partActSlot))
		hostLines = append(hostLines, fmt.Sprintf("        [enc setBuffer:%s offset:0 atIndex:%d];", st.OutBufID, tOutSlot))
		hostLines = append(hostLines, fmt.Sprintf("        lam_bind_args(enc, dev, &_a, sizeof(_a), %d);", tArgsSlot))
		hostLines = append(hostLines, fmt.Sprintf("        [enc setBuffer:fault_buf offset:0 atIndex:%d];", tFltSlot))
		hostLines = append(hostLines, fmt.Sprintf("        [enc dispatchThreadgroups:MTLSizeMake(_tGroups, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];", tp.TileM))
		hostLines = append(hostLines, "        if (_tSplitK > 1) {")
		hostLines = append(hostLines, fmt.Sprintf("            [enc setComputePipelineState:psos[%d]];", pso2))
		hostLines = append(hostLines, "            [enc setBuffer:_pAcc offset:0 atIndex:0];")
		hostLines = append(hostLines, "            [enc setBuffer:_pAct offset:0 atIndex:1];")
		hostLines = append(hostLines, fmt.Sprintf("            [enc setBuffer:%s offset:0 atIndex:2];", st.OutBufID))
		hostLines = append(hostLines, "            lam_bind_args(enc, dev, &_a, sizeof(_a), 3);")
		hostLines = append(hostLines, "            [enc setBuffer:fault_buf offset:0 atIndex:4];")
		hostLines = append(hostLines, fmt.Sprintf("            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_a._mLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];", maxSplitK))
		hostLines = append(hostLines, "        }")
		hostLines = append(hostLines, "    } else {")
		hostLines = append(hostLines, "        NSUInteger _nGroups = (NSUInteger)_a._mLen * (NSUInteger)_a._splitK;")
		hostLines = append(hostLines, fmt.Sprintf("        id<MTLBuffer> _pAcc = [dev newBufferWithLength:_nGroups * %du options:MTLResourceStorageModeShared];", estStateBytes))
		hostLines = append(hostLines, "        id<MTLBuffer> _pAct = [dev newBufferWithLength:_nGroups options:MTLResourceStorageModeShared];")
		hostLines = append(hostLines, fmt.Sprintf("        [enc setComputePipelineState:psos[%d]];", pso1))
		for _, bl := range p1Binds {
			hostLines = append(hostLines, "        "+bl)
		}
		hostLines = append(hostLines, fmt.Sprintf("        [enc setBuffer:_pAcc offset:0 atIndex:%d];", partAccSlot))
		hostLines = append(hostLines, fmt.Sprintf("        [enc setBuffer:_pAct offset:0 atIndex:%d];", partActSlot))
		hostLines = append(hostLines, fmt.Sprintf("        lam_bind_args(enc, dev, &_a, sizeof(_a), %d);", argsSlot))
		hostLines = append(hostLines, fmt.Sprintf("        [enc setBuffer:fault_buf offset:0 atIndex:%d];", fltSlot))
		hostLines = append(hostLines, fmt.Sprintf("        [enc dispatchThreadgroups:MTLSizeMake(_nGroups, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];", tgSize))
		hostLines = append(hostLines, fmt.Sprintf("        [enc setComputePipelineState:psos[%d]];", pso2))
		hostLines = append(hostLines, "        [enc setBuffer:_pAcc offset:0 atIndex:0];")
		hostLines = append(hostLines, "        [enc setBuffer:_pAct offset:0 atIndex:1];")
		hostLines = append(hostLines, fmt.Sprintf("        [enc setBuffer:%s offset:0 atIndex:2];", st.OutBufID))
		hostLines = append(hostLines, "        lam_bind_args(enc, dev, &_a, sizeof(_a), 3);")
		hostLines = append(hostLines, "        [enc setBuffer:fault_buf offset:0 atIndex:4];")
		hostLines = append(hostLines, fmt.Sprintf("        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_a._mLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];", maxSplitK))
		hostLines = append(hostLines, "    }")
	} else {
		hostLines = append(hostLines, "    NSUInteger _nGroups = (NSUInteger)_a._mLen * (NSUInteger)_a._splitK;")
		hostLines = append(hostLines, fmt.Sprintf("    id<MTLBuffer> _pAcc = [dev newBufferWithLength:_nGroups * %du options:MTLResourceStorageModeShared];", estStateBytes))
		hostLines = append(hostLines, "    id<MTLBuffer> _pAct = [dev newBufferWithLength:_nGroups options:MTLResourceStorageModeShared];")
		hostLines = append(hostLines, fmt.Sprintf("    [enc setComputePipelineState:psos[%d]];", pso1))
		for _, bl := range p1Binds {
			hostLines = append(hostLines, "    "+bl)
		}
		hostLines = append(hostLines, fmt.Sprintf("    [enc setBuffer:_pAcc offset:0 atIndex:%d];", partAccSlot))
		hostLines = append(hostLines, fmt.Sprintf("    [enc setBuffer:_pAct offset:0 atIndex:%d];", partActSlot))
		hostLines = append(hostLines, fmt.Sprintf("    lam_bind_args(enc, dev, &_a, sizeof(_a), %d);", argsSlot))
		hostLines = append(hostLines, fmt.Sprintf("    [enc setBuffer:fault_buf offset:0 atIndex:%d];", fltSlot))
		hostLines = append(hostLines, fmt.Sprintf("    [enc dispatchThreadgroups:MTLSizeMake(_nGroups, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];", tgSize))
		hostLines = append(hostLines, fmt.Sprintf("    [enc setComputePipelineState:psos[%d]];", pso2))
		hostLines = append(hostLines, "    [enc setBuffer:_pAcc offset:0 atIndex:0];")
		hostLines = append(hostLines, "    [enc setBuffer:_pAct offset:0 atIndex:1];")
		hostLines = append(hostLines, fmt.Sprintf("    [enc setBuffer:%s offset:0 atIndex:2];", st.OutBufID))
		hostLines = append(hostLines, "    lam_bind_args(enc, dev, &_a, sizeof(_a), 3);")
		hostLines = append(hostLines, "    [enc setBuffer:fault_buf offset:0 atIndex:4];")
		hostLines = append(hostLines, fmt.Sprintf("    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_a._mLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];", maxSplitK))
	}
	hostLines = append(hostLines, "}")

	return hostLines, mslUsesDF64, nil
}

// =============================================================================
// Persistent Multi-Fixture `.lay` Batch Executor (Compiles ONCE per Kernel!)
// =============================================================================

// LayBatchResult holds one fixture's result Value or `RuntimeFaultError` from `EvalCompiledLayBatch`.
type LayBatchResult struct {
	Val Value
	Err error
}

// EvalCompiledLayBatch compiles `plan` ONCE for `target` (`TargetC`, `TargetCEmu`, or `TargetMetal`)
// and executes all `batchInVals` (which may have DIFFERENT runtime buffer dimensions `N, M, P` per fixture!)
// against that single compiled binary, verifying G5 bit-identical repeat runs on every invocation.
func EvalCompiledLayBatch(plan *LayKernelPlan, batchInVals [][]Value, target Target) ([]LayBatchResult, error) {
	return EvalCompiledLayBatchWithDims(plan, nil, batchInVals, target)
}

// EvalCompiledLayBatchWithDims compiles `plan` ONCE for `target` and executes all `batchInVals` with optional
// per-case explicit runtime dimension overrides `batchDims[ci]`.
func EvalCompiledLayBatchWithDims(plan *LayKernelPlan, batchDims []map[string]int, batchInVals [][]Value, target Target) ([]LayBatchResult, error) {
	if len(batchInVals) == 0 {
		return nil, nil
	}
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	ck, err := CompileLayPlan(plan, target, "lam_lay_entry")
	if err != nil {
		return nil, err
	}

	bName := "c"
	if target == TargetCEmu {
		bName = "c-emu"
	} else if target == TargetMetal {
		bName = "metal"
	}

	var req bytes.Buffer
	var hdr4 [4]byte
	binary.LittleEndian.PutUint32(hdr4[:], uint32(len(batchInVals)))
	req.Write(hdr4[:])

	type caseOutMeta struct {
		dimMap  map[string]int
		outLens []int
	}
	metas := make([]caseOutMeta, len(batchInVals))
	preErrors := make([]error, len(batchInVals))

	for ci, inVals := range batchInVals {
		var expDims map[string]int
		if ci < len(batchDims) {
			expDims = batchDims[ci]
		}
		// If `allowZero` and `expDims` deliberately passes a negative dimension `< 0`, pass that negative `dim_<dp>`
		// directly through to the compiled C/Metal ABI so the compiled binary's `LAM_FAULT_OOB` guard is exercised!
		hasNegExplicit := false
		if allowZero && expDims != nil {
			for _, dv := range expDims {
				if dv < 0 {
					hasNegExplicit = true
					break
				}
			}
		}
		if hasNegExplicit && len(inVals) == len(plan.Kernel.Params) {
			binary.LittleEndian.PutUint32(hdr4[:], 0) // skip flag = 0
			req.Write(hdr4[:])
			for _, dp := range plan.DimParams {
				dv := int32(0)
				if v, ok := expDims[dp]; ok {
					dv = int32(v)
				}
				binary.LittleEndian.PutUint32(hdr4[:], uint32(dv))
				req.Write(hdr4[:])
			}
			for _, in := range plan.Inputs {
				var raw []byte
				if !in.IsBuf {
					sz, _ := LayElemLayout(in.HostShape, target)
					raw = make([]byte, sz)
				}
				binary.LittleEndian.PutUint32(hdr4[:], uint32(len(raw)))
				req.Write(hdr4[:])
				req.Write(raw)
			}
			outLens := make([]int, len(plan.Outputs))
			for oi, out := range plan.Outputs {
				var byteLen int
				if !out.IsBuf {
					byteLen, _ = LayElemLayout(out.HostShape, target)
					outLens[oi] = 1
				}
				binary.LittleEndian.PutUint32(hdr4[:], uint32(byteLen))
				req.Write(hdr4[:])
			}
			metas[ci] = caseOutMeta{dimMap: expDims, outLens: outLens}
			continue
		}

		dimMap, dimVec, hostEnv, bufEnv, _, bErr := BindLayRuntimeDimsAndLeavesWithDims(plan, expDims, inVals)
		if bErr != nil {
			preErrors[ci] = bErr
			// Write dummy 0-dim placeholder so batch indices stay aligned (skipped by runner via flag):
			binary.LittleEndian.PutUint32(hdr4[:], 1) // skip flag = 1
			req.Write(hdr4[:])
			continue
		}
		binary.LittleEndian.PutUint32(hdr4[:], 0) // skip flag = 0
		req.Write(hdr4[:])
		for _, dv := range dimVec {
			binary.LittleEndian.PutUint32(hdr4[:], uint32(dv))
			req.Write(hdr4[:])
		}
		for _, in := range plan.Inputs {
			var raw []byte
			if in.IsBuf {
				rb := bufEnv[in.Name]
				raw, err = MarshalLayBufferBytes(rb.elems, in.ElemShape, target)
				if err != nil {
					return nil, err
				}
			} else {
				raw, err = MarshalLayValueBytes(hostEnv[in.Name], in.HostShape, target)
				if err != nil {
					return nil, err
				}
			}
			binary.LittleEndian.PutUint32(hdr4[:], uint32(len(raw)))
			req.Write(hdr4[:])
			req.Write(raw)
		}
		outLens := make([]int, len(plan.Outputs))
		for oi, out := range plan.Outputs {
			var byteLen int
			if out.IsBuf {
				cnt, dErr := evalLayDimConcreteMode(out.Dim, dimMap, nil, allowZero)
				if dErr != nil {
					return nil, dErr
				}
				eSz, _ := LayElemLayout(out.ElemShape, target)
				byteLen = cnt * eSz
				outLens[oi] = cnt
			} else {
				eSz, _ := LayElemLayout(out.HostShape, target)
				byteLen = eSz
				outLens[oi] = 1
			}
			binary.LittleEndian.PutUint32(hdr4[:], uint32(byteLen))
			req.Write(hdr4[:])
		}
		metas[ci] = caseOutMeta{dimMap: dimMap, outLens: outLens}
	}

	tmpDir, err := os.MkdirTemp("", "lam_lay_batch_*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmpDir)

	reqPath := filepath.Join(tmpDir, "req.bin")
	respPath := filepath.Join(tmpDir, "resp.bin")
	if err := os.WriteFile(reqPath, req.Bytes(), 0644); err != nil {
		return nil, err
	}

	binPath := filepath.Join(tmpDir, "runner")
	var compCmd *exec.Cmd
	if target == TargetMetal {
		if !HasMetalDevice() {
			return nil, fmt.Errorf("Apple Metal GPU device not available on this host")
		}
		mslPath := filepath.Join(tmpDir, "kernel.metal")
		if err := os.WriteFile(mslPath, []byte(ck.Source), 0644); err != nil {
			return nil, err
		}
		objcSrc := buildLayMetalBatchDriverSource(ck)
		objcPath := filepath.Join(tmpDir, "driver.m")
		if err := os.WriteFile(objcPath, []byte(objcSrc), 0644); err != nil {
			return nil, err
		}
		compCmd, err = metalCompileCommand(binPath, objcPath)
		if err != nil {
			return nil, err
		}
	} else {
		cSrc := buildLayCBatchDriverSource(ck, target)
		cPath := filepath.Join(tmpDir, "driver.c")
		if err := os.WriteFile(cPath, []byte(cSrc), 0644); err != nil {
			return nil, err
		}
		compCmd, err = cCompileCommand(binPath, cPath, false)
		if err != nil {
			return nil, err
		}
	}

	if out, err := compCmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("compile %s .lay runner for %s: %v\n%s", bName, plan.Kernel.Selector, err, string(out))
	}

	var runArgs []string
	if target == TargetMetal {
		runArgs = []string{filepath.Join(tmpDir, "kernel.metal"), reqPath, respPath}
	} else {
		runArgs = []string{reqPath, respPath}
	}
	runCmd := exec.Command(binPath, runArgs...)
	if out, err := runCmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("execute %s .lay runner for %s: %v\n%s", bName, plan.Kernel.Selector, err, string(out))
	}

	respBytes, err := os.ReadFile(respPath)
	if err != nil {
		return nil, err
	}

	results := make([]LayBatchResult, len(batchInVals))
	off := 0
	readU32 := func() (uint32, error) {
		if off+4 > len(respBytes) {
			return 0, fmt.Errorf("truncated .lay batch response")
		}
		v := binary.LittleEndian.Uint32(respBytes[off : off+4])
		off += 4
		return v, nil
	}

	for ci := range batchInVals {
		if preErrors[ci] != nil {
			results[ci] = LayBatchResult{Err: preErrors[ci]}
			continue
		}
		g5Fail, err := readU32()
		if err != nil {
			return nil, err
		}
		faultBits, err := readU32()
		if err != nil {
			return nil, err
		}
		rawOuts := make([][]byte, len(plan.Outputs))
		for oi := range plan.Outputs {
			bLen, err := readU32()
			if err != nil {
				return nil, err
			}
			if off+int(bLen) > len(respBytes) {
				return nil, fmt.Errorf("truncated .lay output bytes")
			}
			rawOuts[oi] = respBytes[off : off+int(bLen)]
			off += int(bLen)
		}
		if g5Fail != 0 {
			results[ci] = LayBatchResult{
				Err: fmt.Errorf("%s G5 determinism violation: repeat runs produced non-identical output/fault bytes", bName),
			}
			continue
		}
		if faultBits != 0 {
			fm := FaultMask(faultBits)
			results[ci] = LayBatchResult{
				Err: &RuntimeFaultError{
					Fault:   fm,
					Backend: bName,
				},
			}
			continue
		}
		// Decode output leaves back into `Value` matching `plan.Result`:
		outIdx := 0
		val, decErr := decodeLayOutputsToValue(plan.Result, plan.Outputs, rawOuts, metas[ci].outLens, &outIdx, target)
		results[ci] = LayBatchResult{Val: val, Err: decErr}
	}
	return results, nil
}

func decodeLayOutputsToValue(
	res LayVal,
	abiOuts []LayLeafABI,
	rawOuts [][]byte,
	outCounts []int,
	outIdx *int,
	target Target,
) (Value, error) {
	switch res.Kind {
	case LayValHost:
		if sz, _ := LayElemLayout(res.HostShape, target); sz == 0 {
			return makeTypedZeroValue(res.HostShape), nil
		}
		idx := *outIdx
		*outIdx++
		return UnmarshalLayValueBytes(rawOuts[idx], 0, res.HostShape, target)
	case LayValBuf:
		if sz, _ := LayElemLayout(res.View.ElemShape, target); sz == 0 {
			return Value{}, fmt.Errorf("unexpected ZeroCot buffer output")
		}
		idx := *outIdx
		*outIdx++
		return UnmarshalLayBufferBytes(rawOuts[idx], outCounts[idx], res.View.ElemShape, target)
	case LayValPair:
		lv, err := decodeLayOutputsToValue(*res.Left, abiOuts, rawOuts, outCounts, outIdx, target)
		if err != nil {
			return Value{}, err
		}
		rv, err := decodeLayOutputsToValue(*res.Right, abiOuts, rawOuts, outCounts, outIdx, target)
		if err != nil {
			return Value{}, err
		}
		return PairVal(lv, rv)
	case LayValContainer:
		flds := make([]Value, len(res.Fields))
		slotShapes := make([]Shape, len(res.Fields))
		for i, f := range res.Fields {
			fv, err := decodeLayOutputsToValue(f, abiOuts, rawOuts, outCounts, outIdx, target)
			if err != nil {
				return Value{}, err
			}
			flds[i] = fv
			slotShapes[i] = fv.Shape
		}
		tArgs := make([]string, len(res.TypeArgs))
		for i, ta := range res.TypeArgs {
			tArgs[i] = ta.Display()
		}
		sh := NominalShape(res.ShapeName, tArgs, res.SlotNames, slotShapes)
		return ShapeVal(sh, flds)
	}
	return ZeroCotVal(), nil
}

func buildLayCBatchDriverSource(ck *CompiledLayKernel, target Target) string {
	reg := newLayCTypeReg(target)
	for _, in := range ck.Inputs {
		if in.IsBuf {
			reg.cType(in.ElemShape)
		} else {
			reg.cType(in.HostShape)
		}
	}
	for _, out := range ck.Outputs {
		if out.IsBuf {
			reg.cType(out.ElemShape)
		} else {
			reg.cType(out.HostShape)
		}
	}

	var sb strings.Builder
	sb.WriteString(ck.Source)
	sb.WriteString(`
static int read_u32(FILE* f, uint32_t* out) {
    return fread(out, sizeof(uint32_t), 1, f) == 1 ? 0 : -1;
}
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 3;
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 4;
    uint32_t n_cases = 0;
    if (read_u32(fi, &n_cases) != 0) return 5;
    for (uint32_t c = 0; c < n_cases; c++) {
        uint32_t skip = 0;
        if (read_u32(fi, &skip) != 0) return 6;
        if (skip != 0) continue;
`)
	for _, dp := range ck.DimParams {
		dn := "dim_" + sanitizeABIIdent(dp)
		fmt.Fprintf(&sb, "        uint32_t _u_%s = 0; if (read_u32(fi, &_u_%s) != 0) return 7; int32_t %s = (int32_t)_u_%s;\n", dn, dn, dn, dn)
	}
	var callArgs1, callArgs2 []string
	for _, dp := range ck.DimParams {
		dn := "dim_" + sanitizeABIIdent(dp)
		callArgs1 = append(callArgs1, dn)
		callArgs2 = append(callArgs2, dn)
	}
	for i, in := range ck.Inputs {
		fmt.Fprintf(&sb, "        uint32_t _in_len_%d = 0; if (read_u32(fi, &_in_len_%d) != 0) return 8;\n", i, i)
		fmt.Fprintf(&sb, "        uint8_t* _in_raw_%d = (uint8_t*)calloc(_in_len_%d > 0 ? _in_len_%d : 1u, 1u);\n", i, i, i)
		fmt.Fprintf(&sb, "        if (_in_len_%d > 0 && fread(_in_raw_%d, 1, _in_len_%d, fi) != _in_len_%d) return 9;\n", i, i, i, i)
		if in.IsBuf {
			cTy := reg.cType(in.ElemShape)
			arg := fmt.Sprintf("(const %s*)_in_raw_%d", cTy, i)
			callArgs1 = append(callArgs1, arg)
			callArgs2 = append(callArgs2, arg)
		} else {
			cTy := reg.cType(in.HostShape)
			fmt.Fprintf(&sb, "        %s _in_val_%d; memset(&_in_val_%d, 0, sizeof(_in_val_%d)); memcpy(&_in_val_%d, _in_raw_%d, sizeof(%s));\n",
				cTy, i, i, i, i, i, cTy)
			arg := fmt.Sprintf("_in_val_%d", i)
			callArgs1 = append(callArgs1, arg)
			callArgs2 = append(callArgs2, arg)
		}
	}
	for i, out := range ck.Outputs {
		var cTy string
		if out.IsBuf {
			cTy = reg.cType(out.ElemShape)
		} else {
			cTy = reg.cType(out.HostShape)
		}
		fmt.Fprintf(&sb, "        uint32_t _out_len_%d = 0; if (read_u32(fi, &_out_len_%d) != 0) return 10;\n", i, i)
		fmt.Fprintf(&sb, "        uint8_t* _out1_%d = (uint8_t*)calloc(_out_len_%d > 0 ? _out_len_%d : 1u, 1u);\n", i, i, i)
		fmt.Fprintf(&sb, "        uint8_t* _out2_%d = (uint8_t*)calloc(_out_len_%d > 0 ? _out_len_%d : 1u, 1u);\n", i, i, i)
		callArgs1 = append(callArgs1, fmt.Sprintf("(%s*)_out1_%d", cTy, i))
		callArgs2 = append(callArgs2, fmt.Sprintf("(%s*)_out2_%d", cTy, i))
	}
	callArgs1 = append(callArgs1, "&_flt1")
	callArgs2 = append(callArgs2, "&_flt2")

	sb.WriteString("        uint32_t _flt1 = 0u, _flt2 = 0u;\n")
	fmt.Fprintf(&sb, "        %s(%s);\n", ck.FnName, strings.Join(callArgs1, ", "))
	fmt.Fprintf(&sb, "        %s(%s);\n", ck.FnName, strings.Join(callArgs2, ", "))
	sb.WriteString("        uint32_t _g5_fail = (_flt1 != _flt2) ? 1u : 0u;\n")
	for i := range ck.Outputs {
		fmt.Fprintf(&sb, "        if (_flt1 == 0u && _out_len_%d > 0 && memcmp(_out1_%d, _out2_%d, _out_len_%d) != 0) _g5_fail = 1u;\n", i, i, i, i)
	}
	sb.WriteString("        fwrite(&_g5_fail, sizeof(uint32_t), 1, fo);\n")
	sb.WriteString("        fwrite(&_flt1, sizeof(uint32_t), 1, fo);\n")
	for i := range ck.Outputs {
		fmt.Fprintf(&sb, "        fwrite(&_out_len_%d, sizeof(uint32_t), 1, fo);\n", i)
		fmt.Fprintf(&sb, "        if (_out_len_%d > 0) fwrite(_out1_%d, 1, _out_len_%d, fo);\n", i, i, i)
		fmt.Fprintf(&sb, "        free(_out1_%d); free(_out2_%d);\n", i, i)
	}
	for i := range ck.Inputs {
		fmt.Fprintf(&sb, "        free(_in_raw_%d);\n", i)
	}
	sb.WriteString("    }\n    fclose(fi); fclose(fo);\n    return 0;\n}\n")
	return sb.String()
}

func buildLayMetalBatchDriverSource(ck *CompiledLayKernel) string {
	reg := newLayCTypeReg(TargetCEmu)
	for _, in := range ck.Inputs {
		if in.IsBuf {
			reg.cType(in.ElemShape)
		} else {
			reg.cType(in.HostShape)
		}
	}
	for _, out := range ck.Outputs {
		if out.IsBuf {
			reg.cType(out.ElemShape)
		} else {
			reg.cType(out.HostShape)
		}
	}

	var sb strings.Builder
	sb.WriteString(ck.HostDriver)
	sb.WriteString(`
static int read_u32(FILE* f, uint32_t* out) {
    return fread(out, sizeof(uint32_t), 1, f) == 1 ? 0 : -1;
}
int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 4) return 2;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device\n"); return 3; }
        NSError* err = nil;
        NSString* mslSrc = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&err];
        if (!mslSrc) { fprintf(stderr, "Read MSL error: %s\n", [[err localizedDescription] UTF8String]); return 4; }
` + metalSafeCompileOptionsObjC + `
        id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];
        if (!lib) { fprintf(stderr, "Compile MSL error: %s\n", [[err localizedDescription] UTF8String]); return 5; }
`)
	nStages := len(ck.StageNames)
	if nStages == 0 {
		sb.WriteString("        id<MTLComputePipelineState> psos[1] = { nil };\n")
	} else {
		fmt.Fprintf(&sb, "        id<MTLComputePipelineState> psos[%d];\n", nStages)
		for i, sn := range ck.StageNames {
			fmt.Fprintf(&sb, "        {\n            id<MTLFunction> fn = [lib newFunctionWithName:@%q];\n", sn)
			fmt.Fprintf(&sb, "            if (!fn) { fprintf(stderr, \"Missing Metal kernel %s\\n\"); return 6; }\n", sn)
			fmt.Fprintf(&sb, "            psos[%d] = [dev newComputePipelineStateWithFunction:fn error:&err];\n", i)
			fmt.Fprintf(&sb, "            if (!psos[%d]) { fprintf(stderr, \"PSO error: %%s\\n\", [[err localizedDescription] UTF8String]); return 7; }\n        }\n", i)
		}
	}
	sb.WriteString(`        id<MTLCommandQueue> queue = [dev newCommandQueue];
        FILE* fi = fopen(argv[2], "rb");
        if (!fi) return 8;
        FILE* fo = fopen(argv[3], "wb");
        if (!fo) return 9;
        uint32_t n_cases = 0;
        if (read_u32(fi, &n_cases) != 0) return 10;
        for (uint32_t c = 0; c < n_cases; c++) {
            @autoreleasepool {
                uint32_t skip = 0;
                if (read_u32(fi, &skip) != 0) return 11;
                if (skip != 0) continue;
`)
	var callArgs1, callArgs2 []string
	callArgs1 = append(callArgs1, "dev", "queue", "psos")
	callArgs2 = append(callArgs2, "dev", "queue", "psos")
	for _, dp := range ck.DimParams {
		dn := "dim_" + sanitizeABIIdent(dp)
		fmt.Fprintf(&sb, "                uint32_t _u_%s = 0; if (read_u32(fi, &_u_%s) != 0) return 12; int32_t %s = (int32_t)_u_%s;\n", dn, dn, dn, dn)
		callArgs1 = append(callArgs1, dn)
		callArgs2 = append(callArgs2, dn)
	}
	for i, in := range ck.Inputs {
		fmt.Fprintf(&sb, "                uint32_t _in_len_%d = 0; if (read_u32(fi, &_in_len_%d) != 0) return 13;\n", i, i)
		if in.IsBuf {
			fmt.Fprintf(&sb, "                id<MTLBuffer> _in_buf_%d = [dev newBufferWithLength:(_in_len_%d > 0 ? _in_len_%d : 4u) options:MTLResourceStorageModeShared];\n", i, i, i)
			fmt.Fprintf(&sb, "                if (_in_len_%d > 0 && fread([_in_buf_%d contents], 1, _in_len_%d, fi) != _in_len_%d) return 14;\n", i, i, i, i)
			callArgs1 = append(callArgs1, fmt.Sprintf("_in_buf_%d", i))
			callArgs2 = append(callArgs2, fmt.Sprintf("_in_buf_%d", i))
		} else {
			cTy := reg.cType(in.HostShape)
			fmt.Fprintf(&sb, "                %s _in_val_%d; memset(&_in_val_%d, 0, sizeof(_in_val_%d));\n", cTy, i, i, i)
			fmt.Fprintf(&sb, "                if (_in_len_%d > 0 && fread(&_in_val_%d, 1, _in_len_%d, fi) != _in_len_%d) return 14;\n", i, i, i, i)
			callArgs1 = append(callArgs1, fmt.Sprintf("_in_val_%d", i))
			callArgs2 = append(callArgs2, fmt.Sprintf("_in_val_%d", i))
		}
	}
	for i, out := range ck.Outputs {
		fmt.Fprintf(&sb, "                uint32_t _out_len_%d = 0; if (read_u32(fi, &_out_len_%d) != 0) return 15;\n", i, i)
		if out.IsBuf {
			fmt.Fprintf(&sb, "                id<MTLBuffer> _out1_%d = [dev newBufferWithLength:(_out_len_%d > 0 ? _out_len_%d : 4u) options:MTLResourceStorageModeShared];\n", i, i, i)
			fmt.Fprintf(&sb, "                id<MTLBuffer> _out2_%d = [dev newBufferWithLength:(_out_len_%d > 0 ? _out_len_%d : 4u) options:MTLResourceStorageModeShared];\n", i, i, i)
			callArgs1 = append(callArgs1, fmt.Sprintf("_out1_%d", i))
			callArgs2 = append(callArgs2, fmt.Sprintf("_out2_%d", i))
		} else {
			cTy := reg.cType(out.HostShape)
			fmt.Fprintf(&sb, "                %s _out1_%d; memset(&_out1_%d, 0, sizeof(_out1_%d));\n", cTy, i, i, i)
			fmt.Fprintf(&sb, "                %s _out2_%d; memset(&_out2_%d, 0, sizeof(_out2_%d));\n", cTy, i, i, i)
			callArgs1 = append(callArgs1, fmt.Sprintf("&_out1_%d", i))
			callArgs2 = append(callArgs2, fmt.Sprintf("&_out2_%d", i))
		}
	}
	callArgs1 = append(callArgs1, "&_flt1")
	callArgs2 = append(callArgs2, "&_flt2")

	sb.WriteString("                uint32_t _flt1 = 0u, _flt2 = 0u;\n")
	fmt.Fprintf(&sb, "                %s_metal_run(%s);\n", ck.FnName, strings.Join(callArgs1, ", "))
	fmt.Fprintf(&sb, "                %s_metal_run(%s);\n", ck.FnName, strings.Join(callArgs2, ", "))
	sb.WriteString("                uint32_t _g5_fail = (_flt1 != _flt2) ? 1u : 0u;\n")
	for i, out := range ck.Outputs {
		if out.IsBuf {
			fmt.Fprintf(&sb, "                if (_flt1 == 0u && _out_len_%d > 0 && memcmp([_out1_%d contents], [_out2_%d contents], _out_len_%d) != 0) _g5_fail = 1u;\n", i, i, i, i)
		} else {
			fmt.Fprintf(&sb, "                if (_flt1 == 0u && _out_len_%d > 0 && memcmp(&_out1_%d, &_out2_%d, _out_len_%d) != 0) _g5_fail = 1u;\n", i, i, i, i)
		}
	}
	sb.WriteString("                fwrite(&_g5_fail, sizeof(uint32_t), 1, fo);\n")
	sb.WriteString("                fwrite(&_flt1, sizeof(uint32_t), 1, fo);\n")
	for i, out := range ck.Outputs {
		fmt.Fprintf(&sb, "                fwrite(&_out_len_%d, sizeof(uint32_t), 1, fo);\n", i)
		if out.IsBuf {
			fmt.Fprintf(&sb, "                if (_out_len_%d > 0) fwrite([_out1_%d contents], 1, _out_len_%d, fo);\n", i, i, i)
		} else {
			fmt.Fprintf(&sb, "                if (_out_len_%d > 0) fwrite(&_out1_%d, 1, _out_len_%d, fo);\n", i, i, i)
		}
	}
	sb.WriteString("            }\n        }\n        fclose(fi); fclose(fo);\n        return 0;\n    }\n}\n")
	return sb.String()
}

// BuildLayBenchmarkBinaries emits standalone `kernel.h`, `kernel.c`, `kernel.metal`, `bench_c`, and `bench_metal`
// into `outDir` for `lam compile -corpus <file.lay> -entry <kernel>` (requiring NO `-dims` flag at compile time!).
func BuildLayBenchmarkBinaries(corpus *ast.Corpus, kd ast.KernelDecl, dimsSpec string, outDir string) (*CompiledLayKernel, *CompiledLayKernel, error) {
	plan, err := LowerLayKernel(corpus, kd)
	if err != nil {
		return nil, nil, err
	}
	ck, err := CompileLayPlan(plan, TargetC, defaultLayKernelSymbol(corpus, kd))
	if err != nil {
		return nil, nil, err
	}
	mk, err := CompileLayPlan(plan, TargetMetal, defaultLayKernelSymbol(corpus, kd))
	if err != nil {
		return nil, nil, err
	}
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return nil, nil, err
	}
	if err := os.WriteFile(filepath.Join(outDir, "kernel.h"), []byte(ck.Header), 0644); err != nil {
		return nil, nil, err
	}
	if err := os.WriteFile(filepath.Join(outDir, "kernel.c"), []byte(ck.Source), 0644); err != nil {
		return nil, nil, err
	}
	if err := os.WriteFile(filepath.Join(outDir, "kernel.metal"), []byte(mk.Source), 0644); err != nil {
		return nil, nil, err
	}

	// Default benchmark dimension values (`1024`, overridden by optional `-dims`):
	named, positional, err := ParseDimsFlag(dimsSpec)
	if err != nil {
		return nil, nil, err
	}
	benchDims := make([]int, len(plan.DimParams))
	posIdx := 0
	for i, dp := range plan.DimParams {
		if v, ok := named[dp]; ok {
			benchDims[i] = v
		} else if posIdx < len(positional) {
			benchDims[i] = positional[posIdx]
			posIdx++
		} else {
			benchDims[i] = 1024
		}
	}

	// Build standalone `bench_c`:
	benchCSrc := buildLayStandaloneBenchC(ck, benchDims)
	benchCFile := filepath.Join(outDir, "bench_c.c")
	if err := os.WriteFile(benchCFile, []byte(benchCSrc), 0644); err != nil {
		return nil, nil, err
	}
	if HasCCompiler() {
		cmd, err := cCompileCommand(filepath.Join(outDir, "bench_c"), benchCFile, false)
		if err != nil {
			return nil, nil, err
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			return nil, nil, fmt.Errorf("compile bench_c: %v\n%s", err, string(out))
		}
	}

	// Build standalone `bench_metal` on macOS when Metal toolchain is present:
	benchMSrc := buildLayStandaloneBenchMetal(mk, benchDims, filepath.Join(outDir, "kernel.metal"))
	benchMFile := filepath.Join(outDir, "bench_metal.m")
	if err := os.WriteFile(benchMFile, []byte(benchMSrc), 0644); err != nil {
		return nil, nil, err
	}
	if HasMetalToolchain() {
		cmd, err := metalCompileCommand(filepath.Join(outDir, "bench_metal"), benchMFile)
		if err != nil {
			return nil, nil, err
		}
		if out, err := cmd.CombinedOutput(); err != nil {
			return nil, nil, fmt.Errorf("compile bench_metal: %v\n%s", err, string(out))
		}
	}
	return ck, mk, nil
}

func buildLayStandaloneBenchC(ck *CompiledLayKernel, defaultDims []int) string {
	reg := newLayCTypeReg(TargetC)
	for _, in := range ck.Inputs {
		if in.IsBuf {
			reg.cType(in.ElemShape)
		} else {
			reg.cType(in.HostShape)
		}
	}
	for _, out := range ck.Outputs {
		if out.IsBuf {
			reg.cType(out.ElemShape)
		} else {
			reg.cType(out.HostShape)
		}
	}
	var sb strings.Builder
	sb.WriteString("#include <time.h>\n")
	sb.WriteString(ck.Source)
	sb.WriteString("\nint main(int argc, char** argv) {\n    int iters = argc > 1 ? atoi(argv[1]) : 50;\n    if (iters <= 0) iters = 1;\n")
	var callArgs []string
	dimMap := map[string]int{}
	for i, dp := range ck.DimParams {
		dn := "dim_" + sanitizeABIIdent(dp)
		dimMap[dp] = defaultDims[i]
		fmt.Fprintf(&sb, "    int32_t %s = argc > %d ? atoi(argv[%d]) : %d;\n", dn, 2+i, 2+i, defaultDims[i])
		callArgs = append(callArgs, dn)
	}
	for i, in := range ck.Inputs {
		if in.IsBuf {
			cTy := reg.cType(in.ElemShape)
			nExpr := layDimCExpr(in.Dim, func(hv string) string { return hv })
			fmt.Fprintf(&sb, "    %s* _in_%d = (%s*)calloc((size_t)(%s), sizeof(%s));\n", cTy, i, cTy, nExpr, cTy)
			callArgs = append(callArgs, fmt.Sprintf("_in_%d", i))
		} else {
			cTy := reg.cType(in.HostShape)
			fmt.Fprintf(&sb, "    %s _in_%d; memset(&_in_%d, 0, sizeof(_in_%d));\n", cTy, i, i, i)
			callArgs = append(callArgs, fmt.Sprintf("_in_%d", i))
		}
	}
	for i, out := range ck.Outputs {
		if out.IsBuf {
			cTy := reg.cType(out.ElemShape)
			nExpr := layDimCExpr(out.Dim, func(hv string) string { return hv })
			fmt.Fprintf(&sb, "    %s* _out_%d = (%s*)calloc((size_t)(%s), sizeof(%s));\n", cTy, i, cTy, nExpr, cTy)
			callArgs = append(callArgs, fmt.Sprintf("_out_%d", i))
		} else {
			cTy := reg.cType(out.HostShape)
			fmt.Fprintf(&sb, "    %s _out_%d; memset(&_out_%d, 0, sizeof(_out_%d));\n", cTy, i, i, i)
			callArgs = append(callArgs, fmt.Sprintf("&_out_%d", i))
		}
	}
	callArgs = append(callArgs, "&_flt")
	sb.WriteString("    uint32_t _flt = 0u;\n")
	fmt.Fprintf(&sb, "    %s(%s);\n", ck.FnName, strings.Join(callArgs, ", "))
	sb.WriteString("    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);\n")
	fmt.Fprintf(&sb, "    for (int it = 0; it < iters; it++) { %s(%s); }\n", ck.FnName, strings.Join(callArgs, ", "))
	sb.WriteString("    clock_gettime(CLOCK_MONOTONIC, &t1);\n")
	sb.WriteString("    double ms = ((t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) * 1e-6) / iters;\n")
	fmt.Fprintf(&sb, "    printf(\"%s C99: %%.4f ms/iter (fault=0x%%x)\\n\", ms, _flt);\n    return _flt != 0u ? 70 : 0;\n}\n", ck.FnName)
	return sb.String()
}

func buildLayStandaloneBenchMetal(mk *CompiledLayKernel, defaultDims []int, mslDefaultPath string) string {
	reg := newLayCTypeReg(TargetCEmu)
	for _, in := range mk.Inputs {
		if in.IsBuf {
			reg.cType(in.ElemShape)
		} else {
			reg.cType(in.HostShape)
		}
	}
	for _, out := range mk.Outputs {
		if out.IsBuf {
			reg.cType(out.ElemShape)
		} else {
			reg.cType(out.HostShape)
		}
	}
	var sb strings.Builder
	sb.WriteString("#import <QuartzCore/QuartzCore.h>\n")
	sb.WriteString(mk.HostDriver)
	fmt.Fprintf(&sb, "\nint main(int argc, char** argv) {\n    @autoreleasepool {\n        int iters = argc > 1 ? atoi(argv[1]) : 50;\n        if (iters <= 0) iters = 1;\n        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();\n        if (!dev) return 3;\n        NSError* err = nil;\n        NSString* mslSrc = [NSString stringWithContentsOfFile:@%q encoding:NSUTF8StringEncoding error:&err];\n        if (!mslSrc) return 4;\n", mslDefaultPath)
	sb.WriteString(metalSafeCompileOptionsObjC + "\n")
	sb.WriteString("        id<MTLLibrary> lib = [dev newLibraryWithSource:mslSrc options:opts error:&err];\n        if (!lib) return 5;\n")
	if len(mk.StageNames) == 0 {
		sb.WriteString("        id<MTLComputePipelineState> psos[1] = { nil };\n")
	} else {
		fmt.Fprintf(&sb, "        id<MTLComputePipelineState> psos[%d];\n", len(mk.StageNames))
		for i, sn := range mk.StageNames {
			fmt.Fprintf(&sb, "        psos[%d] = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@%q] error:&err];\n        if (!psos[%d]) return 6;\n", i, sn, i)
		}
	}
	sb.WriteString("        id<MTLCommandQueue> queue = [dev newCommandQueue];\n")
	callArgs := []string{"dev", "queue", "psos"}
	for i, dp := range mk.DimParams {
		dn := "dim_" + sanitizeABIIdent(dp)
		fmt.Fprintf(&sb, "        int32_t %s = argc > %d ? atoi(argv[%d]) : %d;\n", dn, 2+i, 2+i, defaultDims[i])
		callArgs = append(callArgs, dn)
	}
	for i, in := range mk.Inputs {
		if in.IsBuf {
			eSz, _ := LayElemLayout(in.ElemShape, TargetMetal)
			nExpr := layDimCExpr(in.Dim, func(hv string) string { return hv })
			fmt.Fprintf(&sb, "        id<MTLBuffer> _in_%d = [dev newBufferWithLength:(NSUInteger)(%s) * %du options:MTLResourceStorageModeShared];\n", i, nExpr, eSz)
			callArgs = append(callArgs, fmt.Sprintf("_in_%d", i))
		} else {
			cTy := reg.cType(in.HostShape)
			fmt.Fprintf(&sb, "        %s _in_%d; memset(&_in_%d, 0, sizeof(_in_%d));\n", cTy, i, i, i)
			callArgs = append(callArgs, fmt.Sprintf("_in_%d", i))
		}
	}
	for i, out := range mk.Outputs {
		if out.IsBuf {
			eSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
			nExpr := layDimCExpr(out.Dim, func(hv string) string { return hv })
			fmt.Fprintf(&sb, "        id<MTLBuffer> _out_%d = [dev newBufferWithLength:(NSUInteger)(%s) * %du options:MTLResourceStorageModeShared];\n", i, nExpr, eSz)
			callArgs = append(callArgs, fmt.Sprintf("_out_%d", i))
		} else {
			cTy := reg.cType(out.HostShape)
			fmt.Fprintf(&sb, "        %s _out_%d; memset(&_out_%d, 0, sizeof(_out_%d));\n", cTy, i, i, i)
			callArgs = append(callArgs, fmt.Sprintf("&_out_%d", i))
		}
	}
	callArgs = append(callArgs, "&_flt")
	sb.WriteString("        uint32_t _flt = 0u;\n")
	fmt.Fprintf(&sb, "        %s_metal_run(%s);\n", mk.FnName, strings.Join(callArgs, ", "))
	sb.WriteString("        double t0 = CACurrentMediaTime();\n")
	fmt.Fprintf(&sb, "        for (int it = 0; it < iters; it++) { %s_metal_run(%s); }\n", mk.FnName, strings.Join(callArgs, ", "))
	sb.WriteString("        double ms = (CACurrentMediaTime() - t0) * 1e3 / iters;\n")
	fmt.Fprintf(&sb, "        printf(\"%s Metal: %%.4f ms/iter (fault=0x%%x)\\n\", ms, _flt);\n        return _flt != 0u ? 70 : 0;\n    }\n}\n", mk.FnName)
	return sb.String()
}
