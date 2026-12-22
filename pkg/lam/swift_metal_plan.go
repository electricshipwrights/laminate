package lam

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// swiftHostField describes one aligned slot inside a kernel's GPU-resident `_args` (`<fn>_hs_t`) `MTLBuffer`.
type swiftHostField struct {
	Name   string
	MSLTyp string
	Offset int
	Size   int
}

type swiftScratchBuf struct {
	ID        string
	ElemBytes int
	Dim       LayDim
}

type swiftStageKind string

const (
	swiftStageHost1Thread      swiftStageKind = "host1"
	swiftStage1D               swiftStageKind = "1d"
	swiftStageInject2Pass      swiftStageKind = "inject2"
	swiftStageReduce2D         swiftStageKind = "reduce2d"
	swiftStageIfMuxBuf1D       swiftStageKind = "mux_buf1d"
	swiftStageLuSolve          swiftStageKind = "lu_solve"
	swiftStageLuFactor         swiftStageKind = "lu_factor"
	swiftStageLuSolveFactored  swiftStageKind = "lu_solve_factored"
	swiftStageKrylov           swiftStageKind = "krylov"
	swiftStageConverge         swiftStageKind = "converge"
	swiftStageScatterAdd       swiftStageKind = "scatter_add"
	swiftStageEvolve           swiftStageKind = "evolve"
	swiftStageEvolveBwd        swiftStageKind = "evolve_bwd"
)

type swiftConvSlot struct {
	IsBuf        bool
	ElemBytes    int
	Dim          LayDim
	InitBufID    string
	InBufID      string
	NextBufID    string
	OutBufID     string
	ValBytes     int
	InitValOff   int
	InValOff     int
	NextValOff   int
	OutValOff    int
	InitFltOff   int
	InFltOff     int
	NextFltOff   int
	OutFltOff    int
	EfltBytes    int
	InitEfltOff  int
	InEfltOff    int
	NextEfltOff  int
	OutEfltOff   int
}

type swiftHostPred struct {
	CondOff   int
	CondBytes int
	Negate    bool
}

type swiftStageDispatch struct {
	Kind       swiftStageKind
	PSOName    string
	PSO2Name   string   // used by `inject2` and `reduce2d`
	BufIDs     []string // physical `BufID`s bound sequentially starting at `[[buffer(0)]]` (or after `_args` for `host1`)
	OutBufIDs  []string // output physical `BufID`s bound right after `BufIDs`
	Dim        LayDim   // 1D / inject / LU / Krylov length
	InnerDim   LayDim   // `reduce2d` inner `P` dimension
	TGSize     int      // threadgroup width for `inject2` / `reduce2d` pass 1
	MaxGroups  int      // pass-2 threadgroup width (`maxGroups` for `inject2`, `maxSplitK` for `reduce2d`)
	StateBytes int      // partial accumulator element byte stride for `inject2` / `reduce2d`

	// Phase 2 solver fields:
	HostPreds        []swiftHostPred
	LuTranspose      bool
	KrylovIsBiCGSTAB bool
	KrylovIsF32      bool
	TolOff           int
	TolFltOff        int
	MaxItOff         int
	MaxItFltOff      int
	ResOff           int
	ResFltOff        int
	OpDispatches     []swiftStageDispatch
	PreDispatches    []swiftStageDispatch
	StepDispatches   []swiftStageDispatch
	ConvSlots        []swiftConvSlot

	// Phase 3 scatterAdd & evolve fields:
	ScatterDestBufID  string
	ScatterDestDim    LayDim
	ScatterK          int
	ScatterElemBytes  int
	ScatterLeaves     []layFloatLeaf
	EvolveStepsOff        int
	EvolveStepsFltOff     int
	EvolveCheckpoints     int
	EvolveAnchorBufIDs    []string
	EvolveBwdCotSlots     []swiftConvSlot
	EvolveBwdOuterSlots   []swiftConvSlot
	EvolveBwdOuterLeaves  [][]layFloatLeaf
	BwdStepDispatches     []swiftStageDispatch
}

type swiftKernelMetalPlan struct {
	FnName          string
	Plan            *LayKernelPlan
	HostStructName  string
	HostStructBytes int
	DimOffsets      map[string]int // `dp` -> byte offset of `int dim_<dp>` in `host_buf`
	ValOffsets      map[string]int // `hv` -> byte offset of `<hv>` in `host_buf` (-1 if 0-byte `ZeroCot`)
	ValBytes        map[string]int // `hv` -> byte size of `<hv>` in `host_buf`
	FltOffsets      map[string]int // `hv` -> byte offset of `uint <hv>_flt` in `host_buf`
	EfltOffsets     map[string]int // `hv` -> byte offset of `<hv>_eflt` in `host_buf` (-1 if scalar)
	EfltBytes       map[string]int // `hv` -> byte size of `<hv>_eflt` in `host_buf`
	OutBufByID      map[string]int // physical `BufID` -> index in `plan.Outputs`
	OutHostByIndex  map[int]string // index in `plan.Outputs` -> `HostVar` (for `!out.IsBuf`)
	ScratchBufs     []swiftScratchBuf
	Dispatches      []swiftStageDispatch
	StageNames      []string
	HasHostSync     bool // true when kernel contains Phase 2 host-synchronized solver stages
}

type swiftMetalModuleBuilder struct {
	mslReg        *layCTypeReg
	usesDF64      bool
	constDecls    []string
	seenConstDecl map[string]bool
	extraStructs  []string
	kernels       []string
	allStageNames []string
	psoIdxByName  map[string]int
}

func newSwiftMetalModuleBuilder() *swiftMetalModuleBuilder {
	return &swiftMetalModuleBuilder{
		mslReg:        newLayCTypeReg(TargetMetal),
		seenConstDecl: map[string]bool{},
		psoIdxByName:  map[string]int{},
	}
}

// hostFaultWordCount is the number of 32-bit words in `layCTypeReg.faultType(s)`.
func hostFaultWordCount(s Shape) int {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindPair:
		return 1 + hostFaultWordCount(*s.Left) + hostFaultWordCount(*s.Right)
	case KindShape:
		n := 1
		for _, sl := range s.SlotShapes {
			n += hostFaultWordCount(sl)
		}
		return n
	case KindArray:
		return 1 + s.ArrayLen*hostFaultWordCount(*s.Elem)
	}
	return 1
}

func (b *swiftMetalModuleBuilder) addConstDecls(decls []string) {
	for _, d := range decls {
		if !b.seenConstDecl[d] {
			b.seenConstDecl[d] = true
			b.constDecls = append(b.constDecls, d)
		}
	}
}

func (b *swiftMetalModuleBuilder) addKernel(name, code string) {
	b.psoIdxByName[name] = len(b.allStageNames)
	b.allStageNames = append(b.allStageNames, name)
	b.kernels = append(b.kernels, code)
}

func (b *swiftMetalModuleBuilder) finishMetalSource(c *ast.Corpus) string {
	var msl strings.Builder
	msl.WriteString(FormatProvenanceHeader(c))
	msl.WriteString("#include <metal_stdlib>\nusing namespace metal;\n")
	msl.WriteString(metalRuntimeHelpers)
	if b.usesDF64 {
		msl.WriteString(metalDF64Runtime)
	}
	msl.WriteString("\n")
	for _, td := range b.mslReg.decls {
		msl.WriteString(td + "\n\n")
	}
	for _, fd := range b.mslReg.faultDecls {
		msl.WriteString(fd + "\n\n")
	}
	for _, es := range b.extraStructs {
		msl.WriteString(es + "\n\n")
	}
	for _, cd := range b.constDecls {
		msl.WriteString(cd + "\n")
	}
	for _, ks := range b.kernels {
		msl.WriteString("\n" + ks + "\n")
	}
	return msl.String()
}

func emitZeroLenShift3DFaultLinesMetal(views []*LayBufView, hostPrefix string, faultAtomicPtr string) []string {
	var lines []string
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewShift3D:
			dh := hostPrefix + v.DimsHostVar
			dl := hostPrefix + v.DeltaHostVar
			lines = append(lines, fmt.Sprintf("if ((%s_flt | %s_flt) != 0u) { atomic_fetch_or_explicit(%s, (%s_flt | %s_flt), memory_order_relaxed); }",
				dh, dl, faultAtomicPtr, dh, dl))
			lines = append(lines, fmt.Sprintf(
				"if ((%s).f0 < 0 || (%s).f1.f0 < 0 || (%s).f1.f1 < 0 || ((%s).f0 != 0 && (%s).f1.f0 != 0 && (%s).f1.f1 != 0)) { atomic_fetch_or_explicit(%s, LAM_FAULT_OOB, memory_order_relaxed); }",
				dh, dh, dh, dh, dh, dh, faultAtomicPtr,
			))
			walk(v.Base)
		case LayViewZip:
			walk(v.Left)
			walk(v.Right)
		case LayViewMap, LayViewGrid2DRow, LayViewGrid2DCol:
			walk(v.Base)
		}
	}
	for _, vw := range views {
		walk(vw)
	}
	return lines
}

func emitActiveLenShift3DFaultLinesMetal(views []*LayBufView, lenExpr string, hostPrefix string, faultAtomicPtr string) []string {
	var lines []string
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewShift3D:
			dh := hostPrefix + v.DimsHostVar
			dl := hostPrefix + v.DeltaHostVar
			lines = append(lines, fmt.Sprintf("if ((%s_flt | %s_flt) != 0u) { atomic_fetch_or_explicit(%s, (%s_flt | %s_flt), memory_order_relaxed); }",
				dh, dl, faultAtomicPtr, dh, dl))
			lines = append(lines, fmt.Sprintf(
				"if ((%s).f0 <= 0 || (%s).f1.f0 <= 0 || (%s).f1.f1 <= 0 || (long)(%s).f0 * (long)(%s).f1.f0 > (long)(%s) || (long)(%s).f0 * (long)(%s).f1.f0 * (long)(%s).f1.f1 != (long)(%s)) { atomic_fetch_or_explicit(%s, LAM_FAULT_OOB, memory_order_relaxed); }",
				dh, dh, dh, dh, dh, lenExpr, dh, dh, dh, lenExpr, faultAtomicPtr,
			))
			walk(v.Base)
		case LayViewZip:
			walk(v.Left)
			walk(v.Right)
		case LayViewMap, LayViewGrid2DRow, LayViewGrid2DCol:
			walk(v.Base)
		}
	}
	for _, vw := range views {
		walk(vw)
	}
	return lines
}

func andMetalPred(a, b string) string {
	if a == "" {
		return b
	}
	if b == "" {
		return a
	}
	return "(" + a + " && " + b + ")"
}

func (b *swiftMetalModuleBuilder) compileKernelPlan(plan *LayKernelPlan, fnName string) (*swiftKernelMetalPlan, error) {
	// 1. Register all value types referenced by `plan` in `b.mslReg`:
	for _, in := range plan.Inputs {
		if in.IsBuf {
			b.mslReg.cType(in.ElemShape)
		} else {
			b.mslReg.cType(in.HostShape)
		}
	}
	for _, out := range plan.Outputs {
		if out.IsBuf {
			b.mslReg.cType(out.ElemShape)
		} else {
			b.mslReg.cType(out.HostShape)
		}
	}
	for _, bid := range plan.BufOrder {
		meta := plan.Bufs[bid]
		if sz, _ := LayElemLayout(meta.ElemShape, TargetMetal); sz > 0 {
			b.mslReg.cType(meta.ElemShape)
		}
	}
	var hostVarKeys []string
	for hv := range plan.HostShapes {
		hostVarKeys = append(hostVarKeys, hv)
	}
	sort.Strings(hostVarKeys)
	for _, hv := range hostVarKeys {
		shC := DefaultConcreteShape(plan.HostShapes[hv])
		if sz, _ := LayElemLayout(shC, TargetMetal); sz > 0 {
			b.mslReg.cType(shC)
		}
	}

	// 2. Build deterministic GPU-resident host-state struct `<fnName>_hs_t` with explicit byte padding:
	hsName := fnName + "_hs_t"
	dimOffsets := map[string]int{}
	valOffsets := map[string]int{}
	valBytes := map[string]int{}
	fltOffsets := map[string]int{}
	efltOffsets := map[string]int{}
	efltBytes := map[string]int{}
	var hsLines []string
	curOff := 0
	maxAlign := 4
	padSeq := 0
	appendAligned := func(decl string, sz, al int) int {
		if al < 1 {
			al = 1
		}
		if al > maxAlign {
			maxAlign = al
		}
		aligned := alignUpInt(curOff, al)
		if aligned > curOff {
			padSeq++
			hsLines = append(hsLines, fmt.Sprintf("    uchar _pad_%d[%d];", padSeq, aligned-curOff))
			curOff = aligned
		}
		off := curOff
		hsLines = append(hsLines, "    "+decl)
		curOff += sz
		return off
	}
	for _, dp := range plan.DimParams {
		dn := "dim_" + sanitizeABIIdent(dp)
		dimOffsets[dp] = appendAligned(fmt.Sprintf("int %s;", dn), 4, 4)
	}
	for _, hv := range hostVarKeys {
		shC := DefaultConcreteShape(plan.HostShapes[hv])
		sz, al := LayElemLayout(shC, TargetMetal)
		if sz > 0 {
			cTy := b.mslReg.cType(shC)
			valOffsets[hv] = appendAligned(fmt.Sprintf("%s %s;", cTy, hv), sz, al)
			valBytes[hv] = sz
		} else {
			valOffsets[hv] = -1
			valBytes[hv] = 0
		}
		fltOffsets[hv] = appendAligned(fmt.Sprintf("uint %s_flt;", hv), 4, 4)
		if isCompositeHostFaultShape(shC) {
			// Per-leaf fault words, matching the C and Metal backends: reading one leaf must not raise another leaf's fault.
			efSz := 4 * hostFaultWordCount(shC)
			efltOffsets[hv] = appendAligned(fmt.Sprintf("%s %s_eflt;", b.mslReg.faultType(shC), hv), efSz, 4)
			efltBytes[hv] = efSz
		} else {
			efltOffsets[hv] = -1
			efltBytes[hv] = 0
		}
	}
	if curOff == 0 {
		appendAligned("uint _dummy;", 4, 4)
	}
	totalHSBytes := alignUpInt(curOff, maxAlign)
	if totalHSBytes > curOff {
		padSeq++
		hsLines = append(hsLines, fmt.Sprintf("    uchar _pad_%d[%d];", padSeq, totalHSBytes-curOff))
	}
	hsDecl := fmt.Sprintf("typedef struct {\n%s\n} %s;\nstatic_assert(sizeof(%s) == %du, \"ABI layout mismatch for %s\");",
		strings.Join(hsLines, "\n"), hsName, hsName, totalHSBytes, hsName)
	b.extraStructs = append(b.extraStructs, hsDecl)

	// 3. Map outputs & track fixed vs scratch GPU buffers:
	outBufByID := map[string]int{}
	outHostByIndex := map[int]string{}
	fixedBuf := map[string]bool{}
	for _, in := range plan.Inputs {
		if in.IsBuf {
			fixedBuf[in.Name] = true
		}
	}
	outIdx := 0
	var mapResultOutputs func(v LayVal)
	mapResultOutputs = func(v LayVal) {
		switch v.Kind {
		case LayValHost:
			if sz, _ := LayElemLayout(v.HostShape, TargetMetal); sz > 0 {
				outHostByIndex[outIdx] = v.HostVar
				outIdx++
			}
		case LayValBuf:
			if sz, _ := LayElemLayout(v.View.ElemShape, TargetMetal); sz > 0 {
				outBufByID[v.View.BufID] = outIdx
				fixedBuf[v.View.BufID] = true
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

	declaredScratch := map[string]bool{}
	var scratchBufs []swiftScratchBuf
	ensureScratch := func(bufID string, elemShape Shape, dim LayDim) {
		if fixedBuf[bufID] || declaredScratch[bufID] {
			return
		}
		sz, _ := LayElemLayout(elemShape, TargetMetal)
		if sz == 0 {
			return
		}
		declaredScratch[bufID] = true
		scratchBufs = append(scratchBufs, swiftScratchBuf{
			ID:        bufID,
			ElemBytes: sz,
			Dim:       dim,
		})
	}

	var dispatches []swiftStageDispatch
	var localStages []string
	hasHostSync := false
	addLocalStage := func(name, code string) {
		localStages = append(localStages, name)
		b.addKernel(name, code)
	}

	mslHostExpr := func(hv string) string { return "_args." + hv }
	mslDimExpr := func(d LayDim) string {
		if d.HostVar != "" {
			return "_args." + d.HostVar
		}
		if d.Concrete > 0 {
			return strconv.Itoa(d.Concrete)
		}
		parts := make([]string, len(d.Atoms))
		for i, a := range d.Atoms {
			if _, err := strconv.Atoi(a); err == nil {
				parts[i] = a
			} else {
				parts[i] = "_args.dim_" + sanitizeABIIdent(a)
			}
		}
		if len(parts) == 1 {
			return parts[0]
		}
		return "(" + strings.Join(parts, " * ") + ")"
	}

	stageCounter := 0

	// If any `DimParams` appear in `plan.DimHostVars`, emit a tiny 1-thread init stage copying `_args.dim_<dp>` into `_args.<hv>`:
	if len(plan.DimHostVars) > 0 {
		stageCounter++
		kName := fmt.Sprintf("%s_dinit_%d", fnName, stageCounter)
		var ks strings.Builder
		fmt.Fprintf(&ks, "kernel void %s(\n    device %s& _args [[buffer(0)]],\n    device atomic_uint* fault_bits [[buffer(1)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", kName, hsName)
		ks.WriteString("    (void)fault_bits;\n    if (gid >= 1u) return;\n")
		for _, dp := range plan.DimParams {
			if hv, ok := plan.DimHostVars[dp]; ok {
				fmt.Fprintf(&ks, "    _args.%s = _args.dim_%s;\n    _args.%s_flt = 0u;\n", hv, sanitizeABIIdent(dp), hv)
			}
		}
		ks.WriteString("}")
		addLocalStage(kName, ks.String())
		dispatches = append(dispatches, swiftStageDispatch{
			Kind:    swiftStageHost1Thread,
			PSOName: kName,
		})
	}

	var emitStmts func(stmts []LayStmt, pred string, hostPreds []swiftHostPred) error
	emitStmts = func(stmts []LayStmt, pred string, hostPreds []swiftHostPred) error {
		for idx := 0; idx < len(stmts); idx++ {
			st := stmts[idx]
			switch st.Kind {
			case LayStmtHost:
				// Fuse contiguous runs of `LayStmtHost` statements into a single 1-thread Metal kernel
				// so sequences of host SSA bindings (constants, tuple packs, scalar arithmetic) pay at most 1 PSO/dispatch!
				endIdx := idx + 1
				for endIdx < len(stmts) && stmts[endIdx].Kind == LayStmtHost {
					endIdx++
				}
				stageCounter++
				kName := fmt.Sprintf("%s_host_%d", fnName, stageCounter)
				var capBufIDs []string
				seenCap := map[string]bool{}
				var blockSnippets []string

				for hIdx := idx; hIdx < endIdx; hIdx++ {
					hst := stmts[hIdx]
					peNames := append([]string(nil), hst.HostInVars...)
					peShapes := make([]Shape, len(hst.HostInShapes))
					for i, s := range hst.HostInShapes {
						peShapes[i] = DefaultConcreteShape(s)
					}
					for _, bc := range hst.HostBufCaps {
						peNames = append(peNames, bc.VarName)
						if bc.Dim.Concrete > 0 {
							peShapes = append(peShapes, ArrayShape(bc.Dim.Concrete, bc.ElemShape))
						} else {
							peShapes = append(peShapes, SymbolicArrayShape(bc.Dim.Display(), bc.ElemShape))
						}
					}
					outConcrete := DefaultConcreteShape(hst.OutHostShape)
					peRes, err := PartialEvalBody(plan.Corpus, ast.Body{Result: hst.HostExpr}, false, Shape{}, peNames, peShapes, PEOptions{
						HoistInlineConstArrays:   true,
						ReturnShape:              &outConcrete,
						ForbidRuntimeBufferLoops: true,
					})
					if err != nil {
						return err
					}
					comp := newCompiler(peRes.Corpus, TargetMetal)
					comp.fnName = fmt.Sprintf("%s_sub%d", kName, hIdx-idx)
					comp.knownConsts = peRes.KnownConsts
					env := &symEnv{vars: make(map[string]SymVal)}
					for i, hv := range hst.HostInVars {
						env.vars[hv] = readHostVarSym(comp, "_args."+hv, "_args."+hv+"_flt", "_args."+hv+"_eflt", peShapes[i])
					}
					for _, bc := range hst.HostBufCaps {
						bLen := mslDimExpr(bc.Dim)
						elSh := bc.ElemShape
						bID := bc.BufID
						if sz, _ := LayElemLayout(elSh, TargetMetal); sz > 0 && !seenCap[bID] {
							seenCap[bID] = true
							capBufIDs = append(capBufIDs, bID)
						}
						env.vars[bc.VarName] = SymVal{
							Kind:  KindArray,
							Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
							Arr: &SymArray{
								LenExpr:   bLen,
								ElemShape: elSh,
								ElemAt: func(cc *compiler, ix string) (SymVal, error) {
									return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bID, ix), bLen, elSh), nil
								},
							},
						}
					}
					resSym, err := comp.evalBody(peRes.Body, env)
					if err != nil {
						return err
					}
					ov := "_args." + hst.OutHostVar
					if err := writeHostVarSym(comp, ov, ov+"_flt", ov+"_eflt", resSym, outConcrete); err != nil {
						return err
					}
					if comp.usesDF64 || comp.hasHoistedDF64 {
						b.usesDF64 = true
					}
					b.addConstDecls(comp.fileConstDecls)

					var subSB strings.Builder
					subSB.WriteString("    {\n")
					for _, cl := range comp.constLines {
						subSB.WriteString("        " + strings.TrimSpace(cl) + "\n")
					}
					for _, ln := range comp.lines {
						subSB.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
					}
					subSB.WriteString("    }")
					blockSnippets = append(blockSnippets, subSB.String())
				}

				var ks strings.Builder
				fmt.Fprintf(&ks, "kernel void %s(\n    device %s& _args [[buffer(0)]],\n", kName, hsName)
				bufIdx := 1
				for _, bID := range capBufIDs {
					meta := plan.Bufs[bID]
					fmt.Fprintf(&ks, "    device const %s* %s [[buffer(%d)]],\n", b.mslReg.cType(meta.ElemShape), bID, bufIdx)
					bufIdx++
				}
				fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", bufIdx)
				ks.WriteString("    (void)fault_bits;\n    if (gid >= 1u) return;\n")
				if pred != "" {
					fmt.Fprintf(&ks, "    if (!(%s)) return;\n", pred)
				}
				for _, snip := range blockSnippets {
					ks.WriteString(snip + "\n")
				}
				ks.WriteString("}")
				addLocalStage(kName, ks.String())
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:    swiftStageHost1Thread,
					PSOName: kName,
					BufIDs:  capBufIDs,
				})
				idx = endIdx - 1

			case LayStmtMatView, LayStmtCollect:
				ensureScratch(st.OutBufID, st.OutElemShape, st.OutDim)
				stageCounter++
				kName := fmt.Sprintf("%s_s%d", fnName, stageCounter)
				views := st.Views
				if st.Kind == LayStmtMatView {
					views = []*LayBufView{st.SrcView}
				}
				comp := newCompiler(plan.Corpus, TargetMetal)
				var peRes *PEResult
				var err error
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
						return err
					}
					comp = newCompiler(peRes.Corpus, TargetMetal)
					comp.knownConsts = peRes.KnownConsts
				}
				comp.fnName = kName
				physBufs := collectViewPhysBufs(views, st.BufCaps)
				var resSym SymVal
				if st.Kind == LayStmtMatView {
					resSym, err = readLayViewElemSym(comp, b.mslReg, st.SrcView, "((int)gid)", "_stage_n", mslHostExpr)
					if err != nil {
						return err
					}
				} else {
					env := &symEnv{vars: make(map[string]SymVal)}
					for i, bp := range st.BlockPars {
						vs, vErr := readLayViewElemSym(comp, b.mslReg, views[i], "((int)gid)", "_stage_n", mslHostExpr)
						if vErr != nil {
							return vErr
						}
						env.vars[bp] = vs
					}
					for i, hc := range st.HostCaps {
						env.vars[layHostCapParam(hc)] = readHostVarSym(comp, "_args."+hc, "_args."+hc+"_flt", "_args."+hc+"_eflt", st.HostCapShapes[i])
					}
					for _, bc := range st.BufCaps {
						bLen := mslDimExpr(bc.Dim)
						elSh := bc.ElemShape
						bID := bc.BufID
						env.vars[bc.VarName] = SymVal{
							Kind:  KindArray,
							Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
							Arr: &SymArray{
								LenExpr:   bLen,
								ElemShape: elSh,
								ElemAt: func(cc *compiler, idx string) (SymVal, error) {
									return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bID, idx), bLen, elSh), nil
								},
							},
						}
					}
					resSym, err = comp.evalBody(peRes.Body, env)
					if err != nil {
						return err
					}
				}
				var faults []string
				outSz, _ := LayElemLayout(st.OutElemShape, TargetMetal)
				if outSz > 0 {
					if err := writeSymToTypedLVal(comp, "out_buf[gid]", resSym, st.OutElemShape, &faults); err != nil {
						return err
					}
				} else if resSym.FaultExpr != "" {
					faults = append(faults, resSym.FaultExpr)
				}
				comp.emitThreadFaultCommit(faults, physBufs...)
				if comp.usesDF64 || comp.hasHoistedDF64 {
					b.usesDF64 = true
				}
				b.addConstDecls(comp.fileConstDecls)

				var ks strings.Builder
				fmt.Fprintf(&ks, "kernel void %s(\n", kName)
				bufIdx := 0
				var nonEmptyPhys []string
				for _, bid := range physBufs {
					meta := plan.Bufs[bid]
					if sz, _ := LayElemLayout(meta.ElemShape, TargetMetal); sz > 0 {
						fmt.Fprintf(&ks, "    device const %s* %s [[buffer(%d)]],\n", b.mslReg.cType(meta.ElemShape), bid, bufIdx)
						nonEmptyPhys = append(nonEmptyPhys, bid)
						bufIdx++
					}
				}
				var outBufIDs []string
				if outSz > 0 {
					fmt.Fprintf(&ks, "    device %s* out_buf [[buffer(%d)]],\n", b.mslReg.cType(st.OutElemShape), bufIdx)
					outBufIDs = append(outBufIDs, st.OutBufID)
					bufIdx++
				}
				fmt.Fprintf(&ks, "    device const %s& _args [[buffer(%d)]],\n", hsName, bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    constant int& _stage_n [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", bufIdx)
				if pred != "" {
					fmt.Fprintf(&ks, "    if (!(%s)) return;\n", pred)
				}
				ks.WriteString("    if (_stage_n < 0) { if (gid == 0u) atomic_fetch_or_explicit(fault_bits, LAM_FAULT_OOB, memory_order_relaxed); return; }\n")
				ks.WriteString("    if (_stage_n == 0) {\n        if (gid == 0u) {\n")
				for _, zl := range emitZeroLenShift3DFaultLinesMetal(views, "_args.", "fault_bits") {
					ks.WriteString("            " + zl + "\n")
				}
				ks.WriteString("        }\n        return;\n    }\n")
				ks.WriteString("    if ((int)gid >= _stage_n) return;\n")
				for _, cl := range comp.constLines {
					ks.WriteString(cl + "\n")
				}
				for _, ln := range comp.lines {
					ks.WriteString(ln + "\n")
				}
				ks.WriteString("}")
				addLocalStage(kName, ks.String())
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:      swiftStage1D,
					PSOName:   kName,
					BufIDs:    nonEmptyPhys,
					OutBufIDs: outBufIDs,
					Dim:       st.OutDim,
				})

			case LayStmtUnzip:
				for j, bid := range st.UnzipBufIDs {
					ensureScratch(bid, st.UnzipElemShapes[j], st.OutDim)
				}
				stageCounter++
				kName := fmt.Sprintf("%s_unz%d", fnName, stageCounter)
				comp := newCompiler(plan.Corpus, TargetMetal)
				comp.fnName = kName
				views := []*LayBufView{st.SrcView}
				physBufs := collectViewPhysBufs(views, nil)
				elSym, err := readLayViewElemSym(comp, b.mslReg, st.SrcView, "((int)gid)", "_stage_n", mslHostExpr)
				if err != nil {
					return err
				}
				k := len(st.UnzipBufIDs)
				parts := unpackSymTupleSlots(elSym, k)
				var faults []string
				if elSym.FaultExpr != "" {
					faults = append(faults, elSym.FaultExpr)
				}
				for j := 0; j < k; j++ {
					outSz, _ := LayElemLayout(st.UnzipElemShapes[j], TargetMetal)
					if outSz > 0 {
						if err := writeSymToTypedLVal(comp, fmt.Sprintf("out_%d[gid]", j), parts[j], st.UnzipElemShapes[j], &faults); err != nil {
							return err
						}
					} else if parts[j].FaultExpr != "" {
						faults = append(faults, parts[j].FaultExpr)
					}
				}
				comp.emitThreadFaultCommit(faults, physBufs...)
				if comp.usesDF64 || comp.hasHoistedDF64 {
					b.usesDF64 = true
				}
				b.addConstDecls(comp.fileConstDecls)

				var ks strings.Builder
				fmt.Fprintf(&ks, "kernel void %s(\n", kName)
				bufIdx := 0
				var nonEmptyPhys []string
				for _, bid := range physBufs {
					meta := plan.Bufs[bid]
					if sz, _ := LayElemLayout(meta.ElemShape, TargetMetal); sz > 0 {
						fmt.Fprintf(&ks, "    device const %s* %s [[buffer(%d)]],\n", b.mslReg.cType(meta.ElemShape), bid, bufIdx)
						nonEmptyPhys = append(nonEmptyPhys, bid)
						bufIdx++
					}
				}
				var outBufIDs []string
				for j, bid := range st.UnzipBufIDs {
					if sz, _ := LayElemLayout(st.UnzipElemShapes[j], TargetMetal); sz > 0 {
						fmt.Fprintf(&ks, "    device %s* out_%d [[buffer(%d)]],\n", b.mslReg.cType(st.UnzipElemShapes[j]), j, bufIdx)
						outBufIDs = append(outBufIDs, bid)
						bufIdx++
					}
				}
				fmt.Fprintf(&ks, "    device const %s& _args [[buffer(%d)]],\n", hsName, bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    constant int& _stage_n [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", bufIdx)
				if pred != "" {
					fmt.Fprintf(&ks, "    if (!(%s)) return;\n", pred)
				}
				ks.WriteString("    if (_stage_n < 0) { if (gid == 0u) atomic_fetch_or_explicit(fault_bits, LAM_FAULT_OOB, memory_order_relaxed); return; }\n")
				ks.WriteString("    if (_stage_n == 0) {\n        if (gid == 0u) {\n")
				for _, zl := range emitZeroLenShift3DFaultLinesMetal(views, "_args.", "fault_bits") {
					ks.WriteString("            " + zl + "\n")
				}
				ks.WriteString("        }\n        return;\n    }\n")
				ks.WriteString("    if ((int)gid >= _stage_n) return;\n")
				for _, cl := range comp.constLines {
					ks.WriteString(cl + "\n")
				}
				for _, ln := range comp.lines {
					ks.WriteString(ln + "\n")
				}
				ks.WriteString("}")
				addLocalStage(kName, ks.String())
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:      swiftStage1D,
					PSOName:   kName,
					BufIDs:    nonEmptyPhys,
					OutBufIDs: outBufIDs,
					Dim:       st.OutDim,
				})

			case LayStmtInject:
				stageCounter++
				kBase := fmt.Sprintf("%s_inj%d", fnName, stageCounter)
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
					return err
				}
				stateTy, combineFn, stateDecl, stateDF64 := emitFoldStateStructAndCombiner(fp, TargetMetal, kBase)
				if stateDF64 {
					b.usesDF64 = true
				}
				physBufs := collectViewPhysBufs(st.Views, st.BufCaps)
				tgSize, maxGroups := LayFoldTreeDims(fp)

				comp := newCompiler(peRes.Corpus, TargetMetal)
				comp.fnName = kBase + "_p1"
				comp.knownConsts = peRes.KnownConsts
				elSym, err := readLayViewElemSym(comp, b.mslReg, view, "_i", "_ rargs.x", mslHostExpr)
				_ = elSym
				// Re-instantiate with clean `_rargs.x` (`_n`) expression:
				comp = newCompiler(peRes.Corpus, TargetMetal)
				comp.fnName = kBase + "_p1"
				comp.knownConsts = peRes.KnownConsts
				elSym, err = readLayViewElemSym(comp, b.mslReg, view, "_i", "_rargs.x", mslHostExpr)
				if err != nil {
					return err
				}
				env := &symEnv{vars: map[string]SymVal{fp.ElemParam: elSym}}
				for i, hc := range st.HostCaps {
					env.vars[layHostCapParam(hc)] = readHostVarSym(comp, "_args."+hc, "_args."+hc+"_flt", "_args."+hc+"_eflt", st.HostCapShapes[i])
				}
				for _, bc := range st.BufCaps {
					bLen := mslDimExpr(bc.Dim)
					elSh := bc.ElemShape
					bID := bc.BufID
					env.vars[bc.VarName] = SymVal{
						Kind:  KindArray,
						Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
						Arr: &SymArray{
							LenExpr:   bLen,
							ElemShape: elSh,
							ElemAt: func(cc *compiler, idx string) (SymVal, error) {
								return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bID, idx), bLen, elSh), nil
							},
						},
					}
				}
				mapRes, err := comp.evalBody(peRes.Body, env)
				if err != nil {
					return err
				}
				mapRes, err = comp.coerceSymToShape(mapRes, fp.MapOutShape)
				if err != nil {
					return err
				}
				slots := unpackSymTupleSlots(mapRes, len(fp.MapSlotShapes))
				var elemFaults []string
				if elSym.FaultExpr != "" {
					elemFaults = append(elemFaults, elSym.FaultExpr)
				}
				if mapRes.FaultExpr != "" {
					elemFaults = append(elemFaults, mapRes.FaultExpr)
				}
				comp.emit("%s _el = {};", stateTy)
				for k, r := range fp.Rules {
					if r.LeafKind == KindZeroCot || r.Op == LayFoldNoop {
						continue
					}
					sv := comp.ensureScalarBound(slots[r.MapSlot])
					if sv.FaultExpr != "" {
						elemFaults = append(elemFaults, sv.FaultExpr)
					}
					if r.LeafKind == KindFloat {
						elemFaults = append(elemFaults, fmt.Sprintf("(lam_isfinite_f32(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
						comp.emit("_el.v%d = %s;", k, sv.Expr)
					} else if r.LeafKind == KindFloat64 {
						b.usesDF64 = true
						elemFaults = append(elemFaults, fmt.Sprintf("(df64_isfinite(%s) ? 0u : LAM_FAULT_NONFINITE)", sv.Expr))
						comp.emit("_el.v%d = %s;", k, sv.Expr)
					} else if r.LeafKind == KindBool {
						comp.emit("_el.v%d = (%s) ? 1u : 0u;", k, sv.Expr)
					} else {
						comp.emit("_el.v%d = %s;", k, sv.Expr)
					}
					if (r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin) && r.HasFilter {
						fv := comp.ensureScalarBound(slots[r.FilterSlot])
						if fv.FaultExpr != "" {
							elemFaults = append(elemFaults, fv.FaultExpr)
						}
						comp.emit("_el.ok%d = (%s) ? 1u : 0u;", k, fv.Expr)
					} else {
						comp.emit("_el.ok%d = 1u;", k)
					}
					if r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin {
						comp.emit("_el.idx%d = _i;", k)
					}
				}
				if efExpr := comp.orFaultExprs(elemFaults...); efExpr != "" {
					comp.emit("_tf |= %s;", efExpr)
				}
				if comp.usesDF64 || comp.hasHoistedDF64 {
					b.usesDF64 = true
				}
				b.addConstDecls(comp.fileConstDecls)

				// Pass 2 root combine + store directly into `_args.<OutHostVar>` and `_args.<OutHostVar>_flt`:
				outSz, _ := LayElemLayout(st.AccShape, TargetMetal)
				compP2 := newCompiler(plan.Corpus, TargetMetal)
				var initScalars []SymVal
				if outSz > 0 {
					initSym := readTypedLValToSym(compP2, "_args."+st.InitHostVar, st.AccShape)
					if err := flattenSymScalars(compP2, initSym, st.AccShape, &initScalars); err != nil {
						return err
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
					compP2.emit("%s _final_st = (_rargs.x > 0 && part_act[0] != 0u) ? %s(_init_st, part_acc[0]) : _init_st;", stateTy, combineFn)
				} else {
					compP2.emit("%s _final_st = (_rargs.x > 0 && _tg_act[0] != 0u) ? %s(_init_st, _tg_acc[0]) : _init_st;", stateTy, combineFn)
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
				p2Faults = append(p2Faults, fmt.Sprintf("_args.%s_flt", st.InitHostVar))
				if outSz > 0 {
					if err := writeSymToTypedLVal(compP2, "_args."+st.OutHostVar, finalSym, st.AccShape, &p2Faults); err != nil {
						return err
					}
				}
				p2Flt := compP2.orFaultExprs(p2Faults...)
				if p2Flt == "" {
					p2Flt = "0u"
				}
				compP2.emit("uint _out_f = %s | atomic_load_explicit(fault_bits, memory_order_relaxed);", p2Flt)
				compP2.emit("_args.%s_flt = _out_f;", st.OutHostVar)
				if isCompositeHostFaultShape(st.AccShape) {
					compP2.emit("_args.%s_eflt.top = _out_f;", st.OutHostVar)
				}
				compP2.emit("if (_out_f != 0u) atomic_fetch_or_explicit(fault_bits, _out_f, memory_order_relaxed);")
				if compP2.usesDF64 {
					b.usesDF64 = true
				}

				// Emit `_p1` (`int2 _rargs` = `(n, ng)`):
				p1Name := kBase + "_p1"
				p2Name := kBase + "_p2"
				var p1 strings.Builder
				p1.WriteString(stateDecl + "\n\n")
				fmt.Fprintf(&p1, "kernel void %s(\n", p1Name)
				bufIdx := 0
				var nonEmptyPhys []string
				for _, bid := range physBufs {
					meta := plan.Bufs[bid]
					if sz, _ := LayElemLayout(meta.ElemShape, TargetMetal); sz > 0 {
						fmt.Fprintf(&p1, "    device const %s* %s [[buffer(%d)]],\n", b.mslReg.cType(meta.ElemShape), bid, bufIdx)
						nonEmptyPhys = append(nonEmptyPhys, bid)
						bufIdx++
					}
				}
				fmt.Fprintf(&p1, "    device %s* part_acc [[buffer(%d)]],\n", stateTy, bufIdx)
				bufIdx++
				fmt.Fprintf(&p1, "    device uchar* part_act [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&p1, "    device const %s& _args [[buffer(%d)]],\n", hsName, bufIdx)
				bufIdx++
				fmt.Fprintf(&p1, "    constant int2& _rargs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&p1, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", bufIdx)
				p1.WriteString("    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
				if pred != "" {
					fmt.Fprintf(&p1, "    if (!(%s)) return;\n", pred)
				}
				p1.WriteString("    if (_rargs.x <= 0) { if (gid_g == 0u && tid == 0u) part_act[0] = 0u; return; }\n")
				if tgSize > 1 {
					fmt.Fprintf(&p1, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, tgSize, tgSize)
				}
				for _, cl := range comp.constLines {
					p1.WriteString(cl + "\n")
				}
				fmt.Fprintf(&p1, "    int _gIdx = (int)(gid_g * %du + tid);\n", tgSize)
				fmt.Fprintf(&p1, "    int _stride = _rargs.y * %d;\n", tgSize)
				fmt.Fprintf(&p1, "    %s _cur = {};\n    uchar _has = 0u;\n    uint _tf = 0u;\n", stateTy)
				p1.WriteString("    for (int _i = _gIdx; _i < _rargs.x; _i += _stride) {\n")
				for _, ln := range comp.lines {
					p1.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
				}
				fmt.Fprintf(&p1, "        if (_has == 0u) { _cur = _el; _has = 1u; } else { _cur = %s(_cur, _el); }\n", combineFn)
				p1.WriteString("    }\n")
				p1.WriteString("    if (_tf != 0u) { atomic_fetch_or_explicit(fault_bits, _tf, memory_order_relaxed); }\n")
				if tgSize == 1 {
					p1.WriteString("    if (tid == 0u) { part_acc[gid_g] = _cur; part_act[gid_g] = _has; }\n}")
				} else {
					p1.WriteString("    _tg_acc[tid] = _cur;\n    _tg_act[tid] = _has;\n")
					p1.WriteString("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
					fmt.Fprintf(&p1, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", tgSize/2)
					p1.WriteString("        if (tid < _half) {\n")
					fmt.Fprintf(&p1, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", combineFn)
					p1.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
					p1.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
					p1.WriteString("    if (tid == 0u) { part_acc[gid_g] = _tg_acc[0]; part_act[gid_g] = _tg_act[0]; }\n}")
				}

				var p2 strings.Builder
				fmt.Fprintf(&p2, "kernel void %s(\n", p2Name)
				fmt.Fprintf(&p2, "    device const %s* part_acc [[buffer(0)]],\n", stateTy)
				p2.WriteString("    device const uchar* part_act [[buffer(1)]],\n")
				fmt.Fprintf(&p2, "    device %s& _args [[buffer(2)]],\n", hsName)
				p2.WriteString("    constant int2& _rargs [[buffer(3)]],\n")
				p2.WriteString("    device atomic_uint* fault_bits [[buffer(4)]],\n    uint tid [[thread_position_in_threadgroup]]\n) {\n")
				if pred != "" {
					fmt.Fprintf(&p2, "    if (!(%s)) return;\n", pred)
				}
				p2.WriteString("    if (_rargs.x < 0) {\n        if (tid == 0u) { _args." + st.OutHostVar + "_flt = LAM_FAULT_OOB; atomic_fetch_or_explicit(fault_bits, LAM_FAULT_OOB, memory_order_relaxed); }\n        return;\n    }\n")
				if maxGroups > 1 {
					fmt.Fprintf(&p2, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, maxGroups, maxGroups)
					p2.WriteString("    if (_rargs.x > 0 && (int)tid < _rargs.y) { _tg_acc[tid] = part_acc[tid]; _tg_act[tid] = part_act[tid]; } else { _tg_act[tid] = 0u; }\n")
					p2.WriteString("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
					fmt.Fprintf(&p2, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", maxGroups/2)
					p2.WriteString("        if (tid < _half) {\n")
					fmt.Fprintf(&p2, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", combineFn)
					p2.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
					p2.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
				}
				p2.WriteString("    if (tid == 0u) {\n")
				p2.WriteString("        if (_rargs.x == 0) {\n")
				for _, zl := range emitZeroLenShift3DFaultLinesMetal([]*LayBufView{view}, "_args.", "fault_bits") {
					p2.WriteString("            " + zl + "\n")
				}
				p2.WriteString("        }\n")
				for _, cl := range compP2.constLines {
					p2.WriteString("        " + strings.TrimSpace(cl) + "\n")
				}
				for _, ln := range compP2.lines {
					p2.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
				}
				p2.WriteString("    }\n}")

				addLocalStage(p1Name, p1.String())
				addLocalStage(p2Name, p2.String())
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:       swiftStageInject2Pass,
					PSOName:    p1Name,
					PSO2Name:   p2Name,
					BufIDs:     nonEmptyPhys,
					Dim:        view.Dim,
					TGSize:     tgSize,
					MaxGroups:  maxGroups,
					StateBytes: 16 * (len(fp.Rules) + 1),
				})

			case LayStmtReduce2D:
				ensureScratch(st.OutBufID, st.AccShape, st.OuterView.Dim)
				stageCounter++
				kBase := fmt.Sprintf("%s_r2d%d", fnName, stageCounter)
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
					return err
				}
				stateTy, addFn, stateDecl, leafKinds, stateDF64 := emitAdditiveStateStruct(st.AccShape, TargetMetal, kBase)
				if stateDF64 {
					b.usesDF64 = true
				}
				views := []*LayBufView{st.OuterView, st.InnerView}
				physBufs := collectViewPhysBufs(views, st.BufCaps)
				tgSize, maxSplitK := LayReduce2DTreeDims(st.AccShape)

				comp := newCompiler(peRes.Corpus, TargetMetal)
				comp.fnName = kBase + "_p1"
				comp.knownConsts = peRes.KnownConsts
				mSym, err := readLayViewElemSym(comp, b.mslReg, st.OuterView, "_m", "_rargs.x", mslHostExpr)
				if err != nil {
					return err
				}
				pSym, err := readLayViewElemSym(comp, b.mslReg, st.InnerView, "_p", "_rargs.y", mslHostExpr)
				if err != nil {
					return err
				}
				env := &symEnv{vars: map[string]SymVal{
					st.BlockPars[0]: mSym,
					st.BlockPars[1]: pSym,
				}}
				for i, hc := range st.HostCaps {
					env.vars[layHostCapParam(hc)] = readHostVarSym(comp, "_args."+hc, "_args."+hc+"_flt", "_args."+hc+"_eflt", st.HostCapShapes[i])
				}
				for _, bc := range st.BufCaps {
					bLen := mslDimExpr(bc.Dim)
					elSh := bc.ElemShape
					bID := bc.BufID
					env.vars[bc.VarName] = SymVal{
						Kind:  KindArray,
						Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
						Arr: &SymArray{
							LenExpr:   bLen,
							ElemShape: elSh,
							ElemAt: func(cc *compiler, idx string) (SymVal, error) {
								return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bID, idx), bLen, elSh), nil
							},
						},
					}
				}
				pairRes, err := comp.evalBody(peRes.Body, env)
				if err != nil {
					return err
				}
				var pairLeaves []SymVal
				if err := flattenSymScalars(comp, pairRes, st.AccShape, &pairLeaves); err != nil {
					return err
				}
				var pairFaults []string
				if mSym.FaultExpr != "" {
					pairFaults = append(pairFaults, mSym.FaultExpr)
				}
				if pSym.FaultExpr != "" {
					pairFaults = append(pairFaults, pSym.FaultExpr)
				}
				if pairRes.FaultExpr != "" {
					pairFaults = append(pairFaults, pairRes.FaultExpr)
				}
				comp.emit("%s _el = {};", stateTy)
				for k, lk := range leafKinds {
					lv := pairLeaves[k]
					if lv.FaultExpr != "" {
						pairFaults = append(pairFaults, lv.FaultExpr)
					}
					if lk == KindFloat {
						pairFaults = append(pairFaults, fmt.Sprintf("(lam_isfinite_f32(%s) ? 0u : LAM_FAULT_NONFINITE)", lv.Expr))
					} else if lk == KindFloat64 {
						b.usesDF64 = true
						pairFaults = append(pairFaults, fmt.Sprintf("(df64_isfinite(%s) ? 0u : LAM_FAULT_NONFINITE)", lv.Expr))
					}
					comp.emit("_el.v%d = %s;", k, lv.Expr)
				}
				if pfExpr := comp.orFaultExprs(pairFaults...); pfExpr != "" {
					comp.emit("_tf |= %s;", pfExpr)
				}
				if comp.usesDF64 || comp.hasHoistedDF64 {
					b.usesDF64 = true
				}
				b.addConstDecls(comp.fileConstDecls)

				// Pass 2 (`int3 _rargs = (mLen, pLen, splitK)`):
				compP2 := newCompiler(plan.Corpus, TargetMetal)
				initSym := readTypedLValToSym(compP2, "_args."+st.InitHostVar, st.AccShape)
				var initLeaves []SymVal
				if err := flattenSymScalars(compP2, initSym, st.AccShape, &initLeaves); err != nil {
					return err
				}
				compP2.emit("%s _init_st = {};", stateTy)
				for k := range leafKinds {
					compP2.emit("_init_st.v%d = %s;", k, initLeaves[k].Expr)
				}
				if maxSplitK == 1 {
					compP2.emit("%s _row_st = (_rargs.y > 0 && part_act[gid_g] != 0u) ? %s(_init_st, part_acc[gid_g]) : _init_st;", stateTy, addFn)
				} else {
					compP2.emit("%s _row_st = (_rargs.y > 0 && _tg_act[0] != 0u) ? %s(_init_st, _tg_acc[0]) : _init_st;", stateTy, addFn)
				}
				rowSyms := make([]SymVal, len(leafKinds))
				for k, lk := range leafKinds {
					rowSyms[k] = SymVal{Kind: lk, Shape: ScalarShape(lk), Expr: fmt.Sprintf("_row_st.v%d", k)}
				}
				rIdx := 0
				rowVal := rebuildSymFromFlatScalars(rowSyms, &rIdx, st.AccShape)
				var p2Faults []string
				p2Faults = append(p2Faults, fmt.Sprintf("_args.%s_flt", st.InitHostVar))
				if err := writeSymToTypedLVal(compP2, "out_buf[gid_g]", rowVal, st.AccShape, &p2Faults); err != nil {
					return err
				}
				if p2Flt := compP2.orFaultExprs(p2Faults...); p2Flt != "" {
					compP2.emit("atomic_fetch_or_explicit(fault_bits, %s, memory_order_relaxed);", p2Flt)
				}
				if compP2.usesDF64 {
					b.usesDF64 = true
				}

				p1Name := kBase + "_p1"
				p2Name := kBase + "_p2"
				var p1 strings.Builder
				p1.WriteString(stateDecl + "\n\n")
				fmt.Fprintf(&p1, "kernel void %s(\n", p1Name)
				bufIdx := 0
				var nonEmptyPhys []string
				for _, bid := range physBufs {
					meta := plan.Bufs[bid]
					if sz, _ := LayElemLayout(meta.ElemShape, TargetMetal); sz > 0 {
						fmt.Fprintf(&p1, "    device const %s* %s [[buffer(%d)]],\n", b.mslReg.cType(meta.ElemShape), bid, bufIdx)
						nonEmptyPhys = append(nonEmptyPhys, bid)
						bufIdx++
					}
				}
				fmt.Fprintf(&p1, "    device %s* part_acc [[buffer(%d)]],\n", stateTy, bufIdx)
				bufIdx++
				fmt.Fprintf(&p1, "    device uchar* part_act [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&p1, "    device const %s& _args [[buffer(%d)]],\n", hsName, bufIdx)
				bufIdx++
				fmt.Fprintf(&p1, "    constant int3& _rargs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&p1, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", bufIdx)
				p1.WriteString("    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
				if pred != "" {
					fmt.Fprintf(&p1, "    if (!(%s)) return;\n", pred)
				}
				p1.WriteString("    if (_rargs.x <= 0 || _rargs.y <= 0) { if (gid_g == 0u && tid == 0u) part_act[0] = 0u; return; }\n")
				if tgSize > 1 {
					fmt.Fprintf(&p1, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, tgSize, tgSize)
				}
				for _, cl := range comp.constLines {
					p1.WriteString(cl + "\n")
				}
				p1.WriteString("    int _m = (int)(gid_g / (uint)_rargs.z);\n    int _tile = (int)(gid_g % (uint)_rargs.z);\n")
				fmt.Fprintf(&p1, "    int _pStart = _tile * %d + (int)tid;\n    int _pStride = _rargs.z * %d;\n", tgSize, tgSize)
				fmt.Fprintf(&p1, "    %s _cur = {};\n    uchar _has = 0u;\n    uint _tf = 0u;\n", stateTy)
				p1.WriteString("    for (int _p = _pStart; _p < _rargs.y; _p += _pStride) {\n")
				for _, ln := range comp.lines {
					p1.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
				}
				fmt.Fprintf(&p1, "        if (_has == 0u) { _cur = _el; _has = 1u; } else { _cur = %s(_cur, _el); }\n", addFn)
				p1.WriteString("    }\n")
				p1.WriteString("    if (_tf != 0u) { atomic_fetch_or_explicit(fault_bits, _tf, memory_order_relaxed); }\n")
				if tgSize == 1 {
					p1.WriteString("    if (tid == 0u) { part_acc[gid_g] = _cur; part_act[gid_g] = _has; }\n}")
				} else {
					p1.WriteString("    _tg_acc[tid] = _cur;\n    _tg_act[tid] = _has;\n")
					p1.WriteString("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
					fmt.Fprintf(&p1, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", tgSize/2)
					p1.WriteString("        if (tid < _half) {\n")
					fmt.Fprintf(&p1, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", addFn)
					p1.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
					p1.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
					p1.WriteString("    if (tid == 0u) { part_acc[gid_g] = _tg_acc[0]; part_act[gid_g] = _tg_act[0]; }\n}")
				}

				var p2 strings.Builder
				fmt.Fprintf(&p2, "kernel void %s(\n", p2Name)
				fmt.Fprintf(&p2, "    device const %s* part_acc [[buffer(0)]],\n", stateTy)
				p2.WriteString("    device const uchar* part_act [[buffer(1)]],\n")
				fmt.Fprintf(&p2, "    device %s* out_buf [[buffer(2)]],\n", b.mslReg.cType(st.AccShape))
				fmt.Fprintf(&p2, "    device const %s& _args [[buffer(3)]],\n", hsName)
				p2.WriteString("    constant int3& _rargs [[buffer(4)]],\n")
				p2.WriteString("    device atomic_uint* fault_bits [[buffer(5)]],\n    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
				if pred != "" {
					fmt.Fprintf(&p2, "    if (!(%s)) return;\n", pred)
				}
				p2.WriteString("    if (_rargs.x < 0 || _rargs.y < 0) { if (gid_g == 0u && tid == 0u) atomic_fetch_or_explicit(fault_bits, LAM_FAULT_OOB, memory_order_relaxed); return; }\n")
				p2.WriteString("    if (_rargs.x == 0) {\n        if (gid_g == 0u && tid == 0u) {\n")
				for _, zl := range emitZeroLenShift3DFaultLinesMetal([]*LayBufView{st.OuterView}, "_args.", "fault_bits") {
					p2.WriteString("            " + zl + "\n")
				}
				iz := emitZeroLenShift3DFaultLinesMetal([]*LayBufView{st.InnerView}, "_args.", "fault_bits")
				if len(iz) > 0 {
					p2.WriteString("            if (_rargs.y == 0) {\n")
					for _, zl := range iz {
						p2.WriteString("                " + zl + "\n")
					}
					p2.WriteString("            }\n")
				}
				p2.WriteString("        }\n        return;\n    }\n")
				p2.WriteString("    if ((int)gid_g >= _rargs.x) return;\n")
				if maxSplitK > 1 {
					fmt.Fprintf(&p2, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, maxSplitK, maxSplitK)
					p2.WriteString("    uint _base = gid_g * (uint)_rargs.z;\n")
					p2.WriteString("    if (_rargs.y > 0 && (int)tid < _rargs.z) { _tg_acc[tid] = part_acc[_base + tid]; _tg_act[tid] = part_act[_base + tid]; } else { _tg_act[tid] = 0u; }\n")
					p2.WriteString("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
					fmt.Fprintf(&p2, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", maxSplitK/2)
					p2.WriteString("        if (tid < _half) {\n")
					fmt.Fprintf(&p2, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", addFn)
					p2.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
					p2.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
				}
				p2.WriteString("    if (tid == 0u) {\n")
				p2.WriteString("        if (_rargs.y == 0 && gid_g == 0u) {\n")
				for _, al := range emitActiveLenShift3DFaultLinesMetal([]*LayBufView{st.OuterView}, "_rargs.x", "_args.", "fault_bits") {
					p2.WriteString("            " + al + "\n")
				}
				for _, zl := range emitZeroLenShift3DFaultLinesMetal([]*LayBufView{st.InnerView}, "_args.", "fault_bits") {
					p2.WriteString("            " + zl + "\n")
				}
				p2.WriteString("        }\n")
				for _, cl := range compP2.constLines {
					p2.WriteString("        " + strings.TrimSpace(cl) + "\n")
				}
				for _, ln := range compP2.lines {
					p2.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
				}
				p2.WriteString("    }\n}")

				addLocalStage(p1Name, p1.String())
				addLocalStage(p2Name, p2.String())
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:       swiftStageReduce2D,
					PSOName:    p1Name,
					PSO2Name:   p2Name,
					BufIDs:     nonEmptyPhys,
					OutBufIDs:  []string{st.OutBufID},
					Dim:        st.OuterView.Dim,
					InnerDim:   st.InnerView.Dim,
					TGSize:     tgSize,
					MaxGroups:  maxSplitK,
					StateBytes: 8 * (len(leafKinds) + 1),
				})

			case LayStmtIf:
				// Commit condition fault taint on GPU first:
				stageCounter++
				cFltName := fmt.Sprintf("%s_ifcond_%d", fnName, stageCounter)
				var cf strings.Builder
				fmt.Fprintf(&cf, "kernel void %s(\n    device %s& _args [[buffer(0)]],\n    device atomic_uint* fault_bits [[buffer(1)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", cFltName, hsName)
				cf.WriteString("    if (gid >= 1u) return;\n")
				if pred != "" {
					fmt.Fprintf(&cf, "    if (!(%s)) return;\n", pred)
				}
				fmt.Fprintf(&cf, "    if (_args.%s_flt != 0u) atomic_fetch_or_explicit(fault_bits, _args.%s_flt, memory_order_relaxed);\n}", st.CondHostVar, st.CondHostVar)
				addLocalStage(cFltName, cf.String())
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:    swiftStageHost1Thread,
					PSOName: cFltName,
				})

				thenPred := andMetalPred(pred, fmt.Sprintf("(_args.%s != 0u)", st.CondHostVar))
				elsePred := andMetalPred(pred, fmt.Sprintf("(_args.%s == 0u)", st.CondHostVar))
				thenHostPreds := append(append([]swiftHostPred(nil), hostPreds...), swiftHostPred{
					CondOff:   valOffsets[st.CondHostVar],
					CondBytes: valBytes[st.CondHostVar],
					Negate:    false,
				})
				elseHostPreds := append(append([]swiftHostPred(nil), hostPreds...), swiftHostPred{
					CondOff:   valOffsets[st.CondHostVar],
					CondBytes: valBytes[st.CondHostVar],
					Negate:    true,
				})
				if err := emitStmts(st.ThenStmts, thenPred, thenHostPreds); err != nil {
					return err
				}
				if err := emitStmts(st.ElseStmts, elsePred, elseHostPreds); err != nil {
					return err
				}

				// Merge `st.BranchSlots`:
				var hostMerges []LayBranchSlot
				for _, bs := range st.BranchSlots {
					if bs.IsBuf {
						if sz, _ := LayElemLayout(bs.ElemShape, TargetMetal); sz > 0 {
							ensureScratch(bs.OutID, bs.ElemShape, bs.Dim)
							ensureScratch(bs.ThenID, bs.ElemShape, bs.Dim)
							ensureScratch(bs.ElseID, bs.ElemShape, bs.Dim)
							stageCounter++
							mName := fmt.Sprintf("%s_ifbmux_%d", fnName, stageCounter)
							cTy := b.mslReg.cType(bs.ElemShape)
							var ms strings.Builder
							fmt.Fprintf(&ms, "kernel void %s(\n    device const %s* then_buf [[buffer(0)]],\n    device const %s* else_buf [[buffer(1)]],\n    device %s* out_buf [[buffer(2)]],\n    device const %s& _args [[buffer(3)]],\n    constant int& _stage_n [[buffer(4)]],\n    device atomic_uint* fault_bits [[buffer(5)]],\n    uint gid [[thread_position_in_grid]]\n) {\n",
								mName, cTy, cTy, cTy, hsName)
							ms.WriteString("    (void)fault_bits;\n")
							if pred != "" {
								fmt.Fprintf(&ms, "    if (!(%s)) return;\n", pred)
							}
							ms.WriteString("    if ((int)gid >= _stage_n) return;\n")
							fmt.Fprintf(&ms, "    out_buf[gid] = (_args.%s != 0u) ? then_buf[gid] : else_buf[gid];\n}", st.CondHostVar)
							addLocalStage(mName, ms.String())
							dispatches = append(dispatches, swiftStageDispatch{
								Kind:      swiftStageIfMuxBuf1D,
								PSOName:   mName,
								BufIDs:    []string{bs.ThenID, bs.ElseID},
								OutBufIDs: []string{bs.OutID},
								Dim:       bs.Dim,
							})
						}
					} else {
						hostMerges = append(hostMerges, bs)
					}
				}
				if len(hostMerges) > 0 {
					stageCounter++
					hmName := fmt.Sprintf("%s_ifhmux_%d", fnName, stageCounter)
					var hm strings.Builder
					fmt.Fprintf(&hm, "kernel void %s(\n    device %s& _args [[buffer(0)]],\n    device atomic_uint* fault_bits [[buffer(1)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", hmName, hsName)
					hm.WriteString("    (void)fault_bits;\n    if (gid >= 1u) return;\n")
					if pred != "" {
						fmt.Fprintf(&hm, "    if (!(%s)) return;\n", pred)
					}
					for _, bs := range hostMerges {
						if sz, _ := LayElemLayout(bs.HostShape, TargetMetal); sz > 0 {
							fmt.Fprintf(&hm, "    _args.%s = (_args.%s != 0u) ? _args.%s : _args.%s;\n",
								bs.OutID, st.CondHostVar, bs.ThenID, bs.ElseID)
						}
						fmt.Fprintf(&hm, "    _args.%s_flt = ((_args.%s != 0u) ? _args.%s_flt : _args.%s_flt) | _args.%s_flt;\n",
							bs.OutID, st.CondHostVar, bs.ThenID, bs.ElseID, st.CondHostVar)
						if isCompositeHostFaultShape(bs.HostShape) {
							fmt.Fprintf(&hm, "    _args.%s_eflt = (_args.%s != 0u) ? _args.%s_eflt : _args.%s_eflt;\n    _args.%s_eflt.top |= _args.%s_flt;\n",
								bs.OutID, st.CondHostVar, bs.ThenID, bs.ElseID, bs.OutID, st.CondHostVar)
						}
					}
					hm.WriteString("}")
					addLocalStage(hmName, hm.String())
					dispatches = append(dispatches, swiftStageDispatch{
						Kind:    swiftStageHost1Thread,
						PSOName: hmName,
					})
				}

			case LayStmtLuSolve:
				hasHostSync = true
				ensureScratch(st.OutBufID, st.OutElemShape, st.OutDim)
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:      swiftStageLuSolve,
					HostPreds: append([]swiftHostPred(nil), hostPreds...),
					BufIDs:    []string{st.LuMatBufID, st.LuRhsBufID},
					OutBufIDs: []string{st.OutBufID},
					Dim:       st.LuDim,
				})

			case LayStmtLuFactor:
				hasHostSync = true
				ensureScratch(st.OutBufID, st.OutElemShape, st.OutDim)
				ensureScratch(st.LuOutPivBufID, ScalarShape(KindInt), st.LuDim)
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:      swiftStageLuFactor,
					HostPreds: append([]swiftHostPred(nil), hostPreds...),
					BufIDs:    []string{st.LuMatBufID},
					OutBufIDs: []string{st.OutBufID, st.LuOutPivBufID},
					Dim:       st.LuDim,
				})

			case LayStmtLuSolveFactored:
				hasHostSync = true
				ensureScratch(st.OutBufID, st.OutElemShape, st.OutDim)
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:        swiftStageLuSolveFactored,
					HostPreds:   append([]swiftHostPred(nil), hostPreds...),
					BufIDs:      []string{st.LuMatBufID, st.LuPivBufID, st.LuRhsBufID},
					OutBufIDs:   []string{st.OutBufID},
					Dim:         st.LuDim,
					LuTranspose: st.LuTranspose,
				})

			case LayStmtKrylov:
				hasHostSync = true
				b.usesDF64 = true
				ensureMetalKrylovShaders(
					st.KrylovIsBiCGSTAB,
					func(name string) bool { _, ok := b.psoIdxByName[name]; return ok },
					func(name, code string) { b.addKernel(name, code) },
				)
				ensureScratch(st.KrylovOpInBufID, st.KrylovElemShape, st.KrylovDim)
				ensureScratch(st.KrylovPreInBufID, st.KrylovElemShape, st.KrylovDim)
				ensureScratch(st.OutBufID, st.OutElemShape, st.OutDim)
				saved := dispatches
				dispatches = nil
				if err := emitStmts(st.KrylovOpStmts, pred, hostPreds); err != nil {
					return err
				}
				opDisps := dispatches
				dispatches = nil
				if err := emitStmts(st.KrylovPreStmts, pred, hostPreds); err != nil {
					return err
				}
				preDisps := dispatches
				dispatches = saved
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:             swiftStageKrylov,
					HostPreds:        append([]swiftHostPred(nil), hostPreds...),
					KrylovIsBiCGSTAB: st.KrylovIsBiCGSTAB,
					KrylovIsF32:      DefaultConcreteShape(st.KrylovElemShape).Kind == KindFloat,
					BufIDs:           []string{st.KrylovRhsBufID, st.KrylovX0BufID, st.KrylovOpInBufID, st.KrylovOpOutBufID, st.KrylovPreInBufID, st.KrylovPreOutBufID},
					OutBufIDs:        []string{st.OutBufID},
					Dim:              st.KrylovDim,
					TolOff:           valOffsets[st.KrylovTolHostVar],
					TolFltOff:        fltOffsets[st.KrylovTolHostVar],
					MaxItOff:         valOffsets[st.KrylovMaxItersHostVar],
					MaxItFltOff:      fltOffsets[st.KrylovMaxItersHostVar],
					OpDispatches:     opDisps,
					PreDispatches:    preDisps,
				})

			case LayStmtConverge:
				hasHostSync = true
				cSlots := make([]swiftConvSlot, len(st.ConvSlots))
				for i, sl := range st.ConvSlots {
					if sl.IsBuf {
						ensureScratch(sl.InID, sl.ElemShape, sl.Dim)
						ensureScratch(sl.OutID, sl.ElemShape, sl.Dim)
						eSz, _ := LayElemLayout(sl.ElemShape, TargetMetal)
						cSlots[i] = swiftConvSlot{
							IsBuf:     true,
							ElemBytes: eSz,
							Dim:       sl.Dim,
							InitBufID: sl.InitID,
							InBufID:   sl.InID,
							NextBufID: sl.NextID,
							OutBufID:  sl.OutID,
						}
					} else {
						cSlots[i] = swiftConvSlot{
							IsBuf:       false,
							ValBytes:    valBytes[sl.InID],
							InitValOff:  valOffsets[sl.InitID],
							InValOff:    valOffsets[sl.InID],
							NextValOff:  valOffsets[sl.NextID],
							OutValOff:   valOffsets[sl.OutID],
							InitFltOff:  fltOffsets[sl.InitID],
							InFltOff:    fltOffsets[sl.InID],
							NextFltOff:  fltOffsets[sl.NextID],
							OutFltOff:   fltOffsets[sl.OutID],
							EfltBytes:   efltBytes[sl.InID],
							InitEfltOff: efltOffsets[sl.InitID],
							InEfltOff:   efltOffsets[sl.InID],
							NextEfltOff: efltOffsets[sl.NextID],
							OutEfltOff:  efltOffsets[sl.OutID],
						}
					}
				}
				saved := dispatches
				dispatches = nil
				if err := emitStmts(st.ConvStepStmts, pred, hostPreds); err != nil {
					return err
				}
				stepDisps := dispatches
				dispatches = saved
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:           swiftStageConverge,
					HostPreds:      append([]swiftHostPred(nil), hostPreds...),
					TolOff:         valOffsets[st.ConvTolHostVar],
					TolFltOff:      fltOffsets[st.ConvTolHostVar],
					MaxItOff:       valOffsets[st.ConvMaxItersHostVar],
					MaxItFltOff:    fltOffsets[st.ConvMaxItersHostVar],
					ResOff:         valOffsets[st.ConvResHostVar],
					ResFltOff:      fltOffsets[st.ConvResHostVar],
					ConvSlots:      cSlots,
					StepDispatches: stepDisps,
				})

			case LayStmtScatterAdd:
				hasHostSync = true
				ensureScratch(st.OutBufID, st.OutElemShape, st.OutDim)
				stageCounter++
				kName := fmt.Sprintf("%s_sca%d", fnName, stageCounter)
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
					return err
				}
				comp := newCompiler(peRes.Corpus, TargetMetal)
				comp.knownConsts = peRes.KnownConsts
				comp.fnName = kName

				physBufs := collectViewPhysBufs(views, st.BufCaps)
				env := &symEnv{vars: make(map[string]SymVal)}
				vs, vErr := readLayViewElemSym(comp, b.mslReg, views[0], "((int)gid)", "_stage_n", mslHostExpr)
				if vErr != nil {
					return vErr
				}
				env.vars[st.BlockPars[0]] = vs
				for i, hc := range st.HostCaps {
					env.vars[layHostCapParam(hc)] = readHostVarSym(comp, "_args."+hc, "_args."+hc+"_flt", "_args."+hc+"_eflt", st.HostCapShapes[i])
				}
				for _, bc := range st.BufCaps {
					bLen := mslDimExpr(bc.Dim)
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
								return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bID, idx), bLen, elSh), nil
							},
						},
					}
				}
				resSym, err := comp.evalBody(peRes.Body, env)
				if err != nil {
					return err
				}
				var faults []string
				faults = append(faults, comp.viewFaults...)
				if err := emitScatterAddWritePairs(comp, resSym, st, "out_idxs", "out_deltas", "((int)gid)", &faults); err != nil {
					return err
				}
				comp.emitThreadFaultCommit(faults, physBufs...)
				if comp.usesDF64 || comp.hasHoistedDF64 {
					b.usesDF64 = true
				}
				b.addConstDecls(comp.fileConstDecls)

				var ks strings.Builder
				fmt.Fprintf(&ks, "kernel void %s(\n", kName)
				bufIdx := 0
				var nonEmptyPhys []string
				for _, bid := range physBufs {
					meta := plan.Bufs[bid]
					if sz, _ := LayElemLayout(meta.ElemShape, TargetMetal); sz > 0 {
						fmt.Fprintf(&ks, "    device const %s* %s [[buffer(%d)]],\n", b.mslReg.cType(meta.ElemShape), bid, bufIdx)
						nonEmptyPhys = append(nonEmptyPhys, bid)
						bufIdx++
					}
				}
				fmt.Fprintf(&ks, "    device int* out_idxs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    device %s* out_deltas [[buffer(%d)]],\n", b.mslReg.cType(st.OutElemShape), bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    device const %s& _args [[buffer(%d)]],\n", hsName, bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    constant int& _stage_n [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", bufIdx)
				if pred != "" {
					fmt.Fprintf(&ks, "    if (!(%s)) return;\n", pred)
				}
				ks.WriteString("    if (_stage_n < 0) { if (gid == 0u) atomic_fetch_or_explicit(fault_bits, LAM_FAULT_OOB, memory_order_relaxed); return; }\n")
				ks.WriteString("    if (_stage_n == 0) {\n        if (gid == 0u) {\n")
				for _, zl := range emitZeroLenShift3DFaultLinesMetal(views, "_args.", "fault_bits") {
					ks.WriteString("            " + zl + "\n")
				}
				ks.WriteString("        }\n        return;\n    }\n")
				ks.WriteString("    if ((int)gid >= _stage_n) return;\n")
				for _, cl := range comp.constLines {
					ks.WriteString(cl + "\n")
				}
				for _, ln := range comp.lines {
					ks.WriteString(ln + "\n")
				}
				ks.WriteString("}")
				addLocalStage(kName, ks.String())

				elemSz, _ := LayElemLayout(st.OutElemShape, TargetMetal)
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:             swiftStageScatterAdd,
					PSOName:          kName,
					HostPreds:        append([]swiftHostPred(nil), hostPreds...),
					BufIDs:           nonEmptyPhys,
					OutBufIDs:        []string{st.OutBufID},
					Dim:              views[0].Dim,
					ScatterDestBufID: st.ScatterDestBufID,
					ScatterDestDim:   st.OutDim,
					ScatterK:         st.ScatterK,
					ScatterElemBytes: elemSz,
					ScatterLeaves:    layFloatLeafLayouts(st.OutElemShape, TargetMetal),
				})

			case LayStmtEvolve:
				hasHostSync = true
				eSlots := make([]swiftConvSlot, len(st.EvolveSlots))
				for i, sl := range st.EvolveSlots {
					if sl.IsBuf {
						ensureScratch(sl.InID, sl.ElemShape, sl.Dim)
						ensureScratch(sl.OutID, sl.ElemShape, sl.Dim)
						if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
							ensureScratch(st.EvolveAnchorBufIDs[i], sl.ElemShape, plan.Bufs[st.EvolveAnchorBufIDs[i]].Dim)
						}
						eSz, _ := LayElemLayout(sl.ElemShape, TargetMetal)
						eSlots[i] = swiftConvSlot{
							IsBuf:     true,
							ElemBytes: eSz,
							Dim:       sl.Dim,
							InitBufID: sl.InitID,
							InBufID:   sl.InID,
							NextBufID: sl.NextID,
							OutBufID:  sl.OutID,
						}
					} else {
						if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
							ensureScratch(st.EvolveAnchorBufIDs[i], sl.HostShape, plan.Bufs[st.EvolveAnchorBufIDs[i]].Dim)
						}
						eSlots[i] = swiftConvSlot{
							IsBuf:       false,
							ValBytes:    valBytes[sl.InID],
							InitValOff:  valOffsets[sl.InitID],
							InValOff:    valOffsets[sl.InID],
							NextValOff:  valOffsets[sl.NextID],
							OutValOff:   valOffsets[sl.OutID],
							InitFltOff:  fltOffsets[sl.InitID],
							InFltOff:    fltOffsets[sl.InID],
							NextFltOff:  fltOffsets[sl.NextID],
							OutFltOff:   fltOffsets[sl.OutID],
							EfltBytes:   efltBytes[sl.InID],
							InitEfltOff: efltOffsets[sl.InitID],
							InEfltOff:   efltOffsets[sl.InID],
							NextEfltOff: efltOffsets[sl.NextID],
							OutEfltOff:  efltOffsets[sl.OutID],
						}
					}
				}
				saved := dispatches
				dispatches = nil
				if err := emitStmts(st.EvolveStepStmts, pred, hostPreds); err != nil {
					return err
				}
				stepDisps := dispatches
				dispatches = saved
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:               swiftStageEvolve,
					HostPreds:          append([]swiftHostPred(nil), hostPreds...),
					EvolveStepsOff:     valOffsets[st.EvolveStepsHostVar],
					EvolveStepsFltOff:  fltOffsets[st.EvolveStepsHostVar],
					EvolveCheckpoints:  st.EvolveCheckpoints,
					EvolveAnchorBufIDs: append([]string(nil), st.EvolveAnchorBufIDs...),
					ConvSlots:          eSlots,
					StepDispatches:     stepDisps,
				})

			case LayStmtEvolveBwd:
				hasHostSync = true
				buildSwSlots := func(src []LayConvergeSlot, allocIn, allocOut bool) []swiftConvSlot {
					out := make([]swiftConvSlot, len(src))
					for i, sl := range src {
						if sl.IsBuf {
							if allocIn && sl.InID != "" {
								ensureScratch(sl.InID, sl.ElemShape, sl.Dim)
							}
							if allocOut && sl.OutID != "" {
								ensureScratch(sl.OutID, sl.ElemShape, sl.Dim)
							}
							eSz, _ := LayElemLayout(sl.ElemShape, TargetMetal)
							out[i] = swiftConvSlot{
								IsBuf:     true,
								ElemBytes: eSz,
								Dim:       sl.Dim,
								InitBufID: sl.InitID,
								InBufID:   sl.InID,
								NextBufID: sl.NextID,
								OutBufID:  sl.OutID,
							}
						} else {
							refID := sl.InID
							if refID == "" {
								refID = sl.OutID
							}
							out[i] = swiftConvSlot{
								IsBuf:       false,
								ValBytes:    valBytes[refID],
								InitValOff:  valOffsets[sl.InitID],
								InValOff:    valOffsets[sl.InID],
								NextValOff:  valOffsets[sl.NextID],
								OutValOff:   valOffsets[sl.OutID],
								InitFltOff:  fltOffsets[sl.InitID],
								InFltOff:    fltOffsets[sl.InID],
								NextFltOff:  fltOffsets[sl.NextID],
								OutFltOff:   fltOffsets[sl.OutID],
								EfltBytes:   efltBytes[refID],
								InitEfltOff: efltOffsets[sl.InitID],
								InEfltOff:   efltOffsets[sl.InID],
								NextEfltOff: efltOffsets[sl.NextID],
								OutEfltOff:  efltOffsets[sl.OutID],
							}
						}
					}
					return out
				}
				primalSw := buildSwSlots(st.EvolveSlots, true, false)
				cotSw := buildSwSlots(st.EvolveBwdCotSlots, true, true)
				outerSw := buildSwSlots(st.EvolveBwdOuterSlots, false, true)
				outerLeaves := make([][]layFloatLeaf, len(st.EvolveBwdOuterSlots))
				for i, sl := range st.EvolveBwdOuterSlots {
					sh := sl.HostShape
					if sl.IsBuf {
						sh = sl.ElemShape
					}
					outerLeaves[i] = layFloatLeafLayouts(sh, TargetMetal)
				}
				saved := dispatches
				dispatches = nil
				if err := emitStmts(st.EvolveStepStmts, pred, hostPreds); err != nil {
					return err
				}
				fwdDisps := dispatches
				dispatches = nil
				if err := emitStmts(st.EvolveBwdStepStmts, pred, hostPreds); err != nil {
					return err
				}
				bwdDisps := dispatches
				dispatches = saved
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:                 swiftStageEvolveBwd,
					HostPreds:            append([]swiftHostPred(nil), hostPreds...),
					EvolveStepsOff:       valOffsets[st.EvolveStepsHostVar],
					EvolveStepsFltOff:    fltOffsets[st.EvolveStepsHostVar],
					EvolveCheckpoints:    st.EvolveCheckpoints,
					EvolveAnchorBufIDs:   append([]string(nil), st.EvolveAnchorBufIDs...),
					ConvSlots:            primalSw,
					EvolveBwdCotSlots:    cotSw,
					EvolveBwdOuterSlots:  outerSw,
					EvolveBwdOuterLeaves: outerLeaves,
					StepDispatches:       fwdDisps,
					BwdStepDispatches:    bwdDisps,
				})
			}
		}
		return nil
	}

	if err := emitStmts(plan.Stmts, "", nil); err != nil {
		return nil, err
	}

	// 4. Final 1-thread fault-commit kernel for any host-scalar result leaves (including 0-byte `ZeroCot` leaves!):
	var resHostVars []string
	seenResHV := map[string]bool{}
	var collectResHV func(v LayVal)
	collectResHV = func(v LayVal) {
		switch v.Kind {
		case LayValHost:
			if !seenResHV[v.HostVar] {
				seenResHV[v.HostVar] = true
				resHostVars = append(resHostVars, v.HostVar)
			}
		case LayValPair:
			collectResHV(*v.Left)
			collectResHV(*v.Right)
		case LayValContainer:
			for _, f := range v.Fields {
				collectResHV(f)
			}
		}
	}
	collectResHV(plan.Result)
	if len(resHostVars) > 0 {
		stageCounter++
		finName := fmt.Sprintf("%s_fin_%d", fnName, stageCounter)
		var fk strings.Builder
		fmt.Fprintf(&fk, "kernel void %s(\n    device %s& _args [[buffer(0)]],\n    device atomic_uint* fault_bits [[buffer(1)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", finName, hsName)
		fk.WriteString("    if (gid >= 1u) return;\n    uint _f = 0u;\n")
		for _, hv := range resHostVars {
			fmt.Fprintf(&fk, "    _f |= _args.%s_flt;\n", hv)
		}
		fk.WriteString("    if (_f != 0u) atomic_fetch_or_explicit(fault_bits, _f, memory_order_relaxed);\n}")
		addLocalStage(finName, fk.String())
		dispatches = append(dispatches, swiftStageDispatch{
			Kind:    swiftStageHost1Thread,
			PSOName: finName,
		})
	}

	return &swiftKernelMetalPlan{
		FnName:          fnName,
		Plan:            plan,
		HostStructName:  hsName,
		HostStructBytes: totalHSBytes,
		DimOffsets:      dimOffsets,
		ValOffsets:      valOffsets,
		ValBytes:        valBytes,
		FltOffsets:      fltOffsets,
		EfltOffsets:     efltOffsets,
		EfltBytes:       efltBytes,
		OutBufByID:      outBufByID,
		OutHostByIndex:  outHostByIndex,
		ScratchBufs:     scratchBufs,
		Dispatches:      dispatches,
		StageNames:      localStages,
		HasHostSync:     hasHostSync,
	}, nil
}
