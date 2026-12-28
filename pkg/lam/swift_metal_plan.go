package lam

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"regexp"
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
	PSO3Name   string   // optional cooperative threadgroup-tiled `reduce2d` kernel (`_tiled`)
	BufIDs          []string // physical `BufID`s bound sequentially starting at `[[buffer(0)]]` (or after `_hs` for `host1`)
	OutBufIDs       []string // output physical `BufID`s bound right after `BufIDs`
	HostOffsByteOff int      // byte offset into module `offTableBuf` (`device const int* _offs`), or -1 if unused
	Dim             LayDim   // 1D / inject / LU / Krylov length
	InnerDim   LayDim   // `reduce2d` inner `P` dimension
	TGSize     int      // threadgroup width for `inject2` / `reduce2d` pass 1
	MaxGroups  int      // pass-2 threadgroup width (`maxGroups` for `inject2`, `maxSplitK` for `reduce2d`)
	TileM      int      // outer-row threadgroup width for tiled `reduce2d`
	TileP      int      // inner threadgroup SRAM tile width for tiled `reduce2d`
	StateBytes int      // partial accumulator element byte stride for `inject2` / `reduce2d`

	// Phase 2 solver fields:
	HostPreds        []swiftHostPred
	LuTranspose      bool
	KrylovIsBiCGSTAB bool
	KrylovIsF32      bool
	ConvIsSolves     bool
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
	mslReg           *layCTypeReg
	usesDF64         bool
	constDecls       []string
	seenConstDecl    map[string]bool
	extraStructs     []string
	kernels          []string
	allStageNames    []string
	stageChunkIdx    []int
	psoIdxByName     map[string]int
	stageDedup       map[string]string
	stagePairDedup   map[string][2]string
	stageTripleDedup map[string][3]string
	offTableWords    []int32
	offTableDedup    map[string]int
}

func newSwiftMetalModuleBuilder() *swiftMetalModuleBuilder {
	return &swiftMetalModuleBuilder{
		mslReg:           newLayCTypeReg(TargetMetal),
		seenConstDecl:    map[string]bool{},
		psoIdxByName:     map[string]int{},
		stageDedup:       map[string]string{},
		stagePairDedup:   map[string][2]string{},
		stageTripleDedup: map[string][3]string{},
		offTableDedup:    map[string]int{},
	}
}

func (b *swiftMetalModuleBuilder) internHostOffs(offs []int) int {
	if len(offs) == 0 {
		return -1
	}
	var kb strings.Builder
	for i, o := range offs {
		if i > 0 {
			kb.WriteByte(',')
		}
		kb.WriteString(strconv.Itoa(o))
	}
	key := kb.String()
	if off, ok := b.offTableDedup[key]; ok {
		return off
	}
	byteOff := len(b.offTableWords) * 4
	for _, o := range offs {
		b.offTableWords = append(b.offTableWords, int32(o))
	}
	b.offTableDedup[key] = byteOff
	return byteOff
}

func (b *swiftMetalModuleBuilder) offTableBase64() string {
	if len(b.offTableWords) == 0 {
		return ""
	}
	raw := make([]byte, len(b.offTableWords)*4)
	for i, w := range b.offTableWords {
		binary.LittleEndian.PutUint32(raw[i*4:(i+1)*4], uint32(w))
	}
	return base64.StdEncoding.EncodeToString(raw)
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
	chunkIdx := len(b.kernels)
	b.psoIdxByName[name] = len(b.allStageNames)
	b.allStageNames = append(b.allStageNames, name)
	b.stageChunkIdx = append(b.stageChunkIdx, chunkIdx)
	b.kernels = append(b.kernels, code)
}

const swiftStagePlaceholder = "__LAM_SW_STAGE__"

func (b *swiftMetalModuleBuilder) addDedupKernel(kName, codeWithPlaceholder string, constDecls []string) string {
	var keyBuf strings.Builder
	keyBuf.WriteString(codeWithPlaceholder)
	keyBuf.WriteString("\n--CONSTS--\n")
	for _, d := range constDecls {
		keyBuf.WriteString(d)
		keyBuf.WriteByte('\n')
	}
	sum := sha256.Sum256([]byte(keyBuf.String()))
	key := hex.EncodeToString(sum[:])
	if existing, ok := b.stageDedup[key]; ok {
		return existing
	}
	finalCode := strings.ReplaceAll(codeWithPlaceholder, swiftStagePlaceholder, kName)
	for _, d := range constDecls {
		rd := strings.ReplaceAll(d, swiftStagePlaceholder, kName)
		if !b.seenConstDecl[rd] {
			b.seenConstDecl[rd] = true
			b.constDecls = append(b.constDecls, rd)
		}
	}
	b.addKernel(kName, finalCode)
	b.stageDedup[key] = kName
	return kName
}

func (b *swiftMetalModuleBuilder) addDedupKernelPair(kBase, combinedWithPlaceholder string, constDecls []string) (string, string) {
	var keyBuf strings.Builder
	keyBuf.WriteString(combinedWithPlaceholder)
	keyBuf.WriteString("\n--CONSTS--\n")
	for _, d := range constDecls {
		keyBuf.WriteString(d)
		keyBuf.WriteByte('\n')
	}
	sum := sha256.Sum256([]byte(keyBuf.String()))
	key := hex.EncodeToString(sum[:])
	if pair, ok := b.stagePairDedup[key]; ok {
		return pair[0], pair[1]
	}
	finalCode := strings.ReplaceAll(combinedWithPlaceholder, swiftStagePlaceholder, kBase)
	for _, d := range constDecls {
		rd := strings.ReplaceAll(d, swiftStagePlaceholder, kBase)
		if !b.seenConstDecl[rd] {
			b.seenConstDecl[rd] = true
			b.constDecls = append(b.constDecls, rd)
		}
	}
	chunkIdx := len(b.kernels)
	p1Name := kBase + "_p1"
	p2Name := kBase + "_p2"
	b.psoIdxByName[p1Name] = len(b.allStageNames)
	b.allStageNames = append(b.allStageNames, p1Name)
	b.stageChunkIdx = append(b.stageChunkIdx, chunkIdx)
	b.psoIdxByName[p2Name] = len(b.allStageNames)
	b.allStageNames = append(b.allStageNames, p2Name)
	b.stageChunkIdx = append(b.stageChunkIdx, chunkIdx)
	b.kernels = append(b.kernels, finalCode)
	b.stagePairDedup[key] = [2]string{p1Name, p2Name}
	return p1Name, p2Name
}

func (b *swiftMetalModuleBuilder) addDedupKernelTriple(kBase, combinedWithPlaceholder string, constDecls []string) (string, string, string) {
	var keyBuf strings.Builder
	keyBuf.WriteString(combinedWithPlaceholder)
	keyBuf.WriteString("\n--CONSTS--\n")
	for _, d := range constDecls {
		keyBuf.WriteString(d)
		keyBuf.WriteByte('\n')
	}
	sum := sha256.Sum256([]byte(keyBuf.String()))
	key := hex.EncodeToString(sum[:])
	if triple, ok := b.stageTripleDedup[key]; ok {
		return triple[0], triple[1], triple[2]
	}
	finalCode := strings.ReplaceAll(combinedWithPlaceholder, swiftStagePlaceholder, kBase)
	for _, d := range constDecls {
		rd := strings.ReplaceAll(d, swiftStagePlaceholder, kBase)
		if !b.seenConstDecl[rd] {
			b.seenConstDecl[rd] = true
			b.constDecls = append(b.constDecls, rd)
		}
	}
	chunkIdx := len(b.kernels)
	p1Name := kBase + "_p1"
	p2Name := kBase + "_p2"
	tName := kBase + "_tiled"
	b.psoIdxByName[p1Name] = len(b.allStageNames)
	b.allStageNames = append(b.allStageNames, p1Name)
	b.stageChunkIdx = append(b.stageChunkIdx, chunkIdx)
	b.psoIdxByName[p2Name] = len(b.allStageNames)
	b.allStageNames = append(b.allStageNames, p2Name)
	b.stageChunkIdx = append(b.stageChunkIdx, chunkIdx)
	b.psoIdxByName[tName] = len(b.allStageNames)
	b.allStageNames = append(b.allStageNames, tName)
	b.stageChunkIdx = append(b.stageChunkIdx, chunkIdx)
	b.kernels = append(b.kernels, finalCode)
	b.stageTripleDedup[key] = [3]string{p1Name, p2Name, tName}
	return p1Name, p2Name, tName
}

var reSwiftStageTok = regexp.MustCompile(`\b(_sd|_ib|_sh)(\d+)(_flt|_eflt)?\b`)

type swiftStageIBSpec struct {
	mslType string
	bufID   string
}

type swiftStageHVSpec struct {
	hv          string
	valType     string
	valOff      int
	fltOff      int
	efltType    string
	efltOff     int
}

type swiftStageCanon struct {
	plan          *LayKernelPlan
	mslReg        *layCTypeReg
	dimOffsets    map[string]int
	valOffsets    map[string]int
	fltOffsets    map[string]int
	efltOffsets   map[string]int
	hostPreds     []swiftHostPred
	dAtoms        []string
	dAtomIdx      map[string]int
	ibSpecs       []swiftStageIBSpec
	ibIdx         map[string]int
	canonPhysBufs []string
	hSpecs        []swiftStageHVSpec
	hIdx          map[string]int
}

func newSwiftStageCanon(
	plan *LayKernelPlan,
	mslReg *layCTypeReg,
	dimOffsets, valOffsets, fltOffsets, efltOffsets map[string]int,
	hostPreds []swiftHostPred,
) *swiftStageCanon {
	return &swiftStageCanon{
		plan:        plan,
		mslReg:      mslReg,
		dimOffsets:  dimOffsets,
		valOffsets:  valOffsets,
		fltOffsets:  fltOffsets,
		efltOffsets: efltOffsets,
		hostPreds:   hostPreds,
		dAtomIdx:    map[string]int{},
		ibIdx:       map[string]int{},
		hIdx:        map[string]int{},
	}
}

func (sc *swiftStageCanon) dimExpr(atom string) string {
	if idx, ok := sc.dAtomIdx[atom]; ok {
		return fmt.Sprintf("_sd%d", idx)
	}
	idx := len(sc.dAtoms)
	sc.dAtoms = append(sc.dAtoms, atom)
	sc.dAtomIdx[atom] = idx
	return fmt.Sprintf("_sd%d", idx)
}

func (sc *swiftStageCanon) bufExpr(bid string) string {
	if idx, ok := sc.ibIdx[bid]; ok {
		return fmt.Sprintf("_ib%d", idx)
	}
	meta, ok := sc.plan.Bufs[bid]
	if !ok {
		return bid
	}
	if sz, _ := LayElemLayout(meta.ElemShape, TargetMetal); sz == 0 {
		return bid
	}
	idx := len(sc.ibSpecs)
	cn := fmt.Sprintf("_ib%d", idx)
	sc.ibIdx[bid] = idx
	sc.ibSpecs = append(sc.ibSpecs, swiftStageIBSpec{
		mslType: sc.mslReg.cType(meta.ElemShape),
		bufID:   bid,
	})
	sc.canonPhysBufs = append(sc.canonPhysBufs, cn)
	return cn
}

func (sc *swiftStageCanon) registerPhysBufs(physBufs []string) {
	for _, bid := range physBufs {
		sc.bufExpr(bid)
	}
}

func (sc *swiftStageCanon) hvExpr(hv string) string {
	if idx, ok := sc.hIdx[hv]; ok {
		return fmt.Sprintf("_sh%d", idx)
	}
	shC := DefaultConcreteShape(sc.plan.HostShapes[hv])
	spec := swiftStageHVSpec{
		hv:      hv,
		valOff:  sc.valOffsets[hv],
		fltOff:  sc.fltOffsets[hv],
		efltOff: sc.efltOffsets[hv],
	}
	if spec.valOff >= 0 {
		spec.valType = sc.mslReg.cType(shC)
	}
	if spec.efltOff >= 0 {
		spec.efltType = sc.mslReg.faultType(shC)
	}
	idx := len(sc.hSpecs)
	sc.hIdx[hv] = idx
	sc.hSpecs = append(sc.hSpecs, spec)
	return fmt.Sprintf("_sh%d", idx)
}

func (sc *swiftStageCanon) finalize(
	blocks []*[]string,
	mutableBlocks []bool,
	bufBaseSlot int,
	extraFixedSlots int,
) (predExpr string, mslBufParams []string, usedBufIDs []string, hostOffs []int) {
	// 1. Allocate predicate offsets first in deterministic predicate order:
	predOffIndices := make([]int, len(sc.hostPreds))
	for i, hp := range sc.hostPreds {
		oi := len(hostOffs)
		hostOffs = append(hostOffs, hp.CondOff)
		predOffIndices[i] = oi
	}

	// 2. Scan all blocks in first-use order for `_ib*`, `_sd*`, `_sh*`:
	type offKey struct {
		kind   string
		idx    int
		suffix string
	}
	ibOldToNew := map[int]int{}
	var ibOrder []int
	offSlot := map[offKey]int{}
	allocSlot := func(k offKey, byteOff int) int {
		if oi, ok := offSlot[k]; ok {
			return oi
		}
		oi := len(hostOffs)
		offSlot[k] = oi
		hostOffs = append(hostOffs, byteOff)
		return oi
	}

	scanLine := func(ln string) {
		for _, m := range reSwiftStageTok.FindAllStringSubmatch(ln, -1) {
			idx, _ := strconv.Atoi(m[2])
			switch m[1] {
			case "_ib":
				if idx < len(sc.ibSpecs) {
					if _, ok := ibOldToNew[idx]; !ok {
						ibOldToNew[idx] = len(ibOrder)
						ibOrder = append(ibOrder, idx)
					}
				}
			case "_sd":
				if idx < len(sc.dAtoms) {
					allocSlot(offKey{kind: "_sd", idx: idx}, sc.dimOffsets[sc.dAtoms[idx]])
				}
			case "_sh":
				if idx < len(sc.hSpecs) {
					hs := sc.hSpecs[idx]
					switch m[3] {
					case "":
						allocSlot(offKey{kind: "_sh", idx: idx, suffix: ""}, hs.valOff)
					case "_flt":
						allocSlot(offKey{kind: "_sh", idx: idx, suffix: "_flt"}, hs.fltOff)
					case "_eflt":
						allocSlot(offKey{kind: "_sh", idx: idx, suffix: "_eflt"}, hs.efltOff)
					}
				}
			}
		}
	}
	for _, blk := range blocks {
		for _, ln := range *blk {
			scanLine(ln)
		}
	}

	// Metal enforces a hard limit of 31 buffer arguments (`[[buffer(0)]]..[[buffer(30)]]`).
	// If binding `device const int* _offs` would exceed slot 30, inline literal byte offsets
	// directly into `(_hs + <byteOff>)` and omit `_offs` so total buffer bindings stay <= 30.
	offsSlot := bufBaseSlot + len(ibOrder) + extraFixedSlots
	inlineOffs := len(hostOffs) > 0 && offsSlot > 30
	offExpr := func(oi int) string {
		if inlineOffs {
			return strconv.Itoa(hostOffs[oi])
		}
		return fmt.Sprintf("_offs[%d]", oi)
	}

	var predParts []string
	for i, hp := range sc.hostPreds {
		oe := offExpr(predOffIndices[i])
		if hp.Negate {
			predParts = append(predParts, fmt.Sprintf("((*(device const uchar*)(_hs + %s)) == 0u)", oe))
		} else {
			predParts = append(predParts, fmt.Sprintf("((*(device const uchar*)(_hs + %s)) != 0u)", oe))
		}
	}
	if len(predParts) > 0 {
		predExpr = strings.Join(predParts, " && ")
	}

	// 3. Rewrite every block with canonical buffer names and `(*(device [const] T*)(_hs + <offExpr>))`:
	for bi, blk := range blocks {
		qual := "device const "
		if mutableBlocks[bi] {
			qual = "device "
		}
		lines := *blk
		for li, ln := range lines {
			lines[li] = reSwiftStageTok.ReplaceAllStringFunc(ln, func(tok string) string {
				m := reSwiftStageTok.FindStringSubmatch(tok)
				if m == nil {
					return tok
				}
				idx, _ := strconv.Atoi(m[2])
				switch m[1] {
				case "_ib":
					if nIdx, ok := ibOldToNew[idx]; ok {
						return fmt.Sprintf("_ib%d%s", nIdx, m[3])
					}
				case "_sd":
					if oi, ok := offSlot[offKey{kind: "_sd", idx: idx}]; ok {
						return fmt.Sprintf("(*(device const int*)(_hs + %s))", offExpr(oi))
					}
				case "_sh":
					if idx < len(sc.hSpecs) {
						hs := sc.hSpecs[idx]
						if oi, ok := offSlot[offKey{kind: "_sh", idx: idx, suffix: m[3]}]; ok {
							oe := offExpr(oi)
							switch m[3] {
							case "":
								return fmt.Sprintf("(*(%s%s*)(_hs + %s))", qual, hs.valType, oe)
							case "_flt":
								return fmt.Sprintf("(*(%suint*)(_hs + %s))", qual, oe)
							case "_eflt":
								return fmt.Sprintf("(*(%s%s*)(_hs + %s))", qual, hs.efltType, oe)
							}
						}
					}
				}
				return tok
			})
		}
	}

	// 4. Emit canonical buffer parameter declarations and corresponding bound `BufID`s:
	for newIdx, oldIdx := range ibOrder {
		ibs := sc.ibSpecs[oldIdx]
		mslBufParams = append(mslBufParams, fmt.Sprintf("    device const %s* _ib%d [[buffer(%d)]],", ibs.mslType, newIdx, bufBaseSlot+newIdx))
		usedBufIDs = append(usedBufIDs, ibs.bufID)
	}
	if inlineOffs {
		hostOffs = nil
	}
	return predExpr, mslBufParams, usedBufIDs, hostOffs
}

func (b *swiftMetalModuleBuilder) preambleMetalSource(c *ast.Corpus) string {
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
	return msl.String()
}

func (b *swiftMetalModuleBuilder) finishMetalSource(c *ast.Corpus) string {
	var msl strings.Builder
	msl.WriteString(b.preambleMetalSource(c))
	for _, ks := range b.kernels {
		msl.WriteString("\n" + ks + "\n")
	}
	return msl.String()
}

func emitZeroLenShift3DFaultLinesMetal(views []*LayBufView, hvExpr func(string) string, faultAtomicPtr string) []string {
	var lines []string
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewShift3D:
			dh := hvExpr(v.DimsHostVar)
			dl := hvExpr(v.DeltaHostVar)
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

func emitActiveLenShift3DFaultLinesMetal(views []*LayBufView, lenExpr string, hvExpr func(string) string, faultAtomicPtr string) []string {
	var lines []string
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewShift3D:
			dh := hvExpr(v.DimsHostVar)
			dl := hvExpr(v.DeltaHostVar)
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

// Conservative Metal thread-stack budget for run-local `_hl*` temporaries inside a fused
// 1-thread `LayStmtHost` kernel. Any single temp exceeding `swiftMaxHostLocalVarBytes` or
// pushing a fused kernel past `swiftMaxHostRunStackBytes` stays in `_hostBuf`.
const (
	swiftMaxHostLocalVarBytes = 1024
	swiftMaxHostRunStackBytes = 4096
)

func applySwiftHostStackBudget(plan *LayKernelPlan, escaping map[string]bool) {
	var walk func(stmts []LayStmt)
	walk = func(stmts []LayStmt) {
		for i := 0; i < len(stmts); {
			if stmts[i].Kind == LayStmtHost {
				j := i + 1
				for j < len(stmts) && stmts[j].Kind == LayStmtHost {
					j++
				}
				usedStack := 0
				seenLocal := map[string]bool{}
				for k := i; k < j; k++ {
					ohv := stmts[k].OutHostVar
					if ohv == "" || escaping[ohv] || seenLocal[ohv] {
						continue
					}
					shC := DefaultConcreteShape(plan.HostShapes[ohv])
					sz, _ := LayElemLayout(shC, TargetMetal)
					varBytes := sz + 4
					if isCompositeHostFaultShape(shC) {
						varBytes += 4 * hostFaultWordCount(shC)
					}
					if varBytes > swiftMaxHostLocalVarBytes || usedStack+varBytes > swiftMaxHostRunStackBytes {
						escaping[ohv] = true
						continue
					}
					seenLocal[ohv] = true
					usedStack += varBytes
				}
				i = j
				continue
			}
			st := stmts[i]
			i++
			walk(st.ThenStmts)
			walk(st.ElseStmts)
			walk(st.KrylovOpStmts)
			walk(st.KrylovPreStmts)
			walk(st.convAllStepStmts())
			walk(st.EvolveStepStmts)
			walk(st.EvolveBwdStepStmts)
		}
	}
	walk(plan.Stmts)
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

	// 2. Compute deterministic GPU-resident host-state byte offsets for escaping host vars only
	// (run-local `LayStmtHost` temps within Metal's thread-stack budget live on the thread stack,
	// while large or over-budget temps stay in `_hostBuf` so module init never overflows stack space):
	escapingHostVar := computeLayEscapingHostVarsWithMinRun(plan, 1)
	applySwiftHostStackBudget(plan, escapingHostVar)
	hsName := fnName + "_hs_t"
	dimOffsets := map[string]int{}
	valOffsets := map[string]int{}
	valBytes := map[string]int{}
	fltOffsets := map[string]int{}
	efltOffsets := map[string]int{}
	efltBytes := map[string]int{}
	curOff := 0
	maxAlign := 4
	allocOff := func(sz, al int) int {
		if al < 1 {
			al = 1
		}
		if al > maxAlign {
			maxAlign = al
		}
		aligned := alignUpInt(curOff, al)
		curOff = aligned + sz
		return aligned
	}
	for _, dp := range plan.DimParams {
		dimOffsets[dp] = allocOff(4, 4)
	}
	for _, hv := range hostVarKeys {
		if !escapingHostVar[hv] {
			continue
		}
		shC := DefaultConcreteShape(plan.HostShapes[hv])
		sz, al := LayElemLayout(shC, TargetMetal)
		if sz > 0 {
			b.mslReg.cType(shC)
			valOffsets[hv] = allocOff(sz, al)
			valBytes[hv] = sz
		} else {
			valOffsets[hv] = -1
			valBytes[hv] = 0
		}
		fltOffsets[hv] = allocOff(4, 4)
		if isCompositeHostFaultShape(shC) {
			b.mslReg.faultType(shC)
			efSz := 4 * hostFaultWordCount(shC)
			efltOffsets[hv] = allocOff(efSz, 4)
			efltBytes[hv] = efSz
		} else {
			efltOffsets[hv] = -1
			efltBytes[hv] = 0
		}
	}
	if curOff == 0 {
		allocOff(4, 4)
	}
	totalHSBytes := alignUpInt(curOff, maxAlign)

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
	seenLocalStage := map[string]bool{}
	hasHostSync := false
	addDedupLocal := func(kName, codeWithPlaceholder string, constDecls []string) string {
		canon := b.addDedupKernel(kName, codeWithPlaceholder, constDecls)
		if !seenLocalStage[canon] {
			seenLocalStage[canon] = true
			localStages = append(localStages, canon)
		}
		return canon
	}
	addDedupLocalPair := func(kBase, combinedWithPlaceholder string, constDecls []string) (string, string) {
		p1, p2 := b.addDedupKernelPair(kBase, combinedWithPlaceholder, constDecls)
		if !seenLocalStage[p1] {
			seenLocalStage[p1] = true
			localStages = append(localStages, p1)
		}
		if !seenLocalStage[p2] {
			seenLocalStage[p2] = true
			localStages = append(localStages, p2)
		}
		return p1, p2
	}
	addDedupLocalTriple := func(kBase, combinedWithPlaceholder string, constDecls []string) (string, string, string) {
		p1, p2, pt := b.addDedupKernelTriple(kBase, combinedWithPlaceholder, constDecls)
		for _, nm := range []string{p1, p2, pt} {
			if !seenLocalStage[nm] {
				seenLocalStage[nm] = true
				localStages = append(localStages, nm)
			}
		}
		return p1, p2, pt
	}

	stageCounter := 0

	// If any `DimParams` appear in `plan.DimHostVars`, emit a tiny 1-thread init stage copying `dim_<dp>` into `<hv>`:
	if len(plan.DimHostVars) > 0 {
		var dOffs []int
		var dLines []string
		for _, dp := range plan.DimParams {
			if hv, ok := plan.DimHostVars[dp]; ok {
				di := len(dOffs)
				dOffs = append(dOffs, dimOffsets[dp], valOffsets[hv], fltOffsets[hv])
				dLines = append(dLines, fmt.Sprintf("    (*(device int*)(_hs + _offs[%d])) = (*(device const int*)(_hs + _offs[%d]));", di+1, di))
				dLines = append(dLines, fmt.Sprintf("    (*(device uint*)(_hs + _offs[%d])) = 0u;", di+2))
			}
		}
		if len(dOffs) > 0 {
			stageCounter++
			kName := fmt.Sprintf("%s_dinit_%d", fnName, stageCounter)
			var ks strings.Builder
			fmt.Fprintf(&ks, "kernel void %s(\n    device uchar* _hs [[buffer(0)]],\n    device atomic_uint* fault_bits [[buffer(1)]],\n    device const int* _offs [[buffer(2)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", swiftStagePlaceholder)
			ks.WriteString("    (void)fault_bits;\n    if (gid >= 1u) return;\n")
			for _, ln := range dLines {
				ks.WriteString(ln + "\n")
			}
			ks.WriteString("}")
			canon := addDedupLocal(kName, ks.String(), nil)
			dispatches = append(dispatches, swiftStageDispatch{
				Kind:            swiftStageHost1Thread,
				PSOName:         canon,
				HostOffsByteOff: b.internHostOffs(dOffs),
			})
		}
	}

	var emitStmts func(stmts []LayStmt, hostPreds []swiftHostPred) error
	emitStmts = func(stmts []LayStmt, hostPreds []swiftHostPred) error {
		for idx := 0; idx < len(stmts); idx++ {
			st := stmts[idx]
			switch st.Kind {
			case LayStmtHost:
				// Fuse contiguous runs of `LayStmtHost` statements into a single 1-thread Metal kernel
				// with run-local stack temps and offset-parameterized `_hs` accesses so identical runs deduplicate!
				endIdx := idx + 1
				for endIdx < len(stmts) && stmts[endIdx].Kind == LayStmtHost {
					endIdx++
				}
				stageCounter++
				kName := fmt.Sprintf("%s_host_%d", fnName, stageCounter)
				sc := newSwiftStageCanon(plan, b.mslReg, dimOffsets, valOffsets, fltOffsets, efltOffsets, hostPreds)

				localName := map[string]string{}
				var localDecls []string
				for hIdx := idx; hIdx < endIdx; hIdx++ {
					ohv := stmts[hIdx].OutHostVar
					if escapingHostVar[ohv] {
						continue
					}
					if _, exists := localName[ohv]; exists {
						continue
					}
					ln := fmt.Sprintf("_hl%d", len(localName))
					localName[ohv] = ln
					shC := DefaultConcreteShape(plan.HostShapes[ohv])
					if sz, _ := LayElemLayout(shC, TargetMetal); sz > 0 {
						localDecls = append(localDecls, fmt.Sprintf("    %s %s = {};", b.mslReg.cType(shC), ln))
					}
					localDecls = append(localDecls, fmt.Sprintf("    uint %s_flt = 0u;", ln))
					if isCompositeHostFaultShape(shC) {
						localDecls = append(localDecls, fmt.Sprintf("    %s %s_eflt = {};", b.mslReg.faultType(shC), ln))
					}
				}
				runHVExpr := func(hv string) string {
					if ln, ok := localName[hv]; ok {
						return ln
					}
					return sc.hvExpr(hv)
				}

				type hostSubComp struct {
					constLines []string
					lines      []string
				}
				subs := make([]hostSubComp, 0, endIdx-idx)
				var allConstDecls []string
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
					comp.fnName = fmt.Sprintf("%s_sub%d", swiftStagePlaceholder, hIdx-idx)
					comp.knownConsts = peRes.KnownConsts
					env := &symEnv{vars: make(map[string]SymVal)}
					for i, hv := range hst.HostInVars {
						he := runHVExpr(hv)
						env.vars[hv] = readHostVarSym(comp, he, he+"_flt", he+"_eflt", peShapes[i])
					}
					for _, bc := range hst.HostBufCaps {
						bLen := layDimShaderExprWithMap(comp, bc.Dim, runHVExpr, sc.dimExpr)
						elSh := bc.ElemShape
						bName := sc.bufExpr(bc.BufID)
						env.vars[bc.VarName] = SymVal{
							Kind:  KindArray,
							Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
							Arr: &SymArray{
								LenExpr:   bLen,
								ElemShape: elSh,
								ElemAt: func(cc *compiler, ix string) (SymVal, error) {
									return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bName, ix), bLen, elSh), nil
								},
							},
						}
					}
					resSym, err := comp.evalBody(peRes.Body, env)
					if err != nil {
						return err
					}
					ov := runHVExpr(hst.OutHostVar)
					if err := writeHostVarSym(comp, ov, ov+"_flt", ov+"_eflt", resSym, outConcrete); err != nil {
						return err
					}
					if comp.usesDF64 || comp.hasHoistedDF64 {
						b.usesDF64 = true
					}
					allConstDecls = append(allConstDecls, comp.fileConstDecls...)
					subs = append(subs, hostSubComp{constLines: comp.constLines, lines: comp.lines})
				}

				blocks := make([]*[]string, 0, len(subs)*2)
				muts := make([]bool, 0, len(subs)*2)
				for si := range subs {
					blocks = append(blocks, &subs[si].constLines, &subs[si].lines)
					muts = append(muts, true, true)
				}
				predExpr, mslBufParams, usedBufIDs, hostOffs := sc.finalize(blocks, muts, 1, 1)

				var ks strings.Builder
				fmt.Fprintf(&ks, "kernel void %s(\n    device uchar* _hs [[buffer(0)]],\n", swiftStagePlaceholder)
				for _, bp := range mslBufParams {
					ks.WriteString(bp + "\n")
				}
				bufIdx := 1 + len(mslBufParams)
				fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				if len(hostOffs) > 0 {
					fmt.Fprintf(&ks, "    device const int* _offs [[buffer(%d)]],\n", bufIdx)
				}
				ks.WriteString("    uint gid [[thread_position_in_grid]]\n) {\n")
				ks.WriteString("    (void)_hs;\n    (void)fault_bits;\n    if (gid >= 1u) return;\n")
				if predExpr != "" {
					fmt.Fprintf(&ks, "    if (!(%s)) return;\n", predExpr)
				}
				for _, dl := range localDecls {
					ks.WriteString(dl + "\n")
				}
				for _, sub := range subs {
					ks.WriteString("    {\n")
					for _, cl := range sub.constLines {
						ks.WriteString("        " + strings.TrimSpace(cl) + "\n")
					}
					for _, ln := range sub.lines {
						ks.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
					}
					ks.WriteString("    }\n")
				}
				ks.WriteString("}")
				canon := addDedupLocal(kName, ks.String(), allConstDecls)
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:            swiftStageHost1Thread,
					PSOName:         canon,
					BufIDs:          usedBufIDs,
					HostOffsByteOff: b.internHostOffs(hostOffs),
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
				comp.fnName = swiftStagePlaceholder
				sc := newSwiftStageCanon(plan, b.mslReg, dimOffsets, valOffsets, fltOffsets, efltOffsets, hostPreds)
				physBufs := collectViewPhysBufs(views, st.BufCaps)
				sc.registerPhysBufs(physBufs)

				var resSym SymVal
				if st.Kind == LayStmtMatView {
					resSym, err = readLayViewElemSymWithMap(comp, b.mslReg, st.SrcView, "((int)gid)", "_stage_n", sc.hvExpr, sc.bufExpr, sc.dimExpr)
					if err != nil {
						return err
					}
				} else {
					env := &symEnv{vars: make(map[string]SymVal)}
					for i, bp := range st.BlockPars {
						vs, vErr := readLayViewElemSymWithMap(comp, b.mslReg, views[i], "((int)gid)", "_stage_n", sc.hvExpr, sc.bufExpr, sc.dimExpr)
						if vErr != nil {
							return vErr
						}
						env.vars[bp] = vs
					}
					for i, hc := range st.HostCaps {
						he := sc.hvExpr(hc)
						env.vars[layHostCapParam(hc)] = readHostVarSym(comp, he, he+"_flt", he+"_eflt", st.HostCapShapes[i])
					}
					for _, bc := range st.BufCaps {
						bLen := layDimShaderExprWithMap(comp, bc.Dim, sc.hvExpr, sc.dimExpr)
						elSh := bc.ElemShape
						bName := sc.bufExpr(bc.BufID)
						env.vars[bc.VarName] = SymVal{
							Kind:  KindArray,
							Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
							Arr: &SymArray{
								LenExpr:   bLen,
								ElemShape: elSh,
								ElemAt: func(cc *compiler, idx string) (SymVal, error) {
									return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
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
				comp.emitThreadFaultCommit(faults, sc.canonPhysBufs...)
				if comp.usesDF64 || comp.hasHoistedDF64 {
					b.usesDF64 = true
				}

				zeroLenLines := emitZeroLenShift3DFaultLinesMetal(views, sc.hvExpr, "fault_bits")
				outSlotCount := 0
				if outSz > 0 {
					outSlotCount = 1
				}
				predExpr, mslBufParams, usedBufIDs, hostOffs := sc.finalize(
					[]*[]string{&zeroLenLines, &comp.constLines, &comp.lines},
					[]bool{false, false, false},
					0,
					outSlotCount+3,
				)

				var ks strings.Builder
				fmt.Fprintf(&ks, "kernel void %s(\n", swiftStagePlaceholder)
				for _, bp := range mslBufParams {
					ks.WriteString(bp + "\n")
				}
				bufIdx := len(mslBufParams)
				var outBufIDs []string
				if outSz > 0 {
					fmt.Fprintf(&ks, "    device %s* out_buf [[buffer(%d)]],\n", b.mslReg.cType(st.OutElemShape), bufIdx)
					outBufIDs = append(outBufIDs, st.OutBufID)
					bufIdx++
				}
				fmt.Fprintf(&ks, "    device const uchar* _hs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    constant int& _stage_n [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				if len(hostOffs) > 0 {
					fmt.Fprintf(&ks, "    device const int* _offs [[buffer(%d)]],\n", bufIdx)
				}
				ks.WriteString("    uint gid [[thread_position_in_grid]]\n) {\n")
				ks.WriteString("    (void)_hs;\n")
				if predExpr != "" {
					fmt.Fprintf(&ks, "    if (!(%s)) return;\n", predExpr)
				}
				ks.WriteString("    if (_stage_n < 0) { if (gid == 0u) atomic_fetch_or_explicit(fault_bits, LAM_FAULT_OOB, memory_order_relaxed); return; }\n")
				ks.WriteString("    if (_stage_n == 0) {\n        if (gid == 0u) {\n")
				for _, zl := range zeroLenLines {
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
				canon := addDedupLocal(kName, ks.String(), comp.fileConstDecls)
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:            swiftStage1D,
					PSOName:         canon,
					BufIDs:          usedBufIDs,
					OutBufIDs:       outBufIDs,
					HostOffsByteOff: b.internHostOffs(hostOffs),
					Dim:             st.OutDim,
				})

			case LayStmtUnzip:
				for j, bid := range st.UnzipBufIDs {
					ensureScratch(bid, st.UnzipElemShapes[j], st.OutDim)
				}
				stageCounter++
				kName := fmt.Sprintf("%s_unz%d", fnName, stageCounter)
				comp := newCompiler(plan.Corpus, TargetMetal)
				comp.fnName = swiftStagePlaceholder
				views := []*LayBufView{st.SrcView}
				sc := newSwiftStageCanon(plan, b.mslReg, dimOffsets, valOffsets, fltOffsets, efltOffsets, hostPreds)
				physBufs := collectViewPhysBufs(views, nil)
				sc.registerPhysBufs(physBufs)

				elSym, err := readLayViewElemSymWithMap(comp, b.mslReg, st.SrcView, "((int)gid)", "_stage_n", sc.hvExpr, sc.bufExpr, sc.dimExpr)
				if err != nil {
					return err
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
						if err := writeSymToTypedLVal(comp, fmt.Sprintf("out_%d[gid]", j), parts[j], st.UnzipElemShapes[j], &faults); err != nil {
							return err
						}
					} else if parts[j].FaultExpr != "" {
						faults = append(faults, parts[j].FaultExpr)
					}
				}
				comp.emitThreadFaultCommit(faults, sc.canonPhysBufs...)
				if comp.usesDF64 || comp.hasHoistedDF64 {
					b.usesDF64 = true
				}

				zeroLenLines := emitZeroLenShift3DFaultLinesMetal(views, sc.hvExpr, "fault_bits")
				unzOutCount := 0
				for j := range st.UnzipBufIDs {
					if sz, _ := LayElemLayout(st.UnzipElemShapes[j], TargetMetal); sz > 0 {
						unzOutCount++
					}
				}
				predExpr, mslBufParams, usedBufIDs, hostOffs := sc.finalize(
					[]*[]string{&zeroLenLines, &comp.constLines, &comp.lines},
					[]bool{false, false, false},
					0,
					unzOutCount+3,
				)

				var ks strings.Builder
				fmt.Fprintf(&ks, "kernel void %s(\n", swiftStagePlaceholder)
				for _, bp := range mslBufParams {
					ks.WriteString(bp + "\n")
				}
				bufIdx := len(mslBufParams)
				var outBufIDs []string
				for j, bid := range st.UnzipBufIDs {
					if sz, _ := LayElemLayout(st.UnzipElemShapes[j], TargetMetal); sz > 0 {
						fmt.Fprintf(&ks, "    device %s* out_%d [[buffer(%d)]],\n", b.mslReg.cType(st.UnzipElemShapes[j]), j, bufIdx)
						outBufIDs = append(outBufIDs, bid)
						bufIdx++
					}
				}
				fmt.Fprintf(&ks, "    device const uchar* _hs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    constant int& _stage_n [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				if len(hostOffs) > 0 {
					fmt.Fprintf(&ks, "    device const int* _offs [[buffer(%d)]],\n", bufIdx)
				}
				ks.WriteString("    uint gid [[thread_position_in_grid]]\n) {\n")
				ks.WriteString("    (void)_hs;\n")
				if predExpr != "" {
					fmt.Fprintf(&ks, "    if (!(%s)) return;\n", predExpr)
				}
				ks.WriteString("    if (_stage_n < 0) { if (gid == 0u) atomic_fetch_or_explicit(fault_bits, LAM_FAULT_OOB, memory_order_relaxed); return; }\n")
				ks.WriteString("    if (_stage_n == 0) {\n        if (gid == 0u) {\n")
				for _, zl := range zeroLenLines {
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
				canon := addDedupLocal(kName, ks.String(), comp.fileConstDecls)
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:            swiftStage1D,
					PSOName:         canon,
					BufIDs:          usedBufIDs,
					OutBufIDs:       outBufIDs,
					HostOffsByteOff: b.internHostOffs(hostOffs),
					Dim:             st.OutDim,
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
				stateTy, combineFn, stateDecl, stateDF64 := emitFoldStateStructAndCombiner(fp, TargetMetal, swiftStagePlaceholder)
				if stateDF64 {
					b.usesDF64 = true
				}
				tgSize, maxGroups := LayFoldTreeDims(fp)
				sc := newSwiftStageCanon(plan, b.mslReg, dimOffsets, valOffsets, fltOffsets, efltOffsets, hostPreds)
				sc.registerPhysBufs(collectViewPhysBufs(st.Views, st.BufCaps))

				comp := newCompiler(peRes.Corpus, TargetMetal)
				comp.fnName = swiftStagePlaceholder + "_p1"
				comp.knownConsts = peRes.KnownConsts
				elSym, err := readLayViewElemSymWithMap(comp, b.mslReg, view, "_i", "_rargs.x", sc.hvExpr, sc.bufExpr, sc.dimExpr)
				if err != nil {
					return err
				}
				env := &symEnv{vars: map[string]SymVal{fp.ElemParam: elSym}}
				for i, hc := range st.HostCaps {
					he := sc.hvExpr(hc)
					env.vars[layHostCapParam(hc)] = readHostVarSym(comp, he, he+"_flt", he+"_eflt", st.HostCapShapes[i])
				}
				for _, bc := range st.BufCaps {
					bLen := layDimShaderExprWithMap(comp, bc.Dim, sc.hvExpr, sc.dimExpr)
					elSh := bc.ElemShape
					bName := sc.bufExpr(bc.BufID)
					env.vars[bc.VarName] = SymVal{
						Kind:  KindArray,
						Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
						Arr: &SymArray{
							LenExpr:   bLen,
							ElemShape: elSh,
							ElemAt: func(cc *compiler, idx string) (SymVal, error) {
								return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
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
				elemFaults = append(elemFaults, comp.viewFaults...)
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

				// Pass 2 root combine + store directly into `_hs` at `OutHostVar`:
				outSz, _ := LayElemLayout(st.AccShape, TargetMetal)
				compP2 := newCompiler(plan.Corpus, TargetMetal)
				initExpr := sc.hvExpr(st.InitHostVar)
				outExpr := sc.hvExpr(st.OutHostVar)
				var initScalars []SymVal
				if outSz > 0 {
					initSym := readTypedLValToSym(compP2, initExpr, st.AccShape)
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
				p2Faults = append(p2Faults, initExpr+"_flt")
				if outSz > 0 {
					if err := writeSymToTypedLVal(compP2, outExpr, finalSym, st.AccShape, &p2Faults); err != nil {
						return err
					}
				}
				p2Flt := compP2.orFaultExprs(p2Faults...)
				if p2Flt == "" {
					p2Flt = "0u"
				}
				compP2.emit("uint _out_f = %s | atomic_load_explicit(fault_bits, memory_order_relaxed);", p2Flt)
				compP2.emit("%s_flt = _out_f;", outExpr)
				if isCompositeHostFaultShape(st.AccShape) {
					compP2.emit("%s_eflt.top = _out_f;", outExpr)
				}
				compP2.emit("if (_out_f != 0u) atomic_fetch_or_explicit(fault_bits, _out_f, memory_order_relaxed);")
				if compP2.usesDF64 {
					b.usesDF64 = true
				}

				negLenLine := []string{outExpr + "_flt = LAM_FAULT_OOB;"}
				zeroLenLines := emitZeroLenShift3DFaultLinesMetal([]*LayBufView{view}, sc.hvExpr, "fault_bits")
				predExpr, mslBufParams, usedBufIDs, hostOffs := sc.finalize(
					[]*[]string{&comp.constLines, &comp.lines, &negLenLine, &zeroLenLines, &compP2.constLines, &compP2.lines},
					[]bool{false, false, true, true, true, true},
					0,
					5,
				)

				// Emit combined `_p1` + `_p2` with placeholder prefix for pair deduplication:
				p1Name := swiftStagePlaceholder + "_p1"
				p2Name := swiftStagePlaceholder + "_p2"
				var combined strings.Builder
				combined.WriteString(stateDecl + "\n\n")
				fmt.Fprintf(&combined, "kernel void %s(\n", p1Name)
				for _, bp := range mslBufParams {
					combined.WriteString(bp + "\n")
				}
				bufIdx := len(mslBufParams)
				fmt.Fprintf(&combined, "    device %s* part_acc [[buffer(%d)]],\n", stateTy, bufIdx)
				bufIdx++
				fmt.Fprintf(&combined, "    device uchar* part_act [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&combined, "    device const uchar* _hs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&combined, "    constant int2& _rargs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&combined, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				if len(hostOffs) > 0 {
					fmt.Fprintf(&combined, "    device const int* _offs [[buffer(%d)]],\n", bufIdx)
				}
				combined.WriteString("    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
				combined.WriteString("    (void)_hs;\n")
				if len(hostOffs) > 0 {
					combined.WriteString("    (void)_offs;\n")
				}
				if predExpr != "" {
					fmt.Fprintf(&combined, "    if (!(%s)) return;\n", predExpr)
				}
				combined.WriteString("    if (_rargs.x <= 0) { if (gid_g == 0u && tid == 0u) part_act[0] = 0u; return; }\n")
				if tgSize > 1 {
					fmt.Fprintf(&combined, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, tgSize, tgSize)
				}
				for _, cl := range comp.constLines {
					combined.WriteString(cl + "\n")
				}
				fmt.Fprintf(&combined, "    int _gIdx = (int)(gid_g * %du + tid);\n", tgSize)
				fmt.Fprintf(&combined, "    int _stride = _rargs.y * %d;\n", tgSize)
				fmt.Fprintf(&combined, "    %s _cur = {};\n    uchar _has = 0u;\n    uint _tf = 0u;\n", stateTy)
				combined.WriteString("    for (int _i = _gIdx; _i < _rargs.x; _i += _stride) {\n")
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
					fmt.Fprintf(&combined, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", tgSize/2)
					combined.WriteString("        if (tid < _half) {\n")
					fmt.Fprintf(&combined, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", combineFn)
					combined.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
					combined.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
					combined.WriteString("    if (tid == 0u) { part_acc[gid_g] = _tg_acc[0]; part_act[gid_g] = _tg_act[0]; }\n}\n\n")
				}

				fmt.Fprintf(&combined, "kernel void %s(\n", p2Name)
				fmt.Fprintf(&combined, "    device const %s* part_acc [[buffer(0)]],\n", stateTy)
				combined.WriteString("    device const uchar* part_act [[buffer(1)]],\n")
				combined.WriteString("    device uchar* _hs [[buffer(2)]],\n")
				combined.WriteString("    constant int2& _rargs [[buffer(3)]],\n")
				combined.WriteString("    device atomic_uint* fault_bits [[buffer(4)]],\n")
				if len(hostOffs) > 0 {
					combined.WriteString("    device const int* _offs [[buffer(5)]],\n")
				}
				combined.WriteString("    uint tid [[thread_position_in_threadgroup]]\n) {\n")
				combined.WriteString("    (void)_hs;\n")
				if len(hostOffs) > 0 {
					combined.WriteString("    (void)_offs;\n")
				}
				if predExpr != "" {
					fmt.Fprintf(&combined, "    if (!(%s)) return;\n", predExpr)
				}
				combined.WriteString("    if (_rargs.x < 0) {\n        if (tid == 0u) { " + negLenLine[0] + " atomic_fetch_or_explicit(fault_bits, LAM_FAULT_OOB, memory_order_relaxed); }\n        return;\n    }\n")
				if maxGroups > 1 {
					fmt.Fprintf(&combined, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, maxGroups, maxGroups)
					combined.WriteString("    if (_rargs.x > 0 && (int)tid < _rargs.y) { _tg_acc[tid] = part_acc[tid]; _tg_act[tid] = part_act[tid]; } else { _tg_act[tid] = 0u; }\n")
					combined.WriteString("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
					fmt.Fprintf(&combined, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", maxGroups/2)
					combined.WriteString("        if (tid < _half) {\n")
					fmt.Fprintf(&combined, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", combineFn)
					combined.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
					combined.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
				}
				combined.WriteString("    if (tid == 0u) {\n")
				combined.WriteString("        if (_rargs.x == 0) {\n")
				for _, zl := range zeroLenLines {
					combined.WriteString("            " + zl + "\n")
				}
				combined.WriteString("        }\n")
				for _, cl := range compP2.constLines {
					combined.WriteString("        " + strings.TrimSpace(cl) + "\n")
				}
				for _, ln := range compP2.lines {
					combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
				}
				combined.WriteString("    }\n}")

				p1Canon, p2Canon := addDedupLocalPair(kBase, combined.String(), comp.fileConstDecls)
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:            swiftStageInject2Pass,
					PSOName:         p1Canon,
					PSO2Name:        p2Canon,
					BufIDs:          usedBufIDs,
					HostOffsByteOff: b.internHostOffs(hostOffs),
					Dim:             view.Dim,
					TGSize:          tgSize,
					MaxGroups:       maxGroups,
					StateBytes:      16 * (len(fp.Rules) + 1),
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
				stateTy, addFn, stateDecl, leafKinds, stateDF64 := emitAdditiveStateStruct(st.AccShape, TargetMetal, swiftStagePlaceholder)
				if stateDF64 {
					b.usesDF64 = true
				}
				views := []*LayBufView{st.OuterView, st.InnerView}
				tgSize, maxSplitK := LayReduce2DTreeDims(st.AccShape)
				tp := planMetalReduce2DTiling(st.OuterView, st.InnerView, outerElem, innerElem, swiftStagePlaceholder)
				if tp.OuterDF64 || (tp.UseTiled && tp.InnerDF64) {
					b.usesDF64 = true
				}
				sc := newSwiftStageCanon(plan, b.mslReg, dimOffsets, valOffsets, fltOffsets, efltOffsets, hostPreds)
				sc.registerPhysBufs(collectViewPhysBufs(views, st.BufCaps))

				var compOuter, compInner, compBody *compiler
				if tp.UseTiled {
					compOuter = newCompiler(peRes.Corpus, TargetMetal)
					compOuter.fnName = swiftStagePlaceholder + "_outer"
					compOuter.knownConsts = peRes.KnownConsts
					mSymRaw, err := readLayViewElemSymWithMap(compOuter, b.mslReg, st.OuterView, "_m", "_rargs.x", sc.hvExpr, sc.bufExpr, sc.dimExpr)
					if err != nil {
						return err
					}
					if compOuter.lazyViewErr != nil {
						return compOuter.lazyViewErr
					}
					outerLeaves, outerTopFaults, outerFaultMask, err := flattenWorkStructLeaves(compOuter, mSymRaw, outerElem)
					if err != nil {
						return err
					}
					if len(outerFaultMask) > 0 {
						tp.OuterFaultMask = outerFaultMask
						tp.OuterTy, tp.OuterDecl, tp.OuterLeaves, tp.OuterBytes, tp.OuterDF64 =
							emitPackedMetalWorkStructWithFaults(outerElem, swiftStagePlaceholder+"_outer", outerFaultMask)
						if tp.OuterBytes > metalReduce2DMaxOuterBytes {
							tp.UseTiled = false
						}
					}

					if tp.UseTiled {
						compInner = newCompiler(peRes.Corpus, TargetMetal)
						compInner.fnName = swiftStagePlaceholder + "_inner"
						compInner.knownConsts = peRes.KnownConsts
						compInner.nextConstID = compOuter.nextConstID
						var innerLeaves []SymVal
						var innerTopFaults []string
						if !tp.InnerIsRange {
							pSymRaw, err := readLayViewElemSymWithMap(compInner, b.mslReg, st.InnerView, "_pLoad", "_rargs.y", sc.hvExpr, sc.bufExpr, sc.dimExpr)
							if err != nil {
								return err
							}
							if compInner.lazyViewErr != nil {
								return compInner.lazyViewErr
							}
							var innerFaultMask []bool
							innerLeaves, innerTopFaults, innerFaultMask, err = flattenWorkStructLeaves(compInner, pSymRaw, innerElem)
							if err != nil {
								return err
							}
							if len(innerFaultMask) > 0 {
								tp.InnerFaultMask = innerFaultMask
								tp.InnerTy, tp.InnerDecl, tp.InnerLeaves, tp.InnerBytes, tp.InnerDF64 =
									emitPackedMetalWorkStructWithFaults(innerElem, swiftStagePlaceholder+"_inner", innerFaultMask)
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
							compBody.fnName = swiftStagePlaceholder + "_pair"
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
								he := sc.hvExpr(hc)
								env.vars[layHostCapParam(hc)] = readHostVarSym(compBody, he, he+"_flt", he+"_eflt", st.HostCapShapes[i])
							}
							for _, bc := range st.BufCaps {
								bLen := layDimShaderExprWithMap(compBody, bc.Dim, sc.hvExpr, sc.dimExpr)
								elSh := bc.ElemShape
								bName := sc.bufExpr(bc.BufID)
								env.vars[bc.VarName] = SymVal{
									Kind:  KindArray,
									Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
									Arr: &SymArray{
										LenExpr:   bLen,
										ElemShape: elSh,
										ElemAt: func(cc *compiler, idx string) (SymVal, error) {
											return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
										},
									},
								}
							}
							pairRes, err := compBody.evalBody(peRes.Body, env)
							if err != nil {
								return err
							}
							var pairLeaves []SymVal
							if err := flattenSymScalars(compBody, pairRes, st.AccShape, &pairLeaves); err != nil {
								return err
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
									b.usesDF64 = true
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
								b.usesDF64 = true
							}
						}
					}
				}
				if !tp.UseTiled {
					compBody = newCompiler(peRes.Corpus, TargetMetal)
					compBody.fnName = swiftStagePlaceholder + "_p1"
					compBody.knownConsts = peRes.KnownConsts
					mSym, err := readLayViewElemSymWithMap(compBody, b.mslReg, st.OuterView, "_m", "_rargs.x", sc.hvExpr, sc.bufExpr, sc.dimExpr)
					if err != nil {
						return err
					}
					pSym, err := readLayViewElemSymWithMap(compBody, b.mslReg, st.InnerView, "_p", "_rargs.y", sc.hvExpr, sc.bufExpr, sc.dimExpr)
					if err != nil {
						return err
					}
					env := &symEnv{vars: map[string]SymVal{
						st.BlockPars[0]: mSym,
						st.BlockPars[1]: pSym,
					}}
					for i, hc := range st.HostCaps {
						he := sc.hvExpr(hc)
						env.vars[layHostCapParam(hc)] = readHostVarSym(compBody, he, he+"_flt", he+"_eflt", st.HostCapShapes[i])
					}
					for _, bc := range st.BufCaps {
						bLen := layDimShaderExprWithMap(compBody, bc.Dim, sc.hvExpr, sc.dimExpr)
						elSh := bc.ElemShape
						bName := sc.bufExpr(bc.BufID)
						env.vars[bc.VarName] = SymVal{
							Kind:  KindArray,
							Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
							Arr: &SymArray{
								LenExpr:   bLen,
								ElemShape: elSh,
								ElemAt: func(cc *compiler, idx string) (SymVal, error) {
									return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
								},
							},
						}
					}
					pairRes, err := compBody.evalBody(peRes.Body, env)
					if err != nil {
						return err
					}
					var pairLeaves []SymVal
					if err := flattenSymScalars(compBody, pairRes, st.AccShape, &pairLeaves); err != nil {
						return err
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
							b.usesDF64 = true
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
						b.usesDF64 = true
					}
				}

				emitSwiftRowStore := func(cc *compiler, dstExpr, actCond, accExpr string, faultToTF bool) error {
					initExpr := sc.hvExpr(st.InitHostVar)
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
						b.usesDF64 = true
					}
					return nil
				}

				// Pass 2 (`int3 _rargs = (mLen, pLen, splitK)`):
				compP2 := newCompiler(plan.Corpus, TargetMetal)
				p2ActCond := "_rargs.y > 0 && _tg_act[0] != 0u"
				p2AccExpr := "_tg_acc[0]"
				if maxSplitK == 1 {
					p2ActCond = "_rargs.y > 0 && part_act[gid_g] != 0u"
					p2AccExpr = "part_acc[gid_g]"
				}
				if err := emitSwiftRowStore(compP2, "out_buf[gid_g]", p2ActCond, p2AccExpr, false); err != nil {
					return err
				}

				var compTiledStore *compiler
				if tp.UseTiled {
					compTiledStore = newCompiler(plan.Corpus, TargetMetal)
					if err := emitSwiftRowStore(compTiledStore, "out_buf[_m]", "_has != 0u", "_cur", true); err != nil {
						return err
					}
				}

				outerZeroLines := emitZeroLenShift3DFaultLinesMetal([]*LayBufView{st.OuterView}, sc.hvExpr, "fault_bits")
				innerZeroLines := emitZeroLenShift3DFaultLinesMetal([]*LayBufView{st.InnerView}, sc.hvExpr, "fault_bits")
				outerActLines := emitActiveLenShift3DFaultLinesMetal([]*LayBufView{st.OuterView}, "_rargs.x", sc.hvExpr, "fault_bits")
				innerZeroLines2 := emitZeroLenShift3DFaultLinesMetal([]*LayBufView{st.InnerView}, sc.hvExpr, "fault_bits")
				var finBlocks []*[]string
				var finMut []bool
				extraSlots := 5
				if tp.UseTiled {
					extraSlots = 6
					finBlocks = []*[]string{
						&compOuter.constLines, &compOuter.lines,
						&compInner.constLines, &compInner.lines,
						&compBody.constLines, &compBody.lines,
						&outerZeroLines, &innerZeroLines, &outerActLines, &innerZeroLines2,
						&compP2.constLines, &compP2.lines,
						&compTiledStore.constLines, &compTiledStore.lines,
					}
					finMut = make([]bool, len(finBlocks))
				} else {
					finBlocks = []*[]string{
						&compBody.constLines, &compBody.lines,
						&outerZeroLines, &innerZeroLines, &outerActLines, &innerZeroLines2,
						&compP2.constLines, &compP2.lines,
					}
					finMut = make([]bool, len(finBlocks))
				}
				predExpr, mslBufParams, usedBufIDs, hostOffs := sc.finalize(finBlocks, finMut, 0, extraSlots)

				// Respect Metal's 31-buffer binding limit (`_tiled` binds 6 fixed buffers + optional `_offs`).
				tiledFixed := 6
				if len(hostOffs) > 0 {
					tiledFixed = 7
				}
				emitTiled := tp.UseTiled && (len(mslBufParams)+tiledFixed <= 31)

				p1Name := swiftStagePlaceholder + "_p1"
				p2Name := swiftStagePlaceholder + "_p2"
				tiledName := swiftStagePlaceholder + "_tiled"
				pairFnName := swiftStagePlaceholder + "_eval_pair"
				var combined strings.Builder
				combined.WriteString(stateDecl + "\n\n")
				if tp.UseTiled && tp.OuterDecl != "" {
					combined.WriteString(tp.OuterDecl + "\n\n")
				}
				if tp.UseTiled && !tp.InnerIsRange && tp.InnerDecl != "" {
					combined.WriteString(tp.InnerDecl + "\n\n")
				}

				var helperFormals, helperCallArgs []string
				if tp.UseTiled {
					bufFormals, bufArgs := stripMSLBufferAttrs(mslBufParams)
					helperFormals = append(helperFormals, bufFormals...)
					helperCallArgs = append(helperCallArgs, bufArgs...)
					helperFormals = append(helperFormals, "device const uchar* _hs")
					helperCallArgs = append(helperCallArgs, "_hs")
					if len(hostOffs) > 0 {
						helperFormals = append(helperFormals, "device const int* _offs")
						helperCallArgs = append(helperCallArgs, "_offs")
					}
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
					combined.WriteString("    (void)_hs;\n")
					if len(hostOffs) > 0 {
						combined.WriteString("    (void)_offs;\n")
					}
					for _, cl := range compBody.constLines {
						combined.WriteString(cl + "\n")
					}
					for _, ln := range compBody.lines {
						combined.WriteString("    " + strings.TrimLeft(ln, " ") + "\n")
					}
					combined.WriteString("    return _el;\n}\n\n")
				}

				fmt.Fprintf(&combined, "kernel void %s(\n", p1Name)
				for _, bp := range mslBufParams {
					combined.WriteString(bp + "\n")
				}
				bufIdx := len(mslBufParams)
				fmt.Fprintf(&combined, "    device %s* part_acc [[buffer(%d)]],\n", stateTy, bufIdx)
				bufIdx++
				fmt.Fprintf(&combined, "    device uchar* part_act [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&combined, "    device const uchar* _hs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&combined, "    constant int3& _rargs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&combined, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				if len(hostOffs) > 0 {
					fmt.Fprintf(&combined, "    device const int* _offs [[buffer(%d)]],\n", bufIdx)
				}
				combined.WriteString("    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
				combined.WriteString("    (void)_hs;\n")
				if len(hostOffs) > 0 {
					combined.WriteString("    (void)_offs;\n")
				}
				if predExpr != "" {
					fmt.Fprintf(&combined, "    if (!(%s)) return;\n", predExpr)
				}
				combined.WriteString("    if (_rargs.x <= 0 || _rargs.y <= 0) { if (gid_g == 0u && tid == 0u) part_act[0] = 0u; return; }\n")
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
				combined.WriteString("    int _m = (int)(gid_g / (uint)_rargs.z);\n    int _tile = (int)(gid_g % (uint)_rargs.z);\n")
				fmt.Fprintf(&combined, "    int _pStart = _tile * %d + (int)tid;\n    int _pStride = _rargs.z * %d;\n", tgSize, tgSize)
				fmt.Fprintf(&combined, "    %s _cur = {};\n    uchar _has = 0u;\n    uint _tf = 0u;\n", stateTy)
				if tp.UseTiled {
					if tp.OuterBytes > 0 {
						fmt.Fprintf(&combined, "    %s _m_val = {};\n", tp.OuterTy)
					}
					combined.WriteString("    if (_pStart < _rargs.y) {\n")
					for _, ln := range compOuter.lines {
						combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
					}
					combined.WriteString("    }\n")
					combined.WriteString("    for (int _p = _pStart; _p < _rargs.y; _p += _pStride) {\n")
					p1Args := append([]string{}, helperCallArgs...)
					if tp.InnerIsRange {
						p1Args = append(p1Args, "_p")
					} else {
						combined.WriteString("        int _pLoad = _p;\n")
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
					combined.WriteString("    for (int _p = _pStart; _p < _rargs.y; _p += _pStride) {\n")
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

				fmt.Fprintf(&combined, "kernel void %s(\n", p2Name)
				fmt.Fprintf(&combined, "    device const %s* part_acc [[buffer(0)]],\n", stateTy)
				combined.WriteString("    device const uchar* part_act [[buffer(1)]],\n")
				fmt.Fprintf(&combined, "    device %s* out_buf [[buffer(2)]],\n", b.mslReg.cType(st.AccShape))
				combined.WriteString("    device const uchar* _hs [[buffer(3)]],\n")
				combined.WriteString("    constant int3& _rargs [[buffer(4)]],\n")
				combined.WriteString("    device atomic_uint* fault_bits [[buffer(5)]],\n")
				if len(hostOffs) > 0 {
					combined.WriteString("    device const int* _offs [[buffer(6)]],\n")
				}
				combined.WriteString("    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
				combined.WriteString("    (void)_hs;\n")
				if len(hostOffs) > 0 {
					combined.WriteString("    (void)_offs;\n")
				}
				if predExpr != "" {
					fmt.Fprintf(&combined, "    if (!(%s)) return;\n", predExpr)
				}
				combined.WriteString("    if (_rargs.x < 0 || _rargs.y < 0) { if (gid_g == 0u && tid == 0u) atomic_fetch_or_explicit(fault_bits, LAM_FAULT_OOB, memory_order_relaxed); return; }\n")
				combined.WriteString("    if (_rargs.x == 0) {\n        if (gid_g == 0u && tid == 0u) {\n")
				for _, zl := range outerZeroLines {
					combined.WriteString("            " + zl + "\n")
				}
				if len(innerZeroLines) > 0 {
					combined.WriteString("            if (_rargs.y == 0) {\n")
					for _, zl := range innerZeroLines {
						combined.WriteString("                " + zl + "\n")
					}
					combined.WriteString("            }\n")
				}
				combined.WriteString("        }\n        return;\n    }\n")
				combined.WriteString("    if ((int)gid_g >= _rargs.x) return;\n")
				if maxSplitK > 1 {
					fmt.Fprintf(&combined, "    threadgroup %s _tg_acc[%d];\n    threadgroup uchar _tg_act[%d];\n", stateTy, maxSplitK, maxSplitK)
					combined.WriteString("    uint _base = gid_g * (uint)_rargs.z;\n")
					combined.WriteString("    if (_rargs.y > 0 && (int)tid < _rargs.z) { _tg_acc[tid] = part_acc[_base + tid]; _tg_act[tid] = part_act[_base + tid]; } else { _tg_act[tid] = 0u; }\n")
					combined.WriteString("    threadgroup_barrier(mem_flags::mem_threadgroup);\n")
					fmt.Fprintf(&combined, "    for (uint _half = %du; _half >= 1u; _half >>= 1u) {\n", maxSplitK/2)
					combined.WriteString("        if (tid < _half) {\n")
					fmt.Fprintf(&combined, "            if (_tg_act[tid] != 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = %s(_tg_acc[tid], _tg_acc[tid + _half]); }\n", addFn)
					combined.WriteString("            else if (_tg_act[tid] == 0u && _tg_act[tid + _half] != 0u) { _tg_acc[tid] = _tg_acc[tid + _half]; _tg_act[tid] = 1u; }\n")
					combined.WriteString("        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n")
				}
				combined.WriteString("    if (tid == 0u) {\n")
				combined.WriteString("        if (_rargs.y == 0 && gid_g == 0u) {\n")
				for _, al := range outerActLines {
					combined.WriteString("            " + al + "\n")
				}
				for _, zl := range innerZeroLines2 {
					combined.WriteString("            " + zl + "\n")
				}
				combined.WriteString("        }\n")
				for _, cl := range compP2.constLines {
					combined.WriteString("        " + strings.TrimSpace(cl) + "\n")
				}
				for _, ln := range compP2.lines {
					combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
				}
				combined.WriteString("    }\n}")

				if emitTiled {
					combined.WriteString("\n\n")
					fmt.Fprintf(&combined, "kernel void %s(\n", tiledName)
					for _, bp := range mslBufParams {
						combined.WriteString(bp + "\n")
					}
					tIdx := len(mslBufParams)
					fmt.Fprintf(&combined, "    device %s* part_acc [[buffer(%d)]],\n", stateTy, tIdx)
					tIdx++
					fmt.Fprintf(&combined, "    device uchar* part_act [[buffer(%d)]],\n", tIdx)
					tIdx++
					fmt.Fprintf(&combined, "    device %s* out_buf [[buffer(%d)]],\n", b.mslReg.cType(st.AccShape), tIdx)
					tIdx++
					fmt.Fprintf(&combined, "    device const uchar* _hs [[buffer(%d)]],\n", tIdx)
					tIdx++
					fmt.Fprintf(&combined, "    constant int3& _rargs [[buffer(%d)]],\n", tIdx)
					tIdx++
					fmt.Fprintf(&combined, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", tIdx)
					tIdx++
					if len(hostOffs) > 0 {
						fmt.Fprintf(&combined, "    device const int* _offs [[buffer(%d)]],\n", tIdx)
					}
					combined.WriteString("    uint tid [[thread_position_in_threadgroup]],\n    uint gid_g [[threadgroup_position_in_grid]]\n) {\n")
					combined.WriteString("    (void)_hs;\n")
					if len(hostOffs) > 0 {
						combined.WriteString("    (void)_offs;\n")
					}
					if predExpr != "" {
						fmt.Fprintf(&combined, "    if (!(%s)) return;\n", predExpr)
					}
					combined.WriteString("    if (_rargs.x <= 0 || _rargs.y <= 0) return;\n")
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
					fmt.Fprintf(&combined, "    uint _nGroupsM = ((uint)_rargs.x + %du) / %du;\n", tp.TileM-1, tp.TileM)
					combined.WriteString("    uint _kTile = gid_g / _nGroupsM;\n    uint _mGroup = gid_g % _nGroupsM;\n")
					fmt.Fprintf(&combined, "    int _m = (int)(_mGroup * %du + tid);\n", tp.TileM)
					combined.WriteString("    uint _tf = 0u;\n")
					if tp.OuterBytes > 0 {
						fmt.Fprintf(&combined, "    %s _m_val = {};\n", tp.OuterTy)
					}
					combined.WriteString("    if (_m < _rargs.x) {\n")
					for _, ln := range compOuter.lines {
						combined.WriteString("        " + strings.TrimLeft(ln, " ") + "\n")
					}
					combined.WriteString("    }\n")
					fmt.Fprintf(&combined, "    %s _cur = {};\n    uchar _has = 0u;\n", stateTy)
					fmt.Fprintf(&combined, "    uint _pBaseStart = _kTile * %du;\n    uint _pBaseStride = (uint)_rargs.z * %du;\n", tp.TileP, tp.TileP)
					combined.WriteString("    for (uint _pBase = _pBaseStart; _pBase < (uint)_rargs.y; _pBase += _pBaseStride) {\n")
					if !tp.InnerIsRange {
						fmt.Fprintf(&combined, "        if (tid < %du) {\n", tp.TileP)
						combined.WriteString("            int _pLoad = (int)(_pBase + tid);\n")
						combined.WriteString("            if (_pLoad < _rargs.y) {\n")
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
					combined.WriteString("        if (_m < _rargs.x) {\n")
					fmt.Fprintf(&combined, "            uint _rem = (uint)_rargs.y - _pBase;\n            uint _tLim = (_rem < %du) ? _rem : %du;\n", tp.TileP, tp.TileP)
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
					combined.WriteString("    if (_m < _rargs.x) {\n")
					combined.WriteString("        if (_rargs.z == 1) {\n")
					for _, cl := range compTiledStore.constLines {
						combined.WriteString("            " + strings.TrimSpace(cl) + "\n")
					}
					for _, ln := range compTiledStore.lines {
						combined.WriteString("            " + strings.TrimLeft(ln, " ") + "\n")
					}
					combined.WriteString("        } else {\n")
					combined.WriteString("            uint _outSlot = (uint)_m * (uint)_rargs.z + _kTile;\n")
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
				var p1Canon, p2Canon, tCanon string
				if emitTiled {
					p1Canon, p2Canon, tCanon = addDedupLocalTriple(kBase, combined.String(), allConstDecls)
				} else {
					p1Canon, p2Canon = addDedupLocalPair(kBase, combined.String(), allConstDecls)
				}
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:            swiftStageReduce2D,
					PSOName:         p1Canon,
					PSO2Name:        p2Canon,
					PSO3Name:        tCanon,
					BufIDs:          usedBufIDs,
					OutBufIDs:       []string{st.OutBufID},
					HostOffsByteOff: b.internHostOffs(hostOffs),
					Dim:             st.OuterView.Dim,
					InnerDim:        st.InnerView.Dim,
					TGSize:          tgSize,
					MaxGroups:       maxSplitK,
					TileM:           tp.TileM,
					TileP:           tp.TileP,
					StateBytes:      8 * (len(leafKinds) + 1),
				})

			case LayStmtIf:
				// Commit condition fault taint on GPU first:
				stageCounter++
				cFltName := fmt.Sprintf("%s_ifcond_%d", fnName, stageCounter)
				scCond := newSwiftStageCanon(plan, b.mslReg, dimOffsets, valOffsets, fltOffsets, efltOffsets, hostPreds)
				condSym := scCond.hvExpr(st.CondHostVar)
				condLines := []string{fmt.Sprintf("    if (%s_flt != 0u) atomic_fetch_or_explicit(fault_bits, %s_flt, memory_order_relaxed);", condSym, condSym)}
				predExpr, _, _, condOffs := scCond.finalize([]*[]string{&condLines}, []bool{true}, 1, 1)
				var cf strings.Builder
				fmt.Fprintf(&cf, "kernel void %s(\n    device uchar* _hs [[buffer(0)]],\n    device atomic_uint* fault_bits [[buffer(1)]],\n    device const int* _offs [[buffer(2)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", swiftStagePlaceholder)
				cf.WriteString("    if (gid >= 1u) return;\n")
				if predExpr != "" {
					fmt.Fprintf(&cf, "    if (!(%s)) return;\n", predExpr)
				}
				cf.WriteString(condLines[0] + "\n}")
				canonCond := addDedupLocal(cFltName, cf.String(), nil)
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:            swiftStageHost1Thread,
					PSOName:         canonCond,
					HostOffsByteOff: b.internHostOffs(condOffs),
				})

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
				if err := emitStmts(st.ThenStmts, thenHostPreds); err != nil {
					return err
				}
				if err := emitStmts(st.ElseStmts, elseHostPreds); err != nil {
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
							scMux := newSwiftStageCanon(plan, b.mslReg, dimOffsets, valOffsets, fltOffsets, efltOffsets, hostPreds)
							cExpr := scMux.hvExpr(st.CondHostVar)
							muxLines := []string{fmt.Sprintf("    out_buf[gid] = (%s != 0u) ? then_buf[gid] : else_buf[gid];", cExpr)}
							mPredExpr, _, _, mOffs := scMux.finalize([]*[]string{&muxLines}, []bool{false}, 0, 6)
							var ms strings.Builder
							fmt.Fprintf(&ms, "kernel void %s(\n    device const %s* then_buf [[buffer(0)]],\n    device const %s* else_buf [[buffer(1)]],\n    device %s* out_buf [[buffer(2)]],\n    device const uchar* _hs [[buffer(3)]],\n    constant int& _stage_n [[buffer(4)]],\n    device atomic_uint* fault_bits [[buffer(5)]],\n    device const int* _offs [[buffer(6)]],\n    uint gid [[thread_position_in_grid]]\n) {\n",
								swiftStagePlaceholder, cTy, cTy, cTy)
							ms.WriteString("    (void)fault_bits;\n")
							if mPredExpr != "" {
								fmt.Fprintf(&ms, "    if (!(%s)) return;\n", mPredExpr)
							}
							ms.WriteString("    if ((int)gid >= _stage_n) return;\n")
							ms.WriteString(muxLines[0] + "\n}")
							canonMux := addDedupLocal(mName, ms.String(), nil)
							dispatches = append(dispatches, swiftStageDispatch{
								Kind:            swiftStageIfMuxBuf1D,
								PSOName:         canonMux,
								BufIDs:          []string{bs.ThenID, bs.ElseID},
								OutBufIDs:       []string{bs.OutID},
								HostOffsByteOff: b.internHostOffs(mOffs),
								Dim:             bs.Dim,
							})
						}
					} else {
						hostMerges = append(hostMerges, bs)
					}
				}
				if len(hostMerges) > 0 {
					stageCounter++
					hmName := fmt.Sprintf("%s_ifhmux_%d", fnName, stageCounter)
					scHM := newSwiftStageCanon(plan, b.mslReg, dimOffsets, valOffsets, fltOffsets, efltOffsets, hostPreds)
					cExpr := scHM.hvExpr(st.CondHostVar)
					var hmLines []string
					for _, bs := range hostMerges {
						outE := scHM.hvExpr(bs.OutID)
						thenE := scHM.hvExpr(bs.ThenID)
						elseE := scHM.hvExpr(bs.ElseID)
						if sz, _ := LayElemLayout(bs.HostShape, TargetMetal); sz > 0 {
							hmLines = append(hmLines, fmt.Sprintf("    %s = (%s != 0u) ? %s : %s;", outE, cExpr, thenE, elseE))
						}
						hmLines = append(hmLines, fmt.Sprintf("    %s_flt = ((%s != 0u) ? %s_flt : %s_flt) | %s_flt;", outE, cExpr, thenE, elseE, cExpr))
						if isCompositeHostFaultShape(bs.HostShape) {
							hmLines = append(hmLines, fmt.Sprintf("    %s_eflt = (%s != 0u) ? %s_eflt : %s_eflt;", outE, cExpr, thenE, elseE))
							hmLines = append(hmLines, fmt.Sprintf("    %s_eflt.top |= %s_flt;", outE, cExpr))
						}
					}
					hmPredExpr, _, _, hmOffs := scHM.finalize([]*[]string{&hmLines}, []bool{true}, 1, 1)
					var hm strings.Builder
					fmt.Fprintf(&hm, "kernel void %s(\n    device uchar* _hs [[buffer(0)]],\n    device atomic_uint* fault_bits [[buffer(1)]],\n    device const int* _offs [[buffer(2)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", swiftStagePlaceholder)
					hm.WriteString("    (void)fault_bits;\n    if (gid >= 1u) return;\n")
					if hmPredExpr != "" {
						fmt.Fprintf(&hm, "    if (!(%s)) return;\n", hmPredExpr)
					}
					for _, ln := range hmLines {
						hm.WriteString(ln + "\n")
					}
					hm.WriteString("}")
					canonHM := addDedupLocal(hmName, hm.String(), nil)
					dispatches = append(dispatches, swiftStageDispatch{
						Kind:            swiftStageHost1Thread,
						PSOName:         canonHM,
						HostOffsByteOff: b.internHostOffs(hmOffs),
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
				krylovPSOs := []string{
					metalKrylovScaleScanName,
					metalKrylovScaleP2Name,
					metalKrylovInitName,
					metalKrylovReduceP2Name,
					metalKrylovFinalizeName,
				}
				if !st.KrylovIsBiCGSTAB {
					krylovPSOs = append(krylovPSOs,
						metalKrylovPcgR0Name,
						metalKrylovPcgZName,
						metalKrylovPcgPapName,
						metalKrylovPcgXRName,
						metalKrylovPcgPName,
					)
				} else {
					krylovPSOs = append(krylovPSOs,
						metalKrylovBicgR0Name,
						metalKrylovBicgCopyName,
						metalKrylovBicgRhvName,
						metalKrylovBicgSName,
						metalKrylovBicgXEarlyName,
						metalKrylovBicgTName,
						metalKrylovBicgXRName,
						metalKrylovBicgPName,
					)
				}
				for _, kp := range krylovPSOs {
					if !seenLocalStage[kp] {
						seenLocalStage[kp] = true
						localStages = append(localStages, kp)
					}
				}
				ensureScratch(st.KrylovOpInBufID, st.KrylovElemShape, st.KrylovDim)
				ensureScratch(st.KrylovPreInBufID, st.KrylovElemShape, st.KrylovDim)
				ensureScratch(st.OutBufID, st.OutElemShape, st.OutDim)
				saved := dispatches
				dispatches = nil
				if err := emitStmts(st.KrylovOpStmts, hostPreds); err != nil {
					return err
				}
				opDisps := dispatches
				dispatches = nil
				if err := emitStmts(st.KrylovPreStmts, hostPreds); err != nil {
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
				if err := emitStmts(st.convAllStepStmts(), hostPreds); err != nil {
					return err
				}
				stepDisps := dispatches
				dispatches = saved
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:           swiftStageConverge,
					ConvIsSolves:   st.ConvIsSolves,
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
				comp.fnName = swiftStagePlaceholder
				sc := newSwiftStageCanon(plan, b.mslReg, dimOffsets, valOffsets, fltOffsets, efltOffsets, hostPreds)
				sc.registerPhysBufs(collectViewPhysBufs(views, st.BufCaps))

				env := &symEnv{vars: make(map[string]SymVal)}
				vs, vErr := readLayViewElemSymWithMap(comp, b.mslReg, views[0], "((int)gid)", "_stage_n", sc.hvExpr, sc.bufExpr, sc.dimExpr)
				if vErr != nil {
					return vErr
				}
				env.vars[st.BlockPars[0]] = vs
				for i, hc := range st.HostCaps {
					he := sc.hvExpr(hc)
					env.vars[layHostCapParam(hc)] = readHostVarSym(comp, he, he+"_flt", he+"_eflt", st.HostCapShapes[i])
				}
				for _, bc := range st.BufCaps {
					bLen := layDimShaderExprWithMap(comp, bc.Dim, sc.hvExpr, sc.dimExpr)
					elSh := bc.ElemShape
					bName := sc.bufExpr(bc.BufID)
					env.vars[bc.VarName] = SymVal{
						Kind:  KindArray,
						Shape: SymbolicArrayShape(bc.Dim.Display(), elSh),
						Arr: &SymArray{
							Len:       bc.Dim.Concrete,
							LenExpr:   bLen,
							ElemShape: elSh,
							ElemAt: func(cc *compiler, idx string) (SymVal, error) {
								return readGuardedLayBufElemSym(cc, b.mslReg, fmt.Sprintf("%s[%s]", bName, idx), bLen, elSh), nil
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
				comp.emitThreadFaultCommit(faults, sc.canonPhysBufs...)
				if comp.usesDF64 || comp.hasHoistedDF64 {
					b.usesDF64 = true
				}

				zeroLenLines := emitZeroLenShift3DFaultLinesMetal(views, sc.hvExpr, "fault_bits")
				predExpr, mslBufParams, usedBufIDs, hostOffs := sc.finalize(
					[]*[]string{&zeroLenLines, &comp.constLines, &comp.lines},
					[]bool{false, false, false},
					0,
					5,
				)

				var ks strings.Builder
				fmt.Fprintf(&ks, "kernel void %s(\n", swiftStagePlaceholder)
				for _, bp := range mslBufParams {
					ks.WriteString(bp + "\n")
				}
				bufIdx := len(mslBufParams)
				fmt.Fprintf(&ks, "    device int* out_idxs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    device %s* out_deltas [[buffer(%d)]],\n", b.mslReg.cType(st.OutElemShape), bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    device const uchar* _hs [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    constant int& _stage_n [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				fmt.Fprintf(&ks, "    device atomic_uint* fault_bits [[buffer(%d)]],\n", bufIdx)
				bufIdx++
				if len(hostOffs) > 0 {
					fmt.Fprintf(&ks, "    device const int* _offs [[buffer(%d)]],\n", bufIdx)
				}
				ks.WriteString("    uint gid [[thread_position_in_grid]]\n) {\n")
				ks.WriteString("    (void)_hs;\n")
				if predExpr != "" {
					fmt.Fprintf(&ks, "    if (!(%s)) return;\n", predExpr)
				}
				ks.WriteString("    if (_stage_n < 0) { if (gid == 0u) atomic_fetch_or_explicit(fault_bits, LAM_FAULT_OOB, memory_order_relaxed); return; }\n")
				ks.WriteString("    if (_stage_n == 0) {\n        if (gid == 0u) {\n")
				for _, zl := range zeroLenLines {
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
				canon := addDedupLocal(kName, ks.String(), comp.fileConstDecls)

				elemSz, _ := LayElemLayout(st.OutElemShape, TargetMetal)
				dispatches = append(dispatches, swiftStageDispatch{
					Kind:             swiftStageScatterAdd,
					PSOName:          canon,
					HostPreds:        append([]swiftHostPred(nil), hostPreds...),
					BufIDs:           usedBufIDs,
					OutBufIDs:        []string{st.OutBufID},
					HostOffsByteOff:  b.internHostOffs(hostOffs),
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
				if err := emitStmts(st.EvolveStepStmts, hostPreds); err != nil {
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
				if err := emitStmts(st.EvolveStepStmts, hostPreds); err != nil {
					return err
				}
				fwdDisps := dispatches
				dispatches = nil
				if err := emitStmts(st.EvolveBwdStepStmts, hostPreds); err != nil {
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

	if err := emitStmts(plan.Stmts, nil); err != nil {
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
		finOffs := make([]int, len(resHostVars))
		var fk strings.Builder
		fmt.Fprintf(&fk, "kernel void %s(\n    device uchar* _hs [[buffer(0)]],\n    device atomic_uint* fault_bits [[buffer(1)]],\n    device const int* _offs [[buffer(2)]],\n    uint gid [[thread_position_in_grid]]\n) {\n", swiftStagePlaceholder)
		fk.WriteString("    if (gid >= 1u) return;\n    uint _f = 0u;\n")
		for i, hv := range resHostVars {
			finOffs[i] = fltOffsets[hv]
			fmt.Fprintf(&fk, "    _f |= (*(device const uint*)(_hs + _offs[%d]));\n", i)
		}
		fk.WriteString("    if (_f != 0u) atomic_fetch_or_explicit(fault_bits, _f, memory_order_relaxed);\n}")
		canonFin := addDedupLocal(finName, fk.String(), nil)
		dispatches = append(dispatches, swiftStageDispatch{
			Kind:            swiftStageHost1Thread,
			PSOName:         canonFin,
			HostOffsByteOff: b.internHostOffs(finOffs),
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
