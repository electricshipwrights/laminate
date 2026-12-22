package lam

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

type layFDCoordPair struct {
	InSlot      int
	InByteOff   int
	GradSlot    int // -1 when parameter is inactive (`ZeroCot`) or output has 0 float leaves
	GradByteOff int
	Label       string
}

type layFDOutWeight struct {
	OutSlot    int
	OutByteOff int
	Weight     float64
}

func buildLayCGenericWrapperSource(ck *CompiledLayKernel, wrapFnName string) string {
	reg := newLayCTypeReg(TargetC)
	inCTys := make([]string, len(ck.Inputs))
	for i, in := range ck.Inputs {
		if in.IsBuf {
			inCTys[i] = reg.cType(in.ElemShape)
		} else {
			inCTys[i] = reg.cType(in.HostShape)
		}
	}
	outCTys := make([]string, len(ck.Outputs))
	for i, out := range ck.Outputs {
		if out.IsBuf {
			outCTys[i] = reg.cType(out.ElemShape)
		} else {
			outCTys[i] = reg.cType(out.HostShape)
		}
	}

	var sb strings.Builder
	sb.WriteString(ck.Source)
	fmt.Fprintf(&sb, "\nvoid %s(const int32_t* dims, void** ins, void** outs, uint32_t* flt) {\n", wrapFnName)
	var callArgs []string
	for i := range ck.DimParams {
		callArgs = append(callArgs, fmt.Sprintf("dims[%d]", i))
	}
	for i, in := range ck.Inputs {
		if in.IsBuf {
			callArgs = append(callArgs, fmt.Sprintf("(const %s*)ins[%d]", inCTys[i], i))
		} else {
			callArgs = append(callArgs, fmt.Sprintf("*(const %s*)ins[%d]", inCTys[i], i))
		}
	}
	for i := range ck.Outputs {
		callArgs = append(callArgs, fmt.Sprintf("(%s*)outs[%d]", outCTys[i], i))
	}
	callArgs = append(callArgs, "flt")
	fmt.Fprintf(&sb, "    %s(%s);\n}\n", ck.FnName, strings.Join(callArgs, ", "))
	return sb.String()
}

func collectLayValueFloatByteOffsets(s Shape, base int, prefix string, out *[]int, labels *[]string) {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		*out = append(*out, base)
		if labels != nil {
			*labels = append(*labels, prefix)
		}
	case KindPair:
		lSz, lAl := LayElemLayout(*s.Left, TargetC)
		rSz, rAl := LayElemLayout(*s.Right, TargetC)
		off := 0
		if lSz > 0 {
			off = alignUpInt(off, lAl)
			collectLayValueFloatByteOffsets(*s.Left, base+off, prefix+".0", out, labels)
			off += lSz
		}
		if rSz > 0 {
			off = alignUpInt(off, rAl)
			collectLayValueFloatByteOffsets(*s.Right, base+off, prefix+".1", out, labels)
		}
	case KindShape:
		off := 0
		for i, sl := range s.SlotShapes {
			fSz, fAl := LayElemLayout(sl, TargetC)
			if fSz == 0 {
				continue
			}
			off = alignUpInt(off, fAl)
			collectLayValueFloatByteOffsets(sl, base+off, prefix+"."+s.SlotNames[i], out, labels)
			off += fSz
		}
	case KindArray:
		eSz, _ := LayElemLayout(*s.Elem, TargetC)
		for i := 0; i < s.ArrayLen; i++ {
			collectLayValueFloatByteOffsets(*s.Elem, base+i*eSz, fmt.Sprintf("%s[%d]", prefix, i), out, labels)
		}
	}
}

func collectLayABISlotFloatLocations(
	abiList []LayLeafABI,
	slotCounts []int,
) (slots []int, byteOffs []int, labels []string) {
	for si, item := range abiList {
		if item.IsBuf {
			eSz, _ := LayElemLayout(item.ElemShape, TargetC)
			if eSz == 0 {
				continue
			}
			n := slotCounts[si]
			for idx := 0; idx < n; idx++ {
				var offs []int
				var lbls []string
				collectLayValueFloatByteOffsets(item.ElemShape, idx*eSz, fmt.Sprintf("%s[%d]", item.Label, idx), &offs, &lbls)
				for k := range offs {
					slots = append(slots, si)
					byteOffs = append(byteOffs, offs[k])
					labels = append(labels, lbls[k])
				}
			}
		} else {
			var offs []int
			var lbls []string
			collectLayValueFloatByteOffsets(item.HostShape, 0, item.Label, &offs, &lbls)
			for k := range offs {
				slots = append(slots, si)
				byteOffs = append(byteOffs, offs[k])
				labels = append(labels, lbls[k])
			}
		}
	}
	return slots, byteOffs, labels
}

// countLayParamABISlots counts how many `LayLeafABI` entries in `plan.Inputs` belong to each `kd.Params[i]`.
func countLayParamABISlots(c *ast.Corpus, params []ast.KernelParam) ([]int, error) {
	l := newLayLowerer(c)
	counts := make([]int, len(params))
	var dummy []LayLeafABI
	anonIn := 0
	for i, p := range params {
		before := len(dummy)
		if _, err := l.bindParamType(p.Type, p.Name, p.Name, nil, &anonIn, &dummy); err != nil {
			return nil, err
		}
		counts[i] = len(dummy) - before
	}
	return counts, nil
}

func verifyLayProblemGrad(
	cWork *ast.Corpus,
	kd ast.KernelDecl,
	vjpKD ast.KernelDecl,
	p LamProblem,
	tol float64,
	runVM bool,
	runC bool,
	runCEmu bool,
	runMetal bool,
	res *LamGradResult,
) error {
	if !HasCCompiler() {
		res.Error = "lam check -grad requires a working C99 compiler (`clang`) for 64-bit central finite differences"
		return nil
	}

	primalPlan, err := LowerLayKernel(cWork, kd)
	if err != nil {
		res.Error = fmt.Sprintf("lower primal .lay kernel %s: %v", kd.Selector, err)
		return nil
	}
	vjpPlan, err := LowerLayKernel(cWork, vjpKD)
	if err != nil {
		res.Error = fmt.Sprintf("lower VJP .lay kernel %s: %v", vjpKD.Selector, err)
		return nil
	}

	primalCK, err := CompileLayPlan(primalPlan, TargetC, "lam_fd_primal")
	if err != nil {
		res.Error = fmt.Sprintf("compile C99 primal %s: %v", kd.Selector, err)
		return nil
	}
	vjpCK, err := CompileLayPlan(vjpPlan, TargetC, "lam_fd_vjp")
	if err != nil {
		res.Error = fmt.Sprintf("compile C99 VJP %s: %v", vjpKD.Selector, err)
		return nil
	}
	if _, ceErr := CompileLayPlan(vjpPlan, TargetCEmu, "lam_ce_vjp"); ceErr != nil {
		res.Error = fmt.Sprintf("c-emu compiler rejected VJP %s: %v", vjpKD.Selector, ceErr)
		return nil
	}
	if _, mErr := CompileLayPlan(vjpPlan, TargetMetal, "lam_mtl_vjp"); mErr != nil {
		res.Error = fmt.Sprintf("Metal compiler rejected VJP %s: %v", vjpKD.Selector, mErr)
		return nil
	}

	paramABICounts, err := countLayParamABISlots(cWork, kd.Params)
	if err != nil {
		res.Error = fmt.Sprintf("inspect parameter ABI slots: %v", err)
		return nil
	}

	var fwdPlan, bwdPlan *LayKernelPlan
	if cWork.Dialect == ast.DialectScala {
		km := cWork.KernelMap()
		fwdKD, hasFwd := km[kd.Selector+".fwd"]
		bwdKD, hasBwd := km[kd.Selector+".bwd"]
		if hasFwd && hasBwd {
			fwdPlan, err = LowerLayKernel(cWork, fwdKD)
			if err != nil {
				res.Error = fmt.Sprintf("lower Fwd .lay kernel %s: %v", fwdKD.Selector, err)
				return nil
			}
			bwdPlan, err = LowerLayKernel(cWork, bwdKD)
			if err != nil {
				res.Error = fmt.Sprintf("lower Bwd .lay kernel %s: %v", bwdKD.Selector, err)
				return nil
			}
			for _, pl := range []*LayKernelPlan{fwdPlan, bwdPlan} {
				if _, cErr := CompileLayPlan(pl, TargetC, "lam_c_split"); cErr != nil {
					res.Error = fmt.Sprintf("C99 compiler rejected %s: %v", pl.Kernel.Selector, cErr)
					return nil
				}
				if _, ceErr := CompileLayPlan(pl, TargetCEmu, "lam_ce_split"); ceErr != nil {
					res.Error = fmt.Sprintf("c-emu compiler rejected %s: %v", pl.Kernel.Selector, ceErr)
					return nil
				}
				if _, mErr := CompileLayPlan(pl, TargetMetal, "lam_mtl_split"); mErr != nil {
					res.Error = fmt.Sprintf("Metal compiler rejected %s: %v", pl.Kernel.Selector, mErr)
					return nil
				}
			}
		}
	}

	// Build reusable multi-translation-unit C99 central-FD binary ONCE for all test fixtures of `kd`:
	tmpDir, err := os.MkdirTemp("", "lam_lay_fd_*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpDir)

	primalCFile := filepath.Join(tmpDir, "primal.c")
	vjpCFile := filepath.Join(tmpDir, "vjp.c")
	mainCFile := filepath.Join(tmpDir, "fd_main.c")
	fdBin := filepath.Join(tmpDir, "fd_driver")

	if err := os.WriteFile(primalCFile, []byte(buildLayCGenericWrapperSource(primalCK, "lam_fd_primal_wrap")), 0644); err != nil {
		return err
	}
	if err := os.WriteFile(vjpCFile, []byte(buildLayCGenericWrapperSource(vjpCK, "lam_fd_vjp_wrap")), 0644); err != nil {
		return err
	}
	if err := os.WriteFile(mainCFile, []byte(buildLayCFDMainDriverSource(
		len(primalPlan.DimParams), len(primalPlan.Inputs), len(primalPlan.Outputs),
		len(vjpPlan.DimParams), len(vjpPlan.Inputs), len(vjpPlan.Outputs),
	)), 0644); err != nil {
		return err
	}

	cc, sdk, err := ResolveCCompiler()
	if err != nil {
		return err
	}
	var cArgs []string
	if sdk != "" {
		cArgs = append(cArgs, "-isysroot", sdk)
	}
	// Use `-O1` (still strict IEEE-754 with `-ffp-contract=off`) for the FD harness: test fixtures
	// are small grids where `-O3` spends far more time in LLVM optimization passes than FD execution.
	cArgs = append(cArgs, "-O1", "-ffp-contract=off")
	if runtime.GOOS == "linux" {
		cArgs = append(cArgs, "-pthread", "-DLAM_USE_PTHREADS")
	}
	cArgs = append(cArgs, "-o", fdBin, primalCFile, vjpCFile, mainCFile, "-lm")
	if out, err := exec.Command(cc, cArgs...).CombinedOutput(); err != nil {
		res.Error = fmt.Sprintf("clang .lay C99 FD harness compile failed: %v\n%s", err, string(out))
		return nil
	}

	type gradCaseRecord struct {
		testIdx    int
		inVals     []Value
		pDimMap    map[string]int
		vjpDOutVal Value
		vjpInVals  []Value
		cGradVal   Value
	}
	var validCases []gradCaseRecord

	for tIdx, tc := range p.Tests {
		if strings.TrimSpace(tc.Fault) != "" || tc.GradSkip {
			continue
		}
		inVals, inShapes, _, outShape, err := SpecializeKernelFromJSON(cWork, kd, tc.In, tc.Out)
		if err != nil {
			return fmt.Errorf("kernel %s test #%d: %w", p.ID, tIdx+1, err)
		}
		if len(p.GradActive) > 0 && len(p.GradActive) != len(inShapes) {
			res.Error = fmt.Sprintf("test #%d: grad_active mask length %d != parameter count %d",
				tIdx+1, len(p.GradActive), len(inShapes))
			return nil
		}

		// Bind primal runtime dims & leaves first so `Cot(Out)` (e.g. `FacePair.Cot`) can resolve symbolic dims:
		pDimMap, pDimVec, pHostEnv, pBufEnv, _, err := BindLayRuntimeDimsAndLeaves(primalPlan, inVals)
		if err != nil {
			res.Error = fmt.Sprintf("test #%d (bind primal): %v", tIdx+1, err)
			return nil
		}

		// Build deterministic cotangent seed `dOutVal` matching `outShape` (and `vjpDOutVal` matching `Cot(Out)`):
		dOutVal, _, numOutFloats := buildDeterministicCotangentSeed(outShape)
		vjpDOutVal := dOutVal
		if cWork.Dialect == ast.DialectScala && len(vjpKD.Params) > 0 {
			anonDOut := 0
			dOutCotTy := vjpKD.Params[len(vjpKD.Params)-1].Type
			if dOutCotSh, dErr := ResolveTypeExpr(cWork, dOutCotTy, pDimMap, &anonDOut, false); dErr == nil && !dOutCotSh.Equal(outShape) {
				vjpDOutVal, _, _ = buildDeterministicCotangentSeed(dOutCotSh)
			}
		}
		var vjpInVals []Value
		if len(kd.Params) == 0 {
			vjpInVals = []Value{vjpDOutVal}
		} else {
			vjpInVals = append(append([]Value(nil), inVals...), vjpDOutVal)
		}

		_, vjpOutShape, err := resolveConcreteVJPShapesWithDims(cWork, vjpKD, vjpInVals, pDimMap)
		if err != nil {
			res.Error = fmt.Sprintf("test #%d: resolve VJP shapes: %v", tIdx+1, err)
			return nil
		}
		if cWork.Dialect == ast.DialectScala {
			floatParamCount := 0
			for pi := range inShapes {
				if countTotalFloatLeaves(inShapes[pi]) > 0 {
					floatParamCount++
				}
			}
			validSlots := vjpOutShape.Kind == KindShape &&
				((floatParamCount > 0 && len(vjpOutShape.SlotShapes) == floatParamCount) ||
					(floatParamCount == 0 && len(vjpOutShape.SlotShapes) == 1 && vjpOutShape.SlotShapes[0].Kind == KindZeroCot))
			if !validSlots {
				res.Error = fmt.Sprintf("test #%d: VJP %s return type %s does not match %d float-bearing parameters",
					tIdx+1, vjpKD.Selector, vjpOutShape.String(), floatParamCount)
				return nil
			}
		} else if vjpOutShape.Kind != KindShape || len(vjpOutShape.SlotShapes) != len(inShapes) {
			res.Error = fmt.Sprintf("test #%d: VJP %s return type %s must be a %d-slot cotangent shape matching primal parameters",
				tIdx+1, vjpKD.Selector, vjpOutShape.String(), len(inShapes))
			return nil
		}

		// Bind & marshal VJP inputs on `TargetC`:
		vDimMap, vDimVec, vHostEnv, vBufEnv, _, err := BindLayRuntimeDimsAndLeaves(vjpPlan, vjpInVals)
		if err != nil {
			res.Error = fmt.Sprintf("test #%d (bind VJP): %v", tIdx+1, err)
			return nil
		}

		pInBytes := make([][]byte, len(primalPlan.Inputs))
		pInCounts := make([]int, len(primalPlan.Inputs))
		for i, in := range primalPlan.Inputs {
			if in.IsBuf {
				rb := pBufEnv[in.Name]
				pInCounts[i] = len(rb.elems)
				pInBytes[i], err = MarshalLayBufferBytes(rb.elems, in.ElemShape, TargetC)
			} else {
				pInCounts[i] = 1
				pInBytes[i], err = MarshalLayValueBytes(pHostEnv[in.Name], in.HostShape, TargetC)
			}
			if err != nil {
				return err
			}
		}
		pOutSizes := make([]int, len(primalPlan.Outputs))
		pOutCounts := make([]int, len(primalPlan.Outputs))
		for i, out := range primalPlan.Outputs {
			if out.IsBuf {
				cnt, dErr := evalLayDimConcrete(out.Dim, pDimMap, nil)
				if dErr != nil {
					return dErr
				}
				eSz, _ := LayElemLayout(out.ElemShape, TargetC)
				pOutCounts[i] = cnt
				pOutSizes[i] = cnt * eSz
			} else {
				eSz, _ := LayElemLayout(out.HostShape, TargetC)
				pOutCounts[i] = 1
				pOutSizes[i] = eSz
			}
		}

		vInBytes := make([][]byte, len(vjpPlan.Inputs))
		for i, in := range vjpPlan.Inputs {
			if in.IsBuf {
				rb := vBufEnv[in.Name]
				vInBytes[i], err = MarshalLayBufferBytes(rb.elems, in.ElemShape, TargetC)
			} else {
				vInBytes[i], err = MarshalLayValueBytes(vHostEnv[in.Name], in.HostShape, TargetC)
			}
			if err != nil {
				return err
			}
		}
		vOutSizes := make([]int, len(vjpPlan.Outputs))
		vOutCounts := make([]int, len(vjpPlan.Outputs))
		for i, out := range vjpPlan.Outputs {
			if out.IsBuf {
				cnt, dErr := evalLayDimConcrete(out.Dim, vDimMap, nil)
				if dErr != nil {
					return dErr
				}
				eSz, _ := LayElemLayout(out.ElemShape, TargetC)
				vOutCounts[i] = cnt
				vOutSizes[i] = cnt * eSz
			} else {
				eSz, _ := LayElemLayout(out.HostShape, TargetC)
				vOutCounts[i] = 1
				vOutSizes[i] = eSz
			}
		}

		// Extract exact `double` weights from marshaled `dOutVal` (`TargetC` output layout of `primalPlan.Outputs`)!
		// Marshal `dOutVal` along `primalPlan.Result` / `primalPlan.Outputs` so every output float byte offset matches `dOutVal`!
		var outWeights []layFDOutWeight
		if numOutFloats > 0 {
			dOutSlotBytes, mErr := marshalLayResultToOutputBytes(primalPlan.Result, primalPlan.Outputs, dOutVal, TargetC)
			if mErr != nil {
				res.Error = fmt.Sprintf("test #%d (marshal dOut): %v", tIdx+1, mErr)
				return nil
			}
			oSlots, oByteOffs, _ := collectLayABISlotFloatLocations(primalPlan.Outputs, pOutCounts)
			for k := range oSlots {
				si, bo := oSlots[k], oByteOffs[k]
				w := math.Float64frombits(binary.LittleEndian.Uint64(dOutSlotBytes[si][bo:]))
				outWeights = append(outWeights, layFDOutWeight{OutSlot: si, OutByteOff: bo, Weight: w})
			}
		}

		// Pair every active float coordinate in `primalPlan.Inputs` with its corresponding float slot in `vjpPlan.Outputs`:
		var coords []layFDCoordPair
		if numOutFloats > 0 {
			gSlots, gByteOffs, _ := collectLayABISlotFloatLocations(vjpPlan.Outputs, vOutCounts)
			gCursor := 0
			pABICursor := 0
			for pi := range kd.Params {
				nABI := paramABICounts[pi]
				subABI := primalPlan.Inputs[pABICursor : pABICursor+nABI]
				subCounts := pInCounts[pABICursor : pABICursor+nABI]
				inS, inBO, inLbl := collectLayABISlotFloatLocations(subABI, subCounts)

				isActive := len(p.GradActive) == 0 || p.GradActive[pi]
				if !isActive {
					if cWork.Dialect == ast.DialectScala {
						gCursor += len(inS)
					} else if vjpOutShape.SlotShapes[pi].Kind != KindZeroCot {
						res.Error = fmt.Sprintf("test #%d: inactive parameter %q expected ZeroCot slot, got %s",
							tIdx+1, kd.Params[pi].Name, vjpOutShape.SlotShapes[pi].String())
						return nil
					}
					pABICursor += nABI
					continue
				}
				for k := range inS {
					if gCursor >= len(gSlots) {
						res.Error = fmt.Sprintf("test #%d: VJP %s returned fewer float leaves (%d) than active primal float coordinates",
							tIdx+1, vjpKD.Selector, len(gSlots))
						return nil
					}
					coords = append(coords, layFDCoordPair{
						InSlot:      pABICursor + inS[k],
						InByteOff:   inBO[k],
						GradSlot:    gSlots[gCursor],
						GradByteOff: gByteOffs[gCursor],
						Label:       inLbl[k],
					})
					gCursor++
				}
				pABICursor += nABI
			}
			if gCursor != len(gSlots) {
				res.Error = fmt.Sprintf("test #%d: VJP %s returned %d float leaves, expected %d active float coordinates",
					tIdx+1, vjpKD.Selector, len(gSlots), gCursor)
				return nil
			}
		}
		if len(coords) > res.ActiveCoords {
			res.ActiveCoords = len(coords)
		}

		cGradVal, stats, fdErr := runLayC99FDCase(
			fdBin, tmpDir, tIdx,
			pDimVec, pInBytes, pOutSizes,
			vDimVec, vInBytes, vOutSizes,
			vjpPlan, vOutCounts,
			outWeights, coords,
		)
		if fdErr != nil {
			res.Error = fmt.Sprintf("test #%d (G4 C99 FD): %v", tIdx+1, fdErr)
			return nil
		}

		if len(coords) > 0 {
			if stats.medianRelErr > res.MedianRelErr {
				res.MedianRelErr = stats.medianRelErr
			}
			if stats.maxRelErr >= res.MaxRelErr {
				res.MaxRelErr = stats.maxRelErr
				res.WorstCoord = stats.worstCoord
			}
			if stats.medianRelErr > G4MaxMedianRelErr || stats.maxRelErr > G4MaxWorstRelErr {
				res.Error = fmt.Sprintf("test #%d (G4 FD mismatch across %d coords): median=%.3e (limit %.0e), max=%.3e (limit %.0e) at %s (AD=%.10g vs FD=%.10g)",
					tIdx+1, len(coords), stats.medianRelErr, G4MaxMedianRelErr, stats.maxRelErr, G4MaxWorstRelErr,
					stats.worstCoord, stats.worstAD, stats.worstFD)
				return nil
			}
		}

		vjpOracleTol := math.Min(OracleVMvsCTol, tol)
		if runVM {
			vm := NewVM(cWork)
			vmGradVal, vmErr := vm.EvalKernel(vjpKD, vjpInVals)
			if vmErr != nil {
				res.Error = fmt.Sprintf("test #%d (vm VJP %s): %v", tIdx+1, vjpKD.Selector, vmErr)
				return nil
			}
			if !ValuesApproxEqual(vmGradVal, cGradVal, vjpOracleTol, vjpOracleTol) {
				res.Error = fmt.Sprintf("test #%d (vm vs c 64-bit VJP mismatch > %g): vm=%s, c=%s",
					tIdx+1, vjpOracleTol, vmGradVal.String(), cGradVal.String())
				return nil
			}
		}
		if numOutFloats > 0 {
			const linScale = -1.75
			scaledDOut := scaleFloatLeavesValue(vjpDOutVal, linScale)
			var scaledInVals []Value
			if len(kd.Params) == 0 {
				scaledInVals = []Value{scaledDOut}
			} else {
				scaledInVals = append(append([]Value(nil), inVals...), scaledDOut)
			}
			vmLin := NewVM(cWork)
			vmScaledGrad, sErr := vmLin.EvalKernel(vjpKD, scaledInVals)
			if sErr != nil {
				res.Error = fmt.Sprintf("test #%d (VJP linearity probe %s): %v", tIdx+1, vjpKD.Selector, sErr)
				return nil
			}
			wantScaled := scaleFloatLeavesValue(cGradVal, linScale)
			linTol := math.Max(math.Min(OracleVMvsCTol, tol), 1e-6)
			if !ValuesApproxEqual(vmScaledGrad, wantScaled, linTol, linTol) {
				res.Error = fmt.Sprintf("test #%d (VJP non-linear in dOut at scale %g): got=%s, expected=%s",
					tIdx+1, linScale, vmScaledGrad.String(), wantScaled.String())
				return nil
			}
		}
		if runVM {
			// Verify split `fwd` + `bwd` multi-call tape reuse parity against primal & `cGradVal` (§7.1):
			if fwdPlan != nil && bwdPlan != nil {
				primalVM, pErr := EvalLayKernelWithDims(primalPlan, pDimMap, inVals)
				if pErr != nil {
					res.Error = fmt.Sprintf("test #%d (vm primal %s): %v", tIdx+1, kd.Selector, pErr)
					return nil
				}
				fwdPair, fErr := EvalLayKernelWithDims(fwdPlan, pDimMap, inVals)
				if fErr != nil {
					res.Error = fmt.Sprintf("test #%d (vm Fwd %s): %v", tIdx+1, fwdPlan.Kernel.Selector, fErr)
					return nil
				}
				if fwdPair.Kind != KindPair || fwdPair.Left == nil || fwdPair.Right == nil {
					res.Error = fmt.Sprintf("test #%d (vm Fwd %s): expected (out, tape) pair, got %s", tIdx+1, fwdPlan.Kernel.Selector, fwdPair.String())
					return nil
				}
				if !ValuesApproxEqual(*fwdPair.Left, primalVM, vjpOracleTol, vjpOracleTol) {
					res.Error = fmt.Sprintf("test #%d (vm Fwd primal output mismatch): fwd=%s, primal=%s",
						tIdx+1, fwdPair.Left.String(), primalVM.String())
					return nil
				}
				tapeVal := *fwdPair.Right
				for callIdx := 1; callIdx <= 2; callIdx++ {
					bwdGrad, bErr := EvalLayKernelWithDims(bwdPlan, pDimMap, []Value{tapeVal, vjpDOutVal})
					if bErr != nil {
						res.Error = fmt.Sprintf("test #%d (vm Bwd call #%d %s): %v", tIdx+1, callIdx, bwdPlan.Kernel.Selector, bErr)
						return nil
					}
					if !ValuesApproxEqual(bwdGrad, cGradVal, vjpOracleTol, vjpOracleTol) {
						res.Error = fmt.Sprintf("test #%d (vm Bwd call #%d vs C99 VJP mismatch > %g): bwd=%s, c=%s",
							tIdx+1, callIdx, vjpOracleTol, bwdGrad.String(), cGradVal.String())
						return nil
					}
				}
			}
		}

		validCases = append(validCases, gradCaseRecord{
			testIdx:    tIdx,
			inVals:     inVals,
			pDimMap:    pDimMap,
			vjpDOutVal: vjpDOutVal,
			vjpInVals:  vjpInVals,
			cGradVal:   cGradVal,
		})
	}

	if len(validCases) == 0 {
		return nil
	}

	batchVJPInputs := make([][]Value, len(validCases))
	batchPrimalInputs := make([][]Value, len(validCases))
	batchDims := make([]map[string]int, len(validCases))
	for i, vc := range validCases {
		batchVJPInputs[i] = vc.vjpInVals
		batchPrimalInputs[i] = vc.inVals
		batchDims[i] = vc.pDimMap
	}

	var cPrimalBatch []LayBatchResult
	if fwdPlan != nil && bwdPlan != nil && (runC || runCEmu || runMetal) {
		var pErr error
		cPrimalBatch, pErr = EvalCompiledLayBatchWithDims(primalPlan, batchDims, batchPrimalInputs, TargetC)
		if pErr != nil {
			res.Error = fmt.Sprintf("C99 primal batch %s: %v", kd.Selector, pErr)
			return nil
		}
		for i, vc := range validCases {
			if cPrimalBatch[i].Err != nil {
				res.Error = fmt.Sprintf("test #%d (C99 primal %s): %v", vc.testIdx+1, kd.Selector, cPrimalBatch[i].Err)
				return nil
			}
		}
	}

	checkCompiledFwdBwd := func(target Target, label string, cmpTol float64) bool {
		if fwdPlan == nil || bwdPlan == nil {
			return true
		}
		fwdBatch, fErr := EvalCompiledLayBatchWithDims(fwdPlan, batchDims, batchPrimalInputs, target)
		if fErr != nil {
			res.Error = fmt.Sprintf("%s Fwd batch %s: %v", label, fwdPlan.Kernel.Selector, fErr)
			return false
		}
		batchBwdInputs := make([][]Value, len(validCases))
		for i, vc := range validCases {
			if fwdBatch[i].Err != nil {
				res.Error = fmt.Sprintf("test #%d (%s Fwd %s): %v", vc.testIdx+1, label, fwdPlan.Kernel.Selector, fwdBatch[i].Err)
				return false
			}
			fwdPair := fwdBatch[i].Val
			if fwdPair.Kind != KindPair || fwdPair.Left == nil || fwdPair.Right == nil {
				res.Error = fmt.Sprintf("test #%d (%s Fwd %s): expected (out, tape) pair, got %s", vc.testIdx+1, label, fwdPlan.Kernel.Selector, fwdPair.String())
				return false
			}
			if !ValuesApproxEqual(*fwdPair.Left, cPrimalBatch[i].Val, cmpTol, cmpTol) {
				res.Error = fmt.Sprintf("test #%d (%s Fwd primal output mismatch > %g): fwd=%s, primal=%s",
					vc.testIdx+1, label, cmpTol, fwdPair.Left.String(), cPrimalBatch[i].Val.String())
				return false
			}
			batchBwdInputs[i] = []Value{*fwdPair.Right, vc.vjpDOutVal}
		}
		bwdBatch, bErr := EvalCompiledLayBatchWithDims(bwdPlan, batchDims, batchBwdInputs, target)
		if bErr != nil {
			res.Error = fmt.Sprintf("%s Bwd batch %s: %v", label, bwdPlan.Kernel.Selector, bErr)
			return false
		}
		for i, vc := range validCases {
			if bwdBatch[i].Err != nil {
				res.Error = fmt.Sprintf("test #%d (%s Bwd %s): %v", vc.testIdx+1, label, bwdPlan.Kernel.Selector, bwdBatch[i].Err)
				return false
			}
			if !ValuesApproxEqual(bwdBatch[i].Val, vc.cGradVal, cmpTol, cmpTol) {
				res.Error = fmt.Sprintf("test #%d (%s Bwd vs 64-bit C VJP %s, tol=%g): c=%s, %s=%s",
					vc.testIdx+1, label, bwdPlan.Kernel.Selector, cmpTol, vc.cGradVal.String(), label, bwdBatch[i].Val.String())
				return false
			}
		}
		return true
	}

	if runC {
		cOracleTol := math.Min(OracleVMvsCTol, tol)
		if !checkCompiledFwdBwd(TargetC, "c", cOracleTol) {
			return nil
		}
	}

	if runCEmu {
		ceBatch, err := EvalCompiledLayBatch(vjpPlan, batchVJPInputs, TargetCEmu)
		if err != nil {
			res.Error = fmt.Sprintf("c-emu VJP batch %s: %v", vjpKD.Selector, err)
			return nil
		}
		for i, vc := range validCases {
			if ceBatch[i].Err != nil {
				res.Error = fmt.Sprintf("test #%d (c-emu VJP %s): %v", vc.testIdx+1, vjpKD.Selector, ceBatch[i].Err)
				return nil
			}
			if !ValuesApproxEqual(ceBatch[i].Val, vc.cGradVal, tol, tol) {
				res.Error = fmt.Sprintf("test #%d (c-emu vs 64-bit C VJP %s, tol=%g): c=%s, c-emu=%s",
					vc.testIdx+1, vjpKD.Selector, tol, vc.cGradVal.String(), ceBatch[i].Val.String())
				return nil
			}
		}
		if !checkCompiledFwdBwd(TargetCEmu, "c-emu", tol) {
			return nil
		}
	}

	if runMetal {
		mtlBatch, err := EvalCompiledLayBatch(vjpPlan, batchVJPInputs, TargetMetal)
		if err != nil {
			res.Error = fmt.Sprintf("metal VJP batch %s: %v", vjpKD.Selector, err)
			return nil
		}
		for i, vc := range validCases {
			if mtlBatch[i].Err != nil {
				res.Error = fmt.Sprintf("test #%d (metal VJP %s): %v", vc.testIdx+1, vjpKD.Selector, mtlBatch[i].Err)
				return nil
			}
			if !ValuesApproxEqual(mtlBatch[i].Val, vc.cGradVal, tol, tol) {
				res.Error = fmt.Sprintf("test #%d (metal vs 64-bit C VJP %s, tol=%g): c=%s, metal=%s",
					vc.testIdx+1, vjpKD.Selector, tol, vc.cGradVal.String(), mtlBatch[i].Val.String())
				return nil
			}
		}
		if !checkCompiledFwdBwd(TargetMetal, "metal", tol) {
			return nil
		}
	}

	res.Passed = len(validCases)
	return nil
}

func marshalLayResultToOutputBytes(res LayVal, abiOuts []LayLeafABI, val Value, target Target) ([][]byte, error) {
	out := make([][]byte, len(abiOuts))
	idx := 0
	var walk func(rv LayVal, v Value) error
	walk = func(rv LayVal, v Value) error {
		switch rv.Kind {
		case LayValHost:
			if rv.HostShape.Kind == KindZeroCot {
				return nil
			}
			sz, _ := LayElemLayout(rv.HostShape, target)
			if sz == 0 {
				return nil
			}
			b, err := MarshalLayValueBytes(v, abiOuts[idx].HostShape, target)
			if err != nil {
				return err
			}
			out[idx] = b
			idx++
			return nil
		case LayValBuf:
			sz, _ := LayElemLayout(rv.View.ElemShape, target)
			if sz == 0 {
				return nil
			}
			b, err := MarshalLayBufferBytes(v.Elems, abiOuts[idx].ElemShape, target)
			if err != nil {
				return err
			}
			out[idx] = b
			idx++
			return nil
		case LayValPair:
			if err := walk(*rv.Left, *v.Left); err != nil {
				return err
			}
			return walk(*rv.Right, *v.Right)
		case LayValContainer:
			for i := range rv.Fields {
				if err := walk(rv.Fields[i], v.Fields[i]); err != nil {
					return err
				}
			}
			return nil
		}
		return nil
	}
	if err := walk(res, val); err != nil {
		return nil, err
	}
	return out, nil
}

func runLayC99FDCase(
	fdBin string,
	tmpDir string,
	caseIdx int,
	pDims []int32,
	pInBytes [][]byte,
	pOutSizes []int,
	vDims []int32,
	vInBytes [][]byte,
	vOutSizes []int,
	vjpPlan *LayKernelPlan,
	vOutCounts []int,
	outWeights []layFDOutWeight,
	coords []layFDCoordPair,
) (Value, fdCoordStats, error) {
	reqPath := filepath.Join(tmpDir, fmt.Sprintf("fd_req_%d.bin", caseIdx))
	respPath := filepath.Join(tmpDir, fmt.Sprintf("fd_resp_%d.bin", caseIdx))

	var req bytes.Buffer
	var h4 [4]byte
	var h8 [8]byte
	putU32 := func(x uint32) {
		binary.LittleEndian.PutUint32(h4[:], x)
		req.Write(h4[:])
	}
	putF64 := func(x float64) {
		binary.LittleEndian.PutUint64(h8[:], math.Float64bits(x))
		req.Write(h8[:])
	}

	for _, d := range pDims {
		putU32(uint32(d))
	}
	for _, b := range pInBytes {
		putU32(uint32(len(b)))
		req.Write(b)
	}
	for _, sz := range pOutSizes {
		putU32(uint32(sz))
	}
	for _, d := range vDims {
		putU32(uint32(d))
	}
	for _, b := range vInBytes {
		putU32(uint32(len(b)))
		req.Write(b)
	}
	for _, sz := range vOutSizes {
		putU32(uint32(sz))
	}
	putU32(uint32(len(outWeights)))
	for _, ow := range outWeights {
		putU32(uint32(ow.OutSlot))
		putU32(uint32(ow.OutByteOff))
		putF64(ow.Weight)
	}
	putU32(uint32(len(coords)))
	for _, cp := range coords {
		putU32(uint32(cp.InSlot))
		putU32(uint32(cp.InByteOff))
		putU32(uint32(cp.GradSlot))
		putU32(uint32(cp.GradByteOff))
	}

	if err := os.WriteFile(reqPath, req.Bytes(), 0644); err != nil {
		return Value{}, fdCoordStats{}, err
	}
	if out, err := exec.Command(fdBin, reqPath, respPath).CombinedOutput(); err != nil {
		if fErr := parseRunnerFaultOutput("c", string(out)); fErr != nil {
			return Value{}, fdCoordStats{}, fErr
		}
		return Value{}, fdCoordStats{}, fmt.Errorf(".lay C99 FD harness failed: %v (%s)", err, strings.TrimSpace(string(out)))
	}

	respBytes, err := os.ReadFile(respPath)
	if err != nil {
		return Value{}, fdCoordStats{}, err
	}
	off := 0
	rawVJPOuts := make([][]byte, len(vOutSizes))
	for i, sz := range vOutSizes {
		if off+sz > len(respBytes) {
			return Value{}, fdCoordStats{}, fmt.Errorf("truncated .lay FD response (VJP out %d)", i)
		}
		rawVJPOuts[i] = respBytes[off : off+sz]
		off += sz
	}
	outIdx := 0
	cGradVal, err := decodeLayOutputsToValue(vjpPlan.Result, vjpPlan.Outputs, rawVJPOuts, vOutCounts, &outIdx, TargetC)
	if err != nil {
		return Value{}, fdCoordStats{}, err
	}

	numCoords := len(coords)
	if numCoords == 0 {
		return cGradVal, fdCoordStats{}, nil
	}
	if off+8+numCoords*48 != len(respBytes) {
		return Value{}, fdCoordStats{}, fmt.Errorf(".lay FD report size mismatch: got %d trailing bytes, want %d",
			len(respBytes)-off, 8+numCoords*48)
	}
	f0 := math.Float64frombits(binary.LittleEndian.Uint64(respBytes[off : off+8]))
	off += 8

	ads := make([]float64, numCoords)
	fds := make([][4]float64, numCoords)
	vmasks := make([]uint32, numCoords)
	maxAbsGrad := 0.0
	for k := 0; k < numCoords; k++ {
		base := off + k*48
		ad := math.Float64frombits(binary.LittleEndian.Uint64(respBytes[base:]))
		ads[k] = ad
		if math.Abs(ad) > maxAbsGrad {
			maxAbsGrad = math.Abs(ad)
		}
		for s := 0; s < 4; s++ {
			fds[k][s] = math.Float64frombits(binary.LittleEndian.Uint64(respBytes[base+8+s*8:]))
		}
		vmasks[k] = binary.LittleEndian.Uint32(respBytes[base+40:])
	}

	scaleRef := math.Max(1.0, math.Max(math.Abs(f0), maxAbsGrad))
	refFloor := 1e-6 * scaleRef

	var stats fdCoordStats
	relErrs := make([]float64, numCoords)
	stats.maxRelErr = -1.0
	for k := 0; k < numCoords; k++ {
		vm := vmasks[k]
		if vm == 0 {
			return cGradVal, fdCoordStats{}, fmt.Errorf("coordinate #%d (%s): all 4 central-FD step perturbations faulted", k, coords[k].Label)
		}
		bestErr := math.Inf(1)
		bestFD := 0.0
		ad := ads[k]
		for s := 0; s < 4; s++ {
			if (vm & (1 << uint(s))) == 0 {
				continue
			}
			fdVal := fds[k][s]
			denom := math.Max(refFloor, math.Max(math.Abs(ad), math.Abs(fdVal)))
			re := math.Abs(ad-fdVal) / denom
			if re < bestErr {
				bestErr = re
				bestFD = fdVal
			}
		}
		relErrs[k] = bestErr
		if bestErr > stats.maxRelErr {
			stats.maxRelErr = bestErr
			stats.worstCoord = coords[k].Label
			stats.worstAD = ad
			stats.worstFD = bestFD
		}
	}
	sorted := append([]float64(nil), relErrs...)
	sort.Float64s(sorted)
	if numCoords%2 == 1 {
		stats.medianRelErr = sorted[numCoords/2]
	} else {
		stats.medianRelErr = 0.5 * (sorted[numCoords/2-1] + sorted[numCoords/2])
	}
	return cGradVal, stats, nil
}

func buildLayCFDMainDriverSource(nPDims, nPIns, nPOuts, nVDims, nVIns, nVOuts int) string {
	return fmt.Sprintf(`#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void lam_fd_primal_wrap(const int32_t* dims, void** ins, void** outs, uint32_t* flt);
extern void lam_fd_vjp_wrap(const int32_t* dims, void** ins, void** outs, uint32_t* flt);

typedef struct {
    double ad;
    double fd[4];
    uint32_t valid_mask;
    uint32_t pad;
} fd_rec_t;

typedef struct {
    uint32_t slot;
    uint32_t byte_off;
    double weight;
} out_weight_t;

typedef struct {
    int32_t in_slot;
    int32_t in_off;
    int32_t grad_slot;
    int32_t grad_off;
} coord_pair_t;

static double dot_lay_outputs(const out_weight_t* ws, uint32_t nw, uint8_t** outs) {
    double s = 0.0;
    for (uint32_t i = 0; i < nw; i++) {
        if (ws[i].weight != 0.0) {
            double v = 0.0;
            memcpy(&v, outs[ws[i].slot] + ws[i].byte_off, sizeof(double));
            s += ws[i].weight * v;
        }
    }
    return s;
}

static uint32_t read_u32(FILE* f) {
    uint32_t v = 0;
    if (fread(&v, 4, 1, f) != 1) exit(10);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 2;

    const int np_dims = %d, np_ins = %d, np_outs = %d;
    const int nv_dims = %d, nv_ins = %d, nv_outs = %d;

    int32_t p_dims[%d];
    for (int i = 0; i < np_dims; i++) p_dims[i] = (int32_t)read_u32(fi);

    uint8_t* p_ins[%d];
    for (int i = 0; i < np_ins; i++) {
        uint32_t sz = read_u32(fi);
        p_ins[i] = (uint8_t*)calloc(sz > 0 ? sz : 8, 1);
        if (sz > 0 && fread(p_ins[i], 1, sz, fi) != sz) return 3;
    }

    uint32_t p_out_sz[%d];
    uint8_t* p_y0[%d];
    uint8_t* p_yp[%d];
    uint8_t* p_ym[%d];
    for (int i = 0; i < np_outs; i++) {
        uint32_t sz = read_u32(fi);
        p_out_sz[i] = sz;
        p_y0[i] = (uint8_t*)calloc(sz > 0 ? sz : 8, 1);
        p_yp[i] = (uint8_t*)calloc(sz > 0 ? sz : 8, 1);
        p_ym[i] = (uint8_t*)calloc(sz > 0 ? sz : 8, 1);
    }

    int32_t v_dims[%d];
    for (int i = 0; i < nv_dims; i++) v_dims[i] = (int32_t)read_u32(fi);

    uint8_t* v_ins[%d];
    for (int i = 0; i < nv_ins; i++) {
        uint32_t sz = read_u32(fi);
        v_ins[i] = (uint8_t*)calloc(sz > 0 ? sz : 8, 1);
        if (sz > 0 && fread(v_ins[i], 1, sz, fi) != sz) return 4;
    }

    uint32_t v_out_sz[%d];
    uint8_t* v_g1[%d];
    uint8_t* v_g2[%d];
    for (int i = 0; i < nv_outs; i++) {
        uint32_t sz = read_u32(fi);
        v_out_sz[i] = sz;
        v_g1[i] = (uint8_t*)calloc(sz > 0 ? sz : 8, 1);
        v_g2[i] = (uint8_t*)calloc(sz > 0 ? sz : 8, 1);
    }

    uint32_t n_weights = read_u32(fi);
    out_weight_t* ws = (out_weight_t*)calloc(n_weights > 0 ? n_weights : 1, sizeof(out_weight_t));
    for (uint32_t i = 0; i < n_weights; i++) {
        ws[i].slot = read_u32(fi);
        ws[i].byte_off = read_u32(fi);
        if (fread(&ws[i].weight, sizeof(double), 1, fi) != 1) return 5;
    }

    uint32_t n_coords = read_u32(fi);
    coord_pair_t* coords = (coord_pair_t*)calloc(n_coords > 0 ? n_coords : 1, sizeof(coord_pair_t));
    for (uint32_t i = 0; i < n_coords; i++) {
        coords[i].in_slot = (int32_t)read_u32(fi);
        coords[i].in_off = (int32_t)read_u32(fi);
        coords[i].grad_slot = (int32_t)read_u32(fi);
        coords[i].grad_off = (int32_t)read_u32(fi);
    }
    fclose(fi);

    uint32_t flt_p = 0u;
    lam_fd_primal_wrap(p_dims, (void**)p_ins, (void**)p_y0, &flt_p);
    if (flt_p != 0u) {
        fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", flt_p);
        return 70;
    }
    double f0 = dot_lay_outputs(ws, n_weights, p_y0);

    uint32_t flt_v1 = 0u, flt_v2 = 0u;
    lam_fd_vjp_wrap(v_dims, (void**)v_ins, (void**)v_g1, &flt_v1);
    lam_fd_vjp_wrap(v_dims, (void**)v_ins, (void**)v_g2, &flt_v2);
    if (flt_v1 != flt_v2) {
        fprintf(stderr, "LAM_G5_MISMATCH: vjp fault1=0x%%x fault2=0x%%x\n", flt_v1, flt_v2);
        return 71;
    }
    if (flt_v1 != 0u) {
        fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", flt_v1);
        return 70;
    }
    for (int i = 0; i < nv_outs; i++) {
        if (v_out_sz[i] > 0 && memcmp(v_g1[i], v_g2[i], v_out_sz[i]) != 0) {
            fprintf(stderr, "LAM_G5_MISMATCH: repeat .lay C99 VJP output[%%d] bytes differed\n", i);
            return 71;
        }
    }

    static const double kSteps[4] = { 1e-4, 1e-5, 1e-6, 1e-7 };
    fd_rec_t* recs = (fd_rec_t*)calloc(n_coords > 0 ? n_coords : 1, sizeof(fd_rec_t));
    for (uint32_t k = 0; k < n_coords; k++) {
        double x0 = 0.0;
        memcpy(&x0, p_ins[coords[k].in_slot] + coords[k].in_off, sizeof(double));
        double ad = 0.0;
        if (coords[k].grad_slot >= 0) {
            memcpy(&ad, v_g1[coords[k].grad_slot] + coords[k].grad_off, sizeof(double));
        }
        recs[k].ad = ad;
        double scale = fabs(x0) > 1.0 ? fabs(x0) : 1.0;
        uint32_t vmask = 0u;
        for (int s = 0; s < 4; s++) {
            double h = kSteps[s] * scale;
            double xp = x0 + h;
            double xm = x0 - h;
            double two_h = xp - xm;
            uint32_t fp = 0u, fm = 0u;
            memcpy(p_ins[coords[k].in_slot] + coords[k].in_off, &xp, sizeof(double));
            lam_fd_primal_wrap(p_dims, (void**)p_ins, (void**)p_yp, &fp);
            memcpy(p_ins[coords[k].in_slot] + coords[k].in_off, &xm, sizeof(double));
            lam_fd_primal_wrap(p_dims, (void**)p_ins, (void**)p_ym, &fm);
            memcpy(p_ins[coords[k].in_slot] + coords[k].in_off, &x0, sizeof(double));
            if (fp == 0u && fm == 0u && two_h != 0.0) {
                double df = dot_lay_outputs(ws, n_weights, p_yp) - dot_lay_outputs(ws, n_weights, p_ym);
                double fd_val = df / two_h;
                if (isfinite(fd_val)) {
                    recs[k].fd[s] = fd_val;
                    vmask |= (1u << s);
                }
            }
        }
        recs[k].valid_mask = vmask;
    }

    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 6;
    for (int i = 0; i < nv_outs; i++) {
        if (v_out_sz[i] > 0) fwrite(v_g1[i], 1, v_out_sz[i], fo);
    }
    if (n_coords > 0) {
        fwrite(&f0, sizeof(double), 1, fo);
        fwrite(recs, sizeof(fd_rec_t), n_coords, fo);
    }
    fclose(fo);
    return 0;
}
`,
		nPDims, nPIns, nPOuts,
		nVDims, nVIns, nVOuts,
		maxInt1(nPDims),
		maxInt1(nPIns),
		maxInt1(nPOuts), maxInt1(nPOuts), maxInt1(nPOuts), maxInt1(nPOuts),
		maxInt1(nVDims),
		maxInt1(nVIns),
		maxInt1(nVOuts), maxInt1(nVOuts), maxInt1(nVOuts),
	)
}

func maxInt1(n int) int {
	if n < 1 {
		return 1
	}
	return n
}
