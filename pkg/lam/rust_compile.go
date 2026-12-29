package lam

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// CompileRustOptions configures `lam compile -target rust` code generation.
type CompileRustOptions struct {
	BundleName       string // unique C symbol stem for this bundle (defaults to sanitized package stem)
	ModuleStructName string // optional Rust runner struct name (defaults to `<PascalPkg>Kernels`)
	EntryFilter      string // optional single primal kernel selector filter ("" => all user `kernel def`s)
}

// CompiledRustBundle holds all generated C99, optional Objective-C Metal, and safe Rust binding sources
// for linking one or more `.lay` corpora into a Rust crate (via `lam-rt` + `lam-build`).
type CompiledRustBundle struct {
	BundleName       string
	ModuleStructName string
	ManifestJSON     string
	MetalSource      string
	HeaderABI        string
	RegistryCSource  string            // pure ISO C99 registry (`bundle_registry.c`, compiles on Linux/macOS/Windows)
	MetalObjCSource  string            // macOS-only Metal dispatch unit (`bundle_metal.m`, compiled only on target_os="macos")
	CFiles           map[string]string // per-kernel C99 primal + @grad fwd/bwd units (`c_k0.c`, ...)
	RustSource       string            // safe typed Rust bindings (`bindings.rs`)
	KernelNames      []string
	StageNames       []string
	Provenance       ProvenanceInfo
}

var rustReservedKeywords = map[string]bool{
	"as": true, "async": true, "await": true, "break": true, "const": true, "continue": true,
	"crate": true, "dyn": true, "else": true, "enum": true, "extern": true, "false": true,
	"fn": true, "for": true, "if": true, "impl": true, "in": true, "let": true, "loop": true,
	"match": true, "mod": true, "move": true, "mut": true, "pub": true, "ref": true,
	"return": true, "self": true, "Self": true, "static": true, "struct": true, "super": true,
	"trait": true, "true": true, "type": true, "unsafe": true, "use": true, "where": true,
	"while": true, "abstract": true, "become": true, "box": true, "do": true, "final": true,
	"gen": true, "macro": true, "override": true, "priv": true, "try": true, "typeof": true,
	"unsized": true, "virtual": true, "yield": true,
}

func rustIdent(s string) string {
	clean := sanitizeABIIdent(s)
	if clean == "" {
		clean = "arg"
	}
	if clean[0] >= '0' && clean[0] <= '9' {
		clean = "f" + clean
	}
	if rustReservedKeywords[clean] {
		if clean == "self" || clean == "Self" || clean == "super" || clean == "crate" {
			return clean + "_"
		}
		return "r#" + clean
	}
	return clean
}

func snakeRustIdent(s string) string {
	clean := sanitizeABIIdent(s)
	if clean == "" {
		return "val"
	}
	var sb strings.Builder
	for i := 0; i < len(clean); i++ {
		ch := clean[i]
		if ch >= 'A' && ch <= 'Z' {
			if i > 0 && clean[i-1] != '_' && !(clean[i-1] >= 'A' && clean[i-1] <= 'Z') {
				sb.WriteByte('_')
			}
			sb.WriteByte(ch + ('a' - 'A'))
		} else {
			sb.WriteByte(ch)
		}
	}
	res := sb.String()
	if res == "" {
		res = "val"
	}
	if res[0] >= '0' && res[0] <= '9' {
		res = "v_" + res
	}
	return rustIdent(res)
}

type rustKernelEntry struct {
	web    *webKernelEntry
	FwdCK  *CompiledLayKernel
	BwdCK  *CompiledLayKernel
}

// CompileRustBundle compiles one or more `.lay` corpora into a portable C99 + Metal + safe Rust bundle.
func CompileRustBundle(corpora []*ast.Corpus, opts CompileRustOptions) (*CompiledRustBundle, error) {
	if len(corpora) == 0 {
		return nil, fmt.Errorf("-target rust requires at least one .lay corpus")
	}
	entryFilter := strings.TrimPrefix(strings.TrimSpace(opts.EntryFilter), "kernel.")
	if strings.HasSuffix(entryFilter, ".vjp") || strings.HasSuffix(entryFilter, ".fwd") || strings.HasSuffix(entryFilter, ".bwd") {
		entryFilter = entryFilter[:strings.LastIndex(entryFilter, ".")]
	}

	bundleName := strings.TrimSpace(opts.BundleName)
	if bundleName == "" {
		bundleName = defaultMetalFileStem(corpora[0].Package)
	}
	bundleName = sanitizeABIIdent(bundleName)
	if bundleName == "" {
		bundleName = "bundle"
	}

	modStruct := strings.TrimSpace(opts.ModuleStructName)
	if modStruct == "" {
		modStruct = defaultSwiftModuleStructName(corpora[0].Package)
	}
	modStruct = pascalSwiftIdent(modStruct)

	mb := newSwiftMetalModuleBuilder()
	treg := newWebTypeReg()
	var entries []*rustKernelEntry
	var webEntries []*webKernelEntry
	var kernelNames []string
	seenQual := map[string]bool{}

	for _, c := range corpora {
		if c == nil || c.Dialect != ast.DialectScala || !c.IsLay {
			return nil, fmt.Errorf("-target rust requires typed Scala .lay corpora")
		}
		if err := SynthesizeScalaCorpusGrads(c); err != nil {
			return nil, err
		}

		gradMemberKernels := map[string]bool{}
		gradByKern := map[string]ast.ScalaGradSpec{}
		for _, sp := range c.ScalaGradSpecs {
			if sp.IsKernel {
				gradByKern[sp.MonoPrimalSel] = sp
				if sp.FwdKernelSel != "" {
					gradMemberKernels[sp.FwdKernelSel] = true
				}
				if sp.BwdKernelSel != "" {
					gradMemberKernels[sp.BwdKernelSel] = true
				}
				if sp.VJPKernelSel != "" {
					gradMemberKernels[sp.VJPKernelSel] = true
				}
			}
		}

		kernMap := c.KernelMap()
		for _, kd := range c.Kernels {
			if kd.IsSynthesized || gradMemberKernels[kd.Selector] {
				continue
			}
			if entryFilter != "" && kd.Selector != entryFilter {
				continue
			}
			qual := kd.Selector
			if c.Package != "" {
				qual = c.Package + "." + kd.Selector
			}
			if seenQual[qual] {
				return nil, fmt.Errorf("duplicate kernel %q in rust bundle", qual)
			}
			seenQual[qual] = true

			idx := len(entries)
			pPlan, err := LowerLayKernel(c, kd)
			if err != nil {
				return nil, fmt.Errorf("kernel %s: %w", qual, err)
			}
			pSym := fmt.Sprintf("lam_rb_%s_k%d_primal", bundleName, idx)
			pKM, err := mb.compileKernelPlan(pPlan, pSym)
			if err != nil {
				return nil, fmt.Errorf("kernel %s Metal codegen: %w", qual, err)
			}
			pCK, err := CompileLayPlan(pPlan, TargetC, pSym)
			if err != nil {
				return nil, fmt.Errorf("kernel %s C99 codegen: %w", qual, err)
			}

			went := &webKernelEntry{
				Index:         idx,
				Corpus:        c,
				QualifiedName: qual,
				KD:            kd,
				PrimalPlan:    pPlan,
				PrimalKM:      pKM,
				PrimalCK:      pCK,
			}
			rent := &rustKernelEntry{web: went}

			if sp, ok := gradByKern[kd.Selector]; ok {
				fwdKD, okF := kernMap[sp.FwdKernelSel]
				bwdKD, okB := kernMap[sp.BwdKernelSel]
				if !okF || !okB {
					return nil, fmt.Errorf("@grad kernel %s missing synthesized .fwd/.bwd kernels", qual)
				}
				fwdPlan, err := LowerLayKernel(c, fwdKD)
				if err != nil {
					return nil, fmt.Errorf("kernel %s.fwd: %w", qual, err)
				}
				bwdPlan, err := LowerLayKernel(c, bwdKD)
				if err != nil {
					return nil, fmt.Errorf("kernel %s.bwd: %w", qual, err)
				}
				fSym := fmt.Sprintf("lam_rb_%s_k%d_fwd", bundleName, idx)
				bSym := fmt.Sprintf("lam_rb_%s_k%d_bwd", bundleName, idx)
				fwdKM, err := mb.compileKernelPlan(fwdPlan, fSym)
				if err != nil {
					return nil, fmt.Errorf("kernel %s.fwd Metal codegen: %w", qual, err)
				}
				bwdKM, err := mb.compileKernelPlan(bwdPlan, bSym)
				if err != nil {
					return nil, fmt.Errorf("kernel %s.bwd Metal codegen: %w", qual, err)
				}
				fwdCK, err := CompileLayPlan(fwdPlan, TargetC, fSym)
				if err != nil {
					return nil, fmt.Errorf("kernel %s.fwd C99 codegen: %w", qual, err)
				}
				bwdCK, err := CompileLayPlan(bwdPlan, TargetC, bSym)
				if err != nil {
					return nil, fmt.Errorf("kernel %s.bwd C99 codegen: %w", qual, err)
				}
				went.HasGrad = true
				went.FwdKD = fwdKD
				went.BwdKD = bwdKD
				went.FwdPlan = fwdPlan
				went.BwdPlan = bwdPlan
				went.FwdKM = fwdKM
				went.BwdKM = bwdKM
				rent.FwdCK = fwdCK
				rent.BwdCK = bwdCK

				if err := wireWebGradTape(went); err != nil {
					return nil, fmt.Errorf("kernel %s @grad tape wiring: %w", qual, err)
				}
			}

			entries = append(entries, rent)
			webEntries = append(webEntries, went)
			kernelNames = append(kernelNames, qual)
		}
	}

	if len(entries) == 0 {
		if entryFilter != "" {
			return nil, fmt.Errorf("kernel %q not found in bundle", entryFilter)
		}
		return nil, fmt.Errorf("no exported 'kernel def' entrypoints found")
	}

	// Build manifest.json (records all structs, kernel signatures, and Metal host offsets)
	allStages := make([]string, len(mb.allStageNames))
	copy(allStages, mb.allStageNames)
	manifest := webManifest{
		SchemaVersion: 1,
		BundleName:    bundleName,
		AllStageNames: allStages,
		Structs:       treg.structs,
		Kernels:       map[string]webManifestKernel{},
		KernelOrder:   kernelNames,
	}

	for _, rent := range entries {
		ent := rent.web
		dimsSlice := make([]string, len(ent.PrimalPlan.DimParams))
		copy(dimsSlice, ent.PrimalPlan.DimParams)
		psoSlice := make([]string, len(ent.PrimalKM.StageNames))
		copy(psoSlice, ent.PrimalKM.StageNames)
		mk := webManifestKernel{
			Index:     ent.Index,
			Selector:  ent.KD.Selector,
			Package:   ent.Corpus.Package,
			HasGrad:   ent.HasGrad,
			HostSync:  ent.PrimalKM.HasHostSync,
			HostBytes: alignUpInt(maxInt(16, ent.PrimalKM.HostStructBytes), 16),
			Dims:      dimsSlice,
			PSONames:  psoSlice,
			Inputs:    webManifestParamsFromPlan(treg, ent.PrimalPlan, ent.PrimalKM, false),
			Outputs:   webManifestParamsFromPlan(treg, ent.PrimalPlan, ent.PrimalKM, true),
		}
		if ent.KD.Render != nil {
			r := ent.KD.Render
			mr := &webManifestRender{
				Format:           r.Format,
				WidthPath:        r.WidthPath,
				HeightPath:       r.HeightPath,
				PixelDim:         r.PixelDim,
				JitterXPath:      r.JitterXPath,
				JitterYPath:      r.JitterYPath,
				OutputLinearPath: r.OutputLinearPath,
			}
			if r.ToneMap != nil {
				mr.ToneMap = &webManifestToneMap{
					Curve:    r.ToneMap.Curve,
					Exposure: r.ToneMap.Exposure,
				}
			}
			mk.Render = mr
		}
		if ent.HasGrad {
			tapeBufCnt, tapeScalarCnt := 0, 0
			for _, tl := range ent.TapeLeaves {
				if tl.IsBuf {
					tapeBufCnt++
				} else {
					tapeScalarCnt++
				}
			}
			var primalOuts []webManifestParam
			if ent.PackedScalar {
				mSz, _ := LayElemLayout(ent.PackedPrimal, TargetMetal)
				cSz, _ := LayElemLayout(ent.PackedPrimal, TargetC)
				hv := ent.FwdKM.OutHostByIndex[0]
				primalOuts = []webManifestParam{{
					Name:       "out_0",
					Label:      "out",
					Kind:       "val",
					Type:       treg.typeName(ent.PackedPrimal),
					MetalSize:  mSz,
					CSize:      cSz,
					ValIndex:   0,
					HostOffset: ent.FwdKM.ValOffsets[hv],
				}}
			} else {
				allFwdOuts := webManifestParamsFromPlan(treg, ent.FwdPlan, ent.FwdKM, true)
				primalOuts = allFwdOuts[:ent.PrimalOutCnt]
			}
			allBwdIns := webManifestParamsFromPlan(treg, ent.BwdPlan, ent.BwdKM, false)
			cotRaw := allBwdIns[len(ent.TapeLeaves):]
			cotIns := make([]webManifestParam, len(cotRaw))
			cBufIdx, cValIdx := 0, 0
			for i, p := range cotRaw {
				if p.Kind == "buf" {
					p.BufIndex = cBufIdx
					cBufIdx++
				} else {
					p.ValIndex = cValIdx
					cValIdx++
				}
				cotIns[i] = p
			}
			gradOuts := webManifestParamsFromPlan(treg, ent.BwdPlan, ent.BwdKM, true)
			fwdPsoSlice := make([]string, len(ent.FwdKM.StageNames))
			copy(fwdPsoSlice, ent.FwdKM.StageNames)
			bwdPsoSlice := make([]string, len(ent.BwdKM.StageNames))
			copy(bwdPsoSlice, ent.BwdKM.StageNames)
			mk.Grad = &webManifestGrad{
				FwdHostBytes:    alignUpInt(maxInt(16, ent.FwdKM.HostStructBytes), 16),
				FwdHostSync:     ent.FwdKM.HasHostSync,
				BwdHostBytes:    alignUpInt(maxInt(16, ent.BwdKM.HostStructBytes), 16),
				BwdHostSync:     ent.BwdKM.HasHostSync,
				TapeBufCount:    tapeBufCnt,
				TapeScalarCount: tapeScalarCnt,
				FwdPSONames:     fwdPsoSlice,
				BwdPSONames:     bwdPsoSlice,
				PrimalOutputs:   primalOuts,
				CotInputs:       cotIns,
				GradOutputs:     gradOuts,
			}
		}
		manifest.Kernels[ent.QualifiedName] = mk
	}

	manifestBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal manifest.json: %w", err)
	}
	manifestJSON := string(manifestBytes) + "\n"

	provCorpus := corpora[0]
	if len(corpora) > 1 {
		merged := &ast.Corpus{Package: corpora[0].Package}
		seenShapes := map[string]bool{}
		for _, c := range corpora {
			if c == nil {
				continue
			}
			merged.SourceFiles = append(merged.SourceFiles, c.SourceFiles...)
			for _, sd := range c.Shapes {
				if !seenShapes[sd.Name] {
					seenShapes[sd.Name] = true
					merged.Shapes = append(merged.Shapes, sd)
				}
			}
			merged.Consts = append(merged.Consts, c.Consts...)
			merged.Methods = append(merged.Methods, c.Methods...)
			merged.Kernels = append(merged.Kernels, c.Kernels...)
		}
		provCorpus = merged
	}
	prov := ComputeProvenance(provCorpus)
	metalPreamble := mb.preambleMetalSource(provCorpus)
	metalSrc := mb.finishMetalSource(provCorpus)

	rustPreamble := metalPreamble
	rustChunks := make([]string, len(mb.kernels))
	copy(rustChunks, mb.kernels)
	if _, hasKrylov := mb.psoIdxByName[metalKrylovScaleScanName]; hasKrylov {
		rustPreamble += "\n" + metalKrylovCommonMSLDefs + "\n"
		for ci, ch := range rustChunks {
			if strings.HasPrefix(ch, metalKrylovCommonMSLDefs) {
				rustChunks[ci] = strings.TrimPrefix(ch, metalKrylovCommonMSLDefs)
			}
		}
	}

	// Emit per-kernel pure C99 translation units (primal + optional fwd + bwd)
	cFiles := make(map[string]string, len(entries)*3)
	for _, rent := range entries {
		idx := rent.web.Index
		cFiles[fmt.Sprintf("c_k%d.c", idx)] = emitRustPrimalCFile(bundleName, rent)
		if rent.web.HasGrad {
			cFiles[fmt.Sprintf("c_k%d_fwd.c", idx)] = emitRustFwdCFile(bundleName, rent)
			cFiles[fmt.Sprintf("c_k%d_bwd.c", idx)] = emitRustBwdCFile(bundleName, rent)
		}
	}

	regCSrc := emitRustRegistryC(bundleName, manifestJSON, rustPreamble, rustChunks, mb.stageChunkIdx, entries)
	metalObjCSrc, err := emitRustMetalObjC(bundleName, mb, webEntries)
	if err != nil {
		return nil, err
	}
	rustSrc, err := emitRustBindingsSource(bundleName, modStruct, prov, treg, manifest, entries)
	if err != nil {
		return nil, err
	}

	return &CompiledRustBundle{
		BundleName:       bundleName,
		ModuleStructName: modStruct,
		ManifestJSON:     manifestJSON,
		MetalSource:      metalSrc,
		HeaderABI:        lamRustABIHeaderSource,
		RegistryCSource:  regCSrc,
		MetalObjCSource:  metalObjCSrc,
		CFiles:           cFiles,
		RustSource:       rustSrc,
		KernelNames:      kernelNames,
		StageNames:       append([]string(nil), mb.allStageNames...),
		Provenance:       prov,
	}, nil
}

// WriteRustBundle writes a compiled `-target rust` directory for Cargo `build.rs` (`lam-build`) or Bazel.
func WriteRustBundle(corpora []*ast.Corpus, opts CompileRustOptions, outDir string) (*CompiledRustBundle, error) {
	b, err := CompileRustBundle(corpora, opts)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, err
	}
	// Remove stale c_k*.c files if kernel count shrank across incremental rebuilds
	if existing, err := os.ReadDir(outDir); err == nil {
		for _, de := range existing {
			nm := de.Name()
			if strings.HasPrefix(nm, "c_k") && strings.HasSuffix(nm, ".c") {
				if _, keep := b.CFiles[nm]; !keep {
					_ = os.Remove(filepath.Join(outDir, nm))
				}
			}
		}
	}
	files := map[string]string{
		"manifest.json":     b.ManifestJSON,
		"kernels.metal":     b.MetalSource,
		"lam_rust_abi.h":    b.HeaderABI,
		"bundle_registry.c": b.RegistryCSource,
		"bundle_metal.m":    b.MetalObjCSource,
		"bindings.rs":       b.RustSource,
	}
	for name, content := range b.CFiles {
		files[name] = content
	}
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(outDir, name), []byte(content), 0o644); err != nil {
			return nil, err
		}
	}
	return b, nil
}

// --- Unified-Layout C99 Wrappers (`TargetMetal` byte layout for ALL buffers and values) ---

const lamRustCpuTapeStructC = `
typedef struct LamRustCpuTape {
    int32_t  dim_count;
    int32_t* dims;
    int32_t  leaf_count;
    void**   leaf_ptrs;
} LamRustCpuTape;
`

func emitRustPrimalCFile(bundleName string, rent *rustKernelEntry) string {
	ent := rent.web
	var sb strings.Builder
	sb.WriteString(ent.PrimalCK.Source)
	sb.WriteString("\n// --- Unified-Layout Rust C-ABI Primal Wrapper ---\n")

	plan := ent.PrimalPlan
	reg := newLayCTypeReg(TargetC)
	for _, in := range plan.Inputs {
		if in.IsBuf {
			reg.cType(in.ElemShape)
		} else {
			reg.cType(in.HostShape)
		}
	}
	for _, out := range plan.Outputs {
		if out.IsBuf {
			reg.cType(out.ElemShape)
		} else {
			reg.cType(out.HostShape)
		}
	}

	dimIdx := map[string]int{}
	for i, dp := range plan.DimParams {
		dimIdx[dp] = i
	}
	dimExpr := func(dp string) string { return fmt.Sprintf("dims[%d]", dimIdx[dp]) }

	fmt.Fprintf(&sb, "int32_t lam_rb_%s_call_c_%d(\n", bundleName, ent.Index)
	sb.WriteString("    const int32_t* dims,\n")
	sb.WriteString("    const void* const* in_bufs, const void* const* in_vals,\n")
	sb.WriteString("    void* const* out_bufs, void* const* out_vals,\n")
	sb.WriteString("    uint32_t* fault_bits\n")
	sb.WriteString(") {\n")
	emitRustUnifiedPlanCallC(&sb, plan, reg, ent.PrimalCK.FnName, dimExpr,
		func(i int, in LayLeafABI, inBufIdx, inValIdx int) (string, string) {
			if in.IsBuf {
				return fmt.Sprintf("in_bufs[%d]", inBufIdx), ""
			}
			return "", fmt.Sprintf("in_vals[%d]", inValIdx)
		},
		func(i int, out LayLeafABI, outBufIdx, outValIdx int) (string, string) {
			if out.IsBuf {
				return fmt.Sprintf("out_bufs[%d]", outBufIdx), ""
			}
			return "", fmt.Sprintf("out_vals[%d]", outValIdx)
		},
		nil,
	)
	sb.WriteString("}\n")
	return sb.String()
}

func emitRustFwdCFile(bundleName string, rent *rustKernelEntry) string {
	ent := rent.web
	var sb strings.Builder
	sb.WriteString(rent.FwdCK.Source)
	sb.WriteString("\n// --- Unified-Layout Rust C-ABI @grad Forward Wrapper ---\n")
	sb.WriteString(lamRustCpuTapeStructC)

	plan := ent.FwdPlan
	reg := newLayCTypeReg(TargetC)
	for _, in := range plan.Inputs {
		if in.IsBuf {
			reg.cType(in.ElemShape)
		} else {
			reg.cType(in.HostShape)
		}
	}
	for _, out := range plan.Outputs {
		if out.IsBuf {
			reg.cType(out.ElemShape)
		} else {
			reg.cType(out.HostShape)
		}
	}

	dimIdx := map[string]int{}
	for i, dp := range plan.DimParams {
		dimIdx[dp] = i
	}
	dimExpr := func(dp string) string { return fmt.Sprintf("dims[%d]", dimIdx[dp]) }

	fmt.Fprintf(&sb, "int32_t lam_rb_%s_call_c_fwd_%d(\n", bundleName, ent.Index)
	sb.WriteString("    const int32_t* dims,\n")
	sb.WriteString("    const void* const* in_bufs, const void* const* in_vals,\n")
	sb.WriteString("    void* const* out_bufs, void* const* out_vals,\n")
	sb.WriteString("    void** cpu_tape_out,\n")
	sb.WriteString("    uint32_t* fault_bits\n")
	sb.WriteString(") {\n")
	sb.WriteString("    if (!cpu_tape_out) return 5;\n")
	sb.WriteString("    *cpu_tape_out = NULL;\n")

	// Allocate LamRustCpuTape holding dims + tape leaves (stored in unified TargetMetal byte layout!)
	nLeaves := len(ent.TapeLeaves)
	sb.WriteString("    LamRustCpuTape* _tape = (LamRustCpuTape*)calloc(1, sizeof(LamRustCpuTape));\n")
	sb.WriteString("    if (!_tape) return 3;\n")
	fmt.Fprintf(&sb, "    _tape->dim_count = %d;\n", len(plan.DimParams))
	if len(plan.DimParams) > 0 {
		fmt.Fprintf(&sb, "    _tape->dims = (int32_t*)malloc(sizeof(int32_t) * %du);\n", len(plan.DimParams))
		sb.WriteString("    if (!_tape->dims) { free(_tape); return 3; }\n")
		fmt.Fprintf(&sb, "    memcpy(_tape->dims, dims, sizeof(int32_t) * %du);\n", len(plan.DimParams))
	}
	fmt.Fprintf(&sb, "    _tape->leaf_count = %d;\n", nLeaves)
	if nLeaves > 0 {
		fmt.Fprintf(&sb, "    _tape->leaf_ptrs = (void**)calloc(%du, sizeof(void*));\n", nLeaves)
		sb.WriteString("    if (!_tape->leaf_ptrs) { free(_tape->dims); free(_tape); return 3; }\n")
	}

	if ent.PackedScalar {
		// Single packed pair output `(primal, tape)` in FwdPlan.Outputs[0]
		pairSh := DefaultConcreteShape(plan.Outputs[0].HostShape)
		pairMSz, _ := LayElemLayout(pairSh, TargetMetal)
		fmt.Fprintf(&sb, "    uint8_t _packed_pair[%d];\n", maxInt(1, pairMSz))
		fmt.Fprintf(&sb, "    memset(_packed_pair, 0, sizeof(_packed_pair));\n")
		emitRustUnifiedPlanCallC(&sb, plan, reg, rent.FwdCK.FnName, dimExpr,
			func(i int, in LayLeafABI, inBufIdx, inValIdx int) (string, string) {
				if in.IsBuf {
					return fmt.Sprintf("in_bufs[%d]", inBufIdx), ""
				}
				return "", fmt.Sprintf("in_vals[%d]", inValIdx)
			},
			func(i int, out LayLeafABI, outBufIdx, outValIdx int) (string, string) {
				return "", "_packed_pair"
			},
			func(s *strings.Builder, okLabel bool) {
				if !okLabel {
					s.WriteString("        if (_tape) {\n")
					s.WriteString("            if (_tape->leaf_ptrs) { for (int32_t _ti = 0; _ti < _tape->leaf_count; _ti++) free(_tape->leaf_ptrs[_ti]); free(_tape->leaf_ptrs); }\n")
					s.WriteString("            free(_tape->dims); free(_tape); _tape = NULL;\n")
					s.WriteString("        }\n")
					return
				}
				lSh := DefaultConcreteShape(*pairSh.Left)
				rSh := DefaultConcreteShape(*pairSh.Right)
				lMSz, _ := LayElemLayout(lSh, TargetMetal)
				rMSz, rMAl := LayElemLayout(rSh, TargetMetal)
				if lMSz > 0 {
					fmt.Fprintf(s, "    if (out_vals && out_vals[0]) memcpy(out_vals[0], _packed_pair, %du);\n", lMSz)
				}
				if nLeaves == 1 && rMSz > 0 {
					rOff := alignUpInt(lMSz, rMAl)
					fmt.Fprintf(s, "    _tape->leaf_ptrs[0] = malloc(%du);\n", rMSz)
					s.WriteString("    if (!_tape->leaf_ptrs[0]) { _rc = 3; goto _c_cleanup; }\n")
					fmt.Fprintf(s, "    memcpy(_tape->leaf_ptrs[0], _packed_pair + %d, %du);\n", rOff, rMSz)
				}
				s.WriteString("    *cpu_tape_out = _tape;\n")
			},
		)
	} else {
		// Pre-allocate tape leaf buffers/scalars in unified TargetMetal layout
		for ti, tl := range ent.TapeLeaves {
			fo := plan.Outputs[ent.PrimalOutCnt+ti]
			if tl.IsBuf {
				mSz, _ := LayElemLayout(fo.ElemShape, TargetMetal)
				cntE := layDimCExprWeb(fo.Dim, dimExpr)
				fmt.Fprintf(&sb, "    {\n        int64_t _tc = %s; if (_tc < 0) _tc = 0;\n", cntE)
				fmt.Fprintf(&sb, "        size_t _tb = (size_t)(_tc > 0 ? _tc : 1) * %du;\n", maxInt(1, mSz))
				fmt.Fprintf(&sb, "        _tape->leaf_ptrs[%d] = calloc(1, _tb);\n", ti)
				fmt.Fprintf(&sb, "        if (!_tape->leaf_ptrs[%d]) {\n", ti)
				sb.WriteString("            for (int32_t _k = 0; _k < _tape->leaf_count; _k++) free(_tape->leaf_ptrs[_k]);\n")
				sb.WriteString("            free(_tape->leaf_ptrs); free(_tape->dims); free(_tape); return 3;\n        }\n    }\n")
			} else {
				mSz, _ := LayElemLayout(fo.HostShape, TargetMetal)
				fmt.Fprintf(&sb, "    _tape->leaf_ptrs[%d] = calloc(1, %du);\n", ti, maxInt(1, mSz))
				fmt.Fprintf(&sb, "    if (!_tape->leaf_ptrs[%d]) {\n", ti)
				sb.WriteString("        for (int32_t _k = 0; _k < _tape->leaf_count; _k++) free(_tape->leaf_ptrs[_k]);\n")
				sb.WriteString("        free(_tape->leaf_ptrs); free(_tape->dims); free(_tape); return 3;\n    }\n")
			}
		}

		// Map primal outputs (< PrimalOutCnt) to out_bufs/out_vals and tape outputs (>= PrimalOutCnt) to _tape->leaf_ptrs
		primalBufIdxByOut := map[int]int{}
		primalValIdxByOut := map[int]int{}
		pb, pv := 0, 0
		for oi := 0; oi < ent.PrimalOutCnt; oi++ {
			if plan.Outputs[oi].IsBuf {
				primalBufIdxByOut[oi] = pb
				pb++
			} else {
				primalValIdxByOut[oi] = pv
				pv++
			}
		}

		emitRustUnifiedPlanCallC(&sb, plan, reg, rent.FwdCK.FnName, dimExpr,
			func(i int, in LayLeafABI, inBufIdx, inValIdx int) (string, string) {
				if in.IsBuf {
					return fmt.Sprintf("in_bufs[%d]", inBufIdx), ""
				}
				return "", fmt.Sprintf("in_vals[%d]", inValIdx)
			},
			func(i int, out LayLeafABI, outBufIdx, outValIdx int) (string, string) {
				if i < ent.PrimalOutCnt {
					if out.IsBuf {
						return fmt.Sprintf("out_bufs[%d]", primalBufIdxByOut[i]), ""
					}
					return "", fmt.Sprintf("out_vals[%d]", primalValIdxByOut[i])
				}
				ti := i - ent.PrimalOutCnt
				if out.IsBuf {
					return fmt.Sprintf("_tape->leaf_ptrs[%d]", ti), ""
				}
				return "", fmt.Sprintf("_tape->leaf_ptrs[%d]", ti)
			},
			func(s *strings.Builder, okLabel bool) {
				if !okLabel {
					s.WriteString("        if (_tape) {\n")
					s.WriteString("            if (_tape->leaf_ptrs) { for (int32_t _ti = 0; _ti < _tape->leaf_count; _ti++) free(_tape->leaf_ptrs[_ti]); free(_tape->leaf_ptrs); }\n")
					s.WriteString("            free(_tape->dims); free(_tape); _tape = NULL;\n")
					s.WriteString("        }\n")
					return
				}
				s.WriteString("    *cpu_tape_out = _tape;\n")
			},
		)
	}
	sb.WriteString("}\n")
	return sb.String()
}

func emitRustBwdCFile(bundleName string, rent *rustKernelEntry) string {
	ent := rent.web
	var sb strings.Builder
	sb.WriteString(rent.BwdCK.Source)
	sb.WriteString("\n// --- Unified-Layout Rust C-ABI @grad Backward Wrapper ---\n")
	sb.WriteString(lamRustCpuTapeStructC)

	plan := ent.BwdPlan
	reg := newLayCTypeReg(TargetC)
	for _, in := range plan.Inputs {
		if in.IsBuf {
			reg.cType(in.ElemShape)
		} else {
			reg.cType(in.HostShape)
		}
	}
	for _, out := range plan.Outputs {
		if out.IsBuf {
			reg.cType(out.ElemShape)
		} else {
			reg.cType(out.HostShape)
		}
	}

	fwdDimMap := map[string]int{}
	for i, dp := range ent.FwdPlan.DimParams {
		fwdDimMap[dp] = i
	}

	fmt.Fprintf(&sb, "int32_t lam_rb_%s_call_c_bwd_%d(\n", bundleName, ent.Index)
	sb.WriteString("    void* cpu_tape,\n")
	sb.WriteString("    const void* const* cot_bufs, const void* const* cot_vals,\n")
	sb.WriteString("    void* const* grad_bufs, void* const* grad_vals,\n")
	sb.WriteString("    uint32_t* fault_bits\n")
	sb.WriteString(") {\n")
	sb.WriteString("    if (!cpu_tape) return 5;\n")
	sb.WriteString("    LamRustCpuTape* _tape = (LamRustCpuTape*)cpu_tape;\n")
	fmt.Fprintf(&sb, "    int32_t dims[%d];\n", maxInt(1, len(plan.DimParams)))
	for i, dp := range plan.DimParams {
		if fi, ok := fwdDimMap[dp]; ok {
			fmt.Fprintf(&sb, "    dims[%d] = _tape->dims[%d];\n", i, fi)
		} else {
			fmt.Fprintf(&sb, "    dims[%d] = 0;\n", i)
		}
	}
	sb.WriteString("    (void)dims;\n")

	dimIdx := map[string]int{}
	for i, dp := range plan.DimParams {
		dimIdx[dp] = i
	}
	dimExpr := func(dp string) string { return fmt.Sprintf("dims[%d]", dimIdx[dp]) }

	nTape := len(ent.TapeLeaves)
	cotBufByIn := map[int]int{}
	cotValByIn := map[int]int{}
	cb, cv := 0, 0
	for ii := nTape; ii < len(plan.Inputs); ii++ {
		if plan.Inputs[ii].IsBuf {
			cotBufByIn[ii] = cb
			cb++
		} else {
			cotValByIn[ii] = cv
			cv++
		}
	}

	emitRustUnifiedPlanCallC(&sb, plan, reg, rent.BwdCK.FnName, dimExpr,
		func(i int, in LayLeafABI, _, _ int) (string, string) {
			if i < nTape {
				if in.IsBuf {
					return fmt.Sprintf("_tape->leaf_ptrs[%d]", i), ""
				}
				return "", fmt.Sprintf("_tape->leaf_ptrs[%d]", i)
			}
			if in.IsBuf {
				return fmt.Sprintf("cot_bufs[%d]", cotBufByIn[i]), ""
			}
			return "", fmt.Sprintf("cot_vals[%d]", cotValByIn[i])
		},
		func(i int, out LayLeafABI, outBufIdx, outValIdx int) (string, string) {
			if out.IsBuf {
				return fmt.Sprintf("grad_bufs[%d]", outBufIdx), ""
			}
			return "", fmt.Sprintf("grad_vals[%d]", outValIdx)
		},
		nil,
	)
	sb.WriteString("}\n")
	return sb.String()
}

func emitRustUnifiedPlanCallC(
	sb *strings.Builder,
	plan *LayKernelPlan,
	reg *layCTypeReg,
	fnName string,
	dimExpr func(dp string) string,
	resolveIn func(i int, in LayLeafABI, inBufIdx, inValIdx int) (bufPtrExpr string, valPtrExpr string),
	resolveOut func(i int, out LayLeafABI, outBufIdx, outValIdx int) (bufPtrExpr string, valPtrExpr string),
	postHook func(sb *strings.Builder, ok bool),
) {
	sb.WriteString("    uint32_t _local_flt = 0u;\n")
	sb.WriteString("    uint32_t* _flt = fault_bits ? fault_bits : &_local_flt;\n")
	sb.WriteString("    *_flt = 0u;\n")
	sb.WriteString("    int32_t _rc = 0;\n")
	sb.WriteString("    uint8_t _zero_byte = 0u;\n")
	sb.WriteString("    (void)_rc; (void)_zero_byte;\n")
	if len(plan.DimParams) > 0 {
		fmt.Fprintf(sb, "    for (int _di = 0; _di < %d; _di++) {\n", len(plan.DimParams))
		sb.WriteString("        if (dims[_di] < 0) { *_flt |= LAM_FAULT_OOB; _rc = 0; goto _c_cleanup_err; }\n")
		sb.WriteString("    }\n")
	}

	var callArgs []string
	for i := range plan.DimParams {
		callArgs = append(callArgs, fmt.Sprintf("dims[%d]", i))
	}

	var frees []string
	for i, in := range plan.Inputs {
		if in.IsBuf && shapeLayoutDiffersMetalVsC(in.ElemShape) {
			cTy := reg.cType(in.ElemShape)
			tmpVar := fmt.Sprintf("_itmp_%d", i)
			fmt.Fprintf(sb, "    %s* %s = NULL;\n", cTy, tmpVar)
			frees = append(frees, tmpVar)
		}
	}
	for i, out := range plan.Outputs {
		if out.IsBuf && shapeLayoutDiffersMetalVsC(out.ElemShape) {
			cTy := reg.cType(out.ElemShape)
			tmpVar := fmt.Sprintf("_otmp_%d", i)
			fmt.Fprintf(sb, "    %s* %s = NULL;\n", cTy, tmpVar)
			frees = append(frees, tmpVar)
		}
	}

	type outBufNarrow struct {
		tmpVar  string
		dstExpr string
		shape   Shape
		cntVar  string
		mSz     int
		cSz     int
	}
	type outValNarrow struct {
		tmpVar  string
		dstExpr string
		shape   Shape
		mSz     int
	}
	var bufNarrows []outBufNarrow
	var valNarrows []outValNarrow

	inBufIdx, inValIdx := 0, 0
	for i, in := range plan.Inputs {
		bufExpr, valExpr := resolveIn(i, in, inBufIdx, inValIdx)
		if in.IsBuf {
			inBufIdx++
			cTy := reg.cType(in.ElemShape)
			mSz, _ := LayElemLayout(in.ElemShape, TargetMetal)
			if mSz == 0 {
				callArgs = append(callArgs, fmt.Sprintf("(const %s*)(%s ? %s : (const void*)&_zero_byte)", cTy, bufExpr, bufExpr))
			} else if shapeLayoutDiffersMetalVsC(in.ElemShape) {
				cSz, _ := LayElemLayout(in.ElemShape, TargetC)
				cntVar := fmt.Sprintf("_icnt_%d", i)
				tmpVar := fmt.Sprintf("_itmp_%d", i)
				fmt.Fprintf(sb, "    int64_t %s = %s;\n", cntVar, layDimCExprWeb(in.Dim, dimExpr))
				fmt.Fprintf(sb, "    if (%s < 0) { *_flt |= LAM_FAULT_OOB; goto _c_cleanup_err; }\n", cntVar)
				fmt.Fprintf(sb, "    if (%s > (int64_t)(SIZE_MAX / %du)) { _rc = 3; goto _c_cleanup_err; }\n", cntVar, maxInt(1, cSz))
				fmt.Fprintf(sb, "    %s = (%s*)malloc((size_t)(%s > 0 ? %s : 1) * %du);\n", tmpVar, cTy, cntVar, cntVar, cSz)
				fmt.Fprintf(sb, "    if (!%s) { _rc = 3; goto _c_cleanup_err; }\n", tmpVar)
				fmt.Fprintf(sb, "    {\n        const uint8_t* _src = (const uint8_t*)(%s);\n        uint8_t* _dst = (uint8_t*)%s;\n", bufExpr, tmpVar)
				fmt.Fprintf(sb, "        for (int64_t _i = 0; _i < %s; _i++) {\n", cntVar)
				emitShapeCopyMetalToC(sb, in.ElemShape, fmt.Sprintf("(_src + (size_t)_i * %du)", mSz), fmt.Sprintf("(_dst + (size_t)_i * %du)", cSz), "            ", 0)
				sb.WriteString("        }\n    }\n")
				callArgs = append(callArgs, tmpVar)
			} else {
				callArgs = append(callArgs, fmt.Sprintf("(const %s*)(%s)", cTy, bufExpr))
			}
		} else {
			inValIdx++
			cTy := reg.cType(in.HostShape)
			mSz, _ := LayElemLayout(in.HostShape, TargetMetal)
			if mSz == 0 {
				callArgs = append(callArgs, fmt.Sprintf("(%s)0", cTy))
			} else if shapeLayoutDiffersMetalVsC(in.HostShape) {
				tmpVal := fmt.Sprintf("_ival_%d", i)
				fmt.Fprintf(sb, "    %s %s; memset(&%s, 0, sizeof(%s));\n", cTy, tmpVal, tmpVal, tmpVal)
				emitShapeCopyMetalToC(sb, in.HostShape, fmt.Sprintf("((const uint8_t*)(%s))", valExpr), fmt.Sprintf("((uint8_t*)&%s)", tmpVal), "    ", 0)
				callArgs = append(callArgs, tmpVal)
			} else {
				tmpVal := fmt.Sprintf("_ival_%d", i)
				fmt.Fprintf(sb, "    %s %s; memcpy(&%s, %s, sizeof(%s));\n", cTy, tmpVal, tmpVal, valExpr, tmpVal)
				callArgs = append(callArgs, tmpVal)
			}
		}
	}

	outBufIdx, outValIdx := 0, 0
	for i, out := range plan.Outputs {
		bufExpr, valExpr := resolveOut(i, out, outBufIdx, outValIdx)
		if out.IsBuf {
			outBufIdx++
			cTy := reg.cType(out.ElemShape)
			mSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
			if mSz == 0 {
				callArgs = append(callArgs, fmt.Sprintf("(%s*)(%s ? %s : (void*)&_zero_byte)", cTy, bufExpr, bufExpr))
			} else if shapeLayoutDiffersMetalVsC(out.ElemShape) {
				cSz, _ := LayElemLayout(out.ElemShape, TargetC)
				cntVar := fmt.Sprintf("_ocnt_%d", i)
				tmpVar := fmt.Sprintf("_otmp_%d", i)
				fmt.Fprintf(sb, "    int64_t %s = %s;\n", cntVar, layDimCExprWeb(out.Dim, dimExpr))
				fmt.Fprintf(sb, "    if (%s < 0) { *_flt |= LAM_FAULT_OOB; goto _c_cleanup_err; }\n", cntVar)
				fmt.Fprintf(sb, "    if (%s > (int64_t)(SIZE_MAX / %du)) { _rc = 3; goto _c_cleanup_err; }\n", cntVar, maxInt(1, cSz))
				fmt.Fprintf(sb, "    %s = (%s*)calloc((size_t)(%s > 0 ? %s : 1), %du);\n", tmpVar, cTy, cntVar, cntVar, cSz)
				fmt.Fprintf(sb, "    if (!%s) { _rc = 3; goto _c_cleanup_err; }\n", tmpVar)
				callArgs = append(callArgs, tmpVar)
				bufNarrows = append(bufNarrows, outBufNarrow{tmpVar: tmpVar, dstExpr: bufExpr, shape: out.ElemShape, cntVar: cntVar, mSz: mSz, cSz: cSz})
			} else {
				callArgs = append(callArgs, fmt.Sprintf("(%s*)(%s)", cTy, bufExpr))
			}
		} else {
			outValIdx++
			cTy := reg.cType(out.HostShape)
			mSz, _ := LayElemLayout(out.HostShape, TargetMetal)
			tmpVal := fmt.Sprintf("_oval_%d", i)
			fmt.Fprintf(sb, "    %s %s; memset(&%s, 0, sizeof(%s));\n", cTy, tmpVal, tmpVal, tmpVal)
			callArgs = append(callArgs, "&"+tmpVal)
			if mSz > 0 {
				valNarrows = append(valNarrows, outValNarrow{tmpVar: tmpVal, dstExpr: valExpr, shape: out.HostShape, mSz: mSz})
			}
		}
	}
	callArgs = append(callArgs, "_flt")

	fmt.Fprintf(sb, "    %s(%s);\n", fnName, strings.Join(callArgs, ", "))

	for _, nr := range bufNarrows {
		fmt.Fprintf(sb, "    {\n        const uint8_t* _src = (const uint8_t*)%s;\n        uint8_t* _dst = (uint8_t*)(%s);\n", nr.tmpVar, nr.dstExpr)
		fmt.Fprintf(sb, "        for (int64_t _i = 0; _i < %s; _i++) {\n", nr.cntVar)
		emitShapeCopyCToMetal(sb, nr.shape, fmt.Sprintf("(_src + (size_t)_i * %du)", nr.cSz), fmt.Sprintf("(_dst + (size_t)_i * %du)", nr.mSz), "            ", 0)
		sb.WriteString("        }\n    }\n")
	}
	for _, vr := range valNarrows {
		if shapeLayoutDiffersMetalVsC(vr.shape) {
			fmt.Fprintf(sb, "    if (%s) {\n", vr.dstExpr)
			emitShapeCopyCToMetal(sb, vr.shape, fmt.Sprintf("((const uint8_t*)&%s)", vr.tmpVar), fmt.Sprintf("((uint8_t*)(%s))", vr.dstExpr), "        ", 0)
			sb.WriteString("    }\n")
		} else {
			fmt.Fprintf(sb, "    if (%s) memcpy(%s, &%s, %du);\n", vr.dstExpr, vr.dstExpr, vr.tmpVar, vr.mSz)
		}
	}

	if postHook != nil {
		postHook(sb, true)
	}
	sb.WriteString("    goto _c_cleanup;\n")
	sb.WriteString("_c_cleanup_err:\n")
	if postHook != nil {
		postHook(sb, false)
	}
	sb.WriteString("_c_cleanup:\n")
	for i := len(frees) - 1; i >= 0; i-- {
		fmt.Fprintf(sb, "    free(%s);\n", frees[i])
	}
	sb.WriteString("    return _rc;\n")
}

// --- Portable ISO C99 Registry (`bundle_registry.c`) + macOS Metal Unit (`bundle_metal.m`) ---

func emitRustRegistryC(
	bundleName, manifestJSON, metalPreamble string,
	metalChunks []string,
	stageChunkIdx []int,
	entries []*rustKernelEntry,
) string {
	var sb strings.Builder
	sb.WriteString("// Generated by Laminate (`lam compile -target rust`) — DO NOT EDIT.\n")
	sb.WriteString("// Pure ISO C99 registry: compiles on Linux, macOS, and Windows.\n")
	sb.WriteString("#include <stdlib.h>\n#include <stdint.h>\n#include \"lam_rust_abi.h\"\n")
	sb.WriteString(lamRustCpuTapeStructC)
	sb.WriteString("\n")

	for _, rent := range entries {
		idx := rent.web.Index
		fmt.Fprintf(&sb, "extern int32_t lam_rb_%s_call_c_%d(const int32_t*, const void* const*, const void* const*, void* const*, void* const*, uint32_t*);\n", bundleName, idx)
		if rent.web.HasGrad {
			fmt.Fprintf(&sb, "extern int32_t lam_rb_%s_call_c_fwd_%d(const int32_t*, const void* const*, const void* const*, void* const*, void* const*, void**, uint32_t*);\n", bundleName, idx)
			fmt.Fprintf(&sb, "extern int32_t lam_rb_%s_call_c_bwd_%d(void*, const void* const*, const void* const*, void* const*, void* const*, uint32_t*);\n", bundleName, idx)
		}
	}

	emitCByteArrayString(&sb, "kLamBundleName", bundleName)
	emitCByteArrayString(&sb, "kLamManifestJSON", manifestJSON)

	sb.WriteString("\n#ifdef __APPLE__\n")
	fmt.Fprintf(&sb, "extern void* lam_rb_%s_create_metal_scratch(void* mtl_device);\n", bundleName)
	fmt.Fprintf(&sb, "extern void lam_rb_%s_destroy_metal_scratch(void* scratch);\n", bundleName)
	fmt.Fprintf(&sb, "extern int32_t lam_rb_%s_encode_metal(uint32_t, void*, void*, void**, void**, void*, size_t, void*, void*, const void* const*, const int32_t*, const void* const*, const void* const*, void* const*, void* const*);\n", bundleName)
	fmt.Fprintf(&sb, "extern int32_t lam_rb_%s_encode_metal_fwd(uint32_t, void*, void*, void**, void**, void*, size_t, void*, void*, const void* const*, const int32_t*, const void* const*, const void* const*, void* const*, void* const*, void**);\n", bundleName)
	fmt.Fprintf(&sb, "extern int32_t lam_rb_%s_encode_metal_bwd(uint32_t, void*, void*, void**, void**, void*, size_t, void*, void*, const void* const*, void*, const void* const*, const void* const*, void* const*, void* const*);\n", bundleName)
	fmt.Fprintf(&sb, "extern void lam_rb_%s_destroy_metal_tape(uint32_t, void*);\n", bundleName)
	emitCByteArrayString(&sb, "kLamMetalPreamble", metalPreamble)
	for ci, chunk := range metalChunks {
		emitCByteArrayString(&sb, fmt.Sprintf("kLamMetalChunk_%d", ci), chunk)
	}
	sb.WriteString("static const char* const kLamMetalChunks[] = {")
	if len(metalChunks) == 0 {
		sb.WriteString(" NULL ")
	} else {
		for ci := range metalChunks {
			if ci > 0 {
				sb.WriteString(",")
			}
			fmt.Fprintf(&sb, " kLamMetalChunk_%d", ci)
		}
		sb.WriteString(" ")
	}
	sb.WriteString("};\n")
	sb.WriteString("static const int32_t kLamStageChunkIdx[] = {")
	if len(stageChunkIdx) == 0 {
		sb.WriteString(" 0 ")
	} else {
		for si, cidx := range stageChunkIdx {
			if si > 0 {
				sb.WriteString(",")
			}
			fmt.Fprintf(&sb, " %d", cidx)
		}
		sb.WriteString(" ")
	}
	sb.WriteString("};\n")
	sb.WriteString("#endif\n")

	sb.WriteString(`
static int32_t _lam_call_c_dispatch(
    uint32_t kernel_index,
    const int32_t* dims,
    const void* const* in_bufs, const void* const* in_vals,
    void* const* out_bufs, void* const* out_vals,
    uint32_t* fault_bits
) {
    switch (kernel_index) {
`)
	for _, rent := range entries {
		idx := rent.web.Index
		fmt.Fprintf(&sb, "    case %du: return lam_rb_%s_call_c_%d(dims, in_bufs, in_vals, out_bufs, out_vals, fault_bits);\n", idx, bundleName, idx)
	}
	sb.WriteString("    default: return LAM_RUST_ERR_BAD_KERNEL;\n    }\n}\n\n")

	sb.WriteString(`static int32_t _lam_call_c_fwd_dispatch(
    uint32_t kernel_index,
    const int32_t* dims,
    const void* const* in_bufs, const void* const* in_vals,
    void* const* out_bufs, void* const* out_vals,
    void** cpu_tape_out,
    uint32_t* fault_bits
) {
    (void)dims; (void)in_bufs; (void)in_vals; (void)out_bufs; (void)out_vals; (void)cpu_tape_out; (void)fault_bits;
    switch (kernel_index) {
`)
	for _, rent := range entries {
		if rent.web.HasGrad {
			idx := rent.web.Index
			fmt.Fprintf(&sb, "    case %du: return lam_rb_%s_call_c_fwd_%d(dims, in_bufs, in_vals, out_bufs, out_vals, cpu_tape_out, fault_bits);\n", idx, bundleName, idx)
		}
	}
	sb.WriteString("    default: return LAM_RUST_ERR_NO_GRAD;\n    }\n}\n\n")

	sb.WriteString(`static int32_t _lam_call_c_bwd_dispatch(
    uint32_t kernel_index,
    void* cpu_tape,
    const void* const* cot_bufs, const void* const* cot_vals,
    void* const* grad_bufs, void* const* grad_vals,
    uint32_t* fault_bits
) {
    (void)cpu_tape; (void)cot_bufs; (void)cot_vals; (void)grad_bufs; (void)grad_vals; (void)fault_bits;
    switch (kernel_index) {
`)
	for _, rent := range entries {
		if rent.web.HasGrad {
			idx := rent.web.Index
			fmt.Fprintf(&sb, "    case %du: return lam_rb_%s_call_c_bwd_%d(cpu_tape, cot_bufs, cot_vals, grad_bufs, grad_vals, fault_bits);\n", idx, bundleName, idx)
		}
	}
	sb.WriteString("    default: return LAM_RUST_ERR_NO_GRAD;\n    }\n}\n\n")

	sb.WriteString(`static void _lam_destroy_c_tape(uint32_t kernel_index, void* cpu_tape) {
    (void)kernel_index;
    if (!cpu_tape) return;
    LamRustCpuTape* t = (LamRustCpuTape*)cpu_tape;
    if (t->leaf_ptrs) {
        for (int32_t i = 0; i < t->leaf_count; i++) {
            free(t->leaf_ptrs[i]);
        }
        free(t->leaf_ptrs);
    }
    free(t->dims);
    free(t);
}

static const LamRustBundleDesc kLamRustBundleDesc = {
    .abi_version           = LAM_RUST_ABI_VERSION,
    .struct_size           = (uint32_t)sizeof(LamRustBundleDesc),
    .bundle_name           = kLamBundleName,
    .manifest_json         = kLamManifestJSON,
    .metal_source          = NULL,
    .call_c                = _lam_call_c_dispatch,
    .call_c_fwd            = _lam_call_c_fwd_dispatch,
    .call_c_bwd            = _lam_call_c_bwd_dispatch,
    .destroy_c_tape        = _lam_destroy_c_tape,
#ifdef __APPLE__
`)
	fmt.Fprintf(&sb, "    .create_metal_scratch  = lam_rb_%s_create_metal_scratch,\n", bundleName)
	fmt.Fprintf(&sb, "    .destroy_metal_scratch = lam_rb_%s_destroy_metal_scratch,\n", bundleName)
	fmt.Fprintf(&sb, "    .encode_metal          = lam_rb_%s_encode_metal,\n", bundleName)
	fmt.Fprintf(&sb, "    .encode_metal_fwd      = lam_rb_%s_encode_metal_fwd,\n", bundleName)
	fmt.Fprintf(&sb, "    .encode_metal_bwd      = lam_rb_%s_encode_metal_bwd,\n", bundleName)
	fmt.Fprintf(&sb, "    .destroy_metal_tape    = lam_rb_%s_destroy_metal_tape,\n", bundleName)
	sb.WriteString("    .metal_preamble        = kLamMetalPreamble,\n")
	fmt.Fprintf(&sb, "    .metal_chunk_count     = %du,\n", len(metalChunks))
	sb.WriteString("    .metal_chunks          = kLamMetalChunks,\n")
	sb.WriteString("    .stage_chunk_indices   = kLamStageChunkIdx,\n")
	sb.WriteString(`#else
    .create_metal_scratch  = NULL,
    .destroy_metal_scratch = NULL,
    .encode_metal          = NULL,
    .encode_metal_fwd      = NULL,
    .encode_metal_bwd      = NULL,
    .destroy_metal_tape    = NULL,
    .metal_preamble        = NULL,
    .metal_chunk_count     = 0u,
    .metal_chunks          = NULL,
    .stage_chunk_indices   = NULL,
#endif
};

`)
	fmt.Fprintf(&sb, "__attribute__((visibility(\"default\")))\nconst LamRustBundleDesc* lam_rust_bundle_%s(void) {\n    return &kLamRustBundleDesc;\n}\n", bundleName)
	return sb.String()
}

func emitRustMetalObjC(bundleName string, mb *swiftMetalModuleBuilder, entries []*webKernelEntry) (string, error) {
	// Reuse emitWebRegistryObjC and expose bundle-prefixed Metal functions without global symbol collisions!
	raw, err := emitWebRegistryObjC(bundleName, "{}", mb, entries)
	if err != nil {
		return "", err
	}
	// Strip the trailing `_lam_call_c_dispatch` and `lam_bundle_descriptor` from `emitWebRegistryObjC`,
	// and export bundle-prefixed Metal symbols for `bundle_registry.c`.
	cutMarker := "static int32_t _lam_call_c_dispatch("
	cutIdx := strings.Index(raw, cutMarker)
	if cutIdx < 0 {
		return "", fmt.Errorf("internal error: could not locate _lam_call_c_dispatch in generated Metal registry")
	}
	prefix := raw[:cutIdx]
	// Remove extern lam_web_call_c_* lines (not needed in bundle_metal.m)
	var cleanLines []string
	for _, ln := range strings.Split(prefix, "\n") {
		if strings.HasPrefix(strings.TrimSpace(ln), "extern int32_t lam_web_call_c_") {
			continue
		}
		cleanLines = append(cleanLines, ln)
	}

	var sb strings.Builder
	sb.WriteString("#ifdef __APPLE__\n")
	sb.WriteString(strings.Join(cleanLines, "\n"))
	sb.WriteString("\n")

	// Emit `_lam_encode_fwd_dispatch` and `_lam_encode_bwd_dispatch`
	sb.WriteString(`static int32_t _lam_encode_fwd_dispatch(
    uint32_t kernel_index,
    void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
    void* host_mtl_buf, size_t host_offset,
    void* fault_mtl_buf, void* scratch, const void* const* psos,
    const int32_t* dims,
    const void* const* in_bufs, const void* const* in_vals,
    void* const* out_bufs, void* const* out_vals,
    void** tape_out
) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)mtl_queue;
    id<MTLBuffer> flt = (__bridge id<MTLBuffer>)fault_mtl_buf;
    LamWebScratch* scr = (LamWebScratch*)scratch;
    const void* const* p = psos;
    (void)dev; (void)q; (void)cb_io; (void)enc_io; (void)host_mtl_buf; (void)host_offset;
    (void)flt; (void)scr; (void)p; (void)dims; (void)in_bufs; (void)in_vals; (void)out_bufs; (void)out_vals; (void)tape_out;
    switch (kernel_index) {
`)
	for _, ent := range entries {
		if ent.HasGrad {
			fmt.Fprintf(&sb, "    case %du: return _lam_encode_fwd_%d(dev, q, cb_io, enc_io, host_mtl_buf, host_offset, flt, scr, p, dims, in_bufs, in_vals, out_bufs, out_vals, tape_out);\n", ent.Index, ent.Index)
		}
	}
	sb.WriteString("    default: return LAM_WEB_ERR_NO_GRAD;\n    }\n}\n\n")

	sb.WriteString(`static int32_t _lam_encode_bwd_dispatch(
    uint32_t kernel_index,
    void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
    void* host_mtl_buf, size_t host_offset,
    void* fault_mtl_buf, void* scratch, const void* const* psos,
    void* tape,
    const void* const* cot_bufs, const void* const* cot_vals,
    void* const* grad_bufs, void* const* grad_vals
) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)mtl_queue;
    id<MTLBuffer> flt = (__bridge id<MTLBuffer>)fault_mtl_buf;
    LamWebScratch* scr = (LamWebScratch*)scratch;
    const void* const* p = psos;
    (void)dev; (void)q; (void)cb_io; (void)enc_io; (void)host_mtl_buf; (void)host_offset;
    (void)flt; (void)scr; (void)p; (void)tape; (void)cot_bufs; (void)cot_vals; (void)grad_bufs; (void)grad_vals;
    switch (kernel_index) {
`)
	for _, ent := range entries {
		if ent.HasGrad {
			fmt.Fprintf(&sb, "    case %du: return _lam_encode_bwd_%d(dev, q, cb_io, enc_io, host_mtl_buf, host_offset, flt, scr, p, tape, cot_bufs, cot_vals, grad_bufs, grad_vals);\n", ent.Index, ent.Index)
		}
	}
	sb.WriteString("    default: return LAM_WEB_ERR_NO_GRAD;\n    }\n}\n\n")

	fmt.Fprintf(&sb, "void* lam_rb_%s_create_metal_scratch(void* mtl_device) { (void)kLamManifestJSON; return _lam_create_scratch(mtl_device); }\n", bundleName)
	fmt.Fprintf(&sb, "void lam_rb_%s_destroy_metal_scratch(void* scratch) { _lam_destroy_scratch(scratch); }\n", bundleName)
	fmt.Fprintf(&sb, `int32_t lam_rb_%s_encode_metal(
    uint32_t kernel_index, void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
    void* host_mtl_buf, size_t host_offset, void* fault_mtl_buf, void* scratch, const void* const* psos,
    const int32_t* dims, const void* const* in_bufs, const void* const* in_vals, void* const* out_bufs, void* const* out_vals
) {
    return _lam_encode_metal_dispatch(kernel_index, mtl_device, mtl_queue, cb_io, enc_io, host_mtl_buf, host_offset, fault_mtl_buf, scratch, psos, dims, in_bufs, in_vals, out_bufs, out_vals);
}
`, bundleName)
	fmt.Fprintf(&sb, `int32_t lam_rb_%s_encode_metal_fwd(
    uint32_t kernel_index, void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
    void* host_mtl_buf, size_t host_offset, void* fault_mtl_buf, void* scratch, const void* const* psos,
    const int32_t* dims, const void* const* in_bufs, const void* const* in_vals, void* const* out_bufs, void* const* out_vals, void** tape_out
) {
    return _lam_encode_fwd_dispatch(kernel_index, mtl_device, mtl_queue, cb_io, enc_io, host_mtl_buf, host_offset, fault_mtl_buf, scratch, psos, dims, in_bufs, in_vals, out_bufs, out_vals, tape_out);
}
`, bundleName)
	fmt.Fprintf(&sb, `int32_t lam_rb_%s_encode_metal_bwd(
    uint32_t kernel_index, void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
    void* host_mtl_buf, size_t host_offset, void* fault_mtl_buf, void* scratch, const void* const* psos,
    void* tape, const void* const* cot_bufs, const void* const* cot_vals, void* const* grad_bufs, void* const* grad_vals
) {
    return _lam_encode_bwd_dispatch(kernel_index, mtl_device, mtl_queue, cb_io, enc_io, host_mtl_buf, host_offset, fault_mtl_buf, scratch, psos, tape, cot_bufs, cot_vals, grad_bufs, grad_vals);
}
`, bundleName)
	fmt.Fprintf(&sb, "void lam_rb_%s_destroy_metal_tape(uint32_t kernel_index, void* tape) { (void)kernel_index; _lam_destroy_tape(tape); }\n", bundleName)
	sb.WriteString("#endif // __APPLE__\n")

	// Include `lam_bundle_abi.h` definitions inline so `bundle_metal.m` doesn't need a separate header file
	out := strings.Replace(sb.String(), "#include \"lam_bundle_abi.h\"", lamBundleABIHeaderSource, 1)
	return out, nil
}

// --- Safe Typed Rust Bindings Emitter (`bindings.rs`) ---

func rustTypeExprForManifestType(ty string, treg *webTypeReg) string {
	switch ty {
	case "f32":
		return "f32"
	case "f64":
		return "f64"
	case "i32":
		return "i32"
	case "bool":
		return "::lam_rt::LamBool"
	case "zero":
		return "()"
	}
	if st, ok := treg.structs[ty]; ok {
		if st.MetalSize == 0 {
			return "()"
		}
		if st.Kind == "array" {
			return fmt.Sprintf("[%s; %d]", rustTypeExprForManifestType(st.Elem, treg), st.Len)
		}
	}
	return rustIdent(ty)
}

func emitRustDimExpr(d LayDim, dimVar func(dp string) string) string {
	if d.HostVar != "" {
		return "0usize"
	}
	if len(d.Atoms) == 0 {
		if d.Concrete > 0 {
			return fmt.Sprintf("%dusize", d.Concrete)
		}
		return "0usize"
	}
	if len(d.Atoms) == 1 {
		a := d.Atoms[0]
		if _, err := strconv.Atoi(a); err == nil {
			return fmt.Sprintf("%dusize", mustAtoi(a))
		}
		return fmt.Sprintf("%s as usize", dimVar(a))
	}
	parts := make([]string, 0, len(d.Atoms))
	for _, a := range d.Atoms {
		if _, err := strconv.Atoi(a); err == nil {
			parts = append(parts, fmt.Sprintf("%dusize", mustAtoi(a)))
		} else {
			parts = append(parts, fmt.Sprintf("(%s as usize)", dimVar(a)))
		}
	}
	return strings.Join(parts, " * ")
}

func mustAtoi(s string) int {
	v, _ := strconv.Atoi(s)
	return v
}

func emitRustBindingsSource(
	bundleName string,
	modStruct string,
	prov ProvenanceInfo,
	treg *webTypeReg,
	manifest webManifest,
	entries []*rustKernelEntry,
) (string, error) {
	var sb strings.Builder
	const itemAllow = "#[allow(non_snake_case, non_camel_case_types, dead_code, unused_variables, unused_mut, unused_parens, clippy::all)]\n"
	fmt.Fprintf(&sb, "// Generated by Laminate (`lam compile -target rust`) — DO NOT EDIT.\n")
	fmt.Fprintf(&sb, "// Package: %s | Compiler: %s | Source-SHA256: %s\n\n", prov.Package, prov.CompilerVersion, prov.SourceSHA256)

	sb.WriteString(itemAllow)
	fmt.Fprintf(&sb, "unsafe extern \"C\" {\n    fn lam_rust_bundle_%s() -> *const ::lam_rt::ffi::LamRustBundleDesc;\n}\n\n", bundleName)

	// 1. Emit all `#[repr(C)]` struct & tuple types in dependency order (`treg.order`)
	for _, name := range treg.order {
		st := treg.structs[name]
		if st.Kind == "array" {
			// Emit convenient type alias for fixed-length arrays
			rName := rustIdent(name)
			elTy := rustTypeExprForManifestType(st.Elem, treg)
			sb.WriteString(itemAllow)
			fmt.Fprintf(&sb, "pub type %s = [%s; %d];\n\n", rName, elTy, st.Len)
			continue
		}
		if st.MetalSize == 0 {
			continue
		}
		rName := rustIdent(name)
		sb.WriteString("#[repr(C)]\n#[derive(Clone, Copy, Debug, PartialEq)]\n")
		sb.WriteString(itemAllow)
		fmt.Fprintf(&sb, "pub struct %s {\n", rName)
		for _, fld := range st.Fields {
			if fld.Type == "zero" {
				continue
			}
			fTy := rustTypeExprForManifestType(fld.Type, treg)
			fmt.Fprintf(&sb, "    pub %s: %s,\n", rustIdent(fld.Name), fTy)
		}
		sb.WriteString("}\n")
		// Safe zeroed Default works for any `[T; K]` length (including K > 32)
		fmt.Fprintf(&sb, "impl Default for %s {\n    #[inline]\n    fn default() -> Self { unsafe { ::core::mem::zeroed() } }\n}\n", rName)
		fmt.Fprintf(&sb, "unsafe impl ::lam_rt::PodValue for %s {}\n", rName)
		fmt.Fprintf(&sb, "const _: () = assert!(::core::mem::size_of::<%s>() == %d);\n", rName, st.MetalSize)
		fmt.Fprintf(&sb, "const _: () = assert!(::core::mem::align_of::<%s>() == %d);\n", rName, st.MetalAlign)
		for _, fld := range st.Fields {
			if fld.Type == "zero" {
				continue
			}
			fmt.Fprintf(&sb, "const _: () = assert!(::core::mem::offset_of!(%s, %s) == %d);\n", rName, rustIdent(fld.Name), fld.MetalOffset)
		}
		if st.Kind == "tuple" && len(st.Fields) == 2 {
			t0 := rustTypeExprForManifestType(st.Fields[0].Type, treg)
			t1 := rustTypeExprForManifestType(st.Fields[1].Type, treg)
			f0 := rustIdent(st.Fields[0].Name)
			f1 := rustIdent(st.Fields[1].Name)
			sb.WriteString(itemAllow)
			fmt.Fprintf(&sb, "impl %s {\n    #[inline]\n    pub const fn new(%s: %s, %s: %s) -> Self { Self { %s, %s } }\n}\n",
				rName, f0, t0, f1, t1, f0, f1)
			fmt.Fprintf(&sb, "impl From<(%s, %s)> for %s {\n    #[inline]\n    fn from(t: (%s, %s)) -> Self { Self { %s: t.0, %s: t.1 } }\n}\n",
				t0, t1, rName, t0, t1, f0, f1)
			fmt.Fprintf(&sb, "impl From<%s> for (%s, %s) {\n    #[inline]\n    fn from(s: %s) -> Self { (s.%s, s.%s) }\n}\n",
				rName, t0, t1, rName, f0, f1)
		}
		sb.WriteString("\n")
	}

	// 2. Emit per-kernel Dims, Tape, and Grad structs
	for _, rent := range entries {
		ent := rent.web
		mk := manifest.Kernels[ent.QualifiedName]
		kPascal := pascalSwiftIdent(ent.KD.Selector)

		if len(ent.PrimalPlan.DimParams) > 0 {
			sb.WriteString("#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]\n")
			sb.WriteString(itemAllow)
			fmt.Fprintf(&sb, "pub struct %sDims {\n", kPascal)
			for _, dp := range ent.PrimalPlan.DimParams {
				fmt.Fprintf(&sb, "    pub %s: usize,\n", rustIdent(dp))
			}
			sb.WriteString("}\n\n")
		}

		if ent.HasGrad && mk.Grad != nil {
			sb.WriteString(itemAllow)
			fmt.Fprintf(&sb, "pub struct %sTape {\n    pub(crate) raw: ::lam_rt::RawTape,\n    pub(crate) dims: [i32; %d],\n}\n\n",
				kPascal, maxInt(1, len(ent.FwdPlan.DimParams)))

			// Map BwdPlan.Outputs (GradOutputs) to primal parameter names!
			// BwdPlan.Outputs correspond 1-to-1 with PrimalPlan.Inputs!
			sb.WriteString("#[derive(Debug)]\n")
			sb.WriteString(itemAllow)
			fmt.Fprintf(&sb, "pub struct %sGrad {\n", kPascal)
			for gi, goParam := range mk.Grad.GradOutputs {
				if goParam.MetalSize == 0 || goParam.Type == "zero" {
					continue
				}
				fieldLabel := goParam.Label
				if gi < len(mk.Inputs) && mk.Inputs[gi].Label != "" && mk.Inputs[gi].Label != "_" {
					fieldLabel = "d_" + mk.Inputs[gi].Label
				} else {
					fieldLabel = "d_" + goParam.Name
				}
				rField := snakeRustIdent(fieldLabel)
				rTy := rustTypeExprForManifestType(goParam.Type, treg)
				if goParam.Kind == "buf" {
					fmt.Fprintf(&sb, "    pub %s: ::lam_rt::Buffer<%s>,\n", rField, rTy)
				} else {
					fmt.Fprintf(&sb, "    pub %s: %s,\n", rField, rTy)
				}
			}
			sb.WriteString("}\n\n")
		}
	}

	// 3. Emit the top-level `<ModuleStructName>` runner struct
	sb.WriteString("#[derive(Clone)]\n")
	sb.WriteString(itemAllow)
	fmt.Fprintf(&sb, "pub struct %s {\n    bundle: ::lam_rt::LoadedBundle,\n}\n\n", modStruct)
	sb.WriteString(itemAllow)
	fmt.Fprintf(&sb, "impl %s {\n", modStruct)
	fmt.Fprintf(&sb, "    pub fn new(rt: &::lam_rt::Runtime) -> Result<Self, ::lam_rt::LamError> {\n")
	fmt.Fprintf(&sb, "        let desc = unsafe { lam_rust_bundle_%s() };\n", bundleName)
	fmt.Fprintf(&sb, "        let bundle = unsafe { rt.load_static_bundle(desc)? };\n")
	fmt.Fprintf(&sb, "        Ok(Self { bundle })\n    }\n\n")
	fmt.Fprintf(&sb, "    #[inline]\n    pub fn runtime(&self) -> &::lam_rt::Runtime { self.bundle.runtime() }\n\n")

	for _, rent := range entries {
		if err := emitRustKernelMethods(&sb, treg, manifest, rent); err != nil {
			return "", err
		}
	}

	sb.WriteString("}\n")
	return sb.String(), nil
}

func canInferAllDims(plan *LayKernelPlan) (map[string]int, bool) {
	sourceByDim := map[string]int{}
	for i, in := range plan.Inputs {
		if !in.IsBuf {
			continue
		}
		if in.Dim.HostVar == "" && len(in.Dim.Atoms) == 1 {
			a := in.Dim.Atoms[0]
			if _, err := strconv.Atoi(a); err != nil {
				if _, exists := sourceByDim[a]; !exists {
					sourceByDim[a] = i
				}
			}
		}
	}
	for _, dp := range plan.DimParams {
		if _, ok := sourceByDim[dp]; !ok {
			return nil, false
		}
	}
	return sourceByDim, true
}

func uniqueParamRustIdent(p webManifestParam, idx int, used map[string]bool) string {
	base := p.Label
	if base == "" || base == "_" {
		base = p.Name
	}
	cand := snakeRustIdent(base)
	if !used[cand] {
		used[cand] = true
		return cand
	}
	for k := 2; ; k++ {
		next := fmt.Sprintf("%s_%d", cand, k)
		if !used[next] {
			used[next] = true
			return next
		}
	}
}

func rustReturnTypeForParams(outs []webManifestParam, leaves []LayLeafABI, treg *webTypeReg) (string, []int) {
	var active []int
	var tys []string
	for i, p := range outs {
		if p.MetalSize == 0 || p.Type == "zero" {
			continue
		}
		active = append(active, i)
		rTy := rustTypeExprForManifestType(p.Type, treg)
		if p.Kind == "buf" {
			tys = append(tys, fmt.Sprintf("::lam_rt::Buffer<%s>", rTy))
		} else {
			tys = append(tys, rTy)
		}
	}
	if len(tys) == 0 {
		return "()", nil
	}
	if len(tys) == 1 {
		return tys[0], active
	}
	return "(" + strings.Join(tys, ", ") + ")", active
}

func emitRustKernelMethods(
	sb *strings.Builder,
	treg *webTypeReg,
	manifest webManifest,
	rent *rustKernelEntry,
) error {
	ent := rent.web
	mk := manifest.Kernels[ent.QualifiedName]
	kPascal := pascalSwiftIdent(ent.KD.Selector)
	fnBase := snakeRustIdent(ent.KD.Selector)
	plan := ent.PrimalPlan

	usedIn := map[string]bool{"self": true, "dims": true}
	inNames := make([]string, len(mk.Inputs))
	var inSigParts []string
	for i, p := range mk.Inputs {
		nm := uniqueParamRustIdent(p, i, usedIn)
		inNames[i] = nm
		if p.MetalSize == 0 || p.Type == "zero" {
			continue
		}
		rTy := rustTypeExprForManifestType(p.Type, treg)
		if p.Kind == "buf" {
			inSigParts = append(inSigParts, fmt.Sprintf("%s: &::lam_rt::Buffer<%s>", nm, rTy))
		} else {
			inSigParts = append(inSigParts, fmt.Sprintf("%s: %s", nm, rTy))
		}
	}

	retTy, activeOuts := rustReturnTypeForParams(mk.Outputs, plan.Outputs, treg)
	inferredSources, allInferable := canInferAllDims(plan)

	// Emit `<fn>_with_dims` (or primary `<fn>` if 0 dims)
	withDimsName := fnBase + "_with_dims"
	if len(plan.DimParams) == 0 {
		withDimsName = fnBase
	}
	var fullParams []string
	fullParams = append(fullParams, "&self")
	if len(plan.DimParams) > 0 {
		fullParams = append(fullParams, fmt.Sprintf("dims: %sDims", kPascal))
	}
	fullParams = append(fullParams, inSigParts...)

	fmt.Fprintf(sb, "    pub fn %s(%s) -> Result<%s, ::lam_rt::LamError> {\n",
		withDimsName, strings.Join(fullParams, ", "), retTy)
	dimVar := func(dp string) string { return fmt.Sprintf("_dim_%s", sanitizeABIIdent(dp)) }
	for _, dp := range plan.DimParams {
		fmt.Fprintf(sb, "        let %s: i32 = i32::try_from(dims.%s).map_err(|_| ::lam_rt::LamError::InvalidDimension { name: %q, value: dims.%s })?;\n",
			dimVar(dp), rustIdent(dp), dp, rustIdent(dp))
	}
	var dimArrElems []string
	for _, dp := range plan.DimParams {
		dimArrElems = append(dimArrElems, dimVar(dp))
	}
	if len(dimArrElems) == 0 {
		sb.WriteString("        let _dims_arr: [i32; 0] = [];\n")
	} else {
		fmt.Fprintf(sb, "        let _dims_arr: [i32; %d] = [%s];\n", len(dimArrElems), strings.Join(dimArrElems, ", "))
	}

	// Validate input buffer lengths & build raw input arrays
	var inBufExprs, inValExprs []string
	for i, p := range mk.Inputs {
		lf := plan.Inputs[i]
		if p.Kind == "buf" {
			if p.MetalSize == 0 || p.Type == "zero" {
				inBufExprs = append(inBufExprs, "self.bundle.dummy_buffer().raw()")
			} else {
				expExpr := emitRustDimExpr(lf.Dim, dimVar)
				fmt.Fprintf(sb, "        if %s.len() != %s {\n", inNames[i], expExpr)
				fmt.Fprintf(sb, "            return Err(::lam_rt::LamError::BufferLengthMismatch { kernel: %q, param: %q, expected: %s, actual: %s.len() });\n        }\n",
					ent.KD.Selector, p.Label, expExpr, inNames[i])
				inBufExprs = append(inBufExprs, fmt.Sprintf("%s.raw()", inNames[i]))
			}
		} else {
			if p.MetalSize == 0 || p.Type == "zero" {
				inValExprs = append(inValExprs, "::core::ptr::addr_of!(_zero_u8)")
			} else {
				inValExprs = append(inValExprs, fmt.Sprintf("(&%s as *const _ as *const u8)", inNames[i]))
			}
		}
	}
	sb.WriteString("        let _zero_u8: u8 = 0;\n")

	// Allocate output buffers & uninit output values
	var outBufRefs, outValPtrs []string
	for i, p := range mk.Outputs {
		lf := plan.Outputs[i]
		if p.Kind == "buf" {
			if p.MetalSize == 0 || p.Type == "zero" {
				fmt.Fprintf(sb, "        let mut _obuf_%d = self.bundle.runtime().alloc_raw(16, 1)?;\n", i)
			} else {
				rTy := rustTypeExprForManifestType(p.Type, treg)
				cntExpr := emitRustDimExpr(lf.Dim, dimVar)
				fmt.Fprintf(sb, "        let mut _obuf_%d: ::lam_rt::Buffer<%s> = self.bundle.runtime().alloc_zeroed(%s)?;\n", i, rTy, cntExpr)
			}
			if p.MetalSize == 0 || p.Type == "zero" {
				outBufRefs = append(outBufRefs, fmt.Sprintf("&mut _obuf_%d", i))
			} else {
				outBufRefs = append(outBufRefs, fmt.Sprintf("_obuf_%d.raw_mut()", i))
			}
		} else {
			if p.MetalSize == 0 || p.Type == "zero" {
				fmt.Fprintf(sb, "        let mut _oval_%d: u8 = 0;\n", i)
				outValPtrs = append(outValPtrs, fmt.Sprintf("&mut _oval_%d as *mut u8", i))
			} else {
				rTy := rustTypeExprForManifestType(p.Type, treg)
				fmt.Fprintf(sb, "        let mut _oval_%d = ::core::mem::MaybeUninit::<%s>::zeroed();\n", i, rTy)
				outValPtrs = append(outValPtrs, fmt.Sprintf("_oval_%d.as_mut_ptr() as *mut u8", i))
			}
		}
	}

	fmt.Fprintf(sb, "        unsafe {\n            self.bundle.call_primal(%d, &_dims_arr, &[%s], &[%s], &mut [%s], &[%s])?;\n        }\n",
		ent.Index,
		strings.Join(inBufExprs, ", "),
		strings.Join(inValExprs, ", "),
		strings.Join(outBufRefs, ", "),
		strings.Join(outValPtrs, ", "),
	)

	var retExprs []string
	for _, oi := range activeOuts {
		p := mk.Outputs[oi]
		if p.Kind == "buf" {
			retExprs = append(retExprs, fmt.Sprintf("_obuf_%d", oi))
		} else {
			retExprs = append(retExprs, fmt.Sprintf("unsafe { _oval_%d.assume_init() }", oi))
		}
	}
	if len(retExprs) == 0 {
		sb.WriteString("        Ok(())\n    }\n\n")
	} else if len(retExprs) == 1 {
		fmt.Fprintf(sb, "        Ok(%s)\n    }\n\n", retExprs[0])
	} else {
		fmt.Fprintf(sb, "        Ok((%s))\n    }\n\n", strings.Join(retExprs, ", "))
	}

	// Convenience `<fn>` without explicit `dims` when all dims are inferable from input buffers!
	if len(plan.DimParams) > 0 && allInferable {
		var shortParams []string
		shortParams = append(shortParams, "&self")
		shortParams = append(shortParams, inSigParts...)
		fmt.Fprintf(sb, "    #[inline]\n    pub fn %s(%s) -> Result<%s, ::lam_rt::LamError> {\n",
			fnBase, strings.Join(shortParams, ", "), retTy)
		var dimFields []string
		for _, dp := range plan.DimParams {
			srcIdx := inferredSources[dp]
			dimFields = append(dimFields, fmt.Sprintf("%s: %s.len()", rustIdent(dp), inNames[srcIdx]))
		}
		var fwdArgs []string
		fwdArgs = append(fwdArgs, fmt.Sprintf("%sDims { %s }", kPascal, strings.Join(dimFields, ", ")))
		for i, p := range mk.Inputs {
			if p.MetalSize == 0 || p.Type == "zero" {
				continue
			}
			fwdArgs = append(fwdArgs, inNames[i])
		}
		fmt.Fprintf(sb, "        self.%s(%s)\n    }\n\n", withDimsName, strings.Join(fwdArgs, ", "))
	} else if len(plan.DimParams) > 0 && !allInferable {
		// Alias `<fn>` directly to `<fn>_with_dims` so every kernel always has `<fn>`!
		fmt.Fprintf(sb, "    #[inline]\n    pub fn %s(%s) -> Result<%s, ::lam_rt::LamError> {\n",
			fnBase, strings.Join(fullParams, ", "), retTy)
		var fwdArgs []string
		fwdArgs = append(fwdArgs, "dims")
		for i, p := range mk.Inputs {
			if p.MetalSize == 0 || p.Type == "zero" {
				continue
			}
			fwdArgs = append(fwdArgs, inNames[i])
		}
		fmt.Fprintf(sb, "        self.%s(%s)\n    }\n\n", withDimsName, strings.Join(fwdArgs, ", "))
	}

	// Emit `@grad` methods (`_fwd`, `_bwd`, `_vjp`) if `ent.HasGrad`!
	if ent.HasGrad && mk.Grad != nil {
		if err := emitRustGradMethods(sb, treg, mk, rent, kPascal, fnBase, inNames, inSigParts, inferredSources, allInferable); err != nil {
			return err
		}
	}

	return nil
}

func emitRustGradMethods(
	sb *strings.Builder,
	treg *webTypeReg,
	mk webManifestKernel,
	rent *rustKernelEntry,
	kPascal string,
	fnBase string,
	inNames []string,
	inSigParts []string,
	inferredSources map[string]int,
	allInferable bool,
) error {
	ent := rent.web
	fPlan := ent.FwdPlan
	bPlan := ent.BwdPlan
	grad := mk.Grad

	primalRetTy, activePrimalOuts := rustReturnTypeForParams(grad.PrimalOutputs, nil, treg)

	// 1. `<fn>_fwd_with_dims` (and `<fn>_fwd`)
	fwdWithDims := fnBase + "_fwd_with_dims"
	if len(fPlan.DimParams) == 0 {
		fwdWithDims = fnBase + "_fwd"
	}
	var fwdFullParams []string
	fwdFullParams = append(fwdFullParams, "&self")
	if len(fPlan.DimParams) > 0 {
		fwdFullParams = append(fwdFullParams, fmt.Sprintf("dims: %sDims", kPascal))
	}
	fwdFullParams = append(fwdFullParams, inSigParts...)

	fmt.Fprintf(sb, "    pub fn %s(%s) -> Result<(%s, %sTape), ::lam_rt::LamError> {\n",
		fwdWithDims, strings.Join(fwdFullParams, ", "), primalRetTy, kPascal)
	dimVar := func(dp string) string { return fmt.Sprintf("_dim_%s", sanitizeABIIdent(dp)) }
	for _, dp := range fPlan.DimParams {
		fmt.Fprintf(sb, "        let %s: i32 = i32::try_from(dims.%s).map_err(|_| ::lam_rt::LamError::InvalidDimension { name: %q, value: dims.%s })?;\n",
			dimVar(dp), rustIdent(dp), dp, rustIdent(dp))
	}
	var dimArrElems []string
	for _, dp := range fPlan.DimParams {
		dimArrElems = append(dimArrElems, dimVar(dp))
	}
	tapeDimsLen := maxInt(1, len(fPlan.DimParams))
	if len(dimArrElems) == 0 {
		sb.WriteString("        let _dims_arr: [i32; 0] = [];\n")
		sb.WriteString("        let _tape_dims: [i32; 1] = [0];\n")
	} else {
		fmt.Fprintf(sb, "        let _dims_arr: [i32; %d] = [%s];\n", len(dimArrElems), strings.Join(dimArrElems, ", "))
		fmt.Fprintf(sb, "        let _tape_dims: [i32; %d] = _dims_arr;\n", tapeDimsLen)
	}
	sb.WriteString("        let _zero_u8: u8 = 0;\n")

	var inBufExprs, inValExprs []string
	for i, p := range mk.Inputs {
		lf := fPlan.Inputs[i]
		if p.Kind == "buf" {
			if p.MetalSize == 0 || p.Type == "zero" {
				inBufExprs = append(inBufExprs, "self.bundle.dummy_buffer().raw()")
			} else {
				expExpr := emitRustDimExpr(lf.Dim, dimVar)
				fmt.Fprintf(sb, "        if %s.len() != %s {\n", inNames[i], expExpr)
				fmt.Fprintf(sb, "            return Err(::lam_rt::LamError::BufferLengthMismatch { kernel: %q, param: %q, expected: %s, actual: %s.len() });\n        }\n",
					ent.KD.Selector+".fwd", p.Label, expExpr, inNames[i])
				inBufExprs = append(inBufExprs, fmt.Sprintf("%s.raw()", inNames[i]))
			}
		} else {
			if p.MetalSize == 0 || p.Type == "zero" {
				inValExprs = append(inValExprs, "::core::ptr::addr_of!(_zero_u8)")
			} else {
				inValExprs = append(inValExprs, fmt.Sprintf("(&%s as *const _ as *const u8)", inNames[i]))
			}
		}
	}

	var outBufRefs, outValPtrs []string
	for i, p := range grad.PrimalOutputs {
		if p.Kind == "buf" {
			lf := fPlan.Outputs[i]
			if p.MetalSize == 0 || p.Type == "zero" {
				fmt.Fprintf(sb, "        let mut _obuf_%d = self.bundle.runtime().alloc_raw(16, 1)?;\n", i)
				outBufRefs = append(outBufRefs, fmt.Sprintf("&mut _obuf_%d", i))
			} else {
				rTy := rustTypeExprForManifestType(p.Type, treg)
				cntExpr := emitRustDimExpr(lf.Dim, dimVar)
				fmt.Fprintf(sb, "        let mut _obuf_%d: ::lam_rt::Buffer<%s> = self.bundle.runtime().alloc_zeroed(%s)?;\n", i, rTy, cntExpr)
				outBufRefs = append(outBufRefs, fmt.Sprintf("_obuf_%d.raw_mut()", i))
			}
		} else {
			if p.MetalSize == 0 || p.Type == "zero" {
				fmt.Fprintf(sb, "        let mut _oval_%d: u8 = 0;\n", i)
				outValPtrs = append(outValPtrs, fmt.Sprintf("&mut _oval_%d as *mut u8", i))
			} else {
				rTy := rustTypeExprForManifestType(p.Type, treg)
				fmt.Fprintf(sb, "        let mut _oval_%d = ::core::mem::MaybeUninit::<%s>::zeroed();\n", i, rTy)
				outValPtrs = append(outValPtrs, fmt.Sprintf("_oval_%d.as_mut_ptr() as *mut u8", i))
			}
		}
	}

	fmt.Fprintf(sb, "        let _raw_tape = unsafe {\n            self.bundle.call_fwd(%d, &_dims_arr, &[%s], &[%s], &mut [%s], &[%s])?\n        };\n",
		ent.Index,
		strings.Join(inBufExprs, ", "),
		strings.Join(inValExprs, ", "),
		strings.Join(outBufRefs, ", "),
		strings.Join(outValPtrs, ", "),
	)

	var pRetExprs []string
	for _, oi := range activePrimalOuts {
		p := grad.PrimalOutputs[oi]
		if p.Kind == "buf" {
			pRetExprs = append(pRetExprs, fmt.Sprintf("_obuf_%d", oi))
		} else {
			pRetExprs = append(pRetExprs, fmt.Sprintf("unsafe { _oval_%d.assume_init() }", oi))
		}
	}
	pValExpr := "()"
	if len(pRetExprs) == 1 {
		pValExpr = pRetExprs[0]
	} else if len(pRetExprs) > 1 {
		pValExpr = "(" + strings.Join(pRetExprs, ", ") + ")"
	}
	fmt.Fprintf(sb, "        Ok((%s, %sTape { raw: _raw_tape, dims: _tape_dims }))\n    }\n\n", pValExpr, kPascal)

	if len(fPlan.DimParams) > 0 && allInferable {
		var shortParams []string
		shortParams = append(shortParams, "&self")
		shortParams = append(shortParams, inSigParts...)
		fmt.Fprintf(sb, "    #[inline]\n    pub fn %s_fwd(%s) -> Result<(%s, %sTape), ::lam_rt::LamError> {\n",
			fnBase, strings.Join(shortParams, ", "), primalRetTy, kPascal)
		var dimFields []string
		for _, dp := range fPlan.DimParams {
			srcIdx := inferredSources[dp]
			dimFields = append(dimFields, fmt.Sprintf("%s: %s.len()", rustIdent(dp), inNames[srcIdx]))
		}
		var fwdArgs []string
		fwdArgs = append(fwdArgs, fmt.Sprintf("%sDims { %s }", kPascal, strings.Join(dimFields, ", ")))
		for i, p := range mk.Inputs {
			if p.MetalSize == 0 || p.Type == "zero" {
				continue
			}
			fwdArgs = append(fwdArgs, inNames[i])
		}
		fmt.Fprintf(sb, "        self.%s(%s)\n    }\n\n", fwdWithDims, strings.Join(fwdArgs, ", "))
	} else if len(fPlan.DimParams) > 0 && !allInferable {
		fmt.Fprintf(sb, "    #[inline]\n    pub fn %s_fwd(%s) -> Result<(%s, %sTape), ::lam_rt::LamError> {\n",
			fnBase, strings.Join(fwdFullParams, ", "), primalRetTy, kPascal)
		var fwdArgs []string
		fwdArgs = append(fwdArgs, "dims")
		for i, p := range mk.Inputs {
			if p.MetalSize == 0 || p.Type == "zero" {
				continue
			}
			fwdArgs = append(fwdArgs, inNames[i])
		}
		fmt.Fprintf(sb, "        self.%s(%s)\n    }\n\n", fwdWithDims, strings.Join(fwdArgs, ", "))
	}

	// 2. `<fn>_bwd(&self, tape: &<Kernel>Tape, cotangents...) -> Result<<Kernel>Grad, LamError>`
	usedCot := map[string]bool{"self": true, "tape": true}
	for _, nm := range inNames {
		usedCot[nm] = true
	}
	cotNames := make([]string, len(grad.CotInputs))
	var cotSigParts []string
	var cotCallNames []string
	for i, p := range grad.CotInputs {
		nm := uniqueParamRustIdent(p, i, usedCot)
		cotNames[i] = nm
		if p.MetalSize == 0 || p.Type == "zero" {
			continue
		}
		rTy := rustTypeExprForManifestType(p.Type, treg)
		if p.Kind == "buf" {
			cotSigParts = append(cotSigParts, fmt.Sprintf("%s: &::lam_rt::Buffer<%s>", nm, rTy))
		} else {
			cotSigParts = append(cotSigParts, fmt.Sprintf("%s: %s", nm, rTy))
		}
		cotCallNames = append(cotCallNames, nm)
	}

	var bwdParams []string
	bwdParams = append(bwdParams, "&self", fmt.Sprintf("tape: &%sTape", kPascal))
	bwdParams = append(bwdParams, cotSigParts...)
	fmt.Fprintf(sb, "    pub fn %s_bwd(%s) -> Result<%sGrad, ::lam_rt::LamError> {\n",
		fnBase, strings.Join(bwdParams, ", "), kPascal)
	sb.WriteString("        let _zero_u8: u8 = 0;\n")

	fwdDimIdx := map[string]int{}
	for i, dp := range fPlan.DimParams {
		fwdDimIdx[dp] = i
	}
	bwdDimVar := func(dp string) string {
		if fi, ok := fwdDimIdx[dp]; ok {
			return fmt.Sprintf("tape.dims[%d]", fi)
		}
		return "0i32"
	}

	nTape := len(ent.TapeLeaves)
	var cotBufExprs, cotValExprs []string
	for i, p := range grad.CotInputs {
		lf := bPlan.Inputs[nTape+i]
		if p.Kind == "buf" {
			if p.MetalSize == 0 || p.Type == "zero" {
				cotBufExprs = append(cotBufExprs, "self.bundle.dummy_buffer().raw()")
			} else {
				expExpr := emitRustDimExpr(lf.Dim, bwdDimVar)
				fmt.Fprintf(sb, "        if %s.len() != %s {\n", cotNames[i], expExpr)
				fmt.Fprintf(sb, "            return Err(::lam_rt::LamError::BufferLengthMismatch { kernel: %q, param: %q, expected: %s, actual: %s.len() });\n        }\n",
					ent.KD.Selector+".bwd", p.Label, expExpr, cotNames[i])
				cotBufExprs = append(cotBufExprs, fmt.Sprintf("%s.raw()", cotNames[i]))
			}
		} else {
			if p.MetalSize == 0 || p.Type == "zero" {
				cotValExprs = append(cotValExprs, "::core::ptr::addr_of!(_zero_u8)")
			} else {
				cotValExprs = append(cotValExprs, fmt.Sprintf("(&%s as *const _ as *const u8)", cotNames[i]))
			}
		}
	}

	var gradBufRefs, gradValPtrs []string
	var gradFieldInits []string
	for gi, p := range grad.GradOutputs {
		lf := bPlan.Outputs[gi]
		fieldLabel := p.Label
		if gi < len(mk.Inputs) && mk.Inputs[gi].Label != "" && mk.Inputs[gi].Label != "_" {
			fieldLabel = "d_" + mk.Inputs[gi].Label
		} else {
			fieldLabel = "d_" + p.Name
		}
		rField := snakeRustIdent(fieldLabel)

		if p.Kind == "buf" {
			if p.MetalSize == 0 || p.Type == "zero" {
				fmt.Fprintf(sb, "        let mut _gbuf_%d = self.bundle.runtime().alloc_raw(16, 1)?;\n", gi)
				gradBufRefs = append(gradBufRefs, fmt.Sprintf("&mut _gbuf_%d", gi))
			} else {
				rTy := rustTypeExprForManifestType(p.Type, treg)
				cntExpr := emitRustDimExpr(lf.Dim, bwdDimVar)
				fmt.Fprintf(sb, "        let mut _gbuf_%d: ::lam_rt::Buffer<%s> = self.bundle.runtime().alloc_zeroed(%s)?;\n", gi, rTy, cntExpr)
				gradBufRefs = append(gradBufRefs, fmt.Sprintf("_gbuf_%d.raw_mut()", gi))
				gradFieldInits = append(gradFieldInits, fmt.Sprintf("%s: _gbuf_%d", rField, gi))
			}
		} else {
			if p.MetalSize == 0 || p.Type == "zero" {
				fmt.Fprintf(sb, "        let mut _gval_%d: u8 = 0;\n", gi)
				gradValPtrs = append(gradValPtrs, fmt.Sprintf("&mut _gval_%d as *mut u8", gi))
			} else {
				rTy := rustTypeExprForManifestType(p.Type, treg)
				fmt.Fprintf(sb, "        let mut _gval_%d = ::core::mem::MaybeUninit::<%s>::zeroed();\n", gi, rTy)
				gradValPtrs = append(gradValPtrs, fmt.Sprintf("_gval_%d.as_mut_ptr() as *mut u8", gi))
				gradFieldInits = append(gradFieldInits, fmt.Sprintf("%s: unsafe { _gval_%d.assume_init() }", rField, gi))
			}
		}
	}

	fmt.Fprintf(sb, "        unsafe {\n            self.bundle.call_bwd(%d, &tape.raw, &[%s], &[%s], &mut [%s], &[%s])?;\n        }\n",
		ent.Index,
		strings.Join(cotBufExprs, ", "),
		strings.Join(cotValExprs, ", "),
		strings.Join(gradBufRefs, ", "),
		strings.Join(gradValPtrs, ", "),
	)
	fmt.Fprintf(sb, "        Ok(%sGrad { %s })\n    }\n\n", kPascal, strings.Join(gradFieldInits, ", "))

	// 3. One-shot `<fn>_vjp` convenience method
	var vjpParams []string
	if len(fPlan.DimParams) > 0 && !allInferable {
		vjpParams = append(vjpParams, "&self", fmt.Sprintf("dims: %sDims", kPascal))
	} else {
		vjpParams = append(vjpParams, "&self")
	}
	vjpParams = append(vjpParams, inSigParts...)
	vjpParams = append(vjpParams, cotSigParts...)

	fmt.Fprintf(sb, "    #[inline]\n    pub fn %s_vjp(%s) -> Result<(%s, %sGrad), ::lam_rt::LamError> {\n",
		fnBase, strings.Join(vjpParams, ", "), primalRetTy, kPascal)
	var fwdCallArgs []string
	if len(fPlan.DimParams) > 0 && !allInferable {
		fwdCallArgs = append(fwdCallArgs, "dims")
	}
	for i, p := range mk.Inputs {
		if p.MetalSize == 0 || p.Type == "zero" {
			continue
		}
		fwdCallArgs = append(fwdCallArgs, inNames[i])
	}
	var bwdCallArgs []string
	bwdCallArgs = append(bwdCallArgs, "&_tape")
	bwdCallArgs = append(bwdCallArgs, cotCallNames...)
	fmt.Fprintf(sb, "        let (_primal, _tape) = self.%s_fwd(%s)?;\n", fnBase, strings.Join(fwdCallArgs, ", "))
	fmt.Fprintf(sb, "        let _grad = self.%s_bwd(%s)?;\n", fnBase, strings.Join(bwdCallArgs, ", "))
	sb.WriteString("        Ok((_primal, _grad))\n    }\n\n")

	return nil
}

const lamRustABIHeaderSource = `#ifndef LAM_RUST_ABI_H
#define LAM_RUST_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LAM_RUST_ABI_VERSION 1u

enum {
    LAM_RUST_OK              = 0,
    LAM_RUST_ERR_BAD_KERNEL  = 1,
    LAM_RUST_ERR_NO_GRAD     = 2,
    LAM_RUST_ERR_ALLOC       = 3,
    LAM_RUST_ERR_UNSUPPORTED = 4,
    LAM_RUST_ERR_INVALID_ARG = 5,
};

typedef struct LamRustBundleDesc {
    uint32_t    abi_version;
    uint32_t    struct_size;
    const char* bundle_name;
    const char* manifest_json;
    const char* metal_source;

    int32_t (*call_c)(
        uint32_t kernel_index,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        uint32_t* fault_bits
    );

    int32_t (*call_c_fwd)(
        uint32_t kernel_index,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        void** cpu_tape_out,
        uint32_t* fault_bits
    );

    int32_t (*call_c_bwd)(
        uint32_t kernel_index,
        void* cpu_tape,
        const void* const* cot_bufs, const void* const* cot_vals,
        void* const* grad_bufs, void* const* grad_vals,
        uint32_t* fault_bits
    );

    void (*destroy_c_tape)(uint32_t kernel_index, void* cpu_tape);

    void* (*create_metal_scratch)(void* mtl_device);
    void  (*destroy_metal_scratch)(void* scratch);

    int32_t (*encode_metal)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals
    );

    int32_t (*encode_metal_fwd)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        void** metal_tape_out
    );

    int32_t (*encode_metal_bwd)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        void* metal_tape,
        const void* const* cot_bufs, const void* const* cot_vals,
        void* const* grad_bufs, void* const* grad_vals
    );

    void (*destroy_metal_tape)(uint32_t kernel_index, void* metal_tape);

    const char*        metal_preamble;
    uint32_t           metal_chunk_count;
    const char* const* metal_chunks;
    const int32_t*     stage_chunk_indices;
} LamRustBundleDesc;

#ifdef __cplusplus
}
#endif

#endif // LAM_RUST_ABI_H
`
