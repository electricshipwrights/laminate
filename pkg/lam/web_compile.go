package lam

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// CompileWebOptions configures `lam compile -target lamp` (or `-target web`) bundle generation.
type CompileWebOptions struct {
	BundleName      string // optional bundle name (defaults to sanitized package stem)
	EntryFilter     string // optional single primal kernel selector filter ("" => all user `kernel def`s)
	BuildPlugin     bool   // when true, WriteWebBundle emits a clean `.lamp` bundle (libkernels.dylib + kernels.metallib/kernels.metal + manifest.json)
	MetallibMode    string // "", "auto" (precompile kernels.metallib when xcrun metal is available, else fallback to kernels.metal), "require", or "off"
	KeepMetalSource bool   // when true, also keep kernels.metal alongside precompiled kernels.metallib
}

// CompiledWebBundle holds all artifacts emitted by `lam compile -target lamp` / `-target web`.
type CompiledWebBundle struct {
	BundleName         string
	ManifestJSON       string
	MetalSource        string
	RegistryObjCSource string
	CFiles             map[string]string // filename (e.g. "c_k0.c") -> C99 source + lam_web_call_c_<idx>
	HeaderABI          string
	KernelNames        []string
	StageNames         []string
	HasMetallib        bool
	Provenance         ProvenanceInfo
}

// --- Manifest JSON schema (§2.2) ---

type webManifest struct {
	SchemaVersion int                          `json:"schemaVersion"`
	BundleName    string                       `json:"bundleName"`
	AllStageNames []string                     `json:"allStageNames"`
	Structs       map[string]webManifestStruct `json:"structs"`
	Kernels       map[string]webManifestKernel `json:"kernels"`
	KernelOrder   []string                     `json:"kernelOrder"`
}

type webManifestField struct {
	Name        string `json:"name"`
	Type        string `json:"type"`
	MetalOffset int    `json:"metalOffset"`
	COffset     int    `json:"cOffset"`
}

type webManifestStruct struct {
	Kind        string             `json:"kind"` // "struct" | "tuple" | "array"
	MetalSize   int                `json:"metalSize"`
	MetalAlign  int                `json:"metalAlign"`
	CSize       int                `json:"cSize"`
	CAlign      int                `json:"cAlign"`
	Fields      []webManifestField `json:"fields,omitempty"`
	Elem        string             `json:"elem,omitempty"`
	Len         int                `json:"len,omitempty"`
	MetalStride int                `json:"metalStride,omitempty"`
	CStride     int                `json:"cStride,omitempty"`
}

type webManifestParam struct {
	Name       string `json:"name"`
	Label      string `json:"label"`
	Kind       string `json:"kind"` // "buf" | "val"
	Type       string `json:"type"`
	DimExpr    string `json:"dimExpr,omitempty"`
	MetalSize  int    `json:"metalSize"`
	CSize      int    `json:"cSize"`
	BufIndex   int    `json:"bufIndex,omitempty"`
	ValIndex   int    `json:"valIndex,omitempty"`
	HostOffset int    `json:"hostOffset,omitempty"`
}

type webManifestToneMap struct {
	Curve    string  `json:"curve"`
	Exposure float64 `json:"exposure,omitempty"`
}

type webManifestRender struct {
	Format           string              `json:"format"`
	WidthPath        string              `json:"widthPath"`
	HeightPath       string              `json:"heightPath"`
	PixelDim         string              `json:"pixelDim"`
	JitterXPath      string              `json:"jitterXPath,omitempty"`
	JitterYPath      string              `json:"jitterYPath,omitempty"`
	OutputLinearPath string              `json:"outputLinearPath,omitempty"`
	ToneMap          *webManifestToneMap `json:"toneMap,omitempty"`
}

type webManifestGrad struct {
	FwdHostBytes    int                `json:"fwdHostBytes"`
	FwdHostSync     bool               `json:"fwdHostSync"`
	BwdHostBytes    int                `json:"bwdHostBytes"`
	BwdHostSync     bool               `json:"bwdHostSync"`
	TapeBufCount    int                `json:"tapeBufCount"`
	TapeScalarCount int                `json:"tapeScalarCount"`
	FwdPSONames     []string           `json:"fwdPsoNames,omitempty"`
	BwdPSONames     []string           `json:"bwdPsoNames,omitempty"`
	PrimalOutputs   []webManifestParam `json:"primalOutputs"`
	CotInputs       []webManifestParam `json:"cotInputs"`
	GradOutputs     []webManifestParam `json:"gradOutputs"`
}

type webManifestKernel struct {
	Index         int                `json:"index"`
	Selector      string             `json:"selector"`
	Package       string             `json:"package"`
	HasGrad       bool               `json:"hasGrad"`
	HostSync      bool               `json:"hostSync"`
	HostBytes     int                `json:"hostBytes"`
	Dims          []string           `json:"dims"`
	PSONames      []string           `json:"psoNames"`
	Inputs        []webManifestParam `json:"inputs"`
	Outputs       []webManifestParam `json:"outputs"`
	Render        *webManifestRender `json:"render,omitempty"`
	Grad          *webManifestGrad   `json:"grad,omitempty"`
}

// --- Type registry for manifest.json & TypeScript generation ---

type webTypeReg struct {
	byShapeKey map[string]string
	structs    map[string]webManifestStruct
	order      []string
	usedNames  map[string]bool
}

func newWebTypeReg() *webTypeReg {
	return &webTypeReg{
		byShapeKey: map[string]string{},
		structs:    map[string]webManifestStruct{},
		usedNames:  map[string]bool{},
	}
}

func (r *webTypeReg) allocName(base string) string {
	clean := sanitizeABIIdent(base)
	if clean == "" {
		clean = "Struct"
	}
	if !r.usedNames[clean] {
		r.usedNames[clean] = true
		return clean
	}
	for i := 2; ; i++ {
		cand := fmt.Sprintf("%s_%d", clean, i)
		if !r.usedNames[cand] {
			r.usedNames[cand] = true
			return cand
		}
	}
}

func (r *webTypeReg) typeName(s Shape) string {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindZeroCot:
		return "zero"
	case KindFloat, KindFloatLit:
		return "f32"
	case KindFloat64:
		return "f64"
	case KindInt:
		return "i32"
	case KindBool:
		return "bool"
	}
	key := layShapeCTypeKey(s)
	if nm, ok := r.byShapeKey[key]; ok {
		return nm
	}
	mSz, mAl := LayElemLayout(s, TargetMetal)
	cSz, cAl := LayElemLayout(s, TargetC)

	switch s.Kind {
	case KindShape:
		base := s.ShapeName
		if s.ShapePrec == "f32" && !strings.HasSuffix(base, "_F32") && !strings.HasSuffix(base, "_f32") {
			// Disambiguate polymorphic shapes like Vec3[F32] vs Vec3[F64]
			base = base + "_F32"
		} else if s.ShapePrec == "f64" && !strings.HasSuffix(base, "_F64") && !strings.HasSuffix(base, "_f64") {
			base = base + "_F64"
		}
		nm := r.allocName(base)
		r.byShapeKey[key] = nm
		var fields []webManifestField
		mOff, cOff := 0, 0
		for i, sl := range s.SlotShapes {
			fmSz, fmAl := LayElemLayout(sl, TargetMetal)
			fcSz, fcAl := LayElemLayout(sl, TargetC)
			if fmSz == 0 && fcSz == 0 {
				continue
			}
			mOff = alignUpInt(mOff, fmAl)
			cOff = alignUpInt(cOff, fcAl)
			fTy := r.typeName(sl)
			fields = append(fields, webManifestField{
				Name:        s.SlotNames[i],
				Type:        fTy,
				MetalOffset: mOff,
				COffset:     cOff,
			})
			mOff += fmSz
			cOff += fcSz
		}
		r.structs[nm] = webManifestStruct{
			Kind:       "struct",
			MetalSize:  mSz,
			MetalAlign: mAl,
			CSize:      cSz,
			CAlign:     cAl,
			Fields:     fields,
		}
		r.order = append(r.order, nm)
		return nm

	case KindPair:
		nm := r.allocName("Tuple2")
		r.byShapeKey[key] = nm
		var fields []webManifestField
		mOff, cOff := 0, 0
		for idx, el := range []Shape{*s.Left, *s.Right} {
			fmSz, fmAl := LayElemLayout(el, TargetMetal)
			fcSz, fcAl := LayElemLayout(el, TargetC)
			if fmSz == 0 && fcSz == 0 {
				continue
			}
			mOff = alignUpInt(mOff, fmAl)
			cOff = alignUpInt(cOff, fcAl)
			fields = append(fields, webManifestField{
				Name:        fmt.Sprintf("_%d", idx+1),
				Type:        r.typeName(el),
				MetalOffset: mOff,
				COffset:     cOff,
			})
			mOff += fmSz
			cOff += fcSz
		}
		r.structs[nm] = webManifestStruct{
			Kind:       "tuple",
			MetalSize:  mSz,
			MetalAlign: mAl,
			CSize:      cSz,
			CAlign:     cAl,
			Fields:     fields,
		}
		r.order = append(r.order, nm)
		return nm

	case KindArray:
		elTy := r.typeName(*s.Elem)
		nm := r.allocName(fmt.Sprintf("Arr%d_%s", s.ArrayLen, elTy))
		r.byShapeKey[key] = nm
		emSz, _ := LayElemLayout(*s.Elem, TargetMetal)
		ecSz, _ := LayElemLayout(*s.Elem, TargetC)
		r.structs[nm] = webManifestStruct{
			Kind:        "array",
			MetalSize:   mSz,
			MetalAlign:  mAl,
			CSize:       cSz,
			CAlign:      cAl,
			Elem:        elTy,
			Len:         s.ArrayLen,
			MetalStride: emSz,
			CStride:     ecSz,
		}
		r.order = append(r.order, nm)
		return nm
	}
	return "f32"
}

func shapeLayoutDiffersMetalVsC(s Shape) bool {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindZeroCot, KindFloat64, KindInt, KindBool:
		return false
	case KindFloat, KindFloatLit:
		return true // 4B float on Metal vs 8B double on TargetC
	case KindPair:
		return shapeLayoutDiffersMetalVsC(*s.Left) || shapeLayoutDiffersMetalVsC(*s.Right)
	case KindShape:
		for _, sl := range s.SlotShapes {
			if shapeLayoutDiffersMetalVsC(sl) {
				return true
			}
		}
		return false
	case KindArray:
		return s.Elem != nil && shapeLayoutDiffersMetalVsC(*s.Elem)
	}
	return false
}

// --- Internal compiled entry representation ---

type webTapeLeaf struct {
	IsBuf     bool
	ElemBytes int
	Dim       LayDim
	FwdOff    int // byte offset in fwd hostBuf (when !IsBuf)
	BwdOff    int // byte offset in bwd hostBuf (when !IsBuf)
	ByteSize  int // when !IsBuf
	FwdOutIdx int // index in fwdPlan.Outputs
	BwdInIdx  int // index in bwdPlan.Inputs
}

type webKernelEntry struct {
	Index         int
	Corpus        *ast.Corpus
	QualifiedName string
	KD            ast.KernelDecl
	PrimalPlan    *LayKernelPlan
	PrimalKM      *swiftKernelMetalPlan
	PrimalCK      *CompiledLayKernel
	HasGrad       bool
	FwdKD         ast.KernelDecl
	BwdKD         ast.KernelDecl
	FwdPlan       *LayKernelPlan
	BwdPlan       *LayKernelPlan
	FwdKM         *swiftKernelMetalPlan
	BwdKM         *swiftKernelMetalPlan
	PrimalOutCnt  int           // number of primal outputs in FwdPlan.Outputs (0 if packed scalar pair)
	PackedScalar  bool          // true when FwdPlan.Outputs[0] is packed (primal, tape) KindPair
	PackedPrimal  Shape         // left side of packed pair
	TapeLeaves    []webTapeLeaf // ordered tape leaves connecting Fwd -> Bwd
}

func webManifestParamsFromPlan(reg *webTypeReg, plan *LayKernelPlan, km *swiftKernelMetalPlan, isOutput bool) []webManifestParam {
	leaves := plan.Inputs
	if isOutput {
		leaves = plan.Outputs
	}
	out := make([]webManifestParam, 0, len(leaves))
	bufIdx := 0
	valIdx := 0
	for i, lf := range leaves {
		if lf.IsBuf {
			mSz, _ := LayElemLayout(lf.ElemShape, TargetMetal)
			cSz, _ := LayElemLayout(lf.ElemShape, TargetC)
			out = append(out, webManifestParam{
				Name:      lf.Name,
				Label:     lf.Label,
				Kind:      "buf",
				Type:      reg.typeName(lf.ElemShape),
				DimExpr:   lf.Dim.Display(),
				MetalSize: mSz,
				CSize:     cSz,
				BufIndex:  bufIdx,
			})
			bufIdx++
		} else {
			mSz, _ := LayElemLayout(lf.HostShape, TargetMetal)
			cSz, _ := LayElemLayout(lf.HostShape, TargetC)
			hostOff := 0
			if isOutput {
				if hv, ok := km.OutHostByIndex[i]; ok {
					hostOff = km.ValOffsets[hv]
				}
			} else {
				if off, ok := km.ValOffsets[lf.Name]; ok {
					hostOff = off
				}
			}
			out = append(out, webManifestParam{
				Name:       lf.Name,
				Label:      lf.Label,
				Kind:       "val",
				Type:       reg.typeName(lf.HostShape),
				MetalSize:  mSz,
				CSize:      cSz,
				ValIndex:   valIdx,
				HostOffset: hostOff,
			})
			valIdx++
		}
	}
	return out
}

func layDimCExprWeb(d LayDim, dimVar func(dp string) string) string {
	if d.HostVar != "" {
		return "0LL"
	}
	if len(d.Atoms) == 0 {
		if d.Concrete > 0 {
			return strconv.Itoa(d.Concrete) + "LL"
		}
		return "0LL"
	}
	parts := make([]string, 0, len(d.Atoms))
	for _, a := range d.Atoms {
		if _, err := strconv.Atoi(a); err == nil {
			parts = append(parts, "(int64_t)"+a)
		} else {
			parts = append(parts, "(int64_t)"+dimVar(a))
		}
	}
	return "(" + strings.Join(parts, " * ") + ")"
}

func layDimObjCExpr(d LayDim, km *swiftKernelMetalPlan, dimVar func(dp string) string) string {
	if d.HostVar != "" {
		off := km.ValOffsets[d.HostVar]
		return fmt.Sprintf("((int64_t)(*(const int32_t*)(_hostPtr + %d)))", off)
	}
	if len(d.Atoms) == 0 {
		if d.Concrete > 0 {
			return strconv.Itoa(d.Concrete) + "LL"
		}
		return "0LL"
	}
	parts := make([]string, 0, len(d.Atoms))
	for _, a := range d.Atoms {
		if _, err := strconv.Atoi(a); err == nil {
			parts = append(parts, "(int64_t)"+a)
		} else {
			parts = append(parts, "(int64_t)"+dimVar(a))
		}
	}
	return "(" + strings.Join(parts, " * ") + ")"
}

// CompileWebBundle compiles one or more `.lay` corpora into a single `-target web` bundle.
func CompileWebBundle(corpora []*ast.Corpus, opts CompileWebOptions) (*CompiledWebBundle, error) {
	if len(corpora) == 0 {
		return nil, fmt.Errorf("-target web requires at least one .lay corpus")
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

	mb := newSwiftMetalModuleBuilder()
	treg := newWebTypeReg()
	var entries []*webKernelEntry
	var kernelNames []string
	seenQual := map[string]bool{}

	for _, c := range corpora {
		if c == nil || c.Dialect != ast.DialectScala || !c.IsLay {
			return nil, fmt.Errorf("-target web requires typed Scala .lay corpora")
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
				return nil, fmt.Errorf("duplicate kernel %q in web bundle", qual)
			}
			seenQual[qual] = true

			pPlan, err := LowerLayKernel(c, kd)
			if err != nil {
				return nil, fmt.Errorf("kernel %s: %w", qual, err)
			}
			fnSym := defaultLayKernelSymbol(c, kd)
			pKM, err := mb.compileKernelPlan(pPlan, fnSym)
			if err != nil {
				return nil, fmt.Errorf("kernel %s Metal codegen: %w", qual, err)
			}
			pCK, err := CompileLayPlan(pPlan, TargetC, fnSym)
			if err != nil {
				return nil, fmt.Errorf("kernel %s C99 codegen: %w", qual, err)
			}

			ent := &webKernelEntry{
				Index:         len(entries),
				Corpus:        c,
				QualifiedName: qual,
				KD:            kd,
				PrimalPlan:    pPlan,
				PrimalKM:      pKM,
				PrimalCK:      pCK,
			}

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
				fwdKM, err := mb.compileKernelPlan(fwdPlan, defaultLayKernelSymbol(c, fwdKD))
				if err != nil {
					return nil, fmt.Errorf("kernel %s.fwd Metal codegen: %w", qual, err)
				}
				bwdKM, err := mb.compileKernelPlan(bwdPlan, defaultLayKernelSymbol(c, bwdKD))
				if err != nil {
					return nil, fmt.Errorf("kernel %s.bwd Metal codegen: %w", qual, err)
				}
				ent.HasGrad = true
				ent.FwdKD = fwdKD
				ent.BwdKD = bwdKD
				ent.FwdPlan = fwdPlan
				ent.BwdPlan = bwdPlan
				ent.FwdKM = fwdKM
				ent.BwdKM = bwdKM

				if err := wireWebGradTape(ent); err != nil {
					return nil, fmt.Errorf("kernel %s @grad tape wiring: %w", qual, err)
				}
			}

			entries = append(entries, ent)
			kernelNames = append(kernelNames, qual)
		}
	}

	if len(entries) == 0 {
		if entryFilter != "" {
			return nil, fmt.Errorf("kernel %q not found in bundle", entryFilter)
		}
		return nil, fmt.Errorf("no exported 'kernel def' entrypoints found")
	}

	// Build manifest.json (use non-nil empty slices so JSON always emits [] rather than null)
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

	for _, ent := range entries {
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
			tapeBufCnt := 0
			tapeScalarCnt := 0
			for _, tl := range ent.TapeLeaves {
				if tl.IsBuf {
					tapeBufCnt++
				} else {
					tapeScalarCnt++
				}
			}
			// Primal outputs of fwd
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
			// Cotangent inputs of bwd (after tape leaves)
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

	metalSrc := mb.finishMetalSource(provCorpus)

	// Generate per-kernel self-contained C99 files with automatic Metal<->C F32 conversion
	cFiles := make(map[string]string, len(entries))
	for _, ent := range entries {
		fname := fmt.Sprintf("c_k%d.c", ent.Index)
		cFiles[fname] = emitWebKernelCFile(ent)
	}

	// Generate Objective-C dispatch registry `lam_bundle_registry.m`
	regSrc, err := emitWebRegistryObjC(bundleName, manifestJSON, mb, entries)
	if err != nil {
		return nil, err
	}

	return &CompiledWebBundle{
		BundleName:         bundleName,
		ManifestJSON:       manifestJSON,
		MetalSource:        metalSrc,
		RegistryObjCSource: regSrc,
		CFiles:             cFiles,
		HeaderABI:          lamBundleABIHeaderSource,
		KernelNames:        kernelNames,
		StageNames:         append([]string(nil), mb.allStageNames...),
		Provenance:         ComputeProvenance(provCorpus),
	}, nil
}

func wireWebGradTape(ent *webKernelEntry) error {
	// Determine whether fwd returns a packed scalar (primal, tape) KindPair or flattened multi-output leaves
	hasAnyBufOut := false
	for _, o := range ent.FwdPlan.Outputs {
		if o.IsBuf {
			hasAnyBufOut = true
			break
		}
	}
	// Also check if primal outputs > 1 or fwd outputs > 1
	if !hasAnyBufOut && len(ent.FwdPlan.Outputs) == 1 && ent.FwdPlan.Outputs[0].HostShape.Kind == KindPair {
		pairSh := DefaultConcreteShape(ent.FwdPlan.Outputs[0].HostShape)
		lSh := DefaultConcreteShape(*pairSh.Left)
		rSh := DefaultConcreteShape(*pairSh.Right)
		lSz, _ := LayElemLayout(lSh, TargetMetal)
		rSz, rAl := LayElemLayout(rSh, TargetMetal)
		hv := ent.FwdKM.OutHostByIndex[0]
		pairOff := ent.FwdKM.ValOffsets[hv]
		ent.PackedScalar = true
		ent.PackedPrimal = lSh
		ent.PrimalOutCnt = 1
		if rSz > 0 && rSh.Kind != KindZeroCot {
			tapeOff := pairOff + alignUpInt(lSz, rAl)
			if len(ent.BwdPlan.Inputs) == 0 || ent.BwdPlan.Inputs[0].IsBuf {
				return fmt.Errorf("expected scalar tape input 0 in %s.bwd", ent.KD.Selector)
			}
			bwdIn := ent.BwdPlan.Inputs[0]
			ent.TapeLeaves = []webTapeLeaf{{
				IsBuf:     false,
				FwdOff:    tapeOff,
				BwdOff:    ent.BwdKM.ValOffsets[bwdIn.Name],
				ByteSize:  rSz,
				FwdOutIdx: 0,
				BwdInIdx:  0,
			}}
		}
		return nil
	}

	// Flattened outputs: first len(PrimalPlan.Outputs) outputs of FwdPlan are primal outputs; remainder are tape leaves
	ent.PrimalOutCnt = len(ent.PrimalPlan.Outputs)
	if ent.PrimalOutCnt > len(ent.FwdPlan.Outputs) {
		return fmt.Errorf("fwd output count %d < primal output count %d", len(ent.FwdPlan.Outputs), ent.PrimalOutCnt)
	}
	tapeCount := len(ent.FwdPlan.Outputs) - ent.PrimalOutCnt
	if tapeCount > len(ent.BwdPlan.Inputs) {
		return fmt.Errorf("bwd input count %d < tape leaf count %d", len(ent.BwdPlan.Inputs), tapeCount)
	}
	for ti := 0; ti < tapeCount; ti++ {
		fo := ent.FwdPlan.Outputs[ent.PrimalOutCnt+ti]
		bi := ent.BwdPlan.Inputs[ti]
		if fo.IsBuf != bi.IsBuf {
			return fmt.Errorf("tape leaf %d buf mismatch between fwd (%v) and bwd (%v)", ti, fo.IsBuf, bi.IsBuf)
		}
		if fo.IsBuf {
			eSz, _ := LayElemLayout(fo.ElemShape, TargetMetal)
			ent.TapeLeaves = append(ent.TapeLeaves, webTapeLeaf{
				IsBuf:     true,
				ElemBytes: eSz,
				Dim:       fo.Dim,
				FwdOutIdx: ent.PrimalOutCnt + ti,
				BwdInIdx:  ti,
			})
		} else {
			hv := ent.FwdKM.OutHostByIndex[ent.PrimalOutCnt+ti]
			ent.TapeLeaves = append(ent.TapeLeaves, webTapeLeaf{
				IsBuf:     false,
				FwdOff:    ent.FwdKM.ValOffsets[hv],
				BwdOff:    ent.BwdKM.ValOffsets[bi.Name],
				ByteSize:  ent.FwdKM.ValBytes[hv],
				FwdOutIdx: ent.PrimalOutCnt + ti,
				BwdInIdx:  ti,
			})
		}
	}
	return nil
}

// --- Per-kernel C99 file emitter with automatic Metal<->C F32 conversion ---

func emitShapeCopyMetalToC(sb *strings.Builder, s Shape, srcBase, dstBase string, indent string, depth int) {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindZeroCot:
		return
	case KindFloat, KindFloatLit:
		fmt.Fprintf(sb, "%s{ float _v; memcpy(&_v, %s, 4); double _d = (double)_v; memcpy(%s, &_d, 8); }\n", indent, srcBase, dstBase)
	case KindFloat64:
		fmt.Fprintf(sb, "%smemcpy(%s, %s, 8);\n", indent, dstBase, srcBase)
	case KindInt:
		fmt.Fprintf(sb, "%smemcpy(%s, %s, 4);\n", indent, dstBase, srcBase)
	case KindBool:
		fmt.Fprintf(sb, "%smemcpy(%s, %s, 1);\n", indent, dstBase, srcBase)
	case KindPair:
		mOff, cOff := 0, 0
		for _, el := range []Shape{*s.Left, *s.Right} {
			fmSz, fmAl := LayElemLayout(el, TargetMetal)
			fcSz, fcAl := LayElemLayout(el, TargetC)
			if fmSz == 0 && fcSz == 0 {
				continue
			}
			mOff = alignUpInt(mOff, fmAl)
			cOff = alignUpInt(cOff, fcAl)
			emitShapeCopyMetalToC(sb, el, fmt.Sprintf("(%s + %d)", srcBase, mOff), fmt.Sprintf("(%s + %d)", dstBase, cOff), indent, depth+1)
			mOff += fmSz
			cOff += fcSz
		}
	case KindShape:
		mOff, cOff := 0, 0
		for _, sl := range s.SlotShapes {
			fmSz, fmAl := LayElemLayout(sl, TargetMetal)
			fcSz, fcAl := LayElemLayout(sl, TargetC)
			if fmSz == 0 && fcSz == 0 {
				continue
			}
			mOff = alignUpInt(mOff, fmAl)
			cOff = alignUpInt(cOff, fcAl)
			emitShapeCopyMetalToC(sb, sl, fmt.Sprintf("(%s + %d)", srcBase, mOff), fmt.Sprintf("(%s + %d)", dstBase, cOff), indent, depth+1)
			mOff += fmSz
			cOff += fcSz
		}
	case KindArray:
		emSz, _ := LayElemLayout(*s.Elem, TargetMetal)
		ecSz, _ := LayElemLayout(*s.Elem, TargetC)
		iv := fmt.Sprintf("_ai%d", depth)
		fmt.Fprintf(sb, "%sfor (int %s = 0; %s < %d; %s++) {\n", indent, iv, iv, s.ArrayLen, iv)
		emitShapeCopyMetalToC(sb, *s.Elem, fmt.Sprintf("(%s + (size_t)%s * %du)", srcBase, iv, emSz), fmt.Sprintf("(%s + (size_t)%s * %du)", dstBase, iv, ecSz), indent+"    ", depth+1)
		fmt.Fprintf(sb, "%s}\n", indent)
	}
}

func emitShapeCopyCToMetal(sb *strings.Builder, s Shape, srcBase, dstBase string, indent string, depth int) {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindZeroCot:
		return
	case KindFloat, KindFloatLit:
		fmt.Fprintf(sb, "%s{ double _d; memcpy(&_d, %s, 8); float _v = (float)_d; memcpy(%s, &_v, 4); }\n", indent, srcBase, dstBase)
	case KindFloat64:
		fmt.Fprintf(sb, "%smemcpy(%s, %s, 8);\n", indent, dstBase, srcBase)
	case KindInt:
		fmt.Fprintf(sb, "%smemcpy(%s, %s, 4);\n", indent, dstBase, srcBase)
	case KindBool:
		fmt.Fprintf(sb, "%smemcpy(%s, %s, 1);\n", indent, dstBase, srcBase)
	case KindPair:
		mOff, cOff := 0, 0
		for _, el := range []Shape{*s.Left, *s.Right} {
			fmSz, fmAl := LayElemLayout(el, TargetMetal)
			fcSz, fcAl := LayElemLayout(el, TargetC)
			if fmSz == 0 && fcSz == 0 {
				continue
			}
			mOff = alignUpInt(mOff, fmAl)
			cOff = alignUpInt(cOff, fcAl)
			emitShapeCopyCToMetal(sb, el, fmt.Sprintf("(%s + %d)", srcBase, cOff), fmt.Sprintf("(%s + %d)", dstBase, mOff), indent, depth+1)
			mOff += fmSz
			cOff += fcSz
		}
	case KindShape:
		mOff, cOff := 0, 0
		for _, sl := range s.SlotShapes {
			fmSz, fmAl := LayElemLayout(sl, TargetMetal)
			fcSz, fcAl := LayElemLayout(sl, TargetC)
			if fmSz == 0 && fcSz == 0 {
				continue
			}
			mOff = alignUpInt(mOff, fmAl)
			cOff = alignUpInt(cOff, fcAl)
			emitShapeCopyCToMetal(sb, sl, fmt.Sprintf("(%s + %d)", srcBase, cOff), fmt.Sprintf("(%s + %d)", dstBase, mOff), indent, depth+1)
			mOff += fmSz
			cOff += fcSz
		}
	case KindArray:
		emSz, _ := LayElemLayout(*s.Elem, TargetMetal)
		ecSz, _ := LayElemLayout(*s.Elem, TargetC)
		iv := fmt.Sprintf("_ao%d", depth)
		fmt.Fprintf(sb, "%sfor (int %s = 0; %s < %d; %s++) {\n", indent, iv, iv, s.ArrayLen, iv)
		emitShapeCopyCToMetal(sb, *s.Elem, fmt.Sprintf("(%s + (size_t)%s * %du)", srcBase, iv, ecSz), fmt.Sprintf("(%s + (size_t)%s * %du)", dstBase, iv, emSz), indent+"    ", depth+1)
		fmt.Fprintf(sb, "%s}\n", indent)
	}
}

func emitWebKernelCFile(ent *webKernelEntry) string {
	var sb strings.Builder
	sb.WriteString(ent.PrimalCK.Source)
	sb.WriteString("\n// --- Web C-ABI Wrapper ---\n")

	// Parse exact C parameter types from the generated header prototype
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

	// Build dim lookup map
	dimIdx := map[string]int{}
	for i, dp := range plan.DimParams {
		dimIdx[dp] = i
	}
	dimExpr := func(dp string) string {
		return fmt.Sprintf("dims[%d]", dimIdx[dp])
	}

	fmt.Fprintf(&sb, "int32_t lam_web_call_c_%d(\n", ent.Index)
	sb.WriteString("    const int32_t* dims,\n")
	sb.WriteString("    const void* const* in_bufs, const void* const* in_vals,\n")
	sb.WriteString("    void* const* out_bufs, void* const* out_vals,\n")
	sb.WriteString("    uint32_t* fault_bits\n")
	sb.WriteString(") {\n")
	sb.WriteString("    uint32_t _local_flt = 0u;\n")
	sb.WriteString("    uint32_t* _flt = fault_bits ? fault_bits : &_local_flt;\n")
	sb.WriteString("    *_flt = 0u;\n")
	sb.WriteString("    int32_t _rc = 0;\n")
	sb.WriteString("    (void)dims; (void)in_bufs; (void)in_vals; (void)out_bufs; (void)out_vals; (void)_rc;\n")
	if len(plan.DimParams) > 0 {
		fmt.Fprintf(&sb, "    for (int _di = 0; _di < %d; _di++) {\n", len(plan.DimParams))
		sb.WriteString("        if (dims[_di] < 0) { *_flt |= LAM_FAULT_OOB; return 0; }\n")
		sb.WriteString("    }\n")
	}

	var callArgs []string
	for i := range plan.DimParams {
		callArgs = append(callArgs, fmt.Sprintf("dims[%d]", i))
	}

	// Pre-declare all temporary conversion pointers as NULL so cleanup on any early error frees prior allocations.
	var frees []string
	for i, in := range plan.Inputs {
		if in.IsBuf && shapeLayoutDiffersMetalVsC(in.ElemShape) {
			cTy := reg.cType(in.ElemShape)
			tmpVar := fmt.Sprintf("_itmp_%d", i)
			fmt.Fprintf(&sb, "    %s* %s = NULL;\n", cTy, tmpVar)
			frees = append(frees, tmpVar)
		}
	}
	for i, out := range plan.Outputs {
		if out.IsBuf && shapeLayoutDiffersMetalVsC(out.ElemShape) {
			cTy := reg.cType(out.ElemShape)
			tmpVar := fmt.Sprintf("_otmp_%d", i)
			fmt.Fprintf(&sb, "    %s* %s = NULL;\n", cTy, tmpVar)
			frees = append(frees, tmpVar)
		}
	}

	type outNarrow struct {
		tmpVar string
		bufIdx int
		shape  Shape
		cntVar string
		mSz    int
		cSz    int
	}
	var narrows []outNarrow

	inBufIdx, inValIdx := 0, 0
	for i, in := range plan.Inputs {
		if in.IsBuf {
			cTy := reg.cType(in.ElemShape)
			if shapeLayoutDiffersMetalVsC(in.ElemShape) {
				mSz, _ := LayElemLayout(in.ElemShape, TargetMetal)
				cSz, _ := LayElemLayout(in.ElemShape, TargetC)
				cntVar := fmt.Sprintf("_icnt_%d", i)
				tmpVar := fmt.Sprintf("_itmp_%d", i)
				fmt.Fprintf(&sb, "    int64_t %s = %s;\n", cntVar, layDimCExprWeb(in.Dim, dimExpr))
				fmt.Fprintf(&sb, "    if (%s < 0) { *_flt |= LAM_FAULT_OOB; goto _c_cleanup; }\n", cntVar)
				fmt.Fprintf(&sb, "    if (%s > (int64_t)(SIZE_MAX / %du)) { _rc = 3; goto _c_cleanup; }\n", cntVar, maxInt(1, cSz))
				fmt.Fprintf(&sb, "    %s = (%s*)malloc((size_t)(%s > 0 ? %s : 1) * %du);\n", tmpVar, cTy, cntVar, cntVar, cSz)
				fmt.Fprintf(&sb, "    if (!%s) { _rc = 3; goto _c_cleanup; }\n", tmpVar)
				fmt.Fprintf(&sb, "    {\n        const uint8_t* _src = (const uint8_t*)in_bufs[%d];\n        uint8_t* _dst = (uint8_t*)%s;\n", inBufIdx, tmpVar)
				fmt.Fprintf(&sb, "        for (int64_t _i = 0; _i < %s; _i++) {\n", cntVar)
				emitShapeCopyMetalToC(&sb, in.ElemShape, fmt.Sprintf("(_src + (size_t)_i * %du)", mSz), fmt.Sprintf("(_dst + (size_t)_i * %du)", cSz), "            ", 0)
				sb.WriteString("        }\n    }\n")
				callArgs = append(callArgs, tmpVar)
			} else {
				callArgs = append(callArgs, fmt.Sprintf("(const %s*)in_bufs[%d]", cTy, inBufIdx))
			}
			inBufIdx++
		} else {
			cTy := reg.cType(in.HostShape)
			callArgs = append(callArgs, fmt.Sprintf("(*(const %s*)in_vals[%d])", cTy, inValIdx))
			inValIdx++
		}
	}

	outBufIdx, outValIdx := 0, 0
	for i, out := range plan.Outputs {
		if out.IsBuf {
			cTy := reg.cType(out.ElemShape)
			if shapeLayoutDiffersMetalVsC(out.ElemShape) {
				mSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
				cSz, _ := LayElemLayout(out.ElemShape, TargetC)
				cntVar := fmt.Sprintf("_ocnt_%d", i)
				tmpVar := fmt.Sprintf("_otmp_%d", i)
				fmt.Fprintf(&sb, "    int64_t %s = %s;\n", cntVar, layDimCExprWeb(out.Dim, dimExpr))
				fmt.Fprintf(&sb, "    if (%s < 0) { *_flt |= LAM_FAULT_OOB; goto _c_cleanup; }\n", cntVar)
				fmt.Fprintf(&sb, "    if (%s > (int64_t)(SIZE_MAX / %du)) { _rc = 3; goto _c_cleanup; }\n", cntVar, maxInt(1, cSz))
				fmt.Fprintf(&sb, "    %s = (%s*)calloc((size_t)(%s > 0 ? %s : 1), %du);\n", tmpVar, cTy, cntVar, cntVar, cSz)
				fmt.Fprintf(&sb, "    if (!%s) { _rc = 3; goto _c_cleanup; }\n", tmpVar)
				callArgs = append(callArgs, tmpVar)
				narrows = append(narrows, outNarrow{tmpVar: tmpVar, bufIdx: outBufIdx, shape: out.ElemShape, cntVar: cntVar, mSz: mSz, cSz: cSz})
			} else {
				callArgs = append(callArgs, fmt.Sprintf("(%s*)out_bufs[%d]", cTy, outBufIdx))
			}
			outBufIdx++
		} else {
			cTy := reg.cType(out.HostShape)
			callArgs = append(callArgs, fmt.Sprintf("(%s*)out_vals[%d]", cTy, outValIdx))
			outValIdx++
		}
	}
	callArgs = append(callArgs, "_flt")

	fmt.Fprintf(&sb, "    %s(%s);\n", ent.PrimalCK.FnName, strings.Join(callArgs, ", "))

	for _, nr := range narrows {
		fmt.Fprintf(&sb, "    {\n        const uint8_t* _src = (const uint8_t*)%s;\n        uint8_t* _dst = (uint8_t*)out_bufs[%d];\n", nr.tmpVar, nr.bufIdx)
		fmt.Fprintf(&sb, "        for (int64_t _i = 0; _i < %s; _i++) {\n", nr.cntVar)
		emitShapeCopyCToMetal(&sb, nr.shape, fmt.Sprintf("(_src + (size_t)_i * %du)", nr.cSz), fmt.Sprintf("(_dst + (size_t)_i * %du)", nr.mSz), "            ", 0)
		sb.WriteString("        }\n    }\n")
	}
	if len(frees) > 0 {
		sb.WriteString("_c_cleanup:\n")
		for i := len(frees) - 1; i >= 0; i-- {
			fmt.Fprintf(&sb, "    free(%s);\n", frees[i])
		}
	}
	sb.WriteString("    return _rc;\n}\n")
	return sb.String()
}

// --- Objective-C Registry Emitter (`lam_bundle_registry.m`) ---

func emitCByteArrayString(sb *strings.Builder, name string, s string) {
	fmt.Fprintf(sb, "static const char %s[] = {\n", name)
	for i := 0; i < len(s); i++ {
		if i%16 == 0 {
			sb.WriteString("    ")
		}
		fmt.Fprintf(sb, "0x%02x,", s[i])
		if i%16 == 15 || i == len(s)-1 {
			sb.WriteString("\n")
		} else {
			sb.WriteString(" ")
		}
	}
	sb.WriteString("    0x00\n};\n")
}

func emitWebObjCHostPredExpr(preds []swiftHostPred) string {
	if len(preds) == 0 {
		return ""
	}
	parts := make([]string, 0, len(preds))
	for _, p := range preds {
		var e string
		if p.CondBytes == 1 {
			e = fmt.Sprintf("((*(const uint8_t*)(_hostPtr + %d)) != 0u)", p.CondOff)
		} else {
			e = fmt.Sprintf("((*(const int32_t*)(_hostPtr + %d)) != 0)", p.CondOff)
		}
		if p.Negate {
			e = "!(" + e + ")"
		}
		parts = append(parts, e)
	}
	return strings.Join(parts, " && ")
}

func emitWebObjCDispatchList(
	sb *strings.Builder,
	km *swiftKernelMetalPlan,
	dispatches []swiftStageDispatch,
	psoIdxByName map[string]int,
	resolveBuf func(bid string) string,
	ensureBuf func(bid, ind string, scope map[string]bool),
	ensured map[string]bool,
	dimExpr func(dp string) string,
	indent string,
	dispSeq *int,
) error {
	cloneEnsured := func(m map[string]bool) map[string]bool {
		c := make(map[string]bool, len(m))
		for k, v := range m {
			c[k] = v
		}
		return c
	}
	emitBindOffs := func(ind string, byteOff int, slot int) {
		if byteOff < 0 {
			return
		}
		fmt.Fprintf(sb, "%s[_enc setBuffer:(__bridge id<MTLBuffer>)_scratch->offTableBuf offset:%du atIndex:%d];\n", ind, byteOff, slot)
	}
	for _, st := range dispatches {
		di := *dispSeq
		*dispSeq++
		switch st.Kind {
		case swiftStageHost1Thread:
			psoIdx := psoIdxByName[st.PSOName]
			for _, bid := range st.BufIDs {
				ensureBuf(bid, indent, ensured)
			}
			fmt.Fprintf(sb, "%s{\n", indent)
			sub := indent + "    "
			fmt.Fprintf(sb, "%sLAM_ENSURE_ENC();\n", sub)
			fmt.Fprintf(sb, "%s[_enc setComputePipelineState:LAM_PSO(%d)];\n", sub, psoIdx)
			fmt.Fprintf(sb, "%s[_enc setBuffer:_hostBuf offset:_hostOff atIndex:0];\n", sub)
			bIdx := 1
			for _, bid := range st.BufIDs {
				fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:%d];\n", sub, resolveBuf(bid), bIdx)
				bIdx++
			}
			fmt.Fprintf(sb, "%s[_enc setBuffer:_faultBuf offset:0 atIndex:%d];\n", sub, bIdx)
			bIdx++
			emitBindOffs(sub, st.HostOffsByteOff, bIdx)
			fmt.Fprintf(sb, "%s[_enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];\n", sub)
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStage1D, swiftStageIfMuxBuf1D:
			psoIdx := psoIdxByName[st.PSOName]
			if st.Dim.HostVar != "" {
				fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			}
			for _, bid := range st.BufIDs {
				ensureBuf(bid, indent, ensured)
			}
			for _, bid := range st.OutBufIDs {
				ensureBuf(bid, indent, ensured)
			}
			nVar := fmt.Sprintf("_sn_%d", di)
			nExpr := layDimObjCExpr(st.Dim, km, dimExpr)
			fmt.Fprintf(sb, "%s{\n", indent)
			sub := indent + "    "
			fmt.Fprintf(sb, "%sint64_t %s_64 = %s; int32_t %s = (%s_64 > 2147483647LL) ? 2147483647 : ((%s_64 < -2147483648LL) ? -2147483648 : (int32_t)%s_64);\n",
				sub, nVar, nExpr, nVar, nVar, nVar, nVar)
			bodyInd := sub
			if st.Kind == swiftStageIfMuxBuf1D {
				fmt.Fprintf(sb, "%sif (%s > 0) {\n", sub, nVar)
				bodyInd = sub + "    "
			}
			fmt.Fprintf(sb, "%sLAM_ENSURE_ENC();\n", bodyInd)
			fmt.Fprintf(sb, "%s[_enc setComputePipelineState:LAM_PSO(%d)];\n", bodyInd, psoIdx)
			bIdx := 0
			for _, bid := range st.BufIDs {
				fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:%d];\n", bodyInd, resolveBuf(bid), bIdx)
				bIdx++
			}
			for _, bid := range st.OutBufIDs {
				fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:%d];\n", bodyInd, resolveBuf(bid), bIdx)
				bIdx++
			}
			fmt.Fprintf(sb, "%s[_enc setBuffer:_hostBuf offset:_hostOff atIndex:%d];\n", bodyInd, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s[_enc setBytes:&%s length:sizeof(int32_t) atIndex:%d];\n", bodyInd, nVar, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s[_enc setBuffer:_faultBuf offset:0 atIndex:%d];\n", bodyInd, bIdx)
			bIdx++
			emitBindOffs(bodyInd, st.HostOffsByteOff, bIdx)
			fmt.Fprintf(sb, "%sNSUInteger _tg_%d = LAM_PSO(%d).maxTotalThreadsPerThreadgroup;\n", bodyInd, di, psoIdx)
			fmt.Fprintf(sb, "%sif (_tg_%d > 256u) _tg_%d = 256u; if (_tg_%d < 1u) _tg_%d = 1u;\n", bodyInd, di, di, di, di)
			fmt.Fprintf(sb, "%sNSUInteger _w_%d = (%s > 0) ? (NSUInteger)%s : 1u;\n", bodyInd, di, nVar, nVar)
			fmt.Fprintf(sb, "%s[_enc dispatchThreads:MTLSizeMake(_w_%d, 1, 1) threadsPerThreadgroup:MTLSizeMake(_tg_%d, 1, 1)];\n", bodyInd, di, di)
			if st.Kind == swiftStageIfMuxBuf1D {
				fmt.Fprintf(sb, "%s}\n", sub)
			}
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageInject2Pass:
			psoIdx := psoIdxByName[st.PSOName]
			pso2Idx := psoIdxByName[st.PSO2Name]
			if st.Dim.HostVar != "" {
				fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			}
			for _, bid := range st.BufIDs {
				ensureBuf(bid, indent, ensured)
			}
			nExpr := layDimObjCExpr(st.Dim, km, dimExpr)
			fmt.Fprintf(sb, "%s{\n", indent)
			sub := indent + "    "
			fmt.Fprintf(sb, "%sLAM_ENSURE_ENC();\n", sub)
			fmt.Fprintf(sb, "%sint64_t _n64 = %s; int32_t _n = (_n64 > 2147483647LL) ? 2147483647 : ((_n64 < 0) ? 0 : (int32_t)_n64);\n", sub, nExpr)
			fmt.Fprintf(sb, "%sint32_t _ng = (_n > 0) ? ((_n + %d - 1) / %d) : 1;\n", sub, st.TGSize, st.TGSize)
			fmt.Fprintf(sb, "%sif (_ng > %d) _ng = %d;\n", sub, st.MaxGroups, st.MaxGroups)
			fmt.Fprintf(sb, "%sint32_t _rargs[2] = { _n, _ng };\n", sub)
			fmt.Fprintf(sb, "%sid<MTLBuffer> _pAcc = _lam_scratch_red_acc(_scratch, (NSUInteger)_ng * %du);\n", sub, st.StateBytes)
			fmt.Fprintf(sb, "%sid<MTLBuffer> _pAct = _lam_scratch_red_act(_scratch, (NSUInteger)_ng);\n", sub)
			fmt.Fprintf(sb, "%sif (!_pAcc || !_pAct) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", sub)
			fmt.Fprintf(sb, "%s[_enc setComputePipelineState:LAM_PSO(%d)];\n", sub, psoIdx)
			bIdx := 0
			for _, bid := range st.BufIDs {
				fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:%d];\n", sub, resolveBuf(bid), bIdx)
				bIdx++
			}
			fmt.Fprintf(sb, "%s[_enc setBuffer:_pAcc offset:0 atIndex:%d];\n", sub, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s[_enc setBuffer:_pAct offset:0 atIndex:%d];\n", sub, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s[_enc setBuffer:_hostBuf offset:_hostOff atIndex:%d];\n", sub, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s[_enc setBytes:_rargs length:sizeof(_rargs) atIndex:%d];\n", sub, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s[_enc setBuffer:_faultBuf offset:0 atIndex:%d];\n", sub, bIdx)
			bIdx++
			emitBindOffs(sub, st.HostOffsByteOff, bIdx)
			fmt.Fprintf(sb, "%s[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];\n", sub, st.TGSize)
			fmt.Fprintf(sb, "%s[_enc setComputePipelineState:LAM_PSO(%d)];\n", sub, pso2Idx)
			fmt.Fprintf(sb, "%s[_enc setBuffer:_pAcc offset:0 atIndex:0];\n", sub)
			fmt.Fprintf(sb, "%s[_enc setBuffer:_pAct offset:0 atIndex:1];\n", sub)
			fmt.Fprintf(sb, "%s[_enc setBuffer:_hostBuf offset:_hostOff atIndex:2];\n", sub)
			fmt.Fprintf(sb, "%s[_enc setBytes:_rargs length:sizeof(_rargs) atIndex:3];\n", sub)
			fmt.Fprintf(sb, "%s[_enc setBuffer:_faultBuf offset:0 atIndex:4];\n", sub)
			emitBindOffs(sub, st.HostOffsByteOff, 5)
			fmt.Fprintf(sb, "%s[_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];\n", sub, st.MaxGroups)
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageReduce2D:
			psoIdx := psoIdxByName[st.PSOName]
			pso2Idx := psoIdxByName[st.PSO2Name]
			if st.Dim.HostVar != "" || st.InnerDim.HostVar != "" {
				fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			}
			for _, bid := range st.BufIDs {
				ensureBuf(bid, indent, ensured)
			}
			for _, bid := range st.OutBufIDs {
				ensureBuf(bid, indent, ensured)
			}
			mExpr := layDimObjCExpr(st.Dim, km, dimExpr)
			pExpr := layDimObjCExpr(st.InnerDim, km, dimExpr)
			fmt.Fprintf(sb, "%s{\n", indent)
			sub := indent + "    "
			fmt.Fprintf(sb, "%sLAM_ENSURE_ENC();\n", sub)
			fmt.Fprintf(sb, "%sint64_t _mLen64 = %s; int32_t _mLen = (_mLen64 > 2147483647LL) ? 2147483647 : ((_mLen64 < 0) ? 0 : (int32_t)_mLen64);\n", sub, mExpr)
			fmt.Fprintf(sb, "%sint64_t _pLen64 = %s; int32_t _pLen = (_pLen64 > 2147483647LL) ? 2147483647 : ((_pLen64 < 0) ? 0 : (int32_t)_pLen64);\n", sub, pExpr)
			if st.PSO3Name != "" {
				psoTIdx := psoIdxByName[st.PSO3Name]
				sub2 := sub + "    "
				fmt.Fprintf(sb, "%sif (_mLen > 0 && _pLen > 0 && (_mLen >= %d || _pLen <= 256)) {\n", sub, metalReduce2DTiledMinM)
				fmt.Fprintf(sb, "%sint32_t _nGroupsM = (_mLen - 1) / %d + 1;\n", sub2, st.TileM)
				fmt.Fprintf(sb, "%sint32_t _maxTilesP = (_pLen - 1) / %d + 1;\n", sub2, st.TileP)
				fmt.Fprintf(sb, "%sint32_t _tSplitK = 1;\n", sub2)
				fmt.Fprintf(sb, "%sif (_nGroupsM < %d && _maxTilesP > 1 && %d > 1) {\n", sub2, metalReduce2DTiledTargetTGs, st.MaxGroups)
				fmt.Fprintf(sb, "%s    _tSplitK = (%d + _nGroupsM - 1) / _nGroupsM;\n", sub2, metalReduce2DTiledTargetTGs)
				fmt.Fprintf(sb, "%s    if (_tSplitK > _maxTilesP) _tSplitK = _maxTilesP;\n", sub2)
				fmt.Fprintf(sb, "%s    if (_tSplitK > %d) _tSplitK = %d;\n", sub2, st.MaxGroups, st.MaxGroups)
				fmt.Fprintf(sb, "%s    if (_tSplitK < 1) _tSplitK = 1;\n", sub2)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%sint32_t _rargs[4] = { _mLen, _pLen, _tSplitK, 0 };\n", sub2)
				fmt.Fprintf(sb, "%sNSUInteger _tGroups = (NSUInteger)_nGroupsM * (NSUInteger)_tSplitK;\n", sub2)
				fmt.Fprintf(sb, "%sid<MTLBuffer> _pAcc = _faultBuf;\n%sid<MTLBuffer> _pAct = _faultBuf;\n", sub2, sub2)
				fmt.Fprintf(sb, "%sif (_tSplitK > 1) {\n", sub2)
				fmt.Fprintf(sb, "%s    NSUInteger _pSlots = (NSUInteger)_mLen * (NSUInteger)_tSplitK;\n", sub2)
				fmt.Fprintf(sb, "%s    _pAcc = _lam_scratch_red_acc(_scratch, _pSlots * %du);\n", sub2, st.StateBytes)
				fmt.Fprintf(sb, "%s    _pAct = _lam_scratch_red_act(_scratch, _pSlots);\n", sub2)
				fmt.Fprintf(sb, "%s    if (!_pAcc || !_pAct) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", sub2)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%s[_enc setComputePipelineState:LAM_PSO(%d)];\n", sub2, psoTIdx)
				bIdx := 0
				for _, bid := range st.BufIDs {
					fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:%d];\n", sub2, resolveBuf(bid), bIdx)
					bIdx++
				}
				fmt.Fprintf(sb, "%s[_enc setBuffer:_pAcc offset:0 atIndex:%d];\n", sub2, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s[_enc setBuffer:_pAct offset:0 atIndex:%d];\n", sub2, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:%d];\n", sub2, resolveBuf(st.OutBufIDs[0]), bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s[_enc setBuffer:_hostBuf offset:_hostOff atIndex:%d];\n", sub2, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s[_enc setBytes:_rargs length:16 atIndex:%d];\n", sub2, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s[_enc setBuffer:_faultBuf offset:0 atIndex:%d];\n", sub2, bIdx)
				bIdx++
				emitBindOffs(sub2, st.HostOffsByteOff, bIdx)
				fmt.Fprintf(sb, "%s[_enc dispatchThreadgroups:MTLSizeMake(_tGroups, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];\n", sub2, st.TileM)
				fmt.Fprintf(sb, "%sif (_tSplitK > 1) {\n", sub2)
				fmt.Fprintf(sb, "%s    [_enc setComputePipelineState:LAM_PSO(%d)];\n", sub2, pso2Idx)
				fmt.Fprintf(sb, "%s    [_enc setBuffer:_pAcc offset:0 atIndex:0];\n", sub2)
				fmt.Fprintf(sb, "%s    [_enc setBuffer:_pAct offset:0 atIndex:1];\n", sub2)
				fmt.Fprintf(sb, "%s    [_enc setBuffer:%s offset:0 atIndex:2];\n", sub2, resolveBuf(st.OutBufIDs[0]))
				fmt.Fprintf(sb, "%s    [_enc setBuffer:_hostBuf offset:_hostOff atIndex:3];\n", sub2)
				fmt.Fprintf(sb, "%s    [_enc setBytes:_rargs length:16 atIndex:4];\n", sub2)
				fmt.Fprintf(sb, "%s    [_enc setBuffer:_faultBuf offset:0 atIndex:5];\n", sub2)
				emitBindOffs(sub2+"    ", st.HostOffsByteOff, 6)
				fmt.Fprintf(sb, "%s    [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_mLen, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];\n", sub2, st.MaxGroups)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%s} else {\n", sub)
				fmt.Fprintf(sb, "%sint32_t _splitK = (_pLen > 0) ? ((_pLen - 1) / %d + 1) : 1;\n", sub2, st.TGSize)
				fmt.Fprintf(sb, "%sif (_splitK > %d) _splitK = %d;\n", sub2, st.MaxGroups, st.MaxGroups)
				fmt.Fprintf(sb, "%sint32_t _rargs[4] = { _mLen, _pLen, _splitK, 0 };\n", sub2)
				fmt.Fprintf(sb, "%sNSUInteger _nGroups = (_mLen > 0) ? ((NSUInteger)_mLen * (NSUInteger)_splitK) : 1u;\n", sub2)
				fmt.Fprintf(sb, "%sid<MTLBuffer> _pAcc = _lam_scratch_red_acc(_scratch, _nGroups * %du);\n", sub2, st.StateBytes)
				fmt.Fprintf(sb, "%sid<MTLBuffer> _pAct = _lam_scratch_red_act(_scratch, _nGroups);\n", sub2)
				fmt.Fprintf(sb, "%sif (!_pAcc || !_pAct) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", sub2)
				fmt.Fprintf(sb, "%s[_enc setComputePipelineState:LAM_PSO(%d)];\n", sub2, psoIdx)
				bIdx2 := 0
				for _, bid := range st.BufIDs {
					fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:%d];\n", sub2, resolveBuf(bid), bIdx2)
					bIdx2++
				}
				fmt.Fprintf(sb, "%s[_enc setBuffer:_pAcc offset:0 atIndex:%d];\n", sub2, bIdx2)
				bIdx2++
				fmt.Fprintf(sb, "%s[_enc setBuffer:_pAct offset:0 atIndex:%d];\n", sub2, bIdx2)
				bIdx2++
				fmt.Fprintf(sb, "%s[_enc setBuffer:_hostBuf offset:_hostOff atIndex:%d];\n", sub2, bIdx2)
				bIdx2++
				fmt.Fprintf(sb, "%s[_enc setBytes:_rargs length:16 atIndex:%d];\n", sub2, bIdx2)
				bIdx2++
				fmt.Fprintf(sb, "%s[_enc setBuffer:_faultBuf offset:0 atIndex:%d];\n", sub2, bIdx2)
				bIdx2++
				emitBindOffs(sub2, st.HostOffsByteOff, bIdx2)
				fmt.Fprintf(sb, "%sif (_mLen > 0 && _pLen > 0) {\n", sub2)
				fmt.Fprintf(sb, "%s    [_enc dispatchThreadgroups:MTLSizeMake(_nGroups, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];\n", sub2, st.TGSize)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%s[_enc setComputePipelineState:LAM_PSO(%d)];\n", sub2, pso2Idx)
				fmt.Fprintf(sb, "%s[_enc setBuffer:_pAcc offset:0 atIndex:0];\n", sub2)
				fmt.Fprintf(sb, "%s[_enc setBuffer:_pAct offset:0 atIndex:1];\n", sub2)
				fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:2];\n", sub2, resolveBuf(st.OutBufIDs[0]))
				fmt.Fprintf(sb, "%s[_enc setBuffer:_hostBuf offset:_hostOff atIndex:3];\n", sub2)
				fmt.Fprintf(sb, "%s[_enc setBytes:_rargs length:16 atIndex:4];\n", sub2)
				fmt.Fprintf(sb, "%s[_enc setBuffer:_faultBuf offset:0 atIndex:5];\n", sub2)
				emitBindOffs(sub2, st.HostOffsByteOff, 6)
				fmt.Fprintf(sb, "%s[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(_mLen > 0 ? _mLen : 1), 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];\n", sub2, st.MaxGroups)
				fmt.Fprintf(sb, "%s}\n", sub)
			} else {
				fmt.Fprintf(sb, "%sint32_t _splitK = (_pLen > 0) ? ((_pLen + %d - 1) / %d) : 1;\n", sub, st.TGSize, st.TGSize)
				fmt.Fprintf(sb, "%sif (_splitK > %d) _splitK = %d;\n", sub, st.MaxGroups, st.MaxGroups)
				fmt.Fprintf(sb, "%sint32_t _rargs[4] = { _mLen, _pLen, _splitK, 0 };\n", sub)
				fmt.Fprintf(sb, "%sNSUInteger _nGroups = (_mLen > 0) ? ((NSUInteger)_mLen * (NSUInteger)_splitK) : 1u;\n", sub)
				fmt.Fprintf(sb, "%sid<MTLBuffer> _pAcc = _lam_scratch_red_acc(_scratch, _nGroups * %du);\n", sub, st.StateBytes)
				fmt.Fprintf(sb, "%sid<MTLBuffer> _pAct = _lam_scratch_red_act(_scratch, _nGroups);\n", sub)
				fmt.Fprintf(sb, "%sif (!_pAcc || !_pAct) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", sub)
				fmt.Fprintf(sb, "%s[_enc setComputePipelineState:LAM_PSO(%d)];\n", sub, psoIdx)
				bIdx := 0
				for _, bid := range st.BufIDs {
					fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:%d];\n", sub, resolveBuf(bid), bIdx)
					bIdx++
				}
				fmt.Fprintf(sb, "%s[_enc setBuffer:_pAcc offset:0 atIndex:%d];\n", sub, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s[_enc setBuffer:_pAct offset:0 atIndex:%d];\n", sub, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s[_enc setBuffer:_hostBuf offset:_hostOff atIndex:%d];\n", sub, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s[_enc setBytes:_rargs length:16 atIndex:%d];\n", sub, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s[_enc setBuffer:_faultBuf offset:0 atIndex:%d];\n", sub, bIdx)
				bIdx++
				emitBindOffs(sub, st.HostOffsByteOff, bIdx)
				fmt.Fprintf(sb, "%sif (_mLen > 0 && _pLen > 0) {\n", sub)
				fmt.Fprintf(sb, "%s    [_enc dispatchThreadgroups:MTLSizeMake(_nGroups, 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];\n", sub, st.TGSize)
				fmt.Fprintf(sb, "%s}\n", sub)
				fmt.Fprintf(sb, "%s[_enc setComputePipelineState:LAM_PSO(%d)];\n", sub, pso2Idx)
				fmt.Fprintf(sb, "%s[_enc setBuffer:_pAcc offset:0 atIndex:0];\n", sub)
				fmt.Fprintf(sb, "%s[_enc setBuffer:_pAct offset:0 atIndex:1];\n", sub)
				fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:2];\n", sub, resolveBuf(st.OutBufIDs[0]))
				fmt.Fprintf(sb, "%s[_enc setBuffer:_hostBuf offset:_hostOff atIndex:3];\n", sub)
				fmt.Fprintf(sb, "%s[_enc setBytes:_rargs length:16 atIndex:4];\n", sub)
				fmt.Fprintf(sb, "%s[_enc setBuffer:_faultBuf offset:0 atIndex:5];\n", sub)
				emitBindOffs(sub, st.HostOffsByteOff, 6)
				fmt.Fprintf(sb, "%s[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(_mLen > 0 ? _mLen : 1), 1, 1) threadsPerThreadgroup:MTLSizeMake(%d, 1, 1)];\n", sub, st.MaxGroups)
			}
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageLuSolve:
			nExpr := layDimObjCExpr(st.Dim, km, dimExpr)
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			for _, bid := range st.BufIDs {
				ensureBuf(bid, indent, ensured)
			}
			for _, bid := range st.OutBufIDs {
				ensureBuf(bid, indent, ensured)
			}
			bodyInd := indent
			if pe := emitWebObjCHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif (%s) {\n", indent, pe)
				bodyInd = indent + "    "
			}
			fmt.Fprintf(sb, "%s_lam_lu_solve_f64(%s, %s, %s, (int)(%s), _faultBuf);\n",
				bodyInd, resolveBuf(st.BufIDs[0]), resolveBuf(st.BufIDs[1]), resolveBuf(st.OutBufIDs[0]), nExpr)
			if len(st.HostPreds) > 0 {
				fmt.Fprintf(sb, "%s}\n", indent)
			}

		case swiftStageLuFactor:
			nExpr := layDimObjCExpr(st.Dim, km, dimExpr)
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			for _, bid := range st.BufIDs {
				ensureBuf(bid, indent, ensured)
			}
			for _, bid := range st.OutBufIDs {
				ensureBuf(bid, indent, ensured)
			}
			bodyInd := indent
			if pe := emitWebObjCHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif (%s) {\n", indent, pe)
				bodyInd = indent + "    "
			}
			fmt.Fprintf(sb, "%s_lam_lu_factor_f64(%s, %s, %s, (int)(%s), _faultBuf);\n",
				bodyInd, resolveBuf(st.BufIDs[0]), resolveBuf(st.OutBufIDs[0]), resolveBuf(st.OutBufIDs[1]), nExpr)
			if len(st.HostPreds) > 0 {
				fmt.Fprintf(sb, "%s}\n", indent)
			}

		case swiftStageLuSolveFactored:
			nExpr := layDimObjCExpr(st.Dim, km, dimExpr)
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			for _, bid := range st.BufIDs {
				ensureBuf(bid, indent, ensured)
			}
			for _, bid := range st.OutBufIDs {
				ensureBuf(bid, indent, ensured)
			}
			trInt := 0
			if st.LuTranspose {
				trInt = 1
			}
			bodyInd := indent
			if pe := emitWebObjCHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif (%s) {\n", indent, pe)
				bodyInd = indent + "    "
			}
			fmt.Fprintf(sb, "%s_lam_lu_solve_factored_f64(%s, %s, %s, %s, (int)(%s), %d, _faultBuf);\n",
				bodyInd, resolveBuf(st.BufIDs[0]), resolveBuf(st.BufIDs[1]), resolveBuf(st.BufIDs[2]), resolveBuf(st.OutBufIDs[0]), nExpr, trInt)
			if len(st.HostPreds) > 0 {
				fmt.Fprintf(sb, "%s}\n", indent)
			}

		case swiftStageScatterAdd:
			psoIdx := psoIdxByName[st.PSOName]
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			for _, bid := range st.BufIDs {
				ensureBuf(bid, indent, ensured)
			}
			ensureBuf(st.ScatterDestBufID, indent, ensured)
			for _, bid := range st.OutBufIDs {
				ensureBuf(bid, indent, ensured)
			}
			if pe := emitWebObjCHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif (%s) {\n", indent, pe)
			} else {
				fmt.Fprintf(sb, "%s{\n", indent)
			}
			sub := indent + "    "
			mExpr := layDimObjCExpr(st.Dim, km, dimExpr)
			nExpr := layDimObjCExpr(st.ScatterDestDim, km, dimExpr)
			fmt.Fprintf(sb, "%sint64_t _scM64 = %s;\n", sub, mExpr)
			fmt.Fprintf(sb, "%sint64_t _scN64 = %s;\n", sub, nExpr)
			fmt.Fprintf(sb, "%sif (_scM64 < 0 || _scN64 < 0 || _scM64 > 2147483647LL || _scN64 > 2147483647LL || _scM64 * %dLL > 2147483647LL) {\n", sub, st.ScatterK)
			fmt.Fprintf(sb, "%s    *(uint32_t*)[_faultBuf contents] |= (1u << 3);\n", sub)
			fmt.Fprintf(sb, "%s} else {\n", sub)
			sub2 := sub + "    "
			fmt.Fprintf(sb, "%sint32_t _scM = (int32_t)_scM64; int32_t _scN = (int32_t)_scN64;\n", sub2)
			fmt.Fprintf(sb, "%sNSUInteger _scE = (NSUInteger)(_scM64 * %dLL);\n", sub2, st.ScatterK)
			fmt.Fprintf(sb, "%sid<MTLBuffer> _scIdx = [_dev newBufferWithLength:(_scE > 0 ? _scE : 1u) * 4u options:MTLResourceStorageModeShared];\n", sub2)
			fmt.Fprintf(sb, "%sid<MTLBuffer> _scDel = [_dev newBufferWithLength:(_scE > 0 ? _scE : 1u) * %du options:MTLResourceStorageModeShared];\n", sub2, st.ScatterElemBytes)
			fmt.Fprintf(sb, "%sif (!_scIdx || !_scDel) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", sub2)
			fmt.Fprintf(sb, "%sLAM_ENSURE_ENC();\n", sub2)
			fmt.Fprintf(sb, "%s[_enc setComputePipelineState:LAM_PSO(%d)];\n", sub2, psoIdx)
			bIdx := 0
			for _, bid := range st.BufIDs {
				fmt.Fprintf(sb, "%s[_enc setBuffer:%s offset:0 atIndex:%d];\n", sub2, resolveBuf(bid), bIdx)
				bIdx++
			}
			fmt.Fprintf(sb, "%s[_enc setBuffer:_scIdx offset:0 atIndex:%d];\n", sub2, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s[_enc setBuffer:_scDel offset:0 atIndex:%d];\n", sub2, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s[_enc setBuffer:_hostBuf offset:_hostOff atIndex:%d];\n", sub2, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s[_enc setBytes:&_scM length:sizeof(int32_t) atIndex:%d];\n", sub2, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s[_enc setBuffer:_faultBuf offset:0 atIndex:%d];\n", sub2, bIdx)
			bIdx++
			emitBindOffs(sub2, st.HostOffsByteOff, bIdx)
			fmt.Fprintf(sb, "%sNSUInteger _scTG = LAM_PSO(%d).maxTotalThreadsPerThreadgroup; if (_scTG > 256u) _scTG = 256u; if (_scTG < 1u) _scTG = 1u;\n", sub2, psoIdx)
			fmt.Fprintf(sb, "%s[_enc dispatchThreads:MTLSizeMake((NSUInteger)(_scM > 0 ? _scM : 1), 1, 1) threadsPerThreadgroup:MTLSizeMake(_scTG, 1, 1)];\n", sub2)
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", sub2)
			fmt.Fprintf(sb, "%sstatic const int _scOffs_%d[] = {", sub2, di)
			for li, lf := range st.ScatterLeaves {
				if li > 0 {
					sb.WriteString(", ")
				}
				fmt.Fprintf(sb, "%d", lf.ByteOff)
			}
			sb.WriteString("};\n")
			fmt.Fprintf(sb, "%sstatic const int _scF64_%d[] = {", sub2, di)
			for li, lf := range st.ScatterLeaves {
				if li > 0 {
					sb.WriteString(", ")
				}
				if lf.IsF64 {
					sb.WriteString("1")
				} else {
					sb.WriteString("0")
				}
			}
			sb.WriteString("};\n")
			fmt.Fprintf(sb, "%s_lam_scatter_add_reduce(%s, %s, _scIdx, _scDel, (int)_scN, (int)_scE, %d, %d, _scOffs_%d, _scF64_%d, _faultBuf);\n",
				sub2, resolveBuf(st.ScatterDestBufID), resolveBuf(st.OutBufIDs[0]), st.ScatterElemBytes, len(st.ScatterLeaves), di, di)
			fmt.Fprintf(sb, "%s}\n", sub)
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageConverge:
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			for _, sl := range st.ConvSlots {
				if sl.IsBuf {
					ensureBuf(sl.InitBufID, indent, ensured)
					ensureBuf(sl.InBufID, indent, ensured)
					ensureBuf(sl.NextBufID, indent, ensured)
					ensureBuf(sl.OutBufID, indent, ensured)
				}
			}
			if pe := emitWebObjCHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif (%s) {\n", indent, pe)
			} else {
				fmt.Fprintf(sb, "%s{\n", indent)
			}
			sub := indent + "    "
			fmt.Fprintf(sb, "%sdouble _tol = 0.0; memcpy(&_tol, _hostPtr + %d, 8);\n", sub, st.TolOff)
			fmt.Fprintf(sb, "%sint32_t _maxIt = *(const int32_t*)(_hostPtr + %d);\n", sub, st.MaxItOff)
			fmt.Fprintf(sb, "%suint32_t _paramFlt = (*(const uint32_t*)(_hostPtr + %d)) | (*(const uint32_t*)(_hostPtr + %d));\n", sub, st.TolFltOff, st.MaxItFltOff)
			fmt.Fprintf(sb, "%suint32_t _cflt = _paramFlt;\n", sub)
			emitCopySlots := func(ind, fromKind, toKind string, addFlt bool, extraFltExpr string) {
				stagedBuf := map[string]string{}
				stagedBufLen := map[string]string{}
				stagedHostVal := map[int]string{}
				stagedHostFlt := map[int]string{}
				stagedHostEflt := map[int]string{}
				var stagedHeapFrees []string
				if fromKind == "next" && toKind == "in" {
					for j, slJ := range st.ConvSlots {
						aliased := false
						for i := j + 1; i < len(st.ConvSlots); i++ {
							slI := st.ConvSlots[i]
							if slI.IsBuf && slJ.IsBuf && slI.NextBufID == slJ.InBufID {
								aliased = true
								break
							}
							if !slI.IsBuf && !slJ.IsBuf && (slI.NextFltOff == slJ.InFltOff || (slJ.ValBytes > 0 && slI.NextValOff == slJ.InValOff)) {
								aliased = true
								break
							}
						}
						if !aliased {
							continue
						}
						if slJ.IsBuf && slJ.ElemBytes > 0 {
							sv := fmt.Sprintf("_cvStgB_%d_%d", di, j)
							ln := fmt.Sprintf("_cvStgBLen_%d_%d", di, j)
							cntE := layDimObjCExpr(slJ.Dim, km, dimExpr)
							fmt.Fprintf(sb, "%sint64_t %s_cnt = %s; size_t %s = (%s_cnt > 0) ? ((size_t)%s_cnt * %du) : 0u;\n", ind, sv, cntE, ln, sv, sv, slJ.ElemBytes)
							fmt.Fprintf(sb, "%suint8_t* %s = (%s > 0u) ? (uint8_t*)malloc(%s) : NULL;\n", ind, sv, ln, ln)
							fmt.Fprintf(sb, "%sif (%s > 0u && !%s) { ", ind, ln, sv)
							for _, prev := range stagedHeapFrees {
								fmt.Fprintf(sb, "free(%s); ", prev)
							}
							sb.WriteString("_err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n")
							fmt.Fprintf(sb, "%sif (%s) memcpy(%s, [%s contents], %s);\n", ind, sv, sv, resolveBuf(slJ.InBufID), ln)
							stagedBuf[slJ.InBufID] = sv
							stagedBufLen[slJ.InBufID] = ln
							stagedHeapFrees = append(stagedHeapFrees, sv)
						} else if !slJ.IsBuf {
							if slJ.ValBytes > 0 && slJ.InValOff >= 0 {
								sv := fmt.Sprintf("_cvStgV_%d_%d", di, j)
								fmt.Fprintf(sb, "%suint8_t %s[%d]; memcpy(%s, _hostPtr + %d, %du);\n", ind, sv, slJ.ValBytes, sv, slJ.InValOff, slJ.ValBytes)
								stagedHostVal[slJ.InValOff] = sv
							}
							sf := fmt.Sprintf("_cvStgF_%d_%d", di, j)
							fmt.Fprintf(sb, "%suint32_t %s = *(const uint32_t*)(_hostPtr + %d);\n", ind, sf, slJ.InFltOff)
							stagedHostFlt[slJ.InFltOff] = sf
							if slJ.EfltBytes > 0 && slJ.InEfltOff >= 0 {
								se := fmt.Sprintf("_cvStgE_%d_%d", di, j)
								fmt.Fprintf(sb, "%suint8_t %s[%d]; memcpy(%s, _hostPtr + %d, %du);\n", ind, se, slJ.EfltBytes, se, slJ.InEfltOff, slJ.EfltBytes)
								stagedHostEflt[slJ.InEfltOff] = se
							}
						}
					}
				}
				for _, sl := range st.ConvSlots {
					if sl.IsBuf {
						if sl.ElemBytes == 0 {
							continue
						}
						var srcID, dstID string
						switch fromKind {
						case "init":
							srcID = sl.InitBufID
						case "next":
							srcID = sl.NextBufID
						case "in":
							srcID = sl.InBufID
						}
						switch toKind {
						case "in":
							dstID = sl.InBufID
						case "out":
							dstID = sl.OutBufID
						}
						if sv, ok := stagedBuf[srcID]; ok {
							ln := stagedBufLen[srcID]
							fmt.Fprintf(sb, "%sif (%s) memcpy([%s contents], %s, %s);\n", ind, sv, resolveBuf(dstID), sv, ln)
						} else if srcID != dstID {
							cntE := layDimObjCExpr(sl.Dim, km, dimExpr)
							fmt.Fprintf(sb, "%s{ int64_t _nc = %s; if (_nc > 0) memcpy([%s contents], [%s contents], (size_t)_nc * %du); }\n",
								ind, cntE, resolveBuf(dstID), resolveBuf(srcID), sl.ElemBytes)
						}
					} else {
						var sVal, dVal, sFlt, dFlt, sEflt, dEflt int
						switch fromKind {
						case "init":
							sVal, sFlt, sEflt = sl.InitValOff, sl.InitFltOff, sl.InitEfltOff
						case "next":
							sVal, sFlt, sEflt = sl.NextValOff, sl.NextFltOff, sl.NextEfltOff
						case "in":
							sVal, sFlt, sEflt = sl.InValOff, sl.InFltOff, sl.InEfltOff
						}
						switch toKind {
						case "in":
							dVal, dFlt, dEflt = sl.InValOff, sl.InFltOff, sl.InEfltOff
						case "out":
							dVal, dFlt, dEflt = sl.OutValOff, sl.OutFltOff, sl.OutEfltOff
						}
						if sl.ValBytes > 0 && sVal >= 0 && dVal >= 0 {
							if sv, ok := stagedHostVal[sVal]; ok {
								fmt.Fprintf(sb, "%smemcpy(_hostPtr + %d, %s, %du);\n", ind, dVal, sv, sl.ValBytes)
							} else if sVal != dVal {
								fmt.Fprintf(sb, "%smemmove(_hostPtr + %d, _hostPtr + %d, %du);\n", ind, dVal, sVal, sl.ValBytes)
							}
						}
						if sFlt >= 0 && dFlt >= 0 {
							fltExpr := fmt.Sprintf("(*(const uint32_t*)(_hostPtr + %d))", sFlt)
							if sf, ok := stagedHostFlt[sFlt]; ok {
								fltExpr = sf
							}
							if extraFltExpr != "" {
								fmt.Fprintf(sb, "%s{ uint32_t _f = %s | %s; *(uint32_t*)(_hostPtr + %d) = _f; }\n", ind, fltExpr, extraFltExpr, dFlt)
							} else {
								fmt.Fprintf(sb, "%s{ uint32_t _f = %s; *(uint32_t*)(_hostPtr + %d) = _f; }\n", ind, fltExpr, dFlt)
							}
							if addFlt {
								fmt.Fprintf(sb, "%s_cflt |= %s;\n", ind, fltExpr)
							}
						}
						if sl.EfltBytes > 0 && sEflt >= 0 && dEflt >= 0 {
							if se, ok := stagedHostEflt[sEflt]; ok {
								fmt.Fprintf(sb, "%smemcpy(_hostPtr + %d, %s, %du);\n", ind, dEflt, se, sl.EfltBytes)
							} else if sEflt != dEflt {
								fmt.Fprintf(sb, "%smemmove(_hostPtr + %d, _hostPtr + %d, %du);\n", ind, dEflt, sEflt, sl.EfltBytes)
							}
							if extraFltExpr != "" {
								fmt.Fprintf(sb, "%s*(uint32_t*)(_hostPtr + %d) |= %s;\n", ind, dEflt, extraFltExpr)
							}
						}
					}
				}
				for _, fv := range stagedHeapFrees {
					fmt.Fprintf(sb, "%sfree(%s);\n", ind, fv)
				}
			}
			emitCopySlots(sub, "init", "in", true, "")
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _cflt;\n", sub)
			if st.ConvIsSolves {
				fmt.Fprintf(sb, "%sif (_paramFlt == 0u) {\n", sub)
				sub2 := sub + "    "
				fmt.Fprintf(sb, "%sif (!isfinite(_tol) || _tol < 0.0 || _maxIt <= 0) {\n%s    _cflt |= (1u << 4);\n", sub2, sub2)
				fmt.Fprintf(sb, "%s} else if ((_cflt & ((1u << 2) | (1u << 4))) == 0u) {\n", sub2)
				sub3 := sub2 + "    "
				fmt.Fprintf(sb, "%suint32_t _savedFlt = *(const uint32_t*)[_faultBuf contents];\n", sub3)
				fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] = 0u;\n", sub3)
				stepEnsured := cloneEnsured(ensured)
				if err := emitWebObjCDispatchList(sb, km, st.StepDispatches, psoIdxByName, resolveBuf, ensureBuf, stepEnsured, dimExpr, sub3, dispSeq); err != nil {
					return err
				}
				fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", sub3)
				fmt.Fprintf(sb, "%suint32_t _stepFlt = *(const uint32_t*)[_faultBuf contents];\n", sub3)
				fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _savedFlt;\n", sub3)
				for _, sl := range st.ConvSlots {
					if !sl.IsBuf && sl.NextFltOff >= 0 {
						fmt.Fprintf(sb, "%s_stepFlt |= *(const uint32_t*)(_hostPtr + %d);\n", sub3, sl.NextFltOff)
					}
				}
				fmt.Fprintf(sb, "%sif (_stepFlt != 0u) {\n%s    _cflt |= _stepFlt;\n%s} else {\n", sub3, sub3, sub3)
				sub4 := sub3 + "    "
				fmt.Fprintf(sb, "%sdouble _res = 0.0; memcpy(&_res, _hostPtr + %d, 8);\n", sub4, st.ResOff)
				fmt.Fprintf(sb, "%suint32_t _rflt = *(const uint32_t*)(_hostPtr + %d);\n", sub4, st.ResFltOff)
				fmt.Fprintf(sb, "%s_cflt |= _rflt;\n", sub4)
				fmt.Fprintf(sb, "%sif (!isfinite(_res)) { _cflt |= ((1u << 2) | (1u << 4)); }\n", sub4)
				fmt.Fprintf(sb, "%selse if (_rflt == 0u && !(_res <= _tol)) { _cflt |= (1u << 4); }\n", sub4)
				fmt.Fprintf(sb, "%s}\n", sub3)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%s}\n", sub)
			} else {
				fmt.Fprintf(sb, "%sint _conv = 0;\n", sub)
				fmt.Fprintf(sb, "%sif (!isfinite(_tol) || _tol < 0.0 || _maxIt < 0) {\n%s    _cflt |= (1u << 4);\n", sub, sub)
				fmt.Fprintf(sb, "%s} else if ((_cflt & ((1u << 2) | (1u << 4))) == 0u) {\n", sub)
				sub2 := sub + "    "
				fmt.Fprintf(sb, "%sfor (int32_t _it = 0; _it < _maxIt; _it++) {\n", sub2)
				sub3 := sub2 + "    "
				fmt.Fprintf(sb, "%suint32_t _savedFlt = *(const uint32_t*)[_faultBuf contents];\n", sub3)
				fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] = 0u;\n", sub3)
				stepEnsured := cloneEnsured(ensured)
				if err := emitWebObjCDispatchList(sb, km, st.StepDispatches, psoIdxByName, resolveBuf, ensureBuf, stepEnsured, dimExpr, sub3, dispSeq); err != nil {
					return err
				}
				fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", sub3)
				fmt.Fprintf(sb, "%suint32_t _stepFlt = *(const uint32_t*)[_faultBuf contents];\n", sub3)
				fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _savedFlt;\n", sub3)
				fmt.Fprintf(sb, "%sif (_stepFlt != 0u) { _cflt |= _stepFlt; break; }\n", sub3)
				fmt.Fprintf(sb, "%sdouble _res = 0.0; memcpy(&_res, _hostPtr + %d, 8);\n", sub3, st.ResOff)
				fmt.Fprintf(sb, "%suint32_t _rflt = *(const uint32_t*)(_hostPtr + %d);\n", sub3, st.ResFltOff)
				emitCopySlots(sub3, "next", "in", true, "")
				fmt.Fprintf(sb, "%s_cflt |= _rflt;\n", sub3)
				fmt.Fprintf(sb, "%sif (!isfinite(_res)) { _cflt |= ((1u << 2) | (1u << 4)); break; }\n", sub3)
				fmt.Fprintf(sb, "%sif (_rflt == 0u && _res <= _tol) { _conv = 1; break; }\n", sub3)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%sif (!_conv) { _cflt |= (1u << 4); }\n", sub2)
				fmt.Fprintf(sb, "%s}\n", sub)
			}
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _cflt;\n", sub)
			emitCopySlots(sub, "in", "out", false, "_cflt")
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageKrylov:
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			for _, bid := range st.BufIDs {
				ensureBuf(bid, indent, ensured)
			}
			for _, bid := range st.OutBufIDs {
				ensureBuf(bid, indent, ensured)
			}
			nExpr := layDimObjCExpr(st.Dim, km, dimExpr)
			bodyInd := indent
			if pe := emitWebObjCHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif (%s) {\n", indent, pe)
				bodyInd = indent + "    "
			}
			if err := emitWebKrylovObjC(sb, km, st, di, psoIdxByName, resolveBuf, ensureBuf, ensured, dimExpr, nExpr, bodyInd, dispSeq); err != nil {
				return err
			}
			if len(st.HostPreds) > 0 {
				fmt.Fprintf(sb, "%s}\n", indent)
			}

		case swiftStageEvolve:
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			for i, sl := range st.ConvSlots {
				if sl.IsBuf {
					ensureBuf(sl.InitBufID, indent, ensured)
					ensureBuf(sl.InBufID, indent, ensured)
					ensureBuf(sl.NextBufID, indent, ensured)
					ensureBuf(sl.OutBufID, indent, ensured)
				}
				if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
					ensureBuf(st.EvolveAnchorBufIDs[i], indent, ensured)
				}
			}
			if pe := emitWebObjCHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif (%s) {\n", indent, pe)
			} else {
				fmt.Fprintf(sb, "%s{\n", indent)
			}
			sub := indent + "    "
			fmt.Fprintf(sb, "%sint32_t _evSteps = *(const int32_t*)(_hostPtr + %d);\n", sub, st.EvolveStepsOff)
			fmt.Fprintf(sb, "%suint32_t _eflt = *(const uint32_t*)(_hostPtr + %d);\n", sub, st.EvolveStepsFltOff)
			hasAnchors := len(st.EvolveAnchorBufIDs) == len(st.ConvSlots) && len(st.EvolveAnchorBufIDs) > 0
			C := st.EvolveCheckpoints
			if C < 1 {
				C = 1
			}
			emitSaveAnchor := func(ind, kExpr string) {
				for i, sl := range st.ConvSlots {
					ancID := st.EvolveAnchorBufIDs[i]
					if sl.IsBuf {
						if sl.ElemBytes == 0 {
							continue
						}
						nE := layDimObjCExpr(sl.Dim, km, dimExpr)
						fmt.Fprintf(sb, "%s{ int64_t _an = %s; if (_an > 0) memcpy((uint8_t*)[%s contents] + (size_t)(%s) * (size_t)_an * %du, [%s contents], (size_t)_an * %du); }\n",
							ind, nE, resolveBuf(ancID), kExpr, sl.ElemBytes, resolveBuf(sl.InBufID), sl.ElemBytes)
					} else if sl.ValBytes > 0 && sl.InValOff >= 0 {
						fmt.Fprintf(sb, "%smemcpy((uint8_t*)[%s contents] + (size_t)(%s) * %du, _hostPtr + %d, %du);\n",
							ind, resolveBuf(ancID), kExpr, sl.ValBytes, sl.InValOff, sl.ValBytes)
					}
				}
			}
			emitWebCopySlots(sb, km, st.ConvSlots, resolveBuf, dimExpr, sub, "init", "in", "_eflt", true, "", fmt.Sprintf("ev0_%d", di))
			if hasAnchors {
				fmt.Fprintf(sb, "%sfor (int32_t _ak = 0; _ak < %d; _ak++) {\n", sub, C)
				emitSaveAnchor(sub+"    ", "_ak")
				fmt.Fprintf(sb, "%s}\n", sub)
			}
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _eflt;\n", sub)
			fmt.Fprintf(sb, "%sif (_evSteps < 0) {\n%s    _eflt |= (1u << 3);\n", sub, sub)
			fmt.Fprintf(sb, "%s} else if (_evSteps > 0 && _eflt == 0u) {\n", sub)
			sub2 := sub + "    "
			if hasAnchors {
				fmt.Fprintf(sb, "%sint32_t _numAnc = (_evSteps < %d) ? _evSteps : %d;\n", sub2, C, C)
				fmt.Fprintf(sb, "%sint32_t _nextAnc = 0;\n", sub2)
			}
			fmt.Fprintf(sb, "%sfor (int32_t _evIt = 0; _evIt < _evSteps; _evIt++) {\n", sub2)
			sub3 := sub2 + "    "
			if hasAnchors {
				fmt.Fprintf(sb, "%sif (_nextAnc < _numAnc && (int64_t)_evIt == ((int64_t)_nextAnc * (int64_t)_evSteps) / (int64_t)_numAnc) {\n", sub3)
				emitSaveAnchor(sub3+"    ", "_nextAnc")
				fmt.Fprintf(sb, "%s    _nextAnc += 1;\n%s}\n", sub3, sub3)
			}
			fmt.Fprintf(sb, "%suint32_t _savedFlt = *(const uint32_t*)[_faultBuf contents];\n", sub3)
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] = 0u;\n", sub3)
			evStepEnsured := cloneEnsured(ensured)
			if err := emitWebObjCDispatchList(sb, km, st.StepDispatches, psoIdxByName, resolveBuf, ensureBuf, evStepEnsured, dimExpr, sub3, dispSeq); err != nil {
				return err
			}
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", sub3)
			fmt.Fprintf(sb, "%suint32_t _stepFlt = *(const uint32_t*)[_faultBuf contents];\n", sub3)
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _savedFlt;\n", sub3)
			fmt.Fprintf(sb, "%sif (_stepFlt != 0u) { _eflt |= _stepFlt; break; }\n", sub3)
			emitWebCopySlots(sb, km, st.ConvSlots, resolveBuf, dimExpr, sub3, "next", "in", "_eflt", true, "", fmt.Sprintf("evn_%d", di))
			fmt.Fprintf(sb, "%s}\n", sub2)
			fmt.Fprintf(sb, "%s}\n", sub)
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _eflt;\n", sub)
			emitWebCopySlots(sb, km, st.ConvSlots, resolveBuf, dimExpr, sub, "in", "out", "_eflt", false, "_eflt", fmt.Sprintf("evo_%d", di))
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageEvolveBwd:
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", indent)
			for _, aid := range st.EvolveAnchorBufIDs {
				if aid != "" {
					ensureBuf(aid, indent, ensured)
				}
			}
			for _, sl := range st.ConvSlots {
				if sl.IsBuf {
					ensureBuf(sl.InBufID, indent, ensured)
					ensureBuf(sl.NextBufID, indent, ensured)
				}
			}
			for _, sl := range st.EvolveBwdCotSlots {
				if sl.IsBuf {
					ensureBuf(sl.InitBufID, indent, ensured)
					ensureBuf(sl.InBufID, indent, ensured)
					ensureBuf(sl.NextBufID, indent, ensured)
					ensureBuf(sl.OutBufID, indent, ensured)
				}
			}
			for _, sl := range st.EvolveBwdOuterSlots {
				if sl.IsBuf {
					ensureBuf(sl.NextBufID, indent, ensured)
					ensureBuf(sl.OutBufID, indent, ensured)
				}
			}
			if pe := emitWebObjCHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif (%s) {\n", indent, pe)
			} else {
				fmt.Fprintf(sb, "%s{\n", indent)
			}
			sub := indent + "    "
			C := st.EvolveCheckpoints
			if C < 1 {
				C = 1
			}
			fmt.Fprintf(sb, "%sint32_t _ebSteps = *(const int32_t*)(_hostPtr + %d);\n", sub, st.EvolveStepsOff)
			fmt.Fprintf(sb, "%suint32_t _ebFlt = *(const uint32_t*)(_hostPtr + %d);\n", sub, st.EvolveStepsFltOff)
			emitWebCopySlots(sb, km, st.EvolveBwdCotSlots, resolveBuf, dimExpr, sub, "init", "in", "_ebFlt", true, "", fmt.Sprintf("ebc0_%d", di))
			for _, sl := range st.EvolveBwdOuterSlots {
				if sl.IsBuf {
					if sl.ElemBytes > 0 {
						nE := layDimObjCExpr(sl.Dim, km, dimExpr)
						fmt.Fprintf(sb, "%s{ int64_t _on = %s; if (_on > 0) memset([%s contents], 0, (size_t)_on * %du); }\n",
							sub, nE, resolveBuf(sl.OutBufID), sl.ElemBytes)
					}
				} else {
					if sl.ValBytes > 0 && sl.OutValOff >= 0 {
						fmt.Fprintf(sb, "%smemset(_hostPtr + %d, 0, %du);\n", sub, sl.OutValOff, sl.ValBytes)
					}
					if sl.OutFltOff >= 0 {
						fmt.Fprintf(sb, "%s*(uint32_t*)(_hostPtr + %d) = 0u;\n", sub, sl.OutFltOff)
					}
					if sl.EfltBytes > 0 && sl.OutEfltOff >= 0 {
						fmt.Fprintf(sb, "%smemset(_hostPtr + %d, 0, %du);\n", sub, sl.OutEfltOff, sl.EfltBytes)
					}
				}
			}
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _ebFlt;\n", sub)
			fmt.Fprintf(sb, "%sif (_ebSteps < 0) {\n%s    _ebFlt |= (1u << 3);\n", sub, sub)
			fmt.Fprintf(sb, "%s} else if (_ebSteps > 0) {\n", sub)
			sub2 := sub + "    "
			// Transient C-slot replay scratch (ARC-managed NSMutableData so early goto _lam_fail never leaks)
			for i, sl := range st.ConvSlots {
				if sl.IsBuf {
					if sl.ElemBytes > 0 {
						nE := layDimObjCExpr(sl.Dim, km, dimExpr)
						fmt.Fprintf(sb, "%sint64_t _ebCnt_%d_%d = %s;\n", sub2, di, i, nE)
						fmt.Fprintf(sb, "%ssize_t _ebSlotB_%d_%d = (_ebCnt_%d_%d > 0) ? ((size_t)_ebCnt_%d_%d * %du) : 0u;\n", sub2, di, i, di, i, di, i, sl.ElemBytes)
						fmt.Fprintf(sb, "%sNSMutableData* _ebScrB_%d_%d = (_ebSlotB_%d_%d > 0u) ? [NSMutableData dataWithLength:(NSUInteger)%d * _ebSlotB_%d_%d] : nil;\n", sub2, di, i, di, i, C, di, i)
						fmt.Fprintf(sb, "%sif (_ebSlotB_%d_%d > 0u && !_ebScrB_%d_%d) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", sub2, di, i, di, i)
						fmt.Fprintf(sb, "%suint8_t* _ebScrBPtr_%d_%d = (uint8_t*)[_ebScrB_%d_%d mutableBytes];\n", sub2, di, i, di, i)
					}
				} else if sl.ValBytes > 0 && sl.InValOff >= 0 {
					fmt.Fprintf(sb, "%sNSMutableData* _ebScrH_%d_%d = [NSMutableData dataWithLength:(NSUInteger)%d * %du];\n", sub2, di, i, C, sl.ValBytes)
					fmt.Fprintf(sb, "%sif (!_ebScrH_%d_%d) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", sub2, di, i)
					fmt.Fprintf(sb, "%suint8_t* _ebScrHPtr_%d_%d = (uint8_t*)[_ebScrH_%d_%d mutableBytes];\n", sub2, di, i, di, i)
				}
			}
			fmt.Fprintf(sb, "%sint32_t _ebSnapStep[%d]; memset(_ebSnapStep, 0, sizeof(_ebSnapStep));\n", sub2, C)
			fmt.Fprintf(sb, "%sint32_t _ebNumAnc = (_ebSteps < %d) ? _ebSteps : %d;\n", sub2, C, C)
			fmt.Fprintf(sb, "%sint _ebFailed = 0;\n", sub2)

			emitLoadAnc0 := func(ind, segExpr string) {
				for i, sl := range st.ConvSlots {
					ancID := st.EvolveAnchorBufIDs[i]
					if sl.IsBuf {
						if sl.ElemBytes > 0 {
							fmt.Fprintf(sb, "%sif (_ebSlotB_%d_%d > 0u) memcpy(_ebScrBPtr_%d_%d, (const uint8_t*)[%s contents] + (size_t)(%s) * _ebSlotB_%d_%d, _ebSlotB_%d_%d);\n",
								ind, di, i, di, i, resolveBuf(ancID), segExpr, di, i, di, i)
						}
					} else if sl.ValBytes > 0 && sl.InValOff >= 0 {
						fmt.Fprintf(sb, "%smemcpy(_ebScrHPtr_%d_%d, (const uint8_t*)[%s contents] + (size_t)(%s) * %du, %du);\n",
							ind, di, i, resolveBuf(ancID), segExpr, sl.ValBytes, sl.ValBytes)
					}
				}
			}
			emitInstall := func(ind, idxExpr string) {
				for i, sl := range st.ConvSlots {
					if sl.IsBuf {
						if sl.ElemBytes > 0 {
							fmt.Fprintf(sb, "%sif (_ebSlotB_%d_%d > 0u) memcpy([%s contents], _ebScrBPtr_%d_%d + (size_t)(%s) * _ebSlotB_%d_%d, _ebSlotB_%d_%d);\n",
								ind, di, i, resolveBuf(sl.InBufID), di, i, idxExpr, di, i, di, i)
						}
					} else {
						if sl.ValBytes > 0 && sl.InValOff >= 0 {
							fmt.Fprintf(sb, "%smemcpy(_hostPtr + %d, _ebScrHPtr_%d_%d + (size_t)(%s) * %du, %du);\n",
								ind, sl.InValOff, di, i, idxExpr, sl.ValBytes, sl.ValBytes)
						}
						if sl.InFltOff >= 0 {
							fmt.Fprintf(sb, "%s*(uint32_t*)(_hostPtr + %d) = 0u;\n", ind, sl.InFltOff)
						}
						if sl.EfltBytes > 0 && sl.InEfltOff >= 0 {
							fmt.Fprintf(sb, "%smemset(_hostPtr + %d, 0, %du);\n", ind, sl.InEfltOff, sl.EfltBytes)
						}
					}
				}
			}
			emitCapture := func(ind, idxExpr string) {
				for i, sl := range st.ConvSlots {
					if sl.IsBuf {
						if sl.ElemBytes > 0 {
							fmt.Fprintf(sb, "%sif (_ebSlotB_%d_%d > 0u) memcpy(_ebScrBPtr_%d_%d + (size_t)(%s) * _ebSlotB_%d_%d, [%s contents], _ebSlotB_%d_%d);\n",
								ind, di, i, di, i, idxExpr, di, i, resolveBuf(sl.InBufID), di, i)
						}
					} else if sl.ValBytes > 0 && sl.InValOff >= 0 {
						fmt.Fprintf(sb, "%smemcpy(_ebScrHPtr_%d_%d + (size_t)(%s) * %du, _hostPtr + %d, %du);\n",
							ind, di, i, idxExpr, sl.ValBytes, sl.InValOff, sl.ValBytes)
					}
				}
			}

			fmt.Fprintf(sb, "%sfor (int32_t _ebSeg = _ebNumAnc - 1; _ebSeg >= 0; _ebSeg--) {\n", sub2)
			sub3 := sub2 + "    "
			fmt.Fprintf(sb, "%sif (_ebFailed) break;\n", sub3)
			fmt.Fprintf(sb, "%sint32_t _ebSegStart = (int32_t)(((int64_t)_ebSeg * (int64_t)_ebSteps) / (int64_t)_ebNumAnc);\n", sub3)
			fmt.Fprintf(sb, "%sint32_t _ebSegEnd = (_ebSeg + 1 < _ebNumAnc) ? (int32_t)(((int64_t)(_ebSeg + 1) * (int64_t)_ebSteps) / (int64_t)_ebNumAnc) : _ebSteps;\n", sub3)
			fmt.Fprintf(sb, "%sint _ebTop = 0;\n", sub3)
			emitLoadAnc0(sub3, "_ebSeg")
			fmt.Fprintf(sb, "%s_ebSnapStep[0] = _ebSegStart;\n", sub3)
			fmt.Fprintf(sb, "%sfor (int32_t _ebT = _ebSegEnd - 1; _ebT >= _ebSegStart; _ebT--) {\n", sub3)
			sub4 := sub3 + "    "
			fmt.Fprintf(sb, "%sif (_ebFailed) break;\n", sub4)
			fmt.Fprintf(sb, "%swhile (_ebTop > 0 && _ebSnapStep[_ebTop] > _ebT) { _ebTop -= 1; }\n", sub4)
			fmt.Fprintf(sb, "%sint _ebLoaded = 0;\n", sub4)
			fmt.Fprintf(sb, "%swhile (_ebSnapStep[_ebTop] < _ebT && !_ebFailed) {\n", sub4)
			sub5 := sub4 + "    "
			fmt.Fprintf(sb, "%sint32_t _ebCur = _ebSnapStep[_ebTop];\n", sub5)
			fmt.Fprintf(sb, "%sint _ebRem = (int)(_ebT - _ebCur);\n", sub5)
			fmt.Fprintf(sb, "%sint _ebFree = (%d - 1) - _ebTop;\n", sub5, C)
			fmt.Fprintf(sb, "%sint _ebIsFinal = (_ebFree <= 0 || _ebRem <= 1) ? 1 : 0;\n", sub5)
			fmt.Fprintf(sb, "%sint _ebAdv = _ebIsFinal ? _ebRem : _lam_revolve_opt_advance(_ebRem, _ebFree);\n", sub5)
			emitInstall(sub5, "_ebTop")
			fmt.Fprintf(sb, "%sfor (int _ebAi = 0; _ebAi < _ebAdv; _ebAi++) {\n", sub5)
			aSub := sub5 + "    "
			fmt.Fprintf(sb, "%sif (_ebFailed) break;\n", aSub)
			fmt.Fprintf(sb, "%suint32_t _ebacSF = *(const uint32_t*)[_faultBuf contents];\n", aSub)
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] = 0u;\n", aSub)
			ebFwdEnsured := cloneEnsured(ensured)
			if err := emitWebObjCDispatchList(sb, km, st.StepDispatches, psoIdxByName, resolveBuf, ensureBuf, ebFwdEnsured, dimExpr, aSub, dispSeq); err != nil {
				return err
			}
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", aSub)
			fmt.Fprintf(sb, "%suint32_t _ebacEF = *(const uint32_t*)[_faultBuf contents];\n", aSub)
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _ebacSF;\n", aSub)
			fmt.Fprintf(sb, "%sif (_ebacEF != 0u) { _ebFlt |= _ebacEF; _ebFailed = 1; break; }\n", aSub)
			emitWebCopySlots(sb, km, st.ConvSlots, resolveBuf, dimExpr, aSub, "next", "in", "_ebFlt", true, "", fmt.Sprintf("ebac_%d", di))
			fmt.Fprintf(sb, "%s}\n", sub5)
			fmt.Fprintf(sb, "%sif (_ebIsFinal) { _ebLoaded = 1; break; }\n", sub5)
			fmt.Fprintf(sb, "%sif (_ebFailed) break;\n", sub5)
			fmt.Fprintf(sb, "%s_ebTop += 1;\n", sub5)
			emitCapture(sub5, "_ebTop")
			fmt.Fprintf(sb, "%s_ebSnapStep[_ebTop] = _ebCur + (int32_t)_ebAdv;\n", sub5)
			fmt.Fprintf(sb, "%s}\n", sub4)
			fmt.Fprintf(sb, "%sif (_ebFailed) break;\n", sub4)
			fmt.Fprintf(sb, "%sif (!_ebLoaded) {\n", sub4)
			emitInstall(sub4+"    ", "_ebTop")
			fmt.Fprintf(sb, "%s}\n", sub4)
			// Single-step backward VJP at state[_ebT]:
			fmt.Fprintf(sb, "%suint32_t _ebBSF = *(const uint32_t*)[_faultBuf contents];\n", sub4)
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] = 0u;\n", sub4)
			ebBwdEnsured := cloneEnsured(ensured)
			if err := emitWebObjCDispatchList(sb, km, st.BwdStepDispatches, psoIdxByName, resolveBuf, ensureBuf, ebBwdEnsured, dimExpr, sub4, dispSeq); err != nil {
				return err
			}
			fmt.Fprintf(sb, "%sLAM_FLUSH_GPU();\n", sub4)
			fmt.Fprintf(sb, "%suint32_t _ebBEF = *(const uint32_t*)[_faultBuf contents];\n", sub4)
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _ebBSF;\n", sub4)
			fmt.Fprintf(sb, "%sif (_ebBEF != 0u) { _ebFlt |= _ebBEF; _ebFailed = 1; break; }\n", sub4)
			emitWebCopySlots(sb, km, st.EvolveBwdCotSlots, resolveBuf, dimExpr, sub4, "next", "in", "_ebFlt", true, "", fmt.Sprintf("ebcb_%d", di))
			for i, sl := range st.EvolveBwdOuterSlots {
				leaves := st.EvolveBwdOuterLeaves[i]
				if len(leaves) == 0 {
					continue
				}
				fmt.Fprintf(sb, "%sstatic const int _ebOffs_%d_%d[] = {", sub4, di, i)
				for li, lf := range leaves {
					if li > 0 {
						sb.WriteString(", ")
					}
					fmt.Fprintf(sb, "%d", lf.ByteOff)
				}
				sb.WriteString("};\n")
				fmt.Fprintf(sb, "%sstatic const int _ebF64_%d_%d[] = {", sub4, di, i)
				for li, lf := range leaves {
					if li > 0 {
						sb.WriteString(", ")
					}
					if lf.IsF64 {
						sb.WriteString("1")
					} else {
						sb.WriteString("0")
					}
				}
				sb.WriteString("};\n")
				if sl.IsBuf {
					if sl.ElemBytes > 0 {
						nE := layDimObjCExpr(sl.Dim, km, dimExpr)
						fmt.Fprintf(sb, "%s_lam_accum_float_leaves([%s contents], [%s contents], %s, %d, %d, _ebOffs_%d_%d, _ebF64_%d_%d, &_ebFlt);\n",
							sub4, resolveBuf(sl.OutBufID), resolveBuf(sl.NextBufID), nE, sl.ElemBytes, len(leaves), di, i, di, i)
					}
				} else if sl.ValBytes > 0 && sl.OutValOff >= 0 && sl.NextValOff >= 0 {
					fmt.Fprintf(sb, "%s_lam_accum_float_leaves(_hostPtr + %d, _hostPtr + %d, 1, %d, %d, _ebOffs_%d_%d, _ebF64_%d_%d, &_ebFlt);\n",
						sub4, sl.OutValOff, sl.NextValOff, sl.ValBytes, len(leaves), di, i, di, i)
					if sl.NextFltOff >= 0 {
						fmt.Fprintf(sb, "%s_ebFlt |= *(const uint32_t*)(_hostPtr + %d);\n", sub4, sl.NextFltOff)
					}
				}
			}
			fmt.Fprintf(sb, "%s}\n", sub3)
			fmt.Fprintf(sb, "%s}\n", sub2)
			fmt.Fprintf(sb, "%s}\n", sub)
			fmt.Fprintf(sb, "%s*(uint32_t*)[_faultBuf contents] |= _ebFlt;\n", sub)
			emitWebCopySlots(sb, km, st.EvolveBwdCotSlots, resolveBuf, dimExpr, sub, "in", "out", "_ebFlt", false, "_ebFlt", fmt.Sprintf("ebco_%d", di))
			for _, sl := range st.EvolveBwdOuterSlots {
				if !sl.IsBuf {
					if sl.OutFltOff >= 0 {
						fmt.Fprintf(sb, "%s*(uint32_t*)(_hostPtr + %d) |= _ebFlt;\n", sub, sl.OutFltOff)
					}
					if sl.EfltBytes > 0 && sl.OutEfltOff >= 0 {
						fmt.Fprintf(sb, "%s*(uint32_t*)(_hostPtr + %d) |= _ebFlt;\n", sub, sl.OutEfltOff)
					}
				}
			}
			fmt.Fprintf(sb, "%s}\n", indent)

		default:
			return fmt.Errorf("web target: unsupported Metal dispatch stage kind %v (not yet implemented for -target web)", st.Kind)
		}
	}
	return nil
}

func emitWebCopySlots(
	sb *strings.Builder,
	km *swiftKernelMetalPlan,
	slots []swiftConvSlot,
	resolveBuf func(bid string) string,
	dimExpr func(dp string) string,
	ind, fromKind, toKind, fltAccumVar string,
	addFlt bool,
	extraFltExpr, tag string,
) {
	stagedBuf := map[string]string{}
	stagedBufLen := map[string]string{}
	stagedHostVal := map[int]string{}
	stagedHostFlt := map[int]string{}
	stagedHostEflt := map[int]string{}
	if fromKind == "next" && toKind == "in" {
		for j, slJ := range slots {
			aliased := false
			for i := j + 1; i < len(slots); i++ {
				slI := slots[i]
				if slI.IsBuf && slJ.IsBuf && slJ.InBufID != "" && slI.NextBufID == slJ.InBufID {
					aliased = true
					break
				}
				if !slI.IsBuf && !slJ.IsBuf && ((slJ.InFltOff >= 0 && slI.NextFltOff == slJ.InFltOff) || (slJ.ValBytes > 0 && slJ.InValOff >= 0 && slI.NextValOff == slJ.InValOff)) {
					aliased = true
					break
				}
			}
			if !aliased {
				continue
			}
			if slJ.IsBuf && slJ.ElemBytes > 0 {
				sv := fmt.Sprintf("_%s_stgB_%d", tag, j)
				ln := fmt.Sprintf("_%s_stgBLen_%d", tag, j)
				cntE := layDimObjCExpr(slJ.Dim, km, dimExpr)
				fmt.Fprintf(sb, "%sint64_t %s_cnt = %s; size_t %s = (%s_cnt > 0) ? ((size_t)%s_cnt * %du) : 0u;\n", ind, sv, cntE, ln, sv, sv, slJ.ElemBytes)
				fmt.Fprintf(sb, "%sNSMutableData* %s = (%s > 0u) ? [NSMutableData dataWithLength:%s] : nil;\n", ind, sv, ln, ln)
				fmt.Fprintf(sb, "%sif (%s > 0u && !%s) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", ind, ln, sv)
				fmt.Fprintf(sb, "%sif (%s) memcpy([%s mutableBytes], [%s contents], %s);\n", ind, sv, sv, resolveBuf(slJ.InBufID), ln)
				stagedBuf[slJ.InBufID] = sv
				stagedBufLen[slJ.InBufID] = ln
			} else if !slJ.IsBuf {
				if slJ.ValBytes > 0 && slJ.InValOff >= 0 {
					sv := fmt.Sprintf("_%s_stgV_%d", tag, j)
					fmt.Fprintf(sb, "%suint8_t %s[%d]; memcpy(%s, _hostPtr + %d, %du);\n", ind, sv, slJ.ValBytes, sv, slJ.InValOff, slJ.ValBytes)
					stagedHostVal[slJ.InValOff] = sv
				}
				if slJ.InFltOff >= 0 {
					sf := fmt.Sprintf("_%s_stgF_%d", tag, j)
					fmt.Fprintf(sb, "%suint32_t %s = *(const uint32_t*)(_hostPtr + %d);\n", ind, sf, slJ.InFltOff)
					stagedHostFlt[slJ.InFltOff] = sf
				}
				if slJ.EfltBytes > 0 && slJ.InEfltOff >= 0 {
					se := fmt.Sprintf("_%s_stgE_%d", tag, j)
					fmt.Fprintf(sb, "%suint8_t %s[%d]; memcpy(%s, _hostPtr + %d, %du);\n", ind, se, slJ.EfltBytes, se, slJ.InEfltOff, slJ.EfltBytes)
					stagedHostEflt[slJ.InEfltOff] = se
				}
			}
		}
	}
	for _, sl := range slots {
		if sl.IsBuf {
			if sl.ElemBytes == 0 {
				continue
			}
			var srcID, dstID string
			switch fromKind {
			case "init":
				srcID = sl.InitBufID
			case "next":
				srcID = sl.NextBufID
			case "in":
				srcID = sl.InBufID
			}
			switch toKind {
			case "in":
				dstID = sl.InBufID
			case "out":
				dstID = sl.OutBufID
			}
			if srcID == "" || dstID == "" {
				continue
			}
			if sv, ok := stagedBuf[srcID]; ok {
				ln := stagedBufLen[srcID]
				fmt.Fprintf(sb, "%sif (%s) memcpy([%s contents], [%s bytes], %s);\n", ind, sv, resolveBuf(dstID), sv, ln)
			} else if srcID != dstID {
				cntE := layDimObjCExpr(sl.Dim, km, dimExpr)
				fmt.Fprintf(sb, "%s{ int64_t _nc = %s; if (_nc > 0) memcpy([%s contents], [%s contents], (size_t)_nc * %du); }\n",
					ind, cntE, resolveBuf(dstID), resolveBuf(srcID), sl.ElemBytes)
			}
		} else {
			var sVal, dVal, sFlt, dFlt, sEflt, dEflt int
			switch fromKind {
			case "init":
				sVal, sFlt, sEflt = sl.InitValOff, sl.InitFltOff, sl.InitEfltOff
			case "next":
				sVal, sFlt, sEflt = sl.NextValOff, sl.NextFltOff, sl.NextEfltOff
			case "in":
				sVal, sFlt, sEflt = sl.InValOff, sl.InFltOff, sl.InEfltOff
			}
			switch toKind {
			case "in":
				dVal, dFlt, dEflt = sl.InValOff, sl.InFltOff, sl.InEfltOff
			case "out":
				dVal, dFlt, dEflt = sl.OutValOff, sl.OutFltOff, sl.OutEfltOff
			}
			if sl.ValBytes > 0 && sVal >= 0 && dVal >= 0 {
				if sv, ok := stagedHostVal[sVal]; ok {
					fmt.Fprintf(sb, "%smemcpy(_hostPtr + %d, %s, %du);\n", ind, dVal, sv, sl.ValBytes)
				} else if sVal != dVal {
					fmt.Fprintf(sb, "%smemmove(_hostPtr + %d, _hostPtr + %d, %du);\n", ind, dVal, sVal, sl.ValBytes)
				}
			}
			if sFlt >= 0 && dFlt >= 0 {
				fltExpr := fmt.Sprintf("(*(const uint32_t*)(_hostPtr + %d))", sFlt)
				if sf, ok := stagedHostFlt[sFlt]; ok {
					fltExpr = sf
				}
				if extraFltExpr != "" {
					fmt.Fprintf(sb, "%s{ uint32_t _f = %s | %s; *(uint32_t*)(_hostPtr + %d) = _f; }\n", ind, fltExpr, extraFltExpr, dFlt)
				} else {
					fmt.Fprintf(sb, "%s{ uint32_t _f = %s; *(uint32_t*)(_hostPtr + %d) = _f; }\n", ind, fltExpr, dFlt)
				}
				if addFlt {
					fmt.Fprintf(sb, "%s%s |= %s;\n", ind, fltAccumVar, fltExpr)
				}
			}
			if sl.EfltBytes > 0 && sEflt >= 0 && dEflt >= 0 {
				if se, ok := stagedHostEflt[sEflt]; ok {
					fmt.Fprintf(sb, "%smemcpy(_hostPtr + %d, %s, %du);\n", ind, dEflt, se, sl.EfltBytes)
				} else if sEflt != dEflt {
					fmt.Fprintf(sb, "%smemmove(_hostPtr + %d, _hostPtr + %d, %du);\n", ind, dEflt, sEflt, sl.EfltBytes)
				}
				if extraFltExpr != "" {
					fmt.Fprintf(sb, "%s*(uint32_t*)(_hostPtr + %d) |= %s;\n", ind, dEflt, extraFltExpr)
				}
			}
		}
	}
}

func emitWebKrylovObjC(
	sb *strings.Builder,
	km *swiftKernelMetalPlan,
	st swiftStageDispatch,
	uid int,
	psoIdxByName map[string]int,
	resolveBuf func(bid string) string,
	ensureBuf func(bid, ind string, scope map[string]bool),
	ensured map[string]bool,
	dimExpr func(dp string) string,
	nExpr string,
	indent string,
	dispSeq *int,
) error {
	cloneEnsured := func(m map[string]bool) map[string]bool {
		c := make(map[string]bool, len(m))
		for k, v := range m {
			c[k] = v
		}
		return c
	}
	isF32 := 0
	if st.KrylovIsF32 {
		isF32 = 1
	}
	requiredPSOs := []string{
		metalKrylovScaleScanName,
		metalKrylovScaleP2Name,
		metalKrylovInitName,
		metalKrylovReduceP2Name,
		metalKrylovFinalizeName,
	}
	if !st.KrylovIsBiCGSTAB {
		requiredPSOs = append(requiredPSOs,
			metalKrylovPcgR0Name,
			metalKrylovPcgZName,
			metalKrylovPcgPapName,
			metalKrylovPcgXRName,
			metalKrylovPcgPName,
		)
	} else {
		requiredPSOs = append(requiredPSOs,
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
	for _, name := range requiredPSOs {
		if _, ok := psoIdxByName[name]; !ok {
			return fmt.Errorf("web target: missing Krylov Metal PSO %q", name)
		}
	}
	pso := func(name string) string {
		return fmt.Sprintf("LAM_PSO(%d)", psoIdxByName[name])
	}
	rhsBuf := resolveBuf(st.BufIDs[0])
	x0Buf := resolveBuf(st.BufIDs[1])
	opInBuf := resolveBuf(st.BufIDs[2])
	opOutBuf := resolveBuf(st.BufIDs[3])
	preInBuf := resolveBuf(st.BufIDs[4])
	preOutBuf := resolveBuf(st.BufIDs[5])
	outBuf := resolveBuf(st.OutBufIDs[0])

	emit := func(ind string, format string, args ...any) {
		sb.WriteString(ind)
		fmt.Fprintf(sb, format, args...)
		sb.WriteByte('\n')
	}
	emitOp := func(ind string) error {
		return emitWebObjCDispatchList(sb, km, st.OpDispatches, psoIdxByName, resolveBuf, ensureBuf, cloneEnsured(ensured), dimExpr, ind, dispSeq)
	}
	emitPre := func(ind string) error {
		return emitWebObjCDispatchList(sb, km, st.PreDispatches, psoIdxByName, resolveBuf, ensureBuf, cloneEnsured(ensured), dimExpr, ind, dispSeq)
	}

	p := fmt.Sprintf("_k%d_", uid)
	emit(indent, "{")
	in1 := indent + "    "
	emit(in1, "int64_t %sn64 = %s;", p, nExpr)
	emit(in1, "double %stol = 0.0; memcpy(&%stol, _hostPtr + %d, 8);", p, p, st.TolOff)
	emit(in1, "int32_t %smaxIt = *(const int32_t*)(_hostPtr + %d);", p, st.MaxItOff)
	emit(in1, "uint32_t %sinFlt = (*(const uint32_t*)(_hostPtr + %d)) | (*(const uint32_t*)(_hostPtr + %d));", p, st.TolFltOff, st.MaxItFltOff)
	emit(in1, "if (%sn64 < 0 || %sn64 > 2147483647LL) {", p, p)
	emit(in1+"    ", "*(uint32_t*)[_faultBuf contents] |= (%sinFlt | (1u << 3));", p)
	emit(in1, "} else if (%sn64 == 0) {", p)
	emit(in1+"    ", "if (%sinFlt != 0u) { *(uint32_t*)[_faultBuf contents] |= %sinFlt; }", p, p)
	emit(in1, "} else {")
	in2 := in1 + "    "
	emit(in2, "int32_t %sn = (int32_t)%sn64;", p, p)
	emit(in2, "int32_t %sng = (%sn + 255) / 256; if (%sng > 256) %sng = 256;", p, p, p, p)
	emit(in2, "NSUInteger %svecBytes = (NSUInteger)%sn * 8u;", p, p)
	emit(in2, "id<MTLBuffer> %sbufB = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
	emit(in2, "id<MTLBuffer> %sbufX = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
	emit(in2, "id<MTLBuffer> %sbufR = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
	emit(in2, "id<MTLBuffer> %sbufP = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
	emit(in2, "id<MTLBuffer> %spartBuf = [_dev newBufferWithLength:4096u options:MTLResourceStorageModePrivate];", p)
	emit(in2, "id<MTLBuffer> %sctrlBuf = [_dev newBufferWithLength:sizeof(lam_krylov_ctrl_t) options:MTLResourceStorageModeShared];", p)
	if !st.KrylovIsBiCGSTAB {
		emit(in2, "id<MTLBuffer> %sbufZ = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufAp = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "if (!%sbufB || !%sbufX || !%sbufR || !%sbufP || !%sbufZ || !%sbufAp || !%spartBuf || !%sctrlBuf) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }",
			p, p, p, p, p, p, p, p)
	} else {
		emit(in2, "id<MTLBuffer> %sbufRHat = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufV = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufS = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufPHat = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufSHat = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufT = [_dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "if (!%sbufB || !%sbufX || !%sbufR || !%sbufP || !%sbufRHat || !%sbufV || !%sbufS || !%sbufPHat || !%sbufSHat || !%sbufT || !%spartBuf || !%sctrlBuf) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }",
			p, p, p, p, p, p, p, p, p, p, p, p)
	}
	emit(in2, "lam_krylov_ctrl_t* %sctrl = (lam_krylov_ctrl_t*)[%sctrlBuf contents];", p, p)
	emit(in2, "memset(%sctrl, 0, sizeof(lam_krylov_ctrl_t));", p)

	// Step 1: Exponent scale scan + power-of-2 scaled Init + normB2 reduction (all in ONE command buffer)
	emit(in2, "{")
	in2b := in2 + "    "
	emit(in2b, "LAM_ENSURE_ENC();")
	emit(in2b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
	emit(in2b, "[_enc setComputePipelineState:%s];", pso(metalKrylovScaleScanName))
	emit(in2b, "[_enc setBuffer:%s offset:0 atIndex:0];", rhsBuf)
	emit(in2b, "[_enc setBuffer:%s offset:0 atIndex:1];", x0Buf)
	emit(in2b, "[_enc setBuffer:%spartBuf offset:0 atIndex:2];", p)
	emit(in2b, "[_enc setBuffer:%sctrlBuf offset:0 atIndex:3];", p)
	emit(in2b, "[_enc setBuffer:_faultBuf offset:0 atIndex:4];")
	emit(in2b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:5];")
	emit(in2b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
	emit(in2b, "[_enc setComputePipelineState:%s];", pso(metalKrylovScaleP2Name))
	emit(in2b, "[_enc setBuffer:%spartBuf offset:0 atIndex:0];", p)
	emit(in2b, "[_enc setBuffer:%sctrlBuf offset:0 atIndex:1];", p)
	emit(in2b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:2];")
	emit(in2b, "[_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];")
	emit(in2b, "[_enc setComputePipelineState:%s];", pso(metalKrylovInitName))
	emit(in2b, "[_enc setBuffer:%s offset:0 atIndex:0];", rhsBuf)
	emit(in2b, "[_enc setBuffer:%s offset:0 atIndex:1];", x0Buf)
	emit(in2b, "[_enc setBuffer:%sbufB offset:0 atIndex:2];", p)
	emit(in2b, "[_enc setBuffer:%sbufX offset:0 atIndex:3];", p)
	emit(in2b, "[_enc setBuffer:%s offset:0 atIndex:4];", opInBuf)
	emit(in2b, "[_enc setBuffer:%spartBuf offset:0 atIndex:5];", p)
	emit(in2b, "[_enc setBuffer:%sctrlBuf offset:0 atIndex:6];", p)
	emit(in2b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:7];")
	emit(in2b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
	emit(in2b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 0u);",
		pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
	emit(in2b, "LAM_FLUSH_GPU();")
	emit(in2, "}")

	emit(in2, "*(uint32_t*)[_faultBuf contents] |= %sinFlt;", p)
	emit(in2, "int %sbadIn = (%sinFlt != 0u || (%sctrl->flags & 1u) != 0u) ? 1 : 0;", p, p, p)
	emit(in2, "if (!%sbadIn && (!isfinite(%stol) || %stol < 0.0 || %smaxIt < 0)) { *(uint32_t*)[_faultBuf contents] |= (1u << 4); %sbadIn = 1; }",
		p, p, p, p, p)

	emit(in2, "if (!%sbadIn) {", p)
	in3 := in2 + "    "
	emit(in3, "double %snormBKb = sqrt(lam_k_bits_to_f64(%sctrl->s0));", p, p)
	emit(in3, "double %sdenomScaled = (%snormBKb > 0.0) ? ldexp(%snormBKb, %sctrl->k_sys - %sctrl->k_b) : ldexp(1.0, %sctrl->k_sys);",
		p, p, p, p, p, p)
	emit(in3, "double %stolAbs = %stol * %sdenomScaled;", p, p, p)
	emit(in3, "int %sconv = 0;", p)
	emit(in3, "uint32_t %ssavedFlt = *(uint32_t*)[_faultBuf contents];", p)
	emit(in3, "*(uint32_t*)[_faultBuf contents] = 0u;")

	if !st.KrylovIsBiCGSTAB {
		if err := emitOp(in3); err != nil {
			return err
		}
		emit(in3, "{")
		in3b := in3 + "    "
		emit(in3b, "LAM_ENSURE_ENC();")
		emit(in3b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in3b, "[_enc setComputePipelineState:%s];", pso(metalKrylovPcgR0Name))
		emit(in3b, "[_enc setBuffer:%sbufB offset:0 atIndex:0];", p)
		emit(in3b, "[_enc setBuffer:%s offset:0 atIndex:1];", opOutBuf)
		emit(in3b, "[_enc setBuffer:%sbufR offset:0 atIndex:2];", p)
		emit(in3b, "[_enc setBuffer:%s offset:0 atIndex:3];", preInBuf)
		emit(in3b, "[_enc setBuffer:%spartBuf offset:0 atIndex:4];", p)
		emit(in3b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:5];")
		emit(in3b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in3b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 0u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in3b, "LAM_FLUSH_GPU();")
		emit(in3, "}")
		emit(in3, "if (*(uint32_t*)[_faultBuf contents] != 0u) { %sbadIn = 1; %sconv = 1; } else {", p, p)
		in4 := in3 + "    "
		emit(in4, "double _nr2 = lam_k_bits_to_f64(%sctrl->s0);", p)
		emit(in4, "if (!isfinite(_nr2)) { *(uint32_t*)[_faultBuf contents] |= (1u << 2); %sbadIn = 1; }", p)
		emit(in4, "else if (sqrt(_nr2) <= %stolAbs) { %sconv = 1; }", p, p)
		emit(in4, "else if (%smaxIt > 0) {", p)
		in5 := in4 + "    "
		if err := emitPre(in5); err != nil {
			return err
		}
		emit(in5, "{")
		in5b := in5 + "    "
		emit(in5b, "LAM_ENSURE_ENC();")
		emit(in5b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in5b, "[_enc setComputePipelineState:%s];", pso(metalKrylovPcgZName))
		emit(in5b, "[_enc setBuffer:%sbufR offset:0 atIndex:0];", p)
		emit(in5b, "[_enc setBuffer:%s offset:0 atIndex:1];", preOutBuf)
		emit(in5b, "[_enc setBuffer:%sbufZ offset:0 atIndex:2];", p)
		emit(in5b, "[_enc setBuffer:%sbufP offset:0 atIndex:3];", p)
		emit(in5b, "[_enc setBuffer:%s offset:0 atIndex:4];", opInBuf)
		emit(in5b, "[_enc setBuffer:%spartBuf offset:0 atIndex:5];", p)
		emit(in5b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:6];")
		emit(in5b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in5b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 2u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in5b, "LAM_FLUSH_GPU();")
		emit(in5, "}")
		emit(in5, "if (%sctrl->status == 1u) { %sbadIn = 1; %sconv = 1; }", p, p, p)
		emit(in5, "else if (%sctrl->status == 2u) { *(uint32_t*)[_faultBuf contents] |= (1u << 4); %sbadIn = 1; }", p, p)
		emit(in5, "else {")
		in6 := in5 + "    "
		emit(in6, "for (int32_t %siter = 0; %siter < %smaxIt; %siter++) {", p, p, p, p)
		in7 := in6 + "    "
		if err := emitOp(in7); err != nil {
			return err
		}
		emit(in7, "{")
		in7b := in7 + "    "
		emit(in7b, "LAM_ENSURE_ENC();")
		emit(in7b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovPcgPapName))
		emit(in7b, "[_enc setBuffer:%sbufP offset:0 atIndex:0];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:1];", opOutBuf)
		emit(in7b, "[_enc setBuffer:%sbufAp offset:0 atIndex:2];", p)
		emit(in7b, "[_enc setBuffer:%spartBuf offset:0 atIndex:3];", p)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:4];")
		emit(in7b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 3u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovPcgXRName))
		emit(in7b, "[_enc setBuffer:%sbufX offset:0 atIndex:0];", p)
		emit(in7b, "[_enc setBuffer:%sbufR offset:0 atIndex:1];", p)
		emit(in7b, "[_enc setBuffer:%sbufP offset:0 atIndex:2];", p)
		emit(in7b, "[_enc setBuffer:%sbufAp offset:0 atIndex:3];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:4];", preInBuf)
		emit(in7b, "[_enc setBuffer:%spartBuf offset:0 atIndex:5];", p)
		emit(in7b, "[_enc setBuffer:%sctrlBuf offset:0 atIndex:6];", p)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:7];")
		emit(in7b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 0u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7b, "LAM_FLUSH_GPU();")
		emit(in7, "}")
		emit(in7, "if (%sctrl->status == 1u) { %sbadIn = 1; %sconv = 1; break; }", p, p, p)
		emit(in7, "if (%sctrl->status == 2u) { *(uint32_t*)[_faultBuf contents] |= (1u << 4); %sbadIn = 1; break; }", p, p)
		emit(in7, "double _nr = lam_k_bits_to_f64(%sctrl->s0);", p)
		emit(in7, "if (!isfinite(_nr)) { *(uint32_t*)[_faultBuf contents] |= (1u << 2); %sbadIn = 1; break; }", p)
		emit(in7, "if (sqrt(_nr) <= %stolAbs) { %sconv = 1; break; }", p, p)
		emit(in7, "if (%siter + 1 >= %smaxIt) { break; }", p, p)

		if err := emitPre(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7b, "LAM_ENSURE_ENC();")
		emit(in7b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 1u };", p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovPcgZName))
		emit(in7b, "[_enc setBuffer:%sbufR offset:0 atIndex:0];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:1];", preOutBuf)
		emit(in7b, "[_enc setBuffer:%sbufZ offset:0 atIndex:2];", p)
		emit(in7b, "[_enc setBuffer:%sbufP offset:0 atIndex:3];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:4];", opInBuf)
		emit(in7b, "[_enc setBuffer:%spartBuf offset:0 atIndex:5];", p)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:6];")
		emit(in7b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 4u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovPcgPName))
		emit(in7b, "[_enc setBuffer:%sbufZ offset:0 atIndex:0];", p)
		emit(in7b, "[_enc setBuffer:%sbufP offset:0 atIndex:1];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:2];", opInBuf)
		emit(in7b, "[_enc setBuffer:%sctrlBuf offset:0 atIndex:3];", p)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:4];")
		emit(in7b, "lam_k_disp_1d(_enc, %s, %sn);", pso(metalKrylovPcgPName), p)
		emit(in7b, "LAM_FLUSH_GPU();")
		emit(in7, "}")
		emit(in7, "if (%sctrl->status == 1u) { %sbadIn = 1; %sconv = 1; break; }", p, p, p)
		emit(in7, "if (%sctrl->status == 2u) { *(uint32_t*)[_faultBuf contents] |= (1u << 4); %sbadIn = 1; break; }", p, p)
		emit(in6, "}")
		emit(in5, "}")
		emit(in4, "}")
		emit(in3, "}")
	} else {
		if err := emitOp(in3); err != nil {
			return err
		}
		emit(in3, "{")
		in3b := in3 + "    "
		emit(in3b, "LAM_ENSURE_ENC();")
		emit(in3b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in3b, "[_enc setComputePipelineState:%s];", pso(metalKrylovBicgR0Name))
		emit(in3b, "[_enc setBuffer:%sbufB offset:0 atIndex:0];", p)
		emit(in3b, "[_enc setBuffer:%s offset:0 atIndex:1];", opOutBuf)
		emit(in3b, "[_enc setBuffer:%sbufR offset:0 atIndex:2];", p)
		emit(in3b, "[_enc setBuffer:%sbufRHat offset:0 atIndex:3];", p)
		emit(in3b, "[_enc setBuffer:%sbufP offset:0 atIndex:4];", p)
		emit(in3b, "[_enc setBuffer:%s offset:0 atIndex:5];", preInBuf)
		emit(in3b, "[_enc setBuffer:%spartBuf offset:0 atIndex:6];", p)
		emit(in3b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:7];")
		emit(in3b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in3b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 7u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in3b, "LAM_FLUSH_GPU();")
		emit(in3, "}")
		emit(in3, "if (*(uint32_t*)[_faultBuf contents] != 0u) { %sbadIn = 1; %sconv = 1; } else {", p, p)
		in4 := in3 + "    "
		emit(in4, "double _nr2 = lam_k_bits_to_f64(%sctrl->s0);", p)
		emit(in4, "if (!isfinite(_nr2)) { *(uint32_t*)[_faultBuf contents] |= (1u << 2); %sbadIn = 1; }", p)
		emit(in4, "else if (sqrt(_nr2) <= %stolAbs) { %sconv = 1; }", p, p)
		emit(in4, "else if (%smaxIt > 0) {", p)
		in5 := in4 + "    "
		emit(in5, "if (_nr2 == 0.0) { *(uint32_t*)[_faultBuf contents] |= (1u << 4); %sbadIn = 1; } else {", p)
		in6 := in5 + "    "
		emit(in6, "for (int32_t %siter = 0; %siter < %smaxIt; %siter++) {", p, p, p, p)
		in7 := in6 + "    "
		in7b := in7 + "    "
		emit(in7, "if (%siter > 0) {", p)
		emit(in7b, "LAM_ENSURE_ENC();")
		emit(in7b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovBicgPName))
		emit(in7b, "[_enc setBuffer:%sbufR offset:0 atIndex:0];", p)
		emit(in7b, "[_enc setBuffer:%sbufP offset:0 atIndex:1];", p)
		emit(in7b, "[_enc setBuffer:%sbufV offset:0 atIndex:2];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:3];", preInBuf)
		emit(in7b, "[_enc setBuffer:%sctrlBuf offset:0 atIndex:4];", p)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:5];")
		emit(in7b, "lam_k_disp_1d(_enc, %s, %sn);", pso(metalKrylovBicgPName), p)
		emit(in7, "}")
		if err := emitPre(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7b, "LAM_ENSURE_ENC();")
		emit(in7b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovBicgCopyName))
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:0];", preOutBuf)
		emit(in7b, "[_enc setBuffer:%sbufPHat offset:0 atIndex:1];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:2];", opInBuf)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:3];")
		emit(in7b, "lam_k_disp_1d(_enc, %s, %sn);", pso(metalKrylovBicgCopyName), p)
		emit(in7b, "LAM_FLUSH_GPU();")
		emit(in7, "}")
		emit(in7, "if (*(uint32_t*)[_faultBuf contents] != 0u) { %sbadIn = 1; %sconv = 1; break; }", p, p)

		if err := emitOp(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7b, "LAM_ENSURE_ENC();")
		emit(in7b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovBicgRhvName))
		emit(in7b, "[_enc setBuffer:%sbufRHat offset:0 atIndex:0];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:1];", opOutBuf)
		emit(in7b, "[_enc setBuffer:%sbufV offset:0 atIndex:2];", p)
		emit(in7b, "[_enc setBuffer:%spartBuf offset:0 atIndex:3];", p)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:4];")
		emit(in7b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 5u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovBicgSName))
		emit(in7b, "[_enc setBuffer:%sbufR offset:0 atIndex:0];", p)
		emit(in7b, "[_enc setBuffer:%sbufV offset:0 atIndex:1];", p)
		emit(in7b, "[_enc setBuffer:%sbufS offset:0 atIndex:2];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:3];", preInBuf)
		emit(in7b, "[_enc setBuffer:%spartBuf offset:0 atIndex:4];", p)
		emit(in7b, "[_enc setBuffer:%sctrlBuf offset:0 atIndex:5];", p)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:6];")
		emit(in7b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 0u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7b, "LAM_FLUSH_GPU();")
		emit(in7, "}")
		emit(in7, "if (%sctrl->status == 1u) { %sbadIn = 1; %sconv = 1; break; }", p, p, p)
		emit(in7, "if (%sctrl->status == 2u) { *(uint32_t*)[_faultBuf contents] |= (1u << 4); %sbadIn = 1; break; }", p, p)
		emit(in7, "double _ns2 = lam_k_bits_to_f64(%sctrl->s0);", p)
		emit(in7, "if (!isfinite(_ns2)) { *(uint32_t*)[_faultBuf contents] |= (1u << 2); %sbadIn = 1; break; }", p)
		emit(in7, "if (sqrt(_ns2) <= %stolAbs) {", p)
		emit(in7b, "LAM_ENSURE_ENC();")
		emit(in7b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovBicgXEarlyName))
		emit(in7b, "[_enc setBuffer:%sbufX offset:0 atIndex:0];", p)
		emit(in7b, "[_enc setBuffer:%sbufPHat offset:0 atIndex:1];", p)
		emit(in7b, "[_enc setBuffer:%sctrlBuf offset:0 atIndex:2];", p)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:3];")
		emit(in7b, "lam_k_disp_1d(_enc, %s, %sn);", pso(metalKrylovBicgXEarlyName), p)
		emit(in7b, "%sconv = 1; break;", p)
		emit(in7, "}")

		if err := emitPre(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7b, "LAM_ENSURE_ENC();")
		emit(in7b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovBicgCopyName))
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:0];", preOutBuf)
		emit(in7b, "[_enc setBuffer:%sbufSHat offset:0 atIndex:1];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:2];", opInBuf)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:3];")
		emit(in7b, "lam_k_disp_1d(_enc, %s, %sn);", pso(metalKrylovBicgCopyName), p)
		emit(in7b, "LAM_FLUSH_GPU();")
		emit(in7, "}")
		emit(in7, "if (*(uint32_t*)[_faultBuf contents] != 0u) { %sbadIn = 1; %sconv = 1; break; }", p, p)

		if err := emitOp(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7b, "LAM_ENSURE_ENC();")
		emit(in7b, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovBicgTName))
		emit(in7b, "[_enc setBuffer:%sbufS offset:0 atIndex:0];", p)
		emit(in7b, "[_enc setBuffer:%s offset:0 atIndex:1];", opOutBuf)
		emit(in7b, "[_enc setBuffer:%sbufT offset:0 atIndex:2];", p)
		emit(in7b, "[_enc setBuffer:%spartBuf offset:0 atIndex:3];", p)
		emit(in7b, "[_enc setBuffer:%spartBuf offset:2048 atIndex:4];", p)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:5];")
		emit(in7b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 6u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7b, "[_enc setComputePipelineState:%s];", pso(metalKrylovBicgXRName))
		emit(in7b, "[_enc setBuffer:%sbufX offset:0 atIndex:0];", p)
		emit(in7b, "[_enc setBuffer:%sbufR offset:0 atIndex:1];", p)
		emit(in7b, "[_enc setBuffer:%sbufRHat offset:0 atIndex:2];", p)
		emit(in7b, "[_enc setBuffer:%sbufS offset:0 atIndex:3];", p)
		emit(in7b, "[_enc setBuffer:%sbufT offset:0 atIndex:4];", p)
		emit(in7b, "[_enc setBuffer:%sbufPHat offset:0 atIndex:5];", p)
		emit(in7b, "[_enc setBuffer:%sbufSHat offset:0 atIndex:6];", p)
		emit(in7b, "[_enc setBuffer:%spartBuf offset:0 atIndex:7];", p)
		emit(in7b, "[_enc setBuffer:%spartBuf offset:2048 atIndex:8];", p)
		emit(in7b, "[_enc setBuffer:%sctrlBuf offset:0 atIndex:9];", p)
		emit(in7b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:10];")
		emit(in7b, "[_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7b, "lam_k_disp_p2(_enc, %s, %spartBuf, %sctrlBuf, _faultBuf, %sn, %sng, %du, 8u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7b, "LAM_FLUSH_GPU();")
		emit(in7, "}")
		emit(in7, "if (%sctrl->status == 1u) { %sbadIn = 1; %sconv = 1; break; }", p, p, p)
		emit(in7, "if (%sctrl->status == 2u) { *(uint32_t*)[_faultBuf contents] |= (1u << 4); %sbadIn = 1; break; }", p, p)
		emit(in7, "double _nr = lam_k_bits_to_f64(%sctrl->s0);", p)
		emit(in7, "if (!isfinite(_nr)) { *(uint32_t*)[_faultBuf contents] |= (1u << 2); %sbadIn = 1; break; }", p)
		emit(in7, "if (sqrt(_nr) <= %stolAbs) { %sconv = 1; break; }", p, p)
		emit(in7, "if (%siter + 1 >= %smaxIt) { break; }", p, p)
		emit(in7, "if (%sctrl->flags == 2u) { *(uint32_t*)[_faultBuf contents] |= (1u << 4); %sbadIn = 1; break; }", p, p)
		emit(in6, "}")
		emit(in5, "}")
		emit(in4, "}")
		emit(in3, "}")
	}

	emit(in3, "LAM_FLUSH_GPU();")
	emit(in3, "*(uint32_t*)[_faultBuf contents] |= %ssavedFlt;", p)
	emit(in3, "if (!%sconv) { *(uint32_t*)[_faultBuf contents] |= (1u << 4); }", p)
	emit(in2, "}")

	// Finalize: unscale x by 2^(-k_sys) (or write 0 if badIn) from GPU df64 to outBuf (stays pipelined in _cb/_enc!)
	emit(in2, "{")
	emit(in2b, "LAM_ENSURE_ENC();")
	emit(in2b, "lam_krylov_params_t _pr = { %sn, %sng, %du, (uint32_t)(%sbadIn ? 1u : 0u) };", p, p, isF32, p)
	emit(in2b, "[_enc setComputePipelineState:%s];", pso(metalKrylovFinalizeName))
	emit(in2b, "[_enc setBuffer:%sbufX offset:0 atIndex:0];", p)
	emit(in2b, "[_enc setBuffer:%s offset:0 atIndex:1];", outBuf)
	emit(in2b, "[_enc setBuffer:%sctrlBuf offset:0 atIndex:2];", p)
	emit(in2b, "[_enc setBuffer:_faultBuf offset:0 atIndex:3];")
	emit(in2b, "[_enc setBytes:&_pr length:sizeof(_pr) atIndex:4];")
	emit(in2b, "lam_k_disp_1d(_enc, %s, %sn);", pso(metalKrylovFinalizeName), p)
	emit(in2, "}")
	emit(in1, "}")
	emit(indent, "}")
	return nil
}

func emitWebEncodeBodyForKM(
	sb *strings.Builder,
	km *swiftKernelMetalPlan,
	psoIdxByName map[string]int,
	dimPrefix string,
	bindInputs func(sb *strings.Builder, bufMap map[string]string),
	bindOutputs func(sb *strings.Builder, bufMap map[string]string),
	indent string,
) error {
	plan := km.Plan
	// Map DimParams -> dimExpr
	dimIdx := map[string]int{}
	for i, dp := range plan.DimParams {
		dimIdx[dp] = i
	}
	dimExpr := func(dp string) string {
		return fmt.Sprintf("%s[%d]", dimPrefix, dimIdx[dp])
	}

	// Ensure hostBuf has enough bytes & write dims + input vals
	hostBytes := alignUpInt(maxInt(16, km.HostStructBytes), 16)
	fmt.Fprintf(sb, "%sid<MTLBuffer> _hostBuf = (__bridge id<MTLBuffer>)host_mtl_buf;\n", indent)
	fmt.Fprintf(sb, "%sNSUInteger _hostOff = (NSUInteger)host_offset;\n", indent)
	fmt.Fprintf(sb, "%sif (!_hostBuf) {\n", indent)
	fmt.Fprintf(sb, "%s    _hostBuf = _lam_scratch_default_host(_scratch, %du);\n", indent, hostBytes)
	fmt.Fprintf(sb, "%s    _hostOff = 0u;\n", indent)
	fmt.Fprintf(sb, "%s    if (!_hostBuf) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", indent)
	fmt.Fprintf(sb, "%s}\n", indent)
	fmt.Fprintf(sb, "%suint8_t* _hostPtr = (uint8_t*)[_hostBuf contents] + _hostOff;\n", indent)
	fmt.Fprintf(sb, "%smemset(_hostPtr, 0, %du);\n", indent, hostBytes)
	for i, dp := range plan.DimParams {
		if off, ok := km.DimOffsets[dp]; ok {
			fmt.Fprintf(sb, "%s*(int32_t*)(_hostPtr + %d) = %s[%d];\n", indent, off, dimPrefix, i)
		}
	}

	bufVarByID := map[string]string{}
	bindInputs(sb, bufVarByID)
	bindOutputs(sb, bufVarByID)

	// Map scratch buffers to pooled slots (storageModePrivate when !km.HasHostSync, storageModeShared when km.HasHostSync)
	scrSlotByID := map[string]int{}
	scrMetaByID := map[string]swiftScratchBuf{}
	for si, sc := range km.ScratchBufs {
		scrSlotByID[sc.ID] = si
		scrMetaByID[sc.ID] = sc
		varNm := fmt.Sprintf("_scr_%d", si)
		bufVarByID[sc.ID] = varNm
		fmt.Fprintf(sb, "%sid<MTLBuffer> %s = nil;\n", indent, varNm)
	}
	useSharedScratch := 0
	if km.HasHostSync {
		useSharedScratch = 1
	}

	resolveBuf := func(bid string) string {
		if v, ok := bufVarByID[bid]; ok {
			return v
		}
		return "nil"
	}
	ensured := map[string]bool{}
	ensureBuf := func(bid, ind string, scope map[string]bool) {
		si, isScr := scrSlotByID[bid]
		if !isScr || scope[bid] {
			return
		}
		scope[bid] = true
		sc := scrMetaByID[bid]
		cntE := layDimObjCExpr(sc.Dim, km, dimExpr)
		fmt.Fprintf(sb, "%sif (!%s) {\n", ind, bufVarByID[bid])
		fmt.Fprintf(sb, "%s    int64_t _cnt = %s; if (_cnt < 1) _cnt = 1;\n", ind, cntE)
		fmt.Fprintf(sb, "%s    %s = _lam_scratch_slot(_scratch, %d, (NSUInteger)_cnt * %du, %d);\n", ind, bufVarByID[bid], si, sc.ElemBytes, useSharedScratch)
		fmt.Fprintf(sb, "%s    if (!%s) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", ind, bufVarByID[bid])
		fmt.Fprintf(sb, "%s}\n", ind)
	}

	dispSeq := 0
	return emitWebObjCDispatchList(sb, km, km.Dispatches, psoIdxByName, resolveBuf, ensureBuf, ensured, dimExpr, indent, &dispSeq)
}

func emitWebRegistryObjC(bundleName, manifestJSON string, mb *swiftMetalModuleBuilder, entries []*webKernelEntry) (string, error) {
	var sb strings.Builder
	sb.WriteString("// Generated by Laminate (`lam compile -target web`) — DO NOT EDIT.\n")
	sb.WriteString("#import <Foundation/Foundation.h>\n")
	sb.WriteString("#import <Metal/Metal.h>\n")
	sb.WriteString("#include <math.h>\n")
	sb.WriteString("#include <stdlib.h>\n")
	sb.WriteString("#include <string.h>\n")
	sb.WriteString("#include \"lam_bundle_abi.h\"\n\n")

	// External C99 entrypoints (compiled in separate c_k<idx>.c TUs)
	for _, ent := range entries {
		fmt.Fprintf(&sb, "extern int32_t lam_web_call_c_%d(const int32_t*, const void* const*, const void* const*, void* const*, void* const*, uint32_t*);\n", ent.Index)
	}
	sb.WriteString("\n")

	emitCByteArrayString(&sb, "kLamManifestJSON", manifestJSON)
	sb.WriteString("\nstatic const int32_t kLamOffTable[] = {")
	if len(mb.offTableWords) == 0 {
		sb.WriteString("0")
	} else {
		for i, w := range mb.offTableWords {
			if i%16 == 0 {
				sb.WriteString("\n    ")
			}
			fmt.Fprintf(&sb, "%d,", w)
		}
		sb.WriteString("\n")
	}
	sb.WriteString("};\n\n")

	sb.WriteString(webObjCRuntimePreamble)
	sb.WriteString(objcMetalKrylovHelpers)
	sb.WriteString("\n")

	// Per-kernel primal Metal encode functions
	for _, ent := range entries {
		fmt.Fprintf(&sb, "static int32_t _lam_encode_primal_%d(\n", ent.Index)
		sb.WriteString("    id<MTLDevice> _dev, id<MTLCommandQueue> _queue,\n")
		sb.WriteString("    void** cb_io, void** enc_io,\n")
		sb.WriteString("    void* host_mtl_buf, size_t host_offset,\n")
		sb.WriteString("    id<MTLBuffer> _faultBuf, LamWebScratch* _scratch, const void* const* _psos,\n")
		sb.WriteString("    const int32_t* dims,\n")
		sb.WriteString("    const void* const* in_bufs, const void* const* in_vals,\n")
		sb.WriteString("    void* const* out_bufs, void* const* out_vals\n")
		sb.WriteString(") {\n")
		sb.WriteString("    (void)_dev; (void)_queue; (void)cb_io; (void)enc_io; (void)dims; (void)in_bufs; (void)in_vals; (void)out_bufs; (void)out_vals;\n")
		sb.WriteString("    int32_t _err = LAM_WEB_OK;\n")
		sb.WriteString("    id<MTLCommandBuffer> _cb = (cb_io && *cb_io) ? (__bridge_transfer id<MTLCommandBuffer>)*cb_io : nil;\n")
		sb.WriteString("    id<MTLComputeCommandEncoder> _enc = (enc_io && *enc_io) ? (__bridge_transfer id<MTLComputeCommandEncoder>)*enc_io : nil;\n")
		sb.WriteString("    if (cb_io) *cb_io = NULL; if (enc_io) *enc_io = NULL;\n")
		sb.WriteString("    {\n")

		km := ent.PrimalKM
		plan := ent.PrimalPlan
		err := emitWebEncodeBodyForKM(&sb, km, mb.psoIdxByName, "dims",
			func(s *strings.Builder, bm map[string]string) {
				bIdx, vIdx := 0, 0
				for _, in := range plan.Inputs {
					if in.IsBuf {
						v := fmt.Sprintf("_inBuf_%d", bIdx)
						fmt.Fprintf(s, "    id<MTLBuffer> %s = (__bridge id<MTLBuffer>)in_bufs[%d];\n", v, bIdx)
						bm[in.Name] = v
						bIdx++
					} else {
						off := km.ValOffsets[in.Name]
						sz := km.ValBytes[in.Name]
						if sz > 0 && off >= 0 {
							fmt.Fprintf(s, "    memcpy(_hostPtr + %d, in_vals[%d], %du);\n", off, vIdx, sz)
						}
						vIdx++
					}
				}
			},
			func(s *strings.Builder, bm map[string]string) {
				bIdx := 0
				for outIdx, out := range plan.Outputs {
					if out.IsBuf {
						v := fmt.Sprintf("_outBuf_%d", bIdx)
						fmt.Fprintf(s, "    id<MTLBuffer> %s = (__bridge id<MTLBuffer>)out_bufs[%d];\n", v, bIdx)
						for bid, oi := range km.OutBufByID {
							if oi == outIdx {
								bm[bid] = v
							}
						}
						bIdx++
					}
				}
			},
			"    ",
		)
		if err != nil {
			return "", err
		}
		sb.WriteString("    }\n")
		sb.WriteString("    if (_err != LAM_WEB_OK) goto _lam_fail;\n")
		sb.WriteString("    LAM_STORE_CB_ENC();\n")
		sb.WriteString("    return LAM_WEB_OK;\n")
		sb.WriteString("_lam_fail:\n")
		sb.WriteString("    if (_enc) { [_enc endEncoding]; _enc = nil; }\n")
		sb.WriteString("    LAM_STORE_CB_ENC();\n")
		sb.WriteString("    return _err;\n}\n\n")

		// Split-tape @grad fwd / bwd functions
		if ent.HasGrad {
			// Fwd
			fmt.Fprintf(&sb, "static int32_t _lam_encode_fwd_%d(\n", ent.Index)
			sb.WriteString("    id<MTLDevice> _dev, id<MTLCommandQueue> _queue,\n")
			sb.WriteString("    void** cb_io, void** enc_io,\n")
			sb.WriteString("    void* host_mtl_buf, size_t host_offset,\n")
			sb.WriteString("    id<MTLBuffer> _faultBuf, LamWebScratch* _scratch, const void* const* _psos,\n")
			sb.WriteString("    const int32_t* dims,\n")
			sb.WriteString("    const void* const* in_bufs, const void* const* in_vals,\n")
			sb.WriteString("    void* const* out_bufs, void* const* out_vals, void** tape_out\n")
			sb.WriteString(") {\n")
			sb.WriteString("    (void)_dev; (void)_queue; (void)cb_io; (void)enc_io; (void)dims; (void)in_bufs; (void)in_vals; (void)out_bufs; (void)out_vals;\n")
			sb.WriteString("    if (!tape_out) return LAM_WEB_ERR_INVALID_ARG;\n")
			sb.WriteString("    int32_t _err = LAM_WEB_OK;\n")
			sb.WriteString("    LamWebTape* _tape = NULL;\n")
			sb.WriteString("    id<MTLCommandBuffer> _cb = (cb_io && *cb_io) ? (__bridge_transfer id<MTLCommandBuffer>)*cb_io : nil;\n")
			sb.WriteString("    id<MTLComputeCommandEncoder> _enc = (enc_io && *enc_io) ? (__bridge_transfer id<MTLComputeCommandEncoder>)*enc_io : nil;\n")
			sb.WriteString("    if (cb_io) *cb_io = NULL; if (enc_io) *enc_io = NULL;\n")
			sb.WriteString("    {\n")
			fwdBytes := alignUpInt(maxInt(16, ent.FwdKM.HostStructBytes), 16)
			// Allocate a dedicated fwdHostBuf if caller passed NULL so scalar tape leaves are preserved!
			fmt.Fprintf(&sb, "    id<MTLBuffer> _ownedHost = nil;\n")
			fmt.Fprintf(&sb, "    if (!host_mtl_buf) {\n")
			fmt.Fprintf(&sb, "        _ownedHost = [_dev newBufferWithLength:%du options:MTLResourceStorageModeShared];\n", fwdBytes)
			fmt.Fprintf(&sb, "        if (!_ownedHost) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n")
			fmt.Fprintf(&sb, "        host_mtl_buf = (__bridge void*)_ownedHost;\n")
			fmt.Fprintf(&sb, "        host_offset = 0;\n")
			fmt.Fprintf(&sb, "    }\n")

			// Count tape buffers
			nTapeBufs := 0
			for _, tl := range ent.TapeLeaves {
				if tl.IsBuf {
					nTapeBufs++
				}
			}
			fmt.Fprintf(&sb, "    _tape = (LamWebTape*)calloc(1, sizeof(LamWebTape));\n")
			fmt.Fprintf(&sb, "    if (!_tape) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n")
			fmt.Fprintf(&sb, "    _tape->dimCount = %d;\n", len(ent.FwdPlan.DimParams))
			if len(ent.FwdPlan.DimParams) > 0 {
				fmt.Fprintf(&sb, "    _tape->dims = (int32_t*)malloc(sizeof(int32_t) * %du);\n", len(ent.FwdPlan.DimParams))
				fmt.Fprintf(&sb, "    if (!_tape->dims) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n")
				fmt.Fprintf(&sb, "    memcpy(_tape->dims, dims, sizeof(int32_t) * %du);\n", len(ent.FwdPlan.DimParams))
			}
			fmt.Fprintf(&sb, "    _tape->fwdHostBuf = (__bridge_retained void*)((__bridge id<MTLBuffer>)host_mtl_buf);\n")
			fmt.Fprintf(&sb, "    _tape->fwdHostOffset = host_offset;\n")
			fmt.Fprintf(&sb, "    _tape->tapeBufCount = %d;\n", nTapeBufs)
			if nTapeBufs > 0 {
				fmt.Fprintf(&sb, "    _tape->tapeBufs = (void**)calloc(%du, sizeof(void*));\n", nTapeBufs)
				fmt.Fprintf(&sb, "    if (!_tape->tapeBufs) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n")
			}

			fwdDimIdx := map[string]int{}
			for i, dp := range ent.FwdPlan.DimParams {
				fwdDimIdx[dp] = i
			}
			fwdDimExpr := func(dp string) string { return fmt.Sprintf("dims[%d]", fwdDimIdx[dp]) }

			fKM := ent.FwdKM
			fPlan := ent.FwdPlan
			err := emitWebEncodeBodyForKM(&sb, fKM, mb.psoIdxByName, "dims",
				func(s *strings.Builder, bm map[string]string) {
					bIdx, vIdx := 0, 0
					for _, in := range fPlan.Inputs {
						if in.IsBuf {
							v := fmt.Sprintf("_inBuf_%d", bIdx)
							fmt.Fprintf(s, "    id<MTLBuffer> %s = (__bridge id<MTLBuffer>)in_bufs[%d];\n", v, bIdx)
							bm[in.Name] = v
							bIdx++
						} else {
							off := fKM.ValOffsets[in.Name]
							sz := fKM.ValBytes[in.Name]
							if sz > 0 && off >= 0 {
								fmt.Fprintf(s, "    memcpy(_hostPtr + %d, in_vals[%d], %du);\n", off, vIdx, sz)
							}
							vIdx++
						}
					}
				},
				func(s *strings.Builder, bm map[string]string) {
					outBIdx := 0
					tapeBIdx := 0
					for outIdx, out := range fPlan.Outputs {
						if !out.IsBuf {
							continue
						}
						v := fmt.Sprintf("_fwdOutBuf_%d", outIdx)
						if !ent.PackedScalar && outIdx < ent.PrimalOutCnt {
							fmt.Fprintf(s, "    id<MTLBuffer> %s = (__bridge id<MTLBuffer>)out_bufs[%d];\n", v, outBIdx)
							outBIdx++
						} else {
							// Allocate GPU buffer owned by tape
							eSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
							cntE := layDimObjCExpr(out.Dim, fKM, fwdDimExpr)
							fmt.Fprintf(s, "    int64_t _tcnt_%d = %s; if (_tcnt_%d < 1) _tcnt_%d = 1;\n", outIdx, cntE, outIdx, outIdx)
							fmt.Fprintf(s, "    id<MTLBuffer> %s = [_dev newBufferWithLength:(NSUInteger)_tcnt_%d * %du options:MTLResourceStorageModeShared];\n", v, outIdx, eSz)
							fmt.Fprintf(s, "    if (!%s) { _err = LAM_WEB_ERR_ALLOC; goto _lam_fail; }\n", v)
							fmt.Fprintf(s, "    _tape->tapeBufs[%d] = (__bridge_retained void*)%s;\n", tapeBIdx, v)
							tapeBIdx++
						}
						for bid, oi := range fKM.OutBufByID {
							if oi == outIdx {
								bm[bid] = v
							}
						}
					}
				},
				"    ",
			)
			if err != nil {
				return "", err
			}
			sb.WriteString("    }\n")
			sb.WriteString("    if (_err != LAM_WEB_OK) goto _lam_fail;\n")
			sb.WriteString("    *tape_out = _tape;\n")
			sb.WriteString("    LAM_STORE_CB_ENC();\n")
			sb.WriteString("    return LAM_WEB_OK;\n")
			sb.WriteString("_lam_fail:\n")
			sb.WriteString("    if (_enc) { [_enc endEncoding]; _enc = nil; }\n")
			sb.WriteString("    if (_tape) { _lam_destroy_tape(_tape); _tape = NULL; }\n")
			sb.WriteString("    LAM_STORE_CB_ENC();\n")
			sb.WriteString("    return _err;\n}\n\n")

			// Bwd
			fmt.Fprintf(&sb, "static int32_t _lam_encode_bwd_%d(\n", ent.Index)
			sb.WriteString("    id<MTLDevice> _dev, id<MTLCommandQueue> _queue,\n")
			sb.WriteString("    void** cb_io, void** enc_io,\n")
			sb.WriteString("    void* host_mtl_buf, size_t host_offset,\n")
			sb.WriteString("    id<MTLBuffer> _faultBuf, LamWebScratch* _scratch, const void* const* _psos,\n")
			sb.WriteString("    void* tape_ptr,\n")
			sb.WriteString("    const void* const* cot_bufs, const void* const* cot_vals,\n")
			sb.WriteString("    void* const* grad_bufs, void* const* grad_vals\n")
			sb.WriteString(") {\n")
			sb.WriteString("    (void)_dev; (void)_queue; (void)cb_io; (void)enc_io; (void)cot_bufs; (void)cot_vals; (void)grad_bufs; (void)grad_vals;\n")
			sb.WriteString("    if (!tape_ptr) return LAM_WEB_ERR_INVALID_ARG;\n")
			sb.WriteString("    int32_t _err = LAM_WEB_OK;\n")
			sb.WriteString("    LamWebTape* _tape = (LamWebTape*)tape_ptr;\n")
			sb.WriteString("    const int32_t* _tdims = _tape->dims;\n")
			sb.WriteString("    (void)_tdims;\n")
			sb.WriteString("    id<MTLCommandBuffer> _cb = (cb_io && *cb_io) ? (__bridge_transfer id<MTLCommandBuffer>)*cb_io : nil;\n")
			sb.WriteString("    id<MTLComputeCommandEncoder> _enc = (enc_io && *enc_io) ? (__bridge_transfer id<MTLComputeCommandEncoder>)*enc_io : nil;\n")
			sb.WriteString("    if (cb_io) *cb_io = NULL; if (enc_io) *enc_io = NULL;\n")
			sb.WriteString("    {\n")

			// Map bwd dim index -> fwd tape dim index
			fwdDimMap := map[string]int{}
			for i, dp := range ent.FwdPlan.DimParams {
				fwdDimMap[dp] = i
			}
			bKM := ent.BwdKM
			bPlan := ent.BwdPlan
			fmt.Fprintf(&sb, "    int32_t _bdims[%d];\n", maxInt(1, len(bPlan.DimParams)))
			for i, dp := range bPlan.DimParams {
				if fi, ok := fwdDimMap[dp]; ok {
					fmt.Fprintf(&sb, "    _bdims[%d] = _tdims[%d];\n", i, fi)
				} else {
					fmt.Fprintf(&sb, "    _bdims[%d] = 0;\n", i)
				}
			}

			// Check if we have scalar tape leaves that need GPU blit from tape->fwdHostBuf into _hostBuf
			hasScalarTape := false
			for _, tl := range ent.TapeLeaves {
				if !tl.IsBuf && tl.ByteSize > 0 {
					hasScalarTape = true
					break
				}
			}

			err = emitWebEncodeBodyForKM(&sb, bKM, mb.psoIdxByName, "_bdims",
				func(s *strings.Builder, bm map[string]string) {
					// First bind tape buffer leaves and cotangent inputs
					tapeBIdx := 0
					cotBIdx, cotVIdx := 0, 0
					for ii, in := range bPlan.Inputs {
						if ii < len(ent.TapeLeaves) {
							tl := ent.TapeLeaves[ii]
							if tl.IsBuf {
								v := fmt.Sprintf("_tapeInBuf_%d", ii)
								fmt.Fprintf(s, "    id<MTLBuffer> %s = (__bridge id<MTLBuffer>)_tape->tapeBufs[%d];\n", v, tapeBIdx)
								bm[in.Name] = v
								tapeBIdx++
							}
						} else {
							if in.IsBuf {
								v := fmt.Sprintf("_cotBuf_%d", cotBIdx)
								fmt.Fprintf(s, "    id<MTLBuffer> %s = (__bridge id<MTLBuffer>)cot_bufs[%d];\n", v, cotBIdx)
								bm[in.Name] = v
								cotBIdx++
							} else {
								off := bKM.ValOffsets[in.Name]
								sz := bKM.ValBytes[in.Name]
								if sz > 0 && off >= 0 {
									fmt.Fprintf(s, "    memcpy(_hostPtr + %d, cot_vals[%d], %du);\n", off, cotVIdx, sz)
								}
								cotVIdx++
							}
						}
					}
					if hasScalarTape {
						// Copy scalar tape leaves from _tape->fwdHostBuf using MTLBlitCommandEncoder so it is safe even in the same CB!
						s.WriteString("    {\n")
						s.WriteString("        if (_enc) { [_enc endEncoding]; _enc = nil; }\n")
						s.WriteString("        if (!_cb) { _cb = [_queue commandBuffer]; }\n")
						s.WriteString("        id<MTLBlitCommandEncoder> _blit = [_cb blitCommandEncoder];\n")
						s.WriteString("        id<MTLBuffer> _fwdHB = (__bridge id<MTLBuffer>)_tape->fwdHostBuf;\n")
						for _, tl := range ent.TapeLeaves {
							if !tl.IsBuf && tl.ByteSize > 0 {
								fmt.Fprintf(s, "        [_blit copyFromBuffer:_fwdHB sourceOffset:_tape->fwdHostOffset + %du toBuffer:_hostBuf destinationOffset:_hostOff + %du size:%du];\n",
									tl.FwdOff, tl.BwdOff, tl.ByteSize)
							}
						}
						s.WriteString("        [_blit endEncoding];\n")
						s.WriteString("    }\n")
					}
				},
				func(s *strings.Builder, bm map[string]string) {
					gBIdx := 0
					for outIdx, out := range bPlan.Outputs {
						if out.IsBuf {
							v := fmt.Sprintf("_gradBuf_%d", gBIdx)
							fmt.Fprintf(s, "    id<MTLBuffer> %s = (__bridge id<MTLBuffer>)grad_bufs[%d];\n", v, gBIdx)
							for bid, oi := range bKM.OutBufByID {
								if oi == outIdx {
									bm[bid] = v
								}
							}
							gBIdx++
						}
					}
				},
				"    ",
			)
			if err != nil {
				return "", err
			}
			sb.WriteString("    }\n")
			sb.WriteString("    if (_err != LAM_WEB_OK) goto _lam_fail;\n")
			sb.WriteString("    LAM_STORE_CB_ENC();\n")
			sb.WriteString("    return LAM_WEB_OK;\n")
			sb.WriteString("_lam_fail:\n")
			sb.WriteString("    if (_enc) { [_enc endEncoding]; _enc = nil; }\n")
			sb.WriteString("    LAM_STORE_CB_ENC();\n")
			sb.WriteString("    return _err;\n}\n\n")
		}
	}

	// Top-level dispatch switch functions
	sb.WriteString(`static int32_t _lam_encode_metal_dispatch(
    uint32_t kernel_index,
    void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
    void* host_mtl_buf, size_t host_offset,
    void* fault_mtl_buf, void* scratch, const void* const* psos,
    const int32_t* dims,
    const void* const* in_bufs, const void* const* in_vals,
    void* const* out_bufs, void* const* out_vals
) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)mtl_queue;
    id<MTLBuffer> flt = (__bridge id<MTLBuffer>)fault_mtl_buf;
    LamWebScratch* scr = (LamWebScratch*)scratch;
    const void* const* p = psos;
    switch (kernel_index) {
`)
	for _, ent := range entries {
		fmt.Fprintf(&sb, "    case %du: return _lam_encode_primal_%d(dev, q, cb_io, enc_io, host_mtl_buf, host_offset, flt, scr, p, dims, in_bufs, in_vals, out_bufs, out_vals);\n", ent.Index, ent.Index)
	}
	sb.WriteString("    default: return LAM_WEB_ERR_BAD_KERNEL;\n    }\n}\n\n")

	sb.WriteString(`static int32_t _lam_call_c_dispatch(
    uint32_t kernel_index,
    const int32_t* dims,
    const void* const* in_bufs, const void* const* in_vals,
    void* const* out_bufs, void* const* out_vals,
    uint32_t* fault_bits
) {
    switch (kernel_index) {
`)
	for _, ent := range entries {
		fmt.Fprintf(&sb, "    case %du: return lam_web_call_c_%d(dims, in_bufs, in_vals, out_bufs, out_vals, fault_bits);\n", ent.Index, ent.Index)
	}
	sb.WriteString("    default: return LAM_WEB_ERR_BAD_KERNEL;\n    }\n}\n\n")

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
    switch (kernel_index) {
`)
	for _, ent := range entries {
		if ent.HasGrad {
			fmt.Fprintf(&sb, "    case %du: return _lam_encode_bwd_%d(dev, q, cb_io, enc_io, host_mtl_buf, host_offset, flt, scr, p, tape, cot_bufs, cot_vals, grad_bufs, grad_vals);\n", ent.Index, ent.Index)
		}
	}
	sb.WriteString("    default: return LAM_WEB_ERR_NO_GRAD;\n    }\n}\n\n")

	sb.WriteString(`static void _lam_destroy_tape_dispatch(uint32_t kernel_index, void* tape) {
    (void)kernel_index;
    _lam_destroy_tape(tape);
}

static const LamBundleDesc kLamBundleDesc = {
    .abi_version     = LAM_BUNDLE_ABI_VERSION,
    .struct_size     = (uint32_t)sizeof(LamBundleDesc),
    .manifest_json   = kLamManifestJSON,
    .create_scratch  = _lam_create_scratch,
    .destroy_scratch = _lam_destroy_scratch,
    .encode_metal    = _lam_encode_metal_dispatch,
    .call_c          = _lam_call_c_dispatch,
    .encode_fwd      = _lam_encode_fwd_dispatch,
    .encode_bwd      = _lam_encode_bwd_dispatch,
    .destroy_tape    = _lam_destroy_tape_dispatch,
};

__attribute__((visibility("default")))
const LamBundleDesc* lam_bundle_descriptor(void) {
    return &kLamBundleDesc;
}
`)
	return sb.String(), nil
}

// WriteWebBundle writes a compiled bundle to outDir.
// When opts.BuildPlugin is true (`.lamp` bundle), intermediate C/ObjC sources are compiled in a
// temporary directory and only the runtime files (`libkernels.dylib`, `kernels.metal`, `manifest.json`)
// are written to outDir.
func WriteWebBundle(corpora []*ast.Corpus, opts CompileWebOptions, outDir string) (*CompiledWebBundle, error) {
	b, err := CompileWebBundle(corpora, opts)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, err
	}

	if opts.BuildPlugin {
		tmpBuild, err := os.MkdirTemp("", "lam-lamp-build-*")
		if err != nil {
			return nil, fmt.Errorf("create temp build dir: %w", err)
		}
		defer os.RemoveAll(tmpBuild)

		buildFiles := map[string]string{
			"lam_bundle_abi.h":      b.HeaderABI,
			"lam_bundle_registry.m": b.RegistryObjCSource,
		}
		for name, content := range b.CFiles {
			buildFiles[name] = content
		}
		for name, content := range buildFiles {
			if err := os.WriteFile(filepath.Join(tmpBuild, name), []byte(content), 0o644); err != nil {
				return nil, err
			}
		}
		if err := buildWebPluginDylib(tmpBuild, outDir, b); err != nil {
			return nil, err
		}

		// Clear any stale precompiled shader artifacts from previous builds in the same .lamp dir
		_ = os.Remove(filepath.Join(outDir, "kernels.metallib"))
		_ = os.Remove(filepath.Join(outDir, "pso.metallib"))
		_ = os.Remove(filepath.Join(outDir, "pso.sha256"))

		// Optionally precompile kernels.metallib via `xcrun -sdk macosx metal` + `metallib`
		mlMode := strings.ToLower(strings.TrimSpace(opts.MetallibMode))
		if mlMode == "" {
			mlMode = "auto"
		}
		builtMetallib := false
		if mlMode != "off" && mlMode != "false" {
			metalInTmp := filepath.Join(tmpBuild, "kernels.metal")
			if err := os.WriteFile(metalInTmp, []byte(b.MetalSource), 0o644); err != nil {
				return nil, err
			}
			if err := buildWebPluginMetallib(tmpBuild, outDir); err == nil {
				builtMetallib = true
				b.HasMetallib = true
			} else if mlMode == "require" || mlMode == "true" {
				return nil, err
			}
		}

		if err := os.WriteFile(filepath.Join(outDir, "manifest.json"), []byte(b.ManifestJSON), 0o644); err != nil {
			return nil, err
		}
		if !builtMetallib || opts.KeepMetalSource {
			if err := os.WriteFile(filepath.Join(outDir, "kernels.metal"), []byte(b.MetalSource), 0o644); err != nil {
				return nil, err
			}
		} else {
			_ = os.Remove(filepath.Join(outDir, "kernels.metal"))
		}
		return b, nil
	}

	files := map[string]string{
		"manifest.json":         b.ManifestJSON,
		"kernels.metal":         b.MetalSource,
		"lam_bundle_abi.h":      b.HeaderABI,
		"lam_bundle_registry.m": b.RegistryObjCSource,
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

func buildWebPluginDylib(srcDir string, outDir string, b *CompiledWebBundle) error {
	clang := "clang"
	var args []string
	clt := "/Library/Developer/CommandLineTools/usr/bin/clang"
	sdk := "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
	if _, err := os.Stat(clt); err == nil {
		if _, err2 := os.Stat(sdk); err2 == nil {
			clang = clt
			args = append(args, "-isysroot", sdk)
		}
	}
	args = append(args,
		"-dynamiclib", "-O3", "-ffp-contract=off", "-fobjc-arc",
		"-I", srcDir,
		filepath.Join(srcDir, "lam_bundle_registry.m"),
	)
	cNames := make([]string, 0, len(b.CFiles))
	for name := range b.CFiles {
		cNames = append(cNames, name)
	}
	sort.Strings(cNames)
	for _, name := range cNames {
		args = append(args, filepath.Join(srcDir, name))
	}
	dylibPath := filepath.Join(outDir, "libkernels.dylib")
	args = append(args,
		"-framework", "Foundation",
		"-framework", "Metal",
		"-lm",
		"-o", dylibPath,
	)
	cmd := exec.Command(clang, args...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("clang -dynamiclib failed: %w\n%s", err, string(out))
	}
	return nil
}

func buildWebPluginMetallib(srcDir string, outDir string) error {
	metalPath := filepath.Join(srcDir, "kernels.metal")
	airPath := filepath.Join(srcDir, "kernels.air")
	libPath := filepath.Join(outDir, "kernels.metallib")

	// Preserve strict IEEE-754 / df64 Dekker splits and fault parity (never compile with default fast-math).
	c1 := exec.Command("xcrun", "-sdk", "macosx", "metal", "-fno-fast-math", "-c", metalPath, "-o", airPath)
	if out, err := c1.CombinedOutput(); err != nil {
		return fmt.Errorf("xcrun metal failed (install Metal Toolchain via `xcodebuild -downloadComponent MetalToolchain` or pass -metallib=off): %w\n%s", err, string(out))
	}
	c2 := exec.Command("xcrun", "-sdk", "macosx", "metallib", airPath, "-o", libPath)
	if out, err := c2.CombinedOutput(); err != nil {
		return fmt.Errorf("xcrun metallib failed: %w\n%s", err, string(out))
	}
	return nil
}

// Embedded copy of `runtime/Sources/CLamABI/include/lam_bundle_abi.h` so generated directories are self-contained.
const lamBundleABIHeaderSource = `#ifndef LAM_BUNDLE_ABI_H
#define LAM_BUNDLE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LAM_BUNDLE_ABI_VERSION 1u

enum {
    LAM_WEB_OK                  = 0,
    LAM_WEB_ERR_BAD_KERNEL      = 1,
    LAM_WEB_ERR_NO_GRAD         = 2,
    LAM_WEB_ERR_ALLOC           = 3,
    LAM_WEB_ERR_UNSUPPORTED     = 4,
    LAM_WEB_ERR_INVALID_ARG     = 5,
};

typedef struct LamBundleDesc {
    uint32_t    abi_version;
    uint32_t    struct_size;
    const char* manifest_json;

    void*       (*create_scratch)(void* mtl_device);
    void        (*destroy_scratch)(void* scratch);

    // cb_io / enc_io transfer retained (+1) ObjC ownership across the C boundary.
    int32_t     (*encode_metal)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals
    );

    int32_t     (*call_c)(
        uint32_t kernel_index,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        uint32_t* fault_bits
    );

    int32_t     (*encode_fwd)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        const int32_t* dims,
        const void* const* in_bufs, const void* const* in_vals,
        void* const* out_bufs, void* const* out_vals,
        void** tape_out
    );

    int32_t     (*encode_bwd)(
        uint32_t kernel_index,
        void* mtl_device, void* mtl_queue, void** cb_io, void** enc_io,
        void* host_mtl_buf, size_t host_offset,
        void* fault_mtl_buf, void* scratch, const void* const* psos,
        void* tape,
        const void* const* cot_bufs, const void* const* cot_vals,
        void* const* grad_bufs, void* const* grad_vals
    );

    void        (*destroy_tape)(uint32_t kernel_index, void* tape);
} LamBundleDesc;

const LamBundleDesc* lam_bundle_descriptor(void);

#ifdef __cplusplus
}
#endif

#endif // LAM_BUNDLE_ABI_H
`

const webObjCRuntimePreamble = `
typedef struct {
    void* dev;            // retained id<MTLDevice>
    void* offTableBuf;    // retained id<MTLBuffer>
    void* defaultHostBuf; // retained id<MTLBuffer>
    void* redAccBuf;      // retained id<MTLBuffer>
    void* redActBuf;      // retained id<MTLBuffer>
    void* privSlots;      // retained NSMutableArray<id<MTLBuffer>>*
    void* sharedSlots;    // retained NSMutableArray<id<MTLBuffer>>*
} LamWebScratch;

typedef struct {
    int32_t  dimCount;
    int32_t* dims;
    void*    fwdHostBuf;     // retained id<MTLBuffer>
    size_t   fwdHostOffset;
    int32_t  tapeBufCount;
    void**   tapeBufs;       // array of retained id<MTLBuffer>
} LamWebTape;

static void _lam_release_ref(void** slot) {
    if (slot && *slot) {
        id obj = (__bridge_transfer id)(*slot);
        (void)obj;
        *slot = NULL;
    }
}

static void* _lam_create_scratch(void* mtl_device) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
    if (!dev) return NULL;
    LamWebScratch* s = (LamWebScratch*)calloc(1, sizeof(LamWebScratch));
    if (!s) return NULL;
    s->dev = (__bridge_retained void*)dev;
    id<MTLBuffer> offBuf = [dev newBufferWithBytes:kLamOffTable length:sizeof(kLamOffTable) options:MTLResourceStorageModeShared];
    s->offTableBuf = (__bridge_retained void*)offBuf;
    s->privSlots = (__bridge_retained void*)[NSMutableArray array];
    s->sharedSlots = (__bridge_retained void*)[NSMutableArray array];
    return (void*)s;
}

static void _lam_destroy_scratch(void* scratch) {
    if (!scratch) return;
    LamWebScratch* s = (LamWebScratch*)scratch;
    _lam_release_ref(&s->offTableBuf);
    _lam_release_ref(&s->defaultHostBuf);
    _lam_release_ref(&s->redAccBuf);
    _lam_release_ref(&s->redActBuf);
    _lam_release_ref(&s->privSlots);
    _lam_release_ref(&s->sharedSlots);
    _lam_release_ref(&s->dev);
    free(s);
}

static void _lam_destroy_tape(void* tape_ptr) {
    if (!tape_ptr) return;
    LamWebTape* t = (LamWebTape*)tape_ptr;
    _lam_release_ref(&t->fwdHostBuf);
    if (t->tapeBufs) {
        for (int32_t i = 0; i < t->tapeBufCount; i++) {
            _lam_release_ref(&t->tapeBufs[i]);
        }
        free(t->tapeBufs);
    }
    free(t->dims);
    free(t);
}

static id<MTLBuffer> _lam_scratch_default_host(LamWebScratch* s, NSUInteger bytes) {
    if (bytes < 16u) bytes = 16u;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)s->dev;
    id<MTLBuffer> cur = s->defaultHostBuf ? (__bridge id<MTLBuffer>)s->defaultHostBuf : nil;
    if (!cur || cur.length < bytes) {
        _lam_release_ref(&s->defaultHostBuf);
        cur = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!cur) return nil;
        s->defaultHostBuf = (__bridge_retained void*)cur;
    }
    return cur;
}

static id<MTLBuffer> _lam_scratch_slot(LamWebScratch* s, int slot, NSUInteger bytes, int shared) {
    if (bytes < 16u) bytes = 16u;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)s->dev;
    NSMutableArray<id<MTLBuffer>>* arr = (__bridge NSMutableArray<id<MTLBuffer>>*)(shared ? s->sharedSlots : s->privSlots);
    MTLResourceOptions opts = shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
    while ((int)arr.count <= slot) {
        id<MTLBuffer> b = [dev newBufferWithLength:16u options:opts];
        if (!b) return nil;
        [arr addObject:b];
    }
    id<MTLBuffer> cur = arr[(NSUInteger)slot];
    if (cur.length < bytes) {
        cur = [dev newBufferWithLength:bytes options:opts];
        if (!cur) return nil;
        arr[(NSUInteger)slot] = cur;
    }
    return cur;
}

static id<MTLBuffer> _lam_scratch_red_acc(LamWebScratch* s, NSUInteger bytes) {
    if (bytes < 16u) bytes = 16u;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)s->dev;
    id<MTLBuffer> cur = s->redAccBuf ? (__bridge id<MTLBuffer>)s->redAccBuf : nil;
    if (!cur || cur.length < bytes) {
        _lam_release_ref(&s->redAccBuf);
        cur = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!cur) return nil;
        s->redAccBuf = (__bridge_retained void*)cur;
    }
    return cur;
}

static id<MTLBuffer> _lam_scratch_red_act(LamWebScratch* s, NSUInteger bytes) {
    if (bytes < 16u) bytes = 16u;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)s->dev;
    id<MTLBuffer> cur = s->redActBuf ? (__bridge id<MTLBuffer>)s->redActBuf : nil;
    if (!cur || cur.length < bytes) {
        _lam_release_ref(&s->redActBuf);
        cur = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!cur) return nil;
        s->redActBuf = (__bridge_retained void*)cur;
    }
    return cur;
}

// Host-sync Doolittle LU with partial pivoting (matches VM/Swift/C99 reference)
static void _lam_lu_factor_f64(id<MTLBuffer> aBuf, id<MTLBuffer> luBuf, id<MTLBuffer> pivBuf, int n, id<MTLBuffer> faultBuf) {
    if (n < 0) { *(uint32_t*)[faultBuf contents] |= (1u << 3); return; }
    if (n == 0) return;
    if ((uint64_t)n > 46340u) { *(uint32_t*)[faultBuf contents] |= (1u << 3); return; }
    size_t nn = (size_t)n * (size_t)n;
    const double* A = (const double*)[aBuf contents];
    double* LU = (double*)[luBuf contents];
    int32_t* P = (int32_t*)[pivBuf contents];
    for (int i = 0; i < n; i++) P[i] = i;
    double normA = 0.0;
    for (size_t idx = 0; idx < nn; idx++) {
        double v = A[idx];
        if (!isfinite(v)) {
            memset(LU, 0, nn * sizeof(double));
            *(uint32_t*)[faultBuf contents] |= (1u << 2);
            return;
        }
        double av = fabs(v);
        if (av > normA) normA = av;
        LU[idx] = v;
    }
    if (normA == 0.0) {
        memset(LU, 0, nn * sizeof(double));
        *(uint32_t*)[faultBuf contents] |= (1u << 4);
        return;
    }
    double pivTol = 1e-14 * normA;
    for (int k = 0; k < n; k++) {
        int piv = k;
        double maxV = fabs(LU[(size_t)k * (size_t)n + (size_t)k]);
        for (int i = k + 1; i < n; i++) {
            double av = fabs(LU[(size_t)i * (size_t)n + (size_t)k]);
            if (av > maxV) { maxV = av; piv = i; }
        }
        if (!isfinite(maxV) || maxV <= pivTol) {
            memset(LU, 0, nn * sizeof(double));
            *(uint32_t*)[faultBuf contents] |= (1u << 4);
            return;
        }
        if (piv != k) {
            int32_t tp = P[k]; P[k] = P[piv]; P[piv] = tp;
            for (int j = 0; j < n; j++) {
                double t = LU[(size_t)k * (size_t)n + (size_t)j];
                LU[(size_t)k * (size_t)n + (size_t)j] = LU[(size_t)piv * (size_t)n + (size_t)j];
                LU[(size_t)piv * (size_t)n + (size_t)j] = t;
            }
        }
        double diag = LU[(size_t)k * (size_t)n + (size_t)k];
        for (int i = k + 1; i < n; i++) {
            double m = LU[(size_t)i * (size_t)n + (size_t)k] / diag;
            LU[(size_t)i * (size_t)n + (size_t)k] = m;
            for (int j = k + 1; j < n; j++) {
                LU[(size_t)i * (size_t)n + (size_t)j] -= m * LU[(size_t)k * (size_t)n + (size_t)j];
            }
        }
    }
    for (size_t idx = 0; idx < nn; idx++) {
        if (!isfinite(LU[idx])) {
            memset(LU, 0, nn * sizeof(double));
            *(uint32_t*)[faultBuf contents] |= (1u << 2);
            return;
        }
    }
}

static void _lam_lu_solve_factored_f64(id<MTLBuffer> luBuf, id<MTLBuffer> pivBuf, id<MTLBuffer> bBuf, id<MTLBuffer> xBuf, int n, int transpose, id<MTLBuffer> faultBuf) {
    if (n < 0) { *(uint32_t*)[faultBuf contents] |= (1u << 3); return; }
    if (n == 0) return;
    if ((uint64_t)n > 46340u) { *(uint32_t*)[faultBuf contents] |= (1u << 3); return; }
    size_t nn = (size_t)n * (size_t)n;
    const double* LU = (const double*)[luBuf contents];
    const int32_t* P = (const int32_t*)[pivBuf contents];
    const double* b = (const double*)[bBuf contents];
    double* x = (double*)[xBuf contents];
    for (int i = 0; i < n; i++) {
        if (P[i] < 0 || P[i] >= n) {
            memset(x, 0, (size_t)n * sizeof(double));
            *(uint32_t*)[faultBuf contents] |= (1u << 3);
            return;
        }
        if (!isfinite(b[i])) {
            memset(x, 0, (size_t)n * sizeof(double));
            *(uint32_t*)[faultBuf contents] |= (1u << 2);
            return;
        }
    }
    for (size_t idx = 0; idx < nn; idx++) {
        if (!isfinite(LU[idx])) {
            memset(x, 0, (size_t)n * sizeof(double));
            *(uint32_t*)[faultBuf contents] |= (1u << 2);
            return;
        }
    }
    double* y = (double*)calloc((size_t)n, sizeof(double));
    if (!y) {
        memset(x, 0, (size_t)n * sizeof(double));
        *(uint32_t*)[faultBuf contents] |= (1u << 4);
        return;
    }
    if (!transpose) {
        for (int i = 0; i < n; i++) {
            double sum = b[P[i]];
            for (int j = 0; j < i; j++) sum -= LU[(size_t)i * (size_t)n + (size_t)j] * y[j];
            y[i] = sum;
        }
        for (int i = n - 1; i >= 0; i--) {
            double sum = y[i];
            for (int j = i + 1; j < n; j++) sum -= LU[(size_t)i * (size_t)n + (size_t)j] * x[j];
            double d = LU[(size_t)i * (size_t)n + (size_t)i];
            if (d == 0.0 || !isfinite(d)) {
                memset(x, 0, (size_t)n * sizeof(double));
                *(uint32_t*)[faultBuf contents] |= (1u << 4);
                free(y);
                return;
            }
            x[i] = sum / d;
            if (!isfinite(x[i])) {
                memset(x, 0, (size_t)n * sizeof(double));
                *(uint32_t*)[faultBuf contents] |= (1u << 2);
                free(y);
                return;
            }
        }
    } else {
        for (int i = 0; i < n; i++) {
            double sum = b[i];
            for (int j = 0; j < i; j++) sum -= LU[(size_t)j * (size_t)n + (size_t)i] * y[j];
            double d = LU[(size_t)i * (size_t)n + (size_t)i];
            if (d == 0.0 || !isfinite(d)) {
                memset(x, 0, (size_t)n * sizeof(double));
                *(uint32_t*)[faultBuf contents] |= (1u << 4);
                free(y);
                return;
            }
            y[i] = sum / d;
        }
        double* z = (double*)calloc((size_t)n, sizeof(double));
        if (!z) {
            memset(x, 0, (size_t)n * sizeof(double));
            *(uint32_t*)[faultBuf contents] |= (1u << 4);
            free(y);
            return;
        }
        for (int i = n - 1; i >= 0; i--) {
            double sum = y[i];
            for (int j = i + 1; j < n; j++) sum -= LU[(size_t)j * (size_t)n + (size_t)i] * z[j];
            z[i] = sum;
        }
        for (int i = 0; i < n; i++) {
            if (!isfinite(z[i])) {
                memset(x, 0, (size_t)n * sizeof(double));
                *(uint32_t*)[faultBuf contents] |= (1u << 2);
                free(z);
                free(y);
                return;
            }
            x[P[i]] = z[i];
        }
        free(z);
    }
    free(y);
}

static void _lam_lu_solve_f64(id<MTLBuffer> aBuf, id<MTLBuffer> bBuf, id<MTLBuffer> xBuf, int n, id<MTLBuffer> faultBuf) {
    if (n < 0) { *(uint32_t*)[faultBuf contents] |= (1u << 3); return; }
    if (n == 0) return;
    if ((uint64_t)n > 46340u) { *(uint32_t*)[faultBuf contents] |= (1u << 3); return; }
    size_t nnBytes = (size_t)n * (size_t)n * sizeof(double);
    size_t pivBytes = (size_t)n * sizeof(int32_t);
    id<MTLDevice> dev = aBuf.device;
    id<MTLBuffer> lu = [dev newBufferWithLength:nnBytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> piv = [dev newBufferWithLength:pivBytes options:MTLResourceStorageModeShared];
    if (!lu || !piv) {
        memset([xBuf contents], 0, (size_t)n * sizeof(double));
        *(uint32_t*)[faultBuf contents] |= (1u << 4);
        return;
    }
    uint32_t savedFlt = *(uint32_t*)[faultBuf contents];
    *(uint32_t*)[faultBuf contents] = 0u;
    _lam_lu_factor_f64(aBuf, lu, piv, n, faultBuf);
    uint32_t facFlt = *(uint32_t*)[faultBuf contents];
    *(uint32_t*)[faultBuf contents] = savedFlt | facFlt;
    if (facFlt != 0u) {
        memset([xBuf contents], 0, (size_t)n * sizeof(double));
        return;
    }
    _lam_lu_solve_factored_f64(lu, piv, bBuf, xBuf, n, 0, faultBuf);
}

static void _lam_scatter_add_reduce(
    id<MTLBuffer> destBuf, id<MTLBuffer> outBuf,
    id<MTLBuffer> idxBuf, id<MTLBuffer> delBuf,
    int n, int e, int elemBytes, int nLeaves,
    const int* leafOffs, const int* leafIsF64,
    id<MTLBuffer> faultBuf
) {
    if (n > 0 && destBuf != outBuf) {
        memcpy([outBuf contents], [destBuf contents], (size_t)n * (size_t)elemBytes);
    }
    const int32_t* idxs = (const int32_t*)[idxBuf contents];
    const uint8_t* dels = (const uint8_t*)[delBuf contents];
    uint8_t* dst = (uint8_t*)[outBuf contents];
    for (int i = 0; i < e; i++) {
        int32_t idx = idxs[i];
        if (idx < 0 || idx >= n) {
            *(uint32_t*)[faultBuf contents] |= (1u << 3);
            continue;
        }
        const uint8_t* srcE = dels + (size_t)i * (size_t)elemBytes;
        uint8_t* dstE = dst + (size_t)idx * (size_t)elemBytes;
        for (int li = 0; li < nLeaves; li++) {
            int off = leafOffs[li];
            if (leafIsF64[li]) {
                double a, b;
                memcpy(&a, dstE + off, 8);
                memcpy(&b, srcE + off, 8);
                a += b;
                memcpy(dstE + off, &a, 8);
            } else {
                float a, b;
                memcpy(&a, dstE + off, 4);
                memcpy(&b, srcE + off, 4);
                a += b;
                memcpy(dstE + off, &a, 4);
            }
        }
    }
}

static int _lam_revolve_opt_advance(int rem, int freeSlots) {
    if (freeSlots <= 0 || rem <= 1) return rem;
    int r = 1;
    for (;;) {
        int64_t b = 1;
        for (int i = 1; i <= r; i++) {
            b = (b * (int64_t)(freeSlots + 1 + i)) / (int64_t)i;
            if (b >= (int64_t)rem) break;
        }
        if (b >= (int64_t)rem) break;
        r += 1;
    }
    int64_t adv = 1;
    for (int i = 1; i <= r; i++) {
        adv = (adv * (int64_t)(freeSlots + i)) / (int64_t)i;
        if (adv >= (int64_t)rem) break;
    }
    if (adv < 1) adv = 1;
    if (adv >= (int64_t)rem) adv = (int64_t)rem - 1;
    return (int)adv;
}

static void _lam_accum_float_leaves(
    void* dstRaw,
    const void* srcRaw,
    int64_t count,
    int elemBytes,
    int nLeaves,
    const int* leafOffs,
    const int* leafIsF64,
    uint32_t* fltOut
) {
    if (count <= 0 || elemBytes <= 0) return;
    uint8_t* dst = (uint8_t*)dstRaw;
    const uint8_t* src = (const uint8_t*)srcRaw;
    for (int64_t i = 0; i < count; i++) {
        size_t baseOff = (size_t)i * (size_t)elemBytes;
        for (int li = 0; li < nLeaves; li++) {
            int boff = leafOffs[li];
            if (leafIsF64[li]) {
                double a, b;
                memcpy(&a, dst + baseOff + (size_t)boff, 8);
                memcpy(&b, src + baseOff + (size_t)boff, 8);
                double s = a + b;
                if (!isfinite(s)) *fltOut |= (1u << 2);
                memcpy(dst + baseOff + (size_t)boff, &s, 8);
            } else {
                float a, b;
                memcpy(&a, dst + baseOff + (size_t)boff, 4);
                memcpy(&b, src + baseOff + (size_t)boff, 4);
                float s = a + b;
                if (!isfinite(s)) *fltOut |= (1u << 2);
                memcpy(dst + baseOff + (size_t)boff, &s, 4);
            }
        }
    }
}

#define LAM_PSO(i) ((__bridge id<MTLComputePipelineState>)_psos[(i)])

#define LAM_ENSURE_ENC() do { \
    if (!_enc) { \
        if (!_cb) { _cb = [_queue commandBuffer]; } \
        _enc = [_cb computeCommandEncoder]; \
    } \
} while (0)

#define LAM_FLUSH_GPU() do { \
    if (_enc) { [_enc endEncoding]; _enc = nil; } \
    if (_cb) { [_cb commit]; [_cb waitUntilCompleted]; _cb = nil; } \
} while (0)

#define LAM_STORE_CB_ENC() do { \
    if (cb_io)  *cb_io  = _cb  ? (__bridge_retained void*)_cb  : NULL; \
    if (enc_io) *enc_io = _enc ? (__bridge_retained void*)_enc : NULL; \
} while (0)
`
