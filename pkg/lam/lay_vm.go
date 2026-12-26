package lam

import (
	"encoding/binary"
	"fmt"
	"math"
	"strconv"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

const (
	// LayTreeGroupSize is the deterministic threadgroup width (power of 2) shared across VM, C99, c-emu, and Metal
	// for 1D `inject:into:` and 2D `reduce2dWith:init:into:` tree reductions (G5 bit-identity & 0-ULP VM-vs-C parity).
	LayTreeGroupSize = 256

	// LayMax1DTreeGroups caps Pass-1 threadgroup count on 1D `inject:into:` so Pass 2 always completes in 1 threadgroup.
	LayMax1DTreeGroups = 256

	// LayReduce2DMaxSplitK caps split-K tiles per row `m` in `reduce2dWith:init:into:` so partial scratch is O(M) (<= 64*M)
	// with 0 M*P DRAM spill and Pass 2 completes in a 64-thread reduction per row.
	LayReduce2DMaxSplitK = 64

	// maxMetalReduceThreadgroupBytes caps per-threadgroup shared memory for Pass 1 / Pass 2 reduction arrays
	// (`_tg_acc` + `_tg_act`) safely below Apple Metal's 32,768-byte hardware limit.
	maxMetalReduceThreadgroupBytes = 24576
)

// LayFoldTreeDims returns the deterministic power-of-two `(tgSize, maxGroups)` tree widths shared across
// VM, C99, `c-emu`, and `Metal` for an `inject:into:` fold plan `fp`, scaling down from `(256, 256)` when
// wide accumulator shapes would otherwise exceed Metal's 32 KB threadgroup memory budget.
func LayFoldTreeDims(fp *LayFoldPlan) (tgSize, maxGroups int) {
	estBytes := 16
	for k, r := range fp.Rules {
		if r.LeafKind == KindZeroCot {
			continue
		}
		switch r.LeafKind {
		case KindFloat64:
			estBytes += 8
		case KindBool:
			estBytes += 1
		default:
			estBytes += 4
		}
		if r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin {
			estBytes += 4
		}
		if r.CarriesCandidateFault(k) {
			estBytes += 4
		}
		estBytes += 1 // ok%d
	}
	estBytes = ((estBytes + 7) &^ 7) + 4
	tgSize = LayTreeGroupSize
	for tgSize > 1 && tgSize*estBytes > maxMetalReduceThreadgroupBytes {
		tgSize >>= 1
	}
	maxGroups = LayMax1DTreeGroups
	for maxGroups > 1 && maxGroups*estBytes > maxMetalReduceThreadgroupBytes {
		maxGroups >>= 1
	}
	return tgSize, maxGroups
}

// LayReduce2DTreeDims returns the deterministic power-of-two `(tgSize, maxSplitK)` tree widths shared across
// VM, C99, `c-emu`, and `Metal` for a `reduce2dWith:init:into:` accumulator `accShape`.
func LayReduce2DTreeDims(accShape Shape) (tgSize, maxSplitK int) {
	leafKinds, _ := FlattenLayValueLeaves(accShape, "acc")
	estBytes := 16
	for _, lk := range leafKinds {
		switch lk {
		case KindFloat64:
			estBytes += 8
		case KindBool:
			estBytes += 1
		default:
			estBytes += 4
		}
	}
	estBytes = ((estBytes + 7) &^ 7) + 4
	tgSize = LayTreeGroupSize
	for tgSize > 1 && tgSize*estBytes > maxMetalReduceThreadgroupBytes {
		tgSize >>= 1
	}
	maxSplitK = LayReduce2DMaxSplitK
	for maxSplitK > 1 && maxSplitK*estBytes > maxMetalReduceThreadgroupBytes {
		maxSplitK >>= 1
	}
	return tgSize, maxSplitK
}

func alignUpInt(offset, align int) int {
	if align <= 1 {
		return offset
	}
	rem := offset % align
	if rem == 0 {
		return offset
	}
	return offset + (align - rem)
}

// LayElemLayout computes the exact native C99 / Metal MSL / Swift `@frozen struct` `(byteSize, byteAlign)`
// of any concrete `.lam` value `Shape` on `target`.
func LayElemLayout(s Shape, target Target) (size int, align int) {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindZeroCot:
		return 0, 1
	case KindFloat, KindFloatLit:
		if target == TargetC {
			return 8, 8 // 64-bit IEEE double on TargetC oracle
		}
		return 4, 4 // 32-bit float on TargetMetal & TargetCEmu
	case KindFloat64:
		return 8, 8 // 8-byte IEEE-754 double (`double` on TargetC, `uint64_t`/`ulong` on TargetCEmu/TargetMetal)
	case KindInt:
		return 4, 4 // native 32-bit `int32_t` / `int` on ALL targets (lifts v1 ±2^24 cap)
	case KindBool:
		return 1, 1 // 1-byte `uint8_t` / `uchar` / Swift `Bool`
	case KindPair:
		lSz, lAl := LayElemLayout(*s.Left, target)
		rSz, rAl := LayElemLayout(*s.Right, target)
		maxAl := lAl
		if rAl > maxAl {
			maxAl = rAl
		}
		off := 0
		if lSz > 0 {
			off = alignUpInt(off, lAl) + lSz
		}
		if rSz > 0 {
			off = alignUpInt(off, rAl) + rSz
		}
		if off == 0 {
			return 0, 1
		}
		return alignUpInt(off, maxAl), maxAl
	case KindShape:
		maxAl := 1
		off := 0
		for _, sl := range s.SlotShapes {
			fSz, fAl := LayElemLayout(sl, target)
			if fSz == 0 {
				continue
			}
			if fAl > maxAl {
				maxAl = fAl
			}
			off = alignUpInt(off, fAl) + fSz
		}
		if off == 0 {
			return 0, 1
		}
		return alignUpInt(off, maxAl), maxAl
	case KindArray:
		if s.ArrayLen <= 0 || s.Elem == nil {
			return 0, 1
		}
		eSz, eAl := LayElemLayout(*s.Elem, target)
		return s.ArrayLen * eSz, eAl
	default:
		return 0, 1
	}
}

// MarshalLayValueBytes serializes a `.lam` value (or array of `.lam` values) into native C/MSL struct bytes for `target`.
func MarshalLayValueBytes(v Value, s Shape, target Target) ([]byte, error) {
	s = DefaultConcreteShape(s)
	sz, _ := LayElemLayout(s, target)
	buf := make([]byte, sz)
	if sz == 0 {
		return buf, nil
	}
	if err := writeLayValueAt(buf, 0, v, s, target); err != nil {
		return nil, err
	}
	return buf, nil
}

// MarshalLayBufferBytes serializes an `N`-element `KindArray` Value into contiguous native element structs for `target`.
func MarshalLayBufferBytes(elems []Value, elemShape Shape, target Target) ([]byte, error) {
	elemShape = DefaultConcreteShape(elemShape)
	eSz, _ := LayElemLayout(elemShape, target)
	if eSz == 0 || len(elems) == 0 {
		return nil, nil
	}
	buf := make([]byte, len(elems)*eSz)
	for i, el := range elems {
		if err := writeLayValueAt(buf, i*eSz, el, elemShape, target); err != nil {
			return nil, err
		}
	}
	return buf, nil
}

func writeLayValueAt(buf []byte, base int, v Value, s Shape, target Target) error {
	switch s.Kind {
	case KindZeroCot:
		return nil
	case KindFloat, KindFloatLit:
		if target == TargetC {
			binary.LittleEndian.PutUint64(buf[base:], math.Float64bits(v.AsF64()))
		} else {
			binary.LittleEndian.PutUint32(buf[base:], math.Float32bits(v.AsF32()))
		}
		return nil
	case KindFloat64:
		binary.LittleEndian.PutUint64(buf[base:], math.Float64bits(v.AsF64()))
		return nil
	case KindInt:
		binary.LittleEndian.PutUint32(buf[base:], uint32(v.I32))
		return nil
	case KindBool:
		if v.Bool {
			buf[base] = 1
		} else {
			buf[base] = 0
		}
		return nil
	case KindPair:
		lSz, lAl := LayElemLayout(*s.Left, target)
		rSz, rAl := LayElemLayout(*s.Right, target)
		off := 0
		if lSz > 0 {
			off = alignUpInt(off, lAl)
			if err := writeLayValueAt(buf, base+off, *v.Left, *s.Left, target); err != nil {
				return err
			}
			off += lSz
		}
		if rSz > 0 {
			off = alignUpInt(off, rAl)
			if err := writeLayValueAt(buf, base+off, *v.Right, *s.Right, target); err != nil {
				return err
			}
		}
		return nil
	case KindShape:
		off := 0
		for i, sl := range s.SlotShapes {
			fSz, fAl := LayElemLayout(sl, target)
			if fSz == 0 {
				continue
			}
			off = alignUpInt(off, fAl)
			if err := writeLayValueAt(buf, base+off, v.Fields[i], sl, target); err != nil {
				return err
			}
			off += fSz
		}
		return nil
	case KindArray:
		eSz, _ := LayElemLayout(*s.Elem, target)
		for i := 0; i < s.ArrayLen; i++ {
			if err := writeLayValueAt(buf, base+i*eSz, v.Elems[i], *s.Elem, target); err != nil {
				return err
			}
		}
		return nil
	}
	return fmt.Errorf("unsupported marshal shape %s", s.String())
}

// UnmarshalLayValueBytes decodes a `.lam` value of shape `s` from native C/MSL struct bytes produced by `target`.
func UnmarshalLayValueBytes(buf []byte, base int, s Shape, target Target) (Value, error) {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindZeroCot:
		return ZeroCotVal(), nil
	case KindFloat, KindFloatLit:
		if target == TargetC {
			f := math.Float64frombits(binary.LittleEndian.Uint64(buf[base:]))
			return FloatVal64(f), nil
		}
		f := math.Float32frombits(binary.LittleEndian.Uint32(buf[base:]))
		return FloatVal64(float64(f)), nil
	case KindFloat64:
		f := math.Float64frombits(binary.LittleEndian.Uint64(buf[base:]))
		return Float64Val(f), nil
	case KindInt:
		i := int32(binary.LittleEndian.Uint32(buf[base:]))
		return IntVal(i), nil
	case KindBool:
		return BoolVal(buf[base] != 0), nil
	case KindPair:
		lSz, lAl := LayElemLayout(*s.Left, target)
		rSz, rAl := LayElemLayout(*s.Right, target)
		var lv, rv Value
		var err error
		off := 0
		if lSz > 0 {
			off = alignUpInt(off, lAl)
			lv, err = UnmarshalLayValueBytes(buf, base+off, *s.Left, target)
			if err != nil {
				return Value{}, err
			}
			off += lSz
		} else {
			lv, err = UnmarshalLayValueBytes(nil, 0, *s.Left, target)
			if err != nil {
				return Value{}, err
			}
		}
		if rSz > 0 {
			off = alignUpInt(off, rAl)
			rv, err = UnmarshalLayValueBytes(buf, base+off, *s.Right, target)
			if err != nil {
				return Value{}, err
			}
		} else {
			rv, err = UnmarshalLayValueBytes(nil, 0, *s.Right, target)
			if err != nil {
				return Value{}, err
			}
		}
		return PairVal(lv, rv)
	case KindShape:
		fields := make([]Value, len(s.SlotShapes))
		off := 0
		for i, sl := range s.SlotShapes {
			fSz, fAl := LayElemLayout(sl, target)
			if fSz == 0 {
				fv, err := UnmarshalLayValueBytes(nil, 0, sl, target)
				if err != nil {
					return Value{}, err
				}
				fields[i] = fv
				continue
			}
			off = alignUpInt(off, fAl)
			fv, err := UnmarshalLayValueBytes(buf, base+off, sl, target)
			if err != nil {
				return Value{}, err
			}
			fields[i] = fv
			off += fSz
		}
		return ShapeVal(s, fields)
	case KindArray:
		eSz, _ := LayElemLayout(*s.Elem, target)
		elems := make([]Value, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			ev, err := UnmarshalLayValueBytes(buf, base+i*eSz, *s.Elem, target)
			if err != nil {
				return Value{}, err
			}
			elems[i] = ev
		}
		return ArrayVal(elems)
	}
	return Value{}, fmt.Errorf("unsupported unmarshal shape %s", s.String())
}

// UnmarshalLayBufferBytes decodes an `n`-element `KindArray` Value from contiguous native element structs.
func UnmarshalLayBufferBytes(buf []byte, n int, elemShape Shape, target Target) (Value, error) {
	elemShape = DefaultConcreteShape(elemShape)
	if n == 0 {
		return TypedArrayVal(nil, elemShape)
	}
	eSz, _ := LayElemLayout(elemShape, target)
	elems := make([]Value, n)
	for i := 0; i < n; i++ {
		ev, err := UnmarshalLayValueBytes(buf, i*eSz, elemShape, target)
		if err != nil {
			return Value{}, err
		}
		elems[i] = ev
	}
	return ArrayVal(elems)
}

// LayStaticKernelStats summarizes static/symbolic `.lay` stage dispatches and intermediate DRAM buffers for `lam stats`.
type LayStaticKernelStats struct {
	Selector            string
	DimParams           []string
	MaxDispatches       int
	IntermediateBuffers []string // e.g. `buf_2: Complex f64[M] (16*M B)`
}

// ComputeLayStaticKernelStats computes static dispatch and intermediate buffer ledger entries without requiring `problems.json`.
func ComputeLayStaticKernelStats(plan *LayKernelPlan) LayStaticKernelStats {
	var countStmts func(stmts []LayStmt) int
	countStmts = func(stmts []LayStmt) int {
		d := 0
		for _, st := range stmts {
			switch st.Kind {
			case LayStmtHost:
			case LayStmtMatView, LayStmtCollect, LayStmtUnzip, LayStmtLuSolve, LayStmtLuFactor, LayStmtLuSolveFactored:
				d += 1
			case LayStmtInject, LayStmtReduce2D, LayStmtScatterAdd:
				d += 2
			case LayStmtIf:
				td := countStmts(st.ThenStmts)
				ed := countStmts(st.ElseStmts)
				if td > ed {
					d += td
				} else {
					d += ed
				}
			case LayStmtKrylov:
				d += 1 + countStmts(st.KrylovOpStmts) + countStmts(st.KrylovPreStmts)
			case LayStmtConverge:
				d += 1 + countStmts(st.convAllStepStmts())
			case LayStmtEvolve:
				d += 1 + countStmts(st.EvolveStepStmts)
			case LayStmtEvolveBwd:
				d += 1 + countStmts(st.EvolveStepStmts) + countStmts(st.EvolveBwdStepStmts)
			}
		}
		return d
	}
	var inter []string
	for _, id := range plan.BufOrder {
		meta := plan.Bufs[id]
		if meta.IsInput || meta.IsOutput {
			continue
		}
		eSz, _ := LayElemLayout(meta.ElemShape, TargetMetal)
		if eSz == 0 {
			continue
		}
		inter = append(inter, fmt.Sprintf("%s[%s] (%d*%s B)", meta.ElemShape.String(), meta.Dim.Display(), eSz, meta.Dim.Display()))
	}
	return LayStaticKernelStats{
		Selector:            plan.Kernel.Selector,
		DimParams:           plan.DimParams,
		MaxDispatches:       countStmts(plan.Stmts),
		IntermediateBuffers: inter,
	}
}

// LayDynamicExecStats records exact concrete stage dispatches, DRAM read/write traffic, peak buffer RAM, and `W_dyn` ops.
type LayDynamicExecStats struct {
	Dispatches       int
	DRAMBytesRead    int64
	DRAMBytesWritten int64
	PeakBufferBytes  int64
	RawOps           float64
	PrimaryN         int
}

type layRuntimeBuf struct {
	elems     []Value
	elemShape Shape
	fault     FaultMask
}

func makeLayRuntimeArrayVal(rb *layRuntimeBuf) (Value, error) {
	if len(rb.elems) == 0 {
		return TypedArrayVal(nil, rb.elemShape)
	}
	return ArrayVal(rb.elems)
}

func makeLayRuntimeArrayShape(rb *layRuntimeBuf) Shape {
	if len(rb.elems) == 0 {
		return SymbolicArrayShape("_rt0", rb.elemShape)
	}
	return ArrayShape(len(rb.elems), rb.elemShape)
}

func checkViewsZeroLenFault(views []*LayBufView, hostEnv map[string]Value) FaultMask {
	var fm FaultMask
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewShift3D:
			dimsV := hostEnv[v.DimsHostVar]
			deltaV := hostEnv[v.DeltaHostVar]
			nx, ny, nz, fDims := unpackI3Value(dimsV)
			_, _, _, fDelta := unpackI3Value(deltaV)
			fm |= fDims | fDelta
			if nx < 0 || ny < 0 || nz < 0 || (nx != 0 && ny != 0 && nz != 0) {
				fm |= FaultOOB
			}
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
	return fm
}

func checkViewsActiveLenFault(views []*LayBufView, n int, hostEnv map[string]Value) FaultMask {
	var fm FaultMask
	var walk func(v *LayBufView)
	walk = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewShift3D:
			dimsV := hostEnv[v.DimsHostVar]
			deltaV := hostEnv[v.DeltaHostVar]
			nx, ny, nz, fDims := unpackI3Value(dimsV)
			_, _, _, fDelta := unpackI3Value(deltaV)
			fm |= fDims | fDelta
			if nx <= 0 || ny <= 0 || nz <= 0 || nx > n || ny > n/nx || nx*ny*nz != n {
				fm |= FaultOOB
			}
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
	return fm
}

// BindLayRuntimeDimsAndLeaves unpacks a concrete `[]Value` input tuple matching `plan.Kernel.Params`
// into runtime `int32` dimension arguments (`dimMap` aligned with `plan.DimParams`), initial host values, and initial buffers.
func BindLayRuntimeDimsAndLeaves(plan *LayKernelPlan, inVals []Value) (
	dimMap map[string]int,
	dimVec []int32,
	hostEnv map[string]Value,
	bufEnv map[string]*layRuntimeBuf,
	primaryN int,
	err error,
) {
	return BindLayRuntimeDimsAndLeavesWithDims(plan, nil, inVals)
}

// BindLayRuntimeDimsAndLeavesWithDims unpacks `inVals` with optional explicit runtime dimension overrides
// (required for output-only symbolic dimensions `[N]` or negative-dimension ABI fault testing).
func BindLayRuntimeDimsAndLeavesWithDims(plan *LayKernelPlan, explicitDims map[string]int, inVals []Value) (
	dimMap map[string]int,
	dimVec []int32,
	hostEnv map[string]Value,
	bufEnv map[string]*layRuntimeBuf,
	primaryN int,
	err error,
) {
	if len(inVals) != len(plan.Kernel.Params) {
		return nil, nil, nil, nil, 0, fmt.Errorf("kernel %s expects %d inputs, got %d",
			plan.Kernel.Selector, len(plan.Kernel.Params), len(inVals))
	}
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	dimMap = map[string]int{}
	for k, v := range explicitDims {
		if v < 0 {
			if allowZero {
				return nil, nil, nil, nil, 0, &RuntimeFaultError{Fault: FaultOOB, Backend: "vm"}
			}
			return nil, nil, nil, nil, 0, fmt.Errorf("empty arrays are disallowed in Laminate")
		}
		if v == 0 && !allowZero {
			return nil, nil, nil, nil, 0, fmt.Errorf("empty arrays are disallowed in Laminate")
		}
		dimMap[k] = v
		if primaryN == 0 && v > 0 {
			primaryN = v
		}
	}
	hostEnv = map[string]Value{}
	bufEnv = map[string]*layRuntimeBuf{}
	usedABINames := map[string]bool{}
	shapeMap := plan.Corpus.ShapeMap()
	anonIn := 0

	bindDimValue := func(d LayDim, n int) error {
		if n < 0 || (n == 0 && !allowZero) {
			return fmt.Errorf("empty arrays are disallowed in Laminate")
		}
		if d.Concrete > 0 {
			if n != d.Concrete {
				return fmt.Errorf("array length mismatch: expected %d, got %d", d.Concrete, n)
			}
			return nil
		}
		if len(d.Atoms) == 1 {
			atom := d.Atoms[0]
			if lit, convErr := strconv.Atoi(atom); convErr == nil {
				if n != lit {
					return fmt.Errorf("array length mismatch: expected %d, got %d", lit, n)
				}
				return nil
			}
			if prev, exists := dimMap[atom]; exists && prev != n {
				return fmt.Errorf("dimension %s mismatch: saw %d and %d", atom, prev, n)
			}
			dimMap[atom] = n
			if primaryN == 0 {
				primaryN = n
			}
			return nil
		}
		return nil
	}

	solveSingleUnknownDim := func(d LayDim, n int) error {
		if d.Concrete > 0 || len(d.Atoms) <= 1 {
			return nil
		}
		knownProd := 1
		unknownSym := ""
		unknownPow := 0
		for _, atom := range d.Atoms {
			if lit, convErr := strconv.Atoi(atom); convErr == nil {
				knownProd *= lit
			} else if boundVal, exists := dimMap[atom]; exists {
				knownProd *= boundVal
			} else if unknownSym == "" || unknownSym == atom {
				unknownSym = atom
				unknownPow++
			} else {
				return nil // multiple distinct unbound symbols; cannot solve from this buffer alone
			}
		}
		if unknownSym == "" || unknownPow == 0 || knownProd <= 0 {
			return nil
		}
		if n%knownProd != 0 {
			return fmt.Errorf("buffer length %d does not fit dimension %s", n, d.Display())
		}
		targetPow := n / knownProd
		var solved int
		if targetPow == 0 {
			solved = 0
		} else if unknownPow == 1 {
			solved = targetPow
		} else {
			est := int(math.Round(math.Pow(float64(targetPow), 1.0/float64(unknownPow))))
			check := 1
			for p := 0; p < unknownPow; p++ {
				check *= est
			}
			if check != targetPow {
				return fmt.Errorf("buffer length %d does not fit dimension %s", n, d.Display())
			}
			solved = est
		}
		dimMap[unknownSym] = solved
		if primaryN == 0 && solved > 0 {
			primaryN = solved
		}
		return nil
	}

	var unpackParam func(ty ast.TypeExpr, v Value, cPrefix string, subst map[string]LayDim, pass int) error
	unpackParam = func(ty ast.TypeExpr, v Value, cPrefix string, subst map[string]LayDim, pass int) error {
		if ty.Kind == ast.TypeArray && ty.Elem != nil && ty.Elem.Kind == ast.TypeNamed && len(ty.Elem.TypeArgs) == 0 {
			if sd, ok := shapeMap[ty.Elem.Name]; ok && len(sd.DimParams) == 1 {
				ty = ast.TypeExpr{Kind: ast.TypeNamed, Name: ty.Elem.Name, TypeArgs: []ast.DimSpec{ty.Dim}, Prec: ty.Elem.Prec}
			}
		}
		if ty.Kind == ast.TypeNamed {
			if sd, ok := shapeMap[ty.Name]; ok && shapeDeclIsLayContainer(sd) {
				if v.Kind != KindShape || len(v.Fields) != len(sd.Slots) {
					return fmt.Errorf("expected container shape %s, got %s", sd.Name, v.Shape.String())
				}
				childSubst := make(map[string]LayDim, len(sd.DimParams))
				for i, dp := range sd.DimParams {
					d, dErr := makeLayDimFromSpec(ty.TypeArgs[i], subst, &anonIn)
					if dErr != nil {
						return dErr
					}
					childSubst[dp] = d
				}
				for i, sl := range sd.Slots {
					if err := unpackParam(sl.Type, v.Fields[i], cPrefix+"_"+sl.Name, childSubst, pass); err != nil {
						return err
					}
				}
				return nil
			}
		}

		tmpLower := &layLowerer{shapeMap: shapeMap}
		hasBuf, hErr := tmpLower.typeExprHasRuntimeBuffer(ty, subst)
		if hErr != nil {
			return hErr
		}
		if !hasBuf {
			if pass == 1 {
				inName := allocUniqueLayInputName(usedABINames, cPrefix)
				hostEnv[inName] = v
			}
			return nil
		}

		switch ty.Kind {
		case ast.TypeTuple:
			cur := v
			for i := 0; i < len(ty.Tuple); i++ {
				var part Value
				if i < len(ty.Tuple)-1 {
					if cur.Kind != KindPair {
						return fmt.Errorf("expected tuple %s, got %s", ast.FormatTypeExpr(ty), cur.Shape.String())
					}
					part = *cur.Left
					cur = *cur.Right
				} else {
					part = cur
				}
				if err := unpackParam(ty.Tuple[i], part, fmt.Sprintf("%s_%d", cPrefix, i), subst, pass); err != nil {
					return err
				}
			}
			return nil

		case ast.TypeArray:
			if v.Kind != KindArray {
				return fmt.Errorf("expected Buffer %s, got %s", ast.FormatTypeExpr(ty), v.Shape.String())
			}
			d, dErr := makeLayDimFromSpec(ty.Dim, subst, &anonIn)
			if dErr != nil {
				return dErr
			}
			if pass == 0 {
				return bindDimValue(d, len(v.Elems))
			}
			if pass == 2 {
				return solveSingleUnknownDim(d, len(v.Elems))
			}
			// Pass 1: verify product dimensions (`N*N`, `M*N`, `2*N`) now that all linear input dimensions are bound!
			wantLen, evalErr := evalLayDimConcreteMode(d, dimMap, nil, allowZero)
			if evalErr != nil {
				return evalErr
			}
			if wantLen < 0 {
				return &RuntimeFaultError{Fault: FaultOOB, Backend: "vm"}
			}
			if len(v.Elems) != wantLen {
				return fmt.Errorf("buffer %s length mismatch: expected %s = %d, got %d",
					cPrefix, d.Display(), wantLen, len(v.Elems))
			}
			bufID := allocUniqueLayInputName(usedABINames, cPrefix)
			meta := plan.Bufs[bufID]
			bufEnv[bufID] = &layRuntimeBuf{
				elems:     v.Elems,
				elemShape: meta.ElemShape,
				fault:     v.Fault,
			}
			return nil
		}
		return nil
	}

	// Pass 0 binds linear symbolic dimensions; Pass 2 solves single-unknown monomials (`N*N`, `2*N`); Pass 1 verifies all product dimensions and populates `hostEnv` / `bufEnv`.
	anonIn = 0
	for i, p := range plan.Kernel.Params {
		if err := unpackParam(p.Type, inVals[i], p.Name, nil, 0); err != nil {
			return nil, nil, nil, nil, 0, fmt.Errorf("parameter %q: %w", p.Name, err)
		}
	}
	anonIn = 0
	for i, p := range plan.Kernel.Params {
		if err := unpackParam(p.Type, inVals[i], p.Name, nil, 2); err != nil {
			return nil, nil, nil, nil, 0, fmt.Errorf("parameter %q: %w", p.Name, err)
		}
	}
	anonIn = 0
	for i, p := range plan.Kernel.Params {
		if err := unpackParam(p.Type, inVals[i], p.Name, nil, 1); err != nil {
			return nil, nil, nil, nil, 0, fmt.Errorf("parameter %q: %w", p.Name, err)
		}
	}

	dimVec = make([]int32, len(plan.DimParams))
	for i, dp := range plan.DimParams {
		v, ok := dimMap[dp]
		if !ok {
			return nil, nil, nil, nil, 0, fmt.Errorf("unbound symbolic dimension %q in kernel %s", dp, plan.Kernel.Selector)
		}
		if v < 0 {
			if allowZero {
				return nil, nil, nil, nil, 0, &RuntimeFaultError{Fault: FaultOOB, Backend: "vm"}
			}
			return nil, nil, nil, nil, 0, fmt.Errorf("unbound symbolic dimension %q in kernel %s", dp, plan.Kernel.Selector)
		}
		if v == 0 && !allowZero {
			return nil, nil, nil, nil, 0, fmt.Errorf("unbound symbolic dimension %q in kernel %s", dp, plan.Kernel.Selector)
		}
		dimVec[i] = int32(v)
		if hv, hasHV := plan.DimHostVars[dp]; hasHV {
			hostEnv[hv] = IntVal(int32(v))
		}
	}
	if primaryN <= 0 {
		primaryN = 1
	}
	return dimMap, dimVec, hostEnv, bufEnv, primaryN, nil
}

func evalLayDimConcrete(d LayDim, dimMap map[string]int, hostEnv map[string]Value) (int, error) {
	return evalLayDimConcreteMode(d, dimMap, hostEnv, false)
}

func evalLayDimConcreteMode(d LayDim, dimMap map[string]int, hostEnv map[string]Value, allowZero bool) (int, error) {
	if d.HostVar != "" {
		hv, ok := hostEnv[d.HostVar]
		if !ok || hv.Kind != KindInt {
			return 0, fmt.Errorf("missing runtime i32 dimension variable %s", d.HostVar)
		}
		return int(hv.I32), nil
	}
	if d.Concrete > 0 {
		return d.Concrete, nil
	}
	prod := 1
	sawNeg := false
	for _, a := range d.Atoms {
		var factor int
		if n, err := strconv.Atoi(a); err == nil {
			factor = n
		} else if v, ok := dimMap[a]; ok {
			factor = v
		} else {
			return 0, fmt.Errorf("unbound symbolic dimension %q", a)
		}
		if factor < 0 {
			if !allowZero {
				return 0, fmt.Errorf("dimension %s overflows or is non-positive (%d)", d.Display(), factor)
			}
			sawNeg = true
			continue
		}
		if factor == 0 {
			if !allowZero {
				return 0, fmt.Errorf("dimension %s overflows or is non-positive (0)", d.Display())
			}
			prod = 0
			continue
		}
		if prod > 0 && prod > MaxArrayLen/factor {
			return 0, fmt.Errorf("dimension %s overflows or is non-positive (%d)", d.Display(), factor)
		}
		prod *= factor
	}
	if sawNeg {
		return -1, nil
	}
	return prod, nil
}

func attachOwnNonFiniteFaults(v Value) Value {
	switch v.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		if math.IsNaN(v.AsF64()) || math.IsInf(v.AsF64(), 0) {
			v.Fault |= FaultNonFinite
		}
		return v
	case KindPair:
		l := attachOwnNonFiniteFaults(*v.Left)
		r := attachOwnNonFiniteFaults(*v.Right)
		v.Left = &l
		v.Right = &r
		return v
	case KindShape:
		flds := make([]Value, len(v.Fields))
		for i, f := range v.Fields {
			flds[i] = attachOwnNonFiniteFaults(f)
		}
		v.Fields = flds
		return v
	case KindArray:
		els := make([]Value, len(v.Elems))
		for i, e := range v.Elems {
			els[i] = attachOwnNonFiniteFaults(e)
		}
		v.Elems = els
		return v
	}
	return v
}

// EvalLayKernel evaluates a lowered `.lay` `LayKernelPlan` on the 64-bit VM, returning the result Value or `RuntimeFaultError`.
func EvalLayKernel(plan *LayKernelPlan, inVals []Value) (Value, error) {
	v, _, err := EvalLayKernelWithStats(plan, inVals)
	return v, err
}

// EvalLayKernelWithDims evaluates `plan` on the 64-bit VM with explicit runtime dimension overrides.
func EvalLayKernelWithDims(plan *LayKernelPlan, explicitDims map[string]int, inVals []Value) (Value, error) {
	v, _, err := EvalLayKernelWithStatsAndDims(plan, explicitDims, inVals)
	return v, err
}

// EvalLayKernelWithStats evaluates `plan` on the 64-bit VM while recording exact dispatch, DRAM, peak RAM, and `W_dyn` stats.
func EvalLayKernelWithStats(plan *LayKernelPlan, inVals []Value) (Value, LayDynamicExecStats, error) {
	return EvalLayKernelWithStatsAndDims(plan, nil, inVals)
}

// EvalLayKernelWithStatsAndDims evaluates `plan` on the 64-bit VM with explicit runtime dimension overrides.
func EvalLayKernelWithStatsAndDims(plan *LayKernelPlan, explicitDims map[string]int, inVals []Value) (Value, LayDynamicExecStats, error) {
	return evalLayKernelWithStatsAndDimsOnVM(nil, plan, explicitDims, inVals)
}

func evalLayKernelWithStatsAndDimsOnVM(parentVM *VM, plan *LayKernelPlan, explicitDims map[string]int, inVals []Value) (Value, LayDynamicExecStats, error) {
	allowZero := plan.Corpus != nil && plan.Corpus.Dialect == ast.DialectScala
	dimMap, _, hostEnv, bufEnv, primaryN, err := BindLayRuntimeDimsAndLeavesWithDims(plan, explicitDims, inVals)
	if err != nil {
		return Value{}, LayDynamicExecStats{}, err
	}

	vm := NewVM(plan.Corpus)
	if parentVM != nil {
		vm.branchShapeCache = parentVM.branchShapeCache
		defer func() {
			parentVM.branchShapeCache = vm.branchShapeCache
		}()
	}
	stats := LayDynamicExecStats{PrimaryN: primaryN}
	var committedStageFault FaultMask
	var liveIntermediateBytes int64
	updatePeak := func(extraScratch int64) {
		if liveIntermediateBytes+extraScratch > stats.PeakBufferBytes {
			stats.PeakBufferBytes = liveIntermediateBytes + extraScratch
		}
	}

	// Count static uses of non-input, non-output physical buffers so we release intermediate buffers after their final read
	// for realistic buffer-pool peak RAM accounting!
	bufRemainingUses := countLayBufferReads(plan.Stmts)
	liveBufBytes := map[string]int64{}
	releaseIntermediateBuf := func(bid string) {
		if sz, ok := liveBufBytes[bid]; ok {
			liveIntermediateBytes -= sz
			if liveIntermediateBytes < 0 {
				liveIntermediateBytes = 0
			}
			delete(liveBufBytes, bid)
		}
	}
	allocRuntimeBuf := func(id string, rb *layRuntimeBuf) {
		releaseIntermediateBuf(id)
		bufEnv[id] = rb
		meta := plan.Bufs[id]
		if !meta.IsInput {
			eSz, _ := LayElemLayout(rb.elemShape, TargetMetal)
			sz := int64(len(rb.elems)) * int64(eSz)
			liveBufBytes[id] = sz
			liveIntermediateBytes += sz
			updatePeak(0)
		}
	}
	consumePhysBufUse := func(bid string) {
		if rem, ok := bufRemainingUses[bid]; ok {
			rem--
			bufRemainingUses[bid] = rem
			meta := plan.Bufs[bid]
			if rem == 0 && !meta.IsInput && !meta.IsOutput {
				releaseIntermediateBuf(bid)
			}
		}
	}
	consumeViewDRAMAndUses := func(views []*LayBufView, bufCaps []LayCapturedBuf) {
		seenPhys := map[string]bool{}
		var walk func(v *LayBufView)
		walk = func(v *LayBufView) {
			if v == nil {
				return
			}
			switch v.Kind {
			case LayViewPhysical:
				if !seenPhys[v.BufID] {
					seenPhys[v.BufID] = true
					if rb, ok := bufEnv[v.BufID]; ok {
						eSz, _ := LayElemLayout(rb.elemShape, TargetMetal)
						stats.DRAMBytesRead += int64(len(rb.elems)) * int64(eSz)
					}
				}
				consumePhysBufUse(v.BufID)
			case LayViewShift3D, LayViewGrid2DRow, LayViewGrid2DCol:
				walk(v.Base)
			case LayViewMap:
				walk(v.Base)
				for _, bc := range v.MapBufCaps {
					if !seenPhys[bc.BufID] {
						seenPhys[bc.BufID] = true
						if rb, ok := bufEnv[bc.BufID]; ok {
							eSz, _ := LayElemLayout(rb.elemShape, TargetMetal)
							stats.DRAMBytesRead += int64(len(rb.elems)) * int64(eSz)
						}
					}
					if rem, ok := bufRemainingUses[bc.BufID]; ok {
						rem--
						bufRemainingUses[bc.BufID] = rem
						meta := plan.Bufs[bc.BufID]
						if rem == 0 && !meta.IsInput && !meta.IsOutput {
							if rb, okB := bufEnv[bc.BufID]; okB {
								eSz, _ := LayElemLayout(rb.elemShape, TargetMetal)
								liveIntermediateBytes -= int64(len(rb.elems)) * int64(eSz)
								if liveIntermediateBytes < 0 {
									liveIntermediateBytes = 0
								}
							}
						}
					}
				}
			case LayViewZip:
				walk(v.Left)
				walk(v.Right)
			}
		}
		for _, vw := range views {
			walk(vw)
		}
		for _, bc := range bufCaps {
			if !seenPhys[bc.BufID] {
				seenPhys[bc.BufID] = true
				if rb, ok := bufEnv[bc.BufID]; ok {
					eSz, _ := LayElemLayout(rb.elemShape, TargetMetal)
					stats.DRAMBytesRead += int64(len(rb.elems)) * int64(eSz)
				}
			}
		}
	}

	var evalViewAt func(v *LayBufView, idx, n int) (Value, FaultMask, error)
	evalViewAt = func(v *LayBufView, idx, n int) (Value, FaultMask, error) {
		switch v.Kind {
		case LayViewPhysical:
			rb, ok := bufEnv[v.BufID]
			if !ok {
				return Value{}, FaultNone, fmt.Errorf("internal error: missing runtime buffer %s", v.BufID)
			}
			el := attachFaultToValue(rb.elems[idx], rb.fault)
			return el, FaultNone, nil

		case LayViewIota:
			return IntVal(int32(idx)), FaultNone, nil

		case LayViewZip:
			lv, lf, err := evalViewAt(v.Left, idx, n)
			if err != nil {
				return Value{}, FaultNone, err
			}
			rv, rf, err := evalViewAt(v.Right, idx, n)
			if err != nil {
				return Value{}, FaultNone, err
			}
			pv, err := PairVal(lv, rv)
			if err == nil {
				pv.Shape.TupleArity = v.ElemShape.TupleArity
			}
			return pv, lf | rf, err

		case LayViewShift3D:
			dimsV := hostEnv[v.DimsHostVar]
			deltaV := hostEnv[v.DeltaHostVar]
			nx, ny, nz, fDims := unpackI3Value(dimsV)
			dx, dy, dz, fDelta := unpackI3Value(deltaV)
			if nx <= 0 || ny <= 0 || nz <= 0 || nx > n || ny > n/nx || nx*ny*nz != n {
				fDims |= FaultOOB
				nx, ny, nz = n, 1, 1
			}
			iz := idx % nz
			iy := (idx / nz) % ny
			ix := idx / (ny * nz)
			if v.HaloMode == "zero" {
				rx, ry, rz := ix+dx, iy+dy, iz+dz
				if rx < 0 || rx >= nx || ry < 0 || ry >= ny || rz < 0 || rz >= nz {
					zv := makeTypedZeroValue(v.ElemShape)
					return zv, fDims | fDelta, nil
				}
				srcIdx := (rx*ny+ry)*nz + rz
				bv, bf, err := evalViewAt(v.Base, srcIdx, n)
				return bv, bf | fDims | fDelta, err
			}
			// `#periodic`:
			emod := func(a, m int) int {
				r := a % m
				if r < 0 {
					r += m
				}
				return r
			}
			sx, sy, sz := emod(ix+dx, nx), emod(iy+dy, ny), emod(iz+dz, nz)
			srcIdx := (sx*ny+sy)*nz + sz
			bv, bf, err := evalViewAt(v.Base, srcIdx, n)
			return bv, bf | fDims | fDelta, err

		case LayViewMap:
			bv, bf, err := evalViewAt(v.Base, idx, n)
			if err != nil {
				return Value{}, FaultNone, err
			}
			mapVM := NewVM(plan.Corpus)
			env := &vmEnv{vars: make(map[string]Value, 1+len(v.MapHostCaps)+len(v.MapBufCaps))}
			env.vars[v.MapPar] = attachFaultToValue(bv, bf)
			for _, hc := range v.MapHostCaps {
				env.vars[layHostCapParam(hc)] = hostEnv[hc]
			}
			for _, bc := range v.MapBufCaps {
				rb := bufEnv[bc.BufID]
				av, aErr := makeLayRuntimeArrayVal(rb)
				if aErr != nil {
					return Value{}, FaultNone, aErr
				}
				env.vars[bc.VarName] = attachFaultToValue(av, rb.fault)
			}
			mv, err := mapVM.EvalBody(v.MapBody, env)
			if err != nil {
				return Value{}, FaultNone, err
			}
			stats.RawOps += mapVM.DynamicOpCost()
			mv = coerceRuntimeValueToShape(mv, v.ElemShape)
			mv = attachOwnNonFiniteFaults(attachFaultToValue(mv, bf))
			return mv, bf, nil

		case LayViewGrid2DRow:
			colsN, err := evalLayDimConcreteMode(v.ColsDim, dimMap, hostEnv, allowZero)
			if err != nil {
				return Value{}, FaultNone, err
			}
			baseN, err := evalLayDimConcreteMode(v.Base.Dim, dimMap, hostEnv, allowZero)
			if err != nil {
				return Value{}, FaultNone, err
			}
			return evalViewAt(v.Base, idx/colsN, baseN)

		case LayViewGrid2DCol:
			colsN, err := evalLayDimConcreteMode(v.ColsDim, dimMap, hostEnv, allowZero)
			if err != nil {
				return Value{}, FaultNone, err
			}
			return evalViewAt(v.Base, idx%colsN, colsN)
		}
		return Value{}, FaultNone, fmt.Errorf("unknown view kind %v", v.Kind)
	}

	evalPlyCall := func(body ast.Body, parNames []string, parVals []Value, hostCaps []string, bufCaps []LayCapturedBuf) (Value, error) {
		env := &vmEnv{vars: make(map[string]Value, len(parNames)+len(hostCaps)+len(bufCaps))}
		for i, pn := range parNames {
			env.vars[pn] = parVals[i]
		}
		for _, hc := range hostCaps {
			env.vars[layHostCapParam(hc)] = hostEnv[hc]
		}
		for _, bc := range bufCaps {
			rb := bufEnv[bc.BufID]
			av, err := makeLayRuntimeArrayVal(rb)
			if err != nil {
				return Value{}, err
			}
			env.vars[bc.VarName] = attachFaultToValue(av, rb.fault)
		}
		return vm.EvalBody(body, env)
	}

	var execStmts func(stmts []LayStmt) error
	execStmts = func(stmts []LayStmt) error {
		for _, st := range stmts {
			switch st.Kind {
			case LayStmtHost:
				peNames := append([]string(nil), st.HostInVars...)
				peShapes := append([]Shape(nil), st.HostInShapes...)
				for _, bc := range st.HostBufCaps {
					peNames = append(peNames, bc.VarName)
					rb := bufEnv[bc.BufID]
					peShapes = append(peShapes, makeLayRuntimeArrayShape(rb))
				}
				peRes, err := PartialEvalBody(plan.Corpus, ast.Body{Result: st.HostExpr}, false, Shape{}, peNames, peShapes, PEOptions{
					HoistInlineConstArrays:   true,
					ForbidRuntimeBufferLoops: true,
				})
				if err != nil {
					return err
				}
				subVM := NewVM(peRes.Corpus)
				subVM.peKnownConsts = peRes.KnownConsts
				for k, kv := range peRes.KnownConsts {
					subVM.ConstCache[k] = kv
				}
				env := &vmEnv{vars: make(map[string]Value, len(st.HostInVars)+len(st.HostBufCaps))}
				for _, hn := range st.HostInVars {
					env.vars[hn] = hostEnv[hn]
				}
				for _, bc := range st.HostBufCaps {
					rb := bufEnv[bc.BufID]
					av, aErr := makeLayRuntimeArrayVal(rb)
					if aErr != nil {
						return aErr
					}
					env.vars[bc.VarName] = attachFaultToValue(av, rb.fault)
				}
				hv, err := subVM.EvalBody(peRes.Body, env)
				if len(subVM.branchShapeCache) > 0 {
					if vm.branchShapeCache == nil {
						vm.branchShapeCache = make(map[branchShapeKey]branchShapeEntry, len(subVM.branchShapeCache))
					}
					for bk, bv := range subVM.branchShapeCache {
						vm.branchShapeCache[bk] = bv
					}
				}
				if err != nil {
					return err
				}
				stats.RawOps += subVM.DynamicOpCost()
				wantConcrete := DefaultConcreteShape(st.OutHostShape)
				hv = coerceRuntimeValueToShape(hv, wantConcrete)
				hostEnv[st.OutHostVar] = hv

			case LayStmtMatView:
				n, err := evalLayDimConcreteMode(st.OutDim, dimMap, hostEnv, allowZero)
				if err != nil {
					return err
				}
				if n < 0 || (n == 0 && !allowZero) {
					committedStageFault |= FaultOOB
					allocRuntimeBuf(st.OutBufID, &layRuntimeBuf{
						elems:     []Value{makeTypedZeroValue(st.OutElemShape)},
						elemShape: st.OutElemShape,
						fault:     FaultOOB,
					})
					continue
				}
				if n == 0 {
					fm := checkViewsZeroLenFault([]*LayBufView{st.SrcView}, hostEnv)
					committedStageFault |= fm
					consumeViewDRAMAndUses([]*LayBufView{st.SrcView}, nil)
					allocRuntimeBuf(st.OutBufID, &layRuntimeBuf{
						elems:     nil,
						elemShape: st.OutElemShape,
						fault:     fm,
					})
					continue
				}
				stats.Dispatches++
				outElems := make([]Value, n)
				var bufFault FaultMask
				for i := 0; i < n; i++ {
					ev, fm, err := evalViewAt(st.SrcView, i, n)
					if err != nil {
						return err
					}
					outElems[i] = attachFaultToValue(coerceRuntimeValueToShape(ev, st.OutElemShape), fm)
					bufFault |= fm | checkValueNonFiniteFault(outElems[i])
				}
				committedStageFault |= bufFault
				consumeViewDRAMAndUses([]*LayBufView{st.SrcView}, nil)
				eSz, _ := LayElemLayout(st.OutElemShape, TargetMetal)
				stats.DRAMBytesWritten += int64(n) * int64(eSz)
				allocRuntimeBuf(st.OutBufID, &layRuntimeBuf{
					elems:     outElems,
					elemShape: st.OutElemShape,
					fault:     bufFault,
				})

			case LayStmtUnzip:
				n, err := evalLayDimConcreteMode(st.OutDim, dimMap, hostEnv, allowZero)
				if err != nil {
					return err
				}
				k := len(st.UnzipBufIDs)
				if n < 0 || (n == 0 && !allowZero) {
					committedStageFault |= FaultOOB
					for j := 0; j < k; j++ {
						allocRuntimeBuf(st.UnzipBufIDs[j], &layRuntimeBuf{
							elems:     []Value{makeTypedZeroValue(st.UnzipElemShapes[j])},
							elemShape: st.UnzipElemShapes[j],
							fault:     FaultOOB,
						})
					}
					continue
				}
				if n == 0 {
					fm := checkViewsZeroLenFault([]*LayBufView{st.SrcView}, hostEnv)
					committedStageFault |= fm
					consumeViewDRAMAndUses([]*LayBufView{st.SrcView}, nil)
					for j := 0; j < k; j++ {
						allocRuntimeBuf(st.UnzipBufIDs[j], &layRuntimeBuf{
							elems:     nil,
							elemShape: st.UnzipElemShapes[j],
							fault:     fm,
						})
					}
					continue
				}
				stats.Dispatches++
				outSlices := make([][]Value, k)
				for j := 0; j < k; j++ {
					outSlices[j] = make([]Value, n)
				}
				var bufFault FaultMask
				for i := 0; i < n; i++ {
					ev, fm, err := evalViewAt(st.SrcView, i, n)
					if err != nil {
						return err
					}
					parts := unpackTupleSlotsVM(ev, k)
					for j := 0; j < k; j++ {
						pv := coerceRuntimeValueToShape(parts[j], st.UnzipElemShapes[j])
						elFault := fm | collectValueFaultBits(pv) | checkValueNonFiniteFault(pv)
						outSlices[j][i] = attachFaultToValue(pv, elFault)
						bufFault |= elFault
					}
				}
				committedStageFault |= bufFault
				consumeViewDRAMAndUses([]*LayBufView{st.SrcView}, nil)
				for j := 0; j < k; j++ {
					eSz, _ := LayElemLayout(st.UnzipElemShapes[j], TargetMetal)
					stats.DRAMBytesWritten += int64(n) * int64(eSz)
					allocRuntimeBuf(st.UnzipBufIDs[j], &layRuntimeBuf{
						elems:     outSlices[j],
						elemShape: st.UnzipElemShapes[j],
						fault:     bufFault,
					})
				}

			case LayStmtCollect:
				n, err := evalLayDimConcreteMode(st.OutDim, dimMap, hostEnv, allowZero)
				if err != nil {
					return err
				}
				if n < 0 || (n == 0 && !allowZero) {
					committedStageFault |= FaultOOB
					allocRuntimeBuf(st.OutBufID, &layRuntimeBuf{
						elems:     []Value{makeTypedZeroValue(st.OutElemShape)},
						elemShape: st.OutElemShape,
						fault:     FaultOOB,
					})
					continue
				}
				if n == 0 {
					fm := checkViewsZeroLenFault(st.Views, hostEnv)
					committedStageFault |= fm
					consumeViewDRAMAndUses(st.Views, st.BufCaps)
					allocRuntimeBuf(st.OutBufID, &layRuntimeBuf{
						elems:     nil,
						elemShape: st.OutElemShape,
						fault:     fm,
					})
					continue
				}
				parShapes := make([]Shape, len(st.Views))
				for i, vw := range st.Views {
					parShapes[i] = DefaultConcreteShape(vw.ElemShape)
				}
				peNames, peShapes := buildConcreteVMPEParams(st.BlockPars, parShapes, st.HostCaps, st.HostCapShapes, st.BufCaps, bufEnv)
				retSh := st.OutElemShape
				peRes, err := PartialEvalBody(plan.Corpus, st.PlyBody, false, Shape{}, peNames, peShapes, PEOptions{
					HoistInlineConstArrays:   true,
					ReturnShape:              &retSh,
					ForbidRuntimeBufferLoops: true,
				})
				if err != nil {
					return err
				}
				subVM := NewVM(peRes.Corpus)
				subVM.peKnownConsts = peRes.KnownConsts
				for k, kv := range peRes.KnownConsts {
					subVM.ConstCache[k] = kv
				}

				stats.Dispatches++
				outElems := make([]Value, n)
				var bufFault FaultMask
				parVals := make([]Value, len(st.Views))
				for i := 0; i < n; i++ {
					var inFault FaultMask
					for j, vw := range st.Views {
						ev, fm, err := evalViewAt(vw, i, n)
						if err != nil {
							return err
						}
						parVals[j] = attachFaultToValue(ev, fm)
						inFault |= fm
					}
					env := &vmEnv{vars: make(map[string]Value, len(st.BlockPars)+len(st.HostCaps)+len(st.BufCaps))}
					for j, bp := range st.BlockPars {
						env.vars[bp] = parVals[j]
					}
					for _, hc := range st.HostCaps {
						env.vars[layHostCapParam(hc)] = hostEnv[hc]
					}
					for _, bc := range st.BufCaps {
						rb := bufEnv[bc.BufID]
						av, aErr := makeLayRuntimeArrayVal(rb)
						if aErr != nil {
							return aErr
						}
						env.vars[bc.VarName] = attachFaultToValue(av, rb.fault)
					}
					resV, err := subVM.EvalBody(peRes.Body, env)
					if err != nil {
						return err
					}
					resV = coerceRuntimeValueToShape(resV, st.OutElemShape)
					elFault := inFault | collectValueFaultBits(resV) | checkValueNonFiniteFault(resV)
					outElems[i] = attachFaultToValue(resV, elFault)
					bufFault |= elFault
				}
				_ = evalPlyCall
				stats.RawOps += subVM.DynamicOpCost()
				consumeViewDRAMAndUses(st.Views, st.BufCaps)
				eSz, _ := LayElemLayout(st.OutElemShape, TargetMetal)
				stats.DRAMBytesWritten += int64(n) * int64(eSz)
				committedStageFault |= bufFault
				allocRuntimeBuf(st.OutBufID, &layRuntimeBuf{
					elems:     outElems,
					elemShape: st.OutElemShape,
					fault:     bufFault,
				})

			case LayStmtInject:
				outV, err := execLayVMInject(plan.Corpus, st, dimMap, hostEnv, bufEnv, evalViewAt, &stats, updatePeak, consumeViewDRAMAndUses)
				if err != nil {
					return err
				}
				committedStageFault |= collectValueFaultBits(outV)
				hostEnv[st.OutHostVar] = outV

			case LayStmtReduce2D:
				rb, err := execLayVMReduce2D(plan.Corpus, st, dimMap, hostEnv, bufEnv, evalViewAt, &stats, updatePeak, consumeViewDRAMAndUses)
				if err != nil {
					return err
				}
				committedStageFault |= rb.fault
				allocRuntimeBuf(st.OutBufID, rb)

			case LayStmtScatterAdd:
				rb, err := execLayVMScatterAdd(plan.Corpus, st, dimMap, hostEnv, bufEnv, allowZero, evalViewAt, &stats, updatePeak, consumeViewDRAMAndUses, consumePhysBufUse)
				if err != nil {
					return err
				}
				committedStageFault |= rb.fault
				allocRuntimeBuf(st.OutBufID, rb)

			case LayStmtIf:
				condV := hostEnv[st.CondHostVar]
				condFault := collectValueFaultBits(condV)
				committedStageFault |= condFault
				if condV.Bool {
					if err := execStmts(st.ThenStmts); err != nil {
						return err
					}
					for _, bs := range st.BranchSlots {
						if bs.IsBuf {
							src := bufEnv[bs.ThenID]
							allocRuntimeBuf(bs.OutID, &layRuntimeBuf{
								elems:     src.elems,
								elemShape: bs.ElemShape,
								fault:     src.fault | condFault,
							})
						} else {
							hostEnv[bs.OutID] = attachFaultToValue(hostEnv[bs.ThenID], condFault)
						}
					}
				} else {
					if err := execStmts(st.ElseStmts); err != nil {
						return err
					}
					for _, bs := range st.BranchSlots {
						if bs.IsBuf {
							src := bufEnv[bs.ElseID]
							allocRuntimeBuf(bs.OutID, &layRuntimeBuf{
								elems:     src.elems,
								elemShape: bs.ElemShape,
								fault:     src.fault | condFault,
							})
						} else {
							hostEnv[bs.OutID] = attachFaultToValue(hostEnv[bs.ElseID], condFault)
						}
					}
				}

			case LayStmtLuSolve:
				aRB := bufEnv[st.LuMatBufID]
				bRB := bufEnv[st.LuRhsBufID]
				n := len(bRB.elems)
				if len(aRB.elems) != n*n {
					return fmt.Errorf("Solver.luSolve dimension mismatch: aMat has %d elems, rhs has %d", len(aRB.elems), n)
				}
				stats.Dispatches++
				stats.DRAMBytesRead += int64(n*n+n) * 8
				stats.DRAMBytesWritten += int64(n) * 8
				updatePeak(int64(n*n)*8 + int64(n)*4)
				aVals, aFlt := extractF64Slice(aRB)
				bVals, bFlt := extractF64Slice(bRB)
				inFlt := aFlt | bFlt
				var xVals []float64
				var solveFlt FaultMask
				lu, perm, fFlt := luFactorDouble(aVals, n)
				solveFlt |= fFlt
				if fFlt == FaultNone {
					var sFlt FaultMask
					xVals, sFlt = luSolveFactoredDouble(lu, perm, bVals, n, false)
					solveFlt |= sFlt
				} else {
					xVals = make([]float64, n)
				}
				outFlt := inFlt | solveFlt
				committedStageFault |= outFlt
				allocRuntimeBuf(st.OutBufID, makeF64RuntimeBuf(xVals, outFlt))
				consumePhysBufUse(st.LuMatBufID)
				consumePhysBufUse(st.LuRhsBufID)

			case LayStmtLuFactor:
				aRB := bufEnv[st.LuMatBufID]
				n, err := evalLayDimConcreteMode(st.LuDim, dimMap, hostEnv, allowZero)
				if err != nil {
					return err
				}
				if len(aRB.elems) != n*n {
					return fmt.Errorf("Solver.luFactor dimension mismatch: aMat has %d elems, N=%d", len(aRB.elems), n)
				}
				stats.Dispatches++
				stats.DRAMBytesRead += int64(n*n) * 8
				stats.DRAMBytesWritten += int64(n*n)*8 + int64(n)*4
				aVals, aFlt := extractF64Slice(aRB)
				luVals, permVals, fFlt := luFactorDouble(aVals, n)
				outFlt := aFlt | fFlt
				committedStageFault |= outFlt
				allocRuntimeBuf(st.OutBufID, makeF64RuntimeBuf(luVals, outFlt))
				allocRuntimeBuf(st.LuOutPivBufID, makeI32RuntimeBuf(permVals, outFlt))
				consumePhysBufUse(st.LuMatBufID)

			case LayStmtLuSolveFactored:
				luRB := bufEnv[st.LuMatBufID]
				pivRB := bufEnv[st.LuPivBufID]
				bRB := bufEnv[st.LuRhsBufID]
				n := len(bRB.elems)
				if len(luRB.elems) != n*n || len(pivRB.elems) != n {
					return fmt.Errorf("Solver.luSolveFactored dimension mismatch: lu=%d piv=%d rhs=%d", len(luRB.elems), len(pivRB.elems), n)
				}
				stats.Dispatches++
				stats.DRAMBytesRead += int64(n*n+n)*8 + int64(n)*4
				stats.DRAMBytesWritten += int64(n) * 8
				luVals, luFlt := extractF64Slice(luRB)
				pivVals, pivFlt := extractI32Slice(pivRB)
				bVals, bFlt := extractF64Slice(bRB)
				inFlt := luFlt | pivFlt | bFlt
				xVals, sFlt := luSolveFactoredDouble(luVals, pivVals, bVals, n, st.LuTranspose)
				outFlt := inFlt | sFlt
				committedStageFault |= outFlt
				allocRuntimeBuf(st.OutBufID, makeF64RuntimeBuf(xVals, outFlt))
				consumePhysBufUse(st.LuMatBufID)
				consumePhysBufUse(st.LuPivBufID)
				consumePhysBufUse(st.LuRhsBufID)

			case LayStmtKrylov:
				bRB := bufEnv[st.KrylovRhsBufID]
				x0RB := bufEnv[st.KrylovX0BufID]
				n := len(bRB.elems)
				if len(x0RB.elems) != n {
					return fmt.Errorf("Krylov solver dimension mismatch: rhs=%d x0=%d", n, len(x0RB.elems))
				}
				tolV := hostEnv[st.KrylovTolHostVar]
				maxV := hostEnv[st.KrylovMaxItersHostVar]
				tol := tolV.AsF64()
				maxIters := int(maxV.I32)
				tolFlt := collectValueFaultBits(tolV)
				maxFlt := collectValueFaultBits(maxV)
				bVals, bFlt := extractF64Slice(bRB)
				x0Vals, x0Flt := extractF64Slice(x0RB)
				inFlt := bRB.fault | x0RB.fault | tolFlt | maxFlt | bFlt | x0Flt
				opDefs := collectLayBufDefs(st.KrylovOpStmts)
				preDefs := collectLayBufDefs(st.KrylovPreStmts)
				opOuter := collectLayOuterBufReads(st.KrylovOpStmts, opDefs, map[string]bool{st.KrylovOpInBufID: true})
				preOuter := collectLayOuterBufReads(st.KrylovPreStmts, preDefs, map[string]bool{st.KrylovPreInBufID: true})
				opInnerUses := countLayBufferReads(st.KrylovOpStmts)
				preInnerUses := countLayBufferReads(st.KrylovPreStmts)
				releaseKrylovOuter := func() {
					consumePhysBufUse(st.KrylovRhsBufID)
					consumePhysBufUse(st.KrylovX0BufID)
					for _, bid := range opOuter {
						consumePhysBufUse(bid)
					}
					for _, bid := range preOuter {
						consumePhysBufUse(bid)
					}
				}

				if n == 0 {
					committedStageFault |= inFlt
					allocRuntimeBuf(st.OutBufID, makeTypedFloatRuntimeBuf(nil, st.KrylovElemShape, inFlt))
					releaseKrylovOuter()
					break
				}
				eSz, _ := LayElemLayout(st.KrylovElemShape, TargetMetal)
				scratchVecs := int64(6)
				if st.KrylovIsBiCGSTAB {
					scratchVecs = 8
				}
				updatePeak(scratchVecs * int64(n) * int64(eSz))

				applySub := func(inBufID string, subStmts []LayStmt, outBufID string, innerDefs map[string]bool, innerUses map[string]int, vec []float64) ([]float64, FaultMask, error) {
					bufEnv[inBufID] = makeTypedFloatRuntimeBuf(vec, st.KrylovElemShape, FaultNone)
					savedUses := bufRemainingUses
					iterUses := make(map[string]int, len(innerDefs))
					for id := range innerDefs {
						iterUses[id] = innerUses[id]
					}
					bufRemainingUses = iterUses
					prevCommitted := committedStageFault
					committedStageFault = FaultNone
					execErr := execStmts(subStmts)
					stepStageFlt := committedStageFault
					committedStageFault = prevCommitted | stepStageFlt
					bufRemainingUses = savedUses
					if execErr != nil {
						for id := range innerDefs {
							releaseIntermediateBuf(id)
						}
						return nil, FaultNone, execErr
					}
					outRB := bufEnv[outBufID]
					vals, flt := extractF64Slice(outRB)
					for id := range innerDefs {
						releaseIntermediateBuf(id)
					}
					stepFlt := stepStageFlt | flt
					committedStageFault |= stepFlt
					return vals, stepFlt, nil
				}
				applyOp := func(vec []float64) ([]float64, FaultMask, error) {
					return applySub(st.KrylovOpInBufID, st.KrylovOpStmts, st.KrylovOpOutBufID, opDefs, opInnerUses, vec)
				}
				applyPre := func(vec []float64) ([]float64, FaultMask, error) {
					return applySub(st.KrylovPreInBufID, st.KrylovPreStmts, st.KrylovPreOutBufID, preDefs, preInnerUses, vec)
				}

				var xOut []float64
				var kFlt FaultMask
				skipSolve := (tolFlt|maxFlt) != FaultNone || sliceHasNonFinite(bVals) || sliceHasNonFinite(x0Vals)
				if skipSolve {
					xOut = make([]float64, n)
				} else if math.IsNaN(tol) || math.IsInf(tol, 0) || tol < 0.0 || maxIters < 0 {
					xOut = make([]float64, n)
					kFlt = FaultNoConverge
				} else if !st.KrylovIsBiCGSTAB {
					var err error
					xOut, kFlt, err = runKrylovPCGDouble(bVals, x0Vals, tol, maxIters, applyOp, applyPre)
					if err != nil {
						return err
					}
				} else {
					var err error
					xOut, kFlt, err = runKrylovBiCGSTABDouble(bVals, x0Vals, tol, maxIters, applyOp, applyPre)
					if err != nil {
						return err
					}
				}
				outFlt := inFlt | kFlt
				committedStageFault |= outFlt
				allocRuntimeBuf(st.OutBufID, makeTypedFloatRuntimeBuf(xOut, st.KrylovElemShape, outFlt))
				releaseKrylovOuter()

			case LayStmtConverge:
				tolV := hostEnv[st.ConvTolHostVar]
				maxV := hostEnv[st.ConvMaxItersHostVar]
				tol := tolV.AsF64()
				maxIters := int(maxV.I32)
				paramFlt := collectValueFaultBits(tolV) | collectValueFaultBits(maxV)
				hostInitFlt := paramFlt
				var bufInitFlt FaultMask
				convInIDs := map[string]bool{}
				for _, sl := range st.ConvSlots {
					if sl.IsBuf {
						convInIDs[sl.InID] = true
						src := bufEnv[sl.InitID]
						bufInitFlt |= src.fault
						cpElems := append([]Value(nil), src.elems...)
						bufEnv[sl.InID] = &layRuntimeBuf{elems: cpElems, elemShape: sl.ElemShape, fault: src.fault}
					} else {
						hv := hostEnv[sl.InitID]
						hostInitFlt |= collectValueFaultBits(hv)
						hostEnv[sl.InID] = hv
					}
				}
				convFlt := hostInitFlt | bufInitFlt
				allConvStmts := st.convAllStepStmts()
				stepDefs := collectLayBufDefs(allConvStmts)
				stepOuter := collectLayOuterBufReads(allConvStmts, stepDefs, convInIDs)
				stepInnerUses := countLayBufferReads(allConvStmts)
				if st.ConvIsSolves {
					if paramFlt == FaultNone {
						if math.IsNaN(tol) || math.IsInf(tol, 0) || tol < 0.0 || maxIters <= 0 {
							convFlt |= FaultNoConverge
						} else if hostInitFlt&(FaultNonFinite|FaultNoConverge) == 0 {
							savedUses := bufRemainingUses
							iterUses := make(map[string]int, len(stepDefs))
							for id := range stepDefs {
								iterUses[id] = stepInnerUses[id]
							}
							bufRemainingUses = iterUses
							prevCommitted := committedStageFault
							committedStageFault = FaultNone
							execErr := execStmts(allConvStmts)
							stepFlt := committedStageFault
							committedStageFault = prevCommitted | stepFlt
							bufRemainingUses = savedUses
							if execErr != nil {
								for id := range stepDefs {
									releaseIntermediateBuf(id)
								}
								return execErr
							}
							for _, sl := range st.ConvSlots {
								if sl.IsBuf {
									if nxt := bufEnv[sl.NextID]; nxt != nil {
										stepFlt |= nxt.fault
									}
								} else {
									stepFlt |= collectValueFaultBits(hostEnv[sl.NextID])
								}
							}
							for id := range stepDefs {
								releaseIntermediateBuf(id)
							}
							if stepFlt != FaultNone {
								convFlt |= stepFlt
							} else {
								resV := hostEnv[st.ConvResHostVar]
								resFlt := collectValueFaultBits(resV)
								relRes := resV.AsF64()
								convFlt |= resFlt
								if math.IsNaN(relRes) || math.IsInf(relRes, 0) {
									convFlt |= FaultNonFinite | FaultNoConverge
								} else if resFlt == FaultNone && !(relRes <= tol) {
									convFlt |= FaultNoConverge
								}
							}
						}
					}
				} else {
					converged := false
					if math.IsNaN(tol) || math.IsInf(tol, 0) || tol < 0.0 || maxIters < 0 {
						convFlt |= FaultNoConverge
					} else if hostInitFlt&(FaultNonFinite|FaultNoConverge) == 0 {
						for iter := 0; iter < maxIters; iter++ {
							savedUses := bufRemainingUses
							iterUses := make(map[string]int, len(stepDefs))
							for id := range stepDefs {
								iterUses[id] = stepInnerUses[id]
							}
							bufRemainingUses = iterUses
							prevCommitted := committedStageFault
							committedStageFault = FaultNone
							execErr := execStmts(allConvStmts)
							stepFlt := committedStageFault
							committedStageFault = prevCommitted | stepFlt
							bufRemainingUses = savedUses
							if execErr != nil {
								for id := range stepDefs {
									releaseIntermediateBuf(id)
								}
								return execErr
							}
							if stepFlt != FaultNone {
								convFlt |= stepFlt
								for id := range stepDefs {
									releaseIntermediateBuf(id)
								}
								break
							}
							resV := hostEnv[st.ConvResHostVar]
							resFlt := collectValueFaultBits(resV)
							relRes := resV.AsF64()
							nextBufs := make([]*layRuntimeBuf, len(st.ConvSlots))
							nextHosts := make([]Value, len(st.ConvSlots))
							for i, sl := range st.ConvSlots {
								if sl.IsBuf {
									nxt := bufEnv[sl.NextID]
									convFlt |= nxt.fault
									nextBufs[i] = &layRuntimeBuf{elems: append([]Value(nil), nxt.elems...), elemShape: sl.ElemShape, fault: nxt.fault}
								} else {
									nv := hostEnv[sl.NextID]
									convFlt |= collectValueFaultBits(nv)
									nextHosts[i] = nv
								}
							}
							for id := range stepDefs {
								releaseIntermediateBuf(id)
							}
							for i, sl := range st.ConvSlots {
								if sl.IsBuf {
									bufEnv[sl.InID] = nextBufs[i]
								} else {
									hostEnv[sl.InID] = nextHosts[i]
								}
							}
							convFlt |= resFlt
							if math.IsNaN(relRes) || math.IsInf(relRes, 0) {
								convFlt |= FaultNonFinite | FaultNoConverge
								break
							}
							if resFlt == FaultNone && relRes <= tol {
								converged = true
								break
							}
						}
						if !converged {
							convFlt |= FaultNoConverge
						}
					}
				}
				committedStageFault |= convFlt
				for _, sl := range st.ConvSlots {
					if sl.IsBuf {
						cur := bufEnv[sl.InID]
						allocRuntimeBuf(sl.OutID, &layRuntimeBuf{
							elems:     append([]Value(nil), cur.elems...),
							elemShape: sl.ElemShape,
							fault:     cur.fault | convFlt,
						})
						consumePhysBufUse(sl.InitID)
					} else {
						hostEnv[sl.OutID] = attachFaultToValue(hostEnv[sl.InID], convFlt)
					}
				}
				for _, bid := range stepOuter {
					consumePhysBufUse(bid)
				}

			case LayStmtEvolve:
				stepsV := hostEnv[st.EvolveStepsHostVar]
				steps := int(stepsV.I32)
				hostInitFlt := collectValueFaultBits(stepsV)
				var bufInitFlt FaultMask
				evInIDs := map[string]bool{}
				for _, sl := range st.EvolveSlots {
					if sl.IsBuf {
						evInIDs[sl.InID] = true
						src := bufEnv[sl.InitID]
						bufInitFlt |= src.fault
						cpElems := append([]Value(nil), src.elems...)
						bufEnv[sl.InID] = &layRuntimeBuf{elems: cpElems, elemShape: sl.ElemShape, fault: src.fault}
					} else {
						hv := hostEnv[sl.InitID]
						hostInitFlt |= collectValueFaultBits(hv)
						hostEnv[sl.InID] = hv
					}
				}
				evFlt := hostInitFlt | bufInitFlt
				hasAnchors := len(st.EvolveAnchorBufIDs) == len(st.EvolveSlots) && len(st.EvolveAnchorBufIDs) > 0
				C := st.EvolveCheckpoints
				if C < 1 {
					C = 1
				}
				var anchorElems [][]Value
				if hasAnchors {
					anchorElems = make([][]Value, len(st.EvolveSlots))
					for i, sl := range st.EvolveSlots {
						if sl.IsBuf {
							cur := bufEnv[sl.InID]
							n := len(cur.elems)
							buf := make([]Value, C*n)
							for k := 0; k < C; k++ {
								copy(buf[k*n:(k+1)*n], cur.elems)
							}
							anchorElems[i] = buf
						} else {
							hv := hostEnv[sl.InID]
							buf := make([]Value, C)
							for k := 0; k < C; k++ {
								buf[k] = hv
							}
							anchorElems[i] = buf
						}
					}
				}
				stepDefs := collectLayBufDefs(st.EvolveStepStmts)
				stepOuter := collectLayOuterBufReads(st.EvolveStepStmts, stepDefs, evInIDs)
				stepInnerUses := countLayBufferReads(st.EvolveStepStmts)
				if steps < 0 {
					evFlt |= FaultOOB
				} else if steps > 0 && hostInitFlt&(FaultNonFinite|FaultOOB|FaultDivZero|FaultDomain|FaultNoConverge) == 0 {
					numAnchors := C
					if steps < numAnchors {
						numAnchors = steps
					}
					nextAnchor := 0
					for iter := 0; iter < steps; iter++ {
						if hasAnchors && nextAnchor < numAnchors && iter == (nextAnchor*steps)/numAnchors {
							for i, sl := range st.EvolveSlots {
								if sl.IsBuf {
									cur := bufEnv[sl.InID]
									n := len(cur.elems)
									copy(anchorElems[i][nextAnchor*n:(nextAnchor+1)*n], cur.elems)
								} else {
									anchorElems[i][nextAnchor] = hostEnv[sl.InID]
								}
							}
							nextAnchor++
						}
						savedUses := bufRemainingUses
						iterUses := make(map[string]int, len(stepDefs))
						for id := range stepDefs {
							iterUses[id] = stepInnerUses[id]
						}
						bufRemainingUses = iterUses
						prevCommitted := committedStageFault
						committedStageFault = FaultNone
						execErr := execStmts(st.EvolveStepStmts)
						stepFlt := committedStageFault
						committedStageFault = prevCommitted | stepFlt
						bufRemainingUses = savedUses
						if execErr != nil {
							for id := range stepDefs {
								releaseIntermediateBuf(id)
							}
							return execErr
						}
						if stepFlt != FaultNone {
							evFlt |= stepFlt
							for id := range stepDefs {
								releaseIntermediateBuf(id)
							}
							break
						}
						nextBufs := make([]*layRuntimeBuf, len(st.EvolveSlots))
						nextHosts := make([]Value, len(st.EvolveSlots))
						for i, sl := range st.EvolveSlots {
							if sl.IsBuf {
								nxt := bufEnv[sl.NextID]
								evFlt |= nxt.fault
								nextBufs[i] = &layRuntimeBuf{elems: append([]Value(nil), nxt.elems...), elemShape: sl.ElemShape, fault: nxt.fault}
							} else {
								nv := hostEnv[sl.NextID]
								evFlt |= collectValueFaultBits(nv)
								nextHosts[i] = nv
							}
						}
						for id := range stepDefs {
							releaseIntermediateBuf(id)
						}
						for i, sl := range st.EvolveSlots {
							if sl.IsBuf {
								bufEnv[sl.InID] = nextBufs[i]
							} else {
								hostEnv[sl.InID] = nextHosts[i]
							}
						}
					}
				}
				committedStageFault |= evFlt
				for i, sl := range st.EvolveSlots {
					if sl.IsBuf {
						cur := bufEnv[sl.InID]
						allocRuntimeBuf(sl.OutID, &layRuntimeBuf{
							elems:     append([]Value(nil), cur.elems...),
							elemShape: sl.ElemShape,
							fault:     cur.fault | evFlt,
						})
						if hasAnchors {
							allocRuntimeBuf(st.EvolveAnchorBufIDs[i], &layRuntimeBuf{
								elems:     anchorElems[i],
								elemShape: sl.ElemShape,
								fault:     evFlt,
							})
						}
						consumePhysBufUse(sl.InitID)
					} else {
						hostEnv[sl.OutID] = attachFaultToValue(hostEnv[sl.InID], evFlt)
						if hasAnchors {
							allocRuntimeBuf(st.EvolveAnchorBufIDs[i], &layRuntimeBuf{
								elems:     anchorElems[i],
								elemShape: sl.HostShape,
								fault:     evFlt,
							})
						}
					}
				}
				for _, bid := range stepOuter {
					consumePhysBufUse(bid)
				}

			case LayStmtEvolveBwd:
				stepsV := hostEnv[st.EvolveStepsHostVar]
				steps := int(stepsV.I32)
				ebFlt := collectValueFaultBits(stepsV)
				C := st.EvolveCheckpoints
				if C < 1 {
					C = 1
				}
				primalInIDs := map[string]bool{}
				for _, sl := range st.EvolveSlots {
					if sl.IsBuf {
						primalInIDs[sl.InID] = true
					}
				}
				cotInIDs := map[string]bool{}
				for _, sl := range st.EvolveBwdCotSlots {
					if sl.IsBuf {
						cotInIDs[sl.InID] = true
						src := bufEnv[sl.InitID]
						ebFlt |= src.fault
						bufEnv[sl.InID] = &layRuntimeBuf{elems: append([]Value(nil), src.elems...), elemShape: sl.ElemShape, fault: src.fault}
					} else {
						hv := hostEnv[sl.InitID]
						ebFlt |= collectValueFaultBits(hv)
						hostEnv[sl.InID] = hv
					}
				}
				// Zero-initialize outer parameter cotangent accumulators:
				outerAccBufs := make([][]Value, len(st.EvolveBwdOuterSlots))
				outerAccHosts := make([]Value, len(st.EvolveBwdOuterSlots))
				for i, sl := range st.EvolveBwdOuterSlots {
					if sl.IsBuf {
						n, err := evalLayDimConcreteMode(sl.Dim, dimMap, hostEnv, allowZero)
						if err != nil {
							return err
						}
						if n < 0 {
							ebFlt |= FaultOOB
							n = 0
						}
						z := makeTypedZeroValue(sl.ElemShape)
						arr := make([]Value, n)
						for j := 0; j < n; j++ {
							arr[j] = z
						}
						outerAccBufs[i] = arr
					} else {
						outerAccHosts[i] = makeTypedZeroValue(sl.HostShape)
					}
				}
				// Check anchor buffer fault bits (read-only):
				for _, aid := range st.EvolveAnchorBufIDs {
					if arb, ok := bufEnv[aid]; ok {
						ebFlt |= arb.fault
					}
				}

				fwdDefs := collectLayBufDefs(st.EvolveStepStmts)
				fwdInnerUses := countLayBufferReads(st.EvolveStepStmts)
				bwdDefs := collectLayBufDefs(st.EvolveBwdStepStmts)
				bwdInnerUses := countLayBufferReads(st.EvolveBwdStepStmts)
				bwdLocalIn := map[string]bool{}
				for id := range primalInIDs {
					bwdLocalIn[id] = true
				}
				for id := range cotInIDs {
					bwdLocalIn[id] = true
				}
				outerReadsSet := map[string]bool{}
				for _, bid := range collectLayOuterBufReads(st.EvolveStepStmts, fwdDefs, primalInIDs) {
					outerReadsSet[bid] = true
				}
				for _, bid := range collectLayOuterBufReads(st.EvolveBwdStepStmts, bwdDefs, bwdLocalIn) {
					outerReadsSet[bid] = true
				}

				type vmEvolveSnap struct {
					bufs  [][]Value
					hosts []Value
				}
				loadAnchor := func(k int) vmEvolveSnap {
					sn := vmEvolveSnap{
						bufs:  make([][]Value, len(st.EvolveSlots)),
						hosts: make([]Value, len(st.EvolveSlots)),
					}
					for i, sl := range st.EvolveSlots {
						arb := bufEnv[st.EvolveAnchorBufIDs[i]]
						if sl.IsBuf {
							n := len(arb.elems) / C
							cp := make([]Value, n)
							copy(cp, arb.elems[k*n:(k+1)*n])
							sn.bufs[i] = cp
						} else {
							sn.hosts[i] = arb.elems[k]
						}
					}
					return sn
				}
				installPrimal := func(sn vmEvolveSnap) {
					for i, sl := range st.EvolveSlots {
						if sl.IsBuf {
							bufEnv[sl.InID] = &layRuntimeBuf{elems: append([]Value(nil), sn.bufs[i]...), elemShape: sl.ElemShape}
						} else {
							hostEnv[sl.InID] = sn.hosts[i]
						}
					}
				}
				capturePrimal := func() vmEvolveSnap {
					sn := vmEvolveSnap{
						bufs:  make([][]Value, len(st.EvolveSlots)),
						hosts: make([]Value, len(st.EvolveSlots)),
					}
					for i, sl := range st.EvolveSlots {
						if sl.IsBuf {
							sn.bufs[i] = append([]Value(nil), bufEnv[sl.InID].elems...)
						} else {
							sn.hosts[i] = hostEnv[sl.InID]
						}
					}
					return sn
				}
				runOneFwd := func() (bool, error) {
					savedUses := bufRemainingUses
					iterUses := make(map[string]int, len(fwdDefs))
					for id := range fwdDefs {
						iterUses[id] = fwdInnerUses[id]
					}
					bufRemainingUses = iterUses
					prevCommitted := committedStageFault
					committedStageFault = FaultNone
					execErr := execStmts(st.EvolveStepStmts)
					stepFlt := committedStageFault
					committedStageFault = prevCommitted | stepFlt
					bufRemainingUses = savedUses
					if execErr != nil {
						for id := range fwdDefs {
							releaseIntermediateBuf(id)
						}
						return false, execErr
					}
					if stepFlt != FaultNone {
						ebFlt |= stepFlt
						for id := range fwdDefs {
							releaseIntermediateBuf(id)
						}
						return false, nil
					}
					nextB := make([]*layRuntimeBuf, len(st.EvolveSlots))
					nextH := make([]Value, len(st.EvolveSlots))
					for i, sl := range st.EvolveSlots {
						if sl.IsBuf {
							nxt := bufEnv[sl.NextID]
							ebFlt |= nxt.fault
							nextB[i] = &layRuntimeBuf{elems: append([]Value(nil), nxt.elems...), elemShape: sl.ElemShape, fault: nxt.fault}
						} else {
							nv := hostEnv[sl.NextID]
							ebFlt |= collectValueFaultBits(nv)
							nextH[i] = nv
						}
					}
					for id := range fwdDefs {
						releaseIntermediateBuf(id)
					}
					for i, sl := range st.EvolveSlots {
						if sl.IsBuf {
							bufEnv[sl.InID] = nextB[i]
						} else {
							hostEnv[sl.InID] = nextH[i]
						}
					}
					return true, nil
				}

				// Account for transient O(checkpoints) replay scratch ring:
				var snapBytes int64
				for i, sl := range st.EvolveSlots {
					if sl.IsBuf {
						eSz, _ := LayElemLayout(sl.ElemShape, TargetC)
						n := len(bufEnv[st.EvolveAnchorBufIDs[i]].elems) / C
						snapBytes += int64(n) * int64(eSz)
					}
				}
				updatePeak(int64(C) * snapBytes)

				if steps < 0 {
					ebFlt |= FaultOOB
				} else if steps > 0 {
					numAnchors := C
					if steps < numAnchors {
						numAnchors = steps
					}
					scratch := make([]vmEvolveSnap, C)
					snapStep := make([]int, C)
					failed := false
					for seg := numAnchors - 1; seg >= 0 && !failed; seg-- {
						segStart := (seg * steps) / numAnchors
						segEnd := steps
						if seg+1 < numAnchors {
							segEnd = ((seg + 1) * steps) / numAnchors
						}
						top := 0
						scratch[0] = loadAnchor(seg)
						snapStep[0] = segStart

						for t := segEnd - 1; t >= segStart && !failed; t-- {
							for top > 0 && snapStep[top] > t {
								top--
							}
							loaded := false
							for snapStep[top] < t && !failed {
								cur := snapStep[top]
								rem := t - cur
								freeSlots := (C - 1) - top
								if freeSlots <= 0 || rem <= 1 {
									installPrimal(scratch[top])
									for step := cur; step < t; step++ {
										ok, fErr := runOneFwd()
										if fErr != nil {
											return fErr
										}
										if !ok {
											failed = true
											break
										}
									}
									loaded = true
									break
								}
								adv := revolveOptAdvance(rem, freeSlots)
								installPrimal(scratch[top])
								for step := 0; step < adv; step++ {
									ok, fErr := runOneFwd()
									if fErr != nil {
										return fErr
									}
									if !ok {
										failed = true
										break
									}
								}
								if failed {
									break
								}
								top++
								scratch[top] = capturePrimal()
								snapStep[top] = cur + adv
							}
							if failed {
								break
							}
							if !loaded {
								installPrimal(scratch[top])
							}
							// Run single-step backward VJP at `state[t]` (now in `EvolveSlots.InID`):
							savedUses := bufRemainingUses
							iterUses := make(map[string]int, len(bwdDefs))
							for id := range bwdDefs {
								iterUses[id] = bwdInnerUses[id]
							}
							bufRemainingUses = iterUses
							prevCommitted := committedStageFault
							committedStageFault = FaultNone
							bwdErr := execStmts(st.EvolveBwdStepStmts)
							stepFlt := committedStageFault
							committedStageFault = prevCommitted | stepFlt
							bufRemainingUses = savedUses
							if bwdErr != nil {
								for id := range bwdDefs {
									releaseIntermediateBuf(id)
								}
								return bwdErr
							}
							if stepFlt != FaultNone {
								ebFlt |= stepFlt
								for id := range bwdDefs {
									releaseIntermediateBuf(id)
								}
								failed = true
								break
							}
							nextCotB := make([]*layRuntimeBuf, len(st.EvolveBwdCotSlots))
							nextCotH := make([]Value, len(st.EvolveBwdCotSlots))
							for i, sl := range st.EvolveBwdCotSlots {
								if sl.IsBuf {
									nxt := bufEnv[sl.NextID]
									ebFlt |= nxt.fault
									nextCotB[i] = &layRuntimeBuf{elems: append([]Value(nil), nxt.elems...), elemShape: sl.ElemShape, fault: nxt.fault}
								} else {
									nv := hostEnv[sl.NextID]
									ebFlt |= collectValueFaultBits(nv)
									nextCotH[i] = nv
								}
							}
							for i, sl := range st.EvolveBwdOuterSlots {
								if sl.IsBuf {
									nxt := bufEnv[sl.NextID]
									ebFlt |= nxt.fault
									acc := outerAccBufs[i]
									for j := 0; j < len(acc) && j < len(nxt.elems); j++ {
										acc[j] = addCotValuesVM(acc[j], nxt.elems[j], sl.ElemShape)
										ebFlt |= checkValueNonFiniteFault(acc[j])
									}
								} else {
									nv := hostEnv[sl.NextID]
									ebFlt |= collectValueFaultBits(nv)
									outerAccHosts[i] = addCotValuesVM(outerAccHosts[i], nv, sl.HostShape)
									ebFlt |= checkValueNonFiniteFault(outerAccHosts[i])
								}
							}
							for id := range bwdDefs {
								releaseIntermediateBuf(id)
							}
							for i, sl := range st.EvolveBwdCotSlots {
								if sl.IsBuf {
									bufEnv[sl.InID] = nextCotB[i]
								} else {
									hostEnv[sl.InID] = nextCotH[i]
								}
							}
						}
					}
				}
				committedStageFault |= ebFlt
				for _, sl := range st.EvolveBwdCotSlots {
					if sl.IsBuf {
						cur := bufEnv[sl.InID]
						allocRuntimeBuf(sl.OutID, &layRuntimeBuf{
							elems:     append([]Value(nil), cur.elems...),
							elemShape: sl.ElemShape,
							fault:     cur.fault | ebFlt,
						})
						consumePhysBufUse(sl.InitID)
					} else {
						hostEnv[sl.OutID] = attachFaultToValue(hostEnv[sl.InID], ebFlt)
					}
				}
				for i, sl := range st.EvolveBwdOuterSlots {
					if sl.IsBuf {
						allocRuntimeBuf(sl.OutID, &layRuntimeBuf{
							elems:     outerAccBufs[i],
							elemShape: sl.ElemShape,
							fault:     ebFlt,
						})
					} else {
						hostEnv[sl.OutID] = attachFaultToValue(outerAccHosts[i], ebFlt)
					}
				}
				for _, aid := range st.EvolveAnchorBufIDs {
					consumePhysBufUse(aid)
				}
				for bid := range outerReadsSet {
					consumePhysBufUse(bid)
				}
			}
		}
		return nil
	}

	if err := execStmts(plan.Stmts); err != nil {
		return Value{}, stats, err
	}

	outVal, outFault, err := reconstructLayResultValue(plan.Result, hostEnv, bufEnv)
	if err != nil {
		return Value{}, stats, err
	}
	outFault |= committedStageFault | collectValueFaultBits(outVal) | checkValueNonFiniteFault(outVal)
	if outFault != FaultNone {
		return Value{}, stats, &RuntimeFaultError{
			Fault:   outFault,
			Backend: "vm",
		}
	}
	return outVal, stats, nil
}

func buildConcreteVMPEParams(
	blockPars []string,
	blockShapes []Shape,
	hostCaps []string,
	hostCapShapes []Shape,
	bufCaps []LayCapturedBuf,
	bufEnv map[string]*layRuntimeBuf,
) (names []string, shapes []Shape) {
	names = append(names, blockPars...)
	shapes = append(shapes, blockShapes...)
	for i, hc := range hostCaps {
		names = append(names, layHostCapParam(hc))
		shapes = append(shapes, DefaultConcreteShape(hostCapShapes[i]))
	}
	for _, bc := range bufCaps {
		names = append(names, bc.VarName)
		rb := bufEnv[bc.BufID]
		shapes = append(shapes, makeLayRuntimeArrayShape(rb))
	}
	return names, shapes
}

type vmFoldLeafState struct {
	kind   Kind
	f64    float64
	i32    int32
	b      bool
	valid  bool
	winIdx int
	fault  FaultMask
}

func combineVMFoldAcc(plan *LayFoldPlan, left, right []vmFoldLeafState) []vmFoldLeafState {
	out := make([]vmFoldLeafState, len(plan.Rules))
	for k, r := range plan.Rules {
		lv, rv := left[k], right[k]
		switch r.Op {
		case LayFoldNoop:
			out[k] = lv
		case LayFoldAdd:
			if !lv.valid {
				out[k] = rv
			} else if !rv.valid {
				out[k] = lv
			} else if r.LeafKind == KindInt {
				out[k] = vmFoldLeafState{kind: KindInt, i32: lv.i32 + rv.i32, valid: true}
			} else if r.LeafKind == KindFloat {
				out[k] = vmFoldLeafState{kind: KindFloat, f64: lv.f64 + rv.f64, valid: true}
			} else {
				out[k] = vmFoldLeafState{kind: KindFloat64, f64: lv.f64 + rv.f64, valid: true}
			}
		case LayFoldBoolAnd:
			if !lv.valid {
				out[k] = rv
			} else if !rv.valid {
				out[k] = lv
			} else if !lv.b && r.LazyGuard {
				out[k] = vmFoldLeafState{kind: KindBool, b: false, valid: true, fault: lv.fault}
			} else {
				out[k] = vmFoldLeafState{kind: KindBool, b: lv.b && rv.b, valid: true, fault: lv.fault | rv.fault}
			}
		case LayFoldBoolOr:
			if !lv.valid {
				out[k] = rv
			} else if !rv.valid {
				out[k] = lv
			} else if lv.b && r.LazyGuard {
				out[k] = vmFoldLeafState{kind: KindBool, b: true, valid: true, fault: lv.fault}
			} else {
				out[k] = vmFoldLeafState{kind: KindBool, b: lv.b || rv.b, valid: true, fault: lv.fault | rv.fault}
			}
		case LayFoldSelectMax, LayFoldSelectMin:
			lk, rk := left[r.KeyLeaf], right[r.KeyLeaf]
			if !lk.valid {
				out[k] = rv
				continue
			}
			if !rk.valid {
				out[k] = lv
				continue
			}
			tieHigh := plan.Rules[r.KeyLeaf].TieHigh
			tieTakeRight := rk.winIdx < lk.winIdx
			if tieHigh {
				tieTakeRight = rk.winIdx > lk.winIdx
			}
			takeRight := false
			if plan.LeafKinds[r.KeyLeaf] == KindInt {
				if r.Op == LayFoldSelectMax {
					takeRight = rk.i32 > lk.i32 || (rk.i32 == lk.i32 && tieTakeRight)
				} else {
					takeRight = rk.i32 < lk.i32 || (rk.i32 == lk.i32 && tieTakeRight)
				}
			} else {
				if r.Op == LayFoldSelectMax {
					takeRight = rk.f64 > lk.f64 || (rk.f64 == lk.f64 && tieTakeRight)
				} else {
					takeRight = rk.f64 < lk.f64 || (rk.f64 == lk.f64 && tieTakeRight)
				}
			}
			if takeRight {
				out[k] = rv
			} else {
				out[k] = lv
			}
		}
	}
	return out
}

func execLayVMInject(
	corpus *ast.Corpus,
	st LayStmt,
	dimMap map[string]int,
	hostEnv map[string]Value,
	bufEnv map[string]*layRuntimeBuf,
	evalViewAt func(v *LayBufView, idx, n int) (Value, FaultMask, error),
	stats *LayDynamicExecStats,
	updatePeak func(int64),
	consumeDRAM func([]*LayBufView, []LayCapturedBuf),
) (Value, error) {
	allowZero := corpus != nil && corpus.Dialect == ast.DialectScala
	view := st.Views[0]
	n, err := evalLayDimConcreteMode(view.Dim, dimMap, hostEnv, allowZero)
	if err != nil {
		return Value{}, err
	}
	initVal := hostEnv[st.InitHostVar]
	if n < 0 || (n == 0 && !allowZero) {
		return attachFaultToValue(initVal, FaultOOB), nil
	}
	if n == 0 {
		fm := checkViewsZeroLenFault([]*LayBufView{view}, hostEnv) | collectValueFaultBits(initVal) | checkValueNonFiniteFault(initVal)
		consumeDRAM([]*LayBufView{view}, st.BufCaps)
		return attachFaultToValue(initVal, fm), nil
	}
	fp := st.FoldPlan
	peNames, peShapes := buildConcreteVMPEParams([]string{fp.ElemParam}, []Shape{fp.ElemShape}, st.HostCaps, st.HostCapShapes, st.BufCaps, bufEnv)
	retSh := fp.MapOutShape
	peRes, err := PartialEvalBody(corpus, fp.MapBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   true,
		ReturnShape:              &retSh,
		ForbidRuntimeBufferLoops: true,
	})
	if err != nil {
		return Value{}, err
	}
	subVM := NewVM(peRes.Corpus)
	subVM.peKnownConsts = peRes.KnownConsts
	for k, kv := range peRes.KnownConsts {
		subVM.ConstCache[k] = kv
	}

	elemStates := make([][]vmFoldLeafState, n)
	totalFault := collectValueFaultBits(initVal) | checkValueNonFiniteFault(initVal)

	for i := 0; i < n; i++ {
		ev, fm, err := evalViewAt(view, i, n)
		if err != nil {
			return Value{}, err
		}
		totalFault |= fm
		env := &vmEnv{vars: make(map[string]Value, 1+len(st.HostCaps)+len(st.BufCaps))}
		env.vars[fp.ElemParam] = attachFaultToValue(ev, fm)
		for _, hc := range st.HostCaps {
			env.vars[layHostCapParam(hc)] = hostEnv[hc]
		}
		for _, bc := range st.BufCaps {
			rb := bufEnv[bc.BufID]
			av, aErr := makeLayRuntimeArrayVal(rb)
			if aErr != nil {
				return Value{}, aErr
			}
			env.vars[bc.VarName] = attachFaultToValue(av, rb.fault)
		}
		mv, err := subVM.EvalBody(peRes.Body, env)
		if err != nil {
			return Value{}, err
		}
		if mv.Kind != KindPair {
			// Single-slot MapOutShape: handled per rule below so selection payload faults are gated cleanly.
		}
		slots := unpackTupleSlotsVM(mv, len(fp.MapSlotShapes))
		stLeaves := make([]vmFoldLeafState, len(fp.Rules))
		for k, r := range fp.Rules {
			if r.Op == LayFoldNoop {
				continue
			}
			sv := slots[r.MapSlot]
			valid := true
			if (r.Op == LayFoldSelectMax || r.Op == LayFoldSelectMin) && r.HasFilter {
				fv := slots[r.FilterSlot]
				totalFault |= collectValueFaultBits(fv)
				valid = fv.Bool
			}
			var svFault FaultMask
			if valid {
				svFault = collectValueFaultBits(sv) | checkValueNonFiniteFault(sv)
			}
			if !r.CarriesCandidateFault(k) {
				totalFault |= svFault
				svFault = FaultNone
			}
			stLeaves[k] = vmFoldLeafState{
				kind:   r.LeafKind,
				f64:    sv.AsF64(),
				i32:    sv.I32,
				b:      sv.Bool,
				valid:  valid,
				winIdx: i,
				fault:  svFault,
			}
		}
		elemStates[i] = stLeaves
	}
	stats.RawOps += subVM.DynamicOpCost()
	// Also account the N-1 tree combine ops (~1 ALU per active leaf):
	activeLeafWeight := 0.0
	for _, r := range fp.Rules {
		switch r.Op {
		case LayFoldNoop:
		default:
			if r.LeafKind == KindFloat64 {
				activeLeafWeight += 6.0
			} else {
				activeLeafWeight += 1.0
			}
		}
	}
	stats.RawOps += float64(n) * activeLeafWeight

	tgSize, maxGroups := LayFoldTreeDims(fp)
	numGroups := (n + tgSize - 1) / tgSize
	if numGroups > maxGroups {
		numGroups = maxGroups
	}
	stride := numGroups * tgSize

	// 2-pass GPU tree reduction accounting:
	stats.Dispatches += 2
	accSz, _ := LayElemLayout(st.AccShape, TargetMetal)
	scratchBytes := int64(numGroups) * int64(accSz)
	updatePeak(scratchBytes)
	consumeDRAM([]*LayBufView{view}, st.BufCaps)
	stats.DRAMBytesWritten += scratchBytes + int64(accSz)
	stats.DRAMBytesRead += scratchBytes

	// Pass 1: per-group `tgSize` reduction:
	shortCircuitBool := fp.HasShortCircuitBool()
	chunk := (n + stride - 1) / stride
	partials := make([][]vmFoldLeafState, maxGroups)
	partialActive := make([]bool, maxGroups)
	for g := 0; g < numGroups; g++ {
		tgSlots := make([][]vmFoldLeafState, tgSize)
		tgActive := make([]bool, tgSize)
		for tid := 0; tid < tgSize; tid++ {
			gIdx := g*tgSize + tid
			if shortCircuitBool {
				start := gIdx * chunk
				if start >= n {
					continue
				}
				end := start + chunk
				if end > n {
					end = n
				}
				cur := elemStates[start]
				for i := start + 1; i < end; i++ {
					cur = combineVMFoldAcc(fp, cur, elemStates[i])
				}
				tgSlots[tid] = cur
				tgActive[tid] = true
			} else {
				if gIdx >= n {
					continue
				}
				cur := elemStates[gIdx]
				for i := gIdx + stride; i < n; i += stride {
					cur = combineVMFoldAcc(fp, cur, elemStates[i])
				}
				tgSlots[tid] = cur
				tgActive[tid] = true
			}
		}
		if shortCircuitBool {
			for step := 1; step < tgSize; step <<= 1 {
				mask := (step << 1) - 1
				for tid := 0; tid+step < tgSize; tid++ {
					if (tid & mask) != 0 {
						continue
					}
					if tgActive[tid] && tgActive[tid+step] {
						tgSlots[tid] = combineVMFoldAcc(fp, tgSlots[tid], tgSlots[tid+step])
					} else if !tgActive[tid] && tgActive[tid+step] {
						tgSlots[tid] = tgSlots[tid+step]
						tgActive[tid] = true
					}
				}
			}
		} else {
			for half := tgSize / 2; half >= 1; half >>= 1 {
				for tid := 0; tid < half; tid++ {
					if tgActive[tid] && tgActive[tid+half] {
						tgSlots[tid] = combineVMFoldAcc(fp, tgSlots[tid], tgSlots[tid+half])
					} else if !tgActive[tid] && tgActive[tid+half] {
						tgSlots[tid] = tgSlots[tid+half]
						tgActive[tid] = true
					}
				}
			}
		}
		if tgActive[0] {
			partials[g] = tgSlots[0]
			partialActive[g] = true
		}
	}

	// Pass 2: binary tree across `partials[0 .. maxGroups-1]`:
	if shortCircuitBool {
		for step := 1; step < maxGroups; step <<= 1 {
			mask := (step << 1) - 1
			for tid := 0; tid+step < maxGroups; tid++ {
				if (tid & mask) != 0 {
					continue
				}
				if partialActive[tid] && partialActive[tid+step] {
					partials[tid] = combineVMFoldAcc(fp, partials[tid], partials[tid+step])
				} else if !partialActive[tid] && partialActive[tid+step] {
					partials[tid] = partials[tid+step]
					partialActive[tid] = true
				}
			}
		}
	} else {
		for half := maxGroups / 2; half >= 1; half >>= 1 {
			for tid := 0; tid < half; tid++ {
				if partialActive[tid] && partialActive[tid+half] {
					partials[tid] = combineVMFoldAcc(fp, partials[tid], partials[tid+half])
				} else if !partialActive[tid] && partialActive[tid+half] {
					partials[tid] = partials[tid+half]
					partialActive[tid] = true
				}
			}
		}
	}

	initLeaves := flattenValueToFoldStates(initVal, st.AccShape, -1)
	finalLeaves := initLeaves
	if partialActive[0] {
		finalLeaves = combineVMFoldAcc(fp, initLeaves, partials[0])
	}
	for _, fl := range finalLeaves {
		totalFault |= fl.fault
	}
	outVal := unflattenFoldStatesToValue(finalLeaves, st.AccShape)
	totalFault |= checkValueNonFiniteFault(outVal)
	return attachFaultToValue(outVal, totalFault), nil
}

func execLayVMReduce2D(
	corpus *ast.Corpus,
	st LayStmt,
	dimMap map[string]int,
	hostEnv map[string]Value,
	bufEnv map[string]*layRuntimeBuf,
	evalViewAt func(v *LayBufView, idx, n int) (Value, FaultMask, error),
	stats *LayDynamicExecStats,
	updatePeak func(int64),
	consumeDRAM func([]*LayBufView, []LayCapturedBuf),
) (*layRuntimeBuf, error) {
	allowZero := corpus != nil && corpus.Dialect == ast.DialectScala
	mLen, err := evalLayDimConcreteMode(st.OuterView.Dim, dimMap, hostEnv, allowZero)
	if err != nil {
		return nil, err
	}
	pLen, err := evalLayDimConcreteMode(st.InnerView.Dim, dimMap, hostEnv, allowZero)
	if err != nil {
		return nil, err
	}
	if mLen < 0 || pLen < 0 || (!allowZero && (mLen == 0 || pLen == 0)) {
		return &layRuntimeBuf{
			elems:     []Value{makeTypedZeroValue(st.AccShape)},
			elemShape: st.AccShape,
			fault:     FaultOOB,
		}, nil
	}
	if mLen == 0 {
		fm := checkViewsZeroLenFault([]*LayBufView{st.OuterView}, hostEnv)
		if pLen == 0 {
			fm |= checkViewsZeroLenFault([]*LayBufView{st.InnerView}, hostEnv)
		}
		consumeDRAM([]*LayBufView{st.OuterView, st.InnerView}, st.BufCaps)
		return &layRuntimeBuf{
			elems:     nil,
			elemShape: st.AccShape,
			fault:     fm,
		}, nil
	}
	if pLen == 0 {
		initVal := hostEnv[st.InitHostVar]
		fm := checkViewsActiveLenFault([]*LayBufView{st.OuterView}, mLen, hostEnv) |
			checkViewsZeroLenFault([]*LayBufView{st.InnerView}, hostEnv) |
			collectValueFaultBits(initVal) | checkValueNonFiniteFault(initVal)
		outElems := make([]Value, mLen)
		initCoerced := attachFaultToValue(coerceRuntimeValueToShape(initVal, st.AccShape), fm)
		for m := 0; m < mLen; m++ {
			outElems[m] = initCoerced
		}
		consumeDRAM([]*LayBufView{st.OuterView, st.InnerView}, st.BufCaps)
		eSz, _ := LayElemLayout(st.AccShape, TargetMetal)
		stats.DRAMBytesWritten += int64(mLen) * int64(eSz)
		return &layRuntimeBuf{
			elems:     outElems,
			elemShape: st.AccShape,
			fault:     fm,
		}, nil
	}

	outerElem := DefaultConcreteShape(st.OuterView.ElemShape)
	innerElem := DefaultConcreteShape(st.InnerView.ElemShape)
	peNames, peShapes := buildConcreteVMPEParams(st.BlockPars, []Shape{outerElem, innerElem}, st.HostCaps, st.HostCapShapes, st.BufCaps, bufEnv)
	retSh := st.AccShape
	peRes, err := PartialEvalBody(corpus, st.PlyBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   true,
		ReturnShape:              &retSh,
		ForbidRuntimeBufferLoops: true,
	})
	if err != nil {
		return nil, err
	}
	subVM := NewVM(peRes.Corpus)
	subVM.peKnownConsts = peRes.KnownConsts
	for k, kv := range peRes.KnownConsts {
		subVM.ConstCache[k] = kv
	}

	initVal := hostEnv[st.InitHostVar]
	initStates := flattenValueToFoldStates(initVal, st.AccShape, 0)
	numLeaves := len(initStates)
	leafKinds, _ := FlattenLayValueLeaves(st.AccShape, "acc")
	addLeafWeight := 0.0
	for _, lk := range leafKinds {
		if lk == KindZeroCot {
			continue
		}
		if lk == KindFloat64 {
			addLeafWeight += 6.0
		} else {
			addLeafWeight += 1.0
		}
	}

	tgSize, maxSplitK := LayReduce2DTreeDims(st.AccShape)
	splitK := (pLen + tgSize - 1) / tgSize
	if splitK > maxSplitK {
		splitK = maxSplitK
	}
	pStride := splitK * tgSize

	stats.Dispatches += 2
	accSz, _ := LayElemLayout(st.AccShape, TargetMetal)
	scratchBytes := int64(mLen) * int64(splitK) * int64(accSz)
	updatePeak(scratchBytes)
	consumeDRAM([]*LayBufView{st.OuterView, st.InnerView}, st.BufCaps)
	stats.DRAMBytesWritten += scratchBytes + int64(mLen)*int64(accSz)
	stats.DRAMBytesRead += scratchBytes

	outElems := make([]Value, mLen)
	bufFault := collectValueFaultBits(initVal) | checkValueNonFiniteFault(initVal)

	// Pre-evaluate inner view elements once for clean indexing:
	innerVals := make([]Value, pLen)
	innerFaults := make([]FaultMask, pLen)
	for p := 0; p < pLen; p++ {
		iv, fm, err := evalViewAt(st.InnerView, p, pLen)
		if err != nil {
			return nil, err
		}
		innerVals[p] = attachFaultToValue(iv, fm)
		innerFaults[p] = fm
	}

	addStates := func(a, b []vmFoldLeafState) []vmFoldLeafState {
		res := make([]vmFoldLeafState, numLeaves)
		for k := 0; k < numLeaves; k++ {
			ak, bk := a[k], b[k]
			switch ak.kind {
			case KindZeroCot:
				res[k] = vmFoldLeafState{kind: KindZeroCot, valid: true}
			case KindInt:
				res[k] = vmFoldLeafState{kind: KindInt, i32: int32(uint32(ak.i32) + uint32(bk.i32)), valid: true}
			case KindBool:
				res[k] = vmFoldLeafState{kind: KindBool, b: ak.b || bk.b, valid: true}
			default:
				res[k] = vmFoldLeafState{kind: ak.kind, f64: ak.f64 + bk.f64, valid: true}
			}
		}
		return res
	}

	for m := 0; m < mLen; m++ {
		mv, mFm, err := evalViewAt(st.OuterView, m, mLen)
		if err != nil {
			return nil, err
		}
		mv = attachFaultToValue(mv, mFm)
		rowFault := mFm

		tilePartials := make([][]vmFoldLeafState, maxSplitK)
		tileActive := make([]bool, maxSplitK)

		for tile := 0; tile < splitK; tile++ {
			tgSlots := make([][]vmFoldLeafState, tgSize)
			tgActive := make([]bool, tgSize)
			for tid := 0; tid < tgSize; tid++ {
				pStart := tile*tgSize + tid
				if pStart >= pLen {
					continue
				}
				var acc []vmFoldLeafState
				for p := pStart; p < pLen; p += pStride {
					env := &vmEnv{vars: make(map[string]Value, 2+len(st.HostCaps)+len(st.BufCaps))}
					env.vars[st.BlockPars[0]] = mv
					env.vars[st.BlockPars[1]] = innerVals[p]
					for _, hc := range st.HostCaps {
						env.vars[layHostCapParam(hc)] = hostEnv[hc]
					}
					for _, bc := range st.BufCaps {
						rb := bufEnv[bc.BufID]
						av, aErr := makeLayRuntimeArrayVal(rb)
						if aErr != nil {
							return nil, aErr
						}
						env.vars[bc.VarName] = attachFaultToValue(av, rb.fault)
					}
					pv, err := subVM.EvalBody(peRes.Body, env)
					if err != nil {
						return nil, err
					}
					rowFault |= innerFaults[p] | collectValueFaultBits(pv) | checkValueNonFiniteFault(pv)
					fv := flattenValueToFoldStates(pv, st.AccShape, 0)
					if acc == nil {
						acc = fv
					} else {
						acc = addStates(acc, fv)
					}
				}
				tgSlots[tid] = acc
				tgActive[tid] = true
			}
			for half := tgSize / 2; half >= 1; half >>= 1 {
				for tid := 0; tid < half; tid++ {
					if tgActive[tid] && tgActive[tid+half] {
						tgSlots[tid] = addStates(tgSlots[tid], tgSlots[tid+half])
					} else if !tgActive[tid] && tgActive[tid+half] {
						tgSlots[tid] = tgSlots[tid+half]
						tgActive[tid] = true
					}
				}
			}
			if tgActive[0] {
				tilePartials[tile] = tgSlots[0]
				tileActive[tile] = true
			}
		}

		// Pass 2: binary tree across `tilePartials`:
		for half := maxSplitK / 2; half >= 1; half >>= 1 {
			for tid := 0; tid < half; tid++ {
				if tileActive[tid] && tileActive[tid+half] {
					tilePartials[tid] = addStates(tilePartials[tid], tilePartials[tid+half])
				} else if !tileActive[tid] && tileActive[tid+half] {
					tilePartials[tid] = tilePartials[tid+half]
					tileActive[tid] = true
				}
			}
		}
		rowStates := initStates
		if tileActive[0] {
			rowStates = addStates(initStates, tilePartials[0])
		}
		rowVal := unflattenFoldStatesToValue(rowStates, st.AccShape)
		rowFault |= checkValueNonFiniteFault(rowVal)
		outElems[m] = attachFaultToValue(rowVal, rowFault)
		bufFault |= rowFault
	}
	stats.RawOps += subVM.DynamicOpCost() + float64(mLen*pLen)*addLeafWeight
	return &layRuntimeBuf{
		elems:     outElems,
		elemShape: st.AccShape,
		fault:     bufFault,
	}, nil
}

func unpackTupleSlotsVM(v Value, n int) []Value {
	if n == 0 {
		return nil
	}
	if n == 1 {
		return []Value{v}
	}
	out := make([]Value, n)
	cur := v
	for i := 0; i < n-1; i++ {
		out[i] = *cur.Left
		cur = *cur.Right
	}
	out[n-1] = cur
	return out
}

func flattenValueToFoldStates(v Value, s Shape, winIdx int) []vmFoldLeafState {
	var out []vmFoldLeafState
	var rec func(val Value, sh Shape)
	rec = func(val Value, sh Shape) {
		switch sh.Kind {
		case KindZeroCot:
			out = append(out, vmFoldLeafState{kind: KindZeroCot, valid: true, winIdx: winIdx})
		case KindFloat, KindFloatLit:
			out = append(out, vmFoldLeafState{kind: KindFloat, f64: val.AsF64(), valid: true, winIdx: winIdx})
		case KindFloat64:
			out = append(out, vmFoldLeafState{kind: KindFloat64, f64: val.AsF64(), valid: true, winIdx: winIdx})
		case KindInt:
			out = append(out, vmFoldLeafState{kind: KindInt, i32: val.I32, valid: true, winIdx: winIdx})
		case KindBool:
			out = append(out, vmFoldLeafState{kind: KindBool, b: val.Bool, valid: true, winIdx: winIdx})
		case KindPair:
			rec(*val.Left, *sh.Left)
			rec(*val.Right, *sh.Right)
		case KindShape:
			for i, sl := range sh.SlotShapes {
				rec(val.Fields[i], sl)
			}
		case KindArray:
			for i := 0; i < sh.ArrayLen; i++ {
				rec(val.Elems[i], *sh.Elem)
			}
		}
	}
	rec(v, s)
	return out
}

func unflattenFoldStatesToValue(states []vmFoldLeafState, s Shape) Value {
	idx := 0
	var rec func(sh Shape) Value
	rec = func(sh Shape) Value {
		switch sh.Kind {
		case KindZeroCot:
			idx++
			return ZeroCotVal()
		case KindFloat, KindFloatLit:
			st := states[idx]
			idx++
			return FloatVal64(st.f64)
		case KindFloat64:
			st := states[idx]
			idx++
			return Float64Val(st.f64)
		case KindInt:
			st := states[idx]
			idx++
			return IntVal(st.i32)
		case KindBool:
			st := states[idx]
			idx++
			return BoolVal(st.b)
		case KindPair:
			l := rec(*sh.Left)
			r := rec(*sh.Right)
			pv, _ := PairVal(l, r)
			return pv
		case KindShape:
			flds := make([]Value, len(sh.SlotShapes))
			for i, sl := range sh.SlotShapes {
				flds[i] = rec(sl)
			}
			sv, _ := ShapeVal(sh, flds)
			return sv
		case KindArray:
			els := make([]Value, sh.ArrayLen)
			for i := 0; i < sh.ArrayLen; i++ {
				els[i] = rec(*sh.Elem)
			}
			av, _ := ArrayVal(els)
			return av
		}
		return ZeroCotVal()
	}
	return rec(s)
}

func flattenFloatLeavesVM(v Value, s Shape) []float64 {
	var out []float64
	var rec func(val Value, sh Shape)
	rec = func(val Value, sh Shape) {
		switch sh.Kind {
		case KindFloat, KindFloat64, KindFloatLit:
			out = append(out, val.AsF64())
		case KindPair:
			rec(*val.Left, *sh.Left)
			rec(*val.Right, *sh.Right)
		case KindShape:
			for i, sl := range sh.SlotShapes {
				rec(val.Fields[i], sl)
			}
		case KindArray:
			for i := 0; i < sh.ArrayLen; i++ {
				rec(val.Elems[i], *sh.Elem)
			}
		}
	}
	rec(v, s)
	return out
}

func unflattenFloatLeavesVM(floats []float64, off *int, s Shape) Value {
	switch s.Kind {
	case KindFloat, KindFloatLit:
		f := floats[*off]
		*off++
		return FloatVal64(f)
	case KindFloat64:
		f := floats[*off]
		*off++
		return Float64Val(f)
	case KindPair:
		l := unflattenFloatLeavesVM(floats, off, *s.Left)
		r := unflattenFloatLeavesVM(floats, off, *s.Right)
		pv, _ := PairVal(l, r)
		return pv
	case KindShape:
		flds := make([]Value, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = unflattenFloatLeavesVM(floats, off, sl)
		}
		sv, _ := ShapeVal(s, flds)
		return sv
	case KindArray:
		els := make([]Value, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			els[i] = unflattenFloatLeavesVM(floats, off, *s.Elem)
		}
		av, _ := ArrayVal(els)
		return av
	}
	return ZeroCotVal()
}

func unpackI3Value(v Value) (int, int, int, FaultMask) {
	if v.Kind == KindPair && v.Left != nil && v.Right != nil && v.Right.Kind == KindPair {
		fm := collectValueFaultBits(v)
		return int(v.Left.I32), int(v.Right.Left.I32), int(v.Right.Right.I32), fm
	}
	return 0, 0, 0, FaultOOB
}

func makeTypedZeroValue(s Shape) Value {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindZeroCot:
		return ZeroCotVal()
	case KindFloat, KindFloatLit:
		return FloatVal64(0.0)
	case KindFloat64:
		return Float64Val(0.0)
	case KindInt:
		return IntVal(0)
	case KindBool:
		return BoolVal(false)
	case KindPair:
		l := makeTypedZeroValue(*s.Left)
		r := makeTypedZeroValue(*s.Right)
		pv, _ := PairVal(l, r)
		return pv
	case KindShape:
		flds := make([]Value, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = makeTypedZeroValue(sl)
		}
		sv, _ := ShapeVal(s, flds)
		return sv
	case KindArray:
		els := make([]Value, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			els[i] = makeTypedZeroValue(*s.Elem)
		}
		av, _ := ArrayVal(els)
		return av
	}
	return ZeroCotVal()
}

func coerceRuntimeValueToShape(v Value, s Shape) Value {
	s = DefaultConcreteShape(s)
	fm := v.Fault
	switch s.Kind {
	case KindZeroCot:
		return attachFaultToValue(ZeroCotVal(), fm)
	case KindFloat:
		return attachFaultToValue(FloatVal64(v.AsF64()), fm)
	case KindFloat64:
		return attachFaultToValue(Float64Val(v.AsF64()), fm)
	case KindInt, KindBool:
		return v
	case KindPair:
		if v.Kind == KindPair {
			l := coerceRuntimeValueToShape(*v.Left, *s.Left)
			r := coerceRuntimeValueToShape(*v.Right, *s.Right)
			pv, _ := PairVal(l, r)
			return attachFaultToValue(pv, fm)
		}
	case KindShape:
		if v.Kind == KindShape && len(v.Fields) == len(s.SlotShapes) {
			flds := make([]Value, len(s.SlotShapes))
			for i, sl := range s.SlotShapes {
				flds[i] = coerceRuntimeValueToShape(v.Fields[i], sl)
			}
			sv, _ := ShapeVal(s, flds)
			return attachFaultToValue(sv, fm)
		}
	case KindArray:
		if v.Kind == KindArray && len(v.Elems) == s.ArrayLen {
			els := make([]Value, s.ArrayLen)
			for i, el := range v.Elems {
				els[i] = coerceRuntimeValueToShape(el, *s.Elem)
			}
			av, _ := ArrayVal(els)
			return attachFaultToValue(av, fm)
		}
	}
	return v
}

func collectValueFaultBits(v Value) FaultMask {
	fm := v.Fault
	switch v.Kind {
	case KindPair:
		if v.Left != nil {
			fm |= collectValueFaultBits(*v.Left)
		}
		if v.Right != nil {
			fm |= collectValueFaultBits(*v.Right)
		}
	case KindShape:
		for _, f := range v.Fields {
			fm |= collectValueFaultBits(f)
		}
	case KindArray:
		for _, el := range v.Elems {
			fm |= collectValueFaultBits(el)
		}
	}
	return fm
}

func checkValueNonFiniteFault(v Value) FaultMask {
	switch v.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		f := v.AsF64()
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return FaultNonFinite
		}
	case KindPair:
		var fm FaultMask
		if v.Left != nil {
			fm |= checkValueNonFiniteFault(*v.Left)
		}
		if v.Right != nil {
			fm |= checkValueNonFiniteFault(*v.Right)
		}
		return fm
	case KindShape:
		var fm FaultMask
		for _, f := range v.Fields {
			fm |= checkValueNonFiniteFault(f)
		}
		return fm
	case KindArray:
		var fm FaultMask
		for _, el := range v.Elems {
			fm |= checkValueNonFiniteFault(el)
		}
		return fm
	}
	return FaultNone
}

func reconstructLayResultValue(res LayVal, hostEnv map[string]Value, bufEnv map[string]*layRuntimeBuf) (Value, FaultMask, error) {
	switch res.Kind {
	case LayValHost:
		hv := hostEnv[res.HostVar]
		return hv, collectValueFaultBits(hv), nil
	case LayValBuf:
		rb := bufEnv[res.View.BufID]
		av, err := makeLayRuntimeArrayVal(rb)
		if err != nil {
			return Value{}, FaultNone, err
		}
		fm := rb.fault | collectValueFaultBits(av)
		return attachFaultToValue(av, fm), fm, nil
	case LayValPair:
		lv, lf, err := reconstructLayResultValue(*res.Left, hostEnv, bufEnv)
		if err != nil {
			return Value{}, FaultNone, err
		}
		rv, rf, err := reconstructLayResultValue(*res.Right, hostEnv, bufEnv)
		if err != nil {
			return Value{}, FaultNone, err
		}
		pv, err := PairVal(lv, rv)
		return pv, lf | rf, err
	case LayValContainer:
		flds := make([]Value, len(res.Fields))
		slotShapes := make([]Shape, len(res.Fields))
		var fm FaultMask
		for i, f := range res.Fields {
			fv, ff, err := reconstructLayResultValue(f, hostEnv, bufEnv)
			if err != nil {
				return Value{}, FaultNone, err
			}
			flds[i] = fv
			slotShapes[i] = fv.Shape
			fm |= ff
		}
		typeArgs := make([]string, len(res.TypeArgs))
		for i, ta := range res.TypeArgs {
			typeArgs[i] = ta.Display()
		}
		sh := NominalShape(res.ShapeName, typeArgs, res.SlotNames, slotShapes)
		sv, err := ShapeVal(sh, flds)
		return sv, fm, err
	}
	return Value{}, FaultNone, fmt.Errorf("cannot reconstruct .lay return kind %v", res.Kind)
}

func countLayBufferReads(stmts []LayStmt) map[string]int {
	uses := map[string]int{}
	var walkView func(v *LayBufView)
	walkView = func(v *LayBufView) {
		if v == nil {
			return
		}
		switch v.Kind {
		case LayViewPhysical:
			uses[v.BufID]++
		case LayViewShift3D, LayViewGrid2DRow, LayViewGrid2DCol:
			walkView(v.Base)
		case LayViewMap:
			walkView(v.Base)
			for _, bc := range v.MapBufCaps {
				uses[bc.BufID]++
			}
		case LayViewZip:
			walkView(v.Left)
			walkView(v.Right)
		}
	}
	var walkStmts func(ss []LayStmt)
	walkStmts = func(ss []LayStmt) {
		for _, st := range ss {
			for _, bc := range st.HostBufCaps {
				uses[bc.BufID]++
			}
			for _, bc := range st.BufCaps {
				uses[bc.BufID]++
			}
			if st.SrcView != nil {
				walkView(st.SrcView)
			}
			for _, vw := range st.Views {
				walkView(vw)
			}
			if st.OuterView != nil {
				walkView(st.OuterView)
			}
			if st.InnerView != nil {
				walkView(st.InnerView)
			}
			if st.Kind == LayStmtIf {
				walkStmts(st.ThenStmts)
				walkStmts(st.ElseStmts)
				for _, bs := range st.BranchSlots {
					if bs.IsBuf {
						uses[bs.ThenID]++
						uses[bs.ElseID]++
					}
				}
			}
			switch st.Kind {
			case LayStmtLuSolve:
				uses[st.LuMatBufID]++
				uses[st.LuRhsBufID]++
			case LayStmtScatterAdd:
				uses[st.ScatterDestBufID]++
			case LayStmtLuFactor:
				uses[st.LuMatBufID]++
			case LayStmtLuSolveFactored:
				uses[st.LuMatBufID]++
				uses[st.LuPivBufID]++
				uses[st.LuRhsBufID]++
			case LayStmtKrylov:
				uses[st.KrylovRhsBufID]++
				uses[st.KrylovX0BufID]++
				opDefs := collectLayBufDefs(st.KrylovOpStmts)
				for _, bid := range collectLayOuterBufReads(st.KrylovOpStmts, opDefs, map[string]bool{st.KrylovOpInBufID: true}) {
					uses[bid]++
				}
				preDefs := collectLayBufDefs(st.KrylovPreStmts)
				for _, bid := range collectLayOuterBufReads(st.KrylovPreStmts, preDefs, map[string]bool{st.KrylovPreInBufID: true}) {
					uses[bid]++
				}
			case LayStmtConverge:
				convIn := map[string]bool{}
				for _, sl := range st.ConvSlots {
					if sl.IsBuf {
						uses[sl.InitID]++
						convIn[sl.InID] = true
					}
				}
				allConvStmts := st.convAllStepStmts()
				stepDefs := collectLayBufDefs(allConvStmts)
				for _, bid := range collectLayOuterBufReads(allConvStmts, stepDefs, convIn) {
					uses[bid]++
				}
			case LayStmtEvolve:
				evIn := map[string]bool{}
				for _, sl := range st.EvolveSlots {
					if sl.IsBuf {
						uses[sl.InitID]++
						evIn[sl.InID] = true
					}
				}
				stepDefs := collectLayBufDefs(st.EvolveStepStmts)
				for _, bid := range collectLayOuterBufReads(st.EvolveStepStmts, stepDefs, evIn) {
					uses[bid]++
				}
			case LayStmtEvolveBwd:
				for _, aid := range st.EvolveAnchorBufIDs {
					uses[aid]++
				}
				primalIn := map[string]bool{}
				for _, sl := range st.EvolveSlots {
					if sl.IsBuf {
						primalIn[sl.InID] = true
					}
				}
				bwdLocalIn := map[string]bool{}
				for id := range primalIn {
					bwdLocalIn[id] = true
				}
				for _, sl := range st.EvolveBwdCotSlots {
					if sl.IsBuf {
						uses[sl.InitID]++
						bwdLocalIn[sl.InID] = true
					}
				}
				fwdDefs := collectLayBufDefs(st.EvolveStepStmts)
				bwdDefs := collectLayBufDefs(st.EvolveBwdStepStmts)
				seenOuter := map[string]bool{}
				for _, bid := range collectLayOuterBufReads(st.EvolveStepStmts, fwdDefs, primalIn) {
					if !seenOuter[bid] {
						seenOuter[bid] = true
						uses[bid]++
					}
				}
				for _, bid := range collectLayOuterBufReads(st.EvolveBwdStepStmts, bwdDefs, bwdLocalIn) {
					if !seenOuter[bid] {
						seenOuter[bid] = true
						uses[bid]++
					}
				}
			}
		}
	}
	walkStmts(stmts)
	return uses
}

func collectLayBufDefs(stmts []LayStmt) map[string]bool {
	defs := map[string]bool{}
	var walk func([]LayStmt)
	walk = func(list []LayStmt) {
		for _, st := range list {
			if st.OutBufID != "" {
				defs[st.OutBufID] = true
			}
			for _, id := range st.UnzipBufIDs {
				if id != "" {
					defs[id] = true
				}
			}
			if st.LuOutPivBufID != "" {
				defs[st.LuOutPivBufID] = true
			}
			if st.Kind == LayStmtIf {
				walk(st.ThenStmts)
				walk(st.ElseStmts)
				for _, bs := range st.BranchSlots {
					if bs.IsBuf && bs.OutID != "" {
						defs[bs.OutID] = true
					}
				}
			}
			if st.Kind == LayStmtKrylov {
				walk(st.KrylovOpStmts)
				walk(st.KrylovPreStmts)
			}
			if st.Kind == LayStmtConverge {
				walk(st.convAllStepStmts())
				for _, sl := range st.ConvSlots {
					if sl.IsBuf && sl.OutID != "" {
						defs[sl.OutID] = true
					}
				}
			}
			if st.Kind == LayStmtEvolve {
				walk(st.EvolveStepStmts)
				for _, sl := range st.EvolveSlots {
					if sl.IsBuf && sl.OutID != "" {
						defs[sl.OutID] = true
					}
				}
				for _, aid := range st.EvolveAnchorBufIDs {
					if aid != "" {
						defs[aid] = true
					}
				}
			}
			if st.Kind == LayStmtEvolveBwd {
				walk(st.EvolveStepStmts)
				walk(st.EvolveBwdStepStmts)
				for _, sl := range st.EvolveBwdCotSlots {
					if sl.IsBuf && sl.OutID != "" {
						defs[sl.OutID] = true
					}
				}
				for _, sl := range st.EvolveBwdOuterSlots {
					if sl.IsBuf && sl.OutID != "" {
						defs[sl.OutID] = true
					}
				}
			}
		}
	}
	walk(stmts)
	return defs
}

func collectLayOuterBufReads(stmts []LayStmt, innerDefs map[string]bool, localInputs map[string]bool) []string {
	reads := countLayBufferReads(stmts)
	var out []string
	for bid := range reads {
		if !innerDefs[bid] && !localInputs[bid] {
			out = append(out, bid)
		}
	}
	return out
}

func sliceHasNonFinite(xs []float64) bool {
	for _, v := range xs {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return true
		}
	}
	return false
}

func extractF64Slice(rb *layRuntimeBuf) ([]float64, FaultMask) {
	out := make([]float64, len(rb.elems))
	flt := rb.fault
	for i, el := range rb.elems {
		v := el.AsF64()
		flt |= el.Fault
		if math.IsNaN(v) || math.IsInf(v, 0) {
			flt |= FaultNonFinite
		}
		out[i] = v
	}
	return out, flt
}

func extractI32Slice(rb *layRuntimeBuf) ([]int32, FaultMask) {
	out := make([]int32, len(rb.elems))
	flt := rb.fault
	for i, el := range rb.elems {
		flt |= el.Fault
		out[i] = el.I32
	}
	return out, flt
}

func makeF64RuntimeBuf(vals []float64, flt FaultMask) *layRuntimeBuf {
	elems := make([]Value, len(vals))
	for i, v := range vals {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			flt |= FaultNonFinite
			v = 0.0
		}
		elems[i] = Value{Kind: KindFloat64, F64: v, Shape: ScalarShape(KindFloat64), Fault: flt}
	}
	return &layRuntimeBuf{elems: elems, elemShape: ScalarShape(KindFloat64), fault: flt}
}

func makeI32RuntimeBuf(vals []int32, flt FaultMask) *layRuntimeBuf {
	elems := make([]Value, len(vals))
	for i, v := range vals {
		elems[i] = Value{Kind: KindInt, I32: v, Shape: ScalarShape(KindInt), Fault: flt}
	}
	return &layRuntimeBuf{elems: elems, elemShape: ScalarShape(KindInt), fault: flt}
}

func makeTypedFloatRuntimeBuf(vals []float64, elemSh Shape, flt FaultMask) *layRuntimeBuf {
	elemSh = DefaultConcreteShape(elemSh)
	elems := make([]Value, len(vals))
	for i, v := range vals {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			flt |= FaultNonFinite
			v = 0.0
		}
		el := makeTypedFloatVal(elemSh.Kind, v)
		el.Fault = flt
		elems[i] = el
	}
	return &layRuntimeBuf{elems: elems, elemShape: elemSh, fault: flt}
}

func execLayVMScatterAdd(
	corpus *ast.Corpus,
	st LayStmt,
	dimMap map[string]int,
	hostEnv map[string]Value,
	bufEnv map[string]*layRuntimeBuf,
	allowZero bool,
	evalViewAt func(vw *LayBufView, idx int, totalLen int) (Value, FaultMask, error),
	stats *LayDynamicExecStats,
	updatePeak func(extra int64),
	consumeDRAM func(views []*LayBufView, caps []LayCapturedBuf),
	consumePhys func(id string),
) (*layRuntimeBuf, error) {
	destRB := bufEnv[st.ScatterDestBufID]
	nLen := len(destRB.elems)
	mLen, err := evalLayDimConcreteMode(st.Views[0].Dim, dimMap, hostEnv, allowZero)
	if err != nil {
		return nil, err
	}
	elemSz, _ := LayElemLayout(st.OutElemShape, TargetC)
	if mLen < 0 || nLen < 0 {
		consumeDRAM(st.Views, st.BufCaps)
		consumePhys(st.ScatterDestBufID)
		return &layRuntimeBuf{elems: nil, elemShape: st.OutElemShape, fault: FaultOOB}, nil
	}
	outElems := make([]Value, nLen)
	copy(outElems, destRB.elems)
	bufFault := destRB.fault
	for _, el := range outElems {
		bufFault |= collectValueFaultBits(el) | checkValueNonFiniteFault(el)
	}
	if mLen == 0 {
		fm := checkViewsZeroLenFault(st.Views, hostEnv)
		bufFault |= fm
		consumeDRAM(st.Views, st.BufCaps)
		consumePhys(st.ScatterDestBufID)
		stats.DRAMBytesRead += int64(nLen) * int64(elemSz)
		stats.DRAMBytesWritten += int64(nLen) * int64(elemSz)
		return &layRuntimeBuf{elems: outElems, elemShape: st.OutElemShape, fault: bufFault}, nil
	}

	srcShape := DefaultConcreteShape(st.Views[0].ElemShape)
	peNames, peShapes := buildConcreteVMPEParams(st.BlockPars, []Shape{srcShape}, st.HostCaps, st.HostCapShapes, st.BufCaps, bufEnv)
	retSh := st.ScatterPairShape
	peRes, err := PartialEvalBody(corpus, st.PlyBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   true,
		ReturnShape:              &retSh,
		ForbidRuntimeBufferLoops: true,
	})
	if err != nil {
		return nil, err
	}
	subVM := NewVM(peRes.Corpus)
	subVM.peKnownConsts = peRes.KnownConsts
	for k, kv := range peRes.KnownConsts {
		subVM.ConstCache[k] = kv
	}

	eCount := mLen * st.ScatterK
	scratchBytes := int64(eCount)*int64(4+elemSz) + int64(nLen+1)*4
	updatePeak(scratchBytes)
	stats.Dispatches += 2
	consumeDRAM(st.Views, st.BufCaps)
	stats.DRAMBytesRead += int64(nLen)*int64(elemSz) + int64(eCount)*int64(4+elemSz)
	stats.DRAMBytesWritten += int64(nLen)*int64(elemSz) + int64(eCount)*int64(4+elemSz)

	buckets := make([][][]float64, nLen)
	leafKinds, _ := FlattenLayValueLeaves(DefaultConcreteShape(st.OutElemShape), "")
	numFloats := len(leafKinds)
	isF32Leaf := make([]bool, numFloats)
	for f, k := range leafKinds {
		isF32Leaf[f] = k == KindFloat || k == KindFloatLit
	}
	for i := 0; i < mLen; i++ {
		sv, sFm, err := evalViewAt(st.Views[0], i, mLen)
		if err != nil {
			return nil, err
		}
		env := &vmEnv{vars: make(map[string]Value, 1+len(st.HostCaps)+len(st.BufCaps))}
		env.vars[st.BlockPars[0]] = attachFaultToValue(sv, sFm)
		for _, hc := range st.HostCaps {
			env.vars[layHostCapParam(hc)] = hostEnv[hc]
		}
		for _, bc := range st.BufCaps {
			rb := bufEnv[bc.BufID]
			av, aErr := makeLayRuntimeArrayVal(rb)
			if aErr != nil {
				return nil, aErr
			}
			env.vars[bc.VarName] = attachFaultToValue(av, rb.fault)
		}
		resV, err := subVM.EvalBody(peRes.Body, env)
		if err != nil {
			return nil, err
		}
		bufFault |= sFm | collectValueFaultBits(resV) | checkValueNonFiniteFault(resV)
		pushPair := func(pv Value) {
			idx := int(pv.Left.I32)
			if idx < 0 || idx >= nLen {
				bufFault |= FaultOOB
				return
			}
			buckets[idx] = append(buckets[idx], flattenFloatLeavesVM(*pv.Right, st.OutElemShape))
		}
		if st.ScatterIsArr {
			for k := 0; k < st.ScatterK; k++ {
				pushPair(resV.Elems[k])
			}
		} else {
			pushPair(resV)
		}
	}

	consumePhys(st.ScatterDestBufID)

	for t := 0; t < nLen; t++ {
		seg := buckets[t]
		if len(seg) == 0 {
			continue
		}
		// Deterministic iterative pairwise binary tree reduction in ascending source_rank order.
		cur := seg
		for len(cur) > 1 {
			nextLen := (len(cur) + 1) / 2
			next := make([][]float64, nextLen)
			for k := 0; k < len(cur)/2; k++ {
				sum := make([]float64, numFloats)
				a, b := cur[2*k], cur[2*k+1]
				for f := 0; f < numFloats; f++ {
					s := a[f] + b[f]
					if isF32Leaf[f] {
						s = float64(float32(s))
					}
					sum[f] = s
				}
				next[k] = sum
			}
			if len(cur)&1 == 1 {
				next[nextLen-1] = cur[len(cur)-1]
			}
			cur = next
		}
		base := flattenFloatLeavesVM(outElems[t], st.OutElemShape)
		for f := 0; f < numFloats; f++ {
			s := base[f] + cur[0][f]
			if isF32Leaf[f] {
				s = float64(float32(s))
			}
			base[f] = s
			if math.IsNaN(base[f]) || math.IsInf(base[f], 0) {
				bufFault |= FaultNonFinite
			}
		}
		off := 0
		outElems[t] = unflattenFloatLeavesVM(base, &off, st.OutElemShape)
	}

	return &layRuntimeBuf{elems: outElems, elemShape: st.OutElemShape, fault: bufFault}, nil
}

// revolveOptAdvance computes the Griewank–Walther optimal binomial Revolve advance length
// for a sub-interval of `rem` steps with `freeSlots` spare checkpoint slots (`freeSlots >= 1`).
func revolveOptAdvance(rem, freeSlots int) int {
	if freeSlots <= 0 || rem <= 1 {
		return rem
	}
	binom := func(c, r int) int64 {
		var res int64 = 1
		for i := 1; i <= r; i++ {
			res = (res * int64(c+i)) / int64(i)
			if res >= int64(rem) {
				return res
			}
		}
		return res
	}
	r := 1
	for binom(freeSlots+1, r) < int64(rem) {
		r++
	}
	adv := int(binom(freeSlots, r))
	if adv < 1 {
		adv = 1
	}
	if adv >= rem {
		adv = rem - 1
	}
	return adv
}

// addCotValuesVM adds two cotangent Values leafwise (handling ZeroCot, scalars, pairs, shapes, arrays).
func addCotValuesVM(a, b Value, s Shape) Value {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindZeroCot, KindInt, KindBool:
		return a
	case KindFloat, KindFloatLit:
		v := FloatVal(a.AsF32() + b.AsF32())
		v.Fault = a.Fault | b.Fault
		return v
	case KindFloat64:
		v := Float64Val(a.AsF64() + b.AsF64())
		v.Fault = a.Fault | b.Fault
		return v
	case KindPair:
		l := addCotValuesVM(*a.Left, *b.Left, *s.Left)
		r := addCotValuesVM(*a.Right, *b.Right, *s.Right)
		return Value{Kind: KindPair, Left: &l, Right: &r, Shape: s, Fault: a.Fault | b.Fault | l.Fault | r.Fault}
	case KindShape:
		flds := make([]Value, len(s.SlotShapes))
		flt := a.Fault | b.Fault
		for i, sl := range s.SlotShapes {
			flds[i] = addCotValuesVM(a.Fields[i], b.Fields[i], sl)
			flt |= flds[i].Fault
		}
		return Value{Kind: KindShape, Fields: flds, Shape: s, Fault: flt}
	case KindArray:
		els := make([]Value, len(a.Elems))
		flt := a.Fault | b.Fault
		for i := range a.Elems {
			els[i] = addCotValuesVM(a.Elems[i], b.Elems[i], *s.Elem)
			flt |= els[i].Fault
		}
		return Value{Kind: KindArray, Elems: els, Shape: s, Fault: flt}
	}
	return a
}

func krylovDot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func krylovNorm2(a []float64) float64 {
	return math.Sqrt(krylovDot(a, a))
}

func runKrylovPCGDouble(
	b, x0 []float64,
	tol float64,
	maxIters int,
	applyOp func([]float64) ([]float64, FaultMask, error),
	applyPre func([]float64) ([]float64, FaultMask, error),
) ([]float64, FaultMask, error) {
	n := len(b)
	x := append([]float64(nil), x0...)
	normB := krylovNorm2(b)
	denom := normB
	if denom == 0.0 {
		denom = 1.0
	}
	ax, flt, err := applyOp(x)
	if err != nil {
		return nil, FaultNone, err
	}
	if flt != FaultNone {
		return make([]float64, n), flt, nil
	}
	r := make([]float64, n)
	for i := 0; i < n; i++ {
		r[i] = b[i] - ax[i]
	}
	nr := krylovNorm2(r)
	if math.IsNaN(nr) || math.IsInf(nr, 0) {
		return make([]float64, n), FaultNonFinite, nil
	}
	if nr <= tol*denom {
		return x, FaultNone, nil
	}
	if maxIters == 0 {
		return x, FaultNoConverge, nil
	}
	z, flt, err := applyPre(r)
	if err != nil {
		return nil, FaultNone, err
	}
	if flt != FaultNone {
		return make([]float64, n), flt, nil
	}
	p := append([]float64(nil), z...)
	rz := krylovDot(r, z)
	if math.IsNaN(rz) || math.IsInf(rz, 0) {
		return make([]float64, n), FaultNoConverge, nil
	}
	for iter := 0; iter < maxIters; iter++ {
		ap, flt, err := applyOp(p)
		if err != nil {
			return nil, FaultNone, err
		}
		if flt != FaultNone {
			return make([]float64, n), flt, nil
		}
		pAp := krylovDot(p, ap)
		if math.IsNaN(pAp) || math.IsInf(pAp, 0) || pAp <= 0.0 {
			return make([]float64, n), FaultNoConverge, nil
		}
		alpha := rz / pAp
		for i := 0; i < n; i++ {
			x[i] += alpha * p[i]
			r[i] -= alpha * ap[i]
		}
		nr = krylovNorm2(r)
		if math.IsNaN(nr) || math.IsInf(nr, 0) {
			return make([]float64, n), FaultNonFinite, nil
		}
		if nr <= tol*denom {
			return x, FaultNone, nil
		}
		if iter+1 >= maxIters {
			break
		}
		z, flt, err = applyPre(r)
		if err != nil {
			return nil, FaultNone, err
		}
		if flt != FaultNone {
			return make([]float64, n), flt, nil
		}
		rzNew := krylovDot(r, z)
		if math.IsNaN(rzNew) || math.IsInf(rzNew, 0) || rz == 0.0 {
			return make([]float64, n), FaultNoConverge, nil
		}
		beta := rzNew / rz
		for i := 0; i < n; i++ {
			p[i] = z[i] + beta*p[i]
		}
		rz = rzNew
	}
	return x, FaultNoConverge, nil
}

func runKrylovBiCGSTABDouble(
	b, x0 []float64,
	tol float64,
	maxIters int,
	applyOp func([]float64) ([]float64, FaultMask, error),
	applyPre func([]float64) ([]float64, FaultMask, error),
) ([]float64, FaultMask, error) {
	n := len(b)
	x := append([]float64(nil), x0...)
	normB := krylovNorm2(b)
	denom := normB
	if denom == 0.0 {
		denom = 1.0
	}
	ax, flt, err := applyOp(x)
	if err != nil {
		return nil, FaultNone, err
	}
	if flt != FaultNone {
		return make([]float64, n), flt, nil
	}
	r := make([]float64, n)
	for i := 0; i < n; i++ {
		r[i] = b[i] - ax[i]
	}
	nrBi := krylovNorm2(r)
	if math.IsNaN(nrBi) || math.IsInf(nrBi, 0) {
		return make([]float64, n), FaultNonFinite, nil
	}
	if nrBi <= tol*denom {
		return x, FaultNone, nil
	}
	rHat := append([]float64(nil), r...)
	p := make([]float64, n)
	v := make([]float64, n)
	s := make([]float64, n)
	rho := 1.0
	alpha := 1.0
	omega := 1.0
	for iter := 0; iter < maxIters; iter++ {
		rhoNew := krylovDot(rHat, r)
		if math.IsNaN(rhoNew) || math.IsInf(rhoNew, 0) || rhoNew == 0.0 {
			return make([]float64, n), FaultNoConverge, nil
		}
		if iter == 0 {
			copy(p, r)
		} else {
			if omega == 0.0 || rho == 0.0 {
				return make([]float64, n), FaultNoConverge, nil
			}
			beta := (rhoNew / rho) * (alpha / omega)
			for i := 0; i < n; i++ {
				p[i] = r[i] + beta*(p[i]-omega*v[i])
			}
		}
		pHat, flt, err := applyPre(p)
		if err != nil {
			return nil, FaultNone, err
		}
		if flt != FaultNone {
			return make([]float64, n), flt, nil
		}
		vOut, flt, err := applyOp(pHat)
		if err != nil {
			return nil, FaultNone, err
		}
		if flt != FaultNone {
			return make([]float64, n), flt, nil
		}
		v = vOut
		rHatV := krylovDot(rHat, v)
		if math.IsNaN(rHatV) || math.IsInf(rHatV, 0) || rHatV == 0.0 {
			return make([]float64, n), FaultNoConverge, nil
		}
		alpha = rhoNew / rHatV
		for i := 0; i < n; i++ {
			s[i] = r[i] - alpha*v[i]
		}
		ns := krylovNorm2(s)
		if math.IsNaN(ns) || math.IsInf(ns, 0) {
			return make([]float64, n), FaultNonFinite, nil
		}
		if ns <= tol*denom {
			for i := 0; i < n; i++ {
				x[i] += alpha * pHat[i]
			}
			return x, FaultNone, nil
		}
		sHat, flt, err := applyPre(s)
		if err != nil {
			return nil, FaultNone, err
		}
		if flt != FaultNone {
			return make([]float64, n), flt, nil
		}
		tVec, flt, err := applyOp(sHat)
		if err != nil {
			return nil, FaultNone, err
		}
		if flt != FaultNone {
			return make([]float64, n), flt, nil
		}
		tt := krylovDot(tVec, tVec)
		if math.IsNaN(tt) || math.IsInf(tt, 0) || tt == 0.0 {
			return make([]float64, n), FaultNoConverge, nil
		}
		omega = krylovDot(tVec, s) / tt
		if math.IsNaN(omega) || math.IsInf(omega, 0) {
			return make([]float64, n), FaultNoConverge, nil
		}
		for i := 0; i < n; i++ {
			x[i] += alpha*pHat[i] + omega*sHat[i]
			r[i] = s[i] - omega*tVec[i]
		}
		rho = rhoNew
		nrBi = krylovNorm2(r)
		if math.IsNaN(nrBi) || math.IsInf(nrBi, 0) {
			return make([]float64, n), FaultNonFinite, nil
		}
		if nrBi <= tol*denom {
			return x, FaultNone, nil
		}
	}
	return x, FaultNoConverge, nil
}

// luFactorDouble performs deterministic partial-pivoted Doolittle LU factorization (`P * A = L * U`)
// in 64-bit IEEE double (strict `>` tie-break keeps lowest row index for G5 determinism).
func luFactorDouble(a []float64, n int) ([]float64, []int32, FaultMask) {
	lu := make([]float64, n*n)
	perm := make([]int32, n)
	for i := 0; i < n; i++ {
		perm[i] = int32(i)
	}
	if n == 0 {
		return lu, perm, FaultNone
	}
	normA := 0.0
	for i, v := range a {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return make([]float64, n*n), perm, FaultNonFinite
		}
		av := math.Abs(v)
		if av > normA {
			normA = av
		}
		lu[i] = v
	}
	if normA == 0.0 {
		return make([]float64, n*n), perm, FaultNoConverge
	}
	pivTol := 1e-14 * normA
	for k := 0; k < n; k++ {
		p := k
		maxAbs := math.Abs(lu[k*n+k])
		for i := k + 1; i < n; i++ {
			v := math.Abs(lu[i*n+k])
			if v > maxAbs {
				maxAbs = v
				p = i
			}
		}
		if math.IsNaN(maxAbs) || math.IsInf(maxAbs, 0) || maxAbs <= pivTol {
			return make([]float64, n*n), perm, FaultNoConverge
		}
		if p != k {
			perm[k], perm[p] = perm[p], perm[k]
			rk := k * n
			rp := p * n
			for j := 0; j < n; j++ {
				lu[rk+j], lu[rp+j] = lu[rp+j], lu[rk+j]
			}
		}
		piv := lu[k*n+k]
		rk := k * n
		for i := k + 1; i < n; i++ {
			ri := i * n
			lik := lu[ri+k] / piv
			lu[ri+k] = lik
			for j := k + 1; j < n; j++ {
				lu[ri+j] -= lik * lu[rk+j]
			}
		}
	}
	for _, v := range lu {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return make([]float64, n*n), perm, FaultNonFinite
		}
	}
	return lu, perm, FaultNone
}

// luSolveFactoredDouble solves `A x = b` (`transpose == false`) or `A^T x = b` (`transpose == true`)
// in O(N^2) from Doolittle factors `(lu, perm)` where `P * A = L * U`.
func luSolveFactoredDouble(lu []float64, perm []int32, b []float64, n int, transpose bool) ([]float64, FaultMask) {
	x := make([]float64, n)
	if n == 0 {
		return x, FaultNone
	}
	for i := 0; i < n; i++ {
		if perm[i] < 0 || int(perm[i]) >= n {
			return make([]float64, n), FaultOOB
		}
		if math.IsNaN(b[i]) || math.IsInf(b[i], 0) {
			return make([]float64, n), FaultNonFinite
		}
	}
	for _, v := range lu {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return make([]float64, n), FaultNonFinite
		}
	}
	y := make([]float64, n)
	if !transpose {
		// L y = P b
		for i := 0; i < n; i++ {
			s := b[perm[i]]
			ri := i * n
			for j := 0; j < i; j++ {
				s -= lu[ri+j] * y[j]
			}
			y[i] = s
		}
		// U x = y
		for i := n - 1; i >= 0; i-- {
			s := y[i]
			ri := i * n
			for j := i + 1; j < n; j++ {
				s -= lu[ri+j] * x[j]
			}
			d := lu[ri+i]
			if d == 0.0 || math.IsNaN(d) || math.IsInf(d, 0) {
				return make([]float64, n), FaultNoConverge
			}
			x[i] = s / d
		}
	} else {
		// U^T y = b
		for i := 0; i < n; i++ {
			s := b[i]
			for j := 0; j < i; j++ {
				s -= lu[j*n+i] * y[j]
			}
			d := lu[i*n+i]
			if d == 0.0 || math.IsNaN(d) || math.IsInf(d, 0) {
				return make([]float64, n), FaultNoConverge
			}
			y[i] = s / d
		}
		// L^T z = y, then x = P^T z (x[perm[i]] = z[i])
		z := make([]float64, n)
		for i := n - 1; i >= 0; i-- {
			s := y[i]
			for j := i + 1; j < n; j++ {
				s -= lu[j*n+i] * z[j]
			}
			z[i] = s
		}
		for i := 0; i < n; i++ {
			x[perm[i]] = z[i]
		}
	}
	for _, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return make([]float64, n), FaultNonFinite
		}
	}
	return x, FaultNone
}
