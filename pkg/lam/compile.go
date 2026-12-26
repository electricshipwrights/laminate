package lam

import (
	"encoding/binary"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// Target selects 64-bit C99 oracle codegen, split-precision C99 emulation (`c-emu`), or Apple Metal MSL GPU codegen.
type Target int

const (
	TargetC     Target = iota // 64-bit IEEE `double` oracle & CPU kernel library (`double*` buffers)
	TargetMetal               // Split-precision `float` + `df64` Apple Metal GPU (`float*` 32-bit word buffers; `f64` = 2 words IEEE-754 double)
	TargetCEmu                // Split-precision `float` + `df64` C99 emulator (`float*` 32-bit word buffers; `f64` = 2 words IEEE-754 double)
)

// FlatCountForTarget returns the number of flat buffer elements (`double` slots on TargetC;
// 32-bit `float` words on TargetMetal / TargetCEmu, where `f64` occupies 2 words = 8 bytes) occupied by `s`.
// Note: `KindZeroCot` occupies 0 slots on all targets!
func FlatCountForTarget(s Shape, target Target) int {
	switch s.Kind {
	case KindZeroCot:
		return 0
	case KindFloat64:
		if target == TargetC {
			return 1
		}
		return 2
	case KindFloat, KindFloatLit, KindInt, KindBool:
		return 1
	case KindPair:
		return FlatCountForTarget(*s.Left, target) + FlatCountForTarget(*s.Right, target)
	case KindShape:
		sum := 0
		for _, sl := range s.SlotShapes {
			sum += FlatCountForTarget(sl, target)
		}
		return sum
	case KindArray:
		return s.ArrayLen * FlatCountForTarget(*s.Elem, target)
	default:
		return 0
	}
}

// FlatCount returns the number of 32-bit ABI words occupied by `s` on TargetMetal / TargetCEmu
// (1 word for `f32`/`i32`/`bool`, 2 words for `f64`, 0 words for `ZeroCot`).
func FlatCount(s Shape) int {
	return FlatCountForTarget(s, TargetMetal)
}

// FlatCount64 returns the number of 64-bit `double` slots occupied by `s` on TargetC (the 64-bit C99 oracle).
func FlatCount64(s Shape) int {
	return FlatCountForTarget(s, TargetC)
}

// FlattenValue serializes any Laminate data Value into flat float32 coordinates (1 per scalar leaf, used by unit-test helpers).
func FlattenValue(v Value, dst *[]float32) {
	switch v.Kind {
	case KindZeroCot:
		// 0 slots
	case KindFloat, KindFloat64, KindFloatLit:
		*dst = append(*dst, v.AsF32())
	case KindInt:
		*dst = append(*dst, float32(v.I32))
	case KindBool:
		if v.Bool {
			*dst = append(*dst, 1.0)
		} else {
			*dst = append(*dst, 0.0)
		}
	case KindPair:
		FlattenValue(*v.Left, dst)
		FlattenValue(*v.Right, dst)
	case KindShape:
		for _, fv := range v.Fields {
			FlattenValue(fv, dst)
		}
	case KindArray:
		for _, el := range v.Elems {
			FlattenValue(el, dst)
		}
	}
}

// UnflattenValue reconstructs a Laminate data Value of the given Shape from flat float32 coordinates (1 per scalar leaf).
func UnflattenValue(s Shape, src []float32, offset *int) Value {
	switch s.Kind {
	case KindZeroCot:
		return ZeroCotVal()
	case KindFloat, KindFloatLit:
		v := src[*offset]
		*offset++
		return FloatVal(v)
	case KindFloat64:
		v := src[*offset]
		*offset++
		return Float64Val(float64(v))
	case KindInt:
		v := int32(math.Round(float64(src[*offset])))
		*offset++
		return IntVal(v)
	case KindBool:
		v := src[*offset] != 0.0
		*offset++
		return BoolVal(v)
	case KindPair:
		l := UnflattenValue(*s.Left, src, offset)
		r := UnflattenValue(*s.Right, src, offset)
		pv, _ := PairVal(l, r)
		return pv
	case KindShape:
		fields := make([]Value, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fields[i] = UnflattenValue(sl, src, offset)
		}
		sv, _ := ShapeVal(s, fields)
		return sv
	case KindArray:
		elems := make([]Value, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			elems[i] = UnflattenValue(*s.Elem, src, offset)
		}
		av, _ := ArrayVal(elems)
		return av
	}
	return FloatVal(0)
}

// FlattenValue64 serializes a Laminate data Value into 64-bit `double` slots for TargetC (the 64-bit C99 oracle).
func FlattenValue64(v Value, dst *[]float64) {
	switch v.Kind {
	case KindZeroCot:
	case KindFloat, KindFloat64, KindFloatLit:
		*dst = append(*dst, v.AsF64())
	case KindInt:
		*dst = append(*dst, float64(v.I32))
	case KindBool:
		if v.Bool {
			*dst = append(*dst, 1.0)
		} else {
			*dst = append(*dst, 0.0)
		}
	case KindPair:
		FlattenValue64(*v.Left, dst)
		FlattenValue64(*v.Right, dst)
	case KindShape:
		for _, fv := range v.Fields {
			FlattenValue64(fv, dst)
		}
	case KindArray:
		for _, el := range v.Elems {
			FlattenValue64(el, dst)
		}
	}
}

// UnflattenValue64 reconstructs a Laminate data Value from 64-bit `double` slots produced by TargetC.
func UnflattenValue64(s Shape, src []float64, offset *int) Value {
	switch s.Kind {
	case KindZeroCot:
		return ZeroCotVal()
	case KindFloat, KindFloatLit:
		v := src[*offset]
		*offset++
		return FloatVal64(v)
	case KindFloat64:
		v := src[*offset]
		*offset++
		return Float64Val(v)
	case KindInt:
		v := int32(math.Round(src[*offset]))
		*offset++
		return IntVal(v)
	case KindBool:
		v := src[*offset] != 0.0
		*offset++
		return BoolVal(v)
	case KindPair:
		l := UnflattenValue64(*s.Left, src, offset)
		r := UnflattenValue64(*s.Right, src, offset)
		pv, _ := PairVal(l, r)
		return pv
	case KindShape:
		fields := make([]Value, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fields[i] = UnflattenValue64(sl, src, offset)
		}
		sv, _ := ShapeVal(s, fields)
		return sv
	case KindArray:
		elems := make([]Value, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			elems[i] = UnflattenValue64(*s.Elem, src, offset)
		}
		av, _ := ArrayVal(elems)
		return av
	}
	return FloatVal(0)
}

// FlattenValueSplitWords serializes a Laminate data Value into little-endian 32-bit words for TargetMetal / TargetCEmu
// (`f32`/`i32`/`bool` = 1 32-bit word with bit-exact `uint32` for `i32`; `f64` = 2 32-bit words encoding IEEE-754 binary64 `double`).
func FlattenValueSplitWords(v Value, dst *[]uint32) {
	switch v.Kind {
	case KindZeroCot:
	case KindFloat, KindFloatLit:
		*dst = append(*dst, math.Float32bits(v.AsF32()))
	case KindFloat64:
		bits := math.Float64bits(v.AsF64())
		*dst = append(*dst, uint32(bits), uint32(bits>>32))
	case KindInt:
		*dst = append(*dst, uint32(v.I32))
	case KindBool:
		if v.Bool {
			*dst = append(*dst, 1)
		} else {
			*dst = append(*dst, 0)
		}
	case KindPair:
		FlattenValueSplitWords(*v.Left, dst)
		FlattenValueSplitWords(*v.Right, dst)
	case KindShape:
		for _, fv := range v.Fields {
			FlattenValueSplitWords(fv, dst)
		}
	case KindArray:
		for _, el := range v.Elems {
			FlattenValueSplitWords(el, dst)
		}
	}
}

// UnflattenValueSplitWords reconstructs a Laminate data Value from little-endian 32-bit words produced by TargetMetal / TargetCEmu.
func UnflattenValueSplitWords(s Shape, src []uint32, offset *int) Value {
	switch s.Kind {
	case KindZeroCot:
		return ZeroCotVal()
	case KindFloat, KindFloatLit:
		f := math.Float32frombits(src[*offset])
		*offset++
		return FloatVal64(float64(f))
	case KindFloat64:
		lo := uint64(src[*offset])
		hi := uint64(src[*offset+1])
		*offset += 2
		return Float64Val(math.Float64frombits((hi << 32) | lo))
	case KindInt:
		v := int32(src[*offset])
		*offset++
		return IntVal(v)
	case KindBool:
		b := src[*offset] != 0
		*offset++
		return BoolVal(b)
	case KindPair:
		l := UnflattenValueSplitWords(*s.Left, src, offset)
		r := UnflattenValueSplitWords(*s.Right, src, offset)
		pv, _ := PairVal(l, r)
		return pv
	case KindShape:
		fields := make([]Value, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fields[i] = UnflattenValueSplitWords(sl, src, offset)
		}
		sv, _ := ShapeVal(s, fields)
		return sv
	case KindArray:
		elems := make([]Value, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			elems[i] = UnflattenValueSplitWords(*s.Elem, src, offset)
		}
		av, _ := ArrayVal(elems)
		return av
	}
	return FloatVal(0)
}

func EncodeWordsBytes(words []uint32) []byte {
	buf := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(buf[i*4:], w)
	}
	return buf
}

// SymVal is a compile-time symbolic value during SROA + pull-array lowering.
// Tuples, nominal shapes, ZeroCot, lexical bindings, rotate, slice, and shift3d
// manipulate SymVal structures purely at compile time with zero runtime overhead.
type polySpecKey struct {
	id   int
	kind Kind
}

type polyOpKind int

const (
	polyNone polyOpKind = iota
	polyFromI32
	polyPhi64
	polySelect
	polyBranch
	polyAdd
	polySub
	polyMul
	polyDiv
	polyNeg
	polySin
	polyCos
	polyExp
	polySqrt
	polyLn
	polyRsqrt
	polyAtan2
	polySelectPrec
)

func polyOpFromPrim(op ast.PrimOp) polyOpKind {
	switch op {
	case ast.OpAdd:
		return polyAdd
	case ast.OpSub:
		return polySub
	case ast.OpMul:
		return polyMul
	case ast.OpDiv:
		return polyDiv
	case ast.OpNeg:
		return polyNeg
	case ast.OpSin:
		return polySin
	case ast.OpCos:
		return polyCos
	case ast.OpExp:
		return polyExp
	case ast.OpSqrt:
		return polySqrt
	case ast.OpLn:
		return polyLn
	case ast.OpRsqrt:
		return polyRsqrt
	case ast.OpAtan2:
		return polyAtan2
	case ast.OpSelectPrec:
		return polySelectPrec
	}
	return polyNone
}

func (p polyOpKind) primOp() ast.PrimOp {
	switch p {
	case polyAdd:
		return ast.OpAdd
	case polySub:
		return ast.OpSub
	case polyMul:
		return ast.OpMul
	case polyDiv:
		return ast.OpDiv
	case polyNeg:
		return ast.OpNeg
	case polySin:
		return ast.OpSin
	case polyCos:
		return ast.OpCos
	case polyExp:
		return ast.OpExp
	case polySqrt:
		return ast.OpSqrt
	case polyLn:
		return ast.OpLn
	case polyRsqrt:
		return ast.OpRsqrt
	case polyAtan2:
		return ast.OpAtan2
	case polySelectPrec:
		return ast.OpSelectPrec
	}
	return ast.OpNone
}

type SymVal struct {
	Kind          Kind
	Shape         Shape
	Expr          string     // C/MSL SSA scalar expression for KindFloat, KindFloat64, KindInt, KindBool
	FaultExpr     string     // C/MSL uint32_t/uint expression for value-carried fault taint ("" == compile-time 0u)
	ConstF64      float64    // exact 64-bit compile-time value when Kind == KindFloatLit && PolyOp == polyNone
	PolyID        int        // unique DAG node ID (> 0) for memoizing `specializeFloatSym` on non-constant `KindFloatLit`
	PolyOp        polyOpKind // deferred polymorphic float op
	PolyCond      string     // condition expression when PolyOp == polySelect / polyBranch
	PolyCondFault string     // condition fault taint when PolyOp == polySelect / polyBranch
	PolyA         *SymVal    // left/unary/true operand for PolyOp
	PolyB         *SymVal    // right/false operand for PolyOp
	Left          *SymVal    // KindPair
	Right         *SymVal    // KindPair
	Fields        []SymVal   // KindShape
	Arr           *SymArray
	Lazy          *lazySymLeaf // non-nil for an unforced dominator-sunk `.lay` view scalar leaf

	// KindQuot (compile-time lexical block closure):
	QuotParams  []string
	QuotBody    ast.Body
	QuotCapt    map[string]SymVal
	QuotHasSelf bool
	QuotSelf    *SymVal
}

type lazySymLeaf struct {
	id       int
	shape    Shape
	mayFault bool
	compute  func(c *compiler) SymVal
	cache    []scopedSymVal
}

func (lf *lazySymLeaf) force(c *compiler) SymVal {
	for i := len(lf.cache) - 1; i >= 0; i-- {
		if c.isScopedEntryValid(lf.cache[i]) {
			return lf.cache[i].val
		}
	}
	savedLCA := c.curLCABlock
	c.curLCABlock = nil
	v := lf.compute(c)
	c.curLCABlock = savedLCA
	lf.cache = append(lf.cache, scopedSymVal{
		scopeID: c.currentScopeID(),
		epochID: c.currentEpochID(),
		inConst: c.inConst,
		val:     v,
	})
	return v
}

type shift3DDimsKey struct {
	dimsExpr string
	lenExpr  string
}

type shift3DDimsInfo struct {
	scopeID  int
	epochID  int
	inConst  bool
	lenV     SymVal
	validV   SymVal
	dimFault string
	nxSafe   SymVal
	nySafe   SymVal
	nzSafe   SymVal
}

type shift3DCoordKey struct {
	nxSafe  string
	nySafe  string
	nzSafe  string
	idxExpr string
}

type scopedShift3DCoords struct {
	scopeID int
	epochID int
	inConst bool
	ixV     SymVal
	iyV     SymVal
	izV     SymVal
}

type scopedSymVal struct {
	scopeID int
	epochID int
	inConst bool
	val     SymVal
}

type SymArray struct {
	Len            int
	LenExpr        string // non-empty for runtime-sized `.lay` read-only captured Buffers (indexed read / size only)
	ElemShape      Shape
	IsComputed     bool           // true if produced by a pull map combinator and not yet materialized
	ArrFault       string         // optional array-wide taint expression
	StaticElems    []SymVal       // optional unboxed register elements for small fixed-size arrays (`OpArrLit` / constant `OpUpdated`)
	LazyConstElems []SymVal       // optional unforced lazy elements for constant-index `.at(k)` on fixed-size `.lay` view array fields
	LazyDynLeaves  []*lazySymLeaf // lazy leaves inside elements when indexed dynamically
	ElemAt         func(c *compiler, idxExpr string) (SymVal, error)
	RotBase        *SymArray
	RotConst       int
	elemCache      map[string][]scopedSymVal
}

func newComputedSymArray(length int, elemShape Shape, compute func(cc *compiler, idxExpr string) (SymVal, error)) *SymArray {
	arr := &SymArray{
		Len:        length,
		ElemShape:  elemShape,
		IsComputed: true,
		elemCache:  map[string][]scopedSymVal{},
	}
	arr.ElemAt = func(cc *compiler, idxExpr string) (SymVal, error) {
		if entries := arr.elemCache[idxExpr]; len(entries) > 0 {
			for i := len(entries) - 1; i >= 0; i-- {
				if cc.isScopedEntryValid(entries[i]) {
					return entries[i].val, nil
				}
			}
		}
		v, err := compute(cc, idxExpr)
		if err != nil {
			return SymVal{}, err
		}
		arr.elemCache[idxExpr] = append(arr.elemCache[idxExpr], scopedSymVal{
			scopeID: cc.currentScopeID(),
			epochID: cc.currentEpochID(),
			val:     v,
		})
		return v, nil
	}
	return arr
}

type symEnv struct {
	vars    map[string]SymVal
	hasSelf bool
	self    SymVal
}

// MaxTrigDomainRad (`2^33 = 8,589,934,592` rad) is the maximum supported `|x|` for `sin` and `cos`:
// within `[-2^33, 2^33]`, 49-bit `df64` on `c-emu` and Metal retains >= 16 fractional radian bits (`< 7.6e-6` rad);
// outside this domain (or on non-finite inputs), VM, C, and `c-emu` trap rather than returning truncated phase or NaN.
const MaxTrigDomainRad = 8589934592.0

// MaxArrayLen is the largest array length (and flat ABI buffer size) Laminate accepts: generated C and Metal
// index arrays and buffers with 32-bit `int`.
const MaxArrayLen = math.MaxInt32

const (
	maxCStackScratchWords        = 8192
	maxMetalMatArrayWords        = 2048
	maxMetalOptionalScratchWords = 6144  // caps optional CSE pull-array materialization so mandatory scan buffers keep budget
	maxMetalTotalScratchWords    = 16000 // 62.5 KB (fits within Apple M1/Silicon Metal's 64 KB per-thread stack limit while rejecting >= 16384)
	maxCompiledSSATemps          = 65536
)

type compiler struct {
	target            Target
	fnName            string
	corpus            *ast.Corpus
	shapes            map[string]ast.ShapeDecl
	consts            map[string]ast.ConstDecl
	knownConsts       map[string]Value
	constCache        map[string]SymVal
	fileConstDecls    []string
	nextTableID       int
	constLines        []string
	nextConstID       int
	inConst           bool
	modMethods        map[string]ast.MethodDecl
	lines             []string
	indent            int
	nextID            int
	depth             int
	usesDF64          bool
	usesDD64          bool
	hasHoistedDF64    bool
	metalScratchWords int
	heapScopes        [][]string
	nextScopeID       int
	scopeStack        []int
	activeScopes      map[int]bool
	nextEpochID       int
	epochStack        []int
	activeEpochs      map[int]bool
	pureIdxCSE        map[string][]scopedSymVal
	nextPolyID        int
	polyScopes        []map[polySpecKey]SymVal
	faultNodes        map[string]faultNode
	viewFaults        []string
	nextLazyLeafID    int
	inLCARegion       bool
	curLCABlock       *lcaBlockNode
	lazyViewErr       error
	shift3DDimsCache  map[shift3DDimsKey][]shift3DDimsInfo
	shift3DCoordCache map[shift3DCoordKey][]scopedShift3DCoords
}

func (c *compiler) recordViewFault(flt string) {
	if flt != "" {
		for _, prev := range c.viewFaults {
			if prev == flt {
				return
			}
		}
		c.viewFaults = append(c.viewFaults, flt)
	}
}

func (c *compiler) newLazyScalarSym(s Shape, mayFault bool, compute func(cc *compiler) SymVal) SymVal {
	s = DefaultConcreteShape(s)
	c.nextLazyLeafID++
	lf := &lazySymLeaf{
		id:       c.nextLazyLeafID,
		shape:    s,
		mayFault: mayFault,
		compute:  compute,
	}
	return SymVal{
		Kind:  s.Kind,
		Shape: s,
		Lazy:  lf,
	}
}

func (c *compiler) forceSym(v SymVal) SymVal {
	if v.Lazy == nil {
		return v
	}
	extraFault := v.FaultExpr
	forced := v.Lazy.force(c)
	if extraFault != "" {
		forced.FaultExpr = c.orFaultExprs(forced.FaultExpr, extraFault)
	}
	return forced
}

func newCompiler(c *ast.Corpus, target Target) *compiler {
	if c == nil {
		c = &ast.Corpus{Module: "Main"}
	}
	return &compiler{
		target:       target,
		corpus:       c,
		shapes:       c.ShapeMap(),
		consts:       c.ConstMap(),
		constCache:   map[string]SymVal{},
		modMethods:   c.ModuleMethodMap(),
		indent:       1,
		heapScopes:   [][]string{nil},
		nextScopeID:  1,
		scopeStack:   []int{0},
		activeScopes: map[int]bool{0: true},
		nextEpochID:  1,
		epochStack:   []int{0},
		activeEpochs: map[int]bool{0: true},
		pureIdxCSE:   map[string][]scopedSymVal{},
		polyScopes:   []map[polySpecKey]SymVal{{}},
		faultNodes:   map[string]faultNode{},
	}
}

func (c *compiler) currentScopeID() int {
	if c.inConst || len(c.scopeStack) == 0 {
		return 0
	}
	return c.scopeStack[len(c.scopeStack)-1]
}

func (c *compiler) isScopeActive(id int) bool {
	if id == 0 {
		return true
	}
	return !c.inConst && c.activeScopes[id]
}

func (c *compiler) pushLexicalScope() {
	c.pushLexicalScopeID()
}

func (c *compiler) pushLexicalScopeID() int {
	id := c.nextScopeID
	c.nextScopeID++
	c.scopeStack = append(c.scopeStack, id)
	c.activeScopes[id] = true
	return id
}

func (c *compiler) suspendLexicalScope(id int) {
	if len(c.scopeStack) > 1 && c.scopeStack[len(c.scopeStack)-1] == id {
		c.scopeStack = c.scopeStack[:len(c.scopeStack)-1]
	}
	delete(c.activeScopes, id)
}

func (c *compiler) resumeLexicalScope(id int) {
	if id > 0 {
		c.scopeStack = append(c.scopeStack, id)
		c.activeScopes[id] = true
	}
}

func (c *compiler) popLexicalScope() {
	if len(c.scopeStack) <= 1 {
		return
	}
	top := c.scopeStack[len(c.scopeStack)-1]
	c.scopeStack = c.scopeStack[:len(c.scopeStack)-1]
	delete(c.activeScopes, top)
}

func (c *compiler) currentEpochID() int {
	if len(c.epochStack) == 0 {
		return 0
	}
	return c.epochStack[len(c.epochStack)-1]
}

func (c *compiler) pushEpoch() {
	if c.activeEpochs == nil {
		c.activeEpochs = map[int]bool{0: true}
	}
	if c.nextEpochID <= 0 {
		c.nextEpochID = 1
	}
	id := c.nextEpochID
	c.nextEpochID++
	c.epochStack = append(c.epochStack, id)
	c.activeEpochs[id] = true
}

func (c *compiler) isScopeAndEpochValid(scopeID int, epochID int, entryInConst bool) bool {
	if c.activeEpochs != nil {
		if !c.activeEpochs[epochID] {
			return false
		}
	} else if epochID != 0 {
		return false
	}
	if c.inConst && !entryInConst {
		return false
	}
	if entryInConst {
		return true
	}
	return c.isScopeActive(scopeID)
}

func (c *compiler) isScopedEntryValid(e scopedSymVal) bool {
	return c.isScopeAndEpochValid(e.scopeID, e.epochID, e.inConst)
}

func (c *compiler) letPureIndex(expr string) SymVal {
	if entries := c.pureIdxCSE[expr]; len(entries) > 0 {
		for i := len(entries) - 1; i >= 0; i-- {
			if c.isScopedEntryValid(entries[i]) {
				return entries[i].val
			}
		}
	}
	v := c.letScalar(KindInt, expr)
	c.pureIdxCSE[expr] = append(c.pureIdxCSE[expr], scopedSymVal{
		scopeID: c.currentScopeID(),
		epochID: c.currentEpochID(),
		inConst: c.inConst,
		val:     v,
	})
	return v
}

func (c *compiler) allocPolyID() int {
	c.nextPolyID++
	return c.nextPolyID
}

func (c *compiler) pushPolyScope() {
	c.polyScopes = append(c.polyScopes, map[polySpecKey]SymVal{})
}

func (c *compiler) popPolyScope() {
	if len(c.polyScopes) > 1 {
		c.polyScopes = c.polyScopes[:len(c.polyScopes)-1]
	}
}

func (c *compiler) lookupPolySpec(key polySpecKey) (SymVal, bool) {
	for i := len(c.polyScopes) - 1; i >= 0; i-- {
		if sv, ok := c.polyScopes[i][key]; ok {
			return sv, true
		}
	}
	return SymVal{}, false
}

func (c *compiler) recordPolySpec(key polySpecKey, sv SymVal) {
	if len(c.polyScopes) == 0 {
		c.polyScopes = []map[polySpecKey]SymVal{{}}
	}
	idx := len(c.polyScopes) - 1
	if c.inConst {
		idx = 0
	}
	if c.polyScopes[idx] == nil {
		c.polyScopes[idx] = map[polySpecKey]SymVal{}
	}
	c.polyScopes[idx][key] = sv
}

func (c *compiler) pushHeapScope() {
	c.heapScopes = append(c.heapScopes, nil)
	c.pushPolyScope()
}

func (c *compiler) popAndEmitHeapScope() {
	c.popPolyScope()
	if len(c.heapScopes) <= 1 {
		return
	}
	top := c.heapScopes[len(c.heapScopes)-1]
	c.heapScopes = c.heapScopes[:len(c.heapScopes)-1]
	for i := len(top) - 1; i >= 0; i-- {
		c.emit("free(%s);", top[i])
	}
}

// popHeapScope pops the innermost heap scope without emitting its frees and
// returns the buffers it owned, so the caller can free them at a later point
// in the same C block (after the last read of anything they back).
func (c *compiler) popHeapScope() []string {
	c.popPolyScope()
	if len(c.heapScopes) <= 1 {
		return nil
	}
	top := c.heapScopes[len(c.heapScopes)-1]
	c.heapScopes = c.heapScopes[:len(c.heapScopes)-1]
	return top
}

type compilerCheckpoint struct {
	linesLen          int
	constLinesLen     int
	nextID            int
	nextConstID       int
	usesDF64          bool
	usesDD64          bool
	hasHoistedDF64    bool
	metalScratchWords int
	heapScopeLens     []int
	polyScopesSnap    []map[polySpecKey]SymVal
	nextPolyID        int
	constCacheSnap    map[string]SymVal
	fileConstDeclsLen int
	nextTableID       int
	faultNodesSnap    map[string]faultNode
	scopeStackSnap    []int
	epochStackSnap    []int
	viewFaultsLen     int
	curLCABlockSnap   *lcaBlockNode
	lcaNextChildSnap  map[*lcaBlockNode]int
	lazyViewErrSnap   error
}

func snapshotLCANextChild(blk *lcaBlockNode, out map[*lcaBlockNode]int) {
	if blk == nil {
		return
	}
	if _, seen := out[blk]; seen {
		return
	}
	out[blk] = blk.nextChild
	for _, ch := range blk.children {
		snapshotLCANextChild(ch, out)
	}
}

func (c *compiler) checkpoint() compilerCheckpoint {
	ccSnap := make(map[string]SymVal, len(c.constCache))
	for k, v := range c.constCache {
		ccSnap[k] = v
	}
	fnSnap := make(map[string]faultNode, len(c.faultNodes))
	for k, v := range c.faultNodes {
		fnSnap[k] = v
	}
	heapLens := make([]int, len(c.heapScopes))
	for i, hs := range c.heapScopes {
		heapLens[i] = len(hs)
	}
	polySnap := make([]map[polySpecKey]SymVal, len(c.polyScopes))
	for i, ps := range c.polyScopes {
		cpMap := make(map[polySpecKey]SymVal, len(ps))
		for k, v := range ps {
			cpMap[k] = v
		}
		polySnap[i] = cpMap
	}
	scopeSnap := append([]int(nil), c.scopeStack...)
	epochSnap := append([]int(nil), c.epochStack...)
	var lcaSnap map[*lcaBlockNode]int
	if c.curLCABlock != nil {
		root := c.curLCABlock
		for root.parent != nil {
			root = root.parent
		}
		lcaSnap = map[*lcaBlockNode]int{}
		snapshotLCANextChild(root, lcaSnap)
	}
	c.pushEpoch()
	return compilerCheckpoint{
		linesLen:          len(c.lines),
		constLinesLen:     len(c.constLines),
		nextID:            c.nextID,
		nextConstID:       c.nextConstID,
		usesDF64:          c.usesDF64,
		usesDD64:          c.usesDD64,
		hasHoistedDF64:    c.hasHoistedDF64,
		metalScratchWords: c.metalScratchWords,
		heapScopeLens:     heapLens,
		polyScopesSnap:    polySnap,
		nextPolyID:        c.nextPolyID,
		constCacheSnap:    ccSnap,
		fileConstDeclsLen: len(c.fileConstDecls),
		nextTableID:       c.nextTableID,
		faultNodesSnap:    fnSnap,
		scopeStackSnap:    scopeSnap,
		epochStackSnap:    epochSnap,
		viewFaultsLen:     len(c.viewFaults),
		curLCABlockSnap:   c.curLCABlock,
		lcaNextChildSnap:  lcaSnap,
		lazyViewErrSnap:   c.lazyViewErr,
	}
}

func (c *compiler) restore(cp compilerCheckpoint) {
	c.lines = c.lines[:cp.linesLen]
	c.constLines = c.constLines[:cp.constLinesLen]
	if len(c.viewFaults) > cp.viewFaultsLen {
		c.viewFaults = c.viewFaults[:cp.viewFaultsLen]
	}
	c.nextID = cp.nextID
	c.nextConstID = cp.nextConstID
	c.usesDF64 = cp.usesDF64
	c.usesDD64 = cp.usesDD64
	c.hasHoistedDF64 = cp.hasHoistedDF64
	c.metalScratchWords = cp.metalScratchWords
	if len(c.heapScopes) > len(cp.heapScopeLens) {
		c.heapScopes = c.heapScopes[:len(cp.heapScopeLens)]
	}
	for i := 0; i < len(c.heapScopes) && i < len(cp.heapScopeLens); i++ {
		c.heapScopes[i] = c.heapScopes[i][:cp.heapScopeLens[i]]
	}
	polyRestored := make([]map[polySpecKey]SymVal, len(cp.polyScopesSnap))
	for i, ps := range cp.polyScopesSnap {
		cpMap := make(map[polySpecKey]SymVal, len(ps))
		for k, v := range ps {
			cpMap[k] = v
		}
		polyRestored[i] = cpMap
	}
	c.polyScopes = polyRestored
	c.nextPolyID = cp.nextPolyID
	ccSnap := make(map[string]SymVal, len(cp.constCacheSnap))
	for k, v := range cp.constCacheSnap {
		ccSnap[k] = v
	}
	c.constCache = ccSnap
	fnSnap := make(map[string]faultNode, len(cp.faultNodesSnap))
	for k, v := range cp.faultNodesSnap {
		fnSnap[k] = v
	}
	c.faultNodes = fnSnap
	c.fileConstDecls = c.fileConstDecls[:cp.fileConstDeclsLen]
	c.nextTableID = cp.nextTableID
	if len(cp.scopeStackSnap) > 0 {
		c.scopeStack = append([]int(nil), cp.scopeStackSnap...)
		activeSc := make(map[int]bool, len(cp.scopeStackSnap))
		for _, sid := range cp.scopeStackSnap {
			activeSc[sid] = true
		}
		c.activeScopes = activeSc
	}
	c.epochStack = append([]int(nil), cp.epochStackSnap...)
	activeEp := make(map[int]bool, len(cp.epochStackSnap)+1)
	for _, eid := range cp.epochStackSnap {
		activeEp[eid] = true
	}
	if len(cp.epochStackSnap) == 0 {
		activeEp[0] = true
	}
	c.activeEpochs = activeEp
	c.curLCABlock = cp.curLCABlockSnap
	for blk, nc := range cp.lcaNextChildSnap {
		blk.nextChild = nc
	}
	c.lazyViewErr = cp.lazyViewErrSnap
	for k, entries := range c.shift3DDimsCache {
		kept := entries[:0]
		for _, e := range entries {
			if c.activeEpochs[e.epochID] {
				kept = append(kept, e)
			}
		}
		if len(kept) == 0 {
			delete(c.shift3DDimsCache, k)
		} else {
			c.shift3DDimsCache[k] = kept
		}
	}
	for k, entries := range c.shift3DCoordCache {
		kept := entries[:0]
		for _, e := range entries {
			if c.activeEpochs[e.epochID] {
				kept = append(kept, e)
			}
		}
		if len(kept) == 0 {
			delete(c.shift3DCoordCache, k)
		} else {
			c.shift3DCoordCache[k] = kept
		}
	}
	c.pushEpoch()
}

func (c *compiler) allocLocalScratch(prefix string, elemCType string, totalElems int, caller string) (string, error) {
	if totalElems <= 0 {
		totalElems = 1
	}
	if c.target == TargetMetal {
		budgetWords := totalElems
		if elemCType == "uchar" {
			budgetWords = (totalElems + 3) / 4
		} else if elemCType == "df64" {
			budgetWords = totalElems * 2
		}
		if budgetWords > maxMetalTotalScratchWords {
			return "", fmt.Errorf("%s: local buffer of %d words exceeds Metal per-thread memory limit (%d words)",
				caller, budgetWords, maxMetalTotalScratchWords)
		}
		if c.metalScratchWords+budgetWords > maxMetalTotalScratchWords {
			return "", fmt.Errorf("%s: local buffer of %d words pushes total scratch (%d words) past Metal per-thread memory limit (%d words)",
				caller, budgetWords, c.metalScratchWords+budgetWords, maxMetalTotalScratchWords)
		}
		c.metalScratchWords += budgetWords
		buf := c.fresh(prefix)
		c.emit("%s %s[%d];", elemCType, buf, totalElems)
		return buf, nil
	}
	buf := c.fresh(prefix)
	if totalElems <= maxCStackScratchWords {
		c.emit("%s %s[%d];", elemCType, buf, totalElems)
		return buf, nil
	}
	c.emit("%s* %s = (%s*)calloc(%d, sizeof(%s));", elemCType, buf, elemCType, totalElems, elemCType)
	c.emit("if (!%s) lam_trap(\"%s: out of memory\");", buf, caller)
	if len(c.heapScopes) == 0 {
		c.heapScopes = [][]string{nil}
	}
	idx := len(c.heapScopes) - 1
	c.heapScopes[idx] = append(c.heapScopes[idx], buf)
	return buf, nil
}

func (c *compiler) fresh(prefix string) string {
	if c.inConst {
		c.nextConstID++
		return fmt.Sprintf("cst_%s_%d", prefix, c.nextConstID)
	}
	c.nextID++
	return fmt.Sprintf("%s_%d", prefix, c.nextID)
}

func (c *compiler) emit(format string, args ...any) {
	pad := strings.Repeat("    ", c.indent)
	c.lines = append(c.lines, pad+fmt.Sprintf(format, args...))
}

func (c *compiler) flatSlots(s Shape) int {
	return FlatCountForTarget(s, c.target)
}

func (c *compiler) bufElemType() string {
	if c.target == TargetC {
		return "double"
	}
	return "float"
}

func (c *compiler) cType(k Kind) string {
	switch k {
	case KindFloat, KindFloatLit:
		if c.target == TargetC {
			return "double"
		}
		return "float"
	case KindFloat64:
		if c.target == TargetC {
			return "double"
		}
		c.usesDF64 = true
		return "df64"
	case KindInt:
		return "int"
	case KindBool:
		return "bool"
	}
	if c.target == TargetC {
		return "double"
	}
	return "float"
}

func (c *compiler) letScalar(k Kind, expr string) SymVal {
	if k == KindFloat64 && c.target != TargetC {
		c.usesDF64 = true
	}
	v := c.fresh("v")
	c.emit("const %s %s = %s;", c.cType(k), v, expr)
	return SymVal{Kind: k, Shape: ScalarShape(k), Expr: v}
}

func (c *compiler) faultUintType() string {
	if c.target == TargetMetal {
		return "uint"
	}
	return "uint32_t"
}

func (c *compiler) faultScratchElemType() string {
	if c.target == TargetMetal {
		return "uchar"
	}
	return "uint32_t"
}

func (c *compiler) metalFaultWords(slots int) int {
	if slots <= 0 {
		return 0
	}
	if c.target == TargetMetal {
		return (slots + 3) / 4
	}
	return slots
}

func (c *compiler) letFault(expr string) string {
	if expr == "" || expr == "0u" {
		return ""
	}
	v := c.fresh("flt")
	c.emit("const %s %s = %s;", c.faultUintType(), v, expr)
	c.faultNodes[v] = faultNode{atom: expr}
	return v
}

func (c *compiler) orFaultExprs(exprs ...string) string {
	var uniq []string
	seen := map[string]bool{}
	for _, e := range exprs {
		if e == "" || e == "0u" || seen[e] {
			continue
		}
		seen[e] = true
		uniq = append(uniq, e)
	}
	if len(uniq) == 0 {
		return ""
	}
	if len(uniq) == 1 {
		return uniq[0]
	}
	parts := make([]string, len(uniq))
	for i, u := range uniq {
		parts[i] = "(" + u + ")"
	}
	v := c.letFault(strings.Join(parts, " | "))
	c.faultNodes[v] = faultNode{or: uniq}
	return v
}

func (c *compiler) faultAlwaysIncludes(outFault, targetVar string) bool {
	if targetVar == "" || outFault == "" {
		return false
	}
	if outFault == targetVar {
		return true
	}
	for _, ch := range c.faultNodes[outFault].or {
		if c.faultAlwaysIncludes(ch, targetVar) {
			return true
		}
	}
	return false
}

func (c *compiler) muxFaultExpr(condExpr, tFault, fFault string) string {
	if (tFault == "" || tFault == "0u") && (fFault == "" || fFault == "0u") {
		return ""
	}
	if tFault == fFault {
		return tFault
	}
	tf := tFault
	if tf == "" {
		tf = "0u"
	}
	ff := fFault
	if ff == "" {
		ff = "0u"
	}
	v := c.letFault(fmt.Sprintf("((%s) ? (%s) : (%s))", condExpr, tf, ff))
	c.faultNodes[v] = faultNode{cond: condExpr, t: tf, f: ff}
	return v
}

func (c *compiler) attachFaultToSym(v SymVal, fExpr string) SymVal {
	if fExpr == "" || fExpr == "0u" {
		return v
	}
	switch v.Kind {
	case KindFloat, KindFloat64, KindFloatLit, KindInt, KindBool, KindZeroCot:
		v.FaultExpr = c.orFaultExprs(v.FaultExpr, fExpr)
		return v
	case KindPair:
		l := c.attachFaultToSym(*v.Left, fExpr)
		r := c.attachFaultToSym(*v.Right, fExpr)
		v.Left = &l
		v.Right = &r
		v.FaultExpr = c.orFaultExprs(v.FaultExpr, fExpr)
		return v
	case KindShape:
		cp := make([]SymVal, len(v.Fields))
		for i, fv := range v.Fields {
			cp[i] = c.attachFaultToSym(fv, fExpr)
		}
		v.Fields = cp
		v.FaultExpr = c.orFaultExprs(v.FaultExpr, fExpr)
		return v
	case KindArray:
		src := v.Arr
		combArrFault := c.orFaultExprs(src.ArrFault, fExpr)
		var staticEls []SymVal
		if len(src.StaticElems) == src.Len {
			staticEls = make([]SymVal, src.Len)
			for i := range src.StaticElems {
				staticEls[i] = c.attachFaultToSym(src.StaticElems[i], fExpr)
			}
		}
		var lazyConstEls []SymVal
		if len(src.LazyConstElems) == src.Len {
			lazyConstEls = make([]SymVal, src.Len)
			for i := range src.LazyConstElems {
				lazyConstEls[i] = c.attachFaultToSym(src.LazyConstElems[i], fExpr)
			}
		}
		wrapped := &SymArray{
			Len:            src.Len,
			ElemShape:      src.ElemShape,
			IsComputed:     src.IsComputed,
			ArrFault:       combArrFault,
			StaticElems:    staticEls,
			LazyConstElems: lazyConstEls,
			LazyDynLeaves:  src.LazyDynLeaves,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				el, err := src.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				return cc.attachFaultToSym(el, fExpr), nil
			},
		}
		v.Arr = wrapped
		v.FaultExpr = c.orFaultExprs(v.FaultExpr, fExpr)
		return v
	default:
		return v
	}
}

func symHasAnyFault(v SymVal) bool {
	if v.FaultExpr != "" && v.FaultExpr != "0u" {
		return true
	}
	if v.Lazy != nil && v.Lazy.mayFault {
		return true
	}
	switch v.Kind {
	case KindFloatLit:
		if v.PolyCondFault != "" && v.PolyCondFault != "0u" {
			return true
		}
		if v.PolyA != nil && symHasAnyFault(*v.PolyA) {
			return true
		}
		if v.PolyB != nil && symHasAnyFault(*v.PolyB) {
			return true
		}
	case KindPair:
		return symHasAnyFault(*v.Left) || symHasAnyFault(*v.Right)
	case KindShape:
		for _, fv := range v.Fields {
			if symHasAnyFault(fv) {
				return true
			}
		}
	case KindArray:
		if v.Arr != nil && v.Arr.ArrFault != "" && v.Arr.ArrFault != "0u" {
			return true
		}
	}
	return false
}

func isSimpleCIdent(s string) bool {
	if len(s) == 0 {
		return false
	}
	for i := 0; i < len(s); i++ {
		ch := s[i]
		if !((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_' || (i > 0 && ch >= '0' && ch <= '9')) {
			return false
		}
	}
	return true
}

func isFiniteFloatLiteralExpr(s string) bool {
	trim := strings.TrimSuffix(s, "f")
	if v, err := strconv.ParseFloat(trim, 64); err == nil && !math.IsNaN(v) && !math.IsInf(v, 0) {
		return true
	}
	return false
}

func fmtF32Literal(f float32) string {
	if math.IsNaN(float64(f)) {
		return "(NAN)"
	}
	if math.IsInf(float64(f), 1) {
		return "(INFINITY)"
	}
	if math.IsInf(float64(f), -1) {
		return "(-INFINITY)"
	}
	s := strconv.FormatFloat(float64(f), 'g', 9, 32)
	if !strings.ContainsAny(s, ".eE") {
		s += ".0"
	}
	return s + "f"
}

func fmtI32Literal(v int32) string {
	if v == math.MinInt32 {
		return "(-2147483647 - 1)"
	}
	return strconv.FormatInt(int64(v), 10)
}

func parseConstI32Expr(expr string) (int32, bool) {
	s := strings.TrimSpace(expr)
	if s == "(-2147483647 - 1)" {
		return math.MinInt32, true
	}
	iv, err := strconv.ParseInt(s, 10, 32)
	if err != nil {
		return 0, false
	}
	return int32(iv), true
}

func fmtF64Literal(d float64) string {
	if math.IsNaN(d) {
		return "(NAN)"
	}
	if math.IsInf(d, 1) {
		return "(INFINITY)"
	}
	if math.IsInf(d, -1) {
		return "(-INFINITY)"
	}
	s := strconv.FormatFloat(d, 'g', 17, 64)
	if !strings.ContainsAny(s, ".eE") {
		s += ".0"
	}
	return s
}

func makeConstFloatLitSym(val float64) SymVal {
	return SymVal{
		Kind:     KindFloatLit,
		Shape:    ScalarShape(KindFloatLit),
		ConstF64: val,
		Expr:     fmtF64Literal(val),
	}
}

func (c *compiler) promoteIntToFloatLit(v SymVal) SymVal {
	v = c.forceSym(v)
	if v.Kind != KindInt {
		return v
	}
	if iv, ok := parseConstI32Expr(v.Expr); ok {
		out := makeConstFloatLitSym(float64(iv))
		out.FaultExpr = v.FaultExpr
		return out
	}
	vc := v
	return SymVal{
		Kind:      KindFloatLit,
		Shape:     ScalarShape(KindFloatLit),
		PolyID:    c.allocPolyID(),
		PolyOp:    polyFromI32,
		PolyA:     &vc,
		FaultExpr: v.FaultExpr,
	}
}

func (c *compiler) makePolyBinary(op ast.PrimOp, a, b SymVal) SymVal {
	a = c.forceSym(a)
	b = c.forceSym(b)
	if a.Kind == KindInt {
		a = c.promoteIntToFloatLit(a)
	}
	if b.Kind == KindInt {
		b = c.promoteIntToFloatLit(b)
	}
	if a.Kind == KindFloatLit && a.PolyOp == polyNone && b.Kind == KindFloatLit && b.PolyOp == polyNone {
		av, bv := a.ConstF64, b.ConstF64
		var res float64
		canFold := true
		switch op {
		case ast.OpAdd:
			res = av + bv
		case ast.OpSub:
			res = av - bv
		case ast.OpMul:
			res = av * bv
		case ast.OpDiv:
			if bv == 0.0 {
				canFold = false
			} else {
				res = av / bv
			}
		case ast.OpAtan2:
			if math.IsNaN(av) || math.IsInf(av, 0) || math.IsNaN(bv) || math.IsInf(bv, 0) {
				canFold = false
			} else if av == 0.0 && bv == 0.0 {
				res = 0.0
			} else {
				res = math.Atan2(av, bv)
			}
		default:
			canFold = false
		}
		if canFold && !math.IsNaN(res) && !math.IsInf(res, 0) {
			out := makeConstFloatLitSym(res)
			out.FaultExpr = c.orFaultExprs(a.FaultExpr, b.FaultExpr)
			return out
		}
	}
	ac, bc := a, b
	return SymVal{
		Kind:   KindFloatLit,
		Shape:  ScalarShape(KindFloatLit),
		PolyID: c.allocPolyID(),
		PolyOp: polyOpFromPrim(op),
		PolyA:  &ac,
		PolyB:  &bc,
	}
}

func (c *compiler) makePolyUnary(op ast.PrimOp, a SymVal) SymVal {
	a = c.forceSym(a)
	if a.Kind == KindInt {
		a = c.promoteIntToFloatLit(a)
	}
	if a.Kind == KindFloatLit && a.PolyOp == polyNone {
		av := a.ConstF64
		var res float64
		canFold := true
		switch op {
		case ast.OpNeg:
			res = -av
		case ast.OpSin:
			if !(av >= -MaxTrigDomainRad && av <= MaxTrigDomainRad) {
				canFold = false
			} else {
				res = libmSin(av)
			}
		case ast.OpCos:
			if !(av >= -MaxTrigDomainRad && av <= MaxTrigDomainRad) {
				canFold = false
			} else {
				res = libmCos(av)
			}
		case ast.OpExp:
			res = libmExp(av)
		case ast.OpSqrt:
			if av < -1e-6 || float32(av) < float32(-1e-6) {
				canFold = false
			} else if av < 0.0 {
				res = 0.0
			} else {
				res = math.Sqrt(av)
			}
		case ast.OpLn:
			if av <= 0.0 || float32(av) <= 0.0 {
				canFold = false
			} else {
				res = math.Log(av)
			}
		case ast.OpRsqrt:
			if av <= 0.0 || float32(av) <= 0.0 {
				canFold = false
			} else {
				res = 1.0 / math.Sqrt(av)
			}
		default:
			canFold = false
		}
		if canFold && !math.IsNaN(res) && !math.IsInf(res, 0) {
			out := makeConstFloatLitSym(res)
			out.FaultExpr = a.FaultExpr
			return out
		}
	}
	ac := a
	return SymVal{
		Kind:      KindFloatLit,
		Shape:     ScalarShape(KindFloatLit),
		PolyID:    c.allocPolyID(),
		PolyOp:    polyOpFromPrim(op),
		PolyA:     &ac,
		FaultExpr: a.FaultExpr,
	}
}

func (c *compiler) makePolySelect(condExpr, condFault string, a, b SymVal) SymVal {
	a = c.forceSym(a)
	b = c.forceSym(b)
	if a.Kind == KindInt {
		a = c.promoteIntToFloatLit(a)
	}
	if b.Kind == KindInt {
		b = c.promoteIntToFloatLit(b)
	}
	ac, bc := a, b
	return SymVal{
		Kind:          KindFloatLit,
		Shape:         ScalarShape(KindFloatLit),
		PolyID:        c.allocPolyID(),
		PolyOp:        polySelect,
		PolyCond:      condExpr,
		PolyCondFault: condFault,
		PolyA:         &ac,
		PolyB:         &bc,
	}
}

func (c *compiler) makePolyBranch(condExpr, condFault string, a, b SymVal) SymVal {
	if a.Kind == KindInt {
		a = c.promoteIntToFloatLit(a)
	}
	if b.Kind == KindInt {
		b = c.promoteIntToFloatLit(b)
	}
	ac, bc := a, b
	return SymVal{
		Kind:          KindFloatLit,
		Shape:         ScalarShape(KindFloatLit),
		PolyID:        c.allocPolyID(),
		PolyOp:        polyBranch,
		PolyCond:      condExpr,
		PolyCondFault: condFault,
		PolyA:         &ac,
		PolyB:         &bc,
	}
}

func (c *compiler) makePolyPhi64(phi64 SymVal) SymVal {
	pc := phi64
	return SymVal{
		Kind:      KindFloatLit,
		Shape:     ScalarShape(KindFloatLit),
		PolyID:    c.allocPolyID(),
		PolyOp:    polyPhi64,
		PolyA:     &pc,
		FaultExpr: phi64.FaultExpr,
	}
}

func (c *compiler) specializeFloatSym(v SymVal, targetKind Kind) SymVal {
	if targetKind == KindFloatLit {
		targetKind = KindFloat
	}
	if targetKind == KindFloat64 && c.target != TargetC {
		c.usesDF64 = true
	}
	v = c.forceSym(v)
	if v.Kind == targetKind {
		return v
	}
	if v.Kind == KindFloatLit {
		if v.PolyOp != polyNone {
			if v.PolyID > 0 {
				key := polySpecKey{id: v.PolyID, kind: targetKind}
				if cached, ok := c.lookupPolySpec(key); ok {
					cached.FaultExpr = c.orFaultExprs(cached.FaultExpr, v.FaultExpr)
					return cached
				}
				lowered := c.lowerPolyFloatOp(v, targetKind)
				lowered.FaultExpr = c.orFaultExprs(lowered.FaultExpr, v.FaultExpr)
				c.recordPolySpec(key, lowered)
				return lowered
			}
			out := c.lowerPolyFloatOp(v, targetKind)
			out.FaultExpr = c.orFaultExprs(out.FaultExpr, v.FaultExpr)
			return out
		}
		if c.target == TargetC {
			return SymVal{Kind: targetKind, Shape: ScalarShape(targetKind), Expr: fmtF64Literal(v.ConstF64), FaultExpr: v.FaultExpr}
		}
		if targetKind == KindFloat {
			return SymVal{Kind: KindFloat, Shape: ScalarShape(KindFloat), Expr: fmtF32Literal(float32(v.ConstF64)), FaultExpr: v.FaultExpr}
		}
		hi, lo := SplitF64ToDF64(v.ConstF64)
		return SymVal{
			Kind:      KindFloat64,
			Shape:     ScalarShape(KindFloat64),
			Expr:      fmt.Sprintf("df64_make(%s, %s)", fmtF32Literal(hi), fmtF32Literal(lo)),
			FaultExpr: v.FaultExpr,
		}
	}
	if v.Kind == KindInt {
		if c.target == TargetC {
			return SymVal{Kind: targetKind, Shape: ScalarShape(targetKind), Expr: fmt.Sprintf("((double)(%s))", v.Expr), FaultExpr: v.FaultExpr}
		}
		if targetKind == KindFloat {
			return SymVal{Kind: KindFloat, Shape: ScalarShape(KindFloat), Expr: fmt.Sprintf("((float)(%s))", v.Expr), FaultExpr: v.FaultExpr}
		}
		out := c.letScalar(KindFloat64, fmt.Sprintf("df64_from_i32(%s)", v.Expr))
		out.FaultExpr = v.FaultExpr
		return out
	}
	if v.Kind == KindFloat && targetKind == KindFloat64 {
		if c.target == TargetC {
			return SymVal{Kind: KindFloat64, Shape: ScalarShape(KindFloat64), Expr: v.Expr, FaultExpr: v.FaultExpr}
		}
		return SymVal{Kind: KindFloat64, Shape: ScalarShape(KindFloat64), Expr: fmt.Sprintf("df64_from_f32(%s)", v.Expr), FaultExpr: v.FaultExpr}
	}
	if v.Kind == KindFloat64 && targetKind == KindFloat {
		if c.target == TargetC {
			return SymVal{Kind: KindFloat, Shape: ScalarShape(KindFloat), Expr: v.Expr, FaultExpr: v.FaultExpr}
		}
		out := c.letScalar(KindFloat, fmt.Sprintf("df64_to_f32(%s)", v.Expr))
		out.FaultExpr = v.FaultExpr
		return out
	}
	return v
}

func isPureImmutableReadExpr(s string) bool {
	if isSimpleCIdent(s) || isFiniteFloatLiteralExpr(s) {
		return true
	}
	if (strings.HasPrefix(s, "in_buf[") || strings.HasPrefix(s, "lam_ktbl_")) && strings.HasSuffix(s, "]") {
		return !strings.Contains(s, "?")
	}
	if strings.HasPrefix(s, "df64_load_ieee64(in_buf,") && strings.HasSuffix(s, ")") {
		return !strings.Contains(s, "?")
	}
	return false
}

func (c *compiler) ensureScalarBound(v SymVal) SymVal {
	v = c.forceSym(v)
	if isPureImmutableReadExpr(v.Expr) {
		return v
	}
	b := c.letScalar(v.Kind, v.Expr)
	b.FaultExpr = v.FaultExpr
	return b
}

func (c *compiler) emitConcreteFloatBinary(fk Kind, op ast.PrimOp, a, b SymVal) SymVal {
	as := c.specializeFloatSym(a, fk)
	bs := c.specializeFloatSym(b, fk)
	baseFault := c.orFaultExprs(as.FaultExpr, bs.FaultExpr)
	if op == ast.OpAtan2 {
		as = c.ensureScalarBound(as)
		bs = c.ensureScalarBound(bs)
		if c.target == TargetC {
			var df string
			if fk == KindFloat {
				df = c.letFault(fmt.Sprintf("((isfinite((float)(%s)) && isfinite((float)(%s))) ? 0u : LAM_FAULT_NONFINITE)", as.Expr, bs.Expr))
			} else {
				df = c.letFault(fmt.Sprintf("((lam_isfinite_f64(%s) && lam_isfinite_f64(%s)) ? 0u : LAM_FAULT_NONFINITE)", as.Expr, bs.Expr))
			}
			out := c.letScalar(fk, fmt.Sprintf("lam_atan2_f64_safe(%s, %s)", as.Expr, bs.Expr))
			out.FaultExpr = c.orFaultExprs(baseFault, df)
			return out
		}
		if fk == KindFloat64 {
			c.usesDF64 = true
			df := c.letFault(fmt.Sprintf("lam_df64_atan2_fault(%s, %s)", as.Expr, bs.Expr))
			out := c.letScalar(KindFloat64, fmt.Sprintf("df64_atan2_safe(%s, %s)", as.Expr, bs.Expr))
			out.FaultExpr = c.orFaultExprs(baseFault, df)
			return out
		}
		df := c.letFault(fmt.Sprintf("((lam_isfinite_f32(%s) && lam_isfinite_f32(%s)) ? 0u : LAM_FAULT_NONFINITE)", as.Expr, bs.Expr))
		out := c.letScalar(KindFloat, fmt.Sprintf("lam_atan2_f32_safe(%s, %s)", as.Expr, bs.Expr))
		out.FaultExpr = c.orFaultExprs(baseFault, df)
		return out
	}
	if op == ast.OpDiv {
		as = c.ensureScalarBound(as)
		bs = c.ensureScalarBound(bs)
		if c.target == TargetC {
			df := c.letFault(fmt.Sprintf("((%s) == 0.0 ? LAM_FAULT_DIV_ZERO : 0u)", bs.Expr))
			out := c.letScalar(fk, fmt.Sprintf("lam_fdiv64_safe(%s, %s)", as.Expr, bs.Expr))
			out.FaultExpr = c.orFaultExprs(baseFault, df)
			return out
		}
		if fk == KindFloat64 {
			df := c.letFault(fmt.Sprintf("(((%s).hi == 0.0f && (%s).lo == 0.0f) ? LAM_FAULT_DIV_ZERO : 0u)", bs.Expr, bs.Expr))
			out := c.letScalar(KindFloat64, fmt.Sprintf("df64_div_safe(%s, %s)", as.Expr, bs.Expr))
			out.FaultExpr = c.orFaultExprs(baseFault, df)
			return out
		}
		df := c.letFault(fmt.Sprintf("((%s) == 0.0f ? LAM_FAULT_DIV_ZERO : 0u)", bs.Expr))
		out := c.letScalar(KindFloat, fmt.Sprintf("lam_fdiv32_safe(%s, %s)", as.Expr, bs.Expr))
		out.FaultExpr = c.orFaultExprs(baseFault, df)
		return out
	}
	if c.target != TargetC && fk == KindFloat64 {
		var fn string
		switch op {
		case ast.OpAdd:
			fn = "df64_add"
		case ast.OpSub:
			fn = "df64_sub"
		case ast.OpMul:
			fn = "df64_mul"
		}
		out := c.letScalar(KindFloat64, fmt.Sprintf("%s(%s, %s)", fn, as.Expr, bs.Expr))
		out.FaultExpr = baseFault
		return out
	}
	cOp, _ := op.CArithmeticSymbol()
	out := c.letScalar(fk, fmt.Sprintf("(%s %s %s)", as.Expr, cOp, bs.Expr))
	out.FaultExpr = baseFault
	return out
}

func (c *compiler) emitConcreteFloatUnary(fk Kind, op ast.PrimOp, a SymVal) SymVal {
	as := c.specializeFloatSym(a, fk)
	switch op {
	case ast.OpNeg:
		if c.target != TargetC && fk == KindFloat64 {
			out := c.letScalar(KindFloat64, fmt.Sprintf("df64_neg(%s)", as.Expr))
			out.FaultExpr = as.FaultExpr
			return out
		}
		out := c.letScalar(fk, fmt.Sprintf("(-(%s))", as.Expr))
		out.FaultExpr = as.FaultExpr
		return out
	case ast.OpSin, ast.OpCos:
		trigName := "sin"
		if op == ast.OpCos {
			trigName = "cos"
		}
		as = c.ensureScalarBound(as)
		if c.target == TargetC {
			c.usesDD64 = true
			df := c.letFault(fmt.Sprintf("lam_trig64_fault(%s)", as.Expr))
			out := c.letScalar(fk, fmt.Sprintf("lam_%s64_safe(%s)", trigName, as.Expr))
			out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
			return out
		}
		if fk == KindFloat64 {
			df := c.letFault(fmt.Sprintf("(lam_isfinite32((%s).hi) ? (df64_trig_in_domain(%s) ? 0u : LAM_FAULT_DOMAIN) : LAM_FAULT_NONFINITE)", as.Expr, as.Expr))
			out := c.letScalar(KindFloat64, fmt.Sprintf("df64_%s(%s)", trigName, as.Expr))
			out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
			return out
		}
		df := c.letFault(fmt.Sprintf("(lam_isfinite_f32(%s) ? (((%s) < -8589934592.0f || (%s) > 8589934592.0f) ? LAM_FAULT_DOMAIN : 0u) : LAM_FAULT_NONFINITE)", as.Expr, as.Expr, as.Expr))
		out := c.letScalar(KindFloat, fmt.Sprintf("lam_%s32_safe(%s)", trigName, as.Expr))
		out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
		return out
	case ast.OpExp:
		if c.target == TargetC {
			c.usesDD64 = true
			out := c.letScalar(fk, fmt.Sprintf("lam_exp64(%s)", as.Expr))
			out.FaultExpr = as.FaultExpr
			return out
		}
		if fk == KindFloat64 {
			out := c.letScalar(KindFloat64, fmt.Sprintf("df64_exp(%s)", as.Expr))
			out.FaultExpr = as.FaultExpr
			return out
		}
		if c.target == TargetMetal {
			out := c.letScalar(KindFloat, fmt.Sprintf("exp(%s)", as.Expr))
			out.FaultExpr = as.FaultExpr
			return out
		}
		out := c.letScalar(KindFloat, fmt.Sprintf("expf(%s)", as.Expr))
		out.FaultExpr = as.FaultExpr
		return out
	case ast.OpSqrt:
		as = c.ensureScalarBound(as)
		if c.target == TargetC {
			var df string
			if fk == KindFloat {
				df = c.letFault(fmt.Sprintf("(((float)(%s)) < -1e-6f ? LAM_FAULT_DOMAIN : 0u)", as.Expr))
			} else {
				df = c.letFault(fmt.Sprintf("((%s) < -1e-6 ? LAM_FAULT_DOMAIN : 0u)", as.Expr))
			}
			out := c.letScalar(fk, fmt.Sprintf("lam_sqrt64_safe(%s)", as.Expr))
			out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
			return out
		}
		if fk == KindFloat64 {
			df := c.letFault(fmt.Sprintf("lam_df64_sqrt_fault(%s)", as.Expr))
			out := c.letScalar(KindFloat64, fmt.Sprintf("df64_sqrt_safe(%s)", as.Expr))
			out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
			return out
		}
		df := c.letFault(fmt.Sprintf("((%s) < -1e-6f ? LAM_FAULT_DOMAIN : 0u)", as.Expr))
		out := c.letScalar(KindFloat, fmt.Sprintf("lam_sqrt32_safe(%s)", as.Expr))
		out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
		return out
	case ast.OpLn:
		as = c.ensureScalarBound(as)
		if c.target == TargetC {
			var df string
			if fk == KindFloat {
				df = c.letFault(fmt.Sprintf("(isfinite((float)(%s)) ? ((((float)(%s)) <= 0.0f) ? LAM_FAULT_DOMAIN : 0u) : LAM_FAULT_NONFINITE)", as.Expr, as.Expr))
			} else {
				df = c.letFault(fmt.Sprintf("(lam_isfinite_f64(%s) ? (((%s) <= 0.0) ? LAM_FAULT_DOMAIN : 0u) : LAM_FAULT_NONFINITE)", as.Expr, as.Expr))
			}
			out := c.letScalar(fk, fmt.Sprintf("lam_ln64_safe(%s)", as.Expr))
			out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
			return out
		}
		if fk == KindFloat64 {
			c.usesDF64 = true
			df := c.letFault(fmt.Sprintf("lam_df64_ln_fault(%s)", as.Expr))
			out := c.letScalar(KindFloat64, fmt.Sprintf("df64_log_safe(%s)", as.Expr))
			out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
			return out
		}
		df := c.letFault(fmt.Sprintf("(lam_isfinite_f32(%s) ? (((%s) <= 0.0f) ? LAM_FAULT_DOMAIN : 0u) : LAM_FAULT_NONFINITE)", as.Expr, as.Expr))
		out := c.letScalar(KindFloat, fmt.Sprintf("lam_ln32_safe(%s)", as.Expr))
		out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
		return out
	case ast.OpRsqrt:
		as = c.ensureScalarBound(as)
		if c.target == TargetC {
			var df string
			if fk == KindFloat {
				df = c.letFault(fmt.Sprintf("(isfinite((float)(%s)) ? ((((float)(%s)) <= 0.0f) ? LAM_FAULT_DOMAIN : 0u) : LAM_FAULT_NONFINITE)", as.Expr, as.Expr))
			} else {
				df = c.letFault(fmt.Sprintf("(lam_isfinite_f64(%s) ? (((%s) <= 0.0) ? LAM_FAULT_DOMAIN : 0u) : LAM_FAULT_NONFINITE)", as.Expr, as.Expr))
			}
			out := c.letScalar(fk, fmt.Sprintf("lam_rsqrt64_safe(%s)", as.Expr))
			out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
			return out
		}
		if fk == KindFloat64 {
			c.usesDF64 = true
			df := c.letFault(fmt.Sprintf("lam_df64_rsqrt_fault(%s)", as.Expr))
			out := c.letScalar(KindFloat64, fmt.Sprintf("df64_rsqrt_safe(%s)", as.Expr))
			out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
			return out
		}
		df := c.letFault(fmt.Sprintf("(lam_isfinite_f32(%s) ? (((%s) <= 0.0f) ? LAM_FAULT_DOMAIN : 0u) : LAM_FAULT_NONFINITE)", as.Expr, as.Expr))
		out := c.letScalar(KindFloat, fmt.Sprintf("lam_rsqrt32_safe(%s)", as.Expr))
		out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
		return out
	}
	return as
}

func (c *compiler) lowerPolyFloatOp(v SymVal, fk Kind) SymVal {
	switch v.PolyOp {
	case polyFromI32:
		out := c.specializeFloatSym(*v.PolyA, fk)
		out.FaultExpr = c.orFaultExprs(out.FaultExpr, v.FaultExpr)
		return out
	case polyPhi64:
		if fk == KindFloat64 {
			out := *v.PolyA
			out.FaultExpr = c.orFaultExprs(out.FaultExpr, v.FaultExpr)
			return out
		}
		if c.target == TargetC {
			out := c.letScalar(KindFloat, fmt.Sprintf("((double)((float)(%s)))", v.PolyA.Expr))
			out.FaultExpr = c.orFaultExprs(v.PolyA.FaultExpr, v.FaultExpr)
			return out
		}
		out := c.specializeFloatSym(*v.PolyA, KindFloat)
		out.FaultExpr = c.orFaultExprs(out.FaultExpr, v.FaultExpr)
		return out
	case polySelect:
		tv := c.specializeFloatSym(*v.PolyA, fk)
		fv := c.specializeFloatSym(*v.PolyB, fk)
		out := c.letScalar(fk, fmt.Sprintf("((%s) ? (%s) : (%s))", v.PolyCond, tv.Expr, fv.Expr))
		out.FaultExpr = c.orFaultExprs(v.FaultExpr, v.PolyCondFault, c.muxFaultExpr(v.PolyCond, tv.FaultExpr, fv.FaultExpr))
		return out
	case polyBranch:
		pv := c.fresh("phi")
		pf := c.fresh("phif")
		c.emit("%s %s;", c.cType(fk), pv)
		c.emit("%s %s = 0u;", c.faultUintType(), pf)
		c.emit("if (%s) {", v.PolyCond)
		c.indent++
		c.pushPolyScope()
		c.pushLexicalScope()
		tv := c.specializeFloatSym(*v.PolyA, fk)
		c.emit("%s = %s;", pv, tv.Expr)
		if tf := c.orFaultExprs(v.FaultExpr, v.PolyCondFault, tv.FaultExpr); tf != "" {
			c.emit("%s = %s;", pf, tf)
		}
		c.popLexicalScope()
		c.popPolyScope()
		c.indent--
		c.emit("} else {")
		c.indent++
		c.pushPolyScope()
		c.pushLexicalScope()
		fv := c.specializeFloatSym(*v.PolyB, fk)
		c.emit("%s = %s;", pv, fv.Expr)
		if ff := c.orFaultExprs(v.FaultExpr, v.PolyCondFault, fv.FaultExpr); ff != "" {
			c.emit("%s = %s;", pf, ff)
		}
		c.popLexicalScope()
		c.popPolyScope()
		c.indent--
		c.emit("}")
		return SymVal{Kind: fk, Shape: ScalarShape(fk), Expr: pv, FaultExpr: pf}
	case polySelectPrec:
		chosen := *v.PolyA
		if fk == KindFloat64 {
			chosen = *v.PolyB
		}
		out := c.specializeFloatSym(chosen, fk)
		out.FaultExpr = c.orFaultExprs(out.FaultExpr, v.FaultExpr)
		return out
	case polyAdd, polySub, polyMul, polyDiv, polyAtan2:
		out := c.emitConcreteFloatBinary(fk, v.PolyOp.primOp(), *v.PolyA, *v.PolyB)
		out.FaultExpr = c.orFaultExprs(out.FaultExpr, v.FaultExpr)
		return out
	case polyNeg, polySin, polyCos, polyExp, polySqrt, polyLn, polyRsqrt:
		out := c.emitConcreteFloatUnary(fk, v.PolyOp.primOp(), *v.PolyA)
		out.FaultExpr = c.orFaultExprs(out.FaultExpr, v.FaultExpr)
		return out
	}
	return v
}

func (c *compiler) coerceSymToShape(v SymVal, target Shape) (SymVal, error) {
	if v.Kind == KindFloatLit && IsFloatKind(target.Kind) {
		if target.Kind == KindFloatLit {
			return v, nil
		}
		return c.specializeFloatSym(v, target.Kind), nil
	}
	if v.Kind != target.Kind {
		return SymVal{}, fmt.Errorf("compile: cannot coerce %s to %s", v.Shape.String(), target.String())
	}
	switch v.Kind {
	case KindFloat, KindFloat64, KindFloatLit, KindInt, KindBool, KindZeroCot:
		return v, nil
	case KindPair:
		l, err := c.coerceSymToShape(*v.Left, *target.Left)
		if err != nil {
			return SymVal{}, err
		}
		r, err := c.coerceSymToShape(*v.Right, *target.Right)
		if err != nil {
			return SymVal{}, err
		}
		out := PairShape(l.Shape, r.Shape)
		out.TupleArity = target.TupleArity
		if out.TupleArity == 0 {
			out.TupleArity = v.Shape.TupleArity
		}
		return SymVal{Kind: KindPair, Shape: out, FaultExpr: v.FaultExpr, Left: &l, Right: &r}, nil
	case KindShape:
		if v.Shape.ShapeName != target.ShapeName || len(v.Fields) != len(target.SlotShapes) {
			return SymVal{}, fmt.Errorf("compile: cannot coerce shape %s to %s", v.Shape.String(), target.String())
		}
		fields := make([]SymVal, len(v.Fields))
		for i := range v.Fields {
			fv, err := c.coerceSymToShape(v.Fields[i], target.SlotShapes[i])
			if err != nil {
				return SymVal{}, err
			}
			fields[i] = fv
		}
		return SymVal{Kind: KindShape, Shape: target, FaultExpr: v.FaultExpr, Fields: fields}, nil
	case KindArray:
		if v.Shape.Equal(target) {
			return v, nil
		}
		src := v.Arr
		elemTarget := *target.Elem
		coercedArr := &SymArray{
			Len:        src.Len,
			ElemShape:  elemTarget,
			IsComputed: true,
			ArrFault:   src.ArrFault,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				el, err := src.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				return cc.coerceSymToShape(el, elemTarget)
			},
		}
		return SymVal{Kind: KindArray, Shape: ArrayShape(src.Len, elemTarget), FaultExpr: v.FaultExpr, Arr: coercedArr}, nil
	}
	return v, nil
}

func (c *compiler) castSymFloatPrec(v SymVal, toF64 bool, topLevel bool) (SymVal, error) {
	newShape, err := CastShapeFloatPrecDialect(corpusDialect(c.corpus), c.shapes, v.Shape, toF64, topLevel)
	if err != nil {
		return SymVal{}, err
	}
	var conv func(cur SymVal, sh Shape, isTop bool) (SymVal, error)
	conv = func(cur SymVal, sh Shape, isTop bool) (SymVal, error) {
		cur = c.forceSym(cur)
		switch cur.Kind {
		case KindFloat, KindFloat64, KindFloatLit:
			if sh.Kind == KindFloat64 && c.target != TargetC {
				c.usesDF64 = true
			}
			return c.specializeFloatSym(cur, sh.Kind), nil
		case KindInt:
			if isTop && IsFloatKind(sh.Kind) {
				if sh.Kind == KindFloat64 && c.target != TargetC {
					c.usesDF64 = true
				}
				return c.specializeFloatSym(cur, sh.Kind), nil
			}
			return cur, nil
		case KindPair:
			l, err := conv(*cur.Left, *sh.Left, false)
			if err != nil {
				return SymVal{}, err
			}
			r, err := conv(*cur.Right, *sh.Right, false)
			if err != nil {
				return SymVal{}, err
			}
			return SymVal{Kind: KindPair, Shape: sh, FaultExpr: cur.FaultExpr, Left: &l, Right: &r}, nil
		case KindShape:
			fields := make([]SymVal, len(cur.Fields))
			for i, fv := range cur.Fields {
				cf, err := conv(fv, sh.SlotShapes[i], false)
				if err != nil {
					return SymVal{}, err
				}
				fields[i] = cf
			}
			return SymVal{Kind: KindShape, Shape: sh, FaultExpr: cur.FaultExpr, Fields: fields}, nil
		case KindArray:
			src := cur.Arr
			elSh := *sh.Elem
			arr := &SymArray{
				Len:        src.Len,
				ElemShape:  elSh,
				IsComputed: true,
				ArrFault:   src.ArrFault,
				ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
					el, err := src.ElemAt(cc, idxExpr)
					if err != nil {
						return SymVal{}, err
					}
					return conv(el, elSh, false)
				},
			}
			return SymVal{Kind: KindArray, Shape: sh, FaultExpr: cur.FaultExpr, Arr: arr}, nil
		default:
			return cur, nil
		}
	}
	return conv(v, newShape, topLevel)
}

func (c *compiler) readFromImmutableBuf(bufExpr string, baseExpr string, s Shape) SymVal {
	switch s.Kind {
	case KindZeroCot:
		return SymVal{Kind: KindZeroCot, Shape: s}
	case KindFloat, KindFloatLit:
		return SymVal{Kind: KindFloat, Shape: ScalarShape(KindFloat), Expr: fmt.Sprintf("%s[%s]", bufExpr, baseExpr)}
	case KindFloat64:
		if c.target == TargetC {
			return SymVal{Kind: KindFloat64, Shape: s, Expr: fmt.Sprintf("%s[%s]", bufExpr, baseExpr)}
		}
		c.usesDF64 = true
		if bufExpr == "in_buf" {
			return SymVal{Kind: KindFloat64, Shape: s, Expr: fmt.Sprintf("df64_load_ieee64(%s, %s)", bufExpr, baseExpr)}
		}
		return SymVal{Kind: KindFloat64, Shape: s, Expr: fmt.Sprintf("df64_make(%s[%s], %s[(%s) + 1])", bufExpr, baseExpr, bufExpr, baseExpr)}
	case KindInt:
		if c.target == TargetC {
			return SymVal{Kind: KindInt, Shape: s, Expr: fmt.Sprintf("((int)(%s[%s]))", bufExpr, baseExpr)}
		}
		if c.target == TargetMetal {
			return SymVal{Kind: KindInt, Shape: s, Expr: fmt.Sprintf("as_type<int>(%s[%s])", bufExpr, baseExpr)}
		}
		return SymVal{Kind: KindInt, Shape: s, Expr: fmt.Sprintf("lam_read_i32(%s, %s)", bufExpr, baseExpr)}
	case KindBool:
		if c.target == TargetC {
			return SymVal{Kind: KindBool, Shape: s, Expr: fmt.Sprintf("(%s[%s] != 0.0)", bufExpr, baseExpr)}
		}
		if c.target == TargetMetal {
			return SymVal{Kind: KindBool, Shape: s, Expr: fmt.Sprintf("(as_type<uint>(%s[%s]) != 0u)", bufExpr, baseExpr)}
		}
		return SymVal{Kind: KindBool, Shape: s, Expr: fmt.Sprintf("(lam_read_i32(%s, %s) != 0)", bufExpr, baseExpr)}
	case KindPair:
		l := c.readFromImmutableBuf(bufExpr, baseExpr, *s.Left)
		rOff := baseExpr
		if lFlat := c.flatSlots(*s.Left); lFlat > 0 {
			rOff = fmt.Sprintf("(%s + %d)", baseExpr, lFlat)
		}
		r := c.readFromImmutableBuf(bufExpr, rOff, *s.Right)
		return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		curOff := 0
		for i, sl := range s.SlotShapes {
			offExpr := baseExpr
			if curOff > 0 {
				offExpr = fmt.Sprintf("(%s + %d)", baseExpr, curOff)
			}
			fields[i] = c.readFromImmutableBuf(bufExpr, offExpr, sl)
			curOff += c.flatSlots(sl)
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: fields}
	case KindArray:
		stride := c.flatSlots(*s.Elem)
		elemShape := *s.Elem
		n := s.ArrayLen
		arr := &SymArray{
			Len:        n,
			ElemShape:  elemShape,
			IsComputed: false,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				if stride == 0 {
					return cc.readFromImmutableBuf(bufExpr, baseExpr, elemShape), nil
				}
				baseVar := cc.letScalar(KindInt, fmt.Sprintf("(%s + (%s) * %d)", baseExpr, idxExpr, stride))
				return cc.readFromImmutableBuf(bufExpr, baseVar.Expr, elemShape), nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, Arr: arr}
	}
	return SymVal{}
}

func (c *compiler) readFromBuf(bufExpr string, baseExpr string, s Shape) SymVal {
	switch s.Kind {
	case KindZeroCot:
		return SymVal{Kind: KindZeroCot, Shape: s}
	case KindFloat, KindFloatLit:
		return c.letScalar(KindFloat, fmt.Sprintf("%s[%s]", bufExpr, baseExpr))
	case KindFloat64:
		if c.target == TargetC {
			return c.letScalar(KindFloat64, fmt.Sprintf("%s[%s]", bufExpr, baseExpr))
		}
		c.usesDF64 = true
		if bufExpr == "in_buf" {
			return c.letScalar(KindFloat64, fmt.Sprintf("df64_load_ieee64(%s, %s)", bufExpr, baseExpr))
		}
		return c.letScalar(KindFloat64, fmt.Sprintf("df64_make(%s[%s], %s[(%s) + 1])", bufExpr, baseExpr, bufExpr, baseExpr))
	case KindInt:
		if c.target == TargetC {
			return c.letScalar(KindInt, fmt.Sprintf("((int)(%s[%s]))", bufExpr, baseExpr))
		}
		if c.target == TargetMetal {
			return c.letScalar(KindInt, fmt.Sprintf("as_type<int>(%s[%s])", bufExpr, baseExpr))
		}
		return c.letScalar(KindInt, fmt.Sprintf("lam_read_i32(%s, %s)", bufExpr, baseExpr))
	case KindBool:
		if c.target == TargetC {
			return c.letScalar(KindBool, fmt.Sprintf("(%s[%s] != 0.0)", bufExpr, baseExpr))
		}
		if c.target == TargetMetal {
			return c.letScalar(KindBool, fmt.Sprintf("(as_type<uint>(%s[%s]) != 0u)", bufExpr, baseExpr))
		}
		return c.letScalar(KindBool, fmt.Sprintf("(lam_read_i32(%s, %s) != 0)", bufExpr, baseExpr))
	case KindPair:
		l := c.readFromBuf(bufExpr, baseExpr, *s.Left)
		rOff := baseExpr
		if lFlat := c.flatSlots(*s.Left); lFlat > 0 {
			rOff = fmt.Sprintf("(%s + %d)", baseExpr, lFlat)
		}
		r := c.readFromBuf(bufExpr, rOff, *s.Right)
		return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		curOff := 0
		for i, sl := range s.SlotShapes {
			offExpr := baseExpr
			if curOff > 0 {
				offExpr = fmt.Sprintf("(%s + %d)", baseExpr, curOff)
			}
			fields[i] = c.readFromBuf(bufExpr, offExpr, sl)
			curOff += c.flatSlots(sl)
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: fields}
	case KindArray:
		stride := c.flatSlots(*s.Elem)
		elemShape := *s.Elem
		n := s.ArrayLen
		arr := &SymArray{
			Len:        n,
			ElemShape:  elemShape,
			IsComputed: false,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				if stride == 0 {
					return cc.readFromBuf(bufExpr, baseExpr, elemShape), nil
				}
				off := fmt.Sprintf("(%s + (%s) * %d)", baseExpr, idxExpr, stride)
				return cc.readFromBuf(bufExpr, off, elemShape), nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, Arr: arr}
	}
	return SymVal{}
}

func (c *compiler) writeToBuf(bufExpr string, baseExpr string, v SymVal) error {
	v = c.forceSym(v)
	switch v.Kind {
	case KindZeroCot:
		// 0 slots
	case KindFloatLit:
		sp := c.specializeFloatSym(v, KindFloat)
		return c.writeToBuf(bufExpr, baseExpr, sp)
	case KindFloat:
		c.emit("%s[%s] = %s;", bufExpr, baseExpr, v.Expr)
	case KindFloat64:
		if c.target == TargetC {
			c.emit("%s[%s] = %s;", bufExpr, baseExpr, v.Expr)
		} else {
			c.usesDF64 = true
			if bufExpr == "out_buf" {
				c.emit("df64_store_ieee64(%s, %s, %s);", bufExpr, baseExpr, v.Expr)
			} else {
				tmp := c.fresh(" st")
				tmp = strings.TrimSpace(tmp)
				c.emit("{ const df64 %s = %s; %s[%s] = %s.hi; %s[(%s) + 1] = %s.lo; }",
					tmp, v.Expr, bufExpr, baseExpr, tmp, bufExpr, baseExpr, tmp)
			}
		}
	case KindInt:
		if c.target == TargetC {
			c.emit("%s[%s] = (double)(%s);", bufExpr, baseExpr, v.Expr)
		} else if c.target == TargetMetal {
			c.emit("%s[%s] = as_type<float>((int)(%s));", bufExpr, baseExpr, v.Expr)
		} else {
			c.emit("lam_write_i32(%s, %s, %s);", bufExpr, baseExpr, v.Expr)
		}
	case KindBool:
		if c.target == TargetC {
			c.emit("%s[%s] = (%s) ? 1.0 : 0.0;", bufExpr, baseExpr, v.Expr)
		} else if c.target == TargetMetal {
			c.emit("%s[%s] = as_type<float>((%s) ? 1u : 0u);", bufExpr, baseExpr, v.Expr)
		} else {
			c.emit("lam_write_i32(%s, %s, (%s) ? 1 : 0);", bufExpr, baseExpr, v.Expr)
		}
	case KindPair:
		if err := c.writeToBuf(bufExpr, baseExpr, *v.Left); err != nil {
			return err
		}
		rOff := baseExpr
		if lFlat := c.flatSlots(v.Left.Shape); lFlat > 0 {
			rOff = fmt.Sprintf("(%s + %d)", baseExpr, lFlat)
		}
		return c.writeToBuf(bufExpr, rOff, *v.Right)
	case KindShape:
		curOff := 0
		for _, fv := range v.Fields {
			offExpr := baseExpr
			if curOff > 0 {
				offExpr = fmt.Sprintf("(%s + %d)", baseExpr, curOff)
			}
			if err := c.writeToBuf(bufExpr, offExpr, fv); err != nil {
				return err
			}
			curOff += c.flatSlots(fv.Shape)
		}
	case KindArray:
		stride := c.flatSlots(v.Arr.ElemShape)
		if stride == 0 {
			return nil
		}
		if len(v.Arr.StaticElems) == v.Arr.Len && v.Arr.Len <= MaxUnrollTripProduct {
			for i := 0; i < v.Arr.Len; i++ {
				off := baseExpr
				if i*stride > 0 {
					off = fmt.Sprintf("(%s + %d)", baseExpr, i*stride)
				}
				if err := c.writeToBuf(bufExpr, off, v.Arr.StaticElems[i]); err != nil {
					return err
				}
			}
			return nil
		}
		idx := c.fresh("wi")
		c.emit("for (int %s = 0; %s < %d; %s++) {", idx, idx, v.Arr.Len, idx)
		c.indent++
		// Anything the element computation heap-allocates is declared inside
		// this loop body, so it must be freed here and not by the caller.
		c.pushLexicalScope()
		c.pushHeapScope()
		el, err := v.Arr.ElemAt(c, idx)
		if err != nil {
			c.popHeapScope()
			c.popLexicalScope()
			c.indent--
			return err
		}
		off := fmt.Sprintf("(%s + %s * %d)", baseExpr, idx, stride)
		if err := c.writeToBuf(bufExpr, off, el); err != nil {
			c.popHeapScope()
			c.popLexicalScope()
			c.indent--
			return err
		}
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		c.emit("}")
	}
	return nil
}

func countFaultSlots(s Shape) int {
	switch s.Kind {
	case KindZeroCot:
		return 0
	case KindFloat, KindFloatLit, KindFloat64, KindInt, KindBool:
		return 1
	case KindPair:
		return countFaultSlots(*s.Left) + countFaultSlots(*s.Right)
	case KindShape:
		sum := 0
		for _, sl := range s.SlotShapes {
			sum += countFaultSlots(sl)
		}
		return sum
	case KindArray:
		return s.ArrayLen * countFaultSlots(*s.Elem)
	default:
		return 0
	}
}

func (c *compiler) readFromLocalBuf(bufExpr, faultBuf, baseExpr, faultBase string, s Shape) SymVal {
	if faultBuf == "" {
		return c.readFromBuf(bufExpr, baseExpr, s)
	}
	readFaultSlot := func() string {
		if c.target == TargetMetal {
			return c.letFault(fmt.Sprintf("((uint)(%s[%s]))", faultBuf, faultBase))
		}
		return c.letFault(fmt.Sprintf("%s[%s]", faultBuf, faultBase))
	}
	switch s.Kind {
	case KindZeroCot:
		return SymVal{Kind: KindZeroCot, Shape: s}
	case KindFloat, KindFloatLit:
		out := c.letScalar(KindFloat, fmt.Sprintf("%s[%s]", bufExpr, baseExpr))
		out.FaultExpr = readFaultSlot()
		return out
	case KindFloat64:
		var out SymVal
		if c.target == TargetC {
			out = c.letScalar(KindFloat64, fmt.Sprintf("%s[%s]", bufExpr, baseExpr))
		} else {
			c.usesDF64 = true
			out = c.letScalar(KindFloat64, fmt.Sprintf("df64_make(%s[%s], %s[(%s) + 1])", bufExpr, baseExpr, bufExpr, baseExpr))
		}
		out.FaultExpr = readFaultSlot()
		return out
	case KindInt:
		var out SymVal
		if c.target == TargetC {
			out = c.letScalar(KindInt, fmt.Sprintf("((int)(%s[%s]))", bufExpr, baseExpr))
		} else if c.target == TargetMetal {
			out = c.letScalar(KindInt, fmt.Sprintf("as_type<int>(%s[%s])", bufExpr, baseExpr))
		} else {
			out = c.letScalar(KindInt, fmt.Sprintf("lam_read_i32(%s, %s)", bufExpr, baseExpr))
		}
		out.FaultExpr = readFaultSlot()
		return out
	case KindBool:
		var out SymVal
		if c.target == TargetC {
			out = c.letScalar(KindBool, fmt.Sprintf("(%s[%s] != 0.0)", bufExpr, baseExpr))
		} else if c.target == TargetMetal {
			out = c.letScalar(KindBool, fmt.Sprintf("(as_type<uint>(%s[%s]) != 0u)", bufExpr, baseExpr))
		} else {
			out = c.letScalar(KindBool, fmt.Sprintf("(lam_read_i32(%s, %s) != 0)", bufExpr, baseExpr))
		}
		out.FaultExpr = readFaultSlot()
		return out
	case KindPair:
		l := c.readFromLocalBuf(bufExpr, faultBuf, baseExpr, faultBase, *s.Left)
		rOff := baseExpr
		if lFlat := c.flatSlots(*s.Left); lFlat > 0 {
			rOff = fmt.Sprintf("(%s + %d)", baseExpr, lFlat)
		}
		rfOff := faultBase
		if lf := countFaultSlots(*s.Left); lf > 0 {
			rfOff = fmt.Sprintf("(%s + %d)", faultBase, lf)
		}
		r := c.readFromLocalBuf(bufExpr, faultBuf, rOff, rfOff, *s.Right)
		return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		curOff := 0
		curFOff := 0
		for i, sl := range s.SlotShapes {
			offExpr := baseExpr
			if curOff > 0 {
				offExpr = fmt.Sprintf("(%s + %d)", baseExpr, curOff)
			}
			fOffExpr := faultBase
			if curFOff > 0 {
				fOffExpr = fmt.Sprintf("(%s + %d)", faultBase, curFOff)
			}
			fields[i] = c.readFromLocalBuf(bufExpr, faultBuf, offExpr, fOffExpr, sl)
			curOff += c.flatSlots(sl)
			curFOff += countFaultSlots(sl)
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: fields}
	case KindArray:
		stride := c.flatSlots(*s.Elem)
		fStride := countFaultSlots(*s.Elem)
		elemShape := *s.Elem
		n := s.ArrayLen
		arr := &SymArray{
			Len:        n,
			ElemShape:  elemShape,
			IsComputed: false,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				if stride == 0 {
					return cc.readFromLocalBuf(bufExpr, faultBuf, baseExpr, faultBase, elemShape), nil
				}
				off := fmt.Sprintf("(%s + (%s) * %d)", baseExpr, idxExpr, stride)
				fOff := faultBase
				if fStride > 0 {
					fOff = fmt.Sprintf("(%s + (%s) * %d)", faultBase, idxExpr, fStride)
				}
				return cc.readFromLocalBuf(bufExpr, faultBuf, off, fOff, elemShape), nil
			},
		}
		return SymVal{Kind: KindArray, Shape: s, Arr: arr}
	}
	return SymVal{}
}

func (c *compiler) writeToLocalBuf(bufExpr, faultBuf, baseExpr, faultBase string, v SymVal) (bool, error) {
	v = c.forceSym(v)
	anyFault := v.FaultExpr != "" && v.FaultExpr != "0u"
	writeFaultSlot := func(fExpr string) {
		if fExpr != "" && fExpr != "0u" {
			anyFault = true
		}
		if faultBuf != "" {
			fe := fExpr
			if fe == "" {
				fe = "0u"
			}
			if c.target == TargetMetal {
				c.emit("%s[%s] = (uchar)(%s);", faultBuf, faultBase, fe)
			} else {
				c.emit("%s[%s] = %s;", faultBuf, faultBase, fe)
			}
		}
	}
	switch v.Kind {
	case KindZeroCot:
		return anyFault, nil
	case KindFloatLit:
		sp := c.specializeFloatSym(v, KindFloat)
		return c.writeToLocalBuf(bufExpr, faultBuf, baseExpr, faultBase, sp)
	case KindFloat:
		c.emit("%s[%s] = %s;", bufExpr, baseExpr, v.Expr)
		writeFaultSlot(v.FaultExpr)
	case KindFloat64:
		if c.target == TargetC {
			c.emit("%s[%s] = %s;", bufExpr, baseExpr, v.Expr)
		} else {
			c.usesDF64 = true
			tmp := strings.TrimSpace(c.fresh("st"))
			c.emit("{ const df64 %s = %s; %s[%s] = %s.hi; %s[(%s) + 1] = %s.lo; }",
				tmp, v.Expr, bufExpr, baseExpr, tmp, bufExpr, baseExpr, tmp)
		}
		writeFaultSlot(v.FaultExpr)
	case KindInt:
		if c.target == TargetC {
			c.emit("%s[%s] = (double)(%s);", bufExpr, baseExpr, v.Expr)
		} else if c.target == TargetMetal {
			c.emit("%s[%s] = as_type<float>((int)(%s));", bufExpr, baseExpr, v.Expr)
		} else {
			c.emit("lam_write_i32(%s, %s, %s);", bufExpr, baseExpr, v.Expr)
		}
		writeFaultSlot(v.FaultExpr)
	case KindBool:
		if c.target == TargetC {
			c.emit("%s[%s] = (%s) ? 1.0 : 0.0;", bufExpr, baseExpr, v.Expr)
		} else if c.target == TargetMetal {
			c.emit("%s[%s] = as_type<float>((%s) ? 1u : 0u);", bufExpr, baseExpr, v.Expr)
		} else {
			c.emit("lam_write_i32(%s, %s, (%s) ? 1 : 0);", bufExpr, baseExpr, v.Expr)
		}
		writeFaultSlot(v.FaultExpr)
	case KindPair:
		afL, err := c.writeToLocalBuf(bufExpr, faultBuf, baseExpr, faultBase, *v.Left)
		if err != nil {
			return false, err
		}
		rOff := baseExpr
		if lFlat := c.flatSlots(v.Left.Shape); lFlat > 0 {
			rOff = fmt.Sprintf("(%s + %d)", baseExpr, lFlat)
		}
		rfOff := faultBase
		if lf := countFaultSlots(v.Left.Shape); lf > 0 {
			rfOff = fmt.Sprintf("(%s + %d)", faultBase, lf)
		}
		afR, err := c.writeToLocalBuf(bufExpr, faultBuf, rOff, rfOff, *v.Right)
		return anyFault || afL || afR, err
	case KindShape:
		curOff := 0
		curFOff := 0
		for _, fv := range v.Fields {
			offExpr := baseExpr
			if curOff > 0 {
				offExpr = fmt.Sprintf("(%s + %d)", baseExpr, curOff)
			}
			fOffExpr := faultBase
			if curFOff > 0 {
				fOffExpr = fmt.Sprintf("(%s + %d)", faultBase, curFOff)
			}
			af, err := c.writeToLocalBuf(bufExpr, faultBuf, offExpr, fOffExpr, fv)
			if err != nil {
				return false, err
			}
			if af {
				anyFault = true
			}
			curOff += c.flatSlots(fv.Shape)
			curFOff += countFaultSlots(fv.Shape)
		}
	case KindArray:
		if v.Arr != nil && v.Arr.ArrFault != "" && v.Arr.ArrFault != "0u" {
			anyFault = true
		}
		stride := c.flatSlots(v.Arr.ElemShape)
		fStride := countFaultSlots(v.Arr.ElemShape)
		if stride == 0 {
			return anyFault, nil
		}
		if len(v.Arr.StaticElems) == v.Arr.Len && v.Arr.Len <= MaxUnrollTripProduct {
			topFlt := c.orFaultExprs(v.FaultExpr, v.Arr.ArrFault)
			for i := 0; i < v.Arr.Len; i++ {
				el := c.attachFaultToSym(v.Arr.StaticElems[i], topFlt)
				off := baseExpr
				if i*stride > 0 {
					off = fmt.Sprintf("(%s + %d)", baseExpr, i*stride)
				}
				fOff := faultBase
				if fStride > 0 && i*fStride > 0 {
					fOff = fmt.Sprintf("(%s + %d)", faultBase, i*fStride)
				}
				af, err := c.writeToLocalBuf(bufExpr, faultBuf, off, fOff, el)
				if err != nil {
					return false, err
				}
				if af {
					anyFault = true
				}
			}
			return anyFault, nil
		}
		idx := c.fresh("wi")
		c.emit("for (int %s = 0; %s < %d; %s++) {", idx, idx, v.Arr.Len, idx)
		c.indent++
		c.pushHeapScope()
		el, err := v.Arr.ElemAt(c, idx)
		if err != nil {
			c.popHeapScope()
			c.indent--
			return false, err
		}
		el = c.attachFaultToSym(el, c.orFaultExprs(v.FaultExpr, v.Arr.ArrFault))
		off := fmt.Sprintf("(%s + %s * %d)", baseExpr, idx, stride)
		fOff := faultBase
		if fStride > 0 {
			fOff = fmt.Sprintf("(%s + %s * %d)", faultBase, idx, fStride)
		}
		af, err := c.writeToLocalBuf(bufExpr, faultBuf, off, fOff, el)
		if err != nil {
			c.popHeapScope()
			c.indent--
			return false, err
		}
		if af {
			anyFault = true
		}
		c.popAndEmitHeapScope()
		c.indent--
		c.emit("}")
	}
	return anyFault, nil
}

func (c *compiler) materializeArray(v SymVal) (SymVal, error) {
	if v.Kind != KindArray || !v.Arr.IsComputed {
		return v, nil
	}
	n := v.Arr.Len
	elemShape := DefaultConcreteShape(v.Arr.ElemShape)
	stride := c.flatSlots(elemShape)
	fStride := countFaultSlots(elemShape)
	if stride == 0 {
		return v, nil
	}
	totalWords := n * stride
	faultElems := 0
	if fStride > 0 {
		faultElems = n * fStride
	}
	faultWords := c.metalFaultWords(faultElems)
	outerFault := c.orFaultExprs(v.FaultExpr, v.Arr.ArrFault)
	needFault := outerFault != ""
	if c.target == TargetMetal {
		initWords := totalWords
		if needFault {
			initWords += faultWords
		}
		if initWords > maxMetalMatArrayWords || c.metalScratchWords+initWords > maxMetalOptionalScratchWords {
			return v, nil
		}
	}

	snap := c.checkpoint()

	emitMat := func(useFaultBuf bool) (string, string, bool, error) {
		buf, err := c.allocLocalScratch("arr", c.bufElemType(), totalWords, "materializeArray")
		if err != nil {
			return "", "", false, err
		}
		var fBuf string
		if useFaultBuf && fStride > 0 {
			fBuf, err = c.allocLocalScratch("arrf", c.faultScratchElemType(), faultElems, "materializeArray")
			if err != nil {
				return "", "", false, err
			}
		}
		idx := c.fresh("mi")
		c.emit("for (int %s = 0; %s < %d; %s++) {", idx, idx, n, idx)
		c.indent++
		c.pushLexicalScope()
		c.pushHeapScope()
		el, err := v.Arr.ElemAt(c, idx)
		if err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return "", "", false, err
		}
		el, err = c.coerceSymToShape(el, elemShape)
		if err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return "", "", false, err
		}
		el = c.attachFaultToSym(el, outerFault)
		af, err := c.writeToLocalBuf(buf, fBuf, fmt.Sprintf("(%s * %d)", idx, stride), fmt.Sprintf("(%s * %d)", idx, maxInt(1, fStride)), el)
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		if err != nil {
			return "", "", false, err
		}
		c.emit("}")
		return buf, fBuf, af, nil
	}

	buf, fBuf, sawFault, err := emitMat(needFault)
	if err != nil {
		return SymVal{}, err
	}
	if !needFault && sawFault && fStride > 0 {
		c.restore(snap)
		if c.target == TargetMetal {
			withFaultWords := totalWords + faultWords
			if withFaultWords > maxMetalMatArrayWords || c.metalScratchWords+withFaultWords > maxMetalOptionalScratchWords {
				return v, nil
			}
		}
		buf, fBuf, _, err = emitMat(true)
		if err != nil {
			return SymVal{}, err
		}
	}

	matArr := &SymArray{
		Len:        n,
		ElemShape:  elemShape,
		IsComputed: false,
		ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
			off := fmt.Sprintf("((%s) * %d)", idxExpr, stride)
			fOff := fmt.Sprintf("((%s) * %d)", idxExpr, maxInt(1, fStride))
			return cc.readFromLocalBuf(buf, fBuf, off, fOff, elemShape), nil
		},
	}
	return SymVal{Kind: KindArray, Shape: ArrayShape(n, elemShape), Arr: matArr}, nil
}

func (c *compiler) materializeData(v SymVal) (SymVal, error) {
	switch v.Kind {
	case KindArray:
		return c.materializeArray(v)
	case KindPair:
		l, err := c.materializeData(*v.Left)
		if err != nil {
			return SymVal{}, err
		}
		r, err := c.materializeData(*v.Right)
		if err != nil {
			return SymVal{}, err
		}
		sh := PairShape(l.Shape, r.Shape)
		sh.TupleArity = v.Shape.TupleArity
		return SymVal{Kind: KindPair, Shape: sh, Left: &l, Right: &r}, nil
	case KindShape:
		fields := make([]SymVal, len(v.Fields))
		for i := range v.Fields {
			mf, err := c.materializeData(v.Fields[i])
			if err != nil {
				return SymVal{}, err
			}
			fields[i] = mf
		}
		return SymVal{Kind: KindShape, Shape: v.Shape, Fields: fields}, nil
	}
	return v, nil
}

func (c *compiler) flattenScalars(v SymVal, out *[]SymVal) {
	switch v.Kind {
	case KindFloat, KindFloat64, KindInt, KindBool:
		*out = append(*out, c.forceSym(v))
	case KindPair:
		c.flattenScalars(*v.Left, out)
		c.flattenScalars(*v.Right, out)
	case KindShape:
		for _, fv := range v.Fields {
			c.flattenScalars(fv, out)
		}
	}
}

func unflattenScalarsWithFaults(s Shape, vars []string, faultVars []string, kinds []Kind, idx *int) SymVal {
	switch s.Kind {
	case KindZeroCot:
		return SymVal{Kind: KindZeroCot, Shape: s}
	case KindFloat, KindFloat64, KindInt, KindBool:
		var fe string
		if len(faultVars) > *idx {
			fe = faultVars[*idx]
		}
		v := SymVal{Kind: kinds[*idx], Shape: s, Expr: vars[*idx], FaultExpr: fe}
		*idx++
		return v
	case KindPair:
		l := unflattenScalarsWithFaults(*s.Left, vars, faultVars, kinds, idx)
		r := unflattenScalarsWithFaults(*s.Right, vars, faultVars, kinds, idx)
		return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fields[i] = unflattenScalarsWithFaults(sl, vars, faultVars, kinds, idx)
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: fields}
	}
	return SymVal{}
}

func (c *compiler) coerceSymForSelect(v SymVal, target Shape) (SymVal, error) {
	if v.Kind == KindInt && IsFloatKind(target.Kind) {
		if target.Kind == KindFloatLit {
			return c.promoteIntToFloatLit(v), nil
		}
		return c.specializeFloatSym(v, target.Kind), nil
	}
	if v.Kind == KindPair && target.Kind == KindPair {
		l, err := c.coerceSymForSelect(*v.Left, *target.Left)
		if err != nil {
			return SymVal{}, err
		}
		r, err := c.coerceSymForSelect(*v.Right, *target.Right)
		if err != nil {
			return SymVal{}, err
		}
		out := PairShape(l.Shape, r.Shape)
		out.TupleArity = target.TupleArity
		if out.TupleArity == 0 {
			out.TupleArity = v.Shape.TupleArity
		}
		return SymVal{Kind: KindPair, Shape: out, FaultExpr: v.FaultExpr, Left: &l, Right: &r}, nil
	}
	return c.coerceSymToShape(v, target)
}

func (c *compiler) symMuxElem(cond SymVal, a, b SymVal) (SymVal, error) {
	if !shapeHasArray(a.Shape) && !shapeHasArray(b.Shape) {
		return c.symSelect(cond, a, b)
	}
	condBound := c.ensureScalarBound(cond)
	uShape, ok := UnifyShapes(a.Shape, b.Shape)
	if !ok {
		return SymVal{}, fmt.Errorf("updated: mismatched element types %s vs %s", a.Shape.String(), b.Shape.String())
	}
	ac, err := c.coerceSymToShape(a, uShape)
	if err != nil {
		return SymVal{}, err
	}
	bc, err := c.coerceSymToShape(b, uShape)
	if err != nil {
		return SymVal{}, err
	}
	var rec func(x, y SymVal) (SymVal, error)
	rec = func(x, y SymVal) (SymVal, error) {
		if !shapeHasArray(x.Shape) {
			return c.symSelect(condBound, x, y)
		}
		switch x.Kind {
		case KindPair:
			l, err := rec(*x.Left, *y.Left)
			if err != nil {
				return SymVal{}, err
			}
			r, err := rec(*x.Right, *y.Right)
			if err != nil {
				return SymVal{}, err
			}
			sh := PairShape(l.Shape, r.Shape)
			sh.TupleArity = x.Shape.TupleArity
			return SymVal{Kind: KindPair, Shape: sh, Left: &l, Right: &r}, nil
		case KindShape:
			fields := make([]SymVal, len(x.Fields))
			for i := range x.Fields {
				mf, err := rec(x.Fields[i], y.Fields[i])
				if err != nil {
					return SymVal{}, err
				}
				fields[i] = mf
			}
			return SymVal{Kind: KindShape, Shape: x.Shape, Fields: fields}, nil
		case KindArray:
			xa, ya := x.Arr, y.Arr
			fa := c.orFaultExprs(x.FaultExpr, xa.ArrFault)
			fb := c.orFaultExprs(y.FaultExpr, ya.ArrFault)
			muxF := c.orFaultExprs(condBound.FaultExpr, c.muxFaultExpr(condBound.Expr, fa, fb))
			muxArr := newComputedSymArray(xa.Len, xa.ElemShape, func(cc *compiler, subIdx string) (SymVal, error) {
				xe, err := xa.ElemAt(cc, subIdx)
				if err != nil {
					return SymVal{}, err
				}
				ye, err := ya.ElemAt(cc, subIdx)
				if err != nil {
					return SymVal{}, err
				}
				return cc.symMuxElem(condBound, cc.attachFaultToSym(xe, fa), cc.attachFaultToSym(ye, fb))
			})
			muxArr.ArrFault = muxF
			return SymVal{Kind: KindArray, Shape: x.Shape, FaultExpr: muxF, Arr: muxArr}, nil
		}
		return c.symSelect(condBound, x, y)
	}
	return rec(ac, bc)
}

func (c *compiler) symSelect(cond SymVal, tVal, fVal SymVal) (SymVal, error) {
	selName := ast.OpSelect.Format(corpusDialect(c.corpus))
	cond = c.forceSym(cond)
	condExpr := cond.Expr
	condFault := cond.FaultExpr
	if tVal.Kind == KindQuot || fVal.Kind == KindQuot {
		return SymVal{}, fmt.Errorf("compile %s: cannot select over block closures", selName)
	}
	if tVal.Kind == KindArray || fVal.Kind == KindArray || shapeHasArray(tVal.Shape) || shapeHasArray(fVal.Shape) {
		return SymVal{}, fmt.Errorf("compile %s: non-register array types %s vs %s",
			selName, tVal.Shape.String(), fVal.Shape.String())
	}
	uShape, ok := unifySelectShapes(tVal.Shape, fVal.Shape)
	if !ok {
		return SymVal{}, fmt.Errorf("compile %s: mismatched types %s vs %s",
			selName, tVal.Shape.String(), fVal.Shape.String())
	}
	tv, err := c.coerceSymForSelect(tVal, uShape)
	if err != nil {
		return SymVal{}, err
	}
	fv, err := c.coerceSymForSelect(fVal, uShape)
	if err != nil {
		return SymVal{}, err
	}

	var selRec func(a, b SymVal) (SymVal, error)
	selRec = func(a, b SymVal) (SymVal, error) {
		switch a.Kind {
		case KindZeroCot:
			out := a
			out.FaultExpr = c.orFaultExprs(condFault, c.muxFaultExpr(condExpr, a.FaultExpr, b.FaultExpr))
			return out, nil
		case KindFloatLit:
			return c.makePolySelect(condExpr, condFault, a, b), nil
		case KindFloat, KindFloat64, KindInt, KindBool:
			a = c.forceSym(a)
			b = c.forceSym(b)
			out := c.letScalar(a.Kind, fmt.Sprintf("((%s) ? (%s) : (%s))", condExpr, a.Expr, b.Expr))
			out.FaultExpr = c.orFaultExprs(condFault, c.muxFaultExpr(condExpr, a.FaultExpr, b.FaultExpr))
			return out, nil
		case KindPair:
			l, err := selRec(*a.Left, *b.Left)
			if err != nil {
				return SymVal{}, err
			}
			r, err := selRec(*a.Right, *b.Right)
			if err != nil {
				return SymVal{}, err
			}
			return SymVal{Kind: KindPair, Shape: a.Shape, Left: &l, Right: &r}, nil
		case KindShape:
			fields := make([]SymVal, len(a.Fields))
			for i := range a.Fields {
				sf, err := selRec(a.Fields[i], b.Fields[i])
				if err != nil {
					return SymVal{}, err
				}
				fields[i] = sf
			}
			return SymVal{Kind: KindShape, Shape: a.Shape, Fields: fields}, nil
		default:
			return SymVal{}, fmt.Errorf("compile %s: unsupported shape %s", selName, a.Shape.String())
		}
	}
	return selRec(tv, fv)
}

func symTuple(elems []SymVal) (SymVal, error) {
	if len(elems) < 2 {
		return SymVal{}, fmt.Errorf("tuple requires at least 2 elements")
	}
	cur := elems[len(elems)-1]
	if cur.Kind == KindQuot {
		return SymVal{}, fmt.Errorf("cannot pack a block closure into a tuple")
	}
	for i := len(elems) - 2; i >= 0; i-- {
		if elems[i].Kind == KindQuot {
			return SymVal{}, fmt.Errorf("cannot pack a block closure into a tuple")
		}
		l, r := elems[i], cur
		sh := PairShape(l.Shape, r.Shape)
		sh.TupleArity = len(elems) - i
		cur = SymVal{
			Kind:  KindPair,
			Shape: sh,
			Left:  &l,
			Right: &r,
		}
	}
	return cur, nil
}

func countSelfReadsInExpr(e ast.Expr) int {
	switch e.Kind {
	case ast.ExprSelf:
		return 1
	case ast.ExprTuple:
		n := 0
		for _, el := range e.Tuple {
			n += countSelfReadsInExpr(el)
		}
		return n
	case ast.ExprBlock:
		if e.BlockBody != nil {
			inner := countSelfReadsInBody(*e.BlockBody)
			if inner > 0 {
				return 2
			}
		}
	case ast.ExprSend:
		n := 0
		if e.SendKind == ast.SendValue && e.Receiver != nil {
			n += countSelfReadsInExpr(*e.Receiver)
		}
		for _, arg := range e.Args {
			n += countSelfReadsInExpr(arg)
		}
		return n
	}
	return 0
}

func countSelfReadsInBody(b ast.Body) int {
	total := 0
	for _, a := range b.Assigns {
		total += countSelfReadsInExpr(a.Value)
	}
	return total + countSelfReadsInExpr(b.Result)
}

func countVarReadsInExpr(name string, e ast.Expr) int {
	switch e.Kind {
	case ast.ExprIdent:
		if !e.IsConst && e.Sym == name {
			return 1
		}
	case ast.ExprTuple:
		n := 0
		for _, el := range e.Tuple {
			n += countVarReadsInExpr(name, el)
		}
		return n
	case ast.ExprBlock:
		for _, bp := range e.BlockPars {
			if bp == name {
				return 0
			}
		}
		if e.BlockBody != nil {
			for _, t := range e.BlockBody.Temps {
				if t == name {
					return 0
				}
			}
			// Any reference inside a closure may execute across array elements, so count >= 2 to trigger materialization if needed.
			inner := countVarReadsInRemaining(name, e.BlockBody.Assigns, e.BlockBody.Result)
			if inner > 0 {
				return 2
			}
		}
	case ast.ExprSend:
		n := 0
		if e.SendKind == ast.SendValue && e.Receiver != nil {
			n += countVarReadsInExpr(name, *e.Receiver)
		}
		for _, arg := range e.Args {
			n += countVarReadsInExpr(name, arg)
		}
		return n
	}
	return 0
}

func countVarReadsInRemaining(name string, assigns []ast.AssignStmt, res ast.Expr) int {
	total := 0
	for _, a := range assigns {
		total += countVarReadsInExpr(name, a.Value)
		// If `name` is rebound later in the same scope, subsequent reads see the new binding!
		if a.Var == name {
			return total
		}
		for _, p := range a.TuplePat {
			if p == name {
				return total
			}
		}
	}
	return total + countVarReadsInExpr(name, res)
}

// bodyAssignMultiRead precomputes in O(N) (via a single backward pass) whether each
// assignment target in `body.Assigns` has > 1 live read in the remaining statements
// and `body.Result` (matching `countVarReadsInRemaining(name, body.Assigns[idx+1:], body.Result) > 1`
// including rebinding/shadowing and closure >= 2 amplification).
type bodyAssignMultiRead struct {
	varMulti   []bool
	tupleMulti [][]bool
}

func computeBodyAssignMultiRead(body ast.Body) bodyAssignMultiRead {
	n := len(body.Assigns)
	out := bodyAssignMultiRead{
		varMulti:   make([]bool, n),
		tupleMulti: make([][]bool, n),
	}
	if n == 0 {
		return out
	}

	var collectBlockFree func(b ast.Body, params []string) map[string]bool
	var addExprReads func(e ast.Expr, counts map[string]int, weight int)
	addExprReads = func(e ast.Expr, counts map[string]int, weight int) {
		switch e.Kind {
		case ast.ExprIdent:
			if !e.IsConst {
				counts[e.Sym] += weight
			}
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				addExprReads(el, counts, weight)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				free := collectBlockFree(*e.BlockBody, e.BlockPars)
				for sym := range free {
					counts[sym] += 2
				}
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.Receiver != nil {
				addExprReads(*e.Receiver, counts, weight)
			}
			for _, arg := range e.Args {
				addExprReads(arg, counts, weight)
			}
		}
	}
	collectBlockFree = func(b ast.Body, params []string) map[string]bool {
		live := map[string]int{}
		addExprReads(b.Result, live, 1)
		for i := len(b.Assigns) - 1; i >= 0; i-- {
			a := b.Assigns[i]
			if a.Var != "" {
				delete(live, a.Var)
			}
			for _, p := range a.TuplePat {
				delete(live, p)
			}
			addExprReads(a.Value, live, 1)
		}
		for _, bp := range params {
			delete(live, bp)
		}
		for _, t := range b.Temps {
			delete(live, t)
		}
		free := make(map[string]bool, len(live))
		for k, v := range live {
			if v > 0 {
				free[k] = true
			}
		}
		return free
	}

	reads := make(map[string]int, n)
	addExprReads(body.Result, reads, 1)
	for idx := n - 1; idx >= 0; idx-- {
		asgn := body.Assigns[idx]
		if len(asgn.TuplePat) > 0 {
			tm := make([]bool, len(asgn.TuplePat))
			for i, p := range asgn.TuplePat {
				tm[i] = reads[p] > 1
			}
			out.tupleMulti[idx] = tm
			for _, p := range asgn.TuplePat {
				delete(reads, p)
			}
		} else if asgn.Var != "" {
			out.varMulti[idx] = reads[asgn.Var] > 1
			delete(reads, asgn.Var)
		}
		addExprReads(asgn.Value, reads, 1)
	}
	return out
}

func collectFreeVarsInBody(b ast.Body, params []string, out map[string]bool) {
	bound := map[string]bool{}
	for _, p := range params {
		bound[p] = true
	}
	for _, t := range b.Temps {
		bound[t] = true
	}
	var walk func(e ast.Expr)
	walk = func(e ast.Expr) {
		switch e.Kind {
		case ast.ExprIdent:
			if !e.IsConst && !bound[e.Sym] {
				out[e.Sym] = true
			}
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				walk(el)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				sub := map[string]bool{}
				collectFreeVarsInBody(*e.BlockBody, e.BlockPars, sub)
				for k := range sub {
					if !bound[k] {
						out[k] = true
					}
				}
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.Receiver != nil {
				walk(*e.Receiver)
			}
			for _, arg := range e.Args {
				walk(arg)
			}
		}
	}
	for _, a := range b.Assigns {
		walk(a.Value)
	}
	walk(b.Result)
}

// collectFreeVarsOrdered returns free variable names referenced in `b` (excluding `params` and
// body temps) in deterministic AST first-use order, independent of Go map iteration or alpha-renaming.
func collectFreeVarsOrdered(b ast.Body, params []string) []string {
	bound := map[string]bool{}
	for _, p := range params {
		bound[p] = true
	}
	for _, t := range b.Temps {
		bound[t] = true
	}
	seen := map[string]bool{}
	var ordered []string
	var walk func(e ast.Expr)
	walk = func(e ast.Expr) {
		switch e.Kind {
		case ast.ExprIdent:
			if !e.IsConst && !bound[e.Sym] && !seen[e.Sym] {
				seen[e.Sym] = true
				ordered = append(ordered, e.Sym)
			}
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				walk(el)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				for _, k := range collectFreeVarsOrdered(*e.BlockBody, e.BlockPars) {
					if !bound[k] && !seen[k] {
						seen[k] = true
						ordered = append(ordered, k)
					}
				}
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.Receiver != nil {
				walk(*e.Receiver)
			}
			for _, arg := range e.Args {
				walk(arg)
			}
		}
	}
	for _, a := range b.Assigns {
		walk(a.Value)
	}
	walk(b.Result)
	return ordered
}

func (c *compiler) evalBody(body ast.Body, env *symEnv) (SymVal, error) {
	if c.depth > 256 {
		return SymVal{}, fmt.Errorf("compile depth exceeded (possible cycle)")
	}
	c.depth++
	defer func() { c.depth-- }()

	if !c.inLCARegion && !c.inConst && envHasLazyLeaves(env) {
		c.inLCARegion = true
		savedCur := c.curLCABlock
		defer func() {
			c.inLCARegion = false
			c.curLCABlock = savedCur
		}()
		if rootBlk := c.analyzeLazyLeafLCAs(body, env); rootBlk != nil {
			for _, lf := range rootBlk.forceLeaves {
				lf.force(c)
			}
			c.curLCABlock = rootBlk
		}
	}

	localVars := make(map[string]SymVal, len(env.vars)+len(body.Temps))
	for k, v := range env.vars {
		localVars[k] = v
	}
	localEnv := &symEnv{
		vars:    localVars,
		hasSelf: env.hasSelf,
		self:    env.self,
	}

	multiReads := computeBodyAssignMultiRead(body)
	for idx, asgn := range body.Assigns {
		val, err := c.evalExpr(asgn.Value, localEnv)
		if err != nil {
			return SymVal{}, err
		}
		if len(asgn.TuplePat) > 0 {
			if val.Kind == KindShape {
				return SymVal{}, fmt.Errorf("%s", formatNominalDestructureDiag(corpusDialect(c.corpus), val.Shape.ShapeName))
			}
			if asgn.StrictTupleArity {
				if err := checkStrictTuplePatArity(asgn.TuplePat, val.Shape); err != nil {
					return SymVal{}, err
				}
			}
			cur := val
			tm := multiReads.tupleMulti[idx]
			for i := 0; i < len(asgn.TuplePat)-1; i++ {
				if cur.Kind != KindPair {
					return SymVal{}, fmt.Errorf("tuple destructuring '{ %s } :=' expected Tuple, got %s",
						strings.Join(asgn.TuplePat, ". "), val.Shape.String())
				}
				item := *cur.Left
				if item.Kind != KindQuot && tm[i] {
					item, err = c.materializeData(item)
					if err != nil {
						return SymVal{}, err
					}
				}
				localEnv.vars[asgn.TuplePat[i]] = item
				cur = *cur.Right
			}
			lastIdx := len(asgn.TuplePat) - 1
			lastVar := asgn.TuplePat[lastIdx]
			if cur.Kind != KindQuot && tm[lastIdx] {
				cur, err = c.materializeData(cur)
				if err != nil {
					return SymVal{}, err
				}
			}
			localEnv.vars[lastVar] = cur
		} else {
			if val.Kind != KindQuot && multiReads.varMulti[idx] {
				val, err = c.materializeData(val)
				if err != nil {
					return SymVal{}, err
				}
			}
			localEnv.vars[asgn.Var] = val
		}
	}
	resVal, resErr := c.evalExpr(body.Result, localEnv)
	if resErr == nil && c.lazyViewErr != nil {
		err := c.lazyViewErr
		c.lazyViewErr = nil
		return SymVal{}, err
	}
	return resVal, resErr
}

func (c *compiler) evalConst(name string) (SymVal, error) {
	if sv, ok := c.constCache[name]; ok {
		return sv, nil
	}
	if kv, ok := c.knownConsts[name]; ok && kv.Kind == KindArray {
		sv, err := c.hoistKnownConstArray(kv)
		if err != nil {
			return SymVal{}, err
		}
		c.constCache[name] = sv
		return sv, nil
	}
	cd, ok := c.consts[name]
	if !ok {
		return SymVal{}, fmt.Errorf("compile: unknown constant %q", name)
	}
	savedLines, savedIndent, savedInConst := c.lines, c.indent, c.inConst
	// Constant definitions are emitted at function scope (constLines), not at
	// the point of first use, so they get their own heap scope stack: buffers
	// allocated at the constant's top level live until the function returns,
	// while buffers allocated inside one of its loops are freed in that loop.
	savedHeap := c.heapScopes
	c.lines = nil
	c.indent = 1
	c.inConst = true
	c.heapScopes = [][]string{nil}
	defer func() {
		c.lines = savedLines
		c.indent = savedIndent
		c.inConst = savedInConst
		c.heapScopes = savedHeap
	}()
	sv, err := c.evalExpr(cd.Value, &symEnv{vars: map[string]SymVal{}})
	if err != nil {
		return SymVal{}, err
	}
	if sv.Kind != KindQuot {
		sv, err = c.materializeData(sv)
		if err != nil {
			return SymVal{}, err
		}
	}
	c.constLines = append(c.constLines, c.lines...)
	c.constCache[name] = sv
	if len(savedHeap) == 0 {
		savedHeap = [][]string{nil}
	}
	savedHeap[0] = append(savedHeap[0], c.heapScopes[0]...)
	return sv, nil
}

func countHoistedLeafCols(s Shape) int {
	switch s.Kind {
	case KindZeroCot:
		return 0
	case KindInt, KindBool, KindFloat, KindFloatLit, KindFloat64:
		return 1
	case KindPair:
		return countHoistedLeafCols(*s.Left) + countHoistedLeafCols(*s.Right)
	case KindShape:
		sum := 0
		for _, sl := range s.SlotShapes {
			sum += countHoistedLeafCols(sl)
		}
		return sum
	case KindArray:
		return countHoistedLeafCols(*s.Elem)
	}
	return 0
}

func collectHoistedColKinds(s Shape, out *[]Kind) {
	switch s.Kind {
	case KindInt, KindBool, KindFloat, KindFloat64:
		*out = append(*out, s.Kind)
	case KindFloatLit:
		*out = append(*out, KindFloat)
	case KindPair:
		collectHoistedColKinds(*s.Left, out)
		collectHoistedColKinds(*s.Right, out)
	case KindShape:
		for _, sl := range s.SlotShapes {
			collectHoistedColKinds(sl, out)
		}
	case KindArray:
		collectHoistedColKinds(*s.Elem, out)
	}
}

func (c *compiler) formatHoistedScalarLit(v Value, k Kind) string {
	switch k {
	case KindInt:
		if v.I32 == math.MinInt32 {
			return "(-2147483647 - 1)"
		}
		return strconv.FormatInt(int64(v.I32), 10)
	case KindBool:
		if v.Bool {
			return "true"
		}
		return "false"
	case KindFloat64:
		if c.target == TargetC {
			return fmtF64Literal(v.AsF64())
		}
		c.usesDF64 = true
		c.hasHoistedDF64 = true
		hi, lo := SplitF64ToDF64(v.AsF64())
		return fmt.Sprintf("{ %s, %s }", fmtF32Literal(hi), fmtF32Literal(lo))
	default:
		if c.target == TargetC {
			return fmtF64Literal(v.AsF64())
		}
		return fmtF32Literal(float32(v.AsF64()))
	}
}

func (c *compiler) hoistedColDeclType(k Kind) string {
	qual := "static const"
	if c.target == TargetMetal {
		qual = "constant"
	}
	switch k {
	case KindInt:
		return qual + " int"
	case KindBool:
		return qual + " bool"
	case KindFloat64:
		if c.target == TargetC {
			return qual + " double"
		}
		return qual + " df64"
	default:
		if c.target == TargetC {
			return qual + " double"
		}
		return qual + " float"
	}
}

// hoistKnownConstArray hoists a compile-time `Known` array constant into file-scope Metal `constant`
// address space (`static const` in C99 and `c-emu`) with zero per-thread stack RAM or initialization loops (§4.3 item 3).
func (c *compiler) hoistKnownConstArray(kv Value) (SymVal, error) {
	arrSh := DefaultConcreteShape(kv.Shape)
	elemSh := *arrSh.Elem
	n := len(kv.Elems)

	var colKinds []Kind
	collectHoistedColKinds(elemSh, &colKinds)
	numCols := len(colKinds)
	colLits := make([][]string, numCols)

	var appendElem func(val Value, s Shape, colIdx *int)
	appendElem = func(val Value, s Shape, colIdx *int) {
		switch s.Kind {
		case KindZeroCot:
			return
		case KindInt, KindBool, KindFloat, KindFloatLit, KindFloat64:
			ci := *colIdx
			colLits[ci] = append(colLits[ci], c.formatHoistedScalarLit(val, colKinds[ci]))
			*colIdx++
		case KindPair:
			appendElem(*val.Left, *s.Left, colIdx)
			appendElem(*val.Right, *s.Right, colIdx)
		case KindShape:
			for i, sl := range s.SlotShapes {
				appendElem(val.Fields[i], sl, colIdx)
			}
		case KindArray:
			startCol := *colIdx
			subCols := countHoistedLeafCols(*s.Elem)
			for j := 0; j < len(val.Elems); j++ {
				ci := startCol
				appendElem(val.Elems[j], *s.Elem, &ci)
			}
			*colIdx = startCol + subCols
		}
	}

	for row := 0; row < n; row++ {
		ci := 0
		appendElem(kv.Elems[row], elemSh, &ci)
	}

	c.nextTableID++
	tblID := c.nextTableID
	fnTag := c.fnName
	if fnTag == "" {
		fnTag = "lam_kernel"
	}
	tblSyms := make([]string, numCols)
	for ci := 0; ci < numCols; ci++ {
		sym := fmt.Sprintf("lam_ktbl_%s_%d_c%d", fnTag, tblID, ci)
		tblSyms[ci] = sym
		decl := fmt.Sprintf("%s %s[%d] = { %s };",
			c.hoistedColDeclType(colKinds[ci]), sym, len(colLits[ci]), strings.Join(colLits[ci], ", "))
		c.fileConstDecls = append(c.fileConstDecls, decl)
	}

	var readHoisted func(cc *compiler, s Shape, idxExpr string, colIdx *int) SymVal
	readHoisted = func(cc *compiler, s Shape, idxExpr string, colIdx *int) SymVal {
		switch s.Kind {
		case KindZeroCot:
			return SymVal{Kind: KindZeroCot, Shape: s}
		case KindInt, KindBool, KindFloat, KindFloat64:
			ci := *colIdx
			*colIdx++
			if colKinds[ci] == KindFloat64 && cc.target != TargetC {
				cc.usesDF64 = true
			}
			return SymVal{
				Kind:  colKinds[ci],
				Shape: ScalarShape(colKinds[ci]),
				Expr:  fmt.Sprintf("%s[%s]", tblSyms[ci], idxExpr),
			}
		case KindPair:
			l := readHoisted(cc, *s.Left, idxExpr, colIdx)
			r := readHoisted(cc, *s.Right, idxExpr, colIdx)
			return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
		case KindShape:
			fields := make([]SymVal, len(s.SlotShapes))
			for i, sl := range s.SlotShapes {
				fields[i] = readHoisted(cc, sl, idxExpr, colIdx)
			}
			return SymVal{Kind: KindShape, Shape: s, Fields: fields}
		case KindArray:
			startCol := *colIdx
			subCols := countHoistedLeafCols(*s.Elem)
			*colIdx = startCol + subCols
			subLen := s.ArrayLen
			subElem := *s.Elem
			subArr := &SymArray{
				Len:        subLen,
				ElemShape:  subElem,
				IsComputed: false,
				ElemAt: func(cc2 *compiler, innerIdx string) (SymVal, error) {
					ci := startCol
					flatIdx := fmt.Sprintf("((%s) * %d + (%s))", idxExpr, subLen, innerIdx)
					return readHoisted(cc2, subElem, flatIdx, &ci), nil
				},
			}
			return SymVal{Kind: KindArray, Shape: s, Arr: subArr}
		}
		return SymVal{}
	}

	arr := &SymArray{
		Len:        n,
		ElemShape:  elemSh,
		IsComputed: false,
		ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
			ci := 0
			return readHoisted(cc, elemSh, idxExpr, &ci), nil
		},
	}
	return SymVal{Kind: KindArray, Shape: arrSh, Arr: arr}, nil
}

func (c *compiler) evalExpr(e ast.Expr, env *symEnv) (SymVal, error) {
	if c.nextID > maxCompiledSSATemps {
		return SymVal{}, fmt.Errorf("compile: kernel exceeded SSA expansion budget (%d temporaries); split multi-stage large-array chains across a lam pipeline schedule", maxCompiledSSATemps)
	}
	switch e.Kind {
	case ast.ExprInt:
		return SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: fmtI32Literal(int32(e.IntVal))}, nil
	case ast.ExprFloat:
		return SymVal{
			Kind:     KindFloatLit,
			Shape:    ScalarShape(KindFloatLit),
			ConstF64: e.FloatVal,
			Expr:     fmtF64Literal(e.FloatVal),
		}, nil
	case ast.ExprBool:
		bStr := "false"
		if e.BoolVal {
			bStr = "true"
		}
		return SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: bStr}, nil
	case ast.ExprZeroCot:
		return SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}, nil
	case ast.ExprSelf:
		if !env.hasSelf {
			return SymVal{}, fmt.Errorf("compile: 'self' outside instance method")
		}
		return env.self, nil
	case ast.ExprIdent:
		if e.IsConst {
			return c.evalConst(e.Sym)
		}
		sv, ok := env.vars[e.Sym]
		if !ok {
			return SymVal{}, fmt.Errorf("compile: unbound variable %q", e.Sym)
		}
		return sv, nil
	case ast.ExprTuple:
		elems := make([]SymVal, len(e.Tuple))
		for i, el := range e.Tuple {
			sv, err := c.evalExpr(el, env)
			if err != nil {
				return SymVal{}, err
			}
			elems[i] = sv
		}
		return symTuple(elems)
	case ast.ExprBlock:
		freeKeys := collectFreeVarsOrdered(*e.BlockBody, e.BlockPars)
		capt := make(map[string]SymVal, len(freeKeys))
		for _, k := range freeKeys {
			if v, ok := env.vars[k]; ok {
				if v.Kind != KindQuot {
					mv, err := c.materializeData(v)
					if err != nil {
						return SymVal{}, err
					}
					v = mv
				}
				capt[k] = v
			}
		}
		q := SymVal{
			Kind:        KindQuot,
			Shape:       Shape{Kind: KindQuot},
			QuotParams:  append([]string(nil), e.BlockPars...),
			QuotBody:    *e.BlockBody,
			QuotCapt:    capt,
			QuotHasSelf: env.hasSelf,
		}
		if env.hasSelf {
			sv := env.self
			if sv.Kind != KindQuot {
				msv, err := c.materializeData(sv)
				if err != nil {
					return SymVal{}, err
				}
				sv = msv
			}
			q.QuotSelf = &sv
		}
		return q, nil
	case ast.ExprSend:
		return c.evalSend(e, env)
	}
	return SymVal{}, fmt.Errorf("unsupported expression in compiler")
}

func (c *compiler) constructShapeSym(shapeName string, args []SymVal) (SymVal, error) {
	sd, ok := c.shapes[shapeName]
	if !ok {
		return SymVal{}, fmt.Errorf("compile: unknown shape %q", shapeName)
	}
	if len(args) != len(sd.Slots) {
		return SymVal{}, fmt.Errorf("shape %s expects %d slots, got %d", shapeName, len(sd.Slots), len(args))
	}
	argShapes := make([]Shape, len(args))
	for i, av := range args {
		if av.Kind == KindQuot {
			return SymVal{}, fmt.Errorf("shape %s slot %q cannot hold a block closure", shapeName, sd.Slots[i].Name)
		}
		argShapes[i] = av.Shape
	}
	sh, err := ConstructNominalShape(c.shapes, sd, argShapes)
	if err != nil {
		return SymVal{}, err
	}
	cp := make([]SymVal, len(args))
	for i, av := range args {
		cv, err := c.coerceSymToShape(av, sh.SlotShapes[i])
		if err != nil {
			return SymVal{}, err
		}
		cp[i] = cv
	}
	return SymVal{Kind: KindShape, Shape: sh, Fields: cp}, nil
}

func (c *compiler) execBlock(q SymVal, args []SymVal, caller string) (SymVal, error) {
	if q.Kind != KindQuot {
		return SymVal{}, fmt.Errorf("compile %s: expected block `[ ... ]`, got %s", caller, q.Shape.String())
	}
	if len(args) != len(q.QuotParams) {
		return SymVal{}, fmt.Errorf("compile %s: block expects %d parameters (%v), got %d",
			caller, len(q.QuotParams), q.QuotParams, len(args))
	}
	bVars := make(map[string]SymVal, len(q.QuotCapt)+len(args))
	for k, v := range q.QuotCapt {
		bVars[k] = v
	}
	for i, p := range q.QuotParams {
		av := args[i]
		if av.Kind != KindQuot && countVarReadsInRemaining(p, q.QuotBody.Assigns, q.QuotBody.Result) > 1 {
			var err error
			av, err = c.materializeData(av)
			if err != nil {
				return SymVal{}, err
			}
		}
		bVars[p] = av
	}
	bEnv := &symEnv{
		vars:    bVars,
		hasSelf: q.QuotHasSelf,
	}
	if q.QuotHasSelf && q.QuotSelf != nil {
		bEnv.self = *q.QuotSelf
	}
	return c.evalBody(q.QuotBody, bEnv)
}

func (c *compiler) evalSelectPrec(e ast.Expr, env *symEnv) (SymVal, error) {
	if len(e.Args) != 2 {
		return SymVal{}, fmt.Errorf("compile: selectPrec expects 2 arguments, got %d", len(e.Args))
	}
	var shapes []Shape
	if env.hasSelf && env.self.Kind != KindQuot {
		shapes = append(shapes, env.self.Shape)
	}
	for _, sv := range env.vars {
		if sv.Kind != KindQuot {
			shapes = append(shapes, sv.Shape)
		}
	}
	if fk, ok := ambientConcreteFloatKind(shapes...); ok {
		armIdx := 0
		if fk == KindFloat64 {
			armIdx = 1
		}
		v, err := c.evalExpr(e.Args[armIdx], env)
		if err != nil {
			return SymVal{}, err
		}
		if shapeHasFloatLit(v.Shape) {
			return c.coerceSymToShape(v, specializeShapeFloatLitsToKind(v.Shape, fk))
		}
		return v, nil
	}
	savedLCA := c.curLCABlock
	c.curLCABlock = nil
	v32, err := c.evalExpr(e.Args[0], env)
	if err != nil {
		c.curLCABlock = savedLCA
		return SymVal{}, err
	}
	v64, err := c.evalExpr(e.Args[1], env)
	c.curLCABlock = savedLCA
	if err != nil {
		return SymVal{}, err
	}
	if IsFloatKind(v32.Kind) && IsFloatKind(v64.Kind) {
		a, b := v32, v64
		return SymVal{
			Kind:   KindFloatLit,
			Shape:  ScalarShape(KindFloatLit),
			PolyID: c.allocPolyID(),
			PolyOp: polySelectPrec,
			PolyA:  &a,
			PolyB:  &b,
		}, nil
	}
	return v32, nil
}

func (c *compiler) evalSend(e ast.Expr, env *symEnv) (SymVal, error) {
	if e.EffectiveOp() == ast.OpSelectPrec {
		return c.evalSelectPrec(e, env)
	}
	args := make([]SymVal, len(e.Args))
	for i, argExpr := range e.Args {
		av, err := c.evalExpr(argExpr, env)
		if err != nil {
			return SymVal{}, err
		}
		args[i] = av
	}

	switch e.SendKind {
	case ast.SendShapeCtor:
		callArgs := args
		if len(e.ArgNames) > 0 {
			sd, ok := c.shapes[e.TargetShape]
			if !ok {
				return SymVal{}, fmt.Errorf("compile: unknown shape %q", e.TargetShape)
			}
			slotNames := make([]string, len(sd.Slots))
			for i, sl := range sd.Slots {
				slotNames[i] = sl.Name
			}
			reordered, rErr := ast.ReorderNamedArgs(slotNames, args, e.ArgNames, e.TargetShape)
			if rErr != nil {
				return SymVal{}, rErr
			}
			callArgs = reordered
		}
		return c.constructShapeSym(e.TargetShape, callArgs)

	case ast.SendShapeFromTuple:
		sd, ok := c.shapes[e.TargetShape]
		if !ok {
			return SymVal{}, fmt.Errorf("compile: unknown shape %q", e.TargetShape)
		}
		k := len(sd.Slots)
		fields := make([]SymVal, k)
		cur := args[0]
		for i := 0; i < k-1; i++ {
			if cur.Kind != KindPair {
				return SymVal{}, fmt.Errorf("%s fromTuple: expected %d-element Tuple, got %s",
					sd.Name, k, args[0].Shape.String())
			}
			fields[i] = *cur.Left
			cur = *cur.Right
		}
		fields[k-1] = cur
		return c.constructShapeSym(e.TargetShape, fields)

	case ast.SendModuleMethod:
		mk := e.TargetModule + "." + e.Selector
		md, ok := c.modMethods[mk]
		if !ok {
			return SymVal{}, fmt.Errorf("compile: unknown module method %q", mk)
		}
		callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
		if rErr != nil {
			return SymVal{}, rErr
		}
		mEnv := &symEnv{vars: make(map[string]SymVal, len(md.Params))}
		for i, p := range md.Params {
			av := callArgs[i]
			if av.Kind != KindQuot && countVarReadsInRemaining(p, md.Body.Assigns, md.Body.Result) > 1 {
				var err error
				av, err = c.materializeData(av)
				if err != nil {
					return SymVal{}, err
				}
			}
			mEnv.vars[p] = av
		}
		return c.evalBody(md.Body, mEnv)
	}

	dialect := corpusDialect(c.corpus)
	op := e.EffectiveOp()
	if op == ast.OpArrLit {
		return c.compileArrLit(args)
	}

	recv, err := c.evalExpr(*e.Receiver, env)
	if err != nil {
		return SymVal{}, err
	}

	if op == ast.OpTupleProj {
		return c.projectTupleSym(recv, e.TupleIdx)
	}

	effSel := e.EffectiveSelector(dialect)

	// 1. Synthesized shape slot readers, `.copy(...)`, & tuple conversion (0 SSA ops!)
	if recv.Kind == KindShape {
		if op == ast.OpCopy {
			return c.compileShapeCopy(recv, e.Keywords, args)
		}
		if effSel != "" && op != ast.OpToF32 && op != ast.OpToF64 && op != ast.OpSolves {
			if idx := recv.Shape.SlotIndex(effSel); idx >= 0 && len(args) == 0 {
				return recv.Fields[idx], nil
			}
		}
		if op == ast.OpAsTuple && len(args) == 0 && len(recv.Fields) >= 2 {
			return symTuple(recv.Fields)
		}
		if (op == ast.OpEq || op == ast.OpNe) && effSel != "" {
			recvType := recv.Shape.ReceiverTypeName()
			if md, ok := c.corpus.LookupInstanceMethod(recvType, effSel); ok {
				callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
				if rErr != nil {
					return SymVal{}, rErr
				}
				return c.compileInstanceMethodCall(md, recv, callArgs)
			}
		}
	}

	// 2. Built-in primitives
	if op != ast.OpNone {
		if handled, res, primErr := c.tryCompilePrimitive(recv, op, args); handled {
			return res, primErr
		}
	}

	// 3. User instance methods via trait lookup chain
	recvType := recv.Shape.ReceiverTypeName()
	if effSel != "" {
		if md, ok := c.corpus.LookupInstanceMethod(recvType, effSel); ok {
			callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
			if rErr != nil {
				return SymVal{}, rErr
			}
			return c.compileInstanceMethodCall(md, recv, callArgs)
		}
	}

	return SymVal{}, formatUnknownMemberDiag("compile", dialect, c.corpus != nil && c.corpus.IsLay, recvType, recv.Shape.String(), e)
}

func (c *compiler) projectTupleSym(recv SymVal, idx int) (SymVal, error) {
	if _, err := ProjectTupleShape(recv.Shape, idx); err != nil {
		return SymVal{}, err
	}
	arity := EffectiveTupleArity(recv.Shape)
	cur := recv
	fe := recv.FaultExpr
	for step := 1; step < idx; step++ {
		cur = *cur.Right
		fe = c.orFaultExprs(fe, cur.FaultExpr)
	}
	if idx < arity {
		return c.attachFaultToSym(*cur.Left, fe), nil
	}
	return c.attachFaultToSym(cur, fe), nil
}

func (c *compiler) compileArrLit(args []SymVal) (SymVal, error) {
	dialect := corpusDialect(c.corpus)
	opName := ast.OpArrLit.Format(dialect)
	if len(args) == 0 {
		return SymVal{}, fmt.Errorf("%s: array literal requires at least 1 element", opName)
	}
	if args[0].Kind == KindQuot {
		return SymVal{}, fmt.Errorf("%s: array literal cannot contain block closures", opName)
	}
	elemShape := args[0].Shape
	for i := 1; i < len(args); i++ {
		if args[i].Kind == KindQuot {
			return SymVal{}, fmt.Errorf("%s: array literal cannot contain block closures", opName)
		}
		u, ok := UnifyShapes(elemShape, args[i].Shape)
		if !ok {
			return SymVal{}, fmt.Errorf("%s: heterogeneous element at %d: expected %s, got %s",
				opName, i, elemShape.String(), args[i].Shape.String())
		}
		elemShape = u
	}
	elems := make([]SymVal, len(args))
	for i, a := range args {
		ce, err := c.coerceSymToShape(a, elemShape)
		if err != nil {
			return SymVal{}, err
		}
		ce, err = c.materializeData(ce)
		if err != nil {
			return SymVal{}, err
		}
		elems[i] = ce
	}
	n := len(elems)
	var scratchBuf, scratchFBuf string
	scratchReady := false
	arr := &SymArray{
		Len:         n,
		ElemShape:   elemShape,
		StaticElems: elems,
		ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
			if iv, convErr := strconv.Atoi(idxExpr); convErr == nil && iv >= 0 && iv < n {
				return elems[iv], nil
			}
			if !shapeHasArray(elemShape) {
				idxVar := cc.ensureScalarBound(SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: idxExpr})
				cur := elems[n-1]
				for i := n - 2; i >= 0; i-- {
					cond := cc.letScalar(KindBool, fmt.Sprintf("((%s) == %d)", idxVar.Expr, i))
					var err error
					cur, err = cc.symSelect(cond, elems[i], cur)
					if err != nil {
						return SymVal{}, err
					}
				}
				return cur, nil
			}
			storeShape := DefaultConcreteShape(elemShape)
			stride := cc.flatSlots(storeShape)
			fStride := countFaultSlots(storeShape)
			if !scratchReady {
				var err error
				scratchBuf, err = cc.allocLocalScratch("arrlit", cc.bufElemType(), n*maxInt(1, stride), opName)
				if err != nil {
					return SymVal{}, err
				}
				if fStride > 0 {
					scratchFBuf, err = cc.allocLocalScratch("arrlitf", cc.faultScratchElemType(), n*fStride, opName)
					if err != nil {
						return SymVal{}, err
					}
				}
				for i := 0; i < n; i++ {
					ce, err := cc.coerceSymToShape(elems[i], storeShape)
					if err != nil {
						return SymVal{}, err
					}
					if _, err := cc.writeToLocalBuf(scratchBuf, scratchFBuf, strconv.Itoa(i*stride), strconv.Itoa(i*maxInt(1, fStride)), ce); err != nil {
						return SymVal{}, err
					}
				}
				scratchReady = true
			}
			return cc.readFromLocalBuf(scratchBuf, scratchFBuf, fmt.Sprintf("((%s) * %d)", idxExpr, stride), fmt.Sprintf("((%s) * %d)", idxExpr, maxInt(1, fStride)), storeShape), nil
		},
	}
	return SymVal{Kind: KindArray, Shape: ArrayShape(n, elemShape), Arr: arr}, nil
}

func evalConstPolyFloat64(v SymVal) (float64, bool) {
	if v.FaultExpr != "" {
		return 0, false
	}
	if v.Kind == KindInt {
		iv, ok := parseConstI32Expr(v.Expr)
		return float64(iv), ok
	}
	if v.Kind != KindFloatLit {
		return 0, false
	}
	if v.PolyOp == polyNone {
		if math.IsNaN(v.ConstF64) || math.IsInf(v.ConstF64, 0) {
			return 0, false
		}
		return v.ConstF64, true
	}
	var res float64
	var ok bool
	switch v.PolyOp {
	case polyAdd, polySub, polyMul, polyDiv, polyAtan2:
		if v.PolyA == nil || v.PolyB == nil {
			return 0, false
		}
		a, okA := evalConstPolyFloat64(*v.PolyA)
		b, okB := evalConstPolyFloat64(*v.PolyB)
		if !okA || !okB {
			return 0, false
		}
		switch v.PolyOp {
		case polyAdd:
			res, ok = a+b, true
		case polySub:
			res, ok = a-b, true
		case polyMul:
			res, ok = a*b, true
		case polyDiv:
			if b == 0.0 {
				return 0, false
			}
			res, ok = a/b, true
		case polyAtan2:
			if math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(b) || math.IsInf(b, 0) {
				return 0, false
			}
			if a == 0.0 && b == 0.0 {
				res, ok = 0.0, true
			} else {
				res, ok = math.Atan2(a, b), true
			}
		}
	case polySelectPrec:
		if v.PolyA != nil && v.PolyB != nil {
			a, okA := evalConstPolyFloat64(*v.PolyA)
			b, okB := evalConstPolyFloat64(*v.PolyB)
			if okA && okB && a == b {
				res, ok = a, true
			}
		}
	case polyNeg, polySin, polyCos, polyExp, polySqrt, polyLn, polyRsqrt:
		if v.PolyA == nil {
			return 0, false
		}
		a, okA := evalConstPolyFloat64(*v.PolyA)
		if !okA {
			return 0, false
		}
		switch v.PolyOp {
		case polyNeg:
			res, ok = -a, true
		case polySin:
			if math.IsNaN(a) || math.IsInf(a, 0) || math.Abs(a) > MaxTrigDomainRad {
				return 0, false
			}
			res, ok = libmSin(a), true
		case polyCos:
			if math.IsNaN(a) || math.IsInf(a, 0) || math.Abs(a) > MaxTrigDomainRad {
				return 0, false
			}
			res, ok = libmCos(a), true
		case polyExp:
			if math.IsNaN(a) {
				return 0, false
			}
			res, ok = libmExp(a), true
		case polySqrt:
			if a < -1e-6 {
				return 0, false
			}
			if a < 0.0 {
				res, ok = 0.0, true
			} else {
				res, ok = math.Sqrt(a), true
			}
		case polyLn:
			if a <= 0.0 {
				return 0, false
			}
			res, ok = math.Log(a), true
		case polyRsqrt:
			if a <= 0.0 {
				return 0, false
			}
			res, ok = 1.0/math.Sqrt(a), true
		}
	}
	if !ok || math.IsNaN(res) || math.IsInf(res, 0) {
		return 0, false
	}
	return res, true
}

func (c *compiler) tryEvalPolyFloatLitCmp(op ast.PrimOp, a, b SymVal, depth int) (SymVal, bool) {
	if depth > 6 {
		return SymVal{}, false
	}
	if av, okA := evalConstPolyFloat64(a); okA {
		if bv, okB := evalConstPolyFloat64(b); okB {
			var cmp bool
			switch op {
			case ast.OpEq:
				cmp = av == bv
			case ast.OpNe:
				cmp = av != bv
			case ast.OpLt:
				cmp = av < bv
			case ast.OpGt:
				cmp = av > bv
			case ast.OpLe:
				cmp = av <= bv
			case ast.OpGe:
				cmp = av >= bv
			default:
				return SymVal{}, false
			}
			bStr := "false"
			if cmp {
				bStr = "true"
			}
			return c.letScalar(KindBool, bStr), true
		}
	}
	if a.PolyOp == polySelect && a.PolyA != nil && a.PolyB != nil && a.PolyCond != "" {
		if tCmp, okT := c.tryEvalPolyFloatLitCmp(op, *a.PolyA, b, depth+1); okT {
			if fCmp, okF := c.tryEvalPolyFloatLitCmp(op, *a.PolyB, b, depth+1); okF {
				out := c.letScalar(KindBool, fmt.Sprintf("((%s) ? (%s) : (%s))", a.PolyCond, tCmp.Expr, fCmp.Expr))
				out.FaultExpr = c.orFaultExprs(a.FaultExpr, a.PolyCondFault, c.muxFaultExpr(a.PolyCond, tCmp.FaultExpr, fCmp.FaultExpr))
				return out, true
			}
		}
	}
	if b.PolyOp == polySelect && b.PolyA != nil && b.PolyB != nil && b.PolyCond != "" {
		if tCmp, okT := c.tryEvalPolyFloatLitCmp(op, a, *b.PolyA, depth+1); okT {
			if fCmp, okF := c.tryEvalPolyFloatLitCmp(op, a, *b.PolyB, depth+1); okF {
				out := c.letScalar(KindBool, fmt.Sprintf("((%s) ? (%s) : (%s))", b.PolyCond, tCmp.Expr, fCmp.Expr))
				out.FaultExpr = c.orFaultExprs(b.FaultExpr, b.PolyCondFault, c.muxFaultExpr(b.PolyCond, tCmp.FaultExpr, fCmp.FaultExpr))
				return out, true
			}
		}
	}
	return SymVal{}, false
}

func (c *compiler) tryCompilePrimitive(recv SymVal, op ast.PrimOp, args []SymVal) (bool, SymVal, error) {
	dialect := corpusDialect(c.corpus)
	opName := op.FormatWithArity(dialect, len(args))
	if (op == ast.OpToF32 || op == ast.OpToF64) && len(args) == 0 {
		res, err := c.castSymFloatPrec(recv, op == ast.OpToF64, true)
		return true, res, err
	}

	if recv.Kind == KindQuot {
		if op == ast.OpApplyQuot || op == ast.OpAt {
			res, err := c.execBlock(recv, args, opName)
			return true, res, err
		}
	}

	if op == ast.OpSolves && len(args) == 2 {
		res, err := c.compileSolves(dialect, recv, args[0], args[1], opName)
		return true, res, err
	}

	if IsFloatKind(recv.Kind) || recv.Kind == KindInt {
		recv = c.forceSym(recv)
		for i := range args {
			if IsFloatKind(args[i].Kind) || args[i].Kind == KindInt || args[i].Kind == KindBool {
				args[i] = c.forceSym(args[i])
			}
		}
		switch op {
		case ast.OpAdd, ast.OpSub, ast.OpMul, ast.OpDiv:
			b := args[0]
			if !IsFloatKind(b.Kind) && b.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%s",
					ast.FormatScalarShapeArithDiag(dialect, recv.Shape.ReceiverTypeName(), op, b.Shape.String()))
			}
			isInt, fk, _, _, err := resolveBinaryNumericKind(dialect, recv.Kind, b.Kind, op)
			if err != nil {
				return true, SymVal{}, err
			}
			if isInt {
				baseFault := c.orFaultExprs(recv.FaultExpr, b.FaultExpr)
				if op == ast.OpDiv {
					bs := c.ensureScalarBound(b)
					df := c.letFault(fmt.Sprintf("((%s) == 0 ? LAM_FAULT_DIV_ZERO : 0u)", bs.Expr))
					out := c.letScalar(KindInt, fmt.Sprintf("euclid_div_safe(%s, %s)", recv.Expr, bs.Expr))
					out.FaultExpr = c.orFaultExprs(baseFault, df)
					return true, out, nil
				}
				if av, ok1 := parseConstI32Expr(recv.Expr); ok1 {
					if bv, ok2 := parseConstI32Expr(b.Expr); ok2 {
						var rv int32
						switch op {
						case ast.OpAdd:
							rv = int32(uint32(av) + uint32(bv))
						case ast.OpSub:
							rv = int32(uint32(av) - uint32(bv))
						case ast.OpMul:
							rv = int32(uint32(av) * uint32(bv))
						}
						return true, SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: fmtI32Literal(rv), FaultExpr: baseFault}, nil
					}
				}
				cOp, _ := op.CArithmeticSymbol()
				out := c.letScalar(KindInt, fmt.Sprintf("((int)((unsigned int)(%s) %s (unsigned int)(%s)))", recv.Expr, cOp, b.Expr))
				out.FaultExpr = baseFault
				return true, out, nil
			}
			if fk == KindFloatLit {
				return true, c.makePolyBinary(op, recv, b), nil
			}
			return true, c.emitConcreteFloatBinary(fk, op, recv, b), nil

		case ast.OpMod:
			b := args[0]
			if recv.Kind != KindInt || b.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%%: expected i32 operands, got %s and %s", recv.Shape.String(), b.Shape.String())
			}
			bs := c.ensureScalarBound(b)
			df := c.letFault(fmt.Sprintf("((%s) == 0 ? LAM_FAULT_DIV_ZERO : 0u)", bs.Expr))
			out := c.letScalar(KindInt, fmt.Sprintf("euclid_mod_safe(%s, %s)", recv.Expr, bs.Expr))
			out.FaultExpr = c.orFaultExprs(recv.FaultExpr, bs.FaultExpr, df)
			return true, out, nil

		case ast.OpNeg:
			if recv.Kind == KindInt {
				if av, ok := parseConstI32Expr(recv.Expr); ok {
					return true, SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: fmtI32Literal(int32(-uint32(av))), FaultExpr: recv.FaultExpr}, nil
				}
				out := c.letScalar(KindInt, fmt.Sprintf("((int)(-(unsigned int)(%s)))", recv.Expr))
				out.FaultExpr = recv.FaultExpr
				return true, out, nil
			}
			if recv.Kind == KindFloatLit {
				return true, c.makePolyUnary(ast.OpNeg, recv), nil
			}
			return true, c.emitConcreteFloatUnary(recv.Kind, ast.OpNeg, recv), nil

		case ast.OpSin, ast.OpCos, ast.OpExp, ast.OpSqrt, ast.OpLn, ast.OpRsqrt:
			fk, _, _ := unaryFloatKindAndCost(recv.Kind)
			if fk == KindFloatLit {
				return true, c.makePolyUnary(op, recv), nil
			}
			return true, c.emitConcreteFloatUnary(fk, op, recv), nil

		case ast.OpAtan2:
			b := args[0]
			if !IsFloatKind(b.Kind) && b.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%s: expected numeric right-hand operand, got %s", opName, b.Shape.String())
			}
			fk := KindFloatLit
			if recv.Kind != KindInt || b.Kind != KindInt {
				var err error
				_, fk, _, _, err = resolveBinaryNumericKind(dialect, recv.Kind, b.Kind, ast.OpAtan2)
				if err != nil {
					return true, SymVal{}, err
				}
			}
			if fk == KindFloatLit {
				return true, c.makePolyBinary(ast.OpAtan2, recv, b), nil
			}
			return true, c.emitConcreteFloatBinary(fk, ast.OpAtan2, recv, b), nil

		case ast.OpFloorI32, ast.OpToI32:
			if recv.Kind == KindInt {
				return true, recv, nil
			}
			fk, _, _ := unaryFloatKindAndCost(recv.Kind)
			if fk == KindFloatLit {
				fk = KindFloat
			}
			as := c.ensureScalarBound(c.specializeFloatSym(recv, fk))
			isFloor := op == ast.OpFloorI32
			if c.target == TargetC {
				var fltFn, valFn string
				if isFloor {
					valFn = "lam_floor_i32_f64_safe"
					if fk == KindFloat {
						fltFn = "lam_floor_i32_f32_oracle_fault"
					} else {
						fltFn = "lam_floor_i32_f64_fault"
					}
				} else {
					valFn = "lam_to_i32_f64_safe"
					if fk == KindFloat {
						fltFn = "lam_to_i32_f32_oracle_fault"
					} else {
						fltFn = "lam_to_i32_f64_fault"
					}
				}
				df := c.letFault(fmt.Sprintf("%s(%s)", fltFn, as.Expr))
				out := c.letScalar(KindInt, fmt.Sprintf("%s(%s)", valFn, as.Expr))
				out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
				return true, out, nil
			}
			if fk == KindFloat64 {
				c.usesDF64 = true
				fltFn, valFn := "lam_df64_to_i32_fault", "df64_to_i32_safe"
				if isFloor {
					fltFn, valFn = "lam_df64_floor_i32_fault", "df64_floor_i32_safe"
				}
				df := c.letFault(fmt.Sprintf("%s(%s)", fltFn, as.Expr))
				out := c.letScalar(KindInt, fmt.Sprintf("%s(%s)", valFn, as.Expr))
				out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
				return true, out, nil
			}
			valFn := "lam_to_i32_f32_safe"
			if isFloor {
				valFn = "lam_floor_i32_f32_safe"
			}
			df := c.letFault(fmt.Sprintf("lam_i32_cast_f32_fault(%s)", as.Expr))
			out := c.letScalar(KindInt, fmt.Sprintf("%s(%s)", valFn, as.Expr))
			out.FaultExpr = c.orFaultExprs(as.FaultExpr, df)
			return true, out, nil

		case ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe:
			b := args[0]
			if !IsFloatKind(b.Kind) && b.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%s: expected numeric right-hand operand, got %s", opName, b.Shape.String())
			}
			isInt, fk, _, _, err := resolveBinaryNumericKind(dialect, recv.Kind, b.Kind, op)
			if err != nil {
				return true, SymVal{}, err
			}
			cOp, _ := op.CComparisonSymbol()
			if isInt {
				out := c.letScalar(KindBool, fmt.Sprintf("((%s) %s (%s))", recv.Expr, cOp, b.Expr))
				out.FaultExpr = c.orFaultExprs(recv.FaultExpr, b.FaultExpr)
				return true, out, nil
			}
			if fk == KindFloatLit {
				if cmpSym, ok := c.tryEvalPolyFloatLitCmp(op, recv, b, 0); ok {
					return true, cmpSym, nil
				}
				fk = KindFloat64
			}
			as := c.ensureScalarBound(c.specializeFloatSym(recv, fk))
			bs := c.ensureScalarBound(c.specializeFloatSym(b, fk))
			cmpFault := c.orFaultExprs(as.FaultExpr, bs.FaultExpr, c.floatNonFiniteFaultExpr(as), c.floatNonFiniteFaultExpr(bs))
			if c.target != TargetC && fk == KindFloat64 {
				var expr string
				switch op {
				case ast.OpEq:
					expr = fmt.Sprintf("df64_eq(%s, %s)", as.Expr, bs.Expr)
				case ast.OpNe:
					expr = fmt.Sprintf("(!df64_eq(%s, %s))", as.Expr, bs.Expr)
				case ast.OpLt:
					expr = fmt.Sprintf("df64_lt(%s, %s)", as.Expr, bs.Expr)
				case ast.OpGt:
					expr = fmt.Sprintf("df64_gt(%s, %s)", as.Expr, bs.Expr)
				case ast.OpLe:
					expr = fmt.Sprintf("df64_le(%s, %s)", as.Expr, bs.Expr)
				case ast.OpGe:
					expr = fmt.Sprintf("df64_ge(%s, %s)", as.Expr, bs.Expr)
				}
				out := c.letScalar(KindBool, expr)
				out.FaultExpr = cmpFault
				return true, out, nil
			}
			out := c.letScalar(KindBool, fmt.Sprintf("(%s %s %s)", as.Expr, cOp, bs.Expr))
			out.FaultExpr = cmpFault
			return true, out, nil

		case ast.OpIota:
			n, err := strconv.Atoi(recv.Expr)
			if recv.Kind != KindInt || err != nil || n < 1 {
				return true, SymVal{}, fmt.Errorf("%s: length must be a positive compile-time integer constant", opName)
			}
			idxArr := &SymArray{
				Len:        n,
				ElemShape:  ScalarShape(KindInt),
				IsComputed: false,
				ArrFault:   recv.FaultExpr,
				ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
					return SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: fmt.Sprintf("(%s)", idxExpr), FaultExpr: recv.FaultExpr}, nil
				},
			}
			return true, SymVal{Kind: KindArray, Shape: ArrayShape(n, ScalarShape(KindInt)), FaultExpr: recv.FaultExpr, Arr: idxArr}, nil
		}
	}

	if recv.Kind == KindBool {
		recv = c.forceSym(recv)
		for i := range args {
			if op != ast.OpSelect && op != ast.OpIf && (IsFloatKind(args[i].Kind) || args[i].Kind == KindInt || args[i].Kind == KindBool) {
				args[i] = c.forceSym(args[i])
			}
		}
		switch op {
		case ast.OpEq, ast.OpNe:
			b := args[0]
			if b.Kind != KindBool {
				return true, SymVal{}, fmt.Errorf("%s on Bool expects Bool, got %s", opName, b.Shape.String())
			}
			cOp, _ := op.CComparisonSymbol()
			out := c.letScalar(KindBool, fmt.Sprintf("((%s) %s (%s))", recv.Expr, cOp, b.Expr))
			out.FaultExpr = c.orFaultExprs(recv.FaultExpr, b.FaultExpr)
			return true, out, nil
		case ast.OpNot:
			out := c.letScalar(KindBool, fmt.Sprintf("(!(%s))", recv.Expr))
			out.FaultExpr = recv.FaultExpr
			return true, out, nil
		case ast.OpAnd:
			if args[0].Kind != KindBool {
				return true, SymVal{}, fmt.Errorf("%s expects Bool, got %s", opName, args[0].Shape.String())
			}
			if dialect == ast.DialectScala {
				// Per-thread `a && b` lowers to `select(a, b, false)` (§3.3, §6.2), masking `b`'s fault taint when `a` is false.
				res, err := c.symSelect(recv, args[0], SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: "0"})
				return true, res, err
			}
			out := c.letScalar(KindBool, fmt.Sprintf("((%s) && (%s))", recv.Expr, args[0].Expr))
			out.FaultExpr = c.orFaultExprs(recv.FaultExpr, args[0].FaultExpr)
			return true, out, nil
		case ast.OpOr:
			if args[0].Kind != KindBool {
				return true, SymVal{}, fmt.Errorf("%s expects Bool, got %s", opName, args[0].Shape.String())
			}
			if dialect == ast.DialectScala {
				// Per-thread `a || b` lowers to `select(a, true, b)` (§3.3, §6.2), masking `b`'s fault taint when `a` is true.
				res, err := c.symSelect(recv, SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: "1"}, args[0])
				return true, res, err
			}
			out := c.letScalar(KindBool, fmt.Sprintf("((%s) || (%s))", recv.Expr, args[0].Expr))
			out.FaultExpr = c.orFaultExprs(recv.FaultExpr, args[0].FaultExpr)
			return true, out, nil
		case ast.OpSelect:
			res, err := c.symSelect(recv, args[0], args[1])
			return true, res, err
		case ast.OpIf:
			res, err := c.compileBranch(recv, args[0], args[1])
			return true, res, err
		}
	}

	if recv.Kind == KindArray {
		if recv.Arr.LenExpr != "" && op != ast.OpSize && op != ast.OpAt {
			return true, SymVal{}, fmt.Errorf("cannot apply per-thread %q to runtime-sized .lay Buffer inside a .lam ply", opName)
		}
		switch op {
		case ast.OpSize:
			lenE := strconv.Itoa(recv.Arr.Len)
			if recv.Arr.LenExpr != "" {
				lenE = recv.Arr.LenExpr
			}
			return true, SymVal{
				Kind:      KindInt,
				Shape:     ScalarShape(KindInt),
				Expr:      lenE,
				FaultExpr: c.orFaultExprs(recv.FaultExpr, recv.Arr.ArrFault),
			}, nil

		case ast.OpAt:
			idxV := c.forceSym(args[0])
			if idxV.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%s expected i32 index, got %s", opName, idxV.Shape.String())
			}
			idxBound := c.ensureScalarBound(idxV)
			var oobFault string
			var checkedIdxExpr string
			if recv.Arr.LenExpr != "" {
				oobFault = c.letFault(fmt.Sprintf("(((%s) < 0 || (%s) >= (%s)) ? LAM_FAULT_OOB : 0u)",
					idxBound.Expr, idxBound.Expr, recv.Arr.LenExpr))
				checkedIdxExpr = c.letScalar(KindInt, fmt.Sprintf("lam_clamp_at(%s, %s)", idxBound.Expr, recv.Arr.LenExpr)).Expr
			} else {
				if iv, convErr := strconv.Atoi(idxBound.Expr); convErr == nil {
					if iv < 0 || iv >= recv.Arr.Len {
						oobFault = c.letFault("LAM_FAULT_OOB")
					}
					if len(recv.Arr.LazyConstElems) == recv.Arr.Len && recv.Arr.Len > 0 {
						clamped := iv
						if clamped < 0 {
							clamped = 0
						} else if clamped >= recv.Arr.Len {
							clamped = recv.Arr.Len - 1
						}
						checkedIdxExpr = strconv.Itoa(clamped)
					} else {
						checkedIdxExpr = c.letScalar(KindInt, fmt.Sprintf("lam_clamp_at(%s, %d)", idxBound.Expr, recv.Arr.Len)).Expr
					}
				} else {
					oobFault = c.letFault(fmt.Sprintf("(((%s) < 0 || (%s) >= %d) ? LAM_FAULT_OOB : 0u)", idxBound.Expr, idxBound.Expr, recv.Arr.Len))
					checkedIdxExpr = c.letScalar(KindInt, fmt.Sprintf("lam_clamp_at(%s, %d)", idxBound.Expr, recv.Arr.Len)).Expr
				}
			}
			el, err := recv.Arr.ElemAt(c, checkedIdxExpr)
			if err != nil {
				return true, SymVal{}, err
			}
			atFault := c.orFaultExprs(recv.FaultExpr, recv.Arr.ArrFault, idxBound.FaultExpr, oobFault)
			return true, c.attachFaultToSym(el, atFault), nil

		case ast.OpRotate:
			kV := c.forceSym(args[0])
			if kV.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%s expected i32 offset, got %s", opName, kV.Shape.String())
			}
			src := recv.Arr
			n := src.Len
			rotFault := c.orFaultExprs(recv.FaultExpr, src.ArrFault, kV.FaultExpr)
			if kConst, isConst := parseConstI32Expr(kV.Expr); isConst && n > 0 {
				base := src
				totalK := ((int(kConst) % n) + n) % n
				if src.RotBase != nil && src.RotBase.Len == n && rotFault == "" {
					base = src.RotBase
					totalK = ((src.RotConst+totalK)%n + n) % n
				}
				if totalK == 0 && rotFault == "" {
					return true, SymVal{Kind: KindArray, Shape: recv.Shape, Arr: base}, nil
				}
				var rotLazyConst []SymVal
				if len(base.LazyConstElems) == n {
					rotLazyConst = make([]SymVal, n)
					for i := 0; i < n; i++ {
						rotLazyConst[i] = c.attachFaultToSym(base.LazyConstElems[(i+totalK)%n], rotFault)
					}
				}
				rot := &SymArray{
					Len:            n,
					ElemShape:      src.ElemShape,
					IsComputed:     base.IsComputed,
					ArrFault:       rotFault,
					LazyConstElems: rotLazyConst,
					LazyDynLeaves:  base.LazyDynLeaves,
					RotBase:        base,
					RotConst:       totalK,
					ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
						if iv, err := strconv.Atoi(idxExpr); err == nil && iv >= 0 && iv < n {
							if len(rotLazyConst) == n {
								return rotLazyConst[iv], nil
							}
							el, err := base.ElemAt(cc, strconv.Itoa((iv+totalK)%n))
							if err != nil {
								return SymVal{}, err
							}
							return cc.attachFaultToSym(el, rotFault), nil
						}
						rVar := cc.letPureIndex(fmt.Sprintf("euclid_mod_safe((%s) + %d, %d)", idxExpr, totalK, n))
						el, err := base.ElemAt(cc, rVar.Expr)
						if err != nil {
							return SymVal{}, err
						}
						return cc.attachFaultToSym(el, rotFault), nil
					},
				}
				return true, SymVal{Kind: KindArray, Shape: recv.Shape, FaultExpr: rotFault, Arr: rot}, nil
			}
			kBound := c.letScalar(KindInt, kV.Expr)
			rot := &SymArray{
				Len:        n,
				ElemShape:  src.ElemShape,
				IsComputed: src.IsComputed,
				ArrFault:   rotFault,
				ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
					rVar := cc.letPureIndex(fmt.Sprintf("euclid_mod_add(%s, %s, %d)", idxExpr, kBound.Expr, n))
					el, err := src.ElemAt(cc, rVar.Expr)
					if err != nil {
						return SymVal{}, err
					}
					return cc.attachFaultToSym(el, rotFault), nil
				},
			}
			return true, SymVal{Kind: KindArray, Shape: recv.Shape, FaultExpr: rotFault, Arr: rot}, nil

		case ast.OpSlice:
			startV, dropEndV := c.forceSym(args[0]), c.forceSym(args[1])
			start, err1 := strconv.Atoi(startV.Expr)
			dropEnd, err2 := strconv.Atoi(dropEndV.Expr)
			if startV.Kind != KindInt || dropEndV.Kind != KindInt || err1 != nil || err2 != nil {
				return true, SymVal{}, fmt.Errorf("%s: bounds must be compile-time integer constants", opName)
			}
			src := recv.Arr
			if start < 0 || dropEnd < 0 || start >= src.Len || dropEnd >= src.Len-start {
				return true, SymVal{}, fmt.Errorf("%s: invalid bounds start=%d drop=%d for len=%d", opName, start, dropEnd, src.Len)
			}
			newLen := src.Len - start - dropEnd
			slFault := c.orFaultExprs(recv.FaultExpr, src.ArrFault, startV.FaultExpr, dropEndV.FaultExpr)
			var slLazyConst []SymVal
			if len(src.LazyConstElems) == src.Len {
				slLazyConst = make([]SymVal, newLen)
				for i := 0; i < newLen; i++ {
					slLazyConst[i] = c.attachFaultToSym(src.LazyConstElems[start+i], slFault)
				}
			}
			sl := &SymArray{
				Len:            newLen,
				ElemShape:      src.ElemShape,
				IsComputed:     src.IsComputed,
				ArrFault:       slFault,
				LazyConstElems: slLazyConst,
				LazyDynLeaves:  src.LazyDynLeaves,
				ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
					if iv, err := strconv.Atoi(idxExpr); err == nil && iv >= 0 && iv < newLen {
						if len(slLazyConst) == newLen {
							return slLazyConst[iv], nil
						}
						el, err := src.ElemAt(cc, strconv.Itoa(iv+start))
						if err != nil {
							return SymVal{}, err
						}
						return cc.attachFaultToSym(el, slFault), nil
					}
					sIdx := fmt.Sprintf("((%s) + %d)", idxExpr, start)
					el, err := src.ElemAt(cc, sIdx)
					if err != nil {
						return SymVal{}, err
					}
					return cc.attachFaultToSym(el, slFault), nil
				},
			}
			return true, SymVal{Kind: KindArray, Shape: ArrayShape(newLen, src.ElemShape), FaultExpr: slFault, Arr: sl}, nil

		case ast.OpUpdated:
			idxV, newV := c.forceSym(args[0]), args[1]
			if idxV.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%s expected i32 index, got %s", opName, idxV.Shape.String())
			}
			if newV.Kind == KindQuot {
				return true, SymVal{}, fmt.Errorf("%s: value cannot be a block closure", opName)
			}
			uElem, ok := UnifyShapes(recv.Arr.ElemShape, newV.Shape)
			if !ok {
				return true, SymVal{}, fmt.Errorf("%s: value type %s incompatible with array element %s",
					opName, newV.Shape.String(), recv.Arr.ElemShape.String())
			}
			n := recv.Arr.Len
			outSh := ArrayShape(n, uElem)
			recvCoerced, err := c.coerceSymToShape(recv, outSh)
			if err != nil {
				return true, SymVal{}, err
			}
			src := recvCoerced.Arr
			newCoerced, err := c.coerceSymToShape(newV, uElem)
			if err != nil {
				return true, SymVal{}, err
			}
			newMat, err := c.materializeData(newCoerced)
			if err != nil {
				return true, SymVal{}, err
			}
			if idxConst, isConst := parseConstI32Expr(idxV.Expr); isConst && n > 0 {
				k := int(idxConst)
				if k < 0 || k >= n {
					oobFault := c.letFault("LAM_FAULT_OOB")
					updFault := c.orFaultExprs(recvCoerced.FaultExpr, src.ArrFault, idxV.FaultExpr, oobFault)
					oobArr := &SymArray{
						Len:        n,
						ElemShape:  uElem,
						IsComputed: src.IsComputed,
						ArrFault:   updFault,
						ElemAt: func(cc *compiler, qIdx string) (SymVal, error) {
							el, err := src.ElemAt(cc, qIdx)
							if err != nil {
								return SymVal{}, err
							}
							return cc.attachFaultToSym(el, updFault), nil
						},
					}
					return true, SymVal{Kind: KindArray, Shape: outSh, FaultExpr: updFault, Arr: oobArr}, nil
				}
				updFault := c.orFaultExprs(recvCoerced.FaultExpr, src.ArrFault, idxV.FaultExpr)
				var staticEls []SymVal
				if len(src.StaticElems) == n {
					staticEls = make([]SymVal, n)
					for i := 0; i < n; i++ {
						if i == k {
							staticEls[i] = c.attachFaultToSym(newMat, updFault)
						} else {
							staticEls[i] = c.attachFaultToSym(src.StaticElems[i], updFault)
						}
					}
				}
				upd := newComputedSymArray(n, uElem, func(cc *compiler, qIdx string) (SymVal, error) {
					if qConst, qIsConst := parseConstI32Expr(qIdx); qIsConst {
						if int(qConst) == k {
							return cc.attachFaultToSym(newMat, updFault), nil
						}
						el, err := src.ElemAt(cc, qIdx)
						if err != nil {
							return SymVal{}, err
						}
						return cc.attachFaultToSym(el, updFault), nil
					}
					qBound := cc.letPureIndex(qIdx)
					oldEl, err := src.ElemAt(cc, qBound.Expr)
					if err != nil {
						return SymVal{}, err
					}
					cond := SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: fmt.Sprintf("((%s) == %d)", qBound.Expr, k)}
					muxEl, err := cc.symMuxElem(cond, newMat, oldEl)
					if err != nil {
						return SymVal{}, err
					}
					return cc.attachFaultToSym(muxEl, updFault), nil
				})
				upd.ArrFault = updFault
				upd.StaticElems = staticEls
				if len(staticEls) == n {
					upd.IsComputed = false
				}
				return true, SymVal{Kind: KindArray, Shape: outSh, FaultExpr: updFault, Arr: upd}, nil
			}

			idxBound := c.ensureScalarBound(idxV)
			oobFault := c.letFault(fmt.Sprintf("(((%s) < 0 || (%s) >= %d) ? LAM_FAULT_OOB : 0u)", idxBound.Expr, idxBound.Expr, n))
			updFault := c.orFaultExprs(recvCoerced.FaultExpr, src.ArrFault, idxBound.FaultExpr, oobFault)
			upd := newComputedSymArray(n, uElem, func(cc *compiler, qIdx string) (SymVal, error) {
				qBound := cc.letPureIndex(qIdx)
				oldEl, err := src.ElemAt(cc, qBound.Expr)
				if err != nil {
					return SymVal{}, err
				}
				cond := SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: fmt.Sprintf("((%s) == (%s))", qBound.Expr, idxBound.Expr)}
				muxEl, err := cc.symMuxElem(cond, newMat, oldEl)
				if err != nil {
					return SymVal{}, err
				}
				return cc.attachFaultToSym(muxEl, updFault), nil
			})
			upd.ArrFault = updFault
			return true, SymVal{Kind: KindArray, Shape: outSh, FaultExpr: updFault, Arr: upd}, nil

		case ast.OpShift3D:
			unpackSymI3 := func(v SymVal, label string) (string, string, string, string, error) {
				if v.Kind == KindPair && v.Left.Kind == KindInt && v.Right.Kind == KindPair &&
					v.Right.Left.Kind == KindInt && v.Right.Right.Kind == KindInt {
					l := c.forceSym(*v.Left)
					rl := c.forceSym(*v.Right.Left)
					rr := c.forceSym(*v.Right.Right)
					fe := c.orFaultExprs(v.FaultExpr, l.FaultExpr, v.Right.FaultExpr, rl.FaultExpr, rr.FaultExpr)
					return l.Expr, rl.Expr, rr.Expr, fe, nil
				}
				return "", "", "", "", fmt.Errorf("%s: %s must be { i32. i32. i32 }, got %s", opName, label, v.Shape.String())
			}
			nxE, nyE, nzE, fDims, err := unpackSymI3(args[0], "dims")
			if err != nil {
				return true, SymVal{}, err
			}
			dxE, dyE, dzE, fDelta, err := unpackSymI3(args[1], "delta")
			if err != nil {
				return true, SymVal{}, err
			}
			src := recv.Arr
			nxC, errX := strconv.Atoi(nxE)
			nyC, errY := strconv.Atoi(nyE)
			nzC, errZ := strconv.Atoi(nzE)
			var nxSafe, nySafe, nzSafe string
			var dimFault string
			if errX == nil && errY == nil && errZ == nil {
				if nxC <= 0 || nyC <= 0 || nzC <= 0 || nxC > src.Len || nyC > src.Len/nxC || nxC*nyC*nzC != src.Len {
					dimFault = "LAM_FAULT_OOB"
					nxSafe, nySafe, nzSafe = strconv.Itoa(src.Len), "1", "1"
				} else {
					nxSafe, nySafe, nzSafe = nxE, nyE, nzE
				}
			} else {
				nxV := c.letScalar(KindInt, nxE)
				nyV := c.letScalar(KindInt, nyE)
				nzV := c.letScalar(KindInt, nzE)
				validV := c.letScalar(KindBool, fmt.Sprintf(
					"(%s > 0 && %s > 0 && %s > 0 && %s <= %d && %s <= (%d / %s) && (%s * %s) <= (%d / %s) && (%s * %s * %s) == %d)",
					nxV.Expr, nyV.Expr, nzV.Expr,
					nxV.Expr, src.Len,
					nyV.Expr, src.Len, nxV.Expr,
					nxV.Expr, nyV.Expr, src.Len, nzV.Expr,
					nxV.Expr, nyV.Expr, nzV.Expr, src.Len,
				))
				dimFault = c.letFault(fmt.Sprintf("(%s ? 0u : LAM_FAULT_OOB)", validV.Expr))
				nxSafe = c.letScalar(KindInt, fmt.Sprintf("(%s ? %s : %d)", validV.Expr, nxV.Expr, src.Len)).Expr
				nySafe = c.letScalar(KindInt, fmt.Sprintf("(%s ? %s : 1)", validV.Expr, nyV.Expr)).Expr
				nzSafe = c.letScalar(KindInt, fmt.Sprintf("(%s ? %s : 1)", validV.Expr, nzV.Expr)).Expr
			}
			dxSafe, dySafe, dzSafe := dxE, dyE, dzE
			if _, errD := strconv.Atoi(dxE); errD != nil {
				dxSafe = c.letScalar(KindInt, dxE).Expr
			}
			if _, errD := strconv.Atoi(dyE); errD != nil {
				dySafe = c.letScalar(KindInt, dyE).Expr
			}
			if _, errD := strconv.Atoi(dzE); errD != nil {
				dzSafe = c.letScalar(KindInt, dzE).Expr
			}
			shFault := c.orFaultExprs(recv.FaultExpr, src.ArrFault, fDims, fDelta, dimFault)
			sh3 := &SymArray{
				Len:        src.Len,
				ElemShape:  src.ElemShape,
				IsComputed: src.IsComputed,
				ArrFault:   shFault,
				ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
					idxVar := cc.letScalar(KindInt, idxExpr)
					izExpr := fmt.Sprintf("((%s) %% (%s))", idxVar.Expr, nzSafe)
					iyExpr := fmt.Sprintf("(((%s) / (%s)) %% (%s))", idxVar.Expr, nzSafe, nySafe)
					ixExpr := fmt.Sprintf("((%s) / ((%s) * (%s)))", idxVar.Expr, nySafe, nzSafe)

					szExpr := izExpr
					if dzSafe != "0" {
						szExpr = fmt.Sprintf("euclid_mod_add(%s, %s, %s)", izExpr, dzSafe, nzSafe)
					}
					syExpr := iyExpr
					if dySafe != "0" {
						syExpr = fmt.Sprintf("euclid_mod_add(%s, %s, %s)", iyExpr, dySafe, nySafe)
					}
					sxExpr := ixExpr
					if dxSafe != "0" {
						sxExpr = fmt.Sprintf("euclid_mod_add(%s, %s, %s)", ixExpr, dxSafe, nxSafe)
					}
					sIdx := cc.letScalar(KindInt, fmt.Sprintf("lam_clamp_at((((%s) * (%s) + (%s)) * (%s) + (%s)), %d)",
						sxExpr, nySafe, syExpr, nzSafe, szExpr, src.Len))
					el, err := src.ElemAt(cc, sIdx.Expr)
					if err != nil {
						return SymVal{}, err
					}
					return cc.attachFaultToSym(el, shFault), nil
				},
			}
			return true, SymVal{Kind: KindArray, Shape: recv.Shape, FaultExpr: shFault, Arr: sh3}, nil

		case ast.OpZip:
			bV := args[0]
			if bV.Kind != KindArray || recv.Arr.Len != bV.Arr.Len {
				return true, SymVal{}, fmt.Errorf("%s: expected two equal-length arrays", opName)
			}
			srcA, srcB := recv.Arr, bV.Arr
			faultA := c.orFaultExprs(recv.FaultExpr, srcA.ArrFault)
			faultB := c.orFaultExprs(bV.FaultExpr, srcB.ArrFault)
			combFault := c.orFaultExprs(faultA, faultB)
			pairSh := TupleShape([]Shape{srcA.ElemShape, srcB.ElemShape})
			zipArr := &SymArray{
				Len:        srcA.Len,
				ElemShape:  pairSh,
				IsComputed: srcA.IsComputed || srcB.IsComputed,
				ArrFault:   combFault,
				ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
					ea, err := srcA.ElemAt(cc, idxExpr)
					if err != nil {
						return SymVal{}, err
					}
					eb, err := srcB.ElemAt(cc, idxExpr)
					if err != nil {
						return SymVal{}, err
					}
					return symTuple([]SymVal{cc.attachFaultToSym(ea, faultA), cc.attachFaultToSym(eb, faultB)})
				},
			}
			return true, SymVal{Kind: KindArray, Shape: ArrayShape(srcA.Len, pairSh), FaultExpr: combFault, Arr: zipArr}, nil

		case ast.OpMap:
			q := args[0]
			srcArr := recv.Arr
			arrFault := c.orFaultExprs(recv.FaultExpr, srcArr.ArrFault)
			savedLCA := c.curLCABlock
			c.curLCABlock = nil
			snap := c.checkpoint()
			c.pushLexicalScope()
			c.pushHeapScope()
			probeEl, err := srcArr.ElemAt(c, "0")
			if err != nil {
				c.popHeapScope()
				c.popLexicalScope()
				c.restore(snap)
				c.curLCABlock = savedLCA
				return true, SymVal{}, err
			}
			probeOut, err := c.execBlock(q, []SymVal{c.attachFaultToSym(probeEl, arrFault)}, opName)
			c.popHeapScope()
			c.popLexicalScope()
			c.restore(snap)
			c.curLCABlock = savedLCA
			if err != nil {
				return true, SymVal{}, err
			}
			if probeOut.Kind == KindQuot {
				return true, SymVal{}, fmt.Errorf("%s: block cannot return a block closure", opName)
			}
			outElemShape := probeOut.Shape

			mapped := newComputedSymArray(srcArr.Len, outElemShape, func(cc *compiler, idxExpr string) (SymVal, error) {
				prevLCA := cc.curLCABlock
				cc.curLCABlock = nil
				defer func() { cc.curLCABlock = prevLCA }()
				el, err := srcArr.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				return cc.execBlock(q, []SymVal{cc.attachFaultToSym(el, arrFault)}, opName)
			})
			mapped.ArrFault = arrFault
			return true, SymVal{Kind: KindArray, Shape: ArrayShape(srcArr.Len, outElemShape), FaultExpr: arrFault, Arr: mapped}, nil

		case ast.OpWithMap:
			bV, q := args[0], args[1]
			if bV.Kind != KindArray || recv.Arr.Len != bV.Arr.Len {
				return true, SymVal{}, fmt.Errorf("%s: expected two equal-length arrays", opName)
			}
			srcA, srcB := recv.Arr, bV.Arr
			faultA := c.orFaultExprs(recv.FaultExpr, srcA.ArrFault)
			faultB := c.orFaultExprs(bV.FaultExpr, srcB.ArrFault)
			combFault := c.orFaultExprs(faultA, faultB)
			savedLCA := c.curLCABlock
			c.curLCABlock = nil
			snap := c.checkpoint()
			c.pushLexicalScope()
			c.pushHeapScope()
			pA, err := srcA.ElemAt(c, "0")
			if err != nil {
				c.popHeapScope()
				c.popLexicalScope()
				c.restore(snap)
				c.curLCABlock = savedLCA
				return true, SymVal{}, err
			}
			pB, err := srcB.ElemAt(c, "0")
			if err != nil {
				c.popHeapScope()
				c.popLexicalScope()
				c.restore(snap)
				c.curLCABlock = savedLCA
				return true, SymVal{}, err
			}
			probeOut, err := c.execBlock(q, []SymVal{c.attachFaultToSym(pA, faultA), c.attachFaultToSym(pB, faultB)}, opName)
			c.popHeapScope()
			c.popLexicalScope()
			c.restore(snap)
			c.curLCABlock = savedLCA
			if err != nil {
				return true, SymVal{}, err
			}
			if probeOut.Kind == KindQuot {
				return true, SymVal{}, fmt.Errorf("%s: block cannot return a block closure", opName)
			}
			outElemShape := probeOut.Shape

			zipped := newComputedSymArray(srcA.Len, outElemShape, func(cc *compiler, idxExpr string) (SymVal, error) {
				prevLCA := cc.curLCABlock
				cc.curLCABlock = nil
				defer func() { cc.curLCABlock = prevLCA }()
				ea, err := srcA.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				eb, err := srcB.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				return cc.execBlock(q, []SymVal{cc.attachFaultToSym(ea, faultA), cc.attachFaultToSym(eb, faultB)}, opName)
			})
			zipped.ArrFault = combFault
			return true, SymVal{Kind: KindArray, Shape: ArrayShape(srcA.Len, outElemShape), FaultExpr: combFault, Arr: zipped}, nil

		case ast.OpFoldLeft:
			res, err := c.compileReduce(recv, args[0], args[1])
			return true, res, err

		case ast.OpScan:
			res, err := c.compileScan(recv, args[0], args[1])
			return true, res, err
		}
	}

	if (op == ast.OpEq || op == ast.OpNe) && len(args) == 1 && (recv.Kind == KindPair || recv.Kind == KindShape) {
		res, err := c.compileStructuralEq(recv, args[0], op == ast.OpNe, opName)
		return true, res, err
	}

	return false, SymVal{}, nil
}

func (c *compiler) compileInstanceMethodCall(md ast.MethodDecl, recv SymVal, callArgs []SymVal) (SymVal, error) {
	selfVal := recv
	if selfVal.Kind != KindQuot && countSelfReadsInBody(md.Body) > 1 {
		var err error
		selfVal, err = c.materializeData(selfVal)
		if err != nil {
			return SymVal{}, err
		}
	}
	mEnv := &symEnv{
		vars:    make(map[string]SymVal, len(md.Params)),
		hasSelf: true,
		self:    selfVal,
	}
	for i, p := range md.Params {
		av := callArgs[i]
		if av.Kind != KindQuot && countVarReadsInRemaining(p, md.Body.Assigns, md.Body.Result) > 1 {
			var err error
			av, err = c.materializeData(av)
			if err != nil {
				return SymVal{}, err
			}
		}
		mEnv.vars[p] = av
	}
	return c.evalBody(md.Body, mEnv)
}

func (c *compiler) compileShapeCopy(recv SymVal, fields []string, vals []SymVal) (SymVal, error) {
	sd, ok := c.shapes[recv.Shape.ShapeName]
	if !ok {
		return SymVal{}, fmt.Errorf("compile: unknown shape %q", recv.Shape.ShapeName)
	}
	nextFields := make([]SymVal, len(sd.Slots))
	copy(nextFields, recv.Fields)
	for i, kw := range fields {
		idx := recv.Shape.SlotIndex(kw)
		if idx < 0 {
			return SymVal{}, fmt.Errorf("case class %s has no field %q in .copy(...)", sd.Name, kw)
		}
		nextFields[idx] = vals[i]
	}
	res, err := c.constructShapeSym(sd.Name, nextFields)
	if err != nil {
		return SymVal{}, err
	}
	return c.attachFaultToSym(res, recv.FaultExpr), nil
}

func (c *compiler) collectPureFloatSymLeaves(v SymVal, leaves *[]SymVal, faults *string) error {
	*faults = c.orFaultExprs(*faults, v.FaultExpr)
	switch v.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		b := c.ensureScalarBound(v)
		*faults = c.orFaultExprs(*faults, b.FaultExpr)
		*faults = c.orFaultExprs(*faults, c.floatNonFiniteFaultExpr(b))
		*leaves = append(*leaves, b)
	case KindPair:
		if err := c.collectPureFloatSymLeaves(*v.Left, leaves, faults); err != nil {
			return err
		}
		return c.collectPureFloatSymLeaves(*v.Right, leaves, faults)
	case KindShape:
		for _, f := range v.Fields {
			if err := c.collectPureFloatSymLeaves(f, leaves, faults); err != nil {
				return err
			}
		}
	case KindArray:
		*faults = c.orFaultExprs(*faults, v.Arr.ArrFault)
		for i := 0; i < v.Arr.Len; i++ {
			el, err := v.Arr.ElemAt(c, strconv.Itoa(i))
			if err != nil {
				return err
			}
			if err := c.collectPureFloatSymLeaves(el, leaves, faults); err != nil {
				return err
			}
		}
	}
	return nil
}

func (c *compiler) compileSolves(dialect ast.SyntaxDialect, xVal, tolVal, closureVal SymVal, opName string) (SymVal, error) {
	savedLCA := c.curLCABlock
	c.curLCABlock = nil
	defer func() { c.curLCABlock = savedLCA }()
	var capShapes []Shape
	for _, cv := range closureVal.QuotCapt {
		capShapes = append(capShapes, cv.Shape)
	}
	if closureVal.QuotHasSelf && closureVal.QuotSelf != nil {
		capShapes = append(capShapes, closureVal.QuotSelf.Shape)
	}
	fk, _, unifiedX, err := ValidateSolvesShape(dialect, xVal.Shape, tolVal.Shape, true, capShapes...)
	if err != nil {
		return SymVal{}, err
	}
	xCoerced, err := c.coerceSymToShape(xVal, unifiedX)
	if err != nil {
		return SymVal{}, err
	}
	xMat, err := c.materializeData(xCoerced)
	if err != nil {
		return SymVal{}, err
	}
	tolCoerced, err := c.coerceSymToShape(tolVal, ScalarShape(fk))
	if err != nil {
		return SymVal{}, err
	}
	tolBound := c.ensureScalarBound(tolCoerced)

	resSym, err := c.execBlock(closureVal, []SymVal{xMat}, opName)
	if err != nil {
		return SymVal{}, err
	}
	if err := CheckSolvesResidualShape(dialect, unifiedX, resSym.Shape); err != nil {
		return SymVal{}, err
	}
	resCoerced, err := c.coerceSymToShape(resSym, unifiedX)
	if err != nil {
		return SymVal{}, err
	}

	var xLeaves, rLeaves []SymVal
	var allFaults string
	if err := c.collectPureFloatSymLeaves(xMat, &xLeaves, &allFaults); err != nil {
		return SymVal{}, err
	}
	allFaults = c.orFaultExprs(allFaults, tolBound.FaultExpr)
	allFaults = c.orFaultExprs(allFaults, c.floatNonFiniteFaultExpr(tolBound))
	if err := c.collectPureFloatSymLeaves(resCoerced, &rLeaves, &allFaults); err != nil {
		return SymVal{}, err
	}

	zeroLit := c.specializeFloatSym(SymVal{
		Kind:     KindFloatLit,
		Shape:    ScalarShape(KindFloatLit),
		ConstF64: 0.0,
		Expr:     fmtF64Literal(0.0),
	}, fk)
	_, tolGe0, err := c.tryCompilePrimitive(tolBound, ast.OpGe, []SymVal{zeroLit})
	if err != nil {
		return SymVal{}, err
	}
	condParts := []string{fmt.Sprintf("(%s)", tolGe0.Expr)}
	for _, rl := range rLeaves {
		_, lePos, err := c.tryCompilePrimitive(rl, ast.OpLe, []SymVal{tolBound})
		if err != nil {
			return SymVal{}, err
		}
		negRl := c.emitConcreteFloatUnary(fk, ast.OpNeg, rl)
		_, leNeg, err := c.tryCompilePrimitive(negRl, ast.OpLe, []SymVal{tolBound})
		if err != nil {
			return SymVal{}, err
		}
		condParts = append(condParts, fmt.Sprintf("(%s)", lePos.Expr), fmt.Sprintf("(%s)", leNeg.Expr))
	}
	noConvFault := c.letFault(fmt.Sprintf("((%s) ? 0u : LAM_FAULT_NOCONVERGE)", strings.Join(condParts, " && ")))
	mergedFault := c.orFaultExprs(allFaults, noConvFault)
	return c.attachFaultToAllLeaves(xMat, mergedFault), nil
}

func (c *compiler) attachFaultToAllLeaves(v SymVal, fault string) SymVal {
	if fault == "" {
		return v
	}
	v.FaultExpr = c.orFaultExprs(v.FaultExpr, fault)
	switch v.Kind {
	case KindPair:
		l := c.attachFaultToAllLeaves(*v.Left, fault)
		r := c.attachFaultToAllLeaves(*v.Right, fault)
		v.Left = &l
		v.Right = &r
	case KindShape:
		flds := make([]SymVal, len(v.Fields))
		for i, f := range v.Fields {
			flds[i] = c.attachFaultToAllLeaves(f, fault)
		}
		v.Fields = flds
	case KindArray:
		src := v.Arr
		comb := c.orFaultExprs(src.ArrFault, fault)
		wrapped := &SymArray{
			Len:        src.Len,
			LenExpr:    src.LenExpr,
			ElemShape:  src.ElemShape,
			IsComputed: src.IsComputed,
			ArrFault:   comb,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				el, err := src.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				return cc.attachFaultToAllLeaves(el, comb), nil
			},
		}
		v.Arr = wrapped
	}
	return v
}

func (c *compiler) compileStructuralEq(lhs, rhs SymVal, isNe bool, opName string) (SymVal, error) {
	u, ok := UnifyShapes(lhs.Shape, rhs.Shape)
	if !ok {
		return SymVal{}, fmt.Errorf("%s: incompatible types %s and %s", opName, lhs.Shape.String(), rhs.Shape.String())
	}
	u = DefaultConcreteShape(u)
	lc, err := c.coerceSymToShape(lhs, u)
	if err != nil {
		return SymVal{}, err
	}
	rc, err := c.coerceSymToShape(rhs, u)
	if err != nil {
		return SymVal{}, err
	}
	var eqRec func(x, y SymVal) (SymVal, error)
	eqRec = func(x, y SymVal) (SymVal, error) {
		x = c.forceSym(x)
		y = c.forceSym(y)
		switch x.Kind {
		case KindInt, KindBool, KindFloat, KindFloat64:
			_, res, err := c.tryCompilePrimitive(x, ast.OpEq, []SymVal{y})
			return res, err
		case KindPair:
			lEq, err := eqRec(*x.Left, *y.Left)
			if err != nil {
				return SymVal{}, err
			}
			rEq, err := eqRec(*x.Right, *y.Right)
			if err != nil {
				return SymVal{}, err
			}
			out := c.letScalar(KindBool, fmt.Sprintf("((%s) && (%s))", lEq.Expr, rEq.Expr))
			out.FaultExpr = c.orFaultExprs(c.orFaultExprs(x.FaultExpr, y.FaultExpr), c.orFaultExprs(lEq.FaultExpr, rEq.FaultExpr))
			return out, nil
		case KindShape:
			cur := SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: "1", FaultExpr: c.orFaultExprs(x.FaultExpr, y.FaultExpr)}
			for i := range x.Fields {
				fEq, err := eqRec(x.Fields[i], y.Fields[i])
				if err != nil {
					return SymVal{}, err
				}
				if i == 0 {
					cur.Expr = fEq.Expr
					cur.FaultExpr = c.orFaultExprs(cur.FaultExpr, fEq.FaultExpr)
				} else {
					next := c.letScalar(KindBool, fmt.Sprintf("((%s) && (%s))", cur.Expr, fEq.Expr))
					next.FaultExpr = c.orFaultExprs(cur.FaultExpr, fEq.FaultExpr)
					cur = next
				}
			}
			return cur, nil
		default:
			return SymVal{}, fmt.Errorf("%s is not supported on %s", opName, x.Shape.String())
		}
	}
	eqSym, err := eqRec(lc, rc)
	if err != nil {
		return SymVal{}, err
	}
	if isNe {
		_, neSym, err := c.tryCompilePrimitive(eqSym, ast.OpNot, nil)
		return neSym, err
	}
	return eqSym, nil
}

func (c *compiler) floatNonFiniteFaultExpr(v SymVal) string {
	switch v.Kind {
	case KindFloat:
		if isFiniteFloatLiteralExpr(v.Expr) {
			return ""
		}
		if c.target == TargetC {
			return c.letFault(fmt.Sprintf("(!isfinite(%s) ? LAM_FAULT_NONFINITE : 0u)", v.Expr))
		}
		return c.letFault(fmt.Sprintf("(!lam_isfinite_f32(%s) ? LAM_FAULT_NONFINITE : 0u)", v.Expr))
	case KindFloat64:
		if isFiniteFloatLiteralExpr(v.Expr) || strings.HasPrefix(v.Expr, "df64_make(") {
			return ""
		}
		if c.target == TargetC {
			return c.letFault(fmt.Sprintf("(!isfinite(%s) ? LAM_FAULT_NONFINITE : 0u)", v.Expr))
		}
		c.usesDF64 = true
		return c.letFault(fmt.Sprintf("(!df64_isfinite(%s) ? LAM_FAULT_NONFINITE : 0u)", v.Expr))
	}
	return ""
}

func shapeHasFloatLit(s Shape) bool {
	switch s.Kind {
	case KindFloatLit:
		return true
	case KindPair:
		return shapeHasFloatLit(*s.Left) || shapeHasFloatLit(*s.Right)
	case KindShape:
		for _, sl := range s.SlotShapes {
			if shapeHasFloatLit(sl) {
				return true
			}
		}
	case KindArray:
		return s.Elem != nil && shapeHasFloatLit(*s.Elem)
	}
	return false
}

func promoteFloatLitsToF64Shape(s Shape) Shape {
	switch s.Kind {
	case KindFloatLit:
		return ScalarShape(KindFloat64)
	case KindPair:
		out := PairShape(promoteFloatLitsToF64Shape(*s.Left), promoteFloatLitsToF64Shape(*s.Right))
		out.TupleArity = s.TupleArity
		return out
	case KindShape:
		slots := make([]Shape, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			slots[i] = promoteFloatLitsToF64Shape(sl)
		}
		prec := s.ShapePrec
		if prec == "poly" {
			prec = "f64"
		}
		return NominalShapeWithPrec(s.ShapeName, prec, s.TypeArgs, s.SlotNames, slots)
	case KindArray:
		if s.ArrayLen > 0 {
			return ArrayShape(s.ArrayLen, promoteFloatLitsToF64Shape(*s.Elem))
		}
		return SymbolicArrayShape(s.DimSym, promoteFloatLitsToF64Shape(*s.Elem))
	default:
		return s
	}
}

func (c *compiler) wrapPhi64Sym(v SymVal, polyShape Shape) SymVal {
	if polyShape.Kind == KindFloatLit && v.Kind == KindFloat64 {
		return c.makePolyPhi64(v)
	}
	switch polyShape.Kind {
	case KindPair:
		l := c.wrapPhi64Sym(*v.Left, *polyShape.Left)
		r := c.wrapPhi64Sym(*v.Right, *polyShape.Right)
		return SymVal{Kind: KindPair, Shape: polyShape, FaultExpr: v.FaultExpr, Left: &l, Right: &r}
	case KindShape:
		fields := make([]SymVal, len(v.Fields))
		for i := range v.Fields {
			fields[i] = c.wrapPhi64Sym(v.Fields[i], polyShape.SlotShapes[i])
		}
		return SymVal{Kind: KindShape, Shape: polyShape, FaultExpr: v.FaultExpr, Fields: fields}
	case KindArray:
		src := v.Arr
		elPoly := *polyShape.Elem
		wrapped := &SymArray{
			Len:        src.Len,
			ElemShape:  elPoly,
			IsComputed: false,
			ArrFault:   src.ArrFault,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				el, err := src.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				return cc.wrapPhi64Sym(el, elPoly), nil
			},
		}
		return SymVal{Kind: KindArray, Shape: polyShape, FaultExpr: v.FaultExpr, Arr: wrapped}
	}
	return v
}

func (c *compiler) compileBranch(cond, tQ, fQ SymVal) (SymVal, error) {
	ifName := ast.OpIf.Format(corpusDialect(c.corpus))
	if tQ.Kind != KindQuot || fQ.Kind != KindQuot || len(tQ.QuotParams) != 0 || len(fQ.QuotParams) != 0 {
		return SymVal{}, fmt.Errorf("compile %s: expects two 0-parameter blocks", ifName)
	}
	cond = c.forceSym(cond)

	var thenLCA, elseLCA *lcaBlockNode
	parentLCA := c.curLCABlock
	if parentLCA != nil && parentLCA.nextChild+1 < len(parentLCA.children) {
		thenLCA = parentLCA.children[parentLCA.nextChild]
		elseLCA = parentLCA.children[parentLCA.nextChild+1]
		parentLCA.nextChild += 2
	}

	savedLines := c.lines
	c.lines = nil
	c.indent++
	tScope := c.pushLexicalScopeID()
	c.pushHeapScope()
	c.curLCABlock = thenLCA
	if thenLCA != nil {
		for _, lf := range thenLCA.forceLeaves {
			lf.force(c)
		}
	}
	tVal, err := c.execBlock(tQ, nil, ifName)
	c.curLCABlock = parentLCA
	if err != nil {
		c.popHeapScope()
		c.suspendLexicalScope(tScope)
		c.indent--
		c.lines = savedLines
		return SymVal{}, err
	}
	// The arm's result may be backed by its heap buffers, and the phi
	// assignments below read it, so the frees go after those assignments.
	tHeap := c.popHeapScope()
	c.suspendLexicalScope(tScope)
	tLines := c.lines

	c.lines = nil
	fScope := c.pushLexicalScopeID()
	c.pushHeapScope()
	c.curLCABlock = elseLCA
	if elseLCA != nil {
		for _, lf := range elseLCA.forceLeaves {
			lf.force(c)
		}
	}
	fVal, err := c.execBlock(fQ, nil, ifName)
	c.curLCABlock = parentLCA
	if err != nil {
		c.popHeapScope()
		c.suspendLexicalScope(fScope)
		c.indent--
		c.lines = savedLines
		return SymVal{}, err
	}
	fHeap := c.popHeapScope()
	c.suspendLexicalScope(fScope)
	fLines := c.lines
	c.indent--
	c.lines = savedLines

	canStreamLazyArray := c.target == TargetMetal && len(tLines) == 0 && len(fLines) == 0 && len(tHeap) == 0 && len(fHeap) == 0
	return c.mergeEvaluatedBranchWithScopes(cond, tVal, tLines, tHeap, tScope, fVal, fLines, fHeap, fScope, canStreamLazyArray)
}

func (c *compiler) mergeEvaluatedBranch(
	cond SymVal,
	tVal SymVal, tLines []string, tHeap []string,
	fVal SymVal, fLines []string, fHeap []string,
	canStreamLazyArray bool,
) (SymVal, error) {
	return c.mergeEvaluatedBranchWithScopes(cond, tVal, tLines, tHeap, 0, fVal, fLines, fHeap, 0, canStreamLazyArray)
}

func (c *compiler) mergeEvaluatedBranchWithScopes(
	cond SymVal,
	tVal SymVal, tLines []string, tHeap []string, tScope int,
	fVal SymVal, fLines []string, fHeap []string, fScope int,
	canStreamLazyArray bool,
) (SymVal, error) {
	cond = c.forceSym(cond)
	enterArmScope := func(sc int) {
		if sc > 0 {
			c.resumeLexicalScope(sc)
		} else {
			c.pushLexicalScope()
		}
	}
	exitArmScope := func(sc int) {
		if sc > 0 {
			c.suspendLexicalScope(sc)
		} else {
			c.popLexicalScope()
		}
	}
	dialect := corpusDialect(c.corpus)
	ifName := ast.OpIf.Format(dialect)
	var condBound SymVal
	var tAssigns, fAssigns []string
	usedLazyStream := false
	var mergeSym func(tv, fv SymVal, allowPromote bool) (SymVal, error)
	mergeSym = func(tv, fv SymVal, allowPromote bool) (SymVal, error) {
		if tv.Kind == KindQuot || fv.Kind == KindQuot {
			return SymVal{}, fmt.Errorf("%s: block closure cannot cross branch boundary", ifName)
		}
		if allowPromote && (IsFloatKind(tv.Kind) || tv.Kind == KindInt) && (IsFloatKind(fv.Kind) || fv.Kind == KindInt) &&
			(tv.Kind == KindInt || fv.Kind == KindInt) && tv.Kind != fv.Kind {
			_, fk, _, _, err := resolveBinaryNumericKind(dialect, tv.Kind, fv.Kind, ast.OpIf)
			if err != nil {
				return SymVal{}, err
			}
			if fk == KindFloatLit {
				if tv.Kind == KindInt {
					curOuter := c.lines
					c.lines = tLines
					c.indent++
					enterArmScope(tScope)
					tv = c.promoteIntToFloatLit(tv)
					exitArmScope(tScope)
					c.indent--
					tLines = c.lines
					c.lines = curOuter
				}
				if fv.Kind == KindInt {
					curOuter := c.lines
					c.lines = fLines
					c.indent++
					enterArmScope(fScope)
					fv = c.promoteIntToFloatLit(fv)
					exitArmScope(fScope)
					c.indent--
					fLines = c.lines
					c.lines = curOuter
				}
			} else {
				curOuter := c.lines
				c.lines = tLines
				c.indent++
				c.pushPolyScope()
				enterArmScope(tScope)
				ts := c.specializeFloatSym(tv, fk)
				exitArmScope(tScope)
				c.popPolyScope()
				c.indent--
				tLines = c.lines

				c.lines = fLines
				c.indent++
				c.pushPolyScope()
				enterArmScope(fScope)
				fs := c.specializeFloatSym(fv, fk)
				exitArmScope(fScope)
				c.popPolyScope()
				c.indent--
				fLines = c.lines
				c.lines = curOuter
				pv := c.fresh("phi")
				c.emit("%s %s;", c.cType(fk), pv)
				tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pv, ts.Expr))
				fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pv, fs.Expr))
				var pf string
				if cond.FaultExpr != "" || ts.FaultExpr != "" || fs.FaultExpr != "" {
					pf = c.fresh("phif")
					c.emit("%s %s;", c.faultUintType(), pf)
					tf := ts.FaultExpr
					if tf == "" {
						tf = "0u"
					}
					ff := fs.FaultExpr
					if ff == "" {
						ff = "0u"
					}
					if cond.FaultExpr != "" {
						tf = fmt.Sprintf("((%s) | (%s))", cond.FaultExpr, tf)
						ff = fmt.Sprintf("((%s) | (%s))", cond.FaultExpr, ff)
					}
					tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pf, tf))
					fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pf, ff))
				}
				return SymVal{Kind: fk, Shape: ScalarShape(fk), Expr: pv, FaultExpr: pf}, nil
			}
		}
		uShape, ok := UnifyShapes(tv.Shape, fv.Shape)
		if !ok {
			return SymVal{}, fmt.Errorf("%s: arm return type mismatch %s vs %s", ifName, tv.Shape.String(), fv.Shape.String())
		}
		curOuter := c.lines
		var err error
		c.lines = tLines
		c.indent++
		c.pushPolyScope()
		enterArmScope(tScope)
		tv, err = c.coerceSymToShape(tv, uShape)
		exitArmScope(tScope)
		c.popPolyScope()
		c.indent--
		tLines = c.lines
		if err != nil {
			c.lines = curOuter
			return SymVal{}, err
		}
		c.lines = fLines
		c.indent++
		c.pushPolyScope()
		enterArmScope(fScope)
		fv, err = c.coerceSymToShape(fv, uShape)
		exitArmScope(fScope)
		c.popPolyScope()
		c.indent--
		fLines = c.lines
		c.lines = curOuter
		if err != nil {
			return SymVal{}, err
		}

		switch tv.Kind {
		case KindZeroCot:
			var pf string
			if cond.FaultExpr != "" || tv.FaultExpr != "" || fv.FaultExpr != "" {
				pf = c.fresh("phif")
				c.emit("%s %s;", c.faultUintType(), pf)
				tf := tv.FaultExpr
				if tf == "" {
					tf = "0u"
				}
				ff := fv.FaultExpr
				if ff == "" {
					ff = "0u"
				}
				if cond.FaultExpr != "" {
					tf = fmt.Sprintf("((%s) | (%s))", cond.FaultExpr, tf)
					ff = fmt.Sprintf("((%s) | (%s))", cond.FaultExpr, ff)
				}
				tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pf, tf))
				fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pf, ff))
			}
			return SymVal{Kind: KindZeroCot, Shape: tv.Shape, FaultExpr: pf}, nil
		case KindFloatLit:
			if len(tLines) == 0 && len(fLines) == 0 && len(tHeap) == 0 && len(fHeap) == 0 && len(tAssigns) == 0 && len(fAssigns) == 0 {
				if condBound.Expr == "" {
					cbExpr := c.letScalar(KindBool, cond.Expr).Expr
					var cbFault string
					if cond.FaultExpr != "" {
						cbFault = c.letFault(cond.FaultExpr)
					}
					condBound = SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: cbExpr, FaultExpr: cbFault}
				}
				return c.makePolyBranch(condBound.Expr, condBound.FaultExpr, tv, fv), nil
			}
			c.lines = tLines
			c.indent++
			c.pushPolyScope()
			enterArmScope(tScope)
			ts64 := c.specializeFloatSym(tv, KindFloat64)
			exitArmScope(tScope)
			c.popPolyScope()
			c.indent--
			tLines = c.lines

			c.lines = fLines
			c.indent++
			c.pushPolyScope()
			enterArmScope(fScope)
			fs64 := c.specializeFloatSym(fv, KindFloat64)
			exitArmScope(fScope)
			c.popPolyScope()
			c.indent--
			fLines = c.lines
			c.lines = curOuter

			pv := c.fresh("phi")
			c.emit("%s %s;", c.cType(KindFloat64), pv)
			tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pv, ts64.Expr))
			fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pv, fs64.Expr))
			var pf string
			if cond.FaultExpr != "" || ts64.FaultExpr != "" || fs64.FaultExpr != "" {
				pf = c.fresh("phif")
				c.emit("%s %s;", c.faultUintType(), pf)
				tf := ts64.FaultExpr
				if tf == "" {
					tf = "0u"
				}
				ff := fs64.FaultExpr
				if ff == "" {
					ff = "0u"
				}
				if cond.FaultExpr != "" {
					tf = fmt.Sprintf("((%s) | (%s))", cond.FaultExpr, tf)
					ff = fmt.Sprintf("((%s) | (%s))", cond.FaultExpr, ff)
				}
				tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pf, tf))
				fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pf, ff))
			}
			return c.makePolyPhi64(SymVal{Kind: KindFloat64, Shape: ScalarShape(KindFloat64), Expr: pv, FaultExpr: pf}), nil
		case KindArray:
			if tv.Arr == fv.Arr && cond.FaultExpr == "" && tv.FaultExpr == fv.FaultExpr {
				return tv, nil
			}
			storeShape := tv.Shape
			if shapeHasFloatLit(storeShape) {
				storeShape = promoteFloatLitsToF64Shape(storeShape)
			}
			stride := c.flatSlots(*storeShape.Elem)
			fStride := countFaultSlots(*storeShape.Elem)
			if stride == 0 {
				return c.attachFaultToSym(tv, cond.FaultExpr), nil
			}
			arrLen := tv.Arr.Len
			if arrLen <= 0 {
				arrLen = storeShape.ArrayLen
			}
			totalWords := arrLen * stride
			useLazyStream := canStreamLazyArray && (arrLen <= 0 || totalWords > maxMetalMatArrayWords || c.metalScratchWords+totalWords > maxMetalTotalScratchWords)
			if useLazyStream {
				if condBound.Expr == "" {
					cbExpr := c.letScalar(KindBool, cond.Expr).Expr
					var cbFault string
					if cond.FaultExpr != "" {
						cbFault = c.letFault(cond.FaultExpr)
					}
					condBound = SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: cbExpr, FaultExpr: cbFault}
				}
				usedLazyStream = true
				tArr, fArr := tv.Arr, fv.Arr
				tArrFault := c.orFaultExprs(tv.FaultExpr, tArr.ArrFault)
				fArrFault := c.orFaultExprs(fv.FaultExpr, fArr.ArrFault)
				cb := condBound
				lazyArr := newComputedSymArray(arrLen, tArr.ElemShape, func(cc *compiler, idxExpr string) (SymVal, error) {
					savedL := cc.lines
					cc.lines = nil
					cc.indent++
					cc.pushLexicalScope()
					cc.pushHeapScope()
					te, err := tArr.ElemAt(cc, idxExpr)
					if err != nil {
						cc.popHeapScope()
						cc.popLexicalScope()
						cc.indent--
						cc.lines = savedL
						return SymVal{}, err
					}
					te = cc.attachFaultToSym(te, tArrFault)
					th := cc.popHeapScope()
					cc.popLexicalScope()
					tl := cc.lines

					cc.lines = nil
					cc.pushLexicalScope()
					cc.pushHeapScope()
					fe, err := fArr.ElemAt(cc, idxExpr)
					if err != nil {
						cc.popHeapScope()
						cc.popLexicalScope()
						cc.indent--
						cc.lines = savedL
						return SymVal{}, err
					}
					fe = cc.attachFaultToSym(fe, fArrFault)
					fh := cc.popHeapScope()
					cc.popLexicalScope()
					fl := cc.lines
					cc.indent--
					cc.lines = savedL
					return cc.mergeEvaluatedBranch(cb, te, tl, th, fe, fl, fh, true)
				})
				if arrLen <= 0 && tArr.LenExpr != "" {
					lazyArr.LenExpr = tArr.LenExpr
				}
				lazyArr.ArrFault = cb.FaultExpr
				return SymVal{Kind: KindArray, Shape: tv.Shape, FaultExpr: cb.FaultExpr, Arr: lazyArr}, nil
			}
			if arrLen <= 0 {
				return SymVal{}, fmt.Errorf("compile: cannot materialize runtime-sized array (%s) across if/else branch into fixed local scratch", tv.Shape.String())
			}
			buf, err := c.allocLocalScratch("phiarr", c.bufElemType(), totalWords, ifName)
			if err != nil {
				return SymVal{}, err
			}
			fill := func(v SymVal, fBuf string, armScope int) ([]string, bool, error) {
				saved, savedIndent := c.lines, c.indent
				c.lines, c.indent = nil, 0
				enterArmScope(armScope)
				c.pushHeapScope()
				vc := v
				var cErr error
				if !vc.Shape.Equal(storeShape) {
					vc, cErr = c.coerceSymToShape(vc, storeShape)
				}
				var af bool
				if cErr == nil {
					af, cErr = c.writeToLocalBuf(buf, fBuf, "0", "0", c.attachFaultToSym(vc, cond.FaultExpr))
				}
				c.popAndEmitHeapScope()
				exitArmScope(armScope)
				lines := c.lines
				c.lines, c.indent = saved, savedIndent
				return lines, af, cErr
			}
			snap := c.checkpoint()
			tl, afT, err := fill(tv, "", tScope)
			if err != nil {
				return SymVal{}, err
			}
			fl, afF, err := fill(fv, "", fScope)
			if err != nil {
				return SymVal{}, err
			}
			var fBuf string
			if (afT || afF) && fStride > 0 {
				c.restore(snap)
				fBuf, err = c.allocLocalScratch("phiarrf", c.faultScratchElemType(), arrLen*fStride, ifName)
				if err != nil {
					return SymVal{}, err
				}
				tl, _, err = fill(tv, fBuf, tScope)
				if err != nil {
					return SymVal{}, err
				}
				fl, _, err = fill(fv, fBuf, fScope)
				if err != nil {
					return SymVal{}, err
				}
			}
			tAssigns = append(tAssigns, tl...)
			fAssigns = append(fAssigns, fl...)
			loaded := c.readFromLocalBuf(buf, fBuf, "0", "0", storeShape)
			if !storeShape.Equal(tv.Shape) {
				return c.wrapPhi64Sym(loaded, tv.Shape), nil
			}
			return loaded, nil
		case KindPair:
			l, err := mergeSym(*tv.Left, *fv.Left, false)
			if err != nil {
				return SymVal{}, err
			}
			r, err := mergeSym(*tv.Right, *fv.Right, false)
			if err != nil {
				return SymVal{}, err
			}
			sh := PairShape(l.Shape, r.Shape)
			sh.TupleArity = tv.Shape.TupleArity
			if sh.TupleArity == 0 {
				sh.TupleArity = fv.Shape.TupleArity
			}
			return SymVal{Kind: KindPair, Shape: sh, Left: &l, Right: &r}, nil
		case KindShape:
			fields := make([]SymVal, len(tv.Fields))
			for i := range tv.Fields {
				mf, err := mergeSym(tv.Fields[i], fv.Fields[i], false)
				if err != nil {
					return SymVal{}, err
				}
				fields[i] = mf
			}
			return SymVal{Kind: KindShape, Shape: tv.Shape, Fields: fields}, nil
		default:
			if tv.Lazy != nil && tv.Lazy == fv.Lazy && tv.FaultExpr == fv.FaultExpr {
				return c.attachFaultToSym(tv, cond.FaultExpr), nil
			}
			if tv.Lazy != nil {
				curOuter := c.lines
				c.lines = tLines
				c.indent++
				enterArmScope(tScope)
				tv = c.forceSym(tv)
				exitArmScope(tScope)
				c.indent--
				tLines = c.lines
				c.lines = curOuter
			}
			if fv.Lazy != nil {
				curOuter := c.lines
				c.lines = fLines
				c.indent++
				enterArmScope(fScope)
				fv = c.forceSym(fv)
				exitArmScope(fScope)
				c.indent--
				fLines = c.lines
				c.lines = curOuter
			}
			if tv.Kind == fv.Kind && tv.Expr == fv.Expr && cond.FaultExpr == "" && tv.FaultExpr == fv.FaultExpr {
				return tv, nil
			}
			pv := c.fresh("phi")
			c.emit("%s %s;", c.cType(tv.Kind), pv)
			tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pv, tv.Expr))
			fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pv, fv.Expr))
			var pf string
			if cond.FaultExpr != "" || tv.FaultExpr != "" || fv.FaultExpr != "" {
				pf = c.fresh("phif")
				c.emit("%s %s;", c.faultUintType(), pf)
				tf := tv.FaultExpr
				if tf == "" {
					tf = "0u"
				}
				ff := fv.FaultExpr
				if ff == "" {
					ff = "0u"
				}
				if cond.FaultExpr != "" {
					tf = fmt.Sprintf("((%s) | (%s))", cond.FaultExpr, tf)
					ff = fmt.Sprintf("((%s) | (%s))", cond.FaultExpr, ff)
				}
				tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pf, tf))
				fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pf, ff))
			}
			return SymVal{Kind: tv.Kind, Shape: tv.Shape, Expr: pv, FaultExpr: pf}, nil
		}
	}

	out, err := mergeSym(tVal, fVal, true)
	if err != nil {
		return SymVal{}, err
	}
	if usedLazyStream && len(tLines) == 0 && len(fLines) == 0 && len(tAssigns) == 0 && len(fAssigns) == 0 && len(tHeap) == 0 && len(fHeap) == 0 {
		return out, nil
	}
	condExpr := cond.Expr
	if condBound.Expr != "" {
		condExpr = condBound.Expr
	}
	if len(tLines) > 0 || len(fLines) > 0 || len(tAssigns) > 0 || len(fAssigns) > 0 || len(tHeap) > 0 || len(fHeap) > 0 {
		c.emit("if (%s) {", condExpr)
		c.lines = append(c.lines, tLines...)
		c.indent++
		for _, asgn := range tAssigns {
			c.emit("%s", asgn)
		}
		for i := len(tHeap) - 1; i >= 0; i-- {
			c.emit("free(%s);", tHeap[i])
		}
		c.indent--
		c.emit("} else {")
		c.lines = append(c.lines, fLines...)
		c.indent++
		for _, asgn := range fAssigns {
			c.emit("%s", asgn)
		}
		for i := len(fHeap) - 1; i >= 0; i-- {
			c.emit("free(%s);", fHeap[i])
		}
		c.indent--
		c.emit("}")
	}
	return out, nil
}

func (c *compiler) inferFoldAccShape(arrV, acc, op SymVal, caller string) (Shape, error) {
	savedLCA := c.curLCABlock
	c.curLCABlock = nil
	defer func() { c.curLCABlock = savedLCA }()
	accShape := acc.Shape
	if shapeHasFloatLit(accShape) && arrV.Arr.Len > 0 {
		snap := c.checkpoint()
		c.pushHeapScope()
		probeEl, err := arrV.Arr.ElemAt(c, "0")
		if err != nil {
			c.popHeapScope()
			c.restore(snap)
			return Shape{}, err
		}
		probeNext, err := c.execBlock(op, []SymVal{acc, probeEl}, caller)
		c.popHeapScope()
		c.restore(snap)
		if err != nil {
			return Shape{}, err
		}
		u, ok := UnifyShapes(accShape, probeNext.Shape)
		if !ok {
			return Shape{}, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
				caller, accShape.String(), probeNext.Shape.String())
		}
		accShape = u
	}
	return DefaultConcreteShape(accShape), nil
}

func (c *compiler) compileReduce(arrV, acc, op SymVal) (SymVal, error) {
	savedLCA := c.curLCABlock
	c.curLCABlock = nil
	defer func() { c.curLCABlock = savedLCA }()
	foldName := ast.OpFoldLeft.Format(corpusDialect(c.corpus))
	if arrV.Kind != KindArray || acc.Kind == KindQuot {
		return SymVal{}, fmt.Errorf("%s: invalid operands", foldName)
	}
	accShape, err := c.inferFoldAccShape(arrV, acc, op, foldName)
	if err != nil {
		return SymVal{}, err
	}
	acc, err = c.coerceSymToShape(acc, accShape)
	if err != nil {
		return SymVal{}, err
	}
	arrFault := c.orFaultExprs(arrV.FaultExpr, arrV.Arr.ArrFault)

	if shapeHasArray(accShape) {
		stride := c.flatSlots(accShape)
		fStride := countFaultSlots(accShape)
		if stride == 0 {
			return c.attachFaultToSym(acc, arrFault), nil
		}
		snap := c.checkpoint()
		emitArrReduce := func(useFault bool) (SymVal, bool, error) {
			accBuf, err := c.allocLocalScratch("accbuf", c.bufElemType(), stride, foldName)
			if err != nil {
				return SymVal{}, false, err
			}
			var accFBuf string
			if useFault && fStride > 0 {
				accFBuf, err = c.allocLocalScratch("accbuff", c.faultScratchElemType(), fStride, foldName)
				if err != nil {
					return SymVal{}, false, err
				}
			}
			afInit, err := c.writeToLocalBuf(accBuf, accFBuf, "0", "0", acc)
			if err != nil {
				return SymVal{}, false, err
			}
			loopIdx := c.fresh("ri")
			c.emit("for (int %s = 0; %s < %d; %s++) {", loopIdx, loopIdx, arrV.Arr.Len, loopIdx)
			c.indent++
			c.pushHeapScope()
			accSym := c.readFromLocalBuf(accBuf, accFBuf, "0", "0", accShape)
			el, err := arrV.Arr.ElemAt(c, loopIdx)
			if err != nil {
				c.popAndEmitHeapScope()
				c.indent--
				return SymVal{}, false, err
			}
			el = c.attachFaultToSym(el, arrFault)
			nextVal, err := c.execBlock(op, []SymVal{accSym, el}, foldName)
			if err != nil {
				c.popAndEmitHeapScope()
				c.indent--
				return SymVal{}, false, err
			}
			u, ok := UnifyShapes(accShape, nextVal.Shape)
			if !ok || !u.Equal(accShape) {
				c.popAndEmitHeapScope()
				c.indent--
				return SymVal{}, false, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
					foldName, accShape.String(), nextVal.Shape.String())
			}
			nextVal, err = c.coerceSymToShape(nextVal, accShape)
			if err != nil {
				c.popAndEmitHeapScope()
				c.indent--
				return SymVal{}, false, err
			}
			nextBuf, err := c.allocLocalScratch("accnext", c.bufElemType(), stride, foldName)
			if err != nil {
				c.popAndEmitHeapScope()
				c.indent--
				return SymVal{}, false, err
			}
			var nextFBuf string
			if useFault && fStride > 0 {
				nextFBuf, err = c.allocLocalScratch("accnextf", c.faultScratchElemType(), fStride, foldName)
				if err != nil {
					c.popAndEmitHeapScope()
					c.indent--
					return SymVal{}, false, err
				}
			}
			afStep, err := c.writeToLocalBuf(nextBuf, nextFBuf, "0", "0", nextVal)
			if err != nil {
				c.popAndEmitHeapScope()
				c.indent--
				return SymVal{}, false, err
			}
			cpIdx := c.fresh("ci")
			c.emit("for (int %s = 0; %s < %d; %s++) { %s[%s] = %s[%s]; }",
				cpIdx, cpIdx, stride, cpIdx, accBuf, cpIdx, nextBuf, cpIdx)
			if useFault && fStride > 0 {
				fcpIdx := c.fresh("fci")
				c.emit("for (int %s = 0; %s < %d; %s++) { %s[%s] = %s[%s]; }",
					fcpIdx, fcpIdx, fStride, fcpIdx, accFBuf, fcpIdx, nextFBuf, fcpIdx)
			}
			c.popAndEmitHeapScope()
			c.indent--
			c.emit("}")
			outSym := c.readFromLocalBuf(accBuf, accFBuf, "0", "0", accShape)
			return c.attachFaultToSym(outSym, arrFault), afInit || afStep, nil
		}
		initHasFault := arrFault != "" || symHasAnyFault(acc)
		outSym, sawFault, err := emitArrReduce(initHasFault)
		if err != nil {
			return SymVal{}, err
		}
		if !initHasFault && sawFault && fStride > 0 {
			c.restore(snap)
			outSym, _, err = emitArrReduce(true)
			if err != nil {
				return SymVal{}, err
			}
		}
		return outSym, nil
	}

	var initLeaves []SymVal
	c.flattenScalars(acc, &initLeaves)
	if len(initLeaves) == 0 {
		return c.attachFaultToSym(acc, arrFault), nil
	}
	snap := c.checkpoint()

	emitScalarReduce := func(useFault bool) (SymVal, bool, error) {
		accVars := make([]string, len(initLeaves))
		var accFaultVars []string
		if useFault {
			accFaultVars = make([]string, len(initLeaves))
		}
		accKinds := make([]Kind, len(initLeaves))
		for i, lf := range initLeaves {
			av := c.fresh("acc")
			c.emit("%s %s = %s;", c.cType(lf.Kind), av, lf.Expr)
			accVars[i] = av
			accKinds[i] = lf.Kind
			if useFault {
				fv := c.fresh("accf")
				initF := lf.FaultExpr
				if initF == "" {
					initF = "0u"
				}
				c.emit("%s %s = %s;", c.faultUintType(), fv, initF)
				accFaultVars[i] = fv
			}
		}
		idx0 := 0
		accSym := unflattenScalarsWithFaults(accShape, accVars, accFaultVars, accKinds, &idx0)

		loopIdx := c.fresh("ri")
		c.emit("for (int %s = 0; %s < %d; %s++) {", loopIdx, loopIdx, arrV.Arr.Len, loopIdx)
		c.indent++
		c.pushLexicalScope()
		c.pushHeapScope()
		el, err := arrV.Arr.ElemAt(c, loopIdx)
		if err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return SymVal{}, false, err
		}
		el = c.attachFaultToSym(el, arrFault)
		nextVal, err := c.execBlock(op, []SymVal{accSym, el}, foldName)
		if err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return SymVal{}, false, err
		}
		u, ok := UnifyShapes(accShape, nextVal.Shape)
		if !ok || !u.Equal(accShape) {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return SymVal{}, false, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
				foldName, accShape.String(), nextVal.Shape.String())
		}
		nextVal, err = c.coerceSymToShape(nextVal, accShape)
		if err != nil {
			c.popAndEmitHeapScope()
			c.indent--
			return SymVal{}, false, err
		}
		var nextLeaves []SymVal
		c.flattenScalars(nextVal, &nextLeaves)
		sawStepFault := false
		for _, nl := range nextLeaves {
			if nl.FaultExpr != "" && nl.FaultExpr != "0u" {
				sawStepFault = true
			}
		}
		nextTemps := make([]string, len(accVars))
		var nextFaultTemps []string
		if useFault {
			nextFaultTemps = make([]string, len(accVars))
		}
		for i := range accVars {
			tmp := c.fresh("next")
			c.emit("const %s %s = %s;", c.cType(accKinds[i]), tmp, nextLeaves[i].Expr)
			nextTemps[i] = tmp
			if useFault {
				ftmp := c.fresh("nextf")
				nf := nextLeaves[i].FaultExpr
				if nf == "" {
					nf = "0u"
				}
				c.emit("const %s %s = %s;", c.faultUintType(), ftmp, nf)
				nextFaultTemps[i] = ftmp
			}
		}
		for i, av := range accVars {
			c.emit("%s = %s;", av, nextTemps[i])
			if useFault {
				c.emit("%s = %s;", accFaultVars[i], nextFaultTemps[i])
			}
		}
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		c.emit("}")
		return c.attachFaultToSym(accSym, arrFault), sawStepFault, nil
	}

	initHasFault := arrFault != "" || symHasAnyFault(acc)
	outSym, sawStepFault, err := emitScalarReduce(initHasFault)
	if err != nil {
		return SymVal{}, err
	}
	if !initHasFault && sawStepFault {
		c.restore(snap)
		outSym, _, err = emitScalarReduce(true)
		if err != nil {
			return SymVal{}, err
		}
	}
	return outSym, nil
}

func (c *compiler) compileScan(arrV, acc, op SymVal) (SymVal, error) {
	savedLCA := c.curLCABlock
	c.curLCABlock = nil
	defer func() { c.curLCABlock = savedLCA }()
	scanName := ast.OpScan.Format(corpusDialect(c.corpus))
	if arrV.Kind != KindArray || acc.Kind == KindQuot {
		return SymVal{}, fmt.Errorf("%s: invalid operands", scanName)
	}
	n := arrV.Arr.Len
	accShape, err := c.inferFoldAccShape(arrV, acc, op, scanName)
	if err != nil {
		return SymVal{}, err
	}
	acc, err = c.coerceSymToShape(acc, accShape)
	if err != nil {
		return SymVal{}, err
	}
	arrFault := c.orFaultExprs(arrV.FaultExpr, arrV.Arr.ArrFault)
	stride := c.flatSlots(accShape)
	fStride := countFaultSlots(accShape)
	if stride == 0 {
		accTainted := c.attachFaultToSym(acc, arrFault)
		scanArr := &SymArray{
			Len:       n,
			ElemShape: accShape,
			ArrFault:  arrFault,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				return accTainted, nil
			},
		}
		return SymVal{Kind: KindArray, Shape: ArrayShape(n, accShape), FaultExpr: arrFault, Arr: scanArr}, nil
	}

	snap := c.checkpoint()
	viaBuf := shapeHasArray(accShape)

	emitScan := func(useFault bool, useMonotoneIdx bool) (string, string, [][5]string, bool, bool, error) {
		outBuf, err := c.allocLocalScratch("scanout", c.bufElemType(), n*stride, scanName)
		if err != nil {
			return "", "", nil, false, false, err
		}
		var outFBuf string
		if useFault && !useMonotoneIdx && fStride > 0 {
			outFBuf, err = c.allocLocalScratch("scanoutf", c.faultScratchElemType(), n*fStride, scanName)
			if err != nil {
				return "", "", nil, false, false, err
			}
		}
		var accBuf, accFBuf string
		var accVars, accFaultVars []string
		var sffVars [][5]string
		var accKinds []Kind
		var accSym SymVal
		sawFault := false

		if viaBuf {
			accBuf, err = c.allocLocalScratch("scanacc", c.bufElemType(), stride, scanName)
			if err != nil {
				return "", "", nil, false, false, err
			}
			if useFault && fStride > 0 {
				accFBuf, err = c.allocLocalScratch("scanaccf", c.faultScratchElemType(), fStride, scanName)
				if err != nil {
					return "", "", nil, false, false, err
				}
			}
			afInit, err := c.writeToLocalBuf(accBuf, accFBuf, "0", "0", acc)
			if err != nil {
				return "", "", nil, false, false, err
			}
			if afInit {
				sawFault = true
			}
		} else {
			var initLeaves []SymVal
			c.flattenScalars(acc, &initLeaves)
			accVars = make([]string, len(initLeaves))
			if useFault {
				accFaultVars = make([]string, len(initLeaves))
				if useMonotoneIdx {
					sffVars = make([][5]string, len(initLeaves))
				}
			}
			accKinds = make([]Kind, len(initLeaves))
			for i, lf := range initLeaves {
				av := c.fresh("sacc")
				c.emit("%s %s = %s;", c.cType(lf.Kind), av, lf.Expr)
				accVars[i] = av
				accKinds[i] = lf.Kind
				if useFault {
					fv := c.fresh("saccf")
					initF := lf.FaultExpr
					if initF == "" {
						initF = "0u"
					}
					c.emit("%s %s = %s;", c.faultUintType(), fv, initF)
					accFaultVars[i] = fv
					if useMonotoneIdx {
						for b := 0; b < 5; b++ {
							sv := c.fresh("sff")
							c.emit("int %s = (((%s) & %du) != 0u) ? -1 : 2147483647;", sv, fv, uint(1)<<b)
							sffVars[i][b] = sv
						}
					}
				}
			}
			idx0 := 0
			accSym = unflattenScalarsWithFaults(accShape, accVars, accFaultVars, accKinds, &idx0)
		}

		loopIdx := c.fresh("si")
		c.emit("for (int %s = 0; %s < %d; %s++) {", loopIdx, loopIdx, n, loopIdx)
		c.indent++
		c.pushLexicalScope()
		c.pushHeapScope()
		if viaBuf {
			accSym = c.readFromLocalBuf(accBuf, accFBuf, "0", "0", accShape)
		}
		el, err := arrV.Arr.ElemAt(c, loopIdx)
		if err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return "", "", nil, false, false, err
		}
		el = c.attachFaultToSym(el, arrFault)
		nextVal, err := c.execBlock(op, []SymVal{accSym, el}, scanName)
		if err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return "", "", nil, false, false, err
		}
		u, ok := UnifyShapes(accShape, nextVal.Shape)
		if !ok || !u.Equal(accShape) {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return "", "", nil, false, false, fmt.Errorf("%s: step must preserve accumulator type %s, got %s",
				scanName, accShape.String(), nextVal.Shape.String())
		}
		nextVal, err = c.coerceSymToShape(nextVal, accShape)
		if err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return "", "", nil, false, false, err
		}
		if viaBuf {
			afStep, err := c.writeToLocalBuf(outBuf, outFBuf, fmt.Sprintf("(%s * %d)", loopIdx, stride), fmt.Sprintf("(%s * %d)", loopIdx, maxInt(1, fStride)), nextVal)
			if err != nil {
				c.popAndEmitHeapScope()
				c.popLexicalScope()
				c.indent--
				return "", "", nil, false, false, err
			}
			if afStep {
				sawFault = true
			}
			cpIdx := c.fresh("ci")
			c.emit("for (int %s = 0; %s < %d; %s++) { %s[%s] = %s[%s * %d + %s]; }",
				cpIdx, cpIdx, stride, cpIdx, accBuf, cpIdx, outBuf, loopIdx, stride, cpIdx)
			if useFault && fStride > 0 {
				fcpIdx := c.fresh("fci")
				c.emit("for (int %s = 0; %s < %d; %s++) { %s[%s] = %s[%s * %d + %s]; }",
					fcpIdx, fcpIdx, fStride, fcpIdx, accFBuf, fcpIdx, outFBuf, loopIdx, fStride, fcpIdx)
			}
		} else {
			var nextLeaves []SymVal
			c.flattenScalars(nextVal, &nextLeaves)
			for _, nl := range nextLeaves {
				if nl.FaultExpr != "" && nl.FaultExpr != "0u" {
					sawFault = true
				}
			}
			if useFault && useMonotoneIdx {
				for i, nl := range nextLeaves {
					if !c.faultAlwaysIncludes(nl.FaultExpr, accFaultVars[i]) {
						c.popAndEmitHeapScope()
						c.popLexicalScope()
						c.indent--
						return "", "", nil, sawFault, false, nil
					}
				}
			}
			nextTemps := make([]string, len(accVars))
			var nextFaultTemps []string
			if useFault {
				nextFaultTemps = make([]string, len(accVars))
			}
			for i := range accVars {
				tmp := c.fresh("snext")
				c.emit("const %s %s = %s;", c.cType(accKinds[i]), tmp, nextLeaves[i].Expr)
				nextTemps[i] = tmp
				if useFault {
					ftmp := c.fresh("snextf")
					nf := nextLeaves[i].FaultExpr
					if nf == "" {
						nf = "0u"
					}
					c.emit("const %s %s = %s;", c.faultUintType(), ftmp, nf)
					nextFaultTemps[i] = ftmp
				}
			}
			for i, av := range accVars {
				c.emit("%s = %s;", av, nextTemps[i])
				if useFault {
					c.emit("%s = %s;", accFaultVars[i], nextFaultTemps[i])
					if useMonotoneIdx {
						for b := 0; b < 5; b++ {
							c.emit("if (((%s) & %du) != 0u && %s < %s) { %s = %s; }",
								accFaultVars[i], uint(1)<<b, loopIdx, sffVars[i][b], sffVars[i][b], loopIdx)
						}
					}
				}
			}
			if _, err := c.writeToLocalBuf(outBuf, outFBuf, fmt.Sprintf("(%s * %d)", loopIdx, stride), fmt.Sprintf("(%s * %d)", loopIdx, maxInt(1, fStride)), accSym); err != nil {
				c.popAndEmitHeapScope()
				c.popLexicalScope()
				c.indent--
				return "", "", nil, false, false, err
			}
		}
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		c.emit("}")
		return outBuf, outFBuf, sffVars, sawFault, true, nil
	}

	buildLazyRegisterScan := func() SymVal {
		srcArr := arrV.Arr
		lazyScan := newComputedSymArray(n, accShape, func(cc *compiler, idxExpr string) (SymVal, error) {
			prevLCA := cc.curLCABlock
			cc.curLCABlock = nil
			defer func() { cc.curLCABlock = prevLCA }()
			var initLeaves []SymVal
			cc.flattenScalars(acc, &initLeaves)
			aVars := make([]string, len(initLeaves))
			fVars := make([]string, len(initLeaves))
			aKinds := make([]Kind, len(initLeaves))
			for i, lf := range initLeaves {
				av := cc.fresh("sacc")
				cc.emit("%s %s = %s;", cc.cType(lf.Kind), av, lf.Expr)
				aVars[i] = av
				aKinds[i] = lf.Kind
				fv := cc.fresh("saccf")
				initF := lf.FaultExpr
				if initF == "" {
					initF = "0u"
				}
				cc.emit("%s %s = %s;", cc.faultUintType(), fv, initF)
				fVars[i] = fv
			}
			idx0 := 0
			aSym := unflattenScalarsWithFaults(accShape, aVars, fVars, aKinds, &idx0)
			tgt := cc.letScalar(KindInt, fmt.Sprintf("lam_clamp_at(%s, %d)", idxExpr, n))
			si := cc.fresh("si")
			cc.emit("for (int %s = 0; %s <= %s; %s++) {", si, si, tgt.Expr, si)
			cc.indent++
			cc.pushLexicalScope()
			cc.pushHeapScope()
			el, err := srcArr.ElemAt(cc, si)
			if err != nil {
				cc.popAndEmitHeapScope()
				cc.popLexicalScope()
				cc.indent--
				return SymVal{}, err
			}
			el = cc.attachFaultToSym(el, arrFault)
			nv, err := cc.execBlock(op, []SymVal{aSym, el}, scanName)
			if err != nil {
				cc.popAndEmitHeapScope()
				cc.popLexicalScope()
				cc.indent--
				return SymVal{}, err
			}
			nv, err = cc.coerceSymToShape(nv, accShape)
			if err != nil {
				cc.popAndEmitHeapScope()
				cc.popLexicalScope()
				cc.indent--
				return SymVal{}, err
			}
			var nLeaves []SymVal
			cc.flattenScalars(nv, &nLeaves)
			nTemps := make([]string, len(aVars))
			nfTemps := make([]string, len(aVars))
			for i := range aVars {
				tmp := cc.fresh("snext")
				cc.emit("const %s %s = %s;", cc.cType(aKinds[i]), tmp, nLeaves[i].Expr)
				nTemps[i] = tmp
				ftmp := cc.fresh("snextf")
				nf := nLeaves[i].FaultExpr
				if nf == "" {
					nf = "0u"
				}
				cc.emit("const %s %s = %s;", cc.faultUintType(), ftmp, nf)
				nfTemps[i] = ftmp
			}
			for i, av := range aVars {
				cc.emit("%s = %s;", av, nTemps[i])
				cc.emit("%s = %s;", fVars[i], nfTemps[i])
			}
			cc.popAndEmitHeapScope()
			cc.popLexicalScope()
			cc.indent--
			cc.emit("}")
			return cc.attachFaultToSym(aSym, arrFault), nil
		})
		lazyScan.ArrFault = arrFault
		return SymVal{Kind: KindArray, Shape: ArrayShape(n, accShape), FaultExpr: arrFault, Arr: lazyScan}
	}

	initHasFault := arrFault != "" || symHasAnyFault(acc)
	if c.target == TargetMetal && !viaBuf && !c.inConst && n*stride <= maxMetalTotalScratchWords &&
		c.metalScratchWords > 0 && c.metalScratchWords+n*stride > maxMetalTotalScratchWords {
		return buildLazyRegisterScan(), nil
	}
	tryMonotone := !viaBuf && fStride > 0
	outBuf, outFBuf, sffVars, sawFault, monoOK, err := emitScan(initHasFault, initHasFault && tryMonotone)
	if err != nil {
		return SymVal{}, err
	}
	if initHasFault && !monoOK {
		c.restore(snap)
		if c.target == TargetMetal && !viaBuf && !c.inConst && n*stride <= maxMetalTotalScratchWords &&
			c.metalScratchWords+n*stride+c.metalFaultWords(n*fStride) > maxMetalTotalScratchWords {
			return buildLazyRegisterScan(), nil
		}
		outBuf, outFBuf, sffVars, _, _, err = emitScan(true, false)
		if err != nil {
			return SymVal{}, err
		}
	} else if !initHasFault && sawFault && fStride > 0 {
		c.restore(snap)
		outBuf, outFBuf, sffVars, _, monoOK, err = emitScan(true, tryMonotone)
		if err != nil {
			return SymVal{}, err
		}
		if !monoOK {
			c.restore(snap)
			if c.target == TargetMetal && !viaBuf && !c.inConst && n*stride <= maxMetalTotalScratchWords &&
				c.metalScratchWords+n*stride+c.metalFaultWords(n*fStride) > maxMetalTotalScratchWords {
				return buildLazyRegisterScan(), nil
			}
			outBuf, outFBuf, sffVars, _, _, err = emitScan(true, false)
			if err != nil {
				return SymVal{}, err
			}
		}
	}

	scanArr := &SymArray{
		Len:       n,
		ElemShape: accShape,
		ArrFault:  arrFault,
		ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
			off := fmt.Sprintf("((%s) * %d)", idxExpr, stride)
			if len(sffVars) > 0 {
				val := cc.readFromBuf(outBuf, off, accShape)
				idxV := cc.letPureIndex(idxExpr)
				leafFaults := make([]string, len(sffVars))
				for i := range sffVars {
					expr := fmt.Sprintf(
						"(((%s >= %s) ? 1u : 0u) | ((%s >= %s) ? 2u : 0u) | ((%s >= %s) ? 4u : 0u) | ((%s >= %s) ? 8u : 0u) | ((%s >= %s) ? 16u : 0u))",
						idxV.Expr, sffVars[i][0],
						idxV.Expr, sffVars[i][1],
						idxV.Expr, sffVars[i][2],
						idxV.Expr, sffVars[i][3],
						idxV.Expr, sffVars[i][4],
					)
					leafFaults[i] = cc.orFaultExprs(arrFault, cc.letFault(expr))
				}
				fIdx := 0
				return attachLeafFaultsInOrder(val, leafFaults, &fIdx), nil
			}
			fOff := fmt.Sprintf("((%s) * %d)", idxExpr, maxInt(1, fStride))
			return cc.attachFaultToSym(cc.readFromLocalBuf(outBuf, outFBuf, off, fOff, accShape), arrFault), nil
		},
	}
	return SymVal{Kind: KindArray, Shape: ArrayShape(n, accShape), FaultExpr: arrFault, Arr: scanArr}, nil
}

func attachLeafFaultsInOrder(v SymVal, leafFaults []string, idx *int) SymVal {
	switch v.Kind {
	case KindZeroCot:
		return v
	case KindFloat, KindFloatLit, KindFloat64, KindInt, KindBool:
		if *idx < len(leafFaults) {
			v.FaultExpr = leafFaults[*idx]
			*idx++
		}
		return v
	case KindPair:
		l := attachLeafFaultsInOrder(*v.Left, leafFaults, idx)
		r := attachLeafFaultsInOrder(*v.Right, leafFaults, idx)
		v.Left = &l
		v.Right = &r
		return v
	case KindShape:
		fields := make([]SymVal, len(v.Fields))
		for i, fv := range v.Fields {
			fields[i] = attachLeafFaultsInOrder(fv, leafFaults, idx)
		}
		v.Fields = fields
		return v
	}
	return v
}

func (c *compiler) writeToOutBufAndCollectFault(bufExpr string, baseExpr string, v SymVal, faults *[]string) error {
	v = c.forceSym(v)
	if v.FaultExpr != "" && v.FaultExpr != "0u" {
		*faults = append(*faults, v.FaultExpr)
	}
	switch v.Kind {
	case KindZeroCot:
		return nil
	case KindFloatLit:
		sp := c.specializeFloatSym(v, KindFloat)
		return c.writeToOutBufAndCollectFault(bufExpr, baseExpr, sp, faults)
	case KindFloat:
		vb := c.ensureScalarBound(v)
		c.emit("%s[%s] = %s;", bufExpr, baseExpr, vb.Expr)
		if nf := c.floatNonFiniteFaultExpr(vb); nf != "" {
			*faults = append(*faults, nf)
		}
	case KindFloat64:
		vb := c.ensureScalarBound(v)
		if c.target == TargetC {
			c.emit("%s[%s] = %s;", bufExpr, baseExpr, vb.Expr)
		} else {
			c.usesDF64 = true
			c.emit("df64_store_ieee64(%s, %s, %s);", bufExpr, baseExpr, vb.Expr)
		}
		if nf := c.floatNonFiniteFaultExpr(vb); nf != "" {
			*faults = append(*faults, nf)
		}
	case KindInt:
		if c.target == TargetC {
			c.emit("%s[%s] = (double)(%s);", bufExpr, baseExpr, v.Expr)
		} else if c.target == TargetMetal {
			c.emit("%s[%s] = as_type<float>((int)(%s));", bufExpr, baseExpr, v.Expr)
		} else {
			c.emit("lam_write_i32(%s, %s, %s);", bufExpr, baseExpr, v.Expr)
		}
	case KindBool:
		if c.target == TargetC {
			c.emit("%s[%s] = (%s) ? 1.0 : 0.0;", bufExpr, baseExpr, v.Expr)
		} else if c.target == TargetMetal {
			c.emit("%s[%s] = as_type<float>((%s) ? 1u : 0u);", bufExpr, baseExpr, v.Expr)
		} else {
			c.emit("lam_write_i32(%s, %s, (%s) ? 1 : 0);", bufExpr, baseExpr, v.Expr)
		}
	case KindPair:
		if err := c.writeToOutBufAndCollectFault(bufExpr, baseExpr, *v.Left, faults); err != nil {
			return err
		}
		rOff := baseExpr
		if lFlat := c.flatSlots(v.Left.Shape); lFlat > 0 {
			rOff = fmt.Sprintf("(%s + %d)", baseExpr, lFlat)
		}
		return c.writeToOutBufAndCollectFault(bufExpr, rOff, *v.Right, faults)
	case KindShape:
		curOff := 0
		for _, fv := range v.Fields {
			offExpr := baseExpr
			if curOff > 0 {
				offExpr = fmt.Sprintf("(%s + %d)", baseExpr, curOff)
			}
			if err := c.writeToOutBufAndCollectFault(bufExpr, offExpr, fv, faults); err != nil {
				return err
			}
			curOff += c.flatSlots(fv.Shape)
		}
	case KindArray:
		if v.Arr != nil && v.Arr.ArrFault != "" && v.Arr.ArrFault != "0u" {
			*faults = append(*faults, v.Arr.ArrFault)
		}
		stride := c.flatSlots(v.Arr.ElemShape)
		if stride == 0 {
			return nil
		}
		if len(v.Arr.StaticElems) == v.Arr.Len && v.Arr.Len <= MaxUnrollTripProduct {
			for i := 0; i < v.Arr.Len; i++ {
				off := baseExpr
				if i*stride > 0 {
					off = fmt.Sprintf("(%s + %d)", baseExpr, i*stride)
				}
				if err := c.writeToOutBufAndCollectFault(bufExpr, off, v.Arr.StaticElems[i], faults); err != nil {
					return err
				}
			}
			return nil
		}
		loopFault := c.fresh("wf")
		c.emit("%s %s = 0u;", c.faultUintType(), loopFault)
		idx := c.fresh("wi")
		c.emit("for (int %s = 0; %s < %d; %s++) {", idx, idx, v.Arr.Len, idx)
		c.indent++
		el, err := v.Arr.ElemAt(c, idx)
		if err != nil {
			c.indent--
			return err
		}
		off := fmt.Sprintf("(%s + %s * %d)", baseExpr, idx, stride)
		var subFaults []string
		if err := c.writeToOutBufAndCollectFault(bufExpr, off, el, &subFaults); err != nil {
			c.indent--
			return err
		}
		if sf := c.orFaultExprs(subFaults...); sf != "" {
			c.emit("%s |= %s;", loopFault, sf)
		}
		c.indent--
		c.emit("}")
		*faults = append(*faults, loopFault)
	}
	return nil
}

// emitThreadFaultCommit reports the OR of `faults` for this thread. `readOnly` names the input buffers.
func (c *compiler) emitThreadFaultCommit(faults []string, readOnly ...string) {
	if len(c.viewFaults) > 0 {
		faults = append(append([]string(nil), c.viewFaults...), faults...)
	}
	if c.target == TargetMetal {
		c.emitMetalFaultCommit(faults, readOnly)
		return
	}
	tf := c.orFaultExprs(faults...)
	if tf == "" {
		return
	}
	c.emit("if (__builtin_expect(%s != 0u, 0) && fault_bits != NULL) {", tf)
	c.indent++
	c.emit("__atomic_fetch_or(fault_bits, %s, __ATOMIC_RELAXED);", tf)
	c.indent--
	c.emit("}")
}

// emitLocalFaultCommit accumulates the OR of `faults` into a loop-local `uint32_t` variable
// so parallel C99 chunk loops stay free of per-iteration atomics and flush once per chunk.
func (c *compiler) emitLocalFaultCommit(dstVar string, faults []string) {
	if len(c.viewFaults) > 0 {
		faults = append(append([]string(nil), c.viewFaults...), faults...)
	}
	tf := c.orFaultExprs(faults...)
	if tf == "" {
		return
	}
	c.emit("%s |= %s;", dstVar, tf)
}

// CompiledKernel holds generated C99, c-emu, or Metal MSL source and ABI metadata for an entrypoint.
type CompiledKernel struct {
	Target      Target
	FnName      string
	Source      string
	InShapes    []Shape
	OutShape    Shape
	InFloats    int // number of buffer elements (`double` slots on TargetC; 32-bit `float` words on TargetCEmu/TargetMetal)
	OutFloats   int // number of buffer elements (`double` slots on TargetC; 32-bit `float` words on TargetCEmu/TargetMetal)
	GridThreads int // N if parallel top-level array output, else 1
	UsesDF64    bool
	UsesDD64    bool
}

const commonFaultMaskMacros = `
#define LAM_FAULT_NONE       0u
#define LAM_FAULT_DIV_ZERO   (1u << 0)
#define LAM_FAULT_DOMAIN     (1u << 1)
#define LAM_FAULT_NONFINITE  (1u << 2)
#define LAM_FAULT_OOB        (1u << 3)
#define LAM_FAULT_NOCONVERGE (1u << 4)
`

const cCommonSafeHelpers = `
#pragma STDC FP_CONTRACT OFF
` + commonFaultMaskMacros + `
static inline void lam_trap(const char* msg) {
    fprintf(stderr, "lam runtime error: %s\n", msg);
    fflush(stderr);
    _Exit(3);
}
static inline int euclid_div_safe(int a, int b) {
    if (__builtin_expect(b == 0, 0)) return 0;
    if (__builtin_expect(a == INT32_MIN && b == -1, 0)) return INT32_MIN;
    int q = a / b;
    int r = a % b;
    if (r < 0) { if (b > 0) q--; else q++; }
    return q;
}
static inline int euclid_mod_safe(int a, int b) {
    if (__builtin_expect(b == 0, 0)) return 0;
    if (__builtin_expect(a == INT32_MIN && b == -1, 0)) return 0;
    int r = a % b;
    if (r < 0) { if (b > 0) r += b; else r -= b; }
    return r;
}
static inline int euclid_mod_add(int a, int b, int m) {
    if (__builtin_expect(m <= 0, 0)) return 0;
    int64_t r = ((int64_t)a + (int64_t)b) % (int64_t)m;
    return (int)(r < 0 ? r + (int64_t)m : r);
}
static inline int lam_clamp_at(int idx, int len) {
    return len <= 0 ? 0 : (idx < 0 ? 0 : (idx >= len ? len - 1 : idx));
}
`

const cOracleRuntimeHelpers = cCommonSafeHelpers + `
static inline bool lam_isfinite_f64(double x) {
    return isfinite(x) != 0;
}
static inline double lam_fdiv64_safe(double a, double b) {
    if (__builtin_expect(b == 0.0, 0)) return a;
    return a / b;
}
static inline double lam_sqrt64_safe(double x) {
    return (x < 0.0) ? 0.0 : sqrt(x);
}
static inline double lam_ln64_safe(double x) {
    return (isfinite(x) && x > 0.0) ? log(x) : 0.0;
}
static inline double lam_rsqrt64_safe(double x) {
    return (isfinite(x) && x > 0.0) ? (1.0 / sqrt(x)) : 0.0;
}
static inline double lam_atan2_f64_safe(double y, double x) {
    if (!isfinite(y) || !isfinite(x)) return 0.0;
    if (y == 0.0 && x == 0.0) return 0.0;
    return atan2(y, x);
}
static inline uint32_t lam_to_i32_f64_fault(double x) {
    if (!isfinite(x)) return LAM_FAULT_NONFINITE;
    double iv = trunc(x);
    return (iv < -2147483648.0 || iv > 2147483647.0) ? LAM_FAULT_DOMAIN : 0u;
}
static inline uint32_t lam_floor_i32_f64_fault(double x) {
    if (!isfinite(x)) return LAM_FAULT_NONFINITE;
    double iv = floor(x);
    return (iv < -2147483648.0 || iv > 2147483647.0) ? LAM_FAULT_DOMAIN : 0u;
}
static inline uint32_t lam_to_i32_f32_oracle_fault(double x) {
    float f = (float)x;
    if (!isfinite(f)) return LAM_FAULT_NONFINITE;
    return (f < -2147483648.0f || f >= 2147483648.0f) ? LAM_FAULT_DOMAIN : 0u;
}
static inline uint32_t lam_floor_i32_f32_oracle_fault(double x) {
    float f = (float)x;
    if (!isfinite(f)) return LAM_FAULT_NONFINITE;
    return (f < -2147483648.0f || f >= 2147483648.0f) ? LAM_FAULT_DOMAIN : 0u;
}
static inline int lam_to_i32_f64_safe(double x) {
    if (!isfinite(x)) return 0;
    double iv = trunc(x);
    if (iv <= -2147483648.0) return INT32_MIN;
    if (iv >= 2147483647.0) return INT32_MAX;
    return (int)iv;
}
static inline int lam_floor_i32_f64_safe(double x) {
    if (!isfinite(x)) return 0;
    double iv = floor(x);
    if (iv <= -2147483648.0) return INT32_MIN;
    if (iv >= 2147483647.0) return INT32_MAX;
    return (int)iv;
}
`

const cOracleDD64Wrappers = cDD64MathHelpers + `
static inline uint32_t lam_trig64_fault(double x) {
    if (!isfinite(x)) return LAM_FAULT_NONFINITE;
    return (x >= -8589934592.0 && x <= 8589934592.0) ? 0u : LAM_FAULT_DOMAIN;
}
static inline double lam_sin64_safe(double x) {
    return (x >= -8589934592.0 && x <= 8589934592.0) ? lam_dd_sin64(x) : 0.0;
}
static inline double lam_cos64_safe(double x) {
    return (x >= -8589934592.0 && x <= 8589934592.0) ? lam_dd_cos64(x) : 0.0;
}
static inline double lam_exp64(double x) {
    return lam_dd_exp64(x);
}
`

const cEmuRuntimeHelpers = cCommonSafeHelpers + `
static inline int lam_read_i32(const float* buf, int idx) {
    int v;
    memcpy(&v, &buf[idx], sizeof(int));
    return v;
}
static inline void lam_write_i32(float* buf, int idx, int v) {
    memcpy(&buf[idx], &v, sizeof(int));
}
static inline bool lam_isfinite_f32(float x) {
    return isfinite(x) != 0;
}
static inline float lam_fdiv32_safe(float a, float b) {
    if (__builtin_expect(b == 0.0f, 0)) return a;
    return a / b;
}
static inline float lam_sqrt32_safe(float x) {
    return (x < 0.0f) ? 0.0f : sqrtf(x);
}
static inline float lam_ln32_safe(float x) {
    return (isfinite(x) && x > 0.0f) ? logf(x) : 0.0f;
}
static inline float lam_rsqrt32_safe(float x) {
    return (isfinite(x) && x > 0.0f) ? (1.0f / sqrtf(x)) : 0.0f;
}
static inline float lam_atan2_f32_safe(float y, float x) {
    if (!isfinite(y) || !isfinite(x)) return 0.0f;
    if (y == 0.0f && x == 0.0f) return 0.0f;
    return atan2f(y, x);
}
static inline uint32_t lam_i32_cast_f32_fault(float x) {
    if (!isfinite(x)) return LAM_FAULT_NONFINITE;
    return (x < -2147483648.0f || x >= 2147483648.0f) ? LAM_FAULT_DOMAIN : 0u;
}
static inline int lam_to_i32_f32_safe(float x) {
    if (!isfinite(x)) return 0;
    if (x <= -2147483648.0f) return (-2147483647 - 1);
    if (x >= 2147483648.0f) return 2147483647;
    return (int)x;
}
static inline int lam_floor_i32_f32_safe(float x) {
    if (!isfinite(x)) return 0;
    float fl = floorf(x);
    if (fl <= -2147483648.0f) return (-2147483647 - 1);
    if (fl >= 2147483648.0f) return 2147483647;
    return (int)fl;
}
static inline float lam_sin32_safe(float x) {
    return (x >= -8589934592.0f && x <= 8589934592.0f) ? sinf(x) : 0.0f;
}
static inline float lam_cos32_safe(float x) {
    return (x >= -8589934592.0f && x <= 8589934592.0f) ? cosf(x) : 0.0f;
}
`

const metalRuntimeHelpers = `
#pragma METAL fp math_mode(safe)
#pragma clang fp contract(off)
` + commonFaultMaskMacros + `
inline bool lam_isfinite_f32(float x) {
    return isfinite(x);
}
inline float lam_fdiv32_safe(float a, float b) {
    return (b == 0.0f) ? a : (a / b);
}
inline float lam_sqrt32_safe(float x) {
    return (x < 0.0f) ? 0.0f : metal::precise::sqrt(x);
}
inline float lam_ln32_safe(float x) {
    return (isfinite(x) && x > 0.0f) ? metal::precise::log(x) : 0.0f;
}
inline float lam_rsqrt32_safe(float x) {
    return (isfinite(x) && x > 0.0f) ? metal::precise::rsqrt(x) : 0.0f;
}
inline float lam_atan2_f32_safe(float y, float x) {
    if (!isfinite(y) || !isfinite(x)) return 0.0f;
    if (y == 0.0f && x == 0.0f) return 0.0f;
    return metal::precise::atan2(y, x);
}
inline uint lam_i32_cast_f32_fault(float x) {
    if (!isfinite(x)) return LAM_FAULT_NONFINITE;
    return (x < -2147483648.0f || x >= 2147483648.0f) ? LAM_FAULT_DOMAIN : 0u;
}
inline int lam_to_i32_f32_safe(float x) {
    if (!isfinite(x)) return 0;
    if (x <= -2147483648.0f) return (-2147483647 - 1);
    if (x >= 2147483648.0f) return 2147483647;
    return (int)x;
}
inline int lam_floor_i32_f32_safe(float x) {
    if (!isfinite(x)) return 0;
    float fl = floor(x);
    if (fl <= -2147483648.0f) return (-2147483647 - 1);
    if (fl >= 2147483648.0f) return 2147483647;
    return (int)fl;
}
inline int euclid_div_safe(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return -2147483647 - 1;
    int q = a / b;
    int r = a % b;
    if (r < 0) { if (b > 0) q--; else q++; }
    return q;
}
inline int euclid_mod_safe(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return 0;
    int r = a % b;
    if (r < 0) { if (b > 0) r += b; else r -= b; }
    return r;
}
// 32-bit only: Apple GPUs emulate 64-bit division, and periodic stencils wrap three times per neighbour load.
inline int euclid_mod_add(int a, int b, int m) {
    if (m <= 0) return 0;
    int x = a % m;
    int y = b % m;
    if (x < 0) x += m;
    if (y < 0) y += m;
    return x >= m - y ? x - (m - y) : x + y;
}
inline int lam_clamp_at(int idx, int len) {
    return len <= 0 ? 0 : (idx < 0 ? 0 : (idx >= len ? len - 1 : idx));
}
inline float lam_sin32_safe(float x) {
    return (x >= -8589934592.0f && x <= 8589934592.0f) ? sin(x) : 0.0f;
}
inline float lam_cos32_safe(float x) {
    return (x >= -8589934592.0f && x <= 8589934592.0f) ? cos(x) : 0.0f;
}
`

// CompileKernel compiles a typed `KernelDecl` specialized for `inShapes` and `expectedOut` into C99, c-emu, or Metal MSL,
// using the §8.1 mangled symbol `lam_<mangled_pkg>__<fn>`.
func CompileKernel(corpus *ast.Corpus, kd ast.KernelDecl, inShapes []Shape, expectedOut Shape, target Target) (*CompiledKernel, error) {
	pkgName := ""
	if corpus != nil {
		pkgName = corpus.Package
	}
	return CompileKernelNamed(corpus, kd, inShapes, expectedOut, target, ast.ScalaKernelSymbolName(pkgName, kd.Selector), true)
}

// CompileKernelNamed compiles `kd` under a custom C/Metal function symbol `fnName`.
func CompileKernelNamed(corpus *ast.Corpus, kd ast.KernelDecl, inShapes []Shape, expectedOut Shape, target Target, fnName string, includePreamble bool) (*CompiledKernel, error) {
	if len(inShapes) != len(kd.Params) {
		return nil, fmt.Errorf("kernel %s expects %d input shapes, got %d", kd.Selector, len(kd.Params), len(inShapes))
	}
	paramNames := make([]string, len(kd.Params))
	for i, p := range kd.Params {
		paramNames[i] = p.Name
	}
	return compileBodyInternal(corpus, kd.Body, false, Shape{}, paramNames, inShapes, &expectedOut, kd.Selector, target, fnName, includePreamble)
}

// CompileMethod compiles a standalone `MethodDecl` (with concrete `inShapes`) into C99, c-emu, or Metal MSL.
func CompileMethod(corpus *ast.Corpus, md ast.MethodDecl, inShapes []Shape, target Target) (*CompiledKernel, error) {
	pkgName := ""
	if corpus != nil {
		pkgName = corpus.Package
	}
	fnName := ast.ScalaKernelSymbolName(pkgName, md.Selector)
	if md.IsInstance {
		if len(inShapes) != 1+len(md.Params) {
			return nil, fmt.Errorf("%s expects 1 + %d input shapes, got %d", md.Key(), len(md.Params), len(inShapes))
		}
		return compileBodyInternal(corpus, md.Body, true, inShapes[0], md.Params, inShapes[1:], nil, md.Key(), target, fnName, true)
	}
	return compileBodyInternal(corpus, md.Body, false, Shape{}, md.Params, inShapes, nil, md.Key(), target, fnName, true)
}

// CompileBodyWithParams compiles an arbitrary `ast.Body` with named parameters into C99, c-emu, or Metal MSL.
func CompileBodyWithParams(corpus *ast.Corpus, body ast.Body, paramNames []string, inShapes []Shape, target Target) (*CompiledKernel, error) {
	return compileBodyInternal(corpus, body, false, Shape{}, paramNames, inShapes, nil, "lam_kernel", target, "lam_kernel", true)
}

func compileBodyInternal(
	corpus *ast.Corpus,
	body ast.Body,
	hasSelf bool,
	selfShape Shape,
	paramNames []string,
	paramShapes []Shape,
	expectedOut *Shape,
	label string,
	target Target,
	fnName string,
	includePreamble bool,
) (*CompiledKernel, error) {
	if fnName == "" {
		fnName = "lam_kernel"
	}
	if len(paramNames) != len(paramShapes) {
		return nil, fmt.Errorf("%s: expected %d input shapes, got %d", label, len(paramNames), len(paramShapes))
	}
	peSelfShape := selfShape
	if hasSelf {
		peSelfShape = DefaultConcreteShape(selfShape)
	}
	peParamShapes := make([]Shape, len(paramShapes))
	for i := range paramShapes {
		peParamShapes[i] = DefaultConcreteShape(paramShapes[i])
	}
	peRes, err := PartialEvalBody(corpus, body, hasSelf, peSelfShape, paramNames, peParamShapes, PEOptions{
		HoistInlineConstArrays: true,
		ReturnShape:            expectedOut,
	})
	if err != nil {
		return nil, err
	}
	corpus = peRes.Corpus
	body = peRes.Body

	comp := newCompiler(corpus, target)
	comp.fnName = fnName
	comp.knownConsts = peRes.KnownConsts

	env := &symEnv{vars: make(map[string]SymVal, len(paramNames))}
	var allInShapes []Shape
	inOffset := 0
	if hasSelf {
		selfShape = DefaultConcreteShape(selfShape)
		env.hasSelf = true
		env.self = comp.readFromImmutableBuf("in_buf", strconv.Itoa(inOffset), selfShape)
		inOffset += comp.flatSlots(selfShape)
		allInShapes = append(allInShapes, selfShape)
	}
	for i, pName := range paramNames {
		sh := DefaultConcreteShape(paramShapes[i])
		env.vars[pName] = comp.readFromImmutableBuf("in_buf", strconv.Itoa(inOffset), sh)
		inOffset += comp.flatSlots(sh)
		allInShapes = append(allInShapes, sh)
	}

	if inOffset < 0 || inOffset > MaxArrayLen {
		return nil, fmt.Errorf("%s: inputs need %d ABI slots, more than the maximum buffer size %d", label, inOffset, MaxArrayLen)
	}

	res, err := comp.evalBody(body, env)
	if err != nil {
		return nil, err
	}
	if res.Kind == KindQuot {
		return nil, fmt.Errorf("%s: compiled entrypoint cannot return a block closure", label)
	}
	if expectedOut != nil {
		uOut, ok := UnifyShapes(res.Shape, *expectedOut)
		if !ok || !uOut.Equal(*expectedOut) {
			return nil, fmt.Errorf("kernel %s declared return type %s, but body produced %s",
				label, expectedOut.String(), res.Shape.String())
		}
		res, err = comp.coerceSymToShape(res, *expectedOut)
		if err != nil {
			return nil, err
		}
	} else {
		defOut := DefaultConcreteShape(res.Shape)
		res, err = comp.coerceSymToShape(res, defOut)
		if err != nil {
			return nil, err
		}
	}
	if n := comp.flatSlots(res.Shape); n < 0 || n > MaxArrayLen {
		return nil, fmt.Errorf("%s: output needs %d ABI slots, more than the maximum buffer size %d", label, n, MaxArrayLen)
	}

	outShape := res.Shape
	outFloats := comp.flatSlots(outShape)
	gridThreads := 1

	var fnBody strings.Builder
	if target == TargetMetal {
		fmt.Fprintf(&fnBody, "\nkernel void %s(\n", fnName)
		fnBody.WriteString("    device const float* in_buf [[buffer(0)]],\n")
		fnBody.WriteString("    device float* out_buf [[buffer(1)]],\n")
		fnBody.WriteString("    device atomic_uint* fault_bits [[buffer(2)]],\n")
		fnBody.WriteString("    uint gid [[thread_position_in_grid]]\n")
		fnBody.WriteString(") {\n")
		if res.Kind == KindArray {
			gridThreads = res.Arr.Len
			elemStride := comp.flatSlots(res.Arr.ElemShape)
			arrFault := comp.orFaultExprs(res.FaultExpr, res.Arr.ArrFault)
			fmt.Fprintf(&fnBody, "    if (gid >= %du) return;\n", gridThreads)
			el, err := res.Arr.ElemAt(comp, "((int)gid)")
			if err != nil {
				return nil, err
			}
			el, err = comp.coerceSymToShape(el, res.Arr.ElemShape)
			if err != nil {
				return nil, err
			}
			el = comp.attachFaultToSym(el, arrFault)
			var faults []string
			if elemStride > 0 {
				if err := comp.writeToOutBufAndCollectFault("out_buf", fmt.Sprintf("(((int)gid) * %d)", elemStride), el, &faults); err != nil {
					return nil, err
				}
			} else if el.FaultExpr != "" {
				faults = append(faults, el.FaultExpr)
			}
			comp.emitThreadFaultCommit(faults, "in_buf")
		} else {
			fnBody.WriteString("    if (gid >= 1u) return;\n")
			var faults []string
			if err := comp.writeToOutBufAndCollectFault("out_buf", "0", res, &faults); err != nil {
				return nil, err
			}
			comp.emitThreadFaultCommit(faults, "in_buf")
		}
		for _, line := range comp.constLines {
			fnBody.WriteString(line + "\n")
		}
		for _, line := range comp.lines {
			fnBody.WriteString(line + "\n")
		}
		fnBody.WriteString("}\n")
	} else {
		bufElem := comp.bufElemType()
		fmt.Fprintf(&fnBody, "\nvoid %s(const %s* restrict in_buf, %s* restrict out_buf, uint32_t* restrict fault_bits) {\n", fnName, bufElem, bufElem)
		if res.Kind == KindArray {
			gridThreads = res.Arr.Len
			elemStride := comp.flatSlots(res.Arr.ElemShape)
			arrFault := comp.orFaultExprs(res.FaultExpr, res.Arr.ArrFault)
			comp.emit("for (int gid = 0; gid < %d; gid++) {", gridThreads)
			comp.indent++
			comp.pushLexicalScope()
			comp.pushHeapScope()
			el, err := res.Arr.ElemAt(comp, "gid")
			if err != nil {
				return nil, err
			}
			el, err = comp.coerceSymToShape(el, res.Arr.ElemShape)
			if err != nil {
				return nil, err
			}
			el = comp.attachFaultToSym(el, arrFault)
			var faults []string
			if elemStride > 0 {
				if err := comp.writeToOutBufAndCollectFault("out_buf", fmt.Sprintf("(gid * %d)", elemStride), el, &faults); err != nil {
					return nil, err
				}
			} else if el.FaultExpr != "" {
				faults = append(faults, el.FaultExpr)
			}
			comp.emitThreadFaultCommit(faults)
			comp.popAndEmitHeapScope()
			comp.popLexicalScope()
			comp.indent--
			comp.emit("}")
		} else {
			var faults []string
			if err := comp.writeToOutBufAndCollectFault("out_buf", "0", res, &faults); err != nil {
				return nil, err
			}
			comp.emitThreadFaultCommit(faults)
		}
		for _, line := range comp.constLines {
			fnBody.WriteString(line + "\n")
		}
		for _, line := range comp.lines {
			fnBody.WriteString(line + "\n")
		}
		if len(comp.heapScopes) > 0 {
			for i := len(comp.heapScopes[0]) - 1; i >= 0; i-- {
				fnBody.WriteString("    free(" + comp.heapScopes[0][i] + ");\n")
			}
		}
		fnBody.WriteString("}\n")
	}

	if comp.hasHoistedDF64 {
		comp.usesDF64 = true
	}
	var sb strings.Builder
	if includePreamble {
		sb.WriteString(FormatProvenanceHeader(corpus))
		if target == TargetMetal {
			sb.WriteString("#include <metal_stdlib>\nusing namespace metal;\n")
			sb.WriteString(metalRuntimeHelpers)
			if comp.usesDF64 {
				sb.WriteString(metalDF64Runtime)
			}
		} else if target == TargetCEmu {
			sb.WriteString("#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n")
			sb.WriteString(cEmuRuntimeHelpers)
			if comp.usesDF64 {
				sb.WriteString(cEmuDF64Runtime)
			}
		} else {
			sb.WriteString("#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n")
			sb.WriteString(cOracleRuntimeHelpers)
			if comp.usesDD64 {
				sb.WriteString(cOracleDD64Wrappers)
			}
		}
	}
	if len(comp.fileConstDecls) > 0 {
		sb.WriteString("\n")
		for _, decl := range comp.fileConstDecls {
			sb.WriteString(decl + "\n")
		}
	}
	sb.WriteString(fnBody.String())

	return &CompiledKernel{
		Target:      target,
		FnName:      fnName,
		Source:      sb.String(),
		InShapes:    allInShapes,
		OutShape:    outShape,
		InFloats:    inOffset,
		OutFloats:   outFloats,
		GridThreads: gridThreads,
		UsesDF64:    comp.usesDF64,
		UsesDD64:    comp.usesDD64,
	}, nil
}

// =============================================================================
// Linear-Time Dominator (Lowest Common Ancestor `OpIf` Block) Analysis
// for Lazy `.lay` View Scalar & Field Leaves
// =============================================================================

type lcaBlockNode struct {
	id          int
	parent      *lcaBlockNode
	depth       int
	children    []*lcaBlockNode
	forceLeaves []*lazySymLeaf
	nextChild   int
}

func lcaOfBlocks(a, b *lcaBlockNode) *lcaBlockNode {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	for a.depth > b.depth {
		a = a.parent
	}
	for b.depth > a.depth {
		b = b.parent
	}
	for a != b {
		a = a.parent
		b = b.parent
	}
	return a
}

func symHasLazyLeaves(v SymVal) bool {
	if v.Lazy != nil {
		return true
	}
	switch v.Kind {
	case KindPair:
		return (v.Left != nil && symHasLazyLeaves(*v.Left)) || (v.Right != nil && symHasLazyLeaves(*v.Right))
	case KindShape:
		for _, f := range v.Fields {
			if symHasLazyLeaves(f) {
				return true
			}
		}
	case KindArray:
		if v.Arr != nil {
			if len(v.Arr.LazyDynLeaves) > 0 {
				return true
			}
			for _, ce := range v.Arr.LazyConstElems {
				if symHasLazyLeaves(ce) {
					return true
				}
			}
			for _, se := range v.Arr.StaticElems {
				if symHasLazyLeaves(se) {
					return true
				}
			}
		}
	}
	return false
}

func envHasLazyLeaves(env *symEnv) bool {
	if env == nil {
		return false
	}
	if env.hasSelf && symHasLazyLeaves(env.self) {
		return true
	}
	for _, v := range env.vars {
		if symHasLazyLeaves(v) {
			return true
		}
	}
	return false
}

func collectLazySymLeaves(v SymVal, out *[]*lazySymLeaf) {
	if v.Lazy != nil {
		*out = append(*out, v.Lazy)
		return
	}
	switch v.Kind {
	case KindPair:
		if v.Left != nil {
			collectLazySymLeaves(*v.Left, out)
		}
		if v.Right != nil {
			collectLazySymLeaves(*v.Right, out)
		}
	case KindShape:
		for _, f := range v.Fields {
			collectLazySymLeaves(f, out)
		}
	case KindArray:
		if v.Arr != nil {
			if len(v.Arr.LazyDynLeaves) > 0 {
				*out = append(*out, v.Arr.LazyDynLeaves...)
			} else if len(v.Arr.LazyConstElems) > 0 {
				for _, ce := range v.Arr.LazyConstElems {
					collectLazySymLeaves(ce, out)
				}
			} else {
				for _, se := range v.Arr.StaticElems {
					collectLazySymLeaves(se, out)
				}
			}
		}
	}
}

type lcaAbsVal struct {
	kind        Kind
	shape       Shape
	single      *lazySymLeaf
	leaves      []*lazySymLeaf
	hasConstInt bool
	constInt    int32
	left        *lcaAbsVal
	right       *lcaAbsVal
	fields      []lcaAbsVal

	// KindArray:
	arrLen      int
	arrSymbolic bool
	arrComputed bool
	arrConstEls []lcaAbsVal
	arrDynLfs   []*lazySymLeaf
	arrTaint    []*lazySymLeaf
	arrElemFn   func(a *lcaAnalyzer, blk *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal

	// KindQuot:
	quotParams  []string
	quotBody    ast.Body
	quotCapt    map[string]lcaAbsVal
	quotHasSelf bool
	quotSelf    *lcaAbsVal
}

type lcaAbsEnv struct {
	vars    map[string]lcaAbsVal
	hasSelf bool
	self    lcaAbsVal
}

type lcaAnalyzer struct {
	comp          *compiler
	nextBlockID   int
	depth         int
	inLoopDepth   int
	failed        bool
	leafLCA       map[int]*lcaBlockNode
	orderedLeaves []*lazySymLeaf
}

func (a *lcaAnalyzer) newChildBlock(parent *lcaBlockNode) *lcaBlockNode {
	a.nextBlockID++
	d := 0
	if parent != nil {
		d = parent.depth + 1
	}
	blk := &lcaBlockNode{
		id:     a.nextBlockID,
		parent: parent,
		depth:  d,
	}
	if parent != nil {
		parent.children = append(parent.children, blk)
	}
	return blk
}

func (a *lcaAnalyzer) recordLeafUse(blk *lcaBlockNode, lf *lazySymLeaf) {
	if lf == nil || blk == nil {
		return
	}
	if prev, ok := a.leafLCA[lf.id]; !ok {
		a.leafLCA[lf.id] = blk
		a.orderedLeaves = append(a.orderedLeaves, lf)
	} else {
		a.leafLCA[lf.id] = lcaOfBlocks(prev, blk)
	}
}

func (a *lcaAnalyzer) useLeaves(blk *lcaBlockNode, lfs []*lazySymLeaf) {
	for _, lf := range lfs {
		a.recordLeafUse(blk, lf)
	}
}

func (a *lcaAnalyzer) useAllLeaves(blk *lcaBlockNode, v lcaAbsVal) {
	a.useLeaves(blk, v.leaves)
	switch v.kind {
	case KindPair:
		if v.left != nil {
			a.useAllLeaves(blk, *v.left)
		}
		if v.right != nil {
			a.useAllLeaves(blk, *v.right)
		}
	case KindShape:
		for _, f := range v.fields {
			a.useAllLeaves(blk, f)
		}
	case KindArray:
		a.useLeaves(blk, v.arrTaint)
		if v.arrElemFn != nil {
			el := v.arrElemFn(a, blk, 0, false)
			a.useAllLeaves(blk, el)
		} else if len(v.arrDynLfs) > 0 {
			a.useLeaves(blk, v.arrDynLfs)
		} else {
			for _, ce := range v.arrConstEls {
				a.useAllLeaves(blk, ce)
			}
		}
	}
}

func collectEscapingAbsLeaves(v lcaAbsVal, out *[]*lazySymLeaf) {
	*out = append(*out, v.leaves...)
	switch v.kind {
	case KindPair:
		if v.left != nil {
			collectEscapingAbsLeaves(*v.left, out)
		}
		if v.right != nil {
			collectEscapingAbsLeaves(*v.right, out)
		}
	case KindShape:
		for _, f := range v.fields {
			collectEscapingAbsLeaves(f, out)
		}
	case KindArray:
		*out = append(*out, v.arrTaint...)
		if len(v.arrDynLfs) > 0 {
			*out = append(*out, v.arrDynLfs...)
		} else {
			for _, ce := range v.arrConstEls {
				collectEscapingAbsLeaves(ce, out)
			}
		}
	}
}

func makeZeroLeafAbsFromShape(s Shape) lcaAbsVal {
	switch s.Kind {
	case KindPair:
		l := makeZeroLeafAbsFromShape(*s.Left)
		r := makeZeroLeafAbsFromShape(*s.Right)
		return lcaAbsVal{kind: KindPair, shape: s, left: &l, right: &r}
	case KindShape:
		flds := make([]lcaAbsVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			flds[i] = makeZeroLeafAbsFromShape(sl)
		}
		return lcaAbsVal{kind: KindShape, shape: s, fields: flds}
	case KindArray:
		elSh := ScalarShape(KindFloat)
		if s.Elem != nil {
			elSh = *s.Elem
		}
		elZero := makeZeroLeafAbsFromShape(elSh)
		return lcaAbsVal{
			kind:        KindArray,
			shape:       s,
			arrLen:      s.ArrayLen,
			arrSymbolic: s.ArrayLen <= 0 && s.DimSym != "",
			arrElemFn: func(_ *lcaAnalyzer, _ *lcaBlockNode, _ int, _ bool) lcaAbsVal {
				return elZero
			},
		}
	default:
		return lcaAbsVal{kind: s.Kind, shape: s}
	}
}

func symToLCAAbs(v SymVal) lcaAbsVal {
	if v.Lazy != nil {
		return lcaAbsVal{
			kind:   v.Kind,
			shape:  v.Shape,
			single: v.Lazy,
			leaves: []*lazySymLeaf{v.Lazy},
		}
	}
	switch v.Kind {
	case KindInt:
		out := lcaAbsVal{kind: KindInt, shape: v.Shape}
		if iv, ok := parseConstI32Expr(v.Expr); ok {
			out.hasConstInt = true
			out.constInt = iv
		}
		return out
	case KindPair:
		l := symToLCAAbs(*v.Left)
		r := symToLCAAbs(*v.Right)
		return lcaAbsVal{kind: KindPair, shape: v.Shape, left: &l, right: &r}
	case KindShape:
		flds := make([]lcaAbsVal, len(v.Fields))
		for i, f := range v.Fields {
			flds[i] = symToLCAAbs(f)
		}
		return lcaAbsVal{kind: KindShape, shape: v.Shape, fields: flds}
	case KindArray:
		if v.Arr == nil {
			return makeZeroLeafAbsFromShape(v.Shape)
		}
		var constEls []lcaAbsVal
		if len(v.Arr.LazyConstElems) == v.Arr.Len && v.Arr.Len > 0 {
			constEls = make([]lcaAbsVal, v.Arr.Len)
			for i, ce := range v.Arr.LazyConstElems {
				constEls[i] = symToLCAAbs(ce)
			}
		} else if len(v.Arr.StaticElems) == v.Arr.Len && v.Arr.Len > 0 {
			constEls = make([]lcaAbsVal, v.Arr.Len)
			for i, se := range v.Arr.StaticElems {
				constEls[i] = symToLCAAbs(se)
			}
		}
		dynLfs := append([]*lazySymLeaf(nil), v.Arr.LazyDynLeaves...)
		elZero := makeZeroLeafAbsFromShape(v.Arr.ElemShape)
		return lcaAbsVal{
			kind:        KindArray,
			shape:       v.Shape,
			arrLen:      v.Arr.Len,
			arrSymbolic: v.Arr.LenExpr != "",
			arrComputed: v.Arr.IsComputed,
			arrConstEls: constEls,
			arrDynLfs:   dynLfs,
			arrElemFn: func(a *lcaAnalyzer, blk *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
				if hasConst && len(constEls) == v.Arr.Len && idxConst >= 0 && idxConst < len(constEls) {
					return constEls[idxConst]
				}
				a.useLeaves(blk, dynLfs)
				return elZero
			},
		}
	default:
		return lcaAbsVal{kind: v.Kind, shape: v.Shape}
	}
}

func (a *lcaAnalyzer) evalArrayElem(arr lcaAbsVal, blk *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
	a.useLeaves(blk, arr.arrTaint)
	if hasConst && len(arr.arrConstEls) == arr.arrLen && arr.arrLen > 0 {
		clamped := idxConst
		if clamped < 0 {
			clamped = 0
		} else if clamped >= arr.arrLen {
			clamped = arr.arrLen - 1
		}
		return arr.arrConstEls[clamped]
	}
	if arr.arrElemFn != nil {
		return arr.arrElemFn(a, blk, idxConst, hasConst)
	}
	a.useLeaves(blk, arr.arrDynLfs)
	if arr.shape.Elem != nil {
		return makeZeroLeafAbsFromShape(*arr.shape.Elem)
	}
	return lcaAbsVal{kind: KindFloat, shape: ScalarShape(KindFloat)}
}

func (a *lcaAnalyzer) materializeAbs(v lcaAbsVal, blk *lcaBlockNode) lcaAbsVal {
	switch v.kind {
	case KindArray:
		if !v.arrComputed || v.arrLen <= 0 || v.shape.Elem == nil {
			return v
		}
		elemSh := DefaultConcreteShape(*v.shape.Elem)
		stride := a.comp.flatSlots(elemSh)
		if stride == 0 {
			return v
		}
		if a.comp.target == TargetMetal && v.arrLen*stride > maxMetalMatArrayWords {
			return v
		}
		prevLoop := a.inLoopDepth
		a.inLoopDepth++
		el := a.evalArrayElem(v, blk, 0, false)
		a.useAllLeaves(blk, el)
		a.inLoopDepth = prevLoop
		out := makeZeroLeafAbsFromShape(ArrayShape(v.arrLen, elemSh))
		out.arrComputed = false
		return out
	case KindPair:
		l := a.materializeAbs(*v.left, blk)
		r := a.materializeAbs(*v.right, blk)
		sh := PairShape(l.shape, r.shape)
		sh.TupleArity = v.shape.TupleArity
		return lcaAbsVal{kind: KindPair, shape: sh, left: &l, right: &r}
	case KindShape:
		flds := make([]lcaAbsVal, len(v.fields))
		for i, f := range v.fields {
			flds[i] = a.materializeAbs(f, blk)
		}
		return lcaAbsVal{kind: KindShape, shape: v.shape, fields: flds}
	}
	return v
}

func (a *lcaAnalyzer) coerceAbsToShape(v lcaAbsVal, target Shape, blk *lcaBlockNode) lcaAbsVal {
	if v.kind == KindFloatLit && IsFloatKind(target.Kind) {
		if target.Kind == KindFloatLit {
			return v
		}
		a.useAllLeaves(blk, v)
		return lcaAbsVal{kind: target.Kind, shape: ScalarShape(target.Kind)}
	}
	if v.kind != target.Kind {
		a.failed = true
		return makeZeroLeafAbsFromShape(target)
	}
	switch v.kind {
	case KindPair:
		if v.left == nil || v.right == nil || target.Left == nil || target.Right == nil {
			a.failed = true
			return makeZeroLeafAbsFromShape(target)
		}
		l := a.coerceAbsToShape(*v.left, *target.Left, blk)
		r := a.coerceAbsToShape(*v.right, *target.Right, blk)
		out := PairShape(l.shape, r.shape)
		out.TupleArity = target.TupleArity
		if out.TupleArity == 0 {
			out.TupleArity = v.shape.TupleArity
		}
		return lcaAbsVal{kind: KindPair, shape: out, left: &l, right: &r}
	case KindShape:
		if len(v.fields) != len(target.SlotShapes) {
			a.failed = true
			return makeZeroLeafAbsFromShape(target)
		}
		flds := make([]lcaAbsVal, len(v.fields))
		for i := range v.fields {
			flds[i] = a.coerceAbsToShape(v.fields[i], target.SlotShapes[i], blk)
		}
		return lcaAbsVal{kind: KindShape, shape: target, fields: flds}
	case KindArray:
		if v.shape.Equal(target) || target.Elem == nil {
			return v
		}
		src := v
		elemTarget := *target.Elem
		return lcaAbsVal{
			kind:        KindArray,
			shape:       ArrayShape(src.arrLen, elemTarget),
			arrLen:      src.arrLen,
			arrComputed: true,
			arrTaint:    src.arrTaint,
			arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
				el := an.evalArrayElem(src, b, idxConst, hasConst)
				return an.coerceAbsToShape(el, elemTarget, b)
			},
		}
	}
	return v
}

func absTuple(elems []lcaAbsVal) lcaAbsVal {
	cur := elems[len(elems)-1]
	for i := len(elems) - 2; i >= 0; i-- {
		l, r := elems[i], cur
		sh := PairShape(l.shape, r.shape)
		sh.TupleArity = len(elems) - i
		cur = lcaAbsVal{kind: KindPair, shape: sh, left: &l, right: &r}
	}
	return cur
}

func (a *lcaAnalyzer) constructShapeAbs(shapeName string, args []lcaAbsVal, blk *lcaBlockNode) lcaAbsVal {
	sd, ok := a.comp.shapes[shapeName]
	if !ok || len(args) != len(sd.Slots) {
		a.failed = true
		return lcaAbsVal{}
	}
	argShapes := make([]Shape, len(args))
	for i, av := range args {
		if av.kind == KindQuot {
			a.failed = true
			return lcaAbsVal{}
		}
		argShapes[i] = av.shape
	}
	sh, err := ConstructNominalShape(a.comp.shapes, sd, argShapes)
	if err != nil {
		a.failed = true
		return lcaAbsVal{}
	}
	cp := make([]lcaAbsVal, len(args))
	for i, av := range args {
		cp[i] = a.coerceAbsToShape(av, sh.SlotShapes[i], blk)
	}
	return lcaAbsVal{kind: KindShape, shape: sh, fields: cp}
}

func (a *lcaAnalyzer) execQuot(q lcaAbsVal, args []lcaAbsVal, blk *lcaBlockNode) lcaAbsVal {
	if q.kind != KindQuot || len(args) != len(q.quotParams) {
		a.failed = true
		return lcaAbsVal{}
	}
	bVars := make(map[string]lcaAbsVal, len(q.quotCapt)+len(args))
	for k, v := range q.quotCapt {
		bVars[k] = v
	}
	for i, p := range q.quotParams {
		av := args[i]
		if av.kind != KindQuot && countVarReadsInRemaining(p, q.quotBody.Assigns, q.quotBody.Result) > 1 {
			av = a.materializeAbs(av, blk)
		}
		bVars[p] = av
	}
	bEnv := &lcaAbsEnv{
		vars:    bVars,
		hasSelf: q.quotHasSelf,
	}
	if q.quotHasSelf && q.quotSelf != nil {
		bEnv.self = *q.quotSelf
	}
	return a.evalBody(q.quotBody, bEnv, blk)
}

func (a *lcaAnalyzer) evalBody(body ast.Body, env *lcaAbsEnv, blk *lcaBlockNode) lcaAbsVal {
	if a.failed {
		return lcaAbsVal{}
	}
	if a.depth > 256 {
		a.failed = true
		return lcaAbsVal{}
	}
	a.depth++
	defer func() { a.depth-- }()

	localVars := make(map[string]lcaAbsVal, len(env.vars)+len(body.Temps))
	for k, v := range env.vars {
		localVars[k] = v
	}
	localEnv := &lcaAbsEnv{
		vars:    localVars,
		hasSelf: env.hasSelf,
		self:    env.self,
	}

	multiReads := computeBodyAssignMultiRead(body)
	for idx, asgn := range body.Assigns {
		val := a.evalExpr(asgn.Value, localEnv, blk)
		if a.failed {
			return lcaAbsVal{}
		}
		if len(asgn.TuplePat) > 0 {
			if val.kind == KindShape {
				a.failed = true
				return lcaAbsVal{}
			}
			cur := val
			tm := multiReads.tupleMulti[idx]
			for i := 0; i < len(asgn.TuplePat)-1; i++ {
				if cur.kind != KindPair || cur.left == nil || cur.right == nil {
					a.failed = true
					return lcaAbsVal{}
				}
				item := *cur.left
				if item.kind != KindQuot && tm[i] {
					item = a.materializeAbs(item, blk)
				}
				localEnv.vars[asgn.TuplePat[i]] = item
				cur = *cur.right
			}
			lastIdx := len(asgn.TuplePat) - 1
			if cur.kind != KindQuot && tm[lastIdx] {
				cur = a.materializeAbs(cur, blk)
			}
			localEnv.vars[asgn.TuplePat[lastIdx]] = cur
		} else {
			if val.kind != KindQuot && multiReads.varMulti[idx] {
				val = a.materializeAbs(val, blk)
			}
			localEnv.vars[asgn.Var] = val
		}
	}
	return a.evalExpr(body.Result, localEnv, blk)
}

func (a *lcaAnalyzer) evalConstAbs(name string) lcaAbsVal {
	if sv, ok := a.comp.constCache[name]; ok {
		return symToLCAAbs(sv)
	}
	if kv, ok := a.comp.knownConsts[name]; ok {
		sh := DefaultConcreteShape(kv.Shape)
		out := makeZeroLeafAbsFromShape(sh)
		if sh.Kind == KindInt {
			out.hasConstInt = true
			out.constInt = kv.I32
		}
		return out
	}
	sv, err := a.comp.evalConst(name)
	if err != nil {
		a.failed = true
		return lcaAbsVal{}
	}
	return symToLCAAbs(sv)
}

func (a *lcaAnalyzer) evalExpr(e ast.Expr, env *lcaAbsEnv, blk *lcaBlockNode) lcaAbsVal {
	if a.failed {
		return lcaAbsVal{}
	}
	switch e.Kind {
	case ast.ExprInt:
		return lcaAbsVal{
			kind:        KindInt,
			shape:       ScalarShape(KindInt),
			hasConstInt: true,
			constInt:    int32(e.IntVal),
		}
	case ast.ExprFloat:
		return lcaAbsVal{kind: KindFloatLit, shape: ScalarShape(KindFloatLit)}
	case ast.ExprBool:
		return lcaAbsVal{kind: KindBool, shape: ScalarShape(KindBool)}
	case ast.ExprZeroCot:
		return lcaAbsVal{kind: KindZeroCot, shape: ScalarShape(KindZeroCot)}
	case ast.ExprSelf:
		if !env.hasSelf {
			a.failed = true
			return lcaAbsVal{}
		}
		return env.self
	case ast.ExprIdent:
		if e.IsConst {
			return a.evalConstAbs(e.Sym)
		}
		av, ok := env.vars[e.Sym]
		if !ok {
			a.failed = true
			return lcaAbsVal{}
		}
		return av
	case ast.ExprTuple:
		if len(e.Tuple) < 2 {
			a.failed = true
			return lcaAbsVal{}
		}
		elems := make([]lcaAbsVal, len(e.Tuple))
		for i, el := range e.Tuple {
			elems[i] = a.evalExpr(el, env, blk)
			if a.failed {
				return lcaAbsVal{}
			}
		}
		return absTuple(elems)
	case ast.ExprBlock:
		if e.BlockBody == nil {
			a.failed = true
			return lcaAbsVal{}
		}
		freeKeys := collectFreeVarsOrdered(*e.BlockBody, e.BlockPars)
		capt := make(map[string]lcaAbsVal, len(freeKeys))
		for _, k := range freeKeys {
			if v, ok := env.vars[k]; ok {
				if v.kind != KindQuot {
					v = a.materializeAbs(v, blk)
				}
				capt[k] = v
			}
		}
		q := lcaAbsVal{
			kind:        KindQuot,
			shape:       Shape{Kind: KindQuot},
			quotParams:  append([]string(nil), e.BlockPars...),
			quotBody:    *e.BlockBody,
			quotCapt:    capt,
			quotHasSelf: env.hasSelf,
		}
		if env.hasSelf {
			sv := env.self
			if sv.kind != KindQuot {
				sv = a.materializeAbs(sv, blk)
			}
			q.quotSelf = &sv
		}
		return q
	case ast.ExprSend:
		return a.evalSend(e, env, blk)
	}
	a.failed = true
	return lcaAbsVal{}
}

func (a *lcaAnalyzer) evalSelectPrec(e ast.Expr, env *lcaAbsEnv, blk *lcaBlockNode) lcaAbsVal {
	if len(e.Args) != 2 {
		a.failed = true
		return lcaAbsVal{}
	}
	var shapes []Shape
	if env.hasSelf && env.self.kind != KindQuot {
		shapes = append(shapes, env.self.shape)
	}
	for _, av := range env.vars {
		if av.kind != KindQuot {
			shapes = append(shapes, av.shape)
		}
	}
	if fk, ok := ambientConcreteFloatKind(shapes...); ok {
		armIdx := 0
		if fk == KindFloat64 {
			armIdx = 1
		}
		v := a.evalExpr(e.Args[armIdx], env, blk)
		if a.failed {
			return lcaAbsVal{}
		}
		if shapeHasFloatLit(v.shape) {
			return a.coerceAbsToShape(v, specializeShapeFloatLitsToKind(v.shape, fk), blk)
		}
		return v
	}
	prevLoop := a.inLoopDepth
	a.inLoopDepth++
	v32 := a.evalExpr(e.Args[0], env, blk)
	v64 := a.evalExpr(e.Args[1], env, blk)
	a.inLoopDepth = prevLoop
	if IsFloatKind(v32.kind) && IsFloatKind(v64.kind) {
		a.useAllLeaves(blk, v32)
		a.useAllLeaves(blk, v64)
		return lcaAbsVal{kind: KindFloatLit, shape: ScalarShape(KindFloatLit)}
	}
	return v32
}

func (a *lcaAnalyzer) mergeBranchAbs(
	parentBlk *lcaBlockNode,
	tVal lcaAbsVal, thenBlk *lcaBlockNode, tEmpty bool,
	fVal lcaAbsVal, elseBlk *lcaBlockNode, fEmpty bool,
) lcaAbsVal {
	dialect := corpusDialect(a.comp.corpus)
	var mergeRec func(tv, fv lcaAbsVal, allowPromote bool) lcaAbsVal
	mergeRec = func(tv, fv lcaAbsVal, allowPromote bool) lcaAbsVal {
		if tv.kind == KindQuot || fv.kind == KindQuot {
			a.failed = true
			return lcaAbsVal{}
		}
		if allowPromote && (IsFloatKind(tv.kind) || tv.kind == KindInt) && (IsFloatKind(fv.kind) || fv.kind == KindInt) &&
			(tv.kind == KindInt || fv.kind == KindInt) && tv.kind != fv.kind {
			_, fk, _, _, err := resolveBinaryNumericKind(dialect, tv.kind, fv.kind, ast.OpIf)
			if err != nil {
				a.failed = true
				return lcaAbsVal{}
			}
			a.useAllLeaves(thenBlk, tv)
			a.useAllLeaves(elseBlk, fv)
			return lcaAbsVal{kind: fk, shape: ScalarShape(fk)}
		}
		uShape, ok := UnifyShapes(tv.shape, fv.shape)
		if !ok {
			a.failed = true
			return lcaAbsVal{}
		}
		tv = a.coerceAbsToShape(tv, uShape, thenBlk)
		fv = a.coerceAbsToShape(fv, uShape, elseBlk)
		switch tv.kind {
		case KindZeroCot:
			return lcaAbsVal{kind: KindZeroCot, shape: uShape}
		case KindPair:
			l := mergeRec(*tv.left, *fv.left, false)
			r := mergeRec(*tv.right, *fv.right, false)
			sh := PairShape(l.shape, r.shape)
			sh.TupleArity = tv.shape.TupleArity
			if sh.TupleArity == 0 {
				sh.TupleArity = fv.shape.TupleArity
			}
			return lcaAbsVal{kind: KindPair, shape: sh, left: &l, right: &r}
		case KindShape:
			flds := make([]lcaAbsVal, len(tv.fields))
			for i := range tv.fields {
				flds[i] = mergeRec(tv.fields[i], fv.fields[i], false)
			}
			return lcaAbsVal{kind: KindShape, shape: tv.shape, fields: flds}
		case KindArray:
			storeShape := tv.shape
			if shapeHasFloatLit(storeShape) {
				storeShape = promoteFloatLitsToF64Shape(storeShape)
			}
			stride := 0
			if storeShape.Elem != nil {
				stride = a.comp.flatSlots(*storeShape.Elem)
			}
			arrLen := tv.arrLen
			if arrLen <= 0 {
				arrLen = storeShape.ArrayLen
			}
			if a.comp.target == TargetMetal && tEmpty && fEmpty && (arrLen <= 0 || arrLen*stride > maxMetalMatArrayWords) {
				tCopy, fCopy := tv, fv
				return lcaAbsVal{
					kind:        KindArray,
					shape:       uShape,
					arrLen:      arrLen,
					arrSymbolic: tv.arrSymbolic,
					arrComputed: true,
					arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
						te := an.evalArrayElem(tCopy, b, idxConst, hasConst)
						fe := an.evalArrayElem(fCopy, b, idxConst, hasConst)
						an.useAllLeaves(b, te)
						an.useAllLeaves(b, fe)
						if uShape.Elem != nil {
							return makeZeroLeafAbsFromShape(*uShape.Elem)
						}
						return lcaAbsVal{}
					},
				}
			}
			a.useAllLeaves(thenBlk, tv)
			a.useAllLeaves(elseBlk, fv)
			out := makeZeroLeafAbsFromShape(uShape)
			out.arrComputed = false
			return out
		default:
			if tv.single != nil && tv.single == fv.single {
				return tv
			}
			a.useAllLeaves(thenBlk, tv)
			a.useAllLeaves(elseBlk, fv)
			return lcaAbsVal{kind: uShape.Kind, shape: uShape}
		}
	}
	_ = parentBlk
	return mergeRec(tVal, fVal, true)
}

func (a *lcaAnalyzer) evalSend(e ast.Expr, env *lcaAbsEnv, blk *lcaBlockNode) lcaAbsVal {
	if e.EffectiveOp() == ast.OpSelectPrec {
		return a.evalSelectPrec(e, env, blk)
	}
	args := make([]lcaAbsVal, len(e.Args))
	for i, argExpr := range e.Args {
		args[i] = a.evalExpr(argExpr, env, blk)
		if a.failed {
			return lcaAbsVal{}
		}
	}

	switch e.SendKind {
	case ast.SendShapeCtor:
		callArgs := args
		if len(e.ArgNames) > 0 {
			sd, ok := a.comp.shapes[e.TargetShape]
			if !ok {
				a.failed = true
				return lcaAbsVal{}
			}
			slotNames := make([]string, len(sd.Slots))
			for i, sl := range sd.Slots {
				slotNames[i] = sl.Name
			}
			reordered, rErr := ast.ReorderNamedArgs(slotNames, args, e.ArgNames, e.TargetShape)
			if rErr != nil {
				a.failed = true
				return lcaAbsVal{}
			}
			callArgs = reordered
		}
		return a.constructShapeAbs(e.TargetShape, callArgs, blk)
	case ast.SendShapeFromTuple:
		sd, ok := a.comp.shapes[e.TargetShape]
		if !ok || len(args) != 1 {
			a.failed = true
			return lcaAbsVal{}
		}
		k := len(sd.Slots)
		flds := make([]lcaAbsVal, k)
		cur := args[0]
		for i := 0; i < k-1; i++ {
			if cur.kind != KindPair || cur.left == nil || cur.right == nil {
				a.failed = true
				return lcaAbsVal{}
			}
			flds[i] = *cur.left
			cur = *cur.right
		}
		flds[k-1] = cur
		return a.constructShapeAbs(e.TargetShape, flds, blk)
	case ast.SendModuleMethod:
		mk := e.TargetModule + "." + e.Selector
		md, ok := a.comp.modMethods[mk]
		if !ok {
			a.failed = true
			return lcaAbsVal{}
		}
		callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
		if rErr != nil || len(callArgs) != len(md.Params) {
			a.failed = true
			return lcaAbsVal{}
		}
		mEnv := &lcaAbsEnv{vars: make(map[string]lcaAbsVal, len(md.Params))}
		for i, p := range md.Params {
			av := callArgs[i]
			if av.kind != KindQuot && countVarReadsInRemaining(p, md.Body.Assigns, md.Body.Result) > 1 {
				av = a.materializeAbs(av, blk)
			}
			mEnv.vars[p] = av
		}
		return a.evalBody(md.Body, mEnv, blk)
	}

	dialect := corpusDialect(a.comp.corpus)
	op := e.EffectiveOp()
	if op == ast.OpArrLit {
		if len(args) == 0 || args[0].kind == KindQuot {
			a.failed = true
			return lcaAbsVal{}
		}
		elemSh := args[0].shape
		for i := 1; i < len(args); i++ {
			if args[i].kind == KindQuot {
				a.failed = true
				return lcaAbsVal{}
			}
			u, ok := UnifyShapes(elemSh, args[i].shape)
			if !ok {
				a.failed = true
				return lcaAbsVal{}
			}
			elemSh = u
		}
		elems := make([]lcaAbsVal, len(args))
		for i, av := range args {
			ce := a.coerceAbsToShape(av, elemSh, blk)
			elems[i] = a.materializeAbs(ce, blk)
		}
		return lcaAbsVal{
			kind:        KindArray,
			shape:       ArrayShape(len(elems), elemSh),
			arrLen:      len(elems),
			arrConstEls: elems,
			arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
				if hasConst && idxConst >= 0 && idxConst < len(elems) {
					return elems[idxConst]
				}
				for _, el := range elems {
					an.useAllLeaves(b, el)
				}
				return makeZeroLeafAbsFromShape(elemSh)
			},
		}
	}

	if e.Receiver == nil {
		a.failed = true
		return lcaAbsVal{}
	}
	recv := a.evalExpr(*e.Receiver, env, blk)
	if a.failed {
		return lcaAbsVal{}
	}

	if op == ast.OpTupleProj {
		if _, err := ProjectTupleShape(recv.shape, e.TupleIdx); err != nil {
			a.failed = true
			return lcaAbsVal{}
		}
		arity := EffectiveTupleArity(recv.shape)
		cur := recv
		for step := 1; step < e.TupleIdx; step++ {
			if cur.right == nil {
				a.failed = true
				return lcaAbsVal{}
			}
			cur = *cur.right
		}
		if e.TupleIdx < arity {
			if cur.left == nil {
				a.failed = true
				return lcaAbsVal{}
			}
			return *cur.left
		}
		return cur
	}

	effSel := e.EffectiveSelector(dialect)
	if recv.kind == KindShape {
		if op == ast.OpCopy {
			sd, ok := a.comp.shapes[recv.shape.ShapeName]
			if !ok || len(e.Keywords) != len(args) {
				a.failed = true
				return lcaAbsVal{}
			}
			nextFlds := make([]lcaAbsVal, len(sd.Slots))
			copy(nextFlds, recv.fields)
			for i, kw := range e.Keywords {
				idx := recv.shape.SlotIndex(kw)
				if idx < 0 {
					a.failed = true
					return lcaAbsVal{}
				}
				nextFlds[idx] = args[i]
			}
			return a.constructShapeAbs(sd.Name, nextFlds, blk)
		}
		if effSel != "" && op != ast.OpToF32 && op != ast.OpToF64 && op != ast.OpSolves {
			if idx := recv.shape.SlotIndex(effSel); idx >= 0 && len(args) == 0 {
				return recv.fields[idx]
			}
		}
		if op == ast.OpAsTuple && len(args) == 0 && len(recv.fields) >= 2 {
			return absTuple(recv.fields)
		}
		if (op == ast.OpEq || op == ast.OpNe) && effSel != "" {
			recvType := recv.shape.ReceiverTypeName()
			if md, ok := a.comp.corpus.LookupInstanceMethod(recvType, effSel); ok {
				callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
				if rErr != nil {
					a.failed = true
					return lcaAbsVal{}
				}
				return a.evalInstanceMethod(md, recv, callArgs, blk)
			}
		}
	}

	if op != ast.OpNone {
		if handled, res := a.tryEvalPrimitive(recv, op, args, blk); handled {
			return res
		}
	}

	recvType := recv.shape.ReceiverTypeName()
	if effSel != "" {
		if md, ok := a.comp.corpus.LookupInstanceMethod(recvType, effSel); ok {
			callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
			if rErr != nil {
				a.failed = true
				return lcaAbsVal{}
			}
			return a.evalInstanceMethod(md, recv, callArgs, blk)
		}
	}

	a.failed = true
	return lcaAbsVal{}
}

func (a *lcaAnalyzer) evalInstanceMethod(md ast.MethodDecl, recv lcaAbsVal, callArgs []lcaAbsVal, blk *lcaAbsNodeAlias) lcaAbsVal {
	if len(callArgs) != len(md.Params) {
		a.failed = true
		return lcaAbsVal{}
	}
	selfVal := recv
	if selfVal.kind != KindQuot && countSelfReadsInBody(md.Body) > 1 {
		selfVal = a.materializeAbs(selfVal, blk)
	}
	mEnv := &lcaAbsEnv{
		vars:    make(map[string]lcaAbsVal, len(md.Params)),
		hasSelf: true,
		self:    selfVal,
	}
	for i, p := range md.Params {
		av := callArgs[i]
		if av.kind != KindQuot && countVarReadsInRemaining(p, md.Body.Assigns, md.Body.Result) > 1 {
			av = a.materializeAbs(av, blk)
		}
		mEnv.vars[p] = av
	}
	return a.evalBody(md.Body, mEnv, blk)
}

type lcaAbsNodeAlias = lcaBlockNode

func (a *lcaAnalyzer) castAbsFloatPrec(v lcaAbsVal, toF64 bool, topLevel bool, blk *lcaBlockNode) lcaAbsVal {
	newShape, err := CastShapeFloatPrecDialect(corpusDialect(a.comp.corpus), a.comp.shapes, v.shape, toF64, topLevel)
	if err != nil {
		a.failed = true
		return lcaAbsVal{}
	}
	var conv func(cur lcaAbsVal, sh Shape, isTop bool) lcaAbsVal
	conv = func(cur lcaAbsVal, sh Shape, isTop bool) lcaAbsVal {
		switch cur.kind {
		case KindFloat, KindFloat64, KindFloatLit:
			a.useAllLeaves(blk, cur)
			return lcaAbsVal{kind: sh.Kind, shape: sh}
		case KindInt:
			if isTop && IsFloatKind(sh.Kind) {
				a.useAllLeaves(blk, cur)
				return lcaAbsVal{kind: sh.Kind, shape: sh}
			}
			return cur
		case KindPair:
			l := conv(*cur.left, *sh.Left, false)
			r := conv(*cur.right, *sh.Right, false)
			return lcaAbsVal{kind: KindPair, shape: sh, left: &l, right: &r}
		case KindShape:
			flds := make([]lcaAbsVal, len(cur.fields))
			for i, fv := range cur.fields {
				flds[i] = conv(fv, sh.SlotShapes[i], false)
			}
			return lcaAbsVal{kind: KindShape, shape: sh, fields: flds}
		case KindArray:
			src := cur
			elSh := *sh.Elem
			return lcaAbsVal{
				kind:        KindArray,
				shape:       sh,
				arrLen:      src.arrLen,
				arrComputed: true,
				arrTaint:    src.arrTaint,
				arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
					el := an.evalArrayElem(src, b, idxConst, hasConst)
					return conv(el, elSh, false)
				},
			}
		default:
			return cur
		}
	}
	return conv(v, newShape, topLevel)
}

func (a *lcaAnalyzer) tryEvalPrimitive(recv lcaAbsVal, op ast.PrimOp, args []lcaAbsVal, blk *lcaBlockNode) (bool, lcaAbsVal) {
	dialect := corpusDialect(a.comp.corpus)
	if (op == ast.OpToF32 || op == ast.OpToF64) && len(args) == 0 {
		return true, a.castAbsFloatPrec(recv, op == ast.OpToF64, true, blk)
	}
	if recv.kind == KindQuot {
		if op == ast.OpApplyQuot || op == ast.OpAt {
			return true, a.execQuot(recv, args, blk)
		}
	}
	if op == ast.OpSolves && len(args) == 2 {
		closureVal := args[1]
		var capShapes []Shape
		for _, cv := range closureVal.quotCapt {
			capShapes = append(capShapes, cv.shape)
		}
		if closureVal.quotHasSelf && closureVal.quotSelf != nil {
			capShapes = append(capShapes, closureVal.quotSelf.shape)
		}
		_, _, unifiedX, err := ValidateSolvesShape(dialect, recv.shape, args[0].shape, true, capShapes...)
		if err != nil {
			a.failed = true
			return true, lcaAbsVal{}
		}
		xCoerced := a.coerceAbsToShape(recv, unifiedX, blk)
		xMat := a.materializeAbs(xCoerced, blk)
		a.useAllLeaves(blk, xMat)
		a.useAllLeaves(blk, args[0])
		prevLoop := a.inLoopDepth
		a.inLoopDepth++
		res := a.execQuot(closureVal, []lcaAbsVal{makeZeroLeafAbsFromShape(unifiedX)}, blk)
		a.useAllLeaves(blk, res)
		a.inLoopDepth = prevLoop
		return true, makeZeroLeafAbsFromShape(unifiedX)
	}

	if IsFloatKind(recv.kind) || recv.kind == KindInt {
		switch op {
		case ast.OpAdd, ast.OpSub, ast.OpMul, ast.OpDiv:
			if len(args) != 1 || (!IsFloatKind(args[0].kind) && args[0].kind != KindInt) {
				a.failed = true
				return true, lcaAbsVal{}
			}
			isInt, fk, _, _, err := resolveBinaryNumericKind(dialect, recv.kind, args[0].kind, op)
			if err != nil {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, recv)
			a.useAllLeaves(blk, args[0])
			if isInt {
				out := lcaAbsVal{kind: KindInt, shape: ScalarShape(KindInt)}
				if op != ast.OpDiv && recv.hasConstInt && args[0].hasConstInt && len(recv.leaves) == 0 && len(args[0].leaves) == 0 {
					out.hasConstInt = true
					switch op {
					case ast.OpAdd:
						out.constInt = int32(uint32(recv.constInt) + uint32(args[0].constInt))
					case ast.OpSub:
						out.constInt = int32(uint32(recv.constInt) - uint32(args[0].constInt))
					case ast.OpMul:
						out.constInt = int32(uint32(recv.constInt) * uint32(args[0].constInt))
					}
				}
				return true, out
			}
			return true, lcaAbsVal{kind: fk, shape: ScalarShape(fk)}
		case ast.OpMod:
			if len(args) != 1 {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, recv)
			a.useAllLeaves(blk, args[0])
			return true, lcaAbsVal{kind: KindInt, shape: ScalarShape(KindInt)}
		case ast.OpNeg:
			a.useAllLeaves(blk, recv)
			if recv.kind == KindInt {
				out := lcaAbsVal{kind: KindInt, shape: ScalarShape(KindInt)}
				if recv.hasConstInt && len(recv.leaves) == 0 {
					out.hasConstInt = true
					out.constInt = int32(-uint32(recv.constInt))
				}
				return true, out
			}
			return true, lcaAbsVal{kind: recv.kind, shape: ScalarShape(recv.kind)}
		case ast.OpSin, ast.OpCos, ast.OpExp, ast.OpSqrt, ast.OpLn, ast.OpRsqrt:
			a.useAllLeaves(blk, recv)
			fk, _, _ := unaryFloatKindAndCost(recv.kind)
			return true, lcaAbsVal{kind: fk, shape: ScalarShape(fk)}
		case ast.OpAtan2:
			if len(args) != 1 {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, recv)
			a.useAllLeaves(blk, args[0])
			fk := KindFloatLit
			if recv.kind != KindInt || args[0].kind != KindInt {
				var err error
				_, fk, _, _, err = resolveBinaryNumericKind(dialect, recv.kind, args[0].kind, ast.OpAtan2)
				if err != nil {
					a.failed = true
					return true, lcaAbsVal{}
				}
			}
			return true, lcaAbsVal{kind: fk, shape: ScalarShape(fk)}
		case ast.OpFloorI32, ast.OpToI32:
			a.useAllLeaves(blk, recv)
			return true, lcaAbsVal{kind: KindInt, shape: ScalarShape(KindInt)}
		case ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe:
			if len(args) != 1 {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, recv)
			a.useAllLeaves(blk, args[0])
			return true, lcaAbsVal{kind: KindBool, shape: ScalarShape(KindBool)}
		case ast.OpIota:
			a.useAllLeaves(blk, recv)
			if !recv.hasConstInt || recv.constInt < 1 {
				a.failed = true
				return true, lcaAbsVal{}
			}
			n := int(recv.constInt)
			return true, makeZeroLeafAbsFromShape(ArrayShape(n, ScalarShape(KindInt)))
		}
	}

	if recv.kind == KindBool {
		switch op {
		case ast.OpEq, ast.OpNe, ast.OpAnd, ast.OpOr:
			if len(args) != 1 {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, recv)
			a.useAllLeaves(blk, args[0])
			return true, lcaAbsVal{kind: KindBool, shape: ScalarShape(KindBool)}
		case ast.OpNot:
			a.useAllLeaves(blk, recv)
			return true, lcaAbsVal{kind: KindBool, shape: ScalarShape(KindBool)}
		case ast.OpSelect:
			if len(args) != 2 {
				a.failed = true
				return true, lcaAbsVal{}
			}
			uShape, ok := unifySelectShapes(args[0].shape, args[1].shape)
			if !ok {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, recv)
			a.useAllLeaves(blk, args[0])
			a.useAllLeaves(blk, args[1])
			return true, makeZeroLeafAbsFromShape(uShape)
		case ast.OpIf:
			if len(args) != 2 || args[0].kind != KindQuot || args[1].kind != KindQuot {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, recv)
			if a.inLoopDepth > 0 {
				tVal := a.execQuot(args[0], nil, blk)
				fVal := a.execQuot(args[1], nil, blk)
				return true, a.mergeBranchAbs(blk, tVal, blk, false, fVal, blk, false)
			}
			beforeCount := len(a.orderedLeaves)
			thenBlk := a.newChildBlock(blk)
			tVal := a.execQuot(args[0], nil, thenBlk)
			tEmpty := len(thenBlk.children) == 0 && len(a.orderedLeaves) == beforeCount

			beforeElse := len(a.orderedLeaves)
			elseBlk := a.newChildBlock(blk)
			fVal := a.execQuot(args[1], nil, elseBlk)
			fEmpty := len(elseBlk.children) == 0 && len(a.orderedLeaves) == beforeElse
			return true, a.mergeBranchAbs(blk, tVal, thenBlk, tEmpty, fVal, elseBlk, fEmpty)
		}
	}

	if recv.kind == KindArray {
		if recv.arrSymbolic && op != ast.OpSize && op != ast.OpAt {
			a.failed = true
			return true, lcaAbsVal{}
		}
		switch op {
		case ast.OpSize:
			a.useLeaves(blk, recv.arrTaint)
			return true, lcaAbsVal{kind: KindInt, shape: ScalarShape(KindInt)}
		case ast.OpAt:
			if len(args) != 1 {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, args[0])
			hasC := !recv.arrSymbolic && args[0].hasConstInt && len(args[0].leaves) == 0
			return true, a.evalArrayElem(recv, blk, int(args[0].constInt), hasC)
		case ast.OpRotate:
			if len(args) != 1 {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, args[0])
			n := recv.arrLen
			src := recv
			if args[0].hasConstInt && len(args[0].leaves) == 0 && n > 0 {
				totalK := ((int(args[0].constInt) % n) + n) % n
				var rotConst []lcaAbsVal
				if len(src.arrConstEls) == n {
					rotConst = make([]lcaAbsVal, n)
					for i := 0; i < n; i++ {
						rotConst[i] = src.arrConstEls[(i+totalK)%n]
					}
				}
				return true, lcaAbsVal{
					kind:        KindArray,
					shape:       recv.shape,
					arrLen:      n,
					arrComputed: src.arrComputed,
					arrConstEls: rotConst,
					arrDynLfs:   src.arrDynLfs,
					arrTaint:    src.arrTaint,
					arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
						if hasConst {
							return an.evalArrayElem(src, b, (idxConst+totalK)%n, true)
						}
						return an.evalArrayElem(src, b, 0, false)
					},
				}
			}
			return true, lcaAbsVal{
				kind:        KindArray,
				shape:       recv.shape,
				arrLen:      n,
				arrComputed: src.arrComputed,
				arrTaint:    src.arrTaint,
				arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, _ int, _ bool) lcaAbsVal {
					return an.evalArrayElem(src, b, 0, false)
				},
			}
		case ast.OpSlice:
			if len(args) != 2 || !args[0].hasConstInt || !args[1].hasConstInt {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, args[0])
			a.useAllLeaves(blk, args[1])
			start, dropEnd := int(args[0].constInt), int(args[1].constInt)
			if start < 0 || dropEnd < 0 || start >= recv.arrLen || dropEnd >= recv.arrLen-start {
				a.failed = true
				return true, lcaAbsVal{}
			}
			newLen := recv.arrLen - start - dropEnd
			src := recv
			elemSh := ScalarShape(KindFloat)
			if recv.shape.Elem != nil {
				elemSh = *recv.shape.Elem
			}
			var slConst []lcaAbsVal
			if len(src.arrConstEls) == src.arrLen {
				slConst = append([]lcaAbsVal(nil), src.arrConstEls[start:start+newLen]...)
			}
			return true, lcaAbsVal{
				kind:        KindArray,
				shape:       ArrayShape(newLen, elemSh),
				arrLen:      newLen,
				arrComputed: src.arrComputed,
				arrConstEls: slConst,
				arrDynLfs:   src.arrDynLfs,
				arrTaint:    src.arrTaint,
				arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
					if hasConst {
						return an.evalArrayElem(src, b, idxConst+start, true)
					}
					return an.evalArrayElem(src, b, 0, false)
				},
			}
		case ast.OpUpdated:
			if len(args) != 2 || recv.shape.Elem == nil {
				a.failed = true
				return true, lcaAbsVal{}
			}
			uElem, ok := UnifyShapes(*recv.shape.Elem, args[1].shape)
			if !ok {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, args[0])
			outSh := ArrayShape(recv.arrLen, uElem)
			src := a.coerceAbsToShape(recv, outSh, blk)
			newMat := a.materializeAbs(a.coerceAbsToShape(args[1], uElem, blk), blk)
			n := recv.arrLen
			if args[0].hasConstInt && len(args[0].leaves) == 0 && n > 0 {
				k := int(args[0].constInt)
				return true, lcaAbsVal{
					kind:        KindArray,
					shape:       outSh,
					arrLen:      n,
					arrComputed: true,
					arrTaint:    src.arrTaint,
					arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
						if hasConst && k >= 0 && k < n {
							if idxConst == k {
								return newMat
							}
							return an.evalArrayElem(src, b, idxConst, true)
						}
						oldEl := an.evalArrayElem(src, b, 0, false)
						an.useAllLeaves(b, oldEl)
						an.useAllLeaves(b, newMat)
						return makeZeroLeafAbsFromShape(uElem)
					},
				}
			}
			return true, lcaAbsVal{
				kind:        KindArray,
				shape:       outSh,
				arrLen:      n,
				arrComputed: true,
				arrTaint:    src.arrTaint,
				arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, _ int, _ bool) lcaAbsVal {
					oldEl := an.evalArrayElem(src, b, 0, false)
					an.useAllLeaves(b, oldEl)
					an.useAllLeaves(b, newMat)
					return makeZeroLeafAbsFromShape(uElem)
				},
			}
		case ast.OpShift3D:
			if len(args) != 2 {
				a.failed = true
				return true, lcaAbsVal{}
			}
			a.useAllLeaves(blk, args[0])
			a.useAllLeaves(blk, args[1])
			src := recv
			return true, lcaAbsVal{
				kind:        KindArray,
				shape:       recv.shape,
				arrLen:      recv.arrLen,
				arrComputed: src.arrComputed,
				arrTaint:    src.arrTaint,
				arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, _ int, _ bool) lcaAbsVal {
					return an.evalArrayElem(src, b, 0, false)
				},
			}
		case ast.OpZip:
			if len(args) != 1 || args[0].kind != KindArray || recv.arrLen != args[0].arrLen || recv.shape.Elem == nil || args[0].shape.Elem == nil {
				a.failed = true
				return true, lcaAbsVal{}
			}
			srcA, srcB := recv, args[0]
			pairSh := TupleShape([]Shape{*srcA.shape.Elem, *srcB.shape.Elem})
			return true, lcaAbsVal{
				kind:        KindArray,
				shape:       ArrayShape(srcA.arrLen, pairSh),
				arrLen:      srcA.arrLen,
				arrComputed: srcA.arrComputed || srcB.arrComputed,
				arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
					ea := an.evalArrayElem(srcA, b, idxConst, hasConst)
					eb := an.evalArrayElem(srcB, b, idxConst, hasConst)
					return absTuple([]lcaAbsVal{ea, eb})
				},
			}
		case ast.OpMap:
			if len(args) != 1 || args[0].kind != KindQuot || recv.shape.Elem == nil {
				a.failed = true
				return true, lcaAbsVal{}
			}
			q := args[0]
			src := recv
			// Probe output shape without recording leaf uses (mirroring `checkpoint`/`restore` probe):
			probeSh := a.probeQuotOutShape(q, []Shape{*src.shape.Elem})
			if a.failed {
				return true, lcaAbsVal{}
			}
			return true, lcaAbsVal{
				kind:        KindArray,
				shape:       ArrayShape(src.arrLen, probeSh),
				arrLen:      src.arrLen,
				arrComputed: true,
				arrTaint:    src.arrTaint,
				arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
					prev := an.inLoopDepth
					an.inLoopDepth++
					el := an.evalArrayElem(src, b, idxConst, hasConst)
					out := an.execQuot(q, []lcaAbsVal{el}, b)
					an.inLoopDepth = prev
					return out
				},
			}
		case ast.OpWithMap:
			if len(args) != 2 || args[0].kind != KindArray || args[1].kind != KindQuot || recv.arrLen != args[0].arrLen || recv.shape.Elem == nil || args[0].shape.Elem == nil {
				a.failed = true
				return true, lcaAbsVal{}
			}
			srcA, srcB, q := recv, args[0], args[1]
			probeSh := a.probeQuotOutShape(q, []Shape{*srcA.shape.Elem, *srcB.shape.Elem})
			if a.failed {
				return true, lcaAbsVal{}
			}
			return true, lcaAbsVal{
				kind:        KindArray,
				shape:       ArrayShape(srcA.arrLen, probeSh),
				arrLen:      srcA.arrLen,
				arrComputed: true,
				arrElemFn: func(an *lcaAnalyzer, b *lcaBlockNode, idxConst int, hasConst bool) lcaAbsVal {
					prev := an.inLoopDepth
					an.inLoopDepth++
					ea := an.evalArrayElem(srcA, b, idxConst, hasConst)
					eb := an.evalArrayElem(srcB, b, idxConst, hasConst)
					out := an.execQuot(q, []lcaAbsVal{ea, eb}, b)
					an.inLoopDepth = prev
					return out
				},
			}
		case ast.OpFoldLeft, ast.OpScan:
			if len(args) != 2 || args[1].kind != KindQuot || recv.shape.Elem == nil {
				a.failed = true
				return true, lcaAbsVal{}
			}
			accInit, q := args[0], args[1]
			accSh := accInit.shape
			if shapeHasFloatLit(accSh) && recv.arrLen > 0 {
				pSh := a.probeQuotOutShape(q, []Shape{accSh, *recv.shape.Elem})
				if a.failed {
					return true, lcaAbsVal{}
				}
				u, ok := UnifyShapes(accSh, pSh)
				if !ok {
					a.failed = true
					return true, lcaAbsVal{}
				}
				accSh = u
			}
			accSh = DefaultConcreteShape(accSh)
			accCoerced := a.coerceAbsToShape(accInit, accSh, blk)
			a.useAllLeaves(blk, accCoerced)
			prev := a.inLoopDepth
			a.inLoopDepth++
			el := a.evalArrayElem(recv, blk, 0, false)
			stepOut := a.execQuot(q, []lcaAbsVal{makeZeroLeafAbsFromShape(accSh), el}, blk)
			a.useAllLeaves(blk, stepOut)
			a.inLoopDepth = prev
			if op == ast.OpFoldLeft {
				return true, makeZeroLeafAbsFromShape(accSh)
			}
			return true, makeZeroLeafAbsFromShape(ArrayShape(recv.arrLen, accSh))
		}
	}

	if (op == ast.OpEq || op == ast.OpNe) && len(args) == 1 && (recv.kind == KindPair || recv.kind == KindShape) {
		a.useAllLeaves(blk, recv)
		a.useAllLeaves(blk, args[0])
		return true, lcaAbsVal{kind: KindBool, shape: ScalarShape(KindBool)}
	}

	return false, lcaAbsVal{}
}

func (a *lcaAnalyzer) probeQuotOutShape(q lcaAbsVal, argShapes []Shape) Shape {
	if q.kind != KindQuot || len(argShapes) != len(q.quotParams) {
		a.failed = true
		return Shape{}
	}
	sub := &lcaAnalyzer{
		comp:        a.comp,
		inLoopDepth: 1,
		leafLCA:     map[int]*lcaBlockNode{},
	}
	dummyBlk := &lcaBlockNode{id: 1}
	dummyCapt := make(map[string]lcaAbsVal, len(q.quotCapt))
	for k, cv := range q.quotCapt {
		if cv.kind == KindQuot {
			dummyCapt[k] = cv
		} else {
			dummyCapt[k] = makeZeroLeafAbsFromShape(cv.shape)
		}
	}
	qClean := q
	qClean.quotCapt = dummyCapt
	if q.quotHasSelf && q.quotSelf != nil && q.quotSelf.kind != KindQuot {
		zs := makeZeroLeafAbsFromShape(q.quotSelf.shape)
		qClean.quotSelf = &zs
	}
	dummyArgs := make([]lcaAbsVal, len(argShapes))
	for i, sh := range argShapes {
		dummyArgs[i] = makeZeroLeafAbsFromShape(sh)
	}
	out := sub.execQuot(qClean, dummyArgs, dummyBlk)
	if sub.failed || out.kind == KindQuot {
		a.failed = true
		return Shape{}
	}
	return out.shape
}

func (c *compiler) analyzeLazyLeafLCAs(body ast.Body, env *symEnv) *lcaBlockNode {
	a := &lcaAnalyzer{
		comp:    c,
		leafLCA: map[int]*lcaBlockNode{},
	}
	rootBlk := a.newChildBlock(nil)
	aEnv := &lcaAbsEnv{
		vars:    make(map[string]lcaAbsVal, len(env.vars)),
		hasSelf: env.hasSelf,
	}
	if env.hasSelf {
		aEnv.self = symToLCAAbs(env.self)
	}
	for k, v := range env.vars {
		aEnv.vars[k] = symToLCAAbs(v)
	}
	resAbs := a.evalBody(body, aEnv, rootBlk)
	if a.failed {
		return nil
	}
	// If a lazy leaf was consumed inside `body` (e.g. inside an `if` arm) AND ALSO escapes
	// unforced in `body.Result` to the caller of `evalBody`, its LCA with the outer caller is `rootBlk`.
	// Leaves that were NEVER consumed inside `body` (e.g. `u.stencil6` constructor fields) remain unforced!
	var escaping []*lazySymLeaf
	collectEscapingAbsLeaves(resAbs, &escaping)
	for _, lf := range escaping {
		if prev, wasUsed := a.leafLCA[lf.id]; wasUsed {
			a.leafLCA[lf.id] = lcaOfBlocks(prev, rootBlk)
		}
	}
	for _, lf := range a.orderedLeaves {
		if tgt := a.leafLCA[lf.id]; tgt != nil {
			tgt.forceLeaves = append(tgt.forceLeaves, lf)
		}
	}
	return rootBlk
}
