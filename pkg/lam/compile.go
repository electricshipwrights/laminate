package lam

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// Target selects C99 CPU codegen or Apple Metal Shading Language (MSL) GPU compute shader codegen.
type Target int

const (
	TargetC Target = iota
	TargetMetal
)

// FlatCount returns the number of flat float32 ABI slots occupied by a Shape.
// Note: `KindZeroCot` occupies 0 slots!
func FlatCount(s Shape) int {
	switch s.Kind {
	case KindZeroCot:
		return 0
	case KindFloat, KindInt, KindBool:
		return 1
	case KindPair:
		return FlatCount(*s.Left) + FlatCount(*s.Right)
	case KindShape:
		sum := 0
		for _, sl := range s.SlotShapes {
			sum += FlatCount(sl)
		}
		return sum
	case KindArray:
		return s.ArrayLen * FlatCount(*s.Elem)
	default:
		return 0
	}
}

// FlattenValue serializes any Laminate data Value into flat float32 ABI slots.
func FlattenValue(v Value, dst *[]float32) {
	switch v.Kind {
	case KindZeroCot:
		// 0 slots
	case KindFloat:
		*dst = append(*dst, v.F32)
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

// UnflattenValue reconstructs a Laminate data Value of the given Shape from flat float32 ABI slots.
func UnflattenValue(s Shape, src []float32, offset *int) Value {
	switch s.Kind {
	case KindZeroCot:
		return ZeroCotVal()
	case KindFloat:
		v := src[*offset]
		*offset++
		return FloatVal(v)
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

// FlattenABIWords serializes any Laminate data Value into 32-bit ABI words (`uint32` bit-exact for `i32`,
// IEEE-754 binary32 bits for `f32`, and `1`/`0` for `bool`), preserving all 32 bits of `i32` values above `2^24`.
func FlattenABIWords(v Value, dst *[]uint32) {
	switch v.Kind {
	case KindZeroCot:
		// 0 slots
	case KindFloat:
		*dst = append(*dst, math.Float32bits(v.F32))
	case KindInt:
		*dst = append(*dst, uint32(v.I32))
	case KindBool:
		if v.Bool {
			*dst = append(*dst, 1)
		} else {
			*dst = append(*dst, 0)
		}
	case KindPair:
		FlattenABIWords(*v.Left, dst)
		FlattenABIWords(*v.Right, dst)
	case KindShape:
		for _, fv := range v.Fields {
			FlattenABIWords(fv, dst)
		}
	case KindArray:
		for _, el := range v.Elems {
			FlattenABIWords(el, dst)
		}
	}
}

// UnflattenABIWords reconstructs a Laminate data Value from 32-bit ABI words produced by compiled C99 or Metal kernels.
func UnflattenABIWords(s Shape, src []uint32, offset *int) Value {
	switch s.Kind {
	case KindZeroCot:
		return ZeroCotVal()
	case KindFloat:
		v := math.Float32frombits(src[*offset])
		*offset++
		return FloatVal(v)
	case KindInt:
		v := int32(src[*offset])
		*offset++
		return IntVal(v)
	case KindBool:
		v := src[*offset] != 0
		*offset++
		return BoolVal(v)
	case KindPair:
		l := UnflattenABIWords(*s.Left, src, offset)
		r := UnflattenABIWords(*s.Right, src, offset)
		pv, _ := PairVal(l, r)
		return pv
	case KindShape:
		fields := make([]Value, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fields[i] = UnflattenABIWords(sl, src, offset)
		}
		sv, _ := ShapeVal(s, fields)
		return sv
	case KindArray:
		elems := make([]Value, s.ArrayLen)
		for i := 0; i < s.ArrayLen; i++ {
			elems[i] = UnflattenABIWords(*s.Elem, src, offset)
		}
		av, _ := ArrayVal(elems)
		return av
	}
	return FloatVal(0)
}

// SymVal is a compile-time symbolic value during SROA + pull-array lowering.
// Tuples, nominal `shape`s, `ZeroCot`, lexical bindings, `rotate:`, `sliceFrom:dropLast:`, and `shift3d:by:`
// manipulate SymVal structures purely at compile time with zero runtime overhead.
type SymVal struct {
	Kind   Kind
	Shape  Shape
	Expr   string   // C/MSL SSA scalar expression for KindFloat, KindInt, KindBool
	Left   *SymVal  // KindPair
	Right  *SymVal  // KindPair
	Fields []SymVal // KindShape
	Arr    *SymArray

	// KindQuot (compile-time lexical block closure):
	QuotParams  []string
	QuotBody    ast.Body
	QuotCapt    map[string]SymVal
	QuotHasSelf bool
	QuotSelf    *SymVal
}

type scopedSymVal struct {
	scopeID int
	val     SymVal
}

type SymArray struct {
	Len        int
	ElemShape  Shape
	IsComputed bool // true if produced by collect:/with:collect: and not yet materialized
	ElemAt     func(c *compiler, idxExpr string) (SymVal, error)
	RotBase    *SymArray
	RotConst   int
	elemCache  map[string][]scopedSymVal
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
				if cc.isScopeActive(entries[i].scopeID) {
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

// MaxArrayLen is the largest array length (and flat ABI buffer size) Laminate accepts: generated C and Metal
// index arrays and buffers with 32-bit `int`.
const MaxArrayLen = math.MaxInt32

const (
	maxCStackScratchWords        = 8192
	maxMetalMatArrayWords        = 2048
	maxMetalOptionalScratchWords = 6144  // caps optional CSE pull-array materialization so mandatory buffers (e.g. `scan:into:`) keep budget
	maxMetalTotalScratchWords    = 16000 // 62.5 KB (stays within Apple Silicon Metal's 64 KB per-thread stack limit)
	maxCompiledSSATemps          = 65536
)

type compiler struct {
	target            Target
	corpus            *ast.Corpus
	shapes            map[string]ast.ShapeDecl
	consts            map[string]ast.ConstDecl
	constCache        map[string]SymVal
	constLines        []string
	nextConstID       int
	inConst           bool
	modMethods        map[string]ast.MethodDecl
	lines             []string
	indent            int
	nextID            int
	depth             int
	metalScratchWords int
	heapScopes        [][]string
	nextScopeID       int
	scopeStack        []int
	activeScopes      map[int]bool
	pureIdxCSE        map[string][]scopedSymVal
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
		pureIdxCSE:   map[string][]scopedSymVal{},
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
	id := c.nextScopeID
	c.nextScopeID++
	c.scopeStack = append(c.scopeStack, id)
	c.activeScopes[id] = true
}

func (c *compiler) popLexicalScope() {
	if len(c.scopeStack) <= 1 {
		return
	}
	top := c.scopeStack[len(c.scopeStack)-1]
	c.scopeStack = c.scopeStack[:len(c.scopeStack)-1]
	delete(c.activeScopes, top)
}

func (c *compiler) letPureIndex(expr string) SymVal {
	if entries := c.pureIdxCSE[expr]; len(entries) > 0 {
		for i := len(entries) - 1; i >= 0; i-- {
			if c.isScopeActive(entries[i].scopeID) {
				return entries[i].val
			}
		}
	}
	v := c.letScalar(KindInt, expr)
	c.pureIdxCSE[expr] = append(c.pureIdxCSE[expr], scopedSymVal{
		scopeID: c.currentScopeID(),
		val:     v,
	})
	return v
}

func (c *compiler) pushHeapScope() {
	c.heapScopes = append(c.heapScopes, nil)
}

func (c *compiler) popAndEmitHeapScope() {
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
	if len(c.heapScopes) <= 1 {
		return nil
	}
	top := c.heapScopes[len(c.heapScopes)-1]
	c.heapScopes = c.heapScopes[:len(c.heapScopes)-1]
	return top
}

func (c *compiler) allocLocalScratch(prefix string, elemCType string, totalWords int, caller string) (string, error) {
	if totalWords <= 0 {
		totalWords = 1
	}
	if c.target == TargetMetal {
		if totalWords > maxMetalTotalScratchWords {
			return "", fmt.Errorf("%s: local buffer of %d words exceeds Metal per-thread memory limit (%d words)",
				caller, totalWords, maxMetalTotalScratchWords)
		}
		if c.metalScratchWords+totalWords > maxMetalTotalScratchWords {
			return "", fmt.Errorf("%s: local buffer of %d words pushes total scratch (%d words) past Metal per-thread memory limit (%d words)",
				caller, totalWords, c.metalScratchWords+totalWords, maxMetalTotalScratchWords)
		}
		c.metalScratchWords += totalWords
		buf := c.fresh(prefix)
		c.emit("%s %s[%d];", elemCType, buf, totalWords)
		return buf, nil
	}
	buf := c.fresh(prefix)
	if totalWords <= maxCStackScratchWords {
		c.emit("%s %s[%d];", elemCType, buf, totalWords)
		return buf, nil
	}
	c.emit("%s* %s = (%s*)calloc(%d, sizeof(%s));", elemCType, buf, elemCType, totalWords, elemCType)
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

func (c *compiler) cType(k Kind) string {
	switch k {
	case KindFloat:
		return "float"
	case KindInt:
		return "int"
	case KindBool:
		return "bool"
	}
	return "float"
}

func (c *compiler) letScalar(k Kind, expr string) SymVal {
	v := c.fresh("v")
	c.emit("const %s %s = %s;", c.cType(k), v, expr)
	return SymVal{Kind: k, Shape: ScalarShape(k), Expr: v}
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

func (c *compiler) readFromImmutableBuf(bufExpr string, baseExpr string, s Shape) SymVal {
	switch s.Kind {
	case KindZeroCot:
		return SymVal{Kind: KindZeroCot, Shape: s}
	case KindFloat:
		return SymVal{Kind: KindFloat, Shape: s, Expr: fmt.Sprintf("%s[%s]", bufExpr, baseExpr)}
	case KindInt:
		if c.target == TargetMetal {
			return SymVal{Kind: KindInt, Shape: s, Expr: fmt.Sprintf("((device const int*)%s)[%s]", bufExpr, baseExpr)}
		}
		return SymVal{Kind: KindInt, Shape: s, Expr: fmt.Sprintf("lam_read_i32(%s, %s)", bufExpr, baseExpr)}
	case KindBool:
		if c.target == TargetMetal {
			return SymVal{Kind: KindBool, Shape: s, Expr: fmt.Sprintf("(((device const uint*)%s)[%s] != 0u)", bufExpr, baseExpr)}
		}
		return SymVal{Kind: KindBool, Shape: s, Expr: fmt.Sprintf("(lam_read_i32(%s, %s) != 0)", bufExpr, baseExpr)}
	case KindPair:
		l := c.readFromImmutableBuf(bufExpr, baseExpr, *s.Left)
		rOff := baseExpr
		if lFlat := FlatCount(*s.Left); lFlat > 0 {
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
			curOff += FlatCount(sl)
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: fields}
	case KindArray:
		stride := FlatCount(*s.Elem)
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
	case KindFloat:
		return c.letScalar(KindFloat, fmt.Sprintf("%s[%s]", bufExpr, baseExpr))
	case KindInt:
		if c.target == TargetMetal {
			return c.letScalar(KindInt, fmt.Sprintf("((thread const int*)%s)[%s]", bufExpr, baseExpr))
		}
		return c.letScalar(KindInt, fmt.Sprintf("lam_read_i32(%s, %s)", bufExpr, baseExpr))
	case KindBool:
		if c.target == TargetMetal {
			return c.letScalar(KindBool, fmt.Sprintf("(((thread const uint*)%s)[%s] != 0u)", bufExpr, baseExpr))
		}
		return c.letScalar(KindBool, fmt.Sprintf("(lam_read_i32(%s, %s) != 0)", bufExpr, baseExpr))
	case KindPair:
		l := c.readFromBuf(bufExpr, baseExpr, *s.Left)
		rOff := baseExpr
		if lFlat := FlatCount(*s.Left); lFlat > 0 {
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
			curOff += FlatCount(sl)
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: fields}
	case KindArray:
		stride := FlatCount(*s.Elem)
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
	switch v.Kind {
	case KindZeroCot:
		// 0 slots
	case KindFloat:
		c.emit("%s[%s] = %s;", bufExpr, baseExpr, v.Expr)
	case KindInt:
		if c.target == TargetMetal {
			addrSpace := "thread"
			if bufExpr == "out_buf" {
				addrSpace = "device"
			}
			c.emit("((%s int*)%s)[%s] = (%s);", addrSpace, bufExpr, baseExpr, v.Expr)
		} else {
			c.emit("lam_write_i32(%s, %s, %s);", bufExpr, baseExpr, v.Expr)
		}
	case KindBool:
		if c.target == TargetMetal {
			addrSpace := "thread"
			if bufExpr == "out_buf" {
				addrSpace = "device"
			}
			c.emit("((%s uint*)%s)[%s] = (%s) ? 1u : 0u;", addrSpace, bufExpr, baseExpr, v.Expr)
		} else {
			c.emit("lam_write_i32(%s, %s, (%s) ? 1 : 0);", bufExpr, baseExpr, v.Expr)
		}
	case KindPair:
		if err := c.writeToBuf(bufExpr, baseExpr, *v.Left); err != nil {
			return err
		}
		rOff := baseExpr
		if lFlat := FlatCount(v.Left.Shape); lFlat > 0 {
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
			curOff += FlatCount(fv.Shape)
		}
	case KindArray:
		stride := FlatCount(v.Arr.ElemShape)
		if stride == 0 {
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

func (c *compiler) materializeArray(v SymVal) (SymVal, error) {
	if v.Kind != KindArray || !v.Arr.IsComputed {
		return v, nil
	}
	n := v.Arr.Len
	elemShape := v.Arr.ElemShape
	stride := FlatCount(elemShape)
	if stride == 0 {
		return v, nil
	}
	totalWords := n * stride
	if c.target == TargetMetal {
		if totalWords > maxMetalMatArrayWords || c.metalScratchWords+totalWords > maxMetalOptionalScratchWords {
			return v, nil
		}
	}
	buf, err := c.allocLocalScratch("arr", "float", totalWords, "materializeArray")
	if err != nil {
		return SymVal{}, err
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
		return SymVal{}, err
	}
	if err := c.writeToBuf(buf, fmt.Sprintf("(%s * %d)", idx, stride), el); err != nil {
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		return SymVal{}, err
	}
	c.popAndEmitHeapScope()
	c.popLexicalScope()
	c.indent--
	c.emit("}")

	matArr := &SymArray{
		Len:        n,
		ElemShape:  elemShape,
		IsComputed: false,
		ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
			off := fmt.Sprintf("((%s) * %d)", idxExpr, stride)
			return cc.readFromBuf(buf, off, elemShape), nil
		},
	}
	return SymVal{Kind: KindArray, Shape: v.Shape, Arr: matArr}, nil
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
		return SymVal{Kind: KindPair, Shape: v.Shape, Left: &l, Right: &r}, nil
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

func flattenScalars(v SymVal, out *[]SymVal) {
	switch v.Kind {
	case KindFloat, KindInt, KindBool:
		*out = append(*out, v)
	case KindPair:
		flattenScalars(*v.Left, out)
		flattenScalars(*v.Right, out)
	case KindShape:
		for _, fv := range v.Fields {
			flattenScalars(fv, out)
		}
	}
}

func unflattenScalars(s Shape, vars []string, kinds []Kind, idx *int) SymVal {
	switch s.Kind {
	case KindZeroCot:
		return SymVal{Kind: KindZeroCot, Shape: s}
	case KindFloat, KindInt, KindBool:
		v := SymVal{Kind: kinds[*idx], Shape: s, Expr: vars[*idx]}
		*idx++
		return v
	case KindPair:
		l := unflattenScalars(*s.Left, vars, kinds, idx)
		r := unflattenScalars(*s.Right, vars, kinds, idx)
		return SymVal{Kind: KindPair, Shape: s, Left: &l, Right: &r}
	case KindShape:
		fields := make([]SymVal, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fields[i] = unflattenScalars(sl, vars, kinds, idx)
		}
		return SymVal{Kind: KindShape, Shape: s, Fields: fields}
	}
	return SymVal{}
}

func (c *compiler) asF32Expr(v SymVal) string {
	if v.Kind == KindFloat {
		return v.Expr
	}
	return fmt.Sprintf("((float)(%s))", v.Expr)
}

func (c *compiler) symSelect(condExpr string, tVal, fVal SymVal) (SymVal, error) {
	if tVal.Kind == KindQuot || fVal.Kind == KindQuot {
		return SymVal{}, fmt.Errorf("compile select:else: cannot select over block closures")
	}
	if (tVal.Kind == KindFloat || tVal.Kind == KindInt) && (fVal.Kind == KindFloat || fVal.Kind == KindInt) {
		if tVal.Kind == KindInt && fVal.Kind == KindInt {
			return c.letScalar(KindInt, fmt.Sprintf("((%s) ? (%s) : (%s))", condExpr, tVal.Expr, fVal.Expr)), nil
		}
		return c.letScalar(KindFloat, fmt.Sprintf("((%s) ? %s : %s)", condExpr, c.asF32Expr(tVal), c.asF32Expr(fVal))), nil
	}
	if !tVal.Shape.Equal(fVal.Shape) || tVal.Kind == KindArray || shapeHasArray(tVal.Shape) {
		return SymVal{}, fmt.Errorf("compile select:else: mismatched or non-register types %s vs %s",
			tVal.Shape.String(), fVal.Shape.String())
	}
	switch tVal.Kind {
	case KindZeroCot:
		return tVal, nil
	case KindBool:
		return c.letScalar(KindBool, fmt.Sprintf("((%s) ? (%s) : (%s))", condExpr, tVal.Expr, fVal.Expr)), nil
	case KindPair:
		l, err := c.symSelect(condExpr, *tVal.Left, *fVal.Left)
		if err != nil {
			return SymVal{}, err
		}
		r, err := c.symSelect(condExpr, *tVal.Right, *fVal.Right)
		if err != nil {
			return SymVal{}, err
		}
		return SymVal{Kind: KindPair, Shape: tVal.Shape, Left: &l, Right: &r}, nil
	case KindShape:
		fields := make([]SymVal, len(tVal.Fields))
		for i := range tVal.Fields {
			sf, err := c.symSelect(condExpr, tVal.Fields[i], fVal.Fields[i])
			if err != nil {
				return SymVal{}, err
			}
			fields[i] = sf
		}
		return SymVal{Kind: KindShape, Shape: tVal.Shape, Fields: fields}, nil
	default:
		return SymVal{}, fmt.Errorf("compile select:else: unsupported shape %s", tVal.Shape.String())
	}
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
		cur = SymVal{
			Kind:  KindPair,
			Shape: PairShape(l.Shape, r.Shape),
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

func (c *compiler) evalBody(body ast.Body, env *symEnv) (SymVal, error) {
	if c.depth > 256 {
		return SymVal{}, fmt.Errorf("compile depth exceeded (possible cycle)")
	}
	c.depth++
	defer func() { c.depth-- }()

	localVars := make(map[string]SymVal, len(env.vars)+len(body.Temps))
	for k, v := range env.vars {
		localVars[k] = v
	}
	localEnv := &symEnv{
		vars:    localVars,
		hasSelf: env.hasSelf,
		self:    env.self,
	}

	for idx, asgn := range body.Assigns {
		val, err := c.evalExpr(asgn.Value, localEnv)
		if err != nil {
			return SymVal{}, err
		}
		if len(asgn.TuplePat) > 0 {
			if val.Kind == KindShape {
				return SymVal{}, fmt.Errorf("cannot destructure nominal shape %s with '{ ... } :='; use slot readers or 'asTuple'",
					val.Shape.ShapeName)
			}
			cur := val
			for i := 0; i < len(asgn.TuplePat)-1; i++ {
				if cur.Kind != KindPair {
					return SymVal{}, fmt.Errorf("tuple destructuring '{ %s } :=' expected Tuple, got %s",
						strings.Join(asgn.TuplePat, ". "), val.Shape.String())
				}
				item := *cur.Left
				if item.Kind != KindQuot && countVarReadsInRemaining(asgn.TuplePat[i], body.Assigns[idx+1:], body.Result) > 1 {
					item, err = c.materializeData(item)
					if err != nil {
						return SymVal{}, err
					}
				}
				localEnv.vars[asgn.TuplePat[i]] = item
				cur = *cur.Right
			}
			lastVar := asgn.TuplePat[len(asgn.TuplePat)-1]
			if cur.Kind != KindQuot && countVarReadsInRemaining(lastVar, body.Assigns[idx+1:], body.Result) > 1 {
				cur, err = c.materializeData(cur)
				if err != nil {
					return SymVal{}, err
				}
			}
			localEnv.vars[lastVar] = cur
		} else {
			if val.Kind != KindQuot && countVarReadsInRemaining(asgn.Var, body.Assigns[idx+1:], body.Result) > 1 {
				val, err = c.materializeData(val)
				if err != nil {
					return SymVal{}, err
				}
			}
			localEnv.vars[asgn.Var] = val
		}
	}
	return c.evalExpr(body.Result, localEnv)
}

func (c *compiler) evalConst(name string) (SymVal, error) {
	if sv, ok := c.constCache[name]; ok {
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

func (c *compiler) evalExpr(e ast.Expr, env *symEnv) (SymVal, error) {
	if c.nextID > maxCompiledSSATemps {
		return SymVal{}, fmt.Errorf("compile: kernel exceeded SSA expansion budget (%d temporaries); split multi-stage large-array chains across a lam pipeline schedule", maxCompiledSSATemps)
	}
	switch e.Kind {
	case ast.ExprInt:
		return SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: fmtI32Literal(int32(e.IntVal))}, nil
	case ast.ExprFloat:
		return SymVal{Kind: KindFloat, Shape: ScalarShape(KindFloat), Expr: fmtF32Literal(float32(e.FloatVal))}, nil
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
		free := map[string]bool{}
		collectFreeVarsInBody(*e.BlockBody, e.BlockPars, free)
		capt := make(map[string]SymVal, len(free))
		for k := range free {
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
	slotNames := make([]string, len(sd.Slots))
	slotShapes := make([]Shape, len(sd.Slots))
	dimBindings := map[string]int{}
	for i, sl := range sd.Slots {
		av := args[i]
		if err := checkSymMatchesSlotType(shapeName, sl.Name, sl.Type, av, dimBindings); err != nil {
			return SymVal{}, err
		}
		slotNames[i] = sl.Name
		slotShapes[i] = av.Shape
	}
	var typeArgs []string
	for _, dp := range sd.DimParams {
		if n, ok := dimBindings[dp]; ok {
			typeArgs = append(typeArgs, strconv.Itoa(n))
		}
	}
	sh := NominalShape(shapeName, typeArgs, slotNames, slotShapes)
	cp := make([]SymVal, len(args))
	copy(cp, args)
	return SymVal{Kind: KindShape, Shape: sh, Fields: cp}, nil
}

func checkSymMatchesSlotType(shapeName, slotName string, ty ast.TypeExpr, v SymVal, dimBindings map[string]int) error {
	if v.Kind == KindQuot {
		return fmt.Errorf("shape %s slot %q cannot hold a block closure", shapeName, slotName)
	}
	return checkShapeMatchesSlotType(shapeName, slotName, ty, v.Shape, dimBindings)
}

func checkShapeMatchesSlotType(shapeName, slotName string, ty ast.TypeExpr, sh Shape, dimBindings map[string]int) error {
	switch ty.Kind {
	case ast.TypeBuiltin:
		switch ty.Name {
		case "Float", "f32":
			if sh.Kind != KindFloat {
				return fmt.Errorf("shape %s slot %q expects Float (f32), got %s", shapeName, slotName, sh.String())
			}
		case "f64":
			return fmt.Errorf("f64 precision lands in Phase 1 Step 2")
		case "i32":
			if sh.Kind != KindInt {
				return fmt.Errorf("shape %s slot %q expects i32, got %s", shapeName, slotName, sh.String())
			}
		case "bool":
			if sh.Kind != KindBool {
				return fmt.Errorf("shape %s slot %q expects bool, got %s", shapeName, slotName, sh.String())
			}
		case "ZeroCot":
			if sh.Kind != KindZeroCot {
				return fmt.Errorf("shape %s slot %q expects ZeroCot, got %s", shapeName, slotName, sh.String())
			}
		}
	case ast.TypeNamed:
		if sh.Kind != KindShape || sh.ShapeName != ty.Name {
			return fmt.Errorf("shape %s slot %q expects %s, got %s", shapeName, slotName, ty.Name, sh.String())
		}
	case ast.TypeTuple:
		cur := sh
		for i := 0; i < len(ty.Tuple)-1; i++ {
			if cur.Kind != KindPair || cur.Left == nil || cur.Right == nil {
				return fmt.Errorf("shape %s slot %q expects %s, got %s", shapeName, slotName, ast.FormatTypeExpr(ty), sh.String())
			}
			if err := checkShapeMatchesSlotType(shapeName, slotName, ty.Tuple[i], *cur.Left, dimBindings); err != nil {
				return err
			}
			cur = *cur.Right
		}
		return checkShapeMatchesSlotType(shapeName, slotName, ty.Tuple[len(ty.Tuple)-1], cur, dimBindings)
	case ast.TypeArray:
		if sh.Kind != KindArray {
			return fmt.Errorf("shape %s slot %q expects %s, got %s", shapeName, slotName, ast.FormatTypeExpr(ty), sh.String())
		}
		if len(ty.Dim.Atoms) == 1 {
			atom := ty.Dim.Atoms[0]
			if litN, err := strconv.Atoi(atom); err == nil {
				if sh.ArrayLen != litN {
					return fmt.Errorf("shape %s slot %q expects length %d, got %d", shapeName, slotName, litN, sh.ArrayLen)
				}
			} else if dimBindings != nil {
				if prev, exists := dimBindings[atom]; exists && prev != sh.ArrayLen {
					return fmt.Errorf("shape %s dimension %s mismatch: %d vs %d", shapeName, atom, prev, sh.ArrayLen)
				}
				dimBindings[atom] = sh.ArrayLen
			}
		}
		if ty.Elem != nil && sh.Elem != nil {
			return checkShapeMatchesSlotType(shapeName, slotName, *ty.Elem, *sh.Elem, dimBindings)
		}
	}
	return nil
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

func (c *compiler) evalSend(e ast.Expr, env *symEnv) (SymVal, error) {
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
		return c.constructShapeSym(e.TargetShape, args)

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
		mEnv := &symEnv{vars: make(map[string]SymVal, len(md.Params))}
		for i, p := range md.Params {
			av := args[i]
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

	recv, err := c.evalExpr(*e.Receiver, env)
	if err != nil {
		return SymVal{}, err
	}

	// 1. Synthesized shape slot readers & `asTuple` (0 SSA ops!)
	if recv.Kind == KindShape {
		if idx := recv.Shape.SlotIndex(e.Selector); idx >= 0 && len(args) == 0 {
			return recv.Fields[idx], nil
		}
		if e.Selector == "asTuple" && len(args) == 0 && len(recv.Fields) >= 2 {
			return symTuple(recv.Fields)
		}
	}

	// 2. Built-in primitives
	if handled, res, primErr := c.tryCompilePrimitive(recv, e.Selector, args); handled {
		return res, primErr
	}

	// 3. User `Type >> selector` instance methods via §3.1 trait lookup chain
	recvType := recv.Shape.ReceiverTypeName()
	if md, ok := c.corpus.LookupInstanceMethod(recvType, e.Selector); ok {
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
			av := args[i]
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

	return SymVal{}, fmt.Errorf("compile: receiver %s (%s) does not understand %q",
		recvType, recv.Shape.String(), e.Selector)
}

func (c *compiler) tryCompilePrimitive(recv SymVal, sel string, args []SymVal) (bool, SymVal, error) {
	if (sel == "f32" || sel == "f64") && len(args) == 0 {
		return true, SymVal{}, fmt.Errorf("precision cast %q is not yet supported in Phase 1 Step 1 (lands in Step 2)", sel)
	}

	if recv.Kind == KindQuot {
		switch sel {
		case "value", "value:", "value:value:":
			res, err := c.execBlock(recv, args, sel)
			return true, res, err
		}
	}

	if recv.Kind == KindFloat || recv.Kind == KindInt {
		switch sel {
		case "+", "-", "*":
			b := args[0]
			if b.Kind != KindFloat && b.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%s >> %s expects Float or Int, got %s; write scalar-shape operations on the shape (e.g. 'v scale: s')",
					recv.Shape.ReceiverTypeName(), sel, b.Shape.String())
			}
			if recv.Kind == KindInt && b.Kind == KindInt {
				if av, ok1 := parseConstI32Expr(recv.Expr); ok1 {
					if bv, ok2 := parseConstI32Expr(b.Expr); ok2 {
						var rv int32
						switch sel {
						case "+":
							rv = int32(uint32(av) + uint32(bv))
						case "-":
							rv = int32(uint32(av) - uint32(bv))
						case "*":
							rv = int32(uint32(av) * uint32(bv))
						}
						return true, SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: fmtI32Literal(rv)}, nil
					}
				}
				return true, c.letScalar(KindInt, fmt.Sprintf("((int)((unsigned int)(%s) %s (unsigned int)(%s)))", recv.Expr, sel, b.Expr)), nil
			}
			return true, c.letScalar(KindFloat, fmt.Sprintf("(%s %s %s)", c.asF32Expr(recv), sel, c.asF32Expr(b))), nil

		case "/":
			b := args[0]
			if b.Kind != KindFloat && b.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%s >> / expects Float or Int, got %s", recv.Shape.ReceiverTypeName(), b.Shape.String())
			}
			if recv.Kind == KindInt && b.Kind == KindInt {
				return true, c.letScalar(KindInt, fmt.Sprintf("euclid_div(%s, %s)", recv.Expr, b.Expr)), nil
			}
			if c.target == TargetC {
				return true, c.letScalar(KindFloat, fmt.Sprintf("lam_fdiv(%s, %s)", c.asF32Expr(recv), c.asF32Expr(b))), nil
			}
			return true, c.letScalar(KindFloat, fmt.Sprintf("(%s / %s)", c.asF32Expr(recv), c.asF32Expr(b))), nil

		case "%":
			b := args[0]
			if recv.Kind != KindInt || b.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%%: expected i32 operands, got %s and %s", recv.Shape.String(), b.Shape.String())
			}
			return true, c.letScalar(KindInt, fmt.Sprintf("euclid_mod(%s, %s)", recv.Expr, b.Expr)), nil

		case "negated":
			if recv.Kind == KindInt {
				if av, ok := parseConstI32Expr(recv.Expr); ok {
					return true, SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: fmtI32Literal(int32(-uint32(av)))}, nil
				}
				return true, c.letScalar(KindInt, fmt.Sprintf("((int)(-(unsigned int)(%s)))", recv.Expr)), nil
			}
			return true, c.letScalar(KindFloat, fmt.Sprintf("(-(%s))", recv.Expr)), nil

		case "sin", "cos", "exp":
			fn := sel + "f"
			if c.target == TargetMetal {
				fn = sel
			}
			return true, c.letScalar(KindFloat, fmt.Sprintf("%s(%s)", fn, c.asF32Expr(recv))), nil

		case "sqrt":
			if c.target == TargetC {
				return true, c.letScalar(KindFloat, fmt.Sprintf("lam_sqrt(%s)", c.asF32Expr(recv))), nil
			}
			return true, c.letScalar(KindFloat, fmt.Sprintf("sqrt(max(0.0f, %s))", c.asF32Expr(recv))), nil

		case "=", "~=", "<", ">", "<=", ">=":
			b := args[0]
			if b.Kind != KindFloat && b.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("%s: expected numeric right-hand operand, got %s", sel, b.Shape.String())
			}
			op := sel
			switch op {
			case "=":
				op = "=="
			case "~=":
				op = "!="
			}
			if recv.Kind == KindInt && b.Kind == KindInt {
				return true, c.letScalar(KindBool, fmt.Sprintf("((%s) %s (%s))", recv.Expr, op, b.Expr)), nil
			}
			return true, c.letScalar(KindBool, fmt.Sprintf("(%s %s %s)", c.asF32Expr(recv), op, c.asF32Expr(b))), nil

		case "iota":
			n, err := strconv.Atoi(recv.Expr)
			if recv.Kind != KindInt || err != nil || n < 1 {
				return true, SymVal{}, fmt.Errorf("iota: length must be a positive compile-time integer constant")
			}
			idxArr := &SymArray{
				Len:        n,
				ElemShape:  ScalarShape(KindInt),
				IsComputed: false,
				ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
					return SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: fmt.Sprintf("(%s)", idxExpr)}, nil
				},
			}
			return true, SymVal{Kind: KindArray, Shape: ArrayShape(n, ScalarShape(KindInt)), Arr: idxArr}, nil
		}
	}

	if recv.Kind == KindBool {
		switch sel {
		case "=", "~=":
			b := args[0]
			if b.Kind != KindBool {
				return true, SymVal{}, fmt.Errorf("%s on Bool expects Bool, got %s", sel, b.Shape.String())
			}
			op := "=="
			if sel == "~=" {
				op = "!="
			}
			return true, c.letScalar(KindBool, fmt.Sprintf("((%s) %s (%s))", recv.Expr, op, b.Expr)), nil
		case "not":
			return true, c.letScalar(KindBool, fmt.Sprintf("(!(%s))", recv.Expr)), nil
		case "&":
			if args[0].Kind != KindBool {
				return true, SymVal{}, fmt.Errorf("& expects Bool, got %s", args[0].Shape.String())
			}
			return true, c.letScalar(KindBool, fmt.Sprintf("((%s) && (%s))", recv.Expr, args[0].Expr)), nil
		case "|":
			if args[0].Kind != KindBool {
				return true, SymVal{}, fmt.Errorf("| expects Bool, got %s", args[0].Shape.String())
			}
			return true, c.letScalar(KindBool, fmt.Sprintf("((%s) || (%s))", recv.Expr, args[0].Expr)), nil
		case "select:else:":
			res, err := c.symSelect(recv.Expr, args[0], args[1])
			return true, res, err
		case "ifTrue:ifFalse:":
			res, err := c.compileBranch(recv, args[0], args[1])
			return true, res, err
		}
	}

	if recv.Kind == KindArray {
		switch sel {
		case "length":
			return true, SymVal{Kind: KindInt, Shape: ScalarShape(KindInt), Expr: strconv.Itoa(recv.Arr.Len)}, nil

		case "at:":
			idxV := args[0]
			if idxV.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("at: expected i32 index, got %s", idxV.Shape.String())
			}
			var checkedIdx SymVal
			if c.target == TargetC {
				checkedIdx = c.letScalar(KindInt, fmt.Sprintf("lam_check_at(%s, %d)", idxV.Expr, recv.Arr.Len))
			} else {
				checkedIdx = c.letScalar(KindInt, fmt.Sprintf("lam_clamp_at(%s, %d)", idxV.Expr, recv.Arr.Len))
			}
			el, err := recv.Arr.ElemAt(c, checkedIdx.Expr)
			return true, el, err

		case "rotate:":
			kV := args[0]
			if kV.Kind != KindInt {
				return true, SymVal{}, fmt.Errorf("rotate: expected i32 offset, got %s", kV.Shape.String())
			}
			src := recv.Arr
			n := src.Len
			if kConst, isConst := parseConstI32Expr(kV.Expr); isConst && n > 0 {
				base := src
				totalK := ((int(kConst) % n) + n) % n
				if src.RotBase != nil && src.RotBase.Len == n {
					base = src.RotBase
					totalK = ((src.RotConst + totalK) % n + n) % n
				}
				if totalK == 0 {
					return true, SymVal{Kind: KindArray, Shape: recv.Shape, Arr: base}, nil
				}
				rot := &SymArray{
					Len:        n,
					ElemShape:  src.ElemShape,
					IsComputed: base.IsComputed,
					RotBase:    base,
					RotConst:   totalK,
					ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
						rVar := cc.letPureIndex(fmt.Sprintf("euclid_mod((%s) + %d, %d)", idxExpr, totalK, n))
						return base.ElemAt(cc, rVar.Expr)
					},
				}
				return true, SymVal{Kind: KindArray, Shape: recv.Shape, Arr: rot}, nil
			}
			kBound := c.letScalar(KindInt, kV.Expr)
			rot := &SymArray{
				Len:        n,
				ElemShape:  src.ElemShape,
				IsComputed: src.IsComputed,
				ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
					rVar := cc.letPureIndex(fmt.Sprintf("euclid_mod((%s) + (%s), %d)", idxExpr, kBound.Expr, n))
					return src.ElemAt(cc, rVar.Expr)
				},
			}
			return true, SymVal{Kind: KindArray, Shape: recv.Shape, Arr: rot}, nil

		case "sliceFrom:dropLast:":
			startV, dropEndV := args[0], args[1]
			start, err1 := strconv.Atoi(startV.Expr)
			dropEnd, err2 := strconv.Atoi(dropEndV.Expr)
			if startV.Kind != KindInt || dropEndV.Kind != KindInt || err1 != nil || err2 != nil {
				return true, SymVal{}, fmt.Errorf("sliceFrom:dropLast: bounds must be compile-time integer constants")
			}
			src := recv.Arr
			if start < 0 || dropEnd < 0 || start >= src.Len || dropEnd >= src.Len-start {
				return true, SymVal{}, fmt.Errorf("sliceFrom:dropLast: invalid bounds start=%d drop=%d for len=%d", start, dropEnd, src.Len)
			}
			newLen := src.Len - start - dropEnd
			sl := &SymArray{
				Len:        newLen,
				ElemShape:  src.ElemShape,
				IsComputed: src.IsComputed,
				ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
					sIdx := fmt.Sprintf("((%s) + %d)", idxExpr, start)
					return src.ElemAt(cc, sIdx)
				},
			}
			return true, SymVal{Kind: KindArray, Shape: ArrayShape(newLen, src.ElemShape), Arr: sl}, nil

		case "shift3d:by:":
			unpackSymI3 := func(v SymVal, label string) (string, string, string, error) {
				if v.Kind == KindPair && v.Left.Kind == KindInt && v.Right.Kind == KindPair &&
					v.Right.Left.Kind == KindInt && v.Right.Right.Kind == KindInt {
					return v.Left.Expr, v.Right.Left.Expr, v.Right.Right.Expr, nil
				}
				return "", "", "", fmt.Errorf("shift3d:by: %s must be { i32. i32. i32 }, got %s", label, v.Shape.String())
			}
			nxE, nyE, nzE, err := unpackSymI3(args[0], "dims")
			if err != nil {
				return true, SymVal{}, err
			}
			dxE, dyE, dzE, err := unpackSymI3(args[1], "delta")
			if err != nil {
				return true, SymVal{}, err
			}
			src := recv.Arr
			nxC, errX := strconv.Atoi(nxE)
			nyC, errY := strconv.Atoi(nyE)
			nzC, errZ := strconv.Atoi(nzE)
			var nxSafe, nySafe, nzSafe string
			if errX == nil && errY == nil && errZ == nil {
				if nxC <= 0 || nyC <= 0 || nzC <= 0 || nxC > src.Len || nyC > src.Len/nxC || nxC*nyC*nzC != src.Len {
					return true, SymVal{}, fmt.Errorf("shift3d:by: dims (%d, %d, %d) != array length %d", nxC, nyC, nzC, src.Len)
				}
				nxSafe, nySafe, nzSafe = nxE, nyE, nzE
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
				if c.target == TargetC {
					c.emit("if (!%s) lam_trap(\"shift3d:by: invalid dims\");", validV.Expr)
					nxSafe, nySafe, nzSafe = nxV.Expr, nyV.Expr, nzV.Expr
				} else {
					nxSafe = c.letScalar(KindInt, fmt.Sprintf("(%s ? %s : %d)", validV.Expr, nxV.Expr, src.Len)).Expr
					nySafe = c.letScalar(KindInt, fmt.Sprintf("(%s ? %s : 1)", validV.Expr, nyV.Expr)).Expr
					nzSafe = c.letScalar(KindInt, fmt.Sprintf("(%s ? %s : 1)", validV.Expr, nzV.Expr)).Expr
				}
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
			sh3 := &SymArray{
				Len:        src.Len,
				ElemShape:  src.ElemShape,
				IsComputed: src.IsComputed,
				ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
					idxVar := cc.letScalar(KindInt, idxExpr)
					izExpr := fmt.Sprintf("((%s) %% (%s))", idxVar.Expr, nzSafe)
					iyExpr := fmt.Sprintf("(((%s) / (%s)) %% (%s))", idxVar.Expr, nzSafe, nySafe)
					ixExpr := fmt.Sprintf("((%s) / ((%s) * (%s)))", idxVar.Expr, nySafe, nzSafe)

					szExpr := izExpr
					if dzSafe != "0" {
						szExpr = fmt.Sprintf("euclid_mod(%s + (%s), %s)", izExpr, dzSafe, nzSafe)
					}
					syExpr := iyExpr
					if dySafe != "0" {
						syExpr = fmt.Sprintf("euclid_mod(%s + (%s), %s)", iyExpr, dySafe, nySafe)
					}
					sxExpr := ixExpr
					if dxSafe != "0" {
						sxExpr = fmt.Sprintf("euclid_mod(%s + (%s), %s)", ixExpr, dxSafe, nxSafe)
					}
					sIdx := cc.letScalar(KindInt, fmt.Sprintf("(((%s) * (%s) + (%s)) * (%s) + (%s))", sxExpr, nySafe, syExpr, nzSafe, szExpr))
					return src.ElemAt(cc, sIdx.Expr)
				},
			}
			return true, SymVal{Kind: KindArray, Shape: recv.Shape, Arr: sh3}, nil

		case "collect:":
			q := args[0]
			srcArr := recv.Arr
			savedLines := c.lines
			savedID := c.nextID
			savedScratch := c.metalScratchWords
			c.pushLexicalScope()
			c.pushHeapScope()
			probeEl, err := srcArr.ElemAt(c, "0")
			if err != nil {
				c.heapScopes = c.heapScopes[:len(c.heapScopes)-1]
				c.popLexicalScope()
				return true, SymVal{}, err
			}
			probeOut, err := c.execBlock(q, []SymVal{probeEl}, "collect:")
			c.heapScopes = c.heapScopes[:len(c.heapScopes)-1]
			c.popLexicalScope()
			if err != nil {
				return true, SymVal{}, err
			}
			if probeOut.Kind == KindQuot {
				return true, SymVal{}, fmt.Errorf("collect: block cannot return a block closure")
			}
			outElemShape := probeOut.Shape
			c.lines = savedLines
			c.nextID = savedID
			c.metalScratchWords = savedScratch

			mapped := newComputedSymArray(srcArr.Len, outElemShape, func(cc *compiler, idxExpr string) (SymVal, error) {
				el, err := srcArr.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				return cc.execBlock(q, []SymVal{el}, "collect:")
			})
			return true, SymVal{Kind: KindArray, Shape: ArrayShape(srcArr.Len, outElemShape), Arr: mapped}, nil

		case "with:collect:":
			bV, q := args[0], args[1]
			if bV.Kind != KindArray || recv.Arr.Len != bV.Arr.Len {
				return true, SymVal{}, fmt.Errorf("with:collect: expected two equal-length arrays")
			}
			srcA, srcB := recv.Arr, bV.Arr
			savedLines := c.lines
			savedID := c.nextID
			savedScratch := c.metalScratchWords
			c.pushLexicalScope()
			c.pushHeapScope()
			pA, err := srcA.ElemAt(c, "0")
			if err != nil {
				c.heapScopes = c.heapScopes[:len(c.heapScopes)-1]
				c.popLexicalScope()
				return true, SymVal{}, err
			}
			pB, err := srcB.ElemAt(c, "0")
			if err != nil {
				c.heapScopes = c.heapScopes[:len(c.heapScopes)-1]
				c.popLexicalScope()
				return true, SymVal{}, err
			}
			probeOut, err := c.execBlock(q, []SymVal{pA, pB}, "with:collect:")
			c.heapScopes = c.heapScopes[:len(c.heapScopes)-1]
			c.popLexicalScope()
			if err != nil {
				return true, SymVal{}, err
			}
			if probeOut.Kind == KindQuot {
				return true, SymVal{}, fmt.Errorf("with:collect: block cannot return a block closure")
			}
			outElemShape := probeOut.Shape
			c.lines = savedLines
			c.nextID = savedID
			c.metalScratchWords = savedScratch

			zipped := newComputedSymArray(srcA.Len, outElemShape, func(cc *compiler, idxExpr string) (SymVal, error) {
				ea, err := srcA.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				eb, err := srcB.ElemAt(cc, idxExpr)
				if err != nil {
					return SymVal{}, err
				}
				return cc.execBlock(q, []SymVal{ea, eb}, "with:collect:")
			})
			return true, SymVal{Kind: KindArray, Shape: ArrayShape(srcA.Len, outElemShape), Arr: zipped}, nil

		case "inject:into:":
			res, err := c.compileReduce(recv, args[0], args[1])
			return true, res, err

		case "scan:into:":
			res, err := c.compileScan(recv, args[0], args[1])
			return true, res, err
		}
	}

	return false, SymVal{}, nil
}

func (c *compiler) compileBranch(cond, tQ, fQ SymVal) (SymVal, error) {
	if tQ.Kind != KindQuot || fQ.Kind != KindQuot || len(tQ.QuotParams) != 0 || len(fQ.QuotParams) != 0 {
		return SymVal{}, fmt.Errorf("compile ifTrue:ifFalse: expects two 0-parameter blocks")
	}

	savedLines := c.lines
	c.lines = nil
	c.indent++
	c.pushLexicalScope()
	c.pushHeapScope()
	tVal, err := c.execBlock(tQ, nil, "ifTrue:ifFalse:")
	if err != nil {
		c.popHeapScope()
		c.popLexicalScope()
		c.indent--
		c.lines = savedLines
		return SymVal{}, err
	}
	// The arm's result may be backed by its heap buffers, and the phi
	// assignments below read it, so the frees go after those assignments.
	tHeap := c.popHeapScope()
	c.popLexicalScope()
	tLines := c.lines

	c.lines = nil
	c.pushLexicalScope()
	c.pushHeapScope()
	fVal, err := c.execBlock(fQ, nil, "ifTrue:ifFalse:")
	if err != nil {
		c.popHeapScope()
		c.popLexicalScope()
		c.indent--
		c.lines = savedLines
		return SymVal{}, err
	}
	fHeap := c.popHeapScope()
	c.popLexicalScope()
	fLines := c.lines
	c.indent--
	c.lines = savedLines

	canStreamLazyArray := c.target == TargetMetal && len(tLines) == 0 && len(fLines) == 0 && len(tHeap) == 0 && len(fHeap) == 0
	return c.mergeEvaluatedBranch(cond.Expr, tVal, tLines, tHeap, fVal, fLines, fHeap, canStreamLazyArray)
}

func (c *compiler) mergeEvaluatedBranch(
	condExpr string,
	tVal SymVal, tLines []string, tHeap []string,
	fVal SymVal, fLines []string, fHeap []string,
	canStreamLazyArray bool,
) (SymVal, error) {
	var condBound string
	var tAssigns, fAssigns []string
	usedLazyStream := false
	var mergeSym func(tv, fv SymVal, allowPromote bool) (SymVal, error)
	mergeSym = func(tv, fv SymVal, allowPromote bool) (SymVal, error) {
		if tv.Kind == KindQuot || fv.Kind == KindQuot {
			return SymVal{}, fmt.Errorf("ifTrue:ifFalse: block closure cannot cross branch boundary")
		}
		if allowPromote && (tv.Kind == KindFloat || tv.Kind == KindInt) && (fv.Kind == KindFloat || fv.Kind == KindInt) && tv.Kind != fv.Kind {
			pv := c.fresh("phi")
			c.emit("float %s;", pv)
			tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pv, c.asF32Expr(tv)))
			fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pv, c.asF32Expr(fv)))
			return SymVal{Kind: KindFloat, Shape: ScalarShape(KindFloat), Expr: pv}, nil
		}
		if !tv.Shape.Equal(fv.Shape) {
			return SymVal{}, fmt.Errorf("ifTrue:ifFalse: arm return type mismatch %s vs %s", tv.Shape.String(), fv.Shape.String())
		}
		switch tv.Kind {
		case KindZeroCot:
			return tv, nil
		case KindArray:
			if tv.Arr == fv.Arr {
				return tv, nil
			}
			stride := FlatCount(tv.Arr.ElemShape)
			if stride == 0 {
				return tv, nil
			}
			totalWords := tv.Arr.Len * stride
			if canStreamLazyArray && (totalWords > maxMetalMatArrayWords || c.metalScratchWords+totalWords > maxMetalTotalScratchWords) {
				if condBound == "" {
					condBound = c.letScalar(KindBool, condExpr).Expr
				}
				usedLazyStream = true
				tArr, fArr := tv.Arr, fv.Arr
				cb := condBound
				lazyArr := newComputedSymArray(tArr.Len, tArr.ElemShape, func(cc *compiler, idxExpr string) (SymVal, error) {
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
					fh := cc.popHeapScope()
					cc.popLexicalScope()
					fl := cc.lines
					cc.indent--
					cc.lines = savedL
					return cc.mergeEvaluatedBranch(cb, te, tl, th, fe, fl, fh, true)
				})
				return SymVal{Kind: KindArray, Shape: tv.Shape, Arr: lazyArr}, nil
			}
			buf, err := c.allocLocalScratch("phiarr", "float", totalWords, "ifTrue:ifFalse:")
			if err != nil {
				return SymVal{}, err
			}
			fill := func(v SymVal) ([]string, error) {
				saved, savedIndent := c.lines, c.indent
				c.lines, c.indent = nil, 0
				c.pushLexicalScope()
				c.pushHeapScope()
				err := c.writeToBuf(buf, "0", v)
				c.popAndEmitHeapScope()
				c.popLexicalScope()
				lines := c.lines
				c.lines, c.indent = saved, savedIndent
				return lines, err
			}
			tl, err := fill(tv)
			if err != nil {
				return SymVal{}, err
			}
			fl, err := fill(fv)
			if err != nil {
				return SymVal{}, err
			}
			tAssigns = append(tAssigns, tl...)
			fAssigns = append(fAssigns, fl...)
			return c.readFromBuf(buf, "0", tv.Shape), nil
		case KindPair:
			l, err := mergeSym(*tv.Left, *fv.Left, false)
			if err != nil {
				return SymVal{}, err
			}
			r, err := mergeSym(*tv.Right, *fv.Right, false)
			if err != nil {
				return SymVal{}, err
			}
			return SymVal{Kind: KindPair, Shape: PairShape(l.Shape, r.Shape), Left: &l, Right: &r}, nil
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
			if tv.Kind == fv.Kind && tv.Expr == fv.Expr {
				return tv, nil
			}
			pv := c.fresh("phi")
			c.emit("%s %s;", c.cType(tv.Kind), pv)
			tAssigns = append(tAssigns, fmt.Sprintf("%s = %s;", pv, tv.Expr))
			fAssigns = append(fAssigns, fmt.Sprintf("%s = %s;", pv, fv.Expr))
			return SymVal{Kind: tv.Kind, Shape: tv.Shape, Expr: pv}, nil
		}
	}

	out, err := mergeSym(tVal, fVal, true)
	if err != nil {
		return SymVal{}, err
	}
	if usedLazyStream && len(tLines) == 0 && len(fLines) == 0 && len(tAssigns) == 0 && len(fAssigns) == 0 && len(tHeap) == 0 && len(fHeap) == 0 {
		return out, nil
	}
	if condBound != "" {
		condExpr = condBound
	}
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
	return out, nil
}

func (c *compiler) compileReduce(arrV, acc, op SymVal) (SymVal, error) {
	if arrV.Kind != KindArray || acc.Kind == KindQuot {
		return SymVal{}, fmt.Errorf("inject:into: invalid operands")
	}
	if shapeHasArray(acc.Shape) {
		stride := FlatCount(acc.Shape)
		if stride == 0 {
			return acc, nil
		}
		accBuf, err := c.allocLocalScratch("accbuf", "float", stride, "inject:into:")
		if err != nil {
			return SymVal{}, err
		}
		if err := c.writeToBuf(accBuf, "0", acc); err != nil {
			return SymVal{}, err
		}
		loopIdx := c.fresh("ri")
		c.emit("for (int %s = 0; %s < %d; %s++) {", loopIdx, loopIdx, arrV.Arr.Len, loopIdx)
		c.indent++
		c.pushLexicalScope()
		c.pushHeapScope()
		accSym := c.readFromBuf(accBuf, "0", acc.Shape)
		el, err := arrV.Arr.ElemAt(c, loopIdx)
		if err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return SymVal{}, err
		}
		nextVal, err := c.execBlock(op, []SymVal{accSym, el}, "inject:into:")
		if err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return SymVal{}, err
		}
		if !nextVal.Shape.Equal(acc.Shape) {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return SymVal{}, fmt.Errorf("inject:into: step must preserve accumulator type %s, got %s",
				acc.Shape.String(), nextVal.Shape.String())
		}
		nextBuf, err := c.allocLocalScratch("accnext", "float", stride, "inject:into:")
		if err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return SymVal{}, err
		}
		if err := c.writeToBuf(nextBuf, "0", nextVal); err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return SymVal{}, err
		}
		cpIdx := c.fresh("ci")
		c.emit("for (int %s = 0; %s < %d; %s++) { %s[%s] = %s[%s]; }",
			cpIdx, cpIdx, stride, cpIdx, accBuf, cpIdx, nextBuf, cpIdx)
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		c.emit("}")
		return c.readFromBuf(accBuf, "0", acc.Shape), nil
	}

	var initLeaves []SymVal
	flattenScalars(acc, &initLeaves)
	accVars := make([]string, len(initLeaves))
	accKinds := make([]Kind, len(initLeaves))
	for i, lf := range initLeaves {
		av := c.fresh("acc")
		c.emit("%s %s = %s;", c.cType(lf.Kind), av, lf.Expr)
		accVars[i] = av
		accKinds[i] = lf.Kind
	}
	idx0 := 0
	accSym := unflattenScalars(acc.Shape, accVars, accKinds, &idx0)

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
		return SymVal{}, err
	}
	nextVal, err := c.execBlock(op, []SymVal{accSym, el}, "inject:into:")
	if err != nil {
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		return SymVal{}, err
	}
	if !nextVal.Shape.Equal(acc.Shape) {
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		return SymVal{}, fmt.Errorf("inject:into: step must preserve accumulator type %s, got %s",
			acc.Shape.String(), nextVal.Shape.String())
	}
	var nextLeaves []SymVal
	flattenScalars(nextVal, &nextLeaves)
	nextTemps := make([]string, len(accVars))
	for i := range accVars {
		tmp := c.fresh("next")
		c.emit("const %s %s = %s;", c.cType(accKinds[i]), tmp, nextLeaves[i].Expr)
		nextTemps[i] = tmp
	}
	for i, av := range accVars {
		c.emit("%s = %s;", av, nextTemps[i])
	}
	c.popAndEmitHeapScope()
	c.popLexicalScope()
	c.indent--
	c.emit("}")
	return accSym, nil
}

func (c *compiler) compileScan(arrV, acc, op SymVal) (SymVal, error) {
	if arrV.Kind != KindArray || acc.Kind == KindQuot {
		return SymVal{}, fmt.Errorf("scan:into: invalid operands")
	}
	n := arrV.Arr.Len
	accShape := acc.Shape
	stride := FlatCount(accShape)
	if stride == 0 {
		scanArr := &SymArray{
			Len:       n,
			ElemShape: accShape,
			ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
				return acc, nil
			},
		}
		return SymVal{Kind: KindArray, Shape: ArrayShape(n, accShape), Arr: scanArr}, nil
	}
	outBuf, err := c.allocLocalScratch("scanout", "float", n*stride, "scan:into:")
	if err != nil {
		return SymVal{}, err
	}
	viaBuf := shapeHasArray(accShape)
	var accBuf string
	var accVars []string
	var accKinds []Kind
	var accSym SymVal
	if viaBuf {
		accBuf, err = c.allocLocalScratch("scanacc", "float", stride, "scan:into:")
		if err != nil {
			return SymVal{}, err
		}
		if err := c.writeToBuf(accBuf, "0", acc); err != nil {
			return SymVal{}, err
		}
	} else {
		var initLeaves []SymVal
		flattenScalars(acc, &initLeaves)
		accVars = make([]string, len(initLeaves))
		accKinds = make([]Kind, len(initLeaves))
		for i, lf := range initLeaves {
			av := c.fresh("sacc")
			c.emit("%s %s = %s;", c.cType(lf.Kind), av, lf.Expr)
			accVars[i] = av
			accKinds[i] = lf.Kind
		}
		idx0 := 0
		accSym = unflattenScalars(accShape, accVars, accKinds, &idx0)
	}

	loopIdx := c.fresh("si")
	c.emit("for (int %s = 0; %s < %d; %s++) {", loopIdx, loopIdx, n, loopIdx)
	c.indent++
	c.pushLexicalScope()
	c.pushHeapScope()
	if viaBuf {
		accSym = c.readFromBuf(accBuf, "0", accShape)
	}
	el, err := arrV.Arr.ElemAt(c, loopIdx)
	if err != nil {
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		return SymVal{}, err
	}
	nextVal, err := c.execBlock(op, []SymVal{accSym, el}, "scan:into:")
	if err != nil {
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		return SymVal{}, err
	}
	if !nextVal.Shape.Equal(accShape) {
		c.popAndEmitHeapScope()
		c.popLexicalScope()
		c.indent--
		return SymVal{}, fmt.Errorf("scan:into: step must preserve accumulator type %s, got %s",
			accShape.String(), nextVal.Shape.String())
	}
	if viaBuf {
		if err := c.writeToBuf(outBuf, fmt.Sprintf("(%s * %d)", loopIdx, stride), nextVal); err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return SymVal{}, err
		}
		cpIdx := c.fresh("ci")
		c.emit("for (int %s = 0; %s < %d; %s++) { %s[%s] = %s[%s * %d + %s]; }",
			cpIdx, cpIdx, stride, cpIdx, accBuf, cpIdx, outBuf, loopIdx, stride, cpIdx)
	} else {
		var nextLeaves []SymVal
		flattenScalars(nextVal, &nextLeaves)
		nextTemps := make([]string, len(accVars))
		for i := range accVars {
			tmp := c.fresh("snext")
			c.emit("const %s %s = %s;", c.cType(accKinds[i]), tmp, nextLeaves[i].Expr)
			nextTemps[i] = tmp
		}
		for i, av := range accVars {
			c.emit("%s = %s;", av, nextTemps[i])
		}
		if err := c.writeToBuf(outBuf, fmt.Sprintf("(%s * %d)", loopIdx, stride), accSym); err != nil {
			c.popAndEmitHeapScope()
			c.popLexicalScope()
			c.indent--
			return SymVal{}, err
		}
	}
	c.popAndEmitHeapScope()
	c.popLexicalScope()
	c.indent--
	c.emit("}")

	scanArr := &SymArray{
		Len:       n,
		ElemShape: accShape,
		ElemAt: func(cc *compiler, idxExpr string) (SymVal, error) {
			return cc.readFromBuf(outBuf, fmt.Sprintf("((%s) * %d)", idxExpr, stride), accShape), nil
		},
	}
	return SymVal{Kind: KindArray, Shape: ArrayShape(n, accShape), Arr: scanArr}, nil
}

// CompiledKernel holds generated C99 or Metal MSL source and ABI metadata for an entrypoint.
type CompiledKernel struct {
	Target      Target
	FnName      string
	Source      string
	InShapes    []Shape
	OutShape    Shape
	InFloats    int
	OutFloats   int
	GridThreads int // N if parallel top-level array output, else 1
}

const cRuntimeHelpers = `
static inline int lam_read_i32(const float* buf, int idx) {
    int v;
    memcpy(&v, &buf[idx], sizeof(int));
    return v;
}
static inline void lam_write_i32(float* buf, int idx, int v) {
    memcpy(&buf[idx], &v, sizeof(int));
}
static inline void lam_trap(const char* msg) {
    fprintf(stderr, "lam runtime error: %s\n", msg);
    fflush(stderr);
    _Exit(3);
}
static inline int euclid_div(int a, int b) {
    if (__builtin_expect(b == 0, 0)) lam_trap("/: integer division by zero");
    if (__builtin_expect(a == INT32_MIN && b == -1, 0)) return INT32_MIN;
    int q = a / b;
    int r = a % b;
    if (r < 0) { if (b > 0) q--; else q++; }
    return q;
}
static inline int euclid_mod(int a, int b) {
    if (__builtin_expect(b == 0, 0)) lam_trap("%: modulo by zero");
    if (__builtin_expect(a == INT32_MIN && b == -1, 0)) return 0;
    int r = a % b;
    if (r < 0) { if (b > 0) r += b; else r -= b; }
    return r;
}
static inline float lam_fdiv(float a, float b) {
    if (__builtin_expect(b == 0.0f, 0)) lam_trap("/: float division by zero");
    return a / b;
}
static inline float lam_sqrt(float x) {
    if (__builtin_expect(x < -1e-6f, 0)) lam_trap("sqrt: negative argument");
    return sqrtf(x < 0.0f ? 0.0f : x);
}
static inline int lam_check_at(int idx, int len) {
    if (__builtin_expect(idx < 0 || idx >= len, 0)) lam_trap("at: index out of bounds");
    return idx;
}
`

const metalRuntimeHelpers = `
inline int euclid_div(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return -2147483647 - 1;
    int q = a / b;
    int r = a % b;
    if (r < 0) { if (b > 0) q--; else q++; }
    return q;
}
inline int euclid_mod(int a, int b) {
    if (b == 0) return 0;
    if (a == (-2147483647 - 1) && b == -1) return 0;
    int r = a % b;
    if (r < 0) { if (b > 0) r += b; else r -= b; }
    return r;
}
inline int lam_clamp_at(int idx, int len) {
    return idx < 0 ? 0 : (idx >= len ? len - 1 : idx);
}
`

// CompileKernel compiles a typed `KernelDecl` specialized for `inShapes` and `expectedOut` into C99 or Metal MSL,
// using the §1.2 mangled symbol `lam_<mangledWords>_<arity>`.
func CompileKernel(corpus *ast.Corpus, kd ast.KernelDecl, inShapes []Shape, expectedOut Shape, target Target) (*CompiledKernel, error) {
	return CompileKernelNamed(corpus, kd, inShapes, expectedOut, target, ast.KernelSymbolName(kd.Selector), true)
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

// CompileMethod compiles a standalone `MethodDecl` (with concrete `inShapes`) into C99 or Metal MSL.
func CompileMethod(corpus *ast.Corpus, md ast.MethodDecl, inShapes []Shape, target Target) (*CompiledKernel, error) {
	fnName := ast.KernelSymbolName(md.Selector)
	if md.IsInstance {
		if len(inShapes) != 1+len(md.Params) {
			return nil, fmt.Errorf("%s expects 1 + %d input shapes, got %d", md.Key(), len(md.Params), len(inShapes))
		}
		return compileBodyInternal(corpus, md.Body, true, inShapes[0], md.Params, inShapes[1:], nil, md.Key(), target, fnName, true)
	}
	return compileBodyInternal(corpus, md.Body, false, Shape{}, md.Params, inShapes, nil, md.Key(), target, fnName, true)
}

// CompileBodyWithParams compiles an arbitrary `ast.Body` with named parameters into C99 or Metal MSL.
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
	comp := newCompiler(corpus, target)

	env := &symEnv{vars: make(map[string]SymVal, len(paramNames))}
	var allInShapes []Shape
	inOffset := 0
	if hasSelf {
		env.hasSelf = true
		env.self = comp.readFromImmutableBuf("in_buf", strconv.Itoa(inOffset), selfShape)
		inOffset += FlatCount(selfShape)
		allInShapes = append(allInShapes, selfShape)
	}
	for i, pName := range paramNames {
		sh := paramShapes[i]
		env.vars[pName] = comp.readFromImmutableBuf("in_buf", strconv.Itoa(inOffset), sh)
		inOffset += FlatCount(sh)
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
	if n := FlatCount(res.Shape); n < 0 || n > MaxArrayLen {
		return nil, fmt.Errorf("%s: output needs %d ABI slots, more than the maximum buffer size %d", label, n, MaxArrayLen)
	}
	if expectedOut != nil && !res.Shape.Equal(*expectedOut) {
		return nil, fmt.Errorf("kernel %s declared return type %s, but body produced %s",
			label, expectedOut.String(), res.Shape.String())
	}

	outShape := res.Shape
	outFloats := FlatCount(outShape)
	gridThreads := 1

	var sb strings.Builder
	if target == TargetMetal {
		if includePreamble {
			sb.WriteString("#include <metal_stdlib>\nusing namespace metal;\n")
			sb.WriteString(metalRuntimeHelpers)
		}
		fmt.Fprintf(&sb, "\nkernel void %s(\n", fnName)
		sb.WriteString("    device const float* in_buf [[buffer(0)]],\n")
		sb.WriteString("    device float* out_buf [[buffer(1)]],\n")
		sb.WriteString("    uint gid [[thread_position_in_grid]]\n")
		sb.WriteString(") {\n")
		if res.Kind == KindArray {
			gridThreads = res.Arr.Len
			elemStride := FlatCount(res.Arr.ElemShape)
			fmt.Fprintf(&sb, "    if (gid >= %du) return;\n", gridThreads)
			el, err := res.Arr.ElemAt(comp, "((int)gid)")
			if err != nil {
				return nil, err
			}
			if elemStride > 0 {
				if err := comp.writeToBuf("out_buf", fmt.Sprintf("(((int)gid) * %d)", elemStride), el); err != nil {
					return nil, err
				}
			}
		} else {
			sb.WriteString("    if (gid >= 1u) return;\n")
			if err := comp.writeToBuf("out_buf", "0", res); err != nil {
				return nil, err
			}
		}
		for _, line := range comp.constLines {
			sb.WriteString(line + "\n")
		}
		for _, line := range comp.lines {
			sb.WriteString(line + "\n")
		}
		sb.WriteString("}\n")
	} else {
		if includePreamble {
			sb.WriteString("#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n")
			sb.WriteString(cRuntimeHelpers)
		}
		fmt.Fprintf(&sb, "\nvoid %s(const float* restrict in_buf, float* restrict out_buf) {\n", fnName)
		if res.Kind == KindArray {
			gridThreads = res.Arr.Len
			elemStride := FlatCount(res.Arr.ElemShape)
			comp.emit("for (int gid = 0; gid < %d; gid++) {", gridThreads)
			comp.indent++
			comp.pushLexicalScope()
			comp.pushHeapScope()
			el, err := res.Arr.ElemAt(comp, "gid")
			if err != nil {
				return nil, err
			}
			if elemStride > 0 {
				if err := comp.writeToBuf("out_buf", fmt.Sprintf("(gid * %d)", elemStride), el); err != nil {
					return nil, err
				}
			}
			comp.popAndEmitHeapScope()
			comp.popLexicalScope()
			comp.indent--
			comp.emit("}")
		} else {
			if err := comp.writeToBuf("out_buf", "0", res); err != nil {
				return nil, err
			}
		}
		for _, line := range comp.constLines {
			sb.WriteString(line + "\n")
		}
		for _, line := range comp.lines {
			sb.WriteString(line + "\n")
		}
		if len(comp.heapScopes) > 0 {
			for i := len(comp.heapScopes[0]) - 1; i >= 0; i-- {
				sb.WriteString("    free(" + comp.heapScopes[0][i] + ");\n")
			}
		}
		sb.WriteString("}\n")
	}

	return &CompiledKernel{
		Target:      target,
		FnName:      fnName,
		Source:      sb.String(),
		InShapes:    allInShapes,
		OutShape:    outShape,
		InFloats:    inOffset,
		OutFloats:   outFloats,
		GridThreads: gridThreads,
	}, nil
}
