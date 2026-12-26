package lam

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// CompileSwiftOptions configures `lam compile -target swift` code generation (`docs/language.md` §8.1, `C8`, `G1`, `G7`).
type CompileSwiftOptions struct {
	ModuleStructName string // optional override for top-level runner struct (defaults to `<PascalPkg>Kernels`)
	EntryFilter      string // optional single primal kernel name filter ("" => all user `kernel def`s in package)
}

// CompiledSwiftModule holds the generated standalone Swift 6 bindings, shared runtime support, companion Metal shader library, and G1 provenance.
type CompiledSwiftModule struct {
	ModuleStructName string
	RuntimeFileName  string
	MetalFileName    string
	SwiftFileName    string
	RuntimeSource    string
	SwiftSource      string
	MetalSource      string
	Provenance       ProvenanceInfo
	KernelNames      []string
	StageNames       []string
}

const sharedRuntimeMaxArrLen = 16

var swiftReservedKeywords = map[string]bool{
	"Any": true, "Protocol": true, "Self": true, "Type": true,
	"as": true, "associatedtype": true, "associativity": true, "await": true, "borrowing": true,
	"break": true, "case": true, "catch": true, "class": true,
	"consume": true, "consuming": true, "continue": true, "convenience": true,
	"default": true, "defer": true, "deinit": true, "didSet": true,
	"do": true, "dynamic": true, "else": true, "enum": true,
	"extension": true, "fallthrough": true, "false": true, "fileprivate": true,
	"final": true, "for": true, "func": true, "get": true,
	"guard": true, "if": true, "import": true, "in": true,
	"indirect": true, "infix": true, "init": true, "inout": true,
	"internal": true, "is": true, "isolated": true, "lazy": true,
	"left": true, "let": true, "mutating": true, "nil": true,
	"none": true, "nonisolated": true, "nonmutating": true, "open": true,
	"operator": true, "optional": true, "override": true, "postfix": true,
	"precedence": true, "precedencegroup": true, "prefix": true, "private": true,
	"protocol": true, "public": true, "repeat": true, "required": true,
	"rethrows": true, "return": true, "right": true, "self": true,
	"set": true, "some": true, "static": true, "struct": true,
	"subscript": true, "super": true, "switch": true, "throw": true,
	"throws": true, "true": true, "try": true, "typealias": true,
	"unowned": true, "var": true, "weak": true, "where": true,
	"while": true, "willSet": true,
}

var swiftForbiddenTypeNames = map[string]bool{
	"LaminateFault": true, "LaminateRuntimeError": true, "LaminateBuf2D": true, "Stencil6": true,
	"_LamTapeLeaf": true,
	"Swift": true, "Foundation": true, "Metal": true, "simd": true,
	"Bool": true, "Int": true, "Int8": true, "Int16": true, "Int32": true, "Int64": true,
	"UInt": true, "UInt8": true, "UInt16": true, "UInt32": true, "UInt64": true,
	"Float": true, "Double": true, "String": true, "Character": true,
	"Void": true, "Never": true, "Any": true, "AnyObject": true,
	"Array": true, "Dictionary": true, "Set": true, "Optional": true, "Result": true,
	"Error": true, "Equatable": true, "Hashable": true, "Sendable": true,
	"OptionSet": true, "CustomStringConvertible": true, "RandomAccessCollection": true,
	"MemoryLayout": true, "UnsafeRawPointer": true, "UnsafeMutableRawPointer": true,
	"SIMD2": true, "SIMD3": true, "SIMD4": true,
	"MTLDevice": true, "MTLBuffer": true, "MTLCommandQueue": true, "MTLCommandBuffer": true,
	"MTLCommandBufferStatus": true, "MTLComputeCommandEncoder": true, "MTLBlitCommandEncoder": true,
	"MTLComputePipelineState": true, "MTLLibrary": true, "MTLCompileOptions": true, "MTLSize": true,
}

var swiftReservedNestedGradNames = map[string]bool{
	"Grad": true, "Tape": true, "Fwd": true, "Bwd": true, "Vjp": true, "PendingResult": true,
}

func isValidSwiftIdentifier(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isAlpha := (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'
		isDigit := c >= '0' && c <= '9'
		if i == 0 {
			if !isAlpha {
				return false
			}
		} else if !isAlpha && !isDigit {
			return false
		}
	}
	return true
}

func isReservedLaminateArrName(s string) bool {
	if !strings.HasPrefix(s, "LaminateArr") {
		return false
	}
	rest := strings.TrimPrefix(s, "LaminateArr")
	if rest == "" {
		return true
	}
	_, err := strconv.Atoi(rest)
	return err == nil
}

func validateSwiftModuleTypeName(name string) error {
	if !isValidSwiftIdentifier(name) {
		return fmt.Errorf("invalid -swift-type %q: must be a valid Swift ASCII type identifier ([A-Za-z_][A-Za-z0-9_]*)", name)
	}
	if swiftReservedKeywords[name] {
		return fmt.Errorf("invalid -swift-type %q: %q is a reserved Swift keyword", name, name)
	}
	if name == "_" {
		return fmt.Errorf("invalid -swift-type %q: not usable as a type name", name)
	}
	if strings.EqualFold(name, "LaminateRuntime") {
		return fmt.Errorf("invalid -swift-type %q: would overwrite the generated LaminateRuntime.swift", name)
	}
	if swiftReservedNestedGradNames[name] {
		return fmt.Errorf("invalid -swift-type %q: collides with the nested type %q of every kernel runner", name, name)
	}
	if swiftForbiddenTypeNames[name] || isReservedLaminateArrName(name) {
		return fmt.Errorf("invalid -swift-type %q: collides with a built-in Swift, Metal, or Laminate runtime type", name)
	}
	return nil
}

func swiftIdent(name string) string {
	if swiftReservedKeywords[name] {
		return "`" + name + "`"
	}
	return name
}

func swiftParamDecl(label, internalName, ty string) string {
	if label == "_" {
		return fmt.Sprintf("_ %s: %s", swiftIdent(internalName), ty)
	}
	if label == internalName {
		return fmt.Sprintf("%s: %s", swiftIdent(label), ty)
	}
	return fmt.Sprintf("%s %s: %s", swiftIdent(label), swiftIdent(internalName), ty)
}

func uniqueSwiftLabel(base string, used map[string]bool) string {
	cand := base
	if cand == "" {
		cand = "arg"
	}
	if !used[cand] {
		used[cand] = true
		return cand
	}
	for idx := 2; ; idx++ {
		next := fmt.Sprintf("%s_%d", cand, idx)
		if !used[next] {
			used[next] = true
			return next
		}
	}
}

func pascalSwiftIdent(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return "Laminate"
	}
	parts := strings.FieldsFunc(s, func(r rune) bool {
		return r == '.' || r == '_' || r == '-'
	})
	var sb strings.Builder
	for _, p := range parts {
		if p == "" {
			continue
		}
		sb.WriteString(strings.ToUpper(p[:1]) + p[1:])
	}
	if sb.Len() == 0 {
		return "Laminate"
	}
	out := sb.String()
	if out[0] >= '0' && out[0] <= '9' {
		out = "M" + out
	}
	return out
}

func kernelRunnerStructName(selector string) string {
	return pascalSwiftIdent(selector) + "Kernel"
}

func defaultSwiftModuleStructName(pkg string) string {
	pkg = strings.TrimSpace(pkg)
	if pkg == "" {
		return "MainKernels"
	}
	segs := strings.Split(pkg, ".")
	last := segs[len(segs)-1]
	return pascalSwiftIdent(last) + "Kernels"
}

func defaultMetalFileStem(pkg string) string {
	pkg = strings.TrimSpace(pkg)
	if pkg == "" {
		return "kernels"
	}
	segs := strings.Split(pkg, ".")
	return sanitizeABIIdent(segs[len(segs)-1])
}

type swiftTupleABI struct {
	StructName string
	Decl       string
	LeftShape  Shape
	RightShape Shape
	LeftBytes  int
	RightBytes int
	TotalBytes int
}

type swiftGenCtx struct {
	corpus           *ast.Corpus
	moduleStructName string
	rootModule       string // `Corpus` module of the compiled package; shapes from other modules nest inside `moduleStructName`
	shapeMap         map[string]ast.ShapeDecl
	gradByKern       map[string]ast.ScalaGradSpec
	cotOfStruct      map[string]ast.ShapeDecl // `<BaseStruct>` -> `<BaseStruct>__Cot`
	arrLengths       map[int]bool
	tupByKey         map[string]swiftTupleABI
	tupOrder         []swiftTupleABI
	nextTupID        int

	// Map internal synthesized shape name -> public Swift type name:
	synthSwiftName map[string]string
}

// cotBaseStructName maps a synthesized cotangent shape to its struct: `P__Cot` -> `P`, and for a monomorphized generic
// struct `Cell__Cot_lay_F32` -> `Cell_lay_F32`.
func cotBaseStructName(name string) (string, bool) {
	i := strings.LastIndex(name, "__Cot")
	if i < 0 {
		return "", false
	}
	rest := name[i+len("__Cot"):]
	if rest != "" && !strings.HasPrefix(rest, "_lay_") {
		return "", false
	}
	return name[:i] + rest, true
}

func newSwiftGenCtx(c *ast.Corpus, moduleStructName, rootModule string) *swiftGenCtx {
	sm := c.ShapeMap()
	g := &swiftGenCtx{moduleStructName: moduleStructName, rootModule: rootModule, shapeMap: sm}
	cotMap := map[string]ast.ShapeDecl{}
	synthNames := map[string]string{}
	for _, sd := range c.Shapes {
		if !sd.IsSynthesized {
			continue
		}
		if base, ok := cotBaseStructName(sd.Name); ok {
			cotMap[base] = sd
			synthNames[sd.Name] = g.publicStructName(base) + ".Cot"
		}
	}
	gradMap := map[string]ast.ScalaGradSpec{}
	for _, sp := range c.ScalaGradSpecs {
		if sp.IsKernel && sp.IsRootPkg {
			gradMap[sp.OrigName] = sp
			kStruct := moduleStructName + "." + kernelRunnerStructName(sp.OrigName)
			synthNames[sp.GradShapeName] = kStruct + ".Grad"
			synthNames[sp.TapeShapeName] = kStruct + ".Tape"
		}
	}
	g.corpus = c
	g.gradByKern = gradMap
	g.cotOfStruct = cotMap
	g.arrLengths = map[int]bool{}
	g.tupByKey = map[string]swiftTupleABI{}
	g.synthSwiftName = synthNames
	return g
}

// isImportedShape reports whether `rawName` comes from another package. Those are emitted inside the module struct, so
// that two generated modules importing the same shape (such as `stdlib.complex`'s `Complex`) can share a Swift target.
func (g *swiftGenCtx) isImportedShape(rawName string) bool {
	if rawName == "Stencil6" {
		return false
	}
	sd, ok := g.shapeMap[rawName]
	return ok && sd.Module != g.rootModule
}

func (g *swiftGenCtx) publicStructName(rawName string) string {
	base := swiftPublicStructBaseName(rawName)
	if g.isImportedShape(rawName) {
		return g.moduleStructName + "." + base
	}
	return base
}

func (g *swiftGenCtx) swiftArrTypeName(k int) string {
	if k <= sharedRuntimeMaxArrLen {
		return fmt.Sprintf("LaminateArr%d", k)
	}
	return fmt.Sprintf("%s.LaminateArr%d", g.moduleStructName, k)
}

func swiftPublicStructBaseName(rawName string) string {
	if idx := strings.Index(rawName, "_lay_"); idx >= 0 {
		base := rawName[:idx]
		suffix := rawName[idx+5:]
		return pascalSwiftIdent(base) + "_" + strings.ReplaceAll(suffix, "_", "")
	}
	return rawName
}

func isRuntimeLayArrayType(t ast.TypeExpr) bool {
	if t.Kind != ast.TypeArray {
		return false
	}
	if t.IsLayBuf || t.IsBuf2D || t.Dim.IsEmpty {
		return true
	}
	for _, a := range t.Dim.Atoms {
		if _, err := strconv.Atoi(a); err != nil && a != "" {
			return true
		}
	}
	return false
}

func fixedArrayLenOfType(t ast.TypeExpr) (int, bool) {
	if t.Kind != ast.TypeArray || isRuntimeLayArrayType(t) || len(t.Dim.Atoms) != 1 {
		return 0, false
	}
	n, err := strconv.Atoi(t.Dim.Atoms[0])
	if err != nil || n <= 0 {
		return 0, false
	}
	return n, true
}

func (g *swiftGenCtx) collectFixedArrLengthsInShape(s Shape) {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindArray:
		if s.ArrayLen > 0 {
			g.arrLengths[s.ArrayLen] = true
		}
		if s.Elem != nil {
			g.collectFixedArrLengthsInShape(*s.Elem)
		}
	case KindPair:
		if s.Left != nil {
			g.collectFixedArrLengthsInShape(*s.Left)
		}
		if s.Right != nil {
			g.collectFixedArrLengthsInShape(*s.Right)
		}
	case KindShape:
		for _, sl := range s.SlotShapes {
			g.collectFixedArrLengthsInShape(sl)
		}
	}
}

func (g *swiftGenCtx) collectTypesInTypeExpr(t ast.TypeExpr) {
	switch t.Kind {
	case ast.TypeTuple:
		for _, el := range t.Tuple {
			g.collectTypesInTypeExpr(el)
		}
		anon := 0
		if sh, err := ResolveTypeExpr(g.corpus, t, nil, &anon, true); err == nil {
			g.ensureTupleABIStruct(sh)
			g.collectFixedArrLengthsInShape(sh)
		}
	case ast.TypeArray:
		if k, ok := fixedArrayLenOfType(t); ok {
			g.arrLengths[k] = true
		}
		if t.Elem != nil {
			g.collectTypesInTypeExpr(*t.Elem)
		}
	case ast.TypeNamed:
		for _, va := range t.ValTypeArgs {
			g.collectTypesInTypeExpr(va)
		}
		if sd, ok := g.shapeMap[t.Name]; ok && !sd.Untyped {
			for _, sl := range sd.Slots {
				g.collectTypesInTypeExpr(sl.Type)
			}
		}
	}
}

// swiftAPIType returns the public idiomatic Swift type for a `.lay` `TypeExpr` (e.g. `Float`, `Double`, `Bool`,
// `[Complex<Float>]`, `LaminateBuf2D<Double>`, `LaminateArr9<QuadSample<Float>>`, `(Float, Double)`, `FacePair.Cot`).
func (g *swiftGenCtx) swiftAPIType(t ast.TypeExpr) string {
	switch t.Kind {
	case ast.TypeBuiltin:
		switch t.Name {
		case "f32", "Float":
			return "Float"
		case "f64":
			return "Double"
		case "i32":
			return "Int32"
		case "bool":
			return "Bool"
		case "ZeroCot":
			return "Void"
		}
	case ast.TypeTuple:
		parts := make([]string, len(t.Tuple))
		for i, el := range t.Tuple {
			parts[i] = g.swiftAPIType(el)
		}
		return "(" + strings.Join(parts, ", ") + ")"
	case ast.TypeArray:
		el := g.swiftAPIType(*t.Elem)
		if t.IsBuf2D {
			return fmt.Sprintf("LaminateBuf2D<%s>", el)
		}
		if k, ok := fixedArrayLenOfType(t); ok {
			g.arrLengths[k] = true
			return fmt.Sprintf("%s<%s>", g.swiftArrTypeName(k), el)
		}
		return "[" + el + "]"
	case ast.TypeNamed:
		if mapped, ok := g.synthSwiftName[t.Name]; ok {
			return mapped
		}
		sd, hasSD := g.shapeMap[t.Name]
		base := g.publicStructName(t.Name)
		if hasSD && sd.Untyped {
			argTy := "Float"
			if len(t.ValTypeArgs) > 0 {
				argTy = g.swiftAPIType(t.ValTypeArgs[0])
			} else if t.Prec == "f64" {
				argTy = "Double"
			}
			return fmt.Sprintf("%s<%s>", base, argTy)
		}
		return base
	}
	return "UInt8"
}

// isValueBitwiseIdentical reports whether `swiftAPIType(t)` has the exact same C/Metal memory layout
// as `swiftABIType(sh)` (allowing zero-copy `MTLBuffer` marshaling).
func (g *swiftGenCtx) isValueBitwiseIdentical(t ast.TypeExpr) bool {
	switch t.Kind {
	case ast.TypeBuiltin:
		switch t.Name {
		case "f32", "Float", "f64", "i32":
			return true
		default:
			return false // `Bool` uses `UInt8` in ABI memory; `ZeroCot` is 0 bytes
		}
	case ast.TypeTuple:
		return false // Swift tuples do not guarantee C struct alignment/padding; bridged via `_LamTup_<id>`
	case ast.TypeArray:
		if isRuntimeLayArrayType(t) {
			return false
		}
		return t.Elem != nil && g.isValueBitwiseIdentical(*t.Elem)
	case ast.TypeNamed:
		sd, ok := g.shapeMap[t.Name]
		if !ok {
			return false
		}
		if shapeDeclIsLayContainer(sd) {
			return false // runtime buffer container
		}
		if sd.Untyped {
			if len(t.ValTypeArgs) > 0 {
				return g.isValueBitwiseIdentical(t.ValTypeArgs[0])
			}
			return true // `Float` or `Double`
		}
		anon := 0
		sh, err := ResolveTypeExpr(g.corpus, t, nil, &anon, true)
		if err != nil {
			return false
		}
		sz, _ := LayElemLayout(sh, TargetMetal)
		return sz > 0
	}
	return false
}

func (g *swiftGenCtx) typeExprSupportsEquatable(t ast.TypeExpr, visiting map[string]bool) bool {
	switch t.Kind {
	case ast.TypeBuiltin:
		return true
	case ast.TypeTuple:
		return false
	case ast.TypeArray:
		return t.Elem != nil && g.typeExprSupportsEquatable(*t.Elem, visiting)
	case ast.TypeNamed:
		for _, va := range t.ValTypeArgs {
			if !g.typeExprSupportsEquatable(va, visiting) {
				return false
			}
		}
		sd, ok := g.shapeMap[t.Name]
		if !ok || sd.Untyped {
			return true
		}
		return g.shapeDeclSupportsEquatableRec(sd, visiting)
	}
	return false
}

func (g *swiftGenCtx) shapeDeclSupportsEquatableRec(sd ast.ShapeDecl, visiting map[string]bool) bool {
	if visiting[sd.Name] {
		return true
	}
	visiting[sd.Name] = true
	defer delete(visiting, sd.Name)
	for _, sl := range sd.Slots {
		if sl.Type.Kind == ast.TypeBuiltin && sl.Type.Name == "ZeroCot" {
			continue
		}
		if !g.typeExprSupportsEquatable(sl.Type, visiting) {
			return false
		}
	}
	return true
}

func (g *swiftGenCtx) shapeDeclSupportsEquatable(sd ast.ShapeDecl) bool {
	return g.shapeDeclSupportsEquatableRec(sd, map[string]bool{})
}

func (g *swiftGenCtx) shapeABISupportsEquatable(s Shape) bool {
	s = DefaultConcreteShape(s)
	sz, _ := LayElemLayout(s, TargetMetal)
	if sz == 0 {
		return true
	}
	switch s.Kind {
	case KindFloat, KindFloatLit, KindFloat64, KindInt, KindBool, KindZeroCot:
		return true
	case KindPair:
		lOK := s.Left == nil || g.shapeABISupportsEquatable(*s.Left)
		rOK := s.Right == nil || g.shapeABISupportsEquatable(*s.Right)
		return lOK && rOK
	case KindArray:
		return s.Elem != nil && g.shapeABISupportsEquatable(*s.Elem)
	case KindShape:
		sd, ok := g.shapeMap[s.ShapeName]
		if !ok {
			return true
		}
		if sd.Untyped {
			return len(s.SlotShapes) == 0 || g.shapeABISupportsEquatable(s.SlotShapes[0])
		}
		return g.shapeDeclSupportsEquatable(sd)
	}
	return false
}

func (g *swiftGenCtx) ensureTupleABIStruct(s Shape) swiftTupleABI {
	s = DefaultConcreteShape(s)
	key := layShapeCTypeKey(s)
	if ex, ok := g.tupByKey[key]; ok {
		return ex
	}
	if s.Left != nil && s.Left.Kind == KindPair {
		g.ensureTupleABIStruct(*s.Left)
	}
	if s.Right != nil && s.Right.Kind == KindPair {
		g.ensureTupleABIStruct(*s.Right)
	}
	lSz, lAl := LayElemLayout(*s.Left, TargetMetal)
	rSz, rAl := LayElemLayout(*s.Right, TargetMetal)
	totSz, _ := LayElemLayout(s, TargetMetal)

	g.nextTupID++
	name := fmt.Sprintf("_%s_Tup_%d", g.moduleStructName, g.nextTupID)
	protos := "Sendable"
	if g.shapeABISupportsEquatable(*s.Left) && g.shapeABISupportsEquatable(*s.Right) {
		protos = "Equatable, Sendable"
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "@frozen @usableFromInline internal struct %s: %s {\n", name, protos)
	off := 0
	padIdx := 0
	if lSz > 0 {
		lABI := g.swiftABITypeForShape(*s.Left)
		sb.WriteString(fmt.Sprintf("    @usableFromInline internal var f0: %s\n", lABI))
		off = lSz
	}
	if rSz > 0 {
		alignedR := alignUpInt(off, rAl)
		for off < alignedR {
			sb.WriteString(fmt.Sprintf("    @usableFromInline internal var _pad%d: UInt8 = 0\n", padIdx))
			padIdx++
			off++
		}
		rABI := g.swiftABITypeForShape(*s.Right)
		sb.WriteString(fmt.Sprintf("    @usableFromInline internal var f1: %s\n", rABI))
		off = alignedR + rSz
	}
	_ = lAl
	for off < totSz {
		sb.WriteString(fmt.Sprintf("    @usableFromInline internal var _pad%d: UInt8 = 0\n", padIdx))
		padIdx++
		off++
	}
	var initParams []string
	var initBody []string
	if lSz > 0 {
		initParams = append(initParams, fmt.Sprintf("f0: %s", g.swiftABITypeForShape(*s.Left)))
		initBody = append(initBody, "        self.f0 = f0")
	}
	if rSz > 0 {
		initParams = append(initParams, fmt.Sprintf("f1: %s", g.swiftABITypeForShape(*s.Right)))
		initBody = append(initBody, "        self.f1 = f1")
	}
	fmt.Fprintf(&sb, "    @usableFromInline internal init(%s) {\n%s\n    }\n}", strings.Join(initParams, ", "), strings.Join(initBody, "\n"))

	info := swiftTupleABI{
		StructName: name,
		Decl:       sb.String(),
		LeftShape:  *s.Left,
		RightShape: *s.Right,
		LeftBytes:  lSz,
		RightBytes: rSz,
		TotalBytes: totSz,
	}
	g.tupByKey[key] = info
	g.tupOrder = append(g.tupOrder, info)
	return info
}

func (g *swiftGenCtx) swiftABITypeForShape(s Shape) string {
	s = DefaultConcreteShape(s)
	sz, _ := LayElemLayout(s, TargetMetal)
	if sz == 0 {
		return "UInt8"
	}
	switch s.Kind {
	case KindFloat, KindFloatLit:
		return "Float"
	case KindFloat64:
		return "Double"
	case KindInt:
		return "Int32"
	case KindBool:
		return "UInt8"
	case KindPair:
		return g.ensureTupleABIStruct(s).StructName
	case KindArray:
		g.arrLengths[s.ArrayLen] = true
		return fmt.Sprintf("%s<%s>", g.swiftArrTypeName(s.ArrayLen), g.swiftABITypeForShape(*s.Elem))
	case KindShape:
		if mapped, ok := g.synthSwiftName[s.ShapeName]; ok {
			return mapped
		}
		sd, hasSD := g.shapeMap[s.ShapeName]
		base := g.publicStructName(s.ShapeName)
		if hasSD && sd.Untyped && len(s.SlotShapes) > 0 {
			slotABI := g.swiftABITypeForShape(s.SlotShapes[0])
			return fmt.Sprintf("%s<%s>", base, slotABI)
		}
		return base
	}
	return "UInt8"
}

func (g *swiftGenCtx) emitPackAPIToABIExpr(t ast.TypeExpr, s Shape, apiExpr string) string {
	s = DefaultConcreteShape(s)
	if g.isValueBitwiseIdentical(t) {
		return apiExpr
	}
	switch t.Kind {
	case ast.TypeBuiltin:
		if t.Name == "bool" {
			return fmt.Sprintf("((%s) ? UInt8(1) : UInt8(0))", apiExpr)
		}
		return "UInt8(0)"
	case ast.TypeArray:
		if k, ok := fixedArrayLenOfType(t); ok {
			var els []string
			for i := 0; i < k; i++ {
				els = append(els, g.emitPackAPIToABIExpr(*t.Elem, *s.Elem, fmt.Sprintf("(%s).e%d", apiExpr, i)))
			}
			return fmt.Sprintf("%s([%s])", g.swiftArrTypeName(k), strings.Join(els, ", "))
		}
	case ast.TypeTuple:
		elemExprs := make([]string, len(t.Tuple))
		for i := range t.Tuple {
			elemExprs[i] = fmt.Sprintf("(%s).%d", apiExpr, i)
		}
		return g.emitPackTupleElems(t.Tuple, s, elemExprs)
	case ast.TypeNamed:
		sd, ok := g.shapeMap[t.Name]
		if ok && sd.Untyped && len(t.ValTypeArgs) > 0 {
			var args []string
			for i, sl := range sd.Slots {
				packed := g.emitPackAPIToABIExpr(t.ValTypeArgs[0], s.SlotShapes[i], fmt.Sprintf("(%s).%s", apiExpr, swiftIdent(sl.Name)))
				args = append(args, fmt.Sprintf("%s: %s", swiftIdent(sl.Name), packed))
			}
			return fmt.Sprintf("%s(%s)", g.publicStructName(t.Name), strings.Join(args, ", "))
		}
	}
	return apiExpr
}

func (g *swiftGenCtx) emitPackTupleElems(types []ast.TypeExpr, s Shape, exprs []string) string {
	s = DefaultConcreteShape(s)
	info := g.ensureTupleABIStruct(s)
	var args []string
	if info.LeftBytes > 0 {
		args = append(args, "f0: "+g.emitPackAPIToABIExpr(types[0], *s.Left, exprs[0]))
	}
	if info.RightBytes > 0 {
		var rStr string
		if len(types) == 2 {
			rStr = g.emitPackAPIToABIExpr(types[1], *s.Right, exprs[1])
		} else {
			rStr = g.emitPackTupleElems(types[1:], *s.Right, exprs[1:])
		}
		args = append(args, "f1: "+rStr)
	}
	return fmt.Sprintf("%s(%s)", info.StructName, strings.Join(args, ", "))
}

func (g *swiftGenCtx) emitUnpackABIToAPIExpr(t ast.TypeExpr, s Shape, abiExpr string) string {
	s = DefaultConcreteShape(s)
	if g.isValueBitwiseIdentical(t) {
		return abiExpr
	}
	switch t.Kind {
	case ast.TypeBuiltin:
		if t.Name == "bool" {
			return fmt.Sprintf("((%s) != 0)", abiExpr)
		}
		return "()"
	case ast.TypeArray:
		if k, ok := fixedArrayLenOfType(t); ok {
			var els []string
			for i := 0; i < k; i++ {
				els = append(els, g.emitUnpackABIToAPIExpr(*t.Elem, *s.Elem, fmt.Sprintf("(%s).e%d", abiExpr, i)))
			}
			return fmt.Sprintf("%s([%s])", g.swiftArrTypeName(k), strings.Join(els, ", "))
		}
	case ast.TypeTuple:
		parts := g.emitUnpackTupleElems(t.Tuple, s, abiExpr)
		return "(" + strings.Join(parts, ", ") + ")"
	case ast.TypeNamed:
		sd, ok := g.shapeMap[t.Name]
		if ok && sd.Untyped && len(t.ValTypeArgs) > 0 {
			var args []string
			for i, sl := range sd.Slots {
				unp := g.emitUnpackABIToAPIExpr(t.ValTypeArgs[0], s.SlotShapes[i], fmt.Sprintf("(%s).%s", abiExpr, swiftIdent(sl.Name)))
				args = append(args, fmt.Sprintf("%s: %s", swiftIdent(sl.Name), unp))
			}
			return fmt.Sprintf("%s(%s)", g.publicStructName(t.Name), strings.Join(args, ", "))
		}
	}
	return abiExpr
}

func (g *swiftGenCtx) emitUnpackTupleElems(types []ast.TypeExpr, s Shape, abiExpr string) []string {
	s = DefaultConcreteShape(s)
	info := g.ensureTupleABIStruct(s)
	var out []string
	if info.LeftBytes > 0 {
		out = append(out, g.emitUnpackABIToAPIExpr(types[0], *s.Left, fmt.Sprintf("(%s).f0", abiExpr)))
	} else {
		out = append(out, "()")
	}
	if len(types) == 2 {
		if info.RightBytes > 0 {
			out = append(out, g.emitUnpackABIToAPIExpr(types[1], *s.Right, fmt.Sprintf("(%s).f1", abiExpr)))
		} else {
			out = append(out, "()")
		}
	} else {
		out = append(out, g.emitUnpackTupleElems(types[1:], *s.Right, fmt.Sprintf("(%s).f1", abiExpr))...)
	}
	return out
}

// emitFrozenValueStruct emits a layout-exact `@frozen public struct` matching Metal's `LayElemLayout(sh, TargetMetal)` byte-for-byte.
func (g *swiftGenCtx) emitFrozenValueStruct(sb *strings.Builder, structIdent string, sd ast.ShapeDecl, indent string, nestedExtra func(sub *strings.Builder)) error {
	anon := 0
	sh, err := ResolveTypeExpr(g.corpus, ast.TypeExpr{Kind: ast.TypeNamed, Name: sd.Name}, nil, &anon, true)
	if err != nil {
		return err
	}
	totSz, _ := LayElemLayout(sh, TargetMetal)
	g.collectFixedArrLengthsInShape(sh)

	isEq := g.shapeDeclSupportsEquatable(sd)
	protos := "Equatable, Sendable"
	if !isEq {
		protos = "Sendable"
	}
	fmt.Fprintf(sb, "%s@frozen public struct %s: %s {\n", indent, structIdent, protos)
	off := 0
	padIdx := 0
	var initParams []string
	var initLines []string
	var computedProps []string

	for i, sl := range sd.Slots {
		g.collectTypesInTypeExpr(sl.Type)
		slSh := sh.SlotShapes[i]
		fSz, fAl := LayElemLayout(slSh, TargetMetal)
		apiTy := g.swiftAPIType(sl.Type)
		fName := swiftIdent(sl.Name)
		if fSz == 0 {
			continue
		}
		aligned := alignUpInt(off, fAl)
		for off < aligned {
			fmt.Fprintf(sb, "%s    private var _pad%d: UInt8 = 0\n", indent, padIdx)
			padIdx++
			off++
		}
		if g.isValueBitwiseIdentical(sl.Type) {
			fmt.Fprintf(sb, "%s    public var %s: %s\n", indent, fName, apiTy)
			initParams = append(initParams, fmt.Sprintf("%s: %s", fName, apiTy))
			initLines = append(initLines, fmt.Sprintf("%s        self.%s = %s", indent, fName, fName))
		} else {
			abiTy := g.swiftABITypeForShape(slSh)
			rawField := "_abi_" + sl.Name
			fmt.Fprintf(sb, "%s    fileprivate var %s: %s\n", indent, rawField, abiTy)
			initParams = append(initParams, fmt.Sprintf("%s: %s", fName, apiTy))
			initLines = append(initLines, fmt.Sprintf("%s        self.%s = %s", indent, rawField, g.emitPackAPIToABIExpr(sl.Type, slSh, fName)))
			var prop strings.Builder
			fmt.Fprintf(&prop, "%s    public var %s: %s {\n", indent, fName, apiTy)
			fmt.Fprintf(&prop, "%s        get { %s }\n", indent, g.emitUnpackABIToAPIExpr(sl.Type, slSh, "self."+rawField))
			fmt.Fprintf(&prop, "%s        set { self.%s = %s }\n", indent, rawField, g.emitPackAPIToABIExpr(sl.Type, slSh, "newValue"))
			fmt.Fprintf(&prop, "%s    }", indent)
			computedProps = append(computedProps, prop.String())
		}
		off = aligned + fSz
	}
	for off < totSz {
		fmt.Fprintf(sb, "%s    private var _pad%d: UInt8 = 0\n", indent, padIdx)
		padIdx++
		off++
	}
	if totSz > 0 {
		fmt.Fprintf(sb, "%s    public static let abiByteSize: Int = %d\n", indent, totSz)
	}
	for _, cp := range computedProps {
		sb.WriteString("\n" + cp + "\n")
	}
	fmt.Fprintf(sb, "\n%s    public init(%s) {\n", indent, strings.Join(initParams, ", "))
	for _, il := range initLines {
		sb.WriteString(il + "\n")
	}
	fmt.Fprintf(sb, "%s    }\n", indent)
	if (padIdx > 0 || len(computedProps) > 0) && isEq {
		var eqTerms []string
		for i, sl := range sd.Slots {
			fSz, _ := LayElemLayout(sh.SlotShapes[i], TargetMetal)
			if fSz == 0 {
				continue
			}
			fName := swiftIdent(sl.Name)
			eqTerms = append(eqTerms, fmt.Sprintf("lhs.%s == rhs.%s", fName, fName))
		}
		eqExpr := "true"
		if len(eqTerms) > 0 {
			eqExpr = strings.Join(eqTerms, " && ")
		}
		fmt.Fprintf(sb, "\n%s    public static func == (lhs: Self, rhs: Self) -> Bool {\n%s        return %s\n%s    }\n",
			indent, indent, eqExpr, indent)
	}

	if nestedExtra != nil {
		nestedExtra(sb)
	}
	fmt.Fprintf(sb, "%s}\n", indent)
	return nil
}

func (g *swiftGenCtx) emitContainerStruct(sb *strings.Builder, structIdent string, sd ast.ShapeDecl, indent string, nestedExtra func(sub *strings.Builder)) {
	protos := "Equatable, Sendable"
	if !g.shapeDeclSupportsEquatable(sd) {
		protos = "Sendable"
	}
	fmt.Fprintf(sb, "%spublic struct %s: %s {\n", indent, structIdent, protos)
	var initParams []string
	var initLines []string
	for _, sl := range sd.Slots {
		g.collectTypesInTypeExpr(sl.Type)
		if sl.Type.Kind == ast.TypeBuiltin && sl.Type.Name == "ZeroCot" {
			continue
		}
		apiTy := g.swiftAPIType(sl.Type)
		fName := swiftIdent(sl.Name)
		fmt.Fprintf(sb, "%s    public var %s: %s\n", indent, fName, apiTy)
		initParams = append(initParams, fmt.Sprintf("%s: %s", fName, apiTy))
		initLines = append(initLines, fmt.Sprintf("%s        self.%s = %s", indent, fName, fName))
	}
	fmt.Fprintf(sb, "\n%s    public init(%s) {\n", indent, strings.Join(initParams, ", "))
	for _, il := range initLines {
		sb.WriteString(il + "\n")
	}
	fmt.Fprintf(sb, "%s    }\n", indent)
	if nestedExtra != nil {
		nestedExtra(sb)
	}
	fmt.Fprintf(sb, "%s}\n", indent)
}

func emitSwiftArrStructDecl(sb *strings.Builder, k int, indent string) {
	fmt.Fprintf(sb, "\n%s@frozen public struct LaminateArr%d<T: Sendable>: Sendable, RandomAccessCollection {\n", indent, k)
	var arrLit []string
	for i := 0; i < k; i++ {
		fmt.Fprintf(sb, "%s    public var e%d: T\n", indent, i)
		arrLit = append(arrLit, fmt.Sprintf("e%d", i))
	}
	fmt.Fprintf(sb, "%s    @inlinable public var startIndex: Int { 0 }\n", indent)
	fmt.Fprintf(sb, "%s    @inlinable public var endIndex: Int { %d }\n", indent, k)
	fmt.Fprintf(sb, "%s    @inlinable public var array: [T] { [%s] }\n", indent, strings.Join(arrLit, ", "))
	fmt.Fprintf(sb, "%s    @inlinable public init(_ elements: [T]) {\n", indent)
	fmt.Fprintf(sb, "%s        precondition(elements.count == %d, \"LaminateArr%d requires %d elements\")\n", indent, k, k, k)
	for i := 0; i < k; i++ {
		fmt.Fprintf(sb, "%s        self.e%d = elements[%d]\n", indent, i, i)
	}
	fmt.Fprintf(sb, "%s    }\n", indent)
	fmt.Fprintf(sb, "%s    @inlinable public subscript(position: Int) -> T {\n%s        get {\n%s            switch position {\n", indent, indent, indent)
	for i := 0; i < k; i++ {
		fmt.Fprintf(sb, "%s            case %d: return e%d\n", indent, i, i)
	}
	fmt.Fprintf(sb, "%s            default: preconditionFailure(\"LaminateArr index out of range\")\n%s            }\n%s        }\n%s        set {\n%s            switch position {\n",
		indent, indent, indent, indent, indent)
	for i := 0; i < k; i++ {
		fmt.Fprintf(sb, "%s            case %d: e%d = newValue\n", indent, i, i)
	}
	fmt.Fprintf(sb, "%s            default: preconditionFailure(\"LaminateArr index out of range\")\n%s            }\n%s        }\n%s    }\n%s}\n",
		indent, indent, indent, indent, indent)
}

// GenerateSwiftRuntimeSource emits the corpus-independent shared `LaminateRuntime.swift` support file
// so multiple generated `<ModuleKernels>.swift` files can share a single Swift module target without duplicate symbol errors.
func GenerateSwiftRuntimeSource() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "// Generated by Laminate (lam %s) — DO NOT EDIT.\n", CompilerVersionString())
	sb.WriteString("// Shared Laminate Swift 6 Metal runtime support (include once per Swift target).\n")
	sb.WriteString(`import Foundation
import Metal
import simd

// MARK: - Unified Fault & Runtime Error ABI (G6)

public struct LaminateFault: Error, OptionSet, Equatable, Sendable, CustomStringConvertible {
    public let rawValue: UInt32
    @inlinable
    public init(rawValue: UInt32) {
        self.rawValue = rawValue
    }

    public static let divZero    = LaminateFault(rawValue: 1 << 0) // FAULT_DIV_ZERO
    public static let domain     = LaminateFault(rawValue: 1 << 1) // FAULT_DOMAIN
    public static let nonfinite  = LaminateFault(rawValue: 1 << 2) // FAULT_NONFINITE
    public static let oob        = LaminateFault(rawValue: 1 << 3) // FAULT_OOB
    public static let noConverge = LaminateFault(rawValue: 1 << 4) // FAULT_NOCONVERGE

    public var description: String {
        if rawValue == 0 { return "FAULT_NONE" }
        var parts: [String] = []
        if contains(.divZero)    { parts.append("FAULT_DIV_ZERO") }
        if contains(.domain)     { parts.append("FAULT_DOMAIN") }
        if contains(.nonfinite)  { parts.append("FAULT_NONFINITE") }
        if contains(.oob)        { parts.append("FAULT_OOB") }
        if contains(.noConverge) { parts.append("FAULT_NOCONVERGE") }
        if parts.isEmpty { return String(format: "FAULT_0x%x", rawValue) }
        return parts.joined(separator: "|")
    }
}

public enum LaminateRuntimeError: Error, Equatable, Sendable, CustomStringConvertible {
    case commandBufferNotCommitted
    case commandBufferFailed(String)
    case metalAllocationFailed(String)

    public var description: String {
        switch self {
        case .commandBufferNotCommitted:
            return "MTLCommandBuffer has not been committed (call commandBuffer.commit() before resolve() or bwd())"
        case .commandBufferFailed(let msg):
            return "MTLCommandBuffer execution failed: \(msg)"
        case .metalAllocationFailed(let msg):
            return "Metal resource allocation failed: \(msg)"
        }
    }
}

// MARK: - 2D Runtime Buffer Wrapper (Buf2D[T, M, N])

public struct LaminateBuf2D<Element: Sendable>: Sendable {
    public let rows: Int
    public let cols: Int
    public var elements: [Element]

    @inlinable
    public init(rows: Int, cols: Int, elements: [Element]) throws {
        let (prod, overflow) = rows.multipliedReportingOverflow(by: cols)
        if rows < 0 || cols < 0 || overflow || elements.count != prod {
            throw LaminateFault.oob
        }
        self.rows = rows
        self.cols = cols
        self.elements = elements
    }

    @inlinable
    public subscript(row: Int, col: Int) -> Element {
        get { elements[row * cols + col] }
        set { elements[row * cols + col] = newValue }
    }
}

extension LaminateBuf2D: Equatable where Element: Equatable {}

// MARK: - 3D 7-Point Face-Neighborhood Value Shape (Stencil6[T])

@frozen public struct Stencil6<T: Sendable>: Sendable {
    public var c: T
    public var xm: T
    public var xp: T
    public var ym: T
    public var yp: T
    public var zm: T
    public var zp: T

    @inlinable
    public init(c: T, xm: T, xp: T, ym: T, yp: T, zm: T, zp: T) {
        self.c = c
        self.xm = xm
        self.xp = xp
        self.ym = ym
        self.yp = yp
        self.zm = zm
        self.zp = zp
    }
}

extension Stencil6: Equatable where T: Equatable {}

// MARK: - Fixed-Size Register Arrays (Arr[T, 1..16])
`)
	for k := 1; k <= sharedRuntimeMaxArrLen; k++ {
		emitSwiftArrStructDecl(&sb, k, "")
		fmt.Fprintf(&sb, "extension LaminateArr%d: Equatable where T: Equatable {}\n", k)
	}

	sb.WriteString(`
// MARK: - Internal Metal Buffer Marshaling & Command-Buffer Safety Helpers

@inline(__always)
internal func _lamAllocBuffer(device: MTLDevice, byteCount: Int) throws -> MTLBuffer {
    if byteCount < 0 {
        throw LaminateFault.oob
    }
    let len = Swift.max(4, byteCount)
    guard let buf = device.makeBuffer(length: len, options: .storageModeShared) else {
        throw LaminateRuntimeError.metalAllocationFailed("makeBuffer(\(len) bytes)")
    }
    memset(buf.contents(), 0, len)
    return buf
}

@inline(__always)
internal func _lamMakeBase64Buffer(device: MTLDevice, base64: String) throws -> MTLBuffer {
    if base64.isEmpty {
        return try _lamAllocBuffer(device: device, byteCount: 4)
    }
    guard let data = Data(base64Encoded: base64), !data.isEmpty else {
        throw LaminateRuntimeError.metalAllocationFailed("offTableBase64")
    }
    let buf = try _lamAllocBuffer(device: device, byteCount: data.count)
    _ = data.withUnsafeBytes { memcpy(buf.contents(), $0.baseAddress!, data.count) }
    return buf
}

@inline(__always)
internal func _lamMakeBuffer<T>(device: MTLDevice, array: [T]) throws -> MTLBuffer {
    let stride = MemoryLayout<T>.stride
    let (byteCount, overflow) = array.count.multipliedReportingOverflow(by: stride)
    if overflow || byteCount < 0 {
        throw LaminateFault.oob
    }
    let allocLen = Swift.max(4, byteCount)
    guard let buf = device.makeBuffer(length: allocLen, options: .storageModeShared) else {
        throw LaminateRuntimeError.metalAllocationFailed("makeBuffer(\(allocLen) bytes)")
    }
    let dst = buf.contents()
    if byteCount > 0 {
        // Explicit "throws -> Void" avoids Swift 6.1 arm64 non-WMO -O throws(Never) closure thunk x21 (swifterror) clobber.
        try array.withUnsafeBytes { (raw: UnsafeRawBufferPointer) throws -> Void in
            if let base = raw.baseAddress {
                memcpy(dst, base, byteCount)
            }
        }
    } else {
        memset(dst, 0, allocLen)
    }
    return buf
}

@inline(__always)
internal func _lamReadBuffer<T>(_ buffer: MTLBuffer, count: Int, as _: T.Type) -> [T] {
    if count <= 0 { return [] }
    let byteCount = count * MemoryLayout<T>.stride
    let src = buffer.contents()
    return Array<T>(unsafeUninitializedCapacity: count) { dst, initializedCount in
        if let base = dst.baseAddress {
            memcpy(base, src, byteCount)
        }
        initializedCount = count
    }
}

@inline(__always)
internal func _lamStoreHost<T>(_ buffer: MTLBuffer, offset: Int, value: T) {
    let dst = buffer.contents().advanced(by: offset)
    var copy = value
    try! withUnsafeBytes(of: &copy) { (raw: UnsafeRawBufferPointer) throws -> Void in
        if let base = raw.baseAddress {
            memcpy(dst, base, raw.count)
        }
    }
}

@inline(__always)
internal func _lamLoadHost<T>(_ buffer: MTLBuffer, offset: Int, as _: T.Type) -> T {
    let ptr = UnsafeRawPointer(buffer.contents().advanced(by: offset))
    return ptr.loadUnaligned(as: T.self)
}

@inline(__always)
internal func _lamCheckBufferBytes(_ buffer: MTLBuffer, elementCount: Int, elementStride: Int) throws {
    if elementCount < 0 {
        throw LaminateFault.oob
    }
    let (reqBytes, overflow) = Int64(elementCount).multipliedReportingOverflow(by: Int64(elementStride))
    if overflow || Int64(buffer.length) < reqBytes {
        throw LaminateFault.oob
    }
}

@inline(__always)
internal func _lamCheckFault(_ faultBuffer: MTLBuffer, commandBuffer: MTLCommandBuffer) throws {
    switch commandBuffer.status {
    case .notEnqueued, .enqueued:
        throw LaminateRuntimeError.commandBufferNotCommitted
    case .committed, .scheduled:
        commandBuffer.waitUntilCompleted()
    case .completed, .error:
        break
    @unknown default:
        commandBuffer.waitUntilCompleted()
    }
    if commandBuffer.status == .error {
        throw LaminateRuntimeError.commandBufferFailed(commandBuffer.error?.localizedDescription ?? "MTLCommandBuffer error")
    }
    let bits = _lamLoadHost(faultBuffer, offset: 0, as: UInt32.self)
    if bits != 0 {
        throw LaminateFault(rawValue: bits)
    }
}

internal struct _LamTapeLeaf: @unchecked Sendable {
    internal let buffer: MTLBuffer
    internal let offset: Int
    internal let byteCount: Int
}

@inline(__always)
internal func _lamOrFault(_ faultBuffer: MTLBuffer, _ bits: UInt32) {
    if bits == 0 { return }
    let cur = _lamLoadHost(faultBuffer, offset: 0, as: UInt32.self)
    _lamStoreHost(faultBuffer, offset: 0, value: cur | bits)
}

@inline(__always)
internal func _lamReadF64Buf(_ buffer: MTLBuffer, _ idx: Int) -> Double {
    let bits = buffer.contents().advanced(by: idx * 8).loadUnaligned(as: UInt64.self)
    return Double(bitPattern: bits)
}

@inline(__always)
internal func _lamWriteF64Buf(_ buffer: MTLBuffer, _ idx: Int, _ val: Double) {
    let bits = val.bitPattern
    withUnsafeBytes(of: bits) { raw in
        buffer.contents().advanced(by: idx * 8).copyMemory(from: raw.baseAddress!, byteCount: 8)
    }
}

@inline(__always)
internal func _lamReadF32Buf(_ buffer: MTLBuffer, _ idx: Int) -> Double {
    return Double(buffer.contents().advanced(by: idx * 4).loadUnaligned(as: Float.self))
}

@inline(__always)
internal func _lamWriteF32Buf(_ buffer: MTLBuffer, _ idx: Int, _ val: Double) {
    let f = Float(val)
    withUnsafeBytes(of: f) { raw in
        buffer.contents().advanced(by: idx * 4).copyMemory(from: raw.baseAddress!, byteCount: 4)
    }
}

#if canImport(Darwin)
private typealias _LamLapackDgetrf64Fn = @convention(c) (
    UnsafePointer<Int64>,
    UnsafePointer<Int64>,
    UnsafeMutablePointer<Double>,
    UnsafePointer<Int64>,
    UnsafeMutablePointer<Int64>,
    UnsafeMutablePointer<Int64>
) -> Void

private typealias _LamLapackDgetrs64Fn = @convention(c) (
    UnsafePointer<Int8>,
    UnsafePointer<Int64>,
    UnsafePointer<Int64>,
    UnsafePointer<Double>,
    UnsafePointer<Int64>,
    UnsafePointer<Int64>,
    UnsafeMutablePointer<Double>,
    UnsafePointer<Int64>,
    UnsafeMutablePointer<Int64>
) -> Void

private typealias _LamBlasGetThreadingFn = @convention(c) () -> UInt32
private typealias _LamBlasSetThreadingFn = @convention(c) (UInt32) -> Int32

private let _lamBlasThreadingSingleThreaded: UInt32 = 1

private struct _LamAccelerateLapack: Sendable {
    let dgetrf64: _LamLapackDgetrf64Fn
    let dgetrs64: _LamLapackDgetrs64Fn
    let getThreading: _LamBlasGetThreadingFn
    let setThreading: _LamBlasSetThreadingFn

    // Require BOTH ILP64 NEWLAPACK (64-bit indices, avoiding Int32 lda*n overflow for N > 46340)
    // AND macOS 15+ / iOS 18+ BLASSetThreading (G5 single-threaded determinism). Loaded via dlsym
    // so generated Swift compiles cleanly on older Xcode/macOS SDKs without macOS-15-only headers.
    static let shared: _LamAccelerateLapack? = {
        guard let h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY | RTLD_LOCAL),
              let pRf = dlsym(h, "dgetrf$NEWLAPACK$ILP64"),
              let pRs = dlsym(h, "dgetrs$NEWLAPACK$ILP64"),
              let pGetT = dlsym(h, "BLASGetThreading"),
              let pSetT = dlsym(h, "BLASSetThreading") else {
            return nil
        }
        return _LamAccelerateLapack(
            dgetrf64: unsafeBitCast(pRf, to: _LamLapackDgetrf64Fn.self),
            dgetrs64: unsafeBitCast(pRs, to: _LamLapackDgetrs64Fn.self),
            getThreading: unsafeBitCast(pGetT, to: _LamBlasGetThreadingFn.self),
            setThreading: unsafeBitCast(pSetT, to: _LamBlasSetThreadingFn.self)
        )
    }()
}
#endif

@inline(__always)
private func _lamZeroF64Buf(_ buf: MTLBuffer, _ count: Int) {
    if count <= 0 { return }
    memset(buf.contents(), 0, count * 8)
}

@inline(__always)
private func _lamCopyF64FromBuf(_ buf: MTLBuffer, _ count: Int) -> [Double] {
    return _lamReadBuffer(buf, count: count, as: Double.self)
}

@inline(__always)
private func _lamCopyF64ToBuf(_ src: [Double], _ buf: MTLBuffer, _ count: Int) {
    if count <= 0 { return }
    let dst = buf.contents()
    // Explicit "throws -> Void" avoids Swift 6 arm64 non-WMO -O throws(Never) closure thunk x21 (swifterror) clobber.
    try! src.withUnsafeBytes { (raw: UnsafeRawBufferPointer) throws -> Void in
        if let base = raw.baseAddress {
            memcpy(dst, base, count * 8)
        }
    }
}

private func _lamLuFactorPureSwift(_ aRow: [Double], _ n: Int, _ normA: Double) -> (luRow: [Double], perm: [Int32], fault: UInt32) {
    let nn = n * n
    var perm = [Int32](repeating: 0, count: n)
    for i in 0..<n { perm[i] = Int32(i) }
    var lu = aRow
    let pivTol = 1e-14 * normA
    for k in 0..<n {
        var p = k
        var maxAbs = abs(lu[k * n + k])
        if k + 1 < n {
            for i in (k + 1)..<n {
                let v = abs(lu[i * n + k])
                if v > maxAbs { maxAbs = v; p = i }
            }
        }
        if !maxAbs.isFinite || maxAbs <= pivTol {
            for i in 0..<n { perm[i] = Int32(i) }
            return ([Double](repeating: 0.0, count: nn), perm, LaminateFault.noConverge.rawValue)
        }
        if p != k {
            perm.swapAt(k, p)
            let rk = k * n, rp = p * n
            for j in 0..<n {
                lu.swapAt(rk + j, rp + j)
            }
        }
        let piv = lu[k * n + k]
        let rk = k * n
        if k + 1 < n {
            for i in (k + 1)..<n {
                let ri = i * n
                let lik = lu[ri + k] / piv
                lu[ri + k] = lik
                for j in (k + 1)..<n {
                    lu[ri + j] -= lik * lu[rk + j]
                }
            }
        }
    }
    for idx in 0..<nn {
        if !lu[idx].isFinite {
            for i in 0..<n { perm[i] = Int32(i) }
            return ([Double](repeating: 0.0, count: nn), perm, LaminateFault.nonfinite.rawValue)
        }
    }
    return (lu, perm, 0)
}

private func _lamLuSolveFactoredRowMajor(
    _ lu: [Double],
    _ perm: [Int32],
    _ bBuf: MTLBuffer,
    _ xBuf: MTLBuffer,
    _ n: Int,
    _ transpose: Bool,
    _ faultBuf: MTLBuffer
) {
    if n < 0 { _lamOrFault(faultBuf, LaminateFault.oob.rawValue); return }
    if n == 0 { return }
    let (nn, ovf) = n.multipliedReportingOverflow(by: n)
    if ovf || lu.count < nn || perm.count < n {
        _lamOrFault(faultBuf, LaminateFault.oob.rawValue)
        _lamZeroF64Buf(xBuf, n)
        return
    }
    let b = _lamCopyF64FromBuf(bBuf, n)
    for i in 0..<n {
        if perm[i] < 0 || Int(perm[i]) >= n {
            _lamOrFault(faultBuf, LaminateFault.oob.rawValue)
            _lamZeroF64Buf(xBuf, n)
            return
        }
        if !b[i].isFinite {
            _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
            _lamZeroF64Buf(xBuf, n)
            return
        }
    }
    for idx in 0..<nn {
        if !lu[idx].isFinite {
            _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
            _lamZeroF64Buf(xBuf, n)
            return
        }
    }
    var y = [Double](repeating: 0.0, count: n)
    var x = [Double](repeating: 0.0, count: n)
    if !transpose {
        for i in 0..<n {
            var s = b[Int(perm[i])]
            let ri = i * n
            for j in 0..<i { s -= lu[ri + j] * y[j] }
            y[i] = s
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            var s = y[i]
            let ri = i * n
            if i + 1 < n {
                for j in (i + 1)..<n { s -= lu[ri + j] * x[j] }
            }
            let d = lu[ri + i]
            if d == 0.0 || !d.isFinite {
                _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue)
                _lamZeroF64Buf(xBuf, n)
                return
            }
            x[i] = s / d
        }
    } else {
        for i in 0..<n {
            var s = b[i]
            for j in 0..<i { s -= lu[j * n + i] * y[j] }
            let d = lu[i * n + i]
            if d == 0.0 || !d.isFinite {
                _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue)
                _lamZeroF64Buf(xBuf, n)
                return
            }
            y[i] = s / d
        }
        var z = [Double](repeating: 0.0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var s = y[i]
            if i + 1 < n {
                for j in (i + 1)..<n { s -= lu[j * n + i] * z[j] }
            }
            z[i] = s
        }
        for i in 0..<n { x[Int(perm[i])] = z[i] }
    }
    for i in 0..<n {
        if !x[i].isFinite {
            _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
            _lamZeroF64Buf(xBuf, n)
            return
        }
    }
    _lamCopyF64ToBuf(x, xBuf, n)
}

#if canImport(Darwin)
private func _lamLuFactorAccelerateColMajor(
    _ lapack: _LamAccelerateLapack,
    _ aRow: [Double],
    _ n: Int,
    _ normA: Double
) -> (colLU: [Double], ipiv64: [Int64], fault: UInt32)? {
    let prev = lapack.getThreading()
    guard lapack.setThreading(_lamBlasThreadingSingleThreaded) == 0 else {
        return nil
    }
    defer { _ = lapack.setThreading(prev) }

    let nn = n * n
    // Transpose row-major A into column-major colLU so dgetrf performs row partial pivoting
    // (P * A = L * U), matching VM/C99 pivots and G6 near-singular thresholds.
    var colLU = [Double](repeating: 0.0, count: nn)
    for i in 0..<n {
        let ri = i * n
        for j in 0..<n {
            colLU[j * n + i] = aRow[ri + j]
        }
    }
    var ipiv64 = [Int64](repeating: 0, count: n)
    var m64 = Int64(n)
    var n64 = Int64(n)
    var lda64 = Int64(n)
    var info64: Int64 = 0
    lapack.dgetrf64(&m64, &n64, &colLU, &lda64, &ipiv64, &info64)
    if info64 < 0 {
        return ([], [], LaminateFault.oob.rawValue)
    }
    if info64 > 0 {
        return ([], [], LaminateFault.noConverge.rawValue)
    }
    let pivTol = 1e-14 * normA
    for i in 0..<n {
        let uii = abs(colLU[i * n + i])
        if !uii.isFinite || uii <= pivTol {
            return ([], [], LaminateFault.noConverge.rawValue)
        }
    }
    for idx in 0..<nn {
        if !colLU[idx].isFinite {
            return ([], [], LaminateFault.nonfinite.rawValue)
        }
    }
    return (colLU, ipiv64, 0)
}
#endif

internal func _lamLuFactorF64(_ aBuf: MTLBuffer, _ luBuf: MTLBuffer, _ pivBuf: MTLBuffer, _ n: Int, _ faultBuf: MTLBuffer) {
    if n < 0 || n > Int(Int32.max) { _lamOrFault(faultBuf, LaminateFault.oob.rawValue); return }
    let pivPtr = pivBuf.contents().assumingMemoryBound(to: Int32.self)
    for i in 0..<n { pivPtr[i] = Int32(i) }
    if n == 0 { return }
    let (nn, ovf) = n.multipliedReportingOverflow(by: n)
    if ovf { _lamOrFault(faultBuf, LaminateFault.oob.rawValue); return }

    let aRow = _lamCopyF64FromBuf(aBuf, nn)
    var normA = 0.0
    for idx in 0..<nn {
        let v = aRow[idx]
        if !v.isFinite {
            _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
            _lamZeroF64Buf(luBuf, nn)
            return
        }
        let av = abs(v)
        if av > normA { normA = av }
    }
    if normA == 0.0 {
        _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue)
        _lamZeroF64Buf(luBuf, nn)
        return
    }

#if canImport(Darwin)
    if let lapack = _LamAccelerateLapack.shared,
       let res = _lamLuFactorAccelerateColMajor(lapack, aRow, n, normA) {
        if res.fault != 0 {
            _lamOrFault(faultBuf, res.fault)
            _lamZeroF64Buf(luBuf, nn)
            return
        }
        // Convert LAPACK's 1-based sequential row swaps to canonical 0-based permutation
        // and transpose column-major LU back to canonical row-major P * A = L * U.
        var perm = [Int32](repeating: 0, count: n)
        for i in 0..<n { perm[i] = Int32(i) }
        for k in 0..<n {
            let p = Int(res.ipiv64[k]) - 1
            if p < 0 || p >= n {
                _lamOrFault(faultBuf, LaminateFault.oob.rawValue)
                _lamZeroF64Buf(luBuf, nn)
                return
            }
            if p != k { perm.swapAt(k, p) }
        }
        var luRow = [Double](repeating: 0.0, count: nn)
        for i in 0..<n {
            let ri = i * n
            for j in 0..<n {
                luRow[ri + j] = res.colLU[j * n + i]
            }
        }
        for i in 0..<n { pivPtr[i] = perm[i] }
        _lamCopyF64ToBuf(luRow, luBuf, nn)
        return
    }
#endif

    let (luRow, perm, flt) = _lamLuFactorPureSwift(aRow, n, normA)
    if flt != 0 {
        _lamOrFault(faultBuf, flt)
        _lamZeroF64Buf(luBuf, nn)
        return
    }
    for i in 0..<n { pivPtr[i] = perm[i] }
    _lamCopyF64ToBuf(luRow, luBuf, nn)
}

internal func _lamLuSolveFactoredF64(_ luBuf: MTLBuffer, _ pivBuf: MTLBuffer, _ bBuf: MTLBuffer, _ xBuf: MTLBuffer, _ n: Int, _ transpose: Bool, _ faultBuf: MTLBuffer) {
    if n < 0 { _lamOrFault(faultBuf, LaminateFault.oob.rawValue); return }
    if n == 0 { return }
    let (nn, ovf) = n.multipliedReportingOverflow(by: n)
    if ovf { _lamOrFault(faultBuf, LaminateFault.oob.rawValue); return }
    let pivPtr = pivBuf.contents().assumingMemoryBound(to: Int32.self)
    var perm = [Int32](repeating: 0, count: n)
    for i in 0..<n { perm[i] = pivPtr[i] }
    let lu = _lamCopyF64FromBuf(luBuf, nn)
    _lamLuSolveFactoredRowMajor(lu, perm, bBuf, xBuf, n, transpose, faultBuf)
}

internal func _lamLuSolveF64(_ device: MTLDevice, _ aBuf: MTLBuffer, _ bBuf: MTLBuffer, _ xBuf: MTLBuffer, _ n: Int, _ faultBuf: MTLBuffer) {
    if n < 0 { _lamOrFault(faultBuf, LaminateFault.oob.rawValue); return }
    if n == 0 { return }
    let (nn, ovf) = n.multipliedReportingOverflow(by: n)
    if ovf { _lamOrFault(faultBuf, LaminateFault.oob.rawValue); return }

    let aRow = _lamCopyF64FromBuf(aBuf, nn)
    var normA = 0.0
    for idx in 0..<nn {
        let v = aRow[idx]
        if !v.isFinite {
            _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
            _lamZeroF64Buf(xBuf, n)
            return
        }
        let av = abs(v)
        if av > normA { normA = av }
    }
    if normA == 0.0 {
        _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue)
        _lamZeroF64Buf(xBuf, n)
        return
    }

#if canImport(Darwin)
    if let lapack = _LamAccelerateLapack.shared,
       let res = _lamLuFactorAccelerateColMajor(lapack, aRow, n, normA) {
        if res.fault != 0 {
            _lamOrFault(faultBuf, res.fault)
            _lamZeroF64Buf(xBuf, n)
            return
        }
        var b = _lamCopyF64FromBuf(bBuf, n)
        for i in 0..<n {
            if !b[i].isFinite {
                _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
                _lamZeroF64Buf(xBuf, n)
                return
            }
        }
        let prev = lapack.getThreading()
        if lapack.setThreading(_lamBlasThreadingSingleThreaded) == 0 {
            defer { _ = lapack.setThreading(prev) }
            var trans: Int8 = Int8(UInt8(ascii: "N"))
            var n64 = Int64(n)
            var nrhs64: Int64 = 1
            var lda64 = Int64(n)
            var ldb64 = Int64(n)
            var info64: Int64 = 0
            lapack.dgetrs64(&trans, &n64, &nrhs64, res.colLU, &lda64, res.ipiv64, &b, &ldb64, &info64)
            if info64 != 0 {
                _lamOrFault(faultBuf, info64 < 0 ? LaminateFault.oob.rawValue : LaminateFault.noConverge.rawValue)
                _lamZeroF64Buf(xBuf, n)
                return
            }
            for i in 0..<n {
                if !b[i].isFinite {
                    _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
                    _lamZeroF64Buf(xBuf, n)
                    return
                }
            }
            _lamCopyF64ToBuf(b, xBuf, n)
            return
        }
    }
#endif

    let (luRow, perm, flt) = _lamLuFactorPureSwift(aRow, n, normA)
    if flt != 0 {
        _lamOrFault(faultBuf, flt)
        _lamZeroF64Buf(xBuf, n)
        return
    }
    _lamLuSolveFactoredRowMajor(luRow, perm, bBuf, xBuf, n, false, faultBuf)
}

internal func _lamScatterAddReduce(
    _ destBuf: MTLBuffer,
    _ outBuf: MTLBuffer,
    _ idxBuf: MTLBuffer,
    _ deltaBuf: MTLBuffer,
    _ n: Int,
    _ eCount: Int,
    _ elemBytes: Int,
    _ leaves: [(Int, Bool)],
    _ faultBuf: MTLBuffer
) {
    if n < 0 || eCount < 0 {
        _lamOrFault(faultBuf, LaminateFault.oob.rawValue)
        return
    }
    let destRaw = destBuf.contents()
    let outRaw = outBuf.contents()
    let deltaRaw = deltaBuf.contents()
    if n > 0 && elemBytes > 0 {
        memcpy(outRaw, destRaw, n * elemBytes)
        for t in 0..<n {
            let baseOff = t * elemBytes
            for (boff, isF64) in leaves {
                if isF64 {
                    let bits = outRaw.loadUnaligned(fromByteOffset: baseOff + boff, as: UInt64.self)
                    if !Double(bitPattern: bits).isFinite {
                        _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
                    }
                } else {
                    let v = outRaw.loadUnaligned(fromByteOffset: baseOff + boff, as: Float.self)
                    if !v.isFinite {
                        _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
                    }
                }
            }
        }
    }
    if eCount == 0 { return }
    if n == 0 {
        _lamOrFault(faultBuf, LaminateFault.oob.rawValue)
        return
    }
    let idxPtr = idxBuf.contents().assumingMemoryBound(to: Int32.self)
    var counts = [Int](repeating: 0, count: n)
    for e in 0..<eCount {
        let t = Int(idxPtr[e])
        if t < 0 || t >= n {
            _lamOrFault(faultBuf, LaminateFault.oob.rawValue)
        } else {
            counts[t] += 1
        }
    }
    var offsets = [Int](repeating: 0, count: n + 1)
    var cursor = [Int](repeating: 0, count: n)
    var maxDeg = 0
    for t in 0..<n {
        if counts[t] > maxDeg { maxDeg = counts[t] }
        cursor[t] = offsets[t]
        offsets[t + 1] = offsets[t] + counts[t]
    }
    var order = [Int](repeating: 0, count: eCount)
    for e in 0..<eCount {
        let t = Int(idxPtr[e])
        if t >= 0 && t < n {
            order[cursor[t]] = e
            cursor[t] += 1
        }
    }
    if maxDeg > 0 && elemBytes > 0 {
        var tmpD = [Double](repeating: 0.0, count: maxDeg)
        var tmpF = [Float](repeating: 0.0, count: maxDeg)
        for t in 0..<n {
            let start = offsets[t]
            let deg = offsets[t + 1] - start
            if deg == 0 { continue }
            let outBase = t * elemBytes
            for (boff, isF64) in leaves {
                if isF64 {
                    for j in 0..<deg {
                        let e = order[start + j]
                        let bits = deltaRaw.loadUnaligned(fromByteOffset: e * elemBytes + boff, as: UInt64.self)
                        tmpD[j] = Double(bitPattern: bits)
                    }
                    var cur = deg
                    while cur > 1 {
                        let half = cur / 2
                        for k in 0..<half { tmpD[k] = tmpD[2 * k] + tmpD[2 * k + 1] }
                        if (cur & 1) != 0 { tmpD[half] = tmpD[cur - 1] }
                        cur = (cur + 1) / 2
                    }
                    let baseBits = outRaw.loadUnaligned(fromByteOffset: outBase + boff, as: UInt64.self)
                    let sumV = Double(bitPattern: baseBits) + tmpD[0]
                    if !sumV.isFinite { _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue) }
                    var outBits = sumV.bitPattern
                    _ = withUnsafeBytes(of: &outBits) { memcpy(outRaw.advanced(by: outBase + boff), $0.baseAddress!, 8) }
                } else {
                    for j in 0..<deg {
                        let e = order[start + j]
                        tmpF[j] = deltaRaw.loadUnaligned(fromByteOffset: e * elemBytes + boff, as: Float.self)
                    }
                    var cur = deg
                    while cur > 1 {
                        let half = cur / 2
                        for k in 0..<half { tmpF[k] = tmpF[2 * k] + tmpF[2 * k + 1] }
                        if (cur & 1) != 0 { tmpF[half] = tmpF[cur - 1] }
                        cur = (cur + 1) / 2
                    }
                    let baseV = outRaw.loadUnaligned(fromByteOffset: outBase + boff, as: Float.self)
                    let sumV = baseV + tmpF[0]
                    if !sumV.isFinite { _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue) }
                    var outV = sumV
                    _ = withUnsafeBytes(of: &outV) { memcpy(outRaw.advanced(by: outBase + boff), $0.baseAddress!, 4) }
                }
            }
        }
    }
}

internal func _lamRevolveOptAdvance(_ rem: Int, _ freeSlots: Int) -> Int {
    if freeSlots <= 0 || rem <= 1 { return rem }
    var r = 1
    while true {
        var b: Int64 = 1
        for i in 1...r {
            b = (b * Int64(freeSlots + 1 + i)) / Int64(i)
            if b >= Int64(rem) { break }
        }
        if b >= Int64(rem) { break }
        r += 1
    }
    var adv: Int64 = 1
    for i in 1...r {
        adv = (adv * Int64(freeSlots + i)) / Int64(i)
        if adv >= Int64(rem) { break }
    }
    if adv < 1 { adv = 1 }
    if adv >= Int64(rem) { adv = Int64(rem) - 1 }
    return Int(adv)
}

internal func _lamAccumFloatLeaves(
    _ dstRaw: UnsafeMutableRawPointer,
    _ srcRaw: UnsafeRawPointer,
    _ count: Int,
    _ elemBytes: Int,
    _ leaves: [(Int, Bool)],
    _ fltOut: inout UInt32
) {
    if count <= 0 || elemBytes <= 0 { return }
    for i in 0..<count {
        let baseOff = i * elemBytes
        for (boff, isF64) in leaves {
            if isF64 {
                let ab = dstRaw.loadUnaligned(fromByteOffset: baseOff + boff, as: UInt64.self)
                let bb = srcRaw.loadUnaligned(fromByteOffset: baseOff + boff, as: UInt64.self)
                let s = Double(bitPattern: ab) + Double(bitPattern: bb)
                if !s.isFinite { fltOut |= LaminateFault.nonfinite.rawValue }
                var sb = s.bitPattern
                _ = withUnsafeBytes(of: &sb) { memcpy(dstRaw.advanced(by: baseOff + boff), $0.baseAddress!, 8) }
            } else {
                let a = dstRaw.loadUnaligned(fromByteOffset: baseOff + boff, as: Float.self)
                let b = srcRaw.loadUnaligned(fromByteOffset: baseOff + boff, as: Float.self)
                let s = a + b
                if !s.isFinite { fltOut |= LaminateFault.nonfinite.rawValue }
                var sv = s
                _ = withUnsafeBytes(of: &sv) { memcpy(dstRaw.advanced(by: baseOff + boff), $0.baseAddress!, 4) }
            }
        }
    }
}

internal struct _LamKrylovPSOs {
    let scaleScan: MTLComputePipelineState
    let scaleP2: MTLComputePipelineState
    let initK: MTLComputePipelineState
    let reduceP2: MTLComputePipelineState
    let finalize: MTLComputePipelineState
    let pcgR0: MTLComputePipelineState?
    let pcgZ: MTLComputePipelineState?
    let pcgPap: MTLComputePipelineState?
    let pcgXR: MTLComputePipelineState?
    let pcgP: MTLComputePipelineState?
    let bicgR0: MTLComputePipelineState?
    let bicgCopy: MTLComputePipelineState?
    let bicgRhv: MTLComputePipelineState?
    let bicgS: MTLComputePipelineState?
    let bicgXEarly: MTLComputePipelineState?
    let bicgT: MTLComputePipelineState?
    let bicgXR: MTLComputePipelineState?
    let bicgP: MTLComputePipelineState?

    init(
        scaleScan: MTLComputePipelineState,
        scaleP2: MTLComputePipelineState,
        initK: MTLComputePipelineState,
        reduceP2: MTLComputePipelineState,
        finalize: MTLComputePipelineState,
        pcgR0: MTLComputePipelineState? = nil,
        pcgZ: MTLComputePipelineState? = nil,
        pcgPap: MTLComputePipelineState? = nil,
        pcgXR: MTLComputePipelineState? = nil,
        pcgP: MTLComputePipelineState? = nil,
        bicgR0: MTLComputePipelineState? = nil,
        bicgCopy: MTLComputePipelineState? = nil,
        bicgRhv: MTLComputePipelineState? = nil,
        bicgS: MTLComputePipelineState? = nil,
        bicgXEarly: MTLComputePipelineState? = nil,
        bicgT: MTLComputePipelineState? = nil,
        bicgXR: MTLComputePipelineState? = nil,
        bicgP: MTLComputePipelineState? = nil
    ) {
        self.scaleScan = scaleScan
        self.scaleP2 = scaleP2
        self.initK = initK
        self.reduceP2 = reduceP2
        self.finalize = finalize
        self.pcgR0 = pcgR0
        self.pcgZ = pcgZ
        self.pcgPap = pcgPap
        self.pcgXR = pcgXR
        self.pcgP = pcgP
        self.bicgR0 = bicgR0
        self.bicgCopy = bicgCopy
        self.bicgRhv = bicgRhv
        self.bicgS = bicgS
        self.bicgXEarly = bicgXEarly
        self.bicgT = bicgT
        self.bicgXR = bicgXR
        self.bicgP = bicgP
    }
}

internal func _lamKrylovRun(
    device: MTLDevice,
    psos: _LamKrylovPSOs,
    isBiCGSTAB: Bool,
    isF32: Bool,
    rhsBuf: MTLBuffer,
    x0Buf: MTLBuffer,
    opInBuf: MTLBuffer,
    opOutBuf: MTLBuffer,
    preInBuf: MTLBuffer,
    preOutBuf: MTLBuffer,
    outBuf: MTLBuffer,
    n: Int,
    hostBuf: MTLBuffer,
    tolOff: Int,
    tolFltOff: Int,
    maxItOff: Int,
    maxItFltOff: Int,
    faultBuf: MTLBuffer,
    ensureEnc: () throws -> MTLComputeCommandEncoder,
    flushGPU: () throws -> Void,
    runOp: () throws -> Void,
    runPre: () throws -> Void
) throws {
    let tolFlt = _lamLoadHost(hostBuf, offset: tolFltOff, as: UInt32.self)
    let maxFlt = _lamLoadHost(hostBuf, offset: maxItFltOff, as: UInt32.self)
    let inFlt = tolFlt | maxFlt
    _lamOrFault(faultBuf, inFlt)
    if n < 0 { _lamOrFault(faultBuf, LaminateFault.oob.rawValue); return }
    if n == 0 { return }
    let tol = Double(bitPattern: _lamLoadHost(hostBuf, offset: tolOff, as: UInt64.self))
    let maxIt = Int(_lamLoadHost(hostBuf, offset: maxItOff, as: Int32.self))
    let isF32U: UInt32 = isF32 ? 1 : 0
    let ng = Swift.min(256, (n + 255) / 256)
    let nU = UInt32(bitPattern: Int32(n))
    let ngU = UInt32(bitPattern: Int32(ng))

    func allocPriv(_ bytes: Int, _ label: String) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
            throw LaminateRuntimeError.metalAllocationFailed(label)
        }
        return b
    }
    let vecBytes = n * 8
    let bufB = try allocPriv(vecBytes, "krylov b")
    let bufX = try allocPriv(vecBytes, "krylov x")
    let bufR = try allocPriv(vecBytes, "krylov r")
    let bufP = try allocPriv(vecBytes, "krylov p")
    let partBuf = try allocPriv(4096, "krylov partial")
    let ctrlBuf = try _lamAllocBuffer(device: device, byteCount: 80)
    memset(ctrlBuf.contents(), 0, 80)

    func dispP2(_ enc: MTLComputeCommandEncoder, mode: UInt32) {
        var pr = SIMD4<UInt32>(nU, ngU, isF32U, mode)
        enc.setComputePipelineState(psos.reduceP2)
        enc.setBuffer(partBuf, offset: 0, index: 0)
        enc.setBuffer(partBuf, offset: 2048, index: 1)
        enc.setBuffer(ctrlBuf, offset: 0, index: 2)
        enc.setBuffer(faultBuf, offset: 0, index: 3)
        enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    func disp1D(_ enc: MTLComputeCommandEncoder, _ pso: MTLComputePipelineState) {
        let tg = Swift.max(1, Swift.min(256, pso.maxTotalThreadsPerThreadgroup))
        enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }
    let tgSize = MTLSize(width: 256, height: 1, depth: 1)
    let gridGroups = MTLSize(width: ng, height: 1, depth: 1)

    // Step 1: Exponent scale scan + power-of-2 scaled Init + normB2 reduction (ONE command buffer)
    do {
        let enc = try ensureEnc()
        var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
        enc.setComputePipelineState(psos.scaleScan)
        enc.setBuffer(rhsBuf, offset: 0, index: 0)
        enc.setBuffer(x0Buf, offset: 0, index: 1)
        enc.setBuffer(partBuf, offset: 0, index: 2)
        enc.setBuffer(ctrlBuf, offset: 0, index: 3)
        enc.setBuffer(faultBuf, offset: 0, index: 4)
        enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
        enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)

        enc.setComputePipelineState(psos.scaleP2)
        enc.setBuffer(partBuf, offset: 0, index: 0)
        enc.setBuffer(ctrlBuf, offset: 0, index: 1)
        enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: tgSize)

        enc.setComputePipelineState(psos.initK)
        enc.setBuffer(rhsBuf, offset: 0, index: 0)
        enc.setBuffer(x0Buf, offset: 0, index: 1)
        enc.setBuffer(bufB, offset: 0, index: 2)
        enc.setBuffer(bufX, offset: 0, index: 3)
        enc.setBuffer(opInBuf, offset: 0, index: 4)
        enc.setBuffer(partBuf, offset: 0, index: 5)
        enc.setBuffer(ctrlBuf, offset: 0, index: 6)
        enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 7)
        enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
        dispP2(enc, mode: 0)
        try flushGPU()
    }

    let initFlags = _lamLoadHost(ctrlBuf, offset: 68, as: UInt32.self)
    var badIn = (inFlt != 0) || ((initFlags & 1) != 0)
    if !badIn && (!tol.isFinite || tol < 0.0 || maxIt < 0) {
        _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue)
        badIn = true
    }

    if !badIn {
        let normBKb = Double(bitPattern: _lamLoadHost(ctrlBuf, offset: 0, as: UInt64.self)).squareRoot()
        let kSys = Int(_lamLoadHost(ctrlBuf, offset: 72, as: Int32.self))
        let kB = Int(_lamLoadHost(ctrlBuf, offset: 76, as: Int32.self))
        let denomScaled = normBKb > 0.0 ? Foundation.scalbn(normBKb, kSys - kB) : Foundation.scalbn(1.0, kSys)
        let tolAbs = tol * denomScaled
        let savedFlt = _lamLoadHost(faultBuf, offset: 0, as: UInt32.self)
        _lamStoreHost(faultBuf, offset: 0, value: UInt32(0))
        var conv = false

        if !isBiCGSTAB {
            let bufZ = try allocPriv(vecBytes, "krylov z")
            let bufAp = try allocPriv(vecBytes, "krylov ap")
            let pR0 = psos.pcgR0!, pZ = psos.pcgZ!, pPap = psos.pcgPap!, pXR = psos.pcgXR!, pP = psos.pcgP!
            try runOp()
            do {
                let enc = try ensureEnc()
                var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
                enc.setComputePipelineState(pR0)
                enc.setBuffer(bufB, offset: 0, index: 0)
                enc.setBuffer(opOutBuf, offset: 0, index: 1)
                enc.setBuffer(bufR, offset: 0, index: 2)
                enc.setBuffer(preInBuf, offset: 0, index: 3)
                enc.setBuffer(partBuf, offset: 0, index: 4)
                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
                enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
                dispP2(enc, mode: 0)
                try flushGPU()
            }
            if _lamLoadHost(faultBuf, offset: 0, as: UInt32.self) != 0 {
                badIn = true; conv = true
            } else {
                let nr2 = Double(bitPattern: _lamLoadHost(ctrlBuf, offset: 0, as: UInt64.self))
                if !nr2.isFinite {
                    _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
                    badIn = true
                } else if nr2.squareRoot() <= tolAbs {
                    conv = true
                } else if maxIt > 0 {
                    try runPre()
                    do {
                        let enc = try ensureEnc()
                        var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
                        enc.setComputePipelineState(pZ)
                        enc.setBuffer(bufR, offset: 0, index: 0)
                        enc.setBuffer(preOutBuf, offset: 0, index: 1)
                        enc.setBuffer(bufZ, offset: 0, index: 2)
                        enc.setBuffer(bufP, offset: 0, index: 3)
                        enc.setBuffer(opInBuf, offset: 0, index: 4)
                        enc.setBuffer(partBuf, offset: 0, index: 5)
                        enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 6)
                        enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
                        dispP2(enc, mode: 2)
                        try flushGPU()
                    }
                    let stZ0 = _lamLoadHost(ctrlBuf, offset: 64, as: UInt32.self)
                    if stZ0 == 1 {
                        badIn = true; conv = true
                    } else if stZ0 == 2 {
                        _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue)
                        badIn = true
                    } else {
                        for iter in 0..<maxIt {
                            try runOp()
                            do {
                                let enc = try ensureEnc()
                                var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
                                enc.setComputePipelineState(pPap)
                                enc.setBuffer(bufP, offset: 0, index: 0)
                                enc.setBuffer(opOutBuf, offset: 0, index: 1)
                                enc.setBuffer(bufAp, offset: 0, index: 2)
                                enc.setBuffer(partBuf, offset: 0, index: 3)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
                                enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
                                dispP2(enc, mode: 3)
                                enc.setComputePipelineState(pXR)
                                enc.setBuffer(bufX, offset: 0, index: 0)
                                enc.setBuffer(bufR, offset: 0, index: 1)
                                enc.setBuffer(bufP, offset: 0, index: 2)
                                enc.setBuffer(bufAp, offset: 0, index: 3)
                                enc.setBuffer(preInBuf, offset: 0, index: 4)
                                enc.setBuffer(partBuf, offset: 0, index: 5)
                                enc.setBuffer(ctrlBuf, offset: 0, index: 6)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 7)
                                enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
                                dispP2(enc, mode: 0)
                                try flushGPU()
                            }
                            let stA = _lamLoadHost(ctrlBuf, offset: 64, as: UInt32.self)
                            if stA == 1 { badIn = true; conv = true; break }
                            if stA == 2 { _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue); badIn = true; break }
                            let nr = Double(bitPattern: _lamLoadHost(ctrlBuf, offset: 0, as: UInt64.self))
                            if !nr.isFinite { _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue); badIn = true; break }
                            if nr.squareRoot() <= tolAbs { conv = true; break }
                            if iter + 1 >= maxIt { break }

                            try runPre()
                            do {
                                let enc = try ensureEnc()
                                var pr = SIMD4<UInt32>(nU, ngU, isF32U, 1)
                                enc.setComputePipelineState(pZ)
                                enc.setBuffer(bufR, offset: 0, index: 0)
                                enc.setBuffer(preOutBuf, offset: 0, index: 1)
                                enc.setBuffer(bufZ, offset: 0, index: 2)
                                enc.setBuffer(bufP, offset: 0, index: 3)
                                enc.setBuffer(opInBuf, offset: 0, index: 4)
                                enc.setBuffer(partBuf, offset: 0, index: 5)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 6)
                                enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
                                dispP2(enc, mode: 4)
                                enc.setComputePipelineState(pP)
                                enc.setBuffer(bufZ, offset: 0, index: 0)
                                enc.setBuffer(bufP, offset: 0, index: 1)
                                enc.setBuffer(opInBuf, offset: 0, index: 2)
                                enc.setBuffer(ctrlBuf, offset: 0, index: 3)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
                                disp1D(enc, pP)
                                try flushGPU()
                            }
                            let stB = _lamLoadHost(ctrlBuf, offset: 64, as: UInt32.self)
                            if stB == 1 { badIn = true; conv = true; break }
                            if stB == 2 { _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue); badIn = true; break }
                        }
                    }
                }
            }
        } else {
            let bufRHat = try allocPriv(vecBytes, "krylov rHat")
            let bufV = try allocPriv(vecBytes, "krylov v")
            let bufS = try allocPriv(vecBytes, "krylov s")
            let bufPHat = try allocPriv(vecBytes, "krylov pHat")
            let bufSHat = try allocPriv(vecBytes, "krylov sHat")
            let bufT = try allocPriv(vecBytes, "krylov t")
            let bR0 = psos.bicgR0!, bCopy = psos.bicgCopy!, bRhv = psos.bicgRhv!, bS = psos.bicgS!
            let bXEarly = psos.bicgXEarly!, bT = psos.bicgT!, bXR = psos.bicgXR!, bP = psos.bicgP!
            try runOp()
            do {
                let enc = try ensureEnc()
                var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
                enc.setComputePipelineState(bR0)
                enc.setBuffer(bufB, offset: 0, index: 0)
                enc.setBuffer(opOutBuf, offset: 0, index: 1)
                enc.setBuffer(bufR, offset: 0, index: 2)
                enc.setBuffer(bufRHat, offset: 0, index: 3)
                enc.setBuffer(bufP, offset: 0, index: 4)
                enc.setBuffer(preInBuf, offset: 0, index: 5)
                enc.setBuffer(partBuf, offset: 0, index: 6)
                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 7)
                enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
                dispP2(enc, mode: 7)
                try flushGPU()
            }
            if _lamLoadHost(faultBuf, offset: 0, as: UInt32.self) != 0 {
                badIn = true; conv = true
            } else {
                let nr2 = Double(bitPattern: _lamLoadHost(ctrlBuf, offset: 0, as: UInt64.self))
                if !nr2.isFinite {
                    _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue)
                    badIn = true
                } else if nr2.squareRoot() <= tolAbs {
                    conv = true
                } else if maxIt > 0 {
                    if nr2 == 0.0 {
                        _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue)
                        badIn = true
                    } else {
                        for iter in 0..<maxIt {
                            if iter > 0 {
                                let enc = try ensureEnc()
                                var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
                                enc.setComputePipelineState(bP)
                                enc.setBuffer(bufR, offset: 0, index: 0)
                                enc.setBuffer(bufP, offset: 0, index: 1)
                                enc.setBuffer(bufV, offset: 0, index: 2)
                                enc.setBuffer(preInBuf, offset: 0, index: 3)
                                enc.setBuffer(ctrlBuf, offset: 0, index: 4)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
                                disp1D(enc, bP)
                            }
                            try runPre()
                            do {
                                let enc = try ensureEnc()
                                var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
                                enc.setComputePipelineState(bCopy)
                                enc.setBuffer(preOutBuf, offset: 0, index: 0)
                                enc.setBuffer(bufPHat, offset: 0, index: 1)
                                enc.setBuffer(opInBuf, offset: 0, index: 2)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
                                disp1D(enc, bCopy)
                                try flushGPU()
                            }
                            if _lamLoadHost(faultBuf, offset: 0, as: UInt32.self) != 0 { badIn = true; conv = true; break }

                            try runOp()
                            do {
                                let enc = try ensureEnc()
                                var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
                                enc.setComputePipelineState(bRhv)
                                enc.setBuffer(bufRHat, offset: 0, index: 0)
                                enc.setBuffer(opOutBuf, offset: 0, index: 1)
                                enc.setBuffer(bufV, offset: 0, index: 2)
                                enc.setBuffer(partBuf, offset: 0, index: 3)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
                                enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
                                dispP2(enc, mode: 5)
                                enc.setComputePipelineState(bS)
                                enc.setBuffer(bufR, offset: 0, index: 0)
                                enc.setBuffer(bufV, offset: 0, index: 1)
                                enc.setBuffer(bufS, offset: 0, index: 2)
                                enc.setBuffer(preInBuf, offset: 0, index: 3)
                                enc.setBuffer(partBuf, offset: 0, index: 4)
                                enc.setBuffer(ctrlBuf, offset: 0, index: 5)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 6)
                                enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
                                dispP2(enc, mode: 0)
                                try flushGPU()
                            }
                            let st1 = _lamLoadHost(ctrlBuf, offset: 64, as: UInt32.self)
                            if st1 == 1 { badIn = true; conv = true; break }
                            if st1 == 2 { _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue); badIn = true; break }
                            let ns2 = Double(bitPattern: _lamLoadHost(ctrlBuf, offset: 0, as: UInt64.self))
                            if !ns2.isFinite { _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue); badIn = true; break }
                            if ns2.squareRoot() <= tolAbs {
                                let enc = try ensureEnc()
                                var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
                                enc.setComputePipelineState(bXEarly)
                                enc.setBuffer(bufX, offset: 0, index: 0)
                                enc.setBuffer(bufPHat, offset: 0, index: 1)
                                enc.setBuffer(ctrlBuf, offset: 0, index: 2)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
                                disp1D(enc, bXEarly)
                                conv = true; break
                            }

                            try runPre()
                            do {
                                let enc = try ensureEnc()
                                var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
                                enc.setComputePipelineState(bCopy)
                                enc.setBuffer(preOutBuf, offset: 0, index: 0)
                                enc.setBuffer(bufSHat, offset: 0, index: 1)
                                enc.setBuffer(opInBuf, offset: 0, index: 2)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
                                disp1D(enc, bCopy)
                                try flushGPU()
                            }
                            if _lamLoadHost(faultBuf, offset: 0, as: UInt32.self) != 0 { badIn = true; conv = true; break }

                            try runOp()
                            do {
                                let enc = try ensureEnc()
                                var pr = SIMD4<UInt32>(nU, ngU, isF32U, 0)
                                enc.setComputePipelineState(bT)
                                enc.setBuffer(bufS, offset: 0, index: 0)
                                enc.setBuffer(opOutBuf, offset: 0, index: 1)
                                enc.setBuffer(bufT, offset: 0, index: 2)
                                enc.setBuffer(partBuf, offset: 0, index: 3)
                                enc.setBuffer(partBuf, offset: 2048, index: 4)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
                                enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
                                dispP2(enc, mode: 6)
                                enc.setComputePipelineState(bXR)
                                enc.setBuffer(bufX, offset: 0, index: 0)
                                enc.setBuffer(bufR, offset: 0, index: 1)
                                enc.setBuffer(bufRHat, offset: 0, index: 2)
                                enc.setBuffer(bufS, offset: 0, index: 3)
                                enc.setBuffer(bufT, offset: 0, index: 4)
                                enc.setBuffer(bufPHat, offset: 0, index: 5)
                                enc.setBuffer(bufSHat, offset: 0, index: 6)
                                enc.setBuffer(partBuf, offset: 0, index: 7)
                                enc.setBuffer(partBuf, offset: 2048, index: 8)
                                enc.setBuffer(ctrlBuf, offset: 0, index: 9)
                                enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 10)
                                enc.dispatchThreadgroups(gridGroups, threadsPerThreadgroup: tgSize)
                                dispP2(enc, mode: 8)
                                try flushGPU()
                            }
                            let st2 = _lamLoadHost(ctrlBuf, offset: 64, as: UInt32.self)
                            if st2 == 1 { badIn = true; conv = true; break }
                            if st2 == 2 { _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue); badIn = true; break }
                            let nr = Double(bitPattern: _lamLoadHost(ctrlBuf, offset: 0, as: UInt64.self))
                            if !nr.isFinite { _lamOrFault(faultBuf, LaminateFault.nonfinite.rawValue); badIn = true; break }
                            if nr.squareRoot() <= tolAbs { conv = true; break }
                            if iter + 1 >= maxIt { break }
                            let fl2 = _lamLoadHost(ctrlBuf, offset: 68, as: UInt32.self)
                            if fl2 == 2 { _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue); badIn = true; break }
                        }
                    }
                }
            }
        }
        try flushGPU()
        _lamOrFault(faultBuf, savedFlt)
        if !conv { _lamOrFault(faultBuf, LaminateFault.noConverge.rawValue) }
    }

    do {
        let enc = try ensureEnc()
        var pr = SIMD4<UInt32>(nU, ngU, isF32U, badIn ? 1 : 0)
        enc.setComputePipelineState(psos.finalize)
        enc.setBuffer(bufX, offset: 0, index: 0)
        enc.setBuffer(outBuf, offset: 0, index: 1)
        enc.setBuffer(ctrlBuf, offset: 0, index: 2)
        enc.setBuffer(faultBuf, offset: 0, index: 3)
        enc.setBytes(&pr, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
        disp1D(enc, psos.finalize)
    }
}
`)
	return sb.String()
}

func swiftDimExpr(d LayDim, dimVar func(dp string) string) string {
	if d.Concrete > 0 {
		return strconv.Itoa(d.Concrete)
	}
	if len(d.Atoms) == 0 {
		return "0"
	}
	parts := make([]string, len(d.Atoms))
	for i, a := range d.Atoms {
		if _, err := strconv.Atoi(a); err == nil {
			parts[i] = a
		} else {
			parts[i] = dimVar(a)
		}
	}
	if len(parts) == 1 {
		return parts[0]
	}
	return "(" + strings.Join(parts, " * ") + ")"
}

func (g *swiftGenCtx) buildInputLeafBindings(
	params []ast.KernelParam,
	dimParams []string,
	abiInputs []LayLeafABI,
	paramExprFn func(i int, p ast.KernelParam) string,
) (unboundDims []string, lines []string, inBufVars map[string]string, hostWriteLines []string, err error) {
	inBufVars = map[string]string{}
	boundDimExpr := map[string]string{}
	leafIdx := 0

	var bindRec func(ty ast.TypeExpr, expr string, label string) error
	bindRec = func(ty ast.TypeExpr, expr string, label string) error {
		switch ty.Kind {
		case ast.TypeBuiltin:
			if ty.Name == "ZeroCot" {
				return nil
			}
			in := abiInputs[leafIdx]
			leafIdx++
			abiVal := g.emitPackAPIToABIExpr(ty, in.HostShape, expr)
			hostWriteLines = append(hostWriteLines, fmt.Sprintf("_lamStoreHost(_hostBuf, offset: %d, value: %s)", -leafIdx, abiVal))
			return nil

		case ast.TypeArray:
			if isRuntimeLayArrayType(ty) {
				in := abiInputs[leafIdx]
				leafIdx++
				bufVar := fmt.Sprintf("_inBuf_%d", leafIdx)
				inBufVars[in.Name] = bufVar
				if ty.IsBuf2D {
					if len(ty.RowsDim.Atoms) == 1 {
						a := ty.RowsDim.Atoms[0]
						if n, cErr := strconv.Atoi(a); cErr == nil {
							lines = append(lines, fmt.Sprintf("if (%s).rows != %d { throw LaminateFault.oob }", expr, n))
						} else if prev, seen := boundDimExpr[a]; seen {
							lines = append(lines, fmt.Sprintf("if (%s).rows != %s { throw LaminateFault.oob }", expr, prev))
						} else {
							dv := "_dim_" + sanitizeABIIdent(a)
							lines = append(lines, fmt.Sprintf("let %s: Int = (%s).rows", dv, expr))
							boundDimExpr[a] = dv
						}
					}
					if len(ty.ColsDim.Atoms) == 1 {
						a := ty.ColsDim.Atoms[0]
						if n, cErr := strconv.Atoi(a); cErr == nil {
							lines = append(lines, fmt.Sprintf("if (%s).cols != %d { throw LaminateFault.oob }", expr, n))
						} else if prev, seen := boundDimExpr[a]; seen {
							lines = append(lines, fmt.Sprintf("if (%s).cols != %s { throw LaminateFault.oob }", expr, prev))
						} else {
							dv := "_dim_" + sanitizeABIIdent(a)
							lines = append(lines, fmt.Sprintf("let %s: Int = (%s).cols", dv, expr))
							boundDimExpr[a] = dv
						}
					}
					lines = append(lines, fmt.Sprintf("do {\n            let (_p, _ov) = (%s).rows.multipliedReportingOverflow(by: (%s).cols)\n            if (%s).rows < 0 || (%s).cols < 0 || _ov || (%s).elements.count != _p { throw LaminateFault.oob }\n        }",
						expr, expr, expr, expr, expr))
					lines = append(lines, g.emitMakeMTLBufferFromArray(*ty.Elem, in.ElemShape, fmt.Sprintf("(%s).elements", expr), bufVar))
				} else {
					if len(ty.Dim.Atoms) == 1 {
						a := ty.Dim.Atoms[0]
						if n, cErr := strconv.Atoi(a); cErr == nil {
							lines = append(lines, fmt.Sprintf("if (%s).count != %d { throw LaminateFault.oob }", expr, n))
						} else if prev, seen := boundDimExpr[a]; seen {
							lines = append(lines, fmt.Sprintf("if (%s).count != %s { throw LaminateFault.oob }", expr, prev))
						} else {
							dv := "_dim_" + sanitizeABIIdent(a)
							lines = append(lines, fmt.Sprintf("let %s: Int = (%s).count", dv, expr))
							boundDimExpr[a] = dv
						}
					}
					lines = append(lines, g.emitMakeMTLBufferFromArray(*ty.Elem, in.ElemShape, expr, bufVar))
				}
				return nil
			}
			in := abiInputs[leafIdx]
			leafIdx++
			abiVal := g.emitPackAPIToABIExpr(ty, in.HostShape, expr)
			hostWriteLines = append(hostWriteLines, fmt.Sprintf("_lamStoreHost(_hostBuf, offset: %d, value: %s)", -leafIdx, abiVal))
			return nil

		case ast.TypeTuple:
			if g.typeHasRuntimeBuf(ty) {
				for i, el := range ty.Tuple {
					if err := bindRec(el, fmt.Sprintf("(%s).%d", expr, i), fmt.Sprintf("%s.%d", label, i)); err != nil {
						return err
					}
				}
				return nil
			}
			anon := 0
			sh, rErr := ResolveTypeExpr(g.corpus, ty, nil, &anon, true)
			if rErr != nil {
				return rErr
			}
			sh = DefaultConcreteShape(sh)
			if sh.Kind == KindZeroCot {
				return nil
			}
			in := abiInputs[leafIdx]
			leafIdx++
			if sz, _ := LayElemLayout(sh, TargetMetal); sz == 0 {
				return nil
			}
			abiVal := g.emitPackAPIToABIExpr(ty, in.HostShape, expr)
			hostWriteLines = append(hostWriteLines, fmt.Sprintf("_lamStoreHost(_hostBuf, offset: %d, value: %s)", -leafIdx, abiVal))
			return nil

		case ast.TypeNamed:
			sd, ok := g.shapeMap[ty.Name]
			if ok && shapeDeclIsLayContainer(sd) {
				dimSub := map[string]ast.DimSpec{}
				for i, dp := range sd.DimParams {
					if i < len(ty.TypeArgs) {
						dimSub[dp] = ty.TypeArgs[i]
					}
				}
				for _, sl := range sd.Slots {
					slTy := substituteDimSpecInType(sl.Type, dimSub)
					if err := bindRec(slTy, fmt.Sprintf("(%s).%s", expr, swiftIdent(sl.Name)), label+"."+sl.Name); err != nil {
						return err
					}
				}
				return nil
			}
			anon := 0
			sh, rErr := ResolveTypeExpr(g.corpus, ty, nil, &anon, true)
			if rErr != nil {
				return rErr
			}
			sh = DefaultConcreteShape(sh)
			if sh.Kind == KindZeroCot {
				return nil
			}
			in := abiInputs[leafIdx]
			leafIdx++
			if sz, _ := LayElemLayout(sh, TargetMetal); sz == 0 {
				return nil
			}
			abiVal := g.emitPackAPIToABIExpr(ty, in.HostShape, expr)
			hostWriteLines = append(hostWriteLines, fmt.Sprintf("_lamStoreHost(_hostBuf, offset: %d, value: %s)", -leafIdx, abiVal))
			return nil
		}
		return fmt.Errorf("unsupported Swift parameter type %s", ast.FormatTypeExpr(ty))
	}

	for i, p := range params {
		if err := bindRec(p.Type, paramExprFn(i, p), p.Name); err != nil {
			return nil, nil, nil, nil, err
		}
	}
	for _, dp := range dimParams {
		if _, ok := boundDimExpr[dp]; !ok {
			unboundDims = append(unboundDims, dp)
		}
	}
	return unboundDims, lines, inBufVars, hostWriteLines, nil
}

func substituteDimSpecInType(t ast.TypeExpr, sub map[string]ast.DimSpec) ast.TypeExpr {
	if len(sub) == 0 {
		return t
	}
	out := t.Clone()
	mapDS := func(ds ast.DimSpec) ast.DimSpec {
		if ds.IsEmpty {
			return ds
		}
		var atoms []string
		for _, a := range ds.Atoms {
			if rep, ok := sub[a]; ok && !rep.IsEmpty {
				atoms = append(atoms, rep.Atoms...)
			} else {
				atoms = append(atoms, a)
			}
		}
		return ast.DimSpec{Atoms: atoms}
	}
	switch out.Kind {
	case ast.TypeArray:
		out.Dim = mapDS(out.Dim)
		out.RowsDim = mapDS(out.RowsDim)
		out.ColsDim = mapDS(out.ColsDim)
		if out.Elem != nil {
			el := substituteDimSpecInType(*out.Elem, sub)
			out.Elem = &el
		}
	case ast.TypeTuple:
		for i := range out.Tuple {
			out.Tuple[i] = substituteDimSpecInType(out.Tuple[i], sub)
		}
	case ast.TypeNamed:
		for i := range out.TypeArgs {
			out.TypeArgs[i] = mapDS(out.TypeArgs[i])
		}
	}
	return out
}

func (g *swiftGenCtx) typeHasRuntimeBuf(t ast.TypeExpr) bool {
	switch t.Kind {
	case ast.TypeArray:
		return isRuntimeLayArrayType(t)
	case ast.TypeTuple:
		for _, el := range t.Tuple {
			if g.typeHasRuntimeBuf(el) {
				return true
			}
		}
	case ast.TypeNamed:
		if sd, ok := g.shapeMap[t.Name]; ok && shapeDeclIsLayContainer(sd) {
			return true
		}
	}
	return false
}

func (g *swiftGenCtx) emitMakeMTLBufferFromArray(elemTy ast.TypeExpr, elemShape Shape, arrExpr string, dstVar string) string {
	elemShape = DefaultConcreteShape(elemShape)
	if g.isValueBitwiseIdentical(elemTy) {
		return fmt.Sprintf("let %s = try _lamMakeBuffer(device: self.device, array: %s)", dstVar, arrExpr)
	}
	packedExpr := fmt.Sprintf("(%s).map { _el in %s }", arrExpr, g.emitPackAPIToABIExpr(elemTy, elemShape, "_el"))
	return fmt.Sprintf("let %s = try _lamMakeBuffer(device: self.device, array: %s)", dstVar, packedExpr)
}

func (g *swiftGenCtx) emitReadArrayFromMTLBuffer(elemTy ast.TypeExpr, elemShape Shape, bufExpr string, countExpr string) string {
	elemShape = DefaultConcreteShape(elemShape)
	abiTy := g.swiftABITypeForShape(elemShape)
	if g.isValueBitwiseIdentical(elemTy) {
		return fmt.Sprintf("_lamReadBuffer(%s, count: %s, as: %s.self)", bufExpr, countExpr, g.swiftAPIType(elemTy))
	}
	unp := g.emitUnpackABIToAPIExpr(elemTy, elemShape, "_raw")
	return fmt.Sprintf("_lamReadBuffer(%s, count: %s, as: %s.self).map { _raw in %s }", bufExpr, countExpr, abiTy, unp)
}

func (g *swiftGenCtx) buildOutputUnpackExpr(
	ty ast.TypeExpr,
	km *swiftKernelMetalPlan,
	outLeafIdx *int,
	dimExpr func(dp string) string,
) (string, error) {
	dimSpecExpr := func(ds ast.DimSpec) string {
		if ds.IsEmpty || len(ds.Atoms) == 0 {
			return "0"
		}
		parts := make([]string, len(ds.Atoms))
		for i, a := range ds.Atoms {
			if _, err := strconv.Atoi(a); err == nil {
				parts[i] = a
			} else {
				parts[i] = dimExpr(a)
			}
		}
		if len(parts) == 1 {
			return parts[0]
		}
		return "(" + strings.Join(parts, " * ") + ")"
	}

	switch ty.Kind {
	case ast.TypeBuiltin:
		if ty.Name == "ZeroCot" {
			return "()", nil
		}
		idx := *outLeafIdx
		*outLeafIdx++
		outABI := km.Plan.Outputs[idx]
		hv := km.OutHostByIndex[idx]
		off := km.ValOffsets[hv]
		abiTy := g.swiftABITypeForShape(outABI.HostShape)
		rawRead := fmt.Sprintf("_lamLoadHost(_hostBuf, offset: %d, as: %s.self)", off, abiTy)
		return g.emitUnpackABIToAPIExpr(ty, outABI.HostShape, rawRead), nil

	case ast.TypeArray:
		if isRuntimeLayArrayType(ty) {
			idx := *outLeafIdx
			*outLeafIdx++
			outABI := km.Plan.Outputs[idx]
			bufVar := fmt.Sprintf("_outBuf_%d", idx)
			cntExpr := swiftDimExpr(outABI.Dim, dimExpr)
			arrRead := g.emitReadArrayFromMTLBuffer(*ty.Elem, outABI.ElemShape, bufVar, cntExpr)
			if ty.IsBuf2D {
				rExpr := dimSpecExpr(ty.RowsDim)
				cExpr := dimSpecExpr(ty.ColsDim)
				return fmt.Sprintf("try LaminateBuf2D(rows: %s, cols: %s, elements: %s)", rExpr, cExpr, arrRead), nil
			}
			return arrRead, nil
		}
		idx := *outLeafIdx
		*outLeafIdx++
		outABI := km.Plan.Outputs[idx]
		hv := km.OutHostByIndex[idx]
		off := km.ValOffsets[hv]
		abiTy := g.swiftABITypeForShape(outABI.HostShape)
		rawRead := fmt.Sprintf("_lamLoadHost(_hostBuf, offset: %d, as: %s.self)", off, abiTy)
		return g.emitUnpackABIToAPIExpr(ty, outABI.HostShape, rawRead), nil

	case ast.TypeTuple:
		if g.typeHasRuntimeBuf(ty) {
			parts := make([]string, len(ty.Tuple))
			for i, el := range ty.Tuple {
				p, err := g.buildOutputUnpackExpr(el, km, outLeafIdx, dimExpr)
				if err != nil {
					return "", err
				}
				parts[i] = p
			}
			return "(" + strings.Join(parts, ", ") + ")", nil
		}
		anon := 0
		sh, err := ResolveTypeExpr(g.corpus, ty, nil, &anon, true)
		if err != nil {
			return "", err
		}
		sh = DefaultConcreteShape(sh)
		if sh.Kind == KindZeroCot {
			return "()", nil
		}
		idx := *outLeafIdx
		*outLeafIdx++
		if sz, _ := LayElemLayout(sh, TargetMetal); sz == 0 {
			return "()", nil
		}
		outABI := km.Plan.Outputs[idx]
		hv := km.OutHostByIndex[idx]
		off := km.ValOffsets[hv]
		abiTy := g.swiftABITypeForShape(outABI.HostShape)
		rawRead := fmt.Sprintf("_lamLoadHost(_hostBuf, offset: %d, as: %s.self)", off, abiTy)
		return g.emitUnpackABIToAPIExpr(ty, outABI.HostShape, rawRead), nil

	case ast.TypeNamed:
		sd, ok := g.shapeMap[ty.Name]
		if ok && shapeDeclIsLayContainer(sd) {
			dimSub := map[string]ast.DimSpec{}
			for i, dp := range sd.DimParams {
				if i < len(ty.TypeArgs) {
					dimSub[dp] = ty.TypeArgs[i]
				}
			}
			var args []string
			for _, sl := range sd.Slots {
				if sl.Type.Kind == ast.TypeBuiltin && sl.Type.Name == "ZeroCot" {
					continue
				}
				slTy := substituteDimSpecInType(sl.Type, dimSub)
				valStr, err := g.buildOutputUnpackExpr(slTy, km, outLeafIdx, dimExpr)
				if err != nil {
					return "", err
				}
				args = append(args, fmt.Sprintf("%s: %s", swiftIdent(sl.Name), valStr))
			}
			ctor := g.swiftAPIType(ty)
			return fmt.Sprintf("%s(%s)", ctor, strings.Join(args, ", ")), nil
		}
		anon := 0
		sh, err := ResolveTypeExpr(g.corpus, ty, nil, &anon, true)
		if err != nil {
			return "", err
		}
		sh = DefaultConcreteShape(sh)
		if sh.Kind == KindZeroCot {
			return "()", nil
		}
		idx := *outLeafIdx
		*outLeafIdx++
		if sz, _ := LayElemLayout(sh, TargetMetal); sz == 0 {
			ctor := g.swiftAPIType(ty)
			return ctor + "()", nil
		}
		outABI := km.Plan.Outputs[idx]
		hv := km.OutHostByIndex[idx]
		off := km.ValOffsets[hv]
		abiTy := g.swiftABITypeForShape(outABI.HostShape)
		rawRead := fmt.Sprintf("_lamLoadHost(_hostBuf, offset: %d, as: %s.self)", off, abiTy)
		return g.emitUnpackABIToAPIExpr(ty, outABI.HostShape, rawRead), nil
	}
	return "", fmt.Errorf("unsupported Swift output type %s", ast.FormatTypeExpr(ty))
}

func swiftHostPredExpr(preds []swiftHostPred) string {
	if len(preds) == 0 {
		return ""
	}
	parts := make([]string, len(preds))
	for i, hp := range preds {
		ty := "UInt8"
		if hp.CondBytes == 4 {
			ty = "UInt32"
		}
		cmp := "!= 0"
		if hp.Negate {
			cmp = "== 0"
		}
		parts[i] = fmt.Sprintf("(_lamLoadHost(_hostBuf, offset: %d, as: %s.self) %s)", hp.CondOff, ty, cmp)
	}
	return strings.Join(parts, " && ")
}

func swiftDimExprWithHost(d LayDim, dimVar func(dp string) string, km *swiftKernelMetalPlan, asInt bool) string {
	if d.HostVar != "" && km != nil {
		if off, ok := km.ValOffsets[d.HostVar]; ok && off >= 0 {
			e := fmt.Sprintf("_lamLoadHost(_hostBuf, offset: %d, as: Int32.self)", off)
			if asInt {
				return fmt.Sprintf("Int(%s)", e)
			}
			return e
		}
	}
	return swiftDimExpr(d, dimVar)
}

func (g *swiftGenCtx) emitSharedStageEncodeHelper(
	sb *strings.Builder,
	km *swiftKernelMetalPlan,
	psoIdxByName map[string]int,
	indent string,
) {
	plan := km.Plan
	var params []string
	params = append(params, "into _commandBuffer: MTLCommandBuffer", "hostBuf _hostBuf: MTLBuffer", "faultBuf _faultBuf: MTLBuffer")
	for _, dp := range plan.DimParams {
		params = append(params, fmt.Sprintf("_ _dim_%s_i32: Int32", sanitizeABIIdent(dp)))
	}
	inParamByID := map[string]string{}
	for ii, in := range plan.Inputs {
		if in.IsBuf {
			pn := fmt.Sprintf("_inBuf_%d", ii)
			params = append(params, fmt.Sprintf("_ %s: MTLBuffer", pn))
			inParamByID[in.Name] = pn
		}
	}
	outParamByIdx := map[int]string{}
	for oi, out := range plan.Outputs {
		if out.IsBuf {
			pn := fmt.Sprintf("_outBuf_%d", oi)
			params = append(params, fmt.Sprintf("_ %s: MTLBuffer", pn))
			outParamByIdx[oi] = pn
		}
	}
	fmt.Fprintf(sb, "\n%s@inline(never)\n%sprivate func _encodeStages(%s) throws {\n", indent, indent, strings.Join(params, ", "))
	g.emitStageEncodeLines(sb, km, psoIdxByName, func(bid string) string {
		if v, ok := inParamByID[bid]; ok {
			return v
		}
		if oi, ok := km.OutBufByID[bid]; ok {
			return outParamByIdx[oi]
		}
		return "_hostBuf"
	}, func(dp string) string {
		return "_dim_" + sanitizeABIIdent(dp) + "_i32"
	}, "_commandBuffer", indent+"    ")
	fmt.Fprintf(sb, "%s}\n", indent)
}

func emitSharedStageEncodeCall(
	sb *strings.Builder,
	km *swiftKernelMetalPlan,
	inBufExpr func(bid string) string,
	dimI32Expr func(dp string) string,
	cmdBufVar string,
	indent string,
) {
	plan := km.Plan
	args := []string{
		"into: " + cmdBufVar,
		"hostBuf: _hostBuf",
		"faultBuf: _faultBuf",
	}
	for _, dp := range plan.DimParams {
		args = append(args, dimI32Expr(dp))
	}
	for _, in := range plan.Inputs {
		if in.IsBuf {
			args = append(args, inBufExpr(in.Name))
		}
	}
	for oi, out := range plan.Outputs {
		if out.IsBuf {
			args = append(args, fmt.Sprintf("_outBuf_%d", oi))
		}
	}
	fmt.Fprintf(sb, "%stry _encodeStages(%s)\n", indent, strings.Join(args, ", "))
}

func (g *swiftGenCtx) emitStageEncodeLines(
	sb *strings.Builder,
	km *swiftKernelMetalPlan,
	psoIdxByName map[string]int,
	bufExprByID func(bid string) string,
	dimI32Expr func(dp string) string,
	cmdBufVar string,
	indent string,
) {
	lazyScratch := map[string]swiftScratchBuf{}
	for _, sc := range km.ScratchBufs {
		if sc.Dim.HostVar != "" {
			lazyScratch[sc.ID] = sc
			fmt.Fprintf(sb, "%svar _scr_%s: MTLBuffer? = nil\n", indent, sc.ID)
			continue
		}
		cntE := swiftDimExpr(sc.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) })
		fmt.Fprintf(sb, "%slet _scr_%s = try _lamAllocBuffer(device: self.device, byteCount: Swift.max(1, (%s)) * %d)\n",
			indent, sc.ID, cntE, sc.ElemBytes)
	}
	ensureLazyBuf := func(bid string, ind string) {
		if sc, ok := lazyScratch[bid]; ok {
			cntE := swiftDimExprWithHost(sc.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
			fmt.Fprintf(sb, "%sif _scr_%s == nil { _scr_%s = try _lamAllocBuffer(device: self.device, byteCount: Swift.max(1, (%s)) * %d) }\n",
				ind, sc.ID, sc.ID, cntE, sc.ElemBytes)
		}
	}
	resolveBuf := func(bid string) string {
		if _, isLazy := lazyScratch[bid]; isLazy {
			return "_scr_" + bid + "!"
		}
		for _, sc := range km.ScratchBufs {
			if sc.ID == bid {
				return "_scr_" + bid
			}
		}
		return bufExprByID(bid)
	}

	if len(km.Dispatches) == 0 {
		return
	}

	if !km.HasHostSync {
		// Untouched fast single-command-buffer path for non-solver kernels (zero regressions!).
		fmt.Fprintf(sb, "%sguard let _enc = %s.makeComputeCommandEncoder() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeComputeCommandEncoder\") }\n", indent, cmdBufVar)
		dispSeq := 0
		g.emitSwiftDispatchList(sb, km, km.Dispatches, psoIdxByName, resolveBuf, ensureLazyBuf, dimI32Expr, indent, false, &dispSeq)
		fmt.Fprintf(sb, "%s_enc.endEncoding()\n", indent)
		return
	}

	// Host-synchronized solver path (Phase 2: `luSolve`, `pcg`, `bicgstab`, `converge`):
	fmt.Fprintf(sb, "%svar _syncCB: MTLCommandBuffer? = nil\n", indent)
	fmt.Fprintf(sb, "%svar _syncEnc: MTLComputeCommandEncoder? = nil\n", indent)
	fmt.Fprintf(sb, "%sfunc _ensureEnc() throws -> MTLComputeCommandEncoder {\n", indent)
	fmt.Fprintf(sb, "%s    if let e = _syncEnc { return e }\n", indent)
	fmt.Fprintf(sb, "%s    guard let cb = self.commandQueue.makeCommandBuffer() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeCommandBuffer\") }\n", indent)
	fmt.Fprintf(sb, "%s    guard let enc = cb.makeComputeCommandEncoder() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeComputeCommandEncoder\") }\n", indent)
	fmt.Fprintf(sb, "%s    _syncCB = cb; _syncEnc = enc; return enc\n", indent)
	fmt.Fprintf(sb, "%s}\n", indent)
	fmt.Fprintf(sb, "%sfunc _flushGPU() throws {\n", indent)
	fmt.Fprintf(sb, "%s    if let e = _syncEnc { e.endEncoding(); _syncEnc = nil }\n", indent)
	fmt.Fprintf(sb, "%s    if let cb = _syncCB {\n", indent)
	fmt.Fprintf(sb, "%s        cb.commit(); cb.waitUntilCompleted(); _syncCB = nil\n", indent)
	fmt.Fprintf(sb, "%s        if cb.status == .error { throw LaminateRuntimeError.commandBufferFailed(cb.error?.localizedDescription ?? \"MTLCommandBuffer error\") }\n", indent)
	fmt.Fprintf(sb, "%s    }\n", indent)
	fmt.Fprintf(sb, "%s}\n", indent)
	dispSeq := 0
	g.emitSwiftDispatchList(sb, km, km.Dispatches, psoIdxByName, resolveBuf, ensureLazyBuf, dimI32Expr, indent, true, &dispSeq)
	fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
}

func (g *swiftGenCtx) emitSwiftDispatchList(
	sb *strings.Builder,
	km *swiftKernelMetalPlan,
	dispatches []swiftStageDispatch,
	psoIdxByName map[string]int,
	resolveBuf func(bid string) string,
	ensureLazyBuf func(bid, ind string),
	dimI32Expr func(dp string) string,
	indent string,
	useSyncEnc bool,
	dispSeq *int,
) {
	const swiftDispatchChunkSize = 24
	if len(dispatches) > swiftDispatchChunkSize {
		for start := 0; start < len(dispatches); start += swiftDispatchChunkSize {
			end := start + swiftDispatchChunkSize
			if end > len(dispatches) {
				end = len(dispatches)
			}
			chunkID := *dispSeq
			fmt.Fprintf(sb, "%s@inline(never) func _swChunk_%d() throws {\n", indent, chunkID)
			g.emitSwiftDispatchList(sb, km, dispatches[start:end], psoIdxByName, resolveBuf, ensureLazyBuf, dimI32Expr, indent+"    ", useSyncEnc, dispSeq)
			fmt.Fprintf(sb, "%s}\n%stry _swChunk_%d()\n", indent, indent, chunkID)
		}
		return
	}
	encVar := func(ind string) string {
		if !useSyncEnc {
			return "_enc"
		}
		fmt.Fprintf(sb, "%slet _enc = try _ensureEnc()\n", ind)
		return "_enc"
	}
	emitBindHostOffs := func(ind, enc string, byteOff int, slot int) {
		if byteOff < 0 {
			return
		}
		fmt.Fprintf(sb, "%s%s.setBuffer(self.offTableBuf, offset: %d, index: %d)\n", ind, enc, byteOff, slot)
	}
	for _, st := range dispatches {
		di := *dispSeq
		*dispSeq++
		switch st.Kind {
		case swiftStageHost1Thread:
			psoIdx := psoIdxByName[st.PSOName]
			for _, bid := range st.BufIDs {
				ensureLazyBuf(bid, indent)
			}
			fmt.Fprintf(sb, "%sdo {\n", indent)
			sub := indent + "    "
			e := encVar(sub)
			fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", sub, e, psoIdx)
			fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: 0)\n", sub, e)
			bIdx := 1
			for _, bid := range st.BufIDs {
				fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", sub, e, resolveBuf(bid), bIdx)
				bIdx++
			}
			fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: %d)\n", sub, e, bIdx)
			bIdx++
			emitBindHostOffs(sub, e, st.HostOffsByteOff, bIdx)
			fmt.Fprintf(sb, "%s%s.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))\n", sub, e)
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStage1D, swiftStageIfMuxBuf1D:
			psoIdx := psoIdxByName[st.PSOName]
			if st.Dim.HostVar != "" && useSyncEnc {
				fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			}
			for _, bid := range st.BufIDs {
				ensureLazyBuf(bid, indent)
			}
			for _, bid := range st.OutBufIDs {
				ensureLazyBuf(bid, indent)
			}
			nVar := fmt.Sprintf("_sn_%d", di)
			nExpr := swiftDimExprWithHost(st.Dim, dimI32Expr, km, false)
			fmt.Fprintf(sb, "%sdo {\n", indent)
			sub := indent + "    "
			fmt.Fprintf(sb, "%svar %s: Int32 = %s\n", sub, nVar, nExpr)
			if st.Kind == swiftStageIfMuxBuf1D {
				fmt.Fprintf(sb, "%sif %s > 0 {\n", sub, nVar)
				subInd := sub + "    "
				e := encVar(subInd)
				fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", subInd, e, psoIdx)
				bIdx := 0
				for _, bid := range st.BufIDs {
					fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", subInd, e, resolveBuf(bid), bIdx)
					bIdx++
				}
				for _, bid := range st.OutBufIDs {
					fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", subInd, e, resolveBuf(bid), bIdx)
					bIdx++
				}
				fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: %d)\n", subInd, e, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBytes(&%s, length: MemoryLayout<Int32>.size, index: %d)\n", subInd, e, nVar, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: %d)\n", subInd, e, bIdx)
				bIdx++
				emitBindHostOffs(subInd, e, st.HostOffsByteOff, bIdx)
				fmt.Fprintf(sb, "%slet _tg_%d = Swift.max(1, Swift.min(256, self.pipelines[%d].maxTotalThreadsPerThreadgroup))\n", subInd, di, psoIdx)
				fmt.Fprintf(sb, "%s%s.dispatchThreads(MTLSize(width: Int(%s), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: _tg_%d, height: 1, depth: 1))\n", subInd, e, nVar, di)
				fmt.Fprintf(sb, "%s}\n", sub)
			} else {
				e := encVar(sub)
				fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", sub, e, psoIdx)
				bIdx := 0
				for _, bid := range st.BufIDs {
					fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", sub, e, resolveBuf(bid), bIdx)
					bIdx++
				}
				for _, bid := range st.OutBufIDs {
					fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", sub, e, resolveBuf(bid), bIdx)
					bIdx++
				}
				fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: %d)\n", sub, e, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBytes(&%s, length: MemoryLayout<Int32>.size, index: %d)\n", sub, e, nVar, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: %d)\n", sub, e, bIdx)
				bIdx++
				emitBindHostOffs(sub, e, st.HostOffsByteOff, bIdx)
				fmt.Fprintf(sb, "%slet _tg_%d = Swift.max(1, Swift.min(256, self.pipelines[%d].maxTotalThreadsPerThreadgroup))\n", sub, di, psoIdx)
				fmt.Fprintf(sb, "%s%s.dispatchThreads(MTLSize(width: Swift.max(1, Int(%s)), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: _tg_%d, height: 1, depth: 1))\n", sub, e, nVar, di)
			}
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageInject2Pass:
			psoIdx := psoIdxByName[st.PSOName]
			pso2Idx := psoIdxByName[st.PSO2Name]
			if st.Dim.HostVar != "" && useSyncEnc {
				fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			}
			for _, bid := range st.BufIDs {
				ensureLazyBuf(bid, indent)
			}
			nExpr := swiftDimExprWithHost(st.Dim, dimI32Expr, km, false)
			fmt.Fprintf(sb, "%sdo {\n", indent)
			sub := indent + "    "
			e := encVar(sub)
			fmt.Fprintf(sb, "%slet _n: Int32 = %s\n", sub, nExpr)
			fmt.Fprintf(sb, "%slet _ng: Int32 = _n > 0 ? Swift.min(%d, (_n + %d - 1) / %d) : 1\n", sub, st.MaxGroups, st.TGSize, st.TGSize)
			fmt.Fprintf(sb, "%svar _rargs = SIMD2<Int32>(_n, _ng)\n", sub)
			fmt.Fprintf(sb, "%slet _pAcc = try _lamAllocBuffer(device: self.device, byteCount: Int(_ng) * %d)\n", sub, st.StateBytes)
			fmt.Fprintf(sb, "%slet _pAct = try _lamAllocBuffer(device: self.device, byteCount: Int(_ng))\n", sub)
			fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", sub, e, psoIdx)
			bIdx := 0
			for _, bid := range st.BufIDs {
				fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", sub, e, resolveBuf(bid), bIdx)
				bIdx++
			}
			fmt.Fprintf(sb, "%s%s.setBuffer(_pAcc, offset: 0, index: %d)\n", sub, e, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s%s.setBuffer(_pAct, offset: 0, index: %d)\n", sub, e, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: %d)\n", sub, e, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s%s.setBytes(&_rargs, length: MemoryLayout<SIMD2<Int32>>.size, index: %d)\n", sub, e, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: %d)\n", sub, e, bIdx)
			bIdx++
			emitBindHostOffs(sub, e, st.HostOffsByteOff, bIdx)
			fmt.Fprintf(sb, "%s%s.dispatchThreadgroups(MTLSize(width: Int(_ng), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: %d, height: 1, depth: 1))\n", sub, e, st.TGSize)
			fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", sub, e, pso2Idx)
			fmt.Fprintf(sb, "%s%s.setBuffer(_pAcc, offset: 0, index: 0)\n", sub, e)
			fmt.Fprintf(sb, "%s%s.setBuffer(_pAct, offset: 0, index: 1)\n", sub, e)
			fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: 2)\n", sub, e)
			fmt.Fprintf(sb, "%s%s.setBytes(&_rargs, length: MemoryLayout<SIMD2<Int32>>.size, index: 3)\n", sub, e)
			fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: 4)\n", sub, e)
			emitBindHostOffs(sub, e, st.HostOffsByteOff, 5)
			fmt.Fprintf(sb, "%s%s.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: %d, height: 1, depth: 1))\n", sub, e, st.MaxGroups)
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageReduce2D:
			psoIdx := psoIdxByName[st.PSOName]
			pso2Idx := psoIdxByName[st.PSO2Name]
			if (st.Dim.HostVar != "" || st.InnerDim.HostVar != "") && useSyncEnc {
				fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			}
			for _, bid := range st.BufIDs {
				ensureLazyBuf(bid, indent)
			}
			for _, bid := range st.OutBufIDs {
				ensureLazyBuf(bid, indent)
			}
			mExpr := swiftDimExprWithHost(st.Dim, dimI32Expr, km, false)
			pExpr := swiftDimExprWithHost(st.InnerDim, dimI32Expr, km, false)
			fmt.Fprintf(sb, "%sdo {\n", indent)
			sub := indent + "    "
			e := encVar(sub)
			fmt.Fprintf(sb, "%slet _mLen: Int32 = %s\n", sub, mExpr)
			fmt.Fprintf(sb, "%slet _pLen: Int32 = %s\n", sub, pExpr)
			if st.PSO3Name != "" {
				psoTIdx := psoIdxByName[st.PSO3Name]
				fmt.Fprintf(sb, "%sif _mLen > 0 && _pLen > 0 && (_mLen >= %d || _pLen <= 256) {\n", sub, metalReduce2DTiledMinM)
				sub2 := sub + "    "
				fmt.Fprintf(sb, "%slet _nGroupsM: Int32 = (_mLen + %d) / %d\n", sub2, st.TileM-1, st.TileM)
				fmt.Fprintf(sb, "%slet _maxTilesP: Int32 = (_pLen + %d) / %d\n", sub2, st.TileP-1, st.TileP)
				fmt.Fprintf(sb, "%svar _tSplitK: Int32 = 1\n", sub2)
				fmt.Fprintf(sb, "%sif _nGroupsM < %d && _maxTilesP > 1 && %d > 1 {\n", sub2, metalReduce2DTiledTargetTGs, st.MaxGroups)
				fmt.Fprintf(sb, "%s    _tSplitK = Swift.max(1, Swift.min(%d, Swift.min(_maxTilesP, (%d + _nGroupsM - 1) / _nGroupsM)))\n", sub2, st.MaxGroups, metalReduce2DTiledTargetTGs)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%svar _rargs = SIMD3<Int32>(_mLen, _pLen, _tSplitK)\n", sub2)
				fmt.Fprintf(sb, "%slet _tGroups = Int(_nGroupsM) * Int(_tSplitK)\n", sub2)
				fmt.Fprintf(sb, "%slet _pAcc: MTLBuffer\n%slet _pAct: MTLBuffer\n", sub2, sub2)
				fmt.Fprintf(sb, "%sif _tSplitK > 1 {\n", sub2)
				fmt.Fprintf(sb, "%s    let _pSlots = Int(_mLen) * Int(_tSplitK)\n", sub2)
				fmt.Fprintf(sb, "%s    _pAcc = try _lamAllocBuffer(device: self.device, byteCount: _pSlots * %d)\n", sub2, st.StateBytes)
				fmt.Fprintf(sb, "%s    _pAct = try _lamAllocBuffer(device: self.device, byteCount: _pSlots)\n", sub2)
				fmt.Fprintf(sb, "%s} else {\n", sub2)
				fmt.Fprintf(sb, "%s    _pAcc = _faultBuf\n%s    _pAct = _faultBuf\n", sub2, sub2)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", sub2, e, psoTIdx)
				bIdx := 0
				for _, bid := range st.BufIDs {
					fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", sub2, e, resolveBuf(bid), bIdx)
					bIdx++
				}
				fmt.Fprintf(sb, "%s%s.setBuffer(_pAcc, offset: 0, index: %d)\n", sub2, e, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBuffer(_pAct, offset: 0, index: %d)\n", sub2, e, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", sub2, e, resolveBuf(st.OutBufIDs[0]), bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: %d)\n", sub2, e, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBytes(&_rargs, length: MemoryLayout<SIMD3<Int32>>.size, index: %d)\n", sub2, e, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: %d)\n", sub2, e, bIdx)
				bIdx++
				emitBindHostOffs(sub2, e, st.HostOffsByteOff, bIdx)
				fmt.Fprintf(sb, "%s%s.dispatchThreadgroups(MTLSize(width: _tGroups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: %d, height: 1, depth: 1))\n", sub2, e, st.TileM)
				fmt.Fprintf(sb, "%sif _tSplitK > 1 {\n", sub2)
				fmt.Fprintf(sb, "%s    %s.setComputePipelineState(self.pipelines[%d])\n", sub2, e, pso2Idx)
				fmt.Fprintf(sb, "%s    %s.setBuffer(_pAcc, offset: 0, index: 0)\n", sub2, e)
				fmt.Fprintf(sb, "%s    %s.setBuffer(_pAct, offset: 0, index: 1)\n", sub2, e)
				fmt.Fprintf(sb, "%s    %s.setBuffer(%s, offset: 0, index: 2)\n", sub2, e, resolveBuf(st.OutBufIDs[0]))
				fmt.Fprintf(sb, "%s    %s.setBuffer(_hostBuf, offset: 0, index: 3)\n", sub2, e)
				fmt.Fprintf(sb, "%s    %s.setBytes(&_rargs, length: MemoryLayout<SIMD3<Int32>>.size, index: 4)\n", sub2, e)
				fmt.Fprintf(sb, "%s    %s.setBuffer(_faultBuf, offset: 0, index: 5)\n", sub2, e)
				emitBindHostOffs(sub2+"    ", e, st.HostOffsByteOff, 6)
				fmt.Fprintf(sb, "%s    %s.dispatchThreadgroups(MTLSize(width: Int(_mLen), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: %d, height: 1, depth: 1))\n", sub2, e, st.MaxGroups)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%s} else {\n", sub)
				fmt.Fprintf(sb, "%slet _splitK: Int32 = _pLen > 0 ? Swift.min(%d, (_pLen + %d - 1) / %d) : 1\n", sub2, st.MaxGroups, st.TGSize, st.TGSize)
				fmt.Fprintf(sb, "%svar _rargs = SIMD3<Int32>(_mLen, _pLen, _splitK)\n", sub2)
				fmt.Fprintf(sb, "%slet _nGroups = Swift.max(1, Int(_mLen) * Int(_splitK))\n", sub2)
				fmt.Fprintf(sb, "%slet _pAcc = try _lamAllocBuffer(device: self.device, byteCount: _nGroups * %d)\n", sub2, st.StateBytes)
				fmt.Fprintf(sb, "%slet _pAct = try _lamAllocBuffer(device: self.device, byteCount: _nGroups)\n", sub2)
				fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", sub2, e, psoIdx)
				bIdx2 := 0
				for _, bid := range st.BufIDs {
					fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", sub2, e, resolveBuf(bid), bIdx2)
					bIdx2++
				}
				fmt.Fprintf(sb, "%s%s.setBuffer(_pAcc, offset: 0, index: %d)\n", sub2, e, bIdx2)
				bIdx2++
				fmt.Fprintf(sb, "%s%s.setBuffer(_pAct, offset: 0, index: %d)\n", sub2, e, bIdx2)
				bIdx2++
				fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: %d)\n", sub2, e, bIdx2)
				bIdx2++
				fmt.Fprintf(sb, "%s%s.setBytes(&_rargs, length: MemoryLayout<SIMD3<Int32>>.size, index: %d)\n", sub2, e, bIdx2)
				bIdx2++
				fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: %d)\n", sub2, e, bIdx2)
				bIdx2++
				emitBindHostOffs(sub2, e, st.HostOffsByteOff, bIdx2)
				fmt.Fprintf(sb, "%sif _mLen > 0 && _pLen > 0 {\n", sub2)
				fmt.Fprintf(sb, "%s    %s.dispatchThreadgroups(MTLSize(width: _nGroups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: %d, height: 1, depth: 1))\n", sub2, e, st.TGSize)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", sub2, e, pso2Idx)
				fmt.Fprintf(sb, "%s%s.setBuffer(_pAcc, offset: 0, index: 0)\n", sub2, e)
				fmt.Fprintf(sb, "%s%s.setBuffer(_pAct, offset: 0, index: 1)\n", sub2, e)
				fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: 2)\n", sub2, e, resolveBuf(st.OutBufIDs[0]))
				fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: 3)\n", sub2, e)
				fmt.Fprintf(sb, "%s%s.setBytes(&_rargs, length: MemoryLayout<SIMD3<Int32>>.size, index: 4)\n", sub2, e)
				fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: 5)\n", sub2, e)
				emitBindHostOffs(sub2, e, st.HostOffsByteOff, 6)
				fmt.Fprintf(sb, "%s%s.dispatchThreadgroups(MTLSize(width: Swift.max(1, Int(_mLen)), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: %d, height: 1, depth: 1))\n", sub2, e, st.MaxGroups)
				fmt.Fprintf(sb, "%s}\n", sub)
			} else {
				fmt.Fprintf(sb, "%slet _splitK: Int32 = _pLen > 0 ? Swift.min(%d, (_pLen + %d - 1) / %d) : 1\n", sub, st.MaxGroups, st.TGSize, st.TGSize)
				fmt.Fprintf(sb, "%svar _rargs = SIMD3<Int32>(_mLen, _pLen, _splitK)\n", sub)
				fmt.Fprintf(sb, "%slet _nGroups = Swift.max(1, Int(_mLen) * Int(_splitK))\n", sub)
				fmt.Fprintf(sb, "%slet _pAcc = try _lamAllocBuffer(device: self.device, byteCount: _nGroups * %d)\n", sub, st.StateBytes)
				fmt.Fprintf(sb, "%slet _pAct = try _lamAllocBuffer(device: self.device, byteCount: _nGroups)\n", sub)
				fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", sub, e, psoIdx)
				bIdx := 0
				for _, bid := range st.BufIDs {
					fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", sub, e, resolveBuf(bid), bIdx)
					bIdx++
				}
				fmt.Fprintf(sb, "%s%s.setBuffer(_pAcc, offset: 0, index: %d)\n", sub, e, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBuffer(_pAct, offset: 0, index: %d)\n", sub, e, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: %d)\n", sub, e, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBytes(&_rargs, length: MemoryLayout<SIMD3<Int32>>.size, index: %d)\n", sub, e, bIdx)
				bIdx++
				fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: %d)\n", sub, e, bIdx)
				bIdx++
				emitBindHostOffs(sub, e, st.HostOffsByteOff, bIdx)
				fmt.Fprintf(sb, "%sif _mLen > 0 && _pLen > 0 {\n", sub)
				fmt.Fprintf(sb, "%s    %s.dispatchThreadgroups(MTLSize(width: _nGroups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: %d, height: 1, depth: 1))\n", sub, e, st.TGSize)
				fmt.Fprintf(sb, "%s}\n", sub)
				fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", sub, e, pso2Idx)
				fmt.Fprintf(sb, "%s%s.setBuffer(_pAcc, offset: 0, index: 0)\n", sub, e)
				fmt.Fprintf(sb, "%s%s.setBuffer(_pAct, offset: 0, index: 1)\n", sub, e)
				fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: 2)\n", sub, e, resolveBuf(st.OutBufIDs[0]))
				fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: 3)\n", sub, e)
				fmt.Fprintf(sb, "%s%s.setBytes(&_rargs, length: MemoryLayout<SIMD3<Int32>>.size, index: 4)\n", sub, e)
				fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: 5)\n", sub, e)
				emitBindHostOffs(sub, e, st.HostOffsByteOff, 6)
				fmt.Fprintf(sb, "%s%s.dispatchThreadgroups(MTLSize(width: Swift.max(1, Int(_mLen)), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: %d, height: 1, depth: 1))\n", sub, e, st.MaxGroups)
			}
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageLuSolve:
			nExpr := swiftDimExprWithHost(st.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
			fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			for _, bid := range st.BufIDs {
				ensureLazyBuf(bid, indent)
			}
			for _, bid := range st.OutBufIDs {
				ensureLazyBuf(bid, indent)
			}
			bodyInd := indent
			if pe := swiftHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif %s {\n", indent, pe)
				bodyInd = indent + "    "
			}
			fmt.Fprintf(sb, "%s_lamLuSolveF64(self.device, %s, %s, %s, %s, _faultBuf)\n",
				bodyInd, resolveBuf(st.BufIDs[0]), resolveBuf(st.BufIDs[1]), resolveBuf(st.OutBufIDs[0]), nExpr)
			if len(st.HostPreds) > 0 {
				fmt.Fprintf(sb, "%s}\n", indent)
			}

		case swiftStageLuFactor:
			nExpr := swiftDimExprWithHost(st.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
			fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			for _, bid := range st.BufIDs {
				ensureLazyBuf(bid, indent)
			}
			for _, bid := range st.OutBufIDs {
				ensureLazyBuf(bid, indent)
			}
			bodyInd := indent
			if pe := swiftHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif %s {\n", indent, pe)
				bodyInd = indent + "    "
			}
			fmt.Fprintf(sb, "%s_lamLuFactorF64(%s, %s, %s, %s, _faultBuf)\n",
				bodyInd, resolveBuf(st.BufIDs[0]), resolveBuf(st.OutBufIDs[0]), resolveBuf(st.OutBufIDs[1]), nExpr)
			if len(st.HostPreds) > 0 {
				fmt.Fprintf(sb, "%s}\n", indent)
			}

		case swiftStageLuSolveFactored:
			nExpr := swiftDimExprWithHost(st.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
			fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			for _, bid := range st.BufIDs {
				ensureLazyBuf(bid, indent)
			}
			for _, bid := range st.OutBufIDs {
				ensureLazyBuf(bid, indent)
			}
			trStr := "false"
			if st.LuTranspose {
				trStr = "true"
			}
			bodyInd := indent
			if pe := swiftHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif %s {\n", indent, pe)
				bodyInd = indent + "    "
			}
			fmt.Fprintf(sb, "%s_lamLuSolveFactoredF64(%s, %s, %s, %s, %s, %s, _faultBuf)\n",
				bodyInd, resolveBuf(st.BufIDs[0]), resolveBuf(st.BufIDs[1]), resolveBuf(st.BufIDs[2]), resolveBuf(st.OutBufIDs[0]), nExpr, trStr)
			if len(st.HostPreds) > 0 {
				fmt.Fprintf(sb, "%s}\n", indent)
			}

		case swiftStageKrylov:
			fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			for _, bid := range st.BufIDs {
				ensureLazyBuf(bid, indent)
			}
			for _, bid := range st.OutBufIDs {
				ensureLazyBuf(bid, indent)
			}
			nExpr := swiftDimExprWithHost(st.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
			bodyInd := indent
			if pe := swiftHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif %s {\n", indent, pe)
				bodyInd = indent + "    "
			}
			fmt.Fprintf(sb, "%stry _lamKrylovRun(\n", bodyInd)
			sub := bodyInd + "    "
			fmt.Fprintf(sb, "%sdevice: self.device,\n", sub)
			fmt.Fprintf(sb, "%spsos: %s,\n", sub, swiftKrylovPSOsInitExpr(st.KrylovIsBiCGSTAB, psoIdxByName))
			fmt.Fprintf(sb, "%sisBiCGSTAB: %v, isF32: %v,\n", sub, st.KrylovIsBiCGSTAB, st.KrylovIsF32)
			fmt.Fprintf(sb, "%srhsBuf: %s, x0Buf: %s,\n", sub, resolveBuf(st.BufIDs[0]), resolveBuf(st.BufIDs[1]))
			fmt.Fprintf(sb, "%sopInBuf: %s, opOutBuf: %s,\n", sub, resolveBuf(st.BufIDs[2]), resolveBuf(st.BufIDs[3]))
			fmt.Fprintf(sb, "%spreInBuf: %s, preOutBuf: %s,\n", sub, resolveBuf(st.BufIDs[4]), resolveBuf(st.BufIDs[5]))
			fmt.Fprintf(sb, "%soutBuf: %s, n: %s,\n", sub, resolveBuf(st.OutBufIDs[0]), nExpr)
			fmt.Fprintf(sb, "%shostBuf: _hostBuf, tolOff: %d, tolFltOff: %d, maxItOff: %d, maxItFltOff: %d,\n",
				sub, st.TolOff, st.TolFltOff, st.MaxItOff, st.MaxItFltOff)
			fmt.Fprintf(sb, "%sfaultBuf: _faultBuf,\n", sub)
			fmt.Fprintf(sb, "%sensureEnc: _ensureEnc, flushGPU: _flushGPU,\n", sub)
			fmt.Fprintf(sb, "%srunOp: {\n", sub)
			g.emitSwiftDispatchList(sb, km, st.OpDispatches, psoIdxByName, resolveBuf, ensureLazyBuf, dimI32Expr, sub+"    ", true, dispSeq)
			fmt.Fprintf(sb, "%s},\n", sub)
			fmt.Fprintf(sb, "%srunPre: {\n", sub)
			g.emitSwiftDispatchList(sb, km, st.PreDispatches, psoIdxByName, resolveBuf, ensureLazyBuf, dimI32Expr, sub+"    ", true, dispSeq)
			fmt.Fprintf(sb, "%s}\n%s)\n", sub, bodyInd)
			if len(st.HostPreds) > 0 {
				fmt.Fprintf(sb, "%s}\n", indent)
			}

		case swiftStageConverge:
			fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			for _, sl := range st.ConvSlots {
				if sl.IsBuf {
					ensureLazyBuf(sl.InitBufID, indent)
					ensureLazyBuf(sl.InBufID, indent)
					ensureLazyBuf(sl.NextBufID, indent)
					ensureLazyBuf(sl.OutBufID, indent)
				}
			}
			if pe := swiftHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif %s {\n", indent, pe)
			} else {
				fmt.Fprintf(sb, "%sdo {\n", indent)
			}
			sub := indent + "    "
			fmt.Fprintf(sb, "%slet _tol = Double(bitPattern: _lamLoadHost(_hostBuf, offset: %d, as: UInt64.self))\n", sub, st.TolOff)
			fmt.Fprintf(sb, "%slet _maxIt = Int(_lamLoadHost(_hostBuf, offset: %d, as: Int32.self))\n", sub, st.MaxItOff)
			fmt.Fprintf(sb, "%slet _paramFlt: UInt32 = _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self) | _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)\n",
				sub, st.TolFltOff, st.MaxItFltOff)
			fmt.Fprintf(sb, "%svar _cflt: UInt32 = _paramFlt\n", sub)
			emitCopyConvSlots := func(ind string, fromKind, toKind string, addFlt bool, extraFltExpr string) {
				// Stage any slot In* that is read by a later slot's Next* so parallel updates never clobber aliased slots.
				stagedBuf := map[string]string{}
				stagedHostVal := map[int]string{}
				stagedHostFlt := map[int]string{}
				stagedHostEflt := map[int]string{}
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
							cntE := swiftDimExprWithHost(slJ.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
							fmt.Fprintf(sb, "%svar %s = [UInt8](repeating: 0, count: Swift.max(0, (%s) * %d))\n", ind, sv, cntE, slJ.ElemBytes)
							fmt.Fprintf(sb, "%sif !%s.isEmpty { %s.withUnsafeMutableBytes { memcpy($0.baseAddress!, %s.contents(), $0.count) } }\n", ind, sv, sv, resolveBuf(slJ.InBufID))
							stagedBuf[slJ.InBufID] = sv
						} else if !slJ.IsBuf {
							if slJ.ValBytes > 0 && slJ.InValOff >= 0 {
								sv := fmt.Sprintf("_cvStgV_%d_%d", di, j)
								fmt.Fprintf(sb, "%svar %s = [UInt8](repeating: 0, count: %d)\n", ind, sv, slJ.ValBytes)
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeMutableBytes { memcpy($0.baseAddress!, _hostBuf.contents().advanced(by: %d), %d) }\n", ind, sv, slJ.InValOff, slJ.ValBytes)
								stagedHostVal[slJ.InValOff] = sv
							}
							sf := fmt.Sprintf("_cvStgF_%d_%d", di, j)
							fmt.Fprintf(sb, "%slet %s: UInt32 = _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)\n", ind, sf, slJ.InFltOff)
							stagedHostFlt[slJ.InFltOff] = sf
							if slJ.EfltBytes > 0 && slJ.InEfltOff >= 0 {
								se := fmt.Sprintf("_cvStgE_%d_%d", di, j)
								fmt.Fprintf(sb, "%svar %s = [UInt8](repeating: 0, count: %d)\n", ind, se, slJ.EfltBytes)
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeMutableBytes { memcpy($0.baseAddress!, _hostBuf.contents().advanced(by: %d), %d) }\n", ind, se, slJ.InEfltOff, slJ.EfltBytes)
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
						srcID := sl.InitBufID
						if fromKind == "next" {
							srcID = sl.NextBufID
						} else if fromKind == "in" {
							srcID = sl.InBufID
						}
						dstID := sl.InBufID
						if toKind == "out" {
							dstID = sl.OutBufID
						}
						if sv, ok := stagedBuf[srcID]; ok {
							fmt.Fprintf(sb, "%sif !%s.isEmpty { %s.withUnsafeBytes { memcpy(%s.contents(), $0.baseAddress!, $0.count) } }\n",
								ind, sv, sv, resolveBuf(dstID))
						} else if dstID != srcID {
							cntE := swiftDimExprWithHost(sl.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
							fmt.Fprintf(sb, "%sdo { let _bc = (%s) * %d; if _bc > 0 { %s.contents().copyMemory(from: %s.contents(), byteCount: _bc) } }\n",
								ind, cntE, sl.ElemBytes, resolveBuf(dstID), resolveBuf(srcID))
						}
					} else {
						srcV, srcF, srcE := sl.InitValOff, sl.InitFltOff, sl.InitEfltOff
						if fromKind == "next" {
							srcV, srcF, srcE = sl.NextValOff, sl.NextFltOff, sl.NextEfltOff
						} else if fromKind == "in" {
							srcV, srcF, srcE = sl.InValOff, sl.InFltOff, sl.InEfltOff
						}
						dstV, dstF, dstE := sl.InValOff, sl.InFltOff, sl.InEfltOff
						if toKind == "out" {
							dstV, dstF, dstE = sl.OutValOff, sl.OutFltOff, sl.OutEfltOff
						}
						if sl.ValBytes > 0 && dstV >= 0 && srcV >= 0 {
							if sv, ok := stagedHostVal[srcV]; ok {
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeBytes { memcpy(_hostBuf.contents().advanced(by: %d), $0.baseAddress!, %d) }\n",
									ind, sv, dstV, sl.ValBytes)
							} else if dstV != srcV {
								fmt.Fprintf(sb, "%s_hostBuf.contents().advanced(by: %d).copyMemory(from: _hostBuf.contents().advanced(by: %d), byteCount: %d)\n",
									ind, dstV, srcV, sl.ValBytes)
							}
						}
						fltValExpr := fmt.Sprintf("_lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)", srcF)
						if sf, ok := stagedHostFlt[srcF]; ok {
							fltValExpr = sf
						}
						if extraFltExpr != "" {
							fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: %s | %s)\n", ind, dstF, fltValExpr, extraFltExpr)
						} else {
							fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: %s)\n", ind, dstF, fltValExpr)
						}
						if sl.EfltBytes > 0 && dstE >= 0 && srcE >= 0 {
							if se, ok := stagedHostEflt[srcE]; ok {
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeBytes { memcpy(_hostBuf.contents().advanced(by: %d), $0.baseAddress!, %d) }\n",
									ind, se, dstE, sl.EfltBytes)
							} else if dstE != srcE {
								fmt.Fprintf(sb, "%s_hostBuf.contents().advanced(by: %d).copyMemory(from: _hostBuf.contents().advanced(by: %d), byteCount: %d)\n",
									ind, dstE, srcE, sl.EfltBytes)
							}
							if extraFltExpr != "" {
								fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self) | %s)\n",
									ind, dstE, dstE, extraFltExpr)
							}
						}
						if addFlt {
							fmt.Fprintf(sb, "%s_cflt |= %s\n", ind, fltValExpr)
						}
					}
				}
			}
			emitCopyConvSlots(sub, "init", "in", true, "")
			fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _cflt)\n", sub)
			if st.ConvIsSolves {
				fmt.Fprintf(sb, "%sif _paramFlt == 0 {\n", sub)
				sub2 := sub + "    "
				fmt.Fprintf(sb, "%sif !_tol.isFinite || _tol < 0.0 || _maxIt <= 0 {\n%s    _cflt |= LaminateFault.noConverge.rawValue\n", sub2, sub2)
				fmt.Fprintf(sb, "%s} else if (_cflt & (LaminateFault.nonfinite.rawValue | LaminateFault.noConverge.rawValue)) == 0 {\n", sub2)
				sub3 := sub2 + "    "
				fmt.Fprintf(sb, "%slet _savedFlt = _lamLoadHost(_faultBuf, offset: 0, as: UInt32.self)\n", sub3)
				fmt.Fprintf(sb, "%s_lamStoreHost(_faultBuf, offset: 0, value: UInt32(0))\n", sub3)
				g.emitSwiftDispatchList(sb, km, st.StepDispatches, psoIdxByName, resolveBuf, ensureLazyBuf, dimI32Expr, sub3, true, dispSeq)
				fmt.Fprintf(sb, "%stry _flushGPU()\n", sub3)
				fmt.Fprintf(sb, "%svar _stepFlt = _lamLoadHost(_faultBuf, offset: 0, as: UInt32.self)\n", sub3)
				fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _savedFlt)\n", sub3)
				for _, sl := range st.ConvSlots {
					if !sl.IsBuf && sl.NextFltOff >= 0 {
						fmt.Fprintf(sb, "%s_stepFlt |= _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)\n", sub3, sl.NextFltOff)
					}
				}
				fmt.Fprintf(sb, "%sif _stepFlt != 0 {\n%s    _cflt |= _stepFlt\n%s} else {\n", sub3, sub3, sub3)
				sub4 := sub3 + "    "
				fmt.Fprintf(sb, "%slet _res = Double(bitPattern: _lamLoadHost(_hostBuf, offset: %d, as: UInt64.self))\n", sub4, st.ResOff)
				fmt.Fprintf(sb, "%slet _resFlt = _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)\n", sub4, st.ResFltOff)
				fmt.Fprintf(sb, "%s_cflt |= _resFlt\n", sub4)
				fmt.Fprintf(sb, "%sif !_res.isFinite { _cflt |= LaminateFault.nonfinite.rawValue | LaminateFault.noConverge.rawValue }\n", sub4)
				fmt.Fprintf(sb, "%selse if _resFlt == 0 && !(_res <= _tol) { _cflt |= LaminateFault.noConverge.rawValue }\n", sub4)
				fmt.Fprintf(sb, "%s}\n", sub3)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%s}\n", sub)
			} else {
				fmt.Fprintf(sb, "%svar _conv = false\n", sub)
				fmt.Fprintf(sb, "%sif !_tol.isFinite || _tol < 0.0 || _maxIt < 0 {\n%s    _cflt |= LaminateFault.noConverge.rawValue\n", sub, sub)
				fmt.Fprintf(sb, "%s} else if (_cflt & (LaminateFault.nonfinite.rawValue | LaminateFault.noConverge.rawValue)) == 0 {\n", sub)
				sub2 := sub + "    "
				fmt.Fprintf(sb, "%sfor _ in 0..<_maxIt {\n", sub2)
				sub3 := sub2 + "    "
				fmt.Fprintf(sb, "%slet _savedFlt = _lamLoadHost(_faultBuf, offset: 0, as: UInt32.self)\n", sub3)
				fmt.Fprintf(sb, "%s_lamStoreHost(_faultBuf, offset: 0, value: UInt32(0))\n", sub3)
				g.emitSwiftDispatchList(sb, km, st.StepDispatches, psoIdxByName, resolveBuf, ensureLazyBuf, dimI32Expr, sub3, true, dispSeq)
				fmt.Fprintf(sb, "%stry _flushGPU()\n", sub3)
				fmt.Fprintf(sb, "%slet _stepFlt = _lamLoadHost(_faultBuf, offset: 0, as: UInt32.self)\n", sub3)
				fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _savedFlt)\n", sub3)
				fmt.Fprintf(sb, "%sif _stepFlt != 0 { _cflt |= _stepFlt; break }\n", sub3)
				fmt.Fprintf(sb, "%slet _res = Double(bitPattern: _lamLoadHost(_hostBuf, offset: %d, as: UInt64.self))\n", sub3, st.ResOff)
				fmt.Fprintf(sb, "%slet _resFlt = _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)\n", sub3, st.ResFltOff)
				emitCopyConvSlots(sub3, "next", "in", true, "")
				fmt.Fprintf(sb, "%s_cflt |= _resFlt\n", sub3)
				fmt.Fprintf(sb, "%sif !_res.isFinite { _cflt |= LaminateFault.nonfinite.rawValue | LaminateFault.noConverge.rawValue; break }\n", sub3)
				fmt.Fprintf(sb, "%sif _resFlt == 0 && _res <= _tol { _conv = true; break }\n", sub3)
				fmt.Fprintf(sb, "%s}\n", sub2)
				fmt.Fprintf(sb, "%sif !_conv { _cflt |= LaminateFault.noConverge.rawValue }\n", sub2)
				fmt.Fprintf(sb, "%s}\n", sub)
			}
			fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _cflt)\n", sub)
			emitCopyConvSlots(sub, "in", "out", false, "_cflt")
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageScatterAdd:
			psoIdx := psoIdxByName[st.PSOName]
			fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			for _, bid := range st.BufIDs {
				ensureLazyBuf(bid, indent)
			}
			ensureLazyBuf(st.ScatterDestBufID, indent)
			for _, bid := range st.OutBufIDs {
				ensureLazyBuf(bid, indent)
			}
			if pe := swiftHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif %s {\n", indent, pe)
			} else {
				fmt.Fprintf(sb, "%sdo {\n", indent)
			}
			sub := indent + "    "
			mExpr := swiftDimExprWithHost(st.Dim, dimI32Expr, km, false)
			nExpr := swiftDimExprWithHost(st.ScatterDestDim, dimI32Expr, km, false)
			fmt.Fprintf(sb, "%svar _scM: Int32 = %s\n", sub, mExpr)
			fmt.Fprintf(sb, "%slet _scN: Int32 = %s\n", sub, nExpr)
			fmt.Fprintf(sb, "%sif _scM < 0 || _scN < 0 {\n", sub)
			fmt.Fprintf(sb, "%s    _lamOrFault(_faultBuf, LaminateFault.oob.rawValue)\n", sub)
			fmt.Fprintf(sb, "%s} else {\n", sub)
			sub2 := sub + "    "
			fmt.Fprintf(sb, "%slet _scE64: Int64 = Int64(_scM) * Int64(%d)\n", sub2, st.ScatterK)
			fmt.Fprintf(sb, "%sif _scE64 > Int64(Int32.max) {\n", sub2)
			fmt.Fprintf(sb, "%s    _lamOrFault(_faultBuf, LaminateFault.oob.rawValue)\n", sub2)
			fmt.Fprintf(sb, "%s} else {\n", sub2)
			sub3 := sub2 + "    "
			fmt.Fprintf(sb, "%slet _scE: Int = Int(_scE64)\n", sub3)
			fmt.Fprintf(sb, "%slet _scIdxBuf = try _lamAllocBuffer(device: self.device, byteCount: Swift.max(1, _scE) * 4)\n", sub3)
			fmt.Fprintf(sb, "%slet _scDelBuf = try _lamAllocBuffer(device: self.device, byteCount: Swift.max(1, _scE) * %d)\n", sub3, st.ScatterElemBytes)
			e := encVar(sub3)
			fmt.Fprintf(sb, "%s%s.setComputePipelineState(self.pipelines[%d])\n", sub3, e, psoIdx)
			bIdx := 0
			for _, bid := range st.BufIDs {
				fmt.Fprintf(sb, "%s%s.setBuffer(%s, offset: 0, index: %d)\n", sub3, e, resolveBuf(bid), bIdx)
				bIdx++
			}
			fmt.Fprintf(sb, "%s%s.setBuffer(_scIdxBuf, offset: 0, index: %d)\n", sub3, e, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s%s.setBuffer(_scDelBuf, offset: 0, index: %d)\n", sub3, e, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s%s.setBuffer(_hostBuf, offset: 0, index: %d)\n", sub3, e, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s%s.setBytes(&_scM, length: MemoryLayout<Int32>.size, index: %d)\n", sub3, e, bIdx)
			bIdx++
			fmt.Fprintf(sb, "%s%s.setBuffer(_faultBuf, offset: 0, index: %d)\n", sub3, e, bIdx)
			bIdx++
			emitBindHostOffs(sub3, e, st.HostOffsByteOff, bIdx)
			fmt.Fprintf(sb, "%slet _scTG = Swift.max(1, Swift.min(256, self.pipelines[%d].maxTotalThreadsPerThreadgroup))\n", sub3, psoIdx)
			fmt.Fprintf(sb, "%s%s.dispatchThreads(MTLSize(width: Swift.max(1, Int(_scM)), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: _scTG, height: 1, depth: 1))\n", sub3, e)
			fmt.Fprintf(sb, "%stry _flushGPU()\n", sub3)
			var leafPairs []string
			for _, lf := range st.ScatterLeaves {
				leafPairs = append(leafPairs, fmt.Sprintf("(%d, %v)", lf.ByteOff, lf.IsF64))
			}
			fmt.Fprintf(sb, "%s_lamScatterAddReduce(%s, %s, _scIdxBuf, _scDelBuf, Int(_scN), _scE, %d, [%s], _faultBuf)\n",
				sub3, resolveBuf(st.ScatterDestBufID), resolveBuf(st.OutBufIDs[0]), st.ScatterElemBytes, strings.Join(leafPairs, ", "))
			fmt.Fprintf(sb, "%s}\n", sub2)
			fmt.Fprintf(sb, "%s}\n", sub)
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageEvolve:
			fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			for i, sl := range st.ConvSlots {
				if sl.IsBuf {
					ensureLazyBuf(sl.InitBufID, indent)
					ensureLazyBuf(sl.InBufID, indent)
					ensureLazyBuf(sl.NextBufID, indent)
					ensureLazyBuf(sl.OutBufID, indent)
				}
				if i < len(st.EvolveAnchorBufIDs) && st.EvolveAnchorBufIDs[i] != "" {
					ensureLazyBuf(st.EvolveAnchorBufIDs[i], indent)
				}
			}
			if pe := swiftHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif %s {\n", indent, pe)
			} else {
				fmt.Fprintf(sb, "%sdo {\n", indent)
			}
			sub := indent + "    "
			fmt.Fprintf(sb, "%slet _evSteps = Int(_lamLoadHost(_hostBuf, offset: %d, as: Int32.self))\n", sub, st.EvolveStepsOff)
			fmt.Fprintf(sb, "%svar _eflt: UInt32 = _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)\n", sub, st.EvolveStepsFltOff)
			hasAnchors := len(st.EvolveAnchorBufIDs) == len(st.ConvSlots) && len(st.EvolveAnchorBufIDs) > 0
			C := st.EvolveCheckpoints
			if C < 1 {
				C = 1
			}
			emitCopyEvSlots := func(ind, fromKind, toKind string, addFlt bool, extraFltExpr string) {
				stagedBuf := map[string]string{}
				stagedHostVal := map[int]string{}
				stagedHostFlt := map[int]string{}
				stagedHostEflt := map[int]string{}
				if fromKind == "next" && toKind == "in" {
					for j, slJ := range st.ConvSlots {
						aliased := false
						for i := j + 1; i < len(st.ConvSlots); i++ {
							if slJ.IsBuf {
								if st.ConvSlots[i].IsBuf && st.ConvSlots[i].NextBufID == slJ.InBufID {
									aliased = true
									break
								}
							} else if !st.ConvSlots[i].IsBuf && st.ConvSlots[i].NextValOff == slJ.InValOff && st.ConvSlots[i].NextFltOff == slJ.InFltOff {
								aliased = true
								break
							}
						}
						if !aliased {
							continue
						}
						if slJ.IsBuf {
							if slJ.ElemBytes > 0 {
								nE := swiftDimExprWithHost(slJ.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
								sv := fmt.Sprintf("_evStgB%d", j)
								fmt.Fprintf(sb, "%slet %s_cnt = (%s) * %d\n", ind, sv, nE, slJ.ElemBytes)
								fmt.Fprintf(sb, "%svar %s = [UInt8](repeating: 0, count: Swift.max(0, %s_cnt))\n", ind, sv, sv)
								fmt.Fprintf(sb, "%sif %s_cnt > 0 { _ = %s.withUnsafeMutableBytes { memcpy($0.baseAddress!, %s.contents(), %s_cnt) } }\n",
									ind, sv, sv, resolveBuf(slJ.InBufID), sv)
								stagedBuf[slJ.InBufID] = sv
							}
						} else {
							if slJ.ValBytes > 0 && slJ.InValOff >= 0 {
								sv := fmt.Sprintf("_evStgV%d", j)
								fmt.Fprintf(sb, "%svar %s = [UInt8](repeating: 0, count: %d)\n", ind, sv, slJ.ValBytes)
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeMutableBytes { memcpy($0.baseAddress!, _hostBuf.contents().advanced(by: %d), %d) }\n",
									ind, sv, slJ.InValOff, slJ.ValBytes)
								stagedHostVal[slJ.InValOff] = sv
							}
							sf := fmt.Sprintf("_evStgF%d", j)
							fmt.Fprintf(sb, "%slet %s = _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)\n", ind, sf, slJ.InFltOff)
							stagedHostFlt[slJ.InFltOff] = sf
							if slJ.EfltBytes > 0 && slJ.InEfltOff >= 0 {
								se := fmt.Sprintf("_evStgE%d", j)
								fmt.Fprintf(sb, "%svar %s = [UInt8](repeating: 0, count: %d)\n", ind, se, slJ.EfltBytes)
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeMutableBytes { memcpy($0.baseAddress!, _hostBuf.contents().advanced(by: %d), %d) }\n",
									ind, se, slJ.InEfltOff, slJ.EfltBytes)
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
						srcID := sl.InitBufID
						if fromKind == "next" {
							srcID = sl.NextBufID
						} else if fromKind == "in" {
							srcID = sl.InBufID
						}
						dstID := sl.InBufID
						if toKind == "out" {
							dstID = sl.OutBufID
						}
						if sv, ok := stagedBuf[srcID]; ok {
							fmt.Fprintf(sb, "%sif %s_cnt > 0 { _ = %s.withUnsafeBytes { memcpy(%s.contents(), $0.baseAddress!, %s_cnt) } }\n",
								ind, sv, sv, resolveBuf(dstID), sv)
						} else if srcID != dstID {
							nE := swiftDimExprWithHost(sl.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
							fmt.Fprintf(sb, "%sif (%s) > 0 { memcpy(%s.contents(), %s.contents(), (%s) * %d) }\n",
								ind, nE, resolveBuf(dstID), resolveBuf(srcID), nE, sl.ElemBytes)
						}
					} else {
						srcV, srcF, srcE := sl.InitValOff, sl.InitFltOff, sl.InitEfltOff
						if fromKind == "next" {
							srcV, srcF, srcE = sl.NextValOff, sl.NextFltOff, sl.NextEfltOff
						} else if fromKind == "in" {
							srcV, srcF, srcE = sl.InValOff, sl.InFltOff, sl.InEfltOff
						}
						dstV, dstF, dstE := sl.InValOff, sl.InFltOff, sl.InEfltOff
						if toKind == "out" {
							dstV, dstF, dstE = sl.OutValOff, sl.OutFltOff, sl.OutEfltOff
						}
						if sl.ValBytes > 0 && dstV >= 0 && srcV >= 0 {
							if sv, ok := stagedHostVal[srcV]; ok {
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeBytes { memcpy(_hostBuf.contents().advanced(by: %d), $0.baseAddress!, %d) }\n",
									ind, sv, dstV, sl.ValBytes)
							} else if dstV != srcV {
								fmt.Fprintf(sb, "%s_hostBuf.contents().advanced(by: %d).copyMemory(from: _hostBuf.contents().advanced(by: %d), byteCount: %d)\n",
									ind, dstV, srcV, sl.ValBytes)
							}
						}
						fltValExpr := fmt.Sprintf("_lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)", srcF)
						if sf, ok := stagedHostFlt[srcF]; ok {
							fltValExpr = sf
						}
						if extraFltExpr != "" {
							fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: %s | %s)\n", ind, dstF, fltValExpr, extraFltExpr)
						} else {
							fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: %s)\n", ind, dstF, fltValExpr)
						}
						if sl.EfltBytes > 0 && dstE >= 0 && srcE >= 0 {
							if se, ok := stagedHostEflt[srcE]; ok {
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeBytes { memcpy(_hostBuf.contents().advanced(by: %d), $0.baseAddress!, %d) }\n",
									ind, se, dstE, sl.EfltBytes)
							} else if dstE != srcE {
								fmt.Fprintf(sb, "%s_hostBuf.contents().advanced(by: %d).copyMemory(from: _hostBuf.contents().advanced(by: %d), byteCount: %d)\n",
									ind, dstE, srcE, sl.EfltBytes)
							}
							if extraFltExpr != "" {
								fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self) | %s)\n",
									ind, dstE, dstE, extraFltExpr)
							}
						}
						if addFlt {
							fmt.Fprintf(sb, "%s_eflt |= %s\n", ind, fltValExpr)
						}
					}
				}
			}
			emitSaveAnchor := func(ind, kExpr string) {
				for i, sl := range st.ConvSlots {
					ancID := st.EvolveAnchorBufIDs[i]
					if sl.IsBuf {
						if sl.ElemBytes == 0 {
							continue
						}
						nE := swiftDimExprWithHost(sl.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
						fmt.Fprintf(sb, "%sif (%s) > 0 { memcpy(%s.contents().advanced(by: (%s) * (%s) * %d), %s.contents(), (%s) * %d) }\n",
							ind, nE, resolveBuf(ancID), kExpr, nE, sl.ElemBytes, resolveBuf(sl.InBufID), nE, sl.ElemBytes)
					} else if sl.ValBytes > 0 && sl.InValOff >= 0 {
						fmt.Fprintf(sb, "%smemcpy(%s.contents().advanced(by: (%s) * %d), _hostBuf.contents().advanced(by: %d), %d)\n",
							ind, resolveBuf(ancID), kExpr, sl.ValBytes, sl.InValOff, sl.ValBytes)
					}
				}
			}
			emitCopyEvSlots(sub, "init", "in", true, "")
			if hasAnchors {
				fmt.Fprintf(sb, "%sfor _ak in 0..<%d {\n", sub, C)
				emitSaveAnchor(sub+"    ", "_ak")
				fmt.Fprintf(sb, "%s}\n", sub)
			}
			fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _eflt)\n", sub)
			fmt.Fprintf(sb, "%sif _evSteps < 0 {\n%s    _eflt |= LaminateFault.oob.rawValue\n", sub, sub)
			fmt.Fprintf(sb, "%s} else if _evSteps > 0 && _eflt == 0 {\n", sub)
			sub2 := sub + "    "
			if hasAnchors {
				fmt.Fprintf(sb, "%slet _numAnc = Swift.min(_evSteps, %d)\n", sub2, C)
				fmt.Fprintf(sb, "%svar _nextAnc = 0\n", sub2)
			}
			if hasAnchors {
				fmt.Fprintf(sb, "%sfor _evIt in 0..<_evSteps {\n", sub2)
			} else {
				fmt.Fprintf(sb, "%sfor _ in 0..<_evSteps {\n", sub2)
			}
			sub3 := sub2 + "    "
			if hasAnchors {
				fmt.Fprintf(sb, "%sif _nextAnc < _numAnc && _evIt == (_nextAnc * _evSteps) / _numAnc {\n", sub3)
				emitSaveAnchor(sub3+"    ", "_nextAnc")
				fmt.Fprintf(sb, "%s    _nextAnc += 1\n%s}\n", sub3, sub3)
			}
			fmt.Fprintf(sb, "%slet _savedFlt = _lamLoadHost(_faultBuf, offset: 0, as: UInt32.self)\n", sub3)
			fmt.Fprintf(sb, "%s_lamStoreHost(_faultBuf, offset: 0, value: UInt32(0))\n", sub3)
			g.emitSwiftDispatchList(sb, km, st.StepDispatches, psoIdxByName, resolveBuf, ensureLazyBuf, dimI32Expr, sub3, true, dispSeq)
			fmt.Fprintf(sb, "%stry _flushGPU()\n", sub3)
			fmt.Fprintf(sb, "%slet _stepFlt = _lamLoadHost(_faultBuf, offset: 0, as: UInt32.self)\n", sub3)
			fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _savedFlt)\n", sub3)
			fmt.Fprintf(sb, "%sif _stepFlt != 0 { _eflt |= _stepFlt; break }\n", sub3)
			emitCopyEvSlots(sub3, "next", "in", true, "")
			fmt.Fprintf(sb, "%s}\n", sub2)
			fmt.Fprintf(sb, "%s}\n", sub)
			fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _eflt)\n", sub)
			emitCopyEvSlots(sub, "in", "out", false, "_eflt")
			fmt.Fprintf(sb, "%s}\n", indent)

		case swiftStageEvolveBwd:
			fmt.Fprintf(sb, "%stry _flushGPU()\n", indent)
			for _, aid := range st.EvolveAnchorBufIDs {
				ensureLazyBuf(aid, indent)
			}
			for _, sl := range st.ConvSlots {
				if sl.IsBuf {
					ensureLazyBuf(sl.InBufID, indent)
					ensureLazyBuf(sl.NextBufID, indent)
				}
			}
			for _, sl := range st.EvolveBwdCotSlots {
				if sl.IsBuf {
					ensureLazyBuf(sl.InitBufID, indent)
					ensureLazyBuf(sl.InBufID, indent)
					ensureLazyBuf(sl.NextBufID, indent)
					ensureLazyBuf(sl.OutBufID, indent)
				}
			}
			for _, sl := range st.EvolveBwdOuterSlots {
				if sl.IsBuf {
					ensureLazyBuf(sl.NextBufID, indent)
					ensureLazyBuf(sl.OutBufID, indent)
				}
			}
			if pe := swiftHostPredExpr(st.HostPreds); pe != "" {
				fmt.Fprintf(sb, "%sif %s {\n", indent, pe)
			} else {
				fmt.Fprintf(sb, "%sdo {\n", indent)
			}
			sub := indent + "    "
			C := st.EvolveCheckpoints
			if C < 1 {
				C = 1
			}
			fmt.Fprintf(sb, "%slet _ebSteps = Int(_lamLoadHost(_hostBuf, offset: %d, as: Int32.self))\n", sub, st.EvolveStepsOff)
			fmt.Fprintf(sb, "%svar _ebFlt: UInt32 = _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)\n", sub, st.EvolveStepsFltOff)

			emitSwCopySlots := func(ind string, slots []swiftConvSlot, fromKind, toKind string, addFlt bool, extraFltExpr string, tag string) {
				stagedBuf := map[string]string{}
				stagedHostVal := map[int]string{}
				stagedHostFlt := map[int]string{}
				stagedHostEflt := map[int]string{}
				if fromKind == "next" && toKind == "in" {
					for j, slJ := range slots {
						aliased := false
						for i := j + 1; i < len(slots); i++ {
							if slJ.IsBuf {
								if slots[i].IsBuf && slots[i].NextBufID == slJ.InBufID {
									aliased = true
									break
								}
							} else if !slots[i].IsBuf && slots[i].NextValOff == slJ.InValOff && slots[i].NextFltOff == slJ.InFltOff {
								aliased = true
								break
							}
						}
						if !aliased {
							continue
						}
						if slJ.IsBuf {
							if slJ.ElemBytes > 0 {
								nE := swiftDimExprWithHost(slJ.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
								sv := fmt.Sprintf("_%sStgB%d", tag, j)
								fmt.Fprintf(sb, "%slet %s_cnt = (%s) * %d\n", ind, sv, nE, slJ.ElemBytes)
								fmt.Fprintf(sb, "%svar %s = [UInt8](repeating: 0, count: Swift.max(0, %s_cnt))\n", ind, sv, sv)
								fmt.Fprintf(sb, "%sif %s_cnt > 0 { _ = %s.withUnsafeMutableBytes { memcpy($0.baseAddress!, %s.contents(), %s_cnt) } }\n",
									ind, sv, sv, resolveBuf(slJ.InBufID), sv)
								stagedBuf[slJ.InBufID] = sv
							}
						} else {
							if slJ.ValBytes > 0 && slJ.InValOff >= 0 {
								sv := fmt.Sprintf("_%sStgV%d", tag, j)
								fmt.Fprintf(sb, "%svar %s = [UInt8](repeating: 0, count: %d)\n", ind, sv, slJ.ValBytes)
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeMutableBytes { memcpy($0.baseAddress!, _hostBuf.contents().advanced(by: %d), %d) }\n",
									ind, sv, slJ.InValOff, slJ.ValBytes)
								stagedHostVal[slJ.InValOff] = sv
							}
							sf := fmt.Sprintf("_%sStgF%d", tag, j)
							fmt.Fprintf(sb, "%slet %s = _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)\n", ind, sf, slJ.InFltOff)
							stagedHostFlt[slJ.InFltOff] = sf
							if slJ.EfltBytes > 0 && slJ.InEfltOff >= 0 {
								se := fmt.Sprintf("_%sStgE%d", tag, j)
								fmt.Fprintf(sb, "%svar %s = [UInt8](repeating: 0, count: %d)\n", ind, se, slJ.EfltBytes)
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeMutableBytes { memcpy($0.baseAddress!, _hostBuf.contents().advanced(by: %d), %d) }\n",
									ind, se, slJ.InEfltOff, slJ.EfltBytes)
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
						srcID := sl.InitBufID
						if fromKind == "next" {
							srcID = sl.NextBufID
						} else if fromKind == "in" {
							srcID = sl.InBufID
						}
						dstID := sl.InBufID
						if toKind == "out" {
							dstID = sl.OutBufID
						}
						if sv, ok := stagedBuf[srcID]; ok {
							fmt.Fprintf(sb, "%sif %s_cnt > 0 { _ = %s.withUnsafeBytes { memcpy(%s.contents(), $0.baseAddress!, %s_cnt) } }\n",
								ind, sv, sv, resolveBuf(dstID), sv)
						} else if srcID != dstID {
							nE := swiftDimExprWithHost(sl.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
							fmt.Fprintf(sb, "%sif (%s) > 0 { memcpy(%s.contents(), %s.contents(), (%s) * %d) }\n",
								ind, nE, resolveBuf(dstID), resolveBuf(srcID), nE, sl.ElemBytes)
						}
					} else {
						srcV, srcF, srcE := sl.InitValOff, sl.InitFltOff, sl.InitEfltOff
						if fromKind == "next" {
							srcV, srcF, srcE = sl.NextValOff, sl.NextFltOff, sl.NextEfltOff
						} else if fromKind == "in" {
							srcV, srcF, srcE = sl.InValOff, sl.InFltOff, sl.InEfltOff
						}
						dstV, dstF, dstE := sl.InValOff, sl.InFltOff, sl.InEfltOff
						if toKind == "out" {
							dstV, dstF, dstE = sl.OutValOff, sl.OutFltOff, sl.OutEfltOff
						}
						if sl.ValBytes > 0 && dstV >= 0 && srcV >= 0 {
							if sv, ok := stagedHostVal[srcV]; ok {
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeBytes { memcpy(_hostBuf.contents().advanced(by: %d), $0.baseAddress!, %d) }\n",
									ind, sv, dstV, sl.ValBytes)
							} else if dstV != srcV {
								fmt.Fprintf(sb, "%s_hostBuf.contents().advanced(by: %d).copyMemory(from: _hostBuf.contents().advanced(by: %d), byteCount: %d)\n",
									ind, dstV, srcV, sl.ValBytes)
							}
						}
						fltValExpr := fmt.Sprintf("_lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)", srcF)
						if sf, ok := stagedHostFlt[srcF]; ok {
							fltValExpr = sf
						}
						if extraFltExpr != "" {
							fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: %s | %s)\n", ind, dstF, fltValExpr, extraFltExpr)
						} else {
							fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: %s)\n", ind, dstF, fltValExpr)
						}
						if sl.EfltBytes > 0 && dstE >= 0 && srcE >= 0 {
							if se, ok := stagedHostEflt[srcE]; ok {
								fmt.Fprintf(sb, "%s_ = %s.withUnsafeBytes { memcpy(_hostBuf.contents().advanced(by: %d), $0.baseAddress!, %d) }\n",
									ind, se, dstE, sl.EfltBytes)
							} else if dstE != srcE {
								fmt.Fprintf(sb, "%s_hostBuf.contents().advanced(by: %d).copyMemory(from: _hostBuf.contents().advanced(by: %d), byteCount: %d)\n",
									ind, dstE, srcE, sl.EfltBytes)
							}
							if extraFltExpr != "" {
								fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self) | %s)\n",
									ind, dstE, dstE, extraFltExpr)
							}
						}
						if addFlt {
							fmt.Fprintf(sb, "%s_ebFlt |= %s\n", ind, fltValExpr)
						}
					}
				}
			}

			emitSwCopySlots(sub, st.EvolveBwdCotSlots, "init", "in", true, "", "ebc0")
			for _, sl := range st.EvolveBwdOuterSlots {
				if sl.IsBuf {
					if sl.ElemBytes > 0 {
						nE := swiftDimExprWithHost(sl.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
						fmt.Fprintf(sb, "%sif (%s) > 0 { memset(%s.contents(), 0, (%s) * %d) }\n", sub, nE, resolveBuf(sl.OutBufID), nE, sl.ElemBytes)
					}
				} else {
					if sl.ValBytes > 0 && sl.OutValOff >= 0 {
						fmt.Fprintf(sb, "%smemset(_hostBuf.contents().advanced(by: %d), 0, %d)\n", sub, sl.OutValOff, sl.ValBytes)
					}
					fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: UInt32(0))\n", sub, sl.OutFltOff)
					if sl.EfltBytes > 0 && sl.OutEfltOff >= 0 {
						fmt.Fprintf(sb, "%smemset(_hostBuf.contents().advanced(by: %d), 0, %d)\n", sub, sl.OutEfltOff, sl.EfltBytes)
					}
				}
			}
			fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _ebFlt)\n", sub)
			fmt.Fprintf(sb, "%sif _ebSteps < 0 {\n%s    _ebFlt |= LaminateFault.oob.rawValue\n", sub, sub)
			fmt.Fprintf(sb, "%s} else if _ebSteps > 0 {\n", sub)
			sub2 := sub + "    "
			// Transient C-slot replay scratch (read-only Tape anchors are never mutated):
			for i, sl := range st.ConvSlots {
				if sl.IsBuf {
					if sl.ElemBytes > 0 {
						nE := swiftDimExprWithHost(sl.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
						fmt.Fprintf(sb, "%slet _ebSlotB%d = Swift.max(0, (%s) * %d)\n", sub2, i, nE, sl.ElemBytes)
						fmt.Fprintf(sb, "%svar _ebScrB%d = [UInt8](repeating: 0, count: %d * _ebSlotB%d)\n", sub2, i, C, i)
					}
				} else if sl.ValBytes > 0 && sl.InValOff >= 0 {
					fmt.Fprintf(sb, "%svar _ebScrH%d = [UInt8](repeating: 0, count: %d * %d)\n", sub2, i, C, sl.ValBytes)
				}
			}
			fmt.Fprintf(sb, "%svar _ebSnapStep = [Int](repeating: 0, count: %d)\n", sub2, C)
			fmt.Fprintf(sb, "%slet _ebNumAnc = Swift.min(_ebSteps, %d)\n", sub2, C)
			fmt.Fprintf(sb, "%svar _ebFailed = false\n", sub2)

			emitSwLoadAnc0 := func(ind, segExpr string) {
				for i, sl := range st.ConvSlots {
					ancID := st.EvolveAnchorBufIDs[i]
					if sl.IsBuf {
						if sl.ElemBytes > 0 {
							fmt.Fprintf(sb, "%sif _ebSlotB%d > 0 { _ = _ebScrB%d.withUnsafeMutableBytes { memcpy($0.baseAddress!, %s.contents().advanced(by: (%s) * _ebSlotB%d), _ebSlotB%d) } }\n",
								ind, i, i, resolveBuf(ancID), segExpr, i, i)
						}
					} else if sl.ValBytes > 0 && sl.InValOff >= 0 {
						fmt.Fprintf(sb, "%s_ = _ebScrH%d.withUnsafeMutableBytes { memcpy($0.baseAddress!, %s.contents().advanced(by: (%s) * %d), %d) }\n",
							ind, i, resolveBuf(ancID), segExpr, sl.ValBytes, sl.ValBytes)
					}
				}
			}
			emitSwInstall := func(ind, idxExpr string) {
				for i, sl := range st.ConvSlots {
					if sl.IsBuf {
						if sl.ElemBytes > 0 {
							fmt.Fprintf(sb, "%sif _ebSlotB%d > 0 { _ = _ebScrB%d.withUnsafeBytes { memcpy(%s.contents(), $0.baseAddress!.advanced(by: (%s) * _ebSlotB%d), _ebSlotB%d) } }\n",
								ind, i, i, resolveBuf(sl.InBufID), idxExpr, i, i)
						}
					} else {
						if sl.ValBytes > 0 && sl.InValOff >= 0 {
							fmt.Fprintf(sb, "%s_ = _ebScrH%d.withUnsafeBytes { memcpy(_hostBuf.contents().advanced(by: %d), $0.baseAddress!.advanced(by: (%s) * %d), %d) }\n",
								ind, i, sl.InValOff, idxExpr, sl.ValBytes, sl.ValBytes)
						}
						fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: UInt32(0))\n", ind, sl.InFltOff)
						if sl.EfltBytes > 0 && sl.InEfltOff >= 0 {
							fmt.Fprintf(sb, "%smemset(_hostBuf.contents().advanced(by: %d), 0, %d)\n", ind, sl.InEfltOff, sl.EfltBytes)
						}
					}
				}
			}
			emitSwCapture := func(ind, idxExpr string) {
				for i, sl := range st.ConvSlots {
					if sl.IsBuf {
						if sl.ElemBytes > 0 {
							fmt.Fprintf(sb, "%sif _ebSlotB%d > 0 { _ = _ebScrB%d.withUnsafeMutableBytes { memcpy($0.baseAddress!.advanced(by: (%s) * _ebSlotB%d), %s.contents(), _ebSlotB%d) } }\n",
								ind, i, i, idxExpr, i, resolveBuf(sl.InBufID), i)
						}
					} else if sl.ValBytes > 0 && sl.InValOff >= 0 {
						fmt.Fprintf(sb, "%s_ = _ebScrH%d.withUnsafeMutableBytes { memcpy($0.baseAddress!.advanced(by: (%s) * %d), _hostBuf.contents().advanced(by: %d), %d) }\n",
							ind, i, idxExpr, sl.ValBytes, sl.InValOff, sl.ValBytes)
					}
				}
			}
			emitSwAdvance := func(ind, cntExpr, tag string) {
				fmt.Fprintf(sb, "%sfor _ in 0..<%s {\n", ind, cntExpr)
				aSub := ind + "    "
				fmt.Fprintf(sb, "%sif _ebFailed { break }\n", aSub)
				fmt.Fprintf(sb, "%slet _%sSF = _lamLoadHost(_faultBuf, offset: 0, as: UInt32.self)\n", aSub, tag)
				fmt.Fprintf(sb, "%s_lamStoreHost(_faultBuf, offset: 0, value: UInt32(0))\n", aSub)
				g.emitSwiftDispatchList(sb, km, st.StepDispatches, psoIdxByName, resolveBuf, ensureLazyBuf, dimI32Expr, aSub, true, dispSeq)
				fmt.Fprintf(sb, "%stry _flushGPU()\n", aSub)
				fmt.Fprintf(sb, "%slet _%sEF = _lamLoadHost(_faultBuf, offset: 0, as: UInt32.self)\n", aSub, tag)
				fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _%sSF)\n", aSub, tag)
				fmt.Fprintf(sb, "%sif _%sEF != 0 { _ebFlt |= _%sEF; _ebFailed = true; break }\n", aSub, tag, tag)
				emitSwCopySlots(aSub, st.ConvSlots, "next", "in", true, "", tag)
				fmt.Fprintf(sb, "%s}\n", ind)
			}

			fmt.Fprintf(sb, "%sfor _ebSeg in stride(from: _ebNumAnc - 1, through: 0, by: -1) {\n", sub2)
			sub3 := sub2 + "    "
			fmt.Fprintf(sb, "%sif _ebFailed { break }\n", sub3)
			fmt.Fprintf(sb, "%slet _ebSegStart = (_ebSeg * _ebSteps) / _ebNumAnc\n", sub3)
			fmt.Fprintf(sb, "%slet _ebSegEnd = (_ebSeg + 1 < _ebNumAnc) ? ((_ebSeg + 1) * _ebSteps) / _ebNumAnc : _ebSteps\n", sub3)
			fmt.Fprintf(sb, "%svar _ebTop = 0\n", sub3)
			emitSwLoadAnc0(sub3, "_ebSeg")
			fmt.Fprintf(sb, "%s_ebSnapStep[0] = _ebSegStart\n", sub3)
			fmt.Fprintf(sb, "%sfor _ebT in stride(from: _ebSegEnd - 1, through: _ebSegStart, by: -1) {\n", sub3)
			sub4 := sub3 + "    "
			fmt.Fprintf(sb, "%sif _ebFailed { break }\n", sub4)
			fmt.Fprintf(sb, "%swhile _ebTop > 0 && _ebSnapStep[_ebTop] > _ebT { _ebTop -= 1 }\n", sub4)
			fmt.Fprintf(sb, "%svar _ebLoaded = false\n", sub4)
			fmt.Fprintf(sb, "%swhile _ebSnapStep[_ebTop] < _ebT && !_ebFailed {\n", sub4)
			sub5 := sub4 + "    "
			fmt.Fprintf(sb, "%slet _ebCur = _ebSnapStep[_ebTop]\n", sub5)
			fmt.Fprintf(sb, "%slet _ebRem = _ebT - _ebCur\n", sub5)
			fmt.Fprintf(sb, "%slet _ebFree = (%d - 1) - _ebTop\n", sub5, C)
			fmt.Fprintf(sb, "%slet _ebIsFinal = (_ebFree <= 0 || _ebRem <= 1)\n", sub5)
			fmt.Fprintf(sb, "%slet _ebAdv = _ebIsFinal ? _ebRem : _lamRevolveOptAdvance(_ebRem, _ebFree)\n", sub5)
			emitSwInstall(sub5, "_ebTop")
			emitSwAdvance(sub5, "_ebAdv", "ebac")
			fmt.Fprintf(sb, "%sif _ebIsFinal { _ebLoaded = true; break }\n", sub5)
			fmt.Fprintf(sb, "%sif _ebFailed { break }\n", sub5)
			fmt.Fprintf(sb, "%s_ebTop += 1\n", sub5)
			emitSwCapture(sub5, "_ebTop")
			fmt.Fprintf(sb, "%s_ebSnapStep[_ebTop] = _ebCur + _ebAdv\n", sub5)
			fmt.Fprintf(sb, "%s}\n", sub4)
			fmt.Fprintf(sb, "%sif _ebFailed { break }\n", sub4)
			fmt.Fprintf(sb, "%sif !_ebLoaded {\n", sub4)
			emitSwInstall(sub4+"    ", "_ebTop")
			fmt.Fprintf(sb, "%s}\n", sub4)
			// Single-step backward VJP at `state[_ebT]`:
			fmt.Fprintf(sb, "%slet _ebBSF = _lamLoadHost(_faultBuf, offset: 0, as: UInt32.self)\n", sub4)
			fmt.Fprintf(sb, "%s_lamStoreHost(_faultBuf, offset: 0, value: UInt32(0))\n", sub4)
			g.emitSwiftDispatchList(sb, km, st.BwdStepDispatches, psoIdxByName, resolveBuf, ensureLazyBuf, dimI32Expr, sub4, true, dispSeq)
			fmt.Fprintf(sb, "%stry _flushGPU()\n", sub4)
			fmt.Fprintf(sb, "%slet _ebBEF = _lamLoadHost(_faultBuf, offset: 0, as: UInt32.self)\n", sub4)
			fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _ebBSF)\n", sub4)
			fmt.Fprintf(sb, "%sif _ebBEF != 0 { _ebFlt |= _ebBEF; _ebFailed = true; break }\n", sub4)
			emitSwCopySlots(sub4, st.EvolveBwdCotSlots, "next", "in", true, "", "ebcb")
			for i, sl := range st.EvolveBwdOuterSlots {
				leaves := st.EvolveBwdOuterLeaves[i]
				if len(leaves) == 0 {
					continue
				}
				var lps []string
				for _, lf := range leaves {
					lps = append(lps, fmt.Sprintf("(%d, %v)", lf.ByteOff, lf.IsF64))
				}
				lArr := "[" + strings.Join(lps, ", ") + "]"
				if sl.IsBuf {
					if sl.ElemBytes > 0 {
						nE := swiftDimExprWithHost(sl.Dim, func(dp string) string { return fmt.Sprintf("Int(%s)", dimI32Expr(dp)) }, km, true)
						fmt.Fprintf(sb, "%s_lamAccumFloatLeaves(%s.contents(), %s.contents(), %s, %d, %s, &_ebFlt)\n",
							sub4, resolveBuf(sl.OutBufID), resolveBuf(sl.NextBufID), nE, sl.ElemBytes, lArr)
					}
				} else if sl.ValBytes > 0 && sl.OutValOff >= 0 && sl.NextValOff >= 0 {
					fmt.Fprintf(sb, "%s_lamAccumFloatLeaves(_hostBuf.contents().advanced(by: %d), _hostBuf.contents().advanced(by: %d), 1, %d, %s, &_ebFlt)\n",
						sub4, sl.OutValOff, sl.NextValOff, sl.ValBytes, lArr)
					fmt.Fprintf(sb, "%s_ebFlt |= _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self)\n", sub4, sl.NextFltOff)
				}
			}
			fmt.Fprintf(sb, "%s}\n", sub3)
			fmt.Fprintf(sb, "%s}\n", sub2)
			fmt.Fprintf(sb, "%s}\n", sub)
			fmt.Fprintf(sb, "%s_lamOrFault(_faultBuf, _ebFlt)\n", sub)
			emitSwCopySlots(sub, st.EvolveBwdCotSlots, "in", "out", false, "_ebFlt", "ebco")
			for _, sl := range st.EvolveBwdOuterSlots {
				if !sl.IsBuf {
					fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self) | _ebFlt)\n",
						sub, sl.OutFltOff, sl.OutFltOff)
					if sl.EfltBytes > 0 && sl.OutEfltOff >= 0 {
						fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: _lamLoadHost(_hostBuf, offset: %d, as: UInt32.self) | _ebFlt)\n",
							sub, sl.OutEfltOff, sl.OutEfltOff)
					}
				}
			}
			fmt.Fprintf(sb, "%s}\n", indent)
		}
	}
}

func patchHostStoreOffsets(lines []string, km *swiftKernelMetalPlan) []string {
	out := make([]string, len(lines))
	for i, ln := range lines {
		patched := ln
		for idx, in := range km.Plan.Inputs {
			if !in.IsBuf {
				needle := fmt.Sprintf("offset: %d,", -(idx + 1))
				if strings.Contains(patched, needle) {
					patched = strings.Replace(patched, needle, fmt.Sprintf("offset: %d,", km.ValOffsets[in.Name]), 1)
					break
				}
			}
		}
		out[i] = patched
	}
	return out
}

func emitSwiftDimValidation(sb *strings.Builder, plan *LayKernelPlan, km *swiftKernelMetalPlan, indent string) {
	for _, dp := range plan.DimParams {
		dv := "_dim_" + sanitizeABIIdent(dp)
		fmt.Fprintf(sb, "%sif %s < 0 || %s > Int(Int32.max) { throw LaminateFault.oob }\n", indent, dv, dv)
		if km != nil {
			fmt.Fprintf(sb, "%slet %s_i32 = Int32(%s)\n", indent, dv, dv)
			fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: %s_i32)\n", indent, km.DimOffsets[dp], dv)
		}
	}
	for _, bid := range plan.BufOrder {
		meta := plan.Bufs[bid]
		if len(meta.Dim.Atoms) > 1 {
			fmt.Fprintf(sb, "%sdo {\n%s    var _prod: Int64 = 1\n", indent, indent)
			for _, a := range meta.Dim.Atoms {
				aExpr := a
				if _, err := strconv.Atoi(a); err != nil {
					aExpr = "Int64(_dim_" + sanitizeABIIdent(a) + ")"
				}
				fmt.Fprintf(sb, "%s    _prod *= %s\n%s    if _prod < 0 || _prod > Int64(Int32.max) { throw LaminateFault.oob }\n", indent, aExpr, indent)
			}
			fmt.Fprintf(sb, "%s}\n", indent)
		}
	}
}

// collectNamedTypeRefs records the public name of every struct `t` mentions, including through struct fields.
func (g *swiftGenCtx) collectNamedTypeRefs(t ast.TypeExpr, out map[string]bool) {
	seen := map[string]bool{}
	var visit func(t ast.TypeExpr)
	visit = func(t ast.TypeExpr) {
		switch t.Kind {
		case ast.TypeTuple:
			for _, el := range t.Tuple {
				visit(el)
			}
		case ast.TypeArray:
			if t.Elem != nil {
				visit(*t.Elem)
			}
		case ast.TypeNamed:
			out[swiftPublicStructBaseName(t.Name)] = true
			for _, va := range t.ValTypeArgs {
				visit(va)
			}
			if sd, ok := g.shapeMap[t.Name]; ok && !sd.Untyped && !seen[t.Name] {
				seen[t.Name] = true
				for _, sl := range sd.Slots {
					visit(sl.Type)
				}
			}
		}
	}
	visit(t)
}

// CompileSwiftModule compiles all exported `kernel def`s (or `opts.EntryFilter`) of a Scala `.lay` `*ast.Corpus`
// into a standalone Swift 6 module (`<ModuleKernels>.swift` + `LaminateRuntime.swift`) + unified Metal shader source (`<pkg>.metal`),
// preserving G1 provenance, `@frozen` struct ABI parity, nested `Struct.Cot` types, `.fwd`/`.bwd`/`.vjp` AD
// (`fwd` + `bwd` shaders compiled once!), and `encode(into:)` / `encodeBuffers(into:)` GPU batching (`G7`).
func CompileSwiftModule(c *ast.Corpus, opts CompileSwiftOptions) (*CompiledSwiftModule, error) {
	if c == nil || c.Dialect != ast.DialectScala {
		return nil, fmt.Errorf("-target swift requires a Scala .lay package")
	}
	if !c.IsLay {
		return nil, fmt.Errorf("-target swift requires a typed .lay package (in Laminate v2, kernel def declarations live in .lay files)")
	}
	if err := SynthesizeScalaCorpusGrads(c); err != nil {
		return nil, err
	}

	modStruct := strings.TrimSpace(opts.ModuleStructName)
	if modStruct == "" {
		modStruct = defaultSwiftModuleStructName(c.Package)
	} else {
		if err := validateSwiftModuleTypeName(modStruct); err != nil {
			return nil, err
		}
	}
	if err := validateSwiftModuleTypeName(modStruct); err != nil {
		return nil, err
	}

	entryFilter := strings.TrimPrefix(strings.TrimSpace(opts.EntryFilter), "kernel.")
	if strings.HasSuffix(entryFilter, ".vjp") || strings.HasSuffix(entryFilter, ".fwd") || strings.HasSuffix(entryFilter, ".bwd") {
		entryFilter = entryFilter[:strings.LastIndex(entryFilter, ".")]
	}

	// Skip both synthesized AD kernels AND custom `grad` override member kernels (`cus.fwd`, `cus.bwd`, `cus.vjp`)!
	gradMemberKernels := map[string]bool{}
	gradOrTapeShapes := map[string]bool{}
	for _, sp := range c.ScalaGradSpecs {
		gradOrTapeShapes[sp.GradShapeName] = true
		gradOrTapeShapes[sp.TapeShapeName] = true
		if sp.IsKernel {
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

	var userKernels []ast.KernelDecl
	kernMap := c.KernelMap()
	for _, kd := range c.Kernels {
		if kd.IsSynthesized || gradMemberKernels[kd.Selector] {
			continue
		}
		if entryFilter != "" && kd.Selector != entryFilter {
			continue
		}
		userKernels = append(userKernels, kd)
	}
	if len(userKernels) == 0 {
		if entryFilter != "" {
			return nil, fmt.Errorf("kernel %q not found in package %s", entryFilter, c.Package)
		}
		return nil, fmt.Errorf("package %s defines no exported 'kernel def' entrypoints", c.Package)
	}

	// Validate user struct names against Swift/Metal/Laminate reserved names and `modStruct`:
	userStructNames := map[string]string{} // pubName -> raw sd.Name
	for _, sd := range c.Shapes {
		if sd.IsSynthesized || gradOrTapeShapes[sd.Name] {
			continue
		}
		pubName := swiftPublicStructBaseName(sd.Name)
		if swiftReservedKeywords[pubName] || swiftForbiddenTypeNames[pubName] || isReservedLaminateArrName(pubName) {
			return nil, fmt.Errorf("case class %q collides with reserved Swift/Metal/Laminate type %q under -target swift", sd.Name, pubName)
		}
		if pubName == modStruct {
			return nil, fmt.Errorf("case class %q collides with Swift module runner struct name %q (pass -swift-type <DistinctName>)", sd.Name, modStruct)
		}
		userStructNames[pubName] = sd.Name
	}

	// Validate kernel property names, runner struct collisions (`fooBar` vs `foo_bar`), and `@grad` nested-name collisions:
	seenRunnerTypes := map[string]string{}
	for _, kd := range userKernels {
		switch kd.Selector {
		case "device", "commandQueue", "pipelines", "offTableBuf", "compilerVersion", "packageName", "sourceSHA256", "metalShaderSource":
			return nil, fmt.Errorf("kernel %q collides with reserved %s property %q under -target swift", kd.Selector, modStruct, kd.Selector)
		}
		runnerName := kernelRunnerStructName(kd.Selector)
		if prevSel, dup := seenRunnerTypes[runnerName]; dup {
			return nil, fmt.Errorf("kernels %q and %q both map to Swift runner struct %q under -target swift", prevSel, kd.Selector, runnerName)
		}
		seenRunnerTypes[runnerName] = kd.Selector
		if runnerName == modStruct {
			return nil, fmt.Errorf("Swift module type %q collides with the runner struct of kernel %q (pass a different -swift-type)", modStruct, kd.Selector)
		}
		if origSD, clash := userStructNames[runnerName]; clash {
			return nil, fmt.Errorf("kernel %q Swift runner struct %q collides with case class %q under -target swift", kd.Selector, runnerName, origSD)
		}
	}

	g := newSwiftGenCtx(c, modStruct, userKernels[0].Module)
	if rawCot, ok := userStructNames["Cot"]; ok {
		for base := range g.cotOfStruct {
			refs := map[string]bool{}
			for _, sl := range g.shapeMap[base].Slots {
				g.collectNamedTypeRefs(sl.Type, refs)
			}
			if refs["Cot"] {
				return nil, fmt.Errorf("case class %q is used by %q, whose cotangent is the nested type %s.Cot under -target swift; rename %q", rawCot, base, swiftPublicStructBaseName(base), rawCot)
			}
		}
	}
	mb := newSwiftMetalModuleBuilder()

	type compiledEntry struct {
		kd       ast.KernelDecl
		primalKM *swiftKernelMetalPlan
		hasGrad  bool
		gradSpec ast.ScalaGradSpec
		fwdKD    ast.KernelDecl
		bwdKD    ast.KernelDecl
		fwdKM    *swiftKernelMetalPlan
		bwdKM    *swiftKernelMetalPlan
		vjp      *swiftCustomVJP
	}
	entries := make([]compiledEntry, 0, len(userKernels))
	var exportedNames []string

	for _, kd := range userKernels {
		exportedNames = append(exportedNames, kd.Selector)
		for _, p := range kd.Params {
			g.collectTypesInTypeExpr(p.Type)
		}
		g.collectTypesInTypeExpr(kd.ReturnType)

		pPlan, err := LowerLayKernel(c, kd)
		if err != nil {
			return nil, fmt.Errorf("kernel %s: %w", kd.Selector, err)
		}
		pKM, err := mb.compileKernelPlan(pPlan, defaultLayKernelSymbol(c, kd))
		if err != nil {
			return nil, fmt.Errorf("kernel %s Metal codegen: %w", kd.Selector, err)
		}
		ce := compiledEntry{
			kd:       kd,
			primalKM: pKM,
		}
		if sp, ok := g.gradByKern[kd.Selector]; ok {
			// Check that no parameter/return type of an `@grad` kernel references a user struct named `Grad`, `Tape`, `Fwd`, `Bwd`, `Vjp`, or `PendingResult`
			// (which would be shadowed inside `<Runner>Kernel`):
			refNames := map[string]bool{}
			for _, p := range kd.Params {
				if p.Name == "dOut" {
					return nil, fmt.Errorf("@grad kernel %q parameter name \"dOut\" is reserved for .vjp(..., dOut:) under -target swift", kd.Selector)
				}
				g.collectNamedTypeRefs(p.Type, refNames)
			}
			g.collectNamedTypeRefs(kd.ReturnType, refNames)
			for rn := range swiftReservedNestedGradNames {
				if refNames[rn] {
					if _, isUser := userStructNames[rn]; isUser {
						return nil, fmt.Errorf("@grad kernel %q references user case class %q, which collides with nested AD member %s.%s",
							kd.Selector, rn, kernelRunnerStructName(kd.Selector), rn)
					}
				}
			}

			fwdKD, okF := kernMap[sp.FwdKernelSel]
			bwdKD, okB := kernMap[sp.BwdKernelSel]
			if !okF || !okB {
				return nil, fmt.Errorf("@grad kernel %s missing synthesized .fwd/.bwd kernels", kd.Selector, )
			}
			for _, p := range sp.ParamCotTypes {
				g.collectTypesInTypeExpr(p)
			}
			g.collectTypesInTypeExpr(sp.OutCotType)
			if gradSD, okG := g.shapeMap[sp.GradShapeName]; okG {
				for _, sl := range gradSD.Slots {
					g.collectTypesInTypeExpr(sl.Type)
				}
			}
			fwdPlan, err := LowerLayKernel(c, fwdKD)
			if err != nil {
				return nil, fmt.Errorf("kernel %s.fwd: %w", kd.Selector, err)
			}
			bwdPlan, err := LowerLayKernel(c, bwdKD)
			if err != nil {
				return nil, fmt.Errorf("kernel %s.bwd: %w", kd.Selector, err)
			}
			fwdKM, err := mb.compileKernelPlan(fwdPlan, defaultLayKernelSymbol(c, fwdKD))
			if err != nil {
				return nil, fmt.Errorf("kernel %s.fwd Metal codegen: %w", kd.Selector, err)
			}
			bwdKM, err := mb.compileKernelPlan(bwdPlan, defaultLayKernelSymbol(c, bwdKD))
			if err != nil {
				return nil, fmt.Errorf("kernel %s.bwd Metal codegen: %w", kd.Selector, err)
			}
			ce.hasGrad = true
			ce.gradSpec = sp
			ce.fwdKD = fwdKD
			ce.bwdKD = bwdKD
			ce.fwdKM = fwdKM
			ce.bwdKM = bwdKM
			if hasHandWrittenVJP(c, sp) {
				vjpKD, ok := kernMap[sp.VJPKernelSel]
				if !ok {
					return nil, fmt.Errorf("kernel %s is missing its custom .vjp kernel", kd.Selector)
				}
				vjpPlan, err := LowerLayKernel(c, vjpKD)
				if err != nil {
					return nil, fmt.Errorf("kernel %s.vjp: %w", kd.Selector, err)
				}
				vjpKM, err := mb.compileKernelPlan(vjpPlan, defaultLayKernelSymbol(c, vjpKD))
				if err != nil {
					return nil, fmt.Errorf("kernel %s.vjp Metal codegen: %w", kd.Selector, err)
				}
				ce.vjp = &swiftCustomVJP{kd: vjpKD, km: vjpKM}
			}
		}
		entries = append(entries, ce)
	}

	// Collect all fixed-size `Arr` and tuple ABI types referenced across user shapes & cotangent shapes in deterministic sorted order (G1):
	for _, sd := range c.Shapes {
		if sd.IsSynthesized || gradOrTapeShapes[sd.Name] {
			continue
		}
		if !sd.Untyped {
			for _, sl := range sd.Slots {
				g.collectTypesInTypeExpr(sl.Type)
			}
		}
	}
	sortedCotKeys := make([]string, 0, len(g.cotOfStruct))
	for k := range g.cotOfStruct {
		sortedCotKeys = append(sortedCotKeys, k)
	}
	sort.Strings(sortedCotKeys)
	for _, k := range sortedCotKeys {
		cotSD := g.cotOfStruct[k]
		for _, sl := range cotSD.Slots {
			g.collectTypesInTypeExpr(sl.Type)
		}
	}

	metalSrc := mb.finishMetalSource(c)
	prov := ComputeProvenance(c)
	runtimeSrc := GenerateSwiftRuntimeSource()

	var sw strings.Builder
	sw.WriteString(FormatProvenanceHeader(c))
	sw.WriteString("import Foundation\nimport Metal\nimport simd\n")

	// Emit user shapes (auto-lifted `.lam` generic `@frozen` structs, concrete `.lay` `@frozen` structs + nested `.Cot`,
	// and `.lay` runtime buffer containers + nested `.Cot`):
	// Shapes imported from other packages go inside the module struct (`importedBuf`).
	var shapeBuf, importedBuf, importedExts strings.Builder
	emittedShape := map[string]bool{}
	for _, sd := range c.Shapes {
		if sd.IsSynthesized || gradOrTapeShapes[sd.Name] || emittedShape[sd.Name] {
			continue
		}
		emittedShape[sd.Name] = true
		pubName := swiftPublicStructBaseName(sd.Name)
		out, ind := &shapeBuf, ""
		if g.isImportedShape(sd.Name) {
			out, ind = &importedBuf, "    "
		}
		out.WriteByte('\n')
		if sd.Untyped {
			fmt.Fprintf(out, "%s@frozen public struct %s<T: Sendable>: Sendable {\n", ind, pubName)
			var initParams, initLines []string
			for _, sl := range sd.Slots {
				fn := swiftIdent(sl.Name)
				fmt.Fprintf(out, "%s    public var %s: T\n", ind, fn)
				initParams = append(initParams, fmt.Sprintf("%s: T", fn))
				initLines = append(initLines, fmt.Sprintf("%s        self.%s = %s", ind, fn, fn))
			}
			fmt.Fprintf(out, "\n%[1]s    @inlinable\n%[1]s    public init(%[2]s) {\n%[3]s\n%[1]s    }\n%[1]s}\n", ind,
				strings.Join(initParams, ", "), strings.Join(initLines, "\n"))
			exts := out
			if g.isImportedShape(sd.Name) {
				exts = &importedExts
			}
			fmt.Fprintf(exts, "extension %s: Equatable where T: Equatable {}\n", g.publicStructName(sd.Name))
		} else if shapeDeclIsLayContainer(sd) {
			cotSD, hasCot := g.cotOfStruct[sd.Name]
			g.emitContainerStruct(out, pubName, sd, ind, func(sub *strings.Builder) {
				if hasCot {
					sub.WriteByte('\n')
					g.emitContainerStruct(sub, "Cot", cotSD, ind+"    ", nil)
				}
			})
		} else {
			cotSD, hasCot := g.cotOfStruct[sd.Name]
			var nestedErr error
			if err := g.emitFrozenValueStruct(out, pubName, sd, ind, func(sub *strings.Builder) {
				if hasCot {
					sub.WriteByte('\n')
					nestedErr = g.emitFrozenValueStruct(sub, "Cot", cotSD, ind+"    ", nil)
				}
			}); err != nil {
				return nil, err
			}
			if nestedErr != nil {
				return nil, nestedErr
			}
		}
	}

	// Build kernel runner structs into `kernelsBuf` so any tuple ABI structs or `Arr` lengths > 16 discovered inside `Grad`/outputs
	// get registered before we emit `_LamTup_*` and large nested `LaminateArr<K>` structs!
	var kernelsBuf strings.Builder
	for _, ce := range entries {
		if err := g.emitOneKernelRunnerStruct(&kernelsBuf, ce.kd, ce.primalKM, ce.hasGrad, ce.gradSpec, ce.fwdKD, ce.bwdKD, ce.fwdKM, ce.bwdKM, ce.vjp, mb.psoIdxByName); err != nil {
			return nil, err
		}
	}

	var largeArrLens []int
	for k := range g.arrLengths {
		if k > sharedRuntimeMaxArrLen {
			largeArrLens = append(largeArrLens, k)
		}
	}
	sort.Ints(largeArrLens)

	if shapeBuf.Len() > 0 {
		sw.WriteString("\n// MARK: - Value & Container Shapes (C8)\n")
		sw.WriteString(shapeBuf.String())
	}

	if len(g.tupOrder) > 0 {
		sw.WriteString("\n// MARK: - File-Private C/Metal ABI Tuple Layout Bridges\n\n")
		for _, ti := range g.tupOrder {
			sw.WriteString(ti.Decl + "\n\n")
		}
	}

	// Emit top-level `<ModuleKernels>` struct:
	fmt.Fprintf(&sw, "\n// MARK: - Module Kernel Runner (%s)\n\n", modStruct)
	fmt.Fprintf(&sw, "public struct %s: @unchecked Sendable {\n", modStruct)
	fmt.Fprintf(&sw, "    public static let compilerVersion: String = %q\n", prov.CompilerVersion)
	fmt.Fprintf(&sw, "    public static let packageName: String = %q\n", prov.Package)
	fmt.Fprintf(&sw, "    public static let sourceSHA256: String = %q\n", prov.SourceSHA256)
	fmt.Fprintf(&sw, "    public static let metalShaderSource: String = %s\n\n", swiftMultilineStringLiteral(metalSrc))
	sw.WriteString("    public let device: MTLDevice\n")
	sw.WriteString("    public let commandQueue: MTLCommandQueue\n")
	sw.WriteString("    internal let pipelines: [MTLComputePipelineState]\n")
	sw.WriteString("    internal let offTableBuf: MTLBuffer\n\n")

	for _, ce := range entries {
		kProp := swiftIdent(ce.kd.Selector)
		kTy := kernelRunnerStructName(ce.kd.Selector)
		fmt.Fprintf(&sw, "    public let %s: %s\n", kProp, kTy)
		// Emit ergonomic `public typealias <PascalName> = <PascalName>Kernel` whenever `<PascalName>` cannot shadow
		// any user struct, Swift/Metal/Laminate type, or `modStruct`!
		shortAlias := pascalSwiftIdent(ce.kd.Selector)
		if shortAlias != kTy &&
			shortAlias != modStruct &&
			!swiftReservedKeywords[shortAlias] &&
			!swiftForbiddenTypeNames[shortAlias] &&
			!swiftReservedNestedGradNames[shortAlias] &&
			!isReservedLaminateArrName(shortAlias) {
			if _, clashesUserStruct := userStructNames[shortAlias]; !clashesUserStruct {
				if _, clashesRunner := seenRunnerTypes[shortAlias]; !clashesRunner {
					fmt.Fprintf(&sw, "    public typealias %s = %s\n", shortAlias, kTy)
				}
			}
		}
	}

	sw.WriteString("\n    public init(\n        device: MTLDevice? = MTLCreateSystemDefaultDevice(),\n        commandQueue: MTLCommandQueue? = nil,\n        library: MTLLibrary? = nil\n    ) throws {\n")
	sw.WriteString("        guard let dev = device else { throw LaminateRuntimeError.metalAllocationFailed(\"MTLCreateSystemDefaultDevice\") }\n")
	sw.WriteString("        guard let queue = commandQueue ?? dev.makeCommandQueue() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeCommandQueue\") }\n")
	sw.WriteString("        let lib: MTLLibrary\n")
	sw.WriteString("        if let provided = library {\n")
	sw.WriteString("            lib = provided\n")
	sw.WriteString("        } else {\n")
	sw.WriteString("            let opts = MTLCompileOptions()\n")
	sw.WriteString("            if #available(macOS 15.0, iOS 18.0, *) {\n")
	sw.WriteString("                opts.mathMode = .safe\n")
	sw.WriteString("                opts.mathFloatingPointFunctions = .precise\n")
	sw.WriteString("            }\n")
	sw.WriteString("            lib = try dev.makeLibrary(source: Self.metalShaderSource, options: opts)\n")
	sw.WriteString("        }\n")
	if len(mb.allStageNames) == 0 {
		sw.WriteString("        let psos: [MTLComputePipelineState] = []\n")
	} else {
		var quotedNames []string
		for _, sn := range mb.allStageNames {
			quotedNames = append(quotedNames, fmt.Sprintf("%q", sn))
		}
		fmt.Fprintf(&sw, "        let stageNames: [String] = [%s]\n", strings.Join(quotedNames, ", "))
		sw.WriteString("        var psos: [MTLComputePipelineState] = []\n")
		sw.WriteString("        psos.reserveCapacity(stageNames.count)\n")
		sw.WriteString("        for name in stageNames {\n")
		sw.WriteString("            guard let fn = lib.makeFunction(name: name) else { throw LaminateRuntimeError.metalAllocationFailed(\"makeFunction(\\(name))\") }\n")
		sw.WriteString("            psos.append(try dev.makeComputePipelineState(function: fn))\n")
		sw.WriteString("        }\n")
	}
	fmt.Fprintf(&sw, "        let offBuf = try _lamMakeBase64Buffer(device: dev, base64: %q)\n", mb.offTableBase64())
	sw.WriteString("        self.device = dev\n")
	sw.WriteString("        self.commandQueue = queue\n")
	sw.WriteString("        self.pipelines = psos\n")
	sw.WriteString("        self.offTableBuf = offBuf\n")
	for _, ce := range entries {
		kProp := swiftIdent(ce.kd.Selector)
		kTy := kernelRunnerStructName(ce.kd.Selector)
		fmt.Fprintf(&sw, "        self.%s = %s(device: dev, commandQueue: queue, pipelines: psos, offTableBuf: offBuf)\n", kProp, kTy)
	}
	sw.WriteString("    }\n")

	for _, k := range largeArrLens {
		emitSwiftArrStructDecl(&sw, k, "    ")
	}

	sw.WriteString(importedBuf.String())
	sw.WriteString(kernelsBuf.String())
	sw.WriteString("}\n")
	sw.WriteString(importedExts.String())
	for _, k := range largeArrLens {
		fmt.Fprintf(&sw, "extension %s.LaminateArr%d: Equatable where T: Equatable {}\n", modStruct, k)
	}

	metalFile := defaultMetalFileStem(c.Package) + ".metal"
	swiftFile := modStruct + ".swift"
	return &CompiledSwiftModule{
		ModuleStructName: modStruct,
		RuntimeFileName:  "LaminateRuntime.swift",
		MetalFileName:    metalFile,
		SwiftFileName:    swiftFile,
		RuntimeSource:    runtimeSrc,
		SwiftSource:      sw.String(),
		MetalSource:      metalSrc,
		Provenance:       prov,
		KernelNames:      exportedNames,
		StageNames:       mb.allStageNames,
	}, nil
}

// WriteSwiftModule compiles `c` to Swift 6 + Metal and writes `LaminateRuntime.swift`, `<ModuleKernels>.swift`, and `<pkg>.metal` into `outDir`.
func WriteSwiftModule(c *ast.Corpus, opts CompileSwiftOptions, outDir string) (*CompiledSwiftModule, error) {
	mod, err := CompileSwiftModule(c, opts)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(outDir, mod.RuntimeFileName), []byte(mod.RuntimeSource), 0644); err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(outDir, mod.SwiftFileName), []byte(mod.SwiftSource), 0644); err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(outDir, mod.MetalFileName), []byte(mod.MetalSource), 0644); err != nil {
		return nil, err
	}
	return mod, nil
}

func swiftMultilineStringLiteral(s string) string {
	hashes := "#"
	for strings.Contains(s, `"""`+hashes) || strings.Contains(s, `\`+hashes) {
		hashes += "#"
	}
	trimmed := strings.TrimRight(s, "\n")
	return hashes + "\"\"\"\n" + trimmed + "\n\"\"\"" + hashes
}

// swiftCustomVJP is the compiled `vjp` of a `grad` block that defines its own, instead of running `fwd` then `bwd`.
type swiftCustomVJP struct {
	kd ast.KernelDecl
	km *swiftKernelMetalPlan
}

func hasHandWrittenVJP(c *ast.Corpus, sp ast.ScalaGradSpec) bool {
	if !sp.IsCustom {
		return false
	}
	md, ok := c.ModuleMethodMap()[sp.Module+"."+sp.VJPMethodSel]
	return ok && !md.IsSynthesized
}

func (g *swiftGenCtx) emitOneKernelRunnerStruct(
	sb *strings.Builder,
	kd ast.KernelDecl,
	primalKM *swiftKernelMetalPlan,
	hasGrad bool,
	sp ast.ScalaGradSpec,
	fwdKD, bwdKD ast.KernelDecl,
	fwdKM, bwdKM *swiftKernelMetalPlan,
	customVJP *swiftCustomVJP,
	psoIdxByName map[string]int,
) error {
	kStruct := kernelRunnerStructName(kd.Selector)
	fmt.Fprintf(sb, "\n    public struct %s: @unchecked Sendable {\n", kStruct)
	sb.WriteString("        internal let device: MTLDevice\n")
	sb.WriteString("        internal let commandQueue: MTLCommandQueue\n")
	sb.WriteString("        internal let pipelines: [MTLComputePipelineState]\n")
	sb.WriteString("        internal let offTableBuf: MTLBuffer\n")
	if hasGrad {
		sb.WriteString("        public let fwd: Fwd\n")
		sb.WriteString("        public let bwd: Bwd\n")
		sb.WriteString("        public let vjp: Vjp\n")
	}
	sb.WriteString("\n        internal init(device: MTLDevice, commandQueue: MTLCommandQueue, pipelines: [MTLComputePipelineState], offTableBuf: MTLBuffer) {\n")
	sb.WriteString("            self.device = device\n")
	sb.WriteString("            self.commandQueue = commandQueue\n")
	sb.WriteString("            self.pipelines = pipelines\n")
	sb.WriteString("            self.offTableBuf = offTableBuf\n")
	if hasGrad {
		sb.WriteString("            let _f = Fwd(device: device, commandQueue: commandQueue, pipelines: pipelines, offTableBuf: offTableBuf)\n")
		sb.WriteString("            let _b = Bwd(device: device, commandQueue: commandQueue, pipelines: pipelines, offTableBuf: offTableBuf)\n")
		sb.WriteString("            self.fwd = _f\n")
		sb.WriteString("            self.bwd = _b\n")
		if customVJP != nil {
			sb.WriteString("            self.vjp = Vjp(device: device, commandQueue: commandQueue, pipelines: pipelines, offTableBuf: offTableBuf)\n")
		} else {
			sb.WriteString("            self.vjp = Vjp(device: device, commandQueue: commandQueue, fwd: _f, bwd: _b)\n")
		}
	}
	sb.WriteString("        }\n")

	if err := g.emitStandardPlanMethods(sb, kd.Selector, kd.Params, kd.ReturnType, primalKM, psoIdxByName, "        "); err != nil {
		return err
	}

	if hasGrad {
		gradSD, okG := g.shapeMap[sp.GradShapeName]
		if !okG {
			return fmt.Errorf("missing Grad shape %q for kernel %s", sp.GradShapeName, kd.Selector)
		}
		sb.WriteByte('\n')
		if shapeDeclIsLayContainer(gradSD) {
			g.emitContainerStruct(sb, "Grad", gradSD, "        ", nil)
		} else {
			if err := g.emitFrozenValueStruct(sb, "Grad", gradSD, "        ", nil); err != nil {
				return err
			}
		}
		sb.WriteString("\n        public struct Tape: @unchecked Sendable {\n")
		sb.WriteString("            internal let dims: [String: Int]\n")
		sb.WriteString("            internal let leaves: [_LamTapeLeaf]\n")
		sb.WriteString("            fileprivate let _commandBuffer: MTLCommandBuffer\n")
		sb.WriteString("            fileprivate let _faultBuffer: MTLBuffer\n")
		sb.WriteString("        }\n")

		if err := g.emitGradFwdStruct(sb, kd, fwdKD, primalKM, fwdKM, psoIdxByName, "        "); err != nil {
			return err
		}
		if err := g.emitGradBwdStruct(sb, sp, bwdKD, bwdKM, fwdKM.HasHostSync, psoIdxByName, "        "); err != nil {
			return err
		}
		if customVJP != nil {
			sb.WriteString("\n        public struct Vjp: @unchecked Sendable {\n")
			sb.WriteString("            internal let device: MTLDevice\n            internal let commandQueue: MTLCommandQueue\n            internal let pipelines: [MTLComputePipelineState]\n            internal let offTableBuf: MTLBuffer\n")
			if err := g.emitStandardPlanMethods(sb, customVJP.kd.Selector, customVJP.kd.Params, customVJP.kd.ReturnType, customVJP.km, psoIdxByName, "            "); err != nil {
				return err
			}
			sb.WriteString("        }\n")
		} else if err := g.emitGradVjpStruct(sb, kd, fwdKD, sp, primalKM, fwdKM, bwdKM, "        "); err != nil {
			return err
		}
	}

	sb.WriteString("    }\n")
	return nil
}

func (g *swiftGenCtx) buildSwiftMethodParams(
	kernName string,
	params []ast.KernelParam,
	unboundDims []string,
) (sigParams []string, forwardCallArgs []string, err error) {
	seenLabels := map[string]bool{}
	for _, p := range params {
		if p.Type.Kind == ast.TypeBuiltin && p.Type.Name == "ZeroCot" {
			continue
		}
		seenLabels[p.Name] = true
	}
	for _, dp := range unboundDims {
		pName := strings.ToLower(dp[:1]) + dp[1:]
		if pName == dp {
			pName = "dim" + dp
		}
		if seenLabels[pName] {
			return nil, nil, fmt.Errorf("kernel %q unbound dimension parameter %q collides with parameter %q under -target swift", kernName, dp, pName)
		}
		seenLabels[pName] = true
		sigParams = append(sigParams, swiftParamDecl(pName, "_dim_"+sanitizeABIIdent(dp), "Int"))
		forwardCallArgs = append(forwardCallArgs, fmt.Sprintf("%s: _dim_%s", swiftIdent(pName), sanitizeABIIdent(dp)))
	}
	for _, p := range params {
		if p.Type.Kind == ast.TypeBuiltin && p.Type.Name == "ZeroCot" {
			continue
		}
		apiTy := g.swiftAPIType(p.Type)
		intVar := "_p_" + sanitizeABIIdent(p.Name)
		sigParams = append(sigParams, swiftParamDecl(p.Name, intVar, apiTy))
		forwardCallArgs = append(forwardCallArgs, fmt.Sprintf("%s: %s", swiftIdent(p.Name), intVar))
	}
	return sigParams, forwardCallArgs, nil
}

func (g *swiftGenCtx) emitStandardPlanMethods(
	sb *strings.Builder,
	kernName string,
	params []ast.KernelParam,
	retType ast.TypeExpr,
	km *swiftKernelMetalPlan,
	psoIdxByName map[string]int,
	indent string,
) error {
	plan := km.Plan
	unboundDims, bindLines, inBufVars, rawHostWrites, err := g.buildInputLeafBindings(
		params, plan.DimParams, plan.Inputs,
		func(_ int, p ast.KernelParam) string { return "_p_" + sanitizeABIIdent(p.Name) },
	)
	if err != nil {
		return err
	}
	hostWrites := patchHostStoreOffsets(rawHostWrites, km)
	sigParams, fwdArgs, err := g.buildSwiftMethodParams(kernName, params, unboundDims)
	if err != nil {
		return err
	}
	retAPI := g.swiftAPIType(retType)

	// `PendingResult`:
	fmt.Fprintf(sb, "\n%spublic struct PendingResult: @unchecked Sendable {\n", indent)
	fmt.Fprintf(sb, "%s    public let faultBuffer: MTLBuffer\n", indent)
	fmt.Fprintf(sb, "%s    public let outputBuffers: [MTLBuffer]\n", indent)
	fmt.Fprintf(sb, "%s    internal let resolveBlock: () throws -> %s\n", indent, retAPI)
	fmt.Fprintf(sb, "%s    public func resolve() throws -> %s { try resolveBlock() }\n", indent, retAPI)
	fmt.Fprintf(sb, "%s}\n", indent)

	g.emitSharedStageEncodeHelper(sb, km, psoIdxByName, indent)

	// `encode(into _commandBuffer: MTLCommandBuffer, ...)`:
	encSig := append([]string{"into _commandBuffer: MTLCommandBuffer"}, sigParams...)
	if km.HasHostSync {
		fmt.Fprintf(sb, "\n%s/// - Important: Contains host-synchronized solver stages (`luSolve`/`pcg`/`bicgstab`/`converge`) that execute synchronously on `self.commandQueue` during `encode(...)`; any GPU work producing input buffers must already be committed and completed before calling `encode(into:)`.\n", indent)
	}
	fmt.Fprintf(sb, "\n%spublic func encode(%s) throws -> PendingResult {\n", indent, strings.Join(encSig, ", "))
	bodyInd := indent + "    "
	for _, ln := range bindLines {
		fmt.Fprintf(sb, "%s%s\n", bodyInd, ln)
	}
	fmt.Fprintf(sb, "%slet _hostBuf = try _lamAllocBuffer(device: self.device, byteCount: %d)\n", bodyInd, km.HostStructBytes)
	fmt.Fprintf(sb, "%slet _faultBuf = try _lamAllocBuffer(device: self.device, byteCount: 4)\n", bodyInd)
	emitSwiftDimValidation(sb, plan, km, bodyInd)
	for _, hw := range hostWrites {
		fmt.Fprintf(sb, "%s%s\n", bodyInd, hw)
	}
	outBufVars := map[string]string{}
	var outBufExprList []string
	for oi, out := range plan.Outputs {
		if out.IsBuf {
			eSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
			cntE := swiftDimExpr(out.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
			bv := fmt.Sprintf("_outBuf_%d", oi)
			outBufVars[out.Name] = bv
			outBufExprList = append(outBufExprList, bv)
			fmt.Fprintf(sb, "%slet %s = try _lamAllocBuffer(device: self.device, byteCount: Swift.max(1, (%s)) * %d)\n",
				bodyInd, bv, cntE, eSz)
		}
	}
	emitSharedStageEncodeCall(sb, km, func(bid string) string {
		return inBufVars[bid]
	}, func(dp string) string {
		return "_dim_" + sanitizeABIIdent(dp) + "_i32"
	}, "_commandBuffer", bodyInd)

	outIdx := 0
	unpackExpr, err := g.buildOutputUnpackExpr(retType, km, &outIdx, func(dp string) string {
		return "_dim_" + sanitizeABIIdent(dp)
	})
	if err != nil {
		return err
	}
	fmt.Fprintf(sb, "%sreturn PendingResult(faultBuffer: _faultBuf, outputBuffers: [%s]) {\n", bodyInd, strings.Join(outBufExprList, ", "))
	fmt.Fprintf(sb, "%s    try _lamCheckFault(_faultBuf, commandBuffer: _commandBuffer)\n", bodyInd)
	fmt.Fprintf(sb, "%s    return %s\n", bodyInd, unpackExpr)
	fmt.Fprintf(sb, "%s}\n", bodyInd)
	fmt.Fprintf(sb, "%s}\n", indent)

	// `encodeBuffers(into _commandBuffer: MTLCommandBuffer, ...)` low-level zero-copy `MTLBuffer` overload returning `PendingResult`:
	leafTypes := g.flattenParamLeafTypes(params)
	usedLowLabels := map[string]bool{}
	var lowParams []string
	lowParams = append(lowParams, "into _commandBuffer: MTLCommandBuffer")
	for _, dp := range plan.DimParams {
		lbl := uniqueSwiftLabel("dim"+dp, usedLowLabels)
		lowParams = append(lowParams, swiftParamDecl(lbl, "_dim_"+sanitizeABIIdent(dp), "Int"))
	}
	for ii, in := range plan.Inputs {
		lbl := uniqueSwiftLabel(strings.TrimPrefix(in.Name, "in_"), usedLowLabels)
		if in.IsBuf {
			lowParams = append(lowParams, swiftParamDecl(lbl, fmt.Sprintf("_rawIn_%d", ii), "MTLBuffer"))
		} else if ii < len(leafTypes) {
			apiTy := g.swiftAPIType(leafTypes[ii])
			lowParams = append(lowParams, swiftParamDecl(lbl, fmt.Sprintf("_rawIn_%d", ii), apiTy))
		} else {
			abiTy := g.swiftABITypeForShape(in.HostShape)
			lowParams = append(lowParams, swiftParamDecl(lbl, fmt.Sprintf("_rawIn_%d", ii), abiTy))
		}
	}
	var rawOutList []string
	for oi, out := range plan.Outputs {
		if out.IsBuf {
			lbl := uniqueSwiftLabel(out.Name, usedLowLabels)
			vName := fmt.Sprintf("_rawOut_%d", oi)
			lowParams = append(lowParams, swiftParamDecl(lbl, vName, "MTLBuffer"))
			rawOutList = append(rawOutList, vName)
		}
	}
	if km.HasHostSync {
		fmt.Fprintf(sb, "\n%s/// - Important: Contains host-synchronized solver stages (`luSolve`/`pcg`/`bicgstab`/`converge`) that execute synchronously on `self.commandQueue` during `encodeBuffers(...)`; any GPU work producing input buffers must already be committed and completed before calling `encodeBuffers(into:)`.\n", indent)
	}
	fmt.Fprintf(sb, "\n%spublic func encodeBuffers(%s) throws -> PendingResult {\n", indent, strings.Join(lowParams, ", "))
	fmt.Fprintf(sb, "%slet _hostBuf = try _lamAllocBuffer(device: self.device, byteCount: %d)\n", bodyInd, km.HostStructBytes)
	fmt.Fprintf(sb, "%slet _faultBuf = try _lamAllocBuffer(device: self.device, byteCount: 4)\n", bodyInd)
	emitSwiftDimValidation(sb, plan, km, bodyInd)
	rawBufLookup := map[string]string{}
	for ii, in := range plan.Inputs {
		if in.IsBuf {
			eSz, _ := LayElemLayout(in.ElemShape, TargetMetal)
			cntE := swiftDimExpr(in.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
			fmt.Fprintf(sb, "%stry _lamCheckBufferBytes(_rawIn_%d, elementCount: %s, elementStride: %d)\n", bodyInd, ii, cntE, eSz)
			rawBufLookup[in.Name] = fmt.Sprintf("_rawIn_%d", ii)
		} else if km.ValBytes[in.Name] > 0 {
			valExpr := fmt.Sprintf("_rawIn_%d", ii)
			if ii < len(leafTypes) {
				valExpr = g.emitPackAPIToABIExpr(leafTypes[ii], in.HostShape, valExpr)
			}
			fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: %s)\n", bodyInd, km.ValOffsets[in.Name], valExpr)
		}
	}
	for oi, out := range plan.Outputs {
		if out.IsBuf {
			eSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
			cntE := swiftDimExpr(out.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
			fmt.Fprintf(sb, "%stry _lamCheckBufferBytes(_rawOut_%d, elementCount: %s, elementStride: %d)\n", bodyInd, oi, cntE, eSz)
			fmt.Fprintf(sb, "%slet _outBuf_%d = _rawOut_%d\n", bodyInd, oi, oi)
		}
	}
	emitSharedStageEncodeCall(sb, km, func(bid string) string {
		return rawBufLookup[bid]
	}, func(dp string) string {
		return "_dim_" + sanitizeABIIdent(dp) + "_i32"
	}, "_commandBuffer", bodyInd)
	fmt.Fprintf(sb, "%sreturn PendingResult(faultBuffer: _faultBuf, outputBuffers: [%s]) {\n", bodyInd, strings.Join(rawOutList, ", "))
	fmt.Fprintf(sb, "%s    try _lamCheckFault(_faultBuf, commandBuffer: _commandBuffer)\n", bodyInd)
	fmt.Fprintf(sb, "%s    return %s\n", bodyInd, unpackExpr)
	fmt.Fprintf(sb, "%s}\n", bodyInd)
	fmt.Fprintf(sb, "%s}\n", indent)

	// `callAsFunction(...)`:
	fmt.Fprintf(sb, "\n%spublic func callAsFunction(%s) throws -> %s {\n", indent, strings.Join(sigParams, ", "), retAPI)
	fmt.Fprintf(sb, "%sguard let _cb = self.commandQueue.makeCommandBuffer() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeCommandBuffer\") }\n", bodyInd)
	encCallArgs := append([]string{"into: _cb"}, fwdArgs...)
	fmt.Fprintf(sb, "%slet _pending = try self.encode(%s)\n", bodyInd, strings.Join(encCallArgs, ", "))
	fmt.Fprintf(sb, "%s_cb.commit()\n%s_cb.waitUntilCompleted()\n", bodyInd, bodyInd)
	fmt.Fprintf(sb, "%sreturn try _pending.resolve()\n", bodyInd)
	fmt.Fprintf(sb, "%s}\n", indent)
	return nil
}

func (g *swiftGenCtx) emitGradFwdStruct(
	sb *strings.Builder,
	primalKD, fwdKD ast.KernelDecl,
	primalKM, fwdKM *swiftKernelMetalPlan,
	psoIdxByName map[string]int,
	indent string,
) error {
	plan := fwdKM.Plan
	unboundDims, bindLines, inBufVars, rawHostWrites, err := g.buildInputLeafBindings(
		primalKD.Params, plan.DimParams, plan.Inputs,
		func(_ int, p ast.KernelParam) string { return "_p_" + sanitizeABIIdent(p.Name) },
	)
	if err != nil {
		return err
	}
	hostWrites := patchHostStoreOffsets(rawHostWrites, fwdKM)
	sigParams, fwdArgs, err := g.buildSwiftMethodParams(primalKD.Selector+".fwd", primalKD.Params, unboundDims)
	if err != nil {
		return err
	}
	primalRetAPI := g.swiftAPIType(primalKD.ReturnType)

	// Determine primal output leaf boundary (`0 .. primalOutCount-1` = primal outputs; `primalOutCount ..` = tape outputs):
	var primalUnpack string
	var tapeLeafParts []string
	primalOutCount := 0
	if g.typeHasRuntimeBuf(fwdKD.ReturnType) {
		var uErr error
		primalUnpack, uErr = g.buildOutputUnpackExpr(primalKD.ReturnType, fwdKM, &primalOutCount, func(dp string) string {
			return "_dim_" + sanitizeABIIdent(dp)
		})
		if uErr != nil {
			return uErr
		}
		for oi := primalOutCount; oi < len(plan.Outputs); oi++ {
			out := plan.Outputs[oi]
			if out.IsBuf {
				eSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
				cntE := swiftDimExpr(out.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
				tapeLeafParts = append(tapeLeafParts, fmt.Sprintf("_LamTapeLeaf(buffer: _outBuf_%d, offset: 0, byteCount: Swift.max(0, (%s)) * %d)", oi, cntE, eSz))
			} else {
				hv := fwdKM.OutHostByIndex[oi]
				off := fwdKM.ValOffsets[hv]
				sz := fwdKM.ValBytes[hv]
				tapeLeafParts = append(tapeLeafParts, fmt.Sprintf("_LamTapeLeaf(buffer: _hostBuf, offset: %d, byteCount: %d)", off, sz))
			}
		}
	} else {
		if len(plan.Outputs) != 1 || plan.Outputs[0].IsBuf || plan.Outputs[0].HostShape.Kind != KindPair {
			return fmt.Errorf("internal error: expected packed scalar (primal, tape) output for %s, got %d outputs", fwdKD.Selector, len(plan.Outputs))
		}
		pairABI := plan.Outputs[0]
		hv := fwdKM.OutHostByIndex[0]
		pairOff := fwdKM.ValOffsets[hv]
		lSh := DefaultConcreteShape(*pairABI.HostShape.Left)
		rSh := DefaultConcreteShape(*pairABI.HostShape.Right)
		lSz, _ := LayElemLayout(lSh, TargetMetal)
		rSz, rAl := LayElemLayout(rSh, TargetMetal)
		if lSz == 0 {
			if primalKD.ReturnType.Kind == ast.TypeNamed {
				primalUnpack = g.swiftAPIType(primalKD.ReturnType) + "()"
			} else {
				primalUnpack = "()"
			}
		} else {
			abiTy := g.swiftABITypeForShape(lSh)
			rawRead := fmt.Sprintf("_lamLoadHost(_hostBuf, offset: %d, as: %s.self)", pairOff, abiTy)
			primalUnpack = g.emitUnpackABIToAPIExpr(primalKD.ReturnType, lSh, rawRead)
		}
		tapeOff := pairOff
		if rSz > 0 {
			tapeOff = pairOff + alignUpInt(lSz, rAl)
		}
		if rSh.Kind != KindZeroCot {
			tapeLeafParts = append(tapeLeafParts, fmt.Sprintf("_LamTapeLeaf(buffer: _hostBuf, offset: %d, byteCount: %d)", tapeOff, rSz))
		}
	}
	_ = primalKM

	var dimDictParts []string
	for _, dp := range plan.DimParams {
		dimDictParts = append(dimDictParts, fmt.Sprintf("%q: _dim_%s", dp, sanitizeABIIdent(dp)))
	}
	dimDictExpr := "[:]"
	if len(dimDictParts) > 0 {
		dimDictExpr = "[" + strings.Join(dimDictParts, ", ") + "]"
	}

	fmt.Fprintf(sb, "\n%spublic struct Fwd: @unchecked Sendable {\n", indent)
	sub := indent + "    "
	fmt.Fprintf(sb, "%sinternal let device: MTLDevice\n%sinternal let commandQueue: MTLCommandQueue\n%sinternal let pipelines: [MTLComputePipelineState]\n%sinternal let offTableBuf: MTLBuffer\n", sub, sub, sub, sub)

	fmt.Fprintf(sb, "\n%spublic struct PendingResult: @unchecked Sendable {\n", sub)
	fmt.Fprintf(sb, "%s    public let tape: Tape\n", sub)
	fmt.Fprintf(sb, "%s    public let faultBuffer: MTLBuffer\n", sub)
	fmt.Fprintf(sb, "%s    public let outputBuffers: [MTLBuffer]\n", sub)
	fmt.Fprintf(sb, "%s    internal let resolveBlock: () throws -> (%s, Tape)\n", sub, primalRetAPI)
	fmt.Fprintf(sb, "%s    public func resolve() throws -> (%s, Tape) { try resolveBlock() }\n", sub, primalRetAPI)
	fmt.Fprintf(sb, "%s}\n", sub)

	g.emitSharedStageEncodeHelper(sb, fwdKM, psoIdxByName, sub)

	encSig := append([]string{"into _commandBuffer: MTLCommandBuffer"}, sigParams...)
	if fwdKM.HasHostSync {
		fmt.Fprintf(sb, "\n%s/// - Important: Contains host-synchronized solver stages that execute synchronously on `self.commandQueue` during `encode(...)`; input buffers must already be committed and completed.\n", sub)
	}
	fmt.Fprintf(sb, "\n%spublic func encode(%s) throws -> PendingResult {\n", sub, strings.Join(encSig, ", "))
	bInd := sub + "    "
	for _, ln := range bindLines {
		fmt.Fprintf(sb, "%s%s\n", bInd, ln)
	}
	fmt.Fprintf(sb, "%slet _hostBuf = try _lamAllocBuffer(device: self.device, byteCount: %d)\n", bInd, fwdKM.HostStructBytes)
	fmt.Fprintf(sb, "%slet _faultBuf = try _lamAllocBuffer(device: self.device, byteCount: 4)\n", bInd)
	emitSwiftDimValidation(sb, plan, fwdKM, bInd)
	for _, hw := range hostWrites {
		fmt.Fprintf(sb, "%s%s\n", bInd, hw)
	}
	var primalOutBufVars []string
	for oi, out := range plan.Outputs {
		if out.IsBuf {
			eSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
			cntE := swiftDimExpr(out.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
			bv := fmt.Sprintf("_outBuf_%d", oi)
			if oi < primalOutCount {
				primalOutBufVars = append(primalOutBufVars, bv)
			}
			fmt.Fprintf(sb, "%slet %s = try _lamAllocBuffer(device: self.device, byteCount: Swift.max(1, (%s)) * %d)\n",
				bInd, bv, cntE, eSz)
		}
	}
	emitSharedStageEncodeCall(sb, fwdKM, func(bid string) string {
		return inBufVars[bid]
	}, func(dp string) string {
		return "_dim_" + sanitizeABIIdent(dp) + "_i32"
	}, "_commandBuffer", bInd)

	fmt.Fprintf(sb, "%slet _tape = Tape(dims: %s, leaves: [%s], _commandBuffer: _commandBuffer, _faultBuffer: _faultBuf)\n", bInd, dimDictExpr, strings.Join(tapeLeafParts, ", "))
	fmt.Fprintf(sb, "%sreturn PendingResult(tape: _tape, faultBuffer: _faultBuf, outputBuffers: [%s]) {\n", bInd, strings.Join(primalOutBufVars, ", "))
	fmt.Fprintf(sb, "%s    try _lamCheckFault(_faultBuf, commandBuffer: _commandBuffer)\n", bInd)
	fmt.Fprintf(sb, "%s    return (%s, _tape)\n", bInd, primalUnpack)
	fmt.Fprintf(sb, "%s}\n", bInd)
	fmt.Fprintf(sb, "%s}\n", sub)

	// `Fwd.encodeBuffers(into _commandBuffer: MTLCommandBuffer, ...)`:
	leafTypes := g.flattenParamLeafTypes(primalKD.Params)
	usedLow := map[string]bool{}
	var lowParams []string
	lowParams = append(lowParams, "into _commandBuffer: MTLCommandBuffer")
	for _, dp := range plan.DimParams {
		lbl := uniqueSwiftLabel("dim"+dp, usedLow)
		lowParams = append(lowParams, swiftParamDecl(lbl, "_dim_"+sanitizeABIIdent(dp), "Int"))
	}
	for ii, in := range plan.Inputs {
		lbl := uniqueSwiftLabel(strings.TrimPrefix(in.Name, "in_"), usedLow)
		if in.IsBuf {
			lowParams = append(lowParams, swiftParamDecl(lbl, fmt.Sprintf("_rawIn_%d", ii), "MTLBuffer"))
		} else if ii < len(leafTypes) {
			apiTy := g.swiftAPIType(leafTypes[ii])
			lowParams = append(lowParams, swiftParamDecl(lbl, fmt.Sprintf("_rawIn_%d", ii), apiTy))
		} else {
			abiTy := g.swiftABITypeForShape(in.HostShape)
			lowParams = append(lowParams, swiftParamDecl(lbl, fmt.Sprintf("_rawIn_%d", ii), abiTy))
		}
	}
	var rawPrimalOutVars []string
	for oi := 0; oi < primalOutCount; oi++ {
		out := plan.Outputs[oi]
		if out.IsBuf {
			lbl := uniqueSwiftLabel(out.Name, usedLow)
			vn := fmt.Sprintf("_rawOut_%d", oi)
			lowParams = append(lowParams, swiftParamDecl(lbl, vn, "MTLBuffer"))
			rawPrimalOutVars = append(rawPrimalOutVars, vn)
		}
	}
	if fwdKM.HasHostSync {
		fmt.Fprintf(sb, "\n%s/// - Important: Contains host-synchronized solver stages that execute synchronously on `self.commandQueue` during `encodeBuffers(...)`; input buffers must already be committed and completed.\n", sub)
	}
	fmt.Fprintf(sb, "\n%spublic func encodeBuffers(%s) throws -> PendingResult {\n", sub, strings.Join(lowParams, ", "))
	fmt.Fprintf(sb, "%slet _hostBuf = try _lamAllocBuffer(device: self.device, byteCount: %d)\n", bInd, fwdKM.HostStructBytes)
	fmt.Fprintf(sb, "%slet _faultBuf = try _lamAllocBuffer(device: self.device, byteCount: 4)\n", bInd)
	emitSwiftDimValidation(sb, plan, fwdKM, bInd)
	rawBufLookup := map[string]string{}
	for ii, in := range plan.Inputs {
		if in.IsBuf {
			eSz, _ := LayElemLayout(in.ElemShape, TargetMetal)
			cntE := swiftDimExpr(in.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
			fmt.Fprintf(sb, "%stry _lamCheckBufferBytes(_rawIn_%d, elementCount: %s, elementStride: %d)\n", bInd, ii, cntE, eSz)
			rawBufLookup[in.Name] = fmt.Sprintf("_rawIn_%d", ii)
		} else if fwdKM.ValBytes[in.Name] > 0 {
			valExpr := fmt.Sprintf("_rawIn_%d", ii)
			if ii < len(leafTypes) {
				valExpr = g.emitPackAPIToABIExpr(leafTypes[ii], in.HostShape, valExpr)
			}
			fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: %s)\n", bInd, fwdKM.ValOffsets[in.Name], valExpr)
		}
	}
	for oi, out := range plan.Outputs {
		if out.IsBuf {
			eSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
			cntE := swiftDimExpr(out.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
			if oi < primalOutCount {
				fmt.Fprintf(sb, "%stry _lamCheckBufferBytes(_rawOut_%d, elementCount: %s, elementStride: %d)\n", bInd, oi, cntE, eSz)
				fmt.Fprintf(sb, "%slet _outBuf_%d = _rawOut_%d\n", bInd, oi, oi)
			} else {
				fmt.Fprintf(sb, "%slet _outBuf_%d = try _lamAllocBuffer(device: self.device, byteCount: Swift.max(1, (%s)) * %d)\n", bInd, oi, cntE, eSz)
			}
		}
	}
	emitSharedStageEncodeCall(sb, fwdKM, func(bid string) string {
		return rawBufLookup[bid]
	}, func(dp string) string {
		return "_dim_" + sanitizeABIIdent(dp) + "_i32"
	}, "_commandBuffer", bInd)
	fmt.Fprintf(sb, "%slet _tape = Tape(dims: %s, leaves: [%s], _commandBuffer: _commandBuffer, _faultBuffer: _faultBuf)\n", bInd, dimDictExpr, strings.Join(tapeLeafParts, ", "))
	fmt.Fprintf(sb, "%sreturn PendingResult(tape: _tape, faultBuffer: _faultBuf, outputBuffers: [%s]) {\n", bInd, strings.Join(rawPrimalOutVars, ", "))
	fmt.Fprintf(sb, "%s    try _lamCheckFault(_faultBuf, commandBuffer: _commandBuffer)\n", bInd)
	fmt.Fprintf(sb, "%s    return (%s, _tape)\n", bInd, primalUnpack)
	fmt.Fprintf(sb, "%s}\n", bInd)
	fmt.Fprintf(sb, "%s}\n", sub)

	fmt.Fprintf(sb, "\n%spublic func callAsFunction(%s) throws -> (%s, Tape) {\n", sub, strings.Join(sigParams, ", "), primalRetAPI)
	fmt.Fprintf(sb, "%sguard let _cb = self.commandQueue.makeCommandBuffer() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeCommandBuffer\") }\n", bInd)
	encCallArgs := append([]string{"into: _cb"}, fwdArgs...)
	fmt.Fprintf(sb, "%slet _pending = try self.encode(%s)\n", bInd, strings.Join(encCallArgs, ", "))
	fmt.Fprintf(sb, "%s_cb.commit()\n%s_cb.waitUntilCompleted()\n", bInd, bInd)
	fmt.Fprintf(sb, "%sreturn try _pending.resolve()\n", bInd)
	fmt.Fprintf(sb, "%s}\n", sub)
	fmt.Fprintf(sb, "%s}\n", indent)
	return nil
}

func (g *swiftGenCtx) emitGradBwdStruct(
	sb *strings.Builder,
	sp ast.ScalaGradSpec,
	bwdKD ast.KernelDecl,
	bwdKM *swiftKernelMetalPlan,
	fwdHasHostSync bool,
	psoIdxByName map[string]int,
	indent string,
) error {
	_ = bwdKD
	plan := bwdKM.Plan
	dOutAPI := g.swiftAPIType(sp.OutCotType)

	dOutSingleParams := []ast.KernelParam{{Name: "dOut", Type: sp.OutCotType}}
	numDOutLeaves, err := g.countNonZeroABILeaves(sp.OutCotType)
	if err != nil {
		return err
	}
	numTapeLeaves := len(plan.Inputs) - numDOutLeaves
	if numTapeLeaves < 0 {
		return fmt.Errorf("internal error: bwd ABI inputs (%d) < dOut leaves (%d)", len(plan.Inputs), numDOutLeaves)
	}
	dOutABIInputs := plan.Inputs[numTapeLeaves:]

	_, dOutBindLines, dOutBufVars, dOutRawHostWrites, err := g.buildInputLeafBindings(
		dOutSingleParams, nil, dOutABIInputs,
		func(_ int, _ ast.KernelParam) string { return "_dOut" },
	)
	if err != nil {
		return err
	}
	dOutHostWrites := make([]string, len(dOutRawHostWrites))
	for i, ln := range dOutRawHostWrites {
		patched := ln
		for j, in := range dOutABIInputs {
			if !in.IsBuf {
				needle := fmt.Sprintf("offset: %d,", -(j + 1))
				if strings.Contains(patched, needle) {
					patched = strings.Replace(patched, needle, fmt.Sprintf("offset: %d,", bwdKM.ValOffsets[in.Name]), 1)
					break
				}
			}
		}
		dOutHostWrites[i] = patched
	}

	outIdx := 0
	gradRetTy := ast.TypeExpr{Kind: ast.TypeNamed, Name: sp.GradShapeName}
	if len(sp.DimParams) > 0 {
		targs := make([]ast.DimSpec, len(sp.DimParams))
		for i, dp := range sp.DimParams {
			targs[i] = ast.DimSpec{Atoms: []string{dp}}
		}
		gradRetTy.TypeArgs = targs
	}
	gradUnpack, err := g.buildOutputUnpackExpr(gradRetTy, bwdKM, &outIdx, func(dp string) string {
		return "_dim_" + sanitizeABIIdent(dp)
	})
	if err != nil {
		return err
	}

	var hostTapeCopies []int
	for ti := 0; ti < numTapeLeaves; ti++ {
		in := plan.Inputs[ti]
		if !in.IsBuf && bwdKM.ValBytes[in.Name] > 0 {
			hostTapeCopies = append(hostTapeCopies, ti)
		}
	}

	fmt.Fprintf(sb, "\n%spublic struct Bwd: @unchecked Sendable {\n", indent)
	sub := indent + "    "
	fmt.Fprintf(sb, "%sinternal let device: MTLDevice\n%sinternal let commandQueue: MTLCommandQueue\n%sinternal let pipelines: [MTLComputePipelineState]\n%sinternal let offTableBuf: MTLBuffer\n", sub, sub, sub, sub)

	fmt.Fprintf(sb, "\n%spublic struct PendingResult: @unchecked Sendable {\n", sub)
	fmt.Fprintf(sb, "%s    public let faultBuffer: MTLBuffer\n", sub)
	fmt.Fprintf(sb, "%s    public let outputBuffers: [MTLBuffer]\n", sub)
	fmt.Fprintf(sb, "%s    internal let resolveBlock: () throws -> Grad\n", sub)
	fmt.Fprintf(sb, "%s    public func resolve() throws -> Grad { try resolveBlock() }\n", sub)
	fmt.Fprintf(sb, "%s}\n", sub)

	g.emitSharedStageEncodeHelper(sb, bwdKM, psoIdxByName, sub)

	if bwdKM.HasHostSync {
		fmt.Fprintf(sb, "\n%s/// - Important: Contains host-synchronized solver stages that execute synchronously on `self.commandQueue` during `encode(...)`; the forward `tape` and `dOut` buffers must already be committed and completed.\n", sub)
	}
	fmt.Fprintf(sb, "\n%spublic func encode(into _commandBuffer: MTLCommandBuffer, _ _tape: Tape, dOut _dOut: %s) throws -> PendingResult {\n", sub, dOutAPI)
	bInd := sub + "    "
	if bwdKM.HasHostSync && !fwdHasHostSync {
		fmt.Fprintf(sb, "%stry _lamCheckFault(_tape._faultBuffer, commandBuffer: _tape._commandBuffer)\n", bInd)
	} else {
		fmt.Fprintf(sb, "%sif _commandBuffer !== _tape._commandBuffer {\n%s    try _lamCheckFault(_tape._faultBuffer, commandBuffer: _tape._commandBuffer)\n%s}\n", bInd, bInd, bInd)
	}
	fmt.Fprintf(sb, "%sif _tape.leaves.count != %d { throw LaminateFault.oob }\n", bInd, numTapeLeaves)
	for _, dp := range plan.DimParams {
		dv := "_dim_" + sanitizeABIIdent(dp)
		fmt.Fprintf(sb, "%sguard let %s = _tape.dims[%q] else { throw LaminateFault.oob }\n", bInd, dv, dp)
	}
	for _, ln := range dOutBindLines {
		rebound := false
		for _, dp := range plan.DimParams {
			prefix := "let _dim_" + sanitizeABIIdent(dp) + ": Int = "
			if strings.HasPrefix(ln, prefix) {
				rhs := strings.TrimPrefix(ln, prefix)
				fmt.Fprintf(sb, "%sif (%s) != _dim_%s { throw LaminateFault.oob }\n", bInd, rhs, sanitizeABIIdent(dp))
				rebound = true
				break
			}
		}
		if !rebound {
			fmt.Fprintf(sb, "%s%s\n", bInd, ln)
		}
	}

	fmt.Fprintf(sb, "%slet _hostBuf = try _lamAllocBuffer(device: self.device, byteCount: %d)\n", bInd, bwdKM.HostStructBytes)
	fmt.Fprintf(sb, "%slet _faultBuf = try _lamAllocBuffer(device: self.device, byteCount: 4)\n", bInd)
	emitSwiftDimValidation(sb, plan, bwdKM, bInd)
	for _, hw := range dOutHostWrites {
		fmt.Fprintf(sb, "%s%s\n", bInd, hw)
	}

	inBufVars := map[string]string{}
	for k, v := range dOutBufVars {
		inBufVars[k] = v
	}
	for ti := 0; ti < numTapeLeaves; ti++ {
		in := plan.Inputs[ti]
		if in.IsBuf {
			inBufVars[in.Name] = fmt.Sprintf("_tape.leaves[%d].buffer", ti)
		}
	}
	if len(hostTapeCopies) > 0 {
		if bwdKM.HasHostSync {
			for _, ti := range hostTapeCopies {
				in := plan.Inputs[ti]
				dstOff := bwdKM.ValOffsets[in.Name]
				sz := bwdKM.ValBytes[in.Name]
				fmt.Fprintf(sb, "%s_hostBuf.contents().advanced(by: %d).copyMemory(from: _tape.leaves[%d].buffer.contents().advanced(by: _tape.leaves[%d].offset), byteCount: %d)\n",
					bInd, dstOff, ti, ti, sz)
			}
		} else {
			fmt.Fprintf(sb, "%sguard let _blit = _commandBuffer.makeBlitCommandEncoder() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeBlitCommandEncoder\") }\n", bInd)
			for _, ti := range hostTapeCopies {
				in := plan.Inputs[ti]
				dstOff := bwdKM.ValOffsets[in.Name]
				sz := bwdKM.ValBytes[in.Name]
				fmt.Fprintf(sb, "%s_blit.copy(from: _tape.leaves[%d].buffer, sourceOffset: _tape.leaves[%d].offset, to: _hostBuf, destinationOffset: %d, size: %d)\n",
					bInd, ti, ti, dstOff, sz)
			}
			fmt.Fprintf(sb, "%s_blit.endEncoding()\n", bInd)
		}
	}

	var bwdOutBufList []string
	for oi, out := range plan.Outputs {
		if out.IsBuf {
			eSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
			cntE := swiftDimExpr(out.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
			bv := fmt.Sprintf("_outBuf_%d", oi)
			bwdOutBufList = append(bwdOutBufList, bv)
			fmt.Fprintf(sb, "%slet %s = try _lamAllocBuffer(device: self.device, byteCount: Swift.max(1, (%s)) * %d)\n",
				bInd, bv, cntE, eSz)
		}
	}
	emitSharedStageEncodeCall(sb, bwdKM, func(bid string) string {
		return inBufVars[bid]
	}, func(dp string) string {
		return "_dim_" + sanitizeABIIdent(dp) + "_i32"
	}, "_commandBuffer", bInd)

	fmt.Fprintf(sb, "%sreturn PendingResult(faultBuffer: _faultBuf, outputBuffers: [%s]) {\n", bInd, strings.Join(bwdOutBufList, ", "))
	fmt.Fprintf(sb, "%s    if _commandBuffer === _tape._commandBuffer {\n%s        try _lamCheckFault(_tape._faultBuffer, commandBuffer: _tape._commandBuffer)\n%s    }\n", bInd, bInd, bInd)
	fmt.Fprintf(sb, "%s    try _lamCheckFault(_faultBuf, commandBuffer: _commandBuffer)\n", bInd)
	fmt.Fprintf(sb, "%s    return %s\n", bInd, gradUnpack)
	fmt.Fprintf(sb, "%s}\n", bInd)
	fmt.Fprintf(sb, "%s}\n", sub)

	// `Bwd.encodeBuffers(into _commandBuffer: MTLCommandBuffer, _ _tape: Tape, ...)`:
	dOutLeafTypes := g.flattenParamLeafTypes(dOutSingleParams)
	usedLow := map[string]bool{}
	var lowParams []string
	lowParams = append(lowParams, "into _commandBuffer: MTLCommandBuffer", "_ _tape: Tape")
	for di, in := range dOutABIInputs {
		baseLbl := "dOut"
		if len(dOutABIInputs) > 1 {
			baseLbl = fmt.Sprintf("dOut_%d", di)
		}
		lbl := uniqueSwiftLabel(baseLbl, usedLow)
		vn := fmt.Sprintf("_rawDOut_%d", di)
		if in.IsBuf {
			lowParams = append(lowParams, swiftParamDecl(lbl, vn, "MTLBuffer"))
		} else if di < len(dOutLeafTypes) {
			lowParams = append(lowParams, swiftParamDecl(lbl, vn, g.swiftAPIType(dOutLeafTypes[di])))
		} else {
			lowParams = append(lowParams, swiftParamDecl(lbl, vn, g.swiftABITypeForShape(in.HostShape)))
		}
	}
	var rawGradOutVars []string
	for oi, out := range plan.Outputs {
		if out.IsBuf {
			lbl := uniqueSwiftLabel(out.Name, usedLow)
			vn := fmt.Sprintf("_rawOut_%d", oi)
			lowParams = append(lowParams, swiftParamDecl(lbl, vn, "MTLBuffer"))
			rawGradOutVars = append(rawGradOutVars, vn)
		}
	}
	if bwdKM.HasHostSync {
		fmt.Fprintf(sb, "\n%s/// - Important: Contains host-synchronized solver stages that execute synchronously on `self.commandQueue` during `encodeBuffers(...)`; the forward `tape` and `dOut` buffers must already be committed and completed.\n", sub)
	}
	fmt.Fprintf(sb, "\n%spublic func encodeBuffers(%s) throws -> PendingResult {\n", sub, strings.Join(lowParams, ", "))
	if bwdKM.HasHostSync && !fwdHasHostSync {
		fmt.Fprintf(sb, "%stry _lamCheckFault(_tape._faultBuffer, commandBuffer: _tape._commandBuffer)\n", bInd)
	} else {
		fmt.Fprintf(sb, "%sif _commandBuffer !== _tape._commandBuffer {\n%s    try _lamCheckFault(_tape._faultBuffer, commandBuffer: _tape._commandBuffer)\n%s}\n", bInd, bInd, bInd)
	}
	fmt.Fprintf(sb, "%sif _tape.leaves.count != %d { throw LaminateFault.oob }\n", bInd, numTapeLeaves)
	for _, dp := range plan.DimParams {
		dv := "_dim_" + sanitizeABIIdent(dp)
		fmt.Fprintf(sb, "%sguard let %s = _tape.dims[%q] else { throw LaminateFault.oob }\n", bInd, dv, dp)
	}
	fmt.Fprintf(sb, "%slet _hostBuf = try _lamAllocBuffer(device: self.device, byteCount: %d)\n", bInd, bwdKM.HostStructBytes)
	fmt.Fprintf(sb, "%slet _faultBuf = try _lamAllocBuffer(device: self.device, byteCount: 4)\n", bInd)
	emitSwiftDimValidation(sb, plan, bwdKM, bInd)
	rawBufLookup := map[string]string{}
	for ti := 0; ti < numTapeLeaves; ti++ {
		in := plan.Inputs[ti]
		if in.IsBuf {
			rawBufLookup[in.Name] = fmt.Sprintf("_tape.leaves[%d].buffer", ti)
		}
	}
	for di, in := range dOutABIInputs {
		if in.IsBuf {
			eSz, _ := LayElemLayout(in.ElemShape, TargetMetal)
			cntE := swiftDimExpr(in.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
			fmt.Fprintf(sb, "%stry _lamCheckBufferBytes(_rawDOut_%d, elementCount: %s, elementStride: %d)\n", bInd, di, cntE, eSz)
			rawBufLookup[in.Name] = fmt.Sprintf("_rawDOut_%d", di)
		} else if bwdKM.ValBytes[in.Name] > 0 {
			valExpr := fmt.Sprintf("_rawDOut_%d", di)
			if di < len(dOutLeafTypes) {
				valExpr = g.emitPackAPIToABIExpr(dOutLeafTypes[di], in.HostShape, valExpr)
			}
			fmt.Fprintf(sb, "%s_lamStoreHost(_hostBuf, offset: %d, value: %s)\n", bInd, bwdKM.ValOffsets[in.Name], valExpr)
		}
	}
	if len(hostTapeCopies) > 0 {
		if bwdKM.HasHostSync {
			for _, ti := range hostTapeCopies {
				in := plan.Inputs[ti]
				dstOff := bwdKM.ValOffsets[in.Name]
				sz := bwdKM.ValBytes[in.Name]
				fmt.Fprintf(sb, "%s_hostBuf.contents().advanced(by: %d).copyMemory(from: _tape.leaves[%d].buffer.contents().advanced(by: _tape.leaves[%d].offset), byteCount: %d)\n",
					bInd, dstOff, ti, ti, sz)
			}
		} else {
			fmt.Fprintf(sb, "%sguard let _blit = _commandBuffer.makeBlitCommandEncoder() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeBlitCommandEncoder\") }\n", bInd)
			for _, ti := range hostTapeCopies {
				in := plan.Inputs[ti]
				dstOff := bwdKM.ValOffsets[in.Name]
				sz := bwdKM.ValBytes[in.Name]
				fmt.Fprintf(sb, "%s_blit.copy(from: _tape.leaves[%d].buffer, sourceOffset: _tape.leaves[%d].offset, to: _hostBuf, destinationOffset: %d, size: %d)\n",
					bInd, ti, ti, dstOff, sz)
			}
			fmt.Fprintf(sb, "%s_blit.endEncoding()\n", bInd)
		}
	}
	for oi, out := range plan.Outputs {
		if out.IsBuf {
			eSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
			cntE := swiftDimExpr(out.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
			fmt.Fprintf(sb, "%stry _lamCheckBufferBytes(_rawOut_%d, elementCount: %s, elementStride: %d)\n", bInd, oi, cntE, eSz)
			fmt.Fprintf(sb, "%slet _outBuf_%d = _rawOut_%d\n", bInd, oi, oi)
		}
	}
	emitSharedStageEncodeCall(sb, bwdKM, func(bid string) string {
		return rawBufLookup[bid]
	}, func(dp string) string {
		return "_dim_" + sanitizeABIIdent(dp) + "_i32"
	}, "_commandBuffer", bInd)
	fmt.Fprintf(sb, "%sreturn PendingResult(faultBuffer: _faultBuf, outputBuffers: [%s]) {\n", bInd, strings.Join(rawGradOutVars, ", "))
	fmt.Fprintf(sb, "%s    if _commandBuffer === _tape._commandBuffer {\n%s        try _lamCheckFault(_tape._faultBuffer, commandBuffer: _tape._commandBuffer)\n%s    }\n", bInd, bInd, bInd)
	fmt.Fprintf(sb, "%s    try _lamCheckFault(_faultBuf, commandBuffer: _commandBuffer)\n", bInd)
	fmt.Fprintf(sb, "%s    return %s\n", bInd, gradUnpack)
	fmt.Fprintf(sb, "%s}\n", bInd)
	fmt.Fprintf(sb, "%s}\n", sub)

	fmt.Fprintf(sb, "\n%spublic func callAsFunction(_ _tape: Tape, dOut _dOut: %s) throws -> Grad {\n", sub, dOutAPI)
	fmt.Fprintf(sb, "%sguard let _cb = self.commandQueue.makeCommandBuffer() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeCommandBuffer\") }\n", bInd)
	fmt.Fprintf(sb, "%slet _pending = try self.encode(into: _cb, _tape, dOut: _dOut)\n", bInd)
	fmt.Fprintf(sb, "%s_cb.commit()\n%s_cb.waitUntilCompleted()\n", bInd, bInd)
	fmt.Fprintf(sb, "%sreturn try _pending.resolve()\n", bInd)
	fmt.Fprintf(sb, "%s}\n", sub)
	fmt.Fprintf(sb, "%s}\n", indent)
	return nil
}

func (g *swiftGenCtx) emitGradVjpStruct(
	sb *strings.Builder,
	primalKD, fwdKD ast.KernelDecl,
	sp ast.ScalaGradSpec,
	primalKM, fwdKM, bwdKM *swiftKernelMetalPlan,
	indent string,
) error {
	_ = primalKM
	unboundDims, _, _, _, err := g.buildInputLeafBindings(
		primalKD.Params, fwdKM.Plan.DimParams, fwdKM.Plan.Inputs,
		func(_ int, p ast.KernelParam) string { return "_p_" + sanitizeABIIdent(p.Name) },
	)
	if err != nil {
		return err
	}
	sigParams, fwdArgs, err := g.buildSwiftMethodParams(primalKD.Selector+".vjp", primalKD.Params, unboundDims)
	if err != nil {
		return err
	}
	dOutAPI := g.swiftAPIType(sp.OutCotType)
	vjpSigParams := append(append([]string(nil), sigParams...), swiftParamDecl("dOut", "_dOut", dOutAPI))

	fmt.Fprintf(sb, "\n%spublic struct Vjp: @unchecked Sendable {\n", indent)
	sub := indent + "    "
	fmt.Fprintf(sb, "%sinternal let device: MTLDevice\n%sinternal let commandQueue: MTLCommandQueue\n%sinternal let fwd: Fwd\n%sinternal let bwd: Bwd\n", sub, sub, sub, sub)

	encSig := append([]string{"into _commandBuffer: MTLCommandBuffer"}, vjpSigParams...)
	fmt.Fprintf(sb, "\n%spublic func encode(%s) throws -> Bwd.PendingResult {\n", sub, strings.Join(encSig, ", "))
	bInd := sub + "    "
	if !fwdKM.HasHostSync && bwdKM.HasHostSync {
		fmt.Fprintf(sb, "%sguard let _fwdCB = self.commandQueue.makeCommandBuffer() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeCommandBuffer\") }\n", bInd)
		fwdSyncArgs := append([]string{"into: _fwdCB"}, fwdArgs...)
		fmt.Fprintf(sb, "%slet _fwdPending = try self.fwd.encode(%s)\n", bInd, strings.Join(fwdSyncArgs, ", "))
		fmt.Fprintf(sb, "%s_fwdCB.commit()\n%s_fwdCB.waitUntilCompleted()\n", bInd, bInd)
	} else {
		fwdEncArgs := append([]string{"into: _commandBuffer"}, fwdArgs...)
		fmt.Fprintf(sb, "%slet _fwdPending = try self.fwd.encode(%s)\n", bInd, strings.Join(fwdEncArgs, ", "))
	}
	fmt.Fprintf(sb, "%sreturn try self.bwd.encode(into: _commandBuffer, _fwdPending.tape, dOut: _dOut)\n", bInd)
	fmt.Fprintf(sb, "%s}\n", sub)

	// `Vjp.encodeBuffers(into _commandBuffer: MTLCommandBuffer, ...)`:
	primalOutCount := 0
	if g.typeHasRuntimeBuf(fwdKD.ReturnType) {
		if _, err := g.buildOutputUnpackExpr(primalKD.ReturnType, fwdKM, &primalOutCount, func(dp string) string { return dp }); err != nil {
			return err
		}
	}
	primalLeafTypes := g.flattenParamLeafTypes(primalKD.Params)
	dOutSingleParams := []ast.KernelParam{{Name: "dOut", Type: sp.OutCotType}}
	dOutLeafTypes := g.flattenParamLeafTypes(dOutSingleParams)
	numDOutLeaves, err := g.countNonZeroABILeaves(sp.OutCotType)
	if err != nil {
		return err
	}
	numTapeLeaves := len(bwdKM.Plan.Inputs) - numDOutLeaves
	dOutABIInputs := bwdKM.Plan.Inputs[numTapeLeaves:]

	usedLow := map[string]bool{}
	usedFwdOnly := map[string]bool{}
	usedBwdOnly := map[string]bool{}
	var lowParams []string
	var fwdCallArgs []string
	var bwdCallArgs []string
	lowParams = append(lowParams, "into _commandBuffer: MTLCommandBuffer")
	fwdCallArgs = append(fwdCallArgs, "into: _commandBuffer")
	bwdCallArgs = append(bwdCallArgs, "into: _commandBuffer", "_fwdPending.tape")

	for _, dp := range fwdKM.Plan.DimParams {
		vjpLbl := uniqueSwiftLabel("dim"+dp, usedLow)
		fwdLbl := uniqueSwiftLabel("dim"+dp, usedFwdOnly)
		dv := "_dim_" + sanitizeABIIdent(dp)
		lowParams = append(lowParams, swiftParamDecl(vjpLbl, dv, "Int"))
		fwdCallArgs = append(fwdCallArgs, fmt.Sprintf("%s: %s", swiftIdent(fwdLbl), dv))
	}
	for ii, in := range fwdKM.Plan.Inputs {
		clean := strings.TrimPrefix(in.Name, "in_")
		vjpLbl := uniqueSwiftLabel(clean, usedLow)
		fwdLbl := uniqueSwiftLabel(clean, usedFwdOnly)
		vn := fmt.Sprintf("_rawIn_%d", ii)
		if in.IsBuf {
			lowParams = append(lowParams, swiftParamDecl(vjpLbl, vn, "MTLBuffer"))
		} else if ii < len(primalLeafTypes) {
			lowParams = append(lowParams, swiftParamDecl(vjpLbl, vn, g.swiftAPIType(primalLeafTypes[ii])))
		} else {
			lowParams = append(lowParams, swiftParamDecl(vjpLbl, vn, g.swiftABITypeForShape(in.HostShape)))
		}
		fwdCallArgs = append(fwdCallArgs, fmt.Sprintf("%s: %s", swiftIdent(fwdLbl), vn))
	}
	for oi := 0; oi < primalOutCount; oi++ {
		out := fwdKM.Plan.Outputs[oi]
		if out.IsBuf {
			fwdLbl := uniqueSwiftLabel(out.Name, usedFwdOnly)
			fwdCallArgs = append(fwdCallArgs, fmt.Sprintf("%s: _tmpPrimalOut_%d", swiftIdent(fwdLbl), oi))
		}
	}
	for di, in := range dOutABIInputs {
		baseLbl := "dOut"
		if len(dOutABIInputs) > 1 {
			baseLbl = fmt.Sprintf("dOut_%d", di)
		}
		vjpLbl := uniqueSwiftLabel(baseLbl, usedLow)
		bwdLbl := uniqueSwiftLabel(baseLbl, usedBwdOnly)
		vn := fmt.Sprintf("_rawDOut_%d", di)
		if in.IsBuf {
			lowParams = append(lowParams, swiftParamDecl(vjpLbl, vn, "MTLBuffer"))
		} else if di < len(dOutLeafTypes) {
			lowParams = append(lowParams, swiftParamDecl(vjpLbl, vn, g.swiftAPIType(dOutLeafTypes[di])))
		} else {
			lowParams = append(lowParams, swiftParamDecl(vjpLbl, vn, g.swiftABITypeForShape(in.HostShape)))
		}
		bwdCallArgs = append(bwdCallArgs, fmt.Sprintf("%s: %s", swiftIdent(bwdLbl), vn))
	}
	for oi, out := range bwdKM.Plan.Outputs {
		if out.IsBuf {
			vjpLbl := uniqueSwiftLabel(out.Name, usedLow)
			bwdLbl := uniqueSwiftLabel(out.Name, usedBwdOnly)
			vn := fmt.Sprintf("_rawGradOut_%d", oi)
			lowParams = append(lowParams, swiftParamDecl(vjpLbl, vn, "MTLBuffer"))
			bwdCallArgs = append(bwdCallArgs, fmt.Sprintf("%s: %s", swiftIdent(bwdLbl), vn))
		}
	}

	fmt.Fprintf(sb, "\n%spublic func encodeBuffers(%s) throws -> Bwd.PendingResult {\n", sub, strings.Join(lowParams, ", "))
	emitSwiftDimValidation(sb, fwdKM.Plan, nil, bInd)
	for oi := 0; oi < primalOutCount; oi++ {
		out := fwdKM.Plan.Outputs[oi]
		if out.IsBuf {
			eSz, _ := LayElemLayout(out.ElemShape, TargetMetal)
			cntE := swiftDimExpr(out.Dim, func(dp string) string { return "_dim_" + sanitizeABIIdent(dp) })
			fmt.Fprintf(sb, "%slet _tmpPrimalOut_%d = try _lamAllocBuffer(device: self.device, byteCount: Swift.max(1, (%s)) * %d)\n", bInd, oi, cntE, eSz)
		}
	}
	if !fwdKM.HasHostSync && bwdKM.HasHostSync {
		fmt.Fprintf(sb, "%sguard let _fwdCB = self.commandQueue.makeCommandBuffer() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeCommandBuffer\") }\n", bInd)
		syncFwdCallArgs := append([]string{"into: _fwdCB"}, fwdCallArgs[1:]...)
		fmt.Fprintf(sb, "%slet _fwdPending = try self.fwd.encodeBuffers(%s)\n", bInd, strings.Join(syncFwdCallArgs, ", "))
		fmt.Fprintf(sb, "%s_fwdCB.commit()\n%s_fwdCB.waitUntilCompleted()\n", bInd, bInd)
	} else {
		fmt.Fprintf(sb, "%slet _fwdPending = try self.fwd.encodeBuffers(%s)\n", bInd, strings.Join(fwdCallArgs, ", "))
	}
	fmt.Fprintf(sb, "%sreturn try self.bwd.encodeBuffers(%s)\n", bInd, strings.Join(bwdCallArgs, ", "))
	fmt.Fprintf(sb, "%s}\n", sub)

	fmt.Fprintf(sb, "\n%spublic func callAsFunction(%s) throws -> Grad {\n", sub, strings.Join(vjpSigParams, ", "))
	fmt.Fprintf(sb, "%sguard let _cb = self.commandQueue.makeCommandBuffer() else { throw LaminateRuntimeError.metalAllocationFailed(\"makeCommandBuffer\") }\n", bInd)
	vjpEncArgs := append(append([]string{"into: _cb"}, fwdArgs...), "dOut: _dOut")
	fmt.Fprintf(sb, "%slet _pending = try self.encode(%s)\n", bInd, strings.Join(vjpEncArgs, ", "))
	fmt.Fprintf(sb, "%s_cb.commit()\n%s_cb.waitUntilCompleted()\n", bInd, bInd)
	fmt.Fprintf(sb, "%sreturn try _pending.resolve()\n", bInd)
	fmt.Fprintf(sb, "%s}\n", sub)
	fmt.Fprintf(sb, "%s}\n", indent)
	return nil
}

func (g *swiftGenCtx) flattenParamLeafTypes(params []ast.KernelParam) []ast.TypeExpr {
	var out []ast.TypeExpr
	var visit func(ty ast.TypeExpr)
	visit = func(ty ast.TypeExpr) {
		switch ty.Kind {
		case ast.TypeBuiltin:
			if ty.Name == "ZeroCot" {
				return
			}
			out = append(out, ty)
		case ast.TypeArray:
			if isRuntimeLayArrayType(ty) {
				anon := 0
				if sh, err := ResolveTypeExpr(g.corpus, *ty.Elem, nil, &anon, true); err == nil && DefaultConcreteShape(sh).Kind == KindZeroCot {
					return
				}
				out = append(out, ty)
				return
			}
			anon := 0
			if sh, err := ResolveTypeExpr(g.corpus, ty, nil, &anon, true); err == nil && DefaultConcreteShape(sh).Kind == KindZeroCot {
				return
			}
			out = append(out, ty)
		case ast.TypeTuple:
			if g.typeHasRuntimeBuf(ty) {
				for _, el := range ty.Tuple {
					visit(el)
				}
				return
			}
			anon := 0
			if sh, err := ResolveTypeExpr(g.corpus, ty, nil, &anon, true); err == nil && DefaultConcreteShape(sh).Kind == KindZeroCot {
				return
			}
			out = append(out, ty)
		case ast.TypeNamed:
			if sd, ok := g.shapeMap[ty.Name]; ok && shapeDeclIsLayContainer(sd) {
				dimSub := map[string]ast.DimSpec{}
				for i, dp := range sd.DimParams {
					if i < len(ty.TypeArgs) {
						dimSub[dp] = ty.TypeArgs[i]
					}
				}
				for _, sl := range sd.Slots {
					visit(substituteDimSpecInType(sl.Type, dimSub))
				}
				return
			}
			anon := 0
			if sh, err := ResolveTypeExpr(g.corpus, ty, nil, &anon, true); err == nil && DefaultConcreteShape(sh).Kind == KindZeroCot {
				return
			}
			out = append(out, ty)
		}
	}
	for _, p := range params {
		visit(p.Type)
	}
	return out
}

func (g *swiftGenCtx) countNonZeroABILeaves(ty ast.TypeExpr) (int, error) {
	switch ty.Kind {
	case ast.TypeBuiltin:
		if ty.Name == "ZeroCot" {
			return 0, nil
		}
		return 1, nil
	case ast.TypeArray:
		if isRuntimeLayArrayType(ty) {
			anon := 0
			sh, err := ResolveTypeExpr(g.corpus, *ty.Elem, nil, &anon, true)
			if err != nil {
				return 0, err
			}
			if DefaultConcreteShape(sh).Kind == KindZeroCot {
				return 0, nil
			}
			return 1, nil
		}
		anon := 0
		sh, err := ResolveTypeExpr(g.corpus, ty, nil, &anon, true)
		if err != nil {
			return 0, err
		}
		if DefaultConcreteShape(sh).Kind == KindZeroCot {
			return 0, nil
		}
		return 1, nil
	case ast.TypeTuple:
		if g.typeHasRuntimeBuf(ty) {
			sum := 0
			for _, el := range ty.Tuple {
				c, err := g.countNonZeroABILeaves(el)
				if err != nil {
					return 0, err
				}
				sum += c
			}
			return sum, nil
		}
		anon := 0
		sh, err := ResolveTypeExpr(g.corpus, ty, nil, &anon, true)
		if err != nil {
			return 0, err
		}
		if DefaultConcreteShape(sh).Kind == KindZeroCot {
			return 0, nil
		}
		return 1, nil
	case ast.TypeNamed:
		sd, ok := g.shapeMap[ty.Name]
		if ok && shapeDeclIsLayContainer(sd) {
			dimSub := map[string]ast.DimSpec{}
			for i, dp := range sd.DimParams {
				if i < len(ty.TypeArgs) {
					dimSub[dp] = ty.TypeArgs[i]
				}
			}
			sum := 0
			for _, sl := range sd.Slots {
				c, err := g.countNonZeroABILeaves(substituteDimSpecInType(sl.Type, dimSub))
				if err != nil {
					return 0, err
				}
				sum += c
			}
			return sum, nil
		}
		anon := 0
		sh, err := ResolveTypeExpr(g.corpus, ty, nil, &anon, true)
		if err != nil {
			return 0, err
		}
		if DefaultConcreteShape(sh).Kind == KindZeroCot {
			return 0, nil
		}
		return 1, nil
	}
	return 0, fmt.Errorf("unsupported type %s", ast.FormatTypeExpr(ty))
}
