package ast

import (
	"fmt"
	"strings"
)

type parser struct {
	toks []Token
	pos  int
}

func newParser(toks []Token) *parser {
	return &parser{toks: toks, pos: 0}
}

func (p *parser) cur() Token {
	if p.pos >= len(p.toks) {
		return p.toks[len(p.toks)-1]
	}
	return p.toks[p.pos]
}

func (p *parser) peek(offset int) Token {
	idx := p.pos + offset
	if idx >= len(p.toks) {
		return p.toks[len(p.toks)-1]
	}
	return p.toks[idx]
}

func (p *parser) next() Token {
	t := p.cur()
	if p.pos < len(p.toks)-1 {
		p.pos++
	}
	return t
}

func (p *parser) errAt(t Token, format string, args ...any) error {
	return fmt.Errorf("line %d:%d: %s", t.Line, t.Col, fmt.Sprintf(format, args...))
}

type rawFile struct {
	Module     string
	HasModDecl bool
	IsLay      bool
	Imports    []ImportDecl
	Shapes     []ShapeDecl
	Consts     []ConstDecl
	Methods    []MethodDecl
	Kernels    []KernelDecl
}

func parseRawFile(src string, defaultModule string, isLay bool) (*rawFile, error) {
	toks, err := Lex(src)
	if err != nil {
		return nil, err
	}
	p := newParser(toks)
	rf := &rawFile{
		Module: defaultModule,
		IsLay:  isLay,
	}
	if rf.Module == "" {
		rf.Module = "Main"
	}

	// Optional leading `module UpperIdent '.'?`
	if p.cur().Kind == TokLowerIdent && p.cur().Text == "module" && p.peek(1).Kind == TokUpperIdent {
		p.next() // 'module'
		modTok := p.next()
		if BuiltinCapitalizedNames[modTok.Text] {
			return nil, p.errAt(modTok, "module name %q cannot shadow built-in type %q", modTok.Text, modTok.Text)
		}
		rf.Module = modTok.Text
		rf.HasModDecl = true
		if p.cur().Kind == TokDot {
			p.next()
		}
	}

	for p.cur().Kind != TokEOF {
		t := p.cur()

		// Reject late `module Name`
		if t.Kind == TokLowerIdent && t.Text == "module" && p.peek(1).Kind == TokUpperIdent {
			return nil, p.errAt(t, "'module' header must appear at the very top of the file")
		}

		// 1. `import 'path' ('as' UpperIdent)? '.'?`
		if t.Kind == TokLowerIdent && t.Text == "import" && p.peek(1).Kind != TokLBrack {
			p.next() // 'import'
			strTok := p.cur()
			if strTok.Kind != TokString {
				return nil, p.errAt(strTok, "expected single-quoted path after 'import' (e.g. import '../stdlib/complex.lam'), got %q", strTok.Text)
			}
			p.next()
			impPath := strings.TrimSpace(strTok.Text)
			if impPath == "" {
				return nil, p.errAt(strTok, "import path cannot be empty")
			}
			var alias string
			if p.cur().Kind == TokLowerIdent && p.cur().Text == "as" {
				p.next()
				alTok := p.cur()
				if alTok.Kind != TokUpperIdent {
					return nil, p.errAt(alTok, "expected capitalized alias after 'as', got %q", alTok.Text)
				}
				if BuiltinCapitalizedNames[alTok.Text] {
					return nil, p.errAt(alTok, "import alias %q cannot shadow built-in type", alTok.Text)
				}
				alias = alTok.Text
				p.next()
			}
			if p.cur().Kind == TokDot {
				p.next()
			}
			rf.Imports = append(rf.Imports, ImportDecl{Path: impPath, Alias: alias})
			continue
		}

		// 2. `shape UpperIdent ShapeDims? '{' SlotDecl ('.' SlotDecl)* '.'? '}'`
		if t.Kind == TokLowerIdent && t.Text == "shape" && p.peek(1).Kind == TokUpperIdent {
			sh, err := p.parseShapeDecl(rf.Module)
			if err != nil {
				return nil, err
			}
			rf.Shapes = append(rf.Shapes, sh)
			continue
		}

		// 3. `kernel KernelSig '->' TypeExpr '[' Body ']'`
		if t.Kind == TokLowerIdent && t.Text == "kernel" && (p.peek(1).Kind == TokLowerIdent || p.peek(1).Kind == TokKeyword) {
			kd, err := p.parseKernelDecl(rf.Module)
			if err != nil {
				return nil, err
			}
			rf.Kernels = append(rf.Kernels, kd)
			continue
		}

		// 4. `UpperIdent ':=' Expr '.'` OR `UpperIdent '>>' InstanceSig '[' Body ']'`
		if t.Kind == TokUpperIdent {
			if p.peek(1).Kind == TokAssign {
				cd, err := p.parseConstDecl(rf.Module)
				if err != nil {
					return nil, err
				}
				rf.Consts = append(rf.Consts, cd)
				continue
			}
			if p.peek(1).Kind == TokMethodArrow {
				md, err := p.parseInstanceMethodDecl(rf.Module)
				if err != nil {
					return nil, err
				}
				rf.Methods = append(rf.Methods, md)
				continue
			}
			return nil, p.errAt(p.peek(1), "expected ':=' (constant) or '>>' (instance method) after %q at top level", t.Text)
		}

		// 5. Module-level helper ply: `ModuleMethodSig '[' Body ']'`
		if t.Kind == TokLowerIdent || t.Kind == TokKeyword {
			md, err := p.parseModuleMethodDecl(rf.Module)
			if err != nil {
				return nil, err
			}
			rf.Methods = append(rf.Methods, md)
			continue
		}

		if t.Kind == TokBinOp || t.Kind == TokPipe {
			return nil, p.errAt(t, "binary operator %q cannot be a module-level method (use 'Type >> %s other [ ... ]')", t.Text, t.Text)
		}

		return nil, p.errAt(t, "unexpected top-level token %q", t.Text)
	}

	return rf, nil
}

func (p *parser) parseShapeDecl(modName string) (ShapeDecl, error) {
	startTok := p.next() // 'shape'
	nameTok := p.next()  // UpperIdent
	if BuiltinCapitalizedNames[nameTok.Text] {
		return ShapeDecl{}, p.errAt(nameTok, "cannot redefine built-in type %q as a shape", nameTok.Text)
	}

	var dimParams []string
	if p.cur().Kind == TokLBrack {
		p.next()
		seenDim := map[string]bool{}
		for {
			dt := p.cur()
			if dt.Kind != TokUpperIdent {
				return ShapeDecl{}, p.errAt(dt, "expected capitalized dimension parameter in shape %s[...], got %q", nameTok.Text, dt.Text)
			}
			if BuiltinCapitalizedNames[dt.Text] {
				return ShapeDecl{}, p.errAt(dt, "dimension parameter %q cannot shadow built-in type", dt.Text)
			}
			if seenDim[dt.Text] {
				return ShapeDecl{}, p.errAt(dt, "duplicate dimension parameter %q in shape %s", dt.Text, nameTok.Text)
			}
			seenDim[dt.Text] = true
			dimParams = append(dimParams, dt.Text)
			p.next()
			if p.cur().Kind == TokComma {
				p.next()
				continue
			}
			break
		}
		if p.cur().Kind != TokRBrack {
			return ShapeDecl{}, p.errAt(p.cur(), "expected ']' after shape dimension parameters")
		}
		p.next()
	}

	if p.cur().Kind != TokLBrace {
		return ShapeDecl{}, p.errAt(p.cur(), "expected '{' in shape %s declaration", nameTok.Text)
	}
	p.next()

	if p.cur().Kind == TokRBrace {
		return ShapeDecl{}, p.errAt(p.cur(), "shape %s must declare at least one slot", nameTok.Text)
	}

	var slots []SlotDecl
	seenSlot := map[string]bool{}
	for p.cur().Kind != TokRBrace {
		slotType, err := p.parseTypeExpr(true)
		if err != nil {
			return ShapeDecl{}, err
		}
		slotTok := p.cur()
		if slotTok.Kind != TokLowerIdent {
			return ShapeDecl{}, p.errAt(slotTok, "expected lowercase slot name after type %s in shape %s, got %q",
				FormatTypeExpr(slotType), nameTok.Text, slotTok.Text)
		}
		if IsReservedVarName(slotTok.Text) {
			return ShapeDecl{}, p.errAt(slotTok, "reserved word %q cannot be used as a slot name in shape %s", slotTok.Text, nameTok.Text)
		}
		if ForbiddenSlotSelectors[slotTok.Text] {
			return ShapeDecl{}, p.errAt(slotTok, "slot name %q in shape %s cannot shadow built-in unary selector %q", slotTok.Text, nameTok.Text, slotTok.Text)
		}
		if seenSlot[slotTok.Text] {
			return ShapeDecl{}, p.errAt(slotTok, "duplicate slot %q in shape %s", slotTok.Text, nameTok.Text)
		}
		seenSlot[slotTok.Text] = true
		p.next()
		slots = append(slots, SlotDecl{Type: slotType, Name: slotTok.Text})

		if p.cur().Kind == TokDot {
			p.next()
			if p.cur().Kind == TokRBrace {
				break
			}
			continue
		}
		if p.cur().Kind != TokRBrace {
			return ShapeDecl{}, p.errAt(p.cur(), "expected '.' or '}' after slot %q in shape %s", slotTok.Text, nameTok.Text)
		}
	}
	endTok := p.next() // '}'

	return ShapeDecl{
		Name:      nameTok.Text,
		Module:    modName,
		DimParams: dimParams,
		Slots:     slots,
		StartByte: startTok.StartByte,
		EndByte:   endTok.EndByte,
	}, nil
}

func (p *parser) parseConstDecl(modName string) (ConstDecl, error) {
	nameTok := p.next() // UpperIdent
	if BuiltinCapitalizedNames[nameTok.Text] {
		return ConstDecl{}, p.errAt(nameTok, "constant name %q cannot shadow built-in type", nameTok.Text)
	}
	p.next() // ':='
	val, err := p.parseExpr()
	if err != nil {
		return ConstDecl{}, err
	}
	if p.cur().Kind != TokDot {
		return ConstDecl{}, p.errAt(p.cur(), "expected '.' at end of top-level constant %s", nameTok.Text)
	}
	dotTok := p.next()
	return ConstDecl{
		Name:      nameTok.Text,
		Module:    modName,
		Value:     val,
		StartByte: nameTok.StartByte,
		EndByte:   dotTok.EndByte,
	}, nil
}

func (p *parser) parseInstanceMethodDecl(modName string) (MethodDecl, error) {
	recvTok := p.next() // UpperIdent
	p.next()            // '>>'

	var sel string
	var isBin bool
	var kws []string
	var params []string
	var ptypes []TypeExpr

	t := p.cur()
	switch {
	case t.Kind == TokLowerIdent:
		if t.Text == "self" || t.Text == "i32" || t.Text == "bool" {
			return MethodDecl{}, p.errAt(t, "reserved word %q cannot be a method selector", t.Text)
		}
		sel = t.Text
		p.next()
	case t.Kind == TokBinOp || t.Kind == TokPipe:
		isBin = true
		sel = t.Text
		p.next()
		ty, typed, err := p.parseOptParamType()
		if err != nil {
			return MethodDecl{}, err
		}
		pt := p.cur()
		if err := p.checkParamTok(pt); err != nil {
			return MethodDecl{}, err
		}
		params = append(params, pt.Text)
		if typed {
			ptypes = append(ptypes, ty)
		}
		p.next()
	case t.Kind == TokKeyword:
		seenP := map[string]bool{}
		var sb strings.Builder
		for p.cur().Kind == TokKeyword {
			kw := p.next().Text
			sb.WriteString(kw)
			kws = append(kws, kw)
			ty, typed, err := p.parseOptParamType()
			if err != nil {
				return MethodDecl{}, err
			}
			if typed {
				ptypes = append(ptypes, ty)
			}
			pt := p.cur()
			if err := p.checkParamTok(pt); err != nil {
				return MethodDecl{}, err
			}
			if seenP[pt.Text] {
				return MethodDecl{}, p.errAt(pt, "duplicate parameter %q in %s >> %s", pt.Text, recvTok.Text, sb.String())
			}
			seenP[pt.Text] = true
			params = append(params, pt.Text)
			p.next()
		}
		sel = sb.String()
	default:
		return MethodDecl{}, p.errAt(t, "expected unary, binary, or keyword method signature after '%s >>'", recvTok.Text)
	}

	desc := recvTok.Text + " >> " + sel
	hasTypes, retType, err := p.parseMethodTypes(desc, params, ptypes)
	if err != nil {
		return MethodDecl{}, err
	}
	if p.cur().Kind != TokLBrack {
		return MethodDecl{}, p.errAt(p.cur(), "expected '[' to start body of %s >> %s", recvTok.Text, sel)
	}
	p.next()
	grad, err := p.parseGradPragma(desc, params, true)
	if err != nil {
		return MethodDecl{}, err
	}
	if grad != nil && !hasTypes {
		return MethodDecl{}, fmt.Errorf("line %d: %s has <grad> but no types: give every parameter a type and add '-> ReturnType', as for a kernel", grad.Line, desc)
	}
	body, err := p.parseBody()
	if err != nil {
		return MethodDecl{}, fmt.Errorf("in %s >> %s: %w", recvTok.Text, sel, err)
	}
	if p.cur().Kind != TokRBrack {
		return MethodDecl{}, p.errAt(p.cur(), "expected ']' closing %s >> %s", recvTok.Text, sel)
	}
	endTok := p.next()

	return MethodDecl{
		IsInstance: true,
		Module:     modName,
		Receiver:   recvTok.Text,
		Selector:   sel,
		IsBinary:   isBin,
		Keywords:   kws,
		Params:     params,
		HasTypes:   hasTypes,
		ParamTypes: ptypes,
		ReturnType: retType,
		Grad:       grad,
		Body:       body,
		StartByte:  recvTok.StartByte,
		EndByte:    endTok.EndByte,
	}, nil
}

func (p *parser) parseModuleMethodDecl(modName string) (MethodDecl, error) {
	startTok := p.cur()
	var sel string
	var kws []string
	var params []string
	var ptypes []TypeExpr

	if startTok.Kind == TokLowerIdent {
		if startTok.Text == "self" || startTok.Text == "i32" || startTok.Text == "bool" {
			return MethodDecl{}, p.errAt(startTok, "reserved word %q cannot be a module method selector", startTok.Text)
		}
		sel = startTok.Text
		p.next()
	} else if startTok.Kind == TokKeyword {
		seenP := map[string]bool{}
		var sb strings.Builder
		for p.cur().Kind == TokKeyword {
			kw := p.next().Text
			sb.WriteString(kw)
			kws = append(kws, kw)
			ty, typed, err := p.parseOptParamType()
			if err != nil {
				return MethodDecl{}, err
			}
			if typed {
				ptypes = append(ptypes, ty)
			}
			pt := p.cur()
			if err := p.checkParamTok(pt); err != nil {
				return MethodDecl{}, err
			}
			if seenP[pt.Text] {
				return MethodDecl{}, p.errAt(pt, "duplicate parameter %q in %s", pt.Text, sb.String())
			}
			seenP[pt.Text] = true
			params = append(params, pt.Text)
			p.next()
		}
		sel = sb.String()
	} else {
		return MethodDecl{}, p.errAt(startTok, "expected unary or keyword module method signature")
	}

	desc := modName + "." + sel
	hasTypes, retType, err := p.parseMethodTypes(desc, params, ptypes)
	if err != nil {
		return MethodDecl{}, err
	}
	if p.cur().Kind != TokLBrack {
		return MethodDecl{}, p.errAt(p.cur(), "expected '[' to start body of module method %s", sel)
	}
	p.next()
	grad, err := p.parseGradPragma(desc, params, false)
	if err != nil {
		return MethodDecl{}, err
	}
	if grad != nil && !hasTypes {
		return MethodDecl{}, fmt.Errorf("line %d: %s has <grad> but no types: give every parameter a type and add '-> ReturnType', as for a kernel", grad.Line, desc)
	}
	body, err := p.parseBody()
	if err != nil {
		return MethodDecl{}, fmt.Errorf("in %s.%s: %w", modName, sel, err)
	}
	if p.cur().Kind != TokRBrack {
		return MethodDecl{}, p.errAt(p.cur(), "expected ']' closing module method %s", sel)
	}
	endTok := p.next()

	return MethodDecl{
		IsInstance: false,
		Module:     modName,
		Selector:   sel,
		Keywords:   kws,
		Params:     params,
		HasTypes:   hasTypes,
		ParamTypes: ptypes,
		ReturnType: retType,
		Grad:       grad,
		Body:       body,
		StartByte:  startTok.StartByte,
		EndByte:    endTok.EndByte,
	}, nil
}

func (p *parser) parseKernelDecl(modName string) (KernelDecl, error) {
	startTok := p.next() // 'kernel'
	var sel string
	var kws []string
	var params []KernelParam

	if p.cur().Kind == TokLowerIdent {
		t := p.cur()
		if t.Text == "self" || t.Text == "i32" || t.Text == "bool" || t.Text == "f32" || t.Text == "f64" {
			return KernelDecl{}, p.errAt(t, "reserved word %q cannot be a kernel selector", t.Text)
		}
		sel = t.Text
		p.next()
	} else if p.cur().Kind == TokKeyword {
		seenP := map[string]bool{}
		var sb strings.Builder
		for p.cur().Kind == TokKeyword {
			kwTok := p.next()
			sb.WriteString(kwTok.Text)
			kws = append(kws, kwTok.Text)
			if p.cur().Kind == TokLowerIdent && p.cur().Text != "f32" && p.cur().Text != "f64" && p.cur().Text != "i32" && p.cur().Text != "bool" {
				return KernelDecl{}, p.errAt(p.cur(), "kernel parameter after %q requires an explicit prefix TypeExpr (e.g. 'kernel %s f32 %s -> ...')",
					kwTok.Text, kwTok.Text, p.cur().Text)
			}
			ty, err := p.parseTypeExpr(false)
			if err != nil {
				return KernelDecl{}, err
			}
			pt := p.cur()
			if err := p.checkParamTok(pt); err != nil {
				return KernelDecl{}, err
			}
			if seenP[pt.Text] {
				return KernelDecl{}, p.errAt(pt, "duplicate parameter %q in kernel %s", pt.Text, sb.String())
			}
			seenP[pt.Text] = true
			params = append(params, KernelParam{Type: ty, Name: pt.Text})
			p.next()
		}
		sel = sb.String()
	} else {
		return KernelDecl{}, p.errAt(p.cur(), "expected unary or keyword signature after 'kernel'")
	}

	if p.cur().Kind != TokReturnArrow {
		return KernelDecl{}, p.errAt(p.cur(), "kernel %q requires an explicit '-> ReturnType' annotation before '['", sel)
	}
	p.next() // '->'

	retType, err := p.parseTypeExpr(false)
	if err != nil {
		return KernelDecl{}, err
	}

	if p.cur().Kind != TokLBrack {
		return KernelDecl{}, p.errAt(p.cur(), "expected '[' to start body of kernel %s", sel)
	}
	p.next()
	var kpNames []string
	for _, kp := range params {
		kpNames = append(kpNames, kp.Name)
	}
	grad, err := p.parseGradPragma("kernel "+sel, kpNames, false)
	if err != nil {
		return KernelDecl{}, err
	}
	body, err := p.parseBody()
	if err != nil {
		return KernelDecl{}, fmt.Errorf("in kernel %s: %w", sel, err)
	}
	if p.cur().Kind != TokRBrack {
		return KernelDecl{}, p.errAt(p.cur(), "expected ']' closing kernel %s", sel)
	}
	endTok := p.next()

	return KernelDecl{
		Module:     modName,
		Selector:   sel,
		Keywords:   kws,
		Params:     params,
		ReturnType: retType,
		Grad:       grad,
		Body:       body,
		StartByte:  startTok.StartByte,
		EndByte:    endTok.EndByte,
	}, nil
}

func (p *parser) checkParamTok(t Token) error {
	if t.Kind != TokLowerIdent {
		return p.errAt(t, "expected lowercase parameter name, got %q", t.Text)
	}
	if IsReservedVarName(t.Text) {
		return p.errAt(t, "reserved word %q cannot be bound as a parameter name", t.Text)
	}
	return nil
}

// ParseTypeExprString parses a standalone Value Smalltalk `TypeExpr` (allowing `Float` when allowFloat is true).
func ParseTypeExprString(spec string, allowFloat bool) (TypeExpr, error) {
	toks, err := Lex(spec)
	if err != nil {
		return TypeExpr{}, err
	}
	p := newParser(toks)
	ty, err := p.parseTypeExpr(allowFloat)
	if err != nil {
		return TypeExpr{}, err
	}
	if p.cur().Kind != TokEOF {
		return TypeExpr{}, p.errAt(p.cur(), "unexpected trailing token %q in type expression %q", p.cur().Text, spec)
	}
	return ty, nil
}

func (p *parser) parseTypeExpr(allowPolyFloat bool) (TypeExpr, error) {
	base, err := p.parseBaseType(allowPolyFloat)
	if err != nil {
		return TypeExpr{}, err
	}
	// C/Java postfix array brackets attach ONLY without preceding whitespace (`T[N]`, `T[]`, `f64[N*N]`, `QuadPt[N][9]`).
	var dims []DimSpec
	for p.cur().Kind == TokLBrack && p.cur().Adjacent {
		p.next() // '['
		d, err := p.parseDimSpec()
		if err != nil {
			return TypeExpr{}, err
		}
		if p.cur().Kind != TokRBrack {
			return TypeExpr{}, p.errAt(p.cur(), "expected ']' closing array dimension")
		}
		p.next()
		dims = append(dims, d)
	}
	// Right-fold adjacent brackets so `Base[D1][D2]` is `Array(D1, Array(D2, Base))` (`D1` outer, `D2` inner),
	// while `(Base[D2])[D1]` also produces `Array(D1, Array(D2, Base))`.
	curr := base
	for i := len(dims) - 1; i >= 0; i-- {
		el := curr
		curr = TypeExpr{Kind: TypeArray, Elem: &el, Dim: dims[i]}
	}
	return curr, nil
}

func (p *parser) parseBaseType(allowPolyFloat bool) (TypeExpr, error) {
	t := p.cur()
	switch {
	case t.Kind == TokLowerIdent:
		switch t.Text {
		case "f32", "f64", "i32", "bool":
			p.next()
			return TypeExpr{Kind: TypeBuiltin, Name: t.Text}, nil
		}
		return TypeExpr{}, p.errAt(t, "unexpected lowercase identifier %q in type annotation", t.Text)

	case t.Kind == TokUpperIdent:
		switch t.Text {
		case "ZeroCot":
			p.next()
			return TypeExpr{Kind: TypeBuiltin, Name: "ZeroCot"}, nil
		case "Float":
			if !allowPolyFloat {
				return TypeExpr{}, p.errAt(t, "polymorphic 'Float' is only valid inside 'shape' slot declarations; use concrete 'f32' or 'f64' (or a shape name) in 'kernel' signatures")
			}
			p.next()
			return TypeExpr{Kind: TypeBuiltin, Name: "Float"}, nil
		case "Int":
			return TypeExpr{}, p.errAt(t, "receiver class 'Int' cannot be used in a type annotation; write 'i32'")
		case "Bool":
			return TypeExpr{}, p.errAt(t, "receiver class 'Bool' cannot be used in a type annotation; write 'bool'")
		case "Number", "Value":
			return TypeExpr{}, p.errAt(t, "trait receiver %q cannot be used in a type annotation; write 'Float', 'f32', 'f64', 'i32', or 'bool'", t.Text)
		case "Tuple":
			return TypeExpr{}, p.errAt(t, "receiver class 'Tuple' cannot be used in a type annotation; write '{ T1. T2 }'")
		case "Array", "Buffer":
			return TypeExpr{}, p.errAt(t, "receiver class %q cannot be used in a type annotation; write postfix 'T[N]' or 'T[]'", t.Text)
		}
		name := t.Text
		p.next()

		// Optional parameterized shape dimensions `AMRMesh[C, F]` — disambiguated from postfix array `Complex[N]`!
		// Wait: in `Complex[N]` vs `AMRMesh[C, F]`, if there is a comma `,` inside `[ ... ]`, it is definitely `TypeArgs`!
		// What if there is a single `[C]` like `VOFState[C]` vs `Complex[N]`?
		// At parse time, `[C]` with 1 dim could be either `VOFState[C]` (1-param container shape) OR `Complex[N]` (1D array of value shape `Complex`)!
		// Notice: if `,` is present inside `[ ... ]`, we parse `TypeArgs` directly; if only 1 `DimSpec` is inside `[ ... ]`,
		// `parseTypeExpr` parses `[C]` as `TypeArray{Elem: TypeNamed("VOFState"), Dim: C}` and the shape resolver automatically
		// reinterprets `TypeArray{Elem: ParameterizedShape, Dim: C}` as `TypeNamed{Name: ParameterizedShape, TypeArgs: [C]}` when `ShapeDecl` has `len(DimParams) == 1`!
		var typeArgs []DimSpec
		if p.cur().Kind == TokLBrack && p.cur().Adjacent && p.bracketHasComma() {
			p.next() // '['
			for {
				d, err := p.parseDimSpec()
				if err != nil {
					return TypeExpr{}, err
				}
				if d.IsEmpty {
					return TypeExpr{}, p.errAt(p.cur(), "shape dimension argument in %s[...] cannot be empty", name)
				}
				typeArgs = append(typeArgs, d)
				if p.cur().Kind == TokComma {
					p.next()
					continue
				}
				break
			}
			if p.cur().Kind != TokRBrack {
				return TypeExpr{}, p.errAt(p.cur(), "expected ']' after shape type arguments")
			}
			p.next()
		}

		var prec string
		if p.cur().Kind == TokLowerIdent && (p.cur().Text == "f32" || p.cur().Text == "f64") {
			prec = p.cur().Text
			p.next()
		}
		return TypeExpr{Kind: TypeNamed, Name: name, TypeArgs: typeArgs, Prec: prec}, nil

	case t.Kind == TokLBrace:
		p.next() // '{'
		var elems []TypeExpr
		for {
			el, err := p.parseTypeExpr(allowPolyFloat)
			if err != nil {
				return TypeExpr{}, err
			}
			elems = append(elems, el)
			if p.cur().Kind == TokDot {
				p.next()
				if p.cur().Kind == TokRBrace {
					break
				}
				continue
			}
			break
		}
		if p.cur().Kind != TokRBrace {
			return TypeExpr{}, p.errAt(p.cur(), "expected '}' closing tuple type")
		}
		p.next()
		if len(elems) < 2 {
			return TypeExpr{}, p.errAt(t, "tuple type '{ ... }' requires at least 2 element types")
		}
		return TypeExpr{Kind: TypeTuple, Tuple: elems}, nil

	case t.Kind == TokLParen:
		p.next() // '('
		inner, err := p.parseTypeExpr(allowPolyFloat)
		if err != nil {
			return TypeExpr{}, err
		}
		if p.cur().Kind != TokRParen {
			return TypeExpr{}, p.errAt(p.cur(), "expected ')' in grouped type expression")
		}
		p.next()
		return inner, nil
	}

	return TypeExpr{}, p.errAt(t, "expected type expression, got %q", t.Text)
}

func (p *parser) bracketHasComma() bool {
	depth := 0
	for idx := p.pos; idx < len(p.toks); idx++ {
		tk := p.toks[idx].Kind
		if tk == TokLBrack {
			depth++
		} else if tk == TokRBrack {
			depth--
			if depth == 0 {
				return false
			}
		} else if tk == TokComma && depth == 1 {
			return true
		} else if tk == TokEOF {
			return false
		}
	}
	return false
}

func (p *parser) parseDimSpec() (DimSpec, error) {
	if p.cur().Kind == TokRBrack {
		return DimSpec{IsEmpty: true}, nil
	}
	var atoms []string
	for {
		t := p.cur()
		switch t.Kind {
		case TokInt:
			if t.IntVal <= 0 {
				return DimSpec{}, p.errAt(t, "array dimension literal must be positive, got %d", t.IntVal)
			}
			atoms = append(atoms, fmt.Sprintf("%d", t.IntVal))
			p.next()
		case TokUpperIdent:
			if BuiltinCapitalizedNames[t.Text] {
				return DimSpec{}, p.errAt(t, "symbolic dimension %q cannot shadow built-in type", t.Text)
			}
			atoms = append(atoms, t.Text)
			p.next()
		default:
			return DimSpec{}, p.errAt(t, "expected positive integer literal or capitalized dimension symbol in '[...]', got %q", t.Text)
		}
		if p.cur().Kind == TokBinOp && p.cur().Text == "*" {
			p.next()
			continue
		}
		break
	}
	return DimSpec{Atoms: atoms}, nil
}

// ParseBody parses a standalone Value Smalltalk method/block Body string (`Temps? (Assign '.')* Expr '.'?`).
func ParseBody(src string) (Body, error) {
	toks, err := Lex(src)
	if err != nil {
		return Body{}, err
	}
	p := newParser(toks)
	b, err := p.parseBody()
	if err != nil {
		return Body{}, err
	}
	if p.cur().Kind != TokEOF {
		return Body{}, p.errAt(p.cur(), "unexpected token %q after final expression", p.cur().Text)
	}
	return b, nil
}

func (p *parser) parseBody() (Body, error) {
	var body Body

	// Optional `| temp1 temp2 ... |`
	if p.cur().Kind == TokPipe {
		pipeTok := p.next()
		if p.cur().Kind == TokPipe {
			return Body{}, p.errAt(pipeTok, "temporary variable declaration '| ... |' must list at least one identifier")
		}
		seenTemp := map[string]bool{}
		for p.cur().Kind != TokPipe {
			t := p.cur()
			if t.Kind != TokLowerIdent {
				return Body{}, p.errAt(t, "expected lowercase temporary variable name or closing '|' in '| ... |', got %q", t.Text)
			}
			if IsReservedVarName(t.Text) {
				return Body{}, p.errAt(t, "reserved word %q cannot be declared in '| ... |'", t.Text)
			}
			if seenTemp[t.Text] {
				return Body{}, p.errAt(t, "duplicate temporary variable %q in '| ... |'", t.Text)
			}
			seenTemp[t.Text] = true
			body.Temps = append(body.Temps, t.Text)
			p.next()
		}
		p.next() // closing '|'
	}

	if p.cur().Kind == TokRBrack || p.cur().Kind == TokEOF {
		return Body{}, p.errAt(p.cur(), "method or block body cannot be empty (must end with an expression)")
	}

	for {
		// Check for `LowerIdent := Expr`
		if p.cur().Kind == TokLowerIdent && p.peek(1).Kind == TokAssign {
			varTok := p.next()
			if IsReservedVarName(varTok.Text) {
				return Body{}, p.errAt(varTok, "cannot assign to reserved word %q", varTok.Text)
			}
			p.next() // ':='
			val, err := p.parseExpr()
			if err != nil {
				return Body{}, err
			}
			if p.cur().Kind != TokDot {
				return Body{}, p.errAt(p.cur(), "assignment '%s := ...' cannot be the final statement of a body (expected '.' followed by final expression)", varTok.Text)
			}
			dotTok := p.next()
			if p.cur().Kind == TokRBrack || p.cur().Kind == TokEOF {
				return Body{}, p.errAt(dotTok, "method or block body must end with an expression, not an assignment ':='")
			}
			body.Assigns = append(body.Assigns, AssignStmt{Var: varTok.Text, Value: val})
			continue
		}

		// Check for `{ a. b. ... } := Expr`
		if p.isTupleDestructureAhead() {
			braceTok := p.next() // '{'
			var pat []string
			seenPat := map[string]bool{}
			for {
				vt := p.cur()
				if vt.Kind != TokLowerIdent {
					return Body{}, p.errAt(vt, "expected lowercase variable name in tuple destructuring pattern, got %q", vt.Text)
				}
				if IsReservedVarName(vt.Text) {
					return Body{}, p.errAt(vt, "cannot bind reserved word %q in tuple destructuring pattern", vt.Text)
				}
				if seenPat[vt.Text] {
					return Body{}, p.errAt(vt, "duplicate variable %q in tuple destructuring pattern", vt.Text)
				}
				seenPat[vt.Text] = true
				pat = append(pat, vt.Text)
				p.next()
				if p.cur().Kind == TokDot {
					p.next()
					if p.cur().Kind == TokRBrace {
						break
					}
					continue
				}
				break
			}
			if len(pat) < 2 {
				return Body{}, p.errAt(braceTok, "tuple destructuring pattern '{ ... } :=' requires at least 2 variables")
			}
			if p.cur().Kind != TokRBrace {
				return Body{}, p.errAt(p.cur(), "expected '}' closing tuple destructuring pattern")
			}
			p.next() // '}'
			p.next() // ':='
			val, err := p.parseExpr()
			if err != nil {
				return Body{}, err
			}
			if p.cur().Kind != TokDot {
				return Body{}, p.errAt(p.cur(), "tuple assignment '{ ... } := ...' cannot be the final statement of a body")
			}
			dotTok := p.next()
			if p.cur().Kind == TokRBrack || p.cur().Kind == TokEOF {
				return Body{}, p.errAt(dotTok, "method or block body must end with an expression, not an assignment ':='")
			}
			body.Assigns = append(body.Assigns, AssignStmt{TuplePat: pat, Value: val})
			continue
		}

		// Final expression
		res, err := p.parseExpr()
		if err != nil {
			return Body{}, err
		}
		if p.cur().Kind == TokAssign {
			return Body{}, p.errAt(p.cur(), "invalid assignment target before ':=' (expected variable or '{ a. b }' tuple pattern)")
		}
		if p.cur().Kind == TokDot {
			dotTok := p.next()
			if p.cur().Kind != TokRBrack && p.cur().Kind != TokEOF {
				return Body{}, p.errAt(dotTok, "non-final statement must be a ':=' assignment (bare expression before '.' is disallowed)")
			}
		}
		body.Result = res
		return body, nil
	}
}

// isTupleDestructureAhead checks whether `{ ... } :=` starts at `p.pos` (matching matching braces).
func (p *parser) isTupleDestructureAhead() bool {
	if p.cur().Kind != TokLBrace {
		return false
	}
	depth := 0
	for idx := p.pos; idx < len(p.toks); idx++ {
		tk := p.toks[idx].Kind
		if tk == TokLBrace {
			depth++
		} else if tk == TokRBrace {
			depth--
			if depth == 0 {
				return idx+1 < len(p.toks) && p.toks[idx+1].Kind == TokAssign
			}
		} else if tk == TokEOF {
			return false
		}
	}
	return false
}

// Expression Precedence Parser (§2.2: Tier 7 Keyword -> Tier 1 Primary)

func (p *parser) parseExpr() (Expr, error) {
	return p.parseKeywordExpr()
}

func (p *parser) parseKeywordExpr() (Expr, error) {
	recv, err := p.parseLogicExpr()
	if err != nil {
		return Expr{}, err
	}
	if p.cur().Kind != TokKeyword {
		return recv, nil
	}
	var kws []string
	var args []Expr
	var sb strings.Builder
	for p.cur().Kind == TokKeyword {
		kw := p.next().Text
		kws = append(kws, kw)
		sb.WriteString(kw)
		arg, err := p.parseLogicExpr()
		if err != nil {
			return Expr{}, err
		}
		args = append(args, arg)
	}
	r := recv
	return Expr{
		Kind:     ExprSend,
		Receiver: &r,
		Selector: sb.String(),
		Keywords: kws,
		Args:     args,
	}, nil
}

func (p *parser) parseLogicExpr() (Expr, error) {
	left, err := p.parseCmpExpr()
	if err != nil {
		return Expr{}, err
	}
	for (p.cur().Kind == TokBinOp && p.cur().Text == "&") || p.cur().Kind == TokPipe {
		op := p.next().Text
		right, err := p.parseCmpExpr()
		if err != nil {
			return Expr{}, err
		}
		l := left
		left = Expr{
			Kind:     ExprSend,
			Receiver: &l,
			Selector: op,
			IsBinary: true,
			Args:     []Expr{right},
		}
	}
	return left, nil
}

func isCmpOp(t Token) bool {
	if t.Kind != TokBinOp {
		return false
	}
	switch t.Text {
	case "=", "~=", "<", ">", "<=", ">=":
		return true
	}
	return false
}

func (p *parser) parseCmpExpr() (Expr, error) {
	left, err := p.parseAddExpr()
	if err != nil {
		return Expr{}, err
	}
	if isCmpOp(p.cur()) {
		opTok := p.next()
		right, err := p.parseAddExpr()
		if err != nil {
			return Expr{}, err
		}
		if isCmpOp(p.cur()) {
			return Expr{}, p.errAt(p.cur(), "comparison operators (%q followed by %q) are non-associative; use parentheses or '&'",
				opTok.Text, p.cur().Text)
		}
		l := left
		return Expr{
			Kind:     ExprSend,
			Receiver: &l,
			Selector: opTok.Text,
			IsBinary: true,
			Args:     []Expr{right},
		}, nil
	}
	return left, nil
}

func (p *parser) parseAddExpr() (Expr, error) {
	left, err := p.parseMulExpr()
	if err != nil {
		return Expr{}, err
	}
	for p.cur().Kind == TokBinOp && (p.cur().Text == "+" || p.cur().Text == "-") {
		op := p.next().Text
		right, err := p.parseMulExpr()
		if err != nil {
			return Expr{}, err
		}
		l := left
		left = Expr{
			Kind:     ExprSend,
			Receiver: &l,
			Selector: op,
			IsBinary: true,
			Args:     []Expr{right},
		}
	}
	return left, nil
}

func (p *parser) parseMulExpr() (Expr, error) {
	left, err := p.parseUnaryExpr()
	if err != nil {
		return Expr{}, err
	}
	for p.cur().Kind == TokBinOp && (p.cur().Text == "*" || p.cur().Text == "/" || p.cur().Text == "%") {
		op := p.next().Text
		right, err := p.parseUnaryExpr()
		if err != nil {
			return Expr{}, err
		}
		l := left
		left = Expr{
			Kind:     ExprSend,
			Receiver: &l,
			Selector: op,
			IsBinary: true,
			Args:     []Expr{right},
		}
	}
	return left, nil
}

func (p *parser) parseUnaryExpr() (Expr, error) {
	recv, err := p.parsePrimaryExpr()
	if err != nil {
		return Expr{}, err
	}
	for p.cur().Kind == TokLowerIdent {
		t := p.cur()
		if t.Text == "self" || t.Text == "i32" || t.Text == "bool" {
			return Expr{}, p.errAt(t, "reserved word %q cannot be used as a unary selector", t.Text)
		}
		p.next()
		r := recv
		recv = Expr{
			Kind:     ExprSend,
			Receiver: &r,
			Selector: t.Text,
		}
	}
	return recv, nil
}

func (p *parser) parsePrimaryExpr() (Expr, error) {
	t := p.cur()
	switch t.Kind {
	case TokInt:
		p.next()
		return Expr{Kind: ExprInt, IntVal: t.IntVal}, nil
	case TokFloat:
		p.next()
		return Expr{Kind: ExprFloat, FloatVal: t.FloatVal}, nil
	case TokBool:
		p.next()
		return Expr{Kind: ExprBool, BoolVal: t.BoolVal}, nil
	case TokSymbol:
		p.next()
		return Expr{Kind: ExprSymbol, Sym: t.Text}, nil
	case TokLowerIdent:
		if t.Text == "self" {
			p.next()
			return Expr{Kind: ExprSelf}, nil
		}
		if IsReservedVarName(t.Text) {
			return Expr{}, p.errAt(t, "reserved type name %q cannot be used as a variable expression", t.Text)
		}
		p.next()
		return Expr{Kind: ExprIdent, Sym: t.Text}, nil
	case TokUpperIdent:
		p.next()
		if t.Text == "ZeroCot" {
			return Expr{Kind: ExprZeroCot}, nil
		}
		return Expr{Kind: ExprIdent, Sym: t.Text}, nil
	case TokLParen:
		p.next()
		inner, err := p.parseExpr()
		if err != nil {
			return Expr{}, err
		}
		if p.cur().Kind != TokRParen {
			return Expr{}, p.errAt(p.cur(), "expected ')' closing parenthesized expression")
		}
		p.next()
		return inner, nil
	case TokLBrace:
		braceTok := p.next()
		var elems []Expr
		for {
			el, err := p.parseExpr()
			if err != nil {
				return Expr{}, err
			}
			elems = append(elems, el)
			if p.cur().Kind == TokDot {
				p.next()
				if p.cur().Kind == TokRBrace {
					break
				}
				continue
			}
			break
		}
		if p.cur().Kind != TokRBrace {
			return Expr{}, p.errAt(p.cur(), "expected '}' closing tuple literal")
		}
		p.next()
		if len(elems) < 2 {
			return Expr{}, p.errAt(braceTok, "tuple literal '{ ... }' requires at least 2 elements")
		}
		return Expr{Kind: ExprTuple, Tuple: elems}, nil
	case TokLBrack:
		p.next() // '['
		var blockPars []string
		if p.cur().Kind == TokBlockParam {
			seenP := map[string]bool{}
			for p.cur().Kind == TokBlockParam {
				pt := p.next()
				if IsReservedVarName(pt.Text) {
					return Expr{}, p.errAt(pt, "reserved word %q cannot be bound as a block parameter", pt.Text)
				}
				if seenP[pt.Text] {
					return Expr{}, p.errAt(pt, "duplicate block parameter ':%s'", pt.Text)
				}
				seenP[pt.Text] = true
				blockPars = append(blockPars, pt.Text)
			}
			if p.cur().Kind != TokPipe {
				return Expr{}, p.errAt(p.cur(), "expected '|' after block parameter list")
			}
			p.next() // '|'
		}
		b, err := p.parseBody()
		if err != nil {
			return Expr{}, err
		}
		if p.cur().Kind != TokRBrack {
			return Expr{}, p.errAt(p.cur(), "expected ']' closing block literal")
		}
		p.next()
		return Expr{
			Kind:      ExprBlock,
			BlockPars: blockPars,
			BlockBody: &b,
		}, nil
	}
	return Expr{}, p.errAt(t, "expected expression, got %q", t.Text)
}

// parseOptParamType parses the type in front of a ply parameter, if there is one. An untyped parameter is a
// bare lowercase name; anything else in that position (`f32`, `Foo`, `{ ... }`) starts a type.
func (p *parser) parseOptParamType() (TypeExpr, bool, error) {
	t := p.cur()
	if t.Kind == TokLowerIdent && t.Text != "f32" && t.Text != "f64" && t.Text != "i32" && t.Text != "bool" {
		return TypeExpr{}, false, nil
	}
	ty, err := p.parseTypeExpr(false)
	return ty, true, err
}

// parseMethodTypes finishes a ply signature: an optional `-> ReturnType`, which makes the ply typed. A typed
// ply types every parameter; an untyped one types none.
func (p *parser) parseMethodTypes(desc string, params []string, ptypes []TypeExpr) (bool, TypeExpr, error) {
	if p.cur().Kind != TokReturnArrow {
		if len(ptypes) > 0 {
			return false, TypeExpr{}, p.errAt(p.cur(), "%s has typed parameters, so it needs '-> ReturnType' before '['", desc)
		}
		return false, TypeExpr{}, nil
	}
	arrow := p.next()
	if len(ptypes) != len(params) {
		return false, TypeExpr{}, p.errAt(arrow, "%s declares '-> ReturnType', so every parameter needs a type", desc)
	}
	ret, err := p.parseTypeExpr(false)
	return true, ret, err
}

// parseGradPragma parses an optional `<grad (split | wrt: name+ | self: Type)*>` at the top of a body.
func (p *parser) parseGradPragma(desc string, params []string, isInstance bool) (*GradPragma, error) {
	lt := p.cur()
	if !(lt.Kind == TokBinOp && lt.Text == "<" && p.peek(1).Kind == TokLowerIdent && p.peek(1).Text == "grad") {
		return nil, nil
	}
	p.next()
	p.next()
	g := &GradPragma{Line: lt.Line}
	isParam := map[string]bool{}
	for _, n := range params {
		isParam[n] = true
	}
	seen := map[string]bool{}
	for {
		t := p.cur()
		if t.Kind == TokBinOp && t.Text == ">" {
			p.next()
			return g, nil
		}
		if seen[t.Text] {
			return nil, p.errAt(t, "duplicate %q in <grad> of %s", t.Text, desc)
		}
		seen[t.Text] = true
		switch {
		case t.Kind == TokLowerIdent && t.Text == "split":
			g.Split = true
			p.next()
		case t.Kind == TokKeyword && t.Text == "wrt:":
			p.next()
			for p.cur().Kind == TokLowerIdent && p.cur().Text != "split" {
				n := p.next()
				if !(isParam[n.Text] || (isInstance && n.Text == "self")) {
					return nil, p.errAt(n, "<grad wrt: %s>: %s has no input %q", n.Text, desc, n.Text)
				}
				g.Wrt = append(g.Wrt, n.Text)
			}
			if len(g.Wrt) == 0 {
				return nil, p.errAt(p.cur(), "<grad wrt:> of %s needs at least one input name", desc)
			}
		case t.Kind == TokKeyword && t.Text == "self:":
			if !isInstance {
				return nil, p.errAt(t, "<grad self: ...> only applies to instance plies; %s has no self", desc)
			}
			p.next()
			ty, err := p.parseTypeExpr(false)
			if err != nil {
				return nil, err
			}
			g.SelfType = &ty
		default:
			return nil, p.errAt(t, "unexpected %q in <grad> of %s (expected split, wrt: names, self: Type, or '>')", t.Text, desc)
		}
	}
}
