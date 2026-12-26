package ast

import (
	"fmt"
	"strconv"
	"strings"
)

type scalaLayParser struct {
	label      string
	toks       []scalaToken
	pos        int
	freshSeq   int
	pkgAliases map[string]bool

	// Enclosing type/dim parameter context:
	dimParams  map[string]bool
	typeParams map[string]ScalaTypeParamBound

	// Enclosing instance/extension method context:
	inInstance     bool
	extRecvParam   string
	classFields    map[string]bool
	classMethodArs map[string][]int
}

func parseRawScalaLayFile(src string, label string) (*rawScalaLayFile, error) {
	toks, err := tokenizeScala(src, label)
	if err != nil {
		return nil, err
	}
	p := &scalaLayParser{
		label:      label,
		toks:       toks,
		pkgAliases: map[string]bool{},
	}
	rf, err := p.parseFile()
	if err != nil {
		return nil, err
	}
	rf.Source = src
	return rf, nil
}

func (p *scalaLayParser) cur() scalaToken {
	if p.pos >= len(p.toks) {
		return p.toks[len(p.toks)-1]
	}
	return p.toks[p.pos]
}

func (p *scalaLayParser) peek(offset int) scalaToken {
	idx := p.pos + offset
	if idx < 0 {
		idx = 0
	}
	if idx >= len(p.toks) {
		return p.toks[len(p.toks)-1]
	}
	return p.toks[idx]
}

func (p *scalaLayParser) next() scalaToken {
	t := p.cur()
	if p.pos < len(p.toks)-1 {
		p.pos++
	}
	return t
}

func (p *scalaLayParser) skipSeps() {
	for p.cur().Kind == sTokNL || p.cur().Kind == sTokSemi {
		p.next()
	}
}

func (p *scalaLayParser) skipNLs() {
	for p.cur().Kind == sTokNL {
		p.next()
	}
}

func (p *scalaLayParser) errAt(tok scalaToken, format string, args ...any) error {
	return fmt.Errorf("%s: %s", tok.posStr(p.label), fmt.Sprintf(format, args...))
}

func (p *scalaLayParser) expect(k scalaTokKind, desc string) (scalaToken, error) {
	tok := p.cur()
	if tok.Kind != k {
		if err := p.checkTargetedTokenDiag(tok); err != nil {
			return scalaToken{}, err
		}
		return scalaToken{}, p.errAt(tok, "expected %s, got %q", desc, tok.Text)
	}
	p.next()
	return tok, nil
}

func (p *scalaLayParser) checkTargetedTokenDiag(tok scalaToken) error {
	switch tok.Kind {
	case sTokVar:
		return p.errAt(tok, "'var' mutable variables are not supported in Laminate; use immutable 'val' bindings (or 'Solver.evolve' / '.fold' for stage state)")
	case sTokEq:
		return p.errAt(tok, "mutable assignment '=' is not supported in Laminate (all bindings are immutable 'val's; use '==' for equality)")
	case sTokWhile:
		return p.errAt(tok, "'while' loops are not supported in Laminate; use 'Solver.converge', 'Solver.evolve', or associative '.fold'")
	case sTokFor:
		return p.errAt(tok, "'for' loops/comprehensions are not supported in Laminate; use '.map', '.tabulate2d', or '.fold'")
	case sTokReturn:
		return p.errAt(tok, "'return' statements are not supported in Laminate; blocks evaluate to their final expression")
	case sTokMatch:
		return p.errAt(tok, "'match' pattern matching is not supported in Laminate; use 'if (cond) a else b', 'select(cond, a, b)', or 'val (a, b) = pair' tuple destructuring")
	case sTokCase:
		return p.errAt(tok, "pattern 'case' is not supported in Laminate (only 'case class' declarations are allowed; tuple lambdas untuple automatically via '{ (a, b) => ... }')")
	case sTokOpaque:
		return p.errAt(tok, "'opaque type' is only allowed for 'opaque type Tape = ...' inside a custom 'grad fn { ... }' block")
	case sTokAnnot:
		if tok.Text == "synthesized" {
			return p.errAt(tok, "'@synthesized' blocks are inspection-only 'lam grad' output and cannot appear in source files")
		}
		return p.errAt(tok, "unexpected annotation '@%s'", tok.Text)
	}
	return nil
}

func (p *scalaLayParser) freshSSAName(base string, used map[string]bool) string {
	clean := strings.TrimRight(base, "_")
	if clean == "" {
		clean = "_tmp"
	}
	if !used[base] && base != "" && !strings.Contains(base, "__") && !isReservedScalaIdent(base) {
		used[base] = true
		return base
	}
	for {
		p.freshSeq++
		cand := fmt.Sprintf("%s_%d", clean, p.freshSeq)
		if strings.HasPrefix(cand, "__") {
			cand = "_t" + cand[1:]
		}
		if !used[cand] {
			used[cand] = true
			return cand
		}
	}
}

func (p *scalaLayParser) pushTypeParams(tps []ScalaTypeParam) (restore func(), err error) {
	prevDims := p.dimParams
	prevTypes := p.typeParams
	nextDims := map[string]bool{}
	nextTypes := map[string]ScalaTypeParamBound{}
	for k, v := range prevDims {
		nextDims[k] = v
	}
	for k, v := range prevTypes {
		nextTypes[k] = v
	}
	for _, tp := range tps {
		if nextDims[tp.Name] {
			return nil, fmt.Errorf("%s:%d:%d: parameter %q shadows outer symbolic dimension %q", p.label, tp.Line, tp.Col, tp.Name, tp.Name)
		}
		if _, exists := nextTypes[tp.Name]; exists {
			return nil, fmt.Errorf("%s:%d:%d: parameter %q shadows outer type parameter %q", p.label, tp.Line, tp.Col, tp.Name, tp.Name)
		}
		if tp.Bound == ScalaBoundDim {
			nextDims[tp.Name] = true
		} else {
			nextTypes[tp.Name] = tp.Bound
		}
	}
	p.dimParams = nextDims
	p.typeParams = nextTypes
	return func() {
		p.dimParams = prevDims
		p.typeParams = prevTypes
	}, nil
}

func (p *scalaLayParser) parseFile() (*rawScalaLayFile, error) {
	rf := &rawScalaLayFile{Label: p.label}
	p.skipSeps()

	if p.cur().Kind == sTokPackage {
		p.next()
		pkgPath, err := p.parsePackageQualIdent(true)
		if err != nil {
			return nil, err
		}
		rf.Package = pkgPath
		rf.HasPackage = true
		p.skipSeps()
	}

	for p.cur().Kind == sTokImport {
		imp, err := p.parseImportDecl()
		if err != nil {
			return nil, err
		}
		if imp.Kind == scalaImportAlias && imp.Alias != "" {
			p.pkgAliases[imp.Alias] = true
		}
		rf.Imports = append(rf.Imports, imp)
		p.skipSeps()
	}

	for p.cur().Kind != sTokEOF {
		tok := p.cur()
		switch tok.Kind {
		case sTokPackage:
			return nil, p.errAt(tok, "'package' declaration must appear at the very top of the file before imports and declarations")
		case sTokImport:
			return nil, p.errAt(tok, "'import' declarations must appear at the top of the file before top-level declarations")
		case sTokCase:
			cls, err := p.parseCaseClassDecl(false)
			if err != nil {
				return nil, err
			}
			rf.Classes = append(rf.Classes, cls)
		case sTokType:
			ta, err := p.parseTypeAliasDecl(false)
			if err != nil {
				return nil, err
			}
			rf.TypeAliases = append(rf.TypeAliases, ta)
		case sTokExtension:
			ext, err := p.parseExtensionDecl()
			if err != nil {
				return nil, err
			}
			rf.Extensions = append(rf.Extensions, ext)
		case sTokVal:
			cd, err := p.parseTopValDecl()
			if err != nil {
				return nil, err
			}
			rf.Consts = append(rf.Consts, cd)
		case sTokAnnot:
			startByte := tok.StartByte
			hasGrad := false
			gradRemat := false
			var renderSpec *RenderSpec
			for p.cur().Kind == sTokAnnot {
				at := p.cur()
				if at.Text == "synthesized" {
					return nil, p.errAt(at, "'@synthesized' blocks are inspection-only 'lam grad' output and cannot appear in source files")
				}
				switch at.Text {
				case "grad":
					if hasGrad {
						return nil, p.errAt(at, "duplicate '@grad' annotation")
					}
					hasGrad = true
					p.next()
					if p.cur().Kind == sTokLParen {
						p.next() // '('
						p.skipNLs()
						if p.cur().Kind == sTokRParen {
							return nil, p.errAt(p.cur(), "'@grad(...)' requires a mode argument (supported: '@grad(remat)', or bare '@grad')")
						}
						if p.cur().Kind != sTokIdent {
							return nil, p.errAt(p.cur(), "unknown '@grad' argument %q (supported: '@grad(remat)')", p.cur().Text)
						}
						modeTok := p.next()
						if modeTok.Text != "remat" {
							return nil, p.errAt(modeTok, "unknown '@grad' mode %q (supported: '@grad(remat)')", modeTok.Text)
						}
						p.skipNLs()
						if p.cur().Kind == sTokComma {
							return nil, p.errAt(p.cur(), "'@grad(remat)' takes no additional arguments")
						}
						if _, err := p.expect(sTokRParen, "')' closing '@grad(remat)'"); err != nil {
							return nil, err
						}
						gradRemat = true
					}
				case "render":
					if renderSpec != nil {
						return nil, p.errAt(at, "duplicate '@render' annotation")
					}
					rs, err := p.parseRenderAnnot()
					if err != nil {
						return nil, err
					}
					renderSpec = rs
				default:
					return nil, p.errAt(at, "unsupported annotation '@%s' in .lay file (supported: '@grad', '@render')", at.Text)
				}
				p.skipNLs()
			}
			isKernel := false
			if p.cur().Kind == sTokKernel {
				isKernel = true
				p.next()
				p.skipNLs()
			}
			if renderSpec != nil && !isKernel {
				return nil, p.errAt(p.cur(), "'@render' can only annotate a top-level 'kernel def' declaration")
			}
			if p.cur().Kind != sTokDef {
				return nil, p.errAt(p.cur(), "annotation can only precede a top-level 'def' or 'kernel def' declaration, got %q", p.cur().Text)
			}
			dd, err := p.parseDefDecl(hasGrad, isKernel, false, "", startByte)
			if err != nil {
				return nil, err
			}
			dd.GradRemat = gradRemat
			dd.Render = renderSpec
			rf.Defs = append(rf.Defs, dd)
		case sTokKernel:
			kTok := p.next()
			p.skipNLs()
			if p.cur().Kind != sTokDef {
				return nil, p.errAt(p.cur(), "expected 'def' after 'kernel', got %q", p.cur().Text)
			}
			dd, err := p.parseDefDecl(false, true, false, "", kTok.StartByte)
			if err != nil {
				return nil, err
			}
			rf.Defs = append(rf.Defs, dd)
		case sTokDef:
			dd, err := p.parseDefDecl(false, false, false, "", tok.StartByte)
			if err != nil {
				return nil, err
			}
			rf.Defs = append(rf.Defs, dd)
		case sTokGrad:
			gb, err := p.parseGradBlock()
			if err != nil {
				return nil, err
			}
			rf.GradBlocks = append(rf.GradBlocks, gb)
		default:
			if err := p.checkTargetedTokenDiag(tok); err != nil {
				return nil, err
			}
			return nil, p.errAt(tok, "expected top-level .lay declaration ('case class', 'type', 'extension', 'val', 'def', 'kernel def', or 'grad'), got %q", tok.Text)
		}
		p.skipSeps()
	}

	return rf, nil
}

func (p *scalaLayParser) parsePackageQualIdent(requireLower bool) (string, error) {
	var segs []string
	for {
		tok, err := p.expect(sTokIdent, "package identifier")
		if err != nil {
			return "", err
		}
		if requireLower && !isASCIILower(tok.Text[0]) {
			return "", p.errAt(tok, "package segment %q must use lowerCamelCase", tok.Text)
		}
		segs = append(segs, tok.Text)
		if p.cur().Kind != sTokDot {
			break
		}
		nextK := p.peek(1).Kind
		if nextK == sTokStar || nextK == sTokLBrace {
			break
		}
		p.next()
	}
	return strings.Join(segs, "."), nil
}

func (p *scalaLayParser) parseImportDecl() (scalaImport, error) {
	impTok, err := p.expect(sTokImport, "'import'")
	if err != nil {
		return scalaImport{}, err
	}
	pkgPath, err := p.parsePackageQualIdent(true)
	if err != nil {
		return scalaImport{}, err
	}
	imp := scalaImport{
		PackagePath: pkgPath,
		Kind:        scalaImportAlias,
		Line:        impTok.Line,
		Col:         impTok.Col,
	}
	if p.cur().Kind == sTokAs {
		p.next()
		alTok, err := p.expect(sTokIdent, "import alias identifier")
		if err != nil {
			return scalaImport{}, err
		}
		imp.Alias = alTok.Text
		return imp, nil
	}
	if p.cur().Kind == sTokDot {
		p.next()
		if p.cur().Kind == sTokStar {
			p.next()
			imp.Kind = scalaImportWildcard
			return imp, nil
		}
		if p.cur().Kind == sTokLBrace {
			p.next()
			imp.Kind = scalaImportSelective
			for {
				p.skipNLs()
				if p.cur().Kind == sTokRBrace {
					break
				}
				selTok := p.cur()
				selName, ok := p.tryConsumeImportMemberName()
				if !ok {
					return scalaImport{}, p.errAt(selTok, "expected imported member name inside '{ ... }', got %q", selTok.Text)
				}
				alias := ""
				if p.cur().Kind == sTokAs {
					p.next()
					if p.cur().Kind == sTokUnderscore {
						return scalaImport{}, p.errAt(p.cur(), "hiding imports ('as _') are not supported; list only the members you want to import")
					}
					alTok := p.cur()
					alName, ok := p.tryConsumeImportMemberName()
					if !ok {
						return scalaImport{}, p.errAt(alTok, "expected alias identifier after 'as', got %q", alTok.Text)
					}
					alias = alName
				}
				imp.Selectors = append(imp.Selectors, scalaImportSel{
					Name:  selName,
					Alias: alias,
					Line:  selTok.Line,
					Col:   selTok.Col,
				})
				p.skipNLs()
				if p.cur().Kind == sTokComma {
					p.next()
					continue
				}
				break
			}
			if _, err := p.expect(sTokRBrace, "'}' closing selective import"); err != nil {
				return scalaImport{}, err
			}
			if len(imp.Selectors) == 0 {
				return scalaImport{}, p.errAt(impTok, "selective import '{ ... }' must list at least one member")
			}
			return imp, nil
		}
		return scalaImport{}, p.errAt(p.cur(), "expected '*' or '{ ... }' after '.' in import declaration")
	}
	segs := strings.Split(pkgPath, ".")
	imp.Alias = segs[len(segs)-1]
	return imp, nil
}

func (p *scalaLayParser) tryConsumeImportMemberName() (string, bool) {
	tok := p.cur()
	if tok.Kind == sTokIdent {
		p.next()
		return tok.Text, true
	}
	if op, ok := scalaTokenOverloadOp(tok.Kind); ok {
		p.next()
		return op, true
	}
	return "", false
}

// parseTypeParamsOpt parses an optional `[TypeParam, ...]` clause (§3.1, §4.2).
func (p *scalaLayParser) parseTypeParamsOpt() ([]ScalaTypeParam, error) {
	if p.cur().Kind != sTokLBracket {
		return nil, nil
	}
	lbTok := p.next() // '['
	var params []ScalaTypeParam
	seen := map[string]bool{}
	for p.cur().Kind != sTokRBracket {
		tTok, err := p.expect(sTokIdent, "type or symbolic dimension parameter name")
		if err != nil {
			return nil, err
		}
		if !isASCIIUpper(tTok.Text[0]) {
			return nil, p.errAt(tTok, "type/dimension parameter %q must use UpperCamelCase (e.g. '[N]' or '[T: Float]')", tTok.Text)
		}
		if isForbiddenScalaTypeName(tTok.Text) {
			return nil, p.errAt(tTok, "type/dimension parameter %q collides with built-in Laminate type %q", tTok.Text, tTok.Text)
		}
		if seen[tTok.Text] {
			return nil, p.errAt(tTok, "duplicate type/dimension parameter %q", tTok.Text)
		}
		seen[tTok.Text] = true

		bound := ScalaBoundDim
		if p.cur().Kind == sTokColon {
			p.next() // ':'
			bTok, err := p.expect(sTokIdent, "type parameter bound ('Float' or 'Val')")
			if err != nil {
				return nil, err
			}
			switch bTok.Text {
			case "Float":
				bound = ScalaBoundFloat
			case "Val":
				bound = ScalaBoundVal
			default:
				return nil, p.errAt(bTok, "invalid type parameter bound %q on %q (only 'Float' and 'Val' bounds exist; write bare '[%s]' for an I32 symbolic runtime dimension)", bTok.Text, tTok.Text, tTok.Text)
			}
		}
		params = append(params, ScalaTypeParam{
			Name:  tTok.Text,
			Bound: bound,
			Line:  tTok.Line,
			Col:   tTok.Col,
		})
		if p.cur().Kind == sTokComma {
			p.next()
			continue
		}
		break
	}
	if _, err := p.expect(sTokRBracket, "']' closing type/dimension parameters"); err != nil {
		return nil, err
	}
	if len(params) == 0 {
		return nil, p.errAt(lbTok, "type/dimension parameter list '[...]' cannot be empty")
	}
	return params, nil
}

// parseTypeExpr parses a `.lay` `TypeExpr` (§3.1 lines 126–135).
func (p *scalaLayParser) parseTypeExpr() (ScalaTypeAst, error) {
	tok := p.cur()
	switch tok.Kind {
	case sTokLParen:
		p.next() // '('
		if p.cur().Kind == sTokRParen {
			return ScalaTypeAst{}, p.errAt(tok, "unit type '()' is not supported in Laminate")
		}
		first, err := p.parseTypeExpr()
		if err != nil {
			return ScalaTypeAst{}, err
		}
		if p.cur().Kind != sTokComma {
			if _, err := p.expect(sTokRParen, "')' closing parenthesized type"); err != nil {
				return ScalaTypeAst{}, err
			}
			return first, nil
		}
		elems := []ScalaTypeAst{first}
		for p.cur().Kind == sTokComma {
			p.next()
			if p.cur().Kind == sTokRParen {
				break
			}
			el, err := p.parseTypeExpr()
			if err != nil {
				return ScalaTypeAst{}, err
			}
			elems = append(elems, el)
		}
		if _, err := p.expect(sTokRParen, "')' closing tuple type"); err != nil {
			return ScalaTypeAst{}, err
		}
		if len(elems) < 2 {
			return ScalaTypeAst{}, p.errAt(tok, "tuple type requires at least 2 element types")
		}
		return ScalaTypeAst{
			Kind:  ScalaTypeTuple,
			Tuple: elems,
			Line:  tok.Line,
			Col:   tok.Col,
		}, nil

	case sTokIdent:
		var segs []string
		for {
			segTok, err := p.expect(sTokIdent, "type identifier")
			if err != nil {
				return ScalaTypeAst{}, err
			}
			segs = append(segs, segTok.Text)
			if p.cur().Kind != sTokDot {
				break
			}
			p.next() // '.'
		}
		lastSeg := segs[len(segs)-1]
		if !isASCIIUpper(lastSeg[0]) {
			return ScalaTypeAst{}, p.errAt(tok, "type name %q must end with an UpperCamelCase type identifier", strings.Join(segs, "."))
		}
		var args []ScalaTypeArg
		if p.cur().Kind == sTokLBracket {
			var err error
			args, err = p.parseTypeArgs()
			if err != nil {
				return ScalaTypeAst{}, err
			}
		}
		if p.cur().Kind == sTokFatArrow {
			return ScalaTypeAst{}, p.errAt(p.cur(), "function/closure types ('A => B') cannot appear in .lay type annotations (closures are compile-time-only combinator arguments)")
		}
		return ScalaTypeAst{
			Kind:     ScalaTypeQual,
			QualPath: segs,
			Args:     args,
			Line:     tok.Line,
			Col:      tok.Col,
		}, nil

	default:
		return ScalaTypeAst{}, p.errAt(tok, "expected .lay type expression, got %q", tok.Text)
	}
}

func (p *scalaLayParser) parseTypeArgs() ([]ScalaTypeArg, error) {
	lbTok, err := p.expect(sTokLBracket, "'['")
	if err != nil {
		return nil, err
	}
	var args []ScalaTypeArg
	for p.cur().Kind != sTokRBracket {
		argTok := p.cur()
		if argTok.Kind == sTokInt {
			p.next()
			v, err := strconv.Atoi(argTok.Text)
			if err != nil {
				return nil, p.errAt(argTok, "integer type/dimension argument %q overflows int", argTok.Text)
			}
			args = append(args, ScalaTypeArg{
				IsIntLit: true,
				IntVal:   v,
				Line:     argTok.Line,
				Col:      argTok.Col,
			})
		} else if argTok.Kind == sTokMinus && p.peek(1).Kind == sTokInt {
			p.next() // '-'
			numTok := p.next()
			v, err := strconv.Atoi("-" + numTok.Text)
			if err != nil {
				return nil, p.errAt(argTok, "integer type/dimension argument %q overflows int", "-"+numTok.Text)
			}
			args = append(args, ScalaTypeArg{
				IsIntLit: true,
				IntVal:   v,
				Line:     argTok.Line,
				Col:      argTok.Col,
			})
		} else {
			ty, err := p.parseTypeExpr()
			if err != nil {
				return nil, err
			}
			args = append(args, ScalaTypeArg{
				Type: ty,
				Line: argTok.Line,
				Col:  argTok.Col,
			})
		}
		if p.cur().Kind == sTokComma {
			p.next()
			continue
		}
		break
	}
	if _, err := p.expect(sTokRBracket, "']' closing type arguments"); err != nil {
		return nil, err
	}
	if len(args) == 0 {
		return nil, p.errAt(lbTok, "type argument list '[...]' cannot be empty")
	}
	return args, nil
}

func (p *scalaLayParser) parseTypedParamList(contextDesc string, seen map[string]bool) ([]ScalaTypedParam, error) {
	if _, err := p.expect(sTokLParen, "'('"); err != nil {
		return nil, err
	}
	var params []ScalaTypedParam
	for p.cur().Kind != sTokRParen {
		fTok := p.cur()
		if fTok.Kind == sTokVal || fTok.Kind == sTokVar {
			return nil, p.errAt(fTok, "%s parameters/fields are immutable by default; omit %q before name", contextDesc, fTok.Text)
		}
		fTok, err := p.expect(sTokIdent, contextDesc+" name")
		if err != nil {
			return nil, err
		}
		if !isASCIILower(fTok.Text[0]) || isReservedScalaIdent(fTok.Text) {
			return nil, p.errAt(fTok, "%s %q must be a non-reserved lowerCamelCase identifier", contextDesc, fTok.Text)
		}
		if p.cur().Kind != sTokColon {
			return nil, p.errAt(p.cur(), "%s %q in .lay requires a ': Type' annotation", contextDesc, fTok.Text)
		}
		p.next() // ':'
		ty, err := p.parseTypeExpr()
		if err != nil {
			return nil, err
		}
		if seen[fTok.Text] {
			return nil, p.errAt(fTok, "duplicate %s %q", contextDesc, fTok.Text)
		}
		seen[fTok.Text] = true
		params = append(params, ScalaTypedParam{
			Name: fTok.Text,
			Type: ty,
			Line: fTok.Line,
			Col:  fTok.Col,
		})
		if p.cur().Kind == sTokComma {
			p.next()
			continue
		}
		break
	}
	if _, err := p.expect(sTokRParen, "')'"); err != nil {
		return nil, err
	}
	return params, nil
}

func (p *scalaLayParser) parseTypeAliasDecl(allowTapeName bool) (scalaLayTypeAlias, error) {
	tyTok, err := p.expect(sTokType, "'type'")
	if err != nil {
		return scalaLayTypeAlias{}, err
	}
	nameTok, err := p.expect(sTokIdent, "type alias name")
	if err != nil {
		return scalaLayTypeAlias{}, err
	}
	if !isASCIIUpper(nameTok.Text[0]) {
		return scalaLayTypeAlias{}, p.errAt(nameTok, "type alias name %q must use UpperCamelCase", nameTok.Text)
	}
	if !allowTapeName && isForbiddenScalaTypeName(nameTok.Text) {
		return scalaLayTypeAlias{}, p.errAt(nameTok, "type alias name %q collides with a built-in Laminate type", nameTok.Text)
	}
	tps, err := p.parseTypeParamsOpt()
	if err != nil {
		return scalaLayTypeAlias{}, err
	}
	restore, err := p.pushTypeParams(tps)
	if err != nil {
		return scalaLayTypeAlias{}, err
	}
	defer restore()

	if _, err := p.expect(sTokEq, "'=' in type alias declaration"); err != nil {
		return scalaLayTypeAlias{}, err
	}
	target, err := p.parseTypeExpr()
	if err != nil {
		return scalaLayTypeAlias{}, err
	}
	return scalaLayTypeAlias{
		Name:       nameTok.Text,
		TypeParams: tps,
		Target:     target,
		File:       p.label,
		Line:       tyTok.Line,
		Col:        tyTok.Col,
	}, nil
}

func (p *scalaLayParser) parseCaseClassDecl(allowEmptyGrad bool) (scalaLayClassDecl, error) {
	caseTok, err := p.expect(sTokCase, "'case'")
	if err != nil {
		return scalaLayClassDecl{}, err
	}
	if p.cur().Kind != sTokClass {
		return scalaLayClassDecl{}, p.errAt(p.cur(), "pattern 'case' is not supported in Laminate; expected 'case class UpperIdent(...)'")
	}
	p.next() // 'class'

	nameTok, err := p.expect(sTokIdent, "case class name")
	if err != nil {
		return scalaLayClassDecl{}, err
	}
	if !isASCIIUpper(nameTok.Text[0]) {
		return scalaLayClassDecl{}, p.errAt(nameTok, "case class name %q must use UpperCamelCase", nameTok.Text)
	}
	if !allowEmptyGrad && isForbiddenScalaTypeName(nameTok.Text) {
		return scalaLayClassDecl{}, p.errAt(nameTok, "case class name %q collides with a built-in Laminate type/module", nameTok.Text)
	}
	if IsReservedGradShapeName(nameTok.Text) {
		return scalaLayClassDecl{}, p.errAt(nameTok, "case class name %q uses a reserved AD suffix", nameTok.Text)
	}

	tps, err := p.parseTypeParamsOpt()
	if err != nil {
		return scalaLayClassDecl{}, err
	}
	restore, err := p.pushTypeParams(tps)
	if err != nil {
		return scalaLayClassDecl{}, err
	}
	defer restore()

	fieldSet := map[string]bool{}
	fields, err := p.parseTypedParamList("case class field", fieldSet)
	if err != nil {
		return scalaLayClassDecl{}, err
	}
	for _, f := range fields {
		if IsScalaBuiltinMethodOnReceiver(nameTok.Text, f.Name) || IsReservedScalaSlotName(f.Name) {
			return scalaLayClassDecl{}, fmt.Errorf("%s:%d:%d: case class field name %q is reserved", p.label, f.Line, f.Col, f.Name)
		}
	}
	if len(fields) == 0 && !allowEmptyGrad {
		return scalaLayClassDecl{}, p.errAt(nameTok, "case class %s must declare at least one field", nameTok.Text)
	}

	endByte := p.peek(-1).EndByte
	var methods []scalaLayDefDecl

	savePos := p.pos
	p.skipNLs()
	if p.cur().Kind == sTokLBrace {
		p.next() // '{'
		p.skipSeps()
		methodArs, scanErr := p.prescanClassBodyMethodArities()
		if scanErr != nil {
			return scalaLayClassDecl{}, scanErr
		}
		p.inInstance = true
		p.extRecvParam = ""
		p.classFields = fieldSet
		p.classMethodArs = methodArs
		defer func() {
			p.inInstance = false
			p.classFields = nil
			p.classMethodArs = nil
		}()

		for p.cur().Kind != sTokRBrace && p.cur().Kind != sTokEOF {
			if err := p.checkTargetedTokenDiag(p.cur()); err != nil {
				return scalaLayClassDecl{}, err
			}
			if p.cur().Kind == sTokKernel {
				return scalaLayClassDecl{}, p.errAt(p.cur(), "'kernel def' must be a top-level declaration, not nested inside 'case class %s'", nameTok.Text)
			}
			if p.cur().Kind == sTokAnnot && p.cur().Text == "grad" {
				return scalaLayClassDecl{}, p.errAt(p.cur(), "'@grad' can only annotate top-level 'def' or 'kernel def' declarations")
			}
			if p.cur().Kind != sTokDef {
				return scalaLayClassDecl{}, p.errAt(p.cur(), "only 'def' method declarations are allowed inside a .lay case class body, got %q", p.cur().Text)
			}
			md, err := p.parseDefDecl(false, false, true, nameTok.Text, p.cur().StartByte)
			if err != nil {
				return scalaLayClassDecl{}, err
			}
			if fieldSet[md.Name] {
				return scalaLayClassDecl{}, p.errAt(nameTok, "method %q in case class %s collides with field %q", md.Name, nameTok.Text, md.Name)
			}
			methods = append(methods, md)
			p.skipSeps()
		}
		rbTok, err := p.expect(sTokRBrace, "'}' closing case class body")
		if err != nil {
			return scalaLayClassDecl{}, err
		}
		endByte = rbTok.EndByte
	} else {
		p.pos = savePos
	}

	return scalaLayClassDecl{
		Name:       nameTok.Text,
		TypeParams: tps,
		Fields:     fields,
		Methods:    methods,
		File:       p.label,
		Line:       caseTok.Line,
		Col:        caseTok.Col,
		StartByte:  caseTok.StartByte,
		EndByte:    endByte,
	}, nil
}

func (p *scalaLayParser) prescanClassBodyMethodArities() (map[string][]int, error) {
	saved := p.pos
	defer func() { p.pos = saved }()

	res := map[string][]int{}
	depth := 1
	for p.pos < len(p.toks) && depth > 0 {
		tok := p.cur()
		if tok.Kind == sTokEOF {
			break
		}
		if tok.Kind == sTokLBrace {
			depth++
			p.next()
			continue
		}
		if tok.Kind == sTokRBrace {
			depth--
			if depth == 0 {
				break
			}
			p.next()
			continue
		}
		if depth == 1 && tok.Kind == sTokDef {
			p.next()
			name, _, err := p.parseDefName()
			if err != nil {
				return nil, err
			}
			if p.cur().Kind == sTokLBracket {
				bDepth := 1
				p.next()
				for p.cur().Kind != sTokEOF && bDepth > 0 {
					if p.cur().Kind == sTokLBracket {
						bDepth++
					} else if p.cur().Kind == sTokRBracket {
						bDepth--
					}
					p.next()
				}
			}
			var ars []int
			for p.cur().Kind == sTokLParen {
				pDepth := 1
				p.next()
				cnt := 0
				hasParam := false
				for p.cur().Kind != sTokEOF && pDepth > 0 {
					if p.cur().Kind == sTokLParen {
						pDepth++
					} else if p.cur().Kind == sTokRParen {
						pDepth--
						if pDepth == 0 {
							if hasParam {
								cnt++
							}
							p.next()
							break
						}
					} else if pDepth == 1 && p.cur().Kind == sTokComma {
						if hasParam {
							cnt++
							hasParam = false
						}
					} else if pDepth == 1 && p.cur().Kind != sTokNL {
						hasParam = true
					}
					p.next()
				}
				ars = append(ars, cnt)
			}
			res[name] = ars
			continue
		}
		p.next()
	}
	return res, nil
}

func (p *scalaLayParser) parseExtensionDecl() (scalaLayExtDecl, error) {
	extTok, err := p.expect(sTokExtension, "'extension'")
	if err != nil {
		return scalaLayExtDecl{}, err
	}
	tps, err := p.parseTypeParamsOpt()
	if err != nil {
		return scalaLayExtDecl{}, err
	}
	restore, err := p.pushTypeParams(tps)
	if err != nil {
		return scalaLayExtDecl{}, err
	}
	defer restore()

	if _, err := p.expect(sTokLParen, "'(' after 'extension'"); err != nil {
		return scalaLayExtDecl{}, err
	}
	recvVarTok, err := p.expect(sTokIdent, "extension receiver parameter name")
	if err != nil {
		return scalaLayExtDecl{}, err
	}
	if !isASCIILower(recvVarTok.Text[0]) || isReservedScalaIdent(recvVarTok.Text) {
		return scalaLayExtDecl{}, p.errAt(recvVarTok, "extension receiver parameter %q must be a lowerCamelCase variable name", recvVarTok.Text)
	}
	if p.cur().Kind != sTokColon {
		return scalaLayExtDecl{}, p.errAt(p.cur(), "'extension (%s)' in .lay requires a ': Type' receiver annotation", recvVarTok.Text)
	}
	p.next() // ':'
	recvType, err := p.parseTypeExpr()
	if err != nil {
		return scalaLayExtDecl{}, err
	}
	if _, err := p.expect(sTokRParen, "')' closing extension receiver"); err != nil {
		return scalaLayExtDecl{}, err
	}

	p.skipNLs()
	if _, err := p.expect(sTokLBrace, "'{' opening extension body"); err != nil {
		return scalaLayExtDecl{}, err
	}
	p.skipSeps()

	p.inInstance = true
	p.extRecvParam = recvVarTok.Text
	p.classFields = nil
	p.classMethodArs = nil
	defer func() {
		p.inInstance = false
		p.extRecvParam = ""
	}()

	var methods []scalaLayDefDecl
	for p.cur().Kind != sTokRBrace && p.cur().Kind != sTokEOF {
		if err := p.checkTargetedTokenDiag(p.cur()); err != nil {
			return scalaLayExtDecl{}, err
		}
		if p.cur().Kind == sTokKernel {
			return scalaLayExtDecl{}, p.errAt(p.cur(), "'kernel def' must be a top-level declaration, not nested inside an 'extension'")
		}
		if p.cur().Kind == sTokAnnot && p.cur().Text == "grad" {
			return scalaLayExtDecl{}, p.errAt(p.cur(), "'@grad' can only annotate top-level 'def' or 'kernel def' declarations")
		}
		if p.cur().Kind != sTokDef {
			return scalaLayExtDecl{}, p.errAt(p.cur(), "only 'def' method declarations are allowed inside an 'extension' block, got %q", p.cur().Text)
		}
		md, err := p.parseDefDecl(false, false, true, recvType.Format(), p.cur().StartByte)
		if err != nil {
			return scalaLayExtDecl{}, err
		}
		methods = append(methods, md)
		p.skipSeps()
	}
	if _, err := p.expect(sTokRBrace, "'}' closing extension body"); err != nil {
		return scalaLayExtDecl{}, err
	}
	if len(methods) == 0 {
		return scalaLayExtDecl{}, p.errAt(extTok, "'extension' block must declare at least one 'def' method")
	}
	return scalaLayExtDecl{
		TypeParams: tps,
		RecvParam:  recvVarTok.Text,
		RecvType:   recvType,
		Methods:    methods,
		File:       p.label,
		Line:       extTok.Line,
		Col:        extTok.Col,
	}, nil
}

func (p *scalaLayParser) parseTopValDecl() (scalaLayConstDecl, error) {
	valTok, err := p.expect(sTokVal, "'val'")
	if err != nil {
		return scalaLayConstDecl{}, err
	}
	if p.cur().Kind == sTokLParen || p.cur().Kind == sTokUnderscore {
		return scalaLayConstDecl{}, p.errAt(p.cur(), "top-level 'val' constant must bind a single UpperCamelCase identifier (e.g. 'val Tol: F64 = 1e-12')")
	}
	nameTok, err := p.expect(sTokIdent, "top-level constant name")
	if err != nil {
		return scalaLayConstDecl{}, err
	}
	if !isASCIIUpper(nameTok.Text[0]) {
		return scalaLayConstDecl{}, p.errAt(nameTok, "top-level 'val' constant %q must use UpperCamelCase (e.g. 'val %s%s = ...')",
			nameTok.Text, strings.ToUpper(nameTok.Text[:1]), nameTok.Text[1:])
	}
	if isForbiddenScalaTypeName(nameTok.Text) {
		return scalaLayConstDecl{}, p.errAt(nameTok, "top-level constant name %q collides with a built-in Laminate type/module", nameTok.Text)
	}

	var typeAnn *ScalaTypeAst
	if p.cur().Kind == sTokColon {
		p.next()
		ty, err := p.parseTypeExpr()
		if err != nil {
			return scalaLayConstDecl{}, err
		}
		typeAnn = &ty
	}
	if _, err := p.expect(sTokEq, "'=' in top-level 'val' declaration"); err != nil {
		return scalaLayConstDecl{}, err
	}

	scope := map[string]string{}
	used := map[string]bool{}
	valExpr, lifted, err := p.parseExprInScope(scope, used, nil)
	if err != nil {
		return scalaLayConstDecl{}, err
	}
	if len(lifted.Assigns) > 0 {
		lifted.Result = valExpr
		blk := Expr{Kind: ExprBlock, BlockBody: &lifted, File: p.label, Line: valTok.Line, Col: valTok.Col}
		valExpr = MakePrimSend(DialectScala, OpApplyQuot, &blk)
	}
	return scalaLayConstDecl{
		Name:      nameTok.Text,
		TypeAnn:   typeAnn,
		Value:     valExpr,
		File:      p.label,
		Line:      valTok.Line,
		Col:       valTok.Col,
		StartByte: valTok.StartByte,
		EndByte:   p.cur().StartByte,
	}, nil
}

func (p *scalaLayParser) parseDefName() (string, scalaToken, error) {
	tok := p.cur()
	if tok.Kind == sTokIdent {
		if tok.Text == "unary_-" {
			p.next()
			return "unary_-", tok, nil
		}
		if !isASCIILower(tok.Text[0]) {
			return "", tok, p.errAt(tok, "function/method name %q must use lowerCamelCase", tok.Text)
		}
		if isReservedScalaIdent(tok.Text) {
			return "", tok, p.errAt(tok, "function/method name %q is reserved", tok.Text)
		}
		p.next()
		return tok.Text, tok, nil
	}
	if op, ok := scalaTokenOverloadOp(tok.Kind); ok {
		p.next()
		return op, tok, nil
	}
	if tok.Kind == sTokBang || tok.Kind == sTokAndAnd || tok.Kind == sTokOrOr || tok.Kind == sTokUntil {
		return "", tok, p.errAt(tok, "operator %q cannot be overloaded in Laminate (overloadable operators: + - * / %% == != < <= > >= unary_-)", tok.Text)
	}
	return "", tok, p.errAt(tok, "expected method or function name after 'def', got %q", tok.Text)
}

func (p *scalaLayParser) parseDefDecl(hasGrad, isKernel, isInstance bool, receiver string, startByte int) (scalaLayDefDecl, error) {
	return p.parseDefDeclFull(hasGrad, isKernel, isInstance, false, receiver, startByte)
}

func (p *scalaLayParser) parseDefDeclInGradBlock(isKernel bool, startByte int) (scalaLayDefDecl, error) {
	return p.parseDefDeclFull(false, isKernel, false, true, "", startByte)
}

func (p *scalaLayParser) parseDefDeclFull(hasGrad, isKernel, isInstance, inGradBlock bool, receiver string, startByte int) (scalaLayDefDecl, error) {
	defTok, err := p.expect(sTokDef, "'def'")
	if err != nil {
		return scalaLayDefDecl{}, err
	}
	name, nameTok, err := p.parseDefName()
	if err != nil {
		return scalaLayDefDecl{}, err
	}
	if !isInstance && IsScalaOverloadableOperator(name) {
		return scalaLayDefDecl{}, p.errAt(nameTok, "operator 'def %s' must be declared inside a 'case class' or 'extension' block, not as a top-level function", name)
	}
	if isKernel && IsScalaOverloadableOperator(name) {
		return scalaLayDefDecl{}, p.errAt(nameTok, "'kernel def' cannot use operator name %q", name)
	}

	tps, err := p.parseTypeParamsOpt()
	if err != nil {
		return scalaLayDefDecl{}, err
	}
	restore, err := p.pushTypeParams(tps)
	if err != nil {
		return scalaLayDefDecl{}, err
	}
	defer restore()

	var clauses [][]ScalaTypedParam
	paramSet := map[string]bool{}
	for p.cur().Kind == sTokLParen {
		cl, err := p.parseTypedParamList("parameter", paramSet)
		if err != nil {
			return scalaLayDefDecl{}, err
		}
		for _, par := range cl {
			if isInstance && p.extRecvParam != "" && par.Name == p.extRecvParam {
				return scalaLayDefDecl{}, fmt.Errorf("%s:%d:%d: parameter %q shadows extension receiver parameter %q", p.label, par.Line, par.Col, par.Name, p.extRecvParam)
			}
			if hasGrad && isKernel && par.Name == "dOut" {
				return scalaLayDefDecl{}, fmt.Errorf("%s:%d:%d: parameter name 'dOut' is reserved on '@grad kernel def %s' (used by synthesized '.vjp(..., dOut = ...)' / Swift 'dOut:' label)", p.label, par.Line, par.Col, name)
			}
		}
		clauses = append(clauses, cl)
	}

	if isKernel && len(clauses) == 0 {
		return scalaLayDefDecl{}, p.errAt(nameTok, "'kernel def %s' requires a parameter list '(...)'", name)
	}
	if isKernel && len(clauses) > 1 && !(inGradBlock && name == "vjp") {
		return scalaLayDefDecl{}, p.errAt(nameTok, "'kernel def %s' must declare a single parameter list '(...)', got %d clauses", name, len(clauses))
	}
	totalParams := 0
	for _, cl := range clauses {
		totalParams += len(cl)
	}
	if name == "unary_-" && totalParams != 0 {
		return scalaLayDefDecl{}, p.errAt(nameTok, "'def unary_-' cannot take parameters")
	}
	if IsScalaOverloadableOperator(name) && name != "unary_-" && totalParams != 1 {
		return scalaLayDefDecl{}, p.errAt(nameTok, "binary operator 'def %s' must declare exactly 1 parameter, got %d", name, totalParams)
	}

	if p.cur().Kind != sTokColon {
		return scalaLayDefDecl{}, p.errAt(p.cur(), "'def %s' in .lay requires an explicit ': ReturnType' annotation", name)
	}
	p.next() // ':'
	retType, err := p.parseTypeExpr()
	if err != nil {
		return scalaLayDefDecl{}, err
	}
	if _, err := p.expect(sTokEq, "'=' in 'def' declaration"); err != nil {
		return scalaLayDefDecl{}, err
	}

	scope := make(map[string]string, totalParams+len(p.dimParams))
	used := make(map[string]bool, totalParams+len(p.dimParams)+2)
	// First-class I32 symbolic runtime dimension witnesses (`[M, N]` -> in-scope `I32` values `M`, `N`):
	for dp := range p.dimParams {
		scope[dp] = dp
		used[dp] = true
	}
	if isInstance && p.extRecvParam != "" {
		used[p.extRecvParam] = true
	}
	for _, cl := range clauses {
		for _, par := range cl {
			scope[par.Name] = par.Name
			used[par.Name] = true
		}
	}

	body, err := p.parseDefBody(scope, used)
	if err != nil {
		return scalaLayDefDecl{}, err
	}

	return scalaLayDefDecl{
		HasGrad:    hasGrad,
		IsKernel:   isKernel,
		IsInstance: isInstance,
		Receiver:   receiver,
		Name:       name,
		TypeParams: tps,
		Clauses:    clauses,
		ReturnType: retType,
		Body:       body,
		File:       p.label,
		Line:       defTok.Line,
		Col:        defTok.Col,
		StartByte:  startByte,
		EndByte:    p.cur().StartByte,
	}, nil
}

func (p *scalaLayParser) parseRenderFieldPath() (string, error) {
	first, err := p.expect(sTokIdent, "parameter name in '@render' field path")
	if err != nil {
		return "", err
	}
	parts := []string{first.Text}
	for p.cur().Kind == sTokDot {
		p.next()
		seg, err := p.expect(sTokIdent, "field name after '.' in '@render' field path")
		if err != nil {
			return "", err
		}
		parts = append(parts, seg.Text)
	}
	return strings.Join(parts, "."), nil
}

func (p *scalaLayParser) parseRenderToneMap() (*RenderToneMap, error) {
	id, err := p.expect(sTokIdent, "toneMap curve ('None' or 'AcesNarkowicz')")
	if err != nil {
		return nil, err
	}
	switch id.Text {
	case "None":
		return &RenderToneMap{Curve: "none"}, nil
	case "AcesNarkowicz":
		exp := 1.0
		if p.cur().Kind == sTokLParen {
			p.next()
			p.skipNLs()
			if p.cur().Kind != sTokRParen {
				k, err := p.expect(sTokIdent, "'exposure' argument in AcesNarkowicz(...)")
				if err != nil {
					return nil, err
				}
				if k.Text != "exposure" {
					return nil, p.errAt(k, "unknown AcesNarkowicz parameter %q (expected 'exposure')", k.Text)
				}
				if _, err := p.expect(sTokEq, "'=' after 'exposure'"); err != nil {
					return nil, err
				}
				valTok := p.cur()
				if valTok.Kind != sTokFloat && valTok.Kind != sTokInt {
					return nil, p.errAt(valTok, "expected numeric literal for AcesNarkowicz exposure, got %q", valTok.Text)
				}
				p.next()
				v, perr := strconv.ParseFloat(valTok.Text, 64)
				if perr != nil || v <= 0 {
					return nil, p.errAt(valTok, "AcesNarkowicz exposure must be a positive number, got %q", valTok.Text)
				}
				exp = v
				p.skipNLs()
				if p.cur().Kind == sTokComma {
					p.next()
					p.skipNLs()
				}
			}
			if _, err := p.expect(sTokRParen, "')' closing AcesNarkowicz(...)"); err != nil {
				return nil, err
			}
		}
		return &RenderToneMap{Curve: "aces-narkowicz", Exposure: exp}, nil
	default:
		return nil, p.errAt(id, "unsupported '@render' toneMap %q (expected 'None' or 'AcesNarkowicz')", id.Text)
	}
}

func (p *scalaLayParser) parseRenderAnnot() (*RenderSpec, error) {
	atTok := p.next() // '@render'
	if _, err := p.expect(sTokLParen, "'(' after '@render'"); err != nil {
		return nil, err
	}
	spec := &RenderSpec{Line: atTok.Line, Col: atTok.Col}
	seen := map[string]bool{}
	p.skipNLs()
	for p.cur().Kind != sTokRParen && p.cur().Kind != sTokEOF {
		keyTok, err := p.expect(sTokIdent, "named argument in '@render(...)'")
		if err != nil {
			return nil, err
		}
		if seen[keyTok.Text] {
			return nil, p.errAt(keyTok, "duplicate '@render' argument %q", keyTok.Text)
		}
		seen[keyTok.Text] = true
		if _, err := p.expect(sTokEq, "'=' after '@render' argument "+keyTok.Text); err != nil {
			return nil, err
		}
		switch keyTok.Text {
		case "width":
			path, err := p.parseRenderFieldPath()
			if err != nil {
				return nil, err
			}
			spec.WidthPath = path
		case "height":
			path, err := p.parseRenderFieldPath()
			if err != nil {
				return nil, err
			}
			spec.HeightPath = path
		case "format":
			ft, err := p.expect(sTokIdent, "pixel format ('RGB32F' or 'RGBA32F')")
			if err != nil {
				return nil, err
			}
			switch ft.Text {
			case "RGB32F":
				spec.Format = "rgb32f"
			case "RGBA32F":
				spec.Format = "rgba32f"
			default:
				return nil, p.errAt(ft, "unsupported '@render' format %q (expected 'RGB32F' or 'RGBA32F')", ft.Text)
			}
		case "jitter":
			if _, err := p.expect(sTokLParen, "'(' starting jitter pair '(jitterX, jitterY)'"); err != nil {
				return nil, err
			}
			p.skipNLs()
			jx, err := p.parseRenderFieldPath()
			if err != nil {
				return nil, err
			}
			p.skipNLs()
			if _, err := p.expect(sTokComma, "',' in jitter pair"); err != nil {
				return nil, err
			}
			p.skipNLs()
			jy, err := p.parseRenderFieldPath()
			if err != nil {
				return nil, err
			}
			p.skipNLs()
			if _, err := p.expect(sTokRParen, "')' closing jitter pair"); err != nil {
				return nil, err
			}
			spec.JitterXPath = jx
			spec.JitterYPath = jy
		case "outputLinear":
			path, err := p.parseRenderFieldPath()
			if err != nil {
				return nil, err
			}
			spec.OutputLinearPath = path
		case "toneMap":
			tm, err := p.parseRenderToneMap()
			if err != nil {
				return nil, err
			}
			spec.ToneMap = tm
		default:
			return nil, p.errAt(keyTok, "unknown '@render' argument %q (supported: width, height, format, jitter, outputLinear, toneMap)", keyTok.Text)
		}
		p.skipNLs()
		if p.cur().Kind == sTokComma {
			p.next()
			p.skipNLs()
		} else {
			break
		}
	}
	if _, err := p.expect(sTokRParen, "')' closing '@render(...)'"); err != nil {
		return nil, err
	}
	if spec.WidthPath == "" {
		return nil, p.errAt(atTok, "'@render' requires 'width = <path>'")
	}
	if spec.HeightPath == "" {
		return nil, p.errAt(atTok, "'@render' requires 'height = <path>'")
	}
	if spec.Format == "" {
		return nil, p.errAt(atTok, "'@render' requires 'format = RGB32F | RGBA32F'")
	}
	return spec, nil
}

func (p *scalaLayParser) parseGradBlock() (scalaLayGradBlock, error) {
	gradTok, err := p.expect(sTokGrad, "'grad'")
	if err != nil {
		return scalaLayGradBlock{}, err
	}
	targetTok, err := p.expect(sTokIdent, "target function name after 'grad'")
	if err != nil {
		return scalaLayGradBlock{}, err
	}
	if !isASCIILower(targetTok.Text[0]) {
		return scalaLayGradBlock{}, p.errAt(targetTok, "'grad' block target %q must name a same-file lowerCamelCase '@grad def' or '@grad kernel def'", targetTok.Text)
	}
	tps, err := p.parseTypeParamsOpt()
	if err != nil {
		return scalaLayGradBlock{}, err
	}
	restore, err := p.pushTypeParams(tps)
	if err != nil {
		return scalaLayGradBlock{}, err
	}
	defer restore()

	p.skipNLs()
	if _, err := p.expect(sTokLBrace, "'{' opening 'grad' block"); err != nil {
		return scalaLayGradBlock{}, err
	}
	p.skipSeps()

	gb := scalaLayGradBlock{
		TargetName: targetTok.Text,
		TypeParams: tps,
		File:       p.label,
		Line:       gradTok.Line,
		Col:        gradTok.Col,
		StartByte:  gradTok.StartByte,
	}

	for p.cur().Kind != sTokRBrace && p.cur().Kind != sTokEOF {
		tok := p.cur()
		switch tok.Kind {
		case sTokOpaque:
			p.next() // 'opaque'
			if p.cur().Kind != sTokType {
				return scalaLayGradBlock{}, p.errAt(p.cur(), "expected 'type Tape = ...' after 'opaque'")
			}
			ta, err := p.parseTypeAliasDecl(true)
			if err != nil {
				return scalaLayGradBlock{}, err
			}
			if ta.Name != "Tape" {
				return scalaLayGradBlock{}, p.errAt(tok, "custom 'grad' block opaque type must be named 'Tape', got %q", ta.Name)
			}
			if gb.TapeAlias != nil {
				return scalaLayGradBlock{}, p.errAt(tok, "duplicate 'opaque type Tape' in 'grad %s'", gb.TargetName)
			}
			gb.TapeAlias = &ta

		case sTokCase:
			cls, err := p.parseCaseClassDecl(true)
			if err != nil {
				return scalaLayGradBlock{}, err
			}
			if cls.Name != "Grad" {
				return scalaLayGradBlock{}, p.errAt(tok, "custom 'grad' block case class must be named 'Grad', got %q", cls.Name)
			}
			if gb.GradClass != nil {
				return scalaLayGradBlock{}, p.errAt(tok, "duplicate 'case class Grad' in 'grad %s'", gb.TargetName)
			}
			gb.GradClass = &cls

		case sTokKernel:
			kTok := p.next()
			p.skipNLs()
			if p.cur().Kind != sTokDef {
				return scalaLayGradBlock{}, p.errAt(p.cur(), "expected 'def' after 'kernel' inside 'grad %s'", gb.TargetName)
			}
			dd, err := p.parseDefDeclInGradBlock(true, kTok.StartByte)
			if err != nil {
				return scalaLayGradBlock{}, err
			}
			gb.Methods = append(gb.Methods, dd)

		case sTokDef:
			dd, err := p.parseDefDeclInGradBlock(false, tok.StartByte)
			if err != nil {
				return scalaLayGradBlock{}, err
			}
			gb.Methods = append(gb.Methods, dd)

		default:
			if err := p.checkTargetedTokenDiag(tok); err != nil {
				return scalaLayGradBlock{}, err
			}
			return scalaLayGradBlock{}, p.errAt(tok, "unexpected declaration %q inside 'grad %s' (expected 'opaque type Tape', 'case class Grad', or 'def fwd/bwd/vjp')", tok.Text, gb.TargetName)
		}
		p.skipSeps()
	}

	rbTok, err := p.expect(sTokRBrace, "'}' closing 'grad' block")
	if err != nil {
		return scalaLayGradBlock{}, err
	}
	gb.EndByte = rbTok.EndByte
	return gb, nil
}

// =============================================================================
// Shared Braced Block, Pattern, Lambda, & Expression Grammar (`.lay` Mode)
// =============================================================================

func (p *scalaLayParser) parseDefBody(scope map[string]string, used map[string]bool) (Body, error) {
	if p.cur().Kind == sTokLBrace && !p.looksLikeBlockLambdaAtLBrace() {
		return p.parseBracedBody(scope, used)
	}
	var sink Body
	res, _, err := p.parseExprInScope(scope, used, &sink)
	if err != nil {
		return Body{}, err
	}
	sink.Result = res
	return sink, nil
}

func (p *scalaLayParser) looksLikeBlockLambdaAtLBrace() bool {
	if p.cur().Kind != sTokLBrace {
		return false
	}
	k1 := p.peek(1).Kind
	if (k1 == sTokIdent || k1 == sTokUnderscore) && p.peek(2).Kind == sTokFatArrow {
		return true
	}
	if k1 == sTokLParen {
		if closeIdx, ok := p.findMatchingRParen(p.pos + 1); ok {
			if closeIdx+1 < len(p.toks) && p.toks[closeIdx+1].Kind == sTokFatArrow {
				return true
			}
		}
	}
	return false
}

func (p *scalaLayParser) findMatchingRParen(openIdx int) (int, bool) {
	if openIdx >= len(p.toks) || p.toks[openIdx].Kind != sTokLParen {
		return 0, false
	}
	depth := 1
	for i := openIdx + 1; i < len(p.toks); i++ {
		switch p.toks[i].Kind {
		case sTokLParen:
			depth++
		case sTokRParen:
			depth--
			if depth == 0 {
				return i, true
			}
		case sTokLBrace, sTokRBrace, sTokEOF:
			return 0, false
		}
	}
	return 0, false
}

func (p *scalaLayParser) parseBracedBody(outerScope map[string]string, used map[string]bool) (Body, error) {
	lbTok, err := p.expect(sTokLBrace, "'{'")
	if err != nil {
		return Body{}, err
	}
	scope := cloneStringMap(outerScope)
	var body Body
	p.skipSeps()
	if p.cur().Kind == sTokRBrace {
		return Body{}, p.errAt(lbTok, "empty '{ }' block is not allowed; every block must end with a result expression")
	}

	for {
		if err := p.checkTargetedTokenDiag(p.cur()); err != nil {
			return Body{}, err
		}
		if p.cur().Kind == sTokVal {
			valTok := p.next()
			pat, err := p.parsePattern()
			if err != nil {
				return Body{}, err
			}
			var typeAnn *ScalaTypeAst
			if p.cur().Kind == sTokColon {
				p.next()
				ty, err := p.parseTypeExpr()
				if err != nil {
					return Body{}, err
				}
				typeAnn = &ty
			}
			if _, err := p.expect(sTokEq, "'=' after 'val' pattern"); err != nil {
				return Body{}, err
			}
			rhs, _, err := p.parseExprInScope(scope, used, &body)
			if err != nil {
				return Body{}, err
			}
			p.bindPatternIntoBody(&body, pat, rhs, typeAnn, scope, used)
			if p.cur().Kind == sTokRBrace {
				return Body{}, p.errAt(valTok, "block cannot end with a 'val' binding; add a final result expression before '}'")
			}
			if p.cur().Kind != sTokNL && p.cur().Kind != sTokSemi {
				return Body{}, p.errAt(p.cur(), "expected newline or ';' after 'val' binding, got %q", p.cur().Text)
			}
			p.skipSeps()
			if p.cur().Kind == sTokRBrace {
				return Body{}, p.errAt(valTok, "block cannot end with a 'val' binding; add a final result expression before '}'")
			}
			continue
		}

		resExpr, _, err := p.parseExprInScope(scope, used, &body)
		if err != nil {
			return Body{}, err
		}
		p.skipSeps()
		if p.cur().Kind != sTokRBrace {
			if err := p.checkTargetedTokenDiag(p.cur()); err != nil {
				return Body{}, err
			}
			return Body{}, p.errAt(p.cur(), "bare non-final expression inside '{ ... }' block (statements before the final result expression must be 'val' bindings)")
		}
		p.next() // '}'
		body.Result = resExpr
		return body, nil
	}
}

func (p *scalaLayParser) parsePattern() (scalaPat, error) {
	tok := p.cur()
	switch tok.Kind {
	case sTokUnderscore:
		p.next()
		return scalaPat{IsWild: true, Line: tok.Line, Col: tok.Col}, nil
	case sTokIdent:
		if !isASCIILower(tok.Text[0]) || isReservedScalaIdent(tok.Text) {
			return scalaPat{}, p.errAt(tok, "bound variable %q must use lowerCamelCase", tok.Text)
		}
		p.next()
		return scalaPat{Ident: tok.Text, Line: tok.Line, Col: tok.Col}, nil
	case sTokLParen:
		p.next()
		var elems []scalaPat
		seen := map[string]bool{}
		for p.cur().Kind != sTokRParen {
			sub, err := p.parsePattern()
			if err != nil {
				return scalaPat{}, err
			}
			if err := p.checkPatternDuplicates(sub, seen); err != nil {
				return scalaPat{}, err
			}
			elems = append(elems, sub)
			if p.cur().Kind == sTokComma {
				p.next()
				continue
			}
			break
		}
		if _, err := p.expect(sTokRParen, "')' closing tuple pattern"); err != nil {
			return scalaPat{}, err
		}
		if len(elems) == 1 {
			return elems[0], nil
		}
		if len(elems) < 2 {
			return scalaPat{}, p.errAt(tok, "tuple pattern must contain at least 2 elements")
		}
		return scalaPat{Tuple: elems, Line: tok.Line, Col: tok.Col}, nil
	default:
		if err := p.checkTargetedTokenDiag(tok); err != nil {
			return scalaPat{}, err
		}
		return scalaPat{}, p.errAt(tok, "expected variable name, '_', or tuple pattern '(a, b)', got %q", tok.Text)
	}
}

func (p *scalaLayParser) checkPatternDuplicates(pat scalaPat, seen map[string]bool) error {
	if pat.Ident != "" {
		if seen[pat.Ident] {
			return fmt.Errorf("%s:%d:%d: duplicate variable %q in the same pattern", p.label, pat.Line, pat.Col, pat.Ident)
		}
		seen[pat.Ident] = true
	}
	for _, el := range pat.Tuple {
		if err := p.checkPatternDuplicates(el, seen); err != nil {
			return err
		}
	}
	return nil
}

func (p *scalaLayParser) bindPatternIntoBody(body *Body, pat scalaPat, rhs Expr, typeAnn *ScalaTypeAst, scope map[string]string, used map[string]bool) {
	if pat.IsWild {
		ign := p.freshSSAName("_ign", used)
		body.Temps = append(body.Temps, ign)
		body.Assigns = append(body.Assigns, AssignStmt{Var: ign, Value: rhs, LayTypeAnn: typeAnn})
		return
	}
	if pat.Ident != "" {
		ssa := p.freshSSAName(pat.Ident, used)
		body.Temps = append(body.Temps, ssa)
		body.Assigns = append(body.Assigns, AssignStmt{Var: ssa, Value: rhs, LayTypeAnn: typeAnn})
		scope[pat.Ident] = ssa
		return
	}
	type nestedWork struct {
		pat     scalaPat
		tempVar string
	}
	names := make([]string, len(pat.Tuple))
	var nested []nestedWork
	for i, el := range pat.Tuple {
		switch {
		case el.IsWild:
			ign := p.freshSSAName("_ign", used)
			body.Temps = append(body.Temps, ign)
			names[i] = ign
		case el.Ident != "":
			ssa := p.freshSSAName(el.Ident, used)
			body.Temps = append(body.Temps, ssa)
			scope[el.Ident] = ssa
			names[i] = ssa
		default:
			tmp := p.freshSSAName("_tup", used)
			body.Temps = append(body.Temps, tmp)
			names[i] = tmp
			nested = append(nested, nestedWork{pat: el, tempVar: tmp})
		}
	}
	body.Assigns = append(body.Assigns, AssignStmt{TuplePat: names, StrictTupleArity: true, Value: rhs, LayTypeAnn: typeAnn})
	for _, nw := range nested {
		p.bindPatternIntoBody(body, nw.pat, Expr{Kind: ExprIdent, Sym: nw.tempVar, File: p.label, Line: nw.pat.Line, Col: nw.pat.Col}, nil, scope, used)
	}
}

func (p *scalaLayParser) parseExprInScope(scope map[string]string, used map[string]bool, sink *Body) (Expr, Body, error) {
	var localSink Body
	target := sink
	if target == nil {
		target = &localSink
	}
	e, err := p.parseExpr(scope, used, target)
	if err != nil {
		return Expr{}, Body{}, err
	}
	return e, localSink, nil
}

func (p *scalaLayParser) parseExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	tok := p.cur()
	if err := p.checkTargetedTokenDiag(tok); err != nil {
		return Expr{}, err
	}
	if tok.Kind == sTokIf {
		return p.parseIfExpr(scope, used, sink)
	}
	if (tok.Kind == sTokIdent || tok.Kind == sTokUnderscore) && p.peek(1).Kind == sTokFatArrow {
		pat, err := p.parsePattern()
		if err != nil {
			return Expr{}, err
		}
		p.next() // '=>'
		return p.finishArrowLambda(tok, []scalaPat{pat}, nil, scope)
	}
	if tok.Kind == sTokLParen {
		if closeIdx, ok := p.findMatchingRParen(p.pos); ok && closeIdx+1 < len(p.toks) && p.toks[closeIdx+1].Kind == sTokFatArrow {
			pats, anns, err := p.parseParenLambdaParams()
			if err != nil {
				return Expr{}, err
			}
			p.next() // '=>'
			return p.finishArrowLambda(tok, pats, anns, scope)
		}
	}
	return p.parseOrExpr(scope, used, sink)
}

func (p *scalaLayParser) parseParenLambdaParams() ([]scalaPat, []*ScalaTypeAst, error) {
	if _, err := p.expect(sTokLParen, "'('"); err != nil {
		return nil, nil, err
	}
	var pats []scalaPat
	var anns []*ScalaTypeAst
	hasAnyAnn := false
	seen := map[string]bool{}
	for p.cur().Kind != sTokRParen {
		pat, err := p.parsePattern()
		if err != nil {
			return nil, nil, err
		}
		if err := p.checkPatternDuplicates(pat, seen); err != nil {
			return nil, nil, err
		}
		var ann *ScalaTypeAst
		if p.cur().Kind == sTokColon {
			p.next()
			ty, err := p.parseTypeExpr()
			if err != nil {
				return nil, nil, err
			}
			ann = &ty
			hasAnyAnn = true
		}
		pats = append(pats, pat)
		anns = append(anns, ann)
		if p.cur().Kind == sTokComma {
			p.next()
			continue
		}
		break
	}
	if _, err := p.expect(sTokRParen, "')' closing lambda parameters"); err != nil {
		return nil, nil, err
	}
	if !hasAnyAnn {
		anns = nil
	}
	return pats, anns, nil
}

func (p *scalaLayParser) finishArrowLambda(startTok scalaToken, pats []scalaPat, anns []*ScalaTypeAst, outerScope map[string]string) (Expr, error) {
	lamScope := cloneStringMap(outerScope)
	lamUsed := map[string]bool{}
	for _, v := range lamScope {
		lamUsed[v] = true
	}
	var body Body
	pars := p.bindLambdaParams(&body, pats, lamScope, lamUsed)
	if p.cur().Kind == sTokLBrace && !p.looksLikeBlockLambdaAtLBrace() {
		innerBody, err := p.parseBracedBody(lamScope, lamUsed)
		if err != nil {
			return Expr{}, err
		}
		body.Temps = append(body.Temps, innerBody.Temps...)
		body.Assigns = append(body.Assigns, innerBody.Assigns...)
		body.Result = innerBody.Result
	} else {
		res, err := p.parseExpr(lamScope, lamUsed, &body)
		if err != nil {
			return Expr{}, err
		}
		body.Result = res
	}
	return Expr{
		Kind:           ExprBlock,
		BlockPars:      pars,
		BlockParamAnns: anns,
		BlockBody:      &body,
		File:           p.label,
		Line:           startTok.Line,
		Col:            startTok.Col,
	}, nil
}

func (p *scalaLayParser) parseBlockLambda(outerScope map[string]string) (Expr, error) {
	lbTok, err := p.expect(sTokLBrace, "'{'")
	if err != nil {
		return Expr{}, err
	}
	lamScope := cloneStringMap(outerScope)
	lamUsed := map[string]bool{}
	for _, v := range lamScope {
		lamUsed[v] = true
	}

	var pats []scalaPat
	var anns []*ScalaTypeAst
	if (p.cur().Kind == sTokIdent || p.cur().Kind == sTokUnderscore) && p.peek(1).Kind == sTokFatArrow {
		pat, err := p.parsePattern()
		if err != nil {
			return Expr{}, err
		}
		p.next() // '=>'
		pats = []scalaPat{pat}
	} else if p.cur().Kind == sTokLParen {
		if closeIdx, ok := p.findMatchingRParen(p.pos); ok && closeIdx+1 < len(p.toks) && p.toks[closeIdx+1].Kind == sTokFatArrow {
			parsedPats, parsedAnns, err := p.parseParenLambdaParams()
			if err != nil {
				return Expr{}, err
			}
			p.next() // '=>'
			pats = parsedPats
			anns = parsedAnns
		}
	}

	var body Body
	pars := p.bindLambdaParams(&body, pats, lamScope, lamUsed)
	p.skipSeps()
	if p.cur().Kind == sTokRBrace {
		return Expr{}, p.errAt(lbTok, "empty lambda body; every '{ ... }' block must end with a result expression")
	}

	for {
		if err := p.checkTargetedTokenDiag(p.cur()); err != nil {
			return Expr{}, err
		}
		if p.cur().Kind == sTokVal {
			valTok := p.next()
			pat, err := p.parsePattern()
			if err != nil {
				return Expr{}, err
			}
			var typeAnn *ScalaTypeAst
			if p.cur().Kind == sTokColon {
				p.next()
				ty, err := p.parseTypeExpr()
				if err != nil {
					return Expr{}, err
				}
				typeAnn = &ty
			}
			if _, err := p.expect(sTokEq, "'=' after 'val' pattern"); err != nil {
				return Expr{}, err
			}
			rhs, err := p.parseExpr(lamScope, lamUsed, &body)
			if err != nil {
				return Expr{}, err
			}
			p.bindPatternIntoBody(&body, pat, rhs, typeAnn, lamScope, lamUsed)
			if p.cur().Kind == sTokRBrace {
				return Expr{}, p.errAt(valTok, "lambda block cannot end with a 'val' binding; add a final result expression")
			}
			if p.cur().Kind != sTokNL && p.cur().Kind != sTokSemi {
				return Expr{}, p.errAt(p.cur(), "expected newline or ';' after 'val' binding, got %q", p.cur().Text)
			}
			p.skipSeps()
			if p.cur().Kind == sTokRBrace {
				return Expr{}, p.errAt(valTok, "lambda block cannot end with a 'val' binding; add a final result expression")
			}
			continue
		}

		res, err := p.parseExpr(lamScope, lamUsed, &body)
		if err != nil {
			return Expr{}, err
		}
		p.skipSeps()
		if p.cur().Kind != sTokRBrace {
			if err := p.checkTargetedTokenDiag(p.cur()); err != nil {
				return Expr{}, err
			}
			return Expr{}, p.errAt(p.cur(), "bare non-final expression inside '{ ... }' lambda block")
		}
		p.next() // '}'
		body.Result = res
		return Expr{
			Kind:           ExprBlock,
			BlockPars:      pars,
			BlockParamAnns: anns,
			BlockBody:      &body,
			File:           p.label,
			Line:           lbTok.Line,
			Col:            lbTok.Col,
		}, nil
	}
}

func (p *scalaLayParser) bindLambdaParams(body *Body, pats []scalaPat, scope map[string]string, used map[string]bool) []string {
	pars := make([]string, len(pats))
	for i, pat := range pats {
		switch {
		case pat.IsWild:
			pars[i] = p.freshSSAName("_wild", used)
		case pat.Ident != "":
			pn := p.freshSSAName(pat.Ident, used)
			pars[i] = pn
			scope[pat.Ident] = pn
		default:
			pn := p.freshSSAName("_par", used)
			pars[i] = pn
			p.bindPatternIntoBody(body, pat, Expr{Kind: ExprIdent, Sym: pn, File: p.label, Line: pat.Line, Col: pat.Col}, nil, scope, used)
		}
	}
	return pars
}

func (p *scalaLayParser) untupleLambdaForUnaryCombinator(lam Expr) Expr {
	if lam.Kind != ExprBlock || len(lam.BlockPars) <= 1 || lam.BlockBody == nil {
		return lam
	}
	used := map[string]bool{}
	for _, bp := range lam.BlockPars {
		used[bp] = true
	}
	for _, t := range lam.BlockBody.Temps {
		used[t] = true
	}
	tupPar := p.freshSSAName("_tup", used)
	newTemps := make([]string, 0, len(lam.BlockPars)+len(lam.BlockBody.Temps))
	newTemps = append(newTemps, lam.BlockPars...)
	newTemps = append(newTemps, lam.BlockBody.Temps...)
	var tupAnn *ScalaTypeAst
	if len(lam.BlockParamAnns) == len(lam.BlockPars) {
		allNonNil := true
		elems := make([]ScalaTypeAst, len(lam.BlockParamAnns))
		for i, a := range lam.BlockParamAnns {
			if a == nil {
				allNonNil = false
				break
			}
			elems[i] = a.Clone()
		}
		if allNonNil {
			ta := ScalaTypeAst{Kind: ScalaTypeTuple, Tuple: elems, Line: lam.Line, Col: lam.Col}
			tupAnn = &ta
		}
	}
	destructure := AssignStmt{
		TuplePat:         append([]string(nil), lam.BlockPars...),
		StrictTupleArity: true,
		Value:            Expr{Kind: ExprIdent, Sym: tupPar, File: lam.File, Line: lam.Line, Col: lam.Col},
		LayTypeAnn:       tupAnn,
	}
	newAssigns := make([]AssignStmt, 0, 1+len(lam.BlockBody.Assigns))
	newAssigns = append(newAssigns, destructure)
	newAssigns = append(newAssigns, lam.BlockBody.Assigns...)
	newBody := Body{
		Temps:   newTemps,
		Assigns: newAssigns,
		Result:  lam.BlockBody.Result,
	}
	var outAnns []*ScalaTypeAst
	if tupAnn != nil {
		outAnns = []*ScalaTypeAst{tupAnn}
	}
	return Expr{
		Kind:           ExprBlock,
		BlockPars:      []string{tupPar},
		BlockParamAnns: outAnns,
		BlockBody:      &newBody,
		File:           lam.File,
		Line:           lam.Line,
		Col:            lam.Col,
	}
}

func (p *scalaLayParser) withSpan(e Expr, tok scalaToken) Expr {
	e.File = p.label
	e.Line = tok.Line
	e.Col = tok.Col
	return e
}

func (p *scalaLayParser) parseIfExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	ifTok, err := p.expect(sTokIf, "'if'")
	if err != nil {
		return Expr{}, err
	}
	if _, err := p.expect(sTokLParen, "'(' after 'if'"); err != nil {
		return Expr{}, err
	}
	cond, err := p.parseExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	if _, err := p.expect(sTokRParen, "')' after 'if' condition"); err != nil {
		return Expr{}, err
	}
	p.skipNLs()

	parseArmBlock := func() (Expr, error) {
		armTok := p.cur()
		armScope := cloneStringMap(scope)
		armUsed := map[string]bool{}
		for k := range used {
			armUsed[k] = true
		}
		if p.cur().Kind == sTokLBrace && !p.looksLikeBlockLambdaAtLBrace() {
			b, err := p.parseBracedBody(armScope, armUsed)
			if err != nil {
				return Expr{}, err
			}
			return Expr{Kind: ExprBlock, BlockBody: &b, File: p.label, Line: armTok.Line, Col: armTok.Col}, nil
		}
		var b Body
		res, err := p.parseExpr(armScope, armUsed, &b)
		if err != nil {
			return Expr{}, err
		}
		b.Result = res
		return Expr{Kind: ExprBlock, BlockBody: &b, File: p.label, Line: armTok.Line, Col: armTok.Col}, nil
	}

	thenBlk, err := parseArmBlock()
	if err != nil {
		return Expr{}, err
	}
	if p.cur().Kind != sTokElse {
		return Expr{}, p.errAt(ifTok, "'if' expression in Laminate always requires an 'else' branch")
	}
	p.next()
	p.skipNLs()
	elseBlk, err := parseArmBlock()
	if err != nil {
		return Expr{}, err
	}
	return p.withSpan(MakePrimSend(DialectScala, OpIf, &cond, thenBlk, elseBlk), ifTok), nil
}

func (p *scalaLayParser) parseOrExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	lhs, err := p.parseAndExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	for p.cur().Kind == sTokOrOr {
		opTok := p.next()
		rhs, err := p.parseAndExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		lhs = p.withSpan(MakePrimSend(DialectScala, OpOr, &lhs, rhs), opTok)
	}
	return lhs, nil
}

func (p *scalaLayParser) parseAndExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	lhs, err := p.parseEqExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	for p.cur().Kind == sTokAndAnd {
		opTok := p.next()
		rhs, err := p.parseEqExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		lhs = p.withSpan(MakePrimSend(DialectScala, OpAnd, &lhs, rhs), opTok)
	}
	return lhs, nil
}

func (p *scalaLayParser) parseEqExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	lhs, err := p.parseRelExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	if p.cur().Kind == sTokEqEq || p.cur().Kind == sTokBangEq {
		opTok := p.next()
		op := OpEq
		if opTok.Kind == sTokBangEq {
			op = OpNe
		}
		rhs, err := p.parseRelExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		if p.cur().Kind == sTokEqEq || p.cur().Kind == sTokBangEq {
			return Expr{}, p.errAt(p.cur(), "equality operators ('==', '!=') are non-associative; combine comparisons explicitly with '&&'")
		}
		return p.withSpan(MakePrimSend(DialectScala, op, &lhs, rhs), opTok), nil
	}
	return lhs, nil
}

func (p *scalaLayParser) parseRelExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	lhs, err := p.parseRangeExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	if op, ok := scalaRelOp(p.cur().Kind); ok {
		opTok := p.next()
		rhs, err := p.parseRangeExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		if _, chained := scalaRelOp(p.cur().Kind); chained {
			return Expr{}, p.errAt(p.cur(), "relational comparisons ('<', '<=', '>', '>=') cannot be chained (write 'a < b && b < c')")
		}
		return p.withSpan(MakePrimSend(DialectScala, op, &lhs, rhs), opTok), nil
	}
	return lhs, nil
}

func (p *scalaLayParser) parseRangeExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	lhs, err := p.parseAddExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	if p.cur().Kind == sTokUntil {
		uTok := p.next()
		if lhs.Kind != ExprInt || lhs.IntVal != 0 {
			return Expr{}, p.errAt(uTok, "'until' range lower bound must be integer literal 0 (e.g. '0 until N')")
		}
		rhs, err := p.parseAddExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		if p.cur().Kind == sTokUntil {
			return Expr{}, p.errAt(p.cur(), "'until' ranges are non-associative")
		}
		return p.withSpan(MakePrimSend(DialectScala, OpIota, &rhs), uTok), nil
	}
	return lhs, nil
}

func (p *scalaLayParser) parseAddExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	lhs, err := p.parseMulExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	for p.cur().Kind == sTokPlus || p.cur().Kind == sTokMinus {
		opTok := p.next()
		op := OpAdd
		if opTok.Kind == sTokMinus {
			op = OpSub
		}
		rhs, err := p.parseMulExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		lhs = p.withSpan(MakePrimSend(DialectScala, op, &lhs, rhs), opTok)
	}
	return lhs, nil
}

func (p *scalaLayParser) parseMulExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	lhs, err := p.parsePrefixExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	for p.cur().Kind == sTokStar || p.cur().Kind == sTokSlash || p.cur().Kind == sTokPercent {
		opTok := p.next()
		var op PrimOp
		switch opTok.Kind {
		case sTokStar:
			op = OpMul
		case sTokSlash:
			op = OpDiv
		case sTokPercent:
			op = OpMod
		}
		rhs, err := p.parsePrefixExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		lhs = p.withSpan(MakePrimSend(DialectScala, op, &lhs, rhs), opTok)
	}
	return lhs, nil
}

func (p *scalaLayParser) parsePrefixExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	switch p.cur().Kind {
	case sTokMinus:
		negTok := p.next()
		if p.cur().Kind == sTokInt && p.peek(1).Kind != sTokDot {
			tok := p.next()
			v, err := strconv.ParseInt("-"+tok.Text, 10, 32)
			if err != nil {
				return Expr{}, p.errAt(tok, "integer literal %q overflows 32-bit signed integer", "-"+tok.Text)
			}
			return p.withSpan(Expr{Kind: ExprInt, IntVal: v}, negTok), nil
		}
		if p.cur().Kind == sTokFloat && p.peek(1).Kind != sTokDot {
			tok := p.next()
			f, err := strconv.ParseFloat("-"+tok.Text, 64)
			if err != nil {
				return Expr{}, p.errAt(tok, "invalid float literal %q: %v", "-"+tok.Text, err)
			}
			return p.withSpan(Expr{Kind: ExprFloat, FloatVal: f, FloatSuffix: tok.FloatSuffix}, negTok), nil
		}
		sub, err := p.parsePrefixExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		return p.withSpan(MakePrimSend(DialectScala, OpNeg, &sub), negTok), nil

	case sTokBang:
		bangTok := p.next()
		sub, err := p.parsePrefixExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		return p.withSpan(MakePrimSend(DialectScala, OpNot, &sub), bangTok), nil
	}
	return p.parsePostfixExpr(scope, used, sink)
}

func (p *scalaLayParser) parsePostfixExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	expr, err := p.parsePrimaryExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}

	for {
		switch p.cur().Kind {
		case sTokDot:
			p.next() // '.'
			mTok := p.cur()
			var mName string
			if mTok.Kind == sTokIdent {
				p.next()
				mName = mTok.Text
			} else if op, ok := scalaTokenOverloadOp(mTok.Kind); ok {
				p.next()
				mName = op
			} else if mTok.Kind == sTokUntil {
				p.next()
				mName = "until"
			} else {
				return Expr{}, p.errAt(mTok, "expected field or method name after '.', got %q", mTok.Text)
			}

			if idx, isProj, badZero := isScalaTupleProjIdent(mName); isProj || badZero {
				if badZero {
					return Expr{}, p.errAt(mTok, "tuple projections are 1-based (._1, ._2, ...), got %q", "."+mName)
				}
				expr = p.withSpan(MakeTupleProj(expr, idx), mTok)
				continue
			}
			if mName == "scanLeft" {
				return Expr{}, p.errAt(mTok, "'.scanLeft' is not supported in Laminate; use K-element post-step '.scan(init) { (acc, x) => ... }'")
			}

			var callTArgs []ScalaTypeArg
			if p.cur().Kind == sTokLBracket {
				callTArgs, err = p.parseTypeArgs()
				if err != nil {
					return Expr{}, err
				}
			}
			clauses, err := p.parsePostfixArgClauses(scope, used, sink)
			if err != nil {
				return Expr{}, err
			}
			expr, err = p.buildMemberSend(mTok, expr, mName, callTArgs, clauses)
			if err != nil {
				return Expr{}, err
			}

		case sTokLBracket:
			brTok := p.cur()
			if _, isUnbound := unpackUnboundScalaIdent(expr); !isUnbound {
				return Expr{}, p.errAt(brTok, "array/buffer indexing in Scala Laminate uses parentheses 'buf(i)', not square brackets 'buf[i]'")
			}
			callTArgs, err := p.parseTypeArgs()
			if err != nil {
				return Expr{}, err
			}
			clauses, err := p.parsePostfixArgClauses(scope, used, sink)
			if err != nil {
				return Expr{}, err
			}
			expr, err = p.buildDirectCall(brTok, expr, callTArgs, clauses)
			if err != nil {
				return Expr{}, err
			}

		case sTokLParen, sTokLBrace:
			callTok := p.cur()
			clauses, err := p.parsePostfixArgClauses(scope, used, sink)
			if err != nil {
				return Expr{}, err
			}
			expr, err = p.buildDirectCall(callTok, expr, nil, clauses)
			if err != nil {
				return Expr{}, err
			}

		default:
			return expr, nil
		}
	}
}

func (p *scalaLayParser) parsePostfixArgClauses(scope map[string]string, used map[string]bool, sink *Body) ([][]scalaCallArg, error) {
	var clauses [][]scalaCallArg
	for p.cur().Kind == sTokLParen || p.cur().Kind == sTokLBrace {
		if p.cur().Kind == sTokLParen {
			args, err := p.parseCallArgList(scope, used, sink)
			if err != nil {
				return nil, err
			}
			clauses = append(clauses, args)
		} else {
			lamTok := p.cur()
			lam, err := p.parseBlockLambda(scope)
			if err != nil {
				return nil, err
			}
			clauses = append(clauses, []scalaCallArg{{Expr: lam, Line: lamTok.Line, Col: lamTok.Col}})
		}
	}
	return clauses, nil
}

func (p *scalaLayParser) parseCallArgList(scope map[string]string, used map[string]bool, sink *Body) ([]scalaCallArg, error) {
	if _, err := p.expect(sTokLParen, "'('"); err != nil {
		return nil, err
	}
	var args []scalaCallArg
	seenNamed := false
	for p.cur().Kind != sTokRParen {
		argTok := p.cur()
		argName := ""
		if argTok.Kind == sTokIdent && p.peek(1).Kind == sTokEq {
			if !isASCIILower(argTok.Text[0]) {
				return nil, p.errAt(argTok, "named argument label %q must use lowerCamelCase", argTok.Text)
			}
			argName = argTok.Text
			p.next()
			p.next()
			seenNamed = true
		} else if seenNamed {
			return nil, p.errAt(argTok, "positional argument cannot follow named arguments")
		}
		val, err := p.parseExpr(scope, used, sink)
		if err != nil {
			return nil, err
		}
		args = append(args, scalaCallArg{
			Name: argName,
			Expr: val,
			Line: argTok.Line,
			Col:  argTok.Col,
		})
		if p.cur().Kind == sTokComma {
			p.next()
			continue
		}
		break
	}
	if _, err := p.expect(sTokRParen, "')' closing call arguments"); err != nil {
		return nil, err
	}
	return args, nil
}

func (p *scalaLayParser) applySubsequentClausesAsIndexing(base Expr, extra [][]scalaCallArg, tok scalaToken) (Expr, error) {
	cur := base
	for _, cl := range extra {
		exprs, names, namedCnt := extractArgExprsAndNames(cl)
		op := OpAt
		if len(exprs) == 0 {
			op = OpApplyQuot
		}
		send := p.withSpan(MakePrimSend(DialectScala, op, &cur, exprs...), tok)
		send.ArgNames = names
		send.NamedArgCount = namedCnt
		cur = send
	}
	return cur, nil
}

func (p *scalaLayParser) buildDirectCall(tok scalaToken, callee Expr, callTArgs []ScalaTypeArg, clauses [][]scalaCallArg) (Expr, error) {
	if len(clauses) == 0 && len(callTArgs) == 0 {
		return callee, nil
	}
	if name, isUnbound := unpackUnboundScalaIdent(callee); isUnbound {
		switch name {
		case "Arr":
			if len(clauses) == 0 {
				return Expr{}, p.errAt(tok, "'Arr(...)' literal requires element arguments")
			}
			cl0 := clauses[0]
			exprs, names, _ := extractArgExprsAndNames(cl0)
			if len(names) > 0 {
				return Expr{}, p.errAt(tok, "Arr(...) literal does not accept named arguments")
			}
			if len(exprs) == 0 {
				return Expr{}, p.errAt(tok, "Arr(...) literal requires at least 1 element")
			}
			arr := p.withSpan(MakeArrLit(exprs...), tok)
			arr.CallTypeArgs = callTArgs
			return p.applySubsequentClausesAsIndexing(arr, clauses[1:], tok)

		case "select":
			if len(callTArgs) > 0 {
				return Expr{}, p.errAt(tok, "'select(cond, onTrue, onFalse)' does not take explicit '[...]' type arguments")
			}
			if len(clauses) == 0 {
				return Expr{}, p.errAt(tok, "select(cond, onTrue, onFalse) expects 3 arguments")
			}
			cl0 := clauses[0]
			exprs, names, namedCnt := extractArgExprsAndNames(cl0)
			if len(exprs) != 3 {
				return Expr{}, p.errAt(tok, "select(cond, onTrue, onFalse) expects 3 arguments, got %d", len(exprs))
			}
			if len(names) > 0 {
				var err error
				exprs, err = ReorderNamedArgs([]string{"cond", "onTrue", "onFalse"}, exprs, names, "select")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			sel := p.withSpan(MakePrimSend(DialectScala, OpSelect, &exprs[0], exprs[1], exprs[2]), tok)
			sel.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(sel, clauses[1:], tok)

		case "selectPrec":
			if len(callTArgs) > 0 {
				return Expr{}, p.errAt(tok, "'selectPrec(onF32, onF64)' does not take explicit '[...]' type arguments")
			}
			if len(clauses) == 0 {
				return Expr{}, p.errAt(tok, "selectPrec(onF32, onF64) expects 2 arguments")
			}
			cl0 := clauses[0]
			exprs, names, namedCnt := extractArgExprsAndNames(cl0)
			if len(exprs) != 2 {
				return Expr{}, p.errAt(tok, "selectPrec(onF32, onF64) expects 2 arguments, got %d", len(exprs))
			}
			if len(names) > 0 {
				var err error
				exprs, err = ReorderNamedArgs([]string{"onF32", "onF64"}, exprs, names, "selectPrec")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			sp := p.withSpan(MakeSelectPrec(exprs[0], exprs[1]), tok)
			sp.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(sp, clauses[1:], tok)
		}

		if p.inInstance && p.classMethodArs != nil {
			if ars, isSelfM := p.classMethodArs[name]; isSelfM && (len(ars) > 0 || len(clauses) == 0) {
				selfE := p.withSpan(Expr{Kind: ExprSelf}, tok)
				if len(clauses) == 0 {
					return Expr{Kind: ExprSend, Receiver: &selfE, Selector: name, CallTypeArgs: callTArgs, File: p.label, Line: tok.Line, Col: tok.Col}, nil
				}
				return p.buildUserMethodCallChain(tok, selfE, name, callTArgs, clauses, len(ars))
			}
		}

		if len(clauses) == 0 {
			r := callee.Clone()
			return Expr{
				Kind:         ExprSend,
				Receiver:     &r,
				CallTypeArgs: callTArgs,
				Keywords:     []string{"\x00tapp"},
				File:         p.label,
				Line:         tok.Line,
				Col:          tok.Col,
			}, nil
		}

		exprs0, names0, named0 := extractArgExprsAndNames(clauses[0])
		r := callee.Clone()
		first := Expr{
			Kind:          ExprSend,
			Receiver:      &r,
			Args:          exprs0,
			ArgNames:      names0,
			NamedArgCount: named0,
			CallTypeArgs:  callTArgs,
			File:          p.label,
			Line:          tok.Line,
			Col:           tok.Col,
		}
		return p.applySubsequentClausesAsIndexing(first, clauses[1:], tok)
	}

	return p.applySubsequentClausesAsIndexing(callee, clauses, tok)
}

func (p *scalaLayParser) buildUserMethodCallChain(tok scalaToken, recv Expr, mName string, callTArgs []ScalaTypeArg, clauses [][]scalaCallArg, numMethodClauses int) (Expr, error) {
	if numMethodClauses <= 0 || numMethodClauses > len(clauses) {
		numMethodClauses = 1
	}
	r := recv.Clone()
	firstExprs, firstNames, firstNamed := extractArgExprsAndNames(clauses[0])
	cur := Expr{
		Kind:          ExprSend,
		Receiver:      &r,
		Selector:      mName,
		Args:          firstExprs,
		ArgNames:      firstNames,
		NamedArgCount: firstNamed,
		CallTypeArgs:  callTArgs,
		File:          p.label,
		Line:          tok.Line,
		Col:           tok.Col,
	}
	return p.applySubsequentClausesAsIndexing(cur, clauses[1:], tok)
}

func (p *scalaLayParser) buildMemberSend(tok scalaToken, recv Expr, mName string, callTArgs []ScalaTypeArg, clauses [][]scalaCallArg) (Expr, error) {
	// Built-in `Halo.*` and `Solver.*` modules in `.lay` (§5.2):
	if ub, ok := unpackUnboundScalaIdent(recv); ok {
		switch ub {
		case "Halo":
			if len(callTArgs) > 0 || len(clauses) > 0 {
				return Expr{}, p.errAt(tok, "'Halo.%s' is a constant halo mode and takes no arguments", mName)
			}
			switch mName {
			case "Periodic":
				return p.withSpan(Expr{Kind: ExprSymbol, Sym: "periodic"}, tok), nil
			case "Zero":
				return p.withSpan(Expr{Kind: ExprSymbol, Sym: "zero"}, tok), nil
			default:
				return Expr{}, p.errAt(tok, "unknown Halo mode 'Halo.%s' (expected 'Halo.Periodic' or 'Halo.Zero')", mName)
			}

		case "Solver":
			return p.buildSolverSend(tok, mName, callTArgs, clauses)

		case "View":
			if !p.pkgAliases[ub] {
				return p.buildViewModuleSend(tok, mName, callTArgs, clauses)
			}
		}
	}

	// Zero-clause property / method access `recv.mName`
	if len(clauses) == 0 {
		if ub, isUnbound := unpackUnboundScalaIdent(recv); isUnbound && p.pkgAliases[ub] {
			r := recv.Clone()
			return Expr{
				Kind:         ExprSend,
				Receiver:     &r,
				Selector:     mName,
				CallTypeArgs: callTArgs,
				Keywords:     []string{"\x00prop"},
				File:         p.label,
				Line:         tok.Line,
				Col:          tok.Col,
			}, nil
		}
		if len(callTArgs) == 0 {
			switch mName {
			case "toF32":
				return p.withSpan(MakePrimSend(DialectScala, OpToF32, &recv), tok), nil
			case "toF64":
				return p.withSpan(MakePrimSend(DialectScala, OpToF64, &recv), tok), nil
			case "toI32":
				return p.withSpan(MakePrimSend(DialectScala, OpToI32, &recv), tok), nil
			case "floorI32":
				return p.withSpan(MakePrimSend(DialectScala, OpFloorI32, &recv), tok), nil
			case "sin":
				return p.withSpan(MakePrimSend(DialectScala, OpSin, &recv), tok), nil
			case "cos":
				return p.withSpan(MakePrimSend(DialectScala, OpCos, &recv), tok), nil
			case "exp":
				return p.withSpan(MakePrimSend(DialectScala, OpExp, &recv), tok), nil
			case "sqrt":
				return p.withSpan(MakePrimSend(DialectScala, OpSqrt, &recv), tok), nil
			case "ln":
				return p.withSpan(MakePrimSend(DialectScala, OpLn, &recv), tok), nil
			case "rsqrt":
				return p.withSpan(MakePrimSend(DialectScala, OpRsqrt, &recv), tok), nil
			case "size":
				return p.withSpan(MakePrimSend(DialectScala, OpSize, &recv), tok), nil
			case "rows":
				return p.withSpan(MakePrimSend(DialectScala, OpRows, &recv), tok), nil
			case "cols":
				return p.withSpan(MakePrimSend(DialectScala, OpCols, &recv), tok), nil
			case "view":
				return p.withSpan(MakePrimSend(DialectScala, OpView, &recv), tok), nil
			case "toBuf":
				return p.withSpan(MakePrimSend(DialectScala, OpToBuf, &recv), tok), nil
			case "toBufs":
				return p.withSpan(MakePrimSend(DialectScala, OpToBufs, &recv), tok), nil
			case "unzipToBuf":
				return p.withSpan(MakePrimSend(DialectScala, OpUnzipToBuf, &recv), tok), nil
			case "sum":
				return p.withSpan(MakePrimSend(DialectScala, OpSum, &recv), tok), nil
			case "copy":
				return Expr{}, p.errAt(tok, "'.copy(...)' requires at least one 'field = value' named argument")
			case "solves":
				return Expr{}, p.errAt(tok, "'.solves' requires '(resTol) { s => ... }' arguments")
			}
		}
		r := recv.Clone()
		return Expr{
			Kind:         ExprSend,
			Receiver:     &r,
			Selector:     mName,
			CallTypeArgs: callTArgs,
			File:         p.label,
			Line:         tok.Line,
			Col:          tok.Col,
		}, nil
	}

	isCandPkgAlias := false
	if ub, ok := unpackUnboundScalaIdent(recv); ok && p.pkgAliases[ub] {
		isCandPkgAlias = true
	}

	if !isCandPkgAlias {
		switch mName {
		case "toF32", "toF64", "toI32", "floorI32", "sin", "cos", "exp", "sqrt", "ln", "rsqrt", "size", "rows", "cols", "view", "toBuf", "toBufs", "unzipToBuf", "sum":
			return Expr{}, p.errAt(tok, "'.%s' is a zero-argument property in Laminate (write 'x.%s', without '()')", mName, mName)

		case "copy":
			cl0 := clauses[0]
			if len(cl0) == 0 {
				return Expr{}, p.errAt(tok, "'.copy(...)' requires at least one 'field = value' named argument")
			}
			fields := make([]string, len(cl0))
			vals := make([]Expr, len(cl0))
			seen := map[string]bool{}
			for i, a := range cl0 {
				if a.Name == "" {
					return Expr{}, p.errAt(tok, "'.copy(...)' requires named field arguments (e.g. 'z.copy(re = newRe)')")
				}
				if seen[a.Name] {
					return Expr{}, p.errAt(tok, "duplicate field %q in '.copy(...)'", a.Name)
				}
				seen[a.Name] = true
				fields[i] = a.Name
				vals[i] = a.Expr
			}
			cp := p.withSpan(MakeCopySend(recv, fields, vals), tok)
			return p.applySubsequentClausesAsIndexing(cp, clauses[1:], tok)

		case "map":
			cl0 := clauses[0]
			exprs, names, _ := extractArgExprsAndNames(cl0)
			if len(names) > 0 || len(exprs) != 1 {
				return Expr{}, p.errAt(tok, "'.map' expects 1 lambda argument (e.g. 'xs.map { x => ... }')")
			}
			fnArg := p.untupleLambdaForUnaryCombinator(exprs[0])
			res := p.withSpan(MakePrimSend(DialectScala, OpMap, &recv, fnArg), tok)
			return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

		case "zip":
			cl0 := clauses[0]
			exprs, names, namedCnt := extractArgExprsAndNames(cl0)
			if len(exprs) != 1 {
				return Expr{}, p.errAt(tok, "'.zip' expects 1 argument, got %d", len(exprs))
			}
			if len(names) > 0 {
				var err error
				exprs, err = ReorderNamedArgs([]string{"other"}, exprs, names, "zip")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			res := p.withSpan(MakePrimSend(DialectScala, OpZip, &recv, exprs[0]), tok)
			res.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

		case "atan2":
			if len(callTArgs) == 0 && len(clauses) == 1 {
				cl0 := clauses[0]
				exprs, names, namedCnt := extractArgExprsAndNames(cl0)
				if len(exprs) != 1 {
					return Expr{}, p.errAt(tok, "'.atan2(x)' expects 1 argument, got %d", len(exprs))
				}
				if len(names) > 0 && names[0] == "x" {
					names = nil
				}
				res := p.withSpan(MakePrimSend(DialectScala, OpAtan2, &recv, exprs[0]), tok)
				res.ArgNames = names
				res.NamedArgCount = namedCnt
				return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)
			}

		case "shift3d":
			cl0 := clauses[0]
			exprs, names, namedCnt := extractArgExprsAndNames(cl0)
			if len(exprs) == 2 {
				return Expr{}, p.errAt(tok, "'.shift3d(dims, delta, halo)' in .lay requires an explicit 3rd halo argument ('Halo.Periodic' or 'Halo.Zero')")
			}
			if len(exprs) != 3 {
				return Expr{}, p.errAt(tok, "'.shift3d(dims, delta, halo)' expects 3 arguments, got %d", len(exprs))
			}
			if len(names) > 0 {
				var err error
				exprs, err = ReorderNamedArgs([]string{"dims", "delta", "halo"}, exprs, names, "shift3d")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			res := p.withSpan(MakePrimSend(DialectScala, OpShift3DHalo, &recv, exprs[0], exprs[1], exprs[2]), tok)
			res.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

		case "stencil6":
			cl0 := clauses[0]
			exprs, names, namedCnt := extractArgExprsAndNames(cl0)
			if len(exprs) == 1 {
				return Expr{}, p.errAt(tok, "'.stencil6(dims, halo)' in .lay requires an explicit 2nd halo argument ('Halo.Periodic' or 'Halo.Zero')")
			}
			if len(exprs) != 2 {
				return Expr{}, p.errAt(tok, "'.stencil6(dims, halo)' expects 2 arguments, got %d", len(exprs))
			}
			if len(names) > 0 {
				var err error
				exprs, err = ReorderNamedArgs([]string{"dims", "halo"}, exprs, names, "stencil6")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			res := p.withSpan(MakePrimSend(DialectScala, OpStencil6, &recv, exprs[0], exprs[1]), tok)
			res.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

		case "rotate":
			cl0 := clauses[0]
			exprs, names, namedCnt := extractArgExprsAndNames(cl0)
			if len(exprs) != 1 {
				return Expr{}, p.errAt(tok, "'.rotate(k)' expects 1 argument, got %d", len(exprs))
			}
			if len(names) > 0 {
				var err error
				exprs, err = ReorderNamedArgs([]string{"k"}, exprs, names, "rotate")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			res := p.withSpan(MakePrimSend(DialectScala, OpRotate, &recv, exprs[0]), tok)
			res.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

		case "slice":
			cl0 := clauses[0]
			exprs, names, namedCnt := extractArgExprsAndNames(cl0)
			if len(exprs) != 2 {
				return Expr{}, p.errAt(tok, "'.slice(from, dropLast)' expects 2 arguments, got %d", len(exprs))
			}
			if len(names) > 0 {
				var err error
				exprs, err = ReorderNamedArgs([]string{"from", "dropLast"}, exprs, names, "slice")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			res := p.withSpan(MakePrimSend(DialectScala, OpSlice, &recv, exprs[0], exprs[1]), tok)
			res.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

		case "updated":
			cl0 := clauses[0]
			exprs, names, namedCnt := extractArgExprsAndNames(cl0)
			if len(exprs) != 2 {
				return Expr{}, p.errAt(tok, "'.updated(idx, newVal)' expects 2 arguments, got %d", len(exprs))
			}
			if len(names) > 0 {
				var err error
				exprs, err = ReorderNamedArgs([]string{"idx", "newVal"}, exprs, names, "updated")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			res := p.withSpan(MakePrimSend(DialectScala, OpUpdated, &recv, exprs[0], exprs[1]), tok)
			res.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

		case "fold", "foldLeft", "scan":
			if len(clauses) < 2 {
				return Expr{}, p.errAt(tok, "'.%s' expects curried '(zero) { (acc, x) => ... }' arguments", mName)
			}
			initExprs, initNames, namedCnt0 := extractArgExprsAndNames(clauses[0])
			fnExprs, fnNames, namedCnt1 := extractArgExprsAndNames(clauses[1])
			if len(initExprs) != 1 || len(fnExprs) != 1 || len(fnNames) > 0 {
				return Expr{}, p.errAt(tok, "'.%s' expects 1 initial value and 1 two-parameter combiner '{ (acc, x) => ... }'", mName)
			}
			if len(initNames) > 0 {
				paramLabel := "init"
				if mName == "fold" {
					paramLabel = "zero"
				}
				var err error
				initExprs, err = ReorderNamedArgs([]string{paramLabel}, initExprs, initNames, mName)
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			op := OpFold
			if mName == "foldLeft" {
				op = OpFoldLeft
			} else if mName == "scan" {
				op = OpScan
			}
			res := p.withSpan(MakePrimSend(DialectScala, op, &recv, initExprs[0], fnExprs[0]), tok)
			res.NamedArgCount = namedCnt0 + namedCnt1
			return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

		case "reduce2d":
			if len(clauses) < 2 {
				return Expr{}, p.errAt(tok, "'.reduce2d(cols, zero) { (r, c) => ... }' expects '(cols, zero)' followed by a 2-parameter block")
			}
			c0Exprs, c0Names, namedCnt0 := extractArgExprsAndNames(clauses[0])
			c1Exprs, c1Names, namedCnt1 := extractArgExprsAndNames(clauses[1])
			if len(c0Exprs) != 2 || len(c1Exprs) != 1 || len(c1Names) > 0 {
				return Expr{}, p.errAt(tok, "'.reduce2d(cols, zero) { (r, c) => ... }' expects 2 arguments '(cols, zero)' and 1 two-parameter block")
			}
			if len(c0Names) > 0 {
				var err error
				c0Exprs, err = ReorderNamedArgs([]string{"cols", "zero"}, c0Exprs, c0Names, "reduce2d")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			res := p.withSpan(MakePrimSend(DialectScala, OpReduce2D, &recv, c0Exprs[0], c0Exprs[1], c1Exprs[0]), tok)
			res.NamedArgCount = namedCnt0 + namedCnt1
			return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

		case "tabulate2d":
			if len(clauses) < 2 {
				return Expr{}, p.errAt(tok, "'.tabulate2d(cols) { (r, c) => ... }' expects '(cols)' followed by a 2-parameter block")
			}
			c0Exprs, c0Names, namedCnt0 := extractArgExprsAndNames(clauses[0])
			c1Exprs, c1Names, namedCnt1 := extractArgExprsAndNames(clauses[1])
			if len(c0Exprs) != 1 || len(c1Exprs) != 1 || len(c1Names) > 0 {
				return Expr{}, p.errAt(tok, "'.tabulate2d(cols) { (r, c) => ... }' expects 1 argument '(cols)' and 1 two-parameter block")
			}
			if len(c0Names) > 0 {
				var err error
				c0Exprs, err = ReorderNamedArgs([]string{"cols"}, c0Exprs, c0Names, "tabulate2d")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			res := p.withSpan(MakePrimSend(DialectScala, OpTabulate2D, &recv, c0Exprs[0], c1Exprs[0]), tok)
			res.NamedArgCount = namedCnt0 + namedCnt1
			return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

		case "scatterAdd":
			if len(clauses) < 2 {
				return Expr{}, p.errAt(tok, "'.scatterAdd(src) { x => ... }' expects '(src)' followed by a 1-parameter block")
			}
			c0Exprs, c0Names, namedCnt0 := extractArgExprsAndNames(clauses[0])
			c1Exprs, c1Names, namedCnt1 := extractArgExprsAndNames(clauses[1])
			if len(c0Exprs) != 1 || len(c1Exprs) != 1 || len(c1Names) > 0 {
				return Expr{}, p.errAt(tok, "'.scatterAdd(src) { x => ... }' expects 1 argument '(src)' and 1 closure")
			}
			if len(c0Names) > 0 {
				var err error
				c0Exprs, err = ReorderNamedArgs([]string{"src"}, c0Exprs, c0Names, "scatterAdd")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			fnArg := p.untupleLambdaForUnaryCombinator(c1Exprs[0])
			res := p.withSpan(MakePrimSend(DialectScala, OpScatterAdd, &recv, c0Exprs[0], fnArg), tok)
			res.NamedArgCount = namedCnt0 + namedCnt1
			return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

		case "solves":
			if len(clauses) < 2 {
				return Expr{}, p.errAt(tok, "'.solves' expects '(resTol) { s => ... }' arguments")
			}
			tolExprs, tolNames, namedCnt0 := extractArgExprsAndNames(clauses[0])
			fnExprs, fnNames, namedCnt1 := extractArgExprsAndNames(clauses[1])
			if len(tolExprs) != 1 || len(fnExprs) != 1 || len(fnNames) > 0 {
				return Expr{}, p.errAt(tok, "'.solves(resTol) { s => ... }' expects 1 scalar tolerance and 1 residual closure")
			}
			if len(tolNames) > 0 {
				var err error
				tolExprs, err = ReorderNamedArgs([]string{"resTol"}, tolExprs, tolNames, "solves")
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			fnArg := p.untupleLambdaForUnaryCombinator(fnExprs[0])
			res := p.withSpan(MakePrimSend(DialectScala, OpSolves, &recv, tolExprs[0], fnArg), tok)
			res.NamedArgCount = namedCnt0 + namedCnt1
			return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)
		}
	}

	return p.buildUserMethodCallChain(tok, recv, mName, callTArgs, clauses, 1)
}

func (p *scalaLayParser) buildSolverSend(tok scalaToken, mName string, callTArgs []ScalaTypeArg, clauses [][]scalaCallArg) (Expr, error) {
	switch mName {
	case "luSolve":
		if len(clauses) < 1 {
			return Expr{}, p.errAt(tok, "'Solver.luSolve(aMat, rhs)' expects 2 arguments")
		}
		exprs, names, namedCnt := extractArgExprsAndNames(clauses[0])
		if len(exprs) != 2 {
			return Expr{}, p.errAt(tok, "'Solver.luSolve(aMat, rhs)' expects 2 arguments, got %d", len(exprs))
		}
		if len(names) > 0 {
			var err error
			exprs, err = ReorderNamedArgs([]string{"aMat", "rhs"}, exprs, names, "Solver.luSolve")
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		res := p.withSpan(MakePrimSend(DialectScala, OpLuSolve, &exprs[0], exprs[1]), tok)
		res.NamedArgCount = namedCnt
		res.CallTypeArgs = callTArgs
		return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

	case "luFactor":
		if len(clauses) < 1 {
			return Expr{}, p.errAt(tok, "'Solver.luFactor(aMat)' expects 1 argument")
		}
		exprs, names, namedCnt := extractArgExprsAndNames(clauses[0])
		if len(exprs) != 1 {
			return Expr{}, p.errAt(tok, "'Solver.luFactor(aMat)' expects 1 argument, got %d", len(exprs))
		}
		if len(names) > 0 {
			var err error
			exprs, err = ReorderNamedArgs([]string{"aMat"}, exprs, names, "Solver.luFactor")
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		res := p.withSpan(MakePrimSend(DialectScala, OpLuFactor, &exprs[0]), tok)
		res.NamedArgCount = namedCnt
		res.CallTypeArgs = callTArgs
		return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

	case "luSolveFactored":
		if len(clauses) < 1 {
			return Expr{}, p.errAt(tok, "'Solver.luSolveFactored(lu, piv, rhs, transpose)' expects 4 arguments")
		}
		exprs, names, namedCnt := extractArgExprsAndNames(clauses[0])
		if len(exprs) != 4 {
			return Expr{}, p.errAt(tok, "'Solver.luSolveFactored(lu, piv, rhs, transpose)' expects 4 arguments, got %d", len(exprs))
		}
		if len(names) > 0 {
			var err error
			exprs, err = ReorderNamedArgs([]string{"lu", "piv", "rhs", "transpose"}, exprs, names, "Solver.luSolveFactored")
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		res := p.withSpan(MakePrimSend(DialectScala, OpLuSolveFactored, &exprs[0], exprs[1], exprs[2], exprs[3]), tok)
		res.NamedArgCount = namedCnt
		res.CallTypeArgs = callTArgs
		return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

	case "pcg", "bicgstab":
		if len(clauses) < 2 {
			return Expr{}, p.errAt(tok, "'Solver.%s(rhs, x0, tol, maxIters)(operator = ..., precond = ...)' expects 2 parameter clauses", mName)
		}
		c0Exprs, c0Names, namedCnt0 := extractArgExprsAndNames(clauses[0])
		c1Exprs, c1Names, namedCnt1 := extractArgExprsAndNames(clauses[1])
		if len(c0Exprs) != 4 || len(c1Exprs) != 2 {
			return Expr{}, p.errAt(tok, "'Solver.%s' expects '(rhs, x0, tol, maxIters)(operator, precond)', got (%d args)(%d args)", mName, len(c0Exprs), len(c1Exprs))
		}
		if len(c0Names) > 0 {
			var err error
			c0Exprs, err = ReorderNamedArgs([]string{"rhs", "x0", "tol", "maxIters"}, c0Exprs, c0Names, "Solver."+mName)
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		if len(c1Names) > 0 {
			var err error
			c1Exprs, err = ReorderNamedArgs([]string{"operator", "precond"}, c1Exprs, c1Names, "Solver."+mName)
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		op := OpPcg
		if mName == "bicgstab" {
			op = OpBicgstab
		}
		res := p.withSpan(MakePrimSend(DialectScala, op, &c0Exprs[0], c0Exprs[1], c0Exprs[2], c0Exprs[3], c1Exprs[0], c1Exprs[1]), tok)
		res.NamedArgCount = namedCnt0 + namedCnt1
		res.CallTypeArgs = callTArgs
		return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

	case "converge":
		if len(clauses) < 2 {
			return Expr{}, p.errAt(tok, "'Solver.converge(x0, tol, maxIters) { x => ... }' expects '(x0, tol, maxIters)' followed by a step closure")
		}
		c0Exprs, c0Names, namedCnt0 := extractArgExprsAndNames(clauses[0])
		c1Exprs, c1Names, namedCnt1 := extractArgExprsAndNames(clauses[1])
		if len(c0Exprs) != 3 || len(c1Exprs) != 1 || len(c1Names) > 0 {
			return Expr{}, p.errAt(tok, "'Solver.converge(x0, tol, maxIters) { x => ... }' expects 3 arguments and 1 step closure")
		}
		if len(c0Names) > 0 {
			var err error
			c0Exprs, err = ReorderNamedArgs([]string{"x0", "tol", "maxIters"}, c0Exprs, c0Names, "Solver.converge")
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		fnArg := p.untupleLambdaForUnaryCombinator(c1Exprs[0])
		res := p.withSpan(MakePrimSend(DialectScala, OpConverge, &c0Exprs[0], c0Exprs[1], c0Exprs[2], fnArg), tok)
		res.NamedArgCount = namedCnt0 + namedCnt1
		res.CallTypeArgs = callTArgs
		return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

	case "solves":
		if len(clauses) < 2 {
			return Expr{}, p.errAt(tok, "'Solver.solves(xStar, resTol, maxIters) { x => ... }' expects '(xStar, resTol, maxIters)' followed by a residual closure")
		}
		c0Exprs, c0Names, namedCnt0 := extractArgExprsAndNames(clauses[0])
		c1Exprs, c1Names, namedCnt1 := extractArgExprsAndNames(clauses[1])
		if len(c0Exprs) != 3 || len(c1Exprs) != 1 || len(c1Names) > 0 {
			return Expr{}, p.errAt(tok, "'Solver.solves(xStar, resTol, maxIters) { x => ... }' expects 3 arguments and 1 residual closure")
		}
		if len(c0Names) > 0 {
			var err error
			c0Exprs, err = ReorderNamedArgs([]string{"xStar", "resTol", "maxIters"}, c0Exprs, c0Names, "Solver.solves")
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		fnArg := p.untupleLambdaForUnaryCombinator(c1Exprs[0])
		res := p.withSpan(MakePrimSend(DialectScala, OpLaySolves, &c0Exprs[0], c0Exprs[1], c0Exprs[2], fnArg), tok)
		res.NamedArgCount = namedCnt0 + namedCnt1
		res.CallTypeArgs = callTArgs
		return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

	case "loop":
		if len(clauses) < 2 {
			return Expr{}, p.errAt(tok, "'Solver.loop(state0, steps) { (st, k) => ... }' expects '(state0, steps)' followed by a step closure")
		}
		c0Exprs, c0Names, namedCnt0 := extractArgExprsAndNames(clauses[0])
		c1Exprs, c1Names, namedCnt1 := extractArgExprsAndNames(clauses[1])
		if (len(c0Exprs) != 2 && len(c0Exprs) != 3) || len(c1Exprs) != 1 || len(c1Names) > 0 {
			return Expr{}, p.errAt(tok, "'Solver.loop(state0, steps[, checkpoints]) { (st, k) => ... }' expects 2 (or 3) arguments and 1 step closure")
		}
		if len(c0Names) > 0 {
			var err error
			if len(c0Exprs) == 2 {
				c0Exprs, err = ReorderNamedArgs([]string{"state0", "steps"}, c0Exprs, c0Names, "Solver.loop")
			} else {
				c0Exprs, err = ReorderNamedArgs([]string{"state0", "steps", "checkpoints"}, c0Exprs, c0Names, "Solver.loop")
			}
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		var cpExpr Expr
		if len(c0Exprs) == 3 {
			cpExpr = c0Exprs[2]
		} else {
			cpInt := int64(16)
			if c0Exprs[1].Kind == ExprInt && c0Exprs[1].IntVal >= 1 && c0Exprs[1].IntVal <= 16 {
				cpInt = c0Exprs[1].IntVal
			}
			cpExpr = p.withSpan(Expr{Kind: ExprInt, IntVal: cpInt}, tok)
		}
		res := p.withSpan(MakePrimSend(DialectScala, OpLayLoop, &c0Exprs[0], c0Exprs[1], cpExpr, c1Exprs[0]), tok)
		res.NamedArgCount = namedCnt0 + namedCnt1
		res.CallTypeArgs = callTArgs
		return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

	case "evolve", "evolveCheckpointed":
		if len(clauses) < 2 {
			return Expr{}, p.errAt(tok, "'Solver.%s(state0, steps, checkpoints) { s => ... }' expects '(state0, steps, checkpoints)' followed by a step closure", mName)
		}
		c0Exprs, c0Names, namedCnt0 := extractArgExprsAndNames(clauses[0])
		c1Exprs, c1Names, namedCnt1 := extractArgExprsAndNames(clauses[1])
		if len(c0Exprs) != 3 || len(c1Exprs) != 1 || len(c1Names) > 0 {
			return Expr{}, p.errAt(tok, "'Solver.%s(state0, steps, checkpoints) { s => ... }' expects 3 arguments and 1 step closure", mName)
		}
		if len(c0Names) > 0 {
			var err error
			c0Exprs, err = ReorderNamedArgs([]string{"state0", "steps", "checkpoints"}, c0Exprs, c0Names, "Solver."+mName)
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		fnArg := p.untupleLambdaForUnaryCombinator(c1Exprs[0])
		op := OpEvolve
		if mName == "evolveCheckpointed" {
			op = OpEvolveCheckpointed
		}
		res := p.withSpan(MakePrimSend(DialectScala, op, &c0Exprs[0], c0Exprs[1], c0Exprs[2], fnArg), tok)
		res.NamedArgCount = namedCnt0 + namedCnt1
		res.CallTypeArgs = callTArgs
		return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

	case "evolveBwd":
		if len(clauses) < 2 {
			return Expr{}, p.errAt(tok, "'Solver.evolveBwd(anchors, dOut, steps, checkpoints)(stepFwd = ..., stepBwd = ...)' expects 2 parameter clauses")
		}
		c0Exprs, c0Names, namedCnt0 := extractArgExprsAndNames(clauses[0])
		c1Exprs, c1Names, namedCnt1 := extractArgExprsAndNames(clauses[1])
		if len(c0Exprs) != 4 || len(c1Exprs) != 2 {
			return Expr{}, p.errAt(tok, "'Solver.evolveBwd' expects '(anchors, dOut, steps, checkpoints)(stepFwd, stepBwd)', got (%d args)(%d args)", len(c0Exprs), len(c1Exprs))
		}
		if len(c0Names) > 0 {
			var err error
			c0Exprs, err = ReorderNamedArgs([]string{"anchors", "dOut", "steps", "checkpoints"}, c0Exprs, c0Names, "Solver.evolveBwd")
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		if len(c1Names) > 0 {
			var err error
			c1Exprs, err = ReorderNamedArgs([]string{"stepFwd", "stepBwd"}, c1Exprs, c1Names, "Solver.evolveBwd")
			if err != nil {
				return Expr{}, p.errAt(tok, "%s", err.Error())
			}
		}
		fwdArg := p.untupleLambdaForUnaryCombinator(c1Exprs[0])
		res := p.withSpan(MakePrimSend(DialectScala, OpEvolveBwd, &c0Exprs[0], c0Exprs[1], c0Exprs[2], c0Exprs[3], fwdArg, c1Exprs[1]), tok)
		res.NamedArgCount = namedCnt0 + namedCnt1
		res.CallTypeArgs = callTArgs
		return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

	default:
		return Expr{}, p.errAt(tok, "unknown Solver method 'Solver.%s' (expected 'luSolve', 'pcg', 'bicgstab', 'converge', 'solves', 'loop', or 'evolve')", mName)
	}
}

func (p *scalaLayParser) buildViewModuleSend(tok scalaToken, mName string, callTArgs []ScalaTypeArg, clauses [][]scalaCallArg) (Expr, error) {
	if len(callTArgs) > 0 {
		return Expr{}, p.errAt(tok, "'View.%s' does not take explicit '[...]' type arguments", mName)
	}
	switch mName {
	case "zip":
		if len(clauses) < 1 {
			return Expr{}, p.errAt(tok, "'View.zip(v1, ..., vk)' expects between 2 and 16 View/Buf arguments")
		}
		exprs, names, _ := extractArgExprsAndNames(clauses[0])
		if len(names) > 0 {
			return Expr{}, p.errAt(tok, "'View.zip' takes positional View/Buf arguments, not named arguments")
		}
		if len(exprs) < 2 || len(exprs) > 16 {
			return Expr{}, p.errAt(tok, "'View.zip(v1, ..., vk)' expects between 2 and 16 View/Buf arguments, got %d", len(exprs))
		}
		res := p.withSpan(MakePrimSend(DialectScala, OpViewZip, &exprs[0], exprs[1:]...), tok)
		return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

	case "map":
		if len(clauses) < 2 {
			return Expr{}, p.errAt(tok, "'View.map(v1, ..., vk) { (x1, ..., xk) => ... }' expects '(v1, ..., vk)' followed by a mapping closure")
		}
		vExprs, vNames, _ := extractArgExprsAndNames(clauses[0])
		if len(vNames) > 0 {
			return Expr{}, p.errAt(tok, "'View.map' first clause takes positional View/Buf arguments, not named arguments")
		}
		if len(vExprs) < 2 || len(vExprs) > 16 {
			return Expr{}, p.errAt(tok, "'View.map(v1, ..., vk) { ... }' expects between 2 and 16 View/Buf arguments, got %d", len(vExprs))
		}
		fnExprs, fnNames, _ := extractArgExprsAndNames(clauses[1])
		if len(fnNames) > 0 || len(fnExprs) != 1 {
			return Expr{}, p.errAt(tok, "'View.map' second clause expects 1 mapping closure '{ (x1, ..., xk) => ... }'")
		}
		rawLam := fnExprs[0]
		if rawLam.Kind == ExprBlock && len(rawLam.BlockPars) > 1 && len(rawLam.BlockPars) != len(vExprs) {
			return Expr{}, p.errAt(tok, "'View.map' over %d inputs expects %d lambda parameters (or 1 tuple parameter), got %d",
				len(vExprs), len(vExprs), len(rawLam.BlockPars))
		}
		fnArg := p.untupleLambdaForUnaryCombinator(rawLam)
		allArgs := make([]Expr, 0, len(vExprs))
		allArgs = append(allArgs, vExprs[1:]...)
		allArgs = append(allArgs, fnArg)
		res := p.withSpan(MakePrimSend(DialectScala, OpViewMap, &vExprs[0], allArgs...), tok)
		return p.applySubsequentClausesAsIndexing(res, clauses[2:], tok)

	case "toBufs":
		if len(clauses) < 1 {
			return Expr{}, p.errAt(tok, "'View.toBufs(v1, ..., vk)' expects 2..8 View/Buf arguments (or 1 tuple/Arr-View argument)")
		}
		exprs, names, _ := extractArgExprsAndNames(clauses[0])
		if len(names) > 0 {
			return Expr{}, p.errAt(tok, "'View.toBufs' takes positional View/Buf arguments, not named arguments")
		}
		if len(exprs) < 1 || len(exprs) > 8 {
			return Expr{}, p.errAt(tok, "'View.toBufs' expects 2..8 View/Buf arguments (or 1 tuple/Arr-View argument), got %d", len(exprs))
		}
		res := p.withSpan(MakePrimSend(DialectScala, OpToBufs, &exprs[0], exprs[1:]...), tok)
		return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

	default:
		return Expr{}, p.errAt(tok, "unknown View method 'View.%s' (expected 'View.zip', 'View.map', or 'View.toBufs')", mName)
	}
}

func (p *scalaLayParser) parsePrimaryExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	tok := p.cur()
	if err := p.checkTargetedTokenDiag(tok); err != nil {
		return Expr{}, err
	}
	switch tok.Kind {
	case sTokUnderscore:
		return Expr{}, p.errAt(tok, "placeholder '_' lambda syntax (e.g. '_ + _' or '_.field') is not supported in Laminate; write explicit lambda parameters such as '{ (a, b) => a + b }'")

	case sTokInt:
		p.next()
		v, err := strconv.ParseInt(tok.Text, 10, 32)
		if err != nil {
			return Expr{}, p.errAt(tok, "integer literal %q overflows 32-bit signed integer", tok.Text)
		}
		return p.withSpan(Expr{Kind: ExprInt, IntVal: v}, tok), nil

	case sTokFloat:
		p.next()
		f, err := strconv.ParseFloat(tok.Text, 64)
		if err != nil {
			return Expr{}, p.errAt(tok, "invalid float literal %q: %v", tok.Text, err)
		}
		return p.withSpan(Expr{Kind: ExprFloat, FloatVal: f, FloatSuffix: tok.FloatSuffix}, tok), nil

	case sTokTrue:
		p.next()
		return p.withSpan(Expr{Kind: ExprBool, BoolVal: true}, tok), nil

	case sTokFalse:
		p.next()
		return p.withSpan(Expr{Kind: ExprBool, BoolVal: false}, tok), nil

	case sTokIdent:
		p.next()
		name := tok.Text
		// Reject using a `[T: Float]` or `[T: Val]` type parameter directly as a value expression!
		if bound, isTP := p.typeParams[name]; isTP {
			return Expr{}, p.errAt(tok, "type parameter %q (bound ': %s') is a type, not a runtime value (only bare symbolic dimension parameters like '[N]' can be used as I32 values)", name, bound.String())
		}
		if ssa, ok := scope[name]; ok {
			return p.withSpan(Expr{Kind: ExprIdent, Sym: ssa}, tok), nil
		}
		if p.inInstance {
			if p.extRecvParam != "" && name == p.extRecvParam {
				return p.withSpan(Expr{Kind: ExprSelf}, tok), nil
			}
			if p.classFields != nil && name == "this" {
				return p.withSpan(Expr{Kind: ExprSelf}, tok), nil
			}
			if p.classFields != nil && p.classFields[name] {
				selfE := p.withSpan(Expr{Kind: ExprSelf}, tok)
				return p.withSpan(Expr{Kind: ExprSend, Receiver: &selfE, Selector: name}, tok), nil
			}
			if p.classMethodArs != nil {
				if ars, isSelfM := p.classMethodArs[name]; isSelfM && len(ars) == 0 {
					selfE := p.withSpan(Expr{Kind: ExprSelf}, tok)
					return p.withSpan(Expr{Kind: ExprSend, Receiver: &selfE, Selector: name}, tok), nil
				}
			}
		}
		if name == "this" || name == "self" {
			return Expr{}, p.errAt(tok, "%q is only valid inside a 'case class' method body", name)
		}
		e := makeUnboundScalaIdent(name)
		return p.withSpan(e, tok), nil

	case sTokLParen:
		p.next()
		if p.cur().Kind == sTokRParen {
			return Expr{}, p.errAt(tok, "unit literal '()' is not supported in Laminate")
		}
		first, err := p.parseExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		if p.cur().Kind == sTokComma {
			elems := []Expr{first}
			for p.cur().Kind == sTokComma {
				p.next()
				if p.cur().Kind == sTokRParen {
					break
				}
				el, err := p.parseExpr(scope, used, sink)
				if err != nil {
					return Expr{}, err
				}
				elems = append(elems, el)
			}
			if _, err := p.expect(sTokRParen, "')' closing tuple"); err != nil {
				return Expr{}, err
			}
			if len(elems) < 2 {
				return Expr{}, p.errAt(tok, "tuple literal requires at least 2 elements (write '(a, b)')")
			}
			return p.withSpan(Expr{Kind: ExprTuple, Tuple: elems}, tok), nil
		}
		if _, err := p.expect(sTokRParen, "')'"); err != nil {
			return Expr{}, err
		}
		return first, nil

	case sTokLBrace:
		if p.looksLikeBlockLambdaAtLBrace() {
			return p.parseBlockLambda(scope)
		}
		blkBody, err := p.parseBracedBody(scope, used)
		if err != nil {
			return Expr{}, err
		}
		if sink != nil {
			sink.Temps = append(sink.Temps, blkBody.Temps...)
			sink.Assigns = append(sink.Assigns, blkBody.Assigns...)
			return blkBody.Result, nil
		}
		blk := Expr{Kind: ExprBlock, BlockBody: &blkBody, File: p.label, Line: tok.Line, Col: tok.Col}
		return p.withSpan(MakePrimSend(DialectScala, OpApplyQuot, &blk), tok), nil

	default:
		return Expr{}, p.errAt(tok, "unexpected token %q in expression", tok.Text)
	}
}
