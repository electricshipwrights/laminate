package ast

import (
	"fmt"
	"strconv"
	"strings"
)

type scalaImportKind int

const (
	scalaImportWildcard  scalaImportKind = iota // `import a.b.c.*`
	scalaImportAlias                            // `import a.b.c [as alias]`
	scalaImportSelective                        // `import a.b.c.{Foo, bar as baz}`
)

type scalaImportSel struct {
	Name  string
	Alias string
	Line  int
	Col   int
}

type scalaImport struct {
	PackagePath string
	Kind        scalaImportKind
	Alias       string
	Selectors   []scalaImportSel
	Line        int
	Col         int
}

// unresolvedStaticMarker marks an ExprIdent that was NOT bound to a local `val`, parameter, `this`,
// or enclosing `case class` member so `scala_loader.go` can resolve package aliases, constants,
// constructors, and top-level/imported functions accurately (even if a local in another scope had the same name).
const scalaUnboundIdentTag = "\x00unbound:"

func makeUnboundScalaIdent(name string) Expr {
	return Expr{Kind: ExprIdent, Sym: scalaUnboundIdentTag + name}
}

func unpackUnboundScalaIdent(e Expr) (string, bool) {
	if e.Kind == ExprIdent && strings.HasPrefix(e.Sym, scalaUnboundIdentTag) {
		return strings.TrimPrefix(e.Sym, scalaUnboundIdentTag), true
	}
	return "", false
}

type rawScalaLamFile struct {
	Label      string
	Source     string
	Package    string // dotted package name ("" if omitted in source)
	HasPackage bool
	Imports    []scalaImport
	Shapes     []ShapeDecl
	Consts     []ConstDecl
	Methods    []MethodDecl
}

type scalaPat struct {
	IsWild  bool
	Ident   string
	Tuple   []scalaPat // non-empty for `(p1, p2, ...)`
	Line    int
	Col     int
}

type scalaCallArg struct {
	Name string
	Expr Expr
	Line int
	Col  int
}

type scalaLamParser struct {
	label      string
	toks       []scalaToken
	pos        int
	freshSeq   int
	pkgAliases map[string]bool // package qualifier aliases introduced by `import a.b [as alias]`
	// Enclosing method context:
	inInstance      bool
	extRecvParam    string          // receiver var `x` inside `extension (x: Tag)`
	classFields     map[string]bool // fields of enclosing `case class`
	classMethodArs  map[string][]int // methodName -> clause arities on enclosing `case class` (nil slice = 0-clause `def m = ...`)
}

func parseRawScalaLamFile(src string, label string) (*rawScalaLamFile, error) {
	toks, err := tokenizeScalaWithMode(src, label, false)
	if err != nil {
		return nil, err
	}
	p := &scalaLamParser{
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

func (p *scalaLamParser) cur() scalaToken {
	if p.pos >= len(p.toks) {
		return p.toks[len(p.toks)-1]
	}
	return p.toks[p.pos]
}

func (p *scalaLamParser) peek(offset int) scalaToken {
	idx := p.pos + offset
	if idx < 0 {
		idx = 0
	}
	if idx >= len(p.toks) {
		return p.toks[len(p.toks)-1]
	}
	return p.toks[idx]
}

func (p *scalaLamParser) next() scalaToken {
	t := p.cur()
	if p.pos < len(p.toks)-1 {
		p.pos++
	}
	return t
}

func (p *scalaLamParser) skipSeps() {
	for p.cur().Kind == sTokNL || p.cur().Kind == sTokSemi {
		p.next()
	}
}

func (p *scalaLamParser) skipNLs() {
	for p.cur().Kind == sTokNL {
		p.next()
	}
}

func (p *scalaLamParser) errAt(tok scalaToken, format string, args ...any) error {
	return fmt.Errorf("%s: %s", tok.posStr(p.label), fmt.Sprintf(format, args...))
}

func (p *scalaLamParser) expect(k scalaTokKind, desc string) (scalaToken, error) {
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

func (p *scalaLamParser) checkTargetedTokenDiag(tok scalaToken) error {
	switch tok.Kind {
	case sTokVar:
		return p.errAt(tok, "'var' mutable variables are not supported in Laminate; use immutable 'val' bindings (or '.foldLeft' for register state)")
	case sTokEq:
		return p.errAt(tok, "mutable assignment '=' is not supported in Laminate (all bindings are immutable 'val's; use '==' for equality)")
	case sTokWhile:
		return p.errAt(tok, "'while' loops are not supported in Laminate; use bounded '(0 until K).foldLeft(init) { ... }' or 'x.solves(resTol) { ... }'")
	case sTokFor:
		return p.errAt(tok, "'for' loops/comprehensions are not supported in Laminate; use '.map' or '.foldLeft'")
	case sTokReturn:
		return p.errAt(tok, "'return' statements are not supported in Laminate; blocks evaluate to their final expression")
	case sTokMatch:
		return p.errAt(tok, "'match' pattern matching is not supported in Laminate; use 'if (cond) a else b', 'select(cond, a, b)', or 'val (a, b) = pair' tuple destructuring")
	case sTokCase:
		return p.errAt(tok, "pattern 'case' is not supported in Laminate (only top-level 'case class' declarations are allowed; tuple lambdas untuple automatically via '{ (a, b) => ... }')")
	case sTokKernel:
		return p.errAt(tok, "'kernel def' entrypoints are only allowed in typed .lay files, not untyped .lam files")
	case sTokType, sTokOpaque:
		return p.errAt(tok, "'type' / 'opaque type' declarations are only allowed in typed .lay files, not untyped .lam files")
	case sTokGrad:
		return p.errAt(tok, "'grad' override blocks are only allowed in typed .lay files, not untyped .lam files")
	case sTokAnnot:
		if tok.Text == "synthesized" {
			return p.errAt(tok, "'@synthesized' blocks are inspection-only 'lam grad' output and cannot appear in source files")
		}
		if tok.Text == "grad" {
			return p.errAt(tok, "'@grad' annotations are only allowed on declarations in typed .lay files, not untyped .lam files")
		}
		return p.errAt(tok, "unsupported annotation '@%s' in .lam file", tok.Text)
	}
	return nil
}

func (p *scalaLamParser) freshSSAName(base string, used map[string]bool) string {
	clean := strings.TrimRight(base, "_")
	if clean == "" {
		clean = "_tmp"
	}
	if !used[base] && base != "" && !strings.Contains(base, "__") && !isReservedScalaLamIdent(base) {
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

func isReservedScalaIdent(name string) bool {
	switch name {
	case "_", "self", "this", "true", "false", "select", "Arr", "Solver", "Halo":
		return true
	}
	_, isKw := scalaKeywordKindForMode(name, true)
	return isKw
}

func isReservedScalaLamIdent(name string) bool {
	switch name {
	case "_", "self", "this", "true", "false", "select", "Arr", "Solver", "Halo":
		return true
	}
	_, isKw := scalaKeywordKindForMode(name, false)
	return isKw
}

func isForbiddenScalaTypeName(name string) bool {
	switch name {
	case "Float", "Int", "Num", "Bool", "Arr",
		"F32", "F64", "I32", "Val", "View", "Buf", "Buf2D", "Stencil6",
		"Solver", "Halo", "Value", "Number", "Tuple", "Array", "Buffer", "ZeroCot":
		return true
	}
	return false
}

func (p *scalaLamParser) parseFile() (*rawScalaLamFile, error) {
	rf := &rawScalaLamFile{Label: p.label}
	p.skipSeps()

	// Optional `package a.b.c`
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

	// Zero or more `import ...` declarations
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

	// Top-level `.lam` declarations
	for p.cur().Kind != sTokEOF {
		tok := p.cur()
		switch tok.Kind {
		case sTokPackage:
			return nil, p.errAt(tok, "'package' declaration must appear at the very top of the file before imports and declarations")
		case sTokImport:
			return nil, p.errAt(tok, "'import' declarations must appear at the top of the file before top-level declarations")
		case sTokCase:
			sh, methods, err := p.parseCaseClassDecl()
			if err != nil {
				return nil, err
			}
			rf.Shapes = append(rf.Shapes, sh)
			rf.Methods = append(rf.Methods, methods...)
		case sTokExtension:
			methods, err := p.parseExtensionDecl()
			if err != nil {
				return nil, err
			}
			rf.Methods = append(rf.Methods, methods...)
		case sTokVal:
			cd, err := p.parseTopValDecl()
			if err != nil {
				return nil, err
			}
			rf.Consts = append(rf.Consts, cd)
		case sTokDef:
			md, err := p.parseDefDecl(false, "")
			if err != nil {
				return nil, err
			}
			rf.Methods = append(rf.Methods, md)
		default:
			if tok.Kind == sTokIdent {
				switch tok.Text {
				case "kernel":
					return nil, p.errAt(tok, "'kernel def' entrypoints are only allowed in typed .lay files, not untyped .lam files")
				case "type", "opaque":
					return nil, p.errAt(tok, "'type' / 'opaque type' declarations are only allowed in typed .lay files, not untyped .lam files")
				case "grad":
					return nil, p.errAt(tok, "'grad' override blocks are only allowed in typed .lay files, not untyped .lam files")
				}
			}
			if err := p.checkTargetedTokenDiag(tok); err != nil {
				return nil, err
			}
			return nil, p.errAt(tok, "expected top-level declaration ('case class', 'extension', 'val', or 'def'), got %q", tok.Text)
		}
		p.skipSeps()
	}

	return rf, nil
}

func (p *scalaLamParser) parsePackageQualIdent(requireLower bool) (string, error) {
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
		// Stop before `.*` or `.{` in `import` paths!
		nextK := p.peek(1).Kind
		if nextK == sTokStar || nextK == sTokLBrace {
			break
		}
		p.next() // consume '.'
	}
	return strings.Join(segs, "."), nil
}

func (p *scalaLamParser) parseImportDecl() (scalaImport, error) {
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
		p.next() // '.'
		if p.cur().Kind == sTokStar {
			p.next()
			imp.Kind = scalaImportWildcard
			return imp, nil
		}
		if p.cur().Kind == sTokLBrace {
			p.next() // '{'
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
	// Bare `import a.b.c` defaults its package qualifier alias to the last segment `c`.
	segs := strings.Split(pkgPath, ".")
	imp.Alias = segs[len(segs)-1]
	return imp, nil
}

func (p *scalaLamParser) tryConsumeImportMemberName() (string, bool) {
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

func scalaTokenOverloadOp(k scalaTokKind) (string, bool) {
	switch k {
	case sTokPlus:
		return "+", true
	case sTokMinus:
		return "-", true
	case sTokStar:
		return "*", true
	case sTokSlash:
		return "/", true
	case sTokPercent:
		return "%", true
	case sTokEqEq:
		return "==", true
	case sTokBangEq:
		return "!=", true
	case sTokLt:
		return "<", true
	case sTokLe:
		return "<=", true
	case sTokGt:
		return ">", true
	case sTokGe:
		return ">=", true
	}
	return "", false
}

func (p *scalaLamParser) parseCaseClassDecl() (ShapeDecl, []MethodDecl, error) {
	caseTok, err := p.expect(sTokCase, "'case'")
	if err != nil {
		return ShapeDecl{}, nil, err
	}
	if p.cur().Kind != sTokClass {
		return ShapeDecl{}, nil, p.errAt(p.cur(), "pattern 'case' is not supported in Laminate; expected 'case class UpperIdent(...)'")
	}
	p.next() // 'class'

	nameTok, err := p.expect(sTokIdent, "case class name")
	if err != nil {
		return ShapeDecl{}, nil, err
	}
	if !isASCIIUpper(nameTok.Text[0]) {
		return ShapeDecl{}, nil, p.errAt(nameTok, "case class name %q must use UpperCamelCase", nameTok.Text)
	}
	if isForbiddenScalaTypeName(nameTok.Text) {
		return ShapeDecl{}, nil, p.errAt(nameTok, "case class name %q collides with a built-in Laminate type/module", nameTok.Text)
	}
	if IsReservedGradShapeName(nameTok.Text) {
		return ShapeDecl{}, nil, p.errAt(nameTok, "case class name %q uses a reserved AD suffix", nameTok.Text)
	}
	if p.cur().Kind == sTokLBracket {
		return ShapeDecl{}, nil, p.errAt(p.cur(), "type/dimension parameter clauses '[...]' are forbidden in untyped .lam files (move parameterized case classes to .lay)")
	}
	if _, err := p.expect(sTokLParen, "'(' after case class name"); err != nil {
		return ShapeDecl{}, nil, err
	}

	var slots []SlotDecl
	fieldSet := map[string]bool{}
	for p.cur().Kind != sTokRParen {
		fTok := p.cur()
		if fTok.Kind == sTokVal || fTok.Kind == sTokVar {
			return ShapeDecl{}, nil, p.errAt(fTok, "case class fields are immutable by default; omit %q before field name", fTok.Text)
		}
		fTok, err := p.expect(sTokIdent, "case class field name")
		if err != nil {
			return ShapeDecl{}, nil, err
		}
		if !isASCIILower(fTok.Text[0]) {
			return ShapeDecl{}, nil, p.errAt(fTok, "case class field %q must use lowerCamelCase", fTok.Text)
		}
		if isReservedScalaLamIdent(fTok.Text) || IsReservedScalaSlotName(fTok.Text) || IsScalaBuiltinMethodOnReceiver(nameTok.Text, fTok.Text) {
			return ShapeDecl{}, nil, p.errAt(fTok, "case class field name %q is reserved", fTok.Text)
		}
		if p.cur().Kind == sTokColon {
			return ShapeDecl{}, nil, p.errAt(p.cur(), "type annotations (': Type') are forbidden on .lam case class fields (declare untyped fields in .lam, or add a companion layout refinement in .lay)")
		}
		if fieldSet[fTok.Text] {
			return ShapeDecl{}, nil, p.errAt(fTok, "duplicate field %q in case class %s", fTok.Text, nameTok.Text)
		}
		fieldSet[fTok.Text] = true
		slots = append(slots, SlotDecl{
			Name: fTok.Text,
			Type: TypeExpr{Kind: TypeBuiltin, Name: "Float"},
		})
		if p.cur().Kind == sTokComma {
			p.next()
			continue
		}
		break
	}
	rpTok, err := p.expect(sTokRParen, "')' closing case class fields")
	if err != nil {
		return ShapeDecl{}, nil, err
	}
	if len(slots) == 0 {
		return ShapeDecl{}, nil, p.errAt(nameTok, "case class %s must declare at least one field", nameTok.Text)
	}

	endByte := rpTok.EndByte
	var methods []MethodDecl

	// Optional `{ def ... }` class body (allow newline before `{` on class header)
	savePos := p.pos
	p.skipNLs()
	if p.cur().Kind == sTokLBrace {
		p.next() // '{'
		p.skipSeps()
		// Pre-scan method headers inside this `case class` body so sibling self-calls (`normSq.sqrt`, `dot(o)`) resolve on `this`.
		methodArs, scanErr := p.prescanClassBodyMethodArities()
		if scanErr != nil {
			return ShapeDecl{}, nil, scanErr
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
				return ShapeDecl{}, nil, err
			}
			if p.cur().Kind != sTokDef {
				return ShapeDecl{}, nil, p.errAt(p.cur(), "only 'def' method declarations are allowed inside a .lam case class body, got %q", p.cur().Text)
			}
			md, err := p.parseDefDecl(true, nameTok.Text)
			if err != nil {
				return ShapeDecl{}, nil, err
			}
			if fieldSet[md.Selector] {
				return ShapeDecl{}, nil, p.errAt(nameTok, "method %q in case class %s collides with field %q", md.Selector, nameTok.Text, md.Selector)
			}
			methods = append(methods, md)
			p.skipSeps()
		}
		rbTok, err := p.expect(sTokRBrace, "'}' closing case class body")
		if err != nil {
			return ShapeDecl{}, nil, err
		}
		endByte = rbTok.EndByte
	} else {
		p.pos = savePos
	}

	sh := ShapeDecl{
		Name:      nameTok.Text,
		Untyped:   true,
		Slots:     slots,
		StartByte: caseTok.StartByte,
		EndByte:   endByte,
	}
	return sh, methods, nil
}

func (p *scalaLamParser) prescanClassBodyMethodArities() (map[string][]int, error) {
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
			p.next() // 'def'
			name, _, err := p.parseDefName()
			if err != nil {
				return nil, err
			}
			var ars []int
			for p.cur().Kind == sTokLParen {
				p.next()
				cnt := 0
				for p.cur().Kind != sTokRParen && p.cur().Kind != sTokEOF {
					if p.cur().Kind == sTokIdent {
						cnt++
					}
					p.next()
					if p.cur().Kind == sTokComma {
						p.next()
					}
				}
				if p.cur().Kind == sTokRParen {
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

func mapScalaLamReceiverTag(tag string) (string, error) {
	switch tag {
	case "Float":
		return "Float", nil
	case "Int":
		return "Int", nil
	case "Num":
		return "Number", nil
	case "Bool":
		return "Bool", nil
	case "Arr":
		return "Array", nil
	case "F32", "F64", "I32", "Val", "View", "Buf", "Buf2D":
		return "", fmt.Errorf("concrete .lay type %q cannot be used as a .lam extension receiver tag (expected Float, Int, Num, Bool, Arr, or a declared case class)", tag)
	case "Solver", "Halo", "Value", "Number", "Tuple", "Array", "Buffer", "ZeroCot":
		return "", fmt.Errorf("invalid .lam extension receiver tag %q (expected Float, Int, Num, Bool, Arr, or a declared case class)", tag)
	}
	if !isASCIIUpper(tag[0]) {
		return "", fmt.Errorf(".lam extension receiver tag %q must be UpperCamelCase (Float, Int, Num, Bool, Arr, or a case class)", tag)
	}
	return tag, nil
}

func (p *scalaLamParser) parseExtensionDecl() ([]MethodDecl, error) {
	extTok, err := p.expect(sTokExtension, "'extension'")
	if err != nil {
		return nil, err
	}
	if p.cur().Kind == sTokLBracket {
		return nil, p.errAt(p.cur(), "type/dimension parameter clauses '[...]' on 'extension' are only allowed in typed .lay files, not .lam")
	}
	if _, err := p.expect(sTokLParen, "'(' after 'extension'"); err != nil {
		return nil, err
	}
	recvVarTok, err := p.expect(sTokIdent, "extension receiver parameter name")
	if err != nil {
		return nil, err
	}
	if !isASCIILower(recvVarTok.Text[0]) || isReservedScalaLamIdent(recvVarTok.Text) {
		return nil, p.errAt(recvVarTok, "extension receiver parameter %q must be a lowerCamelCase variable name", recvVarTok.Text)
	}
	if p.cur().Kind != sTokColon {
		return nil, p.errAt(p.cur(), "'extension (%s)' requires a nominal receiver tag (e.g. 'extension (%s: Float)' or a case class name)", recvVarTok.Text, recvVarTok.Text)
	}
	p.next() // ':'

	// Allow optional `alias.CaseClass` or `ReceiverTag`
	tagTok, err := p.expect(sTokIdent, "extension receiver tag")
	if err != nil {
		return nil, err
	}
	tagText := tagTok.Text
	if p.cur().Kind == sTokDot {
		p.next()
		subTok, err := p.expect(sTokIdent, "case class name after '.'")
		if err != nil {
			return nil, err
		}
		tagText = tagText + "." + subTok.Text
	}
	if p.cur().Kind == sTokLBracket {
		return nil, p.errAt(p.cur(), "parameterized receiver types (e.g. '%s[...]') are only allowed in typed .lay files, not .lam", tagText)
	}
	var recvTag string
	if strings.Contains(tagText, ".") {
		// Qualified imported case class `alias.Shape`: keep `alias.Shape` until `scala_loader.go` resolves `alias`!
		parts := strings.SplitN(tagText, ".", 2)
		if !isASCIIUpper(parts[1][0]) {
			return nil, p.errAt(tagTok, "extension receiver %q must name a case class", tagText)
		}
		recvTag = tagText
	} else {
		var tagErr error
		recvTag, tagErr = mapScalaLamReceiverTag(tagText)
		if tagErr != nil {
			return nil, p.errAt(tagTok, "%s", tagErr.Error())
		}
	}
	if _, err := p.expect(sTokRParen, "')' closing extension receiver"); err != nil {
		return nil, err
	}

	p.skipNLs()
	if _, err := p.expect(sTokLBrace, "'{' opening extension body"); err != nil {
		return nil, err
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

	var methods []MethodDecl
	for p.cur().Kind != sTokRBrace && p.cur().Kind != sTokEOF {
		if err := p.checkTargetedTokenDiag(p.cur()); err != nil {
			return nil, err
		}
		if p.cur().Kind != sTokDef {
			return nil, p.errAt(p.cur(), "only 'def' method declarations are allowed inside an 'extension' block, got %q", p.cur().Text)
		}
		md, err := p.parseDefDecl(true, recvTag)
		if err != nil {
			return nil, err
		}
		methods = append(methods, md)
		p.skipSeps()
	}
	if _, err := p.expect(sTokRBrace, "'}' closing extension body"); err != nil {
		return nil, err
	}
	if len(methods) == 0 {
		return nil, p.errAt(extTok, "'extension' block must declare at least one 'def' method")
	}
	return methods, nil
}

func (p *scalaLamParser) parseTopValDecl() (ConstDecl, error) {
	valTok, err := p.expect(sTokVal, "'val'")
	if err != nil {
		return ConstDecl{}, err
	}
	if p.cur().Kind == sTokLParen || p.cur().Kind == sTokUnderscore {
		return ConstDecl{}, p.errAt(p.cur(), "top-level 'val' constant must bind a single UpperCamelCase identifier (e.g. 'val Gauss9 = ...')")
	}
	nameTok, err := p.expect(sTokIdent, "top-level constant name")
	if err != nil {
		return ConstDecl{}, err
	}
	if !isASCIIUpper(nameTok.Text[0]) {
		return ConstDecl{}, p.errAt(nameTok, "top-level 'val' constant %q must use UpperCamelCase (e.g. 'val %s%s = ...')",
			nameTok.Text, strings.ToUpper(nameTok.Text[:1]), nameTok.Text[1:])
	}
	if isForbiddenScalaTypeName(nameTok.Text) {
		return ConstDecl{}, p.errAt(nameTok, "top-level constant name %q collides with a built-in Laminate type/module", nameTok.Text)
	}
	if p.cur().Kind == sTokColon {
		return ConstDecl{}, p.errAt(p.cur(), "type annotations (': Type') are forbidden in untyped .lam files")
	}
	if _, err := p.expect(sTokEq, "'=' in top-level 'val' declaration"); err != nil {
		return ConstDecl{}, err
	}

	scope := map[string]string{}
	used := map[string]bool{}
	valExpr, lifted, err := p.parseExprInScope(scope, used, nil)
	if err != nil {
		return ConstDecl{}, err
	}
	if len(lifted.Assigns) > 0 {
		lifted.Result = valExpr
		blk := Expr{Kind: ExprBlock, BlockBody: &lifted}
		valExpr = MakePrimSend(DialectScala, OpApplyQuot, &blk)
	}
	return ConstDecl{
		Name:      nameTok.Text,
		Value:     valExpr,
		StartByte: valTok.StartByte,
		EndByte:   p.cur().StartByte,
	}, nil
}

func (p *scalaLamParser) parseDefName() (string, scalaToken, error) {
	tok := p.cur()
	if tok.Kind == sTokIdent {
		if tok.Text == "unary_-" {
			p.next()
			return "unary_-", tok, nil
		}
		if !isASCIILower(tok.Text[0]) {
			return "", tok, p.errAt(tok, "function/method name %q must use lowerCamelCase", tok.Text)
		}
		if isReservedScalaLamIdent(tok.Text) {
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

func (p *scalaLamParser) parseDefDecl(isInstance bool, receiver string) (MethodDecl, error) {
	defTok, err := p.expect(sTokDef, "'def'")
	if err != nil {
		return MethodDecl{}, err
	}
	name, nameTok, err := p.parseDefName()
	if err != nil {
		return MethodDecl{}, err
	}
	if !isInstance && IsScalaOverloadableOperator(name) {
		return MethodDecl{}, p.errAt(nameTok, "operator 'def %s' must be declared inside a 'case class' or 'extension' block, not as a top-level function", name)
	}
	if p.cur().Kind == sTokLBracket {
		return MethodDecl{}, p.errAt(p.cur(), "type/dimension parameter clauses '[...]' are forbidden in untyped .lam files (move parameterized functions to .lay)")
	}

	var clauses [][]string
	var allParams []string
	paramSet := map[string]bool{}
	for p.cur().Kind == sTokLParen {
		p.next() // '('
		var clause []string
		for p.cur().Kind != sTokRParen {
			pTok, err := p.expect(sTokIdent, "parameter name")
			if err != nil {
				return MethodDecl{}, err
			}
			if !isASCIILower(pTok.Text[0]) || isReservedScalaLamIdent(pTok.Text) {
				return MethodDecl{}, p.errAt(pTok, "parameter name %q must be a non-reserved lowerCamelCase identifier", pTok.Text)
			}
			if p.cur().Kind == sTokColon {
				return MethodDecl{}, p.errAt(p.cur(), "type annotations (': Type') are forbidden on .lam function parameters (move typed functions to .lay)")
			}
			if isInstance && p.extRecvParam != "" && pTok.Text == p.extRecvParam {
				return MethodDecl{}, p.errAt(pTok, "parameter %q shadows extension receiver parameter %q", pTok.Text, p.extRecvParam)
			}
			if paramSet[pTok.Text] {
				return MethodDecl{}, p.errAt(pTok, "duplicate parameter %q in 'def %s'", pTok.Text, name)
			}
			paramSet[pTok.Text] = true
			clause = append(clause, pTok.Text)
			allParams = append(allParams, pTok.Text)
			if p.cur().Kind == sTokComma {
				p.next()
				continue
			}
			break
		}
		if _, err := p.expect(sTokRParen, "')' closing parameter list"); err != nil {
			return MethodDecl{}, err
		}
		clauses = append(clauses, clause)
	}

	if name == "unary_-" && len(allParams) != 0 {
		return MethodDecl{}, p.errAt(nameTok, "'def unary_-' cannot take parameters")
	}
	if IsScalaOverloadableOperator(name) && name != "unary_-" && len(allParams) != 1 {
		return MethodDecl{}, p.errAt(nameTok, "binary operator 'def %s' must declare exactly 1 parameter, got %d", name, len(allParams))
	}
	if p.cur().Kind == sTokColon {
		return MethodDecl{}, p.errAt(p.cur(), "return type annotations (': Type') are forbidden in untyped .lam files (move typed functions to .lay)")
	}
	if _, err := p.expect(sTokEq, "'=' in 'def' declaration"); err != nil {
		return MethodDecl{}, err
	}

	scope := make(map[string]string, len(allParams))
	used := make(map[string]bool, len(allParams)+2)
	if isInstance && p.extRecvParam != "" {
		used[p.extRecvParam] = true
	}
	for _, pn := range allParams {
		scope[pn] = pn
		used[pn] = true
	}

	body, err := p.parseDefBody(scope, used)
	if err != nil {
		return MethodDecl{}, err
	}

	return MethodDecl{
		IsInstance:   isInstance,
		Receiver:     receiver,
		Selector:     name,
		IsBinary:     IsScalaOverloadableOperator(name) && name != "unary_-",
		Params:       allParams,
		ParamClauses: clauses,
		Body:         body,
		StartByte:    defTok.StartByte,
		EndByte:      p.cur().StartByte,
	}, nil
}

func (p *scalaLamParser) parseDefBody(scope map[string]string, used map[string]bool) (Body, error) {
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

// looksLikeBlockLambdaAtLBrace reports whether the current `{` starts `{ params => ... }`.
func (p *scalaLamParser) looksLikeBlockLambdaAtLBrace() bool {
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

func (p *scalaLamParser) findMatchingRParen(openIdx int) (int, bool) {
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
			// Parameter pattern lists `(a, (b, c))` never contain braces.
			return 0, false
		}
	}
	return 0, false
}

func cloneStringMap(m map[string]string) map[string]string {
	out := make(map[string]string, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

func (p *scalaLamParser) parseBracedBody(outerScope map[string]string, used map[string]bool) (Body, error) {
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
			valTok := p.next() // 'val'
			pat, err := p.parsePattern()
			if err != nil {
				return Body{}, err
			}
			if p.cur().Kind == sTokColon {
				return Body{}, p.errAt(p.cur(), "type annotations (': Type') are forbidden on local 'val' bindings in untyped .lam files")
			}
			if _, err := p.expect(sTokEq, "'=' after 'val' pattern"); err != nil {
				return Body{}, err
			}
			rhs, _, err := p.parseExprInScope(scope, used, &body)
			if err != nil {
				return Body{}, err
			}
			p.bindPatternIntoBody(&body, pat, rhs, scope, used)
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

		// Must be the final result expression!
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

func (p *scalaLamParser) parsePattern() (scalaPat, error) {
	tok := p.cur()
	switch tok.Kind {
	case sTokUnderscore:
		p.next()
		return scalaPat{IsWild: true, Line: tok.Line, Col: tok.Col}, nil
	case sTokIdent:
		if !isASCIILower(tok.Text[0]) || isReservedScalaLamIdent(tok.Text) {
			return scalaPat{}, p.errAt(tok, "bound variable %q must use lowerCamelCase", tok.Text)
		}
		p.next()
		return scalaPat{Ident: tok.Text, Line: tok.Line, Col: tok.Col}, nil
	case sTokLParen:
		p.next() // '('
		var elems []scalaPat
		seen := map[string]bool{}
		if err := p.collectPatternTupleElems(&elems, seen); err != nil {
			return scalaPat{}, err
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

func (p *scalaLamParser) collectPatternTupleElems(elems *[]scalaPat, seen map[string]bool) error {
	for p.cur().Kind != sTokRParen {
		sub, err := p.parsePattern()
		if err != nil {
			return err
		}
		if err := p.checkPatternDuplicates(sub, seen); err != nil {
			return err
		}
		*elems = append(*elems, sub)
		if p.cur().Kind == sTokComma {
			p.next()
			continue
		}
		break
	}
	return nil
}

func (p *scalaLamParser) checkPatternDuplicates(pat scalaPat, seen map[string]bool) error {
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

func (p *scalaLamParser) bindPatternIntoBody(body *Body, pat scalaPat, rhs Expr, scope map[string]string, used map[string]bool) {
	if pat.IsWild {
		ign := p.freshSSAName("_ign", used)
		body.Temps = append(body.Temps, ign)
		body.Assigns = append(body.Assigns, AssignStmt{Var: ign, Value: rhs})
		return
	}
	if pat.Ident != "" {
		ssa := p.freshSSAName(pat.Ident, used)
		body.Temps = append(body.Temps, ssa)
		body.Assigns = append(body.Assigns, AssignStmt{Var: ssa, Value: rhs})
		scope[pat.Ident] = ssa
		return
	}
	// Tuple pattern `(p1, p2, ...)`: flatten nested tuple sub-patterns via fresh SSA temps.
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
	body.Assigns = append(body.Assigns, AssignStmt{TuplePat: names, StrictTupleArity: true, Value: rhs})
	for _, nw := range nested {
		p.bindPatternIntoBody(body, nw.pat, Expr{Kind: ExprIdent, Sym: nw.tempVar}, scope, used)
	}
}

// parseExprInScope parses an Expr, hoisting any nested scoped `{ val ...; res }` blocks into `sink`
// when `sink != nil` (or returning them in `lifted` when `sink == nil`, e.g. top-level `val`).
func (p *scalaLamParser) parseExprInScope(scope map[string]string, used map[string]bool, sink *Body) (Expr, Body, error) {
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

// Tier 10: `if (c) t else f` and `params => body` (§3.3)
func (p *scalaLamParser) parseExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	tok := p.cur()
	if err := p.checkTargetedTokenDiag(tok); err != nil {
		return Expr{}, err
	}
	if tok.Kind == sTokIf {
		return p.parseIfExpr(scope, used, sink)
	}
	// Single-param `x => body` or `_ => body`
	if (tok.Kind == sTokIdent || tok.Kind == sTokUnderscore) && p.peek(1).Kind == sTokFatArrow {
		pat, err := p.parsePattern()
		if err != nil {
			return Expr{}, err
		}
		p.next() // '=>'
		return p.finishArrowLambda([]scalaPat{pat}, scope)
	}
	// Multi-param `(a, b) => body` or `() => body`
	if tok.Kind == sTokLParen {
		if closeIdx, ok := p.findMatchingRParen(p.pos); ok && closeIdx+1 < len(p.toks) && p.toks[closeIdx+1].Kind == sTokFatArrow {
			pats, err := p.parseParenLambdaParams()
			if err != nil {
				return Expr{}, err
			}
			p.next() // '=>'
			return p.finishArrowLambda(pats, scope)
		}
	}
	return p.parseOrExpr(scope, used, sink)
}

func (p *scalaLamParser) parseParenLambdaParams() ([]scalaPat, error) {
	if _, err := p.expect(sTokLParen, "'('"); err != nil {
		return nil, err
	}
	var pats []scalaPat
	seen := map[string]bool{}
	for p.cur().Kind != sTokRParen {
		pat, err := p.parsePattern()
		if err != nil {
			return nil, err
		}
		if p.cur().Kind == sTokColon {
			return nil, p.errAt(p.cur(), "type annotations (': Type') are forbidden on lambda parameters in untyped .lam files")
		}
		if err := p.checkPatternDuplicates(pat, seen); err != nil {
			return nil, err
		}
		pats = append(pats, pat)
		if p.cur().Kind == sTokComma {
			p.next()
			continue
		}
		break
	}
	if _, err := p.expect(sTokRParen, "')' closing lambda parameters"); err != nil {
		return nil, err
	}
	return pats, nil
}

func (p *scalaLamParser) finishArrowLambda(pats []scalaPat, outerScope map[string]string) (Expr, error) {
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
		Kind:      ExprBlock,
		BlockPars: pars,
		BlockBody: &body,
	}, nil
}

func (p *scalaLamParser) parseBlockLambda(outerScope map[string]string) (Expr, error) {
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
	if (p.cur().Kind == sTokIdent || p.cur().Kind == sTokUnderscore) && p.peek(1).Kind == sTokFatArrow {
		pat, err := p.parsePattern()
		if err != nil {
			return Expr{}, err
		}
		p.next() // '=>'
		pats = []scalaPat{pat}
	} else if p.cur().Kind == sTokLParen {
		if closeIdx, ok := p.findMatchingRParen(p.pos); ok && closeIdx+1 < len(p.toks) && p.toks[closeIdx+1].Kind == sTokFatArrow {
			parsedPats, err := p.parseParenLambdaParams()
			if err != nil {
				return Expr{}, err
			}
			p.next() // '=>'
			pats = parsedPats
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
			if p.cur().Kind == sTokColon {
				return Expr{}, p.errAt(p.cur(), "type annotations (': Type') are forbidden on local 'val' bindings in untyped .lam files")
			}
			if _, err := p.expect(sTokEq, "'=' after 'val' pattern"); err != nil {
				return Expr{}, err
			}
			rhs, err := p.parseExpr(lamScope, lamUsed, &body)
			if err != nil {
				return Expr{}, err
			}
			p.bindPatternIntoBody(&body, pat, rhs, lamScope, lamUsed)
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
			Kind:      ExprBlock,
			BlockPars: pars,
			BlockBody: &body,
		}, nil
	}
}

func (p *scalaLamParser) bindLambdaParams(body *Body, pats []scalaPat, scope map[string]string, used map[string]bool) []string {
	pars := make([]string, len(pats))
	for i, pat := range pats {
		switch {
		case pat.IsWild:
			pn := p.freshSSAName("_wild", used)
			pars[i] = pn
		case pat.Ident != "":
			pn := p.freshSSAName(pat.Ident, used)
			pars[i] = pn
			scope[pat.Ident] = pn
		default:
			pn := p.freshSSAName("_par", used)
			pars[i] = pn
			p.bindPatternIntoBody(body, pat, Expr{Kind: ExprIdent, Sym: pn}, scope, used)
		}
	}
	return pars
}

// untupleLambdaForUnaryCombinator implements Scala 3 automatic tuple untupling (§3.2):
// `{ (x, y) => body }` passed to a 1-arg combinator (`map`, `solves`) lowers to `{ _tup => val (x, y) = _tup; body }`.
func (p *scalaLamParser) untupleLambdaForUnaryCombinator(lam Expr) Expr {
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
	destructure := AssignStmt{
		TuplePat:         append([]string(nil), lam.BlockPars...),
		StrictTupleArity: true,
		Value:            Expr{Kind: ExprIdent, Sym: tupPar},
	}
	newAssigns := make([]AssignStmt, 0, 1+len(lam.BlockBody.Assigns))
	newAssigns = append(newAssigns, destructure)
	newAssigns = append(newAssigns, lam.BlockBody.Assigns...)
	newBody := Body{
		Temps:   newTemps,
		Assigns: newAssigns,
		Result:  lam.BlockBody.Result,
	}
	return Expr{
		Kind:      ExprBlock,
		BlockPars: []string{tupPar},
		BlockBody: &newBody,
	}
}

func (p *scalaLamParser) parseIfExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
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
			return Expr{Kind: ExprBlock, BlockBody: &b}, nil
		}
		var b Body
		res, err := p.parseExpr(armScope, armUsed, &b)
		if err != nil {
			return Expr{}, err
		}
		b.Result = res
		return Expr{Kind: ExprBlock, BlockBody: &b}, nil
	}

	thenBlk, err := parseArmBlock()
	if err != nil {
		return Expr{}, err
	}
	if p.cur().Kind != sTokElse {
		return Expr{}, p.errAt(ifTok, "'if' expression in Laminate always requires an 'else' branch")
	}
	p.next() // 'else'
	p.skipNLs()
	elseBlk, err := parseArmBlock()
	if err != nil {
		return Expr{}, err
	}
	return MakePrimSend(DialectScala, OpIf, &cond, thenBlk, elseBlk), nil
}

// Tier 9: `||` (left-associative)
func (p *scalaLamParser) parseOrExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	lhs, err := p.parseAndExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	for p.cur().Kind == sTokOrOr {
		p.next()
		rhs, err := p.parseAndExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		lhs = MakePrimSend(DialectScala, OpOr, &lhs, rhs)
	}
	return lhs, nil
}

// Tier 8: `&&` (left-associative)
func (p *scalaLamParser) parseAndExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	lhs, err := p.parseEqExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	for p.cur().Kind == sTokAndAnd {
		p.next()
		rhs, err := p.parseEqExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		lhs = MakePrimSend(DialectScala, OpAnd, &lhs, rhs)
	}
	return lhs, nil
}

// Tier 7: `==`, `!=` (non-associative, §3.3)
func (p *scalaLamParser) parseEqExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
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
		return MakePrimSend(DialectScala, op, &lhs, rhs), nil
	}
	return lhs, nil
}

func (p *scalaLamParser) withSpan(e Expr, tok scalaToken) Expr {
	e.File = p.label
	e.Line = tok.Line
	e.Col = tok.Col
	return e
}

// Tier 6: `<`, `<=`, `>`, `>=` (non-associative, §3.3)
func (p *scalaLamParser) parseRelExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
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

func scalaRelOp(k scalaTokKind) (PrimOp, bool) {
	switch k {
	case sTokLt:
		return OpLt, true
	case sTokLe:
		return OpLe, true
	case sTokGt:
		return OpGt, true
	case sTokGe:
		return OpGe, true
	}
	return OpNone, false
}

// Tier 5: `0 until n` (non-associative; lower bound must be literal `0`, §3.3 & §5.1)
func (p *scalaLamParser) parseRangeExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	lhs, err := p.parseAddExpr(scope, used, sink)
	if err != nil {
		return Expr{}, err
	}
	if p.cur().Kind == sTokUntil {
		uTok := p.next()
		if lhs.Kind != ExprInt || lhs.IntVal != 0 {
			return Expr{}, p.errAt(uTok, "'until' range lower bound must be integer literal 0 (e.g. '0 until K')")
		}
		rhs, err := p.parseAddExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		if p.cur().Kind == sTokUntil {
			return Expr{}, p.errAt(p.cur(), "'until' ranges are non-associative")
		}
		return MakePrimSend(DialectScala, OpIota, &rhs), nil
	}
	return lhs, nil
}

// Tier 4: `+`, `-` (left-associative)
func (p *scalaLamParser) parseAddExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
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
		lhs = MakePrimSend(DialectScala, op, &lhs, rhs)
	}
	return lhs, nil
}

// Tier 3: `*`, `/`, `%` (left-associative)
func (p *scalaLamParser) parseMulExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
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
		lhs = MakePrimSend(DialectScala, op, &lhs, rhs)
	}
	return lhs, nil
}

// Tier 2: `-x`, `!b` (right-to-left, §3.3)
func (p *scalaLamParser) parsePrefixExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
	switch p.cur().Kind {
	case sTokMinus:
		p.next()
		// Fold negative integer/float literals directly (`-1`, `-1.5`) so `-1` is an `IntLit` (e.g. `rotate(-1)`).
		if p.cur().Kind == sTokInt && p.peek(1).Kind != sTokDot {
			tok := p.next()
			v, err := strconv.ParseInt("-"+tok.Text, 10, 32)
			if err != nil {
				return Expr{}, p.errAt(tok, "integer literal %q overflows 32-bit signed integer", "-"+tok.Text)
			}
			return Expr{Kind: ExprInt, IntVal: v}, nil
		}
		if p.cur().Kind == sTokFloat && p.peek(1).Kind != sTokDot {
			tok := p.cur()
			if tok.FloatSuffix != 0 {
				return Expr{}, p.errAt(tok, "float literal suffix '%c' is only valid in typed .lay files; write bare %s (or .toF32/.toF64) in .lam", tok.FloatSuffix, "-"+tok.Text)
			}
			p.next()
			f, err := strconv.ParseFloat("-"+tok.Text, 64)
			if err != nil {
				return Expr{}, p.errAt(tok, "invalid float literal %q: %v", "-"+tok.Text, err)
			}
			return Expr{Kind: ExprFloat, FloatVal: f, File: p.label, Line: tok.Line, Col: tok.Col}, nil
		}
		sub, err := p.parsePrefixExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		return MakePrimSend(DialectScala, OpNeg, &sub), nil
	case sTokBang:
		p.next()
		sub, err := p.parsePrefixExpr(scope, used, sink)
		if err != nil {
			return Expr{}, err
		}
		return MakePrimSend(DialectScala, OpNot, &sub), nil
	}
	return p.parsePostfixExpr(scope, used, sink)
}

// Tier 1: Postfix `.f`, `._k`, `(args)`, `{ lambda }` (left-to-right, §3.3)
func (p *scalaLamParser) parsePostfixExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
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

			// Tuple projection `._1`, `._2`, ...
			if idx, isProj, badZero := isScalaTupleProjIdent(mName); isProj || badZero {
				if badZero {
					return Expr{}, p.errAt(mTok, "tuple projections are 1-based (._1, ._2, ...), got %q", "."+mName)
				}
				expr = MakeTupleProj(expr, idx)
				continue
			}
			if mName == "scanLeft" {
				return Expr{}, p.errAt(mTok, "'.scanLeft' is not supported in Laminate; use K-element post-step '.scan(init) { (acc, x) => ... }'")
			}

			// Check if followed by argument clause(s) `(...)` or `{ ... }`
			clauses, err := p.parsePostfixArgClauses(scope, used, sink)
			if err != nil {
				return Expr{}, err
			}
			expr, err = p.buildMemberSend(mTok, expr, mName, clauses)
			if err != nil {
				return Expr{}, err
			}

		case sTokLParen, sTokLBrace:
			callTok := p.cur()
			clauses, err := p.parsePostfixArgClauses(scope, used, sink)
			if err != nil {
				return Expr{}, err
			}
			expr, err = p.buildDirectCall(callTok, expr, clauses)
			if err != nil {
				return Expr{}, err
			}

		default:
			return expr, nil
		}
	}
}

func (p *scalaLamParser) parsePostfixArgClauses(scope map[string]string, used map[string]bool, sink *Body) ([][]scalaCallArg, error) {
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

func (p *scalaLamParser) parseCallArgList(scope map[string]string, used map[string]bool, sink *Body) ([]scalaCallArg, error) {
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
			p.next() // ident
			p.next() // '='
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

func extractArgExprsAndNames(clause []scalaCallArg) ([]Expr, []string, int) {
	exprs := make([]Expr, len(clause))
	var names []string
	namedCount := 0
	for i, a := range clause {
		exprs[i] = a.Expr
		if a.Name != "" {
			if names == nil {
				names = make([]string, len(clause))
			}
			names[i] = a.Name
			namedCount++
		}
	}
	return exprs, names, namedCount
}

func (p *scalaLamParser) applySubsequentClausesAsIndexing(base Expr, extra [][]scalaCallArg, tok scalaToken) (Expr, error) {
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

func (p *scalaLamParser) buildDirectCall(tok scalaToken, callee Expr, clauses [][]scalaCallArg) (Expr, error) {
	if len(clauses) == 0 {
		return callee, nil
	}
	if name, isUnbound := unpackUnboundScalaIdent(callee); isUnbound {
		switch name {
		case "Arr":
			cl0 := clauses[0]
			exprs, names, _ := extractArgExprsAndNames(cl0)
			if len(names) > 0 {
				return Expr{}, p.errAt(tok, "Arr(...) literal does not accept named arguments")
			}
			if len(exprs) == 0 {
				return Expr{}, p.errAt(tok, "Arr(...) literal requires at least 1 element")
			}
			arr := MakeArrLit(exprs...)
			return p.applySubsequentClausesAsIndexing(arr, clauses[1:], tok)

		case "select":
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
			sp := MakeSelectPrec(exprs[0], exprs[1])
			sp.File = p.label
			sp.Line = tok.Line
			sp.Col = tok.Col
			sp.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(sp, clauses[1:], tok)
		}

		// Inside a `case class`, an unqualified call to one of the class's own methods resolves on `this`!
		if p.inInstance && p.classMethodArs != nil {
			if ars, isSelfM := p.classMethodArs[name]; isSelfM && len(ars) > 0 {
				selfE := Expr{Kind: ExprSelf}
				return p.buildUserMethodCallChain(tok, selfE, name, clauses, len(ars))
			}
		}

		// Unqualified static call (`Complex(...)`, `fn(...)`, curried `fn(a)(b)`, or `Gauss9(i)`):
		// Build the first clause as an unresolved static call (`Receiver = &unboundIdent, Selector = ""`)
		// and chain any further clauses via `applySubsequentClausesAsIndexing` so `scala_loader.go` can merge
		// the exact `len(md.ParamClauses)` clauses (while leaving trailing `(i)` as `OpAt`!).
		exprs0, names0, named0 := extractArgExprsAndNames(clauses[0])
		r := callee.Clone()
		first := Expr{
			Kind:          ExprSend,
			Receiver:      &r,
			Args:          exprs0,
			ArgNames:      names0,
			NamedArgCount: named0,
		}
		return p.applySubsequentClausesAsIndexing(first, clauses[1:], tok)
	}

	// Value expression call: array indexing `arr(i)` or closure invocation `f(x)`
	return p.applySubsequentClausesAsIndexing(callee, clauses, tok)
}

func (p *scalaLamParser) buildUserMethodCallChain(tok scalaToken, recv Expr, mName string, clauses [][]scalaCallArg, numMethodClauses int) (Expr, error) {
	if numMethodClauses <= 0 || numMethodClauses > len(clauses) {
		numMethodClauses = 1
	}
	var allArgs []Expr
	var allNames []string
	namedCnt := 0
	r := recv.Clone()
	firstExprs, firstNames, firstNamed := extractArgExprsAndNames(clauses[0])
	allArgs = append(allArgs, firstExprs...)
	allNames = firstNames
	namedCnt += firstNamed
	cur := Expr{
		Kind:          ExprSend,
		Receiver:      &r,
		Selector:      mName,
		Args:          allArgs,
		ArgNames:      allNames,
		NamedArgCount: namedCnt,
	}
	return p.applySubsequentClausesAsIndexing(cur, clauses[1:], tok)
}

func (p *scalaLamParser) buildMemberSend(tok scalaToken, recv Expr, mName string, clauses [][]scalaCallArg) (Expr, error) {
	// Reject `Solver.*` and `Halo.*` in `.lam` with targeted stratification diagnostics.
	if ub, ok := unpackUnboundScalaIdent(recv); ok {
		if ub == "Solver" {
			return Expr{}, p.errAt(tok, "'Solver.%s' is a .lay stage solver and cannot be used inside an untyped .lam file", mName)
		}
		if ub == "Halo" {
			return Expr{}, p.errAt(tok, "'Halo.%s' is a .lay stencil halo mode and cannot be used inside an untyped .lam file", mName)
		}
		if ub == "View" && !p.pkgAliases[ub] {
			return Expr{}, p.errAt(tok, "'View.%s' is a .lay view/stage operation and cannot be used inside an untyped .lam file", mName)
		}
	}

	// Zero-clause property / method access `recv.mName`
	if len(clauses) == 0 {
		// If `recv` is an imported package alias (`alias.Const` or `alias.zeroArgDef`), keep `Selector: mName` for `scala_loader.go`.
		if ub, isUnbound := unpackUnboundScalaIdent(recv); isUnbound && p.pkgAliases[ub] {
			r := recv.Clone()
			return Expr{Kind: ExprSend, Receiver: &r, Selector: mName, Keywords: []string{"\x00prop"}}, nil
		}
		switch mName {
		case "toF32":
			return MakePrimSend(DialectScala, OpToF32, &recv), nil
		case "toF64":
			return MakePrimSend(DialectScala, OpToF64, &recv), nil
		case "toI32":
			return MakePrimSend(DialectScala, OpToI32, &recv), nil
		case "floorI32":
			return MakePrimSend(DialectScala, OpFloorI32, &recv), nil
		case "sin":
			return MakePrimSend(DialectScala, OpSin, &recv), nil
		case "cos":
			return MakePrimSend(DialectScala, OpCos, &recv), nil
		case "exp":
			return MakePrimSend(DialectScala, OpExp, &recv), nil
		case "sqrt":
			return MakePrimSend(DialectScala, OpSqrt, &recv), nil
		case "ln":
			return MakePrimSend(DialectScala, OpLn, &recv), nil
		case "rsqrt":
			return MakePrimSend(DialectScala, OpRsqrt, &recv), nil
		case "size":
			return MakePrimSend(DialectScala, OpSize, &recv), nil
		case "copy":
			return Expr{}, p.errAt(tok, "'.copy(...)' requires at least one 'field = value' named argument")
		case "solves":
			return Expr{}, p.errAt(tok, "'.solves' requires '(resTol) { s => ... }' arguments")
		}
		r := recv.Clone()
		return Expr{Kind: ExprSend, Receiver: &r, Selector: mName}, nil
	}

	// If `recv` is an unbound identifier (`alias.fn(...)` or `alias.Shape(...)` or `Const.map(...)`),
	// wait: if `mName` is a built-in combinator like `Gauss9.map { ... }` or `Gauss9.foldLeft(0.0) { ... }`,
	// could a package define `def map`? Built-in `.copy`, `.toF32`, `.toF64`, `.solves` are reserved everywhere;
	// for `alias.member(...)`, let `scala_loader.go` check if `recv` is a package alias first when we preserve `Selector` —
	// OR only treat `recv` as a value for built-in methods when `recv` is NOT a package alias!
	// Even better: only `.copy`, `.solves`, `.map`, `.zip`, `.rotate`, `.slice`, `.foldLeft`, `.scan` are `.lam` value methods,
	// and if `recv` is an unbound `UpperCamelCase` identifier (`Gauss9`), it CANNOT be a lowercase Scala package alias!
	isCandPkgAlias := false
	if ub, ok := unpackUnboundScalaIdent(recv); ok && p.pkgAliases[ub] {
		isCandPkgAlias = true
	}

	if !isCandPkgAlias {
		switch mName {
		case "toF32", "toF64":
			return Expr{}, p.errAt(tok, "'.%s' takes no arguments (write 'x.%s', without '()')", mName, mName)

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
			cp := MakeCopySend(recv, fields, vals)
			return p.applySubsequentClausesAsIndexing(cp, clauses[1:], tok)

		case "map":
			cl0 := clauses[0]
			exprs, names, _ := extractArgExprsAndNames(cl0)
			if len(names) > 0 || len(exprs) != 1 {
				return Expr{}, p.errAt(tok, "'.map' expects 1 lambda argument (e.g. 'arr.map { x => ... }')")
			}
			fnArg := p.untupleLambdaForUnaryCombinator(exprs[0])
			res := MakePrimSend(DialectScala, OpMap, &recv, fnArg)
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
			res := MakePrimSend(DialectScala, OpZip, &recv, exprs[0])
			res.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

		case "atan2":
			cl0 := clauses[0]
			exprs, names, namedCnt := extractArgExprsAndNames(cl0)
			if len(exprs) != 1 {
				return Expr{}, p.errAt(tok, "'.atan2(x)' expects 1 argument, got %d", len(exprs))
			}
			if len(names) > 0 && names[0] == "x" {
				names = nil
			}
			res := MakePrimSend(DialectScala, OpAtan2, &recv, exprs[0])
			res.ArgNames = names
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
			res := MakePrimSend(DialectScala, OpRotate, &recv, exprs[0])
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
			res := MakePrimSend(DialectScala, OpSlice, &recv, exprs[0], exprs[1])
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
			res := MakePrimSend(DialectScala, OpUpdated, &recv, exprs[0], exprs[1])
			res.NamedArgCount = namedCnt
			return p.applySubsequentClausesAsIndexing(res, clauses[1:], tok)

		case "foldLeft", "scan":
			if len(clauses) < 2 {
				return Expr{}, p.errAt(tok, "'.%s' expects curried '(init) { (acc, x) => ... }' arguments", mName)
			}
			initExprs, initNames, namedCnt0 := extractArgExprsAndNames(clauses[0])
			fnExprs, fnNames, namedCnt1 := extractArgExprsAndNames(clauses[1])
			if len(initExprs) != 1 || len(fnExprs) != 1 || len(fnNames) > 0 {
				return Expr{}, p.errAt(tok, "'.%s' expects 1 initial value and 1 two-parameter combiner '{ (acc, x) => ... }'", mName)
			}
			if len(initNames) > 0 {
				var err error
				initExprs, err = ReorderNamedArgs([]string{"init"}, initExprs, initNames, mName)
				if err != nil {
					return Expr{}, p.errAt(tok, "%s", err.Error())
				}
			}
			op := OpFoldLeft
			if mName == "scan" {
				op = OpScan
			}
			res := MakePrimSend(DialectScala, op, &recv, initExprs[0], fnExprs[0])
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

	return p.buildUserMethodCallChain(tok, recv, mName, clauses, 1)
}

func (p *scalaLamParser) parsePrimaryExpr(scope map[string]string, used map[string]bool, sink *Body) (Expr, error) {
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
		return Expr{Kind: ExprInt, IntVal: v}, nil

	case sTokFloat:
		if tok.FloatSuffix != 0 {
			return Expr{}, p.errAt(tok, "float literal suffix '%c' is only valid in typed .lay files; write bare %s (or .toF32/.toF64) in .lam", tok.FloatSuffix, tok.Text)
		}
		p.next()
		f, err := strconv.ParseFloat(tok.Text, 64)
		if err != nil {
			return Expr{}, p.errAt(tok, "invalid float literal %q: %v", tok.Text, err)
		}
		return Expr{Kind: ExprFloat, FloatVal: f, File: p.label, Line: tok.Line, Col: tok.Col}, nil

	case sTokTrue:
		p.next()
		return Expr{Kind: ExprBool, BoolVal: true}, nil

	case sTokFalse:
		p.next()
		return Expr{Kind: ExprBool, BoolVal: false}, nil

	case sTokIdent:
		p.next()
		name := tok.Text
		if ssa, ok := scope[name]; ok {
			return Expr{Kind: ExprIdent, Sym: ssa}, nil
		}
		if p.inInstance {
			if p.extRecvParam != "" && name == p.extRecvParam {
				return Expr{Kind: ExprSelf}, nil
			}
			if p.classFields != nil && name == "this" {
				return Expr{Kind: ExprSelf}, nil
			}
			if p.classFields != nil && p.classFields[name] {
				selfE := Expr{Kind: ExprSelf}
				return Expr{Kind: ExprSend, Receiver: &selfE, Selector: name}, nil
			}
			// Zero-clause `def m = ...` inside the same `case class` resolves on `this` when not followed by `(`.
			if p.classMethodArs != nil {
				if ars, isSelfM := p.classMethodArs[name]; isSelfM && len(ars) == 0 {
					selfE := Expr{Kind: ExprSelf}
					return Expr{Kind: ExprSend, Receiver: &selfE, Selector: name}, nil
				}
			}
		}
		if name == "this" || name == "self" {
			return Expr{}, p.errAt(tok, "%q is only valid inside a 'case class' method body", name)
		}
		return makeUnboundScalaIdent(name), nil

	case sTokLParen:
		p.next() // '('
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
				p.next() // ','
				if p.cur().Kind == sTokRParen {
					break // allow trailing comma `(a, b,)`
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
			return Expr{Kind: ExprTuple, Tuple: elems}, nil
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
		blk := Expr{Kind: ExprBlock, BlockBody: &blkBody}
		return MakePrimSend(DialectScala, OpApplyQuot, &blk), nil

	default:
		return Expr{}, p.errAt(tok, "unexpected token %q in expression", tok.Text)
	}
}

// ParseScalaBody parses a Scala-lite `.lam` block body expression with `paramNames` in scope
// (defaulting to `x0..x7` when `paramNames` is empty for expression-level unit tests).
func ParseScalaBody(src string, paramNames ...string) (Body, error) {
	if len(paramNames) == 0 {
		paramNames = []string{"x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"}
	}
	wrapped := fmt.Sprintf("package probe\ndef probeBody(%s) = {\n%s\n}\n", strings.Join(paramNames, ", "), src)
	c, err := ParseScalaLam(wrapped)
	if err != nil {
		return Body{}, err
	}
	if len(c.Methods) == 0 {
		return Body{}, fmt.Errorf("internal error: missing probeBody method")
	}
	return c.Methods[0].Body, nil
}
