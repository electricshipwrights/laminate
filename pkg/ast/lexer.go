package ast

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode"
)

// TokenKind classifies Value Smalltalk lexical tokens.
type TokenKind int

const (
	TokEOF TokenKind = iota
	TokLowerIdent
	TokUpperIdent
	TokKeyword    // lowercase-initial identifier followed immediately by ':' (e.g. "rotatePoints:")
	TokBlockParam // ':' followed immediately by lowercase-initial identifier (e.g. ":x")
	TokInt
	TokFloat
	TokBool
	TokString // single-quoted string '...' (top-level import paths)
	TokSymbol // '#ident' compile-time symbol (e.g. #periodic, #zero)
	TokBinOp  // one of the 13 binary operators: + - * / % = ~= < > <= >= &
	TokPipe   // '|' (temps bar, block param terminator, or binary logical OR)
	TokAssign // ':='
	TokMethodArrow // '>>'
	TokReturnArrow // '->'
	TokLParen // '('
	TokRParen // ')'
	TokLBrack // '['
	TokRBrack // ']'
	TokLBrace // '{'
	TokRBrace // '}'
	TokDot    // '.'
	TokComma  // ',' (inside parameterized shape dimension lists `[C, F]`)
)

// Token represents a single lexical token in Value Smalltalk source.
type Token struct {
	Kind      TokenKind
	Text      string
	IntVal    int64
	FloatVal  float64
	BoolVal   bool
	Line      int
	Col       int
	StartByte int
	EndByte   int
	Adjacent  bool // true iff zero whitespace or comments preceded this token
}

func (t Token) CanEndExpr() bool {
	switch t.Kind {
	case TokLowerIdent, TokUpperIdent, TokInt, TokFloat, TokBool, TokSymbol,
		TokRParen, TokRBrack, TokRBrace:
		return true
	}
	return false
}

func isASCIIAlpha(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

func isASCIILower(b byte) bool {
	return b >= 'a' && b <= 'z'
}

func isASCIIUpper(b byte) bool {
	return b >= 'A' && b <= 'Z'
}

func isASCIIDigit(b byte) bool {
	return b >= '0' && b <= '9'
}

func isIdentPart(b byte) bool {
	return isASCIIAlpha(b) || isASCIIDigit(b) || b == '_'
}

// Lex tokenizes Value Smalltalk (.lam / .lay) source text, enforcing §1.1 lexical rules
// and emitting explicit diagnostics when v1 concatenative syntax is encountered.
func Lex(src string) ([]Token, error) {
	var tokens []Token
	n := len(src)
	i := 0
	line := 1
	col := 1
	hadGap := true // start of file is not adjacent to any previous token

	advance := func(count int) {
		for k := 0; k < count; k++ {
			if src[i] == '\n' {
				line++
				col = 1
			} else {
				col++
			}
			i++
		}
	}

	emit := func(tok Token) {
		tok.Adjacent = !hadGap && len(tokens) > 0
		tokens = append(tokens, tok)
		hadGap = false
	}

	for i < n {
		b := src[i]

		// Whitespace
		if b == ' ' || b == '\t' || b == '\r' || b == '\n' || unicode.IsSpace(rune(b)) {
			hadGap = true
			advance(1)
			continue
		}

		// Smalltalk double-quoted comments "..." (may span lines; no nested quotes).
		if b == '"' {
			startLine, startCol := line, col
			hadGap = true
			advance(1)
			for i < n && src[i] != '"' {
				advance(1)
			}
			if i >= n {
				return nil, fmt.Errorf("line %d:%d: unterminated double-quoted comment \"...\"", startLine, startCol)
			}
			advance(1) // closing '"'
			continue
		}

		startByte := i
		startLine, startCol := line, col

		// '#' — either a compile-time symbol (#periodic, #zero) or a rejected v1 line comment.
		if b == '#' {
			if i+1 < n && isASCIIAlpha(src[i+1]) {
				j := i + 1
				for j < n && isIdentPart(src[j]) {
					j++
				}
				sym := src[i+1 : j]
				advance(j - i)
				emit(Token{
					Kind:      TokSymbol,
					Text:      sym,
					Line:      startLine,
					Col:       startCol,
					StartByte: startByte,
					EndByte:   i,
				})
				continue
			}
			return nil, fmt.Errorf("line %d:%d: v1 concatenative syntax detected; Laminate v2 expects Value Smalltalk double-quoted comments \"...\" instead of '#'", startLine, startCol)
		}

		// '@' — v1 entrypoint marker (@problem_id).
		if b == '@' {
			return nil, fmt.Errorf("line %d:%d: v1 concatenative syntax detected; Laminate v2 expects Value Smalltalk 'kernel ... -> ReturnType [ ... ]' instead of '@entrypoint'", startLine, startCol)
		}

		// ';' — v1 terminator / Smalltalk cascade (disallowed everywhere).
		if b == ';' {
			if len(tokens) > 0 && tokens[len(tokens)-1].Text == "import" {
				return nil, fmt.Errorf("line %d:%d: v1 concatenative syntax detected; Laminate v2 expects Value Smalltalk single-quoted import 'path' without ';'", startLine, startCol)
			}
			return nil, fmt.Errorf("line %d:%d: ';' cascades are disallowed (v1 concatenative syntax detected; Laminate v2 expects Value Smalltalk)", startLine, startCol)
		}

		// '^' — Smalltalk non-local return / v1 dup sigil (disallowed everywhere).
		if b == '^' {
			return nil, fmt.Errorf("line %d:%d: '^' return is disallowed in Value Smalltalk; a method or block evaluates to its final expression", startLine, startCol)
		}

		// Single-quoted string literal '...' (used in top-level import declarations).
		if b == '\'' {
			advance(1)
			var sb strings.Builder
			for i < n && src[i] != '\'' {
				if src[i] == '\\' {
					if i+1 >= n {
						return nil, fmt.Errorf("line %d:%d: unterminated escape in string literal", startLine, startCol)
					}
					esc := src[i+1]
					switch esc {
					case '\'', '\\', '"':
						sb.WriteByte(esc)
					case 'n':
						sb.WriteByte('\n')
					case 't':
						sb.WriteByte('\t')
					default:
						sb.WriteByte(esc)
					}
					advance(2)
					continue
				}
				if src[i] == '\n' {
					return nil, fmt.Errorf("line %d:%d: unterminated single-quoted string literal", startLine, startCol)
				}
				sb.WriteByte(src[i])
				advance(1)
			}
			if i >= n {
				return nil, fmt.Errorf("line %d:%d: unterminated single-quoted string literal", startLine, startCol)
			}
			advance(1) // closing '\''
			emit(Token{
				Kind:      TokString,
				Text:      sb.String(),
				Line:      startLine,
				Col:       startCol,
				StartByte: startByte,
				EndByte:   i,
			})
			continue
		}

		// Single-character delimiters
		switch b {
		case '(':
			advance(1)
			emit(Token{Kind: TokLParen, Text: "(", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		case ')':
			advance(1)
			emit(Token{Kind: TokRParen, Text: ")", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		case '[':
			advance(1)
			emit(Token{Kind: TokLBrack, Text: "[", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		case ']':
			advance(1)
			emit(Token{Kind: TokRBrack, Text: "]", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		case '{':
			advance(1)
			emit(Token{Kind: TokLBrace, Text: "{", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		case '}':
			advance(1)
			emit(Token{Kind: TokRBrace, Text: "}", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		case ',':
			advance(1)
			emit(Token{Kind: TokComma, Text: ",", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		case '.':
			if i+1 < n && isASCIIDigit(src[i+1]) {
				j := i + 1
				for j < n && isASCIIDigit(src[j]) {
					j++
				}
				bad := src[i:j]
				return nil, fmt.Errorf("line %d:%d: leading-dot float literal %q is invalid; write \"0%s\"", startLine, startCol, bad, bad)
			}
			advance(1)
			emit(Token{Kind: TokDot, Text: ".", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		case '|':
			if i+1 < n && src[i+1] == '|' {
				return nil, fmt.Errorf("line %d:%d: invalid operator \"||\" (use eager '|' in Value Smalltalk)", startLine, startCol)
			}
			advance(1)
			emit(Token{Kind: TokPipe, Text: "|", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		}

		// ':' — either ':=' assignment, ':ident' block parameter, or v1 ': word ... ;'
		if b == ':' {
			if i+1 < n && src[i+1] == '=' {
				advance(2)
				emit(Token{Kind: TokAssign, Text: ":=", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
				continue
			}
			// At top level (outside `[ ... ]`), bare ':' or ':name' is v1 word definition syntax!
			if len(tokens) == 0 || !isInsideBrackets(tokens) {
				return nil, fmt.Errorf("line %d:%d: v1 concatenative syntax detected; Laminate v2 expects Value Smalltalk methods instead of ': name ... ;'", startLine, startCol)
			}
			if i+1 < n && isASCIILower(src[i+1]) {
				j := i + 1
				for j < n && isIdentPart(src[j]) {
					j++
				}
				paramName := src[i+1 : j]
				advance(j - i)
				emit(Token{
					Kind:      TokBlockParam,
					Text:      paramName,
					Line:      startLine,
					Col:       startCol,
					StartByte: startByte,
					EndByte:   i,
				})
				continue
			}
			if i+1 < n && isASCIIUpper(src[i+1]) {
				j := i + 1
				for j < n && isIdentPart(src[j]) {
					j++
				}
				return nil, fmt.Errorf("line %d:%d: block parameter ':%s' must start with a lowercase letter", startLine, startCol, src[i+1:j])
			}
			return nil, fmt.Errorf("line %d:%d: unexpected ':' (expected ':=' or ':param' inside block)", startLine, startCol)
		}

		// Signed number literals vs binary '+' / '-' and '->'
		prevCanEnd := len(tokens) > 0 && tokens[len(tokens)-1].CanEndExpr()
		if b == '-' && i+1 < n && src[i+1] == '>' {
			advance(2)
			emit(Token{Kind: TokReturnArrow, Text: "->", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		}
		if isASCIIDigit(b) || ((b == '-' || b == '+') && !prevCanEnd && i+1 < n && isASCIIDigit(src[i+1])) {
			tok, consumed, err := scanNumber(src[i:], startLine, startCol, startByte)
			if err != nil {
				return nil, err
			}
			advance(consumed)
			emit(tok)
			continue
		}

		// Multi-char and single-char operators
		if b == '>' && i+1 < n && src[i+1] == '>' {
			advance(2)
			emit(Token{Kind: TokMethodArrow, Text: ">>", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		}
		if b == '~' {
			if i+1 < n && src[i+1] == '=' {
				advance(2)
				emit(Token{Kind: TokBinOp, Text: "~=", Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
				continue
			}
			return nil, fmt.Errorf("line %d:%d: unexpected '~' (use '~=' for inequality; v1 stack sigils are removed in Value Smalltalk)", startLine, startCol)
		}
		if b == '!' && i+1 < n && src[i+1] == '=' {
			return nil, fmt.Errorf("line %d:%d: unknown operator \"!=\" (use '~=' for inequality in Value Smalltalk)", startLine, startCol)
		}
		if b == '=' && i+1 < n && src[i+1] == '=' {
			return nil, fmt.Errorf("line %d:%d: unknown operator \"==\" (use '=' for equality in Value Smalltalk)", startLine, startCol)
		}
		if b == '&' && i+1 < n && src[i+1] == '&' {
			return nil, fmt.Errorf("line %d:%d: unknown operator \"&&\" (use eager '&' in Value Smalltalk)", startLine, startCol)
		}
		if (b == '<' || b == '>') && i+1 < n && src[i+1] == '=' {
			op := src[i : i+2]
			advance(2)
			emit(Token{Kind: TokBinOp, Text: op, Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		}
		switch b {
		case '+', '-', '*', '/', '%', '=', '<', '>', '&':
			// Reject multi-symbol custom operators like '++' or '**'.
			if i+1 < n && isExtraOpChar(src[i+1]) && !(b == '*' || b == '+' || b == '-' || b == '/' || b == '%' || b == '=' || b == '<' || b == '>' || b == '&') {
				return nil, fmt.Errorf("line %d:%d: unsupported binary operator starting at %q", startLine, startCol, src[i:i+2])
			}
			if i+1 < n && (src[i+1] == '*' || src[i+1] == '/' || src[i+1] == '%' || src[i+1] == '=' || src[i+1] == '<' || src[i+1] == '>' || src[i+1] == '&') {
				return nil, fmt.Errorf("line %d:%d: custom binary operator %q is disallowed (restricted to + - * / %% = ~= < > <= >= & |)", startLine, startCol, src[i:i+2])
			}
			if i+1 < n && b == '+' && src[i+1] == '+' {
				return nil, fmt.Errorf("line %d:%d: custom binary operator \"++\" is disallowed", startLine, startCol)
			}
			advance(1)
			emit(Token{Kind: TokBinOp, Text: string(b), Line: startLine, Col: startCol, StartByte: startByte, EndByte: i})
			continue
		}

		// Identifiers & keywords: [A-Za-z][A-Za-z0-9_]*
		if isASCIIAlpha(b) {
			j := i + 1
			for j < n && isIdentPart(src[j]) {
				j++
			}
			ident := src[i:j]
			// Keyword token: 'ident:' (when ':' is NOT ':='!)
			if j < n && src[j] == ':' && !(j+1 < n && src[j+1] == '=') {
				if isASCIIUpper(ident[0]) {
					return nil, fmt.Errorf("line %d:%d: keyword selector \"%s:\" must start with a lowercase letter", startLine, startCol, ident)
				}
				kw := src[i : j+1]
				advance(j + 1 - i)
				emit(Token{
					Kind:      TokKeyword,
					Text:      kw,
					Line:      startLine,
					Col:       startCol,
					StartByte: startByte,
					EndByte:   i,
				})
				continue
			}
			advance(j - i)
			if ident == "true" || ident == "false" {
				emit(Token{
					Kind:      TokBool,
					Text:      ident,
					BoolVal:   ident == "true",
					Line:      startLine,
					Col:       startCol,
					StartByte: startByte,
					EndByte:   i,
				})
				continue
			}
			kind := TokLowerIdent
			if isASCIIUpper(ident[0]) {
				kind = TokUpperIdent
			}
			emit(Token{
				Kind:      kind,
				Text:      ident,
				Line:      startLine,
				Col:       startCol,
				StartByte: startByte,
				EndByte:   i,
			})
			continue
		}

		if b == '_' {
			return nil, fmt.Errorf("line %d:%d: identifiers cannot start with '_' (v1 '_' drop sigil is removed in Value Smalltalk)", startLine, startCol)
		}
		if b == '\\' {
			return nil, fmt.Errorf("line %d:%d: unexpected '\\' (v1 dip sigil is removed in Value Smalltalk)", startLine, startCol)
		}

		return nil, fmt.Errorf("line %d:%d: unexpected character %q", startLine, startCol, b)
	}

	tokens = append(tokens, Token{
		Kind:      TokEOF,
		Line:      line,
		Col:       col,
		StartByte: i,
		EndByte:   i,
	})
	return tokens, nil
}

func isExtraOpChar(b byte) bool {
	switch b {
	case '+', '-', '*', '/', '%', '=', '~', '<', '>', '&', '|', '!', '?':
		return true
	}
	return false
}

func isInsideBrackets(tokens []Token) bool {
	depth := 0
	for _, t := range tokens {
		if t.Kind == TokLBrack {
			depth++
		} else if t.Kind == TokRBrack && depth > 0 {
			depth--
		}
	}
	return depth > 0
}

func scanNumber(rem string, line, col, startByte int) (Token, int, error) {
	j := 0
	n := len(rem)
	if j < n && (rem[j] == '-' || rem[j] == '+') {
		j++
	}
	for j < n && isASCIIDigit(rem[j]) {
		j++
	}
	isFloat := false
	// Fractional part ONLY when '.' is immediately followed by >= 1 digit ('1.' is Int(1) + '.').
	if j+1 < n && rem[j] == '.' && isASCIIDigit(rem[j+1]) {
		isFloat = true
		j += 2
		for j < n && isASCIIDigit(rem[j]) {
			j++
		}
	}
	// Optional exponent part ('1e8', '1e-8', '1.0e-8').
	if j < n && (rem[j] == 'e' || rem[j] == 'E') {
		isFloat = true
		j++
		if j < n && (rem[j] == '+' || rem[j] == '-') {
			j++
		}
		expStart := j
		for j < n && isASCIIDigit(rem[j]) {
			j++
		}
		if j == expStart {
			return Token{}, 0, fmt.Errorf("line %d:%d: malformed float literal exponent in %q", line, col, rem[:j])
		}
	}
	// Reject adjacent identifier letters/underscores immediately glued onto a number (e.g. '123abc').
	if j < n && (isASCIIAlpha(rem[j]) || rem[j] == '_') {
		k := j
		for k < n && isIdentPart(rem[k]) {
			k++
		}
		return Token{}, 0, fmt.Errorf("line %d:%d: invalid number literal %q", line, col, rem[:k])
	}

	raw := rem[:j]
	if isFloat {
		f, err := strconv.ParseFloat(raw, 64)
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return Token{}, 0, fmt.Errorf("line %d:%d: invalid float literal %q", line, col, raw)
		}
		if f != 0.0 {
			af := math.Abs(f)
			if af < 1e-28 || af > 1e35 {
				return Token{}, 0, fmt.Errorf("line %d:%d: nonzero float literal %q (|v| = %g) is outside [1e-28, 1e35] range required for Metal df64 low-limb precision", line, col, raw, af)
			}
		}
		return Token{
			Kind:      TokFloat,
			Text:      raw,
			FloatVal:  f,
			Line:      line,
			Col:       col,
			StartByte: startByte,
			EndByte:   startByte + j,
		}, j, nil
	}

	v, err := strconv.ParseInt(raw, 10, 64)
	if err != nil || v < math.MinInt32 || v > math.MaxInt32 {
		return Token{}, 0, fmt.Errorf("line %d:%d: integer literal %q out of 32-bit signed i32 range", line, col, raw)
	}
	return Token{
		Kind:      TokInt,
		Text:      raw,
		IntVal:    v,
		Line:      line,
		Col:       col,
		StartByte: startByte,
		EndByte:   startByte + j,
	}, j, nil
}
