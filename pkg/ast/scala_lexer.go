package ast

import (
	"fmt"
	"strings"
)

type scalaTokKind int

const (
	sTokEOF scalaTokKind = iota
	sTokNL               // non-elided statement-separator newline (§3.2)
	sTokIdent
	sTokUnderscore // standalone `_`
	sTokInt
	sTokFloat
	sTokAnnot // `@grad`, `@synthesized`, etc. (`Text` excludes `@`)

	// Keywords
	sTokPackage
	sTokImport
	sTokAs
	sTokCase
	sTokClass
	sTokExtension
	sTokDef
	sTokVal
	sTokIf
	sTokElse
	sTokUntil
	sTokTrue
	sTokFalse

	// `.lay`-only keywords (rejected in `.lam` with targeted stratification diagnostics)
	sTokKernel
	sTokType
	sTokGrad
	sTokOpaque

	// Unsupported Scala keywords (rejected with targeted subset diagnostics, §2.1)
	sTokVar
	sTokWhile
	sTokFor
	sTokReturn
	sTokMatch

	// Delimiters & punctuation
	sTokLParen   // (
	sTokRParen   // )
	sTokLBracket // [
	sTokRBracket // ]
	sTokLBrace   // {
	sTokRBrace   // }
	sTokComma    // ,
	sTokSemi     // ;
	sTokDot      // .
	sTokColon    // :
	sTokEq       // =
	sTokFatArrow // =>

	// Operators
	sTokPlus   // +
	sTokMinus  // -
	sTokStar   // *
	sTokSlash  // /
	sTokPercent // %
	sTokEqEq   // ==
	sTokBangEq // !=
	sTokLt     // <
	sTokLe     // <=
	sTokGt     // >
	sTokGe     // >=
	sTokAndAnd // &&
	sTokOrOr   // ||
	sTokBang   // !
)

type scalaToken struct {
	Kind        scalaTokKind
	Text        string
	FloatSuffix byte // 0, 'f', or 'd'
	Line        int
	Col         int
	StartByte   int
	EndByte     int
}

func (t scalaToken) posStr(label string) string {
	if label == "" {
		return fmt.Sprintf("line %d:%d", t.Line, t.Col)
	}
	return fmt.Sprintf("%s:%d:%d", label, t.Line, t.Col)
}

func scalaKeywordKind(s string) (scalaTokKind, bool) {
	return scalaKeywordKindForMode(s, true)
}

func scalaKeywordKindForMode(s string, isLay bool) (scalaTokKind, bool) {
	switch s {
	case "_":
		return sTokUnderscore, true
	case "package":
		return sTokPackage, true
	case "import":
		return sTokImport, true
	case "as":
		return sTokAs, true
	case "case":
		return sTokCase, true
	case "class":
		return sTokClass, true
	case "extension":
		return sTokExtension, true
	case "def":
		return sTokDef, true
	case "val":
		return sTokVal, true
	case "if":
		return sTokIf, true
	case "else":
		return sTokElse, true
	case "until":
		return sTokUntil, true
	case "true":
		return sTokTrue, true
	case "false":
		return sTokFalse, true
	case "kernel":
		if isLay {
			return sTokKernel, true
		}
	case "type":
		if isLay {
			return sTokType, true
		}
	case "grad":
		if isLay {
			return sTokGrad, true
		}
	case "opaque":
		if isLay {
			return sTokOpaque, true
		}
	case "var":
		return sTokVar, true
	case "while":
		return sTokWhile, true
	case "for":
		return sTokFor, true
	case "return":
		return sTokReturn, true
	case "match":
		return sTokMatch, true
	}
	return sTokIdent, false
}

func isASCIIAlphaNum(c byte) bool {
	return isASCIIAlpha(c) || isASCIIDigit(c)
}

// isScalaTupleProjIdent parses `_1`, `_2`, ... returning `(idx, isProj, badZeroProj)`.
func isScalaTupleProjIdent(s string) (int, bool, bool) {
	if len(s) < 2 || s[0] != '_' {
		return 0, false, false
	}
	for i := 1; i < len(s); i++ {
		if !isASCIIDigit(s[i]) {
			return 0, false, false
		}
	}
	if s[1] == '0' {
		return 0, false, true
	}
	n := 0
	for i := 1; i < len(s); i++ {
		n = n*10 + int(s[i]-'0')
		if n > 1024 {
			return 0, false, false
		}
	}
	return n, true, false
}

// tokenizeScala lexes braced Scala-lite `.lam` / typed `.lay` source and applies §3.2 newline elision.
func tokenizeScala(src string, label string) ([]scalaToken, error) {
	return tokenizeScalaWithMode(src, label, true)
}

func tokenizeScalaWithMode(src string, label string, isLay bool) ([]scalaToken, error) {
	var raw []scalaToken
	i := 0
	n := len(src)
	line := 1
	col := 1

	advance := func() byte {
		ch := src[i]
		i++
		if ch == '\n' {
			line++
			col = 1
		} else {
			col++
		}
		return ch
	}

	errAt := func(ln, cl int, format string, args ...any) error {
		prefix := fmt.Sprintf("line %d:%d", ln, cl)
		if label != "" {
			prefix = fmt.Sprintf("%s:%d:%d", label, ln, cl)
		}
		return fmt.Errorf("%s: %s", prefix, fmt.Sprintf(format, args...))
	}

	for i < n {
		ch := src[i]
		// Horizontal whitespace
		if ch == ' ' || ch == '\t' || ch == '\r' {
			advance()
			continue
		}
		// Newline
		if ch == '\n' {
			ln, cl, start := line, col, i
			advance()
			raw = append(raw, scalaToken{Kind: sTokNL, Text: "\n", Line: ln, Col: cl, StartByte: start, EndByte: i})
			continue
		}
		// Line comment `// ...`
		if ch == '/' && i+1 < n && src[i+1] == '/' {
			for i < n && src[i] != '\n' {
				advance()
			}
			continue
		}
		// Non-nesting block comment `/* ... */`
		if ch == '/' && i+1 < n && src[i+1] == '*' {
			cLn, cCl := line, col
			advance()
			advance()
			closed := false
			for i < n {
				if src[i] == '*' && i+1 < n && src[i+1] == '/' {
					advance()
					advance()
					closed = true
					break
				}
				advance()
			}
			if !closed {
				return nil, errAt(cLn, cCl, "unterminated '/* ... */' block comment")
			}
			continue
		}

		tLn, tCl, start := line, col, i

		// Annotations `@grad`, `@synthesized`, ...
		if ch == '@' {
			advance()
			if i >= n || !(isASCIIAlpha(src[i]) || src[i] == '_') {
				return nil, errAt(tLn, tCl, "expected annotation identifier after '@'")
			}
			aStart := i
			for i < n && (isASCIIAlphaNum(src[i]) || src[i] == '_') {
				advance()
			}
			raw = append(raw, scalaToken{
				Kind:      sTokAnnot,
				Text:      src[aStart:i],
				Line:      tLn,
				Col:       tCl,
				StartByte: start,
				EndByte:   i,
			})
			continue
		}

		// Identifiers & keywords
		if isASCIIAlpha(ch) || ch == '_' {
			for i < n && (isASCIIAlphaNum(src[i]) || src[i] == '_') {
				advance()
			}
			text := src[start:i]
			// Special operator method identifier `unary_-` (§3.1, §4.3)
			if text == "unary_" && i < n {
				if src[i] == '-' {
					advance()
					text = "unary_-"
					raw = append(raw, scalaToken{
						Kind:      sTokIdent,
						Text:      text,
						Line:      tLn,
						Col:       tCl,
						StartByte: start,
						EndByte:   i,
					})
					continue
				}
				if src[i] == '+' || src[i] == '!' || src[i] == '~' {
					badOp := src[i]
					advance()
					return nil, errAt(tLn, tCl, "only 'unary_-' prefix operator can be overloaded in Laminate, got %q", "unary_"+string(badOp))
				}
			}
			if strings.Contains(text, "__") {
				return nil, errAt(tLn, tCl, "identifier %q cannot contain double underscore '__' (reserved for C99/Metal ABI mangling)", text)
			}
			kind := sTokIdent
			if kw, isKw := scalaKeywordKindForMode(text, isLay); isKw {
				kind = kw
			}
			raw = append(raw, scalaToken{
				Kind:      kind,
				Text:      text,
				Line:      tLn,
				Col:       tCl,
				StartByte: start,
				EndByte:   i,
			})
			continue
		}

		// Numeric literals (integers & floats, §2.2)
		if isASCIIDigit(ch) {
			isFloat := false
			for i < n && isASCIIDigit(src[i]) {
				advance()
			}
			if i < n && src[i] == '.' {
				if i+1 < n && isASCIIDigit(src[i+1]) {
					isFloat = true
					advance() // '.'
					for i < n && isASCIIDigit(src[i]) {
						advance()
					}
				} else if i+1 >= n || !(isASCIIAlpha(src[i+1]) || src[i+1] == '_') {
					// e.g. `1. + 2.` (trailing dot without fractional digit and not a method call `12.toF64`)
					advance()
					return nil, errAt(tLn, tCl, "malformed float literal %q (expected at least one digit after '.', e.g. '%s0')", src[start:i], src[start:i])
				}
			}
			if i < n && (src[i] == 'e' || src[i] == 'E') {
				isFloat = true
				advance()
				if i < n && (src[i] == '+' || src[i] == '-') {
					advance()
				}
				if i >= n || !isASCIIDigit(src[i]) {
					return nil, errAt(tLn, tCl, "malformed float exponent in literal %q", src[start:i])
				}
				for i < n && isASCIIDigit(src[i]) {
					advance()
				}
			}
			numEnd := i
			var suffix byte
			if i < n && (src[i] == 'f' || src[i] == 'F' || src[i] == 'd' || src[i] == 'D') {
				// Make sure it's a standalone suffix, not an identifier glued onto digits like `12foo`
				if i+1 >= n || !(isASCIIAlphaNum(src[i+1]) || src[i+1] == '_') {
					isFloat = true
					if src[i] == 'f' || src[i] == 'F' {
						suffix = 'f'
					} else {
						suffix = 'd'
					}
					advance()
				}
			}
			if i < n && (isASCIIAlpha(src[i]) || src[i] == '_') {
				return nil, errAt(tLn, tCl, "invalid trailing characters after numeric literal %q", src[start:i+1])
			}
			kind := sTokInt
			if isFloat {
				kind = sTokFloat
			}
			raw = append(raw, scalaToken{
				Kind:        kind,
				Text:        src[start:numEnd],
				FloatSuffix: suffix,
				Line:        tLn,
				Col:         tCl,
				StartByte:   start,
				EndByte:     i,
			})
			continue
		}

		// Multi-char & single-char punctuation / operators
		emit := func(k scalaTokKind, length int) {
			for j := 0; j < length; j++ {
				advance()
			}
			raw = append(raw, scalaToken{
				Kind:      k,
				Text:      src[start:i],
				Line:      tLn,
				Col:       tCl,
				StartByte: start,
				EndByte:   i,
			})
		}

		switch ch {
		case '(':
			emit(sTokLParen, 1)
		case ')':
			emit(sTokRParen, 1)
		case '[':
			emit(sTokLBracket, 1)
		case ']':
			emit(sTokRBracket, 1)
		case '{':
			emit(sTokLBrace, 1)
		case '}':
			emit(sTokRBrace, 1)
		case ',':
			emit(sTokComma, 1)
		case ';':
			emit(sTokSemi, 1)
		case '.':
			emit(sTokDot, 1)
		case ':':
			if i+1 < n && src[i+1] == '=' {
				return nil, errAt(tLn, tCl, "unexpected ':=' assignment; use immutable 'val name = expr' in Scala syntax")
			}
			emit(sTokColon, 1)
		case '=':
			if i+1 < n && src[i+1] == '>' {
				emit(sTokFatArrow, 2)
			} else if i+1 < n && src[i+1] == '=' {
				emit(sTokEqEq, 2)
			} else {
				emit(sTokEq, 1)
			}
		case '!':
			if i+1 < n && src[i+1] == '=' {
				emit(sTokBangEq, 2)
			} else {
				emit(sTokBang, 1)
			}
		case '<':
			if i+1 < n && src[i+1] == '=' {
				emit(sTokLe, 2)
			} else {
				emit(sTokLt, 1)
			}
		case '>':
			if i+1 < n && src[i+1] == '=' {
				emit(sTokGe, 2)
			} else {
				emit(sTokGt, 1)
			}
		case '&':
			if i+1 < n && src[i+1] == '&' {
				emit(sTokAndAnd, 2)
			} else {
				return nil, errAt(tLn, tCl, "single '&' is not supported in Scala syntax; use '&&' for boolean AND")
			}
		case '|':
			if i+1 < n && src[i+1] == '|' {
				emit(sTokOrOr, 2)
			} else {
				return nil, errAt(tLn, tCl, "single '|' is not supported in Scala syntax; use '||' for boolean OR (or '{ params => ... }' for lambdas)")
			}
		case '+':
			emit(sTokPlus, 1)
		case '-':
			if i+1 < n && src[i+1] == '>' {
				return nil, errAt(tLn, tCl, "unexpected '->'; use ': ReturnType =' for typed .lay definitions or '=>' for lambdas")
			}
			emit(sTokMinus, 1)
		case '*':
			emit(sTokStar, 1)
		case '/':
			emit(sTokSlash, 1)
		case '%':
			emit(sTokPercent, 1)
		case '\'', '"':
			return nil, errAt(tLn, tCl, "string literals are not supported in Laminate (use package paths in 'import a.b.c.*')")
		default:
			return nil, errAt(tLn, tCl, "unexpected character %q", ch)
		}
	}

	eofPos := scalaToken{Kind: sTokEOF, Line: line, Col: col, StartByte: n, EndByte: n}
	return filterScalaNewlines(raw, eofPos), nil
}

func suppressesFollowingNL(k scalaTokKind) bool {
	switch k {
	case sTokNL, sTokSemi, sTokComma,
		sTokLBrace, sTokLParen, sTokLBracket,
		sTokDot, sTokColon, sTokEq, sTokFatArrow, sTokAnnot,
		sTokPlus, sTokMinus, sTokStar, sTokSlash, sTokPercent,
		sTokEqEq, sTokBangEq, sTokLt, sTokLe, sTokGt, sTokGe,
		sTokAndAnd, sTokOrOr, sTokBang, sTokUntil,
		sTokPackage, sTokImport, sTokAs, sTokCase, sTokClass,
		sTokExtension, sTokDef, sTokVal, sTokIf, sTokElse,
		sTokKernel, sTokType, sTokGrad, sTokOpaque:
		return true
	}
	return false
}

func suppressesPrecedingNL(k scalaTokKind) bool {
	switch k {
	case sTokRBrace, sTokRParen, sTokRBracket,
		sTokDot, sTokElse, sTokComma, sTokSemi,
		sTokPlus, sTokStar, sTokSlash, sTokPercent,
		sTokEqEq, sTokBangEq, sTokLt, sTokLe, sTokGt, sTokGe,
		sTokAndAnd, sTokOrOr, sTokUntil:
		return true
	}
	return false
}

func filterScalaNewlines(raw []scalaToken, eofTok scalaToken) []scalaToken {
	out := make([]scalaToken, 0, len(raw)+1)
	var delimStack []scalaTokKind

	for idx := 0; idx < len(raw); idx++ {
		tok := raw[idx]
		switch tok.Kind {
		case sTokLParen, sTokLBracket, sTokLBrace:
			delimStack = append(delimStack, tok.Kind)
			out = append(out, tok)
		case sTokRParen, sTokRBracket, sTokRBrace:
			if len(delimStack) > 0 {
				delimStack = delimStack[:len(delimStack)-1]
			}
			// Drop any pending trailing newline immediately before closing delimiter
			if len(out) > 0 && out[len(out)-1].Kind == sTokNL {
				out = out[:len(out)-1]
			}
			out = append(out, tok)
		case sTokNL:
			// Inside `(...)` or `[...]`, newlines never terminate statements (§3.2).
			if len(delimStack) > 0 {
				top := delimStack[len(delimStack)-1]
				if top == sTokLParen || top == sTokLBracket {
					continue
				}
			}
			// Leading newlines or consecutive/post-continuation newlines are elided.
			if len(out) == 0 || suppressesFollowingNL(out[len(out)-1].Kind) {
				continue
			}
			// Peek next non-NL token to check leading `.` / `else` / binary continuation.
			nextIdx := idx + 1
			for nextIdx < len(raw) && raw[nextIdx].Kind == sTokNL {
				nextIdx++
			}
			idx = nextIdx - 1
			if nextIdx >= len(raw) || suppressesPrecedingNL(raw[nextIdx].Kind) {
				continue
			}
			out = append(out, tok)
		default:
			out = append(out, tok)
		}
	}
	if len(out) > 0 && out[len(out)-1].Kind == sTokNL {
		out = out[:len(out)-1]
	}
	out = append(out, eofTok)
	return out
}
