package lam

import (
	"regexp"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

var scalaThisField = regexp.MustCompile(`\bthis\.`)

// FormatScalaBodyInline prints a method or kernel body as one line of
// Scala-style source, for `lam stats` tables.
func FormatScalaBodyInline(b ast.Body) string {
	return collapseScalaLines(formatScalaMethodBody(b, "", "", ""))
}

// FormatScalaStatsMethod returns the display name and one-line body of a
// helper method for `lam stats`. Inside a case class method, field and
// method reads on the receiver print bare (`re`, not `this.re`), as they
// are written in source.
func FormatScalaStatsMethod(md ast.MethodDecl, isCaseClass bool) (name, body string) {
	sel := demangleScalaMethodSelector(md.Selector)
	body = FormatScalaBodyInline(md.Body)
	if !md.IsInstance {
		return sel, body
	}
	recv := md.Receiver
	switch recv {
	case "Number":
		recv = "Num"
	case "Buffer":
		recv = "Buf"
	case "Array":
		recv = "Arr"
	}
	if isCaseClass {
		body = scalaThisField.ReplaceAllString(body, "")
	}
	return recv + "." + sel, body
}

// FormatScalaStatsType prints a kernel return type in `.lay` syntax.
func FormatScalaStatsType(t ast.TypeExpr) string {
	return formatScalaTypeExpr(t, "", "")
}

// collapseScalaLines joins the multi-line output of the Scala printer into
// one line: `{` and `=>` are followed by a space, statements are separated
// by `; `, and a closing `}` is preceded by a space.
func collapseScalaLines(s string) string {
	var out strings.Builder
	prev := ""
	for _, raw := range strings.Split(s, "\n") {
		line := strings.TrimSpace(raw)
		if line == "" {
			continue
		}
		if out.Len() > 0 {
			if strings.HasSuffix(prev, "{") || strings.HasSuffix(prev, "=>") || strings.HasPrefix(line, "}") || strings.HasPrefix(line, ".") {
				if !strings.HasPrefix(line, ".") {
					out.WriteByte(' ')
				}
			} else {
				out.WriteString("; ")
			}
		}
		out.WriteString(line)
		prev = line
	}
	return out.String()
}
