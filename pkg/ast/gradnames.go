package ast

import (
	"fmt"
	"strings"
)

// GradNames holds every name `lam grad` generates for one target and one `-name` variant. It is the single
// source of those names for the generator (`pkg/lam`), the stale-declaration stripper and the in-place writer,
// so the three can never disagree about which declarations a run owns.
type GradNames struct {
	Stem   string   // `<Tag>_<words>_<arity>`; the cotangent and tape shapes are `Stem+"Grad"` and `Stem+"Tape"`
	VJPKws []string // keywords of the combined VJP
	FwdKws []string // keywords of the split forward pass (nil when it is a unary selector)
	FwdSel string
	BwdKws []string // kernels: `<words>_<arity>_bwd:` `dOut:`; methods: `bwd:` (defined on the tape shape)
}

func (n GradNames) VJPSel() string { return strings.Join(n.VJPKws, "") }
func (n GradNames) BwdSel() string { return strings.Join(n.BwdKws, "") }

// GradShapeName and TapeShapeName are the reserved shapes generated for this variant.
func (n GradNames) GradShapeName() string { return n.Stem + "Grad" }
func (n GradNames) TapeShapeName() string { return n.Stem + "Tape" }

// OwnedShapes is the set of reserved shape names belonging to this variant.
func (n GradNames) OwnedShapes() map[string]bool {
	return map[string]bool{n.GradShapeName(): true, n.TapeShapeName(): true}
}

// SanitizeGradCustomStem turns a `-name` value into the identifier used inside generated shape names.
func SanitizeGradCustomStem(custom string) (string, error) {
	cw, _ := SelectorWordsAndArity(custom)
	clean := strings.Join(cw, "_")
	if clean == "" {
		clean = strings.ReplaceAll(strings.TrimSuffix(custom, ":"), ":", "_")
	}
	if clean == "" {
		return "", fmt.Errorf("invalid -name %q", custom)
	}
	for i := 0; i < len(clean); i++ {
		ch := clean[i]
		if !((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_' || (ch >= '0' && ch <= '9')) {
			return "", fmt.Errorf("invalid -name %q: contains illegal identifier character %q", custom, ch)
		}
	}
	return clean, nil
}

func splitGradCustomKeywords(custom string) []string {
	parts := strings.Split(strings.TrimSuffix(custom, ":"), ":")
	out := make([]string, len(parts))
	for i, p := range parts {
		out[i] = p + ":"
	}
	return out
}

func fwdKeywordsFrom(kws []string) []string {
	out := append([]string(nil), kws...)
	out[0] = strings.TrimSuffix(out[0], ":") + "Fwd:"
	return out
}

// applyGradCustomName renames a variant: the VJP takes the custom selector, and the forward and backward
// passes are derived from it so that two `-name` variants of one target never share a declaration, while
// `origWords` remains in `Stem` so two different targets given the same `-name` never share reserved shapes.
func applyGradCustomName(n *GradNames, tag, origWords string, arity int, custom, targetDesc string, kernelBwd bool) error {
	clean, err := SanitizeGradCustomStem(custom)
	if err != nil {
		return err
	}
	customKws := splitGradCustomKeywords(custom)
	if len(customKws) != len(n.VJPKws) {
		return fmt.Errorf("-name %q has %d keyword(s), but the VJP of %s takes %d argument(s) (default selector %q)",
			custom, len(customKws), targetDesc, len(n.VJPKws), n.VJPSel())
	}
	for _, kw := range customKws {
		if kw == ":" {
			return fmt.Errorf("invalid -name %q: empty keyword", custom)
		}
	}
	last := customKws[len(customKws)-1]
	if !strings.HasSuffix(last, "vjp:") && !strings.HasSuffix(last, "Vjp:") {
		return fmt.Errorf("-name %q must end in 'vjp:' or 'Vjp:' so the generated declaration is recognizable as a VJP (e.g. %q)",
			custom, strings.TrimSuffix(strings.TrimSuffix(custom, ":"), "Vjp")+"Vjp:")
	}
	n.Stem = fmt.Sprintf("%s_%s__%s_%d", tag, origWords, clean, arity)
	n.VJPKws = customKws
	if base := customKws[:len(customKws)-1]; len(base) > 0 {
		n.FwdKws = fwdKeywordsFrom(base)
		n.FwdSel = strings.Join(n.FwdKws, "")
	} else {
		n.FwdKws = nil
		n.FwdSel = clean + "Fwd"
	}
	if kernelBwd {
		n.BwdKws = []string{fmt.Sprintf("%s_%d_bwd:", clean, arity), "dOut:"}
	}
	return nil
}

// GradNamesForKernel computes the names generated for `kernel <selector>` in `module`.
func GradNamesForKernel(module, selector string, keywords []string, custom string) (GradNames, error) {
	words, arity := SelectorWordsAndArity(selector)
	wj := strings.Join(words, "_")
	tag := module + "_Kernel"
	n := GradNames{
		Stem:   fmt.Sprintf("%s_%s_%d", tag, wj, arity),
		BwdKws: []string{fmt.Sprintf("%s_%d_bwd:", wj, arity), "dOut:"},
	}
	if len(keywords) == 0 {
		n.VJPKws = []string{selector + "Vjp:"}
		n.FwdSel = selector + "Fwd"
	} else {
		n.VJPKws = append(append([]string(nil), keywords...), "vjp:")
		n.FwdKws = fwdKeywordsFrom(keywords)
		n.FwdSel = strings.Join(n.FwdKws, "")
	}
	if custom != "" {
		if err := applyGradCustomName(&n, tag, wj, arity, custom, "kernel "+selector, true); err != nil {
			return GradNames{}, err
		}
	}
	return n, nil
}

// GradNamesForMethod computes the names generated for an instance or module method.
func GradNamesForMethod(md MethodDecl, custom string) (GradNames, error) {
	words, arity := SelectorWordsAndArity(md.Selector)
	wj := strings.Join(words, "_")
	tag := md.Module
	if md.IsInstance {
		tag = md.Receiver
	}
	n := GradNames{
		Stem:   fmt.Sprintf("%s_%s_%d", tag, wj, arity),
		BwdKws: []string{"bwd:"},
	}
	switch {
	case md.IsBinary:
		alias, _ := BinaryOpAlias(md.Selector)
		n.VJPKws = []string{alias, "vjp:"}
		n.FwdKws = []string{strings.TrimSuffix(alias, ":") + "Fwd:"}
		n.FwdSel = n.FwdKws[0]
	case len(md.Keywords) == 0:
		n.VJPKws = []string{md.Selector + "Vjp:"}
		n.FwdSel = md.Selector + "Fwd"
	default:
		n.VJPKws = append(append([]string(nil), md.Keywords...), "vjp:")
		n.FwdKws = fwdKeywordsFrom(md.Keywords)
		n.FwdSel = strings.Join(n.FwdKws, "")
	}
	if custom != "" {
		if err := applyGradCustomName(&n, tag, wj, arity, custom, md.Key(), false); err != nil {
			return GradNames{}, err
		}
	}
	return n, nil
}

func typeReferencesShapes(t TypeExpr, names map[string]bool) bool {
	switch t.Kind {
	case TypeNamed:
		if names[t.Name] {
			return true
		}
		for _, va := range t.ValTypeArgs {
			if typeReferencesShapes(va, names) {
				return true
			}
		}
		return false
	case TypeTuple:
		for _, el := range t.Tuple {
			if typeReferencesShapes(el, names) {
				return true
			}
		}
	case TypeArray:
		if t.Elem != nil {
			return typeReferencesShapes(*t.Elem, names)
		}
	}
	return false
}

func exprReferencesShapes(e Expr, names map[string]bool) bool {
	switch e.Kind {
	case ExprIdent:
		return names[e.Sym]
	case ExprTuple:
		for _, el := range e.Tuple {
			if exprReferencesShapes(el, names) {
				return true
			}
		}
	case ExprBlock:
		return e.BlockBody != nil && bodyReferencesShapes(*e.BlockBody, names)
	case ExprSend:
		if e.TargetShape != "" && names[e.TargetShape] {
			return true
		}
		if e.Receiver != nil && exprReferencesShapes(*e.Receiver, names) {
			return true
		}
		for _, arg := range e.Args {
			if exprReferencesShapes(arg, names) {
				return true
			}
		}
	}
	return false
}

func bodyReferencesShapes(b Body, names map[string]bool) bool {
	for _, a := range b.Assigns {
		if exprReferencesShapes(a.Value, names) {
			return true
		}
	}
	return exprReferencesShapes(b.Result, names)
}

// MethodReferencesShapes reports whether `md` is defined on, or mentions, any shape in `names`. Every
// declaration `lam grad` generates constructs or consumes its variant's reserved Grad/Tape shape, and no
// hand-written declaration can (those names are reserved), so this is what tells a generated declaration
// from a user declaration that merely happens to have the same selector.
func MethodReferencesShapes(md MethodDecl, names map[string]bool) bool {
	if md.IsInstance && names[md.Receiver] {
		return true
	}
	return bodyReferencesShapes(md.Body, names)
}

// KernelReferencesShapes is MethodReferencesShapes for kernels (signature types included).
func KernelReferencesShapes(kd KernelDecl, names map[string]bool) bool {
	for _, p := range kd.Params {
		if typeReferencesShapes(p.Type, names) {
			return true
		}
	}
	return typeReferencesShapes(kd.ReturnType, names) || bodyReferencesShapes(kd.Body, names)
}
