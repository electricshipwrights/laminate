package lam

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// RegenerateGradSidecar rewrites the gradient sidecar of `corpusPath` (`heat.lam` -> `heat.grad.lam`) from the
// `<grad>` pragmas in that file, and returns the sidecar path and the number of gradients generated.
// With no pragmas it removes a leftover sidecar.
//
// The sidecar on disk is never read: every run starts from the hand-written source alone, so stale or broken
// generated code cannot get in the way. Hand-written code may call generated declarations; such code is left
// out of the load until the directives it waits for have been generated, and directives are generated in
// rounds, so a directive may also differentiate code that calls another directive's output. The finished
// sidecar is loaded together with the complete source before anything is written.
func RegenerateGradSidecar(corpusPath string) (string, int, error) {
	InitLamPrimitives()
	canon, err := filepath.Abs(corpusPath)
	if err != nil {
		return "", 0, err
	}
	if ast.IsGradSidecarPath(canon) {
		return "", 0, fmt.Errorf("%s is a generated gradient sidecar; run 'lam grad -corpus' on its source file", corpusPath)
	}
	sidecarPath := ast.GradSidecarPath(canon)
	raw, err := ast.ParseRawDeclsForWrite(canon)
	if err != nil {
		return "", 0, err
	}
	type job struct {
		desc  string // for messages
		line  int
		key   string // `kernel:<sel>` or MethodDecl.Key()
		names ast.GradNames
		done  bool
	}
	var jobs []*job
	for _, kd := range raw.Kernels {
		if kd.Grad == nil {
			continue
		}
		names, err := ast.GradNamesForKernel(kd.Module, kd.Selector, kd.Keywords, "")
		if err != nil {
			return "", 0, err
		}
		jobs = append(jobs, &job{desc: "kernel " + kd.Selector, line: kd.Grad.Line, key: "kernel:" + kd.Selector, names: names})
	}
	for _, md := range raw.Methods {
		if md.Grad == nil {
			continue
		}
		names, err := ast.GradNamesForMethod(md, "")
		if err != nil {
			return "", 0, err
		}
		jobs = append(jobs, &job{desc: md.Key(), line: md.Grad.Line, key: md.Key(), names: names})
	}
	if len(jobs) == 0 {
		if err := os.Remove(sidecarPath); err != nil && !os.IsNotExist(err) {
			return "", 0, err
		}
		return sidecarPath, 0, nil
	}
	var roots []string

	var blocks []string
	body := func() string { return strings.Join(blocks, "\n\n") }
	for remaining := len(jobs); remaining > 0; {
		pendingSels, pendingNames := map[string]bool{}, map[string]bool{}
		for _, j := range jobs {
			if j.done {
				continue
			}
			pendingSels[j.names.VJPSel()] = true
			pendingSels[j.names.FwdSel] = true
			pendingSels[j.names.BwdSel()] = true
			for s := range j.names.OwnedShapes() {
				pendingNames[s] = true
			}
		}
		c, pruned, _, err := ast.LoadCorpusFileForSidecarGen(canon, body(), pendingSels, pendingNames, roots)
		if err != nil {
			return "", 0, err
		}
		progressed := false
		for _, j := range jobs {
			if j.done || pruned[j.key] {
				continue
			}
			block, err := generateGradFor(c, j.key)
			if err != nil {
				return "", 0, fmt.Errorf("line %d: <grad> of %s: %w", j.line, j.desc, err)
			}
			blocks = append(blocks, block)
			j.done = true
			remaining--
			progressed = true
		}
		if !progressed {
			var stuck []string
			for _, j := range jobs {
				if !j.done {
					stuck = append(stuck, fmt.Sprintf("%s (line %d)", j.desc, j.line))
				}
			}
			return "", 0, fmt.Errorf("<grad> plies depend on each other's generated output in a cycle: %s", strings.Join(stuck, ", "))
		}
	}

	// Load the complete source with the complete sidecar before writing anything.
	_, _, hash, err := ast.LoadCorpusFileForSidecarGen(canon, body(), nil, nil, roots)
	if err != nil {
		return "", 0, fmt.Errorf("generated gradient declarations failed validation: %w", err)
	}
	text := ast.FormatGradSidecar(filepath.Base(canon), raw.Module, hash, body())
	tmp := sidecarPath + ".tmp"
	if err := os.WriteFile(tmp, []byte(text), 0o644); err != nil {
		return "", 0, err
	}
	if err := os.Rename(tmp, sidecarPath); err != nil {
		os.Remove(tmp)
		return "", 0, err
	}
	return sidecarPath, len(jobs), nil
}

// generateGradFor differentiates the root declaration `key` (`kernel:<sel>` or MethodDecl.Key()) as its
// `<grad>` pragma asks, and returns the generated declarations as source text.
func generateGradFor(c *ast.Corpus, key string) (string, error) {
	if sel, ok := strings.CutPrefix(key, "kernel:"); ok {
		kd, found := c.KernelMap()[sel]
		if !found || kd.Grad == nil {
			return "", fmt.Errorf("kernel not found after load")
		}
		var names []string
		for _, p := range kd.Params {
			names = append(names, p.Name)
		}
		mask, err := wrtMask(kd.Grad, names)
		if err != nil {
			return "", err
		}
		res, err := differentiateKernelDecl(c, kd, GradOptions{Split: kd.Grad.Split, ActiveMask: mask})
		if err != nil {
			return "", err
		}
		return strings.TrimRight(res.FormatDecls(kd.Grad.Split), "\n"), nil
	}

	md, found := c.InstanceMethodMap()[key]
	if !found {
		md, found = c.ModuleMethodMap()[key]
	}
	if !found || md.Grad == nil || md.ImportedFrom != "" {
		return "", fmt.Errorf("ply not found after load")
	}
	var names []string
	var types []ast.TypeExpr
	if md.IsInstance {
		names = append(names, "self")
		ty, err := gradSelfType(c, md.Receiver)
		if err != nil {
			return "", err
		}
		types = append(types, ty)
	}
	names = append(names, md.Params...)
	types = append(types, md.ParamTypes...)
	opts := GradOptions{Split: md.Grad.Split}
	anon := 0
	for i, ty := range types {
		sh, err := ResolveTypeExpr(c, ty, nil, &anon, true)
		if err != nil {
			return "", fmt.Errorf("type of %s: %w", names[i], err)
		}
		opts.InShapes = append(opts.InShapes, sh)
	}
	mask, err := wrtMask(md.Grad, names)
	if err != nil {
		return "", err
	}
	opts.ActiveMask = mask
	// A `Float` input is precision-polymorphic. The gradient is derived at f32 and then made generic: its
	// arithmetic is the same at either precision, so only the pinned slot types and literals change.
	poly, pinned := false, false
	for _, ty := range append(append([]ast.TypeExpr(nil), types...), md.ReturnType) {
		poly = poly || TypeExprHasPolyFloat(c.ShapeMap(), ty)
		pinned = pinned || typeExprMentions(ty, "f32")
	}
	if poly && pinned {
		return "", fmt.Errorf("signature mixes Float with f32; use Float throughout (or f32/f64 throughout)")
	}
	opts.PolyFloat = poly
	res, err := differentiateMethodDecl(c, md, opts)
	if err != nil {
		return "", err
	}
	if poly {
		genericizeGradPrecision(res)
	}
	return strings.TrimRight(res.FormatDecls(md.Grad.Split), "\n"), nil
}

// wrtMask turns `<grad wrt: a b>` into an activity mask over `inputs`; nil means every float-bearing input.
func wrtMask(g *ast.GradPragma, inputs []string) ([]bool, error) {
	if len(g.Wrt) == 0 {
		return nil, nil
	}
	want := map[string]bool{}
	for _, n := range g.Wrt {
		want[n] = true
	}
	mask := make([]bool, len(inputs))
	for i, n := range inputs {
		mask[i] = want[n]
	}
	return mask, nil
}

// gradSelfType is the type of `self` in a `<grad>` instance ply. `Float` is precision-polymorphic, so one
// generated gradient serves f32 and f64; a parameterized shape stands at its own dimension parameters. `Array`
// and `Tuple` receivers say nothing about element types or length, so they cannot carry `<grad>`.
func gradSelfType(c *ast.Corpus, receiver string) (ast.TypeExpr, error) {
	switch receiver {
	case "Float":
		return ast.ParseTypeExprString("Float", true)
	case "Int":
		return ast.ParseTypeExprString("i32", false)
	case "Bool":
		return ast.ParseTypeExprString("bool", false)
	}
	if sd, ok := c.ShapeMap()[receiver]; ok {
		spec := receiver
		if len(sd.DimParams) > 0 {
			spec += "[" + strings.Join(sd.DimParams, ", ") + "]"
		}
		return ast.ParseTypeExprString(spec, true)
	}
	return ast.TypeExpr{}, fmt.Errorf("<grad> is not supported on %s plies, because the receiver does not say what self is: write a module ply with a typed argument instead (e.g. 'total: f32[N] xs -> f32')", receiver)
}

func typeExprMentions(t ast.TypeExpr, builtin string) bool {
	switch t.Kind {
	case ast.TypeBuiltin:
		return t.Name == builtin
	case ast.TypeTuple:
		for _, el := range t.Tuple {
			if typeExprMentions(el, builtin) {
				return true
			}
		}
	case ast.TypeArray:
		return t.Elem != nil && typeExprMentions(*t.Elem, builtin)
	}
	return false
}

// genericizeGradPrecision turns a gradient derived at f32 into one that works at f32 and f64: `f32` slots of
// the generated Grad/Tape shapes become `Float`, and float literals the differentiator pinned with an `f32`
// cast go back to being plain (precision-polymorphic) literals.
func genericizeGradPrecision(res *GradDeclResult) {
	var fixType func(t *ast.TypeExpr)
	fixType = func(t *ast.TypeExpr) {
		switch t.Kind {
		case ast.TypeBuiltin:
			if t.Name == "f32" {
				t.Name = "Float"
			}
		case ast.TypeTuple:
			for i := range t.Tuple {
				fixType(&t.Tuple[i])
			}
		case ast.TypeArray:
			if t.Elem != nil {
				fixType(t.Elem)
			}
		}
	}
	fixShape := func(sd *ast.ShapeDecl) {
		for i := range sd.Slots {
			fixType(&sd.Slots[i].Type)
		}
	}
	fixShape(&res.GradShapeDecl)
	if res.TapeShapeDecl != nil {
		fixShape(res.TapeShapeDecl)
	}

	var fixExpr func(e *ast.Expr)
	var fixBody func(b *ast.Body)
	fixBody = func(b *ast.Body) {
		for i := range b.Assigns {
			fixExpr(&b.Assigns[i].Value)
		}
		fixExpr(&b.Result)
	}
	fixExpr = func(e *ast.Expr) {
		switch e.Kind {
		case ast.ExprTuple:
			for i := range e.Tuple {
				fixExpr(&e.Tuple[i])
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				fixBody(e.BlockBody)
			}
		case ast.ExprSend:
			if e.Selector == "f32" && len(e.Args) == 0 && e.Receiver != nil && e.Receiver.Kind == ast.ExprFloat {
				*e = *e.Receiver
				return
			}
			if e.Receiver != nil {
				fixExpr(e.Receiver)
			}
			for i := range e.Args {
				fixExpr(&e.Args[i])
			}
		}
	}
	for _, md := range []*ast.MethodDecl{res.VJPMethod, res.FwdMethod, res.BwdMethod} {
		if md != nil {
			fixBody(&md.Body)
		}
	}
}
