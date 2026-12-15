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
		if md.Grad.SelfType != nil {
			types = append(types, *md.Grad.SelfType)
		} else {
			ty, err := ast.ParseTypeExprString(md.Receiver, false)
			if err != nil {
				return "", fmt.Errorf("receiver %s does not fix the type of self; add <grad self: Type>", md.Receiver)
			}
			types = append(types, ty)
		}
	}
	names = append(names, md.Params...)
	types = append(types, md.ParamTypes...)
	opts := GradOptions{Split: md.Grad.Split}
	anon := 0
	for i, ty := range types {
		sh, err := ResolveTypeExpr(c, ty, nil, &anon, true)
		if err != nil {
			if md.IsInstance && i == 0 && md.Grad.SelfType == nil {
				return "", fmt.Errorf("receiver %s does not fix the type of self (%v); add <grad self: Type>", md.Receiver, err)
			}
			return "", fmt.Errorf("type of %s: %w", names[i], err)
		}
		opts.InShapes = append(opts.InShapes, sh)
	}
	mask, err := wrtMask(md.Grad, names)
	if err != nil {
		return "", err
	}
	opts.ActiveMask = mask
	res, err := differentiateMethodDecl(c, md, opts)
	if err != nil {
		return "", err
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
