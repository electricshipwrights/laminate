package lam

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// RegenerateGradSidecar rewrites the gradient sidecar of `corpusPath` (`heat.lam` -> `heat.grad.lam`) from the
// `grad '...'` directives in that file, and returns the sidecar path and the number of directives generated.
// With no directives it removes a leftover sidecar.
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
	if len(raw.Grads) == 0 {
		if err := os.Remove(sidecarPath); err != nil && !os.IsNotExist(err) {
			return "", 0, err
		}
		return sidecarPath, 0, nil
	}

	type job struct {
		d     ast.GradDirective
		names ast.GradNames
		key   string
		done  bool
	}
	jobs := make([]*job, len(raw.Grads))
	var roots []string
	for i, d := range raw.Grads {
		names, key, err := ast.ResolveGradDirective(raw, d)
		if err != nil {
			return "", 0, err
		}
		jobs[i] = &job{d: d, names: names, key: key}
		roots = append(roots, d.Target)
	}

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
			block, err := generateGradDirective(c, j.d)
			if err != nil {
				return "", 0, fmt.Errorf("line %d: grad '%s': %w", j.d.Line, j.d.Target, err)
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
					stuck = append(stuck, fmt.Sprintf("'%s' (line %d)", j.d.Target, j.d.Line))
				}
			}
			return "", 0, fmt.Errorf("grad directives depend on each other's output in a cycle: %s", strings.Join(stuck, ", "))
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

func generateGradDirective(c *ast.Corpus, d ast.GradDirective) (string, error) {
	opts := GradOptions{CustomName: d.Name, Split: d.Split, KeepPrimal: d.KeepPrimal}
	for _, p := range strings.Split(d.In, ";") {
		if strings.TrimSpace(p) == "" {
			continue
		}
		sh, err := ParseShapeSpecWithCorpus(c, p)
		if err != nil {
			return "", err
		}
		opts.InShapes = append(opts.InShapes, sh)
	}
	if strings.TrimSpace(d.Active) != "" {
		for _, tok := range strings.Split(d.Active, ",") {
			switch strings.TrimSpace(tok) {
			case "1", "true":
				opts.ActiveMask = append(opts.ActiveMask, true)
			case "0", "false":
				opts.ActiveMask = append(opts.ActiveMask, false)
			default:
				return "", fmt.Errorf("active mask %q: expected comma-separated 1/0", d.Active)
			}
		}
	}
	res, err := DifferentiateTarget(c, d.Target, opts)
	if err != nil {
		return "", err
	}
	if res.TargetFile != "" {
		return "", fmt.Errorf("target is declared in %s; put the directive in that file", res.TargetFile)
	}
	return strings.TrimRight(res.FormatDecls(d.Split), "\n"), nil
}
