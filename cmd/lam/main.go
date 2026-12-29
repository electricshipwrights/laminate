package main

import (
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
	"github.com/electricshipwrights/laminate/pkg/lam"
)

func main() {
	lam.InitLamPrimitives()
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}
	cmd := os.Args[1]
	args := os.Args[2:]

	var err error
	switch cmd {
	case "primitives":
		cmdPrimitives()
	case "check":
		err = cmdCheck(args)
	case "stats":
		err = cmdStats(args)
	case "compile":
		err = cmdCompile(args)
	case "pipeline":
		err = cmdPipeline(args)
	case "grad":
		err = cmdGrad(args)
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n", cmd)
		printUsage()
		os.Exit(1)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Println(`lam — Laminate Ply (.lam) & Layup (.lay) Reverse-Mode AD Compiler (C99 SIMD + Apple Metal MSL)

Commands:
  primitives   List the 34 .lam value primitives + .lay stage primitives and their reverse-mode AD status
  check        Verify acyclic DAG, shape/kernel types, fault parity (G6), and optional -grad central FD (G4) (-backend vm|c|c-emu|metal|both|all)
  stats        Report static ledger (L_compute + L_plumbing), .lay stage dispatches/DRAM/peak RAM, and dynamic op cost (W_dyn)
  compile      Compile a typed .lay package to Rust (-target rust), a .lamp plugin (-target lamp), Swift 6 (-target swift), or C99/Metal bench
  grad         Print paste-safe @synthesized reverse-mode AD inspection dumps (Tape, Grad, .fwd, .bwd, .vjp) for @grad functions`)
}

func loadCorpus(path string) (*ast.Corpus, error) {
	lam.InitLamPrimitives()
	return ast.LoadCorpusFile(path)
}

// reorderFlagsBeforePositional allows CLI flags (like -out dir) to appear either
// before or after positional arguments (e.g., `lam compile -target swift foo.lay -out dir`).
func reorderFlagsBeforePositional(fs *flag.FlagSet, args []string) []string {
	type boolFlagger interface {
		IsBoolFlag() bool
	}
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(a, "-") && len(a) > 1 {
			name := strings.TrimPrefix(strings.TrimPrefix(a, "-"), "-")
			if strings.Contains(name, "=") {
				flags = append(flags, a)
				continue
			}
			f := fs.Lookup(name)
			if f != nil {
				if bf, ok := f.Value.(boolFlagger); ok && bf.IsBoolFlag() {
					flags = append(flags, a)
					continue
				}
				if i+1 < len(args) {
					flags = append(flags, a, args[i+1])
					i++
					continue
				}
			}
			flags = append(flags, a)
			continue
		}
		pos = append(pos, a)
	}
	return append(flags, pos...)
}

func countImportedMethods(c *ast.Corpus) int {
	n := 0
	for _, m := range c.Methods {
		if !m.IsSynthesized && m.ImportedFrom != "" {
			n++
		}
	}
	return n
}

func countUserMethods(c *ast.Corpus) int {
	n := 0
	for _, m := range c.Methods {
		if !m.IsSynthesized {
			n++
		}
	}
	return n
}

func countUserKernels(c *ast.Corpus) int {
	n := 0
	for _, k := range c.Kernels {
		if !k.IsSynthesized {
			n++
		}
	}
	return n
}

func cmdPrimitives() {
	fmt.Printf("Laminate .lam Value Primitives (%d total):\n\n", len(lam.LamPrimitives))
	fmt.Printf("  %-20s %-7s %-6s %-48s %s\n", "PRIMITIVE", "KIND", "GRAD", "SIGNATURE", "DESCRIPTION")
	fmt.Printf("  %-20s %-7s %-6s %-48s %s\n", "---------", "----", "----", "---------", "-----------")
	for _, p := range lam.LamPrimitives {
		fmt.Printf("  %-20s %-7s %-6s %-48s %s\n", p.Name, p.Category, lam.GradSupport[p.Name].Status, p.Effect, p.Desc)
	}
	fmt.Printf("\nLaminate .lay Stage Primitives (%d total):\n\n", len(lam.LayPrimitives))
	fmt.Printf("  %-24s %-7s %-6s %-56s %s\n", "PRIMITIVE", "KIND", "GRAD", "SIGNATURE", "DESCRIPTION")
	fmt.Printf("  %-24s %-7s %-6s %-56s %s\n", "---------", "----", "----", "---------", "-----------")
	for _, p := range lam.LayPrimitives {
		fmt.Printf("  %-24s %-7s %-6s %-56s %s\n", p.Name, p.Category, "yes", p.Effect, p.Desc)
	}
	fmt.Printf("\nGRAD column (`@grad` reverse-mode AD support):\n")
	fmt.Printf("  yes      differentiated\n")
	fmt.Printf("  zero     accepted; integer/bool result carries ZeroCot (0 bytes)\n")
	fmt.Printf("  Every .lam and .lay primitive is differentiable; see `lam grad -h` for @synthesized inspection options.\n")
}

func cmdCheck(args []string) error {
	fs := flag.NewFlagSet("check", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "corpus.lay", "path to .lay corpus")
	probsPath := fs.String("problems", "problems.json", "path to problems .json")
	requireAll := fs.Bool("all", false, "require all problems solved")
	backend := fs.String("backend", "vm", "execution backend: vm (64-bit), c (64-bit oracle), c-emu (CPU f32/df64), metal (Apple Metal GPU), both (VM + C), or all (VM + C + c-emu + Metal)")
	checkGrad := fs.Bool("grad", false, "run exhaustive full-coordinate step-scanned central-FD gradient verification (G4 <=1e-5 median, <=1e-4 max vs 64-bit C99) and VJP backend parity (G2/G5/G6)")
	strictPerf := fs.Bool("strict-perf", false, "fail with non-zero exit status if any static performance warnings (PERF_*) are detected")
	noPerfHints := fs.Bool("no-perf-hints", false, "suppress static performance hints (PERF_*) output")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("unexpected positional argument(s) %v (flags must precede values)", fs.Args())
	}
	c, err := loadCorpus(*corpusPath)
	if err != nil {
		return err
	}
	probs, err := lam.LoadLamProblems(*probsPath)
	if err != nil {
		return err
	}
	results, verifyErr := lam.VerifyLamCorpus(c, probs, *requireAll, *backend)
	if !*requireAll {
		seen := make(map[string]bool, len(results))
		for _, r := range results {
			seen[r.ProblemID] = true
		}
		untested, uErr := lam.CheckUntestedCorpusKernels(c, probs)
		for _, ur := range untested {
			if !seen[ur.ProblemID] {
				results = append(results, ur)
			}
		}
		if verifyErr == nil && uErr != nil {
			verifyErr = uErr
		}
	}
	passed := 0
	for _, r := range results {
		g3Tag := ""
		if r.IsG3 {
			g3Tag = fmt.Sprintf(" [G3 tol=%g, budget=%s]", r.Tol, r.G3Budget)
		}
		perfTag := ""
		if r.HasPerfGate && r.Error == "" {
			var parts []string
			if r.MaxDispatches > 0 {
				parts = append(parts, fmt.Sprintf("dispatches=%d<=%d", r.ObservedMaxDispatches, r.MaxDispatches))
			}
			if r.MaxWDyn > 0 {
				parts = append(parts, fmt.Sprintf("W_dyn=%.2f<=%g", r.WDyn, r.MaxWDyn))
			}
			if len(parts) > 0 {
				perfTag = " [perf: " + strings.Join(parts, ", ") + "]"
			}
		}
		if r.Error == "" {
			passed++
			fmt.Printf("  PASS  %-30s %d/%d tests  (L_static=%.2f) [%s]%s%s\n", r.ProblemID, r.Passed, r.Total, r.LStatic, *backend, g3Tag, perfTag)
		} else {
			fmt.Printf("  FAIL  %-30s %d/%d tests  -- %s%s\n", r.ProblemID, r.Passed, r.Total, r.Error, g3Tag)
		}
	}
	led := c.ComputeLedger()
	fmt.Printf("\nSummary: %d/%d passed | Shapes: %d | Methods: %d (%d [inst], %d [mod]) | Kernels: %d | L_static: %.2f (L_compute: %.2f + L_plumbing: %.2f)\n",
		passed, len(results), led.ShapeCount, countUserMethods(c), led.InstanceMethods, led.ModuleMethods, countUserKernels(c),
		led.LStatic(), led.LCompute(), led.LPlumbing())

	if *checkGrad {
		fmt.Printf("\n=== Exhaustive Gradient & VJP Parity Check (G4 Central FD + VJP [%s]) ===\n", *backend)
		gradResults, gradErr := lam.VerifyLamCorpusGrad(c, probs, *requireAll, *backend)
		gradPassed := 0
		gradSkipped := 0
		gradActiveTotal := 0
		for _, gr := range gradResults {
			if gr.Skipped {
				gradSkipped++
				fmt.Printf("  SKIP  %-30s (%s)\n", gr.ProblemID, gr.SkipReason)
				continue
			}
			gradActiveTotal++
			g3Tag := ""
			if gr.IsG3 {
				g3Tag = fmt.Sprintf(" [G3 tol=%g, budget=%s]", gr.Tol, gr.G3Budget)
			}
			if gr.Error == "" {
				gradPassed++
				fmt.Printf("  PASS  %-30s -> %-32s %d/%d tests  (coords=%d, med_rel=%.2e, max_rel=%.2e) [c-fd+%s]%s\n",
					gr.ProblemID, gr.VJPSelector, gr.Passed, gr.Total, gr.ActiveCoords, gr.MedianRelErr, gr.MaxRelErr, *backend, g3Tag)
			} else {
				fmt.Printf("  FAIL  %-30s -> %-32s %d/%d tests  -- %s%s\n",
					gr.ProblemID, gr.VJPSelector, gr.Passed, gr.Total, gr.Error, g3Tag)
			}
		}
		fmt.Printf("\nGrad Summary: %d/%d passed (%d skipped) | G4 gates: median <= %.0e, max <= %.0e\n",
			gradPassed, gradActiveTotal, gradSkipped, lam.G4MaxMedianRelErr, lam.G4MaxWorstRelErr)
		if verifyErr == nil {
			verifyErr = gradErr
		}
	}

	if !*noPerfHints || *strictPerf {
		perfWarnings, perfErr := lam.AnalyzeCorpusPerf(c)
		if perfErr != nil && verifyErr == nil {
			verifyErr = perfErr
		}
		if len(perfWarnings) > 0 {
			fmt.Printf("\n=== Performance Hints ===\n")
			for _, pw := range perfWarnings {
				fmt.Printf("  %s\n", lam.FormatPerfWarning(pw))
			}
			if *strictPerf && verifyErr == nil {
				verifyErr = fmt.Errorf("strict-perf: %d static performance warning(s) detected", len(perfWarnings))
			}
		}
	}
	return verifyErr
}

func cmdStats(args []string) error {
	fs := flag.NewFlagSet("stats", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "corpus.lay", "path to .lay corpus")
	probsPath := fs.String("problems", "", "optional problems.json to evaluate dynamic op cost (W_dyn)")
	strictPerf := fs.Bool("strict-perf", false, "fail with non-zero exit status if any static performance warnings (PERF_*) are detected")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("unexpected positional argument(s) %v (flags must precede values)", fs.Args())
	}
	c, err := loadCorpus(*corpusPath)
	if err != nil {
		return err
	}

	led := c.ComputeLedger()
	fmt.Printf("=== Laminate Static Cost Ledger (Module: %s) ===\n", c.Module)
	if len(c.Imports) > 0 {
		impMethods := countImportedMethods(c)
		localMethods := countUserMethods(c) - impMethods
		fmt.Printf("  Imports:             %8d  (%d local methods + %d reachable imported methods)\n",
			len(c.Imports), localMethods, impMethods)
	}
	fmt.Printf("  Shapes:              %8.2f  (%d shapes, +0.15 framing each)\n",
		ast.UnitsToScore(led.ShapePlumbUnits), led.ShapeCount)
	if led.ConstCount > 0 {
		fmt.Printf("  Constants:           %8.2f  (%d constants, +0.15 framing each)\n",
			ast.UnitsToScore(led.ConstCompUnits+led.ConstPlumbUnits), led.ConstCount)
	}
	fmt.Printf("  Methods:             %8.2f  (%d methods: %d [inst], %d [mod], +2.00 framing each)\n",
		ast.UnitsToScore(led.DictCompUnits+led.DictPlumbUnits), countUserMethods(c), led.InstanceMethods, led.ModuleMethods)
	fmt.Printf("  Kernels:             %8.2f  (%d kernels, +1.00 framing each)\n",
		led.LEntry(), countUserKernels(c))
	fmt.Printf("  L_compute:           %8.2f\n", led.LCompute())
	fmt.Printf("  L_plumbing:          %8.2f  (%d plumbing tokens * 0.05)\n", led.LPlumbing(), led.PlumbingUnits)
	fmt.Printf("  L_static:            %8.2f\n", led.LStatic())

	var dynRep *lam.CorpusDynamicReport
	if *probsPath != "" {
		probs, err := lam.LoadLamProblems(*probsPath)
		if err != nil {
			return err
		}
		var dynErr error
		dynRep, dynErr = lam.ComputeDynamicCosts(c, probs)
		if dynRep != nil && len(dynRep.Entries) > 0 {
			fmt.Printf("\n=== Dynamic Op Cost (W_dyn, Hardware-Aligned) ===\n")
			for _, ed := range dynRep.Entries {
				fmt.Printf("  %-28s W_dyn = %9.2f  (mean raw ops: %.1f / N_primary: %.1f across %d tests)\n",
					ed.ProblemID, ed.WDyn, ed.MeanRawOps, ed.MeanPrimaryN, ed.TestsEvaluated)
			}
			fmt.Printf("  W_dyn_total:         %8.2f\n", dynRep.WDynTotal)
			fmt.Printf("  Combined Score:      %8.2f  (L_static %.2f + W_dyn_total %.2f)\n",
				led.LStatic()+dynRep.WDynTotal, led.LStatic(), dynRep.WDynTotal)
		}
		if dynErr != nil {
			return dynErr
		}
	}

	if c.IsLay && countUserKernels(c) > 0 {
		fmt.Printf("\n=== .lay Stage & Memory Ledger ===\n")
		for _, kd := range c.Kernels {
			if kd.IsSynthesized {
				continue
			}
			plan, pErr := lam.LowerLayKernel(c, kd)
			if pErr != nil {
				return fmt.Errorf("kernel %s: %w", kd.Selector, pErr)
			}
			st := lam.ComputeLayStaticKernelStats(plan)
			dimsStr := "(none)"
			if len(st.DimParams) > 0 {
				dimsStr = strings.Join(st.DimParams, ", ")
			}
			interStr := "0 B (in-place / direct output)"
			if len(st.IntermediateBuffers) > 0 {
				interStr = strings.Join(st.IntermediateBuffers, ", ")
			}
			fmt.Printf("  %-28s dims=[%s] | max_dispatches=%d | intermediates: %s\n",
				kd.Selector, dimsStr, st.MaxDispatches, interStr)
			if dynRep != nil {
				if ed, ok := dynRep.ByProblem[kd.Selector]; ok && ed.IsLay {
					fmt.Printf("    %-26s dispatches/call=%.1f | DRAM read=%.0f B, write=%.0f B (total=%.0f B) | peak_scratch_ram=%d B\n",
						"(dynamic)", ed.MeanDispatches, ed.MeanDRAMBytesRead, ed.MeanDRAMBytesWritten,
						ed.MeanDRAMBytesRead+ed.MeanDRAMBytesWritten, ed.MaxPeakBufferBytes)
				}
			}
		}
	}

	mStats := ast.ComputeMethodStats(c)
	if len(mStats) > 0 {
		fmt.Printf("\n=== Helper Methods ===\n")
		fmt.Printf("  %-28s %-7s %5s %7s  %s\n", "METHOD", "TAG", "USES", "COST", "BODY")
		fmt.Printf("  %-28s %-7s %5s %7s  %s\n", "------", "---", "----", "----", "----")
		shapes := c.ShapeMap()
		for _, st := range mStats {
			_, isCaseClass := shapes[st.Decl.Receiver]
			name, body := lam.FormatScalaStatsMethod(st.Decl, isCaseClass)
			fmt.Printf("  %-28s %-7s %5d %7.2f  %s\n", name, st.Tag, st.Uses, st.DefCost(), body)
		}
	}

	if countUserKernels(c) > 0 {
		fmt.Printf("\n=== Kernels ===\n")
		for _, kd := range c.Kernels {
			if kd.IsSynthesized {
				continue
			}
			eStatic := ast.UnitsToScore(led.EntryUnitsByID[kd.Selector])
			if dynRep != nil {
				if ed, ok := dynRep.ByProblem[kd.Selector]; ok {
					fmt.Printf("  %-28s L_static=%6.2f | W_dyn=%8.2f  -> %s = %s\n",
						kd.Selector, eStatic, ed.WDyn, lam.FormatScalaStatsType(kd.ReturnType), lam.FormatScalaBodyInline(kd.Body))
					continue
				}
			}
			fmt.Printf("  %-28s L_static=%6.2f  -> %s = %s\n",
				kd.Selector, eStatic, lam.FormatScalaStatsType(kd.ReturnType), lam.FormatScalaBodyInline(kd.Body))
		}
	}

	perfWarnings, perfErr := lam.AnalyzeCorpusPerf(c)
	if perfErr != nil {
		return perfErr
	}
	if len(perfWarnings) > 0 {
		fmt.Printf("\n=== Performance Hints ===\n")
		for _, pw := range perfWarnings {
			fmt.Printf("  %s\n", lam.FormatPerfWarning(pw))
		}
		if *strictPerf {
			return fmt.Errorf("strict-perf: %d static performance warning(s) detected", len(perfWarnings))
		}
	}
	return nil
}

func cmdCompile(args []string) error {
	fs := flag.NewFlagSet("compile", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "", "path to .lay corpus (may also be passed as positional argument)")
	targetFlag := fs.String("target", "", "compilation target: \"\" / \"bench\" (C99 + Metal benchmark binaries), \"rust\" (typed Rust CPU/Metal bindings + C99/MSL sources), \"swift\" (typed Swift 6 Metal bindings, C8/G1/G7), \"lamp\" (.lamp dynamic plugin bundle), or \"web\" (C-ABI bundle sources)")
	swiftType := fs.String("swift-type", "", "optional Swift module runner struct name for -target swift (defaults to <PascalPkg>Kernels)")
	rustType := fs.String("rust-type", "", "optional Rust module runner struct name for -target rust (defaults to <PascalPkg>Kernels)")
	bundleName := fs.String("bundle", "", "optional bundle name for -target lamp / -target web (defaults to first package stem)")
	buildPlugin := fs.Bool("plugin", false, "for -target web, emit a compiled .lamp bundle (libkernels.dylib + kernels.metallib/kernels.metal + manifest.json); automatic for -target lamp")
	metallibMode := fs.String("metallib", "auto", "for -target lamp: precompile kernels.metallib via xcrun metal (\"auto\" | \"require\" | \"off\")")
	keepMetal := fs.Bool("keep-metal", false, "for -target lamp: also keep kernels.metal source alongside precompiled kernels.metallib")
	entry := fs.String("entry", "", "kernel name (required for C99/Metal benchmark mode; optional filter for -target swift / -target lamp)")
	dimsSpec := fs.String("dims", "", "optional symbolic dimension hint for synthetic benchmark input.bin, e.g. \"N=1024\" or \"1024\"")
	outDir := fs.String("out", "/tmp/lam_build", "output directory for generated sources / binaries")
	if err := fs.Parse(reorderFlagsBeforePositional(fs, args)); err != nil {
		return err
	}
	targetMode := strings.ToLower(strings.TrimSpace(*targetFlag))

	if targetMode == "rust" {
		var paths []string
		if strings.TrimSpace(*corpusPath) != "" {
			paths = append(paths, strings.TrimSpace(*corpusPath))
		}
		paths = append(paths, fs.Args()...)
		if len(paths) == 0 {
			paths = []string{"corpus.lay"}
		}
		corpora := make([]*ast.Corpus, 0, len(paths))
		for _, p := range paths {
			c, err := loadCorpus(p)
			if err != nil {
				return err
			}
			corpora = append(corpora, c)
		}
		rb, err := lam.WriteRustBundle(corpora, lam.CompileRustOptions{
			BundleName:       strings.TrimSpace(*bundleName),
			ModuleStructName: strings.TrimSpace(*rustType),
			EntryFilter:      strings.TrimSpace(*entry),
		}, *outDir)
		if err != nil {
			return err
		}
		fmt.Printf("Compiled Rust CPU/Metal bundle %q (%s) into %s:\n", rb.BundleName, rb.ModuleStructName, *outDir)
		fmt.Printf("  Provenance:   lam %s | Source-SHA256: %s\n", rb.Provenance.CompilerVersion, rb.Provenance.SourceSHA256)
		fmt.Printf("  Kernels:      [%s] (%d Metal stage shaders, %d C99 units)\n",
			strings.Join(rb.KernelNames, ", "), len(rb.StageNames), len(rb.CFiles))
		fmt.Printf("  Rust module:  %s/bindings.rs (%d lines)\n", *outDir, strings.Count(rb.RustSource, "\n"))
		fmt.Printf("  C registry:   %s/bundle_registry.c\n", *outDir)
		fmt.Printf("  Metal source: %s/kernels.metal (%d lines)\n", *outDir, strings.Count(rb.MetalSource, "\n"))
		return nil
	}

	if targetMode == "lamp" || targetMode == "plugin" || targetMode == "web" {
		emitPlugin := *buildPlugin || targetMode == "lamp" || targetMode == "plugin"
		var paths []string
		if strings.TrimSpace(*corpusPath) != "" {
			paths = append(paths, strings.TrimSpace(*corpusPath))
		}
		paths = append(paths, fs.Args()...)
		if len(paths) == 0 {
			paths = []string{"corpus.lay"}
		}
		corpora := make([]*ast.Corpus, 0, len(paths))
		for _, p := range paths {
			c, err := loadCorpus(p)
			if err != nil {
				return err
			}
			corpora = append(corpora, c)
		}
		wb, err := lam.WriteWebBundle(corpora, lam.CompileWebOptions{
			BundleName:      strings.TrimSpace(*bundleName),
			EntryFilter:     strings.TrimSpace(*entry),
			BuildPlugin:     emitPlugin,
			MetallibMode:    strings.TrimSpace(*metallibMode),
			KeepMetalSource: *keepMetal,
		}, *outDir)
		if err != nil {
			return err
		}
		if emitPlugin {
			fmt.Printf("Compiled .lamp plugin %q into %s:\n", wb.BundleName, *outDir)
		} else {
			fmt.Printf("Compiled Metal/C99 bundle %q into %s:\n", wb.BundleName, *outDir)
		}
		fmt.Printf("  Provenance:   lam %s | Source-SHA256: %s\n", wb.Provenance.CompilerVersion, wb.Provenance.SourceSHA256)
		fmt.Printf("  Kernels:      [%s] (%d Metal stage shaders, %d C99 units)\n",
			strings.Join(wb.KernelNames, ", "), len(wb.StageNames), len(wb.CFiles))
		fmt.Printf("  Manifest:     %s/manifest.json\n", *outDir)
		if wb.HasMetallib {
			fmt.Printf("  Metallib:     %s/kernels.metallib (precompiled)\n", *outDir)
		}
		if !wb.HasMetallib || *keepMetal {
			fmt.Printf("  Metal source: %s/kernels.metal (%d lines)\n", *outDir, strings.Count(wb.MetalSource, "\n"))
		}
		if emitPlugin {
			fmt.Printf("  Plugin dylib: %s/libkernels.dylib\n", *outDir)
		} else {
			fmt.Printf("  Registry:     %s/lam_bundle_registry.m\n", *outDir)
		}
		return nil
	}

	cPath := strings.TrimSpace(*corpusPath)
	if cPath != "" && fs.NArg() > 0 {
		return fmt.Errorf("unexpected extra argument(s) %v alongside -corpus %q", fs.Args(), cPath)
	}
	if cPath == "" {
		if fs.NArg() > 1 {
			return fmt.Errorf("unexpected extra positional argument(s) %v", fs.Args()[1:])
		}
		if fs.NArg() == 1 {
			cPath = fs.Arg(0)
		}
	}
	if cPath == "" {
		cPath = "corpus.lay"
	}

	if targetMode == "swift" {
		c, err := loadCorpus(cPath)
		if err != nil {
			return err
		}
		mod, err := lam.WriteSwiftModule(c, lam.CompileSwiftOptions{
			ModuleStructName: strings.TrimSpace(*swiftType),
			EntryFilter:      strings.TrimSpace(*entry),
		}, *outDir)
		if err != nil {
			return err
		}
		fmt.Printf("Compiled Swift 6 Metal bindings for package %s (%s) into %s:\n",
			mod.Provenance.Package, mod.ModuleStructName, *outDir)
		fmt.Printf("  Provenance:   lam %s | Source-SHA256: %s\n", mod.Provenance.CompilerVersion, mod.Provenance.SourceSHA256)
		fmt.Printf("  Kernels:      [%s] (%d Metal stage shaders)\n", strings.Join(mod.KernelNames, ", "), len(mod.StageNames))
		fmt.Printf("  Runtime:      %s/%s (%d lines)\n", *outDir, mod.RuntimeFileName, strings.Count(mod.RuntimeSource, "\n"))
		fmt.Printf("  Swift source: %s/%s (%d lines)\n", *outDir, mod.SwiftFileName, strings.Count(mod.SwiftSource, "\n"))
		fmt.Printf("  Metal source: %s/%s (%d lines)\n", *outDir, mod.MetalFileName, strings.Count(mod.MetalSource, "\n"))
		return nil
	}
	if targetMode != "" && targetMode != "bench" {
		return fmt.Errorf("unsupported -target %q (expected \"rust\", \"lamp\", \"swift\", \"web\", or \"bench\")", *targetFlag)
	}
	if *entry == "" {
		return fmt.Errorf("-entry <kernel_selector> is required")
	}
	c, err := loadCorpus(cPath)
	if err != nil {
		return err
	}
	sel := strings.TrimPrefix(*entry, "kernel.")
	kd, ok := c.KernelMap()[sel]
	if !ok {
		return fmt.Errorf("kernel %q not found in %s", sel, cPath)
	}

	ck, mk, err := lam.BuildLayBenchmarkBinaries(c, kd, *dimsSpec, *outDir)
	if err != nil {
		return err
	}
	dimsLabel := "(host-only)"
	if len(mk.DimParams) > 0 {
		dimsLabel = strings.Join(mk.DimParams, ", ")
	}
	fmt.Printf("Compiled runtime-[N] .lay kernel %s (%s) into %s:\n", sel, mk.FnName, *outDir)
	fmt.Printf("  Runtime Dims: [%s]  |  GPU Dispatches: %d  |  Inputs: %d  |  Outputs: %d\n",
		dimsLabel, len(mk.StageNames), len(mk.Inputs), len(mk.Outputs))
	fmt.Printf("  C99 header:   %s/kernel.h\n", *outDir)
	fmt.Printf("  C99 source:   %s/kernel.c (%d lines) -> %s/bench_c\n",
		*outDir, strings.Count(ck.Source, "\n"), *outDir)
	fmt.Printf("  Metal source: %s/kernel.metal (%d lines) -> %s/bench_metal\n",
		*outDir, strings.Count(mk.Source, "\n"), *outDir)
	return nil
}

func cmdGrad(args []string) error {
	fs := flag.NewFlagSet("grad", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "", "path to .lay corpus (may also be passed as positional argument)")
	outPath := fs.String("out", "", "optional output file path for @synthesized .lay inspection dump")
	target := fs.String("word", "", "optional @grad function/kernel filter")
	writeInPlace := fs.Bool("write", false, "retired sidecar flag (adjoints are synthesized in memory from @grad)")
	fs.Usage = func() {
		fmt.Fprintf(fs.Output(), "Usage of grad:\n  lam grad [-word <fn>] [-out dump.lay] path/to/foo.lay\n\nFlags:\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(reorderFlagsBeforePositional(fs, args)); err != nil {
		return err
	}
	if *writeInPlace {
		return fmt.Errorf("-write is retired for Scala .lay packages: @grad synthesizes adjoints in memory with zero sidecar files (use -out <path> to save an @synthesized inspection dump)")
	}
	cPath := strings.TrimSpace(*corpusPath)
	if cPath != "" && fs.NArg() > 0 {
		return fmt.Errorf("unexpected extra argument(s) %v alongside -corpus %q", fs.Args(), cPath)
	}
	if cPath == "" {
		if fs.NArg() > 1 {
			return fmt.Errorf("unexpected extra positional argument(s) %v (usage: lam grad [-word <fn>] [-out dump.lay] path/to/foo.lay)", fs.Args()[1:])
		}
		if fs.NArg() == 1 {
			cPath = fs.Arg(0)
		}
	}
	if cPath == "" {
		return fmt.Errorf("usage: lam grad [-word <fn>] [-out dump.lay] path/to/foo.lay")
	}

	lam.InitLamPrimitives()
	c, err := ast.LoadCorpusFile(cPath)
	if err != nil {
		return err
	}
	dump, err := lam.FormatScalaSynthesizedGrad(c, *target)
	if err != nil {
		return err
	}
	if strings.TrimSpace(*outPath) != "" {
		return os.WriteFile(*outPath, []byte(dump), 0644)
	}
	fmt.Print(dump)
	return nil
}

func cmdPipeline(_ []string) error {
	return fmt.Errorf("`lam pipeline -schedule` has been retired in Phase 1 Step 5: express multi-stage pipelines directly as `.lay` kernels (e.g. `.shift3d`, `.map`, `.fold`, `.reduce2d`, `if (...) ... else ...`) and compile them with `lam compile -corpus <file.lay> -entry <kernel>`")
}
