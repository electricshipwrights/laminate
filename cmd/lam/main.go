package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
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
	fmt.Println(`lam — Laminate Value Smalltalk Ply (.lam) & Layup (.lay) Reverse-Mode AD Compiler (C99 SIMD + Apple Metal MSL)

Commands:
  primitives   List the 36 Value Smalltalk .lam primitives + .lay stage primitives and their reverse-mode AD status
  check        Verify acyclic DAG, shape/kernel types, fault parity (G6), and optional -grad central FD (G4) (-backend vm|c|c-emu|metal|both|all)
  stats        Report static ledger (L_compute + L_plumbing), .lay stage dispatches/DRAM/peak RAM, and dynamic op cost (W_dyn)
  compile      Compile a typed .lay (runtime-[N]) or .lam (-dims N=1024) kernel entrypoint to standalone C99 (-O3) and Apple Metal
  grad         Source-to-source coupled .lay + .lam Value Smalltalk reverse-mode AD (Grad/Tape shapes + VJP / Fwd+Bwd)`)
}

func loadCorpus(path string) (*ast.Corpus, error) {
	lam.InitLamPrimitives()
	return ast.LoadCorpusFile(path)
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
	fmt.Printf("Laminate Value Smalltalk .lam Primitives (%d total):\n\n", len(lam.LamPrimitives))
	fmt.Printf("  %-20s %-7s %-6s %-44s %s\n", "SELECTOR", "KIND", "GRAD", "SIGNATURE", "DESCRIPTION")
	fmt.Printf("  %-20s %-7s %-6s %-44s %s\n", "--------", "----", "----", "---------", "-----------")
	for _, p := range lam.LamPrimitives {
		fmt.Printf("  %-20s %-7s %-6s %-44s %s\n", p.Name, p.Category, lam.GradSupport[p.Name].Status, p.Effect, p.Desc)
	}
	fmt.Printf("\nLaminate Value Smalltalk .lay Stage Primitives (%d total):\n\n", len(lam.LayPrimitives))
	fmt.Printf("  %-24s %-7s %-6s %-48s %s\n", "SELECTOR", "KIND", "GRAD", "SIGNATURE", "DESCRIPTION")
	fmt.Printf("  %-24s %-7s %-6s %-48s %s\n", "--------", "----", "----", "---------", "-----------")
	for _, p := range lam.LayPrimitives {
		fmt.Printf("  %-24s %-7s %-6s %-48s %s\n", p.Name, p.Category, "yes", p.Effect, p.Desc)
	}
	fmt.Printf("\nGRAD column (`lam grad` reverse-mode AD support):\n")
	fmt.Printf("  yes      differentiated\n")
	fmt.Printf("  zero     accepted; integer/bool result carries ZeroCot (0 bytes)\n")
	fmt.Printf("  Every .lam and .lay primitive is differentiable; see `lam grad -h` for fold and target conventions.\n")
}

func cmdCheck(args []string) error {
	fs := flag.NewFlagSet("check", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "corpus.lam", "path to .lam corpus")
	probsPath := fs.String("problems", "problems.json", "path to problems .json")
	requireAll := fs.Bool("all", false, "require all problems solved")
	backend := fs.String("backend", "vm", "execution backend: vm (64-bit), c (64-bit oracle), c-emu (CPU f32/df64), metal (Apple Metal GPU), both (VM + C), or all (VM + C + c-emu + Metal)")
	checkGrad := fs.Bool("grad", false, "run exhaustive full-coordinate step-scanned central-FD gradient verification (G4 <=1e-5 median, <=1e-4 max vs 64-bit C99) and VJP backend parity (G2/G5/G6)")
	if err := fs.Parse(args); err != nil {
		return err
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
		if r.Error == "" {
			passed++
			fmt.Printf("  PASS  %-30s %d/%d tests  (L_static=%.2f) [%s]%s\n", r.ProblemID, r.Passed, r.Total, r.LStatic, *backend, g3Tag)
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
	return verifyErr
}

func cmdStats(args []string) error {
	fs := flag.NewFlagSet("stats", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "corpus.lam", "path to .lam corpus")
	probsPath := fs.String("problems", "", "optional problems.json to evaluate dynamic op cost (W_dyn)")
	if err := fs.Parse(args); err != nil {
		return err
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
		for _, st := range mStats {
			fmt.Printf("  %-28s %-7s %5d %7.2f  %s\n", st.Name, st.Tag, st.Uses, st.DefCost(), st.Body)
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
					fmt.Printf("  %-28s L_static=%6.2f | W_dyn=%8.2f  -> %s  [ %s ]\n",
						kd.Selector, eStatic, ed.WDyn, ast.FormatTypeExpr(kd.ReturnType), ast.FormatBodyInline(kd.Body))
					continue
				}
			}
			fmt.Printf("  %-28s L_static=%6.2f  -> %s  [ %s ]\n",
				kd.Selector, eStatic, ast.FormatTypeExpr(kd.ReturnType), ast.FormatBodyInline(kd.Body))
		}
	}
	return nil
}

func cmdCompile(args []string) error {
	fs := flag.NewFlagSet("compile", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "corpus.lam", "path to .lam corpus")
	entry := fs.String("entry", "", "kernel Smalltalk selector (e.g. \"rotatePoints:by:\")")
	dimsSpec := fs.String("dims", "", "symbolic dimension specialization, e.g. \"N=1024\" or \"1024\" (no problems.json needed)")
	probsPath := fs.String("problems", "", "optional problems.json to dump test fixture input.bin")
	testIdx := fs.Int("test", 1, "1-based test index when -problems is provided")
	resizeN := fs.Int("resize-arrays", 0, "optional new primary grid length N when -problems is provided")
	outDir := fs.String("out", "/tmp/lam_build", "output directory for kernel.c, kernel.metal, bench_c, bench_metal")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *entry == "" {
		return fmt.Errorf("-entry <kernel_selector> is required")
	}
	c, err := loadCorpus(*corpusPath)
	if err != nil {
		return err
	}
	sel := strings.TrimPrefix(*entry, "kernel.")
	kd, ok := c.KernelMap()[sel]
	if !ok {
		return fmt.Errorf("kernel %q not found in %s", sel, *corpusPath)
	}

	if c.IsLay {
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

	var ck, mk *lam.CompiledKernel
	synthInput := false
	if *probsPath != "" && *dimsSpec == "" {
		probs, err := lam.LoadLamProblems(*probsPath)
		if err != nil {
			return err
		}
		var prob *lam.LamProblem
		for i := range probs {
			if probs[i].ID == sel {
				prob = &probs[i]
				break
			}
		}
		if prob == nil || *testIdx < 1 || *testIdx > len(prob.Tests) {
			return fmt.Errorf("problem %q or test #%d not found in %s", sel, *testIdx, *probsPath)
		}
		tc := prob.Tests[*testIdx-1]
		if *resizeN > 0 {
			inShapes, outShape, rErr := lam.ResizeKernelFromJSON(c, kd, tc.In, *resizeN)
			if rErr != nil {
				return rErr
			}
			synthInput = true
			ck, mk, err = lam.BuildBenchmarkBinariesFromShapes(c, kd, inShapes, outShape, *outDir)
		} else {
			inVals, _, _, outShape, sErr := lam.SpecializeKernelFromJSON(c, kd, tc.In, tc.Out)
			if sErr != nil {
				return sErr
			}
			ck, mk, err = lam.BuildBenchmarkBinaries(c, kd, inVals, outShape, *outDir)
		}
		if err != nil {
			return err
		}
	} else {
		inShapes, outShape, err := lam.SpecializeKernelDims(c, kd, *dimsSpec)
		if err != nil {
			return err
		}
		synthInput = true
		ck, mk, err = lam.BuildBenchmarkBinariesFromShapes(c, kd, inShapes, outShape, *outDir)
		if err != nil {
			return err
		}
	}
	if synthInput && lam.ShapesHaveNonFloatLeaves(ck.InShapes) {
		fmt.Fprintf(os.Stderr, "warning: kernel %s has i32/bool inputs; synthetic input.bin fills {i32. i32. i32} triples with factors of N, other i32 slots with 1 (or 0 for length-1 arrays), and bool slots with true.\n"+
			"         If those inputs must satisfy a custom relation (e.g. non-cubic lattice dims, indices, or counts), the benchmark\n"+
			"         may trap or time the wrong path: build from a fixture instead with -problems <file> (and no -dims).\n", sel)
	}

	fmt.Printf("Compiled kernel %s (%s) into %s:\n", sel, mk.FnName, *outDir)
	fmt.Printf("  Grid Threads: %d  |  InFloats: %d  |  OutFloats: %d  |  OutType: %s\n",
		mk.GridThreads, mk.InFloats, mk.OutFloats, mk.OutShape.String())
	fmt.Printf("  C99 source:   %s/kernel.c (%d lines) -> %s/bench_c\n",
		*outDir, strings.Count(ck.Source, "\n"), *outDir)
	fmt.Printf("  Metal source: %s/kernel.metal (%d lines) -> %s/bench_metal\n",
		*outDir, strings.Count(mk.Source, "\n"), *outDir)
	if len(mk.InShapes) >= 1 && mk.OutShape.Equal(mk.InShapes[0]) {
		fmt.Printf("  Ping-pong:    %s/sim_c & %s/sim_metal (GPU-resident multi-step MLUPS runner)\n", *outDir, *outDir)
	}
	return nil
}

func cmdGrad(args []string) error {
	fs := flag.NewFlagSet("grad", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "", "path to .lay or .lam corpus (may also be passed as positional argument: lam grad path/to/foo.lay)")
	outPath := fs.String("out", "", "optional output file path for @synthesized Scala .lay inspection dump")
	target := fs.String("word", "", "optional target function/kernel filter (required for legacy Smalltalk .lam/.lay)")
	inSpec := fs.String("in", "", "semicolon-separated input types for legacy Smalltalk helper plies")
	activeSpec := fs.String("active", "", "optional comma-separated 1/0 activity mask (legacy Smalltalk)")
	outName := fs.String("name", "", "optional custom VJP selector (legacy Smalltalk)")
	split := fs.Bool("split", false, "also emit nominal Tape shape, Fwd method/kernel, and Bwd method/kernel (legacy Smalltalk)")
	keepPrimal := fs.Bool("keep-primal", false, "return { primalOut. gradShape } from combined VJP (legacy Smalltalk)")
	writeInPlace := fs.Bool("write", false, "idempotently write or replace generated declarations in place (legacy Smalltalk only)")
	fs.Usage = func() {
		fmt.Fprintf(fs.Output(), "Usage of grad:\n  lam grad path/to/foo.lay [-out dump.lay] [-word <fn>]\n\nFlags:\n")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	cPath := strings.TrimSpace(*corpusPath)
	if cPath == "" && fs.NArg() > 0 {
		cPath = fs.Arg(0)
	}
	if cPath == "" {
		cPath = "corpus.lam"
	}

	lam.InitLamPrimitives()

	// Peek dialect via `LoadCorpusFile` first when `-word` is omitted or file is Scala `.lay`/`.lam`:
	if cProbe, probeErr := ast.LoadCorpusFile(cPath); probeErr == nil && cProbe.Dialect == ast.DialectScala {
		if *writeInPlace {
			return fmt.Errorf("-write is retired for Scala .lay packages: @grad synthesizes adjoints in memory with zero sidecar files (use -out <path> to save an @synthesized inspection dump)")
		}
		dump, err := lam.FormatScalaSynthesizedGrad(cProbe, *target)
		if err != nil {
			return err
		}
		if strings.TrimSpace(*outPath) != "" {
			if err := os.WriteFile(*outPath, []byte(dump), 0644); err != nil {
				return err
			}
			return nil
		}
		fmt.Print(dump)
		return nil
	} else if probeErr != nil && *target == "" {
		return probeErr
	}

	if *target == "" {
		return fmt.Errorf("usage: lam grad path/to/foo.lay [-out dump.lay] (or legacy Smalltalk: lam grad -corpus <file.lam> -word <target>)")
	}

	c, err := ast.LoadCorpusFileForGrad(cPath, *target, *outName)
	if err != nil {
		return err
	}
	if c.Dialect == ast.DialectScala {
		if *writeInPlace {
			return fmt.Errorf("-write is retired for Scala .lay packages: @grad synthesizes adjoints in memory with zero sidecar files (use -out <path> to save an @synthesized inspection dump)")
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

	var inShapes []lam.Shape
	if strings.TrimSpace(*inSpec) != "" {
		for _, p := range strings.Split(*inSpec, ";") {
			if strings.TrimSpace(p) == "" {
				continue
			}
			sh, err := lam.ParseShapeSpecWithCorpus(c, p)
			if err != nil {
				return err
			}
			inShapes = append(inShapes, sh)
		}
	}

	var actMask []bool
	if strings.TrimSpace(*activeSpec) != "" {
		for _, tok := range strings.Split(*activeSpec, ",") {
			t := strings.TrimSpace(tok)
			actMask = append(actMask, t == "1" || t == "true")
		}
	}

	res, err := lam.DifferentiateTarget(c, *target, lam.GradOptions{
		InShapes:   inShapes,
		ActiveMask: actMask,
		CustomName: strings.TrimSpace(*outName),
		Split:      *split,
		KeepPrimal: *keepPrimal,
	})
	if err != nil {
		return err
	}

	if *writeInPlace {
		canonCorpus, err := filepath.Abs(cPath)
		if err != nil {
			return err
		}
		writtenPath, err := lam.WriteGradToFile(canonCorpus, res, *split)
		if err != nil {
			return err
		}
		fmt.Printf("Wrote %sGrad (hasTape=%v) into %s\n", res.Stem, res.HasTape, writtenPath)
		return nil
	}

	outStr := res.FormatDecls(*split)
	if strings.TrimSpace(*outPath) != "" {
		return os.WriteFile(*outPath, []byte(outStr), 0644)
	}
	fmt.Print(outStr)
	return nil
}

func cmdPipeline(_ []string) error {
	return fmt.Errorf("`lam pipeline -schedule` has been retired in Phase 1 Step 5: express multi-stage pipelines directly as `.lay` kernels (e.g. `shift3d:by:halo:`, `collect:`, `inject:into:`, `reduce2dWith:init:into:`, `ifTrue:ifFalse:`) and compile them with `lam compile -corpus <file.lay> -entry <kernel>` (no -dims specialization needed)")
}
