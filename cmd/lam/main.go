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
	fmt.Println(`lam — Laminate Symbolic Pull-Array & Reverse-Mode AD Compiler (C99 SIMD + Apple Metal MSL)

Commands:
  primitives   List the 35 Laminate primitives (7 routing sigils ^ _ ~ \ , . ' + 28 compute/SOAC primitives)
  check        Verify acyclic DAG, sigil naming, Metal tensor shapes, and run tests (-backend vm|c|metal|both|all)
  stats        Report two-tier static ledger (L_compute + L_plumbing) and dynamic op cost (-problems -> W_dyn)
  compile      Compile an entrypoint to standalone C99 (-O3) and Apple Metal (.metal + GPU runner)
  pipeline     Compile a multi-stage layup schedule (e.g. "stage_a:1,stage_b:20,stage_c:1") into C99 & Metal runners
  grad         Source-to-source concatenative reverse-mode AD (.lam -> .lam VJP / fwd+bwd)`)
}

func loadCorpus(path string) (*ast.Corpus, error) {
	lam.InitLamPrimitives()
	return ast.LoadCorpusFile(path)
}

func countImportedWords(c *ast.Corpus) int {
	n := 0
	for _, w := range c.Dict {
		if w.ImportedFrom != "" {
			n++
		}
	}
	return n
}

// appendWordsToCorpusFile validates and appends newly generated dictionary words to the end of `path`
// without reformatting or stripping comments from the existing corpus text.
func appendWordsToCorpusFile(path string, orig *ast.Corpus, newWords []ast.WordDef) error {
	lam.InitLamPrimitives()
	dm := orig.DictMap()
	candidate := orig.Clone()
	for _, w := range newWords {
		if _, exists := dm[w.Name]; exists {
			return fmt.Errorf("word %q already exists in %s (use -name to pick a distinct word name)", w.Name, path)
		}
		candidate.Dict = append(candidate.Dict, w)
	}
	if err := candidate.ValidateAndSortDAG(); err != nil {
		return err
	}
	origBytes, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var sb strings.Builder
	sb.Write(origBytes)
	if len(origBytes) > 0 && origBytes[len(origBytes)-1] != '\n' {
		sb.WriteByte('\n')
	}
	for _, w := range newWords {
		if len(w.Body) == 0 {
			fmt.Fprintf(&sb, ": %s ;\n", w.Name)
		} else {
			fmt.Fprintf(&sb, ": %s %s ;\n", w.Name, ast.FormatSeq(w.Body))
		}
	}
	updated := sb.String()
	if _, err := ast.ParseCorpusWithDir(updated, filepath.Dir(path)); err != nil {
		return err
	}
	return os.WriteFile(path, []byte(updated), 0644)
}

func cmdPrimitives() {
	fmt.Printf("Laminate Base Primitives (%d total):\n\n", len(lam.LamPrimitives))
	fmt.Printf("  %-8s %-7s %-8s %-28s %s\n", "WORD", "KIND", "GRAD", "STACK EFFECT", "DESCRIPTION")
	fmt.Printf("  %-8s %-7s %-8s %-28s %s\n", "----", "----", "----", "------------", "-----------")
	for _, p := range lam.LamPrimitives {
		fmt.Printf("  %-8s %-7s %-8s %-28s %s\n", p.Name, p.Category, lam.GradSupport[p.Name].Status, p.Effect, p.Desc)
	}
	fmt.Printf("\nGRAD column (`lam grad` reverse-mode AD support):\n")
	fmt.Printf("  yes      differentiated\n")
	fmt.Printf("  zero     accepted; integer/bool result carries no gradient\n")
	fmt.Printf("  Every primitive is differentiable; see `lam grad -h` for how reduce and loops are handled.\n")
}

func cmdCheck(args []string) error {
	fs := flag.NewFlagSet("check", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "corpus.lam", "path to .lam corpus")
	probsPath := fs.String("problems", "problems.json", "path to problems .json")
	requireAll := fs.Bool("all", false, "require all problems solved")
	backend := fs.String("backend", "vm", "execution backend: vm, c (clang -O3), metal (Apple Metal GPU), both (VM + C), or all (VM + C + Metal)")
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
	passed := 0
	for _, r := range results {
		if r.Error == "" {
			passed++
			fmt.Printf("  PASS  @%-24s %d/%d tests  (L_static=%.2f) [%s]\n", r.ProblemID, r.Passed, r.Total, r.LStatic, *backend)
		} else {
			fmt.Printf("  FAIL  @%-24s %d/%d tests  -- %s\n", r.ProblemID, r.Passed, r.Total, r.Error)
		}
	}
	led := c.ComputeLedger()
	fmt.Printf("\nSummary: %d/%d passed | Words: %d (%d [plumb], %d [comp]) | L_static: %.2f (L_compute: %.2f + L_plumbing: %.2f)\n",
		passed, len(results), len(c.Dict), led.PlumbWords, led.CompWords, led.LStatic(), led.LCompute(), led.LPlumbing())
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
	exp, err := ast.ExpandAllToPrimitives(c)
	if err != nil {
		return err
	}

	led := c.ComputeLedger()
	expLed := exp.ComputeLedger()
	fmt.Printf("=== Laminate Static Cost Ledger ===\n")
	if len(c.Imports) > 0 {
		impWords := countImportedWords(c)
		localWords := len(c.Dict) - impWords
		fmt.Printf("  Imports:                 %2d  (%d local words + %d reachable imported words)\n",
			len(c.Imports), localWords, impWords)
	}
	fmt.Printf("  Dictionary:          %8.2f  (%d words: %d [plumb], %d [comp])\n",
		led.LDict(), len(c.Dict), led.PlumbWords, led.CompWords)
	fmt.Printf("  Entrypoints:         %8.2f  (%d problems, +1.00 framing each)\n",
		led.LEntry(), len(c.Solutions))
	fmt.Printf("  L_compute:           %8.2f\n", led.LCompute())
	fmt.Printf("  L_plumbing:          %8.2f  (%d routing tokens * 0.05)\n", led.LPlumbing(), led.PlumbingUnits)
	fmt.Printf("  L_static:            %8.2f  (expanded: %.2f)\n", led.LStatic(), expLed.LStatic())

	var dynRep *lam.CorpusDynamicReport
	if *probsPath != "" {
		probs, err := lam.LoadLamProblems(*probsPath)
		if err != nil {
			return err
		}
		dynRep, err = lam.ComputeDynamicCosts(c, probs)
		if err != nil {
			return err
		}
		fmt.Printf("\n=== Dynamic Op Cost (W_dyn, Hardware-Aligned) ===\n")
		for _, ed := range dynRep.Entries {
			fmt.Printf("  @%-23s W_dyn = %9.2f  (mean raw ops: %.1f / N_primary: %.1f across %d tests)\n",
				ed.ProblemID, ed.WDyn, ed.MeanRawOps, ed.MeanPrimaryN, ed.TestsEvaluated)
		}
		fmt.Printf("  W_dyn_total:         %8.2f\n", dynRep.WDynTotal)
		fmt.Printf("  Combined Score:      %8.2f  (L_static %.2f + W_dyn_total %.2f)\n",
			led.LStatic()+dynRep.WDynTotal, led.LStatic(), dynRep.WDynTotal)
	}

	wStats := ast.ComputeWordStats(c)
	if len(wStats) > 0 {
		fmt.Printf("\n=== Dictionary Words ===\n")
		fmt.Printf("  %-18s %-7s %5s %7s  %s\n", "WORD", "TAG", "USES", "COST", "BODY")
		fmt.Printf("  %-18s %-7s %5s %7s  %s\n", "----", "---", "----", "----", "----")
		for _, st := range wStats {
			fmt.Printf("  %-18s %-7s %5d %7.2f  %s\n", st.Name, st.Tag, st.Uses, st.DefCost(), st.Body)
		}
	}

	if len(c.Solutions) > 0 {
		fmt.Printf("\n=== Entrypoints ===\n")
		for _, s := range c.Solutions {
			eStatic := ast.UnitsToScore(led.EntryUnitsByID[s.ProblemID])
			expStatic := ast.UnitsToScore(expLed.EntryUnitsByID[s.ProblemID])
			if dynRep != nil {
				if ed, ok := dynRep.ByProblem[s.ProblemID]; ok {
					fmt.Printf("  @%-23s L_static=%6.2f (exp %7.2f) | W_dyn=%8.2f  %s\n",
						s.ProblemID, eStatic, expStatic, ed.WDyn, ast.FormatSeq(s.Body))
					continue
				}
			}
			fmt.Printf("  @%-23s L_static=%6.2f (exp %7.2f)  %s\n",
				s.ProblemID, eStatic, expStatic, ast.FormatSeq(s.Body))
		}
	}
	return nil
}

func cmdCompile(args []string) error {
	fs := flag.NewFlagSet("compile", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "corpus.lam", "path to .lam corpus")
	probsPath := fs.String("problems", "problems.json", "problems.json providing input tensor shape sample")
	entry := fs.String("entry", "", "entrypoint ID (without @)")
	testIdx := fs.Int("test", 1, "1-based test index to specialize shapes and dump input.bin from")
	resizeN := fs.Int("resize-arrays", 0, "optional new primary grid length N (scales [N0]... -> [N]... without large JSON)")
	outDir := fs.String("out", "/tmp/lam_build", "output directory for kernel.c, kernel.metal, bench_c, bench_metal")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *entry == "" {
		return fmt.Errorf("-entry <milestone_id> is required")
	}
	c, err := loadCorpus(*corpusPath)
	if err != nil {
		return err
	}
	sol, ok := c.SolutionMap()[*entry]
	if !ok {
		return fmt.Errorf("entrypoint @%s not found in %s", *entry, *corpusPath)
	}
	probs, err := lam.LoadLamProblems(*probsPath)
	if err != nil {
		return err
	}
	var prob *lam.LamProblem
	for i := range probs {
		if probs[i].ID == *entry {
			prob = &probs[i]
			break
		}
	}
	if prob == nil || *testIdx < 1 || *testIdx > len(prob.Tests) {
		return fmt.Errorf("problem @%s or test #%d not found", *entry, *testIdx)
	}
	tc := prob.Tests[*testIdx-1]
	inVals := make([]lam.Value, len(tc.In))
	for i, raw := range tc.In {
		inVals[i], err = lam.ParseJSONValue(raw)
		if err != nil {
			return err
		}
	}
	var ck, mk *lam.CompiledKernel
	if *resizeN > 0 && len(inVals) > 0 && inVals[0].Kind == lam.KindArray {
		oldN := inVals[0].Shape.ArrayLen
		inShapes := make([]lam.Shape, len(inVals))
		for i, v := range inVals {
			inShapes[i] = lam.ResizeArrayShapes(v.Shape, oldN, *resizeN)
		}
		ck, mk, err = lam.BuildBenchmarkBinariesFromShapes(c, sol.Body, inShapes, *outDir)
	} else {
		ck, mk, err = lam.BuildBenchmarkBinaries(c, sol.Body, inVals, *outDir)
	}
	if err != nil {
		return err
	}
	fmt.Printf("Compiled @%s into %s:\n", *entry, *outDir)
	fmt.Printf("  Grid Threads: %d  |  InFloats: %d  |  OutFloats: %d  |  OutShape: %s\n",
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
	corpusPath := fs.String("corpus", "corpus.lam", "path to .lam corpus")
	target := fs.String("word", "", "dictionary word name or @entrypoint to differentiate")
	inSpec := fs.String("in", "", "semicolon-separated input shapes, e.g. \"(f32,f32); f32\"")
	activeSpec := fs.String("active", "", "optional comma-separated 1/0 activity mask matching -in")
	outName := fs.String("name", "", "generated VJP word name (defaults to <word>_vjp)")
	split := fs.Bool("split", false, "also emit <name>_fwd and <name>_bwd dictionary words")
	keepPrimal := fs.Bool("keep-primal", false, "leave primal output below active gradients in VJP")
	writeInPlace := fs.Bool("write", false, "append generated word(s) back into -corpus")
	fs.Usage = func() {
		fmt.Fprintf(fs.Output(), "Usage of grad:\n")
		fs.PrintDefaults()
		fmt.Fprintf(fs.Output(), "\n%s\n", lam.GradSupportSummary)
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *target == "" || *inSpec == "" {
		return fmt.Errorf("usage: lam grad -corpus <file.lam> -word <word|@entry> -in \"shape1; shape2\"")
	}
	lam.InitLamPrimitives()
	c, err := ast.LoadCorpusFileWithRoots(*corpusPath, strings.TrimPrefix(*target, "@"))
	if err != nil {
		return err
	}
	var seq []ast.Node
	baseName := *target
	if strings.HasPrefix(*target, "@") {
		baseName = (*target)[1:]
		sol, ok := c.SolutionMap()[baseName]
		if !ok {
			return fmt.Errorf("entrypoint %s not found", *target)
		}
		seq = sol.Body
	} else {
		w, ok := c.DictMap()[*target]
		if !ok {
			return fmt.Errorf("word %q not found", *target)
		}
		seq = w.Body
	}

	rawParts := strings.Split(*inSpec, ";")
	var inShapes []lam.Shape
	for _, p := range rawParts {
		if strings.TrimSpace(p) == "" {
			continue
		}
		sh, err := lam.ParseShapeSpec(p)
		if err != nil {
			return err
		}
		inShapes = append(inShapes, sh)
	}
	var actMask []bool
	if *activeSpec != "" {
		ap := strings.Split(*activeSpec, ",")
		if len(ap) != len(inShapes) {
			return fmt.Errorf("-active count %d != -in count %d", len(ap), len(inShapes))
		}
		for _, tok := range ap {
			actMask = append(actMask, strings.TrimSpace(tok) == "1" || strings.TrimSpace(tok) == "true")
		}
	}

	res, err := lam.DifferentiateSeq(c, seq, lam.GradOptions{
		InShapes:   inShapes,
		ActiveMask: actMask,
		KeepPrimal: *keepPrimal,
	})
	if err != nil {
		return err
	}
	vjpName := *outName
	if vjpName == "" {
		vjpName = baseName + "_vjp"
	}

	if *writeInPlace {
		var newWords []ast.WordDef
		if *split {
			newWords = append(newWords,
				ast.WordDef{Name: baseName + "_fwd", Body: res.FwdBody},
				ast.WordDef{Name: baseName + "_bwd", Body: res.BwdBody},
			)
		}
		newWords = append(newWords, ast.WordDef{Name: vjpName, Body: res.VJPBody})
		if err := appendWordsToCorpusFile(*corpusPath, c, newWords); err != nil {
			return err
		}
		fmt.Printf("Appended : %s (hasTape=%v) to %s\n", vjpName, res.HasTape, *corpusPath)
		return nil
	}

	if *split {
		fmt.Printf(": %s_fwd %s ;\n", baseName, ast.FormatSeq(res.FwdBody))
		fmt.Printf(": %s_bwd %s ;\n", baseName, ast.FormatSeq(res.BwdBody))
	}
	fmt.Printf(": %s %s ;\n", vjpName, ast.FormatSeq(res.VJPBody))
	return nil
}

func cmdPipeline(args []string) error {
	fs := flag.NewFlagSet("pipeline", flag.ContinueOnError)
	corpusPath := fs.String("corpus", "corpus.lam", "path to .lam corpus")
	probsPath := fs.String("problems", "problems.json", "problems.json providing input tensor shape sample")
	schedSpec := fs.String("schedule", "", "comma-separated stage:repeats list, e.g. \"stage_a:1,stage_b:20,stage_c:1\"")
	sampleEntry := fs.String("sample-entry", "", "optional entrypoint ID to read input shapes from (defaults to first stage)")
	testIdx := fs.Int("test", 1, "1-based test index to specialize shapes from")
	resizeN := fs.Int("resize-arrays", 0, "optional new primary grid length N (scales [N0]... -> [N]...)")
	outDir := fs.String("out", "/tmp/lam_pipeline", "output directory for pipeline.c, pipeline.metal, pipe_c, pipe_metal")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *schedSpec == "" {
		return fmt.Errorf("-schedule <stage1:rep1,stage2:rep2,...> is required")
	}
	stages, err := lam.ParsePipelineSchedule(*schedSpec)
	if err != nil {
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
	targetID := *sampleEntry
	if targetID == "" {
		targetID = stages[0].EntryID
	}
	var prob *lam.LamProblem
	for i := range probs {
		if probs[i].ID == targetID {
			prob = &probs[i]
			break
		}
	}
	if prob == nil || *testIdx < 1 || *testIdx > len(prob.Tests) {
		return fmt.Errorf("problem @%s or test #%d not found in %s", targetID, *testIdx, *probsPath)
	}
	tc := prob.Tests[*testIdx-1]
	inShapes := make([]lam.Shape, len(tc.In))
	for i, raw := range tc.In {
		iv, err := lam.ParseJSONValue(raw)
		if err != nil {
			return err
		}
		inShapes[i] = iv.Shape
	}
	if *resizeN > 0 && len(inShapes) > 0 && inShapes[0].Kind == lam.KindArray {
		oldN := inShapes[0].ArrayLen
		for i := range inShapes {
			inShapes[i] = lam.ResizeArrayShapes(inShapes[i], oldN, *resizeN)
		}
	}
	cp, err := lam.BuildPipelineBinariesFromShapes(c, stages, inShapes, *outDir)
	if err != nil {
		return err
	}
	fmt.Printf("Compiled %d-stage (%d dispatches/step) pipeline into %s:\n",
		cp.UniqueKernels, cp.DispatchesPerStep, *outDir)
	fmt.Printf("  Grid Threads: %d  |  StateFloats: %d  |  InFloats: %d\n",
		cp.GridThreads, cp.StateFloats, cp.InFloats)
	fmt.Printf("  C99 pipeline:   %s/pipeline.c (%d lines) -> %s/pipe_c\n",
		*outDir, strings.Count(cp.CSource, "\n"), *outDir)
	fmt.Printf("  Metal pipeline: %s/pipeline.metal (%d lines) -> %s/pipe_metal\n",
		*outDir, strings.Count(cp.MetalSource, "\n"), *outDir)
	return nil
}
