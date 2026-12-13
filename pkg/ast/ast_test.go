package ast

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func initTestPrimitives() {
	SetActivePrimitives([]PrimitiveInfo{
		{Name: "^", Category: "route", Effect: "x -- x x", Desc: "dup"},
		{Name: "_", Category: "route", Effect: "x --", Desc: "drop"},
		{Name: "~", Category: "route", Effect: "x y -- y x", Desc: "swap"},
		{Name: `\`, Category: "route", Effect: "x [Q] -- ... x", Desc: "dip"},
		{Name: ",", Category: "route", Effect: "a b -- (a, b)", Desc: "pair"},
		{Name: ".", Category: "route", Effect: "(a, b) -- a b", Desc: "unpair"},
		{Name: "'", Category: "route", Effect: "x [Q] -- [x Q]", Desc: "curry"},
		{Name: "i", Category: "comb", Effect: "[Q] -- ...", Desc: "unquote"},
		{Name: "+", Category: "arith", Effect: "a b -- c", Desc: "add"},
		{Name: "-", Category: "arith", Effect: "a b -- c", Desc: "sub"},
		{Name: "*", Category: "arith", Effect: "a b -- c", Desc: "mul"},
		{Name: "/", Category: "arith", Effect: "a b -- c", Desc: "div"},
		{Name: "sin", Category: "math", Effect: "x -- y", Desc: "sin"},
		{Name: "map", Category: "soac", Effect: "arr [Q] -- arr'", Desc: "map"},
		{Name: "while", Category: "ctrl", Effect: "s [C] [B] -- s'", Desc: "while"},
	})
}

func TestTokenizeAndParseSeq(t *testing.T) {
	initTestPrimitives()

	toks, err := Tokenize(`# leading comment
: sq ^ * ; # trailing comment
@main 42 -3.5 1e-4 true false "hi\nthere" [ 1 + ] ;`)
	if err != nil {
		t.Fatalf("Tokenize failed: %v", err)
	}
	if len(toks) != 17 {
		t.Fatalf("expected 17 tokens, got %d: %v", len(toks), toks)
	}

	if _, err := Tokenize(`"unterminated`); err == nil {
		t.Fatalf("expected error on unterminated string literal")
	}
	if _, err := Tokenize(`"unterminated\`); err == nil {
		t.Fatalf("expected error on unterminated string escape")
	}

	nodes, err := ParseSeq(`10 -2.5 true false "abc" [ ^ + ] [ ]`)
	if err != nil {
		t.Fatalf("ParseSeq failed: %v", err)
	}
	if len(nodes) != 7 {
		t.Fatalf("expected 7 nodes, got %d", len(nodes))
	}
	gotFmt := FormatSeq(nodes)
	wantFmt := `10 -2.5 true false "abc" [ ^ + ] [ ]`
	if gotFmt != wantFmt {
		t.Fatalf("FormatSeq mismatch:\n got: %s\nwant: %s", gotFmt, wantFmt)
	}

	for _, bad := range []string{`[ 1 +`, `1 + ]`, `1 ; 2`, `.25`} {
		if _, err := ParseSeq(bad); err == nil {
			t.Fatalf("expected ParseSeq error on %q", bad)
		}
	}
}

func TestParseCorpusValidationAndDAGSort(t *testing.T) {
	initTestPrimitives()

	// Out-of-order definitions should sort topologically into [~^, sq, hypot2].
	src := `
: hypot2 ~^ _ sq ~ sq + ;
: sq ^ * ;
: ~^ [ ^ ] \ ~ ;
@entry 3.0 4.0 hypot2 ;
`
	c, err := ParseCorpus(src)
	if err != nil {
		t.Fatalf("ParseCorpus failed: %v", err)
	}
	if len(c.Dict) != 3 || c.Dict[0].Name != "sq" || c.Dict[1].Name != "~^" || c.Dict[2].Name != "hypot2" {
		t.Fatalf("unexpected topological order: %+v", c.Dict)
	}
	cp := c.Clone()
	cp.Dict[0].Name = "mutated"
	if c.Dict[0].Name != "sq" {
		t.Fatalf("Clone did not deep-copy Dict slice")
	}

	// FormatCorpus round-trip
	formatted := FormatCorpus(c)
	c2, err := ParseCorpus(formatted)
	if err != nil {
		t.Fatalf("ParseCorpus(FormatCorpus) failed: %v\n%s", err, formatted)
	}
	if len(c2.Dict) != len(c.Dict) || len(c2.Solutions) != len(c.Solutions) {
		t.Fatalf("round-trip count mismatch")
	}

	// ExpandAllToPrimitives
	exp, err := ExpandAllToPrimitives(c)
	if err != nil {
		t.Fatalf("ExpandAllToPrimitives failed: %v", err)
	}
	if len(exp.Dict) != 0 || len(exp.Solutions) != 1 {
		t.Fatalf("expected 0 dict words and 1 solution after expansion, got %d and %d", len(exp.Dict), len(exp.Solutions))
	}
	syms := map[string]bool{}
	CollectSyms(exp.Solutions[0].Body, syms)
	for sym := range syms {
		if !IsPrimitive(sym) {
			t.Fatalf("non-primitive symbol %q remained after ExpandAllToPrimitives", sym)
		}
	}
}

func TestParseCorpusRejections(t *testing.T) {
	initTestPrimitives()

	cases := []struct {
		name    string
		src     string
		wantSub string
	}{
		{"missing_name", `:`, "expected word name"},
		{"invalid_name_at", `: @bad 1 + ;`, "invalid word name"},
		{"literal_name_int", `: 123 1 + ;`, "cannot be a literal"},
		{"literal_name_float", `: 1.5 1 + ;`, "cannot be a literal"},
		{"literal_name_bool", `: true 1 + ;`, "cannot be a literal"},
		{"leading_dot_name", `: .5 . . ;`, "ambiguous leading-dot"},
		{"legacy_sigil_name", `: dup ^ ;`, "legacy routing word"},
		{"redefine_prim", `: + - ;`, "cannot redefine base primitive"},
		{"dup_word", `: a 1 + ; : a 2 + ;`, "duplicate word definition"},
		{"dup_solution", `@p 1 ; @p 2 ;`, "duplicate solution"},
		{"unknown_word_in_dict", `: a nope ;`, "unknown word"},
		{"unknown_word_in_sol", `@p nope ;`, "unknown word"},
		{"direct_cycle", `: a a ;`, "cyclic word definition"},
		{"mutual_cycle", `: a b ; : b a ;`, "cyclic word definition"},
		{"plumb_with_letter", `: over [ ^ ] \ ~ ;`, "pure-plumbing word"},
		{"comp_without_letter", `: ^2 ^ * ;`, "compute word"},
		{"unexpected_top", `123`, "unexpected top-level token"},
		{"reserved_import_name", `: import 1 + ;`, "reserved keyword"},
		{"import_without_dir", `import "lib.lam" ; @p 1 ;`, "without a base directory"},
		{"import_missing_quote", `import lib.lam ;`, "expected quoted string path"},
		{"import_empty_path", `import "" ;`, "cannot be empty"},
		{"import_missing_semi", `import "lib.lam" @p 1 ;`, "expected ';'"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseCorpus(tc.src)
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParseCorpus(%q): got err=%v, want substring %q", tc.src, err, tc.wantSub)
			}
		})
	}
}

func TestLedgerAndWordStats(t *testing.T) {
	initTestPrimitives()

	c, err := ParseCorpus(`
: ~^ [ ^ ] \ ~ ;
: scale_sin sin * ;
@p ~^ scale_sin [ 1.0 + ] map ;
`)
	if err != nil {
		t.Fatalf("ParseCorpus: %v", err)
	}
	led := c.ComputeLedger()
	if led.PlumbWords != 1 || led.CompWords != 1 {
		t.Fatalf("unexpected word classification: plumb=%d comp=%d", led.PlumbWords, led.CompWords)
	}
	if led.StaticUnits != led.ComputeUnits+led.PlumbingUnits {
		t.Fatalf("ledger sum mismatch: %d != %d + %d", led.StaticUnits, led.ComputeUnits, led.PlumbingUnits)
	}

	stats := ComputeWordStats(c)
	if len(stats) != 2 {
		t.Fatalf("expected 2 word stats, got %d", len(stats))
	}
	if stats[0].Name != "~^" || !stats[0].IsPlumbing || stats[0].Tag != "[plumb]" || stats[0].Uses != 1 {
		t.Fatalf("unexpected stat[0]: %+v", stats[0])
	}
	if stats[1].Name != "scale_sin" || stats[1].IsPlumbing || stats[1].Tag != "[comp]" || stats[1].Uses != 1 {
		t.Fatalf("unexpected stat[1]: %+v", stats[1])
	}
}

func TestModuleImportsDiamondAndTreeShaking(t *testing.T) {
	initTestPrimitives()
	dir := t.TempDir()
	stdDir := filepath.Join(dir, "stdlib")
	appDir := filepath.Join(dir, "app")
	if err := os.MkdirAll(stdDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(appDir, 0755); err != nil {
		t.Fatal(err)
	}

	write := func(p, content string) {
		t.Helper()
		if err := os.WriteFile(p, []byte(content), 0644); err != nil {
			t.Fatal(err)
		}
	}

	// Base module imported via two paths (diamond: app -> {vec, trig} -> core), plus unused words.
	write(filepath.Join(stdDir, "core.lam"), `
: ~^ [ ^ ] \ ~ ;
: .~_ . ~ _ ;
: sq ^ * ;
: unused_core 99.0 + ;
`)
	write(filepath.Join(stdDir, "vec.lam"), `
import "core.lam" ;
: hypot_sq ~^ _ sq ~ sq + ;
: unused_vec .~_ unused_core ;
`)
	write(filepath.Join(stdDir, "trig.lam"), `
import "./core.lam" ;
: sin_sq sin sq ;
`)
	mainPath := filepath.Join(appDir, "main.lam")
	write(mainPath, `
import "../stdlib/vec.lam" ;
import "../stdlib/trig.lam" ;
: local_fn sin_sq + ;
@entry hypot_sq 0.5 local_fn ;
`)

	c, err := LoadCorpusFile(mainPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile(diamond): %v", err)
	}
	dm := c.DictMap()
	for _, want := range []string{"~^", "sq", "hypot_sq", "sin_sq", "local_fn"} {
		if _, ok := dm[want]; !ok {
			t.Fatalf("expected reachable word %q in Dict, got %v", want, c.Dict)
		}
	}
	for _, pruned := range []string{".~_", "unused_core", "unused_vec"} {
		if _, ok := dm[pruned]; ok {
			t.Fatalf("expected unused imported word %q to be tree-shaken", pruned)
		}
	}
	if dm["local_fn"].ImportedFrom != "" || dm["sq"].ImportedFrom == "" {
		t.Fatalf("unexpected ImportedFrom tags: local_fn=%q sq=%q", dm["local_fn"].ImportedFrom, dm["sq"].ImportedFrom)
	}

	// ExtraRoots retains an otherwise-unreferenced imported word and its transitive deps.
	cExtra, err := LoadCorpusFileWithRoots(mainPath, "unused_vec")
	if err != nil {
		t.Fatalf("LoadCorpusFileWithRoots: %v", err)
	}
	dmExtra := cExtra.DictMap()
	for _, want := range []string{"unused_vec", "unused_core", ".~_"} {
		if _, ok := dmExtra[want]; !ok {
			t.Fatalf("expected extra-root dependency %q to be retained", want)
		}
	}

	// Cyclic imports must be rejected cleanly.
	cycA := filepath.Join(dir, "cyc_a.lam")
	cycB := filepath.Join(dir, "cyc_b.lam")
	write(cycA, `import "cyc_b.lam" ; : fa 1.0 + ;`)
	write(cycB, `import "cyc_a.lam" ; : fb 2.0 + ;`)
	if _, err := LoadCorpusFile(cycA); err == nil || !strings.Contains(err.Error(), "cyclic import") {
		t.Fatalf("expected cyclic import error, got %v", err)
	}

	// Duplicate word across distinct modules or between local and imported must be rejected.
	dupMod := filepath.Join(dir, "dup_mod.lam")
	write(dupMod, `: sq ^ * ;`)
	dupApp := filepath.Join(dir, "dup_app.lam")
	write(dupApp, `import "stdlib/core.lam" ; import "dup_mod.lam" ; @p 2.0 sq ;`)
	if _, err := LoadCorpusFile(dupApp); err == nil || !strings.Contains(err.Error(), "duplicate imported word") {
		t.Fatalf("expected duplicate imported word error, got %v", err)
	}

	dupLocal := filepath.Join(dir, "dup_local.lam")
	write(dupLocal, `import "stdlib/core.lam" ; : sq ^ * ; @p 2.0 sq ;`)
	if _, err := LoadCorpusFile(dupLocal); err == nil || !strings.Contains(err.Error(), "already imported") {
		t.Fatalf("expected local-vs-imported duplicate word error, got %v", err)
	}

	// Syntax/naming errors inside an unused word of an imported module must still be caught!
	badStd := filepath.Join(dir, "bad_std.lam")
	write(badStd, `: good ^ * ; : over [ ^ ] \ ~ ;`)
	useBad := filepath.Join(dir, "use_bad.lam")
	write(useBad, `import "bad_std.lam" ; @p 2.0 good ;`)
	if _, err := LoadCorpusFile(useBad); err == nil || !strings.Contains(err.Error(), "pure-plumbing word") {
		t.Fatalf("expected validation error inside imported module, got %v", err)
	}
}
