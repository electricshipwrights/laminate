package lam

import (
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func loadInlineScalaLayCorpus(t *testing.T, pkg string, lamSrc string, laySrc string) *ast.Corpus {
	t.Helper()
	InitLamPrimitives()
	dir := t.TempDir()
	if strings.TrimSpace(lamSrc) != "" {
		if err := os.WriteFile(filepath.Join(dir, pkg+".lam"), []byte(lamSrc), 0644); err != nil {
			t.Fatal(err)
		}
	}
	layPath := filepath.Join(dir, pkg+".lay")
	if err := os.WriteFile(layPath, []byte(laySrc), 0644); err != nil {
		t.Fatal(err)
	}
	c, err := ast.LoadCorpusFile(layPath)
	if err != nil {
		t.Fatalf("LoadCorpusFile(%s): %v", pkg, err)
	}
	return c
}

// extractStageFunctionBody returns the body lines of the first stage work function
// (`_work` in C99 or `kernel void ...` in Metal MSL).
func extractStageFunctionBody(t *testing.T, src string, marker string) string {
	t.Helper()
	idx := strings.Index(src, marker)
	if idx < 0 {
		t.Fatalf("could not find stage marker %q in generated source:\n%s", marker, src)
	}
	rest := src[idx:]
	openIdx := strings.Index(rest, "{")
	if openIdx < 0 {
		t.Fatalf("missing '{' after %q", marker)
	}
	depth := 0
	for i := openIdx; i < len(rest); i++ {
		switch rest[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return rest[openIdx+1 : i]
			}
		}
	}
	t.Fatalf("unbalanced braces after %q", marker)
	return ""
}

// extractInnermostForOrKernelBody extracts the per-element loop body in C99 (`for (int _gid = ...`)
// or the Metal kernel body after the `gid >= ...` guard.
func extractPerThreadBodyC99(t *testing.T, src string) string {
	t.Helper()
	workBody := extractStageFunctionBody(t, src, "_work(void* _vctx")
	marker := "for (int _gid = _start; _gid < _end; _gid++)"
	idx := strings.Index(workBody, marker)
	if idx < 0 {
		t.Fatalf("missing _gid loop in C99 work body:\n%s", workBody)
	}
	return extractStageFunctionBody(t, workBody[idx:], marker)
}

func extractPerThreadBodyMetal(t *testing.T, src string) string {
	t.Helper()
	pos := 0
	for {
		idx := strings.Index(src[pos:], "kernel void ")
		if idx < 0 {
			break
		}
		sub := src[pos+idx:]
		body := extractStageFunctionBody(t, sub, "kernel void ")
		headerEnd := strings.Index(sub, "{")
		header := sub[:headerEnd]
		if strings.Contains(header, "out_buf") {
			return body
		}
		pos += idx + len("kernel void ")
	}
	return extractStageFunctionBody(t, src, "kernel void ")
}

func splitAtFirstIfBlock(t *testing.T, body string) (beforeIf string, insideThen string, insideElse string, afterIf string) {
	t.Helper()
	reIf := regexp.MustCompile(`(?m)^\s*if\s*\([^)]+\)\s*\{`)
	loc := reIf.FindStringIndex(body)
	if loc == nil {
		t.Fatalf("expected an `if (...) {` block in per-thread body, got:\n%s", body)
	}
	// Note: in Metal / SwiftMetal, skip prologue bounds/zero-length `if` blocks (`_stage_n` / `gid >=`) completely (including their `{ ... }` body!).
	pos := 0
	for {
		sub := body[pos:]
		m := reIf.FindStringIndex(sub)
		if m == nil {
			t.Fatalf("expected data `if (...) {` block in body, got:\n%s", body)
		}
		stmtHeader := strings.TrimSpace(sub[m[0]:m[1]])
		if strings.Contains(stmtHeader, "gid >=") || strings.Contains(stmtHeader, "_stage_n") {
			openB := pos + m[0] + strings.Index(sub[m[0]:], "{")
			d := 0
			endB := openB
			for i := openB; i < len(body); i++ {
				if body[i] == '{' {
					d++
				} else if body[i] == '}' {
					d--
					if d == 0 {
						endB = i + 1
						break
					}
				}
			}
			pos = endB
			continue
		}
		loc = []int{pos + m[0], pos + m[1]}
		break
	}
	beforeIf = body[:loc[0]]
	openBrace := strings.Index(body[loc[0]:], "{") + loc[0]
	depth := 0
	thenEnd := -1
	for i := openBrace; i < len(body); i++ {
		if body[i] == '{' {
			depth++
		} else if body[i] == '}' {
			depth--
			if depth == 0 {
				thenEnd = i
				break
			}
		}
	}
	if thenEnd < 0 {
		t.Fatalf("unbalanced `if` braces in:\n%s", body)
	}
	insideThen = body[openBrace+1 : thenEnd]
	rem := body[thenEnd+1:]
	trimmedRem := strings.TrimLeft(rem, " \t\r\n")
	if strings.HasPrefix(trimmedRem, "else") {
		elseOpenRel := strings.Index(rem, "{")
		if elseOpenRel >= 0 {
			elseOpen := thenEnd + 1 + elseOpenRel
			depth = 0
			elseEnd := -1
			for i := elseOpen; i < len(body); i++ {
				if body[i] == '{' {
					depth++
				} else if body[i] == '}' {
					depth--
					if depth == 0 {
						elseEnd = i
						break
					}
				}
			}
			if elseEnd >= 0 {
				insideElse = body[elseOpen+1 : elseEnd]
				afterIf = body[elseEnd+1:]
				return
			}
		}
	}
	afterIf = rem
	return
}

func TestSparseBandStencilDominatorLoadSinkingAndOOBFault(t *testing.T) {
	lamSrc := `
package sparseband

def bandLaplacian(idx, st, c) =
  (st.xm + st.xp + st.ym + st.yp + st.zm + st.zp - 6.0 * st.c) * c + idx * 0.001
`
	laySrc := `
package sparseband

kernel def stepBand[N](
  band: Buf[F32, N],
  u: Buf[F32, N],
  coeff: Buf[F32, N],
  deadBuf: Buf[F32, N],
  dims: (I32, I32, I32)
): Buf[F32, N] = {
  View.map(0 until N, band, u.stencil6(dims, Halo.Zero), coeff, deadBuf) { (idx, b, st, c, dead) =>
    if (b > 0.5f) bandLaplacian(idx, st, c) else 0.0f
  }.toBuf
}
`
	c := loadInlineScalaLayCorpus(t, "sparseband", lamSrc, laySrc)
	kd := c.KernelMap()["stepBand"]
	plan, err := LowerLayKernel(c, kd)
	if err != nil {
		t.Fatalf("LowerLayKernel(stepBand): %v", err)
	}

	// 1. Inspect C99, Metal MSL, and Swift-package Metal MSL codegen:
	cComp, err := CompileLayPlan(plan, TargetC, "lam_stepBand")
	if err != nil {
		t.Fatalf("CompileLayPlan(TargetC): %v", err)
	}
	mComp, err := CompileLayPlan(plan, TargetMetal, "lam_stepBand")
	if err != nil {
		t.Fatalf("CompileLayPlan(TargetMetal): %v", err)
	}
	swiftMod, err := CompileSwiftModule(c, CompileSwiftOptions{})
	if err != nil {
		t.Fatalf("CompileSwiftModule: %v", err)
	}

	reIBLoad := regexp.MustCompile(`\b_ib(\d+)\s*\[`)
	reModOp := regexp.MustCompile(`%`)

	checkTargetBody := func(label string, perThreadBody string) {
		t.Helper()
		beforeIf, insideThen, insideElse, _ := splitAtFirstIfBlock(t, perThreadBody)

		// Completely dead `deadBuf` means at most 3 `_ib*` buffers are referenced anywhere (`band`, `u`, `coeff`):
		seenAll := map[string]bool{}
		for _, m := range reIBLoad.FindAllStringSubmatch(perThreadBody, -1) {
			seenAll[m[1]] = true
		}
		if len(seenAll) != 3 {
			t.Fatalf("%s: expected exactly 3 live input buffers (band, u, coeff; deadBuf dropped), got %d (%v)\nbody:\n%s",
				label, len(seenAll), seenAll, perThreadBody)
		}

		// Above `if (b > 0.5f)`: ONLY `band` (`_ib0`) may be read; `u` and `coeff` must have 0 loads!
		beforeIBs := reIBLoad.FindAllStringSubmatch(beforeIf, -1)
		if len(beforeIBs) != 1 || beforeIBs[0][1] != "0" {
			t.Fatalf("%s: expected ONLY _ib0 (band) load before `if`, got matches %v in:\n%s",
				label, beforeIBs, beforeIf)
		}
		// Zero 3D index `ix/iy/iz` modulo decompositions before `if`:
		if reModOp.MatchString(beforeIf) {
			t.Fatalf("%s: expected 0 integer modulo (`%%`) index decompositions before `if`, got:\n%s",
				label, beforeIf)
		}
		// Zero `_ib` loads in `else` arm:
		if matches := reIBLoad.FindAllString(insideElse, -1); len(matches) != 0 {
			t.Fatalf("%s: expected 0 `_ib` loads in `else` arm, got %v in:\n%s", label, matches, insideElse)
		}

		// Inside `then` arm: `u` and `coeff` loads appear here, and `(iz, iy, ix)` decomposition (`%` twice) is shared ONCE across all 6 taps!
		modCount := len(reModOp.FindAllString(insideThen, -1))
		if modCount != 2 {
			t.Fatalf("%s: expected shared 3D coordinate decomposition (exactly 2 `%%` ops across all 6 stencil6 taps) inside `then`, got %d in:\n%s",
				label, modCount, insideThen)
		}

		// Verify all 6 shifted neighbor loads on `_ib1` (`u`) are guarded inside `if (inB)` (no `: 0)` clamped-index `_ib1[0]` reads!):
		if strings.Contains(insideThen, ": 0)") {
			t.Fatalf("%s: expected Halo.Zero loads to be guarded by `if (inB)` without `: 0)` clamped index reads:\n%s",
				label, insideThen)
		}
		// Count `_ib1[` loads inside `then`: 6 neighbor taps (each inside its `if (inB)` block) + 1 center load = 7 total.
		reU := regexp.MustCompile(`\b_ib1\s*\[`)
		if gotU := len(reU.FindAllString(insideThen, -1)); gotU != 7 {
			t.Fatalf("%s: expected 7 `_ib1` loads (center + 6 neighbors) inside `then`, got %d:\n%s",
				label, gotU, insideThen)
		}
	}

	checkTargetBody("C99", extractPerThreadBodyC99(t, cComp.Source))
	checkTargetBody("Metal", extractPerThreadBodyMetal(t, mComp.Source))
	checkTargetBody("SwiftMetal", extractPerThreadBodyMetal(t, swiftMod.MetalSource))

	// 2. Hardware MMU `PROT_NONE` guard-page proof in C99:
	//    (a) When `band` is all 0.0, `u`, `coeff`, and `deadBuf` can ALL point to unreadable `PROT_NONE` pages -> 0 faults / 0 segfaults!
	//    (b) On a `1x1x1` grid (`dims = (1, 1, 1)`), every shifted neighbor of `stencil6` has `inB == false`!
	//         verify a pure shifted tap kernel with `band = 1.0` (entering `if`!) and `u` mapped `PROT_NONE` does NOT read `u[0]`!
	if HasCCompiler() {
		verifyC99ProtNoneGuard(t, cComp)

		onlyNeighborsLay := `
package guard1x1

kernel def onlyShifted[N](
  band: Buf[F32, N],
  u: Buf[F32, N],
  dims: (I32, I32, I32)
): Buf[F32, N] = {
  View.map(band, u.stencil6(dims, Halo.Zero)) { (b, st) =>
    if (b > 0.5f) (st.xm + st.xp + st.ym + st.yp + st.zm + st.zp) else -1.0f
  }.toBuf
}
`
		c1x1 := loadInlineScalaLayCorpus(t, "guard1x1", "", onlyNeighborsLay)
		p1x1, err := LowerLayKernel(c1x1, c1x1.KernelMap()["onlyShifted"])
		if err != nil {
			t.Fatalf("LowerLayKernel(onlyShifted): %v", err)
		}
		comp1x1, err := CompileLayPlan(p1x1, TargetC, "lam_onlyShifted")
		if err != nil {
			t.Fatalf("CompileLayPlan(onlyShifted): %v", err)
		}
		verifyC99BoundaryZeroNoRead1x1(t, comp1x1)
	}

	// 3. Numerical parity (VM == C99 == c-emu == Metal) on a 3x3x3 grid with interior, boundary, and non-band cells:
	const n = 27
	bandElems := make([]Value, n)
	uElems := make([]Value, n)
	coeffElems := make([]Value, n)
	deadElems := make([]Value, n)
	for i := 0; i < n; i++ {
		// Activate corner (0), face center (4), interior center (13), and upper corner (26); rest inactive (0.0):
		if i == 0 || i == 4 || i == 13 || i == 26 {
			bandElems[i] = FloatVal(1.0)
		} else {
			bandElems[i] = FloatVal(0.0)
		}
		uElems[i] = FloatVal(float32(1.5 + 0.25*float64(i)))
		coeffElems[i] = FloatVal(float32(0.5 + 0.1*float64(i%5)))
		deadElems[i] = FloatVal(float32(999.0 * float64(i)))
	}
	bandArr, _ := ArrayVal(bandElems)
	uArr, _ := ArrayVal(uElems)
	coeffArr, _ := ArrayVal(coeffElems)
	deadArr, _ := ArrayVal(deadElems)
	goodDims, _ := TupleVal([]Value{IntVal(3), IntVal(3), IntVal(3)})

	outs := runScalaLay4Backends(t, plan, nil, [][]Value{{bandArr, uArr, coeffArr, deadArr, goodDims}}, 1e-5, 1e-5)
	for i := 0; i < n; i++ {
		got := outs[0].Elems[i].AsF64()
		if i != 0 && i != 4 && i != 13 && i != 26 {
			if got != 0.0 {
				t.Fatalf("inactive cell %d expected 0.0, got %v", i, got)
			}
		} else if got == 0.0 {
			t.Fatalf("active band cell %d expected non-zero stencil value, got 0.0", i)
		}
	}

	// 4. Malformed `dims` (`nx * ny * nz != N`) MUST still report `LAM_FAULT_OOB` even when `band` is 0.0 everywhere (0% enter `if`):
	allZeroBandElems := make([]Value, n)
	for i := 0; i < n; i++ {
		allZeroBandElems[i] = FloatVal(0.0)
	}
	allZeroBand, _ := ArrayVal(allZeroBandElems)
	for _, bad := range [][3]int32{{3, 3, 2}, {0, 3, 9}, {-1, 3, 9}, {28, 1, 1}} {
		badDims, _ := TupleVal([]Value{IntVal(bad[0]), IntVal(bad[1]), IntVal(bad[2])})
		assertScalaLayFault4Backends(t, plan, map[string]int{"N": n}, []Value{allZeroBand, uArr, coeffArr, deadArr, badDims}, FaultOOB)
	}
}

func verifyC99ProtNoneGuard(t *testing.T, ck *CompiledLayKernel) {
	t.Helper()
	dimsTy := regexp.MustCompile(`(lam_tup_\d+_t)\s+in_dims`).FindStringSubmatch(ck.Header)[1]
	dir := t.TempDir()
	cFile := filepath.Join(dir, "harness.c")
	binFile := filepath.Join(dir, "harness")
	mainSrc := ck.Source + strings.ReplaceAll(`
#include <sys/mman.h>
#include <unistd.h>

int main(void) {
    size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    double* unmapped = (double*)mmap(NULL, pg, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (unmapped == MAP_FAILED) return 2;

    double band[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double out[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    DIMS_TY dims = { 2, { 2, 2 } };
    uint32_t flt = 0u;
    lam_stepBand(8, band, unmapped, unmapped, unmapped, dims, out, &flt);
    if (flt != 0u) return 3;
    for (int i = 0; i < 8; i++) {
        if (out[i] != 0.0) return 4;
    }

    // Now pass invalid dims (2*2*3 != 8) while u/coeff/deadBuf remain PROT_NONE and band is all 0.0:
    DIMS_TY bad_dims = { 2, { 2, 3 } };
    uint32_t bad_flt = 0u;
    lam_stepBand(8, band, unmapped, unmapped, unmapped, bad_dims, out, &bad_flt);
    if ((bad_flt & LAM_FAULT_OOB) == 0u) return 5;

    munmap(unmapped, pg);
    return 0;
}
`, "DIMS_TY", dimsTy)
	if err := os.WriteFile(cFile, []byte(mainSrc), 0644); err != nil {
		t.Fatal(err)
	}
	ccCmd := exec.Command("cc", "-std=c99", "-O2", cFile, "-lm", "-lpthread", "-o", binFile)
	if out, err := ccCmd.CombinedOutput(); err != nil {
		t.Fatalf("compile C99 PROT_NONE harness failed: %v\n%s", err, string(out))
	}
	if out, err := exec.Command(binFile).CombinedOutput(); err != nil {
		t.Fatalf("C99 PROT_NONE harness failed (sunk/dead buffers were read!): %v\n%s", err, string(out))
	}
}

func verifyC99BoundaryZeroNoRead1x1(t *testing.T, ck *CompiledLayKernel) {
	t.Helper()
	dimsTy := regexp.MustCompile(`(lam_tup_\d+_t)\s+in_dims`).FindStringSubmatch(ck.Header)[1]
	dir := t.TempDir()
	cFile := filepath.Join(dir, "harness1x1.c")
	binFile := filepath.Join(dir, "harness1x1")
	mainSrc := ck.Source + strings.ReplaceAll(`
#include <sys/mman.h>
#include <unistd.h>

int main(void) {
    size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    double* unmapped = (double*)mmap(NULL, pg, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (unmapped == MAP_FAILED) return 2;

    double band[1] = {1.0};
    double out[1] = {-99.0};
    DIMS_TY dims = { 1, { 1, 1 } };
    uint32_t flt = 0u;
    // On a 1x1x1 grid, all 6 Halo.Zero neighbor taps have !inB; even with band[0] == 1.0 entering if,
    // unmapped (u) must NEVER be dereferenced (not even u[0])!
    lam_onlyShifted(1, band, unmapped, dims, out, &flt);
    if (flt != 0u) return 3;
    if (out[0] != 0.0) return 4;

    munmap(unmapped, pg);
    return 0;
}
`, "DIMS_TY", dimsTy)
	if err := os.WriteFile(cFile, []byte(mainSrc), 0644); err != nil {
		t.Fatal(err)
	}
	ccCmd := exec.Command("cc", "-std=c99", "-O2", cFile, "-lm", "-lpthread", "-o", binFile)
	if out, err := ccCmd.CombinedOutput(); err != nil {
		t.Fatalf("compile C99 1x1 boundary harness failed: %v\n%s", err, string(out))
	}
	if out, err := exec.Command(binFile).CombinedOutput(); err != nil {
		t.Fatalf("C99 1x1 boundary harness segfaulted or failed (`u[0]` was read on !inB!): %v\n%s", err, string(out))
	}
}

func TestWideStructPartialFieldLoadSinking(t *testing.T) {
	lamSrc := `
package widestate

case class WideCell(
  tag,
  f0,
  f1, f2, f3, f4, f5, f6, f7, f8,
  dead9, dead10
)

def evalWallCell(c, scale) =
  c.f0 + scale * (c.f1 + c.f2 + c.f3 + c.f4 + c.f5 + c.f6 + c.f7 + c.f8)
`
	laySrc := `
package widestate

case class WideCell(
  tag: I32,
  f0: F32,
  f1: F32, f2: F32, f3: F32, f4: F32, f5: F32, f6: F32, f7: F32, f8: F32,
  dead9: F32, dead10: F32
)

kernel def wallFluxViewMap[N](cells: Buf[WideCell, N], scale: Buf[F32, N]): Buf[F32, N] = {
  View.map(cells, scale) { (c, sc) =>
    val base = c.f0 * 0.5f
    if (c.tag >= 3) base + evalWallCell(c, sc) else base
  }.toBuf
}

kernel def wallFluxBufMap[N](cells: Buf[WideCell, N], scale: F32): Buf[F32, N] = {
  cells.map { c =>
    val base = c.f0 * 0.5f
    if (c.tag >= 3) base + evalWallCell(c, scale) else base
  }
}
`
	c := loadInlineScalaLayCorpus(t, "widestate", lamSrc, laySrc)
	swiftMod, err := CompileSwiftModule(c, CompileSwiftOptions{})
	if err != nil {
		t.Fatalf("CompileSwiftModule: %v", err)
	}
	_ = swiftMod

	for _, kName := range []string{"wallFluxViewMap", "wallFluxBufMap"} {
		plan, err := LowerLayKernel(c, c.KernelMap()[kName])
		if err != nil {
			t.Fatalf("LowerLayKernel(%s): %v", kName, err)
		}
		cComp, err := CompileLayPlan(plan, TargetC, "lam_"+kName)
		if err != nil {
			t.Fatalf("CompileLayPlan(%s, C): %v", kName, err)
		}
		mComp, err := CompileLayPlan(plan, TargetMetal, "lam_"+kName)
		if err != nil {
			t.Fatalf("CompileLayPlan(%s, Metal): %v", kName, err)
		}

		for _, pair := range []struct {
			label string
			body  string
		}{
			{kName + "/C99", extractPerThreadBodyC99(t, cComp.Source)},
			{kName + "/Metal", extractPerThreadBodyMetal(t, mComp.Source)},
		} {
			beforeIf, insideThen, insideElse, afterIf := splitAtFirstIfBlock(t, pair.body)

			// `tag` and `f0` must be loaded ONCE before `if` and 0 times inside `if`/`else`:
			for _, eagerField := range []string{".f_tag", ".f_f0"} {
				if cnt := strings.Count(beforeIf, eagerField); cnt != 1 {
					t.Fatalf("%s: expected %s loaded 1x before `if`, got %d in:\n%s", pair.label, eagerField, cnt, beforeIf)
				}
				if cnt := strings.Count(insideThen, eagerField) + strings.Count(insideElse, eagerField); cnt != 0 {
					t.Fatalf("%s: expected %s loaded 0x inside `if/else`, got %d in:\n%s", pair.label, eagerField, cnt, pair.body)
				}
			}

			// `f1..f8` must be loaded 0x before `if`, 1x inside `then`, and 0x in `else`/after:
			for _, sunkField := range []string{".f_f1", ".f_f2", ".f_f3", ".f_f4", ".f_f5", ".f_f6", ".f_f7", ".f_f8"} {
				if cnt := strings.Count(beforeIf, sunkField); cnt != 0 {
					t.Fatalf("%s: expected %s loaded 0x before `if`, got %d in:\n%s", pair.label, sunkField, cnt, beforeIf)
				}
				if cnt := strings.Count(insideThen, sunkField); cnt != 1 {
					t.Fatalf("%s: expected %s loaded 1x inside `then`, got %d in:\n%s", pair.label, sunkField, cnt, insideThen)
				}
				if cnt := strings.Count(insideElse, sunkField) + strings.Count(afterIf, sunkField); cnt != 0 {
					t.Fatalf("%s: expected %s loaded 0x in `else`/after, got %d in:\n%s", pair.label, sunkField, cnt, pair.body)
				}
			}

			// `dead9` and `dead10` must NEVER be loaded anywhere in the per-thread body:
			for _, deadField := range []string{".f_dead9", ".f_dead10"} {
				if strings.Contains(pair.body, deadField) {
					t.Fatalf("%s: dead field %s must not appear in per-thread body:\n%s", pair.label, deadField, pair.body)
				}
			}
		}
	}

	// Verify numerical parity across backends:
	planVM, _ := LowerLayKernel(c, c.KernelMap()["wallFluxViewMap"])
	planBM, _ := LowerLayKernel(c, c.KernelMap()["wallFluxBufMap"])
	wSh := planVM.Inputs[0].ElemShape
	mkCell := func(tag int32, base float32) Value {
		flds := make([]Value, 12)
		flds[0] = IntVal(tag)
		for j := 1; j < 12; j++ {
			flds[j] = FloatVal(base + float32(j)*0.25)
		}
		sv, err := ShapeVal(wSh, flds)
		if err != nil {
			t.Fatal(err)
		}
		return sv
	}
	cellsVal, _ := ArrayVal([]Value{
		mkCell(0, 1.0),
		mkCell(2, 2.0),
		mkCell(3, 3.0),
		mkCell(5, -1.5),
	})
	scalesVal, _ := ArrayVal([]Value{FloatVal(0.2), FloatVal(0.2), FloatVal(0.2), FloatVal(0.2)})
	out1 := runScalaLay4Backends(t, planVM, nil, [][]Value{{cellsVal, scalesVal}}, 1e-5, 1e-5)
	out2 := runScalaLay4Backends(t, planBM, nil, [][]Value{{cellsVal, FloatVal(0.2)}}, 1e-5, 1e-5)
	if !ValuesApproxEqual(out1[0], out2[0], 1e-5, 1e-5) {
		t.Fatalf("wallFluxViewMap vs wallFluxBufMap mismatch: %s vs %s", out1[0].String(), out2[0].String())
	}
}

func TestNestedIfLCADiamondAndLoopHoisting(t *testing.T) {
	lamSrc := `
package lcadia

def weightedLoop(x) =
  Arr(1.0, 2.0, 3.0, 4.0).foldLeft(0.0) { (acc, w) => acc + w * x }
`
	laySrc := `
package lcadia

kernel def nestedDiamond[N](
  outerMask: Buf[I32, N],
  subMask: Buf[I32, N],
  diamondBuf: Buf[F32, N],
  thenOnlyBuf: Buf[F32, N],
  elseOnlyBuf: Buf[F32, N],
  loopBuf: Buf[F32, N]
): Buf[F32, N] = {
  View.map(outerMask, subMask, diamondBuf, thenOnlyBuf, elseOnlyBuf, loopBuf) { (om, sm, dia, tOnly, eOnly, lp) =>
    if (om > 0) {
      val branchVal = if (sm > 0) (dia * 2.0f + tOnly) else (dia + 3.0f - eOnly)
      branchVal + weightedLoop(lp)
    } else {
      0.0f
    }
  }.toBuf
}
`
	c := loadInlineScalaLayCorpus(t, "lcadia", lamSrc, laySrc)
	plan, err := LowerLayKernel(c, c.KernelMap()["nestedDiamond"])
	if err != nil {
		t.Fatalf("LowerLayKernel(nestedDiamond): %v", err)
	}
	cComp, err := CompileLayPlan(plan, TargetC, "lam_nestedDiamond")
	if err != nil {
		t.Fatalf("CompileLayPlan(TargetC): %v", err)
	}
	mComp, err := CompileLayPlan(plan, TargetMetal, "lam_nestedDiamond")
	if err != nil {
		t.Fatalf("CompileLayPlan(TargetMetal): %v", err)
	}

	reIB := regexp.MustCompile(`\b_ib(\d+)\s*\[`)
	for _, pair := range []struct {
		label string
		body  string
	}{
		{"C99", extractPerThreadBodyC99(t, cComp.Source)},
		{"Metal", extractPerThreadBodyMetal(t, mComp.Source)},
	} {
		beforeOuter, insideOuterThen, insideOuterElse, _ := splitAtFirstIfBlock(t, pair.body)

		// Above `if (om > 0)`: ONLY `_ib0` (`outerMask`) may be loaded! Even `subMask` (`_ib1`) is sunk inside `if (om > 0)`!
		outerIBs := reIB.FindAllStringSubmatch(beforeOuter, -1)
		if len(outerIBs) != 1 || outerIBs[0][1] != "0" {
			t.Fatalf("%s: expected ONLY _ib0 (outerMask) before outer `if`, got %v in:\n%s",
				pair.label, outerIBs, beforeOuter)
		}
		if len(reIB.FindAllString(insideOuterElse, -1)) != 0 {
			t.Fatalf("%s: expected 0 loads in outer `else`, got:\n%s", pair.label, insideOuterElse)
		}

		// Split `insideOuterThen` at the inner `if (sm > 0)`:
		beforeInner, insideInnerThen, insideInnerElse, afterInner := splitAtFirstIfBlock(t, insideOuterThen)

		// Inside `if (om > 0)` BEFORE `if (sm > 0)`:
		// - `subMask` (1 load), `diamondBuf` (LCA of inner `then` & `else` -> 1 load!), and `loopBuf` (LCA outside `for` loop -> 1 load!)
		// - Neither `thenOnlyBuf` nor `elseOnlyBuf` may appear before `if (sm > 0)`!
		beforeInnerMatches := reIB.FindAllStringSubmatch(beforeInner, -1)
		// Also check `afterInner` in case `loopBuf` was placed before `for` in `afterInner`:
		// Because our LCA pass pre-forces `outerThenBlk.forceLeaves` at entry of `outerThen`, `diamondBuf` and `loopBuf` are loaded ONCE in `beforeInner`!
		if len(beforeInnerMatches) != 3 {
			t.Fatalf("%s: expected exactly 3 loads (subMask, diamondBuf, loopBuf) at top of outer `then` before inner `if`, got %v in:\n%s",
				pair.label, beforeInnerMatches, beforeInner)
		}
		// Inside inner `then`: ONLY `thenOnlyBuf` (1 load) — `diamondBuf` is NOT re-loaded!
		innerThenMatches := reIB.FindAllStringSubmatch(insideInnerThen, -1)
		if len(innerThenMatches) != 1 {
			t.Fatalf("%s: expected exactly 1 load (thenOnlyBuf) in inner `then` (diamondBuf must not duplicate!), got %v in:\n%s",
				pair.label, innerThenMatches, insideInnerThen)
		}
		// Inside inner `else`: ONLY `elseOnlyBuf` (1 load) — `diamondBuf` is NOT re-loaded!
		innerElseMatches := reIB.FindAllStringSubmatch(insideInnerElse, -1)
		if len(innerElseMatches) != 1 {
			t.Fatalf("%s: expected exactly 1 load (elseOnlyBuf) in inner `else` (diamondBuf must not duplicate!), got %v in:\n%s",
				pair.label, innerElseMatches, insideInnerElse)
		}
		// Inside `afterInner` (which contains the `for` loop of `foldLeft`): 0 `_ib*` buffer loads inside the loop!
		if afterMatches := reIB.FindAllStringSubmatch(afterInner, -1); len(afterMatches) != 0 {
			t.Fatalf("%s: expected 0 `_ib*` loads inside `afterInner` (`foldLeft` loop must use hoisted loopBuf!), got %v in:\n%s",
				pair.label, afterMatches, afterInner)
		}
	}

	omVal, _ := ArrayVal([]Value{IntVal(0), IntVal(1), IntVal(1), IntVal(0)})
	smVal, _ := ArrayVal([]Value{IntVal(1), IntVal(1), IntVal(0), IntVal(0)})
	diaVal, _ := ArrayVal([]Value{FloatVal(10.0), FloatVal(5.0), FloatVal(7.0), FloatVal(99.0)})
	tVal, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(2.5), FloatVal(100.0), FloatVal(1.0)})
	eVal, _ := ArrayVal([]Value{FloatVal(1.0), FloatVal(200.0), FloatVal(1.5), FloatVal(1.0)})
	lpVal, _ := ArrayVal([]Value{FloatVal(8.0), FloatVal(0.5), FloatVal(0.25), FloatVal(4.0)})
	runScalaLay4Backends(t, plan, nil, [][]Value{{omVal, smVal, diaVal, tVal, eVal, lpVal}}, 1e-5, 1e-5)
}

func TestMappedShift3DZeroHaloBoundarySafetyAndFoldStencilSinking(t *testing.T) {
	laySrc := `
package mappedshift

kernel def shiftedDiv[N](
  mask: Buf[I32, N],
  u: Buf[F32, N],
  w: Buf[F32, N],
  dims: (I32, I32, I32)
): Buf[F32, N] = {
  val ratioShift = View.map(u, w) { (x, y) => y / x }.shift3d(dims, (1, 0, 0), Halo.Zero)
  View.map(mask, ratioShift) { (m, r) =>
    if (m > 0) r else -5.0f
  }.toBuf
}

kernel def sparseStencilFold[N](
  u: Buf[F32, N],
  dims: (I32, I32, I32)
): F32 = {
  u.stencil6(dims, Halo.Zero).fold(0.0f) { (acc, st) =>
    acc + (if (st.c > 0.5f) (st.xm + st.xp) else 0.0f)
  }
}
`
	c := loadInlineScalaLayCorpus(t, "mappedshift", "", laySrc)

	// 1. `shiftedDiv`: `u[0] = 0.0f`!
	//    On a `2x1x1` grid (`dims = (2, 1, 1)`), delta = `(1, 0, 0)`:
	//    - Thread 0 (`ix = 0`): `inB == true`, shifted index is `1`, reads `w[1] / u[1] = 6.0 / 2.0 = 3.0` (does NOT divide by `u[0]`)!
	//    - Thread 1 (`ix = 1`): `inB == false` (`Halo.Zero`); MUST return `0.0f` WITHOUT evaluating `w[0] / u[0]` (which would raise `LAM_FAULT_DIV_ZERO` if clamped to index 0!).
	planDiv, err := LowerLayKernel(c, c.KernelMap()["shiftedDiv"])
	if err != nil {
		t.Fatalf("LowerLayKernel(shiftedDiv): %v", err)
	}
	mask2, _ := ArrayVal([]Value{IntVal(1), IntVal(1)})
	u2, _ := ArrayVal([]Value{FloatVal(0.0), FloatVal(2.0)})
	w2, _ := ArrayVal([]Value{FloatVal(9.0), FloatVal(6.0)})
	dims2, _ := TupleVal([]Value{IntVal(2), IntVal(1), IntVal(1)})
	outsDiv := runScalaLay4Backends(t, planDiv, nil, [][]Value{{mask2, u2, w2, dims2}}, 1e-5, 1e-5)
	if outsDiv[0].Elems[0].AsF64() != 3.0 || outsDiv[0].Elems[1].AsF64() != 0.0 {
		t.Fatalf("shiftedDiv unexpected output: %s, want [3.0, 0.0]", outsDiv[0].String())
	}
	// Malformed dims `(3, 1, 1)` on length 2 with `mask = [0, 0]` must still trigger `FaultOOB`:
	maskOff, _ := ArrayVal([]Value{IntVal(0), IntVal(0)})
	badDims2, _ := TupleVal([]Value{IntVal(3), IntVal(1), IntVal(1)})
	assertScalaLayFault4Backends(t, planDiv, map[string]int{"N": 2}, []Value{maskOff, u2, w2, badDims2}, FaultOOB)

	// 2. `sparseStencilFold`: `ym, yp, zm, zp` are completely dead (only `center` + `xm, xp` inside `if`)!
	planFold, err := LowerLayKernel(c, c.KernelMap()["sparseStencilFold"])
	if err != nil {
		t.Fatalf("LowerLayKernel(sparseStencilFold): %v", err)
	}
	cFold, err := CompileLayPlan(planFold, TargetC, "lam_sparseStencilFold")
	if err != nil {
		t.Fatalf("CompileLayPlan(sparseStencilFold, C): %v", err)
	}
	mFold, err := CompileLayPlan(planFold, TargetMetal, "lam_sparseStencilFold")
	if err != nil {
		t.Fatalf("CompileLayPlan(sparseStencilFold, Metal): %v", err)
	}
	// Verify only 3 `u` loads exist in the map/reduction body (`center`, `xm`, `xp`), NOT 7 (`ym, yp, zm, zp` eliminated!):
	if cnt := strings.Count(cFold.Source, "in_u["); cnt != 3 {
		t.Fatalf("C99 sparseStencilFold: expected 3 `in_u[` loads (center + xm + xp; 4 unused taps eliminated), got %d:\n%s",
			cnt, cFold.Source)
	}
	if cnt := strings.Count(mFold.Source, "_ib0["); cnt != 3 {
		t.Fatalf("Metal sparseStencilFold: expected 3 `_ib0[` loads (center + xm + xp; 4 unused taps eliminated), got %d:\n%s",
			cnt, mFold.Source)
	}

	u8, _ := ArrayVal([]Value{
		FloatVal(0.1), FloatVal(0.9), FloatVal(0.2), FloatVal(0.8),
		FloatVal(0.0), FloatVal(0.7), FloatVal(0.3), FloatVal(0.6),
	})
	dims8, _ := TupleVal([]Value{IntVal(2), IntVal(2), IntVal(2)})
	runScalaLay4Backends(t, planFold, nil, [][]Value{{u8, dims8}}, 1e-5, 1e-5)
}

func TestChainedShift3DFixedArrayFieldAndGradParity(t *testing.T) {
	lamSrc := `
package chainedarr

case class ArrCell(tag, vec, unusedScalar)

def sparseArrAndDualStencil(tag, vec, uSt, vSt) =
  if (tag >= 2) (vec(1) * uSt.xp + vec(3) * vSt.ym) else vec(0)
`
	laySrc := `
package chainedarr

case class ArrCell(tag: I32, vec: Arr[F32, 4], unusedScalar: F32)

kernel def dualStencilAndArrField[N](
  cells: Buf[ArrCell, N],
  u: Buf[F32, N],
  v: Buf[F32, N],
  dims: (I32, I32, I32)
): Buf[F32, N] = {
  View.map(cells, u.stencil6(dims, Halo.Zero), v.stencil6(dims, Halo.Periodic)) { (cell, uSt, vSt) =>
    sparseArrAndDualStencil(cell.tag, cell.vec, uSt, vSt)
  }.toBuf
}

kernel def chainedZeroShift[N](
  mask: Buf[I32, N],
  u: Buf[F32, N],
  dims1: (I32, I32, I32),
  dims2: (I32, I32, I32)
): Buf[F32, N] = {
  val s1 = u.shift3d(dims1, (1, 0, 0), Halo.Zero)
  val s2 = s1.shift3d(dims2, (0, -1, 0), Halo.Zero)
  View.map(mask, s2) { (m, valShift) =>
    if (m > 0) valShift * 2.0f else -1.0f
  }.toBuf
}

@grad
kernel def gradSparseStencil[N](
  band: Buf[F64, N],
  u: Buf[F64, N],
  coeff: Buf[F64, N],
  dims: (I32, I32, I32)
): Buf[F64, N] = {
  View.map(band, u.stencil6(dims, Halo.Zero), coeff) { (b, st, c) =>
    if (b > 0.5) (st.xm + st.xp - 2.0 * st.c) * c else 0.0
  }.toBuf
}
`
	c := loadInlineScalaLayCorpus(t, "chainedarr", lamSrc, laySrc)

	// 1. Dual `stencil6` (`u` Halo.Zero + `v` Halo.Periodic) sharing `dims` + fixed-size `Arr[F32, 4]` field per-element sinking:
	planDual, err := LowerLayKernel(c, c.KernelMap()["dualStencilAndArrField"])
	if err != nil {
		t.Fatalf("LowerLayKernel(dualStencilAndArrField): %v", err)
	}
	cDual, err := CompileLayPlan(planDual, TargetC, "lam_dualStencilAndArrField")
	if err != nil {
		t.Fatalf("CompileLayPlan(dualStencilAndArrField, C): %v", err)
	}
	mDual, err := CompileLayPlan(planDual, TargetMetal, "lam_dualStencilAndArrField")
	if err != nil {
		t.Fatalf("CompileLayPlan(dualStencilAndArrField, Metal): %v", err)
	}
	for _, pair := range []struct {
		label string
		body  string
	}{
		{"C99", extractPerThreadBodyC99(t, cDual.Source)},
		{"Metal", extractPerThreadBodyMetal(t, mDual.Source)},
	} {
		beforeIf, insideThen, insideElse, _ := splitAtFirstIfBlock(t, pair.body)
		// `.el[1]` and `.el[3]` must ONLY be loaded inside `then`; `.el[0]` ONLY in `else`; `.el[2]` and `.f_unusedScalar` 0x!
		if strings.Contains(pair.body, ".el[2]") || strings.Contains(pair.body, ".f_unusedScalar") {
			t.Fatalf("%s: dead array element .el[2] or .f_unusedScalar appeared in body:\n%s", pair.label, pair.body)
		}
		if strings.Contains(beforeIf, ".el[") {
			t.Fatalf("%s: expected 0 `.el[` loads before `if`, got:\n%s", pair.label, beforeIf)
		}
		if strings.Count(insideThen, ".el[1]") != 1 || strings.Count(insideThen, ".el[3]") != 1 || strings.Contains(insideThen, ".el[0]") {
			t.Fatalf("%s: expected only .el[1] and .el[3] inside `then`, got:\n%s", pair.label, insideThen)
		}
		if strings.Count(insideElse, ".el[0]") != 1 || strings.Contains(insideElse, ".el[1]") || strings.Contains(insideElse, ".el[3]") {
			t.Fatalf("%s: expected only .el[0] inside `else`, got:\n%s", pair.label, insideElse)
		}
		// Both `u.stencil6` and `v.stencil6` share `dims` and `_gid`, so `(iz, iy)` + `euclid_mod_add`'s `%`?
		// Specifically, before `if` there must be 0 `%` ops!
		if strings.Contains(beforeIf, "%") {
			t.Fatalf("%s: expected 0 `%%` ops before `if`, got:\n%s", pair.label, beforeIf)
		}
	}

	cellSh := planDual.Inputs[0].ElemShape
	mkArrCell := func(tag int32, a0, a1, a2, a3 float32) Value {
		av, _ := ArrayVal([]Value{FloatVal(a0), FloatVal(a1), FloatVal(a2), FloatVal(a3)})
		sv, err := ShapeVal(cellSh, []Value{IntVal(tag), av, FloatVal(777.0)})
		if err != nil {
			t.Fatal(err)
		}
		return sv
	}
	cells8, _ := ArrayVal([]Value{
		mkArrCell(0, 1.0, 2.0, 3.0, 4.0),
		mkArrCell(2, 0.5, 1.5, 2.5, 3.5),
		mkArrCell(1, -1.0, 2.0, 3.0, 4.0),
		mkArrCell(3, 0.2, 1.2, 2.2, 3.2),
		mkArrCell(0, 2.0, 0.1, 0.2, 0.3),
		mkArrCell(4, 0.0, 2.5, 9.9, -0.5),
		mkArrCell(1, 3.0, 1.0, 1.0, 1.0),
		mkArrCell(2, 0.0, -1.5, 8.8, 2.0),
	})
	u8, _ := ArrayVal([]Value{
		FloatVal(1.0), FloatVal(2.0), FloatVal(3.0), FloatVal(4.0),
		FloatVal(5.0), FloatVal(6.0), FloatVal(7.0), FloatVal(8.0),
	})
	v8, _ := ArrayVal([]Value{
		FloatVal(0.5), FloatVal(-0.5), FloatVal(1.5), FloatVal(-1.5),
		FloatVal(2.5), FloatVal(-2.5), FloatVal(3.5), FloatVal(-3.5),
	})
	dims8, _ := TupleVal([]Value{IntVal(2), IntVal(2), IntVal(2)})
	runScalaLay4Backends(t, planDual, nil, [][]Value{{cells8, u8, v8, dims8}}, 1e-5, 1e-5)

	// 2. Chained `Halo.Zero` `shift3d`: inner `dims1` OOB must STILL fault even when `dims2` is valid and `mask` is all 0!
	planChain, err := LowerLayKernel(c, c.KernelMap()["chainedZeroShift"])
	if err != nil {
		t.Fatalf("LowerLayKernel(chainedZeroShift): %v", err)
	}
	mask8, _ := ArrayVal([]Value{
		IntVal(1), IntVal(0), IntVal(1), IntVal(1),
		IntVal(0), IntVal(1), IntVal(0), IntVal(1),
	})
	runScalaLay4Backends(t, planChain, nil, [][]Value{{mask8, u8, dims8, dims8}}, 1e-5, 1e-5)

	maskZero8, _ := ArrayVal([]Value{
		IntVal(0), IntVal(0), IntVal(0), IntVal(0),
		IntVal(0), IntVal(0), IntVal(0), IntVal(0),
	})
	badDims8, _ := TupleVal([]Value{IntVal(4), IntVal(2), IntVal(2)})
	assertScalaLayFault4Backends(t, planChain, map[string]int{"N": 8}, []Value{maskZero8, u8, badDims8, dims8}, FaultOOB)
	assertScalaLayFault4Backends(t, planChain, map[string]int{"N": 8}, []Value{maskZero8, u8, dims8, badDims8}, FaultOOB)

	// 3. `@grad` VJP numerical & central-FD verification on sparse `stencil6` `View.map`:
	planGradFwd, err := LowerLayKernel(c, c.KernelMap()["gradSparseStencil"])
	if err != nil {
		t.Fatalf("LowerLayKernel(gradSparseStencil): %v", err)
	}
	planGradVJP, err := LowerLayKernel(c, c.KernelMap()["gradSparseStencil.vjp"])
	if err != nil {
		t.Fatalf("LowerLayKernel(gradSparseStencil.vjp): %v", err)
	}
	band64, _ := ArrayVal([]Value{
		Float64Val(0.0), Float64Val(1.0), Float64Val(0.0), Float64Val(1.0),
		Float64Val(1.0), Float64Val(0.0), Float64Val(0.0), Float64Val(1.0),
	})
	u64, _ := ArrayVal([]Value{
		Float64Val(0.3), Float64Val(-0.4), Float64Val(0.8), Float64Val(0.1),
		Float64Val(-0.7), Float64Val(0.5), Float64Val(0.2), Float64Val(-0.6),
	})
	c64, _ := ArrayVal([]Value{
		Float64Val(1.2), Float64Val(0.7), Float64Val(0.5), Float64Val(1.5),
		Float64Val(0.9), Float64Val(1.1), Float64Val(0.4), Float64Val(1.3),
	})
	dOut64, _ := ArrayVal([]Value{
		Float64Val(0.5), Float64Val(-0.25), Float64Val(1.0), Float64Val(0.75),
		Float64Val(-0.5), Float64Val(0.2), Float64Val(-0.8), Float64Val(0.6),
	})
	runScalaLay4Backends(t, planGradFwd, nil, [][]Value{{band64, u64, c64, dims8}}, 1e-12, 1e-12)
	runScalaLay4Backends(t, planGradVJP, nil, [][]Value{{band64, u64, c64, dims8, dOut64}}, 1e-12, 1e-12)
}

func TestPR66ReviewRegressions(t *testing.T) {
	lamSrc := `
package pr66reg

case class NamedPair(first, second)

def namedModPick(flag, b, a) = if (flag > 0) a else b

def clampVal(x, lo, hi) = select(x > lo, select(x < hi, x, hi), lo)
def clampIdx(i, lo, hi) = select(i > lo, select(i < hi, i, hi), lo)

def outOfOrderCtorAndMod(flag, uVal, vVal) = {
  val np = NamedPair(second = vVal, first = uVal)
  namedModPick(a = np.first, flag = flag, b = np.second)
}

def solvesWithBranchAndFollowupIf(x0, target, extra, flag) = {
  val root = x0.solves(1.0e-3) { s =>
    if (s > 0.0) (s - target) else (s - target)
  }
  if (flag > 0) (root + extra) else root
}
`
	laySrc := `
package pr66reg

case class ArrBox(tag: I32, vec: Arr[F32, 4])

// 1. Direct identity pass-through, .toF64/.toF32 casts, clamp(lo, hi) 2-arg primitive, structural ==,
//    and mapped Halo.Zero on array-bearing struct:
kernel def castsIdentityClampAndStructEq[N](
  mask: Buf[I32, N],
  u: Buf[F32, N],
  hiBuf: Buf[F32, N],
  tags: Buf[I32, N],
): (Buf[F32, N], Buf[F64, N], Buf[F32, N]) = {
  val idOut = u.view.map { x => x }.toBuf
  val sameArm = View.map(mask, u) { (m, x) => if (m > 0) x else x }.toBuf
  val cast64 = View.map(sameArm, tags) { (x, tg) => x.toF64 + tg.toF32.toF64 }.toBuf
  val clamped = View.map(idOut, hiBuf, mask) { (x, hi, m) =>
    val eqOk = (m, x) == (m, hi)
    val c = clampVal(x, -1.0f, hi)
    if (eqOk) c else (c + 0.5f)
  }.toBuf
  (idOut, cast64, clamped)
}

// 2. checkpoint/restore retry in foldLeft/scan (non-faulting init 0.0f, step faults via division + reads lazy view leaf),
//    plus KindArray branch merge (if (cond) box.vec else other) followed by post-branch use of lazy view leaf:
kernel def reduceRetryAndArrayBranchScope[N](
  boxes: Buf[ArrBox, N],
  u: Buf[F32, N],
  denoms: Buf[F32, N],
  dims: (I32, I32, I32),
): Buf[F32, N] = {
  val shBoxes = boxes.shift3d(dims, (1, 0, 0), Halo.Zero)
  View.map(boxes, shBoxes, u, denoms) { (b, sb, x, d) =>
    val chosenArr = if (b.tag > 0) sb.vec else b.vec
    // Post-branch read of x and sb.vec(1) ensures no inner-arm scope leak!
    val red = Arr(1.0f, 2.0f).foldLeft(0.0f) { (acc, w) =>
      acc + (x * w) / d
    }
    chosenArr(0) + sb.vec(1) + red + x
  }.toBuf
}

// 3. Dynamic array indexing (vec(dynIdx)) and rotate / slice must NOT emit dead pre-forced .el[0..3] loads:
kernel def dynIndexRotateSliceNoDeadLoads[N](
  boxes: Buf[ArrBox, N],
  idxBuf: Buf[I32, N],
  dims: (I32, I32, I32),
): Buf[F32, N] = {
  val shBoxes = boxes.shift3d(dims, (1, 0, 0), Halo.Zero)
  View.map(boxes, shBoxes, idxBuf) { (b, sb, dynI) =>
    val k = clampIdx(dynI, 0, 3)
    val dynRead = b.vec(k) + sb.vec(k)
    val rotConst = b.vec.rotate(1)(2)
    val slConst = b.vec.slice(1, 1)(1)
    dynRead + rotConst + slConst
  }.toBuf
}

// 4. OpSolves with inner OpIf followed by outer OpIf + named-arg ReorderNamedArgs in SendShapeCtor & SendModuleMethod:
kernel def solvesAndNamedArgsLCA[N](
  flags: Buf[I32, N],
  x0s: Buf[F32, N],
  targets: Buf[F32, N],
  extras: Buf[F32, N],
  altBuf: Buf[F32, N],
): Buf[F32, N] = {
  View.map(flags, x0s, targets, extras, altBuf) { (fl, x0, tgt, ex, alt) =>
    val s = solvesWithBranchAndFollowupIf(x0, tgt, ex, fl)
    val n = outOfOrderCtorAndMod(fl, ex, alt)
    s + n
  }.toBuf
}
`
	c := loadInlineScalaLayCorpus(t, "pr66reg", lamSrc, laySrc)

	// 1. Verify castsIdentityClampAndStructEq across all 4 backends:
	plan1, err := LowerLayKernel(c, c.KernelMap()["castsIdentityClampAndStructEq"])
	if err != nil {
		t.Fatalf("LowerLayKernel(castsIdentityClampAndStructEq): %v", err)
	}
	mask4, _ := ArrayVal([]Value{IntVal(1), IntVal(0), IntVal(1), IntVal(0)})
	u4, _ := ArrayVal([]Value{FloatVal(3.0), FloatVal(-2.0), FloatVal(1.5), FloatVal(4.0)})
	hi4, _ := ArrayVal([]Value{FloatVal(2.0), FloatVal(1.0), FloatVal(1.5), FloatVal(2.5)})
	tags4, _ := ArrayVal([]Value{IntVal(2), IntVal(-1), IntVal(0), IntVal(3)})
	runScalaLay4Backends(t, plan1, nil, [][]Value{{mask4, u4, hi4, tags4}}, 1e-5, 1e-5)

	// 2. Verify reduceRetryAndArrayBranchScope compiles cleanly on C99 & Metal and runs across all 4 backends:
	plan2, err := LowerLayKernel(c, c.KernelMap()["reduceRetryAndArrayBranchScope"])
	if err != nil {
		t.Fatalf("LowerLayKernel(reduceRetryAndArrayBranchScope): %v", err)
	}
	boxSh := plan2.Inputs[0].ElemShape
	mkBox := func(tag int32, a0, a1, a2, a3 float32) Value {
		av, _ := ArrayVal([]Value{FloatVal(a0), FloatVal(a1), FloatVal(a2), FloatVal(a3)})
		sv, err := ShapeVal(boxSh, []Value{IntVal(tag), av})
		if err != nil {
			t.Fatal(err)
		}
		return sv
	}
	boxes4, _ := ArrayVal([]Value{
		mkBox(1, 1.0, 2.0, 3.0, 4.0),
		mkBox(0, 5.0, 6.0, 7.0, 8.0),
		mkBox(1, 0.5, 1.5, 2.5, 3.5),
		mkBox(0, -1.0, -2.0, -3.0, -4.0),
	})
	den4, _ := ArrayVal([]Value{FloatVal(2.0), FloatVal(4.0), FloatVal(1.0), FloatVal(2.0)})
	dims4, _ := TupleVal([]Value{IntVal(2), IntVal(2), IntVal(1)})
	runScalaLay4Backends(t, plan2, nil, [][]Value{{boxes4, u4, den4, dims4}}, 1e-5, 1e-5)

	// 3. Verify dynIndexRotateSliceNoDeadLoads emits ZERO `.el[0]` or `.el[1]` constant loads (only `.el[3]` for rotate(1)(2)
	//    and `.el[2]` for slice(1,1)(1), plus dynamic `.el[...]`):
	plan3, err := LowerLayKernel(c, c.KernelMap()["dynIndexRotateSliceNoDeadLoads"])
	if err != nil {
		t.Fatalf("LowerLayKernel(dynIndexRotateSliceNoDeadLoads): %v", err)
	}
	c3, err := CompileLayPlan(plan3, TargetC, "lam_dynIdx")
	if err != nil {
		t.Fatalf("CompileLayPlan(dynIndexRotateSliceNoDeadLoads, C): %v", err)
	}
	body3 := extractPerThreadBodyC99(t, c3.Source)
	if strings.Contains(body3, ".el[0]") || strings.Contains(body3, ".el[1]") {
		t.Fatalf("expected 0 dead pre-forced .el[0] / .el[1] loads on dynamic indexing + rotate/slice, got:\n%s", body3)
	}
	idx4, _ := ArrayVal([]Value{IntVal(0), IntVal(1), IntVal(2), IntVal(3)})
	runScalaLay4Backends(t, plan3, nil, [][]Value{{boxes4, idx4, dims4}}, 1e-5, 1e-5)

	// 4. Verify solvesAndNamedArgsLCA sinks `extras` & `altBuf` into their exact branches without LCA desync:
	plan4, err := LowerLayKernel(c, c.KernelMap()["solvesAndNamedArgsLCA"])
	if err != nil {
		t.Fatalf("LowerLayKernel(solvesAndNamedArgsLCA): %v", err)
	}
	c4, err := CompileLayPlan(plan4, TargetC, "lam_solvesLCA")
	if err != nil {
		t.Fatalf("CompileLayPlan(solvesAndNamedArgsLCA, C): %v", err)
	}
	m4, err := CompileLayPlan(plan4, TargetMetal, "lam_solvesLCA")
	if err != nil {
		t.Fatalf("CompileLayPlan(solvesAndNamedArgsLCA, Metal): %v", err)
	}
	if strings.Contains(m4.Source, " = ;") {
		t.Fatalf("unexpected empty unforced Expr in Metal output:\n%s", m4.Source)
	}
	_ = c4
	x0s4, _ := ArrayVal([]Value{FloatVal(2.0), FloatVal(3.0), FloatVal(1.5), FloatVal(4.0)})
	tgts4, _ := ArrayVal([]Value{FloatVal(2.0), FloatVal(3.0), FloatVal(1.5), FloatVal(4.0)})
	ex4, _ := ArrayVal([]Value{FloatVal(10.0), FloatVal(20.0), FloatVal(30.0), FloatVal(40.0)})
	alt4, _ := ArrayVal([]Value{FloatVal(-5.0), FloatVal(-6.0), FloatVal(-7.0), FloatVal(-8.0)})
	outs4 := runScalaLay4Backends(t, plan4, nil, [][]Value{{mask4, x0s4, tgts4, ex4, alt4}}, 1e-5, 1e-5)
	// Thread 0 (`flag = 1`): `solves = 2 + 10 = 12`, `namedModPick = first = ex = 10` -> `22.0`!
	// Thread 1 (`flag = 0`): `solves = 3`, `namedModPick = second = alt = -6` -> `-3.0`!
	if math.Abs(outs4[0].Elems[0].AsF64()-22.0) > 1e-4 || math.Abs(outs4[0].Elems[1].AsF64()-(-3.0)) > 1e-4 {
		t.Fatalf("unexpected solvesAndNamedArgsLCA output (check named-arg reordering!): %s", outs4[0].String())
	}
}
