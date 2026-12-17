package lam

import (
	"fmt"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// emitMetalFaultCommit must report exactly the bits that one commit of all faults at the end would. Builds random fault
// graphs, runs both forms as C over every combination of their inputs, and compares.
func TestMetalFaultCommitReportsSameBits(t *testing.T) {
	if !HasCCompiler() {
		t.Skip("no C compiler")
	}
	const graphs, inputs = 300, 8
	rng := rand.New(rand.NewSource(1))
	var src strings.Builder
	src.WriteString(`#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
typedef uint32_t uint;
#define atomic_fetch_or_explicit(p, v, o) (*(p) |= (v))
`)
	batched, nested := false, false
	for g := 0; g < graphs; g++ {
		c := newCompiler(nil, TargetMetal)
		var conds, faults []string
		for i := 0; i < inputs; i++ {
			conds = append(conds, c.letScalar(KindBool, fmt.Sprintf("((gid >> %d) & 1) != 0", i)).Expr)
		}
		pick := func(xs []string) string { return xs[rng.Intn(len(xs))] }
		size := 5 + rng.Intn(400)
		for i := 0; i < size; i++ {
			switch k := rng.Intn(12); {
			case k < 4 || len(faults) < 3:
				// Equal expressions recur, and bits are shared between different conditions.
				faults = append(faults, c.letFault(fmt.Sprintf("(%s ? %du : 0u)", pick(conds), 1<<rng.Intn(16))))
			case k < 7:
				faults = append(faults, c.orFaultExprs(pick(faults), pick(faults), pick(faults)))
			case k < 10:
				a, b := pick(faults), pick(faults)
				if rng.Intn(3) == 0 {
					b = ""
				}
				faults = append(faults, c.muxFaultExpr(pick(conds), a, b))
			case k == 10:
				conds = append(conds, c.letScalar(KindBool, fmt.Sprintf("%s && !%s", pick(conds), pick(conds))).Expr)
			default:
				// A fault gathered in a loop, as in folds, reads a variable that changes between definitions.
				acc := c.fresh("wf")
				c.emit("uint %s = 0u;", acc)
				before := c.letFault("(" + acc + ")")
				c.emit("for (int i_%s = 0; i_%s < 3; i_%s++) {", acc, acc, acc)
				c.indent++
				c.emit("%s |= (i_%s == 1 ? %s : 0u);", acc, acc, pick(faults))
				c.indent--
				c.emit("}")
				faults = append(faults, before, c.letFault("("+acc+")"), acc)
				nested = true
			}
		}
		var roots []string
		for i := 0; i < 1+rng.Intn(60); i++ {
			roots = append(roots, pick(faults), faults[len(faults)-1-rng.Intn(3)])
		}
		fmt.Fprintf(&src, "static uint want_%d(int gid) {\n%s\n    return %s;\n}\n", g, strings.Join(c.lines, "\n"), strings.Join(roots, " | "))
		c.emitThreadFaultCommit(roots)
		body := strings.Join(c.lines, "\n")
		batched = batched || strings.Count(body, "atomic_fetch_or_explicit") > 1
		fmt.Fprintf(&src, "static uint got_%d(int gid) {\n    uint word = 0u, *fault_bits = &word;\n%s\n    return word;\n}\n", g, body)
	}
	if !batched || !nested {
		t.Fatalf("graphs too simple: batched=%v nested=%v", batched, nested)
	}
	src.WriteString("int main(void) {\n")
	for g := 0; g < graphs; g++ {
		fmt.Fprintf(&src, "    for (int i = 0; i < %d; i++) if (want_%d(i) != got_%d(i)) { printf(\"graph %d input %%d: want %%x, got %%x\\n\", i, want_%d(i), got_%d(i)); return 1; }\n", 1<<inputs, g, g, g, g, g)
	}
	src.WriteString("    return 0;\n}\n")

	dir := t.TempDir()
	file, bin := filepath.Join(dir, "faults.c"), filepath.Join(dir, "faults")
	if err := os.WriteFile(file, []byte(src.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd, err := cCompileCommand(bin, file, false)
	if err != nil {
		t.Fatal(err)
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("compile: %v\n%.2000s", err, out)
	}
	if out, err := exec.Command(bin).CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
}

// Repeated pure expressions are shared, but reads of mutable state are not.
func TestMetalFaultCommitSharesOnlyPureExpressions(t *testing.T) {
	c := newCompiler(nil, TargetMetal)
	a := c.letScalar(KindFloat, "in_buf[gid]").Expr
	b := c.letScalar(KindFloat, "in_buf[gid]").Expr
	x := c.letScalar(KindFloat, "scratch[0]").Expr
	c.emit("scratch[0] = %s + %s;", a, b)
	y := c.letScalar(KindFloat, "scratch[0]").Expr
	c.emit("out_buf[gid] = %s + %s;", x, y)
	c.emitThreadFaultCommit(nil, "in_buf")
	body := strings.Join(c.lines, "\n")
	if strings.Count(body, "in_buf[gid]") != 1 || !strings.Contains(body, fmt.Sprintf("scratch[0] = %s + %s;", a, a)) {
		t.Errorf("input read not shared:\n%s", body)
	}
	if strings.Count(body, "= scratch[0];") != 2 {
		t.Errorf("scratch reads must stay separate:\n%s", body)
	}
}

// Faults behind a guard are reported only where the guard selects them, on every backend.
func TestMetalGuardedFaultsInLargeStage(t *testing.T) {
	InitLamPrimitives()
	var sb strings.Builder
	sb.WriteString("package flush\n\nkernel def big[N](xs: Buf[F32, N], y: F32): Buf[F32, N] =\n  xs.view.map { x =>\n")
	sum := "0.0"
	for i := 0; i < 30; i++ {
		fmt.Fprintf(&sb, "    val a%d = if (x > %d.0) (x - %d.0).sqrt else x * y\n", i, i, i)
		fmt.Fprintf(&sb, "    val b%d = select(a%d > 1.0, 1.0 / a%d, 1.0)\n", i, i, i)
		sum = fmt.Sprintf("%s + b%d", sum, i)
	}
	sb.WriteString("    val r = " + sum + "\n    select(x == 7.0, r / (x - y), r)\n  }.toBuf\n")
	c, err := ast.ParseScalaLay(sb.String())
	if err != nil {
		t.Fatal(err)
	}
	// The VM computes the expected values; a wrong or missing Metal fault then fails the comparison.
	plan, err := LowerLayKernel(c, c.KernelMap()["big"])
	if err != nil {
		t.Fatal(err)
	}
	xs, err := ArrayVal([]Value{FloatVal(-1), FloatVal(0.5), FloatVal(7), FloatVal(40)})
	if err != nil {
		t.Fatal(err)
	}
	out, err := EvalLayKernel(plan, []Value{xs, FloatVal(2)})
	if err != nil {
		t.Fatalf("no element divides by zero: %v", err)
	}
	want := make([]any, len(out.Elems))
	for i, v := range out.Elems {
		want[i] = float64(v.F32)
	}
	tests := []LamTestCase{
		{In: []any{[]any{-1.0, 0.5, 7.0, 40.0}, 2.0}, Out: want},
		{In: []any{[]any{-1.0, 7.0}, 7.0}, Fault: "FAULT_DIV_ZERO"},
	}
	if _, err := VerifyLamCorpus(c, []LamProblem{{ID: "big", Tests: tests}}, true, activeLayTestBackend()); err != nil {
		t.Fatal(err)
	}
}
