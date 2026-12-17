package lam

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// The Metal `euclid_mod_add` avoids 64-bit arithmetic for speed. It must still equal the exact (a + b) mod m for every
// int32 input, including sums that overflow.
func TestMetalPeriodicWrapMatchesExactRemainder(t *testing.T) {
	if !HasCCompiler() {
		t.Skip("no C compiler")
	}
	start := strings.Index(metalRuntimeHelpers, "inline int euclid_mod_add(")
	if start < 0 {
		t.Fatal("euclid_mod_add not found in metalRuntimeHelpers")
	}
	end := strings.Index(metalRuntimeHelpers[start:], "\n}\n")
	fn := metalRuntimeHelpers[start : start+end+3]
	if strings.Contains(fn, "long") {
		t.Error("euclid_mod_add uses 64-bit arithmetic, which is slow on Apple GPUs")
	}
	dir := t.TempDir()
	src, bin := filepath.Join(dir, "wrap.c"), filepath.Join(dir, "wrap")
	prog := `#include <stdint.h>
#include <stdio.h>
static ` + fn + `
static int check(int a, int b, int m) {
    int64_t want = 0;
    if (m > 0) { want = ((int64_t)a + b) % m; if (want < 0) want += m; }
    int got = euclid_mod_add(a, b, m);
    if (got != want) { printf("(%d + %d) mod %d = %d, want %lld\n", a, b, m, got, (long long)want); return 1; }
    return 0;
}
int main(void) {
    const int e[] = {INT32_MIN, INT32_MIN + 1, -65536, -7, -2, -1, 0, 1, 2, 3, 7, 64, 65536, 1 << 30, INT32_MAX - 1, INT32_MAX};
    const int n = sizeof e / sizeof *e;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) for (int k = 0; k < n; k++)
        if (check(e[i], e[j], e[k])) return 1;
    for (int a = -20; a <= 20; a++) for (int b = -20; b <= 20; b++) for (int m = -1; m <= 12; m++)
        if (check(a, b, m)) return 1;
    uint32_t s = 1;
    for (int i = 0; i < 1000000; i++) {
        int v[3];
        for (int k = 0; k < 3; k++) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; v[k] = (int32_t)s; }
        if (check(v[0], v[1], v[2])) return 1;
    }
    return 0;
}
`
	if err := os.WriteFile(src, []byte(prog), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd, err := cCompileCommand(bin, src, false)
	if err != nil {
		t.Fatal(err)
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("compile: %v\n%s", err, out)
	}
	if out, err := exec.Command(bin).CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
}
