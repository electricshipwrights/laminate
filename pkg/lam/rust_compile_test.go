package lam

import (
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestRustBundleCompileAndPureC99Parity(t *testing.T) {
	InitLamPrimitives()
	src := `
package test.rust_m1

case class Pt2(x: F32, y: F32)

kernel def shift_pts[N](pts: Buf[Pt2, N], off: Pt2): Buf[Pt2, N] = {
  pts.view.map { p => Pt2(p.x + off.x, p.y + off.y) }.toBuf
}

@grad
kernel def weighted_quad[N](xs: Buf[F64, N], scale: F64, tag: I32): F64 = {
  val s = if (tag > 0) { scale } else { 2.0 * scale }
  xs.view.map { x => x * x * s }.sum
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	outDir := t.TempDir()
	rb, err := WriteRustBundle([]*ast.Corpus{c}, CompileRustOptions{
		BundleName:       "rust_m1",
		ModuleStructName: "RustM1Kernels",
	}, outDir)
	if err != nil {
		t.Fatalf("WriteRustBundle: %v", err)
	}
	if !strings.Contains(rb.RustSource, "pub struct RustM1Kernels") {
		t.Fatalf("bindings.rs missing RustM1Kernels")
	}
	if !strings.Contains(rb.RustSource, "pub fn weighted_quad_vjp") {
		t.Fatalf("bindings.rs missing weighted_quad_vjp")
	}
	// Verify tag: I32 ZeroCot is omitted from WeightedQuadGrad
	if strings.Contains(rb.RustSource, "pub d_tag:") {
		t.Fatalf("expected ZeroCot d_tag to be omitted from WeightedQuadGrad:\n%s", rb.RustSource)
	}

	// Compile pure ISO C99 mode (simulating Linux non-Apple build by undefining __APPLE__ or compiling without bundle_metal.m!)
	// Build a tiny C99 test binary that exercises `call_c` (with F32 struct value + buffer!) AND `call_c_fwd` + `call_c_bwd`!
	harnessC := filepath.Join(outDir, "harness.c")
	harnessBin := filepath.Join(outDir, "harness")
	cSrc := `
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lam_rust_abi.h"

extern const LamRustBundleDesc* lam_rust_bundle_rust_m1(void);

typedef struct { float x; float y; } Pt2;

int main(void) {
    const LamRustBundleDesc* d = lam_rust_bundle_rust_m1();
    if (!d || d->abi_version != LAM_RUST_ABI_VERSION) return 1;

    // 1. Test F32 struct value + buffer in unified 4-byte float layout on C99 backend
    Pt2 in_pts[3] = { {1.0f, 2.0f}, {3.0f, 4.0f}, {-1.0f, 0.5f} };
    Pt2 out_pts[3] = {0};
    Pt2 off = { 0.5f, -1.25f };
    int32_t dims[1] = { 3 };
    const void* ib[1] = { in_pts };
    const void* iv[1] = { &off };
    void* ob[1] = { out_pts };
    uint32_t flt = 0;
    if (d->call_c(0, dims, ib, iv, ob, NULL, &flt) != 0 || flt != 0) return 2;
    if (fabsf(out_pts[0].x - 1.5f) > 1e-6f || fabsf(out_pts[0].y - 0.75f) > 1e-6f) return 3;
    if (fabsf(out_pts[1].x - 3.5f) > 1e-6f || fabsf(out_pts[1].y - 2.75f) > 1e-6f) return 4;

    // 2. Test @grad split-tape call_c_fwd + call_c_bwd on C99 backend
    double xs[3] = { 2.0, -3.0, 4.0 }; // sum(x^2) = 4 + 9 + 16 = 29
    double scale = 1.5;
    int32_t tag = 1; // s = 1.5 => primal = 43.5
    const void* gib[1] = { xs };
    const void* giv[2] = { &scale, &tag };
    double primal = 0.0;
    void* gov[1] = { &primal };
    void* tape = NULL;
    if (d->call_c_fwd(1, dims, gib, giv, NULL, gov, &tape, &flt) != 0 || flt != 0 || !tape) return 5;
    if (fabs(primal - 43.5) > 1e-12) { fprintf(stderr, "primal=%g\n", primal); return 6; }

    double d_out = 2.0;
    const void* cv[1] = { &d_out };
    double d_xs[3] = {0};
    double d_scale = 0.0;
    uint8_t d_tag_dummy = 0;
    void* grb[1] = { d_xs };
    void* grv[2] = { &d_scale, &d_tag_dummy };
    if (d->call_c_bwd(1, tape, NULL, cv, grb, grv, &flt) != 0 || flt != 0) return 7;
    d->destroy_c_tape(1, tape);

    // d(d_out * scale * sum(x^2))/dx_i = 2 * d_out * scale * x_i = 6 * x_i => [12, -18, 24]
    // d/d(scale) = d_out * sum(x^2) = 58
    if (fabs(d_xs[0] - 12.0) > 1e-11 || fabs(d_xs[1] + 18.0) > 1e-11 || fabs(d_xs[2] - 24.0) > 1e-11) return 8;
    if (fabs(d_scale - 58.0) > 1e-11) return 9;
    return 0;
}
`
	if err := os.WriteFile(harnessC, []byte(cSrc), 0o644); err != nil {
		t.Fatalf("write harness.c: %v", err)
	}
	// Strip `#ifdef __APPLE__` in a pure-C test compile by passing `-U__APPLE__` to verify Linux C99 portability!
	args := []string{"-std=c99", "-O2", "-ffp-contract=off", "-U__APPLE__", "-I", outDir, harnessC, filepath.Join(outDir, "bundle_registry.c")}
	var cNames []string
	for name := range rb.CFiles {
		cNames = append(cNames, filepath.Join(outDir, name))
	}
	sort.Strings(cNames)
	args = append(args, cNames...)
	args = append(args, "-lm", "-lpthread", "-o", harnessBin)
	cmd := exec.Command("clang", args...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("pure C99 compile (-U__APPLE__) failed: %v\n%s", err, string(out))
	}
	if out, err := exec.Command(harnessBin).CombinedOutput(); err != nil {
		t.Fatalf("pure C99 harness failed: %v\n%s", err, string(out))
	}
	_ = math.Abs(0)
}

func TestRustBundleKrylovManifestPSOs(t *testing.T) {
	InitLamPrimitives()
	src := `
package test.krylov_psos

kernel def solve_pcg_a[N](diag: Buf[F64, N], rhs: Buf[F64, N], x0: Buf[F64, N]): Buf[F64, N] = {
  Solver.pcg(rhs, x0, 1.0e-9d, 32)(
    operator = { v => View.map(diag, v) { (d, vi) => d * vi }.toBuf },
    precond = { r => View.map(diag, r) { (d, ri) => ri / d }.toBuf },
  )
}

kernel def solve_pcg_b[N](diag: Buf[F64, N], rhs: Buf[F64, N], x0: Buf[F64, N]): Buf[F64, N] = {
  Solver.pcg(rhs, x0, 1.0e-9d, 32)(
    operator = { v => View.map(diag, v) { (d, vi) => (d + 1.0d) * vi }.toBuf },
    precond = { r => View.map(diag, r) { (d, ri) => ri / (d + 1.0d) }.toBuf },
  )
}

kernel def solve_bicg[N](diag: Buf[F64, N], rhs: Buf[F64, N], x0: Buf[F64, N]): Buf[F64, N] = {
  Solver.bicgstab(rhs, x0, 1.0e-9d, 32)(
    operator = { v => View.map(diag, v) { (d, vi) => d * vi }.toBuf },
    precond = { r => View.map(diag, r) { (d, ri) => ri / d }.toBuf },
  )
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay: %v", err)
	}
	rb, err := CompileRustBundle([]*ast.Corpus{c}, CompileRustOptions{
		BundleName: "krylov_psos",
	})
	if err != nil {
		t.Fatalf("CompileRustBundle: %v", err)
	}
	var mf webManifest
	if err := json.Unmarshal([]byte(rb.ManifestJSON), &mf); err != nil {
		t.Fatalf("unmarshal manifest: %v", err)
	}
	wantPcg := []string{
		metalKrylovScaleScanName,
		metalKrylovScaleP2Name,
		metalKrylovInitName,
		metalKrylovReduceP2Name,
		metalKrylovFinalizeName,
		metalKrylovPcgR0Name,
		metalKrylovPcgZName,
		metalKrylovPcgPapName,
		metalKrylovPcgXRName,
		metalKrylovPcgPName,
	}
	for _, kname := range []string{"test.krylov_psos.solve_pcg_a", "test.krylov_psos.solve_pcg_b"} {
		km, ok := mf.Kernels[kname]
		if !ok {
			t.Fatalf("missing kernel %s", kname)
		}
		psoSet := map[string]bool{}
		for _, p := range km.PSONames {
			psoSet[p] = true
		}
		for _, req := range wantPcg {
			if !psoSet[req] {
				t.Fatalf("%s missing Krylov PSO %q in psoNames=%v", kname, req, km.PSONames)
			}
		}
	}
	bicgKm, ok := mf.Kernels["test.krylov_psos.solve_bicg"]
	if !ok {
		t.Fatalf("missing solve_bicg")
	}
	bicgSet := map[string]bool{}
	for _, p := range bicgKm.PSONames {
		bicgSet[p] = true
	}
	for _, req := range []string{
		metalKrylovBicgR0Name,
		metalKrylovBicgCopyName,
		metalKrylovBicgRhvName,
		metalKrylovBicgSName,
		metalKrylovBicgXEarlyName,
		metalKrylovBicgTName,
		metalKrylovBicgXRName,
		metalKrylovBicgPName,
	} {
		if !bicgSet[req] {
			t.Fatalf("solve_bicg missing BiCGSTAB PSO %q in psoNames=%v", req, bicgKm.PSONames)
		}
	}

	// Verify that on macOS, compiling the generated bundle_registry.c + bundle_metal.m + lam-rt metal_host.m
	// successfully compiles every per-stage Krylov Metal chunk (including lam_krylov_scale_p2, pcg_*, bicg_*)!
	if _, err := exec.LookPath("xcrun"); err == nil {
		outDir := t.TempDir()
		if _, err := WriteRustBundle([]*ast.Corpus{c}, CompileRustOptions{
			BundleName: "krylov_psos",
		}, outDir); err != nil {
			t.Fatalf("WriteRustBundle: %v", err)
		}
		harnessObjC := filepath.Join(outDir, "metal_chunk_check.m")
		harnessBin := filepath.Join(outDir, "metal_chunk_check")
		mSrc := `
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include "lam_rust_abi.h"

extern const LamRustBundleDesc* lam_rust_bundle_krylov_psos(void);

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 0;
        const LamRustBundleDesc* d = lam_rust_bundle_krylov_psos();
        NSString* pre = [NSString stringWithUTF8String:d->metal_preamble];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        for (uint32_t ci = 0; ci < d->metal_chunk_count; ci++) {
            NSString* ch = [NSString stringWithUTF8String:d->metal_chunks[ci]];
            NSString* src = [pre stringByAppendingString:ch];
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                fprintf(stderr, "chunk %u failed: %s\n", ci, [[err localizedDescription] UTF8String]);
                return 2;
            }
        }
        return 0;
    }
}
`
		if err := os.WriteFile(harnessObjC, []byte(mSrc), 0o644); err != nil {
			t.Fatalf("write metal_chunk_check.m: %v", err)
		}
		var args []string
		args = append(args, "-fobjc-arc", "-O1", "-I", outDir,
			harnessObjC,
			filepath.Join(outDir, "bundle_registry.c"),
			filepath.Join(outDir, "bundle_metal.m"),
		)
		for name := range rb.CFiles {
			args = append(args, filepath.Join(outDir, name))
		}
		args = append(args, "-framework", "Foundation", "-framework", "Metal", "-lm", "-o", harnessBin)
		if out, err := exec.Command("clang", args...).CombinedOutput(); err != nil {
			t.Fatalf("clang metal_chunk_check failed: %v\n%s", err, string(out))
		}
		if out, err := exec.Command(harnessBin).CombinedOutput(); err != nil {
			t.Fatalf("metal_chunk_check failed: %v\n%s", err, string(out))
		}
	}
}
