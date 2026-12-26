package lam

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

func TestWebBundleCompileAndNativeHarness(t *testing.T) {
	src := `
package test.web_m1

case class RGB(r: F32, g: F32, b: F32)
case class RenderCfg(width: I32, height: I32, jitterX: F32, jitterY: F32, outputLinear: Bool, gain: F32)

@render(
  width = cfg.width,
  height = cfg.height,
  format = RGB32F,
  jitter = (cfg.jitterX, cfg.jitterY),
  outputLinear = cfg.outputLinear,
  toneMap = AcesNarkowicz(exposure = 1.12),
)
kernel def scale_rgb[N](src: Buf[RGB, N], cfg: RenderCfg): Buf[RGB, N] = {
  src.view.map { p =>
    RGB(p.r * cfg.gain + cfg.jitterX, p.g * cfg.gain + cfg.jitterY, p.b * cfg.gain)
  }.toBuf
}

kernel def weighted_f64[N](xs: Buf[F64, N], w: F64): (Buf[F64, N], F64) = {
  val scaled = xs.view.map { x => x * w + 1.0 }.toBuf
  val total = scaled.view.sum
  (scaled, total)
}

@grad
kernel def quad_energy[N](xs: Buf[F64, N], scale: F64): F64 = {
  xs.view.map { x => x * x * scale }.sum
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay failed: %v", err)
	}
	outDir := t.TempDir()
	buildPlugin := runtime.GOOS == "darwin"
	wb, err := WriteWebBundle([]*ast.Corpus{c}, CompileWebOptions{
		BundleName:      "web_m1",
		BuildPlugin:     buildPlugin,
		KeepMetalSource: true,
	}, outDir)
	if err != nil {
		t.Fatalf("WriteWebBundle failed: %v", err)
	}

	// Verify manifest.json parses and contains expected metadata
	var mf map[string]any
	if err := json.Unmarshal([]byte(wb.ManifestJSON), &mf); err != nil {
		t.Fatalf("manifest.json invalid JSON: %v", err)
	}
	kernelsMap, ok := mf["kernels"].(map[string]any)
	if !ok || len(kernelsMap) != 3 {
		t.Fatalf("expected 3 kernels in manifest, got: %v", mf["kernels"])
	}
	scaleMeta := kernelsMap["test.web_m1.scale_rgb"].(map[string]any)
	if scaleMeta["render"] == nil {
		t.Fatalf("expected render metadata on scale_rgb")
	}
	quadMeta := kernelsMap["test.web_m1.quad_energy"].(map[string]any)
	if quadMeta["hasGrad"] != true || quadMeta["grad"] == nil {
		t.Fatalf("expected grad metadata on quad_energy")
	}

	// Verify clean .lamp runtime output (no JS/TS or intermediate C/ObjC sources when BuildPlugin is true)
	if buildPlugin {
		for _, mustExist := range []string{"manifest.json", "kernels.metal", "libkernels.dylib"} {
			if _, err := os.Stat(filepath.Join(outDir, mustExist)); err != nil {
				t.Fatalf("expected %s in .lamp bundle: %v", mustExist, err)
			}
		}
		for _, mustNotExist := range []string{"kernels.d.ts", "kernels.js", "lam_bundle_abi.h", "lam_bundle_registry.m", "c_k0.c"} {
			if _, err := os.Stat(filepath.Join(outDir, mustNotExist)); err == nil {
				t.Fatalf("did not expect intermediate/JS file %s in .lamp bundle", mustNotExist)
			}
		}
	}

	if runtime.GOOS != "darwin" {
		t.Skip("Metal/ObjC native harness test runs on macOS only")
	}

	// Extract exact manifest offsets needed by the native harness
	structsMap := mf["structs"].(map[string]any)
	cfgStruct := structsMap["RenderCfg"].(map[string]any)
	cfgMetalSz := int(cfgStruct["metalSize"].(float64))
	cfgCSz := int(cfgStruct["cSize"].(float64))
	weightedMeta := kernelsMap["test.web_m1.weighted_f64"].(map[string]any)
	weightedOuts := weightedMeta["outputs"].([]any)
	weightedScalarOff := int(weightedOuts[1].(map[string]any)["hostOffset"].(float64))

	quadGrad := quadMeta["grad"].(map[string]any)
	quadPrimalOff := int(quadGrad["primalOutputs"].([]any)[0].(map[string]any)["hostOffset"].(float64))
	quadGradOuts := quadGrad["gradOutputs"].([]any)
	quadDScaleOff := int(quadGradOuts[1].(map[string]any)["hostOffset"].(float64))

	// Write and compile native Objective-C test harness that dlopens libkernels.dylib
	harnessDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(harnessDir, "lam_bundle_abi.h"), []byte(wb.HeaderABI), 0o644); err != nil {
		t.Fatalf("write harness ABI header: %v", err)
	}
	harnessPath := filepath.Join(harnessDir, "harness.m")
	harnessBin := filepath.Join(harnessDir, "harness")
	harnessSrc := `
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lam_bundle_abi.h"

typedef const LamBundleDesc* (*DescFn)(void);

static int fail(const char* msg) {
    fprintf(stderr, "HARNESS FAIL: %s\n", msg);
    return 1;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) return fail("usage: harness <dylib> <kernels.metal>");
        void* handle = dlopen(argv[1], RTLD_NOW);
        if (!handle) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
        DescFn fn = (DescFn)dlsym(handle, "lam_bundle_descriptor");
        if (!fn) return fail("dlsym lam_bundle_descriptor");
        const LamBundleDesc* desc = fn();
        if (!desc) return fail("null descriptor");
        if (desc->abi_version != LAM_BUNDLE_ABI_VERSION) return fail("abi_version mismatch");
        if (desc->struct_size != sizeof(LamBundleDesc)) return fail("struct_size mismatch");
        if (!desc->manifest_json || strstr(desc->manifest_json, "scale_rgb") == NULL) return fail("manifest_json missing scale_rgb");

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return fail("no Metal device");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        NSString* msl = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:&err];
        if (!msl) return fail("read kernels.metal");
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:opts error:&err];
        if (!lib) { fprintf(stderr, "metal compile: %s\n", [[err localizedDescription] UTF8String]); return 1; }

        // Parse allStageNames from manifest_json
        NSData* mfData = [NSData dataWithBytes:desc->manifest_json length:strlen(desc->manifest_json)];
        NSDictionary* mf = [NSJSONSerialization JSONObjectWithData:mfData options:0 error:&err];
        NSArray<NSString*>* stageNames = mf[@"allStageNames"];
        NSMutableArray<id<MTLComputePipelineState>>* psoArr = [NSMutableArray arrayWithCapacity:stageNames.count];
        const void** psos = (const void**)calloc(stageNames.count > 0 ? stageNames.count : 1, sizeof(void*));
        for (NSUInteger i = 0; i < stageNames.count; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:stageNames[i]];
            if (!f) { fprintf(stderr, "missing MTLFunction %s\n", [stageNames[i] UTF8String]); return 1; }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];
            if (!pso) { fprintf(stderr, "PSO failed %s\n", [stageNames[i] UTF8String]); return 1; }
            [psoArr addObject:pso];
            psos[i] = (__bridge void*)pso;
        }

        void* scratch = desc->create_scratch((__bridge void*)dev);
        if (!scratch) return fail("create_scratch");
        id<MTLBuffer> faultBuf = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> hostSlab = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];

        // --- TEST 1: F32 struct buffer Metal vs C99 (automatic F32 conversion at C boundary) + per-encode hostSlab isolation ---
        {
            const int32_t N = 16;
            id<MTLBuffer> srcBuf  = [dev newBufferWithLength:(NSUInteger)N * 12u options:MTLResourceStorageModeShared];
            id<MTLBuffer> outM1   = [dev newBufferWithLength:(NSUInteger)N * 12u options:MTLResourceStorageModeShared];
            id<MTLBuffer> outM2   = [dev newBufferWithLength:(NSUInteger)N * 12u options:MTLResourceStorageModeShared];
            id<MTLBuffer> outC    = [dev newBufferWithLength:(NSUInteger)N * 12u options:MTLResourceStorageModeShared];
            float* sp = (float*)[srcBuf contents];
            for (int i = 0; i < N; i++) {
                sp[3*i+0] = 0.1f * (float)(i + 1);
                sp[3*i+1] = 0.2f * (float)(i + 1);
                sp[3*i+2] = 0.3f * (float)(i + 1);
            }
            // Pack RenderCfg in Metal layout (width:i32@0, height:i32@4, jitterX:f32@8, jitterY:f32@12, outputLinear:u8@16, gain:f32@20)
            uint8_t cfgM1[64] = {0}, cfgM2[64] = {0};
            int32_t w = 4, h = 4; float jx1 = 0.25f, jy1 = 0.5f, g1 = 2.0f; uint8_t lin = 1;
            memcpy(cfgM1 + 0, &w, 4); memcpy(cfgM1 + 4, &h, 4);
            memcpy(cfgM1 + 8, &jx1, 4); memcpy(cfgM1 + 12, &jy1, 4);
            cfgM1[16] = lin; memcpy(cfgM1 + 20, &g1, 4);

            float jx2 = 0.75f, jy2 = 0.125f, g2 = 3.5f;
            memcpy(cfgM2 + 0, &w, 4); memcpy(cfgM2 + 4, &h, 4);
            memcpy(cfgM2 + 8, &jx2, 4); memcpy(cfgM2 + 12, &jy2, 4);
            cfgM2[16] = lin; memcpy(cfgM2 + 20, &g2, 4);

            // Encode TWO calls with different hostSlab offsets into ONE MTLCommandBuffer sharing ONE scratch pool!
            *(uint32_t*)[faultBuf contents] = 0u;
            void* cbPtr = NULL; void* encPtr = NULL;
            const void* inBufs1[1] = { (__bridge void*)srcBuf };
            const void* inVals1[1] = { cfgM1 };
            void* outBufs1[1] = { (__bridge void*)outM1 };
            if (desc->encode_metal(0, (__bridge void*)dev, (__bridge void*)q, &cbPtr, &encPtr,
                (__bridge void*)hostSlab, 0, (__bridge void*)faultBuf, scratch, psos, &N, inBufs1, inVals1, outBufs1, NULL) != 0)
                return fail("encode_metal scale_rgb #1");

            const void* inVals2[1] = { cfgM2 };
            void* outBufs2[1] = { (__bridge void*)outM2 };
            if (desc->encode_metal(0, (__bridge void*)dev, (__bridge void*)q, &cbPtr, &encPtr,
                (__bridge void*)hostSlab, 4096, (__bridge void*)faultBuf, scratch, psos, &N, inBufs1, inVals2, outBufs2, NULL) != 0)
                return fail("encode_metal scale_rgb #2");

            id<MTLComputeCommandEncoder> enc = encPtr ? (__bridge_transfer id<MTLComputeCommandEncoder>)encPtr : nil;
            if (enc) [enc endEncoding];
            id<MTLCommandBuffer> cb = cbPtr ? (__bridge_transfer id<MTLCommandBuffer>)cbPtr : nil;
            [cb commit]; [cb waitUntilCompleted];
            if (*(uint32_t*)[faultBuf contents] != 0u) return fail("scale_rgb Metal fault");

            // Now run call_c passing the EXACT SAME Metal-layout srcBuf contents (4B floats) & outC contents!
            // Pack RenderCfg in C layout (width:i32@0, height:i32@4, jitterX:f64@8, jitterY:f64@16, outputLinear:u8@24, gain:f64@32)
            uint8_t cfgC[64] = {0};
            double djx = 0.25, djy = 0.5, dg = 2.0;
            memcpy(cfgC + 0, &w, 4); memcpy(cfgC + 4, &h, 4);
            memcpy(cfgC + 8, &djx, 8); memcpy(cfgC + 16, &djy, 8);
            cfgC[24] = lin; memcpy(cfgC + 32, &dg, 8);
            const void* cInBufs[1] = { [srcBuf contents] };
            const void* cInVals[1] = { cfgC };
            void* cOutBufs[1] = { [outC contents] };
            uint32_t cFlt = 0u;
            if (desc->call_c(0, &N, cInBufs, cInVals, cOutBufs, NULL, &cFlt) != 0 || cFlt != 0u)
                return fail("call_c scale_rgb");

            const float* m1 = (const float*)[outM1 contents];
            const float* m2 = (const float*)[outM2 contents];
            const float* cv = (const float*)[outC contents];
            for (int i = 0; i < N * 3; i++) {
                if (fabsf(m1[i] - cv[i]) > 1e-5f) {
                    fprintf(stderr, "F32 Metal vs C mismatch at %d: %f vs %f\n", i, m1[i], cv[i]);
                    return 1;
                }
            }
            // Verify second batched encode used g2=3.5, not clobbered by g1=2.0
            float expectM2_0 = sp[0] * g2 + jx2;
            if (fabsf(m2[0] - expectM2_0) > 1e-5f) {
                fprintf(stderr, "Batched hostSlab isolation failed: got %f want %f\n", m2[0], expectM2_0);
                return 1;
            }
            printf("PASS Test 1: F32 Metal<->C conversion & batched hostSlab isolation (cfgM=%d, cfgC=%d)\n", %d, %d);
        }

        // --- TEST 2: F64 (df64 on Metal vs IEEE double on C99) buffer + scalar reduction ---
        {
            const int32_t N = 64;
            id<MTLBuffer> xsBuf = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> outM  = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> outC  = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            double* xp = (double*)[xsBuf contents];
            double w = 2.75, expectSum = 0.0;
            for (int i = 0; i < N; i++) {
                xp[i] = 0.125 * (double)(i + 1);
                expectSum += xp[i] * w + 1.0;
            }
            *(uint32_t*)[faultBuf contents] = 0u;
            void* cbPtr = NULL; void* encPtr = NULL;
            const void* inBufs[1] = { (__bridge void*)xsBuf };
            const void* inVals[1] = { &w };
            void* outBufs[1] = { (__bridge void*)outM };
            if (desc->encode_metal(1, (__bridge void*)dev, (__bridge void*)q, &cbPtr, &encPtr,
                (__bridge void*)hostSlab, 0, (__bridge void*)faultBuf, scratch, psos, &N, inBufs, inVals, outBufs, NULL) != 0)
                return fail("encode_metal weighted_f64");
            id<MTLComputeCommandEncoder> enc = encPtr ? (__bridge_transfer id<MTLComputeCommandEncoder>)encPtr : nil;
            if (enc) [enc endEncoding];
            id<MTLCommandBuffer> cb = cbPtr ? (__bridge_transfer id<MTLCommandBuffer>)cbPtr : nil;
            [cb commit]; [cb waitUntilCompleted];
            if (*(uint32_t*)[faultBuf contents] != 0u) return fail("weighted_f64 Metal fault");

            double metalSum = 0.0;
            memcpy(&metalSum, (const uint8_t*)[hostSlab contents] + %d, 8);

            double cSum = 0.0;
            const void* cInBufs[1] = { [xsBuf contents] };
            void* cOutBufs[1] = { [outC contents] };
            void* cOutVals[1] = { &cSum };
            uint32_t cFlt = 0u;
            if (desc->call_c(1, &N, cInBufs, inVals, cOutBufs, cOutVals, &cFlt) != 0 || cFlt != 0u)
                return fail("call_c weighted_f64");

            if (fabs(metalSum - expectSum) > 1e-10 || fabs(cSum - expectSum) > 1e-12) {
                fprintf(stderr, "F64 sum mismatch: metal=%.12f c=%.12f expect=%.12f\n", metalSum, cSum, expectSum);
                return 1;
            }
            const double* om = (const double*)[outM contents];
            const double* oc = (const double*)[outC contents];
            for (int i = 0; i < N; i++) {
                if (fabs(om[i] - oc[i]) > 1e-11) return fail("F64 buffer Metal vs C mismatch");
            }
            printf("PASS Test 2: F64/df64 Metal vs C99 exact parity (sum=%.6f)\n", metalSum);
        }

        // --- TEST 3: Split-tape @grad (encode_fwd -> 2x encode_bwd -> destroy_tape) ---
        {
            const int32_t N = 32;
            id<MTLBuffer> xsBuf = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> dxBuf = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            double* xp = (double*)[xsBuf contents];
            double scale = 1.5, expectSumSq = 0.0;
            for (int i = 0; i < N; i++) {
                xp[i] = 0.1 * (double)(i - 10);
                expectSumSq += xp[i] * xp[i];
            }
            double expectPrimal = scale * expectSumSq;

            *(uint32_t*)[faultBuf contents] = 0u;
            void* cbPtr = NULL; void* encPtr = NULL;
            void* tape = NULL;
            const void* inBufs[1] = { (__bridge void*)xsBuf };
            const void* inVals[1] = { &scale };
            if (desc->encode_fwd(2, (__bridge void*)dev, (__bridge void*)q, &cbPtr, &encPtr,
                (__bridge void*)hostSlab, 0, (__bridge void*)faultBuf, scratch, psos, &N, inBufs, inVals, NULL, NULL, &tape) != 0)
                return fail("encode_fwd quad_energy");
            id<MTLComputeCommandEncoder> enc = encPtr ? (__bridge_transfer id<MTLComputeCommandEncoder>)encPtr : nil;
            if (enc) [enc endEncoding];
            id<MTLCommandBuffer> cb = cbPtr ? (__bridge_transfer id<MTLCommandBuffer>)cbPtr : nil;
            [cb commit]; [cb waitUntilCompleted];
            if (*(uint32_t*)[faultBuf contents] != 0u || !tape) return fail("quad_energy fwd fault");

            double primalOut = 0.0;
            memcpy(&primalOut, (const uint8_t*)[hostSlab contents] + %d, 8);
            if (fabs(primalOut - expectPrimal) > 1e-10) {
                fprintf(stderr, "fwd primal mismatch: got %.12f want %.12f\n", primalOut, expectPrimal);
                return 1;
            }

            // Run encode_bwd TWICE on the SAME tape with two different cotangents!
            double cots[2] = { 1.0, 2.5 };
            for (int k = 0; k < 2; k++) {
                double dOut = cots[k];
                *(uint32_t*)[faultBuf contents] = 0u;
                cbPtr = NULL; encPtr = NULL;
                const void* cotVals[1] = { &dOut };
                void* gradBufs[1] = { (__bridge void*)dxBuf };
                if (desc->encode_bwd(2, (__bridge void*)dev, (__bridge void*)q, &cbPtr, &encPtr,
                    (__bridge void*)hostSlab, 8192, (__bridge void*)faultBuf, scratch, psos, tape, NULL, cotVals, gradBufs, NULL) != 0)
                    return fail("encode_bwd quad_energy");
                enc = encPtr ? (__bridge_transfer id<MTLComputeCommandEncoder>)encPtr : nil;
                if (enc) [enc endEncoding];
                cb = cbPtr ? (__bridge_transfer id<MTLCommandBuffer>)cbPtr : nil;
                [cb commit]; [cb waitUntilCompleted];
                if (*(uint32_t*)[faultBuf contents] != 0u) return fail("quad_energy bwd fault");

                double dScale = 0.0;
                memcpy(&dScale, (const uint8_t*)[hostSlab contents] + 8192 + %d, 8);
                if (fabs(dScale - expectSumSq * dOut) > 1e-9) {
                    fprintf(stderr, "bwd dScale mismatch (cot=%.1f): got %.12f want %.12f\n", dOut, dScale, expectSumSq * dOut);
                    return 1;
                }
                const double* dx = (const double*)[dxBuf contents];
                for (int i = 0; i < N; i++) {
                    double want = 2.0 * scale * xp[i] * dOut;
                    if (fabs(dx[i] - want) > 1e-9) {
                        fprintf(stderr, "bwd dx[%d] mismatch: got %.12f want %.12f\n", i, dx[i], want);
                        return 1;
                    }
                }
            }
            desc->destroy_tape(2, tape);
            printf("PASS Test 3: Split-tape @grad fwd + 2x bwd reuse + destroy_tape (primal=%.6f)\n", primalOut);
        }

        desc->destroy_scratch(scratch);
        free(psos);
        return 0;
    }
}
`
	// Format the 5 manifest offsets into harnessSrc safely via strings.Replace
	hOut := harnessSrc
	hOut = strings.Replace(hOut, "(cfgM=%d, cfgC=%d)", "(cfgM="+strconv.Itoa(cfgMetalSz)+", cfgC="+strconv.Itoa(cfgCSz)+")", 1)
	hOut = strings.Replace(hOut, ", %d, %d);", ");", 1)
	hOut = strings.Replace(hOut, "+ %d, 8);\n\n            double cSum", "+ "+strconv.Itoa(weightedScalarOff)+", 8);\n\n            double cSum", 1)
	hOut = strings.Replace(hOut, "+ %d, 8);\n            if (fabs(primalOut", "+ "+strconv.Itoa(quadPrimalOff)+", 8);\n            if (fabs(primalOut", 1)
	hOut = strings.Replace(hOut, "+ 8192 + %d, 8);", "+ 8192 + "+strconv.Itoa(quadDScaleOff)+", 8);", 1)

	if err := os.WriteFile(harnessPath, []byte(hOut), 0o644); err != nil {
		t.Fatalf("write harness.m: %v", err)
	}
	clang := "clang"
	var cargs []string
	clt := "/Library/Developer/CommandLineTools/usr/bin/clang"
	sdk := "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
	if _, err := os.Stat(clt); err == nil {
		if _, err2 := os.Stat(sdk); err2 == nil {
			clang = clt
			cargs = append(cargs, "-isysroot", sdk)
		}
	}
	cargs = append(cargs, "-O2", "-fobjc-arc", "-I", harnessDir, harnessPath, "-framework", "Foundation", "-framework", "Metal", "-lm", "-o", harnessBin)
	if out, err := exec.Command(clang, cargs...).CombinedOutput(); err != nil {
		t.Fatalf("compile harness failed: %v\n%s", err, string(out))
	}
	out, err := exec.Command(harnessBin, filepath.Join(outDir, "libkernels.dylib"), filepath.Join(outDir, "kernels.metal")).CombinedOutput()
	if err != nil {
		t.Fatalf("native harness failed: %v\n%s", err, string(out))
	}
	t.Logf("Native harness output:\n%s", string(out))
}

func TestWebBundleMultiCorpusProvenanceAndSolverCodegen(t *testing.T) {
	srcA := `
package test.prov
kernel def k_a[N](xs: Buf[F64, N]): Buf[F64, N] = {
  xs.view.map { x => x + 1.0 }.toBuf
}
`
	srcB1 := `
package test.prov
kernel def k_b[N](xs: Buf[F64, N]): Buf[F64, N] = {
  xs.view.map { x => x * 2.0 }.toBuf
}
`
	srcB2 := `
package test.prov
kernel def k_b[N](xs: Buf[F64, N]): Buf[F64, N] = {
  xs.view.map { x => x * 3.0 }.toBuf
}
`
	cA, err := ast.ParseScalaLay(srcA)
	if err != nil {
		t.Fatalf("parse A: %v", err)
	}
	cB1, err := ast.ParseScalaLay(srcB1)
	if err != nil {
		t.Fatalf("parse B1: %v", err)
	}
	cB2, err := ast.ParseScalaLay(srcB2)
	if err != nil {
		t.Fatalf("parse B2: %v", err)
	}
	wb1, err := CompileWebBundle([]*ast.Corpus{cA, cB1}, CompileWebOptions{BundleName: "multi"})
	if err != nil {
		t.Fatalf("CompileWebBundle 1: %v", err)
	}
	wb2, err := CompileWebBundle([]*ast.Corpus{cA, cB2}, CompileWebOptions{BundleName: "multi"})
	if err != nil {
		t.Fatalf("CompileWebBundle 2: %v", err)
	}
	if wb1.Provenance.SourceSHA256 == wb2.Provenance.SourceSHA256 {
		t.Fatalf("expected multi-corpus provenance hash to change when second corpus changes (both %s)", wb1.Provenance.SourceSHA256)
	}

	// Verify Solver.converge (with aliased 2-buffer swap) and Solver.luSolve compile cleanly to Objective-C + Metal
	solverSrc := `
package test.solvers
kernel def swap_conv[N](xs: Buf[F64, N], ys: Buf[F64, N], tol: F64, maxIt: I32): (Buf[F64, N], Buf[F64, N]) = {
  Solver.converge((xs, ys), tol, maxIt) { st =>
    val a = st._1
    val b = st._2
    ((b, a), 0.0d)
  }
}
kernel def solve_lin[N](a: Buf2D[F64, N, N], b: Buf[F64, N]): Buf[F64, N] = {
  Solver.luSolve(a, b)
}
`
	cS, err := ast.ParseScalaLay(solverSrc)
	if err != nil {
		t.Fatalf("parse solverSrc: %v", err)
	}
	outDir := t.TempDir()
	wbS, err := WriteWebBundle([]*ast.Corpus{cS}, CompileWebOptions{
		BundleName:  "solvers",
		BuildPlugin: runtime.GOOS == "darwin",
	}, outDir)
	if err != nil {
		t.Fatalf("WriteWebBundle solvers failed: %v", err)
	}
	// Verify aliased swap staging & canonical fault bits are emitted
	if !strings.Contains(wbS.RegistryObjCSource, "_cvStgB_") {
		t.Fatalf("expected aliased converge staging variable _cvStgB_ in registry ObjC source")
	}
	if !strings.Contains(wbS.RegistryObjCSource, "_tol < 0.0 || _maxIt < 0") {
		t.Fatalf("expected canonical converge tol/maxIt check in registry ObjC source")
	}
	if !strings.Contains(wbS.RegistryObjCSource, "if (normA == 0.0)") {
		t.Fatalf("expected canonical normA == 0.0 check in _lam_lu_factor_f64")
	}
}

func TestWebBundleKrylovAndEvolveNativeParity(t *testing.T) {
	src := `
package test.krylov_evolve

kernel def pcg_1d[N](diag: Buf[F64, N], rhs: Buf[F64, N], coup: F64, maxIt: I32): Buf[F64, N] = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  Solver.pcg(rhs, x0, 1e-11, maxIt)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) =>
        dv._1 * dv._2 - coup * (lr._1 + lr._2)
      }.toBuf
    },
    precond = { r => r.zip(diag).map { (ri, di) => ri / di }.toBuf },
  )
}

kernel def bicg_1d[N](diag: Buf[F64, N], rhs: Buf[F64, N], cL: F64, cR: F64, maxIt: I32): Buf[F64, N] = {
  val x0 = rhs.map { _ => 0.0 }
  val dims = (N, 1, 1)
  Solver.bicgstab(rhs, x0, 1e-11, maxIt)(
    operator = { v =>
      val vL = v.shift3d(dims, (-1, 0, 0), Halo.Periodic)
      val vR = v.shift3d(dims, (1, 0, 0), Halo.Periodic)
      diag.zip(v).zip(vL.zip(vR)).map { (dv, lr) =>
        dv._1 * dv._2 - cL * lr._1 - cR * lr._2
      }.toBuf
    },
    precond = { r => r.zip(diag).map { (ri, di) => ri / di }.toBuf },
  )
}

@grad
kernel def diffuse_evolve[N](u0: Buf[F64, N], forcing: Buf[F64, N], dt: F64, steps: I32): F64 = {
  val dims = (N, 1, 1)
  val uFinal = Solver.evolve(u0, steps, 3) { u =>
    val uL = u.shift3d(dims, (-1, 0, 0), Halo.Periodic)
    val uR = u.shift3d(dims, (1, 0, 0), Halo.Periodic)
    u.zip(forcing).zip(uL.zip(uR)).map { (uf, lr) =>
      val (c, f) = uf
      val lap = lr._1 + lr._2 - 2.0 * c
      c + dt * (0.25 * lap + f - 0.1 * c * c)
    }.toBuf
  }
  uFinal.map { x => x * x * 0.5 + 0.3 * x }.sum
}
`
	c, err := ast.ParseScalaLay(src)
	if err != nil {
		t.Fatalf("ParseScalaLay failed: %v", err)
	}
	outDir := t.TempDir()
	buildPlugin := runtime.GOOS == "darwin"
	wb, err := WriteWebBundle([]*ast.Corpus{c}, CompileWebOptions{
		BundleName:      "krylov_evolve",
		BuildPlugin:     buildPlugin,
		MetallibMode:    "off",
		KeepMetalSource: true,
	}, outDir)
	if err != nil {
		t.Fatalf("WriteWebBundle failed: %v", err)
	}

	var mf map[string]any
	if err := json.Unmarshal([]byte(wb.ManifestJSON), &mf); err != nil {
		t.Fatalf("manifest.json invalid JSON: %v", err)
	}
	kernelsMap := mf["kernels"].(map[string]any)
	if len(kernelsMap) != 3 {
		t.Fatalf("expected 3 kernels in manifest, got %d", len(kernelsMap))
	}
	evMeta := kernelsMap["test.krylov_evolve.diffuse_evolve"].(map[string]any)
	evPrimalOutOff := int(evMeta["outputs"].([]any)[0].(map[string]any)["hostOffset"].(float64))
	evGrad := evMeta["grad"].(map[string]any)
	evFwdPrimalOff := int(evGrad["primalOutputs"].([]any)[0].(map[string]any)["hostOffset"].(float64))
	evGradOuts := evGrad["gradOutputs"].([]any)
	evDDtOff := int(evGradOuts[2].(map[string]any)["hostOffset"].(float64))

	if runtime.GOOS != "darwin" {
		t.Skip("Metal/ObjC native harness test runs on macOS only")
	}

	harnessDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(harnessDir, "lam_bundle_abi.h"), []byte(wb.HeaderABI), 0o644); err != nil {
		t.Fatalf("write harness ABI header: %v", err)
	}
	harnessPath := filepath.Join(harnessDir, "harness.m")
	harnessBin := filepath.Join(harnessDir, "harness")
	harnessSrc := `
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lam_bundle_abi.h"

typedef const LamBundleDesc* (*DescFn)(void);

static int fail(const char* msg) {
    fprintf(stderr, "HARNESS FAIL: %s\n", msg);
    return 1;
}

static void finish_cb(void** cbPtr, void** encPtr) {
    id<MTLComputeCommandEncoder> enc = (encPtr && *encPtr) ? (__bridge_transfer id<MTLComputeCommandEncoder>)*encPtr : nil;
    if (encPtr) *encPtr = NULL;
    if (enc) [enc endEncoding];
    id<MTLCommandBuffer> cb = (cbPtr && *cbPtr) ? (__bridge_transfer id<MTLCommandBuffer>)*cbPtr : nil;
    if (cbPtr) *cbPtr = NULL;
    if (cb) { [cb commit]; [cb waitUntilCompleted]; }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) return fail("usage: harness <dylib> <kernels.metal>");
        void* handle = dlopen(argv[1], RTLD_NOW);
        if (!handle) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
        DescFn fn = (DescFn)dlsym(handle, "lam_bundle_descriptor");
        if (!fn) return fail("dlsym lam_bundle_descriptor");
        const LamBundleDesc* desc = fn();
        if (!desc) return fail("null descriptor");

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return fail("no Metal device");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        NSString* msl = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:&err];
        if (!msl) return fail("read kernels.metal");
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl options:opts error:&err];
        if (!lib) { fprintf(stderr, "metal compile: %s\n", [[err localizedDescription] UTF8String]); return 1; }

        NSData* mfData = [NSData dataWithBytes:desc->manifest_json length:strlen(desc->manifest_json)];
        NSDictionary* mf = [NSJSONSerialization JSONObjectWithData:mfData options:0 error:&err];
        NSArray<NSString*>* stageNames = mf[@"allStageNames"];
        NSMutableArray<id<MTLComputePipelineState>>* psoArr = [NSMutableArray arrayWithCapacity:stageNames.count];
        const void** psos = (const void**)calloc(stageNames.count > 0 ? stageNames.count : 1, sizeof(void*));
        for (NSUInteger i = 0; i < stageNames.count; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:stageNames[i]];
            if (!f) { fprintf(stderr, "missing MTLFunction %s\n", [stageNames[i] UTF8String]); return 1; }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];
            if (!pso) { fprintf(stderr, "PSO failed %s\n", [stageNames[i] UTF8String]); return 1; }
            [psoArr addObject:pso];
            psos[i] = (__bridge void*)pso;
        }

        void* scratch = desc->create_scratch((__bridge void*)dev);
        if (!scratch) return fail("create_scratch");
        id<MTLBuffer> faultBuf = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> hostSlab = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];

        // --- TEST 1: Solver.pcg Metal vs C99 ---
        {
            const int32_t N = 64;
            id<MTLBuffer> diagBuf = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> rhsBuf  = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> outM    = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> outC    = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            double* dp = (double*)[diagBuf contents];
            double* rp = (double*)[rhsBuf contents];
            for (int i = 0; i < N; i++) {
                dp[i] = 3.0 + 0.1 * sin((double)i);
                rp[i] = cos(0.3 * (double)i) + 0.5;
            }
            double coup = 0.45;
            int32_t maxIt = 100;
            *(uint32_t*)[faultBuf contents] = 0u;
            void* cbPtr = NULL; void* encPtr = NULL;
            const void* inBufs[2] = { (__bridge void*)diagBuf, (__bridge void*)rhsBuf };
            const void* inVals[2] = { &coup, &maxIt };
            void* outBufs[1] = { (__bridge void*)outM };
            if (desc->encode_metal(0, (__bridge void*)dev, (__bridge void*)q, &cbPtr, &encPtr,
                (__bridge void*)hostSlab, 0, (__bridge void*)faultBuf, scratch, psos, &N, inBufs, inVals, outBufs, NULL) != 0)
                return fail("encode_metal pcg_1d");
            finish_cb(&cbPtr, &encPtr);
            if (*(uint32_t*)[faultBuf contents] != 0u) return fail("pcg_1d Metal fault");

            const void* cInBufs[2] = { [diagBuf contents], [rhsBuf contents] };
            void* cOutBufs[1] = { [outC contents] };
            uint32_t cFlt = 0u;
            if (desc->call_c(0, &N, cInBufs, inVals, cOutBufs, NULL, &cFlt) != 0 || cFlt != 0u)
                return fail("call_c pcg_1d");

            const double* om = (const double*)[outM contents];
            const double* oc = (const double*)[outC contents];
            double maxDiff = 0.0;
            for (int i = 0; i < N; i++) {
                double d = fabs(om[i] - oc[i]);
                if (d > maxDiff) maxDiff = d;
            }
            if (maxDiff > 1e-9) {
                fprintf(stderr, "PCG Metal vs C mismatch: maxDiff=%.3e\n", maxDiff);
                return 1;
            }
            printf("PASS Test 1: Solver.pcg Metal vs C99 parity (maxDiff=%.3e)\n", maxDiff);
        }

        // --- TEST 2: Solver.bicgstab Metal vs C99 ---
        {
            const int32_t N = 64;
            id<MTLBuffer> diagBuf = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> rhsBuf  = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> outM    = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> outC    = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            double* dp = (double*)[diagBuf contents];
            double* rp = (double*)[rhsBuf contents];
            for (int i = 0; i < N; i++) {
                dp[i] = 3.5 + 0.2 * cos((double)i);
                rp[i] = sin(0.25 * (double)i) - 0.3;
            }
            double cL = 0.55, cR = 0.25;
            int32_t maxIt = 100;
            *(uint32_t*)[faultBuf contents] = 0u;
            void* cbPtr = NULL; void* encPtr = NULL;
            const void* inBufs[2] = { (__bridge void*)diagBuf, (__bridge void*)rhsBuf };
            const void* inVals[3] = { &cL, &cR, &maxIt };
            void* outBufs[1] = { (__bridge void*)outM };
            if (desc->encode_metal(1, (__bridge void*)dev, (__bridge void*)q, &cbPtr, &encPtr,
                (__bridge void*)hostSlab, 0, (__bridge void*)faultBuf, scratch, psos, &N, inBufs, inVals, outBufs, NULL) != 0)
                return fail("encode_metal bicg_1d");
            finish_cb(&cbPtr, &encPtr);
            if (*(uint32_t*)[faultBuf contents] != 0u) return fail("bicg_1d Metal fault");

            const void* cInBufs[2] = { [diagBuf contents], [rhsBuf contents] };
            void* cOutBufs[1] = { [outC contents] };
            uint32_t cFlt = 0u;
            if (desc->call_c(1, &N, cInBufs, inVals, cOutBufs, NULL, &cFlt) != 0 || cFlt != 0u)
                return fail("call_c bicg_1d");

            const double* om = (const double*)[outM contents];
            const double* oc = (const double*)[outC contents];
            double maxDiff = 0.0;
            for (int i = 0; i < N; i++) {
                double d = fabs(om[i] - oc[i]);
                if (d > maxDiff) maxDiff = d;
            }
            if (maxDiff > 1e-9) {
                fprintf(stderr, "BiCGSTAB Metal vs C mismatch: maxDiff=%.3e\n", maxDiff);
                return 1;
            }
            printf("PASS Test 2: Solver.bicgstab Metal vs C99 parity (maxDiff=%.3e)\n", maxDiff);
        }

        // --- TEST 3: Solver.evolve primal Metal vs C99 + Revolve @grad (fwd/bwd) vs central FD ---
        {
            const int32_t N = 16;
            id<MTLBuffer> u0Buf = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> fBuf  = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> du0   = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            id<MTLBuffer> df    = [dev newBufferWithLength:(NSUInteger)N * 8u options:MTLResourceStorageModeShared];
            double* u0p = (double*)[u0Buf contents];
            double* fp  = (double*)[fBuf contents];
            for (int i = 0; i < N; i++) {
                u0p[i] = 0.2 * sin(0.4 * (double)i) + 0.1;
                fp[i]  = 0.05 * cos(0.3 * (double)i);
            }
            double dt = 0.08;
            int32_t steps = 10; // > checkpoints (3) to exercise multi-segment Revolve replay!

            // Primal Metal vs C99
            *(uint32_t*)[faultBuf contents] = 0u;
            void* cbPtr = NULL; void* encPtr = NULL;
            const void* inBufs[2] = { (__bridge void*)u0Buf, (__bridge void*)fBuf };
            const void* inVals[2] = { &dt, &steps };
            if (desc->encode_metal(2, (__bridge void*)dev, (__bridge void*)q, &cbPtr, &encPtr,
                (__bridge void*)hostSlab, 0, (__bridge void*)faultBuf, scratch, psos, &N, inBufs, inVals, NULL, NULL) != 0)
                return fail("encode_metal diffuse_evolve");
            finish_cb(&cbPtr, &encPtr);
            if (*(uint32_t*)[faultBuf contents] != 0u) return fail("diffuse_evolve Metal fault");
            double primalM = 0.0;
            memcpy(&primalM, (const uint8_t*)[hostSlab contents] + __EV_PRIMAL_OFF__, 8);

            double primalC = 0.0;
            const void* cInBufs[2] = { [u0Buf contents], [fBuf contents] };
            void* cOutVals[1] = { &primalC };
            uint32_t cFlt = 0u;
            if (desc->call_c(2, &N, cInBufs, inVals, NULL, cOutVals, &cFlt) != 0 || cFlt != 0u)
                return fail("call_c diffuse_evolve");
            if (fabs(primalM - primalC) > 1e-10) {
                fprintf(stderr, "Evolve primal mismatch: metal=%.12f c=%.12f\n", primalM, primalC);
                return 1;
            }

            // @grad fwd + bwd (Revolve)
            *(uint32_t*)[faultBuf contents] = 0u;
            void* tape = NULL;
            if (desc->encode_fwd(2, (__bridge void*)dev, (__bridge void*)q, &cbPtr, &encPtr,
                (__bridge void*)hostSlab, 0, (__bridge void*)faultBuf, scratch, psos, &N, inBufs, inVals, NULL, NULL, &tape) != 0)
                return fail("encode_fwd diffuse_evolve");
            finish_cb(&cbPtr, &encPtr);
            if (*(uint32_t*)[faultBuf contents] != 0u || !tape) return fail("diffuse_evolve fwd fault");
            double fwdPrimal = 0.0;
            memcpy(&fwdPrimal, (const uint8_t*)[hostSlab contents] + __EV_FWD_PRIMAL_OFF__, 8);
            if (fabs(fwdPrimal - primalC) > 1e-10) return fail("diffuse_evolve fwd primal mismatch");

            double dOut = 1.0;
            *(uint32_t*)[faultBuf contents] = 0u;
            const void* cotVals[1] = { &dOut };
            void* gradBufs[2] = { (__bridge void*)du0, (__bridge void*)df };
            if (desc->encode_bwd(2, (__bridge void*)dev, (__bridge void*)q, &cbPtr, &encPtr,
                (__bridge void*)hostSlab, 8192, (__bridge void*)faultBuf, scratch, psos, tape, NULL, cotVals, gradBufs, NULL) != 0)
                return fail("encode_bwd diffuse_evolve");
            finish_cb(&cbPtr, &encPtr);
            if (*(uint32_t*)[faultBuf contents] != 0u) return fail("diffuse_evolve bwd fault");

            double dDt = 0.0;
            memcpy(&dDt, (const uint8_t*)[hostSlab contents] + 8192 + __EV_DDT_OFF__, 8);

            // Central FD check on dt, u0[3], forcing[5] via C99
            const double eps = 1e-6;
            double dtP = dt + eps, dtM = dt - eps, outP = 0.0, outM = 0.0;
            const void* inValsP[2] = { &dtP, &steps };
            const void* inValsM[2] = { &dtM, &steps };
            void* outVP[1] = { &outP }; void* outVM[1] = { &outM };
            desc->call_c(2, &N, cInBufs, inValsP, NULL, outVP, &cFlt);
            desc->call_c(2, &N, cInBufs, inValsM, NULL, outVM, &cFlt);
            double fdDt = (outP - outM) / (2.0 * eps);
            if (fabs(dDt - fdDt) > 1e-5) {
                fprintf(stderr, "Evolve bwd dDt mismatch: got %.10f fd %.10f\n", dDt, fdDt);
                return 1;
            }

            double origU = u0p[3];
            u0p[3] = origU + eps; desc->call_c(2, &N, cInBufs, inVals, NULL, outVP, &cFlt);
            u0p[3] = origU - eps; desc->call_c(2, &N, cInBufs, inVals, NULL, outVM, &cFlt);
            u0p[3] = origU;
            double fdU3 = (outP - outM) / (2.0 * eps);
            double gotU3 = ((const double*)[du0 contents])[3];
            if (fabs(gotU3 - fdU3) > 1e-5) {
                fprintf(stderr, "Evolve bwd du0[3] mismatch: got %.10f fd %.10f\n", gotU3, fdU3);
                return 1;
            }

            double origF = fp[5];
            fp[5] = origF + eps; desc->call_c(2, &N, cInBufs, inVals, NULL, outVP, &cFlt);
            fp[5] = origF - eps; desc->call_c(2, &N, cInBufs, inVals, NULL, outVM, &cFlt);
            fp[5] = origF;
            double fdF5 = (outP - outM) / (2.0 * eps);
            double gotF5 = ((const double*)[df contents])[5];
            if (fabs(gotF5 - fdF5) > 1e-5) {
                fprintf(stderr, "Evolve bwd df[5] mismatch: got %.10f fd %.10f\n", gotF5, fdF5);
                return 1;
            }

            desc->destroy_tape(2, tape);
            printf("PASS Test 3: Solver.evolve primal + Revolve @grad Metal vs C99 & FD (dDt=%.6f, du0[3]=%.6f, df[5]=%.6f)\n", dDt, gotU3, gotF5);
        }

        desc->destroy_scratch(scratch);
        free(psos);
        return 0;
    }
}
`
	hOut := harnessSrc
	hOut = strings.Replace(hOut, "__EV_PRIMAL_OFF__", strconv.Itoa(evPrimalOutOff), 1)
	hOut = strings.Replace(hOut, "__EV_FWD_PRIMAL_OFF__", strconv.Itoa(evFwdPrimalOff), 1)
	hOut = strings.Replace(hOut, "__EV_DDT_OFF__", strconv.Itoa(evDDtOff), 1)

	if err := os.WriteFile(harnessPath, []byte(hOut), 0o644); err != nil {
		t.Fatalf("write harness.m: %v", err)
	}
	clang := "clang"
	var cargs []string
	clt := "/Library/Developer/CommandLineTools/usr/bin/clang"
	sdk := "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
	if _, err := os.Stat(clt); err == nil {
		if _, err2 := os.Stat(sdk); err2 == nil {
			clang = clt
			cargs = append(cargs, "-isysroot", sdk)
		}
	}
	cargs = append(cargs, "-O2", "-fobjc-arc", "-I", harnessDir, harnessPath, "-framework", "Foundation", "-framework", "Metal", "-lm", "-o", harnessBin)
	if out, err := exec.Command(clang, cargs...).CombinedOutput(); err != nil {
		t.Fatalf("compile harness failed: %v\n%s", err, string(out))
	}
	out, err := exec.Command(harnessBin, filepath.Join(outDir, "libkernels.dylib"), filepath.Join(outDir, "kernels.metal")).CombinedOutput()
	if err != nil {
		t.Fatalf("native harness failed: %v\n%s", err, string(out))
	}
	t.Logf("Native harness output:\n%s", string(out))
}
