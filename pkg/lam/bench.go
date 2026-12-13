package lam

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

var (
	toolchainOnce sync.Once
	cachedCC      string
	cachedSDK     string
	cachedCCErr   error

	metalCheckOnce sync.Once
	cachedHasMetal bool

	metalDevOnce     sync.Once
	cachedHasMetalHW bool
)

func detectToolchain() {
	toolchainOnce.Do(func() {
		var candidates []string
		if envCC := strings.TrimSpace(os.Getenv("CC")); envCC != "" {
			candidates = append(candidates, envCC)
		}
		if runtime.GOOS == "darwin" {
			candidates = append(candidates,
				"/Library/Developer/CommandLineTools/usr/bin/clang",
				"/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang",
			)
		}
		candidates = append(candidates, "clang", "cc", "gcc")

		for _, cand := range candidates {
			resolved, err := exec.LookPath(cand)
			if err != nil {
				continue
			}
			if err := exec.Command(resolved, "--version").Run(); err == nil {
				cachedCC = resolved
				break
			}
		}
		if cachedCC == "" {
			cachedCCErr = fmt.Errorf("no working C compiler found (set CC or install clang)")
		}

		if runtime.GOOS == "darwin" {
			var sdkCandidates []string
			if envSDK := strings.TrimSpace(os.Getenv("SDKROOT")); envSDK != "" {
				sdkCandidates = append(sdkCandidates, envSDK)
			}
			if xcrunPath, err := exec.LookPath("xcrun"); err == nil {
				if out, err := exec.Command(xcrunPath, "--show-sdk-path").Output(); err == nil {
					if p := strings.TrimSpace(string(out)); p != "" {
						sdkCandidates = append(sdkCandidates, p)
					}
				}
			}
			sdkCandidates = append(sdkCandidates,
				"/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
				"/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
			)
			for _, sdk := range sdkCandidates {
				if info, err := os.Stat(sdk); err == nil && info.IsDir() {
					cachedSDK = sdk
					break
				}
			}
		}
	})
}

// ResolveCCompiler locates a working C compiler binary and optional macOS SDK sysroot.
func ResolveCCompiler() (cc string, sdk string, err error) {
	detectToolchain()
	return cachedCC, cachedSDK, cachedCCErr
}

// HasCCompiler reports whether a working C compiler toolchain is available on this host.
func HasCCompiler() bool {
	cc, _, err := ResolveCCompiler()
	return err == nil && cc != ""
}

// HasMetalToolchain reports whether Objective-C + Apple Metal framework compilation is available on this host.
func HasMetalToolchain() bool {
	if runtime.GOOS != "darwin" || !HasCCompiler() {
		return false
	}
	metalCheckOnce.Do(func() {
		tmpDir, err := os.MkdirTemp("", "lam_metal_chk_*")
		if err != nil {
			return
		}
		defer os.RemoveAll(tmpDir)
		srcPath := filepath.Join(tmpDir, "chk.m")
		binPath := filepath.Join(tmpDir, "chk")
		const probeSrc = "#import <Foundation/Foundation.h>\n#import <Metal/Metal.h>\nint main(void) { return 0; }\n"
		if err := os.WriteFile(srcPath, []byte(probeSrc), 0644); err != nil {
			return
		}
		cmd, err := metalCompileCommand(binPath, srcPath)
		if err != nil {
			return
		}
		if err := cmd.Run(); err == nil {
			cachedHasMetal = true
		}
	})
	return cachedHasMetal
}

// HasMetalDevice reports whether a live Apple Metal GPU device is accessible at runtime on this host
// (false on non-macOS hosts, headless VMs without Metal, or sandboxes that block IOKit/Metal device creation).
func HasMetalDevice() bool {
	if !HasMetalToolchain() {
		return false
	}
	metalDevOnce.Do(func() {
		tmpDir, err := os.MkdirTemp("", "lam_metal_dev_*")
		if err != nil {
			return
		}
		defer os.RemoveAll(tmpDir)
		srcPath := filepath.Join(tmpDir, "dev.m")
		binPath := filepath.Join(tmpDir, "dev")
		const probeSrc = "#import <Foundation/Foundation.h>\n#import <Metal/Metal.h>\nint main(void) { @autoreleasepool { return MTLCreateSystemDefaultDevice() != nil ? 0 : 1; } }\n"
		if err := os.WriteFile(srcPath, []byte(probeSrc), 0644); err != nil {
			return
		}
		cmd, err := metalCompileCommand(binPath, srcPath)
		if err != nil {
			return
		}
		if err := cmd.Run(); err != nil {
			return
		}
		if err := exec.Command(binPath).Run(); err == nil {
			cachedHasMetalHW = true
		}
	})
	return cachedHasMetalHW
}

func cCompileCommand(binPath, srcPath string, fastMath bool) (*exec.Cmd, error) {
	cc, sdk, err := ResolveCCompiler()
	if err != nil {
		return nil, err
	}
	var args []string
	if sdk != "" {
		args = append(args, "-isysroot", sdk)
	}
	args = append(args, "-O3")
	if fastMath {
		args = append(args, "-ffast-math")
	}
	args = append(args, "-o", binPath, srcPath, "-lm")
	return exec.Command(cc, args...), nil
}

func metalCompileCommand(binPath, srcPath string) (*exec.Cmd, error) {
	if runtime.GOOS != "darwin" {
		return nil, fmt.Errorf("Apple Metal runner compilation requires macOS (GOOS=%s)", runtime.GOOS)
	}
	cc, sdk, err := ResolveCCompiler()
	if err != nil {
		return nil, err
	}
	var args []string
	if sdk != "" {
		args = append(args, "-isysroot", sdk)
	}
	args = append(args,
		"-x", "objective-c", "-fobjc-arc", "-O3",
		"-framework", "Foundation", "-framework", "Metal", "-framework", "QuartzCore",
		"-o", binPath, srcPath,
	)
	return exec.Command(cc, args...), nil
}

type LamTestCase struct {
	In  []any `json:"in"`
	Out any   `json:"out"`
}

type LamProblem struct {
	ID          string        `json:"id"`
	Title       string        `json:"title"`
	Effect      string        `json:"effect"`
	Description string        `json:"description"`
	Tests       []LamTestCase `json:"tests"`
}

type LamResult struct {
	ProblemID string
	Passed    int
	Total     int
	LStatic   float64
	Error     string
}

func LoadLamProblems(path string) ([]LamProblem, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var probs []LamProblem
	if err := json.Unmarshal(data, &probs); err != nil {
		return nil, err
	}
	return probs, nil
}

// ParseJSONValue decodes a typed Laminate Value from decoded JSON:
//   - float64 -> FloatVal(float32)
//   - bool -> BoolVal
//   - {"int": N} -> IntVal(int32)
//   - {"pair": [a, b]} -> PairVal(a, b)
//   - {"tuple": [a, b, c, ...]} -> right-nested PairVal(a, PairVal(b, ...))
//   - [e0, e1, ...] -> ArrayVal([e0, e1, ...])
func ParseJSONValue(raw any) (Value, error) {
	switch v := raw.(type) {
	case float64:
		return FloatVal(float32(v)), nil
	case bool:
		return BoolVal(v), nil
	case map[string]any:
		if iv, ok := v["int"]; ok {
			f, ok := iv.(float64)
			if !ok {
				return Value{}, fmt.Errorf("expected number in {\"int\": ...}")
			}
			return IntVal(int32(f)), nil
		}
		if pv, ok := v["pair"]; ok {
			arr, ok := pv.([]any)
			if !ok || len(arr) != 2 {
				return Value{}, fmt.Errorf("expected 2-element list in {\"pair\": [a, b]}")
			}
			a, err := ParseJSONValue(arr[0])
			if err != nil {
				return Value{}, err
			}
			b, err := ParseJSONValue(arr[1])
			if err != nil {
				return Value{}, err
			}
			return PairVal(a, b)
		}
		if tv, ok := v["tuple"]; ok {
			arr, ok := tv.([]any)
			if !ok || len(arr) < 2 {
				return Value{}, fmt.Errorf("expected >=2 elements in {\"tuple\": [...]}")
			}
			cur, err := ParseJSONValue(arr[len(arr)-1])
			if err != nil {
				return Value{}, err
			}
			for i := len(arr) - 2; i >= 0; i-- {
				lhs, err := ParseJSONValue(arr[i])
				if err != nil {
					return Value{}, err
				}
				cur, err = PairVal(lhs, cur)
				if err != nil {
					return Value{}, err
				}
			}
			return cur, nil
		}
		return Value{}, fmt.Errorf("unrecognized JSON value object %v", v)
	case []any:
		elems := make([]Value, len(v))
		for i, item := range v {
			ev, err := ParseJSONValue(item)
			if err != nil {
				return Value{}, err
			}
			elems[i] = ev
		}
		return ArrayVal(elems)
	default:
		return Value{}, fmt.Errorf("unsupported JSON value %T (%v)", raw, raw)
	}
}

// VerifyLamCorpus verifies solved milestones using the selected backend:
//   - "vm":    runs the reference VM and checks static C99 & Metal MSL compilability
//   - "c":     compiles to C99 (-O3) and executes native code, plus static Metal MSL check
//   - "metal": compiles to Apple Metal MSL and executes on the Metal GPU
//   - "both":  runs both the reference VM and compiled C99 (-O3), checks each against expected outputs,
//     and compares VM vs. compiled C outputs directly
//   - "all":   runs the reference VM, compiled C99 (-O3), and Apple Metal GPU, checking all three
//     against expected outputs and comparing compiled C and Metal outputs directly against the VM
func VerifyLamCorpus(c *ast.Corpus, probs []LamProblem, requireAll bool, backend string) ([]LamResult, error) {
	switch backend {
	case "vm", "c", "metal", "both", "all":
	default:
		return nil, fmt.Errorf("invalid backend %q (expected \"vm\", \"c\", \"metal\", \"both\", or \"all\")", backend)
	}
	InitLamPrimitives()
	if err := c.ValidateAndSortDAG(); err != nil {
		return nil, err
	}
	probMap := make(map[string]LamProblem, len(probs))
	for _, p := range probs {
		probMap[p.ID] = p
	}
	solMap := c.SolutionMap()
	led := c.ComputeLedger()
	for _, s := range c.Solutions {
		if _, ok := probMap[s.ProblemID]; !ok {
			return nil, fmt.Errorf("corpus contains unknown problem @%s", s.ProblemID)
		}
	}

	var results []LamResult
	var firstErr error
	runVM := backend == "vm" || backend == "both" || backend == "all"
	runC := backend == "c" || backend == "both" || backend == "all"
	runMetal := backend == "metal" || backend == "all"

	for _, p := range probs {
		sol, hasSol := solMap[p.ID]
		if !hasSol {
			if requireAll {
				msg := fmt.Sprintf("missing solution for @%s", p.ID)
				results = append(results, LamResult{ProblemID: p.ID, Total: len(p.Tests), Error: msg})
				if firstErr == nil {
					firstErr = fmt.Errorf("%s", msg)
				}
			}
			continue
		}

		res := LamResult{
			ProblemID: p.ID,
			Total:     len(p.Tests),
			LStatic:   ast.UnitsToScore(led.EntryUnitsByID[p.ID]),
		}

		for tIdx, tc := range p.Tests {
			inVals := make([]Value, len(tc.In))
			inShapes := make([]Shape, len(tc.In))
			for i, rawIn := range tc.In {
				iv, err := ParseJSONValue(rawIn)
				if err != nil {
					return nil, fmt.Errorf("@%s test #%d input %d: %w", p.ID, tIdx+1, i, err)
				}
				inVals[i] = iv
				inShapes[i] = iv.Shape
			}
			wantVal, err := ParseJSONValue(tc.Out)
			if err != nil {
				return nil, fmt.Errorf("@%s test #%d output: %w", p.ID, tIdx+1, err)
			}

			var vmVal, cVal, metalVal Value
			if runVM {
				vm := NewVM(c)
				vm.Stack = append(vm.Stack, inVals...)
				err = vm.EvalNodes(sol.Body)
				if err == nil {
					if len(vm.Stack) != 1 {
						err = fmt.Errorf("expected 1 output item on stack, got %d", len(vm.Stack))
					} else {
						vmVal = vm.Stack[0]
					}
				}
				if err != nil {
					res.Error = fmt.Sprintf("test #%d (vm): %v", tIdx+1, err)
					if firstErr == nil {
						firstErr = fmt.Errorf("@%s %s", p.ID, res.Error)
					}
					break
				}
			}

			if runC {
				cVal, err = EvalCompiledC(c, sol.Body, inVals)
				if err != nil {
					res.Error = fmt.Sprintf("test #%d (c): %v", tIdx+1, err)
					if firstErr == nil {
						firstErr = fmt.Errorf("@%s %s", p.ID, res.Error)
					}
					break
				}
			} else {
				if _, cErr := CompileEntry(c, sol.Body, inShapes, TargetC); cErr != nil {
					res.Error = fmt.Sprintf("test #%d: VM ran but C compiler rejected shape: %v", tIdx+1, cErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("@%s %s", p.ID, res.Error)
					}
					break
				}
			}

			if runMetal {
				metalVal, err = EvalCompiledMetal(c, sol.Body, inVals)
				if err != nil {
					res.Error = fmt.Sprintf("test #%d (metal): %v", tIdx+1, err)
					if firstErr == nil {
						firstErr = fmt.Errorf("@%s %s", p.ID, res.Error)
					}
					break
				}
			} else {
				// Verify static compilability to Metal MSL across non-Metal backends.
				if _, mErr := CompileEntry(c, sol.Body, inShapes, TargetMetal); mErr != nil {
					res.Error = fmt.Sprintf("test #%d: Metal compiler rejected shape: %v", tIdx+1, mErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("@%s %s", p.ID, res.Error)
					}
					break
				}
			}

			if runVM && !ValuesApproxEqual(vmVal, wantVal, 1.5e-4, 1.5e-4) {
				res.Error = fmt.Sprintf("test #%d (vm): expected %s, got %s",
					tIdx+1, wantVal.String(), vmVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("@%s %s", p.ID, res.Error)
				}
				break
			}
			if runC && !ValuesApproxEqual(cVal, wantVal, 1.5e-4, 1.5e-4) {
				res.Error = fmt.Sprintf("test #%d (c): expected %s, got %s",
					tIdx+1, wantVal.String(), cVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("@%s %s", p.ID, res.Error)
				}
				break
			}
			if runMetal && !ValuesApproxEqual(metalVal, wantVal, 1.5e-4, 1.5e-4) {
				res.Error = fmt.Sprintf("test #%d (metal): expected %s, got %s",
					tIdx+1, wantVal.String(), metalVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("@%s %s", p.ID, res.Error)
				}
				break
			}
			if runVM && runC && !ValuesApproxEqual(cVal, vmVal, 1e-5, 1e-5) {
				res.Error = fmt.Sprintf("test #%d (vm vs c mismatch): vm=%s, c=%s",
					tIdx+1, vmVal.String(), cVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("@%s %s", p.ID, res.Error)
				}
				break
			}
			if runVM && runMetal && !ValuesApproxEqual(metalVal, vmVal, 2e-5, 2e-5) {
				res.Error = fmt.Sprintf("test #%d (vm vs metal mismatch): vm=%s, metal=%s",
					tIdx+1, vmVal.String(), metalVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("@%s %s", p.ID, res.Error)
				}
				break
			}
			res.Passed++
		}
		results = append(results, res)
	}
	return results, firstErr
}

func writeFloat32File(path string, data []float32) error {
	buf := make([]byte, len(data)*4)
	for i, f := range data {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(f))
	}
	return os.WriteFile(path, buf, 0644)
}

func readFloat32File(path string, count int) ([]float32, error) {
	buf, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(buf) != count*4 {
		return nil, fmt.Errorf("expected %d bytes, got %d", count*4, len(buf))
	}
	out := make([]float32, count)
	for i := 0; i < count; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:]))
	}
	return out, nil
}

// EvalCompiledC compiles an entrypoint to IEEE-compliant C99 (-O3), runs it on `inVals`, and returns the result Value.
func EvalCompiledC(c *ast.Corpus, body []ast.Node, inVals []Value) (Value, error) {
	inShapes := make([]Shape, len(inVals))
	var inFlat []float32
	for i, v := range inVals {
		inShapes[i] = v.Shape
		FlattenValue(v, &inFlat)
	}
	ck, err := CompileEntry(c, body, inShapes, TargetC)
	if err != nil {
		return Value{}, err
	}

	tmpDir, err := os.MkdirTemp("", "lam_c_*")
	if err != nil {
		return Value{}, err
	}
	defer os.RemoveAll(tmpDir)

	inPath := filepath.Join(tmpDir, "in.bin")
	outPath := filepath.Join(tmpDir, "out.bin")
	if err := writeFloat32File(inPath, inFlat); err != nil {
		return Value{}, err
	}

	driverSrc := ck.Source + fmt.Sprintf(`
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char** argv) {
    float* in_buf = (float*)calloc(%d, sizeof(float));
    float* out_buf = (float*)calloc(%d, sizeof(float));
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 1;
    fread(in_buf, sizeof(float), %d, fi);
    fclose(fi);
    lam_kernel(in_buf, out_buf);
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    fwrite(out_buf, sizeof(float), %d, fo);
    fclose(fo);
    return 0;
}
`, maxInt(1, ck.InFloats), maxInt(1, ck.OutFloats), ck.InFloats, ck.OutFloats)

	cPath := filepath.Join(tmpDir, "kern.c")
	binPath := filepath.Join(tmpDir, "kern")
	if err := os.WriteFile(cPath, []byte(driverSrc), 0644); err != nil {
		return Value{}, err
	}
	cmd, err := cCompileCommand(binPath, cPath, false)
	if err != nil {
		return Value{}, err
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		return Value{}, fmt.Errorf("clang C compile failed: %v\n%s\nSource:\n%s", err, string(out), ck.Source)
	}
	runCmd := exec.Command(binPath, inPath, outPath)
	if out, err := runCmd.CombinedOutput(); err != nil {
		return Value{}, fmt.Errorf("C kernel execution failed: %v (%s)", err, string(out))
	}
	outFlat, err := readFloat32File(outPath, ck.OutFloats)
	if err != nil {
		return Value{}, err
	}
	off := 0
	return UnflattenValue(ck.OutShape, outFlat, &off), nil
}

// EvalCompiledMetal compiles an entrypoint to Apple Metal MSL (with fastMathEnabled = NO for IEEE parity),
// executes a single GPU dispatch on the default Metal device, and returns the unflattened output Value.
func EvalCompiledMetal(c *ast.Corpus, body []ast.Node, inVals []Value) (Value, error) {
	inShapes := make([]Shape, len(inVals))
	var inFlat []float32
	for i, v := range inVals {
		inShapes[i] = v.Shape
		FlattenValue(v, &inFlat)
	}
	mKern, err := CompileEntry(c, body, inShapes, TargetMetal)
	if err != nil {
		return Value{}, err
	}

	tmpDir, err := os.MkdirTemp("", "lam_mtl_*")
	if err != nil {
		return Value{}, err
	}
	defer os.RemoveAll(tmpDir)

	inPath := filepath.Join(tmpDir, "in.bin")
	outPath := filepath.Join(tmpDir, "out.bin")
	if err := writeFloat32File(inPath, inFlat); err != nil {
		return Value{}, err
	}

	escapedMSL := strings.ReplaceAll(mKern.Source, `\`, `\\`)
	escapedMSL = strings.ReplaceAll(escapedMSL, `"`, `\"`)
	escapedMSL = strings.ReplaceAll(escapedMSL, "\n", `\n"`+"\n"+`"`)

	runnerSrc := fmt.Sprintf(`#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

static const char* kMetalSrc = "%s";

int main(int argc, char** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal GPU device available\n"); return 1; }
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = NO;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc] options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error: %%s\n", [[err localizedDescription] UTF8String]); return 2; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"lam_kernel"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "Metal pipeline error: %%s\n", [[err localizedDescription] UTF8String]); return 3; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        size_t inBytes = %d * sizeof(float);
        size_t outBytes = %d * sizeof(float);
        id<MTLBuffer> bIn = [dev newBufferWithLength:inBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:outBytes options:MTLResourceStorageModeShared];

        if (%d > 0) {
            FILE* fi = fopen(argv[1], "rb");
            if (!fi) return 4;
            fread([bIn contents], sizeof(float), %d, fi);
            fclose(fi);
        }

        NSUInteger nThreads = %d;
        NSUInteger tgSize = pso.maxTotalThreadsPerThreadgroup;
        if (tgSize > nThreads) tgSize = nThreads;
        if (tgSize == 0) tgSize = 1;

        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bIn offset:0 atIndex:0];
        [enc setBuffer:bOut offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "Metal execution error: %%s\n", [[cb.error localizedDescription] UTF8String]);
            return 5;
        }

        FILE* fo = fopen(argv[2], "wb");
        if (!fo) return 6;
        if (%d > 0) {
            fwrite([bOut contents], sizeof(float), %d, fo);
        }
        fclose(fo);
        return 0;
    }
}
`, escapedMSL, maxInt(1, mKern.InFloats), maxInt(1, mKern.OutFloats), mKern.InFloats, mKern.InFloats, maxInt(1, mKern.GridThreads), mKern.OutFloats, mKern.OutFloats)

	mPath := filepath.Join(tmpDir, "run.m")
	binPath := filepath.Join(tmpDir, "run_metal")
	if err := os.WriteFile(mPath, []byte(runnerSrc), 0644); err != nil {
		return Value{}, err
	}
	cmd, err := metalCompileCommand(binPath, mPath)
	if err != nil {
		return Value{}, err
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		return Value{}, fmt.Errorf("Metal runner compile failed: %v\n%s", err, string(out))
	}
	runCmd := exec.Command(binPath, inPath, outPath)
	if out, err := runCmd.CombinedOutput(); err != nil {
		return Value{}, fmt.Errorf("Metal kernel execution failed: %v (%s)", err, strings.TrimSpace(string(out)))
	}
	outFlat, err := readFloat32File(outPath, mKern.OutFloats)
	if err != nil {
		return Value{}, err
	}
	off := 0
	return UnflattenValue(mKern.OutShape, outFlat, &off), nil
}

// BuildMetalBenchmarkBinary compiles an entrypoint into a standalone Objective-C + Metal GPU benchmark executable
// alongside a C -O3 CPU benchmark executable in `outDir` so both CPU and Apple Silicon GPU throughput can be measured cleanly.
func BuildBenchmarkBinaries(c *ast.Corpus, body []ast.Node, inVals []Value, outDir string) (*CompiledKernel, *CompiledKernel, error) {
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return nil, nil, err
	}
	inShapes := make([]Shape, len(inVals))
	var inFlat []float32
	for i, v := range inVals {
		inShapes[i] = v.Shape
		FlattenValue(v, &inFlat)
	}
	if err := writeFloat32File(filepath.Join(outDir, "input.bin"), inFlat); err != nil {
		return nil, nil, err
	}
	return BuildBenchmarkBinariesFromShapes(c, body, inShapes, outDir)
}

func ResizeArrayShapes(s Shape, oldLen, newLen int) Shape {
	switch s.Kind {
	case KindArray:
		el := ResizeArrayShapes(*s.Elem, oldLen, newLen)
		n := s.ArrayLen
		if n == oldLen {
			n = newLen
		}
		return ArrayShape(n, el)
	case KindPair:
		return PairShape(ResizeArrayShapes(*s.Left, oldLen, newLen), ResizeArrayShapes(*s.Right, oldLen, newLen))
	default:
		return s
	}
}

func BuildBenchmarkBinariesFromShapes(c *ast.Corpus, body []ast.Node, inShapes []Shape, outDir string) (*CompiledKernel, *CompiledKernel, error) {
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return nil, nil, err
	}

	cKern, err := CompileEntry(c, body, inShapes, TargetC)
	if err != nil {
		return nil, nil, err
	}
	mKern, err := CompileEntry(c, body, inShapes, TargetMetal)
	if err != nil {
		return nil, nil, err
	}

	if err := os.WriteFile(filepath.Join(outDir, "kernel.c"), []byte(cKern.Source), 0644); err != nil {
		return nil, nil, err
	}
	if err := os.WriteFile(filepath.Join(outDir, "kernel.metal"), []byte(mKern.Source), 0644); err != nil {
		return nil, nil, err
	}

	// 1. Standalone C -O3 benchmark binary
	cBenchSrc := cKern.Source + fmt.Sprintf(`
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
int main(int argc, char** argv) {
    int iters = (argc > 3) ? atoi(argv[3]) : 100;
    float* in_buf = (float*)calloc(%d, sizeof(float));
    float* out_buf = (float*)calloc(%d, sizeof(float));
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 1;
    fread(in_buf, sizeof(float), %d, fi);
    fclose(fi);
    // warmup
    lam_kernel(in_buf, out_buf);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int it = 0; it < iters; it++) {
        lam_kernel(in_buf, out_buf);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("C_O3: iters=%%d grid_items=%d total_ms=%%.3f per_iter_ms=%%.4f items_per_sec=%%.0f\n",
           iters, elapsed_ms, elapsed_ms / iters, ((double)iters * %d) / (elapsed_ms / 1000.0));
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    fwrite(out_buf, sizeof(float), %d, fo);
    fclose(fo);
    return 0;
}
`, maxInt(1, cKern.InFloats), maxInt(1, cKern.OutFloats), cKern.InFloats, cKern.GridThreads, cKern.GridThreads, cKern.OutFloats)

	cBenchPath := filepath.Join(outDir, "bench_c.c")
	if err := os.WriteFile(cBenchPath, []byte(cBenchSrc), 0644); err != nil {
		return nil, nil, err
	}
	cCmd, err := cCompileCommand(filepath.Join(outDir, "bench_c"), cBenchPath, true)
	if err != nil {
		return nil, nil, err
	}
	if out, err := cCmd.CombinedOutput(); err != nil {
		return nil, nil, fmt.Errorf("compile bench_c failed: %v\n%s", err, string(out))
	}

	// 2. Standalone Apple Metal GPU benchmark binary
	escapedMSL := strings.ReplaceAll(mKern.Source, `\`, `\\`)
	escapedMSL = strings.ReplaceAll(escapedMSL, `"`, `\"`)
	escapedMSL = strings.ReplaceAll(escapedMSL, "\n", `\n"`+"\n"+`"`)

	mBenchSrc := fmt.Sprintf(`#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <stdio.h>
#include <stdlib.h>

static const char* kMetalSrc = "%s";

int main(int argc, char** argv) {
    @autoreleasepool {
        int iters = (argc > 3) ? atoi(argv[3]) : 100;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal GPU device available\n"); return 1; }
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc] options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error: %%s\n", [[err localizedDescription] UTF8String]); return 2; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"lam_kernel"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "Pipeline error: %%s\n", [[err localizedDescription] UTF8String]); return 3; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        size_t inBytes = %d * sizeof(float);
        size_t outBytes = %d * sizeof(float);
        id<MTLBuffer> bIn = [dev newBufferWithLength:inBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:outBytes options:MTLResourceStorageModeShared];

        FILE* fi = fopen(argv[1], "rb");
        if (!fi) return 4;
        fread([bIn contents], sizeof(float), %d, fi);
        fclose(fi);

        NSUInteger nThreads = %d;
        NSUInteger tgSize = pso.maxTotalThreadsPerThreadgroup;
        if (tgSize > nThreads) tgSize = nThreads;
        if (tgSize == 0) tgSize = 1;

        // Warmup dispatch
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bIn offset:0 atIndex:0];
            [enc setBuffer:bOut offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Timed batch dispatches encoded into command buffer(s)
        double t0 = CACurrentMediaTime();
        double gpuTimeSec = 0.0;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        for (int it = 0; it < iters; it++) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bIn offset:0 atIndex:0];
            [enc setBuffer:bOut offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        double t1 = CACurrentMediaTime();
        gpuTimeSec = cb.GPUEndTime - cb.GPUStartTime;
        double wallMs = (t1 - t0) * 1000.0;
        double gpuMs = gpuTimeSec * 1000.0;
        if (gpuMs <= 0.0) gpuMs = wallMs;

        printf("METAL_GPU (%%s): iters=%%d grid_threads=%d gpu_ms=%%.3f wall_ms=%%.3f per_iter_gpu_us=%%.2f items_per_sec=%%.0f\n",
               [[dev name] UTF8String], iters, gpuMs, wallMs, (gpuMs * 1000.0) / iters,
               ((double)iters * %d) / (gpuMs / 1000.0));

        FILE* fo = fopen(argv[2], "wb");
        if (!fo) return 5;
        fwrite([bOut contents], sizeof(float), %d, fo);
        fclose(fo);
        return 0;
    }
}
`, escapedMSL, maxInt(1, mKern.InFloats), maxInt(1, mKern.OutFloats), mKern.InFloats,
		mKern.GridThreads, mKern.GridThreads, mKern.GridThreads, mKern.OutFloats)

	mBenchPath := filepath.Join(outDir, "bench_metal.m")
	if err := os.WriteFile(mBenchPath, []byte(mBenchSrc), 0644); err != nil {
		return nil, nil, err
	}
	mCmd, err := metalCompileCommand(filepath.Join(outDir, "bench_metal"), mBenchPath)
	if err != nil {
		return nil, nil, err
	}
	if out, err := mCmd.CombinedOutput(); err != nil {
		return nil, nil, fmt.Errorf("compile bench_metal failed: %v\n%s", err, string(out))
	}

	// 3. Multi-Step Ping-Pong Time-Stepping Runners (`sim_c` & `sim_metal`) when `OutShape == InShapes[0]`!
	// Keeps static context (`in_buf[stateFloats .. InFloats-1]`) resident in both ping-pong buffers and
	// steps `bStateA <-> bStateB` entirely on GPU across `T` time steps with ZERO CPU round-trips,
	// reporting wall time, GPU time, ms/step, and MLUPS (Million Lattice Updates Per Second).
	if len(inShapes) >= 1 && mKern.OutShape.Equal(inShapes[0]) {
		stateFloats := FlatCount(inShapes[0])
		totalFloats := maxInt(1, mKern.InFloats)
		staticFloats := mKern.InFloats - stateFloats

		cSimSrc := cKern.Source + fmt.Sprintf(`
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
int main(int argc, char** argv) {
    int steps = (argc > 3) ? atoi(argv[3]) : 100;
    float* buf_a = (float*)calloc(%d, sizeof(float));
    float* buf_b = (float*)calloc(%d, sizeof(float));
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 1;
    fread(buf_a, sizeof(float), %d, fi);
    fclose(fi);
    if (%d > 0) {
        memcpy(buf_b + %d, buf_a + %d, (size_t)%d * sizeof(float));
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    float* src = buf_a;
    float* dst = buf_b;
    for (int t = 0; t < steps; t++) {
        lam_kernel(src, dst);
        float* tmp = src; src = dst; dst = tmp;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    double mlups = ((double)steps * %d) / (elapsed_ms * 1000.0);
    printf("SIM_C_O3: steps=%%d cells=%d total_ms=%%.3f ms_per_step=%%.4f MLUPS=%%.2f\n",
           steps, elapsed_ms, steps > 0 ? elapsed_ms / steps : 0.0, mlups);
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    fwrite(src, sizeof(float), %d, fo);
    fclose(fo);
    return 0;
}
`, totalFloats, totalFloats, cKern.InFloats, staticFloats, stateFloats, stateFloats, staticFloats,
			cKern.GridThreads, cKern.GridThreads, stateFloats)

		cSimPath := filepath.Join(outDir, "sim_c.c")
		if err := os.WriteFile(cSimPath, []byte(cSimSrc), 0644); err != nil {
			return nil, nil, err
		}
		csCmd, err := cCompileCommand(filepath.Join(outDir, "sim_c"), cSimPath, true)
		if err != nil {
			return nil, nil, err
		}
		if out, err := csCmd.CombinedOutput(); err != nil {
			return nil, nil, fmt.Errorf("compile sim_c failed: %v\n%s", err, string(out))
		}

		mSimSrc := fmt.Sprintf(`#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* kMetalSrc = "%s";

int main(int argc, char** argv) {
    @autoreleasepool {
        int steps = (argc > 3) ? atoi(argv[3]) : 100;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal GPU device available\n"); return 1; }
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc] options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error: %%s\n", [[err localizedDescription] UTF8String]); return 2; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"lam_kernel"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "Pipeline error: %%s\n", [[err localizedDescription] UTF8String]); return 3; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        size_t bufBytes = %d * sizeof(float);
        id<MTLBuffer> bA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];

        FILE* fi = fopen(argv[1], "rb");
        if (!fi) return 4;
        fread([bA contents], sizeof(float), %d, fi);
        fclose(fi);
        if (%d > 0) {
            memcpy(((float*)[bB contents]) + %d, ((const float*)[bA contents]) + %d, (size_t)%d * sizeof(float));
        }

        NSUInteger nThreads = %d;
        NSUInteger tgSize = pso.maxTotalThreadsPerThreadgroup;
        if (tgSize > nThreads) tgSize = nThreads;
        if (tgSize == 0) tgSize = 1;

        // Warmup dispatch (reads bA without modifying bA; writes bB[0..stateFloats-1] without touching bB static tail!)
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bB offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        double t0 = CACurrentMediaTime();
        double gpuTimeSec = 0.0;
        const int kChunk = 64;
        for (int base = 0; base < steps; base += kChunk) {
            int end = base + kChunk;
            if (end > steps) end = steps;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            for (int t = base; t < end; t++) {
                id<MTLBuffer> src = ((t & 1) == 0) ? bA : bB;
                id<MTLBuffer> dst = ((t & 1) == 0) ? bB : bA;
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:dst offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            gpuTimeSec += (cb.GPUEndTime - cb.GPUStartTime);
        }
        double t1 = CACurrentMediaTime();
        double wallMs = (t1 - t0) * 1000.0;
        double gpuMs = gpuTimeSec * 1000.0;
        if (gpuMs <= 0.0) gpuMs = wallMs;
        double mlups = ((double)steps * %d) / (gpuMs * 1000.0);

        printf("SIM_METAL_GPU (%%s): steps=%%d cells=%d gpu_ms=%%.3f wall_ms=%%.3f ms_per_step=%%.4f MLUPS=%%.2f\n",
               [[dev name] UTF8String], steps, gpuMs, wallMs, steps > 0 ? gpuMs / steps : 0.0, mlups);

        id<MTLBuffer> finalBuf = ((steps & 1) == 0) ? bA : bB;
        FILE* fo = fopen(argv[2], "wb");
        if (!fo) return 5;
        fwrite([finalBuf contents], sizeof(float), %d, fo);
        fclose(fo);
        return 0;
    }
}
`, escapedMSL, totalFloats, mKern.InFloats, staticFloats, stateFloats, stateFloats, staticFloats,
			mKern.GridThreads, mKern.GridThreads, mKern.GridThreads, stateFloats)

		mSimPath := filepath.Join(outDir, "sim_metal.m")
		if err := os.WriteFile(mSimPath, []byte(mSimSrc), 0644); err != nil {
			return nil, nil, err
		}
		msCmd, err := metalCompileCommand(filepath.Join(outDir, "sim_metal"), mSimPath)
		if err != nil {
			return nil, nil, err
		}
		if out, err := msCmd.CombinedOutput(); err != nil {
			return nil, nil, fmt.Errorf("compile sim_metal failed: %v\n%s", err, string(out))
		}
	}

	return cKern, mKern, nil
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// PipelineStage describes one stage entrypoint and repeat count inside a multi-kernel physical time step
// (e.g. "if1_vof_mules:2,if2_mom_sa_predict:1,if3_prgh_poisson:12,if4_vel_correct:1").
type PipelineStage struct {
	EntryID string
	Repeats int
}

func ParsePipelineSchedule(spec string) ([]PipelineStage, error) {
	parts := strings.Split(spec, ",")
	var stages []PipelineStage
	for _, raw := range parts {
		s := strings.TrimSpace(raw)
		if s == "" {
			continue
		}
		s = strings.TrimPrefix(s, "@")
		colon := strings.SplitN(s, ":", 2)
		name := strings.TrimSpace(colon[0])
		rep := 1
		if len(colon) == 2 {
			n, err := strconv.Atoi(strings.TrimSpace(colon[1]))
			if err != nil || n < 1 {
				return nil, fmt.Errorf("invalid repeat count in stage %q", raw)
			}
			rep = n
		}
		stages = append(stages, PipelineStage{EntryID: name, Repeats: rep})
	}
	if len(stages) == 0 {
		return nil, fmt.Errorf("empty pipeline schedule")
	}
	return stages, nil
}

type CompiledPipeline struct {
	CSource           string
	MetalSource       string
	GridThreads       int
	InFloats          int
	StateFloats       int
	DispatchesPerStep int
	UniqueKernels     int
}

// BuildPipelineBinariesFromShapes compiles a multi-stage PDE time-stepping schedule from a single .lam corpus
// into standalone C99 (-O3) and GPU-resident Apple Metal ping-pong runners (`pipe_c` and `pipe_metal`).
func BuildPipelineBinariesFromShapes(c *ast.Corpus, stages []PipelineStage, inShapes []Shape, outDir string) (*CompiledPipeline, error) {
	if len(inShapes) < 1 {
		return nil, fmt.Errorf("pipeline requires at least 1 state input shape")
	}
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return nil, err
	}
	solMap := c.SolutionMap()

	uniqueIdx := make(map[string]int)
	var uniqueEntries []string
	var stepSchedule []int
	for _, st := range stages {
		idx, ok := uniqueIdx[st.EntryID]
		if !ok {
			if _, exists := solMap[st.EntryID]; !exists {
				return nil, fmt.Errorf("stage entrypoint @%s not found in corpus", st.EntryID)
			}
			idx = len(uniqueEntries)
			uniqueIdx[st.EntryID] = idx
			uniqueEntries = append(uniqueEntries, st.EntryID)
		}
		for r := 0; r < st.Repeats; r++ {
			stepSchedule = append(stepSchedule, idx)
		}
	}

	var cBuilder, mBuilder strings.Builder
	var gridThreads, inFloats int
	stateShape := inShapes[0]
	stateFloats := FlatCount(stateShape)

	for uIdx, entryID := range uniqueEntries {
		sol := solMap[entryID]
		fnName := fmt.Sprintf("lam_stage_%d", uIdx)
		incPre := (uIdx == 0)
		ck, err := CompileEntryNamed(c, sol.Body, inShapes, TargetC, fnName, incPre)
		if err != nil {
			return nil, fmt.Errorf("C compile @%s: %w", entryID, err)
		}
		mk, err := CompileEntryNamed(c, sol.Body, inShapes, TargetMetal, fnName, incPre)
		if err != nil {
			return nil, fmt.Errorf("Metal compile @%s: %w", entryID, err)
		}
		if !mk.OutShape.Equal(stateShape) {
			return nil, fmt.Errorf("stage @%s output shape %s must match state shape %s",
				entryID, mk.OutShape.String(), stateShape.String())
		}
		if uIdx == 0 {
			gridThreads = mk.GridThreads
			inFloats = mk.InFloats
		}
		cBuilder.WriteString(fmt.Sprintf("\n// --- Stage %d: @%s ---\n", uIdx, entryID))
		cBuilder.WriteString(ck.Source)
		mBuilder.WriteString(fmt.Sprintf("\n// --- Stage %d: @%s ---\n", uIdx, entryID))
		mBuilder.WriteString(mk.Source)
	}

	cFullSrc := cBuilder.String()
	mFullSrc := mBuilder.String()
	if err := os.WriteFile(filepath.Join(outDir, "pipeline.c"), []byte(cFullSrc), 0644); err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(outDir, "pipeline.metal"), []byte(mFullSrc), 0644); err != nil {
		return nil, err
	}

	totalFloats := maxInt(1, inFloats)
	staticFloats := inFloats - stateFloats
	dispPerStep := len(stepSchedule)
	nUnique := len(uniqueEntries)

	var fnTableParts []string
	var fnNamesQuoted []string
	for uIdx := range uniqueEntries {
		fnTableParts = append(fnTableParts, fmt.Sprintf("lam_stage_%d", uIdx))
		fnNamesQuoted = append(fnNamesQuoted, fmt.Sprintf("@\"lam_stage_%d\"", uIdx))
	}
	var schedParts []string
	for _, idx := range stepSchedule {
		schedParts = append(schedParts, strconv.Itoa(idx))
	}

	// 1. Build pipe_c
	cPipeSrc := cFullSrc + fmt.Sprintf(`
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*stage_fn_t)(const float* restrict, float* restrict);
static const stage_fn_t kStages[%d] = { %s };
static const int kSchedule[%d] = { %s };

int main(int argc, char** argv) {
    int steps = (argc > 3) ? atoi(argv[3]) : 20;
    float* buf_a = (float*)calloc(%d, sizeof(float));
    float* buf_b = (float*)calloc(%d, sizeof(float));
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 1;
    fread(buf_a, sizeof(float), %d, fi);
    fclose(fi);
    if (%d > 0) {
        memcpy(buf_b + %d, buf_a + %d, (size_t)%d * sizeof(float));
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    float* src = buf_a;
    float* dst = buf_b;
    for (int t = 0; t < steps; t++) {
        for (int s = 0; s < %d; s++) {
            kStages[kSchedule[s]](src, dst);
            float* tmp = src; src = dst; dst = tmp;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    double mcups = ((double)steps * %d) / (elapsed_ms * 1000.0);
    double mdups = mcups * %d;
    printf("PIPE_C_O3: steps=%%d dispatches_per_step=%d cells=%d total_ms=%%.3f ms_per_step=%%.4f MCUPS=%%.2f MDUPS=%%.2f\n",
           steps, elapsed_ms, steps > 0 ? elapsed_ms / steps : 0.0, mcups, mdups);
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    fwrite(src, sizeof(float), %d, fo);
    fclose(fo);
    return 0;
}
`, nUnique, strings.Join(fnTableParts, ", "),
		dispPerStep, strings.Join(schedParts, ", "),
		totalFloats, totalFloats, inFloats,
		staticFloats, stateFloats, stateFloats, staticFloats,
		dispPerStep, gridThreads, dispPerStep, dispPerStep, gridThreads, stateFloats)

	cPipePath := filepath.Join(outDir, "pipe_c.c")
	if err := os.WriteFile(cPipePath, []byte(cPipeSrc), 0644); err != nil {
		return nil, err
	}
	cpCmd, err := cCompileCommand(filepath.Join(outDir, "pipe_c"), cPipePath, true)
	if err != nil {
		return nil, err
	}
	if out, err := cpCmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("compile pipe_c failed: %v\n%s", err, string(out))
	}

	// 2. Build pipe_metal
	escapedMSL := strings.ReplaceAll(mFullSrc, "\\", "\\\\")
	escapedMSL = strings.ReplaceAll(escapedMSL, "\"", "\\\"")
	escapedMSL = strings.ReplaceAll(escapedMSL, "\n", "\\n\"\n\"")

	chunkSteps := 128 / maxInt(1, dispPerStep)
	if chunkSteps < 1 {
		chunkSteps = 1
	}

	mPipeSrc := fmt.Sprintf(`#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* kMetalSrc = "%s";
static const int kSchedule[%d] = { %s };

int main(int argc, char** argv) {
    @autoreleasepool {
        int steps = (argc > 3) ? atoi(argv[3]) : 20;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal GPU device available\n"); return 1; }
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc] options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error: %%s\n", [[err localizedDescription] UTF8String]); return 2; }

        NSArray<NSString*>* fnNames = @[ %s ];
        id<MTLComputePipelineState> psos[%d];
        NSUInteger tgSizes[%d];
        NSUInteger nThreads = %d;
        for (int u = 0; u < %d; u++) {
            id<MTLFunction> fn = [lib newFunctionWithName:fnNames[u]];
            if (!fn) { fprintf(stderr, "Missing Metal function %%s\n", [fnNames[u] UTF8String]); return 3; }
            psos[u] = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!psos[u]) { fprintf(stderr, "Pipeline error: %%s\n", [[err localizedDescription] UTF8String]); return 3; }
            NSUInteger tg = psos[u].maxTotalThreadsPerThreadgroup;
            if (tg > nThreads) tg = nThreads;
            if (tg == 0) tg = 1;
            tgSizes[u] = tg;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        size_t bufBytes = %d * sizeof(float);
        id<MTLBuffer> bA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];

        FILE* fi = fopen(argv[1], "rb");
        if (!fi) return 4;
        fread([bA contents], sizeof(float), %d, fi);
        fclose(fi);
        if (%d > 0) {
            memcpy(((float*)[bB contents]) + %d, ((const float*)[bA contents]) + %d, (size_t)%d * sizeof(float));
        }

        // Warm up every unique stage PSO reading read-only bA into scratch bB[0..stateFloats-1] (leaving bA pristine!)
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            for (int u = 0; u < %d; u++) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psos[u]];
                [enc setBuffer:bA offset:0 atIndex:0];
                [enc setBuffer:bB offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSizes[u], 1, 1)];
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
        }

        double t0 = CACurrentMediaTime();
        double gpuTimeSec = 0.0;
        const int kChunkSteps = %d;
        long long dispCount = 0;
        for (int base = 0; base < steps; base += kChunkSteps) {
            int end = base + kChunkSteps;
            if (end > steps) end = steps;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            for (int t = base; t < end; t++) {
                for (int s = 0; s < %d; s++) {
                    int u = kSchedule[s];
                    id<MTLBuffer> src = ((dispCount & 1) == 0) ? bA : bB;
                    id<MTLBuffer> dst = ((dispCount & 1) == 0) ? bB : bA;
                    dispCount++;
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psos[u]];
                    [enc setBuffer:src offset:0 atIndex:0];
                    [enc setBuffer:dst offset:0 atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSizes[u], 1, 1)];
                    [enc endEncoding];
                }
            }
            [cb commit];
            [cb waitUntilCompleted];
            gpuTimeSec += (cb.GPUEndTime - cb.GPUStartTime);
        }
        double t1 = CACurrentMediaTime();
        double wallMs = (t1 - t0) * 1000.0;
        double gpuMs = gpuTimeSec * 1000.0;
        if (gpuMs <= 0.0) gpuMs = wallMs;
        double mcups = ((double)steps * %d) / (gpuMs * 1000.0);
        double mdups = mcups * %d;

        printf("PIPE_METAL_GPU (%%s): steps=%%d dispatches_per_step=%d cells=%d gpu_ms=%%.3f wall_ms=%%.3f ms_per_step=%%.4f MCUPS=%%.2f MDUPS=%%.2f\n",
               [[dev name] UTF8String], steps, gpuMs, wallMs, steps > 0 ? gpuMs / steps : 0.0, mcups, mdups);

        id<MTLBuffer> finalBuf = ((dispCount & 1) == 0) ? bA : bB;
        FILE* fo = fopen(argv[2], "wb");
        if (!fo) return 5;
        fwrite([finalBuf contents], sizeof(float), %d, fo);
        fclose(fo);
        return 0;
    }
}
`, escapedMSL, dispPerStep, strings.Join(schedParts, ", "),
		strings.Join(fnNamesQuoted, ", "), nUnique, nUnique, gridThreads, nUnique,
		totalFloats, inFloats, staticFloats, stateFloats, stateFloats, staticFloats,
		nUnique, chunkSteps, dispPerStep,
		gridThreads, dispPerStep, dispPerStep, gridThreads, stateFloats)

	mPipePath := filepath.Join(outDir, "pipe_metal.m")
	if err := os.WriteFile(mPipePath, []byte(mPipeSrc), 0644); err != nil {
		return nil, err
	}
	mpCmd, err := metalCompileCommand(filepath.Join(outDir, "pipe_metal"), mPipePath)
	if err != nil {
		return nil, err
	}
	if out, err := mpCmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("compile pipe_metal failed: %v\n%s", err, string(out))
	}

	return &CompiledPipeline{
		CSource:           cFullSrc,
		MetalSource:       mFullSrc,
		GridThreads:       gridThreads,
		InFloats:          inFloats,
		StateFloats:       stateFloats,
		DispatchesPerStep: dispPerStep,
		UniqueKernels:     nUnique,
	}, nil
}

// PrimaryItemCount computes N_primary for dynamic op normalization:
// max(1, outShape.ArrayLen) when output is KindArray, else max input KindArray length or 1.
func PrimaryItemCount(inShapes []Shape, outShape Shape) int {
	if outShape.Kind == KindArray && outShape.ArrayLen > 0 {
		return outShape.ArrayLen
	}
	maxLen := 1
	var walk func(s Shape)
	walk = func(s Shape) {
		switch s.Kind {
		case KindArray:
			if s.ArrayLen > maxLen {
				maxLen = s.ArrayLen
			}
		case KindPair:
			walk(*s.Left)
			walk(*s.Right)
		}
	}
	for _, sh := range inShapes {
		walk(sh)
	}
	return maxLen
}

// EntryDynamicStat records hardware-aligned dynamic weighted op cost W_dyn(@e) for an entrypoint.
type EntryDynamicStat struct {
	ProblemID      string
	TestsEvaluated int
	MeanRawOps     float64
	MeanPrimaryN   float64
	WDyn           float64 // weighted ops / primary item, averaged across problem tests
}

// CorpusDynamicReport aggregates per-entrypoint W_dyn(@e) and W_dyn_total across a problem suite.
type CorpusDynamicReport struct {
	Entries   []EntryDynamicStat
	ByProblem map[string]EntryDynamicStat
	WDynTotal float64
}

// ComputeDynamicCosts evaluates each solved entrypoint across all tests in probs using VM dynamic op accounting.
func ComputeDynamicCosts(c *ast.Corpus, probs []LamProblem) (*CorpusDynamicReport, error) {
	if c == nil {
		return nil, fmt.Errorf("nil corpus")
	}
	InitLamPrimitives()
	if err := c.ValidateAndSortDAG(); err != nil {
		return nil, err
	}
	solMap := c.SolutionMap()
	rep := &CorpusDynamicReport{
		ByProblem: make(map[string]EntryDynamicStat, len(probs)),
	}
	for _, p := range probs {
		sol, hasSol := solMap[p.ID]
		if !hasSol || len(p.Tests) == 0 {
			continue
		}
		var sumWDyn, sumRaw, sumN float64
		for tIdx, tc := range p.Tests {
			inVals := make([]Value, len(tc.In))
			inShapes := make([]Shape, len(tc.In))
			for i, rawIn := range tc.In {
				iv, err := ParseJSONValue(rawIn)
				if err != nil {
					return nil, fmt.Errorf("@%s test #%d input %d: %w", p.ID, tIdx+1, i, err)
				}
				inVals[i] = iv
				inShapes[i] = iv.Shape
			}
			vm := NewVM(c)
			vm.Stack = append(vm.Stack, inVals...)
			if err := vm.EvalNodes(sol.Body); err != nil {
				return nil, fmt.Errorf("@%s test #%d: %w", p.ID, tIdx+1, err)
			}
			if len(vm.Stack) != 1 {
				return nil, fmt.Errorf("@%s test #%d: expected 1 output item, got %d", p.ID, tIdx+1, len(vm.Stack))
			}
			outVal := vm.Stack[0]
			nPrim := PrimaryItemCount(inShapes, outVal.Shape)
			rawOps := vm.DynamicOpCost()
			sumRaw += rawOps
			sumN += float64(nPrim)
			sumWDyn += rawOps / float64(nPrim)
		}
		nt := float64(len(p.Tests))
		st := EntryDynamicStat{
			ProblemID:      p.ID,
			TestsEvaluated: len(p.Tests),
			MeanRawOps:     sumRaw / nt,
			MeanPrimaryN:   sumN / nt,
			WDyn:           sumWDyn / nt,
		}
		rep.Entries = append(rep.Entries, st)
		rep.ByProblem[p.ID] = st
		rep.WDynTotal += st.WDyn
	}
	return rep, nil
}
