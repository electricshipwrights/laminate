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

// HasMetalDevice reports whether a live Apple Metal GPU device is accessible at runtime on this host.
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

// ParseJSONValue decodes an untyped Laminate Value from raw JSON (used by unit tests without a target Shape).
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
			i32, err := jsonNumberToI32(f)
			if err != nil {
				return Value{}, err
			}
			return IntVal(i32), nil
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

// VerifyLamCorpus verifies `kernel` entrypoints against `probs` using the selected backend (`vm`, `c`, `metal`, `both`, or `all`).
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
	kernMap := c.KernelMap()
	led := c.ComputeLedger()

	var results []LamResult
	var firstErr error
	runVM := backend == "vm" || backend == "both" || backend == "all"
	runC := backend == "c" || backend == "both" || backend == "all"
	runMetal := backend == "metal" || backend == "all"

	matchedProblems := 0
	for _, p := range probs {
		kd, hasKern := kernMap[p.ID]
		if !hasKern {
			msg := fmt.Sprintf("missing kernel %s", p.ID)
			results = append(results, LamResult{ProblemID: p.ID, Total: len(p.Tests), Error: msg})
			if firstErr == nil {
				firstErr = fmt.Errorf("%s", msg)
			}
			continue
		}
		matchedProblems++

		res := LamResult{
			ProblemID: p.ID,
			Total:     len(p.Tests),
			LStatic:   ast.UnitsToScore(led.EntryUnitsByID[p.ID]),
		}
		if len(p.Tests) == 0 {
			res.Error = "problem has no test fixtures (empty \"tests\": [])"
			if firstErr == nil {
				firstErr = fmt.Errorf("kernel %s: %s", p.ID, res.Error)
			}
			results = append(results, res)
			continue
		}

		for tIdx, tc := range p.Tests {
			if tc.Out == nil {
				res.Error = fmt.Sprintf("test #%d: missing expected \"out\" field in test fixture (use \"out\": [] for W_dyn-only probes)", tIdx+1)
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			inVals, inShapes, wantVal, outShape, err := SpecializeKernelFromJSON(c, kd, tc.In, tc.Out)
			if err != nil {
				res.Error = fmt.Sprintf("test #%d: %v", tIdx+1, err)
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}

			var vmVal, cVal, metalVal Value
			if runVM {
				vm := NewVM(c)
				vmVal, err = vm.EvalKernel(kd, inVals)
				if err == nil && !vmVal.Shape.Equal(outShape) {
					err = fmt.Errorf("kernel %s declared return type %s, but VM produced %s",
						kd.Selector, outShape.String(), vmVal.Shape.String())
				}
				if err != nil {
					res.Error = fmt.Sprintf("test #%d (vm): %v", tIdx+1, err)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}

			if runC {
				cVal, err = EvalCompiledCKernel(c, kd, inVals, outShape)
				if err != nil {
					res.Error = fmt.Sprintf("test #%d (c): %v", tIdx+1, err)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			} else {
				if _, cErr := CompileKernel(c, kd, inShapes, outShape, TargetC); cErr != nil {
					res.Error = fmt.Sprintf("test #%d: VM ran but C compiler rejected shape: %v", tIdx+1, cErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}

			if runMetal {
				metalVal, err = EvalCompiledMetalKernel(c, kd, inVals, outShape)
				if err != nil {
					res.Error = fmt.Sprintf("test #%d (metal): %v", tIdx+1, err)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			} else {
				if _, mErr := CompileKernel(c, kd, inShapes, outShape, TargetMetal); mErr != nil {
					res.Error = fmt.Sprintf("test #%d: Metal compiler rejected shape: %v", tIdx+1, mErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}

			hasExpectedOut := !IsPlaceholderOutJSON(tc.Out)
			if hasExpectedOut && runVM && !ValuesApproxEqual(vmVal, wantVal, 1.5e-4, 1.5e-4) {
				res.Error = fmt.Sprintf("test #%d (vm): expected %s, got %s",
					tIdx+1, wantVal.String(), vmVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			if hasExpectedOut && runC && !ValuesApproxEqual(cVal, wantVal, 1.5e-4, 1.5e-4) {
				res.Error = fmt.Sprintf("test #%d (c): expected %s, got %s",
					tIdx+1, wantVal.String(), cVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			if hasExpectedOut && runMetal && !ValuesApproxEqual(metalVal, wantVal, 1.5e-4, 1.5e-4) {
				res.Error = fmt.Sprintf("test #%d (metal): expected %s, got %s",
					tIdx+1, wantVal.String(), metalVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			if runVM && runC && !ValuesApproxEqual(cVal, vmVal, 1e-5, 1e-5) {
				res.Error = fmt.Sprintf("test #%d (vm vs c mismatch): vm=%s, c=%s",
					tIdx+1, vmVal.String(), cVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			if runVM && runMetal && !ValuesApproxEqual(metalVal, vmVal, 2e-5, 2e-5) {
				res.Error = fmt.Sprintf("test #%d (vm vs metal mismatch): vm=%s, metal=%s",
					tIdx+1, vmVal.String(), metalVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			res.Passed++
		}
		results = append(results, res)
	}
	if requireAll || (matchedProblems == 0 && len(c.Kernels) > 0) {
		untested, uErr := CheckUntestedCorpusKernels(c, probs)
		results = append(results, untested...)
		if firstErr == nil && uErr != nil {
			firstErr = uErr
		}
	}
	if matchedProblems == 0 && firstErr == nil && (len(probs) > 0 || len(c.Kernels) > 0) {
		firstErr = fmt.Errorf("no problems in suite matched any corpus kernel")
	}
	return results, firstErr
}

// CheckUntestedCorpusKernels reports every non-AD `kernel` in `c` that has no matching problem entry in `probs`
// (exempting `lam grad`-generated VJP, Fwd, and Bwd kernels).
func CheckUntestedCorpusKernels(c *ast.Corpus, probs []LamProblem) ([]LamResult, error) {
	probSet := make(map[string]bool, len(probs))
	for _, p := range probs {
		probSet[p.ID] = true
	}
	var out []LamResult
	var firstErr error
	for _, kd := range c.Kernels {
		if probSet[kd.Selector] || ast.IsGeneratedADKernel(c, kd) {
			continue
		}
		msg := fmt.Sprintf("kernel %s has no matching problem in suite", kd.Selector)
		out = append(out, LamResult{ProblemID: kd.Selector, Error: msg})
		if firstErr == nil {
			firstErr = fmt.Errorf("%s", msg)
		}
	}
	return out, firstErr
}

func writeFloat32File(path string, data []float32) error {
	buf := make([]byte, len(data)*4)
	for i, f := range data {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(f))
	}
	return os.WriteFile(path, buf, 0644)
}

func readFloat32File(path string, count int) ([]float32, error) {
	if count == 0 {
		return nil, nil
	}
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

func writeUint32File(path string, data []uint32) error {
	buf := make([]byte, len(data)*4)
	for i, w := range data {
		binary.LittleEndian.PutUint32(buf[i*4:], w)
	}
	return os.WriteFile(path, buf, 0644)
}

func readUint32File(path string, count int) ([]uint32, error) {
	if count == 0 {
		return nil, nil
	}
	buf, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(buf) != count*4 {
		return nil, fmt.Errorf("expected %d bytes, got %d", count*4, len(buf))
	}
	out := make([]uint32, count)
	for i := 0; i < count; i++ {
		out[i] = binary.LittleEndian.Uint32(buf[i*4:])
	}
	return out, nil
}

func runCompiledCKernel(ck *CompiledKernel, inVals []Value) (Value, error) {
	var inWords []uint32
	for _, v := range inVals {
		FlattenABIWords(v, &inWords)
	}
	tmpDir, err := os.MkdirTemp("", "lam_c_*")
	if err != nil {
		return Value{}, err
	}
	defer os.RemoveAll(tmpDir)

	inPath := filepath.Join(tmpDir, "in.bin")
	outPath := filepath.Join(tmpDir, "out.bin")
	if err := writeUint32File(inPath, inWords); err != nil {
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
    if (%d > 0) fread(in_buf, sizeof(float), %d, fi);
    fclose(fi);
    %s(in_buf, out_buf);
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    if (%d > 0) fwrite(out_buf, sizeof(float), %d, fo);
    fclose(fo);
    return 0;
}
`, maxInt(1, ck.InFloats), maxInt(1, ck.OutFloats), ck.InFloats, ck.InFloats, ck.FnName, ck.OutFloats, ck.OutFloats)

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
	outWords, err := readUint32File(outPath, ck.OutFloats)
	if err != nil {
		return Value{}, err
	}
	off := 0
	return UnflattenABIWords(ck.OutShape, outWords, &off), nil
}

func runCompiledMetalKernel(mKern *CompiledKernel, inVals []Value) (Value, error) {
	var inWords []uint32
	for _, v := range inVals {
		FlattenABIWords(v, &inWords)
	}
	tmpDir, err := os.MkdirTemp("", "lam_mtl_*")
	if err != nil {
		return Value{}, err
	}
	defer os.RemoveAll(tmpDir)

	inPath := filepath.Join(tmpDir, "in.bin")
	outPath := filepath.Join(tmpDir, "out.bin")
	if err := writeUint32File(inPath, inWords); err != nil {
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
        id<MTLFunction> fn = [lib newFunctionWithName:@"%s"];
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
`, escapedMSL, mKern.FnName, maxInt(1, mKern.InFloats), maxInt(1, mKern.OutFloats), mKern.InFloats, mKern.InFloats, maxInt(1, mKern.GridThreads), mKern.OutFloats, mKern.OutFloats)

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
	outWords, err := readUint32File(outPath, mKern.OutFloats)
	if err != nil {
		return Value{}, err
	}
	off := 0
	return UnflattenABIWords(mKern.OutShape, outWords, &off), nil
}

// EvalCompiledCKernel compiles `kd` to C99 (-O3), runs it on `inVals`, and returns the unflattened output Value.
func EvalCompiledCKernel(c *ast.Corpus, kd ast.KernelDecl, inVals []Value, expectedOut Shape) (Value, error) {
	inShapes := make([]Shape, len(inVals))
	for i, v := range inVals {
		inShapes[i] = v.Shape
	}
	ck, err := CompileKernel(c, kd, inShapes, expectedOut, TargetC)
	if err != nil {
		return Value{}, err
	}
	return runCompiledCKernel(ck, inVals)
}

// EvalCompiledCMethod compiles `md` to C99 (-O3) and executes it on `inVals`.
func EvalCompiledCMethod(c *ast.Corpus, md ast.MethodDecl, inVals []Value) (Value, error) {
	inShapes := make([]Shape, len(inVals))
	for i, v := range inVals {
		inShapes[i] = v.Shape
	}
	ck, err := CompileMethod(c, md, inShapes, TargetC)
	if err != nil {
		return Value{}, err
	}
	return runCompiledCKernel(ck, inVals)
}

// EvalCompiledCBody compiles a standalone `ast.Body` with named parameters to C99 (-O3) and executes it on `inVals`.
func EvalCompiledCBody(c *ast.Corpus, body ast.Body, paramNames []string, inVals []Value) (Value, error) {
	inShapes := make([]Shape, len(inVals))
	for i, v := range inVals {
		inShapes[i] = v.Shape
	}
	ck, err := CompileBodyWithParams(c, body, paramNames, inShapes, TargetC)
	if err != nil {
		return Value{}, err
	}
	return runCompiledCKernel(ck, inVals)
}

// EvalCompiledMetalKernel compiles `kd` to Apple Metal MSL (fastMathEnabled = NO), runs on GPU, and returns the output Value.
func EvalCompiledMetalKernel(c *ast.Corpus, kd ast.KernelDecl, inVals []Value, expectedOut Shape) (Value, error) {
	inShapes := make([]Shape, len(inVals))
	for i, v := range inVals {
		inShapes[i] = v.Shape
	}
	mk, err := CompileKernel(c, kd, inShapes, expectedOut, TargetMetal)
	if err != nil {
		return Value{}, err
	}
	return runCompiledMetalKernel(mk, inVals)
}

// BuildBenchmarkBinaries compiles a `KernelDecl` specialized for `inShapes`/`outShape` into standalone C99 and Metal benchmark runners.
func BuildBenchmarkBinaries(c *ast.Corpus, kd ast.KernelDecl, inVals []Value, outShape Shape, outDir string) (*CompiledKernel, *CompiledKernel, error) {
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return nil, nil, err
	}
	inShapes := make([]Shape, len(inVals))
	var inWords []uint32
	for i, v := range inVals {
		inShapes[i] = v.Shape
		FlattenABIWords(v, &inWords)
	}
	if err := writeUint32File(filepath.Join(outDir, "input.bin"), inWords); err != nil {
		return nil, nil, err
	}
	return buildBenchmarkBinariesInternal(c, kd, inShapes, outShape, outDir, false)
}

func BuildBenchmarkBinariesFromShapes(c *ast.Corpus, kd ast.KernelDecl, inShapes []Shape, outShape Shape, outDir string) (*CompiledKernel, *CompiledKernel, error) {
	return buildBenchmarkBinariesInternal(c, kd, inShapes, outShape, outDir, true)
}

// SynthBenchInput builds the synthetic `input.bin` contents used when a benchmark is compiled from shapes
// alone (`lam compile -dims` / `-resize-arrays`). Values are typed per ABI slot: float slots get a small
// repeating non-zero pattern, `i32` slots get 1 and `bool` slots get true, so no slot holds a value its type
// cannot represent. Integer inputs that must satisfy a relation (lattice dims whose product is the array
// length, indices, counts) cannot be guessed: see ShapesHaveNonFloatLeaves.
func SynthBenchInput(inShapes []Shape) []float32 {
	var out []float32
	var fill func(s Shape)
	fill = func(s Shape) {
		switch s.Kind {
		case KindFloat:
			out = append(out, float32((len(out)%17)+1)*0.125)
		case KindInt, KindBool:
			out = append(out, 1)
		case KindPair:
			fill(*s.Left)
			fill(*s.Right)
		case KindShape:
			for _, sl := range s.SlotShapes {
				fill(sl)
			}
		case KindArray:
			for i := 0; i < s.ArrayLen; i++ {
				fill(*s.Elem)
			}
		}
	}
	for _, s := range inShapes {
		fill(s)
	}
	return out
}

// factor3DLattice factors `n >= 1` into balanced positive integers `(nx, ny, nz)` with `nx * ny * nz == n`
// so synthetic `-dims` benchmark inputs satisfy 3D stencil `shift3d:by:` dimension checks without trapping.
func factor3DLattice(n int) (int32, int32, int32) {
	if n <= 1 {
		return 1, 1, 1
	}
	bestX, bestY, bestZ := n, 1, 1
	bestSpan := n - 1
	cbrt := int(math.Round(math.Cbrt(float64(n))))
	if cbrt < 1 {
		cbrt = 1
	}
	limitX := cbrt * 4
	if limitX > n {
		limitX = n
	}
	for x := 1; x <= limitX; x++ {
		if n%x != 0 {
			continue
		}
		rem := n / x
		sqrtR := int(math.Sqrt(float64(rem)))
		for y := sqrtR; y >= 1; y-- {
			if rem%y == 0 {
				z := rem / y
				mn, mx := x, x
				if y < mn {
					mn = y
				}
				if z < mn {
					mn = z
				}
				if y > mx {
					mx = y
				}
				if z > mx {
					mx = z
				}
				if mx-mn < bestSpan {
					bestSpan = mx - mn
					bestX, bestY, bestZ = x, y, z
				}
				break
			}
		}
	}
	return int32(bestX), int32(bestY), int32(bestZ)
}

func isI32TripleShape(s Shape) bool {
	return s.Kind == KindPair && s.Left.Kind == KindInt &&
		s.Right.Kind == KindPair && s.Right.Left.Kind == KindInt && s.Right.Right.Kind == KindInt
}

// SynthBenchInputWords builds bit-exact 32-bit ABI words for synthetic `-dims` / `-resize-arrays` benchmark runs,
// populating `{ i32. i32. i32 }` lattice dimension tuples with balanced factors `(nx, ny, nz)` of the primary array
// length `N` (`nx * ny * nz == N`) and keeping scalar `i32` indices within `[0, minArrayLen)`.
func SynthBenchInputWords(inShapes []Shape) []uint32 {
	primaryN := 0
	minArrLen := 0
	var scan func(s Shape)
	scan = func(s Shape) {
		switch s.Kind {
		case KindArray:
			if primaryN == 0 && s.ArrayLen > 0 {
				primaryN = s.ArrayLen
			}
			if s.ArrayLen > 0 && (minArrLen == 0 || s.ArrayLen < minArrLen) {
				minArrLen = s.ArrayLen
			}
			scan(*s.Elem)
		case KindPair:
			scan(*s.Left)
			scan(*s.Right)
		case KindShape:
			for _, sl := range s.SlotShapes {
				scan(sl)
			}
		}
	}
	for _, s := range inShapes {
		scan(s)
	}
	defaultI32 := uint32(1)
	if minArrLen == 1 {
		defaultI32 = 0
	}

	var out []uint32
	var fill func(s Shape)
	fill = func(s Shape) {
		if primaryN > 0 && isI32TripleShape(s) {
			nx, ny, nz := factor3DLattice(primaryN)
			out = append(out, uint32(nx), uint32(ny), uint32(nz))
			return
		}
		switch s.Kind {
		case KindFloat:
			f := float32((len(out)%17)+1) * 0.125
			out = append(out, math.Float32bits(f))
		case KindInt:
			out = append(out, defaultI32)
		case KindBool:
			out = append(out, 1)
		case KindPair:
			fill(*s.Left)
			fill(*s.Right)
		case KindShape:
			for _, sl := range s.SlotShapes {
				fill(sl)
			}
		case KindArray:
			for i := 0; i < s.ArrayLen; i++ {
				fill(*s.Elem)
			}
		}
	}
	for _, s := range inShapes {
		fill(s)
	}
	return out
}

// ShapesHaveNonFloatLeaves reports whether any input carries `i32` or `bool` data, for which synthetic
// benchmark input is only a placeholder.
func ShapesHaveNonFloatLeaves(shapes []Shape) bool {
	var has func(s Shape) bool
	has = func(s Shape) bool {
		switch s.Kind {
		case KindInt, KindBool:
			return true
		case KindPair:
			return has(*s.Left) || has(*s.Right)
		case KindShape:
			for _, sl := range s.SlotShapes {
				if has(sl) {
					return true
				}
			}
		case KindArray:
			return has(*s.Elem)
		}
		return false
	}
	for _, s := range shapes {
		if has(s) {
			return true
		}
	}
	return false
}

func buildBenchmarkBinariesInternal(c *ast.Corpus, kd ast.KernelDecl, inShapes []Shape, outShape Shape, outDir string, writeSynthInput bool) (*CompiledKernel, *CompiledKernel, error) {
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return nil, nil, err
	}

	cKern, err := CompileKernel(c, kd, inShapes, outShape, TargetC)
	if err != nil {
		return nil, nil, err
	}

	// Always write a fresh matching `input.bin` on `-dims` / `-resize-arrays` builds so a previous
	// kernel's `input.bin` in a shared `-out` directory is never reused with mismatched length/layout.
	inBinPath := filepath.Join(outDir, "input.bin")
	needSynth := writeSynthInput
	if !needSynth {
		if st, statErr := os.Stat(inBinPath); os.IsNotExist(statErr) || (statErr == nil && int(st.Size()) != cKern.InFloats*4) {
			needSynth = true
		}
	}
	if needSynth {
		synth := SynthBenchInputWords(cKern.InShapes)
		if len(synth) == 0 {
			synth = []uint32{0}
		}
		if err := writeUint32File(inBinPath, synth); err != nil {
			return nil, nil, err
		}
	}

	if err := os.WriteFile(filepath.Join(outDir, "kernel.c"), []byte(cKern.Source), 0644); err != nil {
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
    if (%d > 0) fread(in_buf, sizeof(float), %d, fi);
    fclose(fi);
    %s(in_buf, out_buf);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int it = 0; it < iters; it++) {
        %s(in_buf, out_buf);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("C_O3: iters=%%d grid_items=%d total_ms=%%.3f per_iter_ms=%%.4f items_per_sec=%%.0f\n",
           iters, elapsed_ms, elapsed_ms / iters, ((double)iters * %d) / (elapsed_ms / 1000.0));
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    if (%d > 0) fwrite(out_buf, sizeof(float), %d, fo);
    fclose(fo);
    return 0;
}
`, maxInt(1, cKern.InFloats), maxInt(1, cKern.OutFloats), cKern.InFloats, cKern.InFloats,
		cKern.FnName, cKern.FnName, cKern.GridThreads, cKern.GridThreads, cKern.OutFloats, cKern.OutFloats)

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
	mKern, err := CompileKernel(c, kd, inShapes, outShape, TargetMetal)
	if err != nil {
		return cKern, nil, err
	}
	if err := os.WriteFile(filepath.Join(outDir, "kernel.metal"), []byte(mKern.Source), 0644); err != nil {
		return cKern, nil, err
	}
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
        id<MTLFunction> fn = [lib newFunctionWithName:@"%s"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "Pipeline error: %%s\n", [[err localizedDescription] UTF8String]); return 3; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        size_t inBytes = %d * sizeof(float);
        size_t outBytes = %d * sizeof(float);
        id<MTLBuffer> bIn = [dev newBufferWithLength:inBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:outBytes options:MTLResourceStorageModeShared];

        FILE* fi = fopen(argv[1], "rb");
        if (!fi) return 4;
        if (%d > 0) fread([bIn contents], sizeof(float), %d, fi);
        fclose(fi);

        NSUInteger nThreads = %d;
        NSUInteger tgSize = pso.maxTotalThreadsPerThreadgroup;
        if (tgSize > nThreads) tgSize = nThreads;
        if (tgSize == 0) tgSize = 1;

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
        if (%d > 0) fwrite([bOut contents], sizeof(float), %d, fo);
        fclose(fo);
        return 0;
    }
}
`, escapedMSL, mKern.FnName, maxInt(1, mKern.InFloats), maxInt(1, mKern.OutFloats),
		mKern.InFloats, mKern.InFloats, maxInt(1, mKern.GridThreads), mKern.GridThreads, mKern.GridThreads, mKern.OutFloats, mKern.OutFloats)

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

	// 3. Multi-Step Ping-Pong Runners (`sim_c` & `sim_metal`) when `OutShape == InShapes[0]`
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
        %s(src, dst);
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
			cKern.FnName, cKern.GridThreads, cKern.GridThreads, stateFloats)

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
        id<MTLFunction> fn = [lib newFunctionWithName:@"%s"];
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
`, escapedMSL, mKern.FnName, totalFloats, mKern.InFloats, staticFloats, stateFloats, stateFloats, staticFloats,
			maxInt(1, mKern.GridThreads), mKern.GridThreads, mKern.GridThreads, stateFloats)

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

// PipelineStage describes one `kernel` selector and repeat count inside a multi-stage schedule
// (`lam pipeline -schedule "stageA:=1,stageB:=4"`, using `=` before the repeat count so keyword colons never collide).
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
		rep := 1
		name := s
		if eqIdx := strings.LastIndexByte(s, '='); eqIdx >= 0 {
			name = strings.TrimSpace(s[:eqIdx])
			n, err := strconv.Atoi(strings.TrimSpace(s[eqIdx+1:]))
			if name == "" || err != nil || n < 1 {
				return nil, fmt.Errorf("invalid repeat count in stage %q (expected 'selector=count', e.g. 'stageA:=2')", raw)
			}
			rep = n
		} else if colonIdx := strings.LastIndexByte(s, ':'); colonIdx >= 0 && colonIdx+1 < len(s) {
			if _, numAfterColon := strconv.Atoi(strings.TrimSpace(s[colonIdx+1:])); numAfterColon == nil {
				return nil, fmt.Errorf("invalid stage %q in -schedule: use '=' before repeat count so keyword colons do not collide (e.g. 'stageA:=2')", raw)
			}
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

// BuildPipelineBinariesFromShapes compiles a multi-stage PDE schedule from a `.lam` corpus into `pipe_c` and `pipe_metal`.
func BuildPipelineBinariesFromShapes(c *ast.Corpus, stages []PipelineStage, inShapes []Shape, outDir string) (*CompiledPipeline, error) {
	if len(inShapes) < 1 {
		return nil, fmt.Errorf("pipeline requires at least 1 state input shape")
	}
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return nil, err
	}
	kernMap := c.KernelMap()

	uniqueIdx := make(map[string]int)
	var uniqueEntries []string
	var stepSchedule []int
	for _, st := range stages {
		idx, ok := uniqueIdx[st.EntryID]
		if !ok {
			if _, exists := kernMap[st.EntryID]; !exists {
				return nil, fmt.Errorf("stage kernel %q not found in corpus", st.EntryID)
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
		kd := kernMap[entryID]
		fnName := fmt.Sprintf("lam_stage_%d", uIdx)
		incPre := (uIdx == 0)
		ck, err := CompileKernelNamed(c, kd, inShapes, stateShape, TargetC, fnName, incPre)
		if err != nil {
			return nil, fmt.Errorf("C compile %s: %w", entryID, err)
		}
		mk, err := CompileKernelNamed(c, kd, inShapes, stateShape, TargetMetal, fnName, incPre)
		if err != nil {
			return nil, fmt.Errorf("Metal compile %s: %w", entryID, err)
		}
		if uIdx == 0 {
			gridThreads = mk.GridThreads
			inFloats = mk.InFloats
		}
		cBuilder.WriteString(fmt.Sprintf("\n// --- Stage %d: %s ---\n", uIdx, entryID))
		cBuilder.WriteString(ck.Source)
		mBuilder.WriteString(fmt.Sprintf("\n// --- Stage %d: %s ---\n", uIdx, entryID))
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
		strings.Join(fnNamesQuoted, ", "), nUnique, nUnique, maxInt(1, gridThreads), nUnique,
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

// PrimaryItemCount computes N_primary for dynamic op normalization (`W_dyn`):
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
		case KindShape:
			for _, sl := range s.SlotShapes {
				walk(sl)
			}
		}
	}
	for _, sh := range inShapes {
		walk(sh)
	}
	return maxLen
}

// EntryDynamicStat records hardware-aligned dynamic weighted op cost W_dyn for a kernel entrypoint.
type EntryDynamicStat struct {
	ProblemID      string
	TestsEvaluated int
	MeanRawOps     float64
	MeanPrimaryN   float64
	WDyn           float64
}

// CorpusDynamicReport aggregates per-kernel W_dyn and W_dyn_total across a problem suite.
type CorpusDynamicReport struct {
	Entries   []EntryDynamicStat
	ByProblem map[string]EntryDynamicStat
	WDynTotal float64
}

// ComputeDynamicCosts evaluates each solved kernel across all tests in `probs` using VM dynamic op accounting.
func ComputeDynamicCosts(c *ast.Corpus, probs []LamProblem) (*CorpusDynamicReport, error) {
	if c == nil {
		return nil, fmt.Errorf("nil corpus")
	}
	InitLamPrimitives()
	if err := c.ValidateAndSortDAG(); err != nil {
		return nil, err
	}
	kernMap := c.KernelMap()
	rep := &CorpusDynamicReport{
		ByProblem: make(map[string]EntryDynamicStat, len(probs)),
	}
	var firstErr error
	for _, p := range probs {
		kd, hasKern := kernMap[p.ID]
		if !hasKern || len(p.Tests) == 0 {
			continue
		}
		var sumWDyn, sumRaw, sumN float64
		var probErr error
		for tIdx, tc := range p.Tests {
			inVals, inShapes, _, _, err := SpecializeKernelFromJSON(c, kd, tc.In, tc.Out)
			if err != nil {
				probErr = fmt.Errorf("kernel %s test #%d: %w", p.ID, tIdx+1, err)
				break
			}
			vm := NewVM(c)
			outVal, err := vm.EvalKernel(kd, inVals)
			if err != nil {
				probErr = fmt.Errorf("kernel %s test #%d: %w", p.ID, tIdx+1, err)
				break
			}
			nPrim := PrimaryItemCount(inShapes, outVal.Shape)
			rawOps := vm.DynamicOpCost()
			sumRaw += rawOps
			sumN += float64(nPrim)
			sumWDyn += rawOps / float64(nPrim)
		}
		if probErr != nil {
			if firstErr == nil {
				firstErr = probErr
			}
			continue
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
	return rep, firstErr
}
