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
	_ = fastMath
	cc, sdk, err := ResolveCCompiler()
	if err != nil {
		return nil, err
	}
	var args []string
	if sdk != "" {
		args = append(args, "-isysroot", sdk)
	}
	// Step 2 (§6.1): Strict IEEE & non-contraction on both C99 oracle and c-emu (never -ffast-math).
	args = append(args, "-O3", "-ffp-contract=off")
	if runtime.GOOS == "linux" {
		args = append(args, "-pthread", "-DLAM_USE_PTHREADS")
	}
	args = append(args, "-o", binPath, srcPath, "-lm")
	return exec.Command(cc, args...), nil
}

const metalSafeCompileOptionsObjC = `        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
            #pragma clang diagnostic pop
        }
#else
        opts.fastMathEnabled = NO;
#endif`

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
	In             []any  `json:"in"`
	Out            any    `json:"out,omitempty"`
	Fault          string `json:"fault,omitempty"`
	GradSkip       bool   `json:"grad_skip,omitempty"`
	GradSkipReason string `json:"grad_skip_reason,omitempty"`
}

// DefaultG2Tol is the default relative/absolute parity tolerance (`1e-6`, G2).
const DefaultG2Tol = 1e-6

// OracleVMvsCTol is the 64-bit IEEE `double` parity tolerance between the VM and compiled C99 (`TargetC`).
const OracleVMvsCTol = 1e-13

type LamProblem struct {
	ID             string        `json:"id"`
	Title          string        `json:"title"`
	Effect         string        `json:"effect"`
	Description    string        `json:"description"`
	Tol            float64       `json:"tol,omitempty"`
	G3Budget       string        `json:"g3_budget,omitempty"`
	MaxDispatches  int           `json:"max_dispatches,omitempty"`
	MaxWDyn        float64       `json:"max_w_dyn,omitempty"`
	GradActive     []bool        `json:"grad_active,omitempty"`
	GradSkip       bool          `json:"grad_skip,omitempty"`
	GradSkipReason string        `json:"grad_skip_reason,omitempty"`
	Tests          []LamTestCase `json:"tests"`
}

type LamResult struct {
	ProblemID             string
	Passed                int
	Total                 int
	LStatic               float64
	Tol                   float64
	IsG3                  bool
	G3Budget              string
	HasPerfGate           bool
	MaxDispatches         int
	MaxWDyn               float64
	MeanDispatches        float64
	ObservedMaxDispatches int
	WDyn                  float64
	Error                 string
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
	if f, ok := parseSpecialJSONFloat(raw); ok {
		return FloatVal64(f), nil
	}
	switch v := raw.(type) {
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

// VerifyLamCorpus verifies `kernel` entrypoints against `probs` using the selected backend (`vm`, `c`, `c-emu`, `metal`, `both`, or `all`).
func VerifyLamCorpus(c *ast.Corpus, probs []LamProblem, requireAll bool, backend string) ([]LamResult, error) {
	switch backend {
	case "vm", "c", "c-emu", "metal", "both", "all":
	default:
		return nil, fmt.Errorf("invalid backend %q (expected \"vm\", \"c\", \"c-emu\", \"metal\", \"both\", or \"all\")", backend)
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
	runCEmu := backend == "c-emu" || backend == "all"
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

		if p.Tol < 0 || math.IsNaN(p.Tol) || math.IsInf(p.Tol, 0) {
			return nil, fmt.Errorf("problem %s: invalid tol %v", p.ID, p.Tol)
		}
		if p.MaxDispatches < 0 {
			return nil, fmt.Errorf("problem %s: invalid max_dispatches %d (must be >= 0)", p.ID, p.MaxDispatches)
		}
		if p.MaxWDyn < 0 || math.IsNaN(p.MaxWDyn) || math.IsInf(p.MaxWDyn, 0) {
			return nil, fmt.Errorf("problem %s: invalid max_w_dyn %v (must be finite and >= 0)", p.ID, p.MaxWDyn)
		}
		tol := p.Tol
		if tol == 0 {
			tol = DefaultG2Tol
		}
		budget := strings.TrimSpace(p.G3Budget)
		isG3 := tol > DefaultG2Tol
		if isG3 && budget == "" {
			msg := fmt.Sprintf("tol=%g exceeds G2 default (1e-6) without a non-empty \"g3_budget\" link/justification", tol)
			results = append(results, LamResult{
				ProblemID: p.ID,
				Total:     len(p.Tests),
				LStatic:   ast.UnitsToScore(led.EntryUnitsByID[p.ID]),
				Tol:       tol,
				IsG3:      true,
				Error:     msg,
			})
			if firstErr == nil {
				firstErr = fmt.Errorf("problem %s: %s", p.ID, msg)
			}
			continue
		}

		res := LamResult{
			ProblemID: p.ID,
			Total:     len(p.Tests),
			LStatic:   ast.UnitsToScore(led.EntryUnitsByID[p.ID]),
			Tol:       tol,
			IsG3:      isG3,
			G3Budget:  budget,
		}
		if len(p.Tests) == 0 {
			res.Error = "problem has no test fixtures (empty \"tests\": [])"
			if firstErr == nil {
				firstErr = fmt.Errorf("kernel %s: %s", p.ID, res.Error)
			}
			results = append(results, res)
			continue
		}

		if c.IsLay {
			if fatalErr := verifyLayProblem(c, kd, p, tol, runVM, runC, runCEmu, runMetal, &res); fatalErr != nil {
				return nil, fatalErr
			}
			if res.Error == "" && (p.MaxDispatches > 0 || p.MaxWDyn > 0) {
				checkProblemPerfBudgets(c, kd, p, &res)
			}
			if res.Error != "" && firstErr == nil {
				firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
			}
			results = append(results, res)
			continue
		}

		for tIdx, tc := range p.Tests {
			var wantFault FaultMask
			expectFault := strings.TrimSpace(tc.Fault) != ""
			if expectFault {
				var fErr error
				wantFault, fErr = ParseFaultMask(tc.Fault)
				if fErr != nil {
					return nil, fmt.Errorf("kernel %s test #%d: %w", p.ID, tIdx+1, fErr)
				}
			} else if tc.Out == nil {
				res.Error = fmt.Sprintf("test #%d: missing expected \"out\" field in test fixture (use \"out\": [] for W_dyn-only probes)", tIdx+1)
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			rawOut := tc.Out
			if expectFault {
				rawOut = nil
			}
			inVals, inShapes, wantVal, outShape, err := SpecializeKernelFromJSON(c, kd, tc.In, rawOut)
			if err != nil {
				res.Error = fmt.Sprintf("test #%d: %v", tIdx+1, err)
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}

			checkCompileOnly := func(allowExpectedCompileFault bool) string {
				checkErr := func(bLabel string, cErr error) string {
					if cErr == nil {
						return ""
					}
					if allowExpectedCompileFault {
						if fm, ok := ExtractRuntimeFault(cErr); ok && fm == wantFault {
							return ""
						}
					}
					return fmt.Sprintf("test #%d: %s compiler rejected shape: %v", tIdx+1, bLabel, cErr)
				}
				if !runC {
					if _, cErr := CompileKernel(c, kd, inShapes, outShape, TargetC); cErr != nil {
						if msg := checkErr("C", cErr); msg != "" {
							return msg
						}
					}
				}
				if !runCEmu {
					if _, ceErr := CompileKernel(c, kd, inShapes, outShape, TargetCEmu); ceErr != nil {
						if msg := checkErr("c-emu", ceErr); msg != "" {
							return msg
						}
					}
				}
				if !runMetal {
					if _, mErr := CompileKernel(c, kd, inShapes, outShape, TargetMetal); mErr != nil {
						if msg := checkErr("Metal", mErr); msg != "" {
							return msg
						}
					}
				}
				return ""
			}

			if expectFault {
				if compMsg := checkCompileOnly(true); compMsg != "" {
					res.Error = compMsg
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
				checkExpectedFault := func(bName string, val Value, bErr error) string {
					if bErr == nil {
						return fmt.Sprintf("test #%d (%s G6 fault parity): expected %s, got non-fault output %s",
							tIdx+1, bName, wantFault.String(), val.String())
					}
					gotFault, ok := ExtractRuntimeFault(bErr)
					if !ok {
						return fmt.Sprintf("test #%d (%s G6 fault parity): expected %s, got non-fault error: %v",
							tIdx+1, bName, wantFault.String(), bErr)
					}
					if gotFault != wantFault {
						return fmt.Sprintf("test #%d (%s G6 fault parity): expected %s, got %s",
							tIdx+1, bName, wantFault.String(), gotFault.String())
					}
					return ""
				}
				if runVM {
					vm := NewVM(c)
					v, bErr := vm.EvalKernel(kd, inVals)
					if msg := checkExpectedFault("vm", v, bErr); msg != "" {
						res.Error = msg
						if firstErr == nil {
							firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
						}
						break
					}
				}
				if runC {
					v, bErr := EvalCompiledCKernel(c, kd, inVals, outShape)
					if msg := checkExpectedFault("c", v, bErr); msg != "" {
						res.Error = msg
						if firstErr == nil {
							firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
						}
						break
					}
				}
				if runCEmu {
					v, bErr := EvalCompiledCEmuKernel(c, kd, inVals, outShape)
					if msg := checkExpectedFault("c-emu", v, bErr); msg != "" {
						res.Error = msg
						if firstErr == nil {
							firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
						}
						break
					}
				}
				if runMetal {
					v, bErr := EvalCompiledMetalKernel(c, kd, inVals, outShape)
					if msg := checkExpectedFault("metal", v, bErr); msg != "" {
						res.Error = msg
						if firstErr == nil {
							firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
						}
						break
					}
				}
				res.Passed++
				continue
			}

			var vmVal, cVal, cEmuVal, metalVal Value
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
			}

			if compMsg := checkCompileOnly(false); compMsg != "" {
				res.Error = compMsg
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}

			formatSplitBackendFault := func(bName string, bErr error) string {
				if fm, ok := ExtractRuntimeFault(bErr); ok && runC && (fm&(FaultNonFinite|FaultDivZero)) != 0 {
					return fmt.Sprintf("test #%d (%s G6 fault parity): raised %s while 64-bit C oracle succeeded — check for missing 'f64' widening on cancellation or f32 overflow (%v)",
						tIdx+1, bName, fm.String(), bErr)
				}
				return fmt.Sprintf("test #%d (%s): %v", tIdx+1, bName, bErr)
			}

			if runCEmu {
				cEmuVal, err = EvalCompiledCEmuKernel(c, kd, inVals, outShape)
				if err != nil {
					res.Error = formatSplitBackendFault("c-emu", err)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}

			if runMetal {
				metalVal, err = EvalCompiledMetalKernel(c, kd, inVals, outShape)
				if err != nil {
					res.Error = formatSplitBackendFault("metal", err)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}

			hasExpectedOut := !IsPlaceholderOutJSON(tc.Out)
			if hasExpectedOut && runVM && !ValuesApproxEqual(vmVal, wantVal, tol, tol) {
				res.Error = fmt.Sprintf("test #%d (vm, tol=%g): expected %s, got %s",
					tIdx+1, tol, wantVal.String(), vmVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			if hasExpectedOut && runC && !ValuesApproxEqual(cVal, wantVal, tol, tol) {
				res.Error = fmt.Sprintf("test #%d (c, tol=%g): expected %s, got %s",
					tIdx+1, tol, wantVal.String(), cVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			oracleTol := math.Min(OracleVMvsCTol, tol)
			if tol > DefaultG2Tol {
				oracleTol = OracleVMvsCTol * (tol / DefaultG2Tol)
			}
			if runVM && runC && !ValuesApproxEqual(cVal, vmVal, oracleTol, oracleTol) {
				res.Error = fmt.Sprintf("test #%d (vm vs c 64-bit oracle mismatch > %g): vm=%s, c=%s",
					tIdx+1, oracleTol, vmVal.String(), cVal.String())
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			if runCEmu {
				hasRef := hasExpectedOut
				refVal := wantVal
				refLabel := "expected"
				if runC {
					hasRef = true
					refVal = cVal
					refLabel = "64-bit C oracle"
				} else if runVM {
					hasRef = true
					refVal = vmVal
					refLabel = "VM oracle"
				}
				if (hasRef && !ValuesApproxEqual(cEmuVal, refVal, tol, tol)) ||
					(hasExpectedOut && !ValuesApproxEqual(cEmuVal, wantVal, tol, tol)) {
					res.Error = fmt.Sprintf("test #%d (c-emu vs %s, tol=%g): ref=%s, c-emu=%s",
						tIdx+1, refLabel, tol, refVal.String(), cEmuVal.String())
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}
			if runMetal {
				hasRef := hasExpectedOut
				refVal := wantVal
				refLabel := "expected"
				if runC {
					hasRef = true
					refVal = cVal
					refLabel = "64-bit C oracle"
				} else if runVM {
					hasRef = true
					refVal = vmVal
					refLabel = "VM oracle"
				}
				if (hasRef && !ValuesApproxEqual(metalVal, refVal, tol, tol)) ||
					(hasExpectedOut && !ValuesApproxEqual(metalVal, wantVal, tol, tol)) {
					res.Error = fmt.Sprintf("test #%d (metal vs %s, tol=%g): ref=%s, metal=%s",
						tIdx+1, refLabel, tol, refVal.String(), metalVal.String())
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}
			res.Passed++
		}
		if res.Error == "" && (p.MaxDispatches > 0 || p.MaxWDyn > 0) {
			checkProblemPerfBudgets(c, kd, p, &res)
			if res.Error != "" && firstErr == nil {
				firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
			}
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
func checkProblemPerfBudgets(c *ast.Corpus, kd ast.KernelDecl, p LamProblem, res *LamResult) {
	_ = kd
	res.HasPerfGate = true
	res.MaxDispatches = p.MaxDispatches
	res.MaxWDyn = p.MaxWDyn

	if !c.IsLay && p.MaxDispatches > 0 {
		res.Error = "performance budget evaluation failed: max_dispatches is only supported on .lay stage kernels"
		return
	}

	dynRep, dynErr := ComputeDynamicCosts(c, []LamProblem{p})
	if dynErr != nil {
		res.Error = fmt.Sprintf("performance budget evaluation failed: %v", dynErr)
		return
	}
	if dynRep == nil {
		res.Error = "performance budget evaluation failed: max_dispatches / max_w_dyn requires at least one non-faulting test case"
		return
	}
	ed, ok := dynRep.ByProblem[p.ID]
	if !ok {
		res.Error = "performance budget evaluation failed: max_dispatches / max_w_dyn requires at least one non-faulting test case"
		return
	}

	res.WDyn = ed.WDyn
	res.MeanDispatches = ed.MeanDispatches
	res.ObservedMaxDispatches = ed.MaxDispatches
	var fails []string
	if p.MaxDispatches > 0 {
		if ed.MaxDispatches > p.MaxDispatches {
			fails = append(fails, fmt.Sprintf("max dispatches/call = %d (mean %.1f) exceeds max_dispatches = %d",
				ed.MaxDispatches, ed.MeanDispatches, p.MaxDispatches))
		}
	}
	if p.MaxWDyn > 0 {
		wEps := 1e-9 * math.Max(1.0, p.MaxWDyn)
		if ed.WDyn > p.MaxWDyn+wEps {
			fails = append(fails, fmt.Sprintf("W_dyn = %.2f exceeds max_w_dyn = %g", ed.WDyn, p.MaxWDyn))
		}
	}
	if len(fails) > 0 {
		res.Error = "performance budget exceeded: " + strings.Join(fails, "; ")
	}
}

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

func writeFloat64File(path string, data []float64) error {
	buf := make([]byte, len(data)*8)
	for i, d := range data {
		binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(d))
	}
	return os.WriteFile(path, buf, 0644)
}

func readFloat64File(path string, count int) ([]float64, error) {
	if count == 0 {
		return nil, nil
	}
	buf, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(buf) != count*8 {
		return nil, fmt.Errorf("expected %d bytes, got %d", count*8, len(buf))
	}
	out := make([]float64, count)
	for i := 0; i < count; i++ {
		out[i] = math.Float64frombits(binary.LittleEndian.Uint64(buf[i*8:]))
	}
	return out, nil
}

func writeWordsFile(path string, words []uint32) error {
	return os.WriteFile(path, EncodeWordsBytes(words), 0644)
}

func readWordsFile(path string, count int) ([]uint32, error) {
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
	var inFlat []float64
	for _, v := range inVals {
		FlattenValue64(v, &inFlat)
	}
	tmpDir, err := os.MkdirTemp("", "lam_c_*")
	if err != nil {
		return Value{}, err
	}
	defer os.RemoveAll(tmpDir)

	inPath := filepath.Join(tmpDir, "in.bin")
	outPath := filepath.Join(tmpDir, "out.bin")
	if err := writeFloat64File(inPath, inFlat); err != nil {
		return Value{}, err
	}

	driverSrc := ck.Source + fmt.Sprintf(`
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
int main(int argc, char** argv) {
    double* in_buf = (double*)calloc(%d, sizeof(double));
    double* out_buf = (double*)calloc(%d, sizeof(double));
    double* out_buf2 = (double*)calloc(%d, sizeof(double));
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 1;
    if (%d > 0 && (fread(in_buf, sizeof(double), %d, fi) != %d || fgetc(fi) != EOF)) {
        fprintf(stderr, "C kernel input size mismatch (expected %d doubles)\n");
        fclose(fi);
        return 3;
    }
    fclose(fi);
    uint32_t fault1 = 0u, fault2 = 0u;
    %s(in_buf, out_buf, &fault1);
    %s(in_buf, out_buf2, &fault2);
    if (fault1 != fault2) {
        fprintf(stderr, "LAM_G5_MISMATCH: fault1=0x%%x fault2=0x%%x\n", fault1, fault2);
        return 71;
    }
    if (fault1 != 0u) {
        fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fault1);
        return 70;
    }
    if (%d > 0 && memcmp(out_buf, out_buf2, (size_t)%d * sizeof(double)) != 0) {
        fprintf(stderr, "LAM_G5_MISMATCH: repeat C99 output bytes differed\n");
        return 71;
    }
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    if (%d > 0) fwrite(out_buf, sizeof(double), %d, fo);
    fclose(fo);
    return 0;
}
`, maxInt(1, ck.InFloats), maxInt(1, ck.OutFloats), maxInt(1, ck.OutFloats),
		ck.InFloats, ck.InFloats, ck.InFloats, ck.InFloats, ck.FnName, ck.FnName, ck.OutFloats, ck.OutFloats, ck.OutFloats, ck.OutFloats)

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
		if fErr := parseRunnerFaultOutput("c", string(out)); fErr != nil {
			return Value{}, fErr
		}
		return Value{}, fmt.Errorf("C kernel execution failed: %v (%s)", err, string(out))
	}
	outFlat, err := readFloat64File(outPath, ck.OutFloats)
	if err != nil {
		return Value{}, err
	}
	off := 0
	return UnflattenValue64(ck.OutShape, outFlat, &off), nil
}

func runCompiledCEmuKernel(ck *CompiledKernel, inVals []Value) (Value, error) {
	var inWords []uint32
	for _, v := range inVals {
		FlattenValueSplitWords(v, &inWords)
	}
	tmpDir, err := os.MkdirTemp("", "lam_cemu_*")
	if err != nil {
		return Value{}, err
	}
	defer os.RemoveAll(tmpDir)

	inPath := filepath.Join(tmpDir, "in.bin")
	outPath := filepath.Join(tmpDir, "out.bin")
	if err := writeWordsFile(inPath, inWords); err != nil {
		return Value{}, err
	}

	driverSrc := ck.Source + fmt.Sprintf(`
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
int main(int argc, char** argv) {
    float* in_buf = (float*)calloc(%d, sizeof(float));
    float* out_buf = (float*)calloc(%d, sizeof(float));
    float* out_buf2 = (float*)calloc(%d, sizeof(float));
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 1;
    if (%d > 0 && (fread(in_buf, sizeof(float), %d, fi) != %d || fgetc(fi) != EOF)) {
        fprintf(stderr, "c-emu kernel input size mismatch (expected %d words)\n");
        fclose(fi);
        return 3;
    }
    fclose(fi);
    uint32_t fault1 = 0u, fault2 = 0u;
    %s(in_buf, out_buf, &fault1);
    %s(in_buf, out_buf2, &fault2);
    if (fault1 != fault2) {
        fprintf(stderr, "LAM_G5_MISMATCH: fault1=0x%%x fault2=0x%%x\n", fault1, fault2);
        return 71;
    }
    if (fault1 != 0u) {
        fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fault1);
        return 70;
    }
    if (%d > 0 && memcmp(out_buf, out_buf2, (size_t)%d * sizeof(float)) != 0) {
        fprintf(stderr, "LAM_G5_MISMATCH: repeat c-emu output bytes differed\n");
        return 71;
    }
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    if (%d > 0) fwrite(out_buf, sizeof(float), %d, fo);
    fclose(fo);
    return 0;
}
`, maxInt(1, ck.InFloats), maxInt(1, ck.OutFloats), maxInt(1, ck.OutFloats),
		ck.InFloats, ck.InFloats, ck.InFloats, ck.InFloats, ck.FnName, ck.FnName, ck.OutFloats, ck.OutFloats, ck.OutFloats, ck.OutFloats)

	cPath := filepath.Join(tmpDir, "kern_emu.c")
	binPath := filepath.Join(tmpDir, "kern_emu")
	if err := os.WriteFile(cPath, []byte(driverSrc), 0644); err != nil {
		return Value{}, err
	}
	cmd, err := cCompileCommand(binPath, cPath, false)
	if err != nil {
		return Value{}, err
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		return Value{}, fmt.Errorf("clang c-emu compile failed: %v\n%s\nSource:\n%s", err, string(out), ck.Source)
	}
	runCmd := exec.Command(binPath, inPath, outPath)
	if out, err := runCmd.CombinedOutput(); err != nil {
		if fErr := parseRunnerFaultOutput("c-emu", string(out)); fErr != nil {
			return Value{}, fErr
		}
		return Value{}, fmt.Errorf("c-emu kernel execution failed: %v (%s)", err, string(out))
	}
	outWords, err := readWordsFile(outPath, ck.OutFloats)
	if err != nil {
		return Value{}, err
	}
	off := 0
	return UnflattenValueSplitWords(ck.OutShape, outWords, &off), nil
}

func runCompiledMetalKernel(mKern *CompiledKernel, inVals []Value) (Value, error) {
	var inWords []uint32
	for _, v := range inVals {
		FlattenValueSplitWords(v, &inWords)
	}
	tmpDir, err := os.MkdirTemp("", "lam_mtl_*")
	if err != nil {
		return Value{}, err
	}
	defer os.RemoveAll(tmpDir)

	inPath := filepath.Join(tmpDir, "in.bin")
	outPath := filepath.Join(tmpDir, "out.bin")
	if err := writeWordsFile(inPath, inWords); err != nil {
		return Value{}, err
	}

	escapedMSL := strings.ReplaceAll(mKern.Source, `\`, `\\`)
	escapedMSL = strings.ReplaceAll(escapedMSL, `"`, `\"`)
	escapedMSL = strings.ReplaceAll(escapedMSL, "\n", `\n"`+"\n"+`"`)

	runnerSrc := fmt.Sprintf(`#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static const char* kMetalSrc = "%s";

int main(int argc, char** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal GPU device available\n"); return 1; }
        NSError* err = nil;
%s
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
        id<MTLBuffer> bOut2 = [dev newBufferWithLength:outBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFault1 = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFault2 = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        memset([bOut contents], 0, outBytes);
        memset([bOut2 contents], 0, outBytes);
        *(uint32_t*)[bFault1 contents] = 0u;
        *(uint32_t*)[bFault2 contents] = 0u;

        if (%d > 0) {
            FILE* fi = fopen(argv[1], "rb");
            if (!fi) return 4;
            if (fread([bIn contents], sizeof(float), %d, fi) != %d || fgetc(fi) != EOF) {
                fprintf(stderr, "Metal kernel input size mismatch (expected %d words)\n");
                fclose(fi);
                return 4;
            }
            fclose(fi);
        }

        NSUInteger nThreads = %d;
        NSUInteger tgSize = pso.maxTotalThreadsPerThreadgroup;
        if (tgSize > nThreads) tgSize = nThreads;
        if (tgSize == 0) tgSize = 1;

        for (int pass = 0; pass < 2; pass++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bIn offset:0 atIndex:0];
            [enc setBuffer:(pass == 0 ? bOut : bOut2) offset:0 atIndex:1];
            [enc setBuffer:(pass == 0 ? bFault1 : bFault2) offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "Metal execution error: %%s\n", [[cb.error localizedDescription] UTF8String]);
                return 5;
            }
        }

        uint32_t fault1 = *(uint32_t*)[bFault1 contents];
        uint32_t fault2 = *(uint32_t*)[bFault2 contents];
        if (fault1 != fault2) {
            fprintf(stderr, "LAM_G5_MISMATCH: fault1=0x%%x fault2=0x%%x\n", fault1, fault2);
            return 71;
        }
        if (fault1 != 0u) {
            fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fault1);
            return 70;
        }
        if (%d > 0 && memcmp([bOut contents], [bOut2 contents], (size_t)%d * sizeof(float)) != 0) {
            fprintf(stderr, "LAM_G5_MISMATCH: repeat Metal GPU output bytes differed\n");
            return 71;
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
`, escapedMSL, metalSafeCompileOptionsObjC, mKern.FnName, maxInt(1, mKern.InFloats), maxInt(1, mKern.OutFloats),
		mKern.InFloats, mKern.InFloats, mKern.InFloats, mKern.InFloats, maxInt(1, mKern.GridThreads), mKern.OutFloats, mKern.OutFloats, mKern.OutFloats, mKern.OutFloats)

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
		if fErr := parseRunnerFaultOutput("metal", string(out)); fErr != nil {
			return Value{}, fErr
		}
		return Value{}, fmt.Errorf("Metal kernel execution failed: %v (%s)", err, strings.TrimSpace(string(out)))
	}
	outWords, err := readWordsFile(outPath, mKern.OutFloats)
	if err != nil {
		return Value{}, err
	}
	off := 0
	return UnflattenValueSplitWords(mKern.OutShape, outWords, &off), nil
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

// EvalCompiledCEmuKernel compiles `kd` to CPU split-precision `c-emu` (`clang -O3 -ffp-contract=off`), runs it on `inVals`, and returns the output Value.
func EvalCompiledCEmuKernel(c *ast.Corpus, kd ast.KernelDecl, inVals []Value, expectedOut Shape) (Value, error) {
	inShapes := make([]Shape, len(inVals))
	for i, v := range inVals {
		inShapes[i] = v.Shape
	}
	ck, err := CompileKernel(c, kd, inShapes, expectedOut, TargetCEmu)
	if err != nil {
		return Value{}, err
	}
	return runCompiledCEmuKernel(ck, inVals)
}

// EvalCompiledCEmuBody compiles a standalone `ast.Body` with named parameters to `TargetCEmu` and executes it on `inVals`.
func EvalCompiledCEmuBody(c *ast.Corpus, body ast.Body, paramNames []string, inVals []Value) (Value, error) {
	inShapes := make([]Shape, len(inVals))
	for i, v := range inVals {
		inShapes[i] = v.Shape
	}
	ck, err := CompileBodyWithParams(c, body, paramNames, inShapes, TargetCEmu)
	if err != nil {
		return Value{}, err
	}
	return runCompiledCEmuKernel(ck, inVals)
}

// EvalCompiledMetalKernel compiles `kd` to Apple Metal MSL (`MTLMathModeSafe`), runs on GPU, and returns the output Value.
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

// EvalCompiledMetalBody compiles a standalone `ast.Body` with named parameters to `TargetMetal` (`MTLMathModeSafe`) and executes it on GPU.
func EvalCompiledMetalBody(c *ast.Corpus, body ast.Body, paramNames []string, inVals []Value) (Value, error) {
	inShapes := make([]Shape, len(inVals))
	for i, v := range inVals {
		inShapes[i] = v.Shape
	}
	mk, err := CompileBodyWithParams(c, body, paramNames, inShapes, TargetMetal)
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
	var inF64 []float64
	for i, v := range inVals {
		inShapes[i] = v.Shape
		FlattenValueSplitWords(v, &inWords)
		FlattenValue64(v, &inF64)
	}
	if err := writeWordsFile(filepath.Join(outDir, "input.bin"), inWords); err != nil {
		return nil, nil, err
	}
	if err := writeFloat64File(filepath.Join(outDir, "input_c.bin"), inF64); err != nil {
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
	leafIdx := 0
	var fill func(s Shape)
	fill = func(s Shape) {
		switch s.Kind {
		case KindFloat, KindFloatLit:
			leafIdx++
			out = append(out, float32(((leafIdx-1)%17)+1)*0.125)
		case KindFloat64:
			leafIdx++
			bits := math.Float64bits(float64(((leafIdx-1)%17)+1) * 0.125)
			out = append(out, math.Float32frombits(uint32(bits)), math.Float32frombits(uint32(bits>>32)))
		case KindInt, KindBool:
			leafIdx++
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

func synthesizeBenchValue(s Shape, leafIdx *int, primaryN int, defaultI32 int32) Value {
	if primaryN > 0 && isI32TripleShape(s) {
		nx, ny, nz := factor3DLattice(primaryN)
		yz, _ := PairVal(IntVal(ny), IntVal(nz))
		xyz, _ := PairVal(IntVal(nx), yz)
		return xyz
	}
	switch s.Kind {
	case KindZeroCot:
		return ZeroCotVal()
	case KindFloat, KindFloatLit:
		v := float64((*leafIdx%17)+1) * 0.125
		*leafIdx++
		return FloatVal64(v)
	case KindFloat64:
		v := float64((*leafIdx%17)+1) * 0.125
		*leafIdx++
		return Float64Val(v)
	case KindInt:
		return IntVal(defaultI32)
	case KindBool:
		return BoolVal(true)
	case KindPair:
		l := synthesizeBenchValue(*s.Left, leafIdx, primaryN, defaultI32)
		r := synthesizeBenchValue(*s.Right, leafIdx, primaryN, defaultI32)
		pv, _ := PairVal(l, r)
		return pv
	case KindShape:
		fields := make([]Value, len(s.SlotShapes))
		for i, sl := range s.SlotShapes {
			fields[i] = synthesizeBenchValue(sl, leafIdx, primaryN, defaultI32)
		}
		sv, _ := ShapeVal(s, fields)
		return sv
	case KindArray:
		n := s.ArrayLen
		if n < 1 {
			n = 1
		}
		elems := make([]Value, n)
		for i := 0; i < n; i++ {
			elems[i] = synthesizeBenchValue(*s.Elem, leafIdx, primaryN, defaultI32)
		}
		av, _ := ArrayVal(elems)
		return av
	default:
		return FloatVal64(0.125)
	}
}

func writeSynthesizedBenchInputs(inShapes []Shape, mWordsCount, cFloatsCount int, inBinPath, inCBinPath string, writeM, writeC bool) error {
	if !writeM && !writeC {
		return nil
	}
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
	defaultI32 := int32(1)
	if minArrLen == 1 {
		defaultI32 = 0
	}

	leafIdx := 0
	var inWords []uint32
	var inF64 []float64
	for _, sh := range inShapes {
		v := synthesizeBenchValue(sh, &leafIdx, primaryN, defaultI32)
		if writeM {
			FlattenValueSplitWords(v, &inWords)
		}
		if writeC {
			FlattenValue64(v, &inF64)
		}
	}
	if writeM {
		for len(inWords) < maxInt(1, mWordsCount) {
			inWords = append(inWords, 0)
		}
		if err := writeWordsFile(inBinPath, inWords); err != nil {
			return err
		}
	}
	if writeC {
		for len(inF64) < maxInt(1, cFloatsCount) {
			inF64 = append(inF64, 0)
		}
		if err := writeFloat64File(inCBinPath, inF64); err != nil {
			return err
		}
	}
	return nil
}

func buildBenchmarkBinariesInternal(c *ast.Corpus, kd ast.KernelDecl, inShapes []Shape, outShape Shape, outDir string, writeSynthInput bool) (*CompiledKernel, *CompiledKernel, error) {
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return nil, nil, err
	}

	cKern, err := CompileKernel(c, kd, inShapes, outShape, TargetC)
	if err != nil {
		return nil, nil, err
	}

	// Always write fresh matching `input.bin` (Metal split words) and `input_c.bin` (64-bit C double*)
	// on `-dims` / `-resize-arrays` builds so shared `-out` directories never reuse stale input buffers,
	// encoding `f64`, `f32`, `i32`, and `bool` leaves identically across both targets.
	metalInFloats := 0
	for _, s := range inShapes {
		metalInFloats += FlatCountForTarget(s, TargetMetal)
	}
	inBinPath := filepath.Join(outDir, "input.bin")
	inCBinPath := filepath.Join(outDir, "input_c.bin")
	needSynth := writeSynthInput
	if !needSynth {
		stM, errM := os.Stat(inBinPath)
		stC, errC := os.Stat(inCBinPath)
		if os.IsNotExist(errM) || (errM == nil && int(stM.Size()) != maxInt(1, metalInFloats)*4) ||
			os.IsNotExist(errC) || (errC == nil && int(stC.Size()) != maxInt(1, cKern.InFloats)*8) {
			needSynth = true
		}
	}
	if err := writeSynthesizedBenchInputs(inShapes, metalInFloats, cKern.InFloats, inBinPath, inCBinPath, needSynth, needSynth); err != nil {
		return nil, nil, err
	}

	if err := os.WriteFile(filepath.Join(outDir, "kernel.c"), []byte(cKern.Source), 0644); err != nil {
		return nil, nil, err
	}

	// 1. Standalone C99 64-bit `double` (-O3 -ffp-contract=off) benchmark binary
	cBenchSrc := cKern.Source + fmt.Sprintf(`
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
int main(int argc, char** argv) {
    int iters = (argc > 3) ? atoi(argv[3]) : 100;
    double* in_buf = (double*)calloc(%d, sizeof(double));
    double* out_buf = (double*)calloc(%d, sizeof(double));
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 1;
    if (%d > 0 && (fread(in_buf, sizeof(double), %d, fi) != %d || fgetc(fi) != EOF)) {
        fprintf(stderr, "bench_c: input size mismatch (expected %d doubles)\n");
        fclose(fi);
        return 3;
    }
    fclose(fi);
    uint32_t fault_bits = 0u;
    %s(in_buf, out_buf, &fault_bits);
    if (fault_bits != 0u) {
        fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fault_bits);
        return 70;
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int it = 0; it < iters; it++) {
        %s(in_buf, out_buf, &fault_bits);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (fault_bits != 0u) {
        fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fault_bits);
        return 70;
    }
    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("C_O3: iters=%%d grid_items=%d total_ms=%%.3f per_iter_ms=%%.4f items_per_sec=%%.0f\n",
           iters, elapsed_ms, elapsed_ms / iters, ((double)iters * %d) / (elapsed_ms / 1000.0));
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    if (%d > 0) fwrite(out_buf, sizeof(double), %d, fo);
    fclose(fo);
    return 0;
}
`, maxInt(1, cKern.InFloats), maxInt(1, cKern.OutFloats), cKern.InFloats, cKern.InFloats, cKern.InFloats, cKern.InFloats,
		cKern.FnName, cKern.FnName, cKern.GridThreads, cKern.GridThreads, cKern.OutFloats, cKern.OutFloats)

	cBenchPath := filepath.Join(outDir, "bench_c.c")
	if err := os.WriteFile(cBenchPath, []byte(cBenchSrc), 0644); err != nil {
		return nil, nil, err
	}
	cCmd, err := cCompileCommand(filepath.Join(outDir, "bench_c"), cBenchPath, false)
	if err != nil {
		return nil, nil, err
	}
	if out, err := cCmd.CombinedOutput(); err != nil {
		return nil, nil, fmt.Errorf("compile bench_c failed: %v\n%s", err, string(out))
	}

	// 2. Standalone Apple Metal GPU benchmark binary (`MTLMathModeSafe`)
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
%s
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
        id<MTLBuffer> bFault = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[bFault contents] = 0u;

        FILE* fi = fopen(argv[1], "rb");
        if (!fi) return 4;
        if (%d > 0 && (fread([bIn contents], sizeof(float), %d, fi) != %d || fgetc(fi) != EOF)) {
            fprintf(stderr, "bench_metal: input size mismatch (expected %d words)\n");
            fclose(fi);
            return 4;
        }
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
            [enc setBuffer:bFault offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            uint32_t fb = *(uint32_t*)[bFault contents];
            if (fb != 0u) {
                fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fb);
                return 70;
            }
        }

        double t0 = CACurrentMediaTime();
        double gpuTimeSec = 0.0;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        for (int it = 0; it < iters; it++) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bIn offset:0 atIndex:0];
            [enc setBuffer:bOut offset:0 atIndex:1];
            [enc setBuffer:bFault offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        double t1 = CACurrentMediaTime();
        uint32_t fb = *(uint32_t*)[bFault contents];
        if (fb != 0u) {
            fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fb);
            return 70;
        }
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
`, escapedMSL, metalSafeCompileOptionsObjC, mKern.FnName, maxInt(1, mKern.InFloats), maxInt(1, mKern.OutFloats),
		mKern.InFloats, mKern.InFloats, mKern.InFloats, mKern.InFloats, maxInt(1, mKern.GridThreads), mKern.GridThreads, mKern.GridThreads, mKern.OutFloats, mKern.OutFloats)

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
		cStateFloats := FlatCountForTarget(inShapes[0], TargetC)
		cTotalFloats := maxInt(1, cKern.InFloats)
		cStaticFloats := cKern.InFloats - cStateFloats

		mStateFloats := FlatCountForTarget(inShapes[0], TargetMetal)
		mTotalFloats := maxInt(1, mKern.InFloats)
		mStaticFloats := mKern.InFloats - mStateFloats

		cSimSrc := cKern.Source + fmt.Sprintf(`
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
int main(int argc, char** argv) {
    int steps = (argc > 3) ? atoi(argv[3]) : 100;
    double* buf_a = (double*)calloc(%d, sizeof(double));
    double* buf_b = (double*)calloc(%d, sizeof(double));
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 1;
    if (%d > 0 && (fread(buf_a, sizeof(double), %d, fi) != %d || fgetc(fi) != EOF)) {
        fprintf(stderr, "sim_c: input size mismatch (expected %d doubles)\n");
        fclose(fi);
        return 3;
    }
    fclose(fi);
    if (%d > 0) {
        memcpy(buf_b + %d, buf_a + %d, (size_t)%d * sizeof(double));
    }
    uint32_t fault_bits = 0u;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double* src = buf_a;
    double* dst = buf_b;
    for (int t = 0; t < steps; t++) {
        %s(src, dst, &fault_bits);
        double* tmp = src; src = dst; dst = tmp;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (fault_bits != 0u) {
        fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fault_bits);
        return 70;
    }
    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    double mlups = ((double)steps * %d) / (elapsed_ms * 1000.0);
    printf("SIM_C_O3: steps=%%d cells=%d total_ms=%%.3f ms_per_step=%%.4f MLUPS=%%.2f\n",
           steps, elapsed_ms, steps > 0 ? elapsed_ms / steps : 0.0, mlups);
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    fwrite(src, sizeof(double), %d, fo);
    fclose(fo);
    return 0;
}
`, cTotalFloats, cTotalFloats, cKern.InFloats, cKern.InFloats, cKern.InFloats, cKern.InFloats, cStaticFloats, cStateFloats, cStateFloats, cStaticFloats,
			cKern.FnName, cKern.GridThreads, cKern.GridThreads, cStateFloats)

		cSimPath := filepath.Join(outDir, "sim_c.c")
		if err := os.WriteFile(cSimPath, []byte(cSimSrc), 0644); err != nil {
			return nil, nil, err
		}
		csCmd, err := cCompileCommand(filepath.Join(outDir, "sim_c"), cSimPath, false)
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
%s
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc] options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error: %%s\n", [[err localizedDescription] UTF8String]); return 2; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"%s"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "Pipeline error: %%s\n", [[err localizedDescription] UTF8String]); return 3; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        size_t bufBytes = %d * sizeof(float);
        id<MTLBuffer> bA = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithLength:bufBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFault = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[bFault contents] = 0u;

        FILE* fi = fopen(argv[1], "rb");
        if (!fi) return 4;
        if (%d > 0 && (fread([bA contents], sizeof(float), %d, fi) != %d || fgetc(fi) != EOF)) {
            fprintf(stderr, "sim_metal: input size mismatch (expected %d words)\n");
            fclose(fi);
            return 4;
        }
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
            [enc setBuffer:bFault offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            uint32_t fb = *(uint32_t*)[bFault contents];
            if (fb != 0u) {
                fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fb);
                return 70;
            }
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
                [enc setBuffer:bFault offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            gpuTimeSec += (cb.GPUEndTime - cb.GPUStartTime);
        }
        double t1 = CACurrentMediaTime();
        uint32_t fb = *(uint32_t*)[bFault contents];
        if (fb != 0u) {
            fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fb);
            return 70;
        }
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
`, escapedMSL, metalSafeCompileOptionsObjC, mKern.FnName, mTotalFloats, mKern.InFloats, mKern.InFloats, mKern.InFloats, mKern.InFloats, mStaticFloats, mStateFloats, mStateFloats, mStaticFloats,
			maxInt(1, mKern.GridThreads), mKern.GridThreads, mKern.GridThreads, mStateFloats)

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

	var cStagesBuilder, mStagesBuilder strings.Builder
	var gridThreads, cInFloats, mInFloats int
	anyUsesDF64 := false
	anyUsesDD64 := false
	stateShape := inShapes[0]
	cStateFloats := FlatCountForTarget(stateShape, TargetC)
	mStateFloats := FlatCountForTarget(stateShape, TargetMetal)

	for uIdx, entryID := range uniqueEntries {
		kd := kernMap[entryID]
		if err := ValidateKernelConcreteSignature(c, kd, inShapes, stateShape); err != nil {
			return nil, fmt.Errorf("stage %d (%s): %w", uIdx, entryID, err)
		}
		fnName := fmt.Sprintf("lam_stage_%d", uIdx)
		ck, err := CompileKernelNamed(c, kd, inShapes, stateShape, TargetC, fnName, false)
		if err != nil {
			return nil, fmt.Errorf("C compile %s: %w", entryID, err)
		}
		mk, err := CompileKernelNamed(c, kd, inShapes, stateShape, TargetMetal, fnName, false)
		if err != nil {
			return nil, fmt.Errorf("Metal compile %s: %w", entryID, err)
		}
		if uIdx == 0 {
			gridThreads = mk.GridThreads
			cInFloats = ck.InFloats
			mInFloats = mk.InFloats
		}
		if mk.UsesDF64 {
			anyUsesDF64 = true
		}
		if ck.UsesDD64 {
			anyUsesDD64 = true
		}
		cStagesBuilder.WriteString(fmt.Sprintf("\n// --- Stage %d: %s ---\n", uIdx, entryID))
		cStagesBuilder.WriteString(ck.Source)
		mStagesBuilder.WriteString(fmt.Sprintf("\n// --- Stage %d: %s ---\n", uIdx, entryID))
		mStagesBuilder.WriteString(mk.Source)
	}

	cPreamble := "#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n" +
		cOracleRuntimeHelpers
	if anyUsesDD64 {
		cPreamble += cOracleDD64Wrappers
	}
	cFullSrc := cPreamble + cStagesBuilder.String()
	mPreamble := "#include <metal_stdlib>\nusing namespace metal;\n" + metalRuntimeHelpers
	if anyUsesDF64 {
		mPreamble += metalDF64Runtime
	}
	mFullSrc := mPreamble + mStagesBuilder.String()
	if err := os.WriteFile(filepath.Join(outDir, "pipeline.c"), []byte(cFullSrc), 0644); err != nil {
		return nil, err
	}
	if err := os.WriteFile(filepath.Join(outDir, "pipeline.metal"), []byte(mFullSrc), 0644); err != nil {
		return nil, err
	}

	cTotalFloats := maxInt(1, cInFloats)
	cStaticFloats := cInFloats - cStateFloats
	mTotalFloats := maxInt(1, mInFloats)
	mStaticFloats := mInFloats - mStateFloats
	dispPerStep := len(stepSchedule)
	nUnique := len(uniqueEntries)

	inBinPath := filepath.Join(outDir, "input.bin")
	inCBinPath := filepath.Join(outDir, "input_c.bin")
	needSynth := false
	stM, errM := os.Stat(inBinPath)
	stC, errC := os.Stat(inCBinPath)
	if os.IsNotExist(errM) || (errM == nil && int(stM.Size()) != mTotalFloats*4) ||
		os.IsNotExist(errC) || (errC == nil && int(stC.Size()) != cTotalFloats*8) {
		needSynth = true
	}
	if err := writeSynthesizedBenchInputs(inShapes, mInFloats, cInFloats, inBinPath, inCBinPath, needSynth, needSynth); err != nil {
		return nil, err
	}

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
#include <stdint.h>
#include <string.h>
#include <time.h>

typedef void (*stage_fn_t)(const double* restrict, double* restrict, uint32_t* restrict);
static const stage_fn_t kStages[%d] = { %s };
static const int kSchedule[%d] = { %s };

int main(int argc, char** argv) {
    int steps = (argc > 3) ? atoi(argv[3]) : 20;
    double* buf_a = (double*)calloc(%d, sizeof(double));
    double* buf_b = (double*)calloc(%d, sizeof(double));
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) return 1;
    if (%d > 0 && (fread(buf_a, sizeof(double), %d, fi) != %d || fgetc(fi) != EOF)) {
        fprintf(stderr, "pipe_c: input size mismatch (expected %d doubles)\n");
        fclose(fi);
        return 3;
    }
    fclose(fi);
    if (%d > 0) {
        memcpy(buf_b + %d, buf_a + %d, (size_t)%d * sizeof(double));
    }
    uint32_t fault_bits = 0u;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    double* src = buf_a;
    double* dst = buf_b;
    for (int t = 0; t < steps; t++) {
        for (int s = 0; s < %d; s++) {
            kStages[kSchedule[s]](src, dst, &fault_bits);
            double* tmp = src; src = dst; dst = tmp;
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (fault_bits != 0u) {
        fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fault_bits);
        return 70;
    }
    double elapsed_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    double mcups = ((double)steps * %d) / (elapsed_ms * 1000.0);
    double mdups = mcups * %d;
    printf("PIPE_C_O3: steps=%%d dispatches_per_step=%d cells=%d total_ms=%%.3f ms_per_step=%%.4f MCUPS=%%.2f MDUPS=%%.2f\n",
           steps, elapsed_ms, steps > 0 ? elapsed_ms / steps : 0.0, mcups, mdups);
    FILE* fo = fopen(argv[2], "wb");
    if (!fo) return 2;
    fwrite(src, sizeof(double), %d, fo);
    fclose(fo);
    return 0;
}
`, nUnique, strings.Join(fnTableParts, ", "),
		dispPerStep, strings.Join(schedParts, ", "),
		cTotalFloats, cTotalFloats, cInFloats, cInFloats, cInFloats, cInFloats,
		cStaticFloats, cStateFloats, cStateFloats, cStaticFloats,
		dispPerStep, gridThreads, dispPerStep, dispPerStep, gridThreads, cStateFloats)

	cPipePath := filepath.Join(outDir, "pipe_c.c")
	if err := os.WriteFile(cPipePath, []byte(cPipeSrc), 0644); err != nil {
		return nil, err
	}
	cpCmd, err := cCompileCommand(filepath.Join(outDir, "pipe_c"), cPipePath, false)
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
%s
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
        id<MTLBuffer> bFault = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        *(uint32_t*)[bFault contents] = 0u;

        FILE* fi = fopen(argv[1], "rb");
        if (!fi) return 4;
        if (%d > 0 && (fread([bA contents], sizeof(float), %d, fi) != %d || fgetc(fi) != EOF)) {
            fprintf(stderr, "pipe_metal: input size mismatch (expected %d words)\n");
            fclose(fi);
            return 4;
        }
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
                [enc setBuffer:bFault offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSizes[u], 1, 1)];
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            uint32_t fb = *(uint32_t*)[bFault contents];
            if (fb != 0u) {
                fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fb);
                return 70;
            }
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
                    [enc setBuffer:bFault offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(nThreads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSizes[u], 1, 1)];
                    [enc endEncoding];
                }
            }
            [cb commit];
            [cb waitUntilCompleted];
            gpuTimeSec += (cb.GPUEndTime - cb.GPUStartTime);
        }
        double t1 = CACurrentMediaTime();
        uint32_t fb = *(uint32_t*)[bFault contents];
        if (fb != 0u) {
            fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fb);
            return 70;
        }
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
`, escapedMSL, dispPerStep, strings.Join(schedParts, ", "), metalSafeCompileOptionsObjC,
		strings.Join(fnNamesQuoted, ", "), nUnique, nUnique, maxInt(1, gridThreads), nUnique,
		mTotalFloats, mInFloats, mInFloats, mInFloats, mInFloats, mStaticFloats, mStateFloats, mStateFloats, mStaticFloats,
		nUnique, chunkSteps, dispPerStep,
		gridThreads, dispPerStep, dispPerStep, gridThreads, mStateFloats)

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
		InFloats:          mInFloats,
		StateFloats:       mStateFloats,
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

// EntryDynamicStat records hardware-aligned dynamic weighted op cost W_dyn (plus `.lay` dispatch/DRAM/RAM stats) for a kernel entrypoint.
type EntryDynamicStat struct {
	ProblemID            string
	TestsEvaluated       int
	MeanRawOps           float64
	MeanPrimaryN         float64
	WDyn                 float64
	IsLay                bool
	MeanDispatches       float64
	MaxDispatches        int
	MeanDRAMBytesRead    float64
	MeanDRAMBytesWritten float64
	MaxPeakBufferBytes   int64
}

// CorpusDynamicReport aggregates per-kernel W_dyn and W_dyn_total across a problem suite.
type CorpusDynamicReport struct {
	Entries   []EntryDynamicStat
	ByProblem map[string]EntryDynamicStat
	WDynTotal float64
}

func verifyLayProblem(
	c *ast.Corpus,
	kd ast.KernelDecl,
	p LamProblem,
	tol float64,
	runVM, runC, runCEmu, runMetal bool,
	res *LamResult,
) error {
	// Pre-parse all fixtures first so malformed JSON or ParseFaultMask errors surface immediately:
	nTests := len(p.Tests)
	batchIns := make([][]Value, nTests)
	wantVals := make([]Value, nTests)
	wantFaults := make([]FaultMask, nTests)
	expectFaults := make([]bool, nTests)
	hasExpectedOuts := make([]bool, nTests)

	allExpectFault := nTests > 0
	for tIdx, tc := range p.Tests {
		ef := strings.TrimSpace(tc.Fault) != ""
		expectFaults[tIdx] = ef
		if !ef {
			allExpectFault = false
		}
		if ef {
			wf, fErr := ParseFaultMask(tc.Fault)
			if fErr != nil {
				return fmt.Errorf("kernel %s test #%d: %w", p.ID, tIdx+1, fErr)
			}
			wantFaults[tIdx] = wf
		} else if tc.Out == nil {
			res.Error = fmt.Sprintf("test #%d: missing expected \"out\" field in test fixture (use \"out\": [] for W_dyn-only probes)", tIdx+1)
			return nil
		}
		rawOut := tc.Out
		if ef {
			rawOut = nil
		}
		inVals, _, wantVal, _, err := SpecializeKernelFromJSON(c, kd, tc.In, rawOut)
		if err != nil {
			res.Error = fmt.Sprintf("test #%d: %v", tIdx+1, err)
			return nil
		}
		batchIns[tIdx] = inVals
		wantVals[tIdx] = wantVal
		hasExpectedOuts[tIdx] = !ef && !IsPlaceholderOutJSON(tc.Out)
	}

	plan, err := LowerLayKernel(c, kd)
	if err != nil {
		if allExpectFault {
			if fm, ok := ExtractRuntimeFault(err); ok {
				for tIdx := range p.Tests {
					if fm != wantFaults[tIdx] {
						res.Error = fmt.Sprintf("test #%d (G6 compile-time fault parity): expected %s, got %s",
							tIdx+1, wantFaults[tIdx].String(), fm.String())
						return nil
					}
					res.Passed++
				}
				return nil
			}
		}
		res.Error = fmt.Sprintf(".lay lowering failed: %v", err)
		return nil
	}

	// Verify codegen succeeds on all unexecuted backends as well:
	if !runC {
		if _, cErr := CompileLayPlan(plan, TargetC, ""); cErr != nil {
			res.Error = fmt.Sprintf("C .lay compiler rejected kernel: %v", cErr)
			return nil
		}
	}
	if !runCEmu {
		if _, ceErr := CompileLayPlan(plan, TargetCEmu, ""); ceErr != nil {
			res.Error = fmt.Sprintf("c-emu .lay compiler rejected kernel: %v", ceErr)
			return nil
		}
	}
	if !runMetal {
		if _, mErr := CompileLayPlan(plan, TargetMetal, ""); mErr != nil {
			res.Error = fmt.Sprintf("Metal .lay compiler rejected kernel: %v", mErr)
			return nil
		}
	}

	// Compile ONCE per enabled backend and run all fixtures in one batch (verifying true C2 runtime dimensions + G5):
	var cBatch, cEmuBatch, metalBatch []LayBatchResult
	if runC {
		cBatch, err = EvalCompiledLayBatch(plan, batchIns, TargetC)
		if err != nil {
			res.Error = fmt.Sprintf("(c): %v", err)
			return nil
		}
	}
	if runCEmu {
		cEmuBatch, err = EvalCompiledLayBatch(plan, batchIns, TargetCEmu)
		if err != nil {
			res.Error = fmt.Sprintf("(c-emu): %v", err)
			return nil
		}
	}
	if runMetal {
		metalBatch, err = EvalCompiledLayBatch(plan, batchIns, TargetMetal)
		if err != nil {
			res.Error = fmt.Sprintf("(metal): %v", err)
			return nil
		}
	}

	for tIdx := range p.Tests {
		inVals := batchIns[tIdx]
		if expectFaults[tIdx] {
			wantFault := wantFaults[tIdx]
			checkExpectedFault := func(bName string, val Value, bErr error) string {
				if bErr == nil {
					return fmt.Sprintf("test #%d (%s G6 fault parity): expected %s, got non-fault output %s",
						tIdx+1, bName, wantFault.String(), val.String())
				}
				gotFault, ok := ExtractRuntimeFault(bErr)
				if !ok {
					return fmt.Sprintf("test #%d (%s G6 fault parity): expected %s, got non-fault error: %v",
						tIdx+1, bName, wantFault.String(), bErr)
				}
				if gotFault != wantFault {
					return fmt.Sprintf("test #%d (%s G6 fault parity): expected %s, got %s",
						tIdx+1, bName, wantFault.String(), gotFault.String())
				}
				return ""
			}
			if runVM {
				v, bErr := EvalLayKernel(plan, inVals)
				if msg := checkExpectedFault("vm", v, bErr); msg != "" {
					res.Error = msg
					return nil
				}
			}
			if runC {
				if msg := checkExpectedFault("c", cBatch[tIdx].Val, cBatch[tIdx].Err); msg != "" {
					res.Error = msg
					return nil
				}
			}
			if runCEmu {
				if msg := checkExpectedFault("c-emu", cEmuBatch[tIdx].Val, cEmuBatch[tIdx].Err); msg != "" {
					res.Error = msg
					return nil
				}
			}
			if runMetal {
				if msg := checkExpectedFault("metal", metalBatch[tIdx].Val, metalBatch[tIdx].Err); msg != "" {
					res.Error = msg
					return nil
				}
			}
			res.Passed++
			continue
		}

		var vmVal, cVal, cEmuVal, metalVal Value
		if runVM {
			vmVal, err = EvalLayKernel(plan, inVals)
			if err != nil {
				res.Error = fmt.Sprintf("test #%d (vm): %v", tIdx+1, err)
				return nil
			}
		}
		if runC {
			if cBatch[tIdx].Err != nil {
				res.Error = fmt.Sprintf("test #%d (c): %v", tIdx+1, cBatch[tIdx].Err)
				return nil
			}
			cVal = cBatch[tIdx].Val
		}
		formatSplitBackendFault := func(bName string, bErr error) string {
			if fm, ok := ExtractRuntimeFault(bErr); ok && runC && (fm&(FaultNonFinite|FaultDivZero)) != 0 {
				return fmt.Sprintf("test #%d (%s G6 fault parity): raised %s while 64-bit C oracle succeeded — check for missing 'f64' widening on cancellation or f32 overflow (%v)",
					tIdx+1, bName, fm.String(), bErr)
			}
			return fmt.Sprintf("test #%d (%s): %v", tIdx+1, bName, bErr)
		}
		if runCEmu {
			if cEmuBatch[tIdx].Err != nil {
				res.Error = formatSplitBackendFault("c-emu", cEmuBatch[tIdx].Err)
				return nil
			}
			cEmuVal = cEmuBatch[tIdx].Val
		}
		if runMetal {
			if metalBatch[tIdx].Err != nil {
				res.Error = formatSplitBackendFault("metal", metalBatch[tIdx].Err)
				return nil
			}
			metalVal = metalBatch[tIdx].Val
		}

		hasExpectedOut := hasExpectedOuts[tIdx]
		wantVal := wantVals[tIdx]
		if hasExpectedOut && runVM && !ValuesApproxEqual(vmVal, wantVal, tol, tol) {
			res.Error = fmt.Sprintf("test #%d (vm, tol=%g): expected %s, got %s", tIdx+1, tol, wantVal.String(), vmVal.String())
			return nil
		}
		if hasExpectedOut && runC && !ValuesApproxEqual(cVal, wantVal, tol, tol) {
			res.Error = fmt.Sprintf("test #%d (c, tol=%g): expected %s, got %s", tIdx+1, tol, wantVal.String(), cVal.String())
			return nil
		}
		oracleTol := math.Min(OracleVMvsCTol, tol)
		if runVM && runC && !ValuesApproxEqual(cVal, vmVal, oracleTol, oracleTol) {
			res.Error = fmt.Sprintf("test #%d (vm vs c 64-bit oracle mismatch > %g): vm=%s, c=%s",
				tIdx+1, oracleTol, vmVal.String(), cVal.String())
			return nil
		}
		if runCEmu {
			hasRef, refVal, refLabel := hasExpectedOut, wantVal, "expected"
			if runC {
				hasRef, refVal, refLabel = true, cVal, "64-bit C oracle"
			} else if runVM {
				hasRef, refVal, refLabel = true, vmVal, "VM oracle"
			}
			if (hasRef && !ValuesApproxEqual(cEmuVal, refVal, tol, tol)) ||
				(hasExpectedOut && !ValuesApproxEqual(cEmuVal, wantVal, tol, tol)) {
				res.Error = fmt.Sprintf("test #%d (c-emu vs %s, tol=%g): ref=%s, c-emu=%s",
					tIdx+1, refLabel, tol, refVal.String(), cEmuVal.String())
				return nil
			}
		}
		if runMetal {
			hasRef, refVal, refLabel := hasExpectedOut, wantVal, "expected"
			if runC {
				hasRef, refVal, refLabel = true, cVal, "64-bit C oracle"
			} else if runVM {
				hasRef, refVal, refLabel = true, vmVal, "VM oracle"
			}
			if (hasRef && !ValuesApproxEqual(metalVal, refVal, tol, tol)) ||
				(hasExpectedOut && !ValuesApproxEqual(metalVal, wantVal, tol, tol)) {
				res.Error = fmt.Sprintf("test #%d (metal vs %s, tol=%g): ref=%s, metal=%s",
					tIdx+1, refLabel, tol, refVal.String(), metalVal.String())
				return nil
			}
		}
		res.Passed++
	}
	return nil
}

// ComputeDynamicCosts evaluates each solved kernel across all tests in `probs` using VM dynamic op accounting
// (and `.lay` stage dispatch, DRAM read+written, and peak buffer RAM accounting on `.lay` corpora).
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
		var sumWDyn, sumRaw, sumN, sumDisp, sumDRAMRead, sumDRAMWrite float64
		var maxDisp int
		var maxPeakBytes int64
		var probErr error
		validTests := 0

		var layPlan *LayKernelPlan
		if c.IsLay {
			layPlan, probErr = LowerLayKernel(c, kd)
			if probErr != nil {
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s: %w", p.ID, probErr)
				}
				continue
			}
		}

		for tIdx, tc := range p.Tests {
			if strings.TrimSpace(tc.Fault) != "" {
				continue
			}
			inVals, inShapes, _, _, err := SpecializeKernelFromJSON(c, kd, tc.In, tc.Out)
			if err != nil {
				probErr = fmt.Errorf("kernel %s test #%d: %w", p.ID, tIdx+1, err)
				break
			}
			if c.IsLay {
				outVal, lStats, err := EvalLayKernelWithStats(layPlan, inVals)
				if err != nil {
					probErr = fmt.Errorf("kernel %s test #%d: %w", p.ID, tIdx+1, err)
					break
				}
				validTests++
				nPrim := PrimaryItemCount(inShapes, outVal.Shape)
				sumRaw += lStats.RawOps
				sumN += float64(nPrim)
				sumWDyn += lStats.RawOps / float64(nPrim)
				sumDisp += float64(lStats.Dispatches)
				if lStats.Dispatches > maxDisp {
					maxDisp = lStats.Dispatches
				}
				sumDRAMRead += float64(lStats.DRAMBytesRead)
				sumDRAMWrite += float64(lStats.DRAMBytesWritten)
				if lStats.PeakBufferBytes > maxPeakBytes {
					maxPeakBytes = lStats.PeakBufferBytes
				}
				continue
			}
			vm := NewVM(c)
			outVal, err := vm.EvalKernel(kd, inVals)
			if err != nil {
				probErr = fmt.Errorf("kernel %s test #%d: %w", p.ID, tIdx+1, err)
				break
			}
			validTests++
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
		if validTests == 0 {
			continue
		}
		nt := float64(validTests)
		st := EntryDynamicStat{
			ProblemID:            p.ID,
			TestsEvaluated:       validTests,
			MeanRawOps:           sumRaw / nt,
			MeanPrimaryN:         sumN / nt,
			WDyn:                 sumWDyn / nt,
			IsLay:                c.IsLay,
			MeanDispatches:       sumDisp / nt,
			MaxDispatches:        maxDisp,
			MeanDRAMBytesRead:    sumDRAMRead / nt,
			MeanDRAMBytesWritten: sumDRAMWrite / nt,
			MaxPeakBufferBytes:   maxPeakBytes,
		}
		rep.Entries = append(rep.Entries, st)
		rep.ByProblem[p.ID] = st
		rep.WDynTotal += st.WDyn
	}
	return rep, firstErr
}
