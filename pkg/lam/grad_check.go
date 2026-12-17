package lam

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

const (
	// G4MaxMedianRelErr is the G4 gate maximum allowed median relative error across all active input coordinates (§6.3).
	G4MaxMedianRelErr = 1e-5
	// G4MaxWorstRelErr is the G4 gate maximum allowed worst-case relative error across all active input coordinates (§6.3).
	G4MaxWorstRelErr = 1e-4
)

// G4StepFactors are the four relative finite-difference step multipliers `h = s * max(1, |x_i|)` scanned per coordinate (§6.3).
var G4StepFactors = [4]float64{1e-4, 1e-5, 1e-6, 1e-7}

// GradCoordPair maps one active float leaf coordinate in flattened 64-bit `TargetC` input buffer
// (`InIdx`) to its corresponding cotangent slot in flattened 64-bit `TargetC` `...Grad` output buffer (`GradIdx`).
type GradCoordPair struct {
	InIdx   int
	GradIdx int
	Label   string
}

// LamGradResult summarizes exhaustive G4 central-FD + VJP backend parity (`G2`/`G5`/`G6`) for one kernel problem.
type LamGradResult struct {
	ProblemID    string
	VJPSelector  string
	Synthesized  bool
	Skipped      bool
	SkipReason   string
	Passed       int
	Total        int
	ActiveCoords int
	MedianRelErr float64
	MaxRelErr    float64
	WorstCoord   string
	Tol          float64
	IsG3         bool
	G3Budget     string
	Error        string
}

func isSynthesizedVJPKernel(kernMap map[string]ast.KernelDecl, sel string) bool {
	for _, suf := range []string{".fwd", ".bwd", ".vjp"} {
		if strings.HasSuffix(sel, suf) && len(sel) > len(suf) {
			base := strings.TrimSuffix(sel, suf)
			if _, ok := kernMap[base]; ok {
				return true
			}
		}
	}
	if strings.HasSuffix(sel, "vjp:") && len(sel) > len("vjp:") {
		base := strings.TrimSuffix(sel, "vjp:")
		if _, ok := kernMap[base]; ok {
			return true
		}
	}
	if strings.HasSuffix(sel, "Vjp:") && len(sel) > len("Vjp:") {
		base := strings.TrimSuffix(sel, "Vjp:")
		if _, ok := kernMap[base]; ok {
			return true
		}
	}
	return false
}

func expectedVJPSelector(kd ast.KernelDecl) string {
	if len(kd.Keywords) == 0 {
		return kd.Selector + "Vjp:"
	}
	return kd.Selector + "vjp:"
}

func appendZeroCotCoordPairs(pShape Shape, prefix string, inOff *int, out *[]GradCoordPair) {
	switch pShape.Kind {
	case KindZeroCot:
		return
	case KindFloat, KindFloat64, KindFloatLit:
		*out = append(*out, GradCoordPair{
			InIdx:   *inOff,
			GradIdx: -1,
			Label:   prefix,
		})
		*inOff++
	case KindInt, KindBool:
		*inOff++
	case KindPair:
		appendZeroCotCoordPairs(*pShape.Left, prefix+".0", inOff, out)
		appendZeroCotCoordPairs(*pShape.Right, prefix+".1", inOff, out)
	case KindShape:
		for i := range pShape.SlotShapes {
			appendZeroCotCoordPairs(pShape.SlotShapes[i], prefix+"."+pShape.SlotNames[i], inOff, out)
		}
	case KindArray:
		for i := 0; i < pShape.ArrayLen; i++ {
			appendZeroCotCoordPairs(*pShape.Elem, fmt.Sprintf("%s[%d]", prefix, i), inOff, out)
		}
	}
}

func collectActiveCoordPairs(pShape, cShape Shape, prefix string, inOff, gradOff *int, out *[]GradCoordPair) error {
	if cShape.Kind == KindZeroCot {
		appendZeroCotCoordPairs(pShape, prefix, inOff, out)
		return nil
	}
	switch pShape.Kind {
	case KindZeroCot:
		return fmt.Errorf("parameter %s has shape ZeroCot, but VJP cotangent has %s", prefix, cShape.String())
	case KindFloat, KindFloat64, KindFloatLit:
		if !IsFloatKind(cShape.Kind) {
			return fmt.Errorf("parameter %s has float shape %s, but VJP cotangent has non-float %s", prefix, pShape.String(), cShape.String())
		}
		*out = append(*out, GradCoordPair{
			InIdx:   *inOff,
			GradIdx: *gradOff,
			Label:   prefix,
		})
		*inOff++
		*gradOff++
		return nil
	case KindInt, KindBool:
		if cShape.Kind != pShape.Kind {
			return fmt.Errorf("parameter %s has shape %s, but VJP cotangent has %s", prefix, pShape.String(), cShape.String())
		}
		// Mixed float+int `.lam` value shape slot (`Cot(S) == S`): occupies 1 slot in both buffers, not differentiable.
		*inOff++
		*gradOff++
		return nil
	case KindPair:
		if cShape.Kind != KindPair {
			return fmt.Errorf("parameter %s has tuple shape %s, but VJP cotangent has %s", prefix, pShape.String(), cShape.String())
		}
		if err := collectActiveCoordPairs(*pShape.Left, *cShape.Left, prefix+".0", inOff, gradOff, out); err != nil {
			return err
		}
		return collectActiveCoordPairs(*pShape.Right, *cShape.Right, prefix+".1", inOff, gradOff, out)
	case KindShape:
		if cShape.Kind != KindShape || len(pShape.SlotShapes) != len(cShape.SlotShapes) {
			return fmt.Errorf("parameter %s has shape %s (%d slots), but VJP cotangent has %s",
				prefix, pShape.String(), len(pShape.SlotShapes), cShape.String())
		}
		for i := range pShape.SlotShapes {
			sName := pShape.SlotNames[i]
			if err := collectActiveCoordPairs(pShape.SlotShapes[i], cShape.SlotShapes[i], prefix+"."+sName, inOff, gradOff, out); err != nil {
				return err
			}
		}
		return nil
	case KindArray:
		if cShape.Kind != KindArray || pShape.ArrayLen != cShape.ArrayLen {
			return fmt.Errorf("parameter %s has array shape %s, but VJP cotangent has %s",
				prefix, pShape.String(), cShape.String())
		}
		for i := 0; i < pShape.ArrayLen; i++ {
			if err := collectActiveCoordPairs(*pShape.Elem, *cShape.Elem, fmt.Sprintf("%s[%d]", prefix, i), inOff, gradOff, out); err != nil {
				return err
			}
		}
		return nil
	}
	return nil
}

// buildDeterministicCotangentSeed synthesizes a smooth, mixed-sign non-zero cotangent seed `dOut` matching `outShape`,
// along with its flat 64-bit `double` directional weights `w` (`len == FlatCount64(outShape)`).
// `f32` leaves are quantized to exact IEEE binary32 so `TargetC` (`double*`) and `TargetMetal` (`float*`) receive identical `dOut` values.
func buildDeterministicCotangentSeed(outShape Shape) (dOutVal Value, weights []float64, numFloatLeaves int) {
	totalFloats := countTotalFloatLeaves(outShape)
	floatIdx := 0
	var build func(s Shape) Value
	build = func(s Shape) Value {
		switch s.Kind {
		case KindZeroCot:
			return ZeroCotVal()
		case KindFloat, KindFloatLit:
			var w float64
			if totalFloats == 1 {
				w = 0.734375 // exact dyadic 47/64 != 1.0 so dropped/squared dOut cannot pass undetected
			} else {
				sign := 1.0
				if floatIdx%2 == 1 {
					sign = -1.0
				}
				raw := sign * (0.65 + 0.35*math.Cos(1.13*float64(floatIdx)+0.29))
				w = float64(float32(raw))
			}
			floatIdx++
			numFloatLeaves++
			weights = append(weights, w)
			return FloatVal64(w)
		case KindFloat64:
			var w float64
			if totalFloats == 1 {
				w = 0.734375 // exact dyadic 47/64 != 1.0 so dropped/squared dOut cannot pass undetected
			} else {
				sign := 1.0
				if floatIdx%2 == 1 {
					sign = -1.0
				}
				w = sign * (0.65 + 0.35*math.Cos(1.13*float64(floatIdx)+0.29))
			}
			floatIdx++
			numFloatLeaves++
			weights = append(weights, w)
			return Float64Val(w)
		case KindInt:
			weights = append(weights, 0.0)
			return IntVal(0)
		case KindBool:
			weights = append(weights, 0.0)
			return BoolVal(false)
		case KindPair:
			l := build(*s.Left)
			r := build(*s.Right)
			pv, _ := PairVal(l, r)
			return pv
		case KindShape:
			fields := make([]Value, len(s.SlotShapes))
			for i, sl := range s.SlotShapes {
				fields[i] = build(sl)
			}
			sv, _ := ShapeVal(s, fields)
			return sv
		case KindArray:
			elems := make([]Value, s.ArrayLen)
			for i := 0; i < s.ArrayLen; i++ {
				elems[i] = build(*s.Elem)
			}
			av, _ := ArrayVal(elems)
			return av
		}
		return ZeroCotVal()
	}
	dOutVal = build(outShape)
	return dOutVal, weights, numFloatLeaves
}

func scaleFloatLeavesValue(v Value, factor float64) Value {
	switch v.Kind {
	case KindFloat, KindFloatLit:
		return FloatVal64(v.AsF64() * factor)
	case KindFloat64:
		return Float64Val(v.AsF64() * factor)
	case KindPair:
		l := scaleFloatLeavesValue(*v.Left, factor)
		r := scaleFloatLeavesValue(*v.Right, factor)
		pv, _ := PairVal(l, r)
		pv.Shape = v.Shape
		return pv
	case KindShape:
		fields := make([]Value, len(v.Fields))
		for i, fv := range v.Fields {
			fields[i] = scaleFloatLeavesValue(fv, factor)
		}
		sv, _ := ShapeVal(v.Shape, fields)
		return sv
	case KindArray:
		elems := make([]Value, len(v.Elems))
		for i, ev := range v.Elems {
			elems[i] = scaleFloatLeavesValue(ev, factor)
		}
		av, _ := ArrayVal(elems)
		av.Shape = v.Shape
		return av
	}
	return v
}

func countTotalFloatLeaves(s Shape) int {
	switch s.Kind {
	case KindFloat, KindFloat64, KindFloatLit:
		return 1
	case KindPair:
		return countTotalFloatLeaves(*s.Left) + countTotalFloatLeaves(*s.Right)
	case KindShape:
		sum := 0
		for _, sl := range s.SlotShapes {
			sum += countTotalFloatLeaves(sl)
		}
		return sum
	case KindArray:
		return s.ArrayLen * countTotalFloatLeaves(*s.Elem)
	default:
		return 0
	}
}

func resolveConcreteVJPShapes(c *ast.Corpus, vjpKD ast.KernelDecl, vjpInVals []Value) ([]Shape, Shape, error) {
	return resolveConcreteVJPShapesWithDims(c, vjpKD, vjpInVals, nil)
}

func resolveConcreteVJPShapesWithDims(c *ast.Corpus, vjpKD ast.KernelDecl, vjpInVals []Value, extraDims map[string]int) ([]Shape, Shape, error) {
	if len(vjpInVals) != len(vjpKD.Params) {
		return nil, Shape{}, fmt.Errorf("VJP kernel %s expects %d inputs, got %d", vjpKD.Selector, len(vjpKD.Params), len(vjpInVals))
	}
	dims := map[string]int{}
	for k, v := range extraDims {
		dims[k] = v
	}
	anonBind := 0
	var bind func(t ast.TypeExpr, v Value) error
	bind = func(t ast.TypeExpr, v Value) error {
		switch t.Kind {
		case ast.TypeArray:
			if v.Kind != KindArray {
				return fmt.Errorf("expected Array for %s, got %s", ast.FormatTypeExpr(t), v.Shape.String())
			}
			n := len(v.Elems)
			if t.Dim.IsEmpty {
				k := fmt.Sprintf("_anon_%d", anonBind)
				anonBind++
				dims[k] = n
			} else if len(t.Dim.Atoms) == 1 {
				atom := t.Dim.Atoms[0]
				if _, err := strconv.Atoi(atom); err != nil {
					dims[atom] = n
				}
			}
			if t.Elem != nil && n > 0 {
				return bind(*t.Elem, v.Elems[0])
			}
		case ast.TypeNamed:
			if v.Kind == KindShape && len(v.Shape.TypeArgs) == len(t.TypeArgs) {
				for i, arg := range t.TypeArgs {
					if len(arg.Atoms) == 1 {
						if n, err := strconv.Atoi(v.Shape.TypeArgs[i]); err == nil {
							if _, isLit := strconv.Atoi(arg.Atoms[0]); isLit != nil {
								dims[arg.Atoms[0]] = n
							}
						}
					}
				}
			}
		case ast.TypeTuple:
			cur := v
			for i := 0; i < len(t.Tuple)-1; i++ {
				if cur.Kind != KindPair {
					return nil
				}
				if err := bind(t.Tuple[i], *cur.Left); err != nil {
					return err
				}
				cur = *cur.Right
			}
			if len(t.Tuple) > 0 {
				return bind(t.Tuple[len(t.Tuple)-1], cur)
			}
		}
		return nil
	}
	for i, p := range vjpKD.Params {
		if err := bind(p.Type, vjpInVals[i]); err != nil {
			return nil, Shape{}, err
		}
	}
	inShapes := make([]Shape, len(vjpInVals))
	for i, v := range vjpInVals {
		inShapes[i] = v.Shape
	}
	anonResolve := 0
	outShape, err := ResolveTypeExpr(c, vjpKD.ReturnType, dims, &anonResolve, false)
	if err != nil {
		return nil, Shape{}, err
	}
	return inShapes, outShape, nil
}

type fdCoordStats struct {
	medianRelErr float64
	maxRelErr    float64
	worstCoord   string
	worstAD      float64
	worstFD      float64
}

func runExhaustiveC99CentralFD(
	cWork *ast.Corpus,
	primalKD ast.KernelDecl,
	inShapes []Shape,
	outShape Shape,
	vjpKD ast.KernelDecl,
	vjpInShapes []Shape,
	vjpOutShape Shape,
	inVals []Value,
	dOutVal Value,
	outWeights []float64,
	coords []GradCoordPair,
) (cGradVal Value, stats fdCoordStats, err error) {
	if !HasCCompiler() {
		return Value{}, fdCoordStats{}, fmt.Errorf("lam check -grad requires a working C99 compiler (`clang`) for 64-bit central finite differences")
	}

	primalCK, err := CompileKernelNamed(cWork, primalKD, inShapes, outShape, TargetC, "lam_fd_primal", false)
	if err != nil {
		return Value{}, fdCoordStats{}, fmt.Errorf("compile C99 primal %s: %w", primalKD.Selector, err)
	}
	vjpCK, err := CompileKernelNamed(cWork, vjpKD, vjpInShapes, vjpOutShape, TargetC, "lam_fd_vjp", false)
	if err != nil {
		return Value{}, fdCoordStats{}, fmt.Errorf("compile C99 VJP %s: %w", vjpKD.Selector, err)
	}

	var xFlat, wFlat []float64
	for _, v := range inVals {
		FlattenValue64(v, &xFlat)
	}
	FlattenValue64(dOutVal, &wFlat)
	if len(wFlat) != len(outWeights) {
		return Value{}, fdCoordStats{}, fmt.Errorf("internal error: dOut flat length %d != weights length %d", len(wFlat), len(outWeights))
	}

	tmpDir, err := os.MkdirTemp("", "lam_fd_*")
	if err != nil {
		return Value{}, fdCoordStats{}, err
	}
	defer os.RemoveAll(tmpDir)

	xPath := filepath.Join(tmpDir, "x.bin")
	dOutPath := filepath.Join(tmpDir, "dout.bin")
	wPath := filepath.Join(tmpDir, "w.bin")
	idxPath := filepath.Join(tmpDir, "coords.bin")
	gradOutPath := filepath.Join(tmpDir, "grad_c.bin")
	fdOutPath := filepath.Join(tmpDir, "fd_report.bin")

	if err := writeFloat64File(xPath, xFlat); err != nil {
		return Value{}, fdCoordStats{}, err
	}
	if err := writeFloat64File(dOutPath, wFlat); err != nil {
		return Value{}, fdCoordStats{}, err
	}
	if err := writeFloat64File(wPath, outWeights); err != nil {
		return Value{}, fdCoordStats{}, err
	}

	numCoords := len(coords)
	idxBuf := make([]byte, numCoords*8)
	for i, cp := range coords {
		binary.LittleEndian.PutUint32(idxBuf[i*8:], uint32(cp.InIdx))
		binary.LittleEndian.PutUint32(idxBuf[i*8+4:], uint32(cp.GradIdx))
	}
	if err := os.WriteFile(idxPath, idxBuf, 0644); err != nil {
		return Value{}, fdCoordStats{}, err
	}

	pIn := primalCK.InFloats
	pOut := primalCK.OutFloats
	vIn := vjpCK.InFloats
	vOut := vjpCK.OutFloats

	fdPreamble := cOracleRuntimeHelpers
	if primalCK.UsesDD64 || vjpCK.UsesDD64 {
		fdPreamble += cOracleDD64Wrappers
	}
	driverSrc := "#include <math.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n" +
		fdPreamble + "\n" + primalCK.Source + "\n" + vjpCK.Source + fmt.Sprintf(`

typedef struct {
    double ad;
    double fd[4];
    uint32_t valid_mask;
    uint32_t pad;
} fd_rec_t;

static double dot_weights(const double* w, const double* y, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        if (w[i] != 0.0) {
            s += w[i] * y[i];
        }
    }
    return s;
}

int main(int argc, char** argv) {
    (void)argc;
    const int p_in = %d;
    const int p_out = %d;
    const int v_in = %d;
    const int v_out = %d;
    const int n_coords = %d;

    double* x = (double*)calloc((size_t)(p_in > 0 ? p_in : 1), sizeof(double));
    double* dout = (double*)calloc((size_t)(p_out > 0 ? p_out : 1), sizeof(double));
    double* w = (double*)calloc((size_t)(p_out > 0 ? p_out : 1), sizeof(double));
    double* y0 = (double*)calloc((size_t)(p_out > 0 ? p_out : 1), sizeof(double));
    double* yp = (double*)calloc((size_t)(p_out > 0 ? p_out : 1), sizeof(double));
    double* ym = (double*)calloc((size_t)(p_out > 0 ? p_out : 1), sizeof(double));
    double* vjp_in = (double*)calloc((size_t)(v_in > 0 ? v_in : 1), sizeof(double));
    double* grad1 = (double*)calloc((size_t)(v_out > 0 ? v_out : 1), sizeof(double));
    double* grad2 = (double*)calloc((size_t)(v_out > 0 ? v_out : 1), sizeof(double));
    int32_t* pairs = (int32_t*)calloc((size_t)(n_coords > 0 ? n_coords * 2 : 2), sizeof(int32_t));

    FILE* fx = fopen(argv[1], "rb");
    if (!fx) return 1;
    if (p_in > 0) fread(x, sizeof(double), (size_t)p_in, fx);
    fclose(fx);

    FILE* fd = fopen(argv[2], "rb");
    if (!fd) return 2;
    if (p_out > 0) fread(dout, sizeof(double), (size_t)p_out, fd);
    fclose(fd);

    FILE* fw = fopen(argv[3], "rb");
    if (!fw) return 3;
    if (p_out > 0) fread(w, sizeof(double), (size_t)p_out, fw);
    fclose(fw);

    FILE* fc = fopen(argv[4], "rb");
    if (!fc) return 4;
    if (n_coords > 0) fread(pairs, sizeof(int32_t), (size_t)(n_coords * 2), fc);
    fclose(fc);

    uint32_t fault_p = 0u;
    lam_fd_primal(x, y0, &fault_p);
    if (fault_p != 0u) {
        fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fault_p);
        return 70;
    }
    double f0 = dot_weights(w, y0, p_out);

    if (p_in > 0) memcpy(vjp_in, x, (size_t)p_in * sizeof(double));
    if (p_out > 0 && p_in + p_out <= v_in) memcpy(vjp_in + p_in, dout, (size_t)p_out * sizeof(double));

    uint32_t fault_v1 = 0u, fault_v2 = 0u;
    lam_fd_vjp(vjp_in, grad1, &fault_v1);
    lam_fd_vjp(vjp_in, grad2, &fault_v2);
    if (fault_v1 != fault_v2) {
        fprintf(stderr, "LAM_G5_MISMATCH: vjp fault1=0x%%x fault2=0x%%x\n", fault_v1, fault_v2);
        return 71;
    }
    if (fault_v1 != 0u) {
        fprintf(stderr, "LAM_FAULT_BITS=0x%%x\n", fault_v1);
        return 70;
    }
    if (v_out > 0 && memcmp(grad1, grad2, (size_t)v_out * sizeof(double)) != 0) {
        fprintf(stderr, "LAM_G5_MISMATCH: repeat C99 VJP output bytes differed\n");
        return 71;
    }

    FILE* fg = fopen(argv[5], "wb");
    if (!fg) return 5;
    if (v_out > 0) fwrite(grad1, sizeof(double), (size_t)v_out, fg);
    fclose(fg);

    static const double kSteps[4] = { 1e-4, 1e-5, 1e-6, 1e-7 };
    fd_rec_t* recs = (fd_rec_t*)calloc((size_t)(n_coords > 0 ? n_coords : 1), sizeof(fd_rec_t));
    for (int k = 0; k < n_coords; k++) {
        int in_idx = pairs[k * 2];
        int g_idx = pairs[k * 2 + 1];
        double x0 = x[in_idx];
        double scale = fabs(x0) > 1.0 ? fabs(x0) : 1.0;
        recs[k].ad = (g_idx >= 0) ? grad1[g_idx] : 0.0;
        uint32_t vmask = 0u;
        for (int s = 0; s < 4; s++) {
            double h = kSteps[s] * scale;
            double xp = x0 + h;
            double xm = x0 - h;
            double two_h = xp - xm;
            uint32_t fp = 0u, fm = 0u;
            x[in_idx] = xp;
            lam_fd_primal(x, yp, &fp);
            x[in_idx] = xm;
            lam_fd_primal(x, ym, &fm);
            x[in_idx] = x0;
            if (fp == 0u && fm == 0u && two_h != 0.0) {
                double df = dot_weights(w, yp, p_out) - dot_weights(w, ym, p_out);
                double fd_val = df / two_h;
                if (isfinite(fd_val)) {
                    recs[k].fd[s] = fd_val;
                    vmask |= (1u << s);
                }
            }
        }
        recs[k].valid_mask = vmask;
    }

    FILE* fr = fopen(argv[6], "wb");
    if (!fr) return 6;
    fwrite(&f0, sizeof(double), 1, fr);
    if (n_coords > 0) fwrite(recs, sizeof(fd_rec_t), (size_t)n_coords, fr);
    fclose(fr);
    return 0;
}
`, pIn, pOut, vIn, vOut, numCoords)

	cPath := filepath.Join(tmpDir, "fd_driver.c")
	binPath := filepath.Join(tmpDir, "fd_driver")
	if err := os.WriteFile(cPath, []byte(driverSrc), 0644); err != nil {
		return Value{}, fdCoordStats{}, err
	}
	cmd, err := cCompileCommand(binPath, cPath, false)
	if err != nil {
		return Value{}, fdCoordStats{}, err
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		return Value{}, fdCoordStats{}, fmt.Errorf("clang C99 FD harness compile failed: %v\n%s", err, string(out))
	}
	runCmd := exec.Command(binPath, xPath, dOutPath, wPath, idxPath, gradOutPath, fdOutPath)
	if out, err := runCmd.CombinedOutput(); err != nil {
		if fErr := parseRunnerFaultOutput("c", string(out)); fErr != nil {
			return Value{}, fdCoordStats{}, fErr
		}
		return Value{}, fdCoordStats{}, fmt.Errorf("C99 FD harness execution failed: %v (%s)", err, strings.TrimSpace(string(out)))
	}

	gradFlat, err := readFloat64File(gradOutPath, vOut)
	if err != nil {
		return Value{}, fdCoordStats{}, err
	}
	off := 0
	cGradVal = UnflattenValue64(vjpOutShape, gradFlat, &off)

	if numCoords == 0 {
		return cGradVal, fdCoordStats{}, nil
	}

	repBytes, err := os.ReadFile(fdOutPath)
	if err != nil {
		return Value{}, fdCoordStats{}, err
	}
	wantBytes := 8 + numCoords*48 // sizeof(double) + numCoords * sizeof(fd_rec_t = 48)
	if len(repBytes) != wantBytes {
		return Value{}, fdCoordStats{}, fmt.Errorf("FD report size mismatch: got %d bytes, want %d", len(repBytes), wantBytes)
	}
	f0 := math.Float64frombits(binary.LittleEndian.Uint64(repBytes[:8]))

	ads := make([]float64, numCoords)
	fds := make([][4]float64, numCoords)
	vmasks := make([]uint32, numCoords)
	maxAbsGrad := 0.0
	for k := 0; k < numCoords; k++ {
		base := 8 + k*48
		ad := math.Float64frombits(binary.LittleEndian.Uint64(repBytes[base:]))
		ads[k] = ad
		if math.Abs(ad) > maxAbsGrad {
			maxAbsGrad = math.Abs(ad)
		}
		for s := 0; s < 4; s++ {
			fds[k][s] = math.Float64frombits(binary.LittleEndian.Uint64(repBytes[base+8+s*8:]))
		}
		vmasks[k] = binary.LittleEndian.Uint32(repBytes[base+40:])
	}

	scaleRef := math.Max(1.0, math.Max(math.Abs(f0), maxAbsGrad))
	refFloor := 1e-6 * scaleRef

	relErrs := make([]float64, numCoords)
	stats.maxRelErr = -1.0
	for k := 0; k < numCoords; k++ {
		vm := vmasks[k]
		if vm == 0 {
			return cGradVal, fdCoordStats{}, fmt.Errorf("coordinate #%d (%s): all 4 central-FD step perturbations faulted", k, coords[k].Label)
		}
		bestErr := math.Inf(1)
		bestFD := 0.0
		ad := ads[k]
		for s := 0; s < 4; s++ {
			if (vm & (1 << uint(s))) == 0 {
				continue
			}
			fdVal := fds[k][s]
			denom := math.Max(refFloor, math.Max(math.Abs(ad), math.Abs(fdVal)))
			re := math.Abs(ad-fdVal) / denom
			if re < bestErr {
				bestErr = re
				bestFD = fdVal
			}
		}
		relErrs[k] = bestErr
		if bestErr > stats.maxRelErr {
			stats.maxRelErr = bestErr
			stats.worstCoord = coords[k].Label
			stats.worstAD = ad
			stats.worstFD = bestFD
		}
	}

	sorted := append([]float64(nil), relErrs...)
	sort.Float64s(sorted)
	if numCoords%2 == 1 {
		stats.medianRelErr = sorted[numCoords/2]
	} else {
		stats.medianRelErr = 0.5 * (sorted[numCoords/2-1] + sorted[numCoords/2])
	}
	return cGradVal, stats, nil
}

// VerifyLamCorpusGrad runs Step 4's exhaustive full-coordinate step-scanned central-FD harness (`G4`,
// `median <= 1e-5`, `max <= 1e-4` against the 64-bit C99 primal across `h in {1e-4, 1e-5, 1e-6, 1e-7} * max(1, |x_i|)`)
// and checks every `vjp:` entrypoint across the selected backends (`G2` `1e-6` Metal/c-emu parity, `G5` bit-identity, `G6` fault parity).
func VerifyLamCorpusGrad(c *ast.Corpus, probs []LamProblem, requireAll bool, backend string) ([]LamGradResult, error) {
	switch backend {
	case "vm", "c", "c-emu", "metal", "both", "all":
	default:
		return nil, fmt.Errorf("invalid backend %q (expected \"vm\", \"c\", \"c-emu\", \"metal\", \"both\", or \"all\")", backend)
	}
	InitLamPrimitives()
	if c != nil && c.Dialect == ast.DialectScala {
		if err := SynthesizeScalaCorpusGrads(c); err != nil {
			return nil, err
		}
	}
	if err := c.ValidateAndSortDAG(); err != nil {
		return nil, err
	}
	kernMap := c.KernelMap()

	runVM := backend == "vm" || backend == "both" || backend == "all"
	runC := backend == "c" || backend == "both" || backend == "all"
	runCEmu := backend == "c-emu" || backend == "all"
	runMetal := backend == "metal" || backend == "all"

	var results []LamGradResult
	var firstErr error

	for _, p := range probs {
		kd, hasKern := kernMap[p.ID]
		if !hasKern {
			if requireAll {
				msg := fmt.Sprintf("missing kernel %s", p.ID)
				results = append(results, LamGradResult{ProblemID: p.ID, Total: len(p.Tests), Error: msg})
				if firstErr == nil {
					firstErr = fmt.Errorf("%s", msg)
				}
			}
			continue
		}

		if isSynthesizedVJPKernel(kernMap, kd.Selector) {
			results = append(results, LamGradResult{
				ProblemID:   p.ID,
				VJPSelector: kd.Selector,
				Skipped:     true,
				SkipReason:  "first-class VJP fixture (verified by lam check)",
			})
			continue
		}

		tol := p.Tol
		if tol == 0 {
			tol = DefaultG2Tol
		}
		budget := strings.TrimSpace(p.G3Budget)
		isG3 := tol > DefaultG2Tol

		if p.GradSkip {
			reason := strings.TrimSpace(p.GradSkipReason)
			if reason == "" {
				msg := "grad_skip=true requires a non-empty \"grad_skip_reason\" justification"
				results = append(results, LamGradResult{
					ProblemID: p.ID,
					Total:     len(p.Tests),
					Tol:       tol,
					IsG3:      isG3,
					G3Budget:  budget,
					Error:     msg,
				})
				if firstErr == nil {
					firstErr = fmt.Errorf("problem %s: %s", p.ID, msg)
				}
				continue
			}
			results = append(results, LamGradResult{
				ProblemID:  p.ID,
				Skipped:    true,
				SkipReason: reason,
				Tol:        tol,
				IsG3:       isG3,
				G3Budget:   budget,
			})
			continue
		}

		vjpSel := expectedVJPSelector(kd)
		cWork := c
		var vjpKD ast.KernelDecl
		synthesized := false
		if c.Dialect == ast.DialectScala {
			vjpSel = kd.Selector + ".vjp"
			existingVJP, ok := kernMap[vjpSel]
			if !ok {
				results = append(results, LamGradResult{
					ProblemID:  p.ID,
					Skipped:    true,
					SkipReason: "kernel not annotated @grad",
					Tol:        tol,
					IsG3:       isG3,
					G3Budget:   budget,
				})
				continue
			}
			vjpKD = existingVJP
			synthesized = existingVJP.IsSynthesized
		} else if existingVJP, ok := kernMap[vjpSel]; ok && len(p.GradActive) == 0 {
			vjpKD = existingVJP
		} else {
			gr, err := DifferentiateTarget(c, "kernel."+kd.Selector, GradOptions{
				ActiveMask: p.GradActive,
			})
			if err != nil {
				msg := fmt.Sprintf("lam grad synthesis failed: %v", err)
				results = append(results, LamGradResult{
					ProblemID: p.ID,
					Total:     len(p.Tests),
					Tol:       tol,
					IsG3:      isG3,
					G3Budget:  budget,
					Error:     msg,
				})
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s: %s", p.ID, msg)
				}
				continue
			}
			cWork = c.Clone()
			// Strip any pre-existing resident AuxCot / Grad shape or VJP kernel of the same name (e.g. when `grad_active`
			// re-synthesizes a masked VJP for a problem whose unmasked VJP already resides in the corpus).
			replaceShapes := map[string]bool{gr.GradShapeDecl.Name: true}
			for _, aux := range gr.AuxShapeDecls {
				replaceShapes[aux.Name] = true
			}
			filteredShapes := cWork.Shapes[:0]
			for _, sd := range cWork.Shapes {
				if !replaceShapes[sd.Name] {
					filteredShapes = append(filteredShapes, sd)
				}
			}
			filteredShapes = append(filteredShapes, gr.AuxShapeDecls...)
			cWork.Shapes = append(filteredShapes, gr.GradShapeDecl)
			filteredKernels := cWork.Kernels[:0]
			for _, existingKD := range cWork.Kernels {
				if existingKD.Selector != gr.VJPKernel.Selector {
					filteredKernels = append(filteredKernels, existingKD)
				}
			}
			cWork.Kernels = append(filteredKernels, *gr.VJPKernel)
			if err := cWork.ValidateAndSortDAG(); err != nil {
				msg := fmt.Sprintf("synthesized VJP failed DAG validation: %v", err)
				results = append(results, LamGradResult{
					ProblemID:   p.ID,
					VJPSelector: gr.VJPKernel.Selector,
					Synthesized: true,
					Total:       len(p.Tests),
					Error:       msg,
				})
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s: %s", p.ID, msg)
				}
				continue
			}
			vjpKD = *gr.VJPKernel
			vjpSel = vjpKD.Selector
			synthesized = true
		}

		validTotal := 0
		var missingTestSkipErr string
		var testSkipReasons []string
		for tIdx, tc := range p.Tests {
			if tc.GradSkip {
				r := strings.TrimSpace(tc.GradSkipReason)
				if r == "" {
					r = strings.TrimSpace(p.GradSkipReason)
				}
				if r == "" {
					missingTestSkipErr = fmt.Sprintf("test #%d: grad_skip=true requires a non-empty \"grad_skip_reason\" justification", tIdx+1)
					break
				}
				testSkipReasons = append(testSkipReasons, r)
				continue
			}
			if strings.TrimSpace(tc.Fault) == "" {
				validTotal++
			}
		}
		if missingTestSkipErr != "" {
			results = append(results, LamGradResult{
				ProblemID:   p.ID,
				VJPSelector: vjpSel,
				Synthesized: synthesized,
				Total:       len(p.Tests),
				Tol:         tol,
				IsG3:        isG3,
				G3Budget:    budget,
				Error:       missingTestSkipErr,
			})
			if firstErr == nil {
				firstErr = fmt.Errorf("problem %s: %s", p.ID, missingTestSkipErr)
			}
			continue
		}
		if validTotal == 0 {
			skipReason := "no non-fault primal tests to differentiate"
			if len(testSkipReasons) > 0 {
				skipReason = testSkipReasons[0]
			}
			results = append(results, LamGradResult{
				ProblemID:   p.ID,
				VJPSelector: vjpSel,
				Synthesized: synthesized,
				Skipped:     true,
				SkipReason:  skipReason,
				Tol:         tol,
				IsG3:        isG3,
				G3Budget:    budget,
			})
			continue
		}

		res := LamGradResult{
			ProblemID:   p.ID,
			VJPSelector: vjpSel,
			Synthesized: synthesized,
			Total:       validTotal,
			Tol:         tol,
			IsG3:        isG3,
			G3Budget:    budget,
		}

		if cWork.IsLay {
			if fatalErr := verifyLayProblemGrad(cWork, kd, vjpKD, p, tol, runVM, runC, runCEmu, runMetal, &res); fatalErr != nil {
				return nil, fatalErr
			}
			if res.Error != "" && firstErr == nil {
				firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
			}
			results = append(results, res)
			continue
		}

		for tIdx, tc := range p.Tests {
			if strings.TrimSpace(tc.Fault) != "" || tc.GradSkip {
				continue
			}
			inVals, inShapes, _, outShape, err := SpecializeKernelFromJSON(c, kd, tc.In, tc.Out)
			if err != nil {
				return nil, fmt.Errorf("kernel %s test #%d: %w", p.ID, tIdx+1, err)
			}

			dOutVal, outWeights, numOutFloats := buildDeterministicCotangentSeed(outShape)
			var vjpInVals []Value
			if len(kd.Keywords) == 0 {
				vjpInVals = []Value{dOutVal}
			} else {
				vjpInVals = append(append([]Value(nil), inVals...), dOutVal)
			}
			vjpInShapes, vjpOutShape, err := resolveConcreteVJPShapes(cWork, vjpKD, vjpInVals)
			if err != nil {
				res.Error = fmt.Sprintf("test #%d: resolve VJP shapes: %v", tIdx+1, err)
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}

			if vjpOutShape.Kind != KindShape || len(vjpOutShape.SlotShapes) != len(inShapes) {
				res.Error = fmt.Sprintf("test #%d: VJP %s return type %s must be a %d-slot cotangent shape matching primal parameters",
					tIdx+1, vjpSel, vjpOutShape.String(), len(inShapes))
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}
			if len(p.GradActive) > 0 && len(p.GradActive) != len(inShapes) {
				res.Error = fmt.Sprintf("test #%d: grad_active mask length %d != parameter count %d",
					tIdx+1, len(p.GradActive), len(inShapes))
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}

			var coords []GradCoordPair
			expectedActiveFloats := 0
			if numOutFloats > 0 {
				inOff, gradOff := 0, 0
				var pairErr error
				for i, pDecl := range kd.Params {
					isActive := len(p.GradActive) == 0 || p.GradActive[i]
					if !isActive {
						if vjpOutShape.SlotShapes[i].Kind != KindZeroCot {
							pairErr = fmt.Errorf("inactive parameter %q expected ZeroCot slot, got %s",
								pDecl.Name, vjpOutShape.SlotShapes[i].String())
							break
						}
						inOff += FlatCount64(inShapes[i])
						continue
					}
					expectedActiveFloats += countTotalFloatLeaves(inShapes[i])
					if err := collectActiveCoordPairs(inShapes[i], vjpOutShape.SlotShapes[i], pDecl.Name, &inOff, &gradOff, &coords); err != nil {
						pairErr = err
						break
					}
				}
				if pairErr == nil && len(coords) != expectedActiveFloats {
					pairErr = fmt.Errorf("paired %d active float coordinates from VJP %s return shape %s, expected %d",
						len(coords), vjpSel, vjpOutShape.String(), expectedActiveFloats)
				}
				if pairErr != nil {
					res.Error = fmt.Sprintf("test #%d: VJP %s cotangent pairing failed: %v", tIdx+1, vjpSel, pairErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}
			if len(coords) > res.ActiveCoords {
				res.ActiveCoords = len(coords)
			}

			cGradVal, stats, err := runExhaustiveC99CentralFD(
				cWork, kd, inShapes, outShape, vjpKD, vjpInShapes, vjpOutShape, inVals, dOutVal, outWeights, coords,
			)
			if err != nil {
				res.Error = fmt.Sprintf("test #%d (G4 C99 FD): %v", tIdx+1, err)
				if firstErr == nil {
					firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
				}
				break
			}

			if len(coords) > 0 {
				if stats.medianRelErr > res.MedianRelErr {
					res.MedianRelErr = stats.medianRelErr
				}
				if stats.maxRelErr >= res.MaxRelErr {
					res.MaxRelErr = stats.maxRelErr
					res.WorstCoord = stats.worstCoord
				}
				if stats.medianRelErr > G4MaxMedianRelErr || stats.maxRelErr > G4MaxWorstRelErr {
					res.Error = fmt.Sprintf("test #%d (G4 FD mismatch across %d coords): median=%.3e (limit %.0e), max=%.3e (limit %.0e) at %s (AD=%.10g vs FD=%.10g)",
						tIdx+1, len(coords), stats.medianRelErr, G4MaxMedianRelErr, stats.maxRelErr, G4MaxWorstRelErr,
						stats.worstCoord, stats.worstAD, stats.worstFD)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}

			// Verify compile-ability of VJP across non-executed targets & G2/G5/G6 execution parity across enabled targets:
			if !runCEmu {
				if _, ceErr := CompileKernel(cWork, vjpKD, vjpInShapes, vjpOutShape, TargetCEmu); ceErr != nil {
					res.Error = fmt.Sprintf("test #%d: c-emu compiler rejected VJP %s: %v", tIdx+1, vjpSel, ceErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}
			if !runMetal {
				if _, mErr := CompileKernel(cWork, vjpKD, vjpInShapes, vjpOutShape, TargetMetal); mErr != nil {
					res.Error = fmt.Sprintf("test #%d: Metal compiler rejected VJP %s: %v", tIdx+1, vjpSel, mErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}

			if runVM {
				vm := NewVM(cWork)
				vmGradVal, vmErr := vm.EvalKernel(vjpKD, vjpInVals)
				if vmErr != nil {
					res.Error = fmt.Sprintf("test #%d (vm VJP %s): %v", tIdx+1, vjpSel, vmErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
				vjpOracleTol := math.Min(OracleVMvsCTol, tol)
				if !ValuesApproxEqual(vmGradVal, cGradVal, vjpOracleTol, vjpOracleTol) {
					res.Error = fmt.Sprintf("test #%d (vm vs c 64-bit VJP mismatch > %g): vm=%s, c=%s",
						tIdx+1, vjpOracleTol, vmGradVal.String(), cGradVal.String())
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}
			if numOutFloats > 0 {
				const linScale = -1.75
				scaledDOut := scaleFloatLeavesValue(dOutVal, linScale)
				var scaledInVals []Value
				if len(kd.Keywords) == 0 {
					scaledInVals = []Value{scaledDOut}
				} else {
					scaledInVals = append(append([]Value(nil), inVals...), scaledDOut)
				}
				vmLin := NewVM(cWork)
				vmScaledGrad, sErr := vmLin.EvalKernel(vjpKD, scaledInVals)
				if sErr != nil {
					res.Error = fmt.Sprintf("test #%d (VJP linearity probe %s): %v", tIdx+1, vjpSel, sErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
				wantScaled := scaleFloatLeavesValue(cGradVal, linScale)
				linTol := math.Max(math.Min(OracleVMvsCTol, tol), 1e-6)
				if !ValuesApproxEqual(vmScaledGrad, wantScaled, linTol, linTol) {
					res.Error = fmt.Sprintf("test #%d (VJP non-linear in dOut at scale %g): got=%s, expected=%s",
						tIdx+1, linScale, vmScaledGrad.String(), wantScaled.String())
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}

			if runCEmu {
				cEmuGradVal, ceErr := EvalCompiledCEmuKernel(cWork, vjpKD, vjpInVals, vjpOutShape)
				if ceErr != nil {
					res.Error = fmt.Sprintf("test #%d (c-emu VJP %s): %v", tIdx+1, vjpSel, ceErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
				if !ValuesApproxEqual(cEmuGradVal, cGradVal, tol, tol) {
					res.Error = fmt.Sprintf("test #%d (c-emu vs 64-bit C VJP %s, tol=%g): c=%s, c-emu=%s",
						tIdx+1, vjpSel, tol, cGradVal.String(), cEmuGradVal.String())
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}

			if runMetal {
				metalGradVal, mErr := EvalCompiledMetalKernel(cWork, vjpKD, vjpInVals, vjpOutShape)
				if mErr != nil {
					res.Error = fmt.Sprintf("test #%d (metal VJP %s): %v", tIdx+1, vjpSel, mErr)
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
				if !ValuesApproxEqual(metalGradVal, cGradVal, tol, tol) {
					res.Error = fmt.Sprintf("test #%d (metal vs 64-bit C VJP %s, tol=%g): c=%s, metal=%s",
						tIdx+1, vjpSel, tol, cGradVal.String(), metalGradVal.String())
					if firstErr == nil {
						firstErr = fmt.Errorf("kernel %s %s", p.ID, res.Error)
					}
					break
				}
			}

			res.Passed++
		}
		results = append(results, res)
	}

	if c != nil && c.Dialect == ast.DialectScala {
		if err := verifyScalaCustomGradBlocks(c, probs, runVM, runC, runCEmu, runMetal, &results, &firstErr); err != nil {
			return nil, err
		}
	}
	return results, firstErr
}

// verifyScalaCustomGradBlocks directly FD-checks same-file custom `grad f` override blocks (including both
// `F32` and `F64` instantiations when `f` declares `[T: Float]`, `docs/language.md` §7.2 line 382).
func verifyScalaCustomGradBlocks(
	c *ast.Corpus,
	probs []LamProblem,
	runVM, runC, runCEmu, runMetal bool,
	results *[]LamGradResult,
	firstErr *error,
) error {
	probByID := map[string]LamProblem{}
	for _, p := range probs {
		probByID[p.ID] = p
	}
	for _, sp := range c.ScalaGradSpecs {
		if !sp.IsCustom || sp.IsKernel || !sp.IsRootPkg {
			continue
		}
		probLabel := sp.OrigName
		if sp.FloatParamName != "" && sp.FloatArgName != "" {
			probLabel = fmt.Sprintf("%s[%s]", sp.OrigName, sp.FloatArgName)
		}

		// Build synthetic root kernels delegating to `MonoPrimalSel`, `FwdMethodSel`, `BwdMethodSel`, and `VJPMethodSel`:
		cCustom := c.Clone()
		pNames := make([]string, len(sp.Params))
		for i, p := range sp.Params {
			pNames[i] = p.Name
		}
		dOutName := uniqueParamName("dOut", pNames)
		primalSel := "__custom_check__" + sp.MonoPrimalSel
		tapeSD := cCustom.ShapeMap()[sp.TapeShapeName]
		gradSD := cCustom.ShapeMap()[sp.GradShapeName]
		tapeTy := ShapeToTypeExprForLay(tapeSD)
		gradTy := ShapeToTypeExprForLay(gradSD)

		primalKD := ast.KernelDecl{
			Module:     sp.Module,
			IsLay:      true,
			Selector:   primalSel,
			DimParams:  append([]string(nil), sp.DimParams...),
			Params:     append([]ast.KernelParam(nil), sp.Params...),
			ReturnType: sp.ReturnType.Clone(),
			Body:       makeScalaModuleDelegateBody(sp.Module, sp.MonoPrimalSel, sp.DimParams, pNames),
		}
		fwdKD := ast.KernelDecl{
			Module:        sp.Module,
			IsLay:         true,
			IsSynthesized: true,
			Selector:      primalSel + ".fwd",
			DimParams:     append([]string(nil), sp.DimParams...),
			Params:        append([]ast.KernelParam(nil), sp.Params...),
			ReturnType:    ast.TypeExpr{Kind: ast.TypeTuple, Tuple: []ast.TypeExpr{sp.ReturnType.Clone(), tapeTy}},
			Body:          makeScalaModuleDelegateBody(sp.Module, sp.FwdMethodSel, sp.DimParams, pNames),
		}
		bwdKD := ast.KernelDecl{
			Module:        sp.Module,
			IsLay:         true,
			IsSynthesized: true,
			Selector:      primalSel + ".bwd",
			DimParams:     append([]string(nil), sp.DimParams...),
			Params: []ast.KernelParam{
				{Name: "tape", Type: tapeTy},
				{Name: "dOut", Type: sp.OutCotType.Clone()},
			},
			ReturnType: gradTy,
			Body:       makeScalaModuleDelegateBody(sp.Module, sp.BwdMethodSel, sp.DimParams, []string{"tape", "dOut"}),
		}
		vjpKD := ast.KernelDecl{
			Module:        sp.Module,
			IsLay:         true,
			IsSynthesized: true,
			Selector:      primalSel + ".vjp",
			DimParams:     append([]string(nil), sp.DimParams...),
			Params:        append(append([]ast.KernelParam(nil), sp.Params...), ast.KernelParam{Name: dOutName, Type: sp.OutCotType.Clone()}),
			ReturnType:    gradTy,
			Body:          makeScalaModuleDelegateBody(sp.Module, sp.VJPMethodSel, sp.DimParams, append(append([]string(nil), pNames...), dOutName)),
		}
		cCustom.Kernels = append(cCustom.Kernels, primalKD, fwdKD, bwdKD, vjpKD)
		if err := cCustom.ValidateAndSortDAG(); err != nil {
			return err
		}

		// Use named `problems.json` fixture if provided, otherwise synthesize 3 deterministic seeded test cases:
		var synthProb LamProblem
		if pMatch, ok := probByID[probLabel]; ok {
			synthProb = pMatch
		} else if pMatch, ok := probByID[sp.MonoPrimalSel]; ok {
			synthProb = pMatch
		} else if pMatch, ok := probByID[sp.OrigName]; ok && sp.FloatParamName == "" {
			synthProb = pMatch
		} else {
			tcList, err := buildDeterministicCustomGradTests(cCustom, sp, 3)
			if err != nil {
				return err
			}
			synthProb = LamProblem{
				ID:    probLabel,
				Tol:   DefaultG2Tol,
				Tests: tcList,
			}
		}
		tol := synthProb.Tol
		if tol == 0 {
			tol = DefaultG2Tol
		}

		if synthProb.GradSkip {
			reason := strings.TrimSpace(synthProb.GradSkipReason)
			if reason == "" {
				msg := "grad_skip=true requires a non-empty \"grad_skip_reason\" justification"
				*results = append(*results, LamGradResult{
					ProblemID:   probLabel,
					VJPSelector: probLabel + ".vjp",
					Total:       len(synthProb.Tests),
					Tol:         tol,
					Error:       msg,
				})
				if *firstErr == nil {
					*firstErr = fmt.Errorf("custom grad %s: %s", probLabel, msg)
				}
				continue
			}
			*results = append(*results, LamGradResult{
				ProblemID:   probLabel,
				VJPSelector: probLabel + ".vjp",
				Skipped:     true,
				SkipReason:  reason,
				Tol:         tol,
			})
			continue
		}

		validTotal := 0
		var missingTestSkipErr string
		var testSkipReasons []string
		for tIdx, tc := range synthProb.Tests {
			if tc.GradSkip {
				r := strings.TrimSpace(tc.GradSkipReason)
				if r == "" {
					r = strings.TrimSpace(synthProb.GradSkipReason)
				}
				if r == "" {
					missingTestSkipErr = fmt.Sprintf("test #%d: grad_skip=true requires a non-empty \"grad_skip_reason\" justification", tIdx+1)
					break
				}
				testSkipReasons = append(testSkipReasons, r)
				continue
			}
			if strings.TrimSpace(tc.Fault) == "" {
				validTotal++
			}
		}
		if missingTestSkipErr != "" {
			*results = append(*results, LamGradResult{
				ProblemID:   probLabel,
				VJPSelector: probLabel + ".vjp",
				Total:       len(synthProb.Tests),
				Tol:         tol,
				Error:       missingTestSkipErr,
			})
			if *firstErr == nil {
				*firstErr = fmt.Errorf("custom grad %s: %s", probLabel, missingTestSkipErr)
			}
			continue
		}
		if validTotal == 0 {
			skipReason := "no non-fault primal tests to differentiate"
			if len(testSkipReasons) > 0 {
				skipReason = testSkipReasons[0]
			}
			*results = append(*results, LamGradResult{
				ProblemID:   probLabel,
				VJPSelector: probLabel + ".vjp",
				Skipped:     true,
				SkipReason:  skipReason,
				Tol:         tol,
			})
			continue
		}

		res := LamGradResult{
			ProblemID:   probLabel,
			VJPSelector: probLabel + ".vjp",
			Synthesized: false,
			Total:       validTotal,
			Tol:         tol,
		}
		if fatalErr := verifyLayProblemGrad(cCustom, primalKD, vjpKD, synthProb, tol, runVM, runC, runCEmu, runMetal, &res); fatalErr != nil {
			return fatalErr
		}
		res.VJPSelector = probLabel + ".vjp"
		if res.Error != "" && *firstErr == nil {
			*firstErr = fmt.Errorf("custom grad %s %s", probLabel, res.Error)
		}
		*results = append(*results, res)
	}
	return nil
}

func buildDeterministicCustomGradTests(c *ast.Corpus, sp ast.ScalaGradSpec, numCases int) ([]LamTestCase, error) {
	shapeMap := c.ShapeMap()
	cases := make([]LamTestCase, numCases)
	for ci := 0; ci < numCases; ci++ {
		dimMap := map[string]int{}
		for di, dp := range sp.DimParams {
			dimMap[dp] = 3 + ci + di
		}
		seedIdx := ci*37 + 1
		var buildJSON func(ty ast.TypeExpr) (any, error)
		buildJSON = func(ty ast.TypeExpr) (any, error) {
			switch ty.Kind {
			case ast.TypeBuiltin:
				switch ty.Name {
				case "f32", "Float", "f64":
					// Smooth non-zero seeded values in `[0.25, 1.35]` avoiding `0` singularities:
					v := 0.35 + 0.21*float64(seedIdx%5) + 0.07*math.Sin(1.3*float64(seedIdx))
					if seedIdx%2 == 1 {
						v = -v
					}
					seedIdx++
					if ty.Name != "f64" {
						v = float64(float32(v))
					}
					return v, nil
				case "i32":
					v := 1 + (seedIdx % 3)
					seedIdx++
					return float64(v), nil
				case "bool":
					b := (seedIdx % 2) == 1
					seedIdx++
					return b, nil
				default:
					return 0.0, nil
				}
			case ast.TypeTuple:
				els := make([]any, len(ty.Tuple))
				for i, el := range ty.Tuple {
					ev, err := buildJSON(el)
					if err != nil {
						return nil, err
					}
					els[i] = ev
				}
				return els, nil
			case ast.TypeArray:
				n := 1
				for _, a := range ty.Dim.Atoms {
					if lit, err := strconv.Atoi(a); err == nil {
						n *= lit
					} else if d, ok := dimMap[a]; ok {
						n *= d
					} else {
						n *= 4
					}
				}
				arr := make([]any, n)
				for i := 0; i < n; i++ {
					ev, err := buildJSON(*ty.Elem)
					if err != nil {
						return nil, err
					}
					arr[i] = ev
				}
				return arr, nil
			case ast.TypeNamed:
				sd, ok := shapeMap[ty.Name]
				if !ok {
					return nil, fmt.Errorf("unknown shape %q", ty.Name)
				}
				childMap := map[string]int{}
				for k, v := range dimMap {
					childMap[k] = v
				}
				for i, dp := range sd.DimParams {
					if i < len(ty.TypeArgs) && len(ty.TypeArgs[i].Atoms) == 1 {
						a := ty.TypeArgs[i].Atoms[0]
						if lit, err := strconv.Atoi(a); err == nil {
							childMap[dp] = lit
						} else if d, ok := dimMap[a]; ok {
							childMap[dp] = d
						}
					}
				}
				saved := dimMap
				dimMap = childMap
				obj := make(map[string]any, len(sd.Slots))
				for _, sl := range sd.Slots {
					sv, err := buildJSON(sl.Type)
					if err != nil {
						dimMap = saved
						return nil, err
					}
					obj[sl.Name] = sv
				}
				dimMap = saved
				return obj, nil
			}
			return 0.0, nil
		}

		rawIn := make([]any, len(sp.Params))
		for pi, p := range sp.Params {
			jv, err := buildJSON(p.Type)
			if err != nil {
				return nil, err
			}
			rawIn[pi] = jv
		}
		cases[ci] = LamTestCase{
			In:  rawIn,
			Out: []any{},
		}
	}
	return cases, nil
}
