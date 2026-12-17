package lam

import (
	"fmt"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// TestGradSupportTableMatchesBehavior keeps the documented `lam grad` support table honest:
// every base Value Smalltalk `.lam` primitive must have an entry, and `DifferentiateBody`
// must accept a probe program exercising that primitive.
func TestGradSupportTableMatchesBehavior(t *testing.T) {
	InitLamPrimitives()

	// Map each of the 34 `.lam` primitives to `(bodySource, paramTypes)` where parameters are `x0`, `x1`, ...
	probes := map[string][2]string{
		"+":                   {"x0 + x1", "f32; f32"},
		"-":                   {"x0 - x1", "f32; f32"},
		"*":                   {"x0 * x1", "f32; f32"},
		"/":                   {"x0 / x1", "f32; f32"},
		"%":                   {"x0 % 3", "i32"},
		"negated":             {"x0 negated", "f32"},
		"sin":                 {"x0 sin", "f32"},
		"cos":                 {"x0 cos", "f32"},
		"exp":                 {"x0 exp", "f32"},
		"sqrt":                {"x0 sqrt", "f32"},
		"f32":                 {"(x0 * x0) f32", "f64"},
		"f64":                 {"(x0 f64) * (x0 f64)", "f32"},
		"=":                   {"x0 = 0.0", "f32"},
		"~=":                  {"x0 ~= 0.0", "f32"},
		"<":                   {"x0 < 0.0", "f32"},
		">":                   {"x0 > 0.0", "f32"},
		"<=":                  {"x0 <= 0.0", "f32"},
		">=":                  {"x0 >= 0.0", "f32"},
		"not":                 {"(x0 > 0.0) not", "f32"},
		"&":                   {"(x0 > 0.0) & (x0 < 1.0)", "f32"},
		"|":                   {"(x0 < 0.0) | (x0 > 1.0)", "f32"},
		"select:else:":        {"(x0 > 0.0) select: x0 * x0 else: x0 * -1.0", "f32"},
		"ifTrue:ifFalse:":     {"(x0 > 0.0) ifTrue: [ x0 * x0 ] ifFalse: [ x0 * -1.0 ]", "f32"},
		"value":               {"| q | q := [ x0 * x0 ]. q value", "f32"},
		"value:":              {"| q | q := [ :a | a * a ]. q value: x0", "f32"},
		"value:value:":        {"| q | q := [ :a :b | a * b ]. q value: x0 value: x1", "f32; f32"},
		"iota":                {"(x0 with: 4 iota collect: [ :v :i | (i = 2) select: v else: 0.0 ]) inject: 0.0 into: [ :s :e | s + e ]", "f32[4]"},
		"length":              {"(x0 inject: 0.0 into: [ :s :e | s + e ]) / (x0 length)", "f32[4]"},
		"at:":                 {"x0 at: 2", "f32[4]"},
		"rotate:":             {"((x0 rotate: 1) collect: [ :e | e * e ]) inject: 0.0 into: [ :s :e | s + e ]", "f32[4]"},
		"sliceFrom:dropLast:": {"(x0 sliceFrom: 1 dropLast: 0) inject: 0.0 into: [ :s :e | s + e ]", "f32[4]"},
		"shift3d:by:":         {"((x0 shift3d: { 2. 2. 1 } by: { 1. 0. 0 }) collect: [ :e | e * e ]) inject: 0.0 into: [ :s :e | s + e ]", "f32[4]"},
		"collect:":            {"(x0 collect: [ :e | e * e ]) inject: 0.0 into: [ :s :e | s + e ]", "f32[4]"},
		"with:collect:":       {"(x0 with: x0 collect: [ :a :b | a * b ]) inject: 0.0 into: [ :s :e | s + e ]", "f32[4]"},
		"inject:into:":        {"x0 inject: 1.0 into: [ :acc :e | acc * e ]", "f32[4]"},
		"scan:into:":          {"(x0 scan: 0.0 into: [ :acc :e | acc + e ]) inject: 0.0 into: [ :s :e | s + e ]", "f32[4]"},
	}

	tryGrad := func(bodySrc, shapesSpec string) error {
		var inShapes []Shape
		var paramNames []string
		for idx, p := range strings.Split(shapesSpec, ";") {
			sh, err := ParseShapeSpec(p)
			if err != nil {
				t.Fatalf("shape %q: %v", p, err)
			}
			inShapes = append(inShapes, sh)
			paramNames = append(paramNames, fmt.Sprintf("x%d", idx))
		}
		body, err := ast.ParseBody(bodySrc)
		if err != nil {
			t.Fatalf("parse %q: %v", bodySrc, err)
		}
		_, err = DifferentiateBody(&ast.Corpus{Module: "Main"}, body, paramNames, GradOptions{InShapes: inShapes})
		return err
	}

	for _, p := range LamPrimitives {
		info, ok := GradSupport[p.Name]
		if !ok {
			t.Errorf("primitive %q has no GradSupport entry", p.Name)
			continue
		}
		probe, ok := probes[p.Name]
		if !ok {
			t.Errorf("primitive %q has no grad probe program", p.Name)
			continue
		}
		if err := tryGrad(probe[0], probe[1]); err != nil {
			t.Errorf("%q is documented as %s but `%s` was rejected: %v", p.Name, info.Status, probe[0], err)
		}
	}
	if len(GradSupport) != len(LamPrimitives) {
		t.Errorf("GradSupport has %d entries for %d primitives", len(GradSupport), len(LamPrimitives))
	}

	// Additional complex control-flow, nested-array, and fold forms that `lam grad` must always accept:
	for _, pc := range []struct{ src, shapes string }{
		{"| a b | { a. b } := x0. (b > 0.0) ifTrue: [ a * b ] ifFalse: [ a + b ]", "{ f32. f32 }"},
		{"(x0 collect: [ :v | (v > 0.0) ifTrue: [ v * v ] ifFalse: [ v sin ] ]) inject: 0.0 into: [ :s :e | s + e ]", "f32[4]"},
		{"(((x0 at: 0) > 0.0) ifTrue: [ x0 collect: [ :v | v * v ] ] ifFalse: [ x0 collect: [ :v | v * 2.0 ] ]) inject: 0.0 into: [ :s :e | s + e ]", "f32[4]"},
		{"x0 inject: -1e30 into: [ :acc :e | (acc > e) select: acc else: e ]", "f32[4]"},
		{"x0 inject: 0.0 into: [ :acc :e | acc * 0.9 + e ]", "f32[4]"},
		{"12 iota inject: x0 into: [ :s :i | s sin ]", "f32"},
		{"(x0 at: 1) at: 0", "f32[3][2]"},
	} {
		if err := tryGrad(pc.src, pc.shapes); err != nil {
			t.Errorf("`%s` should be accepted by lam grad: %v", pc.src, err)
		}
	}
}
