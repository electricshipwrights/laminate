package lam

import (
	"fmt"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// TestGradSupportTableMatchesBehavior keeps the documented `lam primitives` GRAD table honest:
// every base Scala-lite `.lam` primitive must have an entry, and `DifferentiateBody`
// must accept a probe program exercising that primitive.
func TestGradSupportTableMatchesBehavior(t *testing.T) {
	InitLamPrimitives()

	f32 := ScalarShape(KindFloat)
	f64 := ScalarShape(KindFloat64)
	i32 := ScalarShape(KindInt)
	arr4 := ArrayShape(4, f32)
	pairF32 := PairShape(f32, f32)
	arr3x2 := ArrayShape(3, ArrayShape(2, f32))

	type probeSpec struct {
		src    string
		shapes []Shape
	}

	probes := map[string]probeSpec{
		"+":        {"x0 + x1", []Shape{f32, f32}},
		"-":        {"x0 - x1", []Shape{f32, f32}},
		"*":        {"x0 * x1", []Shape{f32, f32}},
		"/":        {"x0 / x1", []Shape{f32, f32}},
		"%":        {"x0 % 3", []Shape{i32}},
		"unary_-":  {"-x0", []Shape{f32}},
		"sin":        {"x0.sin", []Shape{f32}},
		"cos":        {"x0.cos", []Shape{f32}},
		"exp":        {"x0.exp", []Shape{f32}},
		"ln":         {"x0.ln", []Shape{f32}},
		"atan2":      {"x0.atan2(x1)", []Shape{f32, f32}},
		"sqrt":       {"x0.sqrt", []Shape{f32}},
		"rsqrt":      {"x0.rsqrt", []Shape{f32}},
		"toF32":      {"(x0 * x0).toF32", []Shape{f64}},
		"toF64":      {"x0.toF64 * x0.toF64", []Shape{f32}},
		"floorI32":   {"x0.floorI32.toF32 + x0", []Shape{f32}},
		"toI32":      {"x0.toI32.toF32 + x0", []Shape{f32}},
		"selectPrec": {"x0 * selectPrec(1.5, 2.5)", []Shape{f32}},
		"==":       {"x0 == 0.0", []Shape{f32}},
		"!=":       {"x0 != 0.0", []Shape{f32}},
		"<":        {"x0 < 0.0", []Shape{f32}},
		">":        {"x0 > 0.0", []Shape{f32}},
		"<=":       {"x0 <= 0.0", []Shape{f32}},
		">=":       {"x0 >= 0.0", []Shape{f32}},
		"!":        {"!(x0 > 0.0)", []Shape{f32}},
		"&&":       {"(x0 > 0.0) && (x0 < 1.0)", []Shape{f32}},
		"||":       {"(x0 < 0.0) || (x0 > 1.0)", []Shape{f32}},
		"select":   {"select(x0 > 0.0, x0 * x0, x0 * -1.0)", []Shape{f32}},
		"if":       {"if (x0 > 0.0) x0 * x0 else x0 * -1.0", []Shape{f32}},
		"Arr":      {"Arr(x0, x0 * 2.0)(1)", []Shape{f32}},
		"until":    {"x0.zip(0 until 4).map { (v, i) => select(i == 2, v, 0.0) }.foldLeft(0.0) { (s, e) => s + e }", []Shape{arr4}},
		"size":     {"x0.foldLeft(0.0) { (s, e) => s + e } / x0.size", []Shape{arr4}},
		"apply":    {"x0(2)", []Shape{arr4}},
		"updated":  {"x0.updated(2, x1).foldLeft(0.0) { (s, e) => s + e }", []Shape{arr4, f32}},
		"rotate":   {"x0.rotate(1).map { e => e * e }.foldLeft(0.0) { (s, e) => s + e }", []Shape{arr4}},
		"slice":    {"x0.slice(1, 0).foldLeft(0.0) { (s, e) => s + e }", []Shape{arr4}},
		"map":      {"x0.map { e => e * e }.foldLeft(0.0) { (s, e) => s + e }", []Shape{arr4}},
		"zip":      {"x0.zip(x0).map { (a, b) => a * b }.foldLeft(0.0) { (s, e) => s + e }", []Shape{arr4}},
		"foldLeft": {"x0.foldLeft(1.0) { (acc, e) => acc * e }", []Shape{arr4}},
		"scan":     {"x0.scan(0.0) { (acc, e) => acc + e }.foldLeft(0.0) { (s, e) => s + e }", []Shape{arr4}},
		"solves":   {"x0.solves(1e-6) { s => s - x0 }", []Shape{f32}},
	}

	tryGrad := func(bodySrc string, inShapes []Shape) error {
		paramNames := make([]string, len(inShapes))
		for idx := range inShapes {
			paramNames[idx] = fmt.Sprintf("x%d", idx)
		}
		body, err := ast.ParseScalaBody(bodySrc, paramNames...)
		if err != nil {
			t.Fatalf("parse %q: %v", bodySrc, err)
		}
		_, err = DifferentiateBody(&ast.Corpus{Module: "probe", Dialect: ast.DialectScala}, body, paramNames, GradOptions{InShapes: inShapes})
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
		if err := tryGrad(probe.src, probe.shapes); err != nil {
			t.Errorf("%q is documented as %s but `%s` was rejected: %v", p.Name, info.Status, probe.src, err)
		}
	}
	if len(GradSupport) != len(LamPrimitives) {
		t.Errorf("GradSupport has %d entries for %d primitives", len(GradSupport), len(LamPrimitives))
	}

	// Additional complex control-flow, nested-array, and fold forms that reverse-mode AD must always accept:
	for _, pc := range []probeSpec{
		{"val (a, b) = x0; if (b > 0.0) a * b else a + b", []Shape{pairF32}},
		{"x0.map { v => if (v > 0.0) v * v else v.sin }.foldLeft(0.0) { (s, e) => s + e }", []Shape{arr4}},
		{"(if (x0(0) > 0.0) x0.map { v => v * v } else x0.map { v => v * 2.0 }).foldLeft(0.0) { (s, e) => s + e }", []Shape{arr4}},
		{"x0.foldLeft(-1e30) { (acc, e) => select(acc > e, acc, e) }", []Shape{arr4}},
		{"x0.foldLeft(0.0) { (acc, e) => acc * 0.9 + e }", []Shape{arr4}},
		{"(0 until 12).foldLeft(x0) { (s, _) => s.sin }", []Shape{f32}},
		{"x0(1)(0)", []Shape{arr3x2}},
	} {
		if err := tryGrad(pc.src, pc.shapes); err != nil {
			t.Errorf("`%s` should be accepted by AD: %v", pc.src, err)
		}
	}
}
