package lam

import (
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// TestGradSupportTableMatchesBehavior keeps the documented `lam grad` support table honest:
// every base primitive must have an entry, and DifferentiateSeq must accept or reject a small
// program using that primitive exactly as the table says.
func TestGradSupportTableMatchesBehavior(t *testing.T) {
	InitLamPrimitives()

	// One minimal program per primitive: source and semicolon-separated input shapes.
	probes := map[string][2]string{
		"^":       {"^ *", "f32"},
		"_":       {"_", "f32; f32"},
		"~":       {"~ -", "f32; f32"},
		`\`:       {"[ ^ * ] \\ *", "f32; f32"},
		",":       {", . *", "f32; f32"},
		".":       {". *", "(f32,f32)"},
		"'":       {"[ * ] ' map 0.0 [ + ] reduce", "[4]f32; f32"},
		"i":       {"[ ^ * ] i", "f32"},
		"+":       {"+", "f32; f32"},
		"-":       {"-", "f32; f32"},
		"*":       {"*", "f32; f32"},
		"/":       {"/", "f32; f32"},
		"%":       {"3 %", "i32"},
		"sin":     {"sin", "f32"},
		"cos":     {"cos", "f32"},
		"exp":     {"exp", "f32"},
		"sqrt":    {"sqrt", "f32"},
		"=":       {"0.0 =", "f32"},
		"<":       {"0.0 <", "f32"},
		">":       {"0.0 >", "f32"},
		"not":     {"0.0 > not", "f32"},
		"and":     {"0.0 > ^ and", "f32"},
		"or":      {"0.0 > ^ or", "f32"},
		"select":  {"^ 0.0 > ~ ^ ^ * ~ -1.0 * select", "f32"},
		"branch":  {"^ 0.0 > [ ^ * ] [ -1.0 * ] branch", "f32"},
		"map":     {"[ ^ * ] map 0.0 [ + ] reduce", "[4]f32"},
		"zip":     {"^ [ * ] zip 0.0 [ + ] reduce", "[4]f32"},
		"rotate":  {"1 rotate [ ^ * ] map 0.0 [ + ] reduce", "[4]f32"},
		"shift3d": {"2 2 1 , , 1 0 0 , , shift3d [ ^ * ] map 0.0 [ + ] reduce", "[4]f32"},
		"slice":   {"1 0 slice 0.0 [ + ] reduce", "[4]f32"},
		"at":      {"2 at", "[4]f32"},
		"length":  {"^ length ~ 0.0 [ + ] reduce ~ /", "[4]f32"},
		"iota":    {"4 iota [ 2 = ~ 0.0 select ] zip 0.0 [ + ] reduce", "[4]f32"},
		"scan":    {"0.0 [ + ] scan 0.0 [ + ] reduce", "[4]f32"},
		"reduce":  {"1.0 [ * ] reduce", "[4]f32"},
	}

	tryGrad := func(src, shapes string) error {
		seq, err := ast.ParseSeq(src)
		if err != nil {
			t.Fatalf("parse %q: %v", src, err)
		}
		var inShapes []Shape
		for _, p := range strings.Split(shapes, ";") {
			sh, err := ParseShapeSpec(p)
			if err != nil {
				t.Fatalf("shape %q: %v", p, err)
			}
			inShapes = append(inShapes, sh)
		}
		_, err = DifferentiateSeq(&ast.Corpus{}, seq, GradOptions{InShapes: inShapes})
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

	// Programs that earlier versions of `lam grad` rejected must all be accepted now.
	for _, pc := range []struct{ src, shapes string }{
		{"^ 0.0 > [ ^ * ] [ -1.0 * ] branch", "f32"},
		{". ^ 0.0 > [ * ] [ + ] branch", "(f32,f32)"},
		{"[ ^ 0.0 > [ ^ * ] [ sin ] branch ] map 0.0 [ + ] reduce", "[4]f32"},
		{"^ 0 at 0.0 > [ [ ^ * ] map ] [ [ 2.0 * ] map ] branch 0.0 [ + ] reduce", "[4]f32"},
		{"^ ^ 0.0 > ~ [ * ] ' [ sin ] branch", "f32"},
		{"0.0 [ + ] reduce", "[4]f32"},
		{"0.0 [ ^ * + ] reduce", "[4]f32"},
		{"0.0 [ ^ 0.0 > ~ 0.0 select + ] reduce", "[4]f32"},
		{"0.0 ~ [ * + ] ' reduce", "[4]f32; f32"},
		{"0.0 0.0 , [ ^ ^ * , [ . ] \\ . [ ~ ] \\ + [ + ] \\ ~ , ] reduce", "[4]f32"},
		{"1.0 [ * ] reduce", "[4]f32"},
		{"0.0 [ ~ 0.9 * + ] reduce", "[4]f32"},
		{"-1e30 [ , ^ . > ~ . select ] reduce", "[4]f32"},
		{"-1e30 [ [ 0.9 * ] \\ , ^ . > ~ . select ] reduce", "[4]f32"},
		{"12 iota ~ [ _ sin ] reduce", "f32"},
		{"1 at 0 at", "[3][2]f32"},
	} {
		if err := tryGrad(pc.src, pc.shapes); err != nil {
			t.Errorf("`%s` should be accepted by lam grad: %v", pc.src, err)
		}
	}
}
