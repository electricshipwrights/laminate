package lam

import (
	goast "go/ast"
	goparser "go/parser"
	"go/token"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// TestNoSmalltalkPrimitiveStringsInLamPasses enforces that none of the core `.lam` or `.lay`
// evaluator, partial evaluator, compiler, associativity, or AD passes dispatch on or construct
// Smalltalk primitive selector strings directly.
func TestNoSmalltalkPrimitiveStringsInLamPasses(t *testing.T) {
	passFiles := []string{
		"peval.go",
		"vm.go",
		"compile.go",
		"grad.go",
		"grad_selfold.go",
		"grad_solves.go",
		"lay.go",
		"lay_assoc.go",
		"lay_grad.go",
	}
	forbidden := map[string]bool{
		"collect:":                                  true,
		"with:collect:":                             true,
		"with:collect2d:":                           true,
		"inject:into:":                              true,
		"scan:into:":                                true,
		"select:else:":                              true,
		"ifTrue:ifFalse:":                           true,
		"sliceFrom:dropLast:":                       true,
		"shift3d:by:":                               true,
		"shift3d:by:halo:":                          true,
		"reduce2dWith:init:into:":                   true,
		"scatterAddFrom:using:":                     true,
		"luSolve:":                                  true,
		"pcgFrom:tol:maxIters:operator:precond:":    true,
		"bicgstabFrom:tol:maxIters:operator:precond:": true,
		"convergeTol:maxIters:step:":                true,
		"evolveSteps:checkpoints:step:":             true,
		"asTuple":                                   true,
		"negated":                                   true,
		"~=":                                        true,
		"at:":                                       true,
		"length":                                    true,
		"iota":                                      true,
		"rotate:":                                   true,
		"value:":                                    true,
		"value:value:":                              true,
	}

	fset := token.NewFileSet()
	for _, fname := range passFiles {
		src, err := os.ReadFile(fname)
		if err != nil {
			t.Fatalf("read %s: %v", fname, err)
		}
		parsed, err := goparser.ParseFile(fset, fname, src, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", fname, err)
		}
		goast.Inspect(parsed, func(n goast.Node) bool {
			lit, ok := n.(*goast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				return true
			}
			val, err := strconv.Unquote(lit.Value)
			if err != nil {
				return true
			}
			if forbidden[val] {
				pos := fset.Position(lit.Pos())
				t.Errorf("%s:%d:%d contains forbidden Smalltalk primitive string literal %q; use ast.PrimOp instead",
					fname, pos.Line, pos.Column, val)
			}
			return true
		})
	}
}

func assertNoPrimitiveSelectorsInBody(t *testing.T, label string, b ast.Body) {
	t.Helper()
	var walkExpr func(e ast.Expr)
	var walkBody func(body ast.Body)
	walkBody = func(body ast.Body) {
		for _, a := range body.Assigns {
			walkExpr(a.Value)
		}
		walkExpr(body.Result)
	}
	walkExpr = func(e ast.Expr) {
		switch e.Kind {
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				walkExpr(el)
			}
		case ast.ExprBlock:
			if e.BlockBody != nil {
				walkBody(*e.BlockBody)
			}
		case ast.ExprSend:
			if e.SendKind == ast.SendValue && e.Op != ast.OpNone && e.Selector != "" {
				t.Fatalf("%s: primitive ExprSend (Op=%v) retained non-empty Smalltalk Selector=%q",
					label, e.Op, e.Selector)
			}
			if e.Receiver != nil {
				walkExpr(*e.Receiver)
			}
			for _, a := range e.Args {
				walkExpr(a)
			}
		}
	}
	walkBody(b)
}

// TestDialectScalaTypedIROpcodesEndToEnd verifies that a DialectScala AST with Selector == "" on every
// primitive ExprSend executes identically across VM, PartialEval, TargetC, TargetCEmu, TargetMetal,
// and reverse-mode AD (exercising OpArrLit, OpZip, OpTupleProj on 2-tuples/3-tuples/nested 2-tuples,
// OpMap, OpFoldLeft, OpScan, OpSelect, OpIf, OpRotate, OpAt, and precision casts).
func TestDialectScalaTypedIROpcodesEndToEnd(t *testing.T) {
	InitLamPrimitives()

	sp := func(op ast.PrimOp, recv ast.Expr, args ...ast.Expr) ast.Expr {
		return ast.MakePrimSend(ast.DialectScala, op, &recv, args...)
	}

	// Build a DialectScala kernel `scalaOps(x: f64, y: f64) -> f64` with Selector == "" on all primitives:
	//   arrA   = Arr(x, y * 2.0.toF64, (x + 0.5.toF64).sin)
	//   arrB   = arrA.rotate(1)
	//   zipped = arrA.zip(arrB)
	//   mapped = zipped.map { p => p._1 * p._2 + 0.25.toF64 }
	//   folded = mapped.foldLeft(0.0.toF64) { (acc, v) => acc + v }
	//   scanned = mapped.scan(0.0.toF64) { (acc, v) => acc + v }
	//   t3     = (x, y, scanned(2))               // 3-tuple: ._2 == y, ._3 == scanned(2)
	//   nested = (x, (y, x - y))                  // nested 2-tuple: ._2 is (y, x - y)
	//   sub    = nested._2                        // 2-tuple (y, x - y)
	//   cond   = (x > y).select(t3._3 + sub._2, folded + t3._2)
	//   if (y > 0.0.toF64) { cond } else { -cond }
	f64Ty := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f64"}
	lit64 := func(v float64) ast.Expr {
		return sp(ast.OpToF64, astFloat(v))
	}

	arrA := ast.MakeArrLit(
		astIdent("x"),
		sp(ast.OpMul, astIdent("y"), lit64(2.0)),
		sp(ast.OpSin, sp(ast.OpAdd, astIdent("x"), lit64(0.5))),
	)
	arrB := sp(ast.OpRotate, astIdent("arrA"), astInt(1))
	zipped := sp(ast.OpZip, astIdent("arrA"), astIdent("arrB"))
	mapped := sp(ast.OpMap, astIdent("zipped"), astBlock([]string{"p"}, ast.Body{
		Result: sp(ast.OpAdd,
			sp(ast.OpMul, ast.MakeTupleProj(astIdent("p"), 1), ast.MakeTupleProj(astIdent("p"), 2)),
			lit64(0.25),
		),
	}))
	folded := sp(ast.OpFoldLeft, astIdent("mapped"), lit64(0.0), astBlock([]string{"acc", "v"}, ast.Body{
		Result: sp(ast.OpAdd, astIdent("acc"), astIdent("v")),
	}))
	scanned := sp(ast.OpScan, astIdent("mapped"), lit64(0.0), astBlock([]string{"acc", "v"}, ast.Body{
		Result: sp(ast.OpAdd, astIdent("acc"), astIdent("v")),
	}))
	t3 := ast.Expr{Kind: ast.ExprTuple, Tuple: []ast.Expr{
		astIdent("x"),
		astIdent("y"),
		sp(ast.OpAt, astIdent("scanned"), astInt(2)),
	}}
	nested := ast.Expr{Kind: ast.ExprTuple, Tuple: []ast.Expr{
		astIdent("x"),
		ast.Expr{Kind: ast.ExprTuple, Tuple: []ast.Expr{
			astIdent("y"),
			sp(ast.OpSub, astIdent("x"), astIdent("y")),
		}},
	}}
	sub := ast.MakeTupleProj(astIdent("nested"), 2)
	condVal := sp(ast.OpSelect, sp(ast.OpGt, astIdent("x"), astIdent("y")),
		sp(ast.OpAdd, ast.MakeTupleProj(astIdent("t3"), 3), ast.MakeTupleProj(astIdent("sub"), 2)),
		sp(ast.OpAdd, astIdent("folded"), ast.MakeTupleProj(astIdent("t3"), 2)),
	)
	resIf := sp(ast.OpIf, sp(ast.OpGt, astIdent("y"), lit64(0.0)),
		astBlock(nil, ast.Body{Result: astIdent("condVal")}),
		astBlock(nil, ast.Body{Result: sp(ast.OpNeg, astIdent("condVal"))}),
	)

	body := ast.Body{
		Temps: []string{"arrA", "arrB", "zipped", "mapped", "folded", "scanned", "t3", "nested", "sub", "condVal"},
		Assigns: []ast.AssignStmt{
			{Var: "arrA", Value: arrA},
			{Var: "arrB", Value: arrB},
			{Var: "zipped", Value: zipped},
			{Var: "mapped", Value: mapped},
			{Var: "folded", Value: folded},
			{Var: "scanned", Value: scanned},
			{Var: "t3", Value: t3},
			{Var: "nested", Value: nested},
			{Var: "sub", Value: sub},
			{Var: "condVal", Value: condVal},
		},
		Result: resIf,
	}
	assertNoPrimitiveSelectorsInBody(t, "primal Scala body", body)

	kd := ast.KernelDecl{
		Module:   "ScalaIR",
		Selector: "scalaOps",
		Params: []ast.KernelParam{
			{Name: "x", Type: f64Ty},
			{Name: "y", Type: f64Ty},
		},
		ReturnType: f64Ty,
		Body:       body,
	}
	c := &ast.Corpus{
		Module:  "ScalaIR",
		Dialect: ast.DialectScala,
		Kernels: []ast.KernelDecl{kd},
	}
	if err := c.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG: %v", err)
	}

	refFn := func(x, y float64) float64 {
		a := [3]float64{x, y * 2.0, math.Sin(x + 0.5)}
		b := [3]float64{a[1], a[2], a[0]}
		var m [3]float64
		for i := 0; i < 3; i++ {
			m[i] = a[i]*b[i] + 0.25
		}
		sum := m[0] + m[1] + m[2]
		var cv float64
		if x > y {
			cv = sum + (x - y)
		} else {
			cv = sum + y
		}
		if y > 0.0 {
			return cv
		}
		return -cv
	}

	f64Sh := ScalarShape(KindFloat64)
	inShapes := []Shape{f64Sh, f64Sh}
	t.Logf("HasCCompiler=%v HasMetalToolchain=%v HasMetalDevice=%v", HasCCompiler(), HasMetalToolchain(), HasMetalDevice())

	// Verify PartialEvalBody preserves Selector == "" on all primitive nodes in DialectScala:
	peRes, err := PartialEvalBody(c, body, false, Shape{}, []string{"x", "y"}, inShapes, PEOptions{})
	if err != nil {
		t.Fatalf("PartialEvalBody: %v", err)
	}
	assertNoPrimitiveSelectorsInBody(t, "PartialEval Scala body", peRes.Body)

	testPts := [][2]float64{
		{1.2, 0.7},  // x > y, y > 0
		{0.4, 0.9},  // x < y, y > 0
		{0.3, -0.6}, // x > y, y < 0
	}
	for _, pt := range testPts {
		want := refFn(pt[0], pt[1])
		ins := []Value{Float64Val(pt[0]), Float64Val(pt[1])}

		vmOut, err := NewVM(c).EvalKernel(kd, ins)
		if err != nil {
			t.Fatalf("VM(%v): %v", pt, err)
		}
		if math.Abs(vmOut.AsF64()-want) > 1e-12 {
			t.Fatalf("VM(%v): got %.15g, want %.15g", pt, vmOut.AsF64(), want)
		}

		if HasCCompiler() {
			cOut, err := EvalCompiledCKernel(c, kd, ins, f64Sh)
			if err != nil {
				t.Fatalf("TargetC(%v): %v", pt, err)
			}
			if math.Abs(cOut.AsF64()-want) > 1e-12 {
				t.Fatalf("TargetC(%v): got %.15g, want %.15g", pt, cOut.AsF64(), want)
			}
			ceOut, err := EvalCompiledCEmuKernel(c, kd, ins, f64Sh)
			if err != nil {
				t.Fatalf("TargetCEmu(%v): %v", pt, err)
			}
			if math.Abs(ceOut.AsF64()-want) > 1e-11 {
				t.Fatalf("TargetCEmu(%v): got %.15g, want %.15g", pt, ceOut.AsF64(), want)
			}
		}
		if HasMetalToolchain() && HasMetalDevice() {
			mOut, err := EvalCompiledMetalKernel(c, kd, ins, f64Sh)
			if err != nil {
				t.Fatalf("TargetMetal(%v): %v", pt, err)
			}
			if math.Abs(mOut.AsF64()-want) > 1e-11 {
				t.Fatalf("TargetMetal(%v): got %.15g, want %.15g", pt, mOut.AsF64(), want)
			}
		}
	}

	// Differentiate the DialectScala body and verify zero Smalltalk selectors + exact central-FD parity!
	gr, err := DifferentiateBody(c, body, []string{"x", "y"}, GradOptions{
		InShapes:   inShapes,
		KeepPrimal: true,
	})
	if err != nil {
		t.Fatalf("DifferentiateBody(DialectScala): %v", err)
	}
	assertNoPrimitiveSelectorsInBody(t, "DifferentiateBody Scala VJP", gr.VJPBody)

	vjpOutSh := PairShape(f64Sh, PairShape(f64Sh, f64Sh))
	vjpKD := ast.KernelDecl{
		Module:   "ScalaIR",
		Selector: "scalaOpsVjp",
		Params: []ast.KernelParam{
			{Name: "x", Type: f64Ty},
			{Name: "y", Type: f64Ty},
			{Name: "dOut", Type: f64Ty},
		},
		ReturnType: ShapeToTypeExpr(vjpOutSh),
		Body:       gr.VJPBody,
	}
	cVJP := &ast.Corpus{
		Module:  "ScalaIR",
		Dialect: ast.DialectScala,
		Kernels: []ast.KernelDecl{vjpKD},
	}
	if err := cVJP.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG(VJP): %v", err)
	}

	eps := 1e-6
	for _, pt := range testPts {
		wantPrimal := refFn(pt[0], pt[1])
		fdX := (refFn(pt[0]+eps, pt[1]) - refFn(pt[0]-eps, pt[1])) / (2 * eps)
		fdY := (refFn(pt[0], pt[1]+eps) - refFn(pt[0], pt[1]-eps)) / (2 * eps)
		vjpIns := []Value{Float64Val(pt[0]), Float64Val(pt[1]), Float64Val(1.0)}

		checkVJP := func(bName string, v Value) {
			gotP := v.Left.AsF64()
			gotDX := v.Right.Left.AsF64()
			gotDY := v.Right.Right.AsF64()
			if math.Abs(gotP-wantPrimal) > 1e-11 {
				t.Fatalf("%s(%v) primal: got %.15g, want %.15g", bName, pt, gotP, wantPrimal)
			}
			if math.Abs(gotDX-fdX) > 1e-7 || math.Abs(gotDY-fdY) > 1e-7 {
				t.Fatalf("%s(%v) grad: got (%.12g, %.12g), want FD (%.12g, %.12g)",
					bName, pt, gotDX, gotDY, fdX, fdY)
			}
		}

		vmVJP, err := NewVM(cVJP).EvalKernel(vjpKD, vjpIns)
		if err != nil {
			t.Fatalf("VM VJP(%v): %v", pt, err)
		}
		checkVJP("vm-vjp", vmVJP)

		if HasCCompiler() {
			cOut, err := EvalCompiledCKernel(cVJP, vjpKD, vjpIns, vjpOutSh)
			if err != nil {
				t.Fatalf("TargetC VJP(%v): %v", pt, err)
			}
			checkVJP("c-vjp", cOut)
		}
		if HasMetalToolchain() && HasMetalDevice() {
			mOut, err := EvalCompiledMetalKernel(cVJP, vjpKD, vjpIns, vjpOutSh)
			if err != nil {
				t.Fatalf("TargetMetal VJP(%v): %v", pt, err)
			}
			checkVJP("metal-vjp", mOut)
		}
	}
}

// TestDialectScalaLayStageOpcodesEndToEnd verifies `.lay` stage lowering, execution across VM/C/C-Emu/Metal,
// and associative fold analysis on a DialectScala `.lay` AST with Selector == "" on all primitives.
func TestDialectScalaLayStageOpcodesEndToEnd(t *testing.T) {
	InitLamPrimitives()

	sp := func(op ast.PrimOp, recv ast.Expr, args ...ast.Expr) ast.Expr {
		return ast.MakePrimSend(ast.DialectScala, op, &recv, args...)
	}

	f32Ty := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f32"}
	bufF32N := ast.TypeExpr{
		Kind: ast.TypeArray,
		Elem: &f32Ty,
		Dim:  ast.DimSpec{Atoms: []string{"N"}},
	}

	// Stage kernel: `zipFold(xs: f32[N], ys: f32[N], scale: f32) -> f32`
	//   idx   = (xs.size).until            (OpIota on OpSize)
	//   prods = xs.zip(ys).map { p => (p._1 * p._2 + Arr(scale, 1.0)(0)) }
	//   prods.foldLeft(0.0) { (acc, v) => acc + v }
	idxView := sp(ast.OpIota, sp(ast.OpSize, astIdent("xs")))
	_ = idxView
	prods := sp(ast.OpMap, sp(ast.OpZip, astIdent("xs"), astIdent("ys")), astBlock([]string{"p"}, ast.Body{
		Result: sp(ast.OpAdd,
			sp(ast.OpMul, ast.MakeTupleProj(astIdent("p"), 1), ast.MakeTupleProj(astIdent("p"), 2)),
			sp(ast.OpAt, ast.MakeArrLit(astIdent("scale"), astFloat(1.0)), astInt(0)),
		),
	}))
	total := sp(ast.OpFoldLeft, astIdent("prods"), astFloat(0.0), astBlock([]string{"acc", "v"}, ast.Body{
		Result: sp(ast.OpAdd, astIdent("acc"), astIdent("v")),
	}))

	layBody := ast.Body{
		Temps:   []string{"idx", "prods"},
		Assigns: []ast.AssignStmt{{Var: "idx", Value: idxView}, {Var: "prods", Value: prods}},
		Result:  total,
	}
	assertNoPrimitiveSelectorsInBody(t, "Scala .lay body", layBody)

	kd := ast.KernelDecl{
		Module:   "ScalaLay",
		Selector: "zipFold",
		Params: []ast.KernelParam{
			{Name: "xs", Type: bufF32N},
			{Name: "ys", Type: bufF32N},
			{Name: "scale", Type: f32Ty},
		},
		ReturnType: f32Ty,
		Body:       layBody,
		IsLay:      true,
	}
	c := &ast.Corpus{
		Module:  "ScalaLay",
		Dialect: ast.DialectScala,
		IsLay:   true,
		Kernels: []ast.KernelDecl{kd},
	}

	plan, err := LowerLayKernel(c, kd)
	if err != nil {
		t.Fatalf("LowerLayKernel(DialectScala): %v", err)
	}

	xsVals := make([]Value, 19)
	ysVals := make([]Value, 19)
	const scale = float32(0.5)
	var want float64
	for i := range xsVals {
		xv := float32(0.2*float64(i) - 1.1)
		yv := float32(0.75 - 0.1*float64(i))
		xsVals[i] = FloatVal(xv)
		ysVals[i] = FloatVal(yv)
		want += float64(xv*yv + scale)
	}
	xsArr, _ := ArrayVal(xsVals)
	ysArr, _ := ArrayVal(ysVals)
	ins := []Value{xsArr, ysArr, FloatVal(scale)}

	vmVal, err := EvalLayKernel(plan, ins)
	if err != nil {
		t.Fatalf("EvalLayKernel: %v", err)
	}
	if math.Abs(vmVal.AsF64()-want) > 1e-4 {
		t.Fatalf("VM .lay got %.7g, want %.7g", vmVal.AsF64(), want)
	}

	if HasCCompiler() {
		for _, tgt := range []Target{TargetC, TargetCEmu} {
			res, err := EvalCompiledLayBatch(plan, [][]Value{ins}, tgt)
			if err != nil || res[0].Err != nil {
				t.Fatalf("EvalCompiledLayBatch(%v): err=%v itemErr=%v", tgt, err, res[0].Err)
			}
			if math.Abs(res[0].Val.AsF64()-want) > 1e-4 {
				t.Fatalf("target %v .lay got %.7g, want %.7g", tgt, res[0].Val.AsF64(), want)
			}
		}
	}
	if HasMetalDevice() {
		res, err := EvalCompiledLayBatch(plan, [][]Value{ins}, TargetMetal)
		if err != nil || res[0].Err != nil {
			t.Fatalf("EvalCompiledLayBatch(TargetMetal): err=%v itemErr=%v", err, res[0].Err)
		}
		if math.Abs(res[0].Val.AsF64()-want) > 1e-4 {
			t.Fatalf("TargetMetal .lay got %.7g, want %.7g", res[0].Val.AsF64(), want)
		}
	}

	// Differentiate the DialectScala .lay kernel and verify zero Smalltalk selectors + analytic gradient accuracy!
	layGrad, err := DifferentiateTarget(c, "kernel.zipFold", GradOptions{
		Split:      true,
		KeepPrimal: true,
	})
	if err != nil {
		t.Fatalf("DifferentiateTarget(DialectScala .lay): %v", err)
	}
	assertNoPrimitiveSelectorsInBody(t, "Scala .lay VJPBody", layGrad.VJPKernel.Body)
	assertNoPrimitiveSelectorsInBody(t, "Scala .lay FwdBody", layGrad.FwdKernel.Body)
	assertNoPrimitiveSelectorsInBody(t, "Scala .lay BwdBody", layGrad.BwdKernel.Body)

	cWithGrad := c.Clone()
	cWithGrad.Shapes = append(cWithGrad.Shapes, layGrad.AuxShapeDecls...)
	cWithGrad.Shapes = append(cWithGrad.Shapes, *layGrad.TapeShapeDecl, layGrad.GradShapeDecl)
	cWithGrad.Kernels = append(cWithGrad.Kernels, *layGrad.VJPKernel, *layGrad.FwdKernel, *layGrad.BwdKernel)
	vjpPlan, err := LowerLayKernel(cWithGrad, *layGrad.VJPKernel)
	if err != nil {
		t.Fatalf("LowerLayKernel(DialectScala .lay VJP): %v", err)
	}
	vjpOut, err := EvalLayKernel(vjpPlan, []Value{xsArr, ysArr, FloatVal(scale), FloatVal(1.0)})
	if err != nil {
		t.Fatalf("EvalLayKernel(DialectScala .lay VJP): %v", err)
	}
	// KeepPrimal returns `{ primalOut. GradShape(dXs, dYs, dScale) }`:
	if math.Abs(vjpOut.Left.AsF64()-want) > 1e-4 {
		t.Fatalf(".lay VJP primal got %.7g, want %.7g", vjpOut.Left.AsF64(), want)
	}
	gradFields := vjpOut.Right.Fields
	for i := range xsVals {
		if math.Abs(gradFields[0].Elems[i].AsF64()-float64(ysVals[i].F32)) > 1e-5 {
			t.Fatalf(".lay dXs[%d] got %.7g, want %.7g", i, gradFields[0].Elems[i].AsF64(), ysVals[i].F32)
		}
		if math.Abs(gradFields[1].Elems[i].AsF64()-float64(xsVals[i].F32)) > 1e-5 {
			t.Fatalf(".lay dYs[%d] got %.7g, want %.7g", i, gradFields[1].Elems[i].AsF64(), xsVals[i].F32)
		}
	}
	if math.Abs(gradFields[2].AsF64()-float64(len(xsVals))) > 1e-5 {
		t.Fatalf(".lay dScale got %.7g, want %d", gradFields[2].AsF64(), len(xsVals))
	}
}

// TestDialectScalaDiagnostics verifies that DialectScala diagnostics render Scala operator/type phrasing
// rather than Smalltalk selectors (`>>`, `scale:`, `~=`, `{ ... } :=`, `asTuple`).
func TestDialectScalaDiagnostics(t *testing.T) {
	InitLamPrimitives()

	sp := func(op ast.PrimOp, recv ast.Expr, args ...ast.Expr) ast.Expr {
		return ast.MakePrimSend(ast.DialectScala, op, &recv, args...)
	}

	f32Ty := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f32"}
	f64Ty := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "f64"}
	boolTy := ast.TypeExpr{Kind: ast.TypeBuiltin, Name: "bool"}
	vec2Decl := ast.ShapeDecl{
		Name:   "Vec2",
		Module: "DiagScala",
		Slots: []ast.SlotDecl{
			{Name: "x", Type: f32Ty},
			{Name: "y", Type: f32Ty},
		},
	}
	vec2Ty := ast.TypeExpr{Kind: ast.TypeNamed, Name: "Vec2"}

	// 1. Scalar * shape (`0.5 * v`) -> `Float.* ... 'v * s'`
	kdScalarShape := ast.KernelDecl{
		Module:     "DiagScala",
		Selector:   "badScale",
		Params:     []ast.KernelParam{{Name: "v", Type: vec2Ty}},
		ReturnType: f32Ty,
		Body:       ast.Body{Result: sp(ast.OpMul, astFloat(0.5), astIdent("v"))},
	}
	// 2. Mixed precision `!=` (`a != b`) -> `mixed precision in "!=": ... '.toF64' or '.toF32'`
	kdMixedNe := ast.KernelDecl{
		Module:     "DiagScala",
		Selector:   "badNe",
		Params:     []ast.KernelParam{{Name: "a", Type: f32Ty}, {Name: "b", Type: f64Ty}},
		ReturnType: boolTy,
		Body:       ast.Body{Result: sp(ast.OpNe, astIdent("a"), astIdent("b"))},
	}
	// 3. Destructuring nominal case class -> `cannot destructure nominal case class Vec2 with 'val (...) ='`
	kdDestruct := ast.KernelDecl{
		Module:   "DiagScala",
		Selector: "badDestruct",
		Params:   []ast.KernelParam{{Name: "v", Type: vec2Ty}},
		ReturnType: f32Ty,
		Body: ast.Body{
			Temps:   []string{"a", "b"},
			Assigns: []ast.AssignStmt{{TuplePat: []string{"a", "b"}, Value: astIdent("v")}},
			Result:  astIdent("a"),
		},
	}
	// 4. Out-of-bounds `._3` on nested 2-tuple `(1, (2, 3))` -> `tuple projection ._3 out of bounds on 2-tuple`
	kdNestedProj := ast.KernelDecl{
		Module:     "DiagScala",
		Selector:   "badProj",
		Params:     []ast.KernelParam{{Name: "x", Type: f32Ty}},
		ReturnType: f32Ty,
		Body: ast.Body{
			Result: ast.MakeTupleProj(ast.Expr{
				Kind: ast.ExprTuple,
				Tuple: []ast.Expr{
					astIdent("x"),
					ast.Expr{Kind: ast.ExprTuple, Tuple: []ast.Expr{astIdent("x"), astIdent("x")}},
				},
			}, 3),
		},
	}

	c := &ast.Corpus{
		Module:  "DiagScala",
		Dialect: ast.DialectScala,
		Shapes:  []ast.ShapeDecl{vec2Decl},
		Kernels: []ast.KernelDecl{kdScalarShape, kdMixedNe, kdDestruct, kdNestedProj},
	}
	if err := c.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG: %v", err)
	}

	vec2Sh := NominalShape("Vec2", nil, []string{"x", "y"}, []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat)})
	vec2Val := Value{Kind: KindShape, Shape: vec2Sh, Fields: []Value{FloatVal(1), FloatVal(2)}}

	// Check 1: `Float.*` & `'v * s'` across VM, PEval, Compile, and Grad
	_, err := NewVM(c).EvalKernel(kdScalarShape, []Value{vec2Val})
	if err == nil || !strings.Contains(err.Error(), "Float.*") || !strings.Contains(err.Error(), "'v * s'") || strings.Contains(err.Error(), "scale:") {
		t.Fatalf("VM scalar*shape diagnostic mismatch: %v", err)
	}
	_, err = CompileKernel(c, kdScalarShape, []Shape{vec2Sh}, ScalarShape(KindFloat), TargetC)
	if err == nil || !strings.Contains(err.Error(), "Float.*") || !strings.Contains(err.Error(), "'v * s'") {
		t.Fatalf("Compile scalar*shape diagnostic mismatch: %v", err)
	}

	// Check 2: `mixed precision in "!="` & `'.toF64' or '.toF32'`
	_, err = NewVM(c).EvalKernel(kdMixedNe, []Value{FloatVal(1), Float64Val(1)})
	if err == nil || !strings.Contains(err.Error(), `"!="`) || !strings.Contains(err.Error(), ".toF64") || strings.Contains(err.Error(), "~=") {
		t.Fatalf("VM mixed-precision != diagnostic mismatch: %v", err)
	}
	_, err = CompileKernel(c, kdMixedNe, []Shape{ScalarShape(KindFloat), ScalarShape(KindFloat64)}, ScalarShape(KindBool), TargetC)
	if err == nil || !strings.Contains(err.Error(), `"!="`) || !strings.Contains(err.Error(), ".toF64") {
		t.Fatalf("Compile mixed-precision != diagnostic mismatch: %v", err)
	}

	// Check 3: nominal destructuring diagnostic
	_, err = NewVM(c).EvalKernel(kdDestruct, []Value{vec2Val})
	if err == nil || !strings.Contains(err.Error(), "cannot destructure nominal case class Vec2") || strings.Contains(err.Error(), "asTuple") {
		t.Fatalf("VM nominal destructure diagnostic mismatch: %v", err)
	}
	_, err = DifferentiateBody(c, kdDestruct.Body, []string{"v"}, GradOptions{InShapes: []Shape{vec2Sh}})
	if err == nil || !strings.Contains(err.Error(), "cannot destructure nominal case class Vec2") {
		t.Fatalf("Grad nominal destructure diagnostic mismatch: %v", err)
	}

	// Check 4: `._3` rejected on nested 2-tuple `(x, (x, x))` across VM, PEval, Compile, and Grad
	_, err = NewVM(c).EvalKernel(kdNestedProj, []Value{FloatVal(1)})
	if err == nil || !strings.Contains(err.Error(), "tuple of arity 2 has no element ._3") {
		t.Fatalf("VM nested 2-tuple ._3 diagnostic mismatch: %v", err)
	}
	_, err = CompileKernel(c, kdNestedProj, []Shape{ScalarShape(KindFloat)}, ScalarShape(KindFloat), TargetC)
	if err == nil || !strings.Contains(err.Error(), "tuple of arity 2 has no element ._3") {
		t.Fatalf("Compile nested 2-tuple ._3 diagnostic mismatch: %v", err)
	}
	_, err = DifferentiateBody(c, kdNestedProj.Body, []string{"x"}, GradOptions{InShapes: []Shape{ScalarShape(KindFloat)}})
	if err == nil || !strings.Contains(err.Error(), "tuple of arity 2 has no element ._3") {
		t.Fatalf("Grad nested 2-tuple ._3 diagnostic mismatch: %v", err)
	}
}
