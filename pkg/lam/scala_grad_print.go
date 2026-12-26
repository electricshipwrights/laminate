package lam

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// =============================================================================
// Paste-Safe `@synthesized` Scala `.lay` Inspection Formatter (`lam grad foo.lay`)
// =============================================================================

// FormatScalaSynthesizedGrad formats the compiler-synthesized `@grad` declarations of a Scala `.lay`
// `Corpus` into paste-safe `@synthesized grad <fn> { ... }` blocks (`docs/language.md` §7.2).
// If `filterFn` is non-empty, only `@grad` declarations matching `filterFn` are printed.
func FormatScalaSynthesizedGrad(c *ast.Corpus, filterFn ...string) (string, error) {
	if c == nil || c.Dialect != ast.DialectScala {
		return "", fmt.Errorf("FormatScalaSynthesizedGrad requires a Scala .lay corpus")
	}
	if err := SynthesizeScalaCorpusGrads(c); err != nil {
		return "", err
	}

	wantFn := ""
	if len(filterFn) > 0 {
		wantFn = strings.TrimSpace(filterFn[0])
		wantFn = strings.TrimPrefix(wantFn, "kernel.")
	}

	var specs []ast.ScalaGradSpec
	for _, sp := range c.ScalaGradSpecs {
		if !sp.IsRootPkg {
			continue
		}
		if wantFn != "" && sp.OrigName != wantFn && sp.MonoPrimalSel != wantFn {
			continue
		}
		if !sp.IsCustom {
			specs = append(specs, sp)
		}
	}
	if len(specs) == 0 {
		// Fall back to including root custom `grad` specs or imported synthesized specs if explicitly requested:
		for _, sp := range c.ScalaGradSpecs {
			if wantFn != "" {
				if sp.OrigName == wantFn || sp.MonoPrimalSel == wantFn {
					specs = append(specs, sp)
				}
			} else if sp.IsRootPkg {
				specs = append(specs, sp)
			}
		}
	}
	if len(specs) == 0 {
		if wantFn != "" {
			return "", fmt.Errorf("no '@grad' declaration named %q found in package %s", wantFn, c.Package)
		}
		return "", fmt.Errorf("no '@grad' declarations found in package %s", c.Package)
	}

	shapeMap := c.ShapeMap()
	methodMap := map[string]ast.MethodDecl{}
	for _, md := range c.Methods {
		methodMap[md.Key()] = md
	}

	var sb strings.Builder
	if c.Package != "" {
		fmt.Fprintf(&sb, "package %s\n\n", c.Package)
	}
	if len(c.Imports) > 0 {
		for _, imp := range c.Imports {
			if imp.Alias != "" {
				fmt.Fprintf(&sb, "import %s as %s\n", imp.Path, imp.Alias)
			} else {
				fmt.Fprintf(&sb, "import %s.*\n", imp.Path)
			}
		}
		sb.WriteByte('\n')
	}

	// Document any synthesized `StructName.Cot` layouts referenced in this package:
	var cotComments []string
	for _, sd := range c.Shapes {
		if sd.IsSynthesized && strings.HasSuffix(sd.Name, "__Cot") && sd.ImportedFrom == "" {
			dispName := demangleScalaShapeName(sd.Name, "", "")
			var flds []string
			for _, sl := range sd.Slots {
				flds = append(flds, fmt.Sprintf("%s: %s", sl.Name, formatScalaTypeExpr(sl.Type, "", "")))
			}
			dimBracket := ""
			if len(sd.DimParams) > 0 {
				dimBracket = "[" + strings.Join(sd.DimParams, ", ") + "]"
			}
			cotComments = append(cotComments, fmt.Sprintf("// Synthesized mixed-struct cotangent: case class %s%s(%s)",
				dispName, dimBracket, strings.Join(flds, ", ")))
		}
	}
	if len(cotComments) > 0 {
		for _, line := range cotComments {
			sb.WriteString(line)
			sb.WriteByte('\n')
		}
		sb.WriteByte('\n')
	}

	for idx, sp := range specs {
		if idx > 0 {
			sb.WriteByte('\n')
		}
		formatOneScalaGradBlock(&sb, sp, shapeMap, methodMap)
	}
	return sb.String(), nil
}

func formatOneScalaGradBlock(
	sb *strings.Builder,
	sp ast.ScalaGradSpec,
	shapeMap map[string]ast.ShapeDecl,
	methodMap map[string]ast.MethodDecl,
) {
	if sp.FloatParamName != "" && sp.FloatArgName != "" {
		fmt.Fprintf(sb, "// Specialized instantiation [%s = %s]\n", sp.FloatParamName, sp.FloatArgName)
	}
	sb.WriteString("@synthesized\n")
	var hdrParams []string
	hdrParams = append(hdrParams, sp.DimParams...)
	hdrBracket := ""
	if len(hdrParams) > 0 {
		hdrBracket = "[" + strings.Join(hdrParams, ", ") + "]"
	}
	fmt.Fprintf(sb, "grad %s%s {\n", sp.OrigName, hdrBracket)

	gradName := sp.GradShapeName
	tapeName := sp.TapeShapeName

	// 1. `opaque type Tape = ...`
	if sp.IsCustom && sp.CustomTapeType != nil {
		fmt.Fprintf(sb, "  opaque type Tape = %s\n\n", formatScalaTypeExpr(*sp.CustomTapeType, gradName, tapeName))
	} else if tapeSD, ok := shapeMap[tapeName]; ok {
		if len(tapeSD.Slots) == 1 && tapeSD.Slots[0].Type.Kind == ast.TypeBuiltin && tapeSD.Slots[0].Type.Name == "ZeroCot" {
			sb.WriteString("  opaque type Tape = Unit\n\n")
		} else if len(tapeSD.Slots) == 1 {
			fmt.Fprintf(sb, "  opaque type Tape = %s\n\n", formatScalaTypeExpr(tapeSD.Slots[0].Type, gradName, tapeName))
		} else {
			parts := make([]string, len(tapeSD.Slots))
			for i, sl := range tapeSD.Slots {
				parts[i] = formatScalaTypeExpr(sl.Type, gradName, tapeName)
			}
			fmt.Fprintf(sb, "  opaque type Tape = (%s)\n\n", strings.Join(parts, ", "))
		}
	}

	// 2. `case class Grad(...)` (plus synthesized `+`, `*`, `dot` on scalar `Grad`!)
	gradSD := shapeMap[gradName]
	var gradFieldStrs []string
	for _, sl := range gradSD.Slots {
		if sl.Name == "empty" && sl.Type.Kind == ast.TypeBuiltin && sl.Type.Name == "ZeroCot" {
			continue
		}
		gradFieldStrs = append(gradFieldStrs, fmt.Sprintf("%s: %s", sl.Name, formatScalaTypeExpr(sl.Type, gradName, tapeName)))
	}
	plusMD, hasPlus := methodMap[gradName+">>+"]
	mulMD, hasMul := methodMap[gradName+">>*"]
	dotMD, hasDot := methodMap[gradName+">>dot"]
	if sp.ScalarFloat != "" && (hasPlus || hasMul || hasDot) {
		fmt.Fprintf(sb, "  case class Grad(%s) {\n", strings.Join(gradFieldStrs, ", "))
		if hasPlus {
			fmt.Fprintf(sb, "    def +(o: Grad): Grad = %s\n", formatScalaMethodBody(plusMD.Body, "    ", gradName, tapeName))
		}
		if hasMul {
			scName := "F32"
			if sp.ScalarFloat == "f64" {
				scName = "F64"
			}
			fmt.Fprintf(sb, "    def *(s: %s): Grad = %s\n", scName, formatScalaMethodBody(mulMD.Body, "    ", gradName, tapeName))
		}
		if hasDot {
			scName := "F32"
			if sp.ScalarFloat == "f64" {
				scName = "F64"
			}
			var dotPars []string
			di := 0
			for pi, p := range sp.Params {
				if !sp.ParamActive[pi] {
					continue
				}
				pName := fmt.Sprintf("d%s%s", strings.ToUpper(p.Name[:1]), p.Name[1:])
				if di < len(dotMD.Params) {
					pName = dotMD.Params[di]
				}
				di++
				dotPars = append(dotPars, fmt.Sprintf("%s: %s", pName, formatScalaTypeExpr(p.Type, gradName, tapeName)))
			}
			fmt.Fprintf(sb, "    def dot(%s): %s = %s\n", strings.Join(dotPars, ", "), scName, formatScalaMethodBody(dotMD.Body, "    ", gradName, tapeName))
		}
		sb.WriteString("  }\n\n")
	} else {
		fmt.Fprintf(sb, "  case class Grad(%s)\n\n", strings.Join(gradFieldStrs, ", "))
	}

	// Build primal parameter clause strings:
	paramByName := map[string]ast.TypeExpr{}
	for _, p := range sp.Params {
		paramByName[p.Name] = p.Type
	}
	var clauseStrs []string
	if len(sp.ParamClauses) > 0 {
		for _, cl := range sp.ParamClauses {
			ps := make([]string, len(cl))
			for i, pn := range cl {
				ps[i] = fmt.Sprintf("%s: %s", pn, formatScalaTypeExpr(paramByName[pn], gradName, tapeName))
			}
			clauseStrs = append(clauseStrs, "("+strings.Join(ps, ", ")+")")
		}
	} else {
		ps := make([]string, len(sp.Params))
		for i, p := range sp.Params {
			ps[i] = fmt.Sprintf("%s: %s", p.Name, formatScalaTypeExpr(p.Type, gradName, tapeName))
		}
		clauseStrs = append(clauseStrs, "("+strings.Join(ps, ", ")+")")
	}
	clausesJoined := strings.Join(clauseStrs, "")
	retStr := formatScalaTypeExpr(sp.ReturnType, gradName, tapeName)
	outCotStr := formatScalaTypeExpr(sp.OutCotType, gradName, tapeName)
	kwPrefix := "def"
	if sp.IsKernel {
		kwPrefix = "kernel def"
	}

	// 3. `def fwd...`
	if fwdMD, ok := methodMap[sp.Module+"."+sp.FwdMethodSel]; ok {
		fmt.Fprintf(sb, "  %s fwd%s: (%s, Tape) = %s\n\n",
			kwPrefix, clausesJoined, retStr, formatScalaMethodBody(fwdMD.Body, "  ", gradName, tapeName))
	}

	// 4. `def bwd...`
	if bwdMD, ok := methodMap[sp.Module+"."+sp.BwdMethodSel]; ok {
		fmt.Fprintf(sb, "  %s bwd(tape: Tape, dOut: %s): Grad = %s\n\n",
			kwPrefix, outCotStr, formatScalaMethodBody(bwdMD.Body, "  ", gradName, tapeName))
	}

	// 5. `def vjp...`
	if vjpMD, ok := methodMap[sp.Module+"."+sp.VJPMethodSel]; ok {
		dOutParam := "dOut"
		if len(vjpMD.Params) > 0 {
			dOutParam = vjpMD.Params[len(vjpMD.Params)-1]
		}
		fmt.Fprintf(sb, "  %s vjp%s(%s: %s): Grad = %s\n",
			kwPrefix, clausesJoined, dOutParam, outCotStr, formatScalaMethodBody(vjpMD.Body, "  ", gradName, tapeName))
	}

	sb.WriteString("}\n")
}

func demangleScalaShapeName(rawName, curGradName, curTapeName string) string {
	if rawName == curGradName && curGradName != "" {
		return "Grad"
	}
	if rawName == curTapeName && curTapeName != "" {
		return "Tape"
	}
	name := rawName
	var typeArgs []string
	if idx := strings.Index(name, "_lay_"); idx >= 0 {
		suffix := name[idx+5:]
		name = name[:idx]
		for _, tok := range strings.Split(suffix, "_") {
			if tok != "" {
				typeArgs = append(typeArgs, tok)
			}
		}
	}
	if strings.HasSuffix(name, "__Cot") {
		name = strings.TrimSuffix(name, "__Cot") + ".Cot"
	} else if strings.HasSuffix(name, "__Grad") {
		name = strings.TrimSuffix(name, "__Grad") + ".Grad"
	} else if strings.HasSuffix(name, "__Tape") {
		name = strings.TrimSuffix(name, "__Tape") + ".Tape"
	}
	if len(typeArgs) > 0 {
		return name + "[" + strings.Join(typeArgs, ", ") + "]"
	}
	return name
}

func formatScalaTypeExpr(t ast.TypeExpr, curGradName, curTapeName string) string {
	switch t.Kind {
	case ast.TypeBuiltin:
		switch t.Name {
		case "f32", "Float":
			return "F32"
		case "f64":
			return "F64"
		case "i32":
			return "I32"
		case "bool":
			return "Bool"
		case "ZeroCot":
			return "Unit"
		default:
			return t.Name
		}
	case ast.TypeTuple:
		parts := make([]string, len(t.Tuple))
		for i, el := range t.Tuple {
			parts[i] = formatScalaTypeExpr(el, curGradName, curTapeName)
		}
		return "(" + strings.Join(parts, ", ") + ")"
	case ast.TypeArray:
		el := formatScalaTypeExpr(*t.Elem, curGradName, curTapeName)
		if t.IsBuf2D {
			return fmt.Sprintf("Buf2D[%s, %s, %s]", el, ast.FormatDimSpec(t.RowsDim), ast.FormatDimSpec(t.ColsDim))
		}
		dimStr := ast.FormatDimSpec(t.Dim)
		isSym := t.IsLayBuf || t.Dim.IsEmpty
		for _, a := range t.Dim.Atoms {
			if _, err := strconv.Atoi(a); err != nil && a != "" {
				isSym = true
			}
		}
		if isSym {
			return fmt.Sprintf("Buf[%s, %s]", el, dimStr)
		}
		return fmt.Sprintf("Arr[%s, %s]", el, dimStr)
	case ast.TypeNamed:
		base := demangleScalaShapeName(t.Name, curGradName, curTapeName)
		if t.Prec == "f64" && !strings.Contains(base, "[") {
			base += "[F64]"
		} else if !strings.Contains(base, "[") && len(t.ValTypeArgs) > 0 {
			vparts := make([]string, len(t.ValTypeArgs))
			for i, va := range t.ValTypeArgs {
				vparts[i] = formatScalaTypeExpr(va, curGradName, curTapeName)
			}
			base += "[" + strings.Join(vparts, ", ") + "]"
		}
		if len(t.TypeArgs) > 0 && base != "Grad" && base != "Tape" {
			dparts := make([]string, len(t.TypeArgs))
			for i, da := range t.TypeArgs {
				dparts[i] = ast.FormatDimSpec(da)
			}
			if strings.HasSuffix(base, "]") {
				base = base[:len(base)-1] + ", " + strings.Join(dparts, ", ") + "]"
			} else {
				base += "[" + strings.Join(dparts, ", ") + "]"
			}
		}
		return base
	}
	return "?"
}

func formatScalaMethodBody(b ast.Body, indent, curGradName, curTapeName string) string {
	if len(b.Assigns) == 0 {
		return formatScalaExpr(b.Result, indent, curGradName, curTapeName)
	}
	var sb strings.Builder
	sb.WriteString("{\n")
	inner := indent + "  "
	for _, a := range b.Assigns {
		if a.Var != "" {
			fmt.Fprintf(&sb, "%sval %s = %s\n", inner, cleanScalaVarIdent(a.Var), formatScalaExpr(a.Value, inner, curGradName, curTapeName))
		} else if len(a.TuplePat) > 0 {
			pats := make([]string, len(a.TuplePat))
			for i, p := range a.TuplePat {
				pats[i] = cleanScalaVarIdent(p)
			}
			fmt.Fprintf(&sb, "%sval (%s) = %s\n", inner, strings.Join(pats, ", "), formatScalaExpr(a.Value, inner, curGradName, curTapeName))
		}
	}
	fmt.Fprintf(&sb, "%s%s\n%s}", inner, formatScalaExpr(b.Result, inner, curGradName, curTapeName), indent)
	return sb.String()
}

func cleanScalaVarIdent(name string) string {
	if strings.HasPrefix(name, "_dim_") {
		return strings.TrimPrefix(name, "_dim_")
	}
	if name == "_" {
		return "_"
	}
	s := strings.TrimLeft(name, "_")
	for strings.Contains(s, "__") {
		s = strings.ReplaceAll(s, "__", "_")
	}
	if s == "" || s[0] < 'a' || s[0] > 'z' {
		return "v_" + s
	}
	return s
}

func formatScalaClosure(block ast.Expr, indent, curGradName, curTapeName string) string {
	if block.Kind != ast.ExprBlock || block.BlockBody == nil {
		return formatScalaExpr(block, indent, curGradName, curTapeName)
	}
	var parHeader string
	if len(block.BlockPars) == 1 {
		parHeader = cleanScalaVarIdent(block.BlockPars[0]) + " =>"
	} else if len(block.BlockPars) > 1 {
		pars := make([]string, len(block.BlockPars))
		for i, p := range block.BlockPars {
			pars[i] = cleanScalaVarIdent(p)
		}
		parHeader = "(" + strings.Join(pars, ", ") + ") =>"
	}
	if len(block.BlockBody.Assigns) == 0 {
		res := formatScalaExpr(block.BlockBody.Result, indent, curGradName, curTapeName)
		if parHeader == "" {
			return "{ " + res + " }"
		}
		return "{ " + parHeader + " " + res + " }"
	}
	var sb strings.Builder
	sb.WriteString("{")
	if parHeader != "" {
		sb.WriteByte(' ')
		sb.WriteString(parHeader)
	}
	sb.WriteByte('\n')
	inner := indent + "  "
	for _, a := range block.BlockBody.Assigns {
		if a.Var != "" {
			fmt.Fprintf(&sb, "%sval %s = %s\n", inner, cleanScalaVarIdent(a.Var), formatScalaExpr(a.Value, inner, curGradName, curTapeName))
		} else if len(a.TuplePat) > 0 {
			pats := make([]string, len(a.TuplePat))
			for i, p := range a.TuplePat {
				pats[i] = cleanScalaVarIdent(p)
			}
			fmt.Fprintf(&sb, "%sval (%s) = %s\n", inner, strings.Join(pats, ", "), formatScalaExpr(a.Value, inner, curGradName, curTapeName))
		}
	}
	fmt.Fprintf(&sb, "%s%s\n%s}", inner, formatScalaExpr(block.BlockBody.Result, inner, curGradName, curTapeName), indent)
	return sb.String()
}

func formatScalaExpr(e ast.Expr, indent, curGradName, curTapeName string) string {
	switch e.Kind {
	case ast.ExprSelf:
		return "this"
	case ast.ExprZeroCot:
		return "()"
	case ast.ExprInt:
		return strconv.FormatInt(e.IntVal, 10)
	case ast.ExprFloat:
		s := strconv.FormatFloat(e.FloatVal, 'g', -1, 64)
		if !strings.ContainsAny(s, ".eE") {
			s += ".0"
		}
		if e.FloatSuffix == 'f' {
			s += "f"
		} else if e.FloatSuffix == 'd' {
			s += "d"
		}
		return s
	case ast.ExprBool:
		if e.BoolVal {
			return "true"
		}
		return "false"
	case ast.ExprSymbol:
		switch e.Sym {
		case "periodic":
			return "Halo.Periodic"
		case "zero":
			return "Halo.Zero"
		default:
			return e.Sym
		}
	case ast.ExprIdent:
		return cleanScalaVarIdent(e.Sym)
	case ast.ExprTuple:
		// Flatten right-nested internal 2-tuples `(a, (b, c))` when `TupleArity == 0` or format direct elements:
		parts := make([]string, len(e.Tuple))
		for i, el := range e.Tuple {
			parts[i] = formatScalaExpr(el, indent, curGradName, curTapeName)
		}
		return "(" + strings.Join(parts, ", ") + ")"
	case ast.ExprBlock:
		return formatScalaClosure(e, indent, curGradName, curTapeName)
	case ast.ExprSend:
		return formatScalaSend(e, indent, curGradName, curTapeName)
	}
	return "?"
}

func formatScalaSend(e ast.Expr, indent, curGradName, curTapeName string) string {
	switch e.SendKind {
	case ast.SendShapeCtor:
		ctor := demangleScalaShapeName(e.TargetShape, curGradName, curTapeName)
		if len(e.Args) == 1 && e.Args[0].Kind == ast.ExprZeroCot {
			if ctor == "Tape" {
				return "()"
			}
			return ctor + "()"
		}
		args := make([]string, len(e.Args))
		for i, a := range e.Args {
			args[i] = formatScalaExpr(a, indent, curGradName, curTapeName)
		}
		return fmt.Sprintf("%s(%s)", ctor, strings.Join(args, ", "))

	case ast.SendShapeFromTuple:
		ctor := demangleScalaShapeName(e.TargetShape, curGradName, curTapeName)
		return fmt.Sprintf("%s.fromTuple(%s)", ctor, formatScalaExpr(e.Args[0], indent, curGradName, curTapeName))

	case ast.SendModuleMethod:
		fn := demangleScalaMethodSelector(e.Selector)
		var args []string
		for _, a := range e.Args {
			if a.Kind == ast.ExprIdent && strings.HasPrefix(a.Sym, "_dim_") {
				continue
			}
			args = append(args, formatScalaExpr(a, indent, curGradName, curTapeName))
		}
		return fmt.Sprintf("%s(%s)", fn, strings.Join(args, ", "))
	}

	op := e.EffectiveOp()
	if op == ast.OpArrLit {
		args := make([]string, len(e.Args))
		for i, a := range e.Args {
			args[i] = formatScalaExpr(a, indent, curGradName, curTapeName)
		}
		return fmt.Sprintf("Arr(%s)", strings.Join(args, ", "))
	}
	if op == ast.OpSelectPrec && len(e.Args) == 2 {
		return fmt.Sprintf("selectPrec(%s, %s)",
			formatScalaExpr(e.Args[0], indent, curGradName, curTapeName),
			formatScalaExpr(e.Args[1], indent, curGradName, curTapeName))
	}

	recvStr := ""
	if e.Receiver != nil {
		recvStr = formatScalaExpr(*e.Receiver, indent, curGradName, curTapeName)
	}

	switch op {
	case ast.OpAdd, ast.OpSub, ast.OpMul, ast.OpDiv, ast.OpMod,
		ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe,
		ast.OpAnd, ast.OpOr:
		opSym := op.Format(ast.DialectScala)
		rhsStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		return fmt.Sprintf("(%s %s %s)", recvStr, opSym, rhsStr)

	case ast.OpNeg:
		return fmt.Sprintf("(-%s)", recvStr)
	case ast.OpNot:
		return fmt.Sprintf("(!%s)", recvStr)
	case ast.OpToF32:
		return recvStr + ".toF32"
	case ast.OpToF64:
		return recvStr + ".toF64"
	case ast.OpToI32:
		return recvStr + ".toI32"
	case ast.OpFloorI32:
		return recvStr + ".floorI32"
	case ast.OpSin:
		return recvStr + ".sin"
	case ast.OpCos:
		return recvStr + ".cos"
	case ast.OpExp:
		return recvStr + ".exp"
	case ast.OpSqrt:
		return recvStr + ".sqrt"
	case ast.OpLn:
		return recvStr + ".ln"
	case ast.OpRsqrt:
		return recvStr + ".rsqrt"
	case ast.OpAtan2:
		return fmt.Sprintf("%s.atan2(%s)", recvStr, formatScalaExpr(e.Args[0], indent, curGradName, curTapeName))
	case ast.OpSize:
		return recvStr + ".size"
	case ast.OpRows:
		return recvStr + ".rows"
	case ast.OpCols:
		return recvStr + ".cols"
	case ast.OpView:
		return recvStr + ".view"
	case ast.OpToBuf:
		return recvStr + ".toBuf"
	case ast.OpToBufs:
		if len(e.Args) == 0 {
			return recvStr + ".toBufs"
		}
		parts := make([]string, 1+len(e.Args))
		parts[0] = recvStr
		for i, a := range e.Args {
			parts[1+i] = formatScalaExpr(a, indent, curGradName, curTapeName)
		}
		return fmt.Sprintf("View.toBufs(%s)", strings.Join(parts, ", "))
	case ast.OpUnzipToBuf:
		return recvStr + ".unzipToBuf"
	case ast.OpSum:
		return recvStr + ".sum"
	case ast.OpIota:
		return fmt.Sprintf("(0 until %s)", recvStr)
	case ast.OpTupleProj:
		return fmt.Sprintf("%s._%d", recvStr, e.TupleIdx)
	case ast.OpApplyQuot:
		if e.Receiver != nil && e.Receiver.Kind == ast.ExprBlock && len(e.Args) == 0 && e.Receiver.BlockBody != nil {
			return formatScalaMethodBody(*e.Receiver.BlockBody, indent, curGradName, curTapeName)
		}
		args := make([]string, len(e.Args))
		for i, a := range e.Args {
			args[i] = formatScalaExpr(a, indent, curGradName, curTapeName)
		}
		return fmt.Sprintf("%s(%s)", recvStr, strings.Join(args, ", "))
	case ast.OpAt:
		args := make([]string, len(e.Args))
		for i, a := range e.Args {
			args[i] = formatScalaExpr(a, indent, curGradName, curTapeName)
		}
		return fmt.Sprintf("%s(%s)", recvStr, strings.Join(args, ", "))
	case ast.OpZip:
		return fmt.Sprintf("%s.zip(%s)", recvStr, formatScalaExpr(e.Args[0], indent, curGradName, curTapeName))
	case ast.OpViewZip:
		parts := make([]string, 1+len(e.Args))
		parts[0] = recvStr
		for i, a := range e.Args {
			parts[1+i] = formatScalaExpr(a, indent, curGradName, curTapeName)
		}
		return fmt.Sprintf("View.zip(%s)", strings.Join(parts, ", "))
	case ast.OpViewMap:
		parts := make([]string, len(e.Args))
		parts[0] = recvStr
		for i := 0; i < len(e.Args)-1; i++ {
			parts[1+i] = formatScalaExpr(e.Args[i], indent, curGradName, curTapeName)
		}
		return fmt.Sprintf("View.map(%s) %s", strings.Join(parts, ", "), formatScalaClosure(e.Args[len(e.Args)-1], indent, curGradName, curTapeName))
	case ast.OpRotate:
		return fmt.Sprintf("%s.rotate(%s)", recvStr, formatScalaExpr(e.Args[0], indent, curGradName, curTapeName))
	case ast.OpSlice:
		return fmt.Sprintf("%s.slice(%s, %s)", recvStr,
			formatScalaExpr(e.Args[0], indent, curGradName, curTapeName),
			formatScalaExpr(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpUpdated:
		return fmt.Sprintf("%s.updated(%s, %s)", recvStr,
			formatScalaExpr(e.Args[0], indent, curGradName, curTapeName),
			formatScalaExpr(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpShift3D:
		return fmt.Sprintf("%s.shift3d(%s, %s)", recvStr,
			formatScalaExpr(e.Args[0], indent, curGradName, curTapeName),
			formatScalaExpr(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpShift3DHalo:
		return fmt.Sprintf("%s.shift3d(%s, %s, %s)", recvStr,
			formatScalaExpr(e.Args[0], indent, curGradName, curTapeName),
			formatScalaExpr(e.Args[1], indent, curGradName, curTapeName),
			formatScalaExpr(e.Args[2], indent, curGradName, curTapeName))
	case ast.OpStencil6:
		return fmt.Sprintf("%s.stencil6(%s, %s)", recvStr,
			formatScalaExpr(e.Args[0], indent, curGradName, curTapeName),
			formatScalaExpr(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpSelect:
		return fmt.Sprintf("select(%s, %s, %s)", recvStr,
			formatScalaExpr(e.Args[0], indent, curGradName, curTapeName),
			formatScalaExpr(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpIf:
		tBranch := formatScalaBranchBlock(e.Args[0], indent, curGradName, curTapeName)
		fBranch := formatScalaBranchBlock(e.Args[1], indent, curGradName, curTapeName)
		return fmt.Sprintf("if (%s) %s else %s", recvStr, tBranch, fBranch)
	case ast.OpMap:
		return fmt.Sprintf("%s.map %s", recvStr, formatScalaClosure(e.Args[0], indent, curGradName, curTapeName))
	case ast.OpWithMap:
		other := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		return fmt.Sprintf("%s.zip(%s).map %s", recvStr, other, formatScalaClosure(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpFold:
		initStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		return fmt.Sprintf("%s.fold(%s) %s", recvStr, initStr, formatScalaClosure(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpFoldLeft:
		initStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		return fmt.Sprintf("%s.foldLeft(%s) %s", recvStr, initStr, formatScalaClosure(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpScan:
		initStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		return fmt.Sprintf("%s.scan(%s) %s", recvStr, initStr, formatScalaClosure(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpReduce2D:
		inner := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		initStr := formatScalaExpr(e.Args[1], indent, curGradName, curTapeName)
		return fmt.Sprintf("%s.reduce2d(%s, %s) %s", recvStr, inner, initStr, formatScalaClosure(e.Args[2], indent, curGradName, curTapeName))
	case ast.OpTabulate2D:
		cols := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		return fmt.Sprintf("%s.tabulate2d(%s) %s", recvStr, cols, formatScalaClosure(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpSolves:
		tolStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		return fmt.Sprintf("%s.solves(%s) %s", recvStr, tolStr, formatScalaClosure(e.Args[1], indent, curGradName, curTapeName))
	case ast.OpLuSolve:
		rhsStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		return fmt.Sprintf("Solver.luSolve(%s, %s)", recvStr, rhsStr)
	case ast.OpLuFactor:
		return fmt.Sprintf("Solver.luFactor(%s)", recvStr)
	case ast.OpLuSolveFactored:
		pivStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		rhsStr := formatScalaExpr(e.Args[1], indent, curGradName, curTapeName)
		trStr := formatScalaExpr(e.Args[2], indent, curGradName, curTapeName)
		return fmt.Sprintf("Solver.luSolveFactored(%s, %s, %s, %s)", recvStr, pivStr, rhsStr, trStr)
	case ast.OpPcg, ast.OpBicgstab:
		name := "Solver.pcg"
		if op == ast.OpBicgstab {
			name = "Solver.bicgstab"
		}
		x0Str := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		tolStr := formatScalaExpr(e.Args[1], indent, curGradName, curTapeName)
		maxStr := formatScalaExpr(e.Args[2], indent, curGradName, curTapeName)
		opStr := formatScalaClosure(e.Args[3], indent, curGradName, curTapeName)
		preStr := formatScalaClosure(e.Args[4], indent, curGradName, curTapeName)
		return fmt.Sprintf("%s(%s, %s, %s, %s)(operator = %s, precond = %s)", name, recvStr, x0Str, tolStr, maxStr, opStr, preStr)
	case ast.OpConverge:
		tolStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		maxStr := formatScalaExpr(e.Args[1], indent, curGradName, curTapeName)
		stepStr := formatScalaClosure(e.Args[2], indent, curGradName, curTapeName)
		return fmt.Sprintf("Solver.converge(%s, %s, %s) %s", recvStr, tolStr, maxStr, stepStr)
	case ast.OpLaySolves:
		tolStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		maxStr := formatScalaExpr(e.Args[1], indent, curGradName, curTapeName)
		stepStr := formatScalaClosure(e.Args[2], indent, curGradName, curTapeName)
		return fmt.Sprintf("Solver.solves(%s, %s, %s) %s", recvStr, tolStr, maxStr, stepStr)
	case ast.OpLayLoop:
		stepsStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		cpStr := formatScalaExpr(e.Args[1], indent, curGradName, curTapeName)
		stepStr := formatScalaClosure(e.Args[2], indent, curGradName, curTapeName)
		return fmt.Sprintf("Solver.loop(%s, %s, %s) %s", recvStr, stepsStr, cpStr, stepStr)
	case ast.OpScatterAdd:
		srcStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		fnStr := formatScalaClosure(e.Args[1], indent, curGradName, curTapeName)
		return fmt.Sprintf("%s.scatterAdd(%s) %s", recvStr, srcStr, fnStr)
	case ast.OpEvolve, ast.OpEvolveCheckpointed:
		name := "Solver.evolve"
		if op == ast.OpEvolveCheckpointed {
			name = "Solver.evolveCheckpointed"
		}
		stepsStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		cpStr := formatScalaExpr(e.Args[1], indent, curGradName, curTapeName)
		stepStr := formatScalaClosure(e.Args[2], indent, curGradName, curTapeName)
		return fmt.Sprintf("%s(%s, %s, %s) %s", name, recvStr, stepsStr, cpStr, stepStr)
	case ast.OpEvolveBwd:
		dOutStr := formatScalaExpr(e.Args[0], indent, curGradName, curTapeName)
		stepsStr := formatScalaExpr(e.Args[1], indent, curGradName, curTapeName)
		cpStr := formatScalaExpr(e.Args[2], indent, curGradName, curTapeName)
		fwdStr := formatScalaClosure(e.Args[3], indent, curGradName, curTapeName)
		bwdStr := formatScalaClosure(e.Args[4], indent, curGradName, curTapeName)
		return fmt.Sprintf("Solver.evolveBwd(%s, %s, %s, %s)(stepFwd = %s, stepBwd = %s)", recvStr, dOutStr, stepsStr, cpStr, fwdStr, bwdStr)
	case ast.OpCopy:
		parts := make([]string, len(e.Args))
		for i, a := range e.Args {
			kw := ""
			if i < len(e.Keywords) {
				kw = strings.TrimSuffix(e.Keywords[i], ":")
			}
			parts[i] = fmt.Sprintf("%s = %s", kw, formatScalaExpr(a, indent, curGradName, curTapeName))
		}
		return fmt.Sprintf("%s.copy(%s)", recvStr, strings.Join(parts, ", "))
	}

	// User method / field read:
	sel := demangleScalaMethodSelector(e.Selector)
	if e.IsBinary && len(e.Args) == 1 {
		return fmt.Sprintf("(%s %s %s)", recvStr, sel, formatScalaExpr(e.Args[0], indent, curGradName, curTapeName))
	}
	if len(e.Args) == 0 && (len(e.Keywords) == 0 || (len(e.Keywords) == 1 && e.Keywords[0] == "\x00prop")) {
		if recvStr == "this" {
			return sel
		}
		return recvStr + "." + sel
	}
	var args []string
	for _, a := range e.Args {
		if a.Kind == ast.ExprIdent && strings.HasPrefix(a.Sym, "_dim_") {
			continue
		}
		args = append(args, formatScalaExpr(a, indent, curGradName, curTapeName))
	}
	if recvStr == "this" {
		return fmt.Sprintf("%s(%s)", sel, strings.Join(args, ", "))
	}
	return fmt.Sprintf("%s.%s(%s)", recvStr, sel, strings.Join(args, ", "))
}

func demangleScalaMethodSelector(sel string) string {
	s := sel
	if idx := strings.Index(s, "_lay_"); idx >= 0 {
		// e.g. `quad1Img__fwd_lay_F32` or `sinc_lay_F64`
		s = s[:idx]
	}
	s = strings.TrimSuffix(s, ":")
	if strings.HasSuffix(s, "__fwd") {
		return strings.TrimSuffix(s, "__fwd") + ".fwd"
	}
	if strings.HasSuffix(s, "__bwd") {
		return strings.TrimSuffix(s, "__bwd") + ".bwd"
	}
	if strings.HasSuffix(s, "__vjp") {
		return strings.TrimSuffix(s, "__vjp") + ".vjp"
	}
	return s
}

func formatScalaBranchBlock(e ast.Expr, indent, curGradName, curTapeName string) string {
	if e.Kind == ast.ExprBlock && e.BlockBody != nil {
		return formatScalaMethodBody(*e.BlockBody, indent, curGradName, curTapeName)
	}
	return "{ " + formatScalaExpr(e, indent, curGradName, curTapeName) + " }"
}
