package ast

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// ScalaTypeParamBound classifies `[M, N]` symbolic runtime dimensions vs `[T: Float]` / `[T: Val]` type parameters (§4.2).
type ScalaTypeParamBound int

const (
	ScalaBoundDim   ScalaTypeParamBound = iota // bare `UpperIdent`: non-negative runtime symbolic I32 dimension
	ScalaBoundFloat                            // `UpperIdent : Float`: monomorphized precision parameter (`F32` or `F64`)
	ScalaBoundVal                              // `UpperIdent : Val`: monomorphized concrete value type parameter
)

func (b ScalaTypeParamBound) String() string {
	switch b {
	case ScalaBoundFloat:
		return "Float"
	case ScalaBoundVal:
		return "Val"
	default:
		return "Dim"
	}
}

// ScalaTypeParam represents one item in a `.lay` `[TypeParam, ...]` header.
type ScalaTypeParam struct {
	Name  string
	Bound ScalaTypeParamBound
	Line  int
	Col   int
}

// ScalaTypeAstKind classifies surface `.lay` type expressions (§3.1).
type ScalaTypeAstKind int

const (
	ScalaTypeQual  ScalaTypeAstKind = iota // `F32`, `F64`, `I32`, `Bool`, `Arr[...]`, `View[...]`, `Buf[...]`, `Buf2D[...]`, or `QualType[...]`
	ScalaTypeTuple                         // `(T1, T2, ...)` (>= 2 elements)
)

// ScalaTypeArg represents a single argument inside `QualType[TypeArg, ...]`: either an integer literal (`16`, `0`, `-1`) or a `ScalaTypeAst`.
type ScalaTypeArg struct {
	IsIntLit bool
	IntVal   int
	Type     ScalaTypeAst
	Line     int
	Col      int
}

func (a ScalaTypeArg) Clone() ScalaTypeArg {
	return ScalaTypeArg{
		IsIntLit: a.IsIntLit,
		IntVal:   a.IntVal,
		Type:     a.Type.Clone(),
		Line:     a.Line,
		Col:      a.Col,
	}
}

func (a ScalaTypeArg) Format() string {
	if a.IsIntLit {
		return strconv.Itoa(a.IntVal)
	}
	return a.Type.Format()
}

// ScalaTypeAst represents a parsed `.lay` surface `TypeExpr` before Pass-0 alias expansion and kind checking.
type ScalaTypeAst struct {
	Kind     ScalaTypeAstKind
	QualPath []string       // e.g. `["F32"]`, `["Complex"]`, `["v3", "Vec3"]`, `["FacePair", "Cot"]`, `["kochin", "kochinRw", "Grad"]`
	Args     []ScalaTypeArg // optional `[...]` arguments
	Tuple    []ScalaTypeAst // `ScalaTypeTuple` (>= 2)
	Line     int
	Col      int
}

func (t ScalaTypeAst) Clone() ScalaTypeAst {
	out := ScalaTypeAst{
		Kind:     t.Kind,
		QualPath: append([]string(nil), t.QualPath...),
		Line:     t.Line,
		Col:      t.Col,
	}
	if len(t.Args) > 0 {
		out.Args = make([]ScalaTypeArg, len(t.Args))
		for i := range t.Args {
			out.Args[i] = t.Args[i].Clone()
		}
	}
	if len(t.Tuple) > 0 {
		out.Tuple = make([]ScalaTypeAst, len(t.Tuple))
		for i := range t.Tuple {
			out.Tuple[i] = t.Tuple[i].Clone()
		}
	}
	return out
}

func (t ScalaTypeAst) Format() string {
	switch t.Kind {
	case ScalaTypeTuple:
		parts := make([]string, len(t.Tuple))
		for i, el := range t.Tuple {
			parts[i] = el.Format()
		}
		return "(" + strings.Join(parts, ", ") + ")"
	default:
		head := strings.Join(t.QualPath, ".")
		if len(t.Args) == 0 {
			return head
		}
		parts := make([]string, len(t.Args))
		for i, a := range t.Args {
			parts[i] = a.Format()
		}
		return head + "[" + strings.Join(parts, ", ") + "]"
	}
}

// ScalaTypedParam represents `name: TypeExpr` in `.lay` `case class` fields and `def` / `kernel def` parameter clauses.
type ScalaTypedParam struct {
	Name string
	Type ScalaTypeAst
	Line int
	Col  int
}

func (p ScalaTypedParam) Clone() ScalaTypedParam {
	return ScalaTypedParam{
		Name: p.Name,
		Type: p.Type.Clone(),
		Line: p.Line,
		Col:  p.Col,
	}
}

type scalaLayTypeAlias struct {
	Name       string
	TypeParams []ScalaTypeParam
	Target     ScalaTypeAst
	File       string
	Line       int
	Col        int
}

type scalaLayDefDecl struct {
	HasGrad    bool
	GradRemat  bool
	Render     *RenderSpec
	IsKernel   bool
	IsInstance bool
	Receiver   string // nominal receiver summary when inside `case class`
	Name       string
	TypeParams []ScalaTypeParam
	Clauses    [][]ScalaTypedParam
	ReturnType ScalaTypeAst
	Body       Body
	File       string
	Line       int
	Col        int
	StartByte  int
	EndByte    int
}

func (d scalaLayDefDecl) AllParams() []ScalaTypedParam {
	var all []ScalaTypedParam
	for _, cl := range d.Clauses {
		all = append(all, cl...)
	}
	return all
}

func (d scalaLayDefDecl) ParamClauseNames() [][]string {
	out := make([][]string, len(d.Clauses))
	for i, cl := range d.Clauses {
		names := make([]string, len(cl))
		for j, p := range cl {
			names[j] = p.Name
		}
		out[i] = names
	}
	return out
}

type scalaLayClassDecl struct {
	Name       string
	TypeParams []ScalaTypeParam
	Fields     []ScalaTypedParam
	Methods    []scalaLayDefDecl
	File       string
	Line       int
	Col        int
	StartByte  int
	EndByte    int
}

type scalaLayExtDecl struct {
	TypeParams []ScalaTypeParam
	RecvParam  string
	RecvType   ScalaTypeAst
	Methods    []scalaLayDefDecl
	File       string
	Line       int
	Col        int
}

type scalaLayConstDecl struct {
	Name      string
	TypeAnn   *ScalaTypeAst
	Value     Expr
	File      string
	Line      int
	Col       int
	StartByte int
	EndByte   int
}

type scalaLayGradBlock struct {
	TargetName string
	TypeParams []ScalaTypeParam
	TapeAlias  *scalaLayTypeAlias
	GradClass  *scalaLayClassDecl
	Methods    []scalaLayDefDecl
	File       string
	Line       int
	Col        int
	StartByte  int
	EndByte    int
}

type rawScalaLayFile struct {
	Label       string
	Source      string
	Package     string
	HasPackage  bool
	Imports     []scalaImport
	TypeAliases []scalaLayTypeAlias
	Classes     []scalaLayClassDecl
	Extensions  []scalaLayExtDecl
	Consts      []scalaLayConstDecl
	Defs        []scalaLayDefDecl
	GradBlocks  []scalaLayGradBlock
}

// CheckScalaFloatLiteralRange enforces §2.2 precision-scoped literal range guards:
//   - F64 (`isF64 == true`): nonzero magnitudes must lie in `[1e-28, 1e35]` (preventing silent Metal `df64` `lo`-limb underflow)
//   - F32 (`isF64 == false`): nonzero magnitudes must lie in `[1.18e-38, 3.40e38]` (IEEE float32 normal range)
func CheckScalaFloatLiteralRange(val float64, isF64 bool) error {
	if val == 0.0 {
		return nil
	}
	if math.IsNaN(val) || math.IsInf(val, 0) {
		return fmt.Errorf("non-finite float literal %v is disallowed", val)
	}
	absV := math.Abs(val)
	if isF64 {
		if absV < 1e-28 || absV > 1e35 {
			return fmt.Errorf("F64 float literal %g has magnitude |%g| outside [1e-28, 1e35] (required so Metal 2-limb df64 representations never underflow their lo limb or overflow float32)", val, absV)
		}
		return nil
	}
	if absV < 1.18e-38 || absV > 3.40e38 {
		return fmt.Errorf("F32 float literal %g has magnitude |%g| outside IEEE float32 normal range [1.18e-38, 3.40e38]", val, absV)
	}
	return nil
}
