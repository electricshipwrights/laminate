package ast

import "testing"

// Regression test: in DialectScala, unary `-` (OpNeg) on an unannotated slot read
// whose possible types are `Union:Float|Vec3` must resolve `Float` via `smSel`
// ("negated") rather than dropping `Float` and falsely narrowing the result to `Vec3`.
func TestValidateAndSortDAGUnionScalaOpNegKeepsFloat(t *testing.T) {
	c := &Corpus{
		Dialect: DialectScala,
		Module:  "test",
		Shapes: []ShapeDecl{
			{Name: "Vec3", Slots: []SlotDecl{{Name: "x", Type: TypeExpr{Kind: TypeBuiltin, Name: "f64"}}}},
			{Name: "TapeA", Slots: []SlotDecl{{Name: "s1", Type: TypeExpr{Kind: TypeBuiltin, Name: "f64"}}}},
			{Name: "TapeB", Slots: []SlotDecl{{Name: "s1", Type: TypeExpr{Kind: TypeNamed, Name: "Vec3"}}}},
		},
		Methods: []MethodDecl{
			{
				IsInstance: true,
				Receiver:   "Vec3",
				Selector:   "negated",
				Body: Body{
					Result: Expr{
						Kind:        ExprSend,
						SendKind:    SendShapeCtor,
						TargetShape: "Vec3",
						Args:        []Expr{{Kind: ExprFloat, FloatVal: 0}},
					},
				},
			},
			{
				Module:   "test",
				Selector: "useTape",
				Params:   []string{"tape"},
				Body: Body{
					Temps: []string{"v", "neg"},
					Assigns: []AssignStmt{
						{
							Var: "v",
							Value: Expr{
								Kind:     ExprSend,
								SendKind: SendValue,
								Receiver: &Expr{Kind: ExprIdent, Sym: "tape"},
								Selector: "s1",
							},
						},
						{
							Var: "neg",
							Value: Expr{
								Kind:     ExprSend,
								SendKind: SendValue,
								Receiver: &Expr{Kind: ExprIdent, Sym: "v"},
								Op:       OpNeg,
							},
						},
					},
					Result: Expr{
						Kind:     ExprSend,
						SendKind: SendValue,
						Receiver: &Expr{Kind: ExprIdent, Sym: "neg"},
						Op:       OpGt,
						Args:     []Expr{{Kind: ExprFloat, FloatVal: 0}},
					},
				},
			},
		},
	}
	if err := c.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG falsely narrowed Union:Float|Vec3 across OpNeg: %v", err)
	}
}
