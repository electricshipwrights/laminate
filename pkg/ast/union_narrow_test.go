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

// Regression test: when one member of a union returns an unknown type (""),
// ValidateAndSortDAG must retain the known members in an open union (`Union:...|?`)
// instead of collapsing to "" and fanning out call edges to unrelated implementations
// (which would create false cycle errors).
func TestValidateAndSortDAGOpenUnionPreservesKnownMembers(t *testing.T) {
	c := &Corpus{
		Dialect: DialectScala,
		Module:  "test",
		Shapes: []ShapeDecl{
			{Name: "UntypedBox", Untyped: true, Slots: []SlotDecl{{Name: "val0"}}},
			{Name: "Unrelated", Slots: []SlotDecl{{Name: "u", Type: TypeExpr{Kind: TypeBuiltin, Name: "f64"}}}},
			{Name: "TapeA", Slots: []SlotDecl{{Name: "s1", Type: TypeExpr{Kind: TypeBuiltin, Name: "f64"}}}},
			{Name: "TapeB", Slots: []SlotDecl{{Name: "s1", Type: TypeExpr{Kind: TypeNamed, Name: "UntypedBox"}}}},
		},
		Methods: []MethodDecl{
			{
				// UntypedBox.negated returns an unannotated parameter -> unknown knownMethodRet ("").
				IsInstance: true,
				Receiver:   "UntypedBox",
				Selector:   "negated",
				Body: Body{
					Result: Expr{
						Kind:     ExprSend,
						SendKind: SendValue,
						Receiver: &Expr{Kind: ExprSelf},
						Selector: "val0",
					},
				},
			},
			{
				IsInstance: true,
				Receiver:   "Float",
				Selector:   "foo",
				Body:       Body{Result: Expr{Kind: ExprFloat, FloatVal: 1}},
			},
			{
				// Unrelated.foo calls useTape, which would form a false cycle if `w := -v`
				// collapsed Union:Float|? to "" and fanned out `w.foo` to Unrelated>>foo.
				IsInstance: true,
				Receiver:   "Unrelated",
				Selector:   "foo",
				Body: Body{
					Result: Expr{
						Kind:         ExprSend,
						SendKind:     SendModuleMethod,
						TargetModule: "test",
						Selector:     "useTape",
						Args:         []Expr{{Kind: ExprFloat, FloatVal: 0}},
					},
				},
			},
			{
				Module:   "test",
				Selector: "useTape",
				Params:   []string{"tape"},
				Body: Body{
					Temps: []string{"v", "w"},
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
							Var: "w",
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
						Receiver: &Expr{Kind: ExprIdent, Sym: "w"},
						Selector: "foo",
					},
				},
			},
		},
	}
	if err := c.ValidateAndSortDAG(); err != nil {
		t.Fatalf("ValidateAndSortDAG created false cycle from open union: %v", err)
	}
}
