package lam

// GradStatus classifies how `lam grad` (reverse-mode AD) treats a base primitive.
type GradStatus string

const (
	// GradYes: differentiated; cotangents flow through the primitive.
	GradYes GradStatus = "yes"
	// GradZero: accepted, but its result is integer- or bool-valued, so it carries no gradient.
	GradZero GradStatus = "zero"
)

// GradSupportInfo documents `lam grad` support for one base Value Smalltalk `.lam` primitive.
type GradSupportInfo struct {
	Status GradStatus
	Note   string
}

// GradSupport records how `lam grad` differentiates each base `.lam` primitive (§4.1).
// Every primitive is accepted: `.lam` has no construct that reverse-mode AD rejects.
var GradSupport = map[string]GradSupportInfo{
	"+":                   {GradYes, ""},
	"-":                   {GradYes, ""},
	"*":                   {GradYes, ""},
	"/":                   {GradYes, "f32/f64 division; i32 / i32 carries no gradient"},
	"%":                   {GradZero, "integer result"},
	"negated":             {GradYes, "f32/f64 negation; i32 negated carries no gradient"},
	"sin":                 {GradYes, ""},
	"cos":                 {GradYes, ""},
	"exp":                 {GradYes, ""},
	"sqrt":                {GradYes, "gradient is defined as 0 where sqrt(x) is 0"},
	"f32":                 {GradYes, "shape-/tuple-recursive cast to f32; adjoint is f64 (or ZeroCot on i32)"},
	"f64":                 {GradYes, "shape-/tuple-recursive cast to f64; adjoint is f32 (or ZeroCot on i32)"},
	"=":                   {GradZero, "bool result"},
	"~=":                  {GradZero, "bool result"},
	"<":                   {GradZero, "bool result"},
	">":                   {GradZero, "bool result"},
	"<=":                  {GradZero, "bool result"},
	">=":                  {GradZero, "bool result"},
	"not":                 {GradZero, "bool result"},
	"&":                   {GradZero, "bool result"},
	"|":                   {GradZero, "bool result"},
	"select:else:":        {GradYes, "gradient flows strictly to the chosen arm; none to the condition"},
	"ifTrue:ifFalse:":     {GradYes, "condition is saved; backward runs only the taken arm's adjoint"},
	"value":               {GradYes, "0-arg block is inlined at compile time, then differentiated"},
	"value:":              {GradYes, "1-arg block is inlined at compile time, then differentiated"},
	"value:value:":        {GradYes, "2-arg block is inlined at compile time, then differentiated"},
	"iota":                {GradZero, "integer index array"},
	"length":              {GradZero, "integer result"},
	"at:":                 {GradYes, "adjoint is a one-hot array of matching length"},
	"rotate:":             {GradYes, "adjoint is rotate: (k negated)"},
	"sliceFrom:dropLast:": {GradYes, "adjoint zero-pads s leading and d trailing elements"},
	"shift3d:by:":         {GradYes, "adjoint is shift3d: dims by: delta negated"},
	"collect:":            {GradYes, "parallel per-element VJP"},
	"with:collect:":       {GradYes, "parallel per-pair VJP"},
	"inject:into:":        {GradYes, "parallel adjoint for additive and selection (max/min) folds; scan-replayed adjoint for general sequential folds"},
	"scan:into:":          {GradYes, "adjoint walks steps in reverse order via a second scan:into:"},
}

// GradSupportSummary is the short help text printed by `lam grad -h`.
const GradSupportSummary = `Every Value Smalltalk .lam primitive is differentiable (run 'lam primitives' for the per-primitive GRAD column):
  yes      + - * / negated   sin cos exp sqrt   f32 f64
           select:else: ifTrue:ifFalse:   value value: value:value:
           at: rotate: sliceFrom:dropLast: shift3d:by:
           collect: with:collect: inject:into: scan:into:
  zero     %   = ~= < > <= >=   not & |   iota length   (integer/bool results carry no gradient)

Targets (-word):
  kernel.<selector> (or bare <selector>)     exported kernel entrypoint (no -in needed)
  <ModuleOrAlias>.<selector>                 module-level ply (pass -in "Type1; Type2")
  <Receiver>.<selector>                      Type >> instance ply (pass -in "SelfType; ArgType..."; use mul:, add:, etc. for binary ops)

How inject:into: is differentiated:
  sum-like       arr inject: 0.0 into: [ :acc :x | acc + (x * x) ]           parallel adjoint, 0 states taped
  selection      arr inject: -1e30 into: [ :acc :x | (acc > x) select: acc else: x ]
                                                                             gradient routed to selected winner
  general fold   12 iota inject: b0 into: [ :b :i | b pegasusStep ]          states taped via scan:into: and replayed in reverse`
