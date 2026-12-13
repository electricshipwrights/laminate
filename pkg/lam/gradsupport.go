package lam

// GradStatus classifies how `lam grad` (reverse-mode AD) treats a base primitive.
type GradStatus string

const (
	// GradYes: differentiated; cotangents flow through the primitive.
	GradYes GradStatus = "yes"
	// GradZero: accepted, but its result is integer- or bool-valued, so it carries no gradient.
	GradZero GradStatus = "zero"
)

// GradSupportInfo documents `lam grad` support for one base primitive.
type GradSupportInfo struct {
	Status GradStatus
	Note   string
}

// GradSupport records how `lam grad` differentiates each base primitive. Every primitive is accepted:
// the language has no construct that reverse-mode AD rejects.
// It drives `lam primitives`, `lam grad -h`, and the support tables in README.md and docs/index.html,
// and TestGradSupportTableMatchesBehavior checks every entry against DifferentiateSeq.
var GradSupport = map[string]GradSupportInfo{
	"^":       {GradYes, "cotangents of the two copies are summed"},
	"_":       {GradYes, "dropped value receives a zero cotangent"},
	"~":       {GradYes, "self-adjoint"},
	`\`:       {GradYes, "quotation is inlined, then differentiated"},
	",":       {GradYes, "adjoint is ."},
	".":       {GradYes, "adjoint is ,"},
	"'":       {GradYes, "captured value is differentiated like any other input"},
	"i":       {GradYes, "quotation is inlined, then differentiated"},
	"+":       {GradYes, ""},
	"-":       {GradYes, ""},
	"*":       {GradYes, ""},
	"/":       {GradYes, "f32 division; i32 / i32 carries no gradient"},
	"%":       {GradZero, "integer result"},
	"sin":     {GradYes, ""},
	"cos":     {GradYes, ""},
	"exp":     {GradYes, ""},
	"sqrt":    {GradYes, "gradient is defined as 0 where sqrt(x) is 0"},
	"=":       {GradZero, "bool result"},
	"<":       {GradZero, "bool result"},
	">":       {GradZero, "bool result"},
	"not":     {GradZero, "bool result"},
	"and":     {GradZero, "bool result"},
	"or":      {GradZero, "bool result"},
	"select":  {GradYes, "gradient flows to the chosen arm only; none to the condition"},
	"branch":  {GradYes, "the condition is saved; backward runs the adjoint of the arm that was taken"},
	"map":     {GradYes, ""},
	"zip":     {GradYes, ""},
	"reduce":  {GradYes, "sums and max/min-style folds get a parallel adjoint; any other fold saves its states with scan and is replayed in reverse"},
	"scan":    {GradYes, "adjoint is a second scan over the steps in reverse order"},
	"rotate":  {GradYes, "adjoint is rotate by -k"},
	"shift3d": {GradYes, "adjoint is shift3d by -delta"},
	"slice":   {GradYes, "adjoint is zero-padding"},
	"at":      {GradYes, "adjoint is a one-hot array, so a gather (at inside map) costs N work per lookup"},
	"length":  {GradZero, "integer result"},
	"iota":    {GradZero, "integer result"},
}

// GradSupportSummary is the short text printed by `lam grad -h`.
const GradSupportSummary = `Every primitive is differentiable (run 'lam primitives' for the per-primitive GRAD column):
  yes      ^ _ ~ \ , . ' i   + - * /   sin cos exp sqrt   select branch
           map zip reduce scan   rotate shift3d slice at
  zero     % = < > not and or length iota   (integer/bool results carry no gradient)

How reduce is differentiated:
  sum-like     0.0 [ + ] reduce, 0.0 [ ^ * + ] reduce     parallel adjoint, nothing saved per step
  max/min-like -1e30 [ , ^ . > ~ . select ] reduce        gradient goes to the element that was selected
  anything else  1.0 [ * ] reduce, 0.0 [ ~ 0.9 * + ] reduce
               the accumulator after every step is saved (scan) and the steps are replayed in reverse;
               this is sequential and stores N accumulators

Loops are folds over an index array, e.g. twelve steps:  state 12 iota ~ [ _ step ] reduce

Cost notes:
  at       the adjoint is a one-hot array, so 'at' inside a map costs N work per lookup
  branch   the saved state has room for both arms, whichever one runs`
