package lam

// GradStatus classifies how reverse-mode AD treats a base primitive.
type GradStatus string

const (
	// GradYes: differentiated; cotangents flow through the primitive.
	GradYes GradStatus = "yes"
	// GradZero: accepted, but its result is integer- or bool-valued, so it carries no gradient.
	GradZero GradStatus = "zero"
)

// GradSupportInfo documents reverse-mode AD support for one base Scala-lite `.lam` primitive.
type GradSupportInfo struct {
	Status GradStatus
	Note   string
}

// GradSupport records how Laminate differentiates each base `.lam` primitive (`docs/language.md` §5.1).
// Every primitive is accepted: `.lam` has no construct that reverse-mode AD rejects.
var GradSupport = map[string]GradSupportInfo{
	"+":          {GradYes, ""},
	"-":          {GradYes, ""},
	"*":          {GradYes, ""},
	"/":          {GradYes, "F32/F64 division; I32 / I32 carries no gradient"},
	"%":          {GradZero, "integer result"},
	"unary_-":    {GradYes, "F32/F64 negation; I32 negation carries no gradient"},
	"sin":        {GradYes, ""},
	"cos":        {GradYes, ""},
	"exp":        {GradYes, ""},
	"ln":         {GradYes, "analytical dOut / x (domain-fault preserving)"},
	"atan2":      {GradYes, "scaled analytical ((x / r2) * dOut, (-y / r2) * dOut); (0, 0) at origin"},
	"sqrt":       {GradYes, "gradient is defined as 0 where sqrt(x) is 0"},
	"rsqrt":      {GradYes, "analytical -0.5 * dOut * r^3 where r = x.rsqrt"},
	"toF32":      {GradYes, "scalar & recursive composite cast to F32; adjoint is toF64 (or ZeroCot on I32)"},
	"toF64":      {GradYes, "scalar & recursive composite cast to F64; adjoint is toF32 (or ZeroCot on I32)"},
	"floorI32":   {GradZero, "integer result"},
	"toI32":      {GradZero, "integer result"},
	"selectPrec": {GradYes, "differentiates the arm selected at the specialized float precision"},
	"==":         {GradZero, "Bool result"},
	"!=":         {GradZero, "Bool result"},
	"<":          {GradZero, "Bool result"},
	">":          {GradZero, "Bool result"},
	"<=":         {GradZero, "Bool result"},
	">=":         {GradZero, "Bool result"},
	"!":          {GradZero, "Bool result"},
	"&&":         {GradZero, "Bool result"},
	"||":         {GradZero, "Bool result"},
	"select":     {GradYes, "unselected arm gated with structural 0_adj; none to condition"},
	"if":         {GradYes, "condition saved; backward runs only the taken arm's adjoint"},
	"Arr":        {GradYes, "cotangent projects elementwise"},
	"until":      {GradZero, "integer index range"},
	"apply":      {GradYes, "adjoint is a one-hot Arr of matching length"},
	"updated":    {GradYes, "dVal = dOut(idx), dArr = dOut.updated(idx, 0) for in-bounds idx"},
	"size":       {GradZero, "integer result"},
	"rotate":     {GradYes, "adjoint is rotate(-k)"},
	"slice":      {GradYes, "adjoint zero-pads leading and trailing elements"},
	"map":        {GradYes, "parallel per-element VJP"},
	"zip":        {GradYes, "parallel per-pair VJP"},
	"foldLeft":   {GradYes, "parallel adjoint for additive and selection (max/min) folds; scan-replayed adjoint for general sequential folds"},
	"scan":       {GradYes, "adjoint walks steps in reverse order via a second scan"},
	"solves":     {GradYes, "O(1)-register Implicit-Function-Theorem solve over 1 <= K <= 4 float unknowns"},
}

// GradSupportSummary is the short help text printed by `lam grad -h`.
const GradSupportSummary = `Usage: lam grad [-out <output.lay>] path/to/file.lay

Prints compiler-synthesized @grad companion blocks (@synthesized grad <fn> { ... })
for every @grad def and @grad kernel def in a Laminate .lay package.

Every .lam and .lay primitive is differentiable (run 'lam primitives' for the GRAD table):
  yes      + - * / unary_-   sin cos exp ln atan2 sqrt rsqrt   toF32 toF64 selectPrec
           select if   Arr apply updated rotate slice
           map zip foldLeft scan solves
  zero     %   floorI32 toI32   == != < > <= >=   ! && ||   until size   (integer/bool results carry no gradient)`
