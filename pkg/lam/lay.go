package lam

import (
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/electricshipwrights/laminate/pkg/ast"
)

// LayPrimitives documents the `.lay` runtime-buffer stage primitives for `lam primitives`.
var LayPrimitives = ast.DefaultScalaLayPrimitives

// LayDim represents a runtime or compile-time buffer length in `.lay` (`N`, `M`, `N*M`, `9`, or a host `i32` variable).
type LayDim struct {
	Concrete int      // > 0 when compile-time integer literal (e.g. `9 iota`)
	Atoms    []string // symbolic/numeric product factors (e.g. ["N"], ["M", "P"], ["2", "N"])
	HostVar  string   // non-empty when created via `n iota` on a computed runtime host `i32` variable
}

func makeLayDimFromSpec(d ast.DimSpec, subst map[string]LayDim, anonCounter *int) (LayDim, error) {
	if d.IsEmpty {
		idx := 0
		if anonCounter != nil {
			idx = *anonCounter
			*anonCounter++
		}
		return LayDim{Atoms: []string{fmt.Sprintf("_anon_%d", idx)}}, nil
	}
	var atoms []string
	allLit := true
	prod := 1
	for _, raw := range d.Atoms {
		for _, part := range strings.Split(raw, "*") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			if sub, ok := subst[part]; ok {
				if sub.HostVar != "" {
					if len(d.Atoms) == 1 {
						return sub, nil
					}
					return LayDim{}, fmt.Errorf("cannot form product dimension with computed host scalar %s", sub.HostVar)
				}
				if sub.Concrete > 0 && len(sub.Atoms) == 0 {
					if sub.Concrete > MaxArrayLen/prod {
						return LayDim{}, fmt.Errorf("dimension product overflows i32")
					}
					prod *= sub.Concrete
					atoms = append(atoms, strconv.Itoa(sub.Concrete))
					continue
				}
				for _, sa := range sub.Atoms {
					if n, err := strconv.Atoi(sa); err == nil {
						if n <= 0 || n > MaxArrayLen/prod {
							return LayDim{}, fmt.Errorf("invalid literal factor %d in dimension", n)
						}
						prod *= n
					} else {
						allLit = false
					}
					atoms = append(atoms, sa)
				}
				continue
			}
			if n, err := strconv.Atoi(part); err == nil {
				if n <= 0 || n > MaxArrayLen/prod {
					return LayDim{}, fmt.Errorf("array dimension must be positive and fit in i32, got %d", n)
				}
				prod *= n
				atoms = append(atoms, strconv.Itoa(n))
			} else {
				allLit = false
				atoms = append(atoms, part)
			}
		}
	}
	if allLit && len(atoms) > 0 {
		return LayDim{Concrete: prod, Atoms: []string{strconv.Itoa(prod)}}, nil
	}
	return LayDim{Atoms: atoms}, nil
}

// CanonicalKey returns a commutative-normalized key for dimension equality checks (`M*N == N*M`).
func (d LayDim) CanonicalKey() string {
	if d.HostVar != "" {
		return "host:" + d.HostVar
	}
	if d.Concrete > 0 {
		return strconv.Itoa(d.Concrete)
	}
	litProd := 1
	var syms []string
	for _, a := range d.Atoms {
		if n, err := strconv.Atoi(a); err == nil {
			litProd *= n
		} else {
			syms = append(syms, a)
		}
	}
	sort.Strings(syms)
	if litProd != 1 || len(syms) == 0 {
		syms = append([]string{strconv.Itoa(litProd)}, syms...)
	}
	return strings.Join(syms, "*")
}

func (d LayDim) Display() string {
	if d.HostVar != "" {
		return d.HostVar
	}
	if d.Concrete > 0 {
		return strconv.Itoa(d.Concrete)
	}
	if len(d.Atoms) == 0 {
		return "?"
	}
	return strings.Join(d.Atoms, "*")
}

func (d LayDim) Equal(o LayDim) bool {
	return d.CanonicalKey() == o.CanonicalKey()
}

// mulLayDims multiplies two symbolic/concrete LayDims when neither depends on an
// anonymous computed host variable, preserving exact symbolic product equality
// (e.g. `mat.rows * mat.cols` -> `NF*NF`) across separate host expressions.
func mulLayDims(a, b LayDim) (LayDim, bool) {
	if a.HostVar != "" || b.HostVar != "" {
		return LayDim{}, false
	}
	if a.Concrete > 0 && b.Concrete > 0 {
		if a.Concrete > MaxArrayLen/b.Concrete {
			return LayDim{}, false
		}
		prod := a.Concrete * b.Concrete
		return LayDim{Concrete: prod, Atoms: []string{strconv.Itoa(prod)}}, true
	}
	var atoms []string
	appendDim := func(d LayDim) {
		if len(d.Atoms) > 0 {
			atoms = append(atoms, d.Atoms...)
		} else if d.Concrete > 0 {
			atoms = append(atoms, strconv.Itoa(d.Concrete))
		}
	}
	appendDim(a)
	appendDim(b)
	if len(atoms) == 0 {
		return LayDim{}, false
	}
	return LayDim{Atoms: atoms}, true
}

// LayViewKind classifies zero-copy `.lay` buffer sources.
type LayViewKind int

const (
	LayViewPhysical  LayViewKind = iota // materialized input or intermediate DRAM buffer `BufID`
	LayViewIota                         // lazy `0 .. Dim-1` `i32` range (`0` DRAM bytes)
	LayViewShift3D                      // zero-copy 3D stencil view (`#periodic` or `#zero`)
	LayViewZip                          // zero-copy pair zip `{ Left. Right }` of equal-length views
	LayViewMap                          // zero-DRAM lazy elementwise map over `Base` view (`v.map { x => ... }`)
	LayViewGrid2DRow                    // zero-DRAM 2D outer-row pull `Base[idx / ColsDim]` (`tabulate2d`)
	LayViewGrid2DCol                    // zero-DRAM 2D inner-col pull `Base[idx % ColsDim]` (`tabulate2d`)
)

// LayBufView represents a runtime-sized `T[Dim]` buffer or zero-copy view in `.lay`.
type LayBufView struct {
	Kind         LayViewKind
	ElemShape    Shape
	Dim          LayDim
	Is2D         bool        // true for `Buf2D[ElemShape, RowsDim, ColsDim]` (`Dim == RowsDim * ColsDim`)
	RowsDim      LayDim      // `Buf2D` row dimension `M`
	ColsDim      LayDim      // `Buf2D` / `LayViewGrid2D*` column dimension `N`
	BufID        string      // LayViewPhysical
	IotaLenHost  string      // LayViewIota (`i32` length host var when `Dim` is symbolic `(buf length) iota`)
	Base         *LayBufView // LayViewShift3D / LayViewMap / LayViewGrid2D*
	DimsHostVar  string      // LayViewShift3D `{ i32. i32. i32 }`
	DeltaHostVar string      // LayViewShift3D `{ i32. i32. i32 }`
	HaloMode     string      // LayViewShift3D `"periodic"` or `"zero"`
	Left         *LayBufView // LayViewZip
	Right        *LayBufView // LayViewZip

	// LayViewMap:
	MapPar       string
	MapBody      ast.Body
	MapHostCaps  []string
	MapCapShapes []Shape
	MapBufCaps   []LayCapturedBuf
}

// LayValKind classifies compile-time values during `.lay` stage lowering.
type LayValKind int

const (
	LayValHost      LayValKind = iota // per-thread/host `.lam` value (`f32`, `f64`, `i32`, `bool`, `ZeroCot`, `.lam` shape/tuple/lit-array)
	LayValBuf                         // runtime-sized `T[Dim]` buffer or zero-copy view
	LayValPair                        // right-nested tuple `{ Left. Right }` (may hold buffers, host values, or containers)
	LayValContainer                   // parameterized `.lay` container shape (`AMRMesh[C, F]`, `VOFState[C]`)
	LayValSymbol                      // `#periodic` or `#zero`
	LayValQuot                        // compile-time lexical block `[ :x | ... ]`
)

// LayVal is a symbolic value in the `.lay` stage language.
type LayVal struct {
	Kind LayValKind

	// LayValHost:
	HostVar    string
	HostShape  Shape      // may carry `KindFloatLit` / `"poly"` before specialization
	ConstExpr  *ast.Expr  // preserved when created directly from a literal/const for `9 iota` etc.
	DimWitness *LayDim    // preserved on `buf length` so `(buf length) iota` inherits `buf`'s symbolic `LayDim`

	// LayValBuf:
	View       *LayBufView
	IsLazyView bool // true for Scala `.lay` `View[T, N]` (`0` DRAM), false for materialized `Buf` / `Buf2D`

	// LayValPair:
	Left       *LayVal
	Right      *LayVal
	TupleArity int

	// LayValContainer:
	ShapeName string
	TypeArgs  []LayDim
	SlotNames []string
	Fields    []LayVal

	// LayValSymbol:
	Sym string

	// LayValQuot:
	BlockPars []string
	BlockBody *ast.Body
	BlockEnv  *layEnv
}

type layEnv struct {
	vars    map[string]LayVal
	hasSelf bool
	self    LayVal
}

func (e *layEnv) clone() *layEnv {
	out := &layEnv{
		vars:    make(map[string]LayVal, len(e.vars)),
		hasSelf: e.hasSelf,
		self:    e.self,
	}
	for k, v := range e.vars {
		out.vars[k] = v
	}
	return out
}

// AsBufView converts a `LayValBuf` or a `LayValPair` of equal-length buffer views (`{ buf1. view2. ... }`)
// into a single zero-copy `*LayBufView` (`0` DRAM allocation).
func (v LayVal) AsBufView() (*LayBufView, error) {
	switch v.Kind {
	case LayValBuf:
		return v.View, nil
	case LayValPair:
		lv, errL := v.Left.AsBufView()
		if errL != nil {
			return nil, errL
		}
		rv, errR := v.Right.AsBufView()
		if errR != nil {
			return nil, errR
		}
		if !lv.Dim.Equal(rv.Dim) {
			return nil, fmt.Errorf("cannot zip buffers of mismatched dimensions %s and %s in '{ ... }'",
				lv.Dim.Display(), rv.Dim.Display())
		}
		elSh := PairShape(lv.ElemShape, rv.ElemShape)
		elSh.TupleArity = v.TupleArity
		return &LayBufView{
			Kind:      LayViewZip,
			ElemShape: elSh,
			Dim:       lv.Dim,
			Left:      lv,
			Right:     rv,
		}, nil
	}
	return nil, fmt.Errorf("not a runtime .lay Buffer")
}

func (v LayVal) IsBufferOrZip() bool {
	switch v.Kind {
	case LayValBuf:
		return true
	case LayValPair:
		return v.Left.IsBufferOrZip() && v.Right.IsBufferOrZip()
	}
	return false
}

func (v LayVal) ReceiverTypeName() string {
	switch v.Kind {
	case LayValHost:
		return v.HostShape.ReceiverTypeName()
	case LayValBuf:
		return "Buffer"
	case LayValPair:
		if v.IsBufferOrZip() {
			return "Buffer"
		}
		return "Tuple"
	case LayValContainer:
		return v.ShapeName
	default:
		return "Value"
	}
}

func (v LayVal) TypeString() string {
	switch v.Kind {
	case LayValHost:
		return v.HostShape.String()
	case LayValBuf:
		return fmt.Sprintf("%s[%s]", v.View.ElemShape.String(), v.View.Dim.Display())
	case LayValPair:
		return fmt.Sprintf("{ %s. %s }", v.Left.TypeString(), v.Right.TypeString())
	case LayValContainer:
		args := make([]string, len(v.TypeArgs))
		for i, a := range v.TypeArgs {
			args[i] = a.Display()
		}
		return fmt.Sprintf("%s[%s]", v.ShapeName, strings.Join(args, ", "))
	case LayValSymbol:
		return "#" + v.Sym
	case LayValQuot:
		return "Block"
	}
	return "?"
}

// LayCapturedBuf describes an outer physical `.lay` buffer lexically captured for read-only `at:`/`length` inside a `.lam` ply.
type LayCapturedBuf struct {
	VarName   string
	BufID     string
	ElemShape Shape
	Dim       LayDim
}

// LayStmtKind classifies flat `.lay` stage statements.
type LayStmtKind int

const (
	LayStmtHost     LayStmtKind = iota // 0-dispatch host scalar/value `.lam` evaluation
	LayStmtMatView                     // materializes a pure view (`shift3d:` / `iota` / zip / view.map) into a physical buffer
	LayStmtCollect                     // 1D fused `collect:` / `buf.map` / `tabulate2d` dispatch
	LayStmtUnzip                       // 1D single-dispatch SoA tuple split `v.unzipToBuf` writing k (`2..8`) separate buffers
	LayStmtInject                      // 2-pass associative `inject:into:` / `fold` / `sum` GPU tree reduction -> host value
	LayStmtReduce2D                    // 2-pass tiled 2D `reduce2dWith:init:into:` / `reduce2d` GPU reduction -> `Acc[M]` buffer
	LayStmtIf               // host-dispatched `ifTrue:ifFalse:` / `if (...) ... else ...` conditional
	LayStmtCustomGrad       // AD-only call to a stage `@grad def` backed by a hand-written `grad f { ... }` block
	LayStmtLuSolve          // deterministic partial-pivoted dense `Solver.luSolve(aMat, rhs)` (`F64[N,N]`, `F64[N]` -> `F64[N]`)
	LayStmtLuFactor         // internal `@grad` cached-LU factorization `Solver.luFactor(aMat)` -> `(lu: F64[N,N], piv: I32[N])`
	LayStmtLuSolveFactored  // internal `@grad` O(N^2) solve `Solver.luSolveFactored(lu, piv, rhs, transpose)` -> `F64[N]`
	LayStmtKrylov           // matrix-free `Solver.pcg` (`!KrylovIsBiCGSTAB`) / `Solver.bicgstab` (`KrylovIsBiCGSTAB`)
	LayStmtConverge         // implicit fixed-point loop `Solver.converge(x0, tol, maxIters) { x => (xNext, relRes) }`
	LayStmtScatterAdd       // deterministic `dest.scatterAdd(src) { x => (idx, delta) | Arr[(I32, C), K] }`
	LayStmtEvolve           // checkpointed time loop `Solver.evolve(state0, steps, checkpoints) { s => sNext }`
	LayStmtEvolveBwd        // offline Revolve reverse sweep `Solver.evolveBwd(anchors, dOut, steps, checkpoints)(stepFwd, stepBwd)`
)

// LayConvergeSlot binds one flattened state leaf (host value or physical buffer) across `Solver.converge` iterations.
type LayConvergeSlot struct {
	IsBuf     bool
	ElemShape Shape  // IsBuf == true
	Dim       LayDim // IsBuf == true
	Is2D      bool   // IsBuf == true
	RowsDim   LayDim // IsBuf == true
	ColsDim   LayDim // IsBuf == true
	HostShape Shape  // IsBuf == false
	InitID    string // x0 leaf ID
	InID      string // loop-parameter x leaf ID
	NextID    string // step-output xNext leaf ID
	OutID     string // converged x* leaf ID
}

// LayBranchSlot binds one leaf output (either a host variable or a physical buffer) across `LayStmtIf` arms.
type LayBranchSlot struct {
	IsBuf     bool
	ElemShape Shape  // IsBuf == true
	Dim       LayDim // IsBuf == true
	HostShape Shape  // IsBuf == false
	ThenID    string // physical BufID or HostVar in Then arm
	ElseID    string // physical BufID or HostVar in Else arm
	OutID     string // merged physical BufID or HostVar
}

// LayStmt is one lowered instruction in a `.lay` stage plan.
type LayStmt struct {
	Kind LayStmtKind

	// LayStmtHost:
	HostExpr        ast.Expr
	HostInVars      []string
	HostInShapes    []Shape
	HostBufCaps     []LayCapturedBuf
	OutHostVar      string
	OutHostShape    Shape

	// LayStmtMatView:
	SrcView      *LayBufView
	OutBufID     string
	OutElemShape Shape
	OutDim       LayDim

	// LayStmtUnzip (`v.unzipToBuf`):
	UnzipBufIDs     []string
	UnzipElemShapes []Shape

	// LayStmtCollect (`collect:` / `with:collect:`):
	Views         []*LayBufView
	BlockPars     []string
	PlyBody       ast.Body
	HostCaps      []string
	HostCapShapes []Shape
	BufCaps       []LayCapturedBuf

	// LayStmtInject (`inject:into:`):
	FoldPlan    *LayFoldPlan
	InitHostVar string
	AccShape    Shape

	// LayStmtReduce2D (`reduce2dWith:init:into:`):
	OuterView *LayBufView
	InnerView *LayBufView

	// LayStmtIf (`ifTrue:ifFalse:`):
	CondHostVar string
	ThenStmts   []LayStmt
	ElseStmts   []LayStmt
	BranchSlots []LayBranchSlot

	// LayStmtCustomGrad (populated only during `LowerLayKernelForAD`):
	CustomGradSpec *ast.ScalaGradSpec
	CustomDimArgs  []LayDim
	CustomArgVals  []LayVal
	CustomOutVal   LayVal
	CustomTapeID   string

	// LayStmtLuSolve / LayStmtLuFactor / LayStmtLuSolveFactored:
	LuMatBufID    string // physical `Buf2D[F64, N, N]` (`aMat` or `lu`)
	LuPivBufID    string // physical `Buf[I32, N]` (`piv` input for `LayStmtLuSolveFactored`)
	LuRhsBufID    string // physical `Buf[F64, N]` (`rhs` input for `LayStmtLuSolve` / `LayStmtLuSolveFactored`)
	LuOutPivBufID string // physical `Buf[I32, N]` (`piv` output for `LayStmtLuFactor`)
	LuTranspose   bool   // `true` for $A^T \lambda = \bar{x}$ in `LayStmtLuSolveFactored`
	LuDim         LayDim // square system dimension `N`

	// LayStmtKrylov (`Solver.pcg` / `Solver.bicgstab`):
	KrylovIsBiCGSTAB      bool
	KrylovRhsBufID        string
	KrylovX0BufID         string
	KrylovTolHostVar      string
	KrylovMaxItersHostVar string
	KrylovElemShape       Shape
	KrylovDim             LayDim
	KrylovOpInBufID       string
	KrylovOpStmts         []LayStmt
	KrylovOpOutBufID      string
	KrylovPreInBufID      string
	KrylovPreStmts        []LayStmt
	KrylovPreOutBufID     string

	// LayStmtConverge (`Solver.converge` / `Solver.solves` when `ConvIsSolves`):
	ConvIsSolves        bool
	ConvTolHostVar      string
	ConvMaxItersHostVar string
	ConvResHostVar      string
	ConvStepStmts       []LayStmt
	ConvNormStmts       []LayStmt
	ConvSlots           []LayConvergeSlot
	ConvInitVal         LayVal
	ConvInVal           LayVal
	ConvNextVal         LayVal
	ConvOutVal          LayVal

	// LayStmtScatterAdd (`dest.scatterAdd(src) { x => (idx, delta) | Arr[(I32, C), K] }`):
	ScatterDestBufID string // physical `Buf[C, N]` destination base buffer
	ScatterK         int    // number of `(idx, delta)` pairs emitted per source element (`1` for pair, `K` for `Arr`)
	ScatterIsArr     bool   // true when closure returns `Arr[(I32, C), K]`, false for `(I32, C)`
	ScatterPairShape Shape  // concrete closure return shape: `Pair(I32, C)` or `Array(Pair(I32, C), K)`

	// LayStmtEvolve (`Solver.evolve(state0, steps, checkpoints) { s => sNext }`):
	EvolveStepsHostVar string            // `steps: I32` host variable
	EvolveCheckpoints  int               // compile-time positive integer literal `checkpoints >= 1`
	EvolveStepStmts    []LayStmt         // nested step closure statements
	EvolveSlots        []LayConvergeSlot // flattened state leaves (host values and physical buffers)
	EvolveAnchorBufIDs []string          // optional (`len == len(EvolveSlots)` in `@grad` fwd): `C`-snapshot anchor buffers
	EvolveInitVal      LayVal            // initial `state0` LayVal
	EvolveInVal        LayVal            // step-parameter `s` LayVal
	EvolveNextVal      LayVal            // step-output `sNext` LayVal
	EvolveOutVal       LayVal            // final result LayVal

	// LayStmtEvolveBwd (offline Revolve reverse sweep):
	EvolveBwdCotSlots   []LayConvergeSlot // state cotangent `dS` slots (`InitID=dOut`, `InID=dSNext`, `NextID=dS`, `OutID=dS0`)
	EvolveBwdOuterSlots []LayConvergeSlot // accumulated outer-param cotangent slots (`NextID=stepDOuter`, `OutID=dOuterTotal`)
	EvolveBwdStepStmts  []LayStmt         // single-step VJP statements `(s, dSNext) -> (dS, dOuter)`

	// HostConds (populated only for `@grad` synthesis) maps each comparison in `PlyBody` that depends only on host
	// values, by `hostCondKey`, to the host `Bool` variable holding the same comparison.
	HostConds map[string]string

	// Source span & inlined helper provenance for static performance diagnostics (`perf_lint.go`):
	SpanFile  string
	SpanLine  int
	SpanCol   int
	ViaMethod string
	IsABICopy bool
}

// LayClosureRecord captures a `.lay` per-thread closure (`map`, `tabulate2d`, `fold`, `reduce2d`, `scatterAdd`)
// prior to identifier rewriting or partial evaluation for static performance linting.
type LayClosureRecord struct {
	Views     []*LayBufView
	BlockPars []string
	RawBody   ast.Body
	BlockEnv  *layEnv
	SpanFile  string
	SpanLine  int
	SpanCol   int
	ViaMethod string
}

// LayLeafABI describes one flattened runtime ABI argument or return slot of a `.lay` `kernel`.
type LayLeafABI struct {
	Name      string // C/Metal identifier (e.g. `in_weights`, `in_amrMesh_cells`, `out_0`)
	Label     string // diagnostic path (e.g. `weights`, `amrMesh.cells`)
	IsBuf     bool
	ElemShape Shape  // IsBuf == true (`ZeroCot` leaves are omitted from ABI!)
	Dim       LayDim // IsBuf == true
	HostShape Shape  // IsBuf == false
}

// LayBufMeta records typing and dimension metadata for every physical buffer `BufID` in a `LayKernelPlan`.
type LayBufMeta struct {
	BufID     string
	ElemShape Shape
	Dim       LayDim
	Is2D      bool
	RowsDim   LayDim
	ColsDim   LayDim
	IsInput   bool
	IsOutput  bool
}

// LayKernelPlan is a fully typechecked, associativity-verified, lowered `.lay` `kernel`.
type LayKernelPlan struct {
	Corpus          *ast.Corpus
	Kernel          ast.KernelDecl
	DimParams       []string          // ordered runtime `int32_t` dimension symbols (`N`, `M`, `_anon_0`, ...)
	DimHostVars     map[string]string // symbolic dim `dp` -> host `i32` variable `h_k` initialized from `dim_<dp>`
	Inputs          []LayLeafABI
	AllInputLeafIDs []string // collision-free `in_*` IDs in exact leaf traversal order (including `ZeroCot` leaves)
	Outputs         []LayLeafABI
	Bufs            map[string]LayBufMeta
	BufOrder        []string
	HostShapes      map[string]Shape
	Stmts           []LayStmt
	Closures        []LayClosureRecord
	Result          LayVal
}

type layLowerer struct {
	corpus          *ast.Corpus
	shapeMap        map[string]ast.ShapeDecl
	constMap        map[string]ast.ConstDecl
	modMethods      map[string]ast.MethodDecl
	customGradSpecs map[string]ast.ScalaGradSpec
	forAD           bool
	usedABINames    map[string]bool
	dimHostVars     map[string]string
	allInputLeafIDs []string
	nextHostID      int
	nextBufID       int
	viewFuseSeq     int
	bufs            map[string]LayBufMeta
	bufOrder        []string
	hostShapes      map[string]Shape
	stmts           []LayStmt
	closures        []LayClosureRecord
	curFile         string
	curLine         int
	curCol          int
	methodStack     []string
}

func newLayLowerer(c *ast.Corpus) *layLowerer {
	cg := map[string]ast.ScalaGradSpec{}
	if c != nil {
		for _, sp := range c.ScalaGradSpecs {
			if (sp.IsCustom || (sp.IsRemat && sp.Synthesized)) && !sp.IsKernel {
				cg[sp.Module+"."+sp.MonoPrimalSel] = sp
			}
		}
	}
	return &layLowerer{
		corpus:          c,
		shapeMap:        c.ShapeMap(),
		constMap:        c.ConstMap(),
		modMethods:      c.ModuleMethodMap(),
		customGradSpecs: cg,
		usedABINames:    map[string]bool{},
		dimHostVars:     map[string]string{},
		bufs:            map[string]LayBufMeta{},
		hostShapes:      map[string]Shape{},
	}
}

func allocUniqueLayInputName(used map[string]bool, cPrefix string) string {
	base := "in_" + sanitizeABIIdent(cPrefix)
	cand := base
	for k := 2; used[cand]; k++ {
		cand = fmt.Sprintf("%s_%d", base, k)
	}
	used[cand] = true
	return cand
}

func (l *layLowerer) dialect() ast.SyntaxDialect {
	return corpusDialect(l.corpus)
}

func (l *layLowerer) isScalaLayPackage() bool {
	return l.dialect() == ast.DialectScala && l.corpus != nil && l.corpus.Package != ""
}

func (l *layLowerer) isBufferVal(v LayVal) bool {
	if l.dialect() == ast.DialectScala {
		return v.Kind == LayValBuf
	}
	return v.IsBufferOrZip()
}

func hasAnyBufferOrContainer(v LayVal) bool {
	switch v.Kind {
	case LayValBuf, LayValContainer, LayValQuot, LayValSymbol:
		return true
	case LayValPair:
		return hasAnyBufferOrContainer(*v.Left) || hasAnyBufferOrContainer(*v.Right)
	}
	return false
}

func (l *layLowerer) emitLayDimHostVal(d LayDim) LayVal {
	dc := d
	if d.Concrete > 0 {
		v := l.emitHostExpr(astInt(d.Concrete), nil, nil, nil, ScalarShape(KindInt))
		v.DimWitness = &dc
		return v
	}
	if d.HostVar != "" {
		return LayVal{Kind: LayValHost, HostVar: d.HostVar, HostShape: ScalarShape(KindInt), DimWitness: &dc}
	}
	if len(d.Atoms) == 1 {
		if hv, ok := l.dimHostVars[d.Atoms[0]]; ok {
			return LayVal{Kind: LayValHost, HostVar: hv, HostShape: ScalarShape(KindInt), DimWitness: &dc}
		}
		if n, err := strconv.Atoi(d.Atoms[0]); err == nil {
			v := l.emitHostExpr(astInt(n), nil, nil, nil, ScalarShape(KindInt))
			v.DimWitness = &dc
			return v
		}
	}
	var inVars []string
	var inShapes []Shape
	seenIn := map[string]bool{}
	var accExpr ast.Expr
	hasAcc := false
	for _, a := range d.Atoms {
		var factor ast.Expr
		if n, err := strconv.Atoi(a); err == nil {
			factor = astInt(n)
		} else if hv, ok := l.dimHostVars[a]; ok {
			factor = astIdent(hv)
			if !seenIn[hv] {
				seenIn[hv] = true
				inVars = append(inVars, hv)
				inShapes = append(inShapes, ScalarShape(KindInt))
			}
		} else {
			factor = astInt(1)
		}
		if !hasAcc {
			accExpr = factor
			hasAcc = true
		} else {
			accExpr = l.prim(ast.OpMul, accExpr, factor)
		}
	}
	if !hasAcc {
		accExpr = astInt(1)
	}
	v := l.emitHostExpr(accExpr, inVars, inShapes, nil, ScalarShape(KindInt))
	v.DimWitness = &dc
	return v
}

func (l *layLowerer) prim(op ast.PrimOp, recv ast.Expr, args ...ast.Expr) ast.Expr {
	return astPrimD(l.dialect(), op, recv, args...)
}

func (l *layLowerer) freshHostVar(sh Shape) string {
	l.nextHostID++
	id := fmt.Sprintf("h_%d", l.nextHostID)
	l.hostShapes[id] = sh
	return id
}

func (l *layLowerer) freshBuf(elem Shape, dim LayDim, isIn, isOut bool) string {
	elem = DefaultConcreteShape(elem)
	l.nextBufID++
	id := fmt.Sprintf("buf_%d", l.nextBufID)
	l.bufs[id] = LayBufMeta{
		BufID:     id,
		ElemShape: elem,
		Dim:       dim,
		IsInput:   isIn,
		IsOutput:  isOut,
	}
	l.bufOrder = append(l.bufOrder, id)
	return id
}

func (l *layLowerer) currentViaMethod() string {
	if len(l.methodStack) == 0 {
		return ""
	}
	return l.methodStack[len(l.methodStack)-1]
}

func (l *layLowerer) appendStmt(st LayStmt) {
	if st.SpanLine == 0 && l.curLine > 0 {
		st.SpanFile = l.curFile
		st.SpanLine = l.curLine
		st.SpanCol = l.curCol
	}
	if st.ViaMethod == "" {
		st.ViaMethod = l.currentViaMethod()
	}
	l.stmts = append(l.stmts, st)
}

func (l *layLowerer) recordClosure(views []*LayBufView, q LayVal) {
	if q.Kind != LayValQuot || q.BlockBody == nil {
		return
	}
	l.closures = append(l.closures, LayClosureRecord{
		Views:     append([]*LayBufView(nil), views...),
		BlockPars: append([]string(nil), q.BlockPars...),
		RawBody:   q.BlockBody.Clone(),
		BlockEnv:  q.BlockEnv,
		SpanFile:  l.curFile,
		SpanLine:  l.curLine,
		SpanCol:   l.curCol,
		ViaMethod: l.currentViaMethod(),
	})
}

func (l *layLowerer) evalInlinedMethodBody(md ast.MethodDecl, callee *layEnv) (LayVal, error) {
	label := md.Selector
	if md.IsInstance && md.Receiver != "" {
		label = md.Receiver + "." + md.Selector
	}
	l.methodStack = append(l.methodStack, label)
	defer func() {
		l.methodStack = l.methodStack[:len(l.methodStack)-1]
	}()
	return l.evalBody(md.Body, callee)
}

func (l *layLowerer) emitHostExpr(expr ast.Expr, inVars []string, inShapes []Shape, bufCaps []LayCapturedBuf, outShape Shape) LayVal {
	hv := l.freshHostVar(outShape)
	l.appendStmt(LayStmt{
		Kind:         LayStmtHost,
		HostExpr:     expr,
		HostInVars:   inVars,
		HostInShapes: inShapes,
		HostBufCaps:  bufCaps,
		OutHostVar:   hv,
		OutHostShape: outShape,
	})
	return LayVal{Kind: LayValHost, HostVar: hv, HostShape: outShape}
}

func (l *layLowerer) coerceHostToConcrete(v LayVal, want Shape) (LayVal, error) {
	if v.Kind != LayValHost {
		return LayVal{}, fmt.Errorf("expected host value %s, got %s", want.String(), v.TypeString())
	}
	u, ok := UnifyShapes(v.HostShape, want)
	if !ok || !u.Equal(want) {
		return LayVal{}, fmt.Errorf("type mismatch: expected %s, got %s", want.String(), v.HostShape.String())
	}
	if v.HostShape.Equal(want) {
		return v, nil
	}
	// Polymorphic `KindFloatLit` or `"poly"` shape specializing to `f64` or `f32`:
	toF64 := shapeHasF64Leaf(want)
	if want.Kind == KindZeroCot {
		return l.emitHostExpr(astZeroCot(), nil, nil, nil, want), nil
	}
	inConcrete := DefaultConcreteShape(v.HostShape)
	if v.ConstExpr != nil {
		ce := *v.ConstExpr
		if toF64 && (want.Kind == KindFloat64 || want.Kind == KindShape || want.Kind == KindPair || want.Kind == KindArray) {
			ce = l.prim(ast.OpToF64, ce)
		}
		out := l.emitHostExpr(ce, nil, nil, nil, want)
		return out, nil
	}
	expr := astIdent(v.HostVar)
	if toF64 {
		expr = l.prim(ast.OpToF64, expr)
	}
	return l.emitHostExpr(expr, []string{v.HostVar}, []Shape{inConcrete}, nil, want), nil
}

func shapeHasF64Leaf(s Shape) bool {
	switch s.Kind {
	case KindFloat64:
		return true
	case KindPair:
		return shapeHasF64Leaf(*s.Left) || shapeHasF64Leaf(*s.Right)
	case KindShape:
		for _, sl := range s.SlotShapes {
			if shapeHasF64Leaf(sl) {
				return true
			}
		}
	case KindArray:
		return s.Elem != nil && shapeHasF64Leaf(*s.Elem)
	}
	return false
}

func firstPhysicalLeafOfView(v *LayBufView) *LayBufView {
	if v == nil {
		return nil
	}
	switch v.Kind {
	case LayViewPhysical:
		return v
	case LayViewShift3D, LayViewMap:
		return firstPhysicalLeafOfView(v.Base)
	case LayViewZip:
		if l := firstPhysicalLeafOfView(v.Left); l != nil {
			return l
		}
		return firstPhysicalLeafOfView(v.Right)
	}
	return nil
}

func (l *layLowerer) materializeViewToPhysical(view *LayBufView) string {
	if view.Kind == LayViewPhysical {
		return view.BufID
	}
	outID := l.freshBuf(view.ElemShape, view.Dim, false, false)
	l.appendStmt(LayStmt{
		Kind:         LayStmtMatView,
		SrcView:      view,
		OutBufID:     outID,
		OutElemShape: view.ElemShape,
		OutDim:       view.Dim,
	})
	return outID
}

// LowerLayKernel validates, typechecks, and lowers a `.lay` `KernelDecl` into a `LayKernelPlan`
// with symbolic runtime `int32_t` dimension arguments (`C2`) and verified associative reductions.
func LowerLayKernel(c *ast.Corpus, kd ast.KernelDecl) (*LayKernelPlan, error) {
	if err := c.ValidateAndSortDAG(); err != nil {
		return nil, err
	}
	l := newLayLowerer(c)
	inferredDims, _ := collectKernelDimKeys(kd)
	var dimParams []string
	seenDP := map[string]bool{}
	for _, dp := range kd.DimParams {
		if !seenDP[dp] {
			seenDP[dp] = true
			dimParams = append(dimParams, dp)
		}
	}
	for _, dp := range inferredDims {
		if !seenDP[dp] {
			seenDP[dp] = true
			dimParams = append(dimParams, dp)
		}
	}

	env := &layEnv{vars: make(map[string]LayVal, len(kd.Params)+len(dimParams))}
	for _, dp := range dimParams {
		hv := l.freshHostVar(ScalarShape(KindInt))
		l.dimHostVars[dp] = hv
		d := LayDim{Atoms: []string{dp}}
		env.vars["_dim_"+dp] = LayVal{
			Kind:       LayValHost,
			HostVar:    hv,
			HostShape:  ScalarShape(KindInt),
			DimWitness: &d,
		}
	}

	var inputs []LayLeafABI
	anonIn := 0
	for _, p := range kd.Params {
		pv, err := l.bindParamType(p.Type, p.Name, p.Name, nil, &anonIn, &inputs)
		if err != nil {
			return nil, fmt.Errorf("kernel %s parameter %q: %w", kd.Selector, p.Name, err)
		}
		env.vars[p.Name] = pv
	}

	res, fast, err := l.tryPureHostFastPath(kd, env)
	if err != nil {
		return nil, fmt.Errorf("in kernel %s: %w", kd.Selector, err)
	}
	if !fast {
		if res, err = l.evalBody(kd.Body, env); err != nil {
			return nil, fmt.Errorf("in kernel %s: %w", kd.Selector, err)
		}
	}
	if res.Kind == LayValQuot || res.Kind == LayValSymbol {
		return nil, fmt.Errorf("kernel %s cannot return %s", kd.Selector, res.TypeString())
	}

	var outputs []LayLeafABI
	outIdx := 0
	resCoerced, err := l.verifyAndMaterializeReturn(kd.ReturnType, res, nil, "out", &outIdx, &outputs)
	if err != nil {
		return nil, fmt.Errorf("kernel %s return type (%s): %w", kd.Selector, ast.FormatTypeExpr(kd.ReturnType), err)
	}
	if !fast {
		l.stmts = l.hoistInvariantStmts(l.stmts)
	}

	return &LayKernelPlan{
		Corpus:          c,
		Kernel:          kd,
		DimParams:       dimParams,
		DimHostVars:     l.dimHostVars,
		Inputs:          inputs,
		AllInputLeafIDs: l.allInputLeafIDs,
		Outputs:         outputs,
		Bufs:            l.bufs,
		BufOrder:        l.bufOrder,
		HostShapes:      l.hostShapes,
		Stmts:           l.stmts,
		Closures:        l.closures,
		Result:          resCoerced,
	}, nil
}

// maxPureHostFastPathNodes bounds how large a whole-kernel partially evaluated body may grow before `LowerLayKernel`
// falls back to statement-by-statement lowering (which keeps each compiled host statement within its SSA budget).
const maxPureHostFastPathNodes = 20000

func astBodyNodeCount(b ast.Body, limit int) int {
	n := 0
	var walkExpr func(e ast.Expr)
	var walkBody func(b ast.Body)
	walkExpr = func(e ast.Expr) {
		n++
		if n > limit {
			return
		}
		for _, el := range e.Tuple {
			walkExpr(el)
		}
		if e.BlockBody != nil {
			walkBody(*e.BlockBody)
		}
		if e.Receiver != nil {
			walkExpr(*e.Receiver)
		}
		for _, a := range e.Args {
			walkExpr(a)
		}
	}
	walkBody = func(b ast.Body) {
		for _, a := range b.Assigns {
			walkExpr(a.Value)
		}
		walkExpr(b.Result)
	}
	walkBody(b)
	return n
}

// tryPureHostFastPath lowers a kernel with only host inputs, no symbolic dimensions, and no stage ops as one host
// statement, so constants fold and dead faults drop across the whole body. It reports ok=false when partial evaluation
// fails or the residual is too large, and the caller then lowers statement by statement with per-leaf faults.
// The only error it returns is a constant fault that no runtime condition can discard.
func (l *layLowerer) tryPureHostFastPath(kd ast.KernelDecl, env *layEnv) (LayVal, bool, error) {
	if len(l.dimHostVars) > 0 || bodyContainsLayStageOp(l.corpus, kd.Body) {
		return LayVal{}, false, nil
	}
	inVars := make([]string, len(kd.Params))
	inShapes := make([]Shape, len(kd.Params))
	paramSubst := make(map[string]ast.Expr, len(kd.Params))
	for i, p := range kd.Params {
		pv := env.vars[p.Name]
		if pv.Kind != LayValHost {
			return LayVal{}, false, nil
		}
		paramSubst[p.Name] = astIdent(pv.HostVar)
		inVars[i] = pv.HostVar
		inShapes[i] = DefaultConcreteShape(pv.HostShape)
	}
	if hasBuf, err := l.typeExprHasRuntimeBuffer(kd.ReturnType, nil); err != nil || hasBuf {
		return LayVal{}, false, nil
	}
	if isCont, _ := l.isContainerTypeExpr(kd.ReturnType); isCont {
		return LayVal{}, false, nil
	}
	anonRet := 0
	retSh, err := ResolveTypeExpr(l.corpus, kd.ReturnType, nil, &anonRet, false)
	if err != nil {
		return LayVal{}, false, nil
	}
	retConcrete := DefaultConcreteShape(retSh)
	opts := PEOptions{
		HoistInlineConstArrays:   false,
		ReturnShape:              &retConcrete,
		ForbidRuntimeBufferLoops: true,
	}
	body := substIdentsInBody(kd.Body, paramSubst, nil)
	peRes, err := PartialEvalBody(l.corpus, body.Clone(), false, Shape{}, inVars, inShapes, opts)
	var ctf *CompileTimeFaultError
	if errors.As(err, &ctf) {
		// Retry to tell an unconditional fault (a compile error) from one that a runtime `select` may discard.
		opts.KeepDynamicSelectFaults = true
		if _, err2 := PartialEvalBody(l.corpus, body, false, Shape{}, inVars, inShapes, opts); errors.As(err2, &ctf) {
			return LayVal{}, false, err2
		}
	}
	if err != nil {
		return LayVal{}, false, nil
	}
	if astBodyNodeCount(peRes.Body, maxPureHostFastPathNodes) > maxPureHostFastPathNodes {
		return LayVal{}, false, nil
	}
	hostExpr := peRes.Body.Result
	if len(peRes.Body.Assigns) > 0 {
		hostExpr = l.prim(ast.OpApplyQuot, astBlock(nil, peRes.Body))
	}
	outSh := DefaultConcreteShape(peRes.OutShape)
	outSh.TupleArity = retConcrete.TupleArity
	return l.emitHostExpr(hostExpr, inVars, inShapes, nil, outSh), true, nil
}

func bodyContainsLayStageOp(c *ast.Corpus, b ast.Body) bool {
	var modMethods map[string]ast.MethodDecl
	if c != nil {
		modMethods = c.ModuleMethodMap()
	}
	visited := map[string]bool{}
	var walkBody func(body ast.Body) bool
	var walkExpr func(e ast.Expr) bool
	walkExpr = func(e ast.Expr) bool {
		switch e.Kind {
		case ast.ExprTuple:
			for _, el := range e.Tuple {
				if walkExpr(el) {
					return true
				}
			}
		case ast.ExprBlock:
			if e.BlockBody != nil && walkBody(*e.BlockBody) {
				return true
			}
		case ast.ExprSend:
			if e.EffectiveOp().IsLayOnly() {
				return true
			}
			if e.SendKind == ast.SendModuleMethod && modMethods != nil {
				mk := e.TargetModule + "." + e.Selector
				if md, ok := modMethods[mk]; ok {
					if md.IsLay {
						return true
					}
					if !visited[mk] {
						visited[mk] = true
						if walkBody(md.Body) {
							return true
						}
					}
				}
			}
			if e.Receiver != nil && walkExpr(*e.Receiver) {
				return true
			}
			for _, a := range e.Args {
				if walkExpr(a) {
					return true
				}
			}
		}
		return false
	}
	walkBody = func(body ast.Body) bool {
		for _, a := range body.Assigns {
			if walkExpr(a.Value) {
				return true
			}
		}
		return walkExpr(body.Result)
	}
	return walkBody(b)
}

func shapeDeclHasLayBufSlot(sd ast.ShapeDecl) bool {
	var checkTy func(t ast.TypeExpr) bool
	checkTy = func(t ast.TypeExpr) bool {
		switch t.Kind {
		case ast.TypeArray:
			if t.IsLayBuf || t.Dim.IsEmpty {
				return true
			}
			for _, a := range t.Dim.Atoms {
				if _, err := strconv.Atoi(a); err != nil && a != "" {
					return true
				}
			}
			return false
		case ast.TypeTuple:
			for _, el := range t.Tuple {
				if checkTy(el) {
					return true
				}
			}
		case ast.TypeNamed:
			// Only container shapes take dimension arguments (`Lt[3]`, `Lt[N]`); value
			// shapes carry precision in Prec / ValTypeArgs. A slot holding one makes
			// this shape a container too, e.g. a synthesized Grad for `st: Lt[3]` (#18).
			return len(t.TypeArgs) > 0
		}
		return false
	}
	for _, sl := range sd.Slots {
		if checkTy(sl.Type) {
			return true
		}
	}
	return false
}

func shapeDeclIsLayContainer(sd ast.ShapeDecl) bool {
	return len(sd.DimParams) > 0 || (sd.IsLay && shapeDeclHasLayBufSlot(sd))
}

func (l *layLowerer) isContainerTypeExpr(t ast.TypeExpr) (bool, ast.ShapeDecl) {
	switch t.Kind {
	case ast.TypeNamed:
		if sd, ok := l.shapeMap[t.Name]; ok && shapeDeclIsLayContainer(sd) {
			return true, sd
		}
	case ast.TypeArray:
		if t.Elem != nil && t.Elem.Kind == ast.TypeNamed && len(t.Elem.TypeArgs) == 0 {
			if sd, ok := l.shapeMap[t.Elem.Name]; ok && len(sd.DimParams) == 1 {
				return true, sd
			}
		}
	}
	return false, ast.ShapeDecl{}
}

func (l *layLowerer) typeExprHasRuntimeBuffer(t ast.TypeExpr, subst map[string]LayDim) (bool, error) {
	if isCont, sd := l.isContainerTypeExpr(t); isCont {
		_ = sd
		return true, nil
	}
	switch t.Kind {
	case ast.TypeBuiltin:
		return false, nil
	case ast.TypeNamed:
		// Non-parameterized `.lam` value shape:
		return false, nil
	case ast.TypeTuple:
		for _, el := range t.Tuple {
			hb, err := l.typeExprHasRuntimeBuffer(el, subst)
			if err != nil {
				return false, err
			}
			if hb {
				return true, nil
			}
		}
		return false, nil
	case ast.TypeArray:
		anon := 0
		dim, err := makeLayDimFromSpec(t.Dim, subst, &anon)
		if err != nil {
			return false, err
		}
		if dim.Concrete > 0 && !t.IsLayBuf {
			// Literal-sized `.lam` register/host array (`Arr[T, K]`): check that inner element is NOT a runtime buffer!
			innerHasBuf, err := l.typeExprHasRuntimeBuffer(*t.Elem, subst)
			if err != nil {
				return false, err
			}
			if innerHasBuf {
				return false, fmt.Errorf("cannot nest runtime-sized buffer inside literal-sized array %s", ast.FormatTypeExpr(t))
			}
			return false, nil
		}
		// Outer dimension is symbolic (`T[N]`, `T[]`, `T[N*M]`): inner element MUST be a pure `.lam` value type!
		innerHasBuf, err := l.typeExprHasRuntimeBuffer(*t.Elem, subst)
		if err != nil {
			return false, err
		}
		if innerHasBuf {
			return false, fmt.Errorf("nested runtime-sized buffer %s is disallowed in .lay; flatten 2D buffers as product dimensions (e.g. T[N*M])",
				ast.FormatTypeExpr(t))
		}
		return true, nil
	}
	return false, nil
}

func sanitizeABIIdent(s string) string {
	var sb strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') {
			sb.WriteByte(c)
		} else {
			sb.WriteByte('_')
		}
	}
	return sb.String()
}

func (l *layLowerer) bindParamType(
	ty ast.TypeExpr,
	cPrefix string,
	label string,
	subst map[string]LayDim,
	anonCounter *int,
	abiOut *[]LayLeafABI,
) (LayVal, error) {
	// Normalize 1-arg parameterized container shape `VOFState[C]` if represented as TypeArray:
	if ty.Kind == ast.TypeArray && ty.Elem != nil && ty.Elem.Kind == ast.TypeNamed && len(ty.Elem.TypeArgs) == 0 {
		if sd, ok := l.shapeMap[ty.Elem.Name]; ok && len(sd.DimParams) == 1 {
			ty = ast.TypeExpr{
				Kind:     ast.TypeNamed,
				Name:     ty.Elem.Name,
				TypeArgs: []ast.DimSpec{ty.Dim},
				Prec:     ty.Elem.Prec,
			}
		}
	}

	if isCont, sd := l.isContainerTypeExpr(ty); isCont {
		if len(ty.TypeArgs) != len(sd.DimParams) {
			return LayVal{}, fmt.Errorf("container shape %s expects %d dimension arguments, got %d",
				sd.Name, len(sd.DimParams), len(ty.TypeArgs))
		}
		childSubst := make(map[string]LayDim, len(sd.DimParams))
		tArgs := make([]LayDim, len(sd.DimParams))
		for i, dp := range sd.DimParams {
			d, err := makeLayDimFromSpec(ty.TypeArgs[i], subst, anonCounter)
			if err != nil {
				return LayVal{}, err
			}
			childSubst[dp] = d
			tArgs[i] = d
		}
		fields := make([]LayVal, len(sd.Slots))
		slotNames := make([]string, len(sd.Slots))
		for i, sl := range sd.Slots {
			slotNames[i] = sl.Name
			fv, err := l.bindParamType(sl.Type, cPrefix+"_"+sl.Name, label+"."+sl.Name, childSubst, anonCounter, abiOut)
			if err != nil {
				return LayVal{}, err
			}
			fields[i] = fv
		}
		return LayVal{
			Kind:      LayValContainer,
			ShapeName: sd.Name,
			TypeArgs:  tArgs,
			SlotNames: slotNames,
			Fields:    fields,
		}, nil
	}

	hasBuf, err := l.typeExprHasRuntimeBuffer(ty, subst)
	if err != nil {
		return LayVal{}, err
	}
	if !hasBuf {
		// Pure `.lam` host value parameter (scalar, `.lam` shape, tuple of host values, or literal-sized `.lam` array `GaussPt[9]`):
		dummyAnon := 0
		sh, err := resolveTypeExprRec(l.shapeMap, ty, nil, nil, KindFloat, &dummyAnon, false)
		if err != nil {
			return LayVal{}, err
		}
		sh = DefaultConcreteShape(sh)
		inName := allocUniqueLayInputName(l.usedABINames, cPrefix)
		l.allInputLeafIDs = append(l.allInputLeafIDs, inName)
		hv := l.freshHostVar(sh)
		if sh.Kind != KindZeroCot {
			*abiOut = append(*abiOut, LayLeafABI{
				Name:      inName,
				Label:     label,
				IsBuf:     false,
				HostShape: sh,
			})
		}
		// Record initial binding of `hv` to ABI input `inName`:
		l.appendStmt(LayStmt{
			Kind:         LayStmtHost,
			HostExpr:     astIdent(inName),
			HostInVars:   []string{inName},
			HostInShapes: []Shape{sh},
			OutHostVar:   hv,
			OutHostShape: sh,
		})
		l.hostShapes[inName] = sh
		return LayVal{Kind: LayValHost, HostVar: hv, HostShape: sh}, nil
	}

	switch ty.Kind {
	case ast.TypeTuple:
		vals := make([]LayVal, len(ty.Tuple))
		for i, el := range ty.Tuple {
			v, err := l.bindParamType(el, fmt.Sprintf("%s_%d", cPrefix, i), fmt.Sprintf("%s.%d", label, i), subst, anonCounter, abiOut)
			if err != nil {
				return LayVal{}, err
			}
			vals[i] = v
		}
		cur := vals[len(vals)-1]
		for i := len(vals) - 2; i >= 0; i-- {
			lv, rv := vals[i], cur
			cur = LayVal{Kind: LayValPair, Left: &lv, Right: &rv, TupleArity: len(vals) - i}
		}
		return cur, nil

	case ast.TypeArray:
		dim, err := makeLayDimFromSpec(ty.Dim, subst, anonCounter)
		if err != nil {
			return LayVal{}, err
		}
		dummyAnon := 0
		elemSh, err := resolveTypeExprRec(l.shapeMap, *ty.Elem, nil, nil, KindFloat, &dummyAnon, false)
		if err != nil {
			return LayVal{}, err
		}
		elemSh = DefaultConcreteShape(elemSh)
		bufID := allocUniqueLayInputName(l.usedABINames, cPrefix)
		l.allInputLeafIDs = append(l.allInputLeafIDs, bufID)
		l.bufs[bufID] = LayBufMeta{
			BufID:     bufID,
			ElemShape: elemSh,
			Dim:       dim,
			IsInput:   true,
		}
		l.bufOrder = append(l.bufOrder, bufID)
		if elemSh.Kind != KindZeroCot {
			*abiOut = append(*abiOut, LayLeafABI{
				Name:      bufID,
				Label:     label,
				IsBuf:     true,
				ElemShape: elemSh,
				Dim:       dim,
			})
		}
		vw := &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: elemSh,
			Dim:       dim,
			BufID:     bufID,
		}
		if ty.IsBuf2D {
			rDim, rErr := makeLayDimFromSpec(ty.RowsDim, subst, anonCounter)
			if rErr != nil {
				return LayVal{}, rErr
			}
			cDim, cErr := makeLayDimFromSpec(ty.ColsDim, subst, anonCounter)
			if cErr != nil {
				return LayVal{}, cErr
			}
			vw.Is2D = true
			vw.RowsDim = rDim
			vw.ColsDim = cDim
			m := l.bufs[bufID]
			m.Is2D = true
			m.RowsDim = rDim
			m.ColsDim = cDim
			l.bufs[bufID] = m
		}
		return LayVal{
			Kind: LayValBuf,
			View: vw,
		}, nil
	}
	return LayVal{}, fmt.Errorf("unsupported .lay parameter type %s", ast.FormatTypeExpr(ty))
}

func (l *layLowerer) verifyAndMaterializeReturn(
	ty ast.TypeExpr,
	got LayVal,
	subst map[string]LayDim,
	label string,
	outCounter *int,
	abiOut *[]LayLeafABI,
) (LayVal, error) {
	if ty.Kind == ast.TypeArray && ty.Elem != nil && ty.Elem.Kind == ast.TypeNamed && len(ty.Elem.TypeArgs) == 0 {
		if sd, ok := l.shapeMap[ty.Elem.Name]; ok && len(sd.DimParams) == 1 {
			ty = ast.TypeExpr{
				Kind:     ast.TypeNamed,
				Name:     ty.Elem.Name,
				TypeArgs: []ast.DimSpec{ty.Dim},
				Prec:     ty.Elem.Prec,
			}
		}
	}

	if isCont, sd := l.isContainerTypeExpr(ty); isCont {
		if got.Kind != LayValContainer || got.ShapeName != sd.Name {
			return LayVal{}, fmt.Errorf("expected container shape %s, got %s", ast.FormatTypeExpr(ty), got.TypeString())
		}
		childSubst := make(map[string]LayDim, len(sd.DimParams))
		wantArgs := make([]LayDim, len(sd.DimParams))
		for i, dp := range sd.DimParams {
			d, err := makeLayDimFromSpec(ty.TypeArgs[i], subst, nil)
			if err != nil {
				return LayVal{}, err
			}
			childSubst[dp] = d
			wantArgs[i] = d
			if i < len(got.TypeArgs) && !got.TypeArgs[i].Equal(d) {
				return LayVal{}, fmt.Errorf("container %s dimension %s mismatch: declared %s, body produced %s",
					sd.Name, dp, d.Display(), got.TypeArgs[i].Display())
			}
		}
		fields := make([]LayVal, len(sd.Slots))
		for i, sl := range sd.Slots {
			fv, err := l.verifyAndMaterializeReturn(sl.Type, got.Fields[i], childSubst, label+"_"+sl.Name, outCounter, abiOut)
			if err != nil {
				return LayVal{}, err
			}
			fields[i] = fv
		}
		out := got
		out.TypeArgs = wantArgs
		out.Fields = fields
		return out, nil
	}

	hasBuf, err := l.typeExprHasRuntimeBuffer(ty, subst)
	if err != nil {
		return LayVal{}, err
	}
	if !hasBuf {
		dummyAnon := 0
		wantSh, err := resolveTypeExprRec(l.shapeMap, ty, nil, nil, KindFloat, &dummyAnon, false)
		if err != nil {
			return LayVal{}, err
		}
		wantSh = DefaultConcreteShape(wantSh)
		// If `got` is a `LayValPair` of host values, pack them into a single `LayValHost` tuple:
		gotHost, err := l.packHostVal(got)
		if err != nil {
			return LayVal{}, fmt.Errorf("expected %s, got %s", wantSh.String(), got.TypeString())
		}
		coerced, err := l.coerceHostToConcrete(gotHost, wantSh)
		if err != nil {
			return LayVal{}, err
		}
		if wantSh.Kind != KindZeroCot {
			idx := *outCounter
			*outCounter++
			*abiOut = append(*abiOut, LayLeafABI{
				Name:      fmt.Sprintf("out_%d", idx),
				Label:     label,
				IsBuf:     false,
				HostShape: wantSh,
			})
		}
		return coerced, nil
	}

	switch ty.Kind {
	case ast.TypeTuple:
		cur := got
		vals := make([]LayVal, len(ty.Tuple))
		for i := 0; i < len(ty.Tuple); i++ {
			var part LayVal
			if i < len(ty.Tuple)-1 {
				if cur.Kind != LayValPair {
					return LayVal{}, fmt.Errorf("expected tuple %s, got %s", ast.FormatTypeExpr(ty), got.TypeString())
				}
				part = *cur.Left
				cur = *cur.Right
			} else {
				part = cur
			}
			mv, err := l.verifyAndMaterializeReturn(ty.Tuple[i], part, subst, fmt.Sprintf("%s_%d", label, i), outCounter, abiOut)
			if err != nil {
				return LayVal{}, err
			}
			vals[i] = mv
		}
		res := vals[len(vals)-1]
		for i := len(vals) - 2; i >= 0; i-- {
			lv, rv := vals[i], res
			res = LayVal{Kind: LayValPair, Left: &lv, Right: &rv, TupleArity: len(vals) - i}
		}
		return res, nil

	case ast.TypeArray:
		wantDim, err := makeLayDimFromSpec(ty.Dim, subst, nil)
		if err != nil {
			return LayVal{}, err
		}
		dummyAnon := 0
		wantElem, err := resolveTypeExprRec(l.shapeMap, *ty.Elem, nil, nil, KindFloat, &dummyAnon, false)
		if err != nil {
			return LayVal{}, err
		}
		wantElem = DefaultConcreteShape(wantElem)

		view, err := got.AsBufView()
		if err != nil {
			return LayVal{}, fmt.Errorf("expected buffer %s[%s], got %s", wantElem.String(), wantDim.Display(), got.TypeString())
		}
		if !view.Dim.Equal(wantDim) {
			return LayVal{}, fmt.Errorf("buffer dimension mismatch: declared %s[%s], but body produced %s[%s]",
				wantElem.String(), wantDim.Display(), view.ElemShape.String(), view.Dim.Display())
		}
		uElem, ok := UnifyShapes(view.ElemShape, wantElem)
		if !ok || !uElem.Equal(wantElem) {
			return LayVal{}, fmt.Errorf("buffer element type mismatch: declared %s[%s], but body produced %s[%s]",
				wantElem.String(), wantDim.Display(), view.ElemShape.String(), view.Dim.Display())
		}
		physID := l.materializeViewToPhysical(view)
		// If `physID` is an input buffer returned directly (`kernel id: f32[N] x -> f32[N] [ x ]`) or already marked output,
		// materialize a copy into a dedicated output buffer so input and output pointers never alias in C99/Metal!
		meta := l.bufs[physID]
		if meta.IsInput || meta.IsOutput {
			cpID := l.freshBuf(wantElem, wantDim, false, true)
			l.appendStmt(LayStmt{
				Kind:         LayStmtMatView,
				SrcView:      &LayBufView{Kind: LayViewPhysical, ElemShape: wantElem, Dim: wantDim, BufID: physID},
				OutBufID:     cpID,
				OutElemShape: wantElem,
				OutDim:       wantDim,
				IsABICopy:    true,
			})
			physID = cpID
		} else {
			meta.IsOutput = true
			l.bufs[physID] = meta
		}
		if wantElem.Kind != KindZeroCot {
			idx := *outCounter
			*outCounter++
			*abiOut = append(*abiOut, LayLeafABI{
				Name:      fmt.Sprintf("out_%d", idx),
				Label:     label,
				IsBuf:     true,
				ElemShape: wantElem,
				Dim:       wantDim,
			})
		}
		outVw := &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: wantElem,
			Dim:       wantDim,
			BufID:     physID,
		}
		if ty.IsBuf2D {
			rDim, _ := makeLayDimFromSpec(ty.RowsDim, subst, nil)
			cDim, _ := makeLayDimFromSpec(ty.ColsDim, subst, nil)
			outVw.Is2D = true
			outVw.RowsDim = rDim
			outVw.ColsDim = cDim
		}
		return LayVal{
			Kind: LayValBuf,
			View: outVw,
		}, nil
	}
	return LayVal{}, fmt.Errorf("unsupported .lay return type %s", ast.FormatTypeExpr(ty))
}

func (l *layLowerer) packHostVal(v LayVal) (LayVal, error) {
	if v.Kind == LayValHost {
		return v, nil
	}
	if v.Kind == LayValBuf && v.View != nil && v.View.Dim.Concrete > 0 && (l.dialect() != ast.DialectScala || v.IsLazyView) {
		n := v.View.Dim.Concrete
		if v.View.Kind == LayViewIota {
			return l.emitHostExpr(l.prim(ast.OpIota, astInt(n)), nil, nil, nil, ArrayShape(n, ScalarShape(KindInt))), nil
		}
		elemSh := DefaultConcreteShape(v.View.ElemShape)
		physID := l.materializeViewToPhysical(v.View)
		capVar := "hbuf_" + physID
		idxVar := "hbi"
		copyExpr := l.prim(ast.OpMap, l.prim(ast.OpIota, astInt(n)),
			astBlock([]string{idxVar}, ast.Body{
				Result: l.prim(ast.OpAt, astIdent(capVar), astIdent(idxVar)),
			}),
		)
		return l.emitHostExpr(
			copyExpr,
			nil,
			nil,
			[]LayCapturedBuf{{VarName: capVar, BufID: physID, ElemShape: elemSh, Dim: v.View.Dim}},
			ArrayShape(n, elemSh),
		), nil
	}
	if v.Kind == LayValPair {
		if v.TupleArity >= 3 {
			elemExprs := make([]ast.Expr, v.TupleArity)
			elemShapes := make([]Shape, v.TupleArity)
			var inVars []string
			var inShapes []Shape
			seenIn := map[string]bool{}
			cur := v
			for i := 0; i < v.TupleArity; i++ {
				var part LayVal
				if i < v.TupleArity-1 && cur.Kind == LayValPair {
					part = *cur.Left
					cur = *cur.Right
				} else {
					part = cur
				}
				ph, err := l.packHostVal(part)
				if err != nil {
					return LayVal{}, err
				}
				pc := DefaultConcreteShape(ph.HostShape)
				pc.TupleArity = ph.HostShape.TupleArity
				phC, err := l.coerceHostToConcrete(ph, pc)
				if err != nil {
					return LayVal{}, err
				}
				elemExprs[i] = astIdent(phC.HostVar)
				elemShapes[i] = pc
				if !seenIn[phC.HostVar] {
					seenIn[phC.HostVar] = true
					inVars = append(inVars, phC.HostVar)
					inShapes = append(inShapes, pc)
				}
			}
			return l.emitHostExpr(
				ast.Expr{Kind: ast.ExprTuple, Tuple: elemExprs},
				inVars,
				inShapes,
				nil,
				TupleShape(elemShapes),
			), nil
		}
		lh, err := l.packHostVal(*v.Left)
		if err != nil {
			return LayVal{}, err
		}
		rh, err := l.packHostVal(*v.Right)
		if err != nil {
			return LayVal{}, err
		}
		lc := DefaultConcreteShape(lh.HostShape)
		lc.TupleArity = lh.HostShape.TupleArity
		rc := DefaultConcreteShape(rh.HostShape)
		rc.TupleArity = rh.HostShape.TupleArity
		lhC, err := l.coerceHostToConcrete(lh, lc)
		if err != nil {
			return LayVal{}, err
		}
		rhC, err := l.coerceHostToConcrete(rh, rc)
		if err != nil {
			return LayVal{}, err
		}
		sh := PairShape(lc, rc)
		sh.TupleArity = v.TupleArity
		var inVars []string
		var inShapes []Shape
		inVars = append(inVars, lhC.HostVar)
		inShapes = append(inShapes, lc)
		if rhC.HostVar != lhC.HostVar {
			inVars = append(inVars, rhC.HostVar)
			inShapes = append(inShapes, rc)
		}
		return l.emitHostExpr(
			astTuple2(astIdent(lhC.HostVar), astIdent(rhC.HostVar)),
			inVars,
			inShapes,
			nil,
			sh,
		), nil
	}
	return LayVal{}, fmt.Errorf("%s is not a host scalar/value", v.TypeString())
}

func (l *layLowerer) unpackHostTuple(v LayVal) (LayVal, LayVal, error) {
	if v.Kind == LayValPair {
		return *v.Left, *v.Right, nil
	}
	if v.Kind == LayValHost && v.HostShape.Kind == KindPair {
		vc := DefaultConcreteShape(v.HostShape)
		vCoerced, err := l.coerceHostToConcrete(v, vc)
		if err != nil {
			return LayVal{}, LayVal{}, err
		}
		lExpr := l.prim(ast.OpApplyQuot, astBlock(nil, ast.Body{
			Temps:   []string{"layhl", "layhr"},
			Assigns: []ast.AssignStmt{{TuplePat: []string{"layhl", "layhr"}, Value: astIdent(vCoerced.HostVar)}},
			Result:  astIdent("layhl"),
		}))
		rExpr := l.prim(ast.OpApplyQuot, astBlock(nil, ast.Body{
			Temps:   []string{"layhl", "layhr"},
			Assigns: []ast.AssignStmt{{TuplePat: []string{"layhl", "layhr"}, Value: astIdent(vCoerced.HostVar)}},
			Result:  astIdent("layhr"),
		}))
		lv := l.emitHostExpr(lExpr, []string{vCoerced.HostVar}, []Shape{vc}, nil, *vc.Left)
		rv := l.emitHostExpr(rExpr, []string{vCoerced.HostVar}, []Shape{vc}, nil, *vc.Right)
		return lv, rv, nil
	}
	if (v.Kind == LayValHost && v.HostShape.Kind == KindShape) || v.Kind == LayValContainer {
		return LayVal{}, LayVal{}, fmt.Errorf("%s", formatNominalDestructureDiag(l.dialect(), v.ReceiverTypeName()))
	}
	return LayVal{}, LayVal{}, fmt.Errorf("tuple destructuring expects an anonymous Tuple, got %s", v.TypeString())
}

func (l *layLowerer) evalBody(b ast.Body, env *layEnv) (LayVal, error) {
	scope := env.clone()
	for _, a := range b.Assigns {
		val, err := l.evalExpr(a.Value, scope)
		if err != nil {
			return LayVal{}, err
		}
		if a.Var != "" {
			scope.vars[a.Var] = val
		} else {
			cur := val
			for i := 0; i < len(a.TuplePat); i++ {
				if i < len(a.TuplePat)-1 {
					lv, rv, err := l.unpackHostTuple(cur)
					if err != nil {
						return LayVal{}, err
					}
					scope.vars[a.TuplePat[i]] = lv
					cur = rv
				} else {
					scope.vars[a.TuplePat[i]] = cur
				}
			}
		}
	}
	return l.evalExpr(b.Result, scope)
}

func (l *layLowerer) peOpaqueMethods() map[string]PEOpaqueMethodSig {
	if !l.forAD {
		return nil
	}
	return buildADOpaqueMethods(l.corpus)
}

func (l *layLowerer) evalHostLamSend(expr ast.Expr, inVars []string, inShapes []Shape, bufCaps []LayCapturedBuf) (LayVal, error) {
	peVars := append([]string(nil), inVars...)
	peShapes := append([]Shape(nil), inShapes...)
	for _, bc := range bufCaps {
		peVars = append(peVars, bc.VarName)
		if bc.Dim.Concrete > 0 {
			peShapes = append(peShapes, ArrayShape(bc.Dim.Concrete, DefaultConcreteShape(bc.ElemShape)))
		} else {
			peShapes = append(peShapes, SymbolicArrayShape(bc.Dim.Display(), DefaultConcreteShape(bc.ElemShape)))
		}
	}
	peRes, err := PartialEvalBody(l.corpus, ast.Body{Result: expr}, false, Shape{}, peVars, peShapes, PEOptions{
		HoistInlineConstArrays:   false,
		ForbidRuntimeBufferLoops: true,
		OpaqueMethods:            l.peOpaqueMethods(),
	})
	if err != nil {
		return LayVal{}, err
	}
	outSh := peRes.OutShape
	out := l.emitHostExpr(expr, inVars, inShapes, bufCaps, outSh)
	return out, nil
}

func (l *layLowerer) evalExpr(e ast.Expr, env *layEnv) (LayVal, error) {
	if e.Line > 0 {
		prevFile, prevLine, prevCol := l.curFile, l.curLine, l.curCol
		l.curFile, l.curLine, l.curCol = e.File, e.Line, e.Col
		defer func() {
			l.curFile, l.curLine, l.curCol = prevFile, prevLine, prevCol
		}()
	}
	switch e.Kind {
	case ast.ExprInt:
		ce := e
		v := l.emitHostExpr(e, nil, nil, nil, ScalarShape(KindInt))
		v.ConstExpr = &ce
		return v, nil
	case ast.ExprFloat:
		ce := e
		v := l.emitHostExpr(e, nil, nil, nil, ScalarShape(KindFloatLit))
		v.ConstExpr = &ce
		return v, nil
	case ast.ExprBool:
		ce := e
		v := l.emitHostExpr(e, nil, nil, nil, ScalarShape(KindBool))
		v.ConstExpr = &ce
		return v, nil
	case ast.ExprZeroCot:
		ce := e
		v := l.emitHostExpr(e, nil, nil, nil, ScalarShape(KindZeroCot))
		v.ConstExpr = &ce
		return v, nil
	case ast.ExprSymbol:
		return LayVal{Kind: LayValSymbol, Sym: e.Sym}, nil
	case ast.ExprSelf:
		if !env.hasSelf {
			return LayVal{}, fmt.Errorf("unbound 'self'")
		}
		return env.self, nil
	case ast.ExprIdent:
		if e.IsConst {
			ce := ast.Expr{Kind: ast.ExprIdent, Sym: e.Sym, IsConst: true}
			v, err := l.evalHostLamSend(ce, nil, nil, nil)
			if err != nil {
				return LayVal{}, err
			}
			v.ConstExpr = &ce
			return v, nil
		}
		v, ok := env.vars[e.Sym]
		if !ok {
			return LayVal{}, fmt.Errorf("unbound variable %q", e.Sym)
		}
		return v, nil

	case ast.ExprTuple:
		cur, err := l.evalExpr(e.Tuple[len(e.Tuple)-1], env)
		if err != nil {
			return LayVal{}, err
		}
		for i := len(e.Tuple) - 2; i >= 0; i-- {
			lhs, err := l.evalExpr(e.Tuple[i], env)
			if err != nil {
				return LayVal{}, err
			}
			lv, rv := lhs, cur
			cur = LayVal{Kind: LayValPair, Left: &lv, Right: &rv, TupleArity: len(e.Tuple) - i}
		}
		return cur, nil

	case ast.ExprBlock:
		return LayVal{
			Kind:      LayValQuot,
			BlockPars: e.BlockPars,
			BlockBody: e.BlockBody,
			BlockEnv:  env.clone(),
		}, nil

	case ast.ExprSend:
		return l.evalSend(e, env)
	}
	return LayVal{}, fmt.Errorf("unsupported .lay expression kind %v", e.Kind)
}

func (l *layLowerer) evalSend(e ast.Expr, env *layEnv) (LayVal, error) {
	switch e.SendKind {
	case ast.SendShapeCtor:
		sd, ok := l.shapeMap[e.TargetShape]
		if !ok {
			return LayVal{}, fmt.Errorf("unknown shape %q", e.TargetShape)
		}
		args := make([]LayVal, len(e.Args))
		for i, a := range e.Args {
			av, err := l.evalExpr(a, env)
			if err != nil {
				return LayVal{}, err
			}
			args[i] = av
		}
		if shapeDeclIsLayContainer(sd) {
			return l.constructContainerShape(sd, args)
		}
		// `.lam` value shape constructor: all slot arguments must be host `.lam` values!
		return l.constructHostValueShape(sd, args)

	case ast.SendShapeFromTuple:
		sd, ok := l.shapeMap[e.TargetShape]
		if !ok {
			return LayVal{}, fmt.Errorf("unknown shape %q", e.TargetShape)
		}
		tup, err := l.evalExpr(e.Args[0], env)
		if err != nil {
			return LayVal{}, err
		}
		args := make([]LayVal, len(sd.Slots))
		cur := tup
		for i := 0; i < len(sd.Slots); i++ {
			if i < len(sd.Slots)-1 {
				lv, rv, err := l.unpackHostTuple(cur)
				if err != nil {
					return LayVal{}, err
				}
				args[i] = lv
				cur = rv
			} else {
				args[i] = cur
			}
		}
		return l.constructHostValueShape(sd, args)

	case ast.SendModuleMethod:
		mk := e.TargetModule + "." + e.Selector
		md, ok := l.modMethods[mk]
		if !ok {
			return LayVal{}, fmt.Errorf("unknown module method %q", mk)
		}
		args := make([]LayVal, len(e.Args))
		allHost := !md.IsLay
		for i, a := range e.Args {
			av, err := l.evalExpr(a, env)
			if err != nil {
				return LayVal{}, err
			}
			args[i] = av
			if hasAnyBufferOrContainer(av) {
				allHost = false
			}
		}
		// When lowering for AD (`l.forAD`), preserve calls to custom `grad` functions rather than inlining their primal body (§7.2):
		if l.forAD {
			if ovSpec, hasCustom := l.customGradSpecs[mk]; hasCustom {
				if !ovSpec.IsStage {
					allHost = true
					for _, av := range args {
						if hasAnyBufferOrContainer(av) {
							allHost = false
						}
					}
					if allHost {
						if okHost, hv, err := l.tryCallPureLamMethod(md, false, LayVal{}, args); okHost || err != nil {
							return hv, err
						}
					}
				} else {
					return l.emitCustomGradStageCall(ovSpec, args)
				}
			}
		}
		// Pure host-scalar `.lam` ply send -> evaluate in 0 GPU dispatches!
		if allHost {
			if okHost, hv, err := l.tryCallPureLamMethod(md, false, LayVal{}, args); okHost || err != nil {
				return hv, err
			}
		}
		callee := &layEnv{vars: make(map[string]LayVal, len(md.Params))}
		for i, p := range md.Params {
			callee.vars[p] = args[i]
		}
		return l.evalInlinedMethodBody(md, callee)
	}

	dialect := l.dialect()
	op := e.EffectiveOp()
	if op == ast.OpSelectPrec && len(e.Args) == 2 {
		var shapes []Shape
		var addLV func(v LayVal)
		addLV = func(v LayVal) {
			switch v.Kind {
			case LayValHost:
				shapes = append(shapes, v.HostShape)
			case LayValBuf:
				if v.View != nil {
					shapes = append(shapes, v.View.ElemShape)
				}
			case LayValPair:
				if v.Left != nil {
					addLV(*v.Left)
				}
				if v.Right != nil {
					addLV(*v.Right)
				}
			case LayValContainer:
				for _, f := range v.Fields {
					addLV(f)
				}
			}
		}
		if env.hasSelf {
			addLV(env.self)
		}
		for _, lv := range env.vars {
			addLV(lv)
		}
		fk, ok, conflict := classifyAmbientConcreteFloatKind(shapes...)
		if conflict && !ok {
			return LayVal{}, fmt.Errorf("selectPrec: ambiguous precision in mixed F32/F64 scope")
		}
		armIdx := 0
		if ok && fk == KindFloat64 {
			armIdx = 1
		}
		return l.evalExpr(e.Args[armIdx], env)
	}
	if op == ast.OpArrLit {
		if len(e.Args) == 0 {
			return LayVal{}, fmt.Errorf("%s: array literal requires at least 1 element", op.Format(dialect))
		}
		var inVars []string
		var inShapes []Shape
		seenIn := map[string]bool{}
		argExprs := make([]ast.Expr, len(e.Args))
		for i, a := range e.Args {
			av, err := l.evalExpr(a, env)
			if err != nil {
				return LayVal{}, err
			}
			ah, err := l.packHostVal(av)
			if err != nil {
				return LayVal{}, fmt.Errorf("%s: element %d expects host value, got %s", op.Format(dialect), i, av.TypeString())
			}
			if ah.ConstExpr != nil && ah.HostShape.Kind == KindFloatLit {
				argExprs[i] = *ah.ConstExpr
			} else {
				ac := DefaultConcreteShape(ah.HostShape)
				ahC, err := l.coerceHostToConcrete(ah, ac)
				if err != nil {
					return LayVal{}, err
				}
				argExprs[i] = astIdent(ahC.HostVar)
				if !seenIn[ahC.HostVar] {
					seenIn[ahC.HostVar] = true
					inVars = append(inVars, ahC.HostVar)
					inShapes = append(inShapes, ac)
				}
			}
		}
		return l.evalHostLamSend(ast.MakeArrLit(argExprs...), inVars, inShapes, nil)
	}

	recv, err := l.evalExpr(*e.Receiver, env)
	if err != nil {
		return LayVal{}, err
	}

	if op == ast.OpTupleProj {
		return l.projectLayTuple(recv, e.TupleIdx)
	}

	// Host-dispatched conditional (evaluates only the chosen block!):
	if op == ast.OpIf && len(e.Args) == 2 {
		opName := op.Format(dialect)
		if recv.Kind != LayValHost || recv.HostShape.Kind != KindBool {
			return LayVal{}, fmt.Errorf("%s receiver must be bool, got %s", opName, recv.TypeString())
		}
		tb, err := l.evalExpr(e.Args[0], env)
		if err != nil {
			return LayVal{}, err
		}
		fb, err := l.evalExpr(e.Args[1], env)
		if err != nil {
			return LayVal{}, err
		}
		if tb.Kind != LayValQuot || fb.Kind != LayValQuot || len(tb.BlockPars) != 0 || len(fb.BlockPars) != 0 {
			return LayVal{}, fmt.Errorf("%s arguments must be 0-parameter blocks", opName)
		}
		return l.lowerLayIf(recv.HostVar, tb, fb)
	}

	// A host-level `select` whose arm launches a stage is evaluated like `if`, so
	// only the chosen arm runs and the other arm's faults are discarded (§6.2, #17).
	// Per-thread `select` is unaffected: closures are not lowered here.
	if op == ast.OpSelect && len(e.Args) == 2 && recv.Kind == LayValHost && recv.HostShape.Kind == KindBool && l.armsLaunchStage(e.Args, env) {
		arm := func(a ast.Expr) LayVal {
			return LayVal{Kind: LayValQuot, BlockBody: &ast.Body{Result: a}, BlockEnv: env.clone()}
		}
		return l.lowerLayIf(recv.HostVar, arm(e.Args[0]), arm(e.Args[1]))
	}

	args := make([]LayVal, len(e.Args))
	for i, a := range e.Args {
		av, err := l.evalExpr(a, env)
		if err != nil {
			return LayVal{}, err
		}
		args[i] = av
	}

	// Phase 2 `.lay` stage solvers (`Solver.luSolve`, `Solver.pcg`, `Solver.bicgstab`, + internal cached-LU AD ops):
	switch op {
	case ast.OpLuSolve:
		return l.lowerLayLuSolve(recv, args, e)
	case ast.OpLuFactor:
		return l.lowerLayLuFactor(recv, args, e)
	case ast.OpLuSolveFactored:
		return l.lowerLayLuSolveFactored(recv, args, e)
	case ast.OpPcg:
		return l.lowerLayKrylov(recv, args, e, false)
	case ast.OpBicgstab:
		return l.lowerLayKrylov(recv, args, e, true)
	case ast.OpConverge:
		return l.lowerLayConverge(recv, args, e)
	case ast.OpLaySolves:
		return l.lowerLaySolves(recv, args, e)
	case ast.OpLayLoop:
		return l.lowerLayLoop(recv, args, e)
	case ast.OpScatterAdd:
		return l.lowerLayScatterAdd(recv, args, e)
	case ast.OpEvolve:
		return l.lowerLayEvolve(recv, args, e, false)
	case ast.OpEvolveCheckpointed:
		return l.lowerLayEvolve(recv, args, e, true)
	case ast.OpEvolveBwd:
		return l.lowerLayEvolveBwd(recv, args, e)
	case ast.OpViewZip:
		return l.lowerLayViewZip(recv, args, e)
	case ast.OpViewMap:
		return l.lowerLayMultiViewMap(recv, args, e)
	case ast.OpStencil6:
		return l.lowerLayStencil6(recv, args, e)
	case ast.OpToBufs:
		return l.lowerLayToBufs(recv, args, e)
	}

	effSel := e.EffectiveSelector(dialect)

	// Block unquoting:
	if recv.Kind == LayValQuot {
		if op == ast.OpApplyQuot || op == ast.OpAt {
			if len(recv.BlockPars) != len(args) {
				return LayVal{}, fmt.Errorf("%s expects %d block arguments, got %d",
					ast.FormatSendLabel(dialect, e), len(recv.BlockPars), len(args))
			}
			qe := recv.BlockEnv.clone()
			for i, p := range recv.BlockPars {
				qe.vars[p] = args[i]
			}
			return l.evalBody(*recv.BlockBody, qe)
		}
		return LayVal{}, fmt.Errorf("block does not understand %q", ast.FormatSendLabel(dialect, e))
	}

	// Container `shape` slot readers & instance methods:
	if recv.Kind == LayValContainer {
		if op == ast.OpCopy {
			nextFields := make([]LayVal, len(recv.Fields))
			copy(nextFields, recv.Fields)
			for k, kw := range e.Keywords {
				found := false
				for i, sn := range recv.SlotNames {
					if sn == kw {
						nextFields[i] = args[k]
						found = true
						break
					}
				}
				if !found {
					return LayVal{}, fmt.Errorf("container case class %s has no field %q in .copy(...)", recv.ShapeName, kw)
				}
			}
			sd := l.shapeMap[recv.ShapeName]
			return l.constructContainerShape(sd, nextFields)
		}
		if effSel != "" {
			for i, sn := range recv.SlotNames {
				if effSel == sn && len(args) == 0 {
					return recv.Fields[i], nil
				}
			}
			if md, ok := l.corpus.LookupInstanceMethod(recv.ShapeName, effSel); ok {
				callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
				if rErr != nil {
					return LayVal{}, rErr
				}
				callee := &layEnv{
					vars:    make(map[string]LayVal, len(md.Params)),
					hasSelf: true,
					self:    recv,
				}
				for i, p := range md.Params {
					callee.vars[p] = callArgs[i]
				}
				return l.evalInlinedMethodBody(md, callee)
			}
		}
		return LayVal{}, fmt.Errorf("container shape %s does not understand %q", recv.ShapeName, ast.FormatSendLabel(dialect, e))
	}

	// User `Buffer` instance method or stage primitive on runtime `.lay` Buffers:
	if recv.IsBufferOrZip() {
		if effSel != "" {
			if md, ok := l.corpus.LookupInstanceMethod("Buffer", effSel); ok {
				callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
				if rErr != nil {
					return LayVal{}, rErr
				}
				callee := &layEnv{
					vars:    make(map[string]LayVal, len(md.Params)),
					hasSelf: true,
					self:    recv,
				}
				for i, p := range md.Params {
					callee.vars[p] = callArgs[i]
				}
				return l.evalInlinedMethodBody(md, callee)
			}
		}
		return l.evalBufferStageSend(recv, e, op, args)
	}

	// Runtime index range in `.lay` produces a zero-DRAM lazy index range `i32[N]` (§4.2):
	if recv.Kind == LayValHost && recv.HostShape.Kind == KindInt && op == ast.OpIota && len(args) == 0 {
		var dim LayDim
		if recv.DimWitness != nil {
			dim = *recv.DimWitness
		} else if recv.ConstExpr != nil && recv.ConstExpr.Kind == ast.ExprInt {
			n := int(recv.ConstExpr.IntVal)
			if n <= 0 {
				return LayVal{}, fmt.Errorf("%s requires a positive length, got %d", op.Format(dialect), n)
			}
			dim = LayDim{Concrete: n, Atoms: []string{strconv.Itoa(n)}}
		} else {
			dim = LayDim{HostVar: recv.HostVar}
		}
		return LayVal{
			Kind:       LayValBuf,
			IsLazyView: l.isScalaLayPackage(),
			View: &LayBufView{
				Kind:        LayViewIota,
				ElemShape:   ScalarShape(KindInt),
				Dim:         dim,
				IotaLenHost: recv.HostVar,
			},
		}, nil
	}

	// Reject eager branchless select on runtime Buffers (directing author to lazy conditional or per-element map):
	if recv.Kind == LayValHost && recv.HostShape.Kind == KindBool && op == ast.OpSelect && len(args) == 2 {
		if hasAnyBufferOrContainer(args[0]) || hasAnyBufferOrContainer(args[1]) {
			return LayVal{}, fmt.Errorf("eager %q cannot select between runtime .lay Buffers (%s vs %s); use host-dispatched %q or per-element %q",
				op.Format(dialect), args[0].TypeString(), args[1].TypeString(), ast.OpIf.Format(dialect), ast.OpMap.Format(dialect))
		}
	}

	// User `.lam` / `.lay` instance method on host value or Tuple:
	if effSel != "" {
		if md, ok := l.corpus.LookupInstanceMethod(recv.ReceiverTypeName(), effSel); ok {
			callArgs, rErr := ast.ReorderNamedArgs(md.Params, args, e.ArgNames, md.Key())
			if rErr != nil {
				return LayVal{}, rErr
			}
			allHost := !md.IsLay && !hasAnyBufferOrContainer(recv) && (recv.Kind == LayValHost || recv.Kind == LayValPair)
			for _, av := range callArgs {
				if hasAnyBufferOrContainer(av) {
					allHost = false
				}
			}
			if allHost {
				if okHost, hv, err := l.tryCallPureLamMethod(md, true, recv, callArgs); okHost || err != nil {
					return hv, err
				}
			}
			callee := &layEnv{
				vars:    make(map[string]LayVal, len(md.Params)),
				hasSelf: true,
				self:    recv,
			}
			for i, p := range md.Params {
				callee.vars[p] = callArgs[i]
			}
			return l.evalInlinedMethodBody(md, callee)
		}
	}

	// Host-scalar / `.lam` value primitive send (0 GPU dispatches):
	return l.evalPureHostPrimitive(recv, e, op, args)
}

func layPairTupleArity(v LayVal) int {
	if v.Kind != LayValPair {
		return 0
	}
	if v.TupleArity >= 2 {
		return v.TupleArity
	}
	n := 1
	cur := v
	for cur.Kind == LayValPair {
		n++
		if cur.Right.Kind == LayValPair && cur.Right.TupleArity >= 2 {
			return n + cur.Right.TupleArity - 1
		}
		cur = *cur.Right
	}
	return n
}

func (l *layLowerer) projectLayTuple(recv LayVal, idx int) (LayVal, error) {
	if recv.Kind == LayValPair {
		arity := layPairTupleArity(recv)
		if idx < 1 || idx > arity {
			return LayVal{}, fmt.Errorf("tuple of arity %d has no element ._%d (%s)", arity, idx, recv.TypeString())
		}
		cur := recv
		for step := 1; step < idx; step++ {
			cur = *cur.Right
		}
		if idx < arity {
			return *cur.Left, nil
		}
		return cur, nil
	}
	if recv.Kind == LayValHost {
		if _, err := ProjectTupleShape(recv.HostShape, idx); err != nil {
			return LayVal{}, err
		}
		rc := DefaultConcreteShape(recv.HostShape)
		rc.TupleArity = recv.HostShape.TupleArity
		rhC, err := l.coerceHostToConcrete(recv, rc)
		if err != nil {
			return LayVal{}, err
		}
		return l.evalHostLamSend(ast.MakeTupleProj(astIdent(rhC.HostVar), idx), []string{rhC.HostVar}, []Shape{rc}, nil)
	}
	return LayVal{}, fmt.Errorf("tuple projection ._%d requires Tuple receiver, got %s", idx, recv.TypeString())
}

func (l *layLowerer) constructContainerShape(sd ast.ShapeDecl, args []LayVal) (LayVal, error) {
	if len(args) != len(sd.Slots) {
		return LayVal{}, fmt.Errorf("shape %s expects %d slot arguments, got %d", sd.Name, len(sd.Slots), len(args))
	}
	bound := map[string]LayDim{}
	var bindDim func(t ast.TypeExpr, v LayVal) error
	bindDim = func(t ast.TypeExpr, v LayVal) error {
		if t.Kind == ast.TypeArray && t.Elem != nil && t.Elem.Kind == ast.TypeNamed && len(t.Elem.TypeArgs) == 0 {
			if sub, ok := l.shapeMap[t.Elem.Name]; ok && len(sub.DimParams) == 1 {
				t = ast.TypeExpr{Kind: ast.TypeNamed, Name: t.Elem.Name, TypeArgs: []ast.DimSpec{t.Dim}, Prec: t.Elem.Prec}
			}
		}
		switch t.Kind {
		case ast.TypeArray:
			if len(t.Dim.Atoms) == 1 {
				atom := t.Dim.Atoms[0]
				if _, isLit := strconv.Atoi(atom); isLit != nil {
					bv, err := v.AsBufView()
					if err != nil {
						return err
					}
					if prev, exists := bound[atom]; exists && !prev.Equal(bv.Dim) {
						return fmt.Errorf("container shape %s dimension %s mismatch: %s vs %s",
							sd.Name, atom, prev.Display(), bv.Dim.Display())
					}
					bound[atom] = bv.Dim
				}
			}
		case ast.TypeNamed:
			if v.Kind == LayValContainer && v.ShapeName == t.Name && len(t.TypeArgs) == len(v.TypeArgs) {
				for i, ta := range t.TypeArgs {
					if len(ta.Atoms) == 1 {
						atom := ta.Atoms[0]
						if _, isLit := strconv.Atoi(atom); isLit != nil {
							if prev, exists := bound[atom]; exists && !prev.Equal(v.TypeArgs[i]) {
								return fmt.Errorf("container shape %s dimension %s mismatch: %s vs %s",
									sd.Name, atom, prev.Display(), v.TypeArgs[i].Display())
							}
							bound[atom] = v.TypeArgs[i]
						}
					}
				}
			}
		}
		return nil
	}
	for i, sl := range sd.Slots {
		if err := bindDim(sl.Type, args[i]); err != nil {
			return LayVal{}, fmt.Errorf("shape %s slot %q: %w", sd.Name, sl.Name, err)
		}
	}

	tArgs := make([]LayDim, len(sd.DimParams))
	for i, dp := range sd.DimParams {
		if d, ok := bound[dp]; ok {
			tArgs[i] = d
		} else {
			tArgs[i] = LayDim{Atoms: []string{dp}}
		}
	}

	coercedFields := make([]LayVal, len(sd.Slots))
	slotNames := make([]string, len(sd.Slots))
	for i, sl := range sd.Slots {
		slotNames[i] = sl.Name
		cf, err := l.checkContainerSlotVal(sd.Name, sl, args[i], bound)
		if err != nil {
			return LayVal{}, err
		}
		coercedFields[i] = cf
	}

	return LayVal{
		Kind:      LayValContainer,
		ShapeName: sd.Name,
		TypeArgs:  tArgs,
		SlotNames: slotNames,
		Fields:    coercedFields,
	}, nil
}

func (l *layLowerer) checkContainerSlotVal(shapeName string, sl ast.SlotDecl, arg LayVal, subst map[string]LayDim) (LayVal, error) {
	ty := sl.Type
	if ty.Kind == ast.TypeArray && ty.Elem != nil && ty.Elem.Kind == ast.TypeNamed && len(ty.Elem.TypeArgs) == 0 {
		if sub, ok := l.shapeMap[ty.Elem.Name]; ok && len(sub.DimParams) == 1 {
			ty = ast.TypeExpr{Kind: ast.TypeNamed, Name: ty.Elem.Name, TypeArgs: []ast.DimSpec{ty.Dim}, Prec: ty.Elem.Prec}
		}
	}
	if isCont, subSD := l.isContainerTypeExpr(ty); isCont {
		if arg.Kind != LayValContainer || arg.ShapeName != subSD.Name {
			return LayVal{}, fmt.Errorf("shape %s slot %q expects %s, got %s", shapeName, sl.Name, ast.FormatTypeExpr(ty), arg.TypeString())
		}
		return arg, nil
	}
	hasBuf, err := l.typeExprHasRuntimeBuffer(ty, subst)
	if err != nil {
		return LayVal{}, err
	}
	if !hasBuf {
		dummy := 0
		wantSh, err := resolveTypeExprRec(l.shapeMap, ty, nil, nil, KindFloat, &dummy, false)
		if err != nil {
			return LayVal{}, err
		}
		wantSh = DefaultConcreteShape(wantSh)
		ah, err := l.packHostVal(arg)
		if err != nil {
			return LayVal{}, fmt.Errorf("shape %s slot %q expects %s, got %s", shapeName, sl.Name, wantSh.String(), arg.TypeString())
		}
		return l.coerceHostToConcrete(ah, wantSh)
	}
	if ty.Kind == ast.TypeArray {
		wantDim, err := makeLayDimFromSpec(ty.Dim, subst, nil)
		if err != nil {
			return LayVal{}, err
		}
		dummy := 0
		wantElem, err := resolveTypeExprRec(l.shapeMap, *ty.Elem, nil, nil, KindFloat, &dummy, false)
		if err != nil {
			return LayVal{}, err
		}
		wantElem = DefaultConcreteShape(wantElem)
		bv, err := arg.AsBufView()
		if err != nil {
			return LayVal{}, fmt.Errorf("shape %s slot %q expects %s[%s], got %s", shapeName, sl.Name, wantElem.String(), wantDim.Display(), arg.TypeString())
		}
		if !bv.Dim.Equal(wantDim) {
			return LayVal{}, fmt.Errorf("shape %s slot %q dimension mismatch: expected %s, got %s",
				shapeName, sl.Name, wantDim.Display(), bv.Dim.Display())
		}
		u, ok := UnifyShapes(bv.ElemShape, wantElem)
		if !ok || !u.Equal(wantElem) {
			return LayVal{}, fmt.Errorf("shape %s slot %q expects %s[%s], got %s[%s]",
				shapeName, sl.Name, wantElem.String(), wantDim.Display(), bv.ElemShape.String(), bv.Dim.Display())
		}
		outVw := *bv
		if ty.IsBuf2D {
			rDim, _ := makeLayDimFromSpec(ty.RowsDim, subst, nil)
			cDim, _ := makeLayDimFromSpec(ty.ColsDim, subst, nil)
			outVw.Is2D = true
			outVw.RowsDim = rDim
			outVw.ColsDim = cDim
		}
		return LayVal{Kind: LayValBuf, View: &outVw}, nil
	}
	return arg, nil
}

func (l *layLowerer) constructHostValueShape(sd ast.ShapeDecl, args []LayVal) (LayVal, error) {
	hostArgs := make([]LayVal, len(args))
	argShapes := make([]Shape, len(args))
	for i, av := range args {
		hv, err := l.packHostVal(av)
		if err != nil {
			return LayVal{}, fmt.Errorf("value shape %s slot %q expects per-thread value, got %s", sd.Name, sd.Slots[i].Name, av.TypeString())
		}
		hostArgs[i] = hv
		argShapes[i] = hv.HostShape
	}
	sh, err := ConstructNominalShape(l.shapeMap, sd, argShapes)
	if err != nil {
		return LayVal{}, err
	}
	concreteSh := DefaultConcreteShape(sh)
	var inVars []string
	var inShapes []Shape
	ctorArgs := make([]ast.Expr, len(hostArgs))
	for i, hv := range hostArgs {
		chv, err := l.coerceHostToConcrete(hv, concreteSh.SlotShapes[i])
		if err != nil {
			return LayVal{}, err
		}
		ctorArgs[i] = astIdent(chv.HostVar)
		inVars = append(inVars, chv.HostVar)
		inShapes = append(inShapes, concreteSh.SlotShapes[i])
	}
	out := l.emitHostExpr(astShapeCtor(concreteSh, ctorArgs), inVars, inShapes, nil, sh)
	return out, nil
}

func (l *layLowerer) tryCallPureLamMethod(md ast.MethodDecl, hasSelf bool, selfVal LayVal, args []LayVal) (bool, LayVal, error) {
	var inVars []string
	var inShapes []Shape
	var selfExpr ast.Expr
	if hasSelf {
		sh, err := l.packHostVal(selfVal)
		if err != nil {
			return false, LayVal{}, nil
		}
		sc := DefaultConcreteShape(sh.HostShape)
		shC, err := l.coerceHostToConcrete(sh, sc)
		if err != nil {
			return true, LayVal{}, err
		}
		selfExpr = astIdent(shC.HostVar)
		inVars = append(inVars, shC.HostVar)
		inShapes = append(inShapes, sc)
	}
	argExprs := make([]ast.Expr, len(args))
	for i, av := range args {
		ah, err := l.packHostVal(av)
		if err != nil {
			return false, LayVal{}, nil
		}
		ac := DefaultConcreteShape(ah.HostShape)
		ahC, err := l.coerceHostToConcrete(ah, ac)
		if err != nil {
			return true, LayVal{}, err
		}
		argExprs[i] = astIdent(ahC.HostVar)
		inVars = append(inVars, ahC.HostVar)
		inShapes = append(inShapes, ac)
	}
	var callExpr ast.Expr
	if !hasSelf {
		r := astIdent(md.Module)
		callExpr = ast.Expr{
			Kind:         ast.ExprSend,
			Receiver:     &r,
			Selector:     md.Selector,
			Keywords:     md.Keywords,
			Args:         argExprs,
			SendKind:     ast.SendModuleMethod,
			TargetModule: md.Module,
		}
	} else if md.IsBinary {
		r := selfExpr
		callExpr = ast.Expr{Kind: ast.ExprSend, Receiver: &r, Selector: md.Selector, IsBinary: true, Args: argExprs}
	} else if len(md.Keywords) == 0 {
		r := selfExpr
		callExpr = ast.Expr{Kind: ast.ExprSend, Receiver: &r, Selector: md.Selector, Args: argExprs}
	} else {
		callExpr = astUserKw(selfExpr, md.Keywords, argExprs)
	}
	out, err := l.evalHostLamSend(callExpr, inVars, inShapes, nil)
	return true, out, err
}

func (l *layLowerer) evalPureHostPrimitive(recv LayVal, e ast.Expr, op ast.PrimOp, args []LayVal) (LayVal, error) {
	dialect := l.dialect()
	label := ast.FormatSendLabel(dialect, e)
	rh, err := l.packHostVal(recv)
	if err != nil {
		return LayVal{}, fmt.Errorf("receiver %s does not understand %q in .lay", recv.TypeString(), label)
	}
	var inVars []string
	var inShapes []Shape
	var bufCaps []LayCapturedBuf

	var recvExpr ast.Expr
	if rh.ConstExpr != nil && rh.HostShape.Kind == KindFloatLit {
		recvExpr = *rh.ConstExpr
	} else {
		rc := DefaultConcreteShape(rh.HostShape)
		rc.TupleArity = rh.HostShape.TupleArity
		rhC, err := l.coerceHostToConcrete(rh, rc)
		if err != nil {
			return LayVal{}, err
		}
		recvExpr = astIdent(rhC.HostVar)
		inVars = append(inVars, rhC.HostVar)
		inShapes = append(inShapes, rc)
	}

	argExprs := make([]ast.Expr, len(args))
	seenInVar := map[string]bool{}
	for _, iv := range inVars {
		seenInVar[iv] = true
	}
	seenBufCap := map[string]bool{}
	for i, av := range args {
		if av.Kind == LayValQuot {
			plyBody, qHostCaps, qHostCapShapes, qBufCaps, qErr := l.extractPlyBlockCaptures(av, av.BlockPars)
			if qErr != nil {
				return LayVal{}, qErr
			}
			capSubst := map[string]ast.Expr{}
			for j, hc := range qHostCaps {
				capSubst[layHostCapParam(hc)] = astIdent(hc)
				if !seenInVar[hc] {
					seenInVar[hc] = true
					inVars = append(inVars, hc)
					inShapes = append(inShapes, DefaultConcreteShape(qHostCapShapes[j]))
				}
			}
			for _, bc := range qBufCaps {
				if !seenBufCap[bc.VarName] {
					seenBufCap[bc.VarName] = true
					bufCaps = append(bufCaps, bc)
				}
			}
			argExprs[i] = astBlock(av.BlockPars, substIdentsInBody(plyBody, capSubst, av.BlockPars))
			continue
		}
		ah, err := l.packHostVal(av)
		if err != nil {
			return LayVal{}, fmt.Errorf("argument %d to %q expects host value, got %s", i+1, label, av.TypeString())
		}
		if ah.ConstExpr != nil && (ah.HostShape.Kind == KindFloatLit || (op == ast.OpSlice && ah.ConstExpr.Kind == ast.ExprInt)) {
			argExprs[i] = *ah.ConstExpr
		} else {
			ac := DefaultConcreteShape(ah.HostShape)
			ac.TupleArity = ah.HostShape.TupleArity
			ahC, err := l.coerceHostToConcrete(ah, ac)
			if err != nil {
				return LayVal{}, err
			}
			argExprs[i] = astIdent(ahC.HostVar)
			if !seenInVar[ahC.HostVar] {
				seenInVar[ahC.HostVar] = true
				inVars = append(inVars, ahC.HostVar)
				inShapes = append(inShapes, ac)
			}
		}
	}

	var sendExpr ast.Expr
	if op != ast.OpNone {
		sendExpr = l.prim(op, recvExpr, argExprs...)
	} else if e.Selector != "" {
		r := recvExpr
		sendExpr = ast.Expr{
			Kind:     ast.ExprSend,
			Receiver: &r,
			Selector: e.Selector,
			IsBinary: e.IsBinary,
			Keywords: e.Keywords,
			Args:     argExprs,
		}
	} else {
		return LayVal{}, fmt.Errorf("receiver %s does not understand %q in .lay", recv.TypeString(), label)
	}
	out, err := l.evalHostLamSend(sendExpr, inVars, inShapes, bufCaps)
	if err != nil {
		return LayVal{}, err
	}
	if op == ast.OpMul && len(args) == 1 && out.Kind == LayValHost && out.HostShape.Kind == KindInt && recv.DimWitness != nil && args[0].DimWitness != nil {
		if pd, ok := mulLayDims(*recv.DimWitness, *args[0].DimWitness); ok {
			out.DimWitness = &pd
		}
	}
	return out, nil
}

func (l *layLowerer) evalBufferStageSend(recv LayVal, e ast.Expr, op ast.PrimOp, args []LayVal) (LayVal, error) {
	dialect := l.dialect()
	label := ast.FormatSendLabel(dialect, e)
	view, err := recv.AsBufView()
	if err != nil {
		return LayVal{}, err
	}
	// Literal-sized `.lam` arrays (`view.Dim.Concrete > 0`) also support `.lam` register-array
	// combinators on the host with 0 GPU dispatches!
	if view.Dim.Concrete > 0 {
		switch op {
		case ast.OpScan, ast.OpRotate, ast.OpSlice, ast.OpUpdated, ast.OpShift3D:
			return l.evalPureHostPrimitive(recv, e, op, args)
		}
	}

	switch op {
	case ast.OpSize:
		if len(args) != 0 {
			return LayVal{}, fmt.Errorf("%s takes 0 arguments", ast.FormatReceiverOp(dialect, "Buffer", ast.OpSize))
		}
		if view.Dim.Concrete > 0 {
			v := l.emitHostExpr(astInt(view.Dim.Concrete), nil, nil, nil, ScalarShape(KindInt))
			d := view.Dim
			v.DimWitness = &d
			return v, nil
		}
		if view.Dim.HostVar != "" {
			d := view.Dim
			return LayVal{Kind: LayValHost, HostVar: view.Dim.HostVar, HostShape: ScalarShape(KindInt), DimWitness: &d}, nil
		}
		// Symbolic dimension (`N` or `N*M`): read the underlying physical leaf buffer's size directly
		// without materializing any lazy view transformations (avoiding extra dispatches and spurious faults).
		var capBuf LayCapturedBuf
		if physLeaf := firstPhysicalLeafOfView(view); physLeaf != nil {
			capBuf = LayCapturedBuf{VarName: "_len_buf", BufID: physLeaf.BufID, ElemShape: physLeaf.ElemShape, Dim: physLeaf.Dim}
		} else if len(l.dimHostVars) > 0 {
			return l.emitLayDimHostVal(view.Dim), nil
		} else {
			physID := l.materializeViewToPhysical(view)
			capBuf = LayCapturedBuf{VarName: "_len_buf", BufID: physID, ElemShape: view.ElemShape, Dim: view.Dim}
		}
		v := l.emitHostExpr(l.prim(ast.OpSize, astIdent("_len_buf")), nil, nil, []LayCapturedBuf{capBuf}, ScalarShape(KindInt))
		d := view.Dim
		v.DimWitness = &d
		return v, nil

	case ast.OpRows:
		if len(args) != 0 || !view.Is2D {
			return LayVal{}, fmt.Errorf(".rows requires a Buf2D receiver")
		}
		return l.emitLayDimHostVal(view.RowsDim), nil

	case ast.OpCols:
		if len(args) != 0 || !view.Is2D {
			return LayVal{}, fmt.Errorf(".cols requires a Buf2D receiver")
		}
		return l.emitLayDimHostVal(view.ColsDim), nil

	case ast.OpAt:
		if len(args) == 2 && view.Is2D {
			rHost, errR := l.packHostVal(args[0])
			cHost, errC := l.packHostVal(args[1])
			if errR != nil || errC != nil || rHost.HostShape.Kind != KindInt || cHost.HostShape.Kind != KindInt {
				return LayVal{}, fmt.Errorf("Buf2D indexing expects (I32, I32) indices")
			}
			rowsH := l.emitLayDimHostVal(view.RowsDim)
			colsH := l.emitLayDimHostVal(view.ColsDim)
			physID := l.materializeViewToPhysical(view)
			capBuf := LayCapturedBuf{VarName: "_at_buf", BufID: physID, ElemShape: view.ElemShape, Dim: view.Dim}
			rE := astIdent(rHost.HostVar)
			cE := astIdent(cHost.HostVar)
			mE := astIdent(rowsH.HostVar)
			nE := astIdent(colsH.HostVar)
			rowOK := l.prim(ast.OpAnd, l.prim(ast.OpGe, rE, astInt(0)), l.prim(ast.OpLt, rE, mE))
			colOK := l.prim(ast.OpAnd, l.prim(ast.OpGe, cE, astInt(0)), l.prim(ast.OpLt, cE, nE))
			bothOK := l.prim(ast.OpAnd, rowOK, colOK)
			flatIdx := l.prim(ast.OpSelect, bothOK, l.prim(ast.OpAdd, l.prim(ast.OpMul, rE, nE), cE), astInt(-1))
			var inVars []string
			var inShapes []Shape
			seenIn := map[string]bool{}
			for _, hv := range []string{rHost.HostVar, cHost.HostVar, rowsH.HostVar, colsH.HostVar} {
				if !seenIn[hv] {
					seenIn[hv] = true
					inVars = append(inVars, hv)
					inShapes = append(inShapes, ScalarShape(KindInt))
				}
			}
			return l.emitHostExpr(
				l.prim(ast.OpAt, astIdent("_at_buf"), flatIdx),
				inVars,
				inShapes,
				[]LayCapturedBuf{capBuf},
				view.ElemShape,
			), nil
		}
		if len(args) != 1 {
			return LayVal{}, fmt.Errorf("%s takes 1 index argument", ast.FormatReceiverOp(dialect, "Buffer", ast.OpAt))
		}
		idxHost, err := l.packHostVal(args[0])
		if err != nil || idxHost.HostShape.Kind != KindInt {
			return LayVal{}, fmt.Errorf("%s expects i32 index, got %s", ast.FormatReceiverOp(dialect, "Buffer", ast.OpAt), args[0].TypeString())
		}
		physID := l.materializeViewToPhysical(view)
		capBuf := LayCapturedBuf{VarName: "_at_buf", BufID: physID, ElemShape: view.ElemShape, Dim: view.Dim}
		return l.emitHostExpr(
			l.prim(ast.OpAt, astIdent("_at_buf"), astIdent(idxHost.HostVar)),
			[]string{idxHost.HostVar},
			[]Shape{ScalarShape(KindInt)},
			[]LayCapturedBuf{capBuf},
			view.ElemShape,
		), nil

	case ast.OpView:
		if len(args) != 0 {
			return LayVal{}, fmt.Errorf("%s takes 0 arguments", ast.FormatReceiverOp(dialect, "Buffer", ast.OpView))
		}
		return LayVal{Kind: LayValBuf, View: view, IsLazyView: true}, nil

	case ast.OpToBuf:
		if len(args) != 0 {
			return LayVal{}, fmt.Errorf("%s takes 0 arguments", ast.FormatReceiverOp(dialect, "Buffer", ast.OpToBuf))
		}
		physID := l.materializeViewToPhysical(view)
		return LayVal{
			Kind:       LayValBuf,
			IsLazyView: false,
			View: &LayBufView{
				Kind:      LayViewPhysical,
				ElemShape: view.ElemShape,
				Dim:       view.Dim,
				BufID:     physID,
			},
		}, nil

	case ast.OpUnzipToBuf:
		if len(args) != 0 {
			return LayVal{}, fmt.Errorf("%s takes 0 arguments", ast.FormatReceiverOp(dialect, "Buffer", ast.OpUnzipToBuf))
		}
		return l.lowerLayUnzip(view)

	case ast.OpZip:
		if len(args) != 1 {
			return LayVal{}, fmt.Errorf("%s expects 1 Buffer/View argument", ast.FormatReceiverOp(dialect, "Buffer", ast.OpZip))
		}
		otherView, err := args[0].AsBufView()
		if err != nil {
			if view.Dim.Concrete > 0 && args[0].Kind == LayValHost && args[0].HostShape.Kind == KindArray && args[0].HostShape.ArrayLen == view.Dim.Concrete {
				return l.evalPureHostPrimitive(recv, e, op, args)
			}
			return LayVal{}, fmt.Errorf("%s argument must be a Buffer/View, got %s", ast.FormatReceiverOp(dialect, "Buffer", ast.OpZip), args[0].TypeString())
		}
		if !view.Dim.Equal(otherView.Dim) {
			return LayVal{}, fmt.Errorf("%s dimension mismatch (%s vs %s)",
				ast.FormatReceiverOp(dialect, "Buffer", ast.OpZip), view.Dim.Display(), otherView.Dim.Display())
		}
		return LayVal{
			Kind:       LayValBuf,
			IsLazyView: l.isScalaLayPackage(),
			View: &LayBufView{
				Kind:      LayViewZip,
				ElemShape: TupleShape([]Shape{view.ElemShape, otherView.ElemShape}),
				Dim:       view.Dim,
				Left:      view,
				Right:     otherView,
			},
		}, nil

	case ast.OpShift3D:
		return LayVal{}, fmt.Errorf(".lay Buffers require an explicit halo mode (periodic or zero): use %q",
			ast.OpShift3DHalo.Format(dialect))

	case ast.OpShift3DHalo:
		opName := ast.OpShift3DHalo.Format(dialect)
		if len(args) != 3 {
			return LayVal{}, fmt.Errorf("%s expects 3 arguments (dims, delta, haloMode)", opName)
		}
		wantI3 := TupleShape([]Shape{ScalarShape(KindInt), ScalarShape(KindInt), ScalarShape(KindInt)})
		dimsH, err := l.packHostVal(args[0])
		if err != nil || !dimsH.HostShape.Equal(wantI3) {
			return LayVal{}, fmt.Errorf("%s: dims must be { i32. i32. i32 }, got %s", opName, args[0].TypeString())
		}
		deltaH, err := l.packHostVal(args[1])
		if err != nil || !deltaH.HostShape.Equal(wantI3) {
			return LayVal{}, fmt.Errorf("%s: delta must be { i32. i32. i32 }, got %s", opName, args[1].TypeString())
		}
		if args[2].Kind != LayValSymbol || (args[2].Sym != "periodic" && args[2].Sym != "zero") {
			return LayVal{}, fmt.Errorf("%s: halo mode must be periodic or zero, got %s", opName, args[2].TypeString())
		}
		return LayVal{
			Kind:       LayValBuf,
			IsLazyView: l.isScalaLayPackage(),
			View: &LayBufView{
				Kind:         LayViewShift3D,
				ElemShape:    view.ElemShape,
				Dim:          view.Dim,
				Base:         view,
				DimsHostVar:  dimsH.HostVar,
				DeltaHostVar: deltaH.HostVar,
				HaloMode:     args[2].Sym,
			},
		}, nil

	case ast.OpMap:
		if len(args) != 1 || args[0].Kind != LayValQuot || len(args[0].BlockPars) != 1 {
			return LayVal{}, fmt.Errorf("%s expects a 1-parameter block", ast.FormatReceiverOp(dialect, "Buffer", ast.OpMap))
		}
		if dialect == ast.DialectScala && recv.IsLazyView {
			return l.lowerLayViewMap(view, args[0])
		}
		return l.lowerLayCollect([]*LayBufView{view}, args[0])

	case ast.OpWithMap:
		if len(args) != 2 || args[1].Kind != LayValQuot || len(args[1].BlockPars) != 2 {
			return LayVal{}, fmt.Errorf("%s expects a second Buffer and a 2-parameter block", ast.FormatReceiverOp(dialect, "Buffer", ast.OpWithMap))
		}
		otherView, err := args[0].AsBufView()
		if err != nil {
			if view.Dim.Concrete > 0 && args[0].Kind == LayValHost && args[0].HostShape.Kind == KindArray && args[0].HostShape.ArrayLen == view.Dim.Concrete {
				return l.evalPureHostPrimitive(recv, e, op, args)
			}
			return LayVal{}, fmt.Errorf("%s first argument must be a Buffer, got %s", ast.FormatReceiverOp(dialect, "Buffer", ast.OpWithMap), args[0].TypeString())
		}
		if !view.Dim.Equal(otherView.Dim) {
			return LayVal{}, fmt.Errorf("%s dimension mismatch (%s vs %s)",
				ast.FormatReceiverOp(dialect, "Buffer", ast.OpWithMap), view.Dim.Display(), otherView.Dim.Display())
		}
		return l.lowerLayCollect([]*LayBufView{view, otherView}, args[1])

	case ast.OpFoldLeft, ast.OpFold:
		if len(args) != 2 || args[1].Kind != LayValQuot || len(args[1].BlockPars) != 2 {
			return LayVal{}, fmt.Errorf("%s expects an initial host value and a 2-parameter block", ast.FormatReceiverOp(dialect, "Buffer", op))
		}
		if dialect == ast.DialectScala && op == ast.OpFoldLeft && recv.IsLazyView && view.Kind == LayViewIota && view.Dim.Concrete > 0 {
			return l.evalPureHostPrimitive(recv, e, op, args)
		}
		res, injErr := l.lowerLayInject(view, args[0], args[1])
		if injErr != nil && op == ast.OpFoldLeft && view.Dim.Concrete > 0 && view.Dim.Concrete <= 32 {
			// Literal-length `<= 32` unrolled sequential fold runs on the host!
			return l.evalPureHostPrimitive(recv, e, op, args)
		}
		return res, injErr

	case ast.OpScan:
		if dialect == ast.DialectScala && recv.IsLazyView && view.Kind == LayViewIota && view.Dim.Concrete > 0 {
			return l.evalPureHostPrimitive(recv, e, op, args)
		}
		return LayVal{}, fmt.Errorf("%s is only valid on fixed-size register Arr[T, K]", ast.FormatReceiverOp(dialect, "Buffer", op))

	case ast.OpReduce2D:
		opName := ast.OpReduce2D.Format(dialect)
		if len(args) != 3 || args[2].Kind != LayValQuot || len(args[2].BlockPars) != 2 {
			return LayVal{}, fmt.Errorf("%s expects (innerBuf, initVal, 2-parameter block)", ast.FormatReceiverOp(dialect, "Buffer", ast.OpReduce2D))
		}
		innerView, err := args[0].AsBufView()
		if err != nil {
			return LayVal{}, fmt.Errorf("%s first argument must be a Buffer, got %s", opName, args[0].TypeString())
		}
		return l.lowerLayReduce2D(view, innerView, args[1], args[2])

	case ast.OpAdd, ast.OpSub, ast.OpMul, ast.OpDiv, ast.OpMod, ast.OpNeg,
		ast.OpSin, ast.OpCos, ast.OpExp, ast.OpSqrt, ast.OpLn, ast.OpAtan2, ast.OpRsqrt,
		ast.OpToF32, ast.OpToF64, ast.OpToI32, ast.OpFloorI32,
		ast.OpEq, ast.OpNe, ast.OpLt, ast.OpGt, ast.OpLe, ast.OpGe, ast.OpNot, ast.OpAnd, ast.OpOr:
		return LayVal{}, fmt.Errorf("direct elementwise %q on a .lay Buffer (%s) is disallowed so temporary buffers are never hidden; fuse math inside %q",
			label, recv.TypeString(), ast.OpMap.Format(dialect))

	case ast.OpTabulate2D:
		if dialect == ast.DialectScala {
			if len(args) != 2 || args[1].Kind != LayValQuot || len(args[1].BlockPars) != 2 {
				return LayVal{}, fmt.Errorf("tabulate2d expects (cols, 2-parameter block)")
			}
			colsView, err := args[0].AsBufView()
			if err != nil {
				return LayVal{}, fmt.Errorf("tabulate2d argument must be a 1D Buffer/View, got %s", args[0].TypeString())
			}
			var prodDim LayDim
			if view.Dim.Concrete > 0 && colsView.Dim.Concrete > 0 && view.Dim.Concrete <= MaxArrayLen/colsView.Dim.Concrete {
				prod := view.Dim.Concrete * colsView.Dim.Concrete
				prodDim = LayDim{Concrete: prod, Atoms: []string{strconv.Itoa(prod)}}
			} else {
				var atoms []string
				atoms = append(atoms, view.Dim.Atoms...)
				atoms = append(atoms, colsView.Dim.Atoms...)
				prodDim = LayDim{Atoms: atoms}
			}
			gridRow := &LayBufView{
				Kind:      LayViewGrid2DRow,
				ElemShape: view.ElemShape,
				Dim:       prodDim,
				ColsDim:   colsView.Dim,
				Base:      view,
			}
			gridCol := &LayBufView{
				Kind:      LayViewGrid2DCol,
				ElemShape: colsView.ElemShape,
				Dim:       prodDim,
				ColsDim:   colsView.Dim,
				Base:      colsView,
			}
			res, err := l.lowerLayCollect([]*LayBufView{gridRow, gridCol}, args[1])
			if err != nil {
				return LayVal{}, err
			}
			res.View.Is2D = true
			res.View.RowsDim = view.Dim
			res.View.ColsDim = colsView.Dim
			m := l.bufs[res.View.BufID]
			m.Is2D = true
			m.RowsDim = view.Dim
			m.ColsDim = colsView.Dim
			l.bufs[res.View.BufID] = m
			return res, nil
		}
		return LayVal{}, fmt.Errorf("%s.lay primitive %q is not supported on this receiver or with these arguments", formatLayExprPos(e), label)

	case ast.OpLuSolve, ast.OpPcg, ast.OpBicgstab, ast.OpConverge, ast.OpLaySolves, ast.OpLayLoop, ast.OpEvolve:
		return LayVal{}, fmt.Errorf("%s.lay primitive %q is not supported on this receiver or with these arguments", formatLayExprPos(e), label)

	case ast.OpScatterAdd:
		return LayVal{}, fmt.Errorf("%s.lay primitive %q is not supported on this receiver or with these arguments", formatLayExprPos(e), label)
	}

	return LayVal{}, fmt.Errorf("Buffer (%s) does not understand %q", recv.TypeString(), label)
}

func formatLayExprPos(e ast.Expr) string {
	if e.Line > 0 {
		if e.File != "" {
			return fmt.Sprintf("%s:%d:%d: ", e.File, e.Line, e.Col)
		}
		return fmt.Sprintf("line %d:%d: ", e.Line, e.Col)
	}
	return ""
}

func layHostCapParam(hostVar string) string {
	return "_hcap_" + hostVar
}

// extractPlyBlockCaptures rewrites a `.lay` closure `[ :params... | body ]` into a standalone per-thread `.lam`
// `ast.Body` along with its captured outer host variables and read-only physical buffers (rejecting any illegal
// nested `.lay` stage calls inside the per-thread block!).
func (l *layLowerer) extractPlyBlockCaptures(q LayVal, blockPars []string) (
	rewritten ast.Body,
	hostCaps []string,
	hostCapShapes []Shape,
	bufCaps []LayCapturedBuf,
	err error,
) {
	bound := map[string]bool{}
	for _, p := range blockPars {
		bound[p] = true
	}

	seenHostVar := map[string]bool{}
	seenBufID := map[string]string{}

	bindOuterVal := func(origName string, ov LayVal) (string, error) {
		switch ov.Kind {
		case LayValHost:
			cs := DefaultConcreteShape(ov.HostShape)
			cv, cErr := l.coerceHostToConcrete(ov, cs)
			if cErr != nil {
				return "", cErr
			}
			if !seenHostVar[cv.HostVar] {
				seenHostVar[cv.HostVar] = true
				hostCaps = append(hostCaps, cv.HostVar)
				hostCapShapes = append(hostCapShapes, cs)
			}
			return layHostCapParam(cv.HostVar), nil

		case LayValPair:
			if !l.isBufferVal(ov) {
				ph, pErr := l.packHostVal(ov)
				if pErr != nil {
					return "", fmt.Errorf("cannot capture %q (%s) inside a per-thread .lam block", origName, ov.TypeString())
				}
				cs := DefaultConcreteShape(ph.HostShape)
				cv, cErr := l.coerceHostToConcrete(ph, cs)
				if cErr != nil {
					return "", cErr
				}
				if !seenHostVar[cv.HostVar] {
					seenHostVar[cv.HostVar] = true
					hostCaps = append(hostCaps, cv.HostVar)
					hostCapShapes = append(hostCapShapes, cs)
				}
				return layHostCapParam(cv.HostVar), nil
			}
			fallthrough

		case LayValBuf:
			bv, bErr := ov.AsBufView()
			if bErr != nil {
				return "", bErr
			}
			if l.dialect() != ast.DialectScala && bv.Dim.Concrete > 0 && bv.Dim.Concrete <= MaxUnrollTripProduct {
				ph, pErr := l.packHostVal(ov)
				if pErr != nil {
					return "", pErr
				}
				cs := DefaultConcreteShape(ph.HostShape)
				cv, cErr := l.coerceHostToConcrete(ph, cs)
				if cErr != nil {
					return "", cErr
				}
				if !seenHostVar[cv.HostVar] {
					seenHostVar[cv.HostVar] = true
					hostCaps = append(hostCaps, cv.HostVar)
					hostCapShapes = append(hostCapShapes, cs)
				}
				return layHostCapParam(cv.HostVar), nil
			}
			physID := l.materializeViewToPhysical(bv)
			if existing, ok := seenBufID[physID]; ok {
				return existing, nil
			}
			lamVar := "_capbuf_" + physID
			seenBufID[physID] = lamVar
			bufCaps = append(bufCaps, LayCapturedBuf{
				VarName:   lamVar,
				BufID:     physID,
				ElemShape: bv.ElemShape,
				Dim:       bv.Dim,
			})
			return lamVar, nil

		default:
			return "", fmt.Errorf("cannot capture %s (%s) inside a per-thread .lam block", origName, ov.TypeString())
		}
	}

	var rewriteBody func(b ast.Body, localBound map[string]bool) (ast.Body, error)
	var rewriteExpr func(e ast.Expr, localBound map[string]bool) (ast.Expr, error)

	rewriteBody = func(b ast.Body, localBound map[string]bool) (ast.Body, error) {
		inner := make(map[string]bool, len(localBound)+len(b.Temps))
		for k := range localBound {
			inner[k] = true
		}
		for _, t := range b.Temps {
			inner[t] = true
		}
		asgns := make([]ast.AssignStmt, len(b.Assigns))
		for i, a := range b.Assigns {
			ve, err := rewriteExpr(a.Value, inner)
			if err != nil {
				return ast.Body{}, err
			}
			asgns[i] = ast.AssignStmt{
				Var:      a.Var,
				TuplePat: append([]string(nil), a.TuplePat...),
				Value:    ve,
			}
		}
		resE, err := rewriteExpr(b.Result, inner)
		if err != nil {
			return ast.Body{}, err
		}
		return ast.Body{
			Temps:   append([]string(nil), b.Temps...),
			Assigns: asgns,
			Result:  resE,
		}, nil
	}

	var resolveOuterCapturedPath func(expr ast.Expr, localBound map[string]bool) (LayVal, string, bool)
	resolveOuterCapturedPath = func(expr ast.Expr, localBound map[string]bool) (LayVal, string, bool) {
		if expr.Kind == ast.ExprIdent && !expr.IsConst && !localBound[expr.Sym] {
			ov, ok := q.BlockEnv.vars[expr.Sym]
			return ov, expr.Sym, ok
		}
		if expr.Kind == ast.ExprSend && expr.Receiver != nil && len(expr.Args) == 0 {
			eOp := expr.EffectiveOp()
			if eOp == ast.OpTupleProj {
				if parentVal, label, ok := resolveOuterCapturedPath(*expr.Receiver, localBound); ok && parentVal.Kind == LayValPair {
					if sub, err := l.projectLayTuple(parentVal, expr.TupleIdx); err == nil {
						return sub, fmt.Sprintf("%s._%d", label, expr.TupleIdx), true
					}
				}
			}
		}
		return LayVal{}, "", false
	}

	rewriteExpr = func(e ast.Expr, localBound map[string]bool) (ast.Expr, error) {
		switch e.Kind {
		case ast.ExprSelf:
			if !q.BlockEnv.hasSelf {
				return ast.Expr{}, fmt.Errorf("unbound 'self' inside block")
			}
			mapped, err := bindOuterVal("_self", q.BlockEnv.self)
			if err != nil {
				return ast.Expr{}, err
			}
			return astIdent(mapped), nil

		case ast.ExprIdent:
			if e.IsConst || localBound[e.Sym] {
				return e, nil
			}
			ov, ok := q.BlockEnv.vars[e.Sym]
			if !ok {
				return e, nil
			}
			mapped, err := bindOuterVal(e.Sym, ov)
			if err != nil {
				return ast.Expr{}, err
			}
			return astIdent(mapped), nil

		case ast.ExprTuple:
			els := make([]ast.Expr, len(e.Tuple))
			for i, el := range e.Tuple {
				re, err := rewriteExpr(el, localBound)
				if err != nil {
					return ast.Expr{}, err
				}
				els[i] = re
			}
			return ast.Expr{Kind: ast.ExprTuple, Tuple: els}, nil

		case ast.ExprBlock:
			child := make(map[string]bool, len(localBound)+len(e.BlockPars))
			for k := range localBound {
				child[k] = true
			}
			for _, bp := range e.BlockPars {
				child[bp] = true
			}
			rb, err := rewriteBody(*e.BlockBody, child)
			if err != nil {
				return ast.Expr{}, err
			}
			return astBlock(append([]string(nil), e.BlockPars...), rb), nil

		case ast.ExprSend:
			eOp := e.EffectiveOp()
			if ovSelf, labelSelf, okSelf := resolveOuterCapturedPath(e, localBound); okSelf && !l.isBufferVal(ovSelf) {
				mapped, err := bindOuterVal(labelSelf, ovSelf)
				if err != nil {
					return ast.Expr{}, err
				}
				return astIdent(mapped), nil
			}
			// Handle read-only `mat.rows`, `mat.cols`, and 2D gather `mat(i, j)` on captured outer `Buf2D`s!
			if e.SendKind == ast.SendValue && e.Receiver != nil {
				if ov, recvLabel, ok := resolveOuterCapturedPath(*e.Receiver, localBound); ok && ov.Kind == LayValBuf && ov.View != nil && ov.View.Is2D {
					if eOp == ast.OpRows && len(e.Args) == 0 {
						rhv := l.emitLayDimHostVal(ov.View.RowsDim)
						mapped, err := bindOuterVal(recvLabel+".rows", rhv)
						if err != nil {
							return ast.Expr{}, err
						}
						return astIdent(mapped), nil
					}
					if eOp == ast.OpCols && len(e.Args) == 0 {
						chv := l.emitLayDimHostVal(ov.View.ColsDim)
						mapped, err := bindOuterVal(recvLabel+".cols", chv)
						if err != nil {
							return ast.Expr{}, err
						}
						return astIdent(mapped), nil
					}
					if eOp == ast.OpAt && len(e.Args) == 2 {
						rArg, err := rewriteExpr(e.Args[0], localBound)
						if err != nil {
							return ast.Expr{}, err
						}
						cArg, err := rewriteExpr(e.Args[1], localBound)
						if err != nil {
							return ast.Expr{}, err
						}
						bufVar, err := bindOuterVal(recvLabel, ov)
						if err != nil {
							return ast.Expr{}, err
						}
						rowsVar, err := bindOuterVal(recvLabel+".rows", l.emitLayDimHostVal(ov.View.RowsDim))
						if err != nil {
							return ast.Expr{}, err
						}
						colsVar, err := bindOuterVal(recvLabel+".cols", l.emitLayDimHostVal(ov.View.ColsDim))
						if err != nil {
							return ast.Expr{}, err
						}
						rSym := astIdent("_r2d")
						cSym := astIdent("_c2d")
						mSym := astIdent(rowsVar)
						nSym := astIdent(colsVar)
						rowOK := l.prim(ast.OpAnd, l.prim(ast.OpGe, rSym, astInt(0)), l.prim(ast.OpLt, rSym, mSym))
						colOK := l.prim(ast.OpAnd, l.prim(ast.OpGe, cSym, astInt(0)), l.prim(ast.OpLt, cSym, nSym))
						bothOK := l.prim(ast.OpAnd, rowOK, colOK)
						flatIdx := l.prim(ast.OpSelect, bothOK, l.prim(ast.OpAdd, l.prim(ast.OpMul, rSym, nSym), cSym), astInt(-1))
						return l.prim(ast.OpApplyQuot, astBlock(nil, ast.Body{
							Temps: []string{"_r2d", "_c2d"},
							Assigns: []ast.AssignStmt{
								{Var: "_r2d", Value: rArg},
								{Var: "_c2d", Value: cArg},
							},
							Result: l.prim(ast.OpAt, astIdent(bufVar), flatIdx),
						})), nil
					}
				}
			}
			if eOp.IsLayOnly() {
				return ast.Expr{}, fmt.Errorf("per-thread .lam block cannot invoke .lay stage primitive %q (stratification violation)",
					ast.FormatSendLabel(l.dialect(), e))
			}
			if e.SendKind == ast.SendModuleMethod {
				mk := e.TargetModule + "." + e.Selector
				if md, ok := l.modMethods[mk]; ok && md.IsLay {
					return ast.Expr{}, fmt.Errorf("per-thread .lam block cannot invoke .lay stage method %q (stratification violation)", mk)
				}
			}
			out := e.Clone()
			if out.SendKind == ast.SendValue && out.Receiver != nil {
				// Reject `.lay` stage dispatches on captured outer `.lay` buffers, and support `t._1(i)` / `mesh.cells(i)`!
				if ov, recvLabel, ok := resolveOuterCapturedPath(*out.Receiver, localBound); ok && l.isBufferVal(ov) {
					if eOp != ast.OpAt && eOp != ast.OpSize {
						return ast.Expr{}, fmt.Errorf("captured .lay Buffer %q inside a per-thread block only supports read-only %q and %q (got %q)",
							recvLabel, ast.OpAt.Format(l.dialect()), ast.OpSize.Format(l.dialect()), ast.FormatSendLabel(l.dialect(), out))
					}
					mapped, err := bindOuterVal(recvLabel, ov)
					if err != nil {
						return ast.Expr{}, err
					}
					rr := astIdent(mapped)
					out.Receiver = &rr
				} else {
					rr, err := rewriteExpr(*out.Receiver, localBound)
					if err != nil {
						return ast.Expr{}, err
					}
					out.Receiver = &rr
				}
			}
			for i := range out.Args {
				ra, err := rewriteExpr(out.Args[i], localBound)
				if err != nil {
					return ast.Expr{}, err
				}
				out.Args[i] = ra
			}
			return out, nil
		}
		return e, nil
	}

	rb, err := rewriteBody(*q.BlockBody, bound)
	if err != nil {
		return ast.Body{}, nil, nil, nil, err
	}
	return rb, hostCaps, hostCapShapes, bufCaps, nil
}

func buildPlyParamList(
	blockPars []string,
	blockShapes []Shape,
	hostCaps []string,
	hostCapShapes []Shape,
	bufCaps []LayCapturedBuf,
) (names []string, shapes []Shape) {
	names = append(names, blockPars...)
	shapes = append(shapes, blockShapes...)
	for i, hc := range hostCaps {
		names = append(names, layHostCapParam(hc))
		shapes = append(shapes, DefaultConcreteShape(hostCapShapes[i]))
	}
	for _, bc := range bufCaps {
		names = append(names, bc.VarName)
		if bc.Dim.Concrete > 0 {
			shapes = append(shapes, ArrayShape(bc.Dim.Concrete, bc.ElemShape))
		} else {
			shapes = append(shapes, SymbolicArrayShape(bc.Dim.Display(), bc.ElemShape))
		}
	}
	return names, shapes
}

func zipLayBufViews(views []*LayBufView) (*LayBufView, error) {
	if len(views) < 2 {
		return nil, fmt.Errorf("View.zip requires at least 2 views, got %d", len(views))
	}
	dim := views[0].Dim
	for i := 1; i < len(views); i++ {
		if !views[i].Dim.Equal(dim) {
			return nil, fmt.Errorf("View.zip dimension mismatch (%s vs %s)", dim.Display(), views[i].Dim.Display())
		}
	}
	cur := views[len(views)-1]
	for i := len(views) - 2; i >= 0; i-- {
		elSh := PairShape(views[i].ElemShape, cur.ElemShape)
		elSh.TupleArity = len(views) - i
		cur = &LayBufView{
			Kind:      LayViewZip,
			ElemShape: elSh,
			Dim:       dim,
			Left:      views[i],
			Right:     cur,
		}
	}
	return cur, nil
}

func (l *layLowerer) lowerLayViewZip(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	_ = e
	k := 1 + len(args)
	if k < 2 || k > 16 {
		return LayVal{}, fmt.Errorf("View.zip requires between 2 and 16 1D Buffer/View arguments, got %d", k)
	}
	views := make([]*LayBufView, k)
	v0, err := recv.AsBufView()
	if err != nil || v0.Is2D {
		return LayVal{}, fmt.Errorf("View.zip argument 1 must be a 1D Buffer/View, got %s", recv.TypeString())
	}
	views[0] = v0
	for i, av := range args {
		vi, err := av.AsBufView()
		if err != nil || vi.Is2D {
			return LayVal{}, fmt.Errorf("View.zip argument %d must be a 1D Buffer/View, got %s", i+2, av.TypeString())
		}
		views[1+i] = vi
	}
	zipped, err := zipLayBufViews(views)
	if err != nil {
		return LayVal{}, err
	}
	return LayVal{
		Kind:       LayValBuf,
		IsLazyView: true,
		View:       zipped,
	}, nil
}

func (l *layLowerer) lowerLayMultiViewMap(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	_ = e
	k := len(args)
	if k < 2 || k > 16 {
		return LayVal{}, fmt.Errorf("View.map requires between 2 and 16 1D Buffer/View arguments and 1 closure, got %d views", k)
	}
	q := args[k-1]
	if q.Kind != LayValQuot || len(q.BlockPars) != 1 {
		return LayVal{}, fmt.Errorf("View.map expects a 1-parameter (untupled) closure")
	}
	views := make([]*LayBufView, k)
	v0, err := recv.AsBufView()
	if err != nil || v0.Is2D {
		return LayVal{}, fmt.Errorf("View.map argument 1 must be a 1D Buffer/View, got %s", recv.TypeString())
	}
	views[0] = v0
	for i := 0; i < k-1; i++ {
		vi, err := args[i].AsBufView()
		if err != nil || vi.Is2D {
			return LayVal{}, fmt.Errorf("View.map argument %d must be a 1D Buffer/View, got %s", i+2, args[i].TypeString())
		}
		views[1+i] = vi
	}
	zipped, err := zipLayBufViews(views)
	if err != nil {
		return LayVal{}, err
	}
	return l.lowerLayViewMap(zipped, q)
}

func (l *layLowerer) lowerLayStencil6(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	_ = e
	if len(args) != 2 {
		return LayVal{}, fmt.Errorf("stencil6 expects 2 arguments (dims, halo), got %d", len(args))
	}
	view, err := recv.AsBufView()
	if err != nil || view.Is2D {
		return LayVal{}, fmt.Errorf("stencil6 requires a 1D Buffer/View receiver, got %s", recv.TypeString())
	}
	wantI3 := TupleShape([]Shape{ScalarShape(KindInt), ScalarShape(KindInt), ScalarShape(KindInt)})
	dimsH, err := l.packHostVal(args[0])
	if err != nil || !dimsH.HostShape.Equal(wantI3) {
		return LayVal{}, fmt.Errorf("stencil6: dims must be (I32, I32, I32), got %s", args[0].TypeString())
	}
	if args[1].Kind != LayValSymbol || (args[1].Sym != "periodic" && args[1].Sym != "zero") {
		return LayVal{}, fmt.Errorf("stencil6: halo mode must be Halo.Periodic or Halo.Zero, got %s", args[1].TypeString())
	}
	deltas := [6][3]int{
		{-1, 0, 0},
		{1, 0, 0},
		{0, -1, 0},
		{0, 1, 0},
		{0, 0, -1},
		{0, 0, 1},
	}
	views := make([]*LayBufView, 7)
	views[0] = view
	for i, d := range deltas {
		dh := l.emitHostExpr(
			ast.Expr{Kind: ast.ExprTuple, Tuple: []ast.Expr{astInt(d[0]), astInt(d[1]), astInt(d[2])}},
			nil, nil, nil, wantI3,
		)
		views[1+i] = &LayBufView{
			Kind:         LayViewShift3D,
			ElemShape:    view.ElemShape,
			Dim:          view.Dim,
			Base:         view,
			DimsHostVar:  dimsH.HostVar,
			DeltaHostVar: dh.HostVar,
			HaloMode:     args[1].Sym,
		}
	}
	zipped, err := zipLayBufViews(views)
	if err != nil {
		return LayVal{}, err
	}
	pat := []string{"_st6_c", "_st6_xm", "_st6_xp", "_st6_ym", "_st6_yp", "_st6_zm", "_st6_zp"}
	var ctorSel strings.Builder
	var ctorKws []string
	ctorArgs := make([]ast.Expr, 7)
	for i, fn := range ast.BuiltinStencil6FieldNames {
		kw := fn + ":"
		ctorSel.WriteString(kw)
		ctorKws = append(ctorKws, kw)
		ctorArgs[i] = astIdent(pat[i])
	}
	st6R := astIdent("Stencil6")
	ctorExpr := ast.Expr{
		Kind:        ast.ExprSend,
		Receiver:    &st6R,
		Selector:    ctorSel.String(),
		Keywords:    ctorKws,
		Args:        ctorArgs,
		SendKind:    ast.SendShapeCtor,
		TargetShape: "Stencil6",
	}
	mapBody := ast.Body{
		Temps:   append([]string(nil), pat...),
		Assigns: []ast.AssignStmt{{TuplePat: pat, StrictTupleArity: true, Value: astIdent("_st6_tup")}},
		Result:  ctorExpr,
	}
	q := LayVal{
		Kind:      LayValQuot,
		BlockPars: []string{"_st6_tup"},
		BlockBody: &mapBody,
		BlockEnv:  &layEnv{vars: map[string]LayVal{}},
	}
	return l.lowerLayViewMap(zipped, q)
}

func (l *layLowerer) lowerLayToBufs(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	_ = e
	if len(args) >= 1 {
		k := 1 + len(args)
		if k < 2 || k > 8 {
			return LayVal{}, fmt.Errorf("View.toBufs requires between 2 and 8 1D Buffer/View arguments, got %d", k)
		}
		views := make([]*LayBufView, k)
		v0, err := recv.AsBufView()
		if err != nil || v0.Is2D {
			return LayVal{}, fmt.Errorf("View.toBufs argument 1 must be a 1D Buffer/View, got %s", recv.TypeString())
		}
		views[0] = v0
		for i, av := range args {
			vi, err := av.AsBufView()
			if err != nil || vi.Is2D {
				return LayVal{}, fmt.Errorf("View.toBufs argument %d must be a 1D Buffer/View, got %s", i+2, av.TypeString())
			}
			views[1+i] = vi
		}
		zipped, err := zipLayBufViews(views)
		if err != nil {
			return LayVal{}, err
		}
		return l.lowerLayUnzip(zipped)
	}

	if recv.Kind == LayValPair {
		arity := layPairTupleArity(recv)
		if arity < 2 || arity > 8 {
			return LayVal{}, fmt.Errorf("toBufs requires tuple arity 2..8, got %d", arity)
		}
		cur := recv
		for step := 0; step < arity; step++ {
			var leaf LayVal
			if step < arity-1 && cur.Kind == LayValPair {
				leaf = *cur.Left
				cur = *cur.Right
			} else {
				leaf = cur
			}
			bv, err := leaf.AsBufView()
			if err != nil || bv.Is2D {
				return LayVal{}, fmt.Errorf("toBufs tuple element %d must be a 1D Buffer/View, got %s", step+1, leaf.TypeString())
			}
		}
		zipped, err := recv.AsBufView()
		if err != nil {
			return LayVal{}, err
		}
		return l.lowerLayUnzip(zipped)
	}

	if recv.Kind == LayValBuf && recv.View != nil && !recv.View.Is2D {
		el := DefaultConcreteShape(recv.View.ElemShape)
		if el.Kind == KindArray && el.ArrayLen >= 2 && el.ArrayLen <= 8 {
			elems := make([]ast.Expr, el.ArrayLen)
			for i := 0; i < el.ArrayLen; i++ {
				elems[i] = l.prim(ast.OpAt, astIdent("_tb_arr"), astInt(i))
			}
			mapBody := ast.Body{
				Result: ast.Expr{Kind: ast.ExprTuple, Tuple: elems},
			}
			q := LayVal{
				Kind:      LayValQuot,
				BlockPars: []string{"_tb_arr"},
				BlockBody: &mapBody,
				BlockEnv:  &layEnv{vars: map[string]LayVal{}},
			}
			mapped, err := l.lowerLayViewMap(recv.View, q)
			if err != nil {
				return LayVal{}, err
			}
			return l.lowerLayUnzip(mapped.View)
		}
		if el.Kind == KindPair {
			return l.lowerLayUnzip(recv.View)
		}
	}

	return LayVal{}, fmt.Errorf("toBufs requires a 2..8-tuple of 1D Views/Bufs, View[Arr[T, K], N] (2 <= K <= 8), or View[(T1..Tk), N], got %s", recv.TypeString())
}

func (l *layLowerer) lowerLayViewMap(view *LayBufView, q LayVal) (LayVal, error) {
	l.recordClosure([]*LayBufView{view}, q)
	plyBody, hostCaps, hostCapShapes, bufCaps, err := l.extractPlyBlockCaptures(q, q.BlockPars)
	if err != nil {
		return LayVal{}, err
	}
	mapPar := q.BlockPars[0]
	if p := extractFusedZeroDRAMView(view, &l.viewFuseSeq); p.hasMap {
		view = p.baseView
		plyBody = prependPipelineToBody(mapPar, p.parName, p.body, plyBody, &l.viewFuseSeq)
		mapPar = p.parName
		hostCaps, hostCapShapes, bufCaps = mergeViewCaptures(
			p.hostCaps, p.hostCapShapes, p.bufCaps,
			hostCaps, hostCapShapes, bufCaps,
		)
	}
	inShape := DefaultConcreteShape(view.ElemShape)
	peNames, peShapes := buildPlyParamList([]string{mapPar}, []Shape{inShape}, hostCaps, hostCapShapes, bufCaps)
	peRes, err := PartialEvalBody(l.corpus, plyBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   false,
		ForbidRuntimeBufferLoops: true,
		OpaqueMethods:            l.peOpaqueMethods(),
	})
	if err != nil {
		return LayVal{}, err
	}
	outElem := DefaultConcreteShape(peRes.OutShape)
	if !IsLayValueShape(l.shapeMap, outElem) {
		return LayVal{}, fmt.Errorf("View.map block must return a per-thread value type, got %s", outElem.String())
	}
	return LayVal{
		Kind:       LayValBuf,
		IsLazyView: true,
		View: &LayBufView{
			Kind:         LayViewMap,
			ElemShape:    outElem,
			Dim:          view.Dim,
			Base:         view,
			MapPar:       mapPar,
			MapBody:      peRes.Body,
			MapHostCaps:  hostCaps,
			MapCapShapes: hostCapShapes,
			MapBufCaps:   bufCaps,
		},
	}, nil
}

func (l *layLowerer) lowerLayUnzip(view *LayBufView) (LayVal, error) {
	el := DefaultConcreteShape(view.ElemShape)
	if el.Kind != KindPair {
		return LayVal{}, fmt.Errorf("unzipToBuf requires a View over a 2..8-element tuple, got %s", el.String())
	}
	arity := EffectiveTupleArity(el)
	if arity < 2 || arity > 8 {
		return LayVal{}, fmt.Errorf("unzipToBuf requires tuple arity 2..8, got %d", arity)
	}
	elemShapes := make([]Shape, arity)
	bufIDs := make([]string, arity)
	for i := 0; i < arity; i++ {
		es, err := ProjectTupleShape(el, i+1)
		if err != nil {
			return LayVal{}, err
		}
		es = DefaultConcreteShape(es)
		if !IsLayValueShape(l.shapeMap, es) {
			return LayVal{}, fmt.Errorf("unzipToBuf element %d must be a per-thread value type, got %s", i+1, es.String())
		}
		elemShapes[i] = es
		bufIDs[i] = l.freshBuf(es, view.Dim, false, false)
	}
	l.appendStmt(LayStmt{
		Kind:            LayStmtUnzip,
		SrcView:         view,
		UnzipBufIDs:     bufIDs,
		UnzipElemShapes: elemShapes,
		OutDim:          view.Dim,
	})
	cur := LayVal{
		Kind:       LayValBuf,
		IsLazyView: false,
		View: &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: elemShapes[arity-1],
			Dim:       view.Dim,
			BufID:     bufIDs[arity-1],
		},
	}
	for i := arity - 2; i >= 0; i-- {
		lhs := LayVal{
			Kind:       LayValBuf,
			IsLazyView: false,
			View: &LayBufView{
				Kind:      LayViewPhysical,
				ElemShape: elemShapes[i],
				Dim:       view.Dim,
				BufID:     bufIDs[i],
			},
		}
		lv, rv := lhs, cur
		cur = LayVal{
			Kind:       LayValPair,
			Left:       &lv,
			Right:      &rv,
			TupleArity: arity - i,
		}
	}
	return cur, nil
}

func (l *layLowerer) lowerLayCollect(views []*LayBufView, q LayVal) (LayVal, error) {
	l.recordClosure(views, q)
	plyBody, hostCaps, hostCapShapes, bufCaps, err := l.extractPlyBlockCaptures(q, q.BlockPars)
	if err != nil {
		return LayVal{}, err
	}
	blockPars := append([]string(nil), q.BlockPars...)
	if !l.forAD {
		fusedViews := make([]*LayBufView, len(views))
		for j, vw := range views {
			p := extractFusedZeroDRAMView(vw, &l.viewFuseSeq)
			fusedViews[j] = p.baseView
			if p.hasMap {
				plyBody = prependPipelineToBody(blockPars[j], p.parName, p.body, plyBody, &l.viewFuseSeq)
				blockPars[j] = p.parName
				hostCaps, hostCapShapes, bufCaps = mergeViewCaptures(
					p.hostCaps, p.hostCapShapes, p.bufCaps,
					hostCaps, hostCapShapes, bufCaps,
				)
			}
		}
		views = fusedViews
	}
	parShapes := make([]Shape, len(views))
	for i, v := range views {
		parShapes[i] = DefaultConcreteShape(v.ElemShape)
	}
	peNames, peShapes := buildPlyParamList(blockPars, parShapes, hostCaps, hostCapShapes, bufCaps)
	peRes, err := PartialEvalBody(l.corpus, plyBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   false,
		ForbidRuntimeBufferLoops: true,
		OpaqueMethods:            l.peOpaqueMethods(),
	})
	if err != nil {
		return LayVal{}, err
	}
	outElem := DefaultConcreteShape(peRes.OutShape)
	if !IsLayValueShape(l.shapeMap, outElem) {
		return LayVal{}, fmt.Errorf("%s block must return a per-thread value type, got %s",
			ast.FormatReceiverOp(l.dialect(), "Buffer", ast.OpMap), outElem.String())
	}
	outID := l.freshBuf(outElem, views[0].Dim, false, false)
	l.appendStmt(LayStmt{
		Kind:          LayStmtCollect,
		Views:         views,
		BlockPars:     blockPars,
		PlyBody:       plyBody,
		HostCaps:      hostCaps,
		HostCapShapes: hostCapShapes,
		BufCaps:       bufCaps,
		OutBufID:      outID,
		OutElemShape:  outElem,
		OutDim:        views[0].Dim,
	})
	return LayVal{
		Kind: LayValBuf,
		View: &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: outElem,
			Dim:       views[0].Dim,
			BufID:     outID,
		},
	}, nil
}

func (l *layLowerer) lowerLayInject(view *LayBufView, initVal LayVal, q LayVal) (LayVal, error) {
	l.recordClosure([]*LayBufView{view}, q)
	foldRecvOp := ast.FormatReceiverOp(l.dialect(), "Buffer", ast.OpFoldLeft)
	initHost, err := l.packHostVal(initVal)
	if err != nil {
		return LayVal{}, fmt.Errorf("%s initial accumulator must be a host scalar/value, got %s", foldRecvOp, initVal.TypeString())
	}
	plyBody, hostCaps, hostCapShapes, bufCaps, err := l.extractPlyBlockCaptures(q, q.BlockPars)
	if err != nil {
		return LayVal{}, err
	}

	// Probe `.lam` PartialEvalBody with `initHost.HostShape` (concrete-defaulted or unified with block output so `0.0` + `f64` works!):
	elemConcrete := DefaultConcreteShape(view.ElemShape)
	accTry := DefaultConcreteShape(initHost.HostShape)
	if shapeHasPolyLit(initHost.HostShape) {
		peNames, peShapes := buildPlyParamList(q.BlockPars, []Shape{accTry, elemConcrete}, hostCaps, hostCapShapes, bufCaps)
		if _, err32 := PartialEvalBody(l.corpus, plyBody, false, Shape{}, peNames, peShapes, PEOptions{ReturnShape: &accTry, ForbidRuntimeBufferLoops: true, OpaqueMethods: l.peOpaqueMethods()}); err32 != nil {
			if acc64, errCast := CastShapeFloatPrecDialect(l.dialect(), l.shapeMap, initHost.HostShape, true, true); errCast == nil {
				peNames64, peShapes64 := buildPlyParamList(q.BlockPars, []Shape{acc64, elemConcrete}, hostCaps, hostCapShapes, bufCaps)
				if _, err64 := PartialEvalBody(l.corpus, plyBody, false, Shape{}, peNames64, peShapes64, PEOptions{ReturnShape: &acc64, ForbidRuntimeBufferLoops: true, OpaqueMethods: l.peOpaqueMethods()}); err64 == nil {
					accTry = acc64
				}
			}
		}
	}

	initCoerced, err := l.coerceHostToConcrete(initHost, accTry)
	if err != nil {
		return LayVal{}, fmt.Errorf("%s init value: %w", foldRecvOp, err)
	}

	var extraCapNames []string
	var extraCapShapes []Shape
	for i, hc := range hostCaps {
		extraCapNames = append(extraCapNames, layHostCapParam(hc))
		extraCapShapes = append(extraCapShapes, DefaultConcreteShape(hostCapShapes[i]))
	}
	for _, bc := range bufCaps {
		extraCapNames = append(extraCapNames, bc.VarName)
		if bc.Dim.Concrete > 0 {
			extraCapShapes = append(extraCapShapes, ArrayShape(bc.Dim.Concrete, bc.ElemShape))
		} else {
			extraCapShapes = append(extraCapShapes, SymbolicArrayShape(bc.Dim.Display(), bc.ElemShape))
		}
	}

	foldPlan, err := AnalyzeLayAssociativeFold(
		l.corpus,
		accTry,
		elemConcrete,
		q.BlockPars[0],
		q.BlockPars[1],
		plyBody,
		extraCapNames,
		extraCapShapes,
	)
	if err != nil {
		return LayVal{}, err
	}

	outHost := l.freshHostVar(accTry)
	l.appendStmt(LayStmt{
		Kind:          LayStmtInject,
		Views:         []*LayBufView{view},
		BlockPars:     append([]string(nil), q.BlockPars...),
		PlyBody:       plyBody,
		HostCaps:      hostCaps,
		HostCapShapes: hostCapShapes,
		BufCaps:       bufCaps,
		FoldPlan:      foldPlan,
		InitHostVar:   initCoerced.HostVar,
		AccShape:      accTry,
		OutHostVar:    outHost,
		OutHostShape:  accTry,
		OutDim:        view.Dim,
	})
	return LayVal{Kind: LayValHost, HostVar: outHost, HostShape: accTry}, nil
}

func shapeHasPolyLit(s Shape) bool {
	switch s.Kind {
	case KindFloatLit:
		return true
	case KindPair:
		return shapeHasPolyLit(*s.Left) || shapeHasPolyLit(*s.Right)
	case KindShape:
		if s.ShapePrec == "poly" {
			return true
		}
		for _, sl := range s.SlotShapes {
			if shapeHasPolyLit(sl) {
				return true
			}
		}
	case KindArray:
		return s.Elem != nil && shapeHasPolyLit(*s.Elem)
	}
	return false
}

func (l *layLowerer) lowerLayReduce2D(outerView, innerView *LayBufView, initVal LayVal, q LayVal) (LayVal, error) {
	l.recordClosure([]*LayBufView{outerView, innerView}, q)
	redOpName := ast.OpReduce2D.Format(l.dialect())
	initHost, err := l.packHostVal(initVal)
	if err != nil {
		return LayVal{}, fmt.Errorf("%s init value must be a per-thread value shape, got %s", redOpName, initVal.TypeString())
	}
	plyBody, hostCaps, hostCapShapes, bufCaps, err := l.extractPlyBlockCaptures(q, q.BlockPars)
	if err != nil {
		return LayVal{}, err
	}
	blockPars := append([]string(nil), q.BlockPars...)
	if !l.forAD {
		if pOuter := extractFusedZeroDRAMView(outerView, &l.viewFuseSeq); pOuter.hasMap {
			outerView = pOuter.baseView
			plyBody = prependPipelineToBody(blockPars[0], pOuter.parName, pOuter.body, plyBody, &l.viewFuseSeq)
			blockPars[0] = pOuter.parName
			hostCaps, hostCapShapes, bufCaps = mergeViewCaptures(
				pOuter.hostCaps, pOuter.hostCapShapes, pOuter.bufCaps,
				hostCaps, hostCapShapes, bufCaps,
			)
		}
		if pInner := extractFusedZeroDRAMView(innerView, &l.viewFuseSeq); pInner.hasMap {
			innerView = pInner.baseView
			plyBody = prependPipelineToBody(blockPars[1], pInner.parName, pInner.body, plyBody, &l.viewFuseSeq)
			blockPars[1] = pInner.parName
			hostCaps, hostCapShapes, bufCaps = mergeViewCaptures(
				pInner.hostCaps, pInner.hostCapShapes, pInner.bufCaps,
				hostCaps, hostCapShapes, bufCaps,
			)
		}
	}
	outerElem := DefaultConcreteShape(outerView.ElemShape)
	innerElem := DefaultConcreteShape(innerView.ElemShape)
	peNames, peShapes := buildPlyParamList(blockPars, []Shape{outerElem, innerElem}, hostCaps, hostCapShapes, bufCaps)
	peRes, err := PartialEvalBody(l.corpus, plyBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   false,
		ForbidRuntimeBufferLoops: true,
		OpaqueMethods:            l.peOpaqueMethods(),
	})
	if err != nil {
		return LayVal{}, fmt.Errorf("in %s block: %w", redOpName, err)
	}
	uAcc, ok := UnifyShapes(initHost.HostShape, peRes.OutShape)
	if !ok {
		return LayVal{}, fmt.Errorf("%s init type %s does not match block return type %s",
			redOpName, initHost.HostShape.String(), peRes.OutShape.String())
	}
	accConcrete := DefaultConcreteShape(uAcc)
	if !IsLayValueShape(l.shapeMap, accConcrete) {
		return LayVal{}, fmt.Errorf("%s accumulator must be a per-thread value scalar, struct, tuple, or Arr (got %s)",
			redOpName, accConcrete.String())
	}
	initCoerced, err := l.coerceHostToConcrete(initHost, accConcrete)
	if err != nil {
		return LayVal{}, err
	}

	outID := l.freshBuf(accConcrete, outerView.Dim, false, false)
	l.appendStmt(LayStmt{
		Kind:          LayStmtReduce2D,
		OuterView:     outerView,
		InnerView:     innerView,
		BlockPars:     blockPars,
		PlyBody:       plyBody,
		HostCaps:      hostCaps,
		HostCapShapes: hostCapShapes,
		BufCaps:       bufCaps,
		InitHostVar:   initCoerced.HostVar,
		AccShape:      accConcrete,
		OutBufID:      outID,
		OutElemShape:  accConcrete,
		OutDim:        outerView.Dim,
	})
	return LayVal{
		Kind: LayValBuf,
		View: &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: accConcrete,
			Dim:       outerView.Dim,
			BufID:     outID,
		},
	}, nil
}

// armsLaunchStage lowers exprs on trial and reports whether any of them emits
// a stage (anything but a host statement). The lowerer is restored afterwards,
// so the trial leaves no statements, buffers or names behind. A trial that
// fails reports false, and the normal path reports the error.
func (l *layLowerer) armsLaunchStage(exprs []ast.Expr, env *layEnv) bool {
	mayLaunch := false
	for _, a := range exprs {
		if exprMayLaunchStage(a) {
			mayLaunch = true
		}
	}
	if !mayLaunch {
		return false
	}
	saved := *l
	saved.bufs = make(map[string]LayBufMeta, len(l.bufs))
	for k, v := range l.bufs {
		saved.bufs[k] = v
	}
	saved.hostShapes = make(map[string]Shape, len(l.hostShapes))
	for k, v := range l.hostShapes {
		saved.hostShapes[k] = v
	}
	saved.dimHostVars = make(map[string]string, len(l.dimHostVars))
	for k, v := range l.dimHostVars {
		saved.dimHostVars[k] = v
	}
	saved.usedABINames = make(map[string]bool, len(l.usedABINames))
	for k, v := range l.usedABINames {
		saved.usedABINames[k] = v
	}
	saved.stmts = append([]LayStmt(nil), l.stmts...)
	saved.closures = append([]LayClosureRecord(nil), l.closures...)
	saved.methodStack = append([]string(nil), l.methodStack...)
	saved.bufOrder = append([]string(nil), l.bufOrder...)
	saved.allInputLeafIDs = append([]string(nil), l.allInputLeafIDs...)
	defer func() { *l = saved }()

	l.stmts = nil
	for _, a := range exprs {
		if _, err := l.evalExpr(a, env.clone()); err != nil {
			return false
		}
	}
	for _, st := range l.stmts {
		if st.Kind != LayStmtHost {
			return true
		}
	}
	return false
}

// exprMayLaunchStage is a cheap syntactic filter for armsLaunchStage: false
// means e certainly launches no stage. It is true for a stage primitive or any
// call that isn't a built-in (module functions, methods, field reads), whose
// bodies it doesn't follow.
func exprMayLaunchStage(e ast.Expr) bool {
	switch e.Kind {
	case ast.ExprTuple:
		for _, el := range e.Tuple {
			if exprMayLaunchStage(el) {
				return true
			}
		}
	case ast.ExprBlock:
		if e.BlockBody != nil {
			for _, a := range e.BlockBody.Assigns {
				if exprMayLaunchStage(a.Value) {
					return true
				}
			}
			return exprMayLaunchStage(e.BlockBody.Result)
		}
	case ast.ExprSend:
		op := e.EffectiveOp()
		if op.IsLayOnly() || op == ast.OpNone || e.SendKind == ast.SendModuleMethod {
			return true
		}
		if e.Receiver != nil && exprMayLaunchStage(*e.Receiver) {
			return true
		}
		for _, a := range e.Args {
			if exprMayLaunchStage(a) {
				return true
			}
		}
	}
	return false
}

func (l *layLowerer) lowerLayIf(condHostVar string, tb, fb LayVal) (LayVal, error) {
	parentStmts := l.stmts

	l.stmts = nil
	thenVal, err := l.evalBody(*tb.BlockBody, tb.BlockEnv)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, err
	}
	thenStmts := l.stmts

	l.stmts = nil
	elseVal, err := l.evalBody(*fb.BlockBody, fb.BlockEnv)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, err
	}
	elseStmts := l.stmts
	l.stmts = parentStmts

	ifOpName := ast.OpIf.Format(l.dialect())
	var slots []LayBranchSlot
	var mergeVals func(tv, ev LayVal) (LayVal, error)
	mergeVals = func(tv, ev LayVal) (LayVal, error) {
		if l.dialect() == ast.DialectScala && tv.Kind == LayValPair && ev.Kind == LayValPair {
			if !l.canPackAsHostVal(tv) || !l.canPackAsHostVal(ev) {
				ml, err := mergeVals(*tv.Left, *ev.Left)
				if err != nil {
					return LayVal{}, err
				}
				mr, err := mergeVals(*tv.Right, *ev.Right)
				if err != nil {
					return LayVal{}, err
				}
				return LayVal{Kind: LayValPair, Left: &ml, Right: &mr, TupleArity: tv.TupleArity}, nil
			}
		}
		if l.isBufferVal(tv) && l.isBufferVal(ev) {
			tView, errT := tv.AsBufView()
			if errT != nil {
				return LayVal{}, errT
			}
			eView, errE := ev.AsBufView()
			if errE != nil {
				return LayVal{}, errE
			}
			if !tView.Dim.Equal(eView.Dim) {
				return LayVal{}, fmt.Errorf("%s branch buffer dimension mismatch (%s vs %s)",
					ifOpName, tView.Dim.Display(), eView.Dim.Display())
			}
			uElem, ok := UnifyShapes(tView.ElemShape, eView.ElemShape)
			if !ok {
				return LayVal{}, fmt.Errorf("%s branch buffer element type mismatch (%s vs %s)",
					ifOpName, tView.ElemShape.String(), eView.ElemShape.String())
			}
			uElem = DefaultConcreteShape(uElem)

			saved := l.stmts
			l.stmts = thenStmts
			tPhys := l.materializeViewToPhysical(tView)
			thenStmts = l.stmts

			l.stmts = elseStmts
			ePhys := l.materializeViewToPhysical(eView)
			elseStmts = l.stmts
			l.stmts = saved

			outID := l.freshBuf(uElem, tView.Dim, false, false)
			slots = append(slots, LayBranchSlot{
				IsBuf:     true,
				ElemShape: uElem,
				Dim:       tView.Dim,
				ThenID:    tPhys,
				ElseID:    ePhys,
				OutID:     outID,
			})
			outVw := &LayBufView{
				Kind:      LayViewPhysical,
				ElemShape: uElem,
				Dim:       tView.Dim,
				BufID:     outID,
			}
			if tView.Is2D && eView.Is2D {
				outVw.Is2D = true
				outVw.RowsDim = tView.RowsDim
				outVw.ColsDim = tView.ColsDim
			}
			return LayVal{
				Kind: LayValBuf,
				View: outVw,
			}, nil
		}

		if tv.Kind == LayValContainer && ev.Kind == LayValContainer {
			if tv.ShapeName != ev.ShapeName || len(tv.Fields) != len(ev.Fields) {
				return LayVal{}, fmt.Errorf("%s branch container mismatch (%s vs %s)", ifOpName, tv.TypeString(), ev.TypeString())
			}
			for i := range tv.TypeArgs {
				if !tv.TypeArgs[i].Equal(ev.TypeArgs[i]) {
					return LayVal{}, fmt.Errorf("%s branch container %s dimension mismatch (%s vs %s)",
						ifOpName, tv.ShapeName, tv.TypeArgs[i].Display(), ev.TypeArgs[i].Display())
				}
			}
			flds := make([]LayVal, len(tv.Fields))
			for i := range tv.Fields {
				mf, err := mergeVals(tv.Fields[i], ev.Fields[i])
				if err != nil {
					return LayVal{}, err
				}
				flds[i] = mf
			}
			out := tv
			out.Fields = flds
			return out, nil
		}

		if tv.Kind == LayValPair && ev.Kind == LayValPair && !l.isBufferVal(tv) && !l.isBufferVal(ev) {
			if !l.canPackAsHostVal(tv) || !l.canPackAsHostVal(ev) {
				ml, err := mergeVals(*tv.Left, *ev.Left)
				if err != nil {
					return LayVal{}, err
				}
				mr, err := mergeVals(*tv.Right, *ev.Right)
				if err != nil {
					return LayVal{}, err
				}
				return LayVal{Kind: LayValPair, Left: &ml, Right: &mr, TupleArity: tv.TupleArity}, nil
			}
		}

		// Both must be host values:
		saved := l.stmts
		l.stmts = thenStmts
		th, errT := l.packHostVal(tv)
		thenStmts = l.stmts
		l.stmts = elseStmts
		eh, errE := l.packHostVal(ev)
		elseStmts = l.stmts
		l.stmts = saved
		if errT != nil || errE != nil {
			return LayVal{}, fmt.Errorf("%s branch type mismatch (%s vs %s)", ifOpName, tv.TypeString(), ev.TypeString())
		}
		uSh, ok := UnifyShapes(th.HostShape, eh.HostShape)
		if !ok {
			return LayVal{}, fmt.Errorf("%s branch type mismatch (%s vs %s)", ifOpName, th.HostShape.String(), eh.HostShape.String())
		}
		uSh = DefaultConcreteShape(uSh)

		l.stmts = thenStmts
		thC, err := l.coerceHostToConcrete(th, uSh)
		thenStmts = l.stmts
		if err != nil {
			l.stmts = saved
			return LayVal{}, err
		}
		l.stmts = elseStmts
		ehC, err := l.coerceHostToConcrete(eh, uSh)
		elseStmts = l.stmts
		l.stmts = saved
		if err != nil {
			return LayVal{}, err
		}

		outHV := l.freshHostVar(uSh)
		slots = append(slots, LayBranchSlot{
			IsBuf:     false,
			HostShape: uSh,
			ThenID:    thC.HostVar,
			ElseID:    ehC.HostVar,
			OutID:     outHV,
		})
		return LayVal{Kind: LayValHost, HostVar: outHV, HostShape: uSh}, nil
	}

	merged, err := mergeVals(thenVal, elseVal)
	if err != nil {
		return LayVal{}, err
	}
	l.appendStmt(LayStmt{
		Kind:        LayStmtIf,
		CondHostVar: condHostVar,
		ThenStmts:   thenStmts,
		ElseStmts:   elseStmts,
		BranchSlots: slots,
	})
	return merged, nil
}

func (l *layLowerer) canPackAsHostVal(v LayVal) bool {
	switch v.Kind {
	case LayValHost:
		return true
	case LayValBuf:
		return l.dialect() != ast.DialectScala && v.View != nil && v.View.Dim.Concrete > 0
	case LayValPair:
		return l.canPackAsHostVal(*v.Left) && l.canPackAsHostVal(*v.Right)
	}
	return false
}

func intExactSqrt(n int) (int, bool) {
	if n < 0 {
		return 0, false
	}
	r := 0
	for (r+1)*(r+1) <= n {
		r++
	}
	return r, r*r == n
}

func laySquareRootDim(d LayDim) (LayDim, bool) {
	if d.Concrete == 0 && len(d.Atoms) == 0 {
		return LayDim{Concrete: 0}, true
	}
	if d.Concrete > 0 && len(d.Atoms) <= 1 {
		if r, ok := intExactSqrt(d.Concrete); ok {
			return LayDim{Concrete: r, Atoms: []string{strconv.Itoa(r)}}, true
		}
		return LayDim{}, false
	}
	if len(d.Atoms) == 0 {
		return LayDim{}, false
	}
	numProd := 1
	symOrder := []string{}
	symCount := map[string]int{}
	for _, a := range d.Atoms {
		if n, err := strconv.Atoi(a); err == nil {
			if n < 0 {
				return LayDim{}, false
			}
			numProd *= n
		} else {
			if symCount[a] == 0 {
				symOrder = append(symOrder, a)
			}
			symCount[a]++
		}
	}
	numRoot, ok := intExactSqrt(numProd)
	if !ok {
		return LayDim{}, false
	}
	var atoms []string
	if numRoot > 1 || len(symOrder) == 0 {
		atoms = append(atoms, strconv.Itoa(numRoot))
	}
	for _, sym := range symOrder {
		c := symCount[sym]
		if c%2 != 0 {
			return LayDim{}, false
		}
		for k := 0; k < c/2; k++ {
			atoms = append(atoms, sym)
		}
	}
	if len(symOrder) == 0 {
		return LayDim{Concrete: numRoot, Atoms: atoms}, true
	}
	return LayDim{Atoms: atoms}, true
}

func laySquareDimOfMat(matView *LayBufView, rhsDim *LayDim) (LayDim, error) {
	if matView == nil {
		return LayDim{}, fmt.Errorf("expected square Buf2D[F64, N, N]")
	}
	if matView.Is2D {
		if !matView.RowsDim.Equal(matView.ColsDim) {
			return LayDim{}, fmt.Errorf("matrix must be square, got %s x %s", matView.RowsDim.Display(), matView.ColsDim.Display())
		}
		if rhsDim != nil && !matView.RowsDim.Equal(*rhsDim) {
			return LayDim{}, fmt.Errorf("matrix dimension %s does not match rhs dimension %s", matView.RowsDim.Display(), rhsDim.Display())
		}
		return matView.RowsDim, nil
	}
	if rhsDim != nil {
		var prod LayDim
		if rhsDim.Concrete > 0 && rhsDim.Concrete <= MaxArrayLen/rhsDim.Concrete {
			p := rhsDim.Concrete * rhsDim.Concrete
			prod = LayDim{Concrete: p, Atoms: []string{strconv.Itoa(p)}}
		} else {
			atoms := append([]string(nil), rhsDim.Atoms...)
			atoms = append(atoms, rhsDim.Atoms...)
			prod = LayDim{Atoms: atoms}
		}
		if matView.Dim.Equal(prod) {
			return *rhsDim, nil
		}
	} else if rootDim, ok := laySquareRootDim(matView.Dim); ok {
		return rootDim, nil
	}
	return LayDim{}, fmt.Errorf("matrix must be square Buf2D[F64, N, N], got %s[%s]", matView.ElemShape.String(), matView.Dim.Display())
}

func (l *layLowerer) lowerLayLuSolve(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	opName := ast.OpLuSolve.Format(l.dialect())
	if len(args) != 1 {
		return LayVal{}, fmt.Errorf("%s%s expects (aMat, rhs)", formatLayExprPos(e), opName)
	}
	aView, err := recv.AsBufView()
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: aMat must be Buf2D[F64, N, N], got %s", formatLayExprPos(e), opName, recv.TypeString())
	}
	bView, err := args[0].AsBufView()
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: rhs must be Buf[F64, N], got %s", formatLayExprPos(e), opName, args[0].TypeString())
	}
	if DefaultConcreteShape(aView.ElemShape).Kind != KindFloat64 {
		return LayVal{}, fmt.Errorf("%s%s: aMat elements must be F64, got %s", formatLayExprPos(e), opName, aView.ElemShape.String())
	}
	if DefaultConcreteShape(bView.ElemShape).Kind != KindFloat64 {
		return LayVal{}, fmt.Errorf("%s%s: rhs elements must be F64, got %s", formatLayExprPos(e), opName, bView.ElemShape.String())
	}
	nDim, err := laySquareDimOfMat(aView, &bView.Dim)
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: %w", formatLayExprPos(e), opName, err)
	}
	aPhys := l.materializeViewToPhysical(aView)
	bPhys := l.materializeViewToPhysical(bView)
	f64Sh := ScalarShape(KindFloat64)
	outID := l.freshBuf(f64Sh, nDim, false, false)
	l.appendStmt(LayStmt{
		Kind:         LayStmtLuSolve,
		LuMatBufID:   aPhys,
		LuRhsBufID:   bPhys,
		LuDim:        nDim,
		OutBufID:     outID,
		OutElemShape: f64Sh,
		OutDim:       nDim,
	})
	return LayVal{
		Kind: LayValBuf,
		View: &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: f64Sh,
			Dim:       nDim,
			BufID:     outID,
		},
	}, nil
}

func (l *layLowerer) lowerLayLuFactor(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	opName := ast.OpLuFactor.Format(l.dialect())
	if len(args) != 0 {
		return LayVal{}, fmt.Errorf("%s%s takes 1 argument (aMat)", formatLayExprPos(e), opName)
	}
	aView, err := recv.AsBufView()
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: aMat must be Buf2D[F64, N, N], got %s", formatLayExprPos(e), opName, recv.TypeString())
	}
	if DefaultConcreteShape(aView.ElemShape).Kind != KindFloat64 {
		return LayVal{}, fmt.Errorf("%s%s: aMat elements must be F64, got %s", formatLayExprPos(e), opName, aView.ElemShape.String())
	}
	nDim, err := laySquareDimOfMat(aView, nil)
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: %w", formatLayExprPos(e), opName, err)
	}
	aPhys := l.materializeViewToPhysical(aView)
	f64Sh := ScalarShape(KindFloat64)
	i32Sh := ScalarShape(KindInt)
	luID := l.freshBuf(f64Sh, aView.Dim, false, false)
	lm := l.bufs[luID]
	lm.Is2D = true
	lm.RowsDim = nDim
	lm.ColsDim = nDim
	l.bufs[luID] = lm
	pivID := l.freshBuf(i32Sh, nDim, false, false)
	l.appendStmt(LayStmt{
		Kind:          LayStmtLuFactor,
		LuMatBufID:    aPhys,
		LuDim:         nDim,
		OutBufID:      luID,
		OutElemShape:  f64Sh,
		OutDim:        aView.Dim,
		LuOutPivBufID: pivID,
	})
	luVal := LayVal{
		Kind: LayValBuf,
		View: &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: f64Sh,
			Dim:       aView.Dim,
			Is2D:      true,
			RowsDim:   nDim,
			ColsDim:   nDim,
			BufID:     luID,
		},
	}
	pivVal := LayVal{
		Kind: LayValBuf,
		View: &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: i32Sh,
			Dim:       nDim,
			BufID:     pivID,
		},
	}
	return LayVal{Kind: LayValPair, Left: &luVal, Right: &pivVal, TupleArity: 2}, nil
}

func (l *layLowerer) lowerLayLuSolveFactored(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	opName := ast.OpLuSolveFactored.Format(l.dialect())
	if len(args) != 3 {
		return LayVal{}, fmt.Errorf("%s%s expects (lu, piv, rhs, transpose)", formatLayExprPos(e), opName)
	}
	luView, err := recv.AsBufView()
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: lu must be Buf2D[F64, N, N], got %s", formatLayExprPos(e), opName, recv.TypeString())
	}
	pivView, err := args[0].AsBufView()
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: piv must be Buf[I32, N], got %s", formatLayExprPos(e), opName, args[0].TypeString())
	}
	rhsView, err := args[1].AsBufView()
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: rhs must be Buf[F64, N], got %s", formatLayExprPos(e), opName, args[1].TypeString())
	}
	if DefaultConcreteShape(luView.ElemShape).Kind != KindFloat64 {
		return LayVal{}, fmt.Errorf("%s%s: lu elements must be F64, got %s", formatLayExprPos(e), opName, luView.ElemShape.String())
	}
	if DefaultConcreteShape(pivView.ElemShape).Kind != KindInt {
		return LayVal{}, fmt.Errorf("%s%s: piv elements must be I32, got %s", formatLayExprPos(e), opName, pivView.ElemShape.String())
	}
	if DefaultConcreteShape(rhsView.ElemShape).Kind != KindFloat64 {
		return LayVal{}, fmt.Errorf("%s%s: rhs elements must be F64, got %s", formatLayExprPos(e), opName, rhsView.ElemShape.String())
	}
	nDim, err := laySquareDimOfMat(luView, &rhsView.Dim)
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: %w", formatLayExprPos(e), opName, err)
	}
	if !pivView.Dim.Equal(nDim) {
		return LayVal{}, fmt.Errorf("%s%s: piv dimension %s does not match system dimension %s", formatLayExprPos(e), opName, pivView.Dim.Display(), nDim.Display())
	}
	transpose := false
	if args[2].ConstExpr != nil && args[2].ConstExpr.Kind == ast.ExprBool {
		transpose = args[2].ConstExpr.BoolVal
	} else {
		return LayVal{}, fmt.Errorf("%s%s: transpose argument must be a compile-time Bool literal", formatLayExprPos(e), opName)
	}
	luPhys := l.materializeViewToPhysical(luView)
	pivPhys := l.materializeViewToPhysical(pivView)
	rhsPhys := l.materializeViewToPhysical(rhsView)
	f64Sh := ScalarShape(KindFloat64)
	outID := l.freshBuf(f64Sh, nDim, false, false)
	l.appendStmt(LayStmt{
		Kind:         LayStmtLuSolveFactored,
		LuMatBufID:   luPhys,
		LuPivBufID:   pivPhys,
		LuRhsBufID:   rhsPhys,
		LuTranspose:  transpose,
		LuDim:        nDim,
		OutBufID:     outID,
		OutElemShape: f64Sh,
		OutDim:       nDim,
	})
	return LayVal{
		Kind: LayValBuf,
		View: &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: f64Sh,
			Dim:       nDim,
			BufID:     outID,
		},
	}, nil
}

func (l *layLowerer) lowerLayKrylov(recv LayVal, args []LayVal, e ast.Expr, isBiCGSTAB bool) (LayVal, error) {
	op := ast.OpPcg
	if isBiCGSTAB {
		op = ast.OpBicgstab
	}
	opName := op.Format(l.dialect())
	if len(args) != 5 {
		return LayVal{}, fmt.Errorf("%s%s expects (rhs, x0, tol, maxIters)(operator, precond)", formatLayExprPos(e), opName)
	}
	rhsView, err := recv.AsBufView()
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: rhs must be Buf[F32|F64, N], got %s", formatLayExprPos(e), opName, recv.TypeString())
	}
	x0View, err := args[0].AsBufView()
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: x0 must be Buf[F32|F64, N], got %s", formatLayExprPos(e), opName, args[0].TypeString())
	}
	if !rhsView.Dim.Equal(x0View.Dim) {
		return LayVal{}, fmt.Errorf("%s%s: rhs dimension %s does not match x0 dimension %s",
			formatLayExprPos(e), opName, rhsView.Dim.Display(), x0View.Dim.Display())
	}
	uElem, ok := UnifyShapes(rhsView.ElemShape, x0View.ElemShape)
	if !ok {
		return LayVal{}, fmt.Errorf("%s%s: rhs element type %s does not match x0 element type %s",
			formatLayExprPos(e), opName, rhsView.ElemShape.String(), x0View.ElemShape.String())
	}
	elemSh := DefaultConcreteShape(uElem)
	if elemSh.Kind != KindFloat && elemSh.Kind != KindFloat64 {
		return LayVal{}, fmt.Errorf("%s%s: buffer elements must be F32 or F64, got %s", formatLayExprPos(e), opName, elemSh.String())
	}
	tolH, err := l.packHostVal(args[1])
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: tol must be F64, got %s", formatLayExprPos(e), opName, args[1].TypeString())
	}
	tolC, err := l.coerceHostToConcrete(tolH, ScalarShape(KindFloat64))
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: tol must be F64: %w", formatLayExprPos(e), opName, err)
	}
	maxH, err := l.packHostVal(args[2])
	if err != nil || DefaultConcreteShape(maxH.HostShape).Kind != KindInt {
		return LayVal{}, fmt.Errorf("%s%s: maxIters must be I32, got %s", formatLayExprPos(e), opName, args[2].TypeString())
	}
	maxC, err := l.coerceHostToConcrete(maxH, ScalarShape(KindInt))
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: maxIters must be I32: %w", formatLayExprPos(e), opName, err)
	}
	opQ := args[3]
	preQ := args[4]
	if opQ.Kind != LayValQuot || len(opQ.BlockPars) != 1 {
		return LayVal{}, fmt.Errorf("%s%s: operator must be a 1-parameter closure", formatLayExprPos(e), opName)
	}
	if preQ.Kind != LayValQuot || len(preQ.BlockPars) != 1 {
		return LayVal{}, fmt.Errorf("%s%s: precond must be a 1-parameter closure", formatLayExprPos(e), opName)
	}

	nDim := rhsView.Dim
	rhsPhys := l.materializeViewToPhysical(rhsView)
	x0Phys := l.materializeViewToPhysical(x0View)

	lowerVecClosure := func(label string, q LayVal) (inID string, stmts []LayStmt, outID string, err error) {
		parentStmts := l.stmts
		l.stmts = nil
		inID = l.freshBuf(elemSh, nDim, false, false)
		cEnv := q.BlockEnv.clone()
		cEnv.vars[q.BlockPars[0]] = LayVal{
			Kind: LayValBuf,
			View: &LayBufView{
				Kind:      LayViewPhysical,
				ElemShape: elemSh,
				Dim:       nDim,
				BufID:     inID,
			},
		}
		resVal, evalErr := l.evalBody(*q.BlockBody, cEnv)
		if evalErr != nil {
			l.stmts = parentStmts
			return "", nil, "", fmt.Errorf("%s%s %s: %w", formatLayExprPos(e), opName, label, evalErr)
		}
		resView, vErr := resVal.AsBufView()
		if vErr != nil {
			l.stmts = parentStmts
			return "", nil, "", fmt.Errorf("%s%s %s must return Buf[%s, %s], got %s",
				formatLayExprPos(e), opName, label, elemSh.String(), nDim.Display(), resVal.TypeString())
		}
		if !resView.Dim.Equal(nDim) {
			l.stmts = parentStmts
			return "", nil, "", fmt.Errorf("%s%s %s output dimension %s does not match %s",
				formatLayExprPos(e), opName, label, resView.Dim.Display(), nDim.Display())
		}
		if uOut, okOut := UnifyShapes(resView.ElemShape, elemSh); !okOut || !DefaultConcreteShape(uOut).Equal(elemSh) {
			l.stmts = parentStmts
			return "", nil, "", fmt.Errorf("%s%s %s output element type %s does not match %s",
				formatLayExprPos(e), opName, label, resView.ElemShape.String(), elemSh.String())
		}
		outID = l.materializeViewToPhysical(resView)
		stmts = l.stmts
		l.stmts = parentStmts
		return inID, stmts, outID, nil
	}

	opInID, opStmts, opOutID, err := lowerVecClosure("operator", opQ)
	if err != nil {
		return LayVal{}, err
	}
	preInID, preStmts, preOutID, err := lowerVecClosure("precond", preQ)
	if err != nil {
		return LayVal{}, err
	}

	outID := l.freshBuf(elemSh, nDim, false, false)
	l.appendStmt(LayStmt{
		Kind:                  LayStmtKrylov,
		KrylovIsBiCGSTAB:      isBiCGSTAB,
		KrylovRhsBufID:        rhsPhys,
		KrylovX0BufID:         x0Phys,
		KrylovTolHostVar:      tolC.HostVar,
		KrylovMaxItersHostVar: maxC.HostVar,
		KrylovElemShape:       elemSh,
		KrylovDim:             nDim,
		KrylovOpInBufID:       opInID,
		KrylovOpStmts:         opStmts,
		KrylovOpOutBufID:      opOutID,
		KrylovPreInBufID:      preInID,
		KrylovPreStmts:        preStmts,
		KrylovPreOutBufID:     preOutID,
		OutBufID:              outID,
		OutElemShape:          elemSh,
		OutDim:                nDim,
	})
	return LayVal{
		Kind: LayValBuf,
		View: &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: elemSh,
			Dim:       nDim,
			BufID:     outID,
		},
	}, nil
}

func (l *layLowerer) lowerLayConverge(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	opName := ast.OpConverge.Format(l.dialect())
	if len(args) != 3 {
		return LayVal{}, fmt.Errorf("%s%s expects (x0, tol, maxIters) { x => (xNext, relRes) }", formatLayExprPos(e), opName)
	}
	tolH, err := l.packHostVal(args[0])
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: tol must be F64, got %s", formatLayExprPos(e), opName, args[0].TypeString())
	}
	tolC, err := l.coerceHostToConcrete(tolH, ScalarShape(KindFloat64))
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: tol must be F64: %w", formatLayExprPos(e), opName, err)
	}
	maxH, err := l.packHostVal(args[1])
	if err != nil || DefaultConcreteShape(maxH.HostShape).Kind != KindInt {
		return LayVal{}, fmt.Errorf("%s%s: maxIters must be I32, got %s", formatLayExprPos(e), opName, args[1].TypeString())
	}
	maxC, err := l.coerceHostToConcrete(maxH, ScalarShape(KindInt))
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: maxIters must be I32: %w", formatLayExprPos(e), opName, err)
	}
	stepQ := args[2]
	if stepQ.Kind != LayValQuot || len(stepQ.BlockPars) != 1 {
		return LayVal{}, fmt.Errorf("%s%s: step must be a 1-parameter closure", formatLayExprPos(e), opName)
	}

	var slots []LayConvergeSlot
	var buildStateSkeleton func(v LayVal) (initV, inV, outV LayVal, err error)
	buildStateSkeleton = func(v LayVal) (LayVal, LayVal, LayVal, error) {
		if l.dialect() == ast.DialectScala && v.Kind == LayValPair && !l.canPackAsHostVal(v) {
			il, nl, ol, err := buildStateSkeleton(*v.Left)
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			ir, nr, or, err := buildStateSkeleton(*v.Right)
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			return LayVal{Kind: LayValPair, Left: &il, Right: &ir, TupleArity: v.TupleArity},
				LayVal{Kind: LayValPair, Left: &nl, Right: &nr, TupleArity: v.TupleArity},
				LayVal{Kind: LayValPair, Left: &ol, Right: &or, TupleArity: v.TupleArity},
				nil
		}
		if v.Kind == LayValContainer {
			initF := make([]LayVal, len(v.Fields))
			inF := make([]LayVal, len(v.Fields))
			outF := make([]LayVal, len(v.Fields))
			for i, f := range v.Fields {
				iv, nv, ov, err := buildStateSkeleton(f)
				if err != nil {
					return LayVal{}, LayVal{}, LayVal{}, err
				}
				initF[i] = iv
				inF[i] = nv
				outF[i] = ov
			}
			mk := func(flds []LayVal) LayVal {
				return LayVal{
					Kind:      LayValContainer,
					ShapeName: v.ShapeName,
					TypeArgs:  append([]LayDim(nil), v.TypeArgs...),
					SlotNames: append([]string(nil), v.SlotNames...),
					Fields:    flds,
				}
			}
			return mk(initF), mk(inF), mk(outF), nil
		}
		if l.isBufferVal(v) {
			if v.IsLazyView {
				return LayVal{}, LayVal{}, LayVal{}, fmt.Errorf("%s%s: state cannot contain an unmaterialized View (%s)", formatLayExprPos(e), opName, v.TypeString())
			}
			bv, err := v.AsBufView()
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			elemSh := DefaultConcreteShape(bv.ElemShape)
			initPhys := l.materializeViewToPhysical(bv)
			inID := l.freshBuf(elemSh, bv.Dim, false, false)
			outID := l.freshBuf(elemSh, bv.Dim, false, false)
			if bv.Is2D {
				mIn := l.bufs[inID]
				mIn.Is2D, mIn.RowsDim, mIn.ColsDim = true, bv.RowsDim, bv.ColsDim
				l.bufs[inID] = mIn
				mOut := l.bufs[outID]
				mOut.Is2D, mOut.RowsDim, mOut.ColsDim = true, bv.RowsDim, bv.ColsDim
				l.bufs[outID] = mOut
			}
			slots = append(slots, LayConvergeSlot{
				IsBuf:     true,
				ElemShape: elemSh,
				Dim:       bv.Dim,
				Is2D:      bv.Is2D,
				RowsDim:   bv.RowsDim,
				ColsDim:   bv.ColsDim,
				InitID:    initPhys,
				InID:      inID,
				OutID:     outID,
			})
			mkBuf := func(id string) LayVal {
				return LayVal{
					Kind: LayValBuf,
					View: &LayBufView{
						Kind:      LayViewPhysical,
						ElemShape: elemSh,
						Dim:       bv.Dim,
						Is2D:      bv.Is2D,
						RowsDim:   bv.RowsDim,
						ColsDim:   bv.ColsDim,
						BufID:     id,
					},
				}
			}
			return mkBuf(initPhys), mkBuf(inID), mkBuf(outID), nil
		}
		hv, err := l.packHostVal(v)
		if err != nil {
			return LayVal{}, LayVal{}, LayVal{}, fmt.Errorf("%s%s: unsupported state %s", formatLayExprPos(e), opName, v.TypeString())
		}
		hSh := DefaultConcreteShape(hv.HostShape)
		hvC, err := l.coerceHostToConcrete(hv, hSh)
		if err != nil {
			return LayVal{}, LayVal{}, LayVal{}, err
		}
		inHV := l.freshHostVar(hSh)
		outHV := l.freshHostVar(hSh)
		slots = append(slots, LayConvergeSlot{
			IsBuf:     false,
			HostShape: hSh,
			InitID:    hvC.HostVar,
			InID:      inHV,
			OutID:     outHV,
		})
		return hvC, LayVal{Kind: LayValHost, HostVar: inHV, HostShape: hSh}, LayVal{Kind: LayValHost, HostVar: outHV, HostShape: hSh}, nil
	}

	initVal, inVal, outVal, err := buildStateSkeleton(recv)
	if err != nil {
		return LayVal{}, err
	}

	// Lower `step` closure `{ x => (xNext, relRes) }` into sub-statement list:
	parentStmts := l.stmts
	l.stmts = nil
	stepEnv := stepQ.BlockEnv.clone()
	stepEnv.vars[stepQ.BlockPars[0]] = inVal
	stepRaw, err := l.evalBody(*stepQ.BlockBody, stepEnv)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s step: %w", formatLayExprPos(e), opName, err)
	}
	nextRaw, err := l.projectLayTuple(stepRaw, 1)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s step must return (xNext, relRes): %w", formatLayExprPos(e), opName, err)
	}
	resRaw, err := l.projectLayTuple(stepRaw, 2)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s step must return (xNext, relRes): %w", formatLayExprPos(e), opName, err)
	}
	resH, err := l.packHostVal(resRaw)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s step relRes must be F64, got %s", formatLayExprPos(e), opName, resRaw.TypeString())
	}
	resC, err := l.coerceHostToConcrete(resH, ScalarShape(KindFloat64))
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s step relRes must be F64: %w", formatLayExprPos(e), opName, err)
	}

	slotIdx := 0
	var bindNextVal func(skel, nv LayVal) (LayVal, error)
	bindNextVal = func(skel, nv LayVal) (LayVal, error) {
		switch skel.Kind {
		case LayValPair:
			if nv.Kind != LayValPair {
				return LayVal{}, fmt.Errorf("step xNext %s does not match state tuple %s", nv.TypeString(), skel.TypeString())
			}
			nl, err := bindNextVal(*skel.Left, *nv.Left)
			if err != nil {
				return LayVal{}, err
			}
			nr, err := bindNextVal(*skel.Right, *nv.Right)
			if err != nil {
				return LayVal{}, err
			}
			return LayVal{Kind: LayValPair, Left: &nl, Right: &nr, TupleArity: skel.TupleArity}, nil
		case LayValContainer:
			if nv.Kind != LayValContainer || nv.ShapeName != skel.ShapeName || len(nv.Fields) != len(skel.Fields) {
				return LayVal{}, fmt.Errorf("step xNext %s does not match container state %s", nv.TypeString(), skel.TypeString())
			}
			nf := make([]LayVal, len(skel.Fields))
			for i := range skel.Fields {
				f, err := bindNextVal(skel.Fields[i], nv.Fields[i])
				if err != nil {
					return LayVal{}, err
				}
				nf[i] = f
			}
			return LayVal{
				Kind:      LayValContainer,
				ShapeName: skel.ShapeName,
				TypeArgs:  append([]LayDim(nil), skel.TypeArgs...),
				SlotNames: append([]string(nil), skel.SlotNames...),
				Fields:    nf,
			}, nil
		case LayValBuf:
			sl := &slots[slotIdx]
			slotIdx++
			bv, err := nv.AsBufView()
			if err != nil {
				return LayVal{}, fmt.Errorf("step xNext slot expects Buf, got %s", nv.TypeString())
			}
			if !bv.Dim.Equal(sl.Dim) {
				return LayVal{}, fmt.Errorf("step xNext buffer dimension %s does not match %s", bv.Dim.Display(), sl.Dim.Display())
			}
			if u, ok := UnifyShapes(bv.ElemShape, sl.ElemShape); !ok || !DefaultConcreteShape(u).Equal(sl.ElemShape) {
				return LayVal{}, fmt.Errorf("step xNext buffer element %s does not match %s", bv.ElemShape.String(), sl.ElemShape.String())
			}
			physID := l.materializeViewToPhysical(bv)
			sl.NextID = physID
			return LayVal{
				Kind: LayValBuf,
				View: &LayBufView{
					Kind:      LayViewPhysical,
					ElemShape: sl.ElemShape,
					Dim:       sl.Dim,
					Is2D:      sl.Is2D,
					RowsDim:   sl.RowsDim,
					ColsDim:   sl.ColsDim,
					BufID:     physID,
				},
			}, nil
		case LayValHost:
			sl := &slots[slotIdx]
			slotIdx++
			nh, err := l.packHostVal(nv)
			if err != nil {
				return LayVal{}, fmt.Errorf("step xNext expects host %s, got %s", sl.HostShape.String(), nv.TypeString())
			}
			nhC, err := l.coerceHostToConcrete(nh, sl.HostShape)
			if err != nil {
				return LayVal{}, err
			}
			sl.NextID = nhC.HostVar
			return nhC, nil
		}
		return LayVal{}, fmt.Errorf("unsupported converge state kind %v", skel.Kind)
	}

	nextVal, err := bindNextVal(inVal, nextRaw)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s: %w", formatLayExprPos(e), opName, err)
	}
	stepStmts := l.stmts
	l.stmts = parentStmts

	l.appendStmt(LayStmt{
		Kind:                LayStmtConverge,
		ConvTolHostVar:      tolC.HostVar,
		ConvMaxItersHostVar: maxC.HostVar,
		ConvResHostVar:      resC.HostVar,
		ConvStepStmts:       stepStmts,
		ConvSlots:           slots,
		ConvInitVal:         initVal,
		ConvInVal:           inVal,
		ConvNextVal:         nextVal,
		ConvOutVal:          outVal,
	})
	return outVal, nil
}

func (st LayStmt) convAllStepStmts() []LayStmt {
	if len(st.ConvNormStmts) == 0 {
		return st.ConvStepStmts
	}
	out := make([]LayStmt, 0, len(st.ConvStepStmts)+len(st.ConvNormStmts))
	out = append(out, st.ConvStepStmts...)
	out = append(out, st.ConvNormStmts...)
	return out
}

func buildShapeSumSqF64Expr(dialect ast.SyntaxDialect, cur ast.Expr, sh Shape) (ast.Expr, error) {
	sh = DefaultConcreteShape(sh)
	switch sh.Kind {
	case KindFloat64:
		c1 := cur.Clone()
		c2 := cur.Clone()
		return ast.MakePrimSend(dialect, ast.OpMul, &c1, c2), nil
	case KindFloat, KindFloatLit:
		c1 := cur.Clone()
		f1 := ast.MakePrimSend(dialect, ast.OpToF64, &c1)
		c2 := cur.Clone()
		f2 := ast.MakePrimSend(dialect, ast.OpToF64, &c2)
		return ast.MakePrimSend(dialect, ast.OpMul, &f1, f2), nil
	case KindPair:
		children := TupleChildShapes(sh)
		var sum ast.Expr
		for i, ch := range children {
			term, err := buildShapeSumSqF64Expr(dialect, ast.MakeTupleProj(cur.Clone(), i+1), ch)
			if err != nil {
				return ast.Expr{}, err
			}
			if i == 0 {
				sum = term
			} else {
				lhs := sum
				sum = ast.MakePrimSend(dialect, ast.OpAdd, &lhs, term)
			}
		}
		return sum, nil
	case KindShape:
		if len(sh.SlotShapes) == 0 {
			return ast.Expr{}, fmt.Errorf("empty struct shape %s in Solver.solves state", sh.String())
		}
		var sum ast.Expr
		for i, slSh := range sh.SlotShapes {
			term, err := buildShapeSumSqF64Expr(dialect, astSlotRead(cur.Clone(), sh.SlotNames[i]), slSh)
			if err != nil {
				return ast.Expr{}, err
			}
			if i == 0 {
				sum = term
			} else {
				lhs := sum
				sum = ast.MakePrimSend(dialect, ast.OpAdd, &lhs, term)
			}
		}
		return sum, nil
	case KindArray:
		if sh.ArrayLen <= 0 || sh.Elem == nil {
			return ast.Expr{}, fmt.Errorf("unsupported array shape %s in Solver.solves state", sh.String())
		}
		var sum ast.Expr
		for i := 0; i < sh.ArrayLen; i++ {
			c := cur.Clone()
			atE := ast.MakePrimSend(dialect, ast.OpAt, &c, astInt(i))
			term, err := buildShapeSumSqF64Expr(dialect, atE, *sh.Elem)
			if err != nil {
				return ast.Expr{}, err
			}
			if i == 0 {
				sum = term
			} else {
				lhs := sum
				sum = ast.MakePrimSend(dialect, ast.OpAdd, &lhs, term)
			}
		}
		return sum, nil
	default:
		return ast.Expr{}, fmt.Errorf("non-float leaf %s is not permitted in Solver.solves state", sh.String())
	}
}

func (l *layLowerer) lowerLaySolves(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	opName := ast.OpLaySolves.Format(l.dialect())
	if len(args) != 3 {
		return LayVal{}, fmt.Errorf("%s%s expects (xStar, resTol, maxIters) { x => residual(x) }", formatLayExprPos(e), opName)
	}
	tolH, err := l.packHostVal(args[0])
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: resTol must be F64, got %s", formatLayExprPos(e), opName, args[0].TypeString())
	}
	tolC, err := l.coerceHostToConcrete(tolH, ScalarShape(KindFloat64))
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: resTol must be F64: %w", formatLayExprPos(e), opName, err)
	}
	maxH, err := l.packHostVal(args[1])
	if err != nil || DefaultConcreteShape(maxH.HostShape).Kind != KindInt {
		return LayVal{}, fmt.Errorf("%s%s: maxIters must be I32, got %s", formatLayExprPos(e), opName, args[1].TypeString())
	}
	maxC, err := l.coerceHostToConcrete(maxH, ScalarShape(KindInt))
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: maxIters must be I32: %w", formatLayExprPos(e), opName, err)
	}
	resQ := args[2]
	if resQ.Kind != LayValQuot || len(resQ.BlockPars) != 1 {
		return LayVal{}, fmt.Errorf("%s%s: residual must be a 1-parameter closure", formatLayExprPos(e), opName)
	}

	var slots []LayConvergeSlot
	var buildStateSkeleton func(v LayVal) (initV, inV, outV LayVal, err error)
	buildStateSkeleton = func(v LayVal) (LayVal, LayVal, LayVal, error) {
		if l.dialect() == ast.DialectScala && v.Kind == LayValPair && !l.canPackAsHostVal(v) {
			il, nl, ol, err := buildStateSkeleton(*v.Left)
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			ir, nr, or, err := buildStateSkeleton(*v.Right)
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			return LayVal{Kind: LayValPair, Left: &il, Right: &ir, TupleArity: v.TupleArity},
				LayVal{Kind: LayValPair, Left: &nl, Right: &nr, TupleArity: v.TupleArity},
				LayVal{Kind: LayValPair, Left: &ol, Right: &or, TupleArity: v.TupleArity},
				nil
		}
		if v.Kind == LayValContainer {
			initF := make([]LayVal, len(v.Fields))
			inF := make([]LayVal, len(v.Fields))
			outF := make([]LayVal, len(v.Fields))
			for i, f := range v.Fields {
				iv, nv, ov, err := buildStateSkeleton(f)
				if err != nil {
					return LayVal{}, LayVal{}, LayVal{}, err
				}
				initF[i] = iv
				inF[i] = nv
				outF[i] = ov
			}
			mk := func(flds []LayVal) LayVal {
				return LayVal{
					Kind:      LayValContainer,
					ShapeName: v.ShapeName,
					TypeArgs:  append([]LayDim(nil), v.TypeArgs...),
					SlotNames: append([]string(nil), v.SlotNames...),
					Fields:    flds,
				}
			}
			return mk(initF), mk(inF), mk(outF), nil
		}
		if l.isBufferVal(v) {
			if v.IsLazyView {
				return LayVal{}, LayVal{}, LayVal{}, fmt.Errorf("%s%s: state cannot contain an unmaterialized View (%s)", formatLayExprPos(e), opName, v.TypeString())
			}
			bv, err := v.AsBufView()
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			elemSh := DefaultConcreteShape(bv.ElemShape)
			if _, err := buildShapeSumSqF64Expr(l.dialect(), astIdent("_chk"), elemSh); err != nil {
				return LayVal{}, LayVal{}, LayVal{}, fmt.Errorf("%s%s: %w", formatLayExprPos(e), opName, err)
			}
			initPhys := l.materializeViewToPhysical(bv)
			inID := l.freshBuf(elemSh, bv.Dim, false, false)
			outID := l.freshBuf(elemSh, bv.Dim, false, false)
			if bv.Is2D {
				mIn := l.bufs[inID]
				mIn.Is2D, mIn.RowsDim, mIn.ColsDim = true, bv.RowsDim, bv.ColsDim
				l.bufs[inID] = mIn
				mOut := l.bufs[outID]
				mOut.Is2D, mOut.RowsDim, mOut.ColsDim = true, bv.RowsDim, bv.ColsDim
				l.bufs[outID] = mOut
			}
			slots = append(slots, LayConvergeSlot{
				IsBuf:     true,
				ElemShape: elemSh,
				Dim:       bv.Dim,
				Is2D:      bv.Is2D,
				RowsDim:   bv.RowsDim,
				ColsDim:   bv.ColsDim,
				InitID:    initPhys,
				InID:      inID,
				OutID:     outID,
			})
			mkBuf := func(id string) LayVal {
				return LayVal{
					Kind: LayValBuf,
					View: &LayBufView{
						Kind:      LayViewPhysical,
						ElemShape: elemSh,
						Dim:       bv.Dim,
						Is2D:      bv.Is2D,
						RowsDim:   bv.RowsDim,
						ColsDim:   bv.ColsDim,
						BufID:     id,
					},
				}
			}
			return mkBuf(initPhys), mkBuf(inID), mkBuf(outID), nil
		}
		hv, err := l.packHostVal(v)
		if err != nil {
			return LayVal{}, LayVal{}, LayVal{}, fmt.Errorf("%s%s: unsupported state %s", formatLayExprPos(e), opName, v.TypeString())
		}
		hSh := DefaultConcreteShape(hv.HostShape)
		hSh.TupleArity = hv.HostShape.TupleArity
		if _, err := buildShapeSumSqF64Expr(l.dialect(), astIdent("_chk"), hSh); err != nil {
			return LayVal{}, LayVal{}, LayVal{}, fmt.Errorf("%s%s: %w", formatLayExprPos(e), opName, err)
		}
		hvC, err := l.coerceHostToConcrete(hv, hSh)
		if err != nil {
			return LayVal{}, LayVal{}, LayVal{}, err
		}
		inHV := l.freshHostVar(hSh)
		outHV := l.freshHostVar(hSh)
		slots = append(slots, LayConvergeSlot{
			IsBuf:     false,
			HostShape: hSh,
			InitID:    hvC.HostVar,
			InID:      inHV,
			OutID:     outHV,
		})
		return hvC, LayVal{Kind: LayValHost, HostVar: inHV, HostShape: hSh}, LayVal{Kind: LayValHost, HostVar: outHV, HostShape: hSh}, nil
	}

	initVal, inVal, outVal, err := buildStateSkeleton(recv)
	if err != nil {
		return LayVal{}, err
	}
	if len(slots) == 0 {
		return LayVal{}, fmt.Errorf("%s%s: state must contain at least one pure-float leaf", formatLayExprPos(e), opName)
	}

	// 1. Lower `residual` closure `{ x => residual(x) }` into `resStmts`:
	parentStmts := l.stmts
	l.stmts = nil
	resEnv := resQ.BlockEnv.clone()
	resEnv.vars[resQ.BlockPars[0]] = inVal
	resRaw, err := l.evalBody(*resQ.BlockBody, resEnv)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s residual: %w", formatLayExprPos(e), opName, err)
	}

	slotIdx := 0
	var bindResVal func(skel, nv LayVal) (LayVal, error)
	bindResVal = func(skel, nv LayVal) (LayVal, error) {
		switch skel.Kind {
		case LayValPair:
			if nv.Kind != LayValPair {
				return LayVal{}, fmt.Errorf("residual %s does not match state tuple %s", nv.TypeString(), skel.TypeString())
			}
			nl, err := bindResVal(*skel.Left, *nv.Left)
			if err != nil {
				return LayVal{}, err
			}
			nr, err := bindResVal(*skel.Right, *nv.Right)
			if err != nil {
				return LayVal{}, err
			}
			return LayVal{Kind: LayValPair, Left: &nl, Right: &nr, TupleArity: skel.TupleArity}, nil
		case LayValContainer:
			if nv.Kind != LayValContainer || nv.ShapeName != skel.ShapeName || len(nv.Fields) != len(skel.Fields) {
				return LayVal{}, fmt.Errorf("residual %s does not match container state %s", nv.TypeString(), skel.TypeString())
			}
			nf := make([]LayVal, len(skel.Fields))
			for i := range skel.Fields {
				f, err := bindResVal(skel.Fields[i], nv.Fields[i])
				if err != nil {
					return LayVal{}, err
				}
				nf[i] = f
			}
			return LayVal{
				Kind:      LayValContainer,
				ShapeName: skel.ShapeName,
				TypeArgs:  append([]LayDim(nil), skel.TypeArgs...),
				SlotNames: append([]string(nil), skel.SlotNames...),
				Fields:    nf,
			}, nil
		case LayValBuf:
			sl := &slots[slotIdx]
			slotIdx++
			bv, err := nv.AsBufView()
			if err != nil {
				return LayVal{}, fmt.Errorf("residual slot expects Buf, got %s", nv.TypeString())
			}
			if !bv.Dim.Equal(sl.Dim) {
				return LayVal{}, fmt.Errorf("residual buffer dimension %s does not match %s", bv.Dim.Display(), sl.Dim.Display())
			}
			if bv.Is2D != sl.Is2D || (bv.Is2D && (!bv.RowsDim.Equal(sl.RowsDim) || !bv.ColsDim.Equal(sl.ColsDim))) {
				return LayVal{}, fmt.Errorf("residual buffer 2D shape (%v, %s, %s) does not match (%v, %s, %s)",
					bv.Is2D, bv.RowsDim.Display(), bv.ColsDim.Display(), sl.Is2D, sl.RowsDim.Display(), sl.ColsDim.Display())
			}
			if u, ok := UnifyShapes(bv.ElemShape, sl.ElemShape); !ok || !DefaultConcreteShape(u).Equal(sl.ElemShape) {
				return LayVal{}, fmt.Errorf("residual buffer element %s does not match %s", bv.ElemShape.String(), sl.ElemShape.String())
			}
			physID := l.materializeViewToPhysical(bv)
			sl.NextID = physID
			return LayVal{
				Kind: LayValBuf,
				View: &LayBufView{
					Kind:      LayViewPhysical,
					ElemShape: sl.ElemShape,
					Dim:       sl.Dim,
					Is2D:      sl.Is2D,
					RowsDim:   sl.RowsDim,
					ColsDim:   sl.ColsDim,
					BufID:     physID,
				},
			}, nil
		case LayValHost:
			sl := &slots[slotIdx]
			slotIdx++
			nh, err := l.packHostVal(nv)
			if err != nil {
				return LayVal{}, fmt.Errorf("residual expects host %s, got %s", sl.HostShape.String(), nv.TypeString())
			}
			nhC, err := l.coerceHostToConcrete(nh, sl.HostShape)
			if err != nil {
				return LayVal{}, err
			}
			sl.NextID = nhC.HostVar
			return nhC, nil
		}
		return LayVal{}, fmt.Errorf("unsupported solves state kind %v", skel.Kind)
	}

	nextVal, err := bindResVal(inVal, resRaw)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s: %w", formatLayExprPos(e), opName, err)
	}
	resStmts := l.stmts

	// 2. Lower Euclidean L2 norm `||r||_2 = sqrt(sum_leaves r_i^2): F64` into `normStmts`:
	l.stmts = nil
	slotSqVars := make([]string, len(slots))
	slotSqShapes := make([]Shape, len(slots))
	for i, sl := range slots {
		slotSqShapes[i] = ScalarShape(KindFloat64)
		if !sl.IsBuf {
			sqExpr, err := buildShapeSumSqF64Expr(l.dialect(), astIdent(sl.NextID), sl.HostShape)
			if err != nil {
				l.stmts = parentStmts
				return LayVal{}, fmt.Errorf("%s%s: %w", formatLayExprPos(e), opName, err)
			}
			sqVal := l.emitHostExpr(sqExpr, []string{sl.NextID}, []Shape{sl.HostShape}, nil, ScalarShape(KindFloat64))
			slotSqVars[i] = sqVal.HostVar
		} else {
			elSqExpr, err := buildShapeSumSqF64Expr(l.dialect(), astIdent("_sel"), sl.ElemShape)
			if err != nil {
				l.stmts = parentStmts
				return LayVal{}, fmt.Errorf("%s%s: %w", formatLayExprPos(e), opName, err)
			}
			zLit := astFloat(0.0)
			z64 := ast.MakePrimSend(l.dialect(), ast.OpToF64, &zLit)
			zeroVal := l.emitHostExpr(z64, nil, nil, nil, ScalarShape(KindFloat64))
			accIdent := astIdent("_sacc")
			combExpr := ast.MakePrimSend(l.dialect(), ast.OpAdd, &accIdent, elSqExpr)
			q := LayVal{
				Kind:      LayValQuot,
				BlockPars: []string{"_sacc", "_sel"},
				BlockBody: &ast.Body{Result: combExpr},
				BlockEnv:  &layEnv{vars: map[string]LayVal{}},
			}
			physView := &LayBufView{
				Kind:      LayViewPhysical,
				ElemShape: sl.ElemShape,
				Dim:       sl.Dim,
				BufID:     sl.NextID,
			}
			sqVal, err := l.lowerLayInject(physView, zeroVal, q)
			if err != nil {
				l.stmts = parentStmts
				return LayVal{}, fmt.Errorf("%s%s norm fold: %w", formatLayExprPos(e), opName, err)
			}
			slotSqVars[i] = sqVal.HostVar
		}
	}
	totalSq := astIdent(slotSqVars[0])
	for k := 1; k < len(slotSqVars); k++ {
		lhs := totalSq
		totalSq = ast.MakePrimSend(l.dialect(), ast.OpAdd, &lhs, astIdent(slotSqVars[k]))
	}
	normExpr := ast.MakePrimSend(l.dialect(), ast.OpSqrt, &totalSq)
	normVal := l.emitHostExpr(normExpr, slotSqVars, slotSqShapes, nil, ScalarShape(KindFloat64))
	normStmts := l.stmts
	l.stmts = parentStmts

	l.stmts = append(l.stmts, LayStmt{
		Kind:                LayStmtConverge,
		ConvIsSolves:        true,
		ConvTolHostVar:      tolC.HostVar,
		ConvMaxItersHostVar: maxC.HostVar,
		ConvResHostVar:      normVal.HostVar,
		ConvStepStmts:       resStmts,
		ConvNormStmts:       normStmts,
		ConvSlots:           slots,
		ConvInitVal:         initVal,
		ConvInVal:           inVal,
		ConvNextVal:         nextVal,
		ConvOutVal:          outVal,
	})
	return outVal, nil
}

func (l *layLowerer) lowerLayLoop(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	opName := ast.OpLayLoop.Format(l.dialect())
	if len(args) != 3 {
		return LayVal{}, fmt.Errorf("%s%s expects (state0, steps[, checkpoints]) { (st, k) => nextSt }", formatLayExprPos(e), opName)
	}
	stepQ := args[2]
	if stepQ.Kind != LayValQuot || (len(stepQ.BlockPars) != 1 && len(stepQ.BlockPars) != 2) {
		return LayVal{}, fmt.Errorf("%s%s: step must be a 1- or 2-parameter closure", formatLayExprPos(e), opName)
	}
	if len(stepQ.BlockPars) == 1 {
		return l.lowerLayEvolve(recv, args, e, false)
	}
	zeroVal := l.emitHostExpr(astInt(0), nil, nil, nil, ScalarShape(KindInt))
	recvCopy := recv
	pairInit := LayVal{Kind: LayValPair, Left: &recvCopy, Right: &zeroVal, TupleArity: 2}
	uid := l.nextHostID
	l.nextHostID++
	pPair := fmt.Sprintf("__loop_pair_%d", uid)
	rawK := fmt.Sprintf("__loop_k_%d", uid)
	resVar := fmt.Sprintf("__loop_next_%d", uid)
	pSt := stepQ.BlockPars[0]
	pK := stepQ.BlockPars[1]
	bodyClone := stepQ.BlockBody.Clone()
	assigns := make([]ast.AssignStmt, 0, len(bodyClone.Assigns)+4)
	assigns = append(assigns,
		ast.AssignStmt{Var: pSt, Value: ast.MakeTupleProj(astIdent(pPair), 1)},
		ast.AssignStmt{Var: rawK, Value: ast.MakeTupleProj(astIdent(pPair), 2)},
		ast.AssignStmt{Var: pK, Value: astIdent(rawK)},
	)
	assigns = append(assigns, bodyClone.Assigns...)
	assigns = append(assigns, ast.AssignStmt{Var: resVar, Value: bodyClone.Result})
	kIdent := astIdent(rawK)
	nextKExpr := ast.MakePrimSend(l.dialect(), ast.OpAdd, &kIdent, astInt(1))
	wrappedBody := ast.Body{
		Assigns: assigns,
		Result:  ast.Expr{Kind: ast.ExprTuple, Tuple: []ast.Expr{astIdent(resVar), nextKExpr}},
	}
	wrappedQ := LayVal{
		Kind:      LayValQuot,
		BlockPars: []string{pPair},
		BlockBody: &wrappedBody,
		BlockEnv:  stepQ.BlockEnv,
	}
	pairOut, err := l.lowerLayEvolve(pairInit, []LayVal{args[0], args[1], wrappedQ}, e, false)
	if err != nil {
		return LayVal{}, err
	}
	return l.projectLayTuple(pairOut, 1)
}

// layFloatLeaf describes one scalar float leaf inside a packed C/MSL/Swift value element.
type layFloatLeaf struct {
	ByteOff int
	IsF64   bool
}

// layFloatLeafLayouts walks a concrete float-only value shape and returns every scalar float
// leaf's byte offset (matching `LayElemLayout`) and precision (`IsF64`).
func layFloatLeafLayouts(s Shape, target Target) []layFloatLeaf {
	var out []layFloatLeaf
	var walk func(sh Shape, baseOff int)
	walk = func(sh Shape, baseOff int) {
		sh = DefaultConcreteShape(sh)
		switch sh.Kind {
		case KindFloat, KindFloatLit:
			out = append(out, layFloatLeaf{ByteOff: baseOff, IsF64: false})
		case KindFloat64:
			out = append(out, layFloatLeaf{ByteOff: baseOff, IsF64: true})
		case KindPair:
			lSz, lAl := LayElemLayout(*sh.Left, target)
			rSz, rAl := LayElemLayout(*sh.Right, target)
			off := baseOff
			if lSz > 0 {
				off = alignUpInt(off, lAl)
				walk(*sh.Left, off)
				off += lSz
			}
			if rSz > 0 {
				off = alignUpInt(off, rAl)
				walk(*sh.Right, off)
			}
		case KindShape:
			off := baseOff
			for _, sl := range sh.SlotShapes {
				fSz, fAl := LayElemLayout(sl, target)
				if fSz == 0 {
					continue
				}
				off = alignUpInt(off, fAl)
				walk(sl, off)
				off += fSz
			}
		case KindArray:
			if sh.ArrayLen <= 0 || sh.Elem == nil {
				return
			}
			eSz, _ := LayElemLayout(*sh.Elem, target)
			for i := 0; i < sh.ArrayLen; i++ {
				walk(*sh.Elem, baseOff+i*eSz)
			}
		}
	}
	walk(s, 0)
	return out
}

func (l *layLowerer) lowerLayScatterAdd(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	opName := ast.OpScatterAdd.Format(l.dialect())
	if len(args) != 2 {
		return LayVal{}, fmt.Errorf("%s%s expects (src, closure), got %d arguments", formatLayExprPos(e), opName, len(args))
	}
	destView, err := recv.AsBufView()
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s destination must be Buf[C, N], got %s", formatLayExprPos(e), opName, recv.TypeString())
	}
	if destView.Is2D {
		return LayVal{}, fmt.Errorf("%s%s destination must be 1D Buf[C, N], got Buf2D", formatLayExprPos(e), opName)
	}
	destElem := DefaultConcreteShape(destView.ElemShape)
	if !IsLayFloatOnlyValueShape(l.shapeMap, destElem) {
		return LayVal{}, fmt.Errorf("%s%s destination element %s must have float-only leaves", formatLayExprPos(e), opName, destElem.String())
	}
	srcView, err := args[0].AsBufView()
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s source must be 1D Buf[A, M] or View[A, M], got %s", formatLayExprPos(e), opName, args[0].TypeString())
	}
	if srcView.Is2D {
		return LayVal{}, fmt.Errorf("%s%s source must be 1D Buf[A, M] or View[A, M], got Buf2D", formatLayExprPos(e), opName)
	}
	q := args[1]
	if q.Kind != LayValQuot || len(q.BlockPars) != 1 {
		return LayVal{}, fmt.Errorf("%s%s expects a 1-parameter closure", formatLayExprPos(e), opName)
	}

	destPhys := l.materializeViewToPhysical(destView)
	l.recordClosure([]*LayBufView{srcView}, q)
	plyBody, hostCaps, hostCapShapes, bufCaps, err := l.extractPlyBlockCaptures(q, q.BlockPars)
	if err != nil {
		return LayVal{}, err
	}
	blockPars := append([]string(nil), q.BlockPars...)
	if !l.forAD {
		if pSrc := extractFusedZeroDRAMView(srcView, &l.viewFuseSeq); pSrc.hasMap {
			srcView = pSrc.baseView
			plyBody = prependPipelineToBody(blockPars[0], pSrc.parName, pSrc.body, plyBody, &l.viewFuseSeq)
			blockPars[0] = pSrc.parName
			hostCaps, hostCapShapes, bufCaps = mergeViewCaptures(
				pSrc.hostCaps, pSrc.hostCapShapes, pSrc.bufCaps,
				hostCaps, hostCapShapes, bufCaps,
			)
		}
	}
	srcElem := DefaultConcreteShape(srcView.ElemShape)
	peNames, peShapes := buildPlyParamList(blockPars, []Shape{srcElem}, hostCaps, hostCapShapes, bufCaps)
	peRes, err := PartialEvalBody(l.corpus, plyBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   false,
		ForbidRuntimeBufferLoops: true,
		OpaqueMethods:            l.peOpaqueMethods(),
	})
	if err != nil {
		return LayVal{}, fmt.Errorf("in %s closure: %w", opName, err)
	}
	wantPair := PairShape(ScalarShape(KindInt), destElem)
	scatterIsArr := false
	scatterK := 1
	scatterPairShape := wantPair
	if peRes.OutShape.Kind == KindArray && peRes.OutShape.Elem != nil && peRes.OutShape.ArrayLen >= 1 {
		if _, ok := UnifyShapes(*peRes.OutShape.Elem, wantPair); !ok {
			return LayVal{}, fmt.Errorf("%s%s closure must return (I32, %s) or Arr[(I32, %s), K], got %s",
				formatLayExprPos(e), opName, destElem.String(), destElem.String(), peRes.OutShape.String())
		}
		scatterIsArr = true
		scatterK = peRes.OutShape.ArrayLen
		scatterPairShape = ArrayShape(scatterK, wantPair)
	} else {
		if _, ok := UnifyShapes(peRes.OutShape, wantPair); !ok {
			return LayVal{}, fmt.Errorf("%s%s closure must return (I32, %s) or Arr[(I32, %s), K], got %s",
				formatLayExprPos(e), opName, destElem.String(), destElem.String(), peRes.OutShape.String())
		}
	}
	// Re-run PE with concrete ReturnShape to enforce precision-scoped literal range guards on F32/F64.
	if _, err := PartialEvalBody(l.corpus, plyBody, false, Shape{}, peNames, peShapes, PEOptions{
		HoistInlineConstArrays:   false,
		ReturnShape:              &scatterPairShape,
		ForbidRuntimeBufferLoops: true,
		OpaqueMethods:            l.peOpaqueMethods(),
	}); err != nil {
		return LayVal{}, fmt.Errorf("in %s closure: %w", opName, err)
	}

	outID := l.freshBuf(destElem, destView.Dim, false, false)
	l.appendStmt(LayStmt{
		Kind:             LayStmtScatterAdd,
		ScatterDestBufID: destPhys,
		ScatterK:         scatterK,
		ScatterIsArr:     scatterIsArr,
		ScatterPairShape: scatterPairShape,
		Views:            []*LayBufView{srcView},
		BlockPars:        blockPars,
		PlyBody:          plyBody,
		HostCaps:         hostCaps,
		HostCapShapes:    hostCapShapes,
		BufCaps:          bufCaps,
		OutBufID:         outID,
		OutElemShape:     destElem,
		OutDim:           destView.Dim,
	})
	return LayVal{
		Kind: LayValBuf,
		View: &LayBufView{
			Kind:      LayViewPhysical,
			ElemShape: destElem,
			Dim:       destView.Dim,
			BufID:     outID,
		},
	}, nil
}

func (l *layLowerer) mulLayDimByConst(c int, d LayDim) LayDim {
	if d.HostVar != "" {
		hv := l.emitHostExpr(
			l.prim(ast.OpMul, astInt(c), astIdent(d.HostVar)),
			[]string{d.HostVar},
			[]Shape{ScalarShape(KindInt)},
			nil,
			ScalarShape(KindInt),
		)
		return LayDim{HostVar: hv.HostVar}
	}
	if d.Concrete > 0 {
		n := c * d.Concrete
		return LayDim{Concrete: n, Atoms: []string{strconv.Itoa(n)}}
	}
	atoms := make([]string, 0, 1+len(d.Atoms))
	atoms = append(atoms, strconv.Itoa(c))
	atoms = append(atoms, d.Atoms...)
	return LayDim{Atoms: atoms}
}

func (l *layLowerer) lowerLayEvolve(recv LayVal, args []LayVal, e ast.Expr, withAnchors bool) (LayVal, error) {
	op := ast.OpEvolve
	if withAnchors {
		op = ast.OpEvolveCheckpointed
	}
	opName := op.Format(l.dialect())
	if len(args) != 3 {
		return LayVal{}, fmt.Errorf("%s%s expects (state0, steps, checkpoints) { s => sNext }", formatLayExprPos(e), opName)
	}
	stepsH, err := l.packHostVal(args[0])
	if err != nil || DefaultConcreteShape(stepsH.HostShape).Kind != KindInt {
		return LayVal{}, fmt.Errorf("%s%s: steps must be I32, got %s", formatLayExprPos(e), opName, args[0].TypeString())
	}
	stepsC, err := l.coerceHostToConcrete(stepsH, ScalarShape(KindInt))
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: steps must be I32: %w", formatLayExprPos(e), opName, err)
	}
	if args[1].ConstExpr == nil || args[1].ConstExpr.Kind != ast.ExprInt || args[1].ConstExpr.IntVal < 1 {
		return LayVal{}, fmt.Errorf("%s%s: checkpoints must be a compile-time integer literal >= 1", formatLayExprPos(e), opName)
	}
	checkpoints := int(args[1].ConstExpr.IntVal)
	stepQ := args[2]
	if stepQ.Kind != LayValQuot || len(stepQ.BlockPars) != 1 {
		return LayVal{}, fmt.Errorf("%s%s: step must be a 1-parameter closure", formatLayExprPos(e), opName)
	}

	var slots []LayConvergeSlot
	var buildStateSkeleton func(v LayVal) (initV, inV, outV LayVal, err error)
	buildStateSkeleton = func(v LayVal) (LayVal, LayVal, LayVal, error) {
		if l.dialect() == ast.DialectScala && v.Kind == LayValPair && !l.canPackAsHostVal(v) {
			il, nl, ol, err := buildStateSkeleton(*v.Left)
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			ir, nr, or, err := buildStateSkeleton(*v.Right)
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			return LayVal{Kind: LayValPair, Left: &il, Right: &ir, TupleArity: v.TupleArity},
				LayVal{Kind: LayValPair, Left: &nl, Right: &nr, TupleArity: v.TupleArity},
				LayVal{Kind: LayValPair, Left: &ol, Right: &or, TupleArity: v.TupleArity},
				nil
		}
		if v.Kind == LayValContainer {
			initF := make([]LayVal, len(v.Fields))
			inF := make([]LayVal, len(v.Fields))
			outF := make([]LayVal, len(v.Fields))
			for i, f := range v.Fields {
				iv, nv, ov, err := buildStateSkeleton(f)
				if err != nil {
					return LayVal{}, LayVal{}, LayVal{}, err
				}
				initF[i] = iv
				inF[i] = nv
				outF[i] = ov
			}
			mk := func(flds []LayVal) LayVal {
				return LayVal{
					Kind:      LayValContainer,
					ShapeName: v.ShapeName,
					TypeArgs:  append([]LayDim(nil), v.TypeArgs...),
					SlotNames: append([]string(nil), v.SlotNames...),
					Fields:    flds,
				}
			}
			return mk(initF), mk(inF), mk(outF), nil
		}
		if l.isBufferVal(v) {
			if v.IsLazyView {
				return LayVal{}, LayVal{}, LayVal{}, fmt.Errorf("%s%s: state cannot contain an unmaterialized View (%s)", formatLayExprPos(e), opName, v.TypeString())
			}
			bv, err := v.AsBufView()
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			elemSh := DefaultConcreteShape(bv.ElemShape)
			initPhys := l.materializeViewToPhysical(bv)
			inID := l.freshBuf(elemSh, bv.Dim, false, false)
			outID := l.freshBuf(elemSh, bv.Dim, false, false)
			if bv.Is2D {
				mIn := l.bufs[inID]
				mIn.Is2D, mIn.RowsDim, mIn.ColsDim = true, bv.RowsDim, bv.ColsDim
				l.bufs[inID] = mIn
				mOut := l.bufs[outID]
				mOut.Is2D, mOut.RowsDim, mOut.ColsDim = true, bv.RowsDim, bv.ColsDim
				l.bufs[outID] = mOut
			}
			slots = append(slots, LayConvergeSlot{
				IsBuf:     true,
				ElemShape: elemSh,
				Dim:       bv.Dim,
				Is2D:      bv.Is2D,
				RowsDim:   bv.RowsDim,
				ColsDim:   bv.ColsDim,
				InitID:    initPhys,
				InID:      inID,
				OutID:     outID,
			})
			mkBuf := func(id string) LayVal {
				return LayVal{
					Kind: LayValBuf,
					View: &LayBufView{
						Kind:      LayViewPhysical,
						ElemShape: elemSh,
						Dim:       bv.Dim,
						Is2D:      bv.Is2D,
						RowsDim:   bv.RowsDim,
						ColsDim:   bv.ColsDim,
						BufID:     id,
					},
				}
			}
			return mkBuf(initPhys), mkBuf(inID), mkBuf(outID), nil
		}
		hv, err := l.packHostVal(v)
		if err != nil {
			return LayVal{}, LayVal{}, LayVal{}, fmt.Errorf("%s%s: unsupported state %s", formatLayExprPos(e), opName, v.TypeString())
		}
		hSh := DefaultConcreteShape(hv.HostShape)
		hvC, err := l.coerceHostToConcrete(hv, hSh)
		if err != nil {
			return LayVal{}, LayVal{}, LayVal{}, err
		}
		inHV := l.freshHostVar(hSh)
		outHV := l.freshHostVar(hSh)
		slots = append(slots, LayConvergeSlot{
			IsBuf:     false,
			HostShape: hSh,
			InitID:    hvC.HostVar,
			InID:      inHV,
			OutID:     outHV,
		})
		return hvC, LayVal{Kind: LayValHost, HostVar: inHV, HostShape: hSh}, LayVal{Kind: LayValHost, HostVar: outHV, HostShape: hSh}, nil
	}

	initVal, inVal, outVal, err := buildStateSkeleton(recv)
	if err != nil {
		return LayVal{}, err
	}

	parentStmts := l.stmts
	l.stmts = nil
	stepEnv := stepQ.BlockEnv.clone()
	stepEnv.vars[stepQ.BlockPars[0]] = inVal
	nextRaw, err := l.evalBody(*stepQ.BlockBody, stepEnv)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s step: %w", formatLayExprPos(e), opName, err)
	}

	slotIdx := 0
	var bindNextVal func(skel, nv LayVal) (LayVal, error)
	bindNextVal = func(skel, nv LayVal) (LayVal, error) {
		switch skel.Kind {
		case LayValPair:
			if nv.Kind != LayValPair {
				return LayVal{}, fmt.Errorf("step sNext %s does not match state tuple %s", nv.TypeString(), skel.TypeString())
			}
			nl, err := bindNextVal(*skel.Left, *nv.Left)
			if err != nil {
				return LayVal{}, err
			}
			nr, err := bindNextVal(*skel.Right, *nv.Right)
			if err != nil {
				return LayVal{}, err
			}
			return LayVal{Kind: LayValPair, Left: &nl, Right: &nr, TupleArity: skel.TupleArity}, nil
		case LayValContainer:
			if nv.Kind != LayValContainer || nv.ShapeName != skel.ShapeName || len(nv.Fields) != len(skel.Fields) {
				return LayVal{}, fmt.Errorf("step sNext %s does not match container state %s", nv.TypeString(), skel.TypeString())
			}
			nf := make([]LayVal, len(skel.Fields))
			for i := range skel.Fields {
				f, err := bindNextVal(skel.Fields[i], nv.Fields[i])
				if err != nil {
					return LayVal{}, err
				}
				nf[i] = f
			}
			return LayVal{
				Kind:      LayValContainer,
				ShapeName: skel.ShapeName,
				TypeArgs:  append([]LayDim(nil), skel.TypeArgs...),
				SlotNames: append([]string(nil), skel.SlotNames...),
				Fields:    nf,
			}, nil
		case LayValBuf:
			sl := &slots[slotIdx]
			slotIdx++
			bv, err := nv.AsBufView()
			if err != nil {
				return LayVal{}, fmt.Errorf("step sNext slot expects Buf, got %s", nv.TypeString())
			}
			if !bv.Dim.Equal(sl.Dim) {
				return LayVal{}, fmt.Errorf("step sNext buffer dimension %s does not match %s", bv.Dim.Display(), sl.Dim.Display())
			}
			if u, ok := UnifyShapes(bv.ElemShape, sl.ElemShape); !ok || !DefaultConcreteShape(u).Equal(sl.ElemShape) {
				return LayVal{}, fmt.Errorf("step sNext buffer element %s does not match %s", bv.ElemShape.String(), sl.ElemShape.String())
			}
			physID := l.materializeViewToPhysical(bv)
			sl.NextID = physID
			return LayVal{
				Kind: LayValBuf,
				View: &LayBufView{
					Kind:      LayViewPhysical,
					ElemShape: sl.ElemShape,
					Dim:       sl.Dim,
					Is2D:      sl.Is2D,
					RowsDim:   sl.RowsDim,
					ColsDim:   sl.ColsDim,
					BufID:     physID,
				},
			}, nil
		case LayValHost:
			sl := &slots[slotIdx]
			slotIdx++
			nh, err := l.packHostVal(nv)
			if err != nil {
				return LayVal{}, fmt.Errorf("step sNext expects host %s, got %s", sl.HostShape.String(), nv.TypeString())
			}
			nhC, err := l.coerceHostToConcrete(nh, sl.HostShape)
			if err != nil {
				return LayVal{}, err
			}
			sl.NextID = nhC.HostVar
			return nhC, nil
		}
		return LayVal{}, fmt.Errorf("unsupported evolve state kind %v", skel.Kind)
	}

	nextVal, err := bindNextVal(inVal, nextRaw)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s: %w", formatLayExprPos(e), opName, err)
	}
	stepStmts := l.stmts
	l.stmts = parentStmts

	var anchorBufIDs []string
	var anchorVals []LayVal
	if withAnchors {
		cDim := LayDim{Concrete: checkpoints, Atoms: []string{strconv.Itoa(checkpoints)}}
		anchorBufIDs = make([]string, len(slots))
		anchorVals = make([]LayVal, len(slots))
		for i, sl := range slots {
			if sl.IsBuf {
				ancDim := l.mulLayDimByConst(checkpoints, sl.Dim)
				ancID := l.freshBuf(sl.ElemShape, ancDim, false, false)
				m := l.bufs[ancID]
				m.Is2D = true
				m.RowsDim = cDim
				m.ColsDim = sl.Dim
				l.bufs[ancID] = m
				anchorBufIDs[i] = ancID
				anchorVals[i] = LayVal{
					Kind: LayValBuf,
					View: &LayBufView{
						Kind:      LayViewPhysical,
						ElemShape: sl.ElemShape,
						Dim:       ancDim,
						Is2D:      true,
						RowsDim:   cDim,
						ColsDim:   sl.Dim,
						BufID:     ancID,
					},
				}
			} else {
				ancID := l.freshBuf(sl.HostShape, cDim, false, false)
				anchorBufIDs[i] = ancID
				anchorVals[i] = LayVal{
					Kind: LayValBuf,
					View: &LayBufView{
						Kind:      LayViewPhysical,
						ElemShape: sl.HostShape,
						Dim:       cDim,
						BufID:     ancID,
					},
				}
			}
		}
	}

	l.appendStmt(LayStmt{
		Kind:               LayStmtEvolve,
		EvolveStepsHostVar: stepsC.HostVar,
		EvolveCheckpoints:  checkpoints,
		EvolveStepStmts:    stepStmts,
		EvolveSlots:        slots,
		EvolveAnchorBufIDs: anchorBufIDs,
		EvolveInitVal:      initVal,
		EvolveInVal:        inVal,
		EvolveNextVal:      nextVal,
		EvolveOutVal:       outVal,
	})
	if !withAnchors {
		return outVal, nil
	}
	if len(anchorVals) == 0 {
		return LayVal{}, fmt.Errorf("%s%s: state must contain at least one leaf", formatLayExprPos(e), opName)
	}
	ancPack := packLayValTuple(anchorVals)
	return LayVal{Kind: LayValPair, Left: &outVal, Right: &ancPack, TupleArity: 2}, nil
}

func packLayValTuple(vals []LayVal) LayVal {
	if len(vals) == 1 {
		return vals[0]
	}
	n := len(vals)
	cur := vals[n-1]
	for i := n - 2; i >= 0; i-- {
		lhs := vals[i]
		rhs := cur
		cur = LayVal{Kind: LayValPair, Left: &lhs, Right: &rhs, TupleArity: 2}
	}
	return cur
}

func flattenLayValBuffers(v LayVal, out *[]*LayBufView) error {
	if v.Kind == LayValPair {
		if err := flattenLayValBuffers(*v.Left, out); err != nil {
			return err
		}
		return flattenLayValBuffers(*v.Right, out)
	}
	bv, err := v.AsBufView()
	if err != nil {
		return err
	}
	*out = append(*out, bv)
	return nil
}

func (l *layLowerer) lowerLayEvolveBwd(recv LayVal, args []LayVal, e ast.Expr) (LayVal, error) {
	opName := ast.OpEvolveBwd.Format(l.dialect())
	if len(args) != 5 {
		return LayVal{}, fmt.Errorf("%s%s expects (anchors, dOut, steps, checkpoints)(stepFwd, stepBwd)", formatLayExprPos(e), opName)
	}
	var ancViews []*LayBufView
	if err := flattenLayValBuffers(recv, &ancViews); err != nil || len(ancViews) == 0 {
		return LayVal{}, fmt.Errorf("%s%s: invalid anchors argument: %v", formatLayExprPos(e), opName, err)
	}
	stepsH, err := l.packHostVal(args[1])
	if err != nil || DefaultConcreteShape(stepsH.HostShape).Kind != KindInt {
		return LayVal{}, fmt.Errorf("%s%s: steps must be I32, got %s", formatLayExprPos(e), opName, args[1].TypeString())
	}
	stepsC, err := l.coerceHostToConcrete(stepsH, ScalarShape(KindInt))
	if err != nil {
		return LayVal{}, fmt.Errorf("%s%s: steps must be I32: %w", formatLayExprPos(e), opName, err)
	}
	if args[2].ConstExpr == nil || args[2].ConstExpr.Kind != ast.ExprInt || args[2].ConstExpr.IntVal < 1 {
		return LayVal{}, fmt.Errorf("%s%s: checkpoints must be a compile-time integer literal >= 1", formatLayExprPos(e), opName)
	}
	checkpoints := int(args[2].ConstExpr.IntVal)
	fwdQ := args[3]
	if fwdQ.Kind != LayValQuot || len(fwdQ.BlockPars) != 1 {
		return LayVal{}, fmt.Errorf("%s%s: stepFwd must be a 1-parameter closure", formatLayExprPos(e), opName)
	}
	bwdQ := args[4]
	if bwdQ.Kind != LayValQuot || (len(bwdQ.BlockPars) != 2 && len(bwdQ.BlockPars) != 1) {
		return LayVal{}, fmt.Errorf("%s%s: stepBwd must be a 2-parameter closure (s, dSNext)", formatLayExprPos(e), opName)
	}

	// Build primal state slots from anchor buffers: Buf2D[Elem, C, N] -> buffer slot; Buf[Host, C] -> host slot.
	anchorBufIDs := make([]string, len(ancViews))
	primalSlots := make([]LayConvergeSlot, len(ancViews))
	primalInVals := make([]LayVal, len(ancViews))
	for i, av := range ancViews {
		anchorBufIDs[i] = l.materializeViewToPhysical(av)
		elemSh := DefaultConcreteShape(av.ElemShape)
		if av.Is2D {
			inID := l.freshBuf(elemSh, av.ColsDim, false, false)
			primalSlots[i] = LayConvergeSlot{
				IsBuf:     true,
				ElemShape: elemSh,
				Dim:       av.ColsDim,
				InID:      inID,
			}
			primalInVals[i] = LayVal{
				Kind: LayValBuf,
				View: &LayBufView{
					Kind:      LayViewPhysical,
					ElemShape: elemSh,
					Dim:       av.ColsDim,
					BufID:     inID,
				},
			}
		} else {
			inHV := l.freshHostVar(elemSh)
			primalSlots[i] = LayConvergeSlot{
				IsBuf:     false,
				HostShape: elemSh,
				InID:      inHV,
			}
			primalInVals[i] = LayVal{Kind: LayValHost, HostVar: inHV, HostShape: elemSh}
		}
	}
	slotIdx := 0
	var mirrorAncTuple func(v LayVal) LayVal
	mirrorAncTuple = func(v LayVal) LayVal {
		if v.Kind == LayValPair {
			l := mirrorAncTuple(*v.Left)
			r := mirrorAncTuple(*v.Right)
			return LayVal{Kind: LayValPair, Left: &l, Right: &r, TupleArity: v.TupleArity}
		}
		res := primalInVals[slotIdx]
		slotIdx++
		return res
	}
	flatSInVal := mirrorAncTuple(recv)

	// Build cotangent state slots (`dOut` -> `dSIn` -> `dSNext` -> `dS0Out`):
	var cotSlots []LayConvergeSlot
	var buildCotSkeleton func(v LayVal) (initV, inV, outV LayVal, err error)
	buildCotSkeleton = func(v LayVal) (LayVal, LayVal, LayVal, error) {
		if l.dialect() == ast.DialectScala && v.Kind == LayValPair && !l.canPackAsHostVal(v) {
			il, nl, ol, err := buildCotSkeleton(*v.Left)
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			ir, nr, or, err := buildCotSkeleton(*v.Right)
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			return LayVal{Kind: LayValPair, Left: &il, Right: &ir, TupleArity: v.TupleArity},
				LayVal{Kind: LayValPair, Left: &nl, Right: &nr, TupleArity: v.TupleArity},
				LayVal{Kind: LayValPair, Left: &ol, Right: &or, TupleArity: v.TupleArity},
				nil
		}
		if v.Kind == LayValContainer {
			initF := make([]LayVal, len(v.Fields))
			inF := make([]LayVal, len(v.Fields))
			outF := make([]LayVal, len(v.Fields))
			for i, f := range v.Fields {
				iv, nv, ov, err := buildCotSkeleton(f)
				if err != nil {
					return LayVal{}, LayVal{}, LayVal{}, err
				}
				initF[i], inF[i], outF[i] = iv, nv, ov
			}
			mk := func(flds []LayVal) LayVal {
				return LayVal{
					Kind:      LayValContainer,
					ShapeName: v.ShapeName,
					TypeArgs:  append([]LayDim(nil), v.TypeArgs...),
					SlotNames: append([]string(nil), v.SlotNames...),
					Fields:    flds,
				}
			}
			return mk(initF), mk(inF), mk(outF), nil
		}
		if l.isBufferVal(v) {
			bv, err := v.AsBufView()
			if err != nil {
				return LayVal{}, LayVal{}, LayVal{}, err
			}
			elemSh := DefaultConcreteShape(bv.ElemShape)
			initPhys := l.materializeViewToPhysical(bv)
			inID := l.freshBuf(elemSh, bv.Dim, false, false)
			outID := l.freshBuf(elemSh, bv.Dim, false, false)
			if bv.Is2D {
				mIn := l.bufs[inID]
				mIn.Is2D, mIn.RowsDim, mIn.ColsDim = true, bv.RowsDim, bv.ColsDim
				l.bufs[inID] = mIn
				mOut := l.bufs[outID]
				mOut.Is2D, mOut.RowsDim, mOut.ColsDim = true, bv.RowsDim, bv.ColsDim
				l.bufs[outID] = mOut
			}
			cotSlots = append(cotSlots, LayConvergeSlot{
				IsBuf:     true,
				ElemShape: elemSh,
				Dim:       bv.Dim,
				Is2D:      bv.Is2D,
				RowsDim:   bv.RowsDim,
				ColsDim:   bv.ColsDim,
				InitID:    initPhys,
				InID:      inID,
				OutID:     outID,
			})
			mkBuf := func(id string) LayVal {
				return LayVal{
					Kind: LayValBuf,
					View: &LayBufView{
						Kind:      LayViewPhysical,
						ElemShape: elemSh,
						Dim:       bv.Dim,
						Is2D:      bv.Is2D,
						RowsDim:   bv.RowsDim,
						ColsDim:   bv.ColsDim,
						BufID:     id,
					},
				}
			}
			return mkBuf(initPhys), mkBuf(inID), mkBuf(outID), nil
		}
		hv, err := l.packHostVal(v)
		if err != nil {
			return LayVal{}, LayVal{}, LayVal{}, fmt.Errorf("%s%s: unsupported dOut %s", formatLayExprPos(e), opName, v.TypeString())
		}
		hSh := DefaultConcreteShape(hv.HostShape)
		hvC, err := l.coerceHostToConcrete(hv, hSh)
		if err != nil {
			return LayVal{}, LayVal{}, LayVal{}, err
		}
		inHV := l.freshHostVar(hSh)
		outHV := l.freshHostVar(hSh)
		cotSlots = append(cotSlots, LayConvergeSlot{
			IsBuf:     false,
			HostShape: hSh,
			InitID:    hvC.HostVar,
			InID:      inHV,
			OutID:     outHV,
		})
		return hvC, LayVal{Kind: LayValHost, HostVar: inHV, HostShape: hSh}, LayVal{Kind: LayValHost, HostVar: outHV, HostShape: hSh}, nil
	}
	_, dInVal, dOutResVal, err := buildCotSkeleton(args[0])
	if err != nil {
		return LayVal{}, err
	}

	// Helper to bind a step output LayVal to existing slots' NextID:
	bindSlotNexts := func(targetSlots []LayConvergeSlot, skel, nv LayVal) error {
		idx := 0
		var walk func(sk, val LayVal) error
		walk = func(sk, val LayVal) error {
			switch sk.Kind {
			case LayValPair:
				if val.Kind != LayValPair {
					return fmt.Errorf("expected tuple matching %s, got %s", sk.TypeString(), val.TypeString())
				}
				if err := walk(*sk.Left, *val.Left); err != nil {
					return err
				}
				return walk(*sk.Right, *val.Right)
			case LayValContainer:
				if val.Kind != LayValContainer || val.ShapeName != sk.ShapeName || len(val.Fields) != len(sk.Fields) {
					return fmt.Errorf("expected container %s, got %s", sk.ShapeName, val.TypeString())
				}
				for i := range sk.Fields {
					if err := walk(sk.Fields[i], val.Fields[i]); err != nil {
						return err
					}
				}
				return nil
			case LayValBuf:
				sl := &targetSlots[idx]
				idx++
				bv, err := val.AsBufView()
				if err != nil {
					return err
				}
				sl.NextID = l.materializeViewToPhysical(bv)
				return nil
			case LayValHost:
				sl := &targetSlots[idx]
				idx++
				nh, err := l.packHostVal(val)
				if err != nil {
					return err
				}
				nhC, err := l.coerceHostToConcrete(nh, sl.HostShape)
				if err != nil {
					return err
				}
				sl.NextID = nhC.HostVar
				return nil
			}
			return fmt.Errorf("unsupported slot kind %v", sk.Kind)
		}
		return walk(skel, nv)
	}

	// 1. Lower `stepFwd` closure:
	parentStmts := l.stmts
	l.stmts = nil
	fwdEnv := fwdQ.BlockEnv.clone()
	fwdEnv.vars[fwdQ.BlockPars[0]] = flatSInVal
	fwdNextRaw, err := l.evalBody(*fwdQ.BlockBody, fwdEnv)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s stepFwd: %w", formatLayExprPos(e), opName, err)
	}
	if err := bindSlotNexts(primalSlots, flatSInVal, fwdNextRaw); err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s stepFwd: %w", formatLayExprPos(e), opName, err)
	}
	fwdStepStmts := l.stmts

	// 2. Lower `stepBwd` closure `(flatS, dSNext) => (dS, dOuter)`:
	l.stmts = nil
	bwdEnv := bwdQ.BlockEnv.clone()
	if len(bwdQ.BlockPars) == 2 {
		bwdEnv.vars[bwdQ.BlockPars[0]] = flatSInVal
		bwdEnv.vars[bwdQ.BlockPars[1]] = dInVal
	} else {
		p := LayVal{Kind: LayValPair, Left: &flatSInVal, Right: &dInVal, TupleArity: 2}
		bwdEnv.vars[bwdQ.BlockPars[0]] = p
	}
	bwdRaw, err := l.evalBody(*bwdQ.BlockBody, bwdEnv)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s stepBwd: %w", formatLayExprPos(e), opName, err)
	}
	dSRaw, err := l.projectLayTuple(bwdRaw, 1)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s stepBwd must return (dS, dOuter): %w", formatLayExprPos(e), opName, err)
	}
	dOuterRaw, err := l.projectLayTuple(bwdRaw, 2)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s stepBwd must return (dS, dOuter): %w", formatLayExprPos(e), opName, err)
	}
	if err := bindSlotNexts(cotSlots, dInVal, dSRaw); err != nil {
		l.stmts = parentStmts
		return LayVal{}, fmt.Errorf("%s%s stepBwd dS: %w", formatLayExprPos(e), opName, err)
	}

	// Build outer-parameter accumulator slots from `dOuterRaw`:
	var outerSlots []LayConvergeSlot
	var buildOuterAcc func(v LayVal) (LayVal, error)
	buildOuterAcc = func(v LayVal) (LayVal, error) {
		if l.dialect() == ast.DialectScala && v.Kind == LayValPair && !l.canPackAsHostVal(v) {
			lOut, err := buildOuterAcc(*v.Left)
			if err != nil {
				return LayVal{}, err
			}
			rOut, err := buildOuterAcc(*v.Right)
			if err != nil {
				return LayVal{}, err
			}
			return LayVal{Kind: LayValPair, Left: &lOut, Right: &rOut, TupleArity: v.TupleArity}, nil
		}
		if v.Kind == LayValContainer {
			outF := make([]LayVal, len(v.Fields))
			for i, f := range v.Fields {
				fo, err := buildOuterAcc(f)
				if err != nil {
					return LayVal{}, err
				}
				outF[i] = fo
			}
			return LayVal{
				Kind:      LayValContainer,
				ShapeName: v.ShapeName,
				TypeArgs:  append([]LayDim(nil), v.TypeArgs...),
				SlotNames: append([]string(nil), v.SlotNames...),
				Fields:    outF,
			}, nil
		}
		if l.isBufferVal(v) {
			bv, err := v.AsBufView()
			if err != nil {
				return LayVal{}, err
			}
			elemSh := DefaultConcreteShape(bv.ElemShape)
			nextPhys := l.materializeViewToPhysical(bv)
			outID := l.freshBuf(elemSh, bv.Dim, false, false)
			if bv.Is2D {
				mOut := l.bufs[outID]
				mOut.Is2D, mOut.RowsDim, mOut.ColsDim = true, bv.RowsDim, bv.ColsDim
				l.bufs[outID] = mOut
			}
			outerSlots = append(outerSlots, LayConvergeSlot{
				IsBuf:     true,
				ElemShape: elemSh,
				Dim:       bv.Dim,
				Is2D:      bv.Is2D,
				RowsDim:   bv.RowsDim,
				ColsDim:   bv.ColsDim,
				NextID:    nextPhys,
				OutID:     outID,
			})
			return LayVal{
				Kind: LayValBuf,
				View: &LayBufView{
					Kind:      LayViewPhysical,
					ElemShape: elemSh,
					Dim:       bv.Dim,
					Is2D:      bv.Is2D,
					RowsDim:   bv.RowsDim,
					ColsDim:   bv.ColsDim,
					BufID:     outID,
				},
			}, nil
		}
		nh, err := l.packHostVal(v)
		if err != nil {
			return LayVal{}, fmt.Errorf("%s%s: unsupported dOuter %s", formatLayExprPos(e), opName, v.TypeString())
		}
		hSh := DefaultConcreteShape(nh.HostShape)
		nhC, err := l.coerceHostToConcrete(nh, hSh)
		if err != nil {
			return LayVal{}, err
		}
		outHV := l.freshHostVar(hSh)
		outerSlots = append(outerSlots, LayConvergeSlot{
			IsBuf:     false,
			HostShape: hSh,
			NextID:    nhC.HostVar,
			OutID:     outHV,
		})
		return LayVal{Kind: LayValHost, HostVar: outHV, HostShape: hSh}, nil
	}
	dOuterOutVal, err := buildOuterAcc(dOuterRaw)
	if err != nil {
		l.stmts = parentStmts
		return LayVal{}, err
	}
	bwdStepStmts := l.stmts
	l.stmts = parentStmts

	l.appendStmt(LayStmt{
		Kind:                LayStmtEvolveBwd,
		EvolveStepsHostVar:  stepsC.HostVar,
		EvolveCheckpoints:   checkpoints,
		EvolveAnchorBufIDs:  anchorBufIDs,
		EvolveSlots:         primalSlots,
		EvolveStepStmts:     fwdStepStmts,
		EvolveBwdCotSlots:   cotSlots,
		EvolveBwdOuterSlots: outerSlots,
		EvolveBwdStepStmts:  bwdStepStmts,
	})
	return LayVal{Kind: LayValPair, Left: &dOutResVal, Right: &dOuterOutVal, TupleArity: 2}, nil
}

// =============================================================================
// Zero-DRAM View Chain Fusion & Automatic Per-Thread Loop-Invariant Code Motion
// =============================================================================

// extractFusedZeroDRAMView collapses consecutive `LayViewMap` and `LayViewZip`-of-`LayViewMap`
// pipelines (including `LayViewGrid2D*` wrappers in `tabulate2d`) into a single elementwise
// closure over a map-free base view without introducing intermediate DRAM buffers (leaving
// `LayViewShift3D` lazy so 3D stencil views keep 0 DRAM overhead).
func extractFusedZeroDRAMView(vw *LayBufView, seq *int) extractedViewPipeline {
	if vw == nil {
		return extractedViewPipeline{}
	}
	switch vw.Kind {
	case LayViewPhysical, LayViewIota, LayViewShift3D:
		return extractedViewPipeline{baseView: vw}

	case LayViewGrid2DRow, LayViewGrid2DCol:
		inner := extractFusedZeroDRAMView(vw.Base, seq)
		if !inner.hasMap {
			return extractedViewPipeline{baseView: vw}
		}
		cp := *vw
		cp.Base = inner.baseView
		cp.ElemShape = inner.baseView.ElemShape
		return extractedViewPipeline{
			baseView:      &cp,
			hasMap:        true,
			parName:       inner.parName,
			body:          inner.body,
			hostCaps:      inner.hostCaps,
			hostCapShapes: inner.hostCapShapes,
			bufCaps:       inner.bufCaps,
		}

	case LayViewMap:
		inner := extractFusedZeroDRAMView(vw.Base, seq)
		hc, hs, bc := mergeViewCaptures(
			inner.hostCaps, inner.hostCapShapes, inner.bufCaps,
			vw.MapHostCaps, vw.MapCapShapes, vw.MapBufCaps,
		)
		if !inner.hasMap {
			*seq++
			freshPar := fmt.Sprintf("_vmp_%d", *seq)
			bRenamed := substIdentsInBody(
				alphaRenameBodyLocals(vw.MapBody, fmt.Sprintf("_vmb%d_", *seq)),
				map[string]ast.Expr{vw.MapPar: astIdent(freshPar)},
				nil,
			)
			return extractedViewPipeline{
				baseView:      inner.baseView,
				hasMap:        true,
				parName:       freshPar,
				body:          bRenamed,
				hostCaps:      hc,
				hostCapShapes: hs,
				bufCaps:       bc,
			}
		}
		fusedBody := prependPipelineToBody(vw.MapPar, inner.parName, inner.body, vw.MapBody, seq)
		return extractedViewPipeline{
			baseView:      inner.baseView,
			hasMap:        true,
			parName:       inner.parName,
			body:          fusedBody,
			hostCaps:      hc,
			hostCapShapes: hs,
			bufCaps:       bc,
		}

	case LayViewZip:
		isExplicitFlatTuple := vw.ElemShape.TupleArity >= 2
		arity := vw.ElemShape.TupleArity
		if arity < 2 {
			arity = 2
		}
		children := make([]*LayBufView, 0, arity)
		cur := vw
		for i := 0; i < arity-1 && cur != nil && cur.Kind == LayViewZip && cur.Left != nil && cur.Right != nil; i++ {
			children = append(children, cur.Left)
			cur = cur.Right
		}
		if cur == nil || len(children) != arity-1 {
			return extractedViewPipeline{baseView: vw}
		}
		children = append(children, cur)

		pipes := make([]extractedViewPipeline, arity)
		baseViews := make([]*LayBufView, arity)
		anyMap := false
		var hc []string
		var hs []Shape
		var bc []LayCapturedBuf
		for i, ch := range children {
			pipes[i] = extractFusedZeroDRAMView(ch, seq)
			baseViews[i] = pipes[i].baseView
			if pipes[i].hasMap {
				anyMap = true
				hc, hs, bc = mergeViewCaptures(hc, hs, bc, pipes[i].hostCaps, pipes[i].hostCapShapes, pipes[i].bufCaps)
			}
		}
		if !anyMap {
			return extractedViewPipeline{baseView: vw}
		}
		var cleanZip *LayBufView
		if !isExplicitFlatTuple {
			cleanZip = &LayBufView{
				Kind:      LayViewZip,
				ElemShape: PairShape(baseViews[0].ElemShape, baseViews[1].ElemShape),
				Dim:       vw.Dim,
				Left:      baseViews[0],
				Right:     baseViews[1],
			}
		} else {
			var err error
			cleanZip, err = zipLayBufViews(baseViews)
			if err != nil {
				return extractedViewPipeline{baseView: vw}
			}
		}
		*seq++
		zPar := fmt.Sprintf("_vzp_%d", *seq)
		slotVars := make([]string, arity)
		for i := 0; i < arity; i++ {
			slotVars[i] = fmt.Sprintf("_vzs_%d_%d", *seq, i)
		}
		temps := append([]string(nil), slotVars...)
		asgns := []ast.AssignStmt{{
			TuplePat:         slotVars,
			StrictTupleArity: isExplicitFlatTuple,
			Value:            astIdent(zPar),
		}}
		resElems := make([]ast.Expr, arity)
		for i, p := range pipes {
			if p.hasMap {
				pb := substIdentsInBody(p.body, map[string]ast.Expr{p.parName: astIdent(slotVars[i])}, nil)
				temps = append(temps, pb.Temps...)
				asgns = append(asgns, pb.Assigns...)
				resElems[i] = pb.Result
			} else {
				resElems[i] = astIdent(slotVars[i])
			}
		}
		return extractedViewPipeline{
			baseView: cleanZip,
			hasMap:   true,
			parName:  zPar,
			body: ast.Body{
				Temps:   temps,
				Assigns: asgns,
				Result:  astMakeTuple(resElems),
			},
			hostCaps:      hc,
			hostCapShapes: hs,
			bufCaps:       bc,
		}
	}
	return extractedViewPipeline{baseView: vw}
}

func licmExprHasComputeOp(e ast.Expr) bool {
	switch e.Kind {
	case ast.ExprTuple:
		for _, el := range e.Tuple {
			if licmExprHasComputeOp(el) {
				return true
			}
		}
		return false
	case ast.ExprBlock:
		return true
	case ast.ExprSend:
		switch e.SendKind {
		case ast.SendModuleMethod:
			return true
		case ast.SendShapeCtor:
			for _, arg := range e.Args {
				if licmExprHasComputeOp(arg) {
					return true
				}
			}
			return false
		case ast.SendShapeFromTuple:
			return len(e.Args) > 0 && licmExprHasComputeOp(e.Args[0])
		case ast.SendValue:
			op := e.EffectiveOp()
			if op == ast.OpNone && len(e.Args) == 0 && e.Selector != "" {
				return e.Receiver != nil && licmExprHasComputeOp(*e.Receiver)
			}
			if (op == ast.OpToF32 || op == ast.OpToF64) && len(e.Args) == 0 && e.Receiver != nil && e.Receiver.Kind == ast.ExprFloat {
				return false
			}
			if op == ast.OpArrLit {
				for _, arg := range e.Args {
					if licmExprHasComputeOp(arg) {
						return true
					}
				}
				return false
			}
			return true
		}
	}
	return false
}

func licmExprRefsFreeVarOrLoop(e ast.Expr, shadowed map[string]bool) bool {
	switch e.Kind {
	case ast.ExprIdent:
		return !e.IsConst && !shadowed[e.Sym]
	case ast.ExprTuple:
		for _, el := range e.Tuple {
			if licmExprRefsFreeVarOrLoop(el, shadowed) {
				return true
			}
		}
		return false
	case ast.ExprBlock:
		return true
	case ast.ExprSend:
		if e.SendKind == ast.SendValue && e.Receiver != nil && licmExprRefsFreeVarOrLoop(*e.Receiver, shadowed) {
			return true
		}
		for _, arg := range e.Args {
			if licmExprRefsFreeVarOrLoop(arg, shadowed) {
				return true
			}
		}
		return false
	}
	return false
}

func licmIsWorthHoisting(e ast.Expr, shadowed map[string]bool) bool {
	return licmExprHasComputeOp(e) && licmExprRefsFreeVarOrLoop(e, shadowed)
}

// licmExprRefsShadowed reports whether `e` has any free identifier reference to a symbol in `shadowed`,
// accounting for nested `ExprBlock` parameters and local temps that re-bind the same name inner-lexically.
func licmExprRefsShadowed(e ast.Expr, shadowed map[string]bool) bool {
	if len(shadowed) == 0 {
		return false
	}
	switch e.Kind {
	case ast.ExprIdent:
		return !e.IsConst && shadowed[e.Sym]
	case ast.ExprTuple:
		for _, el := range e.Tuple {
			if licmExprRefsShadowed(el, shadowed) {
				return true
			}
		}
		return false
	case ast.ExprBlock:
		if e.BlockBody == nil {
			return false
		}
		nextShadow := make(map[string]bool, len(shadowed))
		for k, v := range shadowed {
			if v {
				nextShadow[k] = true
			}
		}
		for _, bp := range e.BlockPars {
			delete(nextShadow, bp)
		}
		for _, t := range e.BlockBody.Temps {
			delete(nextShadow, t)
		}
		if len(nextShadow) == 0 {
			return false
		}
		for _, as := range e.BlockBody.Assigns {
			if licmExprRefsShadowed(as.Value, nextShadow) {
				return true
			}
		}
		return licmExprRefsShadowed(e.BlockBody.Result, nextShadow)
	case ast.ExprSend:
		if e.SendKind == ast.SendValue && e.Receiver != nil && licmExprRefsShadowed(*e.Receiver, shadowed) {
			return true
		}
		for _, arg := range e.Args {
			if licmExprRefsShadowed(arg, shadowed) {
				return true
			}
		}
		return false
	}
	return false
}

func licmToHostInvariantExpr(e ast.Expr, invEnv map[string]ast.Expr, localBound map[string]bool, outerShadowed map[string]bool) (ast.Expr, bool) {
	switch e.Kind {
	case ast.ExprInt, ast.ExprFloat, ast.ExprBool, ast.ExprZeroCot, ast.ExprSymbol:
		return e, true
	case ast.ExprSelf:
		return ast.Expr{}, false
	case ast.ExprIdent:
		if e.IsConst || localBound[e.Sym] {
			return e, true
		}
		if outerShadowed[e.Sym] {
			return ast.Expr{}, false
		}
		if he, ok := invEnv[e.Sym]; ok {
			return he, true
		}
		return ast.Expr{}, false
	case ast.ExprTuple:
		els := make([]ast.Expr, len(e.Tuple))
		for i, el := range e.Tuple {
			he, ok := licmToHostInvariantExpr(el, invEnv, localBound, outerShadowed)
			if !ok {
				return ast.Expr{}, false
			}
			els[i] = he
		}
		e.Tuple = els
		return e, true
	case ast.ExprBlock:
		if e.BlockBody == nil {
			return ast.Expr{}, false
		}
		inner := make(map[string]bool, len(localBound)+len(e.BlockPars)+len(e.BlockBody.Temps))
		for k, v := range localBound {
			inner[k] = v
		}
		for _, bp := range e.BlockPars {
			inner[bp] = true
		}
		for _, t := range e.BlockBody.Temps {
			inner[t] = true
		}
		asgns := make([]ast.AssignStmt, len(e.BlockBody.Assigns))
		for i, a := range e.BlockBody.Assigns {
			hv, ok := licmToHostInvariantExpr(a.Value, invEnv, inner, outerShadowed)
			if !ok {
				return ast.Expr{}, false
			}
			a.Value = hv
			asgns[i] = a
		}
		hRes, ok := licmToHostInvariantExpr(e.BlockBody.Result, invEnv, inner, outerShadowed)
		if !ok {
			return ast.Expr{}, false
		}
		nb := ast.Body{
			Temps:   append([]string(nil), e.BlockBody.Temps...),
			Assigns: asgns,
			Result:  hRes,
		}
		e.BlockBody = &nb
		return e, true
	case ast.ExprSend:
		if e.SendKind == ast.SendValue && e.Receiver != nil {
			hr, ok := licmToHostInvariantExpr(*e.Receiver, invEnv, localBound, outerShadowed)
			if !ok {
				return ast.Expr{}, false
			}
			e.Receiver = &hr
		}
		if len(e.Args) > 0 {
			args := make([]ast.Expr, len(e.Args))
			for i, arg := range e.Args {
				ha, ok := licmToHostInvariantExpr(arg, invEnv, localBound, outerShadowed)
				if !ok {
					return ast.Expr{}, false
				}
				args[i] = ha
			}
			e.Args = args
		}
		return e, true
	}
	return ast.Expr{}, false
}

func (l *layLowerer) collectOrderedHostInVars(e ast.Expr) ([]string, []Shape, bool) {
	var inVars []string
	var inShapes []Shape
	seen := map[string]bool{}
	valid := true
	var walk func(cur ast.Expr, shadowed map[string]bool)
	walk = func(cur ast.Expr, shadowed map[string]bool) {
		if !valid {
			return
		}
		switch cur.Kind {
		case ast.ExprIdent:
			if cur.IsConst || shadowed[cur.Sym] {
				return
			}
			sh, ok := l.hostShapes[cur.Sym]
			if !ok {
				valid = false
				return
			}
			if !seen[cur.Sym] {
				seen[cur.Sym] = true
				inVars = append(inVars, cur.Sym)
				inShapes = append(inShapes, DefaultConcreteShape(sh))
			}
		case ast.ExprTuple:
			for _, el := range cur.Tuple {
				walk(el, shadowed)
			}
		case ast.ExprBlock:
			if cur.BlockBody != nil {
				inner := make(map[string]bool, len(shadowed)+len(cur.BlockPars)+len(cur.BlockBody.Temps))
				for k, v := range shadowed {
					inner[k] = v
				}
				for _, bp := range cur.BlockPars {
					inner[bp] = true
				}
				for _, t := range cur.BlockBody.Temps {
					inner[t] = true
				}
				for _, a := range cur.BlockBody.Assigns {
					walk(a.Value, inner)
				}
				walk(cur.BlockBody.Result, inner)
			}
		case ast.ExprSend:
			if cur.SendKind == ast.SendValue && cur.Receiver != nil {
				walk(*cur.Receiver, shadowed)
			}
			for _, arg := range cur.Args {
				walk(arg, shadowed)
			}
		}
	}
	walk(e, nil)
	if !valid {
		return nil, nil, false
	}
	return inVars, inShapes, true
}

// hoistInvariantFromClosure inspects a partially-evaluated stage closure body and hoists
// pure `HostCaps`-only operations (including loop-invariant subexpressions inside fixed-size
// `Arr.map` over a `HostCap` array) into zero-dispatch `LayStmtHost` precomputations.
// Because `LayStmtHost` carries value-level fault taints without flushing `fault_bits`,
// hoisted operations preserve G6 fault semantics identically even at `N == 0` or behind `select`.
func (l *layLowerer) hoistInvariantFromClosure(
	rawBody ast.Body,
	blockPars []string,
	blockShapes []Shape,
	hostCaps []string,
	hostCapShapes []Shape,
	bufCaps []LayCapturedBuf,
	retShape *Shape,
) (ast.Body, []string, []Shape, []LayStmt, bool) {
	peNames, peShapes := buildPlyParamList(blockPars, blockShapes, hostCaps, hostCapShapes, bufCaps)
	opts := PEOptions{
		HoistInlineConstArrays:   false,
		ForbidRuntimeBufferLoops: true,
	}
	if retShape != nil {
		rs := DefaultConcreteShape(*retShape)
		opts.ReturnShape = &rs
	}
	peRes, err := PartialEvalBody(l.corpus, rawBody, false, Shape{}, peNames, peShapes, opts)
	if err != nil {
		return rawBody, hostCaps, hostCapShapes, nil, false
	}
	body := peRes.Body

	invHostExpr := make(map[string]ast.Expr, len(hostCaps)+8)
	curHostCaps := make([]string, 0, len(hostCaps)+8)
	curHostCapShapes := make([]Shape, 0, len(hostCapShapes)+8)
	seenHostCap := make(map[string]bool, len(hostCaps)+8)
	for i, hc := range hostCaps {
		cs := DefaultConcreteShape(hostCapShapes[i])
		invHostExpr[layHostCapParam(hc)] = astIdent(hc)
		if !seenHostCap[hc] {
			seenHostCap[hc] = true
			curHostCaps = append(curHostCaps, hc)
			curHostCapShapes = append(curHostCapShapes, cs)
		}
	}

	var hoistedStmts []LayStmt
	hostCSE := map[string]string{}
	hoistedHostVars := map[string]bool{}

	tryEmitHoistedHostExpr := func(hostExpr ast.Expr) (string, bool) {
		if cseKey, okKey := peExprCSEKey(hostExpr); okKey {
			if prevCap, found := hostCSE[cseKey]; found {
				return prevCap, true
			}
		}
		inVars, inShapes, ok := l.collectOrderedHostInVars(hostExpr)
		if !ok {
			return "", false
		}
		peHost, hErr := PartialEvalBody(l.corpus, ast.Body{Result: hostExpr}, false, Shape{}, inVars, inShapes, PEOptions{
			HoistInlineConstArrays:   false,
			ForbidRuntimeBufferLoops: true,
		})
		if hErr != nil || shapeHasPolyLit(peHost.OutShape) {
			return "", false
		}
		outSh := DefaultConcreteShape(peHost.OutShape)
		if !IsLayValueShape(l.shapeMap, outSh) || outSh.Kind == KindZeroCot {
			return "", false
		}
		hv := l.freshHostVar(outSh)
		hoistedHostVars[hv] = true
		hoistedStmts = append(hoistedStmts, LayStmt{
			Kind:         LayStmtHost,
			HostExpr:     hostExpr,
			HostInVars:   inVars,
			HostInShapes: inShapes,
			OutHostVar:   hv,
			OutHostShape: outSh,
		})
		if !seenHostCap[hv] {
			seenHostCap[hv] = true
			curHostCaps = append(curHostCaps, hv)
			curHostCapShapes = append(curHostCapShapes, outSh)
		}
		capParam := layHostCapParam(hv)
		invHostExpr[capParam] = astIdent(hv)
		if cseKey, okKey := peExprCSEKey(hostExpr); okKey {
			hostCSE[cseKey] = capParam
		}
		return capParam, true
	}

	var rewriteExpr func(e ast.Expr, shadowed map[string]bool) ast.Expr

	// tryFissionHostArrMap splits `invArr.map { el => ... }` when `invArr` is stage-invariant and
	// the map body mixes `(el, HostCaps)`-only compute operations (e.g. `el.sin`) with outer
	// per-thread values (e.g. `+ x`), precomputing the `(el, HostCaps)` slice once on the host.
	tryFissionHostArrMap := func(recvHostE ast.Expr, blk ast.Expr, outerShadowed map[string]bool) (ast.Expr, bool) {
		if blk.Kind != ast.ExprBlock || blk.BlockBody == nil || len(blk.BlockPars) != 1 {
			return ast.Expr{}, false
		}
		origHoistedLen := len(hoistedStmts)
		origCapsLen := len(curHostCaps)
		origNextHostID := l.nextHostID
		rollbackFission := func() {
			for i := origHoistedLen; i < len(hoistedStmts); i++ {
				hv := hoistedStmts[i].OutHostVar
				capParam := layHostCapParam(hv)
				delete(l.hostShapes, hv)
				delete(hoistedHostVars, hv)
				delete(seenHostCap, hv)
				delete(invHostExpr, capParam)
				for k, v := range hostCSE {
					if v == capParam {
						delete(hostCSE, k)
					}
				}
			}
			hoistedStmts = hoistedStmts[:origHoistedLen]
			curHostCaps = curHostCaps[:origCapsLen]
			curHostCapShapes = curHostCapShapes[:origCapsLen]
			l.nextHostID = origNextHostID
		}

		elPar := blk.BlockPars[0]
		mb := blk.BlockBody.Clone()

		// 1. Hoist any subexpressions inside `mb` that depend ONLY on outer `invHostExpr` (independent of `elPar`!).
		innerShadow := make(map[string]bool, len(outerShadowed)+1+len(mb.Temps))
		for k, v := range outerShadowed {
			innerShadow[k] = v
		}
		innerShadow[elPar] = true
		for _, t := range mb.Temps {
			innerShadow[t] = true
		}
		for i := range mb.Assigns {
			mb.Assigns[i].Value = rewriteExpr(mb.Assigns[i].Value, innerShadow)
		}
		mb.Result = rewriteExpr(mb.Result, innerShadow)

		// 2. Build `(elPar + outer invHostExpr)` environment inside `mb`.
		mapInvEnv := make(map[string]ast.Expr, len(invHostExpr)+1+len(mb.Temps))
		for k, v := range invHostExpr {
			if !innerShadow[k] {
				mapInvEnv[k] = v
			}
		}
		mapInvEnv[elPar] = astIdent(elPar)

		var candHostAssigns []ast.AssignStmt
		var candHostTemps []string
		localHasCompute := map[string]bool{}
		for _, a := range mb.Assigns {
			if a.Var != "" {
				if hv, ok := licmToHostInvariantExpr(a.Value, mapInvEnv, nil, outerShadowed); ok {
					mapInvEnv[a.Var] = astIdent(a.Var)
					candHostTemps = append(candHostTemps, a.Var)
					candHostAssigns = append(candHostAssigns, ast.AssignStmt{Var: a.Var, Value: hv})
					if licmExprHasComputeOp(a.Value) {
						localHasCompute[a.Var] = true
					} else {
						// Transitive compute dependency on an earlier invariant local:
						var checkDep func(ex ast.Expr) bool
						checkDep = func(ex ast.Expr) bool {
							switch ex.Kind {
							case ast.ExprIdent:
								return localHasCompute[ex.Sym]
							case ast.ExprTuple:
								for _, el := range ex.Tuple {
									if checkDep(el) {
										return true
									}
								}
							case ast.ExprSend:
								if ex.SendKind == ast.SendValue && ex.Receiver != nil && checkDep(*ex.Receiver) {
									return true
								}
								for _, arg := range ex.Args {
									if checkDep(arg) {
										return true
									}
								}
							}
							return false
						}
						localHasCompute[a.Var] = checkDep(a.Value)
					}
				}
			}
		}

		// 3. Extract maximal `(elPar + invHostExpr)` frontier slots referenced by non-invariant expressions.
		var slotHostExprs []ast.Expr
		var slotPlaceholders []string
		slotByKey := map[string]string{}
		hasComputeSlot := false

		allocSlot := func(hostSubE ast.Expr, isComp bool) ast.Expr {
			if isComp {
				hasComputeSlot = true
			}
			if k, okK := peExprCSEKey(hostSubE); okK {
				if ph, exists := slotByKey[k]; exists {
					return astIdent(ph)
				}
				l.viewFuseSeq++
				ph := fmt.Sprintf("_hms_%d", l.viewFuseSeq)
				slotByKey[k] = ph
				slotPlaceholders = append(slotPlaceholders, ph)
				slotHostExprs = append(slotHostExprs, hostSubE)
				return astIdent(ph)
			}
			l.viewFuseSeq++
			ph := fmt.Sprintf("_hms_%d", l.viewFuseSeq)
			slotPlaceholders = append(slotPlaceholders, ph)
			slotHostExprs = append(slotHostExprs, hostSubE)
			return astIdent(ph)
		}

		exprRefsMapLocalOrEl := func(ex ast.Expr) (refsEl bool, hasComp bool) {
			if licmExprHasComputeOp(ex) {
				hasComp = true
			}
			var walk func(cur ast.Expr, sh map[string]bool)
			walk = func(cur ast.Expr, sh map[string]bool) {
				switch cur.Kind {
				case ast.ExprIdent:
					if cur.IsConst || sh[cur.Sym] {
						return
					}
					if cur.Sym == elPar {
						refsEl = true
					}
					if _, isCand := localHasCompute[cur.Sym]; isCand {
						refsEl = true
						if localHasCompute[cur.Sym] {
							hasComp = true
						}
					}
				case ast.ExprTuple:
					for _, el := range cur.Tuple {
						walk(el, sh)
					}
				case ast.ExprBlock:
					if cur.BlockBody != nil {
						inSh := make(map[string]bool, len(sh)+len(cur.BlockPars)+len(cur.BlockBody.Temps))
						for k, v := range sh {
							inSh[k] = v
						}
						for _, bp := range cur.BlockPars {
							inSh[bp] = true
						}
						for _, t := range cur.BlockBody.Temps {
							inSh[t] = true
						}
						for _, as := range cur.BlockBody.Assigns {
							walk(as.Value, inSh)
						}
						walk(cur.BlockBody.Result, inSh)
					}
				case ast.ExprSend:
					if cur.SendKind == ast.SendValue && cur.Receiver != nil {
						walk(*cur.Receiver, sh)
					}
					for _, arg := range cur.Args {
						walk(arg, sh)
					}
				}
			}
			walk(ex, nil)
			return refsEl, hasComp
		}

		aborted := false
		var extractFrontier func(ex ast.Expr, sh map[string]bool, allowHoist bool) ast.Expr
		extractFrontier = func(ex ast.Expr, sh map[string]bool, allowHoist bool) ast.Expr {
			if aborted {
				return ex
			}
			// Check if entire `ex` is invariant in `(elPar + outer invHostExpr)`:
			if !licmExprRefsShadowed(ex, sh) {
				if hostSubE, ok := licmToHostInvariantExpr(ex, mapInvEnv, nil, sh); ok {
					refsEl, hasComp := exprRefsMapLocalOrEl(ex)
					if !refsEl {
						return ex
					}
					if !allowHoist && hasComp {
						// Inside a lazy `OpIf` arm: only pass `elPar`/already-computed values if referenced, don't hoist speculative compute ops.
						aborted = true
						return ex
					}
					return allocSlot(hostSubE, hasComp)
				}
			}

			switch ex.Kind {
			case ast.ExprTuple:
				els := make([]ast.Expr, len(ex.Tuple))
				for i, el := range ex.Tuple {
					els[i] = extractFrontier(el, sh, allowHoist)
				}
				ex.Tuple = els
				return ex
			case ast.ExprBlock:
				if ex.BlockBody != nil {
					inSh := make(map[string]bool, len(sh)+len(ex.BlockPars)+len(ex.BlockBody.Temps))
					for k, v := range sh {
						inSh[k] = v
					}
					for _, bp := range ex.BlockPars {
						inSh[bp] = true
					}
					for _, t := range ex.BlockBody.Temps {
						inSh[t] = true
					}
					nb2 := ex.BlockBody.Clone()
					for i := range nb2.Assigns {
						nb2.Assigns[i].Value = extractFrontier(nb2.Assigns[i].Value, inSh, allowHoist)
					}
					nb2.Result = extractFrontier(nb2.Result, inSh, allowHoist)
					ex.BlockBody = &nb2
				}
				return ex
			case ast.ExprSend:
				op := ex.EffectiveOp()
				if ex.SendKind == ast.SendValue && ex.Receiver != nil {
					nr := extractFrontier(*ex.Receiver, sh, allowHoist)
					ex.Receiver = &nr
				}
				if len(ex.Args) > 0 {
					childAllow := allowHoist && op != ast.OpIf && op != ast.OpSolves
					args := make([]ast.Expr, len(ex.Args))
					for i, arg := range ex.Args {
						args[i] = extractFrontier(arg, sh, childAllow)
					}
					ex.Args = args
				}
				return ex
			}
			return ex
		}

		var resAssigns []ast.AssignStmt
		for _, a := range mb.Assigns {
			if a.Var != "" {
				if _, isCand := localHasCompute[a.Var]; isCand {
					continue
				}
			}
			a.Value = extractFrontier(a.Value, nil, true)
			resAssigns = append(resAssigns, a)
		}
		resExpr := extractFrontier(mb.Result, nil, true)
		if aborted || !hasComputeSlot || len(slotHostExprs) == 0 || len(slotHostExprs) > 8 {
			rollbackFission()
			return ast.Expr{}, false
		}

		var hostRes ast.Expr
		if len(slotHostExprs) == 1 {
			hostRes = slotHostExprs[0]
		} else {
			hostRes = ast.Expr{Kind: ast.ExprTuple, Tuple: slotHostExprs}
		}
		hostMapBody, _ := peBackwardDCE(ast.Body{
			Temps:   candHostTemps,
			Assigns: candHostAssigns,
			Result:  hostRes,
		})
		hostMapExpr := l.prim(ast.OpMap, recvHostE, astBlock([]string{elPar}, hostMapBody))
		capParam, hoisted := tryEmitHoistedHostExpr(hostMapExpr)
		if !hoisted {
			rollbackFission()
			return ast.Expr{}, false
		}

		l.viewFuseSeq++
		newElPar := fmt.Sprintf("_hmel_%d", l.viewFuseSeq)
		var finalMapBody ast.Body
		if len(slotHostExprs) == 1 {
			sub := map[string]ast.Expr{slotPlaceholders[0]: astIdent(newElPar)}
			for i := range resAssigns {
				resAssigns[i].Value = substIdentsInExpr(resAssigns[i].Value, sub)
			}
			resExpr = substIdentsInExpr(resExpr, sub)
			finalMapBody, _ = peBackwardDCE(ast.Body{
				Temps:   mb.Temps,
				Assigns: resAssigns,
				Result:  resExpr,
			})
		} else {
			var temps []string
			temps = append(temps, slotPlaceholders...)
			temps = append(temps, mb.Temps...)
			var asgns []ast.AssignStmt
			asgns = append(asgns, ast.AssignStmt{
				TuplePat: append([]string(nil), slotPlaceholders...),
				Value:    astIdent(newElPar),
			})
			asgns = append(asgns, resAssigns...)
			finalMapBody, _ = peBackwardDCE(ast.Body{
				Temps:   temps,
				Assigns: asgns,
				Result:  resExpr,
			})
		}
		return l.prim(ast.OpMap, astIdent(capParam), astBlock([]string{newElPar}, finalMapBody)), true
	}

	rewriteExpr = func(e ast.Expr, shadowed map[string]bool) ast.Expr {
		// Check if `e` references any shadowed block-local variable:
		if !licmExprRefsShadowed(e, shadowed) {
			if hostE, ok := licmToHostInvariantExpr(e, invHostExpr, nil, shadowed); ok {
				if !licmIsWorthHoisting(e, shadowed) {
					return e
				}
				if capParam, hoisted := tryEmitHoistedHostExpr(hostE); hoisted {
					return astIdent(capParam)
				}
			}
		}

		switch e.Kind {
		case ast.ExprTuple:
			els := make([]ast.Expr, len(e.Tuple))
			for i, el := range e.Tuple {
				els[i] = rewriteExpr(el, shadowed)
			}
			e.Tuple = els
			return e
		case ast.ExprSend:
			op := e.EffectiveOp()
			if e.SendKind == ast.SendValue && e.Receiver != nil {
				nr := rewriteExpr(*e.Receiver, shadowed)
				e.Receiver = &nr
			}
			// Fixed-size `Arr.map` fission when receiver is stage-invariant:
			if op == ast.OpMap && e.SendKind == ast.SendValue && e.Receiver != nil && len(e.Args) == 1 &&
				e.Args[0].Kind == ast.ExprBlock && len(shadowed) == 0 {
				if recvHostE, okR := licmToHostInvariantExpr(*e.Receiver, invHostExpr, nil, shadowed); okR {
					if fiss, okF := tryFissionHostArrMap(recvHostE, e.Args[0], shadowed); okF {
						return fiss
					}
				}
			}
			if len(e.Args) > 0 {
				args := make([]ast.Expr, len(e.Args))
				for i, arg := range e.Args {
					if arg.Kind == ast.ExprBlock {
						// Do not hoist speculatively out of lazy `OpIf` arms or `OpSolves` residual closures;
						// unconditional fixed-length (`K >= 1`) `Arr` combinators (`OpMap`, `OpWithMap`, `OpFoldLeft`, `OpScan`)
						// always run >= 1 iteration whenever the thread runs, so outer `HostCaps`-only subexpressions hoist safely.
						if (op == ast.OpMap || op == ast.OpWithMap || op == ast.OpFoldLeft || op == ast.OpScan) && arg.BlockBody != nil {
							inSh := make(map[string]bool, len(shadowed)+len(arg.BlockPars)+len(arg.BlockBody.Temps))
							for k, v := range shadowed {
								inSh[k] = v
							}
							for _, bp := range arg.BlockPars {
								inSh[bp] = true
							}
							for _, t := range arg.BlockBody.Temps {
								inSh[t] = true
							}
							nb := arg.BlockBody.Clone()
							for ai := range nb.Assigns {
								nb.Assigns[ai].Value = rewriteExpr(nb.Assigns[ai].Value, inSh)
							}
							nb.Result = rewriteExpr(nb.Result, inSh)
							arg.BlockBody = &nb
						}
						args[i] = arg
						continue
					}
					args[i] = rewriteExpr(arg, shadowed)
				}
				e.Args = args
			}
			return e
		}
		return e
	}

	invVarSubst := map[string]ast.Expr{}
	var keptAssigns []ast.AssignStmt
	for _, a := range body.Assigns {
		a.Value = substIdentsInExpr(a.Value, invVarSubst)
		if a.Var != "" {
			if hostValE, ok := licmToHostInvariantExpr(a.Value, invHostExpr, nil, nil); ok {
				if !licmIsWorthHoisting(a.Value, nil) {
					invHostExpr[a.Var] = hostValE
					keptAssigns = append(keptAssigns, a)
					continue
				}
				if capParam, hoisted := tryEmitHoistedHostExpr(hostValE); hoisted {
					invHostExpr[a.Var] = invHostExpr[capParam]
					invVarSubst[a.Var] = astIdent(capParam)
					continue
				}
			}
			a.Value = rewriteExpr(a.Value, nil)
			keptAssigns = append(keptAssigns, a)
			continue
		}
		if len(a.TuplePat) == 2 {
			if hostValE, ok := licmToHostInvariantExpr(a.Value, invHostExpr, nil, nil); ok {
				wantL := a.TuplePat[0] != "_"
				wantR := a.TuplePat[1] != "_"
				if !wantL && !wantR {
					continue
				}
				makePairProj := func(pairExpr ast.Expr, takeLeft bool) ast.Expr {
					resSym := "layhr"
					if takeLeft {
						resSym = "layhl"
					}
					return l.prim(ast.OpApplyQuot, astBlock(nil, ast.Body{
						Temps:   []string{"layhl", "layhr"},
						Assigns: []ast.AssignStmt{{TuplePat: []string{"layhl", "layhr"}, Value: pairExpr}},
						Result:  astIdent(resSym),
					}))
				}
				isHoistedPairTemp := hostValE.Kind == ast.ExprIdent && !hostValE.IsConst && hoistedHostVars[hostValE.Sym]
				if licmIsWorthHoisting(a.Value, nil) || isHoistedPairTemp {
					hostPairExpr := hostValE
					okPair := true
					if wantL && wantR && !(hostPairExpr.Kind == ast.ExprIdent && !hostPairExpr.IsConst) {
						if cp, hOK := tryEmitHoistedHostExpr(hostValE); hOK {
							hostPairExpr = invHostExpr[cp]
						} else {
							okPair = false
						}
					}
					if okPair {
						var capL, capR string
						okL, okR := true, true
						if wantL {
							capL, okL = tryEmitHoistedHostExpr(makePairProj(hostPairExpr, true))
						}
						if wantR {
							capR, okR = tryEmitHoistedHostExpr(makePairProj(hostPairExpr, false))
						}
						if okL && okR {
							if wantL {
								invHostExpr[a.TuplePat[0]] = invHostExpr[capL]
								invVarSubst[a.TuplePat[0]] = astIdent(capL)
							}
							if wantR {
								invHostExpr[a.TuplePat[1]] = invHostExpr[capR]
								invVarSubst[a.TuplePat[1]] = astIdent(capR)
							}
							continue
						}
					}
				} else {
					if wantL {
						invHostExpr[a.TuplePat[0]] = makePairProj(hostValE, true)
					}
					if wantR {
						invHostExpr[a.TuplePat[1]] = makePairProj(hostValE, false)
					}
					keptAssigns = append(keptAssigns, a)
					continue
				}
			}
		}
		a.Value = rewriteExpr(a.Value, nil)
		keptAssigns = append(keptAssigns, a)
	}

	newRes := rewriteExpr(substIdentsInExpr(body.Result, invVarSubst), nil)
	prunedBody, _ := peBackwardDCE(ast.Body{
		Temps:   body.Temps,
		Assigns: keptAssigns,
		Result:  newRes,
	})
	prunedBody = peCompactSingleUsePureTemps(prunedBody)

	// Prune any `HostCaps` no longer referenced in `prunedBody`:
	liveSyms := map[string]bool{}
	for _, as := range prunedBody.Assigns {
		peMarkLiveInExpr(as.Value, nil, liveSyms)
	}
	peMarkLiveInExpr(prunedBody.Result, nil, liveSyms)

	finalHC := make([]string, 0, len(curHostCaps))
	finalHCS := make([]Shape, 0, len(curHostCapShapes))
	liveHostVars := make(map[string]bool, len(curHostCaps))
	for i, hc := range curHostCaps {
		if liveSyms[layHostCapParam(hc)] {
			finalHC = append(finalHC, hc)
			finalHCS = append(finalHCS, curHostCapShapes[i])
			liveHostVars[hc] = true
		}
	}

	// Backward-prune any `LayStmtHost` in `hoistedStmts` whose `OutHostVar` is not
	// transitively referenced by `finalHC`, and clean up unused `l.hostShapes` entries.
	if len(hoistedStmts) > 0 {
		keptRev := make([]LayStmt, 0, len(hoistedStmts))
		for i := len(hoistedStmts) - 1; i >= 0; i-- {
			st := hoistedStmts[i]
			if !liveHostVars[st.OutHostVar] {
				delete(l.hostShapes, st.OutHostVar)
				continue
			}
			keptRev = append(keptRev, st)
			for _, iv := range st.HostInVars {
				liveHostVars[iv] = true
			}
		}
		prunedHoisted := make([]LayStmt, len(keptRev))
		for i := range keptRev {
			prunedHoisted[i] = keptRev[len(keptRev)-1-i]
		}
		hoistedStmts = prunedHoisted
	}

	return prunedBody, finalHC, finalHCS, hoistedStmts, true
}

func (l *layLowerer) hoistInViewTree(v *LayBufView) (*LayBufView, []LayStmt) {
	if v == nil {
		return nil, nil
	}
	switch v.Kind {
	case LayViewPhysical, LayViewIota:
		return v, nil
	case LayViewShift3D, LayViewGrid2DRow, LayViewGrid2DCol:
		nb, stmts := l.hoistInViewTree(v.Base)
		if nb == v.Base && len(stmts) == 0 {
			return v, nil
		}
		cp := *v
		cp.Base = nb
		return &cp, stmts
	case LayViewZip:
		nl, sL := l.hoistInViewTree(v.Left)
		nr, sR := l.hoistInViewTree(v.Right)
		if nl == v.Left && nr == v.Right && len(sL) == 0 && len(sR) == 0 {
			return v, nil
		}
		cp := *v
		cp.Left = nl
		cp.Right = nr
		return &cp, append(sL, sR...)
	case LayViewMap:
		nb, baseStmts := l.hoistInViewTree(v.Base)
		inSh := DefaultConcreteShape(nb.ElemShape)
		retSh := DefaultConcreteShape(v.ElemShape)
		newBody, newHC, newHCS, mapStmts, ok := l.hoistInvariantFromClosure(
			v.MapBody, []string{v.MapPar}, []Shape{inSh},
			v.MapHostCaps, v.MapCapShapes, v.MapBufCaps, &retSh,
		)
		if nb == v.Base && !ok && len(baseStmts) == 0 {
			return v, nil
		}
		cp := *v
		cp.Base = nb
		if ok {
			cp.MapBody = newBody
			cp.MapHostCaps = newHC
			cp.MapCapShapes = newHCS
		}
		return &cp, append(baseStmts, mapStmts...)
	}
	return v, nil
}

func (l *layLowerer) hoistInvariantStmts(stmts []LayStmt) []LayStmt {
	if len(stmts) == 0 {
		return stmts
	}
	out := make([]LayStmt, 0, len(stmts)+4)
	for _, st := range stmts {
		switch st.Kind {
		case LayStmtMatView, LayStmtUnzip:
			nv, pre := l.hoistInViewTree(st.SrcView)
			st.SrcView = nv
			out = append(out, pre...)
			out = append(out, st)

		case LayStmtCollect:
			newViews := make([]*LayBufView, len(st.Views))
			parShapes := make([]Shape, len(st.Views))
			for i, vw := range st.Views {
				nv, vPre := l.hoistInViewTree(vw)
				newViews[i] = nv
				parShapes[i] = DefaultConcreteShape(nv.ElemShape)
				out = append(out, vPre...)
			}
			st.Views = newViews
			retSh := DefaultConcreteShape(st.OutElemShape)
			if nb, nhc, nhcs, pre, ok := l.hoistInvariantFromClosure(
				st.PlyBody, st.BlockPars, parShapes,
				st.HostCaps, st.HostCapShapes, st.BufCaps, &retSh,
			); ok {
				out = append(out, pre...)
				st.PlyBody = nb
				st.HostCaps = nhc
				st.HostCapShapes = nhcs
			}
			out = append(out, st)

		case LayStmtReduce2D:
			nov, preO := l.hoistInViewTree(st.OuterView)
			niv, preI := l.hoistInViewTree(st.InnerView)
			st.OuterView = nov
			st.InnerView = niv
			out = append(out, preO...)
			out = append(out, preI...)
			parShapes := []Shape{DefaultConcreteShape(nov.ElemShape), DefaultConcreteShape(niv.ElemShape)}
			retSh := DefaultConcreteShape(st.AccShape)
			if nb, nhc, nhcs, pre, ok := l.hoistInvariantFromClosure(
				st.PlyBody, st.BlockPars, parShapes,
				st.HostCaps, st.HostCapShapes, st.BufCaps, &retSh,
			); ok {
				out = append(out, pre...)
				st.PlyBody = nb
				st.HostCaps = nhc
				st.HostCapShapes = nhcs
			}
			out = append(out, st)

		case LayStmtScatterAdd:
			newViews := make([]*LayBufView, len(st.Views))
			parShapes := make([]Shape, len(st.Views))
			for i, vw := range st.Views {
				nv, vPre := l.hoistInViewTree(vw)
				newViews[i] = nv
				parShapes[i] = DefaultConcreteShape(nv.ElemShape)
				out = append(out, vPre...)
			}
			st.Views = newViews
			retSh := DefaultConcreteShape(st.ScatterPairShape)
			if nb, nhc, nhcs, pre, ok := l.hoistInvariantFromClosure(
				st.PlyBody, st.BlockPars, parShapes,
				st.HostCaps, st.HostCapShapes, st.BufCaps, &retSh,
			); ok {
				out = append(out, pre...)
				st.PlyBody = nb
				st.HostCaps = nhc
				st.HostCapShapes = nhcs
			}
			out = append(out, st)

		case LayStmtInject:
			if st.FoldPlan != nil && !st.FoldPlan.HasShortCircuitBool() && len(st.Views) == 1 {
				nv, vPre := l.hoistInViewTree(st.Views[0])
				st.Views = []*LayBufView{nv}
				out = append(out, vPre...)
				elemSh := DefaultConcreteShape(st.FoldPlan.ElemShape)
				retSh := DefaultConcreteShape(st.FoldPlan.MapOutShape)
				if nb, nhc, nhcs, pre, ok := l.hoistInvariantFromClosure(
					st.FoldPlan.MapBody, []string{st.FoldPlan.ElemParam}, []Shape{elemSh},
					st.HostCaps, st.HostCapShapes, st.BufCaps, &retSh,
				); ok {
					out = append(out, pre...)
					fpCopy := *st.FoldPlan
					fpCopy.MapBody = nb
					st.FoldPlan = &fpCopy
					st.HostCaps = nhc
					st.HostCapShapes = nhcs
				}
			}
			out = append(out, st)

		case LayStmtIf:
			st.ThenStmts = l.hoistInvariantStmts(st.ThenStmts)
			st.ElseStmts = l.hoistInvariantStmts(st.ElseStmts)
			out = append(out, st)

		case LayStmtKrylov:
			st.KrylovOpStmts = l.hoistInvariantStmts(st.KrylovOpStmts)
			st.KrylovPreStmts = l.hoistInvariantStmts(st.KrylovPreStmts)
			out = append(out, st)

		case LayStmtConverge:
			st.ConvStepStmts = l.hoistInvariantStmts(st.ConvStepStmts)
			out = append(out, st)

		case LayStmtEvolve:
			st.EvolveStepStmts = l.hoistInvariantStmts(st.EvolveStepStmts)
			out = append(out, st)

		case LayStmtEvolveBwd:
			st.EvolveStepStmts = l.hoistInvariantStmts(st.EvolveStepStmts)
			st.EvolveBwdStepStmts = l.hoistInvariantStmts(st.EvolveBwdStepStmts)
			out = append(out, st)

		default:
			out = append(out, st)
		}
	}
	return out
}
