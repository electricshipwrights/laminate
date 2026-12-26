package lam

import (
	"fmt"
	"strings"
)

// =============================================================================
// Cooperative Threadgroup-Shared Tiled Metal `reduce2d` Helpers
// =============================================================================

const (
	// metalReduce2DTileM is the outer-row threadgroup width (`BM = 64`, 2 Apple Silicon
	// 32-wide SIMD groups) for cooperative threadgroup-tiled `reduce2d` kernels.
	// Each thread owns one outer row `m` (register-cached once before the tile loop),
	// while all 64 threads cooperatively load `TILE_P` inner elements into fast
	// on-chip threadgroup SRAM for 64x global DRAM reduction and conflict-free broadcast.
	metalReduce2DTileM = 64

	// metalReduce2DMaxTileBytes caps the `_tg_inner[TILE_P]` shared-memory footprint
	// at 16 KB (half of Apple Metal's 32 KB per-threadgroup SRAM limit) so at least
	// two threadgroups can remain resident per GPU core.
	metalReduce2DMaxTileBytes = 16384

	// metalReduce2DTiledTargetTGs is the target threadgroup count for choosing tiled
	// Split-K concurrency on moderate-M / large-P reductions (`M >= 16`, `P > TILE_P`).
	// Keeping >= 512 threadgroups in flight saturates wide Apple Silicon GPUs (16–40 cores)
	// and hides `df64` instruction latency; when `ceil(M / TILE_M) >= 512` or `P <= TILE_P`,
	// `splitK == 1` executes in a single GPU dispatch with zero scratch allocation and no Pass-2.
	metalReduce2DTiledTargetTGs = 512

	// metalReduce2DTiledMinM is the outer-row threshold below which large-P reductions
	// (`P > 256`) fall back to the 1-row-per-threadgroup Split-K kernel (`_p1` + `_p2`)
	// to keep all GPU cores saturated across `P`.
	metalReduce2DTiledMinM = 16
)

func shapeContainsArray(s Shape) bool {
	s = DefaultConcreteShape(s)
	switch s.Kind {
	case KindArray:
		return true
	case KindPair:
		return shapeContainsArray(*s.Left) || shapeContainsArray(*s.Right)
	case KindShape:
		for _, sl := range s.SlotShapes {
			if shapeContainsArray(sl) {
				return true
			}
		}
	}
	return false
}

// emitPackedMetalWorkStruct emits an alignment-sorted Metal register/threadgroup work struct
// for `s` where `KindFloat64` leaves are stored already unpacked as 8-byte `df64` (so
// `df64_unpack_ieee64` runs ONCE on cooperative load instead of `BM` times in the inner loop).
func emitPackedMetalWorkStruct(s Shape, prefix string) (structTy, structDecl string, leafKinds []Kind, workBytes int, usesDF64 bool) {
	structTy = prefix + "_t"
	leafKinds, _ = FlattenLayValueLeaves(s, "w")

	var nF64, n32, nBool int
	var sb strings.Builder
	sb.WriteString("typedef struct {\n")
	for k, lk := range leafKinds {
		if lk != KindFloat64 {
			continue
		}
		nF64++
		usesDF64 = true
		fmt.Fprintf(&sb, "    df64 v%d;\n", k)
	}
	for k, lk := range leafKinds {
		if lk != KindFloat && lk != KindFloatLit && lk != KindInt {
			continue
		}
		n32++
		fmt.Fprintf(&sb, "    %s v%d;\n", foldWorkType(lk, TargetMetal), k)
	}
	for k, lk := range leafKinds {
		if lk != KindBool {
			continue
		}
		nBool++
		fmt.Fprintf(&sb, "    uchar v%d;\n", k)
	}
	rawBytes := 8*nF64 + 4*n32 + nBool
	if rawBytes == 0 {
		return "", "", leafKinds, 0, false
	}
	maxAlign := 1
	if nF64 > 0 {
		maxAlign = 8
	} else if n32 > 0 {
		maxAlign = 4
	}
	workBytes = alignUpInt(rawBytes, maxAlign)
	fmt.Fprintf(&sb, "} %s;", structTy)
	return structTy, sb.String(), leafKinds, workBytes, usesDF64
}

type metalReduce2DTilePlan struct {
	UseTiled     bool
	HoistOuter   bool
	TileM        int
	TileP        int
	InnerIsRange bool

	OuterTy     string
	OuterDecl   string
	OuterLeaves []Kind
	OuterBytes  int
	OuterDF64   bool

	InnerTy     string
	InnerDecl   string
	InnerLeaves []Kind
	InnerBytes  int
	InnerDF64   bool
}

func planMetalReduce2DTiling(outerView, innerView *LayBufView, outerElem, innerElem Shape, placeholder string) metalReduce2DTilePlan {
	tp := metalReduce2DTilePlan{
		TileM: metalReduce2DTileM,
	}
	if !shapeContainsArray(outerElem) {
		tp.HoistOuter = true
		tp.OuterTy, tp.OuterDecl, tp.OuterLeaves, tp.OuterBytes, tp.OuterDF64 =
			emitPackedMetalWorkStruct(outerElem, placeholder+"_outer")
	}
	if !tp.HoistOuter || shapeContainsArray(innerElem) {
		return tp
	}
	if innerView != nil && innerView.Kind == LayViewIota {
		tp.UseTiled = true
		tp.InnerIsRange = true
		tp.TileP = metalReduce2DTileM
		return tp
	}
	tp.InnerTy, tp.InnerDecl, tp.InnerLeaves, tp.InnerBytes, tp.InnerDF64 =
		emitPackedMetalWorkStruct(innerElem, placeholder+"_inner")
	if tp.InnerBytes == 0 {
		tp.UseTiled = true
		tp.TileP = metalReduce2DTileM
		return tp
	}
	tileP := metalReduce2DTileM
	for tileP >= 16 && tileP*tp.InnerBytes > metalReduce2DMaxTileBytes {
		tileP >>= 1
	}
	if tileP < 16 || tileP*tp.InnerBytes > metalReduce2DMaxTileBytes {
		return tp
	}
	tp.UseTiled = true
	tp.TileP = tileP
	return tp
}

func packSymToWorkStruct(comp *compiler, sym SymVal, s Shape, leafKinds []Kind, lval string, faults *[]string) error {
	var leaves []SymVal
	if err := flattenSymScalars(comp, sym, s, &leaves); err != nil {
		return err
	}
	if sym.FaultExpr != "" {
		*faults = append(*faults, sym.FaultExpr)
	}
	for k, lk := range leafKinds {
		if lk == KindZeroCot {
			continue
		}
		lv := leaves[k]
		if lv.FaultExpr != "" {
			*faults = append(*faults, lv.FaultExpr)
		}
		if lk == KindBool {
			comp.emit("%s.v%d = (%s) ? 1u : 0u;", lval, k, lv.Expr)
		} else {
			comp.emit("%s.v%d = %s;", lval, k, lv.Expr)
		}
	}
	return nil
}

func unpackWorkStructToSym(lval string, s Shape, leafKinds []Kind) SymVal {
	syms := make([]SymVal, len(leafKinds))
	for k, lk := range leafKinds {
		switch lk {
		case KindZeroCot:
			syms[k] = SymVal{Kind: KindZeroCot, Shape: ScalarShape(KindZeroCot)}
		case KindBool:
			syms[k] = SymVal{Kind: KindBool, Shape: ScalarShape(KindBool), Expr: fmt.Sprintf("(%s.v%d != 0u)", lval, k)}
		default:
			syms[k] = SymVal{Kind: lk, Shape: ScalarShape(lk), Expr: fmt.Sprintf("%s.v%d", lval, k)}
		}
	}
	idx := 0
	return rebuildSymFromFlatScalars(syms, &idx, s)
}

// stripMSLBufferAttrs converts kernel buffer parameter declarations like
// `    device const float* _ib0 [[buffer(0)]],` into helper formal parameters
// (`device const float* _ib0`) and call-site argument names (`_ib0`).
func stripMSLBufferAttrs(mslBufParams []string) (formals []string, argNames []string) {
	for _, bp := range mslBufParams {
		s := strings.TrimSpace(bp)
		s = strings.TrimSuffix(s, ",")
		if idx := strings.Index(s, "[["); idx >= 0 {
			s = strings.TrimSpace(s[:idx])
		}
		if s == "" {
			continue
		}
		toks := strings.Fields(s)
		if len(toks) == 0 {
			continue
		}
		formals = append(formals, s)
		argNames = append(argNames, toks[len(toks)-1])
	}
	return formals, argNames
}

func mergeDedupStrings(groups ...[]string) []string {
	seen := map[string]bool{}
	var out []string
	for _, g := range groups {
		for _, s := range g {
			if !seen[s] {
				seen[s] = true
				out = append(out, s)
			}
		}
	}
	return out
}
