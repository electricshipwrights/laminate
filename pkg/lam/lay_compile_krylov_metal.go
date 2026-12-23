package lam

import (
	"fmt"
	"strings"
)

// =============================================================================
// GPU-Resident Metal Compute Shaders & Host Dispatch for Solver.pcg / Solver.bicgstab
// =============================================================================
//
// Keeps all Krylov state vectors (b, x, r, p, z, ap for PCG; plus rHat, v, s, pHat, sHat, t
// for BiCGSTAB) resident in per-vector GPU `MTLResourceStorageModePrivate` buffers in `df64`
// (8 B/elem) precision, running fused vector updates and deterministic 2-pass tree reductions
// (TG=256, MaxGroups=256) on Metal GPU for exact G5 bit-identity and G2/G6 parity with C99/VM/c-emu.
//
// Before iterating, `lam_krylov_scale_scan` + `lam_krylov_scale_p2` compute an exact power-of-2
// exponent shift `k_sys` from `max(|rhs|, |x0|)` (and `k_b` from `max|rhs|`) so all internal
// `df64` dot products stay O(1) — preventing `float32`-exponent underflow on tiny right-hand
// sides (e.g. 1e-20, 1e-100) and overflow on huge ones (e.g. 1e18, 1e100) — and
// `lam_krylov_finalize` shifts `x` back by `-k_sys` with zero mantissa rounding.
//
// Shared by BOTH the Metal Objective-C benchmark/check driver (`compileLayPlanMetal`) and
// the Swift 6 + Metal runtime (`swift_metal_plan.go` + `swift_compile.go`).

const (
	metalKrylovScaleScanName  = "lam_krylov_scale_scan"
	metalKrylovScaleP2Name    = "lam_krylov_scale_p2"
	metalKrylovInitName       = "lam_krylov_init"
	metalKrylovReduceP2Name   = "lam_krylov_reduce_p2"
	metalKrylovFinalizeName   = "lam_krylov_finalize"
	metalKrylovPcgR0Name      = "lam_krylov_pcg_r0"
	metalKrylovPcgZName       = "lam_krylov_pcg_z"
	metalKrylovPcgPapName     = "lam_krylov_pcg_pap"
	metalKrylovPcgXRName      = "lam_krylov_pcg_xr"
	metalKrylovPcgPName       = "lam_krylov_pcg_p"
	metalKrylovBicgR0Name     = "lam_krylov_bicg_r0"
	metalKrylovBicgCopyName   = "lam_krylov_bicg_copy"
	metalKrylovBicgRhvName    = "lam_krylov_bicg_rhv"
	metalKrylovBicgSName      = "lam_krylov_bicg_s"
	metalKrylovBicgXEarlyName = "lam_krylov_bicg_x_early"
	metalKrylovBicgTName      = "lam_krylov_bicg_t"
	metalKrylovBicgXRName     = "lam_krylov_bicg_xr"
	metalKrylovBicgPName      = "lam_krylov_bicg_p"
)

// metalKrylovCommonMSLDefs defines the shared parameter/control structs and helper functions
// emitted once per Metal library when any `LayStmtKrylov` is present.
const metalKrylovCommonMSLDefs = `
typedef struct {
    int  n;
    int  ng;
    uint is_f32;
    uint mode;
} lam_krylov_params_t;

typedef struct {
    uint64_t    s0;
    uint64_t    s1;
    df64        d0;
    df64        d1;
    df64        alpha;
    df64        beta;
    df64        omega;
    df64        rz;
    uint        status;
    atomic_uint flags;
    int         k_sys;
    int         k_b;
} lam_krylov_ctrl_t;

constant int LAM_K_NO_EXP = -2000000000;

inline bool lam_k_df64_is_zero(df64 a) {
    return a.hi == 0.0f && a.lo == 0.0f;
}

inline bool lam_k_df64_le_zero(df64 a) {
    return a.hi < 0.0f || (a.hi == 0.0f && a.lo <= 0.0f);
}

inline uint32_t lam_k_ldexp_f32_bits(uint32_t bits, int shift) {
    if (shift == 0) return bits;
    uint32_t sign = bits & 0x80000000u;
    uint32_t mag = bits & 0x7FFFFFFFu;
    if (mag == 0u) return bits;
    int exp = (int)(mag >> 23);
    if (exp == 0xFF) return bits;
    uint32_t mant = mag & 0x007FFFFFu;
    if (exp == 0) {
        int lz = (int)clz(mant) - 8;
        mant = (mant << (uint)lz) & 0x007FFFFFu;
        exp = 1 - lz;
    }
    int newExp = exp + shift;
    if (newExp >= 0xFF) return sign | 0x7F800000u;
    if (newExp >= 1) return sign | ((uint32_t)newExp << 23) | mant;
    int rsh = 1 - newExp;
    if (rsh >= 25) return sign;
    uint32_t sig = 0x00800000u | mant;
    uint32_t q = sig >> (uint)rsh;
    uint32_t rem = sig & ((1u << (uint)rsh) - 1u);
    uint32_t halfBit = 1u << (uint)(rsh - 1);
    if (rem > halfBit || (rem == halfBit && (q & 1u) != 0u)) q += 1u;
    return sign | q;
}

inline uint64_t lam_k_ldexp_f64_bits(uint64_t bits, int shift) {
    if (shift == 0) return bits;
    uint64_t sign = bits & 0x8000000000000000UL;
    uint64_t mag = bits & 0x7FFFFFFFFFFFFFFFUL;
    if (mag == 0UL) return bits;
    int exp = (int)(mag >> 52);
    if (exp == 0x7FF) return bits;
    uint64_t mant = mag & 0x000FFFFFFFFFFFFFUL;
    if (exp == 0) {
        int lz = (int)clz(mant) - 11;
        mant = (mant << (uint)lz) & 0x000FFFFFFFFFFFFFUL;
        exp = 1 - lz;
    }
    int newExp = exp + shift;
    if (newExp >= 0x7FF) return sign | (0x7FFUL << 52);
    if (newExp >= 1) return sign | ((uint64_t)newExp << 52) | mant;
    int rsh = 1 - newExp;
    if (rsh >= 54) return sign;
    uint64_t sig = (1UL << 52) | mant;
    uint64_t q = sig >> (uint)rsh;
    uint64_t rem = sig & ((1UL << (uint)rsh) - 1UL);
    uint64_t halfBit = 1UL << (uint)(rsh - 1);
    if (rem > halfBit || (rem == halfBit && (q & 1UL) != 0UL)) q += 1UL;
    return sign | q;
}

inline int lam_k_scan_exp(device const uint* buf, int idx, uint is_f32, thread uint& bad) {
    if (is_f32 != 0u) {
        uint32_t bits = buf[idx];
        uint32_t mag = bits & 0x7FFFFFFFu;
        if (mag == 0u) return LAM_K_NO_EXP;
        int exp = (int)(mag >> 23);
        if (exp == 0xFF) { bad = 1u; return LAM_K_NO_EXP; }
        if (exp == 0) {
            int lz = (int)clz(mag & 0x007FFFFFu) - 8;
            return -126 - lz;
        }
        return exp - 127;
    }
    uint32_t lo = buf[idx * 2];
    uint32_t hi = buf[idx * 2 + 1];
    uint64_t mag = (((uint64_t)hi << 32) | (uint64_t)lo) & 0x7FFFFFFFFFFFFFFFUL;
    if (mag == 0UL) return LAM_K_NO_EXP;
    int exp = (int)(mag >> 52);
    if (exp == 0x7FF) { bad = 1u; return LAM_K_NO_EXP; }
    if (exp == 0) {
        int lz = (int)clz(mag & 0x000FFFFFFFFFFFFFUL) - 11;
        return -1022 - lz;
    }
    return exp - 1023;
}

inline df64 lam_k_load_scaled(device const uint* buf, int idx, uint is_f32, int shift) {
    if (is_f32 != 0u) {
        uint32_t bits = lam_k_ldexp_f32_bits(buf[idx], shift);
        return df64_from_f32(as_type<float>(bits));
    }
    uint32_t lo = buf[idx * 2];
    uint32_t hi = buf[idx * 2 + 1];
    uint64_t bits = lam_k_ldexp_f64_bits(((uint64_t)hi << 32) | (uint64_t)lo, shift);
    return df64_unpack_ieee64(bits);
}

inline df64 lam_k_load(device const uint* buf, int idx, uint is_f32) {
    if (is_f32 != 0u) {
        return df64_from_f32(as_type<float>(buf[idx]));
    }
    uint lo = buf[idx * 2];
    uint hi = buf[idx * 2 + 1];
    return df64_unpack_ieee64(((uint64_t)hi << 32) | (uint64_t)lo);
}

inline void lam_k_store(device uint* buf, int idx, df64 v, uint is_f32) {
    if (is_f32 != 0u) {
        buf[idx] = as_type<uint>(df64_to_f32(v));
    } else {
        uint64_t bits = df64_pack_ieee64(v);
        buf[idx * 2] = (uint)(bits & 0xFFFFFFFFUL);
        buf[idx * 2 + 1] = (uint)(bits >> 32);
    }
}
`

type metalKrylovKernelSpec struct {
	name string
	code string
}

var metalKrylovCommonKernels = []metalKrylovKernelSpec{
	{
		name: metalKrylovScaleScanName,
		code: metalKrylovCommonMSLDefs + `
kernel void lam_krylov_scale_scan(
    device const uint*       rhs         [[buffer(0)]],
    device const uint*       x0          [[buffer(1)]],
    device int2*             partial_exp [[buffer(2)]],
    device lam_krylov_ctrl_t* ctrl       [[buffer(3)]],
    device atomic_uint*      fault_bits  [[buffer(4)]],
    constant lam_krylov_params_t& P      [[buffer(5)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup int tgB[256];
    threadgroup int tgX[256];
    int eB = LAM_K_NO_EXP;
    int eX = LAM_K_NO_EXP;
    uint bad = 0u;
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        int eb = lam_k_scan_exp(rhs, i, P.is_f32, bad);
        int ex = lam_k_scan_exp(x0, i, P.is_f32, bad);
        if (eb > eB) eB = eb;
        if (ex > eX) eX = ex;
    }
    if (bad != 0u) {
        atomic_fetch_or_explicit(fault_bits, LAM_FAULT_NONFINITE, memory_order_relaxed);
        atomic_fetch_or_explicit(&ctrl->flags, 1u, memory_order_relaxed);
    }
    tgB[tid] = eB;
    tgX[tid] = eX;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) {
            if (tgB[tid + h] > tgB[tid]) tgB[tid] = tgB[tid + h];
            if (tgX[tid + h] > tgX[tid]) tgX[tid] = tgX[tid + h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partial_exp[tgid] = int2(tgB[0], tgX[0]);
    }
}`,
	},
	{
		name: metalKrylovScaleP2Name,
		code: `kernel void lam_krylov_scale_p2(
    device const int2*        partial_exp [[buffer(0)]],
    device lam_krylov_ctrl_t* ctrl        [[buffer(1)]],
    constant lam_krylov_params_t& P       [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup int tgB[256];
    threadgroup int tgX[256];
    int2 pe = ((int)tid < P.ng) ? partial_exp[tid] : int2(LAM_K_NO_EXP, LAM_K_NO_EXP);
    tgB[tid] = pe.x;
    tgX[tid] = pe.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) {
            if (tgB[tid + h] > tgB[tid]) tgB[tid] = tgB[tid + h];
            if (tgX[tid + h] > tgX[tid]) tgX[tid] = tgX[tid + h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        int eB = tgB[0];
        int eX = tgX[0];
        bool hasB = (eB > -1000000000);
        bool hasX = (eX > -1000000000);
        int maxShift = (P.is_f32 != 0u) ? 120 : 1000;
        int kb = hasB ? clamp(-eB, -maxShift, maxShift) : 0;
        int refE = (hasB && hasX) ? max(eB, eX) : (hasB ? eB : eX);
        int ksys = (hasB || hasX) ? clamp(-refE, -maxShift, maxShift) : 0;
        ctrl->k_sys = ksys;
        ctrl->k_b = kb;
    }
}`,
	},
	{
		name: metalKrylovInitName,
		code: `kernel void lam_krylov_init(
    device const uint*        rhs      [[buffer(0)]],
    device const uint*        x0       [[buffer(1)]],
    device df64*              b_buf    [[buffer(2)]],
    device df64*              x_buf    [[buffer(3)]],
    device uint*              op_in    [[buffer(4)]],
    device df64*              partial0 [[buffer(5)]],
    device const lam_krylov_ctrl_t* ctrl [[buffer(6)]],
    constant lam_krylov_params_t& P    [[buffer(7)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup df64 tg0[256];
    int ksys = ctrl->k_sys;
    int kb = ctrl->k_b;
    df64 acc = df64_make(0.0f, 0.0f);
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        df64 bv = lam_k_load_scaled(rhs, i, P.is_f32, ksys);
        df64 xv = lam_k_load_scaled(x0, i, P.is_f32, ksys);
        b_buf[i] = bv;
        x_buf[i] = xv;
        lam_k_store(op_in, i, xv, P.is_f32);
        df64 bn = (kb == ksys) ? bv : lam_k_load_scaled(rhs, i, P.is_f32, kb);
        acc = df64_add(acc, df64_mul(bn, bn));
    }
    tg0[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) {
            tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partial0[tgid] = tg0[0];
    }
}`,
	},
	{
		name: metalKrylovReduceP2Name,
		code: `kernel void lam_krylov_reduce_p2(
    device const df64*       partial0   [[buffer(0)]],
    device const df64*       partial1   [[buffer(1)]],
    device lam_krylov_ctrl_t* ctrl      [[buffer(2)]],
    device atomic_uint*      fault_bits [[buffer(3)]],
    constant lam_krylov_params_t& P     [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup df64 tg0[256];
    threadgroup df64 tg1[256];
    bool dual = (P.mode == 1u || P.mode == 6u || P.mode == 8u);
    tg0[tid] = ((int)tid < P.ng) ? partial0[tid] : df64_make(0.0f, 0.0f);
    if (dual) {
        tg1[tid] = ((int)tid < P.ng) ? partial1[tid] : df64_make(0.0f, 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) {
            tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
            if (dual) {
                tg1[tid] = df64_add(tg1[tid], tg1[tid + h]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        df64 d0 = tg0[0];
        ctrl->d0 = d0;
        ctrl->s0 = df64_pack_ieee64(d0);
        if (dual) {
            df64 d1 = tg1[0];
            ctrl->d1 = d1;
            ctrl->s1 = df64_pack_ieee64(d1);
        }
        if (P.mode == 2u) {
            // PCG z0: rz = r.z
            if (atomic_load_explicit(fault_bits, memory_order_relaxed) != 0u) {
                ctrl->status = 1u;
            } else if (!df64_isfinite(d0)) {
                ctrl->status = 2u;
            } else {
                ctrl->status = 0u;
                ctrl->rz = d0;
            }
        } else if (P.mode == 3u) {
            // PCG pap: alpha = rz / pAp
            if (atomic_load_explicit(fault_bits, memory_order_relaxed) != 0u) {
                ctrl->status = 1u;
            } else if (!df64_isfinite(d0) || lam_k_df64_le_zero(d0)) {
                ctrl->status = 2u;
            } else {
                ctrl->status = 0u;
                ctrl->alpha = df64_div_unchecked(ctrl->rz, d0);
            }
        } else if (P.mode == 4u) {
            // PCG rzNew: beta = rzNew / rz; rz = rzNew
            if (atomic_load_explicit(fault_bits, memory_order_relaxed) != 0u) {
                ctrl->status = 1u;
            } else if (!df64_isfinite(d0) || lam_k_df64_is_zero(ctrl->rz)) {
                ctrl->status = 2u;
            } else {
                ctrl->status = 0u;
                ctrl->beta = df64_div_unchecked(d0, ctrl->rz);
                ctrl->rz = d0;
            }
        } else if (P.mode == 5u) {
            // BiCGSTAB rhv: alpha = rhoNew / rhv
            if (atomic_load_explicit(fault_bits, memory_order_relaxed) != 0u) {
                ctrl->status = 1u;
            } else if (!df64_isfinite(d0) || lam_k_df64_is_zero(d0)) {
                ctrl->status = 2u;
            } else {
                ctrl->status = 0u;
                ctrl->alpha = df64_div_unchecked(ctrl->rz, d0);
            }
        } else if (P.mode == 6u) {
            // BiCGSTAB tt, ts: omega = ts / tt
            df64 d1 = tg1[0];
            if (atomic_load_explicit(fault_bits, memory_order_relaxed) != 0u) {
                ctrl->status = 1u;
            } else if (!df64_isfinite(d0) || lam_k_df64_is_zero(d0)) {
                ctrl->status = 2u;
            } else {
                df64 om = df64_div_unchecked(d1, d0);
                if (!df64_isfinite(om)) {
                    ctrl->status = 2u;
                } else {
                    ctrl->status = 0u;
                    ctrl->omega = om;
                }
            }
        } else if (P.mode == 7u) {
            // BiCGSTAB r0: rhoNew = nr2
            ctrl->rz = d0;
        } else if (P.mode == 8u) {
            // BiCGSTAB nr2, rhoNew -> beta for next iteration (only when status == 0)
            if (ctrl->status == 0u) {
                df64 d1 = tg1[0];
                df64 rho = ctrl->rz;
                ctrl->rz = d1;
                if (!df64_isfinite(d1) || lam_k_df64_is_zero(d1) || lam_k_df64_is_zero(ctrl->omega) || lam_k_df64_is_zero(rho)) {
                    atomic_store_explicit(&ctrl->flags, 2u, memory_order_relaxed);
                } else {
                    ctrl->beta = df64_mul(df64_div_unchecked(d1, rho), df64_div_unchecked(ctrl->alpha, ctrl->omega));
                    atomic_store_explicit(&ctrl->flags, 0u, memory_order_relaxed);
                }
            }
        }
    }
}`,
	},
	{
		name: metalKrylovFinalizeName,
		code: `kernel void lam_krylov_finalize(
    device const df64*              x_buf      [[buffer(0)]],
    device uint*                    out_buf    [[buffer(1)]],
    device const lam_krylov_ctrl_t* ctrl       [[buffer(2)]],
    device atomic_uint*             fault_bits [[buffer(3)]],
    constant lam_krylov_params_t& P            [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid >= P.n) return;
    if (P.mode != 0u) {
        lam_k_store(out_buf, (int)gid, df64_make(0.0f, 0.0f), P.is_f32);
        return;
    }
    df64 xv = x_buf[gid];
    if (!df64_isfinite(xv)) {
        atomic_fetch_or_explicit(fault_bits, LAM_FAULT_NONFINITE, memory_order_relaxed);
        lam_k_store(out_buf, (int)gid, df64_make(0.0f, 0.0f), P.is_f32);
        return;
    }
    int invShift = -ctrl->k_sys;
    if (P.is_f32 != 0u) {
        uint32_t fb = lam_k_ldexp_f32_bits(as_type<uint>(df64_to_f32(xv)), invShift);
        if ((fb & 0x7F800000u) == 0x7F800000u) {
            atomic_fetch_or_explicit(fault_bits, LAM_FAULT_NONFINITE, memory_order_relaxed);
            fb = 0u;
        }
        out_buf[gid] = fb;
    } else {
        uint64_t db = lam_k_ldexp_f64_bits(df64_pack_ieee64(xv), invShift);
        if (((db >> 52) & 0x7FFUL) == 0x7FFUL) {
            atomic_fetch_or_explicit(fault_bits, LAM_FAULT_NONFINITE, memory_order_relaxed);
            db = 0UL;
        }
        out_buf[gid * 2] = (uint)(db & 0xFFFFFFFFUL);
        out_buf[gid * 2 + 1] = (uint)(db >> 32);
    }
}`,
	},
}

var metalKrylovPCGKernels = []metalKrylovKernelSpec{
	{
		name: metalKrylovPcgR0Name,
		code: `kernel void lam_krylov_pcg_r0(
    device const df64*   b_buf    [[buffer(0)]],
    device const uint*   op_out   [[buffer(1)]],
    device df64*         r_buf    [[buffer(2)]],
    device uint*         pre_in   [[buffer(3)]],
    device df64*         partial0 [[buffer(4)]],
    constant lam_krylov_params_t& P [[buffer(5)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup df64 tg0[256];
    df64 acc = df64_make(0.0f, 0.0f);
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        df64 ri = df64_sub(b_buf[i], lam_k_load(op_out, i, P.is_f32));
        r_buf[i] = ri;
        lam_k_store(pre_in, i, ri, P.is_f32);
        acc = df64_add(acc, df64_mul(ri, ri));
    }
    tg0[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) partial0[tgid] = tg0[0];
}`,
	},
	{
		name: metalKrylovPcgZName,
		code: `kernel void lam_krylov_pcg_z(
    device const df64*   r_buf    [[buffer(0)]],
    device const uint*   pre_out  [[buffer(1)]],
    device df64*         z_buf    [[buffer(2)]],
    device df64*         p_buf    [[buffer(3)]],
    device uint*         op_in    [[buffer(4)]],
    device df64*         partial0 [[buffer(5)]],
    constant lam_krylov_params_t& P [[buffer(6)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup df64 tg0[256];
    df64 acc = df64_make(0.0f, 0.0f);
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        df64 zi = lam_k_load(pre_out, i, P.is_f32);
        z_buf[i] = zi;
        if (P.mode == 0u) {
            p_buf[i] = zi;
            lam_k_store(op_in, i, zi, P.is_f32);
        }
        acc = df64_add(acc, df64_mul(r_buf[i], zi));
    }
    tg0[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) partial0[tgid] = tg0[0];
}`,
	},
	{
		name: metalKrylovPcgPapName,
		code: `kernel void lam_krylov_pcg_pap(
    device const df64*   p_buf    [[buffer(0)]],
    device const uint*   op_out   [[buffer(1)]],
    device df64*         ap_buf   [[buffer(2)]],
    device df64*         partial0 [[buffer(3)]],
    constant lam_krylov_params_t& P [[buffer(4)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup df64 tg0[256];
    df64 acc = df64_make(0.0f, 0.0f);
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        df64 ai = lam_k_load(op_out, i, P.is_f32);
        ap_buf[i] = ai;
        acc = df64_add(acc, df64_mul(p_buf[i], ai));
    }
    tg0[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) partial0[tgid] = tg0[0];
}`,
	},
	{
		name: metalKrylovPcgXRName,
		code: `kernel void lam_krylov_pcg_xr(
    device df64*             x_buf    [[buffer(0)]],
    device df64*             r_buf    [[buffer(1)]],
    device const df64*       p_buf    [[buffer(2)]],
    device const df64*       ap_buf   [[buffer(3)]],
    device uint*             pre_in   [[buffer(4)]],
    device df64*             partial0 [[buffer(5)]],
    device const lam_krylov_ctrl_t* ctrl [[buffer(6)]],
    constant lam_krylov_params_t& P   [[buffer(7)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (ctrl->status != 0u) {
        if (tid == 0u) partial0[tgid] = df64_make(0.0f, 0.0f);
        return;
    }
    threadgroup df64 tg0[256];
    df64 alpha = ctrl->alpha;
    df64 acc = df64_make(0.0f, 0.0f);
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        x_buf[i] = df64_add(x_buf[i], df64_mul(alpha, p_buf[i]));
        df64 ri = df64_sub(r_buf[i], df64_mul(alpha, ap_buf[i]));
        r_buf[i] = ri;
        lam_k_store(pre_in, i, ri, P.is_f32);
        acc = df64_add(acc, df64_mul(ri, ri));
    }
    tg0[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) partial0[tgid] = tg0[0];
}`,
	},
	{
		name: metalKrylovPcgPName,
		code: `kernel void lam_krylov_pcg_p(
    device const df64*       z_buf [[buffer(0)]],
    device df64*             p_buf [[buffer(1)]],
    device uint*             op_in [[buffer(2)]],
    device const lam_krylov_ctrl_t* ctrl [[buffer(3)]],
    constant lam_krylov_params_t& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (ctrl->status != 0u || (int)gid >= P.n) return;
    df64 pi = df64_add(z_buf[gid], df64_mul(ctrl->beta, p_buf[gid]));
    p_buf[gid] = pi;
    lam_k_store(op_in, (int)gid, pi, P.is_f32);
}`,
	},
}

var metalKrylovBiCGSTABKernels = []metalKrylovKernelSpec{
	{
		name: metalKrylovBicgR0Name,
		code: `kernel void lam_krylov_bicg_r0(
    device const df64*   b_buf    [[buffer(0)]],
    device const uint*   op_out   [[buffer(1)]],
    device df64*         r_buf    [[buffer(2)]],
    device df64*         rhat_buf [[buffer(3)]],
    device df64*         p_buf    [[buffer(4)]],
    device uint*         pre_in   [[buffer(5)]],
    device df64*         partial0 [[buffer(6)]],
    constant lam_krylov_params_t& P [[buffer(7)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup df64 tg0[256];
    df64 acc = df64_make(0.0f, 0.0f);
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        df64 ri = df64_sub(b_buf[i], lam_k_load(op_out, i, P.is_f32));
        r_buf[i] = ri;
        rhat_buf[i] = ri;
        p_buf[i] = ri;
        lam_k_store(pre_in, i, ri, P.is_f32);
        acc = df64_add(acc, df64_mul(ri, ri));
    }
    tg0[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) partial0[tgid] = tg0[0];
}`,
	},
	{
		name: metalKrylovBicgCopyName,
		code: `kernel void lam_krylov_bicg_copy(
    device const uint*   src_ext  [[buffer(0)]],
    device df64*         dst_df64 [[buffer(1)]],
    device uint*         dst_ext  [[buffer(2)]],
    constant lam_krylov_params_t& P [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid >= P.n) return;
    df64 v = lam_k_load(src_ext, (int)gid, P.is_f32);
    dst_df64[gid] = v;
    lam_k_store(dst_ext, (int)gid, v, P.is_f32);
}`,
	},
	{
		name: metalKrylovBicgRhvName,
		code: `kernel void lam_krylov_bicg_rhv(
    device const df64*   rhat_buf [[buffer(0)]],
    device const uint*   op_out   [[buffer(1)]],
    device df64*         v_buf    [[buffer(2)]],
    device df64*         partial0 [[buffer(3)]],
    constant lam_krylov_params_t& P [[buffer(4)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup df64 tg0[256];
    df64 acc = df64_make(0.0f, 0.0f);
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        df64 vi = lam_k_load(op_out, i, P.is_f32);
        v_buf[i] = vi;
        acc = df64_add(acc, df64_mul(rhat_buf[i], vi));
    }
    tg0[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) partial0[tgid] = tg0[0];
}`,
	},
	{
		name: metalKrylovBicgSName,
		code: `kernel void lam_krylov_bicg_s(
    device const df64*       r_buf    [[buffer(0)]],
    device const df64*       v_buf    [[buffer(1)]],
    device df64*             s_buf    [[buffer(2)]],
    device uint*             pre_in   [[buffer(3)]],
    device df64*             partial0 [[buffer(4)]],
    device const lam_krylov_ctrl_t* ctrl [[buffer(5)]],
    constant lam_krylov_params_t& P   [[buffer(6)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (ctrl->status != 0u) {
        if (tid == 0u) partial0[tgid] = df64_make(0.0f, 0.0f);
        return;
    }
    threadgroup df64 tg0[256];
    df64 alpha = ctrl->alpha;
    df64 acc = df64_make(0.0f, 0.0f);
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        df64 si = df64_sub(r_buf[i], df64_mul(alpha, v_buf[i]));
        s_buf[i] = si;
        lam_k_store(pre_in, i, si, P.is_f32);
        acc = df64_add(acc, df64_mul(si, si));
    }
    tg0[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) partial0[tgid] = tg0[0];
}`,
	},
	{
		name: metalKrylovBicgXEarlyName,
		code: `kernel void lam_krylov_bicg_x_early(
    device df64*             x_buf    [[buffer(0)]],
    device const df64*       phat_buf [[buffer(1)]],
    device const lam_krylov_ctrl_t* ctrl [[buffer(2)]],
    constant lam_krylov_params_t& P   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid >= P.n) return;
    x_buf[gid] = df64_add(x_buf[gid], df64_mul(ctrl->alpha, phat_buf[gid]));
}`,
	},
	{
		name: metalKrylovBicgTName,
		code: `kernel void lam_krylov_bicg_t(
    device const df64*   s_buf    [[buffer(0)]],
    device const uint*   op_out   [[buffer(1)]],
    device df64*         t_buf    [[buffer(2)]],
    device df64*         partial0 [[buffer(3)]],
    device df64*         partial1 [[buffer(4)]],
    constant lam_krylov_params_t& P [[buffer(5)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup df64 tg0[256];
    threadgroup df64 tg1[256];
    df64 acc0 = df64_make(0.0f, 0.0f);
    df64 acc1 = df64_make(0.0f, 0.0f);
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        df64 ti = lam_k_load(op_out, i, P.is_f32);
        t_buf[i] = ti;
        acc0 = df64_add(acc0, df64_mul(ti, ti));
        acc1 = df64_add(acc1, df64_mul(ti, s_buf[i]));
    }
    tg0[tid] = acc0;
    tg1[tid] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) {
            tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
            tg1[tid] = df64_add(tg1[tid], tg1[tid + h]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partial0[tgid] = tg0[0];
        partial1[tgid] = tg1[0];
    }
}`,
	},
	{
		name: metalKrylovBicgXRName,
		code: `kernel void lam_krylov_bicg_xr(
    device df64*             x_buf    [[buffer(0)]],
    device df64*             r_buf    [[buffer(1)]],
    device const df64*       rhat_buf [[buffer(2)]],
    device const df64*       s_buf    [[buffer(3)]],
    device const df64*       t_buf    [[buffer(4)]],
    device const df64*       phat_buf [[buffer(5)]],
    device const df64*       shat_buf [[buffer(6)]],
    device df64*             partial0 [[buffer(7)]],
    device df64*             partial1 [[buffer(8)]],
    device const lam_krylov_ctrl_t* ctrl [[buffer(9)]],
    constant lam_krylov_params_t& P   [[buffer(10)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    if (ctrl->status != 0u) {
        if (tid == 0u) {
            partial0[tgid] = df64_make(0.0f, 0.0f);
            partial1[tgid] = df64_make(0.0f, 0.0f);
        }
        return;
    }
    threadgroup df64 tg0[256];
    threadgroup df64 tg1[256];
    df64 alpha = ctrl->alpha;
    df64 omega = ctrl->omega;
    df64 acc0 = df64_make(0.0f, 0.0f);
    df64 acc1 = df64_make(0.0f, 0.0f);
    int stride = P.ng * 256;
    for (int i = (int)tgid * 256 + (int)tid; i < P.n; i += stride) {
        df64 dx = df64_add(df64_mul(alpha, phat_buf[i]), df64_mul(omega, shat_buf[i]));
        x_buf[i] = df64_add(x_buf[i], dx);
        df64 ri = df64_sub(s_buf[i], df64_mul(omega, t_buf[i]));
        r_buf[i] = ri;
        acc0 = df64_add(acc0, df64_mul(ri, ri));
        acc1 = df64_add(acc1, df64_mul(rhat_buf[i], ri));
    }
    tg0[tid] = acc0;
    tg1[tid] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 128u; h >= 1u; h >>= 1) {
        if (tid < h) {
            tg0[tid] = df64_add(tg0[tid], tg0[tid + h]);
            tg1[tid] = df64_add(tg1[tid], tg1[tid + h]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partial0[tgid] = tg0[0];
        partial1[tgid] = tg1[0];
    }
}`,
	},
	{
		name: metalKrylovBicgPName,
		code: `kernel void lam_krylov_bicg_p(
    device const df64*       r_buf  [[buffer(0)]],
    device df64*             p_buf  [[buffer(1)]],
    device const df64*       v_buf  [[buffer(2)]],
    device uint*             pre_in [[buffer(3)]],
    device const lam_krylov_ctrl_t* ctrl [[buffer(4)]],
    constant lam_krylov_params_t& P [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid >= P.n) return;
    df64 pi = df64_add(r_buf[gid], df64_mul(ctrl->beta, df64_sub(p_buf[gid], df64_mul(ctrl->omega, v_buf[gid]))));
    p_buf[gid] = pi;
    lam_k_store(pre_in, (int)gid, pi, P.is_f32);
}`,
	},
}

// ensureMetalKrylovShaders registers the fixed, reusable GPU Krylov compute kernels
// at most once per Metal shader library.
func ensureMetalKrylovShaders(
	isBiCGSTAB bool,
	hasKernel func(name string) bool,
	addKernel func(name, code string),
) {
	for _, k := range metalKrylovCommonKernels {
		if !hasKernel(k.name) {
			addKernel(k.name, k.code)
		}
	}
	if !isBiCGSTAB {
		for _, k := range metalKrylovPCGKernels {
			if !hasKernel(k.name) {
				addKernel(k.name, k.code)
			}
		}
	} else {
		for _, k := range metalKrylovBiCGSTABKernels {
			if !hasKernel(k.name) {
				addKernel(k.name, k.code)
			}
		}
	}
}

// objcMetalKrylovHelpers is emitted once in the Metal Objective-C host driver whenever
// a kernel uses `Solver.pcg` or `Solver.bicgstab`.
const objcMetalKrylovHelpers = `
typedef struct {
    int32_t  n;
    int32_t  ng;
    uint32_t is_f32;
    uint32_t mode;
} lam_krylov_params_t;

typedef struct {
    uint64_t s0;
    uint64_t s1;
    float    d0_hi, d0_lo;
    float    d1_hi, d1_lo;
    float    alpha_hi, alpha_lo;
    float    beta_hi, beta_lo;
    float    omega_hi, omega_lo;
    float    rz_hi, rz_lo;
    uint32_t status;
    uint32_t flags;
    int32_t  k_sys;
    int32_t  k_b;
} lam_krylov_ctrl_t;

static inline double lam_k_bits_to_f64(uint64_t bits) {
    double d = 0.0;
    memcpy(&d, &bits, sizeof(double));
    return d;
}

static inline void lam_k_disp_p2(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> partBuf,
    id<MTLBuffer> ctrlBuf, id<MTLBuffer> faultBuf,
    int32_t n, int32_t ng, uint32_t isF32, uint32_t mode
) {
    lam_krylov_params_t pr = { n, ng, isF32, mode };
    [enc setComputePipelineState:pso];
    [enc setBuffer:partBuf offset:0 atIndex:0];
    [enc setBuffer:partBuf offset:2048 atIndex:1];
    [enc setBuffer:ctrlBuf offset:0 atIndex:2];
    [enc setBuffer:faultBuf offset:0 atIndex:3];
    [enc setBytes:&pr length:sizeof(pr) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void lam_k_disp_1d(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    int32_t n
) {
    NSUInteger tg = pso.maxTotalThreadsPerThreadgroup;
    if (tg > 256) tg = 256;
    if (tg < 1) tg = 1;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}
`

// emitLayKrylovMetalObjC emits the 100% GPU-resident Krylov loop (PCG or right-preconditioned BiCGSTAB)
// for `compileLayPlanMetal`, reading back only scalar control/convergence values from `ctrlBuf`.
func emitLayKrylovMetalObjC(
	st LayStmt,
	uid int,
	psoIdxByName map[string]int,
	hostExpr func(string) string,
	emit func(indent int, format string, args ...any),
	indent int,
	emitOp func(subIndent int) error,
	emitPre func(subIndent int) error,
) error {
	isF32 := 0
	if DefaultConcreteShape(st.KrylovElemShape).Kind == KindFloat {
		isF32 = 1
	}
	pso := func(name string) string {
		return fmt.Sprintf("psos[%d]", psoIdxByName[name])
	}

	p := fmt.Sprintf("_k%d_", uid)
	nExpr := layDimCExpr(st.KrylovDim, hostExpr)
	emit(indent, "{")
	in1 := indent + 1
	emit(in1, "int32_t %sn = (%s);", p, nExpr)
	emit(in1, "double %stol = lam_k_bits_to_f64(%s);", p, st.KrylovTolHostVar)
	emit(in1, "int32_t %smaxIt = %s;", p, st.KrylovMaxItersHostVar)
	emit(in1, "uint32_t %sinFlt = (%s_flt | %s_flt);", p, st.KrylovTolHostVar, st.KrylovMaxItersHostVar)
	emit(in1, "if (%sn < 0) {", p)
	emit(in1+1, "lam_flush_gpu(&cb, &enc);")
	emit(in1+1, "*(uint32_t*)[fault_buf contents] |= (%sinFlt | LAM_FAULT_OOB);", p)
	emit(in1, "} else if (%sn == 0) {", p)
	emit(in1+1, "if (%sinFlt != 0u) { lam_flush_gpu(&cb, &enc); *(uint32_t*)[fault_buf contents] |= %sinFlt; }", p, p)
	emit(in1, "} else {")
	in2 := indent + 2

	emit(in2, "int32_t %sng = (%sn + 255) / 256; if (%sng > 256) %sng = 256;", p, p, p, p)
	emit(in2, "NSUInteger %svecBytes = (NSUInteger)%sn * 8u;", p, p)
	emit(in2, "id<MTLBuffer> %sbufB = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
	emit(in2, "id<MTLBuffer> %sbufX = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
	emit(in2, "id<MTLBuffer> %sbufR = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
	emit(in2, "id<MTLBuffer> %sbufP = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
	emit(in2, "id<MTLBuffer> %spartBuf = [dev newBufferWithLength:4096u options:MTLResourceStorageModePrivate];", p)
	emit(in2, "id<MTLBuffer> %sctrlBuf = [dev newBufferWithLength:sizeof(lam_krylov_ctrl_t) options:MTLResourceStorageModeShared];", p)
	if !st.KrylovIsBiCGSTAB {
		emit(in2, "id<MTLBuffer> %sbufZ = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufAp = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "if (!%sbufB || !%sbufX || !%sbufR || !%sbufP || !%sbufZ || !%sbufAp || !%spartBuf || !%sctrlBuf) { lam_trap(\"out of memory in PCG\"); }",
			p, p, p, p, p, p, p, p)
	} else {
		emit(in2, "id<MTLBuffer> %sbufRHat = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufV = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufS = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufPHat = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufSHat = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "id<MTLBuffer> %sbufT = [dev newBufferWithLength:%svecBytes options:MTLResourceStorageModePrivate];", p, p)
		emit(in2, "if (!%sbufB || !%sbufX || !%sbufR || !%sbufP || !%sbufRHat || !%sbufV || !%sbufS || !%sbufPHat || !%sbufSHat || !%sbufT || !%spartBuf || !%sctrlBuf) { lam_trap(\"out of memory in BiCGSTAB\"); }",
			p, p, p, p, p, p, p, p, p, p, p, p)
	}
	emit(in2, "lam_krylov_ctrl_t* %sctrl = (lam_krylov_ctrl_t*)[%sctrlBuf contents];", p, p)
	emit(in2, "memset(%sctrl, 0, sizeof(lam_krylov_ctrl_t));", p)

	// Step 1: Exponent scale scan + power-of-2 scaled Init + normB2 reduction (all in ONE command buffer)
	emit(in2, "{")
	emit(in2+1, "lam_ensure_gpu(queue, &cb, &enc);")
	emit(in2+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
	emit(in2+1, "[enc setComputePipelineState:%s];", pso(metalKrylovScaleScanName))
	emit(in2+1, "[enc setBuffer:%s offset:0 atIndex:0];", st.KrylovRhsBufID)
	emit(in2+1, "[enc setBuffer:%s offset:0 atIndex:1];", st.KrylovX0BufID)
	emit(in2+1, "[enc setBuffer:%spartBuf offset:0 atIndex:2];", p)
	emit(in2+1, "[enc setBuffer:%sctrlBuf offset:0 atIndex:3];", p)
	emit(in2+1, "[enc setBuffer:fault_buf offset:0 atIndex:4];")
	emit(in2+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:5];")
	emit(in2+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
	emit(in2+1, "[enc setComputePipelineState:%s];", pso(metalKrylovScaleP2Name))
	emit(in2+1, "[enc setBuffer:%spartBuf offset:0 atIndex:0];", p)
	emit(in2+1, "[enc setBuffer:%sctrlBuf offset:0 atIndex:1];", p)
	emit(in2+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:2];")
	emit(in2+1, "[enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];")
	emit(in2+1, "[enc setComputePipelineState:%s];", pso(metalKrylovInitName))
	emit(in2+1, "[enc setBuffer:%s offset:0 atIndex:0];", st.KrylovRhsBufID)
	emit(in2+1, "[enc setBuffer:%s offset:0 atIndex:1];", st.KrylovX0BufID)
	emit(in2+1, "[enc setBuffer:%sbufB offset:0 atIndex:2];", p)
	emit(in2+1, "[enc setBuffer:%sbufX offset:0 atIndex:3];", p)
	emit(in2+1, "[enc setBuffer:%s offset:0 atIndex:4];", st.KrylovOpInBufID)
	emit(in2+1, "[enc setBuffer:%spartBuf offset:0 atIndex:5];", p)
	emit(in2+1, "[enc setBuffer:%sctrlBuf offset:0 atIndex:6];", p)
	emit(in2+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:7];")
	emit(in2+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
	emit(in2+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 0u);",
		pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
	emit(in2+1, "lam_flush_gpu(&cb, &enc);")
	emit(in2, "}")

	emit(in2, "*(uint32_t*)[fault_buf contents] |= %sinFlt;", p)
	emit(in2, "int %sbadIn = (%sinFlt != 0u || (%sctrl->flags & 1u) != 0u) ? 1 : 0;", p, p, p)
	emit(in2, "if (!%sbadIn && (!isfinite(%stol) || %stol < 0.0 || %smaxIt < 0)) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; }",
		p, p, p, p, p)

	emit(in2, "if (!%sbadIn) {", p)
	in3 := indent + 3
	emit(in3, "double %snormBKb = sqrt(lam_k_bits_to_f64(%sctrl->s0));", p, p)
	emit(in3, "double %sdenomScaled = (%snormBKb > 0.0) ? ldexp(%snormBKb, %sctrl->k_sys - %sctrl->k_b) : ldexp(1.0, %sctrl->k_sys);",
		p, p, p, p, p, p)
	emit(in3, "double %stolAbs = %stol * %sdenomScaled;", p, p, p)
	emit(in3, "int %sconv = 0;", p)
	emit(in3, "uint32_t %ssavedFlt = *(uint32_t*)[fault_buf contents];", p)
	emit(in3, "*(uint32_t*)[fault_buf contents] = 0u;")

	if !st.KrylovIsBiCGSTAB {
		// PCG r0 = b - op(x0), preIn = r0, reduce ||r0||^2:
		if err := emitOp(in3); err != nil {
			return err
		}
		emit(in3, "{")
		emit(in3+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in3+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in3+1, "[enc setComputePipelineState:%s];", pso(metalKrylovPcgR0Name))
		emit(in3+1, "[enc setBuffer:%sbufB offset:0 atIndex:0];", p)
		emit(in3+1, "[enc setBuffer:%s offset:0 atIndex:1];", st.KrylovOpOutBufID)
		emit(in3+1, "[enc setBuffer:%sbufR offset:0 atIndex:2];", p)
		emit(in3+1, "[enc setBuffer:%s offset:0 atIndex:3];", st.KrylovPreInBufID)
		emit(in3+1, "[enc setBuffer:%spartBuf offset:0 atIndex:4];", p)
		emit(in3+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:5];")
		emit(in3+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in3+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 0u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in3+1, "lam_flush_gpu(&cb, &enc);")
		emit(in3, "}")
		emit(in3, "if (*(uint32_t*)[fault_buf contents] != 0u) { %sbadIn = 1; %sconv = 1; } else {", p, p)
		in4 := in3 + 1
		emit(in4, "double _nr2 = lam_k_bits_to_f64(%sctrl->s0);", p)
		emit(in4, "if (!isfinite(_nr2)) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NONFINITE; %sbadIn = 1; }", p)
		emit(in4, "else if (sqrt(_nr2) <= %stolAbs) { %sconv = 1; }", p, p)
		emit(in4, "else if (%smaxIt > 0) {", p)
		in5 := in4 + 1
		// z0 = pre(r0), p0 = z0, opIn = p0, rz = r.z:
		if err := emitPre(in5); err != nil {
			return err
		}
		emit(in5, "{")
		emit(in5+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in5+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in5+1, "[enc setComputePipelineState:%s];", pso(metalKrylovPcgZName))
		emit(in5+1, "[enc setBuffer:%sbufR offset:0 atIndex:0];", p)
		emit(in5+1, "[enc setBuffer:%s offset:0 atIndex:1];", st.KrylovPreOutBufID)
		emit(in5+1, "[enc setBuffer:%sbufZ offset:0 atIndex:2];", p)
		emit(in5+1, "[enc setBuffer:%sbufP offset:0 atIndex:3];", p)
		emit(in5+1, "[enc setBuffer:%s offset:0 atIndex:4];", st.KrylovOpInBufID)
		emit(in5+1, "[enc setBuffer:%spartBuf offset:0 atIndex:5];", p)
		emit(in5+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:6];")
		emit(in5+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in5+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 2u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in5+1, "lam_flush_gpu(&cb, &enc);")
		emit(in5, "}")
		emit(in5, "if (%sctrl->status == 1u) { %sbadIn = 1; %sconv = 1; }", p, p, p)
		emit(in5, "else if (%sctrl->status == 2u) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; }", p, p)
		emit(in5, "else {")
		in6 := in5 + 1
		emit(in6, "for (int32_t %siter = 0; %siter < %smaxIt; %siter++) {", p, p, p, p)
		in7 := in6 + 1
		// Command buffer 1: op(p) -> pap -> alpha -> xr + preIn + nr2:
		if err := emitOp(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in7+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovPcgPapName))
		emit(in7+1, "[enc setBuffer:%sbufP offset:0 atIndex:0];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:1];", st.KrylovOpOutBufID)
		emit(in7+1, "[enc setBuffer:%sbufAp offset:0 atIndex:2];", p)
		emit(in7+1, "[enc setBuffer:%spartBuf offset:0 atIndex:3];", p)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:4];")
		emit(in7+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 3u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovPcgXRName))
		emit(in7+1, "[enc setBuffer:%sbufX offset:0 atIndex:0];", p)
		emit(in7+1, "[enc setBuffer:%sbufR offset:0 atIndex:1];", p)
		emit(in7+1, "[enc setBuffer:%sbufP offset:0 atIndex:2];", p)
		emit(in7+1, "[enc setBuffer:%sbufAp offset:0 atIndex:3];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:4];", st.KrylovPreInBufID)
		emit(in7+1, "[enc setBuffer:%spartBuf offset:0 atIndex:5];", p)
		emit(in7+1, "[enc setBuffer:%sctrlBuf offset:0 atIndex:6];", p)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:7];")
		emit(in7+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 0u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7+1, "lam_flush_gpu(&cb, &enc);")
		emit(in7, "}")
		emit(in7, "if (%sctrl->status == 1u) { %sbadIn = 1; %sconv = 1; break; }", p, p, p)
		emit(in7, "if (%sctrl->status == 2u) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", p, p)
		emit(in7, "double _nr = lam_k_bits_to_f64(%sctrl->s0);", p)
		emit(in7, "if (!isfinite(_nr)) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NONFINITE; %sbadIn = 1; break; }", p)
		emit(in7, "if (sqrt(_nr) <= %stolAbs) { %sconv = 1; break; }", p, p)
		emit(in7, "if (%siter + 1 >= %smaxIt) { break; }", p, p)

		// Command buffer 2: pre(r) -> rzNew -> beta -> p + opIn:
		if err := emitPre(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in7+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 1u };", p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovPcgZName))
		emit(in7+1, "[enc setBuffer:%sbufR offset:0 atIndex:0];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:1];", st.KrylovPreOutBufID)
		emit(in7+1, "[enc setBuffer:%sbufZ offset:0 atIndex:2];", p)
		emit(in7+1, "[enc setBuffer:%sbufP offset:0 atIndex:3];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:4];", st.KrylovOpInBufID)
		emit(in7+1, "[enc setBuffer:%spartBuf offset:0 atIndex:5];", p)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:6];")
		emit(in7+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 4u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovPcgPName))
		emit(in7+1, "[enc setBuffer:%sbufZ offset:0 atIndex:0];", p)
		emit(in7+1, "[enc setBuffer:%sbufP offset:0 atIndex:1];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:2];", st.KrylovOpInBufID)
		emit(in7+1, "[enc setBuffer:%sctrlBuf offset:0 atIndex:3];", p)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:4];")
		emit(in7+1, "lam_k_disp_1d(enc, %s, %sn);", pso(metalKrylovPcgPName), p)
		emit(in7+1, "lam_flush_gpu(&cb, &enc);")
		emit(in7, "}")
		emit(in7, "if (%sctrl->status == 1u) { %sbadIn = 1; %sconv = 1; break; }", p, p, p)
		emit(in7, "if (%sctrl->status == 2u) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", p, p)
		emit(in6, "}")
		emit(in5, "}")
		emit(in4, "}")
		emit(in3, "}")
	} else {
		// BiCGSTAB r0 = b - op(x0), rHat = r0, p = r0, preIn = r0, reduce ||r0||^2 & set rz = rhoNew:
		if err := emitOp(in3); err != nil {
			return err
		}
		emit(in3, "{")
		emit(in3+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in3+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in3+1, "[enc setComputePipelineState:%s];", pso(metalKrylovBicgR0Name))
		emit(in3+1, "[enc setBuffer:%sbufB offset:0 atIndex:0];", p)
		emit(in3+1, "[enc setBuffer:%s offset:0 atIndex:1];", st.KrylovOpOutBufID)
		emit(in3+1, "[enc setBuffer:%sbufR offset:0 atIndex:2];", p)
		emit(in3+1, "[enc setBuffer:%sbufRHat offset:0 atIndex:3];", p)
		emit(in3+1, "[enc setBuffer:%sbufP offset:0 atIndex:4];", p)
		emit(in3+1, "[enc setBuffer:%s offset:0 atIndex:5];", st.KrylovPreInBufID)
		emit(in3+1, "[enc setBuffer:%spartBuf offset:0 atIndex:6];", p)
		emit(in3+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:7];")
		emit(in3+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in3+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 7u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in3+1, "lam_flush_gpu(&cb, &enc);")
		emit(in3, "}")
		emit(in3, "if (*(uint32_t*)[fault_buf contents] != 0u) { %sbadIn = 1; %sconv = 1; } else {", p, p)
		in4 := in3 + 1
		emit(in4, "double _nr2 = lam_k_bits_to_f64(%sctrl->s0);", p)
		emit(in4, "if (!isfinite(_nr2)) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NONFINITE; %sbadIn = 1; }", p)
		emit(in4, "else if (sqrt(_nr2) <= %stolAbs) { %sconv = 1; }", p, p)
		emit(in4, "else if (%smaxIt > 0) {", p)
		in5 := in4 + 1
		emit(in5, "if (_nr2 == 0.0) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; } else {", p)
		in6 := in5 + 1
		emit(in6, "for (int32_t %siter = 0; %siter < %smaxIt; %siter++) {", p, p, p, p)
		in7 := in6 + 1
		// Command buffer 1: (if iter > 0: update p -> preIn) -> pre(p) -> copy pHat & opIn:
		emit(in7, "if (%siter > 0) {", p)
		emit(in7+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in7+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovBicgPName))
		emit(in7+1, "[enc setBuffer:%sbufR offset:0 atIndex:0];", p)
		emit(in7+1, "[enc setBuffer:%sbufP offset:0 atIndex:1];", p)
		emit(in7+1, "[enc setBuffer:%sbufV offset:0 atIndex:2];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:3];", st.KrylovPreInBufID)
		emit(in7+1, "[enc setBuffer:%sctrlBuf offset:0 atIndex:4];", p)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:5];")
		emit(in7+1, "lam_k_disp_1d(enc, %s, %sn);", pso(metalKrylovBicgPName), p)
		emit(in7, "}")
		if err := emitPre(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in7+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovBicgCopyName))
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:0];", st.KrylovPreOutBufID)
		emit(in7+1, "[enc setBuffer:%sbufPHat offset:0 atIndex:1];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:2];", st.KrylovOpInBufID)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:3];")
		emit(in7+1, "lam_k_disp_1d(enc, %s, %sn);", pso(metalKrylovBicgCopyName), p)
		emit(in7+1, "lam_flush_gpu(&cb, &enc);")
		emit(in7, "}")
		emit(in7, "if (*(uint32_t*)[fault_buf contents] != 0u) { %sbadIn = 1; %sconv = 1; break; }", p, p)

		// Command buffer 2: op(pHat) -> rhv -> alpha -> s + preIn + ns2:
		if err := emitOp(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in7+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovBicgRhvName))
		emit(in7+1, "[enc setBuffer:%sbufRHat offset:0 atIndex:0];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:1];", st.KrylovOpOutBufID)
		emit(in7+1, "[enc setBuffer:%sbufV offset:0 atIndex:2];", p)
		emit(in7+1, "[enc setBuffer:%spartBuf offset:0 atIndex:3];", p)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:4];")
		emit(in7+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 5u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovBicgSName))
		emit(in7+1, "[enc setBuffer:%sbufR offset:0 atIndex:0];", p)
		emit(in7+1, "[enc setBuffer:%sbufV offset:0 atIndex:1];", p)
		emit(in7+1, "[enc setBuffer:%sbufS offset:0 atIndex:2];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:3];", st.KrylovPreInBufID)
		emit(in7+1, "[enc setBuffer:%spartBuf offset:0 atIndex:4];", p)
		emit(in7+1, "[enc setBuffer:%sctrlBuf offset:0 atIndex:5];", p)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:6];")
		emit(in7+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 0u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7+1, "lam_flush_gpu(&cb, &enc);")
		emit(in7, "}")
		emit(in7, "if (%sctrl->status == 1u) { %sbadIn = 1; %sconv = 1; break; }", p, p, p)
		emit(in7, "if (%sctrl->status == 2u) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", p, p)
		emit(in7, "double _ns2 = lam_k_bits_to_f64(%sctrl->s0);", p)
		emit(in7, "if (!isfinite(_ns2)) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NONFINITE; %sbadIn = 1; break; }", p)
		emit(in7, "if (sqrt(_ns2) <= %stolAbs) {", p)
		emit(in7+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in7+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovBicgXEarlyName))
		emit(in7+1, "[enc setBuffer:%sbufX offset:0 atIndex:0];", p)
		emit(in7+1, "[enc setBuffer:%sbufPHat offset:0 atIndex:1];", p)
		emit(in7+1, "[enc setBuffer:%sctrlBuf offset:0 atIndex:2];", p)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:3];")
		emit(in7+1, "lam_k_disp_1d(enc, %s, %sn);", pso(metalKrylovBicgXEarlyName), p)
		emit(in7+1, "%sconv = 1; break;", p)
		emit(in7, "}")

		// Command buffer 3: pre(s) -> copy sHat & opIn:
		if err := emitPre(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in7+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovBicgCopyName))
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:0];", st.KrylovPreOutBufID)
		emit(in7+1, "[enc setBuffer:%sbufSHat offset:0 atIndex:1];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:2];", st.KrylovOpInBufID)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:3];")
		emit(in7+1, "lam_k_disp_1d(enc, %s, %sn);", pso(metalKrylovBicgCopyName), p)
		emit(in7+1, "lam_flush_gpu(&cb, &enc);")
		emit(in7, "}")
		emit(in7, "if (*(uint32_t*)[fault_buf contents] != 0u) { %sbadIn = 1; %sconv = 1; break; }", p, p)

		// Command buffer 4: op(sHat) -> t, tt, ts -> omega -> x, r, nr2, rhoNew -> beta:
		if err := emitOp(in7); err != nil {
			return err
		}
		emit(in7, "{")
		emit(in7+1, "lam_ensure_gpu(queue, &cb, &enc);")
		emit(in7+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, 0u };", p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovBicgTName))
		emit(in7+1, "[enc setBuffer:%sbufS offset:0 atIndex:0];", p)
		emit(in7+1, "[enc setBuffer:%s offset:0 atIndex:1];", st.KrylovOpOutBufID)
		emit(in7+1, "[enc setBuffer:%sbufT offset:0 atIndex:2];", p)
		emit(in7+1, "[enc setBuffer:%spartBuf offset:0 atIndex:3];", p)
		emit(in7+1, "[enc setBuffer:%spartBuf offset:2048 atIndex:4];", p)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:5];")
		emit(in7+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 6u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7+1, "[enc setComputePipelineState:%s];", pso(metalKrylovBicgXRName))
		emit(in7+1, "[enc setBuffer:%sbufX offset:0 atIndex:0];", p)
		emit(in7+1, "[enc setBuffer:%sbufR offset:0 atIndex:1];", p)
		emit(in7+1, "[enc setBuffer:%sbufRHat offset:0 atIndex:2];", p)
		emit(in7+1, "[enc setBuffer:%sbufS offset:0 atIndex:3];", p)
		emit(in7+1, "[enc setBuffer:%sbufT offset:0 atIndex:4];", p)
		emit(in7+1, "[enc setBuffer:%sbufPHat offset:0 atIndex:5];", p)
		emit(in7+1, "[enc setBuffer:%sbufSHat offset:0 atIndex:6];", p)
		emit(in7+1, "[enc setBuffer:%spartBuf offset:0 atIndex:7];", p)
		emit(in7+1, "[enc setBuffer:%spartBuf offset:2048 atIndex:8];", p)
		emit(in7+1, "[enc setBuffer:%sctrlBuf offset:0 atIndex:9];", p)
		emit(in7+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:10];")
		emit(in7+1, "[enc dispatchThreadgroups:MTLSizeMake((NSUInteger)%sng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];", p)
		emit(in7+1, "lam_k_disp_p2(enc, %s, %spartBuf, %sctrlBuf, fault_buf, %sn, %sng, %du, 8u);",
			pso(metalKrylovReduceP2Name), p, p, p, p, isF32)
		emit(in7+1, "lam_flush_gpu(&cb, &enc);")
		emit(in7, "}")
		emit(in7, "if (%sctrl->status == 1u) { %sbadIn = 1; %sconv = 1; break; }", p, p, p)
		emit(in7, "if (%sctrl->status == 2u) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", p, p)
		emit(in7, "double _nr = lam_k_bits_to_f64(%sctrl->s0);", p)
		emit(in7, "if (!isfinite(_nr)) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NONFINITE; %sbadIn = 1; break; }", p)
		emit(in7, "if (sqrt(_nr) <= %stolAbs) { %sconv = 1; break; }", p, p)
		emit(in7, "if (%siter + 1 >= %smaxIt) { break; }", p, p)
		emit(in7, "if (%sctrl->flags == 2u) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NOCONVERGE; %sbadIn = 1; break; }", p, p)
		emit(in6, "}")
		emit(in5, "}")
		emit(in4, "}")
		emit(in3, "}")
	}

	emit(in3, "lam_flush_gpu(&cb, &enc);")
	emit(in3, "*(uint32_t*)[fault_buf contents] |= %ssavedFlt;", p)
	emit(in3, "if (!%sconv) { *(uint32_t*)[fault_buf contents] |= LAM_FAULT_NOCONVERGE; }", p)
	emit(in2, "}")

	// Finalize: unscale x by 2^(-k_sys) (or write 0 if badIn) from GPU df64 to outBuf (stays pipelined in cb/enc!):
	emit(in2, "{")
	emit(in2+1, "lam_ensure_gpu(queue, &cb, &enc);")
	emit(in2+1, "lam_krylov_params_t _pr = { %sn, %sng, %du, (uint32_t)(%sbadIn ? 1u : 0u) };", p, p, isF32, p)
	emit(in2+1, "[enc setComputePipelineState:%s];", pso(metalKrylovFinalizeName))
	emit(in2+1, "[enc setBuffer:%sbufX offset:0 atIndex:0];", p)
	emit(in2+1, "[enc setBuffer:%s offset:0 atIndex:1];", st.OutBufID)
	emit(in2+1, "[enc setBuffer:%sctrlBuf offset:0 atIndex:2];", p)
	emit(in2+1, "[enc setBuffer:fault_buf offset:0 atIndex:3];")
	emit(in2+1, "[enc setBytes:&_pr length:sizeof(_pr) atIndex:4];")
	emit(in2+1, "lam_k_disp_1d(enc, %s, %sn);", pso(metalKrylovFinalizeName), p)
	emit(in2, "}")
	emit(in1, "}")
	emit(indent, "}")
	return nil
}

// swiftKrylovPSOsInitExpr builds the Swift `_LamKrylovPSOs(...)` initializer expression for a
// `swiftStageKrylov` dispatch using the compiled `self.pipelines[...]` table.
func swiftKrylovPSOsInitExpr(isBiCGSTAB bool, psoIdxByName map[string]int) string {
	idx := func(name string) string {
		if i, ok := psoIdxByName[name]; ok {
			return fmt.Sprintf("self.pipelines[%d]", i)
		}
		return "nil"
	}
	var parts []string
	parts = append(parts,
		fmt.Sprintf("scaleScan: %s", idx(metalKrylovScaleScanName)),
		fmt.Sprintf("scaleP2: %s", idx(metalKrylovScaleP2Name)),
		fmt.Sprintf("initK: %s", idx(metalKrylovInitName)),
		fmt.Sprintf("reduceP2: %s", idx(metalKrylovReduceP2Name)),
		fmt.Sprintf("finalize: %s", idx(metalKrylovFinalizeName)),
	)
	if !isBiCGSTAB {
		parts = append(parts,
			fmt.Sprintf("pcgR0: %s", idx(metalKrylovPcgR0Name)),
			fmt.Sprintf("pcgZ: %s", idx(metalKrylovPcgZName)),
			fmt.Sprintf("pcgPap: %s", idx(metalKrylovPcgPapName)),
			fmt.Sprintf("pcgXR: %s", idx(metalKrylovPcgXRName)),
			fmt.Sprintf("pcgP: %s", idx(metalKrylovPcgPName)),
		)
	} else {
		parts = append(parts,
			fmt.Sprintf("bicgR0: %s", idx(metalKrylovBicgR0Name)),
			fmt.Sprintf("bicgCopy: %s", idx(metalKrylovBicgCopyName)),
			fmt.Sprintf("bicgRhv: %s", idx(metalKrylovBicgRhvName)),
			fmt.Sprintf("bicgS: %s", idx(metalKrylovBicgSName)),
			fmt.Sprintf("bicgXEarly: %s", idx(metalKrylovBicgXEarlyName)),
			fmt.Sprintf("bicgT: %s", idx(metalKrylovBicgTName)),
			fmt.Sprintf("bicgXR: %s", idx(metalKrylovBicgXRName)),
			fmt.Sprintf("bicgP: %s", idx(metalKrylovBicgPName)),
		)
	}
	return "_LamKrylovPSOs(" + strings.Join(parts, ", ") + ")"
}
