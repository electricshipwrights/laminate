package lam

import "math"

// SplitF64ToDF64 decomposes an IEEE-754 float64 constant into a normalized round-to-nearest
// double-float `(hi, lo)` pair (`double(hi) + double(lo) == d` to ~49 mantissa bits).
func SplitF64ToDF64(d float64) (float32, float32) {
	if d == 0.0 || math.IsNaN(d) || math.IsInf(d, 0) {
		return float32(d), 0.0
	}
	hi := float32(d)
	if math.IsInf(float64(hi), 0) {
		return hi, 0.0
	}
	lo := float32(d - float64(hi))
	return hi, lo
}

// cEmuDF64Runtime is the strict non-contracted (`clang -O3 -ffp-contract=off`) C99 `df64`
// double-float runtime shared structurally with `metalDF64Runtime`.
const cEmuDF64Runtime = `
#pragma STDC FP_CONTRACT OFF

static inline uint32_t lam_f32_to_u32(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return u;
}
static inline float lam_u32_to_f32(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
static inline int lam_clz32(uint32_t x) {
    return x == 0u ? 32 : __builtin_clz(x);
}
static inline float lam_fma32(float a, float b, float c) {
    return fmaf(a, b, c);
}
static inline bool lam_isfinite32(float x) {
    return isfinite(x) != 0;
}
static inline float lam_rint32(float x) {
    return rintf(x);
}
static inline float lam_sqrt32_raw(float x) {
    return sqrtf(x);
}

typedef struct {
    float hi;
    float lo;
} df64;

typedef struct {
    df64 s;
    df64 c;
} df64_pair;

static inline df64 df64_make(float hi, float lo) {
    df64 r;
    r.hi = hi;
    r.lo = lo;
    return r;
}
` + df64SharedCoreCAndMetal + `
static inline df64 df64_div_safe(df64 a, df64 b) {
    if (__builtin_expect(b.hi == 0.0f && b.lo == 0.0f, 0)) return a;
    return df64_div_unchecked(a, b);
}
static inline df64 df64_sqrt_safe(df64 a) {
    if (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) {
        return df64_make(0.0f, 0.0f);
    }
    return df64_sqrt_nonneg(a);
}
static inline uint32_t lam_df64_sqrt_fault(df64 a) {
    const float neg1e6_hi = lam_u32_to_f32(0xb58637bdu); // -9.999999974752427e-07f
    const float neg1e6_lo = lam_u32_to_f32(0xa735ed8du); // -2.524757246870664e-15f
    return (a.hi < neg1e6_hi || (a.hi == neg1e6_hi && a.lo < neg1e6_lo)) ? LAM_FAULT_DOMAIN : 0u;
}
static inline bool df64_isfinite(df64 a) {
    return lam_isfinite32(a.hi) && lam_isfinite32(a.lo);
}
static inline df64 df64_load_ieee64(const float* buf, int off) {
    uint32_t lo = lam_f32_to_u32(buf[off]);
    uint32_t hi = lam_f32_to_u32(buf[off + 1]);
    return df64_unpack_ieee64(((uint64_t)hi << 32) | (uint64_t)lo);
}
static inline void df64_store_ieee64(float* buf, int off, df64 v) {
    uint64_t bits = df64_pack_ieee64(v);
    buf[off] = lam_u32_to_f32((uint32_t)(bits & 0xFFFFFFFFULL));
    buf[off + 1] = lam_u32_to_f32((uint32_t)(bits >> 32));
}
`

// metalDF64Runtime is the Apple Metal Shading Language `df64` runtime using `metal::precise::fma`
// and `#pragma METAL fp math_mode(safe)` so error-free transforms never contract away.
const metalDF64Runtime = `
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 320
#pragma METAL fp math_mode(safe)
#endif
#pragma clang fp contract(off)

typedef uint uint32_t;
typedef ulong uint64_t;
typedef long int64_t;

inline uint32_t lam_f32_to_u32(float f) { return as_type<uint>(f); }
inline float lam_u32_to_f32(uint32_t u) { return as_type<float>(u); }
inline int lam_clz32(uint32_t x) { return (int)clz(x); }
inline float lam_fma32(float a, float b, float c) { return metal::precise::fma(a, b, c); }
inline bool lam_isfinite32(float x) { return isfinite(x); }
inline float lam_rint32(float x) { return rint(x); }
inline float lam_sqrt32_raw(float x) { return metal::precise::sqrt(x); }

struct df64 {
    float hi;
    float lo;
};

struct df64_pair {
    df64 s;
    df64 c;
};

inline df64 df64_make(float hi, float lo) {
    df64 r;
    r.hi = hi;
    r.lo = lo;
    return r;
}
` + df64SharedCoreMetalWrapper + `
inline df64 df64_div_safe(df64 a, df64 b) {
    if (b.hi == 0.0f && b.lo == 0.0f) {
        return a;
    }
    return df64_div_unchecked(a, b);
}
inline df64 df64_sqrt_safe(df64 a) {
    if (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) {
        return df64_make(0.0f, 0.0f);
    }
    return df64_sqrt_nonneg(a);
}
inline uint lam_df64_sqrt_fault(df64 a) {
    const float neg1e6_hi = lam_u32_to_f32(0xb58637bdu); // -9.999999974752427e-07f
    const float neg1e6_lo = lam_u32_to_f32(0xa735ed8du); // -2.524757246870664e-15f
    return (a.hi < neg1e6_hi || (a.hi == neg1e6_hi && a.lo < neg1e6_lo)) ? LAM_FAULT_DOMAIN : 0u;
}
inline bool df64_isfinite(df64 a) {
    return lam_isfinite32(a.hi) && lam_isfinite32(a.lo);
}
inline df64 df64_load_ieee64(device const float* buf, int off) {
    device const uint32_t* ubuf = (device const uint32_t*)buf;
    uint32_t lo = ubuf[off];
    uint32_t hi = ubuf[off + 1];
    return df64_unpack_ieee64(((uint64_t)hi << 32) | (uint64_t)lo);
}
inline void df64_store_ieee64(device float* buf, int off, df64 v) {
    uint64_t bits = df64_pack_ieee64(v);
    device uint32_t* ubuf = (device uint32_t*)buf;
    ubuf[off] = (uint32_t)(bits & 0xFFFFFFFFUL);
    ubuf[off + 1] = (uint32_t)(bits >> 32);
}
`

// df64CoreBody defines the pure 32/64-bit integer + IEEE binary32 EFT double-float kernels.
// Macros `LAM_INLINE` allow identical compilation in C99 (`static inline`) and Metal MSL (`inline`).
const df64SharedCoreBody = `
LAM_INLINE df64 df64_from_f32(float x) {
    return df64_make(x, 0.0f);
}

LAM_INLINE float df64_to_f32(df64 a) {
    return a.hi + a.lo;
}

LAM_INLINE df64 df64_from_i32(int n) {
    float hi = (float)n;
    int64_t rem = (int64_t)n - (int64_t)hi;
    return df64_make(hi, (float)rem);
}

LAM_INLINE df64 df64_neg(df64 a) {
    return df64_make(-a.hi, -a.lo);
}

LAM_INLINE df64 df64_quick_two_sum(float a, float b) {
    float s = a + b;
    if (!lam_isfinite32(s)) return df64_make(s, 0.0f);
    float e = b - (s - a);
    return df64_make(s, e);
}

LAM_INLINE df64 df64_two_sum(float a, float b) {
    float s = a + b;
    if (!lam_isfinite32(s)) return df64_make(s, 0.0f);
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return df64_make(s, e);
}

LAM_INLINE df64 df64_two_prod(float a, float b) {
    float p = a * b;
    if (!lam_isfinite32(p)) return df64_make(p, 0.0f);
    float e = lam_fma32(a, b, -p);
    return df64_make(p, e);
}

LAM_INLINE df64 df64_add(df64 a, df64 b) {
    df64 s = df64_two_sum(a.hi, b.hi);
    if (!lam_isfinite32(s.hi)) return s;
    df64 t = df64_two_sum(a.lo, b.lo);
    s.lo = s.lo + t.hi;
    s = df64_quick_two_sum(s.hi, s.lo);
    s.lo = s.lo + t.lo;
    return df64_quick_two_sum(s.hi, s.lo);
}

LAM_INLINE df64 df64_add_f32(df64 a, float b) {
    df64 s = df64_two_sum(a.hi, b);
    if (!lam_isfinite32(s.hi)) return s;
    s.lo = s.lo + a.lo;
    return df64_quick_two_sum(s.hi, s.lo);
}

LAM_INLINE df64 df64_sub(df64 a, df64 b) {
    return df64_add(a, df64_neg(b));
}

LAM_INLINE df64 df64_mul(df64 a, df64 b) {
    df64 p = df64_two_prod(a.hi, b.hi);
    if (!lam_isfinite32(p.hi)) return p;
    p.lo = lam_fma32(a.hi, b.lo, lam_fma32(a.lo, b.hi, p.lo));
    return df64_quick_two_sum(p.hi, p.lo);
}

LAM_INLINE df64 df64_mul_f32(df64 a, float b) {
    df64 p = df64_two_prod(a.hi, b);
    if (!lam_isfinite32(p.hi)) return p;
    p.lo = lam_fma32(a.lo, b, p.lo);
    return df64_quick_two_sum(p.hi, p.lo);
}

LAM_INLINE df64 df64_div_unchecked(df64 a, df64 b) {
    if (!lam_isfinite32(a.hi) || !lam_isfinite32(b.hi)) {
        return df64_make(a.hi / b.hi, 0.0f);
    }
    float q1 = a.hi / b.hi;
    if (!lam_isfinite32(q1) || q1 == 0.0f) return df64_make(q1, 0.0f);
    df64 r = df64_sub(a, df64_mul_f32(b, q1));
    float q2 = r.hi / b.hi;
    r = df64_sub(r, df64_mul_f32(b, q2));
    float q3 = r.hi / b.hi;
    df64 out = df64_quick_two_sum(q1, q2);
    return df64_add_f32(out, q3);
}

LAM_INLINE df64 df64_sqrt_nonneg(df64 a) {
    if (a.hi == 0.0f && a.lo == 0.0f) return df64_make(0.0f, 0.0f);
    if (!lam_isfinite32(a.hi)) return df64_make(a.hi, 0.0f);
    float x = lam_sqrt32_raw(a.hi);
    df64 x2 = df64_two_prod(x, x);
    df64 r = df64_sub(a, x2);
    df64 y = df64_add(df64_make(x, 0.0f), df64_div_unchecked(r, df64_make(2.0f * x, 0.0f)));
    df64 r2 = df64_sub(a, df64_mul(y, y));
    float dy2 = r2.hi / (2.0f * y.hi);
    return df64_add_f32(y, dy2);
}

typedef struct {
    float h;
    float m;
    float l;
} df64_tf3;

LAM_INLINE df64_tf3 df64_tf3_renorm(float a0, float a1, float a2) {
    df64 s1 = df64_two_sum(a1, a2);
    df64 s0 = df64_two_sum(a0, s1.hi);
    df64 s2 = df64_two_sum(s0.lo, s1.lo);
    df64_tf3 out;
    out.h = s0.hi;
    out.m = s2.hi;
    out.l = s2.lo;
    return out;
}

LAM_INLINE df64_tf3 df64_tf3_add_f32(df64_tf3 t, float x) {
    df64 s0 = df64_two_sum(t.h, x);
    df64 s1 = df64_two_sum(t.m, s0.lo);
    return df64_tf3_renorm(s0.hi, s1.hi, t.l + s1.lo);
}

LAM_INLINE df64_tf3 df64_tf3_sub_pio2(df64_tf3 t, float kf, float p0, float p1, float p2, float p3, float p4) {
    df64 q0 = df64_two_prod(kf, p0);
    df64 q1 = df64_two_prod(kf, p1);
    df64 q2 = df64_two_prod(kf, p2);
    df64 q3 = df64_two_prod(kf, p3);
    t = df64_tf3_add_f32(t, -q0.hi);
    t = df64_tf3_add_f32(t, -q0.lo);
    t = df64_tf3_add_f32(t, -q1.hi);
    t = df64_tf3_add_f32(t, -q1.lo);
    t = df64_tf3_add_f32(t, -q2.hi);
    t = df64_tf3_add_f32(t, -q2.lo);
    t = df64_tf3_add_f32(t, -q3.hi);
    t = df64_tf3_add_f32(t, -q3.lo);
    t = df64_tf3_add_f32(t, -kf * p4);
    return t;
}

LAM_INLINE int lam_f32_int_mod4(float kf) {
    float ak = kf < 0.0f ? -kf : kf;
    if (ak >= 33554432.0f) {
        return 0; // |kf| >= 2^25 => ULP(kf) >= 4 => exact integer multiple of 4
    }
    int m = ((int)kf) % 4;
    return m < 0 ? m + 4 : m;
}

typedef struct {
    df64 r;
    int quad;
} df64_pio2_red;

// Exact 288-bit Payne-Hanek Q2.62 modular product 'val * (2/pi) mod 4' for any finite float32 up to 3.4e38.
LAM_INLINE uint64_t df64_ph_f32_q62(float val) {
    uint32_t bits = lam_f32_to_u32(val);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits == 0u) return (uint64_t)0u;
    uint32_t sign = bits >> 31;
    int exp_raw = (int)((abs_bits >> 23) & 0xFFu);
    int exp;
    uint64_t mant;
    if (exp_raw == 0) {
        int lz = lam_clz32(abs_bits & 0x7FFFFFu) - 8;
        exp = -126 - lz;
        mant = (uint64_t)((abs_bits & 0x7FFFFFu) << lz);
    } else {
        exp = exp_raw - 127;
        mant = (uint64_t)((abs_bits & 0x7FFFFFu) | 0x800000u);
    }
    const uint32_t two_over_pi[9] = {
        0xa2f9836eu, 0x4e441529u, 0xfc2757d1u,
        0xf534ddc0u, 0xdb629599u, 0x3c439041u,
        0xfe5163abu, 0xdebbc561u, 0xb7246e3au
    };
    int shift0 = exp - 23 + 62;
    uint64_t acc = (uint64_t)0u;
    for (int w = 0; w < 9; w++) {
        int sh = shift0 - 32 * (w + 1);
        if (sh >= 64 || sh <= -64) continue;
        uint64_t prod = mant * (uint64_t)two_over_pi[w];
        if (sh >= 0) {
            acc += (prod << (uint32_t)sh);
        } else {
            acc += (prod >> (uint32_t)(-sh));
        }
    }
    if (sign != 0u) {
        acc = (~acc) + (uint64_t)1u;
    }
    return acc;
}

LAM_INLINE df64_pio2_red df64_payne_hanek_pio2(df64 x, float pio2_0, float pio2_1, float pio2_2) {
    uint64_t u = df64_ph_f32_q62(x.hi) + df64_ph_f32_q62(x.lo);
    uint64_t half_quad = ((uint64_t)1u) << 61;
    uint64_t mask_quad = (((uint64_t)1u) << 62) - (uint64_t)1u;
    uint64_t u_rnd = u + half_quad;
    df64_pio2_red out;
    out.quad = (int)((u_rnd >> 62) & (uint64_t)3u);
    int64_t frac_u = (int64_t)(u_rnd & mask_quad) - (int64_t)half_quad;
    bool neg = frac_u < 0;
    uint64_t mag = neg ? ((uint64_t)(-(frac_u + 1)) + (uint64_t)1u) : (uint64_t)frac_u;
    uint32_t top18 = (uint32_t)(mag >> 44);
    uint32_t mid22 = (uint32_t)((mag >> 22) & 0x3FFFFFu);
    uint32_t bot22 = (uint32_t)(mag & 0x3FFFFFu);
    float f_top = (float)top18 * lam_u32_to_f32(0x36800000u); // * 2^-18
    float f_mid = (float)mid22 * lam_u32_to_f32(0x2b800000u); // * 2^-40
    float f_bot = (float)bot22 * lam_u32_to_f32(0x20800000u); // * 2^-62
    df64 f = df64_add(df64_quick_two_sum(f_top, f_mid), df64_make(f_bot, 0.0f));
    if (neg) f = df64_neg(f);
    out.r = df64_add_f32(df64_mul(f, df64_make(pio2_0, pio2_1)), f.hi * pio2_2);
    return out;
}

// df64_trig_in_domain enforces the documented [-2^33, 2^33] (+/- 8,589,934,592 rad) domain for sin/cos,
// within which 49-bit df64 retains at least 16 fractional radian bits (< 7.6e-6 rad load quantization).
LAM_INLINE bool df64_trig_in_domain(df64 x) {
    if (!lam_isfinite32(x.hi)) return false;
    if (x.hi > -8589934592.0f && x.hi < 8589934592.0f) return true;
    if (x.hi == 8589934592.0f) return x.lo <= 0.0f;
    if (x.hi == -8589934592.0f) return x.lo >= 0.0f;
    return false;
}

LAM_INLINE df64_pair df64_sincos_eval(df64 x) {
    df64_pair res;
    if (!df64_trig_in_domain(x)) {
        res.s = df64_make(0.0f, 0.0f);
        res.c = df64_make(0.0f, 0.0f);
        return res;
    }
    // 122-bit 5-limb expansion of pi/2 and 48-bit 2-limb expansion of 2/pi (plus 288-bit Payne-Hanek for |x| > 2^20):
    const float INV_PIO2_HI = lam_u32_to_f32(0x3f22f983u); //  6.366197467e-01f
    const float INV_PIO2_LO = lam_u32_to_f32(0x32dc9c88u); //  2.568255297e-08f
    const float PIO2_0      = lam_u32_to_f32(0x3fc90fdbu); //  1.570796371e+00f
    const float PIO2_1      = lam_u32_to_f32(0xb33bbd2eu); // -4.371138829e-08f
    const float PIO2_2      = lam_u32_to_f32(0xa6f72cedu); // -1.715124510e-15f
    const float PIO2_3      = lam_u32_to_f32(0x194c5170u); //  1.056299898e-23f
    const float PIO2_4      = lam_u32_to_f32(0x0bdc1cd1u); //  8.478427566e-32f

    df64 r;
    int quad = 0;
    if (x.hi > 1048576.0f || x.hi < -1048576.0f) {
        df64_pio2_red ph = df64_payne_hanek_pio2(x, PIO2_0, PIO2_1, PIO2_2);
        r = ph.r;
        quad = ph.quad;
    } else {
        df64_tf3 t;
        t.h = x.hi;
        t.m = x.lo;
        t.l = 0.0f;
        for (int peel = 0; peel < 4 && (t.h > 1024.0f || t.h < -1024.0f); peel++) {
            float k_peel = lam_rint32(t.h * INV_PIO2_HI);
            quad = (quad + lam_f32_int_mod4(k_peel)) & 3;
            t = df64_tf3_sub_pio2(t, k_peel, PIO2_0, PIO2_1, PIO2_2, PIO2_3, PIO2_4);
        }
        float kf = lam_rint32((t.h * INV_PIO2_HI) + ((t.h * INV_PIO2_LO) + (t.m * INV_PIO2_HI)));
        quad = (quad + lam_f32_int_mod4(kf)) & 3;
        t = df64_tf3_sub_pio2(t, kf, PIO2_0, PIO2_1, PIO2_2, PIO2_3, PIO2_4);
        r = df64_two_sum(t.h, t.m + t.l);
    }

    df64 r2 = df64_mul(r, r);
    float r2f = r2.hi;

    // Sin(r) = r * (1 - r^2/3! + r^4/5! - ... - r^14/15!) on |r| <= pi/4:
    // Tail (k = 15, 13, 11, 9) in f32 FMA; head (k = 7, 5, 3, 1) in full df64:
    float st = -7.647163610e-13f;                     // -1/15!
    st = lam_fma32(st, r2f,  1.605904437e-10f);       // +1/13!
    st = lam_fma32(st, r2f, -2.505210794e-08f);       // -1/11!
    st = lam_fma32(st, r2f,  2.755731884e-06f);       // +1/9!
    df64 sp = df64_mul(df64_make(st, 0.0f), r2);
    sp = df64_add(sp, df64_make(-1.984127011e-04f,  2.725596875e-12f)); // -1/7!
    sp = df64_mul(sp, r2);
    sp = df64_add(sp, df64_make( 8.333333768e-03f, -4.346172033e-10f)); // +1/5!
    sp = df64_mul(sp, r2);
    sp = df64_add(sp, df64_make(-1.666666716e-01f,  4.967053879e-09f)); // -1/3!
    sp = df64_mul(sp, r2);
    df64 sr = df64_add(r, df64_mul(r, sp));

    // Cos(r) = 1 - r^2/2! + r^4/4! - ... + r^16/16! on |r| <= pi/4:
    float ct =  4.779477256e-14f;                     // +1/16!
    ct = lam_fma32(ct, r2f, -1.147074536e-11f);       // -1/14!
    ct = lam_fma32(ct, r2f,  2.087675588e-09f);       // +1/12!
    ct = lam_fma32(ct, r2f, -2.755731998e-07f);       // -1/10!
    df64 cp = df64_mul(df64_make(ct, 0.0f), r2);
    cp = df64_add(cp, df64_make( 2.480158764e-05f, -3.406996094e-13f)); // +1/8!
    cp = df64_mul(cp, r2);
    cp = df64_add(cp, df64_make(-1.388888923e-03f,  3.363109444e-11f)); // -1/6!
    cp = df64_mul(cp, r2);
    cp = df64_add(cp, df64_make( 4.166666791e-02f, -1.241763470e-09f)); // +1/4!
    cp = df64_mul(cp, r2);
    cp = df64_add(cp, df64_make(-0.5f, 0.0f));                          // -1/2!
    cp = df64_mul(cp, r2);
    df64 cr = df64_add_f32(cp, 1.0f);

    if (quad == 0) {
        res.s = sr;
        res.c = cr;
    } else if (quad == 1) {
        res.s = cr;
        res.c = df64_neg(sr);
    } else if (quad == 2) {
        res.s = df64_neg(sr);
        res.c = df64_neg(cr);
    } else {
        res.s = df64_neg(cr);
        res.c = sr;
    }
    return res;
}

LAM_INLINE df64 df64_sin(df64 x) {
    return df64_sincos_eval(x).s;
}

LAM_INLINE df64 df64_cos(df64 x) {
    return df64_sincos_eval(x).c;
}

LAM_INLINE df64 df64_scale_pow2(df64 a, int k) {
    if (a.hi == 0.0f && a.lo == 0.0f) return a;
    int rem = k;
    df64 cur = a;
    while (rem > 0) {
        int step = rem > 64 ? 64 : rem;
        float s = lam_u32_to_f32((uint32_t)(step + 127) << 23);
        cur = df64_make(cur.hi * s, cur.lo * s);
        rem -= step;
    }
    while (rem < 0) {
        int step = rem < -64 ? -64 : rem;
        float s = lam_u32_to_f32((uint32_t)(step + 127) << 23);
        cur = df64_make(cur.hi * s, cur.lo * s);
        rem -= step;
    }
    return cur;
}

LAM_INLINE df64 df64_exp(df64 x) {
    if (x.hi != x.hi) return x;
    if (x.hi > 88.722839f) {
        return df64_make(lam_u32_to_f32(0x7F800000u), 0.0f);
    }
    if (x.hi < -104.0f) {
        return df64_make(0.0f, 0.0f);
    }
    const float INV_LN2_HI = lam_u32_to_f32(0x3fb8aa3bu); //  1.442695022e+00f
    const float INV_LN2_LO = lam_u32_to_f32(0x32a57060u); //  1.925963034e-08f
    const float LN2_0      = lam_u32_to_f32(0x3f317218u); //  6.931471825e-01f
    const float LN2_1      = lam_u32_to_f32(0xb102e308u); // -1.904654212e-09f
    const float LN2_2      = lam_u32_to_f32(0xa4ca86c4u); // -8.783183739e-17f

    df64 q = df64_mul(x, df64_make(INV_LN2_HI, INV_LN2_LO));
    float kf = lam_rint32(q.hi + q.lo);
    int k = (int)kf;

    df64 r = df64_sub(x, df64_two_prod(kf, LN2_0));
    r = df64_sub(r, df64_two_prod(kf, LN2_1));
    r = df64_add_f32(r, -kf * LN2_2);

    // Degree-12 Horner for exp(r) on |r| <= ln(2)/2 (~0.34657):
    float rf = r.hi;
    float et = 2.087675588e-09f;                      // 1/12!
    et = lam_fma32(et, rf, 2.505210794e-08f);         // 1/11!
    et = lam_fma32(et, rf, 2.755731998e-07f);         // 1/10!
    et = lam_fma32(et, rf, 2.755731884e-06f);         // 1/9!
    et = lam_fma32(et, rf, 2.480158764e-05f);         // 1/8!
    et = lam_fma32(et, rf, 1.984127011e-04f);         // 1/7!

    df64 ep = df64_mul(df64_make(et, 0.0f), r);
    ep = df64_add(ep, df64_make(1.388888923e-03f, -3.363109444e-11f)); // 1/6!
    ep = df64_mul(ep, r);
    ep = df64_add(ep, df64_make(8.333333768e-03f, -4.346172033e-10f)); // 1/5!
    ep = df64_mul(ep, r);
    ep = df64_add(ep, df64_make(4.166666791e-02f, -1.241763470e-09f)); // 1/4!
    ep = df64_mul(ep, r);
    ep = df64_add(ep, df64_make(1.666666716e-01f, -4.967053879e-09f)); // 1/3!
    ep = df64_mul(ep, r);
    ep = df64_add(ep, df64_make(0.5f, 0.0f));                          // 1/2!
    ep = df64_mul(ep, r);
    ep = df64_add(ep, df64_make(1.0f, 0.0f));
    ep = df64_mul(ep, r);
    ep = df64_add_f32(ep, 1.0f);

    return df64_scale_pow2(ep, k);
}

LAM_INLINE bool df64_eq(df64 a, df64 b) { return (a.hi == b.hi) && (a.lo == b.lo); }
LAM_INLINE bool df64_ne(df64 a, df64 b) { return (a.hi != b.hi) || (a.lo != b.lo); }
LAM_INLINE bool df64_lt(df64 a, df64 b) { return (a.hi < b.hi) || ((a.hi == b.hi) && (a.lo < b.lo)); }
LAM_INLINE bool df64_gt(df64 a, df64 b) { return (a.hi > b.hi) || ((a.hi == b.hi) && (a.lo > b.lo)); }
LAM_INLINE bool df64_le(df64 a, df64 b) { return (a.hi < b.hi) || ((a.hi == b.hi) && (a.lo <= b.lo)); }
LAM_INLINE bool df64_ge(df64 a, df64 b) { return (a.hi > b.hi) || ((a.hi == b.hi) && (a.lo >= b.lo)); }

// IEEE-754 binary64 (uint64_t) -> df64 (float hi, float lo) using pure integer bit-ops.
LAM_INLINE df64 df64_unpack_ieee64(uint64_t bits) {
    uint32_t s = (uint32_t)(bits >> 63);
    int e64 = (int)((bits >> 52) & 0x7FFu);
    uint64_t m64 = bits & ((uint64_t)0x000FFFFFFFFFFFFFu);

    if (e64 == 0 && m64 == 0) {
        float z = lam_u32_to_f32(s << 31);
        return df64_make(z, z);
    }
    if (e64 == 0x7FF) {
        uint32_t payload = (m64 == 0) ? 0x7F800000u : 0x7FC00000u;
        return df64_make(lam_u32_to_f32((s << 31) | payload), 0.0f);
    }
    int e32 = e64 - 896; // (e64 - 1023) + 127
    if (e32 >= 255) {
        return df64_make(lam_u32_to_f32((s << 31) | 0x7F800000u), 0.0f);
    }
    if (e32 <= 0) {
        if (e32 < -23 || e64 == 0) {
            float z = lam_u32_to_f32(s << 31);
            return df64_make(z, z);
        }
        uint64_t sig = (((uint64_t)1u) << 52) | m64;
        int sh = 30 - e32;
        uint64_t f32_m = sig >> sh;
        uint64_t rem = sig & ((((uint64_t)1u) << sh) - 1u);
        uint64_t half_bit = ((uint64_t)1u) << (sh - 1);
        if (rem > half_bit || (rem == half_bit && (f32_m & 1u) != 0u)) {
            f32_m += 1u;
        }
        return df64_make(lam_u32_to_f32((s << 31) | (uint32_t)f32_m), 0.0f);
    }

    uint64_t sig = (((uint64_t)1u) << 52) | m64;
    uint64_t top24 = sig >> 29;
    uint64_t low29 = sig & ((((uint64_t)1u) << 29) - 1u);
    uint64_t half29 = ((uint64_t)1u) << 28;
    int64_t rem;
    uint64_t hi_sig = top24;
    if (low29 > half29 || (low29 == half29 && (top24 & 1u) != 0u)) {
        hi_sig = top24 + 1u;
        rem = (int64_t)low29 - (int64_t)(((uint64_t)1u) << 29);
    } else {
        rem = (int64_t)low29;
    }

    int e32_hi = e32;
    if (hi_sig == (((uint64_t)1u) << 24)) {
        hi_sig >>= 1;
        e32_hi += 1;
        if (e32_hi >= 255) {
            return df64_make(lam_u32_to_f32((s << 31) | 0x7F800000u), 0.0f);
        }
    }
    float hi = lam_u32_to_f32((s << 31) | ((uint32_t)e32_hi << 23) | ((uint32_t)hi_sig & 0x7FFFFFu));
    if (rem == 0) {
        return df64_make(hi, 0.0f);
    }

    uint32_t lo_sign = (rem < 0) ? (s ^ 1u) : s;
    uint32_t urem = (rem < 0) ? (uint32_t)(-rem) : (uint32_t)rem;
    int msb = 31 - lam_clz32(urem);
    int e32_lo = (e32 - 52) + msb;
    if (e32_lo <= 0) {
        if (e32_lo < -23) {
            return df64_make(hi, 0.0f);
        }
        int sh = (msb - 22) - e32_lo;
        uint32_t sub_m = 0u;
        if (sh <= 0) {
            sub_m = urem << (-sh);
        } else if (sh < 32) {
            sub_m = urem >> sh;
            uint32_t rb = urem & ((1u << sh) - 1u);
            uint32_t rh = 1u << (sh - 1);
            if (rb > rh || (rb == rh && (sub_m & 1u) != 0u)) sub_m += 1u;
        }
        return df64_make(hi, lam_u32_to_f32((lo_sign << 31) | sub_m));
    }

    uint32_t lo_sig;
    if (msb <= 23) {
        lo_sig = urem << (23 - msb);
    } else {
        int sh = msb - 23;
        lo_sig = urem >> sh;
        uint32_t rb = urem & ((1u << sh) - 1u);
        uint32_t rh = 1u << (sh - 1);
        if (rb > rh || (rb == rh && (lo_sig & 1u) != 0u)) {
            lo_sig += 1u;
            if (lo_sig == (1u << 24)) {
                lo_sig >>= 1;
                e32_lo += 1;
            }
        }
    }
    float lo = lam_u32_to_f32((lo_sign << 31) | ((uint32_t)e32_lo << 23) | (lo_sig & 0x7FFFFFu));
    return df64_make(hi, lo);
}

// df64 (float hi, float lo) -> IEEE-754 binary64 (uint64_t) using exact round-to-nearest-even integer bit-ops.
LAM_INLINE uint64_t df64_pack_ieee64(df64 x) {
    // Only re-normalize via FP32 df64_two_sum when BOTH x.hi and x.lo have normal non-zero IEEE binary32
    // exponents (1 <= exp < 255): Apple Metal GPUs run FP32 arithmetic with Denormals-Are-Zero (FTZ/DAZ), which
    // would flush a subnormal x.lo limb (e.g. |x| ~ 1e-31 .. 1e-36) to 0.0f if passed through x.hi + x.lo.
    uint32_t hb0 = lam_f32_to_u32(x.hi);
    uint32_t lb0 = lam_f32_to_u32(x.lo);
    uint32_t he0 = (hb0 >> 23) & 0xFFu;
    uint32_t le0 = (lb0 >> 23) & 0xFFu;
    if (he0 >= 1u && he0 < 0xFFu && le0 >= 1u && le0 < 0xFFu) {
        x = df64_two_sum(x.hi, x.lo);
    }
    uint32_t hb = lam_f32_to_u32(x.hi);
    uint32_t hs = hb >> 31;
    int he = (int)((hb >> 23) & 0xFFu);
    uint32_t hm = hb & 0x7FFFFFu;

    if (he == 0xFF) {
        if (hm == 0u) return ((uint64_t)hs << 63) | (((uint64_t)0x7FFu) << 52);
        return ((uint64_t)hs << 63) | (((uint64_t)0x7FF8u) << 48);
    }
    if ((hb & 0x7FFFFFFFu) == 0u) {
        return ((uint64_t)hs) << 63;
    }

    int E_hi;
    uint64_t sig_hi;
    if (he >= 1) {
        E_hi = he - 127;
        sig_hi = ((uint64_t)((1u << 23) | hm)) << 29;
    } else {
        int sh = lam_clz32(hm) - 8;
        E_hi = -126 - sh;
        sig_hi = ((uint64_t)(hm << sh)) << 29;
    }

    uint32_t lb = lam_f32_to_u32(x.lo);
    if ((lb & 0x7FFFFFFFu) == 0u || ((lb & 0x7F800000u) == 0x7F800000u)) {
        uint64_t e64 = (uint64_t)(E_hi + 1023);
        return ((uint64_t)hs << 63) | (e64 << 52) | (sig_hi & ((uint64_t)0x000FFFFFFFFFFFFFu));
    }

    uint32_t ls = lb >> 31;
    int le = (int)((lb >> 23) & 0xFFu);
    uint32_t lm = lb & 0x7FFFFFu;
    int E_lo;
    uint64_t sig_lo24;
    if (le >= 1) {
        E_lo = le - 127;
        sig_lo24 = (uint64_t)((1u << 23) | lm);
    } else {
        int sh = lam_clz32(lm) - 8;
        E_lo = -126 - sh;
        sig_lo24 = (uint64_t)(lm << sh);
    }

    int diff = E_hi - E_lo;
    uint64_t acc_hi = sig_hi << 3;
    uint64_t aligned_lo;
    if (diff <= 32) {
        aligned_lo = sig_lo24 << (32 - diff);
    } else if (diff <= 60) {
        int rsh = diff - 32;
        uint64_t sticky = (sig_lo24 & ((((uint64_t)1u) << rsh) - 1u)) != 0u ? 1u : 0u;
        aligned_lo = (sig_lo24 >> rsh) | sticky;
    } else {
        aligned_lo = 1u;
    }

    uint64_t acc;
    if (hs == ls) {
        acc = acc_hi + aligned_lo;
        if (acc >= (((uint64_t)1u) << 56)) {
            uint64_t st = acc & 1u;
            acc = (acc >> 1) | st;
            E_hi += 1;
        }
    } else {
        acc = acc_hi - aligned_lo;
        if (acc < (((uint64_t)1u) << 55)) {
            acc <<= 1;
            E_hi -= 1;
        }
    }

    uint64_t grs = acc & 7u;
    uint64_t sig64 = acc >> 3;
    if (grs > 4u || (grs == 4u && (sig64 & 1u) != 0u)) {
        sig64 += 1u;
        if (sig64 == (((uint64_t)1u) << 53)) {
            sig64 >>= 1;
            E_hi += 1;
        }
    }
    uint64_t e64 = (uint64_t)(E_hi + 1023);
    return ((uint64_t)hs << 63) | (e64 << 52) | (sig64 & ((uint64_t)0x000FFFFFFFFFFFFFu));
}
`

const df64SharedCoreCAndMetal = `
#define LAM_INLINE static inline
` + df64SharedCoreBody + `
#undef LAM_INLINE
`

const df64SharedCoreMetalWrapper = `
#define LAM_INLINE inline
` + df64SharedCoreBody + `
#undef LAM_INLINE
`
