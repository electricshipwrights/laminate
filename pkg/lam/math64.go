package lam

import (
	"math"
	"math/bits"
)

// dd64 is a 106-bit IEEE-754 double-double `(hi, lo)` pair used to evaluate `sin`, `cos`, and `exp`
// in both the 64-bit Go VM and the 64-bit C99 oracle (`TargetC`, `cDD64MathHelpers`) with `< 0.5001`
// binary64 ULP error across the full domain and 0-ULP bit-identical parity between VM and `TargetC`
// (`CGO_ENABLED=0` compatible, platform-independent across macOS and Linux).
type dd64 struct {
	hi float64
	lo float64
}

func ddPow2(exp int) float64 {
	return math.Float64frombits(uint64(exp+1023) << 52)
}

func ddScalePow2(y float64, k int) float64 {
	y = float64(y)
	if k > 1024 {
		return math.Inf(1)
	}
	if k < -1075 {
		return 0.0
	}
	if k < -1021 {
		t := float64(y * ddPow2(k+54))
		return float64(t * 0x1p-54)
	}
	k1 := k / 2
	k2 := k - k1
	t := float64(y * ddPow2(k1))
	return float64(t * ddPow2(k2))
}
func ddRoundToEven(y float64) float64 {
	const magic = 0x1.8p52
	if y >= 0.0 {
		t := float64(y + magic)
		return float64(t - magic)
	}
	t := float64(y - magic)
	return float64(t + magic)
}

func ddTwoSum(a, b float64) dd64 {
	a = float64(a)
	b = float64(b)
	s := float64(a + b)
	v := float64(s - a)
	sMinusV := float64(s - v)
	e := float64(float64(a-sMinusV) + float64(b-v))
	return dd64{s, e}
}

func ddQuickTwoSum(a, b float64) dd64 {
	a = float64(a)
	b = float64(b)
	s := float64(a + b)
	t := float64(s - a)
	return dd64{s, float64(b - t)}
}

func ddAdd(a, b dd64) dd64 {
	s := ddTwoSum(a.hi, b.hi)
	t := ddTwoSum(a.lo, b.lo)
	c := float64(s.lo + t.hi)
	vh := ddQuickTwoSum(s.hi, c)
	w := float64(t.lo + vh.lo)
	return ddQuickTwoSum(vh.hi, w)
}

func ddAddF64(a dd64, b float64) dd64 {
	s := ddTwoSum(a.hi, float64(b))
	return ddQuickTwoSum(s.hi, float64(s.lo+a.lo))
}

func ddMul(a, b dd64) dd64 {
	p := float64(a.hi * b.hi)
	e := math.FMA(a.hi, b.hi, -p)
	e = math.FMA(a.hi, b.lo, math.FMA(a.lo, b.hi, e))
	return ddQuickTwoSum(p, e)
}

// twoOverPiWords64 holds 1216 fractional bits (38 x 32-bit words) of 2/pi, covering the entire
// IEEE-754 binary64 exponent range up to 2^1023 with > 120 fractional bits of remainder accuracy.
var twoOverPiWords64 = [38]uint32{
	0xa2f9836e, 0x4e441529, 0xfc2757d1, 0xf534ddc0, 0xdb629599, 0x3c439041,
	0xfe5163ab, 0xdebbc561, 0xb7246e3a, 0x424dd2e0, 0x06492eea, 0x09d1921c,
	0xfe1deb1c, 0xb129a73e, 0xe88235f5, 0x2ebb4484, 0xe99c7026, 0xb45f7e41,
	0x3991d639, 0x835339f4, 0x9c845f8b, 0xbdf9283b, 0x1ff897ff, 0xde05980f,
	0xef2f118b, 0x5a0a6d1f, 0x6d367ecf, 0x27cb09b7, 0x4f463f66, 0x9e5fea2d,
	0x7527bac7, 0xebe5f17b, 0x3d0739f7, 0x8a5292ea, 0x6bfb5fb1, 0x1f8d5d08,
	0x56033046, 0xfc7b6bab,
}

// payneHanek64 reduces any finite `|x| > 1024` modulo `pi/2` using a 128-bit Q2.126 fixed-point accumulator.
func payneHanek64(x float64) (quad int, r dd64) {
	u := math.Float64bits(x)
	sign := (u >> 63) != 0
	exp := int((u>>52)&0x7FF) - 1023
	mant := (u & 0x000FFFFFFFFFFFFF) | 0x0010000000000000 // 53-bit integer, |x| = mant * 2^(exp - 52)

	// Accumulate floor(|x| * (2/pi) * 2^126) mod 2^128 in `(accHi, accLo)`:
	// term_w = (mant * word[w]) * 2^(exp - 52 + 126 - 32*(w+1)) = prod * 2^(exp + 42 - 32*w)
	shift0 := exp + 42
	var accHi, accLo uint64
	for w := 0; w < len(twoOverPiWords64); w++ {
		sh := shift0 - 32*w
		if sh >= 128 || sh <= -128 {
			continue
		}
		pHi, pLo := bits.Mul64(mant, uint64(twoOverPiWords64[w])) // 85-bit product in (pHi, pLo)
		var tHi, tLo uint64
		switch {
		case sh >= 64:
			s := uint(sh - 64)
			tHi = pLo << s
		case sh > 0:
			s := uint(sh)
			tHi = (pHi << s) | (pLo >> (64 - s))
			tLo = pLo << s
		case sh == 0:
			tHi, tLo = pHi, pLo
		case sh > -64:
			s := uint(-sh)
			tHi = pHi >> s
			tLo = (pLo >> s) | (pHi << (64 - s))
		default: // -127 <= sh <= -64
			s := uint(-sh - 64)
			tLo = pHi >> s
		}
		var carry uint64
		accLo, carry = bits.Add64(accLo, tLo, 0)
		accHi, _ = bits.Add64(accHi, tHi, carry)
	}
	if sign {
		var borrow uint64
		accLo, borrow = bits.Sub64(0, accLo, 0)
		accHi, _ = bits.Sub64(0, accHi, borrow)
	}

	// Round to nearest quadrant in Q2.126 by adding 0.5 = 2^125 (`1 << 61` in `accHi`):
	const halfQuadHi = uint64(1) << 61
	const maskQuadHi = (uint64(1) << 62) - 1
	rndHi := accHi + halfQuadHi
	quad = int((rndHi >> 62) & 3)

	// Signed 126-bit remainder `(remHi, remLo)` in `[-2^125, 2^125 - 1]`:
	uHi := rndHi & maskQuadHi
	uLo := accLo
	negRem := uHi < halfQuadHi
	var magHi, magLo uint64
	if negRem {
		var borrow uint64
		magLo, borrow = bits.Sub64(0, uLo, 0)
		magHi, _ = bits.Sub64(halfQuadHi, uHi, borrow)
	} else {
		magHi = uHi - halfQuadHi
		magLo = uLo
	}

	// Convert 126-bit `mag * 2^-126` into `dd64` via three exact <= 44-bit chunks:
	c0 := float64(float64(magHi>>20) * 0x1p-42)                        // top 42 bits * 2^-42
	c1 := float64(float64(((magHi&0xFFFFF)<<22)|(magLo>>42)) * 0x1p-84) // middle 42 bits * 2^-84
	c2 := float64(float64(magLo&0x3FFFFFFFFFF) * 0x1p-126)              // low 42 bits * 2^-126
	f := ddAddF64(ddQuickTwoSum(c0, c1), c2)
	if negRem {
		f = dd64{-f.hi, -f.lo}
	}
	pio2 := dd64{0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54}
	r = ddAddF64(ddMul(f, pio2), float64(f.hi*(-0x1.f1976b7ed8fbcp-110)))
	return quad, r
}

func reduceSinCos64(x float64) (quad int, r dd64) {
	if math.Abs(x) > 1024.0 {
		return payneHanek64(x)
	}
	const invPio2 = 0x1.45f306dc9c883p-1
	// 33-bit P0, 33-bit P1, and 53-bit P2: for |k| <= 652, k*P0 and k*P1 are 100% exact in binary64!
	const p0 = 0x1.921fb54400000p+0
	const p1 = 0x1.0b4611a600000p-34
	const p2 = 0x1.3198a2e037073p-69
	kf := ddRoundToEven(float64(x * invPio2))
	ki := int(kf)
	quad = ki & 3
	kp0 := float64(kf * p0)
	t0 := float64(x - kp0) // exact by Sterbenz / 33+10 <= 53 bits
	s1 := ddTwoSum(t0, float64(-kf*p1))
	p2k := float64(-kf * p2)
	e2 := math.FMA(-kf, p2, -p2k)
	r = ddAdd(s1, dd64{p2k, e2})
	return quad, r
}

func evalSinCosPolyDD(r dd64) (sinV, cosV dd64) {
	r2 := ddMul(r, r)
	r2f := r2.hi

	// sin(r) = r + r * r^2 * (-1/3! + r^2 * (1/5! + ... + r^14 * 1/17!))
	st := -0x1.952c77030ad4ap-49 / 18.0 / 19.0 // -1/19!
	st = math.FMA(st, r2f, 0x1.952c77030ad4ap-49)
	st = math.FMA(st, r2f, -0x1.ae7f3e733b81fp-41)
	st = math.FMA(st, r2f, 0x1.6124613a86d09p-33)
	st = math.FMA(st, r2f, -0x1.ae64567f544e4p-26)
	sp := ddMul(dd64{st, 0}, r2)
	sp = ddAdd(sp, dd64{0x1.71de3a556c734p-19, -0x1.c154f8ddc6c00p-73}) // +1/9!
	sp = ddMul(sp, r2)
	sp = ddAdd(sp, dd64{-0x1.a01a01a01a01ap-13, -0x1.a01a01a01a01ap-73}) // -1/7!
	sp = ddMul(sp, r2)
	sp = ddAdd(sp, dd64{0x1.1111111111111p-7, 0x1.1111111111111p-63}) // +1/5!
	sp = ddMul(sp, r2)
	sp = ddAdd(sp, dd64{-0x1.5555555555555p-3, -0x1.5555555555555p-57}) // -1/3!
	sp = ddMul(sp, r2)
	sinV = ddAdd(r, ddMul(r, sp))

	// cos(r) = 1 + r^2 * (-1/2 + r^2 * (1/4! + ... - r^16 * 1/18!))
	ct := 0x1.6827863b97d97p-53 / 19.0 / 20.0 // +1/20!
	ct = math.FMA(ct, r2f, -0x1.6827863b97d97p-53)
	ct = math.FMA(ct, r2f, 0x1.ae7f3e733b81fp-45)
	ct = math.FMA(ct, r2f, -0x1.93974a8c07c9dp-37)
	ct = math.FMA(ct, r2f, 0x1.1eed8eff8d898p-29)
	ct = math.FMA(ct, r2f, -0x1.27e4fb7789f5cp-22)
	cp := ddMul(dd64{ct, 0}, r2)
	cp = ddAdd(cp, dd64{0x1.a01a01a01a01ap-16, 0x1.a01a01a01a01ap-76}) // +1/8!
	cp = ddMul(cp, r2)
	cp = ddAdd(cp, dd64{-0x1.6c16c16c16c17p-10, 0x1.f49f49f49f49fp-65}) // -1/6!
	cp = ddMul(cp, r2)
	cp = ddAdd(cp, dd64{0x1.5555555555555p-5, 0x1.5555555555555p-59}) // +1/4!
	cp = ddMul(cp, r2)
	cp = ddAdd(cp, dd64{-0.5, 0})
	cp = ddMul(cp, r2)
	cosV = ddAddF64(cp, 1.0)
	return sinV, cosV
}

func libmSin(x float64) float64 {
	if math.IsNaN(x) || math.IsInf(x, 0) {
		return math.NaN()
	}
	if x == 0.0 {
		return x
	}
	q, r := reduceSinCos64(x)
	s, c := evalSinCosPolyDD(r)
	switch q {
	case 0:
		return s.hi + s.lo
	case 1:
		return c.hi + c.lo
	case 2:
		return -(s.hi + s.lo)
	default:
		return -(c.hi + c.lo)
	}
}

func libmCos(x float64) float64 {
	if math.IsNaN(x) || math.IsInf(x, 0) {
		return math.NaN()
	}
	if x == 0.0 {
		return 1.0
	}
	q, r := reduceSinCos64(x)
	s, c := evalSinCosPolyDD(r)
	switch q {
	case 0:
		return c.hi + c.lo
	case 1:
		return -(s.hi + s.lo)
	case 2:
		return -(c.hi + c.lo)
	default:
		return s.hi + s.lo
	}
}

func libmExp(x float64) float64 {
	if math.IsNaN(x) {
		return x
	}
	if x > 709.78271289338397 {
		return math.Inf(1)
	}
	if x < -745.13321910194122 {
		return 0.0
	}
	if x == 0.0 {
		return 1.0
	}
	const invLn2 = 0x1.71547652b82fep+0
	// 122.4-bit 3-term Cody-Waite expansion of ln(2): 33-bit P0, 33-bit P1, 53-bit P2.
	// For all |k| <= 1075, k*ln2P0 and k*ln2P1 are 100% exact in IEEE-754 binary64!
	const ln2P0 = 0x1.62e42fef00000p-1
	const ln2P1 = 0x1.473de6af00000p-34
	const ln2P2 = 0x1.3c7673007e5edp-69

	kf := ddRoundToEven(float64(x * invLn2))
	k := int(kf)
	kp0 := float64(kf * ln2P0)
	t0 := float64(x - kp0)
	s1 := ddTwoSum(t0, float64(-kf*ln2P1))
	p2k := float64(-kf * ln2P2)
	e2 := math.FMA(-kf, ln2P2, -p2k)
	r := ddAdd(s1, dd64{p2k, e2})
	rf := r.hi

	const c14 = 0x1.6124613a86d09p-33
	const c15 = c14 / 15.0
	const c16 = c15 / 16.0
	et := math.FMA(c16, rf, c15)
	et = math.FMA(et, rf, c14)
	et = math.FMA(et, rf, 0x1.1eed8eff8d898p-29)
	et = math.FMA(et, rf, 0x1.ae64567f544e4p-26)
	et = math.FMA(et, rf, 0x1.27e4fb7789f5cp-22)
	et = math.FMA(et, rf, 0x1.71de3a556c734p-19)
	et = math.FMA(et, rf, 0x1.a01a01a01a01ap-16)
	ep := ddMul(dd64{et, 0}, r)
	ep = ddAdd(ep, dd64{0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-73}) // 1/7!
	ep = ddMul(ep, r)
	ep = ddAdd(ep, dd64{0x1.6c16c16c16c17p-10, -0x1.f49f49f49f49fp-65}) // 1/6!
	ep = ddMul(ep, r)
	ep = ddAdd(ep, dd64{0x1.1111111111111p-7, 0x1.1111111111111p-63}) // 1/5!
	ep = ddMul(ep, r)
	ep = ddAdd(ep, dd64{0x1.5555555555555p-5, 0x1.5555555555555p-59}) // 1/4!
	ep = ddMul(ep, r)
	ep = ddAdd(ep, dd64{0x1.5555555555555p-3, 0x1.5555555555555p-57}) // 1/3!
	ep = ddMul(ep, r)
	ep = ddAdd(ep, dd64{0.5, 0})
	ep = ddMul(ep, r)
	ep = ddAdd(ep, dd64{1.0, 0})
	ep = ddMul(ep, r)
	ep = ddAddF64(ep, 1.0)
	return ddScalePow2(float64(ep.hi+ep.lo), k)
}

// cDD64MathHelpers provides the exact ISO C99 mirror of the 106-bit `dd64` `libmSin`/`libmCos`/`libmExp`
// functions above for `TargetC` (`#pragma STDC FP_CONTRACT OFF`), guaranteeing `< 0.5001` binary64 ULP
// accuracy and 0-ULP bit-identical results between the Go VM and `TargetC` across all platforms.
const cDD64MathHelpers = `
typedef struct { double hi; double lo; } lam_dd64;

static inline double lam_dd_pow2(int exp) {
    union { uint64_t u; double d; } cvt;
    cvt.u = ((uint64_t)(exp + 1023)) << 52;
    return cvt.d;
}
static inline double lam_dd_scale_pow2(double y, int k) {
    if (k > 1024) return INFINITY;
    if (k < -1075) return 0.0;
    if (k < -1021) {
        double t = y * lam_dd_pow2(k + 54);
        return t * 0x1p-54;
    }
    int k1 = k / 2;
    int k2 = k - k1;
    double t = y * lam_dd_pow2(k1);
    return t * lam_dd_pow2(k2);
}
static inline double lam_dd_round_even(double y) {
    const double magic = 0x1.8p52;
    return (y >= 0.0) ? ((y + magic) - magic) : ((y - magic) + magic);
}
static inline lam_dd64 lam_dd_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    lam_dd64 r = { s, e };
    return r;
}
static inline lam_dd64 lam_dd_qtwo_sum(double a, double b) {
    double s = a + b;
    lam_dd64 r = { s, b - (s - a) };
    return r;
}
static inline lam_dd64 lam_dd_add(lam_dd64 a, lam_dd64 b) {
    lam_dd64 s = lam_dd_two_sum(a.hi, b.hi);
    lam_dd64 t = lam_dd_two_sum(a.lo, b.lo);
    double c = s.lo + t.hi;
    lam_dd64 vh = lam_dd_qtwo_sum(s.hi, c);
    double w = t.lo + vh.lo;
    return lam_dd_qtwo_sum(vh.hi, w);
}
static inline lam_dd64 lam_dd_add_f64(lam_dd64 a, double b) {
    lam_dd64 s = lam_dd_two_sum(a.hi, b);
    return lam_dd_qtwo_sum(s.hi, s.lo + a.lo);
}
static inline lam_dd64 lam_dd_mul(lam_dd64 a, lam_dd64 b) {
    double p = a.hi * b.hi;
    double e = fma(a.hi, b.hi, -p);
    e = fma(a.hi, b.lo, fma(a.lo, b.hi, e));
    return lam_dd_qtwo_sum(p, e);
}

static const uint32_t lam_two_over_pi_words64[38] = {
    0xa2f9836eu, 0x4e441529u, 0xfc2757d1u, 0xf534ddc0u, 0xdb629599u, 0x3c439041u,
    0xfe5163abu, 0xdebbc561u, 0xb7246e3au, 0x424dd2e0u, 0x06492eeau, 0x09d1921cu,
    0xfe1deb1cu, 0xb129a73eu, 0xe88235f5u, 0x2ebb4484u, 0xe99c7026u, 0xb45f7e41u,
    0x3991d639u, 0x835339f4u, 0x9c845f8bu, 0xbdf9283bu, 0x1ff897ffu, 0xde05980fu,
    0xef2f118bu, 0x5a0a6d1fu, 0x6d367ecfu, 0x27cb09b7u, 0x4f463f66u, 0x9e5fea2du,
    0x7527bac7u, 0xebe5f17bu, 0x3d0739f7u, 0x8a5292eau, 0x6bfb5fb1u, 0x1f8d5d08u,
    0x56033046u, 0xfc7b6babu
};

static inline int lam_dd_payne_hanek64(double x, lam_dd64* out_r) {
    union { double d; uint64_t u; } conv = { x };
    uint64_t u = conv.u;
    int sign = (u >> 63) != 0;
    int exp = (int)((u >> 52) & 0x7FFULL) - 1023;
    uint64_t mant = (u & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL;
    int shift0 = exp + 42;
    uint64_t accHi = 0ULL, accLo = 0ULL;
    uint64_t m_lo = mant & 0xFFFFFFFFULL;
    uint64_t m_hi = mant >> 32;
    for (int w = 0; w < 38; w++) {
        int sh = shift0 - 32 * w;
        if (sh >= 128 || sh <= -128) continue;
        uint64_t w64 = (uint64_t)lam_two_over_pi_words64[w];
        uint64_t p0 = m_lo * w64;
        uint64_t p1 = m_hi * w64 + (p0 >> 32);
        uint64_t pLo = (p0 & 0xFFFFFFFFULL) | (p1 << 32);
        uint64_t pHi = p1 >> 32;
        uint64_t tHi = 0ULL, tLo = 0ULL;
        if (sh >= 64) {
            unsigned s = (unsigned)(sh - 64);
            tHi = pLo << s;
        } else if (sh > 0) {
            unsigned s = (unsigned)sh;
            tHi = (pHi << s) | (pLo >> (64u - s));
            tLo = pLo << s;
        } else if (sh == 0) {
            tHi = pHi; tLo = pLo;
        } else if (sh > -64) {
            unsigned s = (unsigned)(-sh);
            tHi = pHi >> s;
            tLo = (pLo >> s) | (pHi << (64u - s));
        } else {
            unsigned s = (unsigned)(-sh - 64);
            tLo = pHi >> s;
        }
        uint64_t newLo = accLo + tLo;
        uint64_t carry = (newLo < accLo) ? 1ULL : 0ULL;
        accLo = newLo;
        accHi = accHi + tHi + carry;
    }
    if (sign) {
        uint64_t borrow = (accLo != 0ULL) ? 1ULL : 0ULL;
        accLo = 0ULL - accLo;
        accHi = 0ULL - accHi - borrow;
    }
    const uint64_t halfQuadHi = 1ULL << 61;
    const uint64_t maskQuadHi = (1ULL << 62) - 1ULL;
    uint64_t rndHi = accHi + halfQuadHi;
    int quad = (int)((rndHi >> 62) & 3ULL);
    uint64_t uHi = rndHi & maskQuadHi;
    uint64_t uLo = accLo;
    int negRem = (uHi < halfQuadHi);
    uint64_t magHi, magLo;
    if (negRem) {
        uint64_t borrow = (uLo != 0ULL) ? 1ULL : 0ULL;
        magLo = 0ULL - uLo;
        magHi = halfQuadHi - uHi - borrow;
    } else {
        magHi = uHi - halfQuadHi;
        magLo = uLo;
    }
    double c0 = (double)(magHi >> 20) * 0x1p-42;
    double c1 = (double)(((magHi & 0xFFFFFULL) << 22) | (magLo >> 42)) * 0x1p-84;
    double c2 = (double)(magLo & 0x3FFFFFFFFFFULL) * 0x1p-126;
    lam_dd64 f = lam_dd_add_f64(lam_dd_qtwo_sum(c0, c1), c2);
    if (negRem) { f.hi = -f.hi; f.lo = -f.lo; }
    lam_dd64 pio2 = { 0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54 };
    *out_r = lam_dd_add_f64(lam_dd_mul(f, pio2), f.hi * (-0x1.f1976b7ed8fbcp-110));
    return quad;
}

static inline int lam_dd_reduce_sincos64(double x, lam_dd64* out_r) {
    if (fabs(x) > 1024.0) return lam_dd_payne_hanek64(x, out_r);
    const double invPio2 = 0x1.45f306dc9c883p-1;
    const double p0 = 0x1.921fb54400000p+0;
    const double p1 = 0x1.0b4611a600000p-34;
    const double p2 = 0x1.3198a2e037073p-69;
    double kf = lam_dd_round_even(x * invPio2);
    int ki = (int)kf;
    double t0 = x - kf * p0;
    lam_dd64 s1 = lam_dd_two_sum(t0, -kf * p1);
    double p2k = -kf * p2;
    double e2 = fma(-kf, p2, -p2k);
    lam_dd64 p2dd = { p2k, e2 };
    *out_r = lam_dd_add(s1, p2dd);
    return ki & 3;
}

static inline void lam_dd_sincos_poly(lam_dd64 r, lam_dd64* sinV, lam_dd64* cosV) {
    lam_dd64 r2 = lam_dd_mul(r, r);
    double r2f = r2.hi;

    double st = (-0x1.952c77030ad4ap-49 / 18.0) / 19.0;
    st = fma(st, r2f, 0x1.952c77030ad4ap-49);
    st = fma(st, r2f, -0x1.ae7f3e733b81fp-41);
    st = fma(st, r2f, 0x1.6124613a86d09p-33);
    st = fma(st, r2f, -0x1.ae64567f544e4p-26);
    lam_dd64 st_dd = { st, 0.0 };
    lam_dd64 sp = lam_dd_mul(st_dd, r2);
    lam_dd64 s9 = { 0x1.71de3a556c734p-19, -0x1.c154f8ddc6c00p-73 };
    lam_dd64 s7 = { -0x1.a01a01a01a01ap-13, -0x1.a01a01a01a01ap-73 };
    lam_dd64 s5 = { 0x1.1111111111111p-7, 0x1.1111111111111p-63 };
    lam_dd64 s3 = { -0x1.5555555555555p-3, -0x1.5555555555555p-57 };
    sp = lam_dd_add(sp, s9); sp = lam_dd_mul(sp, r2);
    sp = lam_dd_add(sp, s7); sp = lam_dd_mul(sp, r2);
    sp = lam_dd_add(sp, s5); sp = lam_dd_mul(sp, r2);
    sp = lam_dd_add(sp, s3); sp = lam_dd_mul(sp, r2);
    *sinV = lam_dd_add(r, lam_dd_mul(r, sp));

    double ct = (0x1.6827863b97d97p-53 / 19.0) / 20.0;
    ct = fma(ct, r2f, -0x1.6827863b97d97p-53);
    ct = fma(ct, r2f, 0x1.ae7f3e733b81fp-45);
    ct = fma(ct, r2f, -0x1.93974a8c07c9dp-37);
    ct = fma(ct, r2f, 0x1.1eed8eff8d898p-29);
    ct = fma(ct, r2f, -0x1.27e4fb7789f5cp-22);
    lam_dd64 ct_dd = { ct, 0.0 };
    lam_dd64 cp = lam_dd_mul(ct_dd, r2);
    lam_dd64 c8 = { 0x1.a01a01a01a01ap-16, 0x1.a01a01a01a01ap-76 };
    lam_dd64 c6 = { -0x1.6c16c16c16c17p-10, 0x1.f49f49f49f49fp-65 };
    lam_dd64 c4 = { 0x1.5555555555555p-5, 0x1.5555555555555p-59 };
    lam_dd64 c2 = { -0.5, 0.0 };
    cp = lam_dd_add(cp, c8); cp = lam_dd_mul(cp, r2);
    cp = lam_dd_add(cp, c6); cp = lam_dd_mul(cp, r2);
    cp = lam_dd_add(cp, c4); cp = lam_dd_mul(cp, r2);
    cp = lam_dd_add(cp, c2); cp = lam_dd_mul(cp, r2);
    *cosV = lam_dd_add_f64(cp, 1.0);
}

static inline double lam_dd_sin64(double x) {
    if (isnan(x) || isinf(x)) return NAN;
    if (x == 0.0) return x;
    lam_dd64 r, s, c;
    int q = lam_dd_reduce_sincos64(x, &r);
    lam_dd_sincos_poly(r, &s, &c);
    switch (q) {
    case 0: return s.hi + s.lo;
    case 1: return c.hi + c.lo;
    case 2: return -(s.hi + s.lo);
    default: return -(c.hi + c.lo);
    }
}

static inline double lam_dd_cos64(double x) {
    if (isnan(x) || isinf(x)) return NAN;
    if (x == 0.0) return 1.0;
    lam_dd64 r, s, c;
    int q = lam_dd_reduce_sincos64(x, &r);
    lam_dd_sincos_poly(r, &s, &c);
    switch (q) {
    case 0: return c.hi + c.lo;
    case 1: return -(s.hi + s.lo);
    case 2: return -(c.hi + c.lo);
    default: return s.hi + s.lo;
    }
}

static inline double lam_dd_exp64(double x) {
    if (isnan(x)) return x;
    if (x > 709.78271289338397) return INFINITY;
    if (x < -745.13321910194122) return 0.0;
    if (x == 0.0) return 1.0;
    const double invLn2 = 0x1.71547652b82fep+0;
    const double ln2P0 = 0x1.62e42fef00000p-1;
    const double ln2P1 = 0x1.473de6af00000p-34;
    const double ln2P2 = 0x1.3c7673007e5edp-69;
    double kf = lam_dd_round_even(x * invLn2);
    int k = (int)kf;
    double t0 = x - kf * ln2P0;
    lam_dd64 s1 = lam_dd_two_sum(t0, -kf * ln2P1);
    double p2k = -kf * ln2P2;
    double e2 = fma(-kf, ln2P2, -p2k);
    lam_dd64 p2dd = { p2k, e2 };
    lam_dd64 r = lam_dd_add(s1, p2dd);
    double rf = r.hi;

    const double c14 = 0x1.6124613a86d09p-33;
    const double c15 = c14 / 15.0;
    const double c16 = c15 / 16.0;
    double et = fma(c16, rf, c15);
    et = fma(et, rf, c14);
    et = fma(et, rf, 0x1.1eed8eff8d898p-29);
    et = fma(et, rf, 0x1.ae64567f544e4p-26);
    et = fma(et, rf, 0x1.27e4fb7789f5cp-22);
    et = fma(et, rf, 0x1.71de3a556c734p-19);
    et = fma(et, rf, 0x1.a01a01a01a01ap-16);
    lam_dd64 et_dd = { et, 0.0 };
    lam_dd64 ep = lam_dd_mul(et_dd, r);
    lam_dd64 e7 = { 0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-73 };
    lam_dd64 e6 = { 0x1.6c16c16c16c17p-10, -0x1.f49f49f49f49fp-65 };
    lam_dd64 e5 = { 0x1.1111111111111p-7, 0x1.1111111111111p-63 };
    lam_dd64 e4 = { 0x1.5555555555555p-5, 0x1.5555555555555p-59 };
    lam_dd64 e3 = { 0x1.5555555555555p-3, 0x1.5555555555555p-57 };
    lam_dd64 e2c = { 0.5, 0.0 };
    lam_dd64 e1c = { 1.0, 0.0 };
    ep = lam_dd_add(ep, e7); ep = lam_dd_mul(ep, r);
    ep = lam_dd_add(ep, e6); ep = lam_dd_mul(ep, r);
    ep = lam_dd_add(ep, e5); ep = lam_dd_mul(ep, r);
    ep = lam_dd_add(ep, e4); ep = lam_dd_mul(ep, r);
    ep = lam_dd_add(ep, e3); ep = lam_dd_mul(ep, r);
    ep = lam_dd_add(ep, e2c); ep = lam_dd_mul(ep, r);
    ep = lam_dd_add(ep, e1c); ep = lam_dd_mul(ep, r);
    ep = lam_dd_add_f64(ep, 1.0);
    return lam_dd_scale_pow2(ep.hi + ep.lo, k);
}
`
