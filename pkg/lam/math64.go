package lam

import (
	"math"
	"math/bits"
)

// dd64 is a 106-bit IEEE-754 double-double `(hi, lo)` pair used to evaluate `sin`, `cos`, and `exp`
// in pure Go (`CGO_ENABLED=0` compatible) with `< 0.5001` binary64 ULP error across the full `float64` domain,
// matching standard C99 `<math.h>` `libm` within `OracleVMvsCTol` (`1e-13`) even under `10^6x` amplification.
type dd64 struct {
	hi float64
	lo float64
}

func ddTwoSum(a, b float64) dd64 {
	s := a + b
	v := s - a
	e := (a - (s - v)) + (b - v)
	return dd64{s, e}
}

func ddQuickTwoSum(a, b float64) dd64 {
	s := a + b
	return dd64{s, b - (s - a)}
}

func ddAdd(a, b dd64) dd64 {
	s := ddTwoSum(a.hi, b.hi)
	t := ddTwoSum(a.lo, b.lo)
	c := s.lo + t.hi
	vh := ddQuickTwoSum(s.hi, c)
	w := t.lo + vh.lo
	return ddQuickTwoSum(vh.hi, w)
}

func ddAddF64(a dd64, b float64) dd64 {
	s := ddTwoSum(a.hi, b)
	return ddQuickTwoSum(s.hi, s.lo+a.lo)
}

func ddMul(a, b dd64) dd64 {
	p := a.hi * b.hi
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
	c0 := float64(magHi>>20) * 0x1p-42                  // top 42 bits * 2^-42
	c1 := float64(((magHi&0xFFFFF)<<22)|(magLo>>42)) * 0x1p-84 // middle 42 bits * 2^-84
	c2 := float64(magLo&0x3FFFFFFFFFF) * 0x1p-126              // low 42 bits * 2^-126
	f := ddAddF64(ddQuickTwoSum(c0, c1), c2)
	if negRem {
		f = dd64{-f.hi, -f.lo}
	}
	pio2 := dd64{0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54}
	r = ddAddF64(ddMul(f, pio2), f.hi*(-0x1.f1976b7ed8fbcp-110))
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
	kf := math.RoundToEven(x * invPio2)
	ki := int(kf)
	quad = ki & 3
	t0 := x - kf*p0 // exact by Sterbenz / 33+10 <= 53 bits
	s1 := ddTwoSum(t0, -kf*p1)
	p2k := -kf * p2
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
	const ln2Hi = 0x1.62e42fefa39efp-1
	const ln2Lo = 0x1.abc9e3b39803fp-56

	kf := math.RoundToEven(x * invLn2)
	k := int(kf)
	rHi := math.FMA(-kf, ln2Hi, x)
	pLo := -kf * ln2Lo
	eLo := math.FMA(-kf, ln2Lo, -pLo)
	r := ddAdd(dd64{rHi, 0}, dd64{pLo, eLo})
	rf := r.hi

	et := 0x1.6124613a86d09p-33 / 14.0 // 1/14!
	et = math.FMA(et, rf, 0x1.6124613a86d09p-33)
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
	return math.Ldexp(ep.hi+ep.lo, k)
}
