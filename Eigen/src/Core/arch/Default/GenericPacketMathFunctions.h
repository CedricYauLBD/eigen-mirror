// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2007 Julien Pommier
// Copyright (C) 2014 Pedro Gonnet (pedro.gonnet@gmail.com)
// Copyright (C) 2009-2019 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (C) 2018-2025 Rasmus Munk Larsen <rmlarsen@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

/* The exp functions of this file initially come from
 * Julien Pommier's sse math library: http://gruntthepeon.free.fr/ssemath/
 */

#ifndef EIGEN_ARCH_GENERIC_PACKET_MATH_FUNCTIONS_H
#define EIGEN_ARCH_GENERIC_PACKET_MATH_FUNCTIONS_H

// IWYU pragma: private
#include "../../InternalHeaderCheck.h"
#include "GenericPacketMathPolynomials.h"
#include "GenericPacketMathFrexpLdexp.h"
#include "GenericPacketMathDoubleWord.h"

namespace Eigen {
namespace internal {

//----------------------------------------------------------------------
// Exponential and Logarithmic Functions
//----------------------------------------------------------------------

// Detect whether unpacket_traits<Packet>::integer_packet is defined.
template <typename Packet, typename = void>
struct packet_has_integer_packet : std::false_type {};
template <typename Packet>
struct packet_has_integer_packet<Packet, void_t<typename unpacket_traits<Packet>::integer_packet>> : std::true_type {};

/** \internal \returns log(1 + x) computed using W. Kahan's formula.
    See: http://www.plunk.org/~hatch/rightway.php
    This is the generic fallback for types without a specialized implementation.
 */
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet generic_log1p(const Packet& x) {
  using ScalarType = typename unpacket_traits<Packet>::type;
  const Packet one = pset1<Packet>(ScalarType(1));
  Packet xp1 = padd(x, one);
  Packet small_mask = pcmp_eq(xp1, one);
  Packet log1 = plog(xp1);
  Packet inf_mask = pcmp_eq(xp1, log1);
  Packet log_large = pmul(x, pdiv(log1, psub(xp1, one)));
  return pselect(por(small_mask, inf_mask), x, log_large);
}

// exp(r) for r in [-ln(2)/2, ln(2)/2], by a 6th order minimax polynomial.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pexp_float_reduced(const Packet& r) {
  const Packet cst_one = pset1<Packet>(1.0f);
  const Packet cst_p2 = pset1<Packet>(0.49999988079071044921875f);
  const Packet cst_p3 = pset1<Packet>(0.16666518151760101318359375f);
  const Packet cst_p4 = pset1<Packet>(4.166965186595916748046875e-2f);
  const Packet cst_p5 = pset1<Packet>(8.36894474923610687255859375e-3f);
  const Packet cst_p6 = pset1<Packet>(1.37449637986719608306884765625e-3f);

  const Packet r2 = pmul(r, r);
  Packet p_even = pmadd(r2, cst_p6, cst_p4);
  const Packet p_odd = pmadd(r2, cst_p5, cst_p3);
  p_even = pmadd(r2, p_even, cst_p2);
  const Packet p_low = padd(r, cst_one);
  const Packet y = pmadd(r, p_odd, p_even);
  return pmadd(r2, y, p_low);
}

// expm1(r) for r in [-ln(2)/2, ln(2)/2], as r + r^2 P(r). The 5th order polynomial P is Sollya's fpminimax for the
// relative error of expm1(r), 2^-31; the kernel of pexp_float_reduced, fitted for exp(r), is off by 2^-25 here.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pexpm1_float_reduced(const Packet& r) {
  const Packet cst_p2 = pset1<Packet>(0.5f);
  const Packet cst_p3 = pset1<Packet>(0.1666666567325592041015625f);
  const Packet cst_p4 = pset1<Packet>(4.16664779186248779296875e-2f);
  const Packet cst_p5 = pset1<Packet>(8.333566598594188690185546875e-3f);
  const Packet cst_p6 = pset1<Packet>(1.393371261656284332275390625e-3f);
  const Packet cst_p7 = pset1<Packet>(1.97434448637068271636962890625e-4f);

  const Packet r2 = pmul(r, r);
  Packet p_even = pmadd(r2, cst_p6, cst_p4);
  Packet p_odd = pmadd(r2, cst_p7, cst_p5);
  p_even = pmadd(r2, p_even, cst_p2);
  p_odd = pmadd(r2, p_odd, cst_p3);
  const Packet y = pmadd(r, p_odd, p_even);
  return pmadd(r2, y, r);
}

// Exponential function. Works by writing "x = m*log(2) + r" where
// "m = rint(x/log(2))" and "r" is the remainder. The result is then
// "exp(x) = 2^m*exp(r)" where exp(r) is in the range [-1,1).
// exp(r) is computed using a 6th order minimax polynomial approximation.
template <typename Packet, bool IsFinite>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet pexp_float(const Packet _x) {
  using PacketI = typename unpacket_traits<Packet>::integer_packet;

  const Packet cst_exp_hi = pset1<Packet>(88.723f);
  const Packet cst_exp_lo = pset1<Packet>(-104.f);

  const Packet cst_cephes_LOG2EF = pset1<Packet>(1.44269504088896341f);

  // Clamp x to prevent overflow/underflow.
  Packet x = pmin(pmax(_x, cst_exp_lo), cst_exp_hi);

  // Express exp(x) as exp(m*ln(2) + r), start by extracting
  // m = rint(x/ln(2)).
  Packet m = print(pmul(x, cst_cephes_LOG2EF));

  // Get r = x - m*ln(2). m*ln(2) is subtracted out in two parts,
  // m*C1+m*C2 = m*ln(2), to avoid accumulating truncation errors.
  const Packet cst_cephes_exp_C1 = pset1<Packet>(-0.693359375f);
  const Packet cst_cephes_exp_C2 = pset1<Packet>(2.12194440e-4f);
  Packet r = pmadd(m, cst_cephes_exp_C1, x);
  pbarrier(r);  // -ffast-math would otherwise fuse the two products into m (C1 + C2), which rounds.
  r = pmadd(m, cst_cephes_exp_C2, r);

  Packet y = pexp_float_reduced(r);

  // Construct the result y * 2^m via a 2-way exponent split. Writing
  //   2^m = 2^floor(m/2) * 2^(m - floor(m/2))
  // keeps each constructed power-of-two within the normal float range (since
  // |m| <= 150 after the input clamp implies each half lies in [-75, 65]), so
  // the IEEE-correct rounding of normal*normal handles the subnormal output
  // range without special-casing.
  //
  // To minimize integer ops we fold the bias into the split:
  //   biased_sum = m + 254                      (always nonnegative)
  //   biased_hi  = biased_sum >> 1  =  m/2 + 127
  //   biased_lo  = biased_sum - biased_hi = (m - m/2) + 127
  // so each <<23 directly yields the float bit pattern for 2^(m/2) and
  // 2^(m - m/2).
  const PacketI cst_double_bias = pset1<PacketI>(254);
  const PacketI mi = pcast<Packet, PacketI>(m);
  const PacketI biased_sum = padd(mi, cst_double_bias);
  const PacketI biased_hi = plogical_shift_right<1>(biased_sum);  // m/2 + 127
  const PacketI biased_lo = psub(biased_sum, biased_hi);          // (m - m/2) + 127
  const Packet pow2_hi = preinterpret<Packet>(plogical_shift_left<23>(biased_hi));
  const Packet pow2_lo = preinterpret<Packet>(plogical_shift_left<23>(biased_lo));
  // For m = 128, pow2_hi = pow2_lo = 2^64 and y < 1. The barrier keeps -ffast-math from forming 2^64 2^64 = inf.
  y = pmul(y, pow2_hi);
  pbarrier(y);
  y = pmul(y, pow2_lo);

  EIGEN_IF_CONSTEXPR (!IsFinite) {
    // Handle NaN: exp(nan) = nan. Use pmax to propagate NaN from input.
    y = pmax(y, _x);
  }
  return y;
}

// exp(g) for g in [-ln(2)/2, ln(2)/2], by the rational interpolant exp(g) = 1 + 2 g P(g^2) / (Q(g^2) - g P(g^2)).
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pexp_double_reduced(const Packet& g) {
  const Packet cst_1 = pset1<Packet>(1.0);
  const Packet cst_2 = pset1<Packet>(2.0);
  const Packet cst_cephes_exp_p0 = pset1<Packet>(1.26177193074810590878e-4);
  const Packet cst_cephes_exp_p1 = pset1<Packet>(3.02994407707441961300e-2);
  const Packet cst_cephes_exp_p2 = pset1<Packet>(9.99999999999999999910e-1);
  const Packet cst_cephes_exp_q0 = pset1<Packet>(3.00198505138664455042e-6);
  const Packet cst_cephes_exp_q1 = pset1<Packet>(2.52448340349684104192e-3);
  const Packet cst_cephes_exp_q2 = pset1<Packet>(2.27265548208155028766e-1);
  const Packet cst_cephes_exp_q3 = pset1<Packet>(2.00000000000000000009e0);

  const Packet x2 = pmul(g, g);

  // Evaluate the numerator polynomial of the rational interpolant.
  Packet px = cst_cephes_exp_p0;
  px = pmadd(px, x2, cst_cephes_exp_p1);
  px = pmadd(px, x2, cst_cephes_exp_p2);
  px = pmul(px, g);

  // Evaluate the denominator polynomial of the rational interpolant.
  Packet qx = cst_cephes_exp_q0;
  qx = pmadd(qx, x2, cst_cephes_exp_q1);
  qx = pmadd(qx, x2, cst_cephes_exp_q2);
  qx = pmadd(qx, x2, cst_cephes_exp_q3);

  // exp(g) = 1 + 2*px/(qx - px).
  return pmadd(cst_2, pdiv(px, psub(qx, px)), cst_1);
}

// expm1(r) for r in [-ln(2)/2, ln(2)/2], as r + r^2 P(r). The 10th order polynomial P is Sollya's fpminimax for the
// relative error of expm1(r), 2^-61. The rational interpolant of pexp_double_reduced without its leading 1 would lose
// up to 5 ulp here, where no 1 hides the rounding errors of its quotient.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet pexpm1_double_reduced(const Packet& r) {
  const Packet cst_p2 = pset1<Packet>(0.5);
  const Packet cst_p3 = pset1<Packet>(0.16666666666666677);
  const Packet cst_p4 = pset1<Packet>(0.04166666666666661);
  const Packet cst_p5 = pset1<Packet>(0.008333333333321436);
  const Packet cst_p6 = pset1<Packet>(0.0013888888888923816);
  const Packet cst_p7 = pset1<Packet>(0.00019841269886601229);
  const Packet cst_p8 = pset1<Packet>(2.480158723753082e-05);
  const Packet cst_p9 = pset1<Packet>(2.7557243734579987e-06);
  const Packet cst_p10 = pset1<Packet>(2.7557352849435147e-07);
  const Packet cst_p11 = pset1<Packet>(2.510920369520403e-08);
  const Packet cst_p12 = pset1<Packet>(2.0889530999828774e-09);

  // Even and odd powers in two chains for a shorter dependency chain.
  const Packet r2 = pmul(r, r);
  Packet p_even = pmadd(r2, cst_p12, cst_p10);
  Packet p_odd = pmadd(r2, cst_p11, cst_p9);
  p_even = pmadd(r2, p_even, cst_p8);
  p_odd = pmadd(r2, p_odd, cst_p7);
  p_even = pmadd(r2, p_even, cst_p6);
  p_odd = pmadd(r2, p_odd, cst_p5);
  p_even = pmadd(r2, p_even, cst_p4);
  p_odd = pmadd(r2, p_odd, cst_p3);
  p_even = pmadd(r2, p_even, cst_p2);
  const Packet y = pmadd(r, p_odd, p_even);
  return pmadd(r2, y, r);
}

template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet pexp_double(const Packet _x) {
  const Packet cst_exp_hi = pset1<Packet>(709.784);
  const Packet cst_exp_lo = pset1<Packet>(-745.519);
  const Packet cst_pldexp_threshold = pset1<Packet>(708.0);
  const Packet cst_cephes_LOG2EF = pset1<Packet>(1.4426950408889634073599);
  const Packet cst_cephes_exp_C1 = pset1<Packet>(0.693145751953125);
  const Packet cst_cephes_exp_C2 = pset1<Packet>(1.42860682030941723212e-6);

  // Clamp x.
  Packet zero_mask = pcmp_lt(_x, cst_exp_lo);
  Packet x = pmin(_x, cst_exp_hi);

  // Express exp(x) as exp(g + n*log(2)).
  // n = rint(x / ln(2)).
  Packet fx = print(pmul(x, cst_cephes_LOG2EF));

  // Get the remainder modulo log(2), i.e. the "g" described above. Subtract
  // n*log(2) out in two steps, i.e. n*C1 + n*C2, C1+C2=log2 to get the last
  // digits right.
  x = pnmadd(fx, cst_cephes_exp_C1, x);
  pbarrier(x);  // -ffast-math would otherwise fuse the two products into fx (C1 + C2), which rounds.
  x = pnmadd(fx, cst_cephes_exp_C2, x);

  x = pexp_double_reduced(x);

  // Construct the result 2^n * exp(g) = e * x. The max is used to catch
  // non-finite values in the input.
  const Packet fast_pldexp_unsafe = pcmp_lt(cst_pldexp_threshold, pabs(_x));
  if (!predux_any(fast_pldexp_unsafe)) {
    // For |x| <= 708, we know the result is not zero or inf, and we can safely use
    // the fast version of pldexp.
    return pmax(pldexp_fast(x, fx), _x);
  }
  return pandnot(pmax(pldexp(x, fx), _x), zero_mask);
}

template <typename Packet, typename Scalar = typename unpacket_traits<Packet>::type>
struct pexp_reduced_impl;
template <typename Packet>
struct pexp_reduced_impl<Packet, float> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& r) { return pexp_float_reduced(r); }
};
template <typename Packet>
struct pexp_reduced_impl<Packet, double> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& r) { return pexp_double_reduced(r); }
};

// The reduced-argument kernel of expm1 and the two parts of ln(2) of its Cody-Waite reduction, those of pexp_float and
// pexp_double.
template <typename Packet, typename Scalar = typename unpacket_traits<Packet>::type>
struct pexpm1_reduced_impl;
template <typename Packet>
struct pexpm1_reduced_impl<Packet, float> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& r) { return pexpm1_float_reduced(r); }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE float ln2_hi() { return 0.693359375f; }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE float ln2_lo() { return -2.12194440e-4f; }
};
template <typename Packet>
struct pexpm1_reduced_impl<Packet, double> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& r) { return pexpm1_double_reduced(r); }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE double ln2_hi() { return 0.693145751953125; }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE double ln2_lo() { return 1.42860682030941723212e-6; }
};

/** \internal \returns exp(x)-1.
    With n = rint(x / ln(2)) and r = x - n ln(2), expm1(x) = 2^n (expm1(r) + (1 - 2^-n)): expm1(r) comes from a
    kernel fitted for the relative error of expm1, so nothing cancels, and for |x| < ln(2)/2, where n = 0, the result
    is that kernel's.
 */
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet generic_expm1(const Packet& _x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using Impl = pexpm1_reduced_impl<Packet>;
  constexpr int max_exponent = std::numeric_limits<Scalar>::max_exponent;
  constexpr int digits = std::numeric_limits<Scalar>::digits;
  const Packet one = pset1<Packet>(Scalar(1));
  // Above max_cap the result is inf, and below min_cap it rounds to -1.
  const Scalar max_cap = Scalar(max_exponent + 1) * Scalar(EIGEN_LN2);
  const Scalar min_cap = -Scalar(digits + 2) * Scalar(EIGEN_LN2);
  const Packet x = pmax(pmin(_x, pset1<Packet>(max_cap)), pset1<Packet>(min_cap));

  const Packet n = print(pmul(x, pset1<Packet>(Scalar(EIGEN_LOG2E))));
  Packet r = pnmadd(n, pset1<Packet>(Impl::ln2_hi()), x);
  pbarrier(r);  // -ffast-math would otherwise fuse the two products into n (ln2_hi + ln2_lo), which rounds.
  r = pnmadd(n, pset1<Packet>(Impl::ln2_lo()), r);
  const Packet em1 = Impl::run(r);

  // c = 1 - 2^-n, exact while it has at most `digits` bits. Beyond that, 2^-n is below half an ulp of 1 for a
  // positive n, hence the cap, and 1 is below half an ulp of 2^-n for a negative one.
  // The barrier keeps -ffast-math from forming (em1 + 1) - 2^-n, which cancels em1 for n = 0.
  Packet c = psub(one, pldexp_fast(one, pnegate(pmin(n, pset1<Packet>(Scalar(digits + 2))))));
  pbarrier(c);
  // 2^n (em1 + c) in two steps: 2^n itself overflows for the largest n. The barrier keeps -ffast-math from forming
  // 2^(n - 1) 2, which overflows for n = max_exponent.
  Packet y = pldexp_fast(padd(em1, c), psub(n, one));
  pbarrier(y);
  y = pmul(y, pset1<Packet>(Scalar(2)));
  // Below epsilon / 4 in magnitude, x is the result to a quarter of an ulp; returning it keeps the sign of zero and
  // the subnormals.
  y = pselect(pcmp_lt(pabs(_x), pset1<Packet>(Scalar(0.25) * NumTraits<Scalar>::epsilon())), _x, y);
  // A NaN input propagates through the clamp or this max, as in pexp, depending on the NaN convention of pmin and
  // pmax. expm1(x) >= x, so otherwise the max only replaces a y that rounding left below x, with the closer x.
  return pmax(y, _x);
}

/** \internal \returns exp(x) / 2 for x >= 0, the term that sinh and cosh share.
    With n = rint(x / ln(2)) and r = x - n ln(2) it is 2^(n - 1) exp(r): the division by 2 goes into the exponent, so
    the only rounding beyond that of exp(r) is in the reduction, and the result is finite up to ln(2 max), past the
    point where exp(x) overflows.
 */
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet generic_half_exp(const Packet& _x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using Impl = pexpm1_reduced_impl<Packet>;
  constexpr int max_exponent = std::numeric_limits<Scalar>::max_exponent;
  // Above max_cap the result is inf.
  const Scalar max_cap = Scalar(max_exponent + 2) * Scalar(EIGEN_LN2);
  const Packet x = pmin(_x, pset1<Packet>(max_cap));

  const Packet n = print(pmul(x, pset1<Packet>(Scalar(EIGEN_LOG2E))));
  Packet r = pnmadd(n, pset1<Packet>(Impl::ln2_hi()), x);
  pbarrier(r);  // -ffast-math would otherwise fuse the two products into n (ln2_hi + ln2_lo), which rounds.
  r = pnmadd(n, pset1<Packet>(Impl::ln2_lo()), r);
  // 2^(n - 1) exp(r) in two steps: 2^(n - 1) itself overflows for the largest n. The barrier keeps -ffast-math from
  // forming 2^(n - 2) 2.
  Packet y = pldexp_fast(pexp_reduced_impl<Packet>::run(r), psub(n, pset1<Packet>(Scalar(2))));
  pbarrier(y);
  y = pmul(y, pset1<Packet>(Scalar(2)));
  // A NaN input propagates through the clamp or this max, as in pexp, depending on the NaN convention of pmin and
  // pmax. exp(x) / 2 > x, so otherwise the max changes nothing.
  return pmax(y, _x);
}

// 2^f for |f| <= 1/2: f ln(2) = r_hi + r_lo with ln(2) = ln2_hi + ln2_lo, and exp(r) = exp(r_hi) (1 + r_lo) +
// O(r_lo^2).
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet generic_exp2_reduced(const Packet& f) {
  using Scalar = typename unpacket_traits<Packet>::type;
  // ln(2) - ln2_hi, from (double(ln(2)) - ln2_hi) exact in double plus ln(2) - double(ln(2)).
  const Scalar ln2_hi = Scalar(EIGEN_LN2);
  const Scalar ln2_lo = Scalar((static_cast<double>(EIGEN_LN2) - double(ln2_hi)) + 2.3190468138462996e-17);
  Packet r_hi, r_lo;
  twoprod(pset1<Packet>(ln2_hi), f, r_hi, r_lo);
  r_lo = pmadd(pset1<Packet>(ln2_lo), f, r_lo);
  const Packet e = pexp_reduced_impl<Packet>::run(r_hi);
  return pmadd(e, r_lo, e);
}

// exp2(x) = 2^n 2^f with n = rint(x) and f = x - n, which is exact with |f| <= 1/2. So exp2(n) = 2^n exactly, and
// neither the reduction nor the scaling adds an error that grows with |x|.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet generic_exp2(const Packet& _x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  constexpr int max_exponent = std::numeric_limits<Scalar>::max_exponent;
  constexpr int digits = std::numeric_limits<Scalar>::digits;
  // Beyond these, the result is inf or rounds to 0; within them, n / 2 and n - n / 2 are normal exponents.
  constexpr Scalar max_cap = Scalar(max_exponent + 1);
  constexpr Scalar min_cap = -Scalar(max_exponent + digits - 1);
  const Packet x = pmax(pmin(_x, pset1<Packet>(max_cap)), pset1<Packet>(min_cap));
  const Packet n = print(x);
  const Packet y = generic_exp2_reduced(psub(x, n));
  // One pldexp_fast while 2^n is normal. Near the ends of the range, y 2^n = (y 2^h) 2^(n - h) with h = rint(n / 2):
  // both powers are normal and the first product is exact, so only the last one rounds, also into the subnormal range.
  // The barrier keeps -ffast-math from forming 2^h 2^(n - h), which overflows for n = max_exponent.
  if (!predux_any(pcmp_lt(pset1<Packet>(Scalar(max_exponent - 2)), pabs(n)))) return pldexp_fast(y, n);
  const Packet h = print(pmul(n, pset1<Packet>(Scalar(0.5))));
  Packet out = pldexp_fast(y, h);
  pbarrier(out);
  return pldexp_fast(out, psub(n, h));
}

}  // end namespace internal
}  // end namespace Eigen

// Include the split-out sections. Order matters: Pow depends on exp/log and FrexpLdexp,
// Trig depends on exp (for ptanh_float) and Log (for the inverse hyperbolic functions), Complex depends on Trig (for
// psincos_selector).
#include "GenericPacketMathLog.h"
#include "GenericPacketMathPow.h"
#include "GenericPacketMathTrig.h"
#include "GenericPacketMathComplex.h"

namespace Eigen {
namespace internal {

//----------------------------------------------------------------------
// Sign Function
//----------------------------------------------------------------------

template <typename Packet, typename Scalar = typename unpacket_traits<Packet>::type>
struct psign_uses_binary_encoding
    : bool_constant<!is_scalar<Packet>::value && packet_has_integer_packet<Packet>::value &&
                    (std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value)> {};

template <typename Packet>
struct psign_impl<Packet, std::enable_if_t<psign_uses_binary_encoding<Packet>::value>> {
  static EIGEN_DEVICE_FUNC inline Packet run(const Packet& a) {
    using Scalar = typename unpacket_traits<Packet>::type;
    using PacketI = typename unpacket_traits<Packet>::integer_packet;
    using IntScalar = typename unpacket_traits<PacketI>::type;
    using Binary = binary_floating_point_traits<Scalar>;

    // Magnitude is a nonnegative integer. Comparing it with 1 avoids Clang
    // folding an integer == 0 test into a DAZ-sensitive FP comparison.
    const PacketI magnitude = pand(preinterpret<PacketI>(a), pset1<PacketI>(IntScalar(~Binary::kSignBit)));
    const Packet is_zero = preinterpret<Packet>(pcmp_lt(magnitude, pset1<PacketI>(IntScalar(1))));
    const Packet is_nan = preinterpret<Packet>(pcmp_lt(pset1<PacketI>(IntScalar(Binary::kExponentMask)), magnitude));
    const Packet signed_one = por(pandnot(a, pabs(a)), pset1<Packet>(Scalar(1)));
    return pselect(is_nan, a, pandnot(signed_one, is_zero));
  }
};

template <typename Packet>
struct psign_impl<Packet, std::enable_if_t<!psign_uses_binary_encoding<Packet>::value && !is_scalar<Packet>::value &&
                                           !NumTraits<typename unpacket_traits<Packet>::type>::IsComplex &&
                                           !NumTraits<typename unpacket_traits<Packet>::type>::IsInteger>> {
  static EIGEN_DEVICE_FUNC inline Packet run(const Packet& a) {
    using Scalar = typename unpacket_traits<Packet>::type;
    const Packet cst_one = pset1<Packet>(Scalar(1));

    const Packet abs_a = pabs(a);
    const Packet sign_mask = pandnot(a, abs_a);
    const Packet zero_mask = pcmp_eq(abs_a, pzero(abs_a));

    return pselect(pisnan(a), a, pselect(zero_mask, abs_a, por(sign_mask, cst_one)));
  }
};

template <typename Packet>
struct psign_impl<Packet, std::enable_if_t<!is_scalar<Packet>::value &&
                                           !NumTraits<typename unpacket_traits<Packet>::type>::IsComplex &&
                                           NumTraits<typename unpacket_traits<Packet>::type>::IsSigned &&
                                           NumTraits<typename unpacket_traits<Packet>::type>::IsInteger>> {
  static EIGEN_DEVICE_FUNC inline Packet run(const Packet& a) {
    using Scalar = typename unpacket_traits<Packet>::type;
    const Packet cst_one = pset1<Packet>(Scalar(1));
    const Packet cst_minus_one = pset1<Packet>(Scalar(-1));
    const Packet cst_zero = pzero(a);

    const Packet positive_mask = pcmp_lt(cst_zero, a);
    const Packet positive = pand(positive_mask, cst_one);
    const Packet negative_mask = pcmp_lt(a, cst_zero);
    const Packet negative = pand(negative_mask, cst_minus_one);

    return por(positive, negative);
  }
};

template <typename Packet>
struct psign_impl<Packet, std::enable_if_t<!is_scalar<Packet>::value &&
                                           !NumTraits<typename unpacket_traits<Packet>::type>::IsComplex &&
                                           !NumTraits<typename unpacket_traits<Packet>::type>::IsSigned &&
                                           NumTraits<typename unpacket_traits<Packet>::type>::IsInteger>> {
  static EIGEN_DEVICE_FUNC inline Packet run(const Packet& a) {
    using Scalar = typename unpacket_traits<Packet>::type;
    const Packet cst_one = pset1<Packet>(Scalar(1));
    const Packet cst_zero = pzero(a);

    const Packet zero_mask = pcmp_eq(cst_zero, a);
    return pandnot(cst_one, zero_mask);
  }
};

// \internal \returns the sign of a complex number z, defined as z / abs(z).
template <typename Packet>
struct psign_impl<Packet, std::enable_if_t<!is_scalar<Packet>::value &&
                                           NumTraits<typename unpacket_traits<Packet>::type>::IsComplex &&
                                           unpacket_traits<Packet>::vectorizable>> {
  static EIGEN_DEVICE_FUNC inline Packet run(const Packet& a) {
    using Scalar = typename unpacket_traits<Packet>::type;
    using RealScalar = typename Scalar::value_type;
    using RealPacket = typename unpacket_traits<Packet>::as_real;

    // Step 1. Compute (for each element z = x + i*y in a)
    //     l = abs(z) = sqrt(x^2 + y^2).
    // To avoid over- and underflow, we use the stable formula for each hypotenuse
    //    l = (zmin == 0 ? zmax : zmax * sqrt(1 + (zmin/zmax)**2)),
    // where zmax = max(|x|, |y|), zmin = min(|x|, |y|),
    RealPacket a_abs = pabs(a.v);
    RealPacket a_abs_flip = pcplxflip(Packet(a_abs)).v;
    RealPacket a_max = pmax(a_abs, a_abs_flip);
    RealPacket a_min = pmin(a_abs, a_abs_flip);
    RealPacket a_min_zero_mask = pcmp_eq(a_min, pzero(a_min));
    RealPacket a_max_zero_mask = pcmp_eq(a_max, pzero(a_max));
    RealPacket r = pdiv(a_min, a_max);
    const RealPacket cst_one = pset1<RealPacket>(RealScalar(1));
    RealPacket l = pmul(a_max, psqrt(pmadd(r, r, cst_one)));  // [l0, l0, l1, l1]
    // Set l to a_max if a_min is zero, since the roundtrip sqrt(a_max^2) may be
    // lossy.
    l = pselect(a_min_zero_mask, a_max, l);
    // Step 2 compute a / abs(a).
    RealPacket sign_as_real = pandnot(pdiv(a.v, l), a_max_zero_mask);
    // l overflows only for a_max > highest / sqrt(2), and is inexact for subnormal a_max. Elements with a_max < min or
    // a_max > highest / 2, as in the scalar sign_impl, are recomputed as (a / a_max) / sqrt(1 + r^2), whose first
    // factor has max(|Re|, |Im|) = 1; the others keep a / l. A NaN component gives NaN in both, as the scalar version
    // does. Non-finite a_max keeps a / l.
    const RealPacket cst_min = pset1<RealPacket>((numext::numeric_limits<RealScalar>::min)());
    const RealPacket cst_highest = pset1<RealPacket>(NumTraits<RealScalar>::highest());
    const RealPacket cst_half_highest = pset1<RealPacket>(NumTraits<RealScalar>::highest() / RealScalar(2));
    const RealPacket extreme = por(pandnot(pcmp_lt(a_max, cst_min), a_max_zero_mask), pcmp_lt(cst_half_highest, a_max));
    if (EIGEN_PREDICT_FALSE(predux_any(extreme))) {
      RealPacket unit_sign = pdiv(pdiv(a.v, a_max), psqrt(pmadd(r, r, cst_one)));
      const RealPacket a_nan = pisnan(a.v);
      const RealPacket any_nan = por(a_nan, pcplxflip(Packet(a_nan)).v);
      unit_sign = pselect(any_nan, padd(a.v, pcplxflip(a).v), unit_sign);
      sign_as_real = pselect(pand(extreme, pcmp_le(a_max, cst_highest)), unit_sign, sign_as_real);
    }
    Packet sign;
    sign.v = sign_as_real;
    return sign;
  }
};

//----------------------------------------------------------------------
// Rounding Functions
//----------------------------------------------------------------------

template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet generic_rint(const Packet& a) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using IntType = typename numext::get_integer_by_size<sizeof(Scalar)>::signed_type;
  // Adds and subtracts signum(a) * 2^kMantissaBits to force rounding.
  const IntType kLimit = IntType(1) << (NumTraits<Scalar>::digits() - 1);
  const Packet cst_limit = pset1<Packet>(static_cast<Scalar>(kLimit));
  Packet abs_a = pabs(a);
  Packet sign_a = pandnot(a, abs_a);
  Packet rint_a = padd(abs_a, cst_limit);
  // Don't compile-away addition and subtraction.
  pbarrier(rint_a);
  rint_a = psub(rint_a, cst_limit);
  rint_a = por(rint_a, sign_a);
  // If greater than limit (or NaN), simply return a.
  Packet mask = pcmp_lt(abs_a, cst_limit);
  Packet result = pselect(mask, rint_a, a);
  return result;
}

template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet generic_floor(const Packet& a) {
  using Scalar = typename unpacket_traits<Packet>::type;
  const Packet cst_1 = pset1<Packet>(Scalar(1));
  Packet rint_a = generic_rint(a);
  // if a < rint(a), then rint(a) == ceil(a)
  Packet mask = pcmp_lt(a, rint_a);
  Packet offset = pand(cst_1, mask);
  Packet result = psub(rint_a, offset);
  return result;
}

template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet generic_ceil(const Packet& a) {
  using Scalar = typename unpacket_traits<Packet>::type;
  const Packet cst_1 = pset1<Packet>(Scalar(1));
  const Packet sign_mask = psignmask<Packet>();
  Packet rint_a = generic_rint(a);
  // if rint(a) < a, then rint(a) == floor(a)
  Packet mask = pcmp_lt(rint_a, a);
  Packet offset = pand(cst_1, mask);
  Packet result = padd(rint_a, offset);
  // Signed zero must remain signed (e.g. ceil(-0.02) == -0).
  result = por(result, pand(sign_mask, a));
  return result;
}

template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet generic_trunc(const Packet& a) {
  Packet abs_a = pabs(a);
  Packet sign_a = pandnot(a, abs_a);
  Packet floor_abs_a = generic_floor(abs_a);
  Packet result = por(floor_abs_a, sign_a);
  return result;
}

template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet generic_round(const Packet& a) {
  using Scalar = typename unpacket_traits<Packet>::type;
  const Packet cst_half = pset1<Packet>(Scalar(0.5));
  const Packet cst_1 = pset1<Packet>(Scalar(1));
  Packet abs_a = pabs(a);
  Packet sign_a = pandnot(a, abs_a);
  Packet floor_abs_a = generic_floor(abs_a);
  Packet diff = psub(abs_a, floor_abs_a);
  Packet mask = pcmp_le(cst_half, diff);
  Packet offset = pand(cst_1, mask);
  Packet result = padd(floor_abs_a, offset);
  result = por(result, sign_a);
  return result;
}

template <typename Packet>
struct nearest_integer_packetop_impl<Packet, /*IsScalar*/ false, /*IsInteger*/ false> {
  using Scalar = typename unpacket_traits<Packet>::type;
  static_assert(packet_traits<Scalar>::HasRound, "Generic nearest integer functions are disabled for this type.");
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run_floor(const Packet& x) { return generic_floor(x); }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run_ceil(const Packet& x) { return generic_ceil(x); }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run_rint(const Packet& x) { return generic_rint(x); }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run_round(const Packet& x) { return generic_round(x); }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run_trunc(const Packet& x) { return generic_trunc(x); }
};

template <typename Packet>
struct nearest_integer_packetop_impl<Packet, /*IsScalar*/ false, /*IsInteger*/ true> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run_floor(const Packet& x) { return x; }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run_ceil(const Packet& x) { return x; }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run_rint(const Packet& x) { return x; }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run_round(const Packet& x) { return x; }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run_trunc(const Packet& x) { return x; }
};

}  // end namespace internal
}  // end namespace Eigen

#endif  // EIGEN_ARCH_GENERIC_PACKET_MATH_FUNCTIONS_H
