// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2018-2025 Rasmus Munk Larsen <rmlarsen@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_ARCH_GENERIC_PACKET_MATH_POW_H
#define EIGEN_ARCH_GENERIC_PACKET_MATH_POW_H

// IWYU pragma: private
#include "../../InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

// Under -ffast-math Clang folds pisnan and pcmp_lt_or_nan to false for every packet, GCC for some. The kernels below
// take a NaN apart as if it were a number, so there the bits have to be tested.
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ && (EIGEN_ARCH_i386_OR_x86_64 || EIGEN_ARCH_ARM64)
#define EIGEN_POW_TEST_NAN_BITS 1
#else
#define EIGEN_POW_TEST_NAN_BITS 0
#endif
// How an exponent reaches an outlined function. By value it would be promised to be finite under -ffast-math.
#if EIGEN_POW_TEST_NAN_BITS
template <typename ScalarExponent>
using pow_exponent_arg = const ScalarExponent&;
#else
template <typename ScalarExponent>
using pow_exponent_arg = ScalarExponent;
#endif
template <typename Scalar>
struct pow_bits {
  using type = typename numext::get_integer_by_size<sizeof(Scalar)>::signed_type;
  using unsigned_type = typename numext::get_integer_by_size<sizeof(Scalar)>::unsigned_type;
  static constexpr int mantissa = numext::numeric_limits<Scalar>::digits - 1;
  static constexpr type infinity =
      type(((unsigned_type(1) << (int(CHAR_BIT * sizeof(Scalar)) - 1 - mantissa)) - 1) << mantissa);
  static constexpr type magnitude = type(unsigned_type(~unsigned_type(0)) >> 1);
};
// The bits of an exponent. The barrier, empty but under -ffast-math, keeps Clang from concluding that they are those of
// a finite number.
template <typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE typename pow_bits<Scalar>::type pow_exponent_bits(Scalar exponent) {
  EIGEN_FAST_MATH_CONSTANT_BARRIER(exponent);
  return numext::bit_cast<typename pow_bits<Scalar>::type>(exponent);
}
template <typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool pow_isfinite(const Scalar& exponent) {
  using Bits = pow_bits<Scalar>;
  return (pow_exponent_bits(exponent) & Bits::infinity) != Bits::infinity;
}
#if EIGEN_POW_TEST_NAN_BITS
template <typename Packet, typename Scalar = typename unpacket_traits<Packet>::type>
struct pow_nan_impl {
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x) { return pisnan(x); }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet not_finite(const Packet& x) { return pisnan(x); }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet lt_or_nan(const Packet& a, const Packet& b) {
    return pcmp_lt_or_nan(a, b);
  }
};
template <>
struct pow_nan_impl<float, float> {
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE float not_finite(const float& x) { return pisnan(x); }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE float run(const float& x) { return pisnan(x); }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE float lt_or_nan(const float& a, const float& b) {
    return pcmp_lt_or_nan(a, b);
  }
};
template <>
struct pow_nan_impl<double, double> {
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE double not_finite(const double& x) { return pisnan(x); }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE double run(const double& x) { return pisnan(x); }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE double lt_or_nan(const double& a, const double& b) {
    return pcmp_lt_or_nan(a, b);
  }
};
template <typename Packet>
struct pow_packet_nan_impl {
  using Bits = pow_bits<typename unpacket_traits<Packet>::type>;
  using IntPacket = typename unpacket_traits<Packet>::integer_packet;
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x) {
    return mask(pcmp_lt(pset1<IntPacket>(Bits::infinity), magnitude(x)));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet not_finite(const Packet& x) {
    return mask(pcmp_lt(pset1<IntPacket>(Bits::infinity - 1), magnitude(x)));
  }
  // By bits, a subnormal counting as zero: a NaN stays, an infinity becomes zero and a zero infinite, with the sign of
  // x.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet special_reciprocal(const Packet& x) {
    const IntPacket infinity = pset1<IntPacket>(Bits::infinity);
    const IntPacket bits = preinterpret<IntPacket>(x);
    const IntPacket abs_bits = magnitude(x);
    const IntPacket sign = pandnot(bits, pset1<IntPacket>(Bits::magnitude));
    IntPacket result =
        pselect(pcmp_lt(infinity, abs_bits), bits, por(sign, pandnot(infinity, pcmp_eq(abs_bits, infinity))));
    pbarrier(result);
    return preinterpret<Packet>(result);
  }
  // An infinity passes too: a comparison with the largest finite number is folded away as well.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet lt_or_nan(const Packet& a, const Packet& b) {
    return por(pcmp_lt(a, b), por(not_finite(a), not_finite(b)));
  }

 private:
  // Two barriers. The first hides how x was computed: from arithmetic Clang concludes that x is finite. The second
  // hides the mask: all ones are a NaN, and no function is supposed to return one. Both act on integers: under
  // -ffast-math Clang takes the floating-point result of a barrier for finite too.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE IntPacket magnitude(const Packet& x) {
    IntPacket bits = preinterpret<IntPacket>(x);
    pbarrier(bits);
    return pand(bits, pset1<IntPacket>(Bits::magnitude));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet mask(IntPacket test) {
    pbarrier(test);
    return preinterpret<Packet>(test);
  }
};
template <typename Packet>
struct pow_nan_impl<Packet, float> : pow_packet_nan_impl<Packet> {};
template <typename Packet>
struct pow_nan_impl<Packet, double> : pow_packet_nan_impl<Packet> {};
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_isnan(const Packet& x) {
  return pow_nan_impl<Packet>::run(x);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_lt_or_nan(const Packet& a, const Packet& b) {
  return pow_nan_impl<Packet>::lt_or_nan(a, b);
}
// NaN, for a value that is never infinite by IEEE arithmetic but may be so under -ffast-math.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_not_finite(const Packet& x) {
  return pow_nan_impl<Packet>::not_finite(x);
}
// Where a double word that is finite and nonzero for every finite nonzero base is not: the base is zero, infinite or
// NaN.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE std::enable_if_t<!is_scalar<Packet>::value, Packet> pow_nan_or_zero(
    const Packet& x) {
  return por(pow_not_finite(x), pcmp_eq(x, pzero(x)));
}
template <typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE std::enable_if_t<is_scalar<Scalar>::value, Scalar> pow_nan_or_zero(
    const Scalar& x) {
  return !pow_isfinite(x) || x == Scalar(0) ? Scalar(1) : Scalar(0);
}
// 1/x where x is zero, infinite or NaN. Division may be an estimate of the reciprocal and a Newton step, which make 1/0
// and 1/inf NaN.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE std::enable_if_t<!is_scalar<Packet>::value, Packet> pow_special_reciprocal(
    const Packet& x) {
  return pow_packet_nan_impl<Packet>::special_reciprocal(x);
}
template <typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE std::enable_if_t<is_scalar<Scalar>::value, Scalar> pow_special_reciprocal(
    const Scalar& x) {
  using Bits = pow_bits<Scalar>;
  const typename Bits::type bits = pow_exponent_bits(x);
  if ((bits & Bits::magnitude) == Bits::infinity)
    return numext::bit_cast<Scalar>(static_cast<typename Bits::type>(bits & ~Bits::magnitude));
  return Scalar(1) / x;
}
// Hides a mask, which is NaN where set, from the compiler: it may take "mask | result" for result.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_nan_mask(Packet mask) {
  EIGEN_FAST_MATH_CONSTANT_BARRIER(mask);
  return mask;
}
#else
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_isnan(const Packet& x) {
  return pisnan(x);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_lt_or_nan(const Packet& a, const Packet& b) {
  return pcmp_lt_or_nan(a, b);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_not_finite(const Packet& x) {
  return pisnan(x);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_nan_or_zero(const Packet& x) {
  return por(pisnan(x), pcmp_eq(x, pzero(x)));
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_special_reciprocal(const Packet& x) {
  return pdiv(pset1<Packet>(typename unpacket_traits<Packet>::type(1)), x);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_nan_mask(const Packet& mask) {
  return mask;
}
#endif
// Whether |x| is infinite, given |x|.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet pow_abs_isinf(const Packet& abs_x) {
#if EIGEN_POW_TEST_NAN_BITS
  return pandnot(pow_nan_impl<Packet>::not_finite(abs_x), pow_isnan(abs_x));
#else
  return pcmp_eq(abs_x, pinf<Packet>());
#endif
}

//----------------------------------------------------------------------
// Cubic Root Functions
//----------------------------------------------------------------------

// This function implements a single step of Halley's iteration for
// computing x = y^(1/3):
//   x_{k+1} = x_k - (x_k^3 - y) x_k / (2x_k^3 + y)
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet cbrt_halley_iteration_step(const Packet& x_k,
                                                                                      const Packet& y) {
  using Scalar = typename unpacket_traits<Packet>::type;
  Packet x_k_cb = pmul(x_k, pmul(x_k, x_k));
  Packet denom = pmadd(pset1<Packet>(Scalar(2)), x_k_cb, y);
  Packet num = psub(x_k_cb, y);
  Packet r = pdiv(num, denom);
  return pnmadd(x_k, r, x_k);
}

// The last Halley step, the only one whose rounding error reaches the result. Where pmadd is fused,
// x_k_sq + x_k_sq_lo = x_k^2 exactly and num = fl(fl(x_k_sq * x_k - y) + x_k_sq_lo * x_k) is within
// 2u |x_k^3 - y| + u^2 y of x_k^3 - y for the unit roundoff u; cbrt_halley_iteration_step loses up to 2u y to the
// two roundings of x_k^3. The result's relative error is then 2/3 e^3 for a relative error e in x_k, plus the
// rounding of the final pnmadd.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet cbrt_last_halley_iteration_step(const Packet& x_k,
                                                                                           const Packet& y) {
  EIGEN_IF_CONSTEXPR (is_fused_madd<Packet>::value) {
    using Scalar = typename unpacket_traits<Packet>::type;
    const Packet x_k_sq = pmul(x_k, x_k);
    const Packet x_k_sq_lo = pmsub(x_k, x_k, x_k_sq);
    const Packet x_k_cb = pmul(x_k_sq, x_k);
    const Packet denom = pmadd(pset1<Packet>(Scalar(2)), x_k_cb, y);
    const Packet num = pmadd(x_k_sq_lo, x_k, pmsub(x_k_sq, x_k, y));
    const Packet r = pdiv(num, denom);
    return pnmadd(x_k, r, x_k);
  } else {
    return cbrt_halley_iteration_step(x_k, y);
  }
}

// Returns y in [1/8, 1) and sets e_div3 such that |x|^(1/3) = y^(1/3) * 2^e_div3, given abs_x = |x|. Sets
// pass_through in the lanes where x is zero, infinite or NaN, whose cube root is x. In those lanes y and e_div3 are
// finite but meaningless.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet cbrt_decompose(const Packet& abs_x, Packet& e_div3,
                                                                          Packet& pass_through) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using ScalarUI = std::make_unsigned_t<typename make_integer<Scalar>::type>;
  static constexpr int kMantissaBits = numext::numeric_limits<Scalar>::digits - 1;
  static constexpr int kExponentBits = sizeof(Scalar) * CHAR_BIT - kMantissaBits - 1;
  static constexpr int kMaxBiasedExponent = (1 << kExponentBits) - 1;
  static constexpr int kExponentBias = kMaxBiasedExponent / 2;

  // |x| = s * 2^e with s in [0.5, 1). For a normal x with biased exponent E, s has the significand bits of x and
  // e = E - (kExponentBias - 1).
  Packet normalized = abs_x;
  Packet biased_exponent = pfrexp_generic_get_biased_exponent(abs_x);
  Packet exponent_offset = pset1<Packet>(Scalar(1 - kExponentBias));
  const Packet is_zero = pcmp_eq(abs_x, pzero(abs_x));
  const Packet is_not_finite = pcmp_eq(biased_exponent, pset1<Packet>(Scalar(kMaxBiasedExponent)));
  pass_through = por(is_zero, is_not_finite);

  // Subnormals are rare, so only a packet that holds one pays for scaling it: a subnormal times
  // 2^(kMantissaBits + 1) is normal.
  const Packet is_subnormal = pandnot(pcmp_eq(biased_exponent, pzero(abs_x)), is_zero);
  if (predux_any(is_subnormal)) {
    // The other lanes are scaled by 1, so that a large finite one does not overflow.
    const Packet scale =
        pselect(is_subnormal, pset1<Packet>(Scalar(ScalarUI(1) << (kMantissaBits + 1))), pset1<Packet>(Scalar(1)));
    normalized = pmul(abs_x, scale);
    biased_exponent = pfrexp_generic_get_biased_exponent(normalized);
    exponent_offset =
        pselect(is_subnormal, pset1<Packet>(Scalar(1 - kExponentBias - (kMantissaBits + 1))), exponent_offset);
  }
  const Packet e = padd(biased_exponent, exponent_offset);
  const Packet mantissa_mask = pset1frombits<Packet>((ScalarUI(1) << kMantissaBits) - 1);
  const Packet s = por(pand(normalized, mantissa_mask), pset1<Packet>(Scalar(0.5)));

  // e = 3 * e_div3 + e_mod3 with e_mod3 in {-2, -1, 0}, and y = s * 2^e_mod3.
  constexpr Scalar kOneThird = Scalar(1) / 3;
  e_div3 = pceil(pmul(e, pset1<Packet>(kOneThird)));
  const Packet e_mod3 = pnmadd(pset1<Packet>(Scalar(3)), e_div3, e);
  return pldexp_fast(s, e_mod3);
}

// Returns abs_root with the sign of x, or x itself where pass_through, as set by cbrt_decompose, says so.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet cbrt_special_cases_and_sign(const Packet& x,
                                                                                       const Packet& abs_root,
                                                                                       const Packet& pass_through) {
  const Packet root = por(pand(psignmask<Packet>(), x), abs_root);
  return pselect(pass_through, x, root);
}

// Generic implementation of cbrt(x) for float.
//
// The algorithm computes the cubic root of the input by first
// decomposing it into an exponent and significand
//   x = s * 2^e.
//
// We can then write the cube root as
//
//   x^(1/3) = 2^(e/3) * s^(1/3)
//           = 2^((3*e_div3 + e_mod3)/3) * s^(1/3)
//           = 2^(e_div3) * 2^(e_mod3/3) * s^(1/3)
//           = 2^(e_div3) * (s * 2^e_mod3)^(1/3)
//
// where e_div3 = ceil(e/3) and e_mod3 = e - 3*e_div3.
//
// The cube root of the second term y = (s * 2^e_mod3)^(1/3) is coarsely
// approximated using a quartic polynomial and subsequently refined using a
// single step of Halley's iteration, and finally the two terms are combined
// using pldexp_fast.
//
// Note: Many alternatives exist for implementing cbrt. See, for example,
// the excellent discussion in Kahan's note:
//   https://csclub.uwaterloo.ca/~pbarfuss/qbrt.pdf
// This particular implementation was found to be very fast and accurate
// among several alternatives tried, but is probably not "optimal" on all
// platforms.
//
// Measured over every float in [1/8, 1), the error is at most 0.58 ULP where
// pmadd is fused and 0.98 ULP elsewhere.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet pcbrt_float(const Packet& x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  static_assert(std::is_same<Scalar, float>::value, "Scalar type must be float");

  Packet e_div3, pass_through;
  const Packet y = cbrt_decompose(pabs(x), e_div3, pass_through);

  // Initial approximation with relative error <= 1.87e-3, which one Halley step reduces to 0.07 ULP. Sollya 8.0:
  //   fpminimax(x^(1/3), 4, [|single...|], [1/8; 1], relative, floating);
  constexpr float alpha[] = {-0.884942114353179931640625f, 2.4534566402435302734375f, -2.6808016300201416015625f,
                             1.7967746257781982421875f, 0.31364738941192626953125f};
  Packet r = ppolevl<Packet, 4>::run(y, alpha);

  // Take one step of Halley's iteration.
  r = cbrt_last_halley_iteration_step(r, y);

  // Finally multiply by 2^(e_div3)
  r = pldexp_fast(r, e_div3);
  return cbrt_special_cases_and_sign(x, r, pass_through);
}

// Generic implementation of cbrt(x) for double.
//
// The algorithm is identical to the one for float except that a different initial
// approximation is used for y^(1/3) and two Halley iteration steps are performed.
//
// Measured, the result is within 1 ULP of the correctly rounded one, and where
// pmadd is fused it is correctly rounded for all but about one input in a million.
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet pcbrt_double(const Packet& x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  static_assert(std::is_same<Scalar, double>::value, "Scalar type must be double");

  Packet e_div3, pass_through;
  const Packet y = cbrt_decompose(pabs(x), e_div3, pass_through);

  // Initial approximation with relative error <= 5.22e-3, which two Halley steps reduce to 6e-22. Sollya 8.0:
  //   fpminimax(x^(1/3), 3, [|double...|], [1/8; 1], relative, floating);
  constexpr double alpha[] = {
      0.59218535776880332210936330739059485495090484619140625, -1.3859252584188996859637654779362492263317108154296875,
      1.4581131468387165117661652402603067457675933837890625, 0.340841899750747245878557123432983644306659698486328125};
  Packet r = ppolevl<Packet, 3>::run(y, alpha);

  // Take two steps of Halley's iteration.
  r = cbrt_halley_iteration_step(r, y);
  r = cbrt_last_halley_iteration_step(r, y);

  // Finally multiply by 2^(e_div3).
  r = pldexp_fast(r, e_div3);
  return cbrt_special_cases_and_sign(x, r, pass_through);
}

//----------------------------------------------------------------------
// Power Functions (accurate_log2, generic_pow, unary_pow)
//----------------------------------------------------------------------

// This function computes log2(x) and returns the result as a double word.
template <typename Scalar>
struct accurate_log2 {
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void operator()(const Packet& x, Packet& log2_x_hi, Packet& log2_x_lo) const {
    log2_x_hi = plog2(x);
    log2_x_lo = pzero(x);
  }
};

// This specialization uses a more accurate algorithm to compute log2(x) for
// floats in [1/sqrt(2);sqrt(2)] with a relative accuracy of ~6.56508e-10.
// This additional accuracy is needed to counter the error-magnification
// inherent in multiplying by a potentially large exponent in pow(x,y).
// The minimax polynomial used was calculated using the Rminimax tool,
// see https://gitlab.inria.fr/sfilip/rminimax.
// Command line:
//   $ ratapprox --function="log2(1+x)/x"  --dom='[-0.2929,0.41422]'
//   --type=[10,0]
//       --numF="[D,D,SG]" --denF="[SG]" --log --dispCoeff="dec"
//
// The resulting implementation of pow(x,y) is accurate to 3 ulps.
template <>
struct accurate_log2<float> {
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void operator()(const Packet& z, Packet& log2_x_hi, Packet& log2_x_lo) const {
    // Split the two lowest order constant coefficient into double-word representation.
    constexpr double kC0 = 1.442695041742110273474963832995854318141937255859375e+00;
    constexpr float kC0_hi = static_cast<float>(kC0);
    constexpr float kC0_lo = static_cast<float>(kC0 - static_cast<double>(kC0_hi));
    const Packet c0_hi = pset1<Packet>(kC0_hi);
    const Packet c0_lo = pset1<Packet>(kC0_lo);

    constexpr double kC1 = -7.2134751588268664068692714863573201000690460205078125e-01;
    constexpr float kC1_hi = static_cast<float>(kC1);
    constexpr float kC1_lo = static_cast<float>(kC1 - static_cast<double>(kC1_hi));
    const Packet c1_hi = pset1<Packet>(kC1_hi);
    const Packet c1_lo = pset1<Packet>(kC1_lo);

    constexpr float c[] = {
        9.7010828554630279541015625e-02,  -1.6896486282348632812500000e-01, 1.7200836539268493652343750e-01,
        -1.7892272770404815673828125e-01, 2.0505344867706298828125000e-01,  -2.4046677350997924804687500e-01,
        2.8857553005218505859375000e-01,  -3.6067414283752441406250000e-01, 4.8089790344238281250000000e-01};

    // Evaluate the higher order terms in the polynomial using
    // standard arithmetic.
    const Packet one = pset1<Packet>(1.0f);
    const Packet x = psub(z, one);
    Packet p = ppolevl<Packet, 8>::run(x, c);
    // Evaluate the final two steps in Horner's rule using double-word
    // arithmetic.
    Packet p_hi, p_lo;
    twoprod(x, p, p_hi, p_lo);
    fast_twosum(c1_hi, c1_lo, p_hi, p_lo, p_hi, p_lo);
    twoprod(p_hi, p_lo, x, p_hi, p_lo);
    fast_twosum(c0_hi, c0_lo, p_hi, p_lo, p_hi, p_lo);
    // Multiply by x to recover log2(z).
    twoprod(p_hi, p_lo, x, log2_x_hi, log2_x_lo);
  }
};

// This specialization uses a more accurate algorithm to compute log2(x) for
// floats in [1/sqrt(2);sqrt(2)] with a relative accuracy of ~1.27e-18.
// This additional accuracy is needed to counter the error-magnification
// inherent in multiplying by a potentially large exponent in pow(x,y).
// The minimax polynomial used was calculated using the Sollya tool.
// See sollya.org.

template <>
struct accurate_log2<double> {
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void operator()(const Packet& x, Packet& log2_x_hi, Packet& log2_x_lo) const {
    // We use a transformation of variables:
    //    r = c * (x-1) / (x+1),
    // such that
    //    log2(x) = log2((1 + r/c) / (1 - r/c)) = f(r).
    // The function f(r) can be approximated well using an odd polynomial
    // of the form
    //   P(r) = ((Q(r^2) * r^2 + C) * r^2 + 1) * r,
    // For the implementation of log2<double> here, Q is of degree 6 with
    // coefficient represented in working precision (double), while C is a
    // constant represented in extra precision as a double word to achieve
    // full accuracy.
    //
    // The polynomial coefficients were computed by the Sollya script:
    //
    // c = 2 / log(2);
    // trans = c * (x-1)/(x+1);
    // itrans = (1+x/c)/(1-x/c);
    // interval=[trans(sqrt(0.5)); trans(sqrt(2))];
    // print(interval);
    // f = log2(itrans(x));
    // p=fpminimax(f,[|1,3,5,7,9,11,13,15,17|],[|1,DD,double...|],interval,relative,floating);
    const Packet q12 = pset1<Packet>(2.87074255468000586e-9);
    const Packet q10 = pset1<Packet>(2.38957980901884082e-8);
    const Packet q8 = pset1<Packet>(2.31032094540014656e-7);
    const Packet q6 = pset1<Packet>(2.27279857398537278e-6);
    const Packet q4 = pset1<Packet>(2.31271023278625638e-5);
    const Packet q2 = pset1<Packet>(2.47556738444535513e-4);
    const Packet q0 = pset1<Packet>(2.88543873228900172e-3);
    const Packet C_hi = pset1<Packet>(0.0400377511598501157);
    const Packet C_lo = pset1<Packet>(-4.77726582251425391e-19);
    const Packet one = pset1<Packet>(1.0);

    const Packet cst_2_log2e_hi = pset1<Packet>(2.88539008177792677);
    const Packet cst_2_log2e_lo = pset1<Packet>(4.07660016854549667e-17);
    // c * (x - 1)
    Packet t_hi, t_lo;
    // t = c * (x-1)
    twoprod(cst_2_log2e_hi, cst_2_log2e_lo, psub(x, one), t_hi, t_lo);
    // r = c * (x-1) / (x+1). x + 1 = s_hi + s_lo exactly (fast_twosum, as x < 2): rounding it would limit r, and with
    // it y * log2(x) in pow, to working precision. t / (s_hi + s_lo) = (t / s_hi) (1 - s_lo / s_hi) to relative u^2.
    Packet s_hi, s_lo;
    fast_twosum(one, x, s_hi, s_lo);
    Packet q_hi, q_lo;
    doubleword_div_fp(t_hi, t_lo, s_hi, q_hi, q_lo);
    Packet r_hi, r_lo;
    fast_twosum(q_hi, pnmadd(q_hi, pdiv(s_lo, s_hi), q_lo), r_hi, r_lo);

    // r2 = r * r
    Packet r2_hi, r2_lo;
    twoprod(r_hi, r_lo, r_hi, r_lo, r2_hi, r2_lo);
    // r4 = r2 * r2
    Packet r4_hi, r4_lo;
    twoprod(r2_hi, r2_lo, r2_hi, r2_lo, r4_hi, r4_lo);

    // Evaluate Q(r^2) in working precision. We evaluate it in two parts
    // (even and odd in r^2) to improve instruction level parallelism.
    Packet q_even = pmadd(q12, r4_hi, q8);
    Packet q_odd = pmadd(q10, r4_hi, q6);
    q_even = pmadd(q_even, r4_hi, q4);
    q_odd = pmadd(q_odd, r4_hi, q2);
    q_even = pmadd(q_even, r4_hi, q0);
    Packet q = pmadd(q_odd, r2_hi, q_even);

    // Now evaluate the low order terms of P(x) in double word precision.
    // In the following, due to the increasing magnitude of the coefficients
    // and r being constrained to [-0.5, 0.5] we can use fast_twosum instead
    // of the slower twosum.
    // Q(r^2) * r^2
    Packet p_hi, p_lo;
    twoprod(r2_hi, r2_lo, q, p_hi, p_lo);
    // Q(r^2) * r^2 + C
    Packet p1_hi, p1_lo;
    fast_twosum(C_hi, C_lo, p_hi, p_lo, p1_hi, p1_lo);
    // (Q(r^2) * r^2 + C) * r^2
    Packet p2_hi, p2_lo;
    twoprod(r2_hi, r2_lo, p1_hi, p1_lo, p2_hi, p2_lo);
    // ((Q(r^2) * r^2 + C) * r^2 + 1)
    Packet p3_hi, p3_lo;
    fast_twosum(one, p2_hi, p2_lo, p3_hi, p3_lo);

    // log2(x) ~= ((Q(r^2) * r^2 + C) * r^2 + 1) * r
    twoprod(p3_hi, p3_lo, r_hi, r_lo, log2_x_hi, log2_x_lo);
  }
};

// This function implements the non-trivial case of pow(x,y) where x is
// positive and y is (possibly) non-integer.
// Formally, pow(x,y) = exp2(y * log2(x)), where exp2(x) is shorthand for 2^x.
// TODO(rmlarsen): We should probably add this as a packet op 'ppow', to make it
// easier to specialize or turn off for specific types and/or backends.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet generic_pow_impl(const Packet& x, const Packet& y) {
  using Scalar = typename unpacket_traits<Packet>::type;
  // Split x into exponent e_x and mantissa m_x.
  Packet e_x;
  Packet m_x = pfrexp(x, e_x);

  // Adjust m_x to lie in [1/sqrt(2):sqrt(2)] to minimize absolute error in log2(m_x).
  constexpr Scalar sqrt_half = Scalar(0.70710678118654752440);
  const Packet m_x_scale_mask = pcmp_lt(m_x, pset1<Packet>(sqrt_half));
  m_x = pselect(m_x_scale_mask, pmul(pset1<Packet>(Scalar(2)), m_x), m_x);
  e_x = pselect(m_x_scale_mask, psub(e_x, pset1<Packet>(Scalar(1))), e_x);

  // Compute log2(m_x) with 6 extra bits of accuracy.
  Packet rx_hi, rx_lo;
  accurate_log2<Scalar>()(m_x, rx_hi, rx_lo);

  // Compute the two terms {y * e_x, y * r_x} in f = y * log2(x) with doubled
  // precision using double word arithmetic.
  Packet f1_hi, f1_lo, f2_hi, f2_lo;
  twoprod(e_x, y, f1_hi, f1_lo);
  twoprod(rx_hi, rx_lo, y, f2_hi, f2_lo);
  // Sum the two terms in f using double word arithmetic. We know
  // that |e_x| > |log2(m_x)|, except for the case where e_x==0.
  // This means that we can use fast_twosum(f1,f2).
  // In the case e_x == 0, e_x * y = f1 = 0, so we don't lose any
  // accuracy by violating the assumption of fast_twosum, because
  // it's a no-op.
  Packet f_hi, f_lo;
  fast_twosum(f1_hi, f1_lo, f2_hi, f2_lo, f_hi, f_lo);

  // Split f into integer and fractional parts.
  Packet n_z, r_z;
  absolute_split(f_hi, n_z, r_z);
  r_z = padd(r_z, f_lo);
  Packet n_r;
  absolute_split(r_z, n_r, r_z);
  n_z = padd(n_z, n_r);

  // We now have an accurate split of f = n_z + r_z and can compute
  //   x^y = 2**{n_z + r_z) = exp2(r_z) * 2**{n_z}.
  // Multiplication by the second factor can be done exactly using pldexp(), since
  // it is an integer power of 2.
  const Packet e_r = generic_exp2_reduced(r_z);

  // Since we know that e_r is in [1/sqrt(2); sqrt(2)], we can use the fast version
  // of pldexp to multiply by 2**{n_z} when |n_z| is sufficiently small.
  constexpr Scalar kPldExpThresh = std::numeric_limits<Scalar>::max_exponent - 2;
  const Packet pldexp_fast_unsafe = pcmp_lt(pset1<Packet>(kPldExpThresh), pabs(n_z));
  if (predux_any(pldexp_fast_unsafe)) {
    return pldexp(e_r, n_z);
  }
  return pldexp_fast(e_r, n_z);
}

// Whether pow_packet_result() below has a kernel for the packet type.
template <typename Packet>
struct has_pow_kernel : false_type {};

// Always fill result. Return true only when the binary caller can skip
// its special cases. The scalar-exponent caller handles them separately.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool pow_packet_result(Packet, Packet x_abs, Packet y, Packet& result) {
  result = generic_pow_impl(x_abs, y);
  return false;
}

#if defined(EIGEN_VECTORIZE_AVX2) && defined(EIGEN_VECTORIZE_FMA) && !defined(EIGEN_GPU_COMPILE_PHASE) && \
    (!defined(EIGEN_VECTORIZE_AVX512) || defined(EIGEN_VECTORIZE_AVX512DQ))
// Real AVX2 and AVX-512 FMA packets, round-to-nearest. double uses a
// compensated kernel, float an uncompensated one in double lanes. Both take
// m in [sqrt(1/2), sqrt(2)) and a series in q = (m-1)/(m+1), q^2 <= 0.0295.

// Round to the nearest integer in every rounding mode: the fraction must stay in [-1/2, 1/2].
EIGEN_STRONG_INLINE Packet4d pow_nearest(Packet4d x) {
  return _mm256_round_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
#ifdef EIGEN_VECTORIZE_AVX512
EIGEN_STRONG_INLINE Packet8d pow_nearest(Packet8d x) {
  return _mm512_roundscale_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
#endif

// With -ffast-math or /fp:fast the compiler may cancel the rounding errors recovered below, as in kh - (x + kh) = -x.
// Hide the rounded values from it there. Other builds need no barrier.
template <class P>
EIGEN_STRONG_INLINE void pow_keep_rounding(P& x) {
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
  pbarrier(x);
#else
  EIGEN_UNUSED_VARIABLE(x);
#endif
}

// fast_twosum() with the rounded values hidden: sum = a + b rounded, error = a + b - sum, |a| >= |b|.
template <class P>
EIGEN_STRONG_INLINE void pow_fast_twosum(P a, P b, P& sum, P& error) {
  pow_keep_rounding(a);
  sum = padd(a, b);
  pow_keep_rounding(sum);
  error = psub(a, sum);
  pow_keep_rounding(error);
  error = padd(error, b);
  pow_keep_rounding(error);
}

// twoprod() with the rounded product hidden: MSVC would fold a b - (a b) to 0 even in a fused instruction.
template <class P>
EIGEN_STRONG_INLINE void pow_twoprod(const P& a, const P& b, P& product, P& error) {
  product = pmul(a, b);
  pow_keep_rounding(product);
  error = pmsub(a, b, product);
}

// Return s and tail with s + tail = 2^(f + df), given v = f^2 and
// q = (2^f - 1 - f*ln(2))/f^2 - 1/4. Keep f^2/4 with the linear term.
// Recover the low words of both sums so rounding v and q affects only
// the smaller remainder.
template <class P>
EIGEN_STRONG_INLINE P pow_exp2_head(P f, P df, P v, P q, P kh, P kl, P& tail) {
  using T = typename unpacket_traits<P>::type;
  const P one = pset1<P>(T(1));
  const P quarter = pset1<P>(T(0.25));
  P k = pmadd(f, quarter, kh);
  pow_keep_rounding(k);
  const P ke = padd(kl, pmadd(f, quarter, psub(kh, k)));
  P s = pmadd(f, k, one);
  pow_keep_rounding(s);
  const P err = pmadd(f, ke, pmadd(f, k, psub(one, s)));
  tail = pmadd(v, q, pmadd(pmul(kh, df), s, err));
  return s;
}

// a + b rounded to odd: the last bit of an inexact sum is set, so that rounding it again to a coarser grid is right.
template <class P>
EIGEN_STRONG_INLINE P pow_add_odd(P a, P b) {
  using IntPacket = typename unpacket_traits<P>::integer_packet;
  P sum, error;
  twosum(a, b, sum, error);
  // Step back toward zero if the sum was rounded away from it, then set the last bit.
  const IntPacket exact = preinterpret<IntPacket>(pcmp_eq(error, pzero(error)));
  const IntPacket away = plogical_shift_right<63>(preinterpret<IntPacket>(pxor(error, sum)));
  const IntPacket odd = por(psub(preinterpret<IntPacket>(sum), away), pset1<IntPacket>(1));
  return pselect(preinterpret<P>(exact), sum, preinterpret<P>(odd));
}

// For subnormals, round s + tail directly on the final grid before
// scaling by 2^n. With emin the exponent of the smallest normal number,
// adding 2^(emin-n) makes the spacing equal to that of the result.
template <class P>
EIGEN_STRONG_INLINE P pow_round_subnormal(P s, P tail, P n) {
  using T = typename unpacket_traits<P>::type;
  using L = std::numeric_limits<T>;
  const P emin = pset1<P>(T(L::min_exponent - 1));
  const P value = padd(s, tail);
  const P one = pset1<P>(T(1));
  const P tiny = por(pcmp_lt(n, emin), pand(pcmp_eq(n, emin), pcmp_lt(value, one)));
  if (!predux_any(tiny)) return value;
  // At shift digits + 1 even the largest reduced value rounds to zero.
  const P shift = pselect(tiny, pmin(psub(emin, n), pset1<P>(T(L::digits + 1))), pzero(n));
  const P bias = pldexp_fast(one, shift);
  // bias >= s on the selected lanes. Preserve the low word of the sum.
  P high = padd(bias, s);
  pbarrier(high);
  const P residual = padd(psub(bias, high), s);
  P rounded = padd(high, pow_add_odd(residual, tail));
  pbarrier(rounded);
  // Rounding down, a zero difference is negative.
  return pselect(tiny, pabs(psub(rounded, bias)), value);
}

// scripts/generate_pow_coefficients.py reproduces the coefficients of this and of pow_float_result.
struct pow_double_kernel {
  template <class P>
  static EIGEN_STRONG_INLINE void log2(P m, P& hi, P& lo) {
    P kh = pset1<P>(2.8853900817779268), kl = pset1<P>(4.0710547481862066e-17);
    P ch = pset1<P>(0.96179669392597555), cl = pset1<P>(5.0577616648125907e-17);
    P one = pset1<P>(1);
    P z = psub(m, one), inv = pdiv(one, padd(m, one));
    P rh = pmul(z, inv);
    pow_keep_rounding(rh);
    // z - (2 + z)*rh retains the rounding error of the denominator.
    P rem = pnmadd(padd(one, one), rh, z);
    pow_keep_rounding(rem);
    rem = pnmadd(rh, z, rem);
    P rl = pmul(inv, rem);
    P t, te;
    pow_twoprod(rh, rh, t, te);
    te = pmadd(padd(rh, rh), rl, te);
    P v = pmul(t, t);
    // log2(x) = r (2 + 2 t / 3 + t^2 L(t)) / ln(2). L has degree seven and interpolates the series at the
    // Chebyshev nodes of [0, 0.0295]: relative error 8.5e-22.
    // A large exponent amplifies the error in the quintic coefficient.
    // Keep the residual of the last multiply-add in the low word.
    const P tail = pmadd(
        t,
        pmadd(v, pmadd(v, pset1<P>(0.16888171062088797), pset1<P>(0.22195278612161717)), pset1<P>(0.32059889796705276)),
        pmadd(v,
              pmadd(v, pmadd(v, pset1<P>(0.16916711992305461), pset1<P>(0.19238069987559839)),
                    pset1<P>(0.26230819149123202)),
              pset1<P>(0.41219858311114405)));
    const P c5 = pset1<P>(0.57707801635558531);
    P q = pmadd(t, tail, c5);
    pow_keep_rounding(q);
    P qe = padd(pset1<P>(4.9869360277754857e-17), pmadd(t, tail, psub(c5, q)));
    P a = pmadd(t, q, ch);
    pow_keep_rounding(a);
    P ae = pmadd(t, qe, padd(cl, pmadd(t, q, psub(ch, a))));
    P h = pmadd(t, a, kh);
    pow_keep_rounding(h);
    P l = pmadd(t, a, psub(kh, h));
    // t + te approximates the square of the quotient. The first-order
    // correction of t*(ch + t*q(t)) needs both occurrences of t.
    l = pmadd(te, pmadd(t, q, a), pmadd(t, ae, padd(l, kl)));
    pow_twoprod(h, rh, hi, lo);
    lo = pmadd(h, rl, pmadd(l, rh, lo));
  }
  template <class P>
  static EIGEN_STRONG_INLINE P exp2(P f, P df, P& tail) {
    P kh = pset1<P>(0.69314718055994529), kl = pset1<P>(2.3190468138462996e-17);
    P v = pmul(f, f);
    // With u = f + f^2 A(f), use a quintic in u for
    // (2^f - 1 - f*ln(2))/f^2 - 1/4 on [-1/2, 1/2].
    // The two leading coefficients are fixed before fitting the others. Minimax fit with the weight f^2 / 2^f:
    // relative error 1.6e-20 of 2^f.
    P inner = pmadd(f, pset1<P>(5.7783696980389445e-06), pset1<P>(0.00022446087786081668));
    inner = pmadd(f, inner, pset1<P>(0.0043343829789641323));
    inner = pmadd(f, inner, pset1<P>(0.068410913274930513));
    const P u = pmadd(v, inner, f);
    P q = pmadd(u, pset1<P>(1.6799041143089322e-08), pset1<P>(3.0553020090110286e-06));
    q = pmadd(u, q, pset1<P>(0.00029633410494118593));
    q = pmadd(u, q, pset1<P>(0.0058210423433570184));
    q = pmadd(u, q, pset1<P>(0.055504108664821583));
    q = pmadd(u, q, pset1<P>(-0.0097734930408992868));
    return pow_exp2_head(f, df, v, q, kh, kl, tail);
  }
};

// Split positive finite x = 2^e m. Double lanes only.
template <class P>
EIGEN_STRONG_INLINE P pow_extract(P x, bool normal_lanes, P& e) {
  using IntPacket = typename unpacket_traits<P>::integer_packet;
  using IntScalar = typename unpacket_traits<IntPacket>::type;
  constexpr IntScalar unit = IntScalar(1) << 52;
  constexpr IntScalar cut = IntScalar(0x3fe6a09e667f3bcdLL);
  IntPacket normal = preinterpret<IntPacket>(x);
  P adjust = pset1<P>(1023.0);
  if (!normal_lanes) {
    const IntPacket raw = preinterpret<IntPacket>(pabs(x));
    const IntPacket tiny = pcmp_lt(raw, pset1<IntPacket>(unit));
    normal = raw;
    if (predux_any(preinterpret<P>(tiny))) {
      // Normalize a subnormal with fraction j as (1+j*2^-52)-1.
      // The caller handles zero and non-finite inputs.
      const P one = pset1<P>(1.0);
      P v = preinterpret<P>(por(pand(raw, pset1<IntPacket>(unit - 1)), preinterpret<IntPacket>(one)));
      normal = pselect(tiny, preinterpret<IntPacket>(psub(v, one)), raw);
      adjust = pselect(preinterpret<P>(tiny), pset1<P>(2045.0), adjust);
    }
  }
  // A carry at sqrt(1/2) chooses the octave without a floating point comparison.
  const IntPacket shifted = padd(normal, pset1<IntPacket>(1023 * unit - cut));
  // Or the index into the low bits of 2^52 to convert it.
  const P big = pset1<P>(4503599627370496.0);
  const IntPacket index = plogical_shift_right<52>(shifted);
  e = psub(preinterpret<P>(por(index, preinterpret<IntPacket>(big))), padd(big, adjust));
  return preinterpret<P>(padd(pand(shifted, pset1<IntPacket>(unit - 1)), pset1<IntPacket>(cut)));
}

// Every x is positive, normal and finite, and no y is 1. A masked move being cheap, AVX-512 lets y = 1 pass.
template <class P>
EIGEN_STRONG_INLINE bool pow_all_normal(P x, P y) {
  using L = numext::numeric_limits<typename unpacket_traits<P>::type>;
  return !predux_any(por(por(pow_lt_or_nan(x, pset1<P>((L::min)())), pow_lt_or_nan(pset1<P>((L::max)()), x)),
                         pcmp_eq(y, pset1<P>(1.0))));
}
// Keep the special cases in the caller unless x is positive and finite
// and y is small enough that no intermediate can overflow.
template <class P>
EIGEN_STRONG_INLINE bool pow_regular(P x, P y) {
  using T = typename unpacket_traits<P>::type;
  const P safe = pset1<P>(sizeof(T) == 4 ? T(1073741824) : T(1152921504606846976.0));
  return !predux_any(por(por(pcmp_le(x, pzero(x)), pow_lt_or_nan(pset1<P>((numext::numeric_limits<T>::max)()), x)),
                         pow_lt_or_nan(safe, pabs(y))));
}
// Split hi into an integer n and a fraction. Return whether every lane
// has |n| <= 1021, so 2^n times a value near one is normal.
template <class P>
EIGEN_STRONG_INLINE bool pow_split(P hi, P& n, P& r) {
  n = pow_nearest(hi);
  r = psub(hi, n);
  return !predux_any(pow_lt_or_nan(pset1<P>(1021.0), pabs(n)));
}
template <class P>
EIGEN_STRONG_INLINE P pow_scale_normal(P v, P n) {
  using IntPacket = typename unpacket_traits<P>::integer_packet;
  // Adding 1.5 * 2^52 leaves n in the low bits.
  const IntPacket encoded = preinterpret<IntPacket>(padd(n, pset1<P>(6755399441055744.0)));
  return preinterpret<P>(padd(preinterpret<IntPacket>(v), plogical_shift_left<52>(encoded)));
}
#ifdef EIGEN_VECTORIZE_AVX512
// The class mask excludes everything but positive normal numbers.
EIGEN_STRONG_INLINE bool pow_all_normal(Packet8d x, Packet8d) { return _mm512_fpclass_pd_mask(x, 0xff) == 0; }
EIGEN_STRONG_INLINE bool pow_split(Packet8d hi, Packet8d& n, Packet8d& r) {
  n = pow_nearest(hi);
  r = _mm512_reduce_pd(hi, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#if EIGEN_POW_TEST_NAN_BITS
  return (_mm512_cmp_pd_mask(pabs(n), pset1<Packet8d>(1021.0), _CMP_NLE_UQ) | _mm512_fpclass_pd_mask(hi, 0x99)) == 0;
#else
  return _mm512_cmp_pd_mask(pabs(n), pset1<Packet8d>(1021.0), _CMP_NLE_UQ) == 0;
#endif
}
EIGEN_STRONG_INLINE Packet8d pow_scale_normal(Packet8d v, Packet8d n) { return pldexp_fast(v, n); }
#endif

// Unless x is a power of 2, which the kernels get right anyway, x^y can be a number of the result type or lie halfway
// between two of them only if y = k 2^-m > 0 with a small odd k and x is a 2^m-th power. All bits are set where the
// last y_bits bits of y, its sign bit and the last x_bits bits of x are zero.
template <int x_bits, int y_bits>
EIGEN_STRONG_INLINE Packet4l pow_is_short(Packet4d x, Packet4d y) {
  const int64_t y_mask = numext::numeric_limits<int64_t>::lowest() | ((int64_t(1) << y_bits) - 1);
  Packet4l low = pand(preinterpret<Packet4l>(y), pset1<Packet4l>(y_mask));
  if (x_bits > 0) low = por(low, pand(preinterpret<Packet4l>(x), pset1<Packet4l>((int64_t(1) << x_bits) - 1)));
  return pcmp_eq(low, pzero(low));
}
// If the power can be exact or a tie, round the tail to a multiple of 2^-57, which is coarser than twice the error of
// the kernel. The sum of head and tail is then exact and rounds as x^y itself does.
EIGEN_STRONG_INLINE Packet4d pow_round_tail(Packet4d x, Packet4d y, Packet4d tail) {
  // 1.5 * 2^-5, whose last bit is 2^-57.
  const Packet4d grid = pand(preinterpret<Packet4d>(pow_is_short<9, 47>(x, y)), pset1<Packet4d>(0.046875));
  Packet4d sum = padd(tail, grid);
  pbarrier(sum);
  sum = psub(sum, grid);
  pow_keep_rounding(sum);
  return sum;
}
// 1 + f s for a float result. If the power can be exact or a tie, it is a multiple of 2^-38: round to one. For any
// other y rounding twice would only add errors, the worst of them at the ends of the range.
EIGEN_STRONG_INLINE Packet4d pow_float_head(Packet4d f, Packet4d s, Packet4d x, Packet4d y) {
  // 1.5 * 2^14, whose last bit is 2^-38.
  const Packet4d grid = pand(preinterpret<Packet4d>(pow_is_short<0, 49>(x, y)), pset1<Packet4d>(24576.0));
  Packet4d sum = pmadd(f, s, padd(pset1<Packet4d>(1.0), grid));
  pbarrier(sum);
  return psub(sum, grid);
}
#ifdef EIGEN_VECTORIZE_AVX512
template <int x_bits, int y_bits>
EIGEN_STRONG_INLINE __mmask8 pow_is_short(Packet8d x, Packet8d y) {
  const int64_t y_mask = numext::numeric_limits<int64_t>::lowest() | ((int64_t(1) << y_bits) - 1);
  const __mmask8 y_short = _mm512_testn_epi64_mask(_mm512_castpd_si512(y), _mm512_set1_epi64(y_mask));
  if (x_bits == 0) return y_short;
  return _mm512_mask_testn_epi64_mask(y_short, _mm512_castpd_si512(x), _mm512_set1_epi64((int64_t(1) << x_bits) - 1));
}
// The rounding mode in the instruction makes this work in the directed rounding modes too, and keeps -ffast-math from
// simplifying the sums.
EIGEN_STRONG_INLINE Packet8d pow_round_tail(Packet8d x, Packet8d y, Packet8d tail) {
  const Packet8d grid = pset1<Packet8d>(0.046875);
  const __mmask8 is_short = pow_is_short<9, 47>(x, y);
  const Packet8d sum = _mm512_add_round_pd(tail, grid, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  return _mm512_mask_sub_round_pd(tail, is_short, sum, grid, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
EIGEN_STRONG_INLINE Packet8d pow_float_head(Packet8d f, Packet8d s, Packet8d x, Packet8d y) {
  const Packet8d grid = _mm512_maskz_mov_pd(pow_is_short<0, 49>(x, y), pset1<Packet8d>(24576.0));
  const Packet8d bias = padd(pset1<Packet8d>(1.0), grid);
  const Packet8d sum = _mm512_fmadd_round_pd(f, s, bias, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  return _mm512_sub_round_pd(sum, grid, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
#endif

// Finish packets holding a subnormal, overflowing or saturated result.
// This path is cold on ordinary inputs.
template <class P>
EIGEN_DONT_INLINE P pow_finish_extreme(P hi, P lo, P x, P y) {
  using IntPacket = typename unpacket_traits<P>::integer_packet;
  const P n = pow_nearest(hi);
  const P r = psub(hi, n);
  // When the order guarantees saturation, the low word can itself be
  // large. Scale 1 instead of evaluating the polynomial out of range.
  const P keep = pcmp_le(pabs(n), pset1<P>(1077.0));
  P f, df, tail;
  pow_fast_twosum(r, lo, f, df);
  const P s = pow_double_kernel::exp2(pand(keep, f), pand(keep, df), tail);
  const P v = pow_round_subnormal(s, pow_round_tail(x, y, tail), n);
  // Clamp above overflow and below the smallest half-subnormal.
  // Split n+2*1023 into two biased exponents of normal powers of two.
  const P bounded = pmax(pmin(n, pset1<P>(1025.0)), pset1<P>(-1076.0));
  const IntPacket total = preinterpret<IntPacket>(padd(bounded, pset1<P>(6755399441055744.0 + 2046.0)));
  const IntPacket h = plogical_shift_right<1>(total);
  const IntPacket l = psub(total, h);
  P tmp = pmul(v, preinterpret<P>(plogical_shift_left<52>(h)));
  pbarrier(tmp);
  return pmul(tmp, preinterpret<P>(plogical_shift_left<52>(l)));
}

#ifdef EIGEN_VECTORIZE_AVX512
// VSCALEF saturates by itself, so only subnormal lanes need the final
// rounding. Lanes whose order alone guarantees saturation are cleared: their
// low word can be large, and scaling 1 is correct there.
inline EIGEN_DONT_INLINE Packet8d pow_finish_extreme(Packet8d hi, Packet8d lo, Packet8d x, Packet8d y) {
  const Packet8d one = pset1<Packet8d>(1);
  const Packet8d emin = pset1<Packet8d>(-1022.0);
  // Below 2^-1077 everything is rounded to 0 like a subnormal result. Left to VSCALEF it would take a microcode assist.
  const Packet8d order_hi = pow_nearest(hi);
  const __mmask8 keep = _mm512_cmp_pd_mask(pabs(order_hi), pset1<Packet8d>(1077.0), _CMP_LE_OQ);
  const Packet8d n = pmax(order_hi, pset1<Packet8d>(-1077.0));
  const Packet8d r = _mm512_maskz_sub_pd(keep, hi, n);
  lo = _mm512_maskz_mov_pd(keep, lo);
  Packet8d f, df, tail;
  pow_fast_twosum(r, lo, f, df);
  const Packet8d s = pow_double_kernel::exp2(f, df, tail);
  tail = pow_round_tail(x, y, tail);
  // As in pow_round_subnormal, but a zero bias leaves normal lanes alone.
  const Packet8d order = padd(n, Packet8d(_mm512_getexp_pd(padd(s, tail))));
  const __mmask8 tiny = _mm512_cmp_pd_mask(order, emin, _CMP_LT_OQ);
  if (tiny == 0) return pldexp_fast(Packet8d(padd(s, tail)), n);
  const Packet8d bias = _mm512_maskz_scalef_pd(tiny, one, psub(emin, n));
  Packet8d high = padd(bias, s);
  pbarrier(high);
  const Packet8d residual = padd(psub(bias, high), s);
  Packet8d rounded = padd(high, pow_add_odd(residual, tail));
  pbarrier(rounded);
  // Rounding down, a zero difference is negative.
  return pldexp_fast(Packet8d(pabs(psub(rounded, bias))), n);
}
#endif

// Given result = |x|^y with |x| finite and nonzero and y finite, apply the
// rules for x < 0: NaN unless y is an integer, negated if y is odd.
template <class P>
EIGEN_STRONG_INLINE P pow_negative_base(P x, P y, P result) {
  using T = typename unpacket_traits<P>::type;
  const P negative = pcmp_lt(x, pzero(x));
  const P half = pmul(y, pset1<P>(T(0.5)));
  const P not_int = pandnot(negative, pcmp_eq(print(y), y));
  const P odd = pandnot(negative, pcmp_eq(print(half), half));
  return por(pow_nan_mask(not_int), pxor(result, pand(odd, pset1<P>(T(-0.0)))));
}

template <class P>
EIGEN_STRONG_INLINE bool pow_double_result(P x, P y, P& result) {
  const bool normal = pow_all_normal(x, y);
  P e, h, l, p, q, hi, lo;
  const P m = pow_extract(x, normal, e);
  pow_double_kernel::log2(m, h, l);
  pow_fast_twosum(e, h, p, q);
  pow_twoprod(p, y, hi, lo);
  lo = pmadd(padd(q, l), y, lo);
  P n, r;
  if (EIGEN_PREDICT_TRUE(pow_split(hi, n, r))) {
    // df approximates the low word lost when adding the product residual.
    P f, df, tail;
    pow_fast_twosum(r, lo, f, df);
    const P s = pow_double_kernel::exp2(f, df, tail);
    tail = pow_round_tail(x, y, tail);
    result = pow_scale_normal(padd(s, tail), n);
    // x^1 is x in every rounding mode, also where x is subnormal and such results are flushed to zero.
    if (unpacket_traits<P>::size == 8 || !normal) result = pselect(pcmp_eq(y, pset1<P>(1.0)), x, result);
    // pow_split has rejected NaN and infinite y.
    if (normal) return true;
  } else {
    result = pselect(pcmp_eq(y, pset1<P>(1.0)), x, pow_finish_extreme(hi, lo, x, y));
  }
  return pow_regular(x, y);
}

// float: evaluate in double lanes, which needs no compensation. The only
// rounding that matters is the final conversion, and it handles subnormal
// and overflowing results as well. The two halves are interleaved by hand:
// one after the other they do not fit the scheduler window together, and
// not every compiler reorders them.
template <class P>
EIGEN_STRONG_INLINE void pow_fraction(P p, P& n, P& f) {
  // Beyond +-200 the result saturates. A NaN product is kept.
  p = pmax(pmin(p, pset1<P>(200.0)), pset1<P>(-200.0));
  n = pow_nearest(p);
  f = psub(p, n);
}
EIGEN_STRONG_INLINE Packet4d pow_upper(Packet8f x) { return _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)); }
#ifdef EIGEN_VECTORIZE_AVX512
// VSCALEF saturates by itself, but takes a microcode assist to return a subnormal double or 0.
EIGEN_STRONG_INLINE void pow_fraction(Packet8d p, Packet8d& n, Packet8d& f) {
  n = pmax(pow_nearest(p), pset1<Packet8d>(-200.0));
  f = _mm512_reduce_pd(p, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
EIGEN_STRONG_INLINE Packet8d pow_upper(Packet16f x) { return _mm512_cvtps_pd(_mm512_extractf32x8_ps(x, 1)); }
#endif
// Where x is not positive, normal and finite, or y is not finite, or y is 1.
template <class F>
EIGEN_STRONG_INLINE F pow_float_special(F x, F y) {
  const F largest = pset1<F>((numext::numeric_limits<float>::max)());
  return por(por(pcmp_lt(x, pset1<F>((numext::numeric_limits<float>::min)())), pow_lt_or_nan(largest, x)),
             por(pow_lt_or_nan(largest, F(pabs(y))), pcmp_eq(y, pset1<F>(1.0f))));
}
EIGEN_STRONG_INLINE bool pow_any(Packet8f mask) { return _mm256_movemask_ps(mask) != 0; }
#ifdef EIGEN_VECTORIZE_AVX512
// With this instruction set x^1 is exact without help.
EIGEN_STRONG_INLINE __mmask16 pow_float_special(Packet16f x, Packet16f y) {
  return _mm512_fpclass_ps_mask(x, 0xff) | _mm512_fpclass_ps_mask(y, 0x99);
}
EIGEN_STRONG_INLINE bool pow_any(__mmask16 mask) { return mask != 0; }
#endif
template <class P, class F>
EIGEN_STRONG_INLINE bool pow_float_result(F x, F x_abs, F y, F& result) {
  const P one = pset1<P>(1.0);
  P e0, e1;
  // log2(x) = e + r L(r^2), fit L(t) on [0, (3 - 2*sqrt(2))^2] with a degree-six polynomial: relative error 2.1e-16.
  const P m0 = pow_extract(pcast<F, P>(x_abs), true, e0);
  const P m1 = pow_extract(pow_upper(x_abs), true, e1);
  const P r0 = pdiv(psub(m0, one), padd(m0, one));
  const P r1 = pdiv(psub(m1, one), padd(m1, one));
  const P t0 = pmul(r0, r0), t1 = pmul(r1, r1);
  const P u0 = pmul(t0, t0), u1 = pmul(t1, t1);
  P l0 = pset1<P>(0.24292900478716703), l1 = pset1<P>(0.24292900478716703);
  l0 = pmadd(u0, l0, pmadd(t0, pset1<P>(0.26144310911296753), pset1<P>(0.3206164258672432)));
  l1 = pmadd(u1, l1, pmadd(t1, pset1<P>(0.26144310911296753), pset1<P>(0.3206164258672432)));
  l0 = pmadd(u0, l0, pmadd(t0, pset1<P>(0.41219840147275355), pset1<P>(0.5770780172502956)));
  l1 = pmadd(u1, l1, pmadd(t1, pset1<P>(0.41219840147275355), pset1<P>(0.5770780172502956)));
  l0 = pmadd(u0, l0, pmadd(t0, pset1<P>(0.9617966939243245), pset1<P>(2.885390081777927)));
  l1 = pmadd(u1, l1, pmadd(t1, pset1<P>(0.9617966939243245), pset1<P>(2.885390081777927)));
  l0 = pmadd(r0, l0, e0);
  l1 = pmadd(r1, l1, e1);
  P n0, n1, f0, f1;
  const P y0 = pcast<F, P>(y), y1 = pow_upper(y);
  pow_fraction(P(pmul(l0, y0)), n0, f0);
  pow_fraction(P(pmul(l1, y1)), n1, f1);
  // Fit (2^f - 1) / f on [-1/2, 1/2] with degree seven: relative error 4.5e-12. The final FMA gives exactly 1 at zero.
  const P g0 = pmul(f0, f0), g1 = pmul(f1, f1);
  P s0, s1;
  s0 = pmadd(f0, pset1<P>(1.3215478447987096e-06), pset1<P>(1.5303609894321277e-05));
  s1 = pmadd(f1, pset1<P>(1.3215478447987096e-06), pset1<P>(1.5303609894321277e-05));
  s0 = pmadd(g0, s0, pmadd(f0, pset1<P>(0.0001540362958549824), pset1<P>(0.0013333478813977334)));
  s1 = pmadd(g1, s1, pmadd(f1, pset1<P>(0.0001540362958549824), pset1<P>(0.0013333478813977334)));
  s0 = pmadd(g0, s0, pmadd(f0, pset1<P>(0.00961812894253127), pset1<P>(0.05550410906007356)));
  s1 = pmadd(g1, s1, pmadd(f1, pset1<P>(0.00961812894253127), pset1<P>(0.05550410906007356)));
  s0 = pmadd(g0, s0, pmadd(f0, pset1<P>(0.24022650696489173), pset1<P>(0.6931471805568764)));
  s1 = pmadd(g1, s1, pmadd(f1, pset1<P>(0.24022650696489173), pset1<P>(0.6931471805568764)));
  result = pcast<P, F>(pow_scale_normal(pow_float_head(f0, s0, m0, y0), n0),
                       pow_scale_normal(pow_float_head(f1, s1, m1, y1), n1));
  if (EIGEN_PREDICT_TRUE(!pow_any(pow_float_special(x, y)))) return true;
  if (!pow_regular(x_abs, y)) return false;
  // x^1 is exact above, but where subnormal results are flushed to zero it still has to be x.
  result = pselect(pcmp_eq(y, pset1<F>(1.0f)), x, pow_negative_base(x, y, result));
  return true;
}
template <>
struct has_pow_kernel<Packet8f> : true_type {};
template <>
struct has_pow_kernel<Packet4d> : true_type {};
EIGEN_STRONG_INLINE bool pow_packet_result(Packet8f x, Packet8f x_abs, Packet8f y, Packet8f& out) {
  return pow_float_result<Packet4d>(x, x_abs, y, out);
}
EIGEN_STRONG_INLINE bool pow_packet_result(Packet4d x, Packet4d, Packet4d y, Packet4d& out) {
  return pow_double_result(x, y, out);
}
#ifdef EIGEN_VECTORIZE_AVX512
template <>
struct has_pow_kernel<Packet16f> : true_type {};
template <>
struct has_pow_kernel<Packet8d> : true_type {};
EIGEN_STRONG_INLINE bool pow_packet_result(Packet16f x, Packet16f x_abs, Packet16f y, Packet16f& out) {
  return pow_float_result<Packet8d>(x, x_abs, y, out);
}
EIGEN_STRONG_INLINE bool pow_packet_result(Packet8d x, Packet8d, Packet8d y, Packet8d& out) {
  return pow_double_result(x, y, out);
}
#endif
#endif

// Generic implementation of pow(x,y).
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::enable_if_t<!is_scalar<Packet>::value, Packet> generic_pow(const Packet& x,
                                                                                                      const Packet& y) {
  using Scalar = typename unpacket_traits<Packet>::type;

  const Packet cst_inf = pinf<Packet>();
  const Packet cst_zero = pset1<Packet>(Scalar(0));
  const Packet cst_one = pset1<Packet>(Scalar(1));

  const Packet x_abs = pabs(x);
  Packet result;
  if (pow_packet_result(x, x_abs, y, result)) return result;

  // In the following we enforce the special case handling prescribed in
  // https://en.cppreference.com/w/cpp/numeric/math/pow.

  // Predicates for sign and magnitude of x.
  const Packet x_is_negative = pcmp_lt(x, cst_zero);
  const Packet x_is_zero = pcmp_eq(x, cst_zero);
  const Packet x_is_one = pcmp_eq(x, cst_one);
  const Packet x_has_signbit = psignbit(x);
  const Packet x_abs_gt_one = pcmp_lt(cst_one, x_abs);
  const Packet x_abs_is_inf = pow_abs_isinf(x_abs);

  // Predicates for sign and magnitude of y.
  const Packet y_abs = pabs(y);
  const Packet y_abs_is_inf = pow_abs_isinf(y_abs);
  const Packet y_is_negative = pcmp_lt(y, cst_zero);
  const Packet y_is_zero = pcmp_eq(y, cst_zero);
  const Packet y_is_one = pcmp_eq(y, cst_one);
  // Predicates for whether y is integer and odd/even.
  const Packet y_is_int = pandnot(pcmp_eq(pfloor(y), y), y_abs_is_inf);
  const Packet y_div_2 = pmul(y, pset1<Packet>(Scalar(0.5)));
  // Not pround: it adds almost 1/2, which moves a large integer in the directed rounding modes.
  const Packet y_is_even = pcmp_eq(pfloor(y_div_2), y_div_2);
  const Packet y_is_odd_int = pandnot(y_is_int, y_is_even);
  // From this |y| on, x^y is 0 or inf for every |x| != 1. The |x| nearest 1 is 1 - eps/2, with |log(x)| > eps/2,
  // and |y| eps/2 >= (digits - min_exponent + 1) ln(2) takes x^y below half the smallest subnormal or past the
  // largest finite value.
  constexpr Scalar huge_exponent =
      Scalar(2 * (numext::numeric_limits<Scalar>::digits - numext::numeric_limits<Scalar>::min_exponent + 1)) *
      Scalar(EIGEN_LN2) / NumTraits<Scalar>::epsilon();
  const Packet y_abs_is_huge = pcmp_le(pset1<Packet>(huge_exponent), y_abs);

  // *  pow(base, exp) returns NaN if base is finite and negative
  //    and exp is finite and non-integer.
  // A packet comparison mask is all ones, a NaN bit pattern, so por selects NaN and pand selects a constant
  // against zero. Scalar masks hold the value one instead, but this overload takes packets only.
  result = por(pow_nan_mask(Packet(pandnot(x_is_negative, y_is_int))), result);

  // * pow(±0, exp), where exp is negative, finite, and is an even integer or
  // a non-integer, returns +∞
  // * pow(±0, exp), where exp is positive non-integer or a positive even
  // integer, returns +0
  // * pow(+0, exp), where exp is a negative odd integer, returns +∞
  // * pow(-0, exp), where exp is a negative odd integer, returns -∞
  // * pow(+0, exp), where exp is a positive odd integer, returns +0
  // * pow(-0, exp), where exp is a positive odd integer, returns -0
  // Sign is flipped by the rule below.
  result = pselect(x_is_zero, pand(y_is_negative, cst_inf), result);

  // pow(base, exp) returns -pow(abs(base), exp) if base has the sign bit set,
  // and exp is an odd integer exponent.
  result = pselect(pand(x_has_signbit, y_is_odd_int), pnegate(result), result);

  // * pow(base, -∞) returns +∞ for any |base|<1
  // * pow(base, -∞) returns +0 for any |base|>1
  // * pow(base, +∞) returns +0 for any |base|<1
  // * pow(base, +∞) returns +∞ for any |base|>1
  // * pow(±0, -∞) returns +∞
  // * pow(-1, +-∞) = 1
  Packet inf_y_val = pand(pxor(y_is_negative, x_abs_gt_one), cst_inf);
  inf_y_val = pselect(pcmp_eq(x, pset1<Packet>(Scalar(-1.0))), cst_one, inf_y_val);
  result = pselect(y_abs_is_huge, inf_y_val, result);

  // * pow(+∞, exp) returns +0 for any negative exp
  // * pow(+∞, exp) returns +∞ for any positive exp
  // * pow(-∞, exp) returns -0 if exp is a negative odd integer.
  // * pow(-∞, exp) returns +0 if exp is a negative non-integer or negative
  //     even integer.
  // * pow(-∞, exp) returns -∞ if exp is a positive odd integer.
  // * pow(-∞, exp) returns +∞ if exp is a positive non-integer or positive
  //     even integer.
  auto x_pos_inf_value = pandnot(cst_inf, y_is_negative);
  auto x_neg_inf_value = pselect(y_is_odd_int, pnegate(x_pos_inf_value), x_pos_inf_value);
  result = pselect(x_abs_is_inf, pselect(x_is_negative, x_neg_inf_value, x_pos_inf_value), result);

  // All cases of NaN inputs return NaN, except the two below.
  result = por(pow_nan_mask(Packet(por(pow_isnan(x), pow_isnan(y)))), result);

  // * pow(base, 1) returns base.
  // * pow(base, +/-0) returns 1, regardless of base, even NaN.
  // * pow(+1, exp) returns 1, regardless of exponent, even NaN.
  result = pselect(y_is_one, x, pselect(por(x_is_one, y_is_zero), cst_one, result));

  return result;
}

template <typename Scalar>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS std::enable_if_t<is_scalar<Scalar>::value, Scalar> generic_pow(
    const Scalar& x, const Scalar& y) {
  return numext::pow(x, y);
}

namespace unary_pow {

// Integer exponents up to this magnitude use repeated squaring; larger ones take the log/exp path of generic_pow
// where that can represent them. The crossover is where a squaring step per exponent bit stops being cheaper
// than generic_pow, whose cost per element is about four times higher for double than for float (half the
// lanes, longer polynomials): measured at 2^12 for float and 2^20 for double on AVX2 with FMA. Complex bases
// take their real scalar's value; it only limits their scalar path, since no vectorized complex pow exists.
template <typename Scalar>
constexpr numext::uint64_t max_squaring_exponent() {
  return numext::uint64_t(1) << (std::is_same<typename NumTraits<Scalar>::Real, double>::value ? 20 : 12);
}

// The same for a packet. A kernel of pow_packet_result() takes over much earlier, where the squarings begin to need
// intermediate scaling: they cost up to 1.2 times as much as the kernel just below, and 1.4 to 4 times from there on.
template <typename Packet>
constexpr numext::uint64_t max_packet_squaring_exponent() {
  using Scalar = typename unpacket_traits<Packet>::type;
  return !has_pow_kernel<Packet>::value        ? max_squaring_exponent<Scalar>()
         : std::is_same<Scalar, double>::value ? 510
                                               : 126;
}

template <typename ScalarExponent, bool IsInteger = NumTraits<ScalarExponent>::IsInteger>
struct exponent_helper {
  using safe_abs_type = numext::uint64_t;
  // this routine assumes that exp is an integer of magnitude at most max_squaring_exponent() stored as a floating
  // point type
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE safe_abs_type safe_abs(const ScalarExponent& exp) {
    eigen_assert(((numext::isfinite)(exp) && exp == numext::floor(exp)) && "exp must be an integer");
    return static_cast<safe_abs_type>(numext::abs(exp));
  }
};

template <typename ScalarExponent>
struct exponent_helper<ScalarExponent, true> {
  // if `exp` is a signed integer type, cast it to its unsigned counterpart to safely store its absolute value
  // consider the (rare) case where `exp` is an int32_t: abs(-2147483648) != 2147483648
  using safe_abs_type = typename numext::get_integer_by_size<sizeof(ScalarExponent)>::unsigned_type;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE safe_abs_type safe_abs(const ScalarExponent& exp) {
    ScalarExponent mask = numext::signbit(exp);
    safe_abs_type result = safe_abs_type(exp ^ mask);
    return result + safe_abs_type(ScalarExponent(1) & mask);
  }
};

template <typename ScalarExponent, bool IsSigned = NumTraits<ScalarExponent>::IsSigned>
struct exponent_is_negative {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool run(const ScalarExponent& exponent) {
    return exponent < ScalarExponent(0);
  }
};

template <typename ScalarExponent>
struct exponent_is_negative<ScalarExponent, false> {
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool run(const ScalarExponent&) { return false; }
};

// Left-to-right binary exponentiation, so that the base is multiplied in as is: each step squares the running
// power and multiplies by the base when the next exponent bit is set.
template <typename AbsExponentType>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE AbsExponentType highest_set_bit(AbsExponentType m) {
  using Bits = numext::uint64_t;
  return m == AbsExponentType(0) ? AbsExponentType(1) : AbsExponentType(Bits(1) << (63 - internal::clz(Bits(m))));
}

// Repeated squaring for integer bases, wrapping on overflow like the underlying multiplication.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet int_pow_wrapping(const Packet& x, const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using ExponentHelper = exponent_helper<ScalarExponent>;
  using AbsExponentType = typename ExponentHelper::safe_abs_type;
  Packet cst_pos_one = pset1<Packet>(Scalar(1));
  if (exponent == ScalarExponent(0)) return cst_pos_one;
  eigen_assert(!exponent_is_negative<ScalarExponent>::run(exponent));

  AbsExponentType m = ExponentHelper::safe_abs(exponent);
  Packet y = x;
  for (AbsExponentType bit = highest_set_bit(m) >> 1; bit != 0; bit >>= 1) {
    y = pmul(y, y);
    if ((m & bit) != 0) y = pmul(y, x);
  }
  return y;
}

// Double-word repeated squaring needs an exact two-product and the binary layout below; it serves binary32 and
// binary64 bases, real or complex. Other bases keep plain repeated squaring.
template <typename Scalar>
struct is_double_word_base : has_iec559_binary_encoding<Scalar> {};
template <typename RealScalar>
struct is_double_word_base<std::complex<RealScalar>> : is_double_word_base<RealScalar> {};

// Whether exponent_bits_shift_right/exponent_bits_sub are available, not whether integer_packet itself is:
// AVX/PacketMath.h supplies all three for Packet4d without AVX2, where there is no Packet4l.
template <typename Packet, typename>
struct has_exponent_bit_ops : false_type {};
template <typename Packet>
struct has_exponent_bit_ops<Packet, void_t<typename unpacket_traits<Packet>::integer_packet>> : true_type {};

template <typename Packet>
struct use_double_word : bool_constant<is_double_word_base<typename unpacket_traits<Packet>::type>::value &&
                                       has_exponent_bit_ops<typename real_view<Packet>::type>::value> {};

// ARMv7 NEON flushes subnormal float operands and results to zero in its arithmetic and comparisons; the scalar VFP
// unit, which runs the scalar path, does not. Its dispatch is also under #if EIGEN_ARCH_ARM: elsewhere, although it
// selects the unchanged path, GCC inlines the pow kernels differently.
template <typename Packet>
struct flushes_subnormals
    : bool_constant<EIGEN_ARCH_ARM && !is_scalar<Packet>::value &&
                    std::is_same<typename NumTraits<typename unpacket_traits<Packet>::type>::Real, float>::value> {};

// Declared in GenericPacketMathFunctionsFwd.h so that a backend header can override them.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet exponent_bits_shift_right(const Packet& bits) {
  using PacketI = typename unpacket_traits<Packet>::integer_packet;
  constexpr int kMantissaBits = numext::numeric_limits<typename unpacket_traits<Packet>::type>::digits - 1;
  return preinterpret<Packet>(plogical_shift_right<kMantissaBits>(preinterpret<PacketI>(bits)));
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet exponent_bits_sub(const Packet& a_bits, const Packet& b_bits) {
  using PacketI = typename unpacket_traits<Packet>::integer_packet;
  return preinterpret<Packet>(psub(preinterpret<PacketI>(a_bits), preinterpret<PacketI>(b_bits)));
}

// Power-of-two scaling of a real packet through its exponent bits. A finite value's magnitude is never let far
// from one, so the residuals of the double-word arithmetic stay normal (a subnormal residual costs a microcode
// assist on x86 for every operation that touches it) and no intermediate overflows or underflows.
template <typename Packet>
struct binary_exponent_scaling {
  using Scalar = typename unpacket_traits<Packet>::type;
  using Bits = std::make_unsigned_t<typename make_integer<Scalar>::type>;
  static constexpr int kMantissaBits = numext::numeric_limits<Scalar>::digits - 1;
  static constexpr int kBias = numext::numeric_limits<Scalar>::max_exponent - 1;
  static constexpr Bits kExponentMask = ((Bits(1) << (CHAR_BIT * sizeof(Scalar) - kMantissaBits - 1)) - Bits(1))
                                        << kMantissaBits;
  // 2^kMantissaBits: or-ing an integer below 2^kMantissaBits into its low bits adds that integer to it.
  static constexpr Bits kMagicBits = Bits(kBias + kMantissaBits) << kMantissaBits;

  // For a normal x = m * 2^e with 2 <= |m| < 4, returns 2^-e and sets e (as a floating-point value). The
  // target [2, 4) rather than [1, 2) keeps 2^-e a normal number for every x.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet inverse_scale(const Packet& x, Packet& e) {
    Packet exponent_bits = pand(x, pset1frombits<Packet>(kExponentMask));
    Packet biased = exponent_bits_shift_right(exponent_bits);
    Packet magic = pset1frombits<Packet>(kMagicBits);
    e = psub(por(biased, magic), padd(magic, pset1<Packet>(Scalar(kBias + 1))));
    // 2^(bias + 1 - E) has biased exponent 2 * bias + 1 - E, in [1, 2 * bias] for a normal x.
    Packet two_bias_plus_one = pset1frombits<Packet>(Bits(2 * kBias + 1) << kMantissaBits);
    return exponent_bits_sub(two_bias_plus_one, exponent_bits);
  }

  // x * 2^e for the scaled power, whose |x| lies within 2^(+-62): beyond the clamp the result is infinite or zero
  // either way, and the scalar pldexp converts the exponent to int. Below kZeroBelow the result rounds to zero,
  // which multiplying by zero gives exactly, whereas pldexp would underflow through several subnormal
  // intermediates, each a microcode assist on x86.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet scale_result(const Packet& x, const Packet& e) {
    constexpr int kLimit = 4 * numext::numeric_limits<Scalar>::max_exponent;
    constexpr int kZeroBelow =
        numext::numeric_limits<Scalar>::min_exponent - numext::numeric_limits<Scalar>::digits - 64;
    Packet zero_below = pset1<Packet>(Scalar(kZeroBelow));
    Packet value = pselect(pcmp_lt(e, zero_below), pmul(x, pzero(x)), x);
    Packet exponent = pmin(pmax(e, zero_below), pset1<Packet>(Scalar(kLimit)));
#if EIGEN_ARCH_ARM
    return with_subnormals(value, exponent, pldexp(value, exponent), flushes_subnormals<Packet>());
#else
    return pldexp(value, exponent);
#endif
  }

  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet with_subnormals(const Packet&, const Packet&, const Packet& r,
                                                                      false_type) {
    return r;
  }
  // A flushing pldexp returns zero where x * 2^e lies below the smallest normal, i.e. t = |x| * 2^(e - min_exponent +
  // digits) < 2^kMantissaBits. Rounded once, as pldexp rounds, that is k * 2^(min_exponent - digits) for k = rint(t) <=
  // 2^kMantissaBits, the bit pattern of its magnitude. Only lanes with |r| < min are scaled, as elsewhere the scaling
  // can overflow and its conversion raise FE_INVALID, and of those only lanes with t < 2^kMantissaBits are rebuilt:
  // pldexp also zeroes some normal x * 2^e through a flushed partial product (2^-124 * 2^-1 in float).
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet with_subnormals(const Packet& x, const Packet& e, const Packet& r,
                                                                      true_type) {
    using PacketI = typename unpacket_traits<Packet>::integer_packet;
    constexpr int kShift = numext::numeric_limits<Scalar>::digits - numext::numeric_limits<Scalar>::min_exponent;
    Packet below = pcmp_lt(pabs(r), pset1<Packet>((numext::numeric_limits<Scalar>::min)()));
    if (!predux_any(below)) return r;
    Packet t = pldexp(pand(below, pabs(x)), padd(e, pset1<Packet>(Scalar(kShift))));
    Packet k = preinterpret<Packet>(pcast<Packet, PacketI>(print(t)));
    Packet rebuilt = pand(below, pcmp_lt(t, pset1<Packet>(Scalar(Bits(1) << kMantissaBits))));
    return pselect(rebuilt, por(k, pand(x, pset1<Packet>(Scalar(-0.0)))), r);
  }

  // Whether a lane is subnormal, tested on its bits, as a flushing comparison reads a subnormal as zero.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_subnormal(const Packet& x) {
    using PacketI = typename unpacket_traits<Packet>::integer_packet;
    using Int = typename unpacket_traits<PacketI>::type;
    PacketI magnitude = preinterpret<PacketI>(pandnot(x, pset1<Packet>(Scalar(-0.0))));
    PacketI subnormal =
        pand(pcmp_lt(pzero(magnitude), magnitude), pcmp_lt(magnitude, pset1<PacketI>(Int(1) << kMantissaBits)));
    return predux_any(preinterpret<Packet>(subnormal));
  }

  // Factors x = m * 2^e with 2 <= |m| < 4 for a finite, nonzero x, where m = (x * lift) * scale: lift is 2^digits
  // for a subnormal x and one otherwise, and both products are exact. Zero and infinity make m NaN (their scale
  // is infinite, respectively zero), which the callers resolve at the end; NaN stays NaN.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void input_scale(const Packet& x, Packet& lift, Packet& scale,
                                                                Packet& e) {
    constexpr int kDigits = numext::numeric_limits<Scalar>::digits;
    Packet is_subnormal = pcmp_lt(pabs(x), pset1<Packet>((numext::numeric_limits<Scalar>::min)()));
    lift = pselect(is_subnormal, pset1<Packet>(Scalar(Bits(1) << kDigits)), pset1<Packet>(Scalar(1)));
    scale = inverse_scale(pmul(x, lift), e);
    e = psub(e, pselect(is_subnormal, pset1<Packet>(Scalar(kDigits)), pzero(x)));
  }
};

// The running power of repeated squaring: a double word {hi, lo} times 2^exponent, with the exponent kept as a
// floating-point value that is exact while the result is finite, plus what a zero or infinite base turns into:
// itself, or its reciprocal, with the sign dropped for an even exponent. Such a base makes hi NaN from the input
// scaling on, and a finite nonzero base cannot make hi NaN or zero since the scaled power stays within 2^(+-62),
// so result() substitutes the special value exactly where hi is NaN or zero. (A zero hi would also lose its sign
// in the double-word sums.) NaN needs nothing: it propagates.
template <typename Packet, bool IsComplex = NumTraits<typename unpacket_traits<Packet>::type>::IsComplex>
struct repeated_squaring_ops {
  using Scalar = typename unpacket_traits<Packet>::type;
  using Scaling = binary_exponent_scaling<Packet>;
  using Bound = Packet;
  struct State {
    Packet hi, lo, exponent, special;
  };
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_subnormal(const Packet& x) { return Scaling::any_subnormal(x); }
  // Whether a finite nonzero base has a power r below the smallest normal.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_below_normal(const Packet& x, const Packet& r) {
    Packet abs_x = pabs(x);
    Packet regular = pand(pcmp_lt(pzero(x), abs_x), pcmp_lt(abs_x, pinf<Packet>()));
    return predux_any(pand(regular, pcmp_lt(pabs(r), pset1<Packet>((numext::numeric_limits<Scalar>::min)()))));
  }
  // Whether every lane lies within [1/bound, bound], where the power and its residuals stay normal without scaling.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool in_range(const Packet& x, const Packet& bound) {
    Packet abs_x = pabs(x);
    Packet out = por(pcmp_lt(pmul(abs_x, bound), pset1<Packet>(Scalar(1))), pow_lt_or_nan(bound, abs_x));
    return !predux_any(out);
  }
  // The double word of m or of 1/m = q + (1 - q*m)/m, where 1 - q*m is formed from the exact product
  // q*m = p_hi + p_lo (1 - p_hi is exact as p_hi is within rounding of 1); renormalizing makes hi the correctly
  // rounded reciprocal.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void power_base(const Packet& m, bool reciprocal, Packet& hi,
                                                               Packet& lo) {
    if (!reciprocal) {
      hi = m;
      lo = pzero(m);
      return;
    }
    Packet cst_pos_one = pset1<Packet>(Scalar(1));
    Packet q = pdiv(cst_pos_one, m);
    Packet p_hi, p_lo;
    twoprod(q, m, p_hi, p_lo);
    fast_twosum(q, pdiv(psub(psub(cst_pos_one, p_hi), p_lo), m), hi, lo);
  }
  template <typename Count>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE State base(const Packet& x, bool reciprocal, bool scaled, const Count&) {
    State b;
    if (!scaled) {
      power_base(x, reciprocal, b.hi, b.lo);
      b.exponent = pzero(x);
      b.special = x;
      return b;
    }
    Packet lift, scale;
    Scaling::input_scale(x, lift, scale, b.exponent);
    power_base(pmul(pmul(x, lift), scale), reciprocal, b.hi, b.lo);
    if (reciprocal) {
      b.exponent = pnegate(b.exponent);
      b.special = pow_special_reciprocal(x);
    } else {
      b.special = x;
    }
    return b;
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void multiply(State& y, const State& b) {
    fast_twoprod(y.hi, y.lo, b.hi, b.lo, y.hi, y.lo);
    y.exponent = padd(y.exponent, b.exponent);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void square(State& y) { multiply(y, y); }
  // The first squaring, of the base itself. Unless that is a reciprocal its low word is 0, and the exact product is the
  // double word square() would return.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void square_base(State& y, bool reciprocal) {
    if (reciprocal) return square(y);
    const Packet m = y.hi;
    twoprod(m, m, y.hi, y.lo);
    y.exponent = padd(y.exponent, y.exponent);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void renormalize(State& y) {
    Packet e;
    Packet scale = Scaling::inverse_scale(y.hi, e);
    y.hi = pmul(y.hi, scale);
    y.lo = pmul(y.lo, scale);
    y.exponent = padd(y.exponent, e);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet result(const Packet&, const State& y, const State& b, bool odd,
                                                             bool scaled) {
    if (!scaled) return y.hi;
    Packet use_special = pow_nan_or_zero(y.hi);
    return pselect(use_special, odd ? b.special : pabs(b.special), Scaling::scale_result(y.hi, y.exponent));
  }
  // With a scaled |base| in [1/4, 4) a step at most cubes the magnitude bound, so four steps keep it within 2^(+-62)
  // and the residuals, u times smaller, normal.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE int renormalization_steps(const Scalar&) { return 4; }
  // Zero, infinite and NaN bases are resolved by the special value in result().
  struct SpecialBases {
    static constexpr bool any = false;
  };
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE SpecialBases special_bases(const Packet&, bool) {
    return SpecialBases();
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet without_special_bases(const Packet& x, const SpecialBases&) {
    return x;
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet with_special_bases(const Packet& r, const SpecialBases&, bool) {
    return r;
  }
};

// The real and imaginary parts of a complex value or packet as two values of a real representation R, on which
// the complex algorithm below runs component-wise. For a complex packet R is its interleaved real view with both
// lanes of a pair holding the same component, so every lane operation applies to the pair at once.
template <typename Packet, bool IsScalar = is_scalar<Packet>::value>
struct complex_components {
  using Scalar = typename unpacket_traits<Packet>::type;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using R = typename unpacket_traits<Packet>::as_real;
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R flip(const R& x) { return pcplxflip(Packet(x)).v; }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R odd_lanes() {
    return pcmp_eq(pset1<Packet>(Scalar(0, 1)).v, pset1<R>(RealScalar(1)));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void split(const Packet& z, R& re, R& im) {
    R odd = odd_lanes();
    re = pselect(odd, flip(z.v), z.v);
    im = pselect(odd, z.v, flip(z.v));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet join(const R& re, const R& im) {
    return Packet(pselect(odd_lanes(), im, re));
  }
  // max(|re|, |im|) in both lanes of each pair.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R magnitude(const Packet& z) {
    R abs_z = pabs(z.v);
    return pmax(abs_z, flip(abs_z));
  }
  // min(|re|, |im|) in both lanes of each pair.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R minor_magnitude(const Packet& z) {
    R abs_z = pabs(z.v);
    return pmin(abs_z, flip(abs_z));
  }
  // Whether a component exceeds bound or is NaN, in its own lane: pmax need not propagate NaN.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R exceeds(const Packet& z, const R& bound) {
    return pcmp_lt_or_nan(bound, pabs(z.v));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_zero(const Packet& z) {
    return predux_any(pcmp_eq(z.v, pzero(z.v)));
  }
  // In both lanes of each pair: both components zero; a component infinite; a component NaN and none infinite.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void special_masks(const Packet& z, R& zero, R& inf, R& nan) {
    R zero_lane = pcmp_eq(z.v, pzero(z.v));
    R inf_lane = pcmp_eq(pabs(z.v), pinf<R>());
    R nan_lane = pisnan(z.v);
    zero = pand(zero_lane, flip(zero_lane));
    inf = por(inf_lane, flip(inf_lane));
    nan = pandnot(por(nan_lane, flip(nan_lane)), inf);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet replace(const R& mask, const Scalar& value, const Packet& z) {
    return Packet(pselect(mask, pset1<Packet>(value).v, z.v));
  }
};

template <typename Scalar>
struct complex_components<Scalar, true> {
  using R = typename NumTraits<Scalar>::Real;
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void split(const Scalar& z, R& re, R& im) {
    re = numext::real(z);
    im = numext::imag(z);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar join(const R& re, const R& im) { return Scalar(re, im); }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R magnitude(const Scalar& z) {
    return numext::maxi(numext::abs(numext::real(z)), numext::abs(numext::imag(z)));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R minor_magnitude(const Scalar& z) {
    return numext::mini(numext::abs(numext::real(z)), numext::abs(numext::imag(z)));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE R exceeds(const Scalar& z, const R& bound) {
    return por(pcmp_lt_or_nan(bound, numext::abs(numext::real(z))),
               pcmp_lt_or_nan(bound, numext::abs(numext::imag(z))));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_zero(const Scalar& z) {
    return numext::real(z) == R(0) || numext::imag(z) == R(0);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void special_masks(const Scalar& z, R& zero, R& inf, R& nan) {
    R re = numext::real(z), im = numext::imag(z);
    bool is_inf = (numext::isinf)(re) || (numext::isinf)(im);
    zero = re == R(0) && im == R(0) ? R(1) : R(0);
    inf = is_inf ? R(1) : R(0);
    nan = !is_inf && ((numext::isnan)(re) || (numext::isnan)(im)) ? R(1) : R(0);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar replace(const R& mask, const Scalar& value, const Scalar& z) {
    return mask != R(0) ? value : z;
  }
};

// Complex bases keep the real and imaginary parts as separate double words sharing one exponent, scaled by the
// larger component: z^2 = (a^2 - b^2) + 2ab i is three products and a product (a + bi)(c + di) four. Either
// component may legitimately be zero. Zero and infinite bases are the two points 0 and infinity of the extended
// complex plane, as std::proj sees it: every value with an infinite component, a NaN one included, is the same
// infinity, +inf + 0i. So a zero base gives +0 + 0i for n > 0 and +inf + 0i for n < 0, an infinite base the reverse,
// whatever the signs of their zeros; a base with a NaN component and no infinite one gives NaN + NaN i. std::pow
// leaves all of these to the implementation, and libstdc++'s follow its evaluation order: 1/0 = inf + nan i,
// (-inf + 2i)^3 = nan + inf i.
template <typename Packet>
struct repeated_squaring_ops<Packet, true> {
  using Scalar = typename unpacket_traits<Packet>::type;
  using Real = typename NumTraits<Scalar>::Real;
  using Components = complex_components<Packet>;
  using R = typename Components::R;
  using Scaling = binary_exponent_scaling<R>;
  using Bound = R;
  // Lanes marked `separated` hold only the larger component L (a, or bi) of z = L (1 + delta); the power is
  // L^n (1 + i c) with i c = n delta, c = (coefficient_hi + coefficient_lo) 2^coefficient_exponent (see base()).
  struct State {
    R re_hi, re_lo, im_hi, im_lo, exponent;
    R separated, coefficient_hi, coefficient_lo, coefficient_exponent;
    bool any_separated;
    bool negative, any_zero;
  };
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_subnormal(const Packet& x) {
    return Scaling::any_subnormal(x.v);
  }
  // A complex power has no single-operation form for the scalar path to round differently.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool any_below_normal(const Packet&, const Packet&) { return false; }
  // Four steps between renormalizations let the power fall to 2^-62 of the scale when the base is a reciprocal in
  // [1/4, 1/2), and the smaller component, of order r = |s/L| times the power, keeps normal residuals only for
  // r >= 2^(min_exponent - 1 + digits + 62). Below that the base is separated (see base()), and first order is
  // exact to within (n r)^2 / 2 <= u/4 for |n| <= 2^kFirstOrderLog2Limit: every n for double, 2^25 for float.
  // Larger n renormalize at every step instead, which keeps the power above 2^-6 (a step from [2, 4), or from the
  // base itself) and lets the separation drop 56 binades, where first order holds for any n.
  static constexpr int kMinExponent = numext::numeric_limits<Real>::min_exponent;
  static constexpr int kDigits = numext::numeric_limits<Real>::digits;
  static constexpr int kSeparationExponent = kMinExponent + kDigits + 64;
  static constexpr int kFirstOrderLog2Limit = (1 - kDigits - 2 * kSeparationExponent) / 2;
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool every_step(const Real& count) {
    return kFirstOrderLog2Limit < 64 &&
           count > Real(numext::uint64_t(1) << (kFirstOrderLog2Limit < 64 ? kFirstOrderLog2Limit : 0));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE int renormalization_steps(const Real& count) {
    return every_step(count) ? 1 : 4;
  }
  // Whether every lane's max(|re|, |im|), and min(|re|, |im|) unless zero, lie within [1/bound, bound], where the
  // power and its residuals stay normal without scaling. A zero component stays exactly zero in every power.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool in_range(const Packet& x, const R& bound) {
    R magnitude = Components::magnitude(x);
    R minor = Components::minor_magnitude(x);
    R one = pset1<R>(Real(1));
    R out = por(pcmp_lt(pmul(magnitude, bound), one), Components::exceeds(x, bound));
    out = por(out, pandnot(pcmp_lt(pmul(minor, bound), one), pcmp_eq(minor, pzero(minor))));
    return predux_any(out) == false;
  }
  template <typename Count>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE State base(const Packet& x, bool reciprocal, bool scaled,
                                                          const Count& m) {
    State b;
    b.any_separated = false;
    R re, im;
    Components::split(x, re, im);
    b.negative = reciprocal;
    b.any_zero = Components::any_zero(x);
    if (!scaled) {
      power_base(re, im, reciprocal, b);
      b.exponent = pzero(re);
      return b;
    }
    R lift, scale;
    Scaling::input_scale(Components::magnitude(x), lift, scale, b.exponent);
    R wr = pmul(pmul(re, lift), scale), wi = pmul(pmul(im, lift), scale);
    // Both components take the larger one's scale, under which a nonzero smaller component s far below the larger
    // one L would lose its residuals (see kSeparationExponent). Then z = L (1 + delta) with |delta| tiny and
    // z^n = L^n (1 + n delta) to working precision: the power runs on L alone and result() adds L^n n delta, with
    // delta = i b/a, or a/(bi) = -i a/b, and -delta for the reciprocal base.
    int separation_exponent = every_step(Real(m)) ? kSeparationExponent - 56 : kSeparationExponent;
    R separation =
        pset1frombits<R>(typename Scaling::Bits(Scaling::kBias + separation_exponent) << Scaling::kMantissaBits);
    R zero = pzero(wr);
    R re_separated = pandnot(pcmp_lt(pabs(wr), separation), pcmp_eq(re, zero));
    R im_separated = pandnot(pcmp_lt(pabs(wi), separation), pcmp_eq(im, zero));
    b.separated = por(re_separated, im_separated);
    b.any_separated = predux_any(b.separated);
    if (b.any_separated) {
      R s_lift, s_scale, s_exponent, count_exponent;
      Scaling::input_scale(pselect(im_separated, im, re), s_lift, s_scale, s_exponent);
      R s = pmul(pmul(pselect(im_separated, im, re), s_lift), s_scale);
      // The count n is a double word too, as Real(n) is inexact beyond 2^digits: its leading digits, which Real
      // holds exactly, and the rest.
      numext::uint64_t n = numext::uint64_t(m);
      numext::uint64_t unit = highest_set_bit(n) >> (kDigits - 1);
      numext::uint64_t n_hi = unit > 1 ? n & ~(unit - 1) : n;
      R count_hi = pset1<R>(Real(n_hi)), count_lo = pset1<R>(Real(n - n_hi));
      R count_scale = Scaling::inverse_scale(count_hi, count_exponent);
      // The coefficient n s / L is a double word so that result() rounds the added component once: the ratio
      // q + (s - q L) / L, where s - q L = (s - p_hi) - p_lo is exact, times the count. The scaled |s / L| is in
      // (1/2, 2) and the scaled count in [2, 4); an eighth keeps |c hi| within 2^62.
      R l = pselect(im_separated, wr, wi);
      R q = pdiv(s, l);
      R p_hi, p_lo, c_hi, c_lo;
      twoprod(q, l, p_hi, p_lo);
      R q_lo = pdiv(psub(psub(s, p_hi), p_lo), l);
      R scaled_count = pmul(count_hi, count_scale);
      R scaled_count_lo = pmul(count_lo, count_scale);
      twoprod(scaled_count, q, c_hi, c_lo);
      fast_twosum(c_hi, pmadd(scaled_count, q_lo, pmadd(scaled_count_lo, q, c_lo)), p_hi, p_lo);
      R sign = pselect(im_separated, pset1<R>(Real(reciprocal ? -0.125 : 0.125)),
                       pset1<R>(Real(reciprocal ? 0.125 : -0.125)));
      b.coefficient_hi = pmul(p_hi, sign);
      b.coefficient_lo = pmul(p_lo, sign);
      b.coefficient_exponent = padd(padd(psub(s_exponent, b.exponent), count_exponent), pset1<R>(Real(3)));
      wr = pselect(re_separated, zero, wr);
      wi = pselect(im_separated, zero, wi);
    }
    power_base(wr, wi, reciprocal, b);
    if (reciprocal) b.exponent = pnegate(b.exponent);
    return b;
  }
  // The double words of w or of 1/w = q + e*q with q = conj(w)/|w|^2 and e = 1 - q*w = er - t i. The norm cannot
  // over- or underflow for max(|wr|, |wi|) in [2, 4) or within the unscaled range, and the few ulps of error in q
  // are what the residual corrects: e is of order u and is formed from exact products so that e*q carries the
  // correction to order u^2. 1 - s_hi is exact as s_hi is within rounding of 1.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void power_base(const R& wr, const R& wi, bool reciprocal, State& b) {
    b.re_lo = b.im_lo = pzero(wr);
    if (!reciprocal) {
      b.re_hi = wr;
      b.im_hi = wi;
      return;
    }
    R inv = pdiv(pset1<R>(typename NumTraits<Scalar>::Real(1)), pmadd(wr, wr, pmul(wi, wi)));
    R qr = pmul(wr, inv), qi = pnegate(pmul(wi, inv));
    R a_hi, a_lo, c_hi, c_lo, s_hi, s_lo, t_hi, t_lo;
    twoprod(qr, wr, a_hi, a_lo);
    twoprod(qi, wi, c_hi, c_lo);
    twodiff(a_hi, a_lo, c_hi, c_lo, s_hi, s_lo);
    twoprod(qr, wi, a_hi, a_lo);
    twoprod(qi, wr, c_hi, c_lo);
    twosum(a_hi, a_lo, c_hi, c_lo, t_hi, t_lo);
    R er = psub(psub(pset1<R>(typename NumTraits<Scalar>::Real(1)), s_hi), s_lo);
    R t = padd(t_hi, t_lo);
    fast_twosum(qr, pmadd(er, qr, pmul(t, qi)), b.re_hi, b.re_lo);
    fast_twosum(qi, pmsub(er, qi, pmul(t, qr)), b.im_hi, b.im_lo);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void square_base(State& y, bool) { square(y); }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void square(State& y) {
    R a_hi, a_lo, c_hi, c_lo, p_hi, p_lo;
    fast_twoprod(y.re_hi, y.re_lo, y.re_hi, y.re_lo, a_hi, a_lo);
    fast_twoprod(y.im_hi, y.im_lo, y.im_hi, y.im_lo, c_hi, c_lo);
    fast_twoprod(y.re_hi, y.re_lo, y.im_hi, y.im_lo, p_hi, p_lo);
    twodiff(a_hi, a_lo, c_hi, c_lo, y.re_hi, y.re_lo);
    y.im_hi = padd(p_hi, p_hi);
    y.im_lo = padd(p_lo, p_lo);
    y.exponent = padd(y.exponent, y.exponent);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void multiply(State& y, const State& b) {
    R ac_hi, ac_lo, bd_hi, bd_lo, ad_hi, ad_lo, bc_hi, bc_lo;
    fast_twoprod(y.re_hi, y.re_lo, b.re_hi, b.re_lo, ac_hi, ac_lo);
    fast_twoprod(y.im_hi, y.im_lo, b.im_hi, b.im_lo, bd_hi, bd_lo);
    fast_twoprod(y.re_hi, y.re_lo, b.im_hi, b.im_lo, ad_hi, ad_lo);
    fast_twoprod(y.im_hi, y.im_lo, b.re_hi, b.re_lo, bc_hi, bc_lo);
    twodiff(ac_hi, ac_lo, bd_hi, bd_lo, y.re_hi, y.re_lo);
    twosum(ad_hi, ad_lo, bc_hi, bc_lo, y.im_hi, y.im_lo);
    y.exponent = padd(y.exponent, b.exponent);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void renormalize(State& y) {
    R e;
    R scale = Scaling::inverse_scale(pmax(pabs(y.re_hi), pabs(y.im_hi)), e);
    y.re_hi = pmul(y.re_hi, scale);
    y.re_lo = pmul(y.re_lo, scale);
    y.im_hi = pmul(y.im_hi, scale);
    y.im_lo = pmul(y.im_lo, scale);
    y.exponent = padd(y.exponent, e);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet result(const Packet& x, const State& y, const State& b, bool odd,
                                                             bool scaled) {
    if (!scaled) {
      R re = y.re_hi, im = y.im_hi;
      if (b.any_zero) zero_component_signs(x, b.negative, odd, re, im);
      return Components::join(re, im);
    }
    R re = Scaling::scale_result(y.re_hi, y.exponent);
    R im = Scaling::scale_result(y.im_hi, y.exponent);
    if (b.any_separated) {
      // L^n is real or imaginary, and i c L^n fills the component it leaves exactly zero.
      R e = padd(y.exponent, b.coefficient_exponent);
      R zero = pzero(re);
      R re_hi, re_lo, im_hi, im_lo;
      fast_twoprod(b.coefficient_hi, b.coefficient_lo, y.im_hi, y.im_lo, re_hi, re_lo);
      fast_twoprod(b.coefficient_hi, b.coefficient_lo, y.re_hi, y.re_lo, im_hi, im_lo);
      re = pselect(pand(b.separated, pcmp_eq(y.re_hi, zero)), Scaling::scale_result(pnegate(re_hi), e), re);
      im = pselect(pand(b.separated, pcmp_eq(y.im_hi, zero)), Scaling::scale_result(im_hi, e), im);
    }
    if (b.any_zero) zero_component_signs(x, b.negative, odd, re, im);
    return Components::join(re, im);
  }
  // Zero, infinite and NaN bases are replaced by 1 + i before the loop, so that they neither force the scaled loop on
  // their packet nor come back NaN, and their results are set at the end (see the comment above the struct). 1 + i
  // has no zero component, which would take the packet through zero_component_signs. Every one of them fails
  // in_range, so only a packet bound for the scaled loop is checked, and only whether there are any is carried through
  // the loop.
  struct SpecialBases {
    Packet x;
    bool any;
  };
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE SpecialBases special_bases(const Packet& x, bool scaled) {
    SpecialBases special;
    special.x = x;
    special.any = false;
    if (scaled) {
      R zero, inf, nan;
      Components::special_masks(x, zero, inf, nan);
      special.any = predux_any(por(por(zero, inf), nan));
    }
    return special;
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet without_special_bases(const Packet& x,
                                                                            const SpecialBases& special) {
    if (!special.any) return x;
    R zero, inf, nan;
    Components::special_masks(x, zero, inf, nan);
    return Components::replace(por(por(zero, inf), nan), Scalar(1, 1), x);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet with_special_bases(const Packet& r, const SpecialBases& special,
                                                                         bool negative) {
    if (!special.any) return r;
    R zero, inf, nan;
    Components::special_masks(special.x, zero, inf, nan);
    Real real_inf = NumTraits<Real>::infinity(), real_nan = NumTraits<Real>::quiet_NaN();
    Packet out = Components::replace(negative ? zero : inf, Scalar(real_inf, Real(0)), r);
    out = Components::replace(negative ? inf : zero, Scalar(0), out);
    return Components::replace(nan, Scalar(real_nan, real_nan), out);
  }
  // A base with one component s = +-0 is the limit of L (1 + i t), with t = s/L for a real L and -s/b for L = bi,
  // so z^n = L^n (1 + i n t): the zero component of the power has the sign of i n t L^n, which the double-word sums
  // lose (-0 + 0 = +0). Sign bits combine by xor; a scalar comparison mask is one rather than all ones, so masks
  // select.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void zero_component_signs(const Packet& x, bool negative, bool odd,
                                                                         R& re, R& im) {
    R zero = pzero(re);
    R x_re, x_im;
    Components::split(x, x_re, x_im);
    R imaginary = pcmp_eq(x_re, zero);
    R one_zero = pxor(imaginary, pcmp_eq(x_im, zero));
    R minus_zero = pset1<R>(Real(-0.0));
    // i^2 = -1 from t for L = bi and from i t L^n for an imaginary power cancel for odd n.
    R power_imaginary = odd ? imaginary : zero;
    R n_sign = negative ? minus_zero : zero;
    R extra = odd ? n_sign : pselect(imaginary, pxor(n_sign, minus_zero), n_sign);
    R sign = pxor(pand(pxor(pxor(x_re, x_im), pselect(power_imaginary, im, re)), minus_zero), extra);
    re = pselect(pand(one_zero, power_imaginary), sign, re);
    im = pselect(pandnot(one_zero, power_imaginary), sign, im);
  }
};

// Plain repeated squaring for the remaining floating-point bases.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow_plain(const Packet& x, const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using ExponentHelper = exponent_helper<ScalarExponent>;
  using AbsExponentType = typename ExponentHelper::safe_abs_type;
  if (exponent == ScalarExponent(0)) return pset1<Packet>(Scalar(1));

  Packet base = exponent_is_negative<ScalarExponent>::run(exponent) ? pdiv(pset1<Packet>(Scalar(1)), x) : x;
  AbsExponentType m = ExponentHelper::safe_abs(exponent);
  Packet y = base;
  for (AbsExponentType bit = highest_set_bit(m) >> 1; bit != 0; bit >>= 1) {
    y = pmul(y, y);
    if ((m & bit) != 0) y = pmul(y, base);
  }
  return y;
}

// What repeated squaring needs to know about an exponent. It takes a division and a loop over the exponent's bits, so
// an assignment computes it once, before its loop.
template <typename Scalar, typename ScalarExponent>
struct squaring_plan {
  using AbsExponentType = typename exponent_helper<ScalarExponent>::safe_abs_type;
  using Real = typename NumTraits<Scalar>::Real;
  AbsExponentType m, top;
  // The base is in range within 2^(+-range_log2), see int_pow_double_word.
  int range_log2;
  bool negative;
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE explicit squaring_plan(const ScalarExponent& exponent)
      : m(exponent_helper<ScalarExponent>::safe_abs(exponent)),
        top(highest_set_bit(m)),
        range_log2(0),
        negative(exponent_is_negative<ScalarExponent>::run(exponent)) {
    constexpr int kBudget = -(numext::numeric_limits<Real>::min_exponent + numext::numeric_limits<Real>::digits);
    if (m != AbsExponentType(0) && numext::uint64_t(m) <= numext::uint64_t(kBudget)) range_log2 = kBudget / int(m);
    EIGEN_IF_CONSTEXPR (NumTraits<Scalar>::IsComplex)
      range_log2 = numext::mini(range_log2 - 1, (numext::numeric_limits<Real>::max_exponent - 1) / 2);
  }
};

// The squaring loop of int_pow_double_word for |exponent| = m. Scaled is a type to get two loops: with a run-time flag
// MSVC tests it on every step and writes the running power to the stack.
template <typename Packet, typename Plan, typename Scaled>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow_steps(const Packet& x, const Plan& plan, Scaled) {
  using AbsExponentType = typename Plan::AbsExponentType;
  using Scalar = typename unpacket_traits<Packet>::type;
  using Real = typename NumTraits<Scalar>::Real;
  using Ops = repeated_squaring_ops<Packet>;
  constexpr bool scaled = Scaled::value;
  const AbsExponentType m = plan.m;
  const bool odd = (m & AbsExponentType(1)) != 0;
  typename Ops::State base = Ops::base(x, plan.negative, scaled, m);
  typename Ops::State y = base;
  int renormalization_steps = Ops::renormalization_steps(Real(m));
  int steps_since_renormalization = 0;
  AbsExponentType bit = plan.top >> 1;
  // The first squaring apart from the loop: it has no low word to square. The rest of the step is written out twice, as
  // MSVC keeps what a lambda captures in memory.
  if (bit != 0) {
    Ops::square_base(y, plan.negative);
    if ((m & bit) != 0) Ops::multiply(y, base);
    if (scaled && ++steps_since_renormalization == renormalization_steps) {
      Ops::renormalize(y);
      steps_since_renormalization = 0;
    }
    bit >>= 1;
  }
  for (; bit != 0; bit >>= 1) {
    Ops::square(y);
    if ((m & bit) != 0) Ops::multiply(y, base);
    if (scaled && ++steps_since_renormalization == renormalization_steps) {
      Ops::renormalize(y);
      steps_since_renormalization = 0;
    }
  }
  return Ops::result(x, y, base, odd, scaled);
}

// Repeated squaring for a binary32 or binary64 base, real or complex, carried in double-word arithmetic. Plain
// repeated squaring doubles the accumulated rounding error at every squaring, so its error grows like n * u for
// x^n. Keeping the running power as an unevaluated sum {hi, lo} bounds each step's relative error by about
// 5 * u^2 (fast_twoprod; measured at most 4.98 * u^2 per squaring), so the result is correctly rounded unless the
// exact power lies within about 5 * n * u^2 of a rounding boundary, and stays within 1 ulp up to
// n = max_squaring_exponent() for float. For a complex base the bound is normwise, relative to |z^n|, as
// a^2 - b^2 and ac - bd can cancel, and the n u^2 term passes u/2 as |n| approaches 1/u: (0.6 + 0.8i)^n in
// complex<float> is 0.2 u off at n = 4096, 0.5 u at 2^24 and 4.2 u at 2^31 - 1. The power is scaled by powers of
// two throughout and only the final pldexp can overflow or underflow.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow_double_word(
    const Packet& x, const squaring_plan<typename unpacket_traits<Packet>::type, ScalarExponent>& plan) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using AbsExponentType = typename exponent_helper<ScalarExponent>::safe_abs_type;
  using Ops = repeated_squaring_ops<Packet>;
  const AbsExponentType m = plan.m;
  const bool negative = plan.negative;
  if (m == AbsExponentType(0)) return pset1<Packet>(Scalar(1));

  if (m == AbsExponentType(1) && !negative) return x;
  // A real x^-1 and x^2 are a single correctly rounded operation, which is what the double word would produce. On
  // ARMv7 NEON pdiv is a refined reciprocal estimate instead.
  EIGEN_IF_CONSTEXPR (!NumTraits<Scalar>::IsComplex) {
    if (m == AbsExponentType(1) && !flushes_subnormals<Packet>::value) return pdiv(pset1<Packet>(Scalar(1)), x);
    if (m == AbsExponentType(2) && !negative) return pmul(x, x);
  }

  // Bases whose magnitude lies within 2^(+-B) for B = budget / |n| keep every power up to x^n and its residuals
  // normal: |x^n| <= 2^budget < max and u * |x^n| >= 2^(min_exponent - 1), the smallest normal, so the loop
  // needs neither scaling nor exponents and the result is hi itself. A complex base is tested on both nonzero
  // components, as every term a^k b^(n-k) of its power must stay normal too; its magnitude exceeds the larger one
  // by up to sqrt(2), so B is one less to absorb sqrt(2)^n (an exhausted budget therefore admits nothing), and its
  // reciprocal forms |w|^2, which bounds B by half the exponent range. Zero, infinity and NaN fail the test.
  using Real = typename NumTraits<Scalar>::Real;
  using RealBits = std::make_unsigned_t<typename make_integer<Real>::type>;
  constexpr int kMantissaBits = numext::numeric_limits<Real>::digits - 1;
  constexpr RealBits kBiasBits = RealBits(numext::numeric_limits<Real>::max_exponent - 1);
  int b = plan.range_log2;
  // A flushing packet always scales: the budget keeps the unscaled power normal, but not all of its residuals, nor the
  // components and the norm of a complex reciprocal.
  EIGEN_IF_CONSTEXPR (flushes_subnormals<Packet>::value) b = -1;
  typename Ops::Bound bound =
      pset1frombits<typename Ops::Bound>(RealBits(kBiasBits + RealBits(b < 0 ? 0 : b)) << kMantissaBits);
  bool scaled = b < 0 || !Ops::in_range(x, bound);
  // Zero, infinite and NaN bases are never in range, so only a packet bound for the scaled loop can hold one.
  typename Ops::SpecialBases special = Ops::special_bases(x, scaled);
  Packet x_regular = Ops::without_special_bases(x, special);
  if (special.any) scaled = b < 0 || !Ops::in_range(x_regular, bound);

  const Packet r = scaled ? int_pow_steps(x_regular, plan, true_type()) : int_pow_steps(x_regular, plan, false_type());
  return Ops::with_special_bases(r, special, negative);
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow_double_word(const Packet& x, const ScalarExponent& exponent) {
  return int_pow_double_word(x, squaring_plan<typename unpacket_traits<Packet>::type, ScalarExponent>(exponent));
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE Packet int_pow_lanewise(const Packet& x, const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar values[unpacket_traits<Packet>::size];
  pstore(values, x);
  for (Scalar& value : values) value = int_pow_double_word(value, exponent);
  return pload<Packet>(values);
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow_double_word(const Packet& x, const ScalarExponent& exponent,
                                                                 false_type) {
  return int_pow_double_word(x, exponent);
}

// A flushing packet is computed lane by lane on scalars, whose arithmetic does not flush, where it holds a subnormal
// base, which the comparisons, magnitudes and scalings of the base would all read as zero, or where a real x^-1 or x^2
// falls below the smallest normal: the scalar path rounds those once, as 1/x and x * x do.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow_double_word(const Packet& x, const ScalarExponent& exponent,
                                                                 true_type) {
  using Ops = repeated_squaring_ops<Packet>;
  if (Ops::any_subnormal(x)) return int_pow_lanewise(x, exponent);
  Packet r = int_pow_double_word(x, exponent);
  if (exponent_helper<ScalarExponent>::safe_abs(exponent) <= 2 && Ops::any_below_normal(x, r))
    return int_pow_lanewise(x, exponent);
  return r;
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow(const Packet& x, const ScalarExponent& exponent, true_type) {
#if EIGEN_ARCH_ARM
  return int_pow_double_word(x, exponent, flushes_subnormals<Packet>());
#else
  return int_pow_double_word(x, exponent);
#endif
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow(const Packet& x, const ScalarExponent& exponent, false_type) {
  return int_pow_plain(x, exponent);
}

template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet int_pow(const Packet& x, const ScalarExponent& exponent) {
  return int_pow(x, exponent, use_double_word<Packet>());
}

// Whether results are rounded up, down or toward zero. Only asked where a kernel would replace repeated squaring.
template <typename Packet, std::enable_if_t<!has_pow_kernel<Packet>::value, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool rounding_is_directed() {
  return false;
}
#ifdef EIGEN_VECTORIZE_SSE
template <typename Packet, std::enable_if_t<has_pow_kernel<Packet>::value, bool> = true>
EIGEN_STRONG_INLINE bool rounding_is_directed() {
  return (_mm_getcsr() & _MM_ROUND_MASK) != _MM_ROUND_NEAREST;
}
#endif

// The largest integer-valued floating-point exponent that repeated squaring handles; beyond it generic_pow takes
// over. Plain squaring is accurate to a few ulps only for small exponents.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool use_repeated_squaring(const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  if (!use_double_word<Packet>::value) return exponent <= ScalarExponent(7) && exponent >= ScalarExponent(-3);
  const ScalarExponent m = numext::abs(exponent);
  if (m <= ScalarExponent(max_packet_squaring_exponent<Packet>())) return true;
  // A kernel rounds |x|^y and sets the sign after it, which a directed rounding mode can tell from rounding x^y.
  return has_pow_kernel<Packet>::value && m <= ScalarExponent(max_squaring_exponent<Scalar>()) &&
         rounding_is_directed<Packet>();
}

// The same for an exponent of integer type, which repeated squaring handles exactly whatever its size: generic_pow
// only takes over where the exponent converts exactly to the base type.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool use_repeated_squaring_for_integer(const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  constexpr numext::uint64_t kExactLimit = numext::uint64_t(1) << numext::numeric_limits<Scalar>::digits;
  return exponent_helper<ScalarExponent>::safe_abs(exponent) > kExactLimit ||
         use_repeated_squaring<Packet>(static_cast<Scalar>(exponent));
}

template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::enable_if_t<!is_scalar<Packet>::value, bool> gen_pow(
    const Packet& x, const typename unpacket_traits<Packet>::type& exponent, Packet& result) {
  return pow_packet_result(x, pabs(x), pset1<Packet>(exponent), result);
}

// An integer exponent too large for repeated squaring.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE Packet huge_int_pow_outlined(const Packet& x, const Packet& exponent) {
  return generic_pow(x, exponent);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet huge_int_pow(const Packet& x,
                                                          const typename unpacket_traits<Packet>::type& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  const Packet y = pset1<Packet>(exponent);
  if (has_pow_kernel<Packet>::value) {
    // Knowing the parity, raise |x| to the power and set the sign. This spares the kernel the work for negative bases.
    const Scalar half = exponent * Scalar(0.5);
    // As bits: -ffast-math does not tell -0 from 0.
    using Bits = typename pow_bits<Scalar>::type;
    const Bits sign_bit = Bits(1) << (sizeof(Bits) * CHAR_BIT - 1);
    const Packet sign = pset1frombits<Packet>(numext::floor(half) == half ? Bits(0) : sign_bit);
    const Packet abs_x = pabs(x);
    Packet result;
    if (EIGEN_PREDICT_TRUE(pow_packet_result(abs_x, abs_x, y, result))) return pxor(result, pand(x, sign));
  }
  // The copy is made for the call only. Were the address of x itself taken, GCC would store x on every pass of the
  // squaring loop.
  const Packet base = x;
  return huge_int_pow_outlined(base, y);
}

template <typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::enable_if_t<is_scalar<Scalar>::value, bool> gen_pow(const Scalar& x,
                                                                                               const Scalar& exponent,
                                                                                               Scalar& result) {
  result = numext::pow(x, exponent);
  return false;
}

// Handle special cases for pow(x, exponent) where both base and exponent are
// floating point and the exponent is a non-integer scalar (uniform across all
// SIMD lanes). This allows us to use scalar branches on exponent properties.
// Reached from packetOp only, so the comparison masks are all ones and select a NaN or an infinity bitwise.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet handle_nonint_nonint_errors(const Packet& x, const Packet& powx,
                                                                         const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;
  const Packet cst_zero = pzero(x);
  const Packet cst_one = pset1<Packet>(Scalar(1));
  const Packet cst_inf = pinf<Packet>();
  const Packet cst_nan = pnan<Packet>();

  const Packet abs_x = pabs(x);

  // x < 0 with non-integer exponent -> NaN.
  Packet result = por(pow_nan_mask(Packet(pcmp_lt(x, cst_zero))), powx);

  if (!pow_isfinite(exponent)) {
    using Bits = pow_bits<ScalarExponent>;
    const typename Bits::type bits = pow_exponent_bits(exponent);
    if ((bits & Bits::magnitude) != Bits::infinity) {
      // pow(x, NaN) = NaN, except pow(+1, NaN) = 1.
      result = pselect(pcmp_eq(x, cst_one), cst_one, cst_nan);
    } else {
      // Exponent is +inf or -inf.
      const Packet abs_x_is_one = pcmp_eq(abs_x, cst_one);
      if (bits > 0) {
        // pow(x, +inf): |x| > 1 -> +inf, |x| < 1 -> 0, |x| == 1 -> 1.
        result = pand(pcmp_lt(cst_one, abs_x), cst_inf);
      } else {
        // pow(x, -inf): |x| < 1 -> +inf, |x| > 1 -> 0, |x| == 1 -> 1.
        result = pand(pcmp_lt(abs_x, cst_one), cst_inf);
      }
      // pow(+-1, +-inf) = 1.
      result = pselect(abs_x_is_one, cst_one, result);
    }
  } else {
    // Finite non-integer exponent.
    const Packet x_is_zero = pcmp_eq(x, cst_zero);
    const Packet abs_x_is_inf = pow_abs_isinf(abs_x);
    if (exponent < ScalarExponent(0)) {
      // pow(+-0, negative non-integer) = +inf. pow(+-inf, negative) = +0.
      result = pselect(x_is_zero, cst_inf, result);
      result = pselect(abs_x_is_inf, cst_zero, result);
    } else {
      // pow(+-0, positive non-integer) = +0. pow(+-inf, positive) = +inf.
      result = pselect(x_is_zero, cst_zero, result);
      result = pselect(abs_x_is_inf, cst_inf, result);
    }
  }

  // NaN base produces NaN. This overrides all cases above, but pow(NaN, 0) = 1
  // and pow(NaN, integer) are handled by the integer exponent path and never
  // reach this function.
  result = por(pow_nan_mask(Packet(pow_isnan(x))), result);

  return result;
}

// A non-integer exponent.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet nonint_pow(const Packet& x, const ScalarExponent& exponent) {
  Packet result;
  if (gen_pow(x, exponent, result)) return result;
  return handle_nonint_nonint_errors(x, result, exponent);
}
// The ways to compute x^y for a real x and a y common to all of x. The small integers are paths of their own, named by
// their value.
enum Path {
  InverseSquare = -2,
  Reciprocal = -1,
  Square = 2,
  Power3 = 3,
  Power4 = 4,
  Power5 = 5,
  Power6 = 6,
  Power7 = 7,
  Power8 = 8,
  Power16 = 16,
  RepeatedSquaring = 100,
  LargeInteger,
  NonInteger
};

// Whether an exponent is an integer that repeated squaring handles.
template <typename Packet, typename ScalarExponent,
          std::enable_if_t<!NumTraits<ScalarExponent>::IsInteger, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool takes_repeated_squaring(const ScalarExponent& exponent) {
  return pow_isfinite(exponent) && numext::floor(exponent) == exponent && use_repeated_squaring<Packet>(exponent);
}
template <typename Packet, typename ScalarExponent, std::enable_if_t<NumTraits<ScalarExponent>::IsInteger, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool takes_repeated_squaring(const ScalarExponent& exponent) {
  return !use_double_word<Packet>::value || use_repeated_squaring_for_integer<Packet>(exponent);
}
// Whether the exponent is the given small integer. The bits decide: under -ffast-math a NaN may compare equal
// to anything.
template <typename ScalarExponent, std::enable_if_t<!NumTraits<ScalarExponent>::IsInteger, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool exponent_is(const ScalarExponent& exponent, int value) {
  return pow_exponent_bits(exponent) ==
         numext::bit_cast<typename pow_bits<ScalarExponent>::type>(static_cast<ScalarExponent>(value));
}
template <typename ScalarExponent, std::enable_if_t<NumTraits<ScalarExponent>::IsInteger, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool exponent_is(const ScalarExponent& exponent, int value) {
  return exponent == static_cast<ScalarExponent>(value) && (value >= 0 || NumTraits<ScalarExponent>::IsSigned);
}
// x^2 and x^-1 are one operation, unless the packet flushes subnormal numbers and int_pow has to deal with them.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool is_square(const ScalarExponent& exponent) {
  return exponent_is(exponent, 2) && !flushes_subnormals<Packet>::value;
}
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool is_reciprocal(const ScalarExponent& exponent) {
  return exponent_is(exponent, -1) && !flushes_subnormals<Packet>::value;
}
// The path for an exponent that repeated squaring handles.
template <typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Path choose_squaring_path(const ScalarExponent& exponent) {
  const auto m = exponent_helper<ScalarExponent>::safe_abs(exponent);
  if (m > 16) return RepeatedSquaring;
  const int n = exponent_is_negative<ScalarExponent>::run(exponent) ? -static_cast<int>(m) : static_cast<int>(m);
  return n == -2 || n == -1 || (n >= 3 && n <= 8) || n == 16 ? static_cast<Path>(n) : RepeatedSquaring;
}
template <typename Packet, typename ScalarExponent,
          std::enable_if_t<!NumTraits<ScalarExponent>::IsInteger, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Path choose_path(const ScalarExponent& exponent) {
  if (is_square<Packet>(exponent)) return Square;
  if (takes_repeated_squaring<Packet>(exponent)) return choose_squaring_path(exponent);
  return pow_isfinite(exponent) && numext::floor(exponent) == exponent ? LargeInteger : NonInteger;
}
template <typename Packet, typename ScalarExponent, std::enable_if_t<NumTraits<ScalarExponent>::IsInteger, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Path choose_path(const ScalarExponent& exponent) {
  if (is_square<Packet>(exponent)) return Square;
  return takes_repeated_squaring<Packet>(exponent) ? choose_squaring_path(exponent) : LargeInteger;
}

// The steps of int_pow_steps for the bits of N from Bit down, without a loop for the compiler to unroll.
template <int N, int Bit>
struct fixed_steps {
  template <typename Ops, typename State>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void run(State& y, const State& base) {
    Ops::square(y);
    EIGEN_IF_CONSTEXPR ((N & Bit) != 0) Ops::multiply(y, base);
    fixed_steps<N, (Bit >> 1)>::template run<Ops>(y, base);
  }
};
template <int N>
struct fixed_steps<N, 0> {
  template <typename Ops, typename State>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void run(State&, const State&) {}
};

// x^N for a small N known at compile time, 1 < |N| <= 16. The operations are those of int_pow_double_word.
template <int N, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet fixed_int_pow(const Packet& x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using Bits = std::make_unsigned_t<typename make_integer<Scalar>::type>;
  using Ops = repeated_squaring_ops<Packet>;
  using L = numext::numeric_limits<Scalar>;
  constexpr int m = N < 0 ? -N : N;
  constexpr int top = m >= 16 ? 16 : m >= 8 ? 8 : m >= 4 ? 4 : 2;
  constexpr int second = top >> 1;
  // As in squaring_plan and int_pow_double_word.
  constexpr int range_log2 = -(L::min_exponent + L::digits) / m;
  constexpr Bits bound = Bits(L::max_exponent - 1 + range_log2) << (L::digits - 1);
  if (EIGEN_PREDICT_FALSE(!Ops::in_range(x, pset1frombits<Packet>(bound))))
    return int_pow_steps(x, squaring_plan<Scalar, int>(N), true_type());
  const typename Ops::State base = Ops::base(x, N < 0, false, m);
  typename Ops::State y = base;
  Ops::square_base(y, N < 0);
  EIGEN_IF_CONSTEXPR ((m & second) != 0) Ops::multiply(y, base);
  fixed_steps<m, (second >> 1)>::template run<Ops>(y, base);
  return y.hi;
}

// Computes x^exponent for an exponent of the given path. Holds what can be computed before the loop.
template <Path N, typename Scalar, typename ScalarExponent>
struct path_impl {
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE explicit path_impl(const ScalarExponent&) {}
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x) const {
    return run(x, bool_constant < use_double_word<Packet>::value && !flushes_subnormals<Packet>::value > ());
  }

 private:
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, true_type) const {
    return fixed_int_pow<static_cast<int>(N)>(x);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, false_type) const {
    return int_pow(x, static_cast<int>(N));
  }
};
template <typename Scalar, typename ScalarExponent>
struct path_impl<Square, Scalar, ScalarExponent> {
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE explicit path_impl(const ScalarExponent&) {}
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x) const {
    return pmul(x, x);
  }
};
template <typename Scalar, typename ScalarExponent>
struct path_impl<Reciprocal, Scalar, ScalarExponent> {
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE explicit path_impl(const ScalarExponent&) {}
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x) const {
    return int_pow(x, -1);
  }
};
template <typename Scalar, typename ScalarExponent>
struct path_impl<RepeatedSquaring, Scalar, ScalarExponent> {
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE explicit path_impl(const ScalarExponent& exponent)
      : m_exponent(exponent), m_plan(exponent) {}
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x) const {
    return run(x, bool_constant < use_double_word<Packet>::value && !flushes_subnormals<Packet>::value > ());
  }

 private:
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, true_type) const {
    return int_pow_double_word(x, m_plan);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, false_type) const {
    return int_pow(x, m_exponent);
  }
  const ScalarExponent m_exponent;
  const squaring_plan<Scalar, ScalarExponent> m_plan;
};
template <typename Scalar, typename ScalarExponent>
struct path_impl<LargeInteger, Scalar, ScalarExponent> {
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE explicit path_impl(const ScalarExponent& exponent)
      : m_exponent(static_cast<Scalar>(exponent)) {}
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x) const {
    return huge_int_pow(x, m_exponent);
  }

 private:
  const Scalar m_exponent;
};
template <typename Scalar, typename ScalarExponent>
struct path_impl<NonInteger, Scalar, ScalarExponent> {
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE explicit path_impl(const ScalarExponent& exponent)
      : m_exponent(static_cast<Scalar>(exponent)) {}
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x) const {
    return nonint_pow(x, m_exponent);
  }

 private:
  const Scalar m_exponent;
};

// Where the path is not chosen before the loop, i.e. inside a larger expression, only repeated squaring is inlined. The
// kernel would take registers and inlining budget from it.
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE Packet long_path_outlined(const Packet& x,
                                                              pow_exponent_arg<ScalarExponent> exponent) {
  const auto y = static_cast<typename unpacket_traits<Packet>::type>(exponent);
  return choose_path<Packet>(exponent) == LargeInteger ? huge_int_pow(x, y) : nonint_pow(x, y);
}
template <typename Packet, typename ScalarExponent>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run_any_path(const Packet& x, const ScalarExponent& exponent) {
  if (is_square<Packet>(exponent)) return pmul(x, x);
  if (takes_repeated_squaring<Packet>(exponent)) return int_pow(x, exponent);
  // A copy, for the reason given at huge_int_pow. The exponent goes by value for the same reason.
  const Packet base = x;
  return long_path_outlined<Packet, ScalarExponent>(base, exponent);
}

template <typename Packet, typename ScalarExponent,
          std::enable_if_t<NumTraits<typename unpacket_traits<Packet>::type>::IsSigned, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet handle_negative_exponent(const Packet& x, const ScalarExponent& exponent) {
  using Scalar = typename unpacket_traits<Packet>::type;

  // signed integer base, signed integer exponent case

  // This routine handles negative exponents.
  // The return value is either 0, 1, or -1.
  Packet cst_pos_one = pset1<Packet>(Scalar(1));
  const bool exponent_is_odd = exponent % ScalarExponent(2) != ScalarExponent(0);
  const Packet exp_is_odd = exponent_is_odd ? ptrue<Packet>(x) : pzero<Packet>(x);

  const Packet abs_x = pabs(x);
  const Packet abs_x_is_one = pcmp_eq(abs_x, cst_pos_one);

  Packet result = pselect(exp_is_odd, x, abs_x);
  result = pselect(abs_x_is_one, result, pzero<Packet>(x));
  return result;
}

template <typename Packet, typename ScalarExponent,
          std::enable_if_t<!NumTraits<typename unpacket_traits<Packet>::type>::IsSigned, bool> = true>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet handle_negative_exponent(const Packet& x, const ScalarExponent&) {
  using Scalar = typename unpacket_traits<Packet>::type;

  // unsigned integer base, signed integer exponent case

  // This routine handles negative exponents.
  // The return value is either 0 or 1

  const Scalar pos_one = Scalar(1);

  const Packet cst_pos_one = pset1<Packet>(pos_one);

  const Packet x_is_one = pcmp_eq(x, cst_pos_one);

  return pand(x_is_one, x);
}

}  // end namespace unary_pow

template <typename Packet, typename ScalarExponent,
          bool BaseIsIntegerType = NumTraits<typename unpacket_traits<Packet>::type>::IsInteger,
          bool ExponentIsIntegerType = NumTraits<ScalarExponent>::IsInteger,
          bool ExponentIsSigned = NumTraits<ScalarExponent>::IsSigned>
struct unary_pow_impl;

template <typename Packet, typename ScalarExponent, bool ExponentIsSigned>
struct unary_pow_impl<Packet, ScalarExponent, false, false, ExponentIsSigned> {
  using Scalar = typename unpacket_traits<Packet>::type;
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, const ScalarExponent& exponent) {
    return unary_pow::run_any_path(x, exponent);
  }
};

template <typename Packet, typename ScalarExponent, bool ExponentIsSigned>
struct unary_pow_impl<Packet, ScalarExponent, false, true, ExponentIsSigned> {
  using Scalar = typename unpacket_traits<Packet>::type;
  // Only real float and double bases with double-word support fall back to generic_pow for large exponents:
  // complex bases have no vectorized generic_pow, and the bases left without double-word support (half,
  // bfloat16, the GPU packets, the MSA and HVX float packets) have no packet generic_pow either, so their
  // squaring loop -- at most 64 steps -- is all there is.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, const ScalarExponent& exponent) {
    return run(x, exponent,
               bool_constant < unary_pow::use_double_word<Packet>::value && !NumTraits<Scalar>::IsComplex > ());
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, const ScalarExponent& exponent, true_type) {
    return unary_pow::run_any_path(x, exponent);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& x, const ScalarExponent& exponent, false_type) {
    return unary_pow::int_pow(x, exponent);
  }
};

template <typename Packet, typename ScalarExponent>
struct unary_pow_impl<Packet, ScalarExponent, true, true, true> {
  using Scalar = typename unpacket_traits<Packet>::type;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& x, const ScalarExponent& exponent) {
    if (exponent < ScalarExponent(0)) {
      return unary_pow::handle_negative_exponent(x, exponent);
    } else {
      return unary_pow::int_pow_wrapping(x, exponent);
    }
  }
};

template <typename Packet, typename ScalarExponent>
struct unary_pow_impl<Packet, ScalarExponent, true, true, false> {
  using Scalar = typename unpacket_traits<Packet>::type;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet run(const Packet& x, const ScalarExponent& exponent) {
    return unary_pow::int_pow_wrapping(x, exponent);
  }
};

}  // end namespace internal
}  // end namespace Eigen

#endif  // EIGEN_ARCH_GENERIC_PACKET_MATH_POW_H
