// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_ARCH_GENERIC_PACKET_MATH_LOG_H
#define EIGEN_ARCH_GENERIC_PACKET_MATH_LOG_H

// IWYU pragma: private
#include "../../InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

//----------------------------------------------------------------------
// Logarithms: log, log2, log10 and log1p, and the core of asinh, acosh and atanh
//----------------------------------------------------------------------
//
// A positive x is split into 2^e (1 + f) with 1 + f in [sqrt(1/2), sqrt(2)), where f is exact. Then
//   log_b(x) = e K + C log(1 + f),  K = log_b(2), C = 1 / ln(b).
//
// Float with FMA takes C log(1 + f) = C f + f^2 P(f) with P written as a composition of polynomials, which gives degree
// 13 or 14 for 8 products including the one with f^2. All other packets start from r = f / (2 + f):
//   log(1 + f) = 2 atanh(r) = 2 r + r z S(z),  z = r^2,
// where the identity 2 r = f - r f turns the leading term into the exact f. The last sum rounds e K + f, and everything
// before it is small. That keeps the errors below 1 ulp in round-to-nearest if divisions are correctly rounded.

enum class LogBase { kE, k2, k10 };

// A small dx added to x = 2^e (1 + f) reaches the core as 2^(1-e) dx or as dx / x.
enum class LogCorrection { kNone, kScaled, kRelative };

// den is 2 + f and e is in units of plog_exponent_unit. Only plog_split with NeedScale sets scale, and the caller sets
// correction, whose meaning is the LogCorrection given to the core.
template <typename Packet>
struct plog_parts {
  Packet f, den, e, scale, correction;
};

// In float the exponent stays where it is in the bit pattern, which saves a shift, and every constant that e is
// multiplied by takes the factor 2^-23.
template <typename Scalar>
struct plog_exponent_unit;
template <>
struct plog_exponent_unit<float> {
  static constexpr float value = 1.1920928955078125e-07f;
};
template <>
struct plog_exponent_unit<double> {
  static constexpr double value = 1.0;
};

// Adding kOffset to the bits of x moves infinity, NaN and negative numbers (in double all but the largest ones) to
// integers below kStep, and zero and subnormal numbers below the smallest normal one, kOffset + kStep. In double it
// also makes the exponent field change at sqrt(1/2) 2^k instead of 2^k, which plog_split needs.
template <typename Scalar>
struct plog_format;
template <>
struct plog_format<float> {
  using Bits = numext::int32_t;
  static constexpr int kMantissaBits = std::numeric_limits<float>::digits - 1;
  static constexpr Bits kStep = Bits(1) << kMantissaBits;
  static constexpr Bits kOne = 0x3f800000, kSqrtHalf = 0x3f3504f3, kOffset = kStep;
};
template <>
struct plog_format<double> {
  using Bits = numext::int64_t;
  static constexpr int kMantissaBits = std::numeric_limits<double>::digits - 1;
  static constexpr Bits kStep = Bits(1) << kMantissaBits;
  static constexpr Bits kOne = 0x3ff0000000000000LL, kSqrtHalf = 0x3fe6a09e667f3bcdLL;
  static constexpr Bits kOffset = kOne - kSqrtHalf + kStep;
};
// plog_any_special<Packet2d> comes before this file and repeats two numbers.
static_assert(plog_format<double>::kOffset == 0x00195f619980c433LL &&
                  ((plog_format<double>::kOffset + plog_format<double>::kStep) >> 32) + 1 == 0x00295f62,
              "Update plog_any_special<Packet2d> in arch/SSE/MathFunctions.h");

template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool plog_any_special_impl(const Packet& x, true_type /*integer packet*/) {
  using PacketI = typename unpacket_traits<Packet>::integer_packet;
  using Format = plog_format<typename unpacket_traits<Packet>::type>;
  using Bits = typename Format::Bits;
  // In the form of plog_bits_add, so that the compiler shares the operation with plog_split.
  const PacketI shifted = psub(preinterpret<PacketI>(x), pset1<PacketI>(Bits(-Format::kOffset)));
  return predux_any(preinterpret<Packet>(pcmp_lt(shifted, pset1<PacketI>(Bits(Format::kOffset + Format::kStep)))));
}
// Packet4d without AVX2.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool plog_any_special_impl(const Packet& x, false_type) {
  // With -ffast-math a comparison with the largest number or a search for NaN could be dropped.
  const Packet normal_mask = pand(pcmp_le(pset1<Packet>((std::numeric_limits<double>::min)()), x),
                                  pcmp_lt(x, pset1<Packet>(8.98846567431158e307)));  // 2^1023
  return !predux_all(normal_mask);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool plog_any_special(const Packet& x) {
  return plog_any_special_impl(x, bool_constant<packet_has_integer_packet<Packet>::value>());
}

// The double in the bits of an integer 0 <= biased < 2^12, minus bias.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_exponent(const Packet& biased, int bias) {
  // Not every target converts 64-bit integers. As the low bits of 2^52 they need no conversion.
  constexpr double kTwo52 = 4503599627370496.0;
  Packet e = por(biased, pset1<Packet>(+kTwo52));
  e = psub(e, pset1<Packet>(kTwo52 + bias));
  pbarrier(e);  // Keep -ffast-math from combining the bias with a small logarithm.
  return e;
}

// bits + kAdd for the bits of a double.
template <numext::int64_t kAdd, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_bits_add(const Packet& bits) {
  return unary_pow::exponent_bits_sub(bits, pset1frombits<Packet>(static_cast<numext::uint64_t>(-kAdd)));
}

// Splits positive, normal, finite x. Other lanes get meaningless numbers. scaled() returns 2^(1-e) a and needs a split
// with NeedScale.
template <typename Packet, typename Scalar = typename unpacket_traits<Packet>::type>
struct plog_split;

template <typename Packet>
struct plog_split<Packet, float> {
  template <bool NeedScale>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void run(const Packet& x, plog_parts<Packet>& p) {
    using PacketI = typename unpacket_traits<Packet>::integer_packet;
    using Format = plog_format<float>;
    const Packet one = pset1<Packet>(1.0f);
    const PacketI x_bits = preinterpret<PacketI>(x);
    // The part above the mantissa changes at sqrt(1/2) 2^k instead of 2^k.
    const PacketI steps = pand(psub(x_bits, pset1<PacketI>(numext::int32_t(Format::kSqrtHalf))),
                               pset1<PacketI>(numext::int32_t(-Format::kStep)));
    const Packet m = preinterpret<Packet>(psub(x_bits, steps));
    p.e = pcast<PacketI, Packet>(steps);
    p.f = psub(m, one);
    p.den = padd(m, one);
    EIGEN_IF_CONSTEXPR (NeedScale) {
      p.scale = preinterpret<Packet>(psub(pset1<PacketI>(numext::int32_t(Format::kOne + Format::kStep)), steps));
    }
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet scaled(const plog_parts<Packet>& p, const Packet& a) {
    return pmul(a, p.scale);
  }
};

template <typename Packet>
struct plog_split<Packet, double> {
  template <bool NeedScale>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void run(const Packet& x, plog_parts<Packet>& p) {
    using Format = plog_format<double>;
    const Packet one = pset1<Packet>(1.0);
    const Packet shifted = plog_bits_add<Format::kOffset>(x);
    p.e = plog_exponent(unary_pow::exponent_bits_shift_right(shifted), 1024);
    const Packet mantissa = pand(shifted, pset1frombits<Packet>(numext::uint64_t(Format::kStep - 1)));
    const Packet m = plog_bits_add<Format::kSqrtHalf>(mantissa);
    p.f = psub(m, one);
    p.den = padd(m, one);
    EIGEN_IF_CONSTEXPR (NeedScale) {
      p.scale = unary_pow::exponent_bits_sub(psignmask<Packet>(), unary_pow::exponent_bits_sub(shifted, mantissa));
    }
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet scaled(const plog_parts<Packet>& p, const Packet& a) {
    return pmul(a, p.scale);
  }
};

// Splits all positive finite x, without p.scale, and returns whether plog_special_values has to look at the result.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE bool plog_split_any(const Packet& x, plog_parts<Packet>& p) {
  plog_split<Packet>::template run<false>(x, p);
  if (EIGEN_PREDICT_TRUE(!plog_any_special(x))) return false;
  // Split again with subnormal x multiplied by a power of 2. As the mantissa of 1 + 2^k x they need no operation on
  // subnormal numbers, which is slow on many processors and gives 0 where they are flushed.
  using Scalar = typename unpacket_traits<Packet>::type;
  const Packet one = pset1<Packet>(Scalar(1));
  const Packet subnormal = pcmp_lt(x, pset1<Packet>((std::numeric_limits<Scalar>::min)()));
  // Only for these lanes: other x could become a signaling NaN.
  Packet one_plus = por(pand(x, subnormal), one);
  pbarrier(one_plus);
  plog_split<Packet>::template run<false>(pselect(subnormal, psub(one_plus, one), x), p);
  constexpr Scalar kShift = Scalar(1 - std::numeric_limits<Scalar>::min_exponent) / plog_exponent_unit<Scalar>::value;
  p.e = psub(p.e, pand(subnormal, pset1<Packet>(+kShift)));
  return true;
}

// log(x) = NaN for x < 0 or NaN, -inf for x = 0 and inf for x = inf.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_special_values(const Packet& x, const Packet& result) {
  const Packet cst_pos_inf = pinf<Packet>();
  const Packet cst_minus_inf = por(psignmask<Packet>(), cst_pos_inf);
  const Packet invalid_mask = pcmp_lt_or_nan(x, pzero(x));
  const Packet pos_inf_mask = pcmp_eq(x, cst_pos_inf);
  Packet y = pselect(pos_inf_mask, cst_pos_inf, por(result, invalid_mask));
  y = pselect(pcmp_eq(x, pzero(x)), cst_minus_inf, y);
  EIGEN_FAST_MATH_CONSTANT_BARRIER(y);
  return y;
}

//----------------------------------------------------------------------
// Constants and series
//----------------------------------------------------------------------

// A name with Lo holds what is missing in the constant before it. The Short constants have so few bits that their
// product with e is exact. kLead is a number close to C with few bits, and kLeadRest = 2 (C - kLead).
template <typename Scalar, LogBase Base>
struct plog_constants;
template <>
struct plog_constants<double, LogBase::kE> {
  static constexpr double kScale = 1.0;
  static constexpr double kExpShort = 0.6931471805598903, kExpShortLo = 5.497923018708371e-14;
  static constexpr double kLead = 1.0, kLeadRest = 0.0;
};
template <>
struct plog_constants<double, LogBase::k2> {
  static constexpr double kScale = 1.4426950408889634;
  static constexpr double kExpShort = 1.0, kExpShortLo = 0.0;
  static constexpr double kLead = 1.453125, kLeadRest = -0.020859918222073184;
};
template <>
struct plog_constants<double, LogBase::k10> {
  static constexpr double kScale = 0.4342944819032518;
  static constexpr double kExpShort = 0.30102999566395283, kExpShortLo = 2.8363394551044964e-14;
  static constexpr double kLead = 0.44140625, kLeadRest = -0.014223536193496344;
};
template <>
struct plog_constants<float, LogBase::kE> {
  static constexpr float kScale = 1.0f;
  static constexpr float kExp = 0.693147181f, kExpShort = 0.693145752f, kExpShortLo = 1.42860677e-06f;
};
template <>
struct plog_constants<float, LogBase::k2> {
  static constexpr float kScale = 1.44269502f;
  static constexpr float kExpShort = 1.0f, kExpShortLo = 0.0f;
};
template <>
struct plog_constants<float, LogBase::k10> {
  static constexpr float kScale = 0.434294492f;
  static constexpr float kExpShort = 0.301025391f, kExpShortLo = 4.60503907e-06f;
};

// C S(z) with S(z) = (2 atanh(sqrt(z)) / sqrt(z) - 2) / z for 0 <= z <= b = (3 - 2 sqrt(2))^2. Sollya 8.0, prec = 200,
// with n = 7 and d = 53 for double, n = 3 and d = 24 for float:
//   fpminimax(C * (2 * atanh(sqrt(x)) / sqrt(x) - 2), [|1, ..., n|], [|d...|], [1b-40; b], absolute, floating);
// For C = 1 the absolute error of z S(z) is 2.5e-18 in double and 1.6e-9 in float.
template <typename Scalar, LogBase Base>
struct plog_series;
// A polynomial of degree 6 as (u t + c4) (w t + c5) + c6 with u = z + c0, w = c2 z + c3 and t = z u + c1: as many
// operations as in Horner's scheme, in a chain of four instead of six. Comparing powers of z with the polynomial of
// plog_series gives c0 to c6, which reproduce its coefficients to 2.3e-16.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_two_cubics(const Packet& z, const double* c) {
  const Packet u = padd(z, pset1<Packet>(c[0]));
  const Packet w = pmadd(z, pset1<Packet>(c[2]), pset1<Packet>(c[3]));
  const Packet t = pmadd(z, u, pset1<Packet>(c[1]));
  return pmadd(pmadd(u, t, pset1<Packet>(c[4])), pmadd(w, t, pset1<Packet>(c[5])), pset1<Packet>(c[6]));
}
template <>
struct plog_series<double, LogBase::kE> {
  template <typename Packet>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& z) {
    constexpr double coeffs[] = {0.7985415815614184,   1.287710116966928,  0.14795594023383823, -0.20130602407165094,
                                 -0.06952340734426365, 0.4521492271445361, 0.481696201733437};
    return plog_two_cubics(z, coeffs);
  }
};
template <>
struct plog_series<double, LogBase::k2> {
  template <typename Packet>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& z) {
    constexpr double coeffs[] = {0.7985411628245837,   1.2877095615155394, 0.21345552745131605, -0.29042350056456506,
                                 -0.06952330788363292, 0.6523138386633034, 0.6949408056769589};
    return plog_two_cubics(z, coeffs);
  }
};
template <>
struct plog_series<double, LogBase::k10> {
  template <typename Packet>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& z) {
    constexpr double coeffs[] = {0.7985258961057793,   1.287689323004936,   0.06425899817567236, -0.08742945376009802,
                                 -0.06951968387099713, 0.19637032103890037, 0.20919895224091523};
    return plog_two_cubics(z, coeffs);
  }
};
template <>
struct plog_series<float, LogBase::kE> {
  template <typename Packet>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& z) {
    constexpr float coeffs[] = {0.298707962f, 0.399775833f, 0.666667759f};
    return ppolevl<Packet, 2>::run(z, coeffs);
  }
};
template <>
struct plog_series<float, LogBase::k2> {
  template <typename Packet>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& z) {
    constexpr float coeffs[] = {0.430900782f, 0.576756537f, 0.961798251f};
    return ppolevl<Packet, 2>::run(z, coeffs);
  }
};
template <>
struct plog_series<float, LogBase::k10> {
  template <typename Packet>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& z) {
    constexpr float coeffs[] = {0.129724875f, 0.173620537f, 0.289530128f};
    return ppolevl<Packet, 2>::run(z, coeffs);
  }
};

// z C S(z) without FMA. In double, where a sum is an instruction of its own anyway, S is adapted (Knuth, The Art of
// Computer Programming, vol. 2, section 4.6.4) to take 5 products instead of 7: S(z) = s V(z) with
//   V = ((u + a1) (w + a2) + a3) (u + a4) + a5,  w = z (z + a0),  u = w + z.
// s is the leading coefficient of plog_series<double, LogBase::kE>, and a0 to a5 follow from that polynomial.
template <LogBase Base, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_scaled_series_no_fma(const Packet& z, float) {
  return pmul(z, plog_series<float, Base>::run(z));
}
template <LogBase Base, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_scaled_series_no_fma(const Packet& z, double) {
  constexpr double kScale = 0.14795594023383823 * plog_constants<double, Base>::kScale;
  const Packet w = pmul(z, padd(z, pset1<Packet>(-0.32165204669821773)));
  const Packet u = padd(w, z);
  const Packet t = pmadd(padd(u, pset1<Packet>(-1.3403373703178305)), padd(w, pset1<Packet>(1.2200625806858818)),
                         pset1<Packet>(3.161135965217839));
  const Packet v = pmadd(t, padd(u, pset1<Packet>(1.325487830650302)), pset1<Packet>(2.483362893314651));
  return pmul(pmul(z, pset1<Packet>(+kScale)), v);
}

// P with C log(1 + f) = C f + f^2 P(f), from f and w = f^2, for 1 + f in [sqrt(1/2), sqrt(2)). The coefficients enter
// nonlinearly, so there is no minimax algorithm. They start from a least-squares fit of the formula with the rounded C.
// A random search then moves them, evaluating the rounded function on every float where its error can be large. Largest
// error in ULP: log 0.93, log2 0.96, log10 0.98, log1p 0.94, asinh and acosh 0.90.
template <typename Coefficients>
struct plog_composition_deg14 {
  template <typename Packet>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& f, const Packet& w) {
    const Packet u = pmadd(w, pset1<Packet>(+Coefficients::s), f);
    Packet q = pmadd(w, pset1<Packet>(+Coefficients::c0), pset1<Packet>(+Coefficients::c1));
    q = pmadd(q, f, pset1<Packet>(+Coefficients::c2));
    q = pmadd(q, u, pset1<Packet>(+Coefficients::c3));
    q = pmadd(q, q, pset1<Packet>(+Coefficients::c4));
    return pmadd(q, u, pset1<Packet>(+Coefficients::c5));
  }
};
struct plog_composition_deg13 {
  template <typename Packet>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet run(const Packet& f, const Packet& w) {
    const Packet t = pmadd(f, pset1<Packet>(0.320251822f), pset1<Packet>(-0.342879832f));
    const Packet u = pmadd(w, t, f);
    Packet q = pmadd(u, pset1<Packet>(0.0721232221f), pset1<Packet>(-0.0629835948f));
    q = pmadd(q, w, pset1<Packet>(-0.135727525f));
    q = pmadd(q, u, pset1<Packet>(0.33333686f));
    return pmadd(q, u, pset1<Packet>(-0.499999821f));
  }
};
struct plog2_coefficients {
  static constexpr float s = -0.379771411f, c0 = 0.145225376f, c1 = 0.095695205f, c2 = -0.314242184f, c3 = 0.283318222f,
                         c4 = 0.400635779f, c5 = -0.721347332f;
};
struct plog10_coefficients {
  static constexpr float s = -0.379825026f, c0 = 0.0779403374f, c1 = 0.0534053855f, c2 = -0.171455815f,
                         c3 = 0.156278968f, c4 = 0.120342076f, c5 = -0.217147246f;
};
struct plog1p_coefficients {
  static constexpr float s = -0.379811913f, c0 = 0.119638465f, c1 = 0.0803503469f, c2 = -0.260892957f,
                         c3 = 0.236502409f, c4 = 0.277403325f, c5 = -0.49999997f;
};
// asinh and acosh, whose correction is larger than that of log1p.
struct plog_root_coefficients {
  static constexpr float s = -0.37981385f, c0 = 0.119665027f, c1 = 0.0803478435f, c2 = -0.260890245f, c3 = 0.236503407f,
                         c4 = 0.277402967f, c5 = -0.5f;
};
template <LogBase Base>
struct plog_composition;
template <>
struct plog_composition<LogBase::kE> : plog_composition_deg13 {};
template <>
struct plog_composition<LogBase::k2> : plog_composition_deg14<plog2_coefficients> {};
template <>
struct plog_composition<LogBase::k10> : plog_composition_deg14<plog10_coefficients> {};

//----------------------------------------------------------------------
// e K + C log(1 + f + dx)
//----------------------------------------------------------------------

// The barriers keep -ffast-math from undoing the sums and the split constants.

template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_add_exponent(const Packet& e, const Packet& y, float) {
  return pmadd(e, pset1<Packet>(+plog_exponent_unit<float>::value), y);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_add_exponent(const Packet& e, const Packet& y, double) {
  return padd(e, y);
}

// dx / (1 + f) from 2^(1-e) dx: 1 / (1 + f) = 1 - 2 r + 2 r^2 - ..., and two digits are enough.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_relative_factor(const Packet& r, const Packet& z) {
  using Scalar = typename unpacket_traits<Packet>::type;
  return padd(psub(z, r), pset1<Packet>(Scalar(0.5)));
}

// Float with FMA.
template <LogBase Base, LogCorrection Correction, typename Composition = plog_composition<Base>, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_core_composition(const plog_parts<Packet>& p) {
  using Constants = plog_constants<float, Base>;
  constexpr float kUnit = plog_exponent_unit<float>::value;
  const Packet w = pmul(p.f, p.f);
  const Packet q = Composition::run(p.f, w);
  const Packet cst_c = pset1<Packet>(+Constants::kScale);
  EIGEN_IF_CONSTEXPR (Base == LogBase::k2) {
    Packet y = pmul(w, q);
    pbarrier(y);
    y = pmadd(p.f, cst_c, y);
    pbarrier(y);
    return plog_add_exponent(p.e, y, float());
  } else EIGEN_IF_CONSTEXPR (Base == LogBase::k10) {
    // f^2 P goes into the multiply-add, because it is the larger one of the two products.
    Packet y = pmadd(w, q, pmul(p.e, pset1<Packet>(Constants::kExpShortLo * kUnit)));
    pbarrier(y);
    y = pmadd(p.f, cst_c, y);
    pbarrier(y);
    return pmadd(p.e, pset1<Packet>(Constants::kExpShort * kUnit), y);
  } else {
    Packet y;
    EIGEN_IF_CONSTEXPR (Correction == LogCorrection::kNone) {
      y = pmadd(w, q, p.f);
    } else {
      Packet tail = pmadd(w, q, p.correction);
      pbarrier(tail);
      y = padd(p.f, tail);
    }
    return pmadd(p.e, pset1<Packet>(plog_constants<float, LogBase::kE>::kExp * kUnit), y);
  }
}

// Double with FMA. For any number A
//   C log(1 + f) = A f + r (z C S(z) + 2 (C - A) - A f).
// f is exact, and the last multiply-add rounds A f only together with the rest. A close to C keeps the rest small.
// A = 1 for log needs no product; the A of the other two has at most 9 bits.
// The operations after the division decide the speed on many Arm processors, so they are as few as possible.
template <LogBase Base, LogCorrection Correction, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_core_fma(const plog_parts<Packet>& p, const Packet& r) {
  using Constants = plog_constants<double, Base>;
  const Packet z = pmul(r, r);
  EIGEN_IF_CONSTEXPR (Base == LogBase::kE) {
    // f - (r f + small) with the small terms negated: in the directed rounding modes the last two errors partly cancel.
    const Packet cst_lo = pset1<Packet>(-Constants::kExpShortLo);
    Packet small;
    EIGEN_IF_CONSTEXPR (Correction == LogCorrection::kScaled) {
      // The correction times plog_relative_factor in two parts.
      small = pmsub(p.e, cst_lo, pmul(p.correction, pset1<Packet>(0.5)));
      small = pnmadd(p.correction, psub(z, r), small);
    } else {
      small = pmul(p.e, cst_lo);
    }
    Packet rz = pmul(r, z);
    pbarrier(rz);  // Clang would otherwise negate r in an operation of its own.
    small = pnmadd(rz, plog_series<double, Base>::run(z), small);
    const Packet y = psub(p.f, pmadd(r, p.f, small));
    return pmadd(p.e, pset1<Packet>(+Constants::kExpShort), y);
  } else {
    const Packet lead = pset1<Packet>(+Constants::kLead);
    const Packet series = pmadd(z, plog_series<double, Base>::run(z), pset1<Packet>(+Constants::kLeadRest));
    const Packet q = pnmadd(p.f, lead, series);
    EIGEN_IF_CONSTEXPR (Base == LogBase::k2) {
      Packet y = pmadd(p.f, lead, pmul(r, q));
      pbarrier(y);
      return padd(p.e, y);
    } else {
      const Packet rest = pmadd(r, q, pmul(p.e, pset1<Packet>(+Constants::kExpShortLo)));
      return pmadd(p.e, pset1<Packet>(+Constants::kExpShort), pmadd(p.f, lead, rest));
    }
  }
}

// Without FMA. The head A f is exact with A = 1 for log, 3/2 for log2 and one of three values for log10: f is a
// multiple of half an epsilon with 3 |f| < 1 below 1, and a multiple of epsilon with 3 f < 2 above. The tail is the
// rest of the identity above, arranged so that no large number is rounded.
template <LogBase Base, LogCorrection Correction, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_core_no_fma(const plog_parts<Packet>& p, const Packet& r) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using Constants = plog_constants<Scalar, Base>;
  constexpr Scalar kUnit = plog_exponent_unit<Scalar>::value;
  const Packet z = pmul(r, r);
  const Packet series = plog_scaled_series_no_fma<Base>(z, Scalar());
  Packet head = p.f, tail;
  EIGEN_IF_CONSTEXPR (Base == LogBase::kE && std::is_same<Scalar, double>::value) {
    // The small terms first, then r f, which is larger.
    tail = pmul(p.e, pset1<Packet>(Constants::kExpShortLo * kUnit));
    EIGEN_IF_CONSTEXPR (Correction == LogCorrection::kScaled) {
      tail = padd(pmul(p.correction, plog_relative_factor(r, z)), tail);
    }
    tail = psub(padd(pmul(r, series), tail), pmul(r, p.f));
  } else {
    EIGEN_IF_CONSTEXPR (Base == LogBase::kE && EIGEN_ARCH_ARM) {
      // 32-bit Arm NEON divides by multiplying with an approximate reciprocal. With g = f^2 / 2 and r f = (1 - r) g the
      // error of r is multiplied by a number of order f^2 instead of f.
      const Packet g = pmul(p.f, pmul(p.f, pset1<Packet>(Scalar(0.5))));
      tail = pmul(r, padd(series, g));
      EIGEN_IF_CONSTEXPR (Correction == LogCorrection::kRelative) tail = padd(tail, p.correction);
      tail = psub(tail, g);
    } else EIGEN_IF_CONSTEXPR (Base == LogBase::kE) {
      tail = pmul(r, psub(series, head));
      EIGEN_IF_CONSTEXPR (Correction == LogCorrection::kRelative) tail = padd(tail, p.correction);
    } else EIGEN_IF_CONSTEXPR (Base == LogBase::k2) {
      // r (z C S + 2 (C - A) + g) - g with g = A f^2 / 2: since r f = (1 - r) f^2 / 2, this moves the largest part of
      // the tail out of the product with r.
      head = pmul(p.f, pset1<Packet>(Scalar(1.5)));
      const Packet g = pmul(p.f, pmul(p.f, pset1<Packet>(Scalar(0.75))));
      Packet q = padd(g, pset1<Packet>(Scalar(-0.11460991822207318)));
      pbarrier(q);
      tail = psub(pmul(r, padd(q, series)), g);
    } else {
      // A is the multiple of 1/16 next to 7/16 - 0.2222 f: 1/2 for f < -0.1407, 7/16 up to f = 0.1406, then 3/8. So A
      // is close to log10(1 + f) / f everywhere, which keeps the tail small, and A f stays exact: 7 |f| < 1 where A is
      // 7/16. The formula holds for every A.
      constexpr bool kIsDouble = std::is_same<Scalar, double>::value;
      // 3/2 2^52 / 16 or 3/2 2^23 / 16: the sum with it is rounded to a multiple of 1/16.
      const Packet shift = pset1<Packet>(kIsDouble ? Scalar(422212465065984.0) : Scalar(786432.0));
      Packet d = padd(pmul(p.f, pset1<Packet>(Scalar(-0.2222))), shift);
      pbarrier(d);
      d = psub(d, shift);  // A - 7/16
      pbarrier(d);
      head = pmul(p.f, padd(d, pset1<Packet>(Scalar(0.4375))));
      Packet q = psub(psub(pset1<Packet>(Scalar(-0.006411036193496345)), padd(d, d)), head);
      pbarrier(q);
      tail = pmul(r, padd(q, series));
    }
    EIGEN_IF_CONSTEXPR (Base != LogBase::k2) {
      tail = padd(tail, pmul(p.e, pset1<Packet>(Constants::kExpShortLo * kUnit)));
    }
  }
  pbarrier(tail);
  Packet y = padd(head, tail);
  pbarrier(y);
  EIGEN_IF_CONSTEXPR (Base == LogBase::k2) {
    return plog_add_exponent(p.e, y, Scalar());
  } else {
    return padd(pmul(p.e, pset1<Packet>(Constants::kExpShort * kUnit)), y);
  }
}

// The leading half of the digits of a. The product of two such numbers is exact. Truncation is enough here and takes
// one operation instead of the four of veltkamp_splitting.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_high_part(const Packet& a) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using ScalarUI = typename make_unsigned<typename plog_format<Scalar>::Bits>::type;
  constexpr int kDropped = (plog_format<Scalar>::kMantissaBits + 2) / 2;
  return pand(a, pset1frombits<Packet>(static_cast<ScalarUI>(~ScalarUI(0) << kDropped)));
}

// The core for the given scalar type, with and without FMA.
template <LogBase Base, LogCorrection Correction, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_core(const plog_parts<Packet>& p, float, true_type) {
  using Composition = std::conditional_t<Correction == LogCorrection::kNone, plog_composition<Base>,
                                         plog_composition_deg14<plog1p_coefficients>>;
  return plog_core_composition<Base, Correction, Composition>(p);
}
template <LogBase Base, LogCorrection Correction, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_core(const plog_parts<Packet>& p, double, true_type) {
  return plog_core_fma<Base, Correction>(p, pdiv(p.f, p.den));
}
template <LogBase Base, LogCorrection Correction, typename Packet, typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_core(const plog_parts<Packet>& p, Scalar, false_type) {
  return plog_core_no_fma<Base, Correction>(p, pdiv(p.f, p.den));
}

//----------------------------------------------------------------------
// log, log2, log10 and log1p
//----------------------------------------------------------------------

// MSVC may call these functions for each packet, and a called function saves every vector register that any of its
// paths needs. So with MSVC the rare path is a function of its own.
struct plog_rare_out_of_line : bool_constant<(EIGEN_COMP_MSVC_STRICT != 0)> {};

template <LogBase Base, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE Packet plog_rare(const Packet& x);

template <LogBase Base, bool RareOutOfLine, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog_impl(const Packet& x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using UseFma = bool_constant<is_fused_madd<Packet>::value>;
  plog_parts<Packet> p;
  EIGEN_IF_CONSTEXPR (RareOutOfLine) {
    plog_split<Packet>::template run<false>(x, p);
    if (EIGEN_PREDICT_FALSE(plog_any_special(x))) return plog_rare<Base>(x);
    return plog_core<Base, LogCorrection::kNone>(p, Scalar(), UseFma());
  } else {
    const bool any_special = plog_split_any(x, p);
    const Packet result = plog_core<Base, LogCorrection::kNone>(p, Scalar(), UseFma());
    return any_special ? plog_special_values(x, result) : result;
  }
}
template <LogBase Base, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE Packet plog_rare(const Packet& x) {
  return plog_impl<Base, false>(x);
}

template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet plog_float(const Packet _x) {
  return plog_impl<LogBase::kE, plog_rare_out_of_line::value>(_x);
}
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet plog_double(const Packet _x) {
  return plog_impl<LogBase::kE, plog_rare_out_of_line::value>(_x);
}
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet plog2_float(const Packet _x) {
  return plog_impl<LogBase::k2, plog_rare_out_of_line::value>(_x);
}
template <typename Packet>
EIGEN_DEFINE_FUNCTION_ALLOWING_MULTIPLE_DEFINITIONS Packet plog2_double(const Packet _x) {
  return plog_impl<LogBase::k2, plog_rare_out_of_line::value>(_x);
}
// EIGEN_STRONG_INLINE, here and for the inverse hyperbolic functions, because MSVC would not inline these in every
// loop.
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet plog10_float(const Packet& x) {
  return plog_impl<LogBase::k10, plog_rare_out_of_line::value>(x);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet plog10_double(const Packet& x) {
  return plog_impl<LogBase::k10, plog_rare_out_of_line::value>(x);
}

template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE Packet plog1p_rare(const Packet& x);

/** \internal \returns log(1 + x) as log(u + dx), where u = fl(1 + x) and dx = x - (u - 1) is its rounding error,
    exact but for large x, where dx / u is negligible.
    dx enters the core to first order, relative to u for float and scaled as f for double.
 */
template <bool RareOutOfLine, typename Packet>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet plog1p_impl(const Packet& x) {
  using Scalar = typename unpacket_traits<Packet>::type;
  using UseFma = bool_constant<is_fused_madd<Packet>::value>;
  using Split = plog_split<Packet>;
  constexpr bool kScaled = std::is_same<Scalar, double>::value;
  constexpr LogCorrection kCorrection = kScaled ? LogCorrection::kScaled : LogCorrection::kRelative;
  const Packet one = pset1<Packet>(Scalar(1));
  Packet u = padd(one, x);
  pbarrier(u);  // -ffast-math would otherwise fold x - (u - 1) to 0.
  Packet u_minus_one = psub(u, one);
  pbarrier(u_minus_one);  // ... or reassociate it to (x - u) + 1.
  const Packet dx = psub(x, u_minus_one);

  // log(1 + x) = x - x^2 / 2 + ... rounds to x. The test is on x, because in the directed rounding modes u is not 1 for
  // tiny x and dx is not exact. This also keeps the sign of zero.
  const Packet small_mask = pcmp_le(pabs(x), pset1<Packet>(NumTraits<Scalar>::epsilon() / Scalar(2)));

  plog_parts<Packet> p;
  // u is never subnormal: its smallest values are 0 and epsilon / 2.
  Split::template run<kScaled>(u, p);
  const bool any_special = plog_any_special(u);
  EIGEN_IF_CONSTEXPR (RareOutOfLine) {
    if (EIGEN_PREDICT_FALSE(any_special)) return plog1p_rare(x);
  }
  // In double dx is 0 long before the scale reaches the smallest exponents.
  EIGEN_IF_CONSTEXPR (kScaled) {
    p.correction = Split::scaled(p, dx);
  } else {
    p.correction = pdiv(dx, u);
  }
  Packet result = plog_core<LogBase::kE, kCorrection>(p, Scalar(), UseFma());
  if (EIGEN_PREDICT_FALSE(any_special)) {
    result = plog_special_values(u, result);
    // 1 + x overflows only for the largest x and when rounding upward. The constant is log(x) rounded upward.
    constexpr Scalar kLogHighest =
        std::is_same<Scalar, double>::value ? Scalar(709.7827128933841) : Scalar(88.7228394f);
    Packet infinity = pinf<Packet>();
    EIGEN_FAST_MATH_CONSTANT_BARRIER(infinity);
    const Packet overflow_mask = pand(pcmp_eq(u, infinity), pcmp_eq(x, pset1<Packet>(NumTraits<Scalar>::highest())));
    result = pselect(overflow_mask, pset1<Packet>(kLogHighest), result);
  }
  return pselect(small_mask, x, result);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE Packet plog1p_rare(const Packet& x) {
  return plog1p_impl<false>(x);
}

template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet generic_log1p_float(const Packet& x) {
  return plog1p_impl<plog_rare_out_of_line::value>(x);
}
template <typename Packet>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet generic_log1p_double(const Packet& x) {
  return plog1p_impl<plog_rare_out_of_line::value>(x);
}

}  // end namespace internal
}  // end namespace Eigen

#endif  // EIGEN_ARCH_GENERIC_PACKET_MATH_LOG_H
