// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2025 Charlie Schlosser <cs.schlosser@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_FIND_COEFF_H
#define EIGEN_FIND_COEFF_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

template <typename Scalar, int NaNPropagation, bool IsInteger = NumTraits<Scalar>::IsInteger>
struct max_coeff_functor {
  EIGEN_DEVICE_FUNC inline bool compareCoeff(const Scalar& incumbent, const Scalar& candidate) const {
    return candidate > incumbent;
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet comparePacket(const Packet& incumbent, const Packet& candidate) const {
    return pcmp_lt(incumbent, candidate);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet mergePacket(const Packet& a, const Packet& b) const {
    return pmax<NaNPropagation>(a, b);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Scalar predux(const Packet& a) const {
    return predux_max(a);
  }
};

template <typename Scalar>
struct max_coeff_functor<Scalar, PropagateNaN, false> {
  EIGEN_DEVICE_FUNC inline bool compareCoeff(const Scalar& incumbent, const Scalar& candidate) const {
    return (candidate > incumbent) || ((candidate != candidate) && (incumbent == incumbent));
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet comparePacket(const Packet& incumbent, const Packet& candidate) const {
    return pandnot(pcmp_lt_or_nan(incumbent, candidate), pisnan(incumbent));
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet mergePacket(const Packet& a, const Packet& b) const {
    return pmax<PropagateNaN>(a, b);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Scalar predux(const Packet& a) const {
    return predux_max<PropagateNaN>(a);
  }
};

template <typename Scalar>
struct max_coeff_functor<Scalar, PropagateNumbers, false> {
  EIGEN_DEVICE_FUNC inline bool compareCoeff(const Scalar& incumbent, const Scalar& candidate) const {
    return (candidate > incumbent) || ((candidate == candidate) && (incumbent != incumbent));
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet comparePacket(const Packet& incumbent, const Packet& candidate) const {
    return pandnot(pcmp_lt_or_nan(incumbent, candidate), pisnan(candidate));
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet mergePacket(const Packet& a, const Packet& b) const {
    return pmax<PropagateNumbers>(a, b);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Scalar predux(const Packet& a) const {
    return predux_max<PropagateNumbers>(a);
  }
};

template <typename Scalar, int NaNPropagation, bool IsInteger = NumTraits<Scalar>::IsInteger>
struct min_coeff_functor {
  EIGEN_DEVICE_FUNC inline bool compareCoeff(const Scalar& incumbent, const Scalar& candidate) const {
    return candidate < incumbent;
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet comparePacket(const Packet& incumbent, const Packet& candidate) const {
    return pcmp_lt(candidate, incumbent);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet mergePacket(const Packet& a, const Packet& b) const {
    return pmin<NaNPropagation>(a, b);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Scalar predux(const Packet& a) const {
    return predux_min(a);
  }
};

template <typename Scalar>
struct min_coeff_functor<Scalar, PropagateNaN, false> {
  EIGEN_DEVICE_FUNC inline bool compareCoeff(const Scalar& incumbent, const Scalar& candidate) const {
    return (candidate < incumbent) || ((candidate != candidate) && (incumbent == incumbent));
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet comparePacket(const Packet& incumbent, const Packet& candidate) const {
    return pandnot(pcmp_lt_or_nan(candidate, incumbent), pisnan(incumbent));
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet mergePacket(const Packet& a, const Packet& b) const {
    return pmin<PropagateNaN>(a, b);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Scalar predux(const Packet& a) const {
    return predux_min<PropagateNaN>(a);
  }
};

template <typename Scalar>
struct min_coeff_functor<Scalar, PropagateNumbers, false> {
  EIGEN_DEVICE_FUNC inline bool compareCoeff(const Scalar& incumbent, const Scalar& candidate) const {
    return (candidate < incumbent) || ((candidate == candidate) && (incumbent != incumbent));
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet comparePacket(const Packet& incumbent, const Packet& candidate) const {
    return pandnot(pcmp_lt_or_nan(candidate, incumbent), pisnan(candidate));
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Packet mergePacket(const Packet& a, const Packet& b) const {
    return pmin<PropagateNumbers>(a, b);
  }
  template <typename Packet>
  EIGEN_DEVICE_FUNC inline Scalar predux(const Packet& a) const {
    return predux_min<PropagateNumbers>(a);
  }
};

// The packet loop needs pcmp_lt (and pcmp_lt_or_nan/pisnan for the NaN-aware functors); predux_max/predux_min
// fall back to a per-lane reduction, so HasMax/HasMin are not required.
template <typename Scalar>
struct min_max_traits {
  static constexpr bool PacketAccess = packet_traits<Scalar>::Vectorizable && packet_traits<Scalar>::HasCmp;
  // mergePacket needs pmin or pmax.
  static constexpr bool MergePackets = PacketAccess && packet_traits<Scalar>::HasMin && packet_traits<Scalar>::HasMax;
};
template <typename Scalar, int NaNPropagation>
struct functor_traits<max_coeff_functor<Scalar, NaNPropagation>> : min_max_traits<Scalar> {};
template <typename Scalar, int NaNPropagation>
struct functor_traits<min_coeff_functor<Scalar, NaNPropagation>> : min_max_traits<Scalar> {};

// The vectorized loop over inner vectors of at least four packets. It finds the first inner vector that holds the best
// coefficient, without branches inside of an inner vector, and then the position in that vector.
template <typename Evaluator, typename Func, bool Enable>
struct find_coeff_long_inner_loop {
  using Scalar = typename Evaluator::Scalar;
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(const Evaluator&, Func&, Scalar&, Index&, Index&) {}
};
template <typename Evaluator, typename Func>
struct find_coeff_long_inner_loop<Evaluator, Func, true> {
  using Scalar = typename Evaluator::Scalar;
  using Packet = typename Evaluator::Packet;
  static constexpr int PacketSize = unpacket_traits<Packet>::size;

  static EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE void run(const Evaluator& eval, Func& func, Scalar& result, Index& outer,
                                                      Index& inner) {
    Index outerSize = eval.outerSize();
    Index innerSize = eval.innerSize();
    Index packetEnd = numext::round_down(innerSize, PacketSize);
    Index groupEnd = numext::round_down(innerSize, 4 * PacketSize);
    eigen_internal_assert(innerSize >= 4 * PacketSize);
    Scalar best = result;
    Index bestOuter = 0;

    for (Index j = 0; j < outerSize; j++) {
      Packet a = eval.template packetByOuterInner<Unaligned, Packet>(j, 0);
      Packet b = eval.template packetByOuterInner<Unaligned, Packet>(j, PacketSize);
      Packet c = eval.template packetByOuterInner<Unaligned, Packet>(j, 2 * PacketSize);
      Packet d = eval.template packetByOuterInner<Unaligned, Packet>(j, 3 * PacketSize);
      for (Index i = 4 * PacketSize; i < groupEnd; i += 4 * PacketSize) {
        a = func.mergePacket(a, eval.template packetByOuterInner<Unaligned, Packet>(j, i));
        b = func.mergePacket(b, eval.template packetByOuterInner<Unaligned, Packet>(j, i + PacketSize));
        c = func.mergePacket(c, eval.template packetByOuterInner<Unaligned, Packet>(j, i + 2 * PacketSize));
        d = func.mergePacket(d, eval.template packetByOuterInner<Unaligned, Packet>(j, i + 3 * PacketSize));
      }
      if (groupEnd < innerSize) {
        // The last four packets overlap the previous ones, which does not change a maximum or minimum.
        Index i = innerSize - 4 * PacketSize;
        a = func.mergePacket(a, eval.template packetByOuterInner<Unaligned, Packet>(j, i));
        b = func.mergePacket(b, eval.template packetByOuterInner<Unaligned, Packet>(j, i + PacketSize));
        c = func.mergePacket(c, eval.template packetByOuterInner<Unaligned, Packet>(j, i + 2 * PacketSize));
        d = func.mergePacket(d, eval.template packetByOuterInner<Unaligned, Packet>(j, i + 3 * PacketSize));
      }
      a = func.mergePacket(func.mergePacket(a, b), func.mergePacket(c, d));
      if (predux_any(func.comparePacket(pset1<Packet>(best), a))) {
        best = func.predux(a);
        bestOuter = j;
      }
    }

    // The first packet with a coefficient that `best` does not beat. If there is none, compare all coefficients: `best`
    // follows the packets, or the compiler rounds the packets differently here.
    Packet bestPacket = pset1<Packet>(best);
    Index begin = 0;
    while (begin < packetEnd && predux_all(func.comparePacket(
                                    eval.template packetByOuterInner<Unaligned, Packet>(bestOuter, begin), bestPacket)))
      begin += PacketSize;
    Index end = begin + PacketSize;
    if (begin == packetEnd) {
      begin = 0;
      end = innerSize;
    }
    outer = bestOuter;
    inner = begin;
    result = eval.coeffByOuterInner(outer, inner);
    for (Index i = begin + 1; i < end; i++) {
      Scalar xprCoeff = eval.coeffByOuterInner(outer, i);
      if (func.compareCoeff(result, xprCoeff)) {
        inner = i;
        result = xprCoeff;
      }
    }
  }
};

template <typename Evaluator, typename Func, bool Linear, bool Vectorize>
struct find_coeff_loop;
template <typename Evaluator, typename Func>
struct find_coeff_loop<Evaluator, Func, /*Linear*/ false, /*Vectorize*/ false> {
  using Scalar = typename Evaluator::Scalar;
  static EIGEN_DEVICE_FUNC inline void run(const Evaluator& eval, Func& func, Scalar& res, Index& outer, Index& inner) {
    Index outerSize = eval.outerSize();
    Index innerSize = eval.innerSize();

    /* initialization performed in calling function */
    /* result = eval.coeff(0, 0); */
    /* outer = 0; */
    /* inner = 0; */

    for (Index j = 0; j < outerSize; j++) {
      for (Index i = 0; i < innerSize; i++) {
        Scalar xprCoeff = eval.coeffByOuterInner(j, i);
        if (func.compareCoeff(res, xprCoeff)) {
          outer = j;
          inner = i;
          res = xprCoeff;
        }
      }
    }
  }
};
template <typename Evaluator, typename Func>
struct find_coeff_loop<Evaluator, Func, /*Linear*/ true, /*Vectorize*/ false> {
  using Scalar = typename Evaluator::Scalar;
  static EIGEN_DEVICE_FUNC inline void run(const Evaluator& eval, Func& func, Scalar& res, Index& index) {
    Index size = eval.size();

    /* initialization performed in calling function */
    /* result = eval.coeff(0); */
    /* index = 0; */

    for (Index k = 1; k < size; k++) {
      Scalar xprCoeff = eval.coeff(k);
      if (func.compareCoeff(res, xprCoeff)) {
        index = k;
        res = xprCoeff;
      }
    }
  }
};
template <typename Evaluator, typename Func>
struct find_coeff_loop<Evaluator, Func, /*Linear*/ false, /*Vectorize*/ true> {
  using ScalarImpl = find_coeff_loop<Evaluator, Func, false, false>;
  using Scalar = typename Evaluator::Scalar;
  using Packet = typename Evaluator::Packet;
  static constexpr int PacketSize = unpacket_traits<Packet>::size;
  static constexpr bool MayBeLong =
      functor_traits<Func>::MergePackets && !enum_lt_not_dynamic(Evaluator::MaxInnerSizeAtCompileTime, 4 * PacketSize);
  static EIGEN_DEVICE_FUNC inline void run(const Evaluator& eval, Func& func, Scalar& result, Index& outer,
                                           Index& inner) {
    Index outerSize = eval.outerSize();
    Index innerSize = eval.innerSize();
    if (innerSize < PacketSize) {
      ScalarImpl::run(eval, func, result, outer, inner);
      return;
    }
    if (MayBeLong && innerSize >= 4 * PacketSize) {
      find_coeff_long_inner_loop<Evaluator, Func, MayBeLong>::run(eval, func, result, outer, inner);
      return;
    }
    Index packetEnd = numext::round_down(innerSize, PacketSize);

    /* initialization performed in calling function */
    /* result = eval.coeff(0, 0); */
    /* outer = 0; */
    /* inner = 0; */

    bool checkPacket = false;

    for (Index j = 0; j < outerSize; j++) {
      Packet resultPacket = pset1<Packet>(result);
      for (Index i = 0; i < packetEnd; i += PacketSize) {
        Packet xprPacket = eval.template packetByOuterInner<Unaligned, Packet>(j, i);
        if (predux_any(func.comparePacket(resultPacket, xprPacket))) {
          outer = j;
          inner = i;
          result = func.predux(xprPacket);
          resultPacket = pset1<Packet>(result);
          checkPacket = true;
        }
      }

      for (Index i = packetEnd; i < innerSize; i++) {
        Scalar xprCoeff = eval.coeffByOuterInner(j, i);
        if (func.compareCoeff(result, xprCoeff)) {
          outer = j;
          inner = i;
          result = xprCoeff;
          checkPacket = false;
        }
      }
    }

    if (checkPacket) {
      result = eval.coeffByOuterInner(outer, inner);
      Index i_end = inner + PacketSize;
      for (Index i = inner; i < i_end; i++) {
        Scalar xprCoeff = eval.coeffByOuterInner(outer, i);
        if (func.compareCoeff(result, xprCoeff)) {
          inner = i;
          result = xprCoeff;
        }
      }
    }
  }
};
template <typename Evaluator, typename Func>
struct find_coeff_loop<Evaluator, Func, /*Linear*/ true, /*Vectorize*/ true> {
  using Scalar = typename Evaluator::Scalar;
  using Packet = typename Evaluator::Packet;
  static constexpr int PacketSize = unpacket_traits<Packet>::size;
  static constexpr int Alignment = Evaluator::Alignment;

  static EIGEN_DEVICE_FUNC inline void run(const Evaluator& eval, Func& func, Scalar& result, Index& index) {
    // Copies, because compilers keep results whose addresses escape in memory if this is not inlined.
    Scalar best = result;
    Index bestIndex = index;
    Index size = eval.size();
    if (size <= PacketSize) {
      // Selects, because a branch is hard to predict while better coefficients are frequent. If GCC unrolls this loop,
      // it can turn them into branches.
#if EIGEN_GNUC_STRICT_AT_LEAST(8, 0, 0) && !defined(EIGEN_GPUCC)
#pragma GCC unroll 1
#endif
      for (Index i = 1; i < size; i++) {
        Scalar xprCoeff = eval.coeff(i);
        bool better = func.compareCoeff(best, xprCoeff);
        bestIndex = better ? i : bestIndex;
        best = better ? xprCoeff : best;
      }
    } else {
      Index lastPacket = size - PacketSize;

      /* initialization performed in calling function */
      /* best = eval.coeff(0); */
      /* bestIndex = 0; */

      // Start with the first packet, because a branch on whether it holds a better coefficient is hard to predict.
      best = func.predux(eval.template packet<Alignment, Packet>(0));
      Packet resultPacket = pset1<Packet>(best);

      for (Index k = PacketSize; k < lastPacket; k += PacketSize) {
        Packet xprPacket = eval.template packet<Alignment, Packet>(k);
        if (predux_any(func.comparePacket(resultPacket, xprPacket))) {
          bestIndex = k;
          best = func.predux(xprPacket);
          resultPacket = pset1<Packet>(best);
        }
      }

      // The last packet can overlap the previous one, whose coefficients cannot be better than the best.
      Packet xprPacket = eval.template packet<Unaligned, Packet>(lastPacket);
      if (predux_any(func.comparePacket(resultPacket, xprPacket))) bestIndex = lastPacket;

      // Coefficient 0 is the best one, as in the pivot search of a diagonally dominant matrix.
      bool firstWins = (bestIndex == 0) & !func.compareCoeff(result, best);
      if (firstWins) return;

      // Find the coefficient in the winning packet.
      Index begin = bestIndex;
      best = eval.coeff(begin);
      for (Index i = 1; i < PacketSize; i++) {
        Scalar xprCoeff = eval.coeff(begin + i);
        bool better = func.compareCoeff(best, xprCoeff);
        bestIndex = better ? begin + i : bestIndex;
        best = better ? xprCoeff : best;
      }
    }

    result = best;
    index = bestIndex;
  }
};

template <typename Derived>
struct find_coeff_evaluator : public evaluator<Derived> {
  using Base = evaluator<Derived>;
  using Scalar = typename Derived::Scalar;
  using Packet = typename packet_traits<Scalar>::type;
  static constexpr int Flags = Base::Flags;
  static constexpr bool IsRowMajor = bool(Flags & RowMajorBit);
  static constexpr int MaxInnerSizeAtCompileTime =
      IsRowMajor ? Derived::MaxColsAtCompileTime : Derived::MaxRowsAtCompileTime;
  EIGEN_DEVICE_FUNC inline find_coeff_evaluator(const Derived& xpr) : Base(xpr), m_xpr(xpr) {}

  EIGEN_DEVICE_FUNC inline Scalar coeffByOuterInner(Index outer, Index inner) const {
    Index row = IsRowMajor ? outer : inner;
    Index col = IsRowMajor ? inner : outer;
    return Base::coeff(row, col);
  }
  template <int LoadMode, typename PacketType>
  EIGEN_DEVICE_FUNC inline PacketType packetByOuterInner(Index outer, Index inner) const {
    Index row = IsRowMajor ? outer : inner;
    Index col = IsRowMajor ? inner : outer;
    return Base::template packet<LoadMode, PacketType>(row, col);
  }

  EIGEN_DEVICE_FUNC inline Index innerSize() const { return m_xpr.innerSize(); }
  EIGEN_DEVICE_FUNC inline Index outerSize() const { return m_xpr.outerSize(); }
  EIGEN_DEVICE_FUNC inline Index size() const { return m_xpr.size(); }

  const Derived& m_xpr;
};

template <typename Derived, typename Func, typename Enable = void>
struct find_coeff_impl {
  using Evaluator = find_coeff_evaluator<Derived>;
  static constexpr int Flags = Evaluator::Flags;
  static constexpr bool IsRowMajor = Derived::IsRowMajor;
  static constexpr int MaxInnerSizeAtCompileTime =
      IsRowMajor ? Derived::MaxColsAtCompileTime : Derived::MaxRowsAtCompileTime;
  static constexpr int MaxSizeAtCompileTime = Derived::MaxSizeAtCompileTime;

  using Scalar = typename Derived::Scalar;
  using Packet = typename Evaluator::Packet;

  static constexpr int PacketSize = unpacket_traits<Packet>::size;
  static constexpr bool Linearize = bool(Flags & LinearAccessBit);
  static constexpr bool DontVectorize =
      enum_lt_not_dynamic(Linearize ? MaxSizeAtCompileTime : MaxInnerSizeAtCompileTime, PacketSize);
  static constexpr bool Vectorize =
      !DontVectorize && bool(Flags & PacketAccessBit) && functor_traits<Func>::PacketAccess;

  using Loop = find_coeff_loop<Evaluator, Func, Linearize, Vectorize>;

  template <bool ForwardLinearAccess = Linearize, std::enable_if_t<!ForwardLinearAccess, bool> = true>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(const Derived& xpr, Func& func, Scalar& res, Index& outer,
                                                        Index& inner) {
    Evaluator eval(xpr);
    Loop::run(eval, func, res, outer, inner);
  }
  template <bool ForwardLinearAccess = Linearize, std::enable_if_t<ForwardLinearAccess, bool> = true>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(const Derived& xpr, Func& func, Scalar& res, Index& outer,
                                                        Index& inner) {
    // where possible, use the linear loop and back-calculate the outer and inner indices
    Index index = 0;
    run(xpr, func, res, index);
    outer = index / xpr.innerSize();
    inner = index % xpr.innerSize();
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(const Derived& xpr, Func& func, Scalar& res, Index& index) {
    Evaluator eval(xpr);
    Loop::run(eval, func, res, index);
  }
};

// Selects the packets of complex coefficients whose scalar scores must be compared.
// Invariant: if usable(), better(x) is set in a lane of each coefficient of x with a larger score than `score`.
// It may be set in others.
template <typename Scoring, typename Packet, typename Enable = void>
struct complex_score_screen;

// Packets can flush subnormals to zero where scalars do not. A component below min is less than half an ulp of a score
// from 4 min / eps on, so that it does not matter there.
template <typename RealScalar>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE RealScalar complex_score_screen_min() {
  return RealScalar(4) * (std::numeric_limits<RealScalar>::min)() / NumTraits<RealScalar>::epsilon();
}

// score = |Re x| + |Im x|
template <typename RealScalar, typename Packet>
struct complex_score_screen<scalar_partial_pivot_score_op<std::complex<RealScalar>>, Packet,
                            typename scalar_partial_pivot_score_op<std::complex<RealScalar>>::Score_is_norm1> {
  using RealPacket = typename real_view<Packet>::type;
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit complex_score_screen(const RealScalar& score)
      : m_usable(score >= complex_score_screen_min<RealScalar>()), m_score(pset1<RealPacket>(score)) {}
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool usable() const { return m_usable; }
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE RealPacket better(const Packet& x) const {
    RealPacket abs_x = pabs(RealPacket(x.v));
    return pcmp_lt(m_score, padd(abs_x, RealPacket(pcplxflip(Packet(abs_x)).v)));
  }
  bool m_usable;
  RealPacket m_score;
};

// score = |x|, compared as |x / score|^2 > 1 - 16 eps, which allows for the rounding of both sides. The upper bound
// keeps 1 / score normal. |x| can be infinite if the other component is NaN, so a NaN needs the scalar score.
template <typename RealScalar, typename Packet>
struct complex_score_screen<scalar_score_coeff_op<std::complex<RealScalar>>, Packet,
                            typename scalar_score_coeff_op<std::complex<RealScalar>>::Score_is_abs> {
  using RealPacket = typename real_view<Packet>::type;
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE explicit complex_score_screen(const RealScalar& score)
      : m_usable(score >= complex_score_screen_min<RealScalar>() &&
                 score <= RealScalar(0.5) / (std::numeric_limits<RealScalar>::min)()),
        m_inverse(pset1<RealPacket>(m_usable ? RealScalar(1) / score : RealScalar(0))),
        m_bound(pset1<RealPacket>(RealScalar(1) - RealScalar(16) * NumTraits<RealScalar>::epsilon())) {}
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool usable() const { return m_usable; }
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE RealPacket better(const Packet& x) const {
    RealPacket ratio = pmul(RealPacket(x.v), m_inverse);
    RealPacket ratio2 = pmul(ratio, ratio);
    return pcmp_lt_or_nan(m_bound, padd(ratio2, RealPacket(pcplxflip(Packet(ratio2)).v)));
  }
  bool m_usable;
  RealPacket m_inverse, m_bound;
};

// The scalar loop is as fast for fewer coefficients.
static constexpr int kMinComplexScoreScreenSize = 24;

template <typename Xpr, typename RealScalar = typename Xpr::RealScalar>
struct has_complex_score_screen
    : bool_constant<((evaluator<Xpr>::Flags & PacketAccessBit) != 0) && packet_traits<RealScalar>::HasCmp &&
                    packet_traits<RealScalar>::HasAbs &&
                    !enum_lt_not_dynamic(Xpr::MaxSizeAtCompileTime, kMinComplexScoreScreenSize)> {};

// Specializations of the scores by users do not have these members.
template <typename Scoring, typename Xpr, typename Enable = void>
struct use_complex_score_screen : std::false_type {};
template <typename RealScalar, typename Xpr>
struct use_complex_score_screen<scalar_score_coeff_op<std::complex<RealScalar>>, Xpr,
                                typename scalar_score_coeff_op<std::complex<RealScalar>>::Score_is_abs>
    : has_complex_score_screen<Xpr> {};
template <typename RealScalar, typename Xpr>
struct use_complex_score_screen<scalar_partial_pivot_score_op<std::complex<RealScalar>>, Xpr,
                                typename scalar_partial_pivot_score_op<std::complex<RealScalar>>::Score_is_norm1>
    : has_complex_score_screen<Xpr> {};

template <typename Scoring, typename Xpr, typename RealScalar>
struct find_coeff_impl<CwiseUnaryOp<Scoring, Xpr>, max_coeff_functor<RealScalar, PropagateFast>,
                       std::enable_if_t<use_complex_score_screen<Scoring, remove_all_t<Xpr>>::value>> {
  using Derived = CwiseUnaryOp<Scoring, Xpr>;
  using Func = max_coeff_functor<RealScalar, PropagateFast>;
  using Evaluator = find_coeff_evaluator<remove_all_t<Xpr>>;
  using Packet = typename Evaluator::Packet;
  using Screen = complex_score_screen<Scoring, Packet>;
  static constexpr int PacketSize = unpacket_traits<Packet>::size;

  static EIGEN_DEVICE_FUNC inline void run(const Derived& xpr, Func& func, RealScalar& result, Index& outer,
                                           Index& inner) {
    if (xpr.size() < kMinComplexScoreScreenSize) {
      find_coeff_evaluator<Derived> scalarEval(xpr);
      find_coeff_loop<find_coeff_evaluator<Derived>, Func, /*Linear*/ false, /*Vectorize*/ false>::run(
          scalarEval, func, result, outer, inner);
      return;
    }
    Evaluator eval(xpr.nestedExpression());
    const Scoring& scoring = xpr.functor();
    Index outerSize = eval.outerSize();
    Index innerSize = eval.innerSize();
    Index packetEnd = numext::round_down(innerSize, PacketSize);
    Index groupEnd = numext::round_down(innerSize, 4 * PacketSize);
    Screen screen(result);

    for (Index j = 0; j < outerSize; j++) {
      auto visitCoeffs = [&](Index begin, Index end) {
        bool changed = false;
        for (Index i = begin; i < end; i++) {
          RealScalar score = scoring(eval.coeffByOuterInner(j, i));
          if (func.compareCoeff(result, score)) {
            outer = j;
            inner = i;
            result = score;
            changed = true;
          }
        }
        if (changed) screen = Screen(result);
      };
      auto visitPacket = [&](const Packet& x, Index i) {
        if (!screen.usable() || predux_any(screen.better(x))) visitCoeffs(i, i + PacketSize);
      };
      Index i = 0;
      for (; i < groupEnd; i += 4 * PacketSize) {
        Packet a = eval.template packetByOuterInner<Unaligned, Packet>(j, i);
        Packet b = eval.template packetByOuterInner<Unaligned, Packet>(j, i + PacketSize);
        Packet c = eval.template packetByOuterInner<Unaligned, Packet>(j, i + 2 * PacketSize);
        Packet d = eval.template packetByOuterInner<Unaligned, Packet>(j, i + 3 * PacketSize);
        if (!screen.usable() ||
            predux_any(por(por(screen.better(a), screen.better(b)), por(screen.better(c), screen.better(d))))) {
          visitPacket(a, i);
          visitPacket(b, i + PacketSize);
          visitPacket(c, i + 2 * PacketSize);
          visitPacket(d, i + 3 * PacketSize);
        }
      }
      for (; i < packetEnd; i += PacketSize) visitPacket(eval.template packetByOuterInner<Unaligned, Packet>(j, i), i);
      if (i < innerSize) visitCoeffs(i, innerSize);
    }
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(const Derived& xpr, Func& func, RealScalar& result,
                                                        Index& index) {
    Index outer = 0, inner = 0;
    run(xpr, func, result, outer, inner);
    index = outer * xpr.innerSize() + inner;
  }
};

template <typename Derived, typename IndexType, typename Func>
EIGEN_DEVICE_FUNC typename internal::traits<Derived>::Scalar findCoeff(const DenseBase<Derived>& mat, Func& func,
                                                                       IndexType* rowPtr, IndexType* colPtr) {
  EIGEN_INTERNAL_ASSERT_NONEMPTY(mat);
  using Scalar = typename DenseBase<Derived>::Scalar;
  using FindCoeffImpl = internal::find_coeff_impl<Derived, Func>;
  Index outer = 0;
  Index inner = 0;
  Scalar res = mat.coeff(0, 0);
  FindCoeffImpl::run(mat.derived(), func, res, outer, inner);
  *rowPtr = internal::convert_index<IndexType>(Derived::IsRowMajor ? outer : inner);
  if (colPtr) *colPtr = internal::convert_index<IndexType>(Derived::IsRowMajor ? inner : outer);
  return res;
}

template <typename Derived, typename IndexType, typename Func>
EIGEN_DEVICE_FUNC typename internal::traits<Derived>::Scalar findCoeff(const DenseBase<Derived>& mat, Func& func,
                                                                       IndexType* indexPtr) {
  EIGEN_INTERNAL_ASSERT_NONEMPTY(mat);
  EIGEN_STATIC_ASSERT_VECTOR_ONLY(Derived)
  using Scalar = typename DenseBase<Derived>::Scalar;
  using FindCoeffImpl = internal::find_coeff_impl<Derived, Func>;
  Index index = 0;
  Scalar res = mat.coeff(0);
  FindCoeffImpl::run(mat.derived(), func, res, index);
  *indexPtr = internal::convert_index<IndexType>(index);
  return res;
}

}  // namespace internal

/** \fn DenseBase<Derived>::minCoeff(IndexType* rowId, IndexType* colId) const
 * \returns the minimum of all coefficients of *this and puts in *row and *col its location.
 *
 * If there are multiple coefficients with the same extreme value, the location of the first instance is returned.
 *
 * In case \c *this contains NaN, NaNPropagation determines the behavior:
 *   NaNPropagation == PropagateFast : undefined
 *   NaNPropagation == PropagateNaN : result is NaN
 *   NaNPropagation == PropagateNumbers : result is minimum of elements that are not NaN
 * \warning the matrix must be not empty, otherwise an assertion is triggered.
 *
 * \sa DenseBase::minCoeff(Index*), DenseBase::maxCoeff(Index*,Index*), DenseBase::visit(), DenseBase::minCoeff()
 */
template <typename Derived>
template <int NaNPropagation, typename IndexType>
EIGEN_DEVICE_FUNC typename internal::traits<Derived>::Scalar DenseBase<Derived>::minCoeff(IndexType* rowPtr,
                                                                                          IndexType* colPtr) const {
  using Func = internal::min_coeff_functor<Scalar, NaNPropagation>;
  Func func;
  return internal::findCoeff(derived(), func, rowPtr, colPtr);
}

/** \returns the minimum of all coefficients of *this and puts in *index its location.
 *
 * If there are multiple coefficients with the same extreme value, the location of the first instance is returned.
 *
 * In case \c *this contains NaN, NaNPropagation determines the behavior:
 *   NaNPropagation == PropagateFast : undefined
 *   NaNPropagation == PropagateNaN : result is NaN
 *   NaNPropagation == PropagateNumbers : result is minimum of elements that are not NaN
 * \warning the matrix must be not empty, otherwise an assertion is triggered.
 *
 * \sa DenseBase::minCoeff(IndexType*,IndexType*), DenseBase::maxCoeff(IndexType*,IndexType*), DenseBase::visit(),
 * DenseBase::minCoeff()
 */
template <typename Derived>
template <int NaNPropagation, typename IndexType>
EIGEN_DEVICE_FUNC typename internal::traits<Derived>::Scalar DenseBase<Derived>::minCoeff(IndexType* indexPtr) const {
  using Func = internal::min_coeff_functor<Scalar, NaNPropagation>;
  Func func;
  return internal::findCoeff(derived(), func, indexPtr);
}

/** \fn DenseBase<Derived>::maxCoeff(IndexType* rowId, IndexType* colId) const
 * \returns the maximum of all coefficients of *this and puts in *row and *col its location.
 *
 * If there are multiple coefficients with the same extreme value, the location of the first instance is returned.
 *
 * In case \c *this contains NaN, NaNPropagation determines the behavior:
 *   NaNPropagation == PropagateFast : undefined
 *   NaNPropagation == PropagateNaN : result is NaN
 *   NaNPropagation == PropagateNumbers : result is maximum of elements that are not NaN
 * \warning the matrix must be not empty, otherwise an assertion is triggered.
 *
 * \sa DenseBase::minCoeff(IndexType*,IndexType*), DenseBase::visit(), DenseBase::maxCoeff()
 */
template <typename Derived>
template <int NaNPropagation, typename IndexType>
EIGEN_DEVICE_FUNC typename internal::traits<Derived>::Scalar DenseBase<Derived>::maxCoeff(IndexType* rowPtr,
                                                                                          IndexType* colPtr) const {
  using Func = internal::max_coeff_functor<Scalar, NaNPropagation>;
  Func func;
  return internal::findCoeff(derived(), func, rowPtr, colPtr);
}

/** \returns the maximum of all coefficients of *this and puts in *index its location.
 *
 * If there are multiple coefficients with the same extreme value, the location of the first instance is returned.
 *
 * In case \c *this contains NaN, NaNPropagation determines the behavior:
 *   NaNPropagation == PropagateFast : undefined
 *   NaNPropagation == PropagateNaN : result is NaN
 *   NaNPropagation == PropagateNumbers : result is maximum of elements that are not NaN
 * \warning the matrix must be not empty, otherwise an assertion is triggered.
 *
 * \sa DenseBase::maxCoeff(IndexType*,IndexType*), DenseBase::minCoeff(IndexType*,IndexType*), DenseBase::visitor(),
 * DenseBase::maxCoeff()
 */
template <typename Derived>
template <int NaNPropagation, typename IndexType>
EIGEN_DEVICE_FUNC typename internal::traits<Derived>::Scalar DenseBase<Derived>::maxCoeff(IndexType* indexPtr) const {
  using Func = internal::max_coeff_functor<Scalar, NaNPropagation>;
  Func func;
  return internal::findCoeff(derived(), func, indexPtr);
}

}  // namespace Eigen

#endif  // EIGEN_FIND_COEFF_H
