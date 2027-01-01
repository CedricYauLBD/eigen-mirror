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

// The packet loops need pcmp_lt (and pcmp_lt_or_nan/pisnan for the NaN-aware functors); predux_max/predux_min
// fall back to a per-lane reduction, so HasMax/HasMin are not required.
template <typename Scalar>
struct min_max_traits {
  static constexpr bool PacketAccess = packet_traits<Scalar>::Vectorizable && packet_traits<Scalar>::HasCmp;
  // The loop without linear access also needs mergePacket, which is pmin or pmax.
  static constexpr bool MergePackets = PacketAccess && packet_traits<Scalar>::HasMin && packet_traits<Scalar>::HasMax;
};
template <typename Scalar, int NaNPropagation>
struct functor_traits<max_coeff_functor<Scalar, NaNPropagation>> : min_max_traits<Scalar> {};
template <typename Scalar, int NaNPropagation>
struct functor_traits<min_coeff_functor<Scalar, NaNPropagation>> : min_max_traits<Scalar> {};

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
  // Not for expensive expressions, because compilers do not inline them into all of the packets.
  static constexpr bool Unroll =
      Evaluator::CoeffReadCost < 8 && !enum_lt_not_dynamic(Evaluator::MaxInnerSizeAtCompileTime, 4 * PacketSize);

  // Without branches on the coefficients. The last packet can overlap the previous one, which does not change a maximum
  // or minimum.
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Scalar bestOfInnerVector(const Evaluator& eval, const Func& func,
                                                                        Index outer, Index innerSize) {
    Packet a = eval.template packetByOuterInner<Unaligned, Packet>(outer, 0);
    Index i = PacketSize;
    if (Unroll && innerSize >= 4 * PacketSize) {
      Packet b = eval.template packetByOuterInner<Unaligned, Packet>(outer, PacketSize);
      Packet c = eval.template packetByOuterInner<Unaligned, Packet>(outer, 2 * PacketSize);
      Packet d = eval.template packetByOuterInner<Unaligned, Packet>(outer, 3 * PacketSize);
      for (i = 4 * PacketSize; i <= innerSize - 4 * PacketSize; i += 4 * PacketSize) {
        a = func.mergePacket(a, eval.template packetByOuterInner<Unaligned, Packet>(outer, i));
        b = func.mergePacket(b, eval.template packetByOuterInner<Unaligned, Packet>(outer, i + PacketSize));
        c = func.mergePacket(c, eval.template packetByOuterInner<Unaligned, Packet>(outer, i + 2 * PacketSize));
        d = func.mergePacket(d, eval.template packetByOuterInner<Unaligned, Packet>(outer, i + 3 * PacketSize));
      }
      a = func.mergePacket(func.mergePacket(a, b), func.mergePacket(c, d));
    }
    for (; i < innerSize; i += PacketSize) {
      Index begin = numext::mini(i, innerSize - PacketSize);
      a = func.mergePacket(a, eval.template packetByOuterInner<Unaligned, Packet>(outer, begin));
    }
    return func.predux(a);
  }

  static EIGEN_DEVICE_FUNC inline void run(const Evaluator& eval, Func& func, Scalar& result, Index& outer,
                                           Index& inner) {
    Index outerSize = eval.outerSize();
    Index innerSize = eval.innerSize();
    if (innerSize < PacketSize) {
      ScalarImpl::run(eval, func, result, outer, inner);
      return;
    }

    // The first inner vector that holds the best coefficient. Selects, because a branch is hard to predict while better
    // coefficients are frequent.
    Scalar best = bestOfInnerVector(eval, func, 0, innerSize);
    Index bestOuter = 0;
    for (Index j = 1; j < outerSize; j++) {
      Scalar candidate = bestOfInnerVector(eval, func, j, innerSize);
      bool better = func.compareCoeff(best, candidate);
      bestOuter = better ? j : bestOuter;
      best = better ? candidate : best;
    }

    // The first coefficient equal to `best`, not the first one that `best` does not beat: that can be a NaN.
    outer = bestOuter;
    Packet bestPacket = pset1<Packet>(best);
    for (Index i = 0; i < innerSize; i += PacketSize) {
      Index begin = numext::mini(i, innerSize - PacketSize);
      Packet xprPacket = eval.template packetByOuterInner<Unaligned, Packet>(bestOuter, begin);
      if (predux_any(pcmp_eq(xprPacket, bestPacket))) {
        Scalar lanes[unpacket_traits<Packet>::size];
        pstoreu(lanes, xprPacket);
        int lane = -1;
        for (int k = PacketSize - 1; k >= 0; k--) lane = lanes[k] == best ? k : lane;
        if (lane < 0) break;
        inner = begin + lane;
        result = eval.coeffByOuterInner(outer, inner);
        return;
      }
    }

    // There is none: `best` is NaN, packets flush subnormals to zero, or the compiler rounds the packets differently in
    // the two loops.
    inner = 0;
    result = eval.coeffByOuterInner(outer, 0);
    for (Index i = 1; i < innerSize; i++) {
      Scalar xprCoeff = eval.coeffByOuterInner(outer, i);
      if (func.compareCoeff(result, xprCoeff)) {
        inner = i;
        result = xprCoeff;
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
      !DontVectorize && bool(Flags & PacketAccessBit) &&
      (Linearize ? functor_traits<Func>::PacketAccess : functor_traits<Func>::MergePackets);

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

// Fewer coefficients are compared by their scores, which is as fast.
struct squared_modulus_search_min_size : std::integral_constant<int, 16> {};

// Only matrices, because no solver searches a vector by this score.
template <typename Xpr, typename Evaluator = find_coeff_evaluator<Xpr>>
struct has_squared_modulus_search
    : bool_constant<!Xpr::IsVectorAtCompileTime && bool(Evaluator::Flags & PacketAccessBit) &&
                    min_max_traits<typename Xpr::RealScalar>::MergePackets &&
                    !enum_lt_not_dynamic(Evaluator::MaxInnerSizeAtCompileTime,
                                         packet_traits<typename Xpr::Scalar>::size) &&
                    !enum_lt_not_dynamic(Xpr::MaxSizeAtCompileTime, squared_modulus_search_min_size::value)> {};

// Specializations of scalar_score_coeff_op by users do not have the member Score_is_abs.
template <typename Scoring, typename Xpr, typename Enable = void>
struct use_squared_modulus_search : std::false_type {};
template <typename RealScalar, typename Xpr>
struct use_squared_modulus_search<scalar_score_coeff_op<std::complex<RealScalar>>, Xpr,
                                  typename scalar_score_coeff_op<std::complex<RealScalar>>::Score_is_abs>
    : has_squared_modulus_search<Xpr> {};

// Finds the largest score |x| from q(x) = (Re x)^2 + (Im x)^2. q and the scores are rounded, so
//   score(x) >= score(y) for all y  =>  q(x) >= (1 - 16 eps) max q,
// and only the scores of these x are compared.
template <typename Scoring, typename Xpr, typename RealScalar>
struct find_coeff_impl<CwiseUnaryOp<Scoring, Xpr>, max_coeff_functor<RealScalar, PropagateFast>,
                       std::enable_if_t<use_squared_modulus_search<Scoring, remove_all_t<Xpr>>::value>> {
  using Derived = CwiseUnaryOp<Scoring, Xpr>;
  using Func = max_coeff_functor<RealScalar, PropagateFast>;
  using Evaluator = find_coeff_evaluator<remove_all_t<Xpr>>;
  using Packet = typename Evaluator::Packet;
  using RealPacket = typename real_view<Packet>::type;
  static constexpr int PacketSize = unpacket_traits<Packet>::size;

  static EIGEN_DEVICE_FUNC inline void run(const Derived& xpr, Func& func, RealScalar& result, Index& outer,
                                           Index& inner) {
    // Copies, because compilers keep results whose addresses escape out of registers in the scalar loop.
    RealScalar best = result;
    Index bestOuter = outer, bestInner = inner;
    if (xpr.innerSize() < PacketSize || xpr.size() < squared_modulus_search_min_size::value ||
        !runPackets(xpr, func, best, bestOuter, bestInner)) {
      using ScalarEvaluator = find_coeff_evaluator<Derived>;
      find_coeff_loop<ScalarEvaluator, Func, /*Linear*/ false, /*Vectorize*/ false>::run(ScalarEvaluator(xpr), func,
                                                                                         result, outer, inner);
      return;
    }
    result = best;
    outer = bestOuter;
    inner = bestInner;
  }

  // Lanes 2 k and 2 k + 1 hold q(x_k).
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE RealPacket squaredModulus(const Evaluator& eval, Index outer,
                                                                         Index inner) {
    RealPacket x = RealPacket(eval.template packetByOuterInner<Unaligned, Packet>(outer, inner).v);
    RealPacket x2 = pmul(x, x);
    return padd(x2, RealPacket(pcplxflip(Packet(x2)).v));
  }

  // Starts from 0, so that a NaN is skipped where pmax(a, NaN) = a, as on x86.
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE RealScalar largestSquaredModulus(const Evaluator& eval, Index outer,
                                                                                Index innerSize) {
    RealPacket a = pzero(RealPacket());
    Index i = 0;
    if (innerSize >= 4 * PacketSize) {
      RealPacket b = a, c = a, d = a;
      for (; i <= innerSize - 4 * PacketSize; i += 4 * PacketSize) {
        a = pmax(a, squaredModulus(eval, outer, i));
        b = pmax(b, squaredModulus(eval, outer, i + PacketSize));
        c = pmax(c, squaredModulus(eval, outer, i + 2 * PacketSize));
        d = pmax(d, squaredModulus(eval, outer, i + 3 * PacketSize));
      }
      a = pmax(pmax(a, b), pmax(c, d));
    }
    // The last packet can overlap the previous one.
    for (; i < innerSize; i += PacketSize)
      a = pmax(a, squaredModulus(eval, outer, numext::mini(i, innerSize - PacketSize)));
    return predux_max(a);
  }

  // Returns false if max q overflows, is NaN, or is so small that underflow matters: packets can flush subnormals to
  // zero, which changes q by less than 4 min, so by less than eps max q if max q >= 4 min / eps.
  static EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE bool runPackets(const Derived& xpr, Func& func, RealScalar& result,
                                                             Index& outer, Index& inner) {
    const RealScalar eps = NumTraits<RealScalar>::epsilon();
    const RealScalar smallest = RealScalar(4) * (std::numeric_limits<RealScalar>::min)() / eps;
    const RealScalar highest = (std::numeric_limits<RealScalar>::max)() / RealScalar(2);
    const RealScalar shrink = RealScalar(1) - RealScalar(16) * eps;
    Evaluator eval(xpr.nestedExpression());
    const Scoring& scoring = xpr.functor();
    const Index outerSize = eval.outerSize(), innerSize = eval.innerSize();

    // Every x with q(x) >= shrink * max q is in one of the inner vectors first, ..., last.
    RealScalar largest(0);
    Index first = 0, last = 0;
    bool inRange = true;
    for (Index j = 0; j < outerSize; j++) {
      RealScalar q = largestSquaredModulus(eval, j, innerSize);
      inRange &= q <= highest;
      first = largest < shrink * q ? j : first;
      last = q >= shrink * largest ? j : last;
      largest = numext::maxi(largest, q);
    }
    if (!inRange || largest < smallest) return false;

    const RealScalar threshold = shrink * largest;
    const RealPacket thresholdPacket = pset1<RealPacket>(threshold);
    for (Index j = first; j <= last; j++) {
      for (Index i = 0; i < innerSize; i += PacketSize) {
        Index begin = numext::mini(i, innerSize - PacketSize);
        RealPacket q = squaredModulus(eval, j, begin);
        if (!predux_any(pcmp_le(thresholdPacket, q))) continue;
        RealScalar lanes[unpacket_traits<RealPacket>::size];
        pstoreu(lanes, q);
        for (Index k = 0; k < PacketSize; k++) {
          if (lanes[2 * k] < threshold) continue;
          RealScalar score = scoring(eval.coeffByOuterInner(j, begin + k));
          if (func.compareCoeff(result, score)) {
            outer = j;
            inner = begin + k;
            result = score;
          }
        }
      }
    }
    return true;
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
