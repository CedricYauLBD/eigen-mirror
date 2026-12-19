// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2009 Rohit Garg <rpg.314@gmail.com>
// Copyright (C) 2009-2010 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_GEOMETRY_SIMD_H
#define EIGEN_GEOMETRY_SIMD_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

template <class Derived, class OtherDerived>
struct quat_product<Architecture::Target, Derived, OtherDerived, float> {
  enum {
    AAlignment = traits<Derived>::Alignment,
    BAlignment = traits<OtherDerived>::Alignment,
    ResAlignment = traits<Quaternion<float> >::Alignment
  };
  static inline Quaternion<float> run(const QuaternionBase<Derived>& _a, const QuaternionBase<OtherDerived>& _b) {
    evaluator<typename Derived::Coefficients> ae(_a.coeffs());
    evaluator<typename OtherDerived::Coefficients> be(_b.coeffs());
    Quaternion<float> res;
    const float neg_zero = numext::bit_cast<float>(0x80000000u);
    const float arr[4] = {0.f, 0.f, 0.f, neg_zero};
    const Packet4f mask = ploadu<Packet4f>(arr);
    Packet4f a = ae.template packet<AAlignment, Packet4f>(0);
    Packet4f b = be.template packet<BAlignment, Packet4f>(0);
    Packet4f s1 = pmul(vec4f_swizzle1(a, 1, 2, 0, 2), vec4f_swizzle1(b, 2, 0, 1, 2));
    Packet4f sum = pmadd(vec4f_swizzle1(a, 3, 3, 3, 1), vec4f_swizzle1(b, 0, 1, 2, 1), s1);
    pstoret<float, Packet4f, ResAlignment>(
        &res.x(), padd(pmsub(a, vec4f_swizzle1(b, 3, 3, 3, 3),
                             pmul(vec4f_swizzle1(a, 2, 0, 1, 0), vec4f_swizzle1(b, 1, 2, 0, 0))),
                       pxor(mask, sum)));

    return res;
  }
};

template <class Derived>
struct quat_conj<Architecture::Target, Derived, float> {
  enum { ResAlignment = traits<Quaternion<float> >::Alignment };
  static inline Quaternion<float> run(const QuaternionBase<Derived>& q) {
    evaluator<typename Derived::Coefficients> qe(q.coeffs());
    Quaternion<float> res;
    const float neg_zero = numext::bit_cast<float>(0x80000000u);
    const float arr[4] = {neg_zero, neg_zero, neg_zero, 0.f};
    const Packet4f mask = ploadu<Packet4f>(arr);
    pstoret<float, Packet4f, ResAlignment>(&res.x(),
                                           pxor(mask, qe.template packet<traits<Derived>::Alignment, Packet4f>(0)));
    return res;
  }
};

template <typename VectorLhs, typename VectorRhs>
struct cross3_impl<Architecture::Target, VectorLhs, VectorRhs, float, true> {
  using DstPlainType = typename plain_matrix_type<VectorLhs>::type;
  static constexpr int DstAlignment = evaluator<DstPlainType>::Alignment;
  static constexpr int LhsAlignment = evaluator<VectorLhs>::Alignment;
  static constexpr int RhsAlignment = evaluator<VectorRhs>::Alignment;
  static inline DstPlainType run(const VectorLhs& lhs, const VectorRhs& rhs) {
    evaluator<VectorLhs> lhs_eval(lhs);
    evaluator<VectorRhs> rhs_eval(rhs);
    Packet4f a = lhs_eval.template packet<LhsAlignment, Packet4f>(0);
    Packet4f b = rhs_eval.template packet<RhsAlignment, Packet4f>(0);
    Packet4f mul1 = pmul(vec4f_swizzle1(a, 1, 2, 0, 3), vec4f_swizzle1(b, 2, 0, 1, 3));
    Packet4f mul2 = pmul(vec4f_swizzle1(a, 2, 0, 1, 3), vec4f_swizzle1(b, 1, 2, 0, 3));
    DstPlainType res;
    pstoret<float, Packet4f, DstAlignment>(res.data(), psub(mul1, mul2));
    // Ensure last component is 0 in case original a or b contain inf/nan.
    res[3] = 0.0f;
    return res;
  }
};

#if (defined EIGEN_VECTORIZE_SSE) || (EIGEN_ARCH_ARM64)

template <class Derived, class OtherDerived>
struct quat_product<Architecture::Target, Derived, OtherDerived, double> {
  enum { BAlignment = traits<OtherDerived>::Alignment, ResAlignment = traits<Quaternion<double> >::Alignment };

  static inline Quaternion<double> run(const QuaternionBase<Derived>& _a, const QuaternionBase<OtherDerived>& _b) {
    Quaternion<double> res;

    evaluator<typename Derived::Coefficients> ae(_a.coeffs());
    evaluator<typename OtherDerived::Coefficients> be(_b.coeffs());

    const double* a = _a.coeffs().data();
    Packet2d b_xy = be.template packet<BAlignment, Packet2d>(0);
    Packet2d b_zw = be.template packet<BAlignment, Packet2d>(2);
#if defined(EIGEN_VECTORIZE_AVX) && EIGEN_COMP_GNUC_STRICT
    // The sums of the Packet2d kernel below on one Packet4d, with their signs and swaps moved to the factors from b:
    //   res = ww*[x y z w] + yy*[z w -x -y] + zz*[-y x w -z] + xx*[w -z y -x]
    // The result is one store, so a load of any width forwards from it. Enabled where it was measured to pay.
    const double neg_zero = numext::bit_cast<double>(0x8000000000000000ull);
    // Built from b_xy and b_zw, not from a Packet4d load of b, so that both kernels load b the same way.
    const Packet4d b_xyzw = _mm256_insertf128_pd(_mm256_castpd128_pd256(b_xy), b_zw, 1);
    const Packet4d b_zwxy = _mm256_insertf128_pd(_mm256_castpd128_pd256(b_zw), b_xy, 1);
    const Packet4d b_yxwz = _mm256_permute_pd(b_xyzw, 5);
    const Packet4d b_wzyx = _mm256_permute_pd(b_zwxy, 5);
    const Packet4d t1 = pmadd(pset1<Packet4d>(a[3]), b_xyzw,
                              pmul(pset1<Packet4d>(a[1]), pxor(b_zwxy, _mm256_setr_pd(0.0, 0.0, neg_zero, neg_zero))));
    const Packet4d t2 = pmadd(pset1<Packet4d>(a[2]), pxor(b_yxwz, _mm256_setr_pd(neg_zero, 0.0, 0.0, neg_zero)),
                              pmul(pset1<Packet4d>(a[0]), pxor(b_wzyx, _mm256_setr_pd(0.0, neg_zero, 0.0, neg_zero))));
    pstoret<double, Packet4d, ResAlignment>(&res.x(), padd(t1, t2));
#else
    Packet2d a_xx = pset1<Packet2d>(a[0]);
    Packet2d a_yy = pset1<Packet2d>(a[1]);
    Packet2d a_zz = pset1<Packet2d>(a[2]);
    Packet2d a_ww = pset1<Packet2d>(a[3]);

    // two temporaries:
    Packet2d t1, t2;

    /*
     * t1 = ww*xy + yy*zw
     * t2 = zz*xy - xx*zw
     * res.xy = t1 +/- swap(t2)
     */
    t1 = pmadd(a_ww, b_xy, pmul(a_yy, b_zw));
    t2 = pmsub(a_zz, b_xy, pmul(a_xx, b_zw));
    pstoret<double, Packet2d, ResAlignment>(&res.x(), paddsub(t1, preverse(t2)));

    /*
     * t1 = ww*zw - yy*xy
     * t2 = zz*zw + xx*xy
     * res.zw = t1 -/+ swap(t2) = swap( swap(t1) +/- t2)
     */
    t1 = pmsub(a_ww, b_zw, pmul(a_yy, b_xy));
    t2 = pmadd(a_zz, b_zw, pmul(a_xx, b_xy));
    pstoret<double, Packet2d, ResAlignment>(&res.z(), preverse(paddsub(preverse(t1), t2)));
#endif

    return res;
  }
};

template <class Derived>
struct quat_conj<Architecture::Target, Derived, double> {
  enum { ResAlignment = traits<Quaternion<double> >::Alignment };
  static inline Quaternion<double> run(const QuaternionBase<Derived>& q) {
    evaluator<typename Derived::Coefficients> qe(q.coeffs());
    Quaternion<double> res;
    const double neg_zero = numext::bit_cast<double>(0x8000000000000000ull);
    const double arr1[2] = {neg_zero, neg_zero};
    const double arr2[2] = {neg_zero, 0.0};
    const Packet2d mask0 = ploadu<Packet2d>(arr1);
    const Packet2d mask2 = ploadu<Packet2d>(arr2);
    pstoret<double, Packet2d, ResAlignment>(&res.x(),
                                            pxor(mask0, qe.template packet<traits<Derived>::Alignment, Packet2d>(0)));
    pstoret<double, Packet2d, ResAlignment>(&res.z(),
                                            pxor(mask2, qe.template packet<traits<Derived>::Alignment, Packet2d>(2)));
    return res;
  }
};

#endif  // end EIGEN_VECTORIZE_SSE_OR_EIGEN_ARCH_ARM64

#ifdef EIGEN_VECTORIZE_AVX512
// Not with clang, where products of float transforms were measured not to pay on AVX512.
#if EIGEN_COMP_GNUC_STRICT
template <>
struct transform_store_columns<float, Packet4f, Packet16f> : std::true_type {
  template <int Alignment>
  static EIGEN_STRONG_INLINE void run(float* dst, const Packet4f& c0, const Packet4f& c1, const Packet4f& c2,
                                      const Packet4f& c3) {
    Packet16f m = _mm512_castps128_ps512(c0);
    m = _mm512_insertf32x4(m, c1, 1);
    m = _mm512_insertf32x4(m, c2, 2);
    m = _mm512_insertf32x4(m, c3, 3);
    pstoret<float, Packet16f, Alignment>(dst, m);
  }
};
#endif

template <>
struct transform_store_columns<double, Packet4d, Packet8d> : std::true_type {
  template <int Alignment>
  static EIGEN_STRONG_INLINE void run(double* dst, const Packet4d& c0, const Packet4d& c1, const Packet4d& c2,
                                      const Packet4d& c3) {
    pstoret<double, Packet8d, Alignment>(dst, _mm512_insertf64x4(_mm512_castpd256_pd512(c0), c1, 1));
    pstoret<double, Packet8d, Alignment>(dst + 8, _mm512_insertf64x4(_mm512_castpd256_pd512(c2), c3, 1));
  }
};
#elif defined(EIGEN_VECTORIZE_AVX)
template <>
struct transform_store_columns<float, Packet4f, Packet8f> : std::true_type {
  template <int Alignment>
  static EIGEN_STRONG_INLINE void run(float* dst, const Packet4f& c0, const Packet4f& c1, const Packet4f& c2,
                                      const Packet4f& c3) {
    pstoret<float, Packet8f, Alignment>(dst, _mm256_insertf128_ps(_mm256_castps128_ps256(c0), c1, 1));
    pstoret<float, Packet8f, Alignment>(dst + 8, _mm256_insertf128_ps(_mm256_castps128_ps256(c2), c3, 1));
  }
};
#endif

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_GEOMETRY_SIMD_H
