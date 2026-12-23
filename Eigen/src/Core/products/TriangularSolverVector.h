// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2010 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TRIANGULAR_SOLVER_VECTOR_H
#define EIGEN_TRIANGULAR_SOLVER_VECTOR_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

namespace Eigen {

namespace internal {
// True when 1 / a neither overflows nor flushes to zero: max(|Re a|, |Im a|) >= min and norm1(a) <= 1 / min, which
// bound |1 / a| to [min, 1 / min]. Triangular solves multiply by such reciprocals and divide by other diagonal
// coefficients, as LAPACK's xGETF2 does below min. The tests form neither norm1(a) = |Re a| + |Im a|, which overflows
// near max, nor min - |Im a|, which is subnormal and flushes to 0 under FTZ. Scalars without IEEE 754 limits always
// multiply: their numeric_limits::min() need not be the smallest normal number (mpq_class's is 0). Nor need they have
// an order or abs (a finite field has neither), so their overload does not instantiate the test.
template <typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool has_safe_reciprocal(const Scalar&, false_type) {
  return true;
}

template <typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool has_safe_reciprocal(const Scalar& a, true_type) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  const RealScalar smallest = (std::numeric_limits<RealScalar>::min)();
  const RealScalar re = numext::abs(numext::real(a));
  const RealScalar im = numext::abs(numext::imag(a));
  return (int((numext::maxi)(re, im) >= smallest) & int(re <= RealScalar(1) / smallest - im)) != 0;
}

template <typename Scalar>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool has_safe_reciprocal(const Scalar& a) {
  return has_safe_reciprocal(a, bool_constant<numeric_limits_is_iec559<typename NumTraits<Scalar>::Real>::value>());
}

// Divides by a diagonal coefficient a with a safe reciprocal (see has_safe_reciprocal) through factors computed once:
// x / a = x (1 / a). Rounded twice, x (1 / a) can overflow where x / a rounds to max. packets<Packet>() divides packets
// of Scalar the same way.
template <typename Scalar>
struct diagonal_divider {
  Scalar inverse = Scalar(0);
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void set(const Scalar& a) { inverse = Scalar(1) / a; }
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Scalar divide(const Scalar& x) const { return x * inverse; }

  template <typename Packet>
  struct packet_divider {
    Packet inverse;
    EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet divide(const Packet& x) const { return pmul(x, inverse); }
  };
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE packet_divider<Packet> packets() const {
    return {pset1<Packet>(inverse)};
  }
};

// x / a = (x d) r with d r = conj(b) s, b = a / norm1(a) and s = 1 / (|b|^2 norm1(a)) <= (1 + sqrt(2)) / (2 min):
// d = conj(b) / 2, r = 2 s for s <= 1 and d = conj(b) s / 2, r = 2 for s > 1, both from 1 / norm1(a) >= min, since
// 1 / (2 norm1(a)) can be subnormal. Each term of x d is at most max(|Re x|, |Im x|) / 2 or |x / a| / 2: the quotient
// overflows only if x / a does, unlike x (1 / a). As r <= 2, underflow in x d costs each component of the quotient at
// most 2 denorm_min (4 min under flush-to-zero); in d only the smaller component can underflow, harmlessly.
template <typename T>
struct diagonal_divider<std::complex<T>> {
  std::complex<T> direction = std::complex<T>(0);
  T scale = T(0);
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void set(const std::complex<T>& a) {
    const T inverseNorm = T(1) / numext::norm1(a);
    const T re = numext::real(a) * inverseNorm * T(0.5);
    const T im = numext::imag(a) * inverseNorm * T(0.5);
    const T twoS = inverseNorm / (T(2) * (re * re + im * im));
    const bool fold = twoS > T(2);
    const T factor = fold ? twoS * T(0.5) : T(1);
    direction = std::complex<T>(re * factor, -im * factor);
    scale = fold ? T(2) : twoS;
  }
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE std::complex<T> divide(const std::complex<T>& x) const {
    const std::complex<T> rotated = complex_multiply(x, direction);
    return std::complex<T>(numext::real(rotated) * scale, numext::imag(rotated) * scale);
  }

  // Scales both components by r, as divide() does: multiplying by (r, 0) maps an infinite component to NaN (inf * 0).
  template <typename Packet>
  struct packet_divider {
    // T when Packet is std::complex<T>: before C++17 EIGEN_IF_CONSTEXPR is a plain if, so trsmKernelR's packet branch
    // is also instantiated for complex types that no backend vectorizes.
    using RealPacket = typename real_view<Packet>::type;
    Packet direction;
    RealPacket scale;
    EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Packet divide(const Packet& x) const {
      return conj_helper<Packet, RealPacket, false, false>().pmul(pmul(x, direction), scale);
    }
  };
  template <typename Packet>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE packet_divider<Packet> packets() const {
    return {pset1<Packet>(direction), pset1<typename packet_divider<Packet>::RealPacket>(scale)};
  }
};


// rhsIncr is the stride between consecutive elements of the right-hand-side vector (1 for a
// contiguous vector; a matrix solve reuses this kernel once per right-hand side with its inner stride).
template <bool IsLower, bool UnitDiag, typename Index, typename RhsScalar, typename CjLhs>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void triangular_solve_vector_device(Index size, const CjLhs& cjLhs,
                                                                          RhsScalar* rhs, Index rhsIncr) {
  for (Index n = 0; n < size; ++n) {
    const Index i = IsLower ? n : size - n - 1;
    const Index jbegin = IsLower ? 0 : i + 1;
    const Index jend = IsLower ? i : size;
    RhsScalar acc = rhs[i * rhsIncr];
    for (Index j = jbegin; j < jend; ++j) acc -= cjLhs(i, j) * rhs[j * rhsIncr];
    if (!UnitDiag) {
      if (acc != RhsScalar(0)) acc /= cjLhs(i, i);
    }
    rhs[i * rhsIncr] = acc;
  }
}

template <typename Scalar>
EIGEN_STRONG_INLINE Scalar trsv_multiply(const Scalar& a, const Scalar& b) {
  return a * b;
}

// Without the C99 Annex G recovery of infinite products.
template <typename T>
EIGEN_STRONG_INLINE std::complex<T> trsv_multiply(const std::complex<T>& a, const std::complex<T>& b) {
  return complex_multiply(a, b);
}

// Solves the Width x Width diagonal block of tri at (start, start) for x, unrolled: column k = 0, .., Width - 1
// (Lower) or Width - 1, .., 0 (Upper) divides x[k] by tri(k, k) through inv[k], then subtracts x[k] times the rest of
// the column from x.
template <int Mode, int Width, int K = 0>
struct trsv_panel_solve {
  static constexpr bool IsLower = (Mode & Lower) == Lower;
  static constexpr int kColumn = IsLower ? K : Width - 1 - K;
  static constexpr int kBegin = IsLower ? kColumn + 1 : 0;
  static constexpr int kEnd = IsLower ? Width : kColumn;

  template <int J, int End>
  struct update {
    template <typename Tri, typename Index, typename Scalar>
    static EIGEN_ALWAYS_INLINE void run(const Tri& tri, Index start, Scalar xk, Scalar* x) {
      x[J] -= trsv_multiply(xk, tri.coeff(start + J, start + kColumn));
      update<J + 1, End>::run(tri, start, xk, x);
    }
  };
  template <int End>
  struct update<End, End> {
    template <typename Tri, typename Index, typename Scalar>
    static EIGEN_ALWAYS_INLINE void run(const Tri&, Index, Scalar, Scalar*) {}
  };

  template <typename Tri, typename Index, typename Scalar>
  static EIGEN_ALWAYS_INLINE void run(const Tri& tri, Index start, Scalar* x, const diagonal_divider<Scalar>* inv) {
    if (!is_identically_zero(x[kColumn])) {
      EIGEN_IF_CONSTEXPR (!(Mode & UnitDiag)) x[kColumn] = inv[kColumn].divide(x[kColumn]);
      update<kBegin, kEnd>::run(tri, start, x[kColumn], x);
    }
    trsv_panel_solve<Mode, Width, K + 1>::run(tri, start, x, inv);
  }
};

template <int Mode, int Width>
struct trsv_panel_solve<Mode, Width, Width> {
  template <typename Tri, typename Index, typename Scalar>
  static EIGEN_ALWAYS_INLINE void run(const Tri&, Index, Scalar*, const diagonal_divider<Scalar>*) {}
};

// Classifies bits where it can: fast-math may assume that arithmetic results are finite.
template <typename Real>
EIGEN_ALWAYS_INLINE bool trsv_is_finite(Real value, true_type) {
  using FloatTraits = binary_floating_point_traits<Real>;
  EIGEN_FAST_MATH_CONSTANT_BARRIER(value);
  return (FloatTraits::bits(value) & FloatTraits::kExponentMask) != FloatTraits::kExponentMask;
}

template <typename Real>
EIGEN_ALWAYS_INLINE bool trsv_is_finite(const Real& value, false_type) {
  return (numext::isfinite)(value);
}

template <typename Scalar>
EIGEN_ALWAYS_INLINE bool trsv_is_finite(const Scalar& x) {
  return trsv_is_finite(x, has_iec559_binary_encoding<Scalar>());
}

template <typename T>
EIGEN_ALWAYS_INLINE bool trsv_is_finite(const std::complex<T>& x) {
  // Eagerly check both components so fast-math barriers do not force a branch between them.
  return (int(trsv_is_finite(numext::real(x))) & int(trsv_is_finite(numext::imag(x)))) != 0;
}

// Solves the panel in registers and returns true, unless a diagonal coefficient lacks a safe reciprocal or a
// row-major panel overflows: then it returns false, leaving rhs untouched, and the caller solves the panel.
template <int Mode, int Width, bool SafeDiagonal, typename Tri, typename Index, typename Scalar>
EIGEN_ALWAYS_INLINE bool trsv_solve_panel_in_registers(const Tri& tri, Index start, Scalar* rhs) {
  // diagonal_divider initializes its members: under UnitDiag inv is never read, but GCC at -O0 warns that it may be.
  diagonal_divider<Scalar> inv[Width];
  EIGEN_IF_CONSTEXPR (!(Mode & UnitDiag)) {
    EIGEN_IF_CONSTEXPR (!SafeDiagonal) {
      bool safe = true;
      for (int k = 0; k < Width; ++k) safe &= has_safe_reciprocal(tri.coeff(start + k, start + k));
      if (!safe) return false;
    }
    for (int k = 0; k < Width; ++k) inv[k].set(tri.coeff(start + k, start + k));
  }
  Scalar x[Width];
  for (int k = 0; k < Width; ++k) x[k] = rhs[start + k];
  trsv_panel_solve<Mode, Width>::run(tri, start, x, inv);
  // The caller solves a row-major triangle with each row's dot product, whose terms can cancel before they overflow;
  // the column updates above cannot. A nonzero x[k] updates every later row, so the last one solved is not finite if
  // any is. Under fast-math a NaN can compare equal to zero and skip its column, so every x[k] is checked.
  EIGEN_IF_CONSTEXPR (Tri::IsRowMajor) {
#if (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) || defined(_M_FP_FAST)
    bool finite = true;
    for (int k = 0; k < Width; ++k) finite &= trsv_is_finite(x[k]);
    if (!finite) return false;
#else
    if (!trsv_is_finite(x[(Mode & Lower) == Lower ? Width - 1 : 0])) return false;
#endif
  }
  for (int k = 0; k < Width; ++k) rhs[start + k] = x[k];
  return true;
}

// Solves a panel of width w <= Width in registers; see trsv_solve_panel_in_registers.
template <int Mode, int Width, bool SafeDiagonal>
struct trsv_panel_dispatch {
  template <typename Tri, typename Index, typename Scalar>
  static EIGEN_ALWAYS_INLINE bool run(Index w, const Tri& tri, Index start, Scalar* rhs) {
    if (w == Width) return trsv_solve_panel_in_registers<Mode, Width, SafeDiagonal>(tri, start, rhs);
    return trsv_panel_dispatch<Mode, Width - 1, SafeDiagonal>::run(w, tri, start, rhs);
  }
};

template <int Mode, bool SafeDiagonal>
struct trsv_panel_dispatch<Mode, 0, SafeDiagonal> {
  template <typename Tri, typename Index, typename Scalar>
  static EIGEN_ALWAYS_INLINE bool run(Index, const Tri&, Index, Scalar*) {
    return false;
  }
};

template <int Mode, int Width, bool SafeDiagonal, typename Tri, typename Index, typename Scalar>
EIGEN_ALWAYS_INLINE bool trsv_try_panel_in_registers(Index w, const Tri& tri, Index start, Scalar* rhs, true_type) {
  return trsv_panel_dispatch<Mode, Width, SafeDiagonal>::run(w, tri, start, rhs);
}

template <int Mode, int Width, bool SafeDiagonal, typename Tri, typename Index, typename Scalar>
EIGEN_ALWAYS_INLINE bool trsv_try_panel_in_registers(Index, const Tri&, Index, Scalar*, false_type) {
  return false;
}

// Built-in real scalars with IEEE 754 limits, and std::complex of them, are solved in registers when the triangle has
// the same scalar type. Other scalars keep the loops below: for them has_safe_reciprocal accepts every coefficient,
// diagonal_divider lacks the scaled complex division, or x[k] t(j, k), which the panels form, need not be t(j, k) x[k].
template <typename Scalar, typename TriScalar, typename Real = typename NumTraits<Scalar>::Real>
struct trsv_solves_in_registers
    : bool_constant<std::is_floating_point<Real>::value && numeric_limits_is_iec559<Real>::value &&
                    (std::is_same<Scalar, Real>::value || std::is_same<Scalar, std::complex<Real>>::value) &&
                    std::is_same<TriScalar, Scalar>::value> {};

// Panels wider than 8 keep the loops below, since the unrolled code grows as Width^3.
template <int Mode, int Width, bool SafeDiagonal, typename Tri, typename Index, typename Scalar>
EIGEN_ALWAYS_INLINE bool trsv_try_panel_in_registers(Index w, const Tri& tri, Index start, Scalar* rhs) {
  using InRegisters = bool_constant<trsv_solves_in_registers<Scalar, typename Tri::Scalar>::value>;
  return trsv_try_panel_in_registers<Mode, plain_enum_min(Width, 8), SafeDiagonal>(w, tri, start, rhs, InRegisters());
}

template <typename LhsScalar, typename RhsScalar, typename Index, int Mode, bool Conjugate, int StorageOrder,
          bool SafeDiagonal>
struct triangular_solve_vector<LhsScalar, RhsScalar, Index, OnTheRight, Mode, Conjugate, StorageOrder, SafeDiagonal> {
  static EIGEN_DEVICE_FUNC void run(Index size, const LhsScalar* _lhs, Index lhsStride, RhsScalar* rhs) {
    triangular_solve_vector<LhsScalar, RhsScalar, Index, OnTheLeft,
                            ((Mode & Upper) == Upper ? Lower : Upper) | (Mode & UnitDiag), Conjugate,
                            StorageOrder == RowMajor ? ColMajor : RowMajor, SafeDiagonal>::run(size, _lhs, lhsStride,
                                                                                               rhs);
  }
};

// forward and backward substitution, row-major, rhs is a vector
template <typename LhsScalar, typename RhsScalar, typename Index, int Mode, bool Conjugate, bool SafeDiagonal>
struct triangular_solve_vector<LhsScalar, RhsScalar, Index, OnTheLeft, Mode, Conjugate, RowMajor, SafeDiagonal> {
  enum { IsLower = ((Mode & Lower) == Lower) };
  static EIGEN_DEVICE_FUNC void run(Index size, const LhsScalar* _lhs, Index lhsStride, RhsScalar* rhs) {
#if defined(EIGEN_GPU_COMPILE_PHASE)

    using LhsMap = Map<const Matrix<LhsScalar, Dynamic, Dynamic, RowMajor>, 0, OuterStride<>>;
    const LhsMap lhs(_lhs, size, size, OuterStride<>(lhsStride));
    std::conditional_t<Conjugate, const CwiseUnaryOp<typename internal::scalar_conjugate_op<LhsScalar>, LhsMap>,
                       const LhsMap&>
        cjLhs(lhs);
    triangular_solve_vector_device<(IsLower != 0), (Mode & UnitDiag) != 0>(size, cjLhs, rhs, Index(1));
#else

    using LhsMap = Map<const Matrix<LhsScalar, Dynamic, Dynamic, RowMajor>, 0, OuterStride<> >;
    const LhsMap lhs(_lhs, size, size, OuterStride<>(lhsStride));

    using LhsMapper = const_blas_data_mapper<LhsScalar, Index, RowMajor>;
    using RhsMapper = const_blas_data_mapper<RhsScalar, Index, ColMajor>;

    std::conditional_t<Conjugate, const CwiseUnaryOp<typename internal::scalar_conjugate_op<LhsScalar>, LhsMap>,
                       const LhsMap&>
        cjLhs(lhs);
    constexpr Index PanelWidth = EIGEN_TUNE_TRIANGULAR_PANEL_WIDTH;
    for (Index pi = IsLower ? 0 : size; IsLower ? pi < size : pi > 0; IsLower ? pi += PanelWidth : pi -= PanelWidth) {
      Index actualPanelWidth = numext::mini(IsLower ? size - pi : pi, PanelWidth);

      Index r = IsLower ? pi : size - pi;  // remaining size
      if (r > 0) {
        // let's directly call the low level product function because:
        // 1 - it is faster to compile
        // 2 - it is slightly faster at runtime
        Index startRow = IsLower ? pi : pi - actualPanelWidth;
        Index startCol = IsLower ? 0 : pi;

        general_matrix_vector_product<Index, LhsScalar, LhsMapper, RowMajor, Conjugate, RhsScalar, RhsMapper,
                                      false>::run(actualPanelWidth, r,
                                                  LhsMapper(&lhs.coeffRef(startRow, startCol), lhsStride),
                                                  RhsMapper(rhs + startCol, 1), rhs + startRow, 1, RhsScalar(-1));
      }

      const Index startBlock = IsLower ? pi : pi - actualPanelWidth;
      if (trsv_try_panel_in_registers<Mode, PanelWidth, SafeDiagonal>(actualPanelWidth, cjLhs, startBlock, rhs))
        continue;
      for (Index k = 0; k < actualPanelWidth; ++k) {
        Index i = IsLower ? pi + k : pi - k - 1;
        Index s = IsLower ? pi : i + 1;
        if (k > 0)
          rhs[i] -= (cjLhs.row(i).segment(s, k).transpose().cwiseProduct(
                         Map<const Matrix<RhsScalar, Dynamic, 1> >(rhs + s, k)))
                        .sum();

        // Divide unconditionally so 0 / 0 and 0 / NaN produce NaN, matching triangular_solve_matrix for diagonal
        // division only (off-diagonal column updates for zero entries are still skipped in trsv_panel_solve::run).
        EIGEN_IF_CONSTEXPR (!(Mode & UnitDiag)) rhs[i] /= cjLhs(i, i);
      }
    }
#endif
  }
};

// forward and backward substitution, column-major, rhs is a vector
template <typename LhsScalar, typename RhsScalar, typename Index, int Mode, bool Conjugate, bool SafeDiagonal>
struct triangular_solve_vector<LhsScalar, RhsScalar, Index, OnTheLeft, Mode, Conjugate, ColMajor, SafeDiagonal> {
  enum { IsLower = ((Mode & Lower) == Lower) };
  static EIGEN_DEVICE_FUNC void run(Index size, const LhsScalar* _lhs, Index lhsStride, RhsScalar* rhs) {
#if defined(EIGEN_GPU_COMPILE_PHASE)

    using LhsMap = Map<const Matrix<LhsScalar, Dynamic, Dynamic, ColMajor>, 0, OuterStride<>>;
    const LhsMap lhs(_lhs, size, size, OuterStride<>(lhsStride));
    std::conditional_t<Conjugate, const CwiseUnaryOp<typename internal::scalar_conjugate_op<LhsScalar>, LhsMap>,
                       const LhsMap&>
        cjLhs(lhs);
    triangular_solve_vector_device<(IsLower != 0), (Mode & UnitDiag) != 0>(size, cjLhs, rhs, Index(1));
#else

    using LhsMap = Map<const Matrix<LhsScalar, Dynamic, Dynamic, ColMajor>, 0, OuterStride<> >;
    const LhsMap lhs(_lhs, size, size, OuterStride<>(lhsStride));
    using LhsMapper = const_blas_data_mapper<LhsScalar, Index, ColMajor>;
    using RhsMapper = const_blas_data_mapper<RhsScalar, Index, ColMajor>;
    std::conditional_t<Conjugate, const CwiseUnaryOp<typename internal::scalar_conjugate_op<LhsScalar>, LhsMap>,
                       const LhsMap&>
        cjLhs(lhs);
    constexpr Index PanelWidth = EIGEN_TUNE_TRIANGULAR_PANEL_WIDTH;

    for (Index pi = IsLower ? 0 : size; IsLower ? pi < size : pi > 0; IsLower ? pi += PanelWidth : pi -= PanelWidth) {
      Index actualPanelWidth = numext::mini(IsLower ? size - pi : pi, PanelWidth);
      Index startBlock = IsLower ? pi : pi - actualPanelWidth;
      Index endBlock = IsLower ? pi + actualPanelWidth : 0;

      if (!trsv_try_panel_in_registers<Mode, PanelWidth, SafeDiagonal>(actualPanelWidth, cjLhs, startBlock, rhs)) {
        for (Index k = 0; k < actualPanelWidth; ++k) {
          Index i = IsLower ? pi + k : pi - k - 1;
          // Divide unconditionally so 0 / 0 and 0 / NaN produce NaN, matching triangular_solve_matrix for diagonal
          // division only. Keep the column update when a nonzero entry divides to zero (infinite diagonal or
          // underflow), while still skipping off-diagonal updates when an initially zero entry remains zero.
          bool update = !is_identically_zero(rhs[i]);
          EIGEN_IF_CONSTEXPR (!(Mode & UnitDiag)) {
            rhs[i] /= cjLhs.coeff(i, i);
            update = update || !is_identically_zero(rhs[i]);
          }
          if (update) {
            Index r = actualPanelWidth - k - 1;  // remaining size
            Index s = IsLower ? i + 1 : i - r;
            if (r > 0) Map<Matrix<RhsScalar, Dynamic, 1>>(rhs + s, r) -= rhs[i] * cjLhs.col(i).segment(s, r);
          }
        }
      }
      Index r = IsLower ? size - endBlock : startBlock;  // remaining size
      if (r > 0) {
        // let's directly call the low level product function because:
        // 1 - it is faster to compile
        // 2 - it is slightly faster at runtime
        general_matrix_vector_product<Index, LhsScalar, LhsMapper, ColMajor, Conjugate, RhsScalar, RhsMapper,
                                      false>::run(r, actualPanelWidth,
                                                  LhsMapper(&lhs.coeffRef(endBlock, startBlock), lhsStride),
                                                  RhsMapper(rhs + startBlock, 1), rhs + endBlock, 1, RhsScalar(-1));
      }
    }
#endif
  }
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_TRIANGULAR_SOLVER_VECTOR_H
