// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_RANK_REVEALING_BASE_H
#define EIGEN_RANK_REVEALING_BASE_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

/** \internal Stores the column norms of \a block in \a norms, using the fast norm() unless the largest of them is
 * outside the range where it is accurate for the rank decisions that follow: the sum of squares overflows when the
 * norm exceeds ~sqrt(max), and rank decisions compare residual column norms N with eps * maxnorm. The squares of
 * the entries of a column of norm N below 2*sqrt(rows*min) can be lost (flushed to zero) to the point of losing a
 * constant fraction of N^2, so the fast norm must not be used once eps * maxnorm falls below that. Then the norms are
 * recomputed with stableNorm().
 * \returns whether stableNorm() was used, so that later recomputations of partial column norms use it as well.
 */
template <typename BlockType, typename NormsType>
bool column_norms_with_fallback(const BlockType& block, NormsType& norms) {
  using RealScalar = typename NumTraits<typename BlockType::Scalar>::Real;
  norms = block.colwise().norm();
  if (block.size() == 0) return false;
  const RealScalar maxnorm = norms.maxCoeff();
  const RealScalar smallest_accurate =
      RealScalar(2) * numext::sqrt((std::numeric_limits<RealScalar>::min)() * RealScalar(block.rows())) /
      NumTraits<RealScalar>::epsilon();
  // Comparisons against finite bounds, which survive -ffinite-math-only, unlike isfinite().
  if (EIGEN_PREDICT_FALSE(!(maxnorm >= smallest_accurate && maxnorm <= NumTraits<RealScalar>::highest()))) {
    norms = block.colwise().stableNorm();
    return true;
  }
  return false;
}

/** \internal Whether a pivot of the given magnitude is treated as zero for nonzeroPivots(), with t the absolute
 * threshold: magnitude < t, or magnitude == t == 0, so that a zero pivot is zero where t is 0 (a zero matrix,
 * eps * maxnorm underflowing, flush-to-zero). Otherwise this is magnitude < t: an infinite pivot is not zero where t is
 * infinite, and no pivot is zero where t is NaN.
 */
template <typename RealScalar>
inline bool is_negligible_pivot(const RealScalar& magnitude, const RealScalar& absolute_threshold) {
  return magnitude < absolute_threshold ||
         (numext::is_exactly_zero(magnitude) && numext::is_exactly_zero(absolute_threshold));
}

/** \internal The absolute threshold per entry of a column-pivoting QR, eps * max_j |a_j| / sqrt(rows), from the
 * column norms \a norms: step k treats a residual column of rows - k entries as negligible below it times
 * sqrt(rows - k). A NaN norm makes it NaN, so that no pivot is negligible and the NaN reaches the solution.
 */
template <typename NormsType>
typename NormsType::Scalar pivoted_qr_entry_threshold(const NormsType& norms, Index rows) {
  using RealScalar = typename NormsType::Scalar;
  if (norms.size() == 0) return RealScalar(0);
  return RealScalar(norms.template maxCoeff<PropagateNaN>()) * NumTraits<RealScalar>::epsilon() /
         numext::sqrt(RealScalar(rows));
}

/** \internal 
 * apply() scales where \a absolute_threshold, the smallest magnitude below which the decomposition treats a pivot
 * as negligible, is below numeric_limits<>::min(): the threshold is subnormal or zero, and so are many entries, whose
 * arithmetic loses relative precision.
 *
 * undo() scales back the R factor stored in the upper trapezoid and \a maxpivot; the Householder vectors below the
 * diagonal and their coefficients do not depend on the scale. Scaled back, a pivot that nonzeroPivots() counts can
 * round to 0: the count stops at the first stored zero and retains subnormal pivots even when input flushing is
 * enabled.
 */
template <typename RealScalar>
class pivoted_qr_scaling {
 public:
  /** \returns whether \a qr was scaled */
  template <typename QRMatrix>
  bool apply(QRMatrix& qr, const RealScalar& absolute_threshold) {
    if (!(absolute_threshold < (std::numeric_limits<RealScalar>::min)())) return false;
    m_reference = safe_scaling<RealScalar>::max_abs_component(qr);
    m_factors = safe_scaling<RealScalar>::scale_in_place(qr, m_reference);
    return active();
  }

  /** Scales only the upper trapezoid of \a x, whose strictly lower part is left as is, where eps times its largest
   * entry is below min(). This is for a computation that makes no pivoting decisions on \a x, so that the scale only
   * has to keep its results out of the range where flushing them costs more than rounding.
   * \returns whether \a x was scaled */
  template <typename Block>
  bool apply_upper(Block&& x) {
    RealScalar reference(0);
    for (Index j = 0; j < x.cols(); ++j) {
      const RealScalar column =
          safe_scaling<RealScalar>::max_abs_component(x.block(0, j, (std::min)(j + 1, x.rows()), 1));
      if ((numext::isnan)(column)) return false;
      reference = numext::maxi(reference, column);
    }
    if (!(reference > RealScalar(0) &&
          NumTraits<RealScalar>::epsilon() * reference < (std::numeric_limits<RealScalar>::min)()))
      return false;
    m_reference = reference;
    auto upper = x.template triangularView<Upper>();
    m_factors = safe_scaling<RealScalar>::scale_to(upper, x, m_reference);
    return active();
  }

  /** Scales back the upper trapezoid of \a x. */
  template <typename Block>
  void undo_upper(Block&& x) const {
    if (!active()) return;
    safe_scaling<RealScalar>::unscale_to(x.template triangularView<Upper>(), x, m_reference, m_factors);
  }

  template <typename QRMatrix>
  void undo(QRMatrix& qr, RealScalar& maxpivot, Index& nonzero_pivots) const {
    if (!active()) return;
    undo_upper(qr.topRows(qr.diagonalSize()));
    Matrix<RealScalar, 1, 1> pivot(maxpivot);
    safe_scaling<RealScalar>::unscale_in_place(pivot, m_reference, m_factors);
    maxpivot = pivot(0);
    for (Index i = 0; i < nonzero_pivots; ++i) {
      const auto& diagonal = qr.coeff(i, i);
      if (numext::is_exactly_zero_no_flush(numext::real(diagonal)) &&
          (!NumTraits<typename QRMatrix::Scalar>::IsComplex ||
           numext::is_exactly_zero_no_flush(numext::imag(diagonal)))) {
        nonzero_pivots = i;
        break;
      }
    }
  }

 private:
  bool active() const { return m_factors.scale != RealScalar(1) || m_factors.invScale != RealScalar(1); }

  RealScalar m_reference = RealScalar(0);
  safe_scaling_factors<RealScalar> m_factors;
};

template <typename Scalar>
typename NumTraits<Scalar>::Real pivoted_qr_pivot_magnitude(const Scalar& pivot, bool computed_pivot) {
  // A computed QR pivot is a real Householder beta. A complex modulus can flush a subnormal beta on output.
  if (NumTraits<Scalar>::IsComplex && computed_pivot) return numext::abs(numext::real(pivot));
  return numext::abs(pivot);
}

template <typename QRMatrix>
Index pivoted_qr_solve_pivots(const QRMatrix&, Index nonzero_pivots, false_type) {
  return nonzero_pivots;
}

template <typename QRMatrix>
Index pivoted_qr_solve_pivots(const QRMatrix& qr, Index nonzero_pivots, true_type) {
  using RealScalar = typename NumTraits<typename QRMatrix::Scalar>::Real;
  using Binary = binary_floating_point_traits<RealScalar>;
  // The scan reads the representation, so that it costs no subnormal arithmetic; the probe below, which does, runs
  // only where a leading pivot is zero or subnormal.
  Index i = 0;
  while (i < nonzero_pivots && !is_zero_or_subnormal_magnitude(component_magnitude(qr.coeff(i, i)))) ++i;
  if (EIGEN_PREDICT_TRUE(i == nonzero_pivots)) return nonzero_pivots;

  // The product is normal unless the subnormal operand is flushed on input. Keep the operands volatile so the
  // probe runs in the current mode, which may differ from the mode used for factorization.
  const typename Binary::Bits half_min_bits = Binary::kExponentUnit >> 1;
  volatile RealScalar half_min = numext::bit_cast<RealScalar>(half_min_bits);
  volatile RealScalar two = RealScalar(2);
  // The triangular solve and the Householder sequence must use the same leading pivots.
  return numext::is_exactly_zero(half_min * two) ? i : nonzero_pivots;
}

/** \internal Size of the leading triangular system with divisors usable in the current floating-point mode. */
template <typename QRMatrix>
Index pivoted_qr_solve_pivots(const QRMatrix& qr, Index nonzero_pivots) {
  using Scalar = typename QRMatrix::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  return pivoted_qr_solve_pivots(qr, nonzero_pivots, use_subnormal_preserving_scaling<RealScalar, Scalar>());
}

/** \internal The test by which rank() counts the pivot of magnitude \a pivot as nonzero.
 * Anything that uses the pivots that rank() counts must use it, so that the two agree in every floating-point mode.
 * When the absolute threshold, max pivot * relative threshold, is below min() but the relative threshold is not, output
 * flushing would turn it into zero, so the test compares at the scale of the max pivot.
 */
template <typename RealScalar>
class rank_pivot_test {
 public:
  rank_pivot_test(const RealScalar& max_pivot, const RealScalar& relative_threshold)
      : m_inv_scale(1), m_scaled_threshold(max_pivot * relative_threshold), m_scaled(false) {
    EIGEN_IF_CONSTEXPR (use_subnormal_preserving_scaling<RealScalar, RealScalar>::value) {
      const RealScalar normal_min = (std::numeric_limits<RealScalar>::min)();
      if (EIGEN_PREDICT_FALSE(m_scaled_threshold < normal_min && relative_threshold >= normal_min &&
                              max_pivot > RealScalar(0))) {
        m_inv_scale = safe_scaling<RealScalar>::compute_floor_factors(max_pivot).invScale;
        m_scaled_threshold = (max_pivot * m_inv_scale) * relative_threshold;
        m_scaled = true;
      }
    }
  }

  bool operator()(const RealScalar& pivot) const {
    return EIGEN_PREDICT_FALSE(m_scaled) ? pivot * m_inv_scale > m_scaled_threshold : pivot > m_scaled_threshold;
  }

 private:
  RealScalar m_inv_scale;
  // max pivot * relative threshold * m_inv_scale, where m_inv_scale is 1 unless m_scaled.
  RealScalar m_scaled_threshold;
  bool m_scaled;
};

}  // end namespace internal

/** \brief CRTP mixin providing threshold management, rank computation, and rank-derived queries
 *         for rank-revealing decompositions (FullPivLU, ColPivHouseholderQR, FullPivHouseholderQR).
 *
 * \tparam Derived the concrete decomposition class (CRTP parameter)
 *
 * The derived class must provide:
 *   - rows(), cols() (inherited from SolverBase)
 *   - m_isInitialized (bool member, also used by SolverBase)
 *   - pivotCoeff(Index i) returning the absolute value of the i-th pivot
 */
template <typename Derived>
class RankRevealingBase {
 public:
  using Scalar = typename internal::traits<Derived>::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;

  RankRevealingBase()
      : m_usePrescribedThreshold(false),
        m_prescribedThreshold(RealScalar(0)),
        m_maxpivot(RealScalar(0)),
        m_nonzero_pivots(0) {}

  /** Allows to prescribe a threshold to be used by certain methods, such as rank(),
   * which need to determine when pivots are to be considered nonzero. This is not used for the
   * decomposition itself, except by CompleteOrthogonalDecomposition, whose rank is determined by compute().
   *
   * When it needs to get the threshold value, Eigen calls threshold(). By default, this is
   * \f$ 4 \, \min(rows, cols) \, \epsilon \f$, where \f$ \epsilon \f$ is \c NumTraits<Scalar>::epsilon() and
   * \a rows and \a cols are the dimensions of the decomposed matrix.
   * Once you have called the present method setThreshold(const RealScalar&),
   * your value is used instead.
   *
   * \param threshold The new value to use as the threshold.
   *
   * A pivot will be considered nonzero if its absolute value is strictly greater than
   *  \f$ threshold \times \vert maxpivot \vert \f$
   * where maxpivot is the biggest pivot.
   *
   * If you want to come back to the default behavior, call setThreshold(Default_t)
   */
  Derived& setThreshold(const RealScalar& threshold) {
    m_usePrescribedThreshold = true;
    m_prescribedThreshold = threshold;
    return self();
  }

  /** Allows to come back to the default behavior, letting Eigen use its default formula for
   * determining the threshold.
   *
   * You should pass the special object Eigen::Default as parameter here.
   * \code dec.setThreshold(Eigen::Default); \endcode
   *
   * See the documentation of setThreshold(const RealScalar&).
   */
  Derived& setThreshold(Default_t) {
    m_usePrescribedThreshold = false;
    return self();
  }

  /** Returns the threshold that will be used by certain methods such as rank(): the value given to
   * setThreshold(const RealScalar&), or by default \f$ 4 \, \min(rows, cols) \, \epsilon \f$ with
   * \f$ \epsilon \f$ = \c NumTraits<Scalar>::epsilon(). It is relative to the biggest pivot.
   */
  RealScalar threshold() const {
    eigen_assert(self().m_isInitialized || m_usePrescribedThreshold);
    // Higham's backward error bound: ||ΔA||₂ ≤ c·min(m,n)·u·||A||₂.
    // The factor of 4 covers the constant c.
    return m_usePrescribedThreshold
               ? m_prescribedThreshold
               : NumTraits<Scalar>::epsilon() * RealScalar(4 * (std::min)(self().rows(), self().cols()));
  }

  /** \returns the rank of the matrix of which *this is the decomposition.
   *
   * \note This method has to determine which pivots should be considered nonzero.
   *       For that, it uses the threshold value that you can control by calling
   *       setThreshold(const RealScalar&).
   */
  inline Index rank() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    const internal::rank_pivot_test<RealScalar> is_nonzero(numext::abs(m_maxpivot), threshold());
    Index result = 0;
    for (Index i = 0; i < m_nonzero_pivots; ++i) result += is_nonzero(self().pivotCoeff(i));
    return result;
  }

  /** \returns the dimension of the kernel of the matrix of which *this is the decomposition.
   *
   * \note This method has to determine which pivots should be considered nonzero.
   *       For that, it uses the threshold value that you can control by calling
   *       setThreshold(const RealScalar&).
   */
  inline Index dimensionOfKernel() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    return self().cols() - rank();
  }

  /** \returns true if the matrix of which *this is the decomposition represents an injective
   *          linear map, i.e. has trivial kernel; false otherwise.
   *
   * \note This method has to determine which pivots should be considered nonzero.
   *       For that, it uses the threshold value that you can control by calling
   *       setThreshold(const RealScalar&).
   */
  inline bool isInjective() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    return rank() == self().cols();
  }

  /** \returns true if the matrix of which *this is the decomposition represents a surjective
   *          linear map; false otherwise.
   *
   * \note This method has to determine which pivots should be considered nonzero.
   *       For that, it uses the threshold value that you can control by calling
   *       setThreshold(const RealScalar&).
   */
  inline bool isSurjective() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    return rank() == self().rows();
  }

  /** \returns true if the matrix of which *this is the decomposition is invertible.
   *
   * \note This method has to determine which pivots should be considered nonzero.
   *       For that, it uses the threshold value that you can control by calling
   *       setThreshold(const RealScalar&).
   */
  inline bool isInvertible() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    return isInjective() && isSurjective();
  }

  /** \returns the number of nonzero pivots in the decomposition.
   * Here nonzero is meant in the exact sense, not in a fuzzy sense.
   * So that notion isn't really intrinsically interesting, but it is
   * still useful when implementing algorithms.
   *
   * \sa rank()
   */
  inline Index nonzeroPivots() const {
    eigen_assert(self().m_isInitialized && "Decomposition is not initialized.");
    return m_nonzero_pivots;
  }

  /** \returns the absolute value of the biggest pivot, i.e. the biggest
   *          diagonal coefficient of U (or R).
   */
  RealScalar maxPivot() const { return m_maxpivot; }

 protected:
  bool m_usePrescribedThreshold;
  RealScalar m_prescribedThreshold;
  RealScalar m_maxpivot;
  Index m_nonzero_pivots;

 private:
  Derived& self() { return static_cast<Derived&>(*this); }
  const Derived& self() const { return static_cast<const Derived&>(*this); }
};

}  // end namespace Eigen

#endif  // EIGEN_RANK_REVEALING_BASE_H
