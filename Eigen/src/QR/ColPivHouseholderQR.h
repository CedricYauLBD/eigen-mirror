// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (C) 2009 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_COLPIVOTINGHOUSEHOLDERQR_H
#define EIGEN_COLPIVOTINGHOUSEHOLDERQR_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {
template <typename MatrixType_, typename PermutationIndex_>
struct traits<ColPivHouseholderQR<MatrixType_, PermutationIndex_>> : traits<MatrixType_> {
  using XprKind = MatrixXpr;
  using StorageKind = SolverStorage;
  using PermutationIndex = PermutationIndex_;
  enum { Flags = 0 };
};

}  // end namespace internal

/** \ingroup QR_Module
 *
 * \class ColPivHouseholderQR
 *
 * \brief Householder rank-revealing QR decomposition of a matrix with column-pivoting
 *
 * \tparam MatrixType_ the type of the matrix of which we are computing the QR decomposition
 *
 * This class performs a rank-revealing QR decomposition of a matrix \b A into matrices \b P, \b Q and \b R
 * such that
 * \f[
 *  \mathbf{A} \, \mathbf{P} = \mathbf{Q} \, \mathbf{R}
 * \f]
 * by using Householder transformations. Here, \b P is a permutation matrix, \b Q a unitary matrix and \b R an
 * upper triangular matrix.
 *
 * This decomposition performs column pivoting in order to be rank-revealing and improve
 * numerical stability. It is slower than HouseholderQR, and faster than FullPivHouseholderQR.
 *
 * Matrices with a dynamic number of columns, and more than 32 rows and columns, are factored in blocks, which makes
 * about half of the work matrix products. The workspace for this has the size of 32 rows and one column of the matrix.
 * The constructor with a size preallocates it. The products can still allocate memory of their own if the matrix is
 * large.
 *
 * This class supports the \link InplaceDecomposition inplace decomposition \endlink mechanism.
 *
 * \sa MatrixBase::colPivHouseholderQr()
 */
template <typename MatrixType_, typename PermutationIndex_>
class ColPivHouseholderQR : public SolverBase<ColPivHouseholderQR<MatrixType_, PermutationIndex_>>,
                            public RankRevealingBase<ColPivHouseholderQR<MatrixType_, PermutationIndex_>> {
 public:
  using MatrixType = MatrixType_;
  using Base = SolverBase<ColPivHouseholderQR>;
  using RankRevealingBase_ = RankRevealingBase<ColPivHouseholderQR>;
  friend class SolverBase<ColPivHouseholderQR>;
  friend class RankRevealingBase<ColPivHouseholderQR>;
  using RankRevealingBase_::dimensionOfKernel;
  using RankRevealingBase_::isInjective;
  using RankRevealingBase_::isInvertible;
  using RankRevealingBase_::isSurjective;
  using RankRevealingBase_::maxPivot;
  using RankRevealingBase_::nonzeroPivots;
  using RankRevealingBase_::rank;
  using RankRevealingBase_::setThreshold;
  using RankRevealingBase_::threshold;
  using PermutationIndex = PermutationIndex_;
  EIGEN_GENERIC_PUBLIC_INTERFACE(ColPivHouseholderQR)

  enum {
    MaxRowsAtCompileTime = MatrixType::MaxRowsAtCompileTime,
    MaxColsAtCompileTime = MatrixType::MaxColsAtCompileTime
  };
  using HCoeffsType = typename internal::plain_diag_type<MatrixType>::type;
  using PermutationType = PermutationMatrix<ColsAtCompileTime, MaxColsAtCompileTime, PermutationIndex>;
  using IntRowVectorType = typename internal::plain_row_type<MatrixType, PermutationIndex>::type;
  using RowVectorType = typename internal::plain_row_type<MatrixType>::type;
  using RealRowVectorType = typename internal::plain_row_type<MatrixType, RealScalar>::type;
  using HouseholderSequenceType =
      HouseholderSequence<MatrixType, internal::remove_all_t<typename HCoeffsType::ConjugateReturnType>>;
  using PlainObject = typename MatrixType::PlainObject;

 private:
  static constexpr Index BlockSize = 32;
  // Blocks need a workspace of dynamic size, for which m_temp must have room.
  using UsesBlocks = internal::bool_constant<MaxColsAtCompileTime == Dynamic>;

  static Index workspaceSize(Index rows, Index cols) {
    bool blocked = UsesBlocks::value && numext::mini(rows, cols) > BlockSize;
    return blocked ? cols * (BlockSize + 1) + rows : cols;
  }

  void init(Index rows, Index cols) {
    Index diag = numext::mini(rows, cols);
    m_hCoeffs.resize(diag);
    m_colsPermutation.resize(cols);
    m_colsTranspositions.resize(cols);
    m_temp.resize(workspaceSize(rows, cols));
    m_colNormsUpdated.resize(cols);
    m_colNormsDirect.resize(cols);
    m_isInitialized = false;
  }

 public:
  /**
   * \brief Default Constructor.
   *
   * The default constructor is useful in cases in which the user intends to
   * perform decompositions via ColPivHouseholderQR::compute(const MatrixType&).
   */
  ColPivHouseholderQR()
      : m_qr(),
        m_hCoeffs(),
        m_colsPermutation(),
        m_colsTranspositions(),
        m_temp(),
        m_colNormsUpdated(),
        m_colNormsDirect(),
        m_isInitialized(false) {}

  /** \brief Default Constructor with memory preallocation
   *
   * Like the default constructor but with preallocation of the internal data
   * according to the specified problem \a size.
   * \sa ColPivHouseholderQR()
   */
  ColPivHouseholderQR(Index rows, Index cols) : m_qr(rows, cols) { init(rows, cols); }

  /** \brief Constructs a QR factorization from a given matrix
   *
   * This constructor computes the QR factorization of the matrix \a matrix by calling
   * the method compute(). It is a short cut for:
   *
   * \code
   * ColPivHouseholderQR<MatrixType> qr(matrix.rows(), matrix.cols());
   * qr.compute(matrix);
   * \endcode
   *
   * \sa compute()
   */
  template <typename InputType>
  explicit ColPivHouseholderQR(const EigenBase<InputType>& matrix) : m_qr(matrix.rows(), matrix.cols()) {
    init(matrix.rows(), matrix.cols());
    compute(matrix.derived());
  }

  /** \brief Constructs a QR factorization from a given matrix
   *
   * This overloaded constructor is provided for \link InplaceDecomposition inplace decomposition \endlink when \c
   * MatrixType is a Eigen::Ref.
   *
   * \sa ColPivHouseholderQR(const EigenBase&)
   */
  template <typename InputType>
  explicit ColPivHouseholderQR(EigenBase<InputType>& matrix) : m_qr(matrix.derived()) {
    init(matrix.rows(), matrix.cols());
    computeInPlace();
  }

#ifdef EIGEN_PARSED_BY_DOXYGEN
  /** This method finds a solution x to the equation Ax=b, where A is the matrix of which
   * *this is the QR decomposition, if any exists.
   *
   * \param b the right-hand-side of the equation to solve.
   *
   * \returns a solution.
   *
   * \note_about_checking_solutions
   *
   * \note_about_arbitrary_choice_of_solution
   *
   * \note The solve stops at the first pivot that is zero in the active arithmetic mode, including subnormal pivots
   * when subnormal inputs are flushed to zero.
   *
   * Example: \include ColPivHouseholderQR_solve.cpp
   * Output: \verbinclude ColPivHouseholderQR_solve.out
   */
  template <typename Rhs>
  inline Solve<ColPivHouseholderQR, Rhs> solve(const MatrixBase<Rhs>& b) const;
#endif

  HouseholderSequenceType householderQ() const;
  HouseholderSequenceType matrixQ() const { return householderQ(); }

  /** \returns a reference to the matrix where the Householder QR decomposition is stored
   */
  const MatrixType& matrixQR() const {
    eigen_assert(m_isInitialized && "ColPivHouseholderQR is not initialized.");
    return m_qr;
  }

  /** \returns a reference to the matrix where the result Householder QR is stored
   * \warning The strict lower part of this matrix contains internal values.
   * Only the upper triangular part should be referenced. To get it, use
   * \code matrixR().template triangularView<Upper>() \endcode
   * For rank-deficient matrices, use
   * \code
   * matrixR().topLeftCorner(rank(), rank()).template triangularView<Upper>()
   * \endcode
   */
  const MatrixType& matrixR() const {
    eigen_assert(m_isInitialized && "ColPivHouseholderQR is not initialized.");
    return m_qr;
  }

  template <typename InputType>
  ColPivHouseholderQR& compute(const EigenBase<InputType>& matrix);

  /** \returns a const reference to the column permutation matrix */
  const PermutationType& colsPermutation() const {
    eigen_assert(m_isInitialized && "ColPivHouseholderQR is not initialized.");
    return m_colsPermutation;
  }

  /** \returns the determinant of the matrix of which
   * *this is the QR decomposition. It has only linear complexity
   * (that is, O(n) where n is the dimension of the square matrix)
   * as the QR decomposition has already been computed.
   *
   * \note This is only for square matrices.
   *
   * \warning a determinant can be very big or small, so for matrices
   * of large enough dimension, there is a risk of overflow/underflow.
   * One way to work around that is to use logAbsDeterminant() instead.
   *
   * \sa absDeterminant(), logAbsDeterminant(), MatrixBase::determinant()
   */
  typename MatrixType::Scalar determinant() const;

  /** \returns the absolute value of the determinant of the matrix of which
   * *this is the QR decomposition. It has only linear complexity
   * (that is, O(n) where n is the dimension of the square matrix)
   * as the QR decomposition has already been computed.
   *
   * \note This is only for square matrices.
   *
   * \warning a determinant can be very big or small, so for matrices
   * of large enough dimension, there is a risk of overflow/underflow.
   * One way to work around that is to use logAbsDeterminant() instead.
   *
   * \sa determinant(), logAbsDeterminant(), MatrixBase::determinant()
   */
  typename MatrixType::RealScalar absDeterminant() const;

  /** \returns the natural log of the absolute value of the determinant of the matrix of which
   * *this is the QR decomposition. It has only linear complexity
   * (that is, O(n) where n is the dimension of the square matrix)
   * as the QR decomposition has already been computed.
   *
   * \note This is only for square matrices.
   *
   * \note This method is useful to work around the risk of overflow/underflow that's inherent
   * to determinant computation.
   *
   * \sa determinant(), absDeterminant(), MatrixBase::determinant()
   */
  typename MatrixType::RealScalar logAbsDeterminant() const;

  /** \returns the sign of the determinant of the matrix of which
   * *this is the QR decomposition. It has only linear complexity
   * (that is, O(n) where n is the dimension of the square matrix)
   * as the QR decomposition has already been computed.
   *
   * \note This is only for square matrices.
   *
   * \note This method is useful to work around the risk of overflow/underflow that's inherent
   * to determinant computation.
   *
   * \sa determinant(), absDeterminant(), logAbsDeterminant(), MatrixBase::determinant()
   */
  typename MatrixType::Scalar signDeterminant() const;

  /** \returns the absolute value of the i-th pivot coefficient (for RankRevealingBase). */
  RealScalar pivotCoeff(Index i) const {
    return internal::pivoted_qr_pivot_magnitude(m_qr.coeff(i, i), i < this->m_nonzero_pivots);
  }

  /** \returns the inverse of the matrix of which *this is the QR decomposition.
   *
   * \note If this matrix is not invertible, the returned matrix has undefined coefficients.
   *       Use isInvertible() to first determine whether this matrix is invertible.
   */
  inline Inverse<ColPivHouseholderQR> inverse() const {
    eigen_assert(m_isInitialized && "ColPivHouseholderQR is not initialized.");
    return Inverse<ColPivHouseholderQR>(*this);
  }

  inline Index rows() const { return m_qr.rows(); }
  inline Index cols() const { return m_qr.cols(); }

  /** \returns a const reference to the vector of Householder coefficients used to represent the factor \c Q.
   *
   * For advanced uses only.
   */
  const HCoeffsType& hCoeffs() const { return m_hCoeffs; }

  /** \brief Reports whether the QR factorization was successful.
   *
   * \note This function always returns \c Success. It is provided for compatibility
   * with other factorization routines.
   * \returns \c Success
   */
  ComputationInfo info() const {
    eigen_assert(m_isInitialized && "Decomposition is not initialized.");
    return Success;
  }

#ifndef EIGEN_PARSED_BY_DOXYGEN
  template <typename RhsType, typename DstType>
  void _solve_impl(const RhsType& rhs, DstType& dst) const;

  template <bool Conjugate, typename RhsType, typename DstType>
  void _solve_impl_transposed(const RhsType& rhs, DstType& dst) const;
#endif

 protected:
  friend class internal::CompleteOrthogonalDecompositionImpl<MatrixType, PermutationIndex, ColPivHouseholderQR>;

  EIGEN_STATIC_ASSERT_NON_INTEGER(Scalar)

  void computeInPlace();
  void computeInPlaceNative();
  Index pivotColumn(Index k, RealScalar entry_threshold);
  Index computeBlocked(RealScalar entry_threshold, RealScalar norm_downdate_threshold, bool stable_norms,
                       Index& number_of_transpositions, std::true_type);
  Index computeBlocked(RealScalar, RealScalar, bool, Index&, std::false_type) { return 0; }

  MatrixType m_qr;
  HCoeffsType m_hCoeffs;
  PermutationType m_colsPermutation;
  IntRowVectorType m_colsTranspositions;
  RowVectorType m_temp;
  RealRowVectorType m_colNormsUpdated;
  RealRowVectorType m_colNormsDirect;
  bool m_isInitialized;
  Index m_det_p = 1;
};

template <typename MatrixType, typename PermutationIndex>
typename MatrixType::Scalar ColPivHouseholderQR<MatrixType, PermutationIndex>::determinant() const {
  eigen_assert(m_isInitialized && "HouseholderQR is not initialized.");
  EIGEN_INTERNAL_ASSERT_SQUARE_MSG(m_qr, "You can't take the determinant of a non-square matrix!");
  Scalar detQ;
  internal::householder_determinant<HCoeffsType, Scalar, NumTraits<Scalar>::IsComplex>::run(m_hCoeffs, detQ);
  if (!isInjective()) return Scalar(0);
  internal::scaled_product<Scalar> det = internal::scaled_prod(m_qr.diagonal());
  det.multiply(detQ * internal::scalar_from_index<Scalar>(m_det_p));
  return det.value();
}

template <typename MatrixType, typename PermutationIndex>
typename MatrixType::RealScalar ColPivHouseholderQR<MatrixType, PermutationIndex>::absDeterminant() const {
  eigen_assert(m_isInitialized && "ColPivHouseholderQR is not initialized.");
  EIGEN_INTERNAL_ASSERT_SQUARE_MSG(m_qr, "You can't take the determinant of a non-square matrix!");
  return isInjective() ? internal::scaled_prod(m_qr.diagonal()).abs() : RealScalar(0);
}

template <typename MatrixType, typename PermutationIndex>
typename MatrixType::RealScalar ColPivHouseholderQR<MatrixType, PermutationIndex>::logAbsDeterminant() const {
  eigen_assert(m_isInitialized && "ColPivHouseholderQR is not initialized.");
  EIGEN_INTERNAL_ASSERT_SQUARE_MSG(m_qr, "You can't take the determinant of a non-square matrix!");
  return isInjective() ? internal::log_abs_prod(m_qr.diagonal()) : -NumTraits<RealScalar>::infinity();
}

template <typename MatrixType, typename PermutationIndex>
typename MatrixType::Scalar ColPivHouseholderQR<MatrixType, PermutationIndex>::signDeterminant() const {
  eigen_assert(m_isInitialized && "ColPivHouseholderQR is not initialized.");
  EIGEN_INTERNAL_ASSERT_SQUARE_MSG(m_qr, "You can't take the determinant of a non-square matrix!");
  Scalar detQ;
  internal::householder_determinant<HCoeffsType, Scalar, NumTraits<Scalar>::IsComplex>::run(m_hCoeffs, detQ);
  return isInjective() ? (detQ * internal::scalar_from_index<Scalar>(m_det_p)) * m_qr.diagonal().array().sign().prod()
                       : Scalar(0);
}

/** Performs the QR factorization of the given matrix \a matrix. The result of
 * the factorization is stored into \c *this, and a reference to \c *this
 * is returned.
 *
 * \sa class ColPivHouseholderQR, ColPivHouseholderQR(const MatrixType&)
 */
template <typename MatrixType, typename PermutationIndex>
template <typename InputType>
ColPivHouseholderQR<MatrixType, PermutationIndex>& ColPivHouseholderQR<MatrixType, PermutationIndex>::compute(
    const EigenBase<InputType>& matrix) {
  m_qr.resize(matrix.rows(), matrix.cols());
  m_qr = matrix.derived();
  computeInPlace();
  return *this;
}

template <typename MatrixType, typename PermutationIndex>
void ColPivHouseholderQR<MatrixType, PermutationIndex>::computeInPlace() {
  computeInPlaceNative();
}

// Swaps the remaining column of largest norm into position k, and returns where it was.
template <typename MatrixType, typename PermutationIndex>
Index ColPivHouseholderQR<MatrixType, PermutationIndex>::pivotColumn(Index k, RealScalar entry_threshold) {
  // first, we look up in our table m_colNormsUpdated which column has the biggest norm
  Index biggest_col_index;
  RealScalar biggest_col_norm = m_colNormsUpdated.tail(m_qr.cols() - k).maxCoeff(&biggest_col_index);
  biggest_col_index += k;

  // Track the number of meaningful pivots but do not stop the decomposition to make
  // sure that the initial matrix is properly reproduced. See bug 941.
  if (this->m_nonzero_pivots == m_qr.diagonalSize() &&
      internal::is_negligible_pivot<RealScalar>(biggest_col_norm,
                                                entry_threshold * numext::sqrt(RealScalar(m_qr.rows() - k))))
    this->m_nonzero_pivots = k;

  // apply the transposition to the columns
  m_colsTranspositions.coeffRef(k) = static_cast<PermutationIndex>(biggest_col_index);
  if (k != biggest_col_index) {
    m_qr.col(k).swap(m_qr.col(biggest_col_index));
    std::swap(m_colNormsUpdated.coeffRef(k), m_colNormsUpdated.coeffRef(biggest_col_index));
    std::swap(m_colNormsDirect.coeffRef(k), m_colNormsDirect.coeffRef(biggest_col_index));
  }
  return biggest_col_index;
}

// Factors the leading columns in blocks, and returns how many. Within a block starting at column b, only the pivot
// columns and rows of the matrix are kept up to date. The other coefficients A lack the update A - V * F^*, where V
// holds the Householder vectors of the block and F.col(j) = conj(tau_j) * (A - V.leftCols(j) * F.leftCols(j)^*)^* *
// v_j. See Quintana-Orti, Sun, Bischof, "A BLAS-3 version of the QR factorization with column pivoting", SIAM J. Sci.
// Comput. 19(5), 1998.
//
// The delayed update leaves an error of about epsilon * |A.col(c).tail(rows - b)| in column c. A norm that has to be
// recomputed ends the block, as it does there, only if this error matters. Otherwise near-duplicate columns would end
// every block after one column.
template <typename MatrixType, typename PermutationIndex>
Index ColPivHouseholderQR<MatrixType, PermutationIndex>::computeBlocked(RealScalar entry_threshold,
                                                                        RealScalar norm_downdate_threshold,
                                                                        bool stable_norms,
                                                                        Index& number_of_transpositions,
                                                                        std::true_type) {
  Index rows = m_qr.rows();
  Index cols = m_qr.cols();
  Index size = m_qr.diagonalSize();
  if (size <= BlockSize) return 0;

  // m_temp starts with the coefficients that the unblocked algorithm uses.
  Map<Matrix<Scalar, Dynamic, Dynamic>> f(m_temp.data() + cols, cols, +BlockSize);
  Map<Matrix<Scalar, Dynamic, 1>> updated_col(m_temp.data() + cols * (BlockSize + 1), rows);
  // Leaves the recomputed norms a relative error of at most 1/16 of the square root of epsilon.
  RealScalar inaccurate_norm = RealScalar(16) * numext::sqrt(NumTraits<RealScalar>::epsilon());

  Index b = 0;
  while (size - b > BlockSize) {
    bool end_block = false;
    Index j = 0;
    for (; j < BlockSize && !end_block; ++j) {
      Index k = b + j;
      Index tail_rows = rows - k - 1;
      Index tail_cols = cols - k - 1;

      Index pivot = pivotColumn(k, entry_threshold);
      if (pivot != k) {
        f.row(k).head(j).swap(f.row(pivot).head(j));
        ++number_of_transpositions;
      }

      auto v = m_qr.col(k).tail(tail_rows + 1);
      auto previous_v = m_qr.block(k, b, tail_rows + 1, j);
      v.noalias() -= previous_v * f.row(k).head(j).adjoint();

      RealScalar beta;
      v.makeHouseholderInPlace(m_hCoeffs.coeffRef(k), beta);
      if (numext::abs(beta) > this->m_maxpivot) this->m_maxpivot = numext::abs(beta);

      v.coeffRef(0) = Scalar(1);
      Scalar tau = numext::conj(m_hCoeffs.coeff(k));
      auto previous_f = f.block(k + 1, 0, tail_cols, j);
      auto previous_v_times_v = m_temp.head(j).transpose();
      previous_v_times_v.noalias() = previous_v.adjoint() * v;
      f.col(j).tail(tail_cols).noalias() = tau * m_qr.bottomRightCorner(tail_rows + 1, tail_cols).adjoint() * v;
      f.col(j).tail(tail_cols).noalias() -= tau * previous_f * previous_v_times_v;

      m_qr.row(k).tail(tail_cols).noalias() -=
          m_qr.row(k).segment(b, j + 1) * f.block(k + 1, 0, tail_cols, j + 1).adjoint();
      v.coeffRef(0) = beta;

      for (Index c = k + 1; c < cols; ++c) {
        auto recompute_norm = [&]() -> RealScalar {
          auto tail = updated_col.head(tail_rows);
          tail = m_qr.col(c).tail(tail_rows);
          tail.noalias() -= m_qr.block(k + 1, b, tail_rows, j + 1) * f.row(c).head(j + 1).adjoint();
          RealScalar norm = stable_norms ? tail.stableNorm() : tail.norm();
          // The norm at the start of the block was the root of the sum of the squares of norm and removed.
          auto finished_rows = m_qr.col(c).segment(b, j + 1);
          RealScalar removed = stable_norms ? finished_rows.stableNorm() : finished_rows.norm();
          if (norm > inaccurate_norm * removed) return norm;
          end_block = true;
          return RealScalar(0);  // Marks the column.
        };
        internal::lawn176_norm_downdate(m_colNormsUpdated.coeffRef(c), m_colNormsDirect.coeffRef(c), m_qr.coeff(k, c),
                                        norm_downdate_threshold, recompute_norm);
      }
    }

    Index next = b + j;
    m_qr.bottomRightCorner(rows - next, cols - next).noalias() -=
        m_qr.block(next, b, rows - next, j) * f.block(next, 0, cols - next, j).adjoint();
    if (end_block) {
      for (Index c = next; c < cols; ++c) {
        if (!numext::is_exactly_zero(m_colNormsUpdated.coeff(c))) continue;
        auto tail = m_qr.col(c).tail(rows - next);
        m_colNormsDirect.coeffRef(c) = stable_norms ? tail.stableNorm() : tail.norm();
        m_colNormsUpdated.coeffRef(c) = m_colNormsDirect.coeff(c);
      }
    }
    b = next;
  }
  return b;
}

template <typename MatrixType, typename PermutationIndex>
void ColPivHouseholderQR<MatrixType, PermutationIndex>::computeInPlaceNative() {
  eigen_assert(m_qr.cols() <= NumTraits<PermutationIndex>::highest());

  Index rows = m_qr.rows();
  Index cols = m_qr.cols();
  Index size = m_qr.diagonalSize();

  m_hCoeffs.resize(size);

  m_temp.resize(workspaceSize(rows, cols));

  m_colsTranspositions.resize(m_qr.cols());
  Index number_of_transpositions = 0;

  // m_colNormsDirect caches the most recent directly computed column norms.
  m_colNormsDirect.resize(cols);
  m_colNormsUpdated.resize(cols);
  bool stable_norms = internal::column_norms_with_fallback(m_qr, m_colNormsDirect);

  // A column is negligible when its norm is below eps * maxnorm * sqrt((rows - k) / rows). The test is written without
  // squaring the norms, which overflow or underflow for entries beyond sqrt(max) or below sqrt(min).
  RealScalar entry_threshold = internal::pivoted_qr_entry_threshold(m_colNormsDirect, rows);
  internal::pivoted_qr_scaling<RealScalar> scaling;
  if (scaling.apply(m_qr, entry_threshold)) {
    stable_norms = internal::column_norms_with_fallback(m_qr, m_colNormsDirect);
    entry_threshold = internal::pivoted_qr_entry_threshold(m_colNormsDirect, rows);
  }
  m_colNormsUpdated = m_colNormsDirect;
  RealScalar norm_downdate_threshold = numext::sqrt(NumTraits<RealScalar>::epsilon());

  this->m_nonzero_pivots = size;  // the generic case is that in which all pivots are nonzero (invertible case)
  this->m_maxpivot = RealScalar(0);

  Index first_unblocked =
      computeBlocked(entry_threshold, norm_downdate_threshold, stable_norms, number_of_transpositions, UsesBlocks());

  for (Index k = first_unblocked; k < size; ++k) {
    if (pivotColumn(k, entry_threshold) != k) ++number_of_transpositions;

    // generate the householder vector, store it below the diagonal
    RealScalar beta;
    m_qr.col(k).tail(rows - k).makeHouseholderInPlace(m_hCoeffs.coeffRef(k), beta);

    // apply the householder transformation to the diagonal coefficient
    m_qr.coeffRef(k, k) = beta;

    // remember the maximum absolute value of diagonal coefficients
    if (numext::abs(beta) > this->m_maxpivot) this->m_maxpivot = numext::abs(beta);

    // apply the householder transformation
    m_qr.bottomRightCorner(rows - k, cols - k - 1)
        .applyHouseholderOnTheLeft(m_qr.col(k).tail(rows - k - 1), m_hCoeffs.coeffRef(k), &m_temp.coeffRef(k + 1));

    // update our table of norms of the columns
    for (Index j = k + 1; j < cols; ++j) {
      // The following implements the stable norm downgrade step discussed in
      // http://www.netlib.org/lapack/lawnspdf/lawn176.pdf
      // and used in LAPACK routines xGEQPF and xGEQP3.
      // See lines 278-297 in http://www.netlib.org/lapack/explore-html/dc/df4/sgeqpf_8f_source.html
      if (!numext::is_exactly_zero(m_colNormsUpdated.coeffRef(j))) {
        RealScalar temp = numext::abs(m_qr.coeffRef(k, j)) / m_colNormsUpdated.coeffRef(j);
        temp = (RealScalar(1) + temp) * (RealScalar(1) - temp);
        temp = temp < RealScalar(0) ? RealScalar(0) : temp;
        RealScalar temp2 =
            temp * numext::abs2<RealScalar>(m_colNormsUpdated.coeffRef(j) / m_colNormsDirect.coeffRef(j));
        if (temp2 <= norm_downdate_threshold) {
          // The updated norm has become too inaccurate so re-compute the column
          // norm directly.
          m_colNormsDirect.coeffRef(j) =
              stable_norms ? m_qr.col(j).tail(rows - k - 1).stableNorm() : m_qr.col(j).tail(rows - k - 1).norm();
          m_colNormsUpdated.coeffRef(j) = m_colNormsDirect.coeffRef(j);
        } else {
          m_colNormsUpdated.coeffRef(j) *= numext::sqrt(temp);
        }
      }
    }
  }

  m_colsPermutation.setIdentity(cols);
  for (Index k = 0; k < size; ++k)
    m_colsPermutation.applyTranspositionOnTheRight(k, static_cast<Index>(m_colsTranspositions.coeff(k)));

  scaling.undo(m_qr, this->m_maxpivot, this->m_nonzero_pivots);

  m_det_p = (number_of_transpositions % 2) ? -1 : 1;
  m_isInitialized = true;
}

#ifndef EIGEN_PARSED_BY_DOXYGEN
template <typename MatrixType_, typename PermutationIndex_>
template <typename RhsType, typename DstType>
void ColPivHouseholderQR<MatrixType_, PermutationIndex_>::_solve_impl(const RhsType& rhs, DstType& dst) const {
  const Index nonzero_pivots = internal::pivoted_qr_solve_pivots(m_qr, nonzeroPivots());

  if (nonzero_pivots == 0) {
    dst.setZero();
    return;
  }

  typename RhsType::PlainObject c(rhs);

  c.applyOnTheLeft(householderQ().setLength(nonzero_pivots).adjoint());

  m_qr.topLeftCorner(nonzero_pivots, nonzero_pivots)
      .template triangularView<Upper>()
      .solveInPlace(c.topRows(nonzero_pivots));

  for (Index i = 0; i < nonzero_pivots; ++i) dst.row(m_colsPermutation.indices().coeff(i)) = c.row(i);
  for (Index i = nonzero_pivots; i < cols(); ++i) dst.row(m_colsPermutation.indices().coeff(i)).setZero();
}

template <typename MatrixType_, typename PermutationIndex_>
template <bool Conjugate, typename RhsType, typename DstType>
void ColPivHouseholderQR<MatrixType_, PermutationIndex_>::_solve_impl_transposed(const RhsType& rhs,
                                                                                 DstType& dst) const {
  const Index nonzero_pivots = internal::pivoted_qr_solve_pivots(m_qr, nonzeroPivots());

  if (nonzero_pivots == 0) {
    dst.setZero();
    return;
  }

  typename RhsType::PlainObject c(m_colsPermutation.transpose() * rhs);

  m_qr.topLeftCorner(nonzero_pivots, nonzero_pivots)
      .template triangularView<Upper>()
      .transpose()
      .template conjugateIf<Conjugate>()
      .solveInPlace(c.topRows(nonzero_pivots));

  dst.topRows(nonzero_pivots) = c.topRows(nonzero_pivots);
  dst.bottomRows(rows() - nonzero_pivots).setZero();

  dst.applyOnTheLeft(householderQ().setLength(nonzero_pivots).template conjugateIf<!Conjugate>());
}
#endif

namespace internal {

template <typename DstXprType, typename MatrixType, typename PermutationIndex>
struct Assignment<DstXprType, Inverse<ColPivHouseholderQR<MatrixType, PermutationIndex>>,
                  internal::assign_op<typename DstXprType::Scalar,
                                      typename ColPivHouseholderQR<MatrixType, PermutationIndex>::Scalar>,
                  Dense2Dense> {
  using QrType = ColPivHouseholderQR<MatrixType, PermutationIndex>;
  using SrcXprType = Inverse<QrType>;
  static void run(DstXprType& dst, const SrcXprType& src,
                  const internal::assign_op<typename DstXprType::Scalar, typename QrType::Scalar>&) {
    dst = src.nestedExpression().solve(MatrixType::Identity(src.rows(), src.cols()));
  }
};

}  // end namespace internal

/** \returns the matrix Q as a sequence of householder transformations.
 * You can extract the meaningful part only by using:
 * \code qr.householderQ().setLength(qr.nonzeroPivots()) \endcode*/
template <typename MatrixType, typename PermutationIndex>
typename ColPivHouseholderQR<MatrixType, PermutationIndex>::HouseholderSequenceType
ColPivHouseholderQR<MatrixType, PermutationIndex>::householderQ() const {
  eigen_assert(m_isInitialized && "ColPivHouseholderQR is not initialized.");
  return HouseholderSequenceType(m_qr, m_hCoeffs.conjugate());
}

/** \return the column-pivoting Householder QR decomposition of \c *this.
 *
 * \sa class ColPivHouseholderQR
 */
template <typename Derived>
template <typename PermutationIndexType>
ColPivHouseholderQR<typename MatrixBase<Derived>::PlainObject, PermutationIndexType>
MatrixBase<Derived>::colPivHouseholderQr() const {
  return ColPivHouseholderQR<PlainObject, PermutationIndexType>(eval());
}

}  // end namespace Eigen

#endif  // EIGEN_COLPIVOTINGHOUSEHOLDERQR_H
