// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TEST_QR_TEST_HELPERS_H
#define EIGEN_TEST_QR_TEST_HELPERS_H

#include "fp_control.h"

template <typename QRType>
void qr_configure_blocking(QRType&) {}
template <typename MatrixType>
void qr_configure_blocking(RandColPivHouseholderQR<MatrixType>& qr) {
  qr.setBlockSize(4).setSeed(0x5ca1e);
}
template <typename MatrixType>
void qr_configure_blocking(RandCompleteOrthogonalDecomposition<MatrixType>& cod) {
  cod.setBlockSize(4).setSeed(0x5ca1e);
}

// The upper triangle holds R, of the QR factorization or of the complete orthogonal decomposition's T.
template <typename QRType>
const typename QRType::MatrixType& qr_stored_factor(const QRType& qr) {
  return qr.matrixQR();
}
template <typename MatrixType>
const MatrixType& qr_stored_factor(const CompleteOrthogonalDecomposition<MatrixType>& cod) {
  return cod.matrixT();
}
template <typename MatrixType>
const MatrixType& qr_stored_factor(const RandCompleteOrthogonalDecomposition<MatrixType>& cod) {
  return cod.matrixT();
}

// The row pivots of the first rank steps, for the decompositions that pivot rows.
template <typename QRType>
void qr_verify_same_row_pivots(const QRType&, const QRType&, Index) {}
template <typename MatrixType>
void qr_verify_same_row_pivots(const FullPivHouseholderQR<MatrixType>& qr, const FullPivHouseholderQR<MatrixType>& ref,
                               Index rank) {
  VERIFY(qr.rowsTranspositions().head(rank) == ref.rowsTranspositions().head(rank));
}

template <typename Scalar>
Scalar qr_integer_scalar(/*is_complex=*/std::false_type) {
  return Scalar(internal::random<int>(-8, 8));
}
template <typename Scalar>
Scalar qr_integer_scalar(/*is_complex=*/std::true_type) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  return Scalar(RealScalar(internal::random<int>(-8, 8)), RealScalar(internal::random<int>(-8, 8)));
}

// Entries with integer real and imaginary parts in [-8, 8], so that the product of two such matrices of inner size at
// most 20 has integer parts below 2^12 and is exact.
template <typename MatrixType>
MatrixType qr_integer_matrix(Index rows, Index cols) {
  using Scalar = typename MatrixType::Scalar;
  return MatrixType::NullaryExpr(
      rows, cols, [] { return qr_integer_scalar<Scalar>(internal::bool_constant<NumTraits<Scalar>::IsComplex>()); });
}

template <typename QRType, bool Blocked>
void qr_zero_matrix() {
  using MatrixType = typename QRType::MatrixType;
  const Index shapes[][2] = {{5, 4}, {4, 4}, {3, 7}, {40, 30}};
  for (const auto& shape : shapes) {
    const Index rows = shape[0], cols = shape[1];
    QRType qr;
    EIGEN_IF_CONSTEXPR (Blocked) qr_configure_blocking(qr);
    qr.compute(MatrixType::Zero(rows, cols));
    VERIFY_IS_EQUAL(qr.rank(), Index(0));
    VERIFY_IS_EQUAL(qr.nonzeroPivots(), Index(0));
    const MatrixType x = qr.solve(MatrixType::Random(rows, 2));
    VERIFY_IS_EQUAL(x.rows(), cols);
    VERIFY(x.isZero(0));
    VERIFY(MatrixType(qr.adjoint().solve(MatrixType::Random(cols, 2))).isZero(0));
  }
}

// Pivoting looks at the largest column norm or largest entry of the matrix, and the threshold to determine if a pivot
// is negligible may underflow if the entire matrix is subnormal.
template <typename QRType, bool Blocked>
void qr_subnormal_matrix() {
  using MatrixType = typename QRType::MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const RealScalar s = std::ldexp((std::numeric_limits<RealScalar>::denorm_min)(), 14);
  // Blocked: at least two panels, so that the blocked path runs, and cols <= rows, so that the last columns go to the
  // unblocked tail.
  const Index rows = internal::random<Index>(Blocked ? 8 : 2, 20);
  const Index cols = Blocked ? internal::random<Index>(8, rows) : internal::random<Index>(2, 20);
  // p, q are random permutations
  std::vector<Index> p(rows), q(cols);
  for (Index i = 0; i < rows; ++i) p[i] = i;
  for (Index j = 0; j < cols; ++j) q[j] = j;
  for (Index i = rows - 1; i > 0; --i) std::swap(p[i], p[internal::random<Index>(0, i)]);
  for (Index j = cols - 1; j > 0; --j) std::swap(q[j], q[internal::random<Index>(0, j)]);
  MatrixType a = MatrixType::Zero(rows, cols);
  // Every count of nonzeros, so that the first zero pivot falls in each panel and in the unblocked tail.
  for (Index nonzeros = 1; nonzeros < (std::min)(rows, cols); ++nonzeros) {
    const Index n = nonzeros - 1;
    a(p[n], q[n]) = Scalar((internal::random<bool>() ? s : -s) * (RealScalar(1) - RealScalar(n) / RealScalar(128)));
    QRType qr;
    EIGEN_IF_CONSTEXPR (Blocked) qr_configure_blocking(qr);
    qr.compute(a);
    VERIFY_IS_EQUAL(qr.rank(), nonzeros);
    VERIFY_IS_EQUAL(qr.nonzeroPivots(), nonzeros);
    // A x = A e_q(i) and A^* y = A^* e_p(i) have the exact solutions e_q(i) and e_p(i).
    const Index i = internal::random<Index>(0, nonzeros - 1);
    const VectorType b = a.col(q[i]);
    const VectorType x = qr.solve(b);
    VERIFY(x.allFinite());
    VERIFY((a * x - b).isZero(RealScalar(0)));
    const VectorType c = a.row(p[i]).adjoint();
    const VectorType y = qr.adjoint().solve(c);
    VERIFY(y.allFinite());
    VERIFY((a.adjoint() * y - c).isZero(RealScalar(0)));

    // Right-hand sides s * ones are outside the range, so that no triangular solve can skip the rows of the zero pivots
    // as zero entries of the right-hand side. The least-squares solutions are s / a(p(k), q(k)) at q(k), and
    // s / conj(a(p(k), q(k))) at p(k), for k < nonzeros; the basic solutions are 0 elsewhere.
    const VectorType x_ls = qr.solve(VectorType::Constant(rows, Scalar(s)));
    const VectorType y_ls = qr.adjoint().solve(VectorType::Constant(cols, Scalar(s)));
    VERIFY(x_ls.allFinite());
    VERIFY(y_ls.allFinite());
    VectorType x_expected = VectorType::Zero(cols), y_expected = VectorType::Zero(rows);
    for (Index k = 0; k < nonzeros; ++k) {
      x_expected(q[k]) = Scalar(s) / a(p[k], q[k]);
      y_expected(p[k]) = Scalar(s) / numext::conj(a(p[k], q[k]));
    }
    VERIFY_IS_APPROX(x_ls, x_expected);
    VERIFY_IS_APPROX(y_ls, y_expected);
  }
}

// A matrix whose cutoff for negligible pivots is below min() is scaled by a power of two before it is factored, and R
// is scaled back. For A = B C with small integer B and C, of rank at most r, and 2^-k A exact both at a normal and at a
// subnormal scale, the first rank() steps of the factorization of 2^-k A are those of A scaled: the same pivots and
// Householder reflectors, and rows of R agreeing up to roundoff and subnormal rounding. The later steps pivot on
// rounding residuals, which a scaling by a power of two can change in single precision. Scaled back, the residual
// pivots of a rank-deficient A round to 0 at the subnormal scale, and must leave nonzeroPivots(). For the QR
// factorizations, whose matrixQR() holds R and the reflectors.
template <typename QRType, bool Blocked>
void qr_underflow_scaling() {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const Index rows = internal::random<Index>(Blocked ? 8 : 2, 20);
  const Index cols = internal::random<Index>(Blocked ? 8 : 2, 20);
  const Index r = internal::random<Index>(1, (std::min)(rows, cols));
  const MatrixType a = qr_integer_matrix<MatrixType>(rows, r) * qr_integer_matrix<MatrixType>(r, cols);
  QRType qr;
  EIGEN_IF_CONSTEXPR (Blocked) qr_configure_blocking(qr);
  qr.compute(a);
  const Index rank = qr.rank();
  // R in the original column order, so that the pivots after the rank do not reorder its columns.
  const MatrixType r_a =
      MatrixType(qr.matrixQR().template triangularView<Upper>()).topRows(rank) * qr.colsPermutation().transpose();
  const MatrixType householder_a = MatrixType(qr.matrixQR().template triangularView<StrictlyLower>()).leftCols(rank);
  // Each of the first rank reflectors uses dot products of length at most rows. Allow roundoff in both factors.
  const RealScalar roundoff_bound =
      RealScalar(4) * NumTraits<RealScalar>::epsilon() * RealScalar(rows * rank) * a.colwise().norm().maxCoeff();
  const int min_exponent = std::numeric_limits<RealScalar>::min_exponent;
  // Entries 2^-k times integers below 2^12: all normal, and then as deep in the subnormal range as they stay exact.
  for (const int k : {1 - min_exponent - 4, 1 - min_exponent + std::numeric_limits<RealScalar>::digits - 14}) {
    const RealScalar scale = std::ldexp(RealScalar(1), -k);
    const MatrixType a_k = a * scale;
    QRType qr_k;
    EIGEN_IF_CONSTEXPR (Blocked) qr_configure_blocking(qr_k);
    qr_k.compute(a_k);
    VERIFY_IS_EQUAL(qr_k.rank(), rank);
    qr_verify_same_row_pivots(qr_k, qr, rank);
    VERIFY(qr_k.colsPermutation().indices().head(rank) == qr.colsPermutation().indices().head(rank));
    VERIFY(MatrixType(qr_k.matrixQR().template triangularView<StrictlyLower>()).leftCols(rank) == householder_a);
    VERIFY(qr_k.hCoeffs().head(rank) == qr.hCoeffs().head(rank));
    const MatrixType r_k =
        MatrixType(qr_k.matrixQR().template triangularView<Upper>()).topRows(rank) * qr_k.colsPermutation().transpose();
    // Undo the input scale exactly without forming a potentially overflowing reciprocal. Allow one subnormal
    // spacing per component for storing the scaled result.
    const auto normalize = [k](RealScalar value) { return std::ldexp(value, k); };
    const RealScalar error_bound = roundoff_bound + normalize((std::numeric_limits<RealScalar>::denorm_min)());
    VERIFY(((r_k.real().unaryExpr(normalize) - r_a.real()).array().abs() <= error_bound).all());
    EIGEN_IF_CONSTEXPR (NumTraits<typename MatrixType::Scalar>::IsComplex) {
      VERIFY(((r_k.imag().unaryExpr(normalize) - r_a.imag()).array().abs() <= error_bound).all());
    }
    VERIFY(qr_k.nonzeroPivots() <= qr.nonzeroPivots());
    for (Index i = 0; i < qr_k.nonzeroPivots(); ++i) VERIFY(!numext::is_exactly_zero(qr_k.matrixQR().coeff(i, i)));
    const MatrixType x = qr_k.solve(a_k.col(0));
    const MatrixType y = qr_k.adjoint().solve(MatrixType(a_k.row(0).adjoint()));
    VERIFY(x.allFinite());
    VERIFY(y.allFinite());
  }
}

// Exactly rank-one matrices `denorm_min u v^T` with small integer u and v, whose entries are exact multiples of
// denorm_min. Factored in subnormal arithmetic, the residuals after the first pivot are a few denorm_min rather than
// 0: they must not count as pivots, so the factorization runs on the matrix scaled to 1, where they are of order eps,
// and round to 0 when R is scaled back. The solution of A x = A e_j is then accurate to the spacing of the subnormal
// grid relative to the stored pivot, denorm_min / |r_00|.
template <typename QRType>
void qr_rank_one_denorm_min() {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<RealScalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const RealScalar denorm_min = (std::numeric_limits<RealScalar>::denorm_min)();
  const auto sample_nonzero_vector = [](Index size) {
    VectorType vector;
    do {
      vector = qr_integer_matrix<VectorType>(size, 1);
    } while (vector.isZero(RealScalar(0)));
    return vector;
  };
  for (int trial = 0; trial < 200; ++trial) {
    const Index rows = internal::random<Index>(6, 10), cols = 3;
    const VectorType u = sample_nonzero_vector(rows);
    const VectorType v = sample_nonzero_vector(cols);
    const MatrixType uv = u * v.transpose();
    const MatrixType a = uv * denorm_min;
    const QRType qr(a);
    VERIFY_IS_EQUAL(qr.rank(), Index(1));
    VERIFY_IS_EQUAL(qr.nonzeroPivots(), Index(1));
    Index j;
    v.cwiseAbs().maxCoeff(&j);
    const VectorType x = qr.solve(a.col(j));
    VERIFY(x.allFinite());
    // The residual of the integer problem u v^T x = u v_j.
    VERIFY((uv * x - uv.col(j)).norm() <=
           RealScalar(4 * rows) * denorm_min / numext::abs(qr_stored_factor(qr).coeff(0, 0)) * uv.col(j).norm());
  }
}

template <typename QRType>
void qr_solve_in_flush_to_zero_modes() {
  using MatrixType = typename QRType::MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const RealScalar normal_min = (std::numeric_limits<RealScalar>::min)();
  for (const Index size : {1, 2}) {
    MatrixType a = MatrixType::Zero(size, size);
    a(0, 0) = Scalar(normal_min / RealScalar(2));
    if (size == 2) a(1, 1) = Scalar(normal_min * RealScalar(8));
    const VectorType rhs = VectorType::Constant(size, Scalar(normal_min));
    forEachFlushToZeroMode([&](FlushToZeroMode mode) {
      VectorType expected(size);
      expected(0) = flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs) ? Scalar(0) : Scalar(2);
      if (size == 2) expected(1) = Scalar(RealScalar(1) / RealScalar(8));

      const QRType qr(a);
      VERIFY_IS_EQUAL(qr.nonzeroPivots(), size);
      if (!flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs)) VERIFY_IS_EQUAL(qr.rank(), size);
      VERIFY_IS_APPROX(VectorType(qr.solve(rhs)), expected);
      VERIFY_IS_APPROX(VectorType(qr.transpose().solve(rhs)), expected);
      VERIFY_IS_APPROX(VectorType(qr.adjoint().solve(rhs)), expected);
    });
  }

  // `a` has two columns: the first column has the largest value, but subnormal norm.
  // The second column has smaller values, but a normal norm.
  // Full pivoting chooses the column with the largest entry first. Its smaller norm is subnormal, so
  // flushing can make the first pivot unusable even though the second pivot contributes to rank().
  MatrixType a = MatrixType::Zero(3, 2);
  a(0, 0) = Scalar(RealScalar(0.9));
  a.col(1).tail(2).setConstant(Scalar(RealScalar(0.8)));
  a *= Scalar(normal_min);
  VectorType rhs = VectorType::Zero(a.rows());
  rhs(0) = Scalar(normal_min);
  const VectorType transposed_rhs = rhs.head(a.cols());
  forEachFlushToZeroMode([&](FlushToZeroMode mode) {
    const QRType qr(a);
    VERIFY_IS_EQUAL(qr.nonzeroPivots(), a.cols());
    const auto check_solution = [&](const auto& solution) {
      const VectorType x = solution;
      VERIFY(x.allFinite());
      // Results-only flushing can drop subnormal intermediates when applying Q to the right-hand side.
      if (mode == FlushToZeroMode::None) {
        VectorType expected = VectorType::Zero(x.size());
        expected(0) = Scalar(RealScalar(1) / RealScalar(0.9));
        VERIFY_IS_APPROX(x, expected);
      } else if (flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs)) {
        VERIFY_IS_APPROX(x, VectorType::Zero(x.size()));
      }
    };
    check_solution(qr.solve(rhs));
    check_solution(qr.transpose().solve(transposed_rhs));
    check_solution(qr.adjoint().solve(transposed_rhs));
  });
}

template <typename QRType>
void qr_rank_of_scaled_rank_deficient_matrices(bool blocked = false) {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;

  const int min_exponent = std::numeric_limits<RealScalar>::min_exponent - 1;
  const int digits = std::numeric_limits<RealScalar>::digits;
  const int denorm_exponent = min_exponent - digits + 1;
  for (int trial = 0; trial < 32; ++trial) {
    const Index rows = internal::random<Index>(8, 20);
    const Index cols = internal::random<Index>(8, 20);
    const Index rank = internal::random<Index>(1, (std::min)(rows, cols) / 2);
    const MatrixType b = qr_integer_matrix<MatrixType>(rows, rank);
    const MatrixType c = qr_integer_matrix<MatrixType>(rank, cols);
    const MatrixType a = b * c;
    QRType qr;
    if (blocked) qr_configure_blocking(qr);
    qr.compute(a);
    VERIFY_IS_EQUAL(qr.rank(), rank);

    // The first two exponents are -115 and -122 for float, and -982 and -989 for double. They position
    // the cutoff relative to the normal range by accounting for the precision in each type's epsilon.
    for (const int e :
         {min_exponent + digits - 13, min_exponent + digits - 20, min_exponent, min_exponent - 8, denorm_exponent}) {
      const MatrixType scaled = a * std::ldexp(RealScalar(1), e);
      forEachFlushToZeroMode([&](FlushToZeroMode mode) {
        // Below min_exponent, input flushing can remove entries and change the numerical rank.
        if (e < min_exponent && flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs)) return;
        qr.compute(scaled);
        VERIFY_IS_EQUAL(qr.rank(), rank);
      });
    }
  }
}

template <typename QRType>
void qr_solve_after_restoring_gradual_underflow() {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const MatrixType a = MatrixType::Constant(1, 1, (std::numeric_limits<RealScalar>::min)() / RealScalar(2));
  QRType qr;
  {
    ScopedFlushToZero flush(FlushToZeroMode::Both);
    if (!flush.isSupported()) return;
    qr.compute(a);
  }
  VERIFY_IS_EQUAL(qr.nonzeroPivots(), Index(1));
  VERIFY_IS_EQUAL(qr.rank(), Index(1));
  const MatrixType x = qr.solve(a);
  VERIFY_IS_EQUAL(x(0, 0), typename MatrixType::Scalar(1));
}

// A = denorm_min [3 2^m, 2; 4 2^m, 3] with m = digits / 2 - 2: the first column has norm 5 2^m denorm_min and
// det(A) = 2^m denorm_min^2, so that r_11 = denorm_min / 5. Scaled, r_11 is above the cutoff for negligible pivots and
// counts as a pivot, but scaled back it rounds to 0, and must leave nonzeroPivots() rather than be divided by.
template <typename QRType>
void qr_pivot_unscaled_to_zero() {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const RealScalar denorm_min = (std::numeric_limits<RealScalar>::denorm_min)();
  const RealScalar p = std::ldexp(RealScalar(1), std::numeric_limits<RealScalar>::digits / 2 - 2);
  MatrixType a(2, 2);
  a << 3 * p, 2, 4 * p, 3;
  a *= denorm_min;
  const QRType qr(a);
  VERIFY(numext::is_exactly_zero(qr_stored_factor(qr).coeff(1, 1)));
  VERIFY_IS_EQUAL(qr.nonzeroPivots(), Index(1));
  VERIFY_IS_EQUAL(qr.rank(), Index(1));
  VERIFY(MatrixType(qr.solve(a.col(0))).allFinite());
}

#endif  // EIGEN_TEST_QR_TEST_HELPERS_H
