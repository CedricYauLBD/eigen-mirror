// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TEST_QR_TEST_HELPERS_H
#define EIGEN_TEST_QR_TEST_HELPERS_H

#include <Eigen/SVD>
#include "fp_control.h"

template <typename QRType>
void qr_configure_blocking(QRType&) {}
template <typename MatrixType>
void qr_configure_blocking(RandColPivHouseholderQR<MatrixType>& qr) {
  qr.setBlockSize(4).setSeed(0x5ca1e);
}

// The randomized QR takes its blocked path, with at least two panels, for 0 < b <= min(rows, cols) / 2, and its
// unblocked path otherwise, so that a block size drawn from [0, min(rows, cols)] takes each about half of the time.
template <typename QRType>
void qr_randomize_block_size(QRType&, Index, Index) {}
template <typename MatrixType>
void qr_randomize_block_size(RandColPivHouseholderQR<MatrixType>& qr, Index rows, Index cols) {
  qr.setBlockSize(internal::random<Index>(0, (std::min)(rows, cols))).setSeed(0x5ca1e);
}

// R, or the complete orthogonal decomposition's T, in the upper triangle.
template <typename QRType>
const typename QRType::MatrixType& qr_stored_factor(const QRType& qr) {
  return qr.matrixQR();
}
template <typename MatrixType>
const MatrixType& qr_stored_factor(const CompleteOrthogonalDecomposition<MatrixType>& cod) {
  return cod.matrixT();
}

// The triangular factor with the singular values of A: R, or T_11 for the complete orthogonal decompositions, whose T
// also holds the Householder vectors of Z.
template <typename QRType>
typename QRType::MatrixType qr_triangular_factor(const QRType& qr) {
  const Index size = qr.matrixQR().diagonalSize();
  return qr.matrixQR().topRows(size).template triangularView<Upper>();
}
template <typename MatrixType>
MatrixType qr_triangular_factor(const CompleteOrthogonalDecomposition<MatrixType>& cod) {
  return cod.matrixT().topLeftCorner(cod.rank(), cod.rank()).template triangularView<Upper>();
}

template <typename QRType>
struct qr_is_complete_orthogonal : std::false_type {};
template <typename MatrixType>
struct qr_is_complete_orthogonal<CompleteOrthogonalDecomposition<MatrixType>> : std::true_type {};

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

template <typename QRType>
void qr_zero_matrix() {
  using MatrixType = typename QRType::MatrixType;
  const Index shapes[][2] = {{5, 4}, {4, 4}, {3, 7}, {40, 30}};
  for (const auto& shape : shapes) {
    const Index rows = shape[0], cols = shape[1];
    QRType qr;
    qr_randomize_block_size(qr, rows, cols);
    qr.compute(MatrixType::Zero(rows, cols));
    VERIFY_IS_EQUAL(qr.rank(), Index(0));
    VERIFY_IS_EQUAL(qr.nonzeroPivots(), Index(0));
    const MatrixType x = qr.solve(MatrixType::Random(rows, 2));
    VERIFY_IS_EQUAL(x.rows(), cols);
    VERIFY(x.isZero(0));
    VERIFY(MatrixType(qr.adjoint().solve(MatrixType::Random(cols, 2))).isZero(0));
  }
}

// The absolute threshold for negligible pivots underflows where the entries are subnormal.
template <typename QRType>
void qr_subnormal_matrix() {
  using MatrixType = typename QRType::MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const RealScalar s = std::ldexp((std::numeric_limits<RealScalar>::denorm_min)(), 14);
  const Index rows = internal::random<Index>(2, 20);
  const Index cols = internal::random<Index>(2, 20);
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
    qr_randomize_block_size(qr, rows, cols);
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

// For A = B C with small integer B and C, of rank at most r, and 2^-k A exact at both a normal and a subnormal scale,
// the first rank() steps of factoring 2^-k A are those of A scaled: the same pivots and reflectors, and rows of R equal
// up to rounding. The later steps pivot on rounding residuals, which the scaling can change in single precision;
// scaled back, they round to 0 and must leave nonzeroPivots(). QR factorizations only: matrixQR() must hold R.
template <typename QRType>
void qr_underflow_scaling() {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const Index rows = internal::random<Index>(2, 20);
  const Index cols = internal::random<Index>(2, 20);
  const Index r = internal::random<Index>(1, (std::min)(rows, cols));
  const MatrixType a = qr_integer_matrix<MatrixType>(rows, r) * qr_integer_matrix<MatrixType>(r, cols);
  QRType qr;
  qr_randomize_block_size(qr, rows, cols);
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
    // A copy keeps the block size and the sketch seed.
    QRType qr_k = qr;
    qr_k.compute(a_k);
    VERIFY_IS_EQUAL(qr_k.rank(), rank);
    qr_verify_same_row_pivots(qr_k, qr, rank);
    VERIFY(qr_k.colsPermutation().indices().head(rank) == qr.colsPermutation().indices().head(rank));
    VERIFY(MatrixType(qr_k.matrixQR().template triangularView<StrictlyLower>()).leftCols(rank) == householder_a);
    VERIFY(qr_k.hCoeffs().head(rank) == qr.hCoeffs().head(rank));
    const MatrixType r_k =
        MatrixType(qr_k.matrixQR().template triangularView<Upper>()).topRows(rank) * qr_k.colsPermutation().transpose();
    // ldexp is exact, where the reciprocal of 2^-k can overflow. Storing the scaled result rounds each component by
    // up to one subnormal spacing.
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

// A = denorm_min u v^T with small integer u and v, exactly rank one. In subnormal arithmetic, the residuals after the
// first pivot are a few denorm_min rather than 0, and must not count as pivots. The solution of A x = A e_j is
// accurate to denorm_min / |r_00|, the subnormal spacing relative to the stored pivot.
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

  // The first column has the largest entry but a subnormal norm; the second has smaller entries but a normal norm.
  // Full pivoting picks the first, so flushing can make the first pivot unusable while the second counts in rank().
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
void qr_rank_of_scaled_rank_deficient_matrices() {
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
    qr_randomize_block_size(qr, rows, cols);
    qr.compute(a);
    VERIFY_IS_EQUAL(qr.rank(), rank);

    // The first two exponents are -115 and -122 for float, and -982 and -989 for double, which put the absolute
    // threshold, about eps 2^e, in the subnormal range.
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

// A = U diag(s) V^* of rank r, with orthonormal U and V and s_i = 2^-i, so that ||A||_2 = 1, factored at the scale
// 2^e. The singular values of R, where A P = Q R, are those of A up to the backward error of the factorization, of
// order min(rows, cols) eps ||A||_2 (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Thm. 19.4). At
// a subnormal scale A itself is rounded to multiples of denorm_min, which by Weyl's inequality moves each singular
// value by at most ||E||_2 <= sqrt(rows cols) denorm_min / 2. Both bounds are relative to 2^e, and R is compared after
// scaling back by 2^-e.
template <typename QRType>
void qr_known_singular_values() {
  using MatrixType = typename QRType::MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using RealVectorType = Matrix<RealScalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;

  const int min_exponent = std::numeric_limits<RealScalar>::min_exponent - 1;
  const int digits = std::numeric_limits<RealScalar>::digits;
  const RealScalar eps = NumTraits<RealScalar>::epsilon();
  const RealScalar denorm_min = (std::numeric_limits<RealScalar>::denorm_min)();
  // Two factors, each finite where 2^k is not; only the second rounds.
  const auto scale_by_power_of_two = [](const MatrixType& m, int k) -> MatrixType {
    return m * std::ldexp(RealScalar(1), k / 2) * std::ldexp(RealScalar(1), k - k / 2);
  };
  for (int trial = 0; trial < 8; ++trial) {
    const Index rows = internal::random<Index>(8, 20);
    const Index cols = internal::random<Index>(8, 20);
    const Index size = (std::min)(rows, cols);
    const Index rank = internal::random<Index>(1, size / 2);
    const MatrixType u =
        HouseholderQR<MatrixType>(MatrixType::Random(rows, rank)).householderQ() * MatrixType::Identity(rows, rank);
    const MatrixType v =
        HouseholderQR<MatrixType>(MatrixType::Random(cols, rank)).householderQ() * MatrixType::Identity(cols, rank);
    RealVectorType s(rank);
    for (Index i = 0; i < rank; ++i) s(i) = std::ldexp(RealScalar(1), -int(i));
    const MatrixType a = u * s.template cast<Scalar>().asDiagonal() * v.adjoint();

    // Unscaled; on either side of the scaling trigger eps ||a_j|| / sqrt(rows) < min(); entries at most min(); and
    // entries with about half of their bits.
    for (const int e :
         {0, min_exponent + digits + 6, min_exponent + digits - 6, min_exponent, min_exponent - digits / 2}) {
      const MatrixType scaled = scale_by_power_of_two(a, e);
      const bool scaling_is_exact = scale_by_power_of_two(scaled, -e) == a;
      const RealScalar tolerance =
          RealScalar(4 * size) * eps + numext::sqrt(RealScalar(rows * cols)) * std::ldexp(denorm_min, -e);
      forEachFlushToZeroMode([&](FlushToZeroMode mode) {
        // Input flushing replaces the subnormal entries of 2^e A by zero.
        if (e <= min_exponent && flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs)) return;
        QRType qr;
        qr_randomize_block_size(qr, rows, cols);
        qr.compute(scaled);
        if (scaling_is_exact) VERIFY_IS_EQUAL(qr.rank(), rank);

        const MatrixType r = scale_by_power_of_two(qr_triangular_factor(qr), -e);
        VERIFY(r.allFinite());
        const RealVectorType sigma = JacobiSVD<MatrixType>(r).singularValues();
        for (Index i = 0; i < sigma.size(); ++i) {
          const RealScalar expected = i < rank ? s(i) : RealScalar(0);
          VERIFY(numext::abs(sigma(i) - expected) <= tolerance);
        }
      });
    }
  }
}

// A = U diag(s) V^* of size n, with unitary U and V and s_i = 2^-k_i, k_i in [0, 3], so that ||A||_2 <= 1,
// ||A^-1||_2 <= 8 and log|det A| = -log(2) sum k_i, factored at the scale 2^e, where log|det(2^e A)| = log|det A| +
// n e log(2). A perturbation E of A moves
// log|det A| by at most n ||A^-1||_2 ||E||_2 to first order, where E is the backward error of the factorization, of
// order n eps ||A||_2 (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Thm. 19.4), and the rounding
// of 2^e A, at most n denorm_min / 2 relative to 2^e, or n min() where subnormal inputs flush; the sum of n logarithms
// adds n eps |log|det||.
template <typename QRType>
void qr_log_abs_determinant_of_scaled_matrices() {
  using MatrixType = typename QRType::MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using RealVectorType = Matrix<RealScalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;

  const int min_exponent = std::numeric_limits<RealScalar>::min_exponent - 1;
  const int digits = std::numeric_limits<RealScalar>::digits;
  const RealScalar eps = NumTraits<RealScalar>::epsilon();
  const RealScalar log2 = numext::log(RealScalar(2));
  // Two factors, each finite where 2^k is not; only the second rounds.
  const auto scale_by_power_of_two = [](const MatrixType& m, int k) -> MatrixType {
    return m * std::ldexp(RealScalar(1), k / 2) * std::ldexp(RealScalar(1), k - k / 2);
  };
  for (int trial = 0; trial < 8; ++trial) {
    const Index n = internal::random<Index>(8, 20);
    const MatrixType u = HouseholderQR<MatrixType>(MatrixType::Random(n, n)).householderQ();
    const MatrixType v = HouseholderQR<MatrixType>(MatrixType::Random(n, n)).householderQ();
    RealVectorType s(n);
    int exponent_sum = 0;
    for (Index i = 0; i < n; ++i) {
      const int k = internal::random<int>(0, 3);
      s(i) = std::ldexp(RealScalar(1), -k);
      exponent_sum += k;
    }
    const MatrixType a = u * s.template cast<Scalar>().asDiagonal() * v.adjoint();

    for (const int e :
         {0, min_exponent + digits + 6, min_exponent + digits - 6, min_exponent, min_exponent - digits / 2}) {
      const MatrixType scaled = scale_by_power_of_two(a, e);
      const RealScalar expected = RealScalar(int(n) * e - exponent_sum) * log2;
      forEachFlushToZeroMode([&](FlushToZeroMode mode) {
        const bool flush_inputs = flushToZeroModeIncludes(mode, FlushToZeroMode::Inputs);
        // Input flushing replaces the subnormal entries of 2^e A by zero.
        if (e <= min_exponent && flush_inputs) return;
        QRType qr;
        qr_randomize_block_size(qr, n, n);
        qr.compute(scaled);
        const RealScalar rounding_unit =
            flush_inputs ? (std::numeric_limits<RealScalar>::min)() : (std::numeric_limits<RealScalar>::denorm_min)();
        const RealScalar tolerance =
            RealScalar(8 * n) * (RealScalar(4 * n) * eps + RealScalar(n) * std::ldexp(rounding_unit, -e)) +
            RealScalar(n) * eps * numext::abs(expected);
        VERIFY(numext::abs(qr.logAbsDeterminant() - expected) <= tolerance);
      });
    }
  }
}

// Solves with A and b at the scale 2^e, under gradual underflow; flushing subnormal intermediates has no error bound.
// A = U diag(s) V^* with s_i = 2^-k_i, k_i in [0, 3], so that ||A||_2 <= 1 and kappa(A) <= 8, and the rank-deficient
// D = U_r diag(s) V_r^*, with s_i = 2^-(i mod 4), of rank r, so that ||D^+||_2 <= 8. The solution of a square system
// moves by kappa times its backward error relative to x (Higham, Accuracy and Stability of Numerical Algorithms,
// 2nd ed., Thm. 7.2), here 4n eps for the factorization (Thm. 19.4) and n denorm_min / 2 relative to 2^e for the
// rounding of A and b. For D, the residual is checked, and, for the complete orthogonal decompositions, the
// minimum-norm solution, which is y0 for b = D y0 with y0 in the row space of D, where rounding preserves the rank.
template <typename QRType>
void qr_solve_of_scaled_matrices() {
  using MatrixType = typename QRType::MatrixType;
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  using RealVectorType = Matrix<RealScalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;

  const int min_exponent = std::numeric_limits<RealScalar>::min_exponent - 1;
  const int max_exponent = std::numeric_limits<RealScalar>::max_exponent - 1;
  const int digits = std::numeric_limits<RealScalar>::digits;
  const RealScalar eps = NumTraits<RealScalar>::epsilon();
  const RealScalar denorm_min = (std::numeric_limits<RealScalar>::denorm_min)();
  // Two factors, each finite where 2^k is not; only the second rounds.
  const auto scale_by_power_of_two = [](const MatrixType& m, int k) -> MatrixType {
    return m * std::ldexp(RealScalar(1), k / 2) * std::ldexp(RealScalar(1), k - k / 2);
  };
  const auto random_unitary = [](Index n) -> MatrixType {
    return HouseholderQR<MatrixType>(MatrixType::Random(n, n)).householderQ();
  };
  const auto configured = [](const MatrixType& m) {
    QRType qr;
    qr_randomize_block_size(qr, m.rows(), m.cols());
    qr.compute(m);
    return qr;
  };
  for (int trial = 0; trial < 8; ++trial) {
    const Index n = internal::random<Index>(8, 20);
    RealVectorType s(n);
    for (Index i = 0; i < n; ++i) s(i) = std::ldexp(RealScalar(1), -internal::random<int>(0, 3));
    const MatrixType a = random_unitary(n) * s.template cast<Scalar>().asDiagonal() * random_unitary(n).adjoint();
    const VectorType x0 = VectorType::Random(n);

    const Index rows = internal::random<Index>(8, 20);
    const Index cols = internal::random<Index>(8, 20);
    const Index rank = internal::random<Index>(1, (std::min)(rows, cols) / 2);
    RealVectorType sd(rank);
    for (Index i = 0; i < rank; ++i) sd(i) = std::ldexp(RealScalar(1), -int(i % 4));
    const MatrixType vd = random_unitary(cols).leftCols(rank);
    const MatrixType d = random_unitary(rows).leftCols(rank) * sd.template cast<Scalar>().asDiagonal() * vd.adjoint();
    // Of unit norm, so that ||b|| >= ||y0|| / 8 and the rounding of b is small relative to it.
    const VectorType y0 = (vd * VectorType::Random(rank)).normalized();

    for (const int e :
         {0, min_exponent + digits + 6, min_exponent + digits - 6, min_exponent, min_exponent - digits / 2}) {
      const RealScalar rounding = std::ldexp(denorm_min, -e);
      const RealScalar bound = RealScalar(8) * (RealScalar(4 * n) * eps + RealScalar(n) * rounding);
      const MatrixType scaled = scale_by_power_of_two(a, e);
      const QRType qr = configured(scaled);
      VERIFY((VectorType(qr.solve(VectorType(scaled * x0))) - x0).norm() <= bound * x0.norm());
      VERIFY((VectorType(qr.transpose().solve(VectorType(scaled.transpose() * x0))) - x0).norm() <= bound * x0.norm());
      // b of order one, whose solution 2^-e x0 is representable.
      if (-e < max_exponent - 4) {
        const VectorType x = scale_by_power_of_two(VectorType(qr.solve(VectorType(a * x0))), e);
        VERIFY((x - x0).norm() <= bound * x0.norm());
      }

      const RealScalar bound_d = RealScalar(8) * (RealScalar(4 * (std::min)(rows, cols)) * eps +
                                                  RealScalar((std::max)(rows, cols)) * rounding);
      const MatrixType scaled_d = scale_by_power_of_two(d, e);
      const VectorType b = scaled_d * y0;
      const VectorType x = configured(scaled_d).solve(b);
      VERIFY(x.allFinite());
      const VectorType b_unscaled = scale_by_power_of_two(b, -e);
      VERIFY((d * x - b_unscaled).norm() <= bound_d * (d.norm() * x.norm() + b_unscaled.norm()));
      // Below min_exponent, rounding D raises its numerical rank, and the minimum-norm solution moves.
      if (qr_is_complete_orthogonal<QRType>::value && e >= min_exponent) VERIFY((x - y0).norm() <= bound_d * y0.norm());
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

// The last pivot has magnitude min()/sqrt(2). Keep the cutoff below it: min()/sqrt(3) for column pivoting
// and 3 min()/8 for full pivoting, which uses 3 eps times the largest entry.
template <typename QRType>
void qr_subnormal_pivot_after_restoring_gradual_underflow() {
  using MatrixType = typename QRType::MatrixType;
  using RealScalar = typename MatrixType::RealScalar;
  using VectorType = Matrix<RealScalar, Dynamic, 1>;
  ScopedFlushToZero gradual_underflow(FlushToZeroMode::None);
  if (!gradual_underflow.isSupported() || packet_path_flushes_subnormals<RealScalar>()) return;
  const RealScalar m = (std::numeric_limits<RealScalar>::min)();
  MatrixType a(3, 3);
  const RealScalar first = m / NumTraits<RealScalar>::epsilon();
  a << (std::is_same<QRType, FullPivHouseholderQR<MatrixType>>::value ? first / 8 : first), 0, 0, 0, 4 * m, 4 * m, 0,
      4 * m, 3 * m;
  QRType qr;
  {
    ScopedFlushToZero flush(FlushToZeroMode::Results);
    if (!flush.isSupported()) return;
    qr.compute(a);
  }
  qr.setThreshold(RealScalar(0));
  VERIFY_IS_EQUAL(qr.nonzeroPivots(), Index(3));
  VERIFY_IS_EQUAL(qr.rank(), Index(3));
  VERIFY_IS_APPROX(VectorType(qr.solve(a.col(2))), VectorType::Unit(3, 2));
}

// A = denorm_min [3 2^m, 2; 4 2^m, 3] with m = digits / 2 - 2: the first column has norm 5 2^m denorm_min and
// det(A) = 2^m denorm_min^2, so that r_11 = denorm_min / 5. Scaled, r_11 is above the absolute threshold for negligible
// pivots and counts as a pivot, but scaled back it rounds to 0, and must leave nonzeroPivots() before any division.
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

// The complete orthogonal decompositions forward rank() and logAbsDeterminant() to their QR, and their matrixQR() is
// not R. Complex scalars change only the component magnitudes in the scaling and the conjugation in the solves.
template <typename QRType>
void qr_subnormal_real_tests(/*is_complex=*/std::false_type) {
  qr_zero_matrix<QRType>();
  qr_subnormal_matrix<QRType>();
  qr_rank_one_denorm_min<QRType>();
  qr_pivot_unscaled_to_zero<QRType>();
  qr_known_singular_values<QRType>();
}
template <typename QRType>
void qr_subnormal_real_tests(/*is_complex=*/std::true_type) {}

template <typename QRType>
void qr_subnormal_qr_tests(/*is_cod=*/std::false_type, /*is_complex=*/std::false_type) {
  qr_underflow_scaling<QRType>();
  qr_rank_of_scaled_rank_deficient_matrices<QRType>();
  qr_log_abs_determinant_of_scaled_matrices<QRType>();
  qr_solve_in_flush_to_zero_modes<QRType>();
  qr_solve_after_restoring_gradual_underflow<QRType>();
  qr_subnormal_pivot_after_restoring_gradual_underflow<QRType>();
}
template <typename QRType>
void qr_subnormal_qr_tests(/*is_cod=*/std::false_type, /*is_complex=*/std::true_type) {
  qr_underflow_scaling<QRType>();
  qr_solve_in_flush_to_zero_modes<QRType>();
}
template <typename QRType, typename IsComplex>
void qr_subnormal_qr_tests(/*is_cod=*/std::true_type, IsComplex) {}

template <typename QRType>
void qr_subnormal_tests() {
  using IsComplex = internal::bool_constant<NumTraits<typename QRType::MatrixType::Scalar>::IsComplex>;
  qr_subnormal_real_tests<QRType>(IsComplex());
  qr_subnormal_qr_tests<QRType>(qr_is_complete_orthogonal<QRType>(), IsComplex());
  qr_solve_of_scaled_matrices<QRType>();
}

#endif  // EIGEN_TEST_QR_TEST_HELPERS_H
