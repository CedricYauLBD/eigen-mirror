// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TEST_COUNTED_PIVOT_SOLVE_HELPERS_H
#define EIGEN_TEST_COUNTED_PIVOT_SOLVE_HELPERS_H

#include <Eigen/Core>

namespace Eigen {

// A random n x n matrix a = X Y + E, n in [4, 12], with X n x r, Y r x n, r in [1, n - 2], and
//   E = 4 n eps max|X Y| 10^-t F,  t in [0, 1],  F random,
// so that |E| is near the rank threshold n eps max|pivot| and negligible and counted pivots interleave.
template <typename MatrixType>
MatrixType random_low_rank_plus_noise() {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  const Index n = internal::random<Index>(4, 12), r = internal::random<Index>(1, n - 2);
  MatrixType a = MatrixType::Random(n, r) * MatrixType::Random(r, n);
  const RealScalar noise = RealScalar(4 * n) * NumTraits<RealScalar>::epsilon() * a.cwiseAbs().maxCoeff() *
                           numext::pow(RealScalar(10), -internal::random<RealScalar>(0, 1));
  a += Scalar(noise) * MatrixType::Random(n, n);
  return a;
}

// Checks of a full-pivoting solve that uses only the set of pivots S that rank() counts. For the upper factor U, each
// equation i in S must hold to within the backward error of substitution (Higham, Thm. 8.5), widened by slack_i for
// the rounding of the c or y that the test recomputes:
//   |(U y)_i - c_i| <= gamma (sum_j |u_ij| |y_j| + |c_i| + slack_i).
// Failure is tested as !(residual <= bound), so that a NaN fails.

template <typename Factor, typename Vector, typename RealVector>
bool counted_upper_rows_solved(const Factor& u, const Array<bool, Dynamic, 1>& counted, const Vector& y,
                               const Vector& c, const RealVector& slack, const typename RealVector::Scalar& gamma) {
  using Scalar = typename Vector::Scalar;
  using RealScalar = typename RealVector::Scalar;
  for (Index i = 0; i < u.rows(); ++i) {
    if (!counted(i)) continue;
    Scalar residual = -c(i);
    RealScalar bound = numext::abs(c(i)) + slack(i);
    for (Index j = i; j < u.cols(); ++j) {
      residual += u(i, j) * y(j);
      bound += numext::abs(u(i, j)) * numext::abs(y(j));
    }
    if (!(numext::abs(residual) <= gamma * bound)) return false;
  }
  return true;
}

// The same check for (U^* w)_j = c_j, j in S.
template <typename Factor, typename Vector, typename RealVector>
bool counted_upper_adjoint_rows_solved(const Factor& u, const Array<bool, Dynamic, 1>& counted, const Vector& w,
                                       const Vector& c, const RealVector& slack,
                                       const typename RealVector::Scalar& gamma) {
  using Scalar = typename Vector::Scalar;
  using RealScalar = typename RealVector::Scalar;
  for (Index j = 0; j < u.rows(); ++j) {
    if (!counted(j)) continue;
    Scalar residual = -c(j);
    RealScalar bound = numext::abs(c(j)) + slack(j);
    for (Index i = 0; i <= j; ++i) {
      residual += numext::conj(u(i, j)) * w(i);
      bound += numext::abs(u(i, j)) * numext::abs(w(i));
    }
    if (!(numext::abs(residual) <= gamma * bound)) return false;
  }
  return true;
}

}  // namespace Eigen

#endif  // EIGEN_TEST_COUNTED_PIVOT_SOLVE_HELPERS_H
