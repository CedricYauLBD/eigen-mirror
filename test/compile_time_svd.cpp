// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Constant evaluation of the SVDs; see compile_time_lu_cholesky_qr.

#include <Eigen/Dense>

using namespace Eigen;

// Dynamic sizes need heap allocation, which constant evaluation allows from C++20.
#if EIGEN_COMP_CXXVER >= 20 && defined(__cpp_lib_constexpr_dynamic_alloc)
// A nonsingular test matrix with a_ij = 1/(i+j+1) + 2 delta_ij.
template <typename MatrixType>
constexpr MatrixType shifted_hilbert(Index n) {
  MatrixType a(n, n);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < n; ++j) a(i, j) = 1.0 / double(i + j + 1) + (i == j ? 2 : 0);
  return a;
}

// The divide-and-conquer SVD applies plane rotations to strided columns.
constexpr bool bidiagonal_divide_and_conquer() {
  const Matrix<double, 6, 6> a = shifted_hilbert<Matrix<double, 6, 6>>(6);
  BDCSVD<Matrix<double, 6, 6>, ComputeFullU | ComputeFullV> bdc;
  bdc.setSwitchSize(3);
  bdc.compute(a);
  bool ok = (bdc.matrixU() * bdc.singularValues().asDiagonal() * bdc.matrixV().transpose()).isApprox(a);
  const JacobiSVD<Matrix<double, 6, 6>> jacobi(a);
  ok = ok && jacobi.singularValues().isApprox(bdc.singularValues());
  return ok;
}

static_assert(bidiagonal_divide_and_conquer());

constexpr bool svd_solves() {
  const Matrix3d g{{1, 2, 0}, {3, -1, 4}, {0, 5, 2}};
  const Vector3d b(1, 2, 3);
  const JacobiSVD<Matrix3d, ComputeFullU | ComputeFullV> svd(g);
  bool ok = (g * svd.solve(b)).isApprox(b) && svd.rank() == 3;
  // An overdetermined system: the least-squares solution satisfies the normal equations A^T (A x - b) = 0.
  MatrixXd tall(4, 2);
  tall << 1, 0, 1, 1, 1, 2, 1, 3;
  VectorXd y(4);
  y << 1, 2, 2, 4;
  const VectorXd x = JacobiSVD<MatrixXd, ComputeThinU | ComputeThinV>(tall).solve(y);
  ok = ok && (tall.transpose() * (tall * x - y)).isZero(1e-12);
  const VectorXd z = BDCSVD<MatrixXd, ComputeThinU | ComputeThinV>(tall).solve(y);
  return ok && z.isApprox(x) && numext::abs(x(1) - 0.9) < 1e-12;
}

static_assert(svd_solves());

// Triangular and bidiagonal input.
constexpr bool structured_inputs() {
  const Matrix3d g{{1, 2, 0}, {3, -1, 4}, {0, 5, 2}};
  const Matrix3d u = g.triangularView<Upper>();
  const JacobiSVD<Matrix3d> dense_svd(u);
  JacobiSVD<Matrix3d> svd(g.triangularView<Upper>());
  bool ok = svd.singularValues().isApprox(dense_svd.singularValues());
  svd.compute(g.triangularView<Upper>());
  ok = ok && svd.singularValues().isApprox(dense_svd.singularValues());
  const Matrix3d bidiagonal{{1, 2, 0}, {0, 3, 4}, {0, 0, 5}};
  const BDCSVD<Matrix3d> bdc(Vector3d(1, 3, 5), Vector2d(2, 4));
  return ok && bdc.singularValues().isApprox(JacobiSVD<Matrix3d>(bidiagonal).singularValues());
}

static_assert(structured_inputs());
#endif

#if EIGEN_COMP_CXXVER >= 20
// Before C++26, constant evaluation cannot form realView() of std::complex coefficients, which the complex
// decompositions use.
#if defined(__cpp_lib_tuple_like) && __cpp_lib_tuple_like >= 202311L
constexpr bool complex_jacobi_svd() {
  using C = std::complex<double>;
  const Matrix2cd c{{C(1, 1), C(2, 0)}, {C(0, 1), C(3, -1)}};
  const Vector2d s = JacobiSVD<Matrix2cd>(c).singularValues();
  // s0^2 + s1^2 = ||c||_F^2 = 17 and s0 s1 = |det c| = |(1 + i)(3 - i) - 2i| = 4.
  return numext::abs(s.squaredNorm() - 17) < 1e-12 && numext::abs(s.prod() - 4) < 1e-12;
}

static_assert(complex_jacobi_svd());
#endif
#endif

#if EIGEN_COMP_CXXVER >= 20 && defined(__cpp_lib_constexpr_dynamic_alloc)
// Constant evaluation takes the coefficient-based paths, and run time the packet kernels.
constexpr Vector4d constant_and_runtime_singular_values() {
  return JacobiSVD<Matrix4d>(shifted_hilbert<Matrix4d>(4)).singularValues();
}

bool constant_evaluation_matches_runtime() {
  constexpr Vector4d constant = constant_and_runtime_singular_values();
  const Vector4d runtime = constant_and_runtime_singular_values();
  return constant.isApprox(runtime, 1e-12);
}

int main() { return constant_evaluation_matches_runtime() ? 0 : 1; }
#else
int main() { return 0; }
#endif
