// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Constant evaluation of the eigensolvers; see compile_time_lu_cholesky_qr.

#include <Eigen/Dense>

using namespace Eigen;

// A V = V diag(d) with unit columns in V, which V = 0 does not satisfy.
template <typename MatA, typename MatV, typename VecD>
constexpr bool is_eigendecomposition(const MatA& a, const MatV& v, const VecD& d) {
  using RealScalar = typename NumTraits<typename MatV::Scalar>::Real;
  return (a * v).isApprox(v * d.asDiagonal()) &&
         (v.colwise().norm().array() - RealScalar(1)).abs().maxCoeff() < RealScalar(1e-12);
}

// For B = I the generalized eigenvalues alpha_i / beta_i are the eigenvalues of A, which are real for a symmetric A:
// their sum is tr(A) and their product det(A).
constexpr bool has_eigenvalues_of(const GeneralizedEigenSolver<Matrix3d>& ges, const Matrix3d& a) {
  const Vector3d lambda = ges.alphas().real().cwiseQuotient(ges.betas());
  return ges.info() == Success && ges.alphas().imag().isZero(1e-12) && numext::abs(lambda.sum() - a.trace()) < 1e-12 &&
         numext::abs(lambda.prod() - a.determinant()) < 1e-10;
}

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

constexpr bool eigen_decompositions() {
  const Matrix3d a{{4, 2, 0}, {2, 5, 1}, {0, 1, 3}};
  const Matrix3d g{{1, 2, 0}, {3, -1, 4}, {0, 5, 2}};
  const SelfAdjointEigenSolver<Matrix3d> es(a);
  bool ok = is_eigendecomposition(a, es.eigenvectors(), es.eigenvalues());
  SelfAdjointEigenSolver<Matrix2d> direct;
  direct.computeDirect(Matrix2d{{2, 1}, {1, 2}});
  ok = ok && direct.eigenvalues().isApprox(Vector2d(1, 3));
  const RealSchur<Matrix3d> schur(g);
  ok = ok && (schur.matrixU() * schur.matrixT() * schur.matrixU().transpose()).isApprox(g);
  // Eigenvalues 2, -1 and 1 +- i sqrt(6): reorder() moves -1 and the 2x2 block of the pair above 2.
  const Matrix4d q{{2, 1, 3, 1}, {0, -1, 2, -2}, {0, 0, 1, -3}, {0, 0, 2, 1}};
  RealSchur<Matrix4d> ordered(q);
  ok = ok && ordered.reorder([](const std::complex<double>& lambda) { return lambda.real() < 1.5; }) == 3;
  const Matrix4d t = ordered.matrixT();
  ok = ok && (ordered.matrixU() * t * ordered.matrixU().transpose()).isApprox(q) && t(1, 0) == 0 &&
       t.row(3).head<3>().isZero() && numext::abs(t(0, 0) + 1) < 1e-12 && numext::abs(t(3, 3) - 2) < 1e-12 &&
       numext::abs(t(1, 1) + t(2, 2) - 2) < 1e-12 && t(2, 1) != 0;
  const GeneralizedEigenSolver<Matrix3d> ges(a, Matrix3d::Identity());
  ok = ok && has_eigenvalues_of(ges, a);
  // Bisection for the eigenvalues, inverse iteration for the eigenvectors.
  const TridiagonalEigenSolver<double> tes(Vector3d(2, 2, 2), Vector2d(1, 1));
  const Matrix3d tri{{2, 1, 0}, {1, 2, 1}, {0, 1, 2}};
  ok = ok && tes.info() == Success && is_eigendecomposition(tri, tes.eigenvectors(), tes.eigenvalues());
  return ok;
}

static_assert(eigen_decompositions());

// The non-const lvalue constructors decompose in place.
constexpr bool inplace_inputs() {
  const Matrix3d a{{4, 2, 0}, {2, 5, 1}, {0, 1, 3}};
  const Matrix3d g{{1, 2, 0}, {3, -1, 4}, {0, 5, 2}};
  Matrix3d work = g;
  const HessenbergDecomposition<Matrix3d> hess(work);
  bool ok = (hess.matrixQ() * hess.matrixH() * hess.matrixQ().adjoint()).isApprox(g);
  work = a;
  const Tridiagonalization<Matrix3d> tri(work);
  ok = ok && (tri.matrixQ() * tri.matrixT() * tri.matrixQ().adjoint()).isApprox(a);
  work = g;
  const RealSchur<Ref<Matrix3d>> schur(work);
  ok = ok && (schur.matrixU() * schur.matrixT() * schur.matrixU().transpose()).isApprox(g);
  work = a;
  const SelfAdjointEigenSolver<Ref<Matrix3d>> es(work);
  ok = ok && is_eigendecomposition(a, es.eigenvectors(), es.eigenvalues());
  Matrix3d b = Matrix3d::Identity();
  work = a;
  const GeneralizedEigenSolver<Matrix3d> ges(work, b);
  ok = ok && has_eigenvalues_of(ges, a);
  return ok;
}

static_assert(inplace_inputs());

// C++20 makes std::complex arithmetic constexpr, but Clang cannot constant-evaluate libstdc++'s, which is built on
// GCC's __complex__ types.
#if defined(__cpp_lib_constexpr_complex) && !(EIGEN_COMP_CLANG && defined(__GLIBCXX__))
#define EIGEN_TEST_CONSTEXPR_COMPLEX_ARITHMETIC 1
#else
#define EIGEN_TEST_CONSTEXPR_COMPLEX_ARITHMETIC 0
#endif

// A V = V D holds for the real block-diagonal D of a real nonsymmetric matrix, including 2x2 blocks for complex pairs.
constexpr bool nonsymmetric_eigen_solver() {
  const Matrix3d g{{1, 2, 0}, {3, -1, 4}, {0, 5, 2}};
  const EigenSolver<Matrix3d> es(g);
  const Matrix3d v = es.pseudoEigenvectors();
  bool ok = es.info() == Success && (g * v).isApprox(v * es.pseudoEigenvalueMatrix());
  // The eigenvalues of an upper triangular matrix are its diagonal.
  const Matrix3d t{{2, 1, 7}, {0, 5, 1}, {0, 0, 3}};
  const EigenSolver<Matrix3d> triangular(t, false);
  const Matrix3d d = triangular.pseudoEigenvalueMatrix();
  ok = ok && d.isDiagonal() && numext::abs(d.trace() - 10) < 1e-12 && numext::abs(d.diagonal().prod() - 30) < 1e-12;
  // [[1, -2], [2, 1]] has the eigenvalues 1 +- 2i.
  const Matrix2d r{{1, -2}, {2, 1}};
  const EigenSolver<Matrix2d> pair(r, false);
  const auto lambda = pair.eigenvalues();
  ok = ok && numext::abs(lambda(0).real() - 1) < 1e-12 && numext::abs(numext::abs(lambda(0).imag()) - 2) < 1e-12;
  ok = ok && lambda(0).imag() == -lambda(1).imag();
#if EIGEN_TEST_CONSTEXPR_COMPLEX_ARITHMETIC
  // The eigenvectors of a complex pair divide complex numbers.
  const EigenSolver<Matrix2d> pair_vectors(r);
  const Matrix2d rv = pair_vectors.pseudoEigenvectors();
  ok = ok && (r * rv).isApprox(rv * pair_vectors.pseudoEigenvalueMatrix());
#endif
  return ok;
}

static_assert(nonsymmetric_eigen_solver());

constexpr bool generalized_selfadjoint_eigen_solver() {
  const Matrix3d a{{4, 2, 0}, {2, 5, 1}, {0, 1, 3}};
  const Matrix3d b{{2, 1, 0}, {1, 2, 0}, {0, 0, 1}};
  const GeneralizedSelfAdjointEigenSolver<Matrix3d> ges(a, b);
  const Matrix3d v = ges.eigenvectors();
  // A v = lambda B v, with B-orthonormal eigenvectors.
  bool ok = ges.info() == Success && (a * v).isApprox(b * v * ges.eigenvalues().asDiagonal());
  ok = ok && (v.transpose() * b * v).isIdentity(1e-12);
  // A B v = lambda v.
  const GeneralizedSelfAdjointEigenSolver<Matrix3d> abx(a, b, ComputeEigenvectors | ABx_lx);
  const Matrix3d w = abx.eigenvectors();
  return ok && (a * b * w).isApprox(w * abx.eigenvalues().asDiagonal());
}

static_assert(generalized_selfadjoint_eigen_solver());

constexpr bool eigenvalue_helpers() {
  const Matrix3d a{{4, 2, 0}, {2, 5, 1}, {0, 1, 3}};
  const Matrix3d g{{1, 2, 0}, {3, -1, 4}, {0, 5, 2}};
  const Vector3d lambda = a.selfadjointView<Lower>().eigenvalues();
  bool ok = lambda(0) <= lambda(1) && lambda(1) <= lambda(2) && numext::abs(lambda.sum() - a.trace()) < 1e-12;
  ok = ok && numext::abs(lambda.prod() - 44) < 1e-11;
  // The 2-norm of a symmetric matrix is its largest absolute eigenvalue, and of any matrix its largest singular value.
  ok = ok && numext::abs(a.selfadjointView<Upper>().operatorNorm() - lambda(2)) < 1e-12;
  const double sigma = JacobiSVD<Matrix3d>(g).singularValues()(0);
  ok = ok && numext::abs(g.operatorNorm() - sigma) < 1e-12;
  const auto mu = g.eigenvalues();
  return ok && numext::abs(mu(0).real() + mu(1).real() + mu(2).real() - g.trace()) < 1e-12;
}

static_assert(eigenvalue_helpers());

#if defined(__cpp_lib_constexpr_cmath) && __cpp_lib_constexpr_cmath >= 202306L
// std::exp is constexpr from C++26 (P1383R2).
constexpr bool selfadjoint_operator_exp() {
  const Matrix2d a{{0, 0}, {0, 0}};
  const SelfAdjointEigenSolver<Matrix2d> es(a);
  return es.operatorExp().isApprox(Matrix2d::Identity());
}

static_assert(selfadjoint_operator_exp());
#endif
#endif

#if EIGEN_COMP_CXXVER >= 20
constexpr bool selfadjoint_eigensolver() {
  const Matrix2d a{{2, 1}, {1, 2}};
  const SelfAdjointEigenSolver<Matrix2d> es(a);
  return es.eigenvalues().isApprox(Vector2d(1, 3)) && is_eigendecomposition(a, es.eigenvectors(), es.eigenvalues());
}

static_assert(selfadjoint_eigensolver());

// Before C++26, constant evaluation cannot form realView() of std::complex coefficients, which the complex
// decompositions use.
#if defined(__cpp_lib_tuple_like) && __cpp_lib_tuple_like >= 202311L
constexpr bool complex_eigen_solver() {
  // The non-const lvalue selects the in-place constructor.
  using C = std::complex<double>;
  Matrix2cd c{{C(2, 0), C(1, 0)}, {C(1, 0), C(2, 0)}};
  const ComplexEigenSolver<Matrix2cd> ces(c);
  return is_eigendecomposition(c, ces.eigenvectors(), ces.eigenvalues());
}

static_assert(complex_eigen_solver());

// A = U T U^* with T upper triangular, and the generalized form A = Q S Z, B = Q T Z.
constexpr bool complex_schur_and_qz() {
  using C = std::complex<double>;
  const Matrix2cd a{{C(1, 1), C(2, 0)}, {C(0, 1), C(3, -1)}};
  const Matrix2cd b{{C(2, 0), C(0, 1)}, {C(0, -1), C(3, 0)}};
  const ComplexSchur<Matrix2cd> schur(a);
  const Matrix2cd t = schur.matrixT();
  bool ok =
      schur.info() == Success && t(1, 0) == C(0, 0) && (schur.matrixU() * t * schur.matrixU().adjoint()).isApprox(a);
  const ComplexQZ<Matrix2cd> qz(a, b);
  ok = ok && qz.info() == Success && qz.matrixS().isUpperTriangular() && qz.matrixT().isUpperTriangular();
  return ok && (qz.matrixQ() * qz.matrixS() * qz.matrixZ()).isApprox(a) &&
         (qz.matrixQ() * qz.matrixT() * qz.matrixZ()).isApprox(b);
}

static_assert(complex_schur_and_qz());
#endif
#endif

#if EIGEN_COMP_CXXVER >= 20 && defined(__cpp_lib_constexpr_dynamic_alloc)
// Constant evaluation takes the coefficient-based paths, and run time the packet kernels.
constexpr Vector4d constant_and_runtime_eigenvalues() {
  return SelfAdjointEigenSolver<Matrix4d>(shifted_hilbert<Matrix4d>(4)).eigenvalues();
}

bool constant_evaluation_matches_runtime() {
  constexpr Vector4d constant = constant_and_runtime_eigenvalues();
  const Vector4d runtime = constant_and_runtime_eigenvalues();
  return constant.isApprox(runtime, 1e-12);
}

int main() { return constant_evaluation_matches_runtime() ? 0 : 1; }
#else
int main() { return 0; }
#endif
