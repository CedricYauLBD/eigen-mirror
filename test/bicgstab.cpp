// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2011 Gael Guennebaud <g.gael@free.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "sparse_solver.h"
#include <Eigen/IterativeLinearSolvers>

template <typename T, typename I_>
void test_bicgstab_T() {
  BiCGSTAB<SparseMatrix<T, 0, I_>, DiagonalPreconditioner<T> > bicgstab_colmajor_diag;
  BiCGSTAB<SparseMatrix<T, 0, I_>, IdentityPreconditioner> bicgstab_colmajor_I;
  BiCGSTAB<SparseMatrix<T, 0, I_>, IncompleteLUT<T, I_> > bicgstab_colmajor_ilut;
  // BiCGSTAB<SparseMatrix<T>, SSORPreconditioner<T> >     bicgstab_colmajor_ssor;

  bicgstab_colmajor_diag.setTolerance(NumTraits<T>::epsilon() * 4);
  bicgstab_colmajor_ilut.setTolerance(NumTraits<T>::epsilon() * 4);

  CALL_SUBTEST(check_sparse_square_solving(bicgstab_colmajor_diag));
  //   CALL_SUBTEST( check_sparse_square_solving(bicgstab_colmajor_I)     );
  CALL_SUBTEST(check_sparse_square_solving(bicgstab_colmajor_ilut));
  // CALL_SUBTEST( check_sparse_square_solving(bicgstab_colmajor_ssor)     );

  CALL_SUBTEST(check_sparse_zero_tolerance(bicgstab_colmajor_diag));
  CALL_SUBTEST(check_sparse_zero_tolerance(bicgstab_colmajor_ilut));

  CALL_SUBTEST(check_sparse_default_tolerance(bicgstab_colmajor_diag));
}

// https://gitlab.com/libeigen/eigen/-/issues/2856
void test_2856() {
  Eigen::MatrixXd D = Eigen::MatrixXd::Identity(14, 14);
  D(6, 13) = 1;
  D(13, 12) = 1;
  using CSRMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;
  CSRMatrix A = D.sparseView();

  Eigen::VectorXd b = Eigen::VectorXd::Zero(14);
  b(12) = -1001;

  Eigen::BiCGSTAB<CSRMatrix> solver;
  solver.compute(A);
  Eigen::VectorXd x = solver.solve(b);
  Eigen::VectorXd expected = Eigen::VectorXd::Zero(14);
  expected(6) = -1001;
  expected(12) = -1001;
  expected(13) = 1001;
  // The regression is the breakdown handling (a spurious "not converged"), so require an
  // accurate solution, not a bit-exact one: FP contraction makes the iterate differ by a
  // few ulps on some targets (e.g. riscv64).
  VERIFY_IS_APPROX(x, expected);

  Eigen::VectorXd residual = b - A * x;
  VERIFY(residual.isZero());
}

// https://gitlab.com/libeigen/eigen/-/issues/2899
void test_2899() {
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(4, 4);
  A(0, 0) = 1;
  A(1, 0) = -1.0 / 6;
  A(1, 1) = 2.0 / 3;
  A(1, 2) = -1.0 / 6;
  A(1, 3) = -1.0 / 3;
  A(2, 1) = -1.0 / 3;
  A(2, 2) = 1;
  A(2, 3) = -2.0 / 3;
  A(3, 1) = -1.0 / 3;
  A(3, 2) = -1.0 / 3;
  A(3, 3) = 2.0 / 3;
  Eigen::VectorXd b = Eigen::VectorXd::Zero(4);
  b(0) = 0;
  b(1) = 1;
  b(2) = 1;
  b(3) = 1;
  Eigen::BiCGSTAB<Eigen::MatrixXd> solver;
  solver.compute(A);
  Eigen::VectorXd x = solver.solve(b);
  Eigen::VectorXd expected(4);
  expected << 0, 15, 18, 18;
  VERIFY_IS_APPROX(x, expected);
  Eigen::VectorXd residual = b - A * x;
  VERIFY(residual.isZero());
}

// solveWithGuessInPlace() lives on IterativeSolverBase; check it on a second solver.
void test_solve_with_guess_in_place() {
  const Index n = 40;
  MatrixXd M = MatrixXd::Random(n, n);
  SparseMatrix<double> A = (M + double(n) * MatrixXd::Identity(n, n)).sparseView();
  VectorXd b = VectorXd::Random(n), x0 = VectorXd::Random(n);
  BiCGSTAB<SparseMatrix<double> > solver(A);
  solver.setTolerance(1e-10);
  VectorXd x1 = solver.solveWithGuess(b, x0);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VectorXd x2 = x0;
  solver.solveWithGuessInPlace(b, x2);
  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(x1, x2);
  VERIFY((A * x2 - b).norm() <= 10 * solver.tolerance() * b.norm());
}

// A zero right-hand side is solved by x = 0 without iterating; iterations() used to report the cap.
void test_zero_rhs() {
  SparseMatrix<double> A(4, 4);
  for (Index i = 0; i < 4; ++i) A.insert(i, i) = 2.0;
  BiCGSTAB<SparseMatrix<double> > solver(A);
  VectorXd x = solver.solve(VectorXd::Zero(4));
  VERIFY(x.isZero());
  VERIFY_IS_EQUAL(solver.iterations(), Index(0));
  VERIFY_IS_EQUAL(solver.error(), 0.0);
}

template <typename Scalar>
SparseMatrix<Scalar> bicgstab_tridiag(Index n, Scalar lower, Scalar diag, Scalar upper) {
  std::vector<Triplet<Scalar>> triplets;
  for (Index i = 0; i < n; ++i) {
    triplets.emplace_back(i, i, diag);
    if (i + 1 < n) {
      triplets.emplace_back(i, i + 1, upper);
      triplets.emplace_back(i + 1, i, lower);
    }
  }
  SparseMatrix<Scalar> A(n, n);
  A.setFromTriplets(triplets.begin(), triplets.end());
  return A;
}

// BiCGSTAB stopped on its recurrence residual, which drifts from b - A x after large intermediate residuals. For float
// tridiag(-1, 2, -1), n = 200, b = A x_t and maxIterations() = 10 n, 1.5% of the solves reported Success at the default
// tolerance with a normwise backward error |b - A x| / (|A| |x| + |b|) up to 1.2e3 times the 8 sqrt(n) eps that
// BiCGSTAB::tolerance() accepts. b - A x now confirms convergence: Success for 999 of 1000. For a generic b,
// |A| |x| / |b| reaches cond(A) = 1.6e4, and the default tolerance accepts the backward error rather than requiring
// |b - A x| <= 8 sqrt(n) eps |b|: Success for 1000 of 1000.
template <typename = void>
void test_bicgstab_default_tolerance() {
  using SpMat = SparseMatrix<float>;
  const Index n = 200;
  const SpMat A = bicgstab_tridiag<float>(n, -1, 2, -1);
  const SparseMatrix<double> Ad = A.cast<double>();
  const float eps = NumTraits<float>::epsilon();
  // Twice the backward error accepted at the default tolerance, with |A|_2 < 4.
  const double bound = 2 * 8 * numext::sqrt(double(n)) * double(eps);

  BiCGSTAB<SpMat> solver(A);
  solver.setMaxIterations(10 * n);
  VERIFY_IS_EQUAL(solver.tolerance(), eps);
  for (bool genericRhs : {false, true}) {
    const int solves = genericRhs ? 100 : 400;
    int successes = 0;
    for (int k = 0; k < solves; ++k) {
      const VectorXf b = genericRhs ? VectorXf(VectorXf::Random(n)) : VectorXf(A * VectorXf::Random(n));
      const VectorXf x = solver.solve(b);
      if (solver.info() != Success) continue;
      ++successes;
      const VectorXd bd = b.cast<double>(), xd = x.cast<double>();
      VERIFY_LE((bd - Ad * xd).norm(), bound * (4 * xd.norm() + bd.norm()));
    }
    VERIFY_GE(successes, solves - solves / 40);
  }

  // A right-hand side that is not finite is never accepted.
  VectorXf bnan = VectorXf::Ones(n);
  bnan(0) = NumTraits<float>::quiet_NaN();
  const VectorXf xnan = solver.solve(bnan);
  VERIFY(solver.info() != Success);
}

// A tolerance set by the caller is never relaxed. For the convection-diffusion matrix tridiag(-1.5, 2, -0.5), n = 400,
// in double with a tolerance of 1e-12, 7% of the solves for random b reported Success with |b - A x| / |b| up to 17
// times the tolerance, and error() reported the recurrence residual. The rounding error of b - A x is far below the
// tolerance here.
template <typename = void>
void test_bicgstab_set_tolerance() {
  using SpMat = SparseMatrix<double>;
  const Index n = 400;
  const SpMat A = bicgstab_tridiag<double>(n, -1.5, 2, -0.5);
  const double tol = 1e-12;
  BiCGSTAB<SpMat, IdentityPreconditioner> solver(A);
  solver.setMaxIterations(10 * n);
  solver.setTolerance(tol);
  int successes = 0;
  for (int k = 0; k < 100; ++k) {
    const VectorXd b = VectorXd::Random(n);
    const VectorXd x = solver.solve(b);
    const double res = (b - A * x).norm() / b.norm();
    VERIFY_LE(numext::abs(solver.error() - res), tol / 100);
    if (solver.info() != Success) continue;
    ++successes;
    VERIFY_LE(res, 2 * tol);
  }
  VERIFY_GE(successes, 95);
}

// See check_sparse_small_rhs: the solvers returned NoConvergence or an inaccurate x for small |b|.
template <typename = void>
void test_bicgstab_small_rhs() {
  BiCGSTAB<SparseMatrix<double>, DiagonalPreconditioner<double>> solver_double;
  BiCGSTAB<SparseMatrix<float>, DiagonalPreconditioner<float>> solver_float;
  check_sparse_small_rhs(solver_double);
  check_sparse_small_rhs(solver_float);
  check_sparse_tiny_rhs(solver_float);
}

EIGEN_DECLARE_TEST(bicgstab) {
  CALL_SUBTEST_1((test_bicgstab_T<double, int>()));
  CALL_SUBTEST_2((test_bicgstab_T<std::complex<double>, int>()));
  CALL_SUBTEST_3((test_bicgstab_T<double, long int>()));
  CALL_SUBTEST_4(test_2856());
  CALL_SUBTEST_5(test_2899());
  CALL_SUBTEST_6(test_solve_with_guess_in_place());
  CALL_SUBTEST_6(test_zero_rhs());
  CALL_SUBTEST_6(test_bicgstab_default_tolerance<>());
  CALL_SUBTEST_6(test_bicgstab_set_tolerance<>());
  CALL_SUBTEST_3(test_bicgstab_small_rhs<>());
  CALL_SUBTEST_6((check_matrix_free_accessors<BiCGSTAB<MatrixFreeOperator, IdentityPreconditioner>>()));
}
