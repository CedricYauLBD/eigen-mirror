// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// POTRS: the solve of A*X = B from a Cholesky factorization. x = llt.solve(b)
// against ?potrs; each arm factorizes with its own library, once per entry and
// outside the timed region.
// EIGEN_BENCH_REFERENCE_FAMILY: lapack
//
// ?potrs overwrites B, so the reference arm copies B to the destination first;
// LLT::_solve_impl makes the same copy.

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <array>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
void spotrf_(const char* uplo, const eigen_bench::BlasInt* n, float* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(spotrf);
void dpotrf_(const char* uplo, const eigen_bench::BlasInt* n, double* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(dpotrf);
void cpotrf_(const char* uplo, const eigen_bench::BlasInt* n, std::complex<float>* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(cpotrf);
void zpotrf_(const char* uplo, const eigen_bench::BlasInt* n, std::complex<double>* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(zpotrf);
void spotrs_(const char* uplo, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* nrhs, const float* a,
             const eigen_bench::BlasInt* lda, float* b, const eigen_bench::BlasInt* ldb, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(spotrs);
void dpotrs_(const char* uplo, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* nrhs, const double* a,
             const eigen_bench::BlasInt* lda, double* b, const eigen_bench::BlasInt* ldb, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(dpotrs);
void cpotrs_(const char* uplo, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* nrhs,
             const std::complex<float>* a, const eigen_bench::BlasInt* lda, std::complex<float>* b,
             const eigen_bench::BlasInt* ldb, eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(cpotrs);
void zpotrs_(const char* uplo, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* nrhs,
             const std::complex<double>* a, const eigen_bench::BlasInt* lda, std::complex<double>* b,
             const eigen_bench::BlasInt* ldb, eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(zpotrs);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

template <typename Scalar>
class EigenPotrsKernel {
 public:
  explicit EigenPotrsKernel(const ColMatrix<Scalar>& a) : factorization_(a) {}

  void operator()(const ColMatrix<Scalar>& b, ColMatrix<Scalar>& out) const { out = factorization_.solve(b); }

 private:
  Eigen::LLT<ColMatrix<Scalar>> factorization_;
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referencePotrf(BlasInt n, float* a, BlasInt* info) {
  const char lower = 'L';
  spotrf_(&lower, &n, a, &n, info);
}
static void referencePotrf(BlasInt n, double* a, BlasInt* info) {
  const char lower = 'L';
  dpotrf_(&lower, &n, a, &n, info);
}
static void referencePotrf(BlasInt n, std::complex<float>* a, BlasInt* info) {
  const char lower = 'L';
  cpotrf_(&lower, &n, a, &n, info);
}
static void referencePotrf(BlasInt n, std::complex<double>* a, BlasInt* info) {
  const char lower = 'L';
  zpotrf_(&lower, &n, a, &n, info);
}
static void referencePotrs(BlasInt n, BlasInt nrhs, const float* a, float* b, BlasInt* info) {
  const char lower = 'L';
  spotrs_(&lower, &n, &nrhs, a, &n, b, &n, info);
}
static void referencePotrs(BlasInt n, BlasInt nrhs, const double* a, double* b, BlasInt* info) {
  const char lower = 'L';
  dpotrs_(&lower, &n, &nrhs, a, &n, b, &n, info);
}
static void referencePotrs(BlasInt n, BlasInt nrhs, const std::complex<float>* a, std::complex<float>* b,
                           BlasInt* info) {
  const char lower = 'L';
  cpotrs_(&lower, &n, &nrhs, a, &n, b, &n, info);
}
static void referencePotrs(BlasInt n, BlasInt nrhs, const std::complex<double>* a, std::complex<double>* b,
                           BlasInt* info) {
  const char lower = 'L';
  zpotrs_(&lower, &n, &nrhs, a, &n, b, &n, info);
}

template <typename Scalar>
class ReferencePotrsKernel {
 public:
  explicit ReferencePotrsKernel(const ColMatrix<Scalar>& a) : llt_(a) {
    BlasInt info = 0;
    referencePotrf(static_cast<BlasInt>(llt_.rows()), llt_.data(), &info);
  }

  void operator()(const ColMatrix<Scalar>& b, ColMatrix<Scalar>& out) const {
    out = b;
    BlasInt info = 0;
    referencePotrs(static_cast<BlasInt>(llt_.rows()), static_cast<BlasInt>(b.cols()), llt_.data(), out.data(), &info);
    benchmark::DoNotOptimize(info);
  }

 private:
  ColMatrix<Scalar> llt_;
};
#endif

template <typename Scalar, typename Kernel>
static void runPotrs(benchmark::State& state) {
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;

  const Index n = static_cast<Index>(state.range(0));
  const Index nrhs = static_cast<Index>(state.range(1));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n, nrhs)) return;

  // a and its factorization (n-by-n each), b and out (n-by-nrhs each).
  const double operand_bytes =
      2.0 * static_cast<double>(sizeof(Scalar)) *
      (static_cast<double>(n) * static_cast<double>(n) + static_cast<double>(n) * static_cast<double>(nrhs));
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // POTRF's operand: Hermitian and strictly diagonally dominant, so positive
  // definite with a condition number that does not grow with n, and O(n^2) to
  // build.
  eigen_bench::OperandStream operands({n, nrhs});
  ColMatrix<Scalar> a(n, n);
  {
    const ColMatrix<Scalar> noise = operands.matrix<Scalar>(n, n);
    a = noise + noise.adjoint();
  }
  a.diagonal().array() += RealScalar(4 * n);
  const ColMatrix<Scalar> b = operands.matrix<Scalar>(n, nrhs);
  ColMatrix<Scalar> out(n, nrhs);
  const Kernel kernel(a);

  static eigen_bench::ValidatedShapes<std::array<Index, 2>> validated;
  const std::array<Index, 2> shape = {n, nrhs};
  if (!validated.contains(shape)) {
    // A*(X*y) against B*y for a random y: O(n*nrhs + n^2) instead of the
    // O(n^2*nrhs) product A*X, and it checks the whole of X. A factorization
    // that failed leaves a wrong or non-finite X and fails here too.
    kernel(b, out);
    const ColVector<Scalar> y = ColVector<Scalar>::Random(nrhs);
    const ColVector<Scalar> expected = b * y;
    const ColVector<Scalar> actual = a * (out * y).eval();

    if (!eigen_bench::agreesWithEigen(expected, actual, n)) {
      state.SkipWithError("potrs result disagrees with Eigen at n:" + std::to_string(n) +
                          " nrhs:" + std::to_string(nrhs));
      return;
    }
    validated.insert(shape);
  }

  for (auto _ : state) {
    kernel(b, out);
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::potrsFlops<Scalar>(n, nrhs));
}

template <typename Scalar>
static void BM_PotrsEigen(benchmark::State& state) {
  runPotrs<Scalar, EigenPotrsKernel<Scalar>>(state);
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_PotrsReference(benchmark::State& state) {
  runPotrs<Scalar, ReferencePotrsKernel<Scalar>>(state);
}
#endif

// n is the order of the system, nrhs the number of right-hand sides. The grid
// stops at 4097 because every entry factorizes first: beyond it the untimed
// factorization costs minutes per entry.
static const std::vector<std::string> kPotrsDimNames = {"n", "nrhs"};
// clang-format off
#define POTRS_POINT(...)                                                               \
  REGISTER_COMPARISON_SCALARS(POTRS, BM_PotrsEigen, BM_PotrsReference, kPotrsDimNames, \
                              eigen_bench::potrsFlops, __VA_ARGS__)
#define POTRS_SINGLE(n) POTRS_POINT(n, 1)
#define POTRS_SQUARE(n) POTRS_POINT(n, n)
/* one right-hand side */
EIGEN_BENCH_SIZES_TO_4096(POTRS_SINGLE)
/* as many right-hand sides as unknowns */
EIGEN_BENCH_SIZES_TO_4096(POTRS_SQUARE) EIGEN_BENCH_SIZES_ALIASING(POTRS_SQUARE) POTRS_SQUARE(4097)
/* few right-hand sides against a large system */
POTRS_POINT(1024,8) POTRS_POINT(1024,64) POTRS_POINT(1024,256)
POTRS_POINT(4096,8) POTRS_POINT(4096,64) POTRS_POINT(4096,256) POTRS_POINT(4096,1024)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
