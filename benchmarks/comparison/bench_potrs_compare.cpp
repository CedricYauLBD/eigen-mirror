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
// Fortran LAPACK, declared here rather than pulled from a vendor header so that
// the build needs only the library. See the note in bench_gemm_compare.cpp on
// the integer width.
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

// Both arms run through this one driver so that allocation, fill, validation,
// the timed region and the counter cannot drift apart between them.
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
  ColMatrix<Scalar> a(n, n);
  {
    const ColMatrix<Scalar> noise = ColMatrix<Scalar>::Random(n, n);
    a = noise + noise.adjoint();
  }
  a.diagonal().array() += RealScalar(4 * n);
  const ColMatrix<Scalar> b = ColMatrix<Scalar>::Random(n, nrhs);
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

// Defined only with a vendor linked; REGISTER_COMPARISON_POINT then drops its
// reference-arm argument, so the name is never substituted.
#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_PotrsReference(benchmark::State& state) {
  runPotrs<Scalar, ReferencePotrsKernel<Scalar>>(state);
}
#endif

// The whole grid: run.py narrows it with --benchmark_filter, so a shape absent
// here is out of reach. n is the order of the system, nrhs the number of
// right-hand sides. The grid stops at 4097 because every entry factorizes
// first: beyond it the untimed factorization costs minutes per entry.
// clang-format off
#define POTRS_DIM_NAMES {"n", "nrhs"}

#define POTRS_POINT(...) \
  REGISTER_COMPARISON_POINT(POTRS, f32, float,              BM_PotrsEigen, BM_PotrsReference, POTRS_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(POTRS, f64, double,             BM_PotrsEigen, BM_PotrsReference, POTRS_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(POTRS, c32, eigen_bench::c32_t, BM_PotrsEigen, BM_PotrsReference, POTRS_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(POTRS, c64, eigen_bench::c64_t, BM_PotrsEigen, BM_PotrsReference, POTRS_DIM_NAMES, __VA_ARGS__)

#define POTRS_SIZES(POINT) \
  /* one right-hand side */ \
  POINT(2,1) POINT(3,1) POINT(4,1) POINT(6,1) POINT(8,1) POINT(12,1) POINT(16,1) \
  POINT(24,1) POINT(32,1) POINT(48,1) POINT(64,1) POINT(96,1) POINT(128,1) \
  POINT(192,1) POINT(256,1) POINT(384,1) POINT(512,1) POINT(768,1) POINT(1024,1) \
  POINT(1536,1) POINT(2048,1) POINT(3072,1) POINT(4096,1) \
  /* as many right-hand sides as unknowns: fixed_tiny */ \
  POINT(2,2) POINT(3,3) POINT(4,4) POINT(6,6) POINT(8,8) POINT(12,12) POINT(16,16) \
  /* small */ \
  POINT(24,24) POINT(32,32) POINT(48,48) POINT(64,64) POINT(96,96) POINT(128,128) \
  /* medium */ \
  POINT(192,192) POINT(256,256) POINT(384,384) POINT(512,512) POINT(768,768) POINT(1024,1024) \
  /* large */ \
  POINT(1536,1536) POINT(2048,2048) POINT(3072,3072) POINT(4096,4096) \
  /* aliasing */ \
  POINT(100,100) POINT(200,200) POINT(257,257) POINT(500,500) \
  POINT(1000,1000) POINT(1001,1001) POINT(4097,4097) \
  /* few right-hand sides against a large system */ \
  POINT(1024,8) POINT(1024,64) POINT(1024,256) \
  POINT(4096,8) POINT(4096,64) POINT(4096,256) POINT(4096,1024)

POTRS_SIZES(POTRS_POINT)

#undef POTRS_SIZES
#undef POTRS_POINT
#undef POTRS_DIM_NAMES
// clang-format on

EIGEN_BENCH_COMPARISON_MAIN();
