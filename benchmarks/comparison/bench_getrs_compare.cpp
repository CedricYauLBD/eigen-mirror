// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// GETRS: the solve of A*X = B from an LU factorization with partial pivoting.
// x = lu.solve(b) against ?getrs; each arm factorizes with its own library,
// once per entry and outside the timed region.
// EIGEN_BENCH_REFERENCE_FAMILY: lapack
//
// ?getrs overwrites B, so the reference arm copies B to the destination first.
// PartialPivLU::_solve_impl forms P*B in a temporary and copies that: one
// allocation and one pass over B more, charged because the expression costs it.

#include <Eigen/Core>
#include <Eigen/LU>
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
void sgetrf_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, float* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* ipiv, eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(sgetrf);
void dgetrf_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, double* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* ipiv, eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(dgetrf);
void cgetrf_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, std::complex<float>* a,
             const eigen_bench::BlasInt* lda, eigen_bench::BlasInt* ipiv, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(cgetrf);
void zgetrf_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, std::complex<double>* a,
             const eigen_bench::BlasInt* lda, eigen_bench::BlasInt* ipiv, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(zgetrf);
void sgetrs_(const char* trans, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* nrhs, const float* a,
             const eigen_bench::BlasInt* lda, const eigen_bench::BlasInt* ipiv, float* b,
             const eigen_bench::BlasInt* ldb, eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(sgetrs);
void dgetrs_(const char* trans, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* nrhs, const double* a,
             const eigen_bench::BlasInt* lda, const eigen_bench::BlasInt* ipiv, double* b,
             const eigen_bench::BlasInt* ldb, eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(dgetrs);
void cgetrs_(const char* trans, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* nrhs,
             const std::complex<float>* a, const eigen_bench::BlasInt* lda, const eigen_bench::BlasInt* ipiv,
             std::complex<float>* b, const eigen_bench::BlasInt* ldb, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(cgetrs);
void zgetrs_(const char* trans, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* nrhs,
             const std::complex<double>* a, const eigen_bench::BlasInt* lda, const eigen_bench::BlasInt* ipiv,
             std::complex<double>* b, const eigen_bench::BlasInt* ldb, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(zgetrs);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

template <typename Scalar>
class EigenGetrsKernel {
 public:
  explicit EigenGetrsKernel(const ColMatrix<Scalar>& a) : factorization_(a) {}

  void operator()(const ColMatrix<Scalar>& b, ColMatrix<Scalar>& out) const { out = factorization_.solve(b); }

 private:
  Eigen::PartialPivLU<ColMatrix<Scalar>> factorization_;
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceGetrf(BlasInt n, float* a, BlasInt* ipiv, BlasInt* info) { sgetrf_(&n, &n, a, &n, ipiv, info); }
static void referenceGetrf(BlasInt n, double* a, BlasInt* ipiv, BlasInt* info) { dgetrf_(&n, &n, a, &n, ipiv, info); }
static void referenceGetrf(BlasInt n, std::complex<float>* a, BlasInt* ipiv, BlasInt* info) {
  cgetrf_(&n, &n, a, &n, ipiv, info);
}
static void referenceGetrf(BlasInt n, std::complex<double>* a, BlasInt* ipiv, BlasInt* info) {
  zgetrf_(&n, &n, a, &n, ipiv, info);
}
static void referenceGetrs(BlasInt n, BlasInt nrhs, const float* a, const BlasInt* ipiv, float* b, BlasInt* info) {
  const char no_trans = 'N';
  sgetrs_(&no_trans, &n, &nrhs, a, &n, ipiv, b, &n, info);
}
static void referenceGetrs(BlasInt n, BlasInt nrhs, const double* a, const BlasInt* ipiv, double* b, BlasInt* info) {
  const char no_trans = 'N';
  dgetrs_(&no_trans, &n, &nrhs, a, &n, ipiv, b, &n, info);
}
static void referenceGetrs(BlasInt n, BlasInt nrhs, const std::complex<float>* a, const BlasInt* ipiv,
                           std::complex<float>* b, BlasInt* info) {
  const char no_trans = 'N';
  cgetrs_(&no_trans, &n, &nrhs, a, &n, ipiv, b, &n, info);
}
static void referenceGetrs(BlasInt n, BlasInt nrhs, const std::complex<double>* a, const BlasInt* ipiv,
                           std::complex<double>* b, BlasInt* info) {
  const char no_trans = 'N';
  zgetrs_(&no_trans, &n, &nrhs, a, &n, ipiv, b, &n, info);
}

template <typename Scalar>
class ReferenceGetrsKernel {
 public:
  explicit ReferenceGetrsKernel(const ColMatrix<Scalar>& a) : lu_(a), ipiv_(a.rows()) {
    BlasInt info = 0;
    referenceGetrf(static_cast<BlasInt>(lu_.rows()), lu_.data(), ipiv_.data(), &info);
  }

  void operator()(const ColMatrix<Scalar>& b, ColMatrix<Scalar>& out) const {
    out = b;
    BlasInt info = 0;
    referenceGetrs(static_cast<BlasInt>(lu_.rows()), static_cast<BlasInt>(b.cols()), lu_.data(), ipiv_.data(),
                   out.data(), &info);
    benchmark::DoNotOptimize(info);
  }

 private:
  ColMatrix<Scalar> lu_;
  Eigen::Matrix<BlasInt, Eigen::Dynamic, 1> ipiv_;
};
#endif

// Both arms run through this one driver so that allocation, fill, validation,
// the timed region and the counter cannot drift apart between them.
template <typename Scalar, typename Kernel>
static void runGetrs(benchmark::State& state) {
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;

  const Index n = static_cast<Index>(state.range(0));
  const Index nrhs = static_cast<Index>(state.range(1));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n, nrhs)) return;

  // a and its factorization (n-by-n each); b, out and the temporary of
  // PartialPivLU's solve (n-by-nrhs each).
  const double operand_bytes = static_cast<double>(sizeof(Scalar)) * static_cast<double>(n) *
                               (2.0 * static_cast<double>(n) + 3.0 * static_cast<double>(nrhs));
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // |a_ij| <= sqrt(2), so a diagonal shifted by 2n dominates every row and
  // column: the condition number does not grow with n. Reversing the rows keeps
  // it and forces row interchanges, so the solve applies a real permutation.
  ColMatrix<Scalar> a = ColMatrix<Scalar>::Random(n, n);
  a.diagonal().array() += RealScalar(2 * n);
  a.colwise().reverseInPlace();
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
      state.SkipWithError("getrs result disagrees with Eigen at n:" + std::to_string(n) +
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

  eigen_bench::setFlopRate(state, eigen_bench::getrsFlops<Scalar>(n, nrhs));
}

template <typename Scalar>
static void BM_GetrsEigen(benchmark::State& state) {
  runGetrs<Scalar, EigenGetrsKernel<Scalar>>(state);
}

// Defined only with a vendor linked; REGISTER_COMPARISON_POINT then drops its
// reference-arm argument, so the name is never substituted.
#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_GetrsReference(benchmark::State& state) {
  runGetrs<Scalar, ReferenceGetrsKernel<Scalar>>(state);
}
#endif

// The whole grid: run.py narrows it with --benchmark_filter, so a shape absent
// here is out of reach. n is the order of the system, nrhs the number of
// right-hand sides. The grid stops at 4097 because every entry factorizes
// first: beyond it the untimed factorization costs minutes per entry.
// clang-format off
#define GETRS_DIM_NAMES {"n", "nrhs"}

#define GETRS_POINT(...) \
  REGISTER_COMPARISON_POINT(GETRS, f32, float,              BM_GetrsEigen, BM_GetrsReference, GETRS_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(GETRS, f64, double,             BM_GetrsEigen, BM_GetrsReference, GETRS_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(GETRS, c32, eigen_bench::c32_t, BM_GetrsEigen, BM_GetrsReference, GETRS_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(GETRS, c64, eigen_bench::c64_t, BM_GetrsEigen, BM_GetrsReference, GETRS_DIM_NAMES, __VA_ARGS__)

#define GETRS_SIZES(POINT) \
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

GETRS_SIZES(GETRS_POINT)

#undef GETRS_SIZES
#undef GETRS_POINT
#undef GETRS_DIM_NAMES
// clang-format on

EIGEN_BENCH_COMPARISON_MAIN();
