// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// TRMV: the triangular matrix-vector product y := A*x, A lower triangular.
//
// ?trmv overwrites x, so the reference arm copies x to the destination first.
// Eigen's noalias() product zero-fills the destination instead: one O(n) pass
// in each arm.

#include <Eigen/Core>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
// Declared rather than included, so the build needs the reference library but not
// its development headers. The integer width is eigen_bench::BlasInt; see the
// static_assert in bench_compare.h.
extern "C" {
void strmv_(const char* uplo, const char* trans, const char* diag, const eigen_bench::BlasInt* n, const float* a,
            const eigen_bench::BlasInt* lda, float* x, const eigen_bench::BlasInt* incx)
    EIGEN_BENCH_FORTRAN_SYMBOL(strmv);
void dtrmv_(const char* uplo, const char* trans, const char* diag, const eigen_bench::BlasInt* n, const double* a,
            const eigen_bench::BlasInt* lda, double* x, const eigen_bench::BlasInt* incx)
    EIGEN_BENCH_FORTRAN_SYMBOL(dtrmv);
void ctrmv_(const char* uplo, const char* trans, const char* diag, const eigen_bench::BlasInt* n,
            const std::complex<float>* a, const eigen_bench::BlasInt* lda, std::complex<float>* x,
            const eigen_bench::BlasInt* incx) EIGEN_BENCH_FORTRAN_SYMBOL(ctrmv);
void ztrmv_(const char* uplo, const char* trans, const char* diag, const eigen_bench::BlasInt* n,
            const std::complex<double>* a, const eigen_bench::BlasInt* lda, std::complex<double>* x,
            const eigen_bench::BlasInt* incx) EIGEN_BENCH_FORTRAN_SYMBOL(ztrmv);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// y := A*x with uplo = 'L', trans = 'N', diag = 'N'.
struct EigenTrmvKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColVector<Scalar>& x, ColVector<Scalar>& out) const {
    out.noalias() = a.template triangularView<Eigen::Lower>() * x;
  }
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceTrmv(BlasInt n, const float* a, float* x) {
  const char lower = 'L', no_trans = 'N', non_unit = 'N';
  const BlasInt inc = 1;
  strmv_(&lower, &no_trans, &non_unit, &n, a, &n, x, &inc);
}

static void referenceTrmv(BlasInt n, const double* a, double* x) {
  const char lower = 'L', no_trans = 'N', non_unit = 'N';
  const BlasInt inc = 1;
  dtrmv_(&lower, &no_trans, &non_unit, &n, a, &n, x, &inc);
}

static void referenceTrmv(BlasInt n, const std::complex<float>* a, std::complex<float>* x) {
  const char lower = 'L', no_trans = 'N', non_unit = 'N';
  const BlasInt inc = 1;
  ctrmv_(&lower, &no_trans, &non_unit, &n, a, &n, x, &inc);
}

static void referenceTrmv(BlasInt n, const std::complex<double>* a, std::complex<double>* x) {
  const char lower = 'L', no_trans = 'N', non_unit = 'N';
  const BlasInt inc = 1;
  ztrmv_(&lower, &no_trans, &non_unit, &n, a, &n, x, &inc);
}

struct ReferenceTrmvKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColVector<Scalar>& x, ColVector<Scalar>& out) const {
    out = x;
    referenceTrmv(static_cast<BlasInt>(a.rows()), a.data(), out.data());
  }
};
#endif

// Both arms run through this one driver so that allocation, fill, validation,
// the timed region and the counter cannot drift apart between them.
template <typename Scalar, typename Kernel>
static void runTrmv(benchmark::State& state, Kernel kernel) {
  const Index n = static_cast<Index>(state.range(0));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n)) return;

  // a (n-by-n), x and out.
  const double operand_bytes =
      static_cast<double>(sizeof(Scalar)) * (static_cast<double>(n) * static_cast<double>(n) + 2.0 * n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // Only the lower triangle is read, so the upper triangle keeps the noise
  // Random() put there, as a caller's matrix may.
  const ColMatrix<Scalar> a = ColMatrix<Scalar>::Random(n, n);
  const ColVector<Scalar> x = ColVector<Scalar>::Random(n);
  ColVector<Scalar> out(n);

  static eigen_bench::ValidatedShapes<Index> validated;
  if (!validated.contains(n)) {
    // Compared directly: the expected value is one untimed O(n^2) product.
    ColVector<Scalar> expected(n);
    expected.noalias() = a.template triangularView<Eigen::Lower>() * x;
    kernel(a, x, out);

    if (!eigen_bench::agreesWithEigen(expected, out, n)) {
      state.SkipWithError("trmv result disagrees with Eigen at n:" + std::to_string(n));
      return;
    }
    validated.insert(n);
  }

  for (auto _ : state) {
    kernel(a, x, out);
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::trmvFlops<Scalar>(n));
}

template <typename Scalar>
static void BM_TrmvEigen(benchmark::State& state) {
  runTrmv<Scalar>(state, EigenTrmvKernel());
}

// Defined only with a vendor linked; REGISTER_COMPARISON_POINT then drops its
// reference-arm argument, so the name is never substituted.
#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_TrmvReference(benchmark::State& state) {
  runTrmv<Scalar>(state, ReferenceTrmvKernel());
}
#endif

// The whole grid: run.py narrows it with --benchmark_filter, so a shape absent
// here is out of reach.
// clang-format off
#define TRMV_DIM_NAMES {"n"}

#define TRMV_POINT(...) \
  REGISTER_COMPARISON_POINT(TRMV, f32, float,              BM_TrmvEigen, BM_TrmvReference, TRMV_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(TRMV, f64, double,             BM_TrmvEigen, BM_TrmvReference, TRMV_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(TRMV, c32, eigen_bench::c32_t, BM_TrmvEigen, BM_TrmvReference, TRMV_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(TRMV, c64, eigen_bench::c64_t, BM_TrmvEigen, BM_TrmvReference, TRMV_DIM_NAMES, __VA_ARGS__)

#define TRMV_SIZES(POINT) \
  /* fixed_tiny */ \
  POINT(2) POINT(3) POINT(4) POINT(6) POINT(8) POINT(12) POINT(16) \
  /* small */ \
  POINT(24) POINT(32) POINT(48) POINT(64) POINT(96) POINT(128) \
  /* medium */ \
  POINT(192) POINT(256) POINT(384) POINT(512) POINT(768) POINT(1024) \
  /* large */ \
  POINT(1536) POINT(2048) POINT(3072) POINT(4096) \
  /* xlarge */ \
  POINT(6144) POINT(8192) POINT(12288) POINT(16384) \
  /* aliasing */ \
  POINT(100) POINT(200) POINT(257) POINT(500) POINT(1000) POINT(1001) POINT(4097)

TRMV_SIZES(TRMV_POINT)

#undef TRMV_SIZES
#undef TRMV_POINT
#undef TRMV_DIM_NAMES
// clang-format on

EIGEN_BENCH_COMPARISON_MAIN();
