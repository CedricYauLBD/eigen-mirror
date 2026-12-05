// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// SYMV (HEMV for a complex scalar): y := y + A*x reading the lower triangle.
//
// Charged the 2*n^2 of the dense product: one triangle halves the memory
// traffic of GEMV, not the arithmetic.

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
void ssymv_(const char* uplo, const eigen_bench::BlasInt* n, const float* alpha, const float* a,
            const eigen_bench::BlasInt* lda, const float* x, const eigen_bench::BlasInt* incx, const float* beta,
            float* y, const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(ssymv);
void dsymv_(const char* uplo, const eigen_bench::BlasInt* n, const double* alpha, const double* a,
            const eigen_bench::BlasInt* lda, const double* x, const eigen_bench::BlasInt* incx, const double* beta,
            double* y, const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(dsymv);
void chemv_(const char* uplo, const eigen_bench::BlasInt* n, const std::complex<float>* alpha,
            const std::complex<float>* a, const eigen_bench::BlasInt* lda, const std::complex<float>* x,
            const eigen_bench::BlasInt* incx, const std::complex<float>* beta, std::complex<float>* y,
            const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(chemv);
void zhemv_(const char* uplo, const eigen_bench::BlasInt* n, const std::complex<double>* alpha,
            const std::complex<double>* a, const eigen_bench::BlasInt* lda, const std::complex<double>* x,
            const eigen_bench::BlasInt* incx, const std::complex<double>* beta, std::complex<double>* y,
            const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(zhemv);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// y := y + A*x with uplo = 'L' and alpha = beta = 1.
struct EigenSymvKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColVector<Scalar>& x, ColVector<Scalar>& y) const {
    y.noalias() += a.template selfadjointView<Eigen::Lower>() * x;
  }
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceSymv(BlasInt n, const float* a, const float* x, float* y) {
  const char lower = 'L';
  const float one = 1.0f;
  const BlasInt inc = 1;
  ssymv_(&lower, &n, &one, a, &n, x, &inc, &one, y, &inc);
}

static void referenceSymv(BlasInt n, const double* a, const double* x, double* y) {
  const char lower = 'L';
  const double one = 1.0;
  const BlasInt inc = 1;
  dsymv_(&lower, &n, &one, a, &n, x, &inc, &one, y, &inc);
}

static void referenceSymv(BlasInt n, const std::complex<float>* a, const std::complex<float>* x,
                          std::complex<float>* y) {
  const char lower = 'L';
  const std::complex<float> one(1.0f, 0.0f);
  const BlasInt inc = 1;
  chemv_(&lower, &n, &one, a, &n, x, &inc, &one, y, &inc);
}

static void referenceSymv(BlasInt n, const std::complex<double>* a, const std::complex<double>* x,
                          std::complex<double>* y) {
  const char lower = 'L';
  const std::complex<double> one(1.0, 0.0);
  const BlasInt inc = 1;
  zhemv_(&lower, &n, &one, a, &n, x, &inc, &one, y, &inc);
}

struct ReferenceSymvKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColVector<Scalar>& x, ColVector<Scalar>& y) const {
    referenceSymv(static_cast<BlasInt>(a.rows()), a.data(), x.data(), y.data());
  }
};
#endif

// Both arms run through this one driver so that allocation, fill, validation,
// the timed region and the counter cannot drift apart between them.
template <typename Scalar, typename Kernel>
static void runSymv(benchmark::State& state, Kernel kernel) {
  const Index n = static_cast<Index>(state.range(0));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n)) return;

  // a (n-by-n) plus the two vectors.
  const double operand_bytes =
      static_cast<double>(sizeof(Scalar)) * (static_cast<double>(n) * static_cast<double>(n) + 2.0 * n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // Only the lower triangle is read, so the upper triangle keeps the noise
  // Random() put there, as a caller's matrix may. ?hemv takes the diagonal as
  // real without reading its imaginary part; a real diagonal leaves that
  // convention out of the comparison.
  ColMatrix<Scalar> a = ColMatrix<Scalar>::Random(n, n);
  a.diagonal() = a.diagonal().real().template cast<Scalar>();
  ColVector<Scalar> x = ColVector<Scalar>::Random(n);
  // Accumulated into by the timed loop and never reset, as in GEMV.
  ColVector<Scalar> y = ColVector<Scalar>::Random(n);

  static eigen_bench::ValidatedShapes<Index> validated;
  if (!validated.contains(n)) {
    // Compared directly: the expected value is one untimed O(n^2) product.
    ColVector<Scalar> expected = y;
    expected.noalias() += a.template selfadjointView<Eigen::Lower>() * x;
    kernel(a, x, y);

    if (!eigen_bench::agreesWithEigen(expected, y, n)) {
      state.SkipWithError("symv result disagrees with Eigen at n:" + std::to_string(n));
      return;
    }
    validated.insert(n);
  }

  for (auto _ : state) {
    kernel(a, x, y);
    benchmark::DoNotOptimize(y.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::symvFlops<Scalar>(n));
}

template <typename Scalar>
static void BM_SymvEigen(benchmark::State& state) {
  runSymv<Scalar>(state, EigenSymvKernel());
}

// Defined only with a vendor linked; REGISTER_COMPARISON_POINT then drops its
// reference-arm argument, so the name is never substituted.
#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_SymvReference(benchmark::State& state) {
  runSymv<Scalar>(state, ReferenceSymvKernel());
}
#endif

// The whole grid: run.py narrows it with --benchmark_filter, so a shape absent
// here is out of reach.
// clang-format off
#define SYMV_DIM_NAMES {"n"}

#define SYMV_POINT(...)                                                                                            \
  REGISTER_COMPARISON_POINT(SYMV, f32, float,              BM_SymvEigen, BM_SymvReference, SYMV_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(SYMV, f64, double,             BM_SymvEigen, BM_SymvReference, SYMV_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(SYMV, c32, eigen_bench::c32_t, BM_SymvEigen, BM_SymvReference, SYMV_DIM_NAMES, __VA_ARGS__) \
  REGISTER_COMPARISON_POINT(SYMV, c64, eigen_bench::c64_t, BM_SymvEigen, BM_SymvReference, SYMV_DIM_NAMES, __VA_ARGS__)

#define SYMV_SIZES(POINT) \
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

SYMV_SIZES(SYMV_POINT)

#undef SYMV_SIZES
#undef SYMV_POINT
#undef SYMV_DIM_NAMES
// clang-format on

EIGEN_BENCH_COMPARISON_MAIN();
