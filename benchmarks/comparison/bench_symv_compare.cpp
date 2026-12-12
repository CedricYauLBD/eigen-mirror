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

template <typename Scalar, typename Kernel>
static void runSymv(benchmark::State& state, Kernel kernel) {
  const Index n = static_cast<Index>(state.range(0));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n)) return;

  // a (n-by-n) plus the two vectors.
  const double operand_bytes =
      static_cast<double>(sizeof(Scalar)) * (static_cast<double>(n) * static_cast<double>(n) + 2.0 * n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // Only the lower triangle is read, so the upper triangle keeps the noise
  // the fill put there, as a caller's matrix may. ?hemv takes the diagonal as
  // real without reading its imaginary part; a real diagonal leaves that
  // convention out of the comparison.
  eigen_bench::OperandStream operands({n});
  ColMatrix<Scalar> a = operands.matrix<Scalar>(n, n);
  a.diagonal() = a.diagonal().real().template cast<Scalar>();
  ColVector<Scalar> x = operands.vector<Scalar>(n);
  // Accumulated into by the timed loop and never reset, as in GEMV.
  ColVector<Scalar> y = operands.vector<Scalar>(n);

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

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_SymvReference(benchmark::State& state) {
  runSymv<Scalar>(state, ReferenceSymvKernel());
}
#endif

static const std::vector<std::string> kSymvDimNames = {"n"};
// clang-format off
#define SYMV_POINT(...) \
  REGISTER_COMPARISON_SCALARS(SYMV, BM_SymvEigen, BM_SymvReference, kSymvDimNames, eigen_bench::symvFlops, __VA_ARGS__)
EIGEN_BENCH_SIZES_SQUARE(SYMV_POINT)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
