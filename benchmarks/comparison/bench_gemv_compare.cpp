// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for GEMV, the general matrix-vector product.
//
// GEMV is memory bound above L2, so unlike GEMM it is a bandwidth measurement
// dressed as a flop rate. Both arms are charged the same 2*m*n, so the ratio
// stays meaningful even where the absolute GFLOP/s is far below peak.

#include <Eigen/Core>
#include <array>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
void sgemv_(const char* trans, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, const float* alpha,
            const float* a, const eigen_bench::BlasInt* lda, const float* x, const eigen_bench::BlasInt* incx,
            const float* beta, float* y, const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(sgemv);
void dgemv_(const char* trans, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, const double* alpha,
            const double* a, const eigen_bench::BlasInt* lda, const double* x, const eigen_bench::BlasInt* incx,
            const double* beta, double* y, const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(dgemv);
void cgemv_(const char* trans, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const std::complex<float>* alpha, const std::complex<float>* a, const eigen_bench::BlasInt* lda,
            const std::complex<float>* x, const eigen_bench::BlasInt* incx, const std::complex<float>* beta,
            std::complex<float>* y, const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(cgemv);
void zgemv_(const char* trans, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const std::complex<double>* alpha, const std::complex<double>* a, const eigen_bench::BlasInt* lda,
            const std::complex<double>* x, const eigen_bench::BlasInt* incx, const std::complex<double>* beta,
            std::complex<double>* y, const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(zgemv);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// y := y + A*x, i.e. GEMV with alpha = beta = 1 and trans = 'N'. The transposed
// kernel is a different reference call and would get its own key (GEMV_T), not a
// runtime branch here.
struct EigenGemvKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColVector<Scalar>& x, ColVector<Scalar>& y) const {
    y.noalias() += a * x;
  }
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceGemv(BlasInt m, BlasInt n, const float* a, const float* x, float* y) {
  const char no_trans = 'N';
  const float one = 1.0f;
  const BlasInt inc = 1;
  sgemv_(&no_trans, &m, &n, &one, a, &m, x, &inc, &one, y, &inc);
}

static void referenceGemv(BlasInt m, BlasInt n, const double* a, const double* x, double* y) {
  const char no_trans = 'N';
  const double one = 1.0;
  const BlasInt inc = 1;
  dgemv_(&no_trans, &m, &n, &one, a, &m, x, &inc, &one, y, &inc);
}

static void referenceGemv(BlasInt m, BlasInt n, const std::complex<float>* a, const std::complex<float>* x,
                          std::complex<float>* y) {
  const char no_trans = 'N';
  const std::complex<float> one(1.0f, 0.0f);
  const BlasInt inc = 1;
  cgemv_(&no_trans, &m, &n, &one, a, &m, x, &inc, &one, y, &inc);
}

static void referenceGemv(BlasInt m, BlasInt n, const std::complex<double>* a, const std::complex<double>* x,
                          std::complex<double>* y) {
  const char no_trans = 'N';
  const std::complex<double> one(1.0, 0.0);
  const BlasInt inc = 1;
  zgemv_(&no_trans, &m, &n, &one, a, &m, x, &inc, &one, y, &inc);
}

struct ReferenceGemvKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColVector<Scalar>& x, ColVector<Scalar>& y) const {
    // Column-major and contiguous, so lda is the row count.
    referenceGemv(static_cast<BlasInt>(a.rows()), static_cast<BlasInt>(a.cols()), a.data(), x.data(), y.data());
  }
};
#endif

template <typename Scalar, typename Kernel>
static void runGemv(benchmark::State& state, Kernel kernel) {
  const Index m = static_cast<Index>(state.range(0));
  const Index n = static_cast<Index>(state.range(1));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, m, n)) return;

  // a (m-by-n) plus the two vectors. Checked before the first allocation, so an
  // over-large point costs one skipped cell rather than the whole run.
  const double operand_bytes = static_cast<double>(sizeof(Scalar)) * (static_cast<double>(m) * static_cast<double>(n) +
                                                                      static_cast<double>(m) + static_cast<double>(n));
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // Allocation and fill stay per entry on purpose. Hoisting the operands out
  // would leave them resident and warm across entries and change what the timed
  // loop measures; y is additionally accumulated into by the timed loop and
  // never reset, so it has to be refilled regardless.
  eigen_bench::OperandStream operands({m, n});
  ColMatrix<Scalar> a = operands.matrix<Scalar>(m, n);
  ColVector<Scalar> x = operands.vector<Scalar>(n);
  ColVector<Scalar> y = operands.vector<Scalar>(m);

  static eigen_bench::ValidatedShapes<std::array<Index, 2>> validated;
  const std::array<Index, 2> shape = {m, n};
  if (!validated.contains(shape)) {
    // Compared directly against Eigen's own product, unlike the GEMM file. The
    // result here is already an m-vector, so forming the expected value costs
    // one untimed O(mn) matrix-vector product and O(m) memory -- the same order
    // as the operation itself. GEMM needs Freivalds' probabilistic check only
    // because a second m-by-n product would cost an extra factor of k in time
    // and a whole extra matrix in memory; paying that indirection here would
    // weaken the check (a random projection can miss an error) to save nothing.
    ColVector<Scalar> expected = y;
    // The expression under test, so the reference value is formed exactly the
    // way the Eigen arm forms its own -- and in one pass rather than the two a
    // `y + a * x` temporary would cost.
    expected.noalias() += a * x;
    kernel(a, x, y);

    if (!eigen_bench::agreesWithEigen(expected, y, n)) {
      state.SkipWithError("gemv result disagrees with Eigen at m:" + std::to_string(m) + " n:" + std::to_string(n));
      return;
    }
    validated.insert(shape);
  }

  for (auto _ : state) {
    kernel(a, x, y);
    benchmark::DoNotOptimize(y.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::gemvFlops<Scalar>(m, n));
}

template <typename Scalar>
static void BM_GemvEigen(benchmark::State& state) {
  runGemv<Scalar>(state, EigenGemvKernel());
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_GemvReference(benchmark::State& state) {
  runGemv<Scalar>(state, ReferenceGemvKernel());
}
#endif

static const std::vector<std::string> kGemvDimNames = {"m", "n"};
// clang-format off
#define GEMV_POINT(...) \
  REGISTER_COMPARISON_SCALARS(GEMV, BM_GemvEigen, BM_GemvReference, kGemvDimNames, eigen_bench::gemvFlops, __VA_ARGS__)
#define GEMV_SQUARE(n) GEMV_POINT(n, n)
EIGEN_BENCH_SIZES_SQUARE(GEMV_SQUARE)
/* tall_skinny */
GEMV_POINT(10000,8) GEMV_POINT(10000,100) GEMV_POINT(10000,1000) GEMV_POINT(10000,4000)
/* short_fat */
GEMV_POINT(8,10000) GEMV_POINT(100,10000) GEMV_POINT(1000,10000) GEMV_POINT(4000,10000)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
