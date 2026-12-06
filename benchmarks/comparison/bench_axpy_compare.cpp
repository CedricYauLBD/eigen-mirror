// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for AXPY, y := y + alpha*x.
//
// Two streams in and one out per element with one multiply-add between them:
// beyond L2 this is a bandwidth measurement like GEMV, and the tiny end
// measures call overhead. Both arms are charged the same 2n.

#include <Eigen/Core>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
void saxpy_(const eigen_bench::BlasInt* n, const float* alpha, const float* x, const eigen_bench::BlasInt* incx,
            float* y, const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(saxpy);
void daxpy_(const eigen_bench::BlasInt* n, const double* alpha, const double* x, const eigen_bench::BlasInt* incx,
            double* y, const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(daxpy);
void caxpy_(const eigen_bench::BlasInt* n, const std::complex<float>* alpha, const std::complex<float>* x,
            const eigen_bench::BlasInt* incx, std::complex<float>* y, const eigen_bench::BlasInt* incy)
    EIGEN_BENCH_FORTRAN_SYMBOL(caxpy);
void zaxpy_(const eigen_bench::BlasInt* n, const std::complex<double>* alpha, const std::complex<double>* x,
            const eigen_bench::BlasInt* incx, std::complex<double>* y, const eigen_bench::BlasInt* incy)
    EIGEN_BENCH_FORTRAN_SYMBOL(zaxpy);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColVector;

// A scale factor that is neither 0 nor 1, the two values a library may
// shortcut, with an imaginary part where the scalar has one.
inline float nontrivialAlpha(float) { return 0.75f; }
inline double nontrivialAlpha(double) { return 0.75; }
inline std::complex<float> nontrivialAlpha(std::complex<float>) { return {0.75f, -0.5f}; }
inline std::complex<double> nontrivialAlpha(std::complex<double>) { return {0.75, -0.5}; }

struct EigenAxpyKernel {
  template <typename Scalar>
  void operator()(Scalar alpha, const ColVector<Scalar>& x, ColVector<Scalar>& y) const {
    y += alpha * x;
  }
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceAxpy(BlasInt n, float alpha, const float* x, float* y) {
  const BlasInt inc = 1;
  saxpy_(&n, &alpha, x, &inc, y, &inc);
}

static void referenceAxpy(BlasInt n, double alpha, const double* x, double* y) {
  const BlasInt inc = 1;
  daxpy_(&n, &alpha, x, &inc, y, &inc);
}

static void referenceAxpy(BlasInt n, std::complex<float> alpha, const std::complex<float>* x, std::complex<float>* y) {
  const BlasInt inc = 1;
  caxpy_(&n, &alpha, x, &inc, y, &inc);
}

static void referenceAxpy(BlasInt n, std::complex<double> alpha, const std::complex<double>* x,
                          std::complex<double>* y) {
  const BlasInt inc = 1;
  zaxpy_(&n, &alpha, x, &inc, y, &inc);
}

struct ReferenceAxpyKernel {
  template <typename Scalar>
  void operator()(Scalar alpha, const ColVector<Scalar>& x, ColVector<Scalar>& y) const {
    referenceAxpy(static_cast<BlasInt>(x.size()), alpha, x.data(), y.data());
  }
};
#endif

template <typename Scalar, typename Kernel>
static void runAxpy(benchmark::State& state, Kernel kernel) {
  const Index n = static_cast<Index>(state.range(0));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n)) return;

  // x, y and the expected vector of the check.
  const double operand_bytes = 3.0 * static_cast<double>(sizeof(Scalar)) * static_cast<double>(n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  const Scalar alpha = nontrivialAlpha(Scalar());
  eigen_bench::OperandStream operands({n});
  const ColVector<Scalar> x = operands.vector<Scalar>(n);
  ColVector<Scalar> y = operands.vector<Scalar>(n);

  static eigen_bench::ValidatedShapes<Index> validated;
  if (!validated.contains(n)) {
    const ColVector<Scalar> expected = y + alpha * x;
    kernel(alpha, x, y);
    if (!eigen_bench::agreesWithEigen(expected, y, 1)) {
      state.SkipWithError("axpy result disagrees with Eigen at n:" + std::to_string(n));
      return;
    }
    validated.insert(n);
  }

  // y accumulates across iterations and is never reset: a reset would be a
  // second pass over the same memory inside the timed region.
  for (auto _ : state) {
    kernel(alpha, x, y);
    benchmark::DoNotOptimize(y.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::axpyFlops<Scalar>(n));
}

template <typename Scalar>
static void BM_AxpyEigen(benchmark::State& state) {
  runAxpy<Scalar>(state, EigenAxpyKernel());
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_AxpyReference(benchmark::State& state) {
  runAxpy<Scalar>(state, ReferenceAxpyKernel());
}
#endif

static const std::vector<std::string> kAxpyDimNames = {"n"};
// clang-format off
#define AXPY_POINT(...) \
  REGISTER_COMPARISON_SCALARS(AXPY, BM_AxpyEigen, BM_AxpyReference, kAxpyDimNames, eigen_bench::axpyFlops, __VA_ARGS__)
EIGEN_BENCH_SIZES_VECTOR(AXPY_POINT)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
