// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for DOT, the inner product x^T y.
//
// Two streams in and a reduction: memory bound beyond L2 like AXPY, with the
// reduction's dependency chain on top at the small end. Real scalars only. The
// Fortran convention for returning a COMPLEX function value is not fixed by the
// platform ABI (gfortran returns it in registers, the f2c convention passes a
// hidden result pointer), and OpenBLAS, oneMKL and the reference BLAS have each
// been built both ways, so a declaration of ?dotc here would be a guess.
//
// sdot itself is subject to a milder form of the same problem: under the f2c
// convention it returns a double. A library built that way fails the check
// below rather than being measured.

#include <Eigen/Core>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
float sdot_(const eigen_bench::BlasInt* n, const float* x, const eigen_bench::BlasInt* incx, const float* y,
            const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(sdot);
double ddot_(const eigen_bench::BlasInt* n, const double* x, const eigen_bench::BlasInt* incx, const double* y,
             const eigen_bench::BlasInt* incy) EIGEN_BENCH_FORTRAN_SYMBOL(ddot);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColVector;

struct EigenDotKernel {
  template <typename Scalar>
  Scalar operator()(const ColVector<Scalar>& x, const ColVector<Scalar>& y) const {
    return x.dot(y);
  }
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static float referenceDot(BlasInt n, const float* x, const float* y) {
  const BlasInt inc = 1;
  return sdot_(&n, x, &inc, y, &inc);
}

static double referenceDot(BlasInt n, const double* x, const double* y) {
  const BlasInt inc = 1;
  return ddot_(&n, x, &inc, y, &inc);
}

struct ReferenceDotKernel {
  template <typename Scalar>
  Scalar operator()(const ColVector<Scalar>& x, const ColVector<Scalar>& y) const {
    return referenceDot(static_cast<BlasInt>(x.size()), x.data(), y.data());
  }
};
#endif

template <typename Scalar, typename Kernel>
static void runDot(benchmark::State& state, Kernel kernel) {
  const Index n = static_cast<Index>(state.range(0));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n)) return;

  const double operand_bytes = 2.0 * static_cast<double>(sizeof(Scalar)) * static_cast<double>(n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  eigen_bench::OperandStream operands({n});
  const ColVector<Scalar> x = operands.vector<Scalar>(n);
  const ColVector<Scalar> y = operands.vector<Scalar>(n);

  static eigen_bench::ValidatedShapes<Index> validated;
  if (!validated.contains(n)) {
    using Cell = Eigen::Matrix<Scalar, 1, 1>;
    const Cell expected = Cell::Constant(x.dot(y));
    const Cell actual = Cell::Constant(kernel(x, y));
    // |fl(x^T y) - x^T y| <= gamma_n |x|^T |y| <= gamma_n ||x|| ||y||, and
    // |x^T y| of random x, y is about ||x|| ||y|| / sqrt(n).
    if (!eigen_bench::agreesWithin(expected, actual, n, x.norm() * y.norm())) {
      state.SkipWithError("dot result disagrees with Eigen at n:" + std::to_string(n));
      return;
    }
    validated.insert(n);
  }

  for (auto _ : state) {
    Scalar result = kernel(x, y);
    benchmark::DoNotOptimize(result);
  }

  eigen_bench::setFlopRate(state, eigen_bench::dotFlops<Scalar>(n));
}

template <typename Scalar>
static void BM_DotEigen(benchmark::State& state) {
  runDot<Scalar>(state, EigenDotKernel());
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_DotReference(benchmark::State& state) {
  runDot<Scalar>(state, ReferenceDotKernel());
}
#endif

static const std::vector<std::string> kDotDimNames = {"n"};
// clang-format off
#define DOT_POINT(...)                                                                     \
  REGISTER_COMPARISON_POINT(DOT, f32, float,  BM_DotEigen, BM_DotReference, kDotDimNames, \
                            eigen_bench::dotFlops, __VA_ARGS__)                           \
  REGISTER_COMPARISON_POINT(DOT, f64, double, BM_DotEigen, BM_DotReference, kDotDimNames, \
                            eigen_bench::dotFlops, __VA_ARGS__)
EIGEN_BENCH_SIZES_VECTOR(DOT_POINT)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
