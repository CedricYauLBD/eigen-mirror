// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// The reference arm, driver and grid of bench_nrm2_compare.cpp and
// bench_norm_compare.cpp, which time two Eigen expressions against ?nrm2.
//
// scnrm2 and dznrm2 return a REAL value, so the complex-return convention that
// rules out a complex DOT does not arise. A library built to the f2c convention
// returns double from snrm2 and scnrm2 and fails the check, as it does for sdot.

#ifndef EIGEN_BENCHMARKS_COMPARISON_BENCH_NRM2_COMPARE_H
#define EIGEN_BENCHMARKS_COMPARISON_BENCH_NRM2_COMPARE_H

#include <Eigen/Core>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
float snrm2_(const eigen_bench::BlasInt* n, const float* x, const eigen_bench::BlasInt* incx)
    EIGEN_BENCH_FORTRAN_SYMBOL(snrm2);
double dnrm2_(const eigen_bench::BlasInt* n, const double* x, const eigen_bench::BlasInt* incx)
    EIGEN_BENCH_FORTRAN_SYMBOL(dnrm2);
float scnrm2_(const eigen_bench::BlasInt* n, const std::complex<float>* x, const eigen_bench::BlasInt* incx)
    EIGEN_BENCH_FORTRAN_SYMBOL(scnrm2);
double dznrm2_(const eigen_bench::BlasInt* n, const std::complex<double>* x, const eigen_bench::BlasInt* incx)
    EIGEN_BENCH_FORTRAN_SYMBOL(dznrm2);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColVector;

#ifdef EIGEN_BENCH_REFERENCE_ARM
inline float referenceNrm2(BlasInt n, const float* x) {
  const BlasInt inc = 1;
  return snrm2_(&n, x, &inc);
}

inline double referenceNrm2(BlasInt n, const double* x) {
  const BlasInt inc = 1;
  return dnrm2_(&n, x, &inc);
}

inline float referenceNrm2(BlasInt n, const std::complex<float>* x) {
  const BlasInt inc = 1;
  return scnrm2_(&n, x, &inc);
}

inline double referenceNrm2(BlasInt n, const std::complex<double>* x) {
  const BlasInt inc = 1;
  return dznrm2_(&n, x, &inc);
}

struct ReferenceNrm2Kernel {
  template <typename Scalar>
  typename Eigen::NumTraits<Scalar>::Real operator()(const ColVector<Scalar>& x) const {
    return referenceNrm2(static_cast<BlasInt>(x.size()), x.data());
  }
};
#endif

template <typename Scalar, typename Kernel>
void runNrm2(benchmark::State& state, Kernel kernel) {
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;

  const Index n = static_cast<Index>(state.range(0));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n)) return;

  const double operand_bytes = static_cast<double>(sizeof(Scalar)) * static_cast<double>(n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // Entries of modulus at most sqrt(2): no scaling path is taken, so the timing
  // is of the common case and norm() is exact enough to be compared.
  eigen_bench::OperandStream operands({n});
  const ColVector<Scalar> x = operands.vector<Scalar>(n);

  static eigen_bench::ValidatedShapes<Index> validated;
  if (!validated.contains(n)) {
    using Cell = Eigen::Matrix<RealScalar, 1, 1>;
    const Cell expected = Cell::Constant(x.stableNorm());
    const Cell actual = Cell::Constant(kernel(x));
    if (!eigen_bench::agreesWithEigen(expected, actual, n)) {
      state.SkipWithError("nrm2 result disagrees with Eigen at n:" + std::to_string(n));
      return;
    }
    validated.insert(n);
  }

  for (auto _ : state) {
    RealScalar result = kernel(x);
    benchmark::DoNotOptimize(result);
  }

  eigen_bench::setFlopRate(state, eigen_bench::nrm2Flops<Scalar>(n));
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
void BM_Nrm2Reference(benchmark::State& state) {
  runNrm2<Scalar>(state, ReferenceNrm2Kernel());
}
#endif

static const std::vector<std::string> kNrm2DimNames = {"n"};

#endif  // EIGEN_BENCHMARKS_COMPARISON_BENCH_NRM2_COMPARE_H
