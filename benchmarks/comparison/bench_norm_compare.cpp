// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// NORM: norm() against ?nrm2. Not like for like, hence its own key: norm() is
// sqrt(squaredNorm()) and can overflow where ?nrm2 cannot. It is the expression
// most callers write; bench_nrm2_compare.cpp holds the like-for-like pair.

#include "benchmarks/comparison/bench_nrm2_compare.h"

struct EigenNormKernel {
  template <typename Scalar>
  typename Eigen::NumTraits<Scalar>::Real operator()(const ColVector<Scalar>& x) const {
    return x.norm();
  }
};

template <typename Scalar>
static void BM_NormEigen(benchmark::State& state) {
  runNrm2<Scalar>(state, EigenNormKernel());
}

#define NORM_POINT(...) \
  REGISTER_COMPARISON_SCALARS(NORM, BM_NormEigen, BM_Nrm2Reference, kNrm2DimNames, eigen_bench::nrm2Flops, __VA_ARGS__)
EIGEN_BENCH_SIZES_VECTOR(NORM_POINT)

EIGEN_BENCH_COMPARISON_MAIN();
