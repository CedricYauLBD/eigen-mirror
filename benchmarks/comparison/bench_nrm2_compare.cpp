// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// NRM2: stableNorm() against ?nrm2. Both guard the sum of squares against
// overflow and underflow; bench_norm_compare.cpp times norm(), which does not.

#include "benchmarks/comparison/bench_nrm2_compare.h"

struct EigenNrm2Kernel {
  template <typename Scalar>
  typename Eigen::NumTraits<Scalar>::Real operator()(const ColVector<Scalar>& x) const {
    return x.stableNorm();
  }
};

template <typename Scalar>
static void BM_Nrm2Eigen(benchmark::State& state) {
  runNrm2<Scalar>(state, EigenNrm2Kernel());
}

#define NRM2_POINT(...) \
  REGISTER_COMPARISON_SCALARS(NRM2, BM_Nrm2Eigen, BM_Nrm2Reference, kNrm2DimNames, eigen_bench::nrm2Flops, __VA_ARGS__)
EIGEN_BENCH_SIZES_VECTOR(NRM2_POINT)

EIGEN_BENCH_COMPARISON_MAIN();
