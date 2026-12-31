// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

namespace Eigen {
namespace {

// Finds the largest modulus of each of many vectors, in a new order on every pass. Otherwise the branch predictor
// memorizes the positions.
template <typename Scalar>
void BM_MaxAbsCoeffIndex(benchmark::State& state) {
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using ConstMap = Map<const VectorType>;
  const Index size = state.range(0);
  const Index count = std::min<Index>(4096, (Index(1) << 20) / (size * Index(sizeof(Scalar))));
  const MatrixType input = MatrixType::Random(size, count);
  for (Index j = 0; j < count; ++j) {
    Index index = 0, expected = 0;
    ConstMap(input.data() + j * size, size).cwiseAbs().maxCoeff(&index);
    for (Index i = 1; i < size; ++i)
      if (numext::abs(input(i, j)) > numext::abs(input(expected, j))) expected = i;
    if (index != expected) {
      state.SkipWithError("index does not match the scalar reference");
      return;
    }
  }
  std::vector<Index> order(static_cast<std::size_t>(count));
  std::iota(order.begin(), order.end(), Index(0));
  std::mt19937 generator(1);
  for (auto _ : state) {
    state.PauseTiming();
    std::shuffle(order.begin(), order.end(), generator);
    state.ResumeTiming();
    for (Index j : order) {
      Index index;
      Scalar value = ConstMap(input.data() + j * size, size).cwiseAbs().maxCoeff(&index);
      benchmark::DoNotOptimize(value);
      benchmark::DoNotOptimize(index);
    }
  }
  state.SetItemsProcessed(state.iterations() * count);
}

BENCHMARK_TEMPLATE(BM_MaxAbsCoeffIndex, float)->DenseRange(1, 33)->Arg(64)->Arg(100)->Arg(256)->Arg(1000);
BENCHMARK_TEMPLATE(BM_MaxAbsCoeffIndex, double)->DenseRange(1, 17)->Arg(32)->Arg(64)->Arg(100)->Arg(256)->Arg(1000);

}  // namespace
}  // namespace Eigen
