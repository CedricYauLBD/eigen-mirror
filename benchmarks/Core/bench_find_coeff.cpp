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

struct Abs {
  template <typename Xpr>
  static auto run(const Xpr& x) {
    return x.cwiseAbs();
  }
};
struct Exp {
  template <typename Xpr>
  static auto run(const Xpr& x) {
    return x.array().exp();
  }
};
struct Pow {
  template <typename Xpr>
  static auto run(const Xpr& x) {
    return x.array().abs().pow(typename Xpr::Scalar(1.7));
  }
};

// Finds the largest coefficient of an expression of each of many vectors, in a new order on every pass. Otherwise the
// branch predictor memorizes the positions.
template <typename Scalar, typename Op>
void BM_MaxCoeffIndex(benchmark::State& state) {
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;
  using ConstMap = Map<const VectorType>;
  const Index size = state.range(0);
  const Index count = std::min<Index>(4096, (Index(1) << 20) / (size * Index(sizeof(Scalar))));
  const MatrixType input = MatrixType::Random(size, count);
  for (Index j = 0; j < count; ++j) {
    const ConstMap x(input.data() + j * size, size);
    const VectorType y = Op::run(x);
    Index index = 0, expected = 0;
    Op::run(x).maxCoeff(&index);
    for (Index i = 1; i < size; ++i)
      if (y(i) > y(expected)) expected = i;
    // Packets and scalars can round differently.
    if (!internal::isApprox(y(index), y(expected))) {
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
      const ConstMap x(input.data() + j * size, size);
      Index index;
      Scalar value = Op::run(x).maxCoeff(&index);
      benchmark::DoNotOptimize(value);
      benchmark::DoNotOptimize(index);
    }
  }
  state.SetItemsProcessed(state.iterations() * count);
}

BENCHMARK_TEMPLATE(BM_MaxCoeffIndex, float, Abs)->DenseRange(1, 33)->Arg(64)->Arg(100)->Arg(256)->Arg(1000);
BENCHMARK_TEMPLATE(BM_MaxCoeffIndex, double, Abs)->DenseRange(1, 17)->Arg(32)->Arg(64)->Arg(100)->Arg(256)->Arg(1000);
BENCHMARK_TEMPLATE(BM_MaxCoeffIndex, float, Exp)->Arg(4)->Arg(8)->Arg(9)->Arg(12)->Arg(16)->Arg(17)->Arg(33)->Arg(100);
BENCHMARK_TEMPLATE(BM_MaxCoeffIndex, float, Pow)->Arg(4)->Arg(8)->Arg(9)->Arg(12)->Arg(16)->Arg(17)->Arg(33)->Arg(100);

}  // namespace
}  // namespace Eigen
