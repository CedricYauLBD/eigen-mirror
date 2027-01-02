// Real-valued coefficient-wise functions of complex arrays (abs, abs2, arg) and reductions over them.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

using namespace Eigen;

#define BENCH_COEFFWISE(NAME, EXPR)                                     \
  template <typename Scalar>                                            \
  static void BM_##NAME(benchmark::State& state) {                      \
    using Real = typename NumTraits<Scalar>::Real;                      \
    const Index n = state.range(0);                                     \
    Array<Scalar, Dynamic, 1> x = Array<Scalar, Dynamic, 1>::Random(n); \
    Array<Real, Dynamic, 1> y(n);                                       \
    for (auto _ : state) {                                              \
      benchmark::DoNotOptimize(x.data());                               \
      y = EXPR;                                                         \
      benchmark::DoNotOptimize(y.data());                               \
      benchmark::ClobberMemory();                                       \
    }                                                                   \
    state.SetItemsProcessed(state.iterations() * n);                    \
  }

#define BENCH_REDUCTION(NAME, EXPR)                                     \
  template <typename Scalar>                                            \
  static void BM_##NAME(benchmark::State& state) {                      \
    const Index n = state.range(0);                                     \
    Array<Scalar, Dynamic, 1> x = Array<Scalar, Dynamic, 1>::Random(n); \
    for (auto _ : state) {                                              \
      benchmark::DoNotOptimize(x.data());                               \
      auto r = EXPR;                                                    \
      benchmark::DoNotOptimize(r);                                      \
    }                                                                   \
    state.SetItemsProcessed(state.iterations() * n);                    \
  }

BENCH_COEFFWISE(Abs, x.abs())
BENCH_COEFFWISE(Abs2, x.abs2())
BENCH_COEFFWISE(Arg, x.arg())
BENCH_REDUCTION(AbsMaxCoeff, x.abs().maxCoeff())
BENCH_REDUCTION(L1Norm, x.matrix().template lpNorm<1>())
BENCH_REDUCTION(Abs2MaxCoeff, x.abs2().maxCoeff())

// maxCoeff with the position.
template <typename Scalar>
static void BM_AbsMaxCoeffIndex(benchmark::State& state) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const Index n = state.range(0);
  Mat x = Mat::Random(n, n);
  for (auto _ : state) {
    benchmark::DoNotOptimize(x.data());
    Index row, col;
    auto r = x.cwiseAbs().maxCoeff(&row, &col);
    benchmark::DoNotOptimize(r);
    benchmark::DoNotOptimize(row + col);
  }
  state.SetItemsProcessed(state.iterations() * n * n);
}

template <typename Scalar>
static void BM_AbsMaxCoeffVectorIndex(benchmark::State& state) {
  const Index n = state.range(0);
  Matrix<Scalar, Dynamic, 1> x = Matrix<Scalar, Dynamic, 1>::Random(n);
  for (auto _ : state) {
    benchmark::DoNotOptimize(x.data());
    Index index;
    auto r = x.cwiseAbs().maxCoeff(&index);
    benchmark::DoNotOptimize(r);
    benchmark::DoNotOptimize(index);
  }
  state.SetItemsProcessed(state.iterations() * n);
}

template <typename Scalar>
static void BM_ColwiseAbsSum(benchmark::State& state) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const Index n = state.range(0);
  Mat x = Mat::Random(n, n);
  Matrix<typename NumTraits<Scalar>::Real, 1, Dynamic> y(n);
  for (auto _ : state) {
    benchmark::DoNotOptimize(x.data());
    y = x.cwiseAbs().colwise().sum();
    benchmark::DoNotOptimize(y.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * n * n);
}

// From one packet to well past L2, with sizes that leave scalar tails.
#define VECTOR_SIZES Arg(4)->Arg(7)->Arg(16)->Arg(63)->Arg(64)->Arg(1024)->Arg(4096)->Arg(32768)->Arg(262144)

#define REGISTER(SCALAR, SUFFIX)                                                                               \
  BENCHMARK(BM_Abs<SCALAR>)->VECTOR_SIZES->Name("Abs_" SUFFIX);                                                \
  BENCHMARK(BM_Abs2<SCALAR>)->VECTOR_SIZES->Name("Abs2_" SUFFIX);                                              \
  BENCHMARK(BM_Arg<SCALAR>)->VECTOR_SIZES->Name("Arg_" SUFFIX);                                                \
  BENCHMARK(BM_AbsMaxCoeff<SCALAR>)->VECTOR_SIZES->Name("AbsMaxCoeff_" SUFFIX);                                \
  BENCHMARK(BM_L1Norm<SCALAR>)->VECTOR_SIZES->Name("L1Norm_" SUFFIX);                                          \
  BENCHMARK(BM_Abs2MaxCoeff<SCALAR>)->VECTOR_SIZES->Name("Abs2MaxCoeff_" SUFFIX);                              \
  BENCHMARK(BM_AbsMaxCoeffIndex<SCALAR>)->Arg(3)->Arg(8)->Arg(31)->Arg(256)->Name("AbsMaxCoeffIndex_" SUFFIX); \
  BENCHMARK(BM_AbsMaxCoeffVectorIndex<SCALAR>)->VECTOR_SIZES->Name("AbsMaxCoeffVectorIndex_" SUFFIX);          \
  BENCHMARK(BM_ColwiseAbsSum<SCALAR>)->Arg(3)->Arg(8)->Arg(31)->Arg(256)->Name("ColwiseAbsSum_" SUFFIX);

REGISTER(std::complex<float>, "cf")
REGISTER(std::complex<double>, "cd")
