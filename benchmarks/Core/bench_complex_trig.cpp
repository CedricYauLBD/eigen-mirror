// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

#include <cmath>
#include <complex>

using namespace Eigen;

enum class Fn { Sin, Cos, Tan, Sinh, Cosh, Tanh };

template <Fn F, typename A>
static void Apply_(const A& in, A& out) {
  EIGEN_IF_CONSTEXPR (F == Fn::Sin)
    out = in.sin();
  else EIGEN_IF_CONSTEXPR (F == Fn::Cos)
    out = in.cos();
  else EIGEN_IF_CONSTEXPR (F == Fn::Tan)
    out = in.tan();
  else EIGEN_IF_CONSTEXPR (F == Fn::Sinh)
    out = in.sinh();
  else EIGEN_IF_CONSTEXPR (F == Fn::Cosh)
    out = in.cosh();
  else
    out = in.tanh();
}

// A sanity reference from real functions, because some complex libm functions are inaccurate. It is not an accuracy
// test.
template <Fn F, typename T>
static std::complex<T> Reference(std::complex<T> z) {
  EIGEN_IF_CONSTEXPR (F == Fn::Sin || F == Fn::Tan) {
    const std::complex<T> w = Reference < F == Fn::Sin ? Fn::Sinh : Fn::Tanh > (std::complex<T>(-z.imag(), z.real()));
    return std::complex<T>(w.imag(), -w.real());
  }
  EIGEN_IF_CONSTEXPR (F == Fn::Cos) return Reference<Fn::Cosh>(std::complex<T>(-z.imag(), z.real()));
  const T x = z.real(), y = z.imag();
  EIGEN_IF_CONSTEXPR (F == Fn::Sinh) return std::complex<T>(std::sinh(x) * std::cos(y), std::cosh(x) * std::sin(y));
  EIGEN_IF_CONSTEXPR (F == Fn::Cosh) return std::complex<T>(std::cosh(x) * std::cos(y), std::sinh(x) * std::sin(y));
  const T t = std::tanh(x), u = std::cos(y) / std::cosh(x), v = std::sin(y) / std::cosh(x);
  return std::complex<T>(t, u * v) / (t * t + u * u);
}

// mode 0: both parts in [-1, 1]. mode 1: both parts in [-30, 30]. mode 2: as mode 0 with every 16th element
// non-finite, which the packet code passes to the scalar function.
template <Fn F, typename T>
static void BM_ComplexTrig(benchmark::State& state) {
  using C = std::complex<T>;
  const Index size = state.range(0);
  const int mode = int(state.range(1));
  Array<C, Dynamic, 1> input = Array<C, Dynamic, 1>::Random(size), output(size);
  if (mode == 1) input *= C(T(30));
  if (mode == 2) {
    for (Index i = 7; i < size; i += 16) input(i) = C(NumTraits<T>::infinity(), T(1));
  }
  Apply_<F>(input, output);
  for (Index i = 0; i < size; ++i) {
    const C z = input(i);
    const C ref = Reference<F>(z);
    if (std::abs(ref) <= NumTraits<T>::highest() &&
        !(std::abs(output(i) - ref) <= std::sqrt(NumTraits<T>::epsilon()) * std::abs(ref))) {
      state.SkipWithError("result failed reference validation");
      return;
    }
  }
  for (auto _ : state) {
    benchmark::DoNotOptimize(input.data());
    Apply_<F>(input, output);
    benchmark::DoNotOptimize(output.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * size);
}

#define BENCH_COMPLEX_TRIG(F, T)                                                  \
  BENCHMARK_TEMPLATE(BM_ComplexTrig, F, T)                                        \
      ->ArgsProduct({{1, 2, 4, 9, 16, 64, 255, 1024, 4096, 65536, 1 << 20}, {0}}) \
      ->ArgsProduct({{4096}, {1, 2}})

BENCH_COMPLEX_TRIG(Fn::Sin, float);
BENCH_COMPLEX_TRIG(Fn::Cos, float);
BENCH_COMPLEX_TRIG(Fn::Tan, float);
BENCH_COMPLEX_TRIG(Fn::Sinh, float);
BENCH_COMPLEX_TRIG(Fn::Cosh, float);
BENCH_COMPLEX_TRIG(Fn::Tanh, float);
BENCH_COMPLEX_TRIG(Fn::Sin, double);
BENCH_COMPLEX_TRIG(Fn::Cos, double);
BENCH_COMPLEX_TRIG(Fn::Tan, double);
BENCH_COMPLEX_TRIG(Fn::Sinh, double);
BENCH_COMPLEX_TRIG(Fn::Cosh, double);
BENCH_COMPLEX_TRIG(Fn::Tanh, double);
