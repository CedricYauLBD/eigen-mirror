// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>

#include <cmath>
#include <complex>

using namespace Eigen;

// Complex bases of magnitude 1/2 to 2 in all four quadrants, none on an axis.
template <typename T>
Array<std::complex<T>, Dynamic, 1> bases(Index size) {
  Array<std::complex<T>, Dynamic, 1> z(size);
  for (Index i = 0; i < size; ++i) {
    const T magnitude = T(0.5) + T(1.5) * T(i % 101) / T(101);
    z(i) = std::polar(magnitude, T(-3.1) + T(6.2) * T(i % 97) / T(97));
  }
  return z;
}

template <typename T, typename Result, typename Ref>
bool matches(const Result& result, const Ref& ref) {
  const T tol = T(64) * NumTraits<T>::epsilon();
  for (Index i = 0; i < result.size(); ++i) {
    if (!(std::abs(result(i) - ref(i)) <= tol * std::abs(ref(i)))) return false;
  }
  return true;
}

// x.pow(w) for an array w.
template <typename T>
static void BM_ComplexPowArray(benchmark::State& state) {
  using C = std::complex<T>;
  const Index size = state.range(0);
  const Array<C, Dynamic, 1> z = bases<T>(size);
  const Array<C, Dynamic, 1> w = bases<T>(size).reverse() * C(T(0.75), T(0.25));
  Array<C, Dynamic, 1> y = z.pow(w), ref(size);
  for (Index i = 0; i < size; ++i) ref(i) = std::pow(z(i), w(i));
  if (!matches<T>(y, ref)) return state.SkipWithError("complex pow failed reference validation");
  for (auto _ : state) {
    benchmark::DoNotOptimize(z.data());
    benchmark::DoNotOptimize(w.data());
    y = z.pow(w);
    benchmark::DoNotOptimize(y.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * size);
}

// x.pow(w) for a scalar w of type Exponent.
template <typename T, typename Exponent>
static void run_scalar_exponent(benchmark::State& state, const Array<std::complex<T>, Dynamic, 1>& z,
                                const Exponent& w) {
  using C = std::complex<T>;
  const Index size = z.size();
  Array<C, Dynamic, 1> y = z.pow(w), ref(size);
  for (Index i = 0; i < size; ++i) ref(i) = std::pow(z(i), w);
  if (!matches<T>(y, ref)) return state.SkipWithError("complex pow failed reference validation");
  for (auto _ : state) {
    benchmark::DoNotOptimize(z.data());
    y = z.pow(w);
    benchmark::DoNotOptimize(y.data());
    benchmark::ClobberMemory();
  }
  state.SetItemsProcessed(state.iterations() * size);
}

template <typename T>
static void BM_ComplexPowComplexExponent(benchmark::State& state) {
  run_scalar_exponent<T>(state, bases<T>(state.range(0)), std::complex<T>(T(0.3), T(0.2)));
}

template <typename T>
static void BM_ComplexPowRealExponent(benchmark::State& state) {
  run_scalar_exponent<T>(state, bases<T>(state.range(0)), T(2.5));
}

template <typename T>
static void BM_ComplexPowDoubleExponent(benchmark::State& state) {
  run_scalar_exponent<T>(state, bases<T>(state.range(0)), 2.5);
}

// An integer-valued exponent, which takes repeated squaring.
template <typename T>
static void BM_ComplexPowIntegerValuedExponent(benchmark::State& state) {
  run_scalar_exponent<T>(state, bases<T>(state.range(0)), T(7));
}

// Every base lies on the real axis, where the coefficients take the scalar path.
template <typename T>
static void BM_ComplexPowRealBases(benchmark::State& state) {
  Array<std::complex<T>, Dynamic, 1> z = bases<T>(state.range(0));
  z.imag().setZero();
  run_scalar_exponent<T>(state, z, std::complex<T>(T(0.3), T(0.2)));
}

// 1, 2, 3 and 7 are coefficients outside whole packets for some packet size, 4097 has a tail, and 1 << 20 is past L2.
#define EIGEN_COMPLEX_POW_SIZES \
  ->Arg(1)->Arg(2)->Arg(3)->Arg(4)->Arg(7)->Arg(8)->Arg(64)->Arg(1024)->Arg(4097)->Arg(1 << 20)
BENCHMARK_TEMPLATE(BM_ComplexPowArray, float) EIGEN_COMPLEX_POW_SIZES;
BENCHMARK_TEMPLATE(BM_ComplexPowComplexExponent, float) EIGEN_COMPLEX_POW_SIZES;
BENCHMARK_TEMPLATE(BM_ComplexPowRealExponent, float) EIGEN_COMPLEX_POW_SIZES;
BENCHMARK_TEMPLATE(BM_ComplexPowDoubleExponent, float) EIGEN_COMPLEX_POW_SIZES;
BENCHMARK_TEMPLATE(BM_ComplexPowIntegerValuedExponent, float) EIGEN_COMPLEX_POW_SIZES;
BENCHMARK_TEMPLATE(BM_ComplexPowRealBases, float)->Arg(1024);
// Scalar complex<double> pow, for comparison.
BENCHMARK_TEMPLATE(BM_ComplexPowArray, double)->Arg(1024);
BENCHMARK_TEMPLATE(BM_ComplexPowComplexExponent, double)->Arg(1024);
