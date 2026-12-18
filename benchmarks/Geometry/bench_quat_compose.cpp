// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Quaternion products whose result feeds another whole-quaternion operation, as independent operations
// (throughput) and as chains in which each operation reads the result of the previous one (latency).

#include <benchmark/benchmark.h>
#include <Eigen/Core>
#include <Eigen/Geometry>

using namespace Eigen;

constexpr int kBatch = 64;

struct ProductOnly {
  template <typename Quat>
  static Quat run(const Quat& q) {
    return q;
  }
};
struct ThenNormalized {
  template <typename Quat>
  static Quat run(const Quat& q) {
    return q.normalized();
  }
};
struct ThenConjugate {
  template <typename Quat>
  static Quat run(const Quat& q) {
    return q.conjugate();
  }
};
struct ThenInverse {
  template <typename Quat>
  static Quat run(const Quat& q) {
    return q.inverse();
  }
};

// The reference product, from the scalar formula.
template <typename Quat>
static Quat product(const Quat& a, const Quat& b) {
  return Quat(a.w() * b.w() - a.x() * b.x() - a.y() * b.y() - a.z() * b.z(),
              a.w() * b.x() + a.x() * b.w() + a.y() * b.z() - a.z() * b.y(),
              a.w() * b.y() + a.y() * b.w() + a.z() * b.x() - a.x() * b.z(),
              a.w() * b.z() + a.z() * b.w() + a.x() * b.y() - a.y() * b.x());
}

template <typename Quat>
static void check(benchmark::State& state, const Quat& actual, const Quat& expected) {
  using Scalar = typename Quat::Scalar;
  if (!((actual.coeffs() - expected.coeffs()).norm() <= Scalar(64) * NumTraits<Scalar>::epsilon())) {
    state.SkipWithError("result does not match the scalar reference");
  }
}

template <typename Quat, typename Op>
static void BM_QuatProductThen(benchmark::State& state) {
  Quat a[kBatch], b[kBatch], out[kBatch];
  for (int i = 0; i < kBatch; ++i) {
    a[i] = Quat::UnitRandom();
    b[i] = Quat::UnitRandom();
  }
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) out[i] = Op::run(a[i] * b[i]);
    benchmark::DoNotOptimize(out[0].coeffs().data());
    benchmark::ClobberMemory();
  }
  for (int i = 0; i < kBatch; ++i) check(state, out[i], Op::run(product(a[i], b[i])));
  state.SetItemsProcessed(state.iterations() * kBatch);
}

template <typename Quat, typename Op>
static void BM_QuatProductThenChain(benchmark::State& state) {
  Quat b[kBatch];
  for (int i = 0; i < kBatch; ++i) b[i] = Quat::UnitRandom();
  Quat q = b[0], expected = b[0];
  for (int i = 0; i < kBatch; ++i) {
    q = Op::run(q * b[i]);
    expected = Op::run(product(expected, b[i]));
  }
  check(state, q, expected);
  for (auto _ : state) {
    for (int i = 0; i < kBatch; ++i) q = Op::run(q * b[i]);
    benchmark::DoNotOptimize(q.coeffs().data());
  }
  state.SetItemsProcessed(state.iterations() * kBatch);
}

BENCHMARK(BM_QuatProductThen<Quaternionf, ProductOnly>);
BENCHMARK(BM_QuatProductThen<Quaternionf, ThenNormalized>);
BENCHMARK(BM_QuatProductThen<Quaterniond, ProductOnly>);
BENCHMARK(BM_QuatProductThen<Quaterniond, ThenNormalized>);
BENCHMARK(BM_QuatProductThen<Quaterniond, ThenConjugate>);
BENCHMARK(BM_QuatProductThen<Quaterniond, ThenInverse>);
BENCHMARK(BM_QuatProductThenChain<Quaternionf, ProductOnly>);
BENCHMARK(BM_QuatProductThenChain<Quaternionf, ThenNormalized>);
BENCHMARK(BM_QuatProductThenChain<Quaterniond, ProductOnly>);
BENCHMARK(BM_QuatProductThenChain<Quaterniond, ThenNormalized>);
BENCHMARK(BM_QuatProductThenChain<Quaterniond, ThenConjugate>);
BENCHMARK(BM_QuatProductThenChain<Quaterniond, ThenInverse>);
