// Benchmarks for the Eigen Beziers module: the Gauss-Newton step and the non-linear least-squares fit.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>
#include <contrib/Eigen/Beziers>

using namespace Eigen;

// n points of a cubic sampled at non chord-length parameters, perturbed by a deterministic noise of size 1e-2. They are
// computed in double, so that every scalar type fits the same points.
template <typename Scalar, int Dim>
static Array<Scalar, Dim, Dynamic> noisyCubic(Index n) {
  Matrix<double, Dim, 4> ctrls;
  ctrls.row(0) = RowVector4d::LinSpaced(0, 1);
  for (Index r = 1; r < Dim; ++r)
    for (Index k = 0; k < 4; ++k) ctrls(r, k) = std::sin(1.7 * double(k + r));
  const Bezier<double, Dim> ref(ctrls);
  Array<double, Dim, Dynamic> pts(Dim, n);
  for (Index i = 0; i < n; ++i) {
    const double u = double(i) / double(n - 1);
    pts.col(i) = ref(u * u * (3. - 2. * u));
    pts.col(i) += 0.01 * std::sin(double(13 * i));
  }
  return pts.template cast<Scalar>();
}

// The counter "structured" is 1 when the O(n) step is timed, and 0 when the dense O(n^3) one is, for a small
// problem (n - 2 < 2dm) or as a fallback.
template <typename Scalar, int Dim>
static void BM_GaussNewtonStep(benchmark::State& state) {
  using BezierType = Bezier<Scalar, Dim>;
  using LsqFitting = BezierLsqFitting<BezierType>;
  const Index n = state.range(0);
  const Index degree = state.range(1);
  const Array<Scalar, Dim, Dynamic> pts = noisyCubic<Scalar, Dim>(n);
  typename BezierType::ParameterVectorType params;
  BezierFitting<BezierType>::ChordLengths(pts, params);
  typename LsqFitting::VectorType step;
  const bool structured = LsqFitting::GaussNewtonStep(pts, degree, params, step);
  if (!step.allFinite()) state.SkipWithError("the step is not finite");

  for (auto _ : state) {
    LsqFitting::GaussNewtonStep(pts, degree, params, step);
    benchmark::DoNotOptimize(step.data());
    benchmark::ClobberMemory();
  }
  state.counters["structured"] = structured ? 1 : 0;
}

template <typename Scalar, int Dim>
static void BM_BezierLsqFit(benchmark::State& state) {
  using BezierType = Bezier<Scalar, Dim>;
  using LsqFitting = BezierLsqFitting<BezierType>;
  const Index n = state.range(0);
  const Index degree = state.range(1);
  const Array<Scalar, Dim, Dynamic> pts = noisyCubic<Scalar, Dim>(n);
  typename BezierType::ParameterVectorType chord, params;
  BezierFitting<BezierType>::ChordLengths(pts, chord);
  params = chord;
  LsqFitting::Fit(pts, degree, params);
  if (!(LsqFitting::SquaredResidual(pts, degree, params) <= LsqFitting::SquaredResidual(pts, degree, chord)))
    state.SkipWithError("the fit did not decrease the residual");

  for (auto _ : state) {
    params = chord;
    BezierType bezier = LsqFitting::Fit(pts, degree, params);
    benchmark::DoNotOptimize(bezier.ctrls().data());
    benchmark::ClobberMemory();
  }
}

#define BEZIER_SIZES ArgsProduct({{10, 20, 30, 50, 100, 200, 500, 1000}, {3, 5, 6}})

BENCHMARK(BM_GaussNewtonStep<double, 2>)->BEZIER_SIZES->Name("GaussNewtonStep_2D");
BENCHMARK(BM_GaussNewtonStep<double, 3>)->BEZIER_SIZES->Name("GaussNewtonStep_3D");
BENCHMARK(BM_GaussNewtonStep<float, 2>)->BEZIER_SIZES->Name("GaussNewtonStep_2D_float");
BENCHMARK(BM_GaussNewtonStep<float, 3>)->BEZIER_SIZES->Name("GaussNewtonStep_3D_float");
BENCHMARK(BM_BezierLsqFit<double, 2>)->BEZIER_SIZES->Name("BezierLsqFit_2D");
BENCHMARK(BM_BezierLsqFit<double, 3>)->BEZIER_SIZES->Name("BezierLsqFit_3D");
BENCHMARK(BM_BezierLsqFit<float, 2>)->BEZIER_SIZES->Name("BezierLsqFit_2D_float");
BENCHMARK(BM_BezierLsqFit<float, 3>)->BEZIER_SIZES->Name("BezierLsqFit_3D_float");
