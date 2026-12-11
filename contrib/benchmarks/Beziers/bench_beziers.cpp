// Benchmarks for the Eigen Beziers module: the Gauss-Newton step and the non-linear least-squares fit.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <benchmark/benchmark.h>
#include <Eigen/Core>
#include <contrib/Eigen/Beziers>

using namespace Eigen;

using Scalar = double;

// n points of a cubic sampled at non chord-length parameters, perturbed by a deterministic noise of size 1e-2.
template <int Dim>
static Array<Scalar, Dim, Dynamic> noisyCubic(Index n) {
  Matrix<Scalar, Dim, 4> ctrls;
  ctrls.row(0) = RowVector4d::LinSpaced(0, 1);
  for (Index r = 1; r < Dim; ++r)
    for (Index k = 0; k < 4; ++k) ctrls(r, k) = std::sin(Scalar(1.7) * Scalar(k + r));
  const Bezier<Scalar, Dim> ref(ctrls);
  Array<Scalar, Dim, Dynamic> pts(Dim, n);
  for (Index i = 0; i < n; ++i) {
    const Scalar u = Scalar(i) / Scalar(n - 1);
    pts.col(i) = ref(u * u * (Scalar(3) - Scalar(2) * u));
    pts.col(i) += Scalar(0.01) * std::sin(Scalar(13 * i));
  }
  return pts;
}

template <int Dim>
static void BM_GaussNewtonStep(benchmark::State& state) {
  using BezierType = Bezier<Scalar, Dim>;
  using LsqFitting = BezierLsqFitting<BezierType>;
  const Index n = state.range(0);
  const Index degree = state.range(1);
  const Array<Scalar, Dim, Dynamic> pts = noisyCubic<Dim>(n);
  typename BezierType::ParameterVectorType params;
  BezierFitting<BezierType>::ChordLengths(pts, params);
  typename LsqFitting::VectorType step;
  if (!LsqFitting::GaussNewtonStep(pts, degree, params, step) || !step.allFinite())
    state.SkipWithError("the structured step was not used");

  for (auto _ : state) {
    LsqFitting::GaussNewtonStep(pts, degree, params, step);
    benchmark::DoNotOptimize(step.data());
    benchmark::ClobberMemory();
  }
}

template <int Dim>
static void BM_BezierLsqFit(benchmark::State& state) {
  using BezierType = Bezier<Scalar, Dim>;
  using LsqFitting = BezierLsqFitting<BezierType>;
  const Index n = state.range(0);
  const Index degree = state.range(1);
  const Array<Scalar, Dim, Dynamic> pts = noisyCubic<Dim>(n);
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

#define BEZIER_SIZES ArgsProduct({{50, 100, 200, 500, 1000}, {3, 6}})

BENCHMARK(BM_GaussNewtonStep<2>)->BEZIER_SIZES->Name("GaussNewtonStep_2D");
BENCHMARK(BM_GaussNewtonStep<3>)->BEZIER_SIZES->Name("GaussNewtonStep_3D");
BENCHMARK(BM_BezierLsqFit<2>)->BEZIER_SIZES->Name("BezierLsqFit_2D");
BENCHMARK(BM_BezierLsqFit<3>)->BEZIER_SIZES->Name("BezierLsqFit_3D");
