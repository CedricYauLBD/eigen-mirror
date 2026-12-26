// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2023-2024 Jacques Franc <jacquesfrancdev@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include "main.h"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <contrib/Eigen/Beziers>
// The Splines module defines similarly named fitting helpers: both modules must be usable together.
#include <contrib/Eigen/Splines>

namespace Eigen {
// Explicit instantiations to make sure every member compiles.
template class Bezier<float, 2>;
template class Bezier<double, 2>;
template class Bezier<double, 3>;
template class Bezier<double, 3, 4>;
}  // namespace Eigen

// Reference evaluation with de Casteljau's algorithm.
template <typename BezierType>
typename BezierType::PointType de_casteljau(const BezierType& bezier, typename BezierType::Scalar u) {
  using Scalar = typename BezierType::Scalar;
  Array<Scalar, BezierType::Dimension, Dynamic> pts = bezier.ctrls();
  for (Index k = pts.cols() - 1; k > 0; --k)
    for (Index j = 0; j < k; ++j) pts.col(j) = (Scalar(1) - u) * pts.col(j) + u * pts.col(j + 1);
  return pts.col(0);
}

template <typename BezierType>
BezierType random_bezier(Index degree) {
  using ControlPointVectorType = typename BezierType::ControlPointVectorType;
  return BezierType(ControlPointVectorType::Random(BezierType::Dimension, degree + 1));
}

Bezier2d closed_bezier2d() {
  MatrixXd ctrls(17, 2);
  ctrls << 0.019179215083188927, 0.5014426226461556, 0.07578298866809455, 0.6272287861681682, 0.23028531870112856,
      0.6585204561258422, 0.4355047785423239, 0.6051379977357872, 0.5606342893515399, 0.5657667117341052,
      0.698963448913503, 0.5137022048973284, 0.8363308600446957, 0.42067588768141195, 0.9111660386650744,
      0.33744825375290965, 0.949775359726436, 0.26688131776570834, 0.8806177491369818, 0.290794936959791,
      0.7598463060961842, 0.338646954695609, 0.6632997728043561, 0.35545974207796527, 0.49984900085024137,
      0.37782774946221076, 0.31779513364586287, 0.3888700462599447, 0.19934675444750571, 0.39717732256051197,
      0.0676894342410318, 0.4210026653285819, 0.019179215083188927, 0.5014426226461556;
  return Bezier2d(ctrls.transpose());
}

Bezier3d bezier3d() {
  MatrixXd ctrls(17, 3);
  ctrls << -0.3433, 0.0000, -0.0320, -0.2966, 0.0000, -0.1535, -0.1969, 0.0000, -0.1890, -0.0914, 0.0000, -0.1115, 0, 0,
      0, 0.1574, -0.1792, 0, 0.2845, -0.1677, 0, 0.3874, -0.1026, 0, 0.4057, 0.0034, 0, 0.3876, 0.1602, 0, 0.2986,
      0.2405, 0, 0.2033, 0.2079, 0, 0.1333, 0.1301, 0, 0.0415, 0.0410, 0, -0.1027, 0.0000, 0.1117, -0.2583, 0.0000,
      0.1289, -0.3200, 0.0000, 0.0485;
  return Bezier3d(ctrls.transpose());
}

MatrixXd sample_points2d() {
  MatrixXd points(56, 2);
  points << 0.0774842828204569, 0.517799352750809, 0.115600965224479, 0.588996763754045, 0.180471152216546,
      0.592233009708738, 0.260400777990299, 0.605177993527508, 0.30586963013179, 0.663430420711974, 0.321897521568248,
      0.770226537216828, 0.353017133541551, 0.889967637540453, 0.425626871332994, 0.919093851132686, 0.4875513481668,
      0.877022653721683, 0.521205077920086, 0.750809061488673, 0.552235915066702, 0.611650485436893, 0.57921539194086,
      0.566343042071197, 0.678869170116779, 0.55663430420712, 0.753423883656554, 0.530744336569579, 0.792710779685091,
      0.469255663430421, 0.744489907916293, 0.385113268608414, 0.639461217506396, 0.355987055016181, 0.549459684123026,
      0.333333333333333, 0.513804485549879, 0.258899676375404, 0.4802233897457, 0.142394822006472, 0.446835984472476,
      0.0453074433656957, 0.391876296314231, 0.035598705501618, 0.342485210920918, 0.0841423948220064,
      0.316474186701531, 0.226537216828479, 0.302254073553979, 0.300970873786408, 0.268212962738784, 0.388349514563107,
      0.201333236488068, 0.433656957928803, 0.101808585332785, 0.45631067961165, 0.0945529381098739, 0.509631963293767,
      0.134725372505773, 0.578757511861718, 0.199019549555863, 0.579718146129354, 0.278548930699064, 0.589764264558888,
      0.325548323493437, 0.645828064870019, 0.345096129303353, 0.75093804178338, 0.38002289259694, 0.868334319283686,
      0.452869068732226, 0.894643002395088, 0.512683374327569, 0.85087836756425, 0.541619527912392, 0.724840275056433,
      0.567513343948069, 0.58608507770063, 0.592641360336182, 0.540325878375657, 0.690903059640701, 0.527276995012184,
      0.763772752123369, 0.499085638045549, 0.800518621493206, 0.436891552334291, 0.749901877587446, 0.355307381474978,
      0.644980489622395, 0.330118789442282, 0.555150552359894, 0.310814865146435, 0.517301688560339, 0.238402339301227,
      0.480051354670408, 0.124293039078178, 0.443663541123837, 0.0293886374054204, 0.388951153240247,
      0.0216817268788538, 0.34176097436055, 0.0714171902987489, 0.320945559689243, 0.213200882375185, 0.309447943750697,
      0.287336625264556, 0.278786749479152, 0.374964920671787, 0.214181549300559, 0.422102693632091, 0.11649486355828,
      0.447954842695759;
  return points.transpose();
}

// Regression values for two reference curves.
void eval_reference_curves() {
  RowVectorXd u(5);
  u << 0., 0.0625, 0.5, 0.875, 1.;

  {
    const Bezier3d bezier = bezier3d();
    MatrixXd pts(5, 3);
    pts << -0.3433, 0, -0.032, -0.27728162213663976, -0.000411435256665096979, -0.112175483988611449,
        0.312828517150878949, 0.0254942016601562467, -0.00110005340576171885, -0.107859292148618932,
        0.0281185205109899944, 0.0728095629535183558, -0.32, 0, 0.0485;
    for (Index i = 0; i < u.size(); ++i) VERIFY_IS_APPROX(Vector3d(bezier(u(i))), Vector3d(pts.row(i).transpose()));
  }
  {
    const Bezier2d bezier = closed_bezier2d();
    MatrixXd pts(5, 2);
    pts << 0.019179215083188927, 0.5014426226461556, 0.113916819711366801, 0.585998302779115687, 0.821838153320643583,
        0.349692781272395892, 0.212353205417059404, 0.410623077085491894, 0.019179215083188927, 0.5014426226461556;
    for (Index i = 0; i < u.size(); ++i) VERIFY_IS_APPROX(Vector2d(bezier(u(i))), Vector2d(pts.row(i).transpose()));
  }
}

template <typename BezierType>
void check_evaluation() {
  using Scalar = typename BezierType::Scalar;
  using BasisVectorType = typename BezierType::BasisVectorType;
  using PointType = typename BezierType::PointType;

  const Index degree = internal::random<Index>(0, 12);
  const BezierType bezier = random_bezier<BezierType>(degree);
  VERIFY_IS_EQUAL(bezier.degree(), degree);

  // Default curve: constant zero of degree 0.
  const BezierType zero;
  VERIFY_IS_EQUAL(zero.degree(), Index(0));
  VERIFY_IS_EQUAL(zero(Scalar(0.3)).matrix().norm(), Scalar(0));
  const Bezier<Scalar, BezierType::Dimension, 3> zero3;
  VERIFY_IS_EQUAL(zero3.degree(), Index(3));
  VERIFY_IS_EQUAL(zero3.ctrls().matrix().norm(), Scalar(0));

  // End point interpolation.
  VERIFY_IS_APPROX(bezier(Scalar(0)), PointType(bezier.ctrls().col(0)));
  VERIFY_IS_APPROX(bezier(Scalar(1)), PointType(bezier.ctrls().col(degree)));

  for (int k = 0; k < 10; ++k) {
    const Scalar u = internal::random<Scalar>(Scalar(0), Scalar(1));

    // Bernstein basis: non-negative partition of unity matching the closed form.
    const BasisVectorType N = bezier.basisFunctions(u);
    VERIFY_IS_EQUAL(N.size(), degree + 1);
    VERIFY((N >= Scalar(0)).all());
    VERIFY_IS_APPROX(N.sum(), Scalar(1));
    for (Index j = 0; j <= degree; ++j) {
      Scalar binom(1);
      for (Index i = 0; i < j; ++i) binom = binom * Scalar(degree - i) / Scalar(i + 1);
      const Scalar expected = binom * std::pow(u, Scalar(j)) * std::pow(Scalar(1) - u, Scalar(degree - j));
      VERIFY(numext::abs(N(j) - expected) <= test_precision<Scalar>());
    }

    // Evaluation against de Casteljau.
    VERIFY_IS_APPROX(bezier(u), de_casteljau(bezier, u));
  }
}

template <typename BezierType>
void check_derivatives() {
  using Scalar = typename BezierType::Scalar;
  using BasisVectorType = typename BezierType::BasisVectorType;
  using DerivativeType = typename BezierType::DerivativeType;
  using ControlPointVectorType = typename BezierType::ControlPointVectorType;
  using BasisDerivativeType = typename BezierType::BasisDerivativeType;

  const Index degree = internal::random<Index>(0, 10);
  const BezierType bezier = random_bezier<BezierType>(degree);
  const Scalar u = internal::random<Scalar>(Scalar(0.1), Scalar(0.9));
  const Scalar h = Scalar(1e-6);

  // Basis derivatives sum to zero and match central differences.
  const BasisVectorType dN = bezier.basisFunctionDerivatives(u);
  VERIFY(numext::abs(dN.sum()) <= test_precision<Scalar>() * Scalar(degree + 1));
  const BasisVectorType fdN = (bezier.basisFunctions(u + h) - bezier.basisFunctions(u - h)) / (Scalar(2) * h);
  VERIFY((dN - fdN).abs().maxCoeff() <= Scalar(1e-6) * numext::maxi(Scalar(1), dN.abs().maxCoeff()));

  const Index order = degree + 2;
  const DerivativeType der = bezier.derivatives(u, order);
  VERIFY_IS_EQUAL(der.rows(), Index(BezierType::Dimension));
  VERIFY_IS_EQUAL(der.cols(), order + 1);
  VERIFY_IS_APPROX(der.col(0).matrix(), bezier(u).matrix());

  // First derivative from the basis derivatives.
  VERIFY_IS_APPROX(der.col(1).matrix(), bezier.ctrls().matrix() * dN.matrix().transpose());

  // Each derivative against central differences of the previous one.
  for (Index k = 1; k <= degree; ++k) {
    const DerivativeType dp = bezier.derivatives(u + h, k - 1), dm = bezier.derivatives(u - h, k - 1);
    const Array<Scalar, BezierType::Dimension, 1> fd = (dp.col(k - 1) - dm.col(k - 1)) / (Scalar(2) * h);
    VERIFY((der.col(k) - fd).abs().maxCoeff() <= Scalar(1e-5) * numext::maxi(Scalar(1), der.col(k).abs().maxCoeff()));
  }

  // Derivatives of order higher than the degree vanish.
  VERIFY_IS_EQUAL(der.col(degree + 1).matrix().norm(), Scalar(0));
  VERIFY_IS_EQUAL(der.col(degree + 2).matrix().norm(), Scalar(0));

  // Table of basis derivatives through order: row k against the control-point differences of derivatives().
  const BasisDerivativeType table = bezier.basisFunctionDerivatives(u, order);
  VERIFY_IS_EQUAL(table.rows(), order + 1);
  VERIFY_IS_EQUAL(table.cols(), degree + 1);
  VERIFY_IS_APPROX(table.row(0).matrix(), bezier.basisFunctions(u).matrix());
  if (degree > 0) VERIFY_IS_APPROX(table.row(1).matrix(), dN.matrix());
  for (Index k = 0; k <= degree; ++k) {
    const Array<Scalar, BezierType::Dimension, 1> fromTable =
        (bezier.ctrls().matrix() * table.row(k).matrix().transpose()).array();
    VERIFY((fromTable - der.col(k)).abs().maxCoeff() <=
           test_precision<Scalar>() * numext::maxi(Scalar(1), der.col(k).abs().maxCoeff()));
    if (k > 0)
      VERIFY(numext::abs(table.row(k).sum()) <=
             test_precision<Scalar>() * numext::maxi(Scalar(1), table.row(k).abs().maxCoeff()));
  }
  VERIFY_IS_EQUAL(table.row(degree + 1).matrix().norm(), Scalar(0));
  VERIFY_IS_EQUAL(table.row(degree + 2).matrix().norm(), Scalar(0));
  // order < degree skips the rows k > order of the recurrence (taken whenever degree > 0).
  const Index low = degree / 2;
  const BasisDerivativeType lowTable = bezier.basisFunctionDerivatives(u, low);
  VERIFY_IS_EQUAL(lowTable.rows(), low + 1);
  VERIFY_IS_APPROX(lowTable.matrix(), table.topRows(low + 1).matrix());

  // Fixed degree curves agree with dynamic ones.
  const ControlPointVectorType c = ControlPointVectorType::Random(BezierType::Dimension, 4);
  const Bezier<Scalar, BezierType::Dimension, 3> fixed(c);
  const BezierType dynamic(c);
  VERIFY_IS_EQUAL(fixed.degree(), Index(3));
  VERIFY_IS_APPROX(fixed(u), dynamic(u));
  VERIFY_IS_APPROX(fixed.derivatives(u, 2).matrix(), dynamic.derivatives(u, 2).matrix());
  VERIFY_IS_APPROX(fixed.basisFunctionDerivatives(u, 5).matrix(), dynamic.basisFunctionDerivatives(u, 5).matrix());
}

template <typename ArrayA, typename ArrayB>
bool split_close(const ArrayA& a, const ArrayB& b) {
  using Scalar = typename ArrayA::Scalar;
  return (a - b).abs().maxCoeff() <= test_precision<Scalar>() * numext::maxi(Scalar(1), b.abs().maxCoeff());
}

template <typename BezierType>
void check_split() {
  using Scalar = typename BezierType::Scalar;
  using ControlPointVectorType = typename BezierType::ControlPointVectorType;

  const Index degree = internal::random<Index>(0, 10);
  const BezierType bezier = random_bezier<BezierType>(degree);
  const ControlPointVectorType& P = bezier.ctrls();

  const Scalar params[] = {internal::random<Scalar>(Scalar(0.05), Scalar(0.95)), Scalar(0), Scalar(1)};
  for (const Scalar u : params) {
    BezierType left, right;
    bezier.split(u, left, right);
    VERIFY_IS_EQUAL(left.degree(), degree);
    VERIFY_IS_EQUAL(right.degree(), degree);

    // End control points are copied, and the halves meet at C(u).
    VERIFY_IS_EQUAL(left.ctrls().col(0).matrix(), P.col(0).matrix());
    VERIFY_IS_EQUAL(right.ctrls().col(degree).matrix(), P.col(degree).matrix());
    VERIFY(split_close(left.ctrls().col(degree), bezier(u)));
    VERIFY(split_close(right.ctrls().col(0), bezier(u)));

    // L(s) = C(u s), R(s) = C(u + (1-u) s), and their derivatives follow the chain rule.
    for (int i = 0; i < 5; ++i) {
      const Scalar s = internal::random<Scalar>(Scalar(0), Scalar(1));
      const Scalar ul = u * s, ur = u + (Scalar(1) - u) * s;
      VERIFY(split_close(left(s), de_casteljau(bezier, ul)));
      VERIFY(split_close(right(s), de_casteljau(bezier, ur)));
      VERIFY(split_close(left.derivatives(s, 1).col(1), u * bezier.derivatives(ul, 1).col(1)));
      VERIFY(split_close(right.derivatives(s, 1).col(1), (Scalar(1) - u) * bezier.derivatives(ur, 1).col(1)));
    }

    // One-sided variants give the same halves in place.
    BezierType keptLeft = bezier, keptRight = bezier;
    keptLeft.keepLeft(u);
    keptRight.keepRight(u);
    VERIFY(split_close(keptLeft.ctrls(), left.ctrls()));
    VERIFY(split_close(keptRight.ctrls(), right.ctrls()));

    // The output may alias the curve being split.
    BezierType aliasLeft = bezier, otherRight;
    aliasLeft.split(u, aliasLeft, otherRight);
    VERIFY(split_close(aliasLeft.ctrls(), left.ctrls()));
    VERIFY(split_close(otherRight.ctrls(), right.ctrls()));
    BezierType aliasRight = bezier, otherLeft;
    aliasRight.split(u, otherLeft, aliasRight);
    VERIFY(split_close(otherLeft.ctrls(), left.ctrls()));
    VERIFY(split_close(aliasRight.ctrls(), right.ctrls()));
  }

  // Fixed degree curves agree with dynamic ones.
  const Scalar u = internal::random<Scalar>(Scalar(0.05), Scalar(0.95));
  const ControlPointVectorType c = ControlPointVectorType::Random(BezierType::Dimension, 4);
  using FixedBezier = Bezier<Scalar, BezierType::Dimension, 3>;
  const FixedBezier fixed(c);
  FixedBezier fixedLeft, fixedRight;
  fixed.split(u, fixedLeft, fixedRight);
  BezierType dynamicLeft, dynamicRight;
  BezierType(c).split(u, dynamicLeft, dynamicRight);
  VERIFY(split_close(fixedLeft.ctrls(), dynamicLeft.ctrls()));
  VERIFY(split_close(fixedRight.ctrls(), dynamicRight.ctrls()));
  FixedBezier fixedKept = fixed;
  fixedKept.keepLeft(u);
  VERIFY(split_close(fixedKept.ctrls(), dynamicLeft.ctrls()));
}

template <typename BezierType>
void check_chord_lengths() {
  using Scalar = typename BezierType::Scalar;
  using ParameterVectorType = typename BezierType::ParameterVectorType;
  using PointArrayType = Array<Scalar, BezierType::Dimension, Dynamic>;

  const Index n = internal::random<Index>(2, 30);
  const PointArrayType pts = PointArrayType::Random(BezierType::Dimension, n);
  ParameterVectorType params;
  BezierFitting<BezierType>::ChordLengths(pts, params);
  VERIFY_IS_EQUAL(params.size(), n);
  VERIFY_IS_EQUAL(params(0), Scalar(0));
  VERIFY_IS_EQUAL(params(n - 1), Scalar(1));
  VERIFY((params.tail(n - 1) >= params.head(n - 1)).all());

  // Coinciding points fall back to uniform parameters.
  const PointArrayType same = pts.col(0).replicate(1, n);
  BezierFitting<BezierType>::ChordLengths(same, params);
  VERIFY_IS_APPROX(params.matrix(), ParameterVectorType::LinSpaced(n, Scalar(0), Scalar(1)).matrix());

  // Chord-length parameters are scale invariant, also where squaring the coordinate differences overflows or
  // underflows.
  using std::sqrt;
  const Scalar scales[] = {Scalar(1), Scalar(16) * sqrt(NumTraits<Scalar>::highest()),
                           (std::numeric_limits<Scalar>::min)() * Scalar(16)};
  PointArrayType collinear = PointArrayType::Zero(BezierType::Dimension, 3);
  collinear(0, 1) = Scalar(1);
  collinear(0, 2) = Scalar(3);
  for (const Scalar scale : scales) {
    BezierFitting<BezierType>::ChordLengths((scale * collinear).eval(), params);
    VERIFY_IS_EQUAL(params(0), Scalar(0));
    VERIFY_IS_APPROX(params(1), Scalar(1) / Scalar(3));
    VERIFY_IS_EQUAL(params(2), Scalar(1));
  }

  // A single point is the minimum for a degree-0 fit.
  const PointArrayType single = pts.col(0);
  BezierFitting<BezierType>::ChordLengths(single, params);
  VERIFY_IS_EQUAL(params.size(), 1);
  VERIFY_IS_EQUAL(params(0), Scalar(0));
  VERIFY_IS_APPROX(BezierFitting<BezierType>::Fit(single, 0).ctrls(), single);
  VERIFY_IS_APPROX(BezierLsqFitting<BezierType>::Fit(single, 0).ctrls(), single);
}

template <typename BezierType>
void check_fitting() {
  using Scalar = typename BezierType::Scalar;
  using ParameterVectorType = typename BezierType::ParameterVectorType;
  using PointArrayType = Array<Scalar, BezierType::Dimension, Dynamic>;

  // Degree n-1: the curve interpolates the points.
  {
    const Index n = internal::random<Index>(2, 7);
    const PointArrayType pts = PointArrayType::Random(BezierType::Dimension, n);
    ParameterVectorType params;
    BezierFitting<BezierType>::ChordLengths(pts, params);
    const BezierType bezier = BezierFitting<BezierType>::Fit(pts, n - 1);
    VERIFY_IS_EQUAL(bezier.degree(), n - 1);
    for (Index i = 0; i < n; ++i) VERIFY_IS_APPROX(bezier(params(i)).matrix(), pts.col(i).matrix());
  }

  // Points sampled from a curve are reproduced exactly with their parameters.
  {
    const Index degree = internal::random<Index>(1, 5);
    const BezierType ref = random_bezier<BezierType>(degree);
    const Index n = 4 * (degree + 1);
    const ParameterVectorType params = ParameterVectorType::LinSpaced(n, Scalar(0), Scalar(1));
    PointArrayType pts(BezierType::Dimension, n);
    for (Index i = 0; i < n; ++i) pts.col(i) = ref(params(i));
    const BezierType bezier = BezierFitting<BezierType>::Fit(pts, degree, params);
    VERIFY_IS_APPROX(bezier.ctrls().matrix(), ref.ctrls().matrix());
  }
}

template <typename BezierType>
void check_lsq_jacobian() {
  using Scalar = typename BezierType::Scalar;
  using ParameterVectorType = typename BezierType::ParameterVectorType;
  using LsqFitting = BezierLsqFitting<BezierType>;
  using VectorType = typename LsqFitting::VectorType;
  using MatrixType = typename LsqFitting::MatrixType;
  using PointArrayType = Array<Scalar, BezierType::Dimension, Dynamic>;

  const Index degree = internal::random<Index>(1, 5);
  const Index n = degree + 1 + internal::random<Index>(1, 10);
  const PointArrayType pts = PointArrayType::Random(BezierType::Dimension, n);
  ParameterVectorType params;
  BezierFitting<BezierType>::ChordLengths(pts, params);

  VectorType r, rp, rm;
  MatrixType J, dummy;
  LsqFitting::ResidualAndJacobian(pts, degree, params, r, J);
  VERIFY_IS_EQUAL(J.rows(), BezierType::Dimension * n);
  VERIFY_IS_EQUAL(J.cols(), n);
  VERIFY_IS_APPROX(r.squaredNorm(), LsqFitting::SquaredResidual(pts, degree, params));

  // The residual is the linear fit error.
  const BezierType bezier = BezierFitting<BezierType>::Fit(pts, degree, params);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < BezierType::Dimension; ++j)
      VERIFY(numext::abs(r(j * n + i) - (pts(j, i) - bezier(params(i))(j))) <= test_precision<Scalar>());

  // Jacobian against central differences.
  const Scalar h = Scalar(1e-6);
  for (Index i = 0; i < n; ++i) {
    ParameterVectorType tp = params, tm = params;
    tp(i) += h;
    tm(i) -= h;
    LsqFitting::ResidualAndJacobian(pts, degree, tp, rp, dummy);
    LsqFitting::ResidualAndJacobian(pts, degree, tm, rm, dummy);
    const VectorType fd = (rp - rm) / (Scalar(2) * h);
    VERIFY((J.col(i) - fd).cwiseAbs().maxCoeff() <=
           Scalar(1e-5) * numext::maxi(Scalar(1), J.col(i).cwiseAbs().maxCoeff()));
  }
}

// Samples a curve at warped (hence non chord-length) parameters.
template <typename BezierType>
Array<typename BezierType::Scalar, BezierType::Dimension, Dynamic> sample_warped(
    const BezierType& ref, Index n, typename BezierType::ParameterVectorType& exact) {
  using Scalar = typename BezierType::Scalar;
  const typename BezierType::ParameterVectorType t =
      BezierType::ParameterVectorType::LinSpaced(n, Scalar(0), Scalar(1));
  exact = t + Scalar(0.5) * t * (Scalar(1) - t);
  Array<Scalar, BezierType::Dimension, Dynamic> pts(BezierType::Dimension, n);
  for (Index i = 0; i < n; ++i) pts.col(i) = ref(exact(i));
  return pts;
}

// Exact recovery of a known curve and of its parameters.
void check_lsq_recovery() {
  Matrix<double, 2, 4> ctrls;
  ctrls << 0., 1. / 3., 2. / 3., 1., 0., 1., -0.5, 0.3;
  const Bezier2d ref(ctrls);
  Bezier2d::ParameterVectorType exact, params;
  const Array<double, 2, Dynamic> pts = sample_warped(ref, 30, exact);

  BezierFitting<Bezier2d>::ChordLengths(pts, params);
  VERIFY(BezierLsqFitting<Bezier2d>::SquaredResidual(pts, 3, params) > 1e-6);
  const Bezier2d bezier = BezierLsqFitting<Bezier2d>::Fit(pts, 3, params);
  VERIFY_IS_APPROX(params.matrix(), exact.matrix());
  VERIFY_IS_APPROX(bezier.ctrls().matrix(), ref.ctrls().matrix());

  // The overload starting from chord lengths gives the same curve.
  VERIFY_IS_APPROX(BezierLsqFitting<Bezier2d>::Fit(pts, 3).ctrls().matrix(), ref.ctrls().matrix());

  // Coordinates whose squares underflow or overflow: same parameters, scaled curve.
  for (const double s : {1e-200, 1e200}) {
    const Array<double, 2, Dynamic> scaled = s * pts;
    BezierFitting<Bezier2d>::ChordLengths(scaled, params);
    const Bezier2d fitted = BezierLsqFitting<Bezier2d>::Fit(scaled, 3, params);
    VERIFY_IS_APPROX(params.matrix(), exact.matrix());
    VERIFY_IS_APPROX(fitted.ctrls().matrix(), (s * ref.ctrls()).matrix());
  }
}

// sum_i ||C(t_i) - x_i||^2, evaluated on the returned curve rather than through the basis matrix of the parameters.
template <typename BezierType, typename PointArrayType>
typename BezierType::Scalar curve_squared_residual(const BezierType& bezier,
                                                   const typename BezierType::ParameterVectorType& params,
                                                   const PointArrayType& pts) {
  typename BezierType::Scalar sum(0);
  for (Index i = 0; i < pts.cols(); ++i) sum += (bezier(params(i)) - pts.col(i)).matrix().squaredNorm();
  return sum;
}

// From chord lengths, the line search used to accept t = (0, 0, 1 - 7.8e-16, 1): three distinct values, but a
// numerically rank-deficient basis matrix, from which the middle control point came out as (11.11, -6.4e13).
void check_lsq_near_coalescent() {
  using ParameterVectorType = Bezier2d::ParameterVectorType;
  Array<double, 2, 4> pts;
  pts << 10., 10., 11., 11., 10., 10.1, 9.9, 10.;
  ParameterVectorType chord, params;
  BezierFitting<Bezier2d>::ChordLengths(pts, chord);
  const double linear = curve_squared_residual(BezierFitting<Bezier2d>::Fit(pts, 2, chord), chord, pts);
  params = chord;
  const Bezier2d bezier = BezierLsqFitting<Bezier2d>::Fit(pts, 2, params);
  VERIFY(bezier.ctrls().allFinite());
  VERIFY(((bezier.ctrls() - 10.5).abs() <= 1.).all());
  VERIFY(curve_squared_residual(bezier, params, pts) <= linear);
}

// At high degree the smallest pivot of the basis matrix is below sqrt(eps) in float for the chord lengths themselves,
// and at degree 20 the matrix is numerically rank deficient: the line search must not reject every trial for that,
// which left the parameters unchanged from about degree 14 on.
void check_lsq_high_degree_float() {
  const Index n = 60;
  Array<float, 2, Dynamic> pts(2, n);
  for (Index i = 0; i < n; ++i) {
    const double angle = 4. * double(i) / double(n - 1);
    pts.col(i) << float(std::cos(angle) + 0.02 * std::sin(7. * double(i))),
        float(std::sin(angle) + 0.02 * std::cos(5. * double(i)));
  }
  Bezier2f::ParameterVectorType chord;
  BezierFitting<Bezier2f>::ChordLengths(pts, chord);
  for (Index degree : {14, 16, 20}) {
    Bezier2f::ParameterVectorType params = chord;
    const Bezier2f bezier = BezierLsqFitting<Bezier2f>::Fit(pts, degree, params);
    const float linear = curve_squared_residual(BezierFitting<Bezier2f>::Fit(pts, degree, chord), chord, pts);
    VERIFY(bezier.ctrls().allFinite());
    VERIFY(curve_squared_residual(bezier, params, pts) <= 0.75f * linear);
  }
}

// Shifting the data far from the origin must not change the fit beyond the rounding of the shifted data,
// delta = shift * eps relative to the extent. Without centering, the parameters moved by up to 0.05 (more than 50 delta
// in a third of the cases); with it, by at most 9e-6 (4 delta) over 2000 cases, and the residual by at most 9e-5.
void check_lsq_far_from_origin() {
  using ParameterVectorType = Bezier2d::ParameterVectorType;
  const Index n = 30;
  const double shift = 1e10;
  const double delta = shift * NumTraits<double>::epsilon();
  Array<double, 2, Dynamic> pts(2, n);
  for (Index i = 0; i < n; ++i) {
    const double angle = EIGEN_PI * double(i) / double(n - 1);
    pts.col(i) << std::cos(angle), std::sin(angle);
  }
  pts += 0.05 * Array<double, 2, Dynamic>::Random(2, n);
  const Array<double, 2, Dynamic> shifted = pts + shift;

  ParameterVectorType chord, params, shiftedParams;
  BezierFitting<Bezier2d>::ChordLengths(pts, chord);
  params = chord;
  shiftedParams = chord;
  const Bezier2d bezier = BezierLsqFitting<Bezier2d>::Fit(pts, 3, params);
  const Bezier2d shiftedBezier = BezierLsqFitting<Bezier2d>::Fit(shifted, 3, shiftedParams);
  VERIFY((shiftedParams - params).abs().maxCoeff() <= 50 * delta);
  const double residual = curve_squared_residual(bezier, params, pts);
  VERIFY(curve_squared_residual(shiftedBezier, shiftedParams, shifted) <= (1 + 500 * delta) * residual);
}

template <typename BezierType>
void check_lsq_fitting() {
  using Scalar = typename BezierType::Scalar;
  using ParameterVectorType = typename BezierType::ParameterVectorType;
  using ControlPointVectorType = typename BezierType::ControlPointVectorType;
  using LsqFitting = BezierLsqFitting<BezierType>;
  using PointArrayType = Array<Scalar, BezierType::Dimension, Dynamic>;
  const bool isDouble = NumTraits<Scalar>::epsilon() < Scalar(1e-10);

  // Points sampled from a random curve at non chord-length parameters. The problem is non-convex and
  // ill-conditioned in flat valleys, so only the fit quality is checked. The reference curve is a graph over
  // its first coordinate (no cusps nor near self-intersections) so that chord lengths start in the right basin.
  const Index degree = internal::random<Index>(2, 3);
  ControlPointVectorType ctrls = ControlPointVectorType::Random(BezierType::Dimension, degree + 1);
  ctrls.row(0) = ParameterVectorType::LinSpaced(degree + 1, Scalar(0), Scalar(1));
  const BezierType ref(ctrls);
  const Index n = 30;
  ParameterVectorType exact, params;
  const PointArrayType pts = sample_warped(ref, n, exact);

  BezierFitting<BezierType>::ChordLengths(pts, params);
  const ParameterVectorType chord = params;
  const Scalar initial = LsqFitting::SquaredResidual(pts, degree, params);
  const BezierType bezier = LsqFitting::Fit(pts, degree, params);
  const Scalar final_residual = LsqFitting::SquaredResidual(pts, degree, params);

  VERIFY_IS_EQUAL(bezier.degree(), degree);
  // Each residual carries a rounding error of order eps ||x_i||, hence the absolute slack on the sums of squares.
  Scalar slack = Scalar(4 * n) * NumTraits<Scalar>::epsilon() * pts.matrix().squaredNorm();
  VERIFY(final_residual <= initial + slack);
  // SquaredResidual cannot see control points blown up by a near rank-deficient basis matrix; the returned curve
  // must fit at least as well as the linear fit at chord lengths.
  const Scalar linear = curve_squared_residual(BezierFitting<BezierType>::Fit(pts, degree, chord), chord, pts);
  VERIFY(curve_squared_residual(bezier, params, pts) <= linear + slack);
  VERIFY_IS_EQUAL(params(0), Scalar(0));
  VERIFY_IS_EQUAL(params(n - 1), Scalar(1));
  VERIFY((params >= Scalar(0)).all() && (params <= Scalar(1)).all());
  VERIFY((params.tail(n - 1) >= params.head(n - 1)).all());
  if (isDouble) {
    VERIFY(final_residual <= Scalar(1e-6) * initial);
    for (Index i = 0; i < n; ++i) VERIFY((bezier(params(i)) - pts.col(i)).matrix().norm() <= Scalar(1e-3));
  }

  // With degree n-1 the points are interpolated whatever the parameters: nothing to optimize.
  BezierFitting<BezierType>::ChordLengths(pts.leftCols(4), params);
  const ParameterVectorType before = params;
  LsqFitting::Fit(pts.leftCols(4), 3, params);
  VERIFY((params == before).all());
}

// The structured Gauss-Newton step matches the dense least-squares step within the perturbation bound of the
// least-squares problem, which both satisfy:
//   ||ds|| <= c eps (kappa (||s|| + ||x|| / ||J_F||) + kappa^2 ||r|| / ||J_F||),   kappa = ||J_F|| / sigma_min(J_F).
// The ||x|| term is not in the theorem: r = x - A c carries a rounding error of order eps ||x|| however small r is, which
// moves the step by up to eps ||x|| / sigma_min(J_F). Without it, the bound vanishes with s and r on nearly collinear
// points.
// \sa G. H. Golub and C. F. Van Loan, Matrix Computations (4th ed.), 2013, Theorem 5.3.1.
template <typename BezierType>
void check_lsq_step() {
  using Scalar = typename BezierType::Scalar;
  using ParameterVectorType = typename BezierType::ParameterVectorType;
  using PointArrayType = Array<Scalar, BezierType::Dimension, Dynamic>;
  using LsqFitting = BezierLsqFitting<BezierType>;
  using VectorType = typename LsqFitting::VectorType;
  using MatrixType = typename LsqFitting::MatrixType;
  const auto checkStep = [](const PointArrayType& pts, Index degree) {
    const Scalar c(32);
    const Index n = pts.cols();
    ParameterVectorType params;
    BezierFitting<BezierType>::ChordLengths(pts, params);
    VectorType r, step;
    MatrixType J;
    LsqFitting::ResidualAndJacobian(pts, degree, params, r, J);
    const MatrixType JF = J.middleCols(1, n - 2);
    const VectorType denseStep = -CompleteOrthogonalDecomposition<MatrixType>(JF).solve(r);
    const bool structured = LsqFitting::GaussNewtonStep(pts, degree, params, step);
    VERIFY_IS_EQUAL(step.size(), n - 2);
    if (!structured) {
      VERIFY_IS_EQUAL(step, denseStep);
    } else {
      const VectorType sv = JacobiSVD<MatrixType>(JF).singularValues();
      const Scalar kappa = sv(0) / sv(sv.size() - 1);
      const Scalar s = denseStep.norm();
      VERIFY((step - denseStep).norm() <=
             c * NumTraits<Scalar>::epsilon() *
                 (kappa * (s + pts.matrix().norm() / sv(0)) + kappa * kappa * r.norm() / sv(0)));
    }
    return structured;
  };

  const Index degree = internal::random<Index>(1, 5);
  checkStep(PointArrayType::Random(BezierType::Dimension, degree + 2 + internal::random<Index>(0, 40)), degree);

  // A noisy cubic must take the structured path (the dense fallback alone would also pass the bound). The first
  // coordinate is t itself, so the curve speed never vanishes.
  const Index n = 60;
  typename BezierType::ControlPointVectorType ctrls = random_bezier<BezierType>(3).ctrls();
  ctrls.row(0) = ParameterVectorType::LinSpaced(4, Scalar(0), Scalar(1));
  ParameterVectorType exact;
  PointArrayType noisy = sample_warped(BezierType(ctrls), n, exact);
  for (Index i = 0; i < n; ++i)
    noisy.col(i) += Scalar(0.01) * numext::sin(Scalar(7 * i)) * PointArrayType::Ones(BezierType::Dimension, 1);
  VERIFY(checkStep(noisy, 3));

  // A symmetric degree-1 fit has zero slope, so Delta = 0: the dense minimum-norm step must be returned. Here
  // n - 2 >= 2dm, so that the dense step is not already taken for the size of the problem.
  PointArrayType flat = PointArrayType::Zero(BezierType::Dimension, 15);
  for (Index i = 1; i < flat.cols(); i += 2) flat(0, i) = Scalar(1);
  VERIFY(!checkStep(flat, 1));
}

// rcond of the core matrix falls like 1 / n, so a limit growing with n sends float to the dense O(d n^3) step. The
// curve is fixed because random ones can be too ill-conditioned for float: here rcond is 6.6 times the limit
// core.rows() * eps, and 0.32 times n * eps. The reference is the dense step in double at the same points and
// parameters, within the bound of check_lsq_step().
void check_lsq_step_float() {
  const Index n = 500;
  const Index degree = 5;
  Matrix<double, 2, 4> ctrls;
  ctrls << 0., 1. / 3., 2. / 3., 1., 1., -0.25, -0.95, 0.5;
  const Bezier2d ref(ctrls);
  Array<double, 2, Dynamic> samples(2, n);
  for (Index i = 0; i < n; ++i) {
    const double u = double(i) / double(n - 1);
    samples.col(i) = ref(u * u * (3. - 2. * u)) + 0.01 * std::sin(double(13 * i));
  }
  const Array<float, 2, Dynamic> pts = samples.cast<float>();
  Bezier2f::ParameterVectorType params;
  BezierFitting<Bezier2f>::ChordLengths(pts, params);
  VectorXf step;
  VERIFY(BezierLsqFitting<Bezier2f>::GaussNewtonStep(pts, degree, params, step));
  VERIFY_IS_EQUAL(step.size(), n - 2);

  const Array<double, 2, Dynamic> exactPts = pts.cast<double>();
  VectorXd r;
  MatrixXd J;
  BezierLsqFitting<Bezier2d>::ResidualAndJacobian(exactPts, degree, params.cast<double>(), r, J);
  const MatrixXd JF = J.middleCols(1, n - 2);
  const VectorXd reference = -CompleteOrthogonalDecomposition<MatrixXd>(JF).solve(r);
  const VectorXd ev = SelfAdjointEigenSolver<MatrixXd>(JF.transpose() * JF, EigenvaluesOnly).eigenvalues();
  const double sigmaMax = std::sqrt(ev(n - 3));
  const double kappa = std::sqrt(ev(n - 3) / ev(0));
  const double eps = double(NumTraits<float>::epsilon());
  VERIFY((step.cast<double>() - reference).norm() <=
         32 * eps *
             (kappa * (reference.norm() + exactPts.matrix().norm() / sigmaMax) + kappa * kappa * r.norm() / sigmaMax));
}

// Near convergence the step goes to zero but the residual does not, and the refinement stagnates at the rounding level
// of the residual: this must not be taken for a divergence, which costs a dense O(d n^3) step.
void check_lsq_step_near_convergence() {
  const Index n = 200;
  Array<double, 2, Dynamic> pts(2, n);
  for (Index i = 0; i < n; ++i) {
    const double u = double(i) / double(n - 1);
    pts.col(i) << 3. * u + 1e-3 * std::sin(7. * double(i * i)), 4. * u + 1e-3 * std::cos(5. * double(i * i));
  }
  Bezier2d::ParameterVectorType params;
  BezierFitting<Bezier2d>::ChordLengths(pts, params);
  VectorXd step;
  for (int k = 0; k < 4; ++k) {
    VERIFY(BezierLsqFitting<Bezier2d>::GaussNewtonStep(pts, 1, params, step));
    BezierLsqFitting<Bezier2d>::Fit(pts, 1, params, 1, 0.);
  }
  VERIFY(step.norm() <= 1e-12);
}

// Fewer than degree+1 distinct parameters make A(t) rank deficient; Fit must reinitialize them.
template <typename BezierType>
void check_lsq_repeated_parameters() {
  using Scalar = typename BezierType::Scalar;
  using ParameterVectorType = typename BezierType::ParameterVectorType;
  using PointArrayType = Array<Scalar, BezierType::Dimension, Dynamic>;
  using LsqFitting = BezierLsqFitting<BezierType>;
  const Scalar tol = test_precision<Scalar>();
  const auto num_distinct = [](ParameterVectorType t) {
    std::sort(t.data(), t.data() + t.size());
    return Index(std::unique(t.data(), t.data() + t.size()) - t.data());
  };
  const auto interpolates = [tol](const BezierType& bezier, const ParameterVectorType& t, const PointArrayType& pts) {
    for (Index i = 0; i < pts.cols(); ++i)
      if (!((bezier(t(i)) - pts.col(i)).matrix().norm() <= tol)) return false;
    return true;
  };

  // n == degree+1 with a repeated parameter: the given parameters cannot interpolate.
  PointArrayType pts = PointArrayType::Zero(BezierType::Dimension, 3);
  pts.row(0) << Scalar(0), Scalar(1), Scalar(2);
  pts.row(1) << Scalar(0), Scalar(1), Scalar(0);
  ParameterVectorType params(3);
  params << Scalar(0), Scalar(0), Scalar(1);
  VERIFY(LsqFitting::SquaredResidual(pts, 2, params) > Scalar(0.5));
  BezierType bezier = LsqFitting::Fit(pts, 2, params);
  VERIFY_IS_EQUAL(params(0), Scalar(0));
  VERIFY_IS_EQUAL(params(2), Scalar(1));
  VERIFY_IS_EQUAL(num_distinct(params), 3);
  VERIFY(LsqFitting::SquaredResidual(pts, 2, params) <= tol * pts.matrix().squaredNorm());
  VERIFY(interpolates(bezier, params, pts));

  // Coinciding consecutive points give repeated chord-length parameters in the default overload.
  pts.col(1) = pts.col(0);
  BezierFitting<BezierType>::ChordLengths(pts, params);
  VERIFY_IS_EQUAL(num_distinct(params), 2);
  bezier = LsqFitting::Fit(pts, 2);
  params << Scalar(0), Scalar(0.5), Scalar(1);  // the uniform fallback
  VERIFY(interpolates(bezier, params, pts));

  // n > degree+1, starting from a single interior value: the residual must still decrease.
  const Index n = 6;
  PointArrayType samples = PointArrayType::Zero(BezierType::Dimension, n);
  samples.row(0) = ParameterVectorType::LinSpaced(n, Scalar(0), Scalar(2)).transpose();
  samples.row(1) = samples.row(0) * (Scalar(2) - samples.row(0));
  ParameterVectorType repeated = ParameterVectorType::Zero(n);
  repeated(n - 1) = Scalar(1);
  const Scalar initial = LsqFitting::SquaredResidual(samples, 2, repeated);
  bezier = LsqFitting::Fit(samples, 2, repeated);
  VERIFY(bezier.ctrls().allFinite());
  VERIFY_IS_EQUAL(repeated(0), Scalar(0));
  VERIFY_IS_EQUAL(repeated(n - 1), Scalar(1));
  VERIFY(LsqFitting::SquaredResidual(samples, 2, repeated) < initial);
}

// The parameters of ordered points stay ordered. On these collinear points the unconstrained optimum of a
// degree-1 fit from chord lengths (0, 0.4, 0.6, 1) is the orthogonal projection (0, 2/3, 1/3, 1).
template <typename BezierType>
void check_lsq_parameter_order() {
  using Scalar = typename BezierType::Scalar;
  using ParameterVectorType = typename BezierType::ParameterVectorType;
  using PointArrayType = Array<Scalar, BezierType::Dimension, Dynamic>;
  using LsqFitting = BezierLsqFitting<BezierType>;
  const auto nondecreasing = [](const ParameterVectorType& t) {
    return (t.tail(t.size() - 1) >= t.head(t.size() - 1)).all();
  };

  PointArrayType pts = PointArrayType::Zero(BezierType::Dimension, 4);
  pts.row(0) << Scalar(0), Scalar(2), Scalar(1), Scalar(3);
  ParameterVectorType params;
  BezierFitting<BezierType>::ChordLengths(pts, params);
  VERIFY(nondecreasing(params));
  const Scalar initial = LsqFitting::SquaredResidual(pts, 1, params);
  LsqFitting::Fit(pts, 1, params);
  VERIFY_IS_EQUAL(params(0), Scalar(0));
  VERIFY_IS_EQUAL(params(3), Scalar(1));
  VERIFY(nondecreasing(params));
  VERIFY(LsqFitting::SquaredResidual(pts, 1, params) <= initial);

  // Decreasing end parameters: the parameters stay nonincreasing.
  params << Scalar(1), Scalar(0.6), Scalar(0.4), Scalar(0);
  LsqFitting::Fit(pts, 1, params);
  VERIFY_IS_EQUAL(params(0), Scalar(1));
  VERIFY_IS_EQUAL(params(3), Scalar(0));
  VERIFY(nondecreasing(-params));

  // Out-of-order initial parameters are projected onto the ordered set.
  pts.row(0) << Scalar(0), Scalar(1), Scalar(2), Scalar(3);
  params << Scalar(0), Scalar(0.6), Scalar(0.4), Scalar(1);
  LsqFitting::Fit(pts, 1, params);
  VERIFY(nondecreasing(params));
}

// Noisy real-life data (a closed curve): the residual must decrease and the parameters stay in [0,1].
void check_lsq_fitting_data2d() {
  using ParameterVectorType = Bezier2d::ParameterVectorType;
  const MatrixXd points = sample_points2d();
  const Index n = points.cols();
  for (Index degree = 3; degree <= 9; degree += 3) {
    ParameterVectorType params;
    BezierFitting<Bezier2d>::ChordLengths(points, params);
    const double initial = BezierLsqFitting<Bezier2d>::SquaredResidual(points, degree, params);
    const Bezier2d bezier = BezierLsqFitting<Bezier2d>::Fit(points, degree, params);
    const double final_residual = BezierLsqFitting<Bezier2d>::SquaredResidual(points, degree, params);
    VERIFY_IS_EQUAL(bezier.degree(), degree);
    VERIFY(final_residual < initial);
    VERIFY((params >= 0.).all() && (params <= 1.).all());
    VERIFY((params.tail(n - 1) >= params.head(n - 1)).all());
    VERIFY_IS_EQUAL(params(0), 0.);
    VERIFY_IS_EQUAL(params(n - 1), 1.);
  }
}

// Heap-allocated fixed-degree curves must honor the alignment of their control point storage, also in C++14.
template <typename BezierType>
void check_aligned_new() {
  const auto is_aligned = [](const void* p) {
    const std::uintptr_t alignment = internal::traits<typename BezierType::ControlPointVectorType>::Alignment;
    return alignment == 0 || std::uintptr_t(p) % alignment == 0;
  };
  const int N = 10;
  for (int i = 0; i < 32; ++i) {
    BezierType* single = new BezierType;
    VERIFY(is_aligned(single->ctrls().data()));
    BezierType* many = new BezierType[N];
    for (int k = 0; k < N; ++k) VERIFY(is_aligned(many[k].ctrls().data()));
    BezierType* nothrow = new (std::nothrow) BezierType;
    VERIFY(nothrow != nullptr && is_aligned(nothrow->ctrls().data()));
    delete nothrow;
    delete[] many;
    delete single;
  }
}

template <typename BezierType>
void beziers_all() {
  CALL_SUBTEST(check_evaluation<BezierType>());
  CALL_SUBTEST(check_derivatives<BezierType>());
  CALL_SUBTEST(check_split<BezierType>());
  CALL_SUBTEST(check_chord_lengths<BezierType>());
  CALL_SUBTEST(check_fitting<BezierType>());
  CALL_SUBTEST(check_lsq_jacobian<BezierType>());
  CALL_SUBTEST(check_lsq_step<BezierType>());
  CALL_SUBTEST(check_lsq_fitting<BezierType>());
  CALL_SUBTEST(check_lsq_repeated_parameters<BezierType>());
  CALL_SUBTEST(check_lsq_parameter_order<BezierType>());
}

EIGEN_DECLARE_TEST(beziers) {
  CALL_SUBTEST(eval_reference_curves());
  CALL_SUBTEST(check_lsq_recovery());
  CALL_SUBTEST(check_lsq_near_coalescent());
  CALL_SUBTEST(check_lsq_high_degree_float());
  CALL_SUBTEST(check_lsq_step_float());
  CALL_SUBTEST(check_lsq_step_near_convergence());
  for (int i = 0; i < 10; ++i) CALL_SUBTEST(check_lsq_far_from_origin());
  CALL_SUBTEST(check_lsq_fitting_data2d());
  CALL_SUBTEST((check_aligned_new<Bezier<float, 2, 3> >()));
  CALL_SUBTEST((check_aligned_new<Bezier<double, 2, 3> >()));
  CALL_SUBTEST((check_aligned_new<Bezier<double, 3, 3> >()));
  CALL_SUBTEST(check_aligned_new<Bezier2d>());
  STATIC_CHECK(!Bezier2d::ControlPointVectorType::NeedsToAlign);
  for (int i = 0; i < g_repeat; ++i) {
    CALL_SUBTEST(beziers_all<Bezier2d>());
    CALL_SUBTEST(beziers_all<Bezier3d>());
    CALL_SUBTEST(check_evaluation<Bezier2f>());
    CALL_SUBTEST(check_chord_lengths<Bezier2f>());
    CALL_SUBTEST(check_fitting<Bezier3f>());
    CALL_SUBTEST(check_lsq_fitting<Bezier2f>());
    CALL_SUBTEST(check_lsq_repeated_parameters<Bezier2f>());
    CALL_SUBTEST(check_lsq_parameter_order<Bezier2f>());
  }
}
