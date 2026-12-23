// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2023-2024 Jacques Franc <jacquesfrancdev@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_BEZIER_LSQ_FITTING_H
#define EIGEN_BEZIER_LSQ_FITTING_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

#include "BezierFitting.h"
#include "Eigen/QR"

namespace Eigen {

/**
 * \ingroup Beziers_Module
 * \brief Non-linear least-squares fitting of a Bezier curve which also optimizes the point parameters.
 *
 * For fixed parameters \f$ t \f$ the optimal control points are given by a linear least-squares problem (see
 * BezierFitting), so the fitting error only depends on \f$ t \f$ through the residual
 * \f$ r(t) = (I - A(t)A(t)^+)\,x = P^\perp(t)\,x \f$, stacked over the coordinates. This (variable projection)
 * residual is minimized with a damped Gauss-Newton method. Its Jacobian is
 * \f[ \frac{\partial r}{\partial t} = -\left( P^\perp \mathrm{diag}(\Pi x) + \Pi^T \mathrm{diag}(P^\perp x) \right),
 *     \qquad \Pi = A'(t)\,A(t)^+ \f]
 * where \f$ A' \f$ holds the derivatives of the Bernstein basis functions. The first and last parameters are kept
 * fixed, and the parameters are kept monotone between them, so that the points are traversed in order: each trial
 * step is projected onto that ordered set (projected Gauss-Newton).
 *
 * The Gauss-Newton step is computed without forming the \f$ dn \times n \f$ Jacobian (see GaussNewtonStep()): for
 * \f$ n \f$ points of dimension \f$ d \f$ and \f$ m = p+1 \f$ control points, an iteration takes
 * \f$ O(n\,d^2 m^2 + d^3 m^3) \f$ time and \f$ O(n\,d\,m) \f$ memory. The dense Jacobian, \f$ O(d\,n^3) \f$ time and
 * \f$ O(d\,n^2) \f$ memory, is used for small problems, \f$ n - 2 < 2dm \f$, where it is cheaper, and as a fallback in
 * degenerate cases (rank-deficient basis matrix, zero curve speed at a parameter).
 *
 * The objective is not regularized: its minimizers can cluster the parameters, and on noisy or scattered data the
 * fitted curve can then leave the bounding box of the points by far. The linear fit of BezierFitting at chord-length
 * parameters does not optimize them and stays closer to the data; prefer it when such excursions matter more than the
 * residual.
 *
 * \sa C. F. Borges and T. A. Pastva, Total least squares fitting of Bezier and B-spline curves to ordered data,
 *     Computer Aided Geometric Design 19(4), 2002.
 *
 * \tparam BezierType The Bezier type to fit, e.g. Bezier2d.
 */
template <typename BezierType>
struct BezierLsqFitting {
  using Scalar = typename BezierType::Scalar;
  using ParameterVectorType = typename BezierType::ParameterVectorType;
  using VectorType = Matrix<Scalar, Dynamic, 1>;
  using MatrixType = Matrix<Scalar, Dynamic, Dynamic>;

  /**
   * \brief Fits a Bezier curve to the points, starting from chord-length parameters.
   *
   * \param pts The data points, one per column. There must be at least degree+1 of them.
   * \param degree The degree of the fitted curve.
   * \param maxIterations The maximal number of Gauss-Newton iterations.
   * \param tolerance Iterations stop once the relative decrease of the squared residual, or the step, falls below it.
   */
  template <typename PointArrayType>
  static BezierType Fit(const PointArrayType& pts, Index degree, Index maxIterations = 100,
                        const Scalar& tolerance = NumTraits<Scalar>::dummy_precision()) {
    ParameterVectorType params;
    BezierFitting<BezierType>::ChordLengths(pts, params);
    return Fit(pts, degree, params, maxIterations, tolerance);
  }

  /**
   * \brief Fits a Bezier curve to the points, optimizing the given parameters in place.
   *
   * \param pts The data points, one per column. There must be at least degree+1 of them.
   * \param degree The degree of the fitted curve.
   * \param[in,out] params Initial parameters on input (one per point), optimized parameters on output.
   *                The first and last ones are left unchanged and must differ when degree >= 1. The interior ones
   *                are first projected onto the parameters monotone from params(0) to params(n-1), so the output
   *                is always monotone. If they then take fewer than degree+1 distinct values, they are
   *                reinitialized to chord lengths mapped onto [params(0), params(n-1)], or to uniform values if
   *                those repeat too.
   * \param maxIterations The maximal number of Gauss-Newton iterations.
   * \param tolerance Iterations stop once the relative decrease of the squared residual, or the step, falls below it.
   */
  template <typename PointArrayType>
  static BezierType Fit(const PointArrayType& pts, Index degree, ParameterVectorType& params, Index maxIterations = 100,
                        const Scalar& tolerance = NumTraits<Scalar>::dummy_precision());

  /**
   * \brief Returns the squared norm of the residual of the linear fit for the given parameters.
   */
  template <typename PointArrayType>
  static Scalar SquaredResidual(const PointArrayType& pts, Index degree, const ParameterVectorType& params);

  /**
   * \brief Computes the residual of the linear fit for the given parameters and its Jacobian with respect to them.
   *
   * \param[in] pts The n data points, one per column.
   * \param[in] degree The degree of the fitted curve.
   * \param[in] params One parameter per point.
   * \param[out] residual The stacked residual: entry j*n+i is the j-th coordinate of the error at the i-th point.
   * \param[out] jacobian The (Dimension*n) x n derivative of \a residual with respect to \a params.
   */
  template <typename PointArrayType>
  static void ResidualAndJacobian(const PointArrayType& pts, Index degree, const ParameterVectorType& params,
                                  VectorType& residual, MatrixType& jacobian);

  /**
   * \brief Computes the Gauss-Newton step on the interior parameters,
   * \f$ s = \arg\min_s \| J_F\, s + r \| \f$ with \f$ J_F \f$ the interior columns of the Jacobian.
   *
   * With \f$ A P = Q_1 R \f$, \f$ c_j = A^+ x_j \f$, \f$ r_j = x_j - A c_j \f$ and \f$ D_j = \mathrm{diag}(A' c_j) \f$,
   * each coordinate block of the Jacobian is \f$ -D_j + Q_1 (Q_1^T D_j - E\,\mathrm{diag}(r_j)) \f$ with
   * \f$ E = R^{-T} (A' P)^T \f$, and \f$ Q_1^T r_j = 0 \f$. Hence \f$ J_F^T J_F = \Delta + U S U^T \f$ with
   * \f$ \Delta = \sum_j D_j^2 \f$ diagonal and \f$ U \f$ of rank at most \f$ 2dm \f$. The Woodbury identity solves
   * these normal equations, and iterative refinement with residuals formed from \f$ J_F \f$ itself brings the step to
   * the accuracy of a dense least-squares solve, in \f$ O(n\,d^2 m^2 + d^3 m^3) \f$ overall. The step is computed from
   * the dense Jacobian instead (minimum-norm least-squares solution) when \f$ n - 2 < 2dm \f$, where this is cheaper,
   * or when \f$ A \f$ is rank deficient, \f$ \Delta \f$ or the Woodbury core matrix is numerically singular, or the
   * refinement does not converge.
   *
   * \param[in] pts The n >= 3 data points, one per column.
   * \param[in] degree The degree of the fitted curve.
   * \param[in] params One parameter per point.
   * \param[out] step The n-2 increments of params(1), ..., params(n-2).
   * \returns Whether the structured solve was used, rather than the dense Jacobian.
   */
  template <typename PointArrayType>
  static bool GaussNewtonStep(const PointArrayType& pts, Index degree, const ParameterVectorType& params,
                              VectorType& step);

 private:
  template <typename PointArrayType>
  static bool DenseGaussNewtonStep(const PointArrayType& pts, Index degree, const ParameterVectorType& params,
                                   VectorType& step);
  // Smallest pivot ratio |r_kk| / |r_11| of A(trial) P = Q R that the line search started from params accepts.
  static Scalar PivotThreshold(const ParameterVectorType& params, Index degree);
  // Returns false when a pivot ratio of A(params) is not above threshold; otherwise sets residual to
  // SquaredResidual(pts, degree, params) from the same factorization.
  template <typename PointArrayType>
  static bool ConditionedSquaredResidual(const PointArrayType& pts, Index degree, const ParameterVectorType& params,
                                         const Scalar& threshold, Scalar& residual);
  // Returns whether params takes at least count distinct values, in O(n * count).
  static bool HasDistinctParameters(const ParameterVectorType& params, Index count);
  // Euclidean projection of the interior parameters onto the set monotone from params(0) to params(n-1).
  static void ProjectOrdered(ParameterVectorType& params);
};

// With s = sign(t_{n-1} - t_0) and u = s t, isotonic regression of u_1..u_{n-2} by pool-adjacent-violators, then
// clamped to [u_0, u_{n-1}]; clamping a nondecreasing vector keeps it nondecreasing, so this is the exact projection.
// O(n), and the identity on parameters that are already ordered.
// \sa R. E. Barlow, D. J. Bartholomew, J. M. Bremner and H. D. Brunk, Statistical Inference under Order
//     Restrictions, Wiley, 1972.
template <typename BezierType>
void BezierLsqFitting<BezierType>::ProjectOrdered(ParameterVectorType& params) {
  const Index n = params.size();
  if (n <= 2) return;
  const Scalar sign = params(n - 1) < params(0) ? Scalar(-1) : Scalar(1);
  VectorType blockMean(n - 2);
  Matrix<Index, Dynamic, 1> blockSize(n - 2);
  Index numBlocks = 0;
  for (Index i = 1; i < n - 1; ++i) {
    Scalar mean = sign * params(i);
    Index size = 1;
    while (numBlocks > 0 && blockMean(numBlocks - 1) > mean) {
      --numBlocks;
      const Index merged = blockSize(numBlocks) + size;
      mean = (blockMean(numBlocks) * Scalar(blockSize(numBlocks)) + mean * Scalar(size)) / Scalar(merged);
      size = merged;
    }
    blockMean(numBlocks) = mean;
    blockSize(numBlocks) = size;
    ++numBlocks;
  }
  const Scalar lo = sign * params(0);
  const Scalar hi = sign * params(n - 1);
  for (Index b = 0, i = 1; b < numBlocks; i += blockSize(b), ++b)
    params.segment(i, blockSize(b)).setConstant(sign * numext::mini(numext::maxi(blockMean(b), lo), hi));
}

template <typename BezierType>
bool BezierLsqFitting<BezierType>::HasDistinctParameters(const ParameterVectorType& params, Index count) {
  if (count <= 1) return params.size() >= count;
  VectorType found(count);
  Index numFound = 0;
  for (Index i = 0; i < params.size(); ++i) {
    if ((found.head(numFound).array() == params(i)).any()) continue;
    found(numFound++) = params(i);
    if (numFound == count) return true;
  }
  return false;
}

template <typename BezierType>
template <typename PointArrayType>
typename BezierLsqFitting<BezierType>::Scalar BezierLsqFitting<BezierType>::SquaredResidual(
    const PointArrayType& pts, Index degree, const ParameterVectorType& params) {
  const MatrixType A = BezierFitting<BezierType>::BasisMatrix(params, degree);
  MatrixType X = pts.matrix().transpose();
  const ColPivHouseholderQR<MatrixType> qr(A);
  const Index r = qr.rank();
  X.applyOnTheLeft(qr.householderQ().setLength(r).adjoint());
  return X.bottomRows(X.rows() - r).squaredNorm();
}

// With rho(t) = min_k |r_kk| / |r_11| for A(t) P = Q R, the threshold is max(tau, min(sqrt(eps), rho(params) / 10)).
// The Bernstein basis is ill-conditioned at high degree: rho < sqrt(eps) in float from about degree 14 on, even for
// well-spread parameters, so that sqrt(eps) alone would reject every trial. tau is the default threshold of rank(),
// which SquaredResidual and the final linear fit use: below it, they would drop a pivot that is counted here.
template <typename BezierType>
typename BezierLsqFitting<BezierType>::Scalar BezierLsqFitting<BezierType>::PivotThreshold(
    const ParameterVectorType& params, Index degree) {
  const ColPivHouseholderQR<MatrixType> qr(BezierFitting<BezierType>::BasisMatrix(params, degree));
  const VectorType pivots = qr.matrixR().diagonal().cwiseAbs();
  const Scalar ratio = pivots.minCoeff() / pivots.maxCoeff();
  return numext::maxi(qr.threshold(), numext::mini(numext::sqrt(NumTraits<Scalar>::epsilon()), ratio / Scalar(10)));
}

// The control points R^{-1} Q^T x amplify the data by up to 1 / |r_kk|, while the residual barely depends on a small
// pivot r_kk: the residual alone does not reject such parameters.
template <typename BezierType>
template <typename PointArrayType>
bool BezierLsqFitting<BezierType>::ConditionedSquaredResidual(const PointArrayType& pts, Index degree,
                                                              const ParameterVectorType& params,
                                                              const Scalar& threshold, Scalar& residual) {
  const MatrixType A = BezierFitting<BezierType>::BasisMatrix(params, degree);
  ColPivHouseholderQR<MatrixType> qr(A);
  qr.setThreshold(threshold);
  const Index r = numext::mini(A.rows(), A.cols());
  if (qr.rank() < r) return false;
  MatrixType X = pts.matrix().transpose();
  X.applyOnTheLeft(qr.householderQ().setLength(r).adjoint());
  residual = X.bottomRows(X.rows() - r).squaredNorm();
  return true;
}

template <typename BezierType>
template <typename PointArrayType>
void BezierLsqFitting<BezierType>::ResidualAndJacobian(const PointArrayType& pts, Index degree,
                                                       const ParameterVectorType& params, VectorType& residual,
                                                       MatrixType& jacobian) {
  const Index n = pts.cols();
  const Index dim = pts.rows();
  eigen_assert(params.size() == n);

  const MatrixType A = BezierFitting<BezierType>::BasisMatrix(params, degree);
  MatrixType dA(n, degree + 1);
  for (Index i = 0; i < n; ++i) dA.row(i) = BezierType::BasisFunctionDerivatives(params(i), degree).matrix();

  const CompleteOrthogonalDecomposition<MatrixType> cod(A);
  const MatrixType pinvA = cod.pseudoInverse();  // A^+ = R^{-1} Q^T
  const MatrixType projOrth = MatrixType::Identity(n, n) - A * pinvA;  // P^perp = I - A A^+
  const MatrixType Pi = dA * pinvA;

  residual.resize(dim * n);
  jacobian.resize(dim * n, n);
  for (Index j = 0; j < dim; ++j) {
    const VectorType x = pts.matrix().row(j).transpose();
    const VectorType r = projOrth * x;
    const VectorType dx = Pi * x;  // derivative of the fitted curve at the parameters
    residual.segment(j * n, n) = r;
    jacobian.middleRows(j * n, n) = -(projOrth * dx.asDiagonal() + Pi.transpose() * r.asDiagonal());
  }
}

template <typename BezierType>
template <typename PointArrayType>
bool BezierLsqFitting<BezierType>::DenseGaussNewtonStep(const PointArrayType& pts, Index degree,
                                                        const ParameterVectorType& params, VectorType& step) {
  VectorType residual;
  MatrixType jacobian;
  ResidualAndJacobian(pts, degree, params, residual, jacobian);
  const CompleteOrthogonalDecomposition<MatrixType> cod(jacobian.middleCols(1, params.size() - 2));
  step = -cod.solve(residual);
  return false;
}

// With K_j = Q1^T D_j and G_j = E diag(r_j), rotating each block by [Q1 Q2]:
//   ||J s + r||^2 = sum_j ||r_j - D_j s||^2 + ||G_j s||^2 - ||K_j s||^2,
// so J_F^T J_F = Delta + U S U^T, U = [G_1^T .. G_d^T  K_1^T .. K_d^T], S = diag(+I_dm, -I_dm), and
// J_F^T (-r) = b = sum_j D_j r_j. With W = Delta^{-1/2} U, y = Delta^{-1/2} b (Woodbury, S^{-1} = S):
//   s = Delta^{-1/2} (y - W (S + W^T W)^{-1} W^T y).
// \sa G. H. Golub and V. Pereyra, The differentiation of pseudo-inverses and nonlinear least squares problems whose
//     variables separate, SIAM J. Numer. Anal. 10(2), 1973.
template <typename BezierType>
template <typename PointArrayType>
bool BezierLsqFitting<BezierType>::GaussNewtonStep(const PointArrayType& pts, Index degree,
                                                   const ParameterVectorType& params, VectorType& step) {
  const Index n = pts.cols();
  const Index dim = pts.rows();
  const Index m = degree + 1;
  const Index nf = n - 2;
  eigen_assert(params.size() == n && n >= 3);
  // The core matrix below is 2dm x 2dm: with fewer unknowns than that, the dense step is cheaper.
  if (nf < 2 * dim * m) return DenseGaussNewtonStep(pts, degree, params, step);

  const MatrixType A = BezierFitting<BezierType>::BasisMatrix(params, degree);
  const ColPivHouseholderQR<MatrixType> qr(A);
  if (qr.rank() < m) return DenseGaussNewtonStep(pts, degree, params, step);

  MatrixType dA(n, m);
  for (Index i = 0; i < n; ++i) dA.row(i) = BezierType::BasisFunctionDerivatives(params(i), degree).matrix();

  const MatrixType Xt = pts.matrix().transpose();
  const MatrixType ctrls = qr.solve(Xt);
  const MatrixType res = Xt - A * ctrls;  // column j is r_j
  const MatrixType dX = dA * ctrls;       // column j is the derivative of the j-th coordinate of the fitted curve
  const MatrixType Q1 = qr.householderQ() * MatrixType::Identity(n, m);
  const MatrixType dAP = dA * qr.colsPermutation();
  const MatrixType E =
      qr.matrixR().topLeftCorner(m, m).template triangularView<Upper>().transpose().solve(dAP.transpose());

  // Delta_i = ||C'(t_i)||^2 must be safely invertible, relative to the squared magnitude of the data as well.
  const VectorType delta = dX.middleRows(1, nf).rowwise().squaredNorm();
  const Scalar dataScale = Xt.cwiseAbs().maxCoeff();
  const Scalar deltaScale = numext::maxi(delta.maxCoeff(), dataScale * dataScale);
  if (!(delta.minCoeff() > NumTraits<Scalar>::epsilon() * deltaScale))
    return DenseGaussNewtonStep(pts, degree, params, step);
  // Products with J_F and J_F^T in O(n d m); J s is computed as the dense Jacobian would be, without squaring.
  //   J_j s = -D_j s + Q1 (Q1^T D_j s - E R_j s),   J_j^T v_j = -D_j v_j + D_j Q1 Q1^T v_j - R_j E^T Q1^T v_j.
  const auto jacobianTimes = [&](const VectorType& s) -> MatrixType {
    VectorType sPadded = VectorType::Zero(n);
    sPadded.segment(1, nf) = s;
    const MatrixType DS = sPadded.asDiagonal() * dX;
    const MatrixType RS = sPadded.asDiagonal() * res;
    return Q1 * (Q1.transpose() * DS - E * RS) - DS;
  };
  const auto jacobianTransposeTimes = [&](const MatrixType& V) -> VectorType {
    const MatrixType T = Q1.transpose() * V;
    const MatrixType Y = dX.cwiseProduct(Q1 * T - V) - res.cwiseProduct(E.transpose() * T);
    return Y.middleRows(1, nf).rowwise().sum();
  };
  const VectorType b = -jacobianTransposeTimes(res);

  MatrixType U(nf, 2 * dim * m);
  for (Index j = 0; j < dim; ++j) {
    U.middleCols(j * m, m).noalias() = res.col(j).segment(1, nf).asDiagonal() * E.middleCols(1, nf).transpose();
    U.middleCols((dim + j) * m, m).noalias() = dX.col(j).segment(1, nf).asDiagonal() * Q1.middleRows(1, nf);
  }

  const VectorType invSqrtDelta = delta.cwiseSqrt().cwiseInverse();
  const MatrixType W = invSqrtDelta.asDiagonal() * U;
  MatrixType core = W.transpose() * W;
  core.diagonal().head(dim * m).array() += Scalar(1);
  core.diagonal().tail(dim * m).array() -= Scalar(1);
  const PartialPivLU<MatrixType> lu(core);
  if (!(lu.rcond() > Scalar(core.rows()) * NumTraits<Scalar>::epsilon()))
    return DenseGaussNewtonStep(pts, degree, params, step);
  const auto solveNormal = [&](const VectorType& rhs) -> VectorType {
    const VectorType y = invSqrtDelta.cwiseProduct(rhs);
    return invSqrtDelta.cwiseProduct(y - W * lu.solve(W.transpose() * y));
  };
  // The Woodbury solve forms Delta - sum_j K_j^T K_j, which cancels when J_F^T J_F << Delta in some direction. It is
  // used as the preconditioner of iterative refinement on the least-squares problem, s += M^{-1} J_F^T (-(J_F s + r)),
  // whose residual is formed with J_F itself (corrected semi-normal equations).
  // \sa A. Bjorck, Numerical Methods for Least Squares Problems, SIAM, 1996, Section 2.5.
  // Refine to working accuracy; a last correction above sqrt(eps) means the preconditioner is not a contraction.
  const Scalar eps = NumTraits<Scalar>::epsilon();
  step = solveNormal(b);
  Scalar lastCorrection = NumTraits<Scalar>::infinity();
  for (int it = 0; it < 4 && !(lastCorrection <= Scalar(4) * eps * step.norm()); ++it) {
    const VectorType correction = solveNormal(-jacobianTransposeTimes(jacobianTimes(step) + res));
    step += correction;
    lastCorrection = correction.norm();
  }
  if (!(lastCorrection <= numext::sqrt(eps) * step.norm()) || !step.allFinite())
    return DenseGaussNewtonStep(pts, degree, params, step);
  return true;
}

template <typename BezierType>
template <typename PointArrayType>
BezierType BezierLsqFitting<BezierType>::Fit(const PointArrayType& pts, Index degree, ParameterVectorType& params,
                                             Index maxIterations, const Scalar& tolerance) {
  const Index n = pts.cols();
  eigen_assert(params.size() == n);
  eigen_assert(n >= degree + 1 && "Fitting a Bezier curve of degree p requires at least p+1 points");

  ProjectOrdered(params);
  // rank A(t) = min(degree+1, #distinct t), since A = V(t) M with V Vandermonde and M invertible.
  if (degree >= 1 && !HasDistinctParameters(params, degree + 1)) {
    eigen_assert(params(0) != params(n - 1) && "The end parameters are kept fixed, so they must differ");
    ParameterVectorType init;
    BezierFitting<BezierType>::ChordLengths(pts, init);
    if (!HasDistinctParameters(init, degree + 1)) init = ParameterVectorType::LinSpaced(n, Scalar(0), Scalar(1));
    params.segment(1, n - 2) = params(0) + (params(n - 1) - params(0)) * init.segment(1, n - 2);
  }

  // With n == degree+1 distinct parameters the curve interpolates the points: nothing to optimize.
  const Index numFree = n - 2;
  if (degree >= 1 && numFree > 0 && n > degree + 1) {
    // r(t) = P^perp(t) x is linear in x, so x / s with s = max |x_ij| has the same minimizer and keeps the squared
    // residual clear of underflow and overflow. The Bernstein basis sums to 1, so P^perp(t) 1 = 0 and subtracting the
    // centroid c leaves r(t) unchanged too, while it removes the cancellation of |c| >> |x - c| in A(t)^+ x. Scaling
    // first keeps the sum in the mean finite. The final linear fit below uses the original points.
    Array<Scalar, BezierType::Dimension, Dynamic> X = pts.array();
    const Scalar scale = X.abs().maxCoeff();
    if (scale > Scalar(0) && (numext::isfinite)(scale)) X /= scale;
    X.colwise() -= X.rowwise().mean().eval();
    const Scalar centeredScale = X.abs().maxCoeff();
    if (centeredScale > Scalar(0) && (numext::isfinite)(centeredScale)) X /= centeredScale;

    VectorType step;
    ParameterVectorType trial;
    // The objective is always evaluated with SquaredResidual so that accepted steps are guaranteed to decrease it.
    Scalar f = SquaredResidual(X, degree, params);
    const Scalar pivotThreshold = PivotThreshold(params, degree);
    // Rounding level of f: such a residual cannot be reduced any further.
    Scalar fMin = Scalar(n) * numext::abs2(NumTraits<Scalar>::epsilon()) * X.matrix().squaredNorm();
    for (Index iter = 0; iter < maxIterations; ++iter) {
      if (f <= fMin) break;

      // Gauss-Newton step on the interior parameters (the end parameters are kept fixed).
      GaussNewtonStep(X, degree, params, step);
      if (!step.allFinite()) break;

      // Backtracking line search on the squared residual.
      Scalar alpha(1);
      Scalar fTrial = f;
      bool accepted = false;
      for (int ls = 0; ls < 40; ++ls) {
        trial = params;
        trial.segment(1, numFree) += alpha * step.transpose().array();
        ProjectOrdered(trial);
        // P(t + alpha s) == t means s is in the normal cone of the convex ordered set at t, hence so is beta s for
        // every beta > 0: no smaller alpha can move t, nor decrease f.
        if ((trial == params).all()) break;
        // A trial whose basis matrix is numerically rank deficient is rejected: distinct but near-coalescent
        // parameters would otherwise let the final linear fit blow up its control points.
        if (ConditionedSquaredResidual(X, degree, trial, pivotThreshold, fTrial) && fTrial < f) {
          accepted = true;
          break;
        }
        alpha /= Scalar(2);
      }
      if (!accepted) break;

      const Scalar stepNorm = (trial - params).abs().maxCoeff();
      params.swap(trial);
      const Scalar decrease = f - fTrial;
      f = fTrial;
      // Stop on a negligible step, or on a negligible decrease achieved by a full (undamped) Gauss-Newton step.
      if (stepNorm <= tolerance || (alpha == Scalar(1) && decrease <= tolerance * (f + decrease))) break;
    }
  }

  return BezierFitting<BezierType>::Fit(pts, degree, params);
}

}  // namespace Eigen

#endif  // EIGEN_BEZIER_LSQ_FITTING_H
