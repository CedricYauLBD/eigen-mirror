// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TEST_PRODUCT_ONE_COLUMN_HELPERS_H
#define EIGEN_TEST_PRODUCT_ONE_COLUMN_HELPERS_H

#include "product_test_helpers.h"
#include "NonCommutativeScalar.h"

// Checks products of a triangular or selfadjoint view with a dense operand whose column count (row count, on the left)
// is Dynamic and 1 at run time. `dense` is the view written out coefficient by coefficient.

namespace Eigen {

// view * x, where x has dense.cols() rows.
template <int Order, typename View, typename Scalar>
void check_one_column_rhs(const View& view, const Matrix<Scalar, Dynamic, Dynamic>& dense) {
  using Operand = Matrix<Scalar, Dynamic, Dynamic, Order>;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  const Index rows = dense.rows(), cols = dense.cols();
  const Operand x = Operand::Random(cols, 1);
  const Vector initial = Vector::Random(rows);
  const Scalar s = internal::random<Scalar>();
  const Vector product = dense.lazyProduct(x.col(0));
  const Vector conjugated = dense.lazyProduct(x.col(0).conjugate());

  Operand y(rows, 1);
  y.noalias() = view * x;
  VERIFY(verifyProduct(y, product, dense, x));
  Vector v = view * x;
  VERIFY(verifyProduct(v, product, dense, x));
  v = initial;
  v.noalias() += view * x;
  VERIFY(verifyProductUpdate(v, (initial + product).eval(), Scalar(1), dense, x, initial));
  v = initial;
  v.noalias() -= view * x;
  VERIFY(verifyProductUpdate(v, (initial - product).eval(), Scalar(-1), dense, x, initial));
  v = initial;
  v.noalias() += s * (view * x);
  VERIFY(verifyProductUpdate(v, (initial + s * product).eval(), s, dense, x, initial));
  y = initial;
  y -= view * (s * x);
  VERIFY(verifyProductUpdate(y, (initial - s * product).eval(), s, dense, x, initial));
  y.noalias() = view * x.conjugate();
  VERIFY(verifyProduct(y, conjugated, dense, x));
  y.noalias() = view * (s * x.conjugate());
  VERIFY(verifyProduct(y, (s * conjugated).eval(), dense, x));
  y.noalias() = view * (-x);
  VERIFY(verifyProduct(y, (-product).eval(), dense, x));
  // Without direct access, the operand is evaluated first.
  y.noalias() = view * (x + x);
  VERIFY(verifyProduct(y, (Scalar(2) * product).eval(), dense, (Scalar(2) * x).eval()));

  // Operand and destination with a non-unit inner stride.
  const Vector xs = Vector::Random(2 * cols);
  Map<const Operand, 0, Stride<Dynamic, Dynamic>> x_strided(
      xs.data(), cols, 1, Stride<Dynamic, Dynamic>(Order == RowMajor ? 2 : 2 * cols, Order == RowMajor ? 1 : 2));
  const Vector sentinel = Vector::Constant(2 * rows, Scalar(7));
  Vector backing = sentinel;
  Map<Operand, 0, Stride<Dynamic, Dynamic>> y_strided(
      backing.data(), rows, 1, Stride<Dynamic, Dynamic>(Order == RowMajor ? 2 : 2 * rows, Order == RowMajor ? 1 : 2));
  y_strided.noalias() = view * x_strided;
  VERIFY(verifyProduct(y_strided, dense.lazyProduct(x_strided.col(0)).eval(), dense, x_strided.eval()));
  VERIFY(strided_block_gaps_untouched(backing, sentinel, 0, rows, 1, 2, 0));

  v = initial;
  v.noalias() += Scalar(0) * (view * x);
  VERIFY_IS_EQUAL(v, initial);
  // A zero factor of the operand keeps its NaN out of the destination.
  const Operand nan = Operand::Constant(cols, 1, Scalar(std::numeric_limits<double>::quiet_NaN()));
  v.noalias() += view * (Scalar(0) * nan);
  VERIFY_IS_EQUAL(v, initial);

  if (rows == cols) {
    y = x;
    y = view * y;
    VERIFY(verifyProduct(y, product, dense, x));
  }
}

// x^T * view, where x^T has dense.rows() columns.
template <int Order, typename View, typename Scalar>
void check_one_row_lhs(const View& view, const Matrix<Scalar, Dynamic, Dynamic>& dense) {
  using Operand = Matrix<Scalar, Dynamic, Dynamic, Order>;
  using RowVector = Matrix<Scalar, 1, Dynamic>;
  const Index rows = dense.rows(), cols = dense.cols();
  const Operand x = Operand::Random(1, rows);
  const RowVector initial = RowVector::Random(cols);
  const Scalar s = internal::random<Scalar>();
  const RowVector product = x.row(0).lazyProduct(dense);
  const RowVector conjugated = x.row(0).conjugate().lazyProduct(dense);

  Operand y(1, cols);
  y.noalias() = x * view;
  VERIFY(verifyProduct(y, product, x, dense));
  RowVector v = x * view;
  VERIFY(verifyProduct(v, product, x, dense));
  v = initial;
  v.noalias() += x * view;
  VERIFY(verifyProductUpdate(v, (initial + product).eval(), Scalar(1), x, dense, initial));
  v = initial;
  v.noalias() -= x * view;
  VERIFY(verifyProductUpdate(v, (initial - product).eval(), Scalar(-1), x, dense, initial));
  v = initial;
  v.noalias() += s * (x * view);
  VERIFY(verifyProductUpdate(v, (initial + s * product).eval(), s, x, dense, initial));
  y = initial;
  y -= (s * x) * view;
  VERIFY(verifyProductUpdate(y, (initial - s * product).eval(), s, x, dense, initial));
  y.noalias() = (-x) * view;
  VERIFY(verifyProduct(y, (-product).eval(), x, dense));
  y.noalias() = x.conjugate() * view;
  VERIFY(verifyProduct(y, conjugated, x, dense));
  y.noalias() = (s * x.conjugate()) * view;
  VERIFY(verifyProduct(y, (s * conjugated).eval(), x, dense));
  y.noalias() = (x + x) * view;
  VERIFY(verifyProduct(y, (Scalar(2) * product).eval(), (Scalar(2) * x).eval(), dense));

  const RowVector sentinel = RowVector::Constant(2 * cols, Scalar(7));
  RowVector backing = sentinel;
  Map<Operand, 0, Stride<Dynamic, Dynamic>> y_strided(
      backing.data(), 1, cols, Stride<Dynamic, Dynamic>(Order == RowMajor ? 2 * cols : 2, Order == RowMajor ? 2 : 1));
  y_strided.noalias() = x * view;
  VERIFY(verifyProduct(y_strided, product, x, dense));
  VERIFY(strided_block_gaps_untouched(backing, sentinel, 0, cols, 1, 2, 0));

  v = initial;
  v.noalias() += Scalar(0) * (x * view);
  VERIFY_IS_EQUAL(v, initial);
  const Operand nan = Operand::Constant(1, rows, Scalar(std::numeric_limits<double>::quiet_NaN()));
  v.noalias() += (Scalar(0) * nan) * view;
  VERIFY_IS_EQUAL(v, initial);

  if (rows == cols) {
    y = x;
    y = y * view;
    VERIFY(verifyProduct(y, product, x, dense));
  }
}

// Operands that reach the kernel as they are, with a non-unit inner stride: one column of a wider row-major matrix, and
// one row of a taller column-major one.
template <typename View, typename Scalar>
void check_one_column_block_operands(const View& view, const Matrix<Scalar, Dynamic, Dynamic>& dense) {
  using Mat = Matrix<Scalar, Dynamic, Dynamic>;
  const Index rows = dense.rows(), cols = dense.cols(), one = 1;
  const Matrix<Scalar, Dynamic, Dynamic, RowMajor> wide = Matrix<Scalar, Dynamic, Dynamic, RowMajor>::Random(cols, 3);
  const Mat tall = Mat::Random(3, rows);
  const auto x = wide.block(0, 1, cols, one);
  const auto w = tall.block(1, 0, one, rows);
  Mat y(rows, 1);
  y.noalias() = view * x;
  VERIFY(verifyProduct(y, dense.lazyProduct(x.col(0)).eval(), dense, x.eval()));
  Mat z(1, cols);
  z.noalias() = w * view;
  VERIFY(verifyProduct(z, w.row(0).lazyProduct(dense).eval(), w.eval(), dense));
}

// A real matrix times one column (row) into the RealView of a strided complex matrix, which has no direct access.
template <typename View>
void check_one_column_real_view(const View& view, const MatrixXd& dense) {
  using ColMajorMatrixXcd = Matrix<std::complex<double>, Dynamic, Dynamic, ColMajor>;
  using RowMajorMatrixXcd = Matrix<std::complex<double>, Dynamic, Dynamic, RowMajor>;
  using Strides = Stride<Dynamic, Dynamic>;
  const Index half = dense.rows() / 2;
  const MatrixXd x = MatrixXd::Random(dense.cols(), 1), w = MatrixXd::Random(1, dense.rows());
  VectorXcd storage = VectorXcd::Zero(dense.rows());
  Map<ColMajorMatrixXcd, 0, Strides> column(storage.data(), half, 1, Strides(dense.rows(), 2));
  column.realView().noalias() = view * x;
  VERIFY(verifyProduct(MatrixXd(column.realView()), dense.lazyProduct(x).eval(), dense, x));
  Map<RowMajorMatrixXcd, 0, Strides> row(storage.data(), 1, half, Strides(dense.rows(), 2));
  row.realView().noalias() = w * view;
  VERIFY(verifyProduct(MatrixXd(row.realView()), w.lazyProduct(dense).eval(), w, dense));
}

// Column-major whatever the default: the matrix kernels transpose a product with a row-major destination, which swaps
// the scalar factors.
using NoncommutativeMatrix = Matrix<noncommutative_scalar::Quaternion, Dynamic, Dynamic, ColMajor>;

// Quaternions with small integer components, so that every product is exact.
inline NoncommutativeMatrix random_quaternions(Index rows, Index cols) {
  NoncommutativeMatrix m(rows, cols);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i)
      m(i, j) = noncommutative_scalar::Quaternion(internal::random<int>(-3, 3), internal::random<int>(-3, 3),
                                                  internal::random<int>(-3, 3), internal::random<int>(-3, 3));
  return m;
}

// view * x and w * view must keep the order of the scalar factors.
template <typename View>
void check_one_column_noncommutative(const View& view, const NoncommutativeMatrix& dense) {
  const NoncommutativeMatrix x = random_quaternions(dense.cols(), 1), w = random_quaternions(1, dense.rows());
  NoncommutativeMatrix y(dense.rows(), 1), z(1, dense.cols());
  y.noalias() = view * x;
  VERIFY(y == NoncommutativeMatrix(dense.lazyProduct(x)));
  z.noalias() = w * view;
  VERIFY(z == NoncommutativeMatrix(w.lazyProduct(dense)));
}

// The factor alpha on the product, on the matrix, and on the vector, with a ~ 1 / alpha and x, w ~ alpha: each
// a(i, j) * x(j) ~ 1, but alpha * x(j) ~ alpha^2 is out of range. `dense` is viewOf(a) written out.
template <typename ViewOf>
void check_one_column_extreme_factors(const ViewOf& viewOf, const MatrixXd& a, const MatrixXd& dense, double alpha) {
  const MatrixXd x = alpha * MatrixXd::Random(a.cols(), 1), w = alpha * MatrixXd::Random(1, a.rows());
  const MatrixXd left = dense.lazyProduct(x), right = w.lazyProduct(dense);
  MatrixXd y(a.rows(), 1), z(1, a.cols());
  y.noalias() = alpha * (viewOf(a) * x);
  VERIFY_IS_APPROX(y / alpha, left);
  z.noalias() = alpha * (w * viewOf(a));
  VERIFY_IS_APPROX(z / alpha, right);
  // The same factor on the matrix and on the vector.
  y.noalias() = viewOf(alpha * a) * x;
  VERIFY_IS_APPROX(y / alpha, left);
  z.noalias() = w * viewOf(alpha * a);
  VERIFY_IS_APPROX(z / alpha, right);
  y.noalias() = viewOf(a) * (alpha * x);
  VERIFY_IS_APPROX(y / alpha, left);
  z.noalias() = (alpha * w) * viewOf(a);
  VERIFY_IS_APPROX(z / alpha, right);
}

template <typename View, typename Scalar>
void check_one_column_products(const View& view, const Matrix<Scalar, Dynamic, Dynamic>& dense) {
  check_one_column_block_operands(view, dense);
  check_one_column_rhs<ColMajor>(view, dense);
  check_one_column_rhs<RowMajor>(view, dense);
  check_one_row_lhs<ColMajor>(view, dense);
  check_one_row_lhs<RowMajor>(view, dense);
}

}  // namespace Eigen

#endif  // EIGEN_TEST_PRODUCT_ONE_COLUMN_HELPERS_H
