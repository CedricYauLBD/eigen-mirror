// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Checks that every dense decomposition has to pass, whatever it computes. The test of a decomposition calls
//   torture_solver and torture_solver_exceptions    if it derives from SolverBase,
//   torture_decomposition and torture_exceptions    otherwise.
// Give each scalar type and the exceptions a test part of their own: one takes up to 4 GB to compile.
// The matrices are well conditioned: accuracy on difficult ones belongs in the test of the decomposition.

#ifndef EIGEN_TEST_SOLVER_TORTURE_H
#define EIGEN_TEST_SOLVER_TORTURE_H

#include <memory>
#include <string>

namespace solver_torture {

// Below and above the sizes at which the algorithms start to use blocks.
static constexpr int kSizes[] = {1, 2, 7, 33, 150};

using RowMajorXcf = Matrix<std::complex<float>, Dynamic, Dynamic, RowMajor>;
using DynamicStride = Stride<Dynamic, Dynamic>;

template <typename MatrixType>
using OtherOrder =
    Matrix<typename MatrixType::Scalar, Dynamic, Dynamic, int(MatrixType::IsRowMajor) ? ColMajor : RowMajor>;

// Takes plain matrices: instantiating the products of every form here would dominate the compile time.
template <typename MatrixType>
void verify_close(const std::string& what, const MatrixType& actual, const MatrixType& expected, double factor = 1) {
  using RealScalar = typename MatrixType::RealScalar;
  RealScalar limit = RealScalar(factor * 200 * double(expected.rows() + expected.cols() + 1)) *
                     NumTraits<RealScalar>::epsilon() * expected.norm();
  RealScalar error = (actual - expected).norm();
  if (!(error <= limit)) std::cerr << what << ": error " << error << " > " << limit << std::endl;
  VERIFY(error <= limit);
}

template <typename MatrixType>
void verify_solution(const std::string& what, const MatrixType& a, const MatrixType& x, const MatrixType& b) {
  VERIFY(x.rows() == a.cols() && x.cols() == b.cols());
  MatrixType product = a * x;
  verify_close(what, product, b, 100);
}

template <typename MatrixType>
MatrixType general_matrix(Index rows, Index cols) {
  MatrixType a = MatrixType::Random(rows, cols);
  a.diagonal().array() += typename MatrixType::RealScalar(numext::maxi(rows, cols));
  return a;
}

template <typename MatrixType>
MatrixType definite_matrix(Index n) {
  MatrixType a = general_matrix<MatrixType>(n, n), product = a * a.adjoint();
  // Exactly selfadjoint.
  return (product + product.adjoint()) / typename MatrixType::RealScalar(2);
}

// A matrix with an inner stride of 2 in memory of its own. What is not a coefficient must keep its value.
template <typename MatrixType>
class StridedStorage {
 public:
  using Scalar = typename MatrixType::Scalar;
  using MapType = Map<MatrixType, 0, DynamicStride>;

  StridedStorage(Index rows, Index cols, Scalar padding)
      : m_rows(rows),
        m_cols(cols),
        m_outer(2 * (int(MatrixType::IsRowMajor) ? cols : rows) + 3),
        m_padding(padding),
        m_data(
            Matrix<Scalar, Dynamic, 1>::Constant(m_outer * (int(MatrixType::IsRowMajor) ? rows : cols) + 1, padding)) {}
  MapType map() { return MapType(m_data.data() + 1, m_rows, m_cols, DynamicStride(m_outer, 2)); }
  // The same coefficients in the opposite order of rows and of columns.
  MapType reversed_map() {
    return MapType(&map().coeffRef(m_rows - 1, m_cols - 1), m_rows, m_cols, DynamicStride(-m_outer, -2));
  }
  void verify_padding() {
    map().setConstant(m_padding);
    VERIFY((m_data.array() == m_padding).all());
  }

 private:
  Index m_rows, m_cols, m_outer;
  Scalar m_padding;
  Matrix<Scalar, Dynamic, 1> m_data;
};

// Calls check(name, form, value) for forms of a, where value is the plain matrix that the form stands for.
template <typename MatrixType, typename Check>
void for_each_form(const MatrixType& a, const Check& check) {
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename MatrixType::RealScalar;
  Index rows = a.rows(), cols = a.cols();
  Scalar nan(NumTraits<RealScalar>::quiet_NaN());

  check("plain", a, a);
  OtherOrder<MatrixType> other = a;
  check("other storage order", other, a);
  MatrixType half = a / RealScalar(2);
  check("sum", half + half, a);
  check("product", MatrixType::Identity(rows, rows) * a, a);
  MatrixType transposed = a.transpose(), adjoint = a.adjoint(), reversed = a.reverse();
  check("transpose", transposed.transpose(), a);
  check("adjoint", adjoint.adjoint(), a);
  check("reverse", reversed.reverse(), a);

  MatrixType padded = MatrixType::Constant(rows + 5, cols + 3, nan);
  padded.block(3, 1, rows, cols) = a;
  check("block", padded.block(3, 1, rows, cols), a);
  check("Ref", Ref<const MatrixType>(padded.block(3, 1, rows, cols)), a);
  StridedStorage<MatrixType> strided(rows, cols, nan);
  strided.map() = a;
  check("inner stride", strided.map(), a);
  check("negative strides", strided.reversed_map(), reversed);
  VectorXi indices = VectorXi::LinSpaced(rows, 0, int(rows) - 1);
  check("indexed view", a(indices, placeholders::all), a);
}

// Runs check(dec) on a decomposition in the memory of a strided map.
template <template <typename> class Decomposition, typename MatrixType, typename Check>
void check_in_place(const MatrixType& a, const Check& check) {
  using RefType = Ref<MatrixType, 0, DynamicStride>;
  StridedStorage<MatrixType> storage(a.rows(), a.cols(), typename MatrixType::Scalar(77));
  storage.map() = a;
  RefType ref(storage.map());
  Decomposition<RefType> dec(ref);
  check(dec);
  storage.verify_padding();
}

// Solves a * x = b, where solver is dec, dec.transpose() or dec.adjoint().
template <typename MatrixType, typename Solver>
void check_solve(const std::string& what, const Solver& solver, const MatrixType& a) {
  MatrixType b = a * MatrixType::Random(a.cols(), 3);
  MatrixType x = solver.solve(b);
  verify_solution(what + ", solve", a, x, b);
  MatrixType none = solver.solve(MatrixType(a.rows(), 0));
  VERIFY(none.rows() == a.cols() && none.cols() == 0);
  if (a.rows() == a.cols()) {
    x = b;
    x = solver.solve(x);
    verify_solution(what + ", aliased solve", a, x, b);
  }
}

template <typename MatrixType, typename Solver>
void check_strided_solve(const std::string& what, const Solver& solver, const MatrixType& a) {
  using Scalar = typename MatrixType::Scalar;
  MatrixType b = a * MatrixType::Random(a.cols(), 3);
  StridedStorage<OtherOrder<MatrixType>> rhs(a.rows(), 3, Scalar(5)), dst(a.cols(), 3, Scalar(9));
  rhs.map() = b;
  dst.map() = solver.solve(rhs.map());
  MatrixType x = dst.map();
  verify_solution(what + ", strided solve", a, x, b);
  dst.verify_padding();
}

// Forms of dec.solve() that dec.transpose() and dec.adjoint() either do not support, as the compound assignments and
// the use inside an expression, or evaluate with the same code. Each form instantiates a whole solve.
template <typename Decomposition, typename MatrixType>
void check_solve_forms(const std::string& what, const Decomposition& dec, const MatrixType& a) {
  MatrixType b = a * MatrixType::Random(a.cols(), 3), x = dec.solve(b), y = x;
  y.col(1) = dec.solve(b.col(1));
  verify_solution(what + ", vector solve", a, y, b);
  MatrixType reversed = b.colwise().reverse();
  y.rowwise().reverse() = dec.solve(reversed.colwise().reverse());
  y = y.rowwise().reverse().eval();
  verify_solution(what + ", reversed solve", a, y, b);

  MatrixType start = MatrixType::Random(a.cols(), 3) * x.norm(), result = start;
  result += dec.solve(b);
  verify_close(what + ", solve and add", result, MatrixType(start + x), 100);
  result = start;
  result.noalias() -= dec.solve(b);
  verify_close(what + ", solve and subtract", result, MatrixType(start - x), 100);
  result = a * dec.solve(b);
  verify_close(what + ", product with solve", result, b, 100);
}

template <typename Decomposition, typename MatrixType>
void check_all_solves(const std::string& what, const Decomposition& dec, const MatrixType& a) {
  VERIFY(dec.rows() == a.rows() && dec.cols() == a.cols());
  VERIFY_IS_EQUAL(dec.info(), Success);
  // The solution is exact only for a consistent system.
  if (a.rows() >= a.cols()) check_solve(what, dec, a);
  if (a.rows() <= a.cols()) {
    check_solve(what + ", transpose", dec.transpose(), MatrixType(a.transpose()));
    check_solve(what + ", adjoint", dec.adjoint(), MatrixType(a.adjoint()));
  }
}

// What solve() must refuse and accept, and the reuse of a decomposition object. other has another size than a, and one
// of the two is square.
template <typename Decomposition, typename MatrixType>
void check_solver_object(const MatrixType& a, const MatrixType& other) {
  MatrixType b = MatrixType::Random(a.rows(), 2), c = MatrixType::Random(a.cols(), 2);
  Decomposition dec;
  VERIFY_RAISES_ASSERT(dec.solve(b));
  VERIFY_RAISES_ASSERT(dec.transpose().solve(c));
  VERIFY_RAISES_ASSERT(dec.adjoint().solve(c));

  MatrixType input = a;
  dec.compute(input);
  VERIFY_IS_CWISE_EQUAL(input, a);
  check_all_solves("computed", dec, a);
  VERIFY_RAISES_ASSERT(dec.solve(MatrixType(a.rows() + 1, 2)));
  VERIFY_RAISES_ASSERT(dec.transpose().solve(MatrixType(a.cols() + 1, 2)));
  VERIFY_RAISES_ASSERT(dec.adjoint().solve(MatrixType(a.cols() + 1, 2)));
  check_strided_solve("computed", dec, a);
  check_solve_forms("computed", dec, a);
  if (a.rows() == a.cols()) {
    check_strided_solve("transpose", dec.transpose(), MatrixType(a.transpose()));
    check_strided_solve("adjoint", dec.adjoint(), MatrixType(a.adjoint()));
  }

  // A copy owns its factors: it outlives a change of the original.
  Decomposition copy(dec), assigned(other);
  assigned = dec;
  dec.compute(other);
  check_all_solves("recomputed", dec, other);
  check_all_solves("copy", copy, a);
  check_all_solves("assigned", assigned, a);
  Decomposition moved(std::move(copy));
  check_all_solves("moved", moved, a);
  copy = std::move(assigned);
  check_all_solves("move assigned", copy, a);
  copy.compute(other);
  check_all_solves("recomputed after a move", copy, other);
}

template <template <typename> class Decomposition, typename MatrixType>
void torture_solver_in_place(const MatrixType& a, internal::true_type) {
  check_in_place<Decomposition>(a, [&](const auto& dec) { check_all_solves("in place", dec, a); });
}
template <template <typename> class Decomposition, typename MatrixType>
void torture_solver_in_place(const MatrixType&, internal::false_type) {}

template <template <typename> class Decomposition, typename MatrixType>
void torture_solver_forms(const MatrixType& a) {
  for_each_form(a, [](const std::string& form, const auto& input, const MatrixType& value) {
    check_all_solves(form, Decomposition<MatrixType>(input), value);
  });
}

// Decomposition derives from SolverBase, and is for matrices of any shape, square ones, or positive definite ones.
enum Shape { AnyShape, Square, Definite };

template <template <typename> class Decomposition, typename MatrixType, Shape Kind, bool InPlace = true>
void torture_solver() {
  auto matrix = [](Index rows, Index cols) {
    return Kind == Definite ? definite_matrix<MatrixType>(rows) : general_matrix<MatrixType>(rows, cols);
  };
  auto torture = [&](Index rows, Index cols) {
    MatrixType a = matrix(rows, cols);
    torture_solver_forms<Decomposition>(a);
    torture_solver_in_place<Decomposition>(a, internal::bool_constant<InPlace>());
  };
  for (int n : kSizes) {
    torture(n, n);
    if (Kind == AnyShape) {
      torture(n + n / 2 + 1, n);
      torture(n, n + n / 2 + 1);
    }
  }
  check_solver_object<Decomposition<MatrixType>>(matrix(9, Kind == AnyShape ? 6 : 9), matrix(40, 40));
  check_solver_object<Decomposition<MatrixType>>(matrix(40, 40), matrix(9, Kind == AnyShape ? 6 : 9));
}

// check(what, dec, value) verifies that dec is a decomposition of value.
template <template <typename> class Decomposition, typename MatrixType, Shape Kind, typename Check>
void torture_decomposition(const Check& check) {
  for (int n : kSizes) {
    MatrixType a = Kind == Definite ? definite_matrix<MatrixType>(n) : general_matrix<MatrixType>(n, n);
    for_each_form(a, [&](const std::string& form, const auto& input, const MatrixType& value) {
      check(form, Decomposition<MatrixType>(input), value);
    });
    check_in_place<Decomposition>(a, [&](const auto& dec) { check("in place", dec, a); });
  }
}

#ifdef EIGEN_EXCEPTIONS

struct scalar_exception {};

// A double that owns memory, so that a missing destructor call is also a leak for a sanitizer. Every construction but
// a move can throw, as for a multiprecision type that allocates: so do all arithmetic, copies, and the resizing of a
// matrix. AnnoyingScalar throws only from operator+, which misses the resizing and most of a decomposition.
struct ThrowingScalar {
  static long live, constructions, throw_at;
  double value;
  std::unique_ptr<int> memory;

  ThrowingScalar(double x = 0) : value(x) {
    if (++constructions == throw_at) throw scalar_exception();
    memory.reset(new int(0));
    ++live;
  }
  ThrowingScalar(const ThrowingScalar& other) : ThrowingScalar(other.value) {}
  ~ThrowingScalar() { --live; }
  ThrowingScalar& operator=(const ThrowingScalar& other) {
    value = ThrowingScalar(other).value;
    return *this;
  }
  explicit operator double() const { return value; }
  explicit operator int() const { return int(value); }

  ThrowingScalar& operator+=(const ThrowingScalar& other) { return *this = value + other.value; }
  ThrowingScalar& operator-=(const ThrowingScalar& other) { return *this = value - other.value; }
  ThrowingScalar& operator*=(const ThrowingScalar& other) { return *this = value * other.value; }
  ThrowingScalar& operator/=(const ThrowingScalar& other) { return *this = value / other.value; }
  ThrowingScalar operator-() const { return -value; }
  friend ThrowingScalar operator+(const ThrowingScalar& a, const ThrowingScalar& b) { return a.value + b.value; }
  friend ThrowingScalar operator-(const ThrowingScalar& a, const ThrowingScalar& b) { return a.value - b.value; }
  friend ThrowingScalar operator*(const ThrowingScalar& a, const ThrowingScalar& b) { return a.value * b.value; }
  friend ThrowingScalar operator/(const ThrowingScalar& a, const ThrowingScalar& b) { return a.value / b.value; }
  friend bool operator<(const ThrowingScalar& a, const ThrowingScalar& b) { return a.value < b.value; }
  friend bool operator>(const ThrowingScalar& a, const ThrowingScalar& b) { return a.value > b.value; }
  friend bool operator<=(const ThrowingScalar& a, const ThrowingScalar& b) { return a.value <= b.value; }
  friend bool operator>=(const ThrowingScalar& a, const ThrowingScalar& b) { return a.value >= b.value; }
  friend bool operator==(const ThrowingScalar& a, const ThrowingScalar& b) {
    return numext::equal_strict(a.value, b.value);
  }
  friend bool operator!=(const ThrowingScalar& a, const ThrowingScalar& b) { return !(a == b); }

  friend ThrowingScalar sqrt(const ThrowingScalar& x) { return std::sqrt(x.value); }
  friend ThrowingScalar abs(const ThrowingScalar& x) { return std::abs(x.value); }
  friend ThrowingScalar log(const ThrowingScalar& x) { return std::log(x.value); }
  friend bool(isfinite)(const ThrowingScalar& x) { return (std::isfinite)(x.value); }
  friend bool(isnan)(const ThrowingScalar& x) { return (std::isnan)(x.value); }
  friend bool(isinf)(const ThrowingScalar& x) { return (std::isinf)(x.value); }
};
long ThrowingScalar::live = 0;
long ThrowingScalar::constructions = 0;
long ThrowingScalar::throw_at = 0;

}  // namespace solver_torture

namespace std {
template <>
class numeric_limits<solver_torture::ThrowingScalar> : public numeric_limits<double> {};
}  // namespace std

namespace Eigen {
template <>
struct NumTraits<solver_torture::ThrowingScalar> : NumTraits<double> {
  using Real = solver_torture::ThrowingScalar;
  using NonInteger = solver_torture::ThrowingScalar;
  using Nested = solver_torture::ThrowingScalar;
  static constexpr int RequireInitialization = 1;
};
}  // namespace Eigen

namespace solver_torture {

using ThrowingMatrix = Matrix<ThrowingScalar, Dynamic, Dynamic>;

template <typename Derived>
MatrixXd values(const MatrixBase<Derived>& x) {
  return x.unaryExpr([](const ThrowingScalar& s) { return s.value; });
}

// Makes the constructor and compute() throw at the first, the last and random operations. The exception must reach the
// caller, no scalar may leak, and the object must refuse to give results until a compute() has completed.
// result(dec) returns a matrix that depends on the whole decomposition.
template <typename Decomposition, typename Result>
void check_exceptions(const MatrixXd& input, const MatrixXd& previous, const Result& result) {
  ThrowingMatrix a = input.cast<ThrowingScalar>(), other = previous.cast<ThrowingScalar>();
  auto count = [](const auto& f) {
    ThrowingScalar::constructions = 0;
    f();
    return ThrowingScalar::constructions;
  };
  auto throws = [](long at, const auto& f) {
    bool thrown = false;
    ThrowingScalar::constructions = 0;
    ThrowingScalar::throw_at = at;
    try {
      f();
    } catch (const scalar_exception&) {
      thrown = true;
    }
    ThrowingScalar::throw_at = 0;
    return thrown;
  };

  auto construct = [&] { Decomposition dec(a); };
  Decomposition reference(other);
  long construct_count = count(construct), compute_count = count([&] { reference.compute(a); });
  MatrixXd expected = values(result(reference));
  for (int trial = 0; trial < 12; ++trial) {
    auto pick = [trial](long total) {
      return trial < 3 ? trial + 1 : trial < 6 ? total - trial + 3 : internal::random<long>(1, total);
    };
    long live = ThrowingScalar::live;
    VERIFY(throws(pick(construct_count), construct));
    VERIFY_IS_EQUAL(ThrowingScalar::live, live);
    {
      Decomposition dec(other);
      VERIFY(throws(pick(compute_count), [&] { dec.compute(a); }));
      VERIFY_RAISES_ASSERT(result(dec));
      dec.compute(a);
      VERIFY_IS_APPROX(values(result(dec)), expected);
    }
    VERIFY_IS_EQUAL(ThrowingScalar::live, live);
  }
}

template <template <typename> class Decomposition, Shape Kind, typename Result>
void torture_exceptions(const Result& result, int largest = 50) {
  auto matrix = [](Index n) -> MatrixXd {
    return Kind == Definite ? definite_matrix<MatrixXd>(n) : general_matrix<MatrixXd>(n, n);
  };
  for (int n : {5, largest}) {
    // With the memory of a decomposition of the same size, and with that of another size, which is replaced.
    check_exceptions<Decomposition<ThrowingMatrix>>(matrix(n), matrix(n), result);
    check_exceptions<Decomposition<ThrowingMatrix>>(matrix(n), matrix(n + 3), result);
  }
}

// Decomposes the pencil (a, b) with a fixed b, with the interface of a decomposition of a alone.
template <typename Decomposition>
class WithSecondMatrix : public Decomposition {
 public:
  explicit WithSecondMatrix(const ThrowingMatrix& a) : m_b(ThrowingMatrix::Identity(a.rows(), a.cols())) {
    m_b.diagonal(1).setConstant(ThrowingScalar(0.25));
    m_b.diagonal(-1).setConstant(ThrowingScalar(0.25));
    compute(a);
  }
  // Without a copy of b, which could throw before the solver is called.
  void compute(const ThrowingMatrix& a) { Decomposition::compute(a, m_b.topLeftCorner(a.rows(), a.cols())); }

 private:
  ThrowingMatrix m_b;
};

template <template <typename> class Decomposition, Shape Kind>
void torture_solver_exceptions() {
  torture_exceptions<Decomposition, Kind>(
      [](const auto& dec) -> ThrowingMatrix { return dec.solve(ThrowingMatrix::Identity(dec.rows(), 2)); });
}

#else

using ThrowingMatrix = MatrixXd;

template <template <typename> class Decomposition, Shape Kind, typename Result>
void torture_exceptions(const Result&, int = 50) {}
template <template <typename> class Decomposition, Shape Kind>
void torture_solver_exceptions() {}

#endif

}  // namespace solver_torture

#endif  // EIGEN_TEST_SOLVER_TORTURE_H
