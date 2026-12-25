// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/LU>
#include <Eigen/QR>
#include <Eigen/SVD>
#include <Eigen/SparseCholesky>

// A non-trivial copy constructor, move constructor or destructor changes how functions take and return a type by value,
// so apart from the last group these values must match Eigen 5.0.
template <typename T>
constexpr bool is_trivial_for_calls() {
  return std::is_trivially_copy_constructible<T>::value && std::is_trivially_move_constructible<T>::value &&
         std::is_trivially_destructible<T>::value;
}
static_assert(!is_trivial_for_calls<Stride<Dynamic, Dynamic>>(), "Stride changed its ABI");
static_assert(!is_trivial_for_calls<InnerStride<>>(), "InnerStride changed its ABI");
static_assert(!is_trivial_for_calls<OuterStride<>>(), "OuterStride changed its ABI");
static_assert(!is_trivial_for_calls<Map<Matrix3d>>(), "Map of a fixed-size matrix changed its ABI");
static_assert(!is_trivial_for_calls<Map<const MatrixXd>>(), "Map of a dynamic matrix changed its ABI");
static_assert(!is_trivial_for_calls<Map<Quaterniond>>(), "Map of a quaternion changed its ABI");
static_assert(!is_trivial_for_calls<Map<PermutationMatrix<3>>>(), "Map of a permutation changed its ABI");
static_assert(!is_trivial_for_calls<Ref<VectorXd>>(), "Ref of a vector changed its ABI");
static_assert(!is_trivial_for_calls<Ref<MatrixXd>>(), "Ref of a matrix changed its ABI");
static_assert(!is_trivial_for_calls<AlignedBox3d>(), "AlignedBox changed its ABI");
static_assert(!is_trivial_for_calls<LLT<Matrix3d>>(), "Fixed-size LLT changed its ABI");
static_assert(!is_trivial_for_calls<PartialPivLU<Matrix3d>>(), "Fixed-size PartialPivLU changed its ABI");
static_assert(!is_trivial_for_calls<HouseholderQR<Matrix3d>>(), "Fixed-size HouseholderQR changed its ABI");
static_assert(is_trivial_for_calls<Matrix3d>(), "Fixed-size Matrix changed its ABI");
static_assert(is_trivial_for_calls<AngleAxisd>(), "AngleAxis changed its ABI");
static_assert(is_trivial_for_calls<Translation3d>(), "Translation changed its ABI");
static_assert(is_trivial_for_calls<Affine3d>(), "Transform changed its ABI");
// These changed in 6.0.
static_assert(is_trivial_for_calls<Quaternionf>(), "Quaternion should be passed like its members");
static_assert(is_trivial_for_calls<Quaterniond>(), "Quaternion should be passed like its members");
static_assert(is_trivial_for_calls<Hyperplane<double, 3>>(), "Hyperplane should be passed like its members");
static_assert(is_trivial_for_calls<ParametrizedLine<double, 3>>(),
              "ParametrizedLine should be passed like its members");

// Copying these types can allocate, so a move that falls back to a copy is not noexcept.
template <typename T>
constexpr bool has_nothrow_move() {
  return std::is_nothrow_move_constructible<T>::value && std::is_nothrow_move_assignable<T>::value;
}
static_assert(has_nothrow_move<AlignedBox<double, Dynamic>>(), "AlignedBox should be nothrow movable");
static_assert(has_nothrow_move<Hyperplane<double, Dynamic>>(), "Hyperplane should be nothrow movable");
static_assert(has_nothrow_move<ParametrizedLine<double, Dynamic>>(), "ParametrizedLine should be nothrow movable");
static_assert(has_nothrow_move<LLT<MatrixXd>>(), "LLT should be nothrow movable");

// The user-provided copy constructor of Stride keeps what a defaulted one gives.
static_assert(std::is_nothrow_copy_constructible<Stride<Dynamic, Dynamic>>::value, "Stride should be nothrow copyable");
static_assert(std::is_nothrow_copy_constructible<Map<Matrix3d>>::value, "Map should be nothrow copyable");
static_assert(std::is_nothrow_copy_constructible<Ref<VectorXd>>::value, "Ref should be nothrow copyable");
constexpr Stride<Dynamic, Dynamic> stride_source(2, 3);
constexpr Stride<Dynamic, Dynamic> stride_copy(stride_source);
static_assert(stride_copy.outer() == 2 && stride_copy.inner() == 3, "Stride should be constexpr copyable");

static_assert(std::is_trivial<Rotation2D<double>>::value, "Rotation2D should be trivial");
static_assert(std::is_trivial<UniformScaling<double>>::value, "UniformScaling should be trivial");
static_assert(std::is_trivial<JacobiRotation<double>>::value, "JacobiRotation should be trivial");

static_assert(std::is_trivially_copy_constructible<DiagonalMatrix<double, 3>>::value,
              "DiagonalMatrix should be trivially copy constructible");
static_assert(std::is_trivially_copy_constructible<SkewSymmetricMatrix3<double>>::value,
              "SkewSymmetricMatrix3 should be trivially copy constructible");
static_assert(std::is_trivially_move_constructible<SkewSymmetricMatrix3<double>>::value,
              "SkewSymmetricMatrix3 should be trivially move constructible");
static_assert(std::is_trivially_move_constructible<Quaterniond>::value,
              "Quaternion should be trivially move constructible");
static_assert(std::is_trivially_copyable<HouseholderSequence<Matrix3d, Vector3d>>::value,
              "HouseholderSequence should be trivially copyable");
static_assert(std::is_trivially_copy_constructible<SparseMatrix<double>::InnerIterator>::value,
              "SparseMatrix::InnerIterator should be trivially copy constructible");
static_assert(std::is_trivially_move_constructible<SparseMatrix<double>::InnerIterator>::value,
              "SparseMatrix::InnerIterator should be trivially move constructible");
static_assert(std::is_trivially_copy_constructible<SparseVector<double>::InnerIterator>::value,
              "SparseVector::InnerIterator should be trivially copy constructible");

static_assert(std::is_move_constructible<SimplicialLLT<SparseMatrix<double>>>::value,
              "SimplicialLLT should be move constructible");
static_assert(std::is_move_constructible<ConjugateGradient<SparseMatrix<double>, Lower | Upper>>::value,
              "ConjugateGradient should be move constructible");
static_assert(std::is_move_constructible<BiCGSTAB<SparseMatrix<double>>>::value,
              "BiCGSTAB should be move constructible");

using StorageVal = internal::StorageVal<double, int>;
static_assert(std::is_copy_constructible<StorageVal>::value, "StorageVal should remain copy constructible");
static_assert(std::is_move_constructible<StorageVal>::value, "StorageVal should remain move constructible");
static_assert(!std::is_copy_assignable<StorageVal>::value, "StorageVal should not become copy assignable");
static_assert(!std::is_move_assignable<StorageVal>::value, "StorageVal should not become move assignable");

using ConstantXpr = CwiseNullaryOp<internal::scalar_constant_op<double>, Matrix3d>;
using ScaledXpr = decltype(2.0 * std::declval<const Matrix3d&>());
static_assert(!std::is_trivially_copy_constructible<ConstantXpr>::value,
              "CwiseNullaryOp needs a user-provided copy constructor, see #3431");
static_assert(!std::is_trivially_copy_constructible<ScaledXpr>::value,
              "Expressions with a scalar factor should not be trivially copy constructible, see #3431");

SparseMatrix<double> make_spd_matrix() {
  SparseMatrix<double> matrix(3, 3);
  std::vector<Triplet<double>> triplets;
  triplets.push_back(Triplet<double>(0, 0, 4.0));
  triplets.push_back(Triplet<double>(0, 1, -1.0));
  triplets.push_back(Triplet<double>(1, 0, -1.0));
  triplets.push_back(Triplet<double>(1, 1, 4.0));
  triplets.push_back(Triplet<double>(1, 2, -1.0));
  triplets.push_back(Triplet<double>(2, 1, -1.0));
  triplets.push_back(Triplet<double>(2, 2, 3.0));
  matrix.setFromTriplets(triplets.begin(), triplets.end());
  matrix.makeCompressed();
  return matrix;
}

template <typename Solver, typename MatrixType>
Solver move_computed_solver(const MatrixType& matrix) {
  Solver source;
  source.compute(matrix);
  VERIFY_IS_EQUAL(source.info(), Success);
  Solver moved(std::move(source));
  return moved;
}

template <typename = void>
void test_move_initialized_bdcsvd() {
  MatrixXd matrix(3, 3);
  matrix << 4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0;
  VectorXd expected(3);
  expected << 1.0, -2.0, 3.0;
  const VectorXd rhs = matrix * expected;

  using Solver = BDCSVD<MatrixXd, ComputeThinU | ComputeThinV>;
  Solver solver = move_computed_solver<Solver>(matrix);
  const VectorXd actual = solver.solve(rhs);

  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(actual, expected);
}

template <typename = void>
void test_move_initialized_simplicial_llt() {
  const SparseMatrix<double> matrix = make_spd_matrix();
  VectorXd expected(3);
  expected << 1.0, -2.0, 3.0;
  const VectorXd rhs = matrix * expected;

  using Solver = SimplicialLLT<SparseMatrix<double>>;
  Solver solver = move_computed_solver<Solver>(matrix);
  const VectorXd actual = solver.solve(rhs);

  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(actual, expected);
}

template <typename Solver>
void test_move_initialized_iterative_solver() {
  const SparseMatrix<double> matrix = make_spd_matrix();
  VectorXd expected(3);
  expected << 1.0, -2.0, 3.0;
  const VectorXd rhs = matrix * expected;

  Solver solver = move_computed_solver<Solver>(matrix);
  solver.setMaxIterations(100);
  solver.setTolerance(NumTraits<double>::epsilon() * 100);
  const VectorXd actual = solver.solve(rhs);

  VERIFY_IS_EQUAL(solver.info(), Success);
  VERIFY_IS_APPROX(actual, expected);
}

// A copy taken mid-iteration visits the same remaining entries as the original.
template <typename SparseType>
void test_copied_inner_iterator(const SparseType& sparse) {
  typename SparseType::InnerIterator it(sparse, 0);
  ++it;
  typename SparseType::InnerIterator copy(it);
  for (; it; ++it, ++copy) {
    VERIFY(copy);
    VERIFY_IS_EQUAL(copy.index(), it.index());
    VERIFY_IS_EQUAL(copy.value(), it.value());
  }
  VERIFY(!copy);
}

template <typename = void>
void test_copied_inner_iterators() {
  SparseVector<double> vector(6);
  vector.insert(0) = 1.0;
  vector.insert(2) = 2.0;
  vector.insert(5) = 3.0;
  test_copied_inner_iterator(vector);
  test_copied_inner_iterator(make_spd_matrix());
}

EIGEN_DECLARE_TEST(special_members) {
  CALL_SUBTEST_1(test_move_initialized_bdcsvd<>());
  CALL_SUBTEST_2(test_move_initialized_simplicial_llt<>());
  CALL_SUBTEST_3((test_move_initialized_iterative_solver<ConjugateGradient<SparseMatrix<double>, Lower | Upper>>()));
  CALL_SUBTEST_4((test_move_initialized_iterative_solver<BiCGSTAB<SparseMatrix<double>>>()));
  CALL_SUBTEST_5(test_copied_inner_iterators<>());
}
