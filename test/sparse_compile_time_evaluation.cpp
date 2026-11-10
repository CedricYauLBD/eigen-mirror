// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Constant evaluation of sparse matrices and the sparse solvers. Like compile_time_evaluation, this test is strictly
// compile-time: main.h adds instrumentation that constant evaluation rejects.

#include <Eigen/Sparse>
#include <Eigen/SparseQR>
#include <Eigen/IterativeLinearSolvers>
#include <vector>

using namespace Eigen;

// Sparse storage is allocated on the heap, which constant evaluation allows from C++20.
#if EIGEN_COMP_CXXVER >= 20 && defined(__cpp_lib_constexpr_dynamic_alloc)

// The tridiagonal matrix with 4 on the diagonal and -1 off it, which is symmetric positive definite.
template <typename SparseMatrixType>
constexpr SparseMatrixType laplacian(Index n) {
  std::vector<Triplet<double>> triplets;
  for (Index i = 0; i < n; ++i) {
    triplets.emplace_back(i, i, 4.0);
    if (i > 0) triplets.emplace_back(i, i - 1, -1.0);
    if (i + 1 < n) triplets.emplace_back(i, i + 1, -1.0);
  }
  SparseMatrixType a(n, n);
  a.setFromTriplets(triplets.begin(), triplets.end());
  return a;
}

constexpr bool sparse_basics() {
  SparseMatrix<double> a(3, 3);
  a.insert(0, 0) = 2;
  a.insert(1, 2) = 3;
  a.coeffRef(2, 1) += 4;
  a.makeCompressed();
  bool ok = a.nonZeros() == 3 && a.coeff(1, 2) == 3 && a.coeff(2, 2) == 0 && a.sum() == 9;
  const Vector3d v(1, 2, 3);
  ok = ok && (a * v).isApprox(Vector3d(2, 9, 8));
  const SparseMatrix<double> at = a.transpose();
  ok = ok && at.coeff(2, 1) == 3 && at.coeff(1, 2) == 4;
  const SparseMatrix<double> sum = a + at;
  ok = ok && sum.coeff(1, 2) == 7;
  const SparseMatrix<double> product = a * at;
  ok = ok && MatrixXd(product).isApprox(MatrixXd(a) * MatrixXd(at));
  SparseMatrix<double, RowMajor> row_major = a;
  ok = ok && row_major.coeff(2, 1) == 4;
  SparseVector<double> sv(5);
  sv.insert(3) = 1.5;
  sv.coeffRef(1) = -2;
  ok = ok && sv.nonZeros() == 2 && sv.sum() == -0.5 && sv.dot(sv) == 6.25;
  return ok;
}

static_assert(sparse_basics());

// An uncompressed matrix makes Ref<const SparseMatrix, StandardCompressedFormat> hold a compressed copy, and a block
// of rows of a column-major matrix iterates across its outer vectors.
constexpr bool refs_and_blocks() {
  SparseMatrix<double> a = laplacian<SparseMatrix<double>>(5);
  a.uncompress();
  const Ref<const SparseMatrix<double>, StandardCompressedFormat> ref(a);
  bool ok = ref.isCompressed() && ref.nonZeros() == 13 && ref.coeff(3, 2) == -1;
  const SparseMatrix<double, RowMajor> rows = a.middleRows(1, 2);
  ok = ok && rows.nonZeros() == 6 && rows.coeff(0, 1) == 4;
  double sum = 0;
  for (SparseMatrix<double>::InnerIterator it(a, 2); it; ++it) sum += it.value();
  return ok && sum == 2;
}

static_assert(refs_and_blocks());

// Products into destinations without direct access.
template <int Options>
constexpr bool product_into_indirect_destination() {
  SparseMatrix<double, Options> a = laplacian<SparseMatrix<double>>(4);
  const Vector4d x(1, 2, 3, 5);
  const Vector4d expected = MatrixXd(a) * x;
  VectorXd y(4);
  y.reverse().noalias() = a * x;
  bool ok = y.reverse() == expected;
  a.uncompress();
  VectorXd z = VectorXd::Zero(8);
  z(seqN(1, 4, 2)).noalias() += a * x;
  for (Index i = 0; i < 4; ++i) ok = ok && z(2 * i) == 0 && z(2 * i + 1) == expected(i);
  return ok;
}

static_assert(product_into_indirect_destination<ColMajor>());
static_assert(product_into_indirect_destination<RowMajor>());

// Iterators compare by position, and assigning a map rebinds it.
constexpr bool iterator_equality_and_map_assignment() {
  const SparseMatrix<double> a = laplacian<SparseMatrix<double>>(4);
  SparseMatrix<double>::InnerIterator it(a, 1), other(a, 1);
  bool ok = it == other && !(it != other);
  ++other;
  ok = ok && it != other && !(it == other);
  SparseMatrix<double>::ReverseInnerIterator rit(a, 1), rother(a, 1);
  ok = ok && rit == rother;
  --rother;
  ok = ok && rit != rother;

  const SparseMatrix<double> b = 2 * a;
  Map<const SparseMatrix<double>> map(a.rows(), a.cols(), a.nonZeros(), a.outerIndexPtr(), a.innerIndexPtr(),
                                      a.valuePtr());
  const Map<const SparseMatrix<double>> map_b(b.rows(), b.cols(), b.nonZeros(), b.outerIndexPtr(), b.innerIndexPtr(),
                                              b.valuePtr());
  map = map_b;
  return ok && map.valuePtr() == b.valuePtr() && map.coeff(1, 1) == 8;
}

static_assert(iterator_equality_and_map_assignment());

// Each sparse expression is checked against the same expression on the dense copy.
constexpr bool sparse_expressions() {
  const MatrixXd d{{1, 0, 2, 0}, {0, 1e-20, 0, 3}, {4, 0, 5, 0}, {0, 6, 0, 7}};
  SparseMatrix<double> a = d.sparseView();
  bool ok = a.nonZeros() == 8 && MatrixXd(a) == d;
  ok = ok && a.isApprox(SparseMatrix<double>(d.sparseView())) && !a.isApprox(SparseMatrix<double>(2 * a));
  ok = ok && SparseMatrix<double>(d.sparseView(1, 1e-10)).nonZeros() == 7;
  SparseMatrix<double> pruned = a;
  pruned.prune(1, 1e-10);
  ok = ok && pruned.nonZeros() == 7 && pruned.coeff(1, 1) == 0;
  const Vector4d dv(1, 2, 3, 4);
  ok = ok && MatrixXd(SparseMatrix<double>(a * dv.asDiagonal())) == d * dv.asDiagonal();
  ok = ok && MatrixXd(SparseMatrix<double>(dv.asDiagonal() * a)) == dv.asDiagonal() * d;
  PermutationMatrix<Dynamic, Dynamic, int> p(4);
  p.indices() << 2, 0, 3, 1;
  ok = ok && MatrixXd(SparseMatrix<double>(p * a)) == p * d && MatrixXd(SparseMatrix<double>(a * p)) == d * p;
  using SparseMatrixL = SparseMatrix<double, ColMajor, int64_t>;
  ok = ok && MatrixXd(SparseMatrixL(p * a)) == p * d && MatrixXd(SparseMatrixL(a.transpose() * p)) == d.transpose() * p;
  ok = ok && MatrixXd(SparseMatrix<double>(a * a)).isApprox(d * d);
  // twistedBy(P) of the selfadjoint view is P A P^T with A read from one triangle.
  const MatrixXd s = d + d.transpose();
  const SparseMatrix<double> sl = SparseMatrix<double>(s.sparseView()).triangularView<Lower>();
  SparseMatrix<double> twisted;
  twisted = sl.selfadjointView<Lower>().twistedBy(p);
  ok = ok && MatrixXd(twisted).isApprox(p * s * p.transpose());
  const Vector4d v(1, -1, 2, 0.5);
  ok = ok && Vector4d(sl.selfadjointView<Lower>() * v).isApprox(s * v);
  const SparseMatrix<double> full = sl.selfadjointView<Lower>();
  ok = ok && MatrixXd(SparseMatrix<double>(sl.selfadjointView<Lower>() * a)).isApprox(s * d);
  ok = ok && MatrixXd(full) == s;

  // Scaled permutations, and dense triangular and self-adjoint views, against the dense products.
  const ScaledPermutationMatrix<double, Dynamic> sp = p * dv.asDiagonal();
  const MatrixXd spd = sp.toDenseMatrix();
  ok = ok && MatrixXd(a * sp) == d * spd && MatrixXd(sp * a) == spd * d;
  const MatrixXd upper = d.triangularView<Upper>();
  ok = ok && MatrixXd(a * d.triangularView<Upper>()) == d * upper &&
       MatrixXd(d.triangularView<Upper>() * a) == upper * d &&
       MatrixXd(sl.selfadjointView<Lower>() * d.triangularView<Upper>()).isApprox(s * upper) &&
       MatrixXd(d.triangularView<Upper>() * sl.selfadjointView<Lower>()).isApprox(upper * s);
  return ok;
}

static_assert(sparse_expressions());

// dst += src and dst -= src for a sparse src in the storage order of dst, a product, a scaled product and a pruned
// product, with dst in either storage order, against the same updates on dense copies.
template <int DstOrder>
constexpr bool sparse_compound_assignment() {
  const MatrixXd d{{1, 0, 2}, {0, 3, 0}, {4, 0, 5}};
  const MatrixXd e{{0, 1, 0}, {2, 0, 0}, {0, 0, 3}};
  const SparseMatrix<double> a = d.sparseView();
  const SparseMatrix<double> b = e.sparseView();
  SparseMatrix<double, DstOrder> c = b;
  MatrixXd expected = e;
  c += SparseMatrix<double, DstOrder>(a);
  c -= SparseMatrix<double, DstOrder>(b);
  expected += d - e;
  c += a * b;
  c -= a * a;
  expected += d * e - d * d;
  c += 2.0 * (a * b);
  c -= (a * b) * 0.5;
  expected += 1.5 * d * e;
  c += (a * a).pruned();
  c -= (a * b).pruned();
  expected += d * d - d * e;
  return MatrixXd(c).isApprox(expected);
}

static_assert(sparse_compound_assignment<ColMajor>());
static_assert(sparse_compound_assignment<RowMajor>());

// A diagonal is assigned from an owning vector, from a strided expression after a range check, and from a copy when
// it reads the destination.
constexpr bool sparse_diagonals_and_transpositions() {
  const MatrixXd d{{1, 0, 2, 0}, {0, 3, 0, 4}, {5, 0, 6, 0}, {0, 7, 0, 8}};
  const SparseMatrix<double> a = d.sparseView();
  const Vector4d dv(1, 2, 3, 4);
  SparseMatrix<double> diag;
  diag = dv.asDiagonal();
  bool ok = MatrixXd(diag) == MatrixXd(dv.asDiagonal());
  diag = (2 * dv).asDiagonal();
  ok = ok && MatrixXd(diag) == MatrixXd((2 * dv).asDiagonal());
  SparseMatrix<double> self = a;
  self = self.diagonal().asDiagonal();
  ok = ok && MatrixXd(self) == MatrixXd(d.diagonal().asDiagonal());

  const Transpositions<Dynamic> t(Vector4i(3, 1, 3, 3));
  ok = ok && MatrixXd(SparseMatrix<double>(t * a)) == t * d;
  ok = ok && MatrixXd(SparseMatrix<double>(a * t.transpose())) == d * t.transpose();

  // A row-major expression without arrays takes the iterator path of sparse * dense.
  const SparseMatrix<double, RowMajor> r = a;
  return ok && Vector4d((r + r) * dv) == 2 * d * dv;
}

static_assert(sparse_diagonals_and_transpositions());

// A sparse right-hand side takes the sparse-sparse triangular solve.
constexpr bool sparse_triangular_solve() {
  const MatrixXd l{{2, 0, 0, 0}, {1, 4, 0, 0}, {0, 0, 1, 0}, {3, 0, 1, 8}};
  const SparseMatrix<double> ls = l.sparseView();
  SparseMatrix<double> b(4, 2);
  b.insert(0, 0) = 2;
  b.insert(2, 1) = 3;
  SparseMatrix<double> x = b;
  ls.triangularView<Lower>().solveInPlace(x);
  bool ok = MatrixXd(ls * x).isApprox(MatrixXd(b)) && x.coeff(2, 0) == 0 && x.coeff(0, 1) == 0;
  const SparseMatrix<double> u = ls.transpose();
  SparseMatrix<double> y = b;
  u.triangularView<Upper>().solveInPlace(y);
  return ok && MatrixXd(u * y).isApprox(MatrixXd(b));
}

static_assert(sparse_triangular_solve());

// Blocks of the tiled 4x4 dense matrix, with the zero (0, 1) block left out.
constexpr bool block_sparse() {
  using BSM = BlockSparseMatrix<double, ColMajor, 2, 2>;
  const MatrixXd d{{1, 2, 0, 0}, {3, 4, 0, 0}, {5, 6, 7, 8}, {-1, 2, 0, 9}};
  std::vector<BSM::TripletType> triplets;
  triplets.emplace_back(0, 0, Matrix2d(d.block<2, 2>(0, 0)));
  triplets.emplace_back(1, 0, Matrix2d(d.block<2, 2>(2, 0)));
  triplets.emplace_back(1, 1, Matrix2d(d.block<2, 2>(2, 2)));
  BSM a(2, 2);
  a.setFromTriplets(triplets.begin(), triplets.end());
  bool ok = a.nonZeroBlocks() == 3 && MatrixXd(a.toSparse()) == d && a.coeff(3, 0) == -1;
  const BSM round_trip = BSM::fromSparse(a.toSparse());
  ok = ok && MatrixXd(round_trip.toSparse()) == d;
  const BSM sum = a + a;
  const BSM product = a * a;
  ok = ok && MatrixXd(sum.toSparse()) == 2 * d && MatrixXd(product.toSparse()).isApprox(d * d);
  const BSM at = a.transpose();
  ok = ok && MatrixXd(at.toSparse()) == d.transpose();
  const Vector4d v(1, 2, 3, 4);
  ok = ok && Vector4d(a * v).isApprox(d * v);
  BSM id(2, 2);
  id.setIdentity();
  return ok && MatrixXd(id.toSparse()) == MatrixXd::Identity(4, 4);
}

static_assert(block_sparse());

// A permutation and its inverse assigned to, constructed as and added to a sparse matrix.
constexpr bool permutation_assignment() {
  PermutationMatrix<Dynamic, Dynamic, int> p(3);
  p.indices() = Vector3i(2, 0, 1);
  SparseMatrix<double> a(p);
  bool ok = a.nonZeros() == 3 && a.coeff(2, 0) == 1 && a.coeff(0, 1) == 1 && a.coeff(1, 2) == 1;
  a += p;
  ok = ok && a.coeff(2, 0) == 2;
  a = p.inverse();
  return ok && a.coeff(0, 2) == 1 && a.coeff(1, 0) == 1 && a.coeff(2, 1) == 1;
}

static_assert(permutation_assignment());

// Dense triangular views assigned to, added to and subtracted from sparse matrices.
template <int StorageOrder>
constexpr bool dense_triangular_assignment() {
  using SparseMatrixType = SparseMatrix<double, StorageOrder>;
  const Matrix<double, 3, 4> d{{1, 2, 0, 4}, {5, 6, 7, 8}, {9, 1, 2, 3}};
  const SparseMatrixType upper(d.triangularView<Upper>());
  bool ok = upper.nonZeros() == 9 && MatrixXd(upper) == MatrixXd(d.triangularView<Upper>());
  SparseMatrixType a;
  a = d.triangularView<UnitLower>();
  ok = ok && a.nonZeros() == 6 && MatrixXd(a) == MatrixXd(d.triangularView<UnitLower>());
  a = d.triangularView<StrictlyLower>();
  ok = ok && a.nonZeros() == 3;
  a += d.triangularView<Upper>();
  ok = ok && MatrixXd(a) == d;
  a -= d.triangularView<Upper>();
  return ok && MatrixXd(a) == MatrixXd(d.triangularView<StrictlyLower>());
}

static_assert(dense_triangular_assignment<ColMajor>());
static_assert(dense_triangular_assignment<RowMajor>());

// Inner vectors assigned from another matrix and from the same one. The nonzero count of the target grows, shrinks or
// stays the same, and an uncompressed target can hold the new entries in its reserved room.
template <int Options>
constexpr bool inner_vector_assignment() {
  using SparseMatrixType = SparseMatrix<double, Options>;
  const SparseMatrixType a = laplacian<SparseMatrix<double>>(4);
  const MatrixXd dense = a;
  bool ok = true;
  for (int uncompressed = 0; uncompressed < 2; ++uncompressed) {
    SparseMatrixType b(4, 4);
    b.setIdentity();
    if (uncompressed) b.reserve(Vector4i::Constant(4));
    MatrixXd expected = MatrixXd::Identity(4, 4);
    const auto assign = [&](Index to, const SparseMatrixType& source, const MatrixXd& denseSource, Index from) {
      b.innerVector(to) = source.innerVector(from);
      if (SparseMatrixType::IsRowMajor)
        expected.row(to) = denseSource.row(from).eval();
      else
        expected.col(to) = denseSource.col(from).eval();
      ok = ok && MatrixXd(b) == expected;
    };
    assign(1, a, dense, 1);
    assign(3, a, dense, 2);
    assign(1, a, dense, 0);
    assign(0, b, expected, 3);
    assign(3, b, expected, 1);
    b.innerVectors(0, 2) = a.innerVectors(2, 2);
    if (SparseMatrixType::IsRowMajor)
      expected.topRows(2) = dense.bottomRows(2);
    else
      expected.leftCols(2) = dense.rightCols(2);
    ok = ok && MatrixXd(b) == expected;
  }
  return ok;
}

static_assert(inner_vector_assignment<ColMajor>());
static_assert(inner_vector_assignment<RowMajor>());

#endif

int main() { return 0; }
