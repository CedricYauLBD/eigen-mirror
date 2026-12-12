// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for GELS, the least-squares solution of
// an overdetermined full-rank system min ||A*X - B|| through Householder QR,
// A m-by-n with m >= n and B m-by-nrhs.
//
// EIGEN_BENCH_REFERENCE_FAMILY: lapack
//
// ?gels overwrites A with its QR factorization and B with the solution, so the
// reference arm copies both into destinations allocated once. The Eigen arm
// factorizes a copy of A through the in-place HouseholderQR<Ref<MatrixType>>
// bound once per shape, then writes qr.solve(B) to a preallocated X. solve()
// copies B into a temporary it allocates (and, in the blocked application of
// Q^H, a workspace): that is the cost of the expression a user writes, so it is
// timed. ?gels's workspace is queried once per shape.

#include <Eigen/Core>
#include <Eigen/QR>
#include <algorithm>
#include <array>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
void sgels_(const char* trans, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const eigen_bench::BlasInt* nrhs, float* a, const eigen_bench::BlasInt* lda, float* b,
            const eigen_bench::BlasInt* ldb, float* work, const eigen_bench::BlasInt* lwork, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(sgels);
void dgels_(const char* trans, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const eigen_bench::BlasInt* nrhs, double* a, const eigen_bench::BlasInt* lda, double* b,
            const eigen_bench::BlasInt* ldb, double* work, const eigen_bench::BlasInt* lwork,
            eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(dgels);
void cgels_(const char* trans, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const eigen_bench::BlasInt* nrhs, std::complex<float>* a, const eigen_bench::BlasInt* lda,
            std::complex<float>* b, const eigen_bench::BlasInt* ldb, std::complex<float>* work,
            const eigen_bench::BlasInt* lwork, eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(cgels);
void zgels_(const char* trans, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const eigen_bench::BlasInt* nrhs, std::complex<double>* a, const eigen_bench::BlasInt* lda,
            std::complex<double>* b, const eigen_bench::BlasInt* ldb, std::complex<double>* work,
            const eigen_bench::BlasInt* lwork, eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(zgels);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// Both kernels leave the n-by-nrhs solution where solution() finds it.
template <typename Scalar>
class EigenGelsKernel {
 public:
  // Binds to `a_out`, which must already hold the operand: the constructor
  // factorizes what it is given.
  EigenGelsKernel(ColMatrix<Scalar>& a_out, Index nrhs) : qr_(a_out), x_(a_out.cols(), nrhs) {}

  void operator()(const ColMatrix<Scalar>& a, const ColMatrix<Scalar>& b) {
    qr_.compute(a);
    x_ = qr_.solve(b);
  }

  const ColMatrix<Scalar>& solution() const { return x_; }

 private:
  Eigen::HouseholderQR<Eigen::Ref<ColMatrix<Scalar>>> qr_;
  ColMatrix<Scalar> x_;
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceGels(BlasInt m, BlasInt n, BlasInt nrhs, float* a, float* b, float* work, BlasInt lwork,
                          BlasInt* info) {
  const char no_trans = 'N';
  sgels_(&no_trans, &m, &n, &nrhs, a, &m, b, &m, work, &lwork, info);
}
static void referenceGels(BlasInt m, BlasInt n, BlasInt nrhs, double* a, double* b, double* work, BlasInt lwork,
                          BlasInt* info) {
  const char no_trans = 'N';
  dgels_(&no_trans, &m, &n, &nrhs, a, &m, b, &m, work, &lwork, info);
}
static void referenceGels(BlasInt m, BlasInt n, BlasInt nrhs, std::complex<float>* a, std::complex<float>* b,
                          std::complex<float>* work, BlasInt lwork, BlasInt* info) {
  const char no_trans = 'N';
  cgels_(&no_trans, &m, &n, &nrhs, a, &m, b, &m, work, &lwork, info);
}
static void referenceGels(BlasInt m, BlasInt n, BlasInt nrhs, std::complex<double>* a, std::complex<double>* b,
                          std::complex<double>* work, BlasInt lwork, BlasInt* info) {
  const char no_trans = 'N';
  zgels_(&no_trans, &m, &n, &nrhs, a, &m, b, &m, work, &lwork, info);
}

template <typename Scalar>
class ReferenceGelsKernel {
 public:
  ReferenceGelsKernel(ColMatrix<Scalar>& a_out, Index nrhs) : a_out_(a_out), b_out_(a_out.rows(), nrhs) {
    // Workspace query: lwork = -1 returns the optimal size in work[0] and
    // reads nothing else.
    Scalar query = Scalar(0);
    BlasInt info = 0;
    referenceGels(rows(), cols(), rhs(), a_out_.data(), b_out_.data(), &query, -1, &info);
    work_.resize(std::max<Index>(1, static_cast<Index>(Eigen::numext::real(query))));
  }

  void operator()(const ColMatrix<Scalar>& a, const ColMatrix<Scalar>& b) {
    // The same copies the Eigen arm makes, deliberately.
    a_out_ = a;
    b_out_ = b;
    BlasInt info = 0;
    referenceGels(rows(), cols(), rhs(), a_out_.data(), b_out_.data(), work_.data(), static_cast<BlasInt>(work_.size()),
                  &info);
    benchmark::DoNotOptimize(info);
  }

  // The first n rows of B hold the solution; the rest, the residual's
  // components orthogonal to the range of A.
  ColMatrix<Scalar> solution() const { return b_out_.topRows(a_out_.cols()); }

 private:
  BlasInt rows() const { return static_cast<BlasInt>(a_out_.rows()); }
  BlasInt cols() const { return static_cast<BlasInt>(a_out_.cols()); }
  BlasInt rhs() const { return static_cast<BlasInt>(b_out_.cols()); }

  ColMatrix<Scalar>& a_out_;
  ColMatrix<Scalar> b_out_;
  ColVector<Scalar> work_;
};
#endif

template <typename Scalar, typename Kernel>
static void runGels(benchmark::State& state) {
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;

  const Index m = static_cast<Index>(state.range(0));
  const Index n = static_cast<Index>(state.range(1));
  const Index nrhs = static_cast<Index>(state.range(2));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, m, n, nrhs)) return;

  // A and its copy, B and its copy or the temporary solve() makes, and X.
  const double operand_bytes =
      static_cast<double>(sizeof(Scalar)) *
      (2.0 * static_cast<double>(m) * static_cast<double>(n) +
       2.0 * static_cast<double>(m) * static_cast<double>(nrhs) + static_cast<double>(n) * static_cast<double>(nrhs));
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // A random A with 4*sqrt(m) added to the diagonal of its top n rows: the
  // random part has spectral norm about 2*sqrt(m/3), so every singular value
  // lies within a factor of two of the shift and the problem is well
  // conditioned at every shape, square ones included. That lets the check below
  // compare normal equations, whose error grows with the square of the
  // condition number, at a fixed tolerance.
  auto& cell = eigen_bench::reusedKernelCell<Kernel>(
      {m, n, nrhs},
      [m, n]() -> ColMatrix<Scalar> {
        ColMatrix<Scalar> a = eigen_bench::OperandStream({m, n}).matrix<Scalar>(m, n);
        a.topRows(n).diagonal().array() += RealScalar(4) * Eigen::numext::sqrt(RealScalar(m));
        return a;
      },
      nrhs);
  const ColMatrix<Scalar>& a = cell.a;
  ColMatrix<Scalar>& a_out = cell.out;
  Kernel& kernel = cell.kernel;
  const ColMatrix<Scalar> b = eigen_bench::OperandStream({m, n, nrhs}).matrix<Scalar>(m, nrhs);

  static eigen_bench::ValidatedShapes<std::array<Index, 3>> validated;
  const std::array<Index, 3> shape = {m, n, nrhs};
  if (!validated.contains(shape)) {
    // The normal equations A^H A X = A^H B on a random combination y of the
    // right-hand sides: O(m*n + m*nrhs).
    kernel(a, b);
    const ColVector<Scalar> y = ColVector<Scalar>::Random(nrhs);
    const ColVector<Scalar> expected = a.adjoint() * (b * y).eval();
    const ColVector<Scalar> xy = kernel.solution() * y;
    const ColVector<Scalar> actual = a.adjoint() * (a * xy).eval();

    if (!eigen_bench::agreesWithEigen(expected, actual, m)) {
      state.SkipWithError("gels result disagrees with Eigen at m:" + std::to_string(m) + " n:" + std::to_string(n) +
                          " nrhs:" + std::to_string(nrhs));
      return;
    }
    validated.insert(shape);
  }

  for (auto _ : state) {
    kernel(a, b);
    benchmark::DoNotOptimize(a_out.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::gelsFlops<Scalar>(m, n, nrhs));
}

template <typename Scalar>
static void BM_GelsEigen(benchmark::State& state) {
  runGels<Scalar, EigenGelsKernel<Scalar>>(state);
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_GelsReference(benchmark::State& state) {
  runGels<Scalar, ReferenceGelsKernel<Scalar>>(state);
}
#endif

// Every shape has m >= n, the case the flop count is for.
static const std::vector<std::string> kGelsDimNames = {"m", "n", "nrhs"};
// clang-format off
#define GELS_POINT(...) \
  REGISTER_COMPARISON_SCALARS(GELS, BM_GelsEigen, BM_GelsReference, kGelsDimNames, eigen_bench::gelsFlops, __VA_ARGS__)
#define GELS_SINGLE(n) GELS_POINT(n, n, 1)
EIGEN_BENCH_SIZES_SQUARE(GELS_SINGLE)
/* tall and skinny */
GELS_POINT(4096,8,1) GELS_POINT(4096,64,1) GELS_POINT(4096,256,1) GELS_POINT(4096,1024,1)
GELS_POINT(10000,8,1) GELS_POINT(10000,100,1) GELS_POINT(10000,1000,1) GELS_POINT(10000,4000,1)
GELS_POINT(100000,8,1) GELS_POINT(100000,64,1) GELS_POINT(100000,256,1)
/* many right-hand sides */
GELS_POINT(1024,1024,16) GELS_POINT(1024,1024,64) GELS_POINT(1024,1024,256)
GELS_POINT(4096,256,16) GELS_POINT(4096,256,64) GELS_POINT(4096,256,256) GELS_POINT(4096,256,1024)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
