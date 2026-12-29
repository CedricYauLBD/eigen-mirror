// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// GEQP3: Householder QR with column pivoting of an m-by-n matrix, m >= n.
// ColPivHouseholderQR<Ref<M>> in place against ?geqp3, set up as GEQRF is.
// EIGEN_BENCH_REFERENCE_FAMILY: lapack
//
// Both arms are charged GEQRF's count: the column norms add O(m*n) to O(m*n^2).

#include <Eigen/Core>
#include <Eigen/Householder>
#include <Eigen/QR>
#include <algorithm>
#include <array>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
// The complex routines take a real workspace of 2*n that the real ones do not.
void sgeqp3_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, float* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* jpvt, float* tau, float* work, const eigen_bench::BlasInt* lwork,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(sgeqp3);
void dgeqp3_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, double* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* jpvt, double* tau, double* work, const eigen_bench::BlasInt* lwork,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(dgeqp3);
void cgeqp3_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, std::complex<float>* a,
             const eigen_bench::BlasInt* lda, eigen_bench::BlasInt* jpvt, std::complex<float>* tau,
             std::complex<float>* work, const eigen_bench::BlasInt* lwork, float* rwork, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(cgeqp3);
void zgeqp3_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, std::complex<double>* a,
             const eigen_bench::BlasInt* lda, eigen_bench::BlasInt* jpvt, std::complex<double>* tau,
             std::complex<double>* work, const eigen_bench::BlasInt* lwork, double* rwork, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(zgeqp3);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

using Permutation = Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic>;

// Both kernels leave R in the upper triangle of the destination and the
// Householder vectors below it, report P such that A*P = Q*R, and can apply Q
// to a vector for the check.
template <typename Scalar>
class EigenGeqp3Kernel {
 public:
  // Binds to `out`, which must already hold the operand: the constructor
  // factorizes what it is given.
  explicit EigenGeqp3Kernel(ColMatrix<Scalar>& out) : qr_(out) {}

  void operator()(const ColMatrix<Scalar>& a) { qr_.compute(a); }

  Permutation permutation() const { return qr_.colsPermutation(); }

  ColVector<Scalar> applyQ(const ColVector<Scalar>& v) const { return qr_.householderQ() * v; }

 private:
  Eigen::ColPivHouseholderQR<Eigen::Ref<ColMatrix<Scalar>>> qr_;
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceGeqp3(BlasInt m, BlasInt n, float* a, BlasInt* jpvt, float* tau, float* work, BlasInt lwork,
                           float* /*rwork*/, BlasInt* info) {
  sgeqp3_(&m, &n, a, &m, jpvt, tau, work, &lwork, info);
}
static void referenceGeqp3(BlasInt m, BlasInt n, double* a, BlasInt* jpvt, double* tau, double* work, BlasInt lwork,
                           double* /*rwork*/, BlasInt* info) {
  dgeqp3_(&m, &n, a, &m, jpvt, tau, work, &lwork, info);
}
static void referenceGeqp3(BlasInt m, BlasInt n, std::complex<float>* a, BlasInt* jpvt, std::complex<float>* tau,
                           std::complex<float>* work, BlasInt lwork, float* rwork, BlasInt* info) {
  cgeqp3_(&m, &n, a, &m, jpvt, tau, work, &lwork, rwork, info);
}
static void referenceGeqp3(BlasInt m, BlasInt n, std::complex<double>* a, BlasInt* jpvt, std::complex<double>* tau,
                           std::complex<double>* work, BlasInt lwork, double* rwork, BlasInt* info) {
  zgeqp3_(&m, &n, a, &m, jpvt, tau, work, &lwork, rwork, info);
}

template <typename Scalar>
class ReferenceGeqp3Kernel {
 public:
  explicit ReferenceGeqp3Kernel(ColMatrix<Scalar>& out)
      : out_(out), jpvt_(out.cols()), tau_(out.cols()), rwork_(2 * out.cols()) {
    // Workspace query: lwork = -1 returns the optimal size in work[0] and
    // reads nothing else.
    Scalar query = Scalar(0);
    BlasInt info = 0;
    referenceGeqp3(rows(), cols(), out_.data(), jpvt_.data(), tau_.data(), &query, -1, rwork_.data(), &info);
    work_.resize(std::max<Index>(1, static_cast<Index>(Eigen::numext::real(query))));
  }

  void operator()(const ColMatrix<Scalar>& a) {
    // The same copy the Eigen arm makes, deliberately.
    out_ = a;
    // A nonzero jpvt(j) on entry pins column j to the front, so every call
    // must clear what the previous one returned.
    jpvt_.setZero();
    BlasInt info = 0;
    referenceGeqp3(rows(), cols(), out_.data(), jpvt_.data(), tau_.data(), work_.data(),
                   static_cast<BlasInt>(work_.size()), rwork_.data(), &info);
    benchmark::DoNotOptimize(info);
  }

  Permutation permutation() const {
    // Column j of A*P is column jpvt(j) of A, 1-based: the indices of an Eigen
    // permutation applied on the right.
    Permutation p(jpvt_.size());
    p.indices() = (jpvt_.template cast<int>().array() - 1).matrix();
    return p;
  }

  ColVector<Scalar> applyQ(const ColVector<Scalar>& v) const {
    // The storage and the Q of ?geqrf; see bench_geqrf_compare.cpp.
    return Eigen::householderSequence(out_, tau_) * v;
  }

 private:
  BlasInt rows() const { return static_cast<BlasInt>(out_.rows()); }
  BlasInt cols() const { return static_cast<BlasInt>(out_.cols()); }

  ColMatrix<Scalar>& out_;
  Eigen::Matrix<BlasInt, Eigen::Dynamic, 1> jpvt_;
  ColVector<Scalar> tau_;
  ColVector<Scalar> work_;
  ColVector<typename Eigen::NumTraits<Scalar>::Real> rwork_;
};
#endif

template <typename Scalar, typename Kernel>
static void runGeqp3(benchmark::State& state) {
  const Index m = static_cast<Index>(state.range(0));
  const Index n = static_cast<Index>(state.range(1));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, m, n)) return;

  // The operand and the destination.
  const double operand_bytes =
      2.0 * static_cast<double>(sizeof(Scalar)) * static_cast<double>(m) * static_cast<double>(n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // A random operand has full rank: the pivoting reorders columns and the
  // factorization runs all n steps.
  auto& cell = eigen_bench::reusedKernelCell<Kernel>({m, n}, [m, n]() -> ColMatrix<Scalar> {
    return eigen_bench::OperandStream({m, n}).matrix<Scalar>(m, n);
  });
  const ColMatrix<Scalar>& a = cell.a;
  ColMatrix<Scalar>& out = cell.out;
  Kernel& kernel = cell.kernel;

  static eigen_bench::ValidatedShapes<std::array<Index, 2>> validated;
  const std::array<Index, 2> shape = {m, n};
  if (!validated.contains(shape)) {
    // Q*(R*x) against A*(P*x) for a random x: O(m*n) through the Householder
    // vectors instead of forming Q.
    kernel(a);
    const ColVector<Scalar> x = ColVector<Scalar>::Random(n);
    ColVector<Scalar> rx = ColVector<Scalar>::Zero(m);
    rx.head(n) = out.topRows(n).template triangularView<Eigen::Upper>() * x;
    const ColVector<Scalar> expected = a * (kernel.permutation() * x).eval();
    const ColVector<Scalar> actual = kernel.applyQ(rx);

    if (!eigen_bench::agreesWithEigen(expected, actual, m)) {
      state.SkipWithError("geqp3 result disagrees with Eigen at m:" + std::to_string(m) + " n:" + std::to_string(n));
      return;
    }
    validated.insert(shape);
  }

  for (auto _ : state) {
    kernel(a);
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::geqrfFlops<Scalar>(m, n));
}

template <typename Scalar>
static void BM_Geqp3Eigen(benchmark::State& state) {
  runGeqp3<Scalar, EigenGeqp3Kernel<Scalar>>(state);
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_Geqp3Reference(benchmark::State& state) {
  runGeqp3<Scalar, ReferenceGeqp3Kernel<Scalar>>(state);
}
#endif

// Every shape has m >= n, the case the flop count is for.
static const std::vector<std::string> kGeqp3DimNames = {"m", "n"};
// clang-format off
#define GEQP3_POINT(...)                                                               \
  REGISTER_COMPARISON_SCALARS(GEQP3, BM_Geqp3Eigen, BM_Geqp3Reference, kGeqp3DimNames, \
                              eigen_bench::geqrfFlops, __VA_ARGS__)
#define GEQP3_SQUARE(n) GEQP3_POINT(n, n)
// GEQRF's shapes without the squares above 4096, whose operands already exceed
// the caches, and without 10000 x 4000. Eigen's column-pivoted QR is unblocked,
// so those cells cost minutes per call: 4097 x 4097 and 10000 x 4000 alone took
// half or more of a run's timed calls.
EIGEN_BENCH_SIZES_TO_4096(GEQP3_SQUARE) EIGEN_BENCH_SIZES_ALIASING(GEQP3_SQUARE)
/* tall and skinny */
GEQP3_POINT(4096,8) GEQP3_POINT(4096,64) GEQP3_POINT(4096,256) GEQP3_POINT(4096,1024)
GEQP3_POINT(10000,8) GEQP3_POINT(10000,100) GEQP3_POINT(10000,1000)
GEQP3_POINT(100000,8) GEQP3_POINT(100000,64) GEQP3_POINT(100000,256)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
