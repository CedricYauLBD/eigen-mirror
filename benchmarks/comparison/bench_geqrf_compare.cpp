// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for GEQRF, the Householder QR
// factorization of an m-by-n matrix with m >= n.
//
// EIGEN_BENCH_REFERENCE_FAMILY: lapack
//
// Destructive, and handled as GETRF is: both arms copy the operand into a
// destination allocated once and factorize the copy, the Eigen arm through the
// in-place HouseholderQR<Ref<MatrixType>> of doc/InplaceDecomposition.dox bound
// to the destination once per shape. LAPACK's tau and work arrays and Eigen's
// coefficient and temporary vectors are all set up once per shape, so neither
// arm allocates inside the timed region.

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
void sgeqrf_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, float* a, const eigen_bench::BlasInt* lda,
             float* tau, float* work, const eigen_bench::BlasInt* lwork, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(sgeqrf);
void dgeqrf_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, double* a, const eigen_bench::BlasInt* lda,
             double* tau, double* work, const eigen_bench::BlasInt* lwork, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(dgeqrf);
void cgeqrf_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, std::complex<float>* a,
             const eigen_bench::BlasInt* lda, std::complex<float>* tau, std::complex<float>* work,
             const eigen_bench::BlasInt* lwork, eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(cgeqrf);
void zgeqrf_(const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n, std::complex<double>* a,
             const eigen_bench::BlasInt* lda, std::complex<double>* tau, std::complex<double>* work,
             const eigen_bench::BlasInt* lwork, eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(zgeqrf);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// Both kernels leave R in the upper triangle of the destination and the
// Householder vectors below it, and can apply Q to a vector for the check.
template <typename Scalar>
class EigenGeqrfKernel {
 public:
  // Binds to `out`, which must already hold the operand: the constructor
  // factorizes what it is given.
  explicit EigenGeqrfKernel(ColMatrix<Scalar>& out) : qr_(out) {}

  void operator()(const ColMatrix<Scalar>& a) { qr_.compute(a); }

  ColVector<Scalar> applyQ(const ColVector<Scalar>& v) const { return qr_.householderQ() * v; }

 private:
  Eigen::HouseholderQR<Eigen::Ref<ColMatrix<Scalar>>> qr_;
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceGeqrf(BlasInt m, BlasInt n, float* a, float* tau, float* work, BlasInt lwork, BlasInt* info) {
  sgeqrf_(&m, &n, a, &m, tau, work, &lwork, info);
}
static void referenceGeqrf(BlasInt m, BlasInt n, double* a, double* tau, double* work, BlasInt lwork, BlasInt* info) {
  dgeqrf_(&m, &n, a, &m, tau, work, &lwork, info);
}
static void referenceGeqrf(BlasInt m, BlasInt n, std::complex<float>* a, std::complex<float>* tau,
                           std::complex<float>* work, BlasInt lwork, BlasInt* info) {
  cgeqrf_(&m, &n, a, &m, tau, work, &lwork, info);
}
static void referenceGeqrf(BlasInt m, BlasInt n, std::complex<double>* a, std::complex<double>* tau,
                           std::complex<double>* work, BlasInt lwork, BlasInt* info) {
  zgeqrf_(&m, &n, a, &m, tau, work, &lwork, info);
}

template <typename Scalar>
class ReferenceGeqrfKernel {
 public:
  explicit ReferenceGeqrfKernel(ColMatrix<Scalar>& out) : out_(out), tau_(out.cols()) {
    // Workspace query: lwork = -1 returns the optimal size in work[0] and
    // reads nothing else.
    Scalar query = Scalar(0);
    BlasInt info = 0;
    referenceGeqrf(rows(), cols(), out_.data(), tau_.data(), &query, -1, &info);
    work_.resize(std::max<Index>(1, static_cast<Index>(Eigen::numext::real(query))));
  }

  void operator()(const ColMatrix<Scalar>& a) {
    // The same copy the Eigen arm makes, deliberately.
    out_ = a;
    BlasInt info = 0;
    referenceGeqrf(rows(), cols(), out_.data(), tau_.data(), work_.data(), static_cast<BlasInt>(work_.size()), &info);
    benchmark::DoNotOptimize(info);
  }

  ColVector<Scalar> applyQ(const ColVector<Scalar>& v) const {
    // ?geqrf's Q is the product of the (I - tau_i v_i v_i^H) with v_i stored
    // below the diagonal, which is what householderSequence builds from that
    // storage.
    return Eigen::householderSequence(out_, tau_) * v;
  }

 private:
  BlasInt rows() const { return static_cast<BlasInt>(out_.rows()); }
  BlasInt cols() const { return static_cast<BlasInt>(out_.cols()); }

  ColMatrix<Scalar>& out_;
  ColVector<Scalar> tau_;
  ColVector<Scalar> work_;
};
#endif

template <typename Scalar, typename Kernel>
static void runGeqrf(benchmark::State& state) {
  const Index m = static_cast<Index>(state.range(0));
  const Index n = static_cast<Index>(state.range(1));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, m, n)) return;

  // The operand and the destination.
  const double operand_bytes =
      2.0 * static_cast<double>(sizeof(Scalar)) * static_cast<double>(m) * static_cast<double>(n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  auto& cell = eigen_bench::reusedKernelCell<Kernel>({m, n}, [m, n]() -> ColMatrix<Scalar> {
    return eigen_bench::OperandStream({m, n}).matrix<Scalar>(m, n);
  });
  const ColMatrix<Scalar>& a = cell.a;
  ColMatrix<Scalar>& out = cell.out;
  Kernel& kernel = cell.kernel;

  static eigen_bench::ValidatedShapes<std::array<Index, 2>> validated;
  const std::array<Index, 2> shape = {m, n};
  if (!validated.contains(shape)) {
    // Q*(R*x) against A*x for a random x: O(m*n) through the Householder
    // vectors instead of forming Q.
    kernel(a);
    const ColVector<Scalar> x = ColVector<Scalar>::Random(n);
    ColVector<Scalar> rx = ColVector<Scalar>::Zero(m);
    rx.head(n) = out.topRows(n).template triangularView<Eigen::Upper>() * x;
    const ColVector<Scalar> expected = a * x;
    const ColVector<Scalar> actual = kernel.applyQ(rx);

    if (!eigen_bench::agreesWithEigen(expected, actual, m)) {
      state.SkipWithError("geqrf result disagrees with Eigen at m:" + std::to_string(m) + " n:" + std::to_string(n));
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
static void BM_GeqrfEigen(benchmark::State& state) {
  runGeqrf<Scalar, EigenGeqrfKernel<Scalar>>(state);
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_GeqrfReference(benchmark::State& state) {
  runGeqrf<Scalar, ReferenceGeqrfKernel<Scalar>>(state);
}
#endif

// Every shape has m >= n, the case the flop count is for.
static const std::vector<std::string> kGeqrfDimNames = {"m", "n"};
// clang-format off
#define GEQRF_POINT(...)                                                               \
  REGISTER_COMPARISON_SCALARS(GEQRF, BM_GeqrfEigen, BM_GeqrfReference, kGeqrfDimNames, \
                              eigen_bench::geqrfFlops, __VA_ARGS__)
#define GEQRF_SQUARE(n) GEQRF_POINT(n, n)
EIGEN_BENCH_SIZES_SQUARE(GEQRF_SQUARE)
/* tall and skinny */
GEQRF_POINT(4096,8) GEQRF_POINT(4096,64) GEQRF_POINT(4096,256) GEQRF_POINT(4096,1024)
GEQRF_POINT(10000,8) GEQRF_POINT(10000,100) GEQRF_POINT(10000,1000) GEQRF_POINT(10000,4000)
GEQRF_POINT(100000,8) GEQRF_POINT(100000,64) GEQRF_POINT(100000,256)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
