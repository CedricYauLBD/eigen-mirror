// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for SYTRF (HETRF for a complex scalar),
// the Bunch-Kaufman factorization of a symmetric (Hermitian) indefinite matrix.
//
// EIGEN_BENCH_REFERENCE_FAMILY: lapack
//
// Destructive, and handled as GETRF is: both arms copy the operand into a
// destination allocated once and factorize the copy, the Eigen arm through the
// in-place BunchKaufman<Ref<MatrixType>> bound to the destination once per
// shape. LAPACK's pivot and work arrays and Eigen's transpositions and panel
// workspace are set up once per shape, so neither arm allocates inside the
// timed region.

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <complex>
#include <string>
#include <utility>
#include <vector>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
// A complex self-adjoint matrix is Hermitian, so its reference is ?hetrf.
extern "C" {
void ssytrf_(const char* uplo, const eigen_bench::BlasInt* n, float* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* ipiv, float* work, const eigen_bench::BlasInt* lwork, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(ssytrf);
void dsytrf_(const char* uplo, const eigen_bench::BlasInt* n, double* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* ipiv, double* work, const eigen_bench::BlasInt* lwork, eigen_bench::BlasInt* info)
    EIGEN_BENCH_FORTRAN_SYMBOL(dsytrf);
void chetrf_(const char* uplo, const eigen_bench::BlasInt* n, std::complex<float>* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* ipiv, std::complex<float>* work, const eigen_bench::BlasInt* lwork,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(chetrf);
void zhetrf_(const char* uplo, const eigen_bench::BlasInt* n, std::complex<double>* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* ipiv, std::complex<double>* work, const eigen_bench::BlasInt* lwork,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(zhetrf);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// D is Hermitian, so its diagonal is real whatever imaginary part the storage holds.
template <typename Scalar>
static Scalar realPart(Scalar value) {
  return Scalar(Eigen::numext::real(value));
}

// The 2x2 block of D at rows k and k+1, [d11 conj(d21); d21 d22], applied to
// entries k and k+1 of v.
template <typename Scalar>
static void applyBlock2x2(Scalar d11, Scalar d21, Scalar d22, ColVector<Scalar>& v, Index k) {
  const Scalar v0 = v(k), v1 = v(k + 1);
  v(k) = d11 * v0 + Eigen::numext::conj(d21) * v1;
  v(k + 1) = d21 * v0 + d22 * v1;
}

// Both kernels factorize the lower triangle of the destination and can apply
// the factored matrix to a vector for the check; the two store the factors
// differently, so each applies its own.
template <typename Scalar>
class EigenSytrfKernel {
 public:
  // Binds to `out`, which must already hold the operand: the constructor
  // factorizes what it is given.
  explicit EigenSytrfKernel(ColMatrix<Scalar>& out) : bk_(out) {}

  void operator()(const ColMatrix<Scalar>& a) { bk_.compute(a); }

  // P^T L D L^H P x (BunchKaufman's convention P A P^T = L D L^H).
  ColVector<Scalar> apply(const ColVector<Scalar>& x) const {
    const ColVector<Scalar> px = bk_.transpositionsP() * x;
    ColVector<Scalar> v = bk_.matrixL().adjoint() * px;
    const Index n = v.size();
    for (Index k = 0; k < n;) {
      if (k + 1 < n && bk_.subDiagonal()(k) != Scalar(0)) {
        applyBlock2x2(realPart(bk_.vectorD()(k)), bk_.subDiagonal()(k), realPart(bk_.vectorD()(k + 1)), v, k);
        k += 2;
      } else {
        v(k) *= realPart(bk_.vectorD()(k));
        k += 1;
      }
    }
    const ColVector<Scalar> lv = bk_.matrixL() * v;
    return bk_.transpositionsP().transpose() * lv;
  }

 private:
  Eigen::BunchKaufman<Eigen::Ref<ColMatrix<Scalar>>> bk_;
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceSytrf(BlasInt n, float* a, BlasInt* ipiv, float* work, BlasInt lwork, BlasInt* info) {
  const char lower = 'L';
  ssytrf_(&lower, &n, a, &n, ipiv, work, &lwork, info);
}
static void referenceSytrf(BlasInt n, double* a, BlasInt* ipiv, double* work, BlasInt lwork, BlasInt* info) {
  const char lower = 'L';
  dsytrf_(&lower, &n, a, &n, ipiv, work, &lwork, info);
}
static void referenceSytrf(BlasInt n, std::complex<float>* a, BlasInt* ipiv, std::complex<float>* work, BlasInt lwork,
                           BlasInt* info) {
  const char lower = 'L';
  chetrf_(&lower, &n, a, &n, ipiv, work, &lwork, info);
}
static void referenceSytrf(BlasInt n, std::complex<double>* a, BlasInt* ipiv, std::complex<double>* work, BlasInt lwork,
                           BlasInt* info) {
  const char lower = 'L';
  zhetrf_(&lower, &n, a, &n, ipiv, work, &lwork, info);
}

template <typename Scalar>
class ReferenceSytrfKernel {
 public:
  explicit ReferenceSytrfKernel(ColMatrix<Scalar>& out) : out_(out), ipiv_(out.rows()) {
    // Workspace query: lwork = -1 returns the optimal size in work[0] and
    // reads nothing else.
    Scalar query = Scalar(0);
    BlasInt info = 0;
    referenceSytrf(order(), out_.data(), ipiv_.data(), &query, -1, &info);
    work_.resize(std::max<Index>(1, static_cast<Index>(Eigen::numext::real(query))));
  }

  void operator()(const ColMatrix<Scalar>& a) {
    // The same copy the Eigen arm makes, deliberately.
    out_ = a;
    BlasInt info = 0;
    referenceSytrf(order(), out_.data(), ipiv_.data(), work_.data(), static_cast<BlasInt>(work_.size()), &info);
    benchmark::DoNotOptimize(info);
  }

  // L D L^H x with L = P(1) L(1) P(2) L(2) ..., the lower-triangle storage of
  // the ?sytrf documentation: ipiv(k) > 0 marks a 1x1 block with rows k and
  // ipiv(k) interchanged; ipiv(k) = ipiv(k+1) < 0 a 2x2 block with rows k+1
  // and -ipiv(k) interchanged. L(k) is the identity but for the multipliers
  // below the block, in the columns of the block.
  ColVector<Scalar> apply(const ColVector<Scalar>& x) const {
    const Index n = out_.rows();
    ColVector<Scalar> v = x;
    // L^H x = ... L(2)^H P(2) L(1)^H P(1) x.
    for (Index k = 0; k < n; k += blockSize(k)) {
      const Index s = blockSize(k);
      std::swap(v(k + s - 1), v(partner(k)));
      if (k + s < n) v.segment(k, s) += out_.block(k + s, k, n - k - s, s).adjoint() * v.tail(n - k - s);
    }
    for (Index k = 0; k < n; k += blockSize(k)) {
      if (blockSize(k) == 2) {
        applyBlock2x2(realPart(out_(k, k)), out_(k + 1, k), realPart(out_(k + 1, k + 1)), v, k);
      } else {
        v(k) *= realPart(out_(k, k));
      }
    }
    // L v = P(1) L(1) (P(2) L(2) (... v)), the blocks in reverse order.
    std::vector<Index> block_starts;
    for (Index k = 0; k < n; k += blockSize(k)) block_starts.push_back(k);
    for (auto it = block_starts.rbegin(); it != block_starts.rend(); ++it) {
      const Index k = *it, s = blockSize(k);
      if (k + s < n) v.tail(n - k - s) += out_.block(k + s, k, n - k - s, s) * v.segment(k, s);
      std::swap(v(k + s - 1), v(partner(k)));
    }
    return v;
  }

 private:
  BlasInt order() const { return static_cast<BlasInt>(out_.rows()); }
  Index blockSize(Index k) const { return ipiv_(k) > 0 ? 1 : 2; }
  // The 0-based row interchanged with the block's last row.
  Index partner(Index k) const { return static_cast<Index>(ipiv_(k) > 0 ? ipiv_(k) : -ipiv_(k)) - 1; }

  ColMatrix<Scalar>& out_;
  Eigen::Matrix<BlasInt, Eigen::Dynamic, 1> ipiv_;
  ColVector<Scalar> work_;
};
#endif

template <typename Scalar, typename Kernel>
static void runSytrf(benchmark::State& state) {
  const Index n = static_cast<Index>(state.range(0));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n)) return;

  // The operand and the destination, or the operand and its generator during
  // the fill.
  const double operand_bytes =
      2.0 * static_cast<double>(sizeof(Scalar)) * static_cast<double>(n) * static_cast<double>(n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // A dense random Hermitian operand, indefinite, with no diagonal shift, so
  // that the pivoting takes 2x2 blocks and interchanges as a general indefinite
  // matrix makes it. z + conj(z) leaves the diagonal real. The check below is a
  // residual, which conditioning does not affect.
  auto& cell = eigen_bench::reusedKernelCell<Kernel>({n}, [n]() -> ColMatrix<Scalar> {
    const ColMatrix<Scalar> noise = eigen_bench::OperandStream({n}).matrix<Scalar>(n, n);
    return noise + noise.adjoint();
  });
  const ColMatrix<Scalar>& a = cell.a;
  ColMatrix<Scalar>& out = cell.out;
  Kernel& kernel = cell.kernel;

  static eigen_bench::ValidatedShapes<Index> validated;
  if (!validated.contains(n)) {
    // The factored matrix applied to a random x against A*x: O(n^2) instead of
    // forming the product of the factors.
    kernel(a);
    const ColVector<Scalar> x = ColVector<Scalar>::Random(n);
    const ColVector<Scalar> expected = a * x;
    const ColVector<Scalar> actual = kernel.apply(x);

    if (!eigen_bench::agreesWithEigen(expected, actual, n)) {
      state.SkipWithError("sytrf result disagrees with Eigen at n:" + std::to_string(n));
      return;
    }
    validated.insert(n);
  }

  for (auto _ : state) {
    kernel(a);
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::symmetricFactorizationFlops<Scalar>(n));
}

template <typename Scalar>
static void BM_SytrfEigen(benchmark::State& state) {
  runSytrf<Scalar, EigenSytrfKernel<Scalar>>(state);
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_SytrfReference(benchmark::State& state) {
  runSytrf<Scalar, ReferenceSytrfKernel<Scalar>>(state);
}
#endif

static const std::vector<std::string> kSytrfDimNames = {"n"};
// clang-format off
#define SYTRF_POINT(...)                                                               \
  REGISTER_COMPARISON_SCALARS(SYTRF, BM_SytrfEigen, BM_SytrfReference, kSytrfDimNames, \
                              eigen_bench::symmetricFactorizationFlops, __VA_ARGS__)
EIGEN_BENCH_SIZES_SQUARE(SYTRF_POINT)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
