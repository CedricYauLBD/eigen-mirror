// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for PSTRF, the Cholesky factorization with
// complete (diagonal) pivoting of a symmetric/Hermitian positive semidefinite
// matrix, against Eigen's LDLT, which pivots on the same entry: the largest
// diagonal of the remaining Schur complement.
//
// EIGEN_BENCH_REFERENCE_FAMILY: lapack
//
// The two compute different factors of the same pivoted matrix, L*L^H against
// L*D*L^H, and are charged the same count. Destructive, and handled as GETRF
// is: both arms copy the operand into a destination allocated once and
// factorize the copy, the Eigen arm through the in-place LDLT<Ref<MatrixType>>
// bound to the destination once per shape. As with LLT on the POTRF page,
// LDLT::compute also evaluates the operand's L1 norm for rcond(), which ?pstrf
// does not. Neither arm allocates inside the timed region.

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
void spstrf_(const char* uplo, const eigen_bench::BlasInt* n, float* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* piv, eigen_bench::BlasInt* rank, const float* tol, float* work,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(spstrf);
void dpstrf_(const char* uplo, const eigen_bench::BlasInt* n, double* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* piv, eigen_bench::BlasInt* rank, const double* tol, double* work,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(dpstrf);
void cpstrf_(const char* uplo, const eigen_bench::BlasInt* n, std::complex<float>* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* piv, eigen_bench::BlasInt* rank, const float* tol, float* work,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(cpstrf);
void zpstrf_(const char* uplo, const eigen_bench::BlasInt* n, std::complex<double>* a, const eigen_bench::BlasInt* lda,
             eigen_bench::BlasInt* piv, eigen_bench::BlasInt* rank, const double* tol, double* work,
             eigen_bench::BlasInt* info) EIGEN_BENCH_FORTRAN_SYMBOL(zpstrf);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// Both kernels factorize the lower triangle of the destination and can apply
// the factored matrix to a vector for the check; the two store the factors
// differently, so each applies its own.
template <typename Scalar>
class EigenPstrfKernel {
 public:
  // Binds to `out`, which must already hold the operand: the constructor
  // factorizes what it is given.
  explicit EigenPstrfKernel(ColMatrix<Scalar>& out) : ldlt_(out) {}

  void operator()(const ColMatrix<Scalar>& a) { ldlt_.compute(a); }

  // P^T L D L^H P x (LDLT's convention A = P^T L D L^H P).
  ColVector<Scalar> apply(const ColVector<Scalar>& x) const {
    const ColVector<Scalar> px = ldlt_.transpositionsP() * x;
    const ColVector<Scalar> dlx =
        ldlt_.vectorD().real().template cast<Scalar>().cwiseProduct(ldlt_.matrixL().adjoint() * px);
    const ColVector<Scalar> ldlx = ldlt_.matrixL() * dlx;
    return ldlt_.transpositionsP().transpose() * ldlx;
  }

 private:
  Eigen::LDLT<Eigen::Ref<ColMatrix<Scalar>>> ldlt_;
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
// tol < 0 selects the routine's default, n * eps * max(diag(A)).
static void referencePstrf(BlasInt n, float* a, BlasInt* piv, BlasInt* rank, float* work, BlasInt* info) {
  const char lower = 'L';
  const float tol = -1.0f;
  spstrf_(&lower, &n, a, &n, piv, rank, &tol, work, info);
}
static void referencePstrf(BlasInt n, double* a, BlasInt* piv, BlasInt* rank, double* work, BlasInt* info) {
  const char lower = 'L';
  const double tol = -1.0;
  dpstrf_(&lower, &n, a, &n, piv, rank, &tol, work, info);
}
static void referencePstrf(BlasInt n, std::complex<float>* a, BlasInt* piv, BlasInt* rank, float* work, BlasInt* info) {
  const char lower = 'L';
  const float tol = -1.0f;
  cpstrf_(&lower, &n, a, &n, piv, rank, &tol, work, info);
}
static void referencePstrf(BlasInt n, std::complex<double>* a, BlasInt* piv, BlasInt* rank, double* work,
                           BlasInt* info) {
  const char lower = 'L';
  const double tol = -1.0;
  zpstrf_(&lower, &n, a, &n, piv, rank, &tol, work, info);
}

template <typename Scalar>
class ReferencePstrfKernel {
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;

 public:
  explicit ReferencePstrfKernel(ColMatrix<Scalar>& out) : out_(out), piv_(out.rows()), work_(2 * out.rows()) {}

  void operator()(const ColMatrix<Scalar>& a) {
    // The same copy the Eigen arm makes, deliberately.
    out_ = a;
    BlasInt rank = 0, info = 0;
    referencePstrf(static_cast<BlasInt>(out_.rows()), out_.data(), piv_.data(), &rank, work_.data(), &info);
    benchmark::DoNotOptimize(rank);
    benchmark::DoNotOptimize(info);
  }

  // P L L^H P^T x, with ?pstrf's P(piv(k), k) = 1 (1-based) and P^T A P = L L^H.
  ColVector<Scalar> apply(const ColVector<Scalar>& x) const {
    const Index n = out_.rows();
    ColVector<Scalar> ptx(n);
    for (Index k = 0; k < n; ++k) ptx(k) = x(static_cast<Index>(piv_(k)) - 1);
    const auto lower = out_.template triangularView<Eigen::Lower>();
    const ColVector<Scalar> llx = lower * (lower.adjoint() * ptx).eval();
    ColVector<Scalar> y(n);
    for (Index k = 0; k < n; ++k) y(static_cast<Index>(piv_(k)) - 1) = llx(k);
    return y;
  }

 private:
  ColMatrix<Scalar>& out_;
  Eigen::Matrix<BlasInt, Eigen::Dynamic, 1> piv_;
  Eigen::Matrix<RealScalar, Eigen::Dynamic, 1> work_;
};
#endif

template <typename Scalar, typename Kernel>
static void runPstrf(benchmark::State& state) {
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;

  const Index n = static_cast<Index>(state.range(0));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n)) return;

  // The operand and the destination, or the operand and its generator during
  // the fill.
  const double operand_bytes =
      2.0 * static_cast<double>(sizeof(Scalar)) * static_cast<double>(n) * static_cast<double>(n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // POTRF's operand: Hermitian and strictly diagonally dominant, so positive
  // definite with full numerical rank and a condition number that does not grow
  // with n. Its diagonal entries differ by the noise added to 4n, so the
  // pivoting interchanges at nearly every step, as it does for a general
  // operand.
  auto& cell = eigen_bench::reusedKernelCell<Kernel>({n}, [n]() -> ColMatrix<Scalar> {
    const ColMatrix<Scalar> noise = eigen_bench::OperandStream({n}).matrix<Scalar>(n, n);
    ColMatrix<Scalar> a = noise + noise.adjoint();
    a.diagonal().array() += RealScalar(4 * n);
    return a;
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
      state.SkipWithError("pstrf result disagrees with Eigen at n:" + std::to_string(n));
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
static void BM_PstrfEigen(benchmark::State& state) {
  runPstrf<Scalar, EigenPstrfKernel<Scalar>>(state);
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_PstrfReference(benchmark::State& state) {
  runPstrf<Scalar, ReferencePstrfKernel<Scalar>>(state);
}
#endif

static const std::vector<std::string> kPstrfDimNames = {"n"};
// clang-format off
#define PSTRF_POINT(...)                                                               \
  REGISTER_COMPARISON_SCALARS(PSTRF, BM_PstrfEigen, BM_PstrfReference, kPstrfDimNames, \
                              eigen_bench::symmetricFactorizationFlops, __VA_ARGS__)
EIGEN_BENCH_SIZES_SQUARE(PSTRF_POINT)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
