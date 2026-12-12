// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for SYRK (HERK for a complex scalar), the
// symmetric rank-k update of one triangle: C := C + A*A^H with A n-by-k.

#include <Eigen/Core>
#include <array>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
// The Hermitian update takes REAL alpha and beta.
extern "C" {
void ssyrk_(const char* uplo, const char* trans, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* k,
            const float* alpha, const float* a, const eigen_bench::BlasInt* lda, const float* beta, float* c,
            const eigen_bench::BlasInt* ldc) EIGEN_BENCH_FORTRAN_SYMBOL(ssyrk);
void dsyrk_(const char* uplo, const char* trans, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* k,
            const double* alpha, const double* a, const eigen_bench::BlasInt* lda, const double* beta, double* c,
            const eigen_bench::BlasInt* ldc) EIGEN_BENCH_FORTRAN_SYMBOL(dsyrk);
void cherk_(const char* uplo, const char* trans, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* k,
            const float* alpha, const std::complex<float>* a, const eigen_bench::BlasInt* lda, const float* beta,
            std::complex<float>* c, const eigen_bench::BlasInt* ldc) EIGEN_BENCH_FORTRAN_SYMBOL(cherk);
void zherk_(const char* uplo, const char* trans, const eigen_bench::BlasInt* n, const eigen_bench::BlasInt* k,
            const double* alpha, const std::complex<double>* a, const eigen_bench::BlasInt* lda, const double* beta,
            std::complex<double>* c, const eigen_bench::BlasInt* ldc) EIGEN_BENCH_FORTRAN_SYMBOL(zherk);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// C := C + A*A^H on the lower triangle, i.e. uplo = 'L', trans = 'N', alpha =
// beta = 1.
struct EigenSyrkKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, ColMatrix<Scalar>& c) const {
    c.template selfadjointView<Eigen::Lower>().rankUpdate(a, Scalar(1));
  }
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceSyrk(BlasInt n, BlasInt k, const float* a, float* c) {
  const char lower = 'L', no_trans = 'N';
  const float one = 1.0f;
  ssyrk_(&lower, &no_trans, &n, &k, &one, a, &n, &one, c, &n);
}

static void referenceSyrk(BlasInt n, BlasInt k, const double* a, double* c) {
  const char lower = 'L', no_trans = 'N';
  const double one = 1.0;
  dsyrk_(&lower, &no_trans, &n, &k, &one, a, &n, &one, c, &n);
}

static void referenceSyrk(BlasInt n, BlasInt k, const std::complex<float>* a, std::complex<float>* c) {
  const char lower = 'L', no_trans = 'N';
  const float one = 1.0f;
  cherk_(&lower, &no_trans, &n, &k, &one, a, &n, &one, c, &n);
}

static void referenceSyrk(BlasInt n, BlasInt k, const std::complex<double>* a, std::complex<double>* c) {
  const char lower = 'L', no_trans = 'N';
  const double one = 1.0;
  zherk_(&lower, &no_trans, &n, &k, &one, a, &n, &one, c, &n);
}

struct ReferenceSyrkKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, ColMatrix<Scalar>& c) const {
    referenceSyrk(static_cast<BlasInt>(a.rows()), static_cast<BlasInt>(a.cols()), a.data(), c.data());
  }
};
#endif

template <typename Scalar, typename Kernel>
static void runSyrk(benchmark::State& state, Kernel kernel) {
  const Index n = static_cast<Index>(state.range(0));
  const Index k = static_cast<Index>(state.range(1));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n, k)) return;

  // a (n-by-k) and c (n-by-n).
  const double operand_bytes = static_cast<double>(sizeof(Scalar)) * (static_cast<double>(n) * static_cast<double>(k) +
                                                                      static_cast<double>(n) * static_cast<double>(n));
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  eigen_bench::OperandStream operands({n, k});
  const ColMatrix<Scalar> a = operands.matrix<Scalar>(n, k);
  ColMatrix<Scalar> c = operands.matrix<Scalar>(n, n);
  // ?herk reads the diagonal of C as real and writes it back real, where Eigen
  // adds the (real) update to whatever is there. A real diagonal to begin with
  // keeps the two arms computing the same thing; a no-op for a real scalar.
  c.diagonal() = c.diagonal().real().template cast<Scalar>();

  static eigen_bench::ValidatedShapes<std::array<Index, 2>> validated;
  const std::array<Index, 2> shape = {n, k};
  if (!validated.contains(shape)) {
    // Freivalds' check on the stored triangle: (C + A*A^H)x against
    // Cx + A*(A^H x) for a random x, O(n*k + n^2) instead of a second product.
    // Read through the self-adjoint view, so the untouched upper triangle is
    // correctly outside the contract being checked.
    const ColVector<Scalar> x = ColVector<Scalar>::Random(n);
    const ColVector<Scalar> expected = c.template selfadjointView<Eigen::Lower>() * x + a * (a.adjoint() * x).eval();
    kernel(a, c);
    const ColVector<Scalar> actual = c.template selfadjointView<Eigen::Lower>() * x;

    if (!eigen_bench::agreesWithEigen(expected, actual, k)) {
      state.SkipWithError("syrk result disagrees with Eigen at n:" + std::to_string(n) + " k:" + std::to_string(k));
      return;
    }
    validated.insert(shape);
  }

  // c accumulates across iterations and is never reset, as in GEMM.
  for (auto _ : state) {
    kernel(a, c);
    benchmark::DoNotOptimize(c.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::syrkFlops<Scalar>(n, k));
}

template <typename Scalar>
static void BM_SyrkEigen(benchmark::State& state) {
  runSyrk<Scalar>(state, EigenSyrkKernel());
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_SyrkReference(benchmark::State& state) {
  runSyrk<Scalar>(state, ReferenceSyrkKernel());
}
#endif

// n is the order of C, k the number of columns of A.
static const std::vector<std::string> kSyrkDimNames = {"n", "k"};
// clang-format off
#define SYRK_POINT(...) \
  REGISTER_COMPARISON_SCALARS(SYRK, BM_SyrkEigen, BM_SyrkReference, kSyrkDimNames, eigen_bench::syrkFlops, __VA_ARGS__)
#define SYRK_SQUARE(n) SYRK_POINT(n, n)
EIGEN_BENCH_SIZES_SQUARE(SYRK_SQUARE)
/* a few columns update a large matrix */
SYRK_POINT(4096,8) SYRK_POINT(4096,64) SYRK_POINT(4096,256) SYRK_POINT(4096,1024)
/* the Gram matrix of a short, wide factor */
SYRK_POINT(64,4096) SYRK_POINT(256,4096) SYRK_POINT(1024,4096)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
