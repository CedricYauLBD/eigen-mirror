// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for TRMM, the triangular matrix product
// X := A*B with A lower triangular, on the left.
//
// ?trmm overwrites B, so the reference arm copies B into the destination and
// multiplies in place there, as TRSM does. The Eigen arm writes the product to
// the destination with noalias(), which zero-fills it before accumulating: each
// arm makes the one pass over the destination its interface requires, and
// neither allocates inside the timed region.

#include <Eigen/Core>
#include <array>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
void strmm_(const char* side, const char* uplo, const char* transa, const char* diag, const eigen_bench::BlasInt* m,
            const eigen_bench::BlasInt* n, const float* alpha, const float* a, const eigen_bench::BlasInt* lda,
            float* b, const eigen_bench::BlasInt* ldb) EIGEN_BENCH_FORTRAN_SYMBOL(strmm);
void dtrmm_(const char* side, const char* uplo, const char* transa, const char* diag, const eigen_bench::BlasInt* m,
            const eigen_bench::BlasInt* n, const double* alpha, const double* a, const eigen_bench::BlasInt* lda,
            double* b, const eigen_bench::BlasInt* ldb) EIGEN_BENCH_FORTRAN_SYMBOL(dtrmm);
void ctrmm_(const char* side, const char* uplo, const char* transa, const char* diag, const eigen_bench::BlasInt* m,
            const eigen_bench::BlasInt* n, const std::complex<float>* alpha, const std::complex<float>* a,
            const eigen_bench::BlasInt* lda, std::complex<float>* b, const eigen_bench::BlasInt* ldb)
    EIGEN_BENCH_FORTRAN_SYMBOL(ctrmm);
void ztrmm_(const char* side, const char* uplo, const char* transa, const char* diag, const eigen_bench::BlasInt* m,
            const eigen_bench::BlasInt* n, const std::complex<double>* alpha, const std::complex<double>* a,
            const eigen_bench::BlasInt* lda, std::complex<double>* b, const eigen_bench::BlasInt* ldb)
    EIGEN_BENCH_FORTRAN_SYMBOL(ztrmm);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// X := A*B with side = 'L', uplo = 'L', trans = 'N', diag = 'N', alpha = 1.
struct EigenTrmmKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColMatrix<Scalar>& b, ColMatrix<Scalar>& out) const {
    out.noalias() = a.template triangularView<Eigen::Lower>() * b;
  }
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceTrmm(BlasInt m, BlasInt n, const float* a, float* b) {
  const char left = 'L', lower = 'L', no_trans = 'N', non_unit = 'N';
  const float one = 1.0f;
  strmm_(&left, &lower, &no_trans, &non_unit, &m, &n, &one, a, &m, b, &m);
}

static void referenceTrmm(BlasInt m, BlasInt n, const double* a, double* b) {
  const char left = 'L', lower = 'L', no_trans = 'N', non_unit = 'N';
  const double one = 1.0;
  dtrmm_(&left, &lower, &no_trans, &non_unit, &m, &n, &one, a, &m, b, &m);
}

static void referenceTrmm(BlasInt m, BlasInt n, const std::complex<float>* a, std::complex<float>* b) {
  const char left = 'L', lower = 'L', no_trans = 'N', non_unit = 'N';
  const std::complex<float> one(1.0f, 0.0f);
  ctrmm_(&left, &lower, &no_trans, &non_unit, &m, &n, &one, a, &m, b, &m);
}

static void referenceTrmm(BlasInt m, BlasInt n, const std::complex<double>* a, std::complex<double>* b) {
  const char left = 'L', lower = 'L', no_trans = 'N', non_unit = 'N';
  const std::complex<double> one(1.0, 0.0);
  ztrmm_(&left, &lower, &no_trans, &non_unit, &m, &n, &one, a, &m, b, &m);
}

struct ReferenceTrmmKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColMatrix<Scalar>& b, ColMatrix<Scalar>& out) const {
    out = b;
    referenceTrmm(static_cast<BlasInt>(a.rows()), static_cast<BlasInt>(b.cols()), a.data(), out.data());
  }
};
#endif

template <typename Scalar, typename Kernel>
static void runTrmm(benchmark::State& state, Kernel kernel) {
  const Index m = static_cast<Index>(state.range(0));
  const Index n = static_cast<Index>(state.range(1));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, m, n)) return;

  // a (m-by-m), b and out (m-by-n).
  const double operand_bytes =
      static_cast<double>(sizeof(Scalar)) *
      (static_cast<double>(m) * static_cast<double>(m) + 2.0 * static_cast<double>(m) * static_cast<double>(n));
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // Only the lower triangle is read, so the upper triangle keeps the noise
  // the fill put there, as a caller's matrix may.
  eigen_bench::OperandStream operands({m, n});
  const ColMatrix<Scalar> a = operands.matrix<Scalar>(m, m);
  const ColMatrix<Scalar> b = operands.matrix<Scalar>(m, n);
  ColMatrix<Scalar> out(m, n);

  static eigen_bench::ValidatedShapes<std::array<Index, 2>> validated;
  const std::array<Index, 2> shape = {m, n};
  if (!validated.contains(shape)) {
    // X*y against A*(B*y) for a random y: O(m*n + m^2) instead of a second
    // product.
    kernel(a, b, out);
    const ColVector<Scalar> y = ColVector<Scalar>::Random(n);
    const ColVector<Scalar> expected = a.template triangularView<Eigen::Lower>() * (b * y).eval();
    const ColVector<Scalar> actual = out * y;

    if (!eigen_bench::agreesWithEigen(expected, actual, m)) {
      state.SkipWithError("trmm result disagrees with Eigen at m:" + std::to_string(m) + " n:" + std::to_string(n));
      return;
    }
    validated.insert(shape);
  }

  for (auto _ : state) {
    kernel(a, b, out);
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::trmmFlops<Scalar>(m, n));
}

template <typename Scalar>
static void BM_TrmmEigen(benchmark::State& state) {
  runTrmm<Scalar>(state, EigenTrmmKernel());
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_TrmmReference(benchmark::State& state) {
  runTrmm<Scalar>(state, ReferenceTrmmKernel());
}
#endif

// m is the order of the triangle, n the number of columns of B.
static const std::vector<std::string> kTrmmDimNames = {"m", "n"};
// clang-format off
#define TRMM_POINT(...) \
  REGISTER_COMPARISON_SCALARS(TRMM, BM_TrmmEigen, BM_TrmmReference, kTrmmDimNames, eigen_bench::trmmFlops, __VA_ARGS__)
#define TRMM_SQUARE(n) TRMM_POINT(n, n)
EIGEN_BENCH_SIZES_SQUARE(TRMM_SQUARE)
/* few columns against a large triangle */
TRMM_POINT(1024,8) TRMM_POINT(1024,64) TRMM_POINT(1024,256)
TRMM_POINT(4096,8) TRMM_POINT(4096,64) TRMM_POINT(4096,256) TRMM_POINT(4096,1024)
/* many columns against a small triangle */
TRMM_POINT(64,4096) TRMM_POINT(256,4096) TRMM_POINT(1024,4096)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
