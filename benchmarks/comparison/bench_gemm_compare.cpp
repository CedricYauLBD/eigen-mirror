// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for GEMM, the general matrix-matrix product.
//
// Core/bench_gemm.cpp's BM_BlasGemm (HAVE_BLAS, when CMake finds a BLAS) times
// real sgemm_/dgemm_ beside Eigen's own GEMM benchmarks; this file adds the
// complex scalars and a selectable reference library.

#include <Eigen/Core>
#include <array>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
void sgemm_(const char* transa, const char* transb, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const eigen_bench::BlasInt* k, const float* alpha, const float* a, const eigen_bench::BlasInt* lda,
            const float* b, const eigen_bench::BlasInt* ldb, const float* beta, float* c,
            const eigen_bench::BlasInt* ldc) EIGEN_BENCH_FORTRAN_SYMBOL(sgemm);
void dgemm_(const char* transa, const char* transb, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const eigen_bench::BlasInt* k, const double* alpha, const double* a, const eigen_bench::BlasInt* lda,
            const double* b, const eigen_bench::BlasInt* ldb, const double* beta, double* c,
            const eigen_bench::BlasInt* ldc) EIGEN_BENCH_FORTRAN_SYMBOL(dgemm);
void cgemm_(const char* transa, const char* transb, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const eigen_bench::BlasInt* k, const std::complex<float>* alpha, const std::complex<float>* a,
            const eigen_bench::BlasInt* lda, const std::complex<float>* b, const eigen_bench::BlasInt* ldb,
            const std::complex<float>* beta, std::complex<float>* c, const eigen_bench::BlasInt* ldc)
    EIGEN_BENCH_FORTRAN_SYMBOL(cgemm);
void zgemm_(const char* transa, const char* transb, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const eigen_bench::BlasInt* k, const std::complex<double>* alpha, const std::complex<double>* a,
            const eigen_bench::BlasInt* lda, const std::complex<double>* b, const eigen_bench::BlasInt* ldb,
            const std::complex<double>* beta, std::complex<double>* c, const eigen_bench::BlasInt* ldc)
    EIGEN_BENCH_FORTRAN_SYMBOL(zgemm);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// C := C + A*B, i.e. GEMM with alpha = beta = 1.
struct EigenGemmKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColMatrix<Scalar>& b, ColMatrix<Scalar>& c) const {
    c.noalias() += a * b;
  }
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceGemm(BlasInt m, BlasInt n, BlasInt k, const float* a, const float* b, float* c) {
  const char no_trans = 'N';
  const float one = 1.0f;
  sgemm_(&no_trans, &no_trans, &m, &n, &k, &one, a, &m, b, &k, &one, c, &m);
}

static void referenceGemm(BlasInt m, BlasInt n, BlasInt k, const double* a, const double* b, double* c) {
  const char no_trans = 'N';
  const double one = 1.0;
  dgemm_(&no_trans, &no_trans, &m, &n, &k, &one, a, &m, b, &k, &one, c, &m);
}

static void referenceGemm(BlasInt m, BlasInt n, BlasInt k, const std::complex<float>* a, const std::complex<float>* b,
                          std::complex<float>* c) {
  const char no_trans = 'N';
  const std::complex<float> one(1.0f, 0.0f);
  cgemm_(&no_trans, &no_trans, &m, &n, &k, &one, a, &m, b, &k, &one, c, &m);
}

static void referenceGemm(BlasInt m, BlasInt n, BlasInt k, const std::complex<double>* a, const std::complex<double>* b,
                          std::complex<double>* c) {
  const char no_trans = 'N';
  const std::complex<double> one(1.0, 0.0);
  zgemm_(&no_trans, &no_trans, &m, &n, &k, &one, a, &m, b, &k, &one, c, &m);
}

struct ReferenceGemmKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColMatrix<Scalar>& b, ColMatrix<Scalar>& c) const {
    // Column-major and contiguous, so the leading dimensions are the extents.
    referenceGemm(static_cast<BlasInt>(a.rows()), static_cast<BlasInt>(b.cols()), static_cast<BlasInt>(a.cols()),
                  a.data(), b.data(), c.data());
  }
};
#endif

template <typename Scalar, typename Kernel>
static void runGemm(benchmark::State& state, Kernel kernel) {
  const Index m = static_cast<Index>(state.range(0));
  const Index n = static_cast<Index>(state.range(1));
  const Index k = static_cast<Index>(state.range(2));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, m, n, k)) return;

  // a (m-by-k), b (k-by-n) and c (m-by-n). Checked before the first allocation,
  // so an over-large point costs one skipped cell rather than the whole run.
  const double operand_bytes = static_cast<double>(sizeof(Scalar)) * (static_cast<double>(m) * static_cast<double>(k) +
                                                                      static_cast<double>(k) * static_cast<double>(n) +
                                                                      static_cast<double>(m) * static_cast<double>(n));
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // Allocation and fill stay per entry on purpose. Hoisting the operands out
  // would leave them resident and warm across entries and change what the timed
  // loop measures; c is additionally accumulated into by the timed loop and
  // never reset, so it has to be refilled regardless.
  eigen_bench::OperandStream operands({m, n, k});
  ColMatrix<Scalar> a = operands.matrix<Scalar>(m, k);
  ColMatrix<Scalar> b = operands.matrix<Scalar>(k, n);
  ColMatrix<Scalar> c = operands.matrix<Scalar>(m, n);

  static eigen_bench::ValidatedShapes<std::array<Index, 3>> validated;
  const std::array<Index, 3> shape = {m, n, k};
  if (!validated.contains(shape)) {
    // Freivalds' check (R. Freivalds, "Probabilistic machines can use less
    // running time", IFIP 1977): comparing (C + A*B)x against Cx + A*(B*x)
    // verifies the kernel's whole result against Eigen's own products in
    // O(mn + nk + mk) work and O(m + n + k) extra memory, instead of forming a
    // second m-by-n product. A wrong kernel survives only if its error is
    // orthogonal to a random x. Outside the timed region, and before it.
    const ColVector<Scalar> x = ColVector<Scalar>::Random(n);
    const ColVector<Scalar> expected = c * x + a * (b * x);
    kernel(a, b, c);
    const ColVector<Scalar> actual = c * x;

    if (!eigen_bench::agreesWithEigen(expected, actual, k)) {
      state.SkipWithError("gemm result disagrees with Eigen at m:" + std::to_string(m) + " n:" + std::to_string(n) +
                          " k:" + std::to_string(k));
      return;
    }
    validated.insert(shape);
  }

  for (auto _ : state) {
    kernel(a, b, c);
    benchmark::DoNotOptimize(c.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::gemmFlops<Scalar>(m, n, k));
}

template <typename Scalar>
static void BM_GemmEigen(benchmark::State& state) {
  runGemm<Scalar>(state, EigenGemmKernel());
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_GemmReference(benchmark::State& state) {
  runGemm<Scalar>(state, ReferenceGemmKernel());
}
#endif

static const std::vector<std::string> kGemmDimNames = {"m", "n", "k"};
// clang-format off
#define GEMM_POINT(...) \
  REGISTER_COMPARISON_SCALARS(GEMM, BM_GemmEigen, BM_GemmReference, kGemmDimNames, eigen_bench::gemmFlops, __VA_ARGS__)
#define GEMM_CUBE(n) GEMM_POINT(n, n, n)
EIGEN_BENCH_SIZES_TO_4096(GEMM_CUBE) EIGEN_BENCH_SIZES_XLARGE(GEMM_CUBE)
/* legacy_square_sweep */
GEMM_CUBE(160) GEMM_CUBE(224) GEMM_CUBE(288) GEMM_CUBE(320) GEMM_CUBE(448)
EIGEN_BENCH_SIZES_ALIASING(GEMM_CUBE) GEMM_CUBE(4097)
/* nonsquare */
GEMM_POINT(64,64,1024) GEMM_POINT(1024,64,64) GEMM_POINT(64,1024,64) GEMM_POINT(256,256,1024) GEMM_POINT(1024,256,256)
/* tall_skinny_cache */
GEMM_POINT(4096,96,96) GEMM_POINT(4096,128,128) GEMM_POINT(4096,144,144) GEMM_POINT(4096,160,160)
GEMM_POINT(4096,176,176) GEMM_POINT(8192,128,128)
/* tall_skinny_extreme */
GEMM_POINT(10000,8,8) GEMM_POINT(10000,100,100) GEMM_POINT(10000,1000,1000) GEMM_POINT(10000,4000,4000)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
