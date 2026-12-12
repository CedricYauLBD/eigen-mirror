// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cross-library comparison benchmarks for SYMM (HEMM for a complex scalar), the
// product of a symmetric (Hermitian) matrix and a general one:
// C := C + A*B with A stored in its lower triangle, on the left.

#include <Eigen/Core>
#include <array>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
// A complex self-adjoint view is Hermitian, so its reference is ?hemm.
extern "C" {
void ssymm_(const char* side, const char* uplo, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const float* alpha, const float* a, const eigen_bench::BlasInt* lda, const float* b,
            const eigen_bench::BlasInt* ldb, const float* beta, float* c, const eigen_bench::BlasInt* ldc)
    EIGEN_BENCH_FORTRAN_SYMBOL(ssymm);
void dsymm_(const char* side, const char* uplo, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const double* alpha, const double* a, const eigen_bench::BlasInt* lda, const double* b,
            const eigen_bench::BlasInt* ldb, const double* beta, double* c, const eigen_bench::BlasInt* ldc)
    EIGEN_BENCH_FORTRAN_SYMBOL(dsymm);
void chemm_(const char* side, const char* uplo, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const std::complex<float>* alpha, const std::complex<float>* a, const eigen_bench::BlasInt* lda,
            const std::complex<float>* b, const eigen_bench::BlasInt* ldb, const std::complex<float>* beta,
            std::complex<float>* c, const eigen_bench::BlasInt* ldc) EIGEN_BENCH_FORTRAN_SYMBOL(chemm);
void zhemm_(const char* side, const char* uplo, const eigen_bench::BlasInt* m, const eigen_bench::BlasInt* n,
            const std::complex<double>* alpha, const std::complex<double>* a, const eigen_bench::BlasInt* lda,
            const std::complex<double>* b, const eigen_bench::BlasInt* ldb, const std::complex<double>* beta,
            std::complex<double>* c, const eigen_bench::BlasInt* ldc) EIGEN_BENCH_FORTRAN_SYMBOL(zhemm);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// C := C + A*B with side = 'L', uplo = 'L', alpha = beta = 1.
struct EigenSymmKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColMatrix<Scalar>& b, ColMatrix<Scalar>& c) const {
    c.noalias() += a.template selfadjointView<Eigen::Lower>() * b;
  }
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceSymm(BlasInt m, BlasInt n, const float* a, const float* b, float* c) {
  const char left = 'L', lower = 'L';
  const float one = 1.0f;
  ssymm_(&left, &lower, &m, &n, &one, a, &m, b, &m, &one, c, &m);
}

static void referenceSymm(BlasInt m, BlasInt n, const double* a, const double* b, double* c) {
  const char left = 'L', lower = 'L';
  const double one = 1.0;
  dsymm_(&left, &lower, &m, &n, &one, a, &m, b, &m, &one, c, &m);
}

static void referenceSymm(BlasInt m, BlasInt n, const std::complex<float>* a, const std::complex<float>* b,
                          std::complex<float>* c) {
  const char left = 'L', lower = 'L';
  const std::complex<float> one(1.0f, 0.0f);
  chemm_(&left, &lower, &m, &n, &one, a, &m, b, &m, &one, c, &m);
}

static void referenceSymm(BlasInt m, BlasInt n, const std::complex<double>* a, const std::complex<double>* b,
                          std::complex<double>* c) {
  const char left = 'L', lower = 'L';
  const std::complex<double> one(1.0, 0.0);
  zhemm_(&left, &lower, &m, &n, &one, a, &m, b, &m, &one, c, &m);
}

struct ReferenceSymmKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColMatrix<Scalar>& b, ColMatrix<Scalar>& c) const {
    referenceSymm(static_cast<BlasInt>(a.rows()), static_cast<BlasInt>(b.cols()), a.data(), b.data(), c.data());
  }
};
#endif

template <typename Scalar, typename Kernel>
static void runSymm(benchmark::State& state, Kernel kernel) {
  const Index m = static_cast<Index>(state.range(0));
  const Index n = static_cast<Index>(state.range(1));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, m, n)) return;

  // a (m-by-m), b and c (m-by-n).
  const double operand_bytes =
      static_cast<double>(sizeof(Scalar)) *
      (static_cast<double>(m) * static_cast<double>(m) + 2.0 * static_cast<double>(m) * static_cast<double>(n));
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // Only the lower triangle is read, so the upper triangle keeps the noise
  // the fill put there, as a caller's matrix may. ?hemm takes the diagonal of
  // a Hermitian matrix as real; a real diagonal to begin with keeps the two
  // arms computing the same thing, and is a no-op for a real scalar.
  eigen_bench::OperandStream operands({m, n});
  ColMatrix<Scalar> a = operands.matrix<Scalar>(m, m);
  a.diagonal() = a.diagonal().real().template cast<Scalar>();
  const ColMatrix<Scalar> b = operands.matrix<Scalar>(m, n);
  ColMatrix<Scalar> c = operands.matrix<Scalar>(m, n);

  static eigen_bench::ValidatedShapes<std::array<Index, 2>> validated;
  const std::array<Index, 2> shape = {m, n};
  if (!validated.contains(shape)) {
    // Freivalds' check: (C + A*B)y against Cy + A*(By) for a random y,
    // O(m*n + m^2) instead of a second product.
    const ColVector<Scalar> y = ColVector<Scalar>::Random(n);
    const ColVector<Scalar> expected = c * y + a.template selfadjointView<Eigen::Lower>() * (b * y).eval();
    kernel(a, b, c);
    const ColVector<Scalar> actual = c * y;

    if (!eigen_bench::agreesWithEigen(expected, actual, m)) {
      state.SkipWithError("symm result disagrees with Eigen at m:" + std::to_string(m) + " n:" + std::to_string(n));
      return;
    }
    validated.insert(shape);
  }

  // c accumulates across iterations and is never reset, as in GEMM.
  for (auto _ : state) {
    kernel(a, b, c);
    benchmark::DoNotOptimize(c.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::symmFlops<Scalar>(m, n));
}

template <typename Scalar>
static void BM_SymmEigen(benchmark::State& state) {
  runSymm<Scalar>(state, EigenSymmKernel());
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_SymmReference(benchmark::State& state) {
  runSymm<Scalar>(state, ReferenceSymmKernel());
}
#endif

// m is the order of the symmetric matrix, n the number of columns of B.
static const std::vector<std::string> kSymmDimNames = {"m", "n"};
// clang-format off
#define SYMM_POINT(...) \
  REGISTER_COMPARISON_SCALARS(SYMM, BM_SymmEigen, BM_SymmReference, kSymmDimNames, eigen_bench::symmFlops, __VA_ARGS__)
#define SYMM_SQUARE(n) SYMM_POINT(n, n)
EIGEN_BENCH_SIZES_SQUARE(SYMM_SQUARE)
/* few columns against a large symmetric matrix */
SYMM_POINT(1024,8) SYMM_POINT(1024,64) SYMM_POINT(1024,256)
SYMM_POINT(4096,8) SYMM_POINT(4096,64) SYMM_POINT(4096,256) SYMM_POINT(4096,1024)
/* many columns against a small symmetric matrix */
SYMM_POINT(64,4096) SYMM_POINT(256,4096) SYMM_POINT(1024,4096)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
