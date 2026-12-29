// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// TRSV: the triangular solve x := A^{-1} b, A lower triangular.
//
// Destructive: both arms copy b to the destination and solve in place there,
// O(n) against the O(n^2) solve.

#include <Eigen/Core>
#include <complex>
#include <string>

#include "benchmarks/bench_common.h"
#include "benchmarks/comparison/bench_compare.h"

#ifdef EIGEN_BENCH_REFERENCE_ARM
extern "C" {
void strsv_(const char* uplo, const char* trans, const char* diag, const eigen_bench::BlasInt* n, const float* a,
            const eigen_bench::BlasInt* lda, float* x, const eigen_bench::BlasInt* incx)
    EIGEN_BENCH_FORTRAN_SYMBOL(strsv);
void dtrsv_(const char* uplo, const char* trans, const char* diag, const eigen_bench::BlasInt* n, const double* a,
            const eigen_bench::BlasInt* lda, double* x, const eigen_bench::BlasInt* incx)
    EIGEN_BENCH_FORTRAN_SYMBOL(dtrsv);
void ctrsv_(const char* uplo, const char* trans, const char* diag, const eigen_bench::BlasInt* n,
            const std::complex<float>* a, const eigen_bench::BlasInt* lda, std::complex<float>* x,
            const eigen_bench::BlasInt* incx) EIGEN_BENCH_FORTRAN_SYMBOL(ctrsv);
void ztrsv_(const char* uplo, const char* trans, const char* diag, const eigen_bench::BlasInt* n,
            const std::complex<double>* a, const eigen_bench::BlasInt* lda, std::complex<double>* x,
            const eigen_bench::BlasInt* incx) EIGEN_BENCH_FORTRAN_SYMBOL(ztrsv);
}
#endif

using Eigen::Index;
using eigen_bench::BlasInt;
using eigen_bench::ColMatrix;
using eigen_bench::ColVector;

// x := A^{-1} b with uplo = 'L', trans = 'N', diag = 'N'.
struct EigenTrsvKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColVector<Scalar>& b, ColVector<Scalar>& out) const {
    out = b;
    a.template triangularView<Eigen::Lower>().solveInPlace(out);
  }
};

#ifdef EIGEN_BENCH_REFERENCE_ARM
static void referenceTrsv(BlasInt n, const float* a, float* x) {
  const char lower = 'L', no_trans = 'N', non_unit = 'N';
  const BlasInt inc = 1;
  strsv_(&lower, &no_trans, &non_unit, &n, a, &n, x, &inc);
}

static void referenceTrsv(BlasInt n, const double* a, double* x) {
  const char lower = 'L', no_trans = 'N', non_unit = 'N';
  const BlasInt inc = 1;
  dtrsv_(&lower, &no_trans, &non_unit, &n, a, &n, x, &inc);
}

static void referenceTrsv(BlasInt n, const std::complex<float>* a, std::complex<float>* x) {
  const char lower = 'L', no_trans = 'N', non_unit = 'N';
  const BlasInt inc = 1;
  ctrsv_(&lower, &no_trans, &non_unit, &n, a, &n, x, &inc);
}

static void referenceTrsv(BlasInt n, const std::complex<double>* a, std::complex<double>* x) {
  const char lower = 'L', no_trans = 'N', non_unit = 'N';
  const BlasInt inc = 1;
  ztrsv_(&lower, &no_trans, &non_unit, &n, a, &n, x, &inc);
}

struct ReferenceTrsvKernel {
  template <typename Scalar>
  void operator()(const ColMatrix<Scalar>& a, const ColVector<Scalar>& b, ColVector<Scalar>& out) const {
    // The same copy the Eigen arm makes, deliberately.
    out = b;
    referenceTrsv(static_cast<BlasInt>(a.rows()), a.data(), out.data());
  }
};
#endif

template <typename Scalar, typename Kernel>
static void runTrsv(benchmark::State& state, Kernel kernel) {
  using RealScalar = typename Eigen::NumTraits<Scalar>::Real;

  const Index n = static_cast<Index>(state.range(0));

  if (eigen_bench::skipIfDimsExceedBlasInt(state, n)) return;

  // a (n-by-n), b and out.
  const double operand_bytes =
      static_cast<double>(sizeof(Scalar)) * (static_cast<double>(n) * static_cast<double>(n) + 2.0 * n);
  if (eigen_bench::skipIfOverMemoryBudget(state, operand_bytes)) return;

  // Only the lower triangle is read. Entries are bounded by sqrt(2) in modulus,
  // so a diagonal shifted by 2n dominates every row sum: the solve is stable and
  // the check tests the kernel rather than the operand.
  eigen_bench::OperandStream operands({n});
  ColMatrix<Scalar> a = operands.matrix<Scalar>(n, n);
  a.diagonal().array() += RealScalar(2 * n);
  const ColVector<Scalar> b = operands.vector<Scalar>(n);
  ColVector<Scalar> out(n);

  static eigen_bench::ValidatedShapes<Index> validated;
  if (!validated.contains(n)) {
    // The residual A*x against b.
    kernel(a, b, out);
    const ColVector<Scalar> actual = a.template triangularView<Eigen::Lower>() * out;

    if (!eigen_bench::agreesWithEigen(b, actual, n)) {
      state.SkipWithError("trsv result disagrees with Eigen at n:" + std::to_string(n));
      return;
    }
    validated.insert(n);
  }

  for (auto _ : state) {
    kernel(a, b, out);
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }

  eigen_bench::setFlopRate(state, eigen_bench::trsvFlops<Scalar>(n));
}

template <typename Scalar>
static void BM_TrsvEigen(benchmark::State& state) {
  runTrsv<Scalar>(state, EigenTrsvKernel());
}

#ifdef EIGEN_BENCH_REFERENCE_ARM
template <typename Scalar>
static void BM_TrsvReference(benchmark::State& state) {
  runTrsv<Scalar>(state, ReferenceTrsvKernel());
}
#endif

static const std::vector<std::string> kTrsvDimNames = {"n"};
// clang-format off
#define TRSV_POINT(...) \
  REGISTER_COMPARISON_SCALARS(TRSV, BM_TrsvEigen, BM_TrsvReference, kTrsvDimNames, eigen_bench::trsvFlops, __VA_ARGS__)
EIGEN_BENCH_SIZES_SQUARE(TRSV_POINT)

EIGEN_BENCH_COMPARISON_MAIN();
// clang-format on
