// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Shared flop-count and counter helpers for the benchmark tree.
//
// Cross-library and cross-benchmark numbers are only comparable when every
// benchmark reports the same counter computed the same way, so the flop
// formulas live here rather than being restated per file.

#ifndef EIGEN_BENCHMARKS_BENCH_COMMON_H
#define EIGEN_BENCHMARKS_BENCH_COMMON_H

#include <benchmark/benchmark.h>

#include <Eigen/Core>

namespace eigen_bench {

using Eigen::Index;

// Multiplier turning a REAL-arithmetic flop count into the same count for
// Scalar: 1 for real, 4 for complex.
template <typename Scalar>
constexpr double complexFactor() {
  return Eigen::NumTraits<Scalar>::IsComplex ? 4.0 : 1.0;
}

// Multiplier turning a count of multiply-add PAIRS into scalar flops: 2 for
// real, 8 for complex (4 real multiplies + 4 real adds per complex fma), 4 for
// a real operand times a complex one.
template <typename Scalar, typename OtherScalar = Scalar>
constexpr double flopScale() {
  return 2.0 * (Eigen::NumTraits<Scalar>::IsComplex ? 2.0 : 1.0) *
         (Eigen::NumTraits<OtherScalar>::IsComplex ? 2.0 : 1.0);
}

// Every helper forms its products in double before applying the scale, so a
// cubic term in a four-digit dimension cannot overflow Index.

// ---- Level 1 -------------------------------------------------------------

template <typename Scalar>
double dotFlops(Index n) {
  return flopScale<Scalar>() * static_cast<double>(n);
}

template <typename Scalar>
double axpyFlops(Index n) {
  return flopScale<Scalar>() * static_cast<double>(n);
}

// Euclidean norm: one multiply-add pair per REAL component, so 2n for a real
// vector and 4n for a complex one, not the 8n of n complex multiply-adds.
template <typename Scalar>
double nrm2Flops(Index n) {
  const double real_components = Eigen::NumTraits<Scalar>::IsComplex ? 2.0 : 1.0;
  return 2.0 * real_components * static_cast<double>(n);
}

// ---- Level 2 -------------------------------------------------------------

template <typename Scalar>
double gemvFlops(Index m, Index n) {
  return flopScale<Scalar>() * static_cast<double>(m) * static_cast<double>(n);
}

template <typename Scalar>
double symvFlops(Index n) {
  const double dn = static_cast<double>(n);
  return flopScale<Scalar>() * dn * dn;
}

// Triangular matrix-vector product: one multiply-add pair for each of the
// n*(n+1)/2 stored entries.
template <typename LhsScalar, typename RhsScalar = LhsScalar>
double trmvFlops(Index n) {
  const double dn = static_cast<double>(n);
  return flopScale<LhsScalar, RhsScalar>() * dn * (dn + 1.0) / 2.0;
}

// Triangular solve with one right-hand side: trsmFlops with n = 1, the same
// pair per stored entry.
template <typename Scalar>
double trsvFlops(Index n) {
  return trmvFlops<Scalar>(n);
}

template <typename Scalar>
double syrFlops(Index n) {
  const double dn = static_cast<double>(n);
  return flopScale<Scalar>() * dn * (dn + 1.0) / 2.0;
}

template <typename Scalar>
double syr2Flops(Index n) {
  const double dn = static_cast<double>(n);
  return flopScale<Scalar>() * dn * (dn + 1.0);
}

// ---- Level 3 -------------------------------------------------------------

template <typename Scalar>
double gemmFlops(Index m, Index n, Index k) {
  return flopScale<Scalar>() * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
}

// Triangular solve with the m-by-m triangle on the left and n right-hand
// sides: m*(m+1)/2 multiply-add pairs per column, counting the division as one.
template <typename Scalar>
double trsmFlops(Index m, Index n) {
  const double dm = static_cast<double>(m);
  return flopScale<Scalar>() * dm * (dm + 1.0) / 2.0 * static_cast<double>(n);
}

// Triangular matrix product with the m-by-m triangle on the left and n columns:
// the same m*(m+1)/2 multiply-add pairs per column as the solve.
template <typename Scalar>
double trmmFlops(Index m, Index n) {
  return trsmFlops<Scalar>(m, n);
}

// Symmetric (Hermitian) m-by-m matrix on the left times an m-by-n matrix: the
// work of the general product of the same shape.
template <typename Scalar>
double symmFlops(Index m, Index n) {
  return gemmFlops<Scalar>(m, n, m);
}

// Rank-k update of one triangle of an n-by-n matrix from an n-by-k factor:
// k multiply-add pairs for each of the n*(n+1)/2 stored entries.
template <typename Scalar>
double syrkFlops(Index n, Index k) {
  const double dn = static_cast<double>(n);
  return flopScale<Scalar>() * dn * (dn + 1.0) / 2.0 * static_cast<double>(k);
}

// ---- Factorizations and decompositions -----------------------------------

// Closed form of the summation loop in Cholesky/bench_cholesky.cpp and
// Cholesky/bench_bunchkaufman.cpp, sum_j 2*((n-1-j)*j + (n-1-j) + j):
//   n*(n-1)*(n-2)/3 + 2*n*(n-1)
template <typename Scalar>
double symmetricFactorizationFlops(Index n) {
  const double dn = static_cast<double>(n);
  return complexFactor<Scalar>() * (dn * (dn - 1.0) * (dn - 2.0) / 3.0 + 2.0 * dn * (dn - 1.0));
}

// LAWN 41 (Table I, DGETRF): m*n^2 - n^3/3, i.e. 2*n^3/3 for a square LU.
template <typename Scalar>
double getrfFlops(Index m, Index n) {
  const double dm = static_cast<double>(m);
  const double dn = static_cast<double>(n);
  return complexFactor<Scalar>() * (dm * dn * dn - dn * dn * dn / 3.0);
}

// LAWN 41 (Table I, DGEQRF): 2*m*n^2 - 2*n^3/3 for m >= n.
template <typename Scalar>
double geqrfFlops(Index m, Index n) {
  const double dm = static_cast<double>(m);
  const double dn = static_cast<double>(n);
  return complexFactor<Scalar>() * (2.0 * dm * dn * dn - 2.0 * dn * dn * dn / 3.0);
}

// Solve from an LU factorization, n-by-n with nrhs right-hand sides: a unit
// lower and a non-unit upper triangular solve, n^2 multiplications and
// divisions and n^2 - n additions per right-hand side (LAWN 41, DGETRS).
template <typename Scalar>
double getrsFlops(Index n, Index nrhs) {
  const double dn = static_cast<double>(n);
  return complexFactor<Scalar>() * static_cast<double>(nrhs) * (2.0 * dn * dn - dn);
}

// Solve from a Cholesky factorization: two non-unit triangular solves,
// n^2 + n multiplications and divisions and n^2 - n additions per right-hand
// side (LAWN 41, DPOTRS).
template <typename Scalar>
double potrsFlops(Index n, Index nrhs) {
  const double dn = static_cast<double>(n);
  return complexFactor<Scalar>() * static_cast<double>(nrhs) * 2.0 * dn * dn;
}

// Least squares through QR (DGELS, m >= n, nrhs right-hand sides): the
// factorization, Q^H applied to the right-hand sides (LAWN 41, DORMQR with
// k = n reflectors: 4*m*n*nrhs - 2*n^2*nrhs) and the triangular solve
// (n^2*nrhs).
template <typename Scalar>
double gelsFlops(Index m, Index n, Index nrhs) {
  const double dm = static_cast<double>(m);
  const double dn = static_cast<double>(n);
  return geqrfFlops<Scalar>(m, n) + complexFactor<Scalar>() * static_cast<double>(nrhs) * (4.0 * dm * dn - dn * dn);
}

// The counts below are the textbook figures for the classical algorithms
// (Golub & Van Loan, Matrix Computations, 4th ed.); a divide-and-conquer or
// blocked implementation does a different amount of work, so the rate they
// yield is nominal. Every arm of a comparison is charged the same count.

// Symmetric QR algorithm with the eigenvectors accumulated, section 8.3.3:
// about 9*n^3 (4*n^3/3 for the eigenvalues alone).
template <typename Scalar>
double syevFlops(Index n) {
  const double dn = static_cast<double>(n);
  return complexFactor<Scalar>() * 9.0 * dn * dn * dn;
}

// Golub-Reinsch SVD of an m-by-n matrix, m >= n, with the thin U and V,
// Table 8.6.1: 14*m*n^2 + 8*n^3.
template <typename Scalar>
double gesvdFlops(Index m, Index n) {
  const double dm = static_cast<double>(m);
  const double dn = static_cast<double>(n);
  return complexFactor<Scalar>() * (14.0 * dm * dn * dn + 8.0 * dn * dn * dn);
}

// Hessenberg QR algorithm with the Schur vectors accumulated, section 7.5.6:
// about 25*n^3 (10*n^3 for the eigenvalues alone). The back-substitution that
// turns the Schur vectors into eigenvectors is not included.
template <typename Scalar>
double geevFlops(Index n) {
  const double dn = static_cast<double>(n);
  return complexFactor<Scalar>() * 25.0 * dn * dn * dn;
}

// ---- Counters ------------------------------------------------------------

// The counter name every benchmark in this tree publishes.
inline constexpr const char* kFlopCounterName = "GFLOPS";

// `flops` is the flop count of ONE benchmark iteration. The value Google
// Benchmark writes to JSON is flops per second, not gigaflops: kIs1000 selects
// the base for the console's k/M/G suffix and does not scale the reported
// number. Consumers divide by 1e9 themselves, exactly once. The divisor is the
// benchmark thread's CPU time unless the registration calls UseRealTime(), so a
// threaded library's workers are missed; comparison/run.py divides the flop
// count by real_time itself.
inline void setFlopRate(benchmark::State& state, double flops) {
  state.counters[kFlopCounterName] =
      benchmark::Counter(flops, benchmark::Counter::kIsIterationInvariantRate, benchmark::Counter::kIs1000);
}

}  // namespace eigen_bench

#endif  // EIGEN_BENCHMARKS_BENCH_COMMON_H
