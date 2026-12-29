// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SELFADJOINT_MATRIX_VECTOR_H
#define EIGEN_SELFADJOINT_MATRIX_VECTOR_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

// The kernels compute res += alpha * A * rhs from one triangle of A: the rows [0, j] of column j if IsUpper, and
// [j, size) otherwise. They process 4 columns at once to reduce the number of loads and stores of the result vector.
// In each block, t = alpha * rhs, res += A t and d = A^* rhs. They leave out the `skip` shortest columns of the
// triangle and their reflections. The other columns must start at a multiple of 4.

// Whether the matrix is too small for prefetching: columns of 512 bytes, thus a triangle of 16 KiB for double.
template <typename Scalar, typename Index>
EIGEN_DEVICE_FUNC constexpr bool symv_is_small(Index size) {
  return size <= Index(512 / sizeof(Scalar));
}

// Whether the kernel can prefetch for a matrix of the given maximal size, or Dynamic. If not, that code is
// never used.
template <typename Scalar, int MaxSize>
EIGEN_DEVICE_FUNC constexpr bool symv_may_prefetch() {
  return !NumTraits<Scalar>::IsComplex && (MaxSize == Dynamic || !symv_is_small<Scalar>(MaxSize));
}

// The length of the longest columns for which it pays to prefetch the same rows of the next four, or 0. A matrix that
// exceeds the L1 cache gains if a line stays there until its use: these four columns, the next, rhs and res must fit.
// The gain is largest while the triangle fits into the L2 cache. Complex products did not gain.
template <typename Scalar, typename Index>
EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Index symv_prefetch_rows(Index size) {
#ifdef EIGEN_GPU_COMPILE_PHASE
  EIGEN_UNUSED_VARIABLE(size);
  return 0;
#else
  std::ptrdiff_t l1 = l1CacheSize();
  if (0.5 * double(size) * double(size) * sizeof(Scalar) <= double(l1)) return 0;
  // A row of 4 columns, the next 4, rhs and res.
  constexpr int RowBytes = (4 + 4 + 1 + 1) * sizeof(Scalar);
  return Index(numext::mini<std::ptrdiff_t>(size, l1 / RowBytes));
#endif
}

// The diagonal block of the columns [j, j + 4): sets y to its product with t, where the diagonal is real, and adds the
// products of the conjugate transpose of its strict triangle with rhs to d.
template <bool IsUpper, bool ConjA, bool ConjAt, bool ConjRhs, typename Scalar, typename Index>
EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void symv_diagonal_block(const Scalar* const* A, Index j, const Scalar* t,
                                                               const Scalar* rhs, Scalar* y, Scalar* d) {
  conj_helper<Scalar, Scalar, ConjA, false> cj0;
  conj_helper<Scalar, Scalar, ConjAt, ConjRhs> cj1;
  conj_helper<typename NumTraits<Scalar>::Real, Scalar, false, false> cjd;
  y[0] = cjd.pmul(numext::real(A[0][j]), t[0]);
  y[1] = cjd.pmul(numext::real(A[1][j + 1]), t[1]);
  y[2] = cjd.pmul(numext::real(A[2][j + 2]), t[2]);
  y[3] = cjd.pmul(numext::real(A[3][j + 3]), t[3]);
  auto addPair = [&](int k, int l) EIGEN_LAMBDA_ALWAYS_INLINE {
    int row = IsUpper ? k : l, col = IsUpper ? l : k;
    y[row] = cj0.pmadd(A[col][j + row], t[col], y[row]);
    d[col] = cj1.pmadd(A[col][j + row], rhs[j + row], d[col]);
  };
  addPair(0, 1);
  addPair(0, 2);
  addPair(0, 3);
  addPair(1, 2);
  addPair(1, 3);
  addPair(2, 3);
}

// The kernel for real numbers, and for all others without packets of real and imaginary parts.
template <typename Scalar, typename Index, bool IsUpper, bool ConjA, bool ConjAt, bool ConjRhs, bool ComplexPacket>
struct symv_kernel {
  using Packet = typename packet_traits<Scalar>::type;
  using RealScalar = typename NumTraits<Scalar>::Real;
  static constexpr int PacketSize = unpacket_traits<Packet>::size;

  template <bool Prefetch>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void run(Index size, Index skip, const Scalar* lhs, Index lhsStride,
                                                        const Scalar* rhs, Scalar* res, Scalar alpha) {
    Index colBegin = IsUpper ? skip : Index(0), colEnd = IsUpper ? size : size - skip;
    conj_helper<Scalar, Scalar, ConjA, false> cj0;
    conj_helper<Scalar, Scalar, ConjAt, ConjRhs> cj1;
    conj_helper<RealScalar, Scalar, false, false> cjd;
    conj_helper<Packet, Packet, ConjA, false> pcj0;
    conj_helper<Packet, Packet, ConjAt, ConjRhs> pcj1;
    conj_if<ConjRhs> cjx;
    // The packets in a cache line, but at most 4.
    constexpr int LinePackets = plain_enum_min(4, plain_enum_max(1, 64 / int(sizeof(Scalar) * PacketSize)));

    Index blocksEnd = numext::round_down(colEnd, 4);
    for (Index j = colBegin; j < blocksEnd; j += 4) {
      const Scalar* A[4] = {lhs + j * lhsStride, lhs + (j + 1) * lhsStride, lhs + (j + 2) * lhsStride,
                            lhs + (j + 3) * lhsStride};
      Scalar t[4] = {pmul(alpha, cjx(rhs[j])), pmul(alpha, cjx(rhs[j + 1])), pmul(alpha, cjx(rhs[j + 2])),
                     pmul(alpha, cjx(rhs[j + 3]))};

      Scalar y[4], d[4] = {Scalar(0), Scalar(0), Scalar(0), Scalar(0)};
      symv_diagonal_block<IsUpper, ConjA, ConjAt, ConjRhs>(A, j, t, rhs, y, d);

      // The rows above or below the diagonal block.
      Index i = IsUpper ? 0 : j + 4;
      Index end = IsUpper ? j : size;
      auto scalarRows = [&](Index stop) EIGEN_LAMBDA_ALWAYS_INLINE {
        for (; i < stop; ++i) {
          Scalar a0 = A[0][i], a1 = A[1][i], a2 = A[2][i], a3 = A[3][i], x = rhs[i];
          res[i] = cj0.pmadd(a3, t[3], cj0.pmadd(a2, t[2], cj0.pmadd(a1, t[1], cj0.pmadd(a0, t[0], res[i]))));
          d[0] = cj1.pmadd(a0, x, d[0]);
          d[1] = cj1.pmadd(a1, x, d[1]);
          d[2] = cj1.pmadd(a2, x, d[2]);
          d[3] = cj1.pmadd(a3, x, d[3]);
        }
      };
      // In long columns, align the result, and with it often the matrix and rhs.
      if (end - i >= 16 * PacketSize) scalarRows(i + first_default_aligned(res + i, end - i));
      Packet t0 = pset1<Packet>(t[0]), t1 = pset1<Packet>(t[1]), t2 = pset1<Packet>(t[2]), t3 = pset1<Packet>(t[3]);
      Packet d0 = pset1<Packet>(Scalar(0)), d1 = d0, d2 = d0, d3 = d0;
      auto packetRows = [&]() EIGEN_LAMBDA_ALWAYS_INLINE {
        Packet a0 = ploadu<Packet>(A[0] + i), a1 = ploadu<Packet>(A[1] + i);
        Packet a2 = ploadu<Packet>(A[2] + i), a3 = ploadu<Packet>(A[3] + i);
        Packet x = ploadu<Packet>(rhs + i), r = ploadu<Packet>(res + i);
        r = pcj0.pmadd(a0, t0, r);
        r = pcj0.pmadd(a1, t1, r);
        r = pcj0.pmadd(a2, t2, r);
        r = pcj0.pmadd(a3, t3, r);
        d0 = pcj1.pmadd(a0, x, d0);
        d1 = pcj1.pmadd(a1, x, d1);
        d2 = pcj1.pmadd(a2, x, d2);
        d3 = pcj1.pmadd(a3, x, d3);
        pstoreu(res + i, r);
        i += PacketSize;
      };
      EIGEN_IF_CONSTEXPR (Prefetch) {
        // The prefetches and packets are written out, as GCC does not unroll short loops at -O2.
        while (i + LinePackets * PacketSize <= end) {
          prefetch(A[0] + i + 4 * lhsStride);
          prefetch(A[1] + i + 4 * lhsStride);
          prefetch(A[2] + i + 4 * lhsStride);
          prefetch(A[3] + i + 4 * lhsStride);
          packetRows();
          EIGEN_IF_CONSTEXPR (LinePackets > 1) packetRows();
          EIGEN_IF_CONSTEXPR (LinePackets > 2) packetRows();
          EIGEN_IF_CONSTEXPR (LinePackets > 3) packetRows();
        }
      }
      while (i + PacketSize <= end) packetRows();
      d[0] += predux(d0);
      d[1] += predux(d1);
      d[2] += predux(d2);
      d[3] += predux(d3);
      scalarRows(end);

      res[j] += pmadd(alpha, d[0], y[0]);
      res[j + 1] += pmadd(alpha, d[1], y[1]);
      res[j + 2] += pmadd(alpha, d[2], y[2]);
      res[j + 3] += pmadd(alpha, d[3], y[3]);
    }

    // The remaining columns.
    for (Index j = blocksEnd; j < colEnd; ++j) {
      const Scalar* A0 = lhs + j * lhsStride;
      Scalar t = pmul(alpha, cjx(rhs[j]));
      Index i = IsUpper ? 0 : j + 1;
      Index end = IsUpper ? j : size;
      Packet t0 = pset1<Packet>(t), d0 = pset1<Packet>(Scalar(0));
      for (; i + PacketSize <= end; i += PacketSize) {
        Packet a0 = ploadu<Packet>(A0 + i);
        d0 = pcj1.pmadd(a0, ploadu<Packet>(rhs + i), d0);
        pstoreu(res + i, pcj0.pmadd(a0, t0, ploadu<Packet>(res + i)));
      }
      Scalar d = predux(d0);
      for (; i < end; ++i) {
        res[i] = cj0.pmadd(A0[i], t, res[i]);
        d = cj1.pmadd(A0[i], rhs[i], d);
      }
      res[j] += pmadd(alpha, d, cjd.pmul(numext::real(A0[j]), t));
    }
  }
};

// The kernel for packets of complex numbers. It sums products of real packets, and combines the sums at the end:
//   u = a real(t), v = a imag(t)  give  a t = u + i v and conj(a) t = conj(u) + i conj(v),
//   p = a x, q = a flip(x), by coefficients,  give the real and imaginary parts of the sum of a x or conj(a) x.
// The partial sums can overflow where those of the complex products would not.
template <typename Scalar, typename Index, bool IsUpper, bool ConjA, bool ConjAt, bool ConjRhs>
struct symv_kernel<Scalar, Index, IsUpper, ConjA, ConjAt, ConjRhs, true> {
  using Packet = typename packet_traits<Scalar>::type;
  using RealScalar = typename NumTraits<Scalar>::Real;
  using RealPacket = typename unpacket_traits<Packet>::as_real;
  static constexpr int PacketSize = unpacket_traits<Packet>::size;

  // res + a t from u, which started at conj(res) if ConjA and at res otherwise, and v.
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Packet combine(const RealPacket& u, const RealPacket& v) {
    Packet flipped = pcplxflip(Packet(v));
    return ConjA ? padd(pconj(Packet(u)), flipped) : psub(Packet(u), pconj(flipped));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar reduce(const RealPacket& p, const RealPacket& q) {
    Scalar r = predux(Packet(p)), s = predux(Packet(q));
    return ConjAt ? Scalar(numext::real(r) + numext::imag(r), numext::real(s) - numext::imag(s))
                  : Scalar(numext::real(r) - numext::imag(r), numext::real(s) + numext::imag(s));
  }

  template <bool Prefetch>
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE void run(Index size, Index skip, const Scalar* lhs, Index lhsStride,
                                                        const Scalar* rhs, Scalar* res, Scalar alpha) {
    Index colBegin = IsUpper ? skip : Index(0), colEnd = IsUpper ? size : size - skip;
    conj_helper<Scalar, Scalar, ConjA, false> cj0;
    conj_helper<Scalar, Scalar, ConjAt, ConjRhs> cj1;
    conj_helper<RealScalar, Scalar, false, false> cjd;
    conj_if<ConjA> cjr;
    conj_if<ConjRhs> cjx;
    const RealPacket zero = pset1<RealPacket>(RealScalar(0));

    Index blocksEnd = numext::round_down(colEnd, 4);
    for (Index j = colBegin; j < blocksEnd; j += 4) {
      const Scalar* A[4] = {lhs + j * lhsStride, lhs + (j + 1) * lhsStride, lhs + (j + 2) * lhsStride,
                            lhs + (j + 3) * lhsStride};
      Scalar t[4] = {pmul(alpha, cjx(rhs[j])), pmul(alpha, cjx(rhs[j + 1])), pmul(alpha, cjx(rhs[j + 2])),
                     pmul(alpha, cjx(rhs[j + 3]))};

      // The rows above or below the diagonal block.
      Index i = IsUpper ? 0 : j + 4;
      Index end = IsUpper ? j : size;
      RealPacket tr0 = pset1<RealPacket>(numext::real(t[0])), ti0 = pset1<RealPacket>(numext::imag(t[0]));
      RealPacket tr1 = pset1<RealPacket>(numext::real(t[1])), ti1 = pset1<RealPacket>(numext::imag(t[1]));
      RealPacket tr2 = pset1<RealPacket>(numext::real(t[2])), ti2 = pset1<RealPacket>(numext::imag(t[2]));
      RealPacket tr3 = pset1<RealPacket>(numext::real(t[3])), ti3 = pset1<RealPacket>(numext::imag(t[3]));
      RealPacket p0 = zero, p1 = zero, p2 = zero, p3 = zero, q0 = zero, q1 = zero, q2 = zero, q3 = zero;
      for (; i + PacketSize <= end; i += PacketSize) {
        RealPacket a0 = ploadu<Packet>(A[0] + i).v, a1 = ploadu<Packet>(A[1] + i).v;
        RealPacket a2 = ploadu<Packet>(A[2] + i).v, a3 = ploadu<Packet>(A[3] + i).v;
        Packet px = cjx.pconj(ploadu<Packet>(rhs + i));
        RealPacket x = px.v, xf = pcplxflip(px).v;
        RealPacket u = cjr.pconj(ploadu<Packet>(res + i)).v, v = pmul(a0, ti0);
        u = pmadd(a0, tr0, u);
        u = pmadd(a1, tr1, u);
        v = pmadd(a1, ti1, v);
        u = pmadd(a2, tr2, u);
        v = pmadd(a2, ti2, v);
        u = pmadd(a3, tr3, u);
        v = pmadd(a3, ti3, v);
        p0 = pmadd(a0, x, p0);
        q0 = pmadd(a0, xf, q0);
        p1 = pmadd(a1, x, p1);
        q1 = pmadd(a1, xf, q1);
        p2 = pmadd(a2, x, p2);
        q2 = pmadd(a2, xf, q2);
        p3 = pmadd(a3, x, p3);
        q3 = pmadd(a3, xf, q3);
        pstoreu(res + i, combine(u, v));
      }
      // The last rows, with partial packets where there can be more than one row.
      if (PacketSize > 2 && has_packet_segment<Packet>::value && i < end) {
        RealPacket a0 = ploaduSegment<Packet>(A[0] + i, 0, end - i).v,
                   a1 = ploaduSegment<Packet>(A[1] + i, 0, end - i).v;
        RealPacket a2 = ploaduSegment<Packet>(A[2] + i, 0, end - i).v,
                   a3 = ploaduSegment<Packet>(A[3] + i, 0, end - i).v;
        Packet px = cjx.pconj(ploaduSegment<Packet>(rhs + i, 0, end - i));
        RealPacket x = px.v, xf = pcplxflip(px).v;
        RealPacket u = cjr.pconj(ploaduSegment<Packet>(res + i, 0, end - i)).v, v = pmul(a0, ti0);
        u = pmadd(a0, tr0, u);
        u = pmadd(a1, tr1, u);
        v = pmadd(a1, ti1, v);
        u = pmadd(a2, tr2, u);
        v = pmadd(a2, ti2, v);
        u = pmadd(a3, tr3, u);
        v = pmadd(a3, ti3, v);
        p0 = pmadd(a0, x, p0);
        q0 = pmadd(a0, xf, q0);
        p1 = pmadd(a1, x, p1);
        q1 = pmadd(a1, xf, q1);
        p2 = pmadd(a2, x, p2);
        q2 = pmadd(a2, xf, q2);
        p3 = pmadd(a3, x, p3);
        q3 = pmadd(a3, xf, q3);
        pstoreuSegment(res + i, combine(u, v), 0, end - i);
        i = end;
      }
      Scalar d[4] = {reduce(p0, q0), reduce(p1, q1), reduce(p2, q2), reduce(p3, q3)};
      for (; i < end; ++i) {
        Scalar a0 = A[0][i], a1 = A[1][i], a2 = A[2][i], a3 = A[3][i], x = rhs[i];
        res[i] = cj0.pmadd(a3, t[3], cj0.pmadd(a2, t[2], cj0.pmadd(a1, t[1], cj0.pmadd(a0, t[0], res[i]))));
        d[0] = cj1.pmadd(a0, x, d[0]);
        d[1] = cj1.pmadd(a1, x, d[1]);
        d[2] = cj1.pmadd(a2, x, d[2]);
        d[3] = cj1.pmadd(a3, x, d[3]);
      }

      Scalar y[4];
      symv_diagonal_block<IsUpper, ConjA, ConjAt, ConjRhs>(A, j, t, rhs, y, d);
      res[j] += pmadd(alpha, d[0], y[0]);
      res[j + 1] += pmadd(alpha, d[1], y[1]);
      res[j + 2] += pmadd(alpha, d[2], y[2]);
      res[j + 3] += pmadd(alpha, d[3], y[3]);
    }

    // The remaining columns.
    for (Index j = blocksEnd; j < colEnd; ++j) {
      const Scalar* A0 = lhs + j * lhsStride;
      Scalar t = pmul(alpha, cjx(rhs[j]));
      Index i = IsUpper ? 0 : j + 1;
      Index end = IsUpper ? j : size;
      RealPacket tr = pset1<RealPacket>(numext::real(t)), ti = pset1<RealPacket>(numext::imag(t)), p = zero, q = zero;
      for (; i + PacketSize <= end; i += PacketSize) {
        RealPacket a = ploadu<Packet>(A0 + i).v;
        Packet x = cjx.pconj(ploadu<Packet>(rhs + i));
        p = pmadd(a, x.v, p);
        q = pmadd(a, pcplxflip(x).v, q);
        pstoreu(res + i, combine(pmadd(a, tr, cjr.pconj(ploadu<Packet>(res + i)).v), pmul(a, ti)));
      }
      Scalar d = reduce(p, q);
      for (; i < end; ++i) {
        res[i] = cj0.pmadd(A0[i], t, res[i]);
        d = cj1.pmadd(A0[i], rhs[i], d);
      }
      res[j] += pmadd(alpha, d, cjd.pmul(numext::real(A0[j]), t));
    }
  }
};

template <typename Scalar, typename Index, int StorageOrder, int UpLo, bool ConjugateLhs, bool ConjugateRhs,
          int Version = Specialized>
struct selfadjoint_matrix_vector_product {
  // MaxSize is a bound of size at compile time, or Dynamic.
  template <int MaxSize = Dynamic>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE void run(Index size, const Scalar* lhs, Index lhsStride,
                                                        const Scalar* rhs, Scalar* res, Scalar alpha) {
    EIGEN_IF_CONSTEXPR (symv_may_prefetch<Scalar, MaxSize>()) {
      if (!symv_is_small<Scalar>(size)) return run_large(size, lhs, lhsStride, rhs, res, alpha);
    }
    run_kernel<false>(size, 0, lhs, lhsStride, rhs, res, alpha);
  }

 private:
  static constexpr bool IsRowMajor = StorageOrder == RowMajor;
  static constexpr bool IsUpper = IsRowMajor == (UpLo == Lower);

  static EIGEN_DEVICE_FUNC EIGEN_DONT_INLINE void run_large(Index size, const Scalar* lhs, Index lhsStride,
                                                            const Scalar* rhs, Scalar* res, Scalar alpha) {
    Index rows = symv_prefetch_rows<Scalar>(size);
    if (rows == 0) return run_kernel<false>(size, 0, lhs, lhsStride, rhs, res, alpha);
    // The short columns are a triangle of their own. Keep the blocks of 4 columns, and their order.
    rows = IsUpper ? numext::round_down(rows, 4) : size - numext::round_down(size - rows, 4);
    Index start = IsUpper ? Index(0) : size - rows;
    if (!IsUpper) run_kernel<false>(size, rows, lhs, lhsStride, rhs, res, alpha);
    run_kernel<true>(rows, 0, lhs + start * (lhsStride + 1), lhsStride, rhs + start, res + start, alpha);
    if (IsUpper) run_kernel<false>(size, rows, lhs, lhsStride, rhs, res, alpha);
  }

  // Two functions, so that the prefetching does not affect the code for small matrices.
  template <bool Prefetch>
  static EIGEN_DONT_INLINE EIGEN_DEVICE_FUNC void run_kernel(Index size, Index skip, const Scalar* lhs, Index lhsStride,
                                                             const Scalar* rhs, Scalar* res, Scalar alpha) {
    constexpr bool IsComplex = NumTraits<Scalar>::IsComplex;
    // A packet of complex numbers holds a packet `v` of their real and imaginary parts.
    constexpr bool ComplexPacket = IsComplex && !is_scalar<typename packet_traits<Scalar>::type>::value;
    // Without prefetching, no columns are left out.
    if (!symv_may_prefetch<Scalar, Dynamic>()) skip = 0;
    symv_kernel<Scalar, Index, IsUpper, IsComplex && logical_xor(ConjugateLhs, IsRowMajor),
                IsComplex && logical_xor(ConjugateLhs, !IsRowMajor), ConjugateRhs,
                ComplexPacket>::template run<Prefetch>(size, skip, lhs, lhsStride, rhs, res, alpha);
  }
};

}  // end namespace internal

/***************************************************************************
 * Wrapper to product_selfadjoint_vector
 ***************************************************************************/

namespace internal {

template <typename Lhs, int LhsMode, typename Rhs>
struct selfadjoint_product_impl<Lhs, LhsMode, false, Rhs, 0, true> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  using LhsBlasTraits = internal::blas_traits<Lhs>;
  using ActualLhsType = typename LhsBlasTraits::DirectLinearAccessType;
  using ActualLhsTypeCleaned = internal::remove_all_t<ActualLhsType>;

  using RhsBlasTraits = internal::blas_traits<Rhs>;
  using ActualRhsType = typename RhsBlasTraits::DirectLinearAccessType;

  enum { LhsUpLo = LhsMode & (Upper | Lower) };

  // Verify that the Rhs is a vector in the correct orientation.
  // Otherwise, we break the assumption that we are multiplying
  // MxN * Nx1.
  static_assert(Rhs::ColsAtCompileTime == 1 || Rhs::ColsAtCompileTime == Dynamic, "The RHS must have one column.");

  template <typename Dest>
  static EIGEN_DEVICE_FUNC void run(Dest& dest, const Lhs& a_lhs, const Rhs& a_rhs, const Scalar& alpha) {
#ifdef EIGEN_GPU_COMPILE_PHASE
    // Device code computes one coefficient at a time, as for a matrix.
    selfadjoint_product_impl<Lhs, LhsMode, false, Rhs, 0, false>::run(dest, a_lhs, a_rhs, alpha);
#else
    using ResScalar = typename Dest::Scalar;
    using RhsScalar = typename Rhs::Scalar;

    EIGEN_INTERNAL_ASSERT_SAME_ROWS(dest, a_lhs);
    EIGEN_INTERNAL_ASSERT_SAME_COLS(dest, a_rhs);

    if (is_identically_zero(alpha) || LhsBlasTraits::hasZeroScalarFactor(a_lhs) ||
        RhsBlasTraits::hasZeroScalarFactor(a_rhs))
      return;
    Scalar actualAlpha = combine_scalar_factors(alpha, a_lhs, a_rhs);

    add_const_on_value_type_t<ActualLhsType> lhs = LhsBlasTraits::extract(a_lhs);
    add_const_on_value_type_t<ActualRhsType> actualRhs = RhsBlasTraits::extract(a_rhs);
    const auto& rhs = as_vector<Vertical>(actualRhs);
    using ActualRhsTypeCleaned = internal::remove_all_t<decltype(rhs)>;

    // Empty product, return early.  Otherwise, we get `nullptr` use errors below when we try to access
    // coeffRef(0,0).
    if (lhs.size() == 0) return;

    // make sure Dest is a compile-time vector type (bug 1166)
    using ActualDest = std::conditional_t<Dest::IsVectorAtCompileTime, Dest, typename Dest::ColXpr>;

    enum {
      EvalToDest = (ActualDest::InnerStrideAtCompileTime == 1),
      UseRhs = (ActualRhsTypeCleaned::InnerStrideAtCompileTime == 1)
    };

    internal::gemv_static_vector_if<ResScalar, ActualDest::SizeAtCompileTime, ActualDest::MaxSizeAtCompileTime,
                                    !EvalToDest>
        static_dest;
    internal::gemv_static_vector_if<RhsScalar, ActualRhsTypeCleaned::SizeAtCompileTime,
                                    ActualRhsTypeCleaned::MaxSizeAtCompileTime, !UseRhs>
        static_rhs;

    ei_declare_aligned_stack_constructed_variable(ResScalar, actualDestPtr, dest.size(),
                                                  EvalToDest ? dest.data() : static_dest.data());

    ei_declare_aligned_stack_constructed_variable_if(!UseRhs, RhsScalar, rhsBuffer, rhs.size(), static_rhs.data());
    const RhsScalar* actualRhsPtr = UseRhs ? rhs.data() : rhsBuffer;

    internal::gemv_prepare_destination<EvalToDest>(dest, actualDestPtr);
    internal::gemv_prepare_rhs<UseRhs>(rhs, rhsBuffer);

    using Product = internal::selfadjoint_matrix_vector_product<
        Scalar, Index, (internal::traits<ActualLhsTypeCleaned>::Flags & RowMajorBit) ? RowMajor : ColMajor,
        int(LhsUpLo), bool(LhsBlasTraits::NeedToConjugate), bool(RhsBlasTraits::NeedToConjugate)>;
    Product::template run<int(ActualLhsTypeCleaned::MaxRowsAtCompileTime)>(
        lhs.rows(), &lhs.coeffRef(0, 0), lhs.outerStride(), actualRhsPtr, actualDestPtr, actualAlpha);

    internal::gemv_copy_destination<EvalToDest>(dest, actualDestPtr);
#endif
  }
};

template <typename Lhs, typename Rhs, int RhsMode>
struct selfadjoint_product_impl<Lhs, 0, true, Rhs, RhsMode, false> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;
  enum { RhsUpLo = RhsMode & (Upper | Lower) };

  template <typename Dest>
  static EIGEN_DEVICE_FUNC void run(Dest& dest, const Lhs& a_lhs, const Rhs& a_rhs, const Scalar& alpha) {
    // let's simply transpose the product
    Transpose<Dest> destT(dest);
    selfadjoint_product_impl<Transpose<const Rhs>, int(RhsUpLo) == Upper ? Lower : Upper, false, Transpose<const Lhs>,
                             0, true>::run(destT, a_rhs.transpose(), a_lhs.transpose(), alpha);
  }
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_SELFADJOINT_MATRIX_VECTOR_H
