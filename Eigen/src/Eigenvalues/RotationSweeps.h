// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_ROTATION_SWEEPS_H
#define EIGEN_ROTATION_SWEEPS_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {
namespace internal {

/** \internal
 * Records plane rotations of adjacent columns, and applies them to a matrix many at a time: Q <- Q G_0 G_1 ...
 *
 * A sweep is a run of rotations of the columns (k, k+1), (k+1, k+2), ... Rotation k of a sweep needs from the sweep
 * before it only the rotations up to k + 1, so K sweeps advance together, each one column behind its predecessor. A
 * column then stays in registers for K rotations. This is the wavefront of Van Zee, van de Geijn and Quintana-Orti,
 * "Restructuring the tridiagonal and bidiagonal QR algorithms for performance", ACM TOMS 40(3), 2014.
 *
 * The rows of Q are independent. Blocks of them are copied to a buffer, padded to whole packets, and rotated there.
 * Each row goes through the same packet operations whatever its block, so the result does not depend on the storage of
 * Q. */
template <typename MatrixType>
class rotation_sweeps {
 public:
  using Scalar = typename MatrixType::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  // Complex rows are rotated as two real ones, which needs the layout of std::complex.
  static constexpr bool Supported =
      std::is_floating_point<RealScalar>::value &&
      (!NumTraits<Scalar>::IsComplex || std::is_same<Scalar, std::complex<RealScalar>>::value);

  /** Whether to batch the rotations of \a q. While it fits in the L2 cache, the copies cost more than they save. */
  static bool worthwhile(const MatrixType& q) { return q.size() * Index(sizeof(Scalar)) > l2CacheSize(); }

  explicit rotation_sweeps(MatrixType& q)
      : m_q(q),
        m_rotations(2 * MaxSweeps * numext::maxi<Index>(q.cols() - 1, 1)),
        m_sweeps(4 * MaxSweeps),
        m_buffer(BlockRows * q.cols()) {}

  /** Q <- Q G, with G the rotation \a rot of the columns k and k + 1. */
  void push(Index k, const JacobiRotation<RealScalar>& rot) {
    if (m_sweepCount == 0 || k != m_sweeps[m_sweepCount - 1].end) {
      // Room for the longest sweep, so that a flush does not divide one.
      if (m_sweepCount == Index(m_sweeps.size()) || m_size + 2 * (m_q.cols() - 1 - k) > m_rotations.size()) flush();
      m_sweeps[m_sweepCount++] = {k, k, m_size};
    }
    m_rotations[m_size++] = rot.c();
    m_rotations[m_size++] = rot.s();
    ++m_sweeps[m_sweepCount - 1].end;
  }

  void flush() {
    if (m_sweepCount == 0) return;
    Index first = m_q.cols(), last = 0;
    for (Index i = 0; i < m_sweepCount; ++i) {
      first = numext::mini(first, m_sweeps[i].begin);
      last = numext::maxi(last, m_sweeps[i].end);
    }
    for (Index row = 0; row < m_q.rows(); row += BlockRows) apply(row, first, last + 1 - first);
    m_sweepCount = m_size = 0;
  }

 private:
  using Packet = typename packet_traits<RealScalar>::type;
  static constexpr int PacketSize = unpacket_traits<Packet>::size;
  // With this many packets of rows and fused sweeps, a kernel keeps its operands in 16 registers.
  static constexpr int PanelPackets = PacketSize == 1 ? 2 : 3;
  static constexpr int FusedSweeps = 3;
  static constexpr int PanelSize = PanelPackets * PacketSize;
  static constexpr int PanelRows = PanelSize / (NumTraits<Scalar>::IsComplex ? 2 : 1);
  static constexpr int BlockRows = 2 * PanelRows;
  static constexpr int MaxSweeps = 64;

  struct sweep {
    Index begin, end;  // of the first columns of its rotations
    Index offset;      // in m_rotations
  };

  // Applies all sweeps to the rows of one block. Its panels are stored one after the other.
  void apply(Index row, Index firstCol, Index cols) {
    Scalar* buffer = m_buffer.data();
    Index rows = numext::mini(Index(BlockRows), m_q.rows() - row);
    Index panels = numext::div_ceil(rows, Index(PanelRows));
    auto forEachPiece = [&](const auto& f) {
      for (Index j = 0; j < cols; ++j)
        for (Index p = 0; p < panels; ++p)
          f(buffer + PanelRows * (p * cols + j), row + p * PanelRows, firstCol + j,
            numext::mini(Index(PanelRows), rows - p * PanelRows));
    };
    using Piece = Map<Matrix<Scalar, Dynamic, 1>>;
    using FullPiece = Map<Matrix<Scalar, PanelRows, 1>>;
    forEachPiece([&](Scalar* to, Index i, Index j, Index size) {
      if (size == PanelRows) {
        FullPiece{to} = m_q.col(j).template segment<PanelRows>(i);
      } else {
        Piece{to, size} = m_q.col(j).segment(i, size);
        Piece{to + size, PanelRows - size}.setZero();
      }
    });
    for (Index p = 0; p < panels; ++p) {
      RealScalar* panel = reinterpret_cast<RealScalar*>(buffer + PanelRows * p * cols) - PanelSize * firstCol;
      Index i = 0;
      for (; i + FusedSweeps <= m_sweepCount; i += FusedSweeps) apply_fused<FusedSweeps>(&m_sweeps[i], panel);
      for (; i < m_sweepCount; ++i) run<1>(&m_sweeps[i], m_sweeps[i].begin, m_sweeps[i].end, panel);
    }
    forEachPiece([&](Scalar* from, Index i, Index j, Index size) {
      if (size == PanelRows)
        m_q.col(j).template segment<PanelRows>(i) = FullPiece(from);
      else
        m_q.col(j).segment(i, size) = Piece(from, size);
    });
  }

  // Sweep i of the group applies its rotation k = j - i in step j of the wavefront, for the j at which all sweeps have
  // one. What they have before and after those is applied sweep by sweep.
  template <int K>
  void apply_fused(const sweep* s, RealScalar* panel) const {
    Index begin = 0, end = m_q.cols();
    for (int i = 0; i < K; ++i) {
      begin = numext::maxi(begin, s[i].begin + i);
      end = numext::mini(end, s[i].end + i);
    }
    if (begin >= end) {
      for (int i = 0; i < K; ++i) run<1>(s + i, s[i].begin, s[i].end, panel);
      return;
    }
    for (int i = 0; i < K; ++i) run<1>(s + i, s[i].begin, begin - i, panel);
    run<K>(s, begin, end, panel);
    for (int i = 0; i < K; ++i) run<1>(s + i, end - i, s[i].end, panel);
  }

  template <int K>
  EIGEN_DONT_INLINE void run(const sweep* s, Index begin, Index end, RealScalar* panel) const {
    if (begin >= end) return;
    const RealScalar* rotations[K];
    for (int i = 0; i < K; ++i) rotations[i] = m_rotations.data() + s[i].offset + 2 * (begin - i - s[i].begin);
    // left[i] is column j - i, which sweep i has rotated with column j - i - 1.
    Packet left[K][PanelPackets];
    for (int i = 0; i < K; ++i)
      for (int p = 0; p < PanelPackets; ++p)
        left[i][p] = ploadu<Packet>(panel + PanelSize * (begin - i) + p * PacketSize);
    for (Index j = begin; j < end; ++j) {
      RealScalar* column = panel + PanelSize * (j + 1);
      Packet right[PanelPackets];
      EIGEN_UNROLL_LOOP
      for (int p = 0; p < PanelPackets; ++p) right[p] = ploadu<Packet>(column + p * PacketSize);
      EIGEN_UNROLL_LOOP
      for (int i = 0; i < K; ++i) {
        Packet c = pset1<Packet>(rotations[i][0]), s1 = pset1<Packet>(rotations[i][1]);
        rotations[i] += 2;
        EIGEN_UNROLL_LOOP
        for (int p = 0; p < PanelPackets; ++p) {
          Packet x = left[i][p];
          left[i][p] = pmadd(c, right[p], pmul(s1, x));
          right[p] = pmsub(c, x, pmul(s1, right[p]));
        }
      }
      EIGEN_UNROLL_LOOP
      for (int p = 0; p < PanelPackets; ++p) pstoreu(column - PanelSize * K + p * PacketSize, right[p]);
    }
    for (int i = 0; i < K; ++i)
      for (int p = 0; p < PanelPackets; ++p) pstoreu(panel + PanelSize * (end - i) + p * PacketSize, left[i][p]);
  }

  MatrixType& m_q;
  Matrix<RealScalar, Dynamic, 1> m_rotations;  // c and s of each rotation
  std::vector<sweep> m_sweeps;
  Matrix<Scalar, Dynamic, 1> m_buffer;
  Index m_sweepCount = 0;
  Index m_size = 0;
};

}  // namespace internal
}  // namespace Eigen

#endif  // EIGEN_ROTATION_SWEEPS_H
