// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2010 Vincent Lejeune
// Copyright (C) 2010 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_BLOCK_HOUSEHOLDER_H
#define EIGEN_BLOCK_HOUSEHOLDER_H

// This file contains some helper functions to deal with block householder reflectors

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

/** \internal
 * Width of a block reflector: the nearest to \a target, in ratio, of 8, 16, 24, 32, 48 that is a whole number of
 * packets, or one packet if none is. The width is the row count of the product V^* * C, which is fastest when the
 * rows fill whole packets. Blocks wider than 48 measured no faster.
 */
template <typename Scalar>
EIGEN_DEVICE_FUNC Index block_householder_width(double target) {
  constexpr Index kPacketSize = packet_traits<Scalar>::size;
  const Index kWidths[] = {8, 16, 24, 32, 48};
  Index width = kPacketSize;
  double distance = NumTraits<double>::highest();
  for (Index w : kWidths) {
    const double d = numext::maxi(double(w) / target, target / double(w));
    if (w % kPacketSize == 0 && d < distance) {
      width = w;
      distance = d;
    }
  }
  return width;
}

/** \internal
 * Width b of the block reflectors applied on the left of a matrix with \a cols columns. Forming T adds b / (4 * cols)
 * to the work of applying a block, and each block streams the destination once: b ~ sqrt(cols) balances the two.
 */
template <typename Scalar>
EIGEN_DEVICE_FUNC Index block_householder_width_on_the_left(Index cols) {
  return block_householder_width<Scalar>(numext::sqrt(8.0 * double(cols)));
}

/** \internal
 * Fewest reflectors in a sequence that is applied on the left through block reflectors; 0 sets no floor. A block
 * reflector moves the multiply-adds from level 2 to level 3, and for a short sequence that pays only when level 3 is
 * the faster of the two per multiply-add: measured with packets of 32 and 64 bytes (AVX2, AVX-512) and with NEON.
 * With 16-byte SSE packets and in scalar code, block reflectors measured slower than single ones at nearly every size
 * for sequences of 8 to 32 reflectors, so those keep single reflectors below 48.
 */
template <typename Scalar>
EIGEN_DEVICE_FUNC constexpr Index block_householder_min_length_on_the_left() {
#ifdef EIGEN_VECTORIZE_NEON
  constexpr Index kMinPacketBytes = 16;
#else
  constexpr Index kMinPacketBytes = 32;
#endif
  return packet_traits<Scalar>::Vectorizable &&
                 Index(packet_traits<Scalar>::size) * Index(sizeof(Scalar)) >= kMinPacketBytes
             ? 0
             : 48;
}

/** \internal
 * Whether to apply \a nbVecs reflectors of length \a rows to \a cols columns as one block reflector rather than one
 * at a time. The block form does the same 2 * nbVecs * rows * cols multiply-adds at level 3 in one pass over the
 * destination instead of nbVecs passes at level 2, and adds nbVecs^2 * rows / 2 to form T. Measured on AVX2,
 * AVX-512 and NEON, that pays from 8 columns on once sizeof(Scalar) * rows * cols^2 >= 2^20, where the level 2
 * passes leave the cache, and from 48 columns on at any size.
 */
template <typename Scalar>
EIGEN_DEVICE_FUNC bool use_block_householder_on_the_left(Index nbVecs, Index rows, Index cols) {
  constexpr Index kMinVecs = 4;
  constexpr Index kMinCols = 8;
  constexpr Index kWideCols = 48;
  constexpr double kMinBytesTimesCols = 1048576.0;
  if (nbVecs < kMinVecs || cols < kMinCols) return false;
  return cols >= kWideCols || double(sizeof(Scalar)) * double(rows) * double(cols) * double(cols) >= kMinBytesTimesCols;
}

/** \internal
 * The last \a size entries of a column of the Householder vectors, and their bottom right corner. With direct access
 * these are maps of the storage. A block holds a copy of the expression it nests, and for a block of a block, built
 * for every reflector, those copies cost more than the arithmetic of a narrow panel.
 */
template <typename VectorsType, bool HasDirectAccess = has_direct_access<VectorsType>::value>
struct householder_vectors_view {
  static auto columnTail(const VectorsType& vectors, Index col, Index size) { return vectors.col(col).tail(size); }
  static auto bottomRightCorner(const VectorsType& vectors, Index rows, Index cols) {
    return vectors.bottomRightCorner(rows, cols);
  }
};

template <typename VectorsType>
struct householder_vectors_view<VectorsType, true> {
  using Scalar = typename VectorsType::Scalar;
  using ColumnStride = InnerStride<VectorsType::IsRowMajor ? int(outer_stride_at_compile_time<VectorsType>::value)
                                                           : int(inner_stride_at_compile_time<VectorsType>::value)>;
  using CornerStride =
      Stride<outer_stride_at_compile_time<VectorsType>::value, inner_stride_at_compile_time<VectorsType>::value>;
  using ColumnTail = Map<const Matrix<Scalar, Dynamic, 1>, 0, ColumnStride>;
  using Corner =
      Map<const Matrix<Scalar, Dynamic, Dynamic, VectorsType::IsRowMajor ? RowMajor : ColMajor>, 0, CornerStride>;

  static ColumnTail columnTail(const VectorsType& vectors, Index col, Index size) {
    return ColumnTail(&vectors.coeffRef(vectors.rows() - size, col), size,
                      ColumnStride(VectorsType::IsRowMajor ? vectors.outerStride() : vectors.innerStride()));
  }
  static Corner bottomRightCorner(const VectorsType& vectors, Index rows, Index cols) {
    return Corner(&vectors.coeffRef(vectors.rows() - rows, vectors.cols() - cols), rows, cols,
                  CornerStride(vectors.outerStride(), vectors.innerStride()));
  }
};

/** \internal
 * Forms the upper triangular factor T of the block reflector I - V T V^* without modifying the reflectors in
 * \a vectors. \a workspace holds vectors.cols() scalars.
 */
template <typename TriangularFactorType, typename VectorsType, typename CoeffsType>
void make_block_householder_triangular_factor(TriangularFactorType& triFactor, const VectorsType& vectors,
                                              const CoeffsType& hCoeffs,
                                              typename TriangularFactorType::Scalar* workspace) {
  using Scalar = typename TriangularFactorType::Scalar;
  using RowVector = Matrix<Scalar, 1, Dynamic>;
  using VectorsView = householder_vectors_view<VectorsType>;
  static_assert(has_direct_access<TriangularFactorType>::value, "the triangular factor must have direct access");
  // The row and the trailing corner of triFactor are maps too, for the reason given at householder_vectors_view.
  constexpr bool kRowMajor = bool(TriangularFactorType::IsRowMajor);
  constexpr int kInnerStride = inner_stride_at_compile_time<TriangularFactorType>::value;
  constexpr int kOuterStride = outer_stride_at_compile_time<TriangularFactorType>::value;
  using RowStride = InnerStride<kRowMajor ? kInnerStride : kOuterStride>;
  using CornerStride = Stride<kOuterStride, kInnerStride>;
  using Corner = Matrix<Scalar, Dynamic, Dynamic, kRowMajor ? RowMajor : ColMajor>;
  const Index nbVecs = vectors.cols();
  eigen_assert(triFactor.rows() == nbVecs && triFactor.cols() == nbVecs && vectors.rows() >= nbVecs);
  const RowStride rowStride(kRowMajor ? triFactor.innerStride() : triFactor.outerStride());
  const CornerStride cornerStride(triFactor.outerStride(), triFactor.innerStride());

  for (Index i = nbVecs - 1; i >= 0; --i) {
    Index rs = vectors.rows() - i - 1;
    Index rt = nbVecs - i - 1;

    if (rt > 0) {
      Map<RowVector> workRow(workspace, rt);
      workRow.noalias() = -hCoeffs(i) * VectorsView::columnTail(vectors, i, rs).adjoint() *
                          VectorsView::bottomRightCorner(vectors, rs, rt).template triangularView<UnitLower>();

      Map<RowVector, 0, RowStride> factorRow(&triFactor.coeffRef(i, i + 1), rt, rowStride);
      Map<const Corner, 0, CornerStride> factorCorner(&triFactor.coeffRef(i + 1, i + 1), rt, rt, cornerStride);
      factorRow.noalias() = workRow * factorCorner.template triangularView<Upper>();
    }
    triFactor(i, i) = hCoeffs(i);
  }
}

/** \internal */
template <typename TriangularFactorType, typename VectorsType, typename CoeffsType>
void make_block_householder_triangular_factor(TriangularFactorType& triFactor, const VectorsType& vectors,
                                              const CoeffsType& hCoeffs) {
  Matrix<typename TriangularFactorType::Scalar, 1, TriangularFactorType::ColsAtCompileTime, RowMajor, 1,
         TriangularFactorType::MaxColsAtCompileTime>
      workspace(vectors.cols());
  make_block_householder_triangular_factor(triFactor, vectors, hCoeffs, workspace.data());
}

/** \internal
 * if forward then perform   mat = H0 * H1 * H2 * mat
 * otherwise perform         mat = H2 * H1 * H0 * mat
 *
 * Implementation note: V (the householder vectors) is unit lower trapezoidal of shape
 * nbRows x nbVecs. Wrapping the *whole* V as TriangularView<UnitLower> would send both
 * V^* * mat and V * tmp through Eigen's triangular_matrix_matrix_product kernel, which
 * is single-threaded (it bypasses parallelize_gemm). We split V into its UnitLower top
 * nbVecs x nbVecs block and the general (nbRows - nbVecs) x nbVecs bottom block; the
 * bottom block — which is the bulk of the work for tall panels — then flows through
 * general_matrix_matrix_product, which parallelizes under OpenMP / EIGEN_GEMM_THREADPOOL.
 */
EIGEN_DIAGNOSTICS(push)
EIGEN_DIAGNOSTICS_OFF(disable : 4789, ignored "-Warray-bounds")

// Out of line, so that the stack buffer is released when each block is done.
template <typename MatrixType, typename VectorsType, typename CoeffsType>
EIGEN_DONT_INLINE void apply_block_householder_on_the_left(MatrixType& mat, const VectorsType& vectors,
                                                           const CoeffsType& hCoeffs, bool forward) {
  using Scalar = typename MatrixType::Scalar;
  using TFactorType = Matrix<Scalar, VectorsType::ColsAtCompileTime, VectorsType::ColsAtCompileTime, RowMajor>;
  using ProductType =
      Matrix<Scalar, VectorsType::ColsAtCompileTime, MatrixType::ColsAtCompileTime,
             (VectorsType::MaxColsAtCompileTime == 1 && MatrixType::MaxColsAtCompileTime != 1) ? RowMajor : ColMajor,
             VectorsType::MaxColsAtCompileTime, MatrixType::MaxColsAtCompileTime>;
  const Index nbVecs = vectors.cols();
  const Index nbBelow = vectors.rows() - nbVecs;

  // buffer = [T, row workspace | V^* mat | T V^* mat], each part starting on a multiple of kAlign scalars. It is on
  // the stack up to EIGEN_STACK_ALLOCATION_LIMIT.
  constexpr Index kAlign = 16;
  const Index factorSize = first_multiple<Index>(nbVecs * (nbVecs + 1), kAlign);
  const Index productSize = first_multiple<Index>(nbVecs * mat.cols(), kAlign);
  ei_declare_aligned_stack_constructed_variable(Scalar, buffer, factorSize + 2 * productSize, nullptr);
  Map<TFactorType> T(buffer, nbVecs, nbVecs);
  Scalar* const rowWorkspace = buffer + nbVecs * nbVecs;

  if (forward)
    make_block_householder_triangular_factor(T, vectors, hCoeffs, rowWorkspace);
  else
    make_block_householder_triangular_factor(T, vectors, hCoeffs.conjugate(), rowWorkspace);

  const auto V_top = vectors.topRows(nbVecs);

  // tmp = V^* * mat, computed as V_top^* * mat.topRows(nbVecs) + V_bot^* * mat.bottomRows(nbBelow).
  Map<ProductType> tmp(buffer + factorSize, nbVecs, mat.cols());
  tmp.noalias() = V_top.template triangularView<UnitLower>().adjoint() * mat.topRows(nbVecs);
  if (nbBelow > 0) {
    // The matrix product V_bot^* * mat_bot vectorizes across its nbVecs rows, so rows past the last whole packet take
    // narrower packets or scalar code, and so do columns past the last group of four. For a result with fewer than
    // kMaxSize rows and columns, one matrix-vector product per column vectorizes along the nbBelow rows instead, over
    // kChunkBytes of V_bot at a time so the chunk stays in cache across the columns. A wider result amortizes the
    // matrix product's packing and is faster with it. The column form needs both operands stored by column with unit
    // stride.
    constexpr bool kStoredByColumn =
        int(inner_stride_at_compile_time<MatrixType>::value) == 1 && !(int(MatrixType::Flags) & RowMajorBit) &&
        int(inner_stride_at_compile_time<VectorsType>::value) == 1 && !(int(VectorsType::Flags) & RowMajorBit);
    constexpr Index kPacketSize = packet_traits<Scalar>::size;
    constexpr Index kMaxSize = 48;
    constexpr Index kChunkBytes = 16384;
    const auto V_bot = vectors.bottomRows(nbBelow);
    const auto mat_bot = mat.bottomRows(nbBelow);
    if (kStoredByColumn && nbVecs < kMaxSize && mat.cols() < kMaxSize && nbVecs % kPacketSize != 0) {
      const Index chunk = numext::maxi<Index>(64, (kChunkBytes / (Index(sizeof(Scalar)) * (nbVecs + 1))) & ~Index(63));
      for (Index start = 0; start < nbBelow; start += chunk) {
        const Index size = numext::mini(chunk, nbBelow - start);
        for (Index j = 0; j < mat.cols(); ++j)
          tmp.col(j).noalias() += V_bot.middleRows(start, size).adjoint() * mat_bot.col(j).segment(start, size);
      }
    } else {
      tmp.noalias() += V_bot.adjoint() * mat_bot;
    }
  }

  Map<ProductType> scaled(buffer + factorSize + productSize, nbVecs, mat.cols());
  if (forward)
    scaled.noalias() = T.template triangularView<Upper>() * tmp;
  else
    scaled.noalias() = T.template triangularView<Upper>().adjoint() * tmp;

  // mat -= V * scaled, split along the same top/bottom partition.
  mat.topRows(nbVecs).noalias() -= V_top.template triangularView<UnitLower>() * scaled;
  if (nbBelow > 0) {
    mat.bottomRows(nbBelow).noalias() -= vectors.bottomRows(nbBelow) * scaled;
  }
}

/** \internal
 * if forward then perform   mat = mat * H0 * H1 * H2
 * otherwise perform         mat = mat * H2 * H1 * H0
 */
template <typename MatrixType, typename VectorsType, typename CoeffsType>
void apply_block_householder_on_the_right(MatrixType& mat, const VectorsType& vectors, const CoeffsType& hCoeffs,
                                          bool forward) {
  enum { TFactorSize = VectorsType::ColsAtCompileTime };
  const Index nbVecs = vectors.cols();
  const Index nbBelow = vectors.rows() - nbVecs;
  Matrix<typename MatrixType::Scalar, TFactorSize, TFactorSize, RowMajor> T(nbVecs, nbVecs);

  if (forward)
    make_block_householder_triangular_factor(T, vectors, hCoeffs);
  else
    make_block_householder_triangular_factor(T, vectors, hCoeffs.conjugate());

  const auto V_top = vectors.topRows(nbVecs);

  // tmp = mat * V, split along V's top/bottom partition (see the left-apply for context).
  Matrix<typename MatrixType::Scalar, MatrixType::RowsAtCompileTime, VectorsType::ColsAtCompileTime,
         (VectorsType::MaxColsAtCompileTime == 1 && MatrixType::MaxRowsAtCompileTime != 1) ? ColMajor : RowMajor,
         MatrixType::MaxRowsAtCompileTime, VectorsType::MaxColsAtCompileTime>
      tmp(mat.rows(), nbVecs);
  tmp.noalias() = mat.leftCols(nbVecs) * V_top.template triangularView<UnitLower>();
  if (nbBelow > 0) {
    tmp.noalias() += mat.rightCols(nbBelow) * vectors.bottomRows(nbBelow);
  }

  if (forward)
    tmp = (tmp * T.template triangularView<Upper>()).eval();
  else
    tmp = (tmp * T.template triangularView<Upper>().adjoint()).eval();

  // mat -= tmp * V^*, split along the same partition.
  mat.leftCols(nbVecs).noalias() -= tmp * V_top.template triangularView<UnitLower>().adjoint();
  if (nbBelow > 0) {
    mat.rightCols(nbBelow).noalias() -= tmp * vectors.bottomRows(nbBelow).adjoint();
  }
}

EIGEN_DIAGNOSTICS(pop)

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_BLOCK_HOUSEHOLDER_H
