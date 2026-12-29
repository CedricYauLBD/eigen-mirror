// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2017 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_INDEXED_VIEW_H
#define EIGEN_INDEXED_VIEW_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

template <typename XprType, typename RowIndices, typename ColIndices>
struct traits<IndexedView<XprType, RowIndices, ColIndices>> : traits<XprType> {
  enum {
    RowsAtCompileTime = int(IndexedViewHelper<RowIndices>::SizeAtCompileTime),
    ColsAtCompileTime = int(IndexedViewHelper<ColIndices>::SizeAtCompileTime),
    MaxRowsAtCompileTime = RowsAtCompileTime,
    MaxColsAtCompileTime = ColsAtCompileTime,

    XprTypeIsRowMajor = (int(traits<XprType>::Flags) & RowMajorBit) != 0,
    IsRowMajor = (MaxRowsAtCompileTime == 1 && MaxColsAtCompileTime != 1)   ? 1
                 : (MaxColsAtCompileTime == 1 && MaxRowsAtCompileTime != 1) ? 0
                                                                            : XprTypeIsRowMajor,

    RowIncr = int(IndexedViewHelper<RowIndices>::IncrAtCompileTime),
    ColIncr = int(IndexedViewHelper<ColIndices>::IncrAtCompileTime),
    InnerIncr = IsRowMajor ? ColIncr : RowIncr,
    OuterIncr = IsRowMajor ? RowIncr : ColIncr,

    HasSameStorageOrderAsXprType = (IsRowMajor == XprTypeIsRowMajor),
    XprInnerStride = HasSameStorageOrderAsXprType ? int(inner_stride_at_compile_time<XprType>::value)
                                                  : int(outer_stride_at_compile_time<XprType>::value),
    XprOuterstride = HasSameStorageOrderAsXprType ? int(outer_stride_at_compile_time<XprType>::value)
                                                  : int(inner_stride_at_compile_time<XprType>::value),

    InnerSize = XprTypeIsRowMajor ? ColsAtCompileTime : RowsAtCompileTime,
    IsBlockAlike = InnerIncr == 1 && OuterIncr == 1,
    IsInnerPannel =
        HasSameStorageOrderAsXprType &&
        std::is_same<AllRange<InnerSize>, std::conditional_t<XprTypeIsRowMajor, ColIndices, RowIndices>>::value,

    InnerStrideAtCompileTime =
        InnerIncr < 0 || InnerIncr == DynamicIndex || XprInnerStride == Dynamic || InnerIncr == Undefined
            ? Dynamic
            : XprInnerStride * InnerIncr,
    OuterStrideAtCompileTime =
        OuterIncr < 0 || OuterIncr == DynamicIndex || XprOuterstride == Dynamic || OuterIncr == Undefined
            ? Dynamic
            : XprOuterstride * OuterIncr,

    ReturnAsScalar = is_single_range<RowIndices>::value && is_single_range<ColIndices>::value,
    ReturnAsBlock = (!ReturnAsScalar) && IsBlockAlike,
    ReturnAsIndexedView = (!ReturnAsScalar) && (!ReturnAsBlock),

    // FIXME: we deal with compile-time strides if and only if we have DirectAccessBit flag,
    // but this is too strict regarding negative strides...
    DirectAccessMask = (int(InnerIncr) != Undefined && int(OuterIncr) != Undefined && InnerIncr >= 0 && OuterIncr >= 0)
                           ? DirectAccessBit
                           : 0,
    FlagsRowMajorBit = IsRowMajor ? RowMajorBit : 0,
    FlagsLvalueBit = is_lvalue<XprType>::value ? LvalueBit : 0,
    FlagsLinearAccessBit = (RowsAtCompileTime == 1 || ColsAtCompileTime == 1) ? LinearAccessBit : 0,
    // IsRowMajor above pins a single-column view to column-major and a single-row view to
    // row-major, so the nested expression's RowMajorBit must not be inherited on top of it.
    Flags = (traits<XprType>::Flags & ((HereditaryBits & ~RowMajorBit) | DirectAccessMask)) | FlagsLvalueBit |
            FlagsRowMajorBit | FlagsLinearAccessBit,
    // As in Block: the view can start at any coefficient, so data() does not have the alignment of the nested
    // expression's storage.
    Alignment = 0
  };

  using BlockType = Block<XprType, RowsAtCompileTime, ColsAtCompileTime, IsInnerPannel>;
};

template <typename XprType, typename RowIndices, typename ColIndices, typename StorageKind, bool DirectAccess>
class IndexedViewImpl;

}  // namespace internal

/** \class IndexedView
 * \ingroup Core_Module
 *
 * \brief Expression of a non-sequential sub-matrix defined by arbitrary sequences of row and column indices
 *
 * \tparam XprType the type of the expression in which we are taking the intersections of sub-rows and sub-columns
 * \tparam RowIndices the type of the object defining the sequence of row indices
 * \tparam ColIndices the type of the object defining the sequence of column indices
 *
 * This class represents an expression of a sub-matrix (or sub-vector) defined as the intersection
 * of sub-sets of rows and columns, that are themselves defined by generic sequences of row indices \f$
 * \{r_0,r_1,..r_{m-1}\} \f$ and column indices \f$ \{c_0,c_1,..c_{n-1} \}\f$. Let \f$ A \f$  be the nested matrix, then
 * the resulting matrix \f$ B \f$ has \c m rows and \c n columns, and its entries are given by: \f$ B(i,j) = A(r_i,c_j)
 * \f$.
 *
 * The \c RowIndices and \c ColIndices types must be compatible with the following API:
 * \code
 * <integral type> operator[](Index) const;
 * Index size() const;
 * \endcode
 *
 * Typical supported types thus include:
 *  - std::vector<int>
 *  - std::valarray<int>
 *  - std::array<int>
 *  - Eigen::ArrayXi
 *  - decltype(ArrayXi::LinSpaced(...))
 *  - Any view/expressions of the previous types
 *  - Eigen::ArithmeticSequence
 *  - Eigen::internal::AllRange     (helper for Eigen::placeholders::all)
 *  - Eigen::internal::SingleRange  (helper for single index)
 *  - etc.
 *
 * In typical usages of %Eigen, this class should never be used directly. It is the return type of
 * DenseBase::operator()(const RowIndices&, const ColIndices&).
 *
 * \sa class Block
 */
template <typename XprType, typename RowIndices, typename ColIndices>
class IndexedView
    : public internal::IndexedViewImpl<XprType, RowIndices, ColIndices, typename internal::traits<XprType>::StorageKind,
                                       (internal::traits<IndexedView<XprType, RowIndices, ColIndices>>::Flags &
                                        DirectAccessBit) != 0> {
 public:
  using Base = typename internal::IndexedViewImpl<
      XprType, RowIndices, ColIndices, typename internal::traits<XprType>::StorageKind,
      (internal::traits<IndexedView<XprType, RowIndices, ColIndices>>::Flags & DirectAccessBit) != 0>;
  EIGEN_GENERIC_PUBLIC_INTERFACE(IndexedView)
  EIGEN_INHERIT_ASSIGNMENT_OPERATORS(IndexedView)

  template <typename T0, typename T1>
  IndexedView(XprType& xpr, const T0& rowIndices, const T1& colIndices) : Base(xpr, rowIndices, colIndices) {}
};

namespace internal {

// Generic API dispatcher
template <typename XprType, typename RowIndices, typename ColIndices, typename StorageKind, bool DirectAccess>
class IndexedViewImpl : public internal::generic_xpr_base<IndexedView<XprType, RowIndices, ColIndices>>::type {
 public:
  using Base = typename internal::generic_xpr_base<IndexedView<XprType, RowIndices, ColIndices>>::type;
  using MatrixTypeNested = typename internal::ref_selector<XprType>::non_const_type;
  using NestedExpression = internal::remove_all_t<XprType>;
  using Scalar = typename XprType::Scalar;

  EIGEN_INHERIT_ASSIGNMENT_OPERATORS(IndexedViewImpl)

  template <typename T0, typename T1>
  IndexedViewImpl(XprType& xpr, const T0& rowIndices, const T1& colIndices)
      : m_xpr(xpr), m_rowIndices(rowIndices), m_colIndices(colIndices) {}

  /** \returns number of rows */
  Index rows() const { return IndexedViewHelper<RowIndices>::size(m_rowIndices); }

  /** \returns number of columns */
  Index cols() const { return IndexedViewHelper<ColIndices>::size(m_colIndices); }

  /** \returns the nested expression */
  const internal::remove_all_t<XprType>& nestedExpression() const { return m_xpr; }

  /** \returns the nested expression */
  std::remove_reference_t<XprType>& nestedExpression() { return m_xpr; }

  /** \returns a const reference to the object storing/generating the row indices */
  const RowIndices& rowIndices() const { return m_rowIndices; }

  /** \returns a const reference to the object storing/generating the column indices */
  const ColIndices& colIndices() const { return m_colIndices; }

  constexpr Scalar& coeffRef(Index rowId, Index colId) {
    return nestedExpression().coeffRef(m_rowIndices[internal::index_position(m_rowIndices, rowId)],
                                       m_colIndices[internal::index_position(m_colIndices, colId)]);
  }

  constexpr const Scalar& coeffRef(Index rowId, Index colId) const {
    return nestedExpression().coeffRef(m_rowIndices[internal::index_position(m_rowIndices, rowId)],
                                       m_colIndices[internal::index_position(m_colIndices, colId)]);
  }

  // The two-index overloads above hide the base's linear coeffRef(), so vector views need their own.
  constexpr Scalar& coeffRef(Index index) {
    EIGEN_STATIC_ASSERT(Base::IsVectorAtCompileTime, YOU_TRIED_CALLING_A_VECTOR_METHOD_ON_A_MATRIX)
    return coeffRef(Base::RowsAtCompileTime == 1 ? 0 : index, Base::RowsAtCompileTime == 1 ? index : 0);
  }

  constexpr const Scalar& coeffRef(Index index) const {
    EIGEN_STATIC_ASSERT(Base::IsVectorAtCompileTime, YOU_TRIED_CALLING_A_VECTOR_METHOD_ON_A_MATRIX)
    return coeffRef(Base::RowsAtCompileTime == 1 ? 0 : index, Base::RowsAtCompileTime == 1 ? index : 0);
  }

 protected:
  MatrixTypeNested m_xpr;
  RowIndices m_rowIndices;
  ColIndices m_colIndices;
};

template <typename XprType, typename RowIndices, typename ColIndices, typename StorageKind>
class IndexedViewImpl<XprType, RowIndices, ColIndices, StorageKind, true>
    : public IndexedViewImpl<XprType, RowIndices, ColIndices, StorageKind, false> {
 public:
  using Base = internal::IndexedViewImpl<XprType, RowIndices, ColIndices,
                                         typename internal::traits<XprType>::StorageKind, false>;
  using Derived = IndexedView<XprType, RowIndices, ColIndices>;

  EIGEN_INHERIT_ASSIGNMENT_OPERATORS(IndexedViewImpl)

  template <typename T0, typename T1>
  IndexedViewImpl(XprType& xpr, const T0& rowIndices, const T1& colIndices) : Base(xpr, rowIndices, colIndices) {
    // A stride is increment * nested stride, the offset between two consecutive indices. Only where the view has two
    // indices along that dimension is it a difference of offsets of the nested expression, and so an Index.
    EIGEN_IF_CONSTEXPR (index_narrower_than_ptrdiff) {
      check_strided_extent(0, 0, std::ptrdiff_t(rowIncrement()) * std::ptrdiff_t(this->nestedExpression().rowStride()),
                           std::ptrdiff_t(colIncrement()) * std::ptrdiff_t(this->nestedExpression().colStride()));
    }
  }

  Index rowIncrement() const {
    EIGEN_IF_CONSTEXPR (traits<Derived>::RowIncr != DynamicIndex && traits<Derived>::RowIncr != Undefined) {
      return traits<Derived>::RowIncr;
    }
    return IndexedViewHelper<RowIndices>::incr(this->rowIndices());
  }
  Index colIncrement() const {
    EIGEN_IF_CONSTEXPR (traits<Derived>::ColIncr != DynamicIndex && traits<Derived>::ColIncr != Undefined) {
      return traits<Derived>::ColIncr;
    }
    return IndexedViewHelper<ColIndices>::incr(this->colIndices());
  }

  Index innerIncrement() const { return traits<Derived>::IsRowMajor ? colIncrement() : rowIncrement(); }

  Index outerIncrement() const { return traits<Derived>::IsRowMajor ? rowIncrement() : colIncrement(); }

  using ScalarWithConstIfNotLvalue =
      std::conditional_t<is_lvalue<XprType>::value, std::decay_t<typename XprType::Scalar>,
                         const std::decay_t<typename XprType::Scalar>>;

  ScalarWithConstIfNotLvalue* data() {
    Index row_offset = this->rowIndices()[0] * this->nestedExpression().rowStride();
    Index col_offset = this->colIndices()[0] * this->nestedExpression().colStride();
    return this->nestedExpression().data() + row_offset + col_offset;
  }

  const std::decay_t<typename XprType::Scalar>* data() const {
    Index row_offset = this->rowIndices()[0] * this->nestedExpression().rowStride();
    Index col_offset = this->colIndices()[0] * this->nestedExpression().colStride();
    return this->nestedExpression().data() + row_offset + col_offset;
  }

  EIGEN_DEVICE_FUNC constexpr Index innerStride() const noexcept {
    EIGEN_IF_CONSTEXPR (traits<Derived>::InnerStrideAtCompileTime != Dynamic) {
      return traits<Derived>::InnerStrideAtCompileTime;
    }
    // A vector-shaped view need not share the nested storage order, so step along the view's own inner dimension.
    return traits<Derived>::IsRowMajor ? colIncrement() * this->nestedExpression().colStride()
                                       : rowIncrement() * this->nestedExpression().rowStride();
  }

  EIGEN_DEVICE_FUNC constexpr Index outerStride() const noexcept {
    EIGEN_IF_CONSTEXPR (traits<Derived>::OuterStrideAtCompileTime != Dynamic) {
      return traits<Derived>::OuterStrideAtCompileTime;
    }
    return traits<Derived>::IsRowMajor ? rowIncrement() * this->nestedExpression().rowStride()
                                       : colIncrement() * this->nestedExpression().colStride();
  }
};

template <typename ArgType, typename RowIndices, typename ColIndices>
struct unary_evaluator<IndexedView<ArgType, RowIndices, ColIndices>, IndexBased>
    : evaluator_base<IndexedView<ArgType, RowIndices, ColIndices>> {
  using XprType = IndexedView<ArgType, RowIndices, ColIndices>;

  enum {
    CoeffReadCost = evaluator<ArgType>::CoeffReadCost /* TODO + cost of row/col index */,

    FlagsLinearAccessBit =
        (traits<XprType>::RowsAtCompileTime == 1 || traits<XprType>::ColsAtCompileTime == 1) ? LinearAccessBit : 0,

    FlagsRowMajorBit = traits<XprType>::FlagsRowMajorBit,

    Flags = (evaluator<ArgType>::Flags & (HereditaryBits & ~RowMajorBit /*| LinearAccessBit | DirectAccessBit*/)) |
            FlagsLinearAccessBit | FlagsRowMajorBit,

    Alignment = 0
  };

  EIGEN_DEVICE_FUNC constexpr explicit unary_evaluator(const XprType& xpr)
      : m_argImpl(xpr.nestedExpression()), m_xpr(xpr) {
    EIGEN_INTERNAL_CHECK_COST_VALUE(CoeffReadCost);
  }

  using Scalar = typename XprType::Scalar;
  using CoeffReturnType = typename XprType::CoeffReturnType;

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE CoeffReturnType coeff(Index row, Index col) const {
    decltype(auto) r = internal::index_position(m_xpr.rowIndices(), row);
    decltype(auto) c = internal::index_position(m_xpr.colIndices(), col);
    eigen_assert(m_xpr.rowIndices()[r] >= 0 && m_xpr.rowIndices()[r] < m_xpr.nestedExpression().rows() &&
                 m_xpr.colIndices()[c] >= 0 && m_xpr.colIndices()[c] < m_xpr.nestedExpression().cols());
    return m_argImpl.coeff(m_xpr.rowIndices()[r], m_xpr.colIndices()[c]);
  }

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Scalar& coeffRef(Index row, Index col) {
    decltype(auto) r = internal::index_position(m_xpr.rowIndices(), row);
    decltype(auto) c = internal::index_position(m_xpr.colIndices(), col);
    eigen_assert(m_xpr.rowIndices()[r] >= 0 && m_xpr.rowIndices()[r] < m_xpr.nestedExpression().rows() &&
                 m_xpr.colIndices()[c] >= 0 && m_xpr.colIndices()[c] < m_xpr.nestedExpression().cols());
    return m_argImpl.coeffRef(m_xpr.rowIndices()[r], m_xpr.colIndices()[c]);
  }

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE Scalar& coeffRef(Index index) {
    EIGEN_STATIC_ASSERT_LVALUE(XprType)
    Index row = XprType::RowsAtCompileTime == 1 ? 0 : index;
    Index col = XprType::RowsAtCompileTime == 1 ? index : 0;
    return coeffRef(row, col);
  }

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE const Scalar& coeffRef(Index index) const {
    Index row = XprType::RowsAtCompileTime == 1 ? 0 : index;
    Index col = XprType::RowsAtCompileTime == 1 ? index : 0;
    decltype(auto) r = internal::index_position(m_xpr.rowIndices(), row);
    decltype(auto) c = internal::index_position(m_xpr.colIndices(), col);
    eigen_assert(m_xpr.rowIndices()[r] >= 0 && m_xpr.rowIndices()[r] < m_xpr.nestedExpression().rows() &&
                 m_xpr.colIndices()[c] >= 0 && m_xpr.colIndices()[c] < m_xpr.nestedExpression().cols());
    return m_argImpl.coeffRef(m_xpr.rowIndices()[r], m_xpr.colIndices()[c]);
  }

  EIGEN_DEVICE_FUNC constexpr EIGEN_STRONG_INLINE const CoeffReturnType coeff(Index index) const {
    Index row = XprType::RowsAtCompileTime == 1 ? 0 : index;
    Index col = XprType::RowsAtCompileTime == 1 ? index : 0;
    return coeff(row, col);
  }

 protected:
  evaluator<ArgType> m_argImpl;
  const XprType& m_xpr;
};

// Catch assignments to an IndexedView.
template <typename ArgType, typename RowIndices, typename ColIndices>
struct evaluator_assume_aliasing<IndexedView<ArgType, RowIndices, ColIndices>> : std::true_type {};

#ifndef EIGEN_NO_DEBUG
// Whether index(i), 0 <= i < n, are distinct. Strictly monotonic indices take one pass. The others are marked in a
// bitmap of their range, or compared pairwise if they are few, in O(n + min(n^2, range / 64)) operations. Never
// inlined: a stack buffer lives until the enclosing function returns.
template <typename IndexMap>
EIGEN_DONT_INLINE bool has_distinct_indices(Index n, const IndexMap& index) {
  if (n < 2) return true;
  Index previous = index(0), low = previous, high = previous;
  bool increasing = true, decreasing = true;
  for (Index i = 1; i < n; ++i) {
    const Index current = index(i);
    increasing = increasing && previous < current;
    decreasing = decreasing && previous > current;
    low = numext::mini(low, current);
    high = numext::maxi(high, current);
    previous = current;
  }
  if (increasing || decreasing) return true;
  if (high - low < n - 1) return false;

  constexpr Index kBits = 64;
  const Index words = (high - low) / kBits + 1;
  if (n <= numext::maxi(Index(16), words / n)) {
    for (Index i = 1; i < n; ++i)
      for (Index j = 0; j < i; ++j)
        if (index(i) == index(j)) return false;
    return true;
  }
  ei_declare_aligned_stack_constructed_variable(numext::uint64_t, seen, words, nullptr);
  std::fill_n(seen, words, numext::uint64_t(0));
  for (Index i = 0; i < n; ++i) {
    const Index offset = index(i) - low;
    const numext::uint64_t bit = numext::uint64_t(1) << (offset % kBits);
    if (seen[offset / kBits] & bit) return false;
    seen[offset / kBits] |= bit;
  }
  return true;
}

template <typename IndexMap>
bool has_indices_in_range(Index n, const IndexMap& index, Index dimension) {
  for (Index i = 0; i < n; ++i)
    if (index(i) < 0 || index(i) >= dimension) return false;
  return true;
}

// check(dst, rows, cols, row, col) follows the coefficients (row(i), col(j)) of dst, i < rows and j < cols, to the
// innermost indexed view. This base is for a dst whose coefficient (i, j) is that of its nested expression.
template <typename Dst>
struct nested_repeated_index_check {
  using NestedCheck = repeated_index_check<remove_all_t<typename Dst::NestedExpression>>;
  static constexpr bool HasIndexedView = NestedCheck::HasIndexedView;

  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE constexpr void run(const Dst& dst) {
    run(dst, bool_constant<repeated_index_check<Dst>::HasIndexedView>());
  }

  template <typename RowMap, typename ColMap>
  static void check(const Dst& dst, Index rows, Index cols, const RowMap& row, const ColMap& col) {
    NestedCheck::check(dst.nestedExpression(), rows, cols, row, col);
  }

 private:
  EIGEN_DEVICE_FUNC static EIGEN_ALWAYS_INLINE constexpr void run(const Dst&, std::false_type) {}
  static void run(const Dst& dst, std::true_type) {
    const auto identity = [](Index i) { return i; };
    repeated_index_check<Dst>::check(dst, dst.rows(), dst.cols(), identity, identity);
  }
};

template <typename XprType, typename RowIndices, typename ColIndices>
struct repeated_index_check<IndexedView<XprType, RowIndices, ColIndices>>
    : nested_repeated_index_check<IndexedView<XprType, RowIndices, ColIndices>> {
  using Dst = IndexedView<XprType, RowIndices, ColIndices>;
  using NestedCheck = typename nested_repeated_index_check<Dst>::NestedCheck;
  static constexpr bool HasIndexedView = true;

  template <typename RowMap, typename ColMap>
  static void check(const Dst& dst, Index rows, Index cols, const RowMap& row, const ColMap& col) {
    const RowIndices& row_indices = dst.rowIndices();
    const ColIndices& col_indices = dst.colIndices();
    const auto nested_row = [&](Index i) { return Index(row_indices[index_position(row_indices, row(i))]); };
    const auto nested_col = [&](Index j) { return Index(col_indices[index_position(col_indices, col(j))]); };
    // The evaluator reports an index out of range.
    if (rows == 0 || cols == 0 || !has_indices_in_range(rows, nested_row, dst.nestedExpression().rows()) ||
        !has_indices_in_range(cols, nested_col, dst.nestedExpression().cols()))
      return;
    check_nested(dst, rows, cols, nested_row, nested_col, bool_constant<NestedCheck::HasIndexedView>());
  }

 private:
  template <typename RowMap, typename ColMap>
  static void check_nested(const Dst& dst, Index rows, Index cols, const RowMap& row, const ColMap& col,
                           std::true_type) {
    NestedCheck::check(dst.nestedExpression(), rows, cols, row, col);
  }
  template <typename RowMap, typename ColMap>
  static void check_nested(const Dst&, Index rows, Index cols, const RowMap& row, const ColMap& col, std::false_type) {
    eigen_assert(has_distinct_indices(rows, row) && has_distinct_indices(cols, col) &&
                 "the indices of an indexed view that is written to must be distinct");
  }
};

template <typename Dst>
struct block_repeated_index_check : nested_repeated_index_check<Dst> {
  template <typename RowMap, typename ColMap>
  static void check(const Dst& dst, Index rows, Index cols, const RowMap& row, const ColMap& col) {
    nested_repeated_index_check<Dst>::check(
        dst, rows, cols, [&](Index i) { return dst.startRow() + row(i); },
        [&](Index j) { return dst.startCol() + col(j); });
  }
};

template <typename XprType, int BlockRows, int BlockCols, bool InnerPanel>
struct repeated_index_check<Block<XprType, BlockRows, BlockCols, InnerPanel>>
    : block_repeated_index_check<Block<XprType, BlockRows, BlockCols, InnerPanel>> {};

template <typename VectorType, int Size>
struct repeated_index_check<VectorBlock<VectorType, Size>> : block_repeated_index_check<VectorBlock<VectorType, Size>> {
};

template <typename XprType>
struct repeated_index_check<Transpose<XprType>> : nested_repeated_index_check<Transpose<XprType>> {
  template <typename RowMap, typename ColMap>
  static void check(const Transpose<XprType>& dst, Index rows, Index cols, const RowMap& row, const ColMap& col) {
    nested_repeated_index_check<Transpose<XprType>>::check(dst, cols, rows, col, row);
  }
};

template <typename XprType, int Direction>
struct repeated_index_check<Reverse<XprType, Direction>> : nested_repeated_index_check<Reverse<XprType, Direction>> {
  template <typename RowMap, typename ColMap>
  static void check(const Reverse<XprType, Direction>& dst, Index rows, Index cols, const RowMap& row,
                    const ColMap& col) {
    nested_repeated_index_check<Reverse<XprType, Direction>>::check(
        dst, rows, cols, [&](Index i) { return Direction == Horizontal ? row(i) : dst.rows() - 1 - row(i); },
        [&](Index j) { return Direction == Vertical ? col(j) : dst.cols() - 1 - col(j); });
  }
};

template <typename XprType, unsigned int Mode>
struct repeated_index_check<TriangularView<XprType, Mode>>
    : nested_repeated_index_check<TriangularView<XprType, Mode>> {};

template <typename XprType>
struct repeated_index_check<ArrayWrapper<XprType>> : nested_repeated_index_check<ArrayWrapper<XprType>> {};

template <typename XprType>
struct repeated_index_check<MatrixWrapper<XprType>> : nested_repeated_index_check<MatrixWrapper<XprType>> {};

template <typename ViewOp, typename XprType, typename StrideType>
struct repeated_index_check<CwiseUnaryView<ViewOp, XprType, StrideType>>
    : nested_repeated_index_check<CwiseUnaryView<ViewOp, XprType, StrideType>> {};
#endif  // EIGEN_NO_DEBUG

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_INDEXED_VIEW_H
