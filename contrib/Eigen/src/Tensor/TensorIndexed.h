// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2015-2019 Godeffroy Valet <godeffroy.valet@m4x.org>
// Copyright (C) 2022-2024 Jonas Breuling <breuling@inm.uni-stuttgart.de>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_CXX11_TENSOR_TENSOR_INDEXED_H
#define EIGEN_CXX11_TENSOR_TENSOR_INDEXED_H

#include "./InternalHeaderCheck.h"

#include "TensorDimensions.h"
#include "TensorIndexList.h"

#include <array>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>

namespace Eigen {

/** \file
 * \ingroup Tensor_Module
 *
 * The following example shows how and why to use the indexed notation :
 * \include TensorIndexed.cpp
 * Output:
 * \verbinclude TensorIndexed.out
 *
 * This feature requires C++17.
 *
 */

/** Base class of all TensorIndex. */
struct TensorIndexBase {};
/** In a tensor expression such as "A(i, j) * B(j, k)", i, j, k are each a
 *  TensorIndex with unique id_.
 */
template <int id_>
struct TensorIndex : TensorIndexBase {};

// We define some common indices which can be imported with "using namespace
// Eigen::tensor_indices;"
namespace tensor_indices {
EIGEN_UNUSED static const TensorIndex<'i'> i;
EIGEN_UNUSED static const TensorIndex<'j'> j;
EIGEN_UNUSED static const TensorIndex<'k'> k;
EIGEN_UNUSED static const TensorIndex<'l'> l;
EIGEN_UNUSED static const TensorIndex<'m'> m;
EIGEN_UNUSED static const TensorIndex<'n'> n;
EIGEN_UNUSED static const TensorIndex<'w'> w;
EIGEN_UNUSED static const TensorIndex<'x'> x;
EIGEN_UNUSED static const TensorIndex<'y'> y;
EIGEN_UNUSED static const TensorIndex<'z'> z;
}  // namespace tensor_indices

namespace internal {
using DimensionIndex = unsigned;

/** BoundTensorIndex<id,dim> links TensorIndex<id> to the dim-th dimension of
 * a Tensor
 */
template <int id, DimensionIndex dim>
struct BoundTensorIndex {};

template <typename... Ts>
constexpr int indexed_sum(Ts... values) {
  const int terms[] = {0, int(values)...};
  int sum = 0;
  for (int term : terms) sum += term;
  return sum;
}

// True when any of the arguments is a TensorIndex.
template <typename... Types>
struct has_tensor_index : bool_constant<(indexed_sum(int(std::is_base_of<TensorIndexBase, Types>::value)...) > 0)> {};

// A tool to keep a list of indices sorted at compile time
template <typename... Indices>
struct sorted_indices_t {
  template <typename Index>
  constexpr auto insert(Index index) {
    return sorted_indices_insert(sorted_indices_t<>{}, *this, index);
  }
};
}  // namespace internal

#if (EIGEN_MAX_CPP_VER >= 17 && EIGEN_COMP_CXXVER >= 17) || defined(EIGEN_PARSED_BY_DOXYGEN)
namespace internal {

// Linear insert a new BoundTensorIndex.
template <int... SmallerIndexIds, int IndexId, int... IndexIds, DimensionIndex... PrevBoundDims,
          DimensionIndex BoundDim, DimensionIndex... BoundDims, int NewIndexId, DimensionIndex NewBoundDim,
          typename EnableIf = typename std::enable_if_t<(NewIndexId <= IndexId), bool>>
constexpr auto sorted_indices_insert(
    sorted_indices_t<BoundTensorIndex<SmallerIndexIds, PrevBoundDims>...>,
    sorted_indices_t<BoundTensorIndex<IndexId, BoundDim>, BoundTensorIndex<IndexIds, BoundDims>...>,
    BoundTensorIndex<NewIndexId, NewBoundDim>) {
  EIGEN_STATIC_ASSERT(NewIndexId != IndexId, "sorted_indices_t cannot have duplicates");
  return sorted_indices_t<BoundTensorIndex<SmallerIndexIds, PrevBoundDims>...,
                          BoundTensorIndex<NewIndexId, NewBoundDim>, BoundTensorIndex<IndexId, BoundDim>,
                          BoundTensorIndex<IndexIds, BoundDims>...>{};
}
template <int... SmallerIndexIds, int IndexId, int... IndexIds, DimensionIndex... PrevBoundDims,
          DimensionIndex BoundDim, DimensionIndex... BoundDims, int NewIndexId, DimensionIndex NewBoundDim,
          typename std::enable_if_t<(NewIndexId > IndexId), bool> = true>
constexpr auto sorted_indices_insert(
    sorted_indices_t<BoundTensorIndex<SmallerIndexIds, PrevBoundDims>...>,
    sorted_indices_t<BoundTensorIndex<IndexId, BoundDim>, BoundTensorIndex<IndexIds, BoundDims>...>,
    BoundTensorIndex<NewIndexId, NewBoundDim>) {
  return sorted_indices_insert(
      sorted_indices_t<BoundTensorIndex<SmallerIndexIds, PrevBoundDims>..., BoundTensorIndex<IndexId, BoundDim>>{},
      sorted_indices_t<BoundTensorIndex<IndexIds, BoundDims>...>{}, BoundTensorIndex<NewIndexId, NewBoundDim>{});
}
template <int... SmallerIndexIds, DimensionIndex... PrevBoundDims, int NewIndexId, DimensionIndex NewBoundDim>
constexpr auto sorted_indices_insert(sorted_indices_t<BoundTensorIndex<SmallerIndexIds, PrevBoundDims>...>,
                                     sorted_indices_t<>, BoundTensorIndex<NewIndexId, NewBoundDim>) {
  return sorted_indices_t<BoundTensorIndex<SmallerIndexIds, PrevBoundDims>...,
                          BoundTensorIndex<NewIndexId, NewBoundDim>>{};
}

// Merge two sorted_indices_t.
template <int... IndexIds2, DimensionIndex... BoundDims2>
constexpr auto sorted_indices_merge(sorted_indices_t<>,
                                    sorted_indices_t<BoundTensorIndex<IndexIds2, BoundDims2>...> b) {
  return b;
}
template <int IndexId, DimensionIndex BoundDim, int... IndexIds1, DimensionIndex... BoundDims1, int... IndexIds2,
          DimensionIndex... BoundDims2>
constexpr auto sorted_indices_merge(
    sorted_indices_t<BoundTensorIndex<IndexId, BoundDim>, BoundTensorIndex<IndexIds1, BoundDims1>...>,
    sorted_indices_t<BoundTensorIndex<IndexIds2, BoundDims2>...> b) {
  return sorted_indices_merge(sorted_indices_t<BoundTensorIndex<IndexIds1, BoundDims1>...>{},
                              b.insert(BoundTensorIndex<IndexId, BoundDim>{}));
}

// Transforms any T const& to T& and leaves anything else unchanged.
template <typename T>
using const_ref_to_ref_t =
    std::conditional_t<std::is_lvalue_reference<T>::value && std::is_const<std::remove_reference_t<T>>::value,
                       std::remove_const_t<std::remove_reference_t<T>>&, T>;
}  // namespace internal

template <typename A, typename B>
class IndexedProduct;

/** \brief This class stores any indexed tensor expression such as
 * my_tensor_expression(i,k,j) or A(i,j)*B(j,k)+C(i,k).
 *
 * If TensorExpr is an actual tensor, a reference to it is stored to allow
 * assignment. If TensorExpr is an expression, a copy of it is stored because
 * the expression might be a temporary object. In any case, BoundIndices keep
 * track of which TensorIndex is linked to which dimension of the TensorExpr.
 * BoundIndices are always kept sorted by the ids of their TensorIndex. For
 * example, the expression A(i,k,j) will have {i:0,j:2,k:1} as BoundIndices
 * The fact that they are sorted makes it easy to ensure that operands of
 * = or + operations share the same set of indices. It also makes it easy
 * to shuffle the dimensions of those operands before calling the underlying
 * operations.
 */
template <typename TensorExpr, typename... BoundIndices>
class IndexedTensor {
 public:
  // A const TensorExpr is held by const reference.
  using ExpressionType =
      std::conditional_t<std::is_const<TensorExpr>::value, typename TensorExpr::Nested,
                         internal::const_ref_to_ref_t<std::remove_const_t<typename TensorExpr::Nested>>>;

  const ExpressionType& expression() const { return m_tensor_expr; }
  ExpressionType& expression() { return m_tensor_expr; }

  explicit IndexedTensor(TensorExpr&& t) : m_tensor_expr(std::move(t)) {}
  explicit IndexedTensor(TensorExpr& t) : m_tensor_expr(t) {}
  IndexedTensor(const IndexedTensor&) = default;

  void operator=(const typename TensorExpr::Scalar& other) { this->expression().setConstant(other); }
  void operator=(const IndexedTensor& other);
  template <typename OtherTensorExpr, typename... OtherBoundIndices>
  void operator=(IndexedTensor<OtherTensorExpr, OtherBoundIndices...> const& other);
  template <typename OtherTensorExpr, typename... OtherBoundIndices>
  void operator=(IndexedTensor<OtherTensorExpr, OtherBoundIndices...> const&& other);
  template <typename OtherTensorExpr, typename... OtherBoundIndices>
  void operator+=(IndexedTensor<OtherTensorExpr, OtherBoundIndices...> const& other);
  template <typename OtherTensorExpr, typename... OtherBoundIndices>
  void operator-=(IndexedTensor<OtherTensorExpr, OtherBoundIndices...> const& other);
  template <typename A, typename B>
  void operator=(IndexedProduct<A, B> const& other) {
    other.evaluate_into(*this);
  }

 private:
  ExpressionType m_tensor_expr;
};

/** An IndexedTensor with no indices is a tensor of order zero, which is a
 * scalar. So, it can be assigned to a scalar instead of a tensor.
 */
template <typename TensorExpr>
class IndexedTensor<TensorExpr> {
 public:
  using ExpressionType = internal::const_ref_to_ref_t<typename TensorExpr::Nested>;

  explicit IndexedTensor(TensorExpr&& t) : m_tensor_expr(std::forward<TensorExpr>(t)) {}

  using Scalar = typename TensorExpr::Scalar;
  static const int DataLayout = internal::traits<TensorExpr>::Layout;

  operator Scalar() const {
    TensorFixedSize<Scalar, Sizes<>, DataLayout> result = m_tensor_expr;
    return *result.data();
  }

 private:
  ExpressionType m_tensor_expr;
};

namespace internal {

// chipping - done with the operator()

/** \brief A helper function to TensorBase::operator()->TensorIndexed.
 *
 * This is the exit point of make_indexed_tensor(), which is called by
 * TensorBase::operator(). All dimensions are either chipped or linked to
 * a TensorIndex, so we can constructs the IndexedTensor.
 */
template <typename TensorExpr, int... IndexIds, DimensionIndex... BoundDims>
auto make_indexed_tensor(TensorExpr&& tensor_expr,
                         internal::sorted_indices_t<BoundTensorIndex<IndexIds, BoundDims>...>) {
  return IndexedTensor<typename std::remove_reference<TensorExpr>::type, BoundTensorIndex<IndexIds, BoundDims>...>(
      std::forward<TensorExpr>(tensor_expr));
}
/** Some dimensions remain to be chipped or linked to a TensorIndex. If the
 * current_index is a number, we chip the tensor_expr immediately, and
 * continue to iterate over the remaining dimensions.
 */
template <typename TensorExpr, typename... PrevIndices, typename... Indices>
inline auto make_indexed_tensor(TensorExpr&& tensor_expr, internal::sorted_indices_t<PrevIndices...> prev_indices,
                                typename std::remove_reference_t<TensorExpr>::Index current_index, Indices... indices) {
  return make_indexed_tensor(tensor_expr.template chip<sizeof...(PrevIndices)>(current_index), prev_indices,
                             indices...);
}
/** Some dimensions remain to be chipped or linked to a TensorIndex. If the
 * current_index is a TensorIndex, we link it to the current dimension and
 * continue to iterate over the remaining dimensions.
 */
template <typename TensorExpr, typename... PrevIndices, typename... Indices, int id>
inline auto make_indexed_tensor(TensorExpr&& tensor_expr, internal::sorted_indices_t<PrevIndices...> prev_indices,
                                TensorIndex<id>, Indices... indices) {
  return make_indexed_tensor(std::forward<TensorExpr>(tensor_expr),
                             prev_indices.insert(BoundTensorIndex<id, sizeof...(PrevIndices)>{}), indices...);
}

// transposing, assignment - done with the operator=

/** \brief A helper function to IndexedTensor::operator=.
 *
 * BoundTensorIndex's are used to shuffle operands in a specific order
 * (sorted by the ids of the TensorIndex's), then a simple tensor
 * assignment is made.
 */
template <typename TensorExpr, int... IndexIds, DimensionIndex... BoundDims, typename OtherTensorExpr,
          /*same IndexIds*/ DimensionIndex... OtherBoundDims>
void indexed_tensor_assign(IndexedTensor<TensorExpr, BoundTensorIndex<IndexIds, BoundDims>...>* this_,
                           IndexedTensor<OtherTensorExpr, BoundTensorIndex<IndexIds, OtherBoundDims>...> const& other) {
  this_->expression().shuffle(Eigen::IndexList<Eigen::type2index<BoundDims>...>{}) =
      other.expression().shuffle(Eigen::IndexList<Eigen::type2index<OtherBoundDims>...>{});
}

// [begin, end) of the memory of t; begin is null if it is not known.
using indexed_range = std::pair<const void*, const void*>;
template <typename T>
indexed_range indexed_memory(const T& t) {
  const DefaultDevice device;
  const TensorEvaluator<const T, DefaultDevice> e(t, device);
  const void* begin = e.data();
  return {begin, begin ? static_cast<const void*>(e.data() + e.dimensions().TotalSize()) : begin};
}
// A chip that is not contiguous: the memory it is a chip of.
template <DenseIndex DimId, typename Arg>
indexed_range indexed_memory(const TensorChippingOp<DimId, Arg>& t) {
  const indexed_range own = indexed_memory<TensorChippingOp<DimId, Arg>>(t);
  return own.first ? own : indexed_memory(t.expression());
}

// Whether T owns its memory, so that two objects of such types overlap only if they are the same object.
template <typename T>
struct indexed_owns_memory : std::false_type {};
template <typename Scalar, int NumIndices, int Options, typename IndexType>
struct indexed_owns_memory<Tensor<Scalar, NumIndices, Options, IndexType>> : std::true_type {};
template <typename Scalar, typename Dimensions, int Options, typename IndexType>
struct indexed_owns_memory<TensorFixedSize<Scalar, Dimensions, Options, IndexType>> : std::true_type {};

// Whether evaluating an expression may read memory in dest that is already written; true for an expression that is
// not one of those below. in_order: it is read in the order dest is written, so that dest itself is not such memory.
template <typename Dest>
struct indexed_may_alias {
  indexed_range dest;
  template <typename T>
  bool operator()(const T& t, bool in_order) const {
    const indexed_range m = indexed_memory(t);
    if (indexed_owns_memory<T>::value && indexed_owns_memory<Dest>::value) return !in_order && m.first == dest.first;
    const std::less<const void*> before;
    if (in_order && TensorEvaluator<const T, DefaultDevice>::RawAccess && m == dest) return false;
    return !m.first || !dest.first || (before(m.first, dest.second) && before(dest.first, m.second));
  }
  // A contraction is evaluated into its own buffer before the destination is written.
  template <typename Dims, typename Lhs, typename Rhs, typename Kernel>
  bool operator()(const TensorContractionOp<Dims, Lhs, Rhs, Kernel>&, bool) const {
    return false;
  }
  template <typename Op, typename Arg>
  bool operator()(const TensorCwiseUnaryOp<Op, Arg>& t, bool in_order) const {
    return (*this)(t.nestedExpression(), in_order);
  }
  template <typename Op, typename Lhs, typename Rhs>
  bool operator()(const TensorCwiseBinaryOp<Op, Lhs, Rhs>& t, bool in_order) const {
    return (*this)(t.lhsExpression(), in_order) || (*this)(t.rhsExpression(), in_order);
  }
  template <typename Shuffle, typename Arg>
  bool operator()(const TensorShufflingOp<Shuffle, Arg>& t, bool in_order) const {
    return (*this)(t.expression(), in_order && indices_statically_known_to_increase<Shuffle>());
  }
};

// f(other), or f of a copy of other if evaluating other may read the memory of dest.
template <typename DestExpr, typename... DestIndices, typename Expr, typename... Indices, typename F>
void indexed_without_alias(const IndexedTensor<DestExpr, DestIndices...>& dest,
                           const IndexedTensor<Expr, Indices...>& other, const F& f) {
  constexpr bool in_order = std::is_same<std::tuple<DestIndices...>, std::tuple<Indices...>>::value;
  if (indexed_may_alias<remove_all_t<DestExpr>>{indexed_memory(dest.expression())}(other.expression(), in_order)) {
    using Plain = Tensor<std::remove_const_t<typename remove_all_t<Expr>::Scalar>, sizeof...(Indices),
                         traits<remove_all_t<Expr>>::Layout, typename remove_all_t<Expr>::Index>;
    const Plain copy = other.expression();
    f(IndexedTensor<const Plain, Indices...>(copy));
  } else {
    f(other);
  }
}

template <typename Dest, typename Other>
void indexed_assign(Dest* this_, const Other& other) {
  indexed_without_alias(*this_, other, [this_](const auto& o) { indexed_tensor_assign(this_, o); });
}
// Both sides bound in the same order: the shuffles cancel, and the contraction is written straight into the
// destination unless a factor may overlap it.
template <typename TensorExpr, int... IndexIds, DimensionIndex... BoundDims, typename Dims, typename Lhs, typename Rhs,
          typename Kernel>
void indexed_assign(IndexedTensor<TensorExpr, BoundTensorIndex<IndexIds, BoundDims>...>* this_,
                    IndexedTensor<const TensorContractionOp<Dims, Lhs, Rhs, Kernel>,
                                  BoundTensorIndex<IndexIds, BoundDims>...> const& other) {
  const indexed_may_alias<remove_all_t<TensorExpr>> alias{indexed_memory(this_->expression())};
  if (!alias(other.expression().lhsExpression(), false) && !alias(other.expression().rhsExpression(), false)) {
    // Not operator=: that of a Tensor resizes it.
    this_->expression().device(DefaultDevice()) = other.expression();
  } else {
    indexed_tensor_assign(this_, other);
  }
}

}  // namespace internal

template <typename TensorExpr, typename... BoundIndices>
void IndexedTensor<TensorExpr, BoundIndices...>::operator=(const IndexedTensor& other) {
  internal::indexed_assign(this, other);
}
template <typename TensorExpr, typename... BoundIndices>
template <typename OtherTensorExpr, typename... OtherBoundIndices>
void IndexedTensor<TensorExpr, BoundIndices...>::operator=(
    IndexedTensor<OtherTensorExpr, OtherBoundIndices...> const&& other) {
  internal::indexed_assign(this, other);
}
template <typename TensorExpr, typename... BoundIndices>
template <typename OtherTensorExpr, typename... OtherBoundIndices>
void IndexedTensor<TensorExpr, BoundIndices...>::operator=(
    IndexedTensor<OtherTensorExpr, OtherBoundIndices...> const& other) {
  internal::indexed_assign(this, other);
}

namespace internal {
// contraction, tensor product - done with the operator*

/** Whether id is one of the ids of the list. */
template <int... IndexIds, DimensionIndex... BoundDims>
constexpr bool indexed_has(sorted_indices_t<BoundTensorIndex<IndexIds, BoundDims>...>, int id) {
  return indexed_sum(int(IndexIds == id)...) > 0;
}
/** The dimension bound to id, which must be one of the ids of the list. */
template <int... IndexIds, DimensionIndex... BoundDims>
constexpr DimensionIndex indexed_dim(sorted_indices_t<BoundTensorIndex<IndexIds, BoundDims>...>, int id) {
  return DimensionIndex(indexed_sum((IndexIds == id ? BoundDims : 0u)...));
}

/** \brief Calculates new dimension indices after a contraction.
 *
 * During a contraction, the dimensions of the ids that both operands have disappear. For example A(i,j,k)*B(j)
 * contracts j: A's BoundIndices {i:0,j:1,k:2} become {i:0,k:1}. Dimension dim of the list moves down by the number
 * of its dimensions below dim whose id Other also has.
 */
template <int... IndexIds, DimensionIndex... BoundDims, typename Other>
constexpr DimensionIndex update_dim_index(sorted_indices_t<BoundTensorIndex<IndexIds, BoundDims>...>, Other,
                                          DimensionIndex dim) {
  return dim - DimensionIndex(indexed_sum(int(indexed_has(Other{}, IndexIds) && BoundDims < dim)...));
}

/** std::tuple<T> if Keep, else std::tuple<>: std::tuple_cat of these over a pack keeps the T for which Keep holds. */
template <bool Keep, typename T>
using indexed_keep_if = std::conditional_t<Keep, std::tuple<T>, std::tuple<>>;
// Declared for decltype only: the list types that make_indexed_tensor() and contract() take.
template <typename... Indices>
sorted_indices_t<Indices...> indexed_as_list(std::tuple<Indices...>);
template <typename... Pairs>
IndexPairList<Pairs...> indexed_as_pairs(std::tuple<Pairs...>);
// No shared id: contract() computes the tensor product.
std::array<IndexPair<int>, 0> indexed_as_pairs(std::tuple<>);

/** \brief A helper function to IndexedTensor::operator*.
 *
 * It returns the list of pairs of dimensions to be contracted, one per id that both lists have, and the BoundIndices
 * of the resulting expression: contract() keeps the other dimensions of the first operand, in order, then those of
 * the second.
 */
template <int... IndexIds1, DimensionIndex... BoundDims1, int... IndexIds2, DimensionIndex... BoundDims2>
auto make_contraction_indices(sorted_indices_t<BoundTensorIndex<IndexIds1, BoundDims1>...>,
                              sorted_indices_t<BoundTensorIndex<IndexIds2, BoundDims2>...>) {
  using List1 = sorted_indices_t<BoundTensorIndex<IndexIds1, BoundDims1>...>;
  using List2 = sorted_indices_t<BoundTensorIndex<IndexIds2, BoundDims2>...>;
  constexpr DimensionIndex num_uncontracted1 = DimensionIndex(indexed_sum(int(!indexed_has(List2{}, IndexIds1))...));
  using Contracted = decltype(indexed_as_pairs(
      std::tuple_cat(indexed_keep_if<indexed_has(List2{}, IndexIds1),
                                     type2indexpair<BoundDims1, indexed_dim(List2{}, IndexIds1)>>{}...)));
  using Uncontracted1 = decltype(indexed_as_list(std::tuple_cat(
      indexed_keep_if<!indexed_has(List2{}, IndexIds1),
                      BoundTensorIndex<IndexIds1, update_dim_index(List1{}, List2{}, BoundDims1)>>{}...)));
  using Uncontracted2 = decltype(indexed_as_list(std::tuple_cat(
      indexed_keep_if<
          !indexed_has(List1{}, IndexIds2),
          BoundTensorIndex<IndexIds2, num_uncontracted1 + update_dim_index(List2{}, List1{}, BoundDims2)>>{}...)));
  return std::make_pair(Contracted{}, sorted_indices_merge(Uncontracted1{}, Uncontracted2{}));
}

// contract() takes a real and a complex operand in one order only: the real one first if ColMajor, last if RowMajor.
template <typename Expr1, typename Expr2>
struct indexed_swap_operands {
  static constexpr bool complex1 = NumTraits<std::remove_const_t<typename Expr1::Scalar>>::IsComplex;
  static constexpr bool complex2 = NumTraits<std::remove_const_t<typename Expr2::Scalar>>::IsComplex;
  static constexpr bool value = complex1 != complex2 && complex1 == (int(traits<Expr1>::Layout) == int(ColMajor));
};

/** \brief This is the operator* between two indexed tensors.
 *
 * It can be any combination of tensor contractions and tensor products.
 */
template <typename Expr1, typename Expr2, int... IndexIds1, DimensionIndex... BoundDims1, int... IndexIds2,
          DimensionIndex... BoundDims2, std::enable_if_t<!indexed_swap_operands<Expr1, Expr2>::value, int> = 0>
auto indexed_contract(IndexedTensor<Expr1, BoundTensorIndex<IndexIds1, BoundDims1>...> const& a,
                      IndexedTensor<Expr2, BoundTensorIndex<IndexIds2, BoundDims2>...> const& b) {
  // make_contraction_indices() computes which dimension goes where,
  // so that we can call TensorBase::contract()
  auto contraction_indices =
      internal::make_contraction_indices(internal::sorted_indices_t<BoundTensorIndex<IndexIds1, BoundDims1>...>{},
                                         internal::sorted_indices_t<BoundTensorIndex<IndexIds2, BoundDims2>...>{});
  auto contracted_indices = contraction_indices.first;
  auto remaining_indices = contraction_indices.second;
  return internal::make_indexed_tensor(a.expression().contract(b.expression(), contracted_indices), remaining_indices);
}
template <typename Expr1, typename Expr2, typename... Indices1, typename... Indices2,
          std::enable_if_t<indexed_swap_operands<Expr1, Expr2>::value, int> = 0>
auto indexed_contract(IndexedTensor<Expr1, Indices1...> const& a, IndexedTensor<Expr2, Indices2...> const& b) {
  return indexed_contract(b, a);
}

// f(std::integral_constant<size_t, I>{}) for each I of the sequence, in order.
template <size_t... Is, typename F>
void indexed_for_each(std::index_sequence<Is...>, F&& f) {
  const int unused[] = {0, (f(std::integral_constant<size_t, Is>{}), 0)...};
  EIGEN_UNUSED_VARIABLE(unused);
}

// then(args...) if the condition holds, else otherwise(args...): only the generic lambda called is instantiated.
template <bool B, typename Then, typename Else, typename... Args>
void indexed_if(bool_constant<B>, const Then& then, const Else& otherwise, const Args&... args) {
  std::get<B ? 0 : 1>(std::tie(then, otherwise))(args...);
}

template <typename T>
struct indexed_list;
template <typename Expr, int... IndexIds, DimensionIndex... BoundDims>
struct indexed_list<IndexedTensor<Expr, BoundTensorIndex<IndexIds, BoundDims>...>> {
  using Indices = sorted_indices_t<BoundTensorIndex<IndexIds, BoundDims>...>;
  using Scalar = std::remove_const_t<typename remove_all_t<Expr>::Scalar>;
  using Index = typename remove_all_t<Expr>::Index;
  static constexpr int DataLayout = traits<remove_all_t<Expr>>::Layout;
  static constexpr std::array<int, sizeof...(IndexIds)> ids() { return {{IndexIds...}}; }
  static constexpr std::array<DimensionIndex, sizeof...(IndexIds)> dims() { return {{BoundDims...}}; }
};

// The scalar of a product whose indices are all summed; otherwise a type nothing converts to.
template <typename T>
struct indexed_scalar {
  using type = indexed_scalar;
};
template <typename Expr>
struct indexed_scalar<IndexedTensor<Expr>> {
  using type = typename Expr::Scalar;
};

// The scalar of a contraction of tensors of these scalars.
template <typename Scalars>
struct indexed_product_scalar;
template <typename Scalar>
struct indexed_product_scalar<std::tuple<Scalar>> {
  using type = Scalar;
};
template <typename Scalar1, typename Scalar2, typename... Scalars>
struct indexed_product_scalar<std::tuple<Scalar1, Scalar2, Scalars...>>
    : indexed_product_scalar<std::tuple<typename gebp_traits<Scalar1, Scalar2>::ResScalar, Scalars...>> {};

template <typename... Indices>
constexpr int indexed_size(sorted_indices_t<Indices...>) {
  return sizeof...(Indices);
}
inline sorted_indices_t<> indexed_merge() { return {}; }
template <typename List, typename... Lists>
auto indexed_merge(List list, Lists... lists) {
  return sorted_indices_merge(list, indexed_merge(lists...));
}
// T indexed by the ids of the list, in id order.
template <typename T, int... IndexIds, DimensionIndex... BoundDims, size_t... Is>
IndexedTensor<T, BoundTensorIndex<IndexIds, DimensionIndex(Is)>...> indexed_in_order(
    sorted_indices_t<BoundTensorIndex<IndexIds, BoundDims>...>, std::index_sequence<Is...>);
// [L,R) of a product contracted into Owned, with View its dimensions in id order.
template <typename Scalar, int Layout, typename IndexType, typename Indices>
struct TensorIndexInterval {
  using Owned = Tensor<Scalar, indexed_size(Indices{}), Layout, IndexType>;
  using View = decltype(indexed_in_order<Owned>(Indices{}, std::make_index_sequence<indexed_size(Indices{})>{}));
};
// out = r, the dimensions of out in id order.
template <typename Out, typename Expr, int... IndexIds, DimensionIndex... BoundDims>
void indexed_own(Out& out, const IndexedTensor<Expr, BoundTensorIndex<IndexIds, BoundDims>...>& r) {
  using InOrder = std::is_same<std::integer_sequence<DimensionIndex, BoundDims...>,
                               std::make_integer_sequence<DimensionIndex, sizeof...(BoundDims)>>;
  indexed_if(
      bool_constant<InOrder::value>{}, [&out](const auto& e) { out = e; },
      [&out](const auto& e) { out = e.shuffle(IndexList<type2index<BoundDims>...>{}); }, r.expression());
}

/** \brief The cheapest bracketing of N operands: [l,r) splits into [l,s) and [s,r) at s = split[l][r].
 *
 * The matrix-chain dynamic program (Cormen et al., Introduction to Algorithms, "Matrix-chain multiplication"):
 *   cost(l,l+1) = 0,  cost(l,r) = min over allowed(l,s,r) of cost(l,s) + cost(s,r) + cost_of_split(l,s,r).
 * Of equal costs the largest s wins, so that ties give left to right. split[l][r] is 0 if [l,r) has no bracketing.
 */
template <int N, typename Allowed, typename Cost>
std::array<std::array<int, N + 1>, N + 1> indexed_bracketing(const Allowed& allowed, const Cost& cost_of_split) {
  std::array<std::array<double, N + 1>, N + 1> cost{};
  std::array<std::array<int, N + 1>, N + 1> split{};
  const auto none = [](double c) { return c < 0; };
  for (int length = 2; length <= N; ++length) {
    for (int l = 0, r = length; r <= N; ++l, ++r) {
      cost[l][r] = -1;
      for (int s = r - 1; s > l; --s) {
        if (!allowed(l, s, r) || none(cost[l][s]) || none(cost[s][r])) continue;
        const double c = cost[l][s] + cost[s][r] + cost_of_split(l, s, r);
        if (none(cost[l][r]) || c < cost[l][r]) {
          cost[l][r] = c;
          split[l][r] = s;
        }
      }
    }
  }
  return split;
}

/** \brief Contracts the factors of a product in the bracketing with the fewest multiply-adds.
 *
 * As each index is in at most two factors, [l,r) once contracted has the indices in exactly one of its factors, and
 * contracting [l,s) with [s,r) costs the product of the extents of the indices of either. A side of a split must keep
 * an index: an indexed scalar is not an operand.
 */
template <typename Factors, typename Seq = std::make_index_sequence<std::tuple_size<Factors>::value>>
struct indexed_chain;
template <typename... Factors, size_t... Fs>
struct indexed_chain<std::tuple<Factors...>, std::index_sequence<Fs...>> {
  static constexpr int n = sizeof...(Factors);
  using Split = std::array<std::array<int, n + 1>, n + 1>;

  // The factors in [l,r) that have id.
  static constexpr int factors_with(int id, int l, int r) {
    return indexed_sum(
        int(int(Fs) >= l && int(Fs) < r && indexed_has(typename indexed_list<Factors>::Indices{}, id))...);
  }
  template <int... IndexIds, DimensionIndex... BoundDims>
  static constexpr int num_uncontracted(sorted_indices_t<BoundTensorIndex<IndexIds, BoundDims>...>, int l, int r) {
    return indexed_sum(int(factors_with(IndexIds, l, r) == 1)...);
  }
  // Whether [l,r), once contracted, keeps an index.
  static constexpr bool has_uncontracted(int l, int r) {
    return indexed_sum((int(Fs) >= l && int(Fs) < r ? num_uncontracted(typename indexed_list<Factors>::Indices{}, l, r)
                                                    : 0)...) > 0;
  }
  static constexpr bool allowed(int l, int s, int r) { return has_uncontracted(l, s) && has_uncontracted(s, r); }
  template <int... IndexIds, DimensionIndex... BoundDims>
  static constexpr bool in_at_most_two(sorted_indices_t<BoundTensorIndex<IndexIds, BoundDims>...>) {
    return all((factors_with(IndexIds, 0, n) <= 2)...);
  }
  static constexpr bool in_at_most_two() { return all(in_at_most_two(typename indexed_list<Factors>::Indices{})...); }

  static Split plan(const std::tuple<Factors...>& factors) {
    // (id, extent), the extent 1 at the second factor of id, so that each index counts once.
    std::array<std::pair<int, Index>, indexed_sum(int(indexed_list<Factors>::ids().size())...)> extents;
    auto next = extents.begin();
    const auto add_factor = [&](auto f) {
      const auto& t = std::get<decltype(f)::value>(factors);
      using List = indexed_list<remove_cvref_t<decltype(t)>>;
      const DefaultDevice device;
      const TensorEvaluator<const remove_cvref_t<decltype(t.expression())>, DefaultDevice> e(t.expression(), device);
      for (size_t d = 0; d < List::ids().size(); ++d) {
        *next = {List::ids()[d], factors_with(List::ids()[d], 0, f) ? 1 : Index(e.dimensions()[List::dims()[d]])};
        ++next;
      }
    };
    indexed_for_each(std::index_sequence_for<Factors...>{}, add_factor);

    const auto cost_of_split = [&extents](int l, int s, int r) {
      const auto times_extent = [&](double v, const std::pair<int, Index>& e) {
        return factors_with(e.first, l, s) == 1 || factors_with(e.first, s, r) == 1 ? v * double(e.second) : v;
      };
      return std::accumulate(extents.begin(), extents.end(), 1.0, times_extent);
    };
    return indexed_bracketing<n>(&allowed, cost_of_split);
  }

  // The indices of factor F uncontracted in [L,R).
  template <size_t F, int L, int R, int... IndexIds, DimensionIndex... BoundDims>
  static auto uncontracted_of(sorted_indices_t<BoundTensorIndex<IndexIds, BoundDims>...>) -> decltype(indexed_as_list(
      std::tuple_cat(indexed_keep_if<(int(F) >= L && int(F) < R && factors_with(IndexIds, L, R) == 1),
                                     BoundTensorIndex<IndexIds, 0>>{}...)));

  using First = indexed_list<typename std::tuple_element<0, std::tuple<Factors...>>::type>;
  template <int L, int R>
  static auto make_interval() -> TensorIndexInterval<
      typename indexed_product_scalar<decltype(std::tuple_cat(
          std::declval<indexed_keep_if<(int(Fs) >= L && int(Fs) < R), typename indexed_list<Factors>::Scalar>>()...))>::
          type,
      First::DataLayout, std::common_type_t<typename indexed_list<Factors>::Index...>,
      decltype(indexed_merge(uncontracted_of<Fs, L, R>(typename indexed_list<Factors>::Indices{})...))>;
  template <int L, int R>
  using Interval = decltype(make_interval<L, R>());

  // [L,R) as an operand: the factor, or the contraction held in tmp.
  template <int L, int R>
  static auto operand(std::true_type, const std::tuple<Factors...>& factors, const Split&,
                      typename Interval<L, R>::Owned&) {
    return std::get<L>(factors);
  }
  template <int L, int R>
  static typename Interval<L, R>::View operand(std::false_type, const std::tuple<Factors...>& factors,
                                               const Split& split, typename Interval<L, R>::Owned& tmp) {
    const auto own = [&tmp](const auto& r) { indexed_own(tmp, r); };
    contract_into<L, R>(factors, split, own, std::make_index_sequence<R - L - 1>{});
    return typename Interval<L, R>::View(tmp);
  }

  // sink([L,S) * [S,R)); a no-op if S is not an allowed split.
  template <int L, int S, int R, typename Sink>
  static void contract_at(const std::tuple<Factors...>& factors, const Split& split, const Sink& sink) {
    const auto halves = [&](const auto& fs) {
      typename Interval<L, S>::Owned tmp1;
      typename Interval<S, R>::Owned tmp2;
      sink(indexed_contract(operand<L, S>(bool_constant<S == L + 1>{}, fs, split, tmp1),
                            operand<S, R>(bool_constant<R == S + 1>{}, fs, split, tmp2)));
    };
    const auto skip = [](const auto&) {};
    indexed_if(bool_constant<allowed(L, S, R)>{}, halves, skip, factors);
  }
  // sink([L,R)), R > L + 1, contracted at the split the plan chose.
  template <int L, int R, typename Sink, size_t... Is>
  static void contract_into(const std::tuple<Factors...>& factors, const Split& split, const Sink& sink,
                            std::index_sequence<Is...>) {
    using At = void (*)(const std::tuple<Factors...>&, const Split&, const Sink&);
    static constexpr At at[] = {&contract_at<L, L + 1 + int(Is), R, Sink>...};
    eigen_assert(split[L][R] > L);
    at[split[L][R] - L - 1](factors, split, sink);
  }
};

// The factors of an indexed tensor or product, in order.
template <typename Expr, typename... BoundIndices>
std::tuple<IndexedTensor<Expr, BoundIndices...>> indexed_factors(IndexedTensor<Expr, BoundIndices...> const& t) {
  return std::make_tuple(t);
}
template <typename A, typename B>
typename IndexedProduct<A, B>::Factors indexed_factors(IndexedProduct<A, B> const& p) {
  return p.factors();
}
}  // namespace internal

/** \brief The product a * b of indexed tensors or products, such as A(i,j)*B(j,k)*C(k,l).
 *
 * An index may be in at most two factors. Assigned, or converted to a scalar, a product of three or more factors is
 * contracted in the bracketing with the fewest multiply-adds for its extents. Otherwise, as in a sum, it is contracted
 * as written.
 */
template <typename A, typename B>
class IndexedProduct : public decltype(internal::indexed_contract(std::declval<const A&>(), std::declval<const B&>())) {
  using Base = decltype(internal::indexed_contract(std::declval<const A&>(), std::declval<const B&>()));

 public:
  using Scalar = typename internal::indexed_list<Base>::Scalar;
  using Factors = decltype(std::tuple_cat(internal::indexed_factors(std::declval<const A&>()),
                                          internal::indexed_factors(std::declval<const B&>())));
  EIGEN_STATIC_ASSERT(internal::indexed_chain<Factors>::in_at_most_two(),
                      AN_INDEX_MAY_BE_IN_AT_MOST_TWO_FACTORS_OF_A_PRODUCT)

  IndexedProduct(const A& a, const B& b) : Base(internal::indexed_contract(a, b)), m_a(a), m_b(b) {}

  Factors factors() const { return std::tuple_cat(internal::indexed_factors(m_a), internal::indexed_factors(m_b)); }

  // dest = the product, contracted in the planned bracketing.
  template <typename Dest>
  void evaluate_into(Dest& dest) const {
    using Chain = internal::indexed_chain<Factors>;
    const auto sink = [&dest](const auto& r) { dest = r; };
    const auto planned = [&sink](const auto& factors) {
      Chain::template contract_into<0, Chain::n>(factors, Chain::plan(factors), sink,
                                                 std::make_index_sequence<Chain::n - 1>{});
    };
    const auto as_written = [&sink, this](const auto&) { sink(static_cast<const Base&>(*this)); };
    internal::indexed_if(internal::bool_constant<(Chain::n >= 3)>{}, planned, as_written, factors());
  }

  operator typename internal::indexed_scalar<Base>::type() const {
    typename internal::indexed_scalar<Base>::type result{};
    evaluate_into(result);
    return result;
  }

  // s scales the first factor that has the scalar of the product, which keeps its bracketing.
  // A product that converts to an arithmetic type is left to the built-in operator*.
  template <typename S = typename internal::indexed_scalar<Base>::type,
            std::enable_if_t<!std::is_arithmetic<S>::value, int> = 0>
  friend auto operator*(const Scalar& s, const IndexedProduct& p) {
    using ScalarA = std::remove_const_t<typename internal::remove_all_t<typename A::ExpressionType>::Scalar>;
    return p.scaled(s, std::is_same<ScalarA, Scalar>{});
  }
  template <typename S = typename internal::indexed_scalar<Base>::type,
            std::enable_if_t<!std::is_arithmetic<S>::value, int> = 0>
  friend auto operator*(const IndexedProduct& p, const Scalar& s) {
    return s * p;
  }

 private:
  auto scaled(const Scalar& s, std::true_type) const { return (s * m_a) * m_b; }
  auto scaled(const Scalar& s, std::false_type) const { return m_a * (s * m_b); }

  A m_a;
  B m_b;
};

namespace internal {
// Whether T is a product whose indices are all summed, which is a number as an operand.
template <typename T>
struct indexed_is_number : std::false_type {};
template <typename A, typename B>
struct indexed_is_number<IndexedProduct<A, B>>
    : std::is_convertible<IndexedProduct<A, B>, typename IndexedProduct<A, B>::Scalar> {};
// The scalar of t if it is a number, else t.
template <typename T>
std::conditional_t<indexed_is_number<T>::value,
                   std::remove_const_t<typename remove_all_t<typename T::ExpressionType>::Scalar>, const T&>
indexed_operand(const T& t) {
  return t;
}
}  // namespace internal

/** \brief This is the operator* between two indexed tensors, or their products.
 *
 * It can be any combination of tensor contractions and tensor products, evaluated as an IndexedProduct.
 */
template <typename A, typename B,
          typename = decltype(internal::indexed_factors(std::declval<const A&>()),
                              internal::indexed_factors(std::declval<const B&>())),
          std::enable_if_t<!internal::indexed_is_number<A>::value && !internal::indexed_is_number<B>::value, int> = 0>
IndexedProduct<A, B> operator*(const A& a, const B& b) {
  return IndexedProduct<A, B>(a, b);
}
template <typename A, typename B,
          typename Factors = decltype(std::tuple_cat(internal::indexed_factors(std::declval<const A&>()),
                                                     internal::indexed_factors(std::declval<const B&>()))),
          std::enable_if_t<internal::indexed_is_number<A>::value || internal::indexed_is_number<B>::value, int> = 0>
auto operator*(const A& a, const B& b) {
  EIGEN_STATIC_ASSERT(internal::indexed_chain<Factors>::in_at_most_two(),
                      AN_INDEX_MAY_BE_IN_AT_MOST_TWO_FACTORS_OF_A_PRODUCT)
  return internal::indexed_operand(a) * internal::indexed_operand(b);
}

/** \brief This is the operator* between an indexed tensors and a real number an vice versa.
 */
template <typename Expr, int... IndexIds, internal::DimensionIndex... BoundDims,
          typename Scalar = typename Expr::Scalar, std::enable_if_t<(sizeof...(IndexIds) > 0), int> = 0>
auto operator*(const typename Expr::Scalar& a,
               IndexedTensor<Expr, internal::BoundTensorIndex<IndexIds, BoundDims>...> const& b) {
  return internal::make_indexed_tensor(
      a * b.expression(), internal::sorted_indices_t<internal::BoundTensorIndex<IndexIds, BoundDims>...>{});
}
template <typename Expr, int... IndexIds, internal::DimensionIndex... BoundDims,
          std::enable_if_t<(sizeof...(IndexIds) > 0), int> = 0>
auto operator*(IndexedTensor<Expr, internal::BoundTensorIndex<IndexIds, BoundDims>...> const& a,
               const typename Expr::Scalar& b) {
  return internal::make_indexed_tensor(
      b * a.expression(), internal::sorted_indices_t<internal::BoundTensorIndex<IndexIds, BoundDims>...>{});
}

namespace internal {

// operator+

/** \brief A helper function to IndexedTensor::operator+.
 *
 * BoundTensorIndex's are used to shuffle operands in a specific order
 * (sorted by the ids of the TensorIndex's), then a simple tensor addition
 * is made.
 */
template <typename Expr1, typename Expr2, int... IndexIds, DimensionIndex... BoundDimsA, DimensionIndex... BoundDimsB,
          size_t... Is>
auto indexed_tensor_add(IndexedTensor<Expr1, BoundTensorIndex<IndexIds, BoundDimsA>...> const& a,
                        IndexedTensor<Expr2, BoundTensorIndex<IndexIds, BoundDimsB>...> const& b,
                        std::index_sequence<Is...>) {
  return internal::make_indexed_tensor(
      a.expression().shuffle(Eigen::IndexList<Eigen::type2index<BoundDimsA>...>{}) +
          b.expression().shuffle(Eigen::IndexList<Eigen::type2index<BoundDimsB>...>{}),
      internal::sorted_indices_t<BoundTensorIndex<IndexIds, static_cast<DimensionIndex>(Is)>...>{});
}

}  // namespace internal

/** This is the operator+ for indexed tensor notation. */
template <typename Expr1, typename Expr2, typename... BoundTensorIndices1, typename... BoundTensorIndices2>
auto operator+(IndexedTensor<Expr1, BoundTensorIndices1...> const& a,
               IndexedTensor<Expr2, BoundTensorIndices2...> const& b) {
  return internal::indexed_tensor_add(a, b, std::make_index_sequence<sizeof...(BoundTensorIndices1)>{});
}

// operator-

/** This is the unary operator- for indexed tensor notation. */
template <typename Expr1, int... IndexIds, internal::DimensionIndex... BoundDims>
auto operator-(IndexedTensor<Expr1, internal::BoundTensorIndex<IndexIds, BoundDims>...> const& a) {
  return internal::make_indexed_tensor(
      -a.expression(), internal::sorted_indices_t<internal::BoundTensorIndex<IndexIds, BoundDims>...>{});
}

/** Sums of products whose indices are all summed, which are numbers. */
template <typename A, std::enable_if_t<internal::indexed_is_number<A>::value, int> = 0>
auto operator-(const A& a) {
  return -internal::indexed_operand(a);
}
template <typename A, typename B,
          std::enable_if_t<internal::indexed_is_number<A>::value && internal::indexed_is_number<B>::value, int> = 0>
auto operator+(const A& a, const B& b) {
  return internal::indexed_operand(a) + internal::indexed_operand(b);
}
template <typename A, typename B,
          std::enable_if_t<internal::indexed_is_number<A>::value && internal::indexed_is_number<B>::value, int> = 0>
auto operator-(const A& a, const B& b) {
  return internal::indexed_operand(a) - internal::indexed_operand(b);
}

/** This is the binary operator- for indexed tensor notation. */
template <typename Expr1, typename Expr2, typename... BoundTensorIndices1, typename... BoundTensorIndices2>
auto operator-(IndexedTensor<Expr1, BoundTensorIndices1...> const& a,
               IndexedTensor<Expr2, BoundTensorIndices2...> const& b) {
  return a + (-b);
}

/** operator += and -= */
template <typename TensorExpr, typename... BoundIndices>
template <typename OtherTensorExpr, typename... OtherBoundIndices>
void IndexedTensor<TensorExpr, BoundIndices...>::operator+=(
    IndexedTensor<OtherTensorExpr, OtherBoundIndices...> const& other) {
  internal::indexed_without_alias(*this, other,
                                  [this](const auto& o) { internal::indexed_tensor_assign(this, *this + o); });
}
template <typename TensorExpr, typename... BoundIndices>
template <typename OtherTensorExpr, typename... OtherBoundIndices>
void IndexedTensor<TensorExpr, BoundIndices...>::operator-=(
    IndexedTensor<OtherTensorExpr, OtherBoundIndices...> const& other) {
  internal::indexed_without_alias(*this, other,
                                  [this](const auto& o) { internal::indexed_tensor_assign(this, *this - o); });
}

#else
namespace internal {
template <typename TensorExpr, typename... Indices>
void make_indexed_tensor(TensorExpr&&, sorted_indices_t<>, Indices...) {
  EIGEN_STATIC_ASSERT(sizeof...(Indices) == 0, INDEXED_NOTATION_REQUIRES_CXX17)
}
}  // namespace internal
#endif

}  // namespace Eigen

#endif  // EIGEN_CXX11_TENSOR_TENSOR_INDEXED_H
