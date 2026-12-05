// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2015 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_SPARSEPRODUCT_H
#define EIGEN_SPARSEPRODUCT_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

/** \returns an expression of the product of two sparse matrices.
 * By default a conservative product preserving the symbolic non zeros is performed.
 * The automatic pruning of the small values can be achieved by calling the pruned() function
 * in which case a totally different product algorithm is employed:
 * \code
 * C = (A*B).pruned();             // suppress numerical zeros (exact)
 * C = (A*B).pruned(ref);
 * C = (A*B).pruned(ref,epsilon);
 * \endcode
 * where \c ref is a meaningful non zero reference value.
 * */
template <typename Derived>
template <typename OtherDerived>
inline const Product<Derived, OtherDerived, AliasFreeProduct> SparseMatrixBase<Derived>::operator*(
    const SparseMatrixBase<OtherDerived>& other) const {
  return Product<Derived, OtherDerived, AliasFreeProduct>(derived(), other.derived());
}

/** Replaces \c *this by the sparse product \c *this * \a other. */
template <typename Derived>
template <typename OtherDerived>
Derived& SparseMatrixBase<Derived>::operator*=(const SparseMatrixBase<OtherDerived>& other) {
  return derived() = derived() * other.derived();
}

namespace internal {

// sparse * sparse
template <typename Lhs, typename Rhs, int ProductType>
struct generic_product_impl<Lhs, Rhs, SparseShape, SparseShape, ProductType> {
  template <typename Dest>
  static void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    evalTo(dst, lhs, rhs, typename evaluator_traits<Dest>::Shape());
  }

  // dense += sparse * sparse
  template <typename Dest, typename ActualLhs,
            std::enable_if_t<std::is_same<typename evaluator_traits<Dest>::Shape, DenseShape>::value, int> = 0>
  static void addTo(Dest& dst, const ActualLhs& lhs, const Rhs& rhs) {
    using LhsNested = typename nested_eval<ActualLhs, Dynamic>::type;
    using RhsNested = typename nested_eval<Rhs, Dynamic>::type;
    LhsNested lhsNested(lhs);
    RhsNested rhsNested(rhs);
    internal::sparse_sparse_to_dense_product_selector<remove_all_t<LhsNested>, remove_all_t<RhsNested>, Dest>::run(
        lhsNested, rhsNested, dst);
  }

  // dense -= sparse * sparse
  template <typename Dest,
            std::enable_if_t<std::is_same<typename evaluator_traits<Dest>::Shape, DenseShape>::value, int> = 0>
  static void subTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    addTo(dst, -lhs, rhs);
  }

 protected:
  // sparse = sparse * sparse
  template <typename Dest>
  static void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, SparseShape) {
    using LhsNested = typename nested_eval<Lhs, Dynamic>::type;
    using RhsNested = typename nested_eval<Rhs, Dynamic>::type;
    LhsNested lhsNested(lhs);
    RhsNested rhsNested(rhs);
    internal::conservative_sparse_sparse_product_selector<remove_all_t<LhsNested>, remove_all_t<RhsNested>, Dest>::run(
        lhsNested, rhsNested, dst);
  }

  // dense = sparse * sparse
  template <typename Dest>
  static void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, DenseShape) {
    dst.setZero();
    addTo(dst, lhs, rhs);
  }
};

// sparse * sparse-triangular
template <typename Lhs, typename Rhs, int ProductType>
struct generic_product_impl<Lhs, Rhs, SparseShape, SparseTriangularShape, ProductType>
    : public generic_product_impl<Lhs, Rhs, SparseShape, SparseShape, ProductType> {};

// sparse-triangular * sparse
template <typename Lhs, typename Rhs, int ProductType>
struct generic_product_impl<Lhs, Rhs, SparseTriangularShape, SparseShape, ProductType>
    : public generic_product_impl<Lhs, Rhs, SparseShape, SparseShape, ProductType> {};

// dense = sparse-product (can be sparse*sparse, sparse*perm, etc.)
template <typename DstXprType, typename Lhs, typename Rhs>
struct Assignment<
    DstXprType, Product<Lhs, Rhs, AliasFreeProduct>,
    internal::assign_op<typename DstXprType::Scalar, typename Product<Lhs, Rhs, AliasFreeProduct>::Scalar>,
    Sparse2Dense> {
  using SrcXprType = Product<Lhs, Rhs, AliasFreeProduct>;
  static void run(DstXprType& dst, const SrcXprType& src,
                  const internal::assign_op<typename DstXprType::Scalar, typename SrcXprType::Scalar>&) {
    Index dstRows = src.rows();
    Index dstCols = src.cols();
    if ((dst.rows() != dstRows) || (dst.cols() != dstCols)) dst.resize(dstRows, dstCols);

    generic_product_impl<Lhs, Rhs>::evalTo(dst, src.lhs(), src.rhs());
  }
};

// dense += sparse-product (can be sparse*sparse, sparse*perm, etc.)
template <typename DstXprType, typename Lhs, typename Rhs>
struct Assignment<
    DstXprType, Product<Lhs, Rhs, AliasFreeProduct>,
    internal::add_assign_op<typename DstXprType::Scalar, typename Product<Lhs, Rhs, AliasFreeProduct>::Scalar>,
    Sparse2Dense> {
  using SrcXprType = Product<Lhs, Rhs, AliasFreeProduct>;
  static void run(DstXprType& dst, const SrcXprType& src,
                  const internal::add_assign_op<typename DstXprType::Scalar, typename SrcXprType::Scalar>&) {
    generic_product_impl<Lhs, Rhs>::addTo(dst, src.lhs(), src.rhs());
  }
};

// dense -= sparse-product (can be sparse*sparse, sparse*perm, etc.)
template <typename DstXprType, typename Lhs, typename Rhs>
struct Assignment<
    DstXprType, Product<Lhs, Rhs, AliasFreeProduct>,
    internal::sub_assign_op<typename DstXprType::Scalar, typename Product<Lhs, Rhs, AliasFreeProduct>::Scalar>,
    Sparse2Dense> {
  using SrcXprType = Product<Lhs, Rhs, AliasFreeProduct>;
  static void run(DstXprType& dst, const SrcXprType& src,
                  const internal::sub_assign_op<typename DstXprType::Scalar, typename SrcXprType::Scalar>&) {
    generic_product_impl<Lhs, Rhs>::subTo(dst, src.lhs(), src.rhs());
  }
};

// dst = dst + s(lhs * rhs) for sparse dst, lhs and rhs: dst is the addend of the product kernel, so neither the
// product nor the sum is a temporary. Each entry is p + c, with p the sum of the terms of s(lhs * rhs) and c the entry
// of dst, which equals the c + p of dst + s(lhs * rhs) through a temporary product bit for bit, unless the compiler
// contracts the last term with c into an FMA. A compressed dst that holds the pattern of a vector of the product takes
// it in place (sparse_product_addend::addInPlace). If an exception leaves the kernel after that, dst stays a valid
// matrix whose leading vectors may already hold their sums.
template <bool PruneProduct = false, typename Dst, typename Lhs, typename Rhs, typename Scale,
          typename Keep = sparse_product_keep_all>
void sparse_product_add_to(Dst& dst, const Lhs& lhs, const Rhs& rhs, const Scale& scale, const Keep& keep = Keep()) {
  eigen_assert(dst.rows() == lhs.rows() && dst.cols() == rhs.cols() && "invalid sparse matrix sum");
  using LhsNested = typename nested_eval<Lhs, Dynamic>::type;
  using RhsNested = typename nested_eval<Rhs, Dynamic>::type;
  LhsNested lhsNested(lhs);
  RhsNested rhsNested(rhs);
  conservative_sparse_sparse_product_selector<remove_all_t<LhsNested>, remove_all_t<RhsNested>, Dst>::run(
      lhsNested, rhsNested, dst, keep, sparse_product_addend<Dst, Scale, PruneProduct>(dst, scale));
}

// Whether the conservative kernel takes lhs * rhs into a destination of scalar type DstScalar.
template <typename DstScalar, typename Lhs, typename Rhs>
struct sparse_product_takes_addend
    : bool_constant<(std::is_same<typename evaluator_traits<Lhs>::Shape, SparseShape>::value ||
                     std::is_same<typename evaluator_traits<Lhs>::Shape, SparseTriangularShape>::value) &&
                    (std::is_same<typename evaluator_traits<Rhs>::Shape, SparseShape>::value ||
                     std::is_same<typename evaluator_traits<Rhs>::Shape, SparseTriangularShape>::value) &&
                    std::is_same<DstScalar, typename Product<Lhs, Rhs, AliasFreeProduct>::Scalar>::value> {};

// Whether -y is exact and x * (-y) = -(x * y) for the scalars x of Lhs and y of Rhs: a signed scalar that is not an
// integer. Not an unsigned type, on which -y draws MSVC warning C4146, nor a signed integer, whose most negative value
// has no negation where c - x * y may still be defined.
template <typename Lhs, typename Rhs>
struct sparse_product_moves_negation
    : bool_constant<NumTraits<typename Lhs::Scalar>::IsSigned && NumTraits<typename Rhs::Scalar>::IsSigned &&
                    !NumTraits<typename Lhs::Scalar>::IsInteger && !NumTraits<typename Rhs::Scalar>::IsInteger> {};

// Whether x * (alpha * y) may replace alpha * (x * y), up to rounding: every scalar of lhs * rhs is Scalar, a signed
// floating-point type or std::complex of one, whose product commutes. Not a custom Scalar, whose product may not, nor
// an integer, for which alpha * y may overflow where alpha * (x * y) does not.
template <typename Scalar, typename Lhs, typename Rhs, typename Real = typename NumTraits<Scalar>::Real>
struct sparse_product_moves_scale
    : bool_constant<std::is_same<typename Lhs::Scalar, Scalar>::value &&
                    std::is_same<typename Rhs::Scalar, Scalar>::value && NumTraits<Real>::IsSigned &&
                    !NumTraits<Real>::IsInteger &&
                    (is_arithmetic<Scalar>::value ||
                     (is_arithmetic<Real>::value && std::is_same<Scalar, std::complex<Real>>::value))> {};

// dst + src and dst - src through a temporary product in the storage order of dst, for the products whose scalars
// cannot move a factor onto the rhs values.
template <typename Dst, typename Src>
void sparse_add_product_through_temporary(Dst& dst, const Src& src, bool subtract) {
  using Temporary =
      SparseMatrix<typename Dst::Scalar, (Dst::Flags & RowMajorBit) ? RowMajor : ColMajor, typename Dst::StorageIndex>;
  Temporary product(src);
  if (subtract)
    dst = dst - product;
  else
    dst = dst + product;
}

// dst += lhs * rhs and dst -= lhs * rhs. -= negates each rhs value.
template <typename Dst, typename Lhs, typename Rhs>
struct sparse_compound_assign<Dst, Product<Lhs, Rhs, AliasFreeProduct>,
                              std::enable_if_t<sparse_product_takes_addend<typename Dst::Scalar, Lhs, Rhs>::value>> {
  using Src = Product<Lhs, Rhs, AliasFreeProduct>;
  static void add(Dst& dst, const Src& src) {
    sparse_product_add_to(dst, src.lhs(), src.rhs(), sparse_product_unscaled());
  }
  static void sub(Dst& dst, const Src& src) { sub(dst, src, sparse_product_moves_negation<Lhs, Rhs>()); }

 private:
  static void sub(Dst& dst, const Src& src, std::true_type) {
    sparse_product_add_to(dst, src.lhs(), src.rhs(), sparse_product_negated());
  }
  static void sub(Dst& dst, const Src& src, std::false_type) { sparse_add_product_through_temporary(dst, src, true); }
};

// dst += (lhs * rhs).pruned(reference, epsilon) and dst -= (lhs * rhs).pruned(reference, epsilon): the product is
// pruned before dst is added, so dst keeps all its entries and an entry of both is (pruned sum) + c, as dst + pruned
// product gives. The vectors of dst must have increasing indices, as that sum requires.
template <typename Dst, typename Lhs, typename Rhs>
struct sparse_compound_assign<Dst, SparseView<Product<Lhs, Rhs, AliasFreeProduct>>,
                              std::enable_if_t<sparse_product_takes_addend<typename Dst::Scalar, Lhs, Rhs>::value>> {
  using Src = SparseView<Product<Lhs, Rhs, AliasFreeProduct>>;
  static void add(Dst& dst, const Src& src) { run(dst, src, sparse_product_unscaled()); }
  static void sub(Dst& dst, const Src& src) { sub(dst, src, sparse_product_moves_negation<Lhs, Rhs>()); }

 private:
  static void sub(Dst& dst, const Src& src, std::true_type) { run(dst, src, sparse_product_negated()); }
  static void sub(Dst& dst, const Src& src, std::false_type) { sparse_add_product_through_temporary(dst, src, true); }
  template <typename Scale>
  static void run(Dst& dst, const Src& src, const Scale& scale) {
    using RealScalar = typename NumTraits<typename Dst::Scalar>::Real;
    // |-p| = |p|, so the negated product prunes the entries the product would.
    sparse_product_keep_above<RealScalar> keep{static_cast<RealScalar>(numext::abs(src.reference()) * src.epsilon())};
    sparse_product_add_to<true>(dst, src.nestedExpression().lhs(), src.nestedExpression().rhs(), scale, keep);
  }
};

// dst += alpha * (lhs * rhs) and dst -= alpha * (lhs * rhs), and the same with alpha on the right: alpha (-alpha for
// -=) scales each rhs value, so an entry is c + sum of x * (alpha * y) rather than c + alpha * (sum of x * y).
template <typename Dst, typename Lhs, typename Rhs, typename Scalar>
struct sparse_scaled_product_compound_assign {
  using ProductXpr = Product<Lhs, Rhs, AliasFreeProduct>;
  template <typename Src>
  static void run(Dst& dst, const Src& src, const ProductXpr& product, const Scalar& alpha, bool subtract) {
    run(dst, src, product, alpha, subtract, sparse_product_moves_scale<Scalar, Lhs, Rhs>());
  }

 private:
  template <typename Src>
  static void run(Dst& dst, const Src&, const ProductXpr& product, const Scalar& alpha, bool subtract, std::true_type) {
    sparse_product_add_to(dst, product.lhs(), product.rhs(), sparse_product_scaled<Scalar>{subtract ? -alpha : alpha});
  }
  template <typename Src>
  static void run(Dst& dst, const Src& src, const ProductXpr&, const Scalar&, bool subtract, std::false_type) {
    sparse_add_product_through_temporary(dst, src, subtract);
  }
};

template <typename Dst, typename Lhs, typename Rhs, typename Scalar>
struct sparse_takes_scaled_product : bool_constant<sparse_product_takes_addend<typename Dst::Scalar, Lhs, Rhs>::value &&
                                                   std::is_same<typename Dst::Scalar, Scalar>::value> {};

template <typename Dst, typename Lhs, typename Rhs, typename Scalar, typename Plain>
struct sparse_compound_assign<
    Dst,
    CwiseBinaryOp<scalar_product_op<Scalar, Scalar>, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>,
                  const Product<Lhs, Rhs, AliasFreeProduct>>,
    std::enable_if_t<sparse_takes_scaled_product<Dst, Lhs, Rhs, Scalar>::value>> {
  using Src = CwiseBinaryOp<scalar_product_op<Scalar, Scalar>, const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>,
                            const Product<Lhs, Rhs, AliasFreeProduct>>;
  using Impl = sparse_scaled_product_compound_assign<Dst, Lhs, Rhs, Scalar>;
  static void add(Dst& dst, const Src& src) { Impl::run(dst, src, src.rhs(), src.lhs().functor()(), false); }
  static void sub(Dst& dst, const Src& src) { Impl::run(dst, src, src.rhs(), src.lhs().functor()(), true); }
};

template <typename Dst, typename Lhs, typename Rhs, typename Scalar, typename Plain>
struct sparse_compound_assign<
    Dst,
    CwiseBinaryOp<scalar_product_op<Scalar, Scalar>, const Product<Lhs, Rhs, AliasFreeProduct>,
                  const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>>,
    std::enable_if_t<sparse_takes_scaled_product<Dst, Lhs, Rhs, Scalar>::value>> {
  using Src = CwiseBinaryOp<scalar_product_op<Scalar, Scalar>, const Product<Lhs, Rhs, AliasFreeProduct>,
                            const CwiseNullaryOp<scalar_constant_op<Scalar>, Plain>>;
  using Impl = sparse_scaled_product_compound_assign<Dst, Lhs, Rhs, Scalar>;
  static void add(Dst& dst, const Src& src) { Impl::run(dst, src, src.lhs(), src.rhs().functor()(), false); }
  static void sub(Dst& dst, const Src& src) { Impl::run(dst, src, src.lhs(), src.rhs().functor()(), true); }
};

template <typename Lhs, typename Rhs, int Options>
struct unary_evaluator<SparseView<Product<Lhs, Rhs, Options> >, IteratorBased>
    : public evaluator<typename Product<Lhs, Rhs, DefaultProduct>::PlainObject> {
  using XprType = SparseView<Product<Lhs, Rhs, Options>>;
  using PlainObject = typename XprType::PlainObject;
  using Base = evaluator<PlainObject>;

  explicit unary_evaluator(const XprType& xpr) : m_result(xpr.rows(), xpr.cols()) {
    internal::construct_at<Base>(this, m_result);
    using LhsNested = typename nested_eval<Lhs, Dynamic>::type;
    using RhsNested = typename nested_eval<Rhs, Dynamic>::type;
    LhsNested lhsNested(xpr.nestedExpression().lhs());
    RhsNested rhsNested(xpr.nestedExpression().rhs());

    using RealScalar = typename PlainObject::RealScalar;
    // The product of narrow integers is an int, which brace initialization would not narrow.
    sparse_product_keep_above<RealScalar> keep{static_cast<RealScalar>(numext::abs(xpr.reference()) * xpr.epsilon())};
    internal::conservative_sparse_sparse_product_selector<remove_all_t<LhsNested>, remove_all_t<RhsNested>,
                                                          PlainObject>::run(lhsNested, rhsNested, m_result, keep);
  }

 protected:
  PlainObject m_result;
};

}  // end namespace internal

// sparse matrix = sparse-product (can be sparse*sparse, sparse*perm, etc.)
template <typename Scalar, int Options_, typename StorageIndex_>
template <typename Lhs, typename Rhs>
SparseMatrix<Scalar, Options_, StorageIndex_>& SparseMatrix<Scalar, Options_, StorageIndex_>::operator=(
    const Product<Lhs, Rhs, AliasFreeProduct>& src) {
  SparseMatrix dst(src.rows(), src.cols());
  internal::generic_product_impl<Lhs, Rhs>::evalTo(dst, src.lhs(), src.rhs());
  this->swap(dst);
  return *this;
}

// sparse matrix = (sparse-product).pruned(), evaluated in the storage order and index type of the destination. The
// evaluator of the view holds a column-major result, which a row-major destination would then copy transposed.
template <typename Scalar, int Options_, typename StorageIndex_>
template <typename Lhs, typename Rhs>
SparseMatrix<Scalar, Options_, StorageIndex_>& SparseMatrix<Scalar, Options_, StorageIndex_>::operator=(
    const SparseView<Product<Lhs, Rhs, AliasFreeProduct>>& src) {
  EIGEN_STATIC_ASSERT(
      (std::is_same<Scalar, typename SparseView<Product<Lhs, Rhs, AliasFreeProduct>>::Scalar>::value),
      YOU_MIXED_DIFFERENT_NUMERIC_TYPES__YOU_NEED_TO_USE_THE_CAST_METHOD_OF_MATRIXBASE_TO_CAST_NUMERIC_TYPES_EXPLICITLY)
  using LhsNested = typename internal::nested_eval<Lhs, Dynamic>::type;
  using RhsNested = typename internal::nested_eval<Rhs, Dynamic>::type;
  LhsNested lhsNested(src.nestedExpression().lhs());
  RhsNested rhsNested(src.nestedExpression().rhs());
  // Built aside and swapped in, so that the product may read this matrix.
  SparseMatrix dst(src.rows(), src.cols());
  internal::sparse_product_keep_above<RealScalar> keep{
      static_cast<RealScalar>(numext::abs(src.reference()) * src.epsilon())};
  using Selector =
      internal::conservative_sparse_sparse_product_selector<internal::remove_all_t<LhsNested>,
                                                            internal::remove_all_t<RhsNested>, SparseMatrix>;
  Selector::run(lhsNested, rhsNested, dst, keep);
  this->swap(dst);
  return *this;
}

}  // end namespace Eigen

#endif  // EIGEN_SPARSEPRODUCT_H
