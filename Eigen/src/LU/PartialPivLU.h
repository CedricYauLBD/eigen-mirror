// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2006-2009 Benoit Jacob <jacob.benoit.1@gmail.com>
// Copyright (C) 2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_PARTIALLU_H
#define EIGEN_PARTIALLU_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {
template <typename MatrixType_, typename PermutationIndex_>
struct traits<PartialPivLU<MatrixType_, PermutationIndex_>> : traits<MatrixType_> {
  using XprKind = MatrixXpr;
  using StorageKind = SolverStorage;
  using StorageIndex = PermutationIndex_;
  using BaseTraits = traits<MatrixType_>;
  enum { Flags = BaseTraits::Flags & RowMajorBit, CoeffReadCost = Dynamic };
};

}  // end namespace internal

/** \ingroup LU_Module
 *
 * \class PartialPivLU
 *
 * \brief LU decomposition of a matrix with partial pivoting, and related features
 *
 * \tparam MatrixType_ the type of the matrix of which we are computing the LU decomposition
 *
 * This class represents a LU decomposition of a \b square \b invertible matrix, with partial pivoting: the matrix A
 * is decomposed as \f$ A = P^{-1} L U \f$ where L is unit-lower-triangular, U is upper-triangular, and
 * \f$ P \f$ is the permutation matrix returned by permutationP(), so that \f$ P A = L U \f$.
 *
 * Typically, partial pivoting LU decomposition is only considered numerically stable for square invertible
 * matrices. Thus LAPACK's dgesv and dgesvx require the matrix to be square and invertible. The present class
 * does the same. It will assert that the matrix is square, but it won't (actually it can't) check that the
 * matrix is invertible: it is your task to check that you only use this decomposition on invertible matrices.
 *
 * The guaranteed safe alternative, working for all matrices, is the full pivoting LU decomposition, provided
 * by class FullPivLU.
 *
 * This is \b not a rank-revealing LU decomposition. Many features are intentionally absent from this class,
 * such as rank computation. If you need these features, use class FullPivLU.
 *
 * This LU decomposition is suitable to invert invertible matrices. It is what MatrixBase::inverse() uses
 * in the general case.
 * On the other hand, it is \b not suitable to determine whether a given matrix is invertible.
 *
 * The data of the LU decomposition can be directly accessed through the methods matrixLU(), permutationP().
 *
 * This class supports the \link InplaceDecomposition inplace decomposition \endlink mechanism.
 *
 * \sa MatrixBase::partialPivLu(), MatrixBase::determinant(), MatrixBase::inverse(), MatrixBase::computeInverse(), class
 * FullPivLU
 */
template <typename MatrixType_, typename PermutationIndex_>
class PartialPivLU : public SolverBase<PartialPivLU<MatrixType_, PermutationIndex_>> {
 public:
  using MatrixType = MatrixType_;
  using Base = SolverBase<PartialPivLU>;
  friend class SolverBase<PartialPivLU>;

  EIGEN_GENERIC_PUBLIC_INTERFACE(PartialPivLU)
  enum {
    MaxRowsAtCompileTime = MatrixType::MaxRowsAtCompileTime,
    MaxColsAtCompileTime = MatrixType::MaxColsAtCompileTime
  };
  using PermutationIndex = PermutationIndex_;
  using PermutationType = PermutationMatrix<RowsAtCompileTime, MaxRowsAtCompileTime, PermutationIndex>;
  using TranspositionType = Transpositions<RowsAtCompileTime, MaxRowsAtCompileTime, PermutationIndex>;
  using PlainObject = typename MatrixType::PlainObject;

  /** \brief Reports whether the LU factorization was successful.
   *
   * \note This function always returns \c Success. It is provided for compatibility
   * with other factorization routines.
   * \returns \c Success
   */
  ComputationInfo info() const {
    eigen_assert(m_isInitialized && "PartialPivLU is not initialized.");
    return Success;
  }

  /**
   * \brief Default Constructor.
   *
   * The default constructor is useful in cases in which the user intends to
   * perform decompositions via PartialPivLU::compute(const MatrixType&).
   */
  PartialPivLU();

  /** \brief Default Constructor with memory preallocation
   *
   * Like the default constructor but with preallocation of the internal data
   * according to the specified problem \a size.
   * \sa PartialPivLU()
   */
  explicit PartialPivLU(Index size);

  /** Constructor.
   *
   * \param matrix the matrix of which to compute the LU decomposition.
   *
   * \warning The matrix should have full rank (e.g. if it's square, it should be invertible).
   * If you need to deal with non-full rank, use class FullPivLU instead.
   */
  template <typename InputType>
  explicit PartialPivLU(const EigenBase<InputType>& matrix);

  /** Constructor for \link InplaceDecomposition inplace decomposition \endlink
   *
   * \param matrix the matrix of which to compute the LU decomposition.
   *
   * \warning The matrix should have full rank (e.g. if it's square, it should be invertible).
   * If you need to deal with non-full rank, use class FullPivLU instead.
   */
  template <typename InputType>
  explicit PartialPivLU(EigenBase<InputType>& matrix);

  template <typename InputType>
  PartialPivLU& compute(const EigenBase<InputType>& matrix) {
    m_lu.resize(matrix.rows(), matrix.cols());
    m_lu = matrix.derived();
    compute();
    return *this;
  }

  /** \returns the LU decomposition matrix: the upper-triangular part is U, the
   * unit-lower-triangular part is L (at least for square matrices; in the non-square
   * case, special care is needed, see the documentation of class FullPivLU).
   *
   * \sa matrixL(), matrixU()
   */
  inline const MatrixType& matrixLU() const {
    eigen_assert(m_isInitialized && "PartialPivLU is not initialized.");
    return m_lu;
  }

  /** \returns the permutation matrix P.
   */
  inline const PermutationType& permutationP() const {
    eigen_assert(m_isInitialized && "PartialPivLU is not initialized.");
    return m_p;
  }

#ifdef EIGEN_PARSED_BY_DOXYGEN
  /** This method returns the solution x to the equation Ax=b, where A is the matrix of which
   * *this is the LU decomposition.
   *
   * \param b the right-hand-side of the equation to solve. Can be a vector or a matrix,
   *          the only requirement in order for the equation to make sense is that
   *          b.rows()==A.rows(), where A is the matrix of which *this is the LU decomposition.
   *
   * \returns the solution.
   *
   * Example: \include PartialPivLU_solve.cpp
   * Output: \verbinclude PartialPivLU_solve.out
   *
   * Since this PartialPivLU class assumes anyway that the matrix A is invertible, the solution
   * theoretically exists and is unique regardless of b.
   *
   * \sa TriangularView::solve(), inverse(), computeInverse()
   */
  template <typename Rhs>
  inline Solve<PartialPivLU, Rhs> solve(const MatrixBase<Rhs>& b) const;
#endif

  /** \returns an estimate of the reciprocal condition number of the matrix of which \c *this is
      the LU decomposition.
    */
  inline RealScalar rcond() const {
    eigen_assert(m_isInitialized && "PartialPivLU is not initialized.");
    return internal::rcond_estimate_helper(m_l1_norm, *this);
  }

  /** \returns the inverse of the matrix of which *this is the LU decomposition.
   *
   * \warning The matrix being decomposed here is assumed to be invertible. If you need to check for
   *          invertibility, use class FullPivLU instead.
   *
   * \sa MatrixBase::inverse(), LU::inverse()
   */
  inline Inverse<PartialPivLU> inverse() const {
    eigen_assert(m_isInitialized && "PartialPivLU is not initialized.");
    return Inverse<PartialPivLU>(*this);
  }

  /** \returns the determinant of the matrix of which
   * *this is the LU decomposition. It has only linear complexity
   * (that is, O(n) where n is the dimension of the square matrix)
   * as the LU decomposition has already been computed.
   *
   * \note For fixed-size matrices of size up to 4, MatrixBase::determinant() offers
   *       optimized paths.
   *
   * \warning a determinant can be very big or small, so for matrices
   * of large enough dimension, there is a risk of overflow/underflow.
   * One way to work around that is to use logAbsDeterminant() and signDeterminant() instead.
   * Also, do not rely on the determinant being exactly zero for testing
   * singularity or rank-deficiency.
   *
   * \sa absDeterminant(), logAbsDeterminant(), signDeterminant(), MatrixBase::determinant()
   */
  Scalar determinant() const;

  /** \returns the absolute value of the determinant of the matrix of which
   * *this is the LU decomposition. It has only linear complexity
   * (that is, O(n) where n is the dimension of the square matrix)
   * as the LU decomposition has already been computed.
   *
   * \note This is only for square matrices.
   *
   * \warning a determinant can be very big or small, so for matrices
   * of large enough dimension, there is a risk of overflow/underflow.
   * One way to work around that is to use logAbsDeterminant() instead.
   * Also, do not rely on the determinant being exactly zero for testing
   * singularity or rank-deficiency.
   *
   * \sa determinant(), logAbsDeterminant(), signDeterminant(), MatrixBase::determinant()
   */
  RealScalar absDeterminant() const;

  /** \returns the natural log of the absolute value of the determinant of the matrix of which
   * *this is the LU decomposition. It has only linear complexity
   * (that is, O(n) where n is the dimension of the square matrix)
   * as the LU decomposition has already been computed.
   *
   * \note This is only for square matrices.
   *
   * \note This method is useful to work around the risk of overflow/underflow that's inherent
   * to determinant computation.
   *
   * \sa determinant(), absDeterminant(), signDeterminant(), MatrixBase::determinant()
   */
  RealScalar logAbsDeterminant() const;

  /** \returns the sign of the determinant of the matrix of which
   * *this is the LU decomposition. It has only linear complexity
   * (that is, O(n) where n is the dimension of the square matrix)
   * as the LU decomposition has already been computed.
   *
   * \note This is only for square matrices.
   *
   * \note This method is useful to work around the risk of overflow/underflow that's inherent
   * to determinant computation.
   *
   * \sa determinant(), absDeterminant(), logAbsDeterminant(), MatrixBase::determinant()
   */
  Scalar signDeterminant() const;

  MatrixType reconstructedMatrix() const;

  constexpr Index rows() const noexcept { return m_lu.rows(); }
  constexpr Index cols() const noexcept { return m_lu.cols(); }

#ifndef EIGEN_PARSED_BY_DOXYGEN
  template <typename RhsType, typename DstType>
  EIGEN_DEVICE_FUNC void _solve_impl(const RhsType& rhs, DstType& dst) const {
    /* The decomposition PA = LU can be rewritten as A = P^{-1} L U.
     * So we proceed as follows:
     * Step 1: compute c = Pb.
     * Step 2: replace c by the solution x to Lx = c.
     * Step 3: replace c by the solution x to Ux = c.
     */

    // Step 1. Two objects that own their storage share no memory unless they are one object, which the permutation
    // product permutes in place. Any other rhs can read the memory of dst, so P * rhs goes through a temporary.
    // Only a temporary on the heap is skipped: one of fixed maximum size is on the stack.
    using PermutedRhs = typename Product<PermutationType, RhsType, AliasFreeProduct>::PlainObject;
    constexpr bool SkipTemporary = std::is_base_of<PlainObjectBase<DstType>, DstType>::value &&
                                   std::is_base_of<PlainObjectBase<RhsType>, RhsType>::value &&
                                   int(PermutedRhs::MaxSizeAtCompileTime) == Dynamic;
    EIGEN_IF_CONSTEXPR (SkipTemporary) {
      dst.noalias() = permutationP() * rhs;
    } else {
      dst = permutationP() * rhs;
    }

    // Step 2
    m_lu.template triangularView<UnitLower>().solveInPlace(dst);

    // Step 3
    m_lu.template triangularView<Upper>().solveInPlace(dst);
  }

  template <bool Conjugate, typename RhsType, typename DstType>
  EIGEN_DEVICE_FUNC void _solve_impl_transposed(const RhsType& rhs, DstType& dst) const {
    /* The decomposition PA = LU can be rewritten as A^T = U^T L^T P.
     * So we proceed as follows:
     * Step 1: compute c as the solution to L^T c = b
     * Step 2: replace c by the solution x to U^T x = c.
     * Step 3: update  c = P^-1 c.
     */

    EIGEN_INTERNAL_ASSERT_SOLVER_RHS(m_lu, rhs, true);

    // Step 1
    dst = m_lu.template triangularView<Upper>().transpose().template conjugateIf<Conjugate>().solve(rhs);
    // Step 2
    m_lu.template triangularView<UnitLower>().transpose().template conjugateIf<Conjugate>().solveInPlace(dst);
    // Step 3
    dst = permutationP().transpose() * dst;
  }
#endif

 protected:
  EIGEN_STATIC_ASSERT_NON_INTEGER(Scalar)

  void compute();

  MatrixType m_lu;
  PermutationType m_p;
  TranspositionType m_rowsTranspositions;
  RealScalar m_l1_norm;
  signed char m_det_p;
  bool m_isInitialized;
};

template <typename MatrixType, typename PermutationIndex>
PartialPivLU<MatrixType, PermutationIndex>::PartialPivLU()
    : m_lu(), m_p(), m_rowsTranspositions(), m_l1_norm(0), m_det_p(0), m_isInitialized(false) {}

template <typename MatrixType, typename PermutationIndex>
PartialPivLU<MatrixType, PermutationIndex>::PartialPivLU(Index size)
    : m_lu(size, size), m_p(size), m_rowsTranspositions(size), m_l1_norm(0), m_det_p(0), m_isInitialized(false) {}

template <typename MatrixType, typename PermutationIndex>
template <typename InputType>
PartialPivLU<MatrixType, PermutationIndex>::PartialPivLU(const EigenBase<InputType>& matrix)
    : m_lu(matrix.rows(), matrix.cols()),
      m_p(matrix.rows()),
      m_rowsTranspositions(matrix.rows()),
      m_l1_norm(0),
      m_det_p(0),
      m_isInitialized(false) {
  compute(matrix.derived());
}

template <typename MatrixType, typename PermutationIndex>
template <typename InputType>
PartialPivLU<MatrixType, PermutationIndex>::PartialPivLU(EigenBase<InputType>& matrix)
    : m_lu(matrix.derived()),
      m_p(matrix.rows()),
      m_rowsTranspositions(matrix.rows()),
      m_l1_norm(0),
      m_det_p(0),
      m_isInitialized(false) {
  compute();
}

namespace internal {

/** \internal Step K of the unblocked LU of a small fixed-size square matrix, with every block extent known at compile
 * time. */
template <int K, int Size, bool Last = (K == Size - 1)>
struct unrolled_partial_lu_step {
  template <typename MatrixTypeRef, typename PivIndex>
  static EIGEN_STRONG_INLINE void run(MatrixTypeRef& lu, PivIndex* row_transpositions, PivIndex& nb_transpositions,
                                      Index& first_zero_pivot) {
    using Scalar = typename MatrixTypeRef::Scalar;
    using Scoring = scalar_score_coeff_op<Scalar>;
    using Score = typename Scoring::result_type;
    constexpr int Remaining = Size - K - 1;

    Index row_of_biggest_in_col;
    const Score biggest_in_corner =
        lu.col(K).template tail<Size - K>().unaryExpr(Scoring()).maxCoeff(&row_of_biggest_in_col);
    row_of_biggest_in_col += K;
    row_transpositions[K] = PivIndex(row_of_biggest_in_col);
    if (!numext::is_exactly_zero(biggest_in_corner)) {
      if (K != row_of_biggest_in_col) {
        lu.row(K).swap(lu.row(row_of_biggest_in_col));
        ++nb_transpositions;
      }
      lu.col(K).template tail<Remaining>() /= lu.coeff(K, K);
    } else if (first_zero_pivot == -1) {
      first_zero_pivot = K;
    }
    lu.template bottomRightCorner<Remaining, Remaining>().noalias() -=
        lu.col(K).template tail<Remaining>() * lu.row(K).template tail<Remaining>();
    unrolled_partial_lu_step<K + 1, Size>::run(lu, row_transpositions, nb_transpositions, first_zero_pivot);
  }
};

template <int K, int Size>
struct unrolled_partial_lu_step<K, Size, /*Last=*/true> {
  template <typename MatrixTypeRef, typename PivIndex>
  static EIGEN_STRONG_INLINE void run(MatrixTypeRef& lu, PivIndex* row_transpositions, PivIndex&,
                                      Index& first_zero_pivot) {
    using Scoring = scalar_score_coeff_op<typename MatrixTypeRef::Scalar>;
    row_transpositions[K] = PivIndex(K);
    if (numext::is_exactly_zero(Scoring()(lu.coeff(K, K))) && first_zero_pivot == -1) first_zero_pivot = K;
  }
};

/** \internal Runs the unrolled LU when Unroll is set; returns whether it did. */
template <bool Unroll, int Size>
struct unrolled_partial_lu {
  template <typename MatrixTypeRef, typename PivIndex>
  static EIGEN_STRONG_INLINE bool run(MatrixTypeRef&, PivIndex*, PivIndex&, Index&) {
    return false;
  }
};

template <int Size>
struct unrolled_partial_lu<true, Size> {
  template <typename MatrixTypeRef, typename PivIndex>
  static EIGEN_STRONG_INLINE bool run(MatrixTypeRef& lu, PivIndex* row_transpositions, PivIndex& nb_transpositions,
                                      Index& first_zero_pivot) {
    nb_transpositions = 0;
    first_zero_pivot = -1;
    unrolled_partial_lu_step<0, Size>::run(lu, row_transpositions, nb_transpositions, first_zero_pivot);
    return true;
  }
};

// Whether lu_panel_kernel can use Score::packetOp(): it returns a packet of real scores, for complex Scalar the one of
// scalar_score_coeff_op<std::complex>.
template <typename Scalar, typename Score, typename = void>
struct lu_panel_score_access
    : bool_constant<functor_traits<Score>::PacketAccess && std::is_same<typename Score::result_type, Scalar>::value> {};
template <typename Scalar, typename Score>
struct lu_panel_score_access<Scalar, Score, typename Score::Score_is_norm1>
    : bool_constant<packet_traits<typename Score::result_type>::HasAbs> {};

// LU with partial pivoting of a column-major panel. Steps are taken in groups of G = GroupSize columns k .. k + G - 1:
//   step k + n - 1 updates column k + n alone, by columns k .. k + n - 1, and
//   the whole group then updates all later columns.
// The loop that updates the next column also divides the pivot column and finds the next pivot, so each step reads the
// panel once. Scalar and packet steps round alike, so that equal rows stay equal and cancel exactly.
//
// The loops over rows are compiled for each number n of columns. Columns<n>() passes n as the pack L = 0 .. n - 1:
// {f(L)...} lists f(0), ..., f(n - 1), and (f(L), ...) evaluates them in this order.
template <typename Scalar, typename PivIndex, typename Score = scalar_score_coeff_op<Scalar>>
struct lu_panel_kernel {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Packet = typename packet_traits<Scalar>::type;
  using RealPacket = typename real_view<Packet>::type;
  static constexpr Index PacketSize = unpacket_traits<Packet>::size;
  static constexpr bool IsComplex = NumTraits<Scalar>::IsComplex;
  static constexpr int GroupSize = 4;
  template <int N>
  using Columns = std::make_integer_sequence<int, N>;
  // Rows between two reductions of the largest coefficient.
  static constexpr Index SearchRows = 32 * PacketSize;

  Scalar* data;
  Index rows;
  Index cols;
  Index stride;

  Scalar* col(Index j) const { return data + j * stride; }

  Index find_pivot(Index j) const {
    Index row;
    Map<const Matrix<Scalar, Dynamic, 1>>(col(j) + j, rows - j).unaryExpr(Score()).maxCoeff(&row);
    return j + row;
  }

  // A factor u for sub_product(), from a packet with u in every coefficient. Complex packets take Re u and, in
  // alternating lanes, Im u and -Im u.
  struct Factor {
    RealPacket re, im;
    Factor() = default;
    EIGEN_ALWAYS_INLINE explicit Factor(const Packet& u) {
      if constexpr (IsComplex) {
        RealPacket v(u.v), flip(pcplxflip(u).v), even = peven_mask(v);
        re = pselect(even, v, flip);
        im = pselect(even, flip, pnegate(v));
      } else {
        re = im = u;
      }
    }
  };
  static EIGEN_ALWAYS_INLINE Factor packet_factor(const Factor& u) { return u; }
  static EIGEN_ALWAYS_INLINE Factor packet_factor(const Scalar& u) { return Factor(pset1<Packet>(u)); }

  // c - x * u for packets and scalars. The complex product is spelled out in real operations, because the order in
  // which pmadd() rounds the four products of a complex packet depends on the architecture.
  static EIGEN_ALWAYS_INLINE Packet sub_product(const Packet& x, const Factor& u, const Packet& c) {
    if constexpr (IsComplex) {
      return Packet(pmadd(RealPacket(pcplxflip(x).v), u.im, pnmadd(RealPacket(x.v), u.re, RealPacket(c.v))));
    } else {
      return pnmadd(x, u.re, c);
    }
  }
  static EIGEN_ALWAYS_INLINE Scalar sub_product(const Scalar& x, const Scalar& u, const Scalar& c) {
    return pnmadd(x, u, c);
  }

  // Single coefficients. Complex ones stay in packets, with the coefficient in every lane, because compilers handle
  // pairs of real scalars badly and reloading a factor that was just stored is slow.
  using Single = std::conditional_t<IsComplex, Packet, Scalar>;
  using SingleFactor = std::conditional_t<IsComplex, Factor, Scalar>;

  // x / pivot for real x and pivot from inverse = 1 / pivot: the quotient q = x * inverse plus (x - q * pivot) *
  // inverse, which makes x / x = 1. Then a multiple of another row cancels as exactly as with a division.
  template <typename T>
  static EIGEN_ALWAYS_INLINE T divide(const T& x, const T& pivot, const T& inverse) {
    T q = pmul(x, inverse);
    return pmadd(pnmadd(q, pivot, x), inverse, q);
  }

  // Divides by a pivot p. For complex p, x / p = x conj(w) / (p conj(w)), where w is p times a power of two with |w|
  // near 1 / sqrt(|p|), so that p conj(w) and its reciprocal are normal for all p. For x = p, the two products in Im(x
  // conj(w)) are equal and cancel, so that x / x = 1 here too, if each is rounded: the barriers keep the compiler from
  // contracting them.
  struct Reciprocal {
    Scalar pivot, inverse;
    explicit Reciprocal(const Scalar& p) : pivot(p), inverse(Scalar(1) / p) {}
  };
  struct Divider {
    Packet w;
    RealPacket pivot, inverse;
    EIGEN_ALWAYS_INLINE explicit Divider(const Reciprocal& r)
        : w(pset1<Packet>(r.pivot)), pivot(w), inverse(pset1<Packet>(r.inverse)) {}
    explicit Divider(const Scalar& p) {
      int exponent = 0;
      RealScalar re = numext::real(p), im = numext::imag(p);
      EIGEN_USING_STD(frexp)
      EIGEN_USING_STD(ldexp)
      frexp(numext::maxi(numext::abs(re), numext::abs(im)), &exponent);
      // 0 for |p| = 1, so that dividing by 1 is exact.
      --exponent;
      int shift = -exponent - exponent / 2;
      w = pset1<Packet>(Scalar(ldexp(re, shift), ldexp(im, shift)));
      pivot = real_part(pset1<Packet>(p));
      inverse = pset1<RealPacket>(RealScalar(1) / pfirst(pivot));
    }
    // Re(x conj(w)) in both lanes of a coefficient.
    EIGEN_ALWAYS_INLINE RealPacket real_part(const Packet& x) const {
      RealPacket t = pmul(RealPacket(x.v), RealPacket(w.v));
      pbarrier(t);
      return padd(t, RealPacket(pcplxflip(Packet(t)).v));
    }
    EIGEN_ALWAYS_INLINE Packet operator()(const Packet& x) const {
      if constexpr (IsComplex) {
        RealPacket re = real_part(x), t = pmul(RealPacket(x.v), RealPacket(pcplxflip(w).v));
        pbarrier(t);
        RealPacket im = psub(t, RealPacket(pcplxflip(Packet(t)).v));
        return Packet(divide(RealPacket(pselect(peven_mask(re), re, im)), pivot, inverse));
      } else {
        return divide(x, pivot, inverse);
      }
    }
  };

  // Two real constants fit in registers. The packets for complex pivots are set up once per step.
  using Divisor = std::conditional_t<IsComplex, const Divider&, Reciprocal>;

  // Solves with the unit lower triangle of columns [k, k + n) for the first coefficients of column j.
  void solve(Index k, int n, Index j, SingleFactor (&u)[GroupSize]) const {
    for (int i = 0; i < GroupSize && i < n; ++i) {
      Single s = pset1<Single>(col(j)[k + i]);
      for (int l = 0; l < i; ++l) s = sub_product(pset1<Single>(col(k + l)[k + i]), u[l], s);
      col(j)[k + i] = pfirst(s);
      u[i] = SingleFactor(s);
    }
  }

  // col(j) -= sum_L col(k + L) * u[L] below the rows of the group.
  template <int... L>
  EIGEN_DONT_INLINE void update(Index k, Index j, const SingleFactor (&u)[GroupSize],
                                std::integer_sequence<int, L...>) const {
    const Scalar* x[] = {col(k + L)...};
    Factor packet_u[] = {packet_factor(u[L])...};
    Scalar* y = col(j);
    Index i = k + GroupSize;
    for (; i <= rows - PacketSize; i += PacketSize) {
      Packet p = ploadu<Packet>(y + i);
      ((p = sub_product(ploadu<Packet>(x[L] + i), packet_u[L], p)), ...);
      pstoreu(y + i, p);
    }
    for (; i < rows; ++i) {
      Single s = pset1<Single>(y[i]);
      ((s = sub_product(pset1<Single>(x[L][i]), u[L], s)), ...);
      y[i] = pfirst(s);
    }
  }

  // Step k + n - 1 of a group. With last = k + n - 1 and j = k + n, solves for u = col(j)[k .. last] and then, below
  // row `last`:
  //   col(last) /= pivot,  col(j) -= sum_L col(k + L) * u[L].
  // Returns the row of the largest score in col(j).
  template <int... L>
  EIGEN_DONT_INLINE Index update_next(Index k, Divisor divisor, SingleFactor (&u)[GroupSize],
                                      std::integer_sequence<int, L...>) const {
    constexpr int n = sizeof...(L);
    solve(k, n, k + n, u);
    const Scalar* x[] = {col(k + L)...};
    Factor packet_u[] = {packet_factor(u[L])...};
    Divider divider(divisor);
    Scalar *last = col(k + n - 1), *y = col(k + n);
    // Returns the scores of col(j) in the packet at row i.
    auto update_packet = [&](Index i) {
      Packet xi[] = {ploadu<Packet>(x[L] + i)...};
      xi[n - 1] = divider(xi[n - 1]);
      Packet p = ploadu<Packet>(y + i);
      ((p = sub_product(xi[L], packet_u[L], p)), ...);
      pstoreu(last + i, xi[n - 1]);
      pstoreu(y + i, p);
      return Score().packetOp(p);
    };

    // The largest coefficient of the packets lies in [found, found + SearchRows).
    Index i = k + n, found = i;
    RealScalar biggest(-1);
    while (i <= rows - PacketSize) {
      Index begin = i, end = numext::mini(rows - PacketSize + 1, i + SearchRows);
      RealPacket max0 = pset1<RealPacket>(RealScalar(0)), max1 = max0;
      for (; i < end - PacketSize; i += 2 * PacketSize) {
        max0 = pmax(max0, update_packet(i));
        max1 = pmax(max1, update_packet(i + PacketSize));
      }
      if (i < end) {
        max0 = pmax(max0, update_packet(i));
        i += PacketSize;
      }
      RealScalar block_max = predux_max(pmax(max0, max1));
      if (block_max > biggest) {
        biggest = block_max;
        found = begin;
      }
    }
    Index tail = i;
    for (; i < rows; ++i) {
      Single xi[] = {pset1<Single>(x[L][i])...};
      if constexpr (IsComplex) {
        xi[n - 1] = divider(xi[n - 1]);
      } else {
        xi[n - 1] = divide(xi[n - 1], divisor.pivot, divisor.inverse);
      }
      Single p = pset1<Single>(y[i]);
      ((p = sub_product(xi[L], u[L], p)), ...);
      last[i] = pfirst(xi[n - 1]);
      Scalar s = y[i] = pfirst(p);
      if (Score()(s) > biggest) {
        biggest = Score()(s);
        found = i;
      }
    }
    if (!(biggest > RealScalar(0))) {
      // Only zeros, or a NaN that the packets have hidden.
      for (Index row = k + n; row < rows; ++row)
        if (!numext::is_exactly_zero(y[row])) return row;
      return k + n;
    }
    for (Index row = found; row < tail; ++row)
      if (numext::equal_strict(Score()(y[row]), biggest)) return row;
    return found;
  }

  // update_next() for a run-time n = 1 .. GroupSize: calls the one compiled for n columns.
  template <int... L>
  EIGEN_ALWAYS_INLINE Index update_next_n(Index k, int n, Divisor divisor, SingleFactor (&u)[GroupSize],
                                          std::integer_sequence<int, L...>) const {
    Index pivot_row = -1;
    ((pivot_row = n == L + 1 ? update_next(k, divisor, u, Columns<L + 1>()) : pivot_row), ...);
    return pivot_row;
  }

  // As generic_partial_lu_impl::unblocked_lu().
  Index run(PivIndex* row_transpositions, PivIndex& nb_transpositions) const {
    Index size = numext::mini(rows, cols), first_zero_pivot = -1, pivot_row = find_pivot(0);
    nb_transpositions = 0;
    for (Index k = 0; k < size; k += GroupSize) {
      Index end = numext::mini(k + GroupSize, size);
      SingleFactor u[GroupSize] = {};
      for (Index step = k; step < end; ++step) {
        Index next = step + 1;
        row_transpositions[step] = PivIndex(step);
        Scalar pivot = col(step)[pivot_row];
        if (numext::is_exactly_zero(pivot)) {
          if (first_zero_pivot == -1) first_zero_pivot = step;
          pivot = Scalar(1);
        } else {
          if (pivot_row != step) {
            row_transpositions[step] = PivIndex(pivot_row);
            ++nb_transpositions;
            for (Index j = 0; j < cols; ++j) numext::swap(col(j)[step], col(j)[pivot_row]);
          }
          if (!IsComplex && !has_safe_reciprocal(pivot)) {
            Map<Matrix<Scalar, Dynamic, 1>>(col(step) + step + 1, rows - step - 1) /= pivot;
            pivot = Scalar(1);
          }
        }
        if (next < rows && next < cols) {
          std::conditional_t<IsComplex, Divider, Reciprocal> divisor(pivot);
          pivot_row = update_next_n(k, int(next - k), divisor, u, Columns<GroupSize>());
        } else if (next < rows) {
          Map<Matrix<Scalar, Dynamic, 1>>(col(step) + next, rows - next) /= pivot;
        }
      }
      // A group that ends above the last row has GroupSize columns if columns follow, and update_next() has updated the
      // first of them.
      if (end < rows) {
        for (Index j = end + 1; j < cols; ++j) {
          solve(k, GroupSize, j, u);
          update(k, j, u, Columns<GroupSize>());
        }
      } else {
        for (Index j = end; j < cols; ++j) solve(k, int(end - k), j, u);
      }
    }
    return first_zero_pivot;
  }
};

/** \internal This is the blocked version of unblocked_lu() */
template <typename Scalar, int StorageOrder, typename PivIndex, int SizeAtCompileTime = Dynamic>
struct generic_partial_lu_impl {
  static constexpr int UnBlockedBound = 16;
  static constexpr bool UnBlockedAtCompileTime = SizeAtCompileTime != Dynamic && SizeAtCompileTime <= UnBlockedBound;
  static constexpr int ActualSizeAtCompileTime = UnBlockedAtCompileTime ? SizeAtCompileTime : Dynamic;
  // Unrolling gives the pivot search, scaling and update of every step compile-time extents; runtime-sized blocks'
  // vectorized loops cost more than their arithmetic (1.5-4.6x for 3x3 to 6x6 double, gcc and clang, AVX2). At 16,
  // gcc's unrolled code is slower than the loop.
  static constexpr int UnrolledBound = 12;
  static constexpr bool UnrolledAtCompileTime = UnBlockedAtCompileTime && SizeAtCompileTime <= UnrolledBound;
  static constexpr bool UsePanelKernel = StorageOrder == ColMajor && !UnBlockedAtCompileTime &&
                                         !NumTraits<Scalar>::IsInteger && packet_traits<Scalar>::Vectorizable &&
                                         packet_traits<Scalar>::HasSub && packet_traits<Scalar>::HasMul &&
                                         packet_traits<typename NumTraits<Scalar>::Real>::HasMax &&
                                         lu_panel_score_access<Scalar, scalar_score_coeff_op<Scalar>>::value;
  // Remaining rows and columns at compile-time:
  static constexpr int RRows = SizeAtCompileTime == 2 ? 1 : Dynamic;
  static constexpr int RCols = SizeAtCompileTime == 2 ? 1 : Dynamic;
  using MatrixType = Matrix<Scalar, ActualSizeAtCompileTime, ActualSizeAtCompileTime, StorageOrder>;
  using MatrixTypeRef = Ref<MatrixType>;
  using BlockType = Ref<Matrix<Scalar, Dynamic, Dynamic, StorageOrder>>;
  using RealScalar = typename MatrixType::RealScalar;

  static void apply_row_transpositions(BlockType& matrix, Index first, Index count, const PivIndex* transpositions) {
    EIGEN_IF_CONSTEXPR (StorageOrder == ColMajor) {
      // Keep the pivot rows of one column in cache, even when the outer stride maps every column to the same set.
      for (Index j = 0; j < matrix.cols(); ++j)
        for (Index i = first; i < first + count; ++i)
          numext::swap(matrix.coeffRef(i, j), matrix.coeffRef(transpositions[i], j));
    } else {
      for (Index i = first; i < first + count; ++i) matrix.row(i).swap(matrix.row(transpositions[i]));
    }
  }

  /** \internal performs the LU decomposition in-place of the matrix \a lu
   * using an unblocked algorithm.
   *
   * In addition, this function returns the row transpositions in the
   * vector \a row_transpositions which must have a size equal to the number
   * of columns of the matrix \a lu, and an integer \a nb_transpositions
   * which returns the actual number of transpositions.
   *
   * \returns The index of the first pivot which is exactly zero if any, or a negative number otherwise.
   */
  static Index unblocked_lu(MatrixTypeRef& lu, PivIndex* row_transpositions, PivIndex& nb_transpositions) {
    using Scoring = scalar_score_coeff_op<Scalar>;
    using Score = typename Scoring::result_type;
    {
      Index first_zero_pivot;
      if (unrolled_partial_lu<UnrolledAtCompileTime, SizeAtCompileTime>::run(lu, row_transpositions, nb_transpositions,
                                                                             first_zero_pivot))
        return first_zero_pivot;
    }
    if constexpr (UsePanelKernel) {
      lu_panel_kernel<Scalar, PivIndex> kernel{lu.data(), lu.rows(), lu.cols(), lu.outerStride()};
      return kernel.run(row_transpositions, nb_transpositions);
    }
    const Index rows = lu.rows();
    const Index cols = lu.cols();
    const Index size = (std::min)(rows, cols);
    // For small compile-time matrices and square runtime matrices it is worth processing the last row separately:
    //  speedup: +100% for 2x2, +10% for others.
    const bool process_last_row_separately = UnBlockedAtCompileTime || rows == cols;
    const Index endk = process_last_row_separately ? size - 1 : size;
    nb_transpositions = 0;
    Index first_zero_pivot = -1;
    for (Index k = 0; k < endk; ++k) {
      int rrows = internal::convert_index<int>(rows - k - 1);
      int rcols = internal::convert_index<int>(cols - k - 1);

      Index row_of_biggest_in_col;
      Score biggest_in_corner = lu.col(k).tail(rows - k).unaryExpr(Scoring()).maxCoeff(&row_of_biggest_in_col);
      row_of_biggest_in_col += k;

      row_transpositions[k] = PivIndex(row_of_biggest_in_col);

      if (!numext::is_exactly_zero(biggest_in_corner)) {
        if (k != row_of_biggest_in_col) {
          lu.row(k).swap(lu.row(row_of_biggest_in_col));
          ++nb_transpositions;
        }

        lu.col(k).tail(fix<RRows>(rrows)) /= lu.coeff(k, k);
      } else if (first_zero_pivot == -1) {
        // the pivot is exactly zero, we record the index of the first pivot which is exactly 0,
        // and continue the factorization such we still have P A = L U
        first_zero_pivot = k;
      }

      // Skip the trailing update for rectangular panels with no remaining columns.
      if (rrows > 0 && rcols > 0)
        lu.bottomRightCorner(fix<RRows>(rrows), fix<RCols>(rcols)).noalias() -=
            lu.col(k).tail(fix<RRows>(rrows)) * lu.row(k).tail(fix<RCols>(rcols));
    }

    // special handling of the last entry
    if (process_last_row_separately) {
      Index k = endk;
      row_transpositions[k] = PivIndex(k);
      if (numext::is_exactly_zero(Scoring()(lu(k, k))) && first_zero_pivot == -1) first_zero_pivot = k;
    }

    return first_zero_pivot;
  }

  /** \internal performs the LU decomposition in-place of the matrix represented
   * by the variables \a rows, \a cols, \a lu_data, and \a lu_stride using a
   * recursive, blocked algorithm.
   *
   * In addition, this function returns the row transpositions in the
   * vector \a row_transpositions which must have a size equal to the number
   * of columns of the matrix \a lu, and an integer \a nb_transpositions
   * which returns the actual number of transpositions.
   *
   * \returns The index of the first pivot which is exactly zero if any, or a negative number otherwise.
   *
   * \note This very low level interface using pointers, etc. is to:
   *   1 - reduce the number of instantiations to the strict minimum
   *   2 - avoid infinite recursion of the instantiations with Block<Block<Block<...> > >
   */
  static Index blocked_lu(Index rows, Index cols, Scalar* lu_data, Index luStride, PivIndex* row_transpositions,
                          PivIndex& nb_transpositions, Index maxBlockSize = 256) {
    MatrixTypeRef lu = MatrixType::Map(lu_data, rows, cols, OuterStride<>(luStride));

    const Index size = (std::min)(rows, cols);

    // if the matrix is too small, no blocking:
    EIGEN_IF_CONSTEXPR (UnBlockedAtCompileTime) {
      return unblocked_lu(lu, row_transpositions, nb_transpositions);
    } else if (size <= UnBlockedBound) {
      return unblocked_lu(lu, row_transpositions, nb_transpositions);
    }

    // automatically adjust the number of subdivisions to the size
    // of the matrix so that there is enough sub blocks:
    Index blockSize;
    {
      blockSize = size / 8;
      blockSize = (blockSize / 16) * 16;
      blockSize = (std::min)((std::max)(blockSize, Index(8)), maxBlockSize);
    }

    nb_transpositions = 0;
    Index first_zero_pivot = -1;
    for (Index k = 0; k < size; k += blockSize) {
      Index bs = (std::min)(size - k, blockSize);  // actual size of the block
      Index trows = rows - k - bs;                 // trailing rows
      Index tsize = cols - k - bs;                 // trailing columns

      // partition the matrix:
      //                          A00 | A01 | A02
      // lu  = A_0 | A_1 | A_2 =  A10 | A11 | A12
      //                          A20 | A21 | A22
      BlockType A_2 = lu.block(0, k + bs, rows, tsize);
      BlockType A11 = lu.block(k, k, bs, bs);
      BlockType A12 = lu.block(k, k + bs, bs, tsize);
      BlockType A21 = lu.block(k + bs, k, trows, bs);
      BlockType A22 = lu.block(k + bs, k + bs, trows, tsize);

      PivIndex nb_transpositions_in_panel;
      // recursively call the blocked LU algorithm on [A11^T A21^T]^T
      // with a very small blocking size:
      Index ret = blocked_lu(trows + bs, bs, &lu.coeffRef(k, k), luStride, row_transpositions + k,
                             nb_transpositions_in_panel, 16);
      if (ret >= 0 && first_zero_pivot == -1) first_zero_pivot = k + ret;

      nb_transpositions += nb_transpositions_in_panel;
      // update permutations and apply them to A_0
      if (k > 0) {
        BlockType A_0 = lu.block(0, 0, rows, k);
        for (Index i = k; i < k + bs; ++i) row_transpositions[i] += internal::convert_index<PivIndex>(k);
        apply_row_transpositions(A_0, k, bs, row_transpositions);
      }

      if (tsize) {
        // apply permutations to A_2
        apply_row_transpositions(A_2, k, bs, row_transpositions);

        // A12 = A11^-1 A12
        A11.template triangularView<UnitLower>().solveInPlace(A12);

        A22.noalias() -= A21 * A12;
      }
    }
    return first_zero_pivot;
  }
};

template <typename Scalar, int StorageOrder, typename PivIndex, int SizeAtCompileTime = Dynamic>
struct partial_lu_impl : generic_partial_lu_impl<Scalar, StorageOrder, PivIndex, SizeAtCompileTime> {};

/** \internal performs the LU decomposition with partial pivoting in-place.
 */
template <typename MatrixType, typename TranspositionType>
void partial_lu_inplace(MatrixType& lu, TranspositionType& row_transpositions,
                        typename TranspositionType::StorageIndex& nb_transpositions) {
  // Special-case of zero matrix.
  if (lu.rows() == 0 || lu.cols() == 0) {
    nb_transpositions = 0;
    return;
  }
  EIGEN_INTERNAL_ASSERT_SIZE_MATCHES_COLS(row_transpositions.indices(), lu);
  eigen_assert(row_transpositions.size() < 2 ||
               (&row_transpositions.coeffRef(1) - &row_transpositions.coeffRef(0)) == 1);

  if (EIGEN_PREDICT_FALSE(MatrixType::InnerStrideAtCompileTime != 1 && lu.innerStride() != 1)) {
    // blocked_lu addresses the matrix by pointer and outer stride only: factor a contiguous copy.
    typename plain_matrix_type<MatrixType>::type contiguous = lu;
    partial_lu_inplace(contiguous, row_transpositions, nb_transpositions);
    lu = contiguous;
    return;
  }

  partial_lu_impl<typename MatrixType::Scalar, MatrixType::Flags & RowMajorBit ? RowMajor : ColMajor,
                  typename TranspositionType::StorageIndex,
                  internal::min_size_prefer_fixed(MatrixType::RowsAtCompileTime, MatrixType::ColsAtCompileTime)>::
      blocked_lu(lu.rows(), lu.cols(), &lu.coeffRef(0, 0), lu.outerStride(), &row_transpositions.coeffRef(0),
                 nb_transpositions);
}

/** \internal returns the determinant computed from an in-place partial-pivoting
 * LU decomposition of \a m without constructing a PartialPivLU object.
 */
template <typename Derived>
typename traits<Derived>::Scalar partial_lu_determinant(const Derived& m) {
  using Scalar = typename traits<Derived>::Scalar;
  if (m.rows() == 0) return Scalar(1);
  EIGEN_STATIC_ASSERT_NON_INTEGER(Scalar)

  using PlainObject = typename plain_matrix_type<Derived>::type;
  using TranspositionType =
      Transpositions<PlainObject::RowsAtCompileTime, PlainObject::MaxRowsAtCompileTime, DefaultPermutationIndex>;

  eigen_assert(m.rows() < NumTraits<DefaultPermutationIndex>::highest());
  PlainObject lu(m);

  TranspositionType row_transpositions(lu.rows());
  typename TranspositionType::StorageIndex nb_transpositions;
  partial_lu_inplace(lu, row_transpositions, nb_transpositions);

  scaled_product<Scalar> det = scaled_prod(lu.diagonal());
  det.multiply(Scalar((nb_transpositions % 2) ? -1 : 1));
  return det.value();
}

}  // end namespace internal

template <typename MatrixType, typename PermutationIndex>
void PartialPivLU<MatrixType, PermutationIndex>::compute() {
  eigen_assert(m_lu.rows() < NumTraits<PermutationIndex>::highest());

  if (m_lu.cols() > 0)
    m_l1_norm = m_lu.cwiseAbs().colwise().sum().maxCoeff();
  else
    m_l1_norm = RealScalar(0);

  EIGEN_INTERNAL_ASSERT_SQUARE_MSG(m_lu, "PartialPivLU is only for square (and moreover invertible) matrices");
  const Index size = m_lu.rows();

  m_rowsTranspositions.resize(size);

  typename TranspositionType::StorageIndex nb_transpositions;
  internal::partial_lu_inplace(m_lu, m_rowsTranspositions, nb_transpositions);
  m_det_p = (nb_transpositions % 2) ? -1 : 1;

  m_p = m_rowsTranspositions;

  m_isInitialized = true;
}

template <typename MatrixType, typename PermutationIndex>
typename PartialPivLU<MatrixType, PermutationIndex>::Scalar PartialPivLU<MatrixType, PermutationIndex>::determinant()
    const {
  eigen_assert(m_isInitialized && "PartialPivLU is not initialized.");
  internal::scaled_product<Scalar> det = internal::scaled_prod(m_lu.diagonal());
  det.multiply(Scalar(m_det_p));
  return det.value();
}

template <typename MatrixType, typename PermutationIndex>
typename PartialPivLU<MatrixType, PermutationIndex>::RealScalar
PartialPivLU<MatrixType, PermutationIndex>::absDeterminant() const {
  eigen_assert(m_isInitialized && "PartialPivLU is not initialized.");
  return internal::scaled_prod(m_lu.diagonal()).abs();
}

template <typename MatrixType, typename PermutationIndex>
typename PartialPivLU<MatrixType, PermutationIndex>::RealScalar
PartialPivLU<MatrixType, PermutationIndex>::logAbsDeterminant() const {
  eigen_assert(m_isInitialized && "PartialPivLU is not initialized.");
  return internal::log_abs_prod(m_lu.diagonal());
}

template <typename MatrixType, typename PermutationIndex>
typename PartialPivLU<MatrixType, PermutationIndex>::Scalar
PartialPivLU<MatrixType, PermutationIndex>::signDeterminant() const {
  eigen_assert(m_isInitialized && "PartialPivLU is not initialized.");
  return Scalar(m_det_p) * m_lu.diagonal().array().sign().prod();
}

/** \returns the matrix represented by the decomposition,
 * i.e., it returns the product: P^{-1} L U.
 * This function is provided for debug purpose. */
template <typename MatrixType, typename PermutationIndex>
MatrixType PartialPivLU<MatrixType, PermutationIndex>::reconstructedMatrix() const {
  eigen_assert(m_isInitialized && "LU is not initialized.");
  // LU
  MatrixType res = m_lu.template triangularView<UnitLower>().toDenseMatrix() * m_lu.template triangularView<Upper>();

  // P^{-1}(LU)
  res = m_p.inverse() * res;

  return res;
}

/***** Implementation details *****************************************************/

namespace internal {

/***** Implementation of inverse() *****************************************************/
template <typename DstXprType, typename MatrixType, typename PermutationIndex>
struct Assignment<
    DstXprType, Inverse<PartialPivLU<MatrixType, PermutationIndex>>,
    internal::assign_op<typename DstXprType::Scalar, typename PartialPivLU<MatrixType, PermutationIndex>::Scalar>,
    Dense2Dense> {
  using LuType = PartialPivLU<MatrixType, PermutationIndex>;
  using SrcXprType = Inverse<LuType>;
  static void run(DstXprType& dst, const SrcXprType& src,
                  const internal::assign_op<typename DstXprType::Scalar, typename LuType::Scalar>&) {
    dst = src.nestedExpression().solve(MatrixType::Identity(src.rows(), src.cols()));
  }
};
}  // end namespace internal

/******** MatrixBase methods *******/

/** \lu_module
 *
 * \return the partial-pivoting LU decomposition of \c *this.
 *
 * \sa class PartialPivLU
 */
template <typename Derived>
template <typename PermutationIndex>
inline PartialPivLU<typename MatrixBase<Derived>::PlainObject, PermutationIndex> MatrixBase<Derived>::partialPivLu()
    const {
  return PartialPivLU<PlainObject, PermutationIndex>(eval());
}

/** \lu_module
 *
 * Synonym of partialPivLu().
 *
 * \return the partial-pivoting LU decomposition of \c *this.
 *
 * \sa class PartialPivLU
 */
template <typename Derived>
template <typename PermutationIndex>
inline PartialPivLU<typename MatrixBase<Derived>::PlainObject, PermutationIndex> MatrixBase<Derived>::lu() const {
  return PartialPivLU<PlainObject, PermutationIndex>(eval());
}

}  // end namespace Eigen

#endif  // EIGEN_PARTIALLU_H
