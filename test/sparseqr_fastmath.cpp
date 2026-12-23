// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "sparse.h"
#include <Eigen/SparseQR>

// Column norms near both ends of the range. Fast-math turns a division into a multiplication by the reciprocal, which
// overflows for a subnormal divisor, and folds comparisons with highest().
template <typename Scalar>
void sparseqr_extreme_columns_fastmath() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Dense = Matrix<Scalar, Dynamic, Dynamic>;
  using Solver = SparseQR<SparseMatrix<Scalar>, NaturalOrdering<int>>;
  const RealScalar tiny = (std::numeric_limits<RealScalar>::min)();
  const RealScalar huge = (std::numeric_limits<RealScalar>::max)();

  // A subnormal column is negligible beside an ordinary one.
  Dense a = Dense::Zero(4, 2);
  a(0, 0) = Scalar(1);
  a.col(1).setConstant(Scalar(tiny / RealScalar(64)));
  const Solver negligible(a.sparseView());
  VERIFY_IS_EQUAL(negligible.info(), Success);
  VERIFY_IS_EQUAL(negligible.rank(), 1);

  // A multiple of the identity has full rank.
  for (RealScalar scale : {tiny * RealScalar(16), RealScalar(1), huge / RealScalar(16)}) {
    const Solver full(Dense(Dense::Identity(3, 3) * Scalar(scale)).sparseView());
    VERIFY_IS_EQUAL(full.info(), Success);
    VERIFY_IS_EQUAL(full.rank(), 3);
  }
}

EIGEN_DECLARE_TEST(sparseqr_fastmath) {
  CALL_SUBTEST_1(sparseqr_extreme_columns_fastmath<float>());
  CALL_SUBTEST_1(sparseqr_extreme_columns_fastmath<double>());
  CALL_SUBTEST_1(sparseqr_extreme_columns_fastmath<std::complex<double>>());
}
