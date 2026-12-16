// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_TENSOR_OVERFLOW_TEST_HELPERS_H
#define EIGEN_TENSOR_OVERFLOW_TEST_HELPERS_H

#include "exception_test_helpers.h"

#include <Eigen/Tensor>

#ifdef EIGEN_EXCEPTIONS
namespace Eigen {

// Whether constructing the evaluator of `expr` throws std::bad_alloc, as it must when an output extent or the
// number of output coefficients does not fit the index type. Only the constructor runs: no coefficient is read, so
// the operands may be TensorMaps over a single dummy coefficient.
template <typename Expr>
bool evaluator_rejects_extents(const Expr& expr) {
  return throws_bad_alloc([&] {
    TensorEvaluator<const Expr, DefaultDevice> evaluator(expr, DefaultDevice());
    EIGEN_UNUSED_VARIABLE(evaluator);
  });
}

}  // namespace Eigen
#endif

#endif  // EIGEN_TENSOR_OVERFLOW_TEST_HELPERS_H
