// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"

#include <Eigen/Tensor>

#ifndef EIGEN_NO_DEBUG
#error This test requires EIGEN_NO_DEBUG.
#endif

EIGEN_DECLARE_TEST(tensor_size_overflow_no_debug) {
#ifdef EIGEN_EXCEPTIONS
  const auto throws_bad_alloc = [](auto operation) {
    try {
      operation();
    } catch (const std::bad_alloc&) {
      return true;
    }
    return false;
  };

  using TensorType = Tensor<float, 2, ColMajor, unsigned>;
  // Unchecked unsigned multiplication would wrap to two coefficients.
  const unsigned extent = (std::numeric_limits<unsigned>::max)() / 2 + 2;
  VERIFY(throws_bad_alloc([&] { TensorType tensor(extent, 2); }));
  TensorType tensor(1, 1);
  VERIFY(throws_bad_alloc([&] { tensor.resize(extent, 2); }));
#endif
}
