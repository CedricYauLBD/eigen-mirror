// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0
#include <contrib/Eigen/Tensor>

int main() {
  using namespace Eigen::tensor_indices;
  Eigen::Tensor<float, 1> a(3), b(3), c(3), r(3);
  a.setConstant(1);
  b.setConstant(1);
  c.setConstant(1);
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  r(i) = a(i) * b(i) * c(i);
#else
  r(j) = a(i) * b(i) * c(j);
#endif
  return r(0) != 3;
}
