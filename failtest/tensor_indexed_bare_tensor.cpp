// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0
#include <contrib/Eigen/Tensor>

int main() {
  using namespace Eigen::tensor_indices;
  Eigen::Tensor<float, 2> a(3, 3), r(3, 3);
  a.setConstant(1);
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  r(j, i) = a;
#else
  r(j, i) = a(i, j);
#endif
  return r(0, 0) != 1;
}
