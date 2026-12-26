// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0
#include <contrib/Eigen/Tensor>

int main() {
  using namespace Eigen::tensor_indices;
  Eigen::Tensor<float, 3> a(5, 3, 2), r(5, 3, 2);
  a.setConstant(1);
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  r(i, j, k, l) = a(i, j, k, l);
#else
  r(i, j, k) = a(i, j, k);
#endif
  return r(0, 0, 0) != 1;
}
