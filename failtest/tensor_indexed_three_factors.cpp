// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0
#include <contrib/Eigen/Tensor>

int main() {
  using namespace Eigen::tensor_indices;
  Eigen::Tensor<float, 2> a(2, 3), r(2, 3);
  Eigen::Tensor<float, 1> v(3), w(3);
  a.setConstant(1);
  v.setConstant(1);
  w.setConstant(1);
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  r(i, j) = a(i, j) * v(j) * w(j);
#else
  r(i, j) = a(i, k) * v(k) * w(j);
#endif
  return r(0, 0) != 3;
}
