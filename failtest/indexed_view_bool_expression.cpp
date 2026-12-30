// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "../Eigen/Core"

using namespace Eigen;

int main() {
  VectorXf v = VectorXf::Ones(4);
#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
  VectorXf w = v(v.array() > 0);
#else
  VectorXf w = v((v.array() > 0).cast<int>());
#endif
  return w.size() == 4 ? 0 : 1;
}
