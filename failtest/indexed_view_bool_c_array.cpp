// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "../Eigen/Core"

#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
using IndexType = bool;
#else
using IndexType = int;
#endif

using namespace Eigen;

int main() {
  VectorXf v = VectorXf::Ones(4);
  const IndexType indices[4] = {1, 0, 1, 0};
  VectorXf w = v(indices);
  return w.size() == 4 ? 0 : 1;
}
