// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include <vector>
#include "../Eigen/Core"

#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
using IndexType = bool;
#else
using IndexType = int;
#endif

using namespace Eigen;

int main() {
  MatrixXf m = MatrixXf::Ones(4, 4);
  std::vector<IndexType> cols(4, 1);
  MatrixXf w = m(placeholders::all, cols);
  return w.cols() == 4 ? 0 : 1;
}
