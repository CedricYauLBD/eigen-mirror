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
  const MatrixXf m = MatrixXf::Ones(4, 4);
  Array<IndexType, 4, 1> rows = Array<IndexType, 4, 1>::Ones();
  MatrixXf w = m(rows, placeholders::all);
  return w.rows() == 4 ? 0 : 1;
}
