// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "../Eigen/Core"

#ifdef EIGEN_SHOULD_FAIL_TO_BUILD
using IndexType = bool;
#else
using IndexType = int;
#endif

using namespace Eigen;

struct IndexList {
  IndexType operator[](Index) const { return 1; }
  Index size() const { return 4; }
};

int main() {
  VectorXf v = VectorXf::Ones(4);
  VectorXf w = v(IndexList());
  return w.size() == 4 ? 0 : 1;
}
