// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2015-2019 Godeffroy Valet <godeffroy.valet@m4x.org>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#define EIGEN_RUNTIME_NO_MALLOC
#include "main.h"

#include <Eigen/Tensor>

using Eigen::Sizes;
using Eigen::TensorFixedSize;
using namespace Eigen::tensor_indices;

template <int DataLayout>
static void test_indexed_expression() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<2, 3, 4, 1>, DataLayout> mat1;
    mat1.setRandom();

    TensorFixedSize<float, Sizes<3, 1, 4, 2>, DataLayout> result;
    result(i, j, k, l) = mat1.shuffle(std::array<int, 4>{{1, 3, 2, 0}})(i, j, k, l);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        for (int kk = 0; kk < result.dimension(2); ++kk) {
          for (int ll = 0; ll < result.dimension(3); ++ll) {
            VERIFY_IS_APPROX(result(ii, jj, kk, ll), mat1(ll, ii, kk, jj));
          }
        }
      }
    }
  }

  // dynamic size
  {
    Tensor<float, 4, DataLayout> mat1(2, 3, 4, 1);
    mat1.setRandom();

    Tensor<float, 4, DataLayout> result(3, 1, 4, 2);
    result(i, j, k, l) = mat1.shuffle(std::array<int, 4>{{1, 3, 2, 0}})(i, j, k, l);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        for (int kk = 0; kk < result.dimension(2); ++kk) {
          for (int ll = 0; ll < result.dimension(3); ++ll) {
            VERIFY_IS_APPROX(result(ii, jj, kk, ll), mat1(ll, ii, kk, jj));
          }
        }
      }
    }
  }
}

template <int DataLayout>
static void test_shuffling() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<2, 3, 4, 1>, DataLayout> mat1;
    mat1.setRandom();

    TensorFixedSize<float, Sizes<3, 1, 4, 2>, DataLayout> result;
    result(i, j, k, l) = mat1(l, i, k, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        for (int kk = 0; kk < result.dimension(2); ++kk) {
          for (int ll = 0; ll < result.dimension(3); ++ll) {
            VERIFY_IS_APPROX(result(ii, jj, kk, ll), mat1(ll, ii, kk, jj));
          }
        }
      }
    }
  }

  // dynamic size
  {
    Tensor<float, 4, DataLayout> mat1(2, 3, 4, 1);
    mat1.setRandom();

    Tensor<float, 4, DataLayout> result(3, 1, 4, 2);
    result(i, j, k, l) = mat1(l, i, k, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        for (int kk = 0; kk < result.dimension(2); ++kk) {
          for (int ll = 0; ll < result.dimension(3); ++ll) {
            VERIFY_IS_APPROX(result(ii, jj, kk, ll), mat1(ll, ii, kk, jj));
          }
        }
      }
    }
  }
}

template <int DataLayout>
static void test_shuffling_map() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<2, 3, 4, 1>, DataLayout> mat1;
    mat1.setRandom();

    TensorFixedSize<float, Sizes<3, 1, 4, 2>, DataLayout> result;
    TensorMap<decltype(result)> map(result.data(), result.dimensions());
    map(i, j, k, l) = mat1(l, i, k, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        for (int kk = 0; kk < result.dimension(2); ++kk) {
          for (int ll = 0; ll < result.dimension(3); ++ll) {
            VERIFY_IS_APPROX(result(ii, jj, kk, ll), mat1(ll, ii, kk, jj));
          }
        }
      }
    }
  }

  // dynamic size
  {
    Tensor<float, 4, DataLayout> mat1(2, 3, 4, 1);
    mat1.setRandom();

    Tensor<float, 4, DataLayout> result(3, 1, 4, 2);
    TensorMap<decltype(result)> map(result.data(), result.dimensions());
    map(i, j, k, l) = mat1(l, i, k, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        for (int kk = 0; kk < result.dimension(2); ++kk) {
          for (int ll = 0; ll < result.dimension(3); ++ll) {
            VERIFY_IS_APPROX(result(ii, jj, kk, ll), mat1(ll, ii, kk, jj));
          }
        }
      }
    }
  }
}

template <int DataLayout>
static void test_slicing() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<2, 3, 4, 1>, DataLayout> mat1;
    mat1.setRandom();

    TensorFixedSize<float, Sizes<3, 4>, DataLayout> result;
    result(i, j) = mat1(1, i, j, 0);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(1, ii, jj, 0));
      }
    }
  }

  // dynamic size
  {
    Tensor<float, 4, DataLayout> mat1(2, 3, 4, 1);
    mat1.setRandom();

    Tensor<float, 2, DataLayout> result(3, 4);
    result(i, j) = mat1(1, i, j, 0);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(1, ii, jj, 0));
      }
    }
  }
}

template <int DataLayout>
static void test_slicing2() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<3, 4, 5>, DataLayout> mat1;
    mat1.setRandom();

    TensorFixedSize<float, Sizes<5>, DataLayout> result;
    result(i) = mat1(0, 2, i);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      VERIFY_IS_APPROX(result(ii), mat1(0, 2, ii));
    }
  }

  // dynamic size
  {
    Tensor<float, 3, DataLayout> mat1(3, 4, 5);
    Tensor<float, 3, DataLayout> mat2(3, 4, 5);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 1, DataLayout> result(5);
    result(i) = mat1(0, 2, i);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      VERIFY_IS_APPROX(result(ii), mat1(0, 2, ii));
    }
  }
}

template <int DataLayout>
static void test_addition() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<float, Sizes<2, 3>, DataLayout> result;
    result(i, j) = mat1(i, j) + mat2(i, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) + mat2(ii, jj));
      }
    }
  }

  {
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<float, Sizes<2, 3>, DataLayout> result;
    result(i, j) = mat1(i, j);
    result(i, j) += mat2(i, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) + mat2(ii, jj));
      }
    }
  }

  {
    TensorFixedSize<float, Sizes<2, 2>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<2, 2>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<float, Sizes<2, 2>, DataLayout> result;
    result(i, j) = mat1(i, j) + mat2(j, i);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) + mat2(jj, ii));
      }
    }
  }

  // dynamic size
  {
    Tensor<float, 2, DataLayout> mat1(2, 3);
    Tensor<float, 2, DataLayout> mat2(2, 3);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 2, DataLayout> result(2, 3);
    result(i, j) = mat1(i, j) + mat2(i, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) + mat2(ii, jj));
      }
    }
  }

  {
    Tensor<float, 2, DataLayout> mat1(2, 3);
    Tensor<float, 2, DataLayout> mat2(2, 3);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 2, DataLayout> result(2, 3);
    result(i, j) = mat1(i, j);
    result(i, j) += mat2(i, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) + mat2(ii, jj));
      }
    }
  }

  {
    Tensor<float, 2, DataLayout> mat1(2, 2);
    Tensor<float, 2, DataLayout> mat2(2, 2);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 2, DataLayout> result(2, 2);
    result(i, j) = mat1(i, j) + mat2(j, i);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) + mat2(jj, ii));
      }
    }
  }
}

template <int DataLayout>
static void test_substraction() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<float, Sizes<2, 3>, DataLayout> result;
    result(i, j) = mat1(i, j) - mat2(i, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) - mat2(ii, jj));
      }
    }
  }

  {
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<float, Sizes<2, 3>, DataLayout> result;
    result(i, j) = mat1(i, j);
    result(i, j) -= mat2(i, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) - mat2(ii, jj));
      }
    }
  }

  {
    TensorFixedSize<float, Sizes<2, 2>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<2, 2>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<float, Sizes<2, 2>, DataLayout> result;
    result(i, j) = mat1(i, j) - mat2(j, i);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) - mat2(jj, ii));
      }
    }
  }

  // dynamic size
  {
    Tensor<float, 2, DataLayout> mat1(2, 3);
    Tensor<float, 2, DataLayout> mat2(2, 3);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 2, DataLayout> result(2, 3);
    result(i, j) = mat1(i, j) - mat2(i, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) - mat2(ii, jj));
      }
    }
  }

  {
    Tensor<float, 2, DataLayout> mat1(2, 3);
    Tensor<float, 2, DataLayout> mat2(2, 3);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 2, DataLayout> result(2, 3);
    result(i, j) = mat1(i, j);
    result(i, j) -= mat2(i, j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) - mat2(ii, jj));
      }
    }
  }

  {
    Tensor<float, 2, DataLayout> mat1(2, 2);
    Tensor<float, 2, DataLayout> mat2(2, 2);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 2, DataLayout> result(2, 2);
    result(i, j) = mat1(i, j) - mat2(j, i);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) - mat2(jj, ii));
      }
    }
  }
}

template <int DataLayout>
static void test_tensor_product() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<3>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<3>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<float, Sizes<3, 3>, DataLayout> result;
    result(i, j) = mat1(i) * mat2(j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii) * mat2(jj));
      }
    }
  }

  {
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<4, 1>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<float, Sizes<2, 4, 1, 3>, DataLayout> result;
    result(i, j, k, l) = mat1(i, l) * mat2(j, k);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        for (int kk = 0; kk < result.dimension(2); ++kk) {
          for (int ll = 0; ll < result.dimension(3); ++ll) {
            VERIFY_IS_APPROX(result(ii, jj, kk, ll), mat1(ii, ll) * mat2(jj, kk));
          }
        }
      }
    }
  }

  // dynamic size
  {
    Tensor<float, 1, DataLayout> mat1(3);
    Tensor<float, 1, DataLayout> mat2(3);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 2, DataLayout> result(3, 3);
    result(i, j) = mat1(i) * mat2(j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii) * mat2(jj));
      }
    }
  }

  {
    Tensor<float, 2, DataLayout> mat1(2, 3);
    Tensor<float, 2, DataLayout> mat2(4, 1);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 4, DataLayout> result(2, 4, 1, 3);
    result(i, j, k, l) = mat1(i, l) * mat2(j, k);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        for (int kk = 0; kk < result.dimension(2); ++kk) {
          for (int ll = 0; ll < result.dimension(3); ++ll) {
            VERIFY_IS_APPROX(result(ii, jj, kk, ll), mat1(ii, ll) * mat2(jj, kk));
          }
        }
      }
    }
  }
}

template <int DataLayout>
static void test_contraction() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<4, 3, 5>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<3>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<float, Sizes<4, 5>, DataLayout> result;
    result(i, k) = mat1(i, j, k) * mat2(j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int kk = 0; kk < result.dimension(1); ++kk) {
        float tmp = 0;
        for (int jj = 0; jj < mat1.dimension(1); ++jj) {
          tmp += mat1(ii, jj, kk) * mat2(jj);
        }
        VERIFY_IS_APPROX(result(ii, kk), tmp);
      }
    }
  }

  {
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<3, 4>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<float, Sizes<2, 4>, DataLayout> result;
    result(i, k) = mat1(i, j) * mat2(j, k);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int kk = 0; kk < result.dimension(1); ++kk) {
        float tmp = 0;
        for (int jj = 0; jj < mat1.dimension(1); ++jj) {
          tmp += mat1(ii, jj) * mat2(jj, kk);
        }
        VERIFY_IS_APPROX(result(ii, kk), tmp);
      }
    }
  }

  {
    TensorFixedSize<float, Sizes<4, 3>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<3, 4>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    float result;
    result = mat1(i, j) * mat2(j, i);

    float tmp = 0;
    for (int ii = 0; ii < mat1.dimension(0); ++ii) {
      for (int jj = 0; jj < mat1.dimension(1); ++jj) {
        tmp += mat1(ii, jj) * mat2(jj, ii);
      }
    }
    VERIFY_IS_APPROX(result, tmp);
  }

  // dynamic size
  {
    Tensor<float, 3, DataLayout> mat1(4, 3, 5);
    Tensor<float, 1, DataLayout> mat2(3);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 2, DataLayout> result(4, 5);
    result(i, k) = mat1(i, j, k) * mat2(j);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int kk = 0; kk < result.dimension(1); ++kk) {
        float tmp = 0;
        for (int jj = 0; jj < mat1.dimension(1); ++jj) {
          tmp += mat1(ii, jj, kk) * mat2(jj);
        }
        VERIFY_IS_APPROX(result(ii, kk), tmp);
      }
    }
  }

  {
    Tensor<float, 2, DataLayout> mat1(2, 3);
    Tensor<float, 2, DataLayout> mat2(3, 4);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<float, 2, DataLayout> result(2, 4);
    result(i, k) = mat1(i, j) * mat2(j, k);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int kk = 0; kk < result.dimension(1); ++kk) {
        float tmp = 0;
        for (int jj = 0; jj < mat1.dimension(1); ++jj) {
          tmp += mat1(ii, jj) * mat2(jj, kk);
        }
        VERIFY_IS_APPROX(result(ii, kk), tmp);
      }
    }
  }

  {
    Tensor<float, 2, DataLayout> mat1(4, 3);
    Tensor<float, 2, DataLayout> mat2(3, 4);
    mat1.setRandom();
    mat2.setRandom();

    float result;
    result = mat1(i, j) * mat2(j, i);

    float tmp = 0;
    for (int ii = 0; ii < mat1.dimension(0); ++ii) {
      for (int jj = 0; jj < mat1.dimension(1); ++jj) {
        tmp += mat1(ii, jj) * mat2(jj, ii);
      }
    }
    VERIFY_IS_APPROX(result, tmp);
  }
}

template <int DataLayout>
static void test_combo() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat1;
    TensorFixedSize<float, Sizes<4, 3>, DataLayout> mat2;
    TensorFixedSize<float, Sizes<4, 2>, DataLayout> mat3;
    TensorFixedSize<float, Sizes<2, 4>, DataLayout> mat4;
    mat1.setRandom();
    mat2.setRandom();
    mat3.setRandom();
    mat4.setRandom();

    TensorFixedSize<float, Sizes<2, 2>, DataLayout> result;
    result(i, l) = (mat1(i, j) * mat2(k, j) + mat4(i, k)) * mat3(k, l);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int ll = 0; ll < result.dimension(1); ++ll) {
        float coeff = 0;
        for (int kk = 0; kk < mat2.dimension(0); ++kk) {
          float tmp = 0;
          for (int jj = 0; jj < mat1.dimension(1); ++jj) {
            tmp += mat1(ii, jj) * mat2(kk, jj);
          }
          coeff += (tmp + mat4(ii, kk)) * mat3(kk, ll);
        }
        VERIFY_IS_APPROX(result(ii, ll), coeff);
      }
    }
  }

  {
    TensorFixedSize<double, Sizes<2, 2>, DataLayout> mat1;
    TensorFixedSize<double, Sizes<2, 2>, DataLayout> mat2;
    mat1.setRandom();
    mat2.setRandom();

    TensorFixedSize<double, Sizes<2, 2, 2, 2>, DataLayout> result;
    result(i, j, k, l) = mat2(i, j) * mat1(k, l) + mat2(j, l) * mat1(i, k);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        for (int kk = 0; kk < result.dimension(2); ++kk) {
          for (int ll = 0; ll < result.dimension(3); ++ll) {
            VERIFY_IS_APPROX(result(ii, jj, kk, ll), mat2(ii, jj) * mat1(kk, ll) + mat2(jj, ll) * mat1(ii, kk));
          }
        }
      }
    }
  }

  // dynamic size
  {
    Tensor<float, 2, DataLayout> mat1(2, 3);
    Tensor<float, 2, DataLayout> mat2(4, 3);
    Tensor<float, 2, DataLayout> mat3(4, 2);
    Tensor<float, 2, DataLayout> mat4(2, 4);
    mat1.setRandom();
    mat2.setRandom();
    mat3.setRandom();
    mat4.setRandom();

    Tensor<float, 2, DataLayout> result(2, 2);
    result(i, l) = (mat1(i, j) * mat2(k, j) + mat4(i, k)) * mat3(k, l);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int ll = 0; ll < result.dimension(1); ++ll) {
        float coeff = 0;
        for (int kk = 0; kk < mat2.dimension(0); ++kk) {
          float tmp = 0;
          for (int jj = 0; jj < mat1.dimension(1); ++jj) {
            tmp += mat1(ii, jj) * mat2(kk, jj);
          }
          coeff += (tmp + mat4(ii, kk)) * mat3(kk, ll);
        }
        VERIFY_IS_APPROX(result(ii, ll), coeff);
      }
    }
  }

  {
    Tensor<double, 2, DataLayout> mat1(2, 2);
    Tensor<double, 2, DataLayout> mat2(2, 2);
    mat1.setRandom();
    mat2.setRandom();

    Tensor<double, 4, DataLayout> result(2, 2, 2, 2);
    result(i, j, k, l) = mat2(i, j) * mat1(k, l) + mat2(j, l) * mat1(i, k);

    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        for (int kk = 0; kk < result.dimension(2); ++kk) {
          for (int ll = 0; ll < result.dimension(3); ++ll) {
            VERIFY_IS_APPROX(result(ii, jj, kk, ll), mat2(ii, jj) * mat1(kk, ll) + mat2(jj, ll) * mat1(ii, kk));
          }
        }
      }
    }
  }
}

template <int DataLayout>
static void test_multiply_scalar() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat1;
    mat1.setRandom();

    TensorFixedSize<float, Sizes<2, 3>, DataLayout> result;

    result(i, j) = 3. * mat1(i, j);
    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), float(3.) * mat1(ii, jj));
      }
    }

    result(i, j) = mat1(i, j) * mat1(0, 1);
    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) * mat1(0, 1));
      }
    }

    result(i, j) = mat1(0, 1) * mat1(i, j);
    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(0, 1) * mat1(ii, jj));
      }
    }
  }

  // dynamic size
  {
    Tensor<float, 2, DataLayout> mat1(2, 3);
    mat1.setRandom();

    Tensor<float, 2, DataLayout> result(2, 3);

    result(i, j) = 3. * mat1(i, j);
    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), float(3.) * mat1(ii, jj));
      }
    }

    result(i, j) = mat1(i, j) * mat1(0, 1);
    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj) * mat1(0, 1));
      }
    }

    result(i, j) = mat1(0, 1) * mat1(i, j);
    for (int ii = 0; ii < result.dimension(0); ++ii) {
      for (int jj = 0; jj < result.dimension(1); ++jj) {
        VERIFY_IS_APPROX(result(ii, jj), mat1(0, 1) * mat1(ii, jj));
      }
    }
  }
}

template <int DataLayout>
static void test_assign_scalar() {
  // fixed size
  {
    TensorFixedSize<float, Sizes<2, 3>, DataLayout> mat1;
    mat1.setRandom();

    TensorFixedSize<float, Sizes<2, 3>, DataLayout> result;
    result(i, j) = mat1(i, j);
    result(1, i) = 3.;

    for (int ii = 0; ii < mat1.dimension(0); ++ii) {
      for (int jj = 0; jj < mat1.dimension(1); ++jj) {
        if (ii == 1) {
          VERIFY_IS_APPROX(result(ii, jj), float(3.));
        } else {
          VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj));
        }
      }
    }

    float value = result(1, 0);
    VERIFY_IS_APPROX(value, float(3.));
  }

  // dynamic size
  {
    Tensor<float, 2, DataLayout> mat1(2, 3);
    mat1.setRandom();

    Tensor<float, 2, DataLayout> result(2, 3);
    result(i, j) = mat1(i, j);
    result(1, i) = 3.;

    for (int ii = 0; ii < mat1.dimension(0); ++ii) {
      for (int jj = 0; jj < mat1.dimension(1); ++jj) {
        if (ii == 1) {
          VERIFY_IS_APPROX(result(ii, jj), float(3.));
        } else {
          VERIFY_IS_APPROX(result(ii, jj), mat1(ii, jj));
        }
      }
    }

    float value = result(1, 0);
    VERIFY_IS_APPROX(value, float(3.));
  }
}

template <typename T, typename... Dims>
static T random_tensor(Dims... dims) {
  T t(dims...);
  t.setRandom();
  return t;
}

template <typename Lhs, typename Rhs, typename... Pairs>
static auto contract(const Lhs& lhs, const Rhs& rhs, Pairs... pairs) {
  return lhs.contract(rhs, std::array<IndexPair<int>, sizeof...(Pairs)>{{pairs...}});
}

// The scalar of an expression of rank 0: by hand, what a product whose indices are all summed converts to.
template <typename Expr>
static auto number(const Expr& expr) {
  return Tensor<std::remove_const_t<typename Expr::Scalar>, 0, internal::traits<Expr>::Layout>(expr)();
}

// actual, an indexed result, against expected, its contract() and shuffle() by hand.
template <typename Actual, typename Expected>
static void verify_indexed(const Actual& actual_expr, const Expected& expected_expr) {
  using Scalar = std::remove_const_t<typename Actual::Scalar>;
  using Plain = Tensor<Scalar, internal::traits<Actual>::NumDimensions, internal::traits<Actual>::Layout,
                       typename internal::traits<Actual>::Index>;
  using Vector = Matrix<Scalar, Dynamic, 1>;
  const Plain actual = actual_expr, expected = expected_expr;
  VERIFY_IS_EQUAL(actual.dimensions(), expected.dimensions());
  VERIFY_IS_APPROX(Map<const Vector>(actual.data(), actual.size()),
                   Map<const Vector>(expected.data(), expected.size()));
}

template <int DataLayout>
static void test_slicing_index_type() {
  const Index one = 1, zero = 0;
  TensorFixedSize<float, Sizes<2, 3, 4, 1>, DataLayout> fixed;
  fixed.setRandom();
  TensorMap<TensorFixedSize<float, Sizes<2, 3, 4, 1>, DataLayout>> map(fixed.data(), 2, 3, 4, 1);
  TensorFixedSize<float, Sizes<3, 4>, DataLayout> result;
  const auto check = [&](auto&& t) {
    result.setZero();
    result(i, j) = t(one, i, j, zero);
    verify_indexed(result, fixed.chip(0, 3).chip(1, 0));
  };
  check(fixed);
  check(map);
  check(std::as_const(fixed));
  check(std::as_const(map));

  Tensor<float, 3, DataLayout> dynamic = random_tensor<Tensor<float, 3, DataLayout>>(2, 3, 4);
  Tensor<float, 1, DataLayout> row(4);
  row(k) = dynamic(one, zero, k);
  verify_indexed(row, dynamic.chip(1, 0).chip(0, 0));
  row(k) = std::as_const(dynamic)(one, zero, k);
  verify_indexed(row, dynamic.chip(1, 0).chip(0, 0));
  // Index is int: the literals need no conversion.
  const auto small = random_tensor<Tensor<float, 3, DataLayout, int>>(2, 3, 4);
  Tensor<float, 1, DataLayout, int> small_row(4);
  small_row(k) = small(1, 0, k);
  verify_indexed(small_row, small.chip(1, 0).chip(0, 0));
}
void test_chip_offset() {
  float data[8] = {};
  TensorMap<Tensor<float, 2>> map(data, 2, 4);
  const Index offset = NumTraits<Index>::highest();
  VERIFY_IS_EQUAL(map(i, offset).expression().offset(), offset);
}

// Each * is one contract() over the indices its two operands share, left to right, and = shuffles the result into the
// destination's index order; the references spell out those contractions and shuffles.
template <typename Scalar, int DataLayout>
static void test_products() {
  using Tensor1 = Tensor<Scalar, 1, DataLayout>;
  using Tensor2 = Tensor<Scalar, 2, DataLayout>;
  using Tensor3 = Tensor<Scalar, 3, DataLayout>;
  using Tensor4 = Tensor<Scalar, 4, DataLayout>;
  using P = IndexPair<int>;
  const Tensor1 v = random_tensor<Tensor1>(6), v2 = random_tensor<Tensor1>(6), v4 = random_tensor<Tensor1>(4);
  const Tensor2 a = random_tensor<Tensor2>(3, 4), at = random_tensor<Tensor2>(4, 3), b = random_tensor<Tensor2>(4, 5),
                bt = random_tensor<Tensor2>(5, 4), c = random_tensor<Tensor2>(5, 2), ct = random_tensor<Tensor2>(2, 3),
                d = random_tensor<Tensor2>(6, 2), e = random_tensor<Tensor2>(3, 2);
  const Tensor3 t = random_tensor<Tensor3>(3, 4, 5), p = random_tensor<Tensor3>(5, 3, 4),
                u = random_tensor<Tensor3>(5, 6, 4), s = random_tensor<Tensor3>(2, 3, 7),
                b3 = random_tensor<Tensor3>(4, 3, 5);
  const Tensor4 q = random_tensor<Tensor4>(2, 3, 4, 5);

  // Two factors: the summed index at each position, permuted destinations, mixed ranks and outer products.
  Tensor1 r3(3);
  Tensor2 r35(3, 5), r53(5, 3), r63(6, 3);
  Tensor3 r643(6, 4, 3), r365(3, 6, 5);
  r35(i, k) = a(i, j) * b(j, k);
  verify_indexed(r35, contract(a, b, P(1, 0)));
  r53(k, i) = a(i, j) * b(j, k);
  verify_indexed(r53, contract(a, b, P(1, 0)).shuffle(std::array{1, 0}));
  r35(i, k) = at(j, i) * b(j, k);
  verify_indexed(r35, contract(at, b, P(0, 0)));
  r35(i, k) = a(i, j) * bt(k, j);
  verify_indexed(r35, contract(a, bt, P(1, 1)));
  r53(k, i) = at(j, i) * bt(k, j);
  verify_indexed(r53, contract(at, bt, P(0, 1)).shuffle(std::array{1, 0}));
  r63(m, i) = t(i, j, k) * u(k, m, j);
  verify_indexed(r63, contract(t, u, P(1, 2), P(2, 0)).shuffle(std::array{1, 0}));
  r365(i, m, k) = a(i, j) * u(k, m, j);
  verify_indexed(r365, contract(a, u, P(1, 2)).shuffle(std::array{0, 2, 1}));
  r3(i) = a(i, j) * v4(j);
  verify_indexed(r3, contract(a, v4, P(1, 0)));
  r643(m, j, i) = a(i, j) * v(m);
  verify_indexed(r643, contract(a, v).shuffle(std::array{2, 1, 0}));
  const Scalar dot = v(m) * v2(m), full = t(i, j, k) * p(k, i, j);
  VERIFY_IS_APPROX(dot, number(contract(v, v2, P(0, 0))));
  VERIFY_IS_APPROX(full, number(contract(t, p, P(0, 1), P(1, 2), P(2, 0))));

  // Three to five factors.
  const Tensor2 abc = contract(contract(a, b, P(1, 0)), c, P(1, 0));
  Tensor2 r32(3, 2), r23(2, 3);
  r32(i, l) = a(i, j) * b(j, k) * c(k, l);
  verify_indexed(r32, abc);
  r32(i, l) = c(k, l) * a(i, j) * b(j, k);
  verify_indexed(r32, abc);
  r23(l, i) = (a(i, j) * b(j, k)) * c(k, l);
  verify_indexed(r23, abc.shuffle(std::array{1, 0}));
  Tensor3 r762(7, 6, 2), r262(2, 6, 2);
  r762(n, m, l) = t(i, j, k) * u(k, m, j) * s(l, i, n);
  verify_indexed(r762, contract(contract(t, u, P(1, 2), P(2, 0)), s, P(0, 1)).shuffle(std::array{2, 0, 1}));
  r63(m, i) = a(i, j) * b(j, k) * c(k, l) * d(m, l);
  verify_indexed(r63, contract(abc, d, P(1, 1)).shuffle(std::array{1, 0}));
  r262(n, m, l) = q(l, i, j, k) * a(i, j) * c(k, n) * v(m);
  verify_indexed(r262,
                 contract(contract(contract(q, a, P(1, 0), P(2, 1)), c, P(1, 0)), v).shuffle(std::array{1, 2, 0}));
  r3(i) = a(i, j) * b(j, k) * c(k, l) * d(m, l) * v(m);
  verify_indexed(r3, contract(contract(abc, d, P(1, 1)), v, P(1, 0)));
  const Scalar trace = a(i, j) * b(j, k) * c(k, l) * ct(l, i);
  VERIFY_IS_APPROX(trace, number(contract(abc, ct, P(0, 1), P(1, 0))));

  // Scalars, sums, expression and chipped factors.
  r32(i, l) = Scalar(2) * a(i, j) * b(j, k) * c(k, l);
  verify_indexed(r32, Scalar(2) * abc);
  r32(i, l) = a(i, j) * b(j, k) * c(k, l) * Scalar(2);
  verify_indexed(r32, Scalar(2) * abc);
  r32(i, l) = Scalar(2) * (a(i, j) * (b(j, k) * c(k, l)));
  verify_indexed(r32, Scalar(2) * abc);
  r32(i, l) = a(i, j) * b(j, k) * c(k, l) + e(i, l);
  verify_indexed(r32, abc + e);
  r32(i, l) = e(i, l) - a(i, j) * b(j, k) * c(k, l);
  verify_indexed(r32, e - abc);
  r32(i, l) = e(i, l);
  r32(i, l) += a(i, j) * b(j, k) * c(k, l);
  verify_indexed(r32, e + abc);
  r32(i, l) -= a(i, j) * b(j, k) * c(k, l);
  verify_indexed(r32, e);
  r32(i, l) = (a + a)(i, j) * b(j, k) * c(k, l);
  verify_indexed(r32, Scalar(2) * abc);
  r32(i, l) = a(i, j) * b3(j, 1, k) * c(k, l);
  verify_indexed(r32, contract(contract(a, b3.chip(1, 1), P(1, 0)), c, P(1, 0)));

  // The destination is an operand, or overlaps one in memory.
  Tensor2 s0 = random_tensor<Tensor2>(6, 6);
  const Tensor2 s1 = random_tensor<Tensor2>(6, 6), s2 = random_tensor<Tensor2>(6, 6);
  Tensor2 expected = contract(contract(s0, s1, P(1, 0)), s2, P(1, 0));
  s0(i, l) = s0(i, j) * s1(j, k) * s2(k, l);
  verify_indexed(s0, expected);
  expected = contract(s0, s1, P(1, 0));
  s0(i, k) = s0(i, j) * s1(j, k);
  verify_indexed(s0, expected);
  Scalar buffer[54];
  TensorMap<Tensor2> lhs(buffer, 6, 6), dest(buffer + 18, 6, 6);
  lhs.setRandom();
  expected = contract(lhs, s1, P(1, 0));
  dest(i, k) = lhs(i, j) * s1(j, k);
  verify_indexed(dest, expected);

  // Bound in the same order and apart in memory: written into the destination without a temporary.
  internal::set_is_malloc_allowed(false);
  r3(i) = a(i, j) * v4(j);
  internal::set_is_malloc_allowed(true);
  verify_indexed(r3, contract(a, v4, P(1, 0)));

  // Every factor above is const; so are a transposed and a chipped source.
  Tensor2 r43(4, 3);
  Tensor1 row(4);
  r43(j, i) = a(i, j);
  verify_indexed(r43, a.shuffle(std::array{1, 0}));
  row(j) = a(1, j);
  verify_indexed(row, a.chip(1, 0));

  Tensor2 r34(3, 4), a2 = a;
  const auto bound = a2(i, j);
  r34(i, j) = bound;
  verify_indexed(r34, a);
}

// The temporaries of a chain take the scalar of the contraction they hold.
template <int DataLayout>
static void test_product_const_scalar() {
  using P = IndexPair<int>;
  using Tensor2 = Tensor<float, 2, DataLayout>;
  const Tensor2 a = random_tensor<Tensor2>(3, 4), b = random_tensor<Tensor2>(4, 5), c = random_tensor<Tensor2>(5, 2);
  const TensorMap<Tensor<const float, 2, DataLayout>> a_map(a.data(), 3, 4);
  Tensor2 r(3, 2);
  r(i, l) = a_map(i, j) * b(j, k) * c(k, l);
  verify_indexed(r, contract(contract(a, b, P(1, 0)), c, P(1, 0)));
}

template <int DataLayout>
static void test_product_index_type() {
  using P = IndexPair<int>;
  using Tensor2 = Tensor<float, 2, DataLayout>;
  using IntTensor2 = Tensor<float, 2, DataLayout, int>;
  const IntTensor2 a = random_tensor<IntTensor2>(3, 4), b = random_tensor<IntTensor2>(4, 5),
                   c = random_tensor<IntTensor2>(5, 2);
  const Tensor2 expected = contract(contract(a, b, P(1, 0)), c, P(1, 0));
  IntTensor2 r(3, 2);
  r(i, l) = a(i, j) * b(j, k) * c(k, l);
  verify_indexed(TensorMap<Tensor2>(r.data(), 3, 2), expected);

  const Tensor2 b_long = b;
  Tensor2 r_long(3, 2);
  r_long(i, l) = a(i, j) * b_long(j, k) * c(k, l);
  verify_indexed(r_long, expected);
}

// ColMajor with the real factors first: contract() compiles a real by complex product in that order only.
void test_product_mixed_scalars() {
  using P = IndexPair<int>;
  using Real2 = Tensor<float, 2>;
  using Complex2 = Tensor<std::complex<float>, 2>;
  const Real2 a = random_tensor<Real2>(3, 4), b = random_tensor<Real2>(4, 5);
  const Complex2 u = random_tensor<Complex2>(4, 5), v = random_tensor<Complex2>(5, 2);
  Complex2 out(3, 2);
  out(i, l) = a(i, j) * u(j, k) * v(k, l);
  verify_indexed(out, contract(contract(a, u, P(1, 0)), v, P(1, 0)));
  out(i, l) = a(i, j) * b(j, k) * v(k, l);
  verify_indexed(out, contract(contract(a, b, P(1, 0)), v, P(1, 0)));

  const std::complex<float> s(2.f, 1.f);
  Complex2 au(3, 5);
  au(i, k) = s * (a(i, j) * u(j, k));
  verify_indexed(au, contract(a, Complex2(s * u), P(1, 0)));
  au(i, k) = (a(i, j) * u(j, k)) * s;
  verify_indexed(au, contract(a, Complex2(s * u), P(1, 0)));
  out(i, l) = s * (a(i, j) * b(j, k) * v(k, l));
  verify_indexed(out, contract(contract(a, b, P(1, 0)), Complex2(s * v), P(1, 0)));
}

// contract() compiles a real by complex product in one order only, which depends on the layout.
template <int DataLayout>
static void test_product_mixed_order() {
  using P = IndexPair<int>;
  using Scalar = std::complex<float>;
  using Real2 = Tensor<float, 2, DataLayout>;
  using Complex2 = Tensor<Scalar, 2, DataLayout>;
  const Real2 a = random_tensor<Real2>(3, 4), b = random_tensor<Real2>(4, 5);
  const Complex2 t = random_tensor<Complex2>(3, 4), u = random_tensor<Complex2>(4, 5),
                 v = random_tensor<Complex2>(5, 2);
  const Complex2 ca = a.template cast<Scalar>(), cb = b.template cast<Scalar>();
  Complex2 r(3, 5);
  r(i, k) = a(i, j) * u(j, k);
  verify_indexed(r, contract(ca, u, P(1, 0)));
  r(i, k) = t(i, j) * b(j, k);
  verify_indexed(r, contract(t, cb, P(1, 0)));
  Complex2 out(3, 2);
  out(i, l) = t(i, j) * (b(j, k) * v(k, l));
  verify_indexed(out, contract(contract(t, cb, P(1, 0)), v, P(1, 0)));
  out(i, l) = a(i, j) * u(j, k) * v(k, l);
  verify_indexed(out, contract(contract(ca, u, P(1, 0)), v, P(1, 0)));
  const Scalar left = a(i, j) * t(i, j), right = t(i, j) * a(i, j);
  VERIFY_IS_APPROX(left, right);
}

template <int DataLayout>
static void test_scaled_full_contraction() {
  using Tensor1 = Tensor<float, 1, DataLayout>;
  using Complex1 = Tensor<std::complex<float>, 1, DataLayout>;
  const Tensor1 a = random_tensor<Tensor1>(5), b = random_tensor<Tensor1>(5);
  const float ab = number(contract(a, b, IndexPair(0, 0)));
  VERIFY((std::is_same_v<decltype(0.5 * (a(i) * b(i))), double>));
  VERIFY((std::is_same_v<decltype(a(i) * b(i) * 0.5), double>));
  VERIFY_IS_APPROX(float(2 * (a(i) * b(i))), 2 * ab);
  VERIFY_IS_APPROX(float(a(i) * b(i) * 2), ab * 2);
  VERIFY_IS_APPROX(float(2.f * (a(i) * b(i))), 2.f * ab);

  const Complex1 u = random_tensor<Complex1>(5), v = random_tensor<Complex1>(5);
  const std::complex<float> uv = number(contract(u, v, IndexPair(0, 0)));
  const std::complex<float> left = 0.5 * (u(i) * v(i)), right = u(i) * v(i) * 2;
  VERIFY_IS_APPROX(left, 0.5f * uv);
  VERIFY_IS_APPROX(right, 2.f * uv);
}
// A product whose indices are all summed is a number: by hand, the scalar of a contraction of rank 0.
template <typename Scalar, int DataLayout>
static void test_numbers() {
  using P = IndexPair<int>;
  using Tensor1 = Tensor<Scalar, 1, DataLayout>;
  using Tensor2 = Tensor<Scalar, 2, DataLayout>;
  const Tensor1 a = random_tensor<Tensor1>(5), b = random_tensor<Tensor1>(5), c = random_tensor<Tensor1>(4),
                d = random_tensor<Tensor1>(4);
  const Tensor2 mat = random_tensor<Tensor2>(5, 4);
  const Scalar ab = number(contract(a, b, P(0, 0))), aa = number(contract(a, a, P(0, 0))),
               cd = number(contract(c, d, P(0, 0))), amc = number(contract(contract(a, mat, P(0, 0)), c, P(0, 0)));
  const Scalar s = internal::random<Scalar>() + Scalar(2);
  const Scalar sum = a(i) * b(i) + c(i) * d(i), difference = a(i) * b(i) - c(i) * d(i), negated = -(a(i) * b(i)),
               product = a(i) * b(i) * c(j) * d(j), chain = a(i) * mat(i, j) * c(j) + a(i) * b(i);
  VERIFY_IS_APPROX(sum, Scalar(ab + cd));
  VERIFY_IS_APPROX(difference, Scalar(ab - cd));
  VERIFY_IS_APPROX(negated, Scalar(-ab));
  VERIFY_IS_APPROX(product, Scalar(ab * cd));
  VERIFY_IS_APPROX(chain, Scalar(amc + ab));
  VERIFY_IS_APPROX(Scalar(a(i) * b(i) + s), Scalar(ab + s));
  VERIFY_IS_APPROX(Scalar(s - a(i) * b(i)), Scalar(s - ab));
  VERIFY_IS_APPROX(Scalar(s / (a(i) * a(i))), Scalar(s / aa));
  VERIFY_IS_APPROX(Scalar(a(i) * b(i) / (a(i) * a(i))), Scalar(ab / aa));
  Scalar total = s;
  total += a(i) * b(i);
  total -= a(i) * a(i);
  VERIFY_IS_APPROX(total, Scalar(s + ab - aa));

  // An operand; scaled, it is still a number, so its index may be used again.
  Tensor1 r(4), r5(5);
  r(j) = a(i) * b(i) * c(j);
  verify_indexed(r, ab * c);
  r(j) = c(j) * (a(i) * b(i));
  verify_indexed(r, ab * c);
  r(j) = a(i) * b(i) * (a(k) * mat(k, j));
  verify_indexed(r, ab * contract(a, mat, P(0, 0)));
  r5(i) = a(i) * b(i) * s * a(i);
  verify_indexed(r5, Scalar(s * ab) * a);
  r5(i) = s * (a(i) * b(i)) * a(i);
  verify_indexed(r5, Scalar(s * ab) * a);
}

// A complex number and a real operand, or a real number and a complex operand: by hand, the real side is cast.
template <int DataLayout>
static void test_mixed_number_operand() {
  using P = IndexPair<int>;
  using Scalar = std::complex<float>;
  using Real1 = Tensor<float, 1, DataLayout>;
  using Complex1 = Tensor<Scalar, 1, DataLayout>;
  const Real1 a = random_tensor<Real1>(5);
  const Tensor<float, 2, DataLayout> mat = random_tensor<Tensor<float, 2, DataLayout>>(5, 4);
  const Complex1 u = random_tensor<Complex1>(5), v = random_tensor<Complex1>(5), c = random_tensor<Complex1>(4);
  const Scalar uv = number(contract(u, v, P(0, 0)));
  const float aa = number(contract(a, a, P(0, 0)));
  Complex1 r(5), r4(4);
  r(j) = a(j) * (u(i) * v(i));
  verify_indexed(r, uv * a.template cast<Scalar>());
  r4(j) = u(i) * v(i) * (a(k) * mat(k, j));
  verify_indexed(r4, uv * contract(a, mat, P(0, 0)).template cast<Scalar>());
  r4(j) = a(i) * a(i) * c(j);
  verify_indexed(r4, Scalar(aa) * c);
}
// Dimensions given as an array, which reshape and slice keep as such.
template <int DataLayout>
static void test_array_dimensions() {
  using Tensor2 = Tensor<float, 2, DataLayout>;
  const Tensor2 a = random_tensor<Tensor2>(6, 4);
  const Eigen::array<Index, 2> shape{{8, 3}}, flipped{{4, 6}}, start{{1, 1}}, size{{4, 3}}, swap{{1, 0}};
  Tensor2 r(3, 8), s(3, 4), own = a;
  r(j, i) = a.reshape(shape)(i, j);
  verify_indexed(r, a.reshape(shape).shuffle(swap));
  s(j, i) = a.slice(start, size)(i, j);
  verify_indexed(s, a.slice(start, size).shuffle(swap));
  // A reshape shares the memory of its argument.
  own(j, i) = own.reshape(flipped)(i, j);
  verify_indexed(own, a.reshape(flipped).shuffle(swap));
}

// a(i,j) * b(i,j) alone is a scalar, so the product compiles only in the parentheses given.
template <int DataLayout>
static void test_scaled_parentheses() {
  using P = IndexPair<int>;
  using Tensor2 = Tensor<float, 2, DataLayout>;
  const Tensor2 a = random_tensor<Tensor2>(3, 4), b = random_tensor<Tensor2>(3, 4);
  const Tensor<float, 1, DataLayout> v = random_tensor<Tensor<float, 1, DataLayout>>(5);
  Tensor<float, 1, DataLayout> r(5);
  r(k) = 2.f * (a(i, j) * (b(i, j) * v(k)));
  verify_indexed(r, (2.f * number(contract(a, b, P(0, 0), P(1, 1)))) * v);
}
// The destination on the right-hand side, in another index order.
template <int DataLayout>
static void test_aliasing() {
  using Tensor2 = Tensor<float, 2, DataLayout>;
  using Tensor3 = Tensor<float, 3, DataLayout>;
  const Index size = 128;
  const Tensor2 a0 = random_tensor<Tensor2>(size, size), b = random_tensor<Tensor2>(size, size);
  const Tensor2 at = a0.shuffle(std::array{1, 0}), bt = b.shuffle(std::array{1, 0});
  const auto check = [&](const auto& assign, const auto& expected) {
    Tensor2 a = a0;
    assign(a);
    verify_indexed(a, expected);
  };

  check([](Tensor2& a) { a(i, j) = a(j, i); }, at);
  check([](Tensor2& a) { a(i, j) += a(j, i); }, a0 + at);
  check([](Tensor2& a) { a(i, j) -= a(j, i); }, a0 - at);
  check([&](Tensor2& a) { a(i, j) = a(j, i) + b(i, j); }, at + b);
  check([](Tensor2& a) { a(i, j) = 2.f * a(j, i); }, 2.f * at);
  check([](Tensor2& a) { a(i, j) = -a(j, i); }, -at);

  check([](Tensor2& a) { a(i, j) = 2.f * a(i, j); }, 2.f * a0);
  check([](Tensor2& a) { a(i, j) += a(i, j); }, a0 + a0);
  check([](Tensor2& a) { a(i, j) = a(i, j) + a(j, i); }, a0 + at);
  check([&](Tensor2& a) { a(j, i) = a(j, i) - b(i, j); }, a0 - bt);

  // The destination as a factor: the contraction must be evaluated before the destination is written.
  const Tensor2 ab = contract(a0, b, IndexPair(1, 0));
  const Tensor2 abt = ab.shuffle(std::array{1, 0});
  check([&](Tensor2& a) { a(k, i) = a(i, j) * b(j, k); }, abt);
  check([&](Tensor2& a) { a(i, k) += a(i, j) * b(j, k); }, a0 + ab);
  check([&](Tensor2& a) { a(k, i) -= a(i, j) * b(j, k); }, a0 - abt);
  check([&](Tensor2& a) { a(i, k) = 2.f * (a(i, j) * b(j, k)); }, 2.f * ab);

  check([](Tensor2& a) { a(i, j) = TensorMap<Tensor2>(a.data(), a.dimensions())(j, i); }, at);
  check([](Tensor2& a) { TensorMap<Tensor2>(a.data(), a.dimensions())(i, j) = a(j, i); }, at);

  // Two maps that overlap without being the same memory.
  std::vector<float> buffer(size * size + size);
  TensorMap<Tensor2> low(buffer.data(), size, size), high(buffer.data() + size, size, size);
  low = a0;
  high(i, j) = low(i, j);
  verify_indexed(high, a0);

  const Tensor3 c0 = random_tensor<Tensor3>(2, size, size);
  Tensor3 c = c0;
  c(0, i, j) = c(0, j, i);
  verify_indexed(c.chip(0, 0), c0.chip(0, 0).shuffle(std::array{1, 0}));
  verify_indexed(c.chip(1, 0), c0.chip(1, 0));

  // Two chips of one tensor, along different dimensions.
  const Tensor3 d0 = random_tensor<Tensor3>(size, size, size);
  Tensor3 d = d0;
  d(size - 1, i, j) = d(i, 0, j);
  verify_indexed(d.chip(size - 1, 0), d0.chip(0, 1));
  d = d0;
  d(i, size - 1, j) = d(i, j, 0);
  verify_indexed(d.chip(size - 1, 1), d0.chip(0, 2));
  d = d0;
  d(i, j, 0) = 2.f * d(i, j, 0);
  verify_indexed(d.chip(0, 2), 2.f * d0.chip(0, 2));
}

template <int DataLayout>
static void test_destination_size() {
  using Tensor2 = Tensor<float, 2, DataLayout>;
  const Tensor2 a = random_tensor<Tensor2>(3, 4), b = random_tensor<Tensor2>(4, 5), bt = random_tensor<Tensor2>(5, 4);
  Tensor2 wrong(2, 2), empty;
  VERIFY_RAISES_ASSERT(wrong(i, k) = a(i, j) * b(j, k));
  VERIFY_RAISES_ASSERT(wrong(k, i) = a(i, j) * b(j, k));
  VERIFY_RAISES_ASSERT(wrong(i, j) = bt(j, i));
  VERIFY_RAISES_ASSERT(empty(i, k) = a(i, j) * b(j, k));
  VERIFY_IS_EQUAL(wrong.dimension(0), 2);
  VERIFY_IS_EQUAL(wrong.dimension(1), 2);
  VERIFY_IS_EQUAL(empty.size(), 0);
}

template <int Id, internal::DimensionIndex Dim>
using Bound = internal::BoundTensorIndex<Id, Dim>;

// Inserts and merges keep the indices sorted by id, each with its dimension.
void test_sorted_indices() {
  using internal::sorted_indices_t;
  using A = decltype(sorted_indices_t<>{}.insert(Bound<7, 0>{}).insert(Bound<2, 1>{}).insert(Bound<5, 2>{}));
  using B = decltype(sorted_indices_t<>{}.insert(Bound<6, 0>{}).insert(Bound<1, 1>{}));
  static_assert(std::is_same_v<A, sorted_indices_t<Bound<2, 1>, Bound<5, 2>, Bound<7, 0>>>);
  static_assert(std::is_same_v<decltype(A{} + B{}),
                               sorted_indices_t<Bound<1, 1>, Bound<2, 1>, Bound<5, 2>, Bound<6, 0>, Bound<7, 0>>>);
  static_assert(
      std::is_same_v<decltype(internal::indexed_merge(B{}, A{}, sorted_indices_t<Bound<3, 9>>{})),
                     sorted_indices_t<Bound<1, 1>, Bound<2, 1>, Bound<3, 9>, Bound<5, 2>, Bound<6, 0>, Bound<7, 0>>>);
}

// The example of Cormen et al., "Matrix-chain multiplication": matrix l is p[l] x p[l+1], and the cheapest bracketing
// is (A0 (A1 A2)) ((A3 A4) A5).
template <int DataLayout>
static void test_bracketing() {
  const auto all = [](int, int, int) { return true; };
  const std::array<Index, 7> p = {{30, 35, 15, 5, 10, 20, 25}};
  const auto split =
      internal::indexed_bracketing<6>(all, [&p](int lo, int mid, int hi) { return p[lo] * p[mid] * p[hi]; });
  VERIFY_IS_EQUAL(split[0][6], 3);
  VERIFY_IS_EQUAL(split[0][3], 1);
  VERIFY_IS_EQUAL(split[3][6], 5);
  // Ties give left to right.
  const auto ties = internal::indexed_bracketing<4>(all, [](int, int, int) { return Index(1); });
  VERIFY_IS_EQUAL(ties[0][4], 3);
  VERIFY_IS_EQUAL(ties[0][3], 2);

  // t0(i,j) * (t1(j,k) * t2(k,l)): n^2 m + n^2 m multiply-adds against n^3 + n^2 m from the left.
  using Tensor2 = Tensor<float, 2, DataLayout>;
  const Tensor2 t0 = random_tensor<Tensor2>(16, 16), t1 = random_tensor<Tensor2>(16, 16),
                t2 = random_tensor<Tensor2>(16, 2);
  const auto product = t0(i, j) * t1(j, k) * t2(k, l);
  using Chain = internal::indexed_chain<std::decay_t<decltype(product.factors())>>;
  VERIFY_IS_EQUAL(Chain::plan(product.factors())[0][3], 1);
  const auto plan = [](const auto& expr) {
    return internal::indexed_chain<std::decay_t<decltype(expr.factors())>>::plan(expr.factors());
  };
  VERIFY_IS_EQUAL(plan(2.f * product)[0][3], 1);
  VERIFY_IS_EQUAL(plan(product * 2.f)[0][3], 1);

  // Costs past NumTraits<Index>::highest() do not wrap below the cheaper split.
  constexpr Index top = NumTraits<Index>::highest();
  const auto huge = internal::indexed_bracketing<3>(all, [](int lo, int mid, int hi) {
    return (lo == 0 && mid == 1 && hi == 3) || (lo == 1 && mid == 2) ? top : Index(1);
  });
  VERIFY_IS_EQUAL(huge[0][3], 2);
  using Map1 = TensorMap<Tensor<float, 1, DataLayout>>;
  using Map2 = TensorMap<Tensor<float, 2, DataLayout>>;
  const Index e = 10000;
  const Map1 v0(nullptr, e), v1(nullptr, e), v2(nullptr, e), v3(nullptr, e), v4(nullptr, e), v5(nullptr, e);
  const Map2 m0(nullptr, e, e), m1(nullptr, e, e), m2(nullptr, e, e);
  const auto outer = v0(i) * v1(j) * v2(k) * v3(l) * v4(m) * v5(n) * m0(i, j) * m1(k, l) * m2(m, n);
  const auto outer_split = internal::indexed_chain<std::decay_t<decltype(outer.factors())>>::plan(outer.factors());
  VERIFY(outer_split[0][9] > 0 && outer_split[0][9] < 9);
}

EIGEN_DECLARE_TEST(tensor_indexed) {
  CALL_SUBTEST_1(test_indexed_expression<ColMajor>());
  CALL_SUBTEST_1(test_indexed_expression<RowMajor>());
  CALL_SUBTEST_2(test_shuffling<ColMajor>());
  CALL_SUBTEST_2(test_shuffling<RowMajor>());
  CALL_SUBTEST_3(test_shuffling_map<ColMajor>());
  CALL_SUBTEST_3(test_shuffling_map<RowMajor>());
  CALL_SUBTEST_4(test_slicing<ColMajor>());
  CALL_SUBTEST_4(test_slicing<RowMajor>());
  CALL_SUBTEST_5(test_slicing2<ColMajor>());
  CALL_SUBTEST_5(test_slicing2<RowMajor>());
  CALL_SUBTEST_5(test_slicing_index_type<ColMajor>());
  CALL_SUBTEST_5(test_slicing_index_type<RowMajor>());
  CALL_SUBTEST_5(test_chip_offset());
  CALL_SUBTEST_6(test_addition<ColMajor>());
  CALL_SUBTEST_6(test_addition<RowMajor>());
  CALL_SUBTEST_7(test_substraction<ColMajor>());
  CALL_SUBTEST_7(test_substraction<RowMajor>());
  CALL_SUBTEST_8(test_tensor_product<ColMajor>());
  CALL_SUBTEST_8(test_tensor_product<RowMajor>());
  CALL_SUBTEST_9(test_contraction<ColMajor>());
  CALL_SUBTEST_9(test_contraction<RowMajor>());
  CALL_SUBTEST_10(test_combo<ColMajor>());
  CALL_SUBTEST_10(test_combo<RowMajor>());
  CALL_SUBTEST_11(test_multiply_scalar<ColMajor>());
  CALL_SUBTEST_11(test_multiply_scalar<RowMajor>());
  CALL_SUBTEST_12(test_assign_scalar<ColMajor>());
  CALL_SUBTEST_12(test_assign_scalar<RowMajor>());
  CALL_SUBTEST_13((test_products<float, ColMajor>()));
  CALL_SUBTEST_13((test_products<float, RowMajor>()));
  CALL_SUBTEST_14((test_products<double, ColMajor>()));
  CALL_SUBTEST_14((test_products<std::complex<float>, RowMajor>()));
  CALL_SUBTEST_15(test_sorted_indices());
  CALL_SUBTEST_15(test_bracketing<ColMajor>());
  CALL_SUBTEST_15(test_bracketing<RowMajor>());
  CALL_SUBTEST_16(test_product_const_scalar<ColMajor>());
  CALL_SUBTEST_16(test_product_const_scalar<RowMajor>());
  CALL_SUBTEST_16(test_product_index_type<ColMajor>());
  CALL_SUBTEST_16(test_product_index_type<RowMajor>());
  CALL_SUBTEST_16(test_product_mixed_order<ColMajor>());
  CALL_SUBTEST_16(test_product_mixed_order<RowMajor>());
  CALL_SUBTEST_16(test_scaled_full_contraction<ColMajor>());
  CALL_SUBTEST_16(test_scaled_full_contraction<RowMajor>());
  CALL_SUBTEST_18((test_numbers<float, ColMajor>()));
  CALL_SUBTEST_18((test_numbers<float, RowMajor>()));
  CALL_SUBTEST_18((test_numbers<std::complex<float>, ColMajor>()));
  CALL_SUBTEST_18((test_numbers<std::complex<float>, RowMajor>()));
  CALL_SUBTEST_18((test_numbers<half, ColMajor>()));
  CALL_SUBTEST_18((test_numbers<half, RowMajor>()));
  CALL_SUBTEST_18(test_mixed_number_operand<ColMajor>());
  CALL_SUBTEST_18(test_mixed_number_operand<RowMajor>());
  CALL_SUBTEST_18(test_array_dimensions<ColMajor>());
  CALL_SUBTEST_18(test_array_dimensions<RowMajor>());
  CALL_SUBTEST_16(test_scaled_parentheses<ColMajor>());
  CALL_SUBTEST_16(test_scaled_parentheses<RowMajor>());
  CALL_SUBTEST_16(test_product_mixed_scalars());
  CALL_SUBTEST_16(test_destination_size<ColMajor>());
  CALL_SUBTEST_16(test_destination_size<RowMajor>());
  CALL_SUBTEST_17(test_aliasing<ColMajor>());
  CALL_SUBTEST_17(test_aliasing<RowMajor>());
}