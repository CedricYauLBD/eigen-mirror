// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// With a 32-bit Index, kernels form offsets i * stride in Index. A strided view must therefore be rejected when the
// offset of its last coefficient is not an Index, instead of wrapping below the buffer. The views below point into
// small buffers and are never dereferenced: only the construction is under test.

#undef EIGEN_DEFAULT_DENSE_INDEX_TYPE
#define EIGEN_DEFAULT_DENSE_INDEX_TYPE int

#include "main.h"
#include "exception_test_helpers.h"

#include <complex>

static_assert(std::is_same<Index, int>::value, "this test needs a 32-bit Index");

template <typename F>
void verify_rejected(F f) {
  VERIFY(throws_bad_alloc(f) && "an unrepresentable stride offset was accepted");
}

template <typename F>
void verify_accepted(F f) {
  VERIFY(!throws_bad_alloc(f) && "a representable stride offset was rejected");
}

void test_map() {
  float buffer[16] = {};
  float* p = buffer;
  const Index kMax = NumTraits<Index>::highest();

  // The last coefficient of a vector sits at (n - 1) * stride.
  using StridedVector = Map<VectorXf, 0, InnerStride<>>;
  verify_rejected([&] { StridedVector v(p, 4, InnerStride<>(Index(1) << 30)); });
  verify_rejected([&] { StridedVector v(p, 4, InnerStride<>(-(Index(1) << 30))); });
  verify_rejected([&] { StridedVector v(p, 3, InnerStride<>(Index(1) << 30)); });
  verify_accepted([&] { StridedVector v(p, 3, InnerStride<>(kMax / 2)); });
  verify_accepted([&] { StridedVector v(p, 2, InnerStride<>(Index(1) << 30)); });
  verify_accepted([&] { StridedVector v(p, 1, InnerStride<>(kMax)); });
  verify_accepted([&] { StridedVector v(p, 0, InnerStride<>(kMax)); });

  // Outer strides, both storage orders: (rows - 1) * rowStride + (cols - 1) * colStride.
  using ColMajorOuter = Map<MatrixXf, 0, OuterStride<>>;
  using RowMajorOuter = Map<Matrix<float, Dynamic, Dynamic, RowMajor>, 0, OuterStride<>>;
  verify_rejected([&] { ColMajorOuter m(p, 2, 3, OuterStride<>(Index(1) << 30)); });
  verify_rejected([&] { RowMajorOuter m(p, 3, 2, OuterStride<>(Index(1) << 30)); });
  verify_accepted([&] { ColMajorOuter m(p, 2, 3, OuterStride<>((Index(1) << 30) - 1)); });
  verify_accepted([&] { RowMajorOuter m(p, 3, 2, OuterStride<>((Index(1) << 30) - 1)); });
  verify_rejected([&] { ColMajorOuter m(p, 2, 3, OuterStride<>((Index(1) << 30) + 1)); });
  verify_rejected([&] { ColMajorOuter m(p, 2, 2, OuterStride<>(kMax)); });
  verify_accepted([&] { ColMajorOuter m(p, 1, 2, OuterStride<>(kMax)); });
  verify_accepted([&] { ColMajorOuter m(p, 2, 1, OuterStride<>(kMax)); });

  // Both strides at once.
  using Both = Map<MatrixXf, 0, Stride<Dynamic, Dynamic>>;
  verify_rejected([&] { Both m(p, 2, 2, Stride<Dynamic, Dynamic>(Index(1) << 30, Index(1) << 30)); });
  verify_accepted([&] { Both m(p, 2, 2, Stride<Dynamic, Dynamic>(Index(1) << 29, Index(1) << 29)); });

  // A Map with only an inner stride has the derived outer stride rows * innerStride.
  using InnerOnly = Map<MatrixXf, 0, InnerStride<>>;
  verify_rejected([&] { InnerOnly m(p, 2, 2, InnerStride<>(Index(1) << 30)); });
  verify_accepted([&] { InnerOnly m(p, 2, 2, InnerStride<>(Index(1) << 29)); });
  // A single column does not use the outer stride, so the vector near the limit is a valid Map.
  verify_accepted([&] { InnerOnly m(p, 2, 1, InnerStride<>(kMax)); });

  // Fixed sizes take the strides from the Stride argument.
  using Fixed = Map<Matrix2f, 0, OuterStride<>>;
  verify_rejected([&] { Fixed m(p, OuterStride<>(kMax)); });
  verify_accepted([&] { Fixed m(p, OuterStride<>(kMax - 1)); });

  // The accepted views address what they promise.
  StridedVector v(p, 3, InnerStride<>(kMax / 2));
  VERIFY_IS_EQUAL(v.innerStride(), kMax / 2);
  VERIFY_IS_EQUAL(v.size(), 3);
  Map<MatrixXf, 0, OuterStride<>> m(p, 2, 3, OuterStride<>((Index(1) << 30) - 1));
  VERIFY_IS_EQUAL(std::uintptr_t(&m.coeffRef(1, 2)) - std::uintptr_t(p),
                  std::uintptr_t(1 + 2 * ((std::uintptr_t(1) << 30) - 1)) * sizeof(float));
}

void test_derived_views() {
  float buffer[16] = {};
  float* p = buffer;

  // A reshape of a strided Map has outer stride rows * innerStride.
  Map<VectorXf, 0, InnerStride<>> v(p, 4, InnerStride<>(Index(1) << 29));
  auto reshaped = v.reshaped(2, 2);
  VERIFY_IS_EQUAL(reshaped.outerStride(), Index(1) << 30);
  VERIFY_IS_EQUAL(std::uintptr_t(&reshaped.coeffRef(0, 1)) - std::uintptr_t(p),
                  (std::uintptr_t(1) << 30) * sizeof(float));
  // The scanner's example, four coefficients at stride 2^30, never gets as far as the reshape.
  verify_rejected([&] { Map<VectorXf, 0, InnerStride<>> w(p, 4, InnerStride<>(Index(1) << 30)); });

  // The diagonal and the blocks of a valid Map stay within its extent.
  Map<MatrixXf, 0, OuterStride<>> m(p, 2, 2, OuterStride<>((Index(1) << 30) - 1));
  VERIFY_IS_EQUAL(m.diagonal().innerStride(), Index(1) << 30);
  VERIFY_IS_EQUAL(std::uintptr_t(&m.col(1).coeffRef(1)) - std::uintptr_t(p), (std::uintptr_t(1) << 30) * sizeof(float));
}

void test_complex_views() {
  std::complex<float> buffer[4] = {};
  std::complex<float>* p = buffer;
  using StridedComplex = Map<VectorXcf, 0, InnerStride<>>;

  // real() and imag() address floats, so their strides are twice the complex strides.
  StridedComplex ok(p, 2, InnerStride<>(Index(1) << 29));
  VERIFY_IS_EQUAL(ok.real().innerStride(), Index(1) << 30);
  VERIFY_IS_EQUAL(ok.imag().innerStride(), Index(1) << 30);
  StridedComplex big(p, 3, InnerStride<>((Index(1) << 29) + 1));
  verify_rejected([&] {
    auto r = big.real();
    EIGEN_UNUSED_VARIABLE(r);
  });
  verify_rejected([&] {
    auto r = big.imag();
    EIGEN_UNUSED_VARIABLE(r);
  });
  // With 2^30 complex coefficients the last imaginary part is at offset 2 * (2^30 - 1) + 1 = 2^31 - 1, the largest
  // Index. One more coefficient is out of range.
  const Index maxSize = Index(1) << 30;
  const Index tooBig = maxSize + 1;
  // The const real() and imag() are evaluated by a gather of m_data[2 * index + part].
  const Map<const VectorXcf> fine(p, maxSize);
  const Map<const VectorXcf> large(p, tooBig);
  verify_accepted([&] { internal::evaluator<decltype(fine.real())> e(fine.real()); });
  verify_accepted([&] { internal::evaluator<decltype(fine.imag())> e(fine.imag()); });
  verify_rejected([&] { internal::evaluator<decltype(large.real())> e(large.real()); });
  verify_rejected([&] { internal::evaluator<decltype(large.imag())> e(large.imag()); });

  // realView() doubles the inner dimension, and 2^31 does not fit.
  Map<VectorXcf> fineMutable(p, maxSize - 1);
  Map<VectorXcf> largeMutable(p, maxSize);
  verify_accepted([&] {
    auto r = fineMutable.realView();
    EIGEN_UNUSED_VARIABLE(r);
  });
  verify_rejected([&] {
    auto r = largeMutable.realView();
    EIGEN_UNUSED_VARIABLE(r);
  });
}

EIGEN_DECLARE_TEST(stride_extent_overflow) {
  CALL_SUBTEST_1(test_map());
  CALL_SUBTEST_2(test_derived_views());
  CALL_SUBTEST_3(test_complex_views());
}
