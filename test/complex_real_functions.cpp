// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// abs, abs2 and arg of complex expressions, whose result packets take two complex packets each.

#include "main.h"
#include "fp_control.h"

// Equal in class, sign of zero and, for finite values, within max_ulps of the scalar function.
template <typename Real>
bool close_to_scalar(Real actual, Real expected, int max_ulps) {
  if ((numext::isnan)(expected)) return (numext::isnan)(actual);
  if ((numext::isinf)(expected) || numext::is_exactly_zero(expected))
    return numext::equal_strict(actual, expected) && std::signbit(actual) == std::signbit(expected);
  const Real magnitude = numext::abs(expected);
  const Real next = numext::nextafter(magnitude, NumTraits<Real>::infinity());
  const Real spacing = (numext::isinf)(next) ? magnitude - numext::nextafter(magnitude, Real(0)) : next - magnitude;
  return std::signbit(actual) == std::signbit(expected) && numext::abs(actual - expected) <= Real(max_ulps) * spacing;
}

// kUlps is the largest accepted distance from the scalar result, in units in the last place of that result.
struct AbsRef {
  static constexpr int kUlps = 3;
  template <typename Scalar>
  typename NumTraits<Scalar>::Real operator()(const Scalar& x) const {
    return numext::abs(x);
  }
};
struct Abs2Ref {
  static constexpr int kUlps = 2;
  template <typename Scalar>
  typename NumTraits<Scalar>::Real operator()(const Scalar& x) const {
    return numext::abs2(x);
  }
};
struct ArgRef {
  static constexpr int kUlps = 8;
  template <typename Scalar>
  typename NumTraits<Scalar>::Real operator()(const Scalar& x) const {
    return numext::arg(x);
  }
};

template <typename Result, typename Input, typename Ref>
void verify_coeffs(const Result& actual, const Input& x, const Ref& ref) {
  VERIFY_IS_EQUAL(actual.rows(), x.rows());
  VERIFY_IS_EQUAL(actual.cols(), x.cols());
  for (Index j = 0; j < x.cols(); ++j)
    for (Index i = 0; i < x.rows(); ++i) VERIFY(close_to_scalar(actual.coeff(i, j), ref(x.coeff(i, j)), Ref::kUlps));
}

template <typename Input>
void verify_all(const Input& x) {
  using RealScalar = typename NumTraits<typename Input::Scalar>::Real;
  using Result = Array<RealScalar, Input::RowsAtCompileTime, Input::ColsAtCompileTime, Input::PlainObject::Options>;
  Result result(x.rows(), x.cols());
  result = x.abs();
  verify_coeffs(result, x, AbsRef());
  result = x.abs2();
  verify_coeffs(result, x, Abs2Ref());
  result = x.arg();
  verify_coeffs(result, x, ArgRef());
}

template <typename Scalar>
void split_special_values() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  const RealScalar min = (numext::numeric_limits<RealScalar>::min)();
  const int e = NumTraits<RealScalar>::max_exponent() / 2 - 4;
  const RealScalar large = numext::ldexp(RealScalar(1), e);
  const RealScalar small = numext::ldexp(RealScalar(1), -e);
  // Every result of these values is finite.
  std::vector<RealScalar> values = {RealScalar(0),
                                    min,
                                    small,
                                    RealScalar(0.75) * small,
                                    RealScalar(1.5) * small,
                                    numext::sqrt(min),
                                    RealScalar(0.5),
                                    RealScalar(1),
                                    RealScalar(3),
                                    large,
                                    RealScalar(0.75) * large,
                                    RealScalar(1.5) * large};
  const RealScalar inf = NumTraits<RealScalar>::infinity();
  const RealScalar max = NumTraits<RealScalar>::highest();
  const RealScalar denorm = numext::numeric_limits<RealScalar>::denorm_min();
  values.insert(values.end(), {denorm, RealScalar(3) * denorm, RealScalar(0.5) * min, numext::sqrt(max),
                               max / RealScalar(2), max, inf, NumTraits<RealScalar>::quiet_NaN()});
  const std::size_t positive = values.size();
  for (std::size_t i = 0; i < positive; ++i) values.push_back(-values[i]);
  const Index n = Index(values.size());
  Array<Scalar, Dynamic, 1> x(n * n);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < n; ++j) x(i * n + j) = Scalar(values[std::size_t(i)], values[std::size_t(j)]);
  // Each pair lands in every lane.
  for (Index offset = 0; offset < 2 * internal::packet_traits<RealScalar>::size; ++offset) {
    verify_all(x.tail(x.size() - offset));
    Array<Scalar, Dynamic, 1> shifted(x.size() + offset);
    shifted.head(offset).setZero();
    shifted.tail(x.size()) = x;
    verify_all(shifted);
  }
}

// The larger component just above and below the lower scaling threshold of abs, the smaller around sqrt(min) / 2,
// where its square underflows, in the default floating-point mode and with subnormals flushed.
template <typename Scalar>
void split_flushed_squares() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  const int s = (NumTraits<RealScalar>::max_exponent() - NumTraits<RealScalar>::digits() - 2) / 2;
  const RealScalar half_root = numext::sqrt((numext::numeric_limits<RealScalar>::min)()) / RealScalar(2);
  std::vector<Scalar> values;
  for (int e = -s - 14; e <= -s + 2; ++e)
    for (double f : {1.0, 1.0000152587890625, 1.5, 1.9999})
      for (double g : {0.75, 0.9999, 1.0, 1.4142, 1.9999, 3.9, 63.7}) {
        const RealScalar m = numext::ldexp(RealScalar(f), e), n = RealScalar(g) * half_root;
        values.push_back(Scalar(m, n));
        values.push_back(Scalar(-n, m));
      }
  if (sizeof(RealScalar) == sizeof(float))
    values.push_back(Scalar(numext::ldexp(RealScalar(0x1000004), -84), numext::ldexp(RealScalar(0x1fff612), -88)));
  const Index size = Index(values.size());
  const Map<const Array<Scalar, Dynamic, 1>> x(values.data(), size);
  Array<RealScalar, Dynamic, 1> expected(size), actual(size);
  for (Index i = 0; i < size; ++i) expected(i) = numext::abs(x(i));
  for (FlushToZeroMode mode : {FlushToZeroMode::None, FlushToZeroMode::Results, FlushToZeroMode::Both}) {
    {
      ScopedFlushToZero scope(mode);
      actual = x.abs();
    }
    for (Index i = 0; i < size; ++i) VERIFY(close_to_scalar(actual(i), expected(i), AbsRef::kUlps));
  }
}

// Packets and scalars can round abs differently. Searches with the position return the first of equal values, and never
// a coefficient whose abs is smaller than that of another one in both.
// A lane has the same bits whatever the other lanes of its packet hold.
template <typename Scalar>
void split_lane_independence() {
#ifndef __FAST_MATH__
  using RealScalar = typename NumTraits<Scalar>::Real;
  constexpr int kSize = internal::packet_traits<RealScalar>::size;
  using Vec = Array<Scalar, kSize, 1>;
  const RealScalar inf = NumTraits<RealScalar>::infinity(), nan = NumTraits<RealScalar>::quiet_NaN();
  const RealScalar tiny = std::numeric_limits<RealScalar>::denorm_min();
  const Vec x = Vec::Random();
  const Array<RealScalar, kSize, 1> expected = x.abs();
  for (const Scalar& special : {Scalar(inf, 1), Scalar(1, nan), Scalar(NumTraits<RealScalar>::highest(), 1),
                                Scalar(tiny, 0), Scalar(0, (std::numeric_limits<RealScalar>::min)()), Scalar(0, 0)}) {
    for (int lane = 0; lane < kSize; ++lane) {
      Vec y = x;
      y(lane) = special;
      const Array<RealScalar, kSize, 1> actual = y.abs();
      for (int i = 0; i < kSize; ++i) VERIFY(i == lane || numext::equal_strict(actual(i), expected(i)));
    }
  }
#endif
}

// Searches of vectors in every NaN mode. The value is the scalar one at the index.
template <typename Scalar>
void split_vector_searches() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  for (Index size = 1; size <= 300; size += size < 70 ? 1 : 23) {
    Array<Scalar, Dynamic, 1> x = Array<Scalar, Dynamic, 1>::Random(size);
    const Index p = internal::random<Index>(0, size - 1), q = internal::random<Index>(0, size - 1);
    x(p) = x(q) = Scalar(3, 4);
    Index index = -1;
    RealScalar found = x.abs().maxCoeff(&index);
    VERIFY_IS_EQUAL(found, numext::abs(x(index)));
    VERIFY_IS_EQUAL(index, numext::mini(p, q));
    found = x.abs2().maxCoeff(&index);
    VERIFY_IS_EQUAL(found, numext::abs2(x(index)));
    VERIFY_IS_EQUAL(index, numext::mini(p, q));
    x(p) = x(q) = Scalar(0, 0);
    VERIFY_IS_EQUAL(x.abs().minCoeff(&index), RealScalar(0));
    VERIFY_IS_EQUAL(index, numext::mini(p, q));
    VERIFY_IS_EQUAL(x.abs2().minCoeff(&index), RealScalar(0));
    VERIFY_IS_EQUAL(index, numext::mini(p, q));
#ifndef __FAST_MATH__
    // |(inf, NaN)| is inf and |(NaN, 1)| is NaN.
    if (p == q) continue;
    const RealScalar inf = NumTraits<RealScalar>::infinity(), nan = NumTraits<RealScalar>::quiet_NaN();
    x(p) = Scalar(inf, nan);
    x(q) = Scalar(nan, 1);
    VERIFY((numext::isnan)(x.abs().template maxCoeff<PropagateNaN>(&index)));
    VERIFY_IS_EQUAL(index, q);
    VERIFY((numext::isinf)(x.abs().template maxCoeff<PropagateNumbers>(&index)));
    VERIFY_IS_EQUAL(index, p);
#endif
  }
}

template <typename Xpr>
void split_search(Xpr x) {
  using Scalar = typename Xpr::Scalar;
  using RealScalar = typename NumTraits<Scalar>::Real;
  // Positions are indices in storage order.
  auto coeffs = x.template reshaped<AutoOrder>();
  const auto max_index = [&x]() {
    Index row = -1, col = -1;
    x.abs().maxCoeff(&row, &col);
    return Xpr::IsRowMajor ? row * x.cols() + col : col * x.rows() + row;
  };
  const auto packet_abs = [](const Scalar& value) -> RealScalar {
    return Array<Scalar, 16, 1>::Constant(value).abs().eval()(0);
  };
  const Index p = internal::random<Index>(0, x.size() - 1), q = internal::random<Index>(0, x.size() - 1);

  // The packet and the scalar abs of `a` differ for complex<float>, where `ulp` is the spacing of its components.
  const RealScalar ulp = numext::ldexp(RealScalar(1), -24);
  const Scalar a = Scalar(RealScalar(-0xe797b5), RealScalar(-0xbd3aaa)) * ulp;
  for (const Scalar& value : {a, internal::random<Scalar>()}) {
    x.setZero();
    coeffs(p) = coeffs(q) = value;
    VERIFY_IS_EQUAL(max_index(), numext::mini(p, q));
    x.setConstant(value);
    VERIFY_IS_EQUAL(max_index(), 0);
    Index row = -1, col = -1;
    x.abs().minCoeff(&row, &col);
    VERIFY(row == 0 && col == 0);
  }

  // Nearly equal values, also with one of them at coefficient 0.
  const Scalar b = a + Scalar(RealScalar(internal::random<int>(-4, 4)), RealScalar(internal::random<int>(-4, 4))) * ulp;
  for (Index first : {Index(0), p}) {
    x.setZero();
    coeffs(first) = a;
    coeffs(q) = b;
    const Index best = max_index();
    VERIFY(best == first || best == q);
    const Scalar found = coeffs(best), other = coeffs(first + q - best);
    VERIFY(numext::abs(found) >= numext::abs(other) || packet_abs(found) >= packet_abs(other));
  }
}

template <typename Scalar>
void split_searches() {
  for (int trial = 0; trial < 200; ++trial) {
    const Index rows = internal::random<Index>(1, 70), cols = internal::random<Index>(1, 6);
    split_search(Array<Scalar, Dynamic, 1>(rows));
    // Blocks without linear access.
    Array<Scalar, Dynamic, Dynamic, ColMajor> col_major(rows + 1, cols);
    split_search(col_major.topRows(rows));
    Array<Scalar, Dynamic, Dynamic, RowMajor> row_major(cols, rows + 1);
    split_search(row_major.leftCols(rows));
  }
}

template <typename Scalar, int StorageOrder>
void split_layouts() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Mat = Array<Scalar, Dynamic, Dynamic, StorageOrder>;
  using Vec = Array<Scalar, Dynamic, 1>;
  for (Index n = 0; n <= 40; ++n) {
    Vec storage = Vec::Random(2 * n + 4);
    for (Index offset = 0; offset < 4; ++offset) {
      verify_all(Map<Vec>(storage.data() + offset, n));
      verify_all(Map<Vec, 0, InnerStride<2>>(storage.data() + offset, n));
    }
    if (n == 0) continue;
    // The shortest vectors are reduced without packets.
    const Map<Vec> x(storage.data(), n);
    RealScalar sum(0), largest(0);
    for (Index i = 0; i < n; ++i) {
      const RealScalar modulus = numext::abs(x(i));
      sum += modulus;
      largest = numext::maxi(largest, modulus);
    }
    VERIFY_IS_APPROX(x.abs().sum(), sum);
    VERIFY_IS_APPROX(x.abs().maxCoeff(), largest);
    VERIFY_IS_APPROX(storage.abs().head(n).sum(), sum);
  }
  const Index rows = internal::random<Index>(1, 40), cols = internal::random<Index>(1, 40);
  const Mat m = Mat::Random(rows, cols), other = Mat::Random(rows, cols);
  verify_all(m);
  verify_all(m.block(rows / 3, cols / 3, rows - rows / 3, cols - cols / 3));

  Array<RealScalar, Dynamic, Dynamic, StorageOrder> result, expected;
  // Arguments that are expressions.
  result = (m - other).abs();
  expected = (m - other).eval().abs();
  VERIFY_IS_APPROX(result.matrix(), expected.matrix());
  result = m.conjugate().arg();
  expected = -m.arg();
  VERIFY_IS_APPROX(result.matrix(), expected.matrix());
  result = (m * Scalar(2, 1)).abs2();
  expected = m.abs2() * RealScalar(5);
  VERIFY_IS_APPROX(result.matrix(), expected.matrix());
  // A storage order opposite to that of the argument.
  Array<RealScalar, Dynamic, Dynamic, StorageOrder == RowMajor ? ColMajor : RowMajor> transposed_order = m.abs();
  VERIFY_IS_APPROX(transposed_order.matrix(), m.abs().eval().matrix());

  // Reductions and visitors against the same on the stored values.
  Array<RealScalar, Dynamic, Dynamic, StorageOrder> a(rows, cols);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) a(i, j) = numext::abs(m(i, j));
  Index row = -1, col = -1;
  const RealScalar biggest = m.abs().maxCoeff(&row, &col);
  VERIFY_IS_APPROX(biggest, a.maxCoeff());
  VERIFY_IS_APPROX(a(row, col), a.maxCoeff());
  VERIFY_IS_APPROX(m.abs().maxCoeff(), a.maxCoeff());
  VERIFY_IS_APPROX(m.abs().sum(), a.sum());
  VERIFY_IS_APPROX(m.matrix().template lpNorm<1>(), a.sum());
  VERIFY_IS_APPROX(m.abs().colwise().sum().matrix(), a.colwise().sum().matrix());
  VERIFY_IS_APPROX(m.abs().rowwise().sum().matrix(), a.rowwise().sum().matrix());
  VERIFY_IS_APPROX(m.abs2().colwise().maxCoeff().matrix(), a.square().colwise().maxCoeff().matrix());
  const Index k = internal::random<Index>(0, (std::min)(rows, cols) - 1);
  VERIFY_IS_APPROX(m.bottomRightCorner(rows - k, cols - k).abs().maxCoeff(&row, &col),
                   a.bottomRightCorner(rows - k, cols - k).maxCoeff());
  VERIFY_IS_APPROX(a(k + row, k + col), a.bottomRightCorner(rows - k, cols - k).maxCoeff());
}

template <typename Scalar>
void split_fixed_sizes() {
  verify_all(Array<Scalar, 1, 1>::Random().eval());
  verify_all(Array<Scalar, 2, 1>::Random().eval());
  verify_all(Array<Scalar, 3, 1>::Random().eval());
  verify_all(Array<Scalar, 4, 1>::Random().eval());
  verify_all(Array<Scalar, 8, 1>::Random().eval());
  verify_all(Array<Scalar, 3, 3>::Random().eval());
  verify_all(Array<Scalar, 8, 7, RowMajor>::Random().eval());
}

template <typename Scalar>
struct split_is_used {
  using RealScalar = typename NumTraits<Scalar>::Real;
  using Vec = Array<Scalar, Dynamic, 1>;
  template <typename Xpr>
  static constexpr bool packets() {
    return bool(internal::evaluator<Xpr>::Flags & PacketAccessBit);
  }
  static void run() {
    STATIC_CHECK((packets<decltype(std::declval<Vec>().abs())>() == bool(internal::packet_traits<Scalar>::HasRealAbs)));
    STATIC_CHECK(
        (packets<decltype(std::declval<Vec>().abs2())>() == bool(internal::packet_traits<Scalar>::HasRealAbs2)));
#ifndef __FAST_MATH__
    STATIC_CHECK((packets<decltype(std::declval<Vec>().arg())>() ==
                  bool(internal::packet_traits<Scalar>::HasRealArg && internal::packet_traits<RealScalar>::HasATan)));
#else
    STATIC_CHECK((!packets<decltype(std::declval<Vec>().arg())>()));
#endif
  }
};

EIGEN_DECLARE_TEST(complex_real_functions) {
  STATIC_CHECK((!internal::split_complex_op<internal::scalar_abs_op<std::complex<long double>>>::Vectorizable));
  split_is_used<std::complex<float>>::run();
  split_is_used<std::complex<double>>::run();
#if defined(EIGEN_VECTORIZE_SSE2) || (defined(EIGEN_VECTORIZE_NEON) && EIGEN_ARCH_ARM64)
  STATIC_CHECK((internal::packet_traits<std::complex<float>>::HasRealAbs));
  STATIC_CHECK((internal::packet_traits<std::complex<double>>::HasRealAbs));
#endif

  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(split_special_values<std::complex<float>>());
    CALL_SUBTEST_1(split_flushed_squares<std::complex<float>>());
    CALL_SUBTEST_1(split_searches<std::complex<float>>());
    CALL_SUBTEST_1(split_vector_searches<std::complex<float>>());
    CALL_SUBTEST_1(split_lane_independence<std::complex<float>>());
    CALL_SUBTEST_1((split_layouts<std::complex<float>, ColMajor>()));
    CALL_SUBTEST_1((split_layouts<std::complex<float>, RowMajor>()));
    CALL_SUBTEST_1(split_fixed_sizes<std::complex<float>>());
    CALL_SUBTEST_2(split_special_values<std::complex<double>>());
    CALL_SUBTEST_2(split_flushed_squares<std::complex<double>>());
    CALL_SUBTEST_2(split_searches<std::complex<double>>());
    CALL_SUBTEST_2(split_vector_searches<std::complex<double>>());
    CALL_SUBTEST_2(split_lane_independence<std::complex<double>>());
    CALL_SUBTEST_2((split_layouts<std::complex<double>, ColMajor>()));
    CALL_SUBTEST_2((split_layouts<std::complex<double>, RowMajor>()));
    CALL_SUBTEST_2(split_fixed_sizes<std::complex<double>>());
  }
}
