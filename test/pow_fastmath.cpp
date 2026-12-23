// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// pow is built with -ffast-math here. The flag promises the compiler that there are no NaNs and infinities, and it may
// fold any test for them. The kernels take a NaN apart as if it were a number: they have to find it by its bits, or it
// turns into an ordinary result. An infinite base is not checked, and neither is the sign of a zero, which the flag
// gives up.

#include "main.h"

#include <cstring>
#include <limits>
#include <vector>

enum class Class { NotANumber, Infinite, Zero, Finite };

// By bits, on values that come from memory.
template <typename T>
EIGEN_DONT_INLINE Class classify(const T* value) {
  using Bits = typename numext::get_integer_by_size<sizeof(T)>::unsigned_type;
  constexpr int kMantissaBits = std::numeric_limits<T>::digits - 1;
  constexpr Bits kInfinity = ((Bits(1) << (sizeof(T) * CHAR_BIT - 1 - kMantissaBits)) - 1) << kMantissaBits;
  Bits bits;
  std::memcpy(&bits, value, sizeof(T));
  bits &= Bits(~Bits(0)) >> 1;
  return bits > kInfinity    ? Class::NotANumber
         : bits == kInfinity ? Class::Infinite
         : bits == 0         ? Class::Zero
                             : Class::Finite;
}

template <typename T>
EIGEN_DONT_INLINE void array_pow(const ArrayX<T>& x, const ArrayX<T>& y, ArrayX<T>& z) {
  z = x.pow(y);
}
template <typename T>
EIGEN_DONT_INLINE void scalar_pow(const ArrayX<T>& x, const T* y, ArrayX<T>& z) {
  z = x.pow(*y);
}

template <typename T>
void pow_classes() {
  using L = std::numeric_limits<T>;
  const T inf = L::infinity(), nan = L::quiet_NaN();
  struct Case {
    T x, y;
    Class z;
  };
  const std::vector<Case> cases = {{nan, T(2.5), Class::NotANumber},
                                   {nan, T(-0.5), Class::NotANumber},
                                   {T(2), nan, Class::NotANumber},
                                   {T(0.3), nan, Class::NotANumber},
                                   {nan, nan, Class::NotANumber},
                                   {T(-2), T(0.5), Class::NotANumber},
                                   {T(-0.3), T(-2.2), Class::NotANumber},
                                   {T(0), T(2.5), Class::Zero},
                                   {T(0), T(-2.5), Class::Infinite},
                                   {T(2), inf, Class::Infinite},
                                   {T(2), -inf, Class::Zero},
                                   {T(0.5), inf, Class::Zero},
                                   {T(0.5), -inf, Class::Infinite},
                                   {T(2), T(2 * L::max_exponent), Class::Infinite},
                                   {T(2), T(4 * L::min_exponent), Class::Zero},
                                   {T(1.5), T(2.5), Class::Finite},
                                   {inf, T(2.5), Class::Infinite},
                                   {inf, T(-2.5), Class::Zero},
                                   // Integer exponents on both sides of the point where repeated squaring ends.
                                   {nan, T(5), Class::NotANumber},
                                   {inf, T(6), Class::Infinite},
                                   {-inf, T(5), Class::Infinite},
                                   {inf, T(-6), Class::Zero},
                                   {-inf, T(-5), Class::Zero},
                                   {T(0), T(6), Class::Zero},
                                   {T(0), T(-5), Class::Infinite},
                                   {nan, T(1000), Class::NotANumber},
                                   {inf, T(1000), Class::Infinite},
                                   {-inf, T(1001), Class::Infinite},
                                   {inf, T(-1000), Class::Zero},
                                   {-inf, T(-1001), Class::Zero},
                                   {T(0), T(1000), Class::Zero},
                                   {T(0), T(-1001), Class::Infinite},
                                   {T(-1.5), T(33), Class::Finite}};
  const Index size = internal::packet_traits<T>::size;
  const Index rows = size * (size + 1);
  ArrayX<T> x(rows), y(rows), z(rows);
  for (const Case& c : cases) {
    x.setConstant(T(1.25));
    y.setConstant(T(1.75));
    for (Index i = 0; i < size; ++i) {
      std::memcpy(&x(i), &c.x, sizeof(T));
      std::memcpy(&y(i), &c.y, sizeof(T));
      std::memcpy(&x((i + 1) * size + i), &c.x, sizeof(T));
      std::memcpy(&y((i + 1) * size + i), &c.y, sizeof(T));
    }
    for (bool scalar_exponent : {false, true}) {
      if (scalar_exponent)
        scalar_pow(x, &c.y, z);
      else
        array_pow(x, y, z);
      for (Index i = 0; i < size; ++i) {
        VERIFY(classify(&z(i)) == c.z);
        VERIFY(classify(&z((i + 1) * size + i)) == c.z);
      }
    }
  }
}

#if defined(EIGEN_VECTORIZE_AVX2) && defined(EIGEN_VECTORIZE_FMA) && \
    (!defined(EIGEN_VECTORIZE_AVX512) || defined(EIGEN_VECTORIZE_AVX512DQ))
constexpr bool kAccurateKernel = true;
#else
constexpr bool kAccurateKernel = false;
#endif

// The kernels recover rounding errors with sums that the flag allows the compiler to cancel. An error of 2^-53 in the
// logarithm grows to hundreds of ulp for large results. The generic kernel, without barriers, is not held to this.
template <typename T>
void pow_accuracy() {
  using Bits = typename numext::get_integer_by_size<sizeof(T)>::signed_type;
  using L = std::numeric_limits<T>;
  const Index rows = 4096;
  ArrayX<T> x(rows), y(rows), z(rows);
  for (Index i = 0; i < rows; ++i) {
    // Bases near 1 and far from it, and results over the whole normal range but its ends.
    const T limit = T(L::max_exponent - 4);
    const T log2_x = internal::random<T>(T(-1), T(1)) * (i % 2 ? T(1) : limit);
    x(i) = std::exp2(log2_x);
    y(i) = internal::random<T>(-limit, limit) / numext::maxi(T(0.5), numext::abs(log2_x));
  }
  array_pow(x, y, z);
  for (Index i = 0; i < rows; ++i) {
    const T expected = T(std::pow(static_cast<long double>(x(i)), static_cast<long double>(y(i))));
    const Bits distance = numext::bit_cast<Bits>(z(i)) - numext::bit_cast<Bits>(expected);
    if (distance < -2 || distance > 2) {
      std::cerr << "pow(" << x(i) << ", " << y(i) << ") is off by " << distance << " ulp\n";
      VERIFY(false && "pow is inaccurate with -ffast-math");
    }
  }
}

EIGEN_DECLARE_TEST(pow_fastmath) {
  CALL_SUBTEST_1(pow_classes<float>());
  CALL_SUBTEST_2(pow_classes<double>());
  if (kAccurateKernel) {
    CALL_SUBTEST_1(pow_accuracy<float>());
    CALL_SUBTEST_2(pow_accuracy<double>());
  }
}
