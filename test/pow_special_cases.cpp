// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Cases of pow that random arguments do not reach: exact powers and halfway cases, special values in every rounding
// mode, and flush-to-zero modes. Each one was wrong in some vectorized kernel at some time.

#include "main.h"
#include "fp_control.h"

#include <cfenv>
#include <limits>
#include <vector>

#if EIGEN_COMP_CLANG
#pragma STDC FENV_ACCESS ON
#endif

// The AVX2 and AVX-512 kernels promise more than the generic one.
#if defined(EIGEN_VECTORIZE_AVX2) && defined(EIGEN_VECTORIZE_FMA) && \
    (!defined(EIGEN_VECTORIZE_AVX512) || defined(EIGEN_VECTORIZE_AVX512DQ))
constexpr bool kAccurateKernel = true;
#else
constexpr bool kAccurateKernel = false;
#endif

class ScopedRoundingMode {
 public:
  explicit ScopedRoundingMode(int mode) : m_saved(std::fegetround()) { m_supported = std::fesetround(mode) == 0; }
  ~ScopedRoundingMode() { std::fesetround(m_saved); }
  bool supported() const { return m_supported; }

 private:
  int m_saved;
  bool m_supported;
};

const std::vector<int>& rounding_modes() {
  static const std::vector<int> modes = {
      FE_TONEAREST,
#ifdef FE_DOWNWARD
      FE_DOWNWARD,
#endif
#ifdef FE_UPWARD
      FE_UPWARD,
#endif
#ifdef FE_TOWARDZERO
      FE_TOWARDZERO,
#endif
  };
  return modes;
}

// Calls, so that no operation moves across a change of the rounding mode.
template <typename T>
EIGEN_DONT_INLINE void array_pow(const ArrayX<T>& x, const ArrayX<T>& y, ArrayX<T>& z) {
  z = x.pow(y);
}
template <typename T>
EIGEN_DONT_INLINE void scalar_pow(const ArrayX<T>& x, T y, ArrayX<T>& z) {
  z = x.pow(y);
}

template <typename T>
bool same_value(T a, T b) {
  if ((numext::isnan)(a) || (numext::isnan)(b)) return (numext::isnan)(a) && (numext::isnan)(b);
  return a == b && bool(numext::signbit(a)) == bool(numext::signbit(b));
}

// The distance of two finite numbers of the same sign in units in the last place.
template <typename T>
double ulp_distance(T a, T b) {
  if (same_value(a, b)) return 0;
  if (!(numext::isfinite)(a) || !(numext::isfinite)(b)) return std::numeric_limits<double>::infinity();
  const T magnitude = numext::maxi(numext::abs(b), (std::numeric_limits<T>::min)());
  const T ulp = magnitude - numext::nextafter(magnitude, T(0));
  return double(numext::abs(a - b)) / double(ulp);
}

template <typename T>
struct PowCase {
  T x, y, z;
};

// Results that do not depend on the rounding mode.
template <typename T>
std::vector<PowCase<T>> exact_cases() {
  using L = std::numeric_limits<T>;
  const T inf = L::infinity(), nan = L::quiet_NaN(), largest = (L::max)(), smallest = (L::denorm_min)();
  std::vector<PowCase<T>> cases;
  // x^1 = x. An error of any size in the direction of the rounding would take the largest finite number to infinity.
  for (T x : {largest, (L::min)(), (L::min)() * T(0.75), smallest, T(1) + L::epsilon(), T(1) - L::epsilon() / 2, T(3.3),
              T(1e30), T(1e-30), inf, T(0)}) {
    cases.push_back({x, T(1), x});
    cases.push_back({-x, T(1), -x});
  }
  for (T x : {T(0), T(-0.0), T(0.3), T(-7), largest, inf, -inf, nan}) {
    cases.push_back({x, T(0), T(1)});
    cases.push_back({x, T(-0.0), T(1)});
  }
  // The parity of an exponent near or above 2^digits, where y / 2 plus almost 1/2 need not be exact.
  const T limit = T(numext::uint64_t(1) << L::digits);
  const T even[] = {T(2), limit / 4, limit / 2, limit / 2 + 2, limit - 2, limit, limit + 2, limit * 8, largest};
  const T odd[] = {T(3), limit / 4 + 1, limit / 2 - 1, limit / 2 + 1, limit - 1};
  for (T y : even) {
    for (T sign : {T(1), T(-1)}) {
      cases.push_back({sign * T(0), y, T(0)});
      cases.push_back({sign * T(0), -y, inf});
      cases.push_back({sign * inf, y, inf});
      cases.push_back({sign * inf, -y, T(0)});
      cases.push_back({sign, y, T(1)});
      cases.push_back({sign, -y, T(1)});
    }
  }
  for (T y : odd) {
    for (T sign : {T(1), T(-1)}) {
      cases.push_back({sign * T(0), y, sign * T(0)});
      cases.push_back({sign * T(0), -y, sign * inf});
      cases.push_back({sign * inf, y, sign * inf});
      cases.push_back({sign * inf, -y, sign * T(0)});
      cases.push_back({sign, y, sign});
      cases.push_back({sign, -y, sign});
    }
  }
  // An infinite exponent. The result is infinite, not a large number rounded toward zero.
  for (T sign : {T(1), T(-1)}) {
    for (T x : {T(1.5), T(1) + L::epsilon(), largest, inf}) {
      cases.push_back({sign * x, inf, inf});
      cases.push_back({sign * x, -inf, T(0)});
    }
    for (T x : {T(0.5), T(1) - L::epsilon() / 2, smallest, T(0)}) {
      cases.push_back({sign * x, inf, T(0)});
      cases.push_back({sign * x, -inf, inf});
    }
    cases.push_back({sign, inf, T(1)});
    cases.push_back({sign, -inf, T(1)});
  }
  for (T x : {T(-0.5), T(-2), -largest, -smallest}) {
    cases.push_back({x, T(0.5), nan});
    cases.push_back({x, limit / 4 + T(0.5), nan});
  }
  cases.push_back({nan, T(1), nan});
  cases.push_back({nan, T(2.5), nan});
  cases.push_back({T(2), nan, nan});
  cases.push_back({T(-2), nan, nan});
  cases.push_back({T(1), nan, T(1)});
  return cases;
}

template <typename T>
void exact_cases_in_all_rounding_modes() {
  ScopedFlushToZero gradual(FlushToZeroMode::None);
  const std::vector<PowCase<T>> cases = exact_cases<T>();
  const Index size = internal::packet_traits<T>::size;
  // Every case fills a packet, and shares one with ordinary lanes at each position.
  const Index rows = size * (size + 1);
  ArrayX<T> x(rows), y(rows), z(rows), z_scalar(rows);
  for (int mode : rounding_modes()) {
    for (const PowCase<T>& c : cases) {
      x.setConstant(T(1.25));
      y.setConstant(T(1.75));
      for (Index i = 0; i < size; ++i) {
        x(i) = x((i + 1) * size + i) = c.x;
        y(i) = y((i + 1) * size + i) = c.y;
      }
      bool supported;
      {
        ScopedRoundingMode rounding(mode);
        supported = rounding.supported();
        array_pow(x, y, z);
        scalar_pow(x, c.y, z_scalar);
      }
      if (!supported) continue;
      bool success = true;
      for (Index i = 0; i < size; ++i) {
        const Index mixed = (i + 1) * size + i;
        success = success && same_value(z(i), c.z) && same_value(z(mixed), c.z);
        success = success && same_value(z_scalar(i), c.z) && same_value(z_scalar(mixed), c.z);
      }
      if (!success)
        std::cout << "rounding mode " << mode << ": pow(" << c.x << ", " << c.y << ") = " << z(0) << ", " << z(size)
                  << ", " << z_scalar(0) << ", " << z_scalar(size) << " instead of " << c.z << std::endl;
      VERIFY(success);
    }
  }
}

// An odd power of a negative number beyond the range. Rounding |x|^y and setting the sign after it gives the wrong one
// of the two neighbours in the modes that round up or down.
template <typename T, typename Exponent>
EIGEN_DONT_INLINE void common_exponent_pow(const ArrayX<T>& x, Exponent y, ArrayX<T>& z) {
  z = x.pow(y);
}
template <typename T, typename Exponent>
void negative_overflow_in_all_rounding_modes() {
  ScopedFlushToZero gradual(FlushToZeroMode::None);
  const T largest = (std::numeric_limits<T>::max)(), inf = std::numeric_limits<T>::infinity();
  // Both sides of the exponents where a kernel takes over from repeated squaring.
  for (int y : {63, 401, 1001, 4095}) {
    const ArrayX<T> x = ArrayX<T>::Constant(5 * internal::packet_traits<T>::size, T(-1e30));
    ArrayX<T> z(x.size());
    for (int mode : rounding_modes()) {
      bool supported;
      {
        ScopedRoundingMode rounding(mode);
        supported = rounding.supported();
        common_exponent_pow(x, Exponent(y), z);
      }
      if (!supported) continue;
      T expected = -inf;
#ifdef FE_UPWARD
      if (mode == FE_UPWARD) expected = -largest;
#endif
#ifdef FE_TOWARDZERO
      if (mode == FE_TOWARDZERO) expected = -largest;
#endif
      if (!(z == expected).all())
        std::cout << "rounding mode " << mode << ": pow(" << x(0) << ", " << y << ") = " << z(0) << std::endl;
      VERIFY((z == expected).all());
    }
  }
}

// A directed rounding mode may cost a few units, not the reduction of the argument.
template <typename T>
void accuracy_in_all_rounding_modes() {
  ScopedFlushToZero gradual(FlushToZeroMode::None);
  const Index size = 1024;
  const double max_exponent = double(std::numeric_limits<T>::max_exponent - 2);
  ArrayX<T> x(size), y(size), nearest(size), directed(size);
  for (int range = 0; range < 3; ++range) {
    for (Index i = 0; i < size; ++i) {
      // Ordinary bases, bases of any magnitude, and bases near one with a large exponent.
      const double log2_x = internal::random<double>(-1, 1) * (range == 0 ? 8. : range == 1 ? max_exponent : 1e-3);
      x(i) = T(std::exp2(log2_x));
      const double log2_result = internal::random<double>(-1, 1) * max_exponent;
      y(i) = range == 0 ? T(internal::random<double>(-8, 8)) : T(log2_result / log2_x);
      if (!(numext::isfinite)(y(i)) || x(i) == T(1)) y(i) = T(1.5);
    }
    array_pow(x, y, nearest);
    for (int mode : rounding_modes()) {
      {
        ScopedRoundingMode rounding(mode);
        if (!rounding.supported()) continue;
        array_pow(x, y, directed);
      }
      double worst = 0;
      Index where = 0;
      for (Index i = 0; i < size; ++i) {
        if (nearest(i) < (std::numeric_limits<T>::min)() || !(numext::isfinite)(nearest(i))) continue;
        const double distance = ulp_distance(directed(i), nearest(i));
        if (!(distance <= worst)) {
          worst = distance;
          where = i;
        }
      }
      const double allowed = kAccurateKernel ? 2 : 32;
      if (!(worst <= allowed))
        std::cout << "rounding mode " << mode << ": pow(" << x(where) << ", " << y(where) << ") = " << directed(where)
                  << ", to nearest " << nearest(where) << ", " << worst << " ulp" << std::endl;
      VERIFY(worst <= allowed);
    }
  }
}

// Exact powers and powers exactly halfway between two numbers: n^power 2^e with an odd n^power of at most digits + 1
// bits.
template <typename T>
void exact_powers_and_ties() {
  ScopedFlushToZero gradual(FlushToZeroMode::None);
  using L = std::numeric_limits<T>;
  const Index size = 2048;
  const double allowed = kAccurateKernel ? 0 : 8;
  const double allowed_directed = kAccurateKernel ? 1 : 8;
  ArrayX<T> x(size), y(size), z(size), expected(size);
  ArrayX<bool> exact(size);
  for (int power : {2, 3, 4, 5}) {
    const int bits = (L::digits + 1) / power;
    // 2^(power scale) is at least half the smallest subnormal, so that expected() below is rounded once.
    const int smallest_scale = -((L::digits + 1 - L::min_exponent) / power);
    for (int scale : {smallest_scale, smallest_scale + 1, 0, 20}) {
      for (bool half_power : {false, true}) {
        for (Index i = 0; i < size; ++i) {
          const int width = i % 2 == 0 ? bits : internal::random<int>(2, bits);
          const numext::uint64_t n = 2 * internal::random<numext::uint64_t>(numext::uint64_t(1) << (width - 2),
                                                                            (numext::uint64_t(1) << (width - 1)) - 1) +
                                     1;
          numext::uint64_t product = n;
          for (int k = 1; k < power; ++k) product *= n;
          expected(i) = std::ldexp(T(product), power * scale);
          exact(i) = expected(i) >= (L::min)() && (product >> L::digits) == 0;
          x(i) = std::ldexp(T(n), scale);
          y(i) = T(power);
          // (n^2)^(power / 2) = n^power
          const T square = x(i) * x(i);
          if (half_power && 2 * width <= L::digits && square >= (L::min)()) {
            x(i) = square;
            y(i) = T(power) / 2;
          }
        }
        array_pow(x, y, z);
        for (Index i = 0; i < size; ++i) {
          const double distance = ulp_distance(z(i), expected(i));
          if (!(distance <= allowed))
            std::cout << "pow(" << x(i) << ", " << y(i) << ") = " << z(i) << " instead of " << expected(i) << std::endl;
          VERIFY(distance <= allowed);
        }
        // In a directed rounding mode a tiny error can move an exact power to its neighbour, but no further.
        for (int mode : rounding_modes()) {
          {
            ScopedRoundingMode rounding(mode);
            if (!rounding.supported()) continue;
            array_pow(x, y, z);
          }
          for (Index i = 0; i < size; ++i) {
            if (!exact(i)) continue;
            const double distance = ulp_distance(z(i), expected(i));
            if (!(distance <= allowed_directed))
              std::cout << "rounding mode " << mode << ": pow(" << x(i) << ", " << y(i) << ") = " << z(i)
                        << " instead of " << expected(i) << std::endl;
            VERIFY(distance <= allowed_directed);
          }
        }
      }
    }
  }
}

// Flush-to-zero modes leave normal numbers alone.
template <typename T>
void normal_results_in_flush_to_zero_mode() {
  using L = std::numeric_limits<T>;
  const Index size = 1024;
  ArrayX<T> x(size), y(size), gradual(size), flushed(size);
  for (Index i = 0; i < size; ++i) {
    x(i) = T(std::exp2(internal::random<double>(-1, 1) * (L::max_exponent - 2)));
    y(i) = i % 4 == 0 ? T(1) : T(internal::random<double>(-1.5, 1.5));
  }
  {
    ScopedFlushToZero mode(FlushToZeroMode::None);
    array_pow(x, y, gradual);
  }
  for (FlushToZeroMode requested : {FlushToZeroMode::Results, FlushToZeroMode::Inputs, FlushToZeroMode::Both}) {
    {
      ScopedFlushToZero mode(requested);
      array_pow(x, y, flushed);
    }
    for (Index i = 0; i < size; ++i) {
      if (gradual(i) >= (L::min)()) VERIFY(same_value(flushed(i), gradual(i)));
    }
  }
}

EIGEN_DECLARE_TEST(pow_special_cases) {
  std::cout.precision(17);
  CALL_SUBTEST_1(exact_cases_in_all_rounding_modes<float>());
  CALL_SUBTEST_2(exact_cases_in_all_rounding_modes<double>());
  CALL_SUBTEST_1((negative_overflow_in_all_rounding_modes<float, float>()));
  CALL_SUBTEST_1((negative_overflow_in_all_rounding_modes<float, int>()));
  CALL_SUBTEST_2((negative_overflow_in_all_rounding_modes<double, double>()));
  CALL_SUBTEST_2((negative_overflow_in_all_rounding_modes<double, int>()));
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_3(accuracy_in_all_rounding_modes<float>());
    CALL_SUBTEST_4(accuracy_in_all_rounding_modes<double>());
    CALL_SUBTEST_5(exact_powers_and_ties<float>());
    CALL_SUBTEST_6(exact_powers_and_ties<double>());
    CALL_SUBTEST_7(normal_results_in_flush_to_zero_mode<float>());
    CALL_SUBTEST_8(normal_results_in_flush_to_zero_mode<double>());
  }
}
