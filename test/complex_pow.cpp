// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

#include "main.h"

// Powers of complex<float> arrays. Where the packet path computes a coefficient, it is within 2 epsilon |z^w| of z^w,
// taken from std::pow in double; all others, among them every one with a zero or non-finite part in z or w = 0, are
// the bits of the scalar result.
#if EIGEN_FAST_MATH && defined(EIGEN_VECTORIZE_SSE2) && (!defined(EIGEN_VECTORIZE_AVX) || defined(EIGEN_VECTORIZE_AVX2))
#define EIGEN_TEST_COMPLEX_POW_PACKETS 1
#else
#define EIGEN_TEST_COMPLEX_POW_PACKETS 0
#endif

#if EIGEN_TEST_COMPLEX_POW_PACKETS
// Constant arrays of whole packets, so every coefficient takes the packet path where there is one.
constexpr Index kComplexPowPackets = 64;

// z^w must be computed by the packet path: within 2 epsilon of z^w, where the float std::pow is far off.
template <typename Exponent>
void verify_complex_pow_packet_path(const std::complex<float>& z, const Exponent& w) {
  using Scalar = std::complex<float>;
  const ArrayX<Scalar> result = ArrayX<Scalar>::Constant(kComplexPowPackets, z).pow(w);
  const std::complex<double> ref =
      std::pow(std::complex<double>(z), std::complex<double>(double(numext::real(w)), double(numext::imag(w))));
  for (Index i = 0; i < result.size(); ++i) {
    VERIFY(std::abs(std::complex<double>(result(i)) - ref) <= 2 * double(NumTraits<float>::epsilon()) * std::abs(ref));
  }
}

// z^w must be the scalar power.
template <typename Exponent>
void verify_complex_pow_scalar_path(const std::complex<float>& z, const Exponent& w) {
  using Scalar = std::complex<float>;
  const ArrayX<Scalar> result = ArrayX<Scalar>::Constant(kComplexPowPackets, z).pow(w);
  const Scalar expected = internal::scalar_unary_pow_op<Scalar, Exponent>(w)(z);
  for (Index i = 0; i < result.size(); ++i) VERIFY_IS_EQUAL(result(i), expected);
}

// The exponent with the given imaginary part for which |z^w| is about e.
inline std::complex<float> complex_pow_exponent(const std::complex<float>& z, float v) {
  const std::complex<double> log_z = std::log(std::complex<double>(z));
  return std::complex<float>(static_cast<float>((1 + double(v) * log_z.imag()) / log_z.real()), v);
}

inline void complex_pow_packet_path_test() {
  using Scalar = std::complex<float>;
  // Exponent parts below 2^20 are vectorized; from 2^20 on they are not.
  const float below = 1048575.9375f, limit = 1048576.f;
  const Scalar z(3.f, 0.5f);
  for (float v : {300000.f, below, -below}) {
    const Scalar w = complex_pow_exponent(z, v);
    verify_complex_pow_packet_path(z, w);
    const ArrayX<Scalar> ws = ArrayX<Scalar>::Constant(kComplexPowPackets, w);
    const ArrayX<Scalar> from_array = ArrayX<Scalar>::Constant(kComplexPowPackets, z).pow(ws);
    const ArrayX<Scalar> from_scalar = ArrayX<Scalar>::Constant(kComplexPowPackets, z).pow(w);
    VERIFY_IS_CWISE_EQUAL(from_array, from_scalar);
  }
  for (float v : {limit, -limit}) verify_complex_pow_scalar_path(z, complex_pow_exponent(z, v));
  // |z| is within 1e-7 of 1, so a large real exponent stays in range.
  const Scalar unit(0.6f, 0.8f);
  for (float sign : {1.f, -1.f}) {
    verify_complex_pow_packet_path(unit, sign * below);
    verify_complex_pow_packet_path(unit, double(sign) * 1048575.999);
    verify_complex_pow_scalar_path(unit, sign * limit);
    verify_complex_pow_scalar_path(unit, double(sign * limit));
  }

  // The imaginary part comes from the rounding error of |z|^2 alone.
  const Scalar near_one(1.f, 4.35248637e-09f), w(0.f, -0.732563555f);
  const double y = double(near_one.imag()), v = double(w.imag());
  const double imag = std::exp(-v * std::atan(y)) * std::sin(v * 0.5 * numext::log1p(y * y));
  const ArrayX<Scalar> result = ArrayX<Scalar>::Constant(kComplexPowPackets, near_one).pow(w);
  for (Index i = 0; i < result.size(); ++i) {
    VERIFY(std::abs(double(result(i).imag()) - imag) <= 4 * double(NumTraits<float>::epsilon()) * std::abs(imag));
  }
}
#endif

// A complex base with a complex exponent of another precision.
template <typename Scalar, typename Exponent>
void complex_pow_mixed_test() {
  using ArrayType = ArrayX<Scalar>;
  using Real = typename NumTraits<Scalar>::Real;
  const ArrayType z = ArrayType::Random(11);
  using ExponentReal = typename NumTraits<Exponent>::Real;
  const Exponent w(ExponentReal(0.75f), ExponentReal(-0.5f));
  const Scalar expected_exponent(Real(0.75f), Real(-0.5f));
  const ArrayType from_member = z.pow(w);
  const ArrayType from_function = Eigen::pow(z, w);
  const ArrayType from_matrix = z.matrix().cwisePow(w).array();
  for (Index i = 0; i < z.size(); ++i) {
    const Scalar expected = std::pow(z(i), expected_exponent);
    VERIFY_IS_APPROX(from_member(i), expected);
    VERIFY_IS_APPROX(from_function(i), expected);
    VERIFY_IS_APPROX(from_matrix(i), expected);
  }
}

// The magnitude bits of v: above those of infinity for a NaN. Fast-math flags fold isfinite and isnan.
template <typename Real>
typename numext::get_integer_by_size<sizeof(Real)>::unsigned_type magnitude_bits(Real v) {
  using Bits = typename numext::get_integer_by_size<sizeof(Real)>::unsigned_type;
  return static_cast<Bits>(numext::bit_cast<Bits>(v) & (Bits(-1) >> 1));
}

template <typename Real>
bool has_finite_bits(Real v) {
  return magnitude_bits(v) < magnitude_bits(std::numeric_limits<Real>::infinity());
}

template <typename Real>
bool has_nan_bits(Real v) {
  return magnitude_bits(v) > magnitude_bits(std::numeric_limits<Real>::infinity());
}

template <typename Scalar = std::complex<float>>
bool complex_pow_matches(const Scalar& actual, const Scalar& z, const std::complex<double>& w,
                         const Scalar& scalar_result) {
  using RealScalar = typename NumTraits<Scalar>::Real;
  const auto same = [](RealScalar a, RealScalar b) {
    using Bits = typename numext::get_integer_by_size<sizeof(RealScalar)>::unsigned_type;
    return (has_nan_bits(a) && has_nan_bits(b)) || numext::bit_cast<Bits>(a) == numext::bit_cast<Bits>(b);
  };
  if (same(actual.real(), scalar_result.real()) && same(actual.imag(), scalar_result.imag())) return true;
  const bool exceptional = z.real() == RealScalar(0) || z.imag() == RealScalar(0) || !has_finite_bits(z.real()) ||
                           !has_finite_bits(z.imag()) || !has_finite_bits(w.real()) || !has_finite_bits(w.imag()) ||
                           w == std::complex<double>(0);
  if (exceptional) return false;
  const std::complex<double> ref = std::pow(std::complex<double>(z), w);
  const double magnitude = std::abs(ref);
  const double error = std::abs(std::complex<double>(actual) - ref);
  if (!has_finite_bits(magnitude) || !has_finite_bits(error)) return false;
#if defined(__FAST_MATH__) || defined(_M_FP_FAST)
  // A subnormal part of the result can be flushed to zero.
  const double flushed = double((std::numeric_limits<RealScalar>::min)());
#else
  const double flushed = 0;
#endif
  return error <= 2 * double(NumTraits<RealScalar>::epsilon()) * magnitude + flushed;
}

template <typename Base, typename Exponents>
void verify_complex_pow(const Base& x, const Exponents& w) {
  using Scalar = std::complex<float>;
  const ArrayX<Scalar> result = x.pow(w);
  for (Index i = 0; i < x.size(); ++i) {
    const Scalar expected = internal::scalar_pow_op<Scalar, Scalar>()(x.coeff(i), w.coeff(i));
    if (!complex_pow_matches(result(i), x.coeff(i), std::complex<double>(w.coeff(i)), expected)) {
      std::cout << "pow(" << x.coeff(i) << ", " << w.coeff(i) << ") = " << result(i) << ", scalar " << expected << "\n";
      VERIFY(false);
    }
  }
}

template <typename Base, typename Exponent>
void verify_complex_pow_scalar_exponent(const Base& x, const Exponent& exponent) {
  using Scalar = std::complex<float>;
  const ArrayX<Scalar> result = x.pow(exponent);
  const internal::scalar_unary_pow_op<Scalar, Exponent> pow_op(exponent);
  const std::complex<double> w(static_cast<double>(numext::real(exponent)),
                               static_cast<double>(numext::imag(exponent)));
  for (Index i = 0; i < x.size(); ++i) {
    if (!complex_pow_matches(result(i), x.coeff(i), w, Scalar(pow_op(x.coeff(i))))) {
      std::cout << "pow(" << x.coeff(i) << ", " << exponent << ") = " << result(i) << "\n";
      VERIFY(false);
    }
  }
}

void complex_pow_test() {
  using Scalar = std::complex<float>;
  using ArrayType = ArrayX<Scalar>;
#if EIGEN_TEST_COMPLEX_POW_PACKETS
  complex_pow_packet_path_test();
  STATIC_CHECK((internal::functor_traits<internal::scalar_pow_op<Scalar, Scalar>>::PacketAccess));
  STATIC_CHECK((internal::functor_traits<internal::scalar_unary_pow_op<Scalar, Scalar>>::PacketAccess));
  STATIC_CHECK((internal::functor_traits<internal::scalar_unary_pow_op<Scalar, float>>::PacketAccess));
  STATIC_CHECK((internal::functor_traits<internal::scalar_unary_pow_op<Scalar, double>>::PacketAccess));
#else
  STATIC_CHECK((!internal::functor_traits<internal::scalar_pow_op<Scalar, Scalar>>::PacketAccess));
  STATIC_CHECK((!internal::functor_traits<internal::scalar_unary_pow_op<Scalar, Scalar>>::PacketAccess));
#endif
  STATIC_CHECK(
      (!internal::functor_traits<internal::scalar_pow_op<std::complex<double>, std::complex<double>>>::PacketAccess));
  STATIC_CHECK((!internal::functor_traits<
                internal::scalar_unary_pow_op<std::complex<double>, std::complex<double>>>::PacketAccess));

  complex_pow_mixed_test<std::complex<double>, std::complex<float>>();
  complex_pow_mixed_test<std::complex<long double>, std::complex<double>>();

  // Every combination of special and ordinary parts in z and in w.
  float inf = std::numeric_limits<float>::infinity();
  float nan = std::numeric_limits<float>::quiet_NaN();
  EIGEN_FAST_MATH_CONSTANT_BARRIER(inf);
  EIGEN_FAST_MATH_CONSTANT_BARRIER(nan);
  const float parts[] = {0.f,
                         -0.f,
                         1.f,
                         -1.f,
                         0.5f,
                         -2.f,
                         3.25f,
                         inf,
                         -inf,
                         nan,
                         std::numeric_limits<float>::denorm_min(),
                         -(std::numeric_limits<float>::min)(),
                         (std::numeric_limits<float>::max)(),
                         -1e20f};
  const Index num_parts = Index(sizeof(parts) / sizeof(float));
  const Index num_values = num_parts * num_parts;
  ArrayType values(num_values);
  for (Index i = 0; i < num_parts; ++i)
    for (Index j = 0; j < num_parts; ++j) values(i * num_parts + j) = Scalar(parts[i], parts[j]);
  for (Index k = 0; k < num_values; ++k) {
    const ArrayType w = ArrayType::Constant(num_values, values(k));
    verify_complex_pow(values, w);
    verify_complex_pow_scalar_exponent(values, values(k));
  }
  for (float exponent : parts) {
    verify_complex_pow_scalar_exponent(values, exponent);
    verify_complex_pow_scalar_exponent(values, double(exponent));
  }
  for (double exponent : {2.5, -0.5, 1.0 / 3, 7.0, 100.0, 1e-30}) {
    verify_complex_pow_scalar_exponent(values, exponent);
  }

  // Bases of every magnitude with exponents that keep the power in range, and bases near the unit circle with large
  // exponents. Some coefficients of a packet are exceptional.
  const Index size = 20000 + internal::random<Index>(0, 31);
  ArrayType x(size), w(size);
  for (Index i = 0; i < size; ++i) {
    const double arg = internal::random<double>(-double(EIGEN_PI), double(EIGEN_PI));
    const bool near_one = i % 4 == 0;
    const double scale = std::ldexp(1.0, -internal::random<int>(4, 20));
    const double magnitude = near_one ? 1 + scale : std::exp2(internal::random<double>(-100, 100));
    x(i) = Scalar(static_cast<float>(magnitude * std::cos(arg)), static_cast<float>(magnitude * std::sin(arg)));
    const std::complex<double> log_x = std::log(std::complex<double>(x(i)));
    const std::complex<double> log_result(internal::random<double>(-87, 88), internal::random<double>(-50, 50));
    w(i) = near_one ? Scalar(static_cast<float>(internal::random<double>(-80, 80) / scale), 0.5f)
                    : Scalar(log_result / log_x);
    if (i % 97 == 0) x(i) = values(internal::random<Index>(0, num_values - 1));
    if (i % 89 == 0) w(i) = values(internal::random<Index>(0, num_values - 1));
  }
  verify_complex_pow(x, w);
  verify_complex_pow(x, x.reverse().eval());
  // Equal bases with different exponents, all on the scalar path.
  verify_complex_pow(ArrayType::Constant(size, Scalar(0.f, 1.5f)), w);
  verify_complex_pow_scalar_exponent(x, Scalar(0.3f, 0.2f));
  verify_complex_pow_scalar_exponent(x, Scalar(-1.75f, 0.f));
  verify_complex_pow_scalar_exponent(x, 2.5f);
  verify_complex_pow_scalar_exponent(x, -0.3);
  // Integer-valued real exponents take the repeated-squaring path.
  verify_complex_pow_scalar_exponent(x, 3.f);
  verify_complex_pow_scalar_exponent(x, -2.0);

  // Short arrays, whose coefficients sit in partial and half packets, unaligned and strided operands.
  for (Index n = 1; n <= 17; ++n) {
    verify_complex_pow(x.segment(1, n).eval(), w.segment(1, n).eval());
    verify_complex_pow(x.segment(3, n), w.segment(2, n));
    Map<const ArrayType, 0, InnerStride<3>> strided_x(x.data() + 1, n);
    Map<const ArrayType, 0, InnerStride<2>> strided_w(w.data() + 2, n);
    verify_complex_pow(strided_x, strided_w);
    verify_complex_pow_scalar_exponent(strided_x, Scalar(1.5f, -0.25f));
  }
  const Array<Scalar, 2, 1> x2 = x.segment<2>(1), w2 = w.segment<2>(1);
  const Array<Scalar, 4, 1> x4 = x.segment<4>(1), w4 = w.segment<4>(1);
  const Array<Scalar, 2, 1> r2 = x2.pow(w2);
  const Array<Scalar, 4, 1> r4 = x4.pow(w4);
  for (Index i = 0; i < 4; ++i) {
    VERIFY(complex_pow_matches(r4(i), x4(i), std::complex<double>(w4(i)), Scalar(std::pow(x4(i), w4(i)))));
    if (i < 2) {
      VERIFY(complex_pow_matches(r2(i), x2(i), std::complex<double>(w2(i)), Scalar(std::pow(x2(i), w2(i)))));
    }
  }

  // Row-major blocks against column-major storage.
  const Array<Scalar, Dynamic, Dynamic, RowMajor> xr = Map<const Array<Scalar, Dynamic, Dynamic>>(x.data(), 13, 11);
  const Array<Scalar, Dynamic, Dynamic> wc = Map<const Array<Scalar, Dynamic, Dynamic>>(w.data(), 13, 11);
  const Array<Scalar, Dynamic, Dynamic> result = xr.block(1, 1, 11, 9).pow(wc.block(1, 1, 11, 9));
  for (Index i = 0; i < result.rows(); ++i)
    for (Index j = 0; j < result.cols(); ++j)
      VERIFY(complex_pow_matches(result(i, j), xr(i + 1, j + 1), std::complex<double>(wc(i + 1, j + 1)),
                                 Scalar(std::pow(xr(i + 1, j + 1), wc(i + 1, j + 1)))));
}

EIGEN_DECLARE_TEST(complex_pow) {
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST(complex_pow_test());
  }
}
