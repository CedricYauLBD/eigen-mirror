// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// SPDX-FileCopyrightText: The Eigen Authors
// SPDX-License-Identifier: MPL-2.0

// Reference values of the complex trigonometric and hyperbolic functions from the real ones of the standard library.
// Some libms (Apple's ccos near its zeros and ctan for a large imaginary part, for example) are far less accurate in
// the complex functions than in the real ones.

#ifndef EIGEN_TEST_COMPLEX_TRIG_REFERENCE_H
#define EIGEN_TEST_COMPLEX_TRIG_REFERENCE_H

#include <cmath>
#include <complex>

namespace complex_trig_reference {

template <typename T>
std::complex<T> sinh(const std::complex<T>& z) {
  return std::complex<T>(std::sinh(z.real()) * std::cos(z.imag()), std::cosh(z.real()) * std::sin(z.imag()));
}

template <typename T>
std::complex<T> cosh(const std::complex<T>& z) {
  return std::complex<T>(std::cosh(z.real()) * std::cos(z.imag()), std::sinh(z.real()) * std::sin(z.imag()));
}

// tanh(x + iy) = (sinh x cosh x + i sin y cos y) / (sinh^2 x + cos^2 y).
template <typename T>
std::complex<T> tanh(const std::complex<T>& z) {
  const T s = std::sin(z.imag()), c = std::cos(z.imag());
  if (std::abs(z.real()) > T(40)) {
    // tanh x rounds to 1 and sinh^2 x = exp(2 |x|) / 4 to all digits.
    return std::complex<T>(std::copysign(T(1), z.real()), T(4) * s * c * std::exp(T(-2) * std::abs(z.real())));
  }
  const T sh = std::sinh(z.real()), den = sh * sh + c * c;
  return std::complex<T>(sh * std::cosh(z.real()) / den, s * c / den);
}

// sin(x + iy) = sin x cosh y + i cos x sinh y.
template <typename T>
std::complex<T> sin(const std::complex<T>& z) {
  const std::complex<T> w = complex_trig_reference::sinh(std::complex<T>(z.imag(), z.real()));
  return std::complex<T>(w.imag(), w.real());
}

// cos(x + iy) = cos x cosh y - i sin x sinh y.
template <typename T>
std::complex<T> cos(const std::complex<T>& z) {
  return complex_trig_reference::cosh(std::complex<T>(-z.imag(), z.real()));
}

template <typename T>
std::complex<T> tan(const std::complex<T>& z) {
  const std::complex<T> w = complex_trig_reference::tanh(std::complex<T>(z.imag(), z.real()));
  return std::complex<T>(w.imag(), w.real());
}

}  // namespace complex_trig_reference

#endif  // EIGEN_TEST_COMPLEX_TRIG_REFERENCE_H
