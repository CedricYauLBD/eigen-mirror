# SPDX-FileCopyrightText: The Eigen Authors
# SPDX-License-Identifier: MPL-2.0

"""Reproduce the polynomial coefficients of the AVX2 and AVX-512 pow kernels.

Each section prints the coefficients in ascending order, rounded to binary64, and
the largest error of the rounded polynomial on a grid. With --check HEADER it also
verifies that each printed coefficient occurs in GenericPacketMathPow.h, up to its
last bit: the highest coefficient of Q was rounded the other way in an earlier fit.
"""

import argparse
import re
from decimal import Decimal, getcontext
from math import cos, factorial, pi

getcontext().prec = 60
LN2 = Decimal(2).ln()


def solve(matrix, rhs):
    rows = [row[:] + [value] for row, value in zip(matrix, rhs)]
    for i in range(len(rows)):
        pivot = max(range(i, len(rows)), key=lambda j: abs(rows[j][i]))
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [element / rows[i][i] for element in rows[i]]
        for j, row in enumerate(rows):
            if i != j and row[i]:
                rows[j] = [a - row[i] * b for a, b in zip(row, rows[i])]
    return [row[-1] for row in rows]


def powers(x, count):
    result = [Decimal(1)]
    while len(result) < count:
        result.append(result[-1] * x)
    return result


def polynomial(coeffs, x):
    result = Decimal(0)
    for coefficient in reversed(coeffs):
        result = result * x + coefficient
    return result


def chebyshev_grid(start, end, count):
    return [(start + end) / 2 - (end - start) / 2 * Decimal(cos(pi * i / count)) for i in range(count + 1)]


def exchange(basis, target):
    """Minimize max |target - basis * delta| on a grid by exchanging alternation points."""
    count = len(basis[0]) + 1
    size = len(target)
    points = [round((size - 1) * (0.5 - 0.5 * cos(pi * (i + 0.5) / count))) for i in range(count)]
    for _ in range(100):
        matrix = [basis[i] + [Decimal((-1) ** k)] for k, i in enumerate(points)]
        delta = solve(matrix, [target[i] for i in points])[:-1]
        error = [t - sum(b * d for b, d in zip(row, delta)) for row, t in zip(basis, target)]
        extrema = [0]
        for i in range(1, size):
            if (error[i] > 0) != (error[extrema[-1]] > 0):
                extrema.append(i)
            elif abs(error[i]) > abs(error[extrema[-1]]):
                extrema[-1] = i
        while len(extrema) > count:
            extrema.pop(0 if abs(error[extrema[0]]) < abs(error[extrema[-1]]) else -1)
        if len(extrema) < count:
            raise ArithmeticError("the error does not alternate often enough")
        if extrema == points:
            return delta
        points = extrema
    raise ArithmeticError("no convergence")


def relative_minimax(function, start, end, degree):
    grid = chebyshev_grid(start, end, 800)
    values = [function(x) for x in grid]
    coeffs = exchange([[p / v for p in powers(x, degree + 1)] for x, v in zip(grid, values)], [Decimal(1)] * len(grid))
    rounded = [float(c) for c in coeffs]
    error = max(abs(polynomial([Decimal(c) for c in rounded], x) / v - 1) for x, v in zip(grid, values))
    return rounded, error


def interpolate(function, start, end, count):
    """Interpolate at the Chebyshev nodes and return the monomial coefficients."""
    nodes = [(start + end + (end - start) * Decimal(cos(pi * (i + 0.5) / count))) / 2 for i in range(count)]
    return solve([powers(x, count) for x in nodes], [function(x) for x in nodes])


def double_word(x):
    high = float(x)
    return [high, float(x - Decimal(high))]


def log2_series(t, first):
    """The series of log2((1 + r) / (1 - r)) / r in t = r^2, without its first terms."""
    return polynomial([2 / LN2 / (2 * (i + first) + 1) for i in range(40)], t)


def composed(params, f):
    """Return Q(u) with u = f + f^2 A(f), and its derivatives by the coefficients of A and Q."""
    a, q = params[:4], params[4:]
    u = f + f * f * polynomial(a, f)
    slope = polynomial([k * c for k, c in enumerate(q)][1:], u)
    return polynomial(q, u), [slope * f * f * p for p in powers(f, 4)] + powers(u, 6)


def composed_exp2():
    """Fit Q(f + f^2 A(f)) to (2^f - 1 - f ln 2) / f^2 - 1/4 on [-1/2, 1/2].

    A is a cubic and Q a quintic. The weight f^2 / 2^f makes the error that of 2^f, relative.
    The two lowest coefficients of Q are the Taylor coefficients of the target.
    """

    def target(f):
        return polynomial([LN2 ** (i + 2) / factorial(i + 2) for i in range(45)], f) - Decimal("0.25")

    # A starting point for Newton's method. Other solutions exist.
    params = [Decimal(s) for s in "0.0684 0.00433 0.000224 5.78e-6 0 0 0.00582 0.000296 3.06e-6 1.68e-8".split()]
    params[4] = Decimal(float(LN2**2 / 2 - Decimal("0.25")))
    params[5] = Decimal(float(LN2**3 / 6))
    free = [0, 1, 2, 3, 6, 7, 8, 9]
    grid = [Decimal(i) / 500 for i in range(-250, 251) if i]
    samples = [(f, target(f), f * f / (f * LN2).exp()) for f in grid]
    for _ in range(30):
        basis, residual = [], []
        for f, value, weight in samples:
            approximation, gradient = composed(params, f)
            basis.append([gradient[k] * weight for k in free])
            residual.append((value - approximation) * weight)
        delta = exchange(basis, residual)
        for k, change in zip(free, delta):
            params[k] += change
        if max(abs(change / params[k]) for k, change in zip(free, delta)) < Decimal("1e-25"):
            break
    else:
        raise ArithmeticError("no convergence")
    rounded = [float(p) for p in params]
    exact = [Decimal(p) for p in rounded]
    error = max(abs(composed(exact, f)[0] - value) * weight for f, value, weight in samples)
    return rounded, error


def generate():
    # |r| <= (sqrt(2) - 1) / (sqrt(2) + 1) = 3 - 2 sqrt(2) for a reduced argument in [1/sqrt(2), sqrt(2)].
    t_max = (3 - 2 * Decimal(2).sqrt()) ** 2
    half = Decimal("0.5")

    coeffs, error = relative_minimax(lambda t: log2_series(t, 0), Decimal(0), t_max, 6)
    yield "float: log2(x) = r L(r^2), degree 6, relative minimax", coeffs, error

    def expm1_over_f(f):
        return ((f * LN2).exp() - 1) / f if abs(f) > Decimal("1e-18") else LN2

    coeffs, error = relative_minimax(expm1_over_f, -half, half, 7)
    yield "float: (2^f - 1) / f, degree 7, relative minimax", coeffs, error

    yield "double: 2 / ln(2), two words", double_word(2 / LN2), None
    yield "double: 2 / (3 ln(2)), two words", double_word(2 / (3 * LN2)), None
    yield "double: ln(2), two words", double_word(LN2), None

    end = Decimal("0.0295")
    exact = interpolate(lambda t: log2_series(t, 2), Decimal(0), end, 8)
    rounded = [Decimal(float(c)) for c in exact]
    # The error of log2(x) relative to log2(x): the fit is multiplied by r^5.
    error = max(
        abs(polynomial(rounded, t) + exact[0] - rounded[0] - log2_series(t, 2)) * t * t / log2_series(t, 0)
        for t in chebyshev_grid(Decimal(0), t_max, 800)
    )
    yield (
        "double: log2(x) = r (2 + 2 t / 3 + t^2 L(t)) / ln(2), degree 7, interpolated at Chebyshev nodes;"
        " the last number is the low word of the first",
        [float(c) for c in exact] + double_word(exact[0])[1:],
        error,
    )

    coeffs, error = composed_exp2()
    yield "double: (2^f - 1 - f ln(2)) / f^2 - 1/4 = Q(f + f^2 A(f)), cubic A", coeffs[:4], None
    yield "double: quintic Q, weighted minimax", coeffs[4:], error


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", metavar="HEADER", help="verify the coefficients in GenericPacketMathPow.h")
    header = parser.parse_args().check
    used = set()
    if header:
        with open(header, encoding="utf-8") as source:
            used = {float(s) for s in re.findall(r"pset1<P>\((-?[0-9.]+(?:e[-+]?[0-9]+)?)\)", source.read())}
    missing = 0
    for title, coeffs, error in generate():
        print(title + ("" if error is None else f"; error {float(error):.3g}"))
        for coefficient in coeffs:
            note = ""
            if header and coefficient not in used:
                nearest = min(used, key=lambda c: abs(c - coefficient))
                close = abs(nearest - coefficient) <= abs(coefficient) * 2**-52
                note = f"  the header has {nearest!r}" if close else "  NOT IN THE HEADER"
                missing += not close
            print("  " + repr(coefficient) + note)
    if missing:
        raise SystemExit(f"{missing} coefficients are not in the header")


if __name__ == "__main__":
    main()
