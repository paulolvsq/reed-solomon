r"""
@package reed_solomon.polynomial
@brief Polynomials whose coefficients belong to GF(2^8).

A polynomial is a one-dimensional `uint8` array in **ascending** order: index `i`
holds the coefficient of @f$x^i@f$. Every module of the package follows this
convention, except codewords, which are in transmission order (see
reed_solomon.codec).
"""

import numpy as np

from .galois import GF256


def poly_mul(field: GF256, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    @brief Multiply two polynomials.
    @param field Field of the coefficients.
    @param a First factor, in ascending order.
    @param b Second factor, in ascending order.
    @return The product, of length `len(a) + len(b) - 1`.
    """
    product = np.zeros(len(a) + len(b) - 1, dtype=np.uint8)
    for degree, coefficient in enumerate(a):
        product[degree : degree + len(b)] ^= field.mul(coefficient, b)
    return product


def poly_eval(field: GF256, polynomial: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    @brief Evaluate one polynomial at many points with Horner's rule.
    @param field Field of the coefficients.
    @param polynomial Coefficients in ascending order.
    @param points Points where the polynomial is evaluated.
    @return One value per point.
    """
    values = np.zeros_like(points)
    for coefficient in polynomial[::-1]:
        values = field.mul(values, points) ^ coefficient
    return values


def poly_derivative(polynomial: np.ndarray) -> np.ndarray:
    r"""
    @brief Formal derivative.

    The derivative of @f$c x^i@f$ is @f$c + c + \dots@f$ (`i` times)
    @f$x^{i-1}@f$. Since @f$c + c = 0@f$, only odd powers survive.

    @param polynomial Coefficients in ascending order, of length 2 or more.
    @return The derivative, one coefficient shorter.
    """
    derivative = polynomial[1:].copy()
    derivative[1::2] = 0  # These come from the even powers x^2, x^4, ...
    return derivative
