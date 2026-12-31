r"""
@package reed_solomon.polynomial
@brief Polynomials whose coefficients belong to GF(2^8).

A polynomial is a `uint8` array in **ascending** order: index `i` of the last axis
holds the coefficient of @f$x^i@f$. Any other axes come first, so an array of shape
`(rows, 5)` holds one polynomial of degree 4 per row, all processed together.

Every module of the package follows this convention, except codewords, which are
in transmission order (see reed_solomon.codec).
"""

import numpy as np

from .galois import GF256, Bytes


def poly_mul(field: GF256, a: Bytes, b: Bytes) -> Bytes:
    """
    @brief Multiply two polynomials.
    @param field Field of the coefficients.
    @param a First factor, in ascending order.
    @param b Second factor, in ascending order.
    @return The products. Their length is the sum of both lengths, minus 1.
    """
    size = b.shape[-1]
    product = np.zeros((*a.shape[:-1], a.shape[-1] + size - 1), dtype=np.uint8)
    for degree in range(a.shape[-1]):
        coefficient = a[..., degree : degree + 1]
        product[..., degree : degree + size] ^= field.mul(coefficient, b)
    return product


def poly_eval(field: GF256, polynomial: Bytes, points: Bytes) -> Bytes:
    """
    @brief Evaluate polynomials with Horner's rule.
    @param field Field of the coefficients.
    @param polynomial Coefficients in ascending order.
    @param points Points of evaluation. Their shape is broadcast with the axes that
           precede the coefficients: `(256,)` points and a single polynomial give
           256 values, `(rows,)` points and `(rows, 5)` coefficients give one value
           per row.
    @return The values, in the broadcast shape.
    """
    values = np.zeros(np.broadcast_shapes(polynomial.shape[:-1], points.shape), dtype=np.uint8)
    for degree in reversed(range(polynomial.shape[-1])):
        values = field.mul(values, points) ^ polynomial[..., degree]
    return values


def poly_derivative(polynomial: Bytes) -> Bytes:
    r"""
    @brief Formal derivative.

    The derivative of @f$c x^i@f$ is @f$c + c + \dots@f$ (`i` times)
    @f$x^{i-1}@f$. Since @f$c + c = 0@f$, only odd powers survive.

    @param polynomial Coefficients in ascending order, of length 2 or more.
    @return The derivative, one coefficient shorter.
    """
    derivative = polynomial[..., 1:].copy()
    derivative[..., 1::2] = 0  # These come from the even powers x^2, x^4, ...
    return derivative
