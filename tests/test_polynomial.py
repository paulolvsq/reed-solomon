"""
@file test_polynomial.py
@brief Algebraic identities of polynomials over GF(2^8), on random inputs.
"""

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from reed_solomon.galois import GF256
from reed_solomon.polynomial import poly_derivative, poly_eval, poly_mul

## @brief Field under test.
FIELD = GF256()
## @brief All 256 elements.
ALL_POINTS = np.arange(256, dtype=np.uint8)
## @brief Hypothesis strategy: random polynomials with 2 to 20 coefficients.
polynomials = st.binary(min_size=2, max_size=20).map(lambda b: np.frombuffer(b, dtype=np.uint8))


def test_known_product():
    """@test (x + 1)(x + 2) = x^2 + 3x + 2, since addition is a XOR."""
    a, b = np.array([1, 1], dtype=np.uint8), np.array([2, 1], dtype=np.uint8)
    assert poly_mul(FIELD, a, b).tolist() == [2, 3, 1]


def test_known_derivative():
    """@test The derivative of 7 + 5x + 9x^2 + 4x^3 is 5 + 4x^2: even powers vanish."""
    assert poly_derivative(np.array([7, 5, 9, 4], dtype=np.uint8)).tolist() == [5, 0, 4]


@given(polynomials)
def test_evaluation_matches_sum_of_powers(p):
    """@test Horner's rule equals the sum of c_i * x^i at every point of the field."""
    expected, power = np.zeros(256, dtype=np.uint8), np.ones(256, dtype=np.uint8)
    for coefficient in p:
        expected ^= FIELD.mul(coefficient, power)
        power = FIELD.mul(power, ALL_POINTS)
    np.testing.assert_array_equal(poly_eval(FIELD, p, ALL_POINTS), expected)


@given(polynomials, polynomials)
def test_product_agrees_with_evaluation(p, q):
    """@test (pq)(x) = p(x) q(x) at every point of the field."""
    np.testing.assert_array_equal(
        poly_eval(FIELD, poly_mul(FIELD, p, q), ALL_POINTS),
        FIELD.mul(poly_eval(FIELD, p, ALL_POINTS), poly_eval(FIELD, q, ALL_POINTS)),
    )


def test_rows_are_independent():
    """@test Processing several polynomials together equals processing each one alone."""
    rng = np.random.default_rng(0)
    p, q = rng.integers(0, 256, (2, 10, 6), dtype=np.uint8)
    points = rng.integers(0, 256, 10, dtype=np.uint8)
    products = poly_mul(FIELD, p, q)
    one_point_each = poly_eval(FIELD, p, points)
    all_points = poly_eval(FIELD, p[:, None, :], ALL_POINTS)
    derivatives = poly_derivative(p)
    for i in range(10):
        np.testing.assert_array_equal(products[i], poly_mul(FIELD, p[i], q[i]))
        assert one_point_each[i] == poly_eval(FIELD, p[i], points[i : i + 1])[0]
        np.testing.assert_array_equal(all_points[i], poly_eval(FIELD, p[i], ALL_POINTS))
        np.testing.assert_array_equal(derivatives[i], poly_derivative(p[i]))


@given(polynomials, polynomials)
def test_derivative_follows_product_rule(p, q):
    """@test (pq)' = p'q + pq'."""
    left = poly_derivative(poly_mul(FIELD, p, q))
    right = poly_mul(FIELD, poly_derivative(p), q) ^ poly_mul(FIELD, p, poly_derivative(q))
    np.testing.assert_array_equal(left, right)
