"""
@file test_galois.py
@brief Exhaustive tests of GF(2^8).

The field is small enough to check every product and every triple, instead of
sampling them.
"""

import numpy as np
import pytest

from reed_solomon.galois import GF256

## @brief Fields under test: modulus and generator.
FIELDS = [pytest.param((0x11D, 2), id="qr"), pytest.param((0x187, 0xAD), id="ccsds")]
## @brief All 256 elements.
ELEMENTS = np.arange(256, dtype=np.uint8)


@pytest.fixture(params=FIELDS)
def field(request) -> GF256:
    """@brief Each test runs in the QR code field and in the CCSDS field."""
    return GF256(*request.param)


def reference_product(a: int, b: int, modulus: int) -> int:
    """@brief Schoolbook product of degree 14 at most, then long division by the modulus."""
    product = 0
    for bit in range(8):
        if b >> bit & 1:
            product ^= a << bit
    for degree in range(14, 7, -1):
        if product >> degree & 1:
            product ^= modulus << (degree - 8)
    return product


def test_all_products_match_schoolbook_reference(field):
    """@test All 65,536 products equal an independent bitwise computation."""
    expected = [[reference_product(a, b, field.modulus) for b in range(256)] for a in range(256)]
    np.testing.assert_array_equal(field.mul(ELEMENTS[:, None], ELEMENTS), expected)


def test_field_axioms(field):
    """@test Commutativity, associativity and distributivity hold for every triple."""
    b, c = ELEMENTS[:, None], ELEMENTS[None, :]
    product = field.mul(b, c)
    np.testing.assert_array_equal(product, product.T)
    for a in range(256):
        np.testing.assert_array_equal(field.mul(field.mul(a, b), c), field.mul(a, product))
        np.testing.assert_array_equal(field.mul(a, b ^ c), field.mul(a, b) ^ field.mul(a, c))


def test_neutral_and_absorbing_elements(field):
    """@test 1 is neutral and 0 is absorbing."""
    np.testing.assert_array_equal(field.mul(ELEMENTS, 1), ELEMENTS)
    assert not field.mul(ELEMENTS, 0).any()


def test_every_inverse_and_quotient(field):
    """@test Division undoes multiplication for every pair with a non-zero divisor."""
    divisors = ELEMENTS[1:]
    assert (field.mul(divisors, field.inv(divisors)) == 1).all()
    products = field.mul(ELEMENTS[:, None], divisors)
    np.testing.assert_array_equal(
        field.div(products, divisors), np.broadcast_to(ELEMENTS[:, None], products.shape)
    )


def test_zero_has_no_inverse(field):
    """@test Dividing by zero raises, even when hidden inside an array."""
    with pytest.raises(ZeroDivisionError):
        field.inv(0)
    with pytest.raises(ZeroDivisionError):
        field.div(ELEMENTS, ELEMENTS)


def test_powers_of_alpha(field):
    """@test Powers enumerate the group, have period 255 and accept negative exponents."""
    assert field.alpha_pow(0) == 1
    assert field.alpha_pow(1) == field.generator
    assert set(field.alpha_pow(np.arange(255)).tolist()) == set(range(1, 256))
    exponents = np.arange(-600, 600)
    np.testing.assert_array_equal(field.alpha_pow(exponents), field.alpha_pow(exponents + 255))
    np.testing.assert_array_equal(
        field.alpha_pow(-exponents), field.inv(field.alpha_pow(exponents))
    )


@pytest.mark.parametrize(
    ("modulus", "generator"),
    [
        pytest.param(0x1D, 2, id="degree-too-low"),
        pytest.param(0x21D, 2, id="degree-too-high"),
        pytest.param(0x11D, 0, id="zero-generator"),
        pytest.param(0x11D, 256, id="generator-not-a-byte"),
        pytest.param(0x11D, 1, id="generator-of-order-1"),
        pytest.param(0x11B, 2, id="aes-field-where-2-is-not-primitive"),
        pytest.param(0x100, 3, id="reducible-polynomial"),
    ],
)
def test_invalid_fields_are_rejected(modulus, generator):
    """@test Parameters that do not define GF(2^8) raise an error."""
    with pytest.raises(ValueError):
        GF256(modulus, generator)
