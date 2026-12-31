r"""
@package reed_solomon.galois
@brief Arithmetic in the finite field GF(2^8).

An element of GF(2^8) is a polynomial of degree at most 7 whose coefficients are
bits, stored as one byte: `0b00010011` stands for @f$x^4 + x + 1@f$.

- **Addition** is a XOR of the two bytes. Every element is its own opposite, so
  subtraction is the same operation.
- **Multiplication** is polynomial multiplication modulo an irreducible
  polynomial of degree 8. This keeps every product inside one byte.

The non-zero elements form a cyclic group of order 255. There is therefore an
element @f$\alpha@f$ whose powers enumerate all of them, which gives logarithms:
@f$a \cdot b = \alpha^{\log a + \log b}@f$.
"""

from typing import TypeAlias

import numpy as np
import numpy.typing as npt

## @brief Array of bytes, of any shape.
Bytes: TypeAlias = npt.NDArray[np.uint8]
## @brief Array of booleans, of any shape.
Mask: TypeAlias = npt.NDArray[np.bool_]
## @brief Array of indices or exponents, of any shape.
Integers: TypeAlias = npt.NDArray[np.int64]

## @brief Number of non-zero field elements, and period of the powers of alpha.
ORDER = 255


def _multiply_bitwise(a: int, b: int, modulus: int) -> int:
    """
    @brief Multiply two elements one bit at a time, without any table.

    Only used to build the tables of GF256.
    """
    product = 0
    while b:
        if b & 1:
            product ^= a
        b >>= 1
        a <<= 1  # Multiply a by x...
        if a & 0x100:
            a ^= modulus  # ...and reduce as soon as degree 8 appears.
    return product


class GF256:
    r"""
    @brief The field GF(2^8), with table-based operations.

    Every operation accepts integers or NumPy `uint8` arrays, and broadcasts like
    a normal NumPy operation. The result is an array, or a `uint8` scalar when all
    the operands are scalars. Addition has no method: use the `^` operator.

    | Standard | Reduction polynomial | Generator |
    |---|---|---|
    | QR codes (default) | `0x11D` | `2` |
    | CCSDS space links | `0x187` | `0xAD`, which is @f$2^{11}@f$ |
    """

    def __init__(self, modulus: int = 0x11D, generator: int = 2) -> None:
        """
        @brief Build the exponential, logarithm and multiplication tables.
        @param modulus Reduction polynomial of degree 8, as a 9-bit integer.
        @param generator Element whose powers must enumerate the whole group.
        @throws ValueError If the pair does not describe the field GF(2^8).
        """
        if not 0x100 <= modulus <= 0x1FF:
            raise ValueError("the reduction polynomial must have degree 8")
        if not 1 <= generator <= 255:
            raise ValueError("the generator must be a non-zero byte")

        powers = [1]
        for _ in range(ORDER - 1):
            powers.append(_multiply_bitwise(powers[-1], generator, modulus))
        # A reducible polynomial, or an element of smaller order, repeats values.
        if set(powers) != set(range(1, 256)):
            raise ValueError(f"{generator:#x} does not generate GF(2^8) modulo {modulus:#x}")

        ## @brief Reduction polynomial of the field.
        self.modulus = modulus
        ## @brief Generator of the multiplicative group, called alpha in the docs.
        self.generator = generator

        ## @brief Powers of alpha, indexed by exponent.
        self._exp = np.array(powers, dtype=np.uint8)
        ## @brief Logarithms, indexed by element. Entry 0 is meaningless: zero has none.
        self._log = np.zeros(256, dtype=np.int64)
        self._log[self._exp] = np.arange(ORDER)

        logs = self._log[1:]
        ## @brief Table of all products (64 KiB). Row 0 and column 0 stay at zero, which
        ## spares every caller the special case "zero has no logarithm".
        self._product = np.zeros((256, 256), dtype=np.uint8)
        self._product[1:, 1:] = self._exp[(logs[:, None] + logs[None, :]) % ORDER]

    def mul(self, a: Bytes | int, b: Bytes | int) -> Bytes:
        """
        @brief Multiply element by element.
        @param a First factor.
        @param b Second factor.
        @return The products, as `uint8`.
        """
        products: Bytes = self._product[a, b]
        return products

    def inv(self, a: Bytes | int) -> Bytes:
        """
        @brief Multiplicative inverse.
        @param a Non-zero element or array of non-zero elements.
        @return The element that gives 1 when multiplied by `a`.
        @throws ZeroDivisionError If `a` contains a zero.
        """
        if np.any(np.asarray(a) == 0):
            raise ZeroDivisionError("zero has no inverse in GF(2^8)")
        return self.alpha_pow(-np.asarray(self._log[a]))

    def div(self, a: Bytes | int, b: Bytes | int) -> Bytes:
        """
        @brief Divide element by element.
        @param a Dividend.
        @param b Non-zero divisor.
        @return The quotients, as `uint8`.
        @throws ZeroDivisionError If `b` contains a zero.
        """
        return self.mul(a, self.inv(b))

    def alpha_pow(self, exponent: Integers | int) -> Bytes:
        r"""
        @brief Power of the generator, @f$\alpha^e@f$.
        @param exponent Any integer or integer array, possibly negative.
        @return The powers, as `uint8`.
        """
        powers: Bytes = self._exp[np.asarray(exponent) % ORDER]
        return powers
