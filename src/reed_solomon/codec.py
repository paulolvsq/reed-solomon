r"""
@package reed_solomon.codec
@brief Reed-Solomon encoder and decoder.

An RS(n, k) code turns `k` data bytes into a codeword of `n` bytes by appending
`n - k` parity bytes. It repairs any mix of *errors* (wrong bytes at unknown
positions) and *erasures* (positions known to be unreliable) as long as

@f[ 2 \times \text{errors} + \text{erasures} \le n - k @f]

@par Codeword convention
Byte `j` of a codeword is the coefficient of @f$x^{n-1-j}@f$. Data comes first,
in clear, and parity last.

@par Decoding steps
1. Syndromes: ReedSolomon.syndromes()
2. Error locator polynomial: Berlekamp-Massey
3. Error positions: Chien search
4. Error values: Forney's formula

@par References
- J. L. Massey, *Shift-register synthesis and BCH decoding*, 1969
- R. T. Chien, *Cyclic decoding procedures for BCH codes*, 1964
- G. D. Forney, *On decoding BCH codes*, 1965
- R. E. Blahut, *Algebraic Codes for Data Transmission*, 2003, for the version of
  Berlekamp-Massey that handles erasures
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .galois import GF256, ORDER
from .polynomial import poly_derivative, poly_eval, poly_mul

## @brief Codewords handled at once by the vectorised loops, to bound memory usage.
_BATCH = 4096


class DecodeError(ValueError):
    """@brief The codeword is damaged beyond what the code can repair."""


@dataclass(frozen=True)
class BlockResult:
    """@brief Outcome of ReedSolomon.decode_blocks()."""

    # `= field()` keeps a field mandatory. It is only there for Doxygen, which
    # ignores attributes without a value and misplaces their description.

    ## @brief Codewords after correction. Rows that failed are left as received.
    blocks: np.ndarray = field()
    ## @brief One boolean per codeword, true where decoding failed.
    failed: np.ndarray = field()
    ## @brief Number of bytes whose value was changed.
    corrected: int = field()


class ReedSolomon:
    """
    @brief A systematic RS(n, k) code over GF(2^8).

    @code{.py}
    code = ReedSolomon(n=20, k=16)            # 4 parity bytes: repairs 2 errors
    word = bytearray(code.encode(b"Hello, Voyager!!"))
    word[0] ^= 0xFF
    word[9] ^= 0x42
    assert code.decode(word) == b"Hello, Voyager!!"
    @endcode
    """

    def __init__(
        self, n: int = 255, k: int = 223, *, field: GF256 | None = None, first_root: int = 0
    ) -> None:
        r"""
        @brief Prepare the generator polynomial.
        @param n Codeword length, at most 255. Below 255 the code is *shortened*.
        @param k Number of data bytes per codeword.
        @param field Field to use. Defaults to the one of QR codes.
        @param first_root Exponent `b` of the first root @f$\alpha^b@f$ of the
               generator polynomial: 0 for QR codes, 112 for CCSDS.
        @throws ValueError If `0 < k < n <= 255` does not hold.
        """
        if not 0 < k < n <= ORDER:
            raise ValueError(f"RS({n}, {k}) is invalid: 0 < k < n <= {ORDER} is required")
        ## @brief Codeword length in bytes.
        self.n = n
        ## @brief Data bytes per codeword.
        self.k = k
        ## @brief Parity bytes per codeword, `n - k`.
        self.parity = n - k
        ## @brief Finite field used for all computations.
        self.field = field or GF256()
        ## @brief Exponent of the first root of the generator polynomial.
        self.first_root = first_root

        # g(x) = (x - r0)(x - r1)...: its roots are consecutive powers of alpha.
        ## @brief Roots of the generator polynomial.
        self._roots = self.field.alpha_pow(first_root + np.arange(self.parity))
        generator = np.array([1], dtype=np.uint8)
        for root in self._roots:
            generator = poly_mul(self.field, generator, np.array([root, 1], dtype=np.uint8))
        ## @brief Generator polynomial, in ascending order.
        self._generator = generator

    # ------------------------------------------------------------------ encoding

    def encode(self, data: bytes) -> bytes:
        """
        @brief Encode one message.
        @param data Exactly `k` bytes.
        @return The codeword: `data` followed by `n - k` parity bytes.
        @throws ValueError If `data` does not have `k` bytes.
        """
        if len(data) != self.k:
            raise ValueError(f"expected {self.k} data bytes, got {len(data)}")
        return self.encode_blocks(np.frombuffer(bytes(data), dtype=np.uint8)[None, :]).tobytes()

    def encode_blocks(self, data: np.ndarray) -> np.ndarray:
        r"""
        @brief Encode many messages at once.

        The parity is the remainder of @f$m(x)\,x^{n-k}@f$ divided by the
        generator polynomial @f$g(x)@f$. Subtracting it makes the codeword a
        multiple of @f$g(x)@f$. The loop is a synthetic division, identical to
        the shift register used in hardware encoders.

        @param data `uint8` array of shape `(blocks, k)`.
        @return `uint8` array of shape `(blocks, n)`.
        @throws ValueError If the shape or the type is wrong.
        """
        self._check_blocks(data, self.k)
        codewords = np.zeros((len(data), self.n), dtype=np.uint8)
        codewords[:, : self.k] = data
        divisor = self._generator[-2::-1]  # Descending, without the leading 1.
        for start in range(0, len(data), _BATCH):
            batch = data[start : start + _BATCH]
            remainder = np.zeros((len(batch), self.parity), dtype=np.uint8)
            for column in range(self.k):
                quotient = batch[:, column] ^ remainder[:, 0]
                remainder[:, :-1] = remainder[:, 1:]
                remainder[:, -1] = 0
                remainder ^= self.field.mul(quotient[:, None], divisor)
            codewords[start : start + _BATCH, self.k :] = remainder
        return codewords

    # ------------------------------------------------------------------ decoding

    def syndromes(self, codewords: np.ndarray) -> np.ndarray:
        r"""
        @brief Evaluate each codeword at the roots of the generator polynomial.

        A valid codeword is a multiple of @f$g(x)@f$, so all its syndromes are
        zero. Otherwise they depend only on the errors, not on the data.

        @param codewords `uint8` array of shape `(blocks, n)`.
        @return `uint8` array of shape `(blocks, n - k)`.
        @throws ValueError If the shape or the type is wrong.
        """
        self._check_blocks(codewords, self.n)
        result = np.zeros((len(codewords), self.parity), dtype=np.uint8)
        for start in range(0, len(codewords), _BATCH):
            batch = codewords[start : start + _BATCH]
            values = np.zeros((len(batch), self.parity), dtype=np.uint8)
            for column in range(self.n):  # Horner's rule, highest degree first.
                values = self.field.mul(values, self._roots) ^ batch[:, column, None]
            result[start : start + _BATCH] = values
        return result

    def decode(self, codeword: bytes, erasures: Iterable[int] = ()) -> bytes:
        """
        @brief Repair one codeword and return its data.
        @param codeword Exactly `n` bytes, possibly damaged.
        @param erasures Indices of the bytes known to be unreliable.
        @return The `k` original data bytes.
        @throws DecodeError If the damage is detected as beyond repair.
        @throws ValueError If the length or an erasure index is invalid.
        @warning Beyond the correction limit, a decoder can also land on another
                 valid codeword and return wrong data without any error. Only an
                 independent check, such as a hash, detects that case.
        """
        if len(codeword) != self.n:
            raise ValueError(f"expected {self.n} bytes, got {len(codeword)}")
        mask = np.zeros((1, self.n), dtype=bool)
        for index in erasures:
            if not 0 <= index < self.n:
                raise ValueError(f"erasure index {index} is outside the codeword")
            mask[0, index] = True
        received = np.frombuffer(bytes(codeword), dtype=np.uint8)[None, :]
        result = self.decode_blocks(received, mask)
        if result.failed[0]:
            raise DecodeError("too many errors to repair this codeword")
        return result.blocks[0, : self.k].tobytes()

    def decode_blocks(self, codewords: np.ndarray, erased: np.ndarray | None = None) -> BlockResult:
        """
        @brief Repair many codewords at once.
        @param codewords `uint8` array of shape `(blocks, n)`. It is not modified.
        @param erased Optional boolean array of the same shape, true for bytes
               known to be unreliable.
        @return Corrected codewords, failures and number of corrected bytes.
        @throws ValueError If a shape or a type is wrong.
        """
        syndromes = self.syndromes(codewords)
        if erased is None:
            erased = np.zeros(codewords.shape, dtype=bool)
        elif erased.shape != codewords.shape or erased.dtype != bool:
            raise ValueError("the erasure mask must be boolean and match the codewords")

        repaired = codewords.copy()
        failed = np.zeros(len(codewords), dtype=bool)
        for row in np.flatnonzero(syndromes.any(axis=1)):  # Skip intact codewords.
            try:
                repaired[row] ^= self._error_pattern(syndromes[row], np.flatnonzero(erased[row]))
            except DecodeError:
                failed[row] = True
        return BlockResult(repaired, failed, int(np.count_nonzero(repaired != codewords)))

    def _error_pattern(self, syndromes: np.ndarray, erasures: np.ndarray) -> np.ndarray:
        r"""
        @brief Compute the bytes to XOR into a codeword in order to repair it.

        Each damaged byte has a *locator* @f$X_j = \alpha^{p_j}@f$, where
        @f$p_j@f$ is its degree in the codeword, and an error value @f$Y_j@f$.
        With `b` the first root exponent, the syndromes are

        @f[ S_i = \sum_j Y_j X_j^{b+i} @f]

        @par Forney's formula
        Once the locator polynomial @f$\Lambda@f$ is known, define the
        *evaluator* @f$\Omega(x) = S(x)\Lambda(x) \bmod x^{n-k}@f$. Summing the
        geometric series in @f$S(x)@f$ gives

        @f[ \Omega(x) = \sum_j Y_j X_j^b \prod_{i \ne j} (1 - X_i x) @f]

        At @f$x = X_j^{-1}@f$ every term but one vanishes. The remaining product
        also appears in the derivative,
        @f$\Lambda'(X_j^{-1}) = -X_j \prod_{i \ne j} (1 - X_i X_j^{-1})@f$, so
        dividing cancels it. The sign disappears because @f$-1 = 1@f$ here:

        @f[ Y_j = X_j^{1-b} \frac{\Omega(X_j^{-1})}{\Lambda'(X_j^{-1})} @f]

        @par Why the result is not checked again
        Berlekamp-Massey returns a recurrence that generates *all* the syndromes.
        When it has as many distinct roots as its degree, the syndromes are
        exactly the sum above, so removing the errors sets them all to zero. The
        result is always a valid codeword, although not necessarily the original
        one beyond the correction limit.

        @param syndromes Syndromes of the codeword.
        @param erasures Indices of the erased bytes.
        @return `n` bytes, zero where the codeword is already right.
        @throws DecodeError If no correctable error pattern matches.
        """
        if len(erasures) > self.parity:
            raise DecodeError("more erasures than parity bytes")
        locator = self._find_locator(syndromes, erasures)
        degree = len(locator) - 1

        # Chien search: the locator vanishes at alpha^-p for each damaged degree p.
        # A polynomial without enough roots inside the codeword is not a locator.
        degrees = np.arange(self.n)
        damaged = np.flatnonzero(
            poly_eval(self.field, locator, self.field.alpha_pow(-degrees)) == 0
        )
        if len(damaged) != degree:
            raise DecodeError("the error locator does not match real positions")

        # Forney's formula, for all damaged bytes at once (see the description).
        evaluator = poly_mul(self.field, syndromes, locator)[: self.parity]
        inverses = self.field.alpha_pow(-damaged)
        values = self.field.div(
            poly_eval(self.field, evaluator, inverses),
            poly_eval(self.field, poly_derivative(locator), inverses),
        )
        values = self.field.mul(values, self.field.alpha_pow(damaged * (1 - self.first_root)))

        pattern = np.zeros(self.n, dtype=np.uint8)
        pattern[self.n - 1 - damaged] = values
        return pattern

    def _find_locator(self, syndromes: np.ndarray, erasures: np.ndarray) -> np.ndarray:
        r"""
        @brief Berlekamp-Massey algorithm, extended to erasures.

        Finds the shortest linear recurrence that generates the syndromes. Its
        polynomial is the locator @f$\Lambda(x) = \prod_i (1 - X_i x)@f$, where
        @f$X_i = \alpha^{p_i}@f$ and @f$p_i@f$ is the degree of a damaged byte.

        The recurrence @f$\Lambda@f$ of length @f$L@f$ predicts each syndrome from
        the previous ones: @f$S_r = -\sum_{i=1}^{L} \Lambda_i S_{r-i}@f$. The
        algorithm reads the syndromes one by one:

        - If the prediction is right, it keeps the recurrence.
        - If it is wrong by @f$\Delta \ne 0@f$, it adds a multiple of `previous`, an
          older recurrence that also failed once. The multiple is chosen so that
          both failures cancel out, without breaking earlier predictions.
        - The recurrence gets longer only if it is too short to explain what has
          been read. Massey proved that without erasures, a recurrence of length
          @f$L@f$ that fails after @f$r@f$ correct predictions must grow to at
          least @f$r + 1 - L@f$. Each of the @f$f@f$ erasures is a root known in
          advance, which turns this bound into @f$r + 1 + f - L@f$.

        @param syndromes Syndromes of the codeword.
        @param erasures Indices of the erased bytes.
        @return The locator in ascending order, without leading zeros.
        @throws DecodeError If the locator exceeds the correction limit.
        """
        # Erasures are known roots: start from their locator, not from 1.
        known = np.array([1], dtype=np.uint8)
        for position in self.field.alpha_pow(self.n - 1 - erasures):
            known = poly_mul(self.field, known, np.array([1, position], dtype=np.uint8))

        count = len(erasures)
        length = count  # Length of the current recurrence.
        locator = np.zeros(self.parity + 1, dtype=np.uint8)
        locator[: count + 1] = known
        # Locator before the last length change, divided by its discrepancy so that
        # its failure is worth exactly 1.
        previous = locator.copy()

        for step in range(count, self.parity):
            # Discrepancy: difference between the prediction and the real syndrome.
            products = self.field.mul(locator[: step + 1], syndromes[step::-1])
            discrepancy = np.bitwise_xor.reduce(products)
            # Multiply by x: this moves the old failure to the current syndrome.
            previous[1:] = previous[:-1].copy()
            previous[0] = 0
            if discrepancy == 0:
                continue
            # The old failure, scaled to the discrepancy, cancels the new one.
            updated = locator ^ self.field.mul(discrepancy, previous)
            # Grow only if the bound step + 1 + count - length exceeds the length.
            if 2 * length <= step + count:
                length = step + 1 + count - length
                previous = self.field.div(locator, discrepancy)
            locator = updated

        # length = errors + erasures, so this is 2 * errors + erasures > n - k.
        if 2 * length - count > self.parity or locator[length] == 0:
            raise DecodeError("too many errors")
        return locator[: length + 1]

    @staticmethod
    def _check_blocks(blocks: np.ndarray, width: int) -> None:
        """
        @brief Reject arrays that are not `(blocks, width)` bytes.
        @param blocks Array to check.
        @param width Expected number of columns.
        @throws ValueError If the shape or the type is wrong.
        """
        if blocks.ndim != 2 or blocks.shape[1] != width or blocks.dtype != np.uint8:
            raise ValueError(f"expected a uint8 array of shape (blocks, {width})")
