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

@par Speed
A photo contains hundreds of thousands of codewords. Each step therefore works on
a whole batch, one row per codeword, and batches are shared between threads. NumPy
releases the Python lock inside its operations, so threads do use several cores.

@par References
- J. L. Massey, *Shift-register synthesis and BCH decoding*, 1969
- R. T. Chien, *Cyclic decoding procedures for BCH codes*, 1964
- G. D. Forney, *On decoding BCH codes*, 1965
- R. E. Blahut, *Algebraic Codes for Data Transmission*, 2003, for the version of
  Berlekamp-Massey that handles erasures
"""

import os
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np

from .galois import GF256, ORDER, Bytes, Integers, Mask
from .polynomial import poly_derivative, poly_eval, poly_mul

## @brief Function called with the completed share of a task, between 0 and 1.
Progress: TypeAlias = Callable[[float], None]

## @brief Codewords handled at once. Bigger batches use more memory and are not faster.
_BATCH = 1024


class DecodeError(ValueError):
    """@brief The codeword is damaged beyond what the code can repair."""


@dataclass(frozen=True)
class BlockResult:
    """@brief Outcome of ReedSolomon.decode_blocks()."""

    # `= field()` keeps a field mandatory. It is only there for Doxygen, which
    # ignores attributes without a value and misplaces their description.

    ## @brief Codewords after correction. Rows that failed are left as received.
    blocks: Bytes = field()
    ## @brief One boolean per codeword, true where decoding failed.
    failed: Mask = field()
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

    def encode_blocks(self, data: Bytes, *, progress: Progress | None = None) -> Bytes:
        r"""
        @brief Encode many messages at once.

        The parity is the remainder of @f$m(x)\,x^{n-k}@f$ divided by the
        generator polynomial @f$g(x)@f$. Subtracting it makes the codeword a
        multiple of @f$g(x)@f$. The loop is a synthetic division, identical to
        the shift register used in hardware encoders.

        @param data `uint8` array of shape `(blocks, k)`.
        @param progress Optional function called after each batch.
        @return `uint8` array of shape `(blocks, n)`.
        @throws ValueError If the shape or the type is wrong.
        """
        self._check_blocks(data, self.k)
        codewords = np.zeros((len(data), self.n), dtype=np.uint8)
        codewords[:, : self.k] = data
        divisor = self._generator[-2::-1]  # Descending, without the leading 1.

        def encode_batch(rows: slice) -> None:
            batch = data[rows]
            remainder = np.zeros((len(batch), self.parity), dtype=np.uint8)
            for column in range(self.k):
                quotient = batch[:, column] ^ remainder[:, 0]
                remainder[:, :-1] = remainder[:, 1:]
                remainder[:, -1] = 0
                remainder ^= self.field.mul(quotient[:, None], divisor)
            codewords[rows, self.k :] = remainder

        _run_batches(encode_batch, len(data), progress)
        return codewords

    # ------------------------------------------------------------------ decoding

    def syndromes(self, codewords: Bytes) -> Bytes:
        r"""
        @brief Evaluate each codeword at the roots of the generator polynomial.

        A valid codeword is a multiple of @f$g(x)@f$, so all its syndromes are
        zero. Otherwise they depend only on the errors, not on the data.

        @param codewords `uint8` array of shape `(blocks, n)`.
        @return `uint8` array of shape `(blocks, n - k)`.
        @throws ValueError If the shape or the type is wrong.
        """
        self._check_blocks(codewords, self.n)
        # Codewords are in descending order, polynomials in ascending order.
        return poly_eval(self.field, codewords[:, None, ::-1], self._roots)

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

    def decode_blocks(
        self, codewords: Bytes, erased: Mask | None = None, *, progress: Progress | None = None
    ) -> BlockResult:
        """
        @brief Repair many codewords at once.
        @param codewords `uint8` array of shape `(blocks, n)`. It is not modified.
        @param erased Optional boolean array of the same shape, true for bytes
               known to be unreliable.
        @param progress Optional function called after each batch.
        @return Corrected codewords, failures and number of corrected bytes.
        @throws ValueError If a shape or a type is wrong.
        """
        self._check_blocks(codewords, self.n)
        if erased is not None and (erased.shape != codewords.shape or erased.dtype != np.bool_):
            raise ValueError("the erasure mask must be boolean and match the codewords")
        repaired = codewords.copy()
        failed = np.zeros(len(codewords), dtype=np.bool_)

        def decode_batch(rows: slice) -> None:
            syndromes = self.syndromes(codewords[rows])
            damaged = np.flatnonzero(syndromes.any(axis=1))  # Skip intact codewords.
            if erased is None:
                positions = np.zeros((len(damaged), self.n), dtype=np.bool_)
            else:
                positions = erased[rows][damaged]
            patterns, solved = self._error_patterns(syndromes[damaged], positions)
            repaired[rows.start + damaged] ^= patterns
            failed[rows.start + damaged] = ~solved

        _run_batches(decode_batch, len(codewords), progress)
        return BlockResult(repaired, failed, int(np.count_nonzero(repaired != codewords)))

    def _error_patterns(self, syndromes: Bytes, erased: Mask) -> tuple[Bytes, Mask]:
        r"""
        @brief Compute the bytes to XOR into codewords in order to repair them.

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

        @param syndromes Syndromes, one row per damaged codeword.
        @param erased Erased bytes, of shape `(rows, n)`.
        @return Error patterns of shape `(rows, n)`, and whether each row was solved.
                The pattern of a row that was not solved is zero.
        """
        patterns = np.zeros(erased.shape, dtype=np.uint8)
        solved = np.zeros(len(erased), dtype=np.bool_)

        # More erasures than parity bytes: hopeless. The other rows are sorted by
        # number of erasures, as _find_locators() requires.
        counts = np.count_nonzero(erased, axis=1)
        order = np.argsort(counts, kind="stable")
        order = order[counts[order] <= self.parity]
        if len(order) == 0:
            return patterns, solved
        locators, degrees, valid = self._find_locators(syndromes[order], erased[order])

        # Chien search: the locator vanishes at 1/X = alpha^-p for each damaged
        # degree p. Column j of a codeword has degree n - 1 - j.
        inverses = self.field.alpha_pow(np.arange(self.n) - (self.n - 1))
        is_root = poly_eval(self.field, locators[:, None, :], inverses) == 0
        # Without enough roots inside the codeword, it is not a real locator.
        valid &= np.count_nonzero(is_root, axis=1) == degrees
        order, locators, is_root = order[valid], locators[valid], is_root[valid]

        # Forney's formula, for all damaged bytes at once (see the description).
        # Damaged byte number i is in column columns[i] of row rows[i].
        rows, columns = np.nonzero(is_root)
        points = inverses[columns]
        evaluators = poly_mul(self.field, locators, syndromes[order])[:, : self.parity]
        values = self.field.div(
            poly_eval(self.field, evaluators[rows], points),
            poly_eval(self.field, poly_derivative(locators)[rows], points),
        )
        scale = self.field.alpha_pow((self.n - 1 - columns) * (1 - self.first_root))
        patterns[order[rows], columns] = self.field.mul(values, scale)
        solved[order] = True
        return patterns, solved

    def _find_locators(self, syndromes: Bytes, erased: Mask) -> tuple[Bytes, Integers, Mask]:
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

        All rows advance together. A row with @f$f@f$ erasures joins at step
        @f$f@f$: its positions are known, but not its @f$f@f$ error values, and as
        many syndromes are used up by these unknowns. Only the following ones can
        contradict the recurrence and reveal other errors. Rows are sorted, so those
        that have joined are always the first ones.

        @param syndromes Syndromes, one row per codeword.
        @param erased Erased bytes, of shape `(rows, n)`. Rows must be sorted by
               number of erasures, which must not exceed `n - k`.
        @return The locators in ascending order, their degrees, and whether each one
                is within the correction limit. Locators are padded with zeros up to
                the largest valid degree.
        """
        counts = np.count_nonzero(erased, axis=1)
        locators = np.zeros((len(erased), self.parity + 1), dtype=np.uint8)
        locators[:, 0] = 1

        # Erasures are known roots: multiply by (1 - X x) for each of them. The loop
        # treats erasure number i of all rows at once. Rows that have fewer erasures
        # use X = 0, which multiplies by 1.
        most = int(counts[-1])
        columns = np.argsort(~erased, axis=1, kind="stable")[:, :most]  # Erased bytes first.
        positions = self.field.alpha_pow(self.n - 1 - columns)
        positions[np.arange(most) >= counts[:, None]] = 0
        for i in range(most):
            locators[:, 1 : i + 2] ^= self.field.mul(locators[:, : i + 1], positions[:, i, None])

        lengths = counts.copy()  # Length of the current recurrences.
        # Locators before their last length change, divided by their discrepancy so
        # that their failure is worth exactly 1.
        previous = locators.copy()

        for step in range(int(counts[0]), self.parity):
            joined = int(np.searchsorted(counts, step, side="right"))
            # Views limited to the rows that have joined, and to the coefficients
            # that can be different from zero at this step.
            current, older = locators[:joined, : step + 2], previous[:joined, : step + 2]
            count, length = counts[:joined], lengths[:joined]

            # Discrepancy: difference between the prediction and the real syndrome.
            products = self.field.mul(current[:, : step + 1], syndromes[:joined, step::-1])
            discrepancy = np.bitwise_xor.reduce(products, axis=1)
            # Multiply by x: this moves the old failure to the current syndrome.
            older[:, 1:] = older[:, :-1].copy()
            older[:, 0] = 0
            # The old failure, scaled to the discrepancy, cancels the new one. A
            # discrepancy of zero changes nothing.
            updated = current ^ self.field.mul(discrepancy[:, None], older)
            # Grow only if the bound step + 1 + count - length exceeds the length.
            grows = (discrepancy != 0) & (2 * length <= step + count)
            older[grows] = self.field.div(current[grows], discrepancy[grows, None])
            length[grows] = (step + 1 + count - length)[grows]
            current[:] = updated

        # length = errors + erasures, so the left side is 2 * errors + erasures.
        valid = 2 * lengths - counts <= self.parity
        valid &= locators[np.arange(len(locators)), lengths] != 0
        largest = int(lengths[valid].max(initial=1))
        return locators[:, : largest + 1], lengths, valid

    @staticmethod
    def _check_blocks(blocks: Bytes, width: int) -> None:
        """
        @brief Reject arrays that are not `(blocks, width)` bytes.
        @param blocks Array to check.
        @param width Expected number of columns.
        @throws ValueError If the shape or the type is wrong.
        """
        if blocks.ndim != 2 or blocks.shape[1] != width or blocks.dtype != np.uint8:
            raise ValueError(f"expected a uint8 array of shape (blocks, {width})")


def _run_batches(work: Callable[[slice], None], count: int, progress: Progress | None) -> None:
    """
    @brief Split rows into batches and process them on all processor cores.
    @param work Function that processes one range of rows. Calls run at the same
           time in several threads, so each must only write to its own rows.
    @param count Total number of rows.
    @param progress Optional function called after each batch, in the calling thread.
    """
    if 0 < count <= _BATCH:  # Starting threads would take longer than the work.
        work(slice(0, count))
        if progress is not None:
            progress(1)
        return
    batches = [slice(start, min(start + _BATCH, count)) for start in range(0, count, _BATCH)]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for done, _ in enumerate(pool.map(work, batches), start=1):
            if progress is not None:
                progress(done / len(batches))
