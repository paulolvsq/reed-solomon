"""
@package reed_solomon.interleaver
@brief Reproducible pseudo-random permutation of bytes.

A scratch destroys thousands of neighbouring bytes. If neighbours belonged to the
same codeword, that codeword would be lost while the others stayed intact.
Shuffling the bytes gives every codeword a similar, small share of the damage.
"""

from typing import TypeVar

import numpy as np
import numpy.typing as npt

from .galois import Integers

## @brief Type of the shuffled elements: the same before and after.
Element = TypeVar("Element", bound=np.generic)

## @brief Shorthand for the integer type of SplitMix64.
_U64 = np.uint64

## @brief Increment of the SplitMix64 state.
_GOLDEN = 0x9E3779B97F4A7C15
## @brief First multiplier of SplitMix64.
_MIX_1 = 0xBF58476D1CE4E5B9
## @brief Second multiplier of SplitMix64.
_MIX_2 = 0x94D049BB133111EB


def _inverse(multiplier: int) -> np.uint64:
    """
    @brief Inverse of an odd number modulo 2^64.
    @param multiplier Odd integer.
    @return The number that undoes a multiplication by `multiplier`.
    """
    return _U64(pow(multiplier, -1, 2**64))


class Interleaver:
    """
    @brief A fixed permutation of `size` positions, derived from a seed.

    The permutation is part of the file format: the same seed must always give
    the same order. NumPy does not guarantee that for its own generators across
    versions, so the sort keys come from SplitMix64, which is fully specified.
    """

    def __init__(self, size: int, seed: int) -> None:
        """
        @brief Compute the permutation.
        @param size Number of bytes to shuffle.
        @param seed Integer between 0 and 2^64 - 1.
        """
        # uint64 array arithmetic wraps modulo 2^64, as SplitMix64 requires.
        keys = np.arange(1, size + 1, dtype=np.uint64) * _U64(_GOLDEN) + _U64(seed)
        keys = (keys ^ (keys >> _U64(30))) * _U64(_MIX_1)
        keys = (keys ^ (keys >> _U64(27))) * _U64(_MIX_2)
        keys ^= keys >> _U64(31)

        # We need the index of each key in sorted order, which is what argsort()
        # computes. But every step above can be undone, so it is about ten times
        # faster to sort the keys themselves, then compute the index of each one.
        keys.sort()
        # Undo y = x ^ (x >> s): x = y ^ (y >> s) ^ (y >> 2s) ^ ... while below 64.
        keys ^= (keys >> _U64(31)) ^ (keys >> _U64(62))
        keys *= _inverse(_MIX_2)
        keys ^= (keys >> _U64(27)) ^ (keys >> _U64(54))
        keys *= _inverse(_MIX_1)
        keys ^= (keys >> _U64(30)) ^ (keys >> _U64(60))
        keys = (keys - _U64(seed)) * _inverse(_GOLDEN) - _U64(1)
        ## @brief Original index of each shuffled element.
        self._order: Integers = keys.astype(np.int64)

    def shuffle(self, values: npt.NDArray[Element]) -> npt.NDArray[Element]:
        """
        @brief Apply the permutation.
        @param values One-dimensional array of `size` elements.
        @return A shuffled copy.
        """
        shuffled: npt.NDArray[Element] = values[self._order]
        return shuffled

    def unshuffle(self, values: npt.NDArray[Element]) -> npt.NDArray[Element]:
        """
        @brief Undo shuffle().
        @param values One-dimensional array of `size` elements.
        @return A copy in the original order.
        """
        restored = np.empty_like(values)
        restored[self._order] = values
        return restored
