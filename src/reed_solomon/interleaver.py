"""
@package reed_solomon.interleaver
@brief Reproducible pseudo-random permutation of bytes.

A scratch destroys thousands of neighbouring bytes. If neighbours belonged to the
same codeword, that codeword would be lost while the others stayed intact.
Shuffling the bytes gives every codeword a similar, small share of the damage.
"""

import numpy as np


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
        state = np.arange(1, size + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        state += np.uint64(seed)
        state = (state ^ (state >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        state = (state ^ (state >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        ## @brief Original index of each shuffled element.
        self._order = np.argsort(state ^ (state >> np.uint64(31)), kind="stable")

    def shuffle(self, values: np.ndarray) -> np.ndarray:
        """
        @brief Apply the permutation.
        @param values One-dimensional array of `size` elements.
        @return A shuffled copy.
        """
        return values[self._order]

    def unshuffle(self, values: np.ndarray) -> np.ndarray:
        """
        @brief Undo shuffle().
        @param values One-dimensional array of `size` elements.
        @return A copy in the original order.
        """
        restored = np.empty_like(values)
        restored[self._order] = values
        return restored
