"""
@file test_interleaver.py
@brief Tests of the byte permutation, which is part of the file format.
"""

import numpy as np
import pytest

from reed_solomon.interleaver import Interleaver


def splitmix64(seed: int, count: int) -> list[int]:
    """@brief Reference SplitMix64 with Python integers, from its public definition."""
    mask, outputs = 2**64 - 1, []
    for _ in range(count):
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        z = seed
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        outputs.append(z ^ (z >> 31))
    return outputs


@pytest.mark.parametrize("seed", [0, 42, 2**64 - 1])
def test_order_follows_splitmix64(seed):
    """@test The order sorts SplitMix64 outputs, so it can never change silently."""
    assert splitmix64(0, 1) == [0xE220A8397B1DCDAF]  # Published first output for seed 0.
    keys = splitmix64(seed, 1000)
    expected = sorted(range(1000), key=keys.__getitem__)
    assert Interleaver(1000, seed).shuffle(np.arange(1000)).tolist() == expected


@pytest.mark.parametrize("size", [1, 2, 255, 10_000])
def test_unshuffle_restores_the_order(size):
    """@test unshuffle() undoes shuffle(), and no element is lost."""
    values = np.arange(size)
    interleaver = Interleaver(size, seed=7)
    shuffled = interleaver.shuffle(values)
    assert sorted(shuffled.tolist()) == values.tolist()
    np.testing.assert_array_equal(interleaver.unshuffle(shuffled), values)


def test_burst_is_spread_over_all_codewords():
    """@test A burst covering 20% of the data costs every codeword 5% to 35%."""
    burst = np.zeros(200 * 255, dtype=bool)
    burst[10_000:20_200] = True
    share = Interleaver(burst.size, seed=0).shuffle(burst).reshape(200, 255).mean(axis=1)
    assert share.min() > 0.05
    assert share.max() < 0.35
