"""
@file test_damage.py
@brief Tests of the simulated damage.
"""

import numpy as np
import pytest

from reed_solomon.damage import KINDS, apply_damage, damage_mask, original_area_mask


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("fraction", [0, 0.15, 0.35, 1])
def test_fraction_is_respected(kind, fraction):
    """@test The destroyed share is the requested one, within rounding."""
    mask = damage_mask((200, 100), fraction, kind, seed=3)
    assert mask.shape == (200, 100)
    assert mask.mean() == pytest.approx(fraction, abs=0.01)


@pytest.mark.parametrize("kind", KINDS)
def test_seed_controls_the_position(kind):
    """@test The same seed gives the same mask, another seed gives another one."""
    first = damage_mask((90, 90), 0.2, kind, seed=1)
    np.testing.assert_array_equal(first, damage_mask((90, 90), 0.2, kind, seed=1))
    assert (first != damage_mask((90, 90), 0.2, kind, seed=2)).any()


def test_invalid_damage_is_rejected():
    """@test Impossible fractions and unknown kinds raise an error."""
    for fraction in (-0.1, 1.1):
        with pytest.raises(ValueError, match="fraction"):
            damage_mask((10, 10), fraction)
    with pytest.raises(ValueError, match="kind"):
        damage_mask((10, 10), 0.5, "laser")


def test_only_masked_pixels_change():
    """@test Damage paints the mask white on a copy, and nothing else."""
    pixels = np.zeros((4, 3, 3), dtype=np.uint8)
    damaged = apply_damage(pixels, original_area_mask((4, 3), image_height=2))
    assert (damaged[:2] == 255).all()
    assert not damaged[2:].any()
    assert not pixels.any()
