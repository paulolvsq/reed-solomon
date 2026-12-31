"""
@file test_protection.py
@brief End-to-end tests: destroy part of an image, then rebuild it exactly.

Damaged pixels get random values here, which is harsher than a flat colour.
"""

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reed_solomon.damage import KINDS, damage_mask, original_area_mask
from reed_solomon.images import sample_image
from reed_solomon.protection import Metadata, protect, repair


@pytest.fixture(scope="module")
def original() -> np.ndarray:
    """@brief The drawn planet, at a reduced size to keep the tests fast."""
    return sample_image(96)


@pytest.fixture(scope="module")
def protected(original):
    """@brief Protected pixels and metadata of the planet."""
    return protect(original)


def scramble(pixels: np.ndarray, mask: np.ndarray, seed: int = 0) -> np.ndarray:
    """@brief Replace the masked pixels with random values."""
    damaged = pixels.copy()
    noise = np.random.default_rng(seed).integers(0, 256, pixels.shape, dtype=np.uint8)
    damaged[mask] = noise[mask]
    return damaged


def test_picture_stays_visible(original, protected):
    """@test The protected image starts with the untouched original pixels."""
    pixels, metadata = protected
    assert pixels.shape == metadata.protected_shape
    np.testing.assert_array_equal(pixels[: len(original)], original)


@pytest.mark.parametrize("kind", KINDS)
def test_known_damage_of_35_percent(original, protected, kind):
    """@test 35% of the pixels destroyed at known positions: exact rebuild."""
    pixels, metadata = protected
    mask = damage_mask(pixels.shape[:2], 0.35, kind)
    result = repair(scramble(pixels, mask), metadata, mask)
    np.testing.assert_array_equal(result.pixels, original)
    assert result.identical
    assert result.failed_blocks == 0


@pytest.mark.parametrize("kind", KINDS)
def test_blind_damage_of_15_percent(original, protected, kind):
    """@test 15% of the pixels destroyed at unknown positions: exact rebuild."""
    pixels, metadata = protected
    damaged = scramble(pixels, damage_mask(pixels.shape[:2], 0.15, kind))
    result = repair(damaged, metadata)
    np.testing.assert_array_equal(result.pixels, original)
    assert result.identical


def test_picture_rebuilt_from_parity_alone(original, protected):
    """@test The whole picture is erased, and rebuilt from the parity rows alone."""
    pixels, metadata = protected
    mask = original_area_mask(pixels.shape[:2], len(original))
    result = repair(scramble(pixels, mask), metadata, mask)
    np.testing.assert_array_equal(result.pixels, original)


def test_intact_image(original, protected):
    """@test Without damage, nothing is corrected."""
    pixels, metadata = protected
    result = repair(pixels, metadata)
    np.testing.assert_array_equal(result.pixels, original)
    assert (result.identical, result.failed_blocks, result.corrected_bytes) == (True, 0, 0)


def test_excessive_damage_is_reported(protected):
    """@test Losing 60% of the pixels is reported as a failure, never as a success."""
    pixels, metadata = protected
    mask = damage_mask(pixels.shape[:2], 0.6)
    result = repair(scramble(pixels, mask), metadata, mask)
    assert not result.identical
    assert result.failed_blocks > 0


def test_hash_catches_what_the_code_cannot_see(protected):
    """@test A valid codeword stream that is not the original fails the hash check."""
    pixels, metadata = protected
    other, _ = protect(np.zeros_like(pixels[: metadata.height]))  # All zeros: a valid codeword.
    result = repair(other, metadata)
    assert result.failed_blocks == 0
    assert not result.identical


@settings(max_examples=40, deadline=None)
@given(
    shape=st.tuples(st.integers(1, 24), st.integers(1, 24), st.integers(1, 4)),
    k=st.integers(1, 254),
    seed=st.integers(0, 2**64 - 1),
)
def test_any_shape_and_code(shape, k, seed):
    """@test Every image size, channel count, code and seed survives a lost byte."""
    original = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    pixels, metadata = protect(original, k=k, seed=seed)
    mask = np.zeros(pixels.shape[:2], dtype=bool)
    if (255 - k) >= shape[2]:  # One pixel holds as many bytes as there are channels.
        mask[0, 0] = True
    result = repair(scramble(pixels, mask), metadata, mask)
    np.testing.assert_array_equal(result.pixels, original)
    assert result.identical


def test_format_is_frozen():
    """@test The layout has not changed: images protected earlier stay repairable."""
    pixels, _ = protect((np.arange(300) % 256).astype(np.uint8).reshape(10, 10, 3), seed=5)
    assert (
        hashlib.sha256(pixels.tobytes()).hexdigest()
        == "48c1fc0f51c5b22f6e10faa32c9c45c6bdf108918781b507545158ea215740bc"
    )


def test_metadata_survives_json(protected):
    """@test Metadata is unchanged after a round trip through JSON."""
    metadata = protected[1]
    assert Metadata.from_json(metadata.to_json()) == metadata


def test_metadata_without_color_profile_is_readable(protected):
    """@test Files written before the color profile was added are still accepted."""
    fields = json.loads(protected[1].to_json())
    del fields["icc_profile"]
    assert Metadata.from_json(json.dumps(fields)) == protected[1]


@pytest.mark.parametrize(
    "change",
    [
        {"version": 2},
        {"height": 0},
        {"width": "96"},
        {"channels": 5},
        {"k": 255},
        {"seed": -1},
        {"sha256": None},
        {"surprise": 1},
        {"icc_profile": 3},
        {"icc_profile": "not base64!"},
    ],
    ids=lambda change: next(iter(change)),
)
def test_invalid_metadata_is_rejected(protected, change):
    """@test Metadata with a wrong or unknown field raises ValueError."""
    fields = json.loads(protected[1].to_json()) | change
    with pytest.raises(ValueError):
        Metadata.from_json(json.dumps(fields))


def test_future_version_is_named(protected):
    """@test A newer file is reported as such, even if it has unknown fields."""
    fields = json.loads(protected[1].to_json()) | {"version": 2, "novelty": 1}
    with pytest.raises(ValueError, match="unsupported format version: 2"):
        Metadata.from_json(json.dumps(fields))
    with pytest.raises(ValueError, match="unsupported format version: 2"):
        replace(protected[1], version=2)  # Same check without a file.


def test_metadata_that_is_not_an_object_is_rejected():
    """@test Broken JSON, or JSON of another kind, raises ValueError."""
    for text in ("{", "[1]", "{}"):
        with pytest.raises(ValueError):
            Metadata.from_json(text)


def test_mismatched_inputs_are_rejected(original, protected):
    """@test Pixels or masks that do not fit the metadata raise an error."""
    pixels, metadata = protected
    with pytest.raises(ValueError, match="shape"):
        protect(original[:, :, 0])
    with pytest.raises(ValueError, match="shape"):
        repair(original, metadata)
    with pytest.raises(ValueError, match="mask"):
        repair(pixels, metadata, np.zeros((2, 2), dtype=bool))
