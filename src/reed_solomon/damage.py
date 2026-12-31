"""
@package reed_solomon.damage
@brief Simulated damage for the demonstration.

Damage is a boolean mask `(height, width)`, true where a pixel is destroyed. The
same mask can then be given to the decoder, or kept from it.
"""

import numpy as np

from .galois import Bytes, Mask

## @brief Shapes accepted by damage_mask().
KINDS = ("rectangle", "stripes", "noise")


def damage_mask(
    shape: tuple[int, int], fraction: float, kind: str = "rectangle", seed: int = 0
) -> Mask:
    """
    @brief Choose which pixels to destroy.
    @param shape Height and width of the protected image.
    @param fraction Share of the pixels to destroy, between 0 and 1. The shapes
           other than `noise` round it to whole rows and columns.
    @param kind `rectangle` (one block), `stripes` (full rows) or `noise`
           (isolated pixels).
    @param seed Seed of the random position.
    @return Boolean mask of the given shape.
    @throws ValueError If the fraction or the kind is invalid.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("the damaged fraction must be between 0 and 1")
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    rng = np.random.default_rng(seed)
    if kind == "rectangle":
        rows, columns = round(height * fraction**0.5), round(width * fraction**0.5)
        top = rng.integers(height - rows + 1)
        left = rng.integers(width - columns + 1)
        mask[top : top + rows, left : left + columns] = True
    elif kind == "stripes":
        mask[rng.choice(height, round(height * fraction), replace=False)] = True
    elif kind == "noise":
        mask.reshape(-1)[rng.choice(mask.size, round(mask.size * fraction), replace=False)] = True
    else:
        raise ValueError(f"unknown damage kind: {kind}")
    return mask


def original_area_mask(shape: tuple[int, int], image_height: int) -> Mask:
    """
    @brief Select the whole original picture, leaving only the parity rows.
    @param shape Height and width of the protected image.
    @param image_height Height of the original image.
    @return Boolean mask of the given shape.
    """
    mask = np.zeros(shape, dtype=bool)
    mask[:image_height] = True
    return mask


def apply_damage(pixels: Bytes, mask: Mask) -> Bytes:
    """
    @brief Paint the destroyed pixels white.
    @param pixels Array of shape `(height, width, channels)`.
    @param mask Pixels to destroy.
    @return A damaged copy.
    """
    damaged = pixels.copy()
    damaged[mask] = 255
    return damaged
