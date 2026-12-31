"""
@package reed_solomon.protection
@brief Protect the pixels of an image, and rebuild them after damage.

@par Layout of a protected image
The code is systematic, so the original picture stays visible. Parity bytes are
stored as extra rows of pixels below it:

@verbatim
+--------------------+
|                    |
|   original image   |   data bytes
|                    |
+--------------------+
|                    |
|  looks like noise  |   parity bytes, then zeros up to the end of the row
|                    |
+--------------------+
@endverbatim

Each codeword takes `k` bytes scattered over the picture and `n - k` bytes
scattered over the parity area.

The metadata (size, code, seed, hash) is stored separately and is assumed to be
intact.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np

from .codec import ReedSolomon
from .interleaver import Interleaver

# Doxygen ignores attributes that have no value. `field()` makes it see them, and
# they remain mandatory.

## @brief Version of the layout, stored in the metadata.
FORMAT_VERSION = 1


@dataclass(frozen=True)
class Metadata:
    """@brief Everything needed to repair a protected image, besides its pixels."""

    ## @brief Height of the original image, in pixels.
    height: int = field()
    ## @brief Width of the original image, in pixels.
    width: int = field()
    ## @brief Bytes per pixel: 1 (L), 2 (LA), 3 (RGB) or 4 (RGBA).
    channels: int = field()
    ## @brief Codeword length.
    n: int = field()
    ## @brief Data bytes per codeword.
    k: int = field()
    ## @brief Seed of the interleaving.
    seed: int = field()
    ## @brief SHA-256 of the original pixels, to prove that a repair is exact.
    sha256: str = field()
    ## @brief Layout version.
    version: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        """
        @brief Validate the fields, which may come from a file.
        @throws ValueError If a field is missing its expected type or range.
        """
        numbers = (self.height, self.width, self.channels, self.n, self.k, self.seed)
        if any(type(number) is not int for number in numbers) or not isinstance(self.sha256, str):
            raise ValueError("invalid metadata: wrong field type")
        if self.version != FORMAT_VERSION:
            raise ValueError(f"unsupported format version: {self.version}")
        if self.height < 1 or self.width < 1 or self.channels not in (1, 2, 3, 4):
            raise ValueError("invalid metadata: wrong image dimensions")
        if not 0 < self.k < self.n <= 255:
            raise ValueError("invalid metadata: 0 < k < n <= 255 is required")
        if not 0 <= self.seed < 2**64:
            raise ValueError("invalid metadata: the seed must fit in 64 bits")

    @property
    def data_size(self) -> int:
        """
        @brief Size of the original image.
        @return Number of bytes.
        """
        return self.height * self.width * self.channels

    @property
    def blocks(self) -> int:
        """
        @brief Number of codewords. The last one is completed with zeros.
        @return Number of codewords.
        """
        return -(-self.data_size // self.k)

    @property
    def protected_shape(self) -> tuple[int, int, int]:
        """
        @brief Shape of the protected image.
        @return Height, width and channels.
        """
        row_size = self.width * self.channels
        parity_rows = -(-self.blocks * (self.n - self.k) // row_size)
        return self.height + parity_rows, self.width, self.channels

    def to_json(self) -> str:
        """
        @brief Serialise the metadata.
        @return A JSON object.
        """
        return json.dumps(asdict(self), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Metadata":
        """
        @brief Read metadata written by to_json().
        @param text A JSON object.
        @return The validated metadata.
        @throws ValueError If the text is not valid metadata.
        """
        try:
            return cls(**json.loads(text))
        except TypeError as error:
            raise ValueError(f"invalid metadata: {error}") from error


@dataclass(frozen=True)
class RepairResult:
    """@brief Outcome of repair()."""

    ## @brief Rebuilt pixels, of shape `(height, width, channels)`.
    pixels: np.ndarray = field()
    ## @brief Whether the pixels match the SHA-256 of the original.
    identical: bool = field()
    ## @brief Total number of codewords.
    blocks: int = field()
    ## @brief Codewords that could not be repaired.
    failed_blocks: int = field()
    ## @brief Bytes whose value was corrected, parity included.
    corrected_bytes: int = field()


def _hash(pixels: np.ndarray) -> str:
    """
    @brief Hash pixels.
    @param pixels Array to hash.
    @return Hexadecimal SHA-256.
    """
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def _interleavers(metadata: Metadata) -> tuple[Interleaver, Interleaver]:
    """
    @brief Build the permutations of the data area and of the parity area.
    @param metadata Description of the protected image.
    @return Data permutation, then parity permutation.
    """
    data_slots = metadata.blocks * metadata.k
    parity_slots = metadata.blocks * (metadata.n - metadata.k)
    # Any fixed change of seed works: it only makes both orders unrelated.
    return Interleaver(data_slots, metadata.seed), Interleaver(parity_slots, metadata.seed ^ 1)


def _to_codewords(protected: np.ndarray, metadata: Metadata) -> np.ndarray:
    """
    @brief Gather the bytes of a protected image into codewords.
    @param protected Array of shape `metadata.protected_shape`, of any type.
    @param metadata Description of the protected image.
    @return Array of shape `(blocks, n)`.
    """
    blocks, n, k = metadata.blocks, metadata.n, metadata.k
    stream = protected.reshape(-1)
    # The zeros completing the last codeword are not stored: they are known.
    data = np.zeros(blocks * k, dtype=protected.dtype)
    data[: metadata.data_size] = stream[: metadata.data_size]
    parity = stream[metadata.data_size :][: blocks * (n - k)]
    data_order, parity_order = _interleavers(metadata)
    return np.hstack(
        [
            data_order.shuffle(data).reshape(blocks, k),
            parity_order.shuffle(parity).reshape(blocks, n - k),
        ]
    )


def protect(
    pixels: np.ndarray, *, n: int = 255, k: int = 127, seed: int = 0
) -> tuple[np.ndarray, Metadata]:
    """
    @brief Add parity rows below an image.
    @param pixels `uint8` array of shape `(height, width, channels)`.
    @param n Codeword length.
    @param k Data bytes per codeword. Lower values repair more and cost more.
    @param seed Seed of the interleaving.
    @return The protected pixels and the metadata needed to repair them.
    @throws ValueError If the pixels or the parameters are invalid.
    """
    if pixels.ndim != 3 or pixels.dtype != np.uint8:
        raise ValueError("expected uint8 pixels of shape (height, width, channels)")
    height, width, channels = pixels.shape
    metadata = Metadata(height, width, channels, n, k, seed, _hash(pixels))

    data = np.zeros(metadata.blocks * k, dtype=np.uint8)
    data[: pixels.size] = pixels.reshape(-1)
    data_order, parity_order = _interleavers(metadata)
    codewords = ReedSolomon(n, k).encode_blocks(data_order.shuffle(data).reshape(-1, k))
    parity = parity_order.unshuffle(codewords[:, k:].reshape(-1))

    protected = np.zeros(metadata.protected_shape, dtype=np.uint8)
    protected[:height] = pixels
    protected[height:].reshape(-1)[: parity.size] = parity
    return protected, metadata


def repair(
    protected: np.ndarray, metadata: Metadata, damaged: np.ndarray | None = None
) -> RepairResult:
    """
    @brief Rebuild the original image from a damaged protected image.
    @param protected Damaged pixels, of shape `metadata.protected_shape`.
    @param metadata Metadata returned by protect().
    @param damaged Optional boolean mask `(height, width)` of the protected image,
           true where a pixel is known to be destroyed. It doubles the number of
           bytes that can be repaired.
    @return The rebuilt pixels and a report. Always check
            RepairResult.identical: codewords that fail are left as received.
    @throws ValueError If the pixels or the mask do not match the metadata.
    """
    if protected.shape != metadata.protected_shape or protected.dtype != np.uint8:
        raise ValueError(
            f"expected uint8 pixels of shape {metadata.protected_shape}, got {protected.shape}"
        )
    erased = None
    if damaged is not None:
        if damaged.shape != protected.shape[:2] or damaged.dtype != bool:
            raise ValueError("the damage mask must be boolean and cover the protected image")
        damaged_bytes = np.broadcast_to(damaged[:, :, None], protected.shape)
        erased = _to_codewords(damaged_bytes, metadata)

    code = ReedSolomon(metadata.n, metadata.k)
    result = code.decode_blocks(_to_codewords(protected, metadata), erased)

    data_order, _ = _interleavers(metadata)
    data = data_order.unshuffle(result.blocks[:, : metadata.k].reshape(-1))
    pixels = data[: metadata.data_size].reshape(metadata.height, metadata.width, metadata.channels)
    return RepairResult(
        pixels=pixels,
        identical=_hash(pixels) == metadata.sha256,
        blocks=metadata.blocks,
        failed_blocks=int(result.failed.sum()),
        corrected_bytes=result.corrected,
    )
