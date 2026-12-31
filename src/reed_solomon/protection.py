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

import base64
import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import numpy.typing as npt

from .codec import Progress, ReedSolomon
from .galois import Bytes, Mask
from .interleaver import Element, Interleaver

## @brief Version of the layout, stored in the metadata.
FORMAT_VERSION = 1


@dataclass(frozen=True)
class Metadata:
    """@brief Everything needed to repair a protected image, besides its pixels."""

    # `= field()` keeps a field mandatory. It is only there for Doxygen, which
    # ignores attributes without a value and misplaces their description.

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
    ## @brief ICC color profile in base64, or `None`. It affects display, not pixels.
    icc_profile: str | None = None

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
        if not isinstance(self.icc_profile, str | None):
            raise ValueError("invalid metadata: wrong color profile")
        _ = self.color_profile  # Raises ValueError if the base64 text is broken.

    @property
    def color_profile(self) -> bytes | None:
        """
        @brief ICC profile of the original image.
        @return The decoded profile, or `None` if the image has none.
        """
        if self.icc_profile is None:
            return None
        return base64.b64decode(self.icc_profile, validate=True)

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
        fields = json.loads(text)
        if not isinstance(fields, dict):
            raise ValueError("invalid metadata: a JSON object is expected")
        # Checked first, because another version may have fields unknown here.
        version = fields.get("version", FORMAT_VERSION)
        if version != FORMAT_VERSION:
            raise ValueError(f"unsupported format version: {version}")
        try:
            return cls(**fields)
        except TypeError as error:
            raise ValueError(f"invalid metadata: {error}") from error


@dataclass(frozen=True)
class RepairResult:
    """@brief Outcome of repair()."""

    # See Metadata for the reason of `= field()`.

    ## @brief Rebuilt pixels, of shape `(height, width, channels)`.
    pixels: Bytes = field()
    ## @brief Whether the pixels match the SHA-256 of the original.
    identical: bool = field()
    ## @brief Total number of codewords.
    blocks: int = field()
    ## @brief Codewords that could not be repaired.
    failed_blocks: int = field()
    ## @brief Bytes whose value was corrected, parity included.
    corrected_bytes: int = field()


def _hash(pixels: Bytes) -> str:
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


def _to_codewords(
    protected: npt.NDArray[Element], metadata: Metadata, orders: tuple[Interleaver, Interleaver]
) -> npt.NDArray[Element]:
    """
    @brief Gather the bytes of a protected image into codewords.
    @param protected Array of shape `metadata.protected_shape`, of any type.
    @param metadata Description of the protected image.
    @param orders Result of _interleavers(), which is slow to compute.
    @return Array of shape `(blocks, n)`.
    """
    blocks, n, k = metadata.blocks, metadata.n, metadata.k
    stream = protected.reshape(-1)
    # The zeros completing the last codeword are not stored: they are known.
    data = np.zeros(blocks * k, dtype=protected.dtype)
    data[: metadata.data_size] = stream[: metadata.data_size]
    parity = stream[metadata.data_size :][: blocks * (n - k)]
    data_order, parity_order = orders
    return np.hstack(
        [
            data_order.shuffle(data).reshape(blocks, k),
            parity_order.shuffle(parity).reshape(blocks, n - k),
        ]
    )


def protect(
    pixels: Bytes,
    *,
    n: int = 255,
    k: int = 127,
    seed: int = 0,
    color_profile: bytes | None = None,
    progress: Progress | None = None,
) -> tuple[Bytes, Metadata]:
    """
    @brief Add parity rows below an image.
    @param pixels `uint8` array of shape `(height, width, channels)`.
    @param n Codeword length.
    @param k Data bytes per codeword. Lower values repair more and cost more.
    @param seed Seed of the interleaving.
    @param color_profile Optional ICC profile, kept in the metadata.
    @param progress Optional function called with the completed share, from 0 to 1.
    @return The protected pixels and the metadata needed to repair them.
    @throws ValueError If the pixels or the parameters are invalid.
    """
    if pixels.ndim != 3 or pixels.dtype != np.uint8:
        raise ValueError("expected uint8 pixels of shape (height, width, channels)")
    height, width, channels = pixels.shape
    icc_profile = base64.b64encode(color_profile).decode("ascii") if color_profile else None
    metadata = Metadata(height, width, channels, n, k, seed, _hash(pixels), icc_profile=icc_profile)

    data = np.zeros(metadata.blocks * k, dtype=np.uint8)
    data[: pixels.size] = pixels.reshape(-1)
    data_order, parity_order = _interleavers(metadata)
    codewords = ReedSolomon(n, k).encode_blocks(
        data_order.shuffle(data).reshape(-1, k), progress=progress
    )
    parity = parity_order.unshuffle(codewords[:, k:].reshape(-1))

    protected = np.zeros(metadata.protected_shape, dtype=np.uint8)
    protected[:height] = pixels
    protected[height:].reshape(-1)[: parity.size] = parity
    return protected, metadata


def repair(
    protected: Bytes,
    metadata: Metadata,
    damaged: Mask | None = None,
    *,
    progress: Progress | None = None,
) -> RepairResult:
    """
    @brief Rebuild the original image from a damaged protected image.
    @param protected Damaged pixels, of shape `metadata.protected_shape`.
    @param metadata Metadata returned by protect().
    @param damaged Optional boolean mask `(height, width)` of the protected image,
           true where a pixel is known to be destroyed. It doubles the number of
           bytes that can be repaired.
    @param progress Optional function called with the completed share, from 0 to 1.
    @return The rebuilt pixels and a report. Always check
            RepairResult.identical: codewords that fail are left as received.
    @throws ValueError If the pixels or the mask do not match the metadata.
    """
    if protected.shape != metadata.protected_shape or protected.dtype != np.uint8:
        raise ValueError(
            f"expected uint8 pixels of shape {metadata.protected_shape}, got {protected.shape}"
        )
    if damaged is not None:
        if damaged.shape != protected.shape[:2] or damaged.dtype != bool:
            raise ValueError("the damage mask must be boolean and cover the protected image")

    orders = _interleavers(metadata)
    erased = None
    if damaged is not None:
        damaged_bytes = np.broadcast_to(damaged[:, :, None], protected.shape)
        erased = _to_codewords(damaged_bytes, metadata, orders)
    codewords = _to_codewords(protected, metadata, orders)
    result = ReedSolomon(metadata.n, metadata.k).decode_blocks(codewords, erased, progress=progress)

    data = orders[0].unshuffle(result.blocks[:, : metadata.k].reshape(-1))
    pixels = data[: metadata.data_size].reshape(metadata.height, metadata.width, metadata.channels)
    return RepairResult(
        pixels=pixels,
        identical=_hash(pixels) == metadata.sha256,
        blocks=metadata.blocks,
        failed_blocks=int(result.failed.sum()),
        corrected_bytes=result.corrected,
    )
