"""
@package reed_solomon.images
@brief Reading, writing and drawing images with Pillow.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

## @brief Pillow mode for each number of channels.
_MODES = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}


@contextmanager
def _open(path: Path) -> Iterator[Image.Image]:
    """
    @brief Open an image, with a readable error if Pillow finds it too large.
    @param path Image to open.
    @return Context manager that gives the Pillow image.
    @throws ValueError If the image exceeds the size limit of Pillow.
    @throws OSError If the file cannot be read.
    """
    try:
        with Image.open(path) as file:
            yield file
    except Image.DecompressionBombError as error:
        raise ValueError(f"{path}: the image has too many pixels") from error


def load_pixels(path: Path) -> np.ndarray:
    """
    @brief Read an image as raw pixels.

    Palette and 1-bit images are expanded without loss, and the EXIF rotation is
    applied. These decoded pixels are the reference that gets protected.

    @param path Any image format that Pillow can read.
    @return `uint8` array of shape `(height, width, channels)`.
    @throws ValueError If the image is animated, too large, or does not fit in
            8 bits per channel.
    @throws OSError If the file cannot be read.
    """
    with _open(path) as file:
        # Phones write MPO files: a normal photo followed by auxiliary images,
        # such as a depth map. Only the photo matters, so they are accepted.
        if getattr(file, "is_animated", False) and file.format != "MPO":
            raise ValueError(f"{path}: animated or multi-page images are not supported")
        image = ImageOps.exif_transpose(file)
    if image.mode == "P":
        image = image.convert("RGBA" if "transparency" in image.info else "RGB")
    elif image.mode == "1":
        image = image.convert("L")
    if image.mode not in _MODES.values():
        raise ValueError(f"{path}: unsupported pixel format {image.mode}, convert it to RGB first")
    pixels = np.array(image, dtype=np.uint8)
    return pixels.reshape(image.height, image.width, -1)


def load_color_profile(path: Path) -> bytes | None:
    """
    @brief Read the ICC profile, which tells how to display the pixel values.
    @param path Any image format that Pillow can read.
    @return The profile, or `None` if the image has none.
    """
    with _open(path) as file:
        return file.info.get("icc_profile")


def match_channels(pixels: np.ndarray, channels: int) -> np.ndarray:
    """
    @brief Undo the change of pixel format made by some image editors.

    Editors often add an alpha channel, or save grayscale images as RGB. Both
    changes only add channels, so the original ones can be extracted.

    @param pixels `uint8` array of shape `(height, width, any)`.
    @param channels Number of channels of the protected image.
    @return Pixels with the expected number of channels.
    @throws ValueError If channels were removed: their content is lost.
    """
    found = pixels.shape[2]
    if found == channels:
        return pixels
    if found < channels:
        raise ValueError(
            f"the image has {found} channels instead of {channels}: "
            "it was saved in a format that loses color or transparency"
        )
    if channels == 2:  # Gray + alpha, saved as RGBA.
        return pixels[:, :, [0, 3]]
    # Extra channels come last. In a gray image saved as RGB, all three are
    # equal, except where a color was painted: those pixels are damaged anyway.
    return pixels[:, :, :channels]


def save_pixels(path: Path, pixels: np.ndarray, color_profile: bytes | None = None) -> None:
    """
    @brief Write pixels to a PNG file.
    @param path Destination, which must end in `.png`: a lossy format such as
           JPEG would alter every byte.
    @param pixels `uint8` array of shape `(height, width, channels)`.
    @param color_profile Optional ICC profile to embed.
    @throws ValueError If the extension is not `.png`, or if the image is too
            large to be opened again.
    """
    if path.suffix.lower() != ".png":
        raise ValueError(f"{path}: the output must be a .png file, which is lossless")
    # Pillow refuses to open images above twice this limit. A protected image is
    # larger than its original, so it could otherwise be written but never read.
    limit = Image.MAX_IMAGE_PIXELS
    if limit is not None and pixels.shape[0] * pixels.shape[1] > 2 * limit:
        raise ValueError(f"{path}: the image would have too many pixels to be opened again")
    _to_image(pixels).save(path, icc_profile=color_profile)


def load_mask(path: Path) -> np.ndarray:
    """
    @brief Read a damage mask.
    @param path Image where destroyed pixels are not black.
    @return Boolean array of shape `(height, width)`.
    """
    with _open(path) as file:
        return np.array(file.convert("L")) > 0


def save_mask(path: Path, mask: np.ndarray) -> None:
    """
    @brief Write a damage mask as a black and white PNG file.
    @param path Destination, which must end in `.png`.
    @param mask Boolean array of shape `(height, width)`.
    """
    save_pixels(path, mask[:, :, None].astype(np.uint8) * 255)


def sample_image(size: int = 256) -> np.ndarray:
    """
    @brief Draw a ringed planet, so that the demo needs no external file.
    @param size Height and width in pixels.
    @return RGB pixels.
    """
    rng = np.random.default_rng(1977)  # Launch year of the Voyager probes.
    y, x = np.mgrid[0:size, 0:size] / size - 0.5
    pixels = np.stack([12 + 20 * (y + 0.5), 10 + 12 * (x + 0.5), 38 + 50 * (y + 0.5)], axis=-1)

    stars = rng.random((size, size)) > 0.995
    pixels[stars] = rng.integers(120, 256, (int(stars.sum()), 1))

    radius = np.hypot(x, y)
    planet = radius < 0.25
    bands = 0.8 + 0.2 * np.sin(45 * y + 3 * np.sin(6 * x))
    light = np.clip(1.1 - 2.2 * (x + y), 0.15, 1.2)
    pixels[planet] = ((bands * light)[..., None] * (225, 170, 110))[planet]

    # A tilted ellipse. Its upper half passes behind the planet.
    along, across = x + 0.3 * y, y - 0.3 * x
    ring_radius = np.hypot(along, across * 4)
    ring = (ring_radius > 0.33) & (ring_radius < 0.45) & (~planet | (across > 0))
    shade = 0.75 + 0.25 * np.sin(160 * ring_radius)
    pixels[ring] = (shade[..., None] * (215, 200, 175))[ring]
    return np.clip(pixels, 0, 255).astype(np.uint8)


def side_by_side(panels: list[tuple[str, np.ndarray]]) -> np.ndarray:
    """
    @brief Assemble captioned images into one picture.
    @param panels Caption and pixels of each image, from left to right.
    @return RGB pixels.
    """
    margin, caption_height = 16, 28
    images = [(caption, _to_image(pixels).convert("RGB")) for caption, pixels in panels]
    width = sum(image.width + margin for _, image in images) + margin
    height = max(image.height for _, image in images) + caption_height + margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(14)
    left = margin
    for caption, image in images:
        draw.text((left, 6), caption, fill="black", font=font)
        canvas.paste(image, (left, caption_height))
        draw.rectangle(
            (left - 1, caption_height - 1, left + image.width, caption_height + image.height),
            outline="gray",
        )
        left += image.width + margin
    return np.array(canvas)


def _to_image(pixels: np.ndarray) -> Image.Image:
    """
    @brief Convert pixels to a Pillow image.
    @param pixels `uint8` array of shape `(height, width, channels)`.
    @return The image, in the mode that matches the number of channels.
    """
    # Pillow expects grayscale arrays without a channel axis.
    return Image.fromarray(pixels[:, :, 0] if pixels.shape[2] == 1 else pixels)
