"""
@file test_cli.py
@brief Tests of the command line and of image files.
"""

import subprocess
import sys

import numpy as np
import pytest
from PIL import Image, ImageCms

from reed_solomon import cli
from reed_solomon.cli import main
from reed_solomon.images import (
    erased_pixels,
    load_color_profile,
    load_mask,
    load_pixels,
    match_channels,
    sample_image,
    save_mask,
    save_pixels,
)


@pytest.fixture
def picture(tmp_path):
    """@brief A small planet saved as a PNG file."""
    path = tmp_path / "planet.png"
    save_pixels(path, sample_image(48))
    return path


def test_full_workflow(picture, tmp_path, capsys):
    """@test protect, damage and repair chained through files give back the same pixels."""
    protected, damaged, restored = (tmp_path / f"{name}.png" for name in ("p", "d", "r"))
    assert main(["protect", str(picture), str(protected)]) == 0
    assert main(["damage", str(protected), str(damaged)]) == 0
    assert (load_pixels(damaged) != load_pixels(protected)).any()
    repair = ["repair", str(damaged), str(restored), "--metadata", str(tmp_path / "p.json")]
    assert main([*repair, "--mask", str(tmp_path / "d.mask.png")]) == 0
    np.testing.assert_array_equal(load_pixels(restored), load_pixels(picture))
    assert "SUCCESS" in capsys.readouterr().out

    # The default damage is too much when its position is not given.
    assert main([*repair, "--force"]) == 1
    output = capsys.readouterr()
    assert "FAILURE" in output.err
    assert "beyond repair" in output.err
    assert "Incomplete image" in output.out
    assert "Restored image" not in output.out


@pytest.mark.parametrize("options", [[], ["--blind"], ["--kind", "original"]])
def test_demo_scenarios(picture, tmp_path, options):
    """@test Every documented demo rebuilds the image and writes its files."""
    folder = tmp_path / "out"
    assert main(["demo", str(picture), "--output", str(folder), *options]) == 0
    np.testing.assert_array_equal(load_pixels(folder / "restored.png"), load_pixels(picture))
    assert {path.name for path in folder.iterdir()} == {
        "original.png",
        "protected.png",
        "protected.json",
        "damaged.png",
        "damaged.mask.png",
        "restored.png",
        "overview.png",
    }


def test_demo_reports_failure(picture, tmp_path):
    """@test The exit status is 1 when the damage is beyond repair."""
    arguments = ["demo", str(picture), "--fraction", "0.7", "--output", str(tmp_path / "out")]
    assert main(arguments) == 1


def test_errors_are_readable(picture, tmp_path, capsys):
    """@test Bad files give exit status 2 and a message, not a traceback."""
    assert main(["protect", str(tmp_path / "missing.png"), str(tmp_path / "x.png")]) == 2
    assert main(["protect", str(picture), str(tmp_path / "x.jpg")]) == 2
    errors = capsys.readouterr().err
    assert errors.count("error:") == 2
    assert "lossless" in errors


def test_module_entry_point():
    """@test `python -m reed_solomon` works in a fresh interpreter."""
    command = [sys.executable, "-m", "reed_solomon", "--help"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "demo" in result.stdout


@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_png_round_trip(tmp_path, channels):
    """@test Every supported pixel format survives a PNG file unchanged."""
    pixels = np.random.default_rng(0).integers(0, 256, (7, 5, channels), dtype=np.uint8)
    save_pixels(tmp_path / "image.png", pixels)
    np.testing.assert_array_equal(load_pixels(tmp_path / "image.png"), pixels)


def test_mask_round_trip(tmp_path):
    """@test A damage mask survives a PNG file unchanged."""
    mask = np.random.default_rng(0).random((7, 5)) > 0.5
    save_mask(tmp_path / "mask.png", mask)
    np.testing.assert_array_equal(load_mask(tmp_path / "mask.png"), mask)


def test_unusual_formats(tmp_path):
    """@test Palette, 1-bit and rotated images are decoded, 16-bit ones are refused."""
    path = tmp_path / "image.png"
    rgb = Image.fromarray(sample_image(16))

    palette = rgb.quantize(8)
    palette.save(path)
    np.testing.assert_array_equal(load_pixels(path), np.array(palette.convert("RGB")))
    palette.save(path, transparency=0)
    assert load_pixels(path).shape == (16, 16, 4)

    rgb.convert("1").save(path)
    assert load_pixels(path).shape == (16, 16, 1)

    exif = Image.Exif()
    exif[0x0112] = 6  # "Rotate 90 degrees clockwise to display".
    rgb.crop((0, 0, 16, 8)).save(path, exif=exif)
    assert load_pixels(path).shape == (16, 8, 3)

    Image.fromarray(np.zeros((4, 4), dtype=np.uint16)).save(path)
    with pytest.raises(ValueError, match="unsupported"):
        load_pixels(path)


# ------------------------------------------------------------- images edited by hand


@pytest.mark.parametrize(
    ("original_mode", "edited_mode"),
    [("RGB", "RGBA"), ("L", "RGB"), ("L", "RGBA"), ("L", "LA"), ("LA", "RGBA")],
)
def test_editor_that_adds_channels(tmp_path, original_mode, edited_mode):
    """@test An image painted in an editor is repaired even if its pixel format changed."""
    paths = {name: tmp_path / f"{name}.png" for name in ("original", "protected", "edited", "r")}
    Image.fromarray(sample_image(48)).convert(original_mode).save(paths["original"])
    assert main(["protect", str(paths["original"]), str(paths["protected"])]) == 0

    with Image.open(paths["protected"]) as image:
        edited = image.convert(edited_mode)
    color = {"RGB": (255, 0, 0), "RGBA": (255, 0, 0, 255), "LA": (255, 255)}[edited_mode]
    edited.paste(color, (5, 10, 25, 30))
    edited.save(paths["edited"])

    metadata = str(tmp_path / "protected.json")
    assert main(["repair", str(paths["edited"]), str(paths["r"]), "--metadata", metadata]) == 0
    np.testing.assert_array_equal(load_pixels(paths["r"]), load_pixels(paths["original"]))


def test_lost_channels_are_reported():
    """@test Removing colors or transparency cannot be undone, and says so."""
    with pytest.raises(ValueError, match="1 channels instead of 3"):
        match_channels(np.zeros((2, 2, 1), dtype=np.uint8), 3)


# ----------------------------------------------------------------- existing files


def test_inputs_are_never_overwritten(picture, tmp_path, capsys):
    """@test No command replaces a file that it reads, even with --force."""
    protected, metadata = tmp_path / "p.png", tmp_path / "p.json"
    assert main(["protect", str(picture), str(protected)]) == 0
    demo_input = tmp_path / "original.png"
    demo_input.write_bytes(picture.read_bytes())
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}

    commands = [
        ["protect", str(picture), str(picture), "--force"],
        ["damage", str(protected), str(protected), "--force"],
        ["repair", str(protected), str(protected), "--metadata", str(metadata), "--force"],
        ["demo", str(demo_input), "--output", str(tmp_path)],
    ]
    for command in commands:
        assert main(command) == 2, command
    assert capsys.readouterr().err.count("is an input file") == len(commands)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("existing", ["p.png", "p.json"])
def test_other_files_need_force(picture, tmp_path, capsys, existing):
    """@test Existing files, including the implicit .json, are only replaced with --force."""
    (tmp_path / existing).write_text("precious")
    command = ["protect", str(picture), str(tmp_path / "p.png")]
    assert main(command) == 2
    assert "--force" in capsys.readouterr().err
    assert (tmp_path / existing).read_text() == "precious"
    assert main([*command, "--force"]) == 0
    assert load_pixels(tmp_path / "p.png").shape[0] > 48


# ------------------------------------------------------------ color, size and frames


def test_color_profile_is_kept(tmp_path):
    """@test The ICC profile reaches the restored file, even if an editor dropped it."""
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    paths = {name: tmp_path / f"{name}.png" for name in ("photo", "p", "d", "stripped", "r")}
    save_pixels(paths["photo"], sample_image(24), profile)
    assert main(["protect", str(paths["photo"]), str(paths["p"])]) == 0
    assert main(["damage", str(paths["p"]), str(paths["d"]), "--fraction", "0.05"]) == 0
    assert load_color_profile(paths["p"]) == load_color_profile(paths["d"]) == profile

    save_pixels(paths["stripped"], load_pixels(paths["d"]))
    assert load_color_profile(paths["stripped"]) is None
    metadata = str(tmp_path / "p.json")
    assert main(["repair", str(paths["stripped"]), str(paths["r"]), "--metadata", metadata]) == 0
    assert load_color_profile(paths["r"]) == profile


def test_animations_are_refused(tmp_path, capsys):
    """@test An animation is refused instead of silently keeping its first frame."""
    frames = [Image.new("L", (8, 8), shade) for shade in (0, 120, 250)]
    path = tmp_path / "animation.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:])
    assert main(["protect", str(path), str(tmp_path / "p.png")]) == 2
    assert "animated" in capsys.readouterr().err
    assert not (tmp_path / "p.png").exists()


def test_phone_photos_with_auxiliary_images_are_accepted(tmp_path):
    """@test The main photo of a multi-picture JPEG (MPO) is read normally."""
    path = tmp_path / "photo.mpo"
    photo = Image.fromarray(sample_image(16))
    photo.save(path, save_all=True, append_images=[Image.new("RGB", (8, 8))])
    with Image.open(path) as image:
        assert image.is_animated  # Pillow reports several frames...
    assert load_pixels(path).shape == (16, 16, 3)  # ...but the photo is still accepted.


def test_images_that_are_too_large(picture, tmp_path, capsys, monkeypatch):
    """@test Oversized images give a clear error, and are never written unreadable."""
    # 48 x 48 pixels can be opened, but the protected image, twice as large, could not.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 48 * 48)
    assert main(["protect", str(picture), str(tmp_path / "p.png")]) == 2
    assert "opened again" in capsys.readouterr().err
    assert not (tmp_path / "p.png").exists()

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    assert main(["protect", str(picture), str(tmp_path / "p.png")]) == 2
    assert "too many pixels" in capsys.readouterr().err


def test_wrong_metadata_is_explained(tmp_path, capsys):
    """@test When all codewords are valid but the hash differs, the message says why."""
    for name, shade in (("a", 0), ("b", 9)):
        save_pixels(tmp_path / f"{name}.png", np.full((8, 8, 3), shade, dtype=np.uint8))
        assert main(["protect", str(tmp_path / f"{name}.png"), str(tmp_path / f"p{name}.png")]) == 0
    command = ["repair", str(tmp_path / "pa.png"), str(tmp_path / "r.png")]
    assert main([*command, "--metadata", str(tmp_path / "pb.json")]) == 1
    error = capsys.readouterr().err
    assert "another image" in error
    assert "0 codewords" not in error


@pytest.mark.parametrize("terminal", [True, False])
def test_progress_is_only_shown_in_a_terminal(picture, tmp_path, capsys, monkeypatch, terminal):
    """@test Progress goes to the terminal, and stays out of redirected output."""
    monkeypatch.setattr(sys.stderr, "isatty", lambda: terminal)
    assert main(["demo", str(picture), "--output", str(tmp_path / "out")]) == 0
    output = capsys.readouterr()
    assert ("Protecting: 100%\n" in output.err) == terminal
    assert ("Repairing: 100%\n" in output.err) == terminal
    assert "%\r" not in output.out
    if not terminal:
        assert output.err == ""


@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
def test_demo_of_a_large_photo(picture, tmp_path, monkeypatch):
    """@test The overview is reduced, so that it never exceeds the size limit of Pillow."""
    save_pixels(tmp_path / "photo.png", np.zeros((600, 600, 3), dtype=np.uint8))
    # The protected image fits, but four full-size panels would not.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 600 * 600 * 3 // 2)
    folder = tmp_path / "out"
    arguments = ["demo", str(tmp_path / "photo.png"), "--fraction", "0.01"]
    assert main([*arguments, "--output", str(folder)]) == 0
    assert max(load_pixels(folder / "overview.png").shape) < 4 * 1000


def test_interruption_is_clean(picture, tmp_path, capsys, monkeypatch):
    """@test Ctrl+C gives a short message and the usual exit status."""

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "protect", interrupted)
    assert main(["protect", str(picture), str(tmp_path / "p.png")]) == 130
    assert capsys.readouterr().err.strip() == "interrupted"


# --------------------------------------------------------------------- transparency


@pytest.mark.parametrize(("mode", "color"), [("RGB", (1, 2, 3)), ("L", 7), ("1", 0)])
def test_transparent_color_is_kept(tmp_path, mode, color):
    """@test A color declared transparent in the file becomes an alpha channel."""
    image = Image.new(mode, (6, 4), 1 if mode == "1" else "white")
    image.putpixel((2, 1), color)
    image.save(tmp_path / "image.png", transparency=color)
    pixels = load_pixels(tmp_path / "image.png")
    assert pixels.shape == (4, 6, 4 if mode == "RGB" else 2)
    expected = np.full((4, 6), 255)
    expected[1, 2] = 0
    np.testing.assert_array_equal(pixels[:, :, -1], expected)


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_erased_pixels_are_known_damage(tmp_path, capsys, mode):
    """@test Pixels made transparent by an eraser count as known, even next to a mask."""
    original, protected, edited, restored, mask_path = (
        tmp_path / f"{name}.png" for name in ("o", "p", "e", "r", "m")
    )
    Image.fromarray(sample_image(64)).convert(mode).save(original)
    assert main(["protect", str(original), str(protected)]) == 0
    with Image.open(protected) as image:
        pixels = np.array(image.convert("RGBA"))
    pixels[: len(pixels) * 3 // 10] = 0  # 30% would be too much at unknown positions.
    pixels[-6:] = (9, 9, 9, 255)  # Painted, and given by the mask.
    Image.fromarray(pixels).save(edited)
    mask = np.zeros(pixels.shape[:2], dtype=bool)
    mask[-6:] = True
    save_mask(mask_path, mask)

    command = ["repair", str(edited), str(restored), "--metadata", str(tmp_path / "p.json")]
    assert main([*command, "--mask", str(mask_path)]) == 0
    assert "transparent: treated as destroyed" in capsys.readouterr().out
    np.testing.assert_array_equal(load_pixels(restored), load_pixels(original))

    save_mask(mask_path, mask[:-1])
    assert main([*command, "--mask", str(mask_path), "--force"]) == 2
    assert "different sizes" in capsys.readouterr().err


def test_erased_pixels_need_an_added_alpha_channel():
    """@test Transparency that belongs to the original is not taken for damage."""
    transparent = np.zeros((2, 2, 4), dtype=np.uint8)
    assert erased_pixels(transparent, 4) is None
    assert erased_pixels(transparent, 2) is None
    assert erased_pixels(transparent[:, :, :3], 3) is None
    assert erased_pixels(np.full((2, 2, 4), 255, dtype=np.uint8), 3) is None
    assert erased_pixels(transparent, 3).all()


def test_mask_with_transparent_background(tmp_path):
    """@test A mask drawn on a transparent layer only selects what was drawn."""
    pixels = np.full((4, 5, 4), (255, 255, 255, 0), dtype=np.uint8)  # Hidden white.
    pixels[1, 2] = (0, 0, 255, 255)
    pixels[3, 3] = (0, 0, 0, 255)  # Black means intact.
    Image.fromarray(pixels).save(tmp_path / "mask.png")
    assert np.argwhere(load_mask(tmp_path / "mask.png")).tolist() == [[1, 2]]
