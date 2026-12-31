"""
@file test_cli.py
@brief Tests of the command line and of image files.
"""

import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from reed_solomon.cli import main
from reed_solomon.images import load_mask, load_pixels, sample_image, save_mask, save_pixels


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

    # 35% of damage is too much when its position is not given.
    assert main(repair) == 1
    assert "FAILURE" in capsys.readouterr().err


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
