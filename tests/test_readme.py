"""
@file test_readme.py
@brief Checks that the examples of the README are true.
"""

import re
from math import comb
from pathlib import Path

import numpy as np
import pytest

from reed_solomon import Metadata, ReedSolomon

## @brief Text of the README.
README = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("block", re.findall(r"```python\n(.*?)```", README, re.DOTALL))
def test_python_examples_run(block):
    """@test Every Python example of the README runs, assertions included."""
    exec(block, {})


def test_worked_example():
    """@test Each number of the section "A worked example" is reproduced by the code."""
    code = ReedSolomon(n=5, k=3)
    field = code.field
    assert "`1 2 3 4 4`" in README
    assert "`1 7 3 4 4`" in README
    assert code.encode(bytes([1, 2, 3])) == bytes([1, 2, 3, 4, 4])
    received = np.array([[1, 7, 3, 4, 4]], dtype=np.uint8)
    s0, s1 = code.syndromes(received)[0]
    assert (s0, s1) == (5, 40)
    assert field.div(s1, s0) == 8 == field.alpha_pow(3)
    assert 7 ^ s0 == 2
    assert code.decode(received.tobytes()) == bytes([1, 2, 3])


def failure_risk(codewords: int, damage: float, capacity: int) -> float:
    """@brief Probability that at least one codeword loses more than `capacity` bytes."""
    lost = sum(
        comb(255, i) * damage**i * (1 - damage) ** (255 - i) for i in range(capacity + 1, 256)
    )
    return 1 - (1 - lost) ** codewords


@pytest.mark.parametrize(
    ("row", "damage", "capacity"),
    [
        ("30%, known", 0.30, 128),
        ("35%, known", 0.35, 128),
        ("12%, unknown", 0.12, 64),
        ("15%, unknown", 0.15, 64),
    ],
)
def test_failure_risks(row, damage, capacity):
    """@test The table of failure risks matches the binomial distribution."""
    cells = re.search(rf"^\| {row} positions \| (.*) \| (.*) \|$", README, re.MULTILINE).groups()
    for cell, (height, width) in zip(cells, [(256, 256), (3000, 4000)], strict=True):
        codewords = Metadata(height, width, 3, 255, 127, 0, "").blocks
        assert f"({codewords:,} codewords)" in README
        percent = 100 * failure_risk(codewords, damage, capacity)
        if cell.startswith("below "):
            assert percent < float(cell.removeprefix("below ").rstrip("%"))
        else:
            assert float(cell.rstrip("%")) == pytest.approx(percent, rel=0.1)
