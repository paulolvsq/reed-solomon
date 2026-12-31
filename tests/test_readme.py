"""
@file test_readme.py
@brief Checks that the examples of the README are true.
"""

import re
from pathlib import Path

import numpy as np
import pytest

from reed_solomon import ReedSolomon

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
