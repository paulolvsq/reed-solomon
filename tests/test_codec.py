"""
@file test_codec.py
@brief Tests of the encoder and decoder, up to and beyond the correction limit.

Three independent sources of truth are used: published QR code examples, the
third-party library `reedsolo`, and a plain polynomial division.
"""

from itertools import combinations

import numpy as np
import pytest
import reedsolo
from hypothesis import given, settings
from hypothesis import strategies as st

from reed_solomon import codec
from reed_solomon.codec import DecodeError, ReedSolomon
from reed_solomon.galois import GF256


def corrupt(word: bytes, positions, rng: np.random.Generator) -> bytes:
    """@brief Change each given byte to a different random value."""
    damaged = bytearray(word)
    for position in positions:
        damaged[position] ^= int(rng.integers(1, 256))
    return bytes(damaged)


# ---------------------------------------------------------------------- encoding


@pytest.mark.parametrize(
    ("data", "parity"),
    [
        pytest.param(
            "10 20 0C 56 61 80 EC 11 EC 11 EC 11 EC 11 EC 11",
            "A5 24 D4 C1 ED 36 C7 87 2C 55",
            id="iso-18004-01234567",
        ),
        pytest.param(
            "20 5B 0B 78 D1 72 DC 4D 43 40 EC 11 EC 11 EC 11",
            "C4 23 27 77 EB D7 E7 E2 5D 17",
            id="hello-world",
        ),
    ],
)
def test_published_qr_codes(data, parity):
    """@test The parity of two published version 1-M QR codes is reproduced."""
    code = ReedSolomon(n=26, k=16)
    assert code.encode(bytes.fromhex(data)) == bytes.fromhex(data + parity)


@pytest.mark.parametrize(
    ("n", "k", "modulus", "generator", "first_root"),
    [
        pytest.param(255, 223, 0x11D, 2, 0, id="default"),
        pytest.param(255, 127, 0x11D, 2, 0, id="image"),
        pytest.param(255, 223, 0x187, 0xAD, 112, id="ccsds"),
        pytest.param(40, 11, 0x11D, 2, 1, id="shortened"),
        pytest.param(2, 1, 0x11D, 2, 0, id="smallest"),
    ],
)
def test_matches_reedsolo(n, k, modulus, generator, first_root):
    """@test Codewords equal those of `reedsolo`, which can also repair them."""
    rng = np.random.default_rng(1)
    code = ReedSolomon(n, k, field=GF256(modulus, generator), first_root=first_root)
    other = reedsolo.RSCodec(n - k, nsize=n, prim=modulus, generator=generator, fcr=first_root)
    for _ in range(5):
        data = rng.bytes(k)
        word = code.encode(data)
        assert word == bytes(other.encode(data))
        damaged = corrupt(word, rng.choice(n, (n - k) // 2, replace=False), rng)
        assert code.decode(damaged) == bytes(other.decode(damaged)[0]) == data


def test_parity_is_the_division_remainder():
    """@test The parity equals the remainder of a schoolbook polynomial division."""
    code, field = ReedSolomon(30, 20), GF256()
    data = np.random.default_rng(2).bytes(20)

    generator = [1]  # Descending order, product of (x - alpha^i).
    for i in range(10):
        shifted, scaled = [*generator, 0], [0, *field.mul(field.alpha_pow(i), generator)]
        generator = [int(a) ^ int(b) for a, b in zip(shifted, scaled, strict=True)]
    dividend = list(data) + [0] * 10
    for i in range(20):
        quotient = dividend[i]
        for j, coefficient in enumerate(generator):
            dividend[i + j] ^= int(field.mul(quotient, coefficient))

    assert code.encode(data) == data + bytes(dividend[20:])


def test_code_is_linear():
    """@test The XOR of two codewords is the codeword of the XOR of their data."""
    code = ReedSolomon()
    a, b = np.random.default_rng(3).integers(0, 256, (2, 1, code.k), dtype=np.uint8)
    np.testing.assert_array_equal(
        code.encode_blocks(a) ^ code.encode_blocks(b), code.encode_blocks(a ^ b)
    )


# ------------------------------------------------------- within the correction limit


@st.composite
def damaged_words(draw):
    """@brief Any code, any message, and any damage with 2 * errors + erasures <= n - k."""
    n = draw(st.integers(2, 255))
    k = draw(st.integers(max(1, n - 64), n - 1))
    erasures = draw(st.integers(0, n - k))
    errors = draw(st.integers(0, min((n - k - erasures) // 2, n - erasures)))
    return n, k, errors, erasures, draw(st.integers(0, 254)), draw(st.integers(0, 2**32 - 1))


@settings(max_examples=300, deadline=None)
@given(damaged_words())
def test_any_correctable_damage_is_repaired(case):
    """@test Random codes repair every mix of errors and erasures within the limit."""
    n, k, errors, erasures, first_root, seed = case
    rng = np.random.default_rng(seed)
    code = ReedSolomon(n, k, first_root=first_root)
    data = rng.bytes(k)
    positions = rng.choice(n, errors + erasures, replace=False)
    damaged = corrupt(code.encode(data), positions, rng)
    assert code.decode(damaged, erasures=positions[errors:].tolist()) == data


@pytest.mark.parametrize("k", [223, 127])
def test_every_mix_at_the_exact_limit(k):
    """@test All mixes with 2 * errors + erasures = n - k are repaired."""
    rng = np.random.default_rng(4)
    code = ReedSolomon(255, k)
    data = rng.bytes(k)
    word = code.encode(data)
    for errors in range(code.parity // 2 + 1):
        erasures = code.parity - 2 * errors
        positions = rng.choice(255, errors + erasures, replace=False)
        damaged = corrupt(word, positions, rng)
        assert code.decode(damaged, erasures=positions[errors:].tolist()) == data


def test_every_single_error():
    """@test All 3,825 single-byte errors of a 15-byte codeword are repaired."""
    code = ReedSolomon(15, 13)
    word = np.frombuffer(code.encode(bytes(range(13))), dtype=np.uint8)
    damaged = np.tile(word, (15 * 255, 1))
    rows = np.arange(len(damaged))
    damaged[rows, rows % 15] ^= (rows // 15 + 1).astype(np.uint8)
    result = code.decode_blocks(damaged)
    assert not result.failed.any()
    assert (result.blocks == word).all()
    assert result.corrected == len(damaged)


def test_any_k_bytes_are_enough():
    """@test Every choice of n - k erased bytes is repaired: the code is optimal (MDS)."""
    rng = np.random.default_rng(5)
    code = ReedSolomon(12, 7)
    data = rng.bytes(7)
    word = code.encode(data)
    for lost in combinations(range(12), 5):
        assert code.decode(corrupt(word, lost, rng), erasures=lost) == data


def test_erasures_may_hold_the_right_value():
    """@test Declaring intact bytes as erased is harmless, and duplicates count once."""
    code = ReedSolomon(20, 10)
    word = code.encode(b"0123456789")
    assert code.decode(word, erasures=range(20)) == b"0123456789"  # No syndrome: intact.
    damaged = corrupt(word, [0, 15], np.random.default_rng(6))
    assert code.decode(damaged, erasures=[0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 15]) == b"0123456789"


# ------------------------------------------------------- beyond the correction limit


def test_too_many_erasures_are_reported():
    """@test One erasure more than n - k is refused."""
    code = ReedSolomon(20, 10)
    damaged = corrupt(code.encode(bytes(10)), range(11), np.random.default_rng(7))
    with pytest.raises(DecodeError):
        code.decode(damaged, erasures=range(11))


@pytest.mark.parametrize(("n", "k"), [(255, 223), (20, 16), (255, 251), (255, 250)])
def test_beyond_the_limit_never_returns_a_non_codeword(n, k):
    """
    @test With one error too many, decoding fails or lands on another codeword.

    The original is then out of reach. A returned word must still be valid and
    lie within the correction radius of the received word.
    """
    rng = np.random.default_rng(8)
    code = ReedSolomon(n, k)
    radius = code.parity // 2
    words = code.encode_blocks(rng.integers(0, 256, (400, k), dtype=np.uint8))
    damaged = words.copy()
    for row in damaged:
        row[rng.choice(n, radius + 1, replace=False)] ^= rng.integers(
            1, 256, radius + 1, dtype=np.uint8
        )
    result = code.decode_blocks(damaged)
    decoded = ~result.failed
    assert result.failed.any()
    np.testing.assert_array_equal(result.blocks[result.failed], damaged[result.failed])
    assert not code.syndromes(result.blocks[decoded]).any()
    assert ((result.blocks != damaged).sum(axis=1)[decoded] <= radius).all()
    assert (result.blocks != words).any(axis=1).all()


def test_undetected_wrong_decoding_exists():
    """@test A weak code can return wrong data silently, hence the SHA-256 of images."""
    code = ReedSolomon(255, 253)
    word = np.frombuffer(code.encode(bytes(253)), dtype=np.uint8)
    rng = np.random.default_rng(9)
    outcomes = set()
    for _ in range(50):
        damaged = corrupt(word.tobytes(), rng.choice(255, 2, replace=False), rng)
        try:
            outcomes.add(code.decode(damaged) == bytes(253))
        except DecodeError:
            pass
    assert outcomes == {False}


def test_accepted_results_are_always_codewords():
    """
    @test Whatever is received, a result that is not a failure has zero syndromes.

    This checks the proof given in ReedSolomon._error_pattern(), which explains why
    the decoder does not verify its own result.
    """
    rng = np.random.default_rng(11)
    for n, k, first_root in ((255, 251, 0), (255, 250, 112), (60, 54, 1)):
        code = ReedSolomon(n, k, first_root=first_root)
        received = rng.integers(0, 256, (600, n), dtype=np.uint8)
        erased = np.zeros(received.shape, dtype=bool)
        for row, mask in enumerate(erased):
            mask[rng.choice(n, row % (n - k + 1), replace=False)] = True
        result = code.decode_blocks(received, erased)
        assert 0 < result.failed.sum() < len(received)  # Both outcomes are exercised.
        assert not code.syndromes(result.blocks[~result.failed]).any()


# --------------------------------------------------------------------- block interface


def test_blocks_are_independent():
    """@test Intact, damaged and lost codewords coexist, across internal batches."""
    rng = np.random.default_rng(10)
    code = ReedSolomon(12, 8)
    data = rng.integers(0, 256, (5000, 8), dtype=np.uint8)  # Several batches of 1024.
    words = code.encode_blocks(data)
    damaged, erased = words.copy(), np.zeros(words.shape, dtype=bool)
    damaged[10, [0, 11]] ^= 0x55
    damaged[4500, :4] ^= 0xAA  # Row numbers in different batches.
    erased[4500, :4] = True
    damaged[4999, :5] ^= 0x0F
    erased[4999, :5] = True
    received = damaged.copy()

    result = code.decode_blocks(damaged, erased)

    np.testing.assert_array_equal(damaged, received)  # The input is left untouched.
    assert np.flatnonzero(result.failed).tolist() == [4999]
    np.testing.assert_array_equal(result.blocks[:4999], words[:4999])
    assert result.corrected == 6
    assert code.encode(data[4500].tobytes()) == words[4500].tobytes()


def mixed_damage(code: ReedSolomon, rows: int, seed: int):
    """@brief Codewords with every number of erasures, and errors around the limit."""
    rng = np.random.default_rng(seed)
    words = code.encode_blocks(rng.integers(0, 256, (rows, code.k), dtype=np.uint8))
    erased = np.zeros(words.shape, dtype=bool)
    for row in range(rows):
        erasures = int(rng.integers(0, code.parity + 2))
        errors = max(0, (code.parity - erasures) // 2 + int(rng.integers(-1, 2)))
        positions = rng.choice(code.n, erasures + errors, replace=False)
        words[row, positions] ^= rng.integers(0, 256, len(positions), dtype=np.uint8)
        erased[row, positions[:erasures]] = True
    return words, erased


@pytest.mark.parametrize(("n", "k", "first_root"), [(255, 223, 0), (60, 39, 112), (30, 27, 1)])
def test_batch_equals_one_by_one(n, k, first_root):
    """@test Codewords decoded together give the same result as each one alone."""
    code = ReedSolomon(n, k, first_root=first_root)
    words, erased = mixed_damage(code, rows=300, seed=12)
    together = code.decode_blocks(words, erased)
    assert 0 < together.failed.sum() < len(words)  # Both outcomes are exercised.
    for row in range(len(words)):
        alone = code.decode_blocks(words[row : row + 1], erased[row : row + 1])
        assert alone.failed[0] == together.failed[row]
        np.testing.assert_array_equal(alone.blocks[0], together.blocks[row])


@pytest.mark.parametrize("size", [1, 7, 100, 101])
def test_batch_size_changes_nothing(monkeypatch, size):
    """@test Results do not depend on how rows are split between threads."""
    code = ReedSolomon(40, 30)
    words, erased = mixed_damage(code, rows=100, seed=13)
    data = words[:, :30]
    decoded, encoded = code.decode_blocks(words, erased), code.encode_blocks(data)
    monkeypatch.setattr(codec, "_BATCH", size)
    again = code.decode_blocks(words, erased)
    np.testing.assert_array_equal(again.blocks, decoded.blocks)
    np.testing.assert_array_equal(again.failed, decoded.failed)
    assert again.corrected == decoded.corrected
    np.testing.assert_array_equal(code.encode_blocks(data), encoded)


def test_progress_is_reported(monkeypatch):
    """@test Progress grows after each batch and ends at exactly 1."""
    monkeypatch.setattr(codec, "_BATCH", 25)
    code, shares = ReedSolomon(20, 10), []
    words = code.encode_blocks(np.zeros((90, 10), dtype=np.uint8), progress=shares.append)
    assert shares == [0.25, 0.5, 0.75, 1]
    shares.clear()
    code.decode_blocks(words, progress=shares.append)
    assert shares == [0.25, 0.5, 0.75, 1]


def test_small_inputs_start_no_thread(monkeypatch):
    """@test A single batch is processed directly, with the same progress reports."""
    monkeypatch.setattr(codec, "ThreadPoolExecutor", None)  # Any use would fail.
    code, shares = ReedSolomon(20, 10), []
    words = code.encode_blocks(np.zeros((90, 10), dtype=np.uint8), progress=shares.append)
    assert not code.decode_blocks(words, progress=shares.append).failed.any()
    assert shares == [1, 1]


def test_no_codeword_at_all():
    """@test Empty input gives empty output."""
    code = ReedSolomon(20, 10)
    words = code.encode_blocks(np.zeros((0, 10), dtype=np.uint8))
    result = code.decode_blocks(words)
    assert result.blocks.shape == (0, 20)
    assert (len(result.failed), result.corrected) == (0, 0)


@pytest.mark.parametrize(("n", "k"), [(255, 0), (10, 10), (10, 11), (256, 200)])
def test_invalid_codes_are_rejected(n, k):
    """@test Parameters outside 0 < k < n <= 255 raise an error."""
    with pytest.raises(ValueError):
        ReedSolomon(n, k)


def test_invalid_inputs_are_rejected():
    """@test Wrong lengths, positions, shapes and types raise an error."""
    code = ReedSolomon(20, 10)
    word = code.encode(bytes(10))
    with pytest.raises(ValueError, match="10 data bytes"):
        code.encode(bytes(9))
    with pytest.raises(ValueError, match="20 bytes"):
        code.decode(word[:-1])
    for index in (-1, 20):
        with pytest.raises(ValueError, match="outside"):
            code.decode(word, erasures=[index])
    with pytest.raises(ValueError, match="uint8"):
        code.encode_blocks(np.zeros((1, 10), dtype=int))
    with pytest.raises(ValueError, match="shape"):
        code.syndromes(np.zeros(20, dtype=np.uint8))
    blocks = np.zeros((2, 20), dtype=np.uint8)
    for mask in (np.zeros((1, 20), dtype=bool), np.zeros((2, 20), dtype=np.uint8)):
        with pytest.raises(ValueError, match="mask"):
            code.decode_blocks(blocks, mask)
