# Reed-Solomon image repair

Destroy part of an image, then rebuild it **exactly**, down to the last bit.

![A planet, the same image with parity rows below, a large white hole in it, and the restored planet](docs/images/overview.png)

This project implements Reed-Solomon error correction from scratch in Python: finite field arithmetic, encoder and decoder. The same family of codes lets a phone read a dirty QR code and helped the Voyager probes send pictures from the outer planets.

## Quick start

You need Python 3.10 or later.

```sh
git clone https://github.com/paulolvsq/reed-solomon.git
cd reed-solomon
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
reed-solomon demo
```

The demo draws a planet, protects it, destroys 30% of the result and rebuilds the original. Open `demo_output/overview.png` to see each step. It takes about a second and ends with:

```text
SUCCESS: the restored image is identical to the original (SHA-256 match)
```

Other things to try:

```sh
reed-solomon demo photo.png            # your own image
reed-solomon demo --blind              # the decoder is not told where the damage is
reed-solomon demo --kind original      # erase the WHOLE picture, keep only the parity
reed-solomon demo --kind stripes       # or: noise, rectangle
reed-solomon demo --fraction 0.6       # too much damage: the failure is reported
```

Large photos work too. The time grows with the number of pixels, and all processor cores are used. As an example, on a 12-core Mac:

| Image | Protect | Repair (30% known damage) | Memory |
|---|---|---|---|
| 1.5 megapixels | 0.6 s | 2.4 s | 0.6 GB |
| 12 megapixels | 5 s | 19 s | 2.1 GB |

## Step by step

```sh
# 1. Add parity rows below the image. Also writes protected.json.
reed-solomon protect photo.png protected.png

# 2. Destroy part of it. Also writes damaged.mask.png.
reed-solomon damage protected.png damaged.png --fraction 0.3

# 3. Rebuild the original.
reed-solomon repair damaged.png restored.png --metadata protected.json --mask damaged.mask.png
```

You can replace step 2 with any image editor: paint over up to about 12% of `protected.png`, keep its size, save it as PNG, and run `repair` without `--mask`. If you use an eraser that leaves transparent pixels, `repair` knows where the damage is, and you can erase up to about 30%. It does not matter if the editor adds an alpha channel or saves a grayscale image as RGB. Avoid this with partly transparent originals, because editors may alter the colors of transparent pixels.

`protect`, `damage` and `repair` never overwrite an existing file, unless you add `--force`. `demo` replaces its own earlier results. No command ever overwrites its input files.

`repair` exits with status 0 only if the result is identical to the original. Run `reed-solomon <command> --help` for all options.

### From Python

Protect and repair pixels held in a NumPy array:

```python
import numpy as np

from reed_solomon import protect, repair

original = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
protected, metadata = protect(original)

mask = np.zeros(protected.shape[:2], dtype=bool)  # True where a pixel is destroyed.
mask[10:50, 5:60] = True
protected[mask] = 0

result = repair(protected, metadata, mask)
assert result.identical  # Always check it: a repair can fail.
assert np.array_equal(result.pixels, original)
```

Or use the codec alone, on any bytes:

```python
from reed_solomon import ReedSolomon

code = ReedSolomon(n=20, k=16)  # 4 parity bytes: repairs 2 unknown errors
word = bytearray(code.encode(b"Hello, Voyager!!"))
word[0] ^= 0xFF
word[9] ^= 0x42
assert code.decode(word) == b"Hello, Voyager!!"
```

## How it works

### The idea

Two points define a line. If you send five points of the same line and one arrives wrong, the other four still agree, so the wrong one stands out and can be corrected.

Reed-Solomon applies the same principle to polynomials of higher degree: it makes them satisfy more conditions than necessary, so that damage breaks some of them. In the version used here, the message is not a list of points but the *coefficients* of the polynomial:

1. The `k` data bytes are the first coefficients.
2. The encoder computes `n - k` more coefficients, the *parity* bytes, so that the whole polynomial equals **zero at `n - k` points chosen in advance**.
3. The receiver evaluates the polynomial at those points. Any result other than zero reveals damage, and gives one equation to locate and repair it.

The result, a *codeword* of `n` bytes, can be repaired as long as:

> 2 × errors + erasures ≤ n − k

- An **error** is a wrong byte at an unknown position. It costs two parity bytes: one to find it, one to fix it.
- An **erasure** is a byte known to be lost. It costs only one.

No code with the same amount of parity can guarantee more.

### Arithmetic on bytes: GF(2⁸)

These computations need division, and results that always fit in one byte. Ordinary integers offer neither, but the finite field GF(2⁸) does. Its 256 elements are the 256 byte values:

- **Addition** is XOR. Subtraction is the same operation.
- **Multiplication** treats bytes as polynomials with binary coefficients, and reduces the product modulo x⁸ + x⁴ + x³ + x² + 1 (`0x11D`).

Every non-zero element is a power of α = 2, so products can be computed by adding logarithms.

### Encoding

The *generator polynomial* g(x) = (x − 1)(x − α)(x − α²)… has n − k roots. The encoder divides the data, shifted by n − k places, by g(x) and appends the remainder. Every codeword is then a multiple of g(x), and the data stays readable at the front.

This is the principle described above: a polynomial is a multiple of g(x) exactly when it is zero at every root of g(x). The roots 1, α, α²… are the points chosen in advance.

### Decoding

1. **Syndromes.** Evaluate the received polynomial at the roots of g(x). All zeros means a valid codeword. Otherwise the values depend only on the errors, not on the data.
2. **Berlekamp-Massey.** Find the shortest recurrence that generates the syndromes. It gives the *error locator*, a polynomial whose roots encode the damaged positions. Known erasures are used as a starting point.
3. **Chien search.** Test every position to find those roots.
4. **Forney's formula.** Compute the value to XOR into each damaged byte.

The program applies each step to about a thousand codewords at once with NumPy, and shares these batches between processor cores.

### A worked example

Take the data `1 2 3` and two parity bytes. All operations are in GF(2⁸).

- **Encoding.** The roots are 1 and α = 2, so g(x) = (x − 1)(x − 2) = x² + 3x + 2. The remainder of the division is `4 4`, and the codeword is `1 2 3 4 4`, that is x⁴ + 2x³ + 3x² + 4x + 4.
- **Damage.** The second byte changes from 2 to 7. The receiver gets `1 7 3 4 4` and knows neither where nor how large the error is.
- **Syndromes.** At x = 1 the polynomial gives S₀ = 1 ⊕ 7 ⊕ 3 ⊕ 4 ⊕ 4 = 5. At x = 2 it gives S₁ = 40. They are not zero, so there is an error.
- **Position.** An error of value Y on the coefficient of xᵖ adds Y to S₀ and Y·2ᵖ to S₁. So 2ᵖ = S₁ / S₀ = 40 / 5 = 8, and p = 3: the coefficient of x³, which is the second byte.
- **Value.** Y = S₀ = 5, and 7 ⊕ 5 = 2. The byte is repaired.

Two equations gave two unknowns, the position and the value. This is why an error costs two parity bytes and an erasure, whose position is known, only one. With several errors the equations are mixed together, and Berlekamp-Massey, Chien and Forney are needed to separate them.

### From codewords to images

A hole in an image destroys many neighbouring bytes. If they belonged to the same codeword, it would be lost. **Interleaving** solves this: each codeword takes its bytes from pseudo-random places all over the image, so every codeword receives a similar share of the damage.

The default code is RS(255, 127), with 128 parity bytes per codeword. The protected image is about twice as large as the original.

| | Limit per codeword | Recommended maximum |
|---|---|---|
| Damage at known positions | 128 of 255 bytes (50%) | 30% of the pixels |
| Damage at unknown positions | 64 of 255 bytes (25%) | 12% of the pixels |

The recommended values are lower because the damage is not spread perfectly evenly, and one unlucky codeword is enough to spoil the image. The more codewords an image has, the more likely an unlucky one becomes. Estimated risk of failure:

| Damage | 256 × 256 image (1,549 codewords) | 12-megapixel photo (283,465 codewords) |
|---|---|---|
| 30%, known positions | below 0.001% | below 0.001% |
| 35%, known positions | 0.04% | 6.5% |
| 12%, unknown positions | below 0.001% | 0.08% |
| 15%, unknown positions | 1.4% | 92% |

These figures assume that each byte is destroyed independently. Real damage is often slightly more favorable. A failure is always reported, never hidden.

Erasing the original picture entirely is a special case. Each codeword loses exactly its 127 data bytes, so 128 parity bytes always suffice.

### Limits

- **Redundancy is not magic.** The parity contains as much information as the image. Without it, nothing can be rebuilt.
- **The `.json` file must stay intact.** It holds the image size, the seed, the hash and the color profile.
- **Pixels must not move.** Resizing, cropping or saving as JPEG changes nearly every byte.
- **Too much damage can go unnoticed by the code itself**, which may find another valid codeword. The SHA-256 of the original pixels catches this.
- **Pixels are restored, not the file.** The ICC color profile is kept too, but the PNG file may differ in compression and other metadata.
- **One still image, 8 bits per channel.** Animated images, multi-page files, 16-bit and CMYK images are refused.
- **Everything is held in memory.** Plan for about 2 GB for a 12-megapixel photo.
- **The size is limited.** Pillow refuses images above about 179 million pixels. This applies to the protected image, which is about twice as large as the original.

### QR codes and space links

- **QR codes** use this same field and generator, with shorter codewords. Their four levels L, M, Q and H recover about 7%, 15%, 25% and 30% of the codewords (in QR vocabulary, a "codeword" is one byte). The tests reproduce the parity of published QR codes.
- **Voyager** combined RS(255, 223) with a convolutional code. The CCSDS standard for space links uses the same size with another field and other roots:

```python
from reed_solomon import GF256, ReedSolomon

ccsds = ReedSolomon(255, 223, field=GF256(0x187, 0xAD), first_root=112)
```

This matches the CCSDS code in the conventional basis. Real links also use a "dual basis" representation of bytes, which is not implemented here.

## Development

With `make` (macOS, Linux):

| Command | Effect |
|---|---|
| `make install` | Create `.venv` with the development tools |
| `make test` | Run all tests and measure coverage |
| `make lint` | Check style, formatting and types |
| `make docs` | Generate the documentation |
| `make demo` | Run the demo |

On Windows, activate the environment, run `pip install -e ".[dev]"`, then call `pytest`, `ruff check .`, `mypy` and `doxygen` directly.

### Documentation

The code is documented with [Doxygen](https://www.doxygen.nl). Install it with `brew install doxygen`, `sudo apt install doxygen` or `winget install DimitriVanHeesch.Doxygen`, then run `make docs` and open `docs/html/index.html`. Avoid Doxygen 1.18.0, which sometimes crashes with a `Bus error`: upgrade it, or run the command again. The *Test List* page describes what each test proves.

### Tests

The tests run through GitHub Actions on every pull request and every push to `main`, on Linux, macOS and Windows. They include:

- every product and every triple of field elements, checked exhaustively;
- comparison with published QR codes and with the independent library [`reedsolo`](https://pypi.org/project/reedsolo/);
- randomly generated codes, messages and damage, up to the exact correction limit;
- behaviour beyond the limit, where a failure must never look like a success;
- complete image scenarios, compared byte for byte.

### Source code

Read `src/reed_solomon/` in this order: `galois.py`, `polynomial.py`, `codec.py`, `interleaver.py`, `protection.py`.

## License

[MIT](LICENSE)
