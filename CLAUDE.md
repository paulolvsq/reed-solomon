# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

- `make install`: create `.venv` with the development tools
- `make test`: all tests, fails below 95% coverage
- `.venv/bin/pytest --no-cov tests/test_codec.py::test_every_single_error`: one test (`--no-cov` avoids the coverage threshold)
- `make lint` (ruff, then mypy in strict mode on `src`) / `make format`
- `make docs`: Doxygen, output in `docs/html`. It must print no warning. The README is included through `docs/mainpage.dox`, because Doxygen 1.18 crashes at random, mostly on direct Markdown input. Run it again if that happens; 1.19 is fixed.
- `make demo`: end-to-end run, output in `demo_output`

The README image `docs/images/overview.png` is a copy of `demo_output/overview.png`. `tests/test_readme.py` runs the Python examples and recomputes the worked example and the failure risks: update both together.

## Architecture

`galois` → `polynomial` → `codec` is a generic RS(n, k) codec. `interleaver` and `protection` apply it to pixels. `damage`, `images` and `cli` only serve the demonstration.

Conventions that span several files:

- Polynomials are `uint8` arrays in ascending order. Codewords are in transmission order: byte `j` is the coefficient of x^(n-1-j).
- The codec works on batches: one row per codeword, all steps vectorised, batches spread over threads by `_run_batches` (NumPy releases the GIL). Never loop over codewords in Python.
- In `_find_locators`, rows must be sorted by number of erasures, so that the active rows are always a prefix.
- `Interleaver` sorts SplitMix64 outputs and inverts them instead of calling `argsort`. The order must stay exactly the same.
- `protection` stores the image unchanged, with parity as extra pixel rows below it. Zeros that complete the last codeword are not stored.
- The layout is a file format. `Interleaver` uses SplitMix64 instead of NumPy's generators to stay stable, and `test_format_is_frozen` pins the result. An intentional change requires a new `FORMAT_VERSION`.
- Beyond its limit the decoder can return a wrong but valid codeword. `RepairResult.identical` (SHA-256) is the only proof of success. The risk of failure grows with the number of codewords, so a rate measured on a small image does not hold for a photo.
- Optional `Metadata` fields such as `icc_profile` need a default value, so that older `.json` files stay readable.
- Commands call `_check_outputs` before any work: outputs never replace an input, and other files only with `--force`.

## Documentation style

Comments are in English. Docstrings use Doxygen commands (`@brief`, `@param`, `@return`, `@throws`), and attributes use `##` comments. Dataclass fields need `= field()`, otherwise Doxygen attaches their comment to the wrong member. Use raw docstrings (`r"""`) when they contain LaTeX. Each test states what it proves with `@test`, which feeds the generated Test List.
