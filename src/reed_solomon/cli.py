"""
@package reed_solomon.cli
@brief Command line: `protect`, `damage`, `repair` and `demo`.

@par Exit status
- 0: success. For `repair` and `demo`, the image is identical to the original.
- 1: the image could not be rebuilt exactly.
- 2: invalid arguments or files, or an output file that already exists.
- 130: interrupted with Ctrl+C.
"""

import argparse
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from .codec import Progress
from .damage import KINDS, apply_damage, damage_mask, original_area_mask
from .images import (
    erased_pixels,
    load_color_profile,
    load_mask,
    load_pixels,
    match_channels,
    sample_image,
    save_mask,
    save_pixels,
    side_by_side,
)
from .protection import Metadata, RepairResult, protect, repair


def _check_outputs(outputs: Iterable[Path], inputs: Iterable[Path], force: bool) -> None:
    """
    @brief Refuse to destroy existing files, before any computation starts.
    @param outputs Files about to be written.
    @param inputs Files read by the command. They are never overwritten.
    @param force Whether other existing files may be overwritten.
    @throws ValueError If a file would be lost.
    """
    existing_inputs = [path for path in inputs if path.exists()]
    for output in outputs:
        if not output.exists():
            continue
        # samefile() also recognises links and names that differ only by case.
        if any(output.samefile(path) for path in existing_inputs):
            raise ValueError(f"{output} is an input file and would be overwritten")
        if not force:
            raise ValueError(f"{output} already exists, use --force to overwrite it")


def _progress(label: str) -> Progress | None:
    """
    @brief Show the progress of a long task on one line of the terminal.
    @param label Name of the task.
    @return Function to call with the completed share, or `None` when the error
            output is not a terminal, to keep logs clean.
    """
    if not sys.stderr.isatty():
        return None

    def show(share: float) -> None:
        end = "\n" if share == 1 else ""
        print(f"\r{label}: {share:4.0%}", end=end, file=sys.stderr, flush=True)

    return show


def _protect(args: argparse.Namespace) -> int:
    """
    @brief Run the `protect` command.
    @param args Parsed arguments.
    @return Exit status.
    """
    metadata_path = args.output.with_suffix(".json")
    _check_outputs([args.output, metadata_path], [args.image], args.force)
    profile = load_color_profile(args.image)
    protected, metadata = protect(
        load_pixels(args.image),
        k=args.k,
        seed=args.seed,
        color_profile=profile,
        progress=_progress("Protecting"),
    )
    save_pixels(args.output, protected, profile)
    metadata_path.write_text(metadata.to_json(), encoding="utf-8")
    print(f"Protected image: {args.output}")
    print(f"Metadata, needed for the repair: {metadata_path}")
    return 0


def _damage(args: argparse.Namespace) -> int:
    """
    @brief Run the `damage` command.
    @param args Parsed arguments.
    @return Exit status.
    """
    mask_path = args.output.with_suffix(".mask.png")
    _check_outputs([args.output, mask_path], [args.image], args.force)
    pixels = load_pixels(args.image)
    mask = damage_mask(pixels.shape[:2], args.fraction, args.kind, args.seed)
    save_pixels(args.output, apply_damage(pixels, mask), load_color_profile(args.image))
    save_mask(mask_path, mask)
    print(f"Damaged image: {args.output} ({mask.mean():.1%} of the pixels destroyed)")
    print(f"Mask of the destroyed pixels: {mask_path}")
    return 0


def _repair(args: argparse.Namespace) -> int:
    """
    @brief Run the `repair` command.
    @param args Parsed arguments.
    @return Exit status.
    """
    inputs = [args.image, args.metadata, *([args.mask] if args.mask else [])]
    _check_outputs([args.output], inputs, args.force)
    metadata = Metadata.from_json(args.metadata.read_text(encoding="utf-8"))
    mask = load_mask(args.mask) if args.mask else None
    pixels = load_pixels(args.image)
    erased = erased_pixels(pixels, metadata.channels)
    if erased is not None:
        print(f"{erased.mean():.1%} of the pixels are transparent: treated as destroyed")
        if mask is not None and mask.shape != erased.shape:
            raise ValueError("the mask and the image have different sizes")
        mask = erased if mask is None else np.logical_or(mask, erased)
    pixels = match_channels(pixels, metadata.channels)
    result = repair(pixels, metadata, mask, progress=_progress("Repairing"))
    save_pixels(args.output, result.pixels, metadata.color_profile)
    print(f"{'Restored' if result.identical else 'Incomplete'} image: {args.output}")
    return _report(result)


def _demo(args: argparse.Namespace) -> int:
    """
    @brief Run the `demo` command: protect, damage and repair in one go.
    @param args Parsed arguments.
    @return Exit status.
    """
    folder = args.output
    names = ("original", "protected", "damaged", "damaged.mask", "restored", "overview")
    outputs = [folder / f"{name}.png" for name in names] + [folder / "protected.json"]
    # The folder belongs to the demo, so earlier results are replaced.
    _check_outputs(outputs, [args.image] if args.image else [], force=True)

    original = load_pixels(args.image) if args.image else sample_image()
    profile = load_color_profile(args.image) if args.image else None
    protected, metadata = protect(original, color_profile=profile, progress=_progress("Protecting"))

    if args.kind == "original":
        mask = original_area_mask(protected.shape[:2], len(original))
    else:
        fraction = args.fraction
        if fraction is None:
            fraction = 0.12 if args.blind else 0.30
        mask = damage_mask(protected.shape[:2], fraction, args.kind, args.seed)
    damaged = apply_damage(protected, mask)
    known_mask = None if args.blind else mask
    result = repair(damaged, metadata, known_mask, progress=_progress("Repairing"))

    folder.mkdir(parents=True, exist_ok=True)
    save_pixels(folder / "original.png", original, profile)
    save_pixels(folder / "protected.png", protected, profile)
    (folder / "protected.json").write_text(metadata.to_json(), encoding="utf-8")
    save_pixels(folder / "damaged.png", damaged, profile)
    save_mask(folder / "damaged.mask.png", mask)
    save_pixels(folder / "restored.png", result.pixels, profile)
    panels = [
        ("Original", original),
        ("Protected", protected),
        ("Damaged", damaged),
        ("Restored", result.pixels),
    ]
    save_pixels(folder / "overview.png", side_by_side(panels))

    known = "unknown" if args.blind else "known"
    print(f"Destroyed {mask.mean():.1%} of the protected image, at {known} positions")
    print(f"Images written to {folder}, start with overview.png")
    return _report(result)


def _report(result: RepairResult) -> int:
    """
    @brief Print the outcome of a repair.
    @param result Outcome to describe.
    @return Exit status: 0 if the image is identical to the original, else 1.
    """
    print(f"Corrected {result.corrected_bytes} bytes in {result.blocks} codewords")
    if result.identical:
        print("SUCCESS: the restored image is identical to the original (SHA-256 match)")
        return 0
    if result.failed_blocks:
        reason = f"{result.failed_blocks} codewords are beyond repair"
    else:
        # Every codeword is valid, but the hash proves that some are not the original.
        reason = "there is too much damage, or the .json file belongs to another image"
    print(f"FAILURE: the result differs from the original: {reason}", file=sys.stderr)
    return 1


def _parser() -> argparse.ArgumentParser:
    """
    @brief Describe the command line.
    @return The parser.
    """
    parser = argparse.ArgumentParser(
        prog="reed-solomon", description="Rebuild damaged images with Reed-Solomon codes."
    )
    commands = parser.add_subparsers(required=True, metavar="command")
    force = argparse.ArgumentParser(add_help=False)
    force.add_argument("--force", action="store_true", help="overwrite existing output files")

    command = commands.add_parser("protect", parents=[force], help="add parity rows below an image")
    command.add_argument("image", type=Path, help="image to protect")
    command.add_argument("output", type=Path, help="protected image (.png)")
    command.add_argument(
        "-k", type=int, default=127, help="data bytes per 255-byte codeword (default: 127)"
    )
    command.add_argument("--seed", type=int, default=0, help="interleaving seed (default: 0)")
    command.set_defaults(run=_protect)

    command = commands.add_parser(
        "damage", parents=[force], help="destroy part of a protected image"
    )
    command.add_argument("image", type=Path, help="protected image")
    command.add_argument("output", type=Path, help="damaged image (.png)")
    command.add_argument("--kind", choices=KINDS, default="rectangle", help="shape of the damage")
    command.add_argument(
        "--fraction", type=float, default=0.30, help="share to destroy, 0 to 1 (default: 0.30)"
    )
    command.add_argument("--seed", type=int, default=0, help="position seed (default: 0)")
    command.set_defaults(run=_damage)

    command = commands.add_parser("repair", parents=[force], help="rebuild the original image")
    command.add_argument("image", type=Path, help="damaged protected image")
    command.add_argument("output", type=Path, help="restored image (.png)")
    command.add_argument(
        "--metadata", type=Path, required=True, help=".json file written by protect"
    )
    command.add_argument(
        "--mask", type=Path, help="mask of the destroyed pixels, which doubles the repair capacity"
    )
    command.set_defaults(run=_repair)

    command = commands.add_parser("demo", help="protect, damage and repair in one go")
    command.add_argument("image", type=Path, nargs="?", help="image (default: a drawn planet)")
    command.add_argument(
        "--kind",
        choices=(*KINDS, "original"),
        default="rectangle",
        help="shape of the damage; 'original' erases the whole picture and keeps only the parity",
    )
    command.add_argument(
        "--fraction", type=float, help="share to destroy (default: 0.30, or 0.12 with --blind)"
    )
    command.add_argument(
        "--blind", action="store_true", help="do not tell the decoder which pixels are destroyed"
    )
    command.add_argument("--seed", type=int, default=0, help="position seed (default: 0)")
    command.add_argument(
        "--output", type=Path, default=Path("demo_output"), help="folder (default: demo_output)"
    )
    command.set_defaults(run=_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    @brief Run the command line.
    @param argv Arguments without the program name. Defaults to `sys.argv`.
    @return Exit status.
    """
    args = _parser().parse_args(argv)
    try:
        status: int = args.run(args)
        return status
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130  # Usual status of a command stopped by Ctrl+C.
