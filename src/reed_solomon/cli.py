"""
@package reed_solomon.cli
@brief Command line: `protect`, `damage`, `repair` and `demo`.

@par Exit status
- 0: success. For `repair` and `demo`, the image is identical to the original.
- 1: the image could not be rebuilt exactly.
- 2: invalid arguments or files.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .damage import KINDS, apply_damage, damage_mask, original_area_mask
from .images import (
    load_mask,
    load_pixels,
    sample_image,
    save_mask,
    save_pixels,
    side_by_side,
)
from .protection import Metadata, RepairResult, protect, repair


def _protect(args: argparse.Namespace) -> int:
    """
    @brief Run the `protect` command.
    @param args Parsed arguments.
    @return Exit status.
    """
    protected, metadata = protect(load_pixels(args.image), k=args.k, seed=args.seed)
    save_pixels(args.output, protected)
    metadata_path = args.output.with_suffix(".json")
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
    pixels = load_pixels(args.image)
    mask = damage_mask(pixels.shape[:2], args.fraction, args.kind, args.seed)
    save_pixels(args.output, apply_damage(pixels, mask))
    mask_path = args.output.with_suffix(".mask.png")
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
    metadata = Metadata.from_json(args.metadata.read_text(encoding="utf-8"))
    mask = load_mask(args.mask) if args.mask else None
    result = repair(load_pixels(args.image), metadata, mask)
    save_pixels(args.output, result.pixels)
    print(f"Restored image: {args.output}")
    return _report(result)


def _demo(args: argparse.Namespace) -> int:
    """
    @brief Run the `demo` command: protect, damage and repair in one go.
    @param args Parsed arguments.
    @return Exit status.
    """
    original = load_pixels(args.image) if args.image else sample_image()
    protected, metadata = protect(original)

    if args.kind == "original":
        mask = original_area_mask(protected.shape[:2], len(original))
    else:
        fraction = args.fraction
        if fraction is None:
            fraction = 0.15 if args.blind else 0.35
        mask = damage_mask(protected.shape[:2], fraction, args.kind, args.seed)
    damaged = apply_damage(protected, mask)
    result = repair(damaged, metadata, None if args.blind else mask)

    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    save_pixels(folder / "original.png", original)
    save_pixels(folder / "protected.png", protected)
    (folder / "protected.json").write_text(metadata.to_json(), encoding="utf-8")
    save_pixels(folder / "damaged.png", damaged)
    save_mask(folder / "damaged.mask.png", mask)
    save_pixels(folder / "restored.png", result.pixels)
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
    print(
        f"FAILURE: the restored image differs from the original, "
        f"{result.failed_blocks} codewords are beyond repair",
        file=sys.stderr,
    )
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

    command = commands.add_parser("protect", help="add parity rows below an image")
    command.add_argument("image", type=Path, help="image to protect")
    command.add_argument("output", type=Path, help="protected image (.png)")
    command.add_argument(
        "-k", type=int, default=127, help="data bytes per 255-byte codeword (default: 127)"
    )
    command.add_argument("--seed", type=int, default=0, help="interleaving seed (default: 0)")
    command.set_defaults(run=_protect)

    command = commands.add_parser("damage", help="destroy part of a protected image")
    command.add_argument("image", type=Path, help="protected image")
    command.add_argument("output", type=Path, help="damaged image (.png)")
    command.add_argument("--kind", choices=KINDS, default="rectangle", help="shape of the damage")
    command.add_argument(
        "--fraction", type=float, default=0.35, help="share to destroy, 0 to 1 (default: 0.35)"
    )
    command.add_argument("--seed", type=int, default=0, help="position seed (default: 0)")
    command.set_defaults(run=_damage)

    command = commands.add_parser("repair", help="rebuild the original image")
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
        "--fraction", type=float, help="share to destroy (default: 0.35, or 0.15 with --blind)"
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
        return args.run(args)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
