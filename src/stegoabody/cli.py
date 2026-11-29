"""Command-line interface: ``stegoabody analyze <image>``."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__
from . import model as model_mod
from .preprocessing import INPUT_SIZE, SUPPORTED_FORMATS, ImageError, load_image, to_model_input

EXIT_OK = 0
EXIT_ERROR = 1  # invalid image, model problem, ...  (argparse itself exits with 2)

RED, GREEN, YELLOW, BOLD = "31", "32", "33", "1"


def _paint(text: str, code: str, enabled: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if enabled else text


def _color_enabled(stream, no_color_flag: bool) -> bool:
    return (
        not no_color_flag
        and "NO_COLOR" not in os.environ
        and hasattr(stream, "isatty")
        and stream.isatty()
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stegoabody",
        description="Detect steganography in an image with the V5 CNN model "
        "(binary classification: Clean / Stego).",
    )
    parser.add_argument(
        "--version", action="version", version=f"stegoabody {__version__}"
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    analyze = sub.add_parser(
        "analyze",
        help="classify one image as Clean or Stego",
        description="Classify a single image. Supported formats: "
        + ", ".join(SUPPORTED_FORMATS)
        + ". The image file is never modified.",
    )
    analyze.add_argument("image", help="path to the image to analyze")
    analyze.add_argument(
        "--model",
        metavar="PATH",
        help="use a model file other than the bundled Steganalysis_V5_Model.h5",
    )
    analyze.add_argument("--no-color", action="store_true", help="disable colored output")
    return parser


def _error(message: str) -> int:
    paint = _color_enabled(sys.stderr, False)
    print(f"{_paint('stegoabody: error:', RED, paint)} {message}", file=sys.stderr)
    return EXIT_ERROR


def run_analyze(args: argparse.Namespace) -> int:
    # 1. Validate the image first, so bad input fails fast without loading TensorFlow.
    try:
        img, info = load_image(args.image)
    except ImageError as exc:
        return _error(str(exc))

    if info.size != INPUT_SIZE:
        print(
            f"Warning: image is {info.width}x{info.height}, but the model expects "
            f"{INPUT_SIZE[0]}x{INPUT_SIZE[1]}. It will be resized (nearest-neighbour), "
            "exactly as the original GUI does; this may reduce reliability.",
            file=sys.stderr,
        )

    batch = to_model_input(img)

    # 2. Load the model and predict.
    try:
        print("Loading model...", file=sys.stderr)
        model = model_mod.load_model(args.model)
        score = model_mod.predict(model, batch)
    except model_mod.ModelError as exc:
        return _error(str(exc))
    result = model_mod.interpret(score)

    # 3. Report.
    color = _color_enabled(sys.stdout, args.no_color)
    tone = RED if result.label == "Stego" else GREEN
    print(f"File        : {Path(args.image).name}")
    print(f"Image       : {info.width}x{info.height} {info.format}, {info.file_size:,} bytes")
    print(f"Prediction  : {_paint(result.label.upper(), BOLD + ';' + tone, color)}")
    print(f"Confidence  : {result.confidence:.2f}%  (raw model score: {result.score:.6f})")
    print(
        "Note        : machine-learning prediction, not proof. The score is the "
        "network's raw\n              sigmoid output, not a calibrated probability."
    )
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "analyze":
        return run_analyze(args)
    return EXIT_ERROR  # unreachable: subcommand is required
