"""CLI entrypoint (`python -m seal_tracker.cli`) for the DINOv3 seal tracker pipeline."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from seal_tracker.annotate import handle_annotate
from seal_tracker.config import BackboneConfig, TrainConfig
from seal_tracker.train import handle_train
from seal_tracker.video import handle_extract_frames

SubcommandHandler = Callable[[argparse.Namespace], int]

if TYPE_CHECKING:
    SubParsers = argparse._SubParsersAction[argparse.ArgumentParser]
else:
    SubParsers = Any


def _unimplemented_handler(command: str) -> SubcommandHandler:
    def _handle(_args: argparse.Namespace) -> int:
        print(f"Error: subcommand '{command}' is not implemented yet.", file=sys.stderr)
        return 1

    return _handle


def register_extract_frames_subcommand(subparsers: SubParsers) -> None:
    """Register the `extract-frames` CLI subcommand."""
    parser = subparsers.add_parser(
        "extract-frames",
        help="Extract native-resolution PNG frames evenly across one or more MP4 videos.",
    )
    parser.add_argument(
        "--videos",
        nargs="+",
        action="extend",
        type=Path,
        required=True,
        help="One or more input MP4 video paths (may be repeated).",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=100,
        help="Total number of frames to extract across the provided videos (default: 100).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for extracted PNG frames and manifest JSON.",
    )
    parser.set_defaults(handler=handle_extract_frames)


def register_annotate_subcommand(subparsers: SubParsers) -> None:
    """Register the `annotate` CLI subcommand."""
    parser = subparsers.add_parser(
        "annotate",
        help="Launch interactive polygon-mask and body-part keypoint annotation tool.",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        required=True,
        help="Directory containing extracted PNG frames to annotate.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for the structured annotations JSON file.",
    )
    parser.set_defaults(handler=handle_annotate)


def register_train_subcommand(subparsers: SubParsers) -> None:
    """Register the `train` CLI subcommand."""
    backbone_defaults = BackboneConfig()
    train_defaults = TrainConfig()

    parser = subparsers.add_parser(
        "train",
        help="Train connected MaskHead and KeypointHead over frozen DINOv3 patch features.",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        required=True,
        help="Directory containing extracted training PNG frames.",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        required=True,
        help="Path to the validated training annotations JSON file.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output checkpoint path for trained head weights (e.g., artifacts/heads.pt).",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=backbone_defaults.model_id,
        help=f"Frozen Hugging Face DINOv3 model ID (default: {backbone_defaults.model_id}).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=train_defaults.epochs,
        help=f"Number of head training epochs (default: {train_defaults.epochs}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=train_defaults.batch_size,
        help=f"Training mini-batch size (default: {train_defaults.batch_size}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=train_defaults.learning_rate,
        help=f"Learning rate for head optimizer (default: {train_defaults.learning_rate}).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(train_defaults.cache_dir),
        help=f"Directory for cached frozen patch features (default: {train_defaults.cache_dir}).",
    )
    parser.set_defaults(handler=handle_train)


def register_predict_subcommand(subparsers: SubParsers) -> None:
    """Register the `predict` CLI subcommand."""
    parser = subparsers.add_parser(
        "predict",
        help="Run frame-by-frame seal mask and keypoint overlay inference on MP4 video(s).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input MP4 file or directory containing MP4 videos.",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        action="extend",
        default=None,
        help="Filenames to exclude when --input is a directory (may be repeated).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained two-head checkpoint (e.g., artifacts/heads.pt).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output MP4 path or directory for rendered overlay videos.",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        help="Optional Hugging Face DINOv3 model ID override (defaults to checkpoint metadata).",
    )
    parser.set_defaults(handler=_unimplemented_handler("predict"))


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser with all four pipeline subcommands."""
    parser = argparse.ArgumentParser(
        prog="python -m seal_tracker.cli",
        description=(
            "DINOv3 Seal Identification POC (frozen backbone + connected two-head pipeline)."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_extract_frames_subcommand(subparsers)
    register_annotate_subcommand(subparsers)
    register_train_subcommand(subparsers)
    register_predict_subcommand(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and dispatch to the selected subcommand."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler: SubcommandHandler = args.handler
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
