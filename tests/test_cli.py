"""Unit tests for the seal_tracker.cli entrypoint and subcommand wiring."""

import subprocess
import sys
from pathlib import Path

import pytest

from seal_tracker.cli import build_parser, main
from seal_tracker.config import BackboneConfig, TrainConfig


def test_cli_module_help_lists_all_four_subcommands() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "seal_tracker.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    for command in ("extract-frames", "annotate", "train", "predict"):
        assert command in result.stdout


@pytest.mark.parametrize("subcommand", ["extract-frames", "annotate", "train", "predict"])
def test_each_subcommand_help_exits_zero(subcommand: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "seal_tracker.cli", subcommand, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert subcommand in result.stdout


def test_extract_frames_parses_paths_with_spaces_and_mixed_case() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "extract-frames",
            "--videos",
            "Seal-Vid/00272 gerade.mp4",
            "Seal-Vid/DJI_0059.MP4",
            "Seal-Vid/DJI_0997.MP4",
            "--num-frames",
            "100",
            "--out",
            "data/frames/",
        ]
    )

    assert args.command == "extract-frames"
    assert args.videos == [
        Path("Seal-Vid/00272 gerade.mp4"),
        Path("Seal-Vid/DJI_0059.MP4"),
        Path("Seal-Vid/DJI_0997.MP4"),
    ]
    assert args.num_frames == 100
    assert args.out == Path("data/frames/")


def test_annotate_parses_frames_dir_and_output_json() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "annotate",
            "--frames-dir",
            "data/frames/",
            "--out",
            "data/annotations/train_annotations.json",
        ]
    )

    assert args.command == "annotate"
    assert args.frames_dir == Path("data/frames/")
    assert args.out == Path("data/annotations/train_annotations.json")


def test_train_uses_default_dinov3_backbone_and_train_hyperparams() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "train",
            "--frames-dir",
            "data/frames/",
            "--annotations",
            "data/annotations/train_annotations.json",
            "--out",
            "artifacts/heads.pt",
        ]
    )

    assert args.command == "train"
    assert args.frames_dir == Path("data/frames/")
    assert args.annotations == Path("data/annotations/train_annotations.json")
    assert args.out == Path("artifacts/heads.pt")
    assert args.backbone == BackboneConfig().model_id
    assert args.epochs == TrainConfig().epochs
    assert args.batch_size == TrainConfig().batch_size
    assert args.lr == pytest.approx(TrainConfig().learning_rate)


def test_predict_parses_directory_and_exclude_filenames_with_spaces() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "predict",
            "--input",
            "Seal-Vid/",
            "--exclude",
            "00272 gerade.mp4",
            "DJI_0059.MP4",
            "DJI_0997.MP4",
            "--checkpoint",
            "artifacts/heads.pt",
            "--out",
            "data/outputs/",
        ]
    )

    assert args.command == "predict"
    assert args.input == Path("Seal-Vid/")
    assert args.exclude == ["00272 gerade.mp4", "DJI_0059.MP4", "DJI_0997.MP4"]
    assert args.checkpoint == Path("artifacts/heads.pt")
    assert args.out == Path("data/outputs/")
    assert args.backbone is None


def test_unimplemented_subcommand_reports_clear_error(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(
        [
            "annotate",
            "--frames-dir",
            "data/frames/",
            "--out",
            "data/annotations/train_annotations.json",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "not implemented" in captured.err.lower()
