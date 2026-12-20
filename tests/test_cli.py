"""Unit tests for the seal_tracker.cli entrypoint and subcommand wiring."""

import subprocess
import sys
import typing
from pathlib import Path

import pytest

from seal_tracker.cli import (
    build_parser,
    main,
    register_annotate_subcommand,
    register_extract_frames_subcommand,
    register_predict_subcommand,
    register_train_subcommand,
)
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


def test_extract_frames_accumulates_repeated_videos_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "extract-frames",
            "--videos",
            "Seal-Vid/00272 gerade.mp4",
            "--videos",
            "Seal-Vid/DJI_0059.MP4",
            "Seal-Vid/DJI_0997.MP4",
            "--out",
            "data/frames/",
        ]
    )

    assert args.videos == [
        Path("Seal-Vid/00272 gerade.mp4"),
        Path("Seal-Vid/DJI_0059.MP4"),
        Path("Seal-Vid/DJI_0997.MP4"),
    ]
    assert args.num_frames == 100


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
    assert args.cache_dir == Path(TrainConfig().cache_dir)


def test_train_parses_explicit_hyperparameter_and_backbone_overrides() -> None:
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
            "--backbone",
            "facebook/dinov3-vitl16-pretrain-lvd1689m",
            "--epochs",
            "25",
            "--batch-size",
            "4",
            "--lr",
            "5e-4",
            "--cache-dir",
            "tmp/feature_cache",
        ]
    )

    assert args.backbone == "facebook/dinov3-vitl16-pretrain-lvd1689m"
    assert args.epochs == 25
    assert args.batch_size == 4
    assert isinstance(args.lr, float)
    assert args.lr == pytest.approx(5e-4)
    assert args.cache_dir == Path("tmp/feature_cache")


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


def test_predict_accumulates_repeated_exclude_flags_and_avoids_mutable_default() -> None:
    parser = build_parser()

    omitted = parser.parse_args(
        [
            "predict",
            "--input",
            "Seal-Vid/",
            "--checkpoint",
            "artifacts/heads.pt",
            "--out",
            "data/outputs/",
        ]
    )
    assert omitted.exclude is None

    repeated = parser.parse_args(
        [
            "predict",
            "--input",
            "Seal-Vid/",
            "--exclude",
            "00272 gerade.mp4",
            "--exclude",
            "DJI_0059.MP4",
            "DJI_0997.MP4",
            "--checkpoint",
            "artifacts/heads.pt",
            "--out",
            "data/outputs/",
        ]
    )
    assert repeated.exclude == ["00272 gerade.mp4", "DJI_0059.MP4", "DJI_0997.MP4"]


def test_predict_parses_explicit_backbone_override() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "predict",
            "--input",
            "Seal-Vid/00272 gerade.mp4",
            "--checkpoint",
            "artifacts/heads.pt",
            "--out",
            "data/outputs/00272 gerade.mp4",
            "--backbone",
            "facebook/dinov3-vit7b16-pretrain-lvd1689m",
        ]
    )

    assert args.input == Path("Seal-Vid/00272 gerade.mp4")
    assert args.out == Path("data/outputs/00272 gerade.mp4")
    assert args.backbone == "facebook/dinov3-vit7b16-pretrain-lvd1689m"


@pytest.mark.parametrize(
    "registrar",
    [
        register_extract_frames_subcommand,
        register_annotate_subcommand,
        register_train_subcommand,
        register_predict_subcommand,
    ],
)
def test_subcommand_registrars_support_runtime_type_hint_resolution(registrar: object) -> None:
    hints = typing.get_type_hints(registrar)  # type: ignore[arg-type]
    assert "subparsers" in hints


@pytest.mark.parametrize(
    ("command", "argv"),
    [
        (
            "extract-frames",
            ["extract-frames", "--videos", "a.mp4", "--out", "data/frames/"],
        ),
        (
            "annotate",
            ["annotate", "--frames-dir", "data/frames/", "--out", "data/annotations.json"],
        ),
        (
            "train",
            [
                "train",
                "--frames-dir",
                "data/frames/",
                "--annotations",
                "data/annotations.json",
                "--out",
                "artifacts/heads.pt",
            ],
        ),
        (
            "predict",
            [
                "predict",
                "--input",
                "Seal-Vid/",
                "--checkpoint",
                "artifacts/heads.pt",
                "--out",
                "data/outputs/",
            ],
        ),
    ],
)
def test_unimplemented_subcommand_reports_clear_error(
    command: str,
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(argv)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert command in captured.err
    assert "not implemented" in captured.err.lower()
