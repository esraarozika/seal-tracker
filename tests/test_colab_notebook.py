"""Validation tests for the thin Google Colab GPU runner notebook and README quickstart."""

from __future__ import annotations

import ast
import base64
import json
import os
import re
import site
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "run_colab.ipynb"
README_PATH = REPO_ROOT / "README.md"


def _load_clone_install_cell_source() -> str:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_sources = [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    return next(src for src in code_sources if '"-e", "."' in src)


def _strip_ipython_magics(src: str) -> str:
    return "\n".join(
        "" if line.lstrip().startswith(("%", "!")) else line for line in src.splitlines()
    )


def _patch_colab_userdata(
    monkeypatch: pytest.MonkeyPatch,
    secrets: dict[str, str | None],
) -> None:
    fake_userdata = types.SimpleNamespace(get=lambda key: secrets.get(key))
    fake_colab = types.ModuleType("google.colab")
    fake_colab.userdata = fake_userdata  # type: ignore[attr-defined]
    if "google" in sys.modules:
        monkeypatch.setattr(sys.modules["google"], "colab", fake_colab, raising=False)
    else:
        fake_google = types.ModuleType("google")
        fake_google.colab = fake_colab  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)


def test_colab_notebook_is_valid_json_thin_runner_without_hardcoded_tokens() -> None:
    assert NOTEBOOK_PATH.is_file()
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) >= 6

    code_sources = [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    markdown_sources = [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "markdown"
    ]
    joined = "\n".join(code_sources)
    all_text = "\n".join(markdown_sources + code_sources)

    # Required Colab workflow steps
    assert "nvidia-smi" in joined
    assert "drive.mount" in joined
    assert 'userdata.get("GH_TOKEN")' in joined
    assert 'userdata.get("HF_TOKEN")' in joined
    assert "GH_TOKEN" in "\n".join(markdown_sources)
    assert "transformers>=4.56.0" in joined
    assert '"pytest", "tests/", "-v"' in joined or "pytest tests/ -v" in joined
    assert "seal_tracker.cli" in joined
    assert '"train"' in joined
    assert '"predict"' in joined
    assert "00272 gerade.mp4" in joined
    assert "DJI_0059.MP4" in joined
    assert "DJI_0997.MP4" in joined

    # Fail-fast execution under Colab "Run all" (no unchecked `!pytest` or `!python -m` magics)
    assert "subprocess.run(" in joined
    assert "check=True" in joined
    assert "!pytest " not in joined
    assert "!python -m seal_tracker.cli" not in joined

    # Thin runner: zero duplicated model/render class definitions or hardcoded tokens
    assert "class MaskHead" not in joined
    assert "class KeypointHead" not in joined
    assert "def render_frame" not in joined
    assert re.search(r"hf_[A-Za-z0-9]{10,}", all_text) is None
    assert (
        re.search(r"(?:gh[pous]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,})", all_text) is None
    )

    # Preview cell guards against missing or empty output directory before calling plt.subplots
    assert "OUTPUTS_DIR.is_dir()" in joined
    assert "if not preview_list:" in joined
    # Smoke test validates cv2.imread succeeded before passing frame to backbone
    assert "sample_frame is not None" in joined
    # Avoid colliding opencv-python-headless with Colab's preinstalled opencv-python
    assert "opencv-python-headless" not in joined
    assert "opencv-python" in joined


def test_colab_install_cell_refreshes_live_kernel_import_paths_and_cells_parse_cleanly() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_sources = [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]

    # Every code cell (ignoring IPython line magics like %cd and !nvidia-smi) must be valid Python
    for idx, src in enumerate(code_sources):
        cleaned = "\n".join(
            "" if line.lstrip().startswith(("%", "!")) else line for line in src.splitlines()
        )
        ast.parse(cleaned, filename=f"run_colab.ipynb#cell-{idx}")

    install_cell = next(src for src in code_sources if '"-e", "."' in src)
    install_pos = install_cell.index('"-e", "."')
    assert "site.addsitedir" in install_cell[install_pos:]
    assert "importlib.invalidate_caches()" in install_cell[install_pos:]


def test_colab_notebook_predicts_single_video_first_and_gates_full_batch() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_sources = [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]

    predict_cells = [
        (idx, src)
        for idx, src in enumerate(code_sources)
        if '"seal_tracker.cli"' in src and '"predict"' in src
    ]
    assert len(predict_cells) == 2, (
        "Expected one single-video predict cell and one full-batch predict cell"
    )

    single_idx, single_src = predict_cells[0]
    batch_idx, batch_src = predict_cells[1]
    preview_idx = next(idx for idx, src in enumerate(code_sources) if "plt.subplots" in src)

    # Single-video prediction runs before visual preview, and full batch comes after preview
    assert single_idx < preview_idx < batch_idx

    # Single-video cell picks a held-out clip (not one of the 3 training clips)
    match = re.search(r'SAMPLE_VIDEO_NAME\s*=\s*"([^"]+)"', single_src)
    assert match is not None
    sample_video = match.group(1)
    assert sample_video.lower().endswith(".mp4")
    assert sample_video.casefold() not in {
        "00272 gerade.mp4",
        "dji_0059.mp4",
        "dji_0997.mp4",
    }
    assert "SAMPLE_VIDEO_PATH" in single_src
    assert "--exclude" not in single_src

    # Full 24-video batch is enabled by default while keeping the RUN_ALL_HELD_OUT toggle
    assert "RUN_ALL_HELD_OUT = True" in batch_src
    assert '"--exclude"' in batch_src
    for excluded in ("00272 gerade.mp4", "DJI_0059.MP4", "DJI_0997.MP4"):
        assert excluded in batch_src


def test_readme_documents_exact_local_and_colab_commands() -> None:
    assert README_PATH.is_file()
    text = README_PATH.read_text(encoding="utf-8")

    for expected in (
        "uv sync",
        "extract-frames",
        "annotate",
        "train",
        "predict",
        "00272 gerade.mp4",
        "DJI_0059.MP4",
        "DJI_0997.MP4",
        "uv run pytest tests/ -v",
        "uv run ruff check src/ tests/",
        "notebooks/run_colab.ipynb",
        "GH_TOKEN",
        "HF_TOKEN",
    ):
        assert expected in text


def test_colab_clone_cell_authenticates_private_repo_via_git_env_without_leaking_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = "test-private-repo-token-123456"
    expected_b64 = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")

    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GIT_CONFIG_VALUE_0", raising=False)
    _patch_colab_userdata(monkeypatch, {"GH_TOKEN": f"  {token}\n"})

    orig_exists = Path.exists
    monkeypatch.setattr(
        Path,
        "exists",
        lambda self: False if self == Path("/content/seal-tracker") else orig_exists(self),
    )
    monkeypatch.setattr(site, "addsitedir", lambda *_args, **_kwargs: None)

    recorded_calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        recorded_calls.append((list(cmd), dict(kwargs)))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    cell_globals: dict[str, Any] = {}
    exec(_strip_ipython_magics(_load_clone_install_cell_source()), cell_globals)

    assert len(recorded_calls) >= 4
    git_cmd, git_kwargs = recorded_calls[0]
    assert git_cmd == [
        "git",
        "clone",
        "https://github.com/esraarozika/seal-tracker.git",
        str(Path("/content/seal-tracker")),
    ]
    assert git_kwargs.get("check") is True

    git_env = git_kwargs.get("env")
    assert isinstance(git_env, dict)
    assert git_env["GIT_TERMINAL_PROMPT"] == "0"
    assert git_env["GIT_CONFIG_COUNT"] == "1"
    assert git_env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
    assert git_env["GIT_CONFIG_VALUE_0"] == f"Authorization: Basic {expected_b64}"

    # Token and base64 credential never appear in argv of any subprocess or leak to later commands
    for cmd, kwargs in recorded_calls:
        cmd_str = " ".join(cmd)
        assert token not in cmd_str
        assert expected_b64 not in cmd_str
    for _cmd, kwargs in recorded_calls[1:]:
        assert "env" not in kwargs or "GIT_CONFIG_VALUE_0" not in kwargs["env"]

    # Secrets are cleared from the live Colab notebook globals and not added to os.environ
    for secret_var in ("gh_token", "basic_auth", "git_env"):
        assert secret_var not in cell_globals
    assert "GH_TOKEN" not in os.environ
    assert "GIT_CONFIG_VALUE_0" not in os.environ


def test_colab_clone_cell_pulls_existing_repo_with_gh_token_and_cleans_up_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = "test-classic-token-9876543210"
    expected_b64 = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")

    monkeypatch.delenv("GH_TOKEN", raising=False)
    _patch_colab_userdata(monkeypatch, {"GH_TOKEN": token})

    orig_exists = Path.exists
    monkeypatch.setattr(
        Path,
        "exists",
        lambda self: True if self == Path("/content/seal-tracker") else orig_exists(self),
    )
    monkeypatch.setattr(site, "addsitedir", lambda *_args, **_kwargs: None)

    recorded_calls: list[tuple[list[str], dict[str, Any]]] = []

    def failing_git_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        recorded_calls.append((list(cmd), dict(kwargs)))
        raise subprocess.CalledProcessError(128, cmd)

    monkeypatch.setattr(subprocess, "run", failing_git_run)

    cell_globals: dict[str, Any] = {}
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        exec(_strip_ipython_magics(_load_clone_install_cell_source()), cell_globals)

    assert len(recorded_calls) == 1
    git_cmd, git_kwargs = recorded_calls[0]
    assert git_cmd == ["git", "-C", str(Path("/content/seal-tracker")), "pull", "--ff-only"]
    assert git_kwargs["env"]["GIT_CONFIG_VALUE_0"] == f"Authorization: Basic {expected_b64}"
    assert token not in " ".join(exc_info.value.cmd)
    assert expected_b64 not in " ".join(exc_info.value.cmd)

    # Secrets are still cleaned up even when git fails
    for secret_var in ("gh_token", "basic_auth", "git_env"):
        assert secret_var not in cell_globals


def test_colab_clone_cell_fails_fast_when_gh_token_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GH_TOKEN", raising=False)
    _patch_colab_userdata(monkeypatch, {"GH_TOKEN": "   "})

    called = False

    def fail_if_called(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        nonlocal called
        called = True
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fail_if_called)

    cell_globals: dict[str, Any] = {}
    with pytest.raises(RuntimeError, match="GH_TOKEN"):
        exec(_strip_ipython_magics(_load_clone_install_cell_source()), cell_globals)

    assert not called
