"""Validation tests for the thin Google Colab GPU runner notebook and README quickstart."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "run_colab.ipynb"
README_PATH = REPO_ROOT / "README.md"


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
    joined = "\n".join(code_sources)

    # Required Colab workflow steps
    assert "nvidia-smi" in joined
    assert "drive.mount" in joined
    assert 'userdata.get("HF_TOKEN")' in joined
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

    # Thin runner: zero duplicated model/render class definitions or hardcoded HF tokens
    assert "class MaskHead" not in joined
    assert "class KeypointHead" not in joined
    assert "def render_frame" not in joined
    assert re.search(r"hf_[A-Za-z0-9]{10,}", joined) is None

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
        "Expected one default single-video predict cell and one opt-in full-batch predict cell"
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

    # Full 24-video batch is explicitly disabled by default so 'Run all' only runs 1 video
    assert "RUN_ALL_HELD_OUT = False" in batch_src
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
    ):
        assert expected in text
