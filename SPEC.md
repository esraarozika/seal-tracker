# Spec: DINOv3 Seal Identification POC — V1

## Objective

Build a Python proof-of-concept pipeline centered on a **frozen Meta DINOv3 backbone** with **two connected lightweight trainable heads** that takes seal videos (drone and non-drone/iPhone-converted MP4 footage) and outputs the same videos overlaid with a **single-color semi-transparent seal mask** (with crisp solid contour outline, inspired by [Annolid Fig. 31](https://annolid.com/book/tutorials/DINOv3_keypoint_tracking.html)) plus per-seal body-part dots only (`red` dot for head, `green` dot for tail, `blue` dots for visible flippers — no connecting lines) and a small color legend box.

- **User:** You and your team evaluating whether a frozen DINOv3 backbone with lightweight task heads can power seal detection, masking, and body-part localization from minimal manual labeling.
- **Why now:** Supervised baselines (YOLO, DeepLabCut) are already well-tested; this POC specifically tests whether frozen DINOv3 dense visual features can support both seal mask overlay generation and body-part dot placement from ~100 hand-labeled frames across 3 videos.
- **Dataset (`Seal-Vid/`):** Currently **27 MP4 videos** (~385 MB total, ~8.1 min combined, individual clip durations from **1.0s to 104.6s**, median **10.5s**) with variable seal pixel size, lighting, and camera source:
  - **22 drone clips:** `DJI_*.MP4` (H.264, video-only).
  - **5 non-DJI clips:** `00272 gerade.mp4`, `00276 gerade.mp4`, `00286 bogen.mp4`, `00292 bogen.mp4`, `00481 gerade.mp4` (H.264 + AAC audio; includes iPhone-converted MP4 footage per review).
  - **Note on resolution & format:** macOS metadata (`mdls`) currently reports `1280×720` H.264 for all 27 files in `Seal-Vid/`, though non-720p, rotated, or different aspect-ratio MP4s (e.g., iPhone-converted clips) must be supported without hardcoding `1280×720`, `.MP4` casing, or silent video.
  - **Reference / training split:** **~100 frames extracted across 3 videos** (~33–34 frames per video) from `Seal-Vid/`, manually annotated per seal using our built-in click-to-label script (**polygon mask outline** + `head`, `tail`, and visible `flippers` dots, matching Annolid Fig. 30/31's workflow):
    - `Seal-Vid/00272 gerade.mp4` (10.9s, non-DJI / H.264 + AAC)
    - `Seal-Vid/DJI_0059.MP4` (10.6s, DJI drone / H.264)
    - `Seal-Vid/DJI_0997.MP4` (31.9s, DJI drone / H.264)
  - **Test split:** Remaining **24 held-out videos** in `Seal-Vid/` processed automatically, frame by frame (no cross-frame tracking IDs).

## Architecture

No SAM/SAM2 and no PCA (`scikit-learn`) are used in V1. The architecture consists of a **frozen DINOv3 foundation model** feeding **two specialized lightweight PyTorch heads**:

```mermaid
flowchart LR
    F["Input Video Frame (native W×H)"] --> B["Frozen Meta DINOv3 Backbone"]
    B -->|"Dense patch embeddings"| M["Head 1: Mask Head (trainable)"]
    B -->|"Dense patch embeddings"| K["Head 2: Keypoint Head (trainable)"]
    M -->|"Predicted seal mask map"| K
    M -->|"Seal mask logits -> binary mask"| P["Post-Process (threshold + connected components + peak extraction)"]
    K -->|"Part heatmaps (head, tail, flipper)"| P
    P --> R["Render (single-color mask + contour + RGB dots + legend)"]
    R --> O["Output MP4 (native W×H, FPS)"]
```

- **Frozen DINOv3 Backbone:** Extracts dense spatial patch features for each frame with all backbone weights frozen (`requires_grad=False`). Cached patch features can be reused across training epochs on Colab GPU so head training stays fast.
- **Head 1 — Mask Head:** Lightweight trainable decoder (e.g., shallow conv/MLP upsampled to image resolution) that takes frozen DINOv3 patch features and predicts seal segmentation masks used to render the semi-transparent colored overlay and crisp outline contour.
- **Head 2 — Keypoint Head (connected to Head 1):** Lightweight trainable decoder (e.g., shallow conv/MLP) that takes **both** frozen DINOv3 patch features **and** `MaskHead`'s predicted seal mask map (resized/aligned to patch or feature resolution) to predict per-part spatial heatmaps/locations for `head`, `tail`, and visible `flippers`. Both heads are trained jointly while the DINOv3 backbone stays strictly frozen. Post-processing then extracts keypoint peaks inside each predicted seal mask component (so any missed seal region in Head 1 should be checked separately from dot misplacement inside a good mask).

## Tech Stack

- **Language & Env:** Python 3.10+ managed with `uv` (project-local `.venv/`, compatible with Google Colab GPU runtimes)
- **ML Framework:** PyTorch (`torch`) for frozen backbone inference, the two lightweight heads (`MaskHead`, `KeypointHead`), and head training
- **Core Vision Backbone:** Meta DINOv3 loaded from Hugging Face `transformers` (user has approved Hugging Face access; token provided via `HF_TOKEN` env var / Colab Secrets, strictly frozen)
- **Explicitly Not Used in V1:** SAM / SAM2, `scikit-learn` / PCA, and prototype/cosine-similarity matching pipelines
- **Video & Rendering:** `opencv-python` (`cv2`), `numpy`, `Pillow`
- **Compute Environment:** Local Python for annotation and lightweight scripts/tests; Google Colab (GPU) via a thin runner notebook (`notebooks/run_colab.ipynb`) that imports the repo package
- **Quality & Testing:** `pytest`, `ruff`

## Commands

```bash
# Sync dependencies into the project-local .venv
uv sync

# Extract ~100 candidate reference frames across the 3 training videos (handles spaces & .mp4/.MP4)
uv run python -m seal_tracker.cli extract-frames \
  --videos "Seal-Vid/00272 gerade.mp4" "Seal-Vid/DJI_0059.MP4" "Seal-Vid/DJI_0997.MP4" \
  --num-frames 100 \
  --out data/frames/

# Launch interactive click-annotation tool for the ~100 reference frames
uv run python -m seal_tracker.cli annotate \
  --frames-dir data/frames/ \
  --out data/annotations/train_annotations.json

# Train the two connected lightweight heads on frozen DINOv3 features (backbone stays frozen)
uv run python -m seal_tracker.cli train \
  --frames-dir data/frames/ \
  --annotations data/annotations/train_annotations.json \
  --out artifacts/heads.pt

# Run inference on a single video or all 24 held-out videos in Seal-Vid/ (writes mask + dot overlay MP4s)
uv run python -m seal_tracker.cli predict \
  --input Seal-Vid/ \
  --exclude "00272 gerade.mp4" "DJI_0059.MP4" "DJI_0997.MP4" \
  --checkpoint artifacts/heads.pt \
  --out data/outputs/

# Run unit tests (CPU only, no DINOv3 weights required)
uv run pytest tests/ -v

# Lint and format check
uv run ruff check src/ tests/
```

## Project Structure

```text
seal-tracker/
├── SPEC.md                          # This specification (living source of truth)
├── pyproject.toml                   # Package metadata, dependencies, ruff/pytest config
├── uv.lock                          # Locked dependency graph managed by uv
├── .venv/                           # Gitignored: project-local virtual environment created by uv
├── .gitignore                       # Excludes .venv/, Seal-Vid/, data/, artifacts/, .env, __pycache__, etc.
├── Seal-Vid/                        # Gitignored: raw video dataset (27 MP4s currently: 22 DJI + 5 non-DJI)
├── docs/
│   └── intent/
│       └── dinov3-seal-poc.md       # Statement of intent (synced with SPEC.md)
├── src/
│   └── seal_tracker/
│       ├── __init__.py
│       ├── config.py                # Typed dataclasses for backbone, two heads, thresholds, mask/dot colors
│       ├── video.py                 # Multi-video frame extraction (any res/FPS/casing) & native-res MP4 writer
│       ├── annotate.py              # Interactive polygon-mask + keypoint click tool + JSON validator
│       ├── backbone.py              # Frozen Meta DINOv3 loader and dense patch feature extractor/cache
│       ├── heads.py                 # Lightweight PyTorch `MaskHead`, `KeypointHead`, and checkpoint I/O
│       ├── train.py                 # Training loop for the two heads on frozen DINOv3 features
│       ├── detector.py              # Inference runner + pure-CPU mask/keypoint post-processing & grouping
│       ├── render.py                # Single-color semi-transparent mask + outline + dots only + legend box
│       └── cli.py                   # CLI entrypoints (`extract-frames`, `annotate`, `train`, `predict`)
├── notebooks/
│   └── run_colab.ipynb              # Thin Google Colab GPU runner mounting Drive and calling `seal_tracker`
├── tests/
│   ├── test_annotate.py             # Annotation JSON schema & validation tests
│   ├── test_heads.py                # Two-head shape, frozen-backbone, and checkpoint round-trip tests
│   ├── test_detector.py             # Post-processing tests (connected components, peak extraction, grouping)
│   ├── test_render.py               # Semi-transparent mask blending, contour, dots, and legend tests
│   └── test_video.py                # Multi-video extraction (spaces, mixed res/casing) & round-trip tests
├── data/                            # Gitignored: extracted frames, annotations, output videos
└── artifacts/                       # Gitignored: trained two-head checkpoints (`heads.pt`) & cached features
```

## Code Style

- Use Python type hints and `@dataclass` for structured data (detections, configs, training options).
- Keep pure logic (post-processing, connected components, peak extraction, alpha-blended mask rendering) decoupled from DINOv3 weight downloads so unit tests run fast on CPU.
- Follow `ruff` defaults (line length 100, PEP 8 naming: `snake_case` functions/variables, `PascalCase` classes, `UPPER_SNAKE_CASE` constants).
- Never assume fixed `1280×720` frames, uppercase `.MP4` extensions, or filenames without spaces.

```python
from dataclasses import dataclass
import numpy as np

Point = tuple[int, int]  # (x, y) pixel coordinates

@dataclass(frozen=True)
class SealDetection:
    mask: np.ndarray            # Boolean (H, W) mask at native frame resolution
    head: Point | None
    tail: Point | None
    flippers: tuple[Point, ...]
    confidence: float

COLOR_MASK_BGR = (204, 184, 0)    # Single configurable mask color for all seals
MASK_ALPHA = 0.35                 # Semi-transparent overlay opacity
COLOR_HEAD_BGR = (0, 0, 255)      # Red
COLOR_TAIL_BGR = (0, 255, 0)      # Green
COLOR_FLIPPER_BGR = (255, 0, 0)   # Blue
```

## Testing Strategy

- **Framework:** `pytest` under `tests/`.
- **Unit tests (CPU, no GPU or DINOv3 weights required):**
  - Annotation schema parsing and validation (`test_annotate.py`).
  - `MaskHead` and connected `KeypointHead` output shapes (verifying `KeypointHead` consumes both frozen DINOv3 patch features and `MaskHead`'s predicted mask map), checkpoint save/load round-trip, and explicit check that frozen DINOv3 parameters have `requires_grad=False` and do not change during a training step (`test_heads.py`).
  - Mask thresholding, connected-component separation, keypoint heatmap peak extraction, and grouping keypoints per seal mask using synthetic tensors/arrays (`test_detector.py`).
  - Semi-transparent mask alpha compositing (background remains visible underneath), crisp contour border drawing, body-part dot drawing (including missing/occluded flippers), and legend box placement (`test_render.py`).
  - Multi-video frame extraction (filenames with spaces, mixed `.mp4`/`.MP4` casing, varied resolutions and durations), `--exclude` training-video filtering, and native-resolution MP4 round-trip (`test_video.py`).
- **POC visual validation (GPU / Colab):**
  - Run `predict` across the 24 held-out test videos in `Seal-Vid/` (excluding `00272 gerade.mp4`, `DJI_0059.MP4`, and `DJI_0997.MP4`, covering both DJI drone clips and non-DJI/iPhone-converted clips).
  - Human visually inspects the output videos to judge the ≥90% recall / ≥90% precision bar. No formal labeled test set or quantitative evaluation harness is required in V1.

## Boundaries

- **Always:**
  - Keep Meta's DINOv3 **frozen** as the foundational feature backbone.
  - Use the connected two-head architecture (`MaskHead` predicts the seal mask from frozen DINOv3; `KeypointHead` receives both frozen DINOv3 features and `MaskHead`'s predicted seal mask to place body-part dots).
  - Handle mixed resolutions, aspect ratios, frame rates, durations, camera sources, filenames with spaces, and case-insensitive `.mp4`/`.MP4` extensions across `Seal-Vid/`.
  - Preserve each input video's native resolution and FPS in its output MP4.
  - Keep `.gitignore` updated so `.venv/`, `Seal-Vid/`, `data/`, `artifacts/`, model weights, tokens, and output videos are never committed.
  - Run `uv run pytest` and `uv run ruff check` before committing code changes.
  - Treat each video frame independently (no cross-frame ID tracking logic).
  - Render the small color legend box on every output video frame.
- **Ask first:**
  - Adding SAM / SAM2, PCA (`scikit-learn`), or other external vision/segmentation frameworks.
  - Unfreezing or fine-tuning any layers of the DINOv3 backbone.
  - Switching DINOv3 variant (e.g., ViT-S / ViT-B / ViT-L / ViT-H) if VRAM or latency becomes a bottleneck.
  - Requesting more than ~100 manually labeled reference frames or changing the annotation JSON format.
  - Adding skeleton connecting lines, cross-frame tracking, or temporal smoothing.
- **Never:**
  - Replace DINOv3 with YOLO, DeepLabCut, or another non-DINOv3 primary detector.
  - Use SAM/SAM2 or PCA in V1 without explicit approval.
  - Commit secrets (e.g., Hugging Face tokens), raw videos (`Seal-Vid/`), or large binary checkpoints to git.
  - Build cross-frame tracking IDs, quantitative evaluation suites, or structured keypoint export pipelines in V1.

## Success Criteria

1. **Multi-video labeling workflow works:** User can extract ~100 frames across `Seal-Vid/00272 gerade.mp4`, `Seal-Vid/DJI_0059.MP4`, and `Seal-Vid/DJI_0997.MP4`, annotate per-seal polygon masks + head/tail/flipper dots, and produce a valid `train_annotations.json`.
2. **Connected two-head training over frozen DINOv3 works on Colab GPU:** Running `train` keeps DINOv3 strictly frozen, trains `MaskHead` and connected `KeypointHead` from the ~100 labeled frames, and saves `artifacts/heads.pt`.
3. **Automated inference on Colab GPU:** Running `predict` (via CLI or `notebooks/run_colab.ipynb`) processes all 24 held-out videos in `Seal-Vid/` (excluding the 3 training videos, covering both DJI drone clips and non-DJI/iPhone-converted MP4 clips) end-to-end without manual intervention per video.
4. **Visual overlay specification met:** Every output video preserves the original footage, resolution, aspect ratio, and frame rate with:
   - One consistent semi-transparent colored mask overlay + crisp solid contour outline per seal (Annolid Fig. 31 style, replacing stick figures)
   - Body-part dots only on top of the mask (**no connecting lines**): red dot on each seal's head, green dot on each seal's tail, blue dots on each seal's visible flippers
   - A small, readable color legend box explaining the mask overlay and Red = Head, Green = Tail, Blue = Flipper
5. **Scale, duration, and camera-source robustness:** Handles variable seal pixel sizes, clip durations (~1s–105s), resolutions, and mixed camera sources (drone + iPhone-converted MP4s).
6. **Visual accuracy bar met (human review):** Across the 24 held-out test videos:
   - **Recall:** ~9 out of 10 seals are identified (~90%)
   - **Precision:** ~9 out of 10 predictions are real seals (~90%, minimal false positives such as water shadows or glare)
7. **Clean, testable codebase:** All CPU unit tests (`pytest`) and lint checks (`ruff check`) pass.

## Out of Scope (Deferred)

- **SAM / SAM2 instance segmentation:** Excluded for now per review — V1 relies solely on frozen DINOv3 + `MaskHead` (revisit if touching/overlapping seals cannot be separated via connected components).
- **PCA / `scikit-learn` feature analysis & clustering:** Excluded for now per review.
- **Unfreezing / fine-tuning DINOv3 backbone weights:** Deferred — V1 keeps DINOv3 strictly frozen.
- **Skeleton / stick-figure connecting lines:** Removed — V1 renders dots only on top of the semi-transparent colored mask (no black stick-figure lines or white skeleton lines).
- **Cross-frame seal tracking IDs:** Deferred to V2 — V1 treats every frame independently.
- **Quantitative test-set evaluation script & metrics:** Deferred to V2 — V1 success is judged visually by the user.
- **Structured keypoint/pose data exports (CSV/JSON):** Deferred to V2 — V1 only outputs annotated videos.
- **Real-time / onboard drone inference:** Deferred to V2 — V1 runs offline batch processing on Colab GPUs.
- **Alternative backbones (YOLO-Pose, DeepLabCut):** Explicitly excluded — this POC specifically evaluates DINOv3.
- **Temporal smoothing across frames:** Deferred to V2 unless frame-to-frame jitter makes visual inspection unreadable (would require explicit approval).

## Open Questions

None — all V1 design questions are resolved:
- **DINOv3 weights:** Loaded via Hugging Face `transformers` (access approved; authenticate via `HF_TOKEN` / Colab Secrets), strictly frozen.
- **Architecture:** Connected two-head design over frozen DINOv3 — `MaskHead` predicts the seal mask, and `KeypointHead` receives both frozen DINOv3 patch features and `MaskHead`'s predicted seal mask map; no SAM/SAM2 and no PCA (`scikit-learn`).
- **Visual overlay:** Single consistent semi-transparent colored seal mask + crisp solid contour outline (Annolid Fig. 31 style), with red/green/blue body-part dots only on top (no connecting lines) plus a small color legend box.
- **Annotation tool & split:** Built-in `annotate` script collects polygon masks + keypoint dots across ~100 frames extracted from `Seal-Vid/00272 gerade.mp4`, `Seal-Vid/DJI_0059.MP4`, and `Seal-Vid/DJI_0997.MP4`; the remaining 24 videos in `Seal-Vid/` serve as the held-out test split.
- **Video formats & resolution:** Support mixed drone and non-DJI/iPhone-converted MP4s (currently 27 videos in `Seal-Vid/`, all reporting `1280×720` via `mdls`, without hardcoding resolution, aspect ratio, FPS, audio presence, spaces in filenames, or `.mp4`/`.MP4` casing).
