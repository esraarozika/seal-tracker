# Task List: DINOv3 Seal Identification POC (V1)

See [`tasks/plan.md`](./plan.md) for architecture decisions, dependency graph, parallelization opportunities, risks, and Definition of Done.

---

## Phase 1: Foundation & Video I/O

## Task 1: Scaffold package configuration and CLI entrypoints

**Description:** Set up the `uv`-managed Python 3.10+ project (`pyproject.toml`, `uv.lock`), update `.gitignore` per `SPEC.md` boundaries so `.venv/`, `data/`, `artifacts/`, checkpoints, and secrets are never committed, define all typed configuration dataclasses and visual overlay constants in `config.py`, and wire the `python -m seal_tracker.cli` subcommand entrypoint (`extract-frames`, `annotate`, `train`, `predict`).

**Acceptance criteria:**
- [x] `pyproject.toml` defines `seal-tracker` (`src/` layout), runtime dependencies (`torch`, `transformers>=4.56.0`, `accelerate`, `opencv-python`, `numpy`, `pillow`) with platform markers keeping Linux/Colab on the latest CUDA stack (`torch>=2.6`, latest `transformers` v5.x) and Intel macOS (`darwin`/`x86_64`) cleanly installable for local CPU tests/annotation (`torch==2.2.2`, `numpy<2`, `transformers>=4.56.0,<5.0.0`), dev dependencies (`pytest`, `ruff`), and `ruff` config (`line-length = 100`), with **no** `scikit-learn` or SAM/SAM2 dependencies.
- [x] `.gitignore` excludes `.venv/`, `Seal-Vid/`, `data/`, `artifacts/`, `.env`, `__pycache__/`, `*.pt`, `.pytest_cache/`, and `.ruff_cache/`.
- [x] `src/seal_tracker/config.py` defines `Point`, `SealDetection`, `COLOR_MASK_BGR = (204, 184, 0)`, `MASK_ALPHA = 0.35`, `COLOR_HEAD_BGR = (0, 0, 255)`, `COLOR_TAIL_BGR = (0, 255, 0)`, `COLOR_FLIPPER_BGR = (255, 0, 0)`, and typed `@dataclass` configs for backbone (defaulting to `facebook/dinov3-vith16plus-pretrain-lvd1689m`, `dtype="bfloat16"`, `attn_implementation="sdpa"`), heads, training, inference, and rendering.
- [x] `uv run python -m seal_tracker.cli --help` displays the four subcommands (`extract-frames`, `annotate`, `train`, `predict`).

**Verification:**
- [x] Tests pass: `uv run python -m seal_tracker.cli --help` exits 0
- [x] Build succeeds: `uv sync` and `uv run ruff check src/` exit 0
- [x] Manual check: Verify `git status --ignored` confirms `Seal-Vid/` and `.venv/` are ignored and no `scikit-learn`/SAM packages exist in `uv.lock`

**Dependencies:** None

**Files likely touched:**
- `pyproject.toml`
- `.gitignore`
- `src/seal_tracker/__init__.py`
- `src/seal_tracker/config.py`
- `src/seal_tracker/cli.py`

**Estimated scope:** Medium (5 files)

---

## Task 2: Implement native-resolution video I/O module

**Description:** Implement multi-video discovery, metadata inspection, stratified frame extraction, and native-resolution MP4 writing in `video.py`, and wire the `extract-frames` CLI command. Handle mixed resolutions, aspect ratios, frame rates, audio streams, filenames with spaces (e.g., `00272 gerade.mp4`), case-insensitive `.mp4`/`.MP4` extensions, and `--exclude` filtering without hardcoding `1280×720`.

**Acceptance criteria:**
- [x] `discover_videos(input_path, exclude=...)` resolves a single MP4 or directory of MP4s (case-insensitive `.mp4`/`.MP4`), handles spaces in names, and filters excluded filenames reliably (returning 24 videos when run on `Seal-Vid/` excluding the 3 training clips).
- [x] `extract_frames(videos, num_frames, out_dir)` distributes `--num-frames` evenly across the provided videos (e.g., 100 frames across 3 videos → ~33–34 per video), saves PNG frames at native resolution, and writes a JSON manifest mapping each extracted PNG to its source video name, frame index, and native `(W, H)`.
- [x] `open_video_writer(out_path, width, height, fps)` writes playable MP4s at the exact decoded frame dimensions and source FPS (with codec fallback) and unit tests verify round-trip frame count, resolution, and FPS on synthetic videos of varied resolutions (e.g., `640×360` and `360×640` portrait).

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_video.py -v`
- [x] Build succeeds: `uv run ruff check src/ tests/`
- [x] Manual check: Run `uv run python -m seal_tracker.cli extract-frames --videos "Seal-Vid/00272 gerade.mp4" "Seal-Vid/DJI_0059.MP4" "Seal-Vid/DJI_0997.MP4" --num-frames 100 --out data/frames/` and verify 100 readable PNGs are generated across all 3 videos

**Dependencies:** Task 1

**Files likely touched:**
- `src/seal_tracker/video.py`
- `src/seal_tracker/cli.py`
- `tests/test_video.py`

**Estimated scope:** Medium (3 files)

---

## Checkpoint 1: After Tasks 1-2
- [x] `uv sync` succeeds cleanly and `.venv/` is gitignored
- [x] `uv run pytest tests/test_video.py -v` and `uv run ruff check src/ tests/` pass
- [x] `extract-frames` produces 100 valid frames across `00272 gerade.mp4`, `DJI_0059.MP4`, and `DJI_0997.MP4`
- [x] Review with human before proceeding (confirm `torch` local/Colab dependency setup)

---

## Phase 2: Annotation Workflow & Overlay Renderer

## Task 3: Define annotation JSON schema with validation

**Description:** Define the structured annotation data model, JSON serialization/deserialization, strict validation, and polygon-to-mask rasterizer in `annotate.py`. Support multiple seals per frame, polygon mask outlines, optional `head`/`tail`, variable-count `flippers`, and 0-seal background frames (`seals: []`) for hard-negative training examples.

**Acceptance criteria:**
- [x] Typed dataclasses (`SealAnnotation`, `FrameAnnotation`, `AnnotationDataset`) serialize to and deserialize from `train_annotations.json` with schema version, frame filename, native `width`/`height`, and per-seal `polygon`, `head`, `tail`, and `flippers`.
- [x] Validator rejects malformed records (polygons with `<3` vertices, out-of-bounds coordinates, negative dimensions, duplicate frame entries) with clear error messages while accepting valid 0-seal frames (`seals: []`) and occluded/missing keypoints (`head: None`, `tail: None`, `flippers: []`).
- [x] Atomic save (`save_annotations`) and polygon rasterization helper (`rasterize_seals_mask`) produce accurate boolean `(H, W)` masks tested across multiple seals, empty frames, and edge-touching polygons.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_annotate.py -v`
- [x] Build succeeds: `uv run ruff check src/ tests/`
- [x] Manual check: Inspect a sample serialized `train_annotations.json` produced by tests to verify human-readability

**Dependencies:** Task 1

**Files likely touched:**
- `src/seal_tracker/annotate.py`
- `tests/test_annotate.py`

**Estimated scope:** Small (2 files)

---

## Task 4: Build interactive polygon-keypoint annotation UI

**Description:** Build the interactive click-to-label OpenCV workflow in `annotate.py` and wire `seal_tracker.cli annotate`. Match the Annolid Fig. 30/31 workflow: draw a seal polygon outline, then click `head` (red), `tail` (green), and visible `flippers` (blue), with undo, skip-occluded-part, multi-seal, 0-seal frame marking, frame navigation, and automatic save/resume so labeling ~100 frames is fast and resilient.

**Acceptance criteria:**
- [x] Pure annotation session state machine (separate from `cv2.imshow` window calls) handles state transitions (`polygon` → `head` → `tail` → `flippers` → `commit seal`), undo last click/seal, skip occluded part, mark frame empty, and next/previous frame navigation, covered by headless CPU tests.
- [x] Opening an existing `train_annotations.json` resumes cleanly at the first unannotated frame without clobbering completed frames, and auto-saves atomically on every frame transition or quit.
- [x] Running `seal_tracker.cli annotate --frames-dir data/frames/ --out data/annotations/train_annotations.json` displays live semi-transparent polygon preview, colored part dots, frame progress counter, and keybinding hints on screen.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_annotate.py -v`
- [x] Build succeeds: `uv run ruff check src/ tests/`
- [x] Manual check: Launch `annotate` on 2–3 extracted frames in `data/frames/`, label at least one multi-seal frame and one 0-seal frame, quit, relaunch to verify resume, and validate the saved JSON

**Dependencies:** Task 2, Task 3

**Files likely touched:**
- `src/seal_tracker/annotate.py`
- `src/seal_tracker/cli.py`
- `tests/test_annotate.py`

**Estimated scope:** Medium (3 files)

---

## Task 5: Implement semi-transparent mask overlay renderer

**Description:** Implement `render.py` to draw Annolid Fig. 31-inspired seal overlays on top of original video frames: one consistent semi-transparent mask color (`COLOR_MASK_BGR`, `MASK_ALPHA = 0.35`) with a crisp solid contour border around every seal, body-part dots only on top (`red` head, `green` tail, `blue` visible flippers — strictly no connecting lines), and a small readable color legend box on every frame.

**Acceptance criteria:**
- [x] `render_frame(frame_bgr, detections, config)` returns a copy of the frame at the exact input `(H, W)` with alpha-blended single-color mask fill (underlying background pixels remain visibly blended rather than opaque) and crisp full-opacity contour outlines per seal.
- [x] Draws solid colored dots (with subtle contrast ring for visibility) for `head` (Red), `tail` (Green), and each visible `flipper` (Blue), handles `None` head/tail or empty flippers cleanly, and draws **zero** connecting/skeleton lines.
- [x] Renders a compact, legible color legend box (`Seal`, `Head`, `Tail`, `Flipper`) on every frame—including frames with 0 detections—scaling gracefully across non-720p and portrait aspect ratios without clipping out of bounds.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_render.py -v`
- [x] Build succeeds: `uv run ruff check src/ tests/`
- [x] Manual check: Render a sample frame from `data/frames/` with synthetic or hand-labeled `SealDetection`s and visually inspect the PNG for mask translucency, crisp outline, dots only, and legend clarity

**Dependencies:** Task 1

**Files likely touched:**
- `src/seal_tracker/render.py`
- `tests/test_render.py`

**Estimated scope:** Small (2 files)

---

## Checkpoint 2: After Tasks 3-5
- [x] `uv run pytest tests/ -v` and `uv run ruff check src/ tests/` pass
- [x] End-to-end labeling + preview check works on real extracted frames from `Seal-Vid/`
- [x] Review with human: human can begin labeling the ~100 frames into `data/annotations/train_annotations.json` while Phases 3–4 are built

---

## Phase 3: Frozen DINOv3 Backbone & Connected Two-Head Architecture

## Task 6: Implement connected two-head PyTorch architecture

**Description:** Implement `MaskHead`, connected `KeypointHead`, their combined `SealHeads` wrapper, and checkpoint save/load utilities in `heads.py`. `MaskHead` predicts seal mask logits from frozen DINOv3 dense patch features, and `KeypointHead` takes **both** the frozen DINOv3 patch features and `MaskHead`'s predicted seal mask probability map (aligned to feature spatial resolution) to predict 3-channel part heatmaps (`head`, `tail`, `flipper`).

**Acceptance criteria:**
- [x] `MaskHead` applies a compact `1×1` projection bottleneck (keeping parameter count lightweight for any backbone width—1280 on ViT-H+ up to 4096 on ViT-7B—and casting incoming `bf16`/`fp16` features to `float32`) and maps `(B, C, H_p, W_p)` to mask logits `(B, 1, H_m, W_m)` for arbitrary non-square spatial grids (e.g., 16:9 drone and 9:16 portrait).
- [x] `KeypointHead` explicitly consumes both `(B, C, H_p, W_p)` patch features (via its compact projection) and `MaskHead`'s sigmoid mask map (aligned to `(H_p, W_p)`), outputting 3-channel logits `(B, 3, H_k, W_k)`; unit tests assert that perturbing the input mask map changes `KeypointHead`'s output.
- [x] `save_checkpoint` / `load_checkpoint` round-trips head weights and `HeadConfig` metadata (`artifacts/heads.pt`, never storing DINOv3 weights) with exact tensor equality, and a unit test with a dummy frozen backbone verifies `requires_grad=False` and zero parameter drift across a training step.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_heads.py -v`
- [x] Build succeeds: `uv run ruff check src/ tests/`
- [x] Manual check: Inspect parameter counts of `MaskHead` and `KeypointHead` to confirm both stay lightweight (suitable for ~100 training frames)

**Dependencies:** Task 1

**Files likely touched:**
- `src/seal_tracker/heads.py`
- `tests/test_heads.py`

**Estimated scope:** Small (2 files)

---

## Task 7: Implement frozen DINOv3 backbone feature extractor

**Description:** Implement `FrozenDinoV3Backbone` and a deterministic disk patch-feature cache in `backbone.py` using Hugging Face `transformers` (`AutoModel`, `AutoImageProcessor`). Enforce strictly frozen weights, aspect-ratio-preserving resizing snapped to `patch_size`, dynamic stripping of CLS + register tokens (`num_register_tokens`), and clear `HF_TOKEN` error handling.

**Acceptance criteria:**
- [x] Backbone lazy-imports `transformers`, loads `facebook/dinov3-vith16plus-pretrain-lvd1689m` (or configured `--backbone`, e.g., `vitl16` / `vit7b16`) using `HF_TOKEN` with `attn_implementation="sdpa"` and `bfloat16` on supported CUDA GPUs (`float16` fallback, `float32` on CPU), immediately sets `requires_grad=False` on every parameter, and keeps the module permanently in `eval()` mode (overriding `.train()`).
- [x] Preprocessing resizes frames while preserving native aspect ratio (snapped to multiples of `patch_size`), and `extract_patch_features(frames)` strips `1 + num_register_tokens` prefix tokens to return `(B, C, H_p, W_p)` spatial feature maps across varied input sizes.
- [x] Disk feature cache (`FeatureCache`) stores and reloads extracted patch tensors in half precision (`bfloat16`/`float16`) keyed by model ID, frame content hash, and transform tag (e.g., `orig`, `hflip`, `vflip`), verified on CPU via mocked `transformers` objects with zero network access.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_backbone.py -v`
- [x] Build succeeds: `uv run ruff check src/ tests/`
- [ ] Manual check: Run a single-frame smoke test on Colab (or local with `HF_TOKEN`) against the approved Meta DINOv3 model ID to confirm auth, token count, and feature shape

**Dependencies:** Task 1

**Files likely touched:**
- `src/seal_tracker/backbone.py`
- `tests/test_backbone.py`

**Estimated scope:** Small (2 files)

---

## Checkpoint 3: After Tasks 6-7 (Fail-Fast Gate)
- [x] `uv run pytest tests/ -v` and `uv run ruff check src/ tests/` pass on CPU with zero downloads
- [ ] Fail-fast smoke test confirms Meta DINOv3 loads via `HF_TOKEN`, strips register tokens cleanly, stays strictly frozen, and feeds `MaskHead → KeypointHead` on a real frame from `Seal-Vid/`
- [ ] Review with human before proceeding (confirm default DINOv3 variant and feature resolution)

---

## Phase 4: Training, Post-Processing & End-to-End Video Inference

## Task 8: Implement frozen-backbone two-head training loop

**Description:** Implement `train.py` and wire `seal_tracker.cli train` to train `MaskHead` and connected `KeypointHead` jointly from `train_annotations.json` over cached frozen DINOv3 patch features. Build polygon mask targets and 2D Gaussian keypoint heatmaps (handling 0-seal background frames, occluded parts, and multiple flippers), apply lightweight geometric augmentations (horizontal/vertical flips), assert backbone immutability, log validation progress, and save `artifacts/heads.pt`.

**Acceptance criteria:**
- [x] Target builder converts `FrameAnnotation` polygons to binary mask targets and `head`/`tail`/`flippers` coordinates to multi-peak 2D Gaussian heatmaps (yielding all-zero targets for 0-seal frames and masking/skipping absent parts cleanly).
- [x] Joint loss combines `BCEWithLogitsLoss + soft DiceLoss` for `MaskHead` with weighted keypoint heatmap loss for `KeypointHead` (fed `MaskHead`'s predicted mask map), runs over cached frozen DINOv3 features (with optional flip augmentation views), and asserts all backbone parameters remain frozen before and after training.
- [x] `seal_tracker.cli train --frames-dir ... --annotations ... --out artifacts/heads.pt` logs per-epoch train/val mask & keypoint metrics and writes a loadable checkpoint; CPU unit test with a dummy frozen backbone confirms loss decreases over a few epochs without altering backbone weights.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_train.py -v`
- [x] Build succeeds: `uv run ruff check src/ tests/`
- [x] Manual check: Run `train` on a tiny synthetic 6-frame dataset on CPU and confirm `artifacts/heads.pt` saves and loads cleanly

**Dependencies:** Task 3, Task 6, Task 7

**Files likely touched:**
- `src/seal_tracker/train.py`
- `src/seal_tracker/cli.py`
- `tests/test_train.py`

**Estimated scope:** Medium (3 files)

---

## Task 9: Implement CPU mask-keypoint post-processing

**Description:** Implement the pure-CPU post-processing pipeline in `detector.py` that converts `MaskHead` mask probabilities and `KeypointHead` 3-channel heatmaps into native-resolution `list[SealDetection]`. Apply mask thresholding, minimum-area noise filtering, connected-component separation, and mask-constrained local-peak extraction for `head`, `tail`, and visible `flippers`.

**Acceptance criteria:**
- [x] `postprocess_predictions(mask_probs, keypoint_heatmaps, target_size, config)` resizes maps to native `(H, W)`, thresholds the seal mask, drops components below `min_mask_area` (suppressing water glare/specks), and separates distinct seals via connected components.
- [x] Within each seal component mask, extracts at most one `head` peak and one `tail` peak (returning `None` if peak probability < threshold) and zero or more `flippers` via 2D local-maxima NMS (enforcing minimum peak distance and max flipper cap), ignoring any heatmap activation outside the seal mask.
- [x] `tests/test_detector.py` covers multi-seal separation, empty/below-threshold masks, noise-speck rejection, missing/occluded head/tail/flippers, and non-720p target resolutions on synthetic NumPy/PyTorch arrays without DINOv3 weights.

**Verification:**
- [x] Tests pass: `uv run pytest tests/test_detector.py -v`
- [x] Build succeeds: `uv run ruff check src/ tests/`
- [x] Manual check: Inspect post-processed outputs on synthetic 2-seal + glare-speck test arrays to verify exact dot counts and mask bounds

**Dependencies:** Task 1, Task 6

**Files likely touched:**
- `src/seal_tracker/detector.py`
- `tests/test_detector.py`

**Estimated scope:** Small (2 files)

---

## Task 10: Wire end-to-end video prediction CLI

**Description:** Implement `SealVideoPredictor` in `detector.py` and wire `seal_tracker.cli predict` to stream single MP4 files or directories (with `--exclude` filtering) frame by frame through `FrozenDinoV3Backbone → SealHeads → postprocess_predictions → render_frame → VideoWriter`, keeping memory bounded for long clips (~105s) and preserving native resolution and FPS with zero cross-frame tracking.

**Acceptance criteria:**
- [ ] `predict` accepts either a single MP4 or a directory (e.g., `Seal-Vid/`), applies `--exclude` matching safely with spaces and mixed `.mp4`/`.MP4` casing, and processes every frame independently (optional mini-batching on GPU for speed, no cross-frame state).
- [ ] Each output MP4 preserves the input clip's exact native `(W, H)`, FPS, and frame count, with Annolid-style semi-transparent single-color mask + outline + RGB dots only + legend box rendered on every frame.
- [ ] Integration tests using a mocked frozen backbone + temporary checkpoint verify end-to-end single-video and directory-with-`--exclude` CLI runs across mixed resolutions (landscape + portrait) and filenames with spaces.

**Verification:**
- [ ] Tests pass: `uv run pytest tests/test_detector.py tests/test_video.py -v`
- [ ] Build succeeds: `uv run ruff check src/ tests/`
- [ ] Manual check: Run full synthetic pipeline (`extract-frames → train → predict`) locally and play back the generated MP4 to verify visual overlay and native dimensions

**Dependencies:** Task 2, Task 5, Task 6, Task 7, Task 9

**Files likely touched:**
- `src/seal_tracker/detector.py`
- `src/seal_tracker/cli.py`
- `tests/test_detector.py`
- `tests/test_video.py`

**Estimated scope:** Medium (4 files)

---

## Checkpoint 4: After Tasks 8-10
- [ ] All unit tests pass: `uv run pytest tests/ -v`
- [ ] Linter passes with zero issues: `uv run ruff check src/ tests/`
- [ ] Synthetic end-to-end CLI flow (`extract-frames → annotate → train → predict`) runs cleanly from start to finish
- [ ] Review with human before moving to Colab GPU execution

---

## Phase 5: Colab GPU Execution & Visual POC Validation

## Task 11: Create thin Google Colab GPU runner notebook

**Description:** Create `notebooks/run_colab.ipynb` (and a concise `README.md` quickstart) providing a reproducible, thin Google Colab GPU runner that mounts Drive, installs `seal_tracker`, loads `HF_TOKEN` securely from Colab Secrets, runs `train` on the ~100-frame annotations, runs `predict` across all 24 held-out videos in `Seal-Vid/`, and previews sample rendered frames inline.

**Acceptance criteria:**
- [ ] `notebooks/run_colab.ipynb` contains valid JSON notebook structure, delegates all training/inference logic to `seal_tracker.cli` (zero duplicated model/render code), and authenticates via `google.colab.userdata.get("HF_TOKEN")` with no hardcoded tokens.
- [ ] Notebook cells clearly cover: (1) GPU/VRAM check + Drive mount, (2) repo clone + install on Colab's latest CUDA PyTorch stack (`transformers>=4.56.0`, `accelerate`, `pip install --no-deps -e .` or `pip install -e .` without downgrading CUDA `torch`) + running `pytest tests/ -v`, (3) `train` invocation saving `artifacts/heads.pt`, (4) `predict` invocation excluding `00272 gerade.mp4`, `DJI_0059.MP4`, and `DJI_0997.MP4`, and (5) inline visual sanity preview of rendered frames from both DJI and non-DJI outputs.
- [ ] `README.md` documents the exact local (`extract-frames`, `annotate`, `pytest`, `ruff`) and Colab (`train`, `predict`) commands matching `SPEC.md`.

**Verification:**
- [ ] Tests pass: `uv run python -m json.tool notebooks/run_colab.ipynb > /dev/null` and `uv run pytest tests/ -v`
- [ ] Build succeeds: `uv run ruff check src/ tests/`
- [ ] Manual check: Open `notebooks/run_colab.ipynb` in Colab (or inspect cells) to verify paths, secrets handling, and CLI flags match `SPEC.md`

**Dependencies:** Task 8, Task 10

**Files likely touched:**
- `notebooks/run_colab.ipynb`
- `README.md`

**Estimated scope:** Small (2 files)

---

## Task 12: Validate POC on 24 held-out Colab videos

**Description:** Execute the full Colab GPU training and prediction run using the user's ~100 annotated frames (`data/annotations/train_annotations.json`), generate annotated MP4s for all 24 held-out videos in `Seal-Vid/` (DJI drone + non-DJI/iPhone-converted clips), and perform structured visual review with the user—diagnosing Head 1 mask recall/precision separately from Head 2 dot placement and tuning inference thresholds if needed.

**Acceptance criteria:**
- [ ] `train` completes on Colab GPU with DINOv3 strictly frozen and produces `artifacts/heads.pt`; `predict` completes unattended across all 24 held-out videos (excluding the 3 training clips), outputting 24 playable MP4s at each clip's native resolution and FPS.
- [ ] Visual inspection confirms every output video renders the single-color semi-transparent mask + solid outline, red/green/blue dots only (no connecting lines), and the color legend box across both DJI drone and non-DJI/iPhone-converted clips.
- [ ] Human visual review evaluates recall (~90%) and precision (~90%), records any threshold adjustments in `config.py` (if needed), and logs any V2/Ask-First follow-ups (e.g., touching seals or backbone size) without violating V1 boundaries.

**Verification:**
- [ ] Tests pass: `uv run pytest tests/ -v` (confirming any tuned defaults in `config.py` keep tests green)
- [ ] Build succeeds: `uv run ruff check src/ tests/`
- [ ] Manual check: Human inspects representative output MP4s across short (~1s), median (~10s), long (~105s), DJI, and non-DJI/iPhone-converted clips

**Dependencies:** Task 11, completed ~100-frame `data/annotations/train_annotations.json`

**Files likely touched:**
- `src/seal_tracker/config.py` (only if default inference thresholds are tuned)

**Estimated scope:** Small (1 file)

---

## Checkpoint 5: POC Complete
- [ ] All acceptance criteria from `SPEC.md` are met
- [ ] `uv run pytest tests/ -v` and `uv run ruff check src/ tests/` pass cleanly
- [ ] `git status` confirms no videos, frames, checkpoints, `.venv/`, or secrets are tracked
- [ ] Human has reviewed and signed off on the 24 held-out output videos
