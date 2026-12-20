# Implementation Plan: DINOv3 Seal Identification POC (V1)

Source spec: [`SPEC.md`](../SPEC.md) and [`docs/intent/dinov3-seal-poc.md`](../docs/intent/dinov3-seal-poc.md)

## Overview

Build a Python proof-of-concept pipeline (`seal_tracker`) centered on a **strictly frozen Meta DINOv3 backbone** feeding **two connected lightweight trainable PyTorch heads**: `MaskHead` predicts per-pixel seal masks from dense DINOv3 patch features, and `KeypointHead` consumes **both** frozen DINOv3 patch features and `MaskHead`'s predicted seal mask map to predict body-part heatmaps (`head`, `tail`, visible `flippers`). From ~100 manually annotated frames (polygon masks + keypoint dots) extracted across 3 videos in `Seal-Vid/` (`00272 gerade.mp4`, `DJI_0059.MP4`, `DJI_0997.MP4`), the pipeline trains both heads on Google Colab GPUs and runs frame-by-frame inference across the remaining 24 held-out drone and non-DJI/iPhone-converted MP4 videos. Every output MP4 preserves its native resolution and FPS, overlaid with a single-color semi-transparent seal mask with crisp solid contour outline (Annolid Fig. 31 style), body-part dots only (Red = head, Green = tail, Blue = visible flippers — no connecting lines), and a small color legend box.

## Architecture Decisions

- **Strictly frozen Meta DINOv3 ViT-H+/16 backbone via Hugging Face `transformers`:** All backbone weights remain frozen (`requires_grad=False`, `eval()` mode) throughout training and inference. Authentication uses `HF_TOKEN` (environment variable locally, Colab Secrets in `notebooks/run_colab.ipynb`). Default variant in `BackboneConfig` is **`facebook/dinov3-vith16plus-pretrain-lvd1689m`** (~840M parameters, `patch_size = 16`, `hidden_size = 1280`, distilled directly from Meta's 7B teacher on LVD-1689M natural imagery for both drone and iPhone footage). Loaded in `bfloat16` (~1.7 GB VRAM, leaving generous headroom for full native-resolution batched inference on Colab A100/L4) with `attn_implementation="sdpa"` and `float16` fallback on older GPUs. Because feature dimension is read dynamically from `model.config`, `--backbone` can switch to `dinov3-vit7b16-pretrain-lvd1689m` or `dinov3-vitl16-pretrain-lvd1689m` with zero code changes.
- **Aspect-ratio-preserving patch grid & register-token stripping:** Input frames are resized while preserving native aspect ratio and snapping dimensions to multiples of the backbone `patch_size` (16) rather than squashing to square crops—critical for small distant seals and mixed landscape/portrait camera sources. `backbone.py` explicitly slices off the CLS token and `num_register_tokens` before reshaping spatial patch tokens to `(B, C, H_p, W_p)`.
- **Connected two-head decoder (`MaskHead` → `KeypointHead`), no SAM/SAM2 and no PCA:**
  - Frozen `bf16`/`fp16` patch features are cast to `float32` at the head boundary for numerically stable training.
  - `MaskHead` applies a lightweight `1×1` projection bottleneck (`C → 128/256` with normalization and dropout, keeping head capacity compact across ~100 frames regardless of backbone width) followed by shallow upsampling conv layers mapping `(B, C, H_p, W_p)` → seal mask logits `(B, 1, H_m, W_m)`.
  - `KeypointHead` applies a lightweight `1×1` projection to frozen DINOv3 patch features, concatenates `MaskHead`'s sigmoid seal probability map (downsampled/aligned to feature grid resolution), and predicts 3-channel part heatmap logits `(B, 3, H_k, W_k)` for `[head, tail, flipper]`.
  - Checkpoints (`artifacts/heads.pt`) store only the two lightweight heads and config metadata, never DINOv3 weights.
- **Data efficiency from ~100 frames, half-precision feature caching & hard-negative support:** `annotate.py` supports frames with `0` seals (`seals: []`) so frames containing water glare, waves, or shadows act as explicit hard negatives to meet the ≥90% precision bar. `train.py` caches frozen DINOv3 patch features in `float16`/`bfloat16` on Colab local SSD (~1 GB per 100 frames at 720p for `ViT-H+` 1280-dim features, including horizontal/vertical flip views) so multi-epoch head training runs in minutes.
- **Latest Colab CUDA stack with Intel macOS local compatibility:** Colab (Linux CUDA) always uses the **latest** CUDA PyTorch (`torch >= 2.6`), latest `transformers` (`>= 4.56.0`, including v5.x), and `accelerate`—nothing pins Colab down. Local Intel macOS (`x86_64`) avoids unsupported multi-hour PyTorch source builds via `pyproject.toml` platform markers (`torch==2.2.2`, `numpy<2`, `transformers>=4.56.0,<5.0.0` scoped exclusively to `darwin` + `x86_64`, with lazy `transformers` imports in `backbone.py`) so local `extract-frames`, `annotate`, and CPU `pytest` work cleanly via `uv`, while `notebooks/run_colab.ipynb` also runs `pytest tests/ -v` on the live Colab CUDA stack.
- **Mask-constrained pure-CPU post-processing:** `detector.py` decouples pure-CPU inference post-processing from PyTorch/DINOv3: threshold mask probabilities → filter small noise components → extract connected components (`cv2.connectedComponentsWithStats`) → find local heatmap peaks **inside each seal component** (at most one `head`, at most one `tail`, and zero or more NMS-separated `flippers`). This keeps unit tests fast on CPU and lets visual review diagnose Head 1 mask misses independently from Head 2 dot placement.
- **Format-agnostic native video I/O:** `video.py` never hardcodes `1280×720`, `.MP4` uppercase extensions, silent audio, or space-free filenames. Every decoded frame determines the output writer's native `(W, H)` (honoring OpenCV auto-orientation for rotated iPhone-converted MP4s) and preserves source FPS.
- **Zero-duplication thin Colab runner:** `notebooks/run_colab.ipynb` imports and invokes `seal_tracker` CLI/modules rather than duplicating model, training, or rendering code.

## Dependency Graph

```text
Task 1: Package scaffold, config dataclasses & CLI skeleton
  ├── Task 2: Native-resolution video I/O & multi-video frame extraction
  │     └── Task 4: Interactive polygon-keypoint annotation UI (also depends on Task 3)
  │           └── [Human Milestone: Label ~100 frames from 3 Seal-Vid/ clips]
  ├── Task 3: Annotation JSON schema, validation & mask rasterizer
  │     ├── Task 4: Interactive polygon-keypoint annotation UI
  │     └── Task 8: Frozen-backbone two-head training loop (also depends on Tasks 6, 7)
  ├── Task 5: Semi-transparent mask, contour, dots & legend renderer
  │     └── Task 10: End-to-end video prediction CLI
  ├── Task 6: Connected MaskHead & KeypointHead + checkpoint I/O
  │     ├── Task 8: Frozen-backbone two-head training loop
  │     ├── Task 9: Pure-CPU mask-keypoint post-processing
  │     └── Task 10: End-to-end video prediction CLI
  └── Task 7: Frozen Meta DINOv3 backbone loader & feature cache
        ├── Task 8: Frozen-backbone two-head training loop
        └── Task 10: End-to-end video prediction CLI
              └── Task 11: Thin Google Colab GPU runner notebook (also depends on Task 8)
                    └── Task 12: Colab POC run & visual validation on 24 held-out videos
```

## Task List

Detailed task specifications (acceptance criteria, verification commands, dependencies, files touched, and scope) are recorded in [`tasks/todo.md`](./todo.md).

### Phase 1: Foundation & Video I/O
- [x] Task 1: Scaffold package configuration and CLI entrypoints
- [ ] Task 2: Implement native-resolution video I/O module

### Checkpoint 1: Foundation & Frame Extraction
- [ ] `uv sync`, `uv run pytest tests/test_video.py -v`, and `uv run ruff check src/ tests/` pass
- [ ] `extract-frames` extracts 100 native-resolution PNGs across the 3 training videos in `Seal-Vid/`

### Phase 2: Annotation Workflow & Overlay Renderer
- [ ] Task 3: Define annotation JSON schema with validation
- [ ] Task 4: Build interactive polygon-keypoint annotation UI
- [ ] Task 5: Implement semi-transparent mask overlay renderer

### Checkpoint 2: Labeling & Visual Rendering Ready
- [ ] `uv run pytest tests/ -v` and `uv run ruff check src/ tests/` pass
- [ ] Sample frames annotated via `annotate` validate cleanly and render with semi-transparent mask + outline + RGB dots only + legend
- [ ] Human can begin annotating the ~100 frames locally in parallel with Phases 3–4

### Phase 3: Frozen DINOv3 Backbone & Connected Two-Head Architecture
- [ ] Task 6: Implement connected two-head PyTorch architecture
- [ ] Task 7: Implement frozen DINOv3 backbone feature extractor

### Checkpoint 3: Core Model & Backbone Verified (Fail-Fast Gate)
- [ ] All CPU unit tests (including `test_heads.py` and `test_backbone.py`) and `ruff check` pass without downloading weights
- [ ] Colab/local `HF_TOKEN` smoke check loads Meta DINOv3, confirms `requires_grad=False`, and forwards one real frame through `MaskHead → KeypointHead`

### Phase 4: Training, Post-Processing & End-to-End Video Inference
- [ ] Task 8: Implement frozen-backbone two-head training loop
- [ ] Task 9: Implement CPU mask-keypoint post-processing
- [ ] Task 10: Wire end-to-end video prediction CLI

### Checkpoint 4: Full Local CPU Pipeline End-to-End
- [ ] All CPU unit tests (`uv run pytest tests/ -v`) and lint checks (`uv run ruff check src/ tests/`) pass
- [ ] End-to-end synthetic CLI run (`extract-frames → annotate → train → predict`) writes playable native-resolution overlay MP4s

### Phase 5: Colab GPU Execution & Visual POC Validation
- [ ] Task 11: Create thin Google Colab GPU runner notebook
- [ ] Task 12: Validate POC on 24 held-out Colab videos

### Checkpoint 5: POC Complete
- [ ] All 24 held-out output videos preserve native resolution/FPS and meet visual overlay specs
- [ ] Human visual review assesses ≥90% recall and ≥90% precision bar
- [ ] All tests, lint checks, and `.gitignore` hygiene checks pass before final commit

## Parallelization Opportunities

- **Safe to parallelize after Task 1:**
  - **Stream A:** Task 2 (`video.py`) → Task 4 (`annotate` UI)
  - **Stream B:** Task 3 (`annotate.py` schema/validation) — merges into Task 4
  - **Stream C:** Task 5 (`render.py`)
  - **Stream D:** Task 6 (`heads.py`) → Task 9 (`detector.py` pure-CPU post-processing)
  - **Stream E:** Task 7 (`backbone.py`)
- **Human/agent parallelization:** As soon as **Checkpoint 2 (Task 4)** lands, the user can annotate the ~100 reference frames locally while an agent completes Tasks 6–11.
- **Must stay sequential:** Task 1 → all other tasks; Tasks 3, 6, 7 → Task 8 (`train.py`); Tasks 2, 5, 6, 7, 9 → Task 10 (`predict`); Tasks 8, 10 → Task 11 (Colab notebook) → Task 12 (Colab run & human review).
- **Coordination point:** `src/seal_tracker/cli.py` is touched by Tasks 1, 2, 4, 8, and 10; keep each subcommand handler in its own module (`register_*_subcommand` or cleanly separated dispatch functions) to avoid merge conflicts if parallelized.

## Standing Definition of Done (Every Task)

Before marking any task complete in `tasks/todo.md`:
- All task acceptance criteria are met and verified at runtime.
- New behavior has unit tests that run on CPU without DINOv3 weight downloads; `uv run pytest tests/ -v` passes with zero regressions.
- `uv run ruff check src/ tests/` passes cleanly.
- DINOv3 remains strictly frozen; no SAM/SAM2, no PCA/`scikit-learn`, no skeleton connecting lines, and no cross-frame tracking are introduced.
- No secrets (`HF_TOKEN`), raw videos (`Seal-Vid/`), extracted frames (`data/`), or model checkpoints (`artifacts/`) are staged or committed to git.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| **Local macOS Intel (`x86_64`) vs. Colab Linux CUDA PyTorch/Transformers gap** (official macOS `x86_64` wheels stopped at `torch==2.2.2`, source builds are unsupported, and `transformers>=5.0` requires `torch>=2.4`) | High | Keep Linux/Colab unconditionally on the latest CUDA `torch>=2.6` + latest `transformers>=4.56.0` (v5.x) + `accelerate`. Scope `torch==2.2.2` + `numpy<2` + `transformers>=4.56.0,<5.0.0` strictly to `darwin`/`x86_64` markers for local CPU tests/annotation, lazy-import `transformers`, and run `pytest tests/ -v` on Colab too. |
| **Backbone throughput, VRAM & head capacity trade-off across 24 videos (~13k frames)** | Med | Default to `facebook/dinov3-vith16plus-pretrain-lvd1689m` (~840M, ~1.7 GB `bf16`, `sdpa`), leaving ample VRAM for full-resolution batched inference while keeping near-7B dense quality. Read `hidden_size` dynamically and use a compact `1×1` bottleneck + half-precision feature cache so `--backbone` can cleanly switch to `vitl16` or `vit7b16` with zero code changes if needed. |
| **Hugging Face DINOv3 model ID, gated auth, or register-token API drift** | High | Isolate all HF calls in `backbone.py`, inspect `model.config.num_register_tokens` and `patch_size` dynamically rather than hardcoding, and run a Checkpoint 3 fail-fast smoke check on Colab with `HF_TOKEN` before writing `train.py`. |
| **Overfitting or water-glare false positives with ~100 labeled frames across 3 videos** | High | Include 0-seal background/glare frames in annotations, use frozen DINOv3 patch features (low head parameter count), add flip/scale augmentations and `BCE + Dice` mask loss in `train.py`, and filter tiny blobs in `detector.py`. |
| **Touching or overlapping seals merged into a single connected component** | Med | Connected components are the intentional V1 scope (no SAM/SAM2). During Checkpoint 5 review, log how often seals touch; if it drops recall below ~90%, escalate via `SPEC.md` "Ask first" before adding watershed/instance splitting or SAM. |
| **Scale variance & small distant drone seals losing resolution on ViT patch grid** | Med | Preserve native aspect ratio and choose a sufficiently high inference long-side resolution (e.g., 768–1024 px snapped to `patch_size`, configurable) plus lightweight upsampling in `MaskHead` and `KeypointHead`. |
| **iPhone-converted MP4 rotation metadata or OpenCV codec playback issues** | Med | Rely on OpenCV decoded frame dimensions (not header metadata) for `VideoWriter`, keep `CAP_PROP_ORIENTATION_AUTO` active, and test codec fallback (`avc1` → `mp4v`) in `test_video.py`. |
| **Annotation fatigue or lost progress across ~100 frames** | Med | Auto-save atomically after every frame, support resume from existing `train_annotations.json`, provide undo + skip-part + 0-seal shortcuts, and display live polygon/dot overlays. |

## Open Questions

None — all V1 design, model, and environment questions are resolved:
- **Default DINOv3 checkpoint:** `facebook/dinov3-vith16plus-pretrain-lvd1689m` (ViT-H+/16, ~840M params, distilled from ViT-7B on LVD-1689M, loaded frozen in `bfloat16` with `sdpa` for fast full-resolution inference across all 24 videos; `--backbone` flag allows one-command testing of `dinov3-vit7b16-pretrain-lvd1689m` or `dinov3-vitl16-pretrain-lvd1689m` later).
- **Colab vs. Intel macOS dependency strategy:** Colab/Linux always tracks the latest CUDA `torch` + latest `transformers` (v5.x) + `accelerate`; local Intel macOS (`x86_64`) uses platform-scoped CPU compatibility markers in `pyproject.toml` (no unsupported PyTorch source compilation).
- **Prior conversation context:** Verified against the saved prior chat transcript — all decisions (Annolid Fig. 31 style, 100 frames across `00272 gerade.mp4`, `DJI_0059.MP4`, `DJI_0997.MP4`, connected `MaskHead → KeypointHead`, no SAM/PCA/connecting lines, mixed DJI + iPhone MP4 support) are captured in `SPEC.md`, `docs/intent/dinov3-seal-poc.md`, and this plan.
