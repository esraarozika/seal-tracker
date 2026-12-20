# DINOv3 Seal Identification POC (`seal-tracker`)

Proof-of-concept pipeline using a **strictly frozen Meta DINOv3 backbone** (`facebook/dinov3-vith16plus-pretrain-lvd1689m` by default) feeding **two connected lightweight trainable PyTorch heads**:

- **`MaskHead` (Head 1):** predicts seal masks from dense frozen DINOv3 spatial patch embeddings.
- **`KeypointHead` (Head 2):** takes **both** frozen DINOv3 patch features and `MaskHead`'s predicted seal mask map to predict per-part spatial heatmaps (`head`, `tail`, visible `flippers`).
- **Visual Output:** Native-resolution, native-FPS MP4 videos overlaid with a single-color semi-transparent seal mask + crisp solid contour outline (Annolid Fig. 31 style), body-part dots only (**Red** = Head, **Green** = Tail, **Blue** = Flippers — no connecting lines), and a compact color legend box.

See [`SPEC.md`](./SPEC.md) for full architecture and scope details.

---

## Local Setup & Workflow (Frame Extraction, Manual Annotation, CPU Tests)

```bash
# 1. Install dependencies into project-local .venv
uv sync

# 2. Extract ~100 native-resolution frames evenly across the 3 training clips
uv run python -m seal_tracker.cli extract-frames \
  --videos "Seal-Vid/00272 gerade.mp4" "Seal-Vid/DJI_0059.MP4" "Seal-Vid/DJI_0997.MP4" \
  --num-frames 100 \
  --out data/frames/

# 3. Launch the interactive polygon + keypoint annotation tool (auto-saves & resumes)
uv run python -m seal_tracker.cli annotate \
  --frames-dir data/frames/ \
  --out data/annotations/train_annotations.json

# 4. Run CPU unit tests (no DINOv3 weights required) and lint checks
uv run pytest tests/ -v
uv run ruff check src/ tests/
```

### Annotator Controls
- **Left-Click**: Add polygon vertex (3+ points) → Head (Red) → Tail (Green) → Flippers (Blue)
- **Enter / Space / Right-Click**: Close polygon, advance stage, or commit seal
- **`s`**: Skip occluded head or tail
- **`u` / `z` / Backspace**: Undo last click, stage, or committed seal
- **`c`**: Cancel the active in-progress seal draft
- **`0` / `e`**: Save frame as 0-seal background (hard negative) and advance
- **`n` / `p`** (or **Right / Left Arrows**): Next / previous frame
- **`q` / Esc**: Save and quit (re-running resumes at the first unannotated frame)

---

## Google Colab GPU Workflow (Training & Held-Out Video Inference)

Open [`notebooks/run_colab.ipynb`](./notebooks/run_colab.ipynb) in Google Colab (L4 or A100 GPU), add Colab Secrets named `GH_TOKEN` (GitHub PAT with read access to this private repo) and `HF_TOKEN` (approved Hugging Face token), and run the cells in order.

Equivalent CLI commands executed by the notebook:

```bash
# Train connected MaskHead + KeypointHead on frozen DINOv3 features
python -m seal_tracker.cli train \
  --frames-dir data/frames/ \
  --annotations data/annotations/train_annotations.json \
  --out artifacts/heads.pt

# Run unattended inference across all 24 held-out videos in Seal-Vid/
python -m seal_tracker.cli predict \
  --input Seal-Vid/ \
  --exclude "00272 gerade.mp4" "DJI_0059.MP4" "DJI_0997.MP4" \
  --checkpoint artifacts/heads.pt \
  --out data/outputs/
```
