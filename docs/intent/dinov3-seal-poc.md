# Statement of Intent: DINOv3 Seal Identification POC

- **Outcome:** A Python pipeline built around Meta's DINOv3 (runnable on Colab GPUs) that takes top-down drone videos of seals in water and outputs the same videos with per-seal stick-figure overlays (red dot for head, green for tail, blue for flippers, connected by black lines) plus a small color legend box on the video, bootstrapped from ~30 hand-labeled frames from one video.
- **User:** You and your team evaluating DINOv3 for aerial seal identification.
- **Why now:** YOLO and DeepLabCut are already well-tested; you want a POC specifically proving that DINOv3 can handle seal detection in water from drone footage with minimal labeling.
- **Success:** Visual review of the annotated output across the remaining ~22 test videos (~10s each) shows ~9/10 seals identified (~90% recall) and ~9/10 predictions are real seals (~90% precision, minimal false positives like water shadows).
- **Constraint:** Must be centered on Meta's DINOv3 (supporting tools like cosine similarity, PCA, or SAM are welcome), keeping manual labeling light (~30 frames), with Colab GPUs available for compute.
- **Out of scope:** Cross-frame seal tracking IDs (frames are independent), replacing DINOv3 with YOLO/DeepLabCut, a formal labeled test set or quantitative evaluation script, structured keypoint data exports, and real-time processing.
