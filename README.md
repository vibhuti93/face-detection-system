# Face Sentinel

Modular face detection, dual-core target verification (**ArcFace + FaceNet512**), and head-pose estimation (**MediaPipe Tasks `FaceLandmarker`**) refactored from a legacy Google Colab prototype into a clean, tested, local-first Python package and notebook.

> The original unmodified Colab notebook is archived at [`legacy/MAJOR_PROJECT_original.ipynb`](legacy/MAJOR_PROJECT_original.ipynb).  
> The cleaned, refactored notebook is [`MAJOR_PROJECT.ipynb`](MAJOR_PROJECT.ipynb).

---

## Architecture

```text
Input Image(s) [BGR]
   │
   ├─► Face Detector (src/face_sentinel/detector.py)
   │     • Default: OpenCV YuNet (ONNX, auto-downloaded & cached)
   │     • Optional: RetinaFace (via DeepFace)
   │     • Optional: Custom face-trained YOLO checkpoint (--model path/to/best.pt)
   │       (COCO yolov8n.pt person detectors are explicitly rejected)
   │
   ├─► Quality Gate (src/face_sentinel/quality.py)
   │     • Scale-normalized Laplacian variance (128×128 grayscale)
   │     • Rejects blurry crops (annotated in Yellow)
   │
   ├─► Dual-Core Recognizer (src/face_sentinel/recognizer.py)
   │     • 5-point eye alignment via YuNet (prevents ArcFace collapse)
   │     • Target embedding computed once per query
   │     • Threshold-normalized cosine fusion:
   │         0.6 * (dist_arc / 0.68) + 0.4 * (dist_face / 0.30)
   │     • Modes: "threshold" (allows 0 matches) | "best_match" (capped)
   │
   ├─► Immutable Annotator & Audit Logger (pipeline.py, audit_log.py)
   │     • Crops extracted before drawing (Green=Match, Red=Other, Yellow=Blurry)
   │     • CSV audit log with timestamps, scores, and bounding boxes
   │
   └─► Head-Pose Estimator (src/face_sentinel/pose.py)
         • MediaPipe Tasks FaceLandmarker (output_facial_transformation_matrixes=True)
         • Crop-based estimation mapped cleanly back to full-frame coordinates
```

### Project Layout

```text
├── MAJOR_PROJECT.ipynb          # Cleaned, runnable notebook (local or Colab)
├── legacy/
│   └── MAJOR_PROJECT_original.ipynb
├── src/face_sentinel/
│   ├── config.py                # Typed configs, FaceBox clamp/pad, device detection
│   ├── detector.py              # YuNet, custom YOLO-face, RetinaFace backends
│   ├── quality.py               # Scale-normalized blur check
│   ├── recognizer.py            # ArcFace + FaceNet512 normalized fusion
│   ├── pipeline.py              # End-to-end immutable orchestration
│   ├── pose.py                  # MediaPipe Tasks FaceLandmarker head pose
│   └── audit_log.py             # CSV audit trail logger
├── app.py                       # Gradio 6 web UI (Face Matching + Head Pose tabs)
├── cli.py                       # CLI: detect, match, pose
├── train.py                     # Reproducible YOLO face trainer (GPU/CPU)
├── scripts/smoke_test_phase1.py # Non-mocked Windows inference smoke test
└── tests/
    ├── test_core.py
    └── test_phase2.py
```

---

## Local Setup (Windows, Python 3.12)

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```powershell
uv venv .venv --python 3.12 --seed
uv pip install --python .\.venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]"
.\.venv\Scripts\python.exe -m pip check
```

*(If you have an NVIDIA GPU with CUDA locally, replace the PyTorch CPU index URL with the matching CUDA wheel index.)*

Model assets download and cache automatically on first use:
- YuNet ONNX: `~/.cache/face_sentinel/models/face_detection_yunet_2023mar.onnx`
- MediaPipe FaceLandmarker: `~/.cache/face_sentinel/models/face_landmarker.task`
- DeepFace weights (`ArcFace`, `FaceNet512`, YuNet aligner): `~/.deepface/weights/`

---

## Usage

### 1. Gradio Web UI

```powershell
.\.venv\Scripts\python.exe app.py
```

Then open `http://127.0.0.1:7860` in your browser.
- **Face Matching tab:** upload a group photo and target face, tune detector confidence / blur threshold / fusion threshold / match mode, inspect per-face scores, and download the CSV audit log.
- **Head Pose Estimation tab:** upload a photo to view yaw/pitch/roll overlays and degree readings.
- Pass `--share` to generate a temporary public link (useful on Colab).

### 2. Command-Line Interface (`cli.py`)

```powershell
# Detect faces only
.\.venv\Scripts\python.exe cli.py detect --group path\to\group.jpg --out outputs\detect.jpg

# Match a target face in a group photo + save CSV audit log
.\.venv\Scripts\python.exe cli.py match --group path\to\group.jpg --target path\to\target.jpg --out outputs\match.jpg --log-csv outputs\audit.csv

# Estimate head pose (yaw / pitch / roll)
.\.venv\Scripts\python.exe cli.py pose --group path\to\group.jpg --out outputs\pose.jpg
```

### 3. Using a Custom Trained YOLO Face Model (`best.pt`)

No custom `best.pt` is required—**YuNet** works out of the box. If you have a face-trained YOLO checkpoint:

```powershell
.\.venv\Scripts\python.exe cli.py match --model path\to\best.pt --group group.jpg --target target.jpg
```

> **Note:** Legacy `THU-MIG/yolov10` fork checkpoints that emit raw `dict` outputs during inference are detected and reported with a clear error message. Re-export them to ONNX or retrain using `train.py`.

### 4. Notebook (`MAJOR_PROJECT.ipynb`)

Open `MAJOR_PROJECT.ipynb` in VS Code / Jupyter and select the `.venv` Python kernel. All cells work out of the box locally or in Google Colab.

---

## Optional GPU Training on Google Colab (`train.py`)

Training on a large face dataset (e.g., WIDER FACE) is best run on a Colab GPU runtime (T4):

```bash
git clone https://github.com/vibhuti93/face-detection-system.git
cd face-detection-system
pip install -e .

# From a dataset zip (with or without data.yaml) — W&B disabled by default
python train.py \
  --dataset-zip /content/drive/MyDrive/dataset.zip \
  --epochs 50 \
  --batch 16 \
  --imgsz 640 \
  --seed 42 \
  --save-best /content/drive/MyDrive/best_face_yolo.pt
```

Or run Step 7 inside `MAJOR_PROJECT.ipynb` with `RUN_TRAINING = True`.

---

## Testing & Verification

```powershell
.\.venv\Scripts\python.exe -m compileall src app.py cli.py train.py
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts\smoke_test_phase1.py
```

---

## Key Fixes Over the Original Notebook

| Area | Original Issue | Fix |
|---|---|---|
| YOLO loading | `AttributeError: 'dict' object has no attribute 'shape'` & bogus `task='pose'` | Clear compatibility error; no `task='pose'` misuse; safe PyTorch 2.6+ loading via `safe_globals` |
| Detector fallback | Fell back to COCO `yolov8n.pt` (detects full bodies, not faces) | Pretrained YuNet default (`conf=0.7`); rejects COCO person models |
| Face recognition | RGB arrays passed to BGR DeepFace; unaligned ArcFace; raw distance blending | Strict BGR pipeline; YuNet 5-point eye alignment; target computed once; threshold-normalized fusion |
| Image mutation | Drew boxes directly onto `group_image` inside crop loop | Immutable `original_bgr` for cropping; annotations drawn last |
| Head pose | Conflicting `mediapipe`/`protobuf` pins, `my_libs` hacks, full-frame `cam_matrix` bug | Modern MediaPipe Tasks `FaceLandmarker` with crop-to-full-frame landmark mapping |
| Gradio UI | `nest_asyncio` / `uvicorn` `loop_factory` crashes | Clean Gradio 6 `Blocks` + `launch(theme=...)` API |
| Training | Interactive `wandb` hang, CPU fallback, unseeded split | `WANDB_MODE=disabled`, explicit device selection, deterministic `--seed` splitter in `train.py` |
