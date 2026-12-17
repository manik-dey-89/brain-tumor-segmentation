# Brain Tumor Segmentation System

> **Research-grade brain tumour segmentation using Attention U-Net with Explainable AI (Grad-CAM).**  
> End-to-end pipeline: MRI upload → preprocessing → deep learning inference → segmentation overlay → Grad-CAM XAI → quantitative metrics → PDF report export.

---

> ⚠️ **Medical Disclaimer**  
> This system is an **AI-assisted research tool**, not a medical device.  
> Results must **not** replace professional medical diagnosis.  
> Always consult a qualified radiologist or physician.

---

## Table of Contents

1. [Features](#features)
2. [Project Structure](#project-structure)
3. [Quick Start](#quick-start)
4. [Dataset Preparation](#dataset-preparation)
5. [Training](#training)
6. [Evaluation](#evaluation)
7. [Inference (CLI)](#inference-cli)
8. [Explainable AI — Grad-CAM](#explainable-ai--grad-cam)
9. [Backend API](#backend-api)
10. [Frontend Dashboard](#frontend-dashboard)
11. [Docker Deployment](#docker-deployment)
12. [Testing](#testing)
13. [Configuration Reference](#configuration-reference)
14. [API Reference](#api-reference)
15. [Model Architecture](#model-architecture)
16. [Deployment (Render)](#deployment-render)

---

## Features

| Category | Details |
|---|---|
| **Models** | U-Net, Attention U-Net, ResUNet (configurable from `config.yaml`) |
| **Loss** | Dice + BCE + Focal + Tversky (configurable weighted combination) |
| **Training** | AdamW, cosine warm-up LR, mixed precision (AMP), early stopping |
| **Augmentation** | Flips, rotation, elastic deformation, brightness/contrast, Gaussian noise, coarse dropout |
| **Preprocessing** | Resize, z-score/min-max/percentile normalisation, Gaussian/median denoising, NIfTI support |
| **Evaluation** | Dice, IoU, Precision, Recall, F1, Sensitivity, Specificity, Hausdorff-95 |
| **Inference** | TTA (flip), MC-Dropout uncertainty estimation, confidence scoring |
| **XAI** | **Grad-CAM** + Guided Grad-CAM heatmaps — explains which MRI regions the model focused on |
| **Backend** | FastAPI: `/predict`, `/explain`, `/segment`, `/report/pdf`, `/health`, `/metrics`, `/history` |
| **Frontend** | React + Tailwind: drag-drop upload, overlay viewer, **XAI heatmap panel**, metrics, history |
| **Reports** | ReportLab PDF: A4 radiology-style research report with all results |
| **Docker** | Multi-stage builds for backend (Python) and frontend (Nginx) |
| **Deployment** | Render.com (live demo — free tier) |

---

## Live Demo

| Service | URL |
|---|---|
| **Frontend** | https://brain-tumor-segmentation-1-savp.onrender.com |
| **Backend API** | https://brain-tumor-segmentation-xsad.onrender.com |
| **API Docs** | https://brain-tumor-segmentation-xsad.onrender.com/docs |

> Note: Render free tier spins down after 15 min of inactivity. First request may take 30–60 s to wake.

---

## Project Structure

```
brain-tumor-segmentation/
├── configs/
│   └── config.yaml              # Central configuration (model, data, training, inference)
├── models/
│   ├── blocks.py                # Shared building blocks (DoubleConvBlock, AttentionGate …)
│   ├── unet.py                  # Classic U-Net
│   ├── attention_unet.py        # Attention U-Net (Oktay et al. 2018)
│   ├── resunet.py               # Residual U-Net
│   └── factory.py               # build_model(), load_checkpoint(), save_checkpoint()
├── data/
│   ├── preprocessing.py         # Preprocessor: load, resize, normalise, denoise, NIfTI
│   ├── augmentation.py          # get_train_transforms / get_val_transforms
│   ├── splitter.py              # Dataset split utility
│   └── dataset.py               # BrainTumorDataset, create_dataloaders()
├── training/
│   ├── losses.py                # DiceLoss, BCEDiceLoss, FocalLoss, TverskyLoss, CombinedLoss
│   ├── metrics.py               # SegmentationMetrics: Dice, IoU, Hausdorff-95 …
│   ├── trainer.py               # Trainer: training loop, AMP, scheduler, checkpointing
│   └── visualization.py         # Overlay generation, training curves
├── inference/
│   ├── engine.py                # SegmentationEngine: predict_array(), explain(), TTA, MC-Dropout
│   ├── postprocessing.py        # Morphological cleanup, encode/decode helpers
│   └── inference.py             # Programmatic API: run_inference()
├── xai/                         # ← NEW: Explainable AI
│   ├── __init__.py              # Exports GradCAM
│   └── gradcam.py               # GradCAM + Guided Grad-CAM implementation (PyTorch hooks)
├── backend/
│   └── app/
│       ├── main.py              # FastAPI app factory + lifespan model loading
│       ├── api/routes.py        # All API endpoints including /explain
│       ├── core/                # config.py, engine_state.py
│       ├── services/            # prediction_service.py, history_service.py, report_service.py
│       └── utils/               # file_utils.py
├── frontend/
│   ├── src/
│   │   ├── pages/               # LandingPage, AnalyzePage, HistoryPage
│   │   ├── components/          # Layout, UploadZone, ResultDashboard (XAI section), AnalysisPipeline
│   │   ├── hooks/               # usePrediction.js
│   │   └── utils/               # api.js (predict, explainPrediction, …), helpers.js
│   ├── package.json
│   └── vite.config.js
├── notebooks/
│   ├── 01_explore_dataset.ipynb
│   ├── 02_train_and_evaluate.ipynb
│   ├── 03_inference_demo.ipynb
│   └── 04_xai_gradcam_demo.ipynb  # ← NEW: Grad-CAM walkthrough
├── scripts/
│   ├── prepare_dataset.py
│   ├── generate_samples.py
│   └── export_onnx.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_metrics.py
│   ├── test_models.py
│   ├── test_losses.py
│   └── test_api.py
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
├── requirements-prod.txt        # Lean production deps (CPU-only torch, no dev tools)
├── render.yaml                  # Render.com service definition
├── .env.example
├── Dockerfile.backend
├── Dockerfile.frontend
└── docker-compose.yml
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/manik-dey-89/brain-tumor-segmentation.git
cd brain-tumor-segmentation

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

For GPU (CUDA 12.1):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. Generate synthetic test samples

```bash
python scripts/generate_samples.py --n 100 --out data/raw
```

### 3. Train

```bash
python train.py
```

### 4. Predict (CLI)

```bash
python predict.py data/raw/images/SYNTH_0001_slice000.png
```

### 5. Start the backend API

```bash
python backend/run.py
# API docs: http://localhost:8000/docs
```

### 6. Start the frontend

```bash
cd frontend
npm install
npm run dev
# Open: http://localhost:3000
```

---

## Dataset Preparation

### Expected layout

```
data/raw/
├── images/
│   ├── BraTS21_001_slice042.png
│   └── ...
└── masks/
    ├── BraTS21_001_slice042.png   ← same filename as image; white = tumour
    └── ...
```

Supported formats: **PNG, JPG, TIFF, NIfTI (.nii, .nii.gz)**

For NIfTI volumes, the middle axial slice is extracted automatically.

### Validate and preprocess

```bash
python scripts/prepare_dataset.py --validate-only
python scripts/prepare_dataset.py
```

### Dataset split (70 / 15 / 15)

Configured in `configs/config.yaml`:
```yaml
data:
  train_ratio: 0.70
  val_ratio:   0.15
  test_ratio:  0.15
  patient_level_split: false   # set true to split by patient ID
```

---

## Training

```bash
python train.py
python train.py --config configs/config.yaml
python train.py --resume outputs/checkpoints/last_model.pth
```

Outputs:
- `outputs/checkpoints/best_model.pth` — best validation Dice checkpoint
- `outputs/logs/training_history.json`

**Key training settings in `config.yaml`:**

```yaml
training:
  epochs: 100
  optimizer: adamw
  learning_rate: 1.0e-4
  scheduler: cosine_warmup
  warmup_epochs: 5
  early_stopping: true
  patience_es: 20
  mixed_precision: true
  grad_clip: 1.0

loss:
  primary: combined
  dice_weight: 0.5
  bce_weight: 0.3
  focal_weight: 0.2
```

---

## Evaluation

```bash
python evaluate.py
python evaluate.py --config configs/config.yaml
```

Metrics reported: **Dice, IoU, Precision, Recall, F1, Sensitivity, Specificity, Hausdorff-95**

---

## Inference (CLI)

```bash
# Single image
python predict.py path/to/mri.png

# With ground-truth mask (computes metrics)
python predict.py path/to/mri.png --gt-mask path/to/mask.png

# Custom config / output dir
python predict.py path/to/mri.png --config configs/config.yaml --output-dir outputs/predictions
```

---

## Explainable AI — Grad-CAM

> **Grad-CAM (Gradient-weighted Class Activation Mapping)** explains which spatial regions of the MRI the Attention U-Net focused on when producing a tumour prediction.

### How it works

1. Registers forward/backward hooks on the **last encoder DoubleConvBlock**
2. Runs forward pass → captures feature activations
3. Computes gradients of the tumour score w.r.t. feature map → channel weights
4. Weighted combination → ReLU → upsample to 256×256 → **Grad-CAM heatmap**
5. **Guided Grad-CAM** = element-wise product with guided backprop (sharper detail)

Brighter regions in the heatmap = higher model attention = features that most influenced the prediction.

### Use via Python

```python
from xai.gradcam import GradCAM
from inference.engine import SegmentationEngine

engine = SegmentationEngine.from_config("configs/config.yaml")

# Explain a prediction
xai_result = engine.explain(image_array)   # numpy HxW array
# xai_result keys: grad_cam, guided_grad_cam, overlay

# Or use explain flag in predict_array
result = engine.predict_array(image, explain=True)
# result["xai"]["grad_cam"]         → (256,256) float32 heatmap
# result["xai"]["guided_grad_cam"]  → (256,256) float32 fine-grained map
# result["xai"]["overlay"]          → (256,256,3) uint8 RGB overlay
```

### Use via API

```bash
curl -X POST http://localhost:8000/api/v1/explain \
     -F "file=@mri.png" \
     | python -m json.tool
```

Response includes all `/predict` fields plus:
```json
{
  "xai": {
    "explanation_method": "Grad-CAM",
    "grad_cam": "<base64 PNG>",
    "guided_grad_cam": "<base64 PNG>"
  }
}
```

### Notebook demo

```bash
jupyter notebook notebooks/04_xai_gradcam_demo.ipynb
```

---

## Backend API

```bash
python backend/run.py --host 0.0.0.0 --port 8000 --reload
```

Interactive docs: **http://localhost:8000/docs**

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/health` | Liveness / readiness probe |
| GET | `/api/v1/model-info` | Architecture, parameters, config |
| POST | `/api/v1/predict` | Upload MRI → segmentation result (JSON + base64 images) |
| POST | `/api/v1/explain` | Upload MRI → prediction + **Grad-CAM XAI heatmaps** |
| POST | `/api/v1/segment` | Upload MRI → raw PNG mask bytes |
| POST | `/api/v1/report/pdf` | Generate A4 PDF report from result JSON |
| GET | `/api/v1/metrics` | Aggregate statistics from history |
| GET | `/api/v1/history` | Paginated prediction history |
| DELETE | `/api/v1/history` | Clear all history |
| GET | `/api/v1/history/{id}` | Single prediction record |

### Sample requests

```bash
# Health check
curl http://localhost:8000/api/v1/health

# Predict
curl -X POST http://localhost:8000/api/v1/predict \
     -F "file=@mri.png"

# Explain (Grad-CAM)
curl -X POST http://localhost:8000/api/v1/explain \
     -F "file=@mri.png"

# Segment (raw PNG mask)
curl -X POST http://localhost:8000/api/v1/segment \
     -F "file=@mri.png" --output pred_mask.png
```

---

## Frontend Dashboard

```bash
cd frontend
npm install
npm run dev      # http://localhost:3000
npm run build    # production build → frontend/dist/
```

| Route | Description |
|---|---|
| `/` | Landing page — project overview, pipeline diagram |
| `/analyze` | 3-step workflow: patient info → MRI upload → results + **XAI heatmaps** |
| `/history` | Paginated prediction history + aggregate statistics |

### Environment variable for production

```bash
# frontend/.env or Render environment
VITE_API_URL=https://your-backend.onrender.com/api/v1
```

---

## Docker Deployment

```bash
# Build and start both services
docker compose up --build

# Detached
docker compose up --build -d

# GPU support
docker compose --profile gpu up --build

# Stop
docker compose down
```

Access:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API docs: http://localhost:8000/docs

---

## Testing

```bash
pytest tests/ -v
pytest tests/test_models.py -v
pytest tests/test_metrics.py -v
pytest tests/test_api.py -v

# With coverage
pip install pytest-cov
pytest tests/ --cov=. --cov-report=term-missing
```

---

## Configuration Reference

All settings in `configs/config.yaml`. Key sections:

| Section | Key Settings |
|---|---|
| `data` | `image_size`, `batch_size`, `num_classes`, `train_ratio` |
| `preprocessing` | `normalization_method`, `denoise_method`, `clip_values` |
| `augmentation` | `enabled`, flip probs, rotation, elastic, noise |
| `model` | `architecture`, `base_filters`, `depth`, `dropout_rate` |
| `loss` | `primary`, `dice_weight`, `bce_weight`, `focal_weight` |
| `training` | `epochs`, `learning_rate`, `scheduler`, `early_stopping` |
| `inference` | `model_path`, `tta`, `mc_dropout`, `threshold` |
| `evaluation` | `metrics`, `threshold` |

> **Render free tier:** Set `base_filters: 16` to avoid OOM (512 MB RAM limit).  
> **Local / GPU:** Use `base_filters: 64` for the full model.

---

## Model Architecture

### Attention U-Net

```
Input MRI  (1 ch, 256×256)
    │
    ▼  Stem: DoubleConvBlock  →  64 ch
    ├─────────────────────────────────── skip₀
    ▼  Encoder 1: MaxPool + DoubleConv  → 128 ch
    ├──────────────────────────────── skip₁
    ▼  Encoder 2: MaxPool + DoubleConv  → 256 ch
    ├─────────────────────────── skip₂
    ▼  Encoder 3: MaxPool + DoubleConv  → 512 ch
    ├──────────────────────── skip₃
    ▼  Bottleneck: MaxPool + DoubleConv → 1024 ch
    │
    ▼  Decoder + AttentionGate(g=1024, x=512) → 512 ch
    ▼  Decoder + AttentionGate(g=512,  x=256) → 256 ch
    ▼  Decoder + AttentionGate(g=256,  x=128) → 128 ch  ← Grad-CAM hook here
    ▼  Decoder + AttentionGate(g=128,  x=64 ) →  64 ch
    │
    ▼  Head: 1×1 Conv → Sigmoid
    │
Segmentation Mask (256×256)   +   Grad-CAM Heatmap (256×256)
```

**Attention gates** (Oktay et al. 2018) compute spatial weights that suppress irrelevant background activations and amplify tumour-relevant features, reducing false positives.

**Grad-CAM hook** is placed on the last encoder block — rich semantic features with sufficient spatial resolution for meaningful explanations.

---

## Deployment (Render)

```yaml
# render.yaml (included in repo)
services:
  - type: web
    name: brain-tumor-segmentation-backend
    buildCommand: pip install -r requirements-prod.txt
    startCommand: python backend/run.py --host 0.0.0.0 --port $PORT
    healthCheckPath: /health
```

**Environment variables to set on Render backend service:**

| Variable | Value |
|---|---|
| `CORS_ORIGINS` | `https://your-frontend.onrender.com` |
| `DEVICE` | `cpu` |
| `CONFIG_PATH` | `configs/config.yaml` |

**Frontend service:** Set `VITE_API_URL=https://your-backend.onrender.com/api/v1` and trigger a redeploy after every backend URL change.

---

*Brain Tumor Segmentation – Built for B.Tech / AI research demonstration.*  
*Model performance depends entirely on the training data used.*  
*No clinical accuracy claims are made.*
