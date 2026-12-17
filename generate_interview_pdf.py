"""Generate interview preparation PDF for Brain Tumour Segmentation project."""

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether, ListFlowable, ListItem,
)
from reportlab.platypus.flowables import HRFlowable
from datetime import datetime
import pathlib

# ── Colours ────────────────────────────────────────────────────────────────
NAVY     = colors.HexColor("#0f172a")
BLUE     = colors.HexColor("#156ef5")
BLUE_LT  = colors.HexColor("#dbeafe")
SLATE    = colors.HexColor("#475569")
SLATE_LT = colors.HexColor("#f1f5f9")
EMERALD  = colors.HexColor("#059669")
AMBER    = colors.HexColor("#d97706")
RED      = colors.HexColor("#dc2626")
WHITE    = colors.white
RULE     = colors.HexColor("#cbd5e1")


def styles():
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle("cover_title",
            fontSize=28, leading=34, textColor=WHITE,
            fontName="Helvetica-Bold", alignment=TA_CENTER, spaceAfter=6),
        "cover_sub": ParagraphStyle("cover_sub",
            fontSize=13, leading=18, textColor=colors.HexColor("#bfdbfe"),
            fontName="Helvetica", alignment=TA_CENTER, spaceAfter=4),
        "cover_date": ParagraphStyle("cover_date",
            fontSize=10, textColor=colors.HexColor("#93c5fd"),
            fontName="Helvetica", alignment=TA_CENTER),

        "h1": ParagraphStyle("h1",
            fontSize=16, leading=20, textColor=BLUE,
            fontName="Helvetica-Bold", spaceBefore=18, spaceAfter=6),
        "h2": ParagraphStyle("h2",
            fontSize=12, leading=16, textColor=NAVY,
            fontName="Helvetica-Bold", spaceBefore=12, spaceAfter=4),
        "h3": ParagraphStyle("h3",
            fontSize=10, leading=14, textColor=SLATE,
            fontName="Helvetica-Bold", spaceBefore=8, spaceAfter=3),
        "body": ParagraphStyle("body",
            fontSize=9.5, leading=14, textColor=NAVY,
            fontName="Helvetica", spaceAfter=4, alignment=TA_JUSTIFY),
        "body_bold": ParagraphStyle("body_bold",
            fontSize=9.5, leading=14, textColor=NAVY,
            fontName="Helvetica-Bold", spaceAfter=2),
        "code": ParagraphStyle("code",
            fontSize=8.5, leading=13, textColor=colors.HexColor("#1e3a5f"),
            fontName="Courier", backColor=SLATE_LT, spaceAfter=4,
            leftIndent=8, rightIndent=8, spaceBefore=2),
        "bullet": ParagraphStyle("bullet",
            fontSize=9.5, leading=14, textColor=NAVY,
            fontName="Helvetica", spaceAfter=2,
            leftIndent=14, bulletIndent=4),
        "qa_q": ParagraphStyle("qa_q",
            fontSize=10, leading=14, textColor=BLUE,
            fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=2),
        "qa_a": ParagraphStyle("qa_a",
            fontSize=9.5, leading=14, textColor=NAVY,
            fontName="Helvetica", spaceAfter=4, leftIndent=10,
            alignment=TA_JUSTIFY),
        "caption": ParagraphStyle("caption",
            fontSize=8, leading=11, textColor=SLATE,
            fontName="Helvetica-Oblique", spaceAfter=2),
        "footer": ParagraphStyle("footer",
            fontSize=7.5, textColor=SLATE,
            fontName="Helvetica", alignment=TA_CENTER),
    }


def hr():
    return HRFlowable(width="100%", thickness=0.5, color=RULE, spaceAfter=6, spaceBefore=4)


def kv_table(rows, col_w=None):
    """Two-column key-value table."""
    col_w = col_w or [5.5*cm, 11.5*cm]
    t = Table(rows, colWidths=col_w)
    t.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (0,-1), SLATE_LT),
        ("BACKGROUND",  (1,0), (1,-1), WHITE),
        ("TEXTCOLOR",   (0,0), (0,-1), SLATE),
        ("TEXTCOLOR",   (1,0), (1,-1), NAVY),
        ("FONTNAME",    (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME",    (1,0), (1,-1), "Helvetica"),
        ("FONTSIZE",    (0,0), (-1,-1), 9),
        ("LEADING",     (0,0), (-1,-1), 13),
        ("GRID",        (0,0), (-1,-1), 0.4, RULE),
        ("LEFTPADDING", (0,0), (-1,-1), 7),
        ("RIGHTPADDING",(0,0), (-1,-1), 7),
        ("TOPPADDING",  (0,0), (-1,-1), 4),
        ("BOTTOMPADDING",(0,0),(-1,-1),4),
        ("VALIGN",      (0,0), (-1,-1), "TOP"),
    ]))
    return t


def header_band(title, subtitle=None, bg=BLUE):
    rows = [[Paragraph(f'<font color="white"><b>{title}</b></font>',
                       ParagraphStyle("hb", fontSize=11, leading=14,
                                      fontName="Helvetica-Bold", textColor=WHITE))]]
    if subtitle:
        rows.append([Paragraph(f'<font color="#bfdbfe">{subtitle}</font>',
                               ParagraphStyle("hs", fontSize=8.5, leading=12,
                                              fontName="Helvetica", textColor=colors.HexColor("#bfdbfe")))])
    t = Table(rows, colWidths=[17*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,-1), bg),
        ("LEFTPADDING",  (0,0), (-1,-1), 10),
        ("RIGHTPADDING", (0,0), (-1,-1), 10),
        ("TOPPADDING",   (0,0), (0,0), 8),
        ("BOTTOMPADDING",(0,-1),(-1,-1), 8),
        ("TOPPADDING",   (0,1), (-1,-1), 2),
    ]))
    return t


def bullets(items, s):
    return [Paragraph(f"• {item}", s["bullet"]) for item in items]


def build_pdf(output_path: str):
    s = styles()
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=2.2*cm, rightMargin=2.2*cm,
        topMargin=2.2*cm, bottomMargin=2.0*cm,
        title="Brain Tumour Segmentation – Interview Preparation Guide",
        author="Brain Tumour Segmentation Research Platform",
    )

    def on_page(canvas, doc):
        w, h = A4
        # top rule
        canvas.saveState()
        canvas.setStrokeColor(BLUE)
        canvas.setLineWidth(1.2)
        canvas.line(doc.leftMargin, h - doc.topMargin + 4*mm,
                    w - doc.rightMargin, h - doc.topMargin + 4*mm)
        # header text
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(BLUE)
        canvas.drawRightString(w - doc.rightMargin, h - doc.topMargin + 7*mm,
                               "Brain Tumour Segmentation — Interview Preparation Guide")
        # footer rule
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.4)
        canvas.line(doc.leftMargin, doc.bottomMargin - 5*mm,
                    w - doc.rightMargin, doc.bottomMargin - 5*mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(SLATE)
        canvas.drawCentredString(w/2, doc.bottomMargin - 9*mm, f"Page {doc.page}")
        canvas.drawString(doc.leftMargin, doc.bottomMargin - 9*mm,
                          "Research & Educational Use Only")
        canvas.restoreState()

    story = []

    # ── COVER ──────────────────────────────────────────────────────────────
    cover_bg = colors.HexColor("#0f172a")
    cover = Table(
        [[Paragraph("Brain Tumour Segmentation", s["cover_title"])],
         [Paragraph("AI Research Platform — Interview Preparation Guide", s["cover_sub"])],
         [Spacer(1, 6)],
         [Paragraph("Attention U-Net · FastAPI · React · PyTorch · Render", s["cover_sub"])],
         [Spacer(1, 10)],
         [Paragraph(f"Generated {datetime.utcnow().strftime('%d %B %Y')}", s["cover_date"])],
        ],
        colWidths=[17*cm],
    )
    cover.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,-1), cover_bg),
        ("LEFTPADDING",  (0,0), (-1,-1), 20),
        ("RIGHTPADDING", (0,0), (-1,-1), 20),
        ("TOPPADDING",   (0,0), (0,0), 36),
        ("BOTTOMPADDING",(0,-1),(-1,-1), 36),
        ("TOPPADDING",   (0,1), (-1,-1), 6),
        ("BOTTOMPADDING",(0,0), (-1,-2), 6),
    ]))
    story.append(cover)
    story.append(Spacer(1, 20))

    # ── SECTION 1: PROJECT OVERVIEW ────────────────────────────────────────
    story.append(header_band("1. What is this Project?"))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "An end-to-end AI research platform for brain tumour segmentation from MRI scans. "
        "A user uploads an MRI image, the system runs deep learning inference using an Attention U-Net, "
        "and returns a binary segmentation mask, probability heatmap, colour overlay, quantitative metrics, "
        "and a downloadable PDF research report. It is a complete full-stack application.",
        s["body"]))

    story.append(Paragraph("Technology Stack", s["h2"]))
    story.append(kv_table([
        ["Deep Learning",   "PyTorch 2.x · Attention U-Net · 31.5M parameters"],
        ["Backend API",     "FastAPI · Uvicorn · Python 3.10 · Pydantic v2"],
        ["Frontend",        "React 18 · Vite · Tailwind CSS · Axios"],
        ["PDF Reports",     "ReportLab (A4 multi-section radiology-style)"],
        ["Deployment",      "Render.com (free tier) · Docker · docker-compose"],
        ["Configuration",   "YAML-driven (configs/config.yaml) + .env override"],
        ["Image Formats",   "PNG, JPG, TIFF, NIfTI (.nii / .nii.gz)"],
    ]))
    story.append(Spacer(1, 8))

    # ── SECTION 2: MODEL ARCHITECTURE ─────────────────────────────────────
    story.append(hr())
    story.append(header_band("2. Model Architecture — Attention U-Net",
                              "Oktay et al., 2018 — 'Attention U-Net: Learning Where to Look'"))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Standard U-Net", s["h2"]))
    story.append(Paragraph(
        "An encoder-decoder CNN. The encoder progressively downsamples the MRI image through "
        "convolutional blocks, extracting increasingly abstract features. The decoder upsamples "
        "back to the original resolution. Skip connections carry fine-grained spatial detail "
        "from each encoder level directly to the corresponding decoder level, allowing the "
        "network to localise boundaries precisely.",
        s["body"]))

    story.append(Paragraph("Attention Gate — the key addition", s["h2"]))
    story.append(Paragraph(
        "An Attention Gate is inserted on every skip connection. It learns to spatially weight "
        "feature maps before they reach the decoder — suppressing irrelevant background "
        "activations and amplifying tumour-region features. This is critical in medical imaging "
        "because tumours occupy only 1–5% of the image (severe class imbalance). Without "
        "attention, skip connections carry too much background noise into the decoder.",
        s["body"]))
    story.append(Paragraph(
        "Formula: α = σ(W_g · g + W_x · x + b)  then  x̂ = α ⊙ x",
        s["code"]))
    story.append(Paragraph(
        "Where g = gating signal from decoder, x = encoder skip feature, "
        "σ = sigmoid producing per-spatial-position weights in [0, 1].",
        s["caption"]))

    story.append(Paragraph("Architecture Configuration (from config.yaml)", s["h2"]))
    story.append(kv_table([
        ["Input channels",    "1  (grayscale MRI)"],
        ["Base filters",      "64  →  feature maps: 64 → 128 → 256 → 512 → 1024"],
        ["Depth",             "4  encoder levels + bottleneck"],
        ["Output classes",    "1  (binary: tumour / background)"],
        ["Output activation", "Sigmoid → probability map [0, 1]"],
        ["Dropout",           "Dropout2d, rate=0.3 (each encoder block)"],
        ["Normalisation",     "BatchNorm after every Conv layer"],
        ["Upsampling",        "Transposed Conv (learnable, not bilinear)"],
        ["Parameters",        "~31.5 million"],
    ]))
    story.append(Spacer(1, 8))

    # ── SECTION 3: TRAINING ────────────────────────────────────────────────
    story.append(hr())
    story.append(header_band("3. Training Pipeline"))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Loss Function — Composite", s["h2"]))
    story.append(Paragraph(
        "Loss = 0.5 × DiceLoss + 0.3 × BCE + 0.2 × FocalLoss",
        s["code"]))
    story.append(kv_table([
        ["Dice Loss (0.5)",   "Directly optimises mask overlap — robust to class imbalance. "
                              "1 − (2·TP) / (2·TP + FP + FN)"],
        ["BCE Loss (0.3)",    "Per-pixel binary cross-entropy — provides gradient at every location"],
        ["Focal Loss (0.2)",  "Down-weights easy true-negative pixels (vast majority), "
                              "forces learning on hard tumour boundary pixels. α=0.25, γ=2.0"],
    ]))

    story.append(Paragraph("Optimisation", s["h2"]))
    story.append(kv_table([
        ["Optimizer",    "AdamW — lr=1e-4, weight_decay=1e-5"],
        ["Scheduler",    "Cosine annealing with 5-epoch linear warmup"],
        ["Early stopping", "Patience=20 epochs, monitors val_dice (higher = better)"],
        ["Mixed precision", "AMP fp16 (faster on GPU, lower memory)"],
        ["Gradient clip",  "Max norm = 1.0 (prevents exploding gradients)"],
    ]))

    story.append(Paragraph("Data Augmentation (training only)", s["h2"]))
    story.append(Paragraph("All transforms applied consistently to both image and mask:", s["body"]))
    for item in [
        "Horizontal / vertical flips (p=0.5 each)",
        "Random rotation ±15°",
        "Elastic deformation (α=120, σ=12) — simulates tissue deformation",
        "Random brightness/contrast jitter (±20%)",
        "Gaussian noise injection (σ=0.02)",
        "Random Gamma adjustment [80, 120]",
        "Coarse dropout / cutout (up to 8 holes, 16×16 px)",
    ]:
        story.append(Paragraph(f"• {item}", s["bullet"]))
    story.append(Spacer(1, 8))

    # ── SECTION 4: INFERENCE PIPELINE ─────────────────────────────────────
    story.append(hr())
    story.append(header_band("4. Inference Pipeline — Step by Step"))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "When a user uploads an MRI image, the following happens inside inference/engine.py:",
        s["body"]))

    steps = [
        ("Step 1 — Load & Decode",
         "Accepts PNG, JPG, TIFF or NIfTI. For NIfTI volumes, nibabel loads the file "
         "and extracts the middle axial slice (index = shape[2] // 2)."),
        ("Step 2 — Preprocessing (data/preprocessing.py)",
         "Resize to 256×256 px · Convert to single-channel grayscale · "
         "Z-score normalise (subtract mean, divide by std) · "
         "Gaussian denoise (σ=1.0) · Clip to [0, 1] · "
         "Output: float32 tensor shape (1, 256, 256)"),
        ("Step 3 — Forward Pass",
         "model.eval() + torch.no_grad() → logits shape (1, 1, 256, 256). "
         "torch.sigmoid() converts logits to probability map [0,1]. "
         "Single pass only (TTA and MC-Dropout disabled in production)."),
        ("Step 4 — Thresholding",
         "prob_map ≥ 0.5 → binary mask {0, 1} uint8. "
         "Count tumour pixels and express as percentage of total."),
        ("Step 5 — Overlay",
         "Normalise MRI to [0,255] uint8 → apply JET colormap to mask → "
         "alpha-blend onto MRI at α=0.45. Returns (256,256,3) RGB array."),
        ("Step 6 — Confidence Score",
         "Mean predicted probability inside the segmented region. "
         "Values < 0.6 flagged as uncertain."),
        ("Step 7 — Metrics (optional)",
         "If a ground-truth mask is uploaded: compute Dice, IoU, Precision, "
         "Recall, F1, Sensitivity, Specificity, Hausdorff distance (95th pct)."),
        ("Step 8 — Encode & Return",
         "All output arrays (mask, overlay, heatmap) base64-encoded as PNG data-URIs "
         "and returned as a single JSON response."),
    ]
    for title, detail in steps:
        story.append(KeepTogether([
            Paragraph(title, s["h3"]),
            Paragraph(detail, s["body"]),
        ]))
    story.append(Spacer(1, 8))

    # ── SECTION 5: BACKEND API ─────────────────────────────────────────────
    story.append(hr())
    story.append(header_band("5. Backend API — FastAPI"))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Startup Sequence (backend/app/main.py)", s["h2"]))
    for item in [
        "Read settings from configs/config.yaml + environment variables / .env",
        "Create output directories (outputs/temp, outputs/logs)",
        "Load SegmentationEngine.from_config() → model weights into RAM",
        "Register engine via set_engine() as global singleton (engine_state.py)",
        "Add CORSMiddleware with explicit allowed origins",
        "Register all API routes at prefix /api/v1",
        "Yield — server accepts requests",
    ]:
        story.append(Paragraph(f"• {item}", s["bullet"]))

    story.append(Paragraph("Key Endpoints", s["h2"]))
    endpoint_rows = [
        [Paragraph("<b>Endpoint</b>", s["body_bold"]),
         Paragraph("<b>Method</b>", s["body_bold"]),
         Paragraph("<b>Purpose</b>", s["body_bold"])],
        ["/api/v1/health",       "GET",    "Liveness + model readiness (503 if engine not loaded)"],
        ["/api/v1/predict",      "POST",   "Main inference: upload MRI → full prediction result JSON"],
        ["/api/v1/segment",      "POST",   "Returns raw PNG binary mask bytes"],
        ["/api/v1/report/pdf",   "POST",   "Generate A4 PDF from prediction result"],
        ["/api/v1/history",      "GET",    "Paginated prediction history"],
        ["/api/v1/metrics",      "GET",    "Aggregate stats (total, detection rate, avg confidence)"],
        ["/api/v1/history/{id}", "DELETE", "Clear all history records"],
    ]
    t = Table(endpoint_rows, colWidths=[5.5*cm, 2.5*cm, 9*cm])
    t.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0), BLUE),
        ("TEXTCOLOR",   (0,0), (-1,0), WHITE),
        ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
        ("BACKGROUND",  (0,1), (-1,-1), WHITE),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [WHITE, SLATE_LT]),
        ("FONTNAME",    (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE",    (0,0), (-1,-1), 8.5),
        ("LEADING",     (0,0), (-1,-1), 12),
        ("GRID",        (0,0), (-1,-1), 0.4, RULE),
        ("LEFTPADDING", (0,0), (-1,-1), 7),
        ("TOPPADDING",  (0,0), (-1,-1), 4),
        ("BOTTOMPADDING",(0,0),(-1,-1), 4),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(t)

    story.append(Paragraph("/predict Request Flow", s["h2"]))
    story.append(Paragraph(
        "Client sends multipart/form-data with field 'file' (image) and optional "
        "'study_meta' (JSON string with patient details). The backend: validates file "
        "extension and size (≤ 50 MB) → decodes bytes to numpy array → runs engine → "
        "encodes outputs to base64 → saves to history file → returns full JSON result.",
        s["body"]))
    story.append(Spacer(1, 8))

    # ── SECTION 6: FRONTEND ────────────────────────────────────────────────
    story.append(hr())
    story.append(header_band("6. Frontend — React + Vite + Tailwind"))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Component Hierarchy", s["h2"]))
    story.append(Paragraph(
        "App (React Router) → Layout (navbar/footer) → "
        "LandingPage | AnalyzePage | HistoryPage",
        s["code"]))
    story.append(Paragraph("AnalyzePage contains a 3-step stepper:", s["body"]))
    story.append(kv_table([
        ["Step 1 — PatientForm",   "Collects Patient ID, Name, Age, Gender, Modality, "
                                   "Scan Date, Hospital, Referring Doctor, Clinical Notes. "
                                   "Validates required fields. Generates a Study ID (NSS-YYYYMMDD-NNNN)."],
        ["Step 2 — UploadStep",    "Drag-and-drop zone (react-dropzone). Accepts PNG/JPG/TIFF/NIfTI "
                                   "up to 50 MB. Shows file preview and metadata. Optional GT mask upload."],
        ["Step 3 — AnalysisPipeline", "Animated 6-stage progress pipeline while awaiting response. "
                                      "Transitions to ResultDashboard on completion."],
    ]))

    story.append(Paragraph("usePrediction Hook — State Machine", s["h2"]))
    story.append(Paragraph(
        "Central hook managing the entire predict → report workflow with 6 explicit stages:",
        s["body"]))
    for item in [
        "Calls wakeBackend() ping first — absorbs Render free-tier cold-start latency",
        "Sends multipart POST with 8-minute timeout (CPU inference is slow)",
        "Animates stage transitions (Upload, Preprocess, Inference, Segment, Quantitative) while waiting",
        "On response: marks all backend stages done, triggers Stage 6 (PDF report generation)",
        "Exposes result, pdfBlob, stages, error, overallProgress to UI components",
    ]:
        story.append(Paragraph(f"• {item}", s["bullet"]))
    story.append(Spacer(1, 8))

    # ── SECTION 7: EVALUATION METRICS ─────────────────────────────────────
    story.append(hr())
    story.append(header_band("7. Evaluation Metrics — What They Mean"))
    story.append(Spacer(1, 6))

    story.append(kv_table([
        ["Dice Coefficient",
         "Primary metric. Measures overlap: 2·TP / (2·TP + FP + FN). "
         "Range [0, 1]. Higher = better overlap. Standard for medical segmentation."],
        ["IoU (Jaccard Index)",
         "Stricter than Dice: TP / (TP + FP + FN). "
         "Always lower than Dice for the same prediction."],
        ["Precision",
         "Of all pixels predicted as tumour, how many are actually tumour. "
         "TP / (TP + FP). High precision = few false positives."],
        ["Recall / Sensitivity",
         "Of all actual tumour pixels, how many were found. "
         "TP / (TP + FN). Critical — missing tumour (FN) is clinically dangerous."],
        ["Specificity",
         "Of all non-tumour pixels, how many were correctly excluded. "
         "TN / (TN + FP). Important for not over-reporting."],
        ["F1 Score",
         "Harmonic mean of Precision and Recall. For binary segmentation, F1 = Dice."],
        ["Hausdorff Distance (95th pct)",
         "Maximum boundary error between predicted and true contours "
         "(95th percentile, not absolute max to ignore outliers). "
         "Measured in pixels. Lower = better boundary agreement."],
    ]))
    story.append(Spacer(1, 8))

    # ── SECTION 8: DEPLOYMENT ─────────────────────────────────────────────
    story.append(hr())
    story.append(header_band("8. Deployment Architecture"))
    story.append(Spacer(1, 6))

    story.append(kv_table([
        ["Frontend URL",   "https://brain-tumor-segmentation-1-savp.onrender.com"],
        ["Backend URL",    "https://brain-tumor-segmentation-xsad.onrender.com"],
        ["Frontend build", "npm run build (Vite → static dist/) served by Render CDN"],
        ["Backend build",  "pip install -r requirements-prod.txt (CPU-only PyTorch)"],
        ["Backend start",  "python backend/run.py --host 0.0.0.0 --port $PORT"],
        ["Health check",   "GET /health → 200 when model loaded, 503 when not ready"],
        ["CORS",           "Explicit allow_origins with Render frontend URL + localhost"],
        ["Docker",         "Dockerfile.frontend (nginx SPA) + Dockerfile.backend + docker-compose.yml"],
    ]))

    story.append(Paragraph("Production Optimisations for Render Free Tier (512 MB RAM)", s["h2"]))
    for item in [
        "CPU-only PyTorch build — saves ~800 MB vs default CUDA build",
        "TTA disabled — single forward pass instead of 3 (flip augmentations)",
        "MC-Dropout disabled — 1 pass instead of 20 stochastic passes",
        "base_filters=16 on Render (16→32→64→128→256) — ~25 MB peak RAM vs ~500 MB at 64 filters",
        "requirements-prod.txt excludes tensorboard, albumentations, matplotlib, pandas, pytest",
        "Fault-tolerant startup — server stays up even if model fails; returns 503 on /predict",
    ]:
        story.append(Paragraph(f"• {item}", s["bullet"]))
    story.append(Spacer(1, 8))

    # ── SECTION 9: INTERVIEW Q&A ───────────────────────────────────────────
    story.append(hr())
    story.append(header_band("9. Interview Questions & Answers", bg=colors.HexColor("#1e3a5f")))
    story.append(Spacer(1, 6))

    qa_pairs = [
        ("Q: Why Attention U-Net over standard U-Net?",
         "Attention gates suppress irrelevant background activations on skip connections, "
         "focusing the decoder on tumour-relevant features. Especially valuable when tumour "
         "area is <5% of the image — standard skip connections carry too much background "
         "noise. The gates are lightweight (just two 1×1 convolutions) so they add minimal "
         "computational cost."),

        ("Q: Why composite loss (Dice + BCE + Focal)?",
         "Dice alone optimises global overlap but doesn't give per-pixel gradient at every "
         "location. BCE handles per-pixel signal everywhere. Focal loss reduces gradient "
         "contribution from easy true-negative pixels (vast majority of image is background), "
         "preventing the model from learning to 'predict nothing' and achieving low loss."),

        ("Q: What is TTA and why is it disabled in production?",
         "Test-Time Augmentation runs inference on flipped versions of the image and averages "
         "probabilities — improves robustness and reduces single-pass noise. Disabled in production "
         "because Render free tier has 512 MB RAM and TTA requires 3 forward passes, tripling "
         "memory and time. Enabled for research/training evaluation."),

        ("Q: What is MC-Dropout and why does it estimate uncertainty?",
         "Monte Carlo Dropout keeps dropout layers active during inference and runs N forward "
         "passes. Each pass produces a slightly different probability map. The variance across "
         "passes gives a per-pixel uncertainty estimate — high variance means the model is "
         "unsure. This is a Bayesian approximation. Clinically important: low-confidence "
         "regions are explicitly flagged for radiologist attention."),

        ("Q: How does the system handle NIfTI volumetric MRI?",
         "The preprocessor detects .nii / .nii.gz extension, loads with nibabel, and extracts "
         "the middle axial slice (index = shape[2] // 2). This enables 3D MRI input without "
         "requiring a 3D model — practical for a research demo, though a full 3D model would "
         "be needed for clinical-grade volumetric analysis."),

        ("Q: Why FastAPI over Flask or Django?",
         "FastAPI provides: automatic OpenAPI docs (Swagger UI at /docs), native async support "
         "(non-blocking file I/O), Pydantic validation on request/response bodies with detailed "
         "error messages, and type safety throughout. Flask requires manual validation; Django "
         "is heavyweight for a pure API service."),

        ("Q: How do you handle class imbalance in the data?",
         "Three complementary approaches: (1) Dice loss directly optimises overlap, unaffected "
         "by majority class size. (2) Focal loss down-weights easy negatives. "
         "(3) Data augmentation (oversampling_factor=2) repeats minority-class samples. "
         "Together these prevent the model from collapsing to 'predict nothing'."),

        ("Q: What is the full data flow from browser click to result?",
         "User clicks Start Analysis → React calls POST /api/v1/predict with multipart form → "
         "FastAPI validates file → preprocessor resizes/normalises to (1,256,256) tensor → "
         "Attention U-Net forward pass → sigmoid → threshold at 0.5 → overlay generation → "
         "metrics computation → base64 encode → JSON response → React renders images → "
         "PDF generated by ReportLab on /report/pdf → downloaded as blob."),

        ("Q: What would you improve given more time/resources?",
         "1) Train a full 3D U-Net on volumetric BraTS dataset for real clinical utility. "
         "2) Add multi-class segmentation (oedema, enhancing tumour, necrotic core). "
         "3) Use a GPU deployment (Render paid tier or AWS) for sub-second inference. "
         "4) Add DICOM support (the standard clinical format). "
         "5) Implement proper patient data encryption and audit logs for HIPAA compliance."),
    ]

    for q, a in qa_pairs:
        story.append(KeepTogether([
            Paragraph(q, s["qa_q"]),
            Paragraph(a, s["qa_a"]),
        ]))

    story.append(Spacer(1, 12))
    story.append(hr())
    story.append(Paragraph(
        "This document is a research and educational resource. "
        "The system is NOT a medical device and results must be reviewed by a qualified radiologist.",
        s["footer"]))

    # ── BUILD ───────────────────────────────────────────────────────────────
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"PDF written to: {output_path}")


if __name__ == "__main__":
    out = str(pathlib.Path(__file__).parent / "Brain_Tumour_Segmentation_Interview_Guide.pdf")
    build_pdf(out)
