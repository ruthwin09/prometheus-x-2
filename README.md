# 🍃 PROMETHEUS-X: Open-Set Industrial Anomaly Detection

> *Photo &rarr; Quick Check &rarr; Closer Look &rarr; A Person Decides. Trained Strictly on Normal Images Only.*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

---

## 📌 Problem Statement & Core Challenge

In real-world manufacturing environments, defects are rare, unpredictable, and constantly evolving. Traditional supervised classifiers fail because novel failure modes (sub-surface fractures, chemical contamination, foreign debris, micro-scratches) were **never represented in training data**.

**PROMETHEUS-X** implements an open-set industrial anomaly detection system that learns exclusively from nominal manufacturing patterns. It localizes defects down to pixel level, calibrates severity, resolves false alarms via a second high-resolution verifier, detects production distribution shift, and incorporates human-in-the-loop decision auditing.

```
       [ Normal Parts Only ]
                 │
                 ▼
       ┌───────────────────┐
       │ Memory Bank Setup │
       └─────────┬─────────┘
                 │
┌────────────────┴───────────────────────────────────────────────────────┐
│                    PROMETHEUS-X PRODUCTION PIPELINE                    │
│                                                                        │
│   Conveyor Stream          Stage 1: Fast Check     Stage 2: Verifier   │
│   ┌─────────────┐          ┌─────────────────┐     ┌─────────────────┐ │
│   │ Image Feed  │ ───────► │ WideResNet-50   │ ──► │ DINOv2 High-Res │ │
│   │  (Conveyor) │          │ PatchCore       │     │ Vision Verifier │ │
│   └─────────────┘          └────────┬────────┘     └────────┬────────┘ │
│                                     │                       │          │
│                                [Pass / OK]             [3 Verdicts]    │
│                                     │                       │          │
│                                     ▼                       ▼          │
│                              Released to Line      ┌─────────────────┐ │
│                                                    │ Human Review    │ │
│                                                    │ Queue & Audit   │ │
│                                                    └─────────────────┘ │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🏗️ Multi-Stage Pipeline Architecture

| Pipeline Stage | Model Backbone | Resolution | Primary Role & Deliverables |
|---|---|---|---|
| **Stage 1: Fast Detector** | Pretrained `WideResNet-50` (Layers 2 + 3) | 224 × 224 | Sub-second anomaly scoring, pixel localization heatmap, dynamic threshold from held-out normal images, severity grading (`Minor`, `Moderate`, `Critical`). |
| **Stage 2: Verifier Model** | Pretrained `DINOv2` (`vit_small_patch14_dinov2`) | High-Res (336 × 336) | Deep patch token comparison. Returns tri-verdict: **Confirmed defect**, **Uncertain**, or **Cleared (false alarm)** + VLM text explanation. |
| **VLM Explainer** | Edge Diagnostic Engine / Vision-Language Model | Native | Analyzes aspect ratios, contour geometry, and chromatic shifts to classify morphology (abrasive scratch, oil stain, edge chip, indentation). |
| **Distribution Shift** | Production Embedding Drift Detector | Stream | Computes embedding distance between baseline normal data and active conveyor stream to catch lighting drift, camera tilt, or sensor degradation. |
| **Human Review & Audit** | Streamlit Interactive Queue | UI | Priority-sorted queue (**Confirmed &rarr; Uncertain &rarr; Cleared**) with Accept / Reject controls and immutable audit logging. |

---

## 🌟 Key Features

1. **Zero-Defect Unsupervised Training**:
   - Fitted strictly on normal images (`train/good/`).
   - Learns nominal structural topology and detects completely unknown abnormalities.
2. **Dual-Model Anomaly Heatmaps**:
   - Stage 1 generates Jet anomaly heatmaps showing coarse defect regions.
   - Stage 2 DINOv2 extracts fine-grained vision transformer patch tokens for high-resolution verification.
3. **Animated Conveyor Stream**:
   - Stream images sequentially with adjustable speed (0.1s – 2.0s per item).
   - Real-time laser scan-line sweep animation over active specimens.
   - Live visual cues: **Green for Pass**, **Amber for Flagged**.
4. **Live Operational Telemetry & Ground-Truth Verification**:
   - When folder names follow standard dataset conventions (containing `"good"`):
     - **Defects Caught** (True Positives)
     - **Missed Defects** (False Negatives)
     - **False Alarms** (False Positives)
     - **Correct Passes** (True Negatives)
     - Accuracy, Precision, Recall, and F1-score telemetry.
5. **Calibrated Severity Telemetry**:
   - Categorizes anomalies into **Minor**, **Moderate**, and **Critical** based on score margin and defect surface area percentage.
6. **Immutable Audit Logging**:
   - Logs operator decisions (Accept / Reject) with timestamps, model scores, and reviewer notes to `results/review_audit_log.json` and `.csv`.

---

## 📁 Dataset Support

PROMETHEUS-X natively supports:
- **MVTec AD** (`category/train/good/`, `category/test/good/`, `category/test/defect/`)
- **VisA (Visual Anomaly)** dataset
- **Custom Production Images** (`normal images path` and `images to inspect path`)
- **Built-in Synthetic Washer Dataset**: Out-of-the-box dataset with realistic nominal washers and defect types (scratches, oil stains, edge fractures, gouges).

Dataset folder structure:
```text
sample_washer_dataset/
├── train/
│   └── good/            # 15 nominal metallic washer samples (training reference)
└── test/
    ├── good/            # 5 nominal samples (validation)
    └── defect/          # 5 anomalous samples (scratches, stains, chips, gouges)
```

---

## 🚀 Quickstart & Installation

### 1. Clone Repository & Setup Environment
```bash
git clone https://github.com/ruthwin09/prometheus-x-2.git
cd prometheus-x-2

# Create virtual environment
python -m venv .venv

# Activate environment (Windows)
.venv\Scripts\activate
# Activate environment (Linux / macOS)
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Sample Dataset (Optional)
```bash
python generate_sample_dataset.py
```

### 4. Launch Application
```bash
streamlit run app.py
```
Open your browser at:
```
http://localhost:8501
```

---

## 🖥️ Operational Workflow

1. **Fit Models**: In the sidebar, select your normal images directory and click **"🚀 Fit Models on Normal Images"**. This fits both WideResNet-50 and DINOv2 memory banks and calibrates the detection threshold on held-out samples.
2. **Stream Conveyor**: Under **"🔄 Animated Conveyor Stream"**, click **"▶ Start Stream"**. Items are fed through the scanning station.
3. **Monitor Live Telemetry**: Watch real-time pass/flag indicators, defect counts, and ground-truth metrics.
4. **Review Flagged Items**: Navigate to **"👤 Human Review Queue"** where items are prioritized:
   - **Confirmed Defect**: Strong dual-model consensus.
   - **Uncertain**: Score near boundary requiring human review.
   - **Cleared**: False alarm resolved by DINOv2 high-resolution analysis.
5. **Decide & Audit**: Click **"Accept Component"** or **"Reject Component"** to record the action into the audit log. Export anytime as CSV or JSON.

---

## 📜 Audit Trail & Compliance

All human-in-the-loop decisions are automatically recorded:
- File paths: `results/review_audit_log.json` and `results/review_audit_log.csv`
- Records include: Timestamp, Component ID, Stage 1 Score & Severity, Stage 2 Verdict & Score, Human Operator Decision, Reviewer Notes.

---

## 📄 License

Licensed under the Apache License 2.0.
