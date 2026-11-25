# PROMETHEUS-X (Prototype 1)
## Open-Set Industrial Anomaly Detection & Visual Defect Reasoning

PROMETHEUS-X is an industrial vision pipeline designed for open-set visual inspection in manufacturing, fabrication, and assembly environments. Prototype 1 implements zero-shot / few-shot unsupervised anomaly detection with sub-pixel defect localization and severity telemetry, optimized for resource-constrained edge hardware (8 GB RAM CPU execution).

---

## 🏗️ Multi-Stage Pipeline Architecture

| Pipeline Stage | Operational Role | Model / Architecture |
|---|---|---|
| **Stage 1 (Next)** | Continuous Stream & Distribution-Shift Detector | `facebook/dinov2-base` (or `dinov2-small`) |
| **Stage 2 (Current Prototype 1)** | Open-Set Anomaly Detection & Pixel Localization | `PatchCore` (`anomalib`) + `resnet18` backbone (`coreset_sampling_ratio=0.1`) |
| **Stage 3 (Final Stage)** | Visual Defect Reasoning, Severity & False-Positive Review | `Qwen/Qwen2.5-VL-7B-Instruct` (or `microsoft/Florence-2-large` / Edge Heuristic Engine) |

---

## 🌟 Key Features

1. **Strictly Unsupervised Normal Training**:
   - Trains exclusively on `train/good/` normal industrial parts.
   - Requires zero defect samples for training—detects unseen, novel defects (scratches, oil stains, edge chips, cracks).
2. **Sub-Pixel Localization & Heatmap**:
   - Generates high-fidelity **Jet anomaly heatmaps** revealing anomalous intensity gradients.
   - Automatic contour detection and red bounding box bounding around all defective regions.
3. **Calibrated Severity Telemetry & Diagnostics**:
   - **Calibrated Confidence %**: Quantifies embedding deviation from nominal cluster bounds.
   - **Defect Area %**: Percentage of component surface area impacted.
   - **Severity Tiers**:
     - `Tier 0: Normal / Nominal`: Release to production batch.
     - `Tier 1: Minor Blemish (Low Severity)`: Accept with monitoring.
     - `Tier 2: Functional Defect (Medium Severity)`: Quarantine for review.
     - `Tier 3: Critical Structural Defect (High Severity)`: Immediate reject.
   - **Morphology Diagnosis**: Distinguishes abrasive scratches, oil/chemical stains, perimeter edge chips, and gouges.
   - **False-Positive Mitigation**: Disregards uniform specular glare highlights.
4. **Interactive Gradio UI**:
   - Upload any dataset `.zip` or test single components live.
   - Batch test telemetry data table.
   - Side-by-side tri-view: Original Component, Jet Anomaly Heatmap, Red Bounding Box Localization.

---

## 📁 Dataset Specification

The dataset follows standard industrial anomaly detection structure:
```text
sample_washer_dataset/
├── train/
│   └── good/            # 15 nominal metallic washer samples (training reference)
└── test/
    ├── good/            # 5 nominal samples (validation)
    └── defect/          # 5 anomalous samples (scratches, oil stains, chips, gouges)
```

Generate the sample dataset at any time:
```bash
python generate_sample_dataset.py
```

---

## 🚀 Quickstart & Installation

### 1. Setup Virtual Environment
```bash
python -m venv .venv
# On Windows
.venv\Scripts\activate
# On Linux/macOS
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Sample Dataset
```bash
python generate_sample_dataset.py
```

### 4. Launch Application
```bash
python app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:7860
```
