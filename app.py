"""
PROMETHEUS-X Prototype 1: Open-Set Industrial Anomaly Detection
Clean Green & White Theme 🌿⚪
End-to-end dataset analysis:
- Upload a single .zip file containing Common (Normal) and Anomaly (Defect) images
- 1-Click: Extracts, trains PatchCore on common parts, evaluates all images, and detects anomalies
- Comprehensive batch analysis table, severity telemetry, and side-by-side Jet heatmap + red bounding box localization
"""

import os
import sys
import tempfile
import zipfile
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "prometheus_x_matplotlib")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import cv2
import numpy as np
import torch
from PIL import Image
import gradio as gr

from anomalib.engine import Engine
from anomalib.models import Patchcore
from anomalib.data import Folder

# Global Pipeline State
class PrometheusXState:
    def __init__(self):
        self.dataset_root: Optional[str] = None
        self.trained_model: Optional[Patchcore] = None
        self.engine: Optional[Engine] = None
        self.train_good_count: int = 0
        self.is_trained: bool = False
        self.batch_results: Dict[str, Dict[str, Any]] = {}
        self.threshold: float = 0.5

STATE = PrometheusXState()


# ==========================================
# Diagnostic & Defect Reasoning Functions
# ==========================================
def analyze_defect_reasoning(
    image_bgr: np.ndarray,
    anomaly_map_norm: np.ndarray,
    anomaly_score: float,
    threshold: float = 0.5
) -> Dict[str, Any]:
    h, w = anomaly_map_norm.shape
    total_pixels = h * w
    
    defect_mask = (anomaly_map_norm >= 0.5).astype(np.uint8) * 255
    defect_pixels = int(np.sum(defect_mask > 0))
    defect_area_pct = round((defect_pixels / total_pixels) * 100, 2)
    
    if anomaly_score >= threshold:
        confidence = min(99.9, 50.0 + (anomaly_score - threshold) / (1.0 - threshold + 1e-6) * 50.0)
        prediction = "Anomaly Detected"
        verdict_badge = "defect"
    else:
        confidence = max(50.0, 100.0 - (anomaly_score / (threshold + 1e-6)) * 50.0)
        prediction = "Common (Normal)"
        verdict_badge = "normal"
        
    confidence = round(float(confidence), 1)

    contours, _ = cv2.findContours(defect_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bboxes = []
    aspect_ratios = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 10:
            x, y, bw, bh = cv2.boundingRect(cnt)
            bboxes.append((x, y, bw, bh))
            aspect_ratios.append(max(bw, bh) / (min(bw, bh) + 1e-4))
            
    morphology = "Uniform Specimen Surface"
    if verdict_badge == "defect":
        max_aspect = max(aspect_ratios) if aspect_ratios else 1.0
        roi_mask = defect_mask > 0
        if np.any(roi_mask):
            mean_b = np.mean(image_bgr[:, :, 0][roi_mask])
            mean_r = np.mean(image_bgr[:, :, 2][roi_mask])
            is_brownish = (mean_r > mean_b + 12)
        else:
            is_brownish = False

        if is_brownish:
            morphology = "Hydrocarbon / Oil Contamination"
        elif max_aspect > 2.8:
            morphology = "Abrasive Surface Scratch"
        elif defect_area_pct > 4.5:
            morphology = "Structural Edge Fracture / Chip"
        else:
            morphology = "Localized Indentation / Gouge"

    if verdict_badge == "normal":
        severity = "Tier 0: Normal / Nominal (Pass)"
        action = "Release to production batch"
    elif defect_area_pct < 1.0 and anomaly_score < 0.65:
        severity = "Tier 1: Minor Blemish (Low Severity)"
        action = "Accept with monitoring; non-critical"
    elif defect_area_pct < 4.0 or anomaly_score < 0.85:
        severity = "Tier 2: Functional Defect (Medium Severity)"
        action = "Quarantine component; mechanical review"
    else:
        severity = "Tier 3: Critical Structural Defect (High Severity)"
        action = "Immediate automated reject"

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    is_false_positive_risk = False
    if verdict_badge == "defect" and defect_pixels > 0:
        defect_vals = gray[roi_mask]
        if np.mean(defect_vals) > 248 and np.std(defect_vals) < 5:
            is_false_positive_risk = True

    return {
        "prediction": prediction,
        "verdict_badge": verdict_badge,
        "confidence": confidence,
        "defect_area_pct": defect_area_pct,
        "severity": severity,
        "morphology": morphology,
        "action": action,
        "bboxes": bboxes,
        "false_positive_flag": is_false_positive_risk,
        "num_defect_regions": len(bboxes),
    }


def generate_visualizations(
    orig_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    bboxes: List[Tuple[int, int, int, int]],
    severity: str
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = orig_rgb.shape[:2]
    anomaly_resized = cv2.resize(anomaly_map, (w, h), interpolation=cv2.INTER_LINEAR)
    norm_map = (np.clip(anomaly_resized, 0, 1) * 255).astype(np.uint8)
    
    # Jet Colormap overlay
    heatmap = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig_rgb, 0.55, heatmap_rgb, 0.45, 0)
    
    # Red Bounding Box Localization
    annotated = orig_rgb.copy()
    box_color = (220, 38, 38) if ("Critical" in severity or "Tier 2" in severity) else (234, 88, 12)
    
    for (x, y, bw, bh) in bboxes:
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), box_color, 2)
        cv2.putText(
            annotated,
            f"ANOMALY [{x},{y}]",
            (x, max(14, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            box_color,
            1,
            cv2.LINE_AA,
        )
        
    return overlay, annotated


# ==========================================
# Flexible Dataset Extraction & Structuring
# ==========================================
def prepare_dataset_from_zip(zip_path: str) -> Tuple[str, int, int]:
    """
    Extracts any dataset zip containing common (normal) and anomaly (defect) images,
    regardless of folder naming, and arranges it into standardized structure.
    """
    base_dir = os.path.join(tempfile.gettempdir(), "prometheus_x_dataset")
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)
    os.makedirs(base_dir, exist_ok=True)

    raw_extract = os.path.join(base_dir, "raw")
    os.makedirs(raw_extract, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_extract)

    # Scan all extracted image files
    common_files = []
    anomaly_files = []
    image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}

    for root, _, files in os.walk(raw_extract):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in image_exts:
                full_path = os.path.join(root, f)
                lower_path = full_path.lower().replace("\\", "/")
                
                # Check for anomaly / defect indicators in path or filename
                is_anomaly = any(k in lower_path for k in [
                    "anomaly", "anomalies", "defect", "defects", "abnormal", "bad", "scratch", "chip", "flaw", "stain"
                ])
                # Check for common / normal indicators
                is_common = any(k in lower_path for k in [
                    "common", "normal", "good", "clean", "nominal", "train"
                ])

                if is_anomaly and not is_common:
                    anomaly_files.append(full_path)
                elif is_common:
                    common_files.append(full_path)
                else:
                    # Default: if neither, group into common or anomaly
                    common_files.append(full_path)

    if not common_files:
        raise ValueError("Could not find any common/normal reference images in the zip file.")

    # Build standard structured folders
    std_root = os.path.join(base_dir, "standard")
    train_good_dir = os.path.join(std_root, "train", "good")
    test_good_dir = os.path.join(std_root, "test", "good")
    test_defect_dir = os.path.join(std_root, "test", "defect")

    for d in [train_good_dir, test_good_dir, test_defect_dir]:
        os.makedirs(d, exist_ok=True)

    # Distribute common samples: use all for train, and a subset for test
    for i, path in enumerate(common_files):
        fname = f"common_{i+1:03d}_{os.path.basename(path)}"
        shutil.copy(path, os.path.join(train_good_dir, fname))
        if i < max(3, len(common_files) // 3):
            shutil.copy(path, os.path.join(test_good_dir, fname))

    # Distribute anomaly samples to test/defect
    for i, path in enumerate(anomaly_files):
        fname = f"anomaly_{i+1:03d}_{os.path.basename(path)}"
        shutil.copy(path, os.path.join(test_defect_dir, fname))

    return std_root, len(common_files), len(anomaly_files)


# ==========================================
# 1-Click End-to-End Analysis Workflow
# ==========================================
def run_full_pipeline(zip_file_obj, progress=gr.Progress()) -> Tuple[str, List[List[Any]], gr.Dropdown, str]:
    """
    Single unified action:
    1. Extracts uploaded zip file containing common & anomaly images.
    2. Trains PatchCore on common parts.
    3. Runs anomaly detection on the test set.
    4. Returns summary metrics cards, table, and dropdown choices.
    """
    if zip_file_obj is None:
        local_zip = "sample_washer_dataset.zip"
        if not os.path.exists(local_zip):
            return "<div class='banner-alert error'>Error: No dataset uploaded and sample_washer_dataset.zip not found.</div>", [], gr.Dropdown(choices=[]), "Error"
        zip_path = local_zip
    else:
        zip_path = zip_file_obj.name

    try:
        progress(0.1, desc="Step 1/3: Extracting & Indexing Dataset...")
        std_root, num_common, num_anomaly = prepare_dataset_from_zip(zip_path)
        STATE.dataset_root = std_root
        STATE.train_good_count = num_common

        progress(0.3, desc="Step 2/3: Training PatchCore on Common Reference Samples...")
        model = Patchcore(
            backbone="resnet18",
            coreset_sampling_ratio=0.1,
            num_neighbors=9,
        )

        test_good = "test/good" if os.path.exists(os.path.join(std_root, "test", "good")) else None
        test_defect = "test/defect" if os.path.exists(os.path.join(std_root, "test", "defect")) else None

        datamodule = Folder(
            name="industrial_specimen",
            root=std_root,
            normal_dir="train/good",
            normal_test_dir=test_good,
            abnormal_dir=test_defect,
            train_batch_size=8,
            eval_batch_size=8,
            num_workers=0,
        )

        engine = Engine(
            accelerator="cpu",
            devices=1,
            max_epochs=1,
        )

        engine.fit(model=model, datamodule=datamodule)
        STATE.trained_model = model
        STATE.engine = engine
        STATE.is_trained = True

        progress(0.65, desc="Step 3/3: Running Anomaly Detection & Telemetry Reasoning...")
        predictions = engine.predict(model=model, datamodule=datamodule)

        STATE.batch_results.clear()
        table_rows = []
        dropdown_choices = []
        anomaly_count = 0
        normal_count = 0

        for batch in predictions:
            batch_paths = batch.image_path if isinstance(batch.image_path, list) else [batch.image_path]
            batch_scores = batch.pred_score.cpu().numpy() if hasattr(batch.pred_score, "cpu") else batch.pred_score
            batch_maps = batch.anomaly_map.cpu().numpy() if hasattr(batch.anomaly_map, "cpu") else batch.anomaly_map

            for i, img_path in enumerate(batch_paths):
                path_obj = Path(img_path)
                fname = path_obj.name
                gt_label = "Common (Normal)" if "good" in str(path_obj.parent).lower() else "Anomaly (Defect)"
                
                score = float(batch_scores[i])
                amap = batch_maps[i]
                
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
                reasoning = analyze_defect_reasoning(img_bgr, amap_norm, score, threshold=STATE.threshold)

                if reasoning["verdict_badge"] == "defect":
                    anomaly_count += 1
                else:
                    normal_count += 1

                overlay, annotated = generate_visualizations(
                    img_rgb, amap_norm, reasoning["bboxes"], reasoning["severity"]
                )

                STATE.batch_results[fname] = {
                    "path": str(img_path),
                    "original": img_rgb,
                    "heatmap_overlay": overlay,
                    "annotated": annotated,
                    "score": score,
                    "gt_label": gt_label,
                    "reasoning": reasoning,
                }

                table_rows.append([
                    fname,
                    gt_label,
                    reasoning["prediction"],
                    f"{reasoning['confidence']}%",
                    f"{reasoning['defect_area_pct']}%",
                    reasoning["severity"],
                    reasoning["morphology"],
                ])
                dropdown_choices.append(fname)

        total_tested = len(dropdown_choices)

        # Summary Header Cards
        summary_html = f"""
<div class="summary-grid">
    <div class="summary-card">
        <span class="summary-label">TOTAL ANALYZED</span>
        <b class="summary-val">{total_tested}</b>
    </div>
    <div class="summary-card alert">
        <span class="summary-label">ANOMALIES DETECTED</span>
        <b class="summary-val text-red">{anomaly_count}</b>
    </div>
    <div class="summary-card success">
        <span class="summary-label">COMMON / NORMAL PASS</span>
        <b class="summary-val text-green">{normal_count}</b>
    </div>
    <div class="summary-card">
        <span class="summary-label">MODEL ARCHITECTURE</span>
        <b class="summary-val" style="font-size: 1.15rem;">PatchCore ResNet18</b>
    </div>
</div>
"""
        status_msg = f"Analysis complete: {total_tested} images evaluated, {anomaly_count} anomalies detected."
        initial_choice = dropdown_choices[0] if dropdown_choices else None
        return summary_html, table_rows, gr.Dropdown(choices=dropdown_choices, value=initial_choice), status_msg

    except Exception as e:
        err_html = f"<div class='banner-alert error'>Error during analysis: {str(e)}</div>"
        return err_html, [], gr.Dropdown(choices=[]), f"Analysis failed: {str(e)}"


def inspect_single_test_item(selected_filename: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], str]:
    if not selected_filename or selected_filename not in STATE.batch_results:
        return None, None, None, "<div class='info-note'>Select a component specimen from the dropdown to inspect.</div>"

    item = STATE.batch_results[selected_filename]
    r = item["reasoning"]

    badge_class = "badge-pass" if r["verdict_badge"] == "normal" else "badge-defect"
    fp_text = "⚠️ Glare Check Triggered" if r["false_positive_flag"] else "True Material Discontinuity"

    telemetry_html = f"""
<div class="inspect-card">
    <div class="inspect-header">
        <div>
            <span class="sub-label">COMPONENT DIAGNOSTICS</span>
            <h3 class="inspect-title">{selected_filename}</h3>
        </div>
        <div>
            <span class="{badge_class}">{r['prediction']}</span>
        </div>
    </div>
    
    <div class="inspect-stats-grid">
        <div class="inspect-stat-item">
            <span class="inspect-stat-label">CONFIDENCE</span>
            <span class="inspect-stat-val text-green">{r['confidence']}%</span>
        </div>
        <div class="inspect-stat-item">
            <span class="inspect-stat-label">DEFECT AREA</span>
            <span class="inspect-stat-val text-red">{r['defect_area_pct']}%</span>
        </div>
        <div class="inspect-stat-item">
            <span class="inspect-stat-label">DEFECT CLUSTERS</span>
            <span class="inspect-stat-val">{r['num_defect_regions']}</span>
        </div>
        <div class="inspect-stat-item">
            <span class="inspect-stat-label">GROUND TRUTH</span>
            <span class="inspect-stat-val" style="color: #475569; font-size: 1.05rem;">{item['gt_label']}</span>
        </div>
    </div>

    <div class="inspect-detail-box">
        <p><b>🌿 Severity:</b> <span style="color: #047857; font-weight: 700;">{r['severity']}</span></p>
        <p><b>🔍 Pathology / Morphology:</b> {r['morphology']}</p>
        <p><b>⚙️ Recommended Action:</b> {r['action']}</p>
        <p style="margin: 0; color: #64748b; font-size: 0.85rem;"><b>🛡️ Quality Review:</b> {fp_text}</p>
    </div>
</div>
"""
    return item["original"], item["heatmap_overlay"], item["annotated"], telemetry_html


# ==========================================
# Clean Green & White CSS Theme
# ==========================================
GREEN_WHITE_THEME_CSS = """
/* Clean Green & White Modern Palette */
:root {
    color-scheme: light !important;
    --emerald-dark: #064e3b;
    --emerald-primary: #059669;
    --emerald-light: #10b981;
    --mint-bg: #ecfdf5;
    --mint-border: #a7f3d0;
    --pure-white: #ffffff;
    --canvas-bg: #f8fafc;
    --text-main: #0f172a;
    --text-muted: #475569;
    --border-light: #e2e8f0;
}

body, .gradio-container {
    background-color: var(--canvas-bg) !important;
    color: var(--text-main) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
}

/* Header Banner */
.green-white-header {
    background: linear-gradient(135deg, #064e3b 0%, #047857 50%, #059669 100%);
    border-radius: 12px;
    padding: 1.5rem 2rem;
    color: #ffffff;
    box-shadow: 0 4px 16px rgba(5, 150, 105, 0.15);
    margin-bottom: 1.25rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}
.header-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}
.header-logo {
    width: 2.75rem;
    height: 2.75rem;
    border-radius: 50%;
    background: #ffffff;
    color: #047857;
    display: grid;
    place-items: center;
    font-weight: 800;
    font-size: 1.25rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
}
.header-title {
    font-size: 1.75rem;
    font-weight: 800;
    margin: 0;
    color: #ffffff;
    letter-spacing: -0.02em;
}
.header-sub {
    font-size: 0.95rem;
    color: #d1fae5;
    margin: 0.2rem 0 0;
}

/* Summary Grid Cards */
.summary-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 1rem;
    margin: 1.25rem 0;
}
.summary-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.03);
    display: flex;
    flex-direction: column;
}
.summary-card.alert {
    border-left: 4px solid #ef4444;
}
.summary-card.success {
    border-left: 4px solid #10b981;
}
.summary-label {
    font-size: 0.75rem;
    font-weight: 700;
    color: #64748b;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}
.summary-val {
    font-size: 1.85rem;
    font-weight: 800;
    color: #0f172a;
    font-variant-numeric: tabular-nums;
}
.text-red { color: #dc2626 !important; }
.text-green { color: #059669 !important; }

/* Inspect Specimen View */
.inspect-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.5rem;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
}
.inspect-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 0.85rem;
    margin-bottom: 1.15rem;
}
.sub-label {
    font-size: 0.8rem;
    font-weight: 700;
    color: #64748b;
}
.inspect-title {
    margin: 0.2rem 0 0;
    font-size: 1.35rem;
    font-weight: 800;
    color: #0f172a;
}
.badge-pass {
    background: #ecfdf5;
    color: #047857;
    border: 1px solid #a7f3d0;
    font-weight: 800;
    padding: 0.4rem 1.25rem;
    border-radius: 999px;
    font-size: 0.95rem;
}
.badge-defect {
    background: #fef2f2;
    color: #b91c1c;
    border: 1px solid #fecaca;
    font-weight: 800;
    padding: 0.4rem 1.25rem;
    border-radius: 999px;
    font-size: 0.95rem;
}
.inspect-stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.25rem;
}
.inspect-stat-item {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    display: flex;
    flex-direction: column;
}
.inspect-stat-label {
    font-size: 0.75rem;
    font-weight: 700;
    color: #64748b;
}
.inspect-stat-val {
    font-size: 1.5rem;
    font-weight: 800;
    color: #0f172a;
}
.inspect-detail-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 1rem 1.25rem;
    font-size: 0.95rem;
}
.inspect-detail-box p {
    margin: 0 0 0.45rem;
    color: #1e293b;
}

/* Green Buttons */
button.primary, .btn-primary {
    background: #059669 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    padding: 0.65rem 1.5rem !important;
    box-shadow: 0 2px 6px rgba(5, 150, 105, 0.25) !important;
    transition: background-color 0.15s, transform 0.1s !important;
}
button.primary:hover, .btn-primary:hover {
    background: #047857 !important;
    transform: translateY(-1px) !important;
}
button.secondary, .btn-secondary {
    background: #ffffff !important;
    color: #064e3b !important;
    border: 1px solid #a7f3d0 !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
}
button.secondary:hover {
    background: #ecfdf5 !important;
}

/* White Cards for Containers */
.white-box {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
    padding: 1.25rem !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03) !important;
}

.banner-alert {
    padding: 1rem;
    border-radius: 8px;
    font-weight: 600;
    margin: 1rem 0;
}
.banner-alert.error {
    background: #fef2f2;
    color: #b91c1c;
    border: 1px solid #fecaca;
}
"""

BANNER_HTML = """
<div class="green-white-header">
    <div class="header-brand">
        <div class="header-logo">PX</div>
        <div>
            <h1 class="header-title">PROMETHEUS-X</h1>
            <p class="header-sub">Open-Set Industrial Anomaly Detection & Telemetry</p>
        </div>
    </div>
    <div style="display: flex; gap: 0.5rem; flex-wrap: wrap;">
        <span style="background: rgba(255,255,255,0.2); padding: 0.35rem 0.85rem; border-radius: 999px; font-weight: 700; font-size: 0.85rem;">PatchCore (ResNet18)</span>
        <span style="background: rgba(255,255,255,0.2); padding: 0.35rem 0.85rem; border-radius: 999px; font-weight: 700; font-size: 0.85rem;">Lightweight 8 GB CPU</span>
    </div>
</div>
"""


def create_ui():
    soft_theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.emerald,
        secondary_hue=gr.themes.colors.green,
        neutral_hue=gr.themes.colors.slate,
    )

    head_injection = f"<style>{GREEN_WHITE_THEME_CSS}</style>"

    with gr.Blocks(title="PROMETHEUS-X: Industrial Anomaly Detection") as demo:
        gr.HTML(BANNER_HTML)

        # Unified 1-Click Upload & Analysis Card
        with gr.Row(elem_classes=["white-box"]):
            with gr.Column(scale=3):
                gr.Markdown("### 📂 Upload Dataset of Common & Anomaly Images")
                gr.Markdown("Upload a single `.zip` file containing **common** (normal) and **anomaly** (defect) images. The model will train on the common baseline, analyze all parts, and detect any anomalies.")
                dataset_zip_input = gr.File(label="Dataset Archive (.zip)", file_types=[".zip"])
                
                with gr.Row():
                    btn_run_pipeline = gr.Button("🌿 Analyze Dataset & Detect Anomalies", variant="primary", size="lg")
                    btn_run_sample = gr.Button("⚡ Analyze Built-in Sample Dataset (Washers)", variant="secondary", size="lg")

            with gr.Column(scale=2):
                gr.Markdown("### ⚙️ Pipeline Overview")
                gr.Markdown(
                    """
                    1. **Ingestion**: Auto-classifies normal vs anomalous specimens.
                    2. **Stage 2 Training**: Unsupervised `PatchCore` memory bank indexed strictly on common parts.
                    3. **Stage 3 Diagnostics**: Generates pixel-accurate Jet heatmaps, red bounding boxes, and severity classification.
                    """
                )
                pipeline_status = gr.Textbox(label="Status", value="Ready to analyze dataset.", interactive=False)

        # Dynamic Summary Metrics Display
        summary_container = gr.HTML("<div class='info-note' style='padding: 0.75rem 0; color: #64748b;'>Upload a dataset and click analyze to see results.</div>")

        # Tabbed Results & Telemetry View
        with gr.Tabs():
            with gr.Tab("📊 Anomaly Detection Results Table"):
                results_table = gr.Dataframe(
                    headers=["Specimen File", "Specimen Category", "Model Verdict", "Confidence %", "Defect Area %", "Severity Tier", "Defect Diagnosis"],
                    datatype=["str", "str", "str", "str", "str", "str", "str"],
                    interactive=False,
                    label="Complete Inspection Telemetry"
                )

            with gr.Tab("🔍 Side-by-Side Defect Inspector"):
                gr.Markdown("### Inspect Specimen with Jet Anomaly Heatmap and Bounding Box Localization")
                with gr.Row():
                    specimen_selector = gr.Dropdown(label="Select Component Specimen to Inspect", choices=[], interactive=True)
                    btn_inspect_specimen = gr.Button("🔎 Inspect Specimen", variant="secondary")

                with gr.Row():
                    view_orig = gr.Image(label="1. Original Part", interactive=False)
                    view_heat = gr.Image(label="2. Jet Anomaly Heatmap", interactive=False)
                    view_box = gr.Image(label="3. Localized Red Bounding Box", interactive=False)

                detail_telemetry = gr.HTML("<div style='padding: 1rem; color: #64748b;'>Select an item from the dropdown to view its full diagnostic telemetry.</div>")

        # Event Bindings
        btn_run_pipeline.click(
            fn=run_full_pipeline,
            inputs=[dataset_zip_input],
            outputs=[summary_container, results_table, specimen_selector, pipeline_status]
        )

        btn_run_sample.click(
            fn=lambda: run_full_pipeline(None),
            inputs=[],
            outputs=[summary_container, results_table, specimen_selector, pipeline_status]
        )

        specimen_selector.change(
            fn=inspect_single_test_item,
            inputs=[specimen_selector],
            outputs=[view_orig, view_heat, view_box, detail_telemetry]
        )

        btn_inspect_specimen.click(
            fn=inspect_single_test_item,
            inputs=[specimen_selector],
            outputs=[view_orig, view_heat, view_box, detail_telemetry]
        )

    return demo, soft_theme, head_injection


if __name__ == "__main__":
    demo, theme, head = create_ui()
    print("Launching PROMETHEUS-X with Clean Green & White UI on http://127.0.0.1:7860 ...")
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, theme=theme, head=head)
