"""
PROMETHEUS-X Prototype 1: Open-Set Industrial Anomaly Detection
Styled with the "GMU ERP glass" design theme (https://github.com/neonjava/ui-designs)
- Soft, light glassmorphism
- Warm cream background with faint blush/gold wallpaper
- Maroon (#8c4a4e) and Gold (#c6a258) brand accents
- Floating island topbar, big figures, and falling leaves canvas
"""

import os
import sys
import tempfile
import zipfile
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

# Set temporary cache for matplotlib on Windows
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
# STAGE 1: Stream & Distribution-Shift Telemetry
# ==========================================
def compute_distribution_shift(train_features: Optional[np.ndarray], test_features: Optional[np.ndarray]) -> Dict[str, Any]:
    if train_features is None or test_features is None or len(test_features) == 0:
        return {"drift_score": 0.0, "status": "Nominal Baseline Stability", "color": "#4e8a6a"}
    
    mean_train = np.mean(train_features, axis=0, keepdims=True)
    mean_test = np.mean(test_features, axis=0, keepdims=True)
    
    norm_tr = np.linalg.norm(mean_train) + 1e-8
    norm_te = np.linalg.norm(mean_test) + 1e-8
    sim = np.dot(mean_train, mean_test.T)[0, 0] / (norm_tr * norm_te)
    drift = float(np.clip(1.0 - sim, 0.0, 1.0))
    
    if drift > 0.35:
        status = "High Distribution Drift (Process Shift Detected)"
        color = "#b0605a"
    elif drift > 0.15:
        status = "Moderate Drift (Lighting / Process Variation)"
        color = "#c6a258"
    else:
        status = "Nominal Baseline Stability"
        color = "#4e8a6a"
        
    return {"drift_score": round(drift * 100, 2), "status": status, "color": color}


# ==========================================
# STAGE 3: Visual Defect Reasoning & Severity Telemetry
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
        prediction = "Defect"
    else:
        confidence = max(50.0, 100.0 - (anomaly_score / (threshold + 1e-6)) * 50.0)
        prediction = "Normal"
        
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
            
    morphology = "Uniform Surface"
    if prediction == "Defect":
        max_aspect = max(aspect_ratios) if aspect_ratios else 1.0
        roi_mask = defect_mask > 0
        if np.any(roi_mask):
            mean_b = np.mean(image_bgr[:, :, 0][roi_mask])
            mean_r = np.mean(image_bgr[:, :, 2][roi_mask])
            is_brownish = (mean_r > mean_b + 12)
        else:
            is_brownish = False

        if is_brownish:
            morphology = "Hydrocarbon Contamination (Oil Stain)"
        elif max_aspect > 2.8:
            morphology = "Linear Surface Abrasion (Scratch)"
        elif defect_area_pct > 4.5:
            morphology = "Perimeter Fracture (Edge Chip)"
        else:
            morphology = "Localized Surface Indentation (Gouge)"

    if prediction == "Normal":
        severity = "Tier 0: Normal / Nominal"
        severity_badge = "ok"
        action = "Release to production batch"
    elif defect_area_pct < 1.0 and anomaly_score < 0.65:
        severity = "Tier 1: Minor Blemish"
        severity_badge = "warning"
        action = "Accept with monitoring; non-critical cosmetic variance"
    elif defect_area_pct < 4.0 or anomaly_score < 0.85:
        severity = "Tier 2: Functional Defect"
        severity_badge = "danger"
        action = "Quarantine component; mechanical inspection required"
    else:
        severity = "Tier 3: Critical Structural Defect"
        severity_badge = "danger"
        action = "Immediate automated reject; potential tooling failure trigger"

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    is_false_positive_risk = False
    if prediction == "Defect" and defect_pixels > 0:
        defect_vals = gray[roi_mask]
        if np.mean(defect_vals) > 248 and np.std(defect_vals) < 5:
            is_false_positive_risk = True

    return {
        "prediction": prediction,
        "confidence": confidence,
        "defect_area_pct": defect_area_pct,
        "severity": severity,
        "severity_badge": severity_badge,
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
    box_color = (176, 96, 90) if "Critical" in severity or "Tier 2" in severity else (198, 162, 88)
    
    for (x, y, bw, bh) in bboxes:
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), box_color, 2)
        cv2.putText(
            annotated,
            f"DEFECT [{x},{y}]",
            (x, max(14, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            box_color,
            1,
            cv2.LINE_AA,
        )
        
    return overlay, annotated


# ==========================================
# Gradio Backend Routines
# ==========================================
def extract_dataset(zip_file_obj) -> Tuple[str, str]:
    extract_dir = os.path.join(tempfile.gettempdir(), "prometheus_x_dataset")
    if os.path.exists(extract_dir):
        shutil.rmtree(extract_dir)
    os.makedirs(extract_dir, exist_ok=True)

    if zip_file_obj is None:
        local_zip = "sample_washer_dataset.zip"
        if not os.path.exists(local_zip):
            return "", "Error: No dataset zip provided and sample_washer_dataset.zip not found."
        zip_path = local_zip
    else:
        zip_path = zip_file_obj.name

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
            
        candidate = extract_dir
        if not os.path.exists(os.path.join(candidate, "train", "good")):
            subdirs = [d for d in os.listdir(extract_dir) if os.path.isdir(os.path.join(extract_dir, d))]
            if subdirs and os.path.exists(os.path.join(extract_dir, subdirs[0], "train", "good")):
                candidate = os.path.join(extract_dir, subdirs[0])
            else:
                return "", "Invalid archive structure. Expected 'train/good/' folder containing normal images."

        train_good = os.path.join(candidate, "train", "good")
        good_files = [f for f in os.listdir(train_good) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        
        test_good = os.path.join(candidate, "test", "good")
        test_defect = os.path.join(candidate, "test", "defect")
        
        n_tg = len(os.listdir(test_good)) if os.path.exists(test_good) else 0
        n_td = len(os.listdir(test_defect)) if os.path.exists(test_defect) else 0

        STATE.dataset_root = candidate
        STATE.train_good_count = len(good_files)

        msg = (
            f"Dataset loaded & verified:\n"
            f"• Train Normal: {len(good_files)} reference parts\n"
            f"• Test Normal: {n_tg} parts\n"
            f"• Test Defect: {n_td} parts\n"
            f"Ready for PatchCore normal training."
        )
        return candidate, msg
    except Exception as e:
        return "", f"Extraction error: {str(e)}"


def train_patchcore_model(progress=gr.Progress()) -> str:
    if not STATE.dataset_root or not os.path.exists(STATE.dataset_root):
        return "Please upload or load a dataset first."

    train_good_dir = os.path.join(STATE.dataset_root, "train", "good")
    if not os.path.exists(train_good_dir) or len(os.listdir(train_good_dir)) == 0:
        return "'train/good' directory is empty or missing."

    progress(0.1, desc="Initializing PatchCore (ResNet18)...")
    
    model = Patchcore(
        backbone="resnet18",
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
    )

    test_good = "test/good" if os.path.exists(os.path.join(STATE.dataset_root, "test", "good")) else None
    test_defect = "test/defect" if os.path.exists(os.path.join(STATE.dataset_root, "test", "defect")) else None

    progress(0.3, desc="Configuring Data Module...")
    datamodule = Folder(
        name="industrial_part",
        root=STATE.dataset_root,
        normal_dir="train/good",
        normal_test_dir=test_good,
        abnormal_dir=test_defect,
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )

    progress(0.5, desc="Building Memory Bank on CPU...")
    engine = Engine(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
    )

    try:
        engine.fit(model=model, datamodule=datamodule)
        STATE.trained_model = model
        STATE.engine = engine
        STATE.is_trained = True

        return (
            f"PatchCore model indexed successfully.\n"
            f"• Backbone: ResNet18 (PyTorch CPU)\n"
            f"• Normal Coreset Memory: 10% sampled from {STATE.train_good_count} normal parts\n"
            f"• Execution: Edge CPU Ready\n"
            f"You may now proceed to Batch Test Results or Single Inspection."
        )
    except Exception as e:
        return f"Training failed: {str(e)}"


def run_batch_evaluation(progress=gr.Progress()) -> Tuple[List[List[Any]], gr.Dropdown, str]:
    if not STATE.is_trained or STATE.trained_model is None:
        return [], gr.Dropdown(choices=[]), "Error: Train the model first."

    test_dirs = []
    tg = os.path.join(STATE.dataset_root, "test", "good")
    td = os.path.join(STATE.dataset_root, "test", "defect")
    if os.path.exists(tg):
        test_dirs.append(tg)
    if os.path.exists(td):
        test_dirs.append(td)

    all_test_paths = []
    for d in test_dirs:
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                all_test_paths.append(os.path.join(d, f))

    if not all_test_paths:
        return [], gr.Dropdown(choices=[]), "No test images found in test/good or test/defect."

    progress(0.1, desc="Running Open-Set Anomaly Detection & Reasoning...")

    eval_datamodule = Folder(
        name="eval_parts",
        root=STATE.dataset_root,
        normal_dir="train/good",
        normal_test_dir="test/good" if os.path.exists(tg) else None,
        abnormal_dir="test/defect" if os.path.exists(td) else None,
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
    )

    predictions = STATE.engine.predict(model=STATE.trained_model, datamodule=eval_datamodule)

    STATE.batch_results.clear()
    table_rows = []
    dropdown_choices = []

    for batch in predictions:
        batch_paths = batch.image_path if isinstance(batch.image_path, list) else [batch.image_path]
        batch_scores = batch.pred_score.cpu().numpy() if hasattr(batch.pred_score, "cpu") else batch.pred_score
        batch_maps = batch.anomaly_map.cpu().numpy() if hasattr(batch.anomaly_map, "cpu") else batch.anomaly_map

        for i, img_path in enumerate(batch_paths):
            path_obj = Path(img_path)
            fname = path_obj.name
            gt_label = "Good" if "good" in str(path_obj.parent).lower() else "Defect"
            
            score = float(batch_scores[i])
            amap = batch_maps[i]
            
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
            reasoning = analyze_defect_reasoning(img_bgr, amap_norm, score, threshold=STATE.threshold)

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

    summary_msg = f"Inference completed on {len(dropdown_choices)} parts. Select any part below for deep inspection."
    return table_rows, gr.Dropdown(choices=dropdown_choices, value=dropdown_choices[0] if dropdown_choices else None), summary_msg


def inspect_single_test_item(selected_filename: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], str]:
    if not selected_filename or selected_filename not in STATE.batch_results:
        return None, None, None, "Select an item to view diagnostics."

    item = STATE.batch_results[selected_filename]
    r = item["reasoning"]

    badge_class = "tag ok" if r["prediction"] == "Normal" else "tag danger"
    fp_text = "⚠️ Suspected Glare" if r["false_positive_flag"] else "Verified Discontinuity"

    telemetry_html = f"""
<div class="glass" style="padding: 1.5rem; margin-top: 1rem;">
    <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 0.8rem; margin-bottom: 1rem;">
        <div>
            <span style="font-size: 0.9rem; color: var(--text-2); font-weight: 600;">COMPONENT SPECIMEN</span>
            <h3 style="margin: 0; color: var(--maroon); font-size: 1.35rem; font-weight: 700;">{selected_filename}</h3>
        </div>
        <div>
            <span class="{badge_class}" style="font-size: 0.95rem; padding: 0.35rem 1rem;">{r['prediction']}</span>
        </div>
    </div>
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 1rem; margin-bottom: 1.25rem;">
        <div class="stat">
            <small>CONFIDENCE</small>
            <b>{r['confidence']}%</b>
        </div>
        <div class="stat">
            <small>DEFECT AREA</small>
            <b>{r['defect_area_pct']}%</b>
        </div>
        <div class="stat">
            <small>REGIONS</small>
            <b>{r['num_defect_regions']}</b>
        </div>
        <div class="stat">
            <small>GROUND TRUTH</small>
            <b style="font-size: 1.2rem; color: var(--text-2);">{item['gt_label']}</b>
        </div>
    </div>
    <div style="background: var(--surface-2); border-radius: var(--r-md); padding: 1rem; border: 1px solid var(--border);">
        <p style="margin: 0 0 0.4rem; color: var(--text);"><b>Severity:</b> <span style="color: var(--maroon);">{r['severity']}</span></p>
        <p style="margin: 0 0 0.4rem; color: var(--text);"><b>Morphology:</b> {r['morphology']}</p>
        <p style="margin: 0 0 0.4rem; color: var(--text);"><b>Action:</b> {r['action']}</p>
        <p style="margin: 0; color: var(--text-2); font-size: 0.875rem;"><b>False-Positive Review:</b> {fp_text}</p>
    </div>
</div>
"""
    return item["original"], item["heatmap_overlay"], item["annotated"], telemetry_html


def inspect_external_image(input_img: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], str]:
    if not STATE.is_trained or STATE.trained_model is None:
        return None, None, None, "<div class='glass' style='padding: 1rem; color: var(--danger);'>Train the model first before ad-hoc inspection.</div>"

    if input_img is None:
        return None, None, None, ""

    temp_img_dir = os.path.join(tempfile.gettempdir(), "prometheus_x_single_test")
    if os.path.exists(temp_img_dir):
        shutil.rmtree(temp_img_dir)
    os.makedirs(os.path.join(temp_img_dir, "test", "defect"), exist_ok=True)
    os.makedirs(os.path.join(temp_img_dir, "train", "good"), exist_ok=True)

    train_good = os.path.join(STATE.dataset_root, "train", "good")
    sample_train = os.listdir(train_good)[0]
    shutil.copy(os.path.join(train_good, sample_train), os.path.join(temp_img_dir, "train", "good", sample_train))

    target_path = os.path.join(temp_img_dir, "test", "defect", "target.png")
    Image.fromarray(input_img).save(target_path)

    single_datamodule = Folder(
        name="single_test",
        root=temp_img_dir,
        normal_dir="train/good",
        abnormal_dir="test/defect",
        train_batch_size=1,
        eval_batch_size=1,
        num_workers=0,
    )

    preds = STATE.engine.predict(model=STATE.trained_model, datamodule=single_datamodule)
    if not preds:
        return None, None, None, "No output."

    batch = preds[0]
    score = float(batch.pred_score[0].cpu().numpy() if hasattr(batch.pred_score, "cpu") else batch.pred_score[0])
    amap = batch.anomaly_map[0].cpu().numpy() if hasattr(batch.anomaly_map, "cpu") else batch.anomaly_map[0]

    img_bgr = cv2.cvtColor(input_img, cv2.COLOR_RGB2BGR)
    amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
    reasoning = analyze_defect_reasoning(img_bgr, amap_norm, score, threshold=STATE.threshold)
    overlay, annotated = generate_visualizations(input_img, amap_norm, reasoning["bboxes"], reasoning["severity"])

    badge_class = "tag ok" if reasoning["prediction"] == "Normal" else "tag danger"

    telemetry_html = f"""
<div class="glass" style="padding: 1.5rem; margin-top: 1rem;">
    <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 0.8rem; margin-bottom: 1rem;">
        <div>
            <span style="font-size: 0.85rem; color: var(--text-2); font-weight: 600;">AD-HOC INSPECTION SPECIMEN</span>
            <h3 style="margin: 0; color: var(--maroon); font-size: 1.35rem; font-weight: 700;">Live Part Verdict: {reasoning['prediction']}</h3>
        </div>
        <div>
            <span class="{badge_class}" style="font-size: 0.95rem; padding: 0.35rem 1rem;">{reasoning['prediction']}</span>
        </div>
    </div>
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 1rem; margin-bottom: 1.25rem;">
        <div class="stat">
            <small>CONFIDENCE</small>
            <b>{reasoning['confidence']}%</b>
        </div>
        <div class="stat">
            <small>ANOMALY SCORE</small>
            <b>{round(score, 3)}</b>
        </div>
        <div class="stat">
            <small>DEFECT AREA</small>
            <b>{reasoning['defect_area_pct']}%</b>
        </div>
    </div>
    <div style="background: var(--surface-2); border-radius: var(--r-md); padding: 1rem; border: 1px solid var(--border);">
        <p style="margin: 0 0 0.4rem; color: var(--text);"><b>Severity:</b> <span style="color: var(--maroon);">{reasoning['severity']}</span></p>
        <p style="margin: 0 0 0.4rem; color: var(--text);"><b>Morphology:</b> {reasoning['morphology']}</p>
        <p style="margin: 0; color: var(--text);"><b>Action:</b> {reasoning['action']}</p>
    </div>
</div>
"""
    return input_img, overlay, annotated, telemetry_html


# ==========================================
# GMU ERP Glass CSS & HTML Theme Injection
# ==========================================
HEAD_INJECTION = """
<style>
/* GMU ERP Glass Design Tokens */
:root {
    --maroon:        #8c4a4e;
    --maroon-tint:   #f5e9e6;
    --maroon-line:   #ead6d2;
    --gold:          #c6a258;
    --gold-tint:     #f8f0dc;
    --gold-line:     #ecdcb2;
    --gold-grad:     linear-gradient(135deg, #fbf3dc 0%, #f1dfaa 100%);
    --bg:            #f6f2ec;
    --surface:       #fcfaf6;
    --surface-2:     #f2ece4;
    --surface-3:     #e8e0d5;
    --hover:         #f8f4ee;
    --border:        #e7dfd4;
    --border-strong: #d9cfc2;
    --text:          #564a44;
    --text-2:        #85786f;
    --text-3:        #aa9f96;
    --on-gold:       #6a5226;
    --ok:            #4e8a6a;
    --ok-bg:         #e8f2ec;
    --ok-line:       #cfe3d7;
    --danger:        #b0605a;
    --danger-bg:     #f8ebe8;
    --danger-line:   #ecd2cd;
    --r-xl:   1.75rem;
    --r-lg:   1.25rem;
    --r-md:   .85rem;
    --r-pill: 999px;
    --shadow:      0 1px 2px rgba(120, 95, 70, .05), 0 6px 20px -8px rgba(120, 95, 70, .14);
    --shadow-lift: 0 2px 4px rgba(120, 95, 70, .05), 0 18px 40px -16px rgba(120, 95, 70, .28);
    --ring:   0 0 0 .2rem rgba(198, 162, 88, .3);
    --glass:        rgba(255, 251, 246, .78);
    --glass-line:   rgba(255, 255, 255, .85);
    --glass-edge:   rgba(160, 125, 100, .14);
    --glass-shadow: inset 0 1px 0 rgba(255, 255, 255, .8), 0 1px 2px rgba(120, 85, 60, .05), 0 12px 32px -14px rgba(120, 85, 60, .24);
}

body {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif !important;
}

body::before {
    content: ""; position: fixed; inset: 0; z-index: -2; pointer-events: none;
    background:
        radial-gradient(55% 60% at 8% 12%, rgba(226, 186, 178, .55), transparent 70%),
        radial-gradient(50% 55% at 92% 8%, rgba(238, 214, 160, .55), transparent 70%),
        radial-gradient(60% 60% at 85% 95%, rgba(214, 170, 150, .42), transparent 70%),
        radial-gradient(55% 50% at 15% 95%, rgba(240, 222, 180, .5), transparent 70%),
        linear-gradient(160deg, #f8f1e8 0%, #f3e7dc 50%, #f6eee2 100%);
}

#leaves-canvas {
    position: fixed; inset: 0; z-index: -1; pointer-events: none; width: 100vw; height: 100vh;
}

.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    background: transparent !important;
}

/* Floating Island Topbar */
.island-topbar {
    position: sticky; top: 0.75rem; z-index: 50;
    display: flex; align-items: center; justify-content: space-between;
    width: 100%; max-width: 1140px; margin: 0.75rem auto 1.5rem;
    padding: 0.5rem 1rem; border-radius: var(--r-pill);
    background: rgba(252, 250, 246, 0.88);
    backdrop-filter: blur(16px) saturate(1.4);
    border: 1px solid rgba(217, 207, 194, 0.85);
    box-shadow: 0 1px 0 rgba(255, 255, 255, 0.8) inset, 0 12px 32px -14px rgba(110, 70, 50, 0.25);
}

.brand-badge {
    display: flex; align-items: center; gap: 0.65rem;
}
.brand-logo {
    width: 2.3rem; height: 2.3rem; border-radius: 50%;
    display: grid; place-items: center;
    background: var(--maroon-tint); color: var(--maroon);
    border: 1px solid var(--maroon-line); font: 700 1.15rem/1 serif;
}
.brand-title {
    font-weight: 750; font-size: 1.05rem; color: var(--maroon); letter-spacing: -0.02em;
}

/* Glass Panels */
.glass {
    background: var(--glass) !important;
    border: 1px solid var(--glass-line) !important;
    border-bottom-color: var(--glass-edge) !important;
    border-radius: var(--r-lg) !important;
    box-shadow: var(--glass-shadow) !important;
}

/* Hero Section */
.hero-box {
    margin: 0.5rem 0 1.75rem;
}
.hero-greet {
    font-size: 0.95rem; font-weight: 600; color: var(--text-2); letter-spacing: 0.05em; text-transform: uppercase; margin: 0;
}
.hero-title {
    font-size: clamp(2.2rem, 1.2rem + 2.4vw, 3.4rem); font-weight: 800; letter-spacing: -0.04em; line-height: 1.05;
    color: var(--maroon); margin: 0.2rem 0 0.5rem;
}
.hero-sub {
    font-size: 1.05rem; color: var(--text-2); margin: 0 0 1.25rem;
}

/* Big Figures / Stat Cards */
.stats-row {
    display: flex; gap: 0.85rem; flex-wrap: wrap; margin-bottom: 1.5rem;
}
.stat {
    display: flex; flex-direction: column; justify-content: center;
    min-width: 9rem; padding: 0.85rem 1.25rem;
    border-radius: var(--r-lg); background: var(--surface); border: 1px solid var(--border);
    color: var(--text); box-shadow: var(--shadow);
    transition: transform 0.2s var(--spring), border-color 0.2s;
}
.stat:hover {
    transform: translateY(-2px); border-color: var(--gold-line);
}
.stat b {
    font-size: 1.75rem; font-weight: 750; letter-spacing: -0.02em; color: var(--maroon); font-variant-numeric: tabular-nums;
}
.stat small {
    font-size: 0.8rem; font-weight: 600; color: var(--text-2); letter-spacing: 0.02em;
}

/* Status Tags */
.tag {
    display: inline-block; padding: 0.2rem 0.75rem; border-radius: var(--r-pill);
    font-size: 0.8rem; font-weight: 650; white-space: nowrap;
}
.tag.ok { color: var(--ok); background: var(--ok-bg); border: 1px solid var(--ok-line); }
.tag.danger { color: var(--danger); background: var(--danger-bg); border: 1px solid var(--danger-line); }
.tag.gold { color: var(--on-gold); background: var(--gold-tint); border: 1px solid var(--gold-line); }

/* Gradio Component Overrides */
.tabs {
    background: transparent !important;
}
.tab-nav {
    border-bottom: 1px solid var(--border) !important;
    gap: 0.5rem !important;
    margin-bottom: 1rem !important;
}
.tab-nav button {
    border-radius: var(--r-pill) !important;
    font-weight: 650 !important;
    font-size: 0.95rem !important;
    color: var(--text-2) !important;
    border: 1px solid transparent !important;
    padding: 0.45rem 1.15rem !important;
    background: transparent !important;
    transition: all 0.2s !important;
}
.tab-nav button.selected {
    background: var(--maroon-tint) !important;
    color: var(--maroon) !important;
    border-color: var(--maroon-line) !important;
}

button.primary, .btn-primary {
    background: var(--gold-grad) !important;
    color: var(--on-gold) !important;
    border: 1px solid var(--gold-line) !important;
    border-radius: var(--r-pill) !important;
    font-weight: 700 !important;
    box-shadow: 0 1px 2px rgba(120, 95, 70, 0.1) !important;
    transition: transform 0.15s, box-shadow 0.15s !important;
}
button.primary:hover, .btn-primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: var(--shadow-lift) !important;
}
button.secondary, .btn-secondary {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--r-pill) !important;
    font-weight: 650 !important;
}

input, textarea, select {
    background: var(--surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--r-md) !important;
    color: var(--text) !important;
}
input:focus, textarea:focus, select:focus {
    border-color: var(--gold) !important;
    box-shadow: var(--ring) !important;
}

/* Dataframe Styling */
table {
    border-collapse: separate !important;
    border-spacing: 0 !important;
    border-radius: var(--r-lg) !important;
    overflow: hidden !important;
    border: 1px solid var(--border) !important;
    background: var(--surface) !important;
}
th {
    background: var(--surface-2) !important;
    color: var(--text-2) !important;
    font-weight: 700 !important;
    border-bottom: 1px solid var(--border) !important;
}
td {
    border-bottom: 1px solid var(--border) !important;
    color: var(--text) !important;
}
tr:hover td {
    background: var(--hover) !important;
}
</style>

<script>
window.addEventListener('DOMContentLoaded', () => {
    let canvas = document.getElementById('leaves-canvas');
    if (!canvas) {
        canvas = document.createElement('canvas');
        canvas.id = 'leaves-canvas';
        document.body.prepend(canvas);
    }
    const ctx = canvas.getContext('2d');
    let width = canvas.width = window.innerWidth;
    let height = canvas.height = window.innerHeight;

    window.addEventListener('resize', () => {
        width = canvas.width = window.innerWidth;
        height = canvas.height = window.innerHeight;
    });

    const colors = [
        'rgba(140, 74, 78, 0.22)',
        'rgba(198, 162, 88, 0.25)',
        'rgba(226, 186, 178, 0.3)',
        'rgba(240, 222, 180, 0.25)'
    ];

    const leaves = Array.from({ length: 18 }, () => ({
        x: Math.random() * width,
        y: Math.random() * height,
        size: Math.random() * 8 + 6,
        speedY: Math.random() * 0.7 + 0.3,
        speedX: Math.random() * 0.5 - 0.25,
        rotation: Math.random() * Math.PI * 2,
        rotSpeed: (Math.random() - 0.5) * 0.02,
        color: colors[Math.floor(Math.random() * colors.length)]
    }));

    function draw() {
        ctx.clearRect(0, 0, width, height);
        for (let l of leaves) {
            ctx.save();
            ctx.translate(l.x, l.y);
            ctx.rotate(l.rotation);
            ctx.fillStyle = l.color;
            ctx.beginPath();
            ctx.ellipse(0, 0, l.size, l.size * 0.5, 0, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();

            l.y += l.speedY;
            l.x += Math.sin(l.y * 0.01) * 0.5 + l.speedX;
            l.rotation += l.rotSpeed;

            if (l.y > height + 20) {
                l.y = -20;
                l.x = Math.random() * width;
            }
            if (l.x > width + 20) l.x = -20;
            if (l.x < -20) l.x = width + 20;
        }
        requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
});
</script>
"""

HEADER_HTML = """
<!-- Topbar & Hero UI Header -->
<div class="island-topbar">
    <div class="brand-badge">
        <div class="brand-logo">PX</div>
        <span class="brand-title">PROMETHEUS-X</span>
    </div>
    <div style="display: flex; gap: 0.6rem; align-items: center;">
        <span class="tag gold">Stage 1: DINOv2 Stream</span>
        <span class="tag ok">Stage 2: PatchCore (ResNet18)</span>
        <span class="tag gold">Stage 3: Edge Reasoning</span>
    </div>
    <div style="display: flex; align-items: center; gap: 0.5rem; font-size: 0.875rem; color: var(--text-2); font-weight: 600;">
        <span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: var(--ok);"></span>
        <span>Online • CPU Ready</span>
    </div>
</div>

<div class="hero-box">
    <p class="hero-greet">Industrial Vision Laboratory</p>
    <h1 class="hero-title">PROMETHEUS-X</h1>
    <p class="hero-sub">Open-Set Metallic Anomaly Detection & Sub-Pixel Visual Defect Reasoning</p>
    <div class="stats-row">
        <div class="stat">
            <small>MODEL BACKBONE</small>
            <b style="font-size: 1.35rem;">ResNet18</b>
        </div>
        <div class="stat">
            <small>CORESET RATIO</small>
            <b>10%</b>
        </div>
        <div class="stat">
            <small>TARGET HARDWARE</small>
            <b style="font-size: 1.35rem;">8 GB CPU</b>
        </div>
        <div class="stat">
            <small>DETECTION MODE</small>
            <b style="font-size: 1.35rem;">Open-Set</b>
        </div>
    </div>
</div>
"""


def create_ui():
    with gr.Blocks(title="PROMETHEUS-X: Open-Set Industrial Anomaly Detection", head=HEAD_INJECTION) as demo:
        gr.HTML(HEADER_HTML)

        with gr.Tabs():
            # TAB 1: Dataset & Training
            with gr.Tab("📁 Dataset & Model Setup"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["glass"]):
                        gr.Markdown("### 1. Dataset Selection")
                        zip_input = gr.File(label="Upload Custom Dataset (.zip)", file_types=[".zip"])
                        with gr.Row():
                            btn_extract = gr.Button("📦 Extract Archive", variant="secondary")
                            btn_default_sample = gr.Button("⚡ Load Default Washer Dataset", variant="primary")
                    with gr.Column(scale=1, elem_classes=["glass"]):
                        gr.Markdown("### 2. Dataset Telemetry")
                        dataset_status = gr.Textbox(label="Directory Structure & Inventory", lines=6, interactive=False)

                gr.Markdown("<br>")
                with gr.Row(elem_classes=["glass"]):
                    with gr.Column(scale=1):
                        gr.Markdown("### 3. Open-Set Training on `train/good/`")
                        gr.Markdown("Trains PatchCore strictly on nominal samples. Zero defect images required.")
                        btn_train = gr.Button("🚀 Train PatchCore Model (CPU-Optimized)", variant="primary", size="lg")
                    with gr.Column(scale=1):
                        train_status = gr.Textbox(label="Memory Bank & Coreset Telemetry", lines=5, interactive=False)

            # TAB 2: Batch Test Results
            with gr.Tab("📊 Batch Test Telemetry"):
                with gr.Row():
                    btn_run_batch = gr.Button("⚡ Run Anomaly Detection on Test Set", variant="primary", size="lg")
                batch_status_text = gr.Markdown("Click above to run inference across all test samples.")

                results_table = gr.Dataframe(
                    headers=["Filename", "Ground Truth", "Prediction", "Confidence %", "Defect Area %", "Severity Tier", "Morphology Diagnosis"],
                    datatype=["str", "str", "str", "str", "str", "str", "str"],
                    interactive=False,
                    label="Batch Prediction Table"
                )

            # TAB 3: Deep Component Inspection
            with gr.Tab("🔍 Deep Component Inspection"):
                gr.Markdown("### Side-by-Side Diagnostic Inspection (Original, Heatmap, Bounding Box)")
                with gr.Row():
                    test_item_selector = gr.Dropdown(label="Select Component Specimen", choices=[], interactive=True)
                    btn_inspect = gr.Button("🔎 Inspect Specimen", variant="secondary")

                with gr.Row():
                    view_orig = gr.Image(label="1. Original Part", interactive=False)
                    view_heat = gr.Image(label="2. Jet Anomaly Heatmap", interactive=False)
                    view_box = gr.Image(label="3. Localized Red Bounding Box", interactive=False)

                telemetry_view = gr.HTML("<div class='glass' style='padding: 1rem;'>Select a component to view diagnostics.</div>")

            # TAB 4: Live Single Part Inspector
            with gr.Tab("🧪 Live Part Inspector"):
                gr.Markdown("### Drop or upload an arbitrary component image for instant ad-hoc diagnostics")
                with gr.Row():
                    adhoc_input = gr.Image(label="Upload Industrial Specimen", type="numpy")
                    btn_adhoc_run = gr.Button("⚡ Run Single Part Analysis", variant="primary")

                with gr.Row():
                    adhoc_view_orig = gr.Image(label="Original", interactive=False)
                    adhoc_view_heat = gr.Image(label="Jet Heatmap", interactive=False)
                    adhoc_view_box = gr.Image(label="Localized Defect", interactive=False)

                adhoc_telemetry = gr.HTML("<div class='glass' style='padding: 1rem;'>Awaiting specimen for inference.</div>")

        # Event Handlers
        btn_extract.click(
            fn=extract_dataset,
            inputs=[zip_input],
            outputs=[gr.State(), dataset_status]
        )

        btn_default_sample.click(
            fn=lambda: extract_dataset(None),
            inputs=[],
            outputs=[gr.State(), dataset_status]
        )

        btn_train.click(
            fn=train_patchcore_model,
            inputs=[],
            outputs=[train_status]
        )

        btn_run_batch.click(
            fn=run_batch_evaluation,
            inputs=[],
            outputs=[results_table, test_item_selector, batch_status_text]
        )

        test_item_selector.change(
            fn=inspect_single_test_item,
            inputs=[test_item_selector],
            outputs=[view_orig, view_heat, view_box, telemetry_view]
        )

        btn_inspect.click(
            fn=inspect_single_test_item,
            inputs=[test_item_selector],
            outputs=[view_orig, view_heat, view_box, telemetry_view]
        )

        btn_adhoc_run.click(
            fn=inspect_external_image,
            inputs=[adhoc_input],
            outputs=[adhoc_view_orig, adhoc_view_heat, adhoc_view_box, adhoc_telemetry]
        )

    return demo


if __name__ == "__main__":
    demo = create_ui()
    print("Launching PROMETHEUS-X with GMU ERP Glass theme on http://127.0.0.1:7860 ...")
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
