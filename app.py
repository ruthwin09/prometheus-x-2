"""
PROMETHEUS-X: Open-Set Industrial Anomaly Detection System
==========================================================
Architecture:
- Stage 1: Pretrained WideResNet-50 PatchCore memory bank (fitted on normal images only).
  Outputs anomaly score, localization heatmap, and severity level (Minor, Moderate, Critical).
- Animated stream: Plays images as an animated conveyor with adjustable speed, live scan effect,
  green/amber indicators, and real-time operational counters.
- Stage 2: DINOv2-based PatchCore at higher resolution for flagged items.
  Outputs verdict (Confirmed defect, Uncertain, Cleared) with score, heatmap, and VLM explanation.
- Human review queue: Priority-ranked (Confirmed -> Uncertain -> Cleared), with Accept/Reject buttons
  and persistent audit logging.
- Ground-truth evaluation: Automatically detects 'good' folder conventions to track defects caught,
  missed defects, and false alarms.
"""

import os
import sys
import time
import glob
import zipfile
import shutil
from pathlib import Path
from typing import Dict, List, Any, Optional

import streamlit as st
import numpy as np
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from core.patchcore_stage1 import WideResNetPatchCore
from core.verifier_stage2 import DINOv2Verifier
from core.vlm_explainer import VLMExplainer
from core.distribution_shift import DistributionShiftDetector, AuditLogger
from core.dataset_loader import scan_images, is_ground_truth_good, PerformanceEvaluator
from core.visualizer import create_heatmap_overlay, create_scan_overlay
from core.image_encoder import img_to_base64

# Set Page Config
st.set_page_config(
    page_title="PROMETHEUS-X | Industrial Anomaly Inspection",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI Theme matching https://github.com/neonjava/ui-designs (White & Green theme with animated moving leaves)
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* Global Background: Exact Pastel Sage Canvas matching Zen Browser UI */
    .stApp {
        background-color: #BDD8C4 !important;
        background-image: radial-gradient(#C6DEC9 15%, transparent 16%), radial-gradient(#B6D3BD 15%, transparent 16%) !important;
        background-size: 60px 60px !important;
        background-position: 0 0, 30px 30px !important;
        font-family: 'Space Mono', 'JetBrains Mono', monospace !important;
        color: #1E3E2B !important;
        min-height: 100vh;
        overflow-x: hidden;
    }

    /* Floating Animated Leaves Background - Matching Screenshot */
    .leaves-container {
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }

    .leaf {
        position: absolute;
        width: 32px;
        height: 18px;
        background: radial-gradient(ellipse at 35% 35%, #568B6B 0%, #3B6F4F 75%, #2B573C 100%);
        border-radius: 85% 0 85% 0;
        opacity: 0.65;
        filter: drop-shadow(0 2px 4px rgba(25, 55, 35, 0.16));
        animation: floatLeaf 22s linear infinite;
    }

    .leaf::after {
        content: '';
        position: absolute;
        top: 48%;
        left: 8%;
        width: 84%;
        height: 1px;
        background: rgba(255, 255, 255, 0.35);
        transform: rotate(4deg);
    }

    /* Fixed & Animated Leaves Positioned like Screenshot */
    .leaf:nth-child(1)  { left: 5%;  top: 15%; animation-duration: 24s; animation-delay: 0s;  transform: rotate(35deg) scale(0.9); }
    .leaf:nth-child(2)  { left: 16%; top: 40%; animation-duration: 20s; animation-delay: 4s;  transform: rotate(-45deg) scale(1.1); }
    .leaf:nth-child(3)  { left: 28%; top: 75%; animation-duration: 26s; animation-delay: 9s;  transform: rotate(110deg) scale(0.8); }
    .leaf:nth-child(4)  { left: 43%; top: 25%; animation-duration: 21s; animation-delay: 2s;  transform: rotate(-15deg) scale(1.15); }
    .leaf:nth-child(5)  { left: 52%; top: 60%; animation-duration: 25s; animation-delay: 7s;  transform: rotate(65deg) scale(0.85); }
    .leaf:nth-child(6)  { left: 67%; top: 80%; animation-duration: 22s; animation-delay: 5s;  transform: rotate(140deg) scale(1.05); }
    .leaf:nth-child(7)  { left: 80%; top: 35%; animation-duration: 28s; animation-delay: 11s; transform: rotate(-60deg) scale(0.95); }
    .leaf:nth-child(8)  { left: 91%; top: 70%; animation-duration: 19s; animation-delay: 3s;  transform: rotate(40deg) scale(1.1); }
    .leaf:nth-child(9)  { left: 11%; top: 85%; animation-duration: 27s; animation-delay: 13s; transform: rotate(120deg) scale(0.85); }
    .leaf:nth-child(10) { left: 88%; top: 18%; animation-duration: 23s; animation-delay: 8s;  transform: rotate(-85deg) scale(0.75); }

    @keyframes floatLeaf {
        0% {
            transform: translateY(0px) rotate(0deg);
        }
        50% {
            transform: translateY(20px) rotate(15deg);
        }
        100% {
            transform: translateY(0px) rotate(0deg);
        }
    }

    /* Main Container */
    .block-container {
        position: relative;
        z-index: 1;
        max-width: 1280px !important;
        padding-top: 1.2rem !important;
        padding-bottom: 3rem !important;
    }

    /* Exact Header from Screenshot */
    .brand-header {
        display: flex;
        align-items: flex-start;
        gap: 14px;
        margin-bottom: 22px;
        padding-left: 4px;
    }
    .brand-leaf-icon {
        font-size: 38px;
        line-height: 1;
        margin-top: 2px;
    }
    .brand-title {
        font-size: 26px;
        font-weight: 700;
        color: #1F3F2D;
        margin: 0;
        letter-spacing: -0.2px;
        font-family: 'Space Mono', monospace;
    }
    .brand-subtitle {
        font-size: 13.5px;
        color: #3C674E;
        margin-top: 4px;
        margin-bottom: 0;
        font-weight: 400;
        font-family: 'Space Mono', monospace;
        letter-spacing: -0.2px;
    }

    /* Pure White Cards matching Screenshot */
    .white-card {
        background: #FFFFFF !important;
        border: 1px solid rgba(255, 255, 255, 0.8) !important;
        border-radius: 16px !important;
        padding: 22px 24px !important;
        box-shadow: 0 4px 20px rgba(30, 60, 40, 0.05) !important;
        margin-bottom: 18px;
    }

    .card-label {
        font-size: 11.5px;
        font-weight: 700;
        color: #4C7B5F;
        text-transform: uppercase;
        letter-spacing: 1.4px;
        margin-bottom: 14px;
        display: block;
        font-family: 'Space Mono', monospace;
    }

    /* Dropzone area matching Screenshot */
    .dropzone-box {
        border: 1.5px dashed #7EA88F !important;
        border-radius: 12px !important;
        background: transparent !important;
        padding: 38px 20px !important;
        text-align: center;
        color: #37634A;
        font-size: 14px;
        font-weight: 400;
        font-family: 'Space Mono', monospace;
        margin-bottom: 16px;
    }

    /* Console terminal box matching Screenshot */
    .console-box {
        background: #EDF5EE !important;
        border: 1px solid #CADECB !important;
        border-radius: 12px !important;
        padding: 18px 20px !important;
        min-height: 220px;
        max-height: 270px;
        overflow-y: auto;
        font-family: 'Space Mono', 'JetBrains Mono', monospace !important;
        font-size: 13px !important;
        color: #436E55 !important;
        line-height: 1.6 !important;
    }

    /* Dark Forest Green Button matching Screenshot */
    .stButton>button {
        background-color: #2D6044 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        font-family: 'Space Mono', monospace !important;
        padding: 10px 22px !important;
        box-shadow: 0 2px 8px rgba(45, 96, 68, 0.25) !important;
        transition: all 0.15s ease-in-out !important;
    }
    .stButton>button:hover {
        background-color: #244F37 !important;
        transform: translateY(-1px) !important;
    }

    /* Style Streamlit File Uploader to look like the Screenshot Dropzone */
    [data-testid="stFileUploader"] section {
        border: 1.5px dashed #7EA88F !important;
        border-radius: 12px !important;
        background: transparent !important;
        padding: 14px 10px !important;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #2D6044 !important;
        background: rgba(255, 255, 255, 0.4) !important;
    }
    [data-testid="stFileUploader"] small {
        font-family: 'Space Mono', monospace !important;
        color: #48725B !important;
    }

    /* Metric Cards - Light & Clean */
    .metric-card {
        background: #FFFFFF !important;
        border: 1px solid #D6E8DC !important;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(35, 75, 50, 0.03);
        text-align: center;
    }
    .metric-value {
        font-size: 26px;
        font-weight: 700;
        color: #225138;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 11px;
        font-weight: 700;
        color: #55876B;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-top: 4px;
    }

    /* Status Badges - Light Pastel */
    .badge-pass {
        background-color: #E2F5E7;
        color: #1A6937;
        border: 1px solid #B8E4C3;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-flagged {
        background-color: #FFF2DF;
        color: #BF5E00;
        border: 1px solid #FFDEB0;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-confirmed {
        background-color: #FCE8E6;
        color: #B8201D;
        border: 1px solid #F7C6C2;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-uncertain {
        background-color: #FEF7DE;
        color: #9C5700;
        border: 1px solid #FEEAAB;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-cleared {
        background-color: #E6F1FE;
        color: #1765CC;
        border: 1px solid #C5DEFC;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }

    /* Review Item Card */
    .review-item-card {
        background: #FFFFFF !important;
        border: 1px solid #D6E8DC !important;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 18px;
        box-shadow: 0 2px 8px rgba(35, 75, 50, 0.03);
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255, 255, 255, 0.6) !important;
        border: 1px solid #DCECE1;
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        color: #35674A;
    }
    .stTabs [aria-selected="true"] {
        background: #FFFFFF !important;
        color: #1F3D2B !important;
        box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: rgba(244, 250, 246, 0.96) !important;
        border-right: 1px solid #D2E6DA !important;
    }
    .metric-value {
        font-size: 26px;
        font-weight: 700;
        color: #244C38;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 11px;
        font-weight: 700;
        color: #587E69;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-top: 4px;
    }

    /* Status Badges */
    .badge-pass {
        background-color: #E2F5E7;
        color: #1B6637;
        border: 1px solid #B8E4C3;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-flagged {
        background-color: #FFF2DF;
        color: #BF5E00;
        border: 1px solid #FFDEB0;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-confirmed {
        background-color: #FCE8E6;
        color: #B8201D;
        border: 1px solid #F7C6C2;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-uncertain {
        background-color: #FEF7DE;
        color: #9C5700;
        border: 1px solid #FEEAAB;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-cleared {
        background-color: #E6F1FE;
        color: #1765CC;
        border: 1px solid #C5DEFC;
        padding: 5px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255, 255, 255, 0.45);
        padding: 6px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        color: #315843;
    }
    .stTabs [aria-selected="true"] {
        background: #FFFFFF !important;
        color: #1F3D2B !important;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: rgba(240, 248, 242, 0.95) !important;
        border-right: 1px solid #CDE0D3 !important;
    }
</style>

<!-- Moving Leaves HTML Canvas -->
<div class="leaves-container">
    <div class="leaf"></div>
    <div class="leaf"></div>
    <div class="leaf"></div>
    <div class="leaf"></div>
    <div class="leaf"></div>
    <div class="leaf"></div>
    <div class="leaf"></div>
    <div class="leaf"></div>
    <div class="leaf"></div>
    <div class="leaf"></div>
</div>
""", unsafe_allow_html=True)


# Initialize Session State
if "stage1_model" not in st.session_state:
    st.session_state.stage1_model = None
if "stage2_model" not in st.session_state:
    st.session_state.stage2_model = None
if "vlm_explainer" not in st.session_state:
    st.session_state.vlm_explainer = VLMExplainer()
if "shift_detector" not in st.session_state:
    st.session_state.shift_detector = DistributionShiftDetector()
if "audit_logger" not in st.session_state:
    st.session_state.audit_logger = AuditLogger()
if "evaluator" not in st.session_state:
    st.session_state.evaluator = PerformanceEvaluator()
if "review_queue" not in st.session_state:
    st.session_state.review_queue = []  # List of flagged items
if "processed_results" not in st.session_state:
    st.session_state.processed_results = []
if "conveyor_index" not in st.session_state:
    st.session_state.conveyor_index = 0
if "is_running" not in st.session_state:
    st.session_state.is_running = False
if "normal_fit_done" not in st.session_state:
    st.session_state.normal_fit_done = False
if "prediction_cache" not in st.session_state:
    st.session_state.prediction_cache = {}
if "custom_inspect_images" not in st.session_state:
    st.session_state.custom_inspect_images = []
if "console_logs" not in st.session_state:
    st.session_state.console_logs = ["Waiting for an image..."]


def get_or_compute_prediction(img_path: str) -> Dict[str, Any]:
    """Retrieves cached prediction or computes once with lightning-fast retrieval."""
    if img_path in st.session_state.prediction_cache:
        return st.session_state.prediction_cache[img_path]
        
    pil_img = Image.open(img_path).convert("RGB")
    s1_res = st.session_state.stage1_model.predict(pil_img)
    s2_res = None
    exp = None
    if s1_res["is_flagged"]:
        s2_res = st.session_state.stage2_model.verify(pil_img)
        exp = st.session_state.vlm_explainer.explain(
            pil_img, s1_res["heatmap"], s1_res["raw_score"], s1_res["severity"],
            s2_res["verdict"], s2_res["verifier_score"]
        )
        
    s1_overlay, s1_bboxes = create_heatmap_overlay(pil_img, s1_res["heatmap"], alpha=0.45)
    if s2_res is not None:
        s2_overlay, _ = create_heatmap_overlay(pil_img, s2_res["verifier_heatmap"], alpha=0.45)
    else:
        s2_overlay = np.ones((pil_img.height, pil_img.width, 3), dtype=np.uint8) * 248
        
    scan_img = create_scan_overlay(pil_img, scan_pct=0.55, is_flagged=s1_res["is_flagged"])
    thumb_b64 = img_to_base64(pil_img)
    
    result = {
        "pil_img": pil_img,
        "s1_res": s1_res,
        "s2_res": s2_res,
        "explanation": exp,
        "s1_overlay": s1_overlay,
        "s2_overlay": s2_overlay,
        "scan_img": scan_img,
        "thumb_b64": thumb_b64,
        "is_flagged": s1_res["is_flagged"],
        "severity": s1_res["severity"]
    }
    st.session_state.prediction_cache[img_path] = result
    return result


# ==========================================
# Sidebar: Configuration & Dataset Settings
# ==========================================
with st.sidebar:
    st.markdown("### ⚙️ Inspection Configuration")
    
    dataset_preset = st.selectbox(
        "Dataset Preset",
        ["Built-in Sample Washer", "MVTec AD / VisA / Custom Path"],
        help="Select standard sample dataset or provide custom paths."
    )
    
    if dataset_preset == "Built-in Sample Washer":
        default_normal_path = "sample_washer_dataset/train/good"
        default_inspect_path = "sample_washer_dataset/test"
    else:
        default_normal_path = "sample_washer_dataset/train/good"
        default_inspect_path = "sample_washer_dataset/test"
        
    normal_path = st.text_input(
        "Normal Images Path (Training)",
        value=default_normal_path,
        help="Directory of nominal/good images used to fit Stage 1 and Stage 2 memory banks."
    )
    
    inspect_path = st.text_input(
        "Images to Inspect (Conveyor)",
        value=default_inspect_path,
        help="Directory of production components to stream and inspect."
    )
    
    st.markdown("---")
    st.markdown("### 🧠 Memory Bank Fitting")
    
    coreset_ratio = st.slider(
        "Coreset Sampling Ratio",
        min_value=0.05,
        max_value=0.40,
        value=0.10,
        step=0.05,
        help="Percentage of patch embeddings retained in memory bank for fast inference."
    )
    
    if st.button("🚀 Fit Models on Normal Images", use_container_width=True, type="primary"):
        with st.spinner("Scanning normal images & fitting Stage 1 (WideResNet-50) and Stage 2 (DINOv2)..."):
            normal_imgs = scan_images(normal_path)
            if not normal_imgs:
                st.error(f"No valid images found in: {normal_path}")
            else:
                try:
                    # Initialize Stage 1
                    s1 = WideResNetPatchCore(coreset_sampling_ratio=coreset_ratio)
                    fit_s1 = s1.fit(normal_imgs)
                    st.session_state.stage1_model = s1
                    
                    # Initialize Stage 2
                    s2 = DINOv2Verifier(coreset_sampling_ratio=coreset_ratio)
                    fit_s2 = s2.fit(normal_imgs)
                    st.session_state.stage2_model = s2
                    
                    # Fit baseline for distribution shift
                    st.session_state.normal_fit_done = True
                    st.session_state.evaluator.reset()
                    st.session_state.review_queue = []
                    st.session_state.processed_results = []
                    st.session_state.conveyor_index = 0
                    
                    st.success(
                        f"✅ Fitted successfully on {len(normal_imgs)} normal images!\n\n"
                        f"- Stage 1 Threshold: `{s1.threshold:.4f}`\n"
                        f"- Stage 2 Threshold: `{s2.threshold:.4f}`"
                    )
                except Exception as e:
                    st.error(f"Error fitting models: {e}")
                    
    if st.session_state.normal_fit_done:
        st.info(
            f"**Active Status:**\n"
            f"- Stage 1 (WideResNet-50): Ready (Threshold: `{st.session_state.stage1_model.threshold:.3f}`)\n"
            f"- Stage 2 (DINOv2 Verifier): Ready (Threshold: `{st.session_state.stage2_model.threshold:.3f}`)"
        )
        
    st.markdown("---")
    st.markdown("### 🎛️ Conveyor Controls")
    conveyor_speed = st.slider("Conveyor Speed (Delay Sec)", min_value=0.1, max_value=2.0, value=0.5, step=0.1)


# ==========================================
# Main Header matching Screenshot Aesthetic
# ==========================================
st.markdown("""
<div class="brand-header">
    <div class="brand-leaf-icon">🍃</div>
    <div>
        <h1 class="brand-title">Prometheus-X</h1>
        <p class="brand-subtitle">Photo &rarr; quick check &rarr; closer look &rarr; a person decides. Trained on good images only.</p>
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# Twin Cards: [ADD IMAGE] and [CONSOLE]
# ==========================================
card_col1, card_col2 = st.columns(2)

with card_col1:
    st.markdown("""
    <div class="white-card">
        <span class="card-label">ADD IMAGE</span>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Click or drop a product photo here",
        type=["zip", "png", "jpg", "jpeg", "bmp", "tiff", "webp"],
        label_visibility="collapsed"
    )
    
    check_btn = st.button("Check image", use_container_width=True)
    
    if check_btn:
        if uploaded_file is not None:
            t_str = time.strftime("%H:%M:%S")
            fname = uploaded_file.name
            
            # Case 1: Uploaded ZIP Archive
            if fname.lower().endswith(".zip"):
                st.session_state.console_logs.append(f"[{t_str}] Extracting uploaded archive: {fname}...")
                extract_root = "results/uploaded_dataset"
                os.makedirs(extract_root, exist_ok=True)
                zip_folder = os.path.join(extract_root, Path(fname).stem)
                os.makedirs(zip_folder, exist_ok=True)
                
                with zipfile.ZipFile(uploaded_file, "r") as z:
                    z.extractall(zip_folder)
                    
                all_zip_imgs = scan_images(zip_folder)
                st.session_state.console_logs.append(f"[{t_str}] Extracted {len(all_zip_imgs)} image(s) from zip.")
                
                # Check for normal vs inspection split
                zip_normal = [p for p in all_zip_imgs if is_ground_truth_good(p) is True]
                zip_inspect = [p for p in all_zip_imgs if is_ground_truth_good(p) is not True]
                if not zip_inspect:
                    zip_inspect = all_zip_imgs
                    
                # Auto-fit if normal images found in zip
                if zip_normal and not st.session_state.normal_fit_done:
                    st.session_state.console_logs.append(f"[{t_str}] Auto-fitting Stage 1 & Stage 2 on {len(zip_normal)} normal images...")
                    s1 = WideResNetPatchCore(coreset_sampling_ratio=0.10)
                    s1.fit(zip_normal)
                    st.session_state.stage1_model = s1
                    
                    s2 = DINOv2Verifier(coreset_sampling_ratio=0.10)
                    s2.fit(zip_normal)
                    st.session_state.stage2_model = s2
                    st.session_state.normal_fit_done = True
                    st.session_state.console_logs.append(f"[{t_str}] Fitted: Stage 1 Thresh={s1.threshold:.3f}, Stage 2 Thresh={s2.threshold:.3f}")
                
                # Set as active conveyor inspection stream
                st.session_state.custom_inspect_images = zip_inspect
                st.session_state.conveyor_index = 0
                st.session_state.evaluator.reset()
                st.session_state.processed_results = []
                
                # Batch inspect all images in zip
                st.session_state.console_logs.append(f"[{t_str}] Running Stage 1 & Stage 2 inspection across {len(zip_inspect)} images...")
                flagged_zip_count = 0
                for img_path in zip_inspect:
                    pil_img = Image.open(img_path).convert("RGB")
                    f_name = Path(img_path).name
                    s1_res = st.session_state.stage1_model.predict(pil_img)
                    is_flg = s1_res["is_flagged"]
                    s2_res = None
                    exp = None
                    if is_flg:
                        flagged_zip_count += 1
                        s2_res = st.session_state.stage2_model.verify(pil_img)
                        exp = st.session_state.vlm_explainer.explain(
                            pil_img, s1_res["heatmap"], s1_res["raw_score"], s1_res["severity"],
                            s2_res["verdict"], s2_res["verifier_score"]
                        )
                        st.session_state.review_queue.append({
                            "image_name": f_name,
                            "image_path": img_path,
                            "pil_image": pil_img,
                            "stage1_res": s1_res,
                            "stage2_res": s2_res,
                            "explanation": exp,
                            "priority": s2_res["priority"],
                            "timestamp": time.strftime("%H:%M:%S")
                        })
                    st.session_state.evaluator.record_prediction(img_path, is_flg)
                    st.session_state.processed_results.append({
                        "image_name": f_name,
                        "image_path": img_path,
                        "stage1_score": s1_res["raw_score"],
                        "stage1_severity": s1_res["severity"],
                        "stage1_flagged": is_flg,
                        "stage2_verdict": s2_res["verdict"] if s2_res else "N/A (Passed S1)",
                        "stage2_score": s2_res["verifier_score"] if s2_res else 0.0,
                        "ground_truth": is_ground_truth_good(img_path)
                    })
                    
                st.session_state.review_queue.sort(key=lambda x: x["priority"])
                st.session_state.console_logs.append(
                    f"[{t_str}] Zip inspection complete! {len(zip_inspect) - flagged_zip_count} passed, {flagged_zip_count} flagged & queued for review."
                )
                st.rerun()

            # Case 2: Uploaded Single Image
            else:
                if not st.session_state.normal_fit_done:
                    st.warning("Please fit models on normal images first (sidebar).")
                else:
                    user_pil = Image.open(uploaded_file).convert("RGB")
                    st.session_state.console_logs.append(f"[{t_str}] Processing uploaded photo: {fname}")
                    
                    # Stage 1
                    s1_res = st.session_state.stage1_model.predict(user_pil)
                    if s1_res["is_flagged"]:
                        st.session_state.console_logs.append(
                            f"[{t_str}] Stage 1 (WideResNet-50): Score {s1_res['raw_score']:.4f} >= {s1_res['threshold']:.3f} &rarr; FLAGGED ({s1_res['severity']})"
                        )
                        # Stage 2
                        s2_res = st.session_state.stage2_model.verify(user_pil)
                        st.session_state.console_logs.append(
                            f"[{t_str}] Stage 2 (DINOv2 Closer Look): Score {s2_res['verifier_score']:.4f} &rarr; Verdict: {s2_res['verdict']}"
                        )
                        # VLM Explainer
                        exp = st.session_state.vlm_explainer.explain(
                            user_pil, s1_res["heatmap"], s1_res["raw_score"], s1_res["severity"],
                            s2_res["verdict"], s2_res["verifier_score"]
                        )
                        st.session_state.console_logs.append(f"[{t_str}] VLM Diagnostic: {exp['defect_type']}. {exp['recommendation']}")
                        
                        # Add to Review Queue
                        st.session_state.review_queue.append({
                            "image_name": fname,
                            "image_path": "uploaded",
                            "pil_image": user_pil,
                            "stage1_res": s1_res,
                            "stage2_res": s2_res,
                            "explanation": exp,
                            "priority": s2_res["priority"],
                            "timestamp": t_str
                        })
                        st.session_state.review_queue.sort(key=lambda x: x["priority"])
                    else:
                        st.session_state.console_logs.append(
                            f"[{t_str}] Stage 1 (WideResNet-50): Score {s1_res['raw_score']:.4f} < {s1_res['threshold']:.3f} &rarr; PASS (Nominal Specimen)"
                        )
                    st.rerun()
        else:
            # Check current conveyor item
            curr_inspect_list = st.session_state.get("custom_inspect_images", inspection_images)
            if curr_inspect_list:
                curr_img_path = curr_inspect_list[st.session_state.conveyor_index % len(curr_inspect_list)]
                test_pil = Image.open(curr_img_path).convert("RGB")
                fname = Path(curr_img_path).name
                t_str = time.strftime("%H:%M:%S")
                
                s1_res = st.session_state.stage1_model.predict(test_pil)
                if s1_res["is_flagged"]:
                    s2_res = st.session_state.stage2_model.verify(test_pil)
                    st.session_state.console_logs.append(
                        f"[{t_str}] Checked {fname}: FLAGGED (S1: {s1_res['raw_score']:.3f}, S2: {s2_res['verifier_score']:.3f} - {s2_res['verdict']})"
                    )
                else:
                    st.session_state.console_logs.append(
                        f"[{t_str}] Checked {fname}: PASS (Nominal, Score: {s1_res['raw_score']:.3f})"
                    )
                st.rerun()

with card_col2:
    real_logs = [log for log in st.session_state.console_logs if log != "Waiting for an image..."]
    if not real_logs:
        console_text = "Waiting for an image..."
    else:
        console_text = "<br>".join(real_logs[-8:])
        
    st.markdown(f"""
    <div class="white-card">
        <span class="card-label">CONSOLE</span>
        <div class="console-box">
            {console_text}
        </div>
    </div>
    """, unsafe_allow_html=True)


# Auto-fit models on first load if not already done
if not st.session_state.normal_fit_done:
    normal_imgs = scan_images(normal_path)
    if normal_imgs:
        with st.spinner("Initializing models on normal training baseline..."):
            try:
                s1 = WideResNetPatchCore(coreset_sampling_ratio=0.10)
                s1.fit(normal_imgs)
                st.session_state.stage1_model = s1
                
                s2 = DINOv2Verifier(coreset_sampling_ratio=0.10)
                s2.fit(normal_imgs)
                st.session_state.stage2_model = s2
                st.session_state.normal_fit_done = True
            except Exception as e:
                st.warning(f"Note: Click 'Fit Models on Normal Images' in the sidebar to initialize ({e}).")


# Gather test images (from uploaded ZIP if available, otherwise from folder path)
if st.session_state.get("custom_inspect_images"):
    inspection_images = st.session_state.custom_inspect_images
else:
    inspection_images = scan_images(inspect_path)


# Tabs for Main View
tab1, tab2, tab3, tab4 = st.tabs([
    "🔄 Animated Conveyor Stream",
    "📊 Severity & Distribution Shift",
    "👤 Human Review Queue",
    "📜 Inspection Audit Log"
])


# ==========================================
# Tab 1: Animated Conveyor Stream
# ==========================================
with tab1:
    if not inspection_images:
        st.warning(f"No inspection images found in `{inspect_path}`. Please verify your folder path.")
    elif not st.session_state.normal_fit_done:
        st.info("👈 Please fit models using normal training images in the sidebar first.")
    else:
        # Control Buttons
        col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns([2, 1.5, 1.5, 2.5])
        with col_ctrl1:
            run_anim_btn = st.button("⚡ Play Full Animation of All Images", use_container_width=True, type="primary")
        with col_ctrl2:
            next_btn = st.button("⏭ Next Item", use_container_width=True)
            if next_btn:
                st.session_state.conveyor_index = (st.session_state.conveyor_index + 1) % len(inspection_images)
        with col_ctrl3:
            prev_btn = st.button("⏮ Prev Item", use_container_width=True)
            if prev_btn:
                st.session_state.conveyor_index = (st.session_state.conveyor_index - 1) % len(inspection_images)
        with col_ctrl4:
            if st.button("🔄 Reset Inspection Counters", use_container_width=True):
                st.session_state.evaluator.reset()
                st.session_state.review_queue = []
                st.session_state.processed_results = []
                st.session_state.conveyor_index = 0
                st.session_state.prediction_cache = {}
                st.rerun()

        # Operational Counters Row Placeholder
        counters_slot = st.empty()
        
        def render_counters():
            metrics = st.session_state.evaluator.get_metrics()
            passed_count = sum(1 for r in st.session_state.processed_results if not r["stage1_flagged"])
            flagged_count = sum(1 for r in st.session_state.processed_results if r["stage1_flagged"])
            
            with counters_slot.container():
                c1, c2, c3, c4, c5, c6 = st.columns(6)
                with c1:
                    st.markdown(f'<div class="metric-card"><div class="metric-value">{len(st.session_state.processed_results)}</div><div class="metric-label">Total Inspected</div></div>', unsafe_allow_html=True)
                with c2:
                    st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#1A6937;">{passed_count}</div><div class="metric-label">Passed (Nominal)</div></div>', unsafe_allow_html=True)
                with c3:
                    st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#BF5E00;">{flagged_count}</div><div class="metric-label">Flagged to Stage 2</div></div>', unsafe_allow_html=True)
                with c4:
                    st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#B8201D;">{metrics["defects_caught"]}</div><div class="metric-label">Defects Caught (TP)</div></div>', unsafe_allow_html=True)
                with c5:
                    st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#9C5700;">{metrics["false_alarms"]}</div><div class="metric-label">False Alarms (FP)</div></div>', unsafe_allow_html=True)
                with c6:
                    st.markdown(f'<div class="metric-card"><div class="metric-value" style="color:#1765CC;">{metrics["accuracy"]}%</div><div class="metric-label">Ground-Truth Acc</div></div>', unsafe_allow_html=True)

        render_counters()
        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Inspection Station Display Container
        station_slot = st.empty()

        def render_station(idx: int):
            img_path = inspection_images[idx]
            fname = Path(img_path).name
            pred = get_or_compute_prediction(img_path)
            
            # Queue to review if flagged
            if pred["is_flagged"]:
                already_queued = any(item["image_name"] == fname for item in st.session_state.review_queue)
                if not already_queued:
                    st.session_state.review_queue.append({
                        "image_name": fname,
                        "image_path": img_path,
                        "pil_image": pred["pil_img"],
                        "stage1_res": pred["s1_res"],
                        "stage2_res": pred["s2_res"],
                        "explanation": pred["explanation"],
                        "priority": pred["s2_res"]["priority"] if pred["s2_res"] else 2,
                        "timestamp": time.strftime("%H:%M:%S")
                    })
                    st.session_state.review_queue.sort(key=lambda x: x["priority"])
                    
            # Record in processed results
            already_processed = any(r["image_name"] == fname for r in st.session_state.processed_results)
            if not already_processed:
                st.session_state.evaluator.record_prediction(img_path, pred["is_flagged"])
                st.session_state.processed_results.append({
                    "image_name": fname,
                    "image_path": img_path,
                    "stage1_score": pred["s1_res"]["raw_score"],
                    "stage1_severity": pred["s1_res"]["severity"],
                    "stage1_flagged": pred["is_flagged"],
                    "stage2_verdict": pred["s2_res"]["verdict"] if pred["s2_res"] else "N/A (Passed S1)",
                    "stage2_score": pred["s2_res"]["verifier_score"] if pred["s2_res"] else 0.0,
                    "ground_truth": is_ground_truth_good(img_path)
                })

            with station_slot.container():
                st.markdown(f"**Inspection Station — Item {idx + 1} of {len(inspection_images)}:** `{fname}`")
                v1, v2, v3 = st.columns(3)
                with v1:
                    st.markdown("##### 📷 Live Conveyor Scan")
                    st.image(pred["scan_img"], use_container_width=True)
                    if pred["is_flagged"]:
                        st.markdown('<span class="badge-flagged">⚠️ FLAGGED &rarr; Sent to Stage 2</span>', unsafe_allow_html=True)
                    else:
                        st.markdown('<span class="badge-pass">✅ PASS — Nominal Specimen</span>', unsafe_allow_html=True)
                        
                with v2:
                    st.markdown("##### ⚡ Stage 1 (WideResNet-50)")
                    st.image(pred["s1_overlay"], use_container_width=True)
                    sev = pred["s1_res"]["severity"]
                    sev_color = "#B8201D" if sev == "Critical" else ("#BF5E00" if sev == "Moderate" else ("#9C5700" if sev == "Minor" else "#1A6937"))
                    st.markdown(
                        f"**Score:** `{pred['s1_res']['raw_score']:.4f}` (Thresh: `{pred['s1_res']['threshold']:.3f}`)<br>"
                        f"**Severity:** <span style='color:{sev_color}; font-weight:700;'>{sev}</span><br>"
                        f"**Defect Area:** `{pred['s1_res']['defect_area_pct']}%`",
                        unsafe_allow_html=True
                    )
                    
                with v3:
                    st.markdown("##### 🔬 Stage 2 (DINOv2 High-Res)")
                    if pred["s2_res"] is not None:
                        st.image(pred["s2_overlay"], use_container_width=True)
                        v_code = pred["s2_res"]["verdict_code"]
                        b_cls = "badge-confirmed" if v_code == "CONFIRMED" else ("badge-uncertain" if v_code == "UNCERTAIN" else "badge-cleared")
                        st.markdown(
                            f"**Verifier Score:** `{pred['s2_res']['verifier_score']:.4f}` (Thresh: `{pred['s2_res']['verifier_threshold']:.3f}`)<br>"
                            f"**Verdict:** <span class='{b_cls}'>{pred['s2_res']['verdict']}</span>",
                            unsafe_allow_html=True
                        )
                        if pred.get("explanation"):
                            st.caption(f"💡 *{pred['explanation']['explanation']}*")
                    else:
                        blank = np.ones((224, 224, 3), dtype=np.uint8) * 248
                        st.image(blank, use_container_width=True)
                        st.info("Item passed Stage 1 with high confidence. Stage 2 verification bypassed for line speed.")

        # If User Clicked "Play Full Animation of All Images"
        if run_anim_btn:
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            for i, p in enumerate(inspection_images):
                progress_bar.progress((i + 1) / len(inspection_images))
                status_text.caption(f"Scanning item {i + 1} of {len(inspection_images)}: `{Path(p).name}`...")
                render_station(i)
                render_counters()
                time.sleep(conveyor_speed)
            status_text.empty()
            progress_bar.empty()
            st.session_state.conveyor_index = len(inspection_images) - 1
            st.rerun()
        else:
            curr_idx = st.session_state.conveyor_index % len(inspection_images)
            render_station(curr_idx)
            render_counters()

        # Conveyor Filmstrip of All Images
        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
        st.markdown(f"##### 📦 Conveyor Filmstrip — All {len(inspection_images)} Images from Dataset / Zip")
        
        filmstrip_items = []
        for i, p in enumerate(inspection_images):
            pred = get_or_compute_prediction(p)
            f_name = Path(p).name
            is_active = (i == (st.session_state.conveyor_index % len(inspection_images)))
            active_border = "border: 2px solid #387B54;" if is_active else "border: 1px solid #D5E8DC;"
            badge_html = '<span style="color:#1A6937; font-weight:700; font-size:11px;">PASS</span>' if not pred["is_flagged"] else '<span style="color:#BF5E00; font-weight:700; font-size:11px;">FLAGGED</span>'
            
            filmstrip_items.append(f"""
            <div style="flex:0 0 120px; background:#FFFFFF; {active_border} border-radius:10px; padding:8px; text-align:center; box-shadow:0 2px 6px rgba(0,0,0,0.03);">
                <img src="{pred['thumb_b64']}" style="width:100%; height:80px; object-fit:contain; border-radius:6px; margin-bottom:6px;">
                <div style="font-size:10.5px; font-weight:600; color:#214432; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="{f_name}">{f_name}</div>
                <div style="margin-top:2px;">{badge_html}</div>
            </div>
            """)
            
        st.markdown(f"""
        <div style="display:flex; gap:12px; overflow-x:auto; padding:12px 6px; background:#F7FCF9; border:1px solid #D8EADC; border-radius:12px;">
            {''.join(filmstrip_items)}
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# Tab 2: Severity & Distribution Shift
# ==========================================
with tab2:
    st.markdown("### 📈 Production Analytics & Environmental Drift")
    
    if not st.session_state.processed_results:
        st.info("Run the conveyor stream to generate telemetry data for analytics.")
    else:
        df_results = pd.DataFrame(st.session_state.processed_results)
        
        ch_col1, ch_col2 = st.columns(2)
        
        with ch_col1:
            st.markdown("##### Anomaly Score Distribution vs Threshold")
            fig_scatter = px.scatter(
                df_results,
                x=df_results.index,
                y="stage1_score",
                color="stage1_severity",
                hover_data=["image_name", "stage2_verdict"],
                title="Stage 1 Anomaly Scores Across Conveyor Stream",
                labels={"x": "Inspection Sequence", "stage1_score": "PatchCore Anomaly Score"},
                color_discrete_map={
                    "Nominal (Pass)": "#2E7D32",
                    "Minor": "#F57C00",
                    "Moderate": "#E65100",
                    "Critical": "#C62828"
                }
            )
            if st.session_state.stage1_model:
                fig_scatter.add_hline(
                    y=st.session_state.stage1_model.threshold,
                    line_dash="dash",
                    line_color="#D32F2F",
                    annotation_text=f"Threshold ({st.session_state.stage1_model.threshold:.3f})"
                )
            st.plotly_chart(fig_scatter, use_container_width=True)
            
        with ch_col2:
            st.markdown("##### Severity Breakdown")
            sev_counts = df_results["stage1_severity"].value_counts().reset_index()
            sev_counts.columns = ["Severity", "Count"]
            fig_pie = px.pie(
                sev_counts,
                names="Severity",
                values="Count",
                title="Defect Severity Proportion",
                color="Severity",
                color_discrete_map={
                    "Nominal (Pass)": "#2E7D32",
                    "Minor": "#F57C00",
                    "Moderate": "#E65100",
                    "Critical": "#C62828"
                }
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("---")
        # Distribution Shift Section
        st.markdown("##### 🌐 Open-Set Production Distribution Shift")
        shift_status = st.session_state.shift_detector.compute_shift(
            np.array([r["stage1_score"] for r in st.session_state.processed_results]).reshape(-1, 1)
        )
        
        sh_col1, sh_col2 = st.columns([1, 2])
        with sh_col1:
            st.metric(
                label="Environmental Drift Distance",
                value=f"{shift_status['shift_score']:.3f}",
                delta="Nominal" if not shift_status['is_shifted'] else "Shift Detected",
                delta_color="normal" if not shift_status['is_shifted'] else "inverse"
            )
        with sh_col2:
            if shift_status['is_shifted']:
                st.error("⚠️ Significant production distribution shift detected! Ambient lighting, camera misalignment, or material variance may have occurred.")
            else:
                st.success("✅ Production stream aligns with nominal baseline distribution. No distribution shift detected.")


# ==========================================
# Tab 3: Human Review Queue
# ==========================================
with tab3:
    st.markdown("### 👤 Human Review Queue (Priority Sorted)")
    st.caption("Stage 2 flagged items ranked by priority: Confirmed Defects &rarr; Uncertain &rarr; Cleared False Alarms.")
    
    if not st.session_state.review_queue:
        st.success("🎉 No items currently pending human review! Queue is clear.")
    else:
        st.markdown(f"**Items Awaiting Review:** `{len(st.session_state.review_queue)}`")
        
        items_to_remove = []
        for i, item in enumerate(st.session_state.review_queue):
            v_code = item["stage2_res"]["verdict_code"]
            badge_class = "badge-confirmed" if v_code == "CONFIRMED" else ("badge-uncertain" if v_code == "UNCERTAIN" else "badge-cleared")
            
            with st.container():
                st.markdown(f"""
                <div class="review-item-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                        <h4 style="margin:0; color:#1F362B;">📦 {item['image_name']} <span class="{badge_class}" style="margin-left:10px;">{item['stage2_res']['verdict']}</span></h4>
                        <span style="font-size:12px; color:#6B8B7B;">Queued at {item['timestamp']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                r_c1, r_c2, r_c3, r_c4 = st.columns([2, 2, 2, 3])
                
                with r_c1:
                    st.caption("Original Specimen")
                    st.image(item["pil_image"], use_container_width=True)
                    
                with r_c2:
                    st.caption("Stage 1 (WideResNet-50)")
                    s1_over, _ = create_heatmap_overlay(item["pil_image"], item["stage1_res"]["heatmap"])
                    st.image(s1_over, use_container_width=True)
                    st.caption(f"Score: `{item['stage1_res']['raw_score']:.3f}` | Severity: **{item['stage1_res']['severity']}**")
                    
                with r_c3:
                    st.caption("Stage 2 (DINOv2 High-Res)")
                    s2_over, _ = create_heatmap_overlay(item["pil_image"], item["stage2_res"]["verifier_heatmap"])
                    st.image(s2_over, use_container_width=True)
                    st.caption(f"Score: `{item['stage2_res']['verifier_score']:.3f}` | **{item['stage2_res']['verdict']}**")
                    
                with r_c4:
                    st.markdown("##### 📝 VLM Diagnostic Telemetry")
                    if item.get("explanation"):
                        st.write(item["explanation"]["explanation"])
                        st.markdown(f"**Recommendation:** `{item['explanation']['recommendation']}`")
                        
                    notes = st.text_input("Reviewer Notes", key=f"notes_{i}_{item['image_name']}", placeholder="e.g. Tolerable surface blemish")
                    
                    btn_col1, btn_col2 = st.columns(2)
                    with btn_col1:
                        if st.button("✅ Accept Component", key=f"acc_{i}_{item['image_name']}", use_container_width=True):
                            st.session_state.audit_logger.log_decision(
                                image_name=item["image_name"],
                                image_path=item["image_path"],
                                stage1_score=item["stage1_res"]["raw_score"],
                                stage1_severity=item["stage1_res"]["severity"],
                                stage2_verdict=item["stage2_res"]["verdict"],
                                stage2_score=item["stage2_res"]["verifier_score"],
                                decision="ACCEPTED",
                                notes=notes
                            )
                            items_to_remove.append(i)
                            st.toast(f"Accepted {item['image_name']} - Decision logged.")
                            st.rerun()
                            
                    with btn_col2:
                        if st.button("❌ Reject Component", key=f"rej_{i}_{item['image_name']}", use_container_width=True, type="primary"):
                            st.session_state.audit_logger.log_decision(
                                image_name=item["image_name"],
                                image_path=item["image_path"],
                                stage1_score=item["stage1_res"]["raw_score"],
                                stage1_severity=item["stage1_res"]["severity"],
                                stage2_verdict=item["stage2_res"]["verdict"],
                                stage2_score=item["stage2_res"]["verifier_score"],
                                decision="REJECTED",
                                notes=notes
                            )
                            items_to_remove.append(i)
                            st.toast(f"Rejected {item['image_name']} - Decision logged.")
                            st.rerun()
                            
                st.markdown("---")

        # Clean processed items from queue
        if items_to_remove:
            for idx in sorted(items_to_remove, reverse=True):
                st.session_state.review_queue.pop(idx)
            st.rerun()


# ==========================================
# Tab 4: Audit Log
# ==========================================
with tab4:
    st.markdown("### 📜 Human Operator Decision Audit Log")
    st.caption("Immutable record of operator decisions on flagged inspection items.")
    
    logs = st.session_state.audit_logger.get_logs()
    if not logs:
        st.info("No operator review decisions recorded yet.")
    else:
        df_logs = pd.DataFrame(logs)
        st.dataframe(df_logs, use_container_width=True)
        
        csv_data = df_logs.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Audit Log (CSV)",
            data=csv_data,
            file_name="prometheus_x_audit_log.csv",
            mime="text/csv"
        )
