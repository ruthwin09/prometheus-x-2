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

# Set Page Config
st.set_page_config(
    page_title="PROMETHEUS-X | Industrial Anomaly Inspection",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Soft Sage / Modern Industrial Design matching user aesthetic
st.markdown("""
<style>
    /* Main Background & Typography */
    .stApp {
        background-color: #F3F7F4;
        color: #1F362B;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
    }
    
    /* Header Card */
    .header-box {
        background: #FFFFFF;
        border: 1px solid #D8E6DD;
        border-radius: 12px;
        padding: 20px 28px;
        margin-bottom: 22px;
        box-shadow: 0 2px 10px rgba(31, 54, 43, 0.04);
    }
    .header-title {
        font-size: 28px;
        font-weight: 700;
        color: #1F362B;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .header-subtitle {
        font-size: 14px;
        color: #557564;
        margin-top: 6px;
        margin-bottom: 0;
    }
    
    /* Metric Cards */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #DCE8E1;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.03);
        text-align: center;
    }
    .metric-value {
        font-size: 26px;
        font-weight: 700;
        color: #244C38;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 12px;
        font-weight: 600;
        color: #648473;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }
    
    /* Status Badges */
    .badge-pass {
        background-color: #E6F7EC;
        color: #137333;
        border: 1px solid #C4EED0;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-flagged {
        background-color: #FFF3E0;
        color: #D96800;
        border: 1px solid #FFE0B2;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-confirmed {
        background-color: #FCE8E6;
        color: #C5221F;
        border: 1px solid #FAD2CF;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-uncertain {
        background-color: #FEF7E0;
        color: #B06000;
        border: 1px solid #FEEFC3;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    .badge-cleared {
        background-color: #E8F0FE;
        color: #1A73E8;
        border: 1px solid #D2E3FC;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 13px;
    }
    
    /* Review Queue Card */
    .review-item-card {
        background: #FFFFFF;
        border: 1px solid #D8E6DD;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 18px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #EBF2ED;
        border-right: 1px solid #D5E3DB;
    }
    
    /* Button Styles */
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.15s ease-in-out;
    }
</style>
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
# Main Header
# ==========================================
st.markdown("""
<div class="header-box">
    <h1 class="header-title">🍃 PROMETHEUS-X</h1>
    <p class="header-subtitle">
        Photo &rarr; quick check &rarr; closer look &rarr; a person decides. Trained on good images only.
    </p>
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


# Gather test images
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
        col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns([1.5, 1.5, 1.5, 3.5])
        with col_ctrl1:
            if st.button("▶ Start Stream", use_container_width=True, type="primary"):
                st.session_state.is_running = True
        with col_ctrl2:
            if st.button("⏸ Pause Stream", use_container_width=True):
                st.session_state.is_running = False
        with col_ctrl3:
            if st.button("⏭ Next Item", use_container_width=True):
                st.session_state.conveyor_index = (st.session_state.conveyor_index + 1) % len(inspection_images)
        with col_ctrl4:
            if st.button("🔄 Reset Inspection Counters", use_container_width=True):
                st.session_state.evaluator.reset()
                st.session_state.review_queue = []
                st.session_state.processed_results = []
                st.session_state.conveyor_index = 0
                st.rerun()

        # Operational Counters Row
        metrics = st.session_state.evaluator.get_metrics()
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        
        passed_count = sum(1 for r in st.session_state.processed_results if not r["stage1_flagged"])
        flagged_count = sum(1 for r in st.session_state.processed_results if r["stage1_flagged"])

        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(st.session_state.processed_results)}</div>
                <div class="metric-label">Total Inspected</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#137333;">{passed_count}</div>
                <div class="metric-label">Passed (Nominal)</div>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#D96800;">{flagged_count}</div>
                <div class="metric-label">Flagged to Stage 2</div>
            </div>
            """, unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#C5221F;">{metrics['defects_caught']}</div>
                <div class="metric-label">Defects Caught (TP)</div>
            </div>
            """, unsafe_allow_html=True)
        with c5:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#B06000;">{metrics['false_alarms']}</div>
                <div class="metric-label">False Alarms (FP)</div>
            </div>
            """, unsafe_allow_html=True)
        with c6:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color:#1A73E8;">{metrics['accuracy']}%</div>
                <div class="metric-label">Ground-Truth Acc</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        # Active Item Processing
        curr_idx = st.session_state.conveyor_index % len(inspection_images)
        current_img_path = inspection_images[curr_idx]
        current_pil = Image.open(current_img_path).convert("RGB")
        current_fname = Path(current_img_path).name

        # Inference: Stage 1
        res_s1 = st.session_state.stage1_model.predict(current_pil)
        is_flagged = res_s1["is_flagged"]
        
        # Inference: Stage 2 (if flagged)
        res_s2 = None
        explanation = None
        if is_flagged:
            res_s2 = st.session_state.stage2_model.verify(current_pil)
            explanation = st.session_state.vlm_explainer.explain(
                pil_image=current_pil,
                heatmap_norm=res_s1["heatmap"],
                stage1_score=res_s1["raw_score"],
                stage1_severity=res_s1["severity"],
                stage2_verdict=res_s2["verdict"],
                stage2_score=res_s2["verifier_score"]
            )
            
            # Add to review queue if not already queued
            already_queued = any(item["image_name"] == current_fname for item in st.session_state.review_queue)
            if not already_queued:
                st.session_state.review_queue.append({
                    "image_name": current_fname,
                    "image_path": current_img_path,
                    "pil_image": current_pil,
                    "stage1_res": res_s1,
                    "stage2_res": res_s2,
                    "explanation": explanation,
                    "priority": res_s2["priority"],
                    "timestamp": time.strftime("%H:%M:%S")
                })
                # Sort by priority: Confirmed (1) -> Uncertain (2) -> Cleared (3)
                st.session_state.review_queue.sort(key=lambda x: x["priority"])

        # Record in history if newly processed
        already_processed = any(r["image_name"] == current_fname for r in st.session_state.processed_results)
        if not already_processed:
            st.session_state.evaluator.record_prediction(
                image_path=current_img_path,
                is_anomaly_predicted=is_flagged
            )
            st.session_state.processed_results.append({
                "image_name": current_fname,
                "image_path": current_img_path,
                "stage1_score": res_s1["raw_score"],
                "stage1_severity": res_s1["severity"],
                "stage1_flagged": is_flagged,
                "stage2_verdict": res_s2["verdict"] if res_s2 else "N/A (Passed S1)",
                "stage2_score": res_s2["verifier_score"] if res_s2 else 0.0,
                "ground_truth": is_ground_truth_good(current_img_path)
            })

        # Display Inspection Station
        st.markdown(f"**Inspection Station — Item {curr_idx + 1} of {len(inspection_images)}:** `{current_fname}`")
        
        # Tri-view or dual-view display
        v_col1, v_col2, v_col3 = st.columns(3)
        
        # View 1: Conveyor Camera with Scan Line & Bounding Boxes
        with v_col1:
            st.markdown("##### 📷 Live Conveyor Scan")
            scan_img = create_scan_overlay(current_pil, scan_pct=0.55, is_flagged=is_flagged)
            st.image(scan_img, use_container_width=True)
            
            if is_flagged:
                st.markdown('<span class="badge-flagged">⚠️ FLAGGED &rarr; Sent to Stage 2</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="badge-pass">✅ PASS — Nominal Specimen</span>', unsafe_allow_html=True)
                
        # View 2: Stage 1 WideResNet-50 Localization & Severity
        with v_col2:
            st.markdown("##### ⚡ Stage 1 (WideResNet-50)")
            s1_overlay, s1_bboxes = create_heatmap_overlay(current_pil, res_s1["heatmap"], alpha=0.45)
            st.image(s1_overlay, use_container_width=True)
            
            sev = res_s1["severity"]
            sev_color = "#C5221F" if sev == "Critical" else ("#D96800" if sev == "Moderate" else ("#B06000" if sev == "Minor" else "#137333"))
            st.markdown(
                f"**Score:** `{res_s1['raw_score']:.4f}` (Thresh: `{res_s1['threshold']:.3f}`)<br>"
                f"**Severity:** <span style='color:{sev_color}; font-weight:700;'>{sev}</span><br>"
                f"**Defect Area:** `{res_s1['defect_area_pct']}%`",
                unsafe_allow_html=True
            )

        # View 3: Stage 2 DINOv2 High-Resolution Verifier
        with v_col3:
            st.markdown("##### 🔬 Stage 2 (DINOv2 High-Res)")
            if res_s2 is not None:
                s2_overlay, _ = create_heatmap_overlay(current_pil, res_s2["verifier_heatmap"], alpha=0.45)
                st.image(s2_overlay, use_container_width=True)
                
                v_code = res_s2["verdict_code"]
                badge_class = "badge-confirmed" if v_code == "CONFIRMED" else ("badge-uncertain" if v_code == "UNCERTAIN" else "badge-cleared")
                
                st.markdown(
                    f"**Verifier Score:** `{res_s2['verifier_score']:.4f}` (Thresh: `{res_s2['verifier_threshold']:.3f}`)<br>"
                    f"**Verdict:** <span class='{badge_class}'>{res_s2['verdict']}</span>",
                    unsafe_allow_html=True
                )
                if explanation:
                    st.caption(f"💡 *{explanation['explanation']}*")
            else:
                blank = np.ones((224, 224, 3), dtype=np.uint8) * 245
                st.image(blank, use_container_width=True)
                st.info("Item passed Stage 1 with high confidence. Stage 2 verification bypassed for line speed.")

        # Stream Loop Handling
        if st.session_state.is_running:
            time.sleep(conveyor_speed)
            st.session_state.conveyor_index = (st.session_state.conveyor_index + 1) % len(inspection_images)
            st.rerun()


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
