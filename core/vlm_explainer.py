"""
Vision-Language Diagnostic Reasoning & Edge Defect Explainer.
Generates concise, human-readable defect explanations for industrial review.
"""

import os
import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Any, Optional


class VLMExplainer:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")

    def explain(
        self,
        pil_image: Image.Image,
        heatmap_norm: np.ndarray,
        stage1_score: float,
        stage1_severity: str,
        stage2_verdict: str,
        stage2_score: float
    ) -> Dict[str, Any]:
        """
        Generate short text explanation for the verifier model output.
        Analyzes defect morphology, spatial distribution, color drift, and aspect ratios.
        """
        img_np = np.array(pil_image)
        h, w = img_np.shape[:2]
        total_pixels = h * w
        
        mask = (heatmap_norm >= 0.55).astype(np.uint8) * 255
        defect_pixels = int(np.sum(mask > 0))
        defect_area_pct = round((defect_pixels / total_pixels) * 100, 2)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        bboxes = []
        aspect_ratios = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 12:
                x, y, bw, bh = cv2.boundingRect(cnt)
                bboxes.append((x, y, bw, bh))
                aspect_ratios.append(max(bw, bh) / (min(bw, bh) + 1e-4))
                
        # Morphological classification
        if stage2_verdict == "Cleared (false alarm)":
            defect_type = "Illumination Glare / Minor Surface Reflection"
            explanation = (
                f"Stage 1 flagged low-contrast intensity variation (score: {stage1_score:.2f}), "
                f"but Stage 2 DINOv2 high-resolution analysis (score: {stage2_score:.2f}) cleared it as "
                f"specular reflection/harmless surface noise. No structural defect detected."
            )
            recommendation = "Auto-clear; safe for line release."
        elif stage2_verdict == "Uncertain":
            defect_type = "Sub-Threshold Micro-Anomaly"
            explanation = (
                f"Stage 1 identified borderline anomaly (score: {stage1_score:.2f}, {stage1_severity}), "
                f"and DINOv2 measured score {stage2_score:.2f} near the decision boundary. "
                f"Micro-blemish covering ~{defect_area_pct}% of surface area requires human visual confirmation."
            )
            recommendation = "Operator discretion required; verify tolerance specification."
        else: # Confirmed defect
            roi_mask = mask > 0
            is_brownish = False
            if np.any(roi_mask) and len(img_np.shape) == 3:
                r_vals = img_np[:, :, 0][roi_mask]
                b_vals = img_np[:, :, 2][roi_mask]
                is_brownish = (np.mean(r_vals) > np.mean(b_vals) + 15)
                
            max_aspect = max(aspect_ratios) if aspect_ratios else 1.0
            
            if is_brownish:
                defect_type = "Foreign Fluid Contamination / Oil Stain"
                pattern = "chromatic hue shift characteristic of hydrocarbon or chemical deposit"
            elif max_aspect > 2.8:
                defect_type = "Abrasive Surface Linear Scratch"
                pattern = f"elongated linear discontinuity (aspect ratio {max_aspect:.1f}:1)"
            elif defect_area_pct > 3.5:
                defect_type = "Structural Perimeter Fracture / Edge Void"
                pattern = f"broad continuous missing material segment ({defect_area_pct}% area)"
            else:
                defect_type = "Localized Surface Gouge / Indentation"
                pattern = f"high-contrast localized depth/texture depression ({defect_area_pct}% area)"
                
            explanation = (
                f"Dual-model consensus confirmed authentic {defect_type}. "
                f"Visual pattern exhibits {pattern}. "
                f"Stage 1 score: {stage1_score:.2f} ({stage1_severity}), Stage 2 DINOv2 score: {stage2_score:.2f}."
            )
            
            if stage1_severity == "Critical":
                recommendation = "Reject immediately; quarantine part to prevent line contamination."
            elif stage1_severity == "Moderate":
                recommendation = "Quarantine part for precision rework or dimensional check."
            else:
                recommendation = "Flag for secondary review or rework."
                
        return {
            "defect_type": defect_type,
            "explanation": explanation,
            "recommendation": recommendation,
            "defect_area_pct": defect_area_pct,
            "num_regions": len(bboxes),
            "bboxes": bboxes
        }
