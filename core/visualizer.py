"""
Visualization utilities for PROMETHEUS-X:
- Blends anomaly heatmaps onto original RGB images (Jet colormap)
- Draws localized defect bounding boxes
- Generates scan line overlay and comparison side-by-side composites
"""

import cv2
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional


def create_heatmap_overlay(
    pil_image: Image.Image,
    heatmap_norm: np.ndarray,
    alpha: float = 0.5,
    threshold: float = 0.55
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """
    Overlays a Jet colormap heatmap onto the image and identifies bounding boxes of anomalous clusters.
    Returns:
    - Blended RGB image (uint8)
    - List of bounding boxes [(x, y, w, h)]
    """
    img_rgb = np.array(pil_image.convert("RGB"))
    h, w = img_rgb.shape[:2]
    
    # Resize heatmap if shape differs
    if heatmap_norm.shape != (h, w):
        heatmap_resized = cv2.resize(heatmap_norm, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        heatmap_resized = heatmap_norm
        
    # Convert heatmap (0.0 to 1.0) to uint8 (0 to 255)
    heat_u8 = np.clip(heatmap_resized * 255, 0, 255).astype(np.uint8)
    color_map = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)
    
    # Alpha blend
    blended = cv2.addWeighted(img_rgb, 1.0 - alpha, color_map, alpha, 0)
    
    # Extract defect contours and draw bounding boxes
    mask = (heatmap_resized >= threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bboxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 10:
            x, y, bw, bh = cv2.boundingRect(cnt)
            bboxes.append((x, y, bw, bh))
            # Draw crisp bounding box
            cv2.rectangle(blended, (x, y), (x + bw, y + bh), (255, 30, 30), 2)
            
    return blended, bboxes


def create_scan_overlay(
    pil_image: Image.Image,
    scan_pct: float,
    is_flagged: bool = False
) -> np.ndarray:
    """
    Draws a dynamic scanning laser line and status border across the image.
    scan_pct: 0.0 to 1.0 (vertical position of laser sweep)
    """
    img = np.array(pil_image.convert("RGB")).copy()
    h, w = img.shape[:2]
    
    scan_y = int(np.clip(scan_pct, 0.0, 1.0) * (h - 1))
    
    # Color: Green for pass (0, 220, 100), Amber/Red for flagged (255, 140, 0)
    color = (255, 150, 20) if is_flagged else (40, 200, 110)
    
    # Draw laser sweep glow
    glow_half = 6
    y1 = max(0, scan_y - glow_half)
    y2 = min(h, scan_y + glow_half + 1)
    
    overlay = img.copy()
    cv2.rectangle(overlay, (0, y1), (w, y2), color, -1)
    img = cv2.addWeighted(img, 0.65, overlay, 0.35, 0)
    
    # Main laser line
    cv2.line(img, (0, scan_y), (w, scan_y), (255, 255, 255), 2)
    
    # Border
    border_color = (240, 130, 10) if is_flagged else (30, 190, 90)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), border_color, 4)
    
    return img
