"""
Dataset Loader & Ground-Truth Performance Evaluator for PROMETHEUS-X.
Supports:
- MVTec AD dataset format (category/train/good, category/test/good, category/test/defect_name)
- VisA dataset format
- Custom user image directories (normal images path, inspection images path)
- Live ground-truth metrics computation:
  If folder names include "good", detects:
  - Defects Caught (True Positives)
  - Missed Defects (False Negatives)
  - False Alarms (False Positives)
  - Correct Passes (True Negatives)
"""

import os
import glob
from typing import List, Dict, Tuple, Any, Optional
from PIL import Image


VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")


def scan_images(directory_path: str) -> List[str]:
    """Scan directory recursively for valid image files."""
    if not os.path.exists(directory_path):
        return []
        
    images = []
    for root, _, files in os.walk(directory_path):
        for f in files:
            if f.lower().endswith(VALID_EXTENSIONS):
                images.append(os.path.join(root, f))
                
    return sorted(images)


def is_ground_truth_good(image_path: str) -> Optional[bool]:
    """
    Checks if the image path represents a ground-truth normal item.
    Returns:
    - True if folder or file contains 'good' or 'nominal'
    - False if folder or file contains 'defect', 'bad', 'anomaly', 'crack', 'scratch', 'hole', etc.
    - None if cannot be determined
    """
    normalized = image_path.replace("\\", "/").lower()
    parts = normalized.split("/")
    
    # If any parent folder has "good" or "nominal"
    for p in parts[:-1]:
        if "good" in p or "nominal" in p:
            return True
            
    # If any parent folder has defect indicators
    defect_keywords = ["defect", "bad", "crack", "scratch", "oil", "hole", "cut", "stain", "chip", "gouge", "anomaly"]
    for p in parts[:-1]:
        if any(k in p for k in defect_keywords):
            return False
            
    # Check filename
    fname = parts[-1]
    if "good" in fname or "nominal" in fname:
        return True
    if any(k in fname for k in defect_keywords):
        return False
        
    return None


class PerformanceEvaluator:
    """
    Computes real-time industrial inspection metrics:
    - Defects Caught (True Positives): actual defect flagged/confirmed
    - Missed Defects (False Negatives): actual defect passed
    - False Alarms (False Positives): actual good flagged as defect
    - Correct Passes (True Negatives): actual good passed
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.tp = 0  # Defects Caught
        self.fn = 0  # Missed Defects
        self.fp = 0  # False Alarms
        self.tn = 0  # Correct Passes
        self.unknown = 0
        self.total_processed = 0

    def record_prediction(self, image_path: str, is_anomaly_predicted: bool):
        gt = is_ground_truth_good(image_path)
        self.total_processed += 1
        
        if gt is None:
            self.unknown += 1
            return
            
        is_actual_defect = not gt  # If not good, it's an actual defect
        
        if is_actual_defect and is_anomaly_predicted:
            self.tp += 1
        elif is_actual_defect and not is_anomaly_predicted:
            self.fn += 1
        elif not is_actual_defect and is_anomaly_predicted:
            self.fp += 1
        else: # not actual defect and not predicted anomaly
            self.tn += 1

    def get_metrics(self) -> Dict[str, Any]:
        precision = (self.tp / (self.tp + self.fp)) if (self.tp + self.fp) > 0 else 0.0
        recall = (self.tp / (self.tp + self.fn)) if (self.tp + self.fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        total_eval = self.tp + self.fn + self.fp + self.tn
        accuracy = ((self.tp + self.tn) / total_eval) if total_eval > 0 else 0.0
        
        return {
            "defects_caught": self.tp,
            "missed_defects": self.fn,
            "false_alarms": self.fp,
            "correct_passes": self.tn,
            "total_evaluated": total_eval,
            "unknown_gt": self.unknown,
            "accuracy": round(accuracy * 100, 2),
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2)
        }
