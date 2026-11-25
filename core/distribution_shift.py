"""
Distribution Shift Detector & Audit Logger for PROMETHEUS-X.
Tracks environmental drift (lighting, camera shifts) and logs human operator decisions.
"""

import os
import json
import csv
import time
from datetime import datetime
import numpy as np
from typing import Dict, List, Any, Optional


class DistributionShiftDetector:
    """
    Detects production drift (e.g. ambient lighting shifts, camera misalignments, sensor degradation)
    by measuring distance in embedding space between baseline normal images and running stream.
    """
    def __init__(self, shift_threshold: float = 0.25):
        self.shift_threshold = shift_threshold
        self.baseline_mean: Optional[np.ndarray] = None
        self.baseline_std: Optional[np.ndarray] = None

    def fit_baseline(self, normal_embeddings: np.ndarray):
        if len(normal_embeddings) == 0:
            return
        self.baseline_mean = np.mean(normal_embeddings, axis=0)
        self.baseline_std = np.std(normal_embeddings, axis=0) + 1e-6

    def compute_shift(self, batch_embeddings: np.ndarray) -> Dict[str, Any]:
        if self.baseline_mean is None or len(batch_embeddings) == 0:
            return {
                "shift_score": 0.0,
                "is_shifted": False,
                "status": "Baseline not established"
            }
            
        current_mean = np.mean(batch_embeddings, axis=0)
        diff = (current_mean - self.baseline_mean) / self.baseline_std
        dist = float(np.linalg.norm(diff) / np.sqrt(len(diff)))
        
        is_shifted = dist > self.shift_threshold
        return {
            "shift_score": round(dist, 4),
            "is_shifted": bool(is_shifted),
            "threshold": self.shift_threshold,
            "status": "Distribution Shift Detected (Check Lighting/Camera!)" if is_shifted else "Nominal Production Environment"
        }


class AuditLogger:
    """
    Persistent audit logger for all human review decisions (Accept / Reject).
    Saved to results/audit_log.json and results/audit_log.csv
    """
    def __init__(self, log_dir: str = "results"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.json_path = os.path.join(self.log_dir, "review_audit_log.json")
        self.csv_path = os.path.join(self.log_dir, "review_audit_log.csv")
        self._init_files()

    def _init_files(self):
        if not os.path.exists(self.json_path):
            with open(self.json_path, "w") as f:
                json.dump([], f, indent=2)
                
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Timestamp", "Image_Name", "Image_Path", "Stage1_Score", 
                    "Stage1_Severity", "Stage2_Verdict", "Stage2_Score", 
                    "Human_Decision", "Reviewer_Notes"
                ])

    def log_decision(
        self,
        image_name: str,
        image_path: str,
        stage1_score: float,
        stage1_severity: str,
        stage2_verdict: str,
        stage2_score: float,
        decision: str,  # "ACCEPTED" or "REJECTED"
        notes: str = ""
    ) -> Dict[str, Any]:
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "image_name": image_name,
            "image_path": image_path,
            "stage1_score": round(float(stage1_score), 4),
            "stage1_severity": stage1_severity,
            "stage2_verdict": stage2_verdict,
            "stage2_score": round(float(stage2_score), 4),
            "human_decision": decision.upper(),
            "reviewer_notes": notes
        }
        
        # Append to JSON
        try:
            with open(self.json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data.append(entry)
            with open(self.json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Audit log JSON error: {e}")
            
        # Append to CSV
        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    entry["timestamp"], entry["image_name"], entry["image_path"],
                    entry["stage1_score"], entry["stage1_severity"], entry["stage2_verdict"],
                    entry["stage2_score"], entry["human_decision"], entry["reviewer_notes"]
                ])
        except Exception as e:
            print(f"Audit log CSV error: {e}")
            
        return entry

    def get_logs(self) -> List[Dict[str, Any]]:
        try:
            if os.path.exists(self.json_path):
                with open(self.json_path, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            pass
        return []
