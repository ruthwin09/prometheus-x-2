"""
Stage 1: Fast Anomaly Detector using Pretrained WideResNet-50 with PatchCore Memory Bank.
Fitted on normal images only.
Outputs:
- Anomaly score
- Pixel-level localization heatmap
- Severity rating (Minor, Moderate, Critical)
- Dynamic threshold calibrated from held-out normal images
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from scipy.ndimage import gaussian_filter


class WideResNetPatchCore:
    def __init__(self, device: Optional[str] = None, coreset_sampling_ratio: float = 0.1):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.coreset_sampling_ratio = coreset_sampling_ratio
        self.img_size = 224
        
        # Load Pretrained WideResNet-50
        self.model = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
            
        # Hook layer2 and layer3
        self.features: Dict[str, torch.Tensor] = {}
        self._register_hooks()
        
        self.transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        
        self.memory_bank: Optional[torch.Tensor] = None
        self.threshold: float = 0.5
        self.min_score: float = 0.0
        self.max_score: float = 1.0
        self.held_out_scores: List[float] = []
        self.is_fitted: bool = False

    def _register_hooks(self):
        def hook_layer2(module, inp, out):
            self.features["layer2"] = out
            
        def hook_layer3(module, inp, out):
            self.features["layer3"] = out

        self.model.layer2[-1].register_forward_hook(hook_layer2)
        self.model.layer3[-1].register_forward_hook(hook_layer3)

    def extract_patch_features(self, img_tensor: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Extract multi-scale patch embeddings from WideResNet-50 layer2 and layer3.
        Aggregates layer2 (512-dim, 28x28) and layer3 (1024-dim, 14x14) into 1536-dim patch tokens.
        """
        self.features.clear()
        img_tensor = img_tensor.to(self.device)
        if img_tensor.ndim == 3:
            img_tensor = img_tensor.unsqueeze(0)
            
        with torch.no_grad():
            _ = self.model(img_tensor)
            
        f_layer2 = self.features["layer2"]  # [B, 512, 28, 28]
        f_layer3 = self.features["layer3"]  # [B, 1024, 14, 14]
        
        # Spatial pooling / upsampling layer3 to layer2 grid size (28x28)
        f_layer3_up = F.interpolate(f_layer3, size=f_layer2.shape[-2:], mode="bilinear", align_corners=False)
        
        # Concatenate multi-scale representations -> [B, 1536, 28, 28]
        concat_features = torch.cat([f_layer2, f_layer3_up], dim=1)
        
        B, C, H, W = concat_features.shape
        # Locally neighborhood aggregate with adaptive avg pool
        concat_features = F.avg_pool2d(concat_features, kernel_size=3, stride=1, padding=1)
        
        # Reshape to [B * H * W, C]
        patch_features = concat_features.permute(0, 2, 3, 1).reshape(-1, C)
        # Normalize embeddings
        patch_features = F.normalize(patch_features, p=2, dim=-1)
        
        return patch_features, (H, W)

    def fit(self, normal_image_paths: List[str], held_out_ratio: float = 0.2) -> Dict[str, Any]:
        """
        Fit PatchCore memory bank strictly on normal images only.
        Splits held-out normal images to calibrate the anomaly threshold.
        """
        if not normal_image_paths:
            raise ValueError("No normal image paths provided to fit Stage 1 model.")
            
        n_total = len(normal_image_paths)
        if n_total > 4 and held_out_ratio > 0:
            n_held_out = max(1, int(n_total * held_out_ratio))
            train_paths = normal_image_paths[:-n_held_out]
            val_paths = normal_image_paths[-n_held_out:]
        else:
            train_paths = normal_image_paths
            val_paths = normal_image_paths[:max(1, min(3, n_total))]
            
        all_patches = []
        for p in train_paths:
            try:
                pil_img = Image.open(p).convert("RGB")
                img_t = self.transform(pil_img)
                patches, _ = self.extract_patch_features(img_t)
                all_patches.append(patches.cpu())
            except Exception as e:
                print(f"Warning: skipping image {p} during Stage 1 fit: {e}")
                
        if not all_patches:
            raise RuntimeError("Failed to extract patch features from any training image.")
            
        all_patches = torch.cat(all_patches, dim=0)  # [N_patches, 1536]
        
        # Coreset subsampling
        total_patches = all_patches.shape[0]
        subsample_size = max(500, min(2500, int(total_patches * self.coreset_sampling_ratio)))
        if total_patches > subsample_size:
            # Greedy approximate coreset or uniform random selection
            indices = torch.randperm(total_patches)[:subsample_size]
            self.memory_bank = all_patches[indices].to(self.device)
        else:
            self.memory_bank = all_patches.to(self.device)
            
        self.is_fitted = True
        
        # Calibrate threshold on held-out normal images
        val_scores = []
        for vp in val_paths:
            try:
                pil_img = Image.open(vp).convert("RGB")
                res = self.predict(pil_img, calibrate=False)
                val_scores.append(res["raw_score"])
            except Exception as e:
                print(f"Warning: error calibrating on {vp}: {e}")
                
        if val_scores:
            self.held_out_scores = val_scores
            max_val = float(max(val_scores))
            mean_val = float(np.mean(val_scores))
            std_val = float(np.std(val_scores)) if len(val_scores) > 1 else 0.005
            # Calibrate threshold from held-out normal images:
            # Set to comfortably clear maximum normal score and capture out-of-distribution variations
            self.threshold = float(max(max_val * 1.45, mean_val + 3.0 * std_val))
            self.min_score = float(min(val_scores))
            self.max_score = float(self.threshold * 3.0)
        else:
            self.threshold = 0.08
            self.min_score = 0.03
            self.max_score = 0.35
            
        return {
            "num_train_images": len(train_paths),
            "num_val_images": len(val_paths),
            "memory_bank_size": self.memory_bank.shape[0],
            "feature_dim": self.memory_bank.shape[1],
            "calibrated_threshold": round(self.threshold, 4),
            "val_scores": [round(s, 4) for s in val_scores]
        }

    def predict(self, pil_image: Image.Image, calibrate: bool = True) -> Dict[str, Any]:
        """
        Evaluate single image:
        Returns anomaly score, normalized heatmap, and severity level (Minor, Moderate, Critical).
        """
        if not self.is_fitted or self.memory_bank is None:
            raise RuntimeError("Stage 1 WideResNetPatchCore has not been fitted yet!")
            
        orig_w, orig_h = pil_image.size
        img_t = self.transform(pil_image)
        patches, (H, W) = self.extract_patch_features(img_t)
        patches = patches.to(self.device)
        
        # Compute cosine distance / Euclidean distance to nearest patch in memory bank
        # For normalized vectors: ||a - b||^2 = 2 - 2 (a . b)
        # We compute max cosine similarity -> min distance
        chunk_size = 512
        min_dists = []
        for i in range(0, patches.shape[0], chunk_size):
            p_chunk = patches[i:i + chunk_size]
            sim = torch.mm(p_chunk, self.memory_bank.t())  # [chunk, N_bank]
            max_sim, _ = sim.max(dim=1)
            dist = 1.0 - max_sim  # Cosine distance
            min_dists.append(dist)
            
        patch_dists = torch.cat(min_dists, dim=0).cpu().numpy()  # [H * W]
        
        # Reshape to 2D grid
        heatmap_grid = patch_dists.reshape(H, W)
        
        # Top-k patch score for image-level score (PatchCore scoring)
        topk_scores = np.sort(patch_dists)[-min(9, len(patch_dists)):]
        raw_score = float(np.mean(topk_scores))
        
        # Upsample heatmap to original image resolution
        heatmap_resized = F.interpolate(
            torch.from_numpy(heatmap_grid).unsqueeze(0).unsqueeze(0),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False
        ).squeeze().numpy()
        
        # Gaussian smoothing
        heatmap_smooth = gaussian_filter(heatmap_resized, sigma=4)
        
        # Normalization
        min_v = float(np.min(heatmap_smooth))
        max_v = float(np.max(heatmap_smooth))
        if max_v > min_v:
            heatmap_norm = (heatmap_smooth - min_v) / (max_v - min_v + 1e-8)
        else:
            heatmap_norm = np.zeros_like(heatmap_smooth)
            
        is_flagged = raw_score >= self.threshold
        
        # Calibrate severity level: Minor, Moderate, Critical
        severity = self._compute_severity(raw_score, is_flagged, heatmap_norm)
        
        # Confidence score %
        if is_flagged:
            conf = min(99.5, 50.0 + (raw_score - self.threshold) / (self.threshold * 1.5 + 1e-6) * 50.0)
        else:
            conf = max(50.0, 100.0 - (raw_score / (self.threshold + 1e-6)) * 50.0)
            
        return {
            "raw_score": round(raw_score, 4),
            "normalized_score": round(min(1.0, max(0.0, (raw_score - self.min_score) / (self.max_score - self.min_score + 1e-6))), 4),
            "is_flagged": bool(is_flagged),
            "threshold": round(self.threshold, 4),
            "severity": severity,
            "confidence": round(float(conf), 1),
            "heatmap": heatmap_norm,
            "defect_area_pct": round(float(np.mean(heatmap_norm > 0.6) * 100), 2)
        }

    def _compute_severity(self, score: float, is_flagged: bool, heatmap: np.ndarray) -> str:
        """
        Exact Severity Rules from PROMETHEUS-X Project Specification (Page 5 & 6):
        - CRITICAL: Defect area above 5 percent of the image, OR peak score above 2.0 times the threshold
        - MODERATE: Defect area above 1 percent, OR peak score above 1.5 times the threshold
        - MINOR: Anything else that is above the threshold
        - PASS: Score at or below the threshold
        """
        if not is_flagged:
            return "Nominal (Pass)"
            
        defect_area = float(np.mean(heatmap > 0.55) * 100)
        
        # Rule check relative to threshold
        if defect_area > 5.0 or score > (2.0 * self.threshold):
            return "Critical"
        elif defect_area > 1.0 or score > (1.5 * self.threshold):
            return "Moderate"
        else:
            return "Minor"
