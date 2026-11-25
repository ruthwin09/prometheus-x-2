"""
Stage 2: Verifier Model using DINOv2-based PatchCore at Higher Resolution.
Every image flagged in Stage 1 is sent to this model.
Outputs:
- Verdict: Confirmed defect, Uncertain, or Cleared (false alarm)
- Verifier anomaly score & Verifier heatmap
"""

import torch
import torch.nn.functional as F
import timm
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from scipy.ndimage import gaussian_filter


class DINOv2Verifier:
    def __init__(self, device: Optional[str] = None, high_res: int = 336, coreset_sampling_ratio: float = 0.15):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.high_res = high_res  # Higher resolution (e.g. 336x336 vs 224x224 in Stage 1)
        self.coreset_sampling_ratio = coreset_sampling_ratio
        
        # Load DINOv2 model with dynamic_img_size=True
        self.model = timm.create_model('vit_small_patch14_dinov2', pretrained=True, dynamic_img_size=True)
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
            
        self.transform = transforms.Compose([
            transforms.Resize((self.high_res, self.high_res)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        
        self.memory_bank: Optional[torch.Tensor] = None
        self.threshold: float = 0.45
        self.is_fitted: bool = False
        self.held_out_scores: List[float] = []

    def extract_patch_tokens(self, img_tensor: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Extract fine-grained vision transformer patch tokens from DINOv2.
        For 336x336 image, 336/14 = 24 -> 24x24 = 576 patch tokens of dimension 384.
        """
        img_tensor = img_tensor.to(self.device)
        if img_tensor.ndim == 3:
            img_tensor = img_tensor.unsqueeze(0)
            
        with torch.no_grad():
            feat = self.model.forward_features(img_tensor)  # [B, 1 + N_patches, 384]
            
        # Exclude CLS token (index 0)
        patch_tokens = feat[:, 1:, :]  # [B, N_patches, 384]
        grid_dim = int(round(np.sqrt(patch_tokens.shape[1])))
        
        patch_features = patch_tokens.squeeze(0)  # [N_patches, 384]
        patch_features = F.normalize(patch_features, p=2, dim=-1)
        
        return patch_features, (grid_dim, grid_dim)

    def fit(self, normal_image_paths: List[str], held_out_ratio: float = 0.2) -> Dict[str, Any]:
        """
        Fit DINOv2 memory bank on normal images at high resolution.
        """
        if not normal_image_paths:
            raise ValueError("No normal image paths provided to fit Stage 2 Verifier.")
            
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
                patches, _ = self.extract_patch_tokens(img_t)
                all_patches.append(patches.cpu())
            except Exception as e:
                print(f"Warning: skipping image {p} in Stage 2 fit: {e}")
                
        if not all_patches:
            raise RuntimeError("Failed to extract DINOv2 patch features from training images.")
            
        all_patches = torch.cat(all_patches, dim=0)  # [Total_patches, 384]
        
        total_patches = all_patches.shape[0]
        subsample_size = max(500, min(3000, int(total_patches * self.coreset_sampling_ratio)))
        if total_patches > subsample_size:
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
                res = self.verify(pil_img, calibrate=False)
                val_scores.append(res["verifier_score"])
            except Exception as e:
                print(f"Warning: error calibrating DINOv2 on {vp}: {e}")
                
        if val_scores:
            self.held_out_scores = val_scores
            max_val = float(max(val_scores))
            mean_val = float(np.mean(val_scores))
            std_val = float(np.std(val_scores)) if len(val_scores) > 1 else 0.01
            self.threshold = float(max(max_val * 1.35, mean_val + 3.0 * std_val))
        else:
            self.threshold = 0.15
            
        return {
            "num_train_images": len(train_paths),
            "num_val_images": len(val_paths),
            "verifier_bank_size": self.memory_bank.shape[0],
            "feature_dim": self.memory_bank.shape[1],
            "calibrated_threshold": round(self.threshold, 4),
            "val_scores": [round(s, 4) for s in val_scores]
        }

    def verify(self, pil_image: Image.Image, calibrate: bool = True) -> Dict[str, Any]:
        """
        Stage 2 verification:
        Calculates high-resolution DINOv2 patch anomaly score and heatmap.
        Assigns verdict:
        - Confirmed defect
        - Uncertain
        - Cleared (false alarm)
        """
        if not self.is_fitted or self.memory_bank is None:
            raise RuntimeError("Stage 2 DINOv2 Verifier has not been fitted yet!")
            
        orig_w, orig_h = pil_image.size
        img_t = self.transform(pil_image)
        patches, (grid_h, grid_w) = self.extract_patch_tokens(img_t)
        patches = patches.to(self.device)
        
        chunk_size = 512
        min_dists = []
        for i in range(0, patches.shape[0], chunk_size):
            p_chunk = patches[i:i + chunk_size]
            sim = torch.mm(p_chunk, self.memory_bank.t())
            max_sim, _ = sim.max(dim=1)
            dist = 1.0 - max_sim
            min_dists.append(dist)
            
        patch_dists = torch.cat(min_dists, dim=0).cpu().numpy()
        heatmap_grid = patch_dists.reshape(grid_h, grid_w)
        
        # Top-k score
        topk = np.sort(patch_dists)[-min(9, len(patch_dists)):]
        raw_score = float(np.mean(topk))
        
        # Upsample heatmap to original image size
        heatmap_resized = F.interpolate(
            torch.from_numpy(heatmap_grid).unsqueeze(0).unsqueeze(0),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False
        ).squeeze().numpy()
        
        heatmap_smooth = gaussian_filter(heatmap_resized, sigma=3.5)
        min_v = float(np.min(heatmap_smooth))
        max_v = float(np.max(heatmap_smooth))
        if max_v > min_v:
            heatmap_norm = (heatmap_smooth - min_v) / (max_v - min_v + 1e-8)
        else:
            heatmap_norm = np.zeros_like(heatmap_smooth)
            
        # Determine Verdict: Confirmed defect, Uncertain, or Cleared (false alarm)
        # Threshold boundaries:
        # Confirmed: raw_score >= threshold
        # Uncertain: 0.85 * threshold <= raw_score < threshold
        # Cleared: raw_score < 0.85 * threshold
        lower_bound = self.threshold * 0.85
        
        if raw_score >= self.threshold:
            verdict = "Confirmed defect"
            verdict_code = "CONFIRMED"
            priority = 1
        elif raw_score >= lower_bound:
            verdict = "Uncertain"
            verdict_code = "UNCERTAIN"
            priority = 2
        else:
            verdict = "Cleared (false alarm)"
            verdict_code = "CLEARED"
            priority = 3
            
        return {
            "verifier_score": round(raw_score, 4),
            "verifier_threshold": round(self.threshold, 4),
            "verdict": verdict,
            "verdict_code": verdict_code,
            "priority": priority,
            "verifier_heatmap": heatmap_norm,
            "defect_area_pct": round(float(np.mean(heatmap_norm > 0.6) * 100), 2)
        }
