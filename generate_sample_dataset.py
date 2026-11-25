"""
Generate sample metallic washer dataset for Prometheus-X Prototype 1.
Creates sample_washer_dataset.zip containing:
- train/good/  (15 normal metallic washer images)
- test/good/   (5 normal metallic washer images)
- test/defect/ (5 images with scratches, oil stains, edge chips, gouges)
"""

import os
import shutil
import zipfile
import math
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUTPUT_DIR = "sample_washer_dataset"
ZIP_NAME = "sample_washer_dataset.zip"
IMG_SIZE = 256

def create_base_canvas():
    """Create industrial background with subtle texture."""
    bg_color = random.randint(35, 50)
    img_arr = np.full((IMG_SIZE, IMG_SIZE, 3), bg_color, dtype=np.uint8)
    noise = np.random.normal(0, 3, (IMG_SIZE, IMG_SIZE, 3)).astype(np.int16)
    img_arr = np.clip(img_arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(img_arr)

def draw_metallic_washer(img, cx=128, cy=128, outer_r=85, inner_r=35):
    """Draw a realistic metallic washer with concentric brushed finish."""
    draw = ImageDraw.Draw(img)
    base_gray = random.randint(185, 205)
    
    # Outer bevel / shadow
    draw.ellipse(
        [cx - outer_r - 2, cy - outer_r - 2, cx + outer_r + 2, cy + outer_r + 2],
        fill=(base_gray - 50, base_gray - 50, base_gray - 45)
    )
    
    # Main ring with concentric brushed gradient
    for r in range(outer_r, inner_r, -1):
        ratio = (r - inner_r) / (outer_r - inner_r)
        # Subtle sheen
        sheen = int(15 * math.sin(ratio * math.pi * 2))
        col = np.clip(base_gray + sheen + random.randint(-4, 4), 140, 240)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(col, col, int(col * 1.02)))
        
    # Chamfer ring highlight
    chamfer_r = int(outer_r * 0.92)
    draw.ellipse([cx - chamfer_r, cy - chamfer_r, cx + chamfer_r, cy + chamfer_r],
                 outline=(base_gray + 25, base_gray + 25, base_gray + 30), width=1)

    # Inner hole (cutout to background)
    hole_color = random.randint(32, 45)
    draw.ellipse([cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r],
                 fill=(hole_color, hole_color, hole_color))
    # Inner rim shadow
    draw.ellipse([cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r],
                 outline=(base_gray - 60, base_gray - 60, base_gray - 55), width=2)
    
    return img

def add_scratch(img, cx=128, cy=128, outer_r=85, inner_r=35):
    """Simulate sharp abrasive scratch on washer surface."""
    draw = ImageDraw.Draw(img)
    angle = random.uniform(0, 2 * math.pi)
    r1 = random.uniform(inner_r + 5, outer_r - 20)
    r2 = random.uniform(r1 + 25, outer_r - 2)
    
    x1 = int(cx + r1 * math.cos(angle))
    y1 = int(cy + r1 * math.sin(angle))
    x2 = int(cx + r2 * math.cos(angle + random.uniform(0.1, 0.3)))
    y2 = int(cy + r2 * math.sin(angle + random.uniform(0.1, 0.3)))
    
    # Dark groove + bright reflective edge
    draw.line([(x1, y1), (x2, y2)], fill=(40, 40, 40), width=2)
    draw.line([(x1 + 1, y1 + 1), (x2 + 1, y2 + 1)], fill=(250, 250, 255), width=1)
    return img

def add_oil_stain(img, cx=128, cy=128, outer_r=85, inner_r=35):
    """Simulate dark translucent industrial oil/grease stain."""
    overlay = Image.new("RGBA", (IMG_SIZE, IMG_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    
    angle = random.uniform(0, 2 * math.pi)
    mid_r = (outer_r + inner_r) / 2
    sx = int(cx + mid_r * math.cos(angle))
    sy = int(cy + mid_r * math.sin(angle))
    
    stain_w = random.randint(18, 30)
    stain_h = random.randint(14, 25)
    
    draw.ellipse([sx - stain_w, sy - stain_h, sx + stain_w, sy + stain_h],
                 fill=(60, 45, 20, 180))
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=3))
    
    img = img.convert("RGBA")
    img = Image.alpha_composite(img, overlay)
    return img.convert("RGB")

def add_edge_chip(img, cx=128, cy=128, outer_r=85):
    """Simulate missing chunk / chipped outer perimeter."""
    draw = ImageDraw.Draw(img)
    angle = random.uniform(0, 2 * math.pi)
    edge_x = int(cx + outer_r * math.cos(angle))
    edge_y = int(cy + outer_r * math.sin(angle))
    
    chip_r = random.randint(8, 14)
    # Fill with background color
    bg_col = (random.randint(35, 50), random.randint(35, 50), random.randint(35, 50))
    draw.ellipse([edge_x - chip_r, edge_y - chip_r, edge_x + chip_r, edge_y + chip_r],
                 fill=bg_col)
    # Ragged jagged edge
    draw.arc([edge_x - chip_r, edge_y - chip_r, edge_x + chip_r, edge_y + chip_r],
             start=0, end=360, fill=(30, 30, 30), width=2)
    return img

def add_gouge(img, cx=128, cy=128, outer_r=85, inner_r=35):
    """Simulate deep metallic impact gouge / indentation."""
    draw = ImageDraw.Draw(img)
    angle = random.uniform(0, 2 * math.pi)
    mid_r = (outer_r + inner_r) / 2
    gx = int(cx + mid_r * math.cos(angle))
    gy = int(cy + mid_r * math.sin(angle))
    
    draw.ellipse([gx - 6, gy - 6, gx + 6, gy + 6], fill=(30, 30, 35))
    draw.arc([gx - 6, gy - 6, gx + 6, gy + 6], start=45, end=225, fill=(245, 245, 255), width=2)
    return img

def generate_dataset():
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
        
    train_good_dir = os.path.join(OUTPUT_DIR, "train", "good")
    test_good_dir = os.path.join(OUTPUT_DIR, "test", "good")
    test_defect_dir = os.path.join(OUTPUT_DIR, "test", "defect")
    
    for d in [train_good_dir, test_good_dir, test_defect_dir]:
        os.makedirs(d, exist_ok=True)
        
    print("Generating train/good (15 images)...")
    for i in range(15):
        cx = 128 + random.randint(-4, 4)
        cy = 128 + random.randint(-4, 4)
        img = create_base_canvas()
        img = draw_metallic_washer(img, cx, cy)
        img.save(os.path.join(train_good_dir, f"train_good_{i+1:02d}.png"))
        
    print("Generating test/good (5 images)...")
    for i in range(5):
        cx = 128 + random.randint(-4, 4)
        cy = 128 + random.randint(-4, 4)
        img = create_base_canvas()
        img = draw_metallic_washer(img, cx, cy)
        img.save(os.path.join(test_good_dir, f"test_good_{i+1:02d}.png"))
        
    print("Generating test/defect (5 images: scratches, oil stains, edge chips)...")
    defect_types = ["scratch", "oil_stain", "edge_chip", "gouge", "combined"]
    for i, dtype in enumerate(defect_types):
        cx = 128 + random.randint(-3, 3)
        cy = 128 + random.randint(-3, 3)
        outer_r = 85
        inner_r = 35
        img = create_base_canvas()
        img = draw_metallic_washer(img, cx, cy, outer_r, inner_r)
        
        if dtype == "scratch":
            img = add_scratch(img, cx, cy, outer_r, inner_r)
        elif dtype == "oil_stain":
            img = add_oil_stain(img, cx, cy, outer_r, inner_r)
        elif dtype == "edge_chip":
            img = add_edge_chip(img, cx, cy, outer_r)
        elif dtype == "gouge":
            img = add_gouge(img, cx, cy, outer_r, inner_r)
        elif dtype == "combined":
            img = add_scratch(img, cx, cy, outer_r, inner_r)
            img = add_oil_stain(img, cx, cy, outer_r, inner_r)
            
        img.save(os.path.join(test_defect_dir, f"test_defect_{i+1:02d}_{dtype}.png"))
        
    # Create zip archive
    if os.path.exists(ZIP_NAME):
        os.remove(ZIP_NAME)
    print(f"Creating {ZIP_NAME}...")
    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(OUTPUT_DIR):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, OUTPUT_DIR)
                zipf.write(file_path, arcname)
                
    print(f"Done! Created {ZIP_NAME} with train and test sets.")

if __name__ == "__main__":
    generate_dataset()
