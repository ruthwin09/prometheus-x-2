"""
Fast Image Encoder for HTML Conveyor Belt Animation.
"""
import io
import base64
from PIL import Image
import numpy as np

def img_to_base64(img_or_arr) -> str:
    """Converts PIL Image or numpy RGB array to base64 data URI."""
    if isinstance(img_or_arr, np.ndarray):
        pil_img = Image.fromarray(img_or_arr.astype(np.uint8))
    else:
        pil_img = img_or_arr
        
    # Resize thumbnail for ultra-fast browser rendering (e.g. 160x160)
    thumb = pil_img.copy()
    thumb.thumbnail((160, 160))
    buffer = io.BytesIO()
    thumb.save(buffer, format="JPEG", quality=80)
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"
