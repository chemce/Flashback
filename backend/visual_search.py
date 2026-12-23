from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

VISUAL_VEC_DIM = 256


def compute_visual_vector_from_image(img: Image.Image) -> np.ndarray | None:
    """Compute a compact 256-dim L2-normalized local visual descriptor from an image.

    Combines spatial color layout (4x4 RGB), grayscale structural layout (8x8),
    edge gradient energy (8x8), and RGB tone histograms so similar screenshots,
    slides, or video frames match fast and offline without external models.
    """
    try:
        rgb = img.convert("RGB")

        # 1. 4x4 spatial RGB layout (48 dims)
        small_color = rgb.resize((4, 4), Image.Resampling.BILINEAR)
        arr_color = (np.asarray(small_color, dtype=np.float32) / 255.0).reshape(-1)
        arr_color = arr_color - float(arr_color.mean())
        c_norm = float(np.linalg.norm(arr_color))
        if c_norm > 1e-8:
            arr_color = arr_color / c_norm

        # 2. 8x8 grayscale luminance structure (64 dims)
        gray_8 = rgb.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
        arr_gray = np.asarray(gray_8, dtype=np.float32).reshape(-1) / 255.0
        arr_gray = arr_gray - float(arr_gray.mean())
        g_norm = float(np.linalg.norm(arr_gray))
        if g_norm > 1e-8:
            arr_gray = arr_gray / g_norm

        # 3. 8x8 edge gradient magnitude map (64 dims)
        gray_9 = np.asarray(
            rgb.convert("L").resize((9, 9), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        dx = np.abs(gray_9[:8, 1:] - gray_9[:8, :8])
        dy = np.abs(gray_9[1:, :8] - gray_9[:8, :8])
        edges = np.sqrt(dx * dx + dy * dy).reshape(-1)
        e_norm = float(np.linalg.norm(edges))
        if e_norm > 1e-8:
            edges = edges / e_norm

        # 4. 80-dim RGB & brightness histogram (32-px grid -> fast)
        thumb_hist = np.asarray(
            rgb.resize((32, 32), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        r_hist, _ = np.histogram(thumb_hist[:, :, 0], bins=26, range=(0, 256))
        g_hist, _ = np.histogram(thumb_hist[:, :, 1], bins=27, range=(0, 256))
        b_hist, _ = np.histogram(thumb_hist[:, :, 2], bins=27, range=(0, 256))
        hist_vec = np.concatenate([r_hist, g_hist, b_hist]).astype(np.float32)
        h_norm = float(np.linalg.norm(hist_vec))
        if h_norm > 1e-8:
            hist_vec = hist_vec / h_norm

        # Weighted fusion -> 48 + 64 + 64 + 80 = 256 dims
        combined = np.concatenate(
            [
                arr_color * 1.0,
                arr_gray * 1.25,
                edges * 1.35,
                hist_vec * 0.75,
            ]
        ).astype(np.float32)
        total_norm = float(np.linalg.norm(combined))
        if total_norm <= 1e-8:
            return None
        return (combined / total_norm).astype(np.float32)
    except Exception:
        return None


def compute_visual_vector_from_bytes(image_bytes: bytes) -> np.ndarray | None:
    if not image_bytes:
        return None
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            return compute_visual_vector_from_image(img)
    except Exception:
        return None


def compute_visual_vector_from_path(image_path: Path) -> np.ndarray | None:
    if not image_path.is_file():
        return None
    try:
        with Image.open(image_path) as img:
            return compute_visual_vector_from_image(img)
    except Exception:
        return None


def compute_visual_vector_from_b64(image_b64: str | None) -> np.ndarray | None:
    if not image_b64:
        return None
    try:
        payload = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        raw = base64.b64decode(payload)
        return compute_visual_vector_from_bytes(raw)
    except Exception:
        return None
