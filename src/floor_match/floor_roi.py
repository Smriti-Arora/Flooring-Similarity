from __future__ import annotations

import cv2
import numpy as np

from .config import QUERY_PATCHES, SKU_SURFACE_SIZE


def crop_xy(
    image_bgr: np.ndarray,
    *,
    y_start: float,
    y_end: float,
    x_start: float,
    x_end: float,
) -> np.ndarray:
    height, width = image_bgr.shape[:2]
    y0 = int(height * y_start)
    y1 = max(y0 + 1, int(height * y_end))
    x0 = int(width * x_start)
    x1 = max(x0 + 1, int(width * x_end))
    return image_bgr[y0:y1, x0:x1].copy()


def extract_query_floor_patches(image_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    
    patches: list[tuple[str, np.ndarray]] = []
    for name, y0, y1, x0, x1 in QUERY_PATCHES:
        patch = crop_xy(image_bgr, y_start=y0, y_end=y1, x_start=x0, x_end=x1)
        if patch.size == 0 or min(patch.shape[:2]) < 40:
            continue
        patches.append((name, patch))

    if not patches:
        h, w = image_bgr.shape[:2]
        patches.append(("fallback", image_bgr[int(h * 0.55) : h, int(w * 0.1) : int(w * 0.9)].copy()))
    return patches


def prepare_sku_surface(image_bgr: np.ndarray) -> np.ndarray:
    size = int(SKU_SURFACE_SIZE)
    return cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_AREA)


def extract_sku_surface_patches(image_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    
    surface = prepare_sku_surface(image_bgr)
    height, width = surface.shape[:2]
    margin = int(0.12 * min(height, width))
    mid_y, mid_x = height // 2, width // 2
    patches = [
        ("full", surface),
        ("center", surface[margin : height - margin, margin : width - margin].copy()),
        ("tl", surface[0:mid_y, 0:mid_x].copy()),
        ("tr", surface[0:mid_y, mid_x:width].copy()),
        ("bl", surface[mid_y:height, 0:mid_x].copy()),
        ("br", surface[mid_y:height, mid_x:width].copy()),
    ]
    return [(name, patch) for name, patch in patches if min(patch.shape[:2]) >= 40]
