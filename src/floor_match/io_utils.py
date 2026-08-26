from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import IMAGE_EXTENSIONS


def list_images(folder: Path) -> list[str]:
    names = [
        path.name
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(names, key=lambda name: (len(name), name.lower()))


def load_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image


def bgr_to_pil(image_bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def pad_to_square(image_bgr: np.ndarray) -> np.ndarray:
    
    height, width = image_bgr.shape[:2]
    if height == width:
        return image_bgr
    side = max(height, width)
    fill = np.median(image_bgr.reshape(-1, 3), axis=0).astype(image_bgr.dtype)
    canvas = np.zeros((side, side, 3), dtype=image_bgr.dtype)
    canvas[:, :] = fill
    y0 = (side - height) // 2
    x0 = (side - width) // 2
    canvas[y0 : y0 + height, x0 : x0 + width] = image_bgr
    return canvas
