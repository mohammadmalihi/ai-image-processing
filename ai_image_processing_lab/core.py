from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def load_image(path: str, *, as_gray: bool = False) -> np.ndarray:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(str(file_path))

    flag = cv2.IMREAD_GRAYSCALE if as_gray else cv2.IMREAD_COLOR
    image = cv2.imread(str(file_path), flag)
    if image is None:
        raise ValueError(f"Cannot read image: {file_path}")
    return image


def save_image(path: str, image: np.ndarray) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(file_path), image)
    if not ok:
        raise ValueError(f"Cannot save image: {file_path}")


def ensure_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError("Unsupported image shape for grayscale conversion")


def ensure_color(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    raise ValueError("Unsupported image shape for color conversion")


def clip_image(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def validate_size(image: np.ndarray, max_size: Tuple[int, int]) -> np.ndarray:
    h, w = image.shape[:2]
    max_h, max_w = max_size
    if h <= max_h and w <= max_w:
        return image
    scale = min(max_h / h, max_w / w)
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)




