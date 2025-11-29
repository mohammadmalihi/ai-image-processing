from typing import Tuple

import cv2
import numpy as np

from .core import ensure_gray


def canny_edges(
    image: np.ndarray,
    threshold1: float = 100.0,
    threshold2: float = 200.0,
    aperture_size: int = 3,
) -> np.ndarray:
    gray = ensure_gray(image)
    edges = cv2.Canny(gray, threshold1, threshold2, apertureSize=aperture_size)
    return edges


def sobel_edges(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    gray = ensure_gray(image)
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    magnitude = cv2.magnitude(grad_x, grad_y)
    magnitude = np.uint8(255 * magnitude / (magnitude.max() + 1e-8))
    return magnitude




