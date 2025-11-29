import cv2
import numpy as np

from .core import ensure_gray


def hist_equalization(image: np.ndarray) -> np.ndarray:
    gray = ensure_gray(image)
    eq = cv2.equalizeHist(gray)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
    return eq




