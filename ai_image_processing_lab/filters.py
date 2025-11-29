from typing import Tuple

import cv2
import numpy as np

from .core import ensure_gray, clip_image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    return ensure_gray(image)


def gaussian_blur(image: np.ndarray, ksize: Tuple[int, int] = (5, 5), sigma: float = 1.0) -> np.ndarray:
    return cv2.GaussianBlur(image, ksize, sigma)


def median_blur(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.medianBlur(image, ksize)


def sharpen(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    kernel = np.array(
        [
            [0, -1, 0],
            [-1, 5 + strength, -1],
            [0, -1, 0],
        ],
        dtype=np.float32,
    )
    sharp = cv2.filter2D(image, -1, kernel)
    return clip_image(sharp)




