from typing import Tuple

import cv2
import numpy as np


def rotate_image(image: np.ndarray, angle: float, scale: float = 1.0) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    rotated = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return rotated


def resize_image(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    width, height = size
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return resized




