from pathlib import Path
from typing import Iterable, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .core import ensure_gray, validate_size


_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_clip_model: CLIPModel | None = None
_clip_processor: CLIPProcessor | None = None
_text_features: torch.Tensor | None = None


CATEGORY_LABELS: List[str] = [
    "hoodie",
    "sweatshirt",
    "t-shirt",
    "long sleeve shirt",
    "crop top",
    "blouse",
    "pants",
    "jeans",
    "shorts",
    "skirt",
    "dress",
    "coat",
    "jacket",
    "scarf",
    "hat",
    "gloves",
    "underwear",
    "bra",
    "leggings",
]
_CATEGORY_TEXTS = [f"a product photo of a {label}" for label in CATEGORY_LABELS]


def _get_clip() -> tuple[CLIPModel, CLIPProcessor]:
    global _clip_model, _clip_processor
    if _clip_model is None or _clip_processor is None:
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model.to(_device)
        model.eval()
        _clip_model = model
        _clip_processor = processor
    return _clip_model, _clip_processor


def _get_text_features() -> torch.Tensor:
    global _text_features
    if _text_features is None:
        model, processor = _get_clip()
        inputs = processor(text=_CATEGORY_TEXTS, return_tensors="pt", padding=True).to(_device)
        with torch.no_grad():
            text_feats = model.get_text_features(**inputs)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        _text_features = text_feats
    return _text_features


def encode_image(image: np.ndarray) -> tuple[np.ndarray, str]:
    # تمرکز روی فرم و نوع لباس
    image = validate_size(image, (1024, 1024))
    if image.ndim == 2:
        image = ensure_gray(image)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    # BGR -> RGB
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)

    model, processor = _get_clip()
    text_feats = _get_text_features()

    inputs = processor(images=pil_image, return_tensors="pt").to(_device)
    with torch.no_grad():
        image_feats = model.get_image_features(**inputs)
    image_feats = image_feats / image_feats.norm(dim=-1, keepdim=True)

    # numpy vector برای جستجوی شباهت
    vec = image_feats[0].cpu().numpy().astype(np.float32)

    # حدس نوع لباس با zero-shot روی برچسب‌ها
    logits = image_feats @ text_feats.T  # (1, num_categories)
    probs = torch.softmax(logits, dim=-1)
    idx = int(probs[0].argmax().item())
    category = CATEGORY_LABELS[idx]

    return vec, category


def compute_vector(image: np.ndarray) -> np.ndarray:
    vec, _ = encode_image(image)
    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-8 and norm_b < 1e-8:
        if a.shape == b.shape and np.allclose(a, b):
            return 1.0
        return 0.0
    denom = (norm_a * norm_b) + 1e-8
    return float(np.dot(a, b) / denom)


def rank_similar(
    query_vec: np.ndarray,
    items: Iterable[Tuple[int, np.ndarray]],
    top_k: int = 10,
) -> List[Tuple[int, float]]:
    scores: List[Tuple[int, float]] = []
    for image_id, vec in items:
        score = cosine_similarity(query_vec, vec)
        scores.append((image_id, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def ensure_data_dir(base: Path) -> Tuple[Path, Path]:
    data_dir = base / "data"
    images_dir = data_dir / "uploads"
    data_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, images_dir


