"""Shared RGB, OCR and principal component preprocessing for TTFN."""

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms


normalize_rgb = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.455, 0.406), (0.229, 0.224, 0.225)),
    ]
)


def principal_component(image):
    """Reconstruct the first RGB component and return a normalized 1×H×W view."""
    rgb = np.asarray(ImageOps.equalize(image.convert("RGB")), dtype=np.float32)
    pixels = rgb.reshape(-1, 3)
    mean = pixels.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = pixels - mean
    # X and X.T @ X have the same right singular vectors. Avoid allocating
    # the tall left singular matrix for full-resolution RWTamper images.
    _, _, vt = np.linalg.svd(centered.T @ centered)
    restored = (centered @ vt[0])[:, None] * vt[0] + mean
    gray = restored.clip(0, 255).reshape(rgb.shape) @ np.array(
        [0.299, 0.587, 0.114], dtype=np.float32
    )
    return torch.from_numpy((gray - 127.5) * (1 / 127.5)).unsqueeze(0)


def read_mask(path, threshold, size):
    with Image.open(path) as mask:
        if mask.size != size:
            raise ValueError(f"{path}: mask size {mask.size} differs from image {size}")
        return (np.asarray(mask.convert("L")) > threshold).astype(np.uint8)
