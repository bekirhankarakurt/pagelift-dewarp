"""Shadow and uneven lighting removal via background estimation."""

from __future__ import annotations

import cv2
import numpy as np


def _background_morph(image: np.ndarray, ksize: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    if image.ndim == 2:
        closed = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
        return np.asarray(closed)
    channels = [
        np.asarray(cv2.morphologyEx(image[:, :, c], cv2.MORPH_CLOSE, kernel)) for c in range(3)
    ]
    return np.stack(channels, axis=-1)


def normalize_illumination(
    image: np.ndarray,
    *,
    kernel_frac: float = 0.08,
    method: str = "morph",
) -> np.ndarray:
    """
    Divide by estimated background so paper trends white and ink stays dark.

    Parameters
    ----------
    kernel_frac:
        Morphological kernel size as a fraction of min(height, width).
    method:
        ``morph`` (closing) or ``median`` (large median blur).
    """
    h, w = image.shape[:2]
    k = int(max(15, (min(h, w) * kernel_frac) // 2 * 2 + 1))
    img = image.astype(np.float32)
    if method == "median":
        bg = cv2.medianBlur(image, k)
        bg = bg.astype(np.float32)
    else:
        bg = _background_morph(image, k).astype(np.float32)
    bg = np.maximum(bg, 8.0)
    norm = (img / bg) * 200.0
    result: np.ndarray = np.clip(norm, 0, 255).astype(np.uint8)
    return result


def _retinex_channel(channel: np.ndarray, sigma: float) -> np.ndarray:
    """Log-domain single-scale Retinex on one float channel, scaled to 0..255."""
    blur = np.asarray(cv2.GaussianBlur(channel, (0, 0), sigma), dtype=np.float64)
    log_ratio = np.log(np.asarray(channel, dtype=np.float64)) - np.log(blur + 1.0)
    dst = np.empty(log_ratio.shape, dtype=np.float64)
    cv2.normalize(log_ratio, dst, 0, 255, cv2.NORM_MINMAX)
    return np.asarray(np.clip(dst, 0, 255), dtype=np.uint8)


def retinex_like(image: np.ndarray, sigma: float = 30.0) -> np.ndarray:
    """Single-scale log-domain illumination flattening (Retinex-style)."""
    img = image.astype(np.float32) + 1.0
    if image.ndim == 2:
        return _retinex_channel(img, sigma)
    channels = [_retinex_channel(img[:, :, c], sigma) for c in range(3)]
    stacked = np.stack(channels, axis=-1)
    return np.asarray(stacked, dtype=np.uint8)


def remove_shadows(image: np.ndarray, *, variant: str = "morph") -> np.ndarray:
    """Convenience wrapper defaulting to morphological normalisation."""
    if variant == "retinex":
        return retinex_like(image)
    return normalize_illumination(image, method="morph" if variant == "morph" else "median")
