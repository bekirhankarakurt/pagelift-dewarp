"""Adaptive binarisation: Sauvola, Wolf-Jolion (integral images), and Otsu."""

from __future__ import annotations

import cv2
import numpy as np


def _local_mean_std(gray: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Local mean and std via summed-area tables (``cv2.integral`` + box sums)."""
    gray_f = gray.astype(np.float64)
    k = (window, window)
    mean = cv2.boxFilter(gray_f, ddepth=-1, ksize=k, borderType=cv2.BORDER_REPLICATE)
    mean_sq = cv2.boxFilter(gray_f * gray_f, ddepth=-1, ksize=k, borderType=cv2.BORDER_REPLICATE)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    std = np.sqrt(var)
    return mean, std


def sauvola(
    gray: np.ndarray,
    window: int = 25,
    k: float = 0.2,
    r: float = 128.0,
) -> np.ndarray:
    """
    Sauvola local thresholding using vectorised integral images.

    Returns binary image with text as 0 and background as 255 (OpenCV convention).
    """
    mean, std = _local_mean_std(gray, window)
    thresh = mean * (1.0 + k * ((std / r) - 1.0))
    binary = np.where(gray > thresh, 255, 0).astype(np.uint8)
    return binary


def wolf_jolion(
    gray: np.ndarray,
    window: int = 25,
    k: float = 0.5,
) -> np.ndarray:
    """Wolf-Jolion adaptive threshold with integral-image local statistics."""
    mean, std = _local_mean_std(gray, window)
    global_std = max(float(std.mean()), 1e-6)
    global_mean = float(gray.mean())
    thresh = mean - k * (1.0 - std / global_std) * (mean - global_mean)
    binary = np.where(gray > thresh, 255, 0).astype(np.uint8)
    return binary


def otsu_binarize(gray: np.ndarray) -> np.ndarray:
    """Global Otsu threshold baseline."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def binarize(
    image: np.ndarray,
    method: str = "sauvola",
    *,
    window: int = 25,
) -> np.ndarray:
    """Binarise a BGR or gray image with the chosen method."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if method == "wolf":
        return wolf_jolion(gray, window=window)
    if method == "otsu":
        return otsu_binarize(gray)
    return sauvola(gray, window=window)


def low_vision_output(
    image: np.ndarray,
    *,
    invert: bool = False,
    scale: float = 1.0,
    method: str = "sauvola",
) -> np.ndarray:
    """
    High-contrast binarised output optionally inverted and upscaled for low vision.
    """
    binary = binarize(image, method=method)
    if invert:
        binary = 255 - binary
    if scale != 1.0:
        h, w = binary.shape
        nh, nw = int(h * scale), int(w * scale)
        binary = cv2.resize(binary, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return binary
