"""Readability and ground-truth quality metrics."""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim_fn

from pagelift.binarize import binarize, otsu_binarize


def variance_of_laplacian(gray: np.ndarray) -> float:
    """Sharpness proxy (higher = sharper)."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def _contrast_score(gray: np.ndarray) -> float:
    binary = otsu_binarize(gray)
    fg = gray[binary < 128]
    bg = gray[binary >= 128]
    if fg.size == 0 or bg.size == 0:
        return 0.0
    return float(abs(float(fg.mean()) - float(bg.mean()))) / 255.0


def _line_straightness(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=60, minLineLength=gray.shape[1] // 8, maxLineGap=10
    )
    if lines is None or len(lines) < 2:
        return 0.5
    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        angles.append(ang)
    std = float(np.std(angles))
    return float(np.clip(1.0 - std / 15.0, 0.0, 1.0))


def _skew_penalty(gray: np.ndarray) -> float:
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.5
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 50:
        return 0.5
    _center, _size, angle = cv2.minAreaRect(cnt)
    tilt = abs(float(angle))
    if tilt > 45:
        tilt = abs(90 - tilt)
    return float(np.clip(1.0 - tilt / 25.0, 0.0, 1.0))


def readability_score(image: np.ndarray) -> float:
    """
    Combine sharpness, contrast, baseline straightness, and skew into 0..100.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    sharp = variance_of_laplacian(gray)
    sharp_n = float(np.clip(sharp / 800.0, 0.0, 1.0))
    contrast = _contrast_score(gray)
    straight = _line_straightness(gray)
    skew = _skew_penalty(gray)
    score = 100.0 * (0.35 * sharp_n + 0.3 * contrast + 0.2 * straight + 0.15 * skew)
    return float(np.clip(score, 0.0, 100.0))


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        converted = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cast(np.ndarray, converted)
    return image


def _resize_to_reference(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Resize ``image`` to the spatial size of ``reference`` (the ground truth)."""
    target_h, target_w = reference.shape[:2]
    if image.shape[0] == target_h and image.shape[1] == target_w:
        return image
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)


def compare_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM of ``a`` against reference ``b`` after resizing ``a`` to ``b``."""
    a = _resize_to_reference(a, b)
    a_g = _gray(a)
    b_g = _gray(b)
    if a_g.shape != b_g.shape:
        b_g = cv2.resize(b_g, (a_g.shape[1], a_g.shape[0]), interpolation=cv2.INTER_AREA)
    return float(ssim_fn(a_g, b_g, data_range=255))


def binary_pixel_error(a: np.ndarray, b: np.ndarray) -> float:
    """Sauvola disagreement of ``a`` resized onto the binarised reference ``b``."""
    a = _gray(_resize_to_reference(a, b))
    b_g = _gray(b)
    if a.shape != b_g.shape:
        b_g = cv2.resize(b_g, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    ba = binarize(a, method="sauvola")
    bb = binarize(b_g, method="sauvola")
    return float((ba != bb).mean())


def corner_error(detected: np.ndarray, ground_truth: np.ndarray) -> float:
    """Mean L2 corner distance in pixels (min over cyclic order and winding)."""
    d = detected.reshape(4, 2).astype(np.float64)
    g = ground_truth.reshape(4, 2).astype(np.float64)
    best = float("inf")
    for winding in (d, d[::-1]):
        for shift in range(4):
            ds = np.roll(winding, shift, axis=0)
            err = float(np.linalg.norm(ds - g, axis=1).mean())
            best = min(best, err)
    return best


def _tile_shift(a: np.ndarray, b: np.ndarray) -> float | None:
    """Phase-correlation shift in pixels, extended one octave when the peak is large."""
    if float(a.std()) < 6.0 or float(b.std()) < 6.0:
        return None
    try:
        (dx, dy), _response = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
    except cv2.error:
        return None
    mag = float(np.hypot(dx, dy))
    limit = 0.32 * float(min(a.shape))
    if mag > limit and min(a.shape) >= 32:
        a2 = cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)
        b2 = cv2.resize(b, (b.shape[1] // 2, b.shape[0] // 2), interpolation=cv2.INTER_AREA)
        try:
            (dx2, dy2), _response2 = cv2.phaseCorrelate(
                a2.astype(np.float32), b2.astype(np.float32)
            )
        except cv2.error:
            return mag
        return float(np.hypot(dx2 * 2.0, dy2 * 2.0))
    return mag


def local_distortion_px(
    processed: np.ndarray,
    flat_gt: np.ndarray,
    *,
    tile: int | None = None,
) -> float:
    """
    Median tile shift, in pixels, of ``processed`` resized to the ground-truth page.

    The output resolution is the ground-truth page. A raw photo is measured
    after that same plain resize, so every stage shares one pixel scale.
    """
    proc = _gray(_resize_to_reference(processed, flat_gt))
    gt = _gray(flat_gt)
    if proc.shape != gt.shape:
        gt = cv2.resize(gt, (proc.shape[1], proc.shape[0]), interpolation=cv2.INTER_AREA)
    height, width = proc.shape
    if tile is None:
        step = int(np.clip(min(height, width) // 5, 40, 96))
    else:
        step = int(tile)
    if step >= min(height, width):
        step = max(min(height, width) // 2, 16)
    shifts: list[float] = []
    for y in range(0, height - step + 1, step):
        for x in range(0, width - step + 1, step):
            shift = _tile_shift(proc[y : y + step, x : x + step], gt[y : y + step, x : x + step])
            if shift is not None:
                shifts.append(shift)
    if not shifts:
        return 0.0
    return float(np.median(shifts))


def ocr_char_accuracy(processed: np.ndarray, flat_gt: np.ndarray) -> float | None:
    """Character accuracy via pytesseract when installed; otherwise ``None``."""
    try:
        import pytesseract
    except ImportError:
        return None
    if processed.ndim == 3:
        proc = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
    else:
        proc = processed
    if flat_gt.ndim == 3:
        gt = cv2.cvtColor(flat_gt, cv2.COLOR_BGR2GRAY)
    else:
        gt = flat_gt
    if proc.shape != gt.shape:
        gt = cv2.resize(gt, (proc.shape[1], proc.shape[0]), interpolation=cv2.INTER_AREA)
    t1 = pytesseract.image_to_string(proc, config="--psm 6").strip()
    t2 = pytesseract.image_to_string(gt, config="--psm 6").strip()
    if not t2:
        return None
    from difflib import SequenceMatcher

    return float(SequenceMatcher(None, t1, t2).ratio())
