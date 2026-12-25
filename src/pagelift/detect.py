"""Page boundary detection from edges and a bright-paper mask.

Several GrabCut-free proposals are scored together: Canny contours on an
illumination-normalised image, Otsu and fixed thresholds on a whiteness image
built from saturation and value, and an adaptive threshold. A quad that
touches the image border and covers more than 95 percent of the frame is
rejected. Curled pages are not quadrilaterals, so corners also come from the
convex hull: ``approxPolyDP`` with a rising epsilon, then the four extreme
hull points.
"""

from __future__ import annotations

from typing import cast

import cv2
import numpy as np

from pagelift.rectify import extreme_corners, order_corners


def _odd(value: int) -> int:
    value = max(int(value), 3)
    return value if value % 2 == 1 else value + 1


def _normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide by a large blur so a slow lighting ramp does not dominate Canny."""
    sigma = max(8.0, 0.12 * float(min(gray.shape)))
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    norm = gray.astype(np.float32) / np.maximum(blur.astype(np.float32), 1.0)
    scaled = np.clip(norm * 128.0, 0, 255)
    return np.asarray(scaled, dtype=np.uint8)


def _whiteness(image: np.ndarray) -> np.ndarray:
    """High for bright, low-saturation paper and low for a coloured desk."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    white = value * (1.0 - sat / 255.0)
    return np.clip(white, 0, 255).astype(np.uint8)


def _touches_border(quad: np.ndarray, width: int, height: int, tol: float = 3.0) -> bool:
    for x, y in quad.reshape(-1, 2):
        if x <= tol or y <= tol or x >= width - 1 - tol or y >= height - 1 - tol:
            return True
    return False


def _largest_component(mask: np.ndarray) -> np.ndarray | None:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    index = int(np.argmax(areas)) + 1
    if int(stats[index, cv2.CC_STAT_AREA]) < 50:
        return None
    out = np.zeros(mask.shape, dtype=np.uint8)
    out[labels == index] = 255
    return out


def _quads_from_mask(mask: np.ndarray) -> list[np.ndarray]:
    """Convex quads and silhouette corners from the largest bright region."""
    component = _largest_component(mask)
    if component is None:
        return []
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 40:
        return []
    hull = cv2.convexHull(contour)
    found: list[np.ndarray] = [extreme_corners(hull.reshape(-1, 2))]
    peri = float(cv2.arcLength(hull, True))
    if peri < 10:
        return found
    for frac in (0.004, 0.008, 0.012, 0.02, 0.03, 0.045, 0.06, 0.08):
        approx = cv2.approxPolyDP(hull, frac * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            found.append(approx.reshape(4, 2).astype(np.float32))
            break
        if len(approx) < 4:
            break
    return found


def _prepare_mask(mask: np.ndarray) -> np.ndarray:
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def _edge_support(quad: np.ndarray, edges: np.ndarray) -> float:
    hits = 0
    total = 0
    pts = quad.reshape(4, 2)
    height, width = edges.shape
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        for t in np.linspace(0.05, 0.95, 12):
            x = int(round(float((1.0 - t) * x0 + t * x1)))
            y = int(round(float((1.0 - t) * y0 + t * y1)))
            if x < 1 or y < 1 or x >= width - 1 or y >= height - 1:
                continue
            total += 1
            if int(edges[y - 1 : y + 2, x - 1 : x + 2].max()) > 0:
                hits += 1
    if total == 0:
        return 0.0
    return hits / total


def _score_quad(
    quad: np.ndarray,
    white: np.ndarray,
    edges: np.ndarray,
) -> float:
    """Higher is better. Full-frame border quads score below zero."""
    height, width = white.shape
    pts = quad.reshape(4, 2).astype(np.float32)
    if not np.isfinite(pts).all():
        return -1.0
    area = float(cv2.contourArea(pts))
    frame = float(width * height)
    if area < 0.10 * frame:
        return -1.0
    if area > 0.95 * frame and _touches_border(pts, width, height):
        return -1.0
    side_min = 0.12 * min(width, height)
    for i in range(4):
        if float(np.linalg.norm(pts[i] - pts[(i + 1) % 4])) < side_min:
            return -1.0
    mask = np.zeros(white.shape, dtype=np.uint8)
    poly = np.asarray(np.rint(pts), dtype=np.int32)
    cv2.fillConvexPoly(mask, poly, (255,))
    inner = white[mask > 0]
    outer = white[mask == 0]
    if inner.size < 20 or outer.size < 20:
        return -1.0
    contrast = (float(inner.mean()) - float(outer.mean())) / 255.0
    if contrast < 0.08:
        return -1.0
    rect = cv2.minAreaRect(pts)
    rect_area = max(float(rect[1][0] * rect[1][1]), 1e-6)
    rectangularity = float(np.clip(area / rect_area, 0.0, 1.0))
    area_frac = area / frame
    area_score = 1.0 - min(abs(area_frac - 0.58) / 0.50, 1.0)
    border_penalty = 0.45 if _touches_border(pts, width, height) else 0.0
    support = _edge_support(pts, edges)
    return float(
        3.2 * contrast + 0.6 * rectangularity + 0.9 * area_score + 0.8 * support - border_penalty
    )


def _masks(image: np.ndarray, white: np.ndarray) -> list[np.ndarray]:
    blurred = np.asarray(cv2.GaussianBlur(white, (5, 5), 0), dtype=np.uint8)
    masks: list[np.ndarray] = []
    _level, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(np.asarray(otsu))
    for level in (130, 150, 170, 190):
        _t, mask = cv2.threshold(blurred, level, 255, cv2.THRESH_BINARY)
        masks.append(np.asarray(mask))
    for pct in (45, 58, 70):
        level = int(np.percentile(blurred, pct))
        _t, mask = cv2.threshold(blurred, max(level, 80), 255, cv2.THRESH_BINARY)
        masks.append(mask)
    block = _odd(min(image.shape[:2]) // 8)
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block,
        -8,
    )
    masks.append(adaptive)
    return masks


def _canny_mask(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    norm = _normalize_illumination(gray)
    blur = cv2.GaussianBlur(norm, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    return cast(np.ndarray, closed)


def _candidates(image: np.ndarray) -> list[np.ndarray]:
    white = _whiteness(image) if image.ndim == 3 else image
    found: list[np.ndarray] = []
    for mask in _masks(image, white):
        found.extend(_quads_from_mask(_prepare_mask(mask)))
    found.extend(_quads_from_mask(_prepare_mask(_canny_mask(image))))
    # Closed Canny is a line drawing; also take contours of the edge image directly.
    edges = _canny_mask(image)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    for contour in contours:
        if cv2.contourArea(contour) < 0.12 * image.shape[0] * image.shape[1]:
            continue
        hull = cv2.convexHull(contour)
        found.append(extreme_corners(hull.reshape(-1, 2)))
        peri = float(cv2.arcLength(hull, True))
        approx = cv2.approxPolyDP(hull, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            found.append(approx.reshape(4, 2).astype(np.float32))
    return found


def _fallback(width: int, height: int) -> np.ndarray:
    """A centered page-sized quad, never the image border."""
    mx = 0.18 * width
    my = 0.18 * height
    return np.array(
        [
            [mx, my],
            [width - 1 - mx, my],
            [width - 1 - mx, height - 1 - my],
            [mx, height - 1 - my],
        ],
        dtype=np.float32,
    )


def detect_page_corners(image: np.ndarray) -> np.ndarray:
    """
    Return page corners ordered top-left, top-right, bottom-right, bottom-left.

    The image border is never returned. When every proposal is rejected the
    result is a centered quad covering about two thirds of the frame. Frames
    wider than 640 px are detected on a downscale and the corners are mapped
    back, which keeps the same quad on a phone photo without a multi-second scan.
    """
    full_h, full_w = image.shape[:2]
    scale = 1.0
    if max(full_h, full_w) > 640:
        scale = 640.0 / float(max(full_h, full_w))
        resized = cv2.resize(
            image,
            (max(int(round(full_w * scale)), 32), max(int(round(full_h * scale)), 32)),
            interpolation=cv2.INTER_AREA,
        )
        image = np.asarray(resized)
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    height, width = gray.shape[:2]
    white = _whiteness(image) if image.ndim == 3 else gray
    norm = _normalize_illumination(gray)
    edges = cv2.Canny(cv2.GaussianBlur(norm, (5, 5), 0), 40, 120)
    best: np.ndarray | None = None
    best_score = -1.0
    for quad in _candidates(image):
        score = _score_quad(quad, white, edges)
        if score > best_score:
            best_score = score
            best = quad.reshape(4, 2).astype(np.float32)
    if best is None or best_score < 0:
        best = _fallback(width, height)
    ordered = order_corners(best)
    if float(cv2.contourArea(ordered)) > 0.95 * width * height and _touches_border(
        ordered, width, height
    ):
        ordered = order_corners(_fallback(width, height))
    if scale != 1.0:
        ordered = np.asarray(ordered, dtype=np.float32) / np.float32(scale)
        ordered = np.asarray(ordered, dtype=np.float32)
    return ordered
