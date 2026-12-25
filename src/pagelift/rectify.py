"""Perspective rectification from four page corners."""

from __future__ import annotations

import cv2
import numpy as np


def extreme_corners(pts: np.ndarray) -> np.ndarray:
    """Four silhouette corners (top-left, top-right, bottom-right, bottom-left)."""
    points = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    score = points.sum(axis=1)
    diff = np.diff(points, axis=1).reshape(-1)
    ordered = np.stack(
        [
            points[int(np.argmin(score))],
            points[int(np.argmin(diff))],
            points[int(np.argmax(score))],
            points[int(np.argmax(diff))],
        ]
    )
    return ordered.astype(np.float32)


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    return extreme_corners(np.asarray(pts, dtype=np.float32).reshape(4, 2))


def _output_size(corners: np.ndarray) -> tuple[int, int]:
    tl, tr, br, bl = corners
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    width = int(max(float(width_a), float(width_b)))
    height = int(max(float(height_a), float(height_b)))
    width = max(width, 32)
    height = max(height, 32)
    return width, height


def rectify_perspective(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """
    Warp the page region to a rectangle sized from edge lengths.

    Parameters
    ----------
    image:
        BGR input.
    corners:
        Four ordered corners in image space.
    """
    corners = order_corners(corners)
    out_w, out_h = _output_size(corners)
    dst = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    h_mat = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(
        image,
        h_mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
