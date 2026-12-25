"""End-to-end scan pipeline: detect, rectify, dewarp, illuminate, binarise."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pagelift.binarize import low_vision_output
from pagelift.detect import detect_page_corners
from pagelift.dewarp import dewarp_page
from pagelift.illumination import remove_shadows
from pagelift.rectify import rectify_perspective


@dataclass
class ScanResult:
    """Intermediate and final images from the pipeline."""

    original: np.ndarray
    corners: np.ndarray
    annotated: np.ndarray
    rectified: np.ndarray
    dewarped: np.ndarray
    illuminated: np.ndarray
    output: np.ndarray


def draw_corners(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Draw detected quadrilateral on a copy of the image."""
    vis = image.copy()
    pts = corners.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [pts], True, (0, 200, 50), 3, cv2.LINE_AA)
    for i, (x, y) in enumerate(corners):
        cv2.circle(vis, (int(x), int(y)), 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            str(i),
            (int(x) + 4, int(y) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 80, 0),
            1,
            cv2.LINE_AA,
        )
    return vis


def scan_image(
    image: np.ndarray,
    *,
    low_vision: bool = False,
    invert: bool = False,
    scale: float = 1.0,
    skip_dewarp: bool = False,
) -> ScanResult:
    """Run full classical CV pipeline on a BGR document photo."""
    corners = detect_page_corners(image)
    annotated = draw_corners(image, corners)
    rectified = rectify_perspective(image, corners)
    dewarped = rectified if skip_dewarp else dewarp_page(rectified)
    illuminated = remove_shadows(dewarped)
    if low_vision:
        output = low_vision_output(illuminated, invert=invert, scale=scale)
    else:
        output = illuminated
    return ScanResult(
        original=image,
        corners=corners,
        annotated=annotated,
        rectified=rectified,
        dewarped=dewarped,
        illuminated=illuminated,
        output=output,
    )


def pipeline_stage_images(
    image: np.ndarray,
) -> dict[str, np.ndarray]:
    """Named stages for benchmarking."""
    corners = detect_page_corners(image)
    rectified = rectify_perspective(image, corners)
    dewarped = dewarp_page(rectified)
    full = remove_shadows(dewarped)
    return {
        "raw": image,
        "perspective": rectified,
        "dewarp": dewarped,
        "full": full,
    }
