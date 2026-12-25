"""Readability score monotonicity."""

import cv2
import numpy as np

from pagelift.quality import readability_score


def test_readability_blur_vs_sharp() -> None:
    img = np.full((120, 200, 3), 250, dtype=np.uint8)
    cv2.putText(img, "readable text sample", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    sharp = readability_score(img)
    blur = cv2.GaussianBlur(img, (15, 15), 5)
    blurred = readability_score(blur)
    assert blurred < sharp


def test_readability_contrast() -> None:
    hi = np.full((100, 180, 3), 255, dtype=np.uint8)
    cv2.putText(hi, "HIGH", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    lo = np.full((100, 180, 3), 200, dtype=np.uint8)
    cv2.putText(lo, "HIGH", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 120, 120), 2)
    assert readability_score(lo) < readability_score(hi)
