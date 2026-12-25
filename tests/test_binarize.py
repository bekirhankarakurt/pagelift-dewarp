"""Adaptive binarisation vs Otsu on gradient text."""

import cv2
import numpy as np

from pagelift.binarize import otsu_binarize, sauvola, wolf_jolion


def _gradient_text_image() -> np.ndarray:
    h, w = 200, 300
    yy, xx = np.mgrid[0:h, 0:w]
    gray = (40 + 180 * (xx / w)).astype(np.uint8)
    for y in range(30, h, 28):
        cv2.putText(gray, "threshold test line", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)
    return gray


def _pixel_error(pred: np.ndarray, ref: np.ndarray) -> float:
    ref_bin = (ref < 200).astype(np.uint8) * 255
    return float((pred != ref_bin).mean())


def test_sauvola_wolf_beat_otsu() -> None:
    gray = _gradient_text_image()
    ref = gray.copy()
    otsu = otsu_binarize(gray)
    sau = sauvola(gray, window=15)
    wolf = wolf_jolion(gray, window=15)
    err_otsu = _pixel_error(otsu, ref)
    err_sau = _pixel_error(sau, ref)
    err_wolf = _pixel_error(wolf, ref)
    assert err_sau < err_otsu
    assert err_wolf < err_otsu
