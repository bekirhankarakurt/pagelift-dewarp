"""Page detection against synthetic ground-truth corners."""

import cv2
import numpy as np

from pagelift.detect import detect_page_corners
from pagelift.quality import corner_error
from pagelift.synth import generate_synthetic


def _page_fraction(result: object) -> float:
    from pagelift.synth import SynthResult

    assert isinstance(result, SynthResult)
    flat_h, flat_w = result.flat.shape[:2]
    n = 24
    xs = np.linspace(0, flat_w - 1, n).astype(int)
    ys = np.linspace(0, flat_h - 1, n).astype(int)
    top = result.flat_to_photo[0, xs]
    right = result.flat_to_photo[ys, -1]
    bottom = result.flat_to_photo[-1, xs][::-1]
    left = result.flat_to_photo[ys, 0][::-1]
    poly = np.concatenate([top, right, bottom, left], axis=0).astype(np.float32)
    photo_h, photo_w = result.warped.shape[:2]
    return float(cv2.contourArea(poly) / (photo_h * photo_w))


def test_page_fills_mid_frame() -> None:
    for perspective_only in (True, False):
        result = generate_synthetic(
            1,
            small=True,
            perspective_only=perspective_only,
            curl=not perspective_only,
        )
        frac = _page_fraction(result)
        assert 0.45 <= frac <= 0.75
        height, width = result.warped.shape[:2]
        assert float(result.corners[:, 0].min()) > width * 0.02
        assert float(result.corners[:, 1].min()) > height * 0.02
        assert float(result.corners[:, 0].max()) < width * 0.98
        assert float(result.corners[:, 1].max()) < height * 0.98


def test_detection_corners_not_border_and_within_8px() -> None:
    for perspective_only in (True, False):
        errors: list[float] = []
        for seed in range(5):
            synth = generate_synthetic(
                seed,
                small=True,
                perspective_only=perspective_only,
                curl=not perspective_only,
            )
            detected = detect_page_corners(synth.warped)
            height, width = synth.warped.shape[:2]
            border = np.array(
                [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                dtype=np.float32,
            )
            assert corner_error(detected, border) > 8.0
            err = corner_error(detected, synth.corners)
            errors.append(err)
        assert float(np.median(errors)) < 8.0
        assert max(errors) < 8.0
