"""Illumination normalisation tests."""

import numpy as np

from pagelift.illumination import normalize_illumination


def test_illumination_flattens_gradient() -> None:
    h, w = 180, 240
    xx = np.linspace(0.4, 1.0, w)
    base = np.tile(xx, (h, 1))
    img = (200 * base).astype(np.uint8)
    img = np.stack([img, img, img], axis=-1)
    bg_before = float(img[:, :, 0].astype(np.float32).std())
    out = normalize_illumination(img)
    bg_after = float(out[:, :, 0].astype(np.float32).std())
    reduction = 1.0 - bg_after / bg_before
    assert reduction > 0.8
