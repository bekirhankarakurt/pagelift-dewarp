"""Dewarp behaviour on curled synthetic pages."""

import numpy as np

from pagelift.dewarp import dewarp_page
from pagelift.pipeline import pipeline_stage_images
from pagelift.quality import local_distortion_px
from pagelift.synth import generate_synthetic


def test_dewarp_reduces_local_distortion() -> None:
    perspective: list[float] = []
    dewarped: list[float] = []
    for seed in range(5):
        synth = generate_synthetic(seed, small=True, perspective_only=False, curl=True)
        stages = pipeline_stage_images(synth.warped)
        perspective.append(local_distortion_px(stages["perspective"], synth.flat))
        dewarped.append(local_distortion_px(stages["dewarp"], synth.flat))
    assert float(np.mean(dewarped)) <= 0.80 * float(np.mean(perspective))


def test_dewarp_identity_without_text() -> None:
    blank = np.full((120, 160, 3), 240, dtype=np.uint8)
    out = dewarp_page(blank)
    assert out.shape == blank.shape
    assert int(np.abs(out.astype(int) - blank.astype(int)).sum()) == 0
