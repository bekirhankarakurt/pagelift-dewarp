"""Tests for synthetic document generation."""

from pagelift.sheet import peak_abs_z
from pagelift.synth import generate_synthetic


def test_synth_deterministic() -> None:
    a = generate_synthetic(42, small=True, perspective_only=True)
    b = generate_synthetic(42, small=True, perspective_only=True)
    assert (a.warped == b.warped).all()
    assert (a.flat == b.flat).all()
    assert (a.corners == b.corners).all()
    assert (a.flat_to_photo == b.flat_to_photo).all()


def test_curl_amplitude_is_a_few_percent_of_page_width() -> None:
    result = generate_synthetic(3, small=True, perspective_only=False, curl=True)
    # xn spans [-1, 1], so the page width is 2 in the same units as z.
    fraction = peak_abs_z(result.alpha, result.beta) / 2.0
    assert 0.03 <= fraction <= 0.10
    flat = generate_synthetic(3, small=True, perspective_only=True)
    assert abs(flat.alpha) < 1e-9
    assert abs(flat.beta) < 1e-9
