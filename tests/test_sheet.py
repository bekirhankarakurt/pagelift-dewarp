"""Cubic sheet projection identities."""

import numpy as np

from pagelift.sheet import project_to_rectified


def test_identity_projection_is_pixel_exact() -> None:
    width, height = 200.0, 150.0
    x = np.array([0.0, 199.0, 199.0, 0.0, 100.0, 40.0])
    y = np.array([0.0, 0.0, 149.0, 149.0, 75.0, 20.0])
    projected = project_to_rectified(
        x,
        y,
        0.0,
        0.0,
        np.zeros(3),
        np.zeros(3),
        width,
        height,
    )
    assert projected is not None
    pu, pv = projected
    assert np.allclose(pu, x, atol=1e-3)
    assert np.allclose(pv, y, atol=1e-3)


def test_curl_pins_corners_and_moves_interior() -> None:
    width, height = 200.0, 150.0
    corners_x = np.array([0.0, 199.0, 199.0, 0.0])
    corners_y = np.array([0.0, 0.0, 149.0, 149.0])
    projected = project_to_rectified(
        corners_x,
        corners_y,
        0.16,
        -0.05,
        np.zeros(3),
        np.zeros(3),
        width,
        height,
    )
    assert projected is not None
    pu, pv = projected
    assert np.allclose(pu, corners_x, atol=1e-2)
    assert np.allclose(pv, corners_y, atol=1e-2)
    interior = project_to_rectified(
        np.array([150.0]),
        np.array([40.0]),
        0.16,
        -0.05,
        np.zeros(3),
        np.zeros(3),
        width,
        height,
    )
    assert interior is not None
    iu, iv = interior
    assert abs(float(iu[0]) - 150.0) > 0.4 or abs(float(iv[0]) - 40.0) > 0.4
