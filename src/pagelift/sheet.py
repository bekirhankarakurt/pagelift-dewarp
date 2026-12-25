"""Cubic sheet camera shared by synthesis and dewarping.

The page is a developable surface. Across its width the height off the
supporting plane is the cubic

    z(xn) = alpha * xn**3 + beta * xn**2,    xn in [-1, 1].

A pinhole camera projects that surface. The homography which pins the four
projected corners to a rectangle removes every pose a flat page could explain,
so the remaining warp is the curl. This is the cubic-sheet construction
described by Matt Zucker (2016), re-derived here.
"""

from __future__ import annotations

import cv2
import numpy as np

# Camera distance in the same units as xn (page half-width is 1).
# Close enough that cubic depth is not absorbed by the corner homography:
# a fronto-parallel sheet still shifts interior pixels, and a tilted sheet
# leaves several pixels of curl after perspective rectification.
DIST = 2.5


def normalized_xy(
    x: np.ndarray,
    y: np.ndarray,
    width: float,
    height: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map pixel coordinates to page fractions ``xn, yn`` in ``[-1, 1]``."""
    xn = (np.asarray(x, dtype=np.float64) / max(width - 1.0, 1.0) - 0.5) * 2.0
    yn = (np.asarray(y, dtype=np.float64) / max(height - 1.0, 1.0) - 0.5) * 2.0
    return xn, yn


def sheet_z(xn: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Cubic sheet height. ``xn`` is the normalised horizontal coordinate."""
    x = np.asarray(xn, dtype=np.float64)
    return alpha * x**3 + beta * x**2


def peak_abs_z(alpha: float, beta: float) -> float:
    """Maximum ``|z|`` on ``xn in [-1, 1]``."""
    xs = np.linspace(-1.0, 1.0, 401)
    return float(np.max(np.abs(sheet_z(xs, alpha, beta))))


def rodrigues(rvec: np.ndarray) -> np.ndarray:
    """Rotation matrix from a Rodrigues vector."""
    rotation = np.asarray(rvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rotation))
    if theta < 1e-10:
        return np.eye(3)
    axis = rotation / theta
    kx, ky, kz = (float(axis[0]), float(axis[1]), float(axis[2]))
    skew = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    sinus = np.sin(theta)
    cosine = np.cos(theta)
    matrix = np.eye(3, dtype=np.float64) + sinus * skew + (1.0 - cosine) * (skew @ skew)
    return np.asarray(matrix, dtype=np.float64)


def _camera_xyz(
    xn: np.ndarray,
    yn: np.ndarray,
    z: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    dist: float,
) -> np.ndarray:
    pts = np.stack(
        [
            np.asarray(xn, dtype=np.float64),
            np.asarray(yn, dtype=np.float64),
            np.asarray(z, dtype=np.float64),
        ],
        axis=-1,
    ).reshape(-1, 3)
    cam = pts @ rodrigues(rvec).T
    tv = np.asarray(tvec, dtype=np.float64).reshape(3)
    cam[:, 0] += tv[0]
    cam[:, 1] += tv[1]
    cam[:, 2] += dist + tv[2]
    return np.asarray(cam, dtype=np.float64)


def canonical_project(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    beta: float,
    rvec: np.ndarray,
    tvec: np.ndarray,
    width: float,
    height: float,
    dist: float = DIST,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project flat-page pixels into the canonical camera.

    Focal length equals ``dist``, so with zero curl, zero rotation and zero
    translation the camera coordinates are exactly ``(xn, yn)``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    xn, yn = normalized_xy(x_arr, y_arr, width, height)
    z = sheet_z(xn, alpha, beta)
    cam = _camera_xyz(xn, yn, z, rvec, tvec, dist)
    depth = np.maximum(cam[:, 2], 1e-3)
    u = cam[:, 0] / depth * dist
    v = cam[:, 1] / depth * dist
    return u.reshape(x_arr.shape), v.reshape(y_arr.shape)


def min_depth(
    alpha: float,
    beta: float,
    rvec: np.ndarray,
    tvec: np.ndarray,
    dist: float = DIST,
) -> float:
    """Closest camera-space depth over corners, center and mid-edge samples."""
    xn = np.array([-1.0, 1.0, 1.0, -1.0, 0.0, 0.6, -0.6, 0.0, 0.0], dtype=np.float64)
    yn = np.array([-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.6, -0.6], dtype=np.float64)
    cam = _camera_xyz(xn, yn, sheet_z(xn, alpha, beta), rvec, tvec, dist)
    return float(np.min(cam[:, 2]))


def corner_pixels(width: float, height: float) -> np.ndarray:
    """Rectangle corners as top-left, top-right, bottom-right, bottom-left."""
    return np.array(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [width - 1.0, height - 1.0],
            [0.0, height - 1.0],
        ],
        dtype=np.float64,
    )


def rectifying_homography(
    alpha: float,
    beta: float,
    rvec: np.ndarray,
    tvec: np.ndarray,
    width: float,
    height: float,
    dist: float = DIST,
) -> np.ndarray | None:
    """
    Homography from canonical camera coordinates onto the pixel rectangle.

    Returns ``None`` when the projected corners are degenerate.
    """
    if min_depth(alpha, beta, rvec, tvec, dist) < 0.8:
        return None
    corners = corner_pixels(width, height)
    u, v = canonical_project(
        corners[:, 0],
        corners[:, 1],
        alpha,
        beta,
        rvec,
        tvec,
        width,
        height,
        dist,
    )
    src = np.stack([u, v], axis=1).astype(np.float32)
    if abs(float(cv2.contourArea(src))) < 1e-3:
        return None
    homography = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    matrix = np.asarray(homography, dtype=np.float64)
    if not np.isfinite(matrix).all() or float(np.max(np.abs(matrix))) > 1e5:
        return None
    return matrix


def apply_homography(
    u: np.ndarray,
    v: np.ndarray,
    homography: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a 3x3 homography to arrays of points."""
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    ones = np.ones(u_arr.shape, dtype=np.float64)
    pts = np.stack([u_arr, v_arr, ones], axis=-1)
    mapped = pts @ np.asarray(homography, dtype=np.float64).T
    depth = mapped[..., 2]
    depth = np.where(np.abs(depth) < 1e-8, 1e-8, depth)
    return mapped[..., 0] / depth, mapped[..., 1] / depth


def project_to_rectified(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    beta: float,
    rvec: np.ndarray,
    tvec: np.ndarray,
    width: float,
    height: float,
    dist: float = DIST,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Image position of flat-page pixels after the corner-pinning homography.

    Zero curl and an identity pose reproduce ``(x, y)``. Corners stay fixed
    for any curl; only the interior moves.
    """
    homography = rectifying_homography(alpha, beta, rvec, tvec, width, height, dist)
    if homography is None:
        return None
    u, v = canonical_project(x, y, alpha, beta, rvec, tvec, width, height, dist)
    return apply_homography(u, v, homography)
