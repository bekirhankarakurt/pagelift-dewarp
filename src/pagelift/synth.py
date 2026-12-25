"""Synthetic benchmark generator: flat document plus curl or perspective warping.

The photo is a pinhole view of a cubic sheet (or of a flat page) sitting on a
darker textured desk. The page fills about half to three quarters of the
frame. Ground truth is the flat page, its four corners in the photo, and the
exact map from every flat pixel to the photo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np

from pagelift.rectify import extreme_corners, order_corners
from pagelift.sheet import (
    DIST,
    canonical_project,
    min_depth,
    peak_abs_z,
)

PHOTO_W = 1000
PHOTO_H = 750
FLAT_W = 720
FLAT_H = 540
SMALL_PHOTO_W = 520
SMALL_PHOTO_H = 390
SMALL_FLAT_W = 360
SMALL_FLAT_H = 270

_BODY = (
    "Low-vision readers need a flat high-contrast page.",
    "Text to speech fails when baselines drift and curl.",
    "This synthetic page is the ground-truth document.",
    "A heading, rules and a table give the detector edges.",
    "Cubic sheet curl bends these lines into smooth arcs.",
    "Perspective is removed before the curl is estimated.",
    "Sauvola thresholding keeps the faint strokes intact.",
    "Even lighting comes from dividing out the background.",
    "The stack is classical OpenCV, NumPy and SciPy.",
    "Each text line is a measurement of the page surface.",
    "Shadows stay mild so paper stays brighter than the desk.",
    "Page corners sit inside the frame, never on its border.",
    "Local distortion is the shift of each tile from truth.",
    "A readable scan is straight, bright and high contrast.",
)


@dataclass(frozen=True)
class SynthResult:
    """Warped photo, flat page, corners, camera, and the flat-to-photo map.

    ``flat_to_photo`` has shape ``(flat_h, flat_w, 2)`` and stores photo
    ``(x, y)`` for every flat-page pixel. ``alpha`` and ``beta`` are the cubic
    sheet coefficients (both zero for a perspective-only page). ``rvec`` and
    ``tvec`` are the camera pose in the normalised page frame.
    """

    warped: np.ndarray
    flat: np.ndarray
    corners: np.ndarray
    flat_to_photo: np.ndarray
    alpha: float
    beta: float
    rvec: np.ndarray
    tvec: np.ndarray


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def render_flat_document(
    width: int = FLAT_W,
    height: int = FLAT_H,
    seed: int = 0,
) -> np.ndarray:
    """Render a white page with a heading, paragraphs, rules and a table."""
    page = np.full((height, width, 3), 252, dtype=np.uint8)
    margin_x = max(int(width * 0.08), 8)
    margin_y = max(int(height * 0.07), 8)
    scale = max(min(width, height) / 540.0, 0.45)
    line_h = max(int(round(height * 0.062)), 16)
    y = margin_y + int(line_h * 1.1)
    heading = "Pagelift Reading Copy"
    cv2.putText(
        page,
        heading,
        (margin_x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85 * scale,
        (16, 16, 16),
        1 if scale < 0.85 else 2,
        cv2.LINE_AA,
    )
    y += int(line_h * 0.55)
    cv2.line(page, (margin_x, y), (width - margin_x, y), (25, 25, 25), 2)
    y += line_h
    font = 0.46 * scale
    color = (22, 22, 22)
    max_w = width - 2 * margin_x
    for sentence in _BODY:
        words = sentence.split()
        line = ""
        for word in words:
            trial = (line + " " + word).strip()
            (tw, _), _ = cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
            if tw > max_w and line:
                if y > height - margin_y - line_h:
                    break
                cv2.putText(
                    page,
                    line,
                    (margin_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                y += line_h
                line = word
            else:
                line = trial
        if line and y <= height - margin_y - line_h:
            cv2.putText(
                page,
                line,
                (margin_x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font,
                color,
                1,
                cv2.LINE_AA,
            )
            y += line_h
        y += int(line_h * 0.15)
    if y < height - margin_y - int(2.6 * line_h):
        top = y
        tbl_h = int(2.4 * line_h)
        tbl_w = max_w
        cv2.rectangle(
            page,
            (margin_x, top),
            (margin_x + tbl_w, top + tbl_h),
            (30, 30, 30),
            2,
        )
        for frac in (0.34, 0.67):
            x = margin_x + int(tbl_w * frac)
            cv2.line(page, (x, top), (x, top + tbl_h), (30, 30, 30), 1)
        mid = top + tbl_h // 2
        cv2.line(page, (margin_x, mid), (margin_x + tbl_w, mid), (30, 30, 30), 2)
        cv2.putText(
            page,
            "SSIM",
            (margin_x + 8, top + int(line_h * 0.7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font * 0.9,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            page,
            "curl",
            (margin_x + 8, mid + int(line_h * 0.7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font * 0.9,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    label = f"seed {seed}"
    cv2.putText(
        page,
        label,
        (margin_x, height - margin_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font,
        (70, 70, 70),
        1,
        cv2.LINE_AA,
    )
    return page


def _boundary(flat_w: int, flat_h: int, n: int = 28) -> np.ndarray:
    xs = np.linspace(0, flat_w - 1, n)
    ys = np.linspace(0, flat_h - 1, n)
    top = np.stack([xs, np.zeros(n)], axis=1)
    right = np.stack([np.full(n, flat_w - 1.0), ys], axis=1)
    bottom = np.stack([xs[::-1], np.full(n, flat_h - 1.0)], axis=1)
    left = np.stack([np.zeros(n), ys[::-1]], axis=1)
    poly = np.concatenate([top[:-1], right[:-1], bottom[:-1], left[:-1]], axis=0)
    return np.asarray(poly, dtype=np.float64)


def _shoelace(poly: np.ndarray) -> float:
    x = poly[:, 0]
    y = poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _corner_distance(a: np.ndarray, b: np.ndarray) -> float:
    left = a.reshape(4, 2).astype(np.float64)
    right = b.reshape(4, 2).astype(np.float64)
    best = 1e9
    for winding in (right, right[::-1]):
        for shift in range(4):
            rolled = np.roll(winding, shift, axis=0)
            best = min(best, float(np.linalg.norm(left - rolled, axis=1).mean()))
    return best


def _sample_curl(rng: np.random.Generator) -> tuple[float, float]:
    # 7–10% of page width (page width is 2 in normalised units) so the bend
    # is still obvious after a corner homography.
    target = float(rng.uniform(0.14, 0.20))
    alpha = float(rng.uniform(0.55, 1.0))
    if rng.random() < 0.5:
        alpha = -alpha
    beta = float(rng.uniform(-0.45, 0.45))
    peak = peak_abs_z(alpha, beta)
    alpha *= target / peak
    beta *= target / peak
    return alpha, beta


def _sample_pose(rng: np.random.Generator, *, curled: bool) -> tuple[np.ndarray, np.ndarray]:
    if curled:
        # A real tilt keeps cubic depth from being absorbed by the corner homography.
        sign_x = -1.0 if rng.random() < 0.5 else 1.0
        sign_y = -1.0 if rng.random() < 0.5 else 1.0
        rvec = np.array(
            [
                sign_x * rng.uniform(0.48, 0.78),
                sign_y * rng.uniform(0.18, 0.42),
                rng.uniform(-0.08, 0.08),
            ],
            dtype=np.float64,
        )
    else:
        rvec = np.array(
            [
                rng.uniform(-0.42, 0.42),
                rng.uniform(-0.48, 0.48),
                rng.uniform(-0.22, 0.22),
            ],
            dtype=np.float64,
        )
    tvec = np.array(
        [rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), 0.0],
        dtype=np.float64,
    )
    return rvec, tvec


def _place(
    canonical_xy: np.ndarray,
    photo_w: int,
    photo_h: int,
    rng: np.random.Generator,
) -> tuple[float, float, float] | None:
    """Uniform scale and translation taking canonical points into the photo."""
    min_x = float(canonical_xy[:, 0].min())
    max_x = float(canonical_xy[:, 0].max())
    min_y = float(canonical_xy[:, 1].min())
    max_y = float(canonical_xy[:, 1].max())
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    margin = 0.035 * min(photo_w, photo_h)
    usable_w = photo_w - 2.0 * margin
    usable_h = photo_h - 2.0 * margin
    if usable_w < 20 or usable_h < 20:
        return None
    target = float(rng.uniform(0.50, 0.70))
    area = _shoelace(canonical_xy)
    if area < 1e-6:
        return None
    scale = float(np.sqrt(target * photo_w * photo_h / area))
    scale = min(scale, 0.96 * usable_w / span_x, 0.96 * usable_h / span_y)
    if scale <= 0:
        return None
    su0 = scale * min_x
    su1 = scale * max_x
    sv0 = scale * min_y
    sv1 = scale * max_y
    tx_lo = margin - su0
    tx_hi = (photo_w - 1 - margin) - su1
    ty_lo = margin - sv0
    ty_hi = (photo_h - 1 - margin) - sv1
    if tx_hi <= tx_lo or ty_hi <= ty_lo:
        return None
    tx = float(rng.uniform(tx_lo, tx_hi))
    ty = float(rng.uniform(ty_lo, ty_hi))
    return scale, tx, ty


def _project_flat(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    beta: float,
    rvec: np.ndarray,
    tvec: np.ndarray,
    flat_w: int,
    flat_h: int,
    scale: float,
    tx: float,
    ty: float,
) -> tuple[np.ndarray, np.ndarray]:
    u, v = canonical_project(
        x,
        y,
        alpha,
        beta,
        rvec,
        tvec,
        float(flat_w),
        float(flat_h),
        DIST,
    )
    return scale * u + tx, scale * v + ty


def _rows_increase(u_row: np.ndarray) -> bool:
    return bool(np.all(np.diff(u_row) > 0.15))


def _fill_interior_cracks(
    map_x: np.ndarray,
    map_y: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Fill 1-pixel gaps that are surrounded by already-mapped page pixels."""
    kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    filled = valid.copy()
    for _ in range(2):
        count = cv2.filter2D(filled.astype(np.float32), -1, kernel, borderType=cv2.BORDER_CONSTANT)
        holes = (~filled) & (count >= 3)
        if not np.any(holes):
            break
        known_x = np.where(filled, map_x, 0).astype(np.float32)
        known_y = np.where(filled, map_y, 0).astype(np.float32)
        sum_x = cv2.filter2D(known_x, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        sum_y = cv2.filter2D(known_y, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        map_x[holes] = sum_x[holes] / count[holes]
        map_y[holes] = sum_y[holes] / count[holes]
        filled[holes] = True
    return filled


def _desk(photo_h: int, photo_w: int, rng: np.random.Generator) -> np.ndarray:
    """Dark wood or fabric. Value stays well below the paper."""
    hue = float(rng.uniform(0, 179))
    sat = float(rng.uniform(70, 170))
    base = float(rng.uniform(42, 78))
    noise_raw = np.asarray(rng.random((photo_h, photo_w)), dtype=np.float32)
    blurred = cv2.GaussianBlur(noise_raw, (0, 0), float(rng.uniform(1.5, 4.5)))
    noise = np.asarray(blurred, dtype=np.float64)
    noise = (noise - float(noise.min())) / (float(noise.max() - noise.min()) + 1e-6)
    if rng.random() < 0.55:
        period = float(rng.uniform(6, 16))
        yy = np.linspace(0, period, photo_h, dtype=np.float64)[:, None]
        grain = 0.5 + 0.5 * np.sin((yy + noise * 2.5) * (2.0 * np.pi))
        texture = np.asarray(0.55 * noise + 0.45 * grain, dtype=np.float64)
    else:
        texture = noise
    value = np.clip(base + texture * float(rng.uniform(18, 32)), 28, 112)
    hue_img = np.clip(hue + (noise - 0.5) * 10.0, 0, 179)
    sat_img = np.clip(sat + (noise - 0.5) * 24.0, 40, 210)
    hsv = np.stack(
        [hue_img.astype(np.uint8), sat_img.astype(np.uint8), value.astype(np.uint8)],
        axis=-1,
    )
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return np.asarray(bgr, dtype=np.uint8)


def _shade(photo_h: int, photo_w: int, rng: np.random.Generator) -> np.ndarray:
    """Mild vignette and shadow. Darkening at the image border stays small."""
    yy, xx = np.mgrid[0:photo_h, 0:photo_w].astype(np.float32)
    radius = (xx / photo_w - 0.5) ** 2 + (yy / photo_h - 0.5) ** 2
    vignette = 1.0 - 0.08 * radius
    angle = float(rng.uniform(0, np.pi))
    gradient = 0.94 + 0.08 * (np.cos(angle) * (xx / photo_w) + np.sin(angle) * (yy / photo_h))
    cx = float(rng.uniform(0.3, 0.7)) * photo_w
    cy = float(rng.uniform(0.3, 0.7)) * photo_h
    sigma = 0.5 * max(photo_w, photo_h)
    blob = 1.0 - 0.10 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))
    shade = vignette * gradient * blob
    return np.asarray(np.clip(shade, 0.84, 1.04), dtype=np.float32)


def _photo_effects(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    shade = _shade(image.shape[0], image.shape[1], rng)
    noisy = image.astype(np.float32) * shade[..., None]
    noisy += rng.normal(0.0, 2.2, noisy.shape).astype(np.float32)
    noisy_u8 = np.asarray(np.clip(noisy, 0, 255), dtype=np.uint8)
    quality = int(rng.integers(74, 90))
    ok, encoded = cv2.imencode(".jpg", noisy_u8, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return cast(np.ndarray, noisy_u8)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        return noisy_u8
    return cast(np.ndarray, np.asarray(decoded, dtype=np.uint8))


def _attempt(
    rng: np.random.Generator,
    flat: np.ndarray,
    photo_w: int,
    photo_h: int,
    *,
    curled: bool,
) -> SynthResult | None:
    flat_h, flat_w = flat.shape[:2]
    if curled:
        alpha, beta = _sample_curl(rng)
    else:
        alpha, beta = 0.0, 0.0
    rvec, tvec = _sample_pose(rng, curled=curled)
    if min_depth(alpha, beta, rvec, tvec, DIST) < 1.4:
        return None
    boundary = _boundary(flat_w, flat_h)
    bu, bv = canonical_project(
        boundary[:, 0],
        boundary[:, 1],
        alpha,
        beta,
        rvec,
        tvec,
        float(flat_w),
        float(flat_h),
        DIST,
    )
    canonical_boundary = np.stack([bu, bv], axis=1)
    placed = _place(canonical_boundary, photo_w, photo_h, rng)
    if placed is None:
        return None
    scale, tx, ty = placed
    photo_boundary = np.stack(
        [scale * canonical_boundary[:, 0] + tx, scale * canonical_boundary[:, 1] + ty],
        axis=1,
    )
    margin = 0.03 * min(photo_w, photo_h)
    if (
        float(photo_boundary[:, 0].min()) < margin
        or float(photo_boundary[:, 1].min()) < margin
        or float(photo_boundary[:, 0].max()) > photo_w - 1 - margin
        or float(photo_boundary[:, 1].max()) > photo_h - 1 - margin
    ):
        return None
    frac = _shoelace(photo_boundary) / float(photo_w * photo_h)
    if not 0.45 <= frac <= 0.75:
        return None
    flat_corners = np.array(
        [[0, 0], [flat_w - 1, 0], [flat_w - 1, flat_h - 1], [0, flat_h - 1]],
        dtype=np.float64,
    )
    cu, cv = _project_flat(
        flat_corners[:, 0],
        flat_corners[:, 1],
        alpha,
        beta,
        rvec,
        tvec,
        flat_w,
        flat_h,
        scale,
        tx,
        ty,
    )
    corners = np.stack([cu, cv], axis=1).astype(np.float32)
    if _corner_distance(extreme_corners(photo_boundary), corners) > 2.5:
        return None
    ordered = order_corners(corners)
    if float(np.linalg.norm(ordered - corners, axis=1).mean()) > 1.5:
        return None
    mid = flat_h // 2
    sample_x = np.linspace(0, flat_w - 1, 16)
    row_u, _row_v = _project_flat(
        sample_x,
        np.full_like(sample_x, mid),
        alpha,
        beta,
        rvec,
        tvec,
        flat_w,
        flat_h,
        scale,
        tx,
        ty,
    )
    if not _rows_increase(row_u):
        return None

    ys, xs = np.mgrid[0:flat_h, 0:flat_w]
    pu, pv = _project_flat(
        xs.ravel().astype(np.float64),
        ys.ravel().astype(np.float64),
        alpha,
        beta,
        rvec,
        tvec,
        flat_w,
        flat_h,
        scale,
        tx,
        ty,
    )
    flat_to_photo = np.stack([pu, pv], axis=1).reshape(flat_h, flat_w, 2).astype(np.float32)
    grid_x = 18 if flat_w < 500 else 24
    grid_y = 14 if flat_h < 400 else 18
    page, mask = _warp_flat(flat, photo_w, photo_h, flat_to_photo, grid_x, grid_y)
    if int(mask.sum()) < 0.40 * photo_w * photo_h:
        return None
    photo = _desk(photo_h, photo_w, rng)
    photo[mask] = page[mask]
    warped = _photo_effects(photo, rng)
    return SynthResult(
        warped=warped,
        flat=flat,
        corners=corners,
        flat_to_photo=flat_to_photo,
        alpha=float(alpha),
        beta=float(beta),
        rvec=np.asarray(rvec, dtype=np.float64).copy(),
        tvec=np.asarray(tvec, dtype=np.float64).copy(),
    )


def _warp_flat(
    flat: np.ndarray,
    photo_w: int,
    photo_h: int,
    flat_to_photo: np.ndarray,
    grid_x: int,
    grid_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    flat_h, flat_w = flat.shape[:2]
    xs = np.linspace(0, flat_w - 1, grid_x)
    ys = np.linspace(0, flat_h - 1, grid_y)
    yi = np.clip(np.rint(ys).astype(int), 0, flat_h - 1)
    xi = np.clip(np.rint(xs).astype(int), 0, flat_w - 1)
    gu = flat_to_photo[yi[:, None], xi[None, :], 0]
    gv = flat_to_photo[yi[:, None], xi[None, :], 1]
    map_x = np.full((photo_h, photo_w), -1.0, dtype=np.float32)
    map_y = np.full((photo_h, photo_w), -1.0, dtype=np.float32)
    for i in range(grid_y - 1):
        for j in range(grid_x - 1):
            src = np.array(
                [
                    [xs[j], ys[i]],
                    [xs[j + 1], ys[i]],
                    [xs[j + 1], ys[i + 1]],
                    [xs[j], ys[i + 1]],
                ],
                dtype=np.float32,
            )
            dst = np.array(
                [
                    [gu[i, j], gv[i, j]],
                    [gu[i, j + 1], gv[i, j + 1]],
                    [gu[i + 1, j + 1], gv[i + 1, j + 1]],
                    [gu[i + 1, j], gv[i + 1, j]],
                ],
                dtype=np.float32,
            )
            if abs(float(cv2.contourArea(dst))) < 1.5:
                continue
            center = dst.mean(axis=0, keepdims=True)
            dst_fill = (center + (dst - center) * 1.06).astype(np.float32)
            homography = cv2.getPerspectiveTransform(dst_fill, src)
            min_x = max(int(np.floor(float(dst_fill[:, 0].min()))) - 1, 0)
            max_x = min(int(np.ceil(float(dst_fill[:, 0].max()))) + 1, photo_w - 1)
            min_y = max(int(np.floor(float(dst_fill[:, 1].min()))) - 1, 0)
            max_y = min(int(np.ceil(float(dst_fill[:, 1].max()))) + 1, photo_h - 1)
            if max_x <= min_x or max_y <= min_y:
                continue
            offset = np.array([min_x, min_y], dtype=np.float32)
            poly = np.asarray(np.rint(dst_fill - offset), dtype=np.int32)
            height = max_y - min_y + 1
            width = max_x - min_x + 1
            cell = np.zeros((height, width), dtype=np.uint8)
            cv2.fillConvexPoly(cell, poly, (255,))
            yy, xx = np.mgrid[min_y : max_y + 1, min_x : max_x + 1]
            ones = np.ones(xx.shape, dtype=np.float64)
            pts = np.stack([xx.astype(np.float64), yy.astype(np.float64), ones], axis=-1)
            mapped = pts @ np.asarray(homography, dtype=np.float64).T
            depth = np.where(np.abs(mapped[..., 2]) < 1e-8, 1e-8, mapped[..., 2])
            fx = np.clip(mapped[..., 0] / depth, 0, flat_w - 1).astype(np.float32)
            fy = np.clip(mapped[..., 1] / depth, 0, flat_h - 1).astype(np.float32)
            selected = cell > 0
            map_x[min_y : max_y + 1, min_x : max_x + 1][selected] = fx[selected]
            map_y[min_y : max_y + 1, min_x : max_x + 1][selected] = fy[selected]
    valid = _fill_interior_cracks(map_x, map_y, map_x >= 0)
    page = cv2.remap(
        flat,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return page, valid


def generate_synthetic(
    seed: int = 0,
    *,
    small: bool = False,
    perspective_only: bool = False,
    curl: bool = True,
) -> SynthResult:
    """
    Build one synthetic photo and its ground truth.

    Parameters
    ----------
    seed:
        RNG seed. The same seed always rebuilds the same photo.
    small:
        Use a smaller frame so tests stay quick.
    perspective_only:
        Project a flat page (no cubic curl).
    curl:
        Use the cubic sheet when ``perspective_only`` is false.
    """
    if small:
        photo_w, photo_h = SMALL_PHOTO_W, SMALL_PHOTO_H
        flat_w, flat_h = SMALL_FLAT_W, SMALL_FLAT_H
    else:
        photo_w, photo_h = PHOTO_W, PHOTO_H
        flat_w, flat_h = FLAT_W, FLAT_H
    flat = render_flat_document(flat_w, flat_h, seed)
    rng = _rng(seed)
    curled = curl and not perspective_only
    for _ in range(40):
        result = _attempt(rng, flat, photo_w, photo_h, curled=curled)
        if result is not None:
            return result
    raise RuntimeError(f"Could not place a synthetic page for seed {seed}")


def save_synth_batch(out_dir: str, n: int, seed: int = 0, small: bool = False) -> None:
    """Write ``n`` warped photos plus flat images and ground-truth npz files."""
    os.makedirs(out_dir, exist_ok=True)
    for i in range(n):
        result = generate_synthetic(seed + i, small=small)
        base = os.path.join(out_dir, f"synth_{seed + i:04d}")
        cv2.imwrite(base + "_warped.png", result.warped)
        cv2.imwrite(base + "_flat.png", result.flat)
        np.savez(
            base + "_gt.npz",
            corners=result.corners,
            flat_to_photo=result.flat_to_photo,
            alpha=result.alpha,
            beta=result.beta,
            rvec=result.rvec,
            tvec=result.tvec,
        )
