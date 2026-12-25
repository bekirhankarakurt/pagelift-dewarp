"""Cubic-sheet dewarping from text-line geometry.

Text lines are read as strips across the rectified page. Their samples should
be the image of straight rules on the flat sheet, so a pinhole view of
``z = alpha x^3 + beta x^2`` is fit by minimising the distance from each
sample to the projected horizontal rule. A coarse grid over tilt and curl
finds the basin (the corner homography flattens the loss at the identity),
then ``scipy.optimize.minimize`` polishes rotation, translation and the cubic
coefficients. The fitted surface is inverted with ``cv2.remap``.

The parameterisation follows Matt Zucker, "Page dewarping" (2016), implemented
independently.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize

from pagelift.sheet import project_to_rectified

MIN_LINES = 4
_MAX_LINES = 8
_POINTS_PER_LINE = 5


@dataclass
class TextLine:
    """Samples along one text line, ordered left to right."""

    xs: np.ndarray
    ys: np.ndarray


@dataclass
class SheetFit:
    """Cubic-sheet parameters and the lines they were fit to."""

    rvec: np.ndarray
    tvec: np.ndarray
    alpha: float
    beta: float
    rmse_before: float
    rmse_after: float
    lines: list[TextLine]


def _odd(value: int) -> int:
    value = max(int(value), 3)
    return value if value % 2 == 1 else value + 1


def _text_mask(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    block = _odd(max(15, min(gray.shape) // 18))
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        8,
    )
    v_height = max(15, gray.shape[0] // 10)
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_height))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    binary = cv2.subtract(binary, vertical)
    k_width = max(7, gray.shape[1] // 28)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_width, 1))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return closed


def _peaks(proj: np.ndarray, max_run: int) -> list[float]:
    if float(proj.max()) < 12.0:
        return []
    level = max(8.0, 0.28 * float(proj.max()))
    mask = proj >= level
    peaks: list[float] = []
    index = 0
    n = int(proj.shape[0])
    while index < n:
        if not bool(mask[index]):
            index += 1
            continue
        end = index
        while end < n and bool(mask[end]):
            end += 1
        if 1 <= (end - index) <= max_run:
            weights = proj[index:end].astype(np.float64)
            ys = np.arange(index, end, dtype=np.float64)
            total = float(weights.sum())
            if total > 0:
                peaks.append(float((ys * weights).sum() / total))
        index = end
    return peaks


@dataclass
class _Track:
    y: float
    vy: float
    pts: list[tuple[float, float]]


def _link_peaks(
    strip_peaks: list[list[float]],
    strip_x: list[float],
    *,
    gate: float,
    min_strips: int,
    min_width: float,
) -> list[TextLine]:
    active: list[_Track] = []
    finished: list[list[tuple[float, float]]] = []
    for x, peaks in zip(strip_x, strip_peaks, strict=True):
        ordered = sorted(peaks)
        used = [False] * len(ordered)
        nxt: list[_Track] = []
        for track in sorted(active, key=lambda item: -len(item.pts)):
            expect = track.y + track.vy
            best_i = -1
            best_d = gate
            for i, y in enumerate(ordered):
                if used[i]:
                    continue
                distance = abs(y - expect)
                if distance < best_d:
                    best_d = distance
                    best_i = i
            if best_i >= 0:
                y = ordered[best_i]
                used[best_i] = True
                track.pts.append((x, y))
                track.vy = 0.55 * track.vy + 0.45 * (y - track.y)
                track.y = y
                nxt.append(track)
            elif len(track.pts) >= min_strips:
                finished.append(track.pts)
        for i, y in enumerate(ordered):
            if not used[i]:
                nxt.append(_Track(y=y, vy=0.0, pts=[(x, y)]))
        active = nxt
    for track in active:
        if len(track.pts) >= min_strips:
            finished.append(track.pts)
    lines: list[TextLine] = []
    for pts in finished:
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        if float(xs[-1] - xs[0]) < min_width:
            continue
        lines.append(TextLine(xs=xs, ys=ys))
    lines.sort(key=lambda line: float(line.ys.mean()))
    # Drop a line that sits on top of the previous one (double peak of one stroke).
    merged: list[TextLine] = []
    for line in lines:
        if merged and abs(float(line.ys.mean()) - float(merged[-1].ys.mean())) < gate * 0.85:
            continue
        merged.append(line)
    return merged


def extract_text_lines(gray: np.ndarray) -> list[TextLine]:
    """Group text pixels into lines and sample each line across the page."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    mask = _text_mask(gray)
    n_strips = 12 if width >= 280 else 8
    strip_w = width / n_strips
    peaks: list[list[float]] = []
    xs: list[float] = []
    max_run = max(10, height // 7)
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
    kernel /= kernel.sum()
    for s in range(n_strips):
        x0 = int(s * strip_w)
        x1 = max(int((s + 1) * strip_w), x0 + 1)
        proj = mask[:, x0:x1].mean(axis=1).astype(np.float64)
        proj = np.convolve(proj, kernel, mode="same")
        peaks.append(_peaks(proj, max_run))
        xs.append(0.5 * (x0 + x1 - 1))
    gate = max(6.0, 0.028 * height)
    return _link_peaks(
        peaks,
        xs,
        gate=gate,
        min_strips=max(4, n_strips // 3),
        min_width=0.38 * width,
    )


def draw_text_spans(image: np.ndarray, lines: list[TextLine] | None = None) -> np.ndarray:
    """Draw detected spans on a BGR copy of ``image``."""
    if image.ndim == 2:
        visual = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        gray = image
    else:
        visual = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if lines is None:
        lines = extract_text_lines(gray)
    for index, line in enumerate(lines):
        color = (40, 210, 40) if index % 2 == 0 else (0, 165, 255)
        pts = np.stack([line.xs, line.ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 2:
            cv2.polylines(visual, [pts], False, color, 2, cv2.LINE_AA)
        for x, y in zip(line.xs, line.ys, strict=True):
            cv2.circle(visual, (int(round(x)), int(round(y))), 3, (0, 0, 220), -1, cv2.LINE_AA)
    return visual


def _select_lines(lines: list[TextLine]) -> list[TextLine]:
    if len(lines) <= _MAX_LINES:
        return lines
    pick = np.linspace(0, len(lines) - 1, _MAX_LINES).astype(int)
    return [lines[int(i)] for i in pick]


def _observations(
    lines: list[TextLine],
) -> tuple[np.ndarray, np.ndarray]:
    obs_x: list[float] = []
    obs_y: list[float] = []
    ids: list[int] = []
    for lid, line in enumerate(lines):
        count = len(line.xs)
        if count > _POINTS_PER_LINE:
            index = np.linspace(0, count - 1, _POINTS_PER_LINE).astype(int)
        else:
            index = np.arange(count)
        for i in index:
            obs_x.append(float(line.xs[int(i)]))
            obs_y.append(float(line.ys[int(i)]))
            ids.append(lid)
    obs = np.stack([np.array(obs_x), np.array(obs_y)], axis=1)
    return obs, np.array(ids, dtype=np.int32)


def _curve_mse(
    cam: np.ndarray,
    obs: np.ndarray,
    line_ids: np.ndarray,
    n_lines: int,
    width: int,
    height: int,
) -> float:
    """Mean squared distance from samples to the nearest projected text rule.

    Each line keeps a single flat ``y``. Along that rule the flat ``x`` is the
    closest point on the polyline, so the loss is the geometric reprojection
    error of Zucker's sheet and not a pixel-grid quantisation.
    """
    nx, ny = 32, 20
    xs = np.linspace(0.0, float(width - 1), nx)
    ys = np.linspace(0.0, float(height - 1), ny)
    grid_x, grid_y = np.meshgrid(xs, ys)
    projected = project_to_rectified(
        grid_x.ravel(),
        grid_y.ravel(),
        float(cam[6]),
        float(cam[7]),
        cam[0:3],
        cam[3:6],
        float(width),
        float(height),
    )
    if projected is None:
        return 1e4
    pu, pv = projected
    if not np.isfinite(pu).all() or not np.isfinite(pv).all():
        return 1e4
    pu_grid = pu.reshape(ny, nx)
    pv_grid = pv.reshape(ny, nx)
    ax, ay = pu_grid[:, :-1], pv_grid[:, :-1]
    bx, by = pu_grid[:, 1:], pv_grid[:, 1:]
    abx = bx - ax
    aby = by - ay
    ab2 = abx * abx + aby * aby + 1e-12
    total = 0.0
    used = 0
    for i in range(n_lines):
        selected = np.flatnonzero(line_ids == i)
        if selected.size == 0:
            continue
        ox = obs[selected, 0][:, None, None]
        oy = obs[selected, 1][:, None, None]
        along = np.clip(((ox - ax) * abx + (oy - ay) * aby) / ab2, 0.0, 1.0)
        dx = ox - (ax + along * abx)
        dy = oy - (ay + along * aby)
        per_y = (dx * dx + dy * dy).min(axis=2).mean(axis=0)
        total += float(per_y.min())
        used += 1
    if used == 0:
        return 1e4
    return total / float(used)


def _refine_axis(
    cam: np.ndarray,
    index: int,
    span: float,
    step: float,
    obs: np.ndarray,
    line_ids: np.ndarray,
    n_lines: int,
    width: int,
    height: int,
    best: float,
) -> float:
    """Minimise along one coordinate and write the winner back into ``cam``."""
    center = float(cam[index])
    best_value = center
    position = center - span
    while position <= center + span + 1e-9:
        cam[index] = position
        score = _curve_mse(cam, obs, line_ids, n_lines, width, height)
        if score < best:
            best = score
            best_value = position
        position += step
    cam[index] = best_value
    return best


def _fit_parameters(
    obs: np.ndarray,
    line_ids: np.ndarray,
    n_lines: int,
    width: int,
    height: int,
) -> tuple[np.ndarray, float, float] | None:
    """Grid-search tilt and curl, then polish with Powell.

    The loss is flat at the identity because the corner homography absorbs a
    first-order pose, so a derivative step from zero curl never leaves the
    origin. The grid places a start inside the basin the true camera occupies.
    """

    def cost(vector: np.ndarray) -> float:
        return _curve_mse(
            np.asarray(vector, dtype=np.float64),
            obs,
            line_ids,
            n_lines,
            width,
            height,
        )

    best: np.ndarray = np.zeros(8, dtype=np.float64)
    best_cost = cost(best)
    before = best_cost
    for tilt_x in np.linspace(-0.9, 0.9, 7):
        for tilt_y in np.linspace(-0.45, 0.45, 5):
            for alpha in np.linspace(-0.24, 0.24, 5):
                for beta in (-0.10, 0.0, 0.10):
                    cam = np.array(
                        [tilt_x, tilt_y, 0.0, 0.0, 0.0, 0.0, alpha, beta],
                        dtype=np.float64,
                    )
                    score = cost(cam)
                    if score < best_cost:
                        best_cost = score
                        best = np.asarray(cam, dtype=np.float64)
    spans = (0.22, 0.16, 0.06, 0.08, 0.08, 0.06, 0.08, 0.06)
    steps = (0.08, 0.06, 0.03, 0.04, 0.04, 0.03, 0.03, 0.025)
    for scale in (1.0, 0.4):
        for index, (span, step) in enumerate(zip(spans, steps, strict=True)):
            best_cost = _refine_axis(
                best,
                index,
                span * scale,
                max(step * scale, 1e-3),
                obs,
                line_ids,
                n_lines,
                width,
                height,
                best_cost,
            )
    bounds = [
        (-0.95, 0.95),
        (-0.95, 0.95),
        (-0.35, 0.35),
        (-0.45, 0.45),
        (-0.45, 0.45),
        (-0.35, 0.35),
        (-0.40, 0.40),
        (-0.40, 0.40),
    ]
    polished = minimize(
        cost,
        best,
        method="Powell",
        bounds=bounds,
        options={"maxfev": 36, "xtol": 1e-3, "ftol": 1e-3},
    )
    polished_cam = np.asarray(polished.x, dtype=np.float64)
    polished_cost = float(polished.fun)
    if np.isfinite(polished_cost) and polished_cost < best_cost:
        best = np.asarray(polished_cam, dtype=np.float64).reshape(8)
        best_cost = polished_cost
    if not np.isfinite(best_cost):
        return None
    return best, before, best_cost


def fit_sheet_model(image: np.ndarray) -> SheetFit | None:
    """
    Fit the cubic sheet to text lines on a rectified page.

    Returns ``None`` when fewer than ``MIN_LINES`` lines are found. The search
    starts from a grid around zero curl, because the corner homography makes
    the identity a flat point of the reprojection loss.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    height, width = gray.shape[:2]
    lines = _select_lines(extract_text_lines(gray))
    if len(lines) < MIN_LINES:
        return None
    obs, line_ids = _observations(lines)
    if len(obs) < MIN_LINES * 3:
        return None
    try:
        fitted = _fit_parameters(obs, line_ids, len(lines), width, height)
    except (cv2.error, ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None
    if fitted is None:
        return None
    cam, before, after = fitted
    return SheetFit(
        rvec=np.asarray(cam[0:3], dtype=np.float64).copy(),
        tvec=np.asarray(cam[3:6], dtype=np.float64).copy(),
        alpha=float(cam[6]),
        beta=float(cam[7]),
        rmse_before=float(np.sqrt(before)),
        rmse_after=float(np.sqrt(after)),
        lines=lines,
    )


def remap_sheet(
    image: np.ndarray,
    alpha: float,
    beta: float,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> np.ndarray:
    """Resample ``image`` onto the flat sheet for an explicit parameter set."""
    height, width = image.shape[:2]
    if (
        abs(alpha) < 5e-4
        and abs(beta) < 5e-4
        and float(np.linalg.norm(rvec)) < 1e-3
        and float(np.linalg.norm(tvec)) < 1e-3
    ):
        return image
    ys, xs = np.mgrid[0:height, 0:width]
    projected = project_to_rectified(
        xs.astype(np.float64),
        ys.astype(np.float64),
        alpha,
        beta,
        rvec,
        tvec,
        float(width),
        float(height),
    )
    if projected is None:
        return image
    map_x, map_y = projected
    if not np.isfinite(map_x).all() or not np.isfinite(map_y).all():
        return image
    shift = np.median(np.hypot(map_x - xs, map_y - ys))
    if not np.isfinite(shift) or float(shift) > 0.22 * max(width, height):
        return image
    return cv2.remap(
        image,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _baseline_wiggle(gray: np.ndarray) -> float:
    """Median residual, in pixels, of text lines about a straight baseline."""
    lines = extract_text_lines(gray)
    if len(lines) < MIN_LINES:
        return 1e3
    residuals: list[float] = []
    for line in lines:
        if line.xs.size < 3:
            continue
        design = np.column_stack([line.xs, np.ones(line.xs.shape, dtype=np.float64)])
        coef, _, _, _ = np.linalg.lstsq(design, line.ys, rcond=None)
        residuals.append(float(np.std(line.ys - design @ np.asarray(coef, dtype=np.float64))))
    if not residuals:
        return 1e3
    return float(np.median(np.asarray(residuals, dtype=np.float64)))


def dewarp_page(image: np.ndarray, *, debug_path: str | None = None) -> np.ndarray:
    """
    Flatten page curl. The input is returned unchanged when text is too sparse,
    the sheet fit does not reduce reprojection error, or the remap does not
    straighten the detected baselines.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    lines = extract_text_lines(gray)
    if debug_path:
        parent = os.path.dirname(debug_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        cv2.imwrite(debug_path, draw_text_spans(image, lines))
    fit = fit_sheet_model(image)
    if fit is None:
        return image
    # A page that is already straight, or a fit that does not pull samples
    # onto the sheet, is left untouched so a blank scan stays identical.
    if fit.rmse_before < 1.15 or fit.rmse_after > 0.90 * fit.rmse_before:
        return image
    try:
        warped = remap_sheet(image, fit.alpha, fit.beta, fit.rvec, fit.tvec)
    except cv2.error:
        return image
    if warped is image:
        return image
    if warped.ndim == 3:
        after = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    else:
        after = warped
    # Keep the remap only when detected baselines actually get straighter.
    # A sheet that merely threads the samples can still bend a flat page.
    if _baseline_wiggle(after) > 0.85 * _baseline_wiggle(gray):
        return image
    return warped
