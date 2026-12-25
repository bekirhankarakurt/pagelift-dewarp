"""Command-line interface for pagelift scan, synth, bench, and demo."""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import imageio.v2 as imageio
import numpy as np

from pagelift.binarize import binarize
from pagelift.detect import detect_page_corners
from pagelift.dewarp import dewarp_page, draw_text_spans
from pagelift.illumination import remove_shadows
from pagelift.pipeline import draw_corners, scan_image
from pagelift.quality import (
    binary_pixel_error,
    compare_ssim,
    corner_error,
    local_distortion_px,
    readability_score,
)
from pagelift.rectify import rectify_perspective
from pagelift.synth import generate_synthetic, save_synth_batch


def _load_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {path}")
    return img


def cmd_scan(args: argparse.Namespace) -> None:
    img = _load_image(args.photo)
    result = scan_image(
        img,
        low_vision=args.low_vision,
        invert=args.invert,
        scale=args.scale,
    )
    out = result.output
    cv2.imwrite(args.output, out)
    score = readability_score(out if out.ndim == 3 else cv2.cvtColor(out, cv2.COLOR_GRAY2BGR))
    print(f"Wrote {args.output} (readability {score:.1f})")


def cmd_synth(args: argparse.Namespace) -> None:
    save_synth_batch(args.out, args.n, seed=args.seed, small=args.small)
    print(f"Wrote {args.n} synthetic pairs under {args.out}")


_STAGES = ("raw photo", "perspective", "perspective+dewarp", "full pipeline")


def _as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def _readability(image: np.ndarray) -> float:
    return readability_score(_as_bgr(image))


def _eval_image(
    warped: np.ndarray,
    flat: np.ndarray,
    gt_corners: np.ndarray,
) -> tuple[dict[str, dict[str, float]], dict[str, float], float]:
    """Metrics for one photo, plus per-stage milliseconds and corner error."""
    t0 = time.perf_counter()
    corners = detect_page_corners(warped)
    detect_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    rectified = rectify_perspective(warped, corners)
    rectify_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    dewarped = dewarp_page(rectified)
    dewarp_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    illuminated = remove_shadows(dewarped)
    illum_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    _ = binarize(illuminated)
    bin_ms = (time.perf_counter() - t0) * 1000.0
    images = {
        "raw photo": warped,
        "perspective": rectified,
        "perspective+dewarp": dewarped,
        "full pipeline": illuminated,
    }
    metrics: dict[str, dict[str, float]] = {}
    for name, image in images.items():
        metrics[name] = {
            "ssim": compare_ssim(image, flat),
            "bin": binary_pixel_error(image, flat),
            "dist": local_distortion_px(image, flat),
            "read": _readability(image),
        }
    times = {
        "detect": detect_ms,
        "rectify": rectify_ms,
        "dewarp": dewarp_ms,
        "illum": illum_ms,
        "binarize": bin_ms,
    }
    return metrics, times, corner_error(corners, gt_corners)


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _format_set(
    title: str,
    rows: list[dict[str, dict[str, float]]],
    times: list[dict[str, float]],
    corners: list[float],
) -> str:
    keys = ("ssim", "bin", "dist", "read")
    averaged = {
        stage: {key: _mean([row[stage][key] for row in rows]) for key in keys} for stage in _STAGES
    }
    detect_ms = _mean([item["detect"] for item in times])
    rectify_ms = _mean([item["rectify"] for item in times])
    dewarp_ms = _mean([item["dewarp"] for item in times])
    illum_ms = _mean([item["illum"] for item in times])
    bin_ms = _mean([item["binarize"] for item in times])
    cumulative = {
        "raw photo": 0.0,
        "perspective": detect_ms + rectify_ms,
        "perspective+dewarp": detect_ms + rectify_ms + dewarp_ms,
        "full pipeline": detect_ms + rectify_ms + dewarp_ms + illum_ms + bin_ms,
    }
    corner_med = float(np.median(corners)) if corners else 0.0
    lines = [
        f"## {title}",
        "",
        f"Median corner error: {corner_med:.2f} px.",
        "",
        "| Stage | SSIM | binary err | local dist px | readability | corner err px | ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stage in _STAGES:
        item = averaged[stage]
        lines.append(
            f"| {stage} | {item['ssim']:.4f} | {item['bin']:.4f} | {item['dist']:.2f} | "
            f"{item['read']:.1f} | {corner_med:.2f} | {cumulative[stage]:.0f} |"
        )
    return "\n".join(lines)


def cmd_bench(args: argparse.Namespace) -> None:
    sections: list[str] = []
    note = (
        f"Generated with `pagelift bench --n {args.n} --seed {args.seed}`"
        f"{' --small' if args.small else ''}.\n\n"
        "Each table averages that many seeds. SSIM, binary error and local distortion "
        "compare the stage image after a plain resize to the ground-truth flat page. "
        "Binary error is the fraction of pixels that disagree with the Sauvola "
        "binarisation of that flat page. Local distortion is the median tile "
        "phase-correlation shift in pixels at the ground-truth resolution. "
        "Corner error is the median detection error for the set and is shared by "
        "every stage. Milliseconds are the mean cumulative time: perspective is "
        "detect plus rectify, perspective+dewarp adds dewarp, and the full pipeline "
        "adds illumination and binarise.\n"
    )
    for title, perspective_only in (("Perspective-only", True), ("Curled", False)):
        rows: list[dict[str, dict[str, float]]] = []
        times: list[dict[str, float]] = []
        corners: list[float] = []
        for i in range(args.n):
            synth = generate_synthetic(
                args.seed + i,
                small=args.small,
                perspective_only=perspective_only,
                curl=not perspective_only,
            )
            metrics, stage_times, err = _eval_image(synth.warped, synth.flat, synth.corners)
            rows.append(metrics)
            times.append(stage_times)
            corners.append(err)
        sections.append(_format_set(title, rows, times, corners))
    body = "\n\n".join(sections)
    print(body)
    if args.out:
        parent = os.path.dirname(args.out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write("# Pagelift benchmark\n\n" + note + "\n" + body + "\n")


def _panel(image: np.ndarray, label: str, height: int) -> np.ndarray:
    bgr = _as_bgr(image)
    scale = height / bgr.shape[0]
    resized = cv2.resize(
        bgr, (max(int(bgr.shape[1] * scale), 1), height), interpolation=cv2.INTER_AREA
    )
    bar_h = 26
    bar = np.full((bar_h, resized.shape[1], 3), 28, dtype=np.uint8)
    cv2.putText(
        bar,
        label,
        (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([bar, resized])


def cmd_demo(args: argparse.Namespace) -> None:
    os.makedirs(args.out, exist_ok=True)
    synth = generate_synthetic(args.seed, small=args.small, perspective_only=False, curl=True)
    warped = synth.warped
    corners = detect_page_corners(warped)
    rectified = rectify_perspective(warped, corners)
    dewarped = dewarp_page(rectified)
    spans = draw_text_spans(rectified)
    low_vision = scan_image(warped, low_vision=True, invert=False, scale=1.0).output
    panels = [
        _panel(draw_corners(warped, corners), "photo + quad", 280),
        _panel(rectified, "rectified", 280),
        _panel(dewarped, "dewarped", 280),
        _panel(spans, "text spans", 280),
        _panel(low_vision, "low vision", 280),
    ]
    row = np.hstack(panels)
    max_w = 2000
    if row.shape[1] > max_w:
        scale = max_w / row.shape[1]
        row = cv2.resize(
            row, (max_w, max(int(row.shape[0] * scale), 1)), interpolation=cv2.INTER_AREA
        )
    demo_png = os.path.join(args.out, "demo.png")
    cv2.imwrite(demo_png, row)

    frames: list[np.ndarray] = []
    frame_h = 320
    for image, label in (
        (draw_corners(warped, corners), "photo + quad"),
        (rectified, "rectified"),
        (spans, "text spans"),
        (dewarped, "dewarped"),
        (low_vision, "low vision"),
    ):
        frame = _panel(image, label, frame_h)
        if frame.shape[1] > 480:
            scale = 480 / frame.shape[1]
            frame = cv2.resize(
                frame,
                (480, max(int(frame.shape[0] * scale), 1)),
                interpolation=cv2.INTER_AREA,
            )
        canvas = np.zeros((frame.shape[0], 480, 3), dtype=np.uint8)
        x0 = max((480 - frame.shape[1]) // 2, 0)
        canvas[:, x0 : x0 + frame.shape[1]] = frame[:, : 480 - x0]
        frames.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    gif_path = os.path.join(args.out, "demo.gif")
    imageio.mimsave(gif_path, frames, duration=0.7, loop=0)  # type: ignore[arg-type]
    print(f"Wrote {demo_png} and {gif_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pagelift", description="Document scan and page dewarp")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan a document photo")
    p_scan.add_argument("photo", help="Input image path")
    p_scan.add_argument("-o", "--output", required=True, help="Output image path")
    p_scan.add_argument("--low-vision", action="store_true", help="High-contrast binarised output")
    p_scan.add_argument("--invert", action="store_true", help="White text on black")
    p_scan.add_argument("--scale", type=float, default=1.0, help="Upscale factor for low-vision")
    p_scan.set_defaults(func=cmd_scan)

    p_synth = sub.add_parser("synth", help="Generate synthetic benchmark images")
    p_synth.add_argument("--n", type=int, default=20, help="Number of images")
    p_synth.add_argument("--seed", type=int, default=0)
    p_synth.add_argument("--out", default="data/", help="Output directory")
    p_synth.add_argument("--small", action="store_true")
    p_synth.set_defaults(func=cmd_synth)

    p_bench = sub.add_parser("bench", help="Benchmark pipeline on synthetic pages")
    p_bench.add_argument("--n", type=int, default=30, help="Number of synthetic pages")
    p_bench.add_argument("--seed", type=int, default=0)
    p_bench.add_argument("--out", default="", help="Optional markdown output path")
    p_bench.add_argument("--small", action="store_true")
    p_bench.set_defaults(func=cmd_bench)

    p_demo = sub.add_parser("demo", help="Write docs/demo.png and docs/demo.gif")
    p_demo.add_argument("--out", default="docs/", help="Output directory")
    p_demo.add_argument("--seed", type=int, default=0)
    p_demo.add_argument("--small", action="store_true")
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
