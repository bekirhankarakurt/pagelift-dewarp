"""CLI integration tests."""

import subprocess
import sys
from pathlib import Path


def test_cli_scan_small(tmp_path: Path) -> None:
    import cv2

    from pagelift.synth import generate_synthetic

    synth = generate_synthetic(0, small=True, perspective_only=True)
    inp = tmp_path / "in.png"
    out = tmp_path / "out.png"
    cv2.imwrite(str(inp), synth.warped)
    subprocess.run(
        [sys.executable, "-m", "pagelift", "scan", str(inp), "-o", str(out), "--low-vision"],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert out.is_file()


def test_cli_bench_small() -> None:
    subprocess.run(
        [sys.executable, "-m", "pagelift", "bench", "--n", "1", "--seed", "0", "--small"],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
