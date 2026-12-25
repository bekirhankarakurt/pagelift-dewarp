# Pagelift

[![CI](https://github.com/bekirhankarakurt/pagelift-dewarp/actions/workflows/ci.yml/badge.svg)](https://github.com/bekirhankarakurt/pagelift-dewarp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pagelift is a phone-photo document scanner and page dewarper for **low-vision readers** and **text-to-speech** pipelines. It finds the page, corrects perspective, flattens curl, removes shadows, adaptively binarises, and reports a readability score—using classical OpenCV/NumPy/SciPy on CPU (Raspberry Pi friendly).

## Results

Benchmark on synthetic pages (SSIM, binary error and local distortion vs. the flat ground truth). Reproduce with:

```bash
pagelift bench --n 10 --seed 0 --out docs/results.md
```

Perspective-only (median corner error 1.60 px):

| Stage | SSIM | binary err | local dist px | readability | corner err px | ms |
|---|---:|---:|---:|---:|---:|---:|
| raw photo | 0.4333 | 0.1240 | 32.38 | 71.0 | 1.60 | 0 |
| perspective | 0.8784 | 0.0372 | 1.03 | 65.6 | 1.60 | 1049 |
| perspective+dewarp | 0.8784 | 0.0372 | 1.03 | 65.6 | 1.60 | 2104 |
| full pipeline | 0.8538 | 0.0371 | 1.02 | 57.7 | 1.60 | 2289 |

Curled (median corner error 2.19 px):

| Stage | SSIM | binary err | local dist px | readability | corner err px | ms |
|---|---:|---:|---:|---:|---:|---:|
| raw photo | 0.4447 | 0.1265 | 30.28 | 70.2 | 2.19 | 0 |
| perspective | 0.6899 | 0.1043 | 11.87 | 60.8 | 2.19 | 789 |
| perspective+dewarp | 0.7429 | 0.0852 | 10.68 | 52.7 | 2.19 | 1642 |
| full pipeline | 0.7284 | 0.0844 | 10.66 | 47.2 | 2.19 | 1811 |

Demo panel and animation (created with `pagelift demo --out docs/`):

![Pipeline demo](docs/demo.png)

## Usage

```bash
pip install -e ".[dev]"
pagelift scan photo.jpg -o out.png --low-vision --invert --scale 2
pagelift synth --n 2 --small --out data/
pagelift bench --n 10 --seed 0 --out docs/results.md
pagelift demo --out docs/
```

## How it works

1. **Detection** — Canny edges on illumination-normalised grayscale, morphological closing, best convex quadrilateral by area/contrast score; fallbacks: min-area rectangle and Hough lines.
2. **Rectification** — Homography to a rectangle sized from corner edge lengths.
3. **Dewarp** — Text lines from adaptive thresholding; cubic sheet \(z(x)=\alpha x^3+\beta x^2\) with a pinhole camera. A grid over tilt and curl (the corner homography flattens the loss at the identity) is polished with `scipy.optimize.minimize`. `cv2.remap` flattens the page only when the detected baselines get straighter (see [Matt Zucker, 2016](https://www.ccoderun.ca/programming/dewarp_page/)).
4. **Illumination** — Per-channel morphological closing estimates background; divide to whiten paper.
5. **Binarise** — Sauvola and Wolf–Jolion thresholds via integral-image local mean/variance; optional upscale and invert for low vision.
6. **Quality** — Readability blends Laplacian variance, Otsu contrast, baseline straightness, and skew; benchmarks add SSIM, binary pixel error, and tile phase-correlation distortion.

## Project tree

```
pagelift-dewarp/
  src/pagelift/   core modules + CLI
  tests/          unit and integration tests
  docs/           demo.png, demo.gif, results.md
```

## Testing

```bash
docker run --rm -v "$(pwd -W 2>/dev/null || pwd):/w" -v pipcache:/root/.cache/pip -w /w python:3.12-slim sh -c "apt-get update -qq >/dev/null && apt-get install -y -qq libgl1 libglib2.0-0 >/dev/null 2>&1; pip install -q -e '.[dev]' && ruff check . && ruff format --check . && mypy src && pytest -q"
```

## Roadmap

- Optional ONNX text-line detector for sparse pages.
- Batch folder scan and PDF export.
- Tesseract-based OCR accuracy in bench when installed.

## References

- M. Sarfraz, S. Kamran, "Shadow and shading detection and removal from grayscale images" (background division family).
- J. Sauvola, M. Pietikäinen, "Adaptive document image binarization".
- J. Wolf, C. Jolion, "Extraction de texte sur documents vieillis".
- M. Zucker, "Page dewarping using a cubic sheet model" (2016 blog).

## License

MIT © 2026 Bekirhan Karakurt