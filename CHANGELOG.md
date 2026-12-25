# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-12-10

### Added

- Synthetic document generator with page curl and perspective warping.
- Page detection, perspective rectification, and cubic-sheet dewarping.
- Shadow removal, Sauvola/Wolf-Jolion binarisation, and low-vision output mode.
- Readability and ground-truth quality metrics with `pagelift bench` and `pagelift demo` CLI commands.

### Fixed

- Synthetic pages now sit on a darker desk and fill about half to three quarters of the frame, with a stored flat-to-photo map.
- Page detection rejects the image border and scores paper-mask and illumination-normalised edge proposals.
- Cubic-sheet dewarping is fit from text lines and remapped, and the benchmark times each stage on both page sets.
- The sheet fit searches tilt and curl instead of starting at a flat identity, and a remap is kept only when text baselines get straighter.

[0.1.0]: https://github.com/bekirhankarakurt/pagelift-dewarp/releases/tag/v0.1.0