# Pagelift benchmark

Generated with `pagelift bench --n 10 --seed 0`.

Each table averages that many seeds. SSIM, binary error and local distortion compare the stage image after a plain resize to the ground-truth flat page. Binary error is the fraction of pixels that disagree with the Sauvola binarisation of that flat page. Local distortion is the median tile phase-correlation shift in pixels at the ground-truth resolution. Corner error is the median detection error for the set and is shared by every stage. Milliseconds are the mean cumulative time: perspective is detect plus rectify, perspective+dewarp adds dewarp, and the full pipeline adds illumination and binarise.

## Perspective-only

Median corner error: 1.60 px.

| Stage | SSIM | binary err | local dist px | readability | corner err px | ms |
|---|---:|---:|---:|---:|---:|---:|
| raw photo | 0.4333 | 0.1240 | 32.38 | 71.0 | 1.60 | 0 |
| perspective | 0.8784 | 0.0372 | 1.03 | 65.6 | 1.60 | 1049 |
| perspective+dewarp | 0.8784 | 0.0372 | 1.03 | 65.6 | 1.60 | 2104 |
| full pipeline | 0.8538 | 0.0371 | 1.02 | 57.7 | 1.60 | 2289 |

## Curled

Median corner error: 2.19 px.

| Stage | SSIM | binary err | local dist px | readability | corner err px | ms |
|---|---:|---:|---:|---:|---:|---:|
| raw photo | 0.4447 | 0.1265 | 30.28 | 70.2 | 2.19 | 0 |
| perspective | 0.6899 | 0.1043 | 11.87 | 60.8 | 2.19 | 789 |
| perspective+dewarp | 0.7429 | 0.0852 | 10.68 | 52.7 | 2.19 | 1642 |
| full pipeline | 0.7284 | 0.0844 | 10.66 | 47.2 | 2.19 | 1811 |
