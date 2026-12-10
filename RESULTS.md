# Verified Results — Parallel Face Detection System

## Correctness (checked first)

| Test | Images | Faces found |
|------|-------:|------------:|
| `sequential.py` (original, minNeighbors=5) | 9 | 11 (2 false positives — shirt patterns) |
| `parallel.py` (original, 4 workers) | 9 | 11 (same) |
| `processing.py` `run_detection` (workers=1 and 4) | 9 | 11 (same) |
| After fix, minNeighbors=8 | 9 | **9 — exactly 1 per image, no false positives** |

Serial and parallel always find the **same** faces — the parallel
version only changes *how fast*, never *what* is found.

## Timing on 9 images (fixed version, this machine)

| Mode | Time | Faces |
|------|-----:|------:|
| `sequential.py` (fixed) | 3.90 s | 9 |
| `parallel.py` (fixed, 4 workers) | 2.94 s | 9 |

Speedup on 9 images: **1.33x**. 9 small images are too little work for
the pool start-up to pay off — that is why the benchmark uses 90 images.

## Benchmark: 90 images, median of 3 runs (`performance.py`, fixed version)

| Workers | Median time (s) | Speedup | Efficiency | Faces found |
|--------:|----------------:|--------:|-----------:|------------:|
| 1 (serial) | 39.66 | 1.00x | 100.0% | 90 |
| 2 | 28.10 | 1.41x | 70.6% | 90 |
| 4 | 29.46 | 1.35x | 33.7% | 90 |
| 8 | 29.43 | 1.35x | 16.8% | 90 |

Saved as `benchmark.csv`, `time_vs_workers.png`,
`speedup_vs_workers.png` — these are the table and graphs for the report.
Every run found all 90 faces (1 per image), so the parallel version is
exactly as correct as the serial one, just faster.

## Live Camera (tested headless on a 90-frame test video)

No webcam is available on this machine, so `live_camera.py` was tested
with `test_video.mp4` (90 frames made from the 9 sample images):

| Workers | Frames | Faces | Time | Avg FPS |
|--------:|-------:|------:|-----:|--------:|
| 1 (serial) | 32 | 32 | 10.48 s | 3.05 |
| 4 | 32 | 32 | 8.15 s | 3.93 |

Speedup: **1.29x** — same faces, faster. (32 frames, not 30, because
frames are processed in batches of 8.) FPS is low here because the
frames are 640x960 and this machine is CPU-limited; on the presentation
laptop it will be higher, and `--width 480` makes it faster still.

## Why the speedup is never exactly Nx (for the viva)

1. Process start-up + loading the cascade in every worker (overhead).
2. Image loading and collecting results are serial work (Amdahl's Law).
3. This build machine is CPU-limited, so the absolute speedup here is
   smaller than on a laptop with 4–8 real cores. **Re-run
   `performance.py` on the presentation laptop and use those numbers
   in the final report** — the script prints the table and saves the
   graphs automatically.
