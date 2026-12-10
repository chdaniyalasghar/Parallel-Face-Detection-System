# Parallel Face Detection System

**Parallel and Distributed Computing (PDC) — Semester Project**

A face detection system that shows, with real measurements, why parallel
computing matters: the same OpenCV Haar Cascade detector runs **sequentially**
(one process) and **in parallel** (a Master-Worker pool over all CPU cores),
and the project reports the **speedup and efficiency** for 1, 2, 4 and
8 workers.

## Files (this is the project structure — 7 Python files)

| File | What it does |
|---|---|
| `app.py` | Streamlit dashboard — Upload Images **or Live Camera**, choose Sequential/Parallel, see time + faces + annotated images. **Main demo.** |
| `processing.py` | Shared engine used by the dashboard: `run_detection(tasks, workers)` — workers=1 runs serially, workers>1 uses a `ProcessPoolExecutor`. Also has `process_frame()` / `draw_faces()` for the live camera. |
| `live_camera.py` | Live camera: webcam (or video file) with frames processed in parallel. Shows FPS + face count live. Press Q to quit. |
| `sequential.py` | Serial baseline: images one by one, prints total time. |
| `parallel.py` | Parallel version: 4 workers, prints total time. |
| `face_detect.py` | Simplest single script: detect faces in `input_images/`, save to `output_images/`. |
| `performance.py` | Benchmark: median of 3 runs each for 1, 2, 4, 8 workers on `input_large/` (90 images). Prints the table and saves `benchmark.csv` + 2 graphs. |
| `create_dataset.py` | Builds `input_large/` by copying `input_images/` 10x (9 → 90 images) for the benchmark. |

## Quick start (Windows)

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

REM 1. Simple test — one script, faces in output_images/
python face_detect.py

REM 2. Serial vs Parallel (9 images)
python sequential.py
python parallel.py

REM 3. Benchmark — build the 90-image set, then measure (takes a few minutes)
python create_dataset.py
python performance.py

REM 4. Live camera (webcam) — press Q to quit
python live_camera.py --workers 4

REM 5. Dashboard demo
streamlit run app.py
```

Or double-click `run_windows.bat` — it does steps 2–4 for you.

## Quick start (Linux / macOS)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 sequential.py
python3 parallel.py
python3 create_dataset.py
python3 performance.py
streamlit run app.py
```

## Live Camera — two ways

**1. In the Streamlit dashboard (`app.py`)** — select input source
"Live Camera", allow camera access in the browser, take a photo, and
run detection on it (Sequential or Parallel, your choice). This works
on the laptop and on the phone, and also on Streamlit Cloud.

**2. Standalone webcam script (`live_camera.py`)** — the real live demo
for the presentation: the webcam runs continuously, frames are sent
to the workers in batches of 8, and the video shows green boxes with
live FPS and face count.

```bash
python live_camera.py --workers 4          # webcam, 4 workers
python live_camera.py --workers 1          # webcam, serial (for comparison)
python live_camera.py --source my_video.mp4 --workers 4   # a video file
python live_camera.py --width 480 --workers 4             # smaller frames = faster
```

Press **Q** in the video window to quit. If the webcam does not open,
close other apps using it (Zoom/Meet/browser) and try again.

## How the speedup is measured

```
Speedup(p)    = T_serial / T_parallel(p)
Efficiency(p) = Speedup(p) / p
```

`performance.py` runs every configuration 3 times and takes the **median**,
which removes most of the noise from a cold start. See `RESULTS.md` for the
verified numbers from this machine.

## Two fixes that make the comparison fair

1. **One OpenCV thread per process** (`cv2.setNumThreads(1)` in
   `sequential.py`, `parallel.py`, `processing.py`, `performance.py`).
   OpenCV's detector is multithreaded internally — without this, the
   "serial" version secretly uses all cores, and the parallel version
   shows almost no speedup. Now the measured speedup is the speedup of
   *our* Master-Worker design, which is exactly what a PDC project
   must measure.
2. **`minNeighbors=8`** (was 5). With 5, the detector found 11 "faces"
   in the 9 sample images — 2 of them were shirt patterns. With 8 it
   finds exactly 9, one per image, with no false positives.

## Notes

- OpenCV is pinned to `4.10.0.84` in `requirements.txt` on purpose:
  OpenCV 5 removed the Haar `CascadeClassifier` used by this project.
- The Streamlit dashboard (`app.py`) is the demo to show the teacher:
  upload images, run Sequential, then run Parallel with 4 workers,
  and the time difference is visible on the screen.
