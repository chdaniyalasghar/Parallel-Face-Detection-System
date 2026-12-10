"""
Parallel Face Detection System — Live Camera
PDC Semester Project

Real-time face detection from a webcam (or a video file), with frames
processed in PARALLEL by a pool of worker processes.

How it works (Master-Worker, same as the rest of the project):
  * Master (this script) : reads frames from the camera, sends them to
                           the workers in small batches.
  * Workers              : each worker detects faces in its frames
                           (processing.process_frame) and sends the
                           face boxes back.
  * Master draws the green boxes and shows the live video with FPS.

Usage:
  # Webcam (default), 4 workers — press Q to quit
  python live_camera.py

  # Webcam, 2 workers
  python live_camera.py --workers 2

  # Serial (1 worker) — for comparison in the demo
  python live_camera.py --workers 1

  # A video file instead of the webcam (also how it is tested)
  python live_camera.py --source my_video.mp4 --workers 4

  # Headless test (no video window, prints FPS at the end)
  python live_camera.py --source my_video.mp4 --no-display --max-frames 30

NOTE (Windows): the work must start under `if __name__ == "__main__":`
or multiprocessing will re-import this file in every worker.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import cv2

from processing import draw_faces, initialize_worker, process_frame


def parse_args():
    p = argparse.ArgumentParser(
        description="Live Camera Face Detection (Parallel)")
    p.add_argument("--source", default="0",
                   help="Camera index (default: 0) or video file path")
    p.add_argument("--workers", type=int, default=4,
                   help="Number of worker processes (default: 4)")
    p.add_argument("--batch", type=int, default=8,
                   help="Frames sent to workers in one batch (default: 8)")
    p.add_argument("--width", type=int, default=640,
                   help="Resize frames to this width for speed (default: 640)")
    p.add_argument("--max-frames", type=int, default=0,
                   help="Stop after N frames (0 = run until Q / video ends)")
    p.add_argument("--no-display", action="store_true",
                   help="Do not open a video window (headless test)")
    return p.parse_args()


def resize_frame(frame, width):
    """Shrink a frame to the given width (keeps aspect ratio)."""
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    scale = width / w
    return cv2.resize(frame, (width, int(h * scale)))


def main():
    args = parse_args()

    # --source "0" means webcam 0; anything else is a video file.
    source = int(args.source) if args.source.isdigit() else args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Could not open camera / video: {args.source}")
        print("If you want the webcam, close other apps using it and try:")
        print("  python live_camera.py --workers 4")
        return

    print(f"Live camera started | source={args.source} "
          f"| workers={args.workers} | batch={args.batch}")
    print("Press Q in the video window to quit.")

    total_frames = 0
    total_faces = 0
    start_time = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize_worker
    ) as executor:

        batch = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = resize_frame(frame, args.width)
            batch.append(frame)

            # Process a full batch in parallel, then show it.
            if len(batch) < args.batch:
                continue

            results = list(executor.map(process_frame, batch))

            for frame_out, faces in zip(batch, results):
                total_frames += 1
                total_faces += len(faces)
                draw_faces(frame_out, faces)

                if not args.no_display:
                    fps = total_frames / (time.perf_counter() - start_time)
                    cv2.putText(
                        frame_out,
                        f"Workers: {args.workers}  FPS: {fps:.1f}  "
                        f"Faces: {len(faces)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2
                    )
                    cv2.imshow("Parallel Face Detection - Live Camera",
                               frame_out)

            batch = []

            if args.max_frames and total_frames >= args.max_frames:
                break

            if not args.no_display:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        # Process any leftover frames in the last partial batch.
        if batch:
            results = list(executor.map(process_frame, batch))
            for faces in results:
                total_frames += 1
                total_faces += len(faces)

    cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time
    print("\n===== LIVE CAMERA RESULTS =====")
    print("Total Frames:", total_frames)
    print("Total Faces:", total_faces)
    print("Workers:", args.workers)
    print("Total Time:", round(elapsed, 2), "seconds")
    if elapsed > 0:
        print("Average FPS:", round(total_frames / elapsed, 2))


if __name__ == "__main__":
    main()
