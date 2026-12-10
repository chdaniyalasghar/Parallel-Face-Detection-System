
import cv2
import os
import time
import statistics
from concurrent.futures import ProcessPoolExecutor

INPUT_FOLDER = "input_large"
OUTPUT_FOLDER = "benchmark_output"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

face_cascade = None


def initialize_worker():
    global face_cascade

    # Avoid unnecessary internal threading
    cv2.setNumThreads(1)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )


def process_image(filename):

    image_path = os.path.join(INPUT_FOLDER, filename)
    image = cv2.imread(image_path)

    if image is None:
        return 0, 0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=8
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    output_path = os.path.join(OUTPUT_FOLDER, filename)
    cv2.imwrite(output_path, image)

    return 1, len(faces)


def run_sequential(images):

    initialize_worker()

    start = time.perf_counter()

    results = [process_image(img) for img in images]

    return time.perf_counter() - start, results


def run_parallel(images, workers):

    start = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize_worker
    ) as executor:

        results = list(
            executor.map(
                process_image,
                images,
                chunksize=5
            )
        )

    return time.perf_counter() - start, results


if __name__ == "__main__":

    images = [
        f for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print("Total Images:", len(images))

    # Repeat each experiment three times
    sequential_times = []

    for i in range(3):
        t, results = run_sequential(images)
        sequential_times.append(t)

    baseline = statistics.median(sequential_times)

    print("\nSequential Median:", round(baseline, 4))

    print("\nWorkers | Median Time | Speedup | Efficiency")
    results_rows = []

    for workers in [2, 4, 8]:

        times = []
        final_results = []

        for i in range(3):
            t, final_results = run_parallel(images, workers)
            times.append(t)

        median_time = statistics.median(times)

        speedup = baseline / median_time
        efficiency = speedup / workers * 100

        print(
            workers, "|",
            round(median_time, 4), "|",
            round(speedup, 2), "|",
            round(efficiency, 2), "%"
        )

        print(
            "Faces detected:",
            sum(r[1] for r in final_results)
        )

        results_rows.append((workers, median_time, speedup, efficiency))

    print("\nOptimized benchmark completed!")

    # Save the table + graphs for the report (same numbers as printed).
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open("benchmark.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workers", "median_time_s", "speedup", "efficiency_pct"])
        w.writerow([1, round(baseline, 4), 1.0, 100.0])
        for row in results_rows:
            w.writerow([row[0], round(row[1], 4), round(row[2], 2), round(row[3], 2)])
    print("Saved: benchmark.csv")
    ws = [1] + [r[0] for r in results_rows]
    ts = [baseline] + [r[1] for r in results_rows]
    sp = [1.0] + [r[2] for r in results_rows]
    plt.figure(figsize=(7, 4.5))
    plt.plot(ws, ts, marker="o", linewidth=2)
    plt.xlabel("Number of workers")
    plt.ylabel("Median time (seconds)")
    plt.title("Execution Time vs Number of Workers")
    plt.grid(True, alpha=0.3)
    plt.savefig("time_vs_workers.png", dpi=150)
    plt.close()
    plt.figure(figsize=(7, 4.5))
    plt.plot(ws, sp, marker="o", linewidth=2, label="Measured speedup")
    plt.plot(ws, ws, linestyle="--", label="Ideal (linear) speedup")
    plt.xlabel("Number of workers")
    plt.ylabel("Speedup (x)")
    plt.title("Speedup vs Number of Workers")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("speedup_vs_workers.png", dpi=150)
    plt.close()
    print("Saved: time_vs_workers.png, speedup_vs_workers.png")
