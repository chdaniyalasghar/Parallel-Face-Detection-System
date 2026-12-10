
import cv2
import os
import time
from concurrent.futures import ProcessPoolExecutor

input_folder = "input_images"
output_folder = "output_parallel"

os.makedirs(output_folder, exist_ok=True)

# Global face detector
face_cascade = None


# Load model once in each worker
def initialize_worker():
    global face_cascade

    # 1 OpenCV thread per worker (see sequential.py comment):
    # otherwise each of the 4 workers would itself use all cores.
    cv2.setNumThreads(1)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )


# Process one image
def process_image(filename):

    global face_cascade

    image_path = os.path.join(input_folder, filename)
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

    output_path = os.path.join(output_folder, filename)
    cv2.imwrite(output_path, image)

    return 1, len(faces)


if __name__ == "__main__":

    images = [
        f for f in os.listdir(input_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    workers = 4

    print("Starting Optimized Parallel Processing...")
    print("Workers:", workers)

    start_time = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize_worker
    ) as executor:

        results = list(executor.map(process_image, images))

    end_time = time.perf_counter()

    total_images = sum(r[0] for r in results)
    total_faces = sum(r[1] for r in results)

    print("\n===== OPTIMIZED PARALLEL RESULTS =====")
    print("Total Images:", total_images)
    print("Total Faces:", total_faces)
    print("Workers:", workers)
    print("Execution Time:", round(end_time - start_time, 4), "seconds")
