
import cv2
import os
import time
from concurrent.futures import ProcessPoolExecutor

face_cascade = None


def initialize_worker():
    global face_cascade

    cv2.setNumThreads(1)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )


def process_image(task):

    input_path, output_path = task

    image = cv2.imread(input_path)

    if image is None:
        return 0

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

    cv2.imwrite(output_path, image)

    return len(faces)


def process_frame(frame):
    """Worker task for live camera / video: detect faces in one frame.

    Takes a BGR frame (numpy array) and returns a list of face boxes
    [(x, y, w, h), ...]. Used by live_camera.py — frames are sent to
    the workers instead of image files, so the camera never waits
    for the disk.
    """
    if frame is None:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=8
    )

    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def draw_faces(frame, faces):
    """Draw green boxes on a frame and return it."""
    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )
    return frame


def run_detection(tasks, workers):

    start = time.perf_counter()

    if workers == 1:

        initialize_worker()
        results = [process_image(task) for task in tasks]

    else:

        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=initialize_worker
        ) as executor:

            results = list(executor.map(
                process_image, tasks, chunksize=5
            ))

    execution_time = time.perf_counter() - start

    return {
        "total_images": len(tasks),
        "total_faces": sum(results),
        "execution_time": execution_time,
        "workers": workers
    }
