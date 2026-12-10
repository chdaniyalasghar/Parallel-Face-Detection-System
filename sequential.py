
import cv2
import os
import time

input_folder = "input_images"
output_folder = "output_images"

os.makedirs(output_folder, exist_ok=True)

# Use only 1 OpenCV thread here: OpenCV detects faces with all CPU
# cores by default, so without this line the 'sequential' version would
# secretly already be parallel, and the parallel version would show
# no speedup. (Same fix is in parallel.py / processing.py.)
cv2.setNumThreads(1)

# Load face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Start timer
start_time = time.perf_counter()

total_faces = 0
total_images = 0

# Process images one by one
for filename in os.listdir(input_folder):

    image_path = os.path.join(input_folder, filename)
    image = cv2.imread(image_path)

    if image is None:
        continue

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

    cv2.imwrite(
        os.path.join(output_folder, filename),
        image
    )

    total_faces += len(faces)
    total_images += 1

    print(filename, "Faces:", len(faces))

# End timer
end_time = time.perf_counter()

execution_time = end_time - start_time

print("\n===== SEQUENTIAL RESULTS =====")
print("Total Images:", total_images)
print("Total Faces:", total_faces)
print("Execution Time:", round(execution_time, 4), "seconds")

