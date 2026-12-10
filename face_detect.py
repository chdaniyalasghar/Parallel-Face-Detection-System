
import cv2
import os

# Input and output folders
input_folder = "input_images"
output_folder = "output_images"

os.makedirs(output_folder, exist_ok=True)

# Load face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Process images
for filename in os.listdir(input_folder):

    image_path = os.path.join(input_folder, filename)

    image = cv2.imread(image_path)

    if image is None:
        continue

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=8
    )

    # Draw rectangles around faces
    for (x, y, w, h) in faces:
        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    # Save processed image
    output_path = os.path.join(
        output_folder, filename
    )

    cv2.imwrite(output_path, image)

    print(filename, "Faces detected:", len(faces))

print("Face detection completed!")
