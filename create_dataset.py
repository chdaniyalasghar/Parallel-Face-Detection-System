
import os
import shutil

source_folder = "input_images"
target_folder = "input_large"

os.makedirs(target_folder, exist_ok=True)

images = [
    f for f in os.listdir(source_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

count = 0

for i in range(10):

    for image in images:

        source = os.path.join(source_folder, image)

        new_name = f"image_{count}.jpg"

        destination = os.path.join(
            target_folder, new_name
        )

        shutil.copy(source, destination)

        count += 1

print("Dataset created successfully!")
print("Total images:", count)
