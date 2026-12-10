import streamlit as st
import os
import shutil

from processing import run_detection

st.set_page_config(
    page_title="Parallel Face Detection",
    page_icon="📸",
    layout="wide"
)

st.title("📸 Parallel Face Detection System")

st.write(
    "A Parallel and Distributed Computing Semester Project"
)

input_folder = "dashboard_input"
output_folder = "dashboard_output"

os.makedirs(input_folder, exist_ok=True)
os.makedirs(output_folder, exist_ok=True)

st.subheader("1. Select Input Source")

input_source = st.selectbox(
    "Select Input Source",
    ["Upload Images", "Live Camera"]
)

uploaded_files = None
camera_photo = None

if input_source == "Upload Images":

    st.subheader("2. Upload Images")

    uploaded_files = st.file_uploader(
        "Select multiple images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

else:

    st.subheader("2. Live Camera")

    st.write(
        "Allow camera access in your browser, then take a photo. "
        "The photo is detected with the same parallel engine."
    )

    camera_photo = st.camera_input("Take a photo with your camera")

st.subheader("3. Processing Settings")

mode = st.selectbox(
    "Select Processing Mode",
    ["Sequential", "Parallel"]
)

workers = 1

if mode == "Parallel":
    workers = st.selectbox(
        "Select Number of Workers",
        [2, 4, 8]
    )

if st.button("Start Face Detection", type="primary"):

    # Build the task list from the selected input source.
    files_to_process = []

    if input_source == "Upload Images":
        if not uploaded_files:
            st.warning("Please upload images first.")
            files_to_process = None
        else:
            files_to_process = uploaded_files

    else:
        if camera_photo is None:
            st.warning("Please take a photo with your camera first.")
            files_to_process = None
        else:
            files_to_process = [camera_photo]

    if files_to_process is not None:

        # Clear old files
        for folder in [input_folder, output_folder]:
            shutil.rmtree(folder, ignore_errors=True)
            os.makedirs(folder)

        tasks = []

        for i, file in enumerate(files_to_process):

            if input_source == "Live Camera":
                filename = "camera_photo.jpg"
            else:
                filename = f"{i}_{file.name}"

            input_path = os.path.join(
                input_folder, filename
            )

            output_path = os.path.join(
                output_folder, filename
            )

            with open(input_path, "wb") as f:
                f.write(file.getbuffer())

            tasks.append((input_path, output_path))

        with st.spinner("Processing images..."):

            results = run_detection(tasks, workers)

        st.success("Face Detection Completed!")

        st.subheader("4. Performance Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Images",
            results["total_images"]
        )

        col2.metric(
            "Total Faces",
            results["total_faces"]
        )

        col3.metric(
            "Execution Time",
            f"{results['execution_time']:.4f} sec"
        )

        st.write("Workers:", workers)

        st.subheader("5. Processed Images")

        for filename in os.listdir(output_folder):

            image_path = os.path.join(
                output_folder, filename
            )

            st.image(
                image_path,
                caption=filename,
                width=400
            )
