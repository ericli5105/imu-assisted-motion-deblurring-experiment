from pathlib import Path

import numpy as np
import os

from src.preprocessing import preprocess_recording
from src.deblurring.deepgyro import prepare_input, run_deepgyro

ROOT = Path(__file__).resolve().parent
PYTHON_EXECUTABLE = Path(os.environ.get(
    "DEEPGYRO_PYTHON",
    str(ROOT / ".venv-deepgyro/Scripts/python.exe")
))

USE_SENSOR_LOGGER = True

# Calibration image dimensions
calib_w = 1920
calib_h = 1080

# Image dimensions for resizing in preprocess_recording()
img_w = 1920
img_h = 1080

def main():
    if USE_SENSOR_LOGGER:
        # Load calibrated camera intrinsics.
        intrinsics = np.load(
            ROOT / "data/calibration/camera_intrinsics.npy"
        )

        # Process Sensor Logger recording.
        recording = preprocess_recording(
            recording_directory=ROOT / "data/vending_recording",
            intrinsics=intrinsics,
            exposure_anchor="midpoint",
            timing_note="Assuming JPEG filename timestamp is exposure midpoint",
            max_gap_sec=0.03,
            camera_to_imu_offset_sec=0.0,
            frame_indices=None,
            calib_width=calib_w,
            calib_height=calib_h,
            img_width=img_w,
            img_height=img_h
        )

        # Use the identity matrix when the iPhone is in portrait view
        # imu_to_camera = np.eye(3)
        
        # Use the custom matrix when the iPhone is in landscape view (rotated 90 degrees counter-clockwise)
        # aka top of the phone is on the left side of the image
        imu_to_camera = np.array([
            [ 0, -1,  0],
            [-1,  0,  0],
            [ 0,  0, -1]
        ], dtype=float)
        
        readout_sec = 0.01

        input_directory = ROOT / "results/deepgyro_input"
        output_directory = ROOT / "results/deepgyro_sensor_logger"

        # Generate horizontal and vertical blur fields.
        prepare_input(
            recording=recording,
            directory=input_directory,
            imu_to_camera=imu_to_camera,
            readout_sec=readout_sec
        )

    else:
        # Use DeepGyro's existing prepared sample dataset.
        input_directory = ROOT / "external/DeepGyro/input/paper"
        output_directory = ROOT / "results/deepgyro_sample_deepgyro"

    results = run_deepgyro(
        input_directory=input_directory,
        output_directory=output_directory,
        python_executable=PYTHON_EXECUTABLE
    )

    print(f"Successfully deblurred {len(results)} images.")

    for path in results:
        print(path)


if __name__ == "__main__":
    main()
