from pathlib import Path

import numpy as np

from src.preprocessing import preprocess_recording, save_frames

ROOT = Path(__file__).resolve().parent

# Calibration image dimensions
calib_w = 1920
calib_h = 1080

# Image dimensions for resizing in preprocess_recording()
img_w = 1920
img_h = 1080

def main():
    # Load calibrated camera intrinsics.
    intrinsics = np.load(
        ROOT / "data/calibration/camera_intrinsics.npy"
    )

    print("Camera intrinsic matrix:")
    print(intrinsics)

    # Preprocess Sensor Logger recording.
    recording = preprocess_recording(
        recording_directory=ROOT / "data/vending_recording",
        intrinsics=intrinsics,
        exposure_anchor="midpoint",
        timing_note="Assuming image timestamp is exposure midpoint.",
        max_gap_sec=0.03,
        camera_to_imu_offset_sec=0.0,
        frame_indices=None,
        calib_width=calib_w,
        calib_height=calib_h,
        img_width=img_w,
        img_height=img_h
    )

    # Display recording information.
    print(f"\nTotal frames: {len(recording.records)}")
    print(f"Total gyro samples: {len(recording.gyroscope.sensor_sec)}")

    valid_count = 0

    # Inspect each synchronized frame.
    for record in recording.records:
        metadata = record.frame.metadata

        print(f"\nFrame {metadata.frame_index}")
        print(f"Resolution: {metadata.width_px} x {metadata.height_px}")
        print(f"Timestamp: {metadata.sensor_sec:.6f} s")
        print(f"Exposure: {metadata.exposure_sec:.6f} s")
        print(f"Camera interval: {record.camera_interval_sec}")
        print(f"IMU interval: {record.imu_interval_sec}")
        print(f"Valid synchronization: {record.valid}")

        if record.valid:
            valid_count += 1
            print(f"Gyro samples: {len(record.gyroscope.sensor_sec)}")
        else:
            print(f"Error: {record.error}")

    # Save extracted frames.
    paths = save_frames(
        recording,
        ROOT / "results/preprocessing/frames"
    )

    print(f"\nValid frames: {valid_count}/{len(recording.records)}")
    print(f"Saved frames: {len(paths)}")


if __name__ == "__main__":
    main()