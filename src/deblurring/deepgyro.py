# Uses DeepGyro to deblur images. DeepGyro (built on Keras with Tensorflow) uses IMU information in deblurring images.

# Mustaniemi et al. (2019), "Gyroscope-Aided Motion Deblurring with Deep Networks", WACV 2019.
# https://arxiv.org/abs/1810.00986

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from ..preprocessing import (
    PreprocessedRecording, SynchronizedFrame, interpolate_gyroscope,
)

ROOT = Path(__file__).resolve().parents[2]
DEEPGYRO_DIR = ROOT / "external" / "DeepGyro"


def load_blur_utils():
    """Load the upstream mathematical helpers from DeepGyro without importing Keras."""
    path = DEEPGYRO_DIR / "preprocess" / "utils.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("upstream_deepgyro_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# DeepGyro needs horizontal and vertical blur fields to run.
# This requires adapting Sensor Recorder Pro's gyroscope data to DeepGyro's blur-field generation code.
def generate_blur_fields(record: SynchronizedFrame,
                         recording: PreprocessedRecording,
                         imu_to_camera: np.ndarray,
                         readout_sec: float,
                         utils
):
    """Generate upstream blur fields using DeepGyro's implementation.
    Returns bx, by, the horizontal and vertical blur fields, respectively.
    """
    # Validate camera calibration.
    if not record.valid:
        raise ValueError(f"Invalid frame: {record.error}")
    if not np.isfinite(readout_sec) or readout_sec <= 0:
        raise ValueError("DeepGyro requires a positive rolling-shutter readout time")
    R = np.asarray(imu_to_camera, dtype=float)
    if (R.shape != (3, 3) or not np.isfinite(R).all()
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(R), 1, atol=1e-6)):
        raise ValueError("imu_to_camera must be a proper 3x3 rotation")

    # Calculate exposure and readout intervals
    # Methodology is from Mustaniemi et al. (2019), Section 3.3, Equation (4)
    metadata = record.frame.metadata
    height, width = record.frame.image_bgr.shape[:2]
    start = record.imu_interval_sec[0]
    dt = readout_sec / height
    ne = max(1, round(metadata.exposure_sec / dt))
    relative = np.arange(height + ne + 1, dtype=float) * dt
    end = max(start + relative[-1], record.imu_interval_sec[1] + readout_sec)
    
    # Get gyroscope samples and interpolate to the exposure + readout interval.
    samples = interpolate_gyroscope(recording.gyroscope, start, end,
                                    max_gap_sec=recording.max_gap_sec)
    times = samples.sensor_sec - start
    gyro = np.column_stack([np.interp(relative, times, samples.values[:, axis])
                            for axis in range(3)])
    
    # Gyroscope measurements to camera coordinates.
    gyro = gyro @ R.T
    
    # Calculates the blur field using DeepGyro's implementation.
    # This basically does Equations (1) and (3)-(5) from Mustaniemi et al. (2019).
    rotations = utils.computeRotations(gyro, relative)
    bx, by = utils.computeBlurfield(rotations, metadata.intrinsics, ne, height, width)
    return bx, by    


def prepare_input(recording: PreprocessedRecording,
                  directory: str | Path, 
                  imu_to_camera: np.ndarray,
                  readout_sec: float
) -> list[str]:
    """Write matching image and blur-field PNGs for selected valid frames."""
    directory = Path(directory).resolve()
    utils = load_blur_utils()
    for folder in ("blurred", "blurx", "blury"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    names = []
    for record in recording.records:
        if not record.valid:
            print(f"Skipping frame {record.frame.metadata.frame_index}: {record.error}")
            continue
        name = f"frame_{record.frame.metadata.frame_index:06d}.png"
        bx, by = generate_blur_fields(record, recording, imu_to_camera, readout_sec, utils)
        for folder, image in (("blurred", record.frame.image_bgr), ("blurx", bx), ("blury", by)):
            if not cv2.imwrite(str(directory / folder / name), image):
                raise OSError(f"Could not write {folder}/{name}")
        names.append(name)
    if not names:
        raise ValueError("No valid frames to deblur")
    return names


def run_deepgyro(input_directory: str | Path, 
                output_directory: str | Path,
                python_executable: str | Path = sys.executable
) -> list[Path]:
    """Run DeepGyro on images depending on the inputted directory."""
    directory = Path(input_directory).resolve()
    output = Path(output_directory).resolve()
    script = DEEPGYRO_DIR / "deepgyro.py"
    weights = DEEPGYRO_DIR / "checkpoints" / "DeepGyro.hdf5"
    model_output = DEEPGYRO_DIR / "output"
    for path in (script, weights):
        if not path.is_file():
            raise FileNotFoundError(path)
    for folder in ("blurred", "blurx", "blury"):
        if not (directory / folder).is_dir():
            raise FileNotFoundError(directory / folder)
    
    names = sorted(
        path.name
        for path in (directory / "blurred").iterdir()
        if path.is_file() and path.suffix.lower() == ".png"
    )
    if not names:
        raise ValueError("No input images found")
    for name in names:
        for folder in ("blurx", "blury"):
            path = directory / folder / name
            if not path.is_file():
                raise FileNotFoundError(path)
        for path in (model_output / name, output / name):
            if path.exists():
                raise FileExistsError(path)
        subprocess.run([str(python_executable), str(script), "-i", str(directory)], cwd=DEEPGYRO_DIR, check=True)
        for name in names:
            if not (model_output / name).is_file():
                raise FileNotFoundError(model_output / name)
        output.mkdir(parents=True, exist_ok=True)
        return [Path(shutil.move(str(model_output / name), str(output / name)))
                for name in names]