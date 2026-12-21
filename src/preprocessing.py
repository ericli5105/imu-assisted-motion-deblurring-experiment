# Extracts images and synchronizes IMU data with each image.

from __future__ import annotations

import csv

import cv2
import numpy as np

from PIL import Image
from pathlib import Path
from dataclasses import dataclass
from typing import Iterable, Literal


## Data Structures ##
@dataclass(frozen=True)
class FrameMetadata:
    frame_index: int
    sensor_sec: float
    exposure_sec: float
    width_px: int
    height_px: int
    intrinsics: np.ndarray

@dataclass(frozen=True)
class CameraFrame:
    metadata: FrameMetadata
    image_bgr: np.ndarray
  
@dataclass(frozen=True) 
class GyroscopeData:
    sensor_sec: np.ndarray
    values: np.ndarray

    def __post_init__(self):
        t = np.asarray(self.sensor_sec, dtype=float)
        v = np.asarray(self.values, dtype=float)
        if t.ndim != 1 or not len(t) or v.shape != (len(t), 3):
            raise ValueError("Expected nonempty gyro timestamps (N,) and values (N, 3)")
        if not np.isfinite(t).all() or not np.isfinite(v).all() or np.any(np.diff(t) <= 0):
            raise ValueError("Gyro data must be finite with strictly increasing timestamps")
        object.__setattr__(self, "sensor_sec", t)
        object.__setattr__(self, "values", v)

@dataclass(frozen=True)  
class SynchronizedFrame:
    frame: CameraFrame
    camera_interval_sec: tuple[float, float]
    imu_interval_sec: tuple[float, float]
    gyroscope: GyroscopeData | None
    error: str | None = None

    @property
    def valid(self) -> bool:
        return self.gyroscope is not None and self.error is None

@dataclass(frozen=True)
class PreprocessedRecording:
    records: tuple[SynchronizedFrame, ...]
    gyroscope: GyroscopeData
    manifest: dict
    manifest_path: Path
    camera_stream: str
    exposure_anchor: str
    timing_note: str
    camera_to_imu_offset_sec: float
    max_gap_sec: float

class CoverageError(ValueError):
    """Requested interval cannot be supported by recorded gyro samples."""



## File Reading ##
def read_csv(path: str | Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(line for line in handle if line.strip() and not line.lstrip().startswith("#"))
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(required).issubset(fields):
            raise ValueError(f"{path}: missing required columns {required} or duplicate header")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: empty or malformed CSV")
    return rows


def load_metadata(path: str | Path) -> dict:
    """Loads Sensor Logger's recording-level Metadata.csv."""
    rows = read_csv(path, ("recording epoch time",))
    if len(rows) != 1:
        raise ValueError("Expected one recording metadata row")
    return rows[0]


## Camera frames ##
def extract_frames(camera_directory: str | Path,
                   intrinsics: np.ndarray, *,
                   origin_ns: int,
                   frame_indices: Iterable[int] | None = None,
                   calib_width: int,
                   calib_height: int,
                   img_width: int,
                   img_height: int) -> tuple[CameraFrame, ...]:
    """Load images from PATH in timestamp order."""
    K = np.asarray(intrinsics, dtype=float)
    # Validate camera calibration.
    if (K.shape != (3, 3) or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1])
            or abs(np.linalg.det(K)) < 1e-12):
        raise ValueError("Supply a valid externally calibrated intrinsic matrix")
    
    # Scale the intrinsic matrix to match the resized image dimensions
    scale_x = img_width / calib_width
    scale_y = img_height / calib_height
    K[:2, :2] *= np.array([[scale_x, 0], [0, scale_y]])

    # Validate image files and timestamps.
    paths = sorted(
        (p for p in Path(camera_directory).iterdir()
         if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg")),
        key=lambda p: int(p.stem)
    )
    if not paths:
        raise ValueError("No JPEG images found")
    timestamps = [int(p.stem) for p in paths]
    if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("Image timestamps must be strictly increasing")

    # Validate frame indices and select frames.
    indices = list(range(len(paths))) if frame_indices is None else list(frame_indices)
    if not indices or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                          for i in indices):
        raise ValueError("Select at least one integer frame index")
    if len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(paths):
        raise ValueError("Frame indices must be unique and within image range")

    # Load images and metadata for the selected frames.
    frames = []
    geometry = None
    for index in sorted(indices):
        path = paths[index]
        # Sensor Logger filenames store epoch milliseconds. Subtract the
        # same integer nanosecond origin used for the gyroscope.
        sensor_sec = (int(path.stem) * 1_000_000 - origin_ns) * 1e-9

        # EXIF ExposureTime (tag ID is 33434) is in seconds.
        with Image.open(path) as jpeg:
            exif = jpeg.getexif()
            exposure = exif.get_ifd(34665).get(33434, exif.get(33434))
        if exposure is None:
            raise ValueError(f"{path}: missing EXIF exposure duration")
        exposure_sec = float(exposure)
        if not np.isfinite(exposure_sec) or exposure_sec <= 0:
            raise ValueError(f"{path}: invalid EXIF exposure duration")

        # OpenCV normally applies EXIF orientation; disable this so the
        # camera matrix and pixel axes remain in the stored image geometry.
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise OSError(f"Cannot read image: {path}")
        
        # Resize image to match camera intrinsic matrix
        image = cv2.resize(image, (img_width, img_height), interpolation=cv2.INTER_AREA)
        
        h, w = image.shape[:2]
        if geometry is None:
            geometry = (h, w)
        elif geometry != (h, w):
            raise ValueError("A single intrinsic matrix requires consistent image dimensions")
        
        info = FrameMetadata(index, sensor_sec, exposure_sec, w, h, K.copy())
        frames.append(CameraFrame(info, image))
    return tuple(frames)


def save_frames(recording: PreprocessedRecording,
                output_directory: str | Path) -> tuple[Path, ...]:
    output = Path(output_directory).resolve()
    if output.is_relative_to(recording.manifest_path.parent):
        raise ValueError("Save extracted frames outside the raw recording directory")
    output.mkdir(parents=True, exist_ok=True)
    paths = tuple(output / f"frame_{r.frame.metadata.frame_index:06d}.png" for r in recording.records)
    if any(path.exists() for path in paths):
        raise FileExistsError("Output frame already exists")
    for record, path in zip(recording.records, paths):
        ok, encoded = cv2.imencode(".png", record.frame.image_bgr)
        if not ok:
            raise OSError(f"Cannot encode {path}")
        with path.open("xb") as handle:
            handle.write(encoded.tobytes())
    return paths



## Gyroscope Processing & Synchronization ##
def load_gyroscope(path: str | Path, *, origin_ns: int) -> GyroscopeData:
    """Load gyroscope measurements from Sensor Logger's CSV export."""
    rows = read_csv(path, ("time", "x", "y", "z"))
    timestamps = np.array([int(row["time"]) - origin_ns for row in rows], dtype=np.int64)
    values = np.array([[float(row[k]) for k in ("x", "y", "z")] for row in rows])
    order = np.argsort(timestamps, kind="stable")
    return GyroscopeData(timestamps[order] * 1e-9, values[order])


def interpolate_gyroscope(gyro: GyroscopeData,
                          start_sec: float,
                          end_sec: float, *,
                          max_gap_sec: float) -> GyroscopeData:
    """Return interpolated boundaries plus every interior raw gyro sample."""
    if not np.isfinite([start_sec, end_sec, max_gap_sec]).all() or end_sec <= start_sec or max_gap_sec <= 0:
        raise ValueError("Invalid interval or maximum sample gap")
    t = gyro.sensor_sec
    if start_sec < t[0] or end_sec > t[-1]:
        raise CoverageError("Exposure outside gyro coverage")
    left = np.searchsorted(t, start_sec, side="right") - 1
    right = np.searchsorted(t, end_sec, side="left")
    if np.any(np.diff(t[left:right + 1]) > max_gap_sec):
        raise CoverageError("Exposure crosses excessive gyro sample gap")
    interior = t[(t > start_sec) & (t < end_sec)]
    query = np.concatenate(([start_sec], interior, [end_sec]))
    values = np.column_stack([np.interp(query, t, gyro.values[:, axis]) for axis in range(3)])
    return GyroscopeData(query, values)


def exposure_interval(metadata: FrameMetadata,
                      anchor: Literal["start", "midpoint", "end"]) -> tuple[float, float]:
    fractions = {"start": 0.0, "midpoint": 0.5, "end": 1.0}
    if anchor not in fractions:
        raise ValueError("Exposure anchor must be start, midpoint or end")
    start = metadata.sensor_sec - fractions[anchor] * metadata.exposure_sec
    end = start + metadata.exposure_sec
    if not np.isfinite([start, end]).all() or end <= start:
        raise ValueError("Invalid exposure interval")
    return start, end


def synchronize_frames(frames: Iterable[CameraFrame], 
                       gyro: GyroscopeData, *,
                       exposure_anchor: Literal["start", "midpoint", "end"],
                       max_gap_sec: float, 
                       camera_to_imu_offset_sec: float) -> tuple[SynchronizedFrame, ...]:
    if not np.isfinite([max_gap_sec, camera_to_imu_offset_sec]).all() or max_gap_sec <= 0:
        raise ValueError("Invalid offset or maximum sample gap")
    records = []
    for frame in frames:
        camera = exposure_interval(frame.metadata, exposure_anchor)
        imu = tuple(t + camera_to_imu_offset_sec for t in camera)
        try:
            samples = interpolate_gyroscope(gyro, *imu, max_gap_sec=max_gap_sec)
            records.append(SynchronizedFrame(frame, camera, imu, samples))
        except CoverageError as exc:
            records.append(SynchronizedFrame(frame, camera, imu, None, str(exc)))
    return tuple(records)


def preprocess_recording(recording_directory: str | Path,
                         intrinsics: np.ndarray, *,
                         exposure_anchor: Literal["start", "midpoint", "end"],
                         timing_note: str, max_gap_sec: float,
                         camera_to_imu_offset_sec: float = 0.0,
                         frame_indices: Iterable[int] | None = None,
                         calib_width: int,
                         calib_height: int,
                         img_width: int,
                         img_height: int) -> PreprocessedRecording:
    """Calls the above functions to load and synchronize a Sensor Logger recording."""
    directory = Path(recording_directory).resolve()
    path = directory / "Metadata.csv"
    metadata = load_metadata(path)
    origin_ns = int(metadata["recording epoch time"]) * 1_000_000
    if not isinstance(timing_note, str) or not timing_note.strip():
        raise ValueError("Document exposure timing evidence or assumption")
    if exposure_anchor not in ("start", "midpoint", "end"):
        raise ValueError("Invalid exposure anchor")
    
    # Load gyroscope and camera frames, then synchronize them.
    gyro = load_gyroscope(directory / "Gyroscope.csv", origin_ns=origin_ns)
    frames = extract_frames(directory / "Camera", intrinsics,
                            origin_ns=origin_ns, frame_indices=frame_indices, 
                            calib_width=calib_width, calib_height=calib_height, 
                            img_width=img_width, img_height=img_height)
    records = synchronize_frames(frames, gyro, exposure_anchor=exposure_anchor,
                                 max_gap_sec=max_gap_sec, camera_to_imu_offset_sec=camera_to_imu_offset_sec)
    # Retain the original field names for compatibility with model wrappers.
    manifest = {"source": "Sensor Logger", "metadata": metadata,
                "timestamp_origin_ns": origin_ns,
                "camera_timestamp_source": "JPEG filename (epoch milliseconds)",
                "gyro_timestamp_source": "Gyroscope.csv time (epoch nanoseconds)",
                "image_orientation": "stored pixels; EXIF rotation not applied"}
    return PreprocessedRecording(records, gyro, manifest, path, "Camera",
                                 exposure_anchor, timing_note, camera_to_imu_offset_sec, max_gap_sec)