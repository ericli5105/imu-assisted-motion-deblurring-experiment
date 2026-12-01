# Extracts frames and synchronizes IMU data with each frame using OpenCV

from __future__ import annotations

import csv
import json

import cv2
import numpy as np

from pathlib import Path
from dataclasses import dataclass
from typing import Iterable, Literal

# AVFoundation - Apple's framework used to capture camera footage
# CoreMotion   - Apple's framework used to access IMU measurements
COMMON_SENSOR_CLOCK = (
    "monotonic host clock seconds; same time base used by AVFoundation capture "
    "timestamps after conversion, CoreMotion timestamps, and derived geo_location timestamps"
)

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


def load_manifest(path: str | Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    return manifest


def stream_file(manifest_path: str | Path,
                manifest: dict,
                stream: str,
                field: str
) -> Path:
    try:
        value = manifest["streams"][stream][field]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing streams.{stream}.{field}") from exc
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid streams.{stream}.{field}")
    root = Path(manifest_path).resolve().parent
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Stream path escapes recording directory: {value}")
    return path



## Camera frames ##
def load_camera_metadata(path: str | Path) -> tuple[FrameMetadata, ...]:
    fields = ("frame_index", "sensor_sec", "exposure_sec", "width_px", "height_px",
              "fx_px", "fy_px", "cx_px", "cy_px")
    metadata = []
    for index, row in enumerate(read_csv(path, fields)):
        frame_index = int(row["frame_index"])
        w, h = int(row["width_px"]), int(row["height_px"])
        t, exp, fx, fy, cx, cy = (float(row[k]) for k in
                                  ("sensor_sec", "exposure_sec", "fx_px", "fy_px", "cx_px", "cy_px"))
        if frame_index != index or (metadata and t <= metadata[-1].sensor_sec):
            raise ValueError(f"{path}: invalid frame index or timestamp at row {index}")
        if not np.isfinite([t, exp, fx, fy, cx, cy]).all() or min(w, h, exp, fx, fy) <= 0:
            raise ValueError(f"{path}: invalid camera metadata at row {index}")
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        metadata.append(FrameMetadata(index, t, exp, w, h, K))
    return tuple(metadata)


def extract_frames(video_path: str | Path,
                   metadata_path: str | Path, *,
                   frame_indices: Iterable[int] | None = None,
                   validate_full_video: bool = True
) -> tuple[CameraFrame, ...]:
    metadata = load_camera_metadata(metadata_path)
    indices = list(range(len(metadata))) if frame_indices is None else list(frame_indices)
    if not indices or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                          for i in indices):
        raise ValueError("Select at least one integer frame index")
    selected = set(indices)
    if len(selected) != len(indices) or min(selected) < 0 or max(selected) >= len(metadata):
        raise ValueError("Frame indices must be unique and within metadata range")
    last_selected = max(selected)
    capture = cv2.VideoCapture(str(video_path))
    frames, count = [], 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        while validate_full_video or count <= last_selected:
            success, image = capture.read()
            if not success:
                break
            if count >= len(metadata):
                raise ValueError("Video has more frames than camera metadata")
            info = metadata[count]
            if image is None or image.shape != (info.height_px, info.width_px, 3) or image.dtype != np.uint8:
                raise ValueError(f"Frame {count}: decoded geometry or pixel format mismatch")
            if count in selected:
                frames.append(CameraFrame(info, image))
            count += 1
        if len(frames) != len(selected) or (validate_full_video and count != len(metadata)):
            raise ValueError("Video is truncated or does not match camera metadata")
    finally:
        capture.release()
    return tuple(frames)


def save_frames(recording: PreprocessedRecording,
                output_directory: str | Path
) -> tuple[Path, ...]:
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
def load_gyroscope(path: str | Path) -> GyroscopeData:
    fields = ("sensor_sec", "gx_rad_s", "gy_rad_s", "gz_rad_s")
    data = np.array([[float(row[k]) for k in fields] for row in read_csv(path, fields)])
    data = data[np.argsort(data[:, 0], kind="stable")]
    return GyroscopeData(data[:, 0], data[:, 1:])


def interpolate_gyroscope(gyro: GyroscopeData,
                          start_sec: float,
                          end_sec: float, *,
                          max_gap_sec: float
) -> GyroscopeData:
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
                      anchor: Literal["start", "midpoint", "end"]
) -> tuple[float, float]:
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
                       camera_to_imu_offset_sec: float
) -> tuple[SynchronizedFrame, ...]:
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


def preprocess_recording(manifest_path: str | Path, 
                         camera_stream: str, *,
                         exposure_anchor: Literal["start", "midpoint", "end"],
                         timing_note: str, max_gap_sec: float,
                         camera_to_imu_offset_sec: float = 0.0,
                         frame_indices: Iterable[int] | None = None,
                         validate_full_video: bool = True
) -> PreprocessedRecording:
    """Load one recording; positive offset queries later gyro timestamps.

    timing_note must document the evidence or assumption for exposure_anchor.
    Zero offset is an assumption of no additional correction, not calibration.
    Invalid gyro coverage is retained so image-only inference remains possible.
    """
    path = Path(manifest_path).resolve()
    manifest = load_manifest(path)
    time_model = manifest.get("time_model")
    if not isinstance(time_model, dict) or time_model.get("sensor_sec") != COMMON_SENSOR_CLOCK:
        raise ValueError("Unrecognized sensor clock; verify recording time model")
    if not isinstance(timing_note, str) or not timing_note.strip():
        raise ValueError("Document exposure timing evidence or assumption")
    if exposure_anchor not in ("start", "midpoint", "end"):
        raise ValueError("Invalid exposure anchor")
    if not np.isfinite([max_gap_sec, camera_to_imu_offset_sec]).all() or max_gap_sec <= 0:
        raise ValueError("Invalid offset or maximum sample gap")
    gyro = load_gyroscope(stream_file(path, manifest, "gyroscope", "file"))
    frames = extract_frames(stream_file(path, manifest, camera_stream, "media_file"),
                            stream_file(path, manifest, camera_stream, "index_file"),
                            frame_indices=frame_indices, validate_full_video=validate_full_video)
    records = synchronize_frames(frames, gyro, exposure_anchor=exposure_anchor,
                                 max_gap_sec=max_gap_sec, camera_to_imu_offset_sec=camera_to_imu_offset_sec)
    return PreprocessedRecording(records, gyro, manifest, path, camera_stream,
                                 exposure_anchor, timing_note, camera_to_imu_offset_sec, max_gap_sec)