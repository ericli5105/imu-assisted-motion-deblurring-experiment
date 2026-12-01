# For loading datasets

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .preprocessing import (
    CameraFrame, FrameMetadata, GyroscopeData, PreprocessedRecording,
    synchronize_frames,
)

ROOT = Path(__file__).resolve().parents[1]
DEEPGYRO_SAMPLES = ROOT / "external" / "DeepGyro" / "input" / "paper"
# GYROBLUR_REAL = ROOT / "data" / "gyroblur_real"


def load_deepgyro_samples(directory: str | Path = DEEPGYRO_SAMPLES) -> Path:
    """Load the samples from DeepGyro submodule."""
    directory = Path(directory).resolve()
    folders = [directory / name for name in ("blurred", "blurx", "blury")]
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
    names = {p.name for p in folders[0].iterdir() if p.is_file()}
    if not names or any(Path(name).suffix.lower() != ".png" for name in names):
        raise ValueError("Expected only PNG files in blurred/ (current wrapper uses PNG)")
    for folder in folders[1:]:
        if {p.name for p in folder.iterdir() if p.is_file()} != names:
            raise ValueError(f"Unmatched blur-field filenames in {folder}")
    for name in sorted(names):
        image, bx, by = [cv2.imread(str(folder / name), cv2.IMREAD_UNCHANGED)
                         for folder in folders]
        if (image is None or image.ndim != 3 or image.shape[2] != 3
                or image.dtype != np.uint8):
            raise ValueError(f"Expected an 8-bit color image: {name}")
        if any(field is None or field.shape != image.shape[:2]
               or field.dtype != np.uint8 for field in (bx, by)):
            raise ValueError(f"Expected matching 8-bit grayscale blur fields: {name}")
    return directory