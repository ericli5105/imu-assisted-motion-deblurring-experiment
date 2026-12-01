# Uses DeepGyro's deepblind.py to deblur images. This method does not use IMU information.

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
DEEPGYRO_DIR = ROOT / "external" / "DeepGyro"

def get_input(
    input_directory: Path,
    working_directory: Path
) -> list[str]:
    """Prepare images in the directory structure expected by DeepBlind."""

    blurred_directory = working_directory / "blurred"
    blurred_directory.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path for path in input_directory.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )

    if not images:
        raise ValueError(f"No input images found in {input_directory}")

    for image in images:
        shutil.copy2(image, blurred_directory / image.name)

    return [image.name for image in images]


def run_deepblind(
    input_directory: str | Path,
    output_directory: str | Path,
    python_executable: str | Path = sys.executable
) -> list[Path]:
    """Run DeepBlind on a directory of blurred images."""

    input_directory = Path(input_directory).resolve()
    output_directory = Path(output_directory).resolve()

    script = DEEPGYRO_DIR / "deepblind.py"
    weights = DEEPGYRO_DIR / "checkpoints" / "DeepBlind.hdf5"
    model_output = DEEPGYRO_DIR / "output"

    if not script.is_file():
        raise FileNotFoundError(f"DeepBlind script not found: {script}")

    if not weights.is_file():
        raise FileNotFoundError(f"DeepBlind weights not found: {weights}")

    if not input_directory.is_dir():
        raise FileNotFoundError(input_directory)

    with TemporaryDirectory(prefix="deepblind_") as directory:
        working_directory = Path(directory)

        image_names = get_input(
            input_directory,
            working_directory
        )

        # Prevent stale outputs from being mistaken for new results.
        for name in image_names:
            for destination in (
                model_output / name,
                output_directory / name
            ):
                if destination.exists():
                    raise FileExistsError(destination)

        # Execute the original DeepBlind inference script.
        subprocess.run(
            [
                str(python_executable),
                str(script),
                "-i",
                str(working_directory)
            ],
            cwd=DEEPGYRO_DIR,
            check=True
        )

        # Verify that all expected outputs were generated.
        for name in image_names:
            if not (model_output / name).is_file():
                raise FileNotFoundError(model_output / name)

        output_directory.mkdir(parents=True, exist_ok=True)

        results = []

        for name in image_names:
            destination = output_directory / name

            shutil.move(
                str(model_output / name),
                str(destination)
            )

            results.append(destination)

    return results