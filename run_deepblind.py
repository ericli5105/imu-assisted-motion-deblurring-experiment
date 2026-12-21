from pathlib import Path

from src.deblurring.deepblind import run_deepblind
import os

ROOT = Path(__file__).resolve().parent
PYTHON_EXECUTABLE = Path(os.environ.get(
    "DEEPGYRO_PYTHON",
    str(ROOT / ".venv-deepgyro/Scripts/python.exe")
))

USE_SENSOR_LOGGER = True


def main():
    if USE_SENSOR_LOGGER:
        # Use previously extracted Sensor Logger frames.
        input_directory = ROOT / "results/preprocessing/frames"
        output_directory = ROOT / "results/deepblind_sensor_logger"

    else:
        # Use DeepGyro's sample dataset.
        input_directory = ROOT / "external/DeepGyro/input/paper/blurred"
        output_directory = ROOT / "results/deepblind_sample_deepgyro"

    results = run_deepblind(
        input_directory=input_directory,
        output_directory=output_directory,
        python_executable=PYTHON_EXECUTABLE
    )

    print(f"Successfully deblurred {len(results)} images.")

    for path in results:
        print(path)


if __name__ == "__main__":
    main()
