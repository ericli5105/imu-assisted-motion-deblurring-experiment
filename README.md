# imu-assisted-motion-deblurring-experiment
Experimenting with deblurring images using DeepGyro.

## Status
This project is currently WIP. As of now, only experimenting with DeepGyro is complete.

## Before Running
The Keras import needs to be updated before running. Navigate to these two files:
    external/DeepGyro/deepgyro.py
    external/DeepGyro/deepblind.py

Find line 6 in both files:
```
from keras.preprocessing.image import array_to_img
```

Replace them with this:
```
from tensorflow.keras.utils import array_to_img
```

## Installation and Running
It is advised to run these tests in separate Python virtual environments.
This is especially true because DeepGyro is from 2018 and current versions may not be good.

Install the requirements.
```
pip install -r requirements-deepgyro.txt
```

Two sample recordings are provided. They are located in:
    data/fine_arts_recording
    data/vending_recording

To run a specific recording, you much change the directory in
    line 28 of run_preprocessing.py
    line 34 of run_deepgyro.py

By default, it will run data/vending_recording.

To run, do
```
python run_preprocess.py
python run_deepblind.py
python run_deepgyro.py
python run_features.py
```

Results will appear in the results directory.

## References

If you use this repository, please also cite the original papers for the underlying methods:

* **DeepGyro** — Mustaniemi et al. (WACV 2019). See the [DeepGyro repository](https://github.com/jannemus/DeepGyro) for the official BibTeX entry.
* **GyroDeblurNet** — Yang et al. (CVPR 2025). See the [GyroDeblurNet project page](https://hmyang0727.github.io/GyroDeblurNet/) or [arXiv listing](https://arxiv.org/abs/2404.00916) for the official BibTeX entry.


## Citation

If you use this software in your research, please cite it using the following BibTeX entry:

```bibtex
@software{ericl,
  author = {Li, Eric},
  title = {{IMU-assisted Motion Deblurring Experiment}},
  year = {2026},
  url = {https://github.com/ericli5105/imu-assisted-motion-deblurring-experiment.git}
}

This repository uses the given weights for DeepGyro, found in external/DeepGyro/checkpoints.