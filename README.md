# RodeOFlow

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/RodeOFlow_black.png">
    <source media="(prefers-color-scheme: light)" srcset="img/RodeOFlow_white.png">
    <img alt="RodeOFlow logo" src="img/RodeOFlow_white.png" width="500">
  </picture>
</p>

[![bioRxiv preprint](https://img.shields.io/badge/bioRxiv-Preprint-B31B1B)](https://doi.org/10.64898/2026.12.04.770214)
[![RodeOFlow documentation](https://img.shields.io/badge/Docs-Read%20the%20Docs-007E8A)](https://rodeoflow.readthedocs.io/en/latest/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1FyT9ofImJML1hFvnrUUjMZhHU_uWslvb)

RodeOFlow is a Python toolbox for quantifying facial and body movements in head-fixed mice. It combines pose estimation, dense optical flow, and kinematic analysis to extract synchronized movement features from video.

Comprehensive documentation—including installation instructions and usage examples—is available at:
[Documentation](https://rodeoflow.readthedocs.io/en/latest/) ·
[Installation](https://rodeoflow.readthedocs.io/en/latest/installation.html) ·
[Quick start](demos/rodeoflow_demo_quickstart.ipynb) ·
[Complete walkthrough](demos/rodeoflow_demo_complete_runthrough.ipynb) ·
[API reference](https://rodeoflow.readthedocs.io/en/latest/api.html)

<div align="center">
  <img src="img/rodeoflow_overview.gif" alt="Example behavior" width="100%" />
  <br />
  <img src="img/rodeoflow_pupil_blink_saccade_diameter.gif" alt="Pupil dynamics" width="49%" align="middle" />
  <img src="img/rodeoflow_opticalflow_demo_short_560.gif" alt="Optical Flow" width="49%" align="middle" />
</div>

## Try RodeOFlow

New to RodeOFlow? We provide two Jupyter notebooks using the same 30-second example recording of a head-fixed mouse, with synchronised face and body videos.

### Getting started

1. [Install RodeOFlow](#installation) following the instructions below.
2. Download the [demo notebooks and example recordings](demos/).
3. Open either notebook in Jupyter using the `rodeoflow` environment.

### [Quick start](demos/rodeoflow_demo_quickstart.ipynb)

Try the core RodeOFlow workflow in four function calls.

- Track facial and body landmarks using pretrained models.
- Extract facial movements, pupil measurements and locomotor parameters.
- Preview synchronised videos with facial optical flow, body landmarks and movement traces.

### [Complete walkthrough](demos/rodeoflow_demo_complete_runthrough.ipynb)

Follow the complete analysis step by step and learn how to adapt the workflow to your own recordings.

- Prepare recordings, including trimming, cropping and adjusting camera orientation.
- Inspect tracking results and manually adjust facial anchors when necessary.
- Extract, load and interpret behavioural measurements.
- Generate a behavioural movie with synchronised videos and movement traces.

Additional examples illustrate how to explore facial rhythms, gait and coordination between facial movements and locomotion, following analyses presented in the accompanying manuscript.

The complete walkthrough supports face recordings, body recordings and synchronised recordings from both cameras.


## Installation
The easiest way for installation is to use one of our simple installation scripts which you can download and run for an automatic installation process.

The installation scripts will automatically setup a conda environment and install all packages required to run RodeOFlow.
Please note that lightning-pose inference will not work on macOS.
Since the installation scripts depend on conda, please make sure to have conda available on your system before running the scripts.

Download one of the following files depending on your OS (Right-click -> **Save link as...**):
* [Linux installer script](https://raw.githubusercontent.com/BarnstedtLab/RodeOFlow/dev/installer_linux.sh?raw=true)
* [macOS installer script](https://raw.githubusercontent.com/BarnstedtLab/RodeOFlow/dev/installer_macos.sh?raw=true)
* [Windows installer script](https://raw.githubusercontent.com/BarnstedtLab/RodeOFlow/dev/installer_windows.ps1?raw=true)

After downloading, you just need to run one of the following commands (depending on your OS):

Linux:

```bash
bash /path/to/installer_linux.sh 
```

MacOs:

```bash
bash /path/to/installer_macos.sh 
```

Windows:

```powershell
.\path\to\installer_windows.ps1
```

The installed conda environment can then be activated via (same for all OS):

```bash
conda activate rodeoflow 
```


**Alternatively**, you can setup the Conda environments yourself using our environment definition files by following our following instructions:

Download one of the following conda environment definition files depending on your OS (Right-click -> **Save link as...**):
- [Linux environment file](https://github.com/BarnstedtLab/RodeOFlow/blob/dev/environment/environment_setup_linux.yaml?raw=true)
- [macOS environment file](https://github.com/BarnstedtLab/RodeOFlow/blob/dev/environment/environment_setup_macos.yaml?raw=true)
- [Windows environment file](https://github.com/BarnstedtLab/RodeOFlow/blob/dev/environment/environment_setup_windows.yaml?raw=true)



Create and activate a Conda environment using the setup file for your operating system.

Linux:

```bash
conda env create -f environment_setup_linux.yaml
conda activate rodeoflow
```

Windows:

```bash
conda env create -f environment_setup_windows.yaml
conda activate rodeoflow
```


DeepLabCut uses its PyTorch backend in this toolbox. If it is not already installed in your environment, install it with:

```bash
python -m pip install --pre deeplabcut
```

Install RodeOFlow from GitHub:

```bash
python -m pip install git+https://github.com/BarnstedtLab/RodeOFlow.git --no-deps
```

The `--no-deps` option assumes that the required dependencies are installed through the Conda environment and the DeepLabCut step above. If you are installing into an environment without those dependencies, omit `--no-deps`.

## Workflow

RodeOFlow provides four main functions. Run pose estimation first, then analyze the resulting keypoint files.

| Workflow | Function | Purpose |
|---|---|---|
| Face | `pose_face()` | Detect facial keypoints used to define regions for optical-flow analysis. |
| Face | `analyse_face()` | Analyze facial movement and extract face features. |
| Body | `pose_body()` | Detect body keypoints. |
| Body | `analyse_body()` | Analyze body movement and extract gait features. |

### Face analysis

```python
from pathlib import Path
from rodeoflow import pose_face, analyse_face

video_dir = Path("/path/to/videos")
keypoint_dir = video_dir / "rodeoflow"

# Detect facial keypoints from videos in video_dir.
pose_face(video_dir)

# Analyze the generated facial keypoint files.
analyse_face(keypoint_dir)
```

### Body analysis

```python
from pathlib import Path
from rodeoflow import pose_body, analyse_body

video_dir = Path("/path/to/videos")
keypoint_dir = video_dir / "rodeoflow"

# Detect body keypoints from videos in video_dir.
pose_body(video_dir)

# Analyze the generated body keypoint files.
analyse_body(keypoint_dir)
```

When `video_dir` is a directory, the pose functions save keypoint outputs in its `rodeoflow` subdirectory. If you store the keypoint files elsewhere, pass that folder as `keypoint_dir`.

The pose functions provide options for selecting a tracking engine, model weights, video format, crop region, and whether to overwrite existing outputs. Face analysis also provides options for selecting the optical-flow engine, using NMF masks, and saving optical-flow vector fields. Body analysis accepts an optional `StrideConfig` for configuring stride-cycle analysis.

## Extracted features

### Face

Face analysis uses facial keypoints to define regions for dense optical-flow analysis. Extracted features include:

- Regional facial motion signals
- Pupil size and position
- Eye opening, blink events, and saccade-related pupil movement
- Nose and whisker-pad motion traces and frequency estimates
- Mouth movement features

### Body

Body analysis extracts framewise body-motion features and stride-cycle gait measurements, including:

- Paw, mouth, and tail movement
- Body-part angles
- Stride-cycle timing and measurements
- A processing summary with stride-detection and quality information

Analysis results are saved as HDF5 files with the suffix `_rodeoflow.h5`. Body analysis files contain a framewise `body` table, a `stride_cycles` table, and a `processing_summary` table.

## Dependencies

RodeOFlow uses [DeepLabCut](https://github.com/DeepLabCut/DeepLabCut), [Lightning Pose](https://github.com/paninski-lab/lightning-pose), [OpenCV](https://opencv.org/), and other Python packages listed in the environment setup files. Available tracking and optical-flow options depend on your setup.

## Citation

If you use RodeOFlow in your research, please cite the bioRxiv preprint.

*RodeOFlow: integrated behavioural tracking of face and body in head-fixed rodents using optical flow.* bioRxiv (2026). [10.64898/2026.12.04.770214](https://doi.org/10.64898/2026.12.04.770214)

<a href="https://doi.org/10.64898/2026.12.04.770214">
  <img src="img/qr_biorxiv.png" alt="QR code for the RodeOFlow preprint" width="120">
</a>

## Contributors

RodeOFlow is under active development. We welcome feedback, suggestions and contributions from the community.

We thank our collaborators Tobias Ackels and Anantu Sunil (University of Bonn), Irina Dudanova (University of Würzburg), Sonja Blumenstock (UCSD), Janelle Pakan (LIN Magdeburg), Emilie Macé (UMG Göttingen), Simon Musall (RWTH Aachen), Jan Gründemann (DZNE Bonn), Yangfan Peng (Charité Berlin), Ricardo Paricio-Montesinos (DZNE Bonn), Sanja Mikulovic (LIN Magdeburg), Petra Mocellin (LIN Magdeburg), Liudmila Sosulina (LIN Magdeburg), Martin Fuhrmann (DZNE Bonn) and Andrea Burgalossi (University of Tübingen) for generously sharing video recordings that contributed to the development and refinement of our pretrained keypoint detection models.

We also thank Yangfan Peng and Michael El-Baz (Northwestern University) for their insightful comments and discussions during the preparation of the accompanying manuscript.

We are grateful to Nick del Grosso and Sangeetha Nandakumar (iBOTS, iBehave Bonn) for their support and Python expertise during the early development of RodeOFlow.
