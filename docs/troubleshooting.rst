Troubleshooting
===============

This page describes common problems encountered during installation,
video processing and analysis.

If you are using RodeOFlow for the first time, we recommend running
the supplied :doc:`tutorial` before analysing your own recordings.

Installation and environment
----------------------------

Python cannot import RodeOFlow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Make sure that the Conda environment containing RodeOFlow is active.

.. code-block:: bash

   conda activate rodeoflow

Check which Python environment and RodeOFlow installation are being used.

.. code-block:: bash

   python -c "import sys; print(sys.executable)"
   python -c "import rodeoflow; print(rodeoflow.__file__)"

If you are working from a local copy of the repository, you can install
RodeOFlow from the repository root.

.. code-block:: bash

   python -m pip install -e . --no-deps

This assumes that the required dependencies are already installed.
See :doc:`installation` for the complete installation procedure.

Jupyter cannot find RodeOFlow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Jupyter may be using a different Python environment.

Run the following in a notebook cell.

.. code-block:: python

   import sys
   print(sys.executable)

Check that the displayed path belongs to your RodeOFlow environment.

If the environment is unavailable in the kernel selection menu,
register it from a terminal.

.. code-block:: bash

   conda activate rodeoflow
   python -m pip install ipykernel
   python -m ipykernel install --user --name rodeoflow --display-name "Python (RodeOFlow)"

Restart Jupyter and select **Python (RodeOFlow)** as the notebook kernel.

Lightning Pose is unavailable
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lightning Pose inference is currently supported only on Linux in
RodeOFlow.

On macOS or Windows, select DeepLabCut for body tracking. In the example
notebook, set:

.. code-block:: python

   BODY_ENGINE = "DLC"

CUDA optical flow is unavailable
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

GPU-accelerated Farneback optical flow requires an OpenCV installation
compiled with CUDA support.

You can check the number of CUDA-enabled devices detected by OpenCV.

.. code-block:: python

   import cv2
   print(cv2.cuda.getCudaEnabledDeviceCount())

If CUDA support is unavailable, select DIS optical flow, which runs
on the CPU.

The availability of GPU acceleration for pose estimation and optical
flow depends on their respective software installations.

Video preparation
-----------------

No input videos are found
~~~~~~~~~~~~~~~~~~~~~~~~~

Check the following.

- The selected folder contains the original recordings.
- File paths and extensions are correct.
- Any filename filters match the intended recordings.
- The video files can be opened by OpenCV.
- The filenames and folder paths do not contain terms reserved for
  processed videos, such as ``labeled``, ``_cropped`` or ``_flipped``.

When using the example notebook, check the paths specified in
``ROOT`` and ``SOURCE``.

The mouse faces the wrong direction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The supplied models expect the following image orientations.

- Face view with the nose pointing to the left.
- Body view with the nose pointing to the right.

RodeOFlow provides options for adjusting video orientation.

In the example notebook, specify the direction in which the mouse
faces in the original recording. The notebook prepares the appropriate
orientation automatically.

Inspect the prepared images before starting pose estimation.

Cropping removes important landmarks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Leave enough space around the animal to accommodate movement
throughout the recording.

For facial recordings, ensure that the nose, forehead, eye, mouth
and chin remain visible.

For body recordings, ensure that the relevant paws, body landmarks
and tail base remain visible.

Crop boundaries are specified in pixels in the following order.

.. code-block:: python

   crop_box = [top, bottom, left, right]

Use even crop widths and heights when saving MP4 videos.

Face and body recordings are misaligned
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Paired recordings must represent the same period of behaviour.

Check that:

- The selected starting times correspond to the same event.
- The frame rates stored in the files match the acquisition settings.
- Neither recording contains unexpected dropped frames.
- The camera clocks remain aligned throughout the recording.

Different camera frame rates can be accommodated when the recordings
share a reliable time reference.

Matching recording durations alone does not establish synchronisation.

Tracking and facial region placement
------------------------------------

Predicted landmarks are misplaced
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Inspect the tracking results at several time points, including periods
of movement.

Common causes include:

- Incorrect image orientation.
- Cropping that removes relevant landmarks.
- Poor illumination or insufficient contrast.
- Motion blur or low spatial resolution.
- Occlusion of the eye, paws or other landmarks.
- Camera views that differ substantially from the model training data.

A high tracking confidence score does not guarantee correct placement.
Visual inspection is recommended before proceeding.

For persistent tracking errors, consider adapting the tracking model
to your recording conditions.

Facial regions are misplaced
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Facial regions are positioned using reference landmarks called anchors.

Inspect the facial anchors and region outlines generated during
analysis. If an anchor is misplaced, provide its coordinates using
the ``manual_anchor`` argument of ``analyse_face()``.

For example:

.. code-block:: python

   manual_anchor = {
       "nosetip": [120, 310],
       "chin": [275, 415],
   }

Replace these example coordinates with the corresponding positions
in your own prepared image.

Only the specified anchors are adjusted. Other anchors are estimated
automatically.

After changing the anchors, repeat face analysis and inspect the
updated region outlines.

.. note::

   Manual anchor correction affects facial region placement.
   Individual pupil landmarks, eyelid trajectories and body landmarks
   are unaffected.

See the :doc:`tutorial` for a step-by-step example.

Pupil measurements contain gaps or sudden jumps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Inspect the original eye images and the tracked pupil landmarks.

Missing or unreliable measurements can occur during:

- Blinking.
- Partial occlusion of the pupil.
- Reflections on the eye.
- Rapid eye movements.
- Poor pupil contrast.

Compare the raw measurements with the processed traces.

Adjusting brightness or gamma in the example movie can improve the
visibility of the pupil for inspection. These display settings do
not change the extracted measurements.

Movement analysis
-----------------

No files are found for analysis
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The analysis functions expect the folder containing the pose
estimation results.

By default, this is the ``rodeoflow`` subfolder created alongside
the input videos.

.. code-block:: python

   from pathlib import Path
   from rodeoflow import analyse_face

   video_dir = Path("/path/to/videos")
   keypoint_dir = video_dir / "rodeoflow"

   analyse_face(keypoint_dir)

Check that pose estimation has completed successfully and that the
corresponding recording is still available.

No strides are detected
~~~~~~~~~~~~~~~~~~~~~~~

A recording may contain few or no accepted strides if the animal
is stationary or if paw tracking is unreliable.

Inspect:

- The original body recording.
- The tracked paw and reference landmarks.
- The relative horizontal paw trajectories.
- The detected liftoff and touchdown events.
- The ``processing_summary`` table.

Stride detection and quality-control parameters can be adjusted
using ``StrideConfig``.

Review the effect of any parameter changes against the original
recording before applying them to additional videos.

Frequency estimates contain gaps or appear stepwise
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RodeOFlow calculates spectral features in non-overlapping time windows.
The estimate for each window is assigned to all frames within that
window, resulting in a stepwise trace.

Windows with insufficient valid measurements or incomplete windows
at the end of the recording may contain missing values.

For a more detailed view of changes over time, the example notebook
demonstrates how to calculate spectrograms using overlapping windows.

Previous results are being reused
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RodeOFlow can reuse existing results when overwriting is disabled.

If you change the tracking model, video preparation or analysis
settings, make sure that the affected results are regenerated.

- Changes to video cropping or orientation require new tracking
  and movement analysis.
- Changes to the tracking model require new tracking and subsequent
  movement analysis.
- Changes to facial anchors require new face analysis.
- Changes to plotting settings generally require only the figures
  or movie to be regenerated.

Use a separate results folder if you want to preserve earlier results.

Example notebook and visualisation
----------------------------------

Interactive landmark selection does not work
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If the notebook reports that ``widget`` is not a recognised Matplotlib
backend, install the optional interactive plotting dependencies.

Run the following in a notebook cell.

.. code-block:: python

   %pip install ipympl ipywidgets

Restart the notebook kernel after installation.

Alternatively, disable interactive selection and read the coordinates
from the numbered image axes.

The movie cannot be exported
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The example notebook requires a working FFmpeg installation with
``libx264`` support to write the behavioural movie.

Errors such as ``BrokenPipeError`` or ``CalledProcessError`` may occur
when FFmpeg stops during video export.

Check the installed executable and available encoders.

.. code-block:: bash

   ffmpeg -version
   ffmpeg -encoders

If FFmpeg fails to start or reports missing shared libraries, install
the alternative executable supported by the example notebook.

.. code-block:: bash

   python -m pip install imageio-ffmpeg

Run the encoder check in the notebook again before exporting the movie.

Movie export is optional. You can continue analysing the extracted
measurements without FFmpeg.

The movie looks pixelated
~~~~~~~~~~~~~~~~~~~~~~~~~

Increase the export resolution using the ``DPI`` setting in the
example notebook.

Higher resolutions improve the appearance of text, traces and graphical
overlays. The detail visible in the original camera images remains
limited by the recording resolution.

Inspect the exported movie at its original display size.

Processing time and storage
---------------------------

Processing takes a long time
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Processing time depends on video duration, frame rate, image resolution,
tracking model and available hardware.

For an initial test, we recommend:

- Analysing a short recording of approximately 30 seconds.
- Cropping unnecessary background where appropriate.
- Disabling optional labelled videos.
- Testing movie export with a short interval and reduced resolution.

The first tracking run may take additional time while pretrained
model weights are downloaded.

Output files require too much disk space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Optional labelled videos and optical flow vector fields can require
substantial storage.

If these outputs are unnecessary, consider disabling:

- ``save_labeled_videos`` during pose estimation.
- ``save_vectorfields`` during face analysis.
- Optional movie export in the example notebook.

The framewise movement measurements remain available when optical
flow vector fields are not saved.

Reporting an issue
------------------

If a problem persists, please open an issue on the
`RodeOFlow GitHub repository <https://github.com/BarnstedtLab/RodeOFlow/issues>`_.

Where possible, include:

- Your operating system.
- The RodeOFlow version or Git commit.
- Your Python version and relevant package versions.
- The tracking and optical flow methods used.
- The command or notebook cell that produced the error.
- The complete error message.
- A short description of how to reproduce the problem.

A representative image or short example recording can also be helpful
if you have permission to share it.