Quickstart
==========

This page introduces the main RodeOFlow functions for analysing facial
and body movements from video recordings.

For a complete, step-by-step demonstration with example recordings and
visualisations, see the :doc:`tutorial`.

Before continuing, follow the :doc:`installation` instructions.


Analysis workflow
-----------------

RodeOFlow uses two processing steps for each camera view.

1. **Pose estimation** detects anatomical landmarks in each video frame.
2. **Movement analysis** uses the tracked landmarks and video recordings
   to extract behavioural measurements.

Face and body recordings can be processed independently.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - Description
   * - ``pose_face()``
     - Track facial, pupil and eyelid landmarks.
   * - ``analyse_face()``
     - Extract regional facial movements and eye measurements.
   * - ``pose_body()``
     - Track body and limb landmarks.
   * - ``analyse_body()``
     - Extract body movements and locomotor parameters.


Prepare your recordings
-----------------------

Place your original, unlabelled videos in separate directories for
each camera view.

For example:

.. code-block:: text

   recordings/
   ├── face/
   │   ├── recording_01.mp4
   │   └── recording_02.mp4
   └── body/
       ├── recording_01.mp4
       └── recording_02.mp4

RodeOFlow can process multiple recordings within the same directory.
The default video format is MP4.

The pretrained models expect a left-facing mouse in the face view
and a right-facing mouse in the body view. Alternative orientations
can be specified when calling the pose estimation functions.


Face analysis
-------------

Track facial landmarks and extract facial movement measurements.

.. code-block:: python

   from pathlib import Path
   from rodeoflow import pose_face, analyse_face

   # Select the directory containing face recordings.
   video_dir = Path("/path/to/recordings/face")
   keypoint_dir = video_dir / "rodeoflow"

   # Track facial landmarks.
   pose_face(video_dir)

   # Extract facial movements and eye measurements.
   analyse_face(keypoint_dir)

By default, facial landmarks are tracked using DeepLabCut. RodeOFlow
uses these landmarks to define facial regions and calculates regional
dense optical flow using the DIS algorithm.


Body analysis
-------------

Track body landmarks and extract locomotor measurements.

.. code-block:: python

   from pathlib import Path
   from rodeoflow import pose_body, analyse_body

   # Select the directory containing body recordings.
   video_dir = Path("/path/to/recordings/body")
   keypoint_dir = video_dir / "rodeoflow"

   # Track body landmarks.
   pose_body(video_dir)

   # Extract body movements and stride measurements.
   analyse_body(keypoint_dir)

By default, body landmarks are tracked using Lightning Pose.

To use DeepLabCut for body tracking instead, run:

.. code-block:: python

   pose_body(video_dir, keypoint_engine_body="DLC")


Common analysis options
-----------------------

Camera orientation and cropping
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Specify the direction in which the mouse faces in the original
recording. RodeOFlow can horizontally flip the video to match the
orientation expected by the pretrained model.

You can also specify a crop region to remove irrelevant parts of
the image.

.. code-block:: python

   pose_face(
       video_dir=Path("/path/to/recordings/face"),
       face_facing="right",
       crop_box_face=[20, 500, 40, 740],
   )

   pose_body(
       video_dir=Path("/path/to/recordings/body"),
       body_facing="left",
       crop_box_body=None,
   )

The crop coordinates above are illustrative and should be adjusted
to match your recordings. Leave the corresponding crop argument
as ``None`` to retain the full image.


Saving labelled tracking videos
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default, the pose estimation functions save videos with the
predicted landmarks overlaid on the original frames.

To disable labelled video generation:

.. code-block:: python

   pose_face(
       video_dir=Path("/path/to/recordings/face"),
       save_labeled_videos=False,
   )


Adjusting facial anchor points
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

RodeOFlow automatically determines reference positions for placing
facial regions using the tracked landmarks.

If an automatically determined anchor is misplaced, its position
can be specified manually using pixel coordinates.

.. code-block:: python

   manual_anchor = {
       "nosetip": (39, 342),
       "mouthtip": (282, 499),
   }

   analyse_face(
       keypoint_dir=Path("/path/to/recordings/face/rodeoflow"),
       manual_anchor=manual_anchor,
       overwrite=True,
   )

Each coordinate pair represents the horizontal and vertical image
positions, respectively. Unspecified anchors retain their
automatically determined positions.

.. important::

   The example coordinates are specific to an individual recording.
   When using cropping or horizontal flipping, determine the coordinates
   from the prepared image.

   Manual anchor positions are applied to the recordings processed
   by the analysis call. If recordings require different corrections,
   process them separately.

See the :doc:`tutorial` for an example of inspecting and manually
adjusting facial anchor points.


Saving optical flow vector fields
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To retain optical flow vector fields for subsequent visualisation,
enable ``save_vectorfields`` during facial analysis.

.. code-block:: python

   analyse_face(
       keypoint_dir=Path("/path/to/recordings/face/rodeoflow"),
       save_vectorfields=True,
   )

These vector fields can be used to visualise the direction and
magnitude of local facial movements, as illustrated in the
demonstration notebook.

Saving vector fields increases storage requirements, particularly
for long recordings.


Repeating an analysis
^^^^^^^^^^^^^^^^^^^^^

By default, RodeOFlow skips files for which corresponding results
already exist.

To repeat an analysis with modified settings, set ``overwrite=True``.

.. code-block:: python

   analyse_face(
       keypoint_dir=Path("/path/to/recordings/face/rodeoflow"),
       overwrite=True,
   )

.. warning::

   Enabling overwrite replaces existing results. Use a separate
   working directory if you wish to preserve previous versions.


Accessing the results
---------------------

RodeOFlow saves tracking predictions and analysis results in a
``rodeoflow`` subdirectory within each video directory.

Analysis files have the suffix ``_rodeoflow.h5`` and contain named
data tables that can be opened using pandas.

The following example loads the facial measurements from one
recording.

.. code-block:: python

   import pandas as pd
   from pathlib import Path

   # Replace the path with your facial analysis file.
   result_file = Path("/path/to/recording_rodeoflow.h5")

   # Load the facial measurements.
   face = pd.read_hdf(result_file, key="face")

   # Inspect the first five frames.
   print(face.head())

   # Extract individual movement signals.
   nose = face["zscore"]["Projection_Nose"]
   whiskerpad = face["zscore"]["Projection_Whiskerpad"]
   pupil_diameter = face["smooth"]["PupilDiam"]

Body measurements and individual stride measurements can be
accessed in a similar way.

.. code-block:: python

   # Replace the path with your body analysis file.
   result_file = Path("/path/to/recording_rodeoflow.h5")

   # Load frame-by-frame body measurements.
   body = pd.read_hdf(result_file, key="body")

   # Load individual stride measurements.
   strides = pd.read_hdf(result_file, key="stride_cycles")

   # Select strides that passed the analysis criteria.
   accepted_strides = strides.loc[strides["analysis_stride"].eq(True)]

   print(accepted_strides.head())


Further information
-------------------

- :doc:`tutorial` — Complete analysis and visualisation examples.
- :doc:`outputs` — Output files, measurements and units.
- :doc:`api` — Function arguments and default settings.
- :doc:`troubleshooting` — Common problems and suggested solutions.