API reference
=============

RodeOFlow provides four main functions for pose estimation and
behavioural analysis.

- ``pose_face()`` — Track facial and eye landmarks.
- ``pose_body()`` — Track body and limb landmarks.
- ``analyse_face()`` — Extract facial movements and eye measurements.
- ``analyse_body()`` — Extract body movements and locomotor parameters.

These functions can be imported directly from RodeOFlow.

.. code-block:: python

   from rodeoflow import pose_face, pose_body, analyse_face, analyse_body

For practical examples, see the :doc:`quickstart` and :doc:`tutorial`.


Pose estimation
---------------

Facial landmark tracking
^^^^^^^^^^^^^^^^^^^^^^^^

.. py:function:: pose_face(video_dir, models_dir=None, keypoint_engine_face='DLC', filetype_face='mp4', crop_box_face=None, face_facing='left', keypoint_model_weights_face=None, overwrite=False, save_labeled_videos=True, face_videokey=None)

   Track facial landmarks, including the nose, forehead, mouth,
   chin, eye and pupil boundary.

   :param video_dir: Directory containing the face recordings.
   :param models_dir: Directory containing the pretrained models.
      Leave as ``None`` to use the default model directory.
   :param keypoint_engine_face: Facial landmark tracking engine.
      Currently supports DeepLabCut (``'DLC'``).
   :param filetype_face: Video file extension, without the leading
      full stop. Default is ``'mp4'``.
   :param crop_box_face: Optional cropping boundaries in pixels,
      specified as ``[top, bottom, left, right]``.
      Leave as ``None`` to retain the full image.
   :param face_facing: Direction in which the mouse faces in the
      input recording. Use ``'left'`` or ``'right'``.
      Right-facing recordings are flipped horizontally.
   :param keypoint_model_weights_face: Optional model weights argument.
      Leave as ``None`` when using the supplied pretrained model.
   :param overwrite: Repeat tracking for recordings with existing
      predictions. Default is ``False``.
   :param save_labeled_videos: Save videos showing the predicted
      landmarks. Default is ``True``.
   :param face_videokey: Optional text used to select recordings
      whose filenames contain the specified string.
      Leave as ``None`` to process all matching recordings.


Body landmark tracking
^^^^^^^^^^^^^^^^^^^^^^

.. py:function:: pose_body(video_dir, models_dir=None, keypoint_engine_body='LP', filetype_body='mp4', crop_box_body=None, body_facing='right', keypoint_model_weights_body=None, overwrite=False, save_labeled_videos=True, body_videokey=None)

   Track body landmarks, including the paws, limbs, back and tail.

   :param video_dir: Directory containing the body recordings.
   :param models_dir: Directory containing the pretrained models.
      Leave as ``None`` to use the default model directory.
   :param keypoint_engine_body: Body landmark tracking engine.
      Choose Lightning Pose (``'LP'``) or DeepLabCut (``'DLC'``).
      Default is ``'LP'``.
   :param filetype_body: Video file extension, without the leading
      full stop. Default is ``'mp4'``.
   :param crop_box_body: Optional cropping boundaries in pixels,
      specified as ``[top, bottom, left, right]``.
      Leave as ``None`` to retain the full image.
   :param body_facing: Direction in which the mouse faces in the
      input recording. Use ``'left'`` or ``'right'``.
      Left-facing recordings are flipped horizontally.
   :param keypoint_model_weights_body: Optional model weights argument.
      Leave as ``None`` when using the supplied pretrained model.
   :param overwrite: Repeat tracking for recordings with existing
      predictions. Default is ``False``.
   :param save_labeled_videos: Save videos showing the predicted
      landmarks. Default is ``True``.
   :param body_videokey: Optional text used to select recordings
      whose filenames contain the specified string.
      Leave as ``None`` to process all matching recordings.

.. note::

   Lightning Pose inference is currently supported on Linux.
   For macOS and Windows, use DeepLabCut for body tracking where
   available.


Cropping and image coordinates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Image coordinates are expressed in pixels, with the origin at the
upper-left corner of the image.

- The horizontal coordinate (x) increases towards the right.
- The vertical coordinate (y) increases downwards.

Cropping boundaries follow the order
``[top, bottom, left, right]``.

For example, ``[20, 500, 40, 740]`` selects rows 20–499 and
columns 40–739 of the original image.

When both cropping and horizontal flipping are requested,
cropping is applied first.


Movement analysis
-----------------

Facial movement analysis
^^^^^^^^^^^^^^^^^^^^^^^^^

.. py:function:: analyse_face(keypoint_dir, overwrite=False, opticalflow_engine='DIS', use_nmf_masks=True, save_vectorfields=False, downsampling_factor=1, manual_anchor=None)

   Extract facial movement signals and eye measurements from
   tracked landmarks and their corresponding video recordings.

   :param keypoint_dir: Directory containing the facial landmark
      predictions generated by ``pose_face()``.
   :param overwrite: Repeat the analysis for recordings with
      existing results. Default is ``False``.
   :param opticalflow_engine: Algorithm used to calculate dense
      optical flow. Choose ``'DIS'`` for CPU-based processing or
      ``'FB'`` for GPU-accelerated Farnebäck optical flow.
      Default is ``'DIS'``.
   :param use_nmf_masks: Use non-negative matrix factorisation
      (NMF) to refine the nasal and whiskerpad regions.
      Default is ``True``.
   :param save_vectorfields: Save optical flow vector fields for
      subsequent visualisation. Default is ``False``.
   :param downsampling_factor: Spatial downsampling factor applied
      during optical flow calculation. Use ``1`` for the original
      spatial resolution or a positive even integer to reduce the
      resolution. Default is ``1``.
   :param manual_anchor: Optional dictionary specifying facial
      anchor positions in pixels. Unspecified anchors retain their
      automatically determined positions. Default is ``None``.

.. note::

   The Farnebäck optical flow implementation requires an NVIDIA GPU
   and an OpenCV installation with CUDA support. See
   :doc:`installation` for further information.

.. note::

   Saving optical flow vector fields can substantially increase
   storage requirements for long recordings.


Manually specifying facial anchors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

RodeOFlow uses six facial anchor points to determine the initial
placement of facial regions.

By default, anchor positions are estimated from the tracked facial
landmarks. Individual anchor positions can be supplied manually
when automatic placement is inaccurate.

.. list-table:: Available facial anchors
   :header-rows: 1
   :widths: 30 70

   * - Anchor name
     - Anatomical location
   * - ``nosetip``
     - Tip of the nose.
   * - ``forehead``
     - Forehead landmark.
   * - ``mouthtip``
     - Anterior tip of the mouth.
   * - ``chin``
     - Chin below the mouth.
   * - ``tearduct``
     - Inner corner of the eye, closest to the nose.
   * - ``eyelid2``
     - Lower eyelid. The alternative name ``eyelid_bottom``
       is also accepted.

Specify each manual anchor as an ``(x, y)`` coordinate pair.

.. code-block:: python

   from pathlib import Path
   from rodeoflow import analyse_face

   manual_anchor = {
       "nosetip": (39, 342),
       "mouthtip": (282, 499),
   }

   analyse_face(
       keypoint_dir=Path("/path/to/recordings/face/rodeoflow"),
       manual_anchor=manual_anchor,
       overwrite=True,
   )

.. important::

   The coordinates above are illustrative. Determine the appropriate
   coordinates for your own recording after any cropping or flipping.

   Manual anchors affect facial region placement. Frame-by-frame
   landmark predictions are preserved.

   The same manual anchor settings are applied to all recordings
   processed in a single function call.


Spatial downsampling
^^^^^^^^^^^^^^^^^^^^

The ``downsampling_factor`` parameter controls the spatial resolution
used for optical flow calculation.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Value
     - Effect
   * - ``1``
     - Use the original image resolution.
   * - ``2``
     - Reduce image width and height by a factor of two.
   * - ``4``
     - Reduce image width and height by a factor of four.

Spatial downsampling can reduce computational demands. However,
lower image resolution may affect sensitivity to small movements.

The video frame rate is preserved.


Body movement analysis
^^^^^^^^^^^^^^^^^^^^^^^

.. py:function:: analyse_body(keypoint_dir, overwrite=False, stride_cfg=None)

   Extract frame-by-frame body movements, paw trajectories,
   joint angles and stride-cycle measurements from tracked
   body landmarks.

   :param keypoint_dir: Directory containing the body landmark
      predictions generated by ``pose_body()``.
   :param overwrite: Repeat the analysis for recordings with
      existing results. Default is ``False``.
   :param stride_cfg: Optional ``StrideConfig`` object specifying
      parameters for body movement processing and stride detection.
      Leave as ``None`` to use the default settings.


Configuring stride analysis
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``StrideConfig`` class allows users to adjust tracking confidence
thresholds, temporal smoothing and stride detection criteria.

The following table summarises selected parameters.

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Parameter
     - Default
     - Description
   * - ``body_conf_thresh``
     - 0.7
     - Confidence threshold for body landmarks.
   * - ``smoothing_sec``
     - 0.08
     - Temporal smoothing setting in seconds.
   * - ``interpolation_sec``
     - 0.10
     - Interpolation setting in seconds.
   * - ``min_stride_sec``
     - 0.12
     - Minimum stride duration in seconds.
   * - ``max_stride_sec``
     - 1.50
     - Maximum stride duration in seconds.
   * - ``min_prominence_px``
     - 8.0
     - Minimum peak prominence in pixels.
   * - ``min_excursion_px``
     - 15.0
     - Minimum paw excursion in pixels.
   * - ``min_tracking_fraction``
     - 0.90
     - Minimum fraction of valid tracking samples.
   * - ``min_angle_tracking_fraction``
     - 0.70
     - Minimum fraction of valid tracking samples for angle measurements.
   * - ``bout_gap_sec``
     - 2.0
     - Gap duration used to separate locomotor bouts.
   * - ``min_cycles_per_bout``
     - 3
     - Minimum number of cycles per locomotor bout.

For example, to adjust the permitted stride duration range:

.. code-block:: python

   from pathlib import Path
   from rodeoflow import analyse_body
   from rodeoflow.body_processing import StrideConfig

   stride_cfg = StrideConfig(
       min_stride_sec=0.15,
       max_stride_sec=1.0,
   )

   analyse_body(
       keypoint_dir=Path("/path/to/recordings/body/rodeoflow"),
       stride_cfg=stride_cfg,
       overwrite=True,
   )

Adjust these parameters according to the recording characteristics
and experimental requirements. Spatial thresholds expressed in pixels
may require adjustment when camera resolution or magnification changes.


Saved results
-------------

The pose estimation functions save landmark predictions in a
``rodeoflow`` subdirectory of the input video directory.

The analysis functions save behavioural measurements to HDF5 files
with the suffix ``_rodeoflow.h5``.

See :doc:`outputs` for the organisation, interpretation and loading
of the saved measurements.