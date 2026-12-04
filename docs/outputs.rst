Outputs
=======

RodeOFlow saves the results of pose estimation and movement analysis
separately. These files can be reopened for visualisation and further
analysis without repeating the tracking or optical flow calculations.

The available measurements depend on the camera view, tracking model
and analysis settings.

For a complete example of how to load, inspect and visualise these
measurements, see the :doc:`tutorial`.

Output files and folders
------------------------

By default, RodeOFlow creates a ``rodeoflow`` folder alongside the
video recordings.

The following files may be generated during processing.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Output
     - Description
   * - Pose estimation file
     - Framewise landmark coordinates and tracking confidence scores.
   * - Labelled video
     - Optional video showing the predicted landmarks.
   * - ``*_rodeoflow.h5``
     - Main analysis file containing the extracted behavioural measurements.
   * - Facial region image
     - Visualisation of the facial landmarks and regions used for optical flow.
   * - ``*_optical_flow_grid.npz``
     - Optional optical flow vector fields for further analysis and visualisation.

The example notebook organises these files within a separate results
folder for each recording.

.. code-block:: text

   results/
       recording_name/
           face/
               rodeoflow/
           body/
               rodeoflow/
           figures/
           videos/

Only the folders corresponding to the selected camera views are required.

Understanding HDF5 files
------------------------

RodeOFlow stores analysis results in HDF5 files ending in
``_rodeoflow.h5``. A single HDF5 file can contain several named tables.

The tables can be opened in Python using pandas.

.. code-block:: python

   import pandas as pd

   file = "path/to/recording_rodeoflow.h5"

   # List the available tables.
   with pd.HDFStore(file, mode="r") as store:
       print(store.keys())

Face analysis outputs
---------------------

``analyse_face()`` uses tracked facial landmarks and regional dense
optical flow to extract facial movements, pupil dynamics and rhythmic
movement features.

The main face analysis file contains the following tables.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Table
     - Description
   * - ``face``
     - Framewise facial movement and eye measurements.
   * - ``face_anchor``
     - Reference coordinates used to position facial regions.
   * - ``facemasks/nose``
     - Nose region mask.
   * - ``facemasks/whiskers``
     - Whiskerpad region mask.
   * - ``facemasks/mouth``
     - Mouth region mask.
   * - ``facemasks/cheek``
     - Cheek region mask.

Processing stages
~~~~~~~~~~~~~~~~~

The ``face`` table contains one row per frame. Its columns are grouped
by processing stage.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Stage
     - Description
   * - ``raw``
     - Measurements before the subsequent interpolation and smoothing steps.
   * - ``interpolated``
     - Measurements after interpolation of selected missing values.
   * - ``smooth``
     - Processed measurements with temporal smoothing applied to selected signals.
   * - ``zscore``
     - Standardised measurements expressed relative to the recording mean,
       together with event indicators such as blinks and saccades.

Use the original measurement units when comparing movement amplitudes,
distances or frequencies. Standardised traces are useful for comparing
the timing of signals with different units.

.. note::

   A negative z-score indicates a value below the recording mean.
   Its interpretation depends on the original measurement.

Regional facial movements
~~~~~~~~~~~~~~~~~~~~~~~~~~

Dense optical flow (DOF) estimates local image motion between successive
video frames. RodeOFlow summarises this motion within the nose,
whiskerpad, mouth and cheek regions.

When ``use_nmf_masks=True``, non-negative matrix factorisation (NMF)
is used to refine selected facial regions.

In the following column names, ``Region`` refers to ``Nose``,
``Whiskerpad``, ``Mouth`` or ``Cheek``.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Measurement
     - Description
   * - ``MotionEnergy_Region``
     - Regional changes in image intensity between frames.
   * - ``OFmag_Region``
     - Magnitude of regional optical flow.
   * - ``OFang_Region``
     - Direction of regional optical flow.
   * - ``Projection_Nose``
     - Signed nasal movement along the dominant movement axis.
   * - ``Projection_Whiskerpad``
     - Signed whiskerpad movement along the dominant movement axis.
   * - ``Chewing_Envelope``
     - Envelope of the processed mouth movement signal.
   * - ``Chew``
     - Detected peaks in the chewing-related signal.

The signed projection signals retain information about movement
direction and are particularly useful for investigating rhythmic
nasal and whiskerpad movements.

.. important::

   Nasal movement can provide information about respiratory rhythms.
   Its relationship to inhalation and exhalation should be established
   for the recording conditions of interest.

   Similarly, whiskerpad movement describes regional motion and does
   not provide the absolute angle of individual whiskers.

Eye and pupil measurements
~~~~~~~~~~~~~~~~~~~~~~~~~~

Eye measurements are derived from tracked pupil and eyelid landmarks.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Measurement
     - Description
   * - ``PupilX``
     - Horizontal position of the fitted pupil centre (pixels).
   * - ``PupilY``
     - Vertical position of the fitted pupil centre (pixels).
   * - ``PupilDiam``
     - Diameter of the fitted pupil circle (pixels).
   * - ``PupilMotion``
     - Frame-to-frame displacement of the pupil centre (pixels).
   * - ``EyeLidDist``
     - Distance between the tracked eyelid landmarks (pixels).
   * - ``PupilSpeed_px_s``
     - Two-dimensional pupil speed (pixels per second).
   * - ``PupilSpeed_EyeOpeningPerSec``
     - Pupil speed normalised by a recording-specific eye-opening reference.
   * - ``EyeBlink``
     - Indicator of reduced eyelid separation consistent with blinking.
   * - ``Saccades``
     - Indicator of detected rapid pupil movements.

The pupil speed measurements are available in the ``smooth`` table
group. Blink and saccade indicators are available in ``zscore``.

Normalising pupil speed by eye opening helps account for differences
in image scale between recordings.

.. note::

   Earlier versions of RodeOFlow may have stored the pupil radius under
   ``PupilDiam``. Check the software version when working with older
   analysis files. The current implementation stores the diameter.


.. video:: https://umg.files.academiccloud.de/s/m69N9Dc7icMg7qd/download
   :width: 100%
   :autoplay:
   :loop:
   :muted:

Rhythmic movement features
~~~~~~~~~~~~~~~~~~~~~~~~~~

RodeOFlow estimates the dominant frequency and spectral centroid of
the nasal and whiskerpad projection signals.

.. list-table::
   :header-rows: 1
   :widths: 48 32 20

   * - Measurement
     - Description
     - Frequency range
   * - ``Nose_DominantFrequency_Hz``
     - Strongest spectral peak
     - 2–15 Hz
   * - ``Nose_SpectralCentroid_Hz``
     - Power-weighted mean frequency
     - 2–15 Hz
   * - ``Whiskerpad_DominantFrequency_Hz``
     - Strongest spectral peak
     - 2–29 Hz
   * - ``Whiskerpad_SpectralCentroid_Hz``
     - Power-weighted mean frequency
     - 2–29 Hz

These measurements are calculated in non-overlapping 3-second windows.
The estimate for each window is assigned to the corresponding frames.

Windows containing more than 20% missing values are skipped.
Incomplete windows at the end of the recording do not receive an estimate.

The dominant frequency is useful when a single rhythm predominates.
The spectral centroid provides a complementary measure when power is
distributed across several frequencies.

The frequencies that can be resolved depend on the recording frame rate.

.. tip::

   The example notebook also demonstrates how to calculate time-resolved
   spectrograms and normalised power spectral densities.

Facial anchors and region masks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``face_anchor`` table contains the reference coordinates used
to position the facial regions.

The main facial anchors are:

- ``nosetip``
- ``forehead``
- ``mouthtip``
- ``chin``
- ``tearduct``
- ``eyelid2``

Coordinates are expressed in pixels in the image used for analysis.
The origin is at the upper left, with x increasing towards the right
and y increasing downwards.

The saved masks identify the pixels included in each facial region.
Inspect these masks to verify that the intended regions are covered.

If an automatically identified anchor is misplaced, it can be adjusted
using the ``manual_anchor`` argument of ``analyse_face()``.

See the :doc:`tutorial` for an example.

Optical flow vector fields
~~~~~~~~~~~~~~~~~~~~~~~~~~

Setting ``save_vectorfields=True`` in ``analyse_face()`` saves the
optical flow vector fields in a separate compressed NumPy file.

These fields can be used to visualise the direction and magnitude
of local image motion, as illustrated in the example notebook.

Saving vector fields can substantially increase storage requirements
for long recordings.

.. video:: https://umg.files.academiccloud.de/s/FBmJdbADzgmsNmw/download
   :width: 100%
   :autoplay:
   :loop:
   :muted:

Body analysis outputs
---------------------

``analyse_body()`` extracts framewise body movements and identifies
individual locomotor strides.

The body analysis file contains three main tables.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Table
     - Description
   * - ``body``
     - Framewise body movement and kinematic measurements.
   * - ``stride_cycles``
     - Measurements for individual detected stride cycles.
   * - ``processing_summary``
     - Summary of stride detection and quality control for each limb.

Framewise body measurements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``body`` table contains one row per video frame.

Available measurements include paw trajectories, joint angles,
tail movements and other body movement features.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Measurement
     - Description
   * - ``ForePaw_XRel_px``
     - Relative horizontal forepaw position (pixels).
   * - ``HindPaw_XRel_px``
     - Relative horizontal hindpaw position (pixels).
   * - ``ForePaw_InternalAngle_deg``
     - Internal angle formed by the tracked forelimb landmarks (degrees).
   * - ``HindPaw_InternalAngle_deg``
     - Internal angle formed by the tracked hindlimb landmarks (degrees).
   * - ``ForePaw_Flexion_deg``
     - Derived forelimb flexion angle (degrees).
   * - ``HindPaw_Flexion_deg``
     - Derived hindlimb flexion angle (degrees).
   * - ``Tailroot_Level``
     - Standardised vertical tail-base position, with upward movement positive.

By default, the horizontal positions of both paws are measured relative
to the tail-base landmark (``tail1``).

The reference landmark and direction convention can be adjusted using
``reference_marker`` and ``x_direction`` in ``StrideConfig``.

Individual stride measurements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``stride_cycles`` table contains one row per saved stride cycle.

A stride extends from one liftoff of a paw to the next liftoff of the
same paw. Touchdown separates the swing and stance phases.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Measurement
     - Description
   * - ``limb``
     - Forepaw (``fore``) or hindpaw (``hind``).
   * - ``liftoff_frame``
     - Frame at which the paw begins its swing.
   * - ``touchdown_frame``
     - Estimated frame of paw touchdown.
   * - ``next_liftoff_frame``
     - Frame of the next liftoff of the same paw.
   * - ``liftoff_time_s``
     - Liftoff time (seconds).
   * - ``touchdown_time_s``
     - Touchdown time (seconds).
   * - ``next_liftoff_time_s``
     - Time of the next liftoff (seconds).
   * - ``stride_duration_s``
     - Time between consecutive liftoffs of the same paw.
   * - ``stride_frequency_hz``
     - Stride frequency, calculated as the reciprocal of stride duration.
   * - ``swing_duration_s``
     - Time from liftoff to touchdown.
   * - ``stance_duration_s``
     - Time from touchdown to the next liftoff.
   * - ``duty_factor``
     - Fraction of the stride spent in stance.
   * - ``analysis_stride``
     - Indicator of whether the stride meets the analysis criteria.

Additional measurements and quality-control information may also be
available in the table.

.. important::

   For analyses of accepted locomotor strides, select rows where
   ``analysis_stride`` is true. The number of saved stride rows may
   differ from the number of accepted strides.

Processing summary
~~~~~~~~~~~~~~~~~~

The ``processing_summary`` table provides an overview of stride
detection for each limb.

It includes:

- Recording frame rate.
- Number of candidate stride cycles.
- Number of cycles passing quality control.
- Number of internal trough rejections.
- Number of saved stride rows.
- Number of strides retained for analysis.

A recording with little or no locomotion may contain few or no accepted
strides. Inspect the original video and tracked paw trajectories when
interpreting these results.

Loading results in Python
-------------------------

Face measurements
~~~~~~~~~~~~~~~~~

.. code-block:: python

   import pandas as pd

   face_file = "path/to/face_recording_rodeoflow.h5"

   # Load the framewise measurements and facial anchors.
   face = pd.read_hdf(face_file, key="face")
   anchors = pd.read_hdf(face_file, key="face_anchor")

   # Extract selected movement and eye measurements.
   nose = face["zscore"]["Projection_Nose"]
   whiskerpad = face["zscore"]["Projection_Whiskerpad"]
   pupil_diameter = face["smooth"]["PupilDiam"]
   blinks = face["zscore"]["EyeBlink"]
   saccades = face["zscore"]["Saccades"]

   # Inspect the available measurements.
   print(face.columns.tolist())

Facial region masks
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   regions = ["nose", "whiskers", "mouth", "cheek"]

   masks = {
       region: pd.read_hdf(face_file, key=f"facemasks/{region}").to_numpy()
       for region in regions
   }

   print(masks["nose"].shape)

Body and stride measurements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import pandas as pd

   body_file = "path/to/body_recording_rodeoflow.h5"

   # Load framewise measurements and stride results.
   body = pd.read_hdf(body_file, key="body")
   strides = pd.read_hdf(body_file, key="stride_cycles")
   summary = pd.read_hdf(body_file, key="processing_summary")

   # Select accepted strides.
   accepted = strides.loc[strides["analysis_stride"] == True].copy()

   # Extract relative paw positions.
   forepaw = body["ForePaw_XRel_px"]
   hindpaw = body["HindPaw_XRel_px"]

   # Inspect the processing summary.
   print(summary)

   # Calculate median stride measurements for each limb.
   measurements = ["stride_frequency_hz", "stride_duration_s",
                   "swing_duration_s", "stance_duration_s"]
   print(accepted.groupby("limb")[measurements].median())

Interpreting the results
------------------------

When analysing RodeOFlow measurements, consider the following.

- **Tracking quality.** Inspect the predicted landmarks and facial
  regions before interpreting the extracted signals.
- **Missing measurements.** Missing values can occur when landmarks
  are obscured or tracking confidence is insufficient.
- **Temporal processing.** Interpolation, smoothing and filtering
  can affect the interpretation of movement timing.
- **Spatial calibration.** Pixel measurements require calibration
  before conversion to physical distances.
- **Synchronisation.** Analyses combining face and body measurements
  require appropriately synchronised recordings.
- **Recording frame rate.** The temporal resolution limits the
  movements and frequencies that can be resolved.

See the :doc:`tutorial` for examples of visualising these measurements
and exploring coordination between behaviours.