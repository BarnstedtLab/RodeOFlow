Example walkthrough
===================

This tutorial provides a step-by-step introduction to RodeOFlow using
30 seconds of synchronised face and body recordings from a head-fixed
mouse.

The accompanying Jupyter notebook guides you through the complete
analysis pipeline, from the original video recordings to extracted
behavioural measurements and visualisations.

The notebook is preconfigured for the supplied example recordings
and can also be adapted to your own data.

`View the demonstration notebook on GitHub <https://github.com/BarnstedtLab/RodeOFlow/blob/dev/demos/rodeoflow_demo_complete_runthrough.ipynb>`_


What you will learn
-------------------

The tutorial demonstrates how to:

- Prepare video recordings, including trimming, cropping and adjusting
  camera orientation.
- Track facial and body landmarks using pretrained models.
- Inspect tracking results and manually adjust facial anchor points.
- Extract facial movements using regional dense optical flow.
- Measure pupil diameter, eye position and eyelid movements.
- Extract paw trajectories and locomotor parameters.
- Access and visualise the resulting behavioural measurements.
- Generate a behavioural movie with synchronised video and movement traces.


Before you begin
----------------

Follow the :doc:`installation` instructions to install RodeOFlow.

Activate your RodeOFlow environment:

.. code-block:: bash

   conda activate rodeoflow

If JupyterLab is not already installed, run:

.. code-block:: bash

   python -m pip install jupyterlab ipykernel

.. note::

   The example notebook uses DeepLabCut for facial tracking and
   Lightning Pose for body tracking by default.

   On macOS or Windows, select the DeepLabCut body model where
   supported by your installation.

   Exporting the behavioural movie requires FFmpeg with H.264
   encoding support.


Download the example data
-------------------------

The demonstration notebook and example recordings are included
in the ``demos`` directory of the RodeOFlow repository.

You can either download the
`repository as a ZIP archive <https://github.com/BarnstedtLab/RodeOFlow/archive/refs/heads/dev.zip>`_
and extract it, or clone the repository using Git:

.. code-block:: bash

   git clone --branch dev https://github.com/BarnstedtLab/RodeOFlow.git

If you have already cloned the repository, navigate to the
``demos`` directory.

Keep the following folder structure so that the notebook can
locate the example recordings automatically.

.. code-block:: text

   demos/
   ├── rodeoflow_demo_complete_runthrough.ipynb
   └── demo_sample_videos/
       ├── face/
       │   └── face_demo.mp4
       └── body/
           └── body_demo.mp4


Run the notebook
----------------

Open a terminal in the ``demos`` directory and launch JupyterLab:

.. code-block:: bash

   conda activate rodeoflow
   jupyter lab

Open ``rodeoflow_demo_complete_runthrough.ipynb`` and select
the Python kernel associated with your RodeOFlow installation.

If you are new to Jupyter:

1. Select the first code cell.
2. Press **Shift + Enter** to execute it.
3. Wait for the cell to finish before continuing.
4. Follow the instructions and inspect the results at each step.

The default settings are configured for the supplied recordings.

.. note::

   The first run may require an internet connection to download
   pretrained model weights. Processing time depends on your
   hardware and the selected tracking and analysis settings.


Navigating the tutorial
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Sections
     - Description
   * - 1–3
     - Set up the environment, select recordings and prepare videos.
   * - 4–6
     - Track landmarks, inspect predictions and extract behavioural measurements.
   * - 7–8
     - Explore the analysis outputs and visualise movement traces.
   * - 9–10
     - Preview and export a behavioural movie.
   * - 11
     - Explore optional examples of downstream behavioural analyses.



Exploring behavioural dynamics
------------------------------

The notebook includes optional examples inspired by analyses
presented in the accompanying manuscript.

These examples illustrate how RodeOFlow measurements can be used
to investigate:

- Frequency dynamics of nasal and whiskerpad movements.
- Coordination between nasal and whiskerpad rhythms.
- Stride frequency, swing duration and stance duration.
- Forepaw and hindpaw trajectories across locomotor cycles.
- Facial movements aligned to paw liftoff and touchdown.
- Phase relationships between facial and locomotor rhythms.

The examples focus on individual recordings and can be extended
to comparisons across recordings, animals or experimental conditions.


Using your own recordings
--------------------------

To analyse your own data, replace the example video paths in
section 2 of the notebook.

The tutorial supports:

- Face recordings alone.
- Body recordings alone.
- Synchronised face and body recordings.

For longer recordings, we recommend starting with a short segment
of approximately 30 seconds containing visible movement. The notebook
can extract this segment automatically using OpenCV.

Check the camera orientation, landmark predictions and facial region
placement before processing the full recording.

.. important::

   When combining face and body recordings, ensure that both videos
   are temporally aligned. This is particularly important when
   investigating coordination between behavioural rhythms.


Further information
-------------------

- :doc:`quickstart` — Basic Python calls for facial and body analysis.
- :doc:`outputs` — Saved measurements, file structure and data interpretation.
- :doc:`api` — Available functions and analysis parameters.
- :doc:`troubleshooting` — Solutions to common problems.