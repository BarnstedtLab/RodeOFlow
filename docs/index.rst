RodeOFlow documentation
=======================

RodeOFlow is an open-source Python toolbox for quantifying facial and
body movements in head-fixed rodents from video recordings.

It combines pretrained pose estimation models, region-specific dense
optical flow and kinematic analysis to extract behavioural measurements
and investigate their coordination over time.

`Read the bioRxiv preprint <https://doi.org/10.64898/2026.12.04.770214>`_
· :doc:`Citing RodeOFlow <citing>`

.. video:: https://umg.files.academiccloud.de/s/EnGSDdzMJMRAMJS/download
   :width: 100%
   :autoplay:
   :loop:
   :muted:


Getting started
---------------

New to RodeOFlow?

1. Follow the :doc:`installation` instructions.
2. Work through the :doc:`tutorial` using the supplied example recordings.
3. Explore the extracted measurements in :doc:`outputs`.

For a concise introduction to the main Python functions, see the
:doc:`quickstart`.

The source code is available on
`GitHub <https://github.com/BarnstedtLab/RodeOFlow>`_.


What can RodeOFlow measure?
---------------------------

**Facial movements**

- Respiration-related nasal movements
- Whiskerpad movements
- Mouth and cheek movements
- Pupil diameter and position
- Eyelid movements, blinks and saccades

**Body movements**

- Paw trajectories and joint angles
- Tail movements
- Paw liftoff and touchdown
- Stride frequency and duration
- Swing and stance durations

Synchronised face and body recordings can additionally be used to
investigate the temporal coordination between facial movements and
locomotion.


.. toctree::
   :maxdepth: 2
   :caption: Getting started
   :hidden:

   installation
   tutorial
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: Reference
   :hidden:

   outputs
   api
   troubleshooting
   citing