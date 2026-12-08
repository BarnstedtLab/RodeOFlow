Citing RodeOFlow
================

If you use RodeOFlow in your research, please acknowledge the software
and cite the accompanying publication when available.

If you use RodeOFlow in your research, please cite the bioRxiv preprint.

RodeOFlow preprint
------------------

*RodeOFlow: integrated behavioural tracking of face and body in
head-fixed rodents using optical flow.* bioRxiv (2026).
`10.64898/2026.12.04.770214 <https://doi.org/10.64898/2026.12.04.770214>`_

.. image:: ../img/qr_biorxiv.png
   :alt: QR code for the RodeOFlow preprint
   :width: 120px
   :target: https://doi.org/10.64898/2026.12.04.770214

Software citation
-----------------

To support reproducibility, please report the version of RodeOFlow
used for your analysis.

`RodeOFlow on GitHub <https://github.com/BarnstedtLab/RodeOFlow>`_

Where possible, include the release version or Git commit identifier.

If you installed RodeOFlow from a local Git repository, you can
retrieve the current commit identifier from the repository folder.

.. code-block:: bash

   git rev-parse HEAD

Related software
----------------

RodeOFlow builds on several open-source software packages.

Depending on the methods used in your analysis, please also consider
citing the relevant publications associated with:

- `DeepLabCut <https://github.com/DeepLabCut/DeepLabCut>`_
  for markerless pose estimation.
- `Lightning Pose <https://github.com/paninski-lab/lightning-pose>`_
  for pose estimation.
- `OpenCV <https://opencv.org/>`_
  for video processing and dense optical flow.

Please refer to the respective projects for their recommended citations.

Reporting analysis methods
--------------------------

To facilitate reproducibility, we recommend reporting the following
information where applicable:

- RodeOFlow version or Git commit.
- Camera views, recording resolution and frame rate.
- Pose estimation method and tracking model.
- Video preprocessing, including cropping and orientation.
- Optical flow method and spatial downsampling.
- Facial region definition and any manual anchor adjustments.
- Signal processing and frequency ranges.
- Stride detection and quality-control criteria.
- Any changes to the default analysis parameters.

Further information about the available methods and parameters is
provided in the :doc:`api` and :doc:`outputs`.