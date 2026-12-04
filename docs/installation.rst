Installation
============

RodeOFlow can be installed on Linux, macOS and Windows using Conda.
For most users, we recommend using one of the installation scripts provided below.

Once installed, you can follow the :doc:`tutorial` to analyse the supplied
example recordings or your own videos.

Requirements
------------

Before installing RodeOFlow, make sure the following are available on your system:

- `Conda <https://docs.conda.io/>`_, for example through Miniforge or Anaconda.
- `Git <https://git-scm.com/>`_.

An internet connection is required to install the software and download
the pretrained tracking models on first use.

Hardware and operating system
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RodeOFlow supports different tracking and optical flow methods depending
on your operating system and hardware.

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Method
     - Linux
     - macOS
     - Windows
   * - DeepLabCut
     - Yes
     - Yes
     - Yes
   * - Lightning Pose
     - Yes
     - No
     - No
   * - DIS optical flow (CPU)
     - Yes
     - Yes
     - Yes

A GPU is recommended for faster pose estimation. Dense optical flow can
be computed on the CPU using DIS.

.. note::

   Lightning Pose inference is currently supported only on Linux in
   RodeOFlow. On macOS and Windows, select DeepLabCut for body tracking.

Automatic installation (recommended)
-------------------------------------

The installation scripts create a Conda environment named ``rodeoflow``
and install RodeOFlow and its dependencies.

Download the installer for your operating system by right-clicking the
appropriate link and selecting **Save link as...**

- `Linux installer <https://raw.githubusercontent.com/BarnstedtLab/RodeOFlow/master/installer_linux.sh>`_
- `macOS installer <https://raw.githubusercontent.com/BarnstedtLab/RodeOFlow/master/installer_macos.sh>`_
- `Windows installer <https://raw.githubusercontent.com/BarnstedtLab/RodeOFlow/master/installer_windows.ps1>`_

Open a terminal and navigate to the folder containing the downloaded
installer. Run the command for your operating system.

**Linux**

.. code-block:: bash

   bash installer_linux.sh

**macOS**

.. code-block:: bash

   bash installer_macos.sh

**Windows (PowerShell)**

.. code-block:: powershell

   .\installer_windows.ps1

After installation, activate the environment.

.. code-block:: bash

   conda activate rodeoflow

You can now skip the manual installation instructions and proceed to
:ref:`check-installation`.

Manual installation
-------------------

Alternatively, you can create the Conda environment and install RodeOFlow
manually.

Download the repository
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   git clone https://github.com/BarnstedtLab/RodeOFlow.git
   cd RodeOFlow

Create the Conda environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run the command corresponding to your operating system.

**Linux**

.. code-block:: bash

   conda env create -f environment/environment_setup_linux.yaml

**macOS**

.. code-block:: bash

   conda env create -f environment/environment_setup_macos.yaml

**Windows**

.. code-block:: powershell

   conda env create -f environment/environment_setup_windows.yaml

Activate the environment.

.. code-block:: bash

   conda activate rodeoflow

Install DeepLabCut
~~~~~~~~~~~~~~~~~~

RodeOFlow uses the PyTorch backend of DeepLabCut. If DeepLabCut is
not already installed in the environment, install it using:

.. code-block:: bash

   python -m pip install deeplabcut==3.0.2

Install RodeOFlow
~~~~~~~~~~~~~~~~~

From the root directory of the downloaded repository, run:

.. code-block:: bash

   python -m pip install . --no-deps

The ``--no-deps`` option assumes that the required dependencies have
already been installed through the Conda environment and the DeepLabCut
installation above.

.. tip::

   If you plan to modify the RodeOFlow source code, you can install
   the package in editable mode.

   .. code-block:: bash

      python -m pip install -e . --no-deps

   Changes to the Python source files will then be available without
   reinstalling the package. Restart your Python session or Jupyter
   kernel after making changes.

.. _check-installation:

Check the installation
----------------------

Activate the environment and check that Python can import the four
main RodeOFlow functions.

.. code-block:: bash

   conda activate rodeoflow
   python -c "from rodeoflow import pose_face, pose_body, analyse_face, analyse_body; print('RodeOFlow import successful')"

If the installation was successful, you should see:

.. code-block:: text

   RodeOFlow import successful

This confirms that the main functions can be imported. Individual
tracking and optical flow methods may have additional hardware or
software requirements.

Optional dependencies
---------------------

Jupyter Notebook
~~~~~~~~~~~~~~~~

To run the example notebook, install JupyterLab and the Python kernel
in the ``rodeoflow`` environment.

.. code-block:: bash

   conda activate rodeoflow
   python -m pip install jupyterlab ipykernel

For interactive selection of facial anchor points, you can additionally
install:

.. code-block:: bash

   python -m pip install ipympl ipywidgets

Restart Jupyter after installing these packages.

Video export
~~~~~~~~~~~~

The example notebook can generate a behavioural movie showing the
original video frames alongside the extracted movement traces.

Video export requires FFmpeg with support for the ``libx264`` encoder.
If a compatible FFmpeg installation is unavailable, the notebook can
also use the executable provided by ``imageio-ffmpeg``.

.. code-block:: bash

   python -m pip install imageio-ffmpeg

You can skip video export and still run the tracking, analysis and
plotting sections of the notebook.

GPU-accelerated optical flow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RodeOFlow supports CUDA-accelerated Farneback optical flow on compatible
NVIDIA GPUs. This requires an appropriate NVIDIA driver and an OpenCV
installation compiled with CUDA support.

Installing a CUDA-enabled version of PyTorch does not enable CUDA
support in OpenCV.

For most users, we recommend starting with DIS optical flow, which runs
on the CPU and does not require a CUDA-enabled OpenCV installation.

Next steps
----------

- Follow the :doc:`tutorial` for a complete analysis of the example recordings.
- See the :doc:`quickstart` for short Python examples.
- Consult the :doc:`api` for available functions and parameters.
- See :doc:`troubleshooting` if you encounter installation or processing errors.