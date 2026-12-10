===================
Installation
===================

RodeOFlow supports Linux, macOS, and Windows on Python 3.10–3.12 (Python 3.12 recommended).
Choose your preferred installation method below, then proceed to :ref:`check-installation`.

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

----------------------------------
Choose an installation method
----------------------------------

.. tab-set::

   .. tab-item:: Conda (Recommended)
      :selected:

      .. rubric:: What to expect

      - Creates an isolated Python 3.12 environment named ``rodeoflow`` with ``ffmpeg`` included for video processing.

      .. rubric:: 1. Create and activate the Conda environment

      If you don't already have ``conda``, install `Miniforge <https://conda-forge.org/download/>`_.

      .. code-block:: bash

         conda create -n rodeoflow -c conda-forge python=3.12 ffmpeg -y
         conda activate rodeoflow

      .. rubric:: 2. Install PyTorch (Windows with NVIDIA GPU only)

      On Linux and macOS, skip to Step 3. On Windows, default PyTorch is CPU-only, so install a CUDA-enabled build first:

      .. code-block:: bat

         pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

      .. rubric:: 3. Install RodeOFlow

      .. code-block:: bash

         pip install rodeoflow

   .. tab-item:: pip

      .. rubric:: What to expect

      - Installs RodeOFlow directly into an existing Python 3.10–3.12 environment or Google Colab.
      - FFmpeg is installed automatically (via ``imageio-ffmpeg``) for video export.

      .. rubric:: Windows with NVIDIA GPU only

      Default PyTorch on Windows is CPU-only. Install CUDA-enabled PyTorch first before installing RodeOFlow:

      .. code-block:: bat

         pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

      .. rubric:: Local Python environment

      .. code-block:: bash

         pip install rodeoflow

      .. rubric:: Google Colab

      .. code-block:: bash

         !pip install rodeoflow

   .. tab-item:: git clone (Developers)

      .. rubric:: What to expect

      - Clones the repository locally and installs RodeOFlow in editable mode (``-e``).
      - Edits to the source code take effect immediately after restarting your Python session or Jupyter kernel.

      .. rubric:: 1. Clone the repository

      .. code-block:: bash

         git clone https://github.com/BarnstedtLab/RodeOFlow.git
         cd RodeOFlow

      .. rubric:: 2. Create environment and install in editable mode

      .. code-block:: bash

         conda create -n rodeoflow -c conda-forge python=3.12 ffmpeg -y
         conda activate rodeoflow
         pip install -e .

.. _check-installation:

----------------------
Check the installation
----------------------

Verify that Python can import the four main RodeOFlow functions:

.. code-block:: bash

   python -c "from rodeoflow import pose_face, pose_body, analyse_face, analyse_body; print('RodeOFlow import successful')"

If successful, you should see:

.. code-block:: text

   RodeOFlow import successful

----------------------
Optional dependencies
----------------------

.. rubric:: Jupyter Notebook

To run the example notebooks interactively:

.. code-block:: bash

   pip install jupyterlab ipykernel ipympl ipywidgets

----------------------
Next steps
----------------------

- Follow the :doc:`tutorial` for a complete analysis of the example recordings.
- See the :doc:`quickstart` for short Python examples.
- Consult the :doc:`api` for available functions and parameters.
- See the :doc:`troubleshooting` if you encounter installation or processing errors.