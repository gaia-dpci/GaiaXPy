Installation
============

GaiaXPy is available through **PyPI** and **conda-forge**. Use a Python version supported by the release you are installing.
Both pip and Conda check the declared Python requirements.

Installations from PyPI and conda-forge provide public releases of GaiaXPy. For development or pre-release
functionality, use the source checkout supplied for that version.

---------
From PyPI
---------

To install GaiaXPy from PyPI, simply run:

.. code-block:: sh

    pip install GaiaXPy

Or optionally:

.. code-block:: sh

    python -m pip install GaiaXPy

Use ``python3`` instead of ``python`` if that is the command for your chosen Python installation.

----------
From Conda
----------

GaiaXPy is also available through the conda-forge channel.

To install GaiaXPy in your current Conda environment, run:

.. code-block:: sh

    conda install -c conda-forge gaiaxpy

Alternatively, you can create a new Conda environment with GaiaXPy and its dependencies installed:

.. code-block:: sh

    conda create -n gaiaxpy -c conda-forge gaiaxpy
    conda activate gaiaxpy

-----------
From source
-----------

To install GaiaXPy from source:

.. role:: bash(code)
   :language: bash

.. code-block:: sh

    # Clone the repository
    git clone https://github.com/gaia-dpci/GaiaXPy
    # Or, optionally, you can clone just a specific branch in the repo
    git clone --branch my-branch https://github.com/gaia-dpci/GaiaXPy
    # Navigate to the GaiaXPy directory
    cd GaiaXPy
    # Create a virtual environment
    python3 -m venv .env
    # Activate the environment
    source .env/bin/activate
    # Install the package
    python -m pip install .
    # For an editable development installation, use this instead:
    python -m pip install -e .
