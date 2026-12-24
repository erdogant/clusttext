Installation Examples
#####################

Recommende is to install ``clusttext`` from an isolated Python environment using conda or Pyenv:

Create Conda Environment
**************************

.. code-block:: console

    conda create -n env_clusttext python=3.12
    conda activate env_clusttext


Create Pyenv Environment
**************************

.. code-block:: console

    # Create a new project directory
    mkdir my_clusttext_project
    cd my_clusttext_project

    # Create virtual environment
    python -m venv venv

    # Activate it
    # On macOS/Linux:
    source venv/bin/activate

    # On Windows:
    venv\Scripts\activate

    # Install memvid
    pip install clusttext


Pypi
**********************

.. code-block:: console

    # Install from Pypi:
    pip install clusttext

    # Force update to latest version
    pip install -U clusttext


Github Source
************************************

.. code-block:: console

    # Install directly from github
    pip install git+https://github.com/erdogant/clusttext



Skills
**********************

Developing with Agentic Skills with this library is possible.
The skills are bundled inside the `clusttext` package. It is automatically available when you install Thompson from PyPI.
First install the library as depicted above. Then you can install the skill locally or globally for the harness you want:

.. code-block:: console

    clusttext install skill --auto                       # detect + install locally
    clusttext install skill --auto --global              # detect + install globally (~/)
    clusttext install skill --global                     # install claude globally (default harness)
    clusttext install skill --harness opencode --global  # install opencode globally
    clusttext install skill --harness claude             # unchanged original behaviour


Uninstalling
################

Remove environment
**********************

.. code-block:: console

   # List all the active environments. clusttext should be listed.
   conda env list

   # Remove the clusttext environment
   conda env remove --name clusttext

   # List all the active environments. clusttext should be absent.
   conda env list


Remove installation
**********************

Note that the removal of the environment will also remove the ``clusttext`` installation.

.. code-block:: console

    # Install from Pypi:
    pip uninstall clusttext
