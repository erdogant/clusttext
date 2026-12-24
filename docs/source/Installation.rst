Installation Examples
#####################

Recommended is to install ``clusttext`` from an isolated Python environment using conda or Pyenv:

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

    # Install clusttext
    pip install clusttext


Pypi
**********************

.. code-block:: console

    # Install from Pypi:
    pip install clusttext

    # Force update to latest version
    pip install -U clusttext

    # Include the BERT models
    pip install clusttext[bert]


Github Source
************************************

.. code-block:: console

    # Install directly from github
    pip install git+https://github.com/erdogant/clusttext



Skills
**********************

Developing with Agentic Skills with this library is possible.
The skills are bundled inside the `clusttext` package. It is automatically available when you install clusttext from PyPI.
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


Quickstart
################

A quick example how to cluster a set of documents.

.. code:: python

    # Import library
    from clusttext import Clusttext

    # Initialize with default parameters
    cl = Clusttext()

    # Load example data: messages about space, hockey, medicine, cars and religion
    X, y = cl.import_example()

    # Cluster the documents
    results = cl.fit_transform(X)

    # Cluster evaluation plot
    cl.clusteval.plot()

    # Scatter
    cl.scatter()

    # Describe the clusters
    cl.keywords()
    cl.plot_wordcloud()

    # Set the categories
    cl.set_categories(['space', 'hockey', 'medicine', 'cars', 'religion'])

    # Find similar documents
    cl.find('The rocket was launched to the moon', k=5)
    cl.plot_find()

    # Predict the category
    cl.predict('The rocket was launched to the moon')


.. include:: add_bottom.add
