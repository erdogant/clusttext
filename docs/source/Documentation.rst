Sponsor
############

.. include:: sponsor.rst


Medium Blog
############

.. note::
	``clusttext`` uses the same approach as ``clustimage``. The steps from pre-processing to cluster evaluation are explained for images in the Medium Blog: `A step-by-step guide for clustering images <https://towardsdatascience.com/a-step-by-step-guide-for-clustering-images-4b45f9906128>`_


Github
############

.. note::
	Source code of clusttext can be found at `Github <https://github.com/erdogant/clusttext/>`_.
	Report bugs, issues and feature extensions at the `issues page <https://github.com/erdogant/clusttext/issues>`_.


Related libraries
##################

``clusttext`` is build on various other libraries, which can also be used on their own:

	* `clusteval <https://erdogant.github.io/clusteval>`_: Determines the optimal number of clusters.
	* `clustimage <https://erdogant.github.io/clustimage>`_: Clustering of images.
	* `d3blocks <https://d3blocks.github.io/d3blocks>`_: Interactive scatter plot.
	* `scatterd <https://github.com/erdogant/scatterd>`_: Static scatter plot.
	* `pca <https://erdogant.github.io/pca>`_: Principal component analysis.
	* `model2vec <https://github.com/MinishLab/model2vec>`_: Small and fast embedding models.


Reproduce the figures
######################

All figures and result tables in this documentation are created with a single script. Run the script again after changes in the code.

.. code-block:: console

    pip install playwright
    playwright install chromium
    python docs/make_figures.py


Citing
#########

.. note::
	Bibtex can be found at the right side at the `github page <https://github.com/erdogant/clusttext/>`_.


.. include:: add_bottom.add
