clusttext's documentation!
==========================

|python| |pypi| |docs| |stars| |LOC| |downloads_month| |downloads_total| |license| |forks| |open issues| |project status| |repo-size| |donate|

-----------------------------------

.. |fig1| image:: ../figs/schematic_overview.png

.. table::
   :align: center

   +----------+
   | |fig1|   |
   +----------+

-----------------------------------

.. image:: ../figs/logo.png
   :width: 100px
   :align: left
   :alt: clusttext logo

The aim of ``clusttext`` is to detect natural groups or clusters of documents on their content.

Many collections of documents are never organized: reports in a project directory, articles, contracts, notes or messages from customers.
A supervised model can sort such documents into categories, but only after somebody has labeled a part of them and has decided which categories exist.
With an unsupervised approach, we can determine the natural groups of documents without a fixed number of (learned) categories. The groups are derived from the texts themselves.

``clusttext`` contains all steps that are needed for this: reading the files, pre-processing the texts, extracting the features, determining the number of clusters, and describing each cluster in words.
The logic is similar to that of `clustimage <https://erdogant.github.io/clustimage>`_, but for text instead of images.

``clusttext`` is a generic approach for unsupervised clustering of documents and overcomes the following challenges:

    1. Groups documents that are similar in content, and determines the number of clusters.
    2. Describes each cluster with keywords, known categories, or a name given by a large language model.
    3. Returns the most typical document of each cluster.
    4. Finds similar documents for a new document, and predicts its category.
    5. Splits long documents, so that one document can belong to multiple categories.
    6. Many plots for deeper exploration, and a function to organize the files on disk.

A minimal example:

.. code:: python

    from clusttext import Clusttext

    # Initialize
    cl = Clusttext()

    # Cluster all txt, md, pdf and docx files in the directory
    results = cl.fit_transform('c://temp//documents')

    # Explore the clusters
    cl.scatter()

.. tip::
    New to ``clusttext``? Start with the :doc:`Abstract <Abstract>` for the background, continue with the :doc:`Core functionalities <core_functions>`, and see the :doc:`Examples <Examples>` for a complete analysis of 400 news articles.

-----------------------------------

Support
-----------

.. raw:: html

    <div style="display: flex; align-items: center; gap: 20px;">
        <iframe
            srcdoc='<a href="https://www.buymeacoffee.com/erdogant" target="_blank"><img src="https://img.buymeacoffee.com/button-api/?text=Buy me a coffee&amp;emoji=&amp;slug=erdogant&amp;button_colour=FFDD00&amp;font_colour=000000&amp;font_family=Cookie&amp;outline_colour=000000&amp;coffee_colour=ffffff" /></a>'
            style="border:none; width:250px; height:80px; flex-shrink: 0;">
        </iframe>
        <div>
            <p><strong>Yes! This library is entirely free but it runs on coffee. </strong>Your ❤️ is important to keep maintaining this package. You can <a href="https://erdogant.github.io/clusttext/pages/html/Documentation.html">support</a> in various ways, have a look at the <a href="https://erdogant.github.io/clusttext/pages/html/Documentation.html">sponsor page</a>.</p>
        </div>
    </div>

-----------------------------------

Installation
-------------

.. code-block:: console

    pip install clusttext

-----------------------------------


Contents
========

.. toctree::
  :maxdepth: 1
  :caption: Background

  Abstract


.. toctree::
  :maxdepth: 1
  :caption: Installation

  Installation


.. toctree::
  :maxdepth: 1
  :caption: Core functionalities

  core_functions


.. toctree::
  :maxdepth: 1
  :caption: Preprocessing

  Preprocessing


.. toctree::
  :maxdepth: 1
  :caption: Feature Extraction

  Feature Extraction


.. toctree::
  :maxdepth: 1
  :caption: Cluster Evaluation

  Cluster Evaluation


.. toctree::
  :maxdepth: 1
  :caption: Categories

  Categories


.. toctree::
  :maxdepth: 1
  :caption: Find/Predict

  Find


.. toctree::
  :maxdepth: 1
  :caption: Performance

  Performance


.. toctree::
  :maxdepth: 1
  :caption: Save and Load

  Save and Load


.. toctree::
  :maxdepth: 1
  :caption: Examples

  Examples


.. toctree::
  :maxdepth: 1
  :caption: Documentation

  Documentation
  Coding quality
  clusttext.clusttext



Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`



.. |python| image:: https://img.shields.io/pypi/pyversions/clusttext.svg
    :alt: |Python
    :target: https://erdogant.github.io/clusttext/

.. |pypi| image:: https://img.shields.io/pypi/v/clusttext.svg
    :alt: |Python Version
    :target: https://pypi.org/project/clusttext/

.. |docs| image:: https://img.shields.io/badge/Sphinx-Docs-blue.svg
    :alt: Sphinx documentation
    :target: https://erdogant.github.io/clusttext/

.. |stars| image:: https://img.shields.io/github/stars/erdogant/clusttext
    :alt: Stars
    :target: https://img.shields.io/github/stars/erdogant/clusttext

.. |LOC| image:: https://sloc.xyz/github/erdogant/clusttext/?category=code
    :alt: lines of code
    :target: https://github.com/erdogant/clusttext

.. |downloads_month| image:: https://static.pepy.tech/personalized-badge/clusttext?period=month&units=international_system&left_color=grey&right_color=brightgreen&left_text=PyPI%20downloads/month
    :alt: Downloads per month
    :target: https://pepy.tech/project/clusttext

.. |downloads_total| image:: https://static.pepy.tech/personalized-badge/clusttext?period=total&units=international_system&left_color=grey&right_color=brightgreen&left_text=Downloads
    :alt: Downloads in total
    :target: https://pepy.tech/project/clusttext

.. |license| image:: https://img.shields.io/badge/license-MIT-green.svg
    :alt: License
    :target: https://github.com/erdogant/clusttext/blob/master/LICENSE

.. |forks| image:: https://img.shields.io/github/forks/erdogant/clusttext.svg
    :alt: Github Forks
    :target: https://github.com/erdogant/clusttext/network

.. |open issues| image:: https://img.shields.io/github/issues/erdogant/clusttext.svg
    :alt: Open Issues
    :target: https://github.com/erdogant/clusttext/issues

.. |project status| image:: http://www.repostatus.org/badges/latest/active.svg
    :alt: Project Status
    :target: http://www.repostatus.org/#active

.. |donate| image:: https://img.shields.io/badge/Support%20this%20project-grey.svg?logo=github%20sponsors
    :alt: donate
    :target: https://erdogant.github.io/clusttext/pages/html/Documentation.html#

.. |repo-size| image:: https://img.shields.io/github/repo-size/erdogant/clusttext
    :alt: repo-size
    :target: https://img.shields.io/github/repo-size/erdogant/clusttext

.. include:: add_bottom.add
