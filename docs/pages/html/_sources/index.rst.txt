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

The aim of ``clusttext`` is to detect natural groups or clusters of documents on their content. The logic is similar to that of `clustimage <https://erdogant.github.io/clustimage>`_, but for text instead of images.

**Key Features:**
    - **Cluster documents**: Read txt, md, pdf and docx files, and determine the optimal number of clusters.
    - **Explore**: Interactive or static scatter plot that shows how documents are related, and word clouds per cluster.
    - **Categories**: Label the clusters with keywords, known categories or your own names. A large language model is optional.
    - **Find and predict**: Find similar documents and predict the category of new documents.
    - **Long documents**: Split documents into chapters or chunks, so that a document can have multiple categories.

.. code:: python

    from clusttext import Clusttext

    cl = Clusttext()
    cl.fit_transform('c://temp//documents')
    cl.scatter()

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


Content
=======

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
  :caption: Overview

  core_functions


.. toctree::
  :maxdepth: 1
  :caption: Preprocessing

  Preprocessing


.. toctree::
  :maxdepth: 1
  :caption: Models

  Feature Extraction


.. toctree::
  :maxdepth: 1
  :caption: Scoring methods

  Cluster Evaluation


.. toctree::
  :maxdepth: 1
  :caption: Categories

  Categories


.. toctree::
  :maxdepth: 1
  :caption: Prediction

  Find


.. toctree::
  :maxdepth: 1
  :caption: Save and Load

  Save and Load


.. toctree::
  :maxdepth: 1
  :caption: Performance

  Performance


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
