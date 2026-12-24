Abstract
''''''''

**Background**

Collections of documents, such as reports, articles, contracts and notes, are often too large to read one by one.
With a supervised approach, documents can be assigned to a fixed number of learned categories, but this requires that a part of the documents is already labeled.
With an unsupervised approach, no labels are needed. The natural groups of documents are derived from the content itself.

**Aim**

The aim of ``clusttext`` is to detect natural groups or clusters of documents, and to describe these groups in a manner that is easy to understand.
It works using a multi-step process of reading the files, pre-processing the texts, extracting the features, and evaluating the optimal number of clusters.
Besides clustering, the model can also be used to find the most similar documents for a new document, and to predict its category.

**Results**

``clusttext`` is a Python package for unsupervised clustering of documents. The logic is similar to that of `clustimage <https://erdogant.github.io/clustimage>`_, but for text instead of images.
The input can be a directory with files (txt, md, pdf, docx), a list of files, or a list of texts.
The advantages of ``clusttext`` are:

    * It groups documents on their content and determines the number of clusters.
    * It labels the clusters with categories. A large language model is optional.
    * It shows how documents are related in an interactive or static scatter plot.
    * It finds similar documents and predicts the category of new documents.
    * It can split long documents, so that one document can belong to multiple categories.
    * It contains well-known methods, from word counts (bag of words, TF-IDF) to pre-trained models (model2vec, BERT).
    * Documents are processed on your own computer and are not uploaded, unless you choose a large language model in the cloud.


Schematic overview
'''''''''''''''''''

The schematic overview of our approach is as following:

.. _schematic_overview:

.. figure:: ../figs/schematic_overview.png


.. include:: add_bottom.add
