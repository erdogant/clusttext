Abstract
''''''''

**Background**

Collections of documents, such as reports, articles, contracts and notes, are often too large to read one by one.
Grouping the documents on their content helps to get an overview. This task can be approached in two manners, namely supervised and unsupervised.
In case of the supervised task, a document is classified into a fixed number of learned categories. This requires that the categories are known, and that a part of the documents is already labeled.
In case of the unsupervised task, no training data is required. The input data is interpreted directly to find natural groups or clusters.

Clustering texts has its own challenges. Two documents about the same subject can use different words, a long document can describe multiple subjects, and a cluster is only useful when it is clear what the documents have in common.

**Aim**

The aim of ``clusttext`` is to detect natural groups or clusters of documents, and to describe these groups in a manner that is easy to understand.
It works using a multi-step process of reading the files, pre-processing the texts, extracting the features, and evaluating the optimal number of clusters across the feature space.
The optimal number of clusters is determined using well-known methods such as *silhouette, dbindex, and derivative* in combination with clustering methods, such as *agglomerative, kmeans, dbscan and hdbscan*.
Besides clustering, the ``clusttext`` model can also be used to find the most similar documents for a new unseen document, and to predict its category.

**Results**

``clusttext`` is a Python package for unsupervised clustering of documents. The logic is similar to that of `clustimage <https://erdogant.github.io/clustimage>`_, but for text instead of images.
The input can be a directory with files (txt, md, pdf, docx), a list of files, a list of texts, or a pandas DataFrame.
The features are based on word counts (bag of words, TF-IDF) or on pre-trained models that capture the meaning of words (model2vec, BERT). The default model is small and does not need a GPU.

On 400 news articles in 5 categories, the default settings detected 5 clusters. After these were matched with the names of the categories, 88% of the articles were in the correct category. See the :doc:`Performance <Performance>` section for a comparison of all methods.

More advantages of ``clusttext`` are:

    * It groups documents on their content and determines the number of clusters.
    * It does not require labeled documents or a learning process.
    * It works out of the box, and each step can be adjusted.
    * It provides explainable results. Each cluster is described with keywords, a category and its most typical document.
    * It can split long documents, so that one document can belong to multiple categories.
    * It finds similar documents and predicts the category of new documents.
    * It provides many plots to improve understanding of the clusters and of the relationships between documents.
    * Documents are processed on your own computer and are not uploaded, unless you choose a large language model in the cloud.


Schematic overview
'''''''''''''''''''

The schematic overview of our approach is as following:

.. _schematic_overview:

.. figure:: ../figs/schematic_overview.png

The upper row shows the steps that are performed by ``fit_transform()``, and the lower row shows what can be done with the results:

    * **Documents**: The text is read from the files.
    * **Pre-processing**: Noise is removed, and long documents are optionally split. See :doc:`Preprocessing <Preprocessing>`.
    * **Features**: Each text is converted into numbers. See :doc:`Feature Extraction <Feature Extraction>`.
    * **Clusters**: The optimal number of clusters is determined. See :doc:`Cluster Evaluation <Cluster Evaluation>`.
    * **Categories**: Each cluster is described in words. See :doc:`Categories <Categories>`.
    * **Explore, find, predict and organize**: See :doc:`Core functionalities <core_functions>`, :doc:`Find/Predict <Find>` and :doc:`Examples <Examples>`.


.. include:: add_bottom.add
