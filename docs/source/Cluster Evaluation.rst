For the detection of the optimal number of clusters, the python library `clusteval <https://erdogant.github.io/clusteval>`_ is utilized to evaluate the **goodness** of clusters.
The clustering approach can be set to *agglomerative*, *kmeans*, *dbscan* and *hdbscan*, for which ``clusteval`` searches across the number of clusters.

**Cluster evaluation can be performed based on:**

    * Silhouette scores
    * DBindex
    * Derivative method

In this section, 400 news articles in 5 categories are clustered with the different methods.

.. code:: python

    import pandas as pd
    from clusttext import Clusttext

    # Load 400 news articles in 5 categories
    url = 'https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/test.jsonl'
    df = pd.read_json(url, lines=True)
    X, y = df['text'][:400].tolist(), df['label_text'][:400].values


Silhouette
##############

The silhouette value is a measure of how similar a sample is to its own cluster compared to other clusters.
The scores range between [-1, 1], where a high value indicates that the sample matches well with its own cluster and poorly with the neighboring clusters.

.. code:: python

    cl = Clusttext()
    results = cl.fit_transform(X, cluster='agglomerative', evaluate='silhouette')

    # Plot the cluster evaluation
    cl.clusteval.plot()
    # Plot the dendrogram
    cl.dendrogram()

.. |figCE0| image:: ../figs/silhouette.png
.. |figCE1| image:: ../figs/dendrogram.png

.. table:: Left: The number of clusters vs. silhouette scores. Right: Dendrogram with the cut-off line.
   :align: center

   +----------+----------+
   | |figCE0| | |figCE1| |
   +----------+----------+

The highest score is found for 5 clusters, which is also the true number of categories.


DBindex
##############

The Davies-Bouldin index (DBI) is based on the distances within and between the clusters. The lower the value, the better the clusters are separated.
After the ``fit_transform``, other approaches can be tried with ``cluster()``, without reading and pre-processing the documents again.

.. code:: python

    labels = cl.cluster(evaluate='dbindex')
    cl.clusteval.plot()

.. |figCE2| image:: ../figs/dbindex.png

.. table:: The number of clusters vs. DBindex.
   :align: center

   +----------+
   | |figCE2| |
   +----------+

The score lowers gradually and stops at 24 clusters, which is the maximum of the search space. The DBindex is thus less suitable for this data set.
The search space can be changed with ``min_clust`` and ``max_clust``.


DBSCAN
##############

Density-Based Spatial Clustering of Applications with Noise finds areas with a high density. The number of clusters is not limited by ``min_clust``, and documents that do not belong to a cluster are marked as noise.
These documents have the label -1 and the category *noise*. This approach works best on the coordinates of the scatter plot (``cluster_space='low'``).

.. code:: python

    labels = cl.cluster(cluster='dbscan', cluster_space='low')
    cl.scatter()


High or low dimensional space
##############################

Clustering can be performed on all features (``cluster_space='high'``) or on the two coordinates of the scatter plot (``cluster_space='low'``).

    * For *model2vec* and *bert*, the default is *high*.
    * For *bow* and *tfidf*, the default is *low*, because clustering on all components resulted in far too many clusters.


Comparison
##############

The table shows the results for the 400 news articles with *model2vec*. The default is *cluster='agglomerative'* with *evaluate='silhouette'* and *cluster_space='high'*, and each row shows what is changed.
The agreement with the true categories is measured with the adjusted Rand index, for which 1 is a perfect match and 0 is random.

.. csv-table::
   :file: tables/cluster_evaluation.csv
   :header-rows: 1

Note that *kmeans* starts at random positions and that the results can differ between runs.


.. include:: add_bottom.add
