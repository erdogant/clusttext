Clustering always results in clusters, also when there are no groups in the data. The most important question is therefore how many clusters there are, and how good these are.
For the detection of the optimal number of clusters, the python library `clusteval <https://erdogant.github.io/clusteval>`_ is utilized to evaluate the **goodness** of clusters.
The clustering approach can be set to *agglomerative*, *kmeans*, *dbscan* and *hdbscan*, for which ``clusteval`` searches across the space of clusters and method-parameters to determine the optimal number of clusters for the input documents.

**Cluster evaluation can be performed based on:**

    * Silhouette scores
    * DBindex
    * Derivative method

In this section, 400 news articles in 5 categories are clustered with the different methods. The true categories are known for these articles, which allows us to check whether each method finds the right number of clusters.

.. code:: python

    import pandas as pd
    from clusttext import Clusttext

    # Load 400 news articles in 5 categories
    url = 'https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/test.jsonl'
    df = pd.read_json(url, lines=True)
    X, y = df['text'][:400].tolist(), df['label_text'][:400].values


Silhouette
##############

The silhouette value is a measure of how similar a sample is to its own cluster (cohesion) compared to other clusters (separation).
The scores range between [-1, 1], where a high value indicates that the document is well matched to its own cluster and poorly matched to neighboring clusters.
The silhouette approach is a sample-wise approach, which means that a silhouette score is computed for each document. If most documents have a high value, then the clustering configuration is appropriate.
If many documents have a low or negative value, then the clustering configuration may have too many or too few clusters.

The average score is computed for each number of clusters between ``min_clust`` and ``max_clust``, and the number with the highest score is selected. This is the default method.

.. code:: python

    # Feature extraction and cluster evaluation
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
The dendrogram shows how the documents are merged step by step, from single documents at the bottom to one cluster at the top. The horizontal line is the height at which the tree is cut into clusters.

.. note::
    The silhouette scores of texts can be much lower than 1. The highest score is only 0.09 in this example, because documents about the same subject still differ in many details. Look at the position of the peak instead of the height of the score.


DBindex
##############

The Davies-Bouldin index (DBI) is a metric for evaluating clustering algorithms.
This is an internal evaluation scheme, which means that the clustering result is evaluated based on the data that is clustered itself.
For each cluster, the spread within the cluster is compared with the distance to the other clusters. The lower the value, the tighter the clusters and the better the separation between the clusters.

.. math::

    DB = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \frac{s_i + s_j}{d_{ij}}

where *k* is the number of clusters, *s* is the average distance between the documents in a cluster and its center, and *d* is the distance between the centers of two clusters.

After the ``fit_transform``, other approaches can be tried with ``cluster()``, without reading and pre-processing the documents again.

.. code:: python

    # Cluster differently using directly the extracted features
    labels = cl.cluster(evaluate='dbindex')

    # Plot the cluster evaluation
    cl.clusteval.plot()

.. |figCE2| image:: ../figs/dbindex.png

.. table:: The number of clusters vs. DBindex.
   :align: center

   +----------+
   | |figCE2| |
   +----------+

The score lowers gradually and stops at 24 clusters, which is the maximum of the search space. When the optimum is at the border of the search space, no real optimum is found. The DBindex is thus less suitable for this data set.
The search space can be changed with ``min_clust`` and ``max_clust``.


Derivative
##############

The derivative method uses the dendrogram, and is also known as the elbow method. Merging two clusters that are similar requires a small step in height, while merging two clusters that are different requires a large step.
The method searches for the point where these steps suddenly change.

.. code:: python

    labels = cl.cluster(evaluate='derivative')

    print(len(set(labels)))
    # 4

For the news articles, 4 clusters are detected. Two of the categories are thus merged.


DBSCAN
##############

Density-Based Spatial Clustering of Applications with Noise is a clustering approach that finds areas with a high density, and expands clusters from there. It differs in two ways from the methods above:

    * The number of clusters follows from the density of the data, and is not limited by ``min_clust``.
    * Not every document needs to be in a cluster. Documents in areas with a low density are marked as noise. These have the label -1 and the category *noise*.

This approach works especially well for clusters with a similar density. It is recommended in combination with a low-dimensional space, such as the coordinates from t-SNE (``cluster_space='low'``).

.. code:: python

    labels = cl.cluster(cluster='dbscan', cluster_space='low')

    # Number of documents that are marked as noise
    print((labels == -1).sum())
    # 10

    # Scatter plot
    cl.scatter('static')

.. |figCE3| image:: ../figs/dbscan.png

.. table:: Clusters that are detected with DBSCAN.
   :align: center

   +----------+
   | |figCE3| |
   +----------+

Four clusters are detected and 10 articles are marked as noise. The articles about politics and business are in one cluster (*government, labour, election*), because there is no empty area between these categories in the t-SNE plot.

The method *hdbscan* is an extension that can handle clusters with different densities. It requires an additional installation: ``pip install hdbscan``.


High or low dimensional space
##############################

Clustering can be performed on all features (``cluster_space='high'``) or on the two coordinates of the scatter plot (``cluster_space='low'``).

    * For *model2vec* and *bert*, the default is *high*. All information is used, but the clusters do not always match exactly with the scatter plot. A dot can have another color than the dots around it.
    * For *bow* and *tfidf*, the default is *low*, because clustering on all components resulted in far too many clusters.

.. code:: python

    # Cluster on the t-SNE coordinates
    labels = cl.cluster(cluster_space='low')


Comparison
##############

The table shows the results for the 400 news articles with *model2vec*. The default is *cluster='agglomerative'* with *evaluate='silhouette'* and *cluster_space='high'*, and each row shows what is changed.
The agreement with the true categories is measured with the adjusted Rand index, for which 1 is a perfect match and 0 is random.

.. csv-table::
   :file: tables/cluster_evaluation.csv
   :header-rows: 1

Note that *kmeans* starts at random positions and that the results can differ between runs.

The true categories are mostly not available for your own documents. In that case, inspect the clusters with ``keywords()`` and ``scatter()``. If a cluster contains multiple subjects, or if one subject is divided over multiple clusters, the number of clusters can be changed manually. See the section *Merge/ Expand clusters* in the :doc:`Core functionalities <core_functions>`.


.. include:: add_bottom.add
