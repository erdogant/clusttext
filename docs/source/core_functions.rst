This section describes the core functionalities of ``clusttext``.
The names and the logic are the same as in ``clustimage`` where possible.

Core functionalities
''''''''''''''''''''''

The core functionalities of ``clusttext`` allow you to read and pre-process the documents, determine the optimal number of clusters, describe the clusters, and use the model for new documents.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Function
     - Description
   * - fit_transform()
     - Read, pre-process and cluster the documents.
   * - cluster()
     - Cluster again with other settings, without reading the documents again.
   * - set_categories()
     - Give each cluster a name.
   * - keywords()
     - Find the words that describe each cluster best.
   * - unique()
     - Find the most typical document per cluster.
   * - documents()
     - Summarize the categories per document.
   * - find()
     - Find the most similar documents for a new document.
   * - predict()
     - Predict the category of a new document.
   * - move_to_dir()
     - Copy or move the files into one directory per category.

The examples on this page use 400 news articles in 5 categories: business, entertainment, politics, sport and tech. The true categories in *y* are only used to check the results.

.. code:: python

    import pandas as pd
    from clusttext import Clusttext

    # Load 400 news articles in 5 categories
    url = 'https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/test.jsonl'
    df = pd.read_json(url, lines=True)
    X, y = df['text'][:400].tolist(), df['label_text'][:400].values


Fit and transform
^^^^^^^^^^^^^^^^^^^^

The *fit_transform* function detects natural groups or clusters of documents. It performs all steps to go from documents to clusters: reading, pre-processing, extracting the features, computing the coordinates for the scatter plot, and evaluating the optimal number of clusters.
Based on the clustering results, the keywords and the most typical document per cluster are also determined.

The input can be:

    * A path to a directory. All txt, md, pdf and docx files are read, including those in subdirectories.
    * A list of pathnames.
    * A list of texts.
    * A pandas DataFrame, for which the first column contains the texts and the index contains the names.

.. code:: python

    # Initialize
    cl = Clusttext()

    # Cluster the articles
    results = cl.fit_transform(X)

Files that can not be read, or that contain no text such as scanned PDF files, are skipped with a warning. One damaged file does thus not stop the analysis.

All parameters are described here: :func:`clusttext.clusttext.Clusttext.fit_transform`

The fit_transform contains 4 core functionalities that can also be used separately, which provides more control. These are described below:

    * import_data()
    * extract_feat()
    * embedding()
    * cluster()


import_data
^^^^^^^^^^^^^^

The function :func:`clusttext.clusttext.Clusttext.import_data` accepts all types of input that are mentioned above. The following steps are taken, for which the parameters are set during initialization:

    1. The text is read from the files with a specific extension (*ext*).
    2. Long documents are optionally split into chapters or chunks (*split*, *chunk_size*).
    3. The texts are cleaned (*params_preprocessing*).
    4. Independent of the input, a dict is returned in a consistent manner.

.. code:: python

    # Initialize
    cl = Clusttext()

    # Read and clean the texts
    data = cl.import_data(X)

    print(data.keys())
    # dict_keys(['text', 'clean', 'pathnames', 'filenames', 'document'])


extract_feat
^^^^^^^^^^^^^^

A computer can not compare texts directly. The function :func:`clusttext.clusttext.Clusttext.extract_feat` therefore converts each text into a row of numbers. The method is set during initialization:

    * 'bow' : Bag of words
    * 'tfidf' : Term Frequency-Inverse Document Frequency
    * 'model2vec' : Small pre-trained model (default)
    * 'bert' : BERT model

.. code:: python

    feat = cl.extract_feat(data['clean'])

    # 400 articles that are described with 256 features
    print(feat.shape)
    # (400, 256)

The methods are explained in the :doc:`Feature Extraction <Feature Extraction>` section.


embedding
^^^^^^^^^^^^^^

A scatter plot has two dimensions while the texts are described with many more features. The function :func:`clusttext.clusttext.Clusttext.embedding` maps the features to x,y coordinates. There are two methods:

    * **t-SNE** (default) places documents that are similar close to each other. Clusters are therefore well separated in the plot. The distance between two clusters that are far apart has little meaning.
    * **PCA** shows the two directions in the data with the most variation. It is faster, and the distances are a direct projection of the data, but clusters can overlap because the variation in all other directions is not shown.

.. code:: python

    # Default
    cl = Clusttext(embedding='tsne')

    # Use the first two principal components
    cl_pca = Clusttext(embedding='pca')
    cl_pca.fit_transform(X)
    cl_pca.set_categories(['sport', 'politics', 'business', 'tech', 'entertainment'])
    cl_pca.scatter('static')

.. |figCF0| image:: ../figs/scatter_static.png
.. |figCF1| image:: ../figs/scatter_pca.png

.. table:: Left: t-SNE. Right: PCA. The clusters are the same in both plots.
   :align: center

   +----------+----------+
   | |figCF0| | |figCF1| |
   +----------+----------+

For *model2vec* and *bert*, the coordinates are only used for visualization and the clusters are detected on all features.
For *bow* and *tfidf*, the clusters are by default detected on the coordinates. The clusters can thus change with another embedding. This can be changed with the parameter ``cluster_space``, see :doc:`Cluster Evaluation <Cluster Evaluation>`.


cluster
^^^^^^^^^

The *cluster* function is build on `clusteval <https://erdogant.github.io/clusteval>`_, which is a python package that provides various evaluation methods for unsupervised cluster validation.
It can be run after ``fit_transform`` to try other settings, without repeating the steps of reading, pre-processing and feature extraction.

.. code:: python

    results = cl.fit_transform(X)

    # Use another cluster method
    labels = cl.cluster(cluster='kmeans')

    # Use another evaluation method and search space
    labels = cl.cluster(evaluate='dbindex', min_clust=3, max_clust=10)

    # Return to the default settings
    labels = cl.cluster()

After each run, the previous categories are replaced by the keywords of the new clusters. Set your own categories thus after you are satisfied with the clusters.

All parameters are described here: :func:`clusttext.clusttext.Clusttext.cluster`


unique
^^^^^^^^^^

A quick manner to understand a cluster is to read its most typical document. The function :func:`clusttext.clusttext.Clusttext.unique` first computes the center of each cluster in the feature space, and then takes the document that is closest to the center.
This is automatically computed after clustering and stored in ``cl.results_unique``.

.. code:: python

    cl.set_categories(['sport', 'politics', 'business', 'tech', 'entertainment'])

    for idx in cl.results_unique['idx']:
        print(cl.results['categories'][idx], '-', cl.results['text'][idx][:50])

    # tech - format wars could  confuse users  technology firms
    # politics - more reforms ahead says milburn labour will contin
    # business - asia shares defy post-quake gloom indonesian  indi
    # entertainment - surprise win for anti-bush film michael moore s an
    # sport - moody joins up with england lewis moody has flown


Other functions
^^^^^^^^^^^^^^^^

    * The functions ``keywords`` and ``set_categories`` are described in the :doc:`Categories <Categories>` section.
    * The functions ``find`` and ``predict`` are described in the :doc:`Find/Predict <Find>` section.
    * The function ``documents`` is useful for documents that are split, and is shown in the :doc:`Examples <Examples>` section.


Output
''''''''''''''''

The results are returned by :func:`clusttext.clusttext.Clusttext.fit_transform` and are also stored in ``cl.results``. It is a dictionary in which each value contains one item per document, or one item per part when the documents are split.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - Description
   * - text
     - Original text.
   * - clean
     - Text after pre-processing.
   * - pathnames
     - Path to the file. This is None if the input is text.
   * - filenames
     - Name of the file.
   * - document
     - Number of the document. Parts of the same document have the same number.
   * - feat
     - Extracted features.
   * - xycoord
     - Coordinates of the documents in the scatter plot.
   * - labels
     - Cluster labels.
   * - categories
     - Name of the cluster.

Some results are only added after using another function:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - Description
   * - categories_llm
     - Name of the cluster given by the large language model, after ``cl.set_categories('llm')``.
   * - xycoord_tsne
     - t-SNE coordinates, after ``cl.scatter()`` if the embedding is not 'tsne'.
   * - xycoord_pca
     - PCA coordinates, after ``cl.scatter()`` if the embedding is not 'pca'.

All values have the same order. This makes it easy to select the documents of a cluster:

.. code:: python

    # Select the documents that belong to cluster label 0
    Iloc = cl.results['labels'] == 0

    # Number of documents
    print(Iloc.sum())
    # 75

    # Names, texts and coordinates of these documents
    cl.results['filenames'][Iloc]
    cl.results['text'][Iloc]
    cl.results['xycoord'][Iloc]

    # Store the results in a table
    table = pd.DataFrame({key: cl.results[key] for key in ['filenames', 'labels', 'categories']})
    print(table.head(3))
    #   filenames  labels     categories
    # 0    text_0       3  entertainment
    # 1    text_1       4          sport
    # 2    text_2       2       business


Merge/ Expand clusters
''''''''''''''''''''''''''''''

The number of clusters is optimized, but there is not always a single correct answer. The same articles can be divided into a few broad subjects or into many specific ones.
When desired, the number of clusters can therefore be changed manually.


Force to K clusters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The clusters are fixed to a specific number by using the same value for ``min_clust`` and ``max_clust``. Let's first merge the 5 clusters into 3.

.. code:: python

    # Set to 3 clusters
    labels = cl.cluster(min_clust=3, max_clust=3)

    cl.scatter('static', legend=False)
    cl.dendrogram()

.. |figCF2| image:: ../figs/scatter_3_clusters.png
.. |figCF3| image:: ../figs/dendrogram_3_clusters.png

.. table:: Scatter plot and dendrogram when we force to 3 clusters.
   :align: center

   +----------+----------+
   | |figCF2| | |figCF3| |
   +----------+----------+

The clusters for sport and entertainment did not change, but the articles about politics, business and technology are now merged into one cluster.

Now expand the number of clusters to 8.

.. code:: python

    # Set to 8 clusters
    labels = cl.cluster(min_clust=8, max_clust=8)

    cl.scatter('static', legend=False)
    cl.dendrogram()

.. |figCF4| image:: ../figs/scatter_8_clusters.png
.. |figCF5| image:: ../figs/dendrogram_8_clusters.png

.. table:: Scatter plot and dendrogram when we force to 8 clusters.
   :align: center

   +----------+----------+
   | |figCF4| | |figCF5| |
   +----------+----------+

The keywords show that more specific subjects are found. Sport is divided into mostly football and rugby (*club, england, chelsea*) and mostly tennis and athletics (*australian, seed, win*), music (*band, album, rock*) is separated from film, and games (*games, nintendo, gamers*) are separated from the other articles about technology.


Set clusters by dendrogram threshold
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Another manner to change the number of clusters is by specifying the height at which the dendrogram is cut. The number of clusters is automatically derived from that point.
The height is shown on the y-axis of the dendrogram. Use ``update_labels=True`` to store the new clusters. Otherwise, only the plot changes.

.. code:: python

    # Return to the optimal number of clusters
    cl.cluster()

    # Look at the y-axis of the dendrogram and specify the height
    out = cl.dendrogram(max_d=2.5, update_labels=True)

    print(len(set(cl.results['labels'])))
    # 8

The dendrogram is only available for ``cluster='agglomerative'``, which is the default.


Move files based on the clusters
''''''''''''''''''''''''''''''''''

The function :func:`clusttext.clusttext.Clusttext.move_to_dir` organizes your files on disk. For each category, a directory is created in which the files are placed. Clusters with the same category are placed in the same directory.
It is thus important to first inspect the clusters and give these a name.

.. code:: python

    # Step 1. Cluster the files in a directory
    cl = Clusttext()
    cl.fit_transform('c://temp//documents')

    # Step 2. Inspect the clusters
    cl.scatter()
    cl.keywords()

    # Step 3. Name the clusters. Clusters that are not mentioned keep their keywords as name.
    cl.set_categories({0: 'invoices', 1: 'contracts', 2: 'reports'})

    # Step 4. Copy the files into the directories
    status = cl.move_to_dir('c://temp//sorted')

By default, the files are copied and the originals are not changed. Use ``action='move'`` to move the files.
Files that already exist in the destination are not overwritten, unless ``overwrite=True``. The returned dictionary contains the new location of each file.
Documents that are split are placed in the directory of their most common category.


Plotting
''''''''''''''''''''''''''''''''''

``clusttext`` has various plotting functionalities:

    * scatter: Interactive or static scatter plot of the documents. See :doc:`Examples <Examples>`.
    * plot_wordcloud: Word cloud per cluster. See :doc:`Categories <Categories>`.
    * plot_find: Similar documents for the input of ``find``. See :doc:`Find/Predict <Find>`.
    * dendrogram: Tree that shows how the documents are merged into clusters.
    * clusteval.plot: Score for each number of clusters. See :doc:`Cluster Evaluation <Cluster Evaluation>`.


Generic functions
''''''''''''''''''''''''

``clusttext`` contains various generic functions that are internally used but may be useful too in other applications.

listdir
^^^^^^^^^

Recursively list the documents in a directory. Details can be found here: :func:`clusttext.utils.listdir`

.. code:: python

    from clusttext import listdir

    # Only the pdf files, but not those in the directory "archive"
    pathnames = listdir('c://temp//documents', ext=['pdf'], black_list=['archive'])


preprocessing
^^^^^^^^^^^^^^

Clean one or multiple texts. See the :doc:`Preprocessing <Preprocessing>` section.

.. code:: python

    from clusttext import preprocessing

    preprocessing('Visit https://erdogant.github.io for 10 examples!')
    # 'Visit for 10 examples!'


LLM
^^^^^^^^^

Connect with a large language model on your own computer or in the cloud. See the section :ref:`large_language_model`.

.. code:: python

    from clusttext import LLM

    llm = LLM(endpoint='http://localhost:1234/v1/chat/completions')
    llm.prompt('What is the capital of France?')


set_logger
^^^^^^^^^^^^

Change which messages are shown. The options are 'silent', 'error', 'warning', 'info' and 'debug'.

.. code:: python

    from clusttext import set_logger

    # Only show warnings and errors
    set_logger('warning')


.. include:: add_bottom.add
