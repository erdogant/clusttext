This section describes the core functionalities of ``clusttext``. The names are the same as in ``clustimage`` where possible.

Core functionalities
''''''''''''''''''''''

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Function
     - Description
   * - fit_transform()
     - Read, pre-process and cluster the documents.
   * - cluster()
     - Cluster again with other settings, without reading the documents again.
   * - unique()
     - Find the most typical document per cluster.
   * - keywords()
     - Find the words that describe each cluster best.
   * - set_categories()
     - Give each cluster a name.
   * - documents()
     - Summarize the categories per document.
   * - find()
     - Find the most similar documents for a new document.
   * - predict()
     - Predict the category of a new document.
   * - move_to_dir()
     - Copy or move the files into one directory per category.


Fit and transform
^^^^^^^^^^^^^^^^^^^^

The function :func:`clusttext.clusttext.Clusttext.fit_transform` performs all steps to go from documents to clusters. The input can be:

    * A path to a directory. All txt, md, pdf and docx files are read, including those in subdirectories.
    * A list of pathnames.
    * A list of texts.
    * A pandas DataFrame, for which the first column contains the texts and the index contains the names.

.. code:: python

    from clusttext import Clusttext

    # Initialize
    cl = Clusttext()

    # Cluster all documents in a directory
    results = cl.fit_transform('c://temp//documents')

The fit_transform contains 5 functionalities that can also be used separately, which provides more control:

    * import_data()
    * extract_feat()
    * embedding()
    * cluster()
    * set_categories()


Results
^^^^^^^^^^^^^^

The results are returned as a dictionary, and are also stored in ``cl.results``. Each value contains one item per document.

.. code:: python

    print(results.keys())
    # dict_keys(['text', 'clean', 'pathnames', 'filenames', 'document', 'feat', 'xycoord', 'labels', 'categories'])

    # text       : Original text
    # clean      : Text after pre-processing
    # pathnames  : Absolute location of the files (None if the input is text)
    # filenames  : Name of the files
    # document   : Number of the document. Parts of a document that is split have the same number
    # feat       : Extracted features
    # xycoord    : Coordinates of the documents in the scatter plot
    # labels     : Cluster labels
    # categories : Name of the cluster


unique
^^^^^^^^^^^^^^

The function :func:`clusttext.clusttext.Clusttext.unique` returns the most typical document per cluster. This is the document that is closest to the center of the cluster. It is automatically computed after clustering.

.. code:: python

    print(cl.results_unique.keys())
    # dict_keys(['labels', 'idx', 'filenames', 'pathnames', 'xycoord_center'])

    # The text of the most typical document in the first cluster
    idx = cl.results_unique['idx'][0]
    print(cl.results['text'][idx])


move_to_dir
^^^^^^^^^^^^^^

The function :func:`clusttext.clusttext.Clusttext.move_to_dir` organizes your files. For each category, a directory is created in which the files are copied.
Files that already exist are not overwritten, unless ``overwrite=True``.

.. code:: python

    # Copy the files
    cl.move_to_dir('c://temp//sorted')

    # Move the files
    cl.move_to_dir('c://temp//sorted', action='move')


.. include:: add_bottom.add
