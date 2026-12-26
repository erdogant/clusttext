This section describes how to use a readily fitted model for new unseen documents.

After the documents are clustered, new documents can be compared with these. This can be used to find documents about the same subject, to search with a sentence, or to predict the category of a new document.
The clusters do not change. The new document is pre-processed and converted into features in exactly the same manner as the clustered documents, and the distance to each of these documents is computed using the distance metric (default Euclidean).
The input can be a file, a directory, a text, or a list of these.

First, 400 news articles are clustered. The other articles in the data set are used as new documents.

.. code:: python

    import pandas as pd
    from clusttext import Clusttext

    # Load 400 news articles in 5 categories
    url = 'https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/test.jsonl'
    df = pd.read_json(url, lines=True)
    X, y = df['text'][:400].tolist(), df['label_text'][:400].values

    # Cluster the articles and name the clusters
    cl = Clusttext()
    results = cl.fit_transform(X)
    cl.set_categories(['sport', 'politics', 'business', 'tech', 'entertainment'])


Find similar documents
######################

The function :func:`clusttext.clusttext.Clusttext.find` returns the documents that are most similar to the input. This can be performed in two manners:

    * **k**: Based on the k-nearest neighbours.
    * **alpha**: Based on a threshold for the distance. This is the default.

If both *k* and *alpha* are specified, the union of the detected documents is taken. Set ``alpha=None`` to only use *k*.


k-nearest neighbour
********************

The k-nearest neighbour approach returns the k documents with the smallest distance to the input. The number of results is thus always the same, also when none of the documents is really similar.

.. code:: python

    # Article that is not used for the clustering
    out = cl.find(df['text'][401], k=8, alpha=None)

    # The key is the name of the input
    print(out['text_0'][['filename', 'category', 'distance', 'y_proba', 'idx']])
    #    filename  category  distance  y_proba  idx
    # 0  text_353  politics     0.865    0.016  353
    # 1  text_228  politics     0.884    0.020  228
    # 2  text_322      tech     0.900    0.024  322
    # 3  text_103      tech     0.912    0.028  103
    # 4  text_235  politics     0.923    0.032  235
    # 5  text_128  politics     0.935    0.037  128
    # 6  text_395      tech     0.937    0.038  395
    # 7   text_21  politics     0.943    0.041   21

    # Read the most similar article
    print(cl.results['text'][353])

    # Plot
    cl.plot_find()

.. |figF0| image:: ../figs/find.png

.. table:: Documents that are most similar to the input.
   :align: center

   +----------+
   | |figF0|  |
   +----------+

This article is about warnings on violent video games, and is thus related to both politics and technology. The similar articles are also in these two categories.

The columns of the output are:

    * *filename* and *pathname*: Name and location of the similar document.
    * *category*: Category of the similar document.
    * *distance*: Distance to the input. The lower the value, the more similar the documents are.
    * *y_proba*: Fraction of all distances that is smaller, as described below.
    * *idx*: Position of the document in ``cl.results``.


Distance threshold
********************

A distance of 0.9 has no meaning on its own. It depends on the documents whether this is a small or a large distance. The distances between all pairs of clustered documents are therefore used as a reference.
The value *y_proba* is the fraction of these distances that is smaller than the distance to the input. With ``alpha=0.05``, documents are returned for which the distance is among the smallest 5%.

The number of results is thus not fixed. Many documents are returned for a common subject, and none for a subject that is not present in the clustered documents.

.. code:: python

    out = cl.find(df['text'][401], alpha=0.05)

    # Number of similar documents
    print(len(out['text_0']))
    # 10

    # Categories of the similar documents
    print(out['text_0']['category'].value_counts())
    # politics    6
    # tech        4

.. |figF1| image:: ../figs/find_proba.png

.. table:: All documents, sorted on the distance to the input. The documents below the line are returned.
   :align: center

   +----------+
   | |figF1|  |
   +----------+

Use a lower *alpha* to be more strict, and a higher *alpha* to find more documents.

.. note::
    In ``clustimage``, alpha is based on a theoretical distribution that is fitted on the distances. For texts, this resulted in no similar documents in most cases. The fraction of the distances is therefore used directly, and is not a P-value.


Search with a sentence
######################

The input can also be a sentence, which can be used to search in your documents. With *model2vec* and *bert*, the search is based on the meaning. The words in the sentence do not need to occur in the documents.

.. code:: python

    out = cl.find('The striker scored twice in the final', k=5, alpha=None)
    print(out['text_0'][['filename', 'category', 'distance']])
    #    filename category  distance
    # 0  text_320    sport     0.929
    # 1  text_183    sport     0.939
    # 2   text_46    sport     0.942
    # 3  text_211    sport     1.000
    # 4  text_238    sport     1.014


Predict the category
######################

The function :func:`clusttext.clusttext.Clusttext.predict` assigns a new document to one of the categories. It returns the most common category among the k nearest documents (default is 5). In case of a tie, the category of the nearest document is taken.

.. code:: python

    cl.predict(df['text'][400:405].tolist())
    #   filename       category  share  distance
    # 0   text_0  entertainment    0.6     0.897
    # 1   text_1       politics    0.6     0.897
    # 2   text_2       business    1.0     0.645
    # 3   text_3          sport    1.0     0.797
    # 4   text_4           tech    1.0     0.732

    # A path to a file is also possible
    # cl.predict('c://temp//new_document.pdf')

The *share* is the fraction of the nearest documents with this category, and shows how certain the prediction is. The *distance* is the average distance to these documents.
For the 200 articles that are not used for the clustering, the following accuracy is found:

.. csv-table::
   :file: tables/predict.csv
   :header-rows: 1

When all 5 nearest documents have the same category, the prediction is almost always correct. Predictions with a share of 0.6 or lower should be checked.

.. note::
    A prediction is always one of the existing categories. If your new documents are about new subjects, run ``fit_transform`` again on all documents.


.. include:: add_bottom.add
