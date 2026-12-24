This section describes how to compare new documents with the documents that are clustered. The input can be a file, a directory, a text, or a list of these.

.. code:: python

    import pandas as pd
    from clusttext import Clusttext

    # Load 400 news articles in 5 categories
    url = 'https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/test.jsonl'
    df = pd.read_json(url, lines=True)
    X, y = df['text'][:400].tolist(), df['label_text'][:400].values

    cl = Clusttext()
    results = cl.fit_transform(X)
    cl.set_categories(['sport', 'politics', 'business', 'tech', 'entertainment'])


Find similar documents
######################

The function :func:`clusttext.clusttext.Clusttext.find` returns the documents that are most similar to the input, in two manners:

    * **k**: The k nearest documents.
    * **alpha**: All documents that are closer than a fraction of all distances between the clustered documents. With ``alpha=0.05``, the distance to the input is among the smallest 5%. This is the default.

If both are specified, documents are returned that satisfy at least one of them. Set ``alpha=None`` to only use *k*.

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

    # Plot
    cl.plot_find()

.. |figF0| image:: ../figs/find.png

.. table:: Documents that are most similar to the input.
   :align: center

   +----------+
   | |figF0|  |
   +----------+

This article is about warnings on violent video games, and is thus related to both politics and technology.

The column *y_proba* is the fraction of all distances that is smaller. The lower the value, the more similar the documents are.

.. note::
    In ``clustimage``, alpha is based on a theoretical distribution that is fitted on the distances. For texts, this resulted in no similar documents in most cases. The fraction of the distances is therefore used directly.


Search with a sentence
######################

The input can also be a sentence, which can be used to search in your documents.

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

The function :func:`clusttext.clusttext.Clusttext.predict` returns the most common category among the k nearest documents.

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

The *share* is the fraction of the nearest documents with this category, and shows how certain the prediction is.
For the 200 articles that are not used for the clustering, the following accuracy is found:

.. csv-table::
   :file: tables/predict.csv
   :header-rows: 1

Predictions with a share of 0.6 or lower should thus be checked.


.. include:: add_bottom.add
