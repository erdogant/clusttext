A cluster label is only a number. The function :func:`clusttext.clusttext.Clusttext.set_categories` gives each cluster a name.
This is done with word statistics or with the small embedding model. A large language model is not needed.

.. code:: python

    import pandas as pd
    from clusttext import Clusttext

    # Load 400 news articles in 5 categories
    url = 'https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/test.jsonl'
    df = pd.read_json(url, lines=True)
    X, y = df['text'][:400].tolist(), df['label_text'][:400].values

    cl = Clusttext()
    results = cl.fit_transform(X)


Keywords
##############

By default, the category consists of the three words that describe the cluster best. The score of a word is the average TF-IDF in the cluster minus the average in all other clusters.
A high score is thus for words that are used frequently inside the cluster but not outside the cluster.

.. code:: python

    cl.set_categories('keywords')
    # {0: 'mobile, technology, digital',
    #  1: 'labour, party, blair',
    #  2: 'shares, growth, economic',
    #  3: 'film, actor, actress',
    #  4: 'club, cup, win'}

    # The scores of the best words per cluster
    cl.keywords(n=3)
    # {0: {'mobile': 0.035, 'technology': 0.035, 'digital': 0.032},
    #  1: {'labour': 0.044, 'party': 0.042, 'blair': 0.039},
    #  ...


Word clouds
##############

The keywords can be shown as word clouds. The larger the word, the better it describes the cluster.

.. code:: python

    cl.set_categories(['sport', 'politics', 'business', 'tech', 'entertainment'])
    cl.plot_wordcloud()

.. |figCA0| image:: ../figs/wordcloud.png

.. table:: Word cloud per cluster.
   :align: center

   +----------+
   | |figCA0| |
   +----------+


Known categories
################

If you know which categories to expect, provide these as a list. Each cluster gets the category that is closest in meaning, which is determined with the embedding model.
You do not need example documents.

.. code:: python

    cl.set_categories(['sport', 'politics', 'business', 'tech', 'entertainment'])
    # {0: 'tech', 1: 'politics', 2: 'business', 3: 'entertainment', 4: 'sport'}

    # Compare with the true categories
    pd.crosstab(y, results['categories'])
    #                business  entertainment  politics  sport  tech
    # business             73              0        10      2     5
    # entertainment         0             72         5      0     4
    # politics             10              1        48      0     0
    # sport                 0              0         4     93     0
    # tech                  4              0         2      1    66

All 5 clusters got the correct name, and 88% of the articles are in the correct category.

.. note::
    There is always a closest category, even if none of the categories fit. Check the keywords if you are not sure.


General topics
##############

If you do not know which categories to expect, use the built-in list of 17 general topics. This list is based on the `IPTC Media Topics <https://iptc.org/standards/media-topics/>`_, a standard for news.

.. code:: python

    cl.set_categories('topics')
    # {0: 'science and technology',
    #  1: 'politics and government',
    #  2: 'economy, business and finance',
    #  3: 'arts, culture, entertainment and media',
    #  4: 'sport'}


Own names
##############

Finally, you can name the clusters yourself. Clusters that are not mentioned keep their name.

.. code:: python

    cl.set_categories({0: 'gadgets', 3: 'movies'})

The names are used in the scatter plot, and in the functions ``find``, ``predict``, ``documents`` and ``move_to_dir``.


.. include:: add_bottom.add
