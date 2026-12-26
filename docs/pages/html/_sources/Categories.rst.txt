Clustering results in cluster labels, but a label is only a number and does not tell what the documents have in common. For images, a quick look at the cluster is mostly enough. For texts, it would require reading the documents.
The function :func:`clusttext.clusttext.Clusttext.set_categories` therefore gives each cluster a name. There are five manners to do this:

.. list-table::
   :header-rows: 1
   :widths: 25 40 35

   * - Input
     - Name of the cluster
     - Use it when
   * - 'keywords'
     - The three words that describe the cluster best. This is the default.
     - You want to explore the clusters.
   * - A list
     - The best match with your list of known categories.
     - You know which categories to expect.
   * - 'topics'
     - The best match with 17 general topics.
     - You want broad subjects, without making a list.
   * - 'llm'
     - A name given by a large language model.
     - You want a readable name, and have access to a model.
   * - A dictionary
     - Your own name per cluster label.
     - You have inspected the clusters.

The first three use word statistics or the small embedding model. A large language model is not needed. The names do not change the clusters, and can be changed as often as you like.

This section uses 400 news articles to show each of these.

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
A high score is thus for words that are used frequently inside the cluster but not outside the cluster. Words that are common in all documents get a low score, even if these are used often.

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

Three words are sometimes not enough to understand a cluster. A word cloud shows up to 50 keywords per cluster. The larger the word, the better it describes the cluster.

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
For each cluster, the average of its features is compared with the features of the category names. You do not need example documents.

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
    Clusters with the same closest category are combined into one category. A few words, such as "sport and games", often work better than one word.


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


.. _large_language_model:

Large language model
####################

Keywords are not always easy to read, and a list of categories requires that you know the subjects. A large language model (LLM) can think of a name for each cluster. The model reads the keywords and the most typical documents of the cluster, and the names that are already used for other clusters.
By default, a connection is made with `LM Studio <https://lmstudio.ai>`_ on your own computer. The model that is loaded is used automatically.

.. code:: python

    from clusttext import LLM

    # LM Studio, with a lookup of the available models
    LLM(endpoint='http://localhost:1234/v1/').get_available_models()

    # Use the model that is loaded in LM Studio at http://localhost:1234/v1/chat/completions
    cl.set_categories('llm')

    # Or choose the model
    cl.set_categories('llm', endpoint='http://localhost:1234/v1/chat/completions', model='openai/gpt-oss-20b')

    # Example of the names by a small model (Qwen2.5-1.5B-Instruct)
    # {0: 'Electronic industry',
    #  1: 'Party Politics',
    #  2: 'growth economics',
    #  3: 'Film Awards',
    #  4: 'sports'}

    # Read more documents per cluster, and a larger part of each document
    cl.set_categories('llm', n_docs=5, n_chars=2000)


Results of the LLM
^^^^^^^^^^^^^^^^^^

The names are stored in ``cl.results['categories_llm']``. The names in ``cl.results['categories']`` do not change, so that both can be compared.

.. code:: python

    pd.crosstab(cl.results['categories'], cl.results['categories_llm'])

    # Both names are shown in the interactive scatter plot
    cl.scatter()

    # Color the dots of the static scatter plot on the names of the LLM
    cl.scatter('static', labels=cl.results['categories_llm'])

The functions ``find``, ``predict``, ``documents`` and ``move_to_dir`` use the names in ``categories``. Use the names of the LLM in these functions as following:

.. code:: python

    names = cl.set_categories('llm')
    cl.set_categories(names)

The names of the LLM are removed when you cluster again, because these belong to the previous clusters.


Other services
^^^^^^^^^^^^^^

All services with an OpenAI-compatible API can be used, such as Ollama, llama.cpp, vLLM and most cloud services. This example is for Ollama, which uses another port than LM Studio:

.. code:: python

    endpoint = 'http://localhost:11434/v1/chat/completions'
    LLM(endpoint=endpoint).get_available_models()

    cl.set_categories('llm', endpoint=endpoint, model='llama3.2')

For a cloud service, the name of the model is required, and usually a login. The login is not stored when you save the model.

.. code:: python

    import os

    # API key
    cl.set_categories('llm', endpoint='https://api.openai.com/v1/chat/completions', model='...', password=os.environ['OPENAI_API_KEY'])

    # Username and password
    cl.set_categories('llm', endpoint='https://my-server.com/v1/chat/completions', model='...', username='...', password='...')

    # Another type of login, such as the api-key of Azure
    cl.set_categories('llm', endpoint='https://my-name.openai.azure.com/openai/v1/chat/completions', model='...', headers={'api-key': '...'})

Additional settings of the model are set with ``params``, such as ``params={'temperature': 0}``. Which settings are allowed depends on the model.

.. note::
    Parts of your documents are sent to the endpoint. Use a model on your own computer if the documents are confidential.
    The names can differ between runs.


Own names
##############

Finally, you can name the clusters yourself. Look at the keywords, the word clouds and the most typical documents, and provide a dictionary with the cluster label and the name. Clusters that are not mentioned keep their name.

.. code:: python

    cl.set_categories({0: 'gadgets', 3: 'movies'})

The names are stored in ``cl.results['categories']``. These are used in the scatter plot, and in the functions ``find``, ``predict``, ``documents`` and ``move_to_dir``.


.. include:: add_bottom.add
