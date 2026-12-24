News articles
#####################

In this example, 400 news articles in 5 categories are clustered: business, entertainment, politics, sport and tech. The categories are only used to check the results.

Load data set
********************************

.. code:: python

    import pandas as pd
    from sklearn.metrics import adjusted_rand_score
    from clusttext import Clusttext

    # Load 400 news articles in 5 categories
    url = 'https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/test.jsonl'
    df = pd.read_json(url, lines=True)
    X, y = df['text'][:400].tolist(), df['label_text'][:400].values


Cluster the articles
********************************

.. code:: python

    # Initialize
    cl = Clusttext()

    # Pre-processing, feature extraction and clustering
    results = cl.fit_transform(X)

    # Compare the clusters with the true categories
    adjusted_rand_score(y, results['labels'])
    # 0.75

    # Name the clusters
    cl.set_categories(['sport', 'politics', 'business', 'tech', 'entertainment'])


Scatter plot
********************************

Each dot is an article and the color is the category. Articles that are close to each other have a similar content.
Hover over a dot to see the name, category and first part of the text. Click on a dot to see all its results, such as the cluster label, the categories and the categories of the LLM.
These results can also be used in the menus on the left, for example to color or filter the dots. The buttons at the top switch between the t-SNE and PCA coordinates. All coordinates are scaled between 0 and 1.

.. code:: python

    cl.scatter()

    # Light theme and larger dots
    cl.scatter(dark_mode=False, size=8)

.. |figE0| image:: ../figs/scatter_model2vec.png

.. table:: Interactive scatter plot of 400 news articles.
   :align: center

   +----------+
   | |figE0|  |
   +----------+

Use a static scatter plot for a report or paper. This is a matplotlib figure that is created with `scatterd <https://github.com/erdogant/scatterd>`_.

.. code:: python

    fig, ax = cl.scatter('static')

    # Save the figure
    cl.scatter('static', filepath='c://temp//scatter.png')

    # All parameters of scatterd can be used
    cl.scatter('static', density=True, legend=False)

.. |figE2| image:: ../figs/scatter_static.png

.. table:: Static scatter plot of 400 news articles.
   :align: center

   +----------+
   | |figE2|  |
   +----------+


Name the clusters with an LLM
********************************

A large language model (LLM) can think of a name for each cluster. This example requires `LM Studio <https://lmstudio.ai>`_ on your own computer. Other services are described in the section :ref:`large_language_model`.

.. code:: python

    from clusttext import LLM

    # Look up the available models
    LLM(endpoint='http://localhost:1234/v1/').get_available_models()

    cl.set_categories('llm', endpoint='http://localhost:1234/v1/chat/completions', model='openai/gpt-oss-20b')

    # The other categories do not change
    print(cl.results['categories_llm'])
    print(cl.results['categories'])


Typical article per cluster
********************************

.. code:: python

    for idx in cl.results_unique['idx']:
        print(cl.results['categories'][idx], '-', cl.results['text'][idx][:60])


Compare two methods
********************************

The same articles can be clustered on the words with *tfidf*. No model needs to be downloaded in this case.

.. code:: python

    cl_tfidf = Clusttext(method='tfidf')
    cl_tfidf.fit_transform(X)
    cl_tfidf.scatter(filepath='tfidf.html', dark_mode=False)

.. |figE1| image:: ../figs/scatter_tfidf.png

.. table:: Scatter plot with the method tfidf.
   :align: center

   +----------+
   | |figE1|  |
   +----------+

A comparison between all methods can be found in the performance section.


Long documents
#####################

In this example, we create 200 reports with two chapters. Each chapter is a news article, and most reports therefore contain two different topics.

.. code:: python

    reports = [f'# Report\n\n## Chapter 1\n{a}\n\n## Chapter 2\n{b}' for a, b in zip(X[:200], X[200:])]

    # The true categories of the first 3 reports
    print(list(zip(y[:3], y[200:203])))
    # [('entertainment', 'sport'), ('sport', 'sport'), ('business', 'entertainment')]

Without splitting, 17 clusters are detected because many combinations of topics exist. After splitting on the chapters, the 5 categories are found.

.. code:: python

    known = ['sport', 'politics', 'business', 'tech', 'entertainment']

    # Without splitting
    cl = Clusttext()
    results = cl.fit_transform(reports)
    print(len(set(results['labels'])))
    # 17

    # Split on the chapters
    cl = Clusttext(split='chapter')
    results = cl.fit_transform(reports)
    cl.set_categories(known)
    print(len(set(results['labels'])))
    # 5

    # Each chapter is a separate item
    print(results['filenames'][:3])
    # ['text_0 [1]' 'text_0 [2]' 'text_1 [1]']

The function :func:`clusttext.clusttext.Clusttext.documents` shows the share of each category per document. The first 3 reports match with the true categories.

.. code:: python

    cl.documents().head(3).drop(columns='pathname')
    #           main_category  business  entertainment  politics  sport  tech
    # document
    # 0         entertainment       0.0            0.5       0.0    0.5   0.0
    # 1                 sport       0.0            0.0       0.0    1.0   0.0
    # 2              business       0.5            0.5       0.0    0.0   0.0

If a document has no chapters, it can be split into chunks. With chunks of at most 150 words, the same 5 categories are found.

.. code:: python

    cl = Clusttext(split='chunk', chunk_size=150)
    results = cl.fit_transform(reports)
    print(len(set(results['labels'])))
    # 5


Organize files
#####################

In this example, all documents in a directory are clustered, and copied into one directory per category.

.. code:: python

    from clusttext import Clusttext

    cl = Clusttext()
    cl.fit_transform('c://temp//documents')

    # Look at the clusters
    cl.scatter()
    cl.keywords()

    # Name the clusters
    cl.set_categories({0: 'invoices', 1: 'contracts', 2: 'reports'})

    # Copy the files
    cl.move_to_dir('c://temp//sorted')

    # Predict the category of a new document
    cl.predict('c://temp//new_document.pdf')


.. include:: add_bottom.add
