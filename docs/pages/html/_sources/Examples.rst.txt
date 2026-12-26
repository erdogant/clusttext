This section contains complete examples, from loading the documents to using the results. Examples of single functions can be found in the other sections.

News articles
#####################

In this example, 400 news articles of the BBC in 5 categories are clustered: business, entertainment, politics, sport and tech. The articles contain 370 words on average.
This data set is useful to learn how ``clusttext`` works, because the true categories are known. The categories are not used for the clustering, but only to check the results.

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

The function ``fit_transform`` performs all steps with the default settings. The features are extracted with *model2vec*, and the number of clusters is determined with the silhouette score.

.. code:: python

    # Initialize
    cl = Clusttext()

    # Pre-processing, feature extraction and clustering
    results = cl.fit_transform(X)

    # Compare the clusters with the true categories
    adjusted_rand_score(y, results['labels'])
    # 0.75

The agreement is measured with the adjusted Rand index, for which 1 is a perfect match with the true categories and 0 is random.


Describe the clusters
********************************

At this point, we know that there are 5 clusters but not what these are about. The keywords give a first impression.

.. code:: python

    for label, words in cl.keywords(n=5).items():
        print(label, list(words))

    # 0 ['mobile', 'technology', 'digital', 'users', 'people']
    # 1 ['labour', 'party', 'blair', 'government', 'election']
    # 2 ['shares', 'growth', 'economic', 'company', 'oil']
    # 3 ['film', 'actor', 'actress', 'award', 'awards']
    # 4 ['club', 'cup', 'win', 'game', 'match']

The clusters are easy to recognize. We can now give each cluster the best match from a list of categories.

.. code:: python

    cl.set_categories(['sport', 'politics', 'business', 'tech', 'entertainment'])
    # {0: 'tech', 1: 'politics', 2: 'business', 3: 'entertainment', 4: 'sport'}


Scatter plot
********************************

The scatter plot shows how the articles are related.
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

The five categories are clearly visible. Politics and business are close to each other because some subjects, such as the economy, belong to both.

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

For each cluster, the most typical article is the one that is closest to the center of the cluster. Reading these few articles is a quick manner to check the names of the clusters.

.. code:: python

    for idx in cl.results_unique['idx']:
        print(cl.results['categories'][idx], '-', cl.results['text'][idx][:50])

    # tech - format wars could  confuse users  technology firms
    # politics - more reforms ahead says milburn labour will contin
    # business - asia shares defy post-quake gloom indonesian  indi
    # entertainment - surprise win for anti-bush film michael moore s an
    # sport - moody joins up with england lewis moody has flown


Cluster evaluation
********************************

How certain are we about the 5 clusters? The evaluation plot shows the score for each number of clusters, and the dendrogram shows at which height the clusters are merged.

.. code:: python

    cl.clusteval.plot()
    cl.dendrogram()

.. |figE3| image:: ../figs/silhouette.png
.. |figE4| image:: ../figs/dendrogram.png

.. table:: Left: The number of clusters vs. silhouette scores. Right: Dendrogram.
   :align: center

   +----------+----------+
   | |figE3|  | |figE4|  |
   +----------+----------+

There is a clear peak at 5 clusters. See the :doc:`Cluster Evaluation <Cluster Evaluation>` section for other methods.


Predict new articles
********************************

The model can now be used for articles that it has not seen before.

.. code:: python

    X_new = df['text'][400:405].tolist()

    # Predict the category
    cl.predict(X_new)

    # Find the 5 most similar articles for each new article
    cl.find(X_new, k=5, alpha=None)
    cl.plot_find()

See the :doc:`Find/Predict <Find>` section for the output and the accuracy.


Compare two methods
********************************

The same articles can be clustered on the words with *tfidf*. No model needs to be downloaded in this case. When two methods that work differently result in similar clusters, it is more likely that the clusters are real.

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

Long documents often contain multiple topics. In this example, we create 200 reports with two chapters. Each chapter is a news article, and most reports therefore contain two different topics.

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

In this example, all documents in a directory are clustered, and copied into one directory per category. This is useful for a directory in which files are collected for years without any structure.
The original files are not changed.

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

    # Save the model, so that it can also be used for documents that are added later
    cl.save('c://temp//model.pkl')


Set the names of the documents
################################

If the input is a list of texts, the names are *text_0*, *text_1*, and so on. With a pandas DataFrame, you can provide your own names in the index. The first column should contain the texts.
This is useful if the texts are stored in a table or database.

.. code:: python

    import pandas as pd
    from clusttext import Clusttext

    # The articles that are loaded in the first example
    names = [f'article_{i}' for i in range(len(X))]
    data = pd.DataFrame({'text': X}, index=names)

    cl = Clusttext()
    results = cl.fit_transform(data)

    # The names are used in the results and in the plots
    print(results['filenames'][:3])
    # ['article_0' 'article_1' 'article_2']


Extract the documents of a cluster
####################################

All results are stored in a dictionary with one value per document, and can be used for your own analysis.

.. code:: python

    import matplotlib.pyplot as plt

    # Select the documents with cluster label 0
    Iloc = cl.results['labels'] == 0
    names = cl.results['filenames'][Iloc]
    texts = cl.results['text'][Iloc]

    # Make your own plot
    xycoord = cl.results['xycoord']
    plt.figure()
    plt.scatter(xycoord[:, 0], xycoord[:, 1], color='lightgrey')
    plt.scatter(xycoord[Iloc, 0], xycoord[Iloc, 1])
    plt.title('Cluster 0')

    # Store all results in a csv file
    table = pd.DataFrame({key: cl.results[key] for key in ['filenames', 'labels', 'categories', 'text']})
    table.to_csv('clusters.csv', index=False)


Breaking up the steps
########################################

Instead of using the all-in-one functionality ``fit_transform()``, it is also possible to break up the steps. This gives more control, for example to add your own features. Each step uses the output of the previous step, and the results are stored in ``cl.results``.

.. code:: python

    from clusttext import Clusttext

    # Initialize
    cl = Clusttext()

    # Read and clean the texts
    cl.results = cl.import_data(X)

    # Extract features
    cl.results['feat'] = cl.extract_feat(cl.results['clean'])

    # Compute the coordinates for the scatter plot
    cl.results['xycoord'] = cl.embedding(cl.results['feat'])

    # Cluster. This also sets the categories to the keywords.
    labels = cl.cluster()

    # Or all in one run
    # results = cl.fit_transform(X)

    # The results can be used as usual
    cl.scatter()
    cl.plot_wordcloud()


.. include:: add_bottom.add
