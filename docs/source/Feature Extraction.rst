Texts can not be compared directly by a computer. Feature extraction converts each text into a fixed number of values, so that documents with a similar content also have similar values.
The choice of the method determines what *similar* means: documents that use the same words, or documents that have the same meaning.

The method is set during initialization.

.. code:: python

    from clusttext import Clusttext

    cl = Clusttext(method='model2vec')

.. list-table::
   :header-rows: 1
   :widths: 18 47 35

   * - Method
     - Description
     - Download at first use
   * - 'bow'
     - Counts how often each word occurs.
     - None
   * - 'tfidf'
     - Counts words, but common words count less.
     - None
   * - 'model2vec'
     - Pre-trained model that captures the meaning of words. This is the default.
     - 30 MB (English) or 512 MB (other languages)
   * - 'bert'
     - Pre-trained model that also uses the context of words.
     - 90 MB (English)

The first two methods learn only from your own documents. These are easy to explain and do not need a download.
The last two methods use a model that is trained on large amounts of text. These also recognize documents that describe the same subject in different words.
The :doc:`Performance <Performance>` section contains a comparison and an advice on which method to use.

For all methods, the features of each document are scaled to the same length. A long and a short document about the same subject are therefore still similar.


Bag of words
##############

Bag of words (*bow*) is the most basic approach. The features are the number of times that each word occurs in the text, as if all words of the document are thrown into a bag. The order of the words is not used.
Stopwords such as "the" and "and", numbers, and words with fewer than 3 letters are ignored because these say little about the subject.

Documents are thus similar if they contain the same words. A collection of documents easily contains thousands of different words. The 400 news articles that are used in this documentation contain about 12.000 different words, while each article uses only a small part of these.
Clustering works poorly on so many features. The word counts are therefore reduced to a limited number of components, which is comparable to PCA. Words that often occur together, such as *film* and *actor*, end up in the same component.

.. code:: python

    cl = Clusttext(method='bow', n_components=50)

The number of components has a large effect on the clusters. With few components, only the main subjects remain. With many components, more details are included but also more noise. If you have an indication of the number of topics, set ``n_components`` to about that number.
See the :doc:`Performance <Performance>` section for a comparison.


TF-IDF
##############

A disadvantage of bag of words is that each word is equally important. In a collection of news articles, the word *year* occurs in most articles and does not help to separate the subjects, while the word *parliament* does.

Term Frequency-Inverse Document Frequency (*tfidf*) solves this by combining two values:

    * **Term frequency**: How often the word occurs in the document. The logarithm is used, because a word that occurs 20 times is not 20 times as important.
    * **Inverse document frequency**: A weight that is lower when the word occurs in more documents.

.. math::

    w_{t,d} = \left(1 + \ln(tf_{t,d})\right) \cdot \left(1 + \ln\frac{1 + N}{1 + df_t}\right)

where *tf* is the number of times that word *t* occurs in document *d*, *df* is the number of documents that contain the word, and *N* is the total number of documents.
More weight is thus given to the words that make a document different from the others. The weights are reduced to a limited number of components in the same manner as for bag of words.

.. code:: python

    cl = Clusttext(method='tfidf', n_components=50)

This weight is also used to determine the keywords of each cluster, whatever method is used for the features. See the :doc:`Categories <Categories>` section.


Model2vec
##############

With word counts, the words *car* and *vehicle* have nothing in common, just as *car* and *banana*. A pre-trained model has learned from large amounts of text which words are used in the same manner, and gives these words similar features.
`Model2vec <https://github.com/MinishLab/model2vec>`_ is a small and fast model for this purpose. The features of a document are the average over all its words, and there is no maximum length.

.. code:: python

    cl = Clusttext(method='model2vec')

    # Similarity between words. A value of 1 is the same, and 0 is not similar.
    feat = cl.extract_feat(['car', 'vehicle', 'banana'])
    print((feat @ feat.T).round(2))
    # [[1.   0.72 0.04]
    #  [0.72 1.   0.04]
    #  [0.04 0.04 1.  ]]

This is the default method because it does not need a GPU, works without knowing the number of topics, and can also compare a cluster with the name of a category.
A limitation is that each word always has the same features, whatever the context is.


BERT
##############

BERT models also take into account the context. The word *bank* has a different meaning in "river bank" and "savings bank", and will also get different features. These models are slower, and require an additional installation:

.. code-block:: console

    pip install clusttext[bert]

.. code:: python

    cl = Clusttext(method='bert')

BERT models only read the first few hundred words of a text and ignore the rest. In ``clusttext``, longer texts are divided into chunks for which the average is used. The entire text is therefore always used.


Languages and other models
##########################

The default language is English. For another language, set the parameter ``language``. This changes the stopwords, and a multilingual model is used for *model2vec* and *bert*. The multilingual model is only downloaded when it is needed.

.. code:: python

    from clusttext import Clusttext

    # Dutch texts about politics, football and cooking
    X = ['De minister en het kabinet praten over de nieuwe wet in de Tweede Kamer.',
         'De partij verloor zetels bij de verkiezingen voor het parlement.',
         'De premier kreeg vragen van de oppositie over de begroting.',
         'Ajax won de wedstrijd met drie doelpunten van de spits.',
         'De keeper stopte een penalty in de finale van de beker.',
         'De trainer wisselde de verdediger tijdens de voetbalwedstrijd.',
         'Bak de ui en knoflook in de pan met olijfolie.',
         'Voeg bloem, boter en suiker toe en zet het deeg in de oven.',
         'Laat de soep een uur koken met groenten en kruiden.']

    cl = Clusttext(language='dutch')
    results = cl.fit_transform(X)
    cl.set_categories(['sport', 'politiek', 'koken'])

    print(results['categories'])
    # ['politiek' 'politiek' 'politiek' 'sport' 'sport' 'sport' 'koken' 'koken' 'koken']

Any other model on `Hugging Face <https://huggingface.co>`_ that is made for *model2vec* or *sentence-transformers* (bert) can be used with the parameter ``model``.

.. code-block:: python

    cl = Clusttext(method='bert', model='sentence-transformers/all-mpnet-base-v2')


.. include:: add_bottom.add
