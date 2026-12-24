Feature extraction converts each text into numbers, so that texts can be compared. The method is set during initialization.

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


Bag of words
##############

With bag of words (*bow*), the features are the number of times that each word occurs in the text. Stopwords and words with fewer than 3 letters are ignored.
Documents are thus similar if they contain the same words. A collection of documents easily contains thousands of different words.
The word counts are therefore reduced to a limited number of components, which is comparable to PCA.

.. code:: python

    cl = Clusttext(method='bow', n_components=50)

The number of components has a large effect on the clusters. If you have an indication of the number of topics, set ``n_components`` to about that number.
See the performance section for a comparison.


TF-IDF
##############

Term Frequency-Inverse Document Frequency (*tfidf*) is similar to bag of words, but words that occur in many documents get a lower weight. More weight is thus given to the words that make a document different from the others.

.. code:: python

    cl = Clusttext(method='tfidf', n_components=50)


Model2vec
##############

With word counts, the words *car* and *vehicle* have nothing in common. A pre-trained model has learned from large amounts of text that these words are similar.
`Model2vec <https://github.com/MinishLab/model2vec>`_ is a small and fast model for this purpose. It averages over all words in the text and there is no maximum length.

.. code:: python

    cl = Clusttext(method='model2vec')


BERT
##############

BERT models also take into account the context, such as *bank* in "river bank" and "savings bank". These models are slower, and require an additional installation:

.. code-block:: console

    pip install clusttext[bert]

.. code:: python

    cl = Clusttext(method='bert')

BERT models only read the first few hundred words of a text. In ``clusttext``, longer texts are divided into chunks for which the average is used. The entire text is therefore always used.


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
