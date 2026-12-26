Performance
''''''''''''''''''''''

There is no method that is best for all documents. The results depend among others on the length of the texts, the language, and how different the subjects are.
This section compares the methods on a data set for which the true categories are known, and gives advice on which method to use.

To compare the methods in ``clusttext``, 2225 news articles of the BBC are used in 5 categories. The articles are divided into 5 groups. In each group, 300 articles are clustered and the category is predicted for the other 145 articles.
The true categories are only used to compute the scores. Default settings are used unless mentioned otherwise.

Comparison of methods
#####################

.. csv-table::
   :file: tables/performance.csv
   :header-rows: 1

* **Number of clusters**: One value for each of the 5 groups. The true number of categories is 5.
* **Agreement**: The adjusted Rand index between the clusters and the true categories. A value of 1 is a perfect match and 0 is random. The lowest and highest score of the 5 groups are shown between brackets.
* **Correct prediction**: Fraction of the new articles for which the correct category is predicted.

.. |figP0| image:: ../figs/performance.png

.. table:: Agreement per method.
   :align: center

   +----------+
   | |figP0|  |
   +----------+


The number of clusters shows whether a method detects the right level of detail, and the agreement shows whether the right articles are grouped together. Both are needed. With 24 clusters, each cluster can contain a single subject, but the agreement is low because each category is divided over many clusters.

Which method to use?
####################

* **You have an indication of the number of topics**: Use *tfidf* and set ``n_components`` to about that number. This gave the best and most stable results. Note that ``n_components=5`` is the true number of categories in this data set, and that the number of clusters will mostly follow this value.
* **You do not know the number of topics**: Use *model2vec* (default), or *bert* if speed is less important. The number of clusters was close to the true number in most groups.
* **Word counts with the default settings**: The results of *bow* and *tfidf* with 50 components vary strongly between the groups. Try different values for ``n_components``.

The differences between the groups are large. It is therefore advised to try more than one method on your own documents, and to inspect the clusters with ``scatter()`` and ``keywords()``.
These results are based on short English news articles, and can be different for other types of documents.


Code
##############

The comparison is part of the script ``docs/make_figures.py``, and is created with the following function:

.. literalinclude:: ../make_figures.py
   :pyobject: performance


.. include:: add_bottom.add
