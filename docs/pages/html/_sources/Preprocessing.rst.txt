Before the features are extracted, the texts are cleaned and long documents are optionally split.

Pre-processing
##############

The function :func:`clusttext.preprocess.preprocessing` can be used on its own. The input is a single text or a list of texts.

.. code:: python

    from clusttext import preprocessing

    text = 'Visit https://erdogant.github.io for 25 Examples, or mail to info@example.com'

    preprocessing(text)
    # 'Visit for 25 Examples, or mail to'

    preprocessing(text, lowercase=True, remove_numbers=True)
    # 'visit for examples, or mail to'

    preprocessing(text, remove_stopwords=True, remove_punctuation=True)
    # 'Visit 25 Examples mail'

The following parameters can be set:

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Default
     - Description
   * - lowercase
     - False
     - Convert to lowercase.
   * - remove_urls
     - True
     - Remove web addresses.
   * - remove_emails
     - True
     - Remove e-mail addresses.
   * - remove_numbers
     - False
     - Remove all digits.
   * - remove_punctuation
     - False
     - Replace everything that is not a letter, digit or white space with a space.
   * - remove_stopwords
     - False
     - Remove common words, such as "the" and "and".
   * - min_word_length
     - 1
     - Remove words with fewer characters.
   * - language
     - 'english'
     - Language of the stopwords.

.. note::
    By default, only noise is removed because the models *model2vec* and *bert* work best on natural sentences.
    The methods *bow* and *tfidf* always ignore the case, punctuation, numbers and stopwords.

To use other settings in the model, set these during initialization:

.. code:: python

    from clusttext import Clusttext

    cl = Clusttext(params_preprocessing={'remove_numbers': True, 'min_word_length': 3})


Split long documents
####################

A long document can contain multiple topics. Without splitting, such a document is described with a single set of features and it will end up somewhere between the clusters.
With the parameter ``split``, each part of the document is clustered separately. In the scatter plot, each part is a separate dot.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - split
     - Description
   * - None
     - Do not split (default).
   * - 'chapter'
     - Split at the headings. These are the headings in Word and markdown files, and lines such as "Chapter 2" or "3. Results" in all other files. Chapters with fewer than 20 words are joined with the next chapter. A document without headings is not split.
   * - 'chunk'
     - Split into chunks of whole sentences. The maximum number of words is set with ``chunk_size``.

.. code:: python

    # Each chapter is clustered separately
    cl = Clusttext(split='chapter')

    # Each chunk contains at most 300 words
    cl = Clusttext(split='chunk', chunk_size=300)

See the examples section for the effect of splitting on the results.


.. include:: add_bottom.add
