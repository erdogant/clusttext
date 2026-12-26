The quality of the clusters depends on the quality of the texts. Before the features are extracted, the text is therefore read from the files, long documents are optionally split, and the texts are cleaned.

The pre-processing has 3 steps that are executed in this order:

    1. Import the text from the files.
    2. Split long documents (user defined).
    3. Clean the texts.


Import files
##############

The files are read based on their extension. Each file type is handled in its own manner so that the result is always plain text:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Extension
     - Description
   * - txt
     - The encoding (UTF-8, UTF-16 or Windows-1252) is detected automatically.
   * - md
     - The headings are used when the document is split into chapters.
   * - pdf
     - The text layer is read, and words that are hyphenated over two lines are joined. Scanned PDF files contain images and no text. These are skipped with a warning.
   * - docx
     - The paragraphs and tables are read. The heading styles of Word are used when the document is split into chapters.

Use the parameter ``ext`` to only read specific file types, and ``black_list`` to exclude directories.

.. code:: python

    from clusttext import Clusttext

    # Only read Word and PDF files
    cl = Clusttext(ext=['docx', 'pdf'])

    # Exclude the directory "archive"
    results = cl.fit_transform('c://temp//documents', black_list=['archive'])

Pre-processing
##############

Texts often contain parts that say little about the subject, such as web addresses and e-mail addresses. These are removed by default.
Other steps, such as removing numbers or stopwords, can be useful for some data sets but can also remove information. These steps are therefore optional.

The function :func:`clusttext.preprocess.preprocessing` performs this step and can also be used on its own. The input is a single text or a list of texts.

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
    More cleaning is not always better. The models *model2vec* and *bert* are trained on natural sentences and work best on these. By default, only noise is therefore removed.
    The methods *bow* and *tfidf* always ignore the case, punctuation, numbers and stopwords.

To use other settings in the model, set these during initialization:

.. code:: python

    from clusttext import Clusttext

    cl = Clusttext(params_preprocessing={'remove_numbers': True, 'min_word_length': 3})

The original text is always kept. After ``fit_transform``, the original text is stored in ``cl.results['text']`` and the cleaned text in ``cl.results['clean']``. Compare both to check the settings.


Split long documents
####################

A long document can contain multiple topics. An annual report can for example describe the finances, the staff and new products. Without splitting, such a document is described with a single set of features, which is a mixture of all its topics. It will end up somewhere between the clusters.

With the parameter ``split``, each part of the document is clustered separately. In the scatter plot, each part is a separate dot, and the function ``documents()`` summarizes the categories per document.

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

**Which one to use?**

    * Use *None* for short documents, or when each document has one subject.
    * Use *chapter* for documents with a clear structure. The parts have a natural beginning and end, and thus mostly a single topic.
    * Use *chunk* for long documents without headings. A small ``chunk_size`` gives more detail, but a chunk should contain enough words to recognize the subject.

See the section *Long documents* in the :doc:`Examples <Examples>` for the effect of splitting on the results.


.. include:: add_bottom.add
