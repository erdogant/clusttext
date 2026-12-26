Changelog
=========

All notable changes to this project will be documented in this file.
This project adheres to `Semantic Versioning <http://semver.org/>`_.

[Unreleased]
------------

Added
"""""

* Empty Python project directory structure
* Cluster txt, md, pdf and docx files with the class ``Clusttext``
* Feature methods bow, tfidf, model2vec and bert
* Categories from keywords, known categories or own names
* Categories from a large language model with ``set_categories('llm')``, on your own computer or in the cloud
* Names of the LLM are stored in ``results['categories_llm']`` and do not overwrite ``results['categories']``
* Embedding with PCA: ``Clusttext(embedding='pca')``
* Static scatter plot with ``scatter('static')``
* Interactive scatter plot with t-SNE and PCA coordinates, and all results per document
* Interactive scatter plot, word clouds, find and predict
* Split long documents into chapters or chunks
* Documentation pages, and the script ``docs/make_figures.py`` to create the figures and result tables
* Extended documentation with the background of each method, and how to merge or expand clusters
* Independent function ``preprocessing``
* Agent Skill with references and examples, which is installed with ``clusttext install skill``
