---
name: clusttext
description: Use this skill when working with clusttext, a Python library that clusters text, markdown, PDF and Word documents on their content. Covers grouping documents or texts by topic, naming clusters with keywords, known categories or an LLM (LM Studio, Ollama, cloud), scatter plots and word clouds, finding similar documents, predicting the category of new documents, and sorting files into directories.
---

# clusttext

## Overview

`clusttext` groups documents that are similar in content. No labels are needed. It reads `.txt`, `.md`, `.pdf` and `.docx` files or a list of texts, determines the number of clusters, and gives each cluster a name. New documents can then be compared with the clustered ones.

Everything is done with one class, `Clusttext`. `fit_transform()` runs all steps, and the other functions use its results.

## When to use this skill

* Group a directory of documents, or a list of texts, by topic.
* Name or describe clusters of documents.
* Plot how documents are related.
* Search documents with a sentence or an example document.
* Predict the category of new documents from documents that are already clustered.
* Sort files into one directory per topic.
* Debug code that imports `clusttext`.

Do not use it to train a classifier on labeled data, for images (see `clustimage`), or for scanned PDF files without OCR.

## Installation

```bash
pip install clusttext          # Python >= 3.10
pip install clusttext[bert]    # only for method='bert'
pip install hdbscan            # only for cluster='hdbscan'
```

Release 0.1.0 on PyPI does not contain `embedding='pca'`, `scatter('static')` and `results['categories_llm']`. If these are missing, install from source:

```bash
pip install git+https://github.com/erdogant/clusttext
```

## Quick start

```python
from clusttext import Clusttext

cl = Clusttext()
results = cl.fit_transform('path/to/documents')   # or a list of texts

results['labels']       # cluster label per document
results['categories']   # name of the cluster per document
cl.keywords(n=5)        # the words that describe each cluster best

cl.scatter('static', filepath='scatter.png')      # image
cl.scatter()                                      # interactive, opens the browser
```

`X, y = cl.import_example()` downloads 500 messages about five topics to experiment with.

## Workflow

1. **Load and cluster.** `fit_transform(X)`, with a directory, a list of paths, a list of texts, or a DataFrame with the texts in the first column.
2. **Inspect.** Look at `keywords()`, `unique()` (most typical document per cluster) and `scatter()`. Do this before you trust the clusters.
3. **Adjust.** Try `cluster(...)` with other settings, which does not read the files again. For another `method`, create a new `Clusttext`.
4. **Name.** `set_categories(...)`, see below. Clustering again resets the names, so do this last.
5. **Use.** `find()`, `predict()`, `documents()`, `move_to_dir()` or `save()`.

### Which method

| Situation | Use |
| --- | --- |
| Default, number of topics is unknown | `Clusttext()`, which is `method='model2vec'` |
| Rough number of topics is known | `Clusttext(method='tfidf', n_components=<that number>)` |
| Context of words matters, speed does not | `Clusttext(method='bert')` |
| No internet connection to download a model | `method='tfidf'` or `method='bow'` |
| Another language than English | `Clusttext(language='dutch')` |
| Long documents about multiple subjects | `Clusttext(split='chapter')` or `Clusttext(split='chunk', chunk_size=300)` |

### Which names

| Goal | Use |
| --- | --- |
| Quick description (default) | `set_categories('keywords')` |
| The possible categories are known | `set_categories(['invoice', 'contract'])` |
| General topics | `set_categories('topics')` |
| Readable names by a language model | `set_categories('llm')` |
| Own name per cluster label | `set_categories({0: 'invoice'})` |

`set_categories('llm')` stores the names in `results['categories_llm']` and leaves `results['categories']` as it is. To use them everywhere:

```python
names = cl.set_categories('llm')
cl.set_categories(names)
```

## API

| Function | Purpose | Reference |
| --- | --- | --- |
| `Clusttext(...)`, `fit_transform()`, `cluster()` | Cluster documents | `references/clustering.md` |
| `keywords()`, `unique()`, `dendrogram()` | Describe the clusters | `references/clustering.md` |
| `set_categories()`, `LLM(...)` | Name the clusters | `references/categories.md` |
| `scatter()`, `plot_wordcloud()` | Plots | `references/plots.md` |
| `find()`, `plot_find()`, `predict()` | Compare new documents | `references/find_and_predict.md` |
| `documents()`, `move_to_dir()`, `save()`, `load()` | Summarize, organize and store | `references/organize_and_save.md` |

Also available from `clusttext`: `preprocessing`, `listdir`, `import_example` and `set_logger`.

## Rules to follow

* **Ask before sending documents away.** `set_categories('llm')` sends parts of the documents to the endpoint. The default is the user's own computer. Only use a cloud endpoint if the user wants that. All other functions process the documents locally.
* **Never write an API key in the code.** Read it from an environment variable: `password=os.environ['OPENAI_API_KEY']`.
* **Do not open a browser on a server.** Use `cl.scatter(showfig=False, filepath='/full/path/plot.html')`.
* **Prefer `action='copy'`** in `move_to_dir()`, which is the default. Only use `'move'` if the user asks for it.
* **Only load pickle files that are trusted** with `load()`.
* **A list of categories always gives a match**, even if none of them fit. Check with `keywords()`.

## Examples

These scripts can be executed as they are, except that `name_with_llm.py` needs a running LLM server.

* `examples/cluster_documents.py`: cluster, describe, plot and name
* `examples/name_with_llm.py`: names by a local or cloud model
* `examples/find_and_predict.py`: search, predict, save and load
* `examples/organize_files.py`: split long files, and sort files into directories

## Troubleshooting

See `references/troubleshooting.md` for error messages and unexpected results.

Full documentation: https://erdogant.github.io/clusttext
