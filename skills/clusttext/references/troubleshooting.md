# Troubleshooting

## Installation and models

| Problem | Cause | Solution |
| --- | --- | --- |
| `embedding="pca" is unknown`, `scatter('static')` fails, or there is no `categories_llm` | Release 0.1.0 on PyPI is older than these functions | `pip install git+https://github.com/erdogant/clusttext` |
| `method="bert" requires an additional package` | `sentence-transformers` is optional | `pip install clusttext[bert]` |
| Building `python-louvain` fails during the installation (Linux) | The `setuptools` of the system is used | Install in a new virtual environment |
| Model download hangs or is refused, with `xet` in the message | The network blocks the download server of Hugging Face | Set the environment variable `HF_HUB_DISABLE_XET=1` before starting Python |
| No internet connection | `model2vec` and `bert` need a download at first use | Use `method='tfidf'`, without `set_categories('topics')` or a list |

## Input

**`Directory does not exist: ...`** `fit_transform()` sees a single string as a directory. Use a list for texts or files: `cl.fit_transform([path1, path2])`.

**`No documents with text are found`** The files do not exist, have another extension than `ext`, or contain no text. Scanned PDF files contain only images and first need OCR.

**`No text found in <...>. This document is skipped.`** The results are shorter than the input. Use `results['document']` to match them, see `references/clustering.md`.

**`There are no results yet`** Run `fit_transform()` or `load()` first.

## Clusters

**All documents are in one cluster.** With fewer than `min_clust + 2` texts (5 by default) no clustering is done, with a warning. Add documents, lower `min_clust`, or use `split`.

**Too many clusters.** Lower `max_clust`, use `evaluate='silhouette'`, or lower `n_components` for `'tfidf'` and `'bow'`.

**Too few clusters, or clusters that mix subjects.** Increase `min_clust`, try another `method`, or use `split='chunk'` for long documents.

**`method=ward requires the distance metric to be Euclidean`** Use `cl.cluster(metric='cosine', linkage='average')`.

**Most documents have label -1.** `dbscan` and `hdbscan` see these as noise. Use `cluster_space='low'`, or `cluster='agglomerative'`.

**Results differ between runs.** `kmeans` starts at random positions, and names by an LLM can differ. The other methods, t-SNE and PCA use a fixed seed.

**The dendrogram returns `None`.** It is only available for `cluster='agglomerative'` with enough documents.

## Categories

**The names are gone.** `cluster()`, `fit_transform()` and `dendrogram(update_labels=True)` set the names back to the keywords and remove `categories_llm`. Name the clusters last.

**The names by the LLM are not used in `find()`, `predict()` or `move_to_dir()`.** Run `cl.set_categories(cl.set_categories('llm'))`.

**A category does not fit.** A list always gives the closest match. Check `cl.keywords()`, use a few words per category, or add categories.

**`categories="sport" is unknown`** One category is also a list: `['sport']`.

## LLM connection

| Message | Solution |
| --- | --- |
| `No connection with <...>` | Start the server. In LM Studio this is done in the Developer tab. Ollama uses port 11434 and not 1234. |
| `No models are available` | Download a model in LM Studio, or with `ollama pull`. Models of Ollama that run in the cloud are not selected automatically. |
| `Specify the parameter "model"` | Required for a cloud service. The message lists the available models. |
| `Error 401` or `403` | Check `password`, `username` or `headers`. |
| `No answer from <...> within ... seconds` | Increase `timeout`, use a smaller model, or lower `n_docs` and `n_chars`. |
| `The model gave no usable name` | Try a larger model. The keywords are used instead. |

Test the connection without clustering:

```python
from clusttext import LLM
llm = LLM(endpoint='http://localhost:1234/v1/chat/completions')
print(llm.get_available_models())
print(llm.prompt('Answer with one word: what is the capital of France?'))
```

## Plots

**`kind="8" is unknown`** The first argument of `scatter()` is the type of plot. Use `scatter(size=8)`.

**The html file can not be found.** Without a directory in `filepath`, it is stored in the temporary directory. Use a full path.

**No figure is visible.** Call `matplotlib.pyplot.show()` in a script, or save the figure with `filepath`.

## Speed

* `model2vec` is much faster than `bert`.
* Use `cluster()` to try other settings, because `fit_transform()` reads all files again.
* `scatter()` computes both t-SNE and PCA the first time. `scatter('static')` only uses the existing coordinates.

## Report a problem

Use https://github.com/erdogant/clusttext/issues, with the full traceback, the output of `pip show clusttext` and a small example.
