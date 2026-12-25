# Cluster documents

Example: `examples/cluster_documents.py`

## Clusttext

```python
Clusttext(method='model2vec', embedding='tsne', language='english', model=None, split=None, chunk_size=300,
          n_components=50, params_preprocessing=None, ext=('txt', 'md', 'pdf', 'docx'), verbose='info')
```

| Parameter | Description |
| --- | --- |
| `method` | `'model2vec'`: small model that captures meaning. `'bert'`: also uses the context, slower. `'tfidf'` and `'bow'`: word counts, no download. |
| `embedding` | Coordinates of the scatter plot: `'tsne'`, `'pca'`, or `None` for the first two features. |
| `language` | Sets the stopwords. Any language other than `'english'` uses a multilingual model. |
| `model` | Name of another model on Hugging Face that is made for `method`. |
| `split` | `None`, `'chapter'` (at the headings) or `'chunk'` (whole sentences). Each part is clustered separately. |
| `chunk_size` | Maximum number of words per chunk. |
| `n_components` | Only for `'bow'` and `'tfidf'`. Has a large effect: a lower value gives fewer and broader clusters. |
| `params_preprocessing` | Parameters of `preprocessing()`, such as `{'remove_numbers': True, 'min_word_length': 3}`. |
| `ext` | Extensions to read from a directory. |
| `verbose` | `'silent'`, `'error'`, `'warning'`, `'info'` or `'debug'`. |

Models are downloaded at first use: 30 MB for `model2vec` and 90 MB for `bert` in English, and 512 MB for the multilingual `model2vec`.

## fit_transform

```python
cl.fit_transform(X, cluster='agglomerative', evaluate='silhouette', metric='euclidean', linkage='ward',
                 min_clust=3, max_clust=25, cluster_space=None, black_list=None, recursive=True)
```

`X` is one of:

* a path to a directory (subdirectories are included, unless `recursive=False` or listed in `black_list`)
* a list of paths, or a list of texts
* a DataFrame: the first column contains the texts, and the index contains the names

A single string is seen as a directory. Use `[text]` for one text.

It returns `cl.results`, a dict of arrays with one item per document, or per part when documents are split:

| Key | Content |
| --- | --- |
| `labels` | Cluster label. `-1` is noise, only for `dbscan` and `hdbscan`. |
| `categories` | Name of the cluster. |
| `categories_llm` | Name by the LLM. Only after `set_categories('llm')`. |
| `filenames`, `pathnames` | Name and path. The path is `None` if the input is text. |
| `document` | Number of the document. Parts of one document have the same number. |
| `text`, `clean` | Text before and after pre-processing. |
| `feat`, `xycoord` | Features, and x,y coordinates. |

Files without text are skipped, so the results can be shorter than the input. Use `results['document']` to match the results with the input: when `X` is a list of texts, it is the position in `X`.

```python
df['cluster'] = pd.Series(results['labels'], index=df.index[results['document']])   # without split
```

## cluster

```python
cl.cluster(cluster='agglomerative', evaluate='silhouette', metric='euclidean', linkage='ward',
           min_clust=3, max_clust=25, cluster_space=None)
```

Clusters again without reading the files. It returns the labels, and sets the categories back to the keywords.

| Parameter | Options |
| --- | --- |
| `cluster` | `'agglomerative'`, `'kmeans'`, `'dbscan'`, `'hdbscan'` |
| `evaluate` | `'silhouette'`, `'dbindex'`, `'derivative'` |
| `metric` | `'euclidean'`, `'cosine'`, ... With `'cosine'` also change `linkage`, because `'ward'` requires `'euclidean'`. |
| `linkage` | `'ward'`, `'single'`, `'complete'`, `'average'`, `'weighted'`, `'centroid'`, `'median'` |
| `cluster_space` | `'high'`: on the features. `'low'`: on the x,y coordinates. `None`: `'low'` for word counts, `'high'` for models. |

* `dbscan` works best with `cluster_space='low'`.
* `dbindex` often selects the maximum number of clusters. Start with `silhouette`.
* The features have length 1, so euclidean and cosine distances give the same order.

## Describe the clusters

```python
cl.keywords(n=10)    # {label: {word: score}}, best word first
cl.unique()          # dict with 'labels', 'idx', 'filenames', 'pathnames', 'xycoord_center'
cl.clusteval.plot()  # score per number of clusters
cl.dendrogram()      # only for 'agglomerative'
```

`cl.dendrogram(max_d=..., update_labels=True)` cuts the tree at another height and uses these clusters from then on.
