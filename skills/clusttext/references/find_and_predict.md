# Compare new documents with the clustered documents

Example: `examples/find_and_predict.py`

First run `fit_transform()`. The input of both functions is a path to a file or directory, a text, a list of these, or a DataFrame. Unlike `fit_transform()`, one text can be given as a string.

## find

```python
cl.find(Xnew, k=None, alpha=0.05)
```

Returns a dict with one DataFrame per input, with the most similar document first. The key is the file name, or `'text_0'`, `'text_1'`, ... for texts.

| Parameter | Description |
| --- | --- |
| `k` | Return the k nearest documents. |
| `alpha` | Return documents that are closer than this fraction of all distances between the clustered documents. |

If both are set, a document that satisfies one of them is returned. **`find(X, k=5)` can therefore return more than 5 documents**, because `alpha` is 0.05 by default. Use `alpha=None` for exactly k documents. With only `alpha`, the result can be empty.

```python
out = cl.find('The rocket was launched to the moon', k=5, alpha=None)
out['text_0'][['filename', 'category', 'distance', 'y_proba', 'idx']]
```

* `distance`: lower is more similar.
* `y_proba`: fraction of all distances that is smaller. Lower is more similar. It is not the probability of a match.
* `idx`: position in `cl.results`, such as `cl.results['text'][idx]`.

`cl.plot_find()` plots the results of the last `find()`.

## predict

```python
cl.predict(Xnew, k=5)
```

Returns a DataFrame with one row per text: `filename`, `category`, `share` and `distance`. The category is the most common one among the k nearest documents.

* `share` is the fraction of the k nearest documents with this category. Check predictions with a share of 0.6 or lower.
* There is always a prediction, also for a document that does not fit in any cluster. A high `distance` compared to other documents is a sign of this.
* If `split` is used, new documents are also split and there is one row per part.
* The names come from `results['categories']`, so run `set_categories()` first for readable names.
