# Plots

Example: `examples/cluster_documents.py`

## scatter

```python
cl.scatter(kind='interactive', size=None, cmap='tab10', title='Clusttext', filepath=None, showfig=True, **kwargs)
```

Each dot is a document, or a part of it when documents are split. The color is the category.

| | `kind='interactive'` | `kind='static'` |
| --- | --- | --- |
| Made with | d3blocks (html) | scatterd (matplotlib) |
| Returns | D3Blocks object | `(fig, ax)` |
| Coordinates | Switch between t-SNE and PCA | Those of `Clusttext(embedding=...)` |
| `size` | Default 6 | Default 100 |
| `filepath=None` | `clusttext.html` in the temporary directory | Not saved |
| `showfig=False` | Does not open the browser | Closes the figure |
| `**kwargs` | `D3Blocks().scatter()`, such as `dark_mode=False` | `scatterd()`, such as `density=False` |

```python
cl.scatter()                                                     # opens the browser
cl.scatter(filepath='/full/path/plot.html', showfig=False)       # only write the html file
fig, ax = cl.scatter('static', filepath='scatter.png')           # save as image
cl.scatter('static', labels=cl.results['categories_llm'])        # color on the names of the LLM
```

* The first argument is the type of plot and not the size: use `scatter(size=8)`, not `scatter(8)`.
* A `filepath` without directory is stored in the temporary directory for `'interactive'`, and in the working directory for `'static'`. Use a full path to avoid confusion.
* In the interactive plot, hover over a dot for the name, category and first part of the text, and click on it for all results. The html file thus contains parts of the documents, so be careful with sharing it.
* Distances between groups in a t-SNE plot have little meaning. Two groups that are far apart are not necessarily very different.

## Other plots

```python
fig, axes = cl.plot_wordcloud(n=50, cmap='viridis', figsize=(15, 10))   # one word cloud per cluster
cl.clusteval.plot()                                                     # score per number of clusters
cl.dendrogram(figsize=(15, 10))                                         # only for 'agglomerative'
cl.find('text to search', k=5); cl.plot_find()                          # similar documents, list of (fig, ax)
```

In a script, call `matplotlib.pyplot.show()` to see the matplotlib figures. On a server, set `matplotlib.use('Agg')` first and save the figures.
