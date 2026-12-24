"""Plots.

Name        : plots.py
Author      : Erdogan Taskesen
Contact     : erdogant@gmail.com
github      : https://github.com/erdogant/clusttext
Licence     : See licences

"""
import html

import colourmap
import matplotlib.pyplot as plt
import numpy as np
from d3blocks import D3Blocks
from wordcloud import WordCloud

# Number of characters of the text that is shown when hovering over a document
SNIPPET_LENGTH = 200


def scatter(xycoord, filenames, categories, texts, size=6, cmap='tab10', title='Clusttext', filepath='clusttext.html', showfig=True, **kwargs):
    """Create an interactive scatter plot with d3blocks. See Clusttext.scatter() for the parameters."""
    tooltip = [_make_tooltip(*document) for document in zip(filenames, categories, texts)]
    colors = colourmap.fromlist(categories, cmap=cmap, scheme='hex', verbose='warning')[0]
    d3 = D3Blocks(verbose='warning')
    d3.scatter(x=xycoord[:, 0], y=xycoord[:, 1], color=colors, tooltip=np.array(tooltip), size=size, title=title, filepath=filepath, showfig=showfig, **kwargs)
    return d3


def _make_tooltip(filename, category, text):
    """Return the file name, category and first part of the text. Text is escaped because it is shown as html."""
    snippet = ' '.join(text.split())
    if len(snippet) > SNIPPET_LENGTH: snippet = snippet[:SNIPPET_LENGTH] + '...'
    return '<br>'.join(html.escape(part) for part in [filename, category, snippet])


def wordcloud(keywords, titles, cmap='viridis', figsize=(15, 10)):
    """Create one word cloud per cluster. See Clusttext.plot_wordcloud() for the parameters."""
    fig, axes = _make_subplots(len(keywords), figsize)
    for ax, title, words in zip(axes, titles, keywords.values()):
        ax.set_title(title)
        if words:
            cloud = WordCloud(width=800, height=500, background_color='white', colormap=cmap, random_state=42)
            ax.imshow(cloud.generate_from_frequencies(words))
    return fig, axes


def _make_subplots(n, figsize):
    """Create n subplots in a grid that is about square."""
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for ax in axes.ravel(): ax.axis('off')
    return fig, axes.ravel()[:n]


def similar_documents(name, matches, figsize=(12, 6)):
    """Plot the distance from one document to its most similar documents. The closest document is at the top."""
    fig, ax = plt.subplots(figsize=figsize)
    colors = colourmap.fromlist(matches['category'].values, cmap='tab10', scheme='hex', verbose='warning')[0]
    ax.barh(np.arange(len(matches)), matches['distance'], color=colors)
    ax.set_yticks(np.arange(len(matches)), matches['filename'] + ' (' + matches['category'] + ')')
    ax.invert_yaxis()
    ax.set_xlabel('Distance (lower is more similar)')
    ax.set_title(f'Documents similar to {name}')
    fig.tight_layout()
    return fig, ax
