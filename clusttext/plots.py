"""Plots.

Name        : plots.py
Author      : Erdogan Taskesen
Contact     : erdogant@gmail.com
github      : https://github.com/erdogant/clusttext
Licence     : See licences

"""
import html
import re

import colourmap
import matplotlib.pyplot as plt
import numpy as np
from d3blocks import D3Blocks
from scatterd import scatterd
from wordcloud import WordCloud

# Number of characters of the text that is shown when hovering over a document
SNIPPET_LENGTH = 200
# Number of characters of the text that is shown when clicking on a document
PROPERTY_LENGTH = 1000


def scatter(xycoords, df, size=6, cmap='tab10', title='Clusttext', filepath='clusttext.html', showfig=True, scale=True, **kwargs):
    """Create an interactive scatter plot with d3blocks. See Clusttext.scatter() for the parameters.

    The coordinates are a dict with {name: x,y coordinates}, and df contains the results with one row per document.
    """
    columns = [key for key in ('filenames', 'categories', 'categories_llm') if key in df]
    tooltip = [_make_tooltip(*document) for document in zip(*(df[key] for key in columns), df['text'])]
    params = {'color': colourmap.fromlist(df['categories'].values, cmap=cmap, scheme='hex', verbose='warning')[0],
              'tooltip': np.array(tooltip),
              'label_radio': list(xycoords),
              'df': _make_properties(df)}
    for suffix, xycoord in zip(('', '1', '2'), xycoords.values()):
        # All coordinates share the same axes in d3blocks
        if scale: xycoord = _scale(xycoord)
        params[f'x{suffix}'], params[f'y{suffix}'] = xycoord[:, 0], xycoord[:, 1]

    d3 = D3Blocks(verbose='warning')
    d3.scatter(**{**params, **kwargs}, size=size, title=title, filepath=filepath, showfig=showfig)
    return d3


def scatter_static(xycoord, categories, name, size=100, cmap='tab10', title='Clusttext', filepath=None, showfig=True, **kwargs):
    """Create a static scatter plot with scatterd. See Clusttext.scatter() for the parameters."""
    params = {'labels': categories, 'xlabel': f'{name} 1', 'ylabel': f'{name} 2', 'density': False, 'fontsize': 16, 'fontcolor': '#000000', 'figsize': (15, 10), 'verbose': 'warning'}
    # The font size is changed by scatterd for all figures that are created afterwards
    with plt.rc_context():
        fig, ax = scatterd(xycoord[:, 0], xycoord[:, 1], s=size, cmap=cmap, title=title, **{**params, **kwargs})
    # Place the names on top of the dots
    for text in ax.texts: text.set_zorder(20)
    if filepath: fig.savefig(filepath, bbox_inches='tight')
    if not showfig: plt.close(fig)
    return fig, ax


def _scale(xycoord):
    """Scale the x and y coordinates between 0 and 1."""
    lowest, width = xycoord.min(axis=0), np.ptp(xycoord, axis=0)
    return (xycoord - lowest) / np.where(width > 0, width, 1)


def _make_tooltip(*parts):
    """Return the names and the first part of the text, which is the last item. Text is escaped because it is shown as html."""
    return '<br>'.join(html.escape(part) for part in [*parts[:-1], _shorten(parts[-1], SNIPPET_LENGTH)])


def _make_properties(df):
    """Return the results that are shown in d3blocks when clicking on a document."""
    df = df.dropna(axis=1, how='all')
    for key in df.columns.intersection(['text', 'clean']):
        df[key] = [_shorten(text, PROPERTY_LENGTH) for text in df[key]]
    # d3blocks does not escape html in the properties. With a space, the browser does not see it as html.
    return df.apply(lambda column: column.map(lambda value: re.sub(r'<(?=[a-zA-Z/!?])', '< ', value) if isinstance(value, str) else value))


def _shorten(text, length):
    """Return the first part of the text on a single line."""
    text = ' '.join(text.split())
    return text[:length] + '...' if len(text) > length else text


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
