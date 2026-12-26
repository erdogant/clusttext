"""Re-run the analysis of the documentation, and create all figures and result tables.

Run this script when the code of clusttext has changed, and build the documentation afterwards:

    python docs/make_figures.py

    * The figures are written to docs/figs and the tables to docs/source/tables. Both are used by the .rst files.
    * All other results that are shown in the .rst files are printed. Update these in the text if these are changed.
    * BERT is only part of the comparison if it is installed:     pip install clusttext[bert]
    * The interactive scatter plots are saved as image using:     pip install playwright
                                                                  playwright install chromium
"""
import os
import sys
import tempfile
from importlib.util import find_spec

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import adjusted_rand_score

DOCS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(DOCS))
from clusttext import Clusttext

FIGS = os.path.join(DOCS, 'figs')
TABLES = os.path.join(DOCS, 'source', 'tables')
URL = 'https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/'
CATEGORIES = ['sport', 'politics', 'business', 'tech', 'entertainment']


# %% Helper functions
def load_news(name):
    """Load news articles with the columns 'text' and 'label_text'. The name is 'train' or 'test'."""
    return pd.read_json(f'{URL}{name}.jsonl', lines=True)


def save_figure(name):
    """Save the last matplotlib figure."""
    plt.gcf().savefig(os.path.join(FIGS, name), dpi=100, bbox_inches='tight', facecolor='white')
    plt.close('all')
    print(f'Figure saved: {name}')


def save_table(name, rows):
    """Save a table that is included in the .rst files."""
    os.makedirs(TABLES, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(TABLES, name), index=False, lineterminator='\n')
    print(f'\nTable saved: {name}\n{table.to_string(index=False)}\n')


def save_scatter(cl, name, hover=None):
    """Save the interactive scatter plot as image. The tooltip is shown for the document with index hover."""
    filepath = os.path.join(tempfile.gettempdir(), name + '.html')
    cl.scatter(filepath=filepath, showfig=False, dark_mode=False)
    if find_spec('playwright') is None:
        print(f'Skipped {name}.png because playwright is not installed. The interactive plot is stored in {filepath}')
        return

    from playwright.sync_api import sync_playwright
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={'width': 1100, 'height': 750}, device_scale_factor=1.5)
        page.goto('file:///' + filepath.replace(os.sep, '/').lstrip('/'))
        page.wait_for_timeout(2500)
        if hover is not None: _hover(page, cl.results['filenames'][hover])
        page.screenshot(path=os.path.join(FIGS, name + '.png'))
        browser.close()
    print(f'Figure saved: {name}.png')


def _hover(page, filename):
    """Move the mouse over the plot until the tooltip of the document is shown."""
    for y in range(80, 700, 8):
        for x in range(270, 1080, 8):
            page.mouse.move(x, y)
            if page.locator('.tooltip').inner_text().startswith(filename + '\n'):
                page.wait_for_timeout(500)
                return


# %% Schematic overview
def schematic_overview():
    """Draw the steps of clusttext."""
    steps = [('Documents', 'txt, md, pdf, docx\nor texts'),
             ('Pre-processing', 'clean and split\nlong documents'),
             ('Features', 'bow, tfidf,\nmodel2vec, bert'),
             ('Clusters', 'optimal number\nof clusters'),
             ('Categories', 'keywords, topics\nor own names')]
    results = [('Explore', 'scatter, word clouds'), ('Find', 'similar documents'), ('Predict', 'category of new\ndocuments'), ('Organize', 'one directory\nper category')]

    fig, ax = plt.subplots(figsize=(13, 4.6))
    arrow = {'arrowstyle': '-|>', 'color': '#444444', 'lw': 1.5}
    for i, (title, text) in enumerate(steps):
        _draw_box(ax, i * 2.6, 2.2, title, text, '#DCE9F7')
        if i > 0: ax.annotate('', xy=(i * 2.6, 2.8), xytext=(i * 2.6 - 0.6, 2.8), arrowprops=arrow)
    # One line from the categories to all results
    ax.plot([11.4, 11.4, 2.3], [2.2, 1.75, 1.75], color='#444444', lw=1.5)
    for i, (title, text) in enumerate(results):
        x = 1.3 + i * 2.6
        _draw_box(ax, x, 0, title, text, '#E4F2E1')
        ax.annotate('', xy=(x + 1, 1.2), xytext=(x + 1, 1.8), arrowprops=arrow)
    ax.set_xlim(-0.1, 12.5)
    ax.set_ylim(-0.1, 3.5)
    ax.axis('off')
    save_figure('schematic_overview.png')


def _draw_box(ax, x, y, title, text, color):
    ax.add_patch(FancyBboxPatch((x, y), 2, 1.2, boxstyle='round,pad=0,rounding_size=0.1', facecolor=color, edgecolor='#444444'))
    ax.text(x + 1, y + 0.92, title, ha='center', va='center', fontsize=13, weight='bold')
    ax.text(x + 1, y + 0.42, text, ha='center', va='center', fontsize=11)


# %% Pages: Examples, Categories and Find
def news_articles(X, y, X_new, y_new):
    """Cluster the news articles, name the clusters and use the model for new articles."""
    cl = Clusttext(verbose='warning')
    results = cl.fit_transform(X)
    print('Agreement:', round(adjusted_rand_score(y, results['labels']), 2))
    print('Categories with keywords:', cl.set_categories('keywords'))
    print('Keywords:', cl.keywords(n=3))
    print('Categories with topics:', cl.set_categories('topics'))
    print('Categories with known categories:', cl.set_categories(CATEGORIES))
    print(pd.crosstab(y, results['categories']))
    print('Articles in the correct category:', np.mean(results['categories'] == y))

    cl.plot_wordcloud()
    save_figure('wordcloud.png')
    save_scatter(cl, 'scatter_model2vec', hover=cl.results_unique['idx'][-1])
    cl.scatter('static', title='')
    save_figure('scatter_static.png')

    columns = ['filename', 'category', 'distance', 'y_proba', 'idx']
    print(cl.find('The striker scored twice in the final', k=5, alpha=None)['text_0'][columns].round(3))
    print(cl.find(X_new[1], k=8, alpha=None)['text_0'][columns].round(3))
    cl.plot_find()
    save_figure('find.png')
    # All articles, sorted on the distance to the new article
    matches = cl.find(X_new[1], k=len(X), alpha=0.05)['text_0']
    print('Similar articles with alpha=0.05:', sum(matches['y_proba'] <= 0.05))
    similarity_curve(matches, alpha=0.05)

    predicted = cl.predict(X_new)
    print(predicted.head().round(3))
    share = predicted['share'].round(1).clip(lower=0.6).map({1: '1.0', 0.8: '0.8', 0.6: '0.6 or lower'})
    correct = pd.Series(predicted['category'].values == y_new).groupby(share).agg(['size', 'mean']).iloc[::-1]
    save_table('predict.csv', [{'Share': share, 'Number of articles': int(row['size']), 'Correct category': f"{row['mean']:.0%}"} for share, row in correct.iterrows()])

    cl = Clusttext(method='tfidf', verbose='warning')
    cl.fit_transform(X)
    cl.set_categories(CATEGORIES)
    save_scatter(cl, 'scatter_tfidf')


def similarity_curve(matches, alpha):
    """Plot y_proba for all documents, and mark the documents that are found with alpha."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    found = matches['y_proba'] <= alpha
    ax.plot(matches.index, matches['y_proba'], color='#8FB8DE', lw=2)
    ax.scatter(matches.index[found], matches['y_proba'][found], color='#1F3B57', s=25, zorder=3, label=f'{found.sum()} similar documents')
    ax.axhline(alpha, color='#C0392B', ls='--', label=f'alpha={alpha}')
    ax.set_xlabel('Documents, sorted on the distance to the input')
    ax.set_ylabel('y_proba')
    ax.legend()
    save_figure('find_proba.png')


def long_documents(X, y):
    """Compare the methods to split long documents."""
    reports = [f'# Report\n\n## Chapter 1\n{a}\n\n## Chapter 2\n{b}' for a, b in zip(X[:200], X[200:])]
    print('True categories:', list(zip(y[:3], y[200:203])))
    for split in [None, 'chapter', 'chunk']:
        cl = Clusttext(split=split, chunk_size=150, verbose='warning')
        results = cl.fit_transform(reports)
        cl.set_categories(CATEGORIES)
        print(f"\nsplit={split}: {len(results['text'])} texts, {len(set(results['labels']))} clusters")
        print(cl.documents().head(3).drop(columns='pathname'))


# %% Page: Core functionalities
def core_functionalities(X, y):
    """Compare the embeddings, and merge or expand the clusters."""
    cl = Clusttext(embedding='pca', verbose='warning')
    cl.fit_transform(X)
    cl.set_categories(CATEGORIES)
    cl.scatter('static', title='')
    save_figure('scatter_pca.png')

    cl = Clusttext(verbose='warning')
    cl.fit_transform(X)
    for n in [3, 8]:
        cl.cluster(min_clust=n, max_clust=n)
        print(f'\n{n} clusters:', pd.Series(cl.results['categories']).value_counts().to_dict())
        print(pd.crosstab(y, cl.results['categories']).T)
        cl.scatter('static', title='', legend=False)
        save_figure(f'scatter_{n}_clusters.png')
        cl.dendrogram()
        save_figure(f'dendrogram_{n}_clusters.png')

    cl.cluster()
    out = cl.dendrogram(max_d=2.5, update_labels=True)
    plt.close('all')
    print('\nClusters with max_d=2.5:', len(set(out['labels'])))


# %% Page: Cluster Evaluation
def cluster_evaluation(X, y):
    """Compare the settings of the cluster evaluation."""
    settings = [({}, 'silhouette.png'),
                ({'cluster_space': 'low'}, None),
                ({'evaluate': 'derivative'}, None),
                ({'evaluate': 'dbindex'}, 'dbindex.png'),
                ({'cluster': 'kmeans'}, None),
                ({'cluster': 'dbscan', 'cluster_space': 'low'}, None)]
    cl = Clusttext(verbose='warning')
    cl.fit_transform(X)
    cl.dendrogram()
    save_figure('dendrogram.png')

    rows = []
    for params, figure in settings:
        labels = cl.cluster(**params)
        if figure:
            cl.clusteval.plot()
            save_figure(figure)
        if params.get('cluster') == 'dbscan':
            print('\nCategories with dbscan:', pd.Series(cl.results['categories']).value_counts().to_dict())
            cl.scatter('static', title='')
            save_figure('dbscan.png')
        name = ', '.join(f"{key}='{value}'" for key, value in params.items()) or 'default'
        rows.append({'Settings': name, 'Number of clusters': len(set(labels) - {-1}), 'Agreement': f'{adjusted_rand_score(y, labels):.2f}'})
    save_table('cluster_evaluation.csv', rows)


# %% Page: Performance
def performance(news):
    """Compare the methods on 5 groups of articles."""
    settings = [{'method': 'bow'},
                {'method': 'bow', 'n_components': 5},
                {'method': 'tfidf'},
                {'method': 'tfidf', 'n_components': 5},
                {'method': 'model2vec'},
                {'method': 'bert'}]
    if find_spec('sentence_transformers') is None:
        print('BERT is skipped because it is not installed.')
        settings = settings[:-1]

    rows, agreements = [], {}
    for params in settings:
        clusters, agreement, accuracy = [], [], []
        for group in range(5):
            data = news.iloc[group::5]
            fit, new = data[:300], data[300:]
            cl = Clusttext(verbose='warning', **params)
            results = cl.fit_transform(fit['text'].tolist())
            clusters.append(len(set(results['labels'])))
            agreement.append(adjusted_rand_score(fit['label_text'], results['labels']))
            cl.set_categories(CATEGORIES)
            accuracy.append(np.mean(cl.predict(new['text'].tolist())['category'].values == new['label_text'].values))
        name = ', '.join(str(value) if key == 'method' else f'{key}={value}' for key, value in params.items())
        print(f'{name} is finished')
        agreements[name] = agreement
        rows.append({'Method': name,
                     'Number of clusters': ', '.join(map(str, clusters)),
                     'Agreement': _describe(agreement),
                     'Correct prediction': _describe(accuracy)})
    save_table('performance.csv', rows)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, scores in enumerate(agreements.values()):
        ax.barh(i, np.mean(scores), color='#8FB8DE')
        ax.scatter(scores, [i] * len(scores), color='#1F3B57', s=25, zorder=3)
    ax.set_yticks(range(len(agreements)), agreements)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel('Agreement with the true categories (1 is a perfect match)')
    ax.set_title('Bar: average. Dots: each of the 5 groups.')
    save_figure('performance.png')


def _describe(scores):
    """Return the average with the lowest and highest score."""
    return f'{np.mean(scores):.2f} ({min(scores):.2f} - {max(scores):.2f})'


# %% Main
if __name__ == '__main__':
    test = load_news('test')
    X, y = test['text'][:400].tolist(), test['label_text'][:400].values
    X_new, y_new = test['text'][400:600].tolist(), test['label_text'][400:600].values

    schematic_overview()
    news_articles(X, y, X_new, y_new)
    long_documents(X, y)
    core_functionalities(X, y)
    cluster_evaluation(X, y)
    performance(pd.concat([load_news('train'), test], ignore_index=True))
