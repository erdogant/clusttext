import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from clusttext import Clusttext, import_example
from clusttext.tests.conftest import TOPIC_WORDS, make_text


def test_unknown_parameters():
    for params in [{'method': 'pca'}, {'split': 'page'}, {'embedding': 'umap'}, {'ext': ['xyz']}]:
        with pytest.raises(ValueError):
            Clusttext(**params)


def test_functions_need_a_fitted_model():
    with pytest.raises(ValueError, match='fit_transform'):
        Clusttext().scatter()


# %% Import
def test_import_data(folder, tmp_path):
    cl = Clusttext()
    (tmp_path / 'documents' / 'empty.txt').write_text('')
    (tmp_path / 'documents' / 'ignored').mkdir()
    (tmp_path / 'documents' / 'ignored' / 'sport_0.txt').write_text('text')
    assert len(cl.import_data(folder, black_list=['ignored'])['text']) == 30
    assert len(cl.import_data(folder, recursive=False)['text']) == 30
    # The same file name in two directories should be unique
    assert len(set(cl.import_data(folder)['filenames'])) == 31
    # Files that do not exist are skipped
    assert cl.import_data([os.path.join(folder, 'sport_1.txt'), 'missing.pdf'])['filenames'].tolist() == ['sport_1.txt']
    # Texts and dataframes
    assert cl.import_data(['One text', 'Two text'])['filenames'].tolist() == ['text_0', 'text_1']
    assert cl.import_data(pd.DataFrame({'text': ['One', 'Two']}, index=['a', 'a']))['filenames'].tolist() == ['a', 'a (2)']
    with pytest.raises(ValueError):
        cl.fit_transform('directory that does not exist')


# %% Clusters
@pytest.mark.parametrize('method', ['bow', 'tfidf', 'model2vec'])
def test_topics_are_found(method, data):
    cl = Clusttext(method=method)
    results = cl.fit_transform(data[0])
    assert adjusted_rand_score(data[1], results['labels']) == 1
    assert results['xycoord'].shape == (30, 2)
    for label, idx in zip(cl.results_unique['labels'], cl.results_unique['idx']):
        assert results['labels'][idx] == label


@pytest.mark.parametrize('n', [1, 2, 3, 4, 5])
def test_few_documents(n, data, tmp_path):
    cl = Clusttext(method='tfidf')
    results = cl.fit_transform(data[0][::7][:n])
    assert len(results['labels']) == n
    assert len(cl.predict(data[0][0])) == 1
    cl.scatter(filepath=str(tmp_path / 'scatter.html'), showfig=False)
    cl.scatter('static', showfig=False)


def test_pca(data):
    cl = Clusttext(method='tfidf', embedding='pca')
    results = cl.fit_transform(data[0])
    expected = PCA(2).fit_transform(results['feat'])
    assert np.allclose(np.abs(results['xycoord']), np.abs(expected), atol=1e-6)
    assert adjusted_rand_score(data[1], results['labels']) == 1
    # Other methods, and features with a single column
    assert cl.embedding(results['feat'], method='tsne').shape == (30, 2)
    assert cl.embedding(results['feat'][:, :1]).shape == (30, 2)
    with pytest.raises(ValueError):
        cl.embedding(results['feat'], method='umap')


@pytest.mark.parametrize('params', [{'cluster': 'kmeans'}, {'cluster': 'dbscan'}, {'metric': 'cosine', 'linkage': 'average'}, {'cluster_space': 'high'}])
def test_cluster_again(params, model):
    assert len(model.cluster(**params)) == 30
    assert len(model.results['categories']) == 30
    # The label -1 is only used for noise
    assert ((model.results['labels'] == -1) == (model.results['categories'] == 'noise')).all()


# %% Categories
def test_categories_from_keywords(model, data):
    for label, words in model.keywords(n=5).items():
        topic = data[1][np.where(model.results['labels'] == label)[0][0]]
        assert len(words) == 5
        assert set(words) <= set(TOPIC_WORDS[topic])
    assert all(len(category.split(', ')) == 3 for category in model.results['categories'])


def test_known_categories(model, data):
    model.set_categories(['politics', 'sport', 'cooking', 'space', 'music'])
    assert model.results['categories'].tolist() == data[1]
    assert 'sport' in model.set_categories('topics').values()


def test_own_categories(model):
    label = model.results['labels'][0]
    names = model.set_categories({label: 'my name'})
    assert model.results['categories'][0] == 'my name'
    assert len(set(names.values())) == 3
    with pytest.raises(ValueError):
        model.set_categories({99: 'unknown'})
    with pytest.raises(ValueError):
        model.set_categories('unknown')


# %% New documents
def test_find_and_predict(model, data):
    model.set_categories({label: data[1][i] for i, label in enumerate(model.results['labels'])})
    for topic in TOPIC_WORDS:
        new = make_text(topic, seed=100)
        prediction = model.predict(new).iloc[0]
        assert prediction['category'] == topic and prediction['share'] == 1

        matches = model.find(new, k=5, alpha=None)['text_0']
        assert len(matches) == 5
        assert set(matches['category']) == {topic}
        assert matches['distance'].is_monotonic_increasing


def test_find_alpha(model, data):
    matches = model.find(data[0][0], alpha=0.05)['text_0']
    assert matches['idx'][0] == 0
    assert (matches['y_proba'] <= 0.05).all()
    assert len(model.find(data[0][0], alpha=0.2)['text_0']) > len(matches)


# %% Long documents
def test_n_components(data):
    assert Clusttext(method='bow', n_components=5).fit_transform(data[0])['feat'].shape == (30, 5)


def test_split_document_has_multiple_categories(data, tmp_path):
    texts = [f"# Part A\n{make_text('sport', i)}\n# Part B\n{make_text('space', i)}" for i in range(5)] + [make_text('cooking', i) for i in range(5)]
    cl = Clusttext(method='tfidf', split='chapter')
    cl.fit_transform(texts)
    cl.set_categories(['sport', 'space', 'cooking'])
    assert len(cl.results['text']) == 15
    assert cl.results['filenames'][1] == 'text_0 [2]'
    documents = cl.documents()
    assert len(documents) == 10
    assert documents.loc[0, 'sport'] == documents.loc[0, 'space'] == 0.5
    assert documents.loc[9, 'cooking'] == 1


# %% Plots
def _get_rows(filepath):
    """Return the data of the interactive scatter plot, with one row per document."""
    html = filepath.read_text(encoding='utf-8')
    return json.loads(html.split('var jsonData = ')[1].split(';\n')[0]), html


@pytest.mark.parametrize('embedding, names', [('tsne', ['t-SNE', 'PCA']), ('pca', ['PCA', 't-SNE']), (None, ['Feature', 't-SNE', 'PCA'])])
def test_scatter_interactive(embedding, names, data, tmp_path):
    cl = Clusttext(method='tfidf', embedding=embedding)
    cl.fit_transform(data[0])
    d3 = cl.scatter(filepath=str(tmp_path / 'scatter.html'), showfig=False)
    assert [name for name in d3.config['label_radio'] if name] == names

    rows, _ = _get_rows(tmp_path / 'scatter.html')
    xycoords = np.array([row[:2] + row[7:13] for row in rows], dtype=float)[:, :2 * len(names)]
    # The coordinates are different, but use the same axes
    assert np.allclose(xycoords.min(axis=0), 0) and np.allclose(xycoords.max(axis=0), 1)
    assert not np.allclose(xycoords[:, :2], xycoords[:, 2:4])


def test_scatter_properties(model, data, tmp_path):
    model.results['text'][0] = '</script><script>alert("x")</script> <img src=x>'
    model.results['categories_llm'] = np.array(data[1], dtype=object)
    model.scatter('interactive', filepath=str(tmp_path / 'scatter.html'), showfig=False)
    rows, html = _get_rows(tmp_path / 'scatter.html')
    assert '<script>alert("x")' not in html and '<img src=x>' not in html
    # Everything with one value per document, except for the pathnames because the input is text
    assert set(rows[0][13]) == {'filenames', 'labels', 'categories', 'categories_llm', 'document', 'text', 'clean'}
    for i, row in enumerate(rows):
        for key in ('filenames', 'labels', 'categories', 'categories_llm', 'document'):
            assert row[13][key] == model.results[key][i]
    # The results are not changed
    assert model.results['text'][0].startswith('</script>')


def test_scatter_static(model, data, tmp_path):
    fontsize = plt.rcParams['font.size']
    fig, ax = model.scatter('static', filepath=str(tmp_path / 'scatter.png'), showfig=False)
    assert (tmp_path / 'scatter.png').stat().st_size > 0
    assert not plt.fignum_exists(fig.number)
    assert ax.get_xlabel() == 't-SNE 1'
    assert {text.get_text() for text in ax.texts} == set(model.results['categories'])
    assert plt.rcParams['font.size'] == fontsize

    ax = model.scatter('static', labels=np.array(data[1]), showfig=False)[1]
    assert {text.get_text() for text in ax.texts} == set(data[1])
    with pytest.raises(ValueError, match='interactive'):
        model.scatter('unknown')


def test_other_plots(model, data):
    assert len(model.plot_wordcloud()[1]) == 3
    model.find(data[0][0])
    assert len(model.plot_find()) == 1
    labels = model.dendrogram(max_d=1e9, update_labels=True)['labels']
    assert len(set(labels)) == 1
    assert (model.results['labels'] == labels).all()


# %% Save, load and move
@pytest.mark.parametrize('method', ['tfidf', 'model2vec'])
def test_save_and_load(method, data, tmp_path):
    cl = Clusttext(method=method)
    cl.fit_transform(data[0])
    filepath = str(tmp_path / 'model.pkl')
    assert cl.save(filepath)

    loaded = Clusttext()
    loaded.load(filepath)
    new = make_text('space', seed=100)
    pd.testing.assert_frame_equal(cl.predict(new), loaded.predict(new))


def test_move_to_dir(folder, data, tmp_path):
    cl = Clusttext(method='tfidf')
    cl.fit_transform(folder)
    cl.set_categories({label: name.split('_')[0] for label, name in zip(cl.results['labels'], cl.results['filenames'])})
    savedir = str(tmp_path / 'sorted')

    cl.move_to_dir(savedir)
    assert len(os.listdir(folder)) == 30
    assert sorted(os.listdir(savedir)) == ['cooking', 'space', 'sport']
    assert all(name.startswith('sport') for name in os.listdir(os.path.join(savedir, 'sport')))
    # Existing files are not overwritten
    assert set(cl.move_to_dir(savedir).values()) == {None}

    cl.move_to_dir(str(tmp_path / 'moved'), action='move')
    assert os.listdir(folder) == []
    assert all(os.path.isfile(pathname) for pathname in cl.results['pathnames'])


# %% Example data
def test_import_example():
    X, y = import_example(n=20)
    assert len(X) == len(y) == 20
    assert set(y) <= {'sci.space', 'rec.sport.hockey', 'sci.med', 'rec.autos', 'soc.religion.christian'}
