"""Documents about three clearly different topics that are used in the tests."""
import random

import matplotlib
import pytest

from clusttext import Clusttext

matplotlib.use('Agg')

TOPIC_WORDS = {
    'sport': 'football match goal player team coach stadium league referee striker defender championship trophy fans tournament'.split(),
    'cooking': 'recipe oven butter flour sugar onion garlic sauce pan bake boil pepper dough kitchen dessert'.split(),
    'space': 'rocket planet orbit astronaut telescope galaxy moon satellite launch gravity comet spacecraft mars crew nebula'.split(),
}


def make_text(topic, seed, n_sentences=8):
    """Create a text with random sentences about one topic."""
    rng = random.Random(seed)
    return ' '.join('The {} and the {} are about the {} with a {}.'.format(*rng.sample(TOPIC_WORDS[topic], 4)) for _ in range(n_sentences))


@pytest.fixture(scope='session')
def data():
    """Return 30 texts and their true topics."""
    y = [topic for topic in TOPIC_WORDS for _ in range(10)]
    return [make_text(topic, seed) for seed, topic in enumerate(y)], y


@pytest.fixture
def folder(tmp_path, data):
    """Return a directory with one text file per document."""
    dirpath = tmp_path / 'documents'
    dirpath.mkdir()
    for i, (text, topic) in enumerate(zip(*data)):
        (dirpath / f'{topic}_{i}.txt').write_text(text, encoding='utf-8')
    return str(dirpath)


@pytest.fixture
def model(data):
    """Return a fitted model that does not need a download."""
    cl = Clusttext(method='tfidf', verbose='warning')
    cl.fit_transform(data[0])
    return cl
