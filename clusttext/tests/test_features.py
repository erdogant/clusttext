import numpy as np
import pytest

from clusttext.features import get_extractor


@pytest.mark.parametrize('method', ['bow', 'tfidf', 'model2vec', 'bert'])
def test_features(method, data):
    if method == 'bert': pytest.importorskip('sentence_transformers')
    texts = data[0][:12]
    extractor = get_extractor(method)
    feat = extractor.fit_transform(texts)
    assert feat.shape[0] == 12
    assert np.allclose(np.linalg.norm(feat, axis=1), 1)
    # The same text should always result in the same features
    assert np.allclose(extractor.transform(texts), feat, atol=1e-5)


def test_multilingual_model_is_only_used_for_other_languages():
    assert 'multilingual' not in get_extractor('model2vec').name
    assert 'multilingual' in get_extractor('model2vec', language='dutch').name
    assert get_extractor('model2vec', model='my/model', language='dutch').name == 'my/model'


def test_text_without_known_words(data):
    extractor = get_extractor('tfidf')
    extractor.fit_transform(data[0])
    assert not extractor.transform(['zzz']).any()
