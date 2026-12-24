"""Convert texts into features, and describe clusters with keywords.

Both feature classes have the same functions: fit_transform() for the documents and transform() for new documents.

Name        : features.py
Author      : Erdogan Taskesen
Contact     : erdogant@gmail.com
github      : https://github.com/erdogant/clusttext
Licence     : See licences

"""
import logging

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from stop_words import get_stop_words

from clusttext.preprocess import split_text
from clusttext.utils import disable_tqdm

logger = logging.getLogger(__name__)

# Default models from https://huggingface.co per method: (English, all other languages)
MODELS = {
    'model2vec': ('minishlab/potion-base-8M', 'minishlab/potion-multilingual-128M'),
    'bert': ('sentence-transformers/all-MiniLM-L6-v2', 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'),
}
# Words of at least 3 letters, without digits
WORD_PATTERN = r'(?u)\b[^\W\d_]{3,}\b'
# BERT models ignore the text after a few hundred words. Longer texts are therefore averaged over chunks.
BERT_CHUNK_SIZE = 150


def get_extractor(method, model=None, language='english', n_components=50):
    """Return the feature extractor for the method.

    Parameters
    ----------
    method : str
        'bow', 'tfidf', 'model2vec' or 'bert'
    model : str, (default: None)
        Name of the embedding model on Hugging Face. None selects the model that fits the language.
    language : str, (default: 'english')
        Language of the texts.
    n_components : int, (default: 50)
        Number of components for 'bow' and 'tfidf'.

    """
    if method in ('bow', 'tfidf'):
        return CountFeatures(method, language, n_components)
    return EmbeddingFeatures(method, model, language)


class CountFeatures:
    """Features based on word counts: bag of words ('bow') or TF-IDF ('tfidf').

    The word counts are reduced to a limited number of components because clustering works poorly on thousands of words.
    """

    def __init__(self, method, language='english', n_components=50):
        settings = {'stop_words': _get_stopwords(language), 'token_pattern': WORD_PATTERN}
        self.vectorizer = CountVectorizer(**settings) if method == 'bow' else TfidfVectorizer(sublinear_tf=True, **settings)
        self.n_components = n_components

    def fit_transform(self, texts):
        """Learn the words of the texts and return the features [samples x components]."""
        counts = normalize(self.vectorizer.fit_transform(texts))
        n_components = max(1, min(self.n_components, min(counts.shape) - 1))
        self.svd = TruncatedSVD(n_components, random_state=42)
        return normalize(self.svd.fit_transform(counts))

    def transform(self, texts):
        """Return the features of new texts, based on the words that are already known."""
        counts = normalize(self.vectorizer.transform(texts))
        if np.any(counts.getnnz(axis=1) == 0):
            logger.warning('Some texts have no words in common with the fitted documents. The results for these texts are not meaningful.')
        return normalize(self.svd.transform(counts))


class EmbeddingFeatures:
    """Features from a pre-trained model: 'model2vec' or 'bert'.

    The model is downloaded at first use. After that, it is read from the local cache of Hugging Face.
    """

    def __init__(self, method, model=None, language='english'):
        self.method = method
        self.name = model or MODELS[method][0 if language == 'english' else 1]
        self.model = None

    def __getstate__(self):
        """Do not store the model itself when saving, because it can be loaded by name."""
        return {**self.__dict__, 'model': None}

    def fit_transform(self, texts):
        """Return the features. The model is pre-trained, there is nothing to fit."""
        return self.transform(texts)

    def transform(self, texts):
        """Return the features [samples x dimensions]."""
        if self.model is None: self._load_model()
        if self.method == 'model2vec':
            return normalize(self.model.encode(list(texts), max_length=None))
        return normalize(self._encode_bert(texts))

    def _encode_bert(self, texts):
        """Return the average over the chunks for each text. All chunks are encoded together because that is faster."""
        chunks = [split_text(text, split='chunk', chunk_size=BERT_CHUNK_SIZE) for text in texts]
        vectors = self.model.encode(sum(chunks, []), show_progress_bar=not disable_tqdm())
        bounds = np.cumsum([len(parts) for parts in chunks])[:-1]
        return np.vstack([part.mean(axis=0) for part in np.split(vectors, bounds)])

    def _load_model(self):
        logger.info(f'Loading model [{self.name}]. It is downloaded when used for the first time.')
        if self.method == 'model2vec':
            from model2vec import StaticModel
            self.model = StaticModel.from_pretrained(self.name)
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError('method="bert" requires an additional package: pip install clusttext[bert]') from error
        self.model = SentenceTransformer(self.name)


def get_keywords(texts, labels, n=10, language='english'):
    """Return the words that describe each cluster best.

    The score of a word is its average TF-IDF inside the cluster minus the average outside the cluster.

    Parameters
    ----------
    texts : list of str
        Texts of the documents.
    labels : array-like
        Cluster label per document.
    n : int, (default: 10)
        Maximum number of keywords per cluster.
    language : str, (default: 'english')
        Language of the stopwords.

    Returns
    -------
    dict
        For each cluster label a dict with {word: score}. The best word comes first.

    """
    vectorizer = TfidfVectorizer(sublinear_tf=True, stop_words=_get_stopwords(language), token_pattern=WORD_PATTERN)
    tfidf = vectorizer.fit_transform(texts)
    words = vectorizer.get_feature_names_out()

    keywords = {}
    for label in np.unique(labels):
        inside = labels == label
        scores = np.asarray(tfidf[inside].mean(axis=0)).ravel()
        if not inside.all():
            scores = scores - np.asarray(tfidf[~inside].mean(axis=0)).ravel()
        best = [i for i in np.argsort(-scores)[:n] if scores[i] > 0]
        keywords[int(label)] = {str(words[i]): float(scores[i]) for i in best}
    return keywords


def _get_stopwords(language):
    """Return the stopwords, split in the same manner as the texts ("don't" becomes "don")."""
    split = CountVectorizer(token_pattern=WORD_PATTERN).build_tokenizer()
    return sorted({word for stopword in get_stop_words(language) for word in split(stopword.lower())})
