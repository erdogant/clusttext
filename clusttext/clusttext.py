"""Clustering of documents on their content.

Name        : clusttext.py
Author      : Erdogan Taskesen
Contact     : erdogant@gmail.com
github      : https://github.com/erdogant/clusttext
Licence     : See licences

"""
import logging
import os

import numpy as np
import pandas as pd
import pypickle
from clusteval import clusteval
from pca import pca
from scipy.spatial import distance
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from clusttext import plots
from clusttext.features import EmbeddingFeatures, get_extractor, get_keywords
from clusttext.llm import LLM
from clusttext.preprocess import preprocessing, split_text
from clusttext.readers import READERS, get_extension, read_text
from clusttext.utils import disable_tqdm, get_logger, import_example, listdir, move_files, set_logger

logger = logging.getLogger(__name__)

METHODS = ('bow', 'tfidf', 'model2vec', 'bert')
EMBEDDINGS = ('tsne', 'pca', None)
EMBEDDING_NAMES = {'tsne': 't-SNE', 'pca': 'PCA', None: 'Feature'}
SPLITS = (None, 'chapter', 'chunk')
# Results with one value per document, in the order in which these are shown in the interactive scatter plot
PROPERTIES = ('filenames', 'labels', 'categories', 'categories_llm', 'document', 'pathnames', 'text', 'clean')

# General topics, based on the top level of the IPTC Media Topics: https://iptc.org/standards/media-topics/
TOPICS = ('arts, culture, entertainment and media', 'conflict, war and peace', 'crime, law and justice',
          'disaster and accident', 'economy, business and finance', 'education', 'environment', 'health',
          'human interest', 'labour', 'lifestyle and leisure', 'politics and government', 'religion',
          'science and technology', 'society', 'sport', 'weather')


class Clusttext():
    """Clustering of documents on their content.

    The following steps are taken:

    * Step 1. Import.
        The text is read from the files (['txt', 'md', 'pdf', 'docx']) and long documents are optionally split.
    * Step 2. Pre-processing.
        The texts are cleaned, such as removing web addresses. See clusttext.preprocessing()
    * Step 3. Feature-extraction.
        Each text is converted into numerical features with word counts or a pre-trained model.
    * Step 4. Embedding.
        The features are mapped to x,y coordinates using t-SNE or PCA for the scatter plot.
    * Step 5. Cluster evaluation.
        The optimal number of clusters is determined, and each cluster is labeled with a category.

    Parameters
    ----------
    method : str, (default: 'model2vec')
        Method to extract features. Models are automatically downloaded when used for the first time.
            * 'bow': Bag of words, the number of times each word occurs.
            * 'tfidf': The same as bag of words, but words that occur in many documents count less.
            * 'model2vec': Small and fast model that captures the meaning of words.
            * 'bert': BERT model that also uses the context of words. Requires: pip install clusttext[bert]
    embedding : str, (default: 'tsne')
        Method for the x,y coordinates.
            * 'tsne': Documents that are similar are placed close to each other.
            * 'pca': The two principal components with the most variation. Faster, but clusters can overlap.
            * None: Use the first two features.
    language : str, (default: 'english')
        Language of the documents, such as 'english' or 'dutch'. This sets the stopwords. For all languages except
        English, a multilingual model is used for 'model2vec' and 'bert'.
    model : str, (default: None)
        Name of another model on https://huggingface.co that is made for model2vec, or for sentence-transformers ('bert').
    split : str, (default: None)
        Split long documents. Each part is clustered separately so that a document can have multiple categories.
            * None: Do not split.
            * 'chapter': Split at the headings.
            * 'chunk': Split into chunks of whole sentences.
    chunk_size : int, (default: 300)
        Maximum number of words per chunk when using split='chunk'.
    n_components : int, (default: 50)
        Number of components to which the word counts are reduced. Only used for 'bow' and 'tfidf'. A lower value, such
        as the number of topics that you expect, gives fewer and broader clusters.
    params_preprocessing : dict, (default: None)
        Parameters for preprocessing(), such as {'remove_numbers': True, 'min_word_length': 3}
    ext : list, (default: ['txt', 'md', 'pdf', 'docx'])
        Extensions of the files that are read from a directory.
    verbose : str or int, (default: 'info')
        Print progress to screen: 'silent', 'error', 'warning', 'info' or 'debug'.

    Attributes
    ----------
    results : dict
        All values contain one item per document, or one item per part when the documents are split.
            * 'text': Original text.
            * 'clean': Text after pre-processing.
            * 'pathnames': Path to the file. None if the input is text.
            * 'filenames': Name of the file, and the number of the part when the documents are split.
            * 'document': Number of the document. Parts of the same document have the same number.
            * 'feat': Features [samples x features].
            * 'xycoord': x,y coordinates.
            * 'labels': Cluster labels.
            * 'categories': Name of the cluster.
            * 'categories_llm': Name of the cluster given by the LLM. Only available after set_categories('llm').
            * 'xycoord_tsne', 'xycoord_pca': x,y coordinates per method. Available after these are used in scatter().
    results_unique : dict
        The most typical document per cluster, see unique().
    results_find : dict
        The most similar documents, see find().

    Examples
    --------
    >>> from clusttext import Clusttext
    >>>
    >>> # Init with default settings
    >>> cl = Clusttext()
    >>>
    >>> # Load example. A path to a directory can also be used.
    >>> X, y = cl.import_example()
    >>>
    >>> # Cluster documents
    >>> results = cl.fit_transform(X)
    >>>
    >>> # Insights
    >>> cl.scatter()
    >>> cl.scatter('static')
    >>> cl.plot_wordcloud()
    >>> cl.keywords()
    >>>
    >>> # Name the categories
    >>> cl.set_categories(['space', 'hockey', 'medicine', 'cars', 'religion'])
    >>>
    >>> # Find similar documents and predict the category
    >>> cl.find('The rocket was launched to the moon', k=5)
    >>> cl.predict('The rocket was launched to the moon')

    """

    def __init__(self,
                 method='model2vec',
                 embedding='tsne',
                 language='english',
                 model=None,
                 split=None,
                 chunk_size=300,
                 n_components=50,
                 params_preprocessing=None,
                 ext=tuple(READERS),
                 verbose='info'):
        """Initialize clusttext with user-defined parameters."""
        if method not in METHODS: raise ValueError(f'method="{method}" is unknown. Choose from {METHODS}')
        if embedding not in EMBEDDINGS: raise ValueError(f'embedding="{embedding}" is unknown. Choose from {EMBEDDINGS}')
        if split not in SPLITS: raise ValueError(f'split="{split}" is unknown. Choose from {SPLITS}')
        if not set(ext) <= set(READERS): raise ValueError(f'ext={ext} is not supported. Choose from {tuple(READERS)}')

        set_logger(verbose)
        self.params = {'method': method, 'embedding': embedding, 'language': language, 'model': model, 'split': split, 'chunk_size': chunk_size, 'n_components': n_components, 'ext': ext}
        self.params_preprocessing = {'language': language, **(params_preprocessing or {})}
        self.clean_init()

    def clean_init(self):
        """Remove previous results."""
        self.results = {}
        self.results_unique = {}
        self.results_find = {}
        self.params_clusteval = {}
        self.clusteval = None
        self.extractor = get_extractor(self.params['method'], self.params['model'], self.params['language'], self.params['n_components'])

    def fit_transform(self, X, cluster='agglomerative', evaluate='silhouette', metric='euclidean', linkage='ward', min_clust=3, max_clust=25, cluster_space=None, black_list=None, recursive=True):
        """Group documents that are similar in content.

        Parameters
        ----------
        X : str, list of str or pd.DataFrame
            The input can be:
                * "c://temp//" : Path to directory with documents.
                * ['c://temp//file1.pdf', 'c://file2.docx', ...] : List of exact pathnames.
                * ['This is a text', 'This is another text', ...] : List of texts.
                * pd.DataFrame : The first column contains the texts and the index contains the names.
        cluster, evaluate, metric, linkage, min_clust, max_clust, cluster_space
            See cluster()
        black_list : list, (default: None)
            Names of directories to exclude, including their subdirectories.
        recursive : bool, (default: True)
            Search through all subdirectories.

        Returns
        -------
        dict
            See the attribute "results" in the description of Clusttext.

        Examples
        --------
        >>> from clusttext import Clusttext
        >>> cl = Clusttext(split='chapter')
        >>> results = cl.fit_transform('c://temp//documents')
        >>> cl.scatter()

        """
        if isinstance(X, str) and not os.path.isdir(X): raise ValueError(f'Directory does not exist: {X}')

        self.clean_init()
        self.results = self.import_data(X, black_list=black_list, recursive=recursive)
        self.results['feat'] = self.extract_feat(self.results['clean'])
        self.results['xycoord'] = self.embedding(self.results['feat'], metric=metric)
        self.cluster(cluster=cluster, evaluate=evaluate, metric=metric, linkage=linkage, min_clust=min_clust, max_clust=max_clust, cluster_space=cluster_space)
        return self.results

    def import_data(self, X, black_list=None, recursive=True):
        """Read, split and clean the documents.

        Parameters
        ----------
        X : str, list of str or pd.DataFrame
            See fit_transform(). A single file or a single text is also allowed.
        black_list : list, (default: None)
            Names of directories to exclude, including their subdirectories.
        recursive : bool, (default: True)
            Search through all subdirectories.

        Returns
        -------
        dict
            With the keys 'text', 'clean', 'pathnames', 'filenames' and 'document'.

        """
        texts, pathnames, names = self._read(X, black_list, recursive)

        out = {'text': [], 'clean': [], 'pathnames': [], 'filenames': [], 'document': []}
        for i, text in enumerate(texts):
            parts = split_text(text, split=self.params['split'], chunk_size=self.params['chunk_size'])
            cleaned = preprocessing(parts, **self.params_preprocessing)
            if not any(cleaned): logger.warning(f'No text found in <{names[i]}>. This document is skipped.')
            for nr, (part, clean) in enumerate(zip(parts, cleaned), start=1):
                if not clean: continue
                out['text'].append(part)
                out['clean'].append(clean)
                out['pathnames'].append(pathnames[i])
                out['filenames'].append(f'{names[i]} [{nr}]' if len(parts) > 1 else names[i])
                out['document'].append(i)

        if not out['text']: raise ValueError('No documents with text are found.')
        logger.info(f"[{len(texts)}] documents are imported as [{len(out['text'])}] texts.")
        return {key: np.array(values, dtype=int if key == 'document' else object) for key, values in out.items()}

    def _read(self, X, black_list, recursive):
        """Return the texts, pathnames and names for all types of input."""
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, 0].fillna('').astype(str).tolist(), [None] * len(X), _make_unique(X.index.astype(str))
        if isinstance(X, str):
            X = listdir(X, ext=self.params['ext'], black_list=black_list, recursive=recursive) if os.path.isdir(X) else [X]

        texts, pathnames, names = [], [], []
        for i, item in enumerate(tqdm(X, disable=disable_tqdm(), desc='[clusttext]')):
            is_file = os.path.isfile(item) if len(item) < 1000 else False
            if not is_file and get_extension(item) in self.params['ext']:
                logger.warning(f'File does not exist: <{item}>')
                continue
            texts.append(read_text(item) if is_file else item)
            pathnames.append(item if is_file else None)
            names.append(os.path.basename(item) if is_file else f'text_{i}')

        # The same file name can exist in multiple directories
        duplicated = pd.Series(names).duplicated(keep=False)
        names = [pathname if twice and pathname else name for name, pathname, twice in zip(names, pathnames, duplicated)]
        return texts, pathnames, _make_unique(names)

    def extract_feat(self, texts):
        """Extract features from cleaned texts.

        Parameters
        ----------
        texts : list of str
            Cleaned texts.

        Returns
        -------
        np.ndarray
            Features [samples x features]. Each row has length 1. The euclidean distance therefore gives the same
            order as the cosine distance.

        """
        feat = self.extractor.fit_transform(texts)
        logger.info(f"Extracted features using [{self.params['method']}]: samples={feat.shape[0]}, features={feat.shape[1]}")
        return feat

    def embedding(self, X, metric='euclidean', method='default'):
        """Compute the x,y coordinates for the features.

        Parameters
        ----------
        X : np.ndarray
            Features [samples x features].
        metric : str, (default: 'euclidean')
            Distance measure, such as 'euclidean' or 'cosine'. Only used for 'tsne'.
        method : str, (default: 'default')
            'tsne', 'pca' or None, see the parameter "embedding" of Clusttext. The default is the method that is set
            during initialization.

        Returns
        -------
        np.ndarray
            Coordinates [samples x 2].

        """
        if method == 'default': method = self.params['embedding']
        if method not in EMBEDDINGS: raise ValueError(f'method="{method}" is unknown. Choose from {EMBEDDINGS}')
        if X.shape[0] < 3: return np.zeros((X.shape[0], 2))
        if method is None: return X[:, :2]
        logger.info(f'Compute [{method}] embedding')
        if method == 'pca':
            n_components = min(2, X.shape[1])
            model = pca(n_components=n_components, detect_outliers=None, random_state=42, verbose='warning')
            xycoord = model.fit_transform(X)['PC'].values
            return np.pad(xycoord, ((0, 0), (0, 2 - n_components)))
        perplexity = min(30, max(1, X.shape[0] // 3))
        # The coordinates depend on the number of cores. A single core gives the same results in each run.
        with threadpool_limits(1):
            return TSNE(n_components=2, init='pca', metric=metric, perplexity=perplexity, random_state=42).fit_transform(X)

    def _get_xycoord(self, method):
        """Return the x,y coordinates for 'tsne' or 'pca'. These are computed once and stored in the results."""
        if method == self.params['embedding']: return self.results['xycoord']
        key = f'xycoord_{method}'
        if key not in self.results: self.results[key] = self.embedding(self.results['feat'], metric=self.params_clusteval['metric'], method=method)
        return self.results[key]

    def cluster(self, cluster='agglomerative', evaluate='silhouette', metric='euclidean', linkage='ward', min_clust=3, max_clust=25, cluster_space=None):
        """Detect the optimal number of clusters.

        This function is build on clusteval. It can be used after fit_transform() to try other settings without reading
        the documents again. The categories are set again to the keywords.

        Parameters
        ----------
        cluster : str, (default: 'agglomerative')
            'agglomerative', 'kmeans', 'dbscan' or 'hdbscan'. The last one requires: pip install hdbscan
            Documents that dbscan and hdbscan can not assign to a cluster have the label -1 and category 'noise'.
        evaluate : str, (default: 'silhouette')
            'silhouette', 'dbindex' or 'derivative'
        metric : str, (default: 'euclidean')
            Distance measure, such as 'euclidean' or 'cosine'. The linkage 'ward' requires 'euclidean'.
        linkage : str, (default: 'ward')
            'ward', 'single', 'complete', 'average', 'weighted', 'centroid' or 'median'
        min_clust : int, (default: 3)
            Minimum number of clusters that is evaluated.
        max_clust : int, (default: 25)
            Maximum number of clusters that is evaluated.
        cluster_space : str, (default: None)
            * 'high': Cluster on the features.
            * 'low': Cluster on the x,y coordinates.
            * None: 'low' for the methods 'bow' and 'tfidf' because these result in too many clusters on the features, and 'high' for all others.

        Returns
        -------
        np.ndarray
            Cluster labels.

        """
        self._check_status()
        if cluster_space is None: cluster_space = 'low' if self.params['method'] in ('bow', 'tfidf') else 'high'
        self.params_clusteval = {'cluster': cluster, 'evaluate': evaluate, 'metric': metric, 'linkage': linkage, 'min_clust': min_clust, 'max_clust': max_clust, 'cluster_space': cluster_space}
        feat = self.results['xycoord'] if cluster_space == 'low' else self.results['feat']

        n_samples = feat.shape[0]
        if n_samples < min_clust + 2:
            logger.warning(f'[{n_samples}] texts are not enough for a minimum of [{min_clust}] clusters. All texts are placed in one cluster.')
            self.clusteval = None
            labels = np.zeros(n_samples, dtype=int)
        else:
            # clusteval evaluates the range up to max_clust, and there should be fewer clusters than samples.
            max_clust = max(min(max_clust, n_samples - 1), min_clust + 1)
            self.clusteval = clusteval(cluster=cluster, evaluate=evaluate, metric=metric, linkage=linkage, min_clust=min_clust, max_clust=max_clust, verbose=get_logger())
            self.clusteval.fit(feat)
            labels = self.clusteval.results['labx']
            # For kmeans, clusteval starts counting at -1. This label is only used for noise in case of (h)dbscan.
            if cluster == 'kmeans': labels = np.unique(labels, return_inverse=True)[1]

        self._set_labels(labels)
        return self.results['labels']

    def _set_labels(self, labels):
        """Store the cluster labels and everything that depends on it."""
        self.results['labels'] = np.asarray(labels)
        # These names belong to the previous clusters
        self.results.pop('categories_llm', None)
        self.set_categories()
        self.unique()

    def unique(self):
        """Find the most typical document per cluster, which is the document closest to the center of the cluster.

        Returns
        -------
        dict
            With the keys 'labels', 'idx', 'filenames', 'pathnames' and 'xycoord_center'. One item per cluster.

        """
        self._check_status()
        labels = np.unique(self.results['labels'])
        idx, xycoord_center = [], []
        for label in labels:
            members = np.where(self.results['labels'] == label)[0]
            idx.append(self._typical_documents(label)[0])
            xycoord_center.append(self.results['xycoord'][members].mean(axis=0))

        self.results_unique = {'labels': labels, 'idx': np.array(idx), 'filenames': self.results['filenames'][idx], 'pathnames': self.results['pathnames'][idx], 'xycoord_center': np.vstack(xycoord_center)}
        return self.results_unique

    def keywords(self, n=10):
        """Return the words that describe each cluster best.

        Parameters
        ----------
        n : int, (default: 10)
            Maximum number of keywords per cluster.

        Returns
        -------
        dict
            For each cluster label a dict with {word: score}. The best word comes first.

        """
        self._check_status()
        return get_keywords(self.results['clean'], self.results['labels'], n=n, language=self.params['language'])

    def set_categories(self, categories='keywords', n_docs=3, n_chars=1000, **kwargs):
        """Give each cluster a name.

        Parameters
        ----------
        categories : str, list or dict, (default: 'keywords')
            * 'keywords': The three words that describe the cluster best.
            * 'topics': The best match with 17 general topics, such as 'sport' and 'health'.
            * 'llm': A large language model (LLM) thinks of a name, based on the keywords and the most typical documents. The names are stored in results['categories_llm'], and results['categories'] does not change.
            * ['invoice', 'contract', ...]: The best match with these known categories. A few words work better than one word. Clusters with the same best match are combined into one category.
            * {0: 'invoice', 1: 'contract', ...}: Your own name per cluster label. Other clusters keep their name.
        n_docs : int, (default: 3)
            Only for 'llm': number of typical documents per cluster that the model reads.
        n_chars : int, (default: 1000)
            Only for 'llm': number of characters that the model reads per document.
        **kwargs
            Only for 'llm': the connection, see clusttext.LLM(). The most important parameters are:
                * endpoint: Address of the API. (default: 'http://localhost:1234/v1/chat/completions')
                * model: Name of the model. None uses an available model on your own computer.
                * username, password: Login. Use only the password for an API key.
                * timeout: Maximum number of seconds to wait for an answer. (default: 600)

        Returns
        -------
        dict
            Name of the category for each cluster label.

        Notes
        -----
        The best match is the category for which the meaning is closest to the average document in the cluster.
        This uses the small embedding model and no large language model. There is always a best match, even if none of
        the categories fit.

        With 'llm', parts of the documents are sent to the endpoint. By default, this is your own computer. The login is
        not stored in the model.

        Examples
        --------
        >>> # LM Studio on your own computer
        >>> names = cl.set_categories('llm')
        >>> cl.results['categories_llm']
        >>>
        >>> # Use the names of the LLM also in the other functions, such as find() and predict()
        >>> cl.set_categories(names)
        >>>
        >>> # Ollama
        >>> cl.set_categories('llm', endpoint='http://localhost:11434/v1/chat/completions', model='llama3.2')
        >>>
        >>> # Cloud service with an API key
        >>> cl.set_categories('llm', endpoint='https://api.openai.com/v1/chat/completions', model='...', password='...')

        """
        self._check_status()
        labels = [int(label) for label in np.unique(self.results['labels'])]
        use_llm = isinstance(categories, str) and categories == 'llm'
        if kwargs and not use_llm: raise TypeError(f'{list(kwargs)} can only be used with categories="llm".')
        if isinstance(categories, dict):
            unknown = set(categories) - set(labels)
            if unknown: raise ValueError(f'Unknown cluster labels: {unknown}. Choose from {labels}')
            names = {**self._get_categories(), **categories}
        elif isinstance(categories, str) and categories == 'keywords':
            names = {label: ', '.join(words) or f'cluster {label}' for label, words in self.keywords(n=3).items()}
        elif isinstance(categories, str) and categories == 'topics':
            names = self._match_categories(labels, TOPICS)
        elif use_llm:
            names = self._llm_categories(labels, LLM(**kwargs), n_docs, n_chars)
        elif isinstance(categories, str):
            raise ValueError(f'categories="{categories}" is unknown. Choose "keywords", "topics", "llm", a list or a dict.')
        else:
            names = self._match_categories(labels, categories)

        if -1 in names and not isinstance(categories, dict): names[-1] = 'noise'
        self.results['categories_llm' if use_llm else 'categories'] = np.array([names[label] for label in self.results['labels']], dtype=object)
        return names

    def _get_categories(self):
        """Return the current name for each cluster label."""
        return {int(label): category for label, category in zip(self.results['labels'], self.results['categories'])}

    def _llm_categories(self, labels, llm, n_docs, n_chars):
        """Return for each cluster label the name that is given by the LLM."""
        keywords = self.keywords()
        names = {}
        for label in tqdm(labels, disable=disable_tqdm(), desc='[clusttext]'):
            words = list(keywords[label])
            fallback = ', '.join(words[:3]) or f'cluster {label}'
            # Noise has no common subject
            if label == -1:
                names[label] = fallback
                continue
            texts = [' '.join(self.results['text'][i].split())[:n_chars] for i in self._typical_documents(label)[:n_docs]]
            names[label] = llm.name_cluster(words, texts, used=[name for key, name in names.items() if key != -1], language=self.params['language'])
            if not names[label]:
                logger.warning(f'The model gave no usable name for cluster [{label}]. The keywords are used instead.')
                names[label] = fallback
        # Clusters with the same name would be combined into one category
        return dict(zip(names, _make_unique(names.values())))

    def _typical_documents(self, label):
        """Return the positions of the documents in the cluster. The document closest to the center comes first."""
        members = np.where(self.results['labels'] == label)[0]
        center = self.results['feat'][members].mean(axis=0, keepdims=True)
        return members[np.argsort(distance.cdist(self.results['feat'][members], center).ravel(), kind='stable')]

    def _match_categories(self, labels, categories):
        """Return for each cluster label the category that is closest in meaning."""
        if isinstance(self.extractor, EmbeddingFeatures):
            extractor, feat = self.extractor, self.results['feat']
        else:
            # Word counts can not compare the meaning of a category with that of a document.
            extractor = get_extractor('model2vec', language=self.params['language'])
            feat = extractor.transform(self.results['clean'])

        centers = np.vstack([feat[self.results['labels'] == label].mean(axis=0) for label in labels])
        best = distance.cdist(centers, extractor.transform(categories), metric='cosine').argmin(axis=1)
        return {label: categories[i] for label, i in zip(labels, best)}

    def documents(self):
        """Summarize the categories per document. This is mainly useful when the documents are split.

        Returns
        -------
        pd.DataFrame
            One row per document with the most common category, and the share of the text parts per category.

        """
        self._check_status()
        shares = pd.crosstab(self.results['document'], self.results['categories'], normalize='index')
        first = np.unique(self.results['document'], return_index=True)[1]
        shares.insert(0, 'main_category', shares.idxmax(axis=1))
        shares.insert(0, 'pathname', self.results['pathnames'][first])
        return shares.rename_axis(index='document', columns=None)

    def find(self, Xnew, k=None, alpha=0.05):
        """Find the documents that are most similar to the input.

        Parameters
        ----------
        Xnew : str, list of str or pd.DataFrame
            Path to a file or directory, or text. See fit_transform()
        k : int, (default: None)
            Return the k nearest documents.
        alpha : float, (default: 0.05)
            Return the documents that are closer than this fraction of all distances between the fitted documents.
            With alpha=0.05, the distance is among the smallest 5%.
            If both k and alpha are specified, the documents that satisfy at least one of them are returned.

        Returns
        -------
        dict
            For each input a pd.DataFrame with the similar documents. The most similar document comes first.
                * 'filename', 'pathname', 'category'
                * 'idx': Position of the document in results.
                * 'distance': Distance to the input.
                * 'y_proba': Fraction of all distances that is smaller. Lower is more similar.

        Examples
        --------
        >>> out = cl.find('c://temp//new_document.pdf', k=5, alpha=None)
        >>> out['new_document.pdf']

        """
        self._check_status()
        if k is None and alpha is None: raise ValueError('Specify "k" and/or "alpha".')
        new, dist = self._compute_distances(Xnew)
        feat = self.results['feat']
        reference = np.sort(distance.pdist(feat, metric=self.params_clusteval['metric']))

        self.results_find = {}
        for name, d in zip(new['filenames'], dist):
            order = np.argsort(d)
            y_proba = np.searchsorted(reference, d[order]) / max(1, len(reference))
            keep = np.zeros(len(order), dtype=bool)
            if k is not None: keep[:k] = True
            if alpha is not None: keep |= y_proba <= alpha
            idx = order[keep]
            self.results_find[name] = pd.DataFrame({
                'filename': self.results['filenames'][idx],
                'category': self.results['categories'][idx],
                'distance': d[idx],
                'y_proba': y_proba[keep],
                'pathname': self.results['pathnames'][idx],
                'idx': idx,
            })
        return self.results_find

    def predict(self, Xnew, k=5):
        """Predict the category of new documents.

        The prediction is the most common category among the k nearest documents.

        Parameters
        ----------
        Xnew : str, list of str or pd.DataFrame
            Path to a file or directory, or text. See fit_transform()
        k : int, (default: 5)
            Number of nearest documents.

        Returns
        -------
        pd.DataFrame
            One row per text.
                * 'filename'
                * 'category': Predicted category.
                * 'share': Fraction of the k nearest documents with this category. A low value is an uncertain prediction.
                * 'distance': Average distance to the k nearest documents.

        """
        self._check_status()
        new, dist = self._compute_distances(Xnew)
        rows = []
        for name, d in zip(new['filenames'], dist):
            nearest = np.argsort(d)[:k]
            # In case of a tie, the category of the nearest document is taken.
            counts = pd.Series(self.results['categories'][nearest]).value_counts(normalize=True, sort=False)
            rows.append({'filename': name, 'category': counts.idxmax(), 'share': counts.max(), 'distance': d[nearest].mean()})
        return pd.DataFrame(rows)

    def _compute_distances(self, Xnew):
        """Import new documents and return these with the distances [new documents x fitted documents]."""
        new = self.import_data(Xnew)
        feat = self.extractor.transform(new['clean'])
        return new, distance.cdist(feat, self.results['feat'], metric=self.params_clusteval['metric'])

    def scatter(self, kind='interactive', size=None, cmap='tab10', title='Clusttext', filepath=None, showfig=True, **kwargs):
        """Create an interactive or static scatter plot.

        Each dot is a document (or a part of it) and the color is the category.

        Parameters
        ----------
        kind : str, (default: 'interactive')
            * 'interactive': Plot in the browser with d3blocks. Hover over a dot to see the file name, the category and the first part of the text. Click on a dot to see all its results. Switch between the t-SNE and PCA coordinates at the top.
            * 'static': Matplotlib figure with scatterd. The coordinates are those of the parameter "embedding" of Clusttext.
        size : int, (default: None)
            Size of the dots. None uses 6 for 'interactive' and 100 for 'static'.
        cmap : str, (default: 'tab10')
            Colormap for the categories.
        title : str, (default: 'Clusttext')
            Title of the browser tab or the figure.
        filepath : str, (default: None)
            * 'interactive': Path to the html file. None uses 'clusttext.html'. A name without directory is stored in the temporary directory.
            * 'static': Path to the image, such as 'c://temp//scatter.png'. None does not save the figure.
        showfig : bool, (default: True)
            * 'interactive': Open the plot in the browser.
            * 'static': False closes the figure, so that it is not shown.
        **kwargs
            All other parameters of D3Blocks().scatter() or scatterd(), such as dark_mode=False for 'interactive' and
            density=True for 'static'.

        Returns
        -------
        D3Blocks object for 'interactive', or tuple (fig, ax) for 'static'

        Examples
        --------
        >>> cl.scatter()
        >>> fig, ax = cl.scatter('static')
        >>>
        >>> # Color the dots on the names of the LLM
        >>> cl.scatter('static', labels=cl.results['categories_llm'])

        """
        if kind not in ('interactive', 'static'): raise ValueError(f'kind="{kind}" is unknown. Choose "interactive" or "static".')
        self._check_status()
        embedding = self.params['embedding']
        if kind == 'static':
            return plots.scatter_static(self.results['xycoord'], self.results['categories'], EMBEDDING_NAMES[embedding], size=size or 100, cmap=cmap, title=title, filepath=filepath, showfig=showfig, **kwargs)

        # The coordinates that are chosen by the user are shown first
        methods = sorted(('tsne', 'pca'), key=lambda method: method != embedding)
        xycoords = {EMBEDDING_NAMES[method]: self._get_xycoord(method) for method in methods}
        if embedding is None: xycoords = {EMBEDDING_NAMES[None]: self.results['xycoord'], **xycoords}
        return plots.scatter(xycoords, self._get_properties(), size=size or 6, cmap=cmap, title=title, filepath=filepath or 'clusttext.html', showfig=showfig, **kwargs)

    def _get_properties(self):
        """Return a dataframe with all results that have one value per document."""
        return pd.DataFrame({key: self.results[key] for key in PROPERTIES if key in self.results})

    def plot_wordcloud(self, n=50, cmap='viridis', figsize=(15, 10)):
        """Plot a word cloud per cluster. The larger the word, the better it describes the cluster.

        Parameters
        ----------
        n : int, (default: 50)
            Maximum number of words per cluster.
        cmap : str, (default: 'viridis')
            Colormap for the words.
        figsize : tuple, (default: (15, 10))
            Size of the figure (width, height).

        Returns
        -------
        tuple (fig, axes)

        """
        keywords = self.keywords(n=n)
        categories = self._get_categories()
        titles = [f'{label}: {categories[label]}' for label in keywords]
        return plots.wordcloud(keywords, titles, cmap=cmap, figsize=figsize)

    def plot_find(self, figsize=(12, 6)):
        """Plot the similar documents for each input of find().

        Parameters
        ----------
        figsize : tuple, (default: (12, 6))
            Size of the figure (width, height).

        Returns
        -------
        list of tuple (fig, ax)

        """
        if not self.results_find: logger.warning('No results to plot. Hint: first run find()')
        return [plots.similar_documents(name, matches, figsize=figsize) for name, matches in self.results_find.items() if len(matches) > 0]

    def dendrogram(self, max_d=None, figsize=(15, 10), update_labels=False):
        """Plot the dendrogram.

        Parameters
        ----------
        max_d : float, (default: None)
            Height at which the tree is cut into clusters. None uses the optimal height.
        figsize : tuple, (default: (15, 10))
            Size of the figure (width, height).
        update_labels : bool, (default: False)
            Use the clusters of this cut from now on. The categories are set again to the keywords.

        Returns
        -------
        dict
            Output of clusteval, with the cluster labels in 'labels'.

        """
        self._check_status()
        if self.clusteval is None or not hasattr(self.clusteval, 'Z'):
            logger.warning('The dendrogram is only available for cluster="agglomerative".')
            return None
        out = self.clusteval.dendrogram(max_d=max_d, figsize=figsize)
        out['labels'] = out.pop('labx')
        if update_labels: self._set_labels(out['labels'])
        return out

    def move_to_dir(self, savedir, action='copy', overwrite=False):
        """Copy or move the files into one directory per category.

        Documents that are split are placed in the directory of their most common category.

        Parameters
        ----------
        savedir : str
            Directory in which the directories with the categories are created.
        action : str, (default: 'copy')
            'copy' or 'move'
        overwrite : bool, (default: False)
            Overwrite files that already exist.

        Returns
        -------
        dict
            For each pathname the new pathname, or None when the file already exists and is not overwritten.

        """
        if action not in ('copy', 'move'): raise ValueError(f'action="{action}" is unknown. Choose "copy" or "move".')
        documents = self.documents().dropna(subset='pathname')
        status = {}
        for category, pathnames in documents.groupby('main_category')['pathname']:
            status.update(move_files(pathnames, os.path.join(savedir, _make_dirname(category)), action=action, overwrite=overwrite))
        if action == 'move':
            self.results['pathnames'] = np.array([status.get(pathname) or pathname for pathname in self.results['pathnames']], dtype=object)
            self.unique()
        return status

    def save(self, filepath='clusttext.pkl', overwrite=False):
        """Save the model in a pickle file.

        Parameters
        ----------
        filepath : str, (default: 'clusttext.pkl')
            Path to the file.
        overwrite : bool, (default: False)
            Overwrite the file if it exists.

        Returns
        -------
        bool
            True if the file is saved.

        """
        keys = ['params', 'params_preprocessing', 'params_clusteval', 'results', 'results_unique', 'results_find', 'extractor', 'clusteval']
        return pypickle.save(filepath, {key: getattr(self, key) for key in keys}, overwrite=overwrite)

    def load(self, filepath='clusttext.pkl'):
        """Restore a saved model. Only load files that you trust.

        Parameters
        ----------
        filepath : str, (default: 'clusttext.pkl')
            Path to the file.

        """
        data = pypickle.load(filepath)
        if data is None: raise ValueError(f'Could not load <{filepath}>')
        for key, value in data.items():
            setattr(self, key, value)

    def import_example(self, data='newsgroups', n=500):
        """Import example dataset. See clusttext.import_example()"""
        return import_example(data=data, n=n)

    def _check_status(self):
        if 'feat' not in self.results: raise ValueError('There are no results yet. Hint: first run fit_transform(X)')


def _make_unique(names):
    """Add a number to names that occur more than once."""
    names = pd.Series(names, dtype=object)
    count = names.groupby(names).cumcount()
    return [f'{name} ({nr + 1})' if nr else name for name, nr in zip(names, count)]


def _make_dirname(category):
    """Replace the characters that are not allowed in directory names."""
    return ''.join('_' if char in '<>:"/\\|?*' else char for char in category).strip(' .') or 'category'
