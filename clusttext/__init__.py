import logging

from clusttext.clusttext import Clusttext
from clusttext.llm import LLM
from clusttext.preprocess import preprocessing
from clusttext.utils import import_example, listdir, set_logger

__author__ = 'Erdogan Taskesen'
__email__ = 'erdogant@gmail.com'
__version__ = '0.1.0'

# Setup package-level logger
_logger = logging.getLogger('clusttext')
_log_handler = logging.StreamHandler()
_formatter = logging.Formatter(fmt='[{asctime}] [{name:<12.12}] [{levelname:<8}] {message}', style='{', datefmt='%d-%m-%Y %H:%M:%S')
_log_handler.setFormatter(_formatter)
_log_handler.setLevel(logging.DEBUG)
if not _logger.hasHandlers():  # avoid duplicate handlers if re-imported
    _logger.addHandler(_log_handler)
_logger.setLevel(logging.DEBUG)
_logger.propagate = True  # allow submodules to inherit this handler



# module level doc-string
__doc__ = """
clusttext
=====================================================================

clusttext clusters documents (txt, md, pdf and docx) on their content, and finds and categorizes similar documents.

Example
-------
>>> from clusttext import Clusttext
>>> cl = Clusttext()
>>> X, y = cl.import_example()
>>> results = cl.fit_transform(X)
>>> cl.scatter()
>>> cl.predict('The rocket was launched to the moon')

References
----------
https://github.com/erdogant/clusttext

"""
