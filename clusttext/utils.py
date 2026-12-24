"""Utils.

Name        : utils.py
Author      : Erdogan Taskesen
Contact     : erdogant@gmail.com
github      : https://github.com/erdogant/clusttext
Licence     : See licences

"""
import logging
import os
import shutil

import datazets as dz
import numpy as np
from sklearn.datasets import fetch_20newsgroups

from clusttext.readers import READERS, get_extension

logger = logging.getLogger(__name__)


# %% Files
def listdir(dirpath, ext=tuple(READERS), black_list=None, recursive=True):
    """Collect the documents from a directory.

    Parameters
    ----------
    dirpath : str
        Path to directory; "/tmp" or "c://temp/"
    ext : list, (default: ['txt', 'md', 'pdf', 'docx'])
        Extensions to collect.
    black_list : list, (default: None)
        Names of directories to exclude, including their subdirectories.
    recursive : bool, (default: True)
        Search through all subdirectories.

    Returns
    -------
    list of str
        Sorted full pathnames.

    Examples
    --------
    >>> from clusttext import listdir
    >>> pathnames = listdir('c://temp//documents')

    """
    pathnames = []
    for root, dirnames, filenames in os.walk(dirpath):
        # Changing dirnames in place determines which subdirectories are visited
        dirnames[:] = [name for name in dirnames if recursive and name not in (black_list or [])]
        # Word creates temporary files that start with ~$
        pathnames += [os.path.join(root, name) for name in filenames if get_extension(name) in ext and not name.startswith('~$')]

    logger.info(f'[{len(pathnames)}] documents are collected from path <{dirpath}>')
    return sorted(pathnames)


def move_files(pathnames, savedir, action='copy', overwrite=False):
    """Copy or move files to a directory.

    Parameters
    ----------
    pathnames : list of str
        Files to copy or move.
    savedir : str
        Destination. The directory is created if needed.
    action : str, (default: 'copy')
        'copy' or 'move'
    overwrite : bool, (default: False)
        Overwrite files that already exist in the destination.

    Returns
    -------
    dict
        For each pathname the new pathname, or None when the file already exists and is not overwritten.

    """
    os.makedirs(savedir, exist_ok=True)
    transfer = shutil.move if action == 'move' else shutil.copy2

    status = {}
    for pathname in pathnames:
        destination = os.path.join(savedir, os.path.basename(pathname))
        if os.path.exists(destination) and not overwrite:
            logger.warning(f'<{destination}> already exists. Skipping <{pathname}>.')
            status[pathname] = None
            continue
        transfer(pathname, destination)
        logger.info(f'{action}> {pathname} -> {destination}')
        status[pathname] = destination
    return status


# %% Example data
def import_example(data='newsgroups', n=500):
    """Import example dataset.

    Parameters
    ----------
    data : str, (default: 'newsgroups')
        * 'newsgroups': Messages about space, hockey, medicine, cars and religion. Downloaded with scikit-learn.
        * Any other name is retrieved from datazets, see https://github.com/erdogant/datazets
    n : int, (default: 500)
        Number of messages. Only used for 'newsgroups'.

    Returns
    -------
    tuple (list of str, numpy array)
        The texts and the names of the true categories in case of 'newsgroups'. Otherwise, the output of datazets.

    """
    if data != 'newsgroups':
        return dz.get(data)
    categories = ['sci.space', 'rec.sport.hockey', 'sci.med', 'rec.autos', 'soc.religion.christian']
    news = fetch_20newsgroups(categories=categories, remove=('headers', 'footers', 'quotes'), random_state=42)
    return news.data[:n], np.array(news.target_names)[news.target[:n]]


# %% Verbosity
def set_logger(verbose='info'):
    """Set the level of the messages.

    Parameters
    ----------
    verbose : str or int, (default: 'info')
        * [0, 60, None, 'silent', 'off', 'no']: No message.
        * [10, 'debug']: Messages from debug level and higher.
        * [20, 'info']: Messages from info level and higher.
        * [30, 'warning']: Messages from warning level and higher.
        * [50, 'error', 'critical']: Messages from critical level and higher.

    """
    levels = {'silent': 60, 'off': 60, 'no': 60, 'debug': 10, 'info': 20, 'warning': 30, 'error': 50, 'critical': 50}
    for name in ('clusttext', 'clusteval'):
        logging.getLogger(name).setLevel(levels.get(verbose, verbose) or 60)


def get_logger():
    """Return the level of the messages."""
    return logger.getEffectiveLevel()


def disable_tqdm():
    """Return True when progress bars should be hidden."""
    return get_logger() >= 30
