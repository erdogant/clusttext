"""Clean texts and split long texts.

Name        : preprocess.py
Author      : Erdogan Taskesen
Contact     : erdogant@gmail.com
github      : https://github.com/erdogant/clusttext
Licence     : See licences

"""
import re

from stop_words import get_stop_words

URL = r'(?:https?://|www\.)\S+'
EMAIL = r'\S+@\S+\.\w+'
SENTENCE_END = r'(?<=[.!?])\s+|\n\s*\n'
MARKDOWN_HEADING = r'^(#{1,6})\s+\S'
# Headings in plain text, such as "Chapter 2" or "3. Results"
PLAIN_HEADING = r'^\s*(?:(?i:chapter|hoofdstuk|kapitel|chapitre|cap[ií]tulo)\s+\w+.*|\d{1,2}\.?\s+[A-Z][^.]{2,80})$'
# Chapters with fewer words are joined with the next chapter
MIN_CHAPTER_WORDS = 20


def preprocessing(texts,
                  lowercase=False,
                  remove_urls=True,
                  remove_emails=True,
                  remove_numbers=False,
                  remove_punctuation=False,
                  remove_stopwords=False,
                  min_word_length=1,
                  language='english'):
    """Clean one or multiple texts.

    The default settings only remove noise, because embedding models work best on natural sentences.
    The methods 'bow' and 'tfidf' always ignore the case, punctuation and stopwords, whatever is set here.

    Parameters
    ----------
    texts : str or list of str
        Text(s) to clean.
    lowercase : bool, (default: False)
        Convert to lowercase.
    remove_urls : bool, (default: True)
        Remove web addresses.
    remove_emails : bool, (default: True)
        Remove e-mail addresses.
    remove_numbers : bool, (default: False)
        Remove all digits.
    remove_punctuation : bool, (default: False)
        Replace everything that is not a letter, digit or white space with a space.
    remove_stopwords : bool, (default: False)
        Remove common words such as "the" and "and" in the given language.
    min_word_length : int, (default: 1)
        Remove words with fewer characters.
    language : str, (default: 'english')
        Language of the stopwords, such as 'english' or 'dutch'.

    Returns
    -------
    str or list of str
        Cleaned text(s), in the same form as the input.

    Examples
    --------
    >>> from clusttext import preprocessing
    >>> preprocessing('Visit https://erdogant.github.io for 10 examples!', remove_numbers=True, remove_punctuation=True)
    'Visit for examples'

    """
    stopwords = set(get_stop_words(language)) if remove_stopwords else set()

    def clean(text):
        if remove_urls: text = re.sub(URL, ' ', text)
        if remove_emails: text = re.sub(EMAIL, ' ', text)
        if lowercase: text = text.lower()
        if remove_numbers: text = re.sub(r'\d+', ' ', text)
        # Stopwords can contain punctuation (don't) and are therefore removed first.
        words = [word for word in text.split() if word.lower().strip('.,;:!?()"') not in stopwords]
        text = ' '.join(words)
        if remove_punctuation: text = re.sub(r'[^\w\s]|_', ' ', text)
        return ' '.join(word for word in text.split() if len(word) >= min_word_length)

    return clean(texts) if isinstance(texts, str) else [clean(text) for text in texts]


def split_text(text, split=None, chunk_size=300):
    """Split a text into parts.

    Parameters
    ----------
    text : str
        Text to split.
    split : str, (default: None)
        * None: Do not split.
        * 'chapter': Split at the headings. The text is not split when no headings are found.
        * 'chunk': Split into chunks of whole sentences.
    chunk_size : int, (default: 300)
        Maximum number of words in a chunk. Only used with split='chunk'.

    Returns
    -------
    list of str
        Parts of the text.

    """
    if split == 'chapter':
        return _split_chapters(text)
    if split == 'chunk':
        return _split_chunks(text, chunk_size)
    return [text]


def _split_chapters(text):
    """Split at the headings and join very short chapters with the next one."""
    lines = text.splitlines()
    starts = _find_headings(lines)
    if not starts:
        return [text]

    bounds = [0] + starts + [len(lines)]
    chapters, current = [], ''
    for start, stop in zip(bounds[:-1], bounds[1:]):
        current = '\n'.join([current] + lines[start:stop]).strip()
        if len(current.split()) >= MIN_CHAPTER_WORDS:
            chapters.append(current)
            current = ''
    # What is left over is too short to be a chapter
    if current:
        chapters[-1:] = ['\n'.join(chapters[-1:] + [current])]
    return chapters


def _find_headings(lines):
    """Return the line numbers of the chapter headings.

    A document often has one title and multiple chapters below it. The highest markdown level that is used more than
    once is therefore seen as the chapter level.
    """
    levels = {}
    for i, line in enumerate(lines):
        heading = re.match(MARKDOWN_HEADING, line)
        if heading: levels[i] = len(heading[1])

    for level in range(1, 7):
        if list(levels.values()).count(level) > 1:
            return [i for i in levels if levels[i] <= level]
    return [i for i, line in enumerate(lines) if re.match(PLAIN_HEADING, line)]


def _split_chunks(text, chunk_size):
    """Fill chunks with whole sentences. Only a sentence that is longer than chunk_size is cut."""
    chunks, current = [], []
    for sentence in re.split(SENTENCE_END, text):
        words = sentence.split()
        if current and len(current) + len(words) > chunk_size:
            chunks.append(current)
            current = []
        current = current + words
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size])
            current = current[chunk_size:]
    if current: chunks.append(current)
    return [' '.join(chunk) for chunk in chunks]
