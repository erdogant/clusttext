import pytest

from clusttext import preprocessing
from clusttext.preprocess import split_text

FILLER = 'word ' * 30


@pytest.mark.parametrize('params, expected', [
    ({}, 'Mail or visit The 3 Cats, now!'),
    ({'lowercase': True}, 'mail or visit the 3 cats, now!'),
    ({'remove_urls': False}, 'Mail or visit https://a.com/b The 3 Cats, now!'),
    ({'remove_emails': False}, 'Mail me@a.com or visit The 3 Cats, now!'),
    ({'remove_numbers': True}, 'Mail or visit The Cats, now!'),
    ({'remove_punctuation': True}, 'Mail or visit The 3 Cats now'),
    ({'remove_stopwords': True}, 'Mail visit 3 Cats,'),
    ({'min_word_length': 4}, 'Mail visit Cats, now!'),
])
def test_preprocessing_parameters(params, expected):
    assert preprocessing('Mail me@a.com or  visit https://a.com/b\nThe 3 Cats, now!', **params) == expected


def test_preprocessing_list_and_language():
    assert preprocessing(['de kat en het huis'], remove_stopwords=True, language='dutch') == ['kat huis']


def test_no_split():
    assert split_text('One. Two.') == ['One. Two.']


def test_split_chunks_keeps_sentences_whole():
    chunks = split_text('One two three. Four five. Six seven eight nine ten eleven.', split='chunk', chunk_size=5)
    assert chunks == ['One two three. Four five.', 'Six seven eight nine ten', 'eleven.']


@pytest.mark.parametrize('headings', [('## A', '## B'), ('1. Introduction', '2 Results'), ('Chapter 1', 'CHAPTER 2: More')])
def test_split_chapters(headings):
    parts = split_text(f'# Title\n{headings[0]}\n{FILLER}\n{headings[1]}\n{FILLER}', split='chapter')
    assert len(parts) == 2
    assert headings[0] in parts[0] and parts[1].startswith(headings[1])


def test_split_chapters_joins_short_chapters_and_keeps_all_words():
    text = f'intro\n# A\n# B\n{FILLER.strip()}\n# C\nend'
    assert split_text(text, split='chapter') == [text]


def test_split_chapters_without_headings():
    assert split_text(FILLER, split='chapter') == [FILLER]
