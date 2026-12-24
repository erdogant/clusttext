import docx
import matplotlib.pyplot as plt
import pytest

from clusttext.readers import read_text

WORDS = 'The café opened a second kitchen in 2024'


def write_txt(pathname):
    pathname.write_text(WORDS, encoding='utf-8')


def write_docx(pathname):
    document = docx.Document()
    document.add_paragraph(WORDS)
    document.save(pathname)


def write_pdf(pathname):
    with plt.rc_context({'pdf.fonttype': 42}):
        fig = plt.figure()
        fig.text(0.1, 0.5, WORDS)
        fig.savefig(pathname)
        plt.close(fig)


@pytest.mark.parametrize('name, write', [('a.txt', write_txt), ('a.md', write_txt), ('a.docx', write_docx), ('a.PDF', write_pdf)])
def test_same_text_for_all_file_types(tmp_path, name, write):
    write(tmp_path / name)
    assert read_text(str(tmp_path / name)).split() == WORDS.split()


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-8-sig', 'utf-16', 'cp1252'])
def test_txt_encodings(tmp_path, encoding):
    (tmp_path / 'a.txt').write_text(WORDS, encoding=encoding)
    assert read_text(str(tmp_path / 'a.txt')) == WORDS


def test_docx_headings_and_tables(tmp_path):
    document = docx.Document()
    document.add_heading('Results', level=2)
    document.add_table(rows=1, cols=2).rows[0].cells[1].text = 'cell'
    document.save(tmp_path / 'a.docx')
    assert read_text(str(tmp_path / 'a.docx')).split() == ['##', 'Results', 'cell']


@pytest.mark.parametrize('name', ['a.pdf', 'a.docx'])
def test_damaged_file_gives_empty_text(tmp_path, name):
    (tmp_path / name).write_bytes(b'not a real file')
    assert read_text(str(tmp_path / name)) == ''
