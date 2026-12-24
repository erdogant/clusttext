"""Read the text of a file. Every file type has its own small function.

To support a new file type: write a function that takes a pathname and returns the text, and add it to READERS.

Name        : readers.py
Author      : Erdogan Taskesen
Contact     : erdogant@gmail.com
github      : https://github.com/erdogant/clusttext
Licence     : See licences

"""
import logging
import os
import re

import docx
from pypdf import PdfReader

logger = logging.getLogger(__name__)


def read_txt(pathname):
    """Read a plain text file. The encoding is UTF-8, UTF-16 or else Windows-1252."""
    with open(pathname, 'rb') as file:
        data = file.read()
    if data.startswith((b'\xff\xfe', b'\xfe\xff')):
        return data.decode('utf-16')
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError:
        return data.decode('cp1252', errors='replace')


def read_md(pathname):
    """Read a markdown file. Comments in code blocks are indented so that they are not mistaken for headings."""
    text = read_txt(pathname).replace('\r\n', '\n')
    return re.sub(r'```.*?```', lambda block: block[0].replace('\n#', '\n    #'), text, flags=re.DOTALL)


def read_pdf(pathname):
    """Read the text layer of a PDF file. Words that are hyphenated over two lines are joined."""
    text = '\n'.join(page.extract_text() for page in PdfReader(pathname).pages)
    return re.sub(r'(?<=[a-z])-\n(?=[a-z])', '', text)


def read_docx(pathname):
    """Read the paragraphs and tables of a Word file. Headings are marked with '#', the same as in markdown."""
    lines = []
    for item in docx.Document(pathname).iter_inner_content():
        if isinstance(item, docx.table.Table):
            lines += [' '.join(cell.text for cell in row.cells) for row in item.rows]
            continue
        heading = re.match(r'heading (\d)', item.style.name.lower())
        lines.append('#' * int(heading[1]) + ' ' + item.text if heading else item.text)
    return '\n'.join(lines)


READERS = {'txt': read_txt, 'md': read_md, 'pdf': read_pdf, 'docx': read_docx}


def get_extension(pathname):
    """Return the file extension in lowercase and without the dot."""
    return os.path.splitext(pathname)[1].lower().lstrip('.')


def read_text(pathname):
    """Read the text of a single file.

    Parameters
    ----------
    pathname : str
        Path to a file with one of the extensions in READERS.

    Returns
    -------
    str
        Text of the file. The text is empty when the file can not be read.

    """
    try:
        return READERS[get_extension(pathname)](pathname)
    except Exception as error:
        # A single damaged or encrypted file should not stop the processing of all other files.
        logger.warning(f'Could not read <{pathname}>: {error!r}')
        return ''
