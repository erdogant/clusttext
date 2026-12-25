# Summarize, organize and save

Examples: `examples/organize_files.py` and `examples/find_and_predict.py`

## documents

```python
cl.documents()
```

Returns a DataFrame with one row per document: `pathname`, `main_category`, and the share of the parts per category. This is mainly useful with `split='chapter'` or `split='chunk'`, because one document can then have multiple categories.

`split='chapter'` uses markdown headings, Word headings, and lines such as "Chapter 2" or "3. Results". A document without headings is not split. Chapters of fewer than 20 words are joined with the next one.

## move_to_dir

```python
cl.move_to_dir(savedir, action='copy', overwrite=False)
```

Creates one directory per category in `savedir`, and copies or moves each file to the directory of its main category. It returns a dict with the new path per file, or `None` for a file that already exists and is not overwritten.

* Name the clusters first with `set_categories()`, because the names become the directory names.
* `action='move'` changes the original files. Use it only if the user asks for it.
* Files with the same name in one category collide. The second one is skipped with a warning, or replaces the first one with `overwrite=True`.
* It returns an empty dict when the input was text and not files.

## save and load

```python
cl.save('model.pkl', overwrite=True)

cl = Clusttext()
cl.load('model.pkl')
cl.predict('new_document.pdf')
```

* `save()` returns `False` if the file exists and `overwrite=False`. It does not raise an error, so check the result.
* The file contains the texts of the documents. The embedding model is not included and is loaded again by name.
* `load()` changes the object and returns nothing. Do not write `cl = cl.load(...)`.
* The file is a pickle, which can execute code. Only load files that you trust.
