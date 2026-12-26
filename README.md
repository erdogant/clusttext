<div align="center">

<a href="https://github.com/erdogant/pixmotion">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/erdogant/clusttext/main/docs/figs/logo.png">
    <img src="https://raw.githubusercontent.com/erdogant/clusttext/main/docs/figs/logo.png" alt="pixmotion" width="200">
  </picture>
</a>

**Cluster docs, pdfs, and all other kinds of text files, and bring them to life.**

[![Python](https://img.shields.io/pypi/pyversions/clusttext)](https://img.shields.io/pypi/pyversions/clusttext)
[![Pypi](https://img.shields.io/pypi/v/clusttext)](https://pypi.org/project/clusttext/)
[![Docs](https://img.shields.io/badge/Sphinx-Docs-Green)](https://erdogant.github.io/clusttext/)
[![LOC](https://sloc.xyz/github/erdogant/clusttext/?category=code)](https://github.com/erdogant/clusttext/)
[![Downloads](https://static.pepy.tech/personalized-badge/clusttext?period=month&units=international_system&left_color=grey&right_color=brightgreen&left_text=PyPI%20downloads/month)](https://pepy.tech/project/clusttext)
[![Downloads](https://static.pepy.tech/personalized-badge/clusttext?period=total&units=international_system&left_color=grey&right_color=brightgreen&left_text=Downloads)](https://pepy.tech/project/clusttext)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/erdogant/clusttext/blob/master/LICENSE)
[![Forks](https://img.shields.io/github/forks/erdogant/clusttext.svg)](https://github.com/erdogant/clusttext/network)
[![Issues](https://img.shields.io/github/issues/erdogant/clusttext.svg)](https://github.com/erdogant/clusttext/issues)
[![Project Status](http://www.repostatus.org/badges/latest/active.svg)](http://www.repostatus.org/#active)
[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://erdogant.github.io/clusttext/pages/html/Documentation.html#colab-notebook)
[![Donate](https://img.shields.io/badge/Support%20this%20project-grey.svg?logo=github%20sponsors)](https://erdogant.github.io/clusttext/pages/html/Documentation.html#)

clusttext is a Python package to cluster documents on their content.
It reads text, markdown, PDF and Word files, determines the optimal number of clusters, and labels each cluster with a category.
New documents can be compared with the clustered documents to find similar ones and to predict the category. The logic is similar to that of <a href="https://github.com/erdogant/clustimage">clustimage</a> and <a href="https://github.com/erdogant/clustimage">clustaudio</a>. 

⭐️Star it if you like it⭐️

</div>

---

### Key Features

| Feature | Function | Description |
|--------|-------------|-------------|
| **Cluster** | `fit_transform()` | Cluster a directory with `.txt`, `.md`, `.pdf` and `.docx` files, or a list of texts. |
| **Explore** | `scatter()` | Interactive scatter plot with [d3blocks](https://github.com/d3blocks/d3blocks), or static with [scatterd](https://github.com/erdogant/scatterd), that shows how documents are related. |
| **Categories** | `set_categories()` | Label the clusters with keywords, known categories, your own names, or optionally with a large language model (LLM). |
| **Describe** | `keywords()`, `plot_wordcloud()`, `unique()` | The most descriptive words and the most typical document per cluster. |
| **Find** | `find()`, `plot_find()` | Find the documents that are most similar to a new document or text. |
| **Predict** | `predict()` | Predict the category of new documents. |
| **Organize** | `move_to_dir()` | Copy or move files into one directory per category. |

---

### Resources and Links
- **Example Notebooks:** [Examples](https://erdogant.github.io/clusttext/pages/html/Documentation.html)
- **Blog Posts:** [Medium](https://erdogant.github.io/clusttext/pages/html/Documentation.html#medium-blog)
- **Documentation:** [Website](https://erdogant.github.io/clusttext)
- **Bug Reports and Feature Requests:** [GitHub Issues](https://github.com/erdogant/clusttext/issues)

---

### Background

The documents are processed in these steps:

1. **Import:** the text is read from the files. Long documents can be split into chapters or chunks.
2. **Pre-processing:** noise such as web addresses is removed.
3. **Features:** each text is converted into numbers with one of the methods below.
4. **Embedding:** t-SNE or [PCA](https://github.com/erdogant/pca) maps the features to x,y coordinates for the scatter plot.
5. **Clusters:** [clusteval](https://github.com/erdogant/clusteval) determines the optimal number of clusters.

| Method | Description | Download at first use (English) |
|--------|-------------|----------|
| `bow` | Bag of words: how often each word occurs. | None |
| `tfidf` | Bag of words in which common words count less. | None |
| `model2vec` (default) | Small and fast model that captures the meaning of words. | 30 MB |
| `bert` | Model that also uses the context of words. Slower. Requires `pip install clusttext[bert]` | 90 MB |

---

### Installation

##### Install clusttext from PyPI
```bash
pip install clusttext
```

##### Install from Github source
```bash
pip install git+https://github.com/erdogant/clusttext
```

##### Imort Library
```python
import clusttext
print(clusttext.__version__)

# Import library
from clusttext import Clusttext
```

##### Skills Installation

Developing with Agentic Skills with this library is possible.
The skills are bundled inside the `clusttext` package. It is automatically available when you install Thompson from PyPI.
First install the library as depicted above. Then you can install the skill locally or globally for the harness you want:

```bash
clusttext install skill --auto           # detect + install locally
clusttext install skill --auto --global  # detect + install globally (~/)
clusttext install skill --global         # install claude globally (default harness)
clusttext install skill --harness opencode --global   # install opencode globally
clusttext install skill --harness claude              # unchanged original behaviour
```

<hr>

### Examples

##### Cluster documents

```python
from clusttext import Clusttext

cl = Clusttext()
# Or use PCA instead of t-SNE for the coordinates in the scatter plot
# cl = Clusttext(embedding='pca')

# Path to a directory with documents
results = cl.fit_transform('c://temp//documents')

# Or use the example data set, which is a list of texts
X, y = cl.import_example()
results = cl.fit_transform(X)

# Interactive scatter plot. Hover over a dot to see the document, and switch between t-SNE and PCA.
cl.scatter()

# Static scatter plot (matplotlib)
fig, ax = cl.scatter('static')
```

##### Label the clusters with categories

```python
# Default: the three words that describe the cluster best
cl.set_categories('keywords')

# The best match with your list of known categories
cl.set_categories(['space', 'hockey', 'medicine', 'cars', 'religion'])

# The best match with 17 general topics
cl.set_categories('topics')

# Let a large language model (LLM) think of a name. See the section below.
cl.set_categories('llm')

# Your own name for a cluster label
cl.set_categories({0: 'my category'})

# Look at the words of each cluster
cl.keywords()
cl.plot_wordcloud()
```

##### Label the clusters with an LLM

The LLM reads the keywords and the most typical documents of each cluster. All services with an OpenAI-compatible API can be used.

```python
import os
from clusttext import LLM

# Default: LM Studio on your own computer (http://localhost:1234/v1/chat/completions)
names = cl.set_categories('llm')

# The names are stored in a separate key. cl.results['categories'] does not change.
cl.results['categories_llm']

# Use the names also in find(), predict(), documents() and move_to_dir()
cl.set_categories(names)

# Look up the available models. This example is for Ollama.
endpoint = 'http://localhost:11434/v1/chat/completions'
LLM(endpoint=endpoint).get_available_models()
cl.set_categories('llm', endpoint=endpoint, model='llama3.2')

# Cloud service with an API key. The model is the name of a model at the service.
cl.set_categories('llm', endpoint='https://api.openai.com/v1/chat/completions', model='...', password=os.environ['OPENAI_API_KEY'])

# Service with a username and password
cl.set_categories('llm', endpoint='https://my-server.com/v1/chat/completions', model='...', username='...', password='...')

# Service with another type of login
cl.set_categories('llm', endpoint='https://my-server.com/v1/chat/completions', model='...', headers={'api-key': '...'})
```

##### Find similar documents and predict the category

```python
# The input is a file, directory or text
cl.find('The rocket was launched to the moon', k=5)
cl.plot_find()

cl.predict('c://temp//new_document.pdf')
```

##### Long documents

```python
# Each chapter becomes a separate dot in the scatter plot
cl = Clusttext(split='chapter')

# Or split into chunks of whole sentences with a maximum of 300 words
cl = Clusttext(split='chunk', chunk_size=300)

# Share of each category per document
results = cl.fit_transform('c://temp//documents')
cl.documents()
```

##### Pre-processing

```python
from clusttext import Clusttext, preprocessing

# As a separate function
preprocessing('Visit https://erdogant.github.io for 10 examples!', remove_numbers=True, remove_punctuation=True)
# 'Visit for examples'

# Or as part of the model
cl = Clusttext(params_preprocessing={'remove_numbers': True, 'min_word_length': 3})
```

##### Other languages and models

```python
# Dutch stopwords and a multilingual model (512 MB download at first use)
cl = Clusttext(language='dutch')

# Any other sentence-transformers model on https://huggingface.co
cl = Clusttext(method='bert', model='sentence-transformers/all-mpnet-base-v2')
```

##### Save, load and organize

```python
cl.save('c://temp//model.pkl')
cl.load('c://temp//model.pkl')

# Copy the files into one directory per category
cl.move_to_dir('c://temp//sorted')
```

##### Good to know

* Scanned PDF files contain images and no text. These files are skipped with a warning.
* Documents are processed on your own computer and are not uploaded. The exception is `set_categories('llm')`, which sends parts of the documents to the endpoint that you choose. By default, this is your own computer.

<hr>

### Contributors
Setting up and maintaining clusttext has been possible thanks to users and contributors. Thanks to:

<p align="left">
  <a href="https://github.com/erdogant/clusttext/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=erdogant/clusttext" />
  </a>
</p>

### Maintainer
* Erdogan Taskesen, github: [erdogant](https://github.com/erdogant)
* Contributions are welcome.
* Yes! This library is entirely **free** but it runs on coffee! :) Feel free to support with a <a href="https://erdogant.github.io/donate/?currency=USD&amount=5">Coffee</a>.

[![Buy me a coffee](https://img.buymeacoffee.com/button-api/?text=Buy+me+a+coffee&emoji=&slug=erdogant&button_colour=FFDD00&font_colour=000000&font_family=Cookie&outline_colour=000000&coffee_colour=ffffff)](https://www.buymeacoffee.com/erdogant)
