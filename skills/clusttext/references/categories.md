# Name the clusters

Examples: `examples/cluster_documents.py` and `examples/name_with_llm.py`

## set_categories

```python
cl.set_categories(categories='keywords', n_docs=3, n_chars=1000, **kwargs)
```

Returns a dict with `{label: name}`.

| `categories` | Result | Stored in |
| --- | --- | --- |
| `'keywords'` | The three best words | `results['categories']` |
| `'topics'` | Best match with 17 general news topics | `results['categories']` |
| `['invoice', 'contract']` | Best match with these categories | `results['categories']` |
| `{0: 'invoice'}` | Own name per label. Other clusters keep their name | `results['categories']` |
| `'llm'` | Name by a large language model | `results['categories_llm']` |

* For `'topics'` and a list, the match is made with a small embedding model. This is not an LLM. With `method='tfidf'` or `'bow'`, `model2vec` is downloaded for this step.
* A few words work better than one: `'space and planets'` instead of `'space'`.
* There is always a best match, even if nothing fits.
* Clusters with the same best match get the same category. Their labels stay different.
* `n_docs`, `n_chars` and `**kwargs` are only for `'llm'`. Other `**kwargs` give a `TypeError`.

## Names by an LLM

The model reads the keywords and the first `n_chars` characters of the `n_docs` most typical documents per cluster. Any service with an OpenAI-compatible API can be used. The `**kwargs` are those of `LLM`:

| Parameter | Description |
| --- | --- |
| `endpoint` | Default is LM Studio: `'http://localhost:1234/v1/chat/completions'`. `'http://localhost:1234'` is also accepted. |
| `model` | `None` selects an available model, only for a local endpoint. Required for a cloud service. |
| `password` | API key or token. Without `username` it is sent as bearer token. |
| `username` | Only for a login with username and password. |
| `headers` | Other types of login, such as `{'api-key': '...'}`. |
| `timeout` | Maximum number of seconds to wait for an answer. Default is 600. |
| `params` | Settings of the model, such as `{'temperature': 0}`. |

```python
import os
from clusttext import LLM

# LM Studio, with the model that is loaded
cl.set_categories('llm')

# Ollama uses another port
endpoint = 'http://localhost:11434/v1/chat/completions'
LLM(endpoint=endpoint).get_available_models()
cl.set_categories('llm', endpoint=endpoint, model='llama3.2')

# llama.cpp
cl.set_categories('llm', endpoint='http://localhost:8080/v1/chat/completions')

# Cloud service. Parts of the documents leave the computer.
cl.set_categories('llm', endpoint='https://api.openai.com/v1/chat/completions', model='...', password=os.environ['OPENAI_API_KEY'])
```

`find()`, `predict()`, `documents()`, `move_to_dir()`, `plot_wordcloud()` and the colors in `scatter()` use `results['categories']`. Copy the names of the LLM to use them there:

```python
names = cl.set_categories('llm')
cl.set_categories(names)
```

* `categories_llm` is removed when you cluster again.
* If the model gives no usable name for a cluster, the keywords are used, with a warning.
* If the connection fails, an error is raised and the existing categories do not change.
* The names can differ between runs.
* The login is not stored by `save()`.

## LLM

`LLM(...)` can also be used directly. It has the functions `get_available_models()` and `prompt(prompt, system=None)`.
