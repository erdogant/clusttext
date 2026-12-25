# %% Cluster the example documents
from clusttext import Clusttext, LLM

cl = Clusttext()
X, y = cl.import_example()
results = cl.fit_transform(X)
cl.scatter()
cl.scatter('static')

# %% Describe the clusters
cl.keywords()
cl.unique()
cl.plot_wordcloud()
cl.dendrogram()

# %% Set the categories
cl.set_categories('topics')
cl.set_categories(['space', 'hockey', 'medicine', 'cars', 'religion'])
cl.scatter(kind='static')

# %% Find catagory labels based on LLM
from clusttext import LLM

# LM Studio, with a lookup of the available models
LLM(endpoint='http://localhost:1234/v1/').get_available_models()

cl.set_categories('llm')

# LM Studio at http://localhost:1234/v1/chat/completions
# cl.set_categories('llm', endpoint='http://localhost:1234/v1/chat/completions', model='openai/gpt-oss-20b')

# Cloud service with an API key
# cl.set_categories('llm', endpoint='https://api.openai.com/v1/chat/completions', model='...', password='...')

# The names are stored in a new key, next to the original categories
cl.results['categories_llm']
cl.scatter()

# %% Find similar documents and predict the category
cl.find('The rocket was launched to the moon', k=5)
cl.plot_find()
cl.predict(['The rocket was launched to the moon', 'The goalie stopped the puck'])

# %% Compare the methods
for method in ['bow', 'tfidf', 'model2vec']:
    cl = Clusttext(method=method)
    cl.fit_transform(X)
    cl.scatter(title=method, filepath=f'{method}.html')

# %% Split long documents
cl = Clusttext(split='chunk', chunk_size=100)
cl.fit_transform(X)
cl.documents()

# %% Pre-processing
cl = Clusttext(params_preprocessing={'remove_numbers': True, 'remove_stopwords': True})
cl.fit_transform(X)
cl.results['clean'][0]
