# %% Cluster the example documents
from clusttext import Clusttext

cl = Clusttext()
X, y = cl.import_example()
results = cl.fit_transform(X)
cl.scatter()

# %% Describe the clusters
cl.keywords()
cl.unique()
cl.plot_wordcloud()
cl.dendrogram()

# %% Set the categories
cl.set_categories('topics')
cl.set_categories(['space', 'hockey', 'medicine', 'cars', 'religion'])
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
