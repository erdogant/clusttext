"""Cluster texts, describe the clusters, name them and save the plots."""
import os
import tempfile

import matplotlib

matplotlib.use('Agg')
from clusttext import Clusttext

TEXTS = [
    'The rocket was launched to the moon with three astronauts on board.',
    'The telescope found a new planet in orbit around a distant star.',
    'The space probe sent pictures of Mars back to earth.',
    'Astronauts repaired the solar panel outside the space station.',
    'The satellite was placed in orbit by a reusable rocket.',
    'The striker scored twice in the final and won the cup.',
    'The goalkeeper saved a penalty in the last minute of the match.',
    'The coach changed the team after the defeat in the league.',
    'Fans celebrated in the stadium when the football club won the title.',
    'The midfielder signed a contract with a new football team.',
    'Melt the butter and mix it with flour and sugar.',
    'Bake the bread in the oven until the crust is golden.',
    'Fry the onions and garlic and add the tomato sauce.',
    'Season the soup with salt and pepper and let it simmer.',
    'Knead the dough and let it rest before you bake the pizza.',
]

# Use a path to a directory instead of TEXTS to cluster files
cl = Clusttext(verbose='warning')
results = cl.fit_transform(TEXTS)

# Describe the clusters
for label, words in cl.keywords(n=5).items():
    print(label, list(words))
print('Most typical texts:', [TEXTS[i] for i in cl.unique()['idx']])

# Name the clusters with known categories
print(cl.set_categories(['space and planets', 'football and sport', 'cooking and food']))
for text, category in zip(results['text'], results['categories']):
    print(f'{category:<20} {text}')

# Save the plots without opening a window or browser
savedir = tempfile.mkdtemp()
cl.scatter('static', filepath=os.path.join(savedir, 'scatter.png'), showfig=False)
cl.scatter(filepath=os.path.join(savedir, 'scatter.html'), showfig=False)
print('Plots are saved in', savedir)
