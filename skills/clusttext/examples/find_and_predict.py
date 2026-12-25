"""Find similar documents, predict the category of new documents, and save the model."""
import os
import tempfile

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

cl = Clusttext(verbose='warning')
cl.fit_transform(TEXTS)
cl.set_categories(['space and planets', 'football and sport', 'cooking and food'])

# With alpha=None, exactly k documents are returned
out = cl.find('A spacecraft on its way to Mars', k=3, alpha=None)
for i, distance in zip(out['text_0']['idx'], out['text_0']['distance']):
    print(f'{distance:.2f} {cl.results["text"][i]}')

# A low share is an uncertain prediction
new = ['The referee gave the player a red card.', 'Boil the pasta and add some cheese.']
print(cl.predict(new, k=3))

# Save the model and use it later
filepath = os.path.join(tempfile.mkdtemp(), 'model.pkl')
if not cl.save(filepath): raise FileExistsError(filepath)
cl = Clusttext(verbose='warning')
cl.load(filepath)
print(cl.predict(new, k=3))
