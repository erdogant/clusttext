"""Name clusters with a large language model.

This example requires a running server with an OpenAI-compatible API, by default LM Studio on this computer.

    python name_with_llm.py
    python name_with_llm.py --endpoint http://localhost:11434 --model llama3.2

For a cloud service, store the API key in the environment variable LLM_API_KEY. Parts of the texts are sent to the service.
"""
import argparse
import os

from clusttext import LLM, Clusttext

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

parser = argparse.ArgumentParser()
parser.add_argument('--endpoint', default='http://localhost:1234/v1/chat/completions')
parser.add_argument('--model', default=None, help='Default: an available model on this computer')
args = parser.parse_args()
connection = {'endpoint': args.endpoint, 'model': args.model, 'password': os.environ.get('LLM_API_KEY')}

print('Available models:', LLM(**connection).get_available_models())

cl = Clusttext(verbose='warning')
cl.fit_transform(TEXTS)

# The names are stored in a separate key
names = cl.set_categories('llm', **connection)
for label, name in names.items():
    print(label, name, '| keywords:', cl.results['categories'][cl.results['labels'] == label][0])

# Use the names also in find(), predict(), documents() and move_to_dir()
cl.set_categories(names)
print(cl.predict('The spacecraft landed on the moon'))
