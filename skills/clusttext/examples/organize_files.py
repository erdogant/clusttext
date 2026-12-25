"""Split files into chapters, summarize the categories per file, and copy the files into one directory per category."""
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

# Create markdown files with two chapters each. The last file is about two subjects.
space, football, cooking = [' '.join(TEXTS[i:i + 5]) for i in (0, 5, 10)]
files = {'moon.md': (space, space), 'mars.md': (space, space), 'cup.md': (football, football), 'league.md': (football, football),
         'bread.md': (cooking, cooking), 'soup.md': (cooking, cooking), 'mixed.md': (space, cooking)}
folder = tempfile.mkdtemp()
for name, chapters in files.items():
    with open(os.path.join(folder, name), 'w', encoding='utf-8') as file:
        file.write('\n\n'.join(f'# Chapter {nr}\n{text}' for nr, text in enumerate(chapters, start=1)))

cl = Clusttext(split='chapter', verbose='warning')
cl.fit_transform(folder)

# The names of the categories become the names of the directories
cl.set_categories(['space', 'football', 'cooking'])
print(cl.documents().drop(columns='pathname').set_axis(sorted(files)))

# The original files do not change with action='copy'
savedir = tempfile.mkdtemp()
for old, new in cl.move_to_dir(savedir, action='copy').items():
    print(os.path.basename(old), '->', os.path.relpath(new, savedir))
