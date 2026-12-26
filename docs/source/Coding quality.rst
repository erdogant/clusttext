
Coding quality
'''''''''''''''''''''

I value software quality. Higher quality software has fewer defects, better security, and better performance, which leads to happier users who can work more effectively.
Code reviews are an effective method for improving software quality. McConnell (2004) suggests that unit testing finds approximately 25% of defects, function testing 35%, integration testing 45%, and code review 55-60%. 
While this means that none of these methods are good enough on their own and that they should be combined, clearly code review is an essential tool here.

This library is therefore developed with several techniques, such as coding styling, low complexity, docstrings, reviews, and unit tests.
Such conventions are helpfull to improve the quality, make the code cleaner and more understandable but alos to trace future bugs, and spot syntax errors.


library
-------

The file structure of the generated package looks like:


.. code-block:: bash

    path/to/clusttext/
    ├── clusttext
    │   ├── clusttext.py      # Class Clusttext with all functions for the user
    │   ├── readers.py        # Read the text of the files, one function per file type
    │   ├── preprocess.py     # Clean and split texts
    │   ├── features.py       # Feature extraction and keywords
    │   ├── llm.py            # Connection with a large language model
    │   ├── plots.py          # Plots
    │   ├── utils.py          # Files, example data and messages
    │   ├── examples.py
    │   └── tests
    ├── docs
    │   ├── make_figures.py   # Create the figures and tables of the documentation
    │   ├── figs
    │   └── source
    ├── skills                # Agent Skill
    ├── CHANGELOG.rst
    ├── LICENSE
    ├── README.md
    ├── pyproject.toml
    └── requirements.txt

To support a new file type, write a function in ``readers.py`` that returns the text of a file, and add it to the dictionary ``READERS``.


Style
-----

This library is compliant with the PEP-8 standards.
PEP stands for Python Enhancement Proposal and sets a baseline for the readability of Python code.
Each public function contains a docstring that is based on numpy standards.
    

Complexity
----------

This library has been developed by using measures that help decreasing technical debt.
Developing software with low(er) technical dept may take extra development time, but has many advantages:

* Higher quality code
* easier maintanable
* Less prone to bugs and errors
* Higher security


Unit tests
----------

The use of unit tests is essential to garantee a consistent output of developed functions.
The tests create their own small documents, and check among others:

* The text is the same for all file types, and damaged files are skipped.
* Each parameter of the pre-processing.
* Documents about different topics end up in different clusters.
* New documents get the correct category.
* A saved model gives the same predictions.

.. code-block:: console

    pip install pytest
    pytest


.. include:: add_bottom.add
