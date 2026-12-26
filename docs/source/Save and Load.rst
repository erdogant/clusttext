Saving
##########

Reading and clustering a large collection of documents can take a while. Saving and loading models can be used to restore previous results, so that these steps are only needed once.
A saved model can for example be used every week to predict the category of new documents.
In order to accomplish this, we created two functions: function :func:`clusttext.clusttext.Clusttext.save` and function :func:`clusttext.clusttext.Clusttext.load`.
Below we illustrate how to save and load models.

Saving the model with the results:

.. code:: python

    from clusttext import Clusttext

    # Initialize
    cl = Clusttext()

    # Load example data
    X, y = cl.import_example()

    # Pre-processing, feature extraction and cluster evaluation
    results = cl.fit_transform(X)

    # Save model
    cl.save('clusttext_model.pkl', overwrite=True)

The file contains the settings, the features, the clusters, the categories, and the original texts. Keep this in mind when you share a model that is based on confidential documents. The login of a large language model is not stored.

The pre-trained model of *model2vec* or *bert* is not stored in the file. It is loaded again from its name when it is needed.


Loading
##########

Loading a model can be done as following:

.. code:: python

    from clusttext import Clusttext

    # Initialize
    cl = Clusttext()

    # Load model
    cl.load('clusttext_model.pkl')

    # All results are available
    print(cl.results.keys())

    # Use the model for new documents
    cl.predict('The rocket was launched to the moon')

.. warning::
    The model is stored as a pickle file. Only load files that you trust.


.. include:: add_bottom.add
