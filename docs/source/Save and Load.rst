
Save and Load
''''''''''''''

Saving and loading models is desired as the learning proces of a model for ``clusttext`` can take up to hours.
In order to accomplish this, we created two functions: function :func:`clusttext.save` and function :func:`clusttext.load`
Below we illustrate how to save and load models.


Saving
----------------

Saving a learned model can be done using the function :func:`clusttext.save`:

.. code:: python

    import clusttext

    # Load example data
    X,y_true = clusttext.load_example()

    # Learn model
    model = clusttext.fit_transform(X, y_true, pos_label='bad')

    Save model
    status = clusttext.save(model, 'learned_model_v1')



Loading
----------------------

Loading a learned model can be done using the function :func:`clusttext.load`:

.. code:: python

    import clusttext

    # Load model
    model = clusttext.load(model, 'learned_model_v1')

