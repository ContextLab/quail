import numpy as np
from ..helpers import nanmean, chunk_egg


def custom_helper(egg, analysis_function=None, function_kwargs=None, **unused):
    """
    Runs a user's analysis function on every list and averages the results

    Parameters
    ----------
    egg : quail.Egg
        Data to analyze

    analysis_function : callable
        Called as `analysis_function(list_egg, **function_kwargs)` once per
        list, where list_egg is an Egg holding one list of one subject.  It
        must return a number or a one-dimensional sequence of numbers, of
        the same length for every list.

    function_kwargs : dict or None
        Keyword arguments for analysis_function

    **unused
        The arguments every analysis receives (match, distance, features);
        they are not passed to analysis_function.

    Returns
    ----------
    result : numpy array
        The values returned for the lists of the egg, averaged over lists
        (NaN values are skipped)

    Raises
    ----------
    ValueError
        If the function returns something that is not a number or a
        one-dimensional sequence of numbers, or sequences of different
        lengths for different lists.
    """
    if not callable(analysis_function):
        raise ValueError('A custom analysis needs a function: pass '
                         'analysis=<function>, or analysis=\'custom\' and '
                         'analysis_function=<function>')
    function_kwargs = function_kwargs or {}
    name = getattr(analysis_function, '__name__', 'the analysis function')
    rows = {label: i for i, label in enumerate(egg.pres.index)}
    results = []
    for subject, lst in egg.pres.index:
        value = analysis_function(chunk_egg(egg, [subject], [lst], rows=rows),
                                  **function_kwargs)
        try:
            value = np.atleast_1d(np.asarray(value, dtype=float))
        except (TypeError, ValueError):
            raise ValueError('%s must return a number or a sequence of '
                             'numbers for each list, got %r'
                             % (name, value)) from None
        if value.ndim != 1:
            raise ValueError('%s must return a number or a one-dimensional '
                             'sequence for each list, got an array of shape '
                             '%s' % (name, value.shape))
        if results and len(value) != len(results[0]):
            raise ValueError('%s returned sequences of different lengths for '
                             'different lists (%d and %d): it must return the '
                             'same number of values for every list'
                             % (name, len(results[0]), len(value)))
        results.append(value)
    return nanmean(np.vstack(results), axis=0)
