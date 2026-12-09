import pandas as pd
import numpy as np
import os

def simulate_list(nwords=16, nrec=None, ncats=4):
    """
    Draws a random list of words, with features, from quail's word pool

    The word pool has 16 groups of 16 words: 4 categories with 4 words each.
    One group is picked at random, then `ncats` of its categories, then
    `nwords / ncats` words from each of them.  The words come back in a
    random order, each with a random color.  Uses numpy's global random
    state (np.random.seed makes the result reproducible).

    Parameters
    ----------
    nwords : int
        Number of words in the list (default 16).  Must be a multiple of
        ncats and at most 4 * ncats.

    nrec : None
        Not supported: this argument never had an effect (the function
        returns a list of stimuli, not recalls).  Passing a value raises a
        ValueError.

    ncats : int
        Number of categories the words come from, 1 to 4 (default 4)

    Returns
    ----------
    words : pandas.DataFrame
        One row per word, with the columns WORD, SIZE, CATEGORY, GROUP and
        COLOR (a list of three ints, 0-254)
    """

    if nrec is not None:
        raise ValueError('simulate_list does not simulate recalls: the nrec '
                         'argument never had an effect and is no longer '
                         'accepted (got nrec=%r)' % (nrec,))
    for name, value in (('nwords', nwords), ('ncats', ncats)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError('%s must be a whole number, got %r' % (name, value))
    if not 1 <= ncats <= 4:
        raise ValueError('ncats must be between 1 and 4 (a group of the word '
                         'pool has 4 categories), got %r' % (ncats,))
    if nwords < ncats or nwords % ncats != 0 or nwords > 4 * ncats:
        raise ValueError('nwords must be a multiple of ncats (%d) of at most '
                         '%d (a category has 4 words), got %r'
                         % (ncats, 4 * ncats, nwords))

    # load wordpool
    # Assuming relative to this file
    path = os.path.join(os.path.dirname(__file__), 'data/cut_wordpool.csv')
    wp = pd.read_csv(path)

    # get one list - pick a random group (groups are 1-16)
    wp = wp[wp['GROUP']==np.random.choice(list(range(1, 17)), 1)[0]]

    # pick the categories, then the words of each
    cats = np.random.choice(sorted(wp['CATEGORY'].unique()), ncats, replace=False)
    rows = []
    for cat in cats:
        index = wp.index[wp['CATEGORY'] == cat]
        rows.extend(np.random.choice(index, nwords // ncats, replace=False).tolist())
    wp = wp.loc[np.random.permutation(rows)].copy()

    wp['COLOR'] = [[int(np.random.rand() * 255) for i in range(3)] for i in range(nwords)]

    return wp
