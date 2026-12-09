"""Labels None (or NaN) in listgroup and subjgroup: such lists and subjects belong to no group."""
import numpy as np
import pytest

from tests.conftest import hosted_subset


def test_listgroup_none_labels_form_no_group():
    """Lists labeled None (as the padding lists of quail.datasets eggs are) belong
    to no group: the results hold exactly the labeled groups, each equal to
    analyzing the lists of that group alone (real data: the hosted PolyEtal09b subset)"""
    egg = hosted_subset('PolyEtal09b')
    n_lists = len(egg.pres.index.levels[1])
    labels = [['a', 'b', None][i % 3] for i in range(n_lists)]
    for analysis in ['accuracy', 'spc', 'lagcrp', 'pfr']:
        got = egg.analyze(analysis, listgroup=labels).data
        assert list(dict.fromkeys(got.index.get_level_values(1))) == ['a', 'b']
        for group in ['a', 'b']:
            lists = [i for i, label in enumerate(labels) if label == group]
            alone = egg.crack(lists=lists).analyze(analysis, listgroup=[group] * len(lists)).data
            mine = got.xs(group, level=1, drop_level=False)
            np.testing.assert_allclose(mine.values.astype(float), alone.values.astype(float))
            assert mine.index.equals(alone.index)
        # NaN works the same as None
        nan_labels = [np.nan if label is None else label for label in labels]
        assert got.equals(egg.analyze(analysis, listgroup=nan_labels).data)


def test_subjgroup_none_labels_form_no_group():
    """Subjects labeled None by subjgroup are left out of the results"""
    egg = hosted_subset('PolyEtal09b')
    subjects = egg.pres.index.levels[0].tolist()
    groups = [None] + ['rest'] * (len(subjects) - 1)
    got = egg.analyze('accuracy', subjgroup=groups).data
    assert got.index.get_level_values(0).unique().tolist() == ['rest']
    alone = egg.crack(subjects=subjects[1:]).analyze(
        'accuracy', subjgroup=['rest'] * (len(subjects) - 1)).data
    np.testing.assert_allclose(got.values.astype(float), alone.values.astype(float))
    with pytest.raises(ValueError, match='nothing to analyze'):
        egg.analyze('accuracy', subjgroup=[None] * len(subjects))


def test_plot_listgroup_none_labels(tmp_path):
    """plot(listgroup=...) leaves lists labeled None out too, both for results analyzed
    without a listgroup and for results already grouped by the same labels"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import quail
    from quail.plot import _regroup_lists
    egg = hosted_subset('PolyEtal09b')
    n_lists = len(egg.pres.index.levels[1])
    labels = [['a', 'b', None][i % 3] for i in range(n_lists)]
    grouped = egg.analyze('spc', listgroup=labels)
    regrouped = _regroup_lists(egg.analyze('spc').data, labels)
    np.testing.assert_allclose(regrouped.values.astype(float), grouped.data.values.astype(float))
    assert regrouped.index.equals(grouped.data.index)
    for i, results in enumerate([grouped, egg.analyze('spc')]):
        ax = quail.plot(results, listgroup=labels, show=False)
        assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == ['a', 'b']
        path = tmp_path / ('spc%d.png' % i)
        plt.savefig(path)
        assert path.stat().st_size > 0
        plt.close('all')
