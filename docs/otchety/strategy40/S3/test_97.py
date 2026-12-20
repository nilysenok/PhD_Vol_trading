import numpy as np
import pytest
import rules97,peer97
from test_95 import sample
from test_96 import mock_volume


def tape():
    f,g = sample()
    g['v'][:] = 1e5
    mock_volume(f,g)
    g['l'] = g['c']*.999
    g['h'] = g['c']*1.001
    g['right'] = g['right'].copy()
    return f,g


def test_causal_window():
    f,g = tape()
    g['right'][:450] = False
    g['v'][450:459] *= 100
    g['raw'][450:459] *= 100
    g['o'][450,0] = np.nan
    x,a = rules97.plan(f,g)
    y,b = peer97.plan(f,g)
    for key in a:
        np.testing.assert_array_equal(a[key],b[key])
    np.testing.assert_allclose(x['C'],y['C'])
    assert a['B'][459,0] and not a['B'][460,0] and not a['B'][459,1]
    p = rules97.estimates(np.arange(990.)[:,None])
    assert p[457]==p[458] and p[456]-p[457]==8
    assert (x['C'][450]<1).all()


def test_no_coverage():
    f,g = tape()
    g['right'][100,0] = True
    with pytest.raises(ValueError,match='coverage'):
        rules97.plan(f,g)
