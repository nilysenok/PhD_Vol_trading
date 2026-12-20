from test_81 import example
import numpy as np
from phase import signals


def test_observe():
    g = example()
    g['k'][60:] = True
    g['c'][62] = 90
    g['l'][62] = 89
    g['l'][70] = 88
    x = signals(g,83)
    assert x['A2'][61,0] and not x['A2'][62,0]
    assert x['A'][70,0] and not x['A'][71:].any()
    assert all(x[k][55].all() for k in ('A','B','C'))


def test_prefix():
    g = example()
    g['c'] += np.random.default_rng(42).normal(size=(180,17))
    x = signals(g,83)
    y = signals({k:v[:-54] for k,v in g.items()},83)
    for k in y:
        np.testing.assert_array_equal(x[k][:-54],y[k])
