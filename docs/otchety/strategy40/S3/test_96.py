from unittest.mock import patch
from test_95 import sample
import numpy as np
import gated,rules96


def mock_volume(f,g):
    v = g['v']
    g['raw'] = np.nan_to_num(v)
    v[:,gated.o.T.index('VTBR')] /= 5000


def test_volume_gate():
    f,g = sample()
    g['k'][500:515] = False
    with patch.object(rules96,'prepare',mock_volume):
        _,record = gated.measured(96,f,g)
    for k in 'ABC':
        assert (record[k]!=record[k+'2']).any()
        assert (record[k][:,3]==record[k+'2'][:,3]).all()
    assert not record['A'][515].any()


def test_mode_and_tie():
    t = np.delete(np.arange(90),3)
    c = 1.+(t%2)
    x = np.ones_like(c)
    k = x.astype(bool)
    for fn in (rules96.core,__import__('peer96').core):
        a,b = fn(t,2*x,x,c,x,k)
        assert not a['A'][0] and a['A'][1]
        assert not b['C'][t<54].any() and b['C'][t>=54].all()
        c2 = c.copy()
        c2[t>55] = 10
        p,w = fn(t,2*x,x,c2,x,k)
        assert a['C'][t==55]==p['C'][t==55]
