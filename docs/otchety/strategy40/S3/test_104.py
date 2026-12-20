from test_95 import sample
import pytest
import numpy as np
from pool import combine,measured


def test_overlap():
    x,y = (np.zeros((9,4),bool) for _ in range(2))
    x[:5,0] = True
    y[5:,0] = True
    def merge():
        return combine(None,None,None,dict(held=x,orders=x.astype(int)),dict(held=y,orders=y.astype(int)))
    w,z = merge()
    assert (w[:,0]==.5).all() and (z['fills']!=0).sum()==1
    y[4,1:] = True
    with pytest.raises(ValueError):
        merge()


def test_agreement():
    f,g = sample()
    g['k'][500:550] = False
    st,_ = measured(104,f,g)
    assert not st['A'][500:550].any()
    assert (st['A']&~st['F']).any()
    g['c'][550:] = 1
    b,_ = measured(104,f,g)
    for k in st:
        np.testing.assert_array_equal(st[k][:550],b[k][:550])
